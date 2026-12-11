"""
train_parkour.py — PPO training on a progressive Minecraft parkour course.
Tests the dual-scale (foveated) 3D CNN architecture on:
  - Stage 1: Flat 1-block gaps
  - Stage 2: Flat 2-block gaps
  - Stage 3: Height change jumps (+1 / -1 Y level)
  - Stage 4: 3-block sprint jumps
  - Stage 5: 4-block momentum jumps & corner turns
  - Stage 6: Pillar ascent to the Goal (Gold Blocks)

Can run in two modes:
  1. Direct Mode (default): Runs directly with FastRLAgent, writes logs into backend/logs/
  2. API Mode (--api http://localhost:8000): Streams observations and actions through the FastAPI
     backend server so progress is visible LIVE on the Cambium Training Dashboard website!
"""

import sys
import os
import time
import math
import argparse
import numpy as np
import torch
import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))
from fast_rl_model import FastRLAgent, DUAL_GRID_OBS_DIM, GRID_VOXELS, DUAL_GRID_SIZE
import state


class MinecraftParkourWorld:
    """
    Progressive parkour course with real Minecraft 1.8.9 block coordinates and physics.
    Block categories:
      0 = Air
      1 = Solid (Stone / Wool)
      2 = Hazard / Void (Lava below)
      3 = Goal (Gold blocks at the end)
    """
    def __init__(self):
        self.blocks = {}
        self.goal_pos = None
        self._build_course()

    def _set_block(self, x, y, z, cat):
        self.blocks[(int(x), int(y), int(z))] = cat

    def _fill(self, x1, y1, z1, x2, y2, z2, cat):
        for x in range(min(x1, x2), max(x1, x2) + 1):
            for y in range(min(y1, y2), max(y1, y2) + 1):
                for z in range(min(z1, z2), max(z1, z2) + 1):
                    self._set_block(x, y, z, cat)

    def _build_course(self):
        # 1. Solid Bedrock under lava at Y=8..9
        self._fill(-10, 8, -5, 10, 9, 68, 1)

        # 2. Hazard floor (Lava pit at Y=10)
        self._fill(-10, 10, -5, 10, 10, 68, 2)

        # 3. Spawn platform (3x3 at Y=20, Z=-2 to 0)
        self._fill(-1, 20, -2, 1, 20, 0, 1)

        # 3. Stage 1: 1-block flat gaps (z=2, z=4, z=6)
        self._set_block(0, 20, 2, 1)
        self._set_block(0, 20, 4, 1)
        self._set_block(0, 20, 6, 1)

        # 4. Stage 2: 2-block flat gaps (z=9, z=12, z=15)
        self._set_block(0, 20, 9, 1)
        self._set_block(0, 20, 12, 1)
        self._set_block(0, 20, 15, 1)

        # 5. Stage 3: Height variations (+1 and -1 jumps)
        self._set_block(0, 21, 18, 1)
        self._set_block(0, 22, 21, 1)
        self._set_block(0, 21, 24, 1)
        self._set_block(0, 20, 27, 1)

        # 6. Stage 4: 3-block sprint jumps
        self._set_block(0, 20, 31, 1)
        self._set_block(0, 20, 35, 1)
        self._set_block(0, 20, 39, 1)

        # 7. Stage 5: 4-block momentum jump + corner turn
        self._set_block(0, 20, 44, 1)
        self._set_block(-2, 20, 47, 1)
        self._set_block(0, 21, 50, 1)

        # 8. Stage 6: Final ascent to the Goal
        self._set_block(0, 22, 53, 1)
        self._set_block(0, 23, 56, 1)

        # 9. The Goal Platform: 3x3 Gold blocks at y=23, z=59 to 61
        self._fill(-1, 23, 59, 1, 23, 61, 3)
        self.goal_pos = (0.0, 24.0, 60.0)

    def get_block(self, x, y, z):
        if y < 10:
            return 2  # Void hazard
        return self.blocks.get((int(x), int(y), int(z)), 0)


class ParkourEnv:
    def __init__(self, world: MinecraftParkourWorld):
        self.world = world
        self.reset()

    def reset(self):
        self.x = 0.5
        self.y = 21.0
        self.z = -1.5
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.yaw = 0.0
        self.pitch = 0.0
        self.on_ground = True
        self.step_count = 0
        self.furthest_z = self.z
        self.last_platform_z = self.z
        self.reached_milestones = set()
        self.visited_footholds = set()
        return self._get_obs()

    def _get_obs(self):
        px = int(math.floor(self.x))
        py = int(math.floor(self.y))
        pz = int(math.floor(self.z))

        # Grid A: Local High-Res (11x7x11)
        grid_local = []
        for ix in range(11):
            bx = px + (ix - 5)
            for iy in range(7):
                by = py + (iy - 4)
                for iz in range(11):
                    bz = pz + (iz - 5)
                    grid_local.append(self.world.get_block(bx, by, bz))

        # Grid B: Coarse Long-Range (11x7x11, 3x3x3 priority pooled)
        grid_coarse = []
        best_goal_dist = 999.0
        rel_gx, rel_gy, rel_gz = 0.0, 0.0, 0.0
        goal_found = False

        for cx in range(11):
            startX = px + (cx - 5) * 3 - 1
            for cy in range(7):
                startY = py + (cy - 4) * 3
                for cz in range(11):
                    startZ = pz + (cz - 5) * 3 - 1

                    has_goal = False
                    has_solid = False
                    has_hazard = False

                    for ox in range(3):
                        for oy in range(3):
                            for oz in range(3):
                                cat = self.world.get_block(startX + ox, startY + oy, startZ + oz)
                                if cat == 3:
                                    has_goal = True
                                    dx = (startX + ox) + 0.5 - self.x
                                    dy = (startY + oy) + 0.5 - self.y
                                    dz = (startZ + oz) + 0.5 - self.z
                                    d = math.sqrt(dx*dx + dy*dy + dz*dz)
                                    if d < best_goal_dist:
                                        best_goal_dist = d
                                        rel_gx, rel_gy, rel_gz = dx, dy, dz
                                        goal_found = True
                                elif cat == 1:
                                    has_solid = True
                                elif cat == 2:
                                    has_hazard = True

                    if has_goal:
                        pooled = 3
                    elif has_solid:
                        pooled = 1
                    elif has_hazard:
                        pooled = 2
                    else:
                        pooled = 0
                    grid_coarse.append(pooled)

        sub_x = self.x - math.floor(self.x)
        sub_y = self.y - math.floor(self.y)
        sub_z = self.z - math.floor(self.z)

        obs = {
            "player": {
                "x": self.x, "y": self.y, "z": self.z,
                "yaw": self.yaw, "pitch": self.pitch,
                "subX": sub_x, "subY": sub_y, "subZ": sub_z,
                "motionX": self.vx, "motionY": self.vy, "motionZ": self.vz,
                "onGround": self.on_ground,
                "relGoalX": rel_gx, "relGoalY": rel_gy, "relGoalZ": rel_gz,
                "goalFound": goal_found,
                "health": 20.0
            },
            "grid_local": grid_local,
            "grid_coarse": grid_coarse,
            "entities": []
        }
        return obs

    def step(self, action: dict):
        self.step_count += 1
        mov = action.get("movement", 0)
        jump = action.get("jump", False)
        sprint = action.get("sprint", False)

        yaw_delta = float(action.get("yaw", 0.0))
        self.yaw += yaw_delta

        speed = 0.28 if sprint else 0.21
        yaw_rad = math.radians(self.yaw)

        forward = 0.0
        strafe = 0.0
        if mov in (0, 1, 7): forward += 1.0
        if mov in (3, 4, 5): forward -= 1.0
        if mov in (1, 2, 3): strafe -= 1.0
        if mov in (5, 6, 7): strafe += 1.0

        if forward != 0.0 or strafe != 0.0:
            norm = math.sqrt(forward * forward + strafe * strafe)
            forward /= norm
            strafe /= norm

            ax = (-math.sin(yaw_rad) * forward + math.cos(yaw_rad) * strafe) * speed
            az = (math.cos(yaw_rad) * forward + math.sin(yaw_rad) * strafe) * speed
            self.vx += ax * (1.0 if self.on_ground else 0.2)
            self.vz += az * (1.0 if self.on_ground else 0.2)

        if jump and self.on_ground:
            self.vy = 0.42
            self.on_ground = False
            if sprint or mov in (0, 1, 7):
                self.vx += -math.sin(yaw_rad) * 0.2
                self.vz += math.cos(yaw_rad) * 0.2

        if not self.on_ground:
            self.vy -= 0.08
            self.vy *= 0.98
        else:
            self.vy = 0.0

        drag = 0.6 if self.on_ground else 0.91
        self.vx *= drag
        self.vz *= drag

        new_x = self.x + self.vx
        new_y = self.y + self.vy
        new_z = self.z + self.vz

        # Minecraft 1.8.9 Bounding Box Collision (0.6 width = ±0.28 footprint)
        corners = [
            (new_x, new_z),
            (new_x - 0.28, new_z - 0.28),
            (new_x + 0.28, new_z - 0.28),
            (new_x - 0.28, new_z + 0.28),
            (new_x + 0.28, new_z + 0.28),
        ]

        # 1. Lethal lava collision at Y <= 11.0
        if new_y <= 11.0 or self.world.get_block(int(math.floor(new_x)), int(math.floor(new_y - 0.2)), int(math.floor(new_z))) == 2:
            self.y = 10.5
            self.vx = self.vy = self.vz = 0.0
            self.on_ground = False
            self.died_in_lava = True
            done = True
            reward = -10.0
            return self._get_obs(), reward, done, {
                "furthest_z": self.last_platform_z,
                "died_in_lava": True,
                "frozen_z": self.last_platform_z
            }

        # 2. Platform Landing Check (Y >= 19.0)
        corners = [
            (new_x, new_z), (new_x - 0.28, new_z - 0.28), (new_x + 0.28, new_z - 0.28),
            (new_x - 0.28, new_z + 0.28), (new_x + 0.28, new_z + 0.28)
        ]
        landed_b = 0
        landed_y = None
        if self.vy <= 0.1 and new_y >= 19.0:
            for cy in range(int(math.floor(new_y + 0.5)), int(math.floor(new_y - 1.5)), -1):
                for (cx, cz) in corners:
                    b = self.world.get_block(int(math.floor(cx)), cy, int(math.floor(cz)))
                    if b in (1, 3) and new_y >= cy + 0.65:
                        landed_b = b
                        landed_y = cy + 1.0
                        break
                if landed_b: break

        reward = 0.0
        done = False

        if landed_b in (1, 3):
            self.y = landed_y
            self.vy = 0.0
            self.on_ground = True
            self.x = new_x
            self.z = new_z
            self.last_platform_z = self.z

            # Center-of-block bullseye precision bonus
            sub_x = self.x - math.floor(self.x)
            sub_z = self.z - math.floor(self.z)
            dist_from_center = math.sqrt((sub_x - 0.5)**2 + (sub_z - 0.5)**2)
            precision_bonus = max(0.0, 1.0 - dist_from_center / 0.5) * 3.0

            # ONLY award landing & precision bonus when conquering a NEW platform past spawn (z > 0)!
            # Prevents pogo-stick reward farming on the safe spawn platform.
            fid = (int(math.floor(self.x)), int(round(self.y - 0.5)), int(math.floor(self.z)))
            if fid not in self.visited_footholds and fid[2] > 0:
                self.visited_footholds.add(fid)
                reward += 10.0 + precision_bonus

            delta_z = self.z - self.furthest_z
            if delta_z > 0:
                reward += delta_z * 2.0
                self.furthest_z = self.z

            if landed_b == 3 and self.z >= 58.0:
                reward += 50.0
                done = True
                print(f"  >>> BOT REACHED THE GOAL PLATFORM at z={self.z:.1f}! <<<")
        else:
            self.x = new_x
            self.y = new_y
            self.z = new_z
            self.on_ground = False

        # Kinetic efficiency: penalize wasted sideways drift during airborne jumps
        if not self.on_ground and abs(self.vx) > 0.05:
            reward -= abs(self.vx) * 0.15

        reward -= 0.01

        if self.step_count >= 250:
            done = True

        return self._get_obs(), reward, done, {
            "furthest_z": self.furthest_z,
            "died_in_lava": False,
            "frozen_z": self.furthest_z
        }


def train_parkour_agent(total_episodes: int = 3000, api_url: str = None):
    world = MinecraftParkourWorld()
    env = ParkourEnv(world)

    device = os.environ.get("CAMBIUM_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if (device == "cuda" and torch.cuda.is_available()) else "CPU"

    use_api = bool(api_url)
    if not use_api:
        agent = FastRLAgent(observation_dim=DUAL_GRID_OBS_DIM, device=device, hidden_dim=256)
    else:
        agent = None
        print(f"Connecting to live backend API at {api_url}...")

    print("=" * 65)
    print("Starting PPO Training on Progressive Parkour Map with Dual-Scale 3D CNN")
    print(f"Mode: {'API Streaming (Live Dashboard)' if use_api else 'Direct Engine'}")
    print(f"Device: {device.upper()} ({gpu_name})")
    print(f"Observation Dim: {DUAL_GRID_OBS_DIM} (847 Local + 847 Coarse + 20 Aux)")
    print(f"Goal Platform at z={world.goal_pos[2]:.1f}")
    print("=" * 65)

    os.makedirs(state.LOGS_DIR, exist_ok=True)
    os.makedirs(state.MODELS_DIR, exist_ok=True)

    timestamp_str = time.strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(state.LOGS_DIR, f"training_{timestamp_str}.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("timestamp,tick_interval,loss,policy_loss,value_loss,entropy,total_rewards,avg_reward_per_sample,samples_trained,furthest_z\n")

    recent_distances = []
    recent_rewards = []
    best_z_ever = -999.0
    stage_best_z = {1: -999.0, 2: -999.0, 3: -999.0, 4: -999.0}

    for ep in range(1, total_episodes + 1):
        obs = env.reset()
        ep_reward = 0.0
        done = False
        trajectory = []

        while not done:
            if use_api:
                payload = {
                    "observation": obs,
                    "action_space": state.action_space_config,
                    "bot_name": "ParkourBot"
                }
                res = requests.post(f"{api_url}/predict-action-v0.1", json=payload).json()
                action = res.get("action", {})
            else:
                action = agent.predict_action(obs, {}, bot_name="ParkourBot")

            next_obs, reward, done, info = env.step(action)
            ep_reward += reward

            trajectory.append({
                "tick": env.step_count,
                "x": round(env.x, 3),
                "y": round(env.y, 3),
                "z": round(env.z, 3),
                "vx": round(env.vx, 3),
                "vy": round(env.vy, 3),
                "vz": round(env.vz, 3),
                "on_ground": env.on_ground,
                "jump": bool(action.get("jump", False)),
                "sprint": bool(action.get("sprint", False)),
                "movement": int(action.get("movement", 0)),
                "reward": round(reward, 2)
            })

            if use_api:
                reward_payload = {
                    "bot_name": "ParkourBot",
                    "events": [{"type": "progress", "amount": reward}]
                }
                requests.post(f"{api_url}/add-reward/", json=reward_payload)
            else:
                agent.add_reward("ParkourBot", obs, [{"type": "progress", "amount": reward}])

            obs = next_obs

        recent_distances.append(info["furthest_z"])
        recent_rewards.append(ep_reward)

        # Determine curriculum stage for the 8 slot catalog
        cur_z = info["furthest_z"]
        stage_num = 1
        if cur_z >= 6.0: stage_num = 2
        if cur_z >= 27.0: stage_num = 3
        if cur_z >= 50.0: stage_num = 4

        block_list = [[x, y, z, cat] for (x, y, z), cat in world.blocks.items()
                      if y >= 10 and -3 <= x <= 3 and -3 <= z <= 65]
        sim_data = {
            "episode": ep,
            "stage": stage_num,
            "max_z": round(info["furthest_z"], 2),
            "total_reward": round(ep_reward, 2),
            "goal": list(world.goal_pos),
            "blocks": block_list,
            "frames": trajectory
        }

        # 1. Save Latest Run for current curriculum stage
        try:
            import json
            with open(os.path.join(state.LOGS_DIR, f"sim_stage{stage_num}_latest.json"), "w", encoding="utf-8") as f:
                json.dump(sim_data, f)
        except Exception:
            pass

        # 2. Save Best Run for current curriculum stage
        if info["furthest_z"] > stage_best_z[stage_num]:
            stage_best_z[stage_num] = info["furthest_z"]
            try:
                import json
                with open(os.path.join(state.LOGS_DIR, f"sim_stage{stage_num}_best.json"), "w", encoding="utf-8") as f:
                    json.dump(sim_data, f)
            except Exception:
                pass

        # 3. Only export all-time 3D replay when achieving a new all-time furthest distance record!
        if info["furthest_z"] > best_z_ever:
            best_z_ever = info["furthest_z"]
            if use_api:
                try:
                    requests.post(f"{api_url}/record-simulation", json=sim_data, timeout=5)
                except Exception:
                    pass
            sim_path = os.path.join(state.LOGS_DIR, "last_simulation.json")
            try:
                import json
                with open(sim_path, "w", encoding="utf-8") as f:
                    json.dump(sim_data, f)
            except Exception:
                pass

        if ep % 5 == 0:
            if use_api:
                try:
                    res = requests.post(f"{api_url}/trigger-train").json()
                    train_stats = res.get("stats", {}) if isinstance(res, dict) else {}
                except Exception as e:
                    train_stats = {}
            else:
                train_stats = agent.train(batch_size=32, epochs=4)
                if info["furthest_z"] >= best_z_ever:
                    agent.save(os.path.join(state.MODELS_DIR, "parkour_model_best.pt"))

            avg_dist = float(np.mean(recent_distances[-15:]))
            avg_rew = float(np.mean(recent_rewards[-15:]))

            stage_name = "Stage 1 (Flat)"
            if avg_dist >= 6.0: stage_name = "Stage 2 (2-Block Gaps)"
            if avg_dist >= 15.0: stage_name = "Stage 3 (+1/-1 Height)"
            if avg_dist >= 27.0: stage_name = "Stage 4 (3-Block Sprint)"
            if avg_dist >= 39.0: stage_name = "Stage 5 (4-Block / Corners)"
            if avg_dist >= 50.0: stage_name = "Stage 6 (Pillar Ascent to Goal)"

            loss_val = float(train_stats.get('loss', 0.0)) if isinstance(train_stats, dict) else 0.0
            pol_loss = float(train_stats.get('policy_loss', 0.0)) if isinstance(train_stats, dict) else 0.0
            val_loss = float(train_stats.get('value_loss', 0.0)) if isinstance(train_stats, dict) else 0.0
            ent_val = float(train_stats.get('entropy', 0.0)) if isinstance(train_stats, dict) else 0.0
            samples_t = int(train_stats.get('samples_trained', 0)) if isinstance(train_stats, dict) else 0

            # Write live CSV row for the web dashboard charts
            now_str = time.strftime("%Y-%m-%d %H:%M:%S")
            try:
                with open(csv_path, "a", encoding="utf-8") as f:
                    f.write(f"{now_str},{ep*200},{loss_val:.4f},{pol_loss:.4f},{val_loss:.4f},{ent_val:.4f},{avg_rew:.2f},{avg_rew/max(1, samples_t):.4f},{samples_t},{avg_dist:.2f}\n")
            except Exception:
                pass

            print(f"Episode {ep:3d} | Avg Furthest Z: {avg_dist:5.1f}m | Avg Rew: {avg_rew:6.2f} | Stage: {stage_name} | Loss: {loss_val:.4f}")

    print("=" * 65)
    print("Training Complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--api", type=str, default=None, help="Backend URL (e.g. http://localhost:8000)")
    args = parser.parse_args()

    train_parkour_agent(total_episodes=args.episodes, api_url=args.api)
