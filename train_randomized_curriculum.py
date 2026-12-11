"""
train_randomized_curriculum.py — Anti-Overfitting Procedural Parkour Training
Trains dual-scale Conv3d PPO agent on dynamically generated courses with randomized
1-block, 2-block, and 3-block gaps, variable platform sizes, elevation changes, and
lateral offsets to prevent memorization and force generalization from 3D voxel vision.
"""

import sys
import os
import time
import math
import random
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))
from fast_rl_model import FastRLAgent, DUAL_GRID_OBS_DIM, GRID_VOXELS, DUAL_GRID_SIZE
import state


class ProceduralParkourWorld:
    """
    Procedurally generated parkour course that randomizes gap lengths, platform sizes,
    and heights every episode so the network cannot overfit to fixed coordinates.
    """
    def __init__(self, seed: int = None, difficulty: int = 1):
        self.rng = random.Random(seed)
        self.difficulty = difficulty
        self.blocks = {}
        self.goal_pos = [0.0, 20.0, 45.0]
        self.platforms = []
        self._generate_course()

    def get_block(self, x: int, y: int, z: int) -> int:
        return self.blocks.get((int(x), int(y), int(z)), 0)

    def _set_block(self, x: int, y: int, z: int, cat: int):
        self.blocks[(int(x), int(y), int(z))] = cat

    def _fill(self, x1: int, y1: int, z1: int, x2: int, y2: int, z2: int, cat: int):
        for x in range(min(x1, x2), max(x1, x2) + 1):
            for y in range(min(y1, y2), max(y1, y2) + 1):
                for z in range(min(z1, z2), max(z1, z2) + 1):
                    self._set_block(x, y, z, cat)

    def _generate_course(self):
        # 1. Solid Bedrock underneath lava at Y=8..9
        self._fill(-10, 8, -5, 10, 9, 85, 1)

        # 2. Lethal Lava pit at Y=10
        self._fill(-10, 10, -5, 10, 10, 85, 2)

        # 3. Spawn Platform (3x3 at Y=20, Z=-2 to 0) with back wall
        self._fill(-1, 20, -2, 1, 20, 0, 1)
        self._fill(-1, 21, -2, 1, 22, -2, 1) # Back wall prevents falling backwards
        self.platforms.append({"idx": 0, "x": 0, "y": 20, "z": 0, "len": 3, "gap": 0})

        curr_x = 0
        curr_y = 20
        curr_z = 0

        # Number of procedural platforms based on difficulty
        num_platforms = 14 if self.difficulty == 1 else 18

        for i in range(1, num_platforms + 1):
            if self.difficulty == 1:
                # Stage 1: Random mixture of 1-block, 2-block, and 3-block flat gaps!
                gap = self.rng.choice([1, 2, 2, 3])
                dy = 0
                dx = 0
            elif self.difficulty == 2:
                # Stage 2: Randomized gaps with height elevation changes (+1 / -1)
                gap = self.rng.choice([1, 2, 3])
                dy = self.rng.choice([-1, 0, 1])
                dx = 0
            elif self.difficulty == 3:
                # Stage 3: Randomized gaps with lateral offsets (sideways jumps)
                gap = self.rng.choice([1, 2, 3])
                dy = self.rng.choice([-1, 0, 1])
                dx = self.rng.choice([-1, 0, 1])
            else:
                # Stage 4: Full Master parkour challenge
                gap = self.rng.choice([1, 2, 3, 3])
                dy = self.rng.choice([-1, 0, 0, 1])
                dx = self.rng.choice([-1, 0, 1])

            # Keep within arena bounds
            curr_x = max(-2, min(2, curr_x + dx))
            curr_y = max(18, min(23, curr_y + dy))
            curr_z += gap

            # Platform depth (1 or 2 blocks along Z) & width
            p_len = self.rng.choice([1, 2])
            for l in range(p_len):
                self._set_block(curr_x, curr_y, curr_z + l, 1)

            self.platforms.append({
                "idx": i, "x": curr_x, "y": curr_y, "z": curr_z,
                "len": p_len, "gap": gap
            })
            curr_z += (p_len - 1)

        # 4. Victory Goal Platform (3x3 Gold Blocks at the end)
        goal_z = curr_z + 2
        self._fill(curr_x - 1, curr_y, goal_z, curr_x + 1, curr_y, goal_z + 2, 3)
        self.goal_pos = [float(curr_x), float(curr_y), float(goal_z + 1)]


class ProceduralParkourEnv:
    """
    Simulation environment featuring Minecraft 1.8.9 kinematic physics,
    2-tick jump buffering, and immediate lava distance freezing.
    """
    def __init__(self, world: ProceduralParkourWorld):
        self.world = world
        self.x = 0.0
        self.y = 21.0
        self.z = -1.0
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.yaw = 0.0
        self.pitch = 0.0
        self.on_ground = True
        self.step_count = 0
        self.furthest_z = self.z
        self.last_platform_z = self.z
        self.died_in_lava = False
        self.jump_buffer = 0
        self.reached_footholds = set()

    def reset(self, new_world: ProceduralParkourWorld = None):
        if new_world is not None:
            self.world = new_world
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
        self.died_in_lava = False
        self.jump_buffer = 0
        self.reached_footholds = set([(0, 20, 0), (0, 20, -1)])
        return self._get_obs()

    def _get_obs(self):
        # 1. Local Grid: 11 x 7 x 11 centered on player
        grid_local = []
        px = int(math.floor(self.x))
        py = int(math.floor(self.y))
        pz = int(math.floor(self.z))

        for dz in range(-5, 6):
            for dy in range(-3, 4):
                for dx in range(-5, 6):
                    grid_local.append(self.world.get_block(px + dx, py + dy, pz + dz))

        # 2. Coarse Grid: 11 x 7 x 11 with 3x3x3 priority pooling
        grid_coarse = []
        rel_gx, rel_gy, rel_gz = 0.0, 0.0, 0.0
        goal_found = False
        best_goal_dist = 999.0

        for bz in range(-5, 6):
            for by in range(-3, 4):
                for bx in range(-5, 6):
                    startX = px + bx * 3
                    startY = py + by * 3
                    startZ = pz + bz * 3

                    has_goal = False
                    has_solid = False
                    has_hazard = False

                    for ox in range(3):
                        for oy in range(3):
                            for oz in range(3):
                                cat = self.world.get_block(startX + ox, startY + oy, startZ + oz)
                                if cat == 3:
                                    has_goal = True
                                    dx_g = (startX + ox) + 0.5 - self.x
                                    dy_g = (startY + oy) + 0.5 - self.y
                                    dz_g = (startZ + oz) + 0.5 - self.z
                                    d = math.sqrt(dx_g*dx_g + dy_g*dy_g + dz_g*dz_g)
                                    if d < best_goal_dist:
                                        best_goal_dist = d
                                        rel_gx, rel_gy, rel_gz = dx_g, dy_g, dz_g
                                        goal_found = True
                                elif cat == 1:
                                    has_solid = True
                                elif cat == 2:
                                    has_hazard = True

                    if has_goal: pooled = 3
                    elif has_solid: pooled = 1
                    elif has_hazard: pooled = 2
                    else: pooled = 0
                    grid_coarse.append(pooled)

        sub_x = self.x - math.floor(self.x)
        sub_y = self.y - math.floor(self.y)
        sub_z = self.z - math.floor(self.z)

        return {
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
        if mov in (1, 2, 3): strafe += 1.0
        if mov in (5, 6, 7): strafe -= 1.0

        if forward != 0.0 or strafe != 0.0:
            norm = math.sqrt(forward * forward + strafe * strafe)
            forward /= norm
            strafe /= norm

            ax = (-math.sin(yaw_rad) * forward + math.cos(yaw_rad) * strafe) * speed
            az = (math.cos(yaw_rad) * forward + math.sin(yaw_rad) * strafe) * speed
            self.vx += ax * (1.0 if self.on_ground else 0.2)
            self.vz += az * (1.0 if self.on_ground else 0.2)

        # 2-tick jump buffering (spacebar hold mechanics)
        if jump:
            self.jump_buffer = 2
        elif self.jump_buffer > 0:
            self.jump_buffer -= 1

        if (self.jump_buffer > 0) and self.on_ground:
            self.vy = 0.42
            self.on_ground = False
            self.jump_buffer = 0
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

        # 1. Lethal lava collision (halts at Y=10.5, freezes furthest Z)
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

        # 2. Platform Landing Check (bounding box corners)
        corners = [
            (new_x, new_z), (new_x - 0.28, new_z - 0.28), (new_x + 0.28, new_z - 0.28),
            (new_x - 0.28, new_z + 0.28), (new_x + 0.28, new_z + 0.28)
        ]
        landed_b = 0
        landed_y = None
        if self.vy <= 0.1 and new_y >= 17.0:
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

            # ONLY award foothold bonus & precision bonus when conquering a NEW platform past spawn (z > 0)!
            # Prevents pogo-stick reward farming on the safe spawn platform.
            foothold_id = (int(math.floor(self.x)), int(round(self.y - 0.5)), int(math.floor(self.z)))
            if foothold_id not in self.reached_footholds and foothold_id[2] > 0:
                self.reached_footholds.add(foothold_id)
                reward += 10.0 + precision_bonus

            delta_z = self.z - self.furthest_z
            if delta_z > 0:
                self.furthest_z = self.z

            if landed_b == 3 and self.z >= (self.world.goal_pos[2] - 2.0):
                reward += 50.0
                done = True
                print(f"  >>> 🏆 BOT REACHED THE GOAL PLATFORM at z={self.z:.1f}! <<<")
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


def train_procedural_parkour(total_episodes: int = 3000, device: str = None):
    """
    Main training loop for anti-overfitting procedural parkour.
    Every episode regenerates a fresh randomized course with variable gap lengths.
    """
    if device is None:
        device = os.environ.get("CAMBIUM_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

    gpu_name = torch.cuda.get_device_name(0) if (device == "cuda" and torch.cuda.is_available()) else "CPU"
    agent = FastRLAgent(observation_dim=DUAL_GRID_OBS_DIM, device=device, hidden_dim=256)

    print("=" * 68)
    print("Anti-Overfitting Procedural Parkour Training (Dual-Scale 3D Conv3d)")
    print(f"Device: {device.upper()} ({gpu_name})")
    print("Curriculum: Dynamic Procedural Generation (1, 2, and 3-Block Randomized Gaps)")
    print("=" * 68)

    os.makedirs(state.LOGS_DIR, exist_ok=True)
    os.makedirs(state.MODELS_DIR, exist_ok=True)

    timestamp_str = time.strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(state.LOGS_DIR, f"training_procedural_{timestamp_str}.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("timestamp,tick_interval,loss,policy_loss,value_loss,entropy,total_rewards,avg_reward_per_sample,samples_trained,furthest_z\n")

    recent_distances = []
    recent_rewards = []
    best_z_ever = -999.0
    stage_best_z = {1: -999.0, 2: -999.0, 3: -999.0, 4: -999.0}

    for ep in range(1, total_episodes + 1):
        # 1. Progressive Difficulty Staging (scaled for 3,000 episodes):
        # Ep 1-800: Stage 1 (Randomized 1, 2, 3 flat gaps)
        # Ep 801-1600: Stage 2 (Randomized gaps + Elevation variations +1 / -1)
        # Ep 1601-2400: Stage 3 (Randomized gaps + Lateral / diagonal jumps)
        # Ep 2401-3000: Stage 4 (Full Master parkour)
        if ep <= 800:
            diff = 1
        elif ep <= 1600:
            diff = 2
        elif ep <= 2400:
            diff = 3
        else:
            diff = 4

        # Regenerate procedural world with a new random seed every episode!
        world = ProceduralParkourWorld(seed=ep * 1337 + 42, difficulty=diff)
        env = ProceduralParkourEnv(world)
        obs = env.reset()

        ep_reward = 0.0
        done = False
        trajectory = []
        jumps_taken = 0

        while not done:
            action = agent.predict_action(obs, {}, bot_name="ParkourBot")
            if action.get("jump"):
                jumps_taken += 1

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

            agent.add_reward("ParkourBot", obs, [{"type": "progress", "amount": reward}])
            obs = next_obs

        recent_distances.append(info["furthest_z"])
        recent_rewards.append(ep_reward)

        block_list = [[x, y, z, cat] for (x, y, z), cat in world.blocks.items()
                      if y >= 10 and -4 <= x <= 4 and -3 <= z <= (world.goal_pos[2] + 4)]
        sim_data = {
            "episode": ep,
            "stage": diff,
            "max_z": round(info["furthest_z"], 2),
            "total_reward": round(ep_reward, 2),
            "goal": list(world.goal_pos),
            "blocks": block_list,
            "frames": trajectory
        }

        # 1. Always record the Latest Run for this specific curriculum stage
        latest_slot_path = os.path.join(state.LOGS_DIR, f"sim_stage{diff}_latest.json")
        try:
            import json
            with open(latest_slot_path, "w", encoding="utf-8") as f:
                json.dump(sim_data, f)
        except Exception:
            pass

        # 2. Record the Best Run for this specific curriculum stage
        if info["furthest_z"] > stage_best_z[diff]:
            stage_best_z[diff] = info["furthest_z"]
            best_slot_path = os.path.join(state.LOGS_DIR, f"sim_stage{diff}_best.json")
            try:
                import json
                with open(best_slot_path, "w", encoding="utf-8") as f:
                    json.dump(sim_data, f)
            except Exception:
                pass

        # 3. Record all-time best simulation for backward compatibility
        if info["furthest_z"] > best_z_ever:
            best_z_ever = info["furthest_z"]
            sim_path = os.path.join(state.LOGS_DIR, "last_simulation.json")
            try:
                import json
                with open(sim_path, "w", encoding="utf-8") as f:
                    json.dump(sim_data, f)
            except Exception:
                pass

        # Train PPO every 5 episodes
        if ep % 5 == 0:
            train_stats = agent.train(batch_size=32, epochs=4)
            if info["furthest_z"] >= best_z_ever:
                agent.save(os.path.join(state.MODELS_DIR, "parkour_randomized_best.pt"))

            avg_dist = float(np.mean(recent_distances[-15:]))
            avg_rew = float(np.mean(recent_rewards[-15:]))
            loss_val = float(train_stats.get('loss', 0.0))
            pol_loss = float(train_stats.get('policy_loss', 0.0))
            val_loss = float(train_stats.get('value_loss', 0.0))
            ent_val = float(train_stats.get('entropy', 0.0))
            samples_t = int(train_stats.get('samples_trained', 0))

            diff_names = {
                1: "Stage 1 (Random Flat 1-2-3 Gaps)",
                2: "Stage 2 (+1/-1 Height Shifts)",
                3: "Stage 3 (Sideways / Diagonal Jumps)",
                4: "Stage 4 (Master Parkour)"
            }

            now_str = time.strftime("%Y-%m-%d %H:%M:%S")
            try:
                with open(csv_path, "a", encoding="utf-8") as f:
                    f.write(f"{now_str},{ep*200},{loss_val:.4f},{pol_loss:.4f},{val_loss:.4f},{ent_val:.4f},{avg_rew:.2f},{avg_rew/max(1, samples_t):.4f},{samples_t},{avg_dist:.2f}\n")
            except Exception:
                pass

            print(f"Ep {ep:3d} | Difficulty: {diff_names[diff]} | Avg Reach: {avg_dist:5.1f}m | Jumps: {jumps_taken} | Loss: {loss_val:.4f}")

    print("=" * 68)
    print("Procedural Parkour Training Complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3000, help="Total episodes to train")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu")
    args = parser.parse_args()

    train_procedural_parkour(total_episodes=args.episodes, device=args.device)
