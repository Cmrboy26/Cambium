#pragma once

#include "minecraft_sim/bridge_building.hpp"
#include "minecraft_sim/projectiles.hpp"

#include <climits>

namespace minecraft_sim {

enum class BridgeOutcome : std::uint8_t { ongoing, team0, team1, draw };
enum class BridgeHotbarItem : std::uint8_t { empty, sword, bow, pickaxe, blocks, golden_apple };

struct BridgeKitConfig {
    int blocks = 0;
    int golden_apples = 0;
    bool explicit_hotbar = false;
    int slot_count = 0;
    BridgeHotbarItem slots[9]{};
    WeaponItem pickaxe = WeaponItem::diamond_pickaxe;
};

struct BridgePlayerKit {
    int blocks = 0;
    int golden_apples = 0;
    int arrows = 0;
    int arrow_refill_elapsed = 0;
    int selected_slot = 0;
    BridgeBuildState building;
};

using ItemKitConfig = BridgeKitConfig;
using ItemKitState = BridgePlayerKit;
using ItemBuildRules = BridgeBuildRules;
using ItemHotbarItem = BridgeHotbarItem;

struct ItemProgressState {
    int eating_remaining = 0;
    int eating_duration = 32;
    float mining_progress = 0.0F;
    int use_delay = 0;
    int mining_delay = 0;
};

MCSIM_HD inline ItemProgressState itemProgressState(const PlayerState& player, const ItemKitState& kit) {
    return {player.golden_apple_use_ticks, 32, kit.building.break_progress,
            kit.building.use_delay, kit.building.break_delay};
}

struct BridgeMatchRules {
    Aabb goals[2]{};
    double void_y = -64.0;
    int goals_to_win = 5;
    int max_ticks = 18000;
    int cage_ticks = 60;
    int arrow_refill_ticks = 0;
    BridgeKitConfig kits[2]{};
    BridgeBuildRules building;
    bool persist_blocks_on_goal = true;
};

struct BridgeMatchState {
    int scores[2]{};
    int ticks = 0;
    int cage_remaining = 0;
    int respawn_age[2]{};
    BridgePlayerKit kits[2]{};
    std::uint64_t episodes = 0;
    BridgeOutcome outcome = BridgeOutcome::ongoing;
};

struct BridgeInitialPlayers {
    PlayerState players[2]{};
};

struct BridgeTickEvents {
    bool advanced = false;
    bool died[2]{};
    bool scored[2]{};
    bool respawn[2]{};
    bool placed[2]{};
    bool broke[2]{};
    AttackOutcome attacks[2]{};
    WeaponItem attack_weapons[2]{};
    TerrainEdit terrain_edits[2]{};
    bool round_reset = false;
    bool terminated = false;
    BridgeOutcome outcome = BridgeOutcome::ongoing;
};

MCSIM_HD inline BridgeMatchState initialBridgeMatch(const BridgeMatchRules& rules) {
    BridgeMatchState state;
    state.cage_remaining = rules.cage_ticks;
    return state;
}

MCSIM_HD inline void resetBridgeKit(BridgeMatchState& state, const BridgeMatchRules& rules,
                                    const PlayerState& initial, int player) {
    state.kits[player] = {rules.kits[player].blocks, rules.kits[player].golden_apples,
                          initial.ordinary_arrow_count, 0, initial.selected_weapon_slot, {}};
}

MCSIM_HD inline WeaponItem bridgeReservedWeapon(const BridgeKitConfig& kit, const BridgePlayerKit& inventory, int slot) {
    if (!kit.explicit_hotbar || slot < 0 || slot >= kit.slot_count) return WeaponItem::unarmed;
    switch (kit.slots[slot]) {
    case BridgeHotbarItem::pickaxe: return kit.pickaxe;
    case BridgeHotbarItem::blocks: return inventory.blocks > 0 ? WeaponItem::bridge_blocks : WeaponItem::unarmed;
    case BridgeHotbarItem::golden_apple: return inventory.golden_apples > 0 ? WeaponItem::golden_apple : WeaponItem::unarmed;
    default: return WeaponItem::unarmed;
    }
}

MCSIM_HD inline void initializeBridgeHeldItem(PlayerState& player, const BridgeKitConfig& kit,
                                               const BridgePlayerKit& inventory) {
    const int slot = player.selected_weapon_slot;
    if (!kit.explicit_hotbar || slot < 0 || slot >= kit.slot_count
        || kit.slots[slot] == BridgeHotbarItem::sword || kit.slots[slot] == BridgeHotbarItem::bow) return;
    player.weapon = bridgeReservedWeapon(kit, inventory, slot);
    const auto attributes = weaponAttributes(player.weapon);
    player.attack_damage = attributes.damage;
    player.attack_speed = attributes.speed;
}

// Custom refill ordering: docs/bridge_mode_v1.md, Provisional Rules and Reset Matrix.
MCSIM_HD inline void tickBridgeKit(BridgePlayerKit& kit, PlayerState& player, BowState& bow,
                                   int arrows_before_tick, int refill_ticks) {
    if (bow.ordinary_arrows > 0 || refill_ticks <= 0 || arrows_before_tick > 0) {
        kit.arrow_refill_elapsed = 0;
    } else if (++kit.arrow_refill_elapsed >= refill_ticks) {
        bow.ordinary_arrows = 1;
        kit.arrow_refill_elapsed = 0;
    }
    player.ordinary_arrow_count = bow.ordinary_arrows;
    kit.arrows = bow.ordinary_arrows;
    kit.selected_slot = player.selected_weapon_slot;
}

MCSIM_HD inline Controls bridgeControls(const BridgeMatchState& state, Controls inputs) {
    if (state.cage_remaining <= 0) return inputs;
    Controls locked;
    locked.yaw_delta = inputs.yaw_delta;
    locked.pitch_delta = inputs.pitch_delta;
    return locked;
}

MCSIM_HD inline BridgeTickEvents finishBridgeTick(const BridgeMatchRules& rules, BridgeMatchState& state,
                                                  const PlayerState (&players)[2]) {
    BridgeTickEvents events;
    if (state.outcome != BridgeOutcome::ongoing || rules.goals_to_win <= 0
        || rules.max_ticks <= 0 || rules.cage_ticks < 0 || rules.arrow_refill_ticks < 0) return events;
    events.advanced = true;
    if (state.cage_remaining == 0) {
        for (int player = 0; player < 2; ++player) {
            if (state.respawn_age[player] < INT_MAX) ++state.respawn_age[player];
        }
    }
    for (int player = 0; player < 2; ++player) {
        events.died[player] = !players[player].alive() || players[player].position.y < rules.void_y;
        events.scored[player] = !events.died[player] && players[player].bounds().intersects(rules.goals[1 - player]);
        if (events.scored[player]) ++state.scores[player];
    }
    ++state.ticks;
    if (state.cage_remaining > 0) --state.cage_remaining;

    const bool first_won = state.scores[0] >= rules.goals_to_win;
    const bool second_won = state.scores[1] >= rules.goals_to_win;
    if (first_won && second_won) state.outcome = BridgeOutcome::draw;
    else if (first_won) state.outcome = BridgeOutcome::team0;
    else if (second_won) state.outcome = BridgeOutcome::team1;
    else if (state.ticks >= rules.max_ticks) {
        state.outcome = state.scores[0] == state.scores[1] ? BridgeOutcome::draw
            : state.scores[0] > state.scores[1] ? BridgeOutcome::team0 : BridgeOutcome::team1;
    }

    events.outcome = state.outcome;
    events.terminated = state.outcome != BridgeOutcome::ongoing;
    if (events.terminated) return events;
    events.round_reset = events.scored[0] || events.scored[1];
    if (events.round_reset) state.cage_remaining = rules.cage_ticks;
    else {
        events.respawn[0] = events.died[0];
        events.respawn[1] = events.died[1];
    }
    return events;
}

MCSIM_HD inline void clearBridgePlayerProjectiles(ProjectileWorldState& projectiles, int player) {
    for (int slot = 0; projectiles.arrows && slot < projectiles.arrow_capacity; ++slot) {
        if (projectiles.arrows[slot].owner == player) projectiles.arrows[slot] = {};
    }
    for (int slot = 0; projectiles.wind_charges && slot < projectiles.wind_charge_capacity; ++slot) {
        if (projectiles.wind_charges[slot].owner == player) projectiles.wind_charges[slot] = {};
    }
    for (int slot = 0; projectiles.thrown_items && slot < projectiles.thrown_item_capacity; ++slot) {
        if (projectiles.thrown_items[slot].owner == player) projectiles.thrown_items[slot] = {};
    }
}

MCSIM_HD inline void restoreBridgePlayer(WorldView world, ProjectileWorldState& projectiles,
                                         const PlayerState& initial, int player) {
    auto& current = world.player(player).state();
    const auto random = current.random;
    current = initial;
    current.random = random;
    current.golden_apple_use_ticks = 0;
    current.golden_apple_regeneration_ticks = 0;
    current.golden_apple_absorption_ticks = 0;
    current.golden_apple_consumed = false;
    world.clearInputs(player);
    projectiles.bows[player] = {};
    projectiles.bows[player].ordinary_arrows = current.ordinary_arrow_count;
}

MCSIM_HD inline void respawnBridgePlayer(WorldView world, ProjectileWorldState& projectiles,
                                         const PlayerState& initial, int player) {
    clearBridgePlayerProjectiles(projectiles, player);
    restoreBridgePlayer(world, projectiles, initial, player);
}

MCSIM_HD inline void resetBridgeRound(WorldView world, ProjectileWorldState& projectiles,
                                      const PlayerState (&initial)[2], bool persist_blocks_on_goal) {
    const auto random = projectiles.random;
    resetProjectileWorld(projectiles, 0);
    projectiles.random = random;
    for (int player = 0; player < 2; ++player) restoreBridgePlayer(world, projectiles, initial[player], player);
    world.blocks().resetPlacedBlocks(TerrainReset::round, persist_blocks_on_goal);
}

MCSIM_HD inline void resetBridgeMatch(WorldView world, ProjectileWorldState& projectiles,
                                      const PlayerState (&initial)[2], const BridgeMatchRules& rules,
                                      BridgeMatchState& state, std::uint64_t seed) {
    const auto episode = state.episodes;
    state = initialBridgeMatch(rules);
    state.episodes = episode + 1;
    const auto episode_seed = seed + episode * 1000033ULL;
    const auto previous_world = world.state();
    world.mutableState() = {};
    world.mutableState().natural_regeneration = previous_world.natural_regeneration;
    world.mutableState().simulate_food = previous_world.simulate_food;
    world.mutableState().simulate_fall_damage = previous_world.simulate_fall_damage;
    world.mutableState().difficulty = previous_world.difficulty;
    resetProjectileWorld(projectiles, episode_seed);
    for (int player = 0; player < 2; ++player) {
        restoreBridgePlayer(world, projectiles, initial[player], player);
        resetBridgeKit(state, rules, initial[player], player);
        initializeBridgeHeldItem(world.player(player).state(), rules.kits[player], state.kits[player]);
        world.player(player).state().random.setSeed(episode_seed + std::uint64_t(player) * 1000003ULL);
    }
    world.blocks().resetPlacedBlocks(TerrainReset::match);
}

MCSIM_HD inline BridgeTickEvents finishBridgeWorldTick(WorldView world, ProjectileWorldState& projectiles,
                                                       const PlayerState (&initial)[2],
                                                       const BridgeMatchRules& rules, BridgeMatchState& state,
                                                       bool preserve_final_state = false) {
    if (world.playerCount() != 2) return BridgeTickEvents();
    const PlayerState players[2]{world.player(0).state(), world.player(1).state()};
    const int previous_cage = state.cage_remaining;
    auto events = finishBridgeTick(rules, state, players);
    if (!events.advanced || events.terminated) return events;
    if (preserve_final_state) {
        if (events.round_reset) state.cage_remaining = previous_cage > 0 ? previous_cage - 1 : 0;
        events.round_reset = false;
        events.respawn[0] = false;
        events.respawn[1] = false;
        return events;
    }
    if (events.round_reset) {
        resetBridgeRound(world, projectiles, initial, rules.persist_blocks_on_goal);
        for (int player = 0; player < 2; ++player) {
            state.respawn_age[player] = 0;
            resetBridgeKit(state, rules, initial[player], player);
            initializeBridgeHeldItem(world.player(player).state(), rules.kits[player], state.kits[player]);
        }
    }
    else {
        for (int player = 0; player < 2; ++player) {
            if (events.respawn[player]) {
                respawnBridgePlayer(world, projectiles, initial[player], player);
                state.respawn_age[player] = 0;
                resetBridgeKit(state, rules, initial[player], player);
                initializeBridgeHeldItem(world.player(player).state(), rules.kits[player], state.kits[player]);
            }
        }
    }
    return events;
}

struct ItemTickEvents {
    bool advanced = false;
    bool placed[2]{};
    bool broke[2]{};
    TerrainEdit terrain_edits[2]{};
};

MCSIM_HD inline ItemTickEvents processItemWorldTick(WorldView world, ProjectileWorldState& projectiles,
                                                    const ItemKitConfig (&configs)[2], const ItemBuildRules& building_rules,
                                                    ItemKitState (&kits)[2], int arrow_refill_ticks = 0,
                                                    bool caged = false) {
    if (world.playerCount() != 2 || arrow_refill_ticks < 0 || !validBridgeBuildRules(building_rules)
        || (building_rules.enabled && !world.blocks().overlay)) return ItemTickEvents();
    const bool movement_locked[2]{caged, caged};
    Vec3 locked_positions[2]{};
    int arrows_before_tick[2]{};
    bool placed[2]{}, broken[2]{};
    int target_overrides[2]{-2, -2};
    bool block_overrides[2]{}, reset_attack[2]{}, suppress_attacks[2]{};
    TerrainEdit edits[2]{};
    // Bridge action ordering: docs/bridge_mode_v1.md, Tick And Outcome Ordering.
    // Minecraft 26.3: Minecraft.startUseItem/handleKeybinds (1698-1700, 1972-1973).
    for (int player = 0; player < 2; ++player) {
        arrows_before_tick[player] = projectiles.bows[player].ordinary_arrows;
        locked_positions[player] = world.player(player).state().position;
        auto controls = world.queuedInput(player);
        if (caged) {
            Controls locked;
            locked.yaw_delta = controls.yaw_delta;
            locked.pitch_delta = controls.pitch_delta;
            controls = locked;
        }
        const auto& kit = configs[player];
        auto& building = kits[player].building;
        if (building.use_delay > 0) --building.use_delay;
        const int slot = controls.select_weapon ? controls.selected_slot : world.player(player).state().selected_weapon_slot;
        // Minecraft 26.3: Minecraft.handleKeybinds (1939-1973); LivingEntity.updatingUsingItem (3428-3436).
        auto& actor = world.player(player).state();
        const bool was_eating = actor.golden_apple_use_ticks > 0;
        const bool same_slot = !controls.select_weapon || controls.selected_slot == actor.selected_weapon_slot;
        const bool apple_selected = kit.explicit_hotbar && slot >= 0 && slot < kit.slot_count
            && kit.slots[slot] == BridgeHotbarItem::golden_apple;
        if (was_eating && (!controls.use_item || !same_slot || !apple_selected || !actor.alive())) {
            actor.golden_apple_use_ticks = 0;
            controls.attack = false;
            controls.use_item = false;
        }
        if (kit.explicit_hotbar) {
            if (slot < 0 || slot >= kit.slot_count) {
                controls.select_weapon = false;
                controls.attack = false;
                controls.use_item = false;
                cancelBridgeBreaking(building);
            } else if (kit.slots[slot] == BridgeHotbarItem::pickaxe || kit.slots[slot] == BridgeHotbarItem::blocks) {
                const auto desired = bridgeReservedWeapon(kit, kits[player], slot);
                if (controls.select_weapon || actor.weapon != desired) {
                    controls.select_weapon = true;
                    controls.selected_slot = slot;
                    controls.weapon = desired;
                }
                auto source = world.player(player).state();
                source.yaw += controls.yaw_delta;
                source.pitch = static_cast<float>(maximum(-90.0, minimum(90.0, source.pitch + controls.pitch_delta)));
                if (kit.slots[slot] == BridgeHotbarItem::blocks) {
                    cancelBridgeBreaking(building);
                    if (building_rules.enabled && controls.use_item && building.use_delay == 0) {
                        building.use_delay = 4;
                        const auto target = bridgeInteractionTarget(world, player, source,
                            building_rules.block_range, building_rules.entity_range);
                        placed[player] = placeBridgeBlock(world, target, building_rules, player,
                                                          kits[player].blocks, edits[player]);
                    }
                } else if (controls.attack) {
                    const auto target = bridgeInteractionTarget(world, player, source,
                        building_rules.block_range, building_rules.entity_range);
                    target_overrides[player] = target.kind == BridgeTargetKind::entity ? target.entity : -1;
                    block_overrides[player] = target.kind == BridgeTargetKind::block;
                    suppress_attacks[player] = block_overrides[player];
                    const bool eligible = actor.alive() && actor.attack_miss_time <= 1
                        && !actor.using_shield && !actor.using_bow && !was_eating;
                    if (eligible && target.kind == BridgeTargetKind::block) {
                        broken[player] = breakBridgeBlock(world, target, building_rules, building, player, kit.pickaxe);
                        reset_attack[player] = true;
                    } else if (eligible || !actor.alive()) {
                        cancelBridgeBreaking(building);
                    }
                    if (broken[player]) edits[player] = {TerrainEditAction::remove,
                        target.block.x, target.block.y, target.block.z};
                } else {
                    cancelBridgeBreaking(building);
                }
                if (kit.slots[slot] == BridgeHotbarItem::blocks) controls.attack = false;
                controls.use_item = false;
            } else {
                cancelBridgeBreaking(building);
                if (kit.slots[slot] == BridgeHotbarItem::golden_apple || kit.slots[slot] == BridgeHotbarItem::empty) {
                    const auto desired = bridgeReservedWeapon(kit, kits[player], slot);
                    if (controls.select_weapon || actor.weapon != desired) {
                        controls.select_weapon = true;
                        controls.selected_slot = slot;
                        controls.weapon = desired;
                    }
                }
                if (kit.slots[slot] == BridgeHotbarItem::golden_apple) {
                    controls.attack = false;
                    // Minecraft 26.3: Consumable.startConsuming/consumeTicks (61-73, 101-103).
                    if (controls.use_item && actor.alive() && kits[player].golden_apples > 0
                        && actor.golden_apple_use_ticks == 0 && !actor.using_shield
                        && !projectiles.bows[player].using_bow
                        && (!building_rules.enabled || building.use_delay == 0)) {
                        actor.golden_apple_use_ticks = 32;
                        if (building_rules.enabled) building.use_delay = 4;
                    }
                    controls.use_item = false;
                } else if (building_rules.enabled && controls.use_item) {
                    const auto actor = world.player(player);
                    const auto& player_state = actor.state();
                    const bool same_slot = !controls.select_weapon || controls.selected_slot == player_state.selected_weapon_slot;
                    const bool ongoing = same_slot && (projectiles.bows[player].using_bow || player_state.using_shield);
                    if (!ongoing && building.use_delay > 0) controls.use_item = false;
                    else if (!ongoing) building.use_delay = 4;
                }
            }
        }
        world.player(player).setInputs(controls);
        if (caged && projectiles.bows[player].using_bow) {
            processBowCommand(world, world.math(), player, BowCommand::cancel, projectiles);
        }
    }
    processWorldTick(world, projectiles, movement_locked, target_overrides, block_overrides, reset_attack,
                     suppress_attacks);
    if (caged) {
        for (int player = 0; player < 2; ++player) {
            world.player(player).state().position = locked_positions[player];
            world.player(player).state().velocity = {};
        }
    }
    for (int player = 0; player < 2; ++player) {
        if (world.player(player).state().golden_apple_consumed && kits[player].golden_apples > 0) {
            --kits[player].golden_apples;
        }
        const int slot = world.player(player).state().selected_weapon_slot;
        if (configs[player].explicit_hotbar && slot >= 0 && slot < configs[player].slot_count
            && (configs[player].slots[slot] == BridgeHotbarItem::blocks
                || configs[player].slots[slot] == BridgeHotbarItem::golden_apple)) {
            world.player(player).equipWeapon(bridgeReservedWeapon(configs[player], kits[player], slot));
        }
        tickBridgeKit(kits[player], world.player(player).state(), projectiles.bows[player],
                      arrows_before_tick[player], arrow_refill_ticks);
    }
    ItemTickEvents events;
    events.advanced = true;
    for (int player = 0; player < 2; ++player) {
        events.placed[player] = placed[player];
        events.broke[player] = broken[player];
        events.terrain_edits[player] = edits[player];
    }
    return events;
}

MCSIM_HD inline BridgeTickEvents processBridgeWorldTick(WorldView world, ProjectileWorldState& projectiles,
                                                        const PlayerState (&initial)[2],
                                                        const BridgeMatchRules& rules, BridgeMatchState& state,
                                                        int external_cutoff = 0) {
    if (state.outcome != BridgeOutcome::ongoing || rules.goals_to_win <= 0
        || rules.max_ticks <= 0 || rules.cage_ticks < 0) return BridgeTickEvents();
    const auto item_events = processItemWorldTick(world, projectiles, rules.kits, rules.building, state.kits,
                                                   rules.arrow_refill_ticks, state.cage_remaining > 0);
    if (!item_events.advanced) return BridgeTickEvents();
    const AttackOutcome attacks[2]{world.player(0).state().last_attack, world.player(1).state().last_attack};
    const WeaponItem attack_weapons[2]{world.player(0).state().weapon, world.player(1).state().weapon};
    const bool preserve_final_state = external_cutoff > 0 && state.ticks >= external_cutoff - 1;
    auto events = finishBridgeWorldTick(world, projectiles, initial, rules, state, preserve_final_state);
    for (int player = 0; player < 2; ++player) {
        events.placed[player] = item_events.placed[player];
        events.broke[player] = item_events.broke[player];
        events.terrain_edits[player] = item_events.terrain_edits[player];
        events.attacks[player] = attacks[player];
        events.attack_weapons[player] = attack_weapons[player];
    }
    return events;
}

}