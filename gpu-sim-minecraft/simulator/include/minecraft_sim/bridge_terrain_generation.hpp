#pragma once

#include "minecraft_sim/geometry.hpp"
#include "minecraft_sim/math.hpp"

#include <limits>

namespace minecraft_sim {

struct BridgeTerrainPattern {
    int location = 0;
    int type = 0;
    int minimum = 0;
    int maximum = 0;
    int probability = 0;
};

struct BridgeTerrainGeneration {
    int center_x = 0;
    int floor_y = 0;
    int start_z = 0;
    int end_z = 0;
    int segments = 0;
    int bridge_end_x = 0;
    int pattern_count = 0;
    BridgeTerrainPattern patterns[32]{};
    bool parkour = false;
    int min_x = 0;
    int max_x = 0;
    int min_y = 0;
    int max_y = 0;
    int min_gap = 1;
    int max_gap = 2;
    int min_len = 1;
    int max_len = 2;
    int max_dy = 0;
    int max_dx = 0;
    int end_y = 0;
    int neo_percent = 0;
    int wide_neo_percent = 0;
};

MCSIM_HD inline int bridgePatternExtent(const BridgeTerrainPattern& pattern, int position, int span,
                                       LegacyRandom& random) {
    if (pattern.type == 0) return pattern.minimum + static_cast<int>(random.next(31) % (pattern.maximum - pattern.minimum + 1));
    if (pattern.type == 1 || span == 1) return pattern.minimum;
    const std::int64_t denominator = span - 1;
    const std::int64_t product = std::int64_t(position) * (denominator - position);
    const std::int64_t divisor = 5 * denominator * denominator - 4 * product;
    const std::int64_t numerator = std::int64_t(pattern.maximum - pattern.minimum) * 16 * product;
    return pattern.minimum + static_cast<int>((numerator + divisor / 2) / divisor);
}

MCSIM_HD inline bool generateBridgePatterns(BlockWorldView blocks, const BridgeTerrainGeneration& generation,
                                            std::uint64_t seed) {
    if (!blocks.overlay || generation.pattern_count < 1 || generation.pattern_count > 32
        || generation.center_x < (std::numeric_limits<int>::min)() + 8
        || generation.bridge_end_x > (std::numeric_limits<int>::max)() - 8
        || generation.floor_y > (std::numeric_limits<int>::max)() - 8
        || generation.bridge_end_x <= generation.center_x
        || std::int64_t(generation.bridge_end_x) - generation.center_x > 64
        || generation.end_z <= generation.start_z
        || std::int64_t(generation.end_z) - generation.start_z > 10000) return false;
    for (int pattern_index = 0; pattern_index < generation.pattern_count; ++pattern_index) {
        const auto& pattern = generation.patterns[pattern_index];
        if (pattern.location < 0 || pattern.location > 1 || pattern.type < 0 || pattern.type > 2
            || pattern.minimum < 0 || pattern.maximum < pattern.minimum || pattern.maximum > 8
            || pattern.probability < 0 || pattern.probability > (1 << 24)
            || (pattern.type == 1 && pattern.minimum != pattern.maximum)) return false;
    }
    for (int z = generation.start_z; z < generation.end_z; ++z) {
        for (int x = generation.center_x; x < generation.bridge_end_x; ++x) {
            const auto floor = blocks.cellIndex(x, generation.floor_y, z);
            if (floor < 0 || blocks.cells[floor] != Block::solid) return false;
        }
        for (int pattern_index = 0; pattern_index < generation.pattern_count; ++pattern_index) {
            const auto& pattern = generation.patterns[pattern_index];
            for (int offset = 1; offset <= pattern.maximum; ++offset) {
                const int start_x = pattern.location == 0 ? generation.center_x : generation.center_x - offset;
                const int end_x = pattern.location == 0 ? generation.bridge_end_x : generation.bridge_end_x + offset;
                for (int x = start_x; x < end_x; ++x) {
                    if (pattern.location == 1 && x != start_x && x != end_x - 1) continue;
                    const int y = generation.floor_y + (pattern.location == 0 ? offset : 0);
                    const auto cell = blocks.cellIndex(x, y, z);
                    if (cell < 0 || blocks.cells[cell] != Block::air) return false;
                }
            }
        }
    }
    LegacyRandom random;
    random.setSeed(seed);
    const int span = generation.end_z - generation.start_z;
    for (int pattern_index = 0; pattern_index < generation.pattern_count; ++pattern_index) {
        const auto& pattern = generation.patterns[pattern_index];
        for (int z = generation.start_z; z < generation.end_z; ++z) {
            const int columns = pattern.location == 0 ? generation.bridge_end_x - generation.center_x : 2;
            for (int column = 0; column < columns; ++column) {
                if (random.next(24) >= static_cast<std::uint32_t>(pattern.probability)) continue;
                const int extent = bridgePatternExtent(pattern, z - generation.start_z, span, random);
                const auto team = random.next(1) == 0 ? PlacedBlock::team0 : PlacedBlock::team1;
                for (int offset = 1; offset <= extent; ++offset) {
                    const int x = pattern.location == 0 ? generation.center_x + column
                        : column == 0 ? generation.center_x - offset : generation.bridge_end_x + offset - 1;
                    const int y = generation.floor_y + (pattern.location == 0 ? offset : 0);
                    blocks.setPlacedBlock(x, y, z, team);
                }
            }
        }
    }
    return true;
}

MCSIM_HD inline bool generateParkourTerrain(BlockWorldView blocks, const BridgeTerrainGeneration& generation,
                                              std::uint64_t seed) {
    if (!blocks.overlay || generation.end_z <= generation.start_z + 3
        || std::int64_t(generation.end_z) - generation.start_z > 10000
        || generation.min_x > generation.center_x || generation.center_x > generation.max_x
        || generation.max_x - generation.min_x > 32
        || generation.min_y > generation.floor_y || generation.floor_y > generation.max_y
        || generation.min_y > generation.end_y || generation.end_y > generation.max_y
        || generation.max_y - generation.min_y > 16
        || generation.min_gap < 1 || generation.min_gap > generation.max_gap || generation.max_gap > 4
        || generation.min_len < 1 || generation.min_len > generation.max_len || generation.max_len > 4
        || generation.max_dy < 0 || generation.max_dy > 1
        || generation.max_dx < 0 || generation.max_dx > 2
        || generation.neo_percent < 0 || generation.neo_percent > 100
        || generation.wide_neo_percent < 0 || generation.wide_neo_percent > 100) return false;
    for (int z = generation.start_z; z < generation.end_z; ++z) {
        for (int y = generation.min_y; y <= generation.max_y; ++y) {
            for (int x = generation.min_x; x <= generation.max_x; ++x) {
                const auto index = blocks.cellIndex(x, y, z);
                if (index < 0 || blocks.cells[index] != Block::air) return false;
            }
        }
    }
    LegacyRandom random;
    random.setSeed(seed);
    int curr_x = generation.center_x;
    int curr_y = generation.end_y;
    int curr_z = generation.start_z - 1;
    const int gap_span = generation.max_gap - generation.min_gap + 1;
    const int len_span = generation.max_len - generation.min_len + 1;
    while (true) {
        int gap = generation.min_gap + static_cast<int>(random.next(31) % gap_span);
        int dy = 0;
        int dx = 0;
        const int remaining = generation.end_z - curr_z;
        if (remaining <= 7) {
            if (curr_y < generation.floor_y) dy = 1;
            else if (curr_y > generation.floor_y) dy = -1;
            if (curr_x < generation.center_x) dx = 1;
            else if (curr_x > generation.center_x) dx = -1;
        } else {
            if (generation.max_dy > 0 && gap <= 2) {
                const int dy_span = 2 * generation.max_dy + 1;
                dy = static_cast<int>(random.next(31) % dy_span) - generation.max_dy;
            }
            if (generation.max_dx > 0 && gap < 4) {
                const int dx_span = 2 * generation.max_dx + 1;
                dx = static_cast<int>(random.next(31) % dx_span) - generation.max_dx;
            }
        }
        int next_y = curr_y + dy;
        if (next_y < generation.min_y) next_y = generation.min_y;
        if (next_y > generation.max_y) next_y = generation.max_y;
        int next_x = curr_x + dx;
        if (next_x < generation.min_x) next_x = generation.min_x;
        if (next_x > generation.max_x) next_x = generation.max_x;
        const int actual_dy = next_y - curr_y;
        const int actual_dx = next_x > curr_x ? next_x - curr_x : curr_x - next_x;
        if (gap >= 4 && (actual_dy != 0 || actual_dx != 0)) gap = 3;
        if ((actual_dy != 0 || actual_dx >= 2) && gap > 2) gap = 2;

        const int next_z = curr_z + 1 + gap;
        if (next_z >= generation.end_z - 1) {
            const int final_gap = generation.end_z - (curr_z + 1);
            if (final_gap > generation.max_gap || (final_gap >= 4 && curr_y != generation.floor_y)) {
                const int end_gap = generation.min_gap > 2 ? 2 : generation.min_gap;
                const int bridge_z = generation.end_z - 1 - end_gap;
                if (bridge_z > curr_z + 1 && bridge_z < generation.end_z - 1) {
                    blocks.setPlacedBlock(generation.center_x, generation.floor_y, bridge_z, PlacedBlock::team1);
                }
            }
            break;
        }
        int len = generation.min_len + static_cast<int>(random.next(31) % len_span);
        const int max_allowed_len = (generation.end_z - 1) - next_z;
        if (len > max_allowed_len) len = max_allowed_len;
        if (len < 1) break;
        for (int z = next_z; z < next_z + len; ++z) {
            blocks.setPlacedBlock(next_x, next_y, z, PlacedBlock::team1);
        }
        curr_x = next_x;
        curr_y = next_y;
        curr_z = next_z + len - 1;
        // A tight neo (x | P | x) or wide-landing bypass neo (xxx | P | x) places a 3-tall pillar at wall_z,
        // keeping both lateral wrap lanes (curr_x - 1, curr_x + 1) open air.
        if ((generation.neo_percent > 0 || generation.wide_neo_percent > 0) && len >= 2
            && curr_x > generation.min_x && curr_x < generation.max_x
            && curr_y + 2 <= generation.max_y
            && curr_z + 3 + generation.min_gap < generation.end_z) {
            const int roll = static_cast<int>(random.next(31) % 100);
            const bool place_wide = roll < generation.wide_neo_percent;
            const bool place_tight = !place_wide && roll < generation.wide_neo_percent + generation.neo_percent;
            if (place_wide || place_tight) {
                if (place_wide) {
                    for (int z = next_z; z <= curr_z; ++z) {
                        blocks.setPlacedBlock(curr_x - 1, curr_y, z, PlacedBlock::team1);
                        blocks.setPlacedBlock(curr_x + 1, curr_y, z, PlacedBlock::team1);
                    }
                }
                const int wall_z = curr_z + 1;
                for (int dy_wall = 0; dy_wall <= 2; ++dy_wall) {
                    blocks.setPlacedBlock(curr_x, curr_y + dy_wall, wall_z, PlacedBlock::team1);
                }
                for (int z = wall_z + 1; z <= wall_z + 2; ++z) {
                    blocks.setPlacedBlock(curr_x, curr_y, z, PlacedBlock::team1);
                }
                curr_z = wall_z + 2;
            }
        }
    }
    return true;
}

MCSIM_HD inline bool generateBridgeTerrain(BlockWorldView blocks, const BridgeTerrainGeneration& generation,
                                           std::uint64_t seed) {
    if (generation.parkour) return generateParkourTerrain(blocks, generation, seed);
    if (generation.pattern_count != 0) return generateBridgePatterns(blocks, generation, seed);
    if (!blocks.overlay || generation.segments < 1 || generation.segments > 16
        || generation.end_z <= generation.start_z
        || std::int64_t(generation.end_z) - generation.start_z > 10000
        || generation.center_x < (std::numeric_limits<int>::min)() + 2
        || generation.center_x > (std::numeric_limits<int>::max)() - 2
        || generation.floor_y == (std::numeric_limits<int>::max)()) return false;
    for (int z = generation.start_z; z < generation.end_z; ++z) {
        const auto center = blocks.cellIndex(generation.center_x, generation.floor_y, z);
        if (center < 0 || blocks.cells[center] != Block::solid) return false;
        for (int offset = -2; offset <= 2; ++offset) {
            if (offset == 0) continue;
            for (int height = 0; height <= 1; ++height) {
                const auto index = blocks.cellIndex(generation.center_x + offset, generation.floor_y + height, z);
                if (index < 0 || blocks.cells[index] != Block::air) return false;
            }
        }
    }
    LegacyRandom random;
    random.setSeed(seed);
    const int span = generation.end_z - generation.start_z;
    for (int segment = 0; segment < generation.segments; ++segment) {
        const int side = random.next(1) == 0 ? -1 : 1;
        const int requested_length = 2 + static_cast<int>(random.next(2));
        const int length = requested_length < span ? requested_length : span;
        const int start = generation.start_z + static_cast<int>(random.next(31) % (span - length + 1));
        const int width = 1 + static_cast<int>(random.next(1));
        const bool rail = random.next(1) != 0;
        const auto team = random.next(1) == 0 ? PlacedBlock::team0 : PlacedBlock::team1;
        for (int z = start; z < start + length; ++z) {
            for (int offset = 1; offset <= width; ++offset) {
                blocks.setPlacedBlock(generation.center_x + side * offset, generation.floor_y, z, team);
            }
            if (rail) blocks.setPlacedBlock(generation.center_x + side * width, generation.floor_y + 1, z, team);
        }
    }
    return true;
}

MCSIM_HD inline std::uint64_t bridgeTerrainSeed(std::uint64_t player_random_state) {
    return player_random_state ^ 0x7465727261696eULL;
}

}