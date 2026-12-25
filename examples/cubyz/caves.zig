//! Natural Alpine Cave Mouths & Speleothem Decoration (`examples/cubyz/caves.zig`)
//!
//! Pure, stateless helpers called by `terrain.zig` (`GroundColumn` & `InsideNoise.workColumn`) to:
//!   1. Decide which steep, dry hillside columns let the 3D cave tunnels break out to the surface
//!      as natural walk-in / crawl-in cave entrances (`allowsCaveMouth`), while keeping lakes,
//!      streams, beaches, and flat meadows completely intact.
//!   2. Decorate carved dry caves with deterministic hanging stalactites and rising stalagmites
//!      (`speleothemLength` + `isSpeleothemAt`) that are 100% independent of chunk Z-boundaries
//!      and always leave generous walking/crawling headroom (`min_clearance_blocks`).
//!
//! Architectural invariant: ZERO mutable module globals, ZERO allocations, pure functions of
//! world coordinates so workers and multiplayer peers agree bit-for-bit.
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const voxel = @import("voxel.zig");

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

/// Maximum length of a hanging stone stalactite in 1/3 m blocks (4 blocks = 1.33 m).
pub const max_stalactite_blocks: i32 = 4;
/// Maximum height of a rising stone stalagmite in 1/3 m blocks (3 blocks = 1.00 m).
pub const max_stalagmite_blocks: i32 = 3;
/// Minimum vertical cave air clearance left open beneath a stalactite or above a stalagmite
/// so narrow crawlspaces and cave mouths are never sealed shut (5 blocks = 1.67 m).
pub const min_clearance_blocks: i32 = 5;
/// Vertical padding (in meters) added to `InsideNoise`'s 3D cave lattice so ceiling/floor checks
/// up to `max_stalactite_blocks + min_clearance_blocks` blocks away never depend on chunk Z bounds.
pub const speleothem_pad_m: f32 = 3.5;

/// Steepness threshold (sum of |dx| + |dy| height delta over two adjacent columns, in 1/3 m blocks)
/// required for a dry hillside to open a cave mouth. Keeps flat meadows and gentle slopes sealed.
pub const cave_mouth_min_slope: i32 = 4;
/// Minimum elevation above sea level (in 1/3 m blocks = 6 m) for a hillside cave mouth so coastal
/// beaches and lakeside banks never flood into caves.
pub const cave_mouth_min_altitude_blocks: i32 = 6 * voxel.blocks_per_m;
/// Minimum horizontal distance from any lake or sea shore (in meters) for a hillside cave mouth.
pub const cave_mouth_min_shore_m: f32 = 8.0;

const stalactite_seed_salt: u64 = 0x57A1_AC71_7E01_9923;
const stalagmite_seed_salt: u64 = 0x57A1_A631_7E02_44B7;

/// Fast deterministic SplitMix64 hash of `(seed, world_x, world_y)` for cave column decoration.
fn hashColumn2D(seed: u64, world_x: i32, world_y: i32) u64 {
    const ux: u64 = @as(u32, @bitCast(world_x));
    const uy: u64 = @as(u32, @bitCast(world_y));
    var mixed: u64 = seed ^ (ux *% 0x9E37_79B9_7F4A_7C15) ^ (uy *% 0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    mixed = (mixed ^ (mixed >> 27)) *% 0x94D0_49BB_1331_11EB;
    return mixed ^ (mixed >> 31);
}

/// Return true when a hillside column is steep, dry, and high enough above lakes/sea to allow an
/// existing 3D cave tunnel to break through to the surface as a natural walk-in cave mouth.
/// Called by `TerrainGenerator.coverGround` (`terrain.zig`).
pub fn allowsCaveMouth(
    is_wet: bool,
    is_stream: bool,
    from_shore_m: f32,
    slope: i32,
    surface_z: i32,
    sea_level_z: i32,
    voxel_size: u31,
) bool {
    if (voxel_size > 2 or is_wet or is_stream) {
        return false;
    }
    if (from_shore_m <= cave_mouth_min_shore_m) {
        return false;
    }
    if (slope < cave_mouth_min_slope) {
        return false;
    }
    return surface_z >= sea_level_z + cave_mouth_min_altitude_blocks;
}

/// Deterministic stalactite length (`0..max_stalactite_blocks`) for `(world_x, world_y)`.
/// Returns `0` on ~86% of columns so stalactites form natural sparse clusters rather than curtains.
pub fn stalactiteLength(world_seed: u64, world_x: i32, world_y: i32) i32 {
    const h: u64 = hashColumn2D(world_seed ^ stalactite_seed_salt, world_x, world_y);
    const roll: u32 = @truncate(h & 0xFF);
    if (roll >= 36) {
        return 0;
    }
    if (roll < 6) {
        return 4;
    }
    if (roll < 14) {
        return 3;
    }
    if (roll < 24) {
        return 2;
    }
    return 1;
}

/// Deterministic stalagmite height (`0..max_stalagmite_blocks`) for `(world_x, world_y)`.
/// Returns `0` on ~89% of columns so stalagmites stay sparse and navigable.
pub fn stalagmiteLength(world_seed: u64, world_x: i32, world_y: i32) i32 {
    const h: u64 = hashColumn2D(world_seed ^ stalagmite_seed_salt, world_x, world_y);
    const roll: u32 = @truncate(h & 0xFF);
    if (roll >= 28) {
        return 0;
    }
    if (roll < 6) {
        return 3;
    }
    if (roll < 16) {
        return 2;
    }
    return 1;
}

/// Return true if a carved cave air voxel at `(world_x, world_y, world_z)` should become a hanging
/// stone stalactite or rising stone stalagmite. `context` must provide `isCaveAt(ctx, z: i32) bool`
/// valid over `[world_z - 9 .. world_z + 9]` (covered by `speleothem_pad_m` in `InsideNoise`).
///
/// 100% chunk-boundary invariant: depends only on the cave predicate at nearby Z offsets and the
/// column hash, never on the caller's chunk box bounds. Called by `InsideNoise.workColumn`.
pub fn isSpeleothemAt(
    world_seed: u64,
    world_x: i32,
    world_y: i32,
    world_z: i32,
    context: anytype,
) bool {
    // 1. Hanging stalactite: solid stone ceiling within `1..stalactite_len` blocks above `world_z`,
    //    with at least `min_clearance_blocks` open cave air below the stalactite's tip.
    const stal_len: i32 = stalactiteLength(world_seed, world_x, world_y);
    if (stal_len > 0) {
        var ceiling_offset: i32 = 0;
        var up: i32 = 1;
        while (up <= stal_len) : (up += 1) {
            if (!context.isCaveAt(world_z + up)) {
                ceiling_offset = up;
                break;
            }
        }
        if (ceiling_offset > 0) {
            // Tip lies at `ceiling_z - stal_len`; require open cave air below the tip.
            const ceiling_z: i32 = world_z + ceiling_offset;
            const tip_z: i32 = ceiling_z - stal_len;
            var clear_below: bool = true;
            var down: i32 = 1;
            while (down <= min_clearance_blocks) : (down += 1) {
                if (!context.isCaveAt(tip_z - down)) {
                    clear_below = false;
                    break;
                }
            }
            if (clear_below) {
                return true;
            }
        }
    }

    // 2. Rising stalagmite: solid stone floor within `1..stalagmite_len` blocks below `world_z`,
    //    with at least `min_clearance_blocks` open cave air above the stalagmite's tip.
    const mite_len: i32 = stalagmiteLength(world_seed, world_x, world_y);
    if (mite_len > 0) {
        var floor_offset: i32 = 0;
        var down: i32 = 1;
        while (down <= mite_len) : (down += 1) {
            if (!context.isCaveAt(world_z - down)) {
                floor_offset = down;
                break;
            }
        }
        if (floor_offset > 0) {
            const floor_z: i32 = world_z - floor_offset;
            const tip_z: i32 = floor_z + mite_len;
            var clear_above: bool = true;
            var up: i32 = 1;
            while (up <= min_clearance_blocks) : (up += 1) {
                if (!context.isCaveAt(tip_z + up)) {
                    clear_above = false;
                    break;
                }
            }
            if (clear_above) {
                return true;
            }
        }
    }

    return false;
}

test "allowsCaveMouth permits only steep dry hillsides well above lakes and sea" {
    const sea: i32 = 0;
    const high: i32 = 30;
    try expect(allowsCaveMouth(false, false, 20.0, 5, high, sea, 1));
    try expect(allowsCaveMouth(false, false, 20.0, 4, high, sea, 2));
    // Rejects coarse LODs, wet/stream columns, near-shore banks, flat meadows, and low ground.
    try expect(!allowsCaveMouth(false, false, 20.0, 5, high, sea, 4));
    try expect(!allowsCaveMouth(true, false, 20.0, 5, high, sea, 1));
    try expect(!allowsCaveMouth(false, true, 20.0, 5, high, sea, 1));
    try expect(!allowsCaveMouth(false, false, 5.0, 5, high, sea, 1));
    try expect(!allowsCaveMouth(false, false, 20.0, 2, high, sea, 1));
    try expect(!allowsCaveMouth(false, false, 20.0, 5, 6, sea, 1));
}

test "isSpeleothemAt places stalactites and stalagmites only when headroom stays clear" {
    const TallCave = struct {
        low_z: i32,
        high_z: i32,
        fn isCaveAt(self: @This(), z: i32) bool {
            return z >= self.low_z and z <= self.high_z;
        }
    };

    // Find a column that produces a non-zero stalactite and one that produces a non-zero stalagmite.
    const seed: u64 = 0x1234_5678_9ABC_DEF0;
    var stal_x: i32 = 0;
    while (stalactiteLength(seed, stal_x, 0) < 2) : (stal_x += 1) {}
    const stal_len: i32 = stalactiteLength(seed, stal_x, 0);

    // Tall cavern (z=10..24, 15 blocks high): stalactite hangs from ceiling z=25 down to 25-stal_len.
    const tall: TallCave = .{ .low_z = 10, .high_z = 24 };
    try expect(isSpeleothemAt(seed, stal_x, 0, 24, tall));
    try expect(isSpeleothemAt(seed, stal_x, 0, 25 - stal_len, tall));
    try expect(!isSpeleothemAt(seed, stal_x, 0, 25 - stal_len - 1, tall));

    // Tight crawlspace (z=10..13, 4 blocks high): zero speleothems so crawlspaces never seal shut.
    const tight: TallCave = .{ .low_z = 10, .high_z = 13 };
    var z: i32 = 10;
    while (z <= 13) : (z += 1) {
        try expect(!isSpeleothemAt(seed, stal_x, 0, z, tight));
    }

    var mite_x: i32 = 0;
    while (stalagmiteLength(seed, mite_x, 7) < 2) : (mite_x += 1) {}
    const mite_len: i32 = stalagmiteLength(seed, mite_x, 7);
    try expect(isSpeleothemAt(seed, mite_x, 7, 10, tall));
    try expect(isSpeleothemAt(seed, mite_x, 7, 9 + mite_len, tall));
    try expect(!isSpeleothemAt(seed, mite_x, 7, 9 + mite_len + 1, tall));
    try expectEqual(false, isSpeleothemAt(seed, mite_x, 7, 10, tight));
}
