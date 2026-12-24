//! Deterministic procedural terrain generator (`examples/cubyz/terrain.zig`).
//!
//! Adapted from PixelGuys/Cubyz (`src/random.zig` and `src/server/terrain/**`), licensed under
//! GNU GPLv3 (see `examples/cubyz/LICENSE`).
//!
//! Instead of spreading worldgen across dozens of files and global noise caches, everything lives
//! in one flat, pure-function module. Every entry point takes `*const TerrainGenerator` and touches
//! zero global or thread-local state. What lies in a voxel depends on the world's seed, the voxel's place and its
//! size, and on nothing else, so the same code runs on the dedicated server, on the main thread and inside
//! `zimr.jobs` Web Workers (no `SharedArrayBuffer` or COOP/COEP needed).
//!
//! How it stays fast:
//!   1. The chunks of a column stand on the same ground: `ColumnPlan` works out its heights, its biomes and its
//!      plants once for all of them.
//!   2. The noise is hashed once for each corner of its lattices that a box of voxels touches, not once a voxel.
//!   3. Voxels are written into flat arrays, and a chunk is bit-packed once at the end.

const std = @import("std");
const zm = @import("zm");
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const _i32 = zm._i32;
const ceili = zm.ceili;
const clamp01 = zm.clamp01;
const floori = zm.floori;
const _usize = zm._usize;
const splat3 = zm.splat3;
const flora = @import("flora.zig");
const voxel = @import("voxel.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

/// `count` meters in blocks.
fn inBlocks(comptime count: comptime_int) comptime_int {
    return count * voxel.blocks_per_m;
}

/// The same for a number that is not known before the program runs.
fn inBlocksAt(count: i32) i32 {
    return count * voxel.blocks_per_m;
}

/// Where the least corner of a block lies along one axis, in meters. All noise is measured in meters.
fn metersAt(block: i32) f32 {
    return _f32(block) * voxel.block_m;
}

/// Deterministic 48-bit LCG seeded from world coordinates via SplitMix64 avalanche mixing.
/// Used by `hashGrid2D`/`hashGrid3D` for value-noise lattice corners and by `TerrainGenerator.plantAt`
/// to decide where plants grow and what form each has. Zero global state.
pub const SpatialRng = struct {
    state: u64,

    const multiplier: u64 = 0x5DEECE66D;
    const addend: u64 = 0xB;
    const state_mask: u64 = (@as(u64, 1) << 48) - 1;

    /// Seed an independent RNG stream from `(world_seed, world_x, world_y)`.
    /// Called for 2D noise lattice corners and per-column tree placement rolls.
    pub fn fromSeed2D(world_seed: u64, world_x: i32, world_y: i32) SpatialRng {
        const unsigned_x: u64 = @as(u32, @bitCast(world_x));
        const unsigned_y: u64 = @as(u32, @bitCast(world_y));
        var hash_state: u64 = world_seed ^
            (unsigned_x *% 0x9E3779B97F4A7C15) ^
            (unsigned_y *% 0xBF58476D1CE4E5B9);
        hash_state = (hash_state ^ (hash_state >> 30)) *% 0xBF58476D1CE4E5B9;
        hash_state = (hash_state ^ (hash_state >> 27)) *% 0x94D049BB133111EB;
        hash_state = hash_state ^ (hash_state >> 31);
        return .{ .state = (hash_state ^ multiplier) & state_mask };
    }

    /// Seed an independent RNG stream from 3D grid coordinates `(world_seed, x, y, z)`.
    /// Called by `hashGrid3D` for 3D cave and ore vein value-noise corners.
    pub fn fromSeed3D(
        world_seed: u64,
        world_x: i32,
        world_y: i32,
        world_z: i32,
    ) SpatialRng {
        const unsigned_x: u64 = @as(u32, @bitCast(world_x));
        const unsigned_y: u64 = @as(u32, @bitCast(world_y));
        const unsigned_z: u64 = @as(u32, @bitCast(world_z));
        var hash_state: u64 = world_seed ^
            (unsigned_x *% 0x9E3779B97F4A7C15) ^
            (unsigned_y *% 0xBF58476D1CE4E5B9) ^
            (unsigned_z *% 0x94D049BB133111EB);
        hash_state = (hash_state ^ (hash_state >> 30)) *% 0xBF58476D1CE4E5B9;
        hash_state = (hash_state ^ (hash_state >> 27)) *% 0x94D049BB133111EB;
        hash_state = hash_state ^ (hash_state >> 31);
        return .{ .state = (hash_state ^ multiplier) & state_mask };
    }

    /// Advance the 48-bit LCG one step and return its top `bit_count` bits (higher bits have better period).
    pub fn nextBits(self: *SpatialRng, bit_count: u6) u32 {
        self.state = (self.state *% multiplier +% addend) & state_mask;
        const shift: u6 = 48 - bit_count;
        return @intCast(self.state >> shift);
    }

    /// Uniform float in `[0.0, 1.0)`.
    pub fn nextFloat01(self: *SpatialRng) f32 {
        const random_bits_24: u32 = self.nextBits(24);
        return _f32(random_bits_24) * (1.0 / 16777216.0);
    }

    /// Uniform float in `[-1.0, 1.0)`.
    pub fn nextFloatSigned(self: *SpatialRng) f32 {
        return self.nextFloat01() * 2.0 - 1.0;
    }

    /// Uniform integer in `[0, upper_bound)`, used for randomizing tree trunk height.
    pub fn nextIntBounded(self: *SpatialRng, upper_bound: u32) u32 {
        if (upper_bound <= 1) {
            return 0;
        }
        return self.nextBits(31) % upper_bound;
    }
};

/// Perlin's C2-continuous quintic ease curve (`6t^5 - 15t^4 + 10t^3`) so noise derivatives vanish
/// smoothly at lattice edges and hills never show grid-aligned creases.
fn fadeQuintic(fraction: f32) f32 {
    return fraction * fraction * fraction * (fraction * (fraction * 6.0 - 15.0) + 10.0);
}

/// Plain linear interpolation used across 2D and 3D lattice blending.
fn lerpF32(start_value: f32, end_value: f32, weight: f32) f32 {
    return start_value + (end_value - start_value) * weight;
}

/// Evaluate one 2D value-noise lattice corner in `[0.0, 1.0)`.
fn hashGrid2D(seed: u64, grid_x: i32, grid_y: i32) f32 {
    var rng: SpatialRng = .fromSeed2D(seed, grid_x, grid_y);
    return rng.nextFloat01();
}

/// Evaluate one 3D value-noise lattice corner in `[0.0, 1.0)`.
fn hashGrid3D(seed: u64, grid_x: i32, grid_y: i32, grid_z: i32) f32 {
    var rng: SpatialRng = .fromSeed3D(seed, grid_x, grid_y, grid_z);
    return rng.nextFloat01();
}

/// Stack-resident 2D value-noise corner cache covering one chunk's XY footprint.
/// Because climate and hill wavelengths (16..960 m) are much wider than a chunk of 11 m, a whole chunk usually spans
/// only 2x2 to 4x4 unique lattice corners. Hashing them once upfront skips ~90,000 redundant hashes per chunk while
/// staying bit-for-bit identical to `sampleSmoothNoise2D`.
/// Returns `null` from `init` on very coarse LODs where the chunk spans more than `max_dim` cells,
/// letting callers fall back seamlessly to direct point evaluation.
const ChunkNoiseLattice2D = struct {
    const max_dim: usize = 16;
    origin_x: i32,
    origin_y: i32,
    wavelength: f32,
    corners: [max_dim][max_dim]f32,

    /// Pre-hash all 2D lattice corners needed for `[min_world_x..max_world_x] x [min_world_y..max_world_y]`.
    fn init(
        seed: u64,
        min_world_x: f32,
        max_world_x: f32,
        min_world_y: f32,
        max_world_y: f32,
        wavelength: f32,
    ) ?ChunkNoiseLattice2D {
        const origin_x: i32 = @floor(min_world_x / wavelength);
        const origin_y: i32 = @floor(min_world_y / wavelength);
        const max_cell_x: i32 = @floor(max_world_x / wavelength);
        const max_cell_y: i32 = @floor(max_world_y / wavelength);
        const end_x: i32 = max_cell_x + 1;
        const end_y: i32 = max_cell_y + 1;
        const span_x: usize = @intCast(end_x - origin_x + 1);
        const span_y: usize = @intCast(end_y - origin_y + 1);
        if (span_x > max_dim or span_y > max_dim) {
            return null;
        }
        var lattice: ChunkNoiseLattice2D = .{
            .origin_x = origin_x,
            .origin_y = origin_y,
            .wavelength = wavelength,
            .corners = undefined,
        };
        var lattice_x: usize = 0;
        while (lattice_x < span_x) : (lattice_x += 1) {
            var lattice_y: usize = 0;
            while (lattice_y < span_y) : (lattice_y += 1) {
                lattice.corners[lattice_x][lattice_y] = hashGrid2D(
                    seed,
                    origin_x + _i32(lattice_x),
                    origin_y + _i32(lattice_y),
                );
            }
        }
        return lattice;
    }

    /// Bilinear quintic lookup from the pre-hashed 2D corners. Called inside `fillColumnMap` for each of a chunk's
    /// columns.
    fn sample(self: *const ChunkNoiseLattice2D, world_x_f32: f32, world_y_f32: f32) f32 {
        const scaled_x: f32 = world_x_f32 / self.wavelength;
        const scaled_y: f32 = world_y_f32 / self.wavelength;
        const cell_x: i32 = @floor(scaled_x);
        const cell_y: i32 = @floor(scaled_y);
        const fade_x: f32 = fadeQuintic(scaled_x - _f32(cell_x));
        const fade_y: f32 = fadeQuintic(scaled_y - _f32(cell_y));

        const local_x: usize = @intCast(cell_x - self.origin_x);
        const local_y: usize = @intCast(cell_y - self.origin_y);
        const corner_00: f32 = self.corners[local_x][local_y];
        const corner_10: f32 = self.corners[local_x + 1][local_y];
        const corner_01: f32 = self.corners[local_x][local_y + 1];
        const corner_11: f32 = self.corners[local_x + 1][local_y + 1];

        const interp_y0: f32 = lerpF32(corner_00, corner_10, fade_x);
        const interp_y1: f32 = lerpF32(corner_01, corner_11, fade_x);
        return lerpF32(interp_y0, interp_y1, fade_y);
    }
};

/// Smooth 3D value noise over a box of voxels, for the caves and the ore veins (`InsideNoise`), with its lattice
/// corners hashed once. Two small tricks make it fast:
///   1. `max_corner_value`: trilinear interpolation is a convex combination, so if the maximum
///      corner in the box is below an ore's threshold (e.g. `0.90` for gold), that ore cannot
///      appear anywhere in the box and we skip sampling it altogether.
///   2. `ColumnZSlice`: `sliceForColumn` does the XY bilinear blend once per `(x, y)` column, so
///      each voxel along Z only needs a single 1D lerp instead of 7.
const ChunkNoiseLattice3D = struct {
    const max_dim: usize = 8;
    origin_x: i32,
    origin_y: i32,
    origin_z: i32,
    span_z: usize,
    z_scale: f32,
    wavelength: f32,
    inv_wavelength: f32,
    max_corner_value: f32,
    corners: [max_dim][max_dim][max_dim]f32,

    /// Pre-blended bilinear XY values at each Z lattice plane for a single `(world_x, world_y)` column.
    const ColumnZSlice = struct {
        origin_z: i32,
        z_scale_over_wavelength: f32,
        z_plane_values: [max_dim]f32,

        /// Final 1D quintic Z blend for one voxel inside the column. Called in the innermost Z loop.
        fn sampleZ(self: *const ColumnZSlice, world_z_f32: f32) f32 {
            const scaled_z: f32 = world_z_f32 * self.z_scale_over_wavelength;
            const cell_z: i32 = @floor(scaled_z);
            const fade_z: f32 = fadeQuintic(scaled_z - _f32(cell_z));
            const local_z: usize = @intCast(cell_z - self.origin_z);
            return lerpF32(self.z_plane_values[local_z], self.z_plane_values[local_z + 1], fade_z);
        }
    };

    /// Pre-hash the lattice corners around a box in meters, which has to fit into `max_dim` of them along each axis.
    fn init(
        seed: u64,
        low_m: [3]f32,
        high_m: [3]f32,
        z_scale: f32,
        wavelength: f32,
    ) ChunkNoiseLattice3D {
        // The very products of `sliceForColumn` and `sampleZ`, so that no rounding puts a voxel beyond the last corner.
        const inv_wavelength: f32 = 1.0 / wavelength;
        const z_scale_over_wavelength: f32 = z_scale * inv_wavelength;
        const origin_x: i32 = @floor(low_m[0] * inv_wavelength);
        const origin_y: i32 = @floor(low_m[1] * inv_wavelength);
        const origin_z: i32 = @floor(low_m[2] * z_scale_over_wavelength);
        const max_cell_x: i32 = @floor(high_m[0] * inv_wavelength);
        const max_cell_y: i32 = @floor(high_m[1] * inv_wavelength);
        const max_cell_z: i32 = @floor(high_m[2] * z_scale_over_wavelength);
        const span_x: usize = @intCast(max_cell_x - origin_x + 2);
        const span_y: usize = @intCast(max_cell_y - origin_y + 2);
        const span_z: usize = @intCast(max_cell_z - origin_z + 2);
        zm.assert(span_x <= max_dim and span_y <= max_dim and span_z <= max_dim, @src());
        var lattice: ChunkNoiseLattice3D = .{
            .origin_x = origin_x,
            .origin_y = origin_y,
            .origin_z = origin_z,
            .span_z = span_z,
            .z_scale = z_scale,
            .wavelength = wavelength,
            .inv_wavelength = inv_wavelength,
            .max_corner_value = 0.0,
            .corners = undefined,
        };
        var lattice_x: usize = 0;
        while (lattice_x < span_x) : (lattice_x += 1) {
            var lattice_y: usize = 0;
            while (lattice_y < span_y) : (lattice_y += 1) {
                var lattice_z: usize = 0;
                while (lattice_z < span_z) : (lattice_z += 1) {
                    const value: f32 = hashGrid3D(
                        seed,
                        origin_x + _i32(lattice_x),
                        origin_y + _i32(lattice_y),
                        origin_z + _i32(lattice_z),
                    );
                    lattice.corners[lattice_x][lattice_y][lattice_z] = value;
                    lattice.max_corner_value = @max(lattice.max_corner_value, value);
                }
            }
        }
        return lattice;
    }

    /// Collapse the X and Y interpolation for one vertical column so the Z loop only does 1 lerp/voxel.
    fn sliceForColumn(
        self: *const ChunkNoiseLattice3D,
        world_x_f32: f32,
        world_y_f32: f32,
    ) ColumnZSlice {
        const scaled_x: f32 = world_x_f32 * self.inv_wavelength;
        const scaled_y: f32 = world_y_f32 * self.inv_wavelength;
        const cell_x: i32 = @floor(scaled_x);
        const cell_y: i32 = @floor(scaled_y);
        const fade_x: f32 = fadeQuintic(scaled_x - _f32(cell_x));
        const fade_y: f32 = fadeQuintic(scaled_y - _f32(cell_y));
        const local_x: usize = @intCast(cell_x - self.origin_x);
        const local_y: usize = @intCast(cell_y - self.origin_y);

        var slice: ColumnZSlice = .{
            .origin_z = self.origin_z,
            .z_scale_over_wavelength = self.z_scale * self.inv_wavelength,
            .z_plane_values = undefined,
        };
        var lattice_z: usize = 0;
        while (lattice_z < self.span_z) : (lattice_z += 1) {
            const corner_00: f32 = self.corners[local_x][local_y][lattice_z];
            const corner_10: f32 = self.corners[local_x + 1][local_y][lattice_z];
            const corner_01: f32 = self.corners[local_x][local_y + 1][lattice_z];
            const corner_11: f32 = self.corners[local_x + 1][local_y + 1][lattice_z];
            const interp_x_0: f32 = lerpF32(corner_00, corner_10, fade_x);
            const interp_x_1: f32 = lerpF32(corner_01, corner_11, fade_x);
            slice.z_plane_values[lattice_z] = lerpF32(interp_x_0, interp_x_1, fade_y);
        }
        return slice;
    }
};

/// Single-point smooth 2D value noise in `[0.0, 1.0]` with quintic interpolation.
/// Called by `sampleFbm2D`/`sampleRidged2D` for single-column probes (spawn search, HUD biome name)
/// and as the fallback when a very coarse LOD chunk exceeds `ChunkNoiseLattice2D.max_dim`.
pub fn sampleSmoothNoise2D(
    seed: u64,
    world_x_f32: f32,
    world_y_f32: f32,
    wavelength: f32,
) f32 {
    const scaled_x: f32 = world_x_f32 / wavelength;
    const scaled_y: f32 = world_y_f32 / wavelength;
    const cell_x: i32 = @floor(scaled_x);
    const cell_y: i32 = @floor(scaled_y);
    const fade_x: f32 = fadeQuintic(scaled_x - _f32(cell_x));
    const fade_y: f32 = fadeQuintic(scaled_y - _f32(cell_y));

    const corner_00: f32 = hashGrid2D(seed, cell_x, cell_y);
    const corner_10: f32 = hashGrid2D(seed, cell_x + 1, cell_y);
    const corner_01: f32 = hashGrid2D(seed, cell_x, cell_y + 1);
    const corner_11: f32 = hashGrid2D(seed, cell_x + 1, cell_y + 1);

    const interp_y0: f32 = lerpF32(corner_00, corner_10, fade_x);
    const interp_y1: f32 = lerpF32(corner_01, corner_11, fade_x);
    return lerpF32(interp_y0, interp_y1, fade_y);
}

/// How many columns of voxels the maps of a chunk hold along each side: its own 32 and two more at both ends, so that
/// the slopes are known just beyond its walls too.
const map_side: usize = voxel.chunk_size + 4;
/// One value for each of these columns: the chunk's own column (x, y) at [x + 2][y + 2].
const ColumnMap = [map_side][map_side]f32;

const WaveShape = enum {
    /// Hills and hollows, as `sampleFbm2D` gives them.
    round,
    /// Sharp ridges, as `sampleRidged2D` gives them.
    ridged,
};

/// What tells the octaves of one noise apart.
const round_octave_multiplier: u64 = 0x517CC1B727220A95;
const ridged_octave_multiplier: u64 = 0x94D049BB133111EB;

/// Fills `out_values` with the noise at the least corner of every column in and around the chunk at `chunk_pos`: bit
/// for bit what `sampleFbm2D` or `sampleRidged2D` give there, with the lattice corners hashed once for all of them.
/// Called up to eight times by `ColumnPlan.init`.
fn fillColumnMap(
    comptime shape: WaveShape,
    comptime octave_count: u8,
    seed: u64,
    base_wavelength: f32,
    chunk_pos: voxel.ChunkPosition,
    out_values: *ColumnMap,
) void {
    const step: i32 = chunk_pos.voxel_size;
    const first_x: i32 = chunk_pos.world_x - 2 * step;
    const first_y: i32 = chunk_pos.world_y - 2 * step;
    const last_x: i32 = first_x + (_i32(map_side) - 1) * step;
    const last_y: i32 = first_y + (_i32(map_side) - 1) * step;
    const octave_multiplier: u64 = if (shape == .round) round_octave_multiplier else ridged_octave_multiplier;

    var lattices: [octave_count]?ChunkNoiseLattice2D = undefined;
    var wavelengths: [octave_count]f32 = undefined;
    var octave_seeds: [octave_count]u64 = undefined;
    var wavelength: f32 = base_wavelength;
    var weight_sum: f32 = 0.0;
    var amplitude: f32 = 1.0;
    for (0..octave_count) |octave| {
        octave_seeds[octave] = seed ^ (@as(u64, octave) *% octave_multiplier);
        wavelengths[octave] = wavelength;
        lattices[octave] = ChunkNoiseLattice2D.init(
            octave_seeds[octave],
            metersAt(first_x),
            metersAt(last_x),
            metersAt(first_y),
            metersAt(last_y),
            wavelength,
        );
        weight_sum += amplitude;
        amplitude *= 0.5;
        wavelength *= 0.5;
    }

    for (out_values, 0..) |*row, map_x| {
        const x_m: f32 = metersAt(first_x + _i32(map_x) * step);
        for (row, 0..) |*out_value, map_y| {
            const y_m: f32 = metersAt(first_y + _i32(map_y) * step);
            var total: f32 = 0.0;
            var weight: f32 = 1.0;
            for (0..octave_count) |octave| {
                const wave: f32 = if (lattices[octave]) |*lattice|
                    lattice.sample(x_m, y_m)
                else
                    sampleSmoothNoise2D(octave_seeds[octave], x_m, y_m, wavelengths[octave]);
                if (shape == .round) {
                    total += wave * weight;
                } else {
                    const ridge: f32 = 1.0 - @abs(wave * 2.0 - 1.0);
                    total += (ridge * ridge) * weight;
                }
                weight *= 0.5;
            }
            out_value.* = total / weight_sum;
        }
    }
}

/// Single-point multi-octave fractal Brownian motion in `[0.0, 1.0]`.
/// Called by `sampleClimate` and `sampleColumn` for point queries (HUD biome display, spawn finder).
pub fn sampleFbm2D(
    seed: u64,
    world_x_f32: f32,
    world_y_f32: f32,
    base_wavelength: f32,
    octave_count: u8,
) f32 {
    var total: f32 = 0.0;
    var weight_sum: f32 = 0.0;
    var amplitude: f32 = 1.0;
    var wavelength: f32 = base_wavelength;

    var octave: u8 = 0;
    while (octave < octave_count) : (octave += 1) {
        const octave_seed: u64 = seed ^ (@as(u64, octave) *% round_octave_multiplier);
        total += sampleSmoothNoise2D(octave_seed, world_x_f32, world_y_f32, wavelength) * amplitude;
        weight_sum += amplitude;
        amplitude *= 0.5;
        wavelength *= 0.5;
    }
    if (weight_sum <= 0.0) {
        return 0.5;
    }
    return total / weight_sum;
}

/// Single-point ridged multifractal noise in `[0.0, 1.0]` for sharp alpine ridgelines.
/// Called by `sampleClimate` to drive mountain amplitude and alpine peak classification.
pub fn sampleRidged2D(
    seed: u64,
    world_x_f32: f32,
    world_y_f32: f32,
    base_wavelength: f32,
    octave_count: u8,
) f32 {
    var total: f32 = 0.0;
    var weight_sum: f32 = 0.0;
    var amplitude: f32 = 1.0;
    var wavelength: f32 = base_wavelength;

    var octave: u8 = 0;
    while (octave < octave_count) : (octave += 1) {
        const octave_seed: u64 = seed ^ (@as(u64, octave) *% ridged_octave_multiplier);
        const raw_sample: f32 = sampleSmoothNoise2D(octave_seed, world_x_f32, world_y_f32, wavelength);
        const ridge: f32 = 1.0 - @abs(raw_sample * 2.0 - 1.0);
        total += (ridge * ridge) * amplitude;
        weight_sum += amplitude;
        amplitude *= 0.5;
        wavelength *= 0.5;
    }
    return if (weight_sum > 0.0) total / weight_sum else 0.0;
}

/// Five continuous climate axes evaluated per `(x, y)` column to pick a biome smoothly.
pub const ClimateSample = struct {
    temperature: f32, // 0 = polar cold, 1 = desert hot
    continentality: f32, // 0 = deep ocean, 1 = high inland
    humidity: f32, // 0 = arid dry, 1 = lush wet
    vegetation: f32, // 0 = barren, 1 = dense forest
    mountainness: f32, // 0 = flat plain, 1 = alpine peak
};

/// Seven surface biomes rendered in the HUD (`game_ui.zig`) and used to pick surface blocks and trees.
pub const BiomeKind = enum(u8) {
    ocean = 0,
    beach = 1,
    plains = 2,
    forest = 3,
    desert = 4,
    snow_tundra = 5,
    alpine_peaks = 6,
};

/// Surface shaping and block-cover rules for one `BiomeKind`: heights in meters, the subsoil in blocks.
pub const BiomeParameters = struct {
    kind: BiomeKind,
    base_height: f32,
    hill_amplitude: f32,
    mountain_amplitude: f32,
    roughness_amplitude: f32,
    top_block_type: u16,
    subsoil_block_type: u16,
    subsoil_depth: i32,
    /// How likely a tree is to sprout in a square meter outside of thick woods (`TerrainGenerator.woodsAt`).
    tree_chance: f32,
};

/// Result of evaluating a single `(world_x, world_y)` column of blocks via `TerrainGenerator.sampleColumn`.
/// The heights are blocks: the highest one of the ground, and the highest one of the water where it stands higher.
pub const ColumnSample = struct {
    climate: ClimateSample,
    biome: BiomeParameters,
    surface_height: i32,
    water_level_z: i32 = 0,
    is_stream: bool = false,
};

/// Whether the trees of a place are spruces: in cold lands and on high ground.
fn isSpruceLand(biome: BiomeKind, temperature: f32, surface_z: i32) bool {
    return biome == .snow_tundra or biome == .alpine_peaks or surface_z >= inBlocks(26) or temperature < 0.46;
}

/// What there is in a voxel of untouched land: a place in `TerrainGenerator.palette`.
pub const TerrainSlot = enum(u8) {
    air = 0,
    stone = 1,
    dirt = 2,
    grass = 3,
    sand = 4,
    snow = 5,
    water = 6,
    oak_log = 7,
    oak_leaves = 8,
    coal_ore = 9,
    iron_ore = 10,
    gold_ore = 11,
    bedrock = 12,
    spruce_log = 13,
    spruce_leaves = 14,
    birch_log = 15,
    birch_leaves = 16,
    scree_gravel = 17,
    river_pebbles = 18,
    berry_bush = 19,
    oak_log_along_x = 20,
    oak_log_along_y = 21,
    spruce_log_along_x = 22,
    spruce_log_along_y = 23,
};

pub const terrain_palette_len: usize = 24;

/// The coarsest voxels that trees are built from, in blocks: 2.7 m. Farther away the ground of the woods is dark.
const coarsest_trees: u31 = 8;
/// The coarsest voxels that bushes and fallen logs are built from.
const coarsest_undergrowth: u31 = 2;
/// How likely a tree is to sprout in a square meter of the thickest woods. About half of them give way to one that
/// stands closer than two meters: one tree to ten square meters is left, and the crowns touch.
const thickest_trees: f32 = 0.2;
/// How likely a thicket or a young spruce is in a square meter of the woods where they grow thickest. There nobody gets
/// through without cutting a way.
const thickest_undergrowth: f32 = 0.30;
/// How likely a fallen log is in a square meter of forest, and a bush with berries there and in the meadows.
const log_chance: f32 = 0.0030;
const bush_chance: f32 = 0.0107;
/// Tells the numbers that place plants from those of every noise.
const plant_seed: u64 = 0x733E_733E;

/// An ore lies in the stone below `top_z`, wherever its own noise is above `least`.
const Ore = struct {
    slot: TerrainSlot,
    seed: u64,
    wavelength_m: f32,
    least: f32,
    top_z: i32,
};
/// Where two of them want one place, the first has it.
const ores = [3]Ore{
    .{ .slot = .coal_ore, .seed = 0xC1C1_0001, .wavelength_m = 14.0, .least = 0.84, .top_z = inBlocks(1000) },
    .{ .slot = .iron_ore, .seed = 0xC1C1_0002, .wavelength_m = 12.0, .least = 0.87, .top_z = inBlocks(32) },
    .{ .slot = .gold_ore, .seed = 0xC1C1_0003, .wavelength_m = 10.0, .least = 0.90, .top_z = -inBlocks(16) },
};

/// Two noises carve the caves: long winding tubes where both are near the middle of their range, wider than high, and
/// covered by three meters of ground or more.
const cave_seeds = [2]u64{ 0xA1A1_A1A1, 0xB2B2_B2B2 };
const cave_wavelength_m: f32 = 36.0;
const cave_z_scale: f32 = 1.35;
const cave_half_width: f32 = 0.13;
const cave_cover: i32 = inBlocks(3);
/// Caves deeper than this under the sea are full of water.
const flooded_below_sea: i32 = inBlocks(16);

/// A box of voxels of one level, in whole voxels from the world's corner: from `first` up to but not including `past`.
pub const VoxelRange = struct {
    first: [3]i32,
    past: [3]i32,

    /// The part of the range that lies in `other` too. Where there is none, `past` is not above `first`.
    fn within(self: VoxelRange, other: VoxelRange) VoxelRange {
        var shared: VoxelRange = undefined;
        for (0..3) |axis| {
            shared.first[axis] = @max(self.first[axis], other.first[axis]);
            shared.past[axis] = @min(self.past[axis], other.past[axis]);
        }
        return shared;
    }
};

/// Where the middle of the voxel at `index` along one axis is drawn, in meters from the middle of the block `foot`, or
/// from its lower side along z. The sums are of whole and half blocks, so every box of voxels comes to the same number.
fn middleFromFoot(
    foot: i32,
    index: i32,
    voxel_size: u31,
    is_height: bool,
) f32 {
    const step: i32 = voxel_size;
    const half: f32 = _f32(step) * 0.5;
    const corner: i32 = index * step - foot;
    // Coarse voxels are drawn lower than their blocks (`voxel.ChunkPosition.drawnLowerBy`).
    const from_foot: f32 = if (is_height) _f32(corner - (step - 1)) + half else _f32(corner) + half - 0.5;
    return from_foot * voxel.block_m;
}

/// The voxels whose middles lie in the box around `plant`.
fn voxelsAround(plant: flora.Plant, voxel_size: u31) VoxelRange {
    const voxel_m: f32 = metersAt(voxel_size);
    const box: flora.Box = flora.boxOf(plant, voxel_m);
    const box_low: [3]f32 = box.low;
    const box_high: [3]f32 = box.high;
    var range: VoxelRange = undefined;
    for (0..3) |axis| {
        const nearest: i32 = @divFloor(plant.foot[axis], voxel_size);
        const nearest_m: f32 = middleFromFoot(plant.foot[axis], nearest, voxel_size, axis == 2);
        const to_first: i32 = @ceil((box_low[axis] - nearest_m) / voxel_m);
        const to_last: i32 = @floor((box_high[axis] - nearest_m) / voxel_m);
        range.first[axis] = nearest + to_first;
        range.past[axis] = nearest + to_last + 1;
    }
    return range;
}

/// The box of blocks that holds all of `plant`.
pub fn blocksAround(plant: flora.Plant) voxel.BlockBox {
    const range: VoxelRange = voxelsAround(plant, 1);
    return .{ .low = range.first, .high = .{ range.past[0] - 1, range.past[1] - 1, range.past[2] - 1 } };
}

/// What `plant` has in the place of `block`, one of those in the box around it.
pub fn partAt(plant: flora.Plant, block: [3]i32) flora.Part {
    const middle: Vec3 = .{
        middleFromFoot(plant.foot[0], block[0], 1, false),
        middleFromFoot(plant.foot[1], block[1], 1, false),
        middleFromFoot(plant.foot[2], block[2], 1, true),
    };
    return flora.partAt(plant, middle, voxel.block_m);
}

/// The highest block of a tree's trunk.
pub fn topOfTrunk(tree: flora.Plant) [3]i32 {
    const count: i32 = @ceil(tree.length_m * voxel.blocks_per_m - 0.5);
    return .{ tree.foot[0], tree.foot[1], tree.foot[2] + count - 1 };
}

/// Writes the parts of `plant` that lie in `box` to its voxels `out_slots`. Wood takes the place of leaves, and neither
/// takes the place of anything else: where two plants meet, every box comes to the same blocks.
fn stampPlant(
    plant: flora.Plant,
    voxel_size: u31,
    box: VoxelRange,
    out_slots: []TerrainSlot,
) void {
    const is_cold: bool = plant.foot[2] > inBlocks(24);
    const wood: TerrainSlot = switch (plant.kind) {
        .spruce => .spruce_log,
        .birch => .birch_log,
        .oak, .bush, .thicket, .young_spruce => .oak_log,
        .fallen_log => if (is_cold)
            (if (plant.lies_along_x) .spruce_log_along_x else .spruce_log_along_y)
        else
            (if (plant.lies_along_x) .oak_log_along_x else .oak_log_along_y),
    };
    const leaves: TerrainSlot = switch (plant.kind) {
        .spruce, .young_spruce => .spruce_leaves,
        .birch => .birch_leaves,
        .oak, .fallen_log => .oak_leaves,
        .thicket => if (plant.is_among_birches) .birch_leaves else .oak_leaves,
        .bush => .berry_bush,
    };
    const voxel_m: f32 = metersAt(voxel_size);
    const range: VoxelRange = voxelsAround(plant, voxel_size).within(box);
    const size_y: usize = @intCast(box.past[1] - box.first[1]);
    const size_z: usize = @intCast(box.past[2] - box.first[2]);

    var x: i32 = range.first[0];
    while (x < range.past[0]) : (x += 1) {
        const x_m: f32 = middleFromFoot(plant.foot[0], x, voxel_size, false);
        var y: i32 = range.first[1];
        while (y < range.past[1]) : (y += 1) {
            const y_m: f32 = middleFromFoot(plant.foot[1], y, voxel_size, false);
            const column_start: usize = (_usize(x - box.first[0]) * size_y + _usize(y - box.first[1])) * size_z;
            var z: i32 = range.first[2];
            while (z < range.past[2]) : (z += 1) {
                const slot: *TerrainSlot = &out_slots[column_start + _usize(z - box.first[2])];
                const is_leaves: bool = switch (slot.*) {
                    .oak_leaves, .spruce_leaves, .birch_leaves, .berry_bush => true,
                    else => false,
                };
                if (slot.* != .air and !is_leaves) {
                    continue;
                }
                const middle: Vec3 = .{ x_m, y_m, middleFromFoot(plant.foot[2], z, voxel_size, true) };
                switch (flora.partAt(plant, middle, voxel_m)) {
                    .nothing => {},
                    .wood => slot.* = wood,
                    .leaves => if (!is_leaves) {
                        slot.* = leaves;
                    },
                }
            }
        }
    }
}

/// The noises inside the ground over one box of voxels.
const InsideNoise = struct {
    sea_level_z: i32,
    bedrock_z: i32,
    caves: [cave_seeds.len]ChunkNoiseLattice3D,
    ore_veins: [ores.len]ChunkNoiseLattice3D,

    fn init(
        world_seed: u64,
        sea_level_z: i32,
        bedrock_z: i32,
        box: VoxelRange,
        voxel_size: u31,
    ) InsideNoise {
        const step: i32 = voxel_size;
        var low_m: [3]f32 = undefined;
        var high_m: [3]f32 = undefined;
        for (0..3) |axis| {
            low_m[axis] = metersAt(box.first[axis] * step);
            high_m[axis] = metersAt((box.past[axis] - 1) * step);
        }
        var noise: InsideNoise = .{
            .sea_level_z = sea_level_z,
            .bedrock_z = bedrock_z,
            .caves = undefined,
            .ore_veins = undefined,
        };
        for (cave_seeds, &noise.caves) |seed, *lattice| {
            lattice.* = ChunkNoiseLattice3D.init(world_seed ^ seed, low_m, high_m, cave_z_scale, cave_wavelength_m);
        }
        for (ores, &noise.ore_veins) |ore, *lattice| {
            lattice.* = ChunkNoiseLattice3D.init(world_seed ^ ore.seed, low_m, high_m, 1.0, ore.wavelength_m);
        }
        return noise;
    }

    /// Carves the caves out of one column of voxels and lays the ores into its stone. `column_slots` holds it from
    /// `bottom_z` up.
    fn workColumn(
        self: *const InsideNoise,
        x_m: f32,
        y_m: f32,
        surface_z: i32,
        bottom_z: i32,
        voxel_size: u31,
        column_slots: []TerrainSlot,
    ) void {
        const first_cave: ChunkNoiseLattice3D.ColumnZSlice = self.caves[0].sliceForColumn(x_m, y_m);
        const second_cave: ChunkNoiseLattice3D.ColumnZSlice = self.caves[1].sliceForColumn(x_m, y_m);
        var veins: [ores.len]?ChunkNoiseLattice3D.ColumnZSlice = @splat(null);
        for (ores, &self.ore_veins, &veins) |ore, *lattice, *vein| {
            if (lattice.max_corner_value > ore.least and bottom_z < ore.top_z) {
                vein.* = lattice.sliceForColumn(x_m, y_m);
            }
        }
        for (column_slots, 0..) |*slot, up| {
            const world_z: i32 = bottom_z + _i32(up) * voxel_size;
            const z_m: f32 = metersAt(world_z);
            const may_be_cave: bool = world_z < surface_z - cave_cover and
                world_z > self.bedrock_z + inBlocks(2);
            const is_cave: bool = may_be_cave and
                @abs(first_cave.sampleZ(z_m) * 2.0 - 1.0) < cave_half_width and
                @abs(second_cave.sampleZ(z_m) * 2.0 - 1.0) < cave_half_width;
            if (is_cave) {
                slot.* = if (world_z < self.sea_level_z - flooded_below_sea) .water else .air;
                continue;
            }
            if (slot.* != .stone) {
                continue;
            }
            for (ores, &veins) |ore, *maybe_vein| {
                const vein: *const ChunkNoiseLattice3D.ColumnZSlice = if (maybe_vein.*) |*slice| slice else continue;
                if (world_z < ore.top_z and vein.sampleZ(z_m) > ore.least) {
                    slot.* = ore.slot;
                    break;
                }
            }
        }
    }
};

/// One column of voxels: how high its ground and its water stand, and what lies on top.
const GroundColumn = struct {
    surface_z: i32,
    /// The highest block of the water over it, where that is above the ground.
    water_z: i32,
    /// The highest block of the crowns over it, at the levels that are too coarse for single trees. The ground's own
    /// height where no woods stand.
    crowns_z: i32,
    subsoil_depth: i32,
    top: TerrainSlot,
    subsoil: TerrainSlot,
    crowns: TerrainSlot,
    /// Shelter from the rain in a steep slope: a slot three meters high under a roof of two.
    has_overhang: bool,
};
const overhang_roof: i32 = inBlocks(2);
const overhang_floor: i32 = inBlocks(5);

/// Immutable, explicit-state procedural world generator owned by `ServerWorld` (`world_sim.zig`)
/// and instantiated on the stack inside worker kernels (`column_kernel.buildColumn`).
/// Holds zero mutable state so any number of threads or workers can call it simultaneously.
pub const TerrainGenerator = struct {
    world_seed: u64,
    /// The sea fills the lowest third of a meter above the world's zero.
    sea_level_z: i32 = 0,
    bedrock_z: i32 = -inBlocks(128),
    max_terrain_height_z: i32 = inBlocks(192),
    min_terrain_height_z: i32 = -inBlocks(64),
    blocks: voxel.BuiltInBlocks,

    /// Bind a generator to `world_seed` and snapshot the built-in block IDs from `registry`.
    pub fn init(world_seed: u64, registry: *const voxel.BlockRegistry) TerrainGenerator {
        return .{
            .world_seed = world_seed,
            .blocks = registry.built_ins,
        };
    }

    /// Evaluate the 5 climate fields at a single `(world_x, world_y)` column of blocks.
    /// Called by `sampleColumn` (and indirectly by the HUD biome badge in `game_ui.zig`).
    pub fn sampleClimate(
        self: *const TerrainGenerator,
        world_x: i32,
        world_y: i32,
    ) ClimateSample {
        const x_m: f32 = metersAt(world_x);
        const y_m: f32 = metersAt(world_y);
        return .{
            .temperature = sampleFbm2D(self.world_seed ^ 0x1010_1010, x_m, y_m, 768.0, 3),
            .continentality = sampleFbm2D(self.world_seed ^ 0x2020_2020, x_m, y_m, 960.0, 4),
            .humidity = sampleFbm2D(self.world_seed ^ 0x3030_3030, x_m, y_m, 640.0, 3),
            .vegetation = sampleFbm2D(self.world_seed ^ 0x4040_4040, x_m, y_m, 512.0, 3),
            .mountainness = sampleRidged2D(self.world_seed ^ 0x5050_5050, x_m, y_m, 420.0, 4),
        };
    }

    /// Map a `ClimateSample` onto one of the 7 biomes and its terrain-shaping amplitudes.
    /// Called both per-column in `sampleColumn` and for every column of a `ColumnPlan`.
    pub fn classifyBiome(self: *const TerrainGenerator, climate: ClimateSample) BiomeParameters {
        const is_ocean: bool = climate.continentality < 0.36;
        if (is_ocean) {
            return .{
                .kind = .ocean,
                .base_height = -20.0,
                .hill_amplitude = 8.0,
                .mountain_amplitude = 4.0,
                .roughness_amplitude = 2.0,
                .top_block_type = self.blocks.sand,
                .subsoil_block_type = self.blocks.sand,
                .subsoil_depth = inBlocks(3),
                .tree_chance = 0.0,
            };
        }
        const is_beach: bool = climate.continentality < 0.42;
        if (is_beach) {
            return .{
                .kind = .beach,
                .base_height = 2.0,
                .hill_amplitude = 3.0,
                .mountain_amplitude = 2.0,
                .roughness_amplitude = 1.5,
                .top_block_type = self.blocks.sand,
                .subsoil_block_type = self.blocks.sand,
                .subsoil_depth = inBlocks(4),
                .tree_chance = 0.0,
            };
        }
        const is_alpine: bool = climate.mountainness > 0.68;
        if (is_alpine) {
            return .{
                .kind = .alpine_peaks,
                .base_height = 48.0,
                .hill_amplitude = 22.0,
                .mountain_amplitude = 76.0,
                .roughness_amplitude = 6.0,
                .top_block_type = self.blocks.snow,
                .subsoil_block_type = self.blocks.stone,
                .subsoil_depth = inBlocks(2),
                .tree_chance = 0.0012,
            };
        }
        const is_cold: bool = climate.temperature < 0.33;
        if (is_cold) {
            return .{
                .kind = .snow_tundra,
                .base_height = 14.0,
                .hill_amplitude = 12.0,
                .mountain_amplitude = 18.0,
                .roughness_amplitude = 3.0,
                .top_block_type = self.blocks.snow,
                .subsoil_block_type = self.blocks.dirt,
                .subsoil_depth = inBlocks(3),
                .tree_chance = 0.0037,
            };
        }
        const is_desert: bool = climate.temperature > 0.65 and climate.humidity < 0.45;
        if (is_desert) {
            return .{
                .kind = .desert,
                .base_height = 12.0,
                .hill_amplitude = 14.0,
                .mountain_amplitude = 12.0,
                .roughness_amplitude = 2.5,
                .top_block_type = self.blocks.sand,
                .subsoil_block_type = self.blocks.sand,
                .subsoil_depth = inBlocks(5),
                .tree_chance = 0.0,
            };
        }
        const is_forest: bool = climate.vegetation > 0.50;
        if (is_forest) {
            return .{
                .kind = .forest,
                .base_height = 16.0,
                .hill_amplitude = 16.0,
                .mountain_amplitude = 22.0,
                .roughness_amplitude = 3.5,
                .top_block_type = self.blocks.grass,
                .subsoil_block_type = self.blocks.dirt,
                .subsoil_depth = inBlocks(4),
                .tree_chance = 0.016,
            };
        }
        return .{
            .kind = .plains,
            .base_height = 10.0,
            .hill_amplitude = 10.0,
            .mountain_amplitude = 12.0,
            .roughness_amplitude = 2.5,
            .top_block_type = self.blocks.grass,
            .subsoil_block_type = self.blocks.dirt,
            .subsoil_depth = inBlocks(4),
            .tree_chance = 0.0031,
        };
    }

    /// Shared column-shaping math called by both `sampleColumn` and `ColumnPlan` so
    /// single-point queries (spawn search, HUD) and full chunk builds agree bit-for-bit on surface
    /// heights and meandering mountain streams.
    const ColumnHeightResult = struct {
        surface_height: i32,
        water_level_z: i32,
        is_stream: bool,
    };

    fn computeColumnHeight(
        self: *const TerrainGenerator,
        climate: ClimateSample,
        biome: BiomeParameters,
        hill_noise: f32,
        rough_noise: f32,
        stream_noise: f32,
        include_rough: bool,
        include_streams: bool,
    ) ColumnHeightResult {
        const hill_wave: f32 = hill_noise * 2.0 - 1.0;
        const rough_wave: f32 = if (include_rough) rough_noise * 2.0 - 1.0 else 0.0;

        // Smooth continental rise so coastlines transition naturally across sea level.
        const continent_lift: f32 = (climate.continentality - 0.38) * 65.0;
        const mountain_lift: f32 = (climate.mountainness * climate.mountainness) * biome.mountain_amplitude;
        const raw_height_m: f32 = biome.base_height * 0.45 +
            continent_lift +
            hill_wave * biome.hill_amplitude +
            mountain_lift +
            rough_wave * biome.roughness_amplitude;
        const base_surface: i32 = @floor(raw_height_m * voxel.blocks_per_m);

        // Carve meandering mountain streams across inland valleys and mid-mountain benches: a rim of pebbles one block
        // below the banks, and water between, up to a meter deep in the middle. The water steps down with the ground,
        // in terraces and natural cascades.
        if (include_streams and
            climate.continentality >= 0.42 and
            base_surface >= self.sea_level_z + inBlocks(2) and
            base_surface <= inBlocks(66))
        {
            const half_width: f32 = 0.048;
            const stream_ridge: f32 = @abs(stream_noise * 2.0 - 1.0);
            if (stream_ridge < half_width) {
                const toward_middle: f32 = 1.0 - stream_ridge / half_width;
                const water_depth: i32 = @floor(@min(toward_middle * 4.0, 3.0));
                return .{
                    .surface_height = base_surface - 1 - water_depth,
                    .water_level_z = base_surface - 1,
                    .is_stream = true,
                };
            }
        }

        return .{
            .surface_height = base_surface,
            .water_level_z = self.sea_level_z,
            .is_stream = false,
        };
    }

    /// Evaluate climate, biome, and exact surface Z for one `(world_x, world_y)` column of blocks without
    /// generating a whole chunk. Called by `trailhead.findStart`, `ServerWorld.addPlayer` (`world_sim.zig`),
    /// `runReleaseBenchmarks`, the light above chunks that are not loaded (`meshing.zig`), and the cached HUD
    /// biome readout in `game_ui.zig`.
    pub fn sampleColumn(
        self: *const TerrainGenerator,
        world_x: i32,
        world_y: i32,
    ) ColumnSample {
        const climate: ClimateSample = self.sampleClimate(world_x, world_y);
        const biome: BiomeParameters = self.classifyBiome(climate);

        const x_m: f32 = metersAt(world_x);
        const y_m: f32 = metersAt(world_y);
        const hill_noise: f32 = sampleFbm2D(self.world_seed ^ 0x6060_6060, x_m, y_m, 128.0, 3);
        const rough_noise: f32 = sampleFbm2D(self.world_seed ^ 0x7070_7070, x_m, y_m, 32.0, 2);
        const stream_noise: f32 = sampleFbm2D(self.world_seed ^ 0x8822_4466, x_m, y_m, 220.0, 3);
        const height_info: ColumnHeightResult = self.computeColumnHeight(
            climate,
            biome,
            hill_noise,
            rough_noise,
            stream_noise,
            true,
            true,
        );

        return .{
            .climate = climate,
            .biome = biome,
            .surface_height = height_info.surface_height,
            .water_level_z = height_info.water_level_z,
            .is_stream = height_info.is_stream,
        };
    }

    /// Map a biome's surface or subsoil block type into our compact `TerrainSlot` index.
    fn slotForBlockType(self: *const TerrainGenerator, block_type: u16) TerrainSlot {
        if (block_type == self.blocks.grass) {
            return .grass;
        }
        if (block_type == self.blocks.dirt) {
            return .dirt;
        }
        if (block_type == self.blocks.sand) {
            return .sand;
        }
        if (block_type == self.blocks.snow) {
            return .snow;
        }
        return .stone;
    }

    /// The block that each `TerrainSlot` stands for.
    pub fn palette(self: *const TerrainGenerator) [terrain_palette_len]voxel.Block {
        return .{
            voxel.Block.air,
            voxel.Block.fromType(self.blocks.stone),
            voxel.Block.fromType(self.blocks.dirt),
            voxel.Block.fromType(self.blocks.grass),
            voxel.Block.fromType(self.blocks.sand),
            voxel.Block.fromType(self.blocks.snow),
            voxel.Block.fromType(self.blocks.water),
            voxel.Block.fromType(self.blocks.oak_log),
            voxel.Block.fromType(self.blocks.oak_leaves),
            voxel.Block.fromType(self.blocks.coal_ore),
            voxel.Block.fromType(self.blocks.iron_ore),
            voxel.Block.fromType(self.blocks.gold_ore),
            voxel.Block.fromType(self.blocks.bedrock),
            voxel.Block.fromType(self.blocks.spruce_log),
            voxel.Block.fromType(self.blocks.spruce_leaves),
            voxel.Block.fromType(self.blocks.birch_log),
            voxel.Block.fromType(self.blocks.birch_leaves),
            voxel.Block.fromType(self.blocks.scree_gravel),
            voxel.Block.fromType(self.blocks.river_pebbles),
            voxel.Block.fromType(self.blocks.berry_bush),
            .{ .typ = self.blocks.oak_log, .data = @backingInt(voxel.Neighbor.pos_x) },
            .{ .typ = self.blocks.oak_log, .data = @backingInt(voxel.Neighbor.pos_y) },
            .{ .typ = self.blocks.spruce_log, .data = @backingInt(voxel.Neighbor.pos_x) },
            .{ .typ = self.blocks.spruce_log, .data = @backingInt(voxel.Neighbor.pos_y) },
        };
    }

    /// What lies on top of a column of ground whose height is known, and under that. `slope` is how much the ground
    /// rises or falls over the two voxels around it, along x and y together.
    fn coverGround(
        self: *const TerrainGenerator,
        height: ColumnHeightResult,
        climate: ClimateSample,
        biome: *const BiomeParameters,
        slope: i32,
        world_x: i32,
        world_y: i32,
        voxel_size: u31,
    ) GroundColumn {
        const surface_z: i32 = height.surface_height;
        const top: TerrainSlot = if (height.is_stream)
            .river_pebbles
        else if (surface_z < self.sea_level_z)
            .sand
        else if (surface_z >= inBlocks(24) and slope >= 7 * @as(i32, voxel_size))
            .stone
        else if (surface_z >= inBlocks(22) and slope >= 4 * @as(i32, voxel_size))
            .scree_gravel
        else
            self.slotForBlockType(biome.top_block_type);
        const subsoil: TerrainSlot = if (height.is_stream)
            .river_pebbles
        else if (top == .scree_gravel)
            .scree_gravel
        else
            self.slotForBlockType(biome.subsoil_block_type);
        const has_overhang: bool = voxel_size == 1 and
            !height.is_stream and
            slope >= 6 and
            surface_z >= inBlocks(10) and
            surface_z <= inBlocks(84) and
            sampleSmoothNoise2D(self.world_seed ^ 0x54E1_7E20, metersAt(world_x), metersAt(world_y), 44.0) > 0.77;

        // Too far away for single trees, the woods are one roof of crowns, as high and as uneven as the trees near by.
        var crowns_z: i32 = surface_z;
        const is_dry: bool = !height.is_stream and surface_z > height.water_level_z;
        if (voxel_size > coarsest_trees and is_dry and biome.tree_chance > 0.0) {
            const x_m: f32 = metersAt(world_x);
            const y_m: f32 = metersAt(world_y);
            const woods: f32 = self.woodsOver(biome.kind, climate.vegetation, surface_z, x_m, y_m);
            var rng: SpatialRng = .fromSeed2D(self.world_seed ^ plant_seed, world_x, world_y);
            const height_m: f32 = 4.0 + 5.0 * rng.nextFloat01();
            // A voxel is drawn if its lower side is under this height: half a voxel evens out what that takes away.
            if (woods * woods > rng.nextFloat01()) {
                crowns_z += floori(i32, height_m * voxel.blocks_per_m) + voxel_size / 2;
            }
        }
        return .{
            .surface_z = surface_z,
            .water_z = height.water_level_z,
            .crowns_z = crowns_z,
            .subsoil_depth = biome.subsoil_depth,
            .top = top,
            .subsoil = subsoil,
            .crowns = if (isSpruceLand(biome.kind, climate.temperature, surface_z)) .spruce_leaves else .oak_leaves,
            .has_overhang = has_overhang,
        };
    }

    /// Packs a chunk's voxels, in the order of `voxel.LocalBlockPos`, into `out_chunk`.
    pub fn packChunk(
        self: *const TerrainGenerator,
        allocator: Allocator,
        slots: *const [voxel.chunk_volume]TerrainSlot,
        out_chunk: *voxel.Chunk,
    ) Allocator.Error!void {
        var occupancies: [terrain_palette_len]u32 = @splat(0);
        for (slots) |slot| {
            occupancies[@backingInt(slot)] += 1;
        }
        const blocks: [terrain_palette_len]voxel.Block = self.palette();
        try out_chunk.voxels.assignFromDenseIndices(allocator, &blocks, @ptrCast(slots), &occupancies);
        out_chunk.is_natural = true;
    }

    /// Whether a tree that would grow less than two meters from this one takes its place: the one with the lower roll
    /// stays.
    fn isCrowdedOut(
        self: *const TerrainGenerator,
        cell_x: i32,
        cell_y: i32,
        roll: f32,
    ) bool {
        for (0..9) |which| {
            const other_x: i32 = cell_x + _i32(which % 3) - 1;
            const other_y: i32 = cell_y + _i32(which / 3) - 1;
            var rng: SpatialRng = .fromSeed2D(self.world_seed ^ plant_seed, other_x, other_y);
            if (rng.nextFloat01() < roll) {
                return true;
            }
        }
        return false;
    }

    /// How thick the woods are at a place, from 0 in the open to 1 where the crowns touch. They cover most of the land
    /// that is neither desert nor beach: from the edge of a meadow they thicken over a few dozen meters, glades lie
    /// open in them, and they are thinner in the cold and high in the mountains.
    pub fn woodsAt(
        self: *const TerrainGenerator,
        column: *const ColumnSample,
        x_m: f32,
        y_m: f32,
    ) f32 {
        return self.woodsOver(column.biome.kind, column.climate.vegetation, column.surface_height, x_m, y_m);
    }

    fn woodsOver(
        self: *const TerrainGenerator,
        biome: BiomeKind,
        vegetation: f32,
        surface_z: i32,
        x_m: f32,
        y_m: f32,
    ) f32 {
        const thickest: f32 = switch (biome) {
            .forest, .plains => 1.0,
            .snow_tundra => 0.75,
            .alpine_peaks => 0.45,
            .ocean, .beach, .desert => return 0.0,
        };
        const from_edge: f32 = clamp01((vegetation - 0.31) / 0.05);
        const below_tree_line: f32 = clamp01((62.0 - metersAt(surface_z)) / 16.0);
        const glade: f32 = sampleSmoothNoise2D(self.world_seed ^ 0x61AD_E001, x_m, y_m, 46.0);
        const outside_glade: f32 = clamp01((0.78 - glade) / 0.08);
        return thickest * from_edge * below_tree_line * outside_glade;
    }

    /// How likely a thicket or a young spruce is in a square meter around here, were it in the thickest woods: they
    /// grow in patches, with ways between them.
    fn undergrowthChance(self: *const TerrainGenerator, x_m: f32, y_m: f32) f32 {
        const patch: f32 = sampleSmoothNoise2D(self.world_seed ^ 0x7B1C_4E75, x_m, y_m, 17.0);
        return thickest_undergrowth * clamp01((patch - 0.34) / 0.22);
    }

    /// Whether the ground around this column rises or falls by four meters or more over two, along x and y together.
    fn isSteep(self: *const TerrainGenerator, world_x: i32, world_y: i32) bool {
        const along_x: i32 = self.sampleColumn(world_x + inBlocks(1), world_y).surface_height -
            self.sampleColumn(world_x - inBlocks(1), world_y).surface_height;
        const along_y: i32 = self.sampleColumn(world_x, world_y + inBlocks(1)).surface_height -
            self.sampleColumn(world_x, world_y - inBlocks(1)).surface_height;
        return @abs(along_x) + @abs(along_y) >= inBlocks(4);
    }

    /// What grows in the square meter (`cell_x`, `cell_y`), if anything does. Without `undergrowth` only trees count.
    /// Pure: every chunk and every level that asks gets the same answer, so all of them build the same plant.
    pub fn plantAt(
        self: *const TerrainGenerator,
        cell_x: i32,
        cell_y: i32,
        undergrowth: bool,
    ) ?flora.Plant {
        var rng: SpatialRng = .fromSeed2D(self.world_seed ^ plant_seed, cell_x, cell_y);
        const tree_roll: f32 = rng.nextFloat01();
        const low_roll: f32 = rng.nextFloat01();
        const size: f32 = rng.nextFloat01();
        const form: f32 = rng.nextFloat01();
        const world_x: i32 = cell_x * voxel.blocks_per_m + voxel.blocks_per_m / 2;
        const world_y: i32 = cell_y * voxel.blocks_per_m + voxel.blocks_per_m / 2;
        const x_m: f32 = metersAt(world_x);
        const y_m: f32 = metersAt(world_y);

        // Most square meters are settled here, before their climate is worked out.
        const may_be_tree: bool = tree_roll < thickest_trees and !self.isCrowdedOut(cell_x, cell_y, tree_roll);
        const may_be_bush: bool = undergrowth and low_roll >= 1.0 - bush_chance;
        const may_be_log: bool = undergrowth and !may_be_bush and low_roll >= 1.0 - bush_chance - log_chance;
        const low_chance: f32 = if (undergrowth and low_roll < thickest_undergrowth)
            self.undergrowthChance(x_m, y_m)
        else
            0.0;
        if (!may_be_tree and !may_be_bush and !may_be_log and low_roll >= low_chance) {
            return null;
        }

        const column: ColumnSample = self.sampleColumn(world_x, world_y);
        const surface_z: i32 = column.surface_height;
        const is_wet: bool = column.is_stream or surface_z <= column.water_level_z;
        if (is_wet or column.biome.tree_chance <= 0.0) {
            return null;
        }
        // Steep slopes of scree stay bare and open.
        if (surface_z >= inBlocks(22) and self.isSteep(world_x, world_y)) {
            return null;
        }
        const foot: [3]i32 = .{ world_x, world_y, surface_z + 1 };
        const woods: f32 = self.woodsAt(&column, x_m, y_m);
        const is_spruce_land: bool = isSpruceLand(column.biome.kind, column.climate.temperature, surface_z);
        const is_among_birches: bool = !is_spruce_land and
            sampleSmoothNoise2D(self.world_seed ^ 0xB12C_4001, x_m, y_m, 72.0) > 0.54;

        const tree_chance: f32 = lerpF32(column.biome.tree_chance, thickest_trees, woods * woods);
        if (may_be_tree and tree_roll < tree_chance) {
            // Few trees are much higher than the rest.
            const height: f32 = size * size;
            if (is_spruce_land) {
                return .{ .kind = .spruce, .foot = foot, .length_m = 6.5 + 5.0 * height, .form = form };
            }
            if (is_among_birches) {
                return .{ .kind = .birch, .foot = foot, .length_m = 6.0 + 3.0 * size, .form = form };
            }
            return .{ .kind = .oak, .foot = foot, .length_m = 4.5 + 3.5 * height, .form = form };
        }

        const is_forest: bool = column.biome.kind == .forest;
        if (may_be_log and is_forest) {
            const lies_along_x: bool = rng.nextBits(1) == 0;
            const length_m: f32 = 3.0 + size;
            const to_far_end: i32 = @floor((length_m - 1.0) * voxel.blocks_per_m);
            const far_end: ColumnSample = self.sampleColumn(
                world_x + (if (lies_along_x) to_far_end else 0),
                world_y + (if (lies_along_x) 0 else to_far_end),
            );
            const rise: i32 = far_end.surface_height - surface_z;
            const is_far_end_wet: bool = far_end.is_stream or far_end.surface_height <= far_end.water_level_z;
            if (is_far_end_wet or @abs(rise) > inBlocks(1)) {
                return null;
            }
            return .{
                .kind = .fallen_log,
                .foot = foot,
                .length_m = length_m,
                .form = form,
                .lies_along_x = lies_along_x,
                .rise_m = metersAt(rise),
            };
        }

        const is_bush_land: bool = (is_forest or column.biome.kind == .plains) and surface_z < inBlocks(36);
        if (may_be_bush and is_bush_land) {
            return .{ .kind = .bush, .foot = foot, .length_m = 0.0, .form = form };
        }
        if (low_roll < low_chance * woods) {
            // Under spruces grow young ones, and here and there one stands among oaks and birches too.
            const is_young_spruce: bool = form > (if (is_spruce_land) @as(f32, 0.30) else 0.88);
            if (is_young_spruce) {
                return .{ .kind = .young_spruce, .foot = foot, .length_m = 1.4 + 2.0 * size, .form = form };
            }
            return .{
                .kind = .thicket,
                .foot = foot,
                .length_m = 1.2 + 1.1 * size,
                .form = form,
                .is_among_birches = is_among_birches,
            };
        }
        return null;
    }

    /// The tree in whose trunk `block` grew, whether it still stands or not; null for any other place.
    pub fn treeAt(self: *const TerrainGenerator, block: [3]i32) ?flora.Plant {
        // No trunk is wider than the square meter it stands in.
        const cell_x: i32 = @divFloor(block[0], voxel.blocks_per_m);
        const cell_y: i32 = @divFloor(block[1], voxel.blocks_per_m);
        const tree: flora.Plant = self.plantAt(cell_x, cell_y, false) orelse return null;
        return if (blocksAround(tree).holds(block) and partAt(tree, block) == .wood) tree else null;
    }

    /// The other trees that grew within `reach_m` meters of `tree` along x and along y, whether they still stand or
    /// not, as many as `out_trees` takes.
    pub fn treesAround(
        self: *const TerrainGenerator,
        tree: flora.Plant,
        reach_m: i32,
        out_trees: []flora.Plant,
    ) []const flora.Plant {
        const cell_x: i32 = @divFloor(tree.foot[0], voxel.blocks_per_m);
        const cell_y: i32 = @divFloor(tree.foot[1], voxel.blocks_per_m);
        var count: usize = 0;
        var x: i32 = cell_x - reach_m;
        while (x <= cell_x + reach_m) : (x += 1) {
            var y: i32 = cell_y - reach_m;
            while (y <= cell_y + reach_m) : (y += 1) {
                const is_itself: bool = x == cell_x and y == cell_y;
                if (is_itself or count == out_trees.len) {
                    continue;
                }
                out_trees[count] = self.plantAt(x, y, false) orelse continue;
                count += 1;
            }
        }
        return out_trees[0..count];
    }

    /// Collects the plants that reach into a column or into the voxels just beyond its walls, in an order that is the
    /// same for every column.
    fn gatherPlants(
        self: *const TerrainGenerator,
        allocator: Allocator,
        column_pos: voxel.ChunkPosition,
        out_plants: *ArrayList(flora.Plant),
    ) Allocator.Error!void {
        if (column_pos.voxel_size > coarsest_trees) {
            return;
        }
        const undergrowth: bool = column_pos.voxel_size <= coarsest_undergrowth;
        const step: i32 = column_pos.voxel_size;
        const first_voxel_x: i32 = @divExact(column_pos.world_x, step) - 1;
        const first_voxel_y: i32 = @divExact(column_pos.world_y, step) - 1;
        const past_voxel_x: i32 = first_voxel_x + voxel.chunk_size + 2;
        const past_voxel_y: i32 = first_voxel_y + voxel.chunk_size + 2;
        // Trees reach out to every side; a log lies toward higher x or y.
        const reach_ahead: i32 = @ceil(flora.widest_crown_m);
        const reach_back: i32 = @ceil(@max(flora.widest_crown_m, flora.longest_log_m));
        const first_x: i32 = @divFloor(first_voxel_x * step, voxel.blocks_per_m) - reach_back;
        const first_y: i32 = @divFloor(first_voxel_y * step, voxel.blocks_per_m) - reach_back;
        const last_x: i32 = @divFloor(past_voxel_x * step - 1, voxel.blocks_per_m) + reach_ahead;
        const last_y: i32 = @divFloor(past_voxel_y * step - 1, voxel.blocks_per_m) + reach_ahead;
        var cell_x: i32 = first_x;
        while (cell_x <= last_x) : (cell_x += 1) {
            var cell_y: i32 = first_y;
            while (cell_y <= last_y) : (cell_y += 1) {
                const plant: flora.Plant = self.plantAt(cell_x, cell_y, undergrowth) orelse continue;
                const range: VoxelRange = voxelsAround(plant, column_pos.voxel_size);
                const is_near: bool = range.first[0] < past_voxel_x and
                    range.past[0] > first_voxel_x and
                    range.first[1] < past_voxel_y and
                    range.past[1] > first_voxel_y;
                if (is_near) {
                    try out_plants.append(allocator, plant);
                }
            }
        }
    }
};

/// What the chunks of one column share: its ground, one voxel beyond its walls too, the plants that reach into it, and
/// what there is to see of it. Worked out once by `init`, then `fillSlots` builds the blocks of any part of it.
pub const ColumnPlan = struct {
    const side: usize = voxel.chunk_size + 2;

    generator: *const TerrainGenerator,
    /// The column's chunk at height 0.
    pos: voxel.ChunkPosition,
    /// The column's own (x, y) at [x + 1][y + 1].
    ground: [side][side]GroundColumn,
    highest_ground: i32,
    plants: ArrayList(flora.Plant),
    /// From the lowest ground, or that of a column beside this one at the foot of a cliff, up to the highest ground,
    /// water or treetop: everything these columns show from above.
    span: voxel.GroundSpan,

    /// Works out the column that `chunk_pos` lies in. Afterwards `deinit` has to free its plants, also when it fails.
    pub fn init(
        self: *ColumnPlan,
        allocator: Allocator,
        generator: *const TerrainGenerator,
        chunk_pos: voxel.ChunkPosition,
    ) Allocator.Error!void {
        self.* = .{
            .generator = generator,
            .pos = chunk_pos.column(),
            .ground = undefined,
            .highest_ground = -1_000_000,
            .plants = .empty,
            .span = .{ .low = 1_000_000, .high = generator.sea_level_z },
        };
        self.layGround();
        try generator.gatherPlants(allocator, self.pos, &self.plants);
        const step: i32 = chunk_pos.voxel_size;
        const corner_x: i32 = @divExact(chunk_pos.world_x, step);
        const corner_y: i32 = @divExact(chunk_pos.world_y, step);
        for (self.plants.items) |plant| {
            const range: VoxelRange = voxelsAround(plant, chunk_pos.voxel_size);
            const stands_in_column: bool = range.first[0] < corner_x + voxel.chunk_size and
                range.past[0] > corner_x and
                range.first[1] < corner_y + voxel.chunk_size and
                range.past[1] > corner_y;
            if (stands_in_column) {
                self.span.high = @max(self.span.high, (range.past[2] - 1) * step);
            }
        }
    }

    pub fn deinit(self: *ColumnPlan, allocator: Allocator) void {
        self.plants.deinit(allocator);
    }

    /// Fills `ground`, `highest_ground` and `span` from the climate, the hills and the streams.
    fn layGround(self: *ColumnPlan) void {
        const generator: *const TerrainGenerator = self.generator;
        const seed: u64 = generator.world_seed;
        const step: i32 = self.pos.voxel_size;
        // The coarsest levels leave out what is narrower than two of their voxels: bumps of 16 m, and the streams.
        const include_rough: bool = step <= 16;
        const include_streams: bool = step <= 8;

        var temp_map: ColumnMap = undefined;
        var cont_map: ColumnMap = undefined;
        var humid_map: ColumnMap = undefined;
        var veg_map: ColumnMap = undefined;
        var mtn_map: ColumnMap = undefined;
        var hill_map: ColumnMap = undefined;
        var rough_map: ColumnMap = undefined;
        var stream_map: ColumnMap = undefined;
        fillColumnMap(.round, 3, seed ^ 0x1010_1010, 768.0, self.pos, &temp_map);
        fillColumnMap(.round, 4, seed ^ 0x2020_2020, 960.0, self.pos, &cont_map);
        fillColumnMap(.round, 3, seed ^ 0x3030_3030, 640.0, self.pos, &humid_map);
        fillColumnMap(.round, 3, seed ^ 0x4040_4040, 512.0, self.pos, &veg_map);
        fillColumnMap(.ridged, 4, seed ^ 0x5050_5050, 420.0, self.pos, &mtn_map);
        fillColumnMap(.round, 3, seed ^ 0x6060_6060, 128.0, self.pos, &hill_map);
        if (include_rough) {
            fillColumnMap(.round, 2, seed ^ 0x7070_7070, 32.0, self.pos, &rough_map);
        }
        if (include_streams) {
            fillColumnMap(.round, 3, seed ^ 0x8822_4466, 220.0, self.pos, &stream_map);
        }

        var heights: [map_side][map_side]TerrainGenerator.ColumnHeightResult = undefined;
        var climates: [map_side][map_side]ClimateSample = undefined;
        var biomes: [map_side][map_side]BiomeParameters = undefined;
        for (0..map_side) |map_x| {
            for (0..map_side) |map_y| {
                const climate: ClimateSample = .{
                    .temperature = temp_map[map_x][map_y],
                    .continentality = cont_map[map_x][map_y],
                    .humidity = humid_map[map_x][map_y],
                    .vegetation = veg_map[map_x][map_y],
                    .mountainness = mtn_map[map_x][map_y],
                };
                climates[map_x][map_y] = climate;
                biomes[map_x][map_y] = generator.classifyBiome(climate);
                heights[map_x][map_y] = generator.computeColumnHeight(
                    climate,
                    biomes[map_x][map_y],
                    hill_map[map_x][map_y],
                    if (include_rough) rough_map[map_x][map_y] else 0.5,
                    if (include_streams) stream_map[map_x][map_y] else 0.5,
                    include_rough,
                    include_streams,
                );
            }
        }

        for (0..side) |x| {
            for (0..side) |y| {
                const height: TerrainGenerator.ColumnHeightResult = heights[x + 1][y + 1];
                const surface_z: i32 = height.surface_height;
                // How much the ground rises or falls over the two voxels around this one, along x and y together.
                const slope_x: i32 = heights[x + 2][y + 1].surface_height - heights[x][y + 1].surface_height;
                const slope_y: i32 = heights[x + 1][y + 2].surface_height - heights[x + 1][y].surface_height;
                const slope: i32 = _i32(@abs(slope_x)) + _i32(@abs(slope_y));
                const world_x: i32 = self.pos.world_x + (_i32(x) - 1) * step;
                const world_y: i32 = self.pos.world_y + (_i32(y) - 1) * step;
                const column: GroundColumn = generator.coverGround(
                    height,
                    climates[x + 1][y + 1],
                    &biomes[x + 1][y + 1],
                    slope,
                    world_x,
                    world_y,
                    self.pos.voxel_size,
                );
                self.ground[x][y] = column;
                self.highest_ground = @max(self.highest_ground, surface_z);
                self.span.low = @min(self.span.low, surface_z);
                const is_own_column: bool = x > 0 and x < side - 1 and y > 0 and y < side - 1;
                if (is_own_column) {
                    self.span.high = @max(self.span.high, @max(column.crowns_z, column.water_z));
                    if (column.has_overhang) {
                        self.span.low = @min(self.span.low, surface_z - overhang_floor - 1);
                    }
                }
            }
        }
    }

    /// Writes what lies in the voxels of `box` to `out_slots`, z fastest, then y, then x. The box may be of any height
    /// at any depth, and reach one voxel beyond the column's walls.
    pub fn fillSlots(
        self: *const ColumnPlan,
        box: VoxelRange,
        out_slots: []TerrainSlot,
    ) void {
        const step: i32 = self.pos.voxel_size;
        const size_x: usize = @intCast(box.past[0] - box.first[0]);
        const size_y: usize = @intCast(box.past[1] - box.first[1]);
        const size_z: usize = @intCast(box.past[2] - box.first[2]);
        zm.assert(out_slots.len == size_x * size_y * size_z, @src());
        const first_x: usize = @intCast(box.first[0] - @divExact(self.pos.world_x, step) + 1);
        const first_y: usize = @intCast(box.first[1] - @divExact(self.pos.world_y, step) + 1);
        const bottom_z: i32 = box.first[2] * step;
        @memset(out_slots, .air);

        // Caves and ores are finer than the coarser levels show.
        const shows_inside: bool = step <= 2 and bottom_z < self.highest_ground;
        const gen: *const TerrainGenerator = self.generator;
        const inside: ?InsideNoise = if (shows_inside)
            InsideNoise.init(gen.world_seed, gen.sea_level_z, gen.bedrock_z, box, self.pos.voxel_size)
        else
            null;

        for (0..size_x) |x| {
            const x_m: f32 = metersAt((box.first[0] + _i32(x)) * step);
            for (0..size_y) |y| {
                const ground: *const GroundColumn = &self.ground[first_x + x][first_y + y];
                const highest_z: i32 = @max(ground.crowns_z, ground.water_z);
                if (bottom_z > highest_z) {
                    continue;
                }
                const column_start: usize = (x * size_y + y) * size_z;
                const filled: usize = @min(_usize(@divFloor(highest_z - bottom_z, step)) + 1, size_z);
                for (out_slots[column_start..][0..filled], 0..) |*slot, up| {
                    const world_z: i32 = bottom_z + _i32(up) * step;
                    slot.* = if (world_z > ground.surface_z)
                        (if (world_z <= ground.water_z) .water else ground.crowns)
                    else if (world_z + step > ground.surface_z)
                        ground.top
                    else if (world_z >= ground.surface_z - ground.subsoil_depth)
                        ground.subsoil
                    else if (world_z <= gen.bedrock_z)
                        .bedrock
                    else
                        .stone;
                }

                // Neither stone nor caves lie above this height.
                const inside_top_z: i32 = ground.surface_z - @min(ground.subsoil_depth, cave_cover) - 1;
                if (inside) |*noise| {
                    if (bottom_z <= inside_top_z) {
                        const worked: usize = @min(_usize(@divFloor(inside_top_z - bottom_z, step)) + 1, size_z);
                        noise.workColumn(
                            x_m,
                            metersAt((box.first[1] + _i32(y)) * step),
                            ground.surface_z,
                            bottom_z,
                            self.pos.voxel_size,
                            out_slots[column_start..][0..worked],
                        );
                    }
                }
                if (ground.has_overhang) {
                    const floor_z: i32 = ground.surface_z - overhang_floor;
                    const roof_z: i32 = ground.surface_z - overhang_roof;
                    for (out_slots[column_start..][0..size_z], 0..) |*slot, up| {
                        const world_z: i32 = bottom_z + _i32(up);
                        if (world_z >= floor_z and world_z < roof_z) {
                            slot.* = .air;
                        }
                    }
                }
            }
        }

        for (self.plants.items) |plant| {
            stampPlant(plant, self.pos.voxel_size, box, out_slots);
        }
    }
};

/// Fills `out_chunk` with the untouched land at its place and level (`voxel_size` 1..32), and tells between which
/// heights the column it lies in has something to show. Called by `ServerWorld.getOrGenerateChunk` (`world_sim.zig`)
/// and `runReleaseBenchmarks`; the workers build a whole column at once (`column_kernel.buildColumn`).
pub fn generateChunk(
    generator: *const TerrainGenerator,
    allocator: Allocator,
    out_chunk: *voxel.Chunk,
) Allocator.Error!voxel.GroundSpan {
    var plan: ColumnPlan = undefined;
    defer plan.deinit(allocator);
    try plan.init(allocator, generator, out_chunk.pos);
    if (out_chunk.pos.world_z > plan.span.high) {
        try out_chunk.voxels.fillUniform(allocator, voxel.Block.air);
        out_chunk.is_natural = true;
        return plan.span;
    }
    const step: i32 = out_chunk.pos.voxel_size;
    const corner: [3]i32 = .{
        @divExact(out_chunk.pos.world_x, step),
        @divExact(out_chunk.pos.world_y, step),
        @divExact(out_chunk.pos.world_z, step),
    };
    var slots: [voxel.chunk_volume]TerrainSlot = undefined;
    plan.fillSlots(.{
        .first = corner,
        .past = .{ corner[0] + voxel.chunk_size, corner[1] + voxel.chunk_size, corner[2] + voxel.chunk_size },
    }, &slots);
    try generator.packChunk(allocator, &slots, out_chunk);
    return plan.span;
}

// ============================================================================
// Unit Tests
// ============================================================================

test "TerrainGenerator: pure determinism across runs and uniform sky early-out" {
    var registry: voxel.BlockRegistry = .init(testing_allocator);
    defer registry.deinit();
    try registry.registerBuiltInBlocks();

    const gen: TerrainGenerator = .init(0xC0B12_5EED, &registry);

    // High sky chunk early-outs to uniform air (0 bytes of packed voxel indices).
    var sky_chunk: voxel.Chunk = try .init(testing_allocator, .{ .world_x = 0, .world_y = 0, .world_z = 768 });
    defer sky_chunk.deinit(testing_allocator);
    const sky_span: voxel.GroundSpan = try generateChunk(&gen, testing_allocator, &sky_chunk);
    try expect(sky_chunk.is_natural);
    try expect(sky_chunk.voxels.isUniform());
    try expectEqual(voxel.Block.air, sky_chunk.getBlock(10, 10, 10));

    // Surface chunk generated twice yields bit-for-bit identical voxels.
    const surface_pos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 };
    var chunk_a: voxel.Chunk = try .init(testing_allocator, surface_pos);
    defer chunk_a.deinit(testing_allocator);
    var chunk_b: voxel.Chunk = try .init(testing_allocator, surface_pos);
    defer chunk_b.deinit(testing_allocator);

    // Every chunk of a column tells the same span.
    try expectEqual(sky_span, try generateChunk(&gen, testing_allocator, &chunk_a));
    try expectEqual(sky_span, try generateChunk(&gen, testing_allocator, &chunk_b));

    var non_air_count: usize = 0;
    var x: usize = 0;
    while (x < voxel.chunk_size) : (x += 1) {
        var y: usize = 0;
        while (y < voxel.chunk_size) : (y += 1) {
            var z: usize = 0;
            while (z < voxel.chunk_size) : (z += 1) {
                const a: voxel.Block = chunk_a.getBlock(@intCast(x), @intCast(y), @intCast(z));
                const b: voxel.Block = chunk_b.getBlock(@intCast(x), @intCast(y), @intCast(z));
                try expectEqual(a, b);
                if (!a.isAir()) {
                    non_air_count += 1;
                }
            }
        }
    }
    try expect(non_air_count > 0);
}

fn isPlantBlock(gen: *const TerrainGenerator, typ: u16) bool {
    const blocks: voxel.BuiltInBlocks = gen.blocks;
    const plant_types: [7]u16 = .{
        blocks.oak_log,
        blocks.oak_leaves,
        blocks.spruce_log,
        blocks.spruce_leaves,
        blocks.birch_log,
        blocks.birch_leaves,
        blocks.berry_bush,
    };
    for (plant_types) |plant_type| {
        if (typ == plant_type) {
            return true;
        }
    }
    return false;
}

/// The chunks of one level over a square of columns, as high as their ground span asks for: what the tests below look
/// at. Blocks outside it read as air.
const TestLand = struct {
    chunks: ArrayList(voxel.Chunk) = .empty,
    first: [3]i32,
    past: [3]i32,
    voxel_size: u31,

    /// Generates `chunks_across` by `chunks_across` columns of chunks from the one that holds (`world_x`, `world_y`).
    fn init(
        gen: *const TerrainGenerator,
        world_x: i32,
        world_y: i32,
        chunks_across: i32,
        voxel_size: u31,
    ) !TestLand {
        const width: i32 = voxel.chunk_size * @as(i32, voxel_size);
        const first_x: i32 = @divFloor(world_x, width) * width;
        const first_y: i32 = @divFloor(world_y, width) * width;
        var land: TestLand = .{
            .first = .{ first_x, first_y, 1_000_000 },
            .past = .{ first_x + chunks_across * width, first_y + chunks_across * width, -1_000_000 },
            .voxel_size = voxel_size,
        };
        errdefer land.deinit();
        for (0.._usize(chunks_across * chunks_across)) |which| {
            const chunk_x: i32 = first_x + @rem(_i32(which), chunks_across) * width;
            const chunk_y: i32 = first_y + @divFloor(_i32(which), chunks_across) * width;
            // Any chunk of the column knows how high the others go.
            var layer_z: i32 = 0;
            var past_z: i32 = width;
            var is_first: bool = true;
            while (layer_z < past_z) : (layer_z += width) {
                var chunk: voxel.Chunk = try .init(testing_allocator, .{
                    .world_x = chunk_x,
                    .world_y = chunk_y,
                    .world_z = layer_z,
                    .voxel_size = voxel_size,
                });
                errdefer chunk.deinit(testing_allocator);
                const span: voxel.GroundSpan = try generateChunk(gen, testing_allocator, &chunk);
                if (is_first) {
                    is_first = false;
                    past_z = (@divFloor(span.high, width) + 1) * width;
                    const low_z: i32 = @divFloor(span.low, width) * width;
                    if (low_z != layer_z) {
                        chunk.deinit(testing_allocator);
                        layer_z = low_z - width;
                        continue;
                    }
                }
                land.first[2] = @min(land.first[2], layer_z);
                land.past[2] = @max(land.past[2], layer_z + width);
                try land.chunks.append(testing_allocator, chunk);
            }
        }
        return land;
    }

    fn deinit(self: *TestLand) void {
        for (self.chunks.items) |*chunk| {
            chunk.deinit(testing_allocator);
        }
        self.chunks.deinit(testing_allocator);
    }

    /// The voxel that holds a block.
    fn voxelAt(self: *const TestLand, block: [3]i32) voxel.Block {
        const step: i32 = self.voxel_size;
        const width: i32 = voxel.chunk_size * step;
        for (self.chunks.items) |*chunk| {
            const from_corner: [3]i32 = .{
                block[0] - chunk.pos.world_x,
                block[1] - chunk.pos.world_y,
                block[2] - chunk.pos.world_z,
            };
            const is_inside: bool = @min(from_corner[0], from_corner[1], from_corner[2]) >= 0 and
                @max(from_corner[0], from_corner[1], from_corner[2]) < width;
            if (is_inside) {
                return chunk.getBlock(
                    @intCast(@divFloor(from_corner[0], step)),
                    @intCast(@divFloor(from_corner[1], step)),
                    @intCast(@divFloor(from_corner[2], step)),
                );
            }
        }
        return .air;
    }

    /// Whether a block lies deeper than the lowest chunk of its column: inside the ground, where nothing was made.
    fn isTooDeep(self: *const TestLand, block: [3]i32) bool {
        const width: i32 = voxel.chunk_size * @as(i32, self.voxel_size);
        var lowest_z: i32 = 1_000_000;
        for (self.chunks.items) |*chunk| {
            const is_same_column: bool = @divFloor(block[0], width) * width == chunk.pos.world_x and
                @divFloor(block[1], width) * width == chunk.pos.world_y;
            if (is_same_column) {
                lowest_z = @min(lowest_z, chunk.pos.world_z);
            }
        }
        return block[2] < lowest_z;
    }

    /// Its type; 0 is air.
    fn typeAt(self: *const TestLand, block: [3]i32) u16 {
        return self.voxelAt(block).typ;
    }

    /// The top of the ground or the water in a column of voxels, as the player sees it, in blocks. Plants do not count.
    fn drawnTop(
        self: *const TestLand,
        gen: *const TerrainGenerator,
        world_x: i32,
        world_y: i32,
    ) i32 {
        const step: i32 = self.voxel_size;
        var z: i32 = self.past[2] - step;
        while (z >= self.first[2]) : (z -= step) {
            const typ: u16 = self.typeAt(.{ world_x, world_y, z });
            if (typ != 0 and !isPlantBlock(gen, typ)) {
                return z + step - (step - 1);
            }
        }
        return self.first[2];
    }
};

test "a column knows the blocks just beyond its walls as the columns there do, and a box of any height the same" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);
    const padded: usize = voxel.chunk_size + 2;
    const slots: []TerrainSlot = try testing_allocator.alloc(TerrainSlot, padded * padded * padded);
    defer testing_allocator.free(slots);
    const other_slots: []TerrainSlot = try testing_allocator.alloc(TerrainSlot, voxel.chunk_volume);
    defer testing_allocator.free(other_slots);

    // A mountain, a shore thirty kilometers out, and woods; the coarser levels look at the first three.
    const places_m = [_][2]i32{
        .{ -479, 519 },  .{ -30_011, 29_987 }, .{ -680, -152 }, .{ 200, 848 },   .{ -840, -112 }, .{ -660, -140 },
        .{ -470, 540 },  .{ -510, 560 },       .{ -440, 580 },  .{ -420, 520 },  .{ -500, 500 },  .{ -530, 530 },
        .{ -640, -112 }, .{ 240, 848 },        .{ 200, 648 },   .{ -700, -160 }, .{ -690, -120 }, .{ -650, -170 },
    };
    var found: [terrain_palette_len]u32 = @splat(0);
    for ([_]u31{ 1, 2, 4, 8, 16, 32 }) |voxel_size| {
        const step: i32 = voxel_size;
        const lod_level: voxel.LodLevel = @fromBackingInt(@intCast(@ctz(voxel_size)));
        for (places_m[0..(if (voxel_size == 1) places_m.len else 3)]) |place_m| {
            const place_x: i32 = inBlocksAt(place_m[0]);
            const place_y: i32 = inBlocksAt(place_m[1]);
            const surface_z: i32 = gen.sampleColumn(place_x, place_y).surface_height;
            const pos: voxel.ChunkPosition = .fromWorldPos(.{ place_x, place_y, surface_z }, lod_level);
            // The layer the ground lies in, and the one under it.
            for (0..2) |layers_down| {
                var plan: ColumnPlan = undefined;
                defer plan.deinit(testing_allocator);
                try plan.init(testing_allocator, &gen, pos);
                const first: [3]i32 = .{
                    @divExact(pos.world_x, step) - 1,
                    @divExact(pos.world_y, step) - 1,
                    @divExact(pos.world_z, step) - _i32(layers_down) * voxel.chunk_size - 1,
                };
                const past_x: i32 = first[0] + _i32(padded);
                const past_y: i32 = first[1] + _i32(padded);
                plan.fillSlots(.{ .first = first, .past = .{ past_x, past_y, first[2] + _i32(padded) } }, slots);

                for (0..padded) |up| {
                    const slice: []TerrainSlot = other_slots[0 .. padded * padded];
                    const z: i32 = first[2] + _i32(up);
                    plan.fillSlots(.{
                        .first = .{ first[0], first[1], z },
                        .past = .{ past_x, past_y, z + 1 },
                    }, slice);
                    for (slice, 0..) |slot, column| {
                        try expectEqual(slot, slots[column * padded + up]);
                    }
                }

                for (0..9) |which| {
                    const aside_x: i32 = _i32(which / 3) - 1;
                    const aside_y: i32 = _i32(which % 3) - 1;
                    var other: ColumnPlan = undefined;
                    defer other.deinit(testing_allocator);
                    try other.init(testing_allocator, &gen, .{
                        .world_x = pos.world_x + aside_x * pos.chunkWidthBlocks(),
                        .world_y = pos.world_y + aside_y * pos.chunkWidthBlocks(),
                        .world_z = 0,
                        .voxel_size = voxel_size,
                    });
                    const corner: [3]i32 = .{
                        first[0] + 1 + aside_x * voxel.chunk_size,
                        first[1] + 1 + aside_y * voxel.chunk_size,
                        first[2] + 1,
                    };
                    other.fillSlots(.{
                        .first = corner,
                        .past = .{
                            corner[0] + voxel.chunk_size,
                            corner[1] + voxel.chunk_size,
                            corner[2] + voxel.chunk_size,
                        },
                    }, other_slots);
                    for (other_slots, 0..) |slot, index| {
                        const x: i32 = corner[0] + _i32(index >> 10) - first[0];
                        const y: i32 = corner[1] + _i32((index >> 5) & 31) - first[1];
                        if (@min(x, y) < 0 or @max(x, y) >= padded) {
                            continue;
                        }
                        const up: usize = (index & 31) + 1;
                        try expectEqual(slot, slots[(_usize(x) * padded + _usize(y)) * padded + up]);
                        found[@backingInt(slot)] += 1;
                    }
                }
            }
        }
    }
    // It looked at trees and bushes, at water, at caves' ores and at scree.
    for ([_]TerrainSlot{ .spruce_leaves, .spruce_log, .berry_bush, .water, .coal_ore, .stone, .scree_gravel }) |slot| {
        try expect(found[@backingInt(slot)] > 20);
    }
}

test "a column gathers every plant that reaches into it or into the voxels just beyond its walls" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);
    for ([_]u31{ 1, 2, 4, 8 }) |voxel_size| {
        const width: i32 = voxel.chunk_size * @as(i32, voxel_size);
        var expected: u32 = 0;
        var gathered: usize = 0;
        for (0..@divExact(64, voxel_size)) |which| {
            // A row of columns through deep woods.
            const world_x: i32 = (@divFloor(inBlocks(-690), width) + _i32(which % 8)) * width;
            const world_y: i32 = (@divFloor(inBlocks(-150), width) + _i32(which / 8)) * width;
            var plants: ArrayList(flora.Plant) = .empty;
            defer plants.deinit(testing_allocator);
            try gen.gatherPlants(
                testing_allocator,
                .{ .world_x = world_x, .world_y = world_y, .world_z = 0, .voxel_size = voxel_size },
                &plants,
            );
            gathered += plants.items.len;
            // Every square meter from ten meters before the column to ten meters behind it.
            const cells: i32 = @divFloor(width, voxel.blocks_per_m) + 21;
            for (0.._usize(cells * cells)) |cell| {
                const plant: flora.Plant = gen.plantAt(
                    @divFloor(world_x, voxel.blocks_per_m) - 10 + @rem(_i32(cell), cells),
                    @divFloor(world_y, voxel.blocks_per_m) - 10 + @divFloor(_i32(cell), cells),
                    voxel_size <= coarsest_undergrowth,
                ) orelse continue;
                const range: VoxelRange = voxelsAround(plant, voxel_size);
                const reaches_it: bool = range.past[0] * voxel_size > world_x - voxel_size and
                    range.past[1] * voxel_size > world_y - voxel_size and
                    range.first[0] * voxel_size <= world_x + width and
                    range.first[1] * voxel_size <= world_y + width;
                expected += @intFromBool(reaches_it);
            }
        }
        try expect(expected > 40);
        try expectEqual(expected, gathered);
    }
}

test "every level draws the sea at one height, and no ground above the ground it was sampled from" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(24_184_097_554, &registry);

    // A bay near the trailhead, at every level: the water's top is a third of a meter above the world's zero.
    for ([_]u31{ 1, 2, 4, 8, 16, 32 }) |voxel_size| {
        const step: i32 = voxel_size;
        var bay: TestLand = try .init(&gen, inBlocks(-200), inBlocks(288), 1, voxel_size);
        defer bay.deinit();
        var sea_columns: u32 = 0;
        for (0..voxel.chunk_size * voxel.chunk_size) |column| {
            const world_x: i32 = bay.first[0] + _i32(column / voxel.chunk_size) * step;
            const world_y: i32 = bay.first[1] + _i32(column % voxel.chunk_size) * step;
            if (bay.typeAt(.{ world_x, world_y, 0 }) == registry.built_ins.water) {
                try expectEqual(gen.sea_level_z + 1, bay.drawnTop(&gen, world_x, world_y));
                sea_columns += 1;
            }
        }
        try expect(sea_columns > 100);
    }

    // The meadow of the trailhead, against the real ground, or the stream over it, at the same places. Full detail
    // draws it exactly.
    for ([_]u31{ 1, 2, 4 }) |voxel_size| {
        const step: i32 = voxel_size;
        var meadow: TestLand = try .init(&gen, inBlocks(-320), inBlocks(256), 2, voxel_size);
        defer meadow.deinit();
        for (0..4 * voxel.chunk_size * voxel.chunk_size) |column| {
            const world_x: i32 = meadow.first[0] + _i32(column / (2 * voxel.chunk_size)) * step;
            const world_y: i32 = meadow.first[1] + _i32(column % (2 * voxel.chunk_size)) * step;
            const real: ColumnSample = gen.sampleColumn(world_x, world_y);
            const real_top: i32 = @max(real.surface_height, real.water_level_z) + 1;
            const drawn_top: i32 = meadow.drawnTop(&gen, world_x, world_y);
            try expect(drawn_top <= real_top and drawn_top > real_top - step);
        }
    }
}

test "a chunk knows its columns bit for bit as a single look at the ground does, high up and far out" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);
    // Around the trailhead, across the world's zero, and thirty kilometers out, where a sixth digit is a block.
    const places_m: [4][2]i32 = .{ .{ -320, 288 }, .{ -5, -5 }, .{ -479, 519 }, .{ 30_011, -29_987 } };
    for (places_m) |place_m| {
        var land: TestLand = try .init(
            &gen,
            place_m[0] * voxel.blocks_per_m,
            place_m[1] * voxel.blocks_per_m,
            1,
            1,
        );
        defer land.deinit();
        for (0..voxel.chunk_size * voxel.chunk_size) |column| {
            const world_x: i32 = land.first[0] + _i32(column / voxel.chunk_size);
            const world_y: i32 = land.first[1] + _i32(column % voxel.chunk_size);
            const real: ColumnSample = gen.sampleColumn(world_x, world_y);
            const real_top: i32 = @max(real.surface_height, real.water_level_z) + 1;
            try expectEqual(real_top, land.drawnTop(&gen, world_x, world_y));
        }
    }
}

/// Every plant whose foot stands in `land`, bushes and logs too.
fn plantsOf(
    gen: *const TerrainGenerator,
    land: *const TestLand,
    out_plants: *ArrayList(flora.Plant),
) !void {
    var cell_x: i32 = @divFloor(land.first[0], voxel.blocks_per_m);
    while (cell_x * voxel.blocks_per_m < land.past[0]) : (cell_x += 1) {
        var cell_y: i32 = @divFloor(land.first[1], voxel.blocks_per_m);
        while (cell_y * voxel.blocks_per_m < land.past[1]) : (cell_y += 1) {
            if (gen.plantAt(cell_x, cell_y, true)) |plant| {
                try out_plants.append(testing_allocator, plant);
            }
        }
    }
}

test "plants stand whole across the walls between chunks" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);
    // Deep woods southwest of the trailhead, six chunks across.
    var land: TestLand = try .init(&gen, inBlocks(-680), inBlocks(-152), 6, 1);
    defer land.deinit();
    var plants: ArrayList(flora.Plant) = .empty;
    defer plants.deinit(testing_allocator);
    try plantsOf(&gen, &land, &plants);

    var found: [std.enums.values(flora.Kind).len]u32 = @splat(0);
    var across_walls: u32 = 0;
    for (plants.items) |plant| {
        const box: flora.Box = flora.boxOf(plant, voxel.block_m);
        const box_low: [3]f32 = box.low;
        const box_high: [3]f32 = box.high;
        var low: [3]i32 = undefined;
        var high: [3]i32 = undefined;
        for (0..3) |axis| {
            low[axis] = plant.foot[axis] + floori(i32, box_low[axis] / voxel.block_m);
            high[axis] = plant.foot[axis] + ceili(i32, box_high[axis] / voxel.block_m);
        }
        const is_whole_in_land: bool = low[0] >= land.first[0] and
            low[1] >= land.first[1] and
            high[0] < land.past[0] and
            high[1] < land.past[1];
        if (!is_whole_in_land) {
            continue;
        }
        found[@backingInt(plant.kind)] += 1;
        const crosses_x: bool = @divFloor(low[0], voxel.chunk_size) != @divFloor(high[0], voxel.chunk_size);
        const crosses_y: bool = @divFloor(low[1], voxel.chunk_size) != @divFloor(high[1], voxel.chunk_size);
        if (crosses_x and crosses_y) {
            across_walls += 1;
        }
        var x: i32 = low[0];
        while (x <= high[0]) : (x += 1) {
            var y: i32 = low[1];
            while (y <= high[1]) : (y += 1) {
                var z: i32 = low[2];
                while (z <= high[2]) : (z += 1) {
                    // The middle of the block, from the middle of the lower side of the foot.
                    const middle: Vec3 = .{
                        _f32(x - plant.foot[0]) * voxel.block_m,
                        _f32(y - plant.foot[1]) * voxel.block_m,
                        (_f32(z - plant.foot[2]) + 0.5) * voxel.block_m,
                    };
                    if (land.isTooDeep(.{ x, y, z })) {
                        continue;
                    }
                    const typ: u16 = land.typeAt(.{ x, y, z });
                    const is_ground: bool = typ != 0 and !isPlantBlock(&gen, typ);
                    switch (flora.partAt(plant, middle, voxel.block_m)) {
                        .nothing => {},
                        .leaves => try expect(typ != 0),
                        .wood => try expect(is_ground or
                            typ == gen.blocks.oak_log or
                            typ == gen.blocks.birch_log or
                            typ == gen.blocks.spruce_log),
                    }
                }
            }
        }
    }
    try expect(found[@backingInt(flora.Kind.spruce)] >= 40);
    try expect(found[@backingInt(flora.Kind.bush)] >= 10);
    try expect(found[@backingInt(flora.Kind.thicket)] >= 80);
    try expect(found[@backingInt(flora.Kind.young_spruce)] >= 60);
    // Some of them stand on the corner of four chunks.
    try expect(across_walls >= 4);
}

test "the grain of a fallen log runs along it" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);
    var land: TestLand = try .init(&gen, inBlocks(-680), inBlocks(-152), 6, 1);
    defer land.deinit();
    var plants: ArrayList(flora.Plant) = .empty;
    defer plants.deinit(testing_allocator);
    try plantsOf(&gen, &land, &plants);

    var along: [2]u32 = @splat(0);
    for (plants.items) |plant| {
        if (plant.kind != .fallen_log) {
            continue;
        }
        const box: flora.Box = flora.boxOf(plant, voxel.block_m);
        const is_long_in_x: bool = box.high[0] - box.low[0] > box.high[1] - box.low[1];
        const grain: voxel.Neighbor = if (is_long_in_x) .pos_x else .pos_y;
        // Its wood lies somewhere above the ground at its foot.
        const wood: voxel.Block = for (0..4) |up| {
            const found: voxel.Block =
                land.voxelAt(.{ plant.foot[0], plant.foot[1], plant.foot[2] + _i32(up) });
            if (found.typ == gen.blocks.oak_log or found.typ == gen.blocks.spruce_log) {
                break found;
            }
        } else continue;
        try expectEqual(@as(u16, @backingInt(grain)), wood.data);
        along[if (is_long_in_x) 0 else 1] += 1;
    }
    try expect(@min(along[0], along[1]) >= 2);
}

test "a wood is the same wood at every level that has trees" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);
    var real_m3: f32 = 0.0;
    var real_middle_m: f32 = 0.0;
    for ([_]u31{ 1, 2, 4, 8 }) |voxel_size| {
        // The same 85 m by 85 m of ground at each level.
        var land: TestLand = try .init(
            &gen,
            inBlocks(-680),
            inBlocks(-152),
            @divExact(coarsest_trees, voxel_size),
            voxel_size,
        );
        defer land.deinit();
        var plants: ArrayList(flora.Plant) = .empty;
        defer plants.deinit(testing_allocator);
        try plantsOf(&gen, &land, &plants);

        const step: i32 = voxel_size;
        const half: f32 = _f32(step) * 0.5;
        var tree_voxels: u32 = 0;
        // Where the middles of the trees' voxels are drawn, in blocks from the foot of the tree next to each.
        var from_foot_sum: Vec3 = .{ 0.0, 0.0, 0.0 };
        for (land.chunks.items) |*chunk| {
            for (0..voxel.chunk_volume) |index| {
                const local: [3]i32 = .{ _i32(index >> 10), _i32((index >> 5) & 31), _i32(index & 31) };
                const block: voxel.Block = chunk.getBlock(@intCast(local[0]), @intCast(local[1]), @intCast(local[2]));
                const is_lying_log: bool = block.data != 0;
                const is_tree: bool = isPlantBlock(&gen, block.typ) and block.typ != gen.blocks.berry_bush;
                if (!is_tree or is_lying_log) {
                    continue;
                }
                tree_voxels += 1;
                var nearest: Vec3 = .{ 1000.0, 1000.0, 0.0 };
                for (plants.items) |plant| {
                    const from_foot: Vec3 = .{
                        _f32(chunk.pos.world_x + local[0] * step - plant.foot[0]) + half - 0.5,
                        _f32(chunk.pos.world_y + local[1] * step - plant.foot[1]) + half - 0.5,
                        _f32(chunk.pos.world_z + (local[2] - 1) * step + 1 - plant.foot[2]) + half,
                    };
                    const is_nearer: bool = from_foot[0] * from_foot[0] + from_foot[1] * from_foot[1] <
                        nearest[0] * nearest[0] + nearest[1] * nearest[1];
                    if (plant.kind.isTree() and is_nearer) {
                        nearest = from_foot;
                    }
                }
                from_foot_sum += nearest;
            }
        }
        const middle_m: Vec3 = from_foot_sum * splat3(voxel.block_m / _f32(tree_voxels));
        const voxel_m: f32 = metersAt(step);
        const trees_m3: f32 = _f32(tree_voxels) * voxel_m * voxel_m * voxel_m;
        if (voxel_size == 1) {
            real_m3 = trees_m3;
            real_middle_m = middle_m[2];
            try expect(real_m3 > 2000.0 and real_middle_m > 3.0);
        }
        // In the coarsest cubes every bare trunk is as wide as one cube (`flora.zig`), and full of leaves.
        const is_coarsest: bool = voxel_size == coarsest_trees;
        const most: f32 = if (is_coarsest) 2.1 else 1.15;
        const farthest_aside_m: f32 = if (is_coarsest) 0.3 else 0.1;
        const farthest_down_m: f32 = if (is_coarsest) 1.0 else 0.32;
        try expect(trees_m3 > real_m3 * 0.85 and trees_m3 < real_m3 * most);
        try expect(@max(@abs(middle_m[0]), @abs(middle_m[1])) < farthest_aside_m);
        try expect(@abs(middle_m[2] - real_middle_m) < farthest_down_m);
    }
}

test "the ground span holds all there is to see of a column" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);
    // Woods, the sea, and the highest mountain within a kilometer of the trailhead.
    var peak_m: [2]i32 = .{ 0, 0 };
    var peak: i32 = 0;
    for (0..80 * 80) |which| {
        const x_m: i32 = -1300 + _i32(which % 80) * 25;
        const y_m: i32 = -700 + _i32(which / 80) * 25;
        const surface: i32 = gen.sampleColumn(inBlocksAt(x_m), inBlocksAt(y_m)).surface_height;
        if (surface > peak) {
            peak = surface;
            peak_m = .{ x_m, y_m };
        }
    }
    try expect(peak > inBlocks(40));
    for ([_][2]i32{ .{ -680, -152 }, .{ -200, 288 }, peak_m }) |place_m| {
        for ([_]u31{ 1, 4, 16, 32 }) |voxel_size| {
            var land: TestLand = try .init(&gen, inBlocksAt(place_m[0]), inBlocksAt(place_m[1]), 1, voxel_size);
            defer land.deinit();
            // Nothing is above the highest chunk.
            var above: voxel.Chunk = try .init(testing_allocator, .{
                .world_x = land.first[0],
                .world_y = land.first[1],
                .world_z = land.past[2],
                .voxel_size = voxel_size,
            });
            defer above.deinit(testing_allocator);
            const span: voxel.GroundSpan = try generateChunk(&gen, testing_allocator, &above);
            try expect(above.voxels.isUniform() and above.getBlock(0, 0, 0).isAir());
            try expect(span.low <= span.high and span.high < land.past[2] and span.low >= land.first[2]);
            // Under every column there is ground, down to where the lowest one ends, and beside it too.
            const step: i32 = voxel_size;
            for (0..34 * 34) |which| {
                const world_x: i32 = land.first[0] + (_i32(which % 34) - 1) * step;
                const world_y: i32 = land.first[1] + (_i32(which / 34) - 1) * step;
                // The levels leave out what is too narrow for them, so only the finest agrees with a single look.
                if (voxel_size == 1) {
                    const column: ColumnSample = gen.sampleColumn(world_x, world_y);
                    try expect(column.surface_height >= span.low);
                }
                const is_inside: bool = world_x >= land.first[0] and
                    world_y >= land.first[1] and
                    world_x < land.past[0] and
                    world_y < land.past[1];
                if (is_inside and voxel_size >= 4) {
                    try expect(land.typeAt(.{ world_x, world_y, land.first[2] }) != 0);
                }
            }
        }
    }
}
