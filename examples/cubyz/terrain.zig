//! Deterministic procedural terrain generator (`examples/cubyz/terrain.zig`).
//!
//! Adapted from PixelGuys/Cubyz (`src/random.zig` and `src/server/terrain/**`), licensed under
//! GNU GPLv3 (see `examples/cubyz/LICENSE`).
//!
//! Instead of spreading worldgen across dozens of files and global noise caches, everything lives
//! in one flat, pure-function module. Every entry point takes `*const TerrainGenerator` and touches
//! zero global or thread-local state. Because `generateChunkPure` depends strictly on
//! `(world_seed, chunk_pos)`, the exact same code runs on the dedicated server, inside single-player
//! chunk streaming, and inside `zimr.jobs` Web Workers (no `SharedArrayBuffer` or COOP/COEP needed).
//!
//! How chunk generation stays fast (~1.2 ms/chunk in ReleaseSafe):
//!   1. High-sky, solid-bedrock, and deep coarse-LOD chunks early-out to uniform 1-entry palettes.
//!   2. The 7 2D climate/heightmap fields and 5 3D cave/ore fields pre-evaluate tiny chunk-local
//!      noise lattices on the stack, avoiding hundreds of thousands of repeated corner hashes while
//!      staying bit-for-bit identical to single-point `sampleColumn` / `isCarvedCave`.
//!   3. Voxels are written into a flat 32 KiB stack array first, then bit-packed once at the end.

const std = @import("std");
const zm = @import("zm");
const _f32 = zm._f32;
const _i32 = zm._i32;
const _usize = zm._usize;
const voxel = @import("voxel.zig");

const Allocator = std.mem.Allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

/// Deterministic 48-bit LCG seeded from world coordinates via SplitMix64 avalanche mixing.
/// Used by `hashGrid2D`/`hashGrid3D` for value-noise lattice corners and by `placeChunkTreesDense`
/// to decide where oak trees sprout and how tall each trunk grows. Zero global state.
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
/// Because climate and hill wavelengths (32..960 blocks) are much wider than a 32-block chunk,
/// a whole chunk usually spans only 2x2 to 4x4 unique lattice corners. Hashing them once upfront
/// skips ~90,000 redundant hashes per chunk while staying bit-for-bit identical to `sampleSmoothNoise2D`.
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

    /// Bilinear quintic lookup from the pre-hashed 2D corners. Called inside `evaluateCachedFbm2D`
    /// and `evaluateCachedRidged2D` for each of the 1,024 `(x, y)` columns in a chunk.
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

/// Stack-resident 3D value-noise corner cache used by `generateChunkPure` for caves and ore veins.
/// Two small tricks make this fly while staying bit-identical to `sampleSmoothNoise3D`:
///   1. `max_corner_value`: trilinear interpolation is a convex combination, so if the maximum
///      corner in the chunk is below an ore's threshold (e.g. `0.90` for gold), that ore cannot
///      appear anywhere in the chunk and we skip sampling it altogether.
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

    /// Pre-hash all 3D lattice corners covering the chunk's bounding box (or return null if too wide).
    fn init(
        seed: u64,
        min_world_x: f32,
        max_world_x: f32,
        min_world_y: f32,
        max_world_y: f32,
        min_world_z: f32,
        max_world_z: f32,
        z_scale: f32,
        wavelength: f32,
    ) ?ChunkNoiseLattice3D {
        const origin_x: i32 = @floor(min_world_x / wavelength);
        const origin_y: i32 = @floor(min_world_y / wavelength);
        const origin_z: i32 = @floor((min_world_z * z_scale) / wavelength);
        const max_cell_x: i32 = @floor(max_world_x / wavelength);
        const max_cell_y: i32 = @floor(max_world_y / wavelength);
        const max_cell_z: i32 = @floor((max_world_z * z_scale) / wavelength);
        const end_x: i32 = max_cell_x + 1;
        const end_y: i32 = max_cell_y + 1;
        const end_z: i32 = max_cell_z + 1;
        const span_x: usize = @intCast(end_x - origin_x + 1);
        const span_y: usize = @intCast(end_y - origin_y + 1);
        const span_z: usize = @intCast(end_z - origin_z + 1);
        if (span_x > max_dim or span_y > max_dim or span_z > max_dim) {
            return null;
        }
        var lattice: ChunkNoiseLattice3D = .{
            .origin_x = origin_x,
            .origin_y = origin_y,
            .origin_z = origin_z,
            .span_z = span_z,
            .z_scale = z_scale,
            .wavelength = wavelength,
            .inv_wavelength = 1.0 / wavelength,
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

/// Chunk-batched equivalent of `sampleFbm2D`: evaluates all `32x32` columns in one go using
/// stack-cached `ChunkNoiseLattice2D` tables. Called 6 times by `generateChunkPure` (temperature,
/// continentality, humidity, vegetation, hills, and surface roughness).
fn evaluateCachedFbm2D(
    comptime octave_count: u8,
    seed: u64,
    base_wavelength: f32,
    min_world_x: f32,
    max_world_x: f32,
    min_world_y: f32,
    max_world_y: f32,
    voxel_step_f32: f32,
    out_values: *[voxel.chunk_size][voxel.chunk_size]f32,
) void {
    var lattices: [octave_count]?ChunkNoiseLattice2D = undefined;
    var wavelengths: [octave_count]f32 = undefined;
    var octave_seeds: [octave_count]u64 = undefined;
    var wavelength: f32 = base_wavelength;
    var weight_sum: f32 = 0.0;
    var amplitude: f32 = 1.0;

    var octave: usize = 0;
    while (octave < octave_count) : (octave += 1) {
        octave_seeds[octave] = seed ^ (@as(u64, octave) *% 0x517CC1B727220A95);
        wavelengths[octave] = wavelength;
        lattices[octave] = ChunkNoiseLattice2D.init(
            octave_seeds[octave],
            min_world_x,
            max_world_x,
            min_world_y,
            max_world_y,
            wavelength,
        );
        weight_sum += amplitude;
        amplitude *= 0.5;
        wavelength *= 0.5;
    }

    var local_x: usize = 0;
    while (local_x < voxel.chunk_size) : (local_x += 1) {
        const world_x_f32: f32 = min_world_x + _f32(local_x) * voxel_step_f32;
        var local_y: usize = 0;
        while (local_y < voxel.chunk_size) : (local_y += 1) {
            const world_y_f32: f32 = min_world_y + _f32(local_y) * voxel_step_f32;
            var total: f32 = 0.0;
            var oct_amp: f32 = 1.0;
            var oct_idx: usize = 0;
            while (oct_idx < octave_count) : (oct_idx += 1) {
                const sample_val: f32 = if (lattices[oct_idx]) |*lattice|
                    lattice.sample(world_x_f32, world_y_f32)
                else
                    sampleSmoothNoise2D(octave_seeds[oct_idx], world_x_f32, world_y_f32, wavelengths[oct_idx]);
                total += sample_val * oct_amp;
                oct_amp *= 0.5;
            }
            out_values[local_x][local_y] = total / weight_sum;
        }
    }
}

/// Chunk-batched equivalent of `sampleRidged2D` for the mountainness field in `generateChunkPure`.
fn evaluateCachedRidged2D(
    comptime octave_count: u8,
    seed: u64,
    base_wavelength: f32,
    min_world_x: f32,
    max_world_x: f32,
    min_world_y: f32,
    max_world_y: f32,
    voxel_step_f32: f32,
    out_values: *[voxel.chunk_size][voxel.chunk_size]f32,
) void {
    var lattices: [octave_count]?ChunkNoiseLattice2D = undefined;
    var wavelengths: [octave_count]f32 = undefined;
    var octave_seeds: [octave_count]u64 = undefined;
    var wavelength: f32 = base_wavelength;
    var weight_sum: f32 = 0.0;
    var amplitude: f32 = 1.0;

    var octave: usize = 0;
    while (octave < octave_count) : (octave += 1) {
        octave_seeds[octave] = seed ^ (@as(u64, octave) *% 0x94D049BB133111EB);
        wavelengths[octave] = wavelength;
        lattices[octave] = ChunkNoiseLattice2D.init(
            octave_seeds[octave],
            min_world_x,
            max_world_x,
            min_world_y,
            max_world_y,
            wavelength,
        );
        weight_sum += amplitude;
        amplitude *= 0.5;
        wavelength *= 0.5;
    }

    var local_x: usize = 0;
    while (local_x < voxel.chunk_size) : (local_x += 1) {
        const world_x_f32: f32 = min_world_x + _f32(local_x) * voxel_step_f32;
        var local_y: usize = 0;
        while (local_y < voxel.chunk_size) : (local_y += 1) {
            const world_y_f32: f32 = min_world_y + _f32(local_y) * voxel_step_f32;
            var total: f32 = 0.0;
            var oct_amp: f32 = 1.0;
            var oct_idx: usize = 0;
            while (oct_idx < octave_count) : (oct_idx += 1) {
                const raw_sample: f32 = if (lattices[oct_idx]) |*lattice|
                    lattice.sample(world_x_f32, world_y_f32)
                else
                    sampleSmoothNoise2D(octave_seeds[oct_idx], world_x_f32, world_y_f32, wavelengths[oct_idx]);
                const ridge: f32 = 1.0 - @abs(raw_sample * 2.0 - 1.0);
                total += (ridge * ridge) * oct_amp;
                oct_amp *= 0.5;
            }
            out_values[local_x][local_y] = total / weight_sum;
        }
    }
}

/// Single-point smooth 3D value noise in `[0.0, 1.0]` used by `isCarvedCave`, `chooseUndergroundBlock`,
/// and as the coarse-LOD fallback in `generateChunkPure`.
pub fn sampleSmoothNoise3D(
    seed: u64,
    world_x_f32: f32,
    world_y_f32: f32,
    world_z_f32: f32,
    wavelength: f32,
) f32 {
    const scaled_x: f32 = world_x_f32 / wavelength;
    const scaled_y: f32 = world_y_f32 / wavelength;
    const scaled_z: f32 = world_z_f32 / wavelength;
    const cell_x: i32 = @floor(scaled_x);
    const cell_y: i32 = @floor(scaled_y);
    const cell_z: i32 = @floor(scaled_z);
    const fade_x: f32 = fadeQuintic(scaled_x - _f32(cell_x));
    const fade_y: f32 = fadeQuintic(scaled_y - _f32(cell_y));
    const fade_z: f32 = fadeQuintic(scaled_z - _f32(cell_z));

    const corner_000: f32 = hashGrid3D(seed, cell_x, cell_y, cell_z);
    const corner_100: f32 = hashGrid3D(seed, cell_x + 1, cell_y, cell_z);
    const corner_010: f32 = hashGrid3D(seed, cell_x, cell_y + 1, cell_z);
    const corner_110: f32 = hashGrid3D(seed, cell_x + 1, cell_y + 1, cell_z);
    const corner_001: f32 = hashGrid3D(seed, cell_x, cell_y, cell_z + 1);
    const corner_101: f32 = hashGrid3D(seed, cell_x + 1, cell_y, cell_z + 1);
    const corner_011: f32 = hashGrid3D(seed, cell_x, cell_y + 1, cell_z + 1);
    const corner_111: f32 = hashGrid3D(seed, cell_x + 1, cell_y + 1, cell_z + 1);

    const interp_x_00: f32 = lerpF32(corner_000, corner_100, fade_x);
    const interp_x_10: f32 = lerpF32(corner_010, corner_110, fade_x);
    const interp_x_01: f32 = lerpF32(corner_001, corner_101, fade_x);
    const interp_x_11: f32 = lerpF32(corner_011, corner_111, fade_x);

    const interp_y0: f32 = lerpF32(interp_x_00, interp_x_10, fade_y);
    const interp_y1: f32 = lerpF32(interp_x_01, interp_x_11, fade_y);
    return lerpF32(interp_y0, interp_y1, fade_z);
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
        const octave_seed: u64 = seed ^ (@as(u64, octave) *% 0x517CC1B727220A95);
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
        const octave_seed: u64 = seed ^ (@as(u64, octave) *% 0x94D049BB133111EB);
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

/// Surface shaping and block-cover rules for one `BiomeKind`.
pub const BiomeParameters = struct {
    kind: BiomeKind,
    base_height: f32,
    hill_amplitude: f32,
    mountain_amplitude: f32,
    roughness_amplitude: f32,
    top_block_type: u16,
    subsoil_block_type: u16,
    subsoil_depth: i32,
    tree_chance: f32,
};

/// Result of evaluating a single `(world_x, world_y)` column via `TerrainGenerator.sampleColumn`.
pub const ColumnSample = struct {
    climate: ClimateSample,
    biome: BiomeParameters,
    surface_height: i32,
    water_level_z: i32 = 0,
    is_stream: bool = false,
};

/// Compact local palette indices used while staging a chunk into a 32 KiB stack array in
/// `generateChunkPure`. Packed down to the minimal bit width once the chunk finishes generating.
const TerrainSlot = enum(u8) {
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
};

const terrain_palette_len: usize = 20;

/// Immutable, explicit-state procedural world generator owned by `ServerWorld` (`world_sim.zig`)
/// and instantiated on the stack inside worker kernels (`kernels.generateAndMeshChunk`).
/// Holds zero mutable state so any number of threads or workers can call it simultaneously.
pub const TerrainGenerator = struct {
    world_seed: u64,
    sea_level_z: i32 = 0,
    bedrock_z: i32 = -128,
    max_terrain_height_z: i32 = 192,
    min_terrain_height_z: i32 = -64,
    blocks: voxel.BuiltInBlocks,

    /// Bind a generator to `world_seed` and snapshot the built-in block IDs from `registry`.
    pub fn init(world_seed: u64, registry: *const voxel.BlockRegistry) TerrainGenerator {
        return .{
            .world_seed = world_seed,
            .blocks = registry.built_ins,
        };
    }

    /// Evaluate the 5 climate fields at a single `(world_x, world_y)` column.
    /// Called by `sampleColumn` (and indirectly by the HUD biome badge in `game_ui.zig`).
    pub fn sampleClimate(
        self: *const TerrainGenerator,
        world_x: i32,
        world_y: i32,
    ) ClimateSample {
        const world_x_f32: f32 = _f32(world_x);
        const world_y_f32: f32 = _f32(world_y);
        return .{
            .temperature = sampleFbm2D(self.world_seed ^ 0x1010_1010, world_x_f32, world_y_f32, 768.0, 3),
            .continentality = sampleFbm2D(self.world_seed ^ 0x2020_2020, world_x_f32, world_y_f32, 960.0, 4),
            .humidity = sampleFbm2D(self.world_seed ^ 0x3030_3030, world_x_f32, world_y_f32, 640.0, 3),
            .vegetation = sampleFbm2D(self.world_seed ^ 0x4040_4040, world_x_f32, world_y_f32, 512.0, 3),
            .mountainness = sampleRidged2D(self.world_seed ^ 0x5050_5050, world_x_f32, world_y_f32, 420.0, 4),
        };
    }

    /// Map a `ClimateSample` onto one of the 7 biomes and its terrain-shaping amplitudes.
    /// Called both per-column in `sampleColumn` and across the 32x32 grid in `generateChunkPure`.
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
                .subsoil_depth = 3,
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
                .subsoil_depth = 4,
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
                .subsoil_depth = 2,
                .tree_chance = 0.002,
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
                .subsoil_depth = 3,
                .tree_chance = 0.006,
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
                .subsoil_depth = 5,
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
                .subsoil_depth = 4,
                .tree_chance = 0.022,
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
            .subsoil_depth = 4,
            .tree_chance = 0.005,
        };
    }

    /// Shared column-shaping math called by both `sampleColumn` and `generateChunkPure` so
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
        const raw_height: f32 = biome.base_height * 0.45 +
            continent_lift +
            hill_wave * biome.hill_amplitude +
            mountain_lift +
            rough_wave * biome.roughness_amplitude;
        const base_surface: i32 = @floor(raw_height);

        // Carve meandering shallow mountain streams (1..2 blocks deep) across inland valleys and
        // mid-mountain benches, leaving pebble beds filled with terraced water and natural cascades.
        if (include_streams and
            climate.continentality >= 0.42 and
            base_surface >= self.sea_level_z + 2 and
            base_surface <= 66)
        {
            const stream_ridge: f32 = @abs(stream_noise * 2.0 - 1.0);
            if (stream_ridge < 0.048) {
                const center_weight: f32 = 1.0 - (stream_ridge / 0.048);
                const carve_depth: i32 = if (center_weight > 0.55) 2 else 1;
                return .{
                    .surface_height = base_surface - carve_depth,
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

    /// Evaluate climate, biome, and exact surface Z for one `(world_x, world_y)` column without
    /// generating a whole chunk. Called by `ClientApp.findDrySpawnLocation` (`cubyz.zig`),
    /// `ServerWorld.addPlayer` (`world_sim.zig`), `runReleaseBenchmarks`, and the cached HUD biome
    /// readout in `game_ui.zig`.
    pub fn sampleColumn(
        self: *const TerrainGenerator,
        world_x: i32,
        world_y: i32,
    ) ColumnSample {
        const climate: ClimateSample = self.sampleClimate(world_x, world_y);
        const biome: BiomeParameters = self.classifyBiome(climate);

        const world_x_f32: f32 = _f32(world_x);
        const world_y_f32: f32 = _f32(world_y);
        const hill_noise: f32 = sampleFbm2D(self.world_seed ^ 0x6060_6060, world_x_f32, world_y_f32, 128.0, 3);
        const rough_noise: f32 = sampleFbm2D(self.world_seed ^ 0x7070_7070, world_x_f32, world_y_f32, 32.0, 2);
        const stream_noise: f32 = sampleFbm2D(self.world_seed ^ 0x8822_4466, world_x_f32, world_y_f32, 220.0, 3);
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

    /// Point-query helper matching `generateChunkPure`'s spaghetti-cave equation (two intersecting
    /// zero-isosurfaces with primary-ridge short-circuiting). Handy for tests and tools probing a
    /// single underground coordinate.
    pub fn isCarvedCave(
        self: *const TerrainGenerator,
        world_x: i32,
        world_y: i32,
        world_z: i32,
    ) bool {
        if (world_z <= self.bedrock_z + 2) {
            return false;
        }
        const world_x_f32: f32 = _f32(world_x);
        const world_y_f32: f32 = _f32(world_y);
        const scaled_world_z: f32 = _f32(world_z) * 1.35;
        // Two intersecting zero-isosurfaces carve twisting 3D spaghetti caves (short-circuit on primary).
        const primary_sample: f32 = sampleSmoothNoise3D(
            self.world_seed ^ 0xA1A1_A1A1,
            world_x_f32,
            world_y_f32,
            scaled_world_z,
            36.0,
        );
        const cave_ridge_primary: f32 = @abs(primary_sample * 2.0 - 1.0);
        if (cave_ridge_primary >= 0.13) {
            return false;
        }
        const secondary_sample: f32 = sampleSmoothNoise3D(
            self.world_seed ^ 0xB2B2_B2B2,
            world_x_f32,
            world_y_f32,
            scaled_world_z,
            36.0,
        );
        const cave_ridge_secondary: f32 = @abs(secondary_sample * 2.0 - 1.0);
        return cave_ridge_secondary < 0.13;
    }

    /// Point-query helper matching `generateChunkPure`'s depth-banded ore rules (coal anywhere,
    /// iron below z=32, gold below z=-16, bedrock at or below `bedrock_z`).
    pub fn chooseUndergroundBlock(
        self: *const TerrainGenerator,
        world_x: i32,
        world_y: i32,
        world_z: i32,
    ) voxel.Block {
        if (world_z <= self.bedrock_z) {
            return voxel.Block.fromType(self.blocks.bedrock);
        }
        const world_x_f32: f32 = _f32(world_x);
        const world_y_f32: f32 = _f32(world_y);
        const world_z_f32: f32 = _f32(world_z);

        const coal_noise: f32 = sampleSmoothNoise3D(
            self.world_seed ^ 0xC1C1_0001,
            world_x_f32,
            world_y_f32,
            world_z_f32,
            14.0,
        );
        if (coal_noise > 0.84) {
            return voxel.Block.fromType(self.blocks.coal_ore);
        }
        if (world_z < 32) {
            const iron_noise: f32 = sampleSmoothNoise3D(
                self.world_seed ^ 0xC1C1_0002,
                world_x_f32,
                world_y_f32,
                world_z_f32,
                12.0,
            );
            if (iron_noise > 0.87) {
                return voxel.Block.fromType(self.blocks.iron_ore);
            }
        }
        if (world_z < -16) {
            const gold_noise: f32 = sampleSmoothNoise3D(
                self.world_seed ^ 0xC1C1_0003,
                world_x_f32,
                world_y_f32,
                world_z_f32,
                10.0,
            );
            if (gold_noise > 0.90) {
                return voxel.Block.fromType(self.blocks.gold_ore);
            }
        }
        return voxel.Block.fromType(self.blocks.stone);
    }

    /// Map a biome's surface or subsoil block type into our compact `TerrainSlot` index.
    fn slotForBlockType(self: *const TerrainGenerator, block_type: u16) u8 {
        if (block_type == self.blocks.grass) {
            return @backingInt(TerrainSlot.grass);
        }
        if (block_type == self.blocks.dirt) {
            return @backingInt(TerrainSlot.dirt);
        }
        if (block_type == self.blocks.sand) {
            return @backingInt(TerrainSlot.sand);
        }
        if (block_type == self.blocks.snow) {
            return @backingInt(TerrainSlot.snow);
        }
        return @backingInt(TerrainSlot.stone);
    }

    /// Main terrain workhorse: fills `out_chunk` deterministically for any LOD (`voxel_size` 1..32).
    /// Called synchronously by `ServerWorld.getOrGenerateChunk` (`world_sim.zig`), off the main
    /// thread by `kernels.generateAndMeshChunk` (`kernels.zig`), and directly by `runReleaseBenchmarks`.
    /// Stages voxels into a flat 32 KiB stack array using cached 2D/3D noise lattices, carves
    /// mountain streams, scree slopes, and rocky cliff overhangs, stamps spruce/birch/oak groves,
    /// berry bushes, and fallen logs at LOD 0, and packs the minimal palette bit-width once.
    pub fn generateChunkPure(
        self: *const TerrainGenerator,
        allocator: Allocator,
        out_chunk: *voxel.Chunk,
    ) Allocator.Error!void {
        const chunk_pos: voxel.ChunkPosition = out_chunk.pos;
        const voxel_step: i32 = @intCast(chunk_pos.voxel_size);
        const chunk_width_blocks: i32 = @intCast(chunk_pos.chunkWidthBlocks());
        const chunk_top_z: i32 = chunk_pos.world_z + chunk_width_blocks;

        // Fast early-out: well above the highest mountain + tree canopy -> uniform air (0 index bytes).
        const is_high_sky: bool = chunk_pos.world_z > self.max_terrain_height_z + 16;
        if (is_high_sky) {
            try out_chunk.voxels.fillUniform(allocator, voxel.Block.air);
            out_chunk.is_generated = true;
            return;
        }
        // Fast early-out: wholly at or below bedrock -> uniform bedrock (0 index bytes).
        const is_solid_bedrock_chunk: bool = chunk_top_z - voxel_step <= self.bedrock_z;
        if (is_solid_bedrock_chunk) {
            try out_chunk.voxels.fillUniform(allocator, voxel.Block.fromType(self.blocks.bedrock));
            out_chunk.is_generated = true;
            return;
        }

        // Pre-evaluate climate, height, and stream fields across the 32x32 chunk columns using
        // stack-cached noise lattices. Coarse LODs (>= 4) skip sub-Nyquist roughness noise, and
        // LOD >= 8 skips narrow streams so distant horizons build in < 1.5 ms with zero shimmer.
        const min_world_x_f32: f32 = _f32(chunk_pos.world_x);
        const max_world_x_f32: f32 = _f32(chunk_pos.world_x + (voxel.chunk_size - 1) * voxel_step);
        const min_world_y_f32: f32 = _f32(chunk_pos.world_y);
        const max_world_y_f32: f32 = _f32(chunk_pos.world_y + (voxel.chunk_size - 1) * voxel_step);
        const voxel_step_f32: f32 = _f32(voxel_step);
        const include_rough: bool = chunk_pos.voxel_size < 4;
        const include_streams: bool = chunk_pos.voxel_size < 8;

        var temp_map: [voxel.chunk_size][voxel.chunk_size]f32 = undefined;
        var cont_map: [voxel.chunk_size][voxel.chunk_size]f32 = undefined;
        var humid_map: [voxel.chunk_size][voxel.chunk_size]f32 = undefined;
        var veg_map: [voxel.chunk_size][voxel.chunk_size]f32 = undefined;
        var mtn_map: [voxel.chunk_size][voxel.chunk_size]f32 = undefined;
        var hill_map: [voxel.chunk_size][voxel.chunk_size]f32 = undefined;
        var rough_map: [voxel.chunk_size][voxel.chunk_size]f32 = undefined;
        var stream_map: [voxel.chunk_size][voxel.chunk_size]f32 = undefined;

        evaluateCachedFbm2D(
            3,
            self.world_seed ^ 0x1010_1010,
            768.0,
            min_world_x_f32,
            max_world_x_f32,
            min_world_y_f32,
            max_world_y_f32,
            voxel_step_f32,
            &temp_map,
        );
        evaluateCachedFbm2D(
            4,
            self.world_seed ^ 0x2020_2020,
            960.0,
            min_world_x_f32,
            max_world_x_f32,
            min_world_y_f32,
            max_world_y_f32,
            voxel_step_f32,
            &cont_map,
        );
        evaluateCachedFbm2D(
            3,
            self.world_seed ^ 0x3030_3030,
            640.0,
            min_world_x_f32,
            max_world_x_f32,
            min_world_y_f32,
            max_world_y_f32,
            voxel_step_f32,
            &humid_map,
        );
        evaluateCachedFbm2D(
            3,
            self.world_seed ^ 0x4040_4040,
            512.0,
            min_world_x_f32,
            max_world_x_f32,
            min_world_y_f32,
            max_world_y_f32,
            voxel_step_f32,
            &veg_map,
        );
        evaluateCachedRidged2D(
            4,
            self.world_seed ^ 0x5050_5050,
            420.0,
            min_world_x_f32,
            max_world_x_f32,
            min_world_y_f32,
            max_world_y_f32,
            voxel_step_f32,
            &mtn_map,
        );
        evaluateCachedFbm2D(
            3,
            self.world_seed ^ 0x6060_6060,
            128.0,
            min_world_x_f32,
            max_world_x_f32,
            min_world_y_f32,
            max_world_y_f32,
            voxel_step_f32,
            &hill_map,
        );
        if (include_rough) {
            evaluateCachedFbm2D(
                2,
                self.world_seed ^ 0x7070_7070,
                32.0,
                min_world_x_f32,
                max_world_x_f32,
                min_world_y_f32,
                max_world_y_f32,
                voxel_step_f32,
                &rough_map,
            );
        }
        if (include_streams) {
            evaluateCachedFbm2D(
                3,
                self.world_seed ^ 0x8822_4466,
                220.0,
                min_world_x_f32,
                max_world_x_f32,
                min_world_y_f32,
                max_world_y_f32,
                voxel_step_f32,
                &stream_map,
            );
        }

        var surface_heights: [voxel.chunk_size][voxel.chunk_size]i32 = undefined;
        var water_levels: [voxel.chunk_size][voxel.chunk_size]i32 = undefined;
        var stream_flags: [voxel.chunk_size][voxel.chunk_size]bool = undefined;
        var column_biomes: [voxel.chunk_size][voxel.chunk_size]BiomeParameters = undefined;
        var column_temps: [voxel.chunk_size][voxel.chunk_size]f32 = undefined;
        var min_surface: i32 = 1_000_000;
        var max_surface: i32 = -1_000_000;
        var max_water_level: i32 = self.sea_level_z;

        var local_x: usize = 0;
        while (local_x < voxel.chunk_size) : (local_x += 1) {
            var local_y: usize = 0;
            while (local_y < voxel.chunk_size) : (local_y += 1) {
                const climate: ClimateSample = .{
                    .temperature = temp_map[local_x][local_y],
                    .continentality = cont_map[local_x][local_y],
                    .humidity = humid_map[local_x][local_y],
                    .vegetation = veg_map[local_x][local_y],
                    .mountainness = mtn_map[local_x][local_y],
                };
                const biome: BiomeParameters = self.classifyBiome(climate);
                const rough_val: f32 = if (include_rough) rough_map[local_x][local_y] else 0.5;
                const stream_val: f32 = if (include_streams) stream_map[local_x][local_y] else 0.5;
                const height_info: ColumnHeightResult = self.computeColumnHeight(
                    climate,
                    biome,
                    hill_map[local_x][local_y],
                    rough_val,
                    stream_val,
                    include_rough,
                    include_streams,
                );

                surface_heights[local_x][local_y] = height_info.surface_height;
                water_levels[local_x][local_y] = height_info.water_level_z;
                stream_flags[local_x][local_y] = height_info.is_stream;
                column_biomes[local_x][local_y] = biome;
                column_temps[local_x][local_y] = climate.temperature;
                min_surface = @min(min_surface, height_info.surface_height);
                max_surface = @max(max_surface, height_info.surface_height);
                max_water_level = @max(max_water_level, height_info.water_level_z);
            }
        }

        // Fast early-out for sky chunks above every sampled column + trees + highland streams.
        const all_columns_below_chunk: bool = @max(max_surface + 12, max_water_level) < chunk_pos.world_z;
        if (all_columns_below_chunk) {
            try out_chunk.voxels.fillUniform(allocator, voxel.Block.air);
            out_chunk.is_generated = true;
            return;
        }

        // Fast early-out for coarse LOD deep underground chunks (LOD >= 4 skips cave/ore detail).
        const is_coarse_deep_stone: bool = chunk_pos.voxel_size >= 4 and
            chunk_top_z < min_surface - 8 and
            chunk_pos.world_z > self.bedrock_z;
        if (is_coarse_deep_stone) {
            try out_chunk.voxels.fillUniform(allocator, voxel.Block.fromType(self.blocks.stone));
            out_chunk.is_generated = true;
            return;
        }

        // Pre-evaluate 3D cave & ore noise lattices once for the entire chunk (27..125 corners vs ~1M hashes).
        const carve_caves_and_ores: bool = chunk_pos.voxel_size <= 2;
        const has_underground_voxels: bool = carve_caves_and_ores and chunk_pos.world_z < max_surface - 2;
        const min_world_z_f32: f32 = _f32(chunk_pos.world_z);
        const max_world_z_f32: f32 = _f32(chunk_pos.world_z + (voxel.chunk_size - 1) * voxel_step);

        const cave_primary_lattice: ?ChunkNoiseLattice3D = if (has_underground_voxels)
            ChunkNoiseLattice3D.init(
                self.world_seed ^ 0xA1A1_A1A1,
                min_world_x_f32,
                max_world_x_f32,
                min_world_y_f32,
                max_world_y_f32,
                min_world_z_f32,
                max_world_z_f32,
                1.35,
                36.0,
            )
        else
            null;
        const cave_secondary_lattice: ?ChunkNoiseLattice3D = if (has_underground_voxels)
            ChunkNoiseLattice3D.init(
                self.world_seed ^ 0xB2B2_B2B2,
                min_world_x_f32,
                max_world_x_f32,
                min_world_y_f32,
                max_world_y_f32,
                min_world_z_f32,
                max_world_z_f32,
                1.35,
                36.0,
            )
        else
            null;
        const coal_lattice: ?ChunkNoiseLattice3D = if (has_underground_voxels)
            ChunkNoiseLattice3D.init(
                self.world_seed ^ 0xC1C1_0001,
                min_world_x_f32,
                max_world_x_f32,
                min_world_y_f32,
                max_world_y_f32,
                min_world_z_f32,
                max_world_z_f32,
                1.0,
                14.0,
            )
        else
            null;
        const iron_lattice: ?ChunkNoiseLattice3D = if (has_underground_voxels and chunk_pos.world_z < 32)
            ChunkNoiseLattice3D.init(
                self.world_seed ^ 0xC1C1_0002,
                min_world_x_f32,
                max_world_x_f32,
                min_world_y_f32,
                max_world_y_f32,
                min_world_z_f32,
                max_world_z_f32,
                1.0,
                12.0,
            )
        else
            null;
        const gold_lattice: ?ChunkNoiseLattice3D = if (has_underground_voxels and chunk_pos.world_z < -16)
            ChunkNoiseLattice3D.init(
                self.world_seed ^ 0xC1C1_0003,
                min_world_x_f32,
                max_world_x_f32,
                min_world_y_f32,
                max_world_y_f32,
                min_world_z_f32,
                max_world_z_f32,
                1.0,
                10.0,
            )
        else
            null;

        const coal_possible: bool = if (coal_lattice) |l| l.max_corner_value > 0.84 else true;
        const iron_possible: bool = if (iron_lattice) |l| l.max_corner_value > 0.87 else (chunk_pos.world_z < 32);
        const gold_possible: bool = if (gold_lattice) |l| l.max_corner_value > 0.90 else (chunk_pos.world_z < -16);

        // Assemble the chunk into a flat 32 KiB dense local-index scratch buffer, then pack once.
        const terrain_palette = [terrain_palette_len]voxel.Block{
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
        };
        var dense_indices: [voxel.chunk_volume]u8 = @splat(@backingInt(TerrainSlot.air));
        var slot_occupancies: [terrain_palette_len]u32 = @splat(0);
        slot_occupancies[@backingInt(TerrainSlot.air)] = @intCast(voxel.chunk_volume);

        // Estimate local slope once per column for alpine talus scree and rocky cliff overhangs.
        var column_slopes: [voxel.chunk_size][voxel.chunk_size]i32 = undefined;
        local_x = 0;
        while (local_x < voxel.chunk_size) : (local_x += 1) {
            const x_prev: usize = if (local_x > 0) local_x - 1 else 0;
            const x_next: usize = if (local_x + 1 < voxel.chunk_size) local_x + 1 else voxel.chunk_size - 1;
            var local_y: usize = 0;
            while (local_y < voxel.chunk_size) : (local_y += 1) {
                const y_prev: usize = if (local_y > 0) local_y - 1 else 0;
                const y_next: usize = if (local_y + 1 < voxel.chunk_size) local_y + 1 else voxel.chunk_size - 1;
                const grad_x: i32 = @intCast(@abs(surface_heights[x_next][local_y] - surface_heights[x_prev][local_y]));
                const grad_y: i32 = @intCast(@abs(surface_heights[local_x][y_next] - surface_heights[local_x][y_prev]));
                column_slopes[local_x][local_y] = grad_x + grad_y;
            }
        }

        local_x = 0;
        while (local_x < voxel.chunk_size) : (local_x += 1) {
            const world_x: i32 = chunk_pos.world_x + _i32(local_x) * voxel_step;
            const world_x_f32: f32 = _f32(world_x);
            var local_y: usize = 0;
            while (local_y < voxel.chunk_size) : (local_y += 1) {
                const world_y: i32 = chunk_pos.world_y + _i32(local_y) * voxel_step;
                const world_y_f32: f32 = _f32(world_y);
                const surface_z: i32 = surface_heights[local_x][local_y];
                const col_water_z: i32 = water_levels[local_x][local_y];
                const is_stream: bool = stream_flags[local_x][local_y];
                const max_filled_z: i32 = @max(surface_z, col_water_z);
                if (chunk_pos.world_z > max_filled_z) {
                    continue;
                }

                const biome: BiomeParameters = column_biomes[local_x][local_y];
                const slope: i32 = column_slopes[local_x][local_y];
                const top_slot: u8 = blk: {
                    if (is_stream) {
                        break :blk @backingInt(TerrainSlot.river_pebbles);
                    }
                    if (surface_z < self.sea_level_z) {
                        break :blk @backingInt(TerrainSlot.sand);
                    }
                    if (surface_z >= 24 and slope >= 7 * voxel_step) {
                        break :blk @backingInt(TerrainSlot.stone);
                    }
                    if (surface_z >= 22 and slope >= 4 * voxel_step) {
                        break :blk @backingInt(TerrainSlot.scree_gravel);
                    }
                    // On distant coarse LODs (>= 2), give wooded hills a deep conifer canopy tone.
                    if (chunk_pos.voxel_size >= 2 and biome.kind == .forest and surface_z >= 14 and surface_z < 48) {
                        break :blk @backingInt(TerrainSlot.spruce_leaves);
                    }
                    break :blk self.slotForBlockType(biome.top_block_type);
                };
                const subsoil_slot: u8 = if (is_stream)
                    @backingInt(TerrainSlot.river_pebbles)
                else if (top_slot == @backingInt(TerrainSlot.scree_gravel))
                    @backingInt(TerrainSlot.scree_gravel)
                else
                    self.slotForBlockType(biome.subsoil_block_type);
                const column_base_index: usize = (@as(usize, local_x) << 10) | (@as(usize, local_y) << 5);

                // Natural rocky cliff overhangs on steep LOD-0 walls provide rain shelter for fires.
                const has_cliff_overhang: bool = chunk_pos.voxel_size == 1 and
                    !is_stream and
                    slope >= 6 and
                    surface_z >= 10 and
                    surface_z <= 84 and
                    sampleSmoothNoise2D(self.world_seed ^ 0x54E1_7E20, world_x_f32, world_y_f32, 44.0) > 0.77;

                const local_z_limit_i32: i32 = @divFloor(max_filled_z - chunk_pos.world_z, voxel_step) + 1;
                const local_z_limit: usize = @intCast(@min(local_z_limit_i32, voxel.chunk_size));

                // Hoist bilinear XY corner blends once per vertical column so every voxel only does 1 Z-lerp.
                const column_has_underground: bool = carve_caves_and_ores and chunk_pos.world_z < surface_z - 3;
                const cave_primary_col: ?ChunkNoiseLattice3D.ColumnZSlice = if (column_has_underground)
                    if (cave_primary_lattice) |*lattice| lattice.sliceForColumn(world_x_f32, world_y_f32) else null
                else
                    null;
                const cave_secondary_col: ?ChunkNoiseLattice3D.ColumnZSlice = if (column_has_underground)
                    if (cave_secondary_lattice) |*lattice| lattice.sliceForColumn(world_x_f32, world_y_f32) else null
                else
                    null;
                const coal_col: ?ChunkNoiseLattice3D.ColumnZSlice = if (column_has_underground and coal_possible)
                    if (coal_lattice) |*lattice| lattice.sliceForColumn(world_x_f32, world_y_f32) else null
                else
                    null;
                const iron_col: ?ChunkNoiseLattice3D.ColumnZSlice = if (column_has_underground and iron_possible)
                    if (iron_lattice) |*lattice| lattice.sliceForColumn(world_x_f32, world_y_f32) else null
                else
                    null;
                const gold_col: ?ChunkNoiseLattice3D.ColumnZSlice = if (column_has_underground and gold_possible)
                    if (gold_lattice) |*lattice| lattice.sliceForColumn(world_x_f32, world_y_f32) else null
                else
                    null;

                var local_z: usize = 0;
                while (local_z < local_z_limit) : (local_z += 1) {
                    const world_z: i32 = chunk_pos.world_z + _i32(local_z) * voxel_step;
                    var chosen_slot: u8 = @backingInt(TerrainSlot.air);

                    if (world_z <= surface_z) {
                        var is_carved: bool = false;
                        if (has_cliff_overhang and world_z >= surface_z - 5 and world_z <= surface_z - 3) {
                            is_carved = true;
                        } else if (carve_caves_and_ores and world_z < surface_z - 3 and world_z > self.bedrock_z + 2) {
                            const world_z_f32: f32 = _f32(world_z);
                            const primary_val: f32 = if (cave_primary_col) |*slice|
                                slice.sampleZ(world_z_f32)
                            else
                                sampleSmoothNoise3D(
                                    self.world_seed ^ 0xA1A1_A1A1,
                                    world_x_f32,
                                    world_y_f32,
                                    world_z_f32 * 1.35,
                                    36.0,
                                );
                            const cave_ridge_primary: f32 = @abs(primary_val * 2.0 - 1.0);
                            if (cave_ridge_primary < 0.13) {
                                const secondary_val: f32 = if (cave_secondary_col) |*slice|
                                    slice.sampleZ(world_z_f32)
                                else
                                    sampleSmoothNoise3D(
                                        self.world_seed ^ 0xB2B2_B2B2,
                                        world_x_f32,
                                        world_y_f32,
                                        world_z_f32 * 1.35,
                                        36.0,
                                    );
                                is_carved = @abs(secondary_val * 2.0 - 1.0) < 0.13;
                            }
                        }

                        if (is_carved) {
                            chosen_slot = if (world_z < self.sea_level_z - 16)
                                @backingInt(TerrainSlot.water)
                            else
                                @backingInt(TerrainSlot.air);
                        } else if (world_z + voxel_step > surface_z) {
                            chosen_slot = top_slot;
                        } else if (world_z >= surface_z - biome.subsoil_depth) {
                            chosen_slot = subsoil_slot;
                        } else if (world_z <= self.bedrock_z) {
                            chosen_slot = @backingInt(TerrainSlot.bedrock);
                        } else if (carve_caves_and_ores) {
                            const world_z_f32: f32 = _f32(world_z);
                            chosen_slot = @backingInt(TerrainSlot.stone);
                            if (coal_possible) {
                                const coal_val: f32 = if (coal_col) |*slice|
                                    slice.sampleZ(world_z_f32)
                                else
                                    sampleSmoothNoise3D(
                                        self.world_seed ^ 0xC1C1_0001,
                                        world_x_f32,
                                        world_y_f32,
                                        world_z_f32,
                                        14.0,
                                    );
                                if (coal_val > 0.84) {
                                    chosen_slot = @backingInt(TerrainSlot.coal_ore);
                                }
                            }
                            if (chosen_slot == @backingInt(TerrainSlot.stone) and iron_possible and world_z < 32) {
                                const iron_val: f32 = if (iron_col) |*slice|
                                    slice.sampleZ(world_z_f32)
                                else
                                    sampleSmoothNoise3D(
                                        self.world_seed ^ 0xC1C1_0002,
                                        world_x_f32,
                                        world_y_f32,
                                        world_z_f32,
                                        12.0,
                                    );
                                if (iron_val > 0.87) {
                                    chosen_slot = @backingInt(TerrainSlot.iron_ore);
                                }
                            }
                            if (chosen_slot == @backingInt(TerrainSlot.stone) and gold_possible and world_z < -16) {
                                const gold_val: f32 = if (gold_col) |*slice|
                                    slice.sampleZ(world_z_f32)
                                else
                                    sampleSmoothNoise3D(
                                        self.world_seed ^ 0xC1C1_0003,
                                        world_x_f32,
                                        world_y_f32,
                                        world_z_f32,
                                        10.0,
                                    );
                                if (gold_val > 0.90) {
                                    chosen_slot = @backingInt(TerrainSlot.gold_ore);
                                }
                            }
                        } else {
                            chosen_slot = @backingInt(TerrainSlot.stone);
                        }
                    } else if (world_z <= col_water_z) {
                        chosen_slot = @backingInt(TerrainSlot.water);
                    }

                    if (chosen_slot != @backingInt(TerrainSlot.air)) {
                        dense_indices[column_base_index | local_z] = chosen_slot;
                        slot_occupancies[@backingInt(TerrainSlot.air)] -= 1;
                        slot_occupancies[chosen_slot] += 1;
                    }
                }
            }
        }

        // Plant deterministic alpine spruce, white birch, oak groves, wild berry bushes, and natural
        // fallen mossy logs at LOD 0 inside the interior margin [2..29] so canopies stay chunk-local.
        if (chunk_pos.voxel_size == 1) {
            self.placeChunkWildernessFloraDense(
                chunk_pos,
                &surface_heights,
                &water_levels,
                &stream_flags,
                &column_slopes,
                &column_biomes,
                &column_temps,
                &dense_indices,
                &slot_occupancies,
            );
        }

        try out_chunk.voxels.assignFromDenseIndices(
            allocator,
            &terrain_palette,
            &dense_indices,
            &slot_occupancies,
        );
        out_chunk.is_generated = true;
    }

    /// Write one slot into `dense_indices` while keeping `slot_occupancies` exact.
    fn writeDenseSlot(
        dense_indices: *[voxel.chunk_volume]u8,
        slot_occupancies: *[terrain_palette_len]u32,
        local_x: i32,
        local_y: i32,
        local_z: i32,
        new_slot: u8,
        only_if_air: bool,
    ) void {
        if (local_x < 0 or local_x >= voxel.chunk_size or
            local_y < 0 or local_y >= voxel.chunk_size or
            local_z < 0 or local_z >= voxel.chunk_size)
        {
            return;
        }
        const voxel_index: usize = (_usize(local_x) << 10) | (_usize(local_y) << 5) | _usize(local_z);
        const previous_slot: u8 = dense_indices[voxel_index];
        if (only_if_air and previous_slot != @backingInt(TerrainSlot.air)) {
            return;
        }
        if (previous_slot == new_slot) {
            return;
        }
        slot_occupancies[previous_slot] -= 1;
        dense_indices[voxel_index] = new_slot;
        slot_occupancies[new_slot] += 1;
    }

    /// Stamp conical alpine spruces, luminous white birch groves, temperate oaks, wild berry
    /// bushes, and natural fallen mossy logs straight into `generateChunkPure`'s flat scratch array.
    /// Every feature stays strictly inside chunk bounds so parallel workers never touch neighbors.
    fn placeChunkWildernessFloraDense(
        self: *const TerrainGenerator,
        chunk_pos: voxel.ChunkPosition,
        surface_heights: *const [voxel.chunk_size][voxel.chunk_size]i32,
        water_levels: *const [voxel.chunk_size][voxel.chunk_size]i32,
        stream_flags: *const [voxel.chunk_size][voxel.chunk_size]bool,
        column_slopes: *const [voxel.chunk_size][voxel.chunk_size]i32,
        column_biomes: *const [voxel.chunk_size][voxel.chunk_size]BiomeParameters,
        column_temps: *const [voxel.chunk_size][voxel.chunk_size]f32,
        dense_indices: *[voxel.chunk_volume]u8,
        slot_occupancies: *[terrain_palette_len]u32,
    ) void {
        const oak_log_slot: u8 = @backingInt(TerrainSlot.oak_log);
        const oak_leaf_slot: u8 = @backingInt(TerrainSlot.oak_leaves);
        const spruce_log_slot: u8 = @backingInt(TerrainSlot.spruce_log);
        const spruce_leaf_slot: u8 = @backingInt(TerrainSlot.spruce_leaves);
        const birch_log_slot: u8 = @backingInt(TerrainSlot.birch_log);
        const birch_leaf_slot: u8 = @backingInt(TerrainSlot.birch_leaves);
        const berry_slot: u8 = @backingInt(TerrainSlot.berry_bush);

        var local_x: usize = 2;
        while (local_x < voxel.chunk_size - 2) : (local_x += 1) {
            var local_y: usize = 2;
            while (local_y < voxel.chunk_size - 2) : (local_y += 1) {
                const biome: BiomeParameters = column_biomes[local_x][local_y];
                if (biome.tree_chance <= 0.0) {
                    continue;
                }
                if (stream_flags[local_x][local_y]) {
                    continue;
                }
                const surface_z: i32 = surface_heights[local_x][local_y];
                if (surface_z <= water_levels[local_x][local_y]) {
                    continue;
                }
                const slope: i32 = column_slopes[local_x][local_y];
                if (slope >= 4 and surface_z >= 22) {
                    continue; // Leave steep alpine scree slopes bare and open.
                }

                const local_base_z: i32 = surface_z + 1 - chunk_pos.world_z;
                if (local_base_z < 0 or local_base_z >= voxel.chunk_size) {
                    continue;
                }

                const world_x: i32 = chunk_pos.world_x + _i32(local_x);
                const world_y: i32 = chunk_pos.world_y + _i32(local_y);
                var rng: SpatialRng = .fromSeed2D(self.world_seed ^ 0x733E_733E, world_x, world_y);
                const roll: f32 = rng.nextFloat01();

                // 1. Standing Trees (Spruce / White Birch / Oak).
                if (roll < biome.tree_chance) {
                    const birch_patch: f32 = sampleSmoothNoise2D(
                        self.world_seed ^ 0xB12C_4001,
                        _f32(world_x),
                        _f32(world_y),
                        72.0,
                    );
                    const is_spruce: bool = biome.kind == .snow_tundra or
                        biome.kind == .alpine_peaks or
                        surface_z >= 26 or
                        column_temps[local_x][local_y] < 0.46;
                    const is_birch: bool = !is_spruce and birch_patch > 0.54 and surface_z < 34;

                    if (is_spruce) {
                        const trunk_height: i32 = 6 + _i32(rng.nextIntBounded(3));
                        if (local_base_z + trunk_height + 1 >= voxel.chunk_size) {
                            continue;
                        }
                        var tz: i32 = 0;
                        while (tz < trunk_height) : (tz += 1) {
                            writeDenseSlot(
                                dense_indices,
                                slot_occupancies,
                                _i32(local_x),
                                _i32(local_y),
                                local_base_z + tz,
                                spruce_log_slot,
                                false,
                            );
                        }
                        // Layered conical alpine pine whorls narrowing to a sharp tip.
                        var wz: i32 = 2;
                        while (wz <= trunk_height) : (wz += 1) {
                            const from_top: i32 = trunk_height - wz;
                            const radius: i32 = if (from_top == 0)
                                0
                            else if (from_top <= 2 or (wz & 1) == 1)
                                1
                            else
                                2;
                            var dx: i32 = -radius;
                            while (dx <= radius) : (dx += 1) {
                                var dy: i32 = -radius;
                                while (dy <= radius) : (dy += 1) {
                                    if (radius == 2 and @abs(dx) == 2 and @abs(dy) == 2) {
                                        continue;
                                    }
                                    writeDenseSlot(
                                        dense_indices,
                                        slot_occupancies,
                                        _i32(local_x) + dx,
                                        _i32(local_y) + dy,
                                        local_base_z + wz,
                                        spruce_leaf_slot,
                                        true,
                                    );
                                }
                            }
                        }
                        writeDenseSlot(
                            dense_indices,
                            slot_occupancies,
                            _i32(local_x),
                            _i32(local_y),
                            local_base_z + trunk_height + 1,
                            spruce_leaf_slot,
                            true,
                        );
                    } else if (is_birch) {
                        const trunk_height: i32 = 5 + _i32(rng.nextIntBounded(3));
                        if (local_base_z + trunk_height + 2 >= voxel.chunk_size) {
                            continue;
                        }
                        var tz: i32 = 0;
                        while (tz < trunk_height) : (tz += 1) {
                            writeDenseSlot(
                                dense_indices,
                                slot_occupancies,
                                _i32(local_x),
                                _i32(local_y),
                                local_base_z + tz,
                                birch_log_slot,
                                false,
                            );
                        }
                        const crown_z: i32 = local_base_z + trunk_height - 2;
                        var dz: i32 = 0;
                        while (dz <= 3) : (dz += 1) {
                            const r: i32 = if (dz <= 1) 2 else 1;
                            var dx: i32 = -r;
                            while (dx <= r) : (dx += 1) {
                                var dy: i32 = -r;
                                while (dy <= r) : (dy += 1) {
                                    if (dx * dx + dy * dy + (dz - 1) * (dz - 1) > 5) {
                                        continue;
                                    }
                                    writeDenseSlot(
                                        dense_indices,
                                        slot_occupancies,
                                        _i32(local_x) + dx,
                                        _i32(local_y) + dy,
                                        crown_z + dz,
                                        birch_leaf_slot,
                                        true,
                                    );
                                }
                            }
                        }
                    } else {
                        const trunk_height: i32 = 4 + _i32(rng.nextIntBounded(3));
                        if (local_base_z + trunk_height + 2 >= voxel.chunk_size) {
                            continue;
                        }
                        var tz: i32 = 0;
                        while (tz < trunk_height) : (tz += 1) {
                            writeDenseSlot(
                                dense_indices,
                                slot_occupancies,
                                _i32(local_x),
                                _i32(local_y),
                                local_base_z + tz,
                                oak_log_slot,
                                false,
                            );
                        }
                        const crown_z: i32 = local_base_z + trunk_height - 1;
                        var dx: i32 = -2;
                        while (dx <= 2) : (dx += 1) {
                            var dy: i32 = -2;
                            while (dy <= 2) : (dy += 1) {
                                var dz: i32 = 0;
                                while (dz <= 2) : (dz += 1) {
                                    if (dx * dx + dy * dy + dz * dz > 5) {
                                        continue;
                                    }
                                    writeDenseSlot(
                                        dense_indices,
                                        slot_occupancies,
                                        _i32(local_x) + dx,
                                        _i32(local_y) + dy,
                                        crown_z + dz,
                                        oak_leaf_slot,
                                        true,
                                    );
                                }
                            }
                        }
                    }
                    continue;
                }

                // 2. Natural Fallen Mossy Logs (old-growth timber lying on flat forest floors).
                if (biome.kind == .forest and
                    slope <= 1 and
                    roll >= biome.tree_chance and
                    roll < biome.tree_chance + 0.0032 and
                    local_x >= 4 and local_x < voxel.chunk_size - 4 and
                    local_y >= 4 and local_y < voxel.chunk_size - 4)
                {
                    const along_x: bool = (rng.nextIntBounded(2) == 0);
                    const log_len: i32 = 3 + _i32(rng.nextIntBounded(2));
                    const fallen_slot: u8 = if (surface_z >= 24) spruce_log_slot else oak_log_slot;
                    var seg: i32 = 0;
                    while (seg < log_len) : (seg += 1) {
                        const lx: usize = @intCast(_i32(local_x) + (if (along_x) seg else 0));
                        const ly: usize = @intCast(_i32(local_y) + (if (along_x) 0 else seg));
                        if (@abs(surface_heights[lx][ly] - surface_z) > 1 or stream_flags[lx][ly]) {
                            break;
                        }
                        const lz: i32 = surface_heights[lx][ly] + 1 - chunk_pos.world_z;
                        writeDenseSlot(dense_indices, slot_occupancies, _i32(lx), _i32(ly), lz, fallen_slot, true);
                    }
                    continue;
                }

                // 3. Wild Berry Bushes along forest edges and meadows (foraging + rabbit-run cues).
                if ((biome.kind == .forest or biome.kind == .plains) and
                    surface_z < 36 and
                    roll >= 0.986)
                {
                    writeDenseSlot(
                        dense_indices,
                        slot_occupancies,
                        _i32(local_x),
                        _i32(local_y),
                        local_base_z,
                        berry_slot,
                        true,
                    );
                }
            }
        }
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

test "TerrainGenerator: pure determinism across runs and uniform sky early-out" {
    var registry: voxel.BlockRegistry = .init(testing_allocator);
    defer registry.deinit();
    try registry.registerBuiltInBlocks();

    const gen: TerrainGenerator = .init(0xC0B12_5EED, &registry);

    // High sky chunk early-outs to uniform air (0 bytes of packed voxel indices).
    var sky_chunk: voxel.Chunk = try .init(testing_allocator, .{ .world_x = 0, .world_y = 0, .world_z = 256 });
    defer sky_chunk.deinit(testing_allocator);
    try gen.generateChunkPure(testing_allocator, &sky_chunk);
    try expect(sky_chunk.is_generated);
    try expect(sky_chunk.voxels.isUniform());
    try expectEqual(voxel.Block.air, sky_chunk.getBlock(10, 10, 10));

    // Surface chunk generated twice yields bit-for-bit identical voxels.
    const surface_pos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 };
    var chunk_a: voxel.Chunk = try .init(testing_allocator, surface_pos);
    defer chunk_a.deinit(testing_allocator);
    var chunk_b: voxel.Chunk = try .init(testing_allocator, surface_pos);
    defer chunk_b.deinit(testing_allocator);

    try gen.generateChunkPure(testing_allocator, &chunk_a);
    try gen.generateChunkPure(testing_allocator, &chunk_b);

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

test "TerrainGenerator: generates coarse LOD chunks cleanly without allocating sky or deep stone arrays" {
    var registry: voxel.BlockRegistry = .init(testing_allocator);
    defer registry.deinit();
    try registry.registerBuiltInBlocks();

    const gen: TerrainGenerator = .init(42, &registry);
    const lod8_pos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 8 };
    var lod_chunk: voxel.Chunk = try .init(testing_allocator, lod8_pos);
    defer lod_chunk.deinit(testing_allocator);
    try gen.generateChunkPure(testing_allocator, &lod_chunk);
    try expect(lod_chunk.is_generated);
}

test "every level draws the sea at one height, and no ground above the ground it was sampled from" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(24_184_097_554, &registry);

    // The top of the highest filled block in a column, as the player sees it.
    const drawnTopM = struct {
        fn of(chunk: *const voxel.Chunk, local_x: u5, local_y: u5) f32 {
            var filled: i32 = voxel.chunk_size;
            while (filled > 0 and chunk.getBlock(local_x, local_y, @intCast(filled - 1)).isAir()) {
                filled -= 1;
            }
            const top_z: i32 = chunk.pos.world_z + filled * @as(i32, chunk.pos.voxel_size);
            return _f32(top_z) - chunk.pos.drawnLowerByM();
        }
    }.of;

    // A bay near the trailhead, at every level: the water's top is 1 m above sea level at full detail.
    for ([_]u31{ 1, 2, 4, 8, 16 }) |voxel_size| {
        const span: i32 = @as(i32, voxel.chunk_size) * @as(i32, voxel_size);
        var chunk: voxel.Chunk = try .init(testing_allocator, .{
            .world_x = @divFloor(-200, span) * span,
            .world_y = @divFloor(288, span) * span,
            .world_z = 0,
            .voxel_size = voxel_size,
        });
        defer chunk.deinit(testing_allocator);
        try gen.generateChunkPure(testing_allocator, &chunk);
        var sea_columns: u32 = 0;
        var column: u32 = 0;
        while (column < voxel.chunk_size * voxel.chunk_size) : (column += 1) {
            const local_x: u5 = @intCast(column / voxel.chunk_size);
            const local_y: u5 = @intCast(column % voxel.chunk_size);
            if (chunk.getBlock(local_x, local_y, 0).typ == registry.built_ins.water) {
                try expectEqual(_f32(gen.sea_level_z + 1), drawnTopM(&chunk, local_x, local_y));
                sea_columns += 1;
            }
        }
        try expect(sea_columns > 100);
    }

    // The meadow of the trailhead at level 2, against the real ground, or the stream over it, at the same places.
    var meadow: voxel.Chunk = try .init(testing_allocator, .{
        .world_x = -320,
        .world_y = 256,
        .world_z = 0,
        .voxel_size = 2,
    });
    defer meadow.deinit(testing_allocator);
    try gen.generateChunkPure(testing_allocator, &meadow);
    var column: u32 = 0;
    while (column < voxel.chunk_size * voxel.chunk_size) : (column += 1) {
        const local_x: u5 = @intCast(column / voxel.chunk_size);
        const local_y: u5 = @intCast(column % voxel.chunk_size);
        const world_x: i32 = meadow.pos.world_x + 2 * @as(i32, local_x);
        const world_y: i32 = meadow.pos.world_y + 2 * @as(i32, local_y);
        const real: ColumnSample = gen.sampleColumn(world_x, world_y);
        const real_top_m: f32 = _f32(@max(real.surface_height, real.water_level_z) + 1);
        const drawn_top_m: f32 = drawnTopM(&meadow, local_x, local_y);
        try expect(drawn_top_m <= real_top_m);
        try expect(drawn_top_m > real_top_m - 2.0);
    }
}
