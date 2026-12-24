//! The noises that the land is made of (`examples/cubyz/noise.zig`): smooth random fields over the plane and in space.
//!
//! Adapted from PixelGuys/Cubyz (`src/random.zig` and `src/server/terrain/**`), licensed under
//! GNU GPLv3 (see `examples/cubyz/LICENSE`).
//!
//! A field has one random number at each corner of a lattice and is blended smoothly between them. All of it follows
//! from the seed and the place, in meters: the server, the main thread and every worker come to the same number.

const zm = @import("zm");
const _f32 = zm._f32;
const _i32 = zm._i32;
const voxel = @import("voxel.zig");

/// Where the least corner of a block lies along one axis, in meters. All noise is measured in meters.
pub fn metersAt(block: i32) f32 {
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
pub fn lerpF32(start_value: f32, end_value: f32, weight: f32) f32 {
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
pub const ChunkNoiseLattice3D = struct {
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
    pub const ColumnZSlice = struct {
        origin_z: i32,
        z_scale_over_wavelength: f32,
        z_plane_values: [max_dim]f32,

        /// Final 1D quintic Z blend for one voxel inside the column. Called in the innermost Z loop.
        pub fn sampleZ(self: *const ColumnZSlice, world_z_f32: f32) f32 {
            const scaled_z: f32 = world_z_f32 * self.z_scale_over_wavelength;
            const cell_z: i32 = @floor(scaled_z);
            const fade_z: f32 = fadeQuintic(scaled_z - _f32(cell_z));
            const local_z: usize = @intCast(cell_z - self.origin_z);
            return lerpF32(self.z_plane_values[local_z], self.z_plane_values[local_z + 1], fade_z);
        }
    };

    /// Pre-hash the lattice corners around a box in meters, which has to fit into `max_dim` of them along each axis.
    pub fn init(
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
    pub fn sliceForColumn(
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
pub const map_side: usize = voxel.chunk_size + 4;
/// One value for each of these columns: the chunk's own column (x, y) at [x + 2][y + 2].
pub const ColumnMap = [map_side][map_side]f32;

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
pub fn fillColumnMap(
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
