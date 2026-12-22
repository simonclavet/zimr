//! Cubyz Pure Explicit-State Terrain Generator (examples/cubyz/terrain.zig)
//!
//! Adapted from PixelGuys/Cubyz (`src/random.zig` and `src/server/terrain/**`), licensed under
//! GNU GPLv3 (see `examples/cubyz/LICENSE`).
//!
//! Architecture:
//!   - Collapses upstream's 60 scattered terrain files and 46 module globals into ONE flat,
//!     pure explicit-state file.
//!   - Every generation function accepts `*const TerrainGenerator` + explicit scratch/allocator
//!     and touches ZERO global caches or thread-local state.
//!   - Because `generateChunkPure` is pure and deterministic in `(world_seed, chunk_pos)`, the
//!     exact same code runs on native CPU threads, the headless server, and Stage C5's `zimr.jobs`
//!     Web Workers (zero SharedArrayBuffer / COOP-COEP needed!).

const std = @import("std");
const zm = @import("zm");
const _f32 = zm._f32;
const _i32 = zm._i32;
const floor = zm.floor;
const trunci = zm.trunci;
const voxel = @import("voxel.zig");

const Allocator = std.mem.Allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

/// Deterministic 48-bit LCG PRNG matching Cubyz's spatial hashing approach (zero globals).
pub const SpatialRng = struct {
    state: u64,

    const multiplier: u64 = 0x5DEECE66D;
    const addend: u64 = 0xB;
    const state_mask: u64 = (@as(u64, 1) << 48) - 1;

    pub fn fromSeed2D(world_seed: u64, world_x: i32, world_y: i32) SpatialRng {
        const ux: u64 = @as(u32, @bitCast(world_x));
        const uy: u64 = @as(u32, @bitCast(world_y));
        var h: u64 = world_seed ^ (ux *% 0x9E3779B97F4A7C15) ^ (uy *% 0xBF58476D1CE4E5B9);
        h = (h ^ (h >> 30)) *% 0xBF58476D1CE4E5B9;
        h = (h ^ (h >> 27)) *% 0x94D049BB133111EB;
        h = h ^ (h >> 31);
        return .{ .state = (h ^ multiplier) & state_mask };
    }

    pub fn fromSeed3D(
        world_seed: u64,
        world_x: i32,
        world_y: i32,
        world_z: i32,
    ) SpatialRng {
        const ux: u64 = @as(u32, @bitCast(world_x));
        const uy: u64 = @as(u32, @bitCast(world_y));
        const uz: u64 = @as(u32, @bitCast(world_z));
        var h: u64 = world_seed ^
            (ux *% 0x9E3779B97F4A7C15) ^
            (uy *% 0xBF58476D1CE4E5B9) ^
            (uz *% 0x94D049BB133111EB);
        h = (h ^ (h >> 30)) *% 0xBF58476D1CE4E5B9;
        h = (h ^ (h >> 27)) *% 0x94D049BB133111EB;
        h = h ^ (h >> 31);
        return .{ .state = (h ^ multiplier) & state_mask };
    }

    pub fn nextBits(self: *SpatialRng, bit_count: u6) u32 {
        self.state = (self.state *% multiplier +% addend) & state_mask;
        const shift: u6 = 48 - bit_count;
        return @intCast(self.state >> shift);
    }

    /// Uniform float in [0.0, 1.0).
    pub fn nextFloat01(self: *SpatialRng) f32 {
        const raw24: u32 = self.nextBits(24);
        return _f32(raw24) * (1.0 / 16777216.0);
    }

    /// Uniform float in [-1.0, 1.0).
    pub fn nextFloatSigned(self: *SpatialRng) f32 {
        return self.nextFloat01() * 2.0 - 1.0;
    }

    /// Uniform integer in [0, upper_bound).
    pub fn nextIntBounded(self: *SpatialRng, upper_bound: u32) u32 {
        if (upper_bound <= 1) {
            return 0;
        }
        return self.nextBits(31) % upper_bound;
    }
};

fn fadeQuintic(t: f32) f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn lerpF32(a: f32, b: f32, t: f32) f32 {
    return a + (b - a) * t;
}

fn hashGrid2D(seed: u64, gx: i32, gy: i32) f32 {
    var rng: SpatialRng = .fromSeed2D(seed, gx, gy);
    return rng.nextFloat01();
}

fn hashGrid3D(seed: u64, gx: i32, gy: i32, gz: i32) f32 {
    var rng: SpatialRng = .fromSeed3D(seed, gx, gy, gz);
    return rng.nextFloat01();
}

/// Smooth 2D value noise in [0.0, 1.0] with quintic interpolation.
pub fn sampleSmoothNoise2D(seed: u64, world_x: f32, world_y: f32, wavelength: f32) f32 {
    const sx: f32 = world_x / wavelength;
    const sy: f32 = world_y / wavelength;
    const ix: i32 = @floor(sx);
    const iy: i32 = @floor(sy);
    const fx: f32 = fadeQuintic(sx - _f32(ix));
    const fy: f32 = fadeQuintic(sy - _f32(iy));

    const v00: f32 = hashGrid2D(seed, ix, iy);
    const v10: f32 = hashGrid2D(seed, ix + 1, iy);
    const v01: f32 = hashGrid2D(seed, ix, iy + 1);
    const v11: f32 = hashGrid2D(seed, ix + 1, iy + 1);

    const low: f32 = lerpF32(v00, v10, fx);
    const high: f32 = lerpF32(v01, v11, fx);
    return lerpF32(low, high, fy);
}

/// Smooth 3D value noise in [0.0, 1.0] used for 3D cave carving and ore veins.
pub fn sampleSmoothNoise3D(
    seed: u64,
    world_x: f32,
    world_y: f32,
    world_z: f32,
    wavelength: f32,
) f32 {
    const sx: f32 = world_x / wavelength;
    const sy: f32 = world_y / wavelength;
    const sz: f32 = world_z / wavelength;
    const ix: i32 = @floor(sx);
    const iy: i32 = @floor(sy);
    const iz: i32 = @floor(sz);
    const fx: f32 = fadeQuintic(sx - _f32(ix));
    const fy: f32 = fadeQuintic(sy - _f32(iy));
    const fz: f32 = fadeQuintic(sz - _f32(iz));

    const c000: f32 = hashGrid3D(seed, ix, iy, iz);
    const c100: f32 = hashGrid3D(seed, ix + 1, iy, iz);
    const c010: f32 = hashGrid3D(seed, ix, iy + 1, iz);
    const c110: f32 = hashGrid3D(seed, ix + 1, iy + 1, iz);
    const c001: f32 = hashGrid3D(seed, ix, iy, iz + 1);
    const c101: f32 = hashGrid3D(seed, ix + 1, iy, iz + 1);
    const c011: f32 = hashGrid3D(seed, ix, iy + 1, iz + 1);
    const c111: f32 = hashGrid3D(seed, ix + 1, iy + 1, iz + 1);

    const x00: f32 = lerpF32(c000, c100, fx);
    const x10: f32 = lerpF32(c010, c110, fx);
    const x01: f32 = lerpF32(c001, c101, fx);
    const x11: f32 = lerpF32(c011, c111, fx);

    const y0: f32 = lerpF32(x00, x10, fy);
    const y1: f32 = lerpF32(x01, x11, fy);
    return lerpF32(y0, y1, fz);
}

/// Multi-octave fractal Brownian motion in [0.0, 1.0].
pub fn sampleFbm2D(
    seed: u64,
    world_x: f32,
    world_y: f32,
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
        total += sampleSmoothNoise2D(octave_seed, world_x, world_y, wavelength) * amplitude;
        weight_sum += amplitude;
        amplitude *= 0.5;
        wavelength *= 0.5;
    }
    if (weight_sum <= 0.0) {
        return 0.5;
    }
    return total / weight_sum;
}

/// Ridged multifractal noise in [0.0, 1.0] for sharp mountain ranges (mirrors Cubyz's `mountainMap`).
pub fn sampleRidged2D(
    seed: u64,
    world_x: f32,
    world_y: f32,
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
        const raw: f32 = sampleSmoothNoise2D(octave_seed, world_x, world_y, wavelength);
        const ridge: f32 = 1.0 - @abs(raw * 2.0 - 1.0);
        total += (ridge * ridge) * amplitude;
        weight_sum += amplitude;
        amplitude *= 0.5;
        wavelength *= 0.5;
    }
    return if (weight_sum > 0.0) total / weight_sum else 0.0;
}

/// Five continuous climate axes matching Cubyz's `climateWavelengths` (`terrain.zig:115-120`).
pub const ClimateSample = struct {
    temperature: f32, // 0 = polar cold, 1 = desert hot
    continentality: f32, // 0 = deep ocean, 1 = high inland
    humidity: f32, // 0 = arid dry, 1 = lush wet
    vegetation: f32, // 0 = barren, 1 = dense forest
    mountainness: f32, // 0 = flat plain, 1 = alpine peak
};

pub const BiomeKind = enum(u8) {
    ocean = 0,
    beach = 1,
    plains = 2,
    forest = 3,
    desert = 4,
    snow_tundra = 5,
    alpine_peaks = 6,
};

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

/// Result of evaluating a single `(world_x, world_y)` terrain column.
pub const ColumnSample = struct {
    climate: ClimateSample,
    biome: BiomeParameters,
    surface_height: i32,
};

/// Immutable, explicit-state procedural world generator (zero globals, zero locks during generation).
pub const TerrainGenerator = struct {
    world_seed: u64,
    sea_level_z: i32 = 0,
    bedrock_z: i32 = -128,
    max_terrain_height_z: i32 = 192,
    min_terrain_height_z: i32 = -64,
    blocks: voxel.BuiltInBlocks,

    pub fn init(world_seed: u64, registry: *const voxel.BlockRegistry) TerrainGenerator {
        return .{
            .world_seed = world_seed,
            .blocks = registry.built_ins,
        };
    }

    pub fn sampleClimate(
        self: *const TerrainGenerator,
        world_x: i32,
        world_y: i32,
    ) ClimateSample {
        const fx: f32 = _f32(world_x);
        const fy: f32 = _f32(world_y);
        return .{
            .temperature = sampleFbm2D(self.world_seed ^ 0x1010_1010, fx, fy, 768.0, 3),
            .continentality = sampleFbm2D(self.world_seed ^ 0x2020_2020, fx, fy, 960.0, 4),
            .humidity = sampleFbm2D(self.world_seed ^ 0x3030_3030, fx, fy, 640.0, 3),
            .vegetation = sampleFbm2D(self.world_seed ^ 0x4040_4040, fx, fy, 512.0, 3),
            .mountainness = sampleRidged2D(self.world_seed ^ 0x5050_5050, fx, fy, 420.0, 4),
        };
    }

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

    pub fn sampleColumn(
        self: *const TerrainGenerator,
        world_x: i32,
        world_y: i32,
    ) ColumnSample {
        const climate: ClimateSample = self.sampleClimate(world_x, world_y);
        const biome: BiomeParameters = self.classifyBiome(climate);

        const fx: f32 = _f32(world_x);
        const fy: f32 = _f32(world_y);
        const hill_wave: f32 = sampleFbm2D(self.world_seed ^ 0x6060_6060, fx, fy, 128.0, 3) * 2.0 - 1.0;
        const rough_wave: f32 = sampleFbm2D(self.world_seed ^ 0x7070_7070, fx, fy, 32.0, 2) * 2.0 - 1.0;

        // Smooth continental rise so coastlines transition naturally across sea level.
        const continent_lift: f32 = (climate.continentality - 0.38) * 65.0;
        const mountain_lift: f32 = (climate.mountainness * climate.mountainness) * biome.mountain_amplitude;
        const raw_height: f32 = biome.base_height * 0.45 +
            continent_lift +
            hill_wave * biome.hill_amplitude +
            mountain_lift +
            rough_wave * biome.roughness_amplitude;

        return .{
            .climate = climate,
            .biome = biome,
            .surface_height = trunci(i32, floor(raw_height)),
        };
    }

    /// True if `(world_x, world_y, world_z)` lies inside a carved underground cave tunnel.
    pub fn isCarvedCave(
        self: *const TerrainGenerator,
        world_x: i32,
        world_y: i32,
        world_z: i32,
    ) bool {
        if (world_z <= self.bedrock_z + 2) {
            return false;
        }
        const fx: f32 = _f32(world_x);
        const fy: f32 = _f32(world_y);
        const fz: f32 = _f32(world_z);
        // Two intersecting zero-isosurfaces carve twisting 3D spaghetti caves.
        const n1: f32 = @abs(sampleSmoothNoise3D(self.world_seed ^ 0xA1A1_A1A1, fx, fy, fz * 1.35, 36.0) * 2.0 - 1.0);
        const n2: f32 = @abs(sampleSmoothNoise3D(self.world_seed ^ 0xB2B2_B2B2, fx, fy, fz * 1.35, 36.0) * 2.0 - 1.0);
        const is_tunnel: bool = n1 < 0.13 and n2 < 0.13;
        return is_tunnel;
    }

    /// Choose an underground stone or ore block deterministically at `(world_x, world_y, world_z)`.
    pub fn chooseUndergroundBlock(
        self: *const TerrainGenerator,
        world_x: i32,
        world_y: i32,
        world_z: i32,
    ) voxel.Block {
        if (world_z <= self.bedrock_z) {
            return voxel.Block.fromType(self.blocks.bedrock);
        }
        const fx: f32 = _f32(world_x);
        const fy: f32 = _f32(world_y);
        const fz: f32 = _f32(world_z);

        const coal_noise: f32 = sampleSmoothNoise3D(self.world_seed ^ 0xC1C1_0001, fx, fy, fz, 14.0);
        if (coal_noise > 0.84) {
            return voxel.Block.fromType(self.blocks.coal_ore);
        }
        if (world_z < 32) {
            const iron_noise: f32 = sampleSmoothNoise3D(self.world_seed ^ 0xC1C1_0002, fx, fy, fz, 12.0);
            if (iron_noise > 0.87) {
                return voxel.Block.fromType(self.blocks.iron_ore);
            }
        }
        if (world_z < -16) {
            const gold_noise: f32 = sampleSmoothNoise3D(self.world_seed ^ 0xC1C1_0003, fx, fy, fz, 10.0);
            if (gold_noise > 0.90) {
                return voxel.Block.fromType(self.blocks.gold_ore);
            }
        }
        return voxel.Block.fromType(self.blocks.stone);
    }

    /// Pure deterministic chunk generator: populates `out_chunk` at any LOD (`voxel_size` 1..32).
    /// Performs fast uniform-air / uniform-stone early-outs so sky and deep underground chunks
    /// stay 0 bytes of palette index memory!
    pub fn generateChunkPure(
        self: *const TerrainGenerator,
        allocator: Allocator,
        out_chunk: *voxel.Chunk,
    ) Allocator.Error!void {
        const pos: voxel.ChunkPosition = out_chunk.pos;
        const voxel_step: i32 = @intCast(pos.voxel_size);
        const chunk_width_blocks: i32 = @intCast(pos.chunkWidthBlocks());
        const chunk_top_z: i32 = pos.world_z + chunk_width_blocks;

        // Fast early-out: well above the highest mountain + tree canopy -> uniform air (0 index bytes).
        const is_high_sky: bool = pos.world_z > self.max_terrain_height_z + 16;
        if (is_high_sky) {
            try out_chunk.voxels.fillUniform(allocator, voxel.Block.air);
            out_chunk.is_generated = true;
            return;
        }

        // Sample the 32x32 column heightmap once for this chunk.
        var surface_heights: [voxel.chunk_size][voxel.chunk_size]i32 = undefined;
        var column_biomes: [voxel.chunk_size][voxel.chunk_size]BiomeParameters = undefined;
        var min_surface: i32 = 1_000_000;
        var max_surface: i32 = -1_000_000;

        var lx: usize = 0;
        while (lx < voxel.chunk_size) : (lx += 1) {
            const world_x: i32 = pos.world_x + _i32(lx) * voxel_step;
            var ly: usize = 0;
            while (ly < voxel.chunk_size) : (ly += 1) {
                const world_y: i32 = pos.world_y + _i32(ly) * voxel_step;
                const col: ColumnSample = self.sampleColumn(world_x, world_y);
                surface_heights[lx][ly] = col.surface_height;
                column_biomes[lx][ly] = col.biome;
                min_surface = @min(min_surface, col.surface_height);
                max_surface = @max(max_surface, col.surface_height);
            }
        }

        // Fast early-out for sky chunks above every sampled column + trees + sea level.
        const all_columns_below_chunk: bool = @max(max_surface + 12, self.sea_level_z) < pos.world_z;
        if (all_columns_below_chunk) {
            try out_chunk.voxels.fillUniform(allocator, voxel.Block.air);
            out_chunk.is_generated = true;
            return;
        }

        // Fast early-out for coarse LOD deep underground chunks (LOD >= 8 skips cave/ore detail).
        const is_coarse_deep_stone: bool = pos.voxel_size >= 8 and
            chunk_top_z < min_surface - 8 and
            pos.world_z > self.bedrock_z;
        if (is_coarse_deep_stone) {
            try out_chunk.voxels.fillUniform(allocator, voxel.Block.fromType(self.blocks.stone));
            out_chunk.is_generated = true;
            return;
        }

        try out_chunk.voxels.fillUniform(allocator, voxel.Block.air);
        const carve_caves_and_ores: bool = pos.voxel_size <= 2;

        lx = 0;
        while (lx < voxel.chunk_size) : (lx += 1) {
            const world_x: i32 = pos.world_x + _i32(lx) * voxel_step;
            var ly: usize = 0;
            while (ly < voxel.chunk_size) : (ly += 1) {
                const world_y: i32 = pos.world_y + _i32(ly) * voxel_step;
                const surface_z: i32 = surface_heights[lx][ly];
                const biome: BiomeParameters = column_biomes[lx][ly];

                var lz: usize = 0;
                while (lz < voxel.chunk_size) : (lz += 1) {
                    const world_z: i32 = pos.world_z + _i32(lz) * voxel_step;
                    var chosen: voxel.Block = voxel.Block.air;

                    if (world_z <= surface_z) {
                        const carved: bool = carve_caves_and_ores and
                            world_z < surface_z - 3 and
                            self.isCarvedCave(world_x, world_y, world_z);
                        if (carved) {
                            chosen = if (world_z < self.sea_level_z - 16)
                                voxel.Block.fromType(self.blocks.water)
                            else
                                voxel.Block.air;
                        } else if (world_z == surface_z) {
                            const underwater: bool = surface_z < self.sea_level_z;
                            const top_type: u16 = if (underwater) self.blocks.sand else biome.top_block_type;
                            chosen = voxel.Block.fromType(top_type);
                        } else if (world_z >= surface_z - biome.subsoil_depth) {
                            chosen = voxel.Block.fromType(biome.subsoil_block_type);
                        } else if (carve_caves_and_ores) {
                            chosen = self.chooseUndergroundBlock(world_x, world_y, world_z);
                        } else {
                            chosen = voxel.Block.fromType(self.blocks.stone);
                        }
                    } else if (world_z <= self.sea_level_z) {
                        chosen = voxel.Block.fromType(self.blocks.water);
                    }

                    if (!chosen.isAir()) {
                        try out_chunk.setBlock(allocator, @intCast(lx), @intCast(ly), @intCast(lz), chosen);
                    }
                }
            }
        }

        // Plant deterministic oak trees at LOD 0 inside the interior margin [2..29] so canopies stay self-contained.
        if (pos.voxel_size == 1) {
            try self.placeChunkTrees(allocator, &surface_heights, &column_biomes, out_chunk);
        }

        try out_chunk.voxels.optimizePalette(allocator);
        out_chunk.is_generated = true;
    }

    fn placeChunkTrees(
        self: *const TerrainGenerator,
        allocator: Allocator,
        surface_heights: *const [voxel.chunk_size][voxel.chunk_size]i32,
        column_biomes: *const [voxel.chunk_size][voxel.chunk_size]BiomeParameters,
        out_chunk: *voxel.Chunk,
    ) Allocator.Error!void {
        const pos: voxel.ChunkPosition = out_chunk.pos;
        const log_block: voxel.Block = .fromType(self.blocks.oak_log);
        const leaf_block: voxel.Block = .fromType(self.blocks.oak_leaves);

        var lx: usize = 2;
        while (lx < voxel.chunk_size - 2) : (lx += 1) {
            var ly: usize = 2;
            while (ly < voxel.chunk_size - 2) : (ly += 1) {
                const biome: BiomeParameters = column_biomes[lx][ly];
                if (biome.tree_chance <= 0.0) {
                    continue;
                }
                const surface_z: i32 = surface_heights[lx][ly];
                const is_dry_land: bool = surface_z > self.sea_level_z;
                if (!is_dry_land) {
                    continue;
                }
                const local_base_z: i32 = surface_z + 1 - pos.world_z;
                const tree_fits_vertically: bool = local_base_z >= 0 and local_base_z + 6 < voxel.chunk_size;
                if (!tree_fits_vertically) {
                    continue;
                }

                const world_x: i32 = pos.world_x + _i32(lx);
                const world_y: i32 = pos.world_y + _i32(ly);
                var rng: SpatialRng = .fromSeed2D(self.world_seed ^ 0x733E_733E, world_x, world_y);
                const roll: f32 = rng.nextFloat01();
                if (roll >= biome.tree_chance) {
                    continue;
                }

                const trunk_height: i32 = 4 + _i32(rng.nextIntBounded(3));
                var tz: i32 = 0;
                while (tz < trunk_height) : (tz += 1) {
                    const lz: usize = @intCast(local_base_z + tz);
                    if (lz < voxel.chunk_size) {
                        try out_chunk.setBlock(allocator, @intCast(lx), @intCast(ly), @intCast(lz), log_block);
                    }
                }
                const crown_z: i32 = local_base_z + trunk_height - 1;
                var dx: i32 = -2;
                while (dx <= 2) : (dx += 1) {
                    var dy: i32 = -2;
                    while (dy <= 2) : (dy += 1) {
                        var dz: i32 = 0;
                        while (dz <= 2) : (dz += 1) {
                            const dist_sq: i32 = dx * dx + dy * dy + dz * dz;
                            if (dist_sq > 5) {
                                continue;
                            }
                            const cx: i32 = _i32(lx) + dx;
                            const cy: i32 = _i32(ly) + dy;
                            const cz: i32 = crown_z + dz;
                            const in_bounds: bool = cx >= 0 and cx < voxel.chunk_size and
                                cy >= 0 and cy < voxel.chunk_size and
                                cz >= 0 and cz < voxel.chunk_size;
                            if (!in_bounds) {
                                continue;
                            }
                            const existing: voxel.Block = out_chunk.getBlock(
                                @intCast(cx),
                                @intCast(cy),
                                @intCast(cz),
                            );
                            if (existing.isAir()) {
                                try out_chunk.setBlock(
                                    allocator,
                                    @intCast(cx),
                                    @intCast(cy),
                                    @intCast(cz),
                                    leaf_block,
                                );
                            }
                        }
                    }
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
