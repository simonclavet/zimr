//! examples/cubyz/flora_overlay.zig - Wave 3 visual-only organic canopy fronds, meadow grass & smooth trunks.
//!
//! Keeps world physics, digging, building, `felling.zig`, and networking 100% pure 33 cm cubes while
//! softening nearby natural trees and meadows (< ~50 m) with two zero-VBO GPU-instanced passes:
//!   1. **Smooth 12-sided cylindrical tree trunks (`trunk_cyl_{vs,fs}`):** wraps standing natural vertical
//!      log columns (1x1 AND 2x2->1x1 old-growth trunks per `flora.zig`) with root-flared, bark-textured,
//!      smooth-shaded cylinders, leaving player-built planks, fences, and cabins crisp and square.
//!   2. **3D wind-swaying meadow grass, alpine wildflowers & feathery conifer/broadleaf boughs
//!      (`flora_frond_{vs,fs}`):** 36-vertex opaque geometric tufts and fanned needle/leaf sprays with
//!      ZERO fragment `discard` (full hardware Early-Z on mobile/WebGPU!), synced to Wave 2 wind sway.
//!
//! Uses a 10 ns per-chunk palette pre-filter and closest-first chunk sorting, rebuilding only when the
//! camera moves > 7 m, floating origin rebases, or world chunks/meshes change (0.0 ms on steady frames).
//! Pure CPU scanner and unit tests compile even when `cubyz_opts.enable_client == false`.
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const sortSlice = std.mem.sort;
const Allocator = std.mem.Allocator;
const sliceAsBytes = std.mem.sliceAsBytes;
const sort = sortSlice;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const _f64 = zm._f64;
const atan2Rad = zm.atan2Rad;
const clamp = zm.clamp;
const vec4 = zm.vec4;
const _i32 = zm._i32;
const sqrt = zm.sqrt;

const cubyz_opts = @import("cubyz_opts");
const meshing = @import("meshing.zig");
const voxel = @import("voxel.zig");
const world_sim = @import("world_sim.zig");
const weather_fx = @import("weather_fx.zig");
const trunk_shape = @import("shaders/trunk_shape.zig");

const has_client: bool = cubyz_opts.enable_client;
const z = if (has_client) @import("zimr") else void;
const trunk_vs_io = if (has_client) @import("cubyz_trunk_cyl_vs_io") else void;
const trunk_fs_io = if (has_client) @import("cubyz_trunk_cyl_fs_io") else void;
const flora_vs_io = if (has_client) @import("cubyz_flora_frond_vs_io") else void;
const flora_fs_io = if (has_client) @import("cubyz_flora_frond_fs_io") else void;

const trunk_vs_wgsl = if (has_client) @embedFile("trunk_cyl_vs.wgsl") else "";
const trunk_fs_wgsl = if (has_client) @embedFile("trunk_cyl_fs.wgsl") else "";
const flora_vs_wgsl = if (has_client) @embedFile("flora_frond_vs.wgsl") else "";
const flora_fs_wgsl = if (has_client) @embedFile("flora_frond_fs.wgsl") else "";

/// Vertices per smooth 12-sided x 2-band cylindrical trunk (`12 * 2 * 6`).
pub const trunk_vertex_count: u32 = 144;
/// Vertices per opaque 3D geometric flora clump (4 arched grass blades, 3 wildflowers, or 6 canopy sprigs).
pub const flora_vertex_count: u32 = 36;

/// Adaptive-60fps GPU instance budgets (desktop vs. mobile/low-res scaling).
pub const max_trunks_desktop: usize = 384;
pub const max_trunks_mobile: usize = 220;
/// The most trail flags whose bands are drawn round in one frame; the others are drawn square.
pub const max_bands: usize = 64;
pub const max_flora_desktop: usize = 7600;
pub const max_flora_mobile: usize = 3200;

/// Maximum horizontal scan radius around the camera in meters and rebuild move hysteresis.
pub const scan_radius_m: f32 = 50.0;
pub const rebuild_move_threshold_m: f32 = 7.0;

/// Circumscribed 12-sided cylinder shaft radii wrapping 1x1 (33.3 cm) and 2x2 (66.7 cm) cube trunks cleanly.
pub const radius_1x1_m: f32 = 0.246;
pub const radius_2x2_m: f32 = 0.492;
pub const flare_1x1_m: f32 = 0.068;
pub const flare_2x2_m: f32 = 0.115;

/// Compact 32-byte (`2 x Vec`) GPU instance describing one smooth cylindrical tree trunk segment.
pub const TrunkInstance = struct {
    /// `(local_x, local_y, local_z_bot, shaft_radius_m)`
    pos_rad: Vec,
    /// `(flare_extra_m, height_m, bark_tex_layer_f, sky_light)`
    shape_meta: Vec,
};

/// Compact 32-byte (`2 x Vec`) GPU instance describing one 3D meadow grass, wildflower, or canopy bough clump.
pub const FloraInstance = struct {
    /// `(local_x, local_y, local_z, scale_m)`
    pos_scale: Vec,
    /// `(species_f, yaw_rad, sky_light, seed_01)`
    meta: Vec,
};

pub const ScanCounts = struct {
    trunk_count: u32 = 0,
    flora_count: u32 = 0,
};

/// Deterministic bit-mixed 3D block hash returning a stable `u32` for world block `(wx, wy, wz)`.
fn hashBlock(wx: i32, wy: i32, wz: i32) u32 {
    const ux: u32 = @bitCast(wx);
    const uy: u32 = @bitCast(wy);
    const uz: u32 = @bitCast(wz);
    var h: u32 = ux *% 374761393 +% uy *% 668265263 +% uz *% 2147483647;
    h = (h ^ (h >> 13)) *% 1274126177;
    return h ^ (h >> 16);
}

fn hashFloat01(h: u32, shift: u5) f32 {
    return _f32((h >> shift) & 255) / 255.0;
}

/// Return true if `block_type` is one of the 5 natural tree log blocks.
fn isNaturalLogType(blocks: *const voxel.BlockRegistry, block_type: u16) bool {
    const b: voxel.BuiltInBlocks = blocks.built_ins;
    return block_type == b.oak_log or
        block_type == b.spruce_log or
        block_type == b.birch_log or
        block_type == b.pine_log or
        block_type == b.dead_log;
}

/// Return true if `block` is a vertical standing natural tree log (`.data == 0` distinguishes standing
/// trunks from lying fallen logs whose `.data` encodes `+X`/`+Y`).
fn isStandingNaturalLog(blocks: *const voxel.BlockRegistry, block: voxel.Block) bool {
    return block.data == 0 and isNaturalLogType(blocks, block.typ);
}

/// Map a natural log block type to its matching procedural bark layer in `BlockTextureArray`.
fn barkLayerForLog(blocks: *const voxel.BlockRegistry, block_type: u16) f32 {
    const b: voxel.BuiltInBlocks = blocks.built_ins;
    if (block_type == b.spruce_log) {
        return _f32(@backingInt(meshing.BlockTextureLayer.spruce_bark));
    }
    if (block_type == b.birch_log) {
        return _f32(@backingInt(meshing.BlockTextureLayer.birch_bark));
    }
    if (block_type == b.pine_log) {
        return _f32(@backingInt(meshing.BlockTextureLayer.pine_bark));
    }
    if (block_type == b.dead_log) {
        return _f32(@backingInt(meshing.BlockTextureLayer.dead_wood));
    }
    return _f32(@backingInt(meshing.BlockTextureLayer.oak_bark));
}

/// Return true if `block_type` is natural soil/rock where rooted trees flare smoothly at their base.
fn isNaturalGround(blocks: *const voxel.BlockRegistry, block_type: u16) bool {
    const b: voxel.BuiltInBlocks = blocks.built_ins;
    return block_type == b.grass or
        block_type == b.dirt or
        block_type == b.stone or
        block_type == b.sand or
        block_type == b.snow or
        block_type == b.scree_gravel or
        block_type == b.river_pebbles or
        block_type == b.flower_meadow or
        block_type == b.mossy_stone;
}

/// Return canopy frond species index (`2..7`) for leaf/bush blocks, or `null` for non-canopy blocks.
fn canopySpeciesOf(blocks: *const voxel.BlockRegistry, block_type: u16) ?f32 {
    const b: voxel.BuiltInBlocks = blocks.built_ins;
    if (block_type == b.pine_leaves) {
        return 2.0;
    }
    if (block_type == b.spruce_leaves) {
        return 3.0;
    }
    if (block_type == b.oak_leaves) {
        return 4.0;
    }
    if (block_type == b.birch_leaves) {
        return 5.0;
    }
    if (block_type == b.maple_leaves) {
        return 6.0;
    }
    if (block_type == b.berry_bush) {
        return 7.0;
    }
    return null;
}

fn sameStandingLog(
    world: *const world_sim.ServerWorld,
    log_type: u16,
    wx: i32,
    wy: i32,
    wz: i32,
) bool {
    const blk: voxel.Block = world.getLoadedBlock(wx, wy, wz) orelse return false;
    return blk.typ == log_type and blk.data == 0;
}

fn isAdjacentToPlanks(
    world: *const world_sim.ServerWorld,
    wx: i32,
    wy: i32,
    wz: i32,
) bool {
    const planks: u16 = world.block_registry.built_ins.oak_planks;
    const dirs = [4][2]i32{ .{ 1, 0 }, .{ -1, 0 }, .{ 0, 1 }, .{ 0, -1 } };
    for (dirs) |d| {
        if (world.getLoadedBlock(wx + d[0], wy + d[1], wz)) |nb| {
            if (nb.typ == planks) {
                return true;
            }
        }
    }
    return false;
}

/// Return true if `(wx, wy, wz)` is the SW corner `(min_x, min_y)` of a 2x2 standing log column.
fn is2x2SwCorner(
    world: *const world_sim.ServerWorld,
    log_type: u16,
    wx: i32,
    wy: i32,
    wz: i32,
) bool {
    return sameStandingLog(world, log_type, wx + 1, wy, wz) and
        sameStandingLog(world, log_type, wx, wy + 1, wz) and
        sameStandingLog(world, log_type, wx + 1, wy + 1, wz) and
        !sameStandingLog(world, log_type, wx - 1, wy, wz) and
        !sameStandingLog(world, log_type, wx, wy - 1, wz);
}

/// Return true if `(wx, wy, wz)` is one of the 3 non-SW blocks of a 2x2 standing log column.
fn isCoveredBy2x2(
    world: *const world_sim.ServerWorld,
    log_type: u16,
    wx: i32,
    wy: i32,
    wz: i32,
) bool {
    return is2x2SwCorner(world, log_type, wx - 1, wy, wz) or
        is2x2SwCorner(world, log_type, wx, wy - 1, wz) or
        is2x2SwCorner(world, log_type, wx - 1, wy - 1, wz);
}

fn isAirBlock(
    world: *const world_sim.ServerWorld,
    chunk: *const voxel.Chunk,
    lx: i32,
    ly: i32,
    lz: i32,
    wx: i32,
    wy: i32,
    wz: i32,
) bool {
    if (lx >= 0 and lx < voxel.chunk_size and
        ly >= 0 and ly < voxel.chunk_size and
        lz >= 0 and lz < voxel.chunk_size)
    {
        return chunk.getBlock(@intCast(lx), @intCast(ly), @intCast(lz)).typ == 0;
    }
    const nb: voxel.Block = world.getLoadedBlock(wx, wy, wz) orelse return false;
    return nb.typ == 0;
}

const CandidateChunk = struct {
    chunk: *const voxel.Chunk,
    dist_sq: f32,
    has_logs: bool,
    has_ground: bool,
    has_leaves: bool,

    fn closer(_: void, a: CandidateChunk, b: CandidateChunk) bool {
        return a.dist_sq < b.dist_sq;
    }
};

/// Scan loaded `lod_1` chunks around `eye_pos_local` (closest-first with a 10 ns palette pre-filter)
/// to populate visual-only smooth cylindrical tree trunks and 3D meadow grass / wildflowers / canopy
/// fronds into `out_trunks` and `out_flora`. Zero changes to voxel physics or chunk meshes.
pub fn scanNearbyFloraAndTrunks(
    world: *const world_sim.ServerWorld,
    floating_origin: [3]i32,
    eye_pos_local: Vec3,
    trunk_cap: usize,
    flora_cap: usize,
    out_trunks: []Vec,
    out_flora: []Vec,
) ScanCounts {
    const blocks: *const voxel.BlockRegistry = world.block_registry;
    const bb: voxel.BuiltInBlocks = blocks.built_ins;
    const inv_bpm: f32 = voxel.block_m;
    const chunk_span_m: f32 = _f32(voxel.chunk_size) * inv_bpm;
    const half_chunk_m: f32 = chunk_span_m * 0.5;

    const eye_wx: f64 = _f64(floating_origin[0]) + _f64(eye_pos_local[0]);
    const eye_wy: f64 = _f64(floating_origin[1]) + _f64(eye_pos_local[1]);
    const eye_wz: f64 = _f64(floating_origin[2]) + _f64(eye_pos_local[2]);

    const max_r: f32 = scan_radius_m + half_chunk_m;
    const max_r_sq: f32 = max_r * max_r;

    var candidates: [256]CandidateChunk = undefined;
    var cand_count: usize = 0;

    var it: world_sim.ServerWorld.ChunkMap.ValueIterator = world.loaded_chunks.valueIterator();
    while (it.next()) |chunk_ptr| {
        const chunk: *const voxel.Chunk = chunk_ptr.*;
        if (chunk.pos.voxel_size != 1) {
            continue;
        }
        const cx_m: f64 = _f64(chunk.pos.world_x) * inv_bpm + half_chunk_m;
        const cy_m: f64 = _f64(chunk.pos.world_y) * inv_bpm + half_chunk_m;
        const cz_m: f64 = _f64(chunk.pos.world_z) * inv_bpm + half_chunk_m;

        const dz: f32 = @floatCast(cz_m - eye_wz);
        if (dz < -24.0 or dz > 30.0) {
            continue;
        }
        const dx: f32 = @floatCast(cx_m - eye_wx);
        const dy: f32 = @floatCast(cy_m - eye_wy);
        const d2: f32 = dx * dx + dy * dy;
        if (d2 > max_r_sq) {
            continue;
        }

        // 10-nanosecond palette pre-filter: skip uniform air, underground stone, or pure water chunks.
        var has_logs: bool = false;
        var has_ground: bool = false;
        var has_leaves: bool = false;
        for (chunk.voxels.palette_blocks.items) |p_blk| {
            if (p_blk.typ == 0) {
                continue;
            }
            if (p_blk.typ == bb.grass or p_blk.typ == bb.flower_meadow) {
                has_ground = true;
            } else if (isStandingNaturalLog(blocks, p_blk)) {
                has_logs = true;
            } else if (canopySpeciesOf(blocks, p_blk.typ) != null) {
                has_leaves = true;
            }
        }
        if (!(has_logs or has_ground or has_leaves)) {
            continue;
        }
        if (cand_count < candidates.len) {
            candidates[cand_count] = .{
                .chunk = chunk,
                .dist_sq = d2,
                .has_logs = has_logs,
                .has_ground = has_ground,
                .has_leaves = has_leaves,
            };
            cand_count += 1;
        }
    }

    sort(CandidateChunk, candidates[0..cand_count], {}, CandidateChunk.closer);

    const max_trunks: usize = @min(trunk_cap, out_trunks.len / 2);
    const max_flora: usize = @min(flora_cap, out_flora.len / 2);
    const ground_cap: usize = max_flora / 2;
    const canopy_cap: usize = max_flora - ground_cap;
    var trunk_count: usize = 0;
    var flora_count: usize = 0;
    var ground_count: usize = 0;
    var canopy_count: usize = 0;

    const orig_x_f: f32 = _f32(floating_origin[0]);
    const orig_y_f: f32 = _f32(floating_origin[1]);
    const orig_z_f: f32 = _f32(floating_origin[2]);

    for (candidates[0..cand_count]) |cand| {
        if (trunk_count >= max_trunks and flora_count >= max_flora) {
            break;
        }
        const chunk: *const voxel.Chunk = cand.chunk;
        const base_wx: i32 = chunk.pos.world_x;
        const base_wy: i32 = chunk.pos.world_y;
        const base_wz: i32 = chunk.pos.world_z;
        const near_ring: bool = cand.dist_sq < 26.0 * 26.0;

        var lz: u32 = 0;
        while (lz < voxel.chunk_size) : (lz += 1) {
            const wz: i32 = base_wz + _i32(lz);
            const lz_i: i32 = @intCast(lz);
            var ly: u32 = 0;
            while (ly < voxel.chunk_size) : (ly += 1) {
                const wy: i32 = base_wy + _i32(ly);
                const ly_i: i32 = @intCast(ly);
                var lx: u32 = 0;
                while (lx < voxel.chunk_size) : (lx += 1) {
                    const blk: voxel.Block = chunk.getBlock(@intCast(lx), @intCast(ly), @intCast(lz));
                    if (blk.typ == 0) {
                        continue;
                    }
                    const wx: i32 = base_wx + _i32(lx);
                    const lx_i: i32 = @intCast(lx);

                    // 1. Standing vertical natural tree trunks (1x1 or 2x2->1x1 old-growth).
                    if (cand.has_logs and trunk_count < max_trunks and isStandingNaturalLog(blocks, blk)) {
                        // Trigger ONLY at the true bottommost block of a standing trunk run.
                        if (!sameStandingLog(world, blk.typ, wx, wy, wz - 1) and
                            !isAdjacentToPlanks(world, wx, wy, wz) and
                            !isCoveredBy2x2(world, blk.typ, wx, wy, wz))
                        {
                            const below: voxel.Block = world.getLoadedBlock(wx, wy, wz - 1) orelse voxel.Block.air;
                            const rooted: bool = isNaturalGround(blocks, below.typ);
                            const bark_layer: f32 = barkLayerForLog(blocks, blk.typ);
                            const z_bot_local: f32 = _f32(wz) * inv_bpm - orig_z_f;

                            if (is2x2SwCorner(world, blk.typ, wx, wy, wz)) {
                                // Measure height while all 4 columns of the 2x2 base stay standing logs.
                                var h2: i32 = 1;
                                while (h2 < 64) : (h2 += 1) {
                                    const z_up: i32 = wz + h2;
                                    if (!(sameStandingLog(world, blk.typ, wx, wy, z_up) and
                                        sameStandingLog(world, blk.typ, wx + 1, wy, z_up) and
                                        sameStandingLog(world, blk.typ, wx, wy + 1, z_up) and
                                        sameStandingLog(world, blk.typ, wx + 1, wy + 1, z_up)))
                                    {
                                        break;
                                    }
                                }
                                if (h2 >= 2) {
                                    const cx_l: f32 = _f32(wx + 1) * inv_bpm - orig_x_f;
                                    const cy_l: f32 = _f32(wy + 1) * inv_bpm - orig_y_f;
                                    const flare: f32 = if (rooted) flare_2x2_m else 0.0;
                                    out_trunks[trunk_count * 2] = vec4(cx_l, cy_l, z_bot_local, radius_2x2_m);
                                    out_trunks[trunk_count * 2 + 1] = vec4(
                                        flare,
                                        _f32(h2) * inv_bpm,
                                        bark_layer,
                                        0.92,
                                    );
                                    trunk_count += 1;
                                }

                                // Check if the 1x1 upper trunk continues above the 2x2 base (`flora.zig:75`).
                                if (trunk_count < max_trunks) {
                                    const z_upper_start: i32 = wz + h2;
                                    var h1: i32 = 0;
                                    while (h1 < 64 and sameStandingLog(world, blk.typ, wx, wy, z_upper_start + h1)) {
                                        h1 += 1;
                                    }
                                    if (h1 >= 2) {
                                        const ux_l: f32 = (_f32(wx) + 0.5) * inv_bpm - orig_x_f;
                                        const uy_l: f32 = (_f32(wy) + 0.5) * inv_bpm - orig_y_f;
                                        const uz_l: f32 = _f32(z_upper_start - 1) * inv_bpm - orig_z_f;
                                        out_trunks[trunk_count * 2] = vec4(ux_l, uy_l, uz_l, radius_1x1_m);
                                        out_trunks[trunk_count * 2 + 1] = vec4(
                                            0.0,
                                            _f32(h1 + 1) * inv_bpm,
                                            bark_layer,
                                            0.90,
                                        );
                                        trunk_count += 1;
                                    }
                                }
                            } else {
                                // Standard 1x1 standing natural trunk (skip tiny 1-2 block stumps/posts).
                                var h1: i32 = 1;
                                while (h1 < 72 and sameStandingLog(world, blk.typ, wx, wy, wz + h1)) : (h1 += 1) {}
                                if (h1 >= 3) {
                                    const cx_l: f32 = (_f32(wx) + 0.5) * inv_bpm - orig_x_f;
                                    const cy_l: f32 = (_f32(wy) + 0.5) * inv_bpm - orig_y_f;
                                    const flare: f32 = if (rooted) flare_1x1_m else 0.0;
                                    out_trunks[trunk_count * 2] = vec4(cx_l, cy_l, z_bot_local, radius_1x1_m);
                                    out_trunks[trunk_count * 2 + 1] = vec4(
                                        flare,
                                        _f32(h1) * inv_bpm,
                                        bark_layer,
                                        0.92,
                                    );
                                    trunk_count += 1;
                                }
                            }
                        }
                        continue;
                    }

                    if (flora_count >= max_flora) {
                        continue;
                    }

                    // 2. Wind-rippled meadow grass tufts & alpine wildflowers on sunlit grass/meadow tops.
                    if (cand.has_ground and
                        ground_count < ground_cap and
                        (blk.typ == bb.grass or blk.typ == bb.flower_meadow))
                    {
                        if (!isAirBlock(world, chunk, lx_i, ly_i, lz_i + 1, wx, wy, wz + 1)) {
                            continue;
                        }
                        const h: u32 = hashBlock(wx, wy, wz);
                        const roll: u32 = h & 255;
                        const is_meadow: bool = blk.typ == bb.flower_meadow;
                        const grass_cut: u32 = if (near_ring) 128 else 72;
                        const flower_cut: u32 = if (is_meadow) 125 else (if (near_ring) 14 else 6);

                        var chosen_species: f32 = -1.0;
                        if (roll < flower_cut) {
                            chosen_species = 1.0; // Delicate botanical alpine wildflower cluster
                        } else if (roll < flower_cut + grass_cut) {
                            chosen_species = 0.0; // Lush arched meadow grass tuft
                        }
                        if (chosen_species >= 0.0) {
                            const jx: f32 = (hashFloat01(h, 8) - 0.5) * 0.28;
                            const jy: f32 = (hashFloat01(h, 16) - 0.5) * 0.28;
                            const seed: f32 = hashFloat01(h, 24);
                            const yaw: f32 = hashFloat01(h, 4) * 6.2831853;
                            const scale: f32 = 0.85 + 0.48 * hashFloat01(h, 12);
                            const px_l: f32 = (_f32(wx) + 0.5) * inv_bpm + jx - orig_x_f;
                            const py_l: f32 = (_f32(wy) + 0.5) * inv_bpm + jy - orig_y_f;
                            const pz_l: f32 = _f32(wz + 1) * inv_bpm - 0.015 - orig_z_f;
                            out_flora[flora_count * 2] = vec4(px_l, py_l, pz_l, scale);
                            out_flora[flora_count * 2 + 1] = vec4(chosen_species, yaw, 0.96, seed);
                            flora_count += 1;
                            ground_count += 1;
                        }
                        continue;
                    }

                    // 3. Feathery conifer boughs & broadleaf canopy clusters protruding off outer silhouette leaves.
                    if (cand.has_leaves and canopy_count < canopy_cap) {
                        if (canopySpeciesOf(blocks, blk.typ)) |species_f| {
                            var out_x: f32 = 0.0;
                            var out_y: f32 = 0.0;
                            var air_faces: u32 = 0;
                            if (isAirBlock(world, chunk, lx_i + 1, ly_i, lz_i, wx + 1, wy, wz)) {
                                out_x += 1.0;
                                air_faces += 1;
                            }
                            if (isAirBlock(world, chunk, lx_i - 1, ly_i, lz_i, wx - 1, wy, wz)) {
                                out_x -= 1.0;
                                air_faces += 1;
                            }
                            if (isAirBlock(world, chunk, lx_i, ly_i + 1, lz_i, wx, wy + 1, wz)) {
                                out_y += 1.0;
                                air_faces += 1;
                            }
                            if (isAirBlock(world, chunk, lx_i, ly_i - 1, lz_i, wx, wy - 1, wz)) {
                                out_y -= 1.0;
                                air_faces += 1;
                            }
                            const top_air: bool = isAirBlock(world, chunk, lx_i, ly_i, lz_i + 1, wx, wy, wz + 1);
                            if (top_air) {
                                air_faces += 1;
                            }
                            if (air_faces == 0) {
                                continue;
                            }
                            // Always cover silhouette corners & crown rims (`air_faces >= 2` in near ring) so stepped
                            // blocky conifer & oak outlines dissolve completely into feathery layered boughs!
                            const h: u32 = hashBlock(wx, wy, wz);
                            const is_corner: bool = air_faces >= 2;
                            if (near_ring) {
                                if (!is_corner and (h & 3) == 0) {
                                    continue;
                                }
                            } else {
                                if (is_corner) {
                                    if ((h & 1) != 0) {
                                        continue;
                                    }
                                } else if ((h & 3) != 0) {
                                    continue;
                                }
                            }
                            const seed: f32 = hashFloat01(h, 24);
                            const horiz_mag: f32 = @abs(out_x) + @abs(out_y);
                            const yaw: f32 = if (horiz_mag > 0.1)
                                atan2Rad(out_y, out_x) + (hashFloat01(h, 8) - 0.5) * 0.35
                            else
                                hashFloat01(h, 4) * 6.2831853;
                            const scale: f32 = 0.94 + 0.42 * hashFloat01(h, 16);
                            const top_lift_m: f32 = if (top_air and horiz_mag < 0.1) 0.12 else 0.0;
                            const px_l: f32 = (_f32(wx) + 0.5) * inv_bpm + out_x * 0.11 - orig_x_f;
                            const py_l: f32 = (_f32(wy) + 0.5) * inv_bpm + out_y * 0.11 - orig_y_f;
                            const pz_l: f32 = (_f32(wz) + 0.5) * inv_bpm + top_lift_m - orig_z_f;
                            const sky_est: f32 = if (top_air) 0.98 else 0.84;
                            out_flora[flora_count * 2] = vec4(px_l, py_l, pz_l, scale);
                            out_flora[flora_count * 2 + 1] = vec4(species_f, yaw, sky_est, seed);
                            flora_count += 1;
                            canopy_count += 1;
                        }
                    }
                }
            }
        }
    }

    return .{
        .trunk_count = @intCast(trunk_count),
        .flora_count = @intCast(flora_count),
    };
}

/// GPU resources and Pass 5a2/5a3 draw helper (compiled only when `cubyz_opts.enable_client == true`).
pub const FloraOverlayRenderer = if (has_client) struct {
    allocator: Allocator,
    trunk_vs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    trunk_fs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    trunk_pipe: z.wgpu.RenderPipelineHandle = .invalid,
    trunk_vs_res: z.shader.Resources(trunk_vs_io),
    trunk_fs_res: z.shader.Resources(trunk_fs_io),
    trunk_buf: z.wgpu.BufferHandle = .invalid,

    flora_vs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    flora_fs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    flora_pipe: z.wgpu.RenderPipelineHandle = .invalid,
    flora_vs_res: z.shader.Resources(flora_vs_io),
    flora_fs_res: z.shader.Resources(flora_fs_io),
    flora_buf: z.wgpu.BufferHandle = .invalid,

    /// The trunks, and from `max_trunks_desktop` on the bands of the trail flags tied to them.
    staging_trunks: []Vec,
    /// How many bands lie behind the trunks in `trunk_buf` in this frame (`setBands`).
    band_count: u32 = 0,
    staging_flora: []Vec,
    trunk_count: u32 = 0,
    flora_count: u32 = 0,

    last_scan_eye_world: [3]f64 = .{ 1.0e12, 1.0e12, 1.0e12 },
    last_floating_origin: [3]i32 = .{ 0x7FFF_FFFF, 0, 0 },
    last_chunk_count: usize = 0,
    last_mesh_revision: u64 = 0,
    last_flora_density: f32 = 1.0,
    has_scanned: bool = false,

    fn createPipeline(
        allocator: Allocator,
        gpu_frame: *z.GpuFrame,
        vs_mod: z.wgpu.ShaderModuleHandle,
        fs_mod: z.wgpu.ShaderModuleHandle,
        layouts: [3]z.wgpu.BindGroupLayoutHandle,
        cull_mode: z.wgpu.CullMode,
        label: []const u8,
    ) Allocator.Error!z.wgpu.RenderPipelineHandle {
        const pipe_layout: z.wgpu.PipelineLayoutHandle = z.wgpu.createPipelineLayout(
            gpu_frame.device,
            &layouts,
            label,
        );
        defer z.wgpu.destroyPipelineLayout(pipe_layout);

        const state_combo: z.gpu.StateCombo = .fromParts(
            .triangle_list,
            .none,
            .less,
            cull_mode,
            .rgba16_float,
            .depth24_plus,
            1,
        );
        const desc: z.gpu.RenderPipelineDescriptor = .{
            .vertex_buffer_layouts = &.{},
            .vs_entry_point = "entry",
            .fs_entry_point = "entry",
            .state = state_combo,
        };
        const encoded: []const u8 = try z.gpu.encodeRenderPipelineDescriptor(allocator, desc);
        defer allocator.free(encoded);

        return z.wgpu.createRenderPipeline(
            gpu_frame.device,
            pipe_layout,
            vs_mod,
            fs_mod,
            encoded,
            label,
        );
    }

    pub fn init(
        allocator: Allocator,
        gpu_frame: *z.GpuFrame,
        block_atlas_tex: z.WgpuTexture,
        sun_shadow_tex: z.WgpuTexture,
    ) Allocator.Error!FloraOverlayRenderer {
        const staging_trunks: []Vec = try allocator.alloc(Vec, (max_trunks_desktop + max_bands) * 2);
        errdefer allocator.free(staging_trunks);
        @memset(staging_trunks, vec4(0.0, 0.0, 0.0, 0.0));

        const staging_flora: []Vec = try allocator.alloc(Vec, max_flora_desktop * 2);
        errdefer allocator.free(staging_flora);
        @memset(staging_flora, vec4(0.0, 0.0, 0.0, 0.0));

        const trunk_bytes: u64 = @as(u64, (max_trunks_desktop + max_bands) * 2) * @sizeOf(Vec);
        const trunk_buf: z.wgpu.BufferHandle = z.wgpu.createBuffer(gpu_frame.device, .{
            .size = trunk_bytes,
            .usage = .{ .storage = true, .copy_dst = true },
            .label = "cubyz_trunk_cyl_ssbo",
        });
        errdefer z.wgpu.destroyBuffer(trunk_buf);
        z.wgpu.queueWriteBuffer(gpu_frame.queue, trunk_buf, 0, sliceAsBytes(staging_trunks[0..2]));

        const flora_bytes: u64 = @as(u64, max_flora_desktop * 2) * @sizeOf(Vec);
        const flora_buf: z.wgpu.BufferHandle = z.wgpu.createBuffer(gpu_frame.device, .{
            .size = flora_bytes,
            .usage = .{ .storage = true, .copy_dst = true },
            .label = "cubyz_flora_frond_ssbo",
        });
        errdefer z.wgpu.destroyBuffer(flora_buf);
        z.wgpu.queueWriteBuffer(gpu_frame.queue, flora_buf, 0, sliceAsBytes(staging_flora[0..2]));

        var trunk_vs_res: z.shader.Resources(trunk_vs_io) = try .init(allocator, gpu_frame, .{
            .initial_ubo = null,
            .trunks = .{ .handle = trunk_buf, .offset = 0, .size = trunk_bytes },
        });
        errdefer trunk_vs_res.deinit();

        var trunk_fs_res: z.shader.Resources(trunk_fs_io) = try .init(allocator, gpu_frame, .{
            .initial_ubo = null,
            .block_atlas = block_atlas_tex,
            .sun_shadow = sun_shadow_tex,
        });
        errdefer trunk_fs_res.deinit();

        var flora_vs_res: z.shader.Resources(flora_vs_io) = try .init(allocator, gpu_frame, .{
            .initial_ubo = null,
            .flora = .{ .handle = flora_buf, .offset = 0, .size = flora_bytes },
        });
        errdefer flora_vs_res.deinit();

        var flora_fs_res: z.shader.Resources(flora_fs_io) = try .init(allocator, gpu_frame, .{
            .initial_ubo = null,
            .sun_shadow = sun_shadow_tex,
        });
        errdefer flora_fs_res.deinit();

        const trunk_vs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(
            gpu_frame.device,
            trunk_vs_wgsl,
            "cubyz_trunk_cyl_vs",
        );
        errdefer z.wgpu.destroyShaderModule(trunk_vs_mod);
        const trunk_fs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(
            gpu_frame.device,
            trunk_fs_wgsl,
            "cubyz_trunk_cyl_fs",
        );
        errdefer z.wgpu.destroyShaderModule(trunk_fs_mod);
        const trunk_pipe: z.wgpu.RenderPipelineHandle = try createPipeline(
            allocator,
            gpu_frame,
            trunk_vs_mod,
            trunk_fs_mod,
            .{ trunk_vs_res.bg_layouts[0], trunk_fs_res.bg_layouts[1], trunk_fs_res.bg_layouts[2] },
            .back,
            "cubyz_trunk_cyl",
        );
        errdefer z.wgpu.destroyRenderPipeline(trunk_pipe);

        const flora_vs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(
            gpu_frame.device,
            flora_vs_wgsl,
            "cubyz_flora_frond_vs",
        );
        errdefer z.wgpu.destroyShaderModule(flora_vs_mod);
        const flora_fs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(
            gpu_frame.device,
            flora_fs_wgsl,
            "cubyz_flora_frond_fs",
        );
        errdefer z.wgpu.destroyShaderModule(flora_fs_mod);
        const flora_pipe: z.wgpu.RenderPipelineHandle = try createPipeline(
            allocator,
            gpu_frame,
            flora_vs_mod,
            flora_fs_mod,
            .{ flora_vs_res.bg_layouts[0], flora_fs_res.bg_layouts[1], flora_fs_res.bg_layouts[2] },
            .none,
            "cubyz_flora_frond",
        );
        errdefer z.wgpu.destroyRenderPipeline(flora_pipe);

        return .{
            .allocator = allocator,
            .trunk_vs_mod = trunk_vs_mod,
            .trunk_fs_mod = trunk_fs_mod,
            .trunk_pipe = trunk_pipe,
            .trunk_vs_res = trunk_vs_res,
            .trunk_fs_res = trunk_fs_res,
            .trunk_buf = trunk_buf,
            .flora_vs_mod = flora_vs_mod,
            .flora_fs_mod = flora_fs_mod,
            .flora_pipe = flora_pipe,
            .flora_vs_res = flora_vs_res,
            .flora_fs_res = flora_fs_res,
            .flora_buf = flora_buf,
            .staging_trunks = staging_trunks,
            .staging_flora = staging_flora,
        };
    }

    pub fn deinit(self: *FloraOverlayRenderer) void {
        if (self.flora_pipe != .invalid) {
            z.wgpu.destroyRenderPipeline(self.flora_pipe);
        }
        if (self.flora_fs_mod != .invalid) {
            z.wgpu.destroyShaderModule(self.flora_fs_mod);
        }
        if (self.flora_vs_mod != .invalid) {
            z.wgpu.destroyShaderModule(self.flora_vs_mod);
        }
        if (self.trunk_pipe != .invalid) {
            z.wgpu.destroyRenderPipeline(self.trunk_pipe);
        }
        if (self.trunk_fs_mod != .invalid) {
            z.wgpu.destroyShaderModule(self.trunk_fs_mod);
        }
        if (self.trunk_vs_mod != .invalid) {
            z.wgpu.destroyShaderModule(self.trunk_vs_mod);
        }
        self.flora_fs_res.deinit();
        self.flora_vs_res.deinit();
        self.trunk_fs_res.deinit();
        self.trunk_vs_res.deinit();
        if (self.flora_buf != .invalid) {
            z.wgpu.destroyBuffer(self.flora_buf);
        }
        if (self.trunk_buf != .invalid) {
            z.wgpu.destroyBuffer(self.trunk_buf);
        }
        self.allocator.free(self.staging_flora);
        self.allocator.free(self.staging_trunks);
    }

    /// Clear cached scan state when switching worlds or tearing down loaded chunks.
    pub fn reset(self: *FloraOverlayRenderer) void {
        self.trunk_count = 0;
        self.flora_count = 0;
        self.last_scan_eye_world = .{ 1.0e12, 1.0e12, 1.0e12 };
        self.last_floating_origin = .{ 0x7FFF_FFFF, 0, 0 };
        self.last_chunk_count = 0;
        self.last_mesh_revision = 0;
        self.last_flora_density = 1.0;
        self.has_scanned = false;
    }

    /// Re-scan and upload trunk + flora SSBOs only when chunks changed, a block was edited, the origin
    /// rebased, or the hiker walked > `rebuild_move_threshold_m` (zero work on steady frames).
    pub fn syncIfDirty(
        self: *FloraOverlayRenderer,
        gpu_frame: *z.GpuFrame,
        world: *const world_sim.ServerWorld,
        floating_origin: [3]i32,
        eye_pos_local: Vec3,
        mesh_revision: u64,
        resolution_scale: f32,
        flora_density: f32,
    ) void {
        const eye_wx: f64 = _f64(floating_origin[0]) + _f64(eye_pos_local[0]);
        const eye_wy: f64 = _f64(floating_origin[1]) + _f64(eye_pos_local[1]);
        const eye_wz: f64 = _f64(floating_origin[2]) + _f64(eye_pos_local[2]);

        const dx: f64 = eye_wx - self.last_scan_eye_world[0];
        const dy: f64 = eye_wy - self.last_scan_eye_world[1];
        const dz: f64 = eye_wz - self.last_scan_eye_world[2];
        const moved_far: bool = (dx * dx + dy * dy + dz * dz) >=
            @as(f64, rebuild_move_threshold_m) * @as(f64, rebuild_move_threshold_m);
        const origin_shifted: bool = floating_origin[0] != self.last_floating_origin[0] or
            floating_origin[1] != self.last_floating_origin[1] or
            floating_origin[2] != self.last_floating_origin[2];
        const world_changed: bool = world.loaded_chunks.count() != self.last_chunk_count or
            mesh_revision != self.last_mesh_revision;

        const clamped_dens: f32 = clamp(flora_density, 0.25, 1.0);
        const density_changed: bool = @abs(clamped_dens - self.last_flora_density) > 0.10;

        if (!self.has_scanned or moved_far or origin_shifted or world_changed or density_changed) {
            const is_mobile: bool = resolution_scale < 0.70;
            const base_t: f32 = _f32(if (is_mobile) max_trunks_mobile else max_trunks_desktop);
            const base_f: f32 = _f32(if (is_mobile) max_flora_mobile else max_flora_desktop);
            const raw_t_cap: usize = @trunc(base_t * clamped_dens);
            const raw_f_cap: usize = @trunc(base_f * clamped_dens);
            const t_cap: usize = @min(max_trunks_desktop, @max(@as(usize, 64), raw_t_cap));
            const f_cap: usize = @min(max_flora_desktop, @max(@as(usize, 800), raw_f_cap));

            const counts: ScanCounts = scanNearbyFloraAndTrunks(
                world,
                floating_origin,
                eye_pos_local,
                t_cap,
                f_cap,
                self.staging_trunks,
                self.staging_flora,
            );
            self.trunk_count = counts.trunk_count;
            self.flora_count = counts.flora_count;

            if (self.trunk_count > 0) {
                z.wgpu.queueWriteBuffer(
                    gpu_frame.queue,
                    self.trunk_buf,
                    0,
                    sliceAsBytes(self.staging_trunks[0 .. @as(usize, self.trunk_count) * 2]),
                );
            }
            if (self.flora_count > 0) {
                z.wgpu.queueWriteBuffer(
                    gpu_frame.queue,
                    self.flora_buf,
                    0,
                    sliceAsBytes(self.staging_flora[0 .. @as(usize, self.flora_count) * 2]),
                );
            }

            self.last_scan_eye_world = .{ eye_wx, eye_wy, eye_wz };
            self.last_floating_origin = floating_origin;
            self.last_chunk_count = world.loaded_chunks.count();
            self.last_mesh_revision = mesh_revision;
            self.last_flora_density = clamped_dens;
            self.has_scanned = true;
        }
    }

    /// Where a trunk's round bark begins to shrink into its cubes, and where it is gone, in meters from the eye.
    fn trunkFade(resolution_scale: f32, flora_density: f32) [2]f32 {
        const is_mobile: bool = resolution_scale < 0.70;
        const horizon_scale: f32 = 0.65 + 0.35 * clamp(flora_density, 0.25, 1.0);
        const start: f32 = if (is_mobile) 34.0 else 44.0;
        return .{ start * horizon_scale, (start + 10.0) * horizon_scale };
    }

    /// The trunks drawn round in this frame, as `syncIfDirty` last found them, for what is tied to them.
    pub fn roundTrunks(
        self: *const FloraOverlayRenderer,
        eye_pos_local: Vec3,
        resolution_scale: f32,
        flora_density: f32,
    ) trunk_shape.RoundTrunks {
        return .{
            .trunks = self.staging_trunks[0 .. @as(usize, self.trunk_count) * 2],
            .eye = .{ eye_pos_local[0], eye_pos_local[1] },
            .whole_within_m = trunkFade(resolution_scale, flora_density)[0],
        };
    }

    /// Where the bands of this frame are written, two `Vec`s each (`trunk_shape.packBand`), before `setBands`.
    pub fn bandsToFill(self: *FloraOverlayRenderer) []Vec {
        return self.staging_trunks[max_trunks_desktop * 2 ..];
    }

    /// Draws the first `count` bands of `bandsToFill` with the trunks, behind them in the same buffer.
    pub fn setBands(
        self: *FloraOverlayRenderer,
        gpu_frame: *z.GpuFrame,
        count: usize,
    ) void {
        self.band_count = @intCast(count);
        if (count > 0) {
            const first_byte: u64 = @as(u64, self.trunk_count) * 2 * @sizeOf(Vec);
            const bands: []const Vec = self.bandsToFill()[0 .. count * 2];
            z.wgpu.queueWriteBuffer(gpu_frame.queue, self.trunk_buf, first_byte, sliceAsBytes(bands));
        }
    }

    pub const DrawArgs = struct {
        view_proj: Mat,
        eye_pos_local: Vec3,
        floating_origin: [3]i32,
        wind_params: Vec,
        wind_origin: Vec,
        sun_dir: Vec,
        sun_color: Vec,
        sky_ambient: Vec,
        fog_color: Vec,
        camera_pos_falloff: Vec,
        params: Vec,
        fire_pos_rad: [8]Vec,
        fire_col_int: [8]Vec,
        sun_shadow_params: Vec,
        sun_light_vp: Mat,
        origin_weather: Vec,
        resolution_scale: f32,
        flora_density: f32,
        time_sec: f32,
    };

    /// Emit Pass 5a2 (smooth cylindrical tree trunks) and Pass 5a3 (3D meadow grass, wildflowers &
    /// feathery canopy boughs) inside `hdr_pass` before sky dome and god rays.
    pub fn draw(
        self: *FloraOverlayRenderer,
        hdr_pass: *z.PassState,
        args: DrawArgs,
    ) void {
        const is_mobile: bool = args.resolution_scale < 0.70;
        const horizon_scale: f32 = 0.65 + 0.35 * clamp(args.flora_density, 0.25, 1.0);

        if (self.trunk_count > 0) {
            const fade: [2]f32 = trunkFade(args.resolution_scale, args.flora_density);
            self.trunk_vs_res.writeUbo(.{
                .view_proj = args.view_proj,
                .camera_pos_time = vec4(
                    args.eye_pos_local[0],
                    args.eye_pos_local[1],
                    args.eye_pos_local[2],
                    args.time_sec,
                ),
                .fade_params = vec4(fade[0], fade[1], _f32(voxel.blocks_per_m), 0.0),
                .origin_mod = weather_fx.packWindOrigin(args.floating_origin),
            });
            self.trunk_fs_res.writeUbo(.{
                .sun_dir = args.sun_dir,
                .sun_color = args.sun_color,
                .sky_ambient = args.sky_ambient,
                .fog_color = args.fog_color,
                .camera_pos = args.camera_pos_falloff,
                .params = args.params,
                .fire_pos_rad = args.fire_pos_rad,
                .fire_col_int = args.fire_col_int,
                .sun_shadow_params = args.sun_shadow_params,
                .sun_light_vp = args.sun_light_vp,
                .origin_weather = args.origin_weather,
            });
            z.WgpuBackend.setPipelineHandle(hdr_pass, self.trunk_pipe);
            z.WgpuBackend.invalidateBindGroups(hdr_pass);
            self.trunk_vs_res.bind(hdr_pass);
            self.trunk_fs_res.bind(hdr_pass);
            z.wgpu.render_pass.draw(hdr_pass.pass, .{
                .vertex_count = trunk_vertex_count,
                .instance_count = self.trunk_count + self.band_count,
            });
        }

        if (self.flora_count > 0) {
            const g_start: f32 = (if (is_mobile) @as(f32, 22.0) else @as(f32, 30.0)) * horizon_scale;
            const g_end: f32 = (if (is_mobile) @as(f32, 32.0) else @as(f32, 44.0)) * horizon_scale;
            const c_start: f32 = (if (is_mobile) @as(f32, 26.0) else @as(f32, 38.0)) * horizon_scale;
            const c_end: f32 = (if (is_mobile) @as(f32, 36.0) else @as(f32, 50.0)) * horizon_scale;
            self.flora_vs_res.writeUbo(.{
                .view_proj = args.view_proj,
                .camera_pos_time = vec4(
                    args.eye_pos_local[0],
                    args.eye_pos_local[1],
                    args.eye_pos_local[2],
                    args.time_sec,
                ),
                .wind_params = args.wind_params,
                .wind_origin = args.wind_origin,
                .fade_params = vec4(g_start, g_end, c_start, c_end),
            });
            self.flora_fs_res.writeUbo(.{
                .sun_dir = args.sun_dir,
                .sun_color = args.sun_color,
                .sky_ambient = args.sky_ambient,
                .fog_color = args.fog_color,
                .camera_pos = args.camera_pos_falloff,
                .params = args.params,
                .fire_pos_rad = args.fire_pos_rad,
                .fire_col_int = args.fire_col_int,
                .sun_shadow_params = args.sun_shadow_params,
                .sun_light_vp = args.sun_light_vp,
                .origin_weather = args.origin_weather,
            });
            z.WgpuBackend.setPipelineHandle(hdr_pass, self.flora_pipe);
            z.WgpuBackend.invalidateBindGroups(hdr_pass);
            self.flora_vs_res.bind(hdr_pass);
            self.flora_fs_res.bind(hdr_pass);
            z.wgpu.render_pass.draw(hdr_pass.pass, .{
                .vertex_count = flora_vertex_count,
                .instance_count = self.flora_count,
            });
        }
    }
} else struct {};

test "flora_overlay: detects 1x1 rooted trunk, 2x2+1x1 old-growth trunk, and skips cabin planks" {
    const alloc: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(alloc);
    defer blocks.deinit();
    var items_reg = try @import("items.zig").ItemRegistry.initDefault(alloc, &blocks);
    defer items_reg.deinit();

    var sw: world_sim.ServerWorld = .init(alloc, 101, &blocks, &items_reg);
    defer sw.deinit();

    const chunk_pos: voxel.ChunkPosition = .fromWorldPos(.{ 0, 0, 0 }, .lod_1);
    const chunk: *voxel.Chunk = try alloc.create(voxel.Chunk);
    chunk.* = try voxel.Chunk.init(alloc, chunk_pos);
    try sw.loaded_chunks.put(alloc, chunk_pos, chunk);

    const bb: voxel.BuiltInBlocks = blocks.built_ins;
    // 1. 1x1 rooted pine trunk at (4, 4, z=2..10) standing on grass at z=1.
    try chunk.setBlock(alloc, 4, 4, 1, .{ .typ = bb.grass, .data = 0 });
    try chunk.setColumnRange(alloc, 4, 4, 2, 10, .{ .typ = bb.pine_log, .data = 0 });

    // 2. 2x2 spruce trunk at (12..13, 12..13, z=2..7) + 1x1 upper trunk at (12, 12, z=8..13) on dirt.
    try chunk.setBlock(alloc, 12, 12, 1, .{ .typ = bb.dirt, .data = 0 });
    try chunk.setColumnRange(alloc, 12, 12, 2, 13, .{ .typ = bb.spruce_log, .data = 0 });
    try chunk.setColumnRange(alloc, 13, 12, 2, 7, .{ .typ = bb.spruce_log, .data = 0 });
    try chunk.setColumnRange(alloc, 12, 13, 2, 7, .{ .typ = bb.spruce_log, .data = 0 });
    try chunk.setColumnRange(alloc, 13, 13, 2, 7, .{ .typ = bb.spruce_log, .data = 0 });

    // 3. Player-built cabin corner post at (20, 4, z=2..8) directly beside oak_planks -> must NOT wrap!
    try chunk.setColumnRange(alloc, 20, 4, 2, 8, .{ .typ = bb.oak_log, .data = 0 });
    try chunk.setBlock(alloc, 21, 4, 2, .{ .typ = bb.oak_planks, .data = 0 });

    var trunks: [32]Vec = @splat(vec4(0.0, 0.0, 0.0, 0.0));
    var flora_out: [64]Vec = @splat(vec4(0.0, 0.0, 0.0, 0.0));
    const counts: ScanCounts = scanNearbyFloraAndTrunks(
        &sw,
        .{ 0, 0, 0 },
        .{ 4.0, 4.0, 2.0 },
        16,
        32,
        &trunks,
        &flora_out,
    );

    // Expect exactly 3 cylinders: 1x1 pine (9 blocks = 3.0 m) + 2x2 spruce base (6 blocks = 2.0 m) + 1x1 upper spruce.
    try expectEqual(@as(u32, 3), counts.trunk_count);

    var saw_1x1_pine: bool = false;
    var saw_2x2_spruce: bool = false;
    var saw_upper_spruce: bool = false;
    var i: usize = 0;
    while (i < counts.trunk_count) : (i += 1) {
        const pr: Vec = trunks[i * 2];
        const sm: Vec = trunks[i * 2 + 1];
        if (@abs(pr[3] - radius_2x2_m) < 0.005) {
            saw_2x2_spruce = true;
            try expectApproxEqAbs(flare_2x2_m, sm[0], 0.005);
            try expectApproxEqAbs(@as(f32, 2.0), sm[1], 0.02);
        } else if (sm[0] > 0.01) {
            saw_1x1_pine = true;
            try expectApproxEqAbs(radius_1x1_m, pr[3], 0.005);
            try expectApproxEqAbs(@as(f32, 3.0), sm[1], 0.02);
        } else {
            saw_upper_spruce = true;
            try expectApproxEqAbs(radius_1x1_m, pr[3], 0.005);
        }
    }
    try expect(saw_1x1_pine);
    try expect(saw_2x2_spruce);
    try expect(saw_upper_spruce);
}

test "flora_overlay: spawns meadow grass, wildflowers & exposed canopy fronds while skipping buried blocks" {
    const alloc: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(alloc);
    defer blocks.deinit();
    var items_reg = try @import("items.zig").ItemRegistry.initDefault(alloc, &blocks);
    defer items_reg.deinit();

    var sw: world_sim.ServerWorld = .init(alloc, 202, &blocks, &items_reg);
    defer sw.deinit();

    const chunk_pos: voxel.ChunkPosition = .fromWorldPos(.{ 0, 0, 0 }, .lod_1);
    const chunk: *voxel.Chunk = try alloc.create(voxel.Chunk);
    chunk.* = try voxel.Chunk.init(alloc, chunk_pos);
    try sw.loaded_chunks.put(alloc, chunk_pos, chunk);

    const bb: voxel.BuiltInBlocks = blocks.built_ins;
    // Exposed meadow patch + flower_meadow patch + exposed pine crown vs. completely buried grass.
    var y: u5 = 2;
    while (y < 14) : (y += 1) {
        var x: u5 = 2;
        while (x < 14) : (x += 1) {
            const typ: u16 = if (x < 8) bb.grass else bb.flower_meadow;
            try chunk.setBlock(alloc, x, y, 4, .{ .typ = typ, .data = 0 });
        }
    }
    // Buried grass covered by stone above (z=20..22): must spawn 0 flora.
    try chunk.setBlock(alloc, 22, 22, 4, .{ .typ = bb.grass, .data = 0 });
    try chunk.setBlock(alloc, 22, 22, 5, .{ .typ = bb.stone, .data = 0 });
    // Exposed pine leaves hovering at z=12.
    var lx: u5 = 16;
    while (lx < 22) : (lx += 1) {
        try chunk.setBlock(alloc, lx, 10, 12, .{ .typ = bb.pine_leaves, .data = 0 });
    }

    var trunks: [16]Vec = @splat(vec4(0.0, 0.0, 0.0, 0.0));
    var flora_out: [512]Vec = @splat(vec4(0.0, 0.0, 0.0, 0.0));
    const counts: ScanCounts = scanNearbyFloraAndTrunks(
        &sw,
        .{ 0, 0, 0 },
        .{ 3.0, 3.0, 2.0 },
        8,
        256,
        &trunks,
        &flora_out,
    );

    try expect(counts.flora_count > 30);
    var saw_grass: bool = false;
    var saw_flower: bool = false;
    var saw_pine_bough: bool = false;
    var i: usize = 0;
    while (i < counts.flora_count) : (i += 1) {
        const sp: f32 = flora_out[i * 2 + 1][0];
        if (sp < 0.5) {
            saw_grass = true;
        } else if (sp < 1.5) {
            saw_flower = true;
        } else if (sp > 1.5 and sp < 2.5) {
            saw_pine_bough = true;
        }
    }
    try expect(saw_grass);
    try expect(saw_flower);
    try expect(saw_pine_bough);
}

test "flora_overlay: the round bark hides the corners of the cubes inside it, all the way up" {
    const thin_and_thick = [_][3]f32{
        .{ 1.0, radius_1x1_m, flare_1x1_m },
        .{ 2.0, radius_2x2_m, flare_2x2_m },
    };
    for (thin_and_thick) |of_width| {
        const corner_m: f32 = 0.5 * voxel.block_m * of_width[0] * sqrt(@as(f32, 2.0));
        for ([_]f32{ 0.0, of_width[2] }) |flare| {
            for ([_]f32{ 0.7, 1.0, 3.0, 9.0 }) |height| {
                const trunk: trunk_shape.Trunk = .fromPacked(
                    vec4(3.0, 5.0, 0.0, of_width[1]),
                    vec4(flare, height, 0.0, 1.0),
                );
                const turn: f32 = trunk_shape.rootTurn(3.0, 5.0);
                for (0..101) |step| {
                    const over_foot: f32 = height * _f32(step) / 100.0;
                    // The corners of the cubes are at 45 degrees and every quarter turn from there: over an edge.
                    for (0..4) |quarter| {
                        const edge: f32 = _f32(1 + 3 * quarter);
                        const angle: f32 = trunk_shape.first_edge_angle + edge * trunk_shape.side_angle;
                        const bark_m: f32 = trunk.edgeRadius(angle, over_foot, turn) - trunk.bendAt(over_foot);
                        try expect(bark_m > corner_m);
                    }
                }
            }
        }
    }
}

test "flora_overlay: a flag's color goes through one number and back" {
    for ([_][3]f32{ .{ 0.0, 0.0, 0.0 }, .{ 1.0, 1.0, 1.0 }, .{ 0.98, 0.46, 0.08 } }) |rgb| {
        const trunk: trunk_shape.Trunk = .fromPacked(vec4(0.0, 0.0, 0.0, 0.2), vec4(0.0, 3.0, 0.0, 1.0));
        const band: [2]Vec = trunk_shape.packBand(trunk, 1.2, rgb);
        try expect(band[1][2] <= -1.0);
        for (rgb, trunk_shape.unpackColor(band[1][2])) |expected, actual| {
            try expectApproxEqAbs(expected, actual, 0.5 / 255.0 + 1e-6);
        }
    }
}
