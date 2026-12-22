//! Cubyz 6-LOD Voxel Meshing, Lighting Solver, and Mesh Storage (examples/cubyz/meshing.zig)
//!
//! Adapted from PixelGuys/Cubyz (`renderer/mesh_storage.zig`, `chunk.zig`, `lighting.zig`),
//! licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).
//!
//! Architectural invariant: ZERO mutable module globals, ZERO GPU/C dependencies.
//! Everything in this file is pure Zig so it runs identically in headless `test-cubyz`, on
//! background `zimr.jobs` Web Workers (Stage C5), and in the Vulkan/WebGPU client.

const std = @import("std");
const zm = @import("zm");
const voxel = @import("voxel.zig");
const items = @import("items.zig");
const world_sim = @import("world_sim.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const HashMapUnmanaged = std.HashMapUnmanaged;
const _f32 = zm._f32;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

/// Canonical texture-array layer indices shared between `meshing.zig` and `renderer.zig`.
pub const BlockTextureLayer = enum(u16) {
    stone = 0,
    dirt = 1,
    grass_top = 2,
    grass_side = 3,
    sand = 4,
    snow = 5,
    water = 6,
    oak_bark = 7,
    oak_rings = 8,
    oak_leaves = 9,
    oak_planks = 10,
    cobblestone = 11,
    glass = 12,
    oak_fence = 13,
    torch = 14,
    coal_ore = 15,
    iron_ore = 16,
    gold_ore = 17,
    bedrock = 18,
    ice = 19,

    pub const layer_count: u32 = 20;
};

/// Canonical 8x4 atlas indices for baked 64x64 3D isometric block & item icons shared between
/// `renderer.BlockIconBaker` and `game_ui.zig` (zero import cycle).
pub const ItemIconSlot = enum(u8) {
    stone = 0,
    dirt = 1,
    grass = 2,
    sand = 3,
    snow = 4,
    water = 5,
    oak_log = 6,
    oak_leaves = 7,
    oak_planks = 8,
    cobblestone = 9,
    glass = 10,
    oak_fence = 11,
    torch = 12,
    coal_ore = 13,
    iron_ore = 14,
    gold_ore = 15,
    bedrock = 16,
    ice = 17,
    forged_pickaxe = 18,
    coal = 19,
    iron_ingot = 20,
    gold_ingot = 21,
    stick = 22,

    pub const slot_count: u32 = 23;
    pub const atlas_cols: u32 = 8;
    pub const atlas_rows: u32 = 4;
};

/// Resolve the baked 3D icon atlas slot for any live `items.ItemStack`.
pub fn iconSlotForStack(
    blocks: *const voxel.BlockRegistry,
    item_reg: *const items.ItemRegistry,
    stack: items.ItemStack,
) ?ItemIconSlot {
    if (stack.isEmpty()) {
        return null;
    }
    return switch (stack.payload) {
        .empty => null,
        .procedural_tool => .forged_pickaxe,
        .base_item => |id| blk: {
            const spec: items.BaseItemSpec = item_reg.specOf(id);
            if (spec.placed_block_type) |bt| {
                const bb: voxel.BuiltInBlocks = blocks.built_ins;
                if (bt == bb.stone) {
                    break :blk .stone;
                }
                if (bt == bb.dirt) {
                    break :blk .dirt;
                }
                if (bt == bb.grass) {
                    break :blk .grass;
                }
                if (bt == bb.sand) {
                    break :blk .sand;
                }
                if (bt == bb.snow) {
                    break :blk .snow;
                }
                if (bt == bb.water) {
                    break :blk .water;
                }
                if (bt == bb.oak_log) {
                    break :blk .oak_log;
                }
                if (bt == bb.oak_leaves) {
                    break :blk .oak_leaves;
                }
                if (bt == bb.oak_planks) {
                    break :blk .oak_planks;
                }
                if (bt == bb.cobblestone) {
                    break :blk .cobblestone;
                }
                if (bt == bb.glass) {
                    break :blk .glass;
                }
                if (bt == bb.oak_fence) {
                    break :blk .oak_fence;
                }
                if (bt == bb.torch) {
                    break :blk .torch;
                }
                if (bt == bb.coal_ore) {
                    break :blk .coal_ore;
                }
                if (bt == bb.iron_ore) {
                    break :blk .iron_ore;
                }
                if (bt == bb.gold_ore) {
                    break :blk .gold_ore;
                }
                if (bt == bb.bedrock) {
                    break :blk .bedrock;
                }
                break :blk .stone;
            }
            const bi: items.BuiltInItems = item_reg.built_ins;
            if (id == bi.coal) {
                break :blk .coal;
            }
            if (id == bi.iron_ingot) {
                break :blk .iron_ingot;
            }
            if (id == bi.gold_ingot) {
                break :blk .gold_ingot;
            }
            if (id == bi.stick) {
                break :blk .stick;
            }
            break :blk .stone;
        },
    };
}

/// Tint channel flag packed into bits 30..31 of `FaceData.word0`.
pub const FaceTintKind = enum(u2) {
    none = 0,
    grass = 1,
    foliage = 2,
    water = 3,
};

/// Compact 8-byte (2 x u32) quad descriptor pulled directly by `chunk_opaque_vs.zig` from the
/// GPU face storage arena (18x smaller than uncompressed 4-vertex meshes).
///
/// word0:
///   bits  0.. 4 (5): local voxel X (0..31)
///   bits  5.. 9 (5): local voxel Y (0..31)
///   bits 10..14 (5): local voxel Z (0..31)
///   bits 15..17 (3): face direction (`voxel.Neighbor` 0..5: +Z,-Z,+X,-X,+Y,-Y)
///   bits 18..25 (8): 4 x 2-bit per-corner ambient occlusion (0 = open, 3 = darkened corner)
///   bits 26..29 (4): sky light level (0..15)
///   bits 30..31 (2): biome tint kind (`FaceTintKind`)
///
/// word1:
///   bits  0..15 (16): `BlockTextureLayer` index
///   bits 16..19 ( 4): RGB block/torch light R (0..15)
///   bits 20..23 ( 4): RGB block/torch light G (0..15)
///   bits 24..27 ( 4): RGB block/torch light B (0..15)
///   bits 28..31 ( 4): reserved / animation flag
pub const FaceData = extern struct {
    word0: u32,
    word1: u32,

    pub fn pack(
        x: u5,
        y: u5,
        z: u5,
        dir: voxel.Neighbor,
        ao_corners: [4]u2,
        sky_light: u4,
        tint: FaceTintKind,
        texture_layer: u16,
        block_light_rgb: [3]u4,
        anim_flags: u4,
    ) FaceData {
        const ao_packed: u8 = @as(u8, ao_corners[0]) |
            (@as(u8, ao_corners[1]) << 2) |
            (@as(u8, ao_corners[2]) << 4) |
            (@as(u8, ao_corners[3]) << 6);
        const w0: u32 = @as(u32, x) |
            (@as(u32, y) << 5) |
            (@as(u32, z) << 10) |
            (@as(u32, @backingInt(dir)) << 15) |
            (@as(u32, ao_packed) << 18) |
            (@as(u32, sky_light) << 26) |
            (@as(u32, @backingInt(tint)) << 30);
        const w1: u32 = @as(u32, texture_layer) |
            (@as(u32, block_light_rgb[0]) << 16) |
            (@as(u32, block_light_rgb[1]) << 20) |
            (@as(u32, block_light_rgb[2]) << 24) |
            (@as(u32, anim_flags) << 28);
        return .{ .word0 = w0, .word1 = w1 };
    }

    pub fn unpackLocalPos(self: FaceData) [3]u5 {
        return .{
            @truncate(self.word0 & 0x1F),
            @truncate((self.word0 >> 5) & 0x1F),
            @truncate((self.word0 >> 10) & 0x1F),
        };
    }

    pub fn unpackDir(self: FaceData) voxel.Neighbor {
        const raw: u3 = @truncate((self.word0 >> 15) & 0x7);
        return @fromBackingInt(raw);
    }

    pub fn unpackAo(self: FaceData) [4]u2 {
        const bits: u8 = @truncate((self.word0 >> 18) & 0xFF);
        return .{
            @truncate(bits & 0x3),
            @truncate((bits >> 2) & 0x3),
            @truncate((bits >> 4) & 0x3),
            @truncate((bits >> 6) & 0x3),
        };
    }

    pub fn unpackSkyLight(self: FaceData) u4 {
        return @truncate((self.word0 >> 26) & 0xF);
    }

    pub fn unpackTextureLayer(self: FaceData) u16 {
        return @truncate(self.word1 & 0xFFFF);
    }

    pub fn unpackBlockLight(self: FaceData) [3]u4 {
        return .{
            @truncate((self.word1 >> 16) & 0xF),
            @truncate((self.word1 >> 20) & 0xF),
            @truncate((self.word1 >> 24) & 0xF),
        };
    }
};

/// Packed 16-bit voxel lighting sample for one cell in a 32x32x32 chunk.
/// bits 0..3 = sky light (0..15), bits 4..7 = R, bits 8..11 = G, bits 12..15 = B.
pub const PackedLight = bitpack struct(u16) {
    sky: u4 = 0,
    r: u4 = 0,
    g: u4 = 0,
    b: u4 = 0,

    pub const dark: PackedLight = .{ .sky = 0, .r = 0, .g = 0, .b = 0 };
    pub const full_sun: PackedLight = .{ .sky = 15, .r = 0, .g = 0, .b = 0 };
};

/// Six optional neighbor chunks bordering a target chunk (`+Z,-Z,+X,-X,+Y,-Y`).
pub const NeighborChunks = struct {
    chunks: [6]?*const voxel.Chunk = @splat(null),

    pub fn get(self: NeighborChunks, dir: voxel.Neighbor) ?*const voxel.Chunk {
        return self.chunks[@backingInt(dir)];
    }

    pub fn set(
        self: *NeighborChunks,
        dir: voxel.Neighbor,
        ptr: ?*const voxel.Chunk,
    ) void {
        self.chunks[@backingInt(dir)] = ptr;
    }
};

/// 32x32x32 lighting field solved explicitly for one chunk (zero module globals).
pub const ChunkLightGrid = struct {
    cells: []PackedLight,

    pub fn init(allocator: Allocator) Allocator.Error!ChunkLightGrid {
        const buf: []PackedLight = try allocator.alloc(PackedLight, voxel.chunk_volume);
        @memset(buf, PackedLight.dark);
        return .{ .cells = buf };
    }

    pub fn deinit(self: *ChunkLightGrid, allocator: Allocator) void {
        allocator.free(self.cells);
        self.cells = &.{};
    }

    pub fn get(self: *const ChunkLightGrid, x: u5, y: u5, z: u5) PackedLight {
        const idx: usize = voxel.LocalBlockPos.init(x, y, z).toIndex();
        return self.cells[idx];
    }

    pub fn set(
        self: *ChunkLightGrid,
        x: u5,
        y: u5,
        z: u5,
        value: PackedLight,
    ) void {
        const idx: usize = voxel.LocalBlockPos.init(x, y, z).toIndex();
        self.cells[idx] = value;
    }

    /// Solve chunk-local sky-light columns + 3D BFS sunlight scatter + warm RGB torch flood-fill.
    /// Uses caller-provided scratch queue so repeated chunk remeshes allocate zero heap memory.
    pub fn solveForChunk(
        self: *ChunkLightGrid,
        allocator: Allocator,
        chunk: *const voxel.Chunk,
        neighbors: NeighborChunks,
        blocks: *const voxel.BlockRegistry,
        out_bfs_queue: *ArrayList(u15),
    ) Allocator.Error!void {
        @memset(self.cells, PackedLight.dark);
        out_bfs_queue.clearRetainingCapacity();

        const chunk_above: ?*const voxel.Chunk = neighbors.get(.up);

        // Pass 1: Vertical sunlight column propagation (top z=31 downward) + seed emissive blocks.
        var x: u32 = 0;
        while (x < voxel.chunk_size) : (x += 1) {
            var y: u32 = 0;
            while (y < voxel.chunk_size) : (y += 1) {
                const ux: u5 = @intCast(x);
                const uy: u5 = @intCast(y);
                var sky_level: u4 = 15;
                // If an opaque block directly caps this column at the bottom of the chunk above,
                // start shaded and let horizontal BFS fill indirect skylight.
                if (chunk_above) |above| {
                    const above_blk: voxel.Block = above.getBlock(ux, uy, 0);
                    if (!blocks.blockSpec(above_blk.typ).transparent) {
                        sky_level = 0;
                    }
                }

                var z_rev: u32 = voxel.chunk_size;
                while (z_rev > 0) {
                    z_rev -= 1;
                    const uz: u5 = @intCast(z_rev);
                    const blk: voxel.Block = chunk.getBlock(ux, uy, uz);
                    const spec: voxel.BlockSpec = blocks.blockSpec(blk.typ);
                    const idx: usize = voxel.LocalBlockPos.init(ux, uy, uz).toIndex();

                    var cell: PackedLight = PackedLight.dark;
                    if (spec.transparent) {
                        if (spec.is_fluid and sky_level >= 1) {
                            sky_level -= 1;
                        }
                        cell.sky = sky_level;
                    } else {
                        sky_level = 0;
                    }

                    if (spec.emitted_light != 0) {
                        cell.r = @truncate((spec.emitted_light >> 20) & 0xF);
                        cell.g = @truncate((spec.emitted_light >> 12) & 0xF);
                        cell.b = @truncate((spec.emitted_light >> 4) & 0xF);
                    }

                    self.cells[idx] = cell;
                    const has_any_light: bool = cell.sky > 1 or cell.r > 1 or cell.g > 1 or cell.b > 1;
                    if (has_any_light) {
                        try out_bfs_queue.append(allocator, @intCast(idx));
                    }
                }
            }
        }

        // Pass 2: Breadth-first 6-neighbor light scatter (attenuates 1 level per voxel in air,
        // 2 levels per voxel in fluids, blocked by opaque cubes).
        var head: usize = 0;
        while (head < out_bfs_queue.items.len) : (head += 1) {
            const cur_idx_u15: u15 = out_bfs_queue.items[head];
            const cur_idx: usize = cur_idx_u15;
            const cur_pos: voxel.LocalBlockPos = .fromIndex(cur_idx_u15);
            const cur_light: PackedLight = self.cells[cur_idx];

            for (voxel.Neighbor.all) |dir| {
                const d: [3]i32 = dir.delta();
                const nx_i: i32 = @as(i32, cur_pos.x) + d[0];
                const ny_i: i32 = @as(i32, cur_pos.y) + d[1];
                const nz_i: i32 = @as(i32, cur_pos.z) + d[2];
                const in_bounds: bool = nx_i >= 0 and nx_i < voxel.chunk_size and
                    ny_i >= 0 and ny_i < voxel.chunk_size and
                    nz_i >= 0 and nz_i < voxel.chunk_size;
                if (!in_bounds) {
                    continue;
                }
                const nx: u5 = @intCast(nx_i);
                const ny: u5 = @intCast(ny_i);
                const nz: u5 = @intCast(nz_i);
                const n_blk: voxel.Block = chunk.getBlock(nx, ny, nz);
                const n_spec: voxel.BlockSpec = blocks.blockSpec(n_blk.typ);
                if (!n_spec.transparent) {
                    continue;
                }

                const step_cost: u4 = if (n_spec.is_fluid) 2 else 1;
                const n_idx: usize = voxel.LocalBlockPos.init(nx, ny, nz).toIndex();
                var n_light: PackedLight = self.cells[n_idx];
                var improved: bool = false;

                if (cur_light.sky > step_cost and cur_light.sky - step_cost > n_light.sky) {
                    n_light.sky = cur_light.sky - step_cost;
                    improved = true;
                }
                if (cur_light.r > step_cost and cur_light.r - step_cost > n_light.r) {
                    n_light.r = cur_light.r - step_cost;
                    improved = true;
                }
                if (cur_light.g > step_cost and cur_light.g - step_cost > n_light.g) {
                    n_light.g = cur_light.g - step_cost;
                    improved = true;
                }
                if (cur_light.b > step_cost and cur_light.b - step_cost > n_light.b) {
                    n_light.b = cur_light.b - step_cost;
                    improved = true;
                }

                if (improved) {
                    self.cells[n_idx] = n_light;
                    try out_bfs_queue.append(allocator, @intCast(n_idx));
                }
            }
        }
    }
};

/// Texture layer + biome tint chosen for a given `(block_type, face_direction)` pair.
pub const FaceAppearance = struct {
    texture_layer: u16,
    tint: FaceTintKind = .none,
    anim_flags: u4 = 0,
};

/// Map one registered built-in block + face normal to its procedural texture-array layer and tint.
pub fn appearanceForBlockFace(
    blocks: *const voxel.BlockRegistry,
    block_type: u16,
    dir: voxel.Neighbor,
) FaceAppearance {
    const b: voxel.BuiltInBlocks = blocks.built_ins;
    if (block_type == b.grass) {
        return switch (dir) {
            .up => .{ .texture_layer = @backingInt(BlockTextureLayer.grass_top), .tint = .grass },
            .down => .{ .texture_layer = @backingInt(BlockTextureLayer.dirt) },
            else => .{ .texture_layer = @backingInt(BlockTextureLayer.grass_side) },
        };
    }
    if (block_type == b.dirt) {
        return .{ .texture_layer = @backingInt(BlockTextureLayer.dirt) };
    }
    if (block_type == b.stone) {
        return .{ .texture_layer = @backingInt(BlockTextureLayer.stone) };
    }
    if (block_type == b.sand) {
        return .{ .texture_layer = @backingInt(BlockTextureLayer.sand) };
    }
    if (block_type == b.snow) {
        return .{ .texture_layer = @backingInt(BlockTextureLayer.snow) };
    }
    if (block_type == b.water) {
        return .{ .texture_layer = @backingInt(BlockTextureLayer.water), .tint = .water, .anim_flags = 1 };
    }
    if (block_type == b.oak_log) {
        const is_cap: bool = dir == .up or dir == .down;
        return .{
            .texture_layer = if (is_cap)
                @backingInt(BlockTextureLayer.oak_rings)
            else
                @backingInt(BlockTextureLayer.oak_bark),
        };
    }
    if (block_type == b.oak_leaves) {
        return .{ .texture_layer = @backingInt(BlockTextureLayer.oak_leaves), .tint = .foliage };
    }
    if (block_type == b.oak_planks) {
        return .{ .texture_layer = @backingInt(BlockTextureLayer.oak_planks) };
    }
    if (block_type == b.cobblestone) {
        return .{ .texture_layer = @backingInt(BlockTextureLayer.cobblestone) };
    }
    if (block_type == b.glass) {
        return .{ .texture_layer = @backingInt(BlockTextureLayer.glass) };
    }
    if (block_type == b.oak_fence) {
        return .{ .texture_layer = @backingInt(BlockTextureLayer.oak_fence) };
    }
    if (block_type == b.torch) {
        return .{ .texture_layer = @backingInt(BlockTextureLayer.torch), .anim_flags = 2 };
    }
    if (block_type == b.coal_ore) {
        return .{ .texture_layer = @backingInt(BlockTextureLayer.coal_ore) };
    }
    if (block_type == b.iron_ore) {
        return .{ .texture_layer = @backingInt(BlockTextureLayer.iron_ore) };
    }
    if (block_type == b.gold_ore) {
        return .{ .texture_layer = @backingInt(BlockTextureLayer.gold_ore) };
    }
    if (block_type == b.bedrock) {
        return .{ .texture_layer = @backingInt(BlockTextureLayer.bedrock) };
    }
    return .{ .texture_layer = @backingInt(BlockTextureLayer.stone) };
}

/// Sample a block at local offset `(lx, ly, lz)` which may step 1 voxel into an adjacent neighbor chunk.
fn sampleWithNeighbors(
    chunk: *const voxel.Chunk,
    neighbors: NeighborChunks,
    lx: i32,
    ly: i32,
    lz: i32,
) voxel.Block {
    const size: i32 = voxel.chunk_size;
    if (lx >= 0 and lx < size and ly >= 0 and ly < size and lz >= 0 and lz < size) {
        return chunk.getBlock(@intCast(lx), @intCast(ly), @intCast(lz));
    }

    // Only cross one axis face at a time for neighbor lookup; corner diagonals outside the 6
    // direct face neighbors default to air so AO stays conservative and fast.
    var out_axes: u32 = 0;
    if (lx < 0 or lx >= size) {
        out_axes += 1;
    }
    if (ly < 0 or ly >= size) {
        out_axes += 1;
    }
    if (lz < 0 or lz >= size) {
        out_axes += 1;
    }
    if (out_axes != 1) {
        return voxel.Block.air;
    }

    if (lx < 0) {
        const nb: *const voxel.Chunk = neighbors.get(.neg_x) orelse return voxel.Block.air;
        return nb.getBlock(@intCast(size - 1), @intCast(ly), @intCast(lz));
    }
    if (lx >= size) {
        const nb: *const voxel.Chunk = neighbors.get(.pos_x) orelse return voxel.Block.air;
        return nb.getBlock(0, @intCast(ly), @intCast(lz));
    }
    if (ly < 0) {
        const nb: *const voxel.Chunk = neighbors.get(.neg_y) orelse return voxel.Block.air;
        return nb.getBlock(@intCast(lx), @intCast(size - 1), @intCast(lz));
    }
    if (ly >= size) {
        const nb: *const voxel.Chunk = neighbors.get(.pos_y) orelse return voxel.Block.air;
        return nb.getBlock(@intCast(lx), 0, @intCast(lz));
    }
    if (lz < 0) {
        const nb: *const voxel.Chunk = neighbors.get(.down) orelse return voxel.Block.air;
        return nb.getBlock(@intCast(lx), @intCast(ly), @intCast(size - 1));
    }
    const nb: *const voxel.Chunk = neighbors.get(.up) orelse return voxel.Block.air;
    return nb.getBlock(@intCast(lx), @intCast(ly), 0);
}

fn isOpaqueBlock(blocks: *const voxel.BlockRegistry, blk: voxel.Block) bool {
    if (blk.isAir()) {
        return false;
    }
    return !blocks.blockSpec(blk.typ).transparent;
}

/// Evaluate the classic 0..3 voxel ambient occlusion level for one quad vertex given its two
/// adjacent edge blockers (`side1`, `side2`) and diagonal corner blocker (`corner`).
fn vertexAo(side1: bool, side2: bool, corner: bool) u2 {
    if (side1 and side2) {
        return 3;
    }
    var count: u2 = 0;
    if (side1) {
        count += 1;
    }
    if (side2) {
        count += 1;
    }
    if (corner) {
        count += 1;
    }
    return count;
}

/// Basis tangent axes `(u_axis, v_axis)` matching the quad corner winding in `chunk_opaque_vs.zig`:
///   corner 0 = (0, 0), corner 1 = (1, 0), corner 2 = (1, 1), corner 3 = (0, 1).
const FaceBasis = struct {
    u: [3]i32,
    v: [3]i32,
};

fn faceBasis(dir: voxel.Neighbor) FaceBasis {
    return switch (dir) {
        .up => .{ .u = .{ 1, 0, 0 }, .v = .{ 0, 1, 0 } },
        .down => .{ .u = .{ 1, 0, 0 }, .v = .{ 0, -1, 0 } },
        .pos_x => .{ .u = .{ 0, 1, 0 }, .v = .{ 0, 0, 1 } },
        .neg_x => .{ .u = .{ 0, -1, 0 }, .v = .{ 0, 0, 1 } },
        .pos_y => .{ .u = .{ -1, 0, 0 }, .v = .{ 0, 0, 1 } },
        .neg_y => .{ .u = .{ 1, 0, 0 }, .v = .{ 0, 0, 1 } },
    };
}

fn computeFaceAoCorners(
    chunk: *const voxel.Chunk,
    neighbors: NeighborChunks,
    blocks: *const voxel.BlockRegistry,
    x: i32,
    y: i32,
    z: i32,
    dir: voxel.Neighbor,
) [4]u2 {
    const n: [3]i32 = dir.delta();
    const basis: FaceBasis = faceBasis(dir);
    const fx: i32 = x + n[0];
    const fy: i32 = y + n[1];
    const fz: i32 = z + n[2];

    // Corner UV signs corresponding to corners (0,0), (1,0), (1,1), (0,1).
    const corner_signs = [4][2]i32{
        .{ -1, -1 },
        .{ 1, -1 },
        .{ 1, 1 },
        .{ -1, 1 },
    };
    var out_ao: [4]u2 = .{ 0, 0, 0, 0 };
    var ci: usize = 0;
    while (ci < 4) : (ci += 1) {
        const su: i32 = corner_signs[ci][0];
        const sv: i32 = corner_signs[ci][1];
        const s1: bool = isOpaqueBlock(
            blocks,
            sampleWithNeighbors(chunk, neighbors, fx + basis.u[0] * su, fy + basis.u[1] * su, fz + basis.u[2] * su),
        );
        const s2: bool = isOpaqueBlock(
            blocks,
            sampleWithNeighbors(chunk, neighbors, fx + basis.v[0] * sv, fy + basis.v[1] * sv, fz + basis.v[2] * sv),
        );
        const cr: bool = isOpaqueBlock(
            blocks,
            sampleWithNeighbors(
                chunk,
                neighbors,
                fx + basis.u[0] * su + basis.v[0] * sv,
                fy + basis.u[1] * su + basis.v[1] * sv,
                fz + basis.u[2] * su + basis.v[2] * sv,
            ),
        );
        out_ao[ci] = vertexAo(s1, s2, cr);
    }
    return out_ao;
}

/// Pure, copy-in/copy-out chunk mesher. Appends culled 8-byte `FaceData` quads for opaque and
/// transparent geometry into `out_opaque` and `out_transparent`, and computes tight local bounds.
/// Works identically for all 6 Cubyz LOD levels (`voxel_size = 1, 2, 4, 8, 16, 32`).
pub const MeshBounds = struct {
    min_local: [3]f32 = .{ 0.0, 0.0, 0.0 },
    max_local: [3]f32 = .{ 0.0, 0.0, 0.0 },
    has_geometry: bool = false,
};

pub fn meshChunkPure(
    allocator: Allocator,
    chunk: *const voxel.Chunk,
    neighbors: NeighborChunks,
    blocks: *const voxel.BlockRegistry,
    light_grid: *const ChunkLightGrid,
    out_opaque: *ArrayList(FaceData),
    out_transparent: *ArrayList(FaceData),
) Allocator.Error!MeshBounds {
    out_opaque.clearRetainingCapacity();
    out_transparent.clearRetainingCapacity();

    const is_uniform_air: bool = chunk.voxels.isUniform() and chunk.getBlock(0, 0, 0).isAir();
    if (is_uniform_air) {
        return .{};
    }

    var min_x: i32 = voxel.chunk_size;
    var min_y: i32 = voxel.chunk_size;
    var min_z: i32 = voxel.chunk_size;
    var max_x: i32 = -1;
    var max_y: i32 = -1;
    var max_z: i32 = -1;

    const scale: f32 = _f32(chunk.pos.voxel_size);
    const size: i32 = voxel.chunk_size;

    var x: i32 = 0;
    while (x < size) : (x += 1) {
        var y: i32 = 0;
        while (y < size) : (y += 1) {
            var z: i32 = 0;
            while (z < size) : (z += 1) {
                const ux: u5 = @intCast(x);
                const uy: u5 = @intCast(y);
                const uz: u5 = @intCast(z);
                const blk: voxel.Block = chunk.getBlock(ux, uy, uz);
                if (blk.isAir()) {
                    continue;
                }
                const spec: voxel.BlockSpec = blocks.blockSpec(blk.typ);
                const is_emissive: bool = spec.emitted_light != 0;

                for (voxel.Neighbor.all) |dir| {
                    const d: [3]i32 = dir.delta();
                    const nx: i32 = x + d[0];
                    const ny: i32 = y + d[1];
                    const nz: i32 = z + d[2];
                    const adj: voxel.Block = sampleWithNeighbors(chunk, neighbors, nx, ny, nz);
                    const adj_spec: voxel.BlockSpec = blocks.blockSpec(adj.typ);

                    // Cull hidden faces: opaque hides everything; identical transparent blocks
                    // (water-vs-water, glass-vs-glass) cull their internal boundary faces.
                    const hidden_by_opaque: bool = !adj.isAir() and !adj_spec.transparent;
                    const hidden_same_transparent: bool = spec.transparent and adj.typ == blk.typ;
                    if (hidden_by_opaque or hidden_same_transparent) {
                        continue;
                    }

                    // Sample light from the open neighbor cell facing this quad (full sky light
                    // outside chunk boundaries so chunk borders never show artificial black bands).
                    const adj_in_chunk: bool = nx >= 0 and nx < size and
                        ny >= 0 and ny < size and
                        nz >= 0 and nz < size;
                    var face_light: PackedLight = if (adj_in_chunk)
                        light_grid.get(@intCast(nx), @intCast(ny), @intCast(nz))
                    else
                        PackedLight.full_sun;
                    if (is_emissive) {
                        face_light.r = @max(face_light.r, @as(u4, @truncate((spec.emitted_light >> 20) & 0xF)));
                        face_light.g = @max(face_light.g, @as(u4, @truncate((spec.emitted_light >> 12) & 0xF)));
                        face_light.b = @max(face_light.b, @as(u4, @truncate((spec.emitted_light >> 4) & 0xF)));
                    }

                    const ao: [4]u2 = if (!spec.transparent)
                        computeFaceAoCorners(chunk, neighbors, blocks, x, y, z, dir)
                    else
                        .{ 0, 0, 0, 0 };

                    const app: FaceAppearance = appearanceForBlockFace(blocks, blk.typ, dir);
                    const face: FaceData = .pack(
                        ux,
                        uy,
                        uz,
                        dir,
                        ao,
                        face_light.sky,
                        app.tint,
                        app.texture_layer,
                        .{ face_light.r, face_light.g, face_light.b },
                        app.anim_flags,
                    );

                    const is_translucent_pass: bool = spec.is_fluid or blk.typ == blocks.built_ins.glass;
                    if (is_translucent_pass) {
                        try out_transparent.append(allocator, face);
                    } else {
                        try out_opaque.append(allocator, face);
                    }

                    min_x = @min(min_x, x);
                    min_y = @min(min_y, y);
                    min_z = @min(min_z, z);
                    max_x = @max(max_x, x + 1);
                    max_y = @max(max_y, y + 1);
                    max_z = @max(max_z, z + 1);
                }
            }
        }
    }

    if (max_x < min_x) {
        return .{};
    }
    return .{
        .min_local = .{ _f32(min_x) * scale, _f32(min_y) * scale, _f32(min_z) * scale },
        .max_local = .{ _f32(max_x) * scale, _f32(max_y) * scale, _f32(max_z) * scale },
        .has_geometry = true,
    };
}

/// CPU-side cached mesh for one chunk, ready to upload to the GPU face arena in `renderer.zig`.
pub const ChunkMeshEntry = struct {
    pos: voxel.ChunkPosition,
    opaque_faces: ArrayList(FaceData) = .empty,
    transparent_faces: ArrayList(FaceData) = .empty,
    bounds: MeshBounds = .{},
    revision: u64 = 0,
    gpu_dirty: bool = true,
    gpu_slot: ?u32 = null,

    pub fn deinit(self: *ChunkMeshEntry, allocator: Allocator) void {
        self.opaque_faces.deinit(allocator);
        self.transparent_faces.deinit(allocator);
    }
};

/// Explicit, zero-global owner of all CPU chunk meshes and reusable lighting/BFS scratch buffers.
pub const MeshStorage = struct {
    pub const EntryMap = HashMapUnmanaged(
        voxel.ChunkPosition,
        *ChunkMeshEntry,
        voxel.ChunkPosition.HashContext,
        80,
    );

    allocator: Allocator,
    entries: EntryMap = .empty,
    light_scratch: ChunkLightGrid,
    bfs_scratch: ArrayList(u15) = .empty,
    next_revision: u64 = 1,
    total_remeshes: u64 = 0,

    pub fn init(allocator: Allocator) Allocator.Error!MeshStorage {
        return .{
            .allocator = allocator,
            .light_scratch = try ChunkLightGrid.init(allocator),
        };
    }

    pub fn deinit(self: *MeshStorage) void {
        var it: EntryMap.ValueIterator = self.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            entry_ptr.*.deinit(self.allocator);
            self.allocator.destroy(entry_ptr.*);
        }
        self.entries.deinit(self.allocator);
        self.light_scratch.deinit(self.allocator);
        self.bfs_scratch.deinit(self.allocator);
    }

    pub fn count(self: *const MeshStorage) usize {
        return self.entries.count();
    }

    pub fn totalOpaqueFaces(self: *const MeshStorage) usize {
        var total: usize = 0;
        var it: EntryMap.ValueIterator = self.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            total += entry_ptr.*.opaque_faces.items.len;
        }
        return total;
    }

    /// Build or rebuild the mesh for one chunk inside `world` (resolving all 6 neighbor chunks).
    pub fn rebuildChunk(
        self: *MeshStorage,
        world: *const world_sim.ServerWorld,
        pos: voxel.ChunkPosition,
    ) Allocator.Error!?*ChunkMeshEntry {
        const chunk_ptr: *voxel.Chunk = world.loaded_chunks.get(pos) orelse return null;

        var neighbors: NeighborChunks = .{};
        const span: i32 = voxel.chunk_size * @as(i32, pos.voxel_size);
        for (voxel.Neighbor.all) |dir| {
            const d: [3]i32 = dir.delta();
            const npos: voxel.ChunkPosition = .{
                .world_x = pos.world_x + d[0] * span,
                .world_y = pos.world_y + d[1] * span,
                .world_z = pos.world_z + d[2] * span,
                .voxel_size = pos.voxel_size,
            };
            if (world.loaded_chunks.get(npos)) |nptr| {
                neighbors.set(dir, nptr);
            }
        }

        try self.light_scratch.solveForChunk(
            self.allocator,
            chunk_ptr,
            neighbors,
            world.block_registry,
            &self.bfs_scratch,
        );

        const entry_ptr: *ChunkMeshEntry = blk: {
            if (self.entries.get(pos)) |existing| {
                break :blk existing;
            }
            const created: *ChunkMeshEntry = try self.allocator.create(ChunkMeshEntry);
            errdefer self.allocator.destroy(created);
            created.* = .{ .pos = pos };
            try self.entries.put(self.allocator, pos, created);
            break :blk created;
        };

        entry_ptr.bounds = try meshChunkPure(
            self.allocator,
            chunk_ptr,
            neighbors,
            world.block_registry,
            &self.light_scratch,
            &entry_ptr.opaque_faces,
            &entry_ptr.transparent_faces,
        );
        entry_ptr.revision = self.next_revision;
        entry_ptr.gpu_dirty = true;
        self.next_revision += 1;
        self.total_remeshes += 1;
        return entry_ptr;
    }

    /// Rebuild a modified block's owning chunk AND any adjacent chunk if the block lies on a border.
    pub fn rebuildAroundWorldBlock(
        self: *MeshStorage,
        world: *const world_sim.ServerWorld,
        world_x: i32,
        world_y: i32,
        world_z: i32,
    ) Allocator.Error!void {
        const pos: voxel.ChunkPosition = .fromWorldPos(.{ world_x, world_y, world_z }, .lod_1);
        _ = try self.rebuildChunk(world, pos);

        const local: voxel.LocalBlockPos = .fromWorldCoords(world_x, world_y, world_z);
        const span: i32 = voxel.chunk_size;
        if (local.x == 0) {
            _ = try self.rebuildChunk(world, .{
                .world_x = pos.world_x - span,
                .world_y = pos.world_y,
                .world_z = pos.world_z,
                .voxel_size = 1,
            });
        } else if (local.x == voxel.chunk_size - 1) {
            _ = try self.rebuildChunk(world, .{
                .world_x = pos.world_x + span,
                .world_y = pos.world_y,
                .world_z = pos.world_z,
                .voxel_size = 1,
            });
        }
        if (local.y == 0) {
            _ = try self.rebuildChunk(world, .{
                .world_x = pos.world_x,
                .world_y = pos.world_y - span,
                .world_z = pos.world_z,
                .voxel_size = 1,
            });
        } else if (local.y == voxel.chunk_size - 1) {
            _ = try self.rebuildChunk(world, .{
                .world_x = pos.world_x,
                .world_y = pos.world_y + span,
                .world_z = pos.world_z,
                .voxel_size = 1,
            });
        }
        if (local.z == 0) {
            _ = try self.rebuildChunk(world, .{
                .world_x = pos.world_x,
                .world_y = pos.world_y,
                .world_z = pos.world_z - span,
                .voxel_size = 1,
            });
        } else if (local.z == voxel.chunk_size - 1) {
            _ = try self.rebuildChunk(world, .{
                .world_x = pos.world_x,
                .world_y = pos.world_y,
                .world_z = pos.world_z + span,
                .voxel_size = 1,
            });
        }
    }

    /// Install a pre-built mesh produced off-thread by `kernels.zig` (`zimr.jobs` Web Worker or
    /// native job thread) directly into `MeshStorage` and mark it dirty for GPU arena upload.
    pub fn installPrebuiltMesh(
        self: *MeshStorage,
        pos: voxel.ChunkPosition,
        bounds: MeshBounds,
        opaque_faces: []align(1) const FaceData,
        transparent_faces: []align(1) const FaceData,
    ) Allocator.Error!*ChunkMeshEntry {
        const entry_ptr: *ChunkMeshEntry = blk: {
            if (self.entries.get(pos)) |existing| {
                break :blk existing;
            }
            const created: *ChunkMeshEntry = try self.allocator.create(ChunkMeshEntry);
            errdefer self.allocator.destroy(created);
            created.* = .{ .pos = pos };
            try self.entries.put(self.allocator, pos, created);
            break :blk created;
        };

        entry_ptr.opaque_faces.clearRetainingCapacity();
        try entry_ptr.opaque_faces.ensureTotalCapacity(self.allocator, opaque_faces.len);
        for (opaque_faces) |face| {
            entry_ptr.opaque_faces.appendAssumeCapacity(face);
        }
        entry_ptr.transparent_faces.clearRetainingCapacity();
        try entry_ptr.transparent_faces.ensureTotalCapacity(self.allocator, transparent_faces.len);
        for (transparent_faces) |face| {
            entry_ptr.transparent_faces.appendAssumeCapacity(face);
        }
        entry_ptr.bounds = bounds;
        entry_ptr.revision = self.next_revision;
        entry_ptr.gpu_dirty = true;
        self.next_revision += 1;
        self.total_remeshes += 1;
        return entry_ptr;
    }

    /// Mesh every loaded chunk in `world` that does not yet have a cached entry.
    pub fn syncMissingChunks(self: *MeshStorage, world: *const world_sim.ServerWorld) Allocator.Error!usize {
        var rebuilt: usize = 0;
        var it: world_sim.ServerWorld.ChunkMap.KeyIterator = world.loaded_chunks.keyIterator();
        while (it.next()) |pos_ptr| {
            if (!self.entries.contains(pos_ptr.*)) {
                _ = try self.rebuildChunk(world, pos_ptr.*);
                rebuilt += 1;
            }
        }
        return rebuilt;
    }
};

test "FaceData packs and unpacks all fields into exactly 8 bytes" {
    try expectEqual(@as(usize, 8), @sizeOf(FaceData));
    const face: FaceData = .pack(
        17,
        5,
        29,
        .pos_x,
        .{ 0, 1, 2, 3 },
        14,
        .grass,
        @backingInt(BlockTextureLayer.grass_top),
        .{ 12, 9, 4 },
        2,
    );
    const pos: [3]u5 = face.unpackLocalPos();
    try expectEqual(@as(u5, 17), pos[0]);
    try expectEqual(@as(u5, 5), pos[1]);
    try expectEqual(@as(u5, 29), pos[2]);
    try expectEqual(voxel.Neighbor.pos_x, face.unpackDir());
    const ao: [4]u2 = face.unpackAo();
    try expectEqual(@as(u2, 0), ao[0]);
    try expectEqual(@as(u2, 1), ao[1]);
    try expectEqual(@as(u2, 2), ao[2]);
    try expectEqual(@as(u2, 3), ao[3]);
    try expectEqual(@as(u4, 14), face.unpackSkyLight());
    try expectEqual(@backingInt(BlockTextureLayer.grass_top), face.unpackTextureLayer());
    const bl: [3]u4 = face.unpackBlockLight();
    try expectEqual(@as(u4, 12), bl[0]);
    try expectEqual(@as(u4, 9), bl[1]);
    try expectEqual(@as(u4, 4), bl[2]);
}

test "meshChunkPure culls hidden faces, computes L-corner AO, and propagates torch RGB light" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();

    var chunk: voxel.Chunk = try .init(gpa, .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 });
    defer chunk.deinit(gpa);

    const stone: voxel.Block = .{ .typ = blocks.built_ins.stone, .data = 0 };
    const torch: voxel.Block = .{ .typ = blocks.built_ins.torch, .data = 0 };

    // 1. Single isolated stone cube -> exactly 6 faces, zero AO darkening, full sky light.
    try chunk.setBlock(gpa, 10, 10, 10, stone);
    var lights: ChunkLightGrid = try .init(gpa);
    defer lights.deinit(gpa);
    var bfs: ArrayList(u15) = .empty;
    defer bfs.deinit(gpa);
    try lights.solveForChunk(gpa, &chunk, .{}, &blocks, &bfs);

    var opq: ArrayList(FaceData) = .empty;
    defer opq.deinit(gpa);
    var trn: ArrayList(FaceData) = .empty;
    defer trn.deinit(gpa);
    const b1: MeshBounds = try meshChunkPure(gpa, &chunk, .{}, &blocks, &lights, &opq, &trn);
    try expect(b1.has_geometry);
    try expectEqual(@as(usize, 6), opq.items.len);
    try expectEqual(@as(usize, 0), trn.items.len);

    // 2. Adjacent stone cube -> 10 faces (2 shared faces culled).
    try chunk.setBlock(gpa, 11, 10, 10, stone);
    try lights.solveForChunk(gpa, &chunk, .{}, &blocks, &bfs);
    _ = try meshChunkPure(gpa, &chunk, .{}, &blocks, &lights, &opq, &trn);
    try expectEqual(@as(usize, 10), opq.items.len);

    // 3. L-corner block above (11,10,10) casts crisp AO onto the top face of (10,10,10).
    try chunk.setBlock(gpa, 11, 10, 11, stone);
    try chunk.setBlock(gpa, 10, 11, 11, stone);
    try lights.solveForChunk(gpa, &chunk, .{}, &blocks, &bfs);
    _ = try meshChunkPure(gpa, &chunk, .{}, &blocks, &lights, &opq, &trn);
    var saw_darkened_ao: bool = false;
    for (opq.items) |f| {
        const p: [3]u5 = f.unpackLocalPos();
        if (p[0] == 10 and p[1] == 10 and p[2] == 10 and f.unpackDir() == .up) {
            const ao: [4]u2 = f.unpackAo();
            if (ao[2] == 3) {
                saw_darkened_ao = true;
            }
        }
    }
    try expect(saw_darkened_ao);

    // 4. Torch emits warm RGB light that attenuates cleanly into adjacent air cells.
    try chunk.setBlock(gpa, 10, 10, 12, torch);
    try lights.solveForChunk(gpa, &chunk, .{}, &blocks, &bfs);
    const near_torch: PackedLight = lights.get(10, 10, 13);
    const far_torch: PackedLight = lights.get(10, 10, 16);
    try expect(near_torch.r > far_torch.r);
    try expect(near_torch.r >= 10);
}
