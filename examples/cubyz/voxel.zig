//! Cubyz Voxel Core (examples/cubyz/voxel.zig)
//!
//! Adapted from PixelGuys/Cubyz (`chunk.zig`, `blocks.zig`, `models.zig`, `rotation.zig`,
//! `blueprint.zig`, and all 14 `mods/cubyz/rotations/*.zig`), licensed under GNU GPLv3
//! (see `examples/cubyz/LICENSE`).
//!
//! Zero-global, flat, explicit-state representation of:
//!   - 32-bit `Block` values (`typ: u16` + `data: u16`)
//!   - All 14 Cubyz `BlockRotationKind` modes in one flat `enum` + `switch` (no codegen, no vtables)
//!   - 16x16x16 voxel sub-grid collision flood-fill + greedy 3D AABB merger (`greedyMergeCollisionGrid`)
//!   - `BlockRegistry` (explicit owner, zero global arrays)
//!   - `PaletteVoxelGrid` (bit-packed 32^3 chunk storage at 0/1/2/4/8/16 bits per voxel + DEFLATE codec)
//!   - `Chunk` and `Blueprint` (capture, Z-rotation, paste, DEFLATE serialization)

const std = @import("std");
const zm = @import("zm");
const _f32 = zm._f32;
const _i32 = zm._i32;

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const StringHashMapUnmanaged = std.StringHashMapUnmanaged;
const Io = std.Io;
const Compress = std.compress.flate.Compress;
const Decompress = std.compress.flate.Decompress;
const eql = std.mem.eql;
const readInt = std.mem.readInt;
const writeInt = std.mem.writeInt;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

/// Every chunk is 32 x 32 x 32 voxels (2^5 along each axis, 32,768 total voxels).
pub const chunk_shift: u5 = 5;
pub const chunk_size: u31 = 1 << chunk_shift;
pub const chunk_volume: usize = 1 << (3 * @as(usize, chunk_shift));
pub const chunk_mask: i32 = chunk_size - 1;

/// Sub-voxel resolution used to rasterize custom block models (stairs, slabs, fences) into AABBs.
pub const collision_grid_resolution: usize = 16;
pub const CollisionColumnBits = u16;

/// Right-handed Z-up 6-neighbor directions (+Z up, +Y forward, +X right), matching Cubyz's world frame.
pub const Neighbor = enum(u3) {
    up = 0,
    down = 1,
    pos_x = 2,
    neg_x = 3,
    pos_y = 4,
    neg_y = 5,

    pub const all: [6]Neighbor = .{ .up, .down, .pos_x, .neg_x, .pos_y, .neg_y };

    pub fn delta(self: Neighbor) [3]i32 {
        return switch (self) {
            .up => .{ 0, 0, 1 },
            .down => .{ 0, 0, -1 },
            .pos_x => .{ 1, 0, 0 },
            .neg_x => .{ -1, 0, 0 },
            .pos_y => .{ 0, 1, 0 },
            .neg_y => .{ 0, -1, 0 },
        };
    }

    pub fn opposite(self: Neighbor) Neighbor {
        const flipped: u3 = @backingInt(self) ^ 1;
        return @fromBackingInt(flipped);
    }

    pub fn bitMask(self: Neighbor) u6 {
        return @as(u6, 1) << @backingInt(self);
    }

    /// Rotate counterclockwise by 90 degrees around the +Z vertical axis.
    pub fn rotateCounterClockwiseZ(self: Neighbor) Neighbor {
        return switch (self) {
            .up => .up,
            .down => .down,
            .pos_x => .pos_y,
            .neg_x => .neg_y,
            .pos_y => .neg_x,
            .neg_y => .pos_x,
        };
    }

    pub fn fromDelta(step: [3]i32) ?Neighbor {
        const manhattan: u32 = @abs(step[0]) + @abs(step[1]) + @abs(step[2]);
        if (manhattan != 1) {
            return null;
        }
        if (step[0] == 1) {
            return .pos_x;
        }
        if (step[0] == -1) {
            return .neg_x;
        }
        if (step[1] == 1) {
            return .pos_y;
        }
        if (step[1] == -1) {
            return .neg_y;
        }
        if (step[2] == 1) {
            return .up;
        }
        if (step[2] == -1) {
            return .down;
        }
        return null;
    }
};

/// Quarter-turn rotations around the vertical +Z axis.
pub const Degrees = enum(u2) {
    deg_0 = 0,
    deg_90 = 1,
    deg_180 = 2,
    deg_270 = 3,
};

/// Six powers-of-two octree levels of detail (voxel side = 1, 2, 4, 8, 16, 32 blocks).
pub const LodLevel = enum(u3) {
    lod_1 = 0,
    lod_2 = 1,
    lod_4 = 2,
    lod_8 = 3,
    lod_16 = 4,
    lod_32 = 5,

    pub const count: usize = 6;

    pub fn voxelSize(self: LodLevel) u31 {
        return @as(u31, 1) << @as(u5, @backingInt(self));
    }

    pub fn voxelShift(self: LodLevel) u5 {
        return @as(u5, @backingInt(self));
    }

    pub fn chunkWidthBlocks(self: LodLevel) u31 {
        return self.voxelSize() * chunk_size;
    }

    pub fn alignWorldCoord(self: LodLevel, coord: i32) i32 {
        const mask: i32 = ~@as(i32, self.chunkWidthBlocks() - 1);
        return coord & mask;
    }
};

/// A single voxel stored in a chunk: 16-bit registered block type + 16-bit rotation/state data.
pub const Block = bitpack struct(u32) {
    typ: u16,
    data: u16,

    pub const air: Block = .{ .typ = 0, .data = 0 };

    pub fn fromType(block_type: u16) Block {
        return .{ .typ = block_type, .data = 0 };
    }

    pub fn toU32(self: Block) u32 {
        return @bitCast(self);
    }

    pub fn fromU32(bits: u32) Block {
        return @bitCast(bits);
    }

    pub fn isAir(self: Block) bool {
        return self.typ == 0;
    }

    pub fn eql(self: Block, other: Block) bool {
        return self.toU32() == other.toU32();
    }
};

/// All 14 Cubyz block rotation modes consolidated into one flat enum (eliminates upstream's
/// `scripts/mod_finder.zig` codegen and per-mode heap vtables).
pub const BlockRotationKind = enum(u8) {
    no_rotation = 0,
    direction = 1,
    planar = 2,
    log = 3,
    fence = 4,
    stairs = 5,
    branch = 6,
    carpet = 7,
    decayable = 8,
    hanging = 9,
    ore = 10,
    sign = 11,
    texture_pile = 12,
    torch = 13,

    pub fn fromId(id_text: []const u8) BlockRotationKind {
        if (eql(u8, id_text, "cubyz:direction")) {
            return .direction;
        }
        if (eql(u8, id_text, "cubyz:planar")) {
            return .planar;
        }
        if (eql(u8, id_text, "cubyz:log")) {
            return .log;
        }
        if (eql(u8, id_text, "cubyz:fence")) {
            return .fence;
        }
        if (eql(u8, id_text, "cubyz:stairs")) {
            return .stairs;
        }
        if (eql(u8, id_text, "cubyz:branch")) {
            return .branch;
        }
        if (eql(u8, id_text, "cubyz:carpet")) {
            return .carpet;
        }
        if (eql(u8, id_text, "cubyz:decayable")) {
            return .decayable;
        }
        if (eql(u8, id_text, "cubyz:hanging")) {
            return .hanging;
        }
        if (eql(u8, id_text, "cubyz:ore")) {
            return .ore;
        }
        if (eql(u8, id_text, "cubyz:sign")) {
            return .sign;
        }
        if (eql(u8, id_text, "cubyz:texture_pile")) {
            return .texture_pile;
        }
        if (eql(u8, id_text, "cubyz:torch")) {
            return .torch;
        }
        return .no_rotation;
    }

    pub fn dependsOnNeighbors(self: BlockRotationKind) bool {
        return switch (self) {
            .fence, .branch, .carpet, .torch => true,
            else => false,
        };
    }
};

/// 4-bit horizontal neighbor connectivity bitmask used by `BlockRotationKind.fence`.
pub const FenceConnections = bitpack struct(u4) {
    neg_x: bool = false,
    pos_x: bool = false,
    neg_y: bool = false,
    pos_y: bool = false,
};

/// 6-bit full 3D neighbor connectivity bitmask used by `BlockRotationKind.branch`, `carpet`, and `torch`.
pub const SixWayMask = bitpack struct(u6) {
    up: bool = false,
    down: bool = false,
    pos_x: bool = false,
    neg_x: bool = false,
    pos_y: bool = false,
    neg_y: bool = false,
};

/// Bitmask for a single 2x2x2 sub-block octant inside Cubyz's chiseled `stairs` rotation mode.
/// A 0 bit means that octant is solid; a 1 bit means that octant has been carved away.
pub fn stairSubBlockBit(octant_x: u1, octant_y: u1, octant_z: u1) u8 {
    const bit_index: u3 = (@as(u3, octant_x) * 2 + @as(u3, octant_y)) * 2 + @as(u3, octant_z);
    return @as(u8, 1) << bit_index;
}

fn rotateBlockDataQuarterTurnZ(kind: BlockRotationKind, data: u16) u16 {
    switch (kind) {
        .no_rotation, .decayable, .hanging, .ore, .texture_pile => return data,
        .direction, .log => {
            if (data >= 6) {
                return 0;
            }
            const dir: Neighbor = @fromBackingInt(@as(u3, @intCast(data)));
            return @backingInt(dir.rotateCounterClockwiseZ());
        },
        .planar, .sign => {
            // 0..3 represent cardinal headings around Z (+X, +Y, -X, -Y).
            return (data + 1) & 3;
        },
        .fence => {
            const old: FenceConnections = @bitCast(@as(u4, @truncate(data)));
            const rotated: FenceConnections = .{
                .neg_y = old.neg_x,
                .pos_y = old.pos_x,
                .pos_x = old.neg_y,
                .neg_x = old.pos_y,
            };
            return @as(u4, @bitCast(rotated));
        },
        .branch, .carpet, .torch => {
            const old: SixWayMask = @bitCast(@as(u6, @truncate(data)));
            const rotated: SixWayMask = .{
                .up = old.up,
                .down = old.down,
                .pos_y = old.pos_x,
                .neg_y = old.neg_x,
                .neg_x = old.pos_y,
                .pos_x = old.neg_y,
            };
            return @as(u6, @bitCast(rotated));
        },
        .stairs => {
            if (data >= 256) {
                return 0;
            }
            const old_bits: u8 = @intCast(data);
            var rotated_bits: u8 = 0;
            // Counterclockwise 90 deg in (x, y) in {0, 1}^2 maps (x, y) -> (1 - y, x).
            var ox: u2 = 0;
            while (ox < 2) : (ox += 1) {
                var oy: u2 = 0;
                while (oy < 2) : (oy += 1) {
                    const src_x: u1 = @intCast(ox);
                    const src_y: u1 = @intCast(oy);
                    const dst_x: u1 = 1 - src_y;
                    const dst_y: u1 = src_x;
                    var oz: u2 = 0;
                    while (oz < 2) : (oz += 1) {
                        const src_z: u1 = @intCast(oz);
                        const is_carved: bool = (old_bits & stairSubBlockBit(src_x, src_y, src_z)) != 0;
                        if (is_carved) {
                            rotated_bits |= stairSubBlockBit(dst_x, dst_y, src_z);
                        }
                    }
                }
            }
            return rotated_bits;
        },
    }
}

/// Rotate one 16-bit block metadata payload counterclockwise around +Z by `angle`.
pub fn rotateBlockDataZ(kind: BlockRotationKind, raw_data: u16, angle: Degrees) u16 {
    const turns: u2 = @backingInt(angle);
    if (turns == 0) {
        return raw_data;
    }
    var current: u16 = raw_data;
    var step: u8 = 0;
    while (step < turns) : (step += 1) {
        current = rotateBlockDataQuarterTurnZ(kind, current);
    }
    return current;
}

/// Axis-aligned bounding box in block-local [0, 1]^3 coordinates (feeds `zimrphysics.Shape.voxel_grid`).
pub const CollisionBox = struct {
    min: [3]f32,
    max: [3]f32,
};

/// 16x16x16 bit grid representing solid sub-voxels inside one 1x1x1 block.
/// Each column `columns[x][y]` stores 16 Z-bits (bit `z` = solid at `(x, y, z)`).
pub const CollisionGrid16 = struct {
    columns: [collision_grid_resolution][collision_grid_resolution]CollisionColumnBits = @splat(@splat(0)),

    pub fn setFilledBox(
        self: *CollisionGrid16,
        min_cell: [3]usize,
        max_cell_exclusive: [3]usize,
    ) void {
        var x: usize = min_cell[0];
        while (x < max_cell_exclusive[0] and x < collision_grid_resolution) : (x += 1) {
            var y: usize = min_cell[1];
            while (y < max_cell_exclusive[1] and y < collision_grid_resolution) : (y += 1) {
                var z: usize = min_cell[2];
                while (z < max_cell_exclusive[2] and z < collision_grid_resolution) : (z += 1) {
                    self.columns[x][y] |= @as(CollisionColumnBits, 1) << @intCast(z);
                }
            }
        }
    }

    pub fn isSolidCell(self: *const CollisionGrid16, x: usize, y: usize, z: usize) bool {
        if (x >= collision_grid_resolution or y >= collision_grid_resolution or z >= collision_grid_resolution) {
            return false;
        }
        return (self.columns[x][y] & (@as(CollisionColumnBits, 1) << @intCast(z))) != 0;
    }
};

fn collisionGridCanExpand(
    grid: *const CollisionGrid16,
    box_min: [3]usize,
    box_max: [3]usize,
    expand_x: bool,
    z_bit_mask: CollisionColumnBits,
) bool {
    const check_min_x: usize = if (expand_x) box_max[0] else box_min[0];
    const check_max_x: usize = if (expand_x) box_max[0] + 1 else box_max[0];
    const check_min_y: usize = if (expand_x) box_min[1] else box_max[1];
    const check_max_y: usize = if (expand_x) box_max[1] else box_max[1] + 1;
    if (check_max_x > collision_grid_resolution or check_max_y > collision_grid_resolution) {
        return false;
    }
    var x: usize = check_min_x;
    while (x < check_max_x) : (x += 1) {
        var y: usize = check_min_y;
        while (y < check_max_y) : (y += 1) {
            if ((grid.columns[x][y] & z_bit_mask) != z_bit_mask) {
                return false;
            }
        }
    }
    return true;
}

/// Greedily merge a 16x16x16 sub-voxel bitmask into minimal non-overlapping 3D AABBs
/// (exact algorithmic core of Cubyz's `models.zig:366-389`, zero globals).
pub fn greedyMergeCollisionGrid(
    source_grid: *const CollisionGrid16,
    allocator: Allocator,
    out_boxes: *ArrayList(CollisionBox),
) Allocator.Error!void {
    var working: CollisionGrid16 = source_grid.*;
    const inv_res: f32 = 1.0 / _f32(collision_grid_resolution);

    var x: usize = 0;
    while (x < collision_grid_resolution) : (x += 1) {
        var y: usize = 0;
        while (y < collision_grid_resolution) : (y += 1) {
            while (working.columns[x][y] != 0) {
                const start_z: usize = @ctz(working.columns[x][y]);
                const shifted: CollisionColumnBits = working.columns[x][y] >> @intCast(start_z);
                const run_height: usize = @min(collision_grid_resolution - start_z, @as(usize, @ctz(~shifted)));
                const end_z: usize = start_z + run_height;

                var z_mask: CollisionColumnBits = 0;
                var z_bit: usize = start_z;
                while (z_bit < end_z) : (z_bit += 1) {
                    z_mask |= @as(CollisionColumnBits, 1) << @intCast(z_bit);
                }

                const box_min: [3]usize = .{ x, y, start_z };
                var box_max: [3]usize = .{ x + 1, y + 1, end_z };

                while (collisionGridCanExpand(&working, box_min, box_max, true, z_mask)) {
                    box_max[0] += 1;
                }
                while (collisionGridCanExpand(&working, box_min, box_max, false, z_mask)) {
                    box_max[1] += 1;
                }

                var clear_x: usize = box_min[0];
                while (clear_x < box_max[0]) : (clear_x += 1) {
                    var clear_y: usize = box_min[1];
                    while (clear_y < box_max[1]) : (clear_y += 1) {
                        working.columns[clear_x][clear_y] &= ~z_mask;
                    }
                }

                try out_boxes.append(allocator, .{
                    .min = .{
                        _f32(box_min[0]) * inv_res,
                        _f32(box_min[1]) * inv_res,
                        _f32(box_min[2]) * inv_res,
                    },
                    .max = .{
                        _f32(box_max[0]) * inv_res,
                        _f32(box_max[1]) * inv_res,
                        _f32(box_max[2]) * inv_res,
                    },
                });
            }
        }
    }
}

/// Static material & gameplay properties of one registered block type.
pub const BlockSpec = struct {
    id: []const u8,
    rotation_kind: BlockRotationKind = .no_rotation,
    block_health: f32 = 1.0,
    block_resistance: f32 = 0.0,
    transparent: bool = false,
    collides: bool = true,
    replaceable: bool = false,
    degradable: bool = false,
    is_fluid: bool = false,
    emitted_light: u32 = 0,
    absorbed_light: u32 = 0xFFFFFF,
    friction: f32 = 20.0,
    bounciness: f32 = 0.0,
    density: f32 = 0.001225,
    terminal_velocity: f32 = 90.0,
    mobility: f32 = 1.0,
    /// Representative sRGB albedo used by early debug visualizers and biome maps.
    preview_color_rgba: [4]u8 = .{ 180, 180, 180, 255 },
};

/// Ore vein configuration stored inside `BlockRegistry` (zero module globals).
pub const OreSpec = struct {
    block_type: u16,
    veins_per_chunk: f32,
    vein_size_blocks: f32,
    density: f32,
    min_height: i32,
    max_height: i32,
    seed_hash: u64,
};

/// Canonical IDs resolved after calling `BlockRegistry.registerBuiltInBlocks`.
pub const BuiltInBlocks = struct {
    air: u16 = 0,
    stone: u16 = 0,
    dirt: u16 = 0,
    grass: u16 = 0,
    sand: u16 = 0,
    snow: u16 = 0,
    water: u16 = 0,
    oak_log: u16 = 0,
    oak_leaves: u16 = 0,
    oak_planks: u16 = 0,
    cobblestone: u16 = 0,
    glass: u16 = 0,
    oak_fence: u16 = 0,
    torch: u16 = 0,
    coal_ore: u16 = 0,
    iron_ore: u16 = 0,
    gold_ore: u16 = 0,
    bedrock: u16 = 0,
};

/// Explicit owner of all block specifications (replaces 35 module-level `[65536]` arrays in upstream Cubyz).
pub const BlockRegistry = struct {
    allocator: Allocator,
    specs: ArrayList(BlockSpec) = .empty,
    owned_ids: ArrayList([]u8) = .empty,
    name_to_id: StringHashMapUnmanaged(u16) = .empty,
    ores: ArrayList(OreSpec) = .empty,
    built_ins: BuiltInBlocks = .{},

    pub fn init(allocator: Allocator) BlockRegistry {
        return .{ .allocator = allocator };
    }

    pub fn initDefault(allocator: Allocator) Allocator.Error!BlockRegistry {
        var registry: BlockRegistry = .init(allocator);
        errdefer registry.deinit();
        try registry.registerBuiltInBlocks();
        return registry;
    }

    pub fn deinit(self: *BlockRegistry) void {
        for (self.owned_ids.items) |owned| {
            self.allocator.free(owned);
        }
        self.owned_ids.deinit(self.allocator);
        self.specs.deinit(self.allocator);
        self.name_to_id.deinit(self.allocator);
        self.ores.deinit(self.allocator);
    }

    pub fn registerBlock(self: *BlockRegistry, spec: BlockSpec) Allocator.Error!u16 {
        if (self.name_to_id.get(spec.id)) |existing_id| {
            return existing_id;
        }
        const block_id: u16 = @intCast(self.specs.items.len);
        const owned_id: []u8 = try self.allocator.dupe(u8, spec.id);
        errdefer self.allocator.free(owned_id);

        try self.owned_ids.append(self.allocator, owned_id);
        var stored_spec: BlockSpec = spec;
        stored_spec.id = owned_id;
        try self.specs.append(self.allocator, stored_spec);
        try self.name_to_id.put(self.allocator, owned_id, block_id);
        return block_id;
    }

    pub fn registerOre(self: *BlockRegistry, ore: OreSpec) Allocator.Error!void {
        try self.ores.append(self.allocator, ore);
    }

    pub fn findBlockByName(self: *const BlockRegistry, id_text: []const u8) ?u16 {
        return self.name_to_id.get(id_text);
    }

    pub fn blockSpec(self: *const BlockRegistry, block_type: u16) BlockSpec {
        const is_in_range: bool = block_type < self.specs.items.len;
        if (!is_in_range) {
            return .{
                .id = "cubyz:air",
                .transparent = true,
                .collides = false,
                .replaceable = true,
                .degradable = true,
                .absorbed_light = 0,
            };
        }
        return self.specs.items[block_type];
    }

    pub fn count(self: *const BlockRegistry) usize {
        return self.specs.items.len;
    }

    /// Populate Cubyz's canonical core block set (matching `assets/cubyz/blocks/*.zig.zon`).
    pub fn registerBuiltInBlocks(self: *BlockRegistry) Allocator.Error!void {
        self.built_ins.air = try self.registerBlock(.{
            .id = "cubyz:air",
            .transparent = true,
            .collides = false,
            .replaceable = true,
            .degradable = true,
            .absorbed_light = 0,
            .preview_color_rgba = .{ 0, 0, 0, 0 },
        });
        self.built_ins.stone = try self.registerBlock(.{
            .id = "cubyz:slate/smooth",
            .rotation_kind = .stairs,
            .block_health = 16.0,
            .block_resistance = 1.0,
            .preview_color_rgba = .{ 118, 122, 130, 255 },
        });
        self.built_ins.dirt = try self.registerBlock(.{
            .id = "cubyz:dirt",
            .rotation_kind = .stairs,
            .block_health = 6.5,
            .preview_color_rgba = .{ 132, 92, 58, 255 },
        });
        self.built_ins.grass = try self.registerBlock(.{
            .id = "cubyz:grass",
            .rotation_kind = .stairs,
            .block_health = 6.5,
            .preview_color_rgba = .{ 88, 152, 66, 255 },
        });
        self.built_ins.sand = try self.registerBlock(.{
            .id = "cubyz:sand",
            .rotation_kind = .stairs,
            .block_health = 5.0,
            .preview_color_rgba = .{ 218, 202, 146, 255 },
        });
        self.built_ins.snow = try self.registerBlock(.{
            .id = "cubyz:snow",
            .rotation_kind = .stairs,
            .block_health = 3.5,
            .friction = 8.0,
            .preview_color_rgba = .{ 238, 244, 250, 255 },
        });
        self.built_ins.water = try self.registerBlock(.{
            .id = "cubyz:water",
            .transparent = true,
            .collides = false,
            .replaceable = true,
            .degradable = true,
            .is_fluid = true,
            .absorbed_light = 0x090501,
            .density = 0.998,
            .terminal_velocity = 5.0,
            .mobility = 0.6,
            .preview_color_rgba = .{ 44, 118, 198, 180 },
        });
        self.built_ins.oak_log = try self.registerBlock(.{
            .id = "cubyz:oak_log",
            .rotation_kind = .log,
            .block_health = 12.0,
            .preview_color_rgba = .{ 112, 82, 48, 255 },
        });
        self.built_ins.oak_leaves = try self.registerBlock(.{
            .id = "cubyz:oak_leaves",
            .rotation_kind = .decayable,
            .block_health = 2.0,
            .transparent = true,
            .degradable = true,
            .absorbed_light = 0x101010,
            .preview_color_rgba = .{ 64, 128, 54, 235 },
        });
        self.built_ins.oak_planks = try self.registerBlock(.{
            .id = "cubyz:oak_planks",
            .rotation_kind = .stairs,
            .block_health = 10.0,
            .preview_color_rgba = .{ 176, 134, 84, 255 },
        });
        self.built_ins.cobblestone = try self.registerBlock(.{
            .id = "cubyz:cobblestone",
            .rotation_kind = .stairs,
            .block_health = 18.0,
            .block_resistance = 1.0,
            .preview_color_rgba = .{ 132, 132, 136, 255 },
        });
        self.built_ins.glass = try self.registerBlock(.{
            .id = "cubyz:glass",
            .transparent = true,
            .block_health = 3.0,
            .absorbed_light = 0x040404,
            .preview_color_rgba = .{ 200, 232, 244, 96 },
        });
        self.built_ins.oak_fence = try self.registerBlock(.{
            .id = "cubyz:oak_fence",
            .rotation_kind = .fence,
            .transparent = true,
            .block_health = 8.0,
            .preview_color_rgba = .{ 160, 122, 74, 255 },
        });
        self.built_ins.torch = try self.registerBlock(.{
            .id = "cubyz:torch",
            .rotation_kind = .torch,
            .transparent = true,
            .collides = false,
            .emitted_light = 0xFFF2D4,
            .absorbed_light = 0,
            .preview_color_rgba = .{ 255, 220, 120, 255 },
        });
        self.built_ins.coal_ore = try self.registerBlock(.{
            .id = "cubyz:coal_ore",
            .rotation_kind = .ore,
            .block_health = 16.0,
            .block_resistance = 1.0,
            .preview_color_rgba = .{ 52, 54, 58, 255 },
        });
        self.built_ins.iron_ore = try self.registerBlock(.{
            .id = "cubyz:iron_ore",
            .rotation_kind = .ore,
            .block_health = 22.0,
            .block_resistance = 2.0,
            .preview_color_rgba = .{ 168, 146, 130, 255 },
        });
        self.built_ins.gold_ore = try self.registerBlock(.{
            .id = "cubyz:gold_ore",
            .rotation_kind = .ore,
            .block_health = 24.0,
            .block_resistance = 3.0,
            .preview_color_rgba = .{ 226, 194, 72, 255 },
        });
        self.built_ins.bedrock = try self.registerBlock(.{
            .id = "cubyz:bedrock",
            .block_health = 999_999.0,
            .block_resistance = 999_999.0,
            .preview_color_rgba = .{ 36, 36, 40, 255 },
        });

        try self.registerOre(.{
            .block_type = self.built_ins.coal_ore,
            .veins_per_chunk = 5.0,
            .vein_size_blocks = 12.0,
            .density = 0.55,
            .min_height = -512,
            .max_height = 256,
            .seed_hash = std.hash.Wyhash.hash(0, "cubyz:coal_ore"),
        });
        try self.registerOre(.{
            .block_type = self.built_ins.iron_ore,
            .veins_per_chunk = 3.5,
            .vein_size_blocks = 9.0,
            .density = 0.50,
            .min_height = -512,
            .max_height = 64,
            .seed_hash = std.hash.Wyhash.hash(0, "cubyz:iron_ore"),
        });
        try self.registerOre(.{
            .block_type = self.built_ins.gold_ore,
            .veins_per_chunk = 1.5,
            .vein_size_blocks = 7.0,
            .density = 0.45,
            .min_height = -512,
            .max_height = -16,
            .seed_hash = std.hash.Wyhash.hash(0, "cubyz:gold_ore"),
        });
    }
};

/// Update neighbor-dependent block metadata (e.g., fences connecting to adjacent solid blocks or fences).
/// Returns true if `in_out_block.data` changed.
pub fn updateBlockFromNeighbor(
    registry: *const BlockRegistry,
    in_out_block: *Block,
    neighbor_dir: Neighbor,
    neighbor_block: Block,
) bool {
    const spec: BlockSpec = registry.blockSpec(in_out_block.typ);
    if (!spec.rotation_kind.dependsOnNeighbors()) {
        return false;
    }
    const neighbor_spec: BlockSpec = registry.blockSpec(neighbor_block.typ);
    const should_connect: bool = !neighbor_spec.replaceable and
        !neighbor_spec.transparent and
        neighbor_spec.collides;

    switch (spec.rotation_kind) {
        .fence => {
            var connections: FenceConnections = @bitCast(@as(u4, @truncate(in_out_block.data)));
            const old_bits: u4 = @bitCast(connections);
            switch (neighbor_dir) {
                .neg_x => connections.neg_x = should_connect,
                .pos_x => connections.pos_x = should_connect,
                .neg_y => connections.neg_y = should_connect,
                .pos_y => connections.pos_y = should_connect,
                .up, .down => return false,
            }
            const new_bits: u4 = @bitCast(connections);
            if (new_bits == old_bits) {
                return false;
            }
            in_out_block.data = new_bits;
            return true;
        },
        .branch => {
            var mask: SixWayMask = @bitCast(@as(u6, @truncate(in_out_block.data)));
            const old_bits: u6 = @bitCast(mask);
            const connect_branch: bool = should_connect or neighbor_block.typ == in_out_block.typ;
            switch (neighbor_dir) {
                .up => mask.up = connect_branch,
                .down => mask.down = connect_branch,
                .pos_x => mask.pos_x = connect_branch,
                .neg_x => mask.neg_x = connect_branch,
                .pos_y => mask.pos_y = connect_branch,
                .neg_y => mask.neg_y = connect_branch,
            }
            const new_bits: u6 = @bitCast(mask);
            if (new_bits == old_bits) {
                return false;
            }
            in_out_block.data = new_bits;
            return true;
        },
        else => return false,
    }
}

/// Build the exact collision boxes for a block (supports full cubes, chiseled stairs, fences, and empty air).
pub fn blockCollisionBoxes(
    registry: *const BlockRegistry,
    block: Block,
    allocator: Allocator,
    out_boxes: *ArrayList(CollisionBox),
) Allocator.Error!void {
    const spec: BlockSpec = registry.blockSpec(block.typ);
    if (!spec.collides or block.isAir()) {
        return;
    }
    switch (spec.rotation_kind) {
        .stairs => {
            const stair_bits: u8 = @truncate(block.data);
            if (stair_bits == 0) {
                try out_boxes.append(allocator, .{ .min = .{ 0, 0, 0 }, .max = .{ 1, 1, 1 } });
                return;
            }
            var grid: CollisionGrid16 = .{};
            var ox: u2 = 0;
            while (ox < 2) : (ox += 1) {
                var oy: u2 = 0;
                while (oy < 2) : (oy += 1) {
                    var oz: u2 = 0;
                    while (oz < 2) : (oz += 1) {
                        const bit: u8 = stairSubBlockBit(@intCast(ox), @intCast(oy), @intCast(oz));
                        const octant_is_solid: bool = (stair_bits & bit) == 0;
                        if (octant_is_solid) {
                            const x0: usize = @as(usize, ox) * 8;
                            const y0: usize = @as(usize, oy) * 8;
                            const z0: usize = @as(usize, oz) * 8;
                            grid.setFilledBox(.{ x0, y0, z0 }, .{ x0 + 8, y0 + 8, z0 + 8 });
                        }
                    }
                }
            }
            try greedyMergeCollisionGrid(&grid, allocator, out_boxes);
        },
        .fence => {
            const conn: FenceConnections = @bitCast(@as(u4, @truncate(block.data)));
            var grid: CollisionGrid16 = .{};
            // Center fence post: 4/16 wide centered at [6..10, 6..10, 0..16].
            grid.setFilledBox(.{ 6, 6, 0 }, .{ 10, 10, 16 });
            if (conn.neg_x) {
                grid.setFilledBox(.{ 0, 7, 3 }, .{ 6, 9, 14 });
            }
            if (conn.pos_x) {
                grid.setFilledBox(.{ 10, 7, 3 }, .{ 16, 9, 14 });
            }
            if (conn.neg_y) {
                grid.setFilledBox(.{ 7, 0, 3 }, .{ 9, 6, 14 });
            }
            if (conn.pos_y) {
                grid.setFilledBox(.{ 7, 10, 3 }, .{ 9, 16, 14 });
            }
            try greedyMergeCollisionGrid(&grid, allocator, out_boxes);
        },
        else => {
            try out_boxes.append(allocator, .{ .min = .{ 0, 0, 0 }, .max = .{ 1, 1, 1 } });
        },
    }
}

/// World-space origin and LOD scale of one 32x32x32 chunk.
pub const ChunkPosition = struct {
    world_x: i32,
    world_y: i32,
    world_z: i32,
    voxel_size: u31 = 1,

    pub fn fromWorldPos(world_pos: [3]i32, lod: LodLevel) ChunkPosition {
        return .{
            .world_x = lod.alignWorldCoord(world_pos[0]),
            .world_y = lod.alignWorldCoord(world_pos[1]),
            .world_z = lod.alignWorldCoord(world_pos[2]),
            .voxel_size = lod.voxelSize(),
        };
    }

    pub fn chunkWidthBlocks(self: ChunkPosition) u31 {
        return self.voxel_size * chunk_size;
    }

    pub fn hashCode(self: ChunkPosition) u64 {
        var bytes: [16]u8 = undefined;
        writeInt(i32, bytes[0..4], self.world_x, .little);
        writeInt(i32, bytes[4..8], self.world_y, .little);
        writeInt(i32, bytes[8..12], self.world_z, .little);
        writeInt(u32, bytes[12..16], self.voxel_size, .little);
        return std.hash.Wyhash.hash(0x9E3779B97F4A7C15, &bytes);
    }

    pub fn eqlPos(self: ChunkPosition, other: ChunkPosition) bool {
        return self.world_x == other.world_x and
            self.world_y == other.world_y and
            self.world_z == other.world_z and
            self.voxel_size == other.voxel_size;
    }

    pub const HashContext = struct {
        pub fn hash(_: HashContext, pos: ChunkPosition) u64 {
            return pos.hashCode();
        }
        pub fn eql(_: HashContext, a: ChunkPosition, b: ChunkPosition) bool {
            return a.eqlPos(b);
        }
    };
};

/// 15-bit local coordinate inside a 32x32x32 chunk (`z` fastest for cache-friendly vertical columns).
pub const LocalBlockPos = bitpack struct(u15) {
    z: u5,
    y: u5,
    x: u5,

    pub fn init(x: u5, y: u5, z: u5) LocalBlockPos {
        return .{ .x = x, .y = y, .z = z };
    }

    pub fn fromWorldCoords(world_x: i32, world_y: i32, world_z: i32) LocalBlockPos {
        return .{
            .x = @intCast(world_x & chunk_mask),
            .y = @intCast(world_y & chunk_mask),
            .z = @intCast(world_z & chunk_mask),
        };
    }

    pub fn toIndex(self: LocalBlockPos) u15 {
        return @bitCast(self);
    }

    pub fn fromIndex(index: u15) LocalBlockPos {
        return @bitCast(index);
    }

    pub const NeighborStep = struct {
        pos: LocalBlockPos,
        crossed_chunk_border: bool,
    };

    pub fn neighbor(self: LocalBlockPos, dir: Neighbor) NeighborStep {
        return switch (dir) {
            .up => .{ .pos = LocalBlockPos.init(self.x, self.y, self.z +% 1), .crossed_chunk_border = self.z == 31 },
            .down => .{ .pos = LocalBlockPos.init(self.x, self.y, self.z -% 1), .crossed_chunk_border = self.z == 0 },
            .pos_x => .{ .pos = LocalBlockPos.init(self.x +% 1, self.y, self.z), .crossed_chunk_border = self.x == 31 },
            .neg_x => .{ .pos = LocalBlockPos.init(self.x -% 1, self.y, self.z), .crossed_chunk_border = self.x == 0 },
            .pos_y => .{ .pos = LocalBlockPos.init(self.x, self.y +% 1, self.z), .crossed_chunk_border = self.y == 31 },
            .neg_y => .{ .pos = LocalBlockPos.init(self.x, self.y -% 1, self.z), .crossed_chunk_border = self.y == 0 },
        };
    }
};

/// Bit-width tiers for `PaletteVoxelGrid` (powers of two so indices never straddle a u64 word!).
///   - `0` bits: uniform chunk (1 block type across all 32,768 voxels) -> **0 bytes** index array!
///   - `1` bit:  up to 2 block types    -> 4 KiB
///   - `2` bits: up to 4 block types    -> 8 KiB
///   - `4` bits: up to 16 block types   -> 16 KiB
///   - `8` bits: up to 256 block types  -> 32 KiB
///   - `16` bits: up to 65,536 entries  -> 64 KiB (half the 128 KiB of uncompressed `Block` arrays)
pub const PaletteBitWidth = enum(u5) {
    bits_0 = 0,
    bits_1 = 1,
    bits_2 = 2,
    bits_4 = 4,
    bits_8 = 8,
    bits_16 = 16,

    pub fn fromPaletteCount(entry_count: usize) PaletteBitWidth {
        if (entry_count <= 1) {
            return .bits_0;
        }
        if (entry_count <= 2) {
            return .bits_1;
        }
        if (entry_count <= 4) {
            return .bits_2;
        }
        if (entry_count <= 16) {
            return .bits_4;
        }
        if (entry_count <= 256) {
            return .bits_8;
        }
        return .bits_16;
    }

    pub fn maxEntries(self: PaletteBitWidth) usize {
        return @as(usize, 1) << @backingInt(self);
    }

    pub fn wordCount(self: PaletteBitWidth) usize {
        const bits: usize = @backingInt(self);
        if (bits == 0) {
            return 0;
        }
        return (chunk_volume * bits) / 64;
    }
};

pub const VoxelSerializeError = error{
    OutOfMemory,
    CompressionFailed,
    CorruptChunkData,
};

/// Compress `input` with pure-Zig raw DEFLATE (`std.compress.flate`).
pub fn deflateBytes(allocator: Allocator, input: []const u8) VoxelSerializeError![]u8 {
    var out_writer: Io.Writer.Allocating = Io.Writer.Allocating.initCapacity(allocator, 256) catch {
        return error.OutOfMemory;
    };
    errdefer out_writer.deinit();

    const window_buf: []u8 = try allocator.alloc(u8, std.compress.flate.max_window_len);
    defer allocator.free(window_buf);

    var compressor: Compress = Compress.init(&out_writer.writer, window_buf, .raw, .default) catch {
        return error.CompressionFailed;
    };
    compressor.writer.writeAll(input) catch return error.CompressionFailed;
    compressor.finish() catch return error.CompressionFailed;
    out_writer.writer.flush() catch return error.CompressionFailed;

    const owned: []u8 = try allocator.dupe(u8, out_writer.written());
    out_writer.deinit();
    return owned;
}

/// Decompress a pure-Zig raw DEFLATE buffer into an owned slice.
pub fn inflateBytes(allocator: Allocator, compressed: []const u8) VoxelSerializeError![]u8 {
    var reader: Io.Reader = .fixed(compressed);
    const window_buf: []u8 = try allocator.alloc(u8, std.compress.flate.max_window_len);
    defer allocator.free(window_buf);

    var decompressor: Decompress = .init(&reader, .raw, window_buf);
    var out_writer: Io.Writer.Allocating = Io.Writer.Allocating.initCapacity(allocator, 256) catch {
        return error.OutOfMemory;
    };
    errdefer out_writer.deinit();

    _ = decompressor.reader.streamRemaining(&out_writer.writer) catch return error.CorruptChunkData;
    const owned: []u8 = try allocator.dupe(u8, out_writer.written());
    out_writer.deinit();
    return owned;
}

/// Zero-global palette-compressed storage for a 32x32x32 voxel chunk.
/// Tracks per-entry voxel occupancy so `optimizePalette` can reclaim dead palette slots and
/// shrink memory (all the way down to 0 index bytes for uniform air/stone chunks).
pub const PaletteVoxelGrid = struct {
    bit_width: PaletteBitWidth = .bits_0,
    /// Packed palette indices (empty when `bit_width == .bits_0`).
    packed_words: []u64 = &.{},
    /// Active palette mapping small palette index -> full 32-bit `Block`.
    palette_blocks: ArrayList(Block) = .empty,
    /// Exact number of voxels referencing each palette slot (sums to `chunk_volume`).
    palette_occupancy: ArrayList(u32) = .empty,

    pub const SerializeError = VoxelSerializeError;

    pub fn initUniform(allocator: Allocator, uniform_block: Block) Allocator.Error!PaletteVoxelGrid {
        var grid: PaletteVoxelGrid = .{};
        errdefer grid.deinit(allocator);
        try grid.palette_blocks.append(allocator, uniform_block);
        try grid.palette_occupancy.append(allocator, @intCast(chunk_volume));
        return grid;
    }

    pub fn deinit(self: *PaletteVoxelGrid, allocator: Allocator) void {
        if (self.packed_words.len > 0) {
            allocator.free(self.packed_words);
        }
        self.palette_blocks.deinit(allocator);
        self.palette_occupancy.deinit(allocator);
        self.* = .{};
    }

    pub fn fillUniform(
        self: *PaletteVoxelGrid,
        allocator: Allocator,
        uniform_block: Block,
    ) Allocator.Error!void {
        if (self.packed_words.len > 0) {
            allocator.free(self.packed_words);
            self.packed_words = &.{};
        }
        self.bit_width = .bits_0;
        self.palette_blocks.clearRetainingCapacity();
        self.palette_occupancy.clearRetainingCapacity();
        try self.palette_blocks.append(allocator, uniform_block);
        try self.palette_occupancy.append(allocator, @intCast(chunk_volume));
    }

    pub fn isUniform(self: *const PaletteVoxelGrid) bool {
        return self.bit_width == .bits_0;
    }

    pub fn memoryUsageBytes(self: *const PaletteVoxelGrid) usize {
        return self.packed_words.len * @sizeOf(u64) +
            self.palette_blocks.items.len * @sizeOf(Block) +
            self.palette_occupancy.items.len * @sizeOf(u32);
    }

    fn readPackedIndex(
        words: []const u64,
        bit_width: PaletteBitWidth,
        voxel_index: usize,
    ) u16 {
        const bits: u6 = @backingInt(bit_width);
        if (bits == 0) {
            return 0;
        }
        const entries_per_word: usize = @as(usize, 64) / @as(usize, bits);
        const word_index: usize = voxel_index / entries_per_word;
        const bit_offset: u6 = @intCast((voxel_index % entries_per_word) * @as(usize, bits));
        const mask: u64 = (@as(u64, 1) << bits) - 1;
        return @intCast((words[word_index] >> bit_offset) & mask);
    }

    fn writePackedIndex(
        words: []u64,
        bit_width: PaletteBitWidth,
        voxel_index: usize,
        palette_index: u16,
    ) void {
        const bits: u6 = @backingInt(bit_width);
        if (bits == 0) {
            return;
        }
        const entries_per_word: usize = @as(usize, 64) / @as(usize, bits);
        const word_index: usize = voxel_index / entries_per_word;
        const bit_offset: u6 = @intCast((voxel_index % entries_per_word) * @as(usize, bits));
        const mask: u64 = (@as(u64, 1) << bits) - 1;
        const cleared: u64 = words[word_index] & ~(mask << bit_offset);
        words[word_index] = cleared | (@as(u64, palette_index) << bit_offset);
    }

    pub fn getBlock(self: *const PaletteVoxelGrid, local_pos: LocalBlockPos) Block {
        if (self.palette_blocks.items.len == 0) {
            return Block.air;
        }
        const palette_index: u16 = readPackedIndex(self.packed_words, self.bit_width, local_pos.toIndex());
        return self.palette_blocks.items[palette_index];
    }

    fn repackBitWidth(
        self: *PaletteVoxelGrid,
        allocator: Allocator,
        target_width: PaletteBitWidth,
    ) Allocator.Error!void {
        if (target_width == self.bit_width) {
            return;
        }
        const new_word_count: usize = target_width.wordCount();
        const new_words: []u64 = if (new_word_count > 0) try allocator.alloc(u64, new_word_count) else &.{};
        if (new_word_count > 0) {
            @memset(new_words, 0);
            if (self.bit_width != .bits_0) {
                var voxel_index: usize = 0;
                while (voxel_index < chunk_volume) : (voxel_index += 1) {
                    const idx: u16 = readPackedIndex(self.packed_words, self.bit_width, voxel_index);
                    writePackedIndex(new_words, target_width, voxel_index, idx);
                }
            }
        }
        if (self.packed_words.len > 0) {
            allocator.free(self.packed_words);
        }
        self.packed_words = new_words;
        self.bit_width = target_width;
    }

    fn findOrInsertPaletteSlot(
        self: *PaletteVoxelGrid,
        allocator: Allocator,
        block: Block,
    ) Allocator.Error!u16 {
        var free_slot: ?u16 = null;
        for (self.palette_blocks.items, self.palette_occupancy.items, 0..) |existing, occupancy, slot_index| {
            if (existing == block) {
                return @intCast(slot_index);
            }
            if (occupancy == 0 and free_slot == null) {
                free_slot = @intCast(slot_index);
            }
        }
        if (free_slot) |reused_index| {
            self.palette_blocks.items[reused_index] = block;
            return reused_index;
        }
        const new_index: usize = self.palette_blocks.items.len;
        const required_width: PaletteBitWidth = .fromPaletteCount(new_index + 1);
        if (@backingInt(required_width) > @backingInt(self.bit_width)) {
            try self.repackBitWidth(allocator, required_width);
        }
        try self.palette_blocks.append(allocator, block);
        try self.palette_occupancy.append(allocator, 0);
        return @intCast(new_index);
    }

    pub fn setBlock(
        self: *PaletteVoxelGrid,
        allocator: Allocator,
        local_pos: LocalBlockPos,
        new_block: Block,
    ) Allocator.Error!void {
        const voxel_index: usize = local_pos.toIndex();
        const old_palette_index: u16 = readPackedIndex(self.packed_words, self.bit_width, voxel_index);
        const old_block: Block = self.palette_blocks.items[old_palette_index];
        if (old_block == new_block) {
            return;
        }

        const new_palette_index: u16 = try self.findOrInsertPaletteSlot(allocator, new_block);
        self.palette_occupancy.items[old_palette_index] -= 1;
        self.palette_occupancy.items[new_palette_index] += 1;
        writePackedIndex(self.packed_words, self.bit_width, voxel_index, new_palette_index);
    }

    /// Remove zero-occupancy palette entries and shrink `bit_width` to the tightest tier (including
    /// collapsing completely back to 0 bits when only one block type remains).
    pub fn optimizePalette(self: *PaletteVoxelGrid, allocator: Allocator) Allocator.Error!void {
        var active_count: usize = 0;
        var single_active_block: Block = Block.air;
        for (self.palette_blocks.items, self.palette_occupancy.items) |block, occupancy| {
            if (occupancy > 0) {
                active_count += 1;
                single_active_block = block;
            }
        }
        if (active_count <= 1) {
            try self.fillUniform(allocator, single_active_block);
            return;
        }

        const target_width: PaletteBitWidth = .fromPaletteCount(active_count);
        const old_palette_len: usize = self.palette_blocks.items.len;
        const already_optimal: bool = active_count == old_palette_len and target_width == self.bit_width;
        if (already_optimal) {
            return;
        }

        const old_to_new_palette: []u16 = try allocator.alloc(u16, old_palette_len);
        defer allocator.free(old_to_new_palette);

        var new_palette: ArrayList(Block) = .empty;
        errdefer new_palette.deinit(allocator);
        var new_occupancy: ArrayList(u32) = .empty;
        errdefer new_occupancy.deinit(allocator);

        for (self.palette_blocks.items, self.palette_occupancy.items, 0..) |block, occupancy, old_idx| {
            if (occupancy > 0) {
                old_to_new_palette[old_idx] = @intCast(new_palette.items.len);
                try new_palette.append(allocator, block);
                try new_occupancy.append(allocator, occupancy);
            } else {
                old_to_new_palette[old_idx] = 0;
            }
        }

        const new_word_count: usize = target_width.wordCount();
        const new_words: []u64 = try allocator.alloc(u64, new_word_count);
        @memset(new_words, 0);

        var voxel_index: usize = 0;
        while (voxel_index < chunk_volume) : (voxel_index += 1) {
            const old_idx: u16 = readPackedIndex(self.packed_words, self.bit_width, voxel_index);
            writePackedIndex(new_words, target_width, voxel_index, old_to_new_palette[old_idx]);
        }

        if (self.packed_words.len > 0) {
            allocator.free(self.packed_words);
        }
        self.palette_blocks.deinit(allocator);
        self.palette_occupancy.deinit(allocator);

        self.packed_words = new_words;
        self.palette_blocks = new_palette;
        self.palette_occupancy = new_occupancy;
        self.bit_width = target_width;
    }

    /// Serialize this palette-compressed grid to a pure-Zig DEFLATE byte stream:
    ///   [u8 version=1][u8 bit_width][u16le palette_count][palette_count * u32le blocks][packed u64le words]
    pub fn serializeCompressed(self: *const PaletteVoxelGrid, allocator: Allocator) SerializeError![]u8 {
        const palette_len: usize = self.palette_blocks.items.len;
        const word_bytes: usize = self.packed_words.len * @sizeOf(u64);
        const raw_len: usize = 4 + palette_len * 4 + word_bytes;
        const raw: []u8 = try allocator.alloc(u8, raw_len);
        defer allocator.free(raw);

        raw[0] = 1; // format version
        raw[1] = @backingInt(self.bit_width);
        writeInt(u16, raw[2..4], @intCast(palette_len), .little);

        var cursor: usize = 4;
        for (self.palette_blocks.items) |block| {
            writeInt(u32, raw[cursor..][0..4], block.toU32(), .little);
            cursor += 4;
        }
        for (self.packed_words) |word| {
            writeInt(u64, raw[cursor..][0..8], word, .little);
            cursor += 8;
        }

        return deflateBytes(allocator, raw);
    }

    /// Decode a chunk previously produced by `serializeCompressed` and reconstruct exact occupancies.
    pub fn deserializeCompressed(allocator: Allocator, compressed: []const u8) SerializeError!PaletteVoxelGrid {
        const raw: []u8 = try inflateBytes(allocator, compressed);
        defer allocator.free(raw);

        if (raw.len < 4 or raw[0] != 1) {
            return error.CorruptChunkData;
        }
        const bit_width: PaletteBitWidth = switch (raw[1]) {
            0 => .bits_0,
            1 => .bits_1,
            2 => .bits_2,
            4 => .bits_4,
            8 => .bits_8,
            16 => .bits_16,
            else => return error.CorruptChunkData,
        };
        const palette_len: usize = readInt(u16, raw[2..4], .little);
        if (palette_len == 0 or palette_len > bit_width.maxEntries()) {
            return error.CorruptChunkData;
        }
        const expected_words: usize = bit_width.wordCount();
        const expected_len: usize = 4 + palette_len * 4 + expected_words * 8;
        if (raw.len != expected_len) {
            return error.CorruptChunkData;
        }

        var grid: PaletteVoxelGrid = .{ .bit_width = bit_width };
        errdefer grid.deinit(allocator);

        try grid.palette_blocks.ensureTotalCapacity(allocator, palette_len);
        try grid.palette_occupancy.ensureTotalCapacity(allocator, palette_len);
        var cursor: usize = 4;
        var p: usize = 0;
        while (p < palette_len) : (p += 1) {
            const block: Block = .fromU32(readInt(u32, raw[cursor..][0..4], .little));
            grid.palette_blocks.appendAssumeCapacity(block);
            grid.palette_occupancy.appendAssumeCapacity(0);
            cursor += 4;
        }

        if (expected_words > 0) {
            grid.packed_words = try allocator.alloc(u64, expected_words);
            for (grid.packed_words) |*word| {
                word.* = readInt(u64, raw[cursor..][0..8], .little);
                cursor += 8;
            }
            var voxel_index: usize = 0;
            while (voxel_index < chunk_volume) : (voxel_index += 1) {
                const idx: u16 = readPackedIndex(grid.packed_words, bit_width, voxel_index);
                if (idx >= palette_len) {
                    return error.CorruptChunkData;
                }
                grid.palette_occupancy.items[idx] += 1;
            }
        } else {
            grid.palette_occupancy.items[0] = @intCast(chunk_volume);
        }

        return grid;
    }
};

/// One 32x32x32 voxel chunk owned explicitly by a `ServerWorld` or `MeshStorage` (zero global pools).
pub const Chunk = struct {
    pos: ChunkPosition,
    voxels: PaletteVoxelGrid,
    is_generated: bool = false,
    is_modified: bool = false,

    pub fn init(allocator: Allocator, pos: ChunkPosition) Allocator.Error!Chunk {
        return .{
            .pos = pos,
            .voxels = try PaletteVoxelGrid.initUniform(allocator, Block.air),
        };
    }

    pub fn deinit(self: *Chunk, allocator: Allocator) void {
        self.voxels.deinit(allocator);
    }

    pub fn getBlock(self: *const Chunk, local_x: u5, local_y: u5, local_z: u5) Block {
        return self.voxels.getBlock(LocalBlockPos.init(local_x, local_y, local_z));
    }

    pub fn setBlock(
        self: *Chunk,
        allocator: Allocator,
        local_x: u5,
        local_y: u5,
        local_z: u5,
        block: Block,
    ) Allocator.Error!void {
        try self.voxels.setBlock(allocator, LocalBlockPos.init(local_x, local_y, local_z), block);
    }

    pub fn setColumnRange(
        self: *Chunk,
        allocator: Allocator,
        local_x: u5,
        local_y: u5,
        z_start_inclusive: u5,
        z_end_inclusive: u5,
        block: Block,
    ) Allocator.Error!void {
        var z: usize = z_start_inclusive;
        while (z <= z_end_inclusive) : (z += 1) {
            try self.voxels.setBlock(allocator, LocalBlockPos.init(local_x, local_y, @intCast(z)), block);
        }
    }
};

/// Portable 3D voxel structure template (trees, houses, WorldEdit selections) supporting Z-rotation
/// and pure-Zig DEFLATE serialization.
pub const Blueprint = struct {
    width_x: u32,
    depth_y: u32,
    height_z: u32,
    blocks: []Block,

    pub fn initEmpty(
        allocator: Allocator,
        width_x: u32,
        depth_y: u32,
        height_z: u32,
    ) Allocator.Error!Blueprint {
        const total: usize = @as(usize, width_x) * @as(usize, depth_y) * @as(usize, height_z);
        const blocks: []Block = try allocator.alloc(Block, total);
        @memset(blocks, Block.air);
        return .{
            .width_x = width_x,
            .depth_y = depth_y,
            .height_z = height_z,
            .blocks = blocks,
        };
    }

    pub fn deinit(self: *Blueprint, allocator: Allocator) void {
        allocator.free(self.blocks);
        self.* = .{ .width_x = 0, .depth_y = 0, .height_z = 0, .blocks = &.{} };
    }

    pub fn indexOf(self: *const Blueprint, x: u32, y: u32, z: u32) usize {
        return (@as(usize, x) * @as(usize, self.depth_y) + @as(usize, y)) * @as(usize, self.height_z) + @as(usize, z);
    }

    pub fn get(self: *const Blueprint, x: u32, y: u32, z: u32) Block {
        return self.blocks[self.indexOf(x, y, z)];
    }

    pub fn set(
        self: *Blueprint,
        x: u32,
        y: u32,
        z: u32,
        block: Block,
    ) void {
        self.blocks[self.indexOf(x, y, z)] = block;
    }

    /// Rotate the entire blueprint counterclockwise around +Z, rotating each block's metadata too.
    pub fn rotateZ(
        self: *const Blueprint,
        allocator: Allocator,
        registry: *const BlockRegistry,
        angle: Degrees,
    ) Allocator.Error!Blueprint {
        const swap_xy: bool = angle == .deg_90 or angle == .deg_270;
        const dst_w: u32 = if (swap_xy) self.depth_y else self.width_x;
        const dst_d: u32 = if (swap_xy) self.width_x else self.depth_y;
        var rotated: Blueprint = try .initEmpty(allocator, dst_w, dst_d, self.height_z);

        var x: u32 = 0;
        while (x < self.width_x) : (x += 1) {
            var y: u32 = 0;
            while (y < self.depth_y) : (y += 1) {
                const dst_x: u32 = switch (angle) {
                    .deg_0 => x,
                    .deg_90 => dst_w - 1 - y,
                    .deg_180 => dst_w - 1 - x,
                    .deg_270 => y,
                };
                const dst_y: u32 = switch (angle) {
                    .deg_0 => y,
                    .deg_90 => x,
                    .deg_180 => dst_d - 1 - y,
                    .deg_270 => dst_d - 1 - x,
                };
                var z: u32 = 0;
                while (z < self.height_z) : (z += 1) {
                    var block: Block = self.get(x, y, z);
                    const kind: BlockRotationKind = registry.blockSpec(block.typ).rotation_kind;
                    block.data = rotateBlockDataZ(kind, block.data, angle);
                    rotated.set(dst_x, dst_y, z, block);
                }
            }
        }
        return rotated;
    }

    /// Paste non-air blocks of this blueprint into `out_chunk` at chunk-relative origin `origin`.
    pub fn pasteIntoChunk(
        self: *const Blueprint,
        allocator: Allocator,
        origin: [3]i32,
        out_chunk: *Chunk,
    ) Allocator.Error!void {
        var x: u32 = 0;
        while (x < self.width_x) : (x += 1) {
            const cx: i32 = origin[0] + _i32(x);
            if (cx < 0 or cx >= chunk_size) {
                continue;
            }
            var y: u32 = 0;
            while (y < self.depth_y) : (y += 1) {
                const cy: i32 = origin[1] + _i32(y);
                if (cy < 0 or cy >= chunk_size) {
                    continue;
                }
                var z: u32 = 0;
                while (z < self.height_z) : (z += 1) {
                    const cz: i32 = origin[2] + _i32(z);
                    if (cz < 0 or cz >= chunk_size) {
                        continue;
                    }
                    const block: Block = self.get(x, y, z);
                    if (!block.isAir()) {
                        try out_chunk.setBlock(allocator, @intCast(cx), @intCast(cy), @intCast(cz), block);
                    }
                }
            }
        }
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

test "PaletteVoxelGrid: uniform zero-byte storage, widening, optimization, and DEFLATE roundtrip" {
    var grid: PaletteVoxelGrid = try .initUniform(testing_allocator, Block.air);
    defer grid.deinit(testing_allocator);

    try expect(grid.isUniform());
    try expectEqual(@as(usize, 0), grid.packed_words.len);

    // Writing a second block widens to 1 bit/voxel (4 KiB).
    const stone: Block = .fromType(1);
    const dirt: Block = .fromType(2);
    const grass: Block = .fromType(3);
    const sand: Block = .fromType(4);
    const water: Block = .fromType(5);

    try grid.setBlock(testing_allocator, LocalBlockPos.init(1, 2, 3), stone);
    try expectEqual(PaletteBitWidth.bits_1, grid.bit_width);
    try expectEqual(stone, grid.getBlock(LocalBlockPos.init(1, 2, 3)));
    try expectEqual(Block.air, grid.getBlock(LocalBlockPos.init(0, 0, 0)));

    // Adding 3 more unique blocks widens 1 -> 2 -> 4 bits/voxel.
    try grid.setBlock(testing_allocator, LocalBlockPos.init(4, 5, 6), dirt);
    try grid.setBlock(testing_allocator, LocalBlockPos.init(7, 8, 9), grass);
    try expectEqual(PaletteBitWidth.bits_2, grid.bit_width);
    try grid.setBlock(testing_allocator, LocalBlockPos.init(10, 11, 12), sand);
    try grid.setBlock(testing_allocator, LocalBlockPos.init(13, 14, 15), water);
    try expectEqual(PaletteBitWidth.bits_4, grid.bit_width);

    // DEFLATE serialize -> deserialize preserves every voxel and occupancy count.
    const compressed: []u8 = try grid.serializeCompressed(testing_allocator);
    defer testing_allocator.free(compressed);
    try expect(compressed.len < 512);

    var restored: PaletteVoxelGrid = try .deserializeCompressed(testing_allocator, compressed);
    defer restored.deinit(testing_allocator);
    try expectEqual(stone, restored.getBlock(LocalBlockPos.init(1, 2, 3)));
    try expectEqual(dirt, restored.getBlock(LocalBlockPos.init(4, 5, 6)));
    try expectEqual(grass, restored.getBlock(LocalBlockPos.init(7, 8, 9)));
    try expectEqual(sand, restored.getBlock(LocalBlockPos.init(10, 11, 12)));
    try expectEqual(water, restored.getBlock(LocalBlockPos.init(13, 14, 15)));
    try expectEqual(Block.air, restored.getBlock(LocalBlockPos.init(31, 31, 31)));

    // Clearing all non-air blocks and optimizing shrinks back to 0 bits/voxel!
    try restored.setBlock(testing_allocator, LocalBlockPos.init(1, 2, 3), Block.air);
    try restored.setBlock(testing_allocator, LocalBlockPos.init(4, 5, 6), Block.air);
    try restored.setBlock(testing_allocator, LocalBlockPos.init(7, 8, 9), Block.air);
    try restored.setBlock(testing_allocator, LocalBlockPos.init(10, 11, 12), Block.air);
    try restored.setBlock(testing_allocator, LocalBlockPos.init(13, 14, 15), Block.air);
    try restored.optimizePalette(testing_allocator);
    try expect(restored.isUniform());
    try expectEqual(@as(usize, 0), restored.packed_words.len);
}

test "voxel rotations: four 90-degree Z turns return identity across all 14 modes" {
    const kinds = [_]BlockRotationKind{
        .no_rotation, .direction, .planar,  .log, .fence, .stairs,       .branch,
        .carpet,      .decayable, .hanging, .ore, .sign,  .texture_pile, .torch,
    };
    const sample_data = [_]u16{ 0, 1, 2, 3, 5, 9, 42 };
    for (kinds) |kind| {
        for (sample_data) |raw| {
            const valid_start: u16 = switch (kind) {
                .direction, .log => raw % 6,
                .planar, .sign => raw & 3,
                .fence => raw & 15,
                .branch, .carpet, .torch => raw & 63,
                .stairs => raw & 255,
                else => raw,
            };
            const once: u16 = rotateBlockDataZ(kind, valid_start, .deg_90);
            const twice: u16 = rotateBlockDataZ(kind, once, .deg_90);
            const thrice: u16 = rotateBlockDataZ(kind, twice, .deg_90);
            const full_circle: u16 = rotateBlockDataZ(kind, thrice, .deg_90);
            try expectEqual(valid_start, full_circle);
            try expectEqual(twice, rotateBlockDataZ(kind, valid_start, .deg_180));
            try expectEqual(thrice, rotateBlockDataZ(kind, valid_start, .deg_270));
        }
    }
}

test "greedyMergeCollisionGrid: chiseled stairs produce exactly two clean AABBs" {
    var registry: BlockRegistry = .init(testing_allocator);
    defer registry.deinit();
    try registry.registerBuiltInBlocks();

    // Carve top-front two octants (x=0, y=0..1, z=1) -> classic stair step!
    const carved_bits: u8 = stairSubBlockBit(0, 0, 1) | stairSubBlockBit(0, 1, 1);
    const stair_block: Block = .{ .typ = registry.built_ins.stone, .data = carved_bits };

    var boxes: ArrayList(CollisionBox) = .empty;
    defer boxes.deinit(testing_allocator);
    try blockCollisionBoxes(&registry, stair_block, testing_allocator, &boxes);

    // Lower step [0..0.5, 0..1, 0..0.5] + back full column [0.5..1, 0..1, 0..1] = exactly 2 boxes.
    try expectEqual(@as(usize, 2), boxes.items.len);
    var total_volume: f32 = 0.0;
    for (boxes.items) |box| {
        const dx: f32 = box.max[0] - box.min[0];
        const dy: f32 = box.max[1] - box.min[1];
        const dz: f32 = box.max[2] - box.min[2];
        total_volume += dx * dy * dz;
    }
    // 6 of 8 octants solid -> volume == 0.75.
    try expect(@abs(total_volume - 0.75) < 1e-5);
}

test "Blueprint: rotateZ and pasteIntoChunk preserve coordinates and fence connections" {
    var registry: BlockRegistry = .init(testing_allocator);
    defer registry.deinit();
    try registry.registerBuiltInBlocks();

    var bp: Blueprint = try .initEmpty(testing_allocator, 3, 1, 1);
    defer bp.deinit(testing_allocator);
    const fence_pos_x: Block = .{ .typ = registry.built_ins.oak_fence, .data = 0b0010 };
    bp.set(0, 0, 0, .fromType(registry.built_ins.oak_planks));
    bp.set(1, 0, 0, fence_pos_x);
    bp.set(2, 0, 0, .fromType(registry.built_ins.stone));

    var rotated: Blueprint = try bp.rotateZ(testing_allocator, &registry, .deg_90);
    defer rotated.deinit(testing_allocator);
    try expectEqual(@as(u32, 1), rotated.width_x);
    try expectEqual(@as(u32, 3), rotated.depth_y);

    // +X fence connection rotated 90 deg CCW becomes +Y connection (bit 3 = 0b1000).
    const rotated_fence: Block = rotated.get(0, 1, 0);
    try expectEqual(registry.built_ins.oak_fence, rotated_fence.typ);
    try expectEqual(@as(u16, 0b1000), rotated_fence.data);

    var chunk: Chunk = try .init(testing_allocator, .{ .world_x = 0, .world_y = 0, .world_z = 0 });
    defer chunk.deinit(testing_allocator);
    try rotated.pasteIntoChunk(testing_allocator, .{ 5, 5, 5 }, &chunk);
    try expectEqual(registry.built_ins.oak_planks, chunk.getBlock(5, 5, 5).typ);
    try expectEqual(rotated_fence, chunk.getBlock(5, 6, 5));
    try expectEqual(registry.built_ins.stone, chunk.getBlock(5, 7, 5).typ);
}
