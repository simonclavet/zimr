//! Cubyz Voxel Core (examples/cubyz/voxel.zig)
//!
//! Think of this file as the shared vocabulary every other Cubyz module speaks. Terrain
//! generation, lighting, meshing, physics, save files, worker kernels, and the network
//! protocol all import `voxel.zig` to agree on what a block is, how a 32x32x32 chunk is
//! addressed, how non-cube shapes collide, and how chunks compress onto disk or over the wire.
//!
//! Adapted from PixelGuys/Cubyz (`chunk.zig`, `blocks.zig`, `models.zig`, `rotation.zig`,
//! `blueprint.zig`, and all 14 `mods/cubyz/rotations/*.zig`), licensed under GNU GPLv3
//! (see `examples/cubyz/LICENSE`).
//!
//! What lives here (all explicit-state, zero mutable module globals):
//!   - 32-bit `Block` values (`typ: u16` + `data: u16`) and Z-up `Neighbor` / `LodLevel` math;
//!   - All 14 Cubyz `BlockRotationKind` modes in one flat `enum` + `switch` (no codegen, no vtables);
//!   - 16x16x16 sub-voxel collision rasterization + greedy 3D AABB merging (`greedyMergeCollisionGrid`);
//!   - `BlockRegistry`: explicit owner of block definitions and ore specs;
//!   - `PaletteVoxelGrid`: bit-packed 32^3 storage at 0/1/2/4/8/16 bits per voxel + pure-Zig DEFLATE;
//!   - `Chunk` and `Blueprint` (portable structures with Z-rotation and chunk pasting).

const std = @import("std");
const builtin = @import("builtin");
const zm = @import("zm");
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _i32 = zm._i32;

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Io = std.Io;
const Compress = std.compress.flate.Compress;
const Decompress = std.compress.flate.Decompress;
const eql = std.mem.eql;
const readInt = std.mem.readInt;
const writeInt = std.mem.writeInt;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

/// How many blocks stand side by side along a meter. All that moves has its place, size and speed in meters, and the
/// blocks are counted from the same corner of the world: block `n` of a row reaches from `n / 3` m to `(n + 1) / 3` m.
pub const blocks_per_m: comptime_int = 3;
/// A block's side, in meters.
pub const block_m: f32 = 1.0 / @as(f32, blocks_per_m);

/// The block that holds `place_m`, a place in meters from the world's corner.
pub fn blockAt(place_m: [3]f64) [3]i32 {
    return .{
        @floor(place_m[0] * blocks_per_m),
        @floor(place_m[1] * blocks_per_m),
        @floor(place_m[2] * blocks_per_m),
    };
}

/// The least corner of `block`, in meters from the world's corner.
pub fn cornerOf(block: [3]i32) [3]f64 {
    return .{
        _f64(block[0]) / blocks_per_m,
        _f64(block[1]) / blocks_per_m,
        _f64(block[2]) / blocks_per_m,
    };
}

/// The middle of `block`, in meters from the world's corner.
pub fn middleOf(block: [3]i32) [3]f64 {
    return .{
        (_f64(block[0]) + 0.5) / blocks_per_m,
        (_f64(block[1]) + 0.5) / blocks_per_m,
        (_f64(block[2]) + 0.5) / blocks_per_m,
    };
}

/// The height of the lower side of a layer of blocks, in meters.
pub fn heightOf(layer: i32) f64 {
    return _f64(layer) / blocks_per_m;
}

/// Where something stands that stands in `block`: the middle of its lower side, in meters from the world's corner.
pub fn floorOf(block: [3]i32) [3]f64 {
    const middle: [3]f64 = middleOf(block);
    return .{ middle[0], middle[1], heightOf(block[2]) };
}

/// The block that holds `local_m`, a place in meters from `origin_m`: the whole meter the physics and the GPU count
/// from, so that their numbers stay small far from the world's corner.
pub fn blockAtLocal(origin_m: [3]i32, local_m: Vec3) [3]i32 {
    const from_origin: [3]i32 = .{
        @floor(local_m[0] * blocks_per_m),
        @floor(local_m[1] * blocks_per_m),
        @floor(local_m[2] * blocks_per_m),
    };
    return .{
        origin_m[0] * blocks_per_m + from_origin[0],
        origin_m[1] * blocks_per_m + from_origin[1],
        origin_m[2] * blocks_per_m + from_origin[2],
    };
}

/// The least corner of `block`, in meters from `origin_m`.
pub fn localCornerOf(origin_m: [3]i32, block: [3]i32) Vec3 {
    return .{
        _f32(block[0] - origin_m[0] * blocks_per_m) / blocks_per_m,
        _f32(block[1] - origin_m[1] * blocks_per_m) / blocks_per_m,
        _f32(block[2] - origin_m[2] * blocks_per_m) / blocks_per_m,
    };
}

/// The middle of `block`, in meters from `origin_m`.
pub fn localMiddleOf(origin_m: [3]i32, block: [3]i32) Vec3 {
    return .{
        (_f32(block[0] - origin_m[0] * blocks_per_m) + 0.5) / blocks_per_m,
        (_f32(block[1] - origin_m[1] * blocks_per_m) + 0.5) / blocks_per_m,
        (_f32(block[2] - origin_m[2] * blocks_per_m) + 0.5) / blocks_per_m,
    };
}

/// A box of whole blocks: along each axis all from `low` to `high`, both among them.
pub const BlockBox = struct {
    low: [3]i32,
    high: [3]i32,

    /// `middle_block` alone, or with `reach` more blocks to every side.
    pub fn around(middle_block: [3]i32, reach: i32) BlockBox {
        var box: BlockBox = undefined;
        for (middle_block, &box.low, &box.high) |at, *low, *high| {
            low.* = at - reach;
            high.* = at + reach;
        }
        return box;
    }

    pub fn holds(self: BlockBox, block: [3]i32) bool {
        for (block, self.low, self.high) |at, low, high| {
            if (at < low or at > high) {
                return false;
            }
        }
        return true;
    }

    /// Whether the two have a block in common.
    pub fn meets(self: BlockBox, other: BlockBox) bool {
        for (0..3) |axis| {
            if (self.high[axis] < other.low[axis] or other.high[axis] < self.low[axis]) {
                return false;
            }
        }
        return true;
    }

    /// The middle of it, in meters from the world's corner.
    pub fn middle(self: BlockBox) [3]f64 {
        const low: [3]f64 = middleOf(self.low);
        const high: [3]f64 = middleOf(self.high);
        return .{ (low[0] + high[0]) / 2.0, (low[1] + high[1]) / 2.0, (low[2] + high[2]) / 2.0 };
    }
};

/// Every chunk is 32 x 32 x 32 voxels (2^5 along each axis, 32,768 total voxels).
/// Power-of-two dimensions let chunk addressing and local coordinate masking stay pure bit ops.
pub const chunk_shift: u5 = 5;
pub const chunk_size: u31 = 1 << chunk_shift;
pub const chunk_volume: usize = 1 << (3 * @as(usize, chunk_shift));
pub const chunk_mask: i32 = chunk_size - 1;

/// Sub-voxel resolution used when rasterizing custom shapes (like chiseled stairs) into AABBs.
pub const collision_grid_resolution: usize = 16;
pub const CollisionColumnBits = u16;

/// The six face-adjacent directions in Cubyz's right-handed Z-up coordinate frame
/// (+Z is skyward, +Y is forward/north, +X is right/east).
///
/// Used everywhere we walk across voxel neighbors: face culling and light propagation in
/// `meshing.zig`, neighbor block updates in `world_sim.zig`, and raycast hit normals in `physics.zig`.
/// Notice that opposing pairs differ only in bit 0 (0/1, 2/3, 4/5), so `opposite()` is a single XOR.
pub const Neighbor = enum(u3) {
    up = 0,
    down = 1,
    pos_x = 2,
    neg_x = 3,
    pos_y = 4,
    neg_y = 5,

    pub const all: [6]Neighbor = .{ .up, .down, .pos_x, .neg_x, .pos_y, .neg_y };

    /// Unit integer step `(dx, dy, dz)` pointing one voxel in this direction.
    /// Called by `world_sim.zig` when notifying neighbors of block edits and by `meshing.zig`
    /// when gathering neighboring chunks and light faces.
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

    /// Flip to the opposing face (`up <-> down`, `pos_x <-> neg_x`, `pos_y <-> neg_y`).
    /// Used by `world_sim.zig` when telling a neighbor block which side just changed.
    pub fn opposite(self: Neighbor) Neighbor {
        const flipped: u3 = @backingInt(self) ^ 1;
        return @fromBackingInt(flipped);
    }

    /// Single-bit mask `(1 << @backingInt(self))` for compact 6-face visibility or dirty flags.
    pub fn bitMask(self: Neighbor) u6 {
        return @as(u6, 1) << @backingInt(self);
    }

    /// Rotate counterclockwise by 90 degrees around the vertical +Z axis (`+X -> +Y -> -X -> -Y`).
    /// Called by `rotateBlockDataQuarterTurnZ` when turning directional blocks and logs.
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

    /// Convert a unit axis step `(dx, dy, dz)` back to a `Neighbor`, or `null` if it is not a
    /// cardinal 1-block step. Handy when turning raycast face normals into `Neighbor` values.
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

/// Quarter-turn rotations around the vertical +Z axis, passed to `rotateBlockDataZ` and
/// `Blueprint.rotateZ` when stamping or turning structures.
pub const Degrees = enum(u2) {
    deg_0 = 0,
    deg_90 = 1,
    deg_180 = 2,
    deg_270 = 3,
};

/// Six powers-of-two octree levels of detail (each voxel spans 1, 2, 4, 8, 16, or 32 world blocks).
///
/// Nearby chunks stay at `lod_1` for crisp block-level editing and physics; distant hills step up
/// through coarser LODs in `terrain.zig`, `world_sim.zig`, and `renderer.zig` so far horizons stay
/// cheap to generate and draw.
pub const LodLevel = enum(u3) {
    lod_1 = 0,
    lod_2 = 1,
    lod_4 = 2,
    lod_8 = 3,
    lod_16 = 4,
    lod_32 = 5,

    pub const count: usize = 6;

    /// Side length of one voxel in world blocks (`1, 2, 4, 8, 16, 32`).
    pub fn voxelSize(self: LodLevel) u31 {
        return @as(u31, 1) << @as(u5, @backingInt(self));
    }

    /// Log2 of `voxelSize()`, useful for bit-shifting coordinates without multiplying.
    pub fn voxelShift(self: LodLevel) u5 {
        return @as(u5, @backingInt(self));
    }

    /// Total world-block span of a 32-voxel chunk at this LOD (`32, 64, 128, 256, 512, 1024`).
    pub fn chunkWidthBlocks(self: LodLevel) u31 {
        return self.voxelSize() * chunk_size;
    }

    /// Floor-align any signed world coordinate down to its owning chunk origin at this LOD.
    /// Two's-complement bitmasking handles negative world coordinates cleanly with zero branches.
    pub fn alignWorldCoord(self: LodLevel, coord: i32) i32 {
        const mask: i32 = ~@as(i32, self.chunkWidthBlocks() - 1);
        return coord & mask;
    }
};

/// One voxel stored inside a chunk: a 16-bit registered block type plus 16 bits of rotation,
/// connectivity, or carving metadata whose meaning depends on `BlockSpec.rotation_kind`.
///
/// Packed into 4 bytes so palettes stay compact and `toU32()` / `fromU32()` can serialize blocks
/// straight into little-endian chunk streams in `PaletteVoxelGrid`.
pub const Block = bitpack struct(u32) {
    typ: u16,
    data: u16,

    pub const air: Block = .{ .typ = 0, .data = 0 };

    /// Construct an unrotated block of `block_type` with zeroed metadata (`data = 0`).
    pub fn fromType(block_type: u16) Block {
        return .{ .typ = block_type, .data = 0 };
    }

    /// Reinterpret this block as a raw 32-bit word for serialization and equality checks.
    pub fn toU32(self: Block) u32 {
        return @bitCast(self);
    }

    /// Reconstruct a `Block` from a raw 32-bit word read from disk or a network packet.
    pub fn fromU32(bits: u32) Block {
        return @bitCast(bits);
    }

    /// Fast check for empty space (block type 0 is always `cubyz:air`).
    pub fn isAir(self: Block) bool {
        return self.typ == 0;
    }

    /// Compare both block type and metadata bits in one 32-bit comparison.
    pub fn eql(self: Block, other: Block) bool {
        return self.toU32() == other.toU32();
    }
};

/// All 14 Cubyz block rotation modes consolidated into one flat enum.
///
/// Upstream Cubyz discovers these at build time via `scripts/mod_finder.zig` and dispatches
/// through heap vtables; flattening them into a tagged enum lets `rotateBlockDataZ`,
/// `updateBlockFromNeighbor`, and `blockCollisionBoxes` use simple, inlineable switches.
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

    /// Parse a Cubyz rotation mode identifier string (such as `"cubyz:fence"`) into its enum tag,
    /// falling back to `.no_rotation` for unknown names.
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

    /// True for rotation modes whose `Block.data` changes when adjacent blocks are placed or broken.
    /// Checked by `updateBlockFromNeighbor` (called from `world_sim.zig`) as a quick early-out.
    pub fn dependsOnNeighbors(self: BlockRotationKind) bool {
        return switch (self) {
            .fence, .branch, .carpet, .torch => true,
            else => false,
        };
    }
};

/// 4-bit horizontal neighbor connectivity bitmask stored in `Block.data` for `BlockRotationKind.fence`.
/// Updated whenever adjacent blocks change via `updateBlockFromNeighbor` (`world_sim.zig`) and read by
/// `blockCollisionBoxes` (`physics.zig`) to build the center post plus connected rails.
pub const FenceConnections = bitpack struct(u4) {
    neg_x: bool = false,
    pos_x: bool = false,
    neg_y: bool = false,
    pos_y: bool = false,
};

/// 6-bit full 3D neighbor connectivity bitmask stored in `Block.data` for `branch`, `carpet`, and `torch`.
pub const SixWayMask = bitpack struct(u6) {
    up: bool = false,
    down: bool = false,
    pos_x: bool = false,
    neg_x: bool = false,
    pos_y: bool = false,
    neg_y: bool = false,
};

/// Return the single bit representing one 2x2x2 sub-block octant inside Cubyz's chiseled `stairs` mode.
/// A `0` bit means that octant is solid; a `1` bit means it has been carved away (so `data = 0` is a
/// full solid cube). Called by `rotateBlockDataQuarterTurnZ` and `blockCollisionBoxes`.
pub fn stairSubBlockBit(octant_x: u1, octant_y: u1, octant_z: u1) u8 {
    const bit_index: u3 = (@as(u3, octant_x) * 2 + @as(u3, octant_y)) * 2 + @as(u3, octant_z);
    return @as(u8, 1) << bit_index;
}

/// Apply one 90-degree counterclockwise turn around +Z to a block's 16-bit metadata payload.
/// Called in a small 1..3-step loop by `rotateBlockDataZ` so every rotation mode only has to spell
/// out a single quarter-turn (much less error-prone than hand-writing 180 and 270 degree tables).
fn rotateBlockDataQuarterTurnZ(kind: BlockRotationKind, data: u16) u16 {
    switch (kind) {
        .no_rotation, .decayable, .hanging, .ore, .texture_pile => return data,
        .direction, .log => {
            if (data >= 6) {
                return 0;
            }
            const facing_neighbor: Neighbor = @fromBackingInt(@as(u3, @intCast(data)));
            return @backingInt(facing_neighbor.rotateCounterClockwiseZ());
        },
        .planar, .sign => {
            // 0..3 represent cardinal headings around Z (+X, +Y, -X, -Y).
            return (data + 1) & 3;
        },
        .fence => {
            const previous_connections: FenceConnections = @bitCast(@as(u4, @truncate(data)));
            const rotated_connections: FenceConnections = .{
                .neg_y = previous_connections.neg_x,
                .pos_y = previous_connections.pos_x,
                .pos_x = previous_connections.neg_y,
                .neg_x = previous_connections.pos_y,
            };
            return @as(u4, @bitCast(rotated_connections));
        },
        .branch, .carpet, .torch => {
            const previous_mask: SixWayMask = @bitCast(@as(u6, @truncate(data)));
            const rotated_mask: SixWayMask = .{
                .up = previous_mask.up,
                .down = previous_mask.down,
                .pos_y = previous_mask.pos_x,
                .neg_y = previous_mask.neg_x,
                .neg_x = previous_mask.pos_y,
                .pos_x = previous_mask.neg_y,
            };
            return @as(u6, @bitCast(rotated_mask));
        },
        .stairs => {
            if (data >= 256) {
                return 0;
            }
            const previous_bits: u8 = @intCast(data);
            var rotated_bits: u8 = 0;
            // Counterclockwise 90 deg in (x, y) in {0, 1}^2 maps (x, y) -> (1 - y, x).
            var octant_x: u2 = 0;
            while (octant_x < 2) : (octant_x += 1) {
                var octant_y: u2 = 0;
                while (octant_y < 2) : (octant_y += 1) {
                    const source_x: u1 = @intCast(octant_x);
                    const source_y: u1 = @intCast(octant_y);
                    const rotated_x: u1 = 1 - source_y;
                    const rotated_y: u1 = source_x;
                    var octant_z: u2 = 0;
                    while (octant_z < 2) : (octant_z += 1) {
                        const source_z: u1 = @intCast(octant_z);
                        const is_carved: bool = (previous_bits & stairSubBlockBit(source_x, source_y, source_z)) != 0;
                        if (is_carved) {
                            rotated_bits |= stairSubBlockBit(rotated_x, rotated_y, source_z);
                        }
                    }
                }
            }
            return rotated_bits;
        },
    }
}

/// Rotate one 16-bit block metadata payload counterclockwise around +Z by `angle`.
/// Called by `Blueprint.rotateZ` (so rotating a building turns its fences, logs, signs, and stairs
/// along with the block positions) and verified across all 14 modes in the unit tests below.
pub fn rotateBlockDataZ(kind: BlockRotationKind, raw_data: u16, angle: Degrees) u16 {
    const turns: u2 = @backingInt(angle);
    if (turns == 0) {
        return raw_data;
    }
    var current_data: u16 = raw_data;
    var step_index: u8 = 0;
    while (step_index < turns) : (step_index += 1) {
        current_data = rotateBlockDataQuarterTurnZ(kind, current_data);
    }
    return current_data;
}

/// Axis-aligned bounding box in block-local `[0, 1]^3` meters.
/// Returned by `blockCollisionBoxes` and consumed by `physics.queryVoxelGridAabb` (`physics.zig`) to
/// feed `zimrphysics.Shape.voxel_grid` exact sub-block colliders for stairs, fences, and full cubes.
pub const CollisionBox = struct {
    min: [3]f32,
    max: [3]f32,
};

/// Build a 16-bit bitmask with bits `[start_z, end_z_exclusive)` set to 1.
/// Used by `CollisionGrid16.setFilledBox` and `greedyMergeCollisionGrid` to paint, test, and clear
/// whole vertical sub-voxel runs in a single bitwise instruction.
fn zRangeMask(start_z: usize, end_z_exclusive: usize) CollisionColumnBits {
    const clamped_start: usize = @min(start_z, collision_grid_resolution);
    const clamped_end: usize = @min(end_z_exclusive, collision_grid_resolution);
    if (clamped_end <= clamped_start) {
        return 0;
    }
    const run_len: usize = clamped_end - clamped_start;
    if (run_len >= collision_grid_resolution) {
        return ~@as(CollisionColumnBits, 0);
    }
    const low_ones: CollisionColumnBits = (@as(CollisionColumnBits, 1) << @intCast(run_len)) - 1;
    return low_ones << @intCast(clamped_start);
}

/// 16x16x16 sub-voxel bit grid representing solid volume inside a single 1x1x1 block.
///
/// Each entry `columns[x][y]` packs all 16 vertical Z cells into one `u16` (512 bytes total on the
/// stack). Built temporarily inside `blockCollisionBoxes` for carved stairs, then collapsed into a
/// handful of clean boxes by `greedyMergeCollisionGrid`.
pub const CollisionGrid16 = struct {
    columns: [collision_grid_resolution][collision_grid_resolution]CollisionColumnBits = @splat(@splat(0)),

    /// Mark every sub-voxel inside `[min_cell, max_cell_exclusive)` as solid.
    pub fn setFilledBox(
        self: *CollisionGrid16,
        min_cell: [3]usize,
        max_cell_exclusive: [3]usize,
    ) void {
        const z_column_mask: CollisionColumnBits = zRangeMask(min_cell[2], max_cell_exclusive[2]);
        if (z_column_mask == 0) {
            return;
        }
        var cell_x: usize = min_cell[0];
        while (cell_x < max_cell_exclusive[0] and cell_x < collision_grid_resolution) : (cell_x += 1) {
            var cell_y: usize = min_cell[1];
            while (cell_y < max_cell_exclusive[1] and cell_y < collision_grid_resolution) : (cell_y += 1) {
                self.columns[cell_x][cell_y] |= z_column_mask;
            }
        }
    }

    /// Check whether a single sub-voxel `(cell_x, cell_y, cell_z)` is solid (false outside 0..15).
    pub fn isSolidCell(
        self: *const CollisionGrid16,
        cell_x: usize,
        cell_y: usize,
        cell_z: usize,
    ) bool {
        if (cell_x >= collision_grid_resolution or
            cell_y >= collision_grid_resolution or
            cell_z >= collision_grid_resolution)
        {
            return false;
        }
        return (self.columns[cell_x][cell_y] & (@as(CollisionColumnBits, 1) << @intCast(cell_z))) != 0;
    }
};

/// Check whether the candidate box `[box_min, box_max)` can grow by one cell along +X (`expand_x`)
/// or +Y (`!expand_x`) while staying 100% solid across its entire Z span `z_bit_mask`.
/// Called in the expansion loops of `greedyMergeCollisionGrid`.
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
    var cell_x: usize = check_min_x;
    while (cell_x < check_max_x) : (cell_x += 1) {
        var cell_y: usize = check_min_y;
        while (cell_y < check_max_y) : (cell_y += 1) {
            if ((grid.columns[cell_x][cell_y] & z_bit_mask) != z_bit_mask) {
                return false;
            }
        }
    }
    return true;
}

/// Greedily merge a 16x16x16 sub-voxel bitmask into a minimal set of non-overlapping 3D AABBs.
///
/// Called by `blockCollisionBoxes` for carved stairs (and directly tested below). On each remaining
/// solid column it finds the lowest contiguous Z run via `@ctz`, expands maximally along +X then +Y,
/// clears those bits from its scratch copy, and emits the normalized `[0, 1]^3` `CollisionBox`.
/// This is the exact core of upstream Cubyz's `models.zig:366-389`, kept self-contained with zero
/// global scratch state.
pub fn greedyMergeCollisionGrid(
    source_grid: *const CollisionGrid16,
    allocator: Allocator,
    out_boxes: *ArrayList(CollisionBox),
) Allocator.Error!void {
    var working_grid: CollisionGrid16 = source_grid.*;
    const inv_grid_resolution: f32 = 1.0 / _f32(collision_grid_resolution);

    var cell_x: usize = 0;
    while (cell_x < collision_grid_resolution) : (cell_x += 1) {
        var cell_y: usize = 0;
        while (cell_y < collision_grid_resolution) : (cell_y += 1) {
            while (working_grid.columns[cell_x][cell_y] != 0) {
                const start_z: usize = @ctz(working_grid.columns[cell_x][cell_y]);
                const remaining_z_bits: CollisionColumnBits = working_grid.columns[cell_x][cell_y] >> @intCast(start_z);
                const run_height: usize = @min(
                    collision_grid_resolution - start_z,
                    @as(usize, @ctz(~remaining_z_bits)),
                );
                const end_z: usize = start_z + run_height;
                const z_column_mask: CollisionColumnBits = zRangeMask(start_z, end_z);

                const box_min: [3]usize = .{ cell_x, cell_y, start_z };
                var box_max: [3]usize = .{ cell_x + 1, cell_y + 1, end_z };

                while (collisionGridCanExpand(&working_grid, box_min, box_max, true, z_column_mask)) {
                    box_max[0] += 1;
                }
                while (collisionGridCanExpand(&working_grid, box_min, box_max, false, z_column_mask)) {
                    box_max[1] += 1;
                }

                var clear_x: usize = box_min[0];
                while (clear_x < box_max[0]) : (clear_x += 1) {
                    var clear_y: usize = box_min[1];
                    while (clear_y < box_max[1]) : (clear_y += 1) {
                        working_grid.columns[clear_x][clear_y] &= ~z_column_mask;
                    }
                }

                try out_boxes.append(allocator, .{
                    .min = .{
                        _f32(box_min[0]) * inv_grid_resolution,
                        _f32(box_min[1]) * inv_grid_resolution,
                        _f32(box_min[2]) * inv_grid_resolution,
                    },
                    .max = .{
                        _f32(box_max[0]) * inv_grid_resolution,
                        _f32(box_max[1]) * inv_grid_resolution,
                        _f32(box_max[2]) * inv_grid_resolution,
                    },
                });
            }
        }
    }
}

/// Static material, light, and physics properties of one registered block type.
/// Stored densely in `BlockRegistry.specs` and looked up by `Block.typ` across terrain generation,
/// meshing (`meshing.zig`), lighting, and physics (`physics.zig`).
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
    /// Representative sRGB albedo used by debug visualizers, icon baking, and biome maps.
    preview_color_rgba: [4]u8 = .{ 180, 180, 180, 255 },
};

/// Ore vein configuration stored inside `BlockRegistry.ores` and read by `TerrainGenerator`
/// (`terrain.zig`) when scattering coal, iron, and gold pockets underground.
pub const OreSpec = struct {
    block_type: u16,
    veins_per_chunk: f32,
    vein_size_blocks: f32,
    density: f32,
    min_height: i32,
    max_height: i32,
    seed_hash: u64,
};

/// Cached numeric block IDs populated by `BlockRegistry.registerBuiltInBlocks` so hot loops in
/// `terrain.zig`, `meshing.zig`, `world_sim.zig`, and `entities_fx.zig` never have to hash strings.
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
    spruce_log: u16 = 0,
    spruce_leaves: u16 = 0,
    birch_log: u16 = 0,
    birch_leaves: u16 = 0,
    scree_gravel: u16 = 0,
    river_pebbles: u16 = 0,
    berry_bush: u16 = 0,
    pine_log: u16 = 0,
    pine_leaves: u16 = 0,
    maple_leaves: u16 = 0,
    dead_log: u16 = 0,
    mossy_stone: u16 = 0,
    flower_meadow: u16 = 0,
    fern: u16 = 0,
    reed: u16 = 0,

    /// Whether the land itself is made of such blocks, as nobody built it.
    pub fn isGround(self: *const BuiltInBlocks, block_type: u16) bool {
        const kinds_of_ground = [_]u16{
            self.grass,       self.dirt,          self.stone,    self.sand,         self.snow,
            self.coal_ore,    self.iron_ore,      self.gold_ore, self.scree_gravel, self.river_pebbles,
            self.mossy_stone, self.flower_meadow,
        };
        return for (kinds_of_ground) |kind| {
            if (kind == block_type) {
                break true;
            }
        } else false;
    }

    /// Whether a block is what a blade clears away: leaves, bushes, ferns and reeds, not the wood they grow on.
    pub fn isGrowth(self: *const BuiltInBlocks, block_type: u16) bool {
        return self.isLeaves(block_type) or
            block_type == self.berry_bush or
            block_type == self.fern or
            block_type == self.reed;
    }

    /// Whether a block is the wood of a trunk, in a tree or in what somebody built of it.
    pub fn isTrunk(self: *const BuiltInBlocks, block_type: u16) bool {
        return block_type == self.oak_log or
            block_type == self.spruce_log or
            block_type == self.birch_log or
            block_type == self.pine_log or
            block_type == self.dead_log;
    }

    /// Whether a block is the leaves of a tree: they carry nobody that walks on the ground.
    pub fn isLeaves(self: *const BuiltInBlocks, block_type: u16) bool {
        return block_type == self.oak_leaves or
            block_type == self.spruce_leaves or
            block_type == self.birch_leaves or
            block_type == self.pine_leaves or
            block_type == self.maple_leaves;
    }
};

/// Explicit owner of every registered block specification and ore vein rule.
///
/// Upstream Cubyz scatters block properties across 35 global `[65536]` arrays; keeping everything
/// inside one heap-owned `BlockRegistry` means unit tests, off-thread chunk workers (`kernels.zig`),
/// and `AssetStore` (`cubyz.zig`) can each spin up or pass around a clean, isolated registry.
pub const BlockRegistry = struct {
    allocator: Allocator,
    specs: ArrayList(BlockSpec) = .empty,
    owned_ids: ArrayList([]u8) = .empty,
    name_to_id: std.hash_map.String(u16) = .empty,
    ores: ArrayList(OreSpec) = .empty,
    built_ins: BuiltInBlocks = .{},

    /// Create an empty registry (caller populates it via `registerBuiltInBlocks` or custom calls).
    pub fn init(allocator: Allocator) BlockRegistry {
        return .{ .allocator = allocator };
    }

    /// Convenience constructor that creates a registry and immediately loads Cubyz's core blocks
    /// and ore specs. Called by `AssetStore.initDefault` (`cubyz.zig`) and by the workers that build
    /// the land (`column_kernel.buildColumn`).
    pub fn initDefault(allocator: Allocator) Allocator.Error!BlockRegistry {
        var registry: BlockRegistry = .init(allocator);
        errdefer registry.deinit();
        try registry.registerBuiltInBlocks();
        return registry;
    }

    /// Free all owned block ID strings, spec lists, and the name lookup table.
    pub fn deinit(self: *BlockRegistry) void {
        for (self.owned_ids.items) |owned_id_string| {
            self.allocator.free(owned_id_string);
        }
        self.owned_ids.deinit(self.allocator);
        self.specs.deinit(self.allocator);
        self.name_to_id.deinit(self.allocator);
        self.ores.deinit(self.allocator);
    }

    /// Register one block type and return its numeric ID (idempotent: re-registering an existing
    /// string ID returns its original numeric ID without duplicating anything).
    pub fn registerBlock(self: *BlockRegistry, spec: BlockSpec) Allocator.Error!u16 {
        if (self.name_to_id.get(spec.id)) |existing_id| {
            return existing_id;
        }
        const block_id: u16 = @intCast(self.specs.items.len);
        try self.owned_ids.ensureUnusedCapacity(self.allocator, 1);
        try self.specs.ensureUnusedCapacity(self.allocator, 1);
        try self.name_to_id.ensureUnusedCapacity(self.allocator, 1);

        const owned_id: []u8 = try self.allocator.dupe(u8, spec.id);
        var stored_spec: BlockSpec = spec;
        stored_spec.id = owned_id;

        self.owned_ids.appendAssumeCapacity(owned_id);
        self.specs.appendAssumeCapacity(stored_spec);
        self.name_to_id.putAssumeCapacity(owned_id, block_id);
        return block_id;
    }

    /// Append an underground ore distribution rule consumed by `TerrainGenerator` (`terrain.zig`).
    pub fn registerOre(self: *BlockRegistry, ore: OreSpec) Allocator.Error!void {
        try self.ores.append(self.allocator, ore);
    }

    /// Resolve a namespaced block string like `"cubyz:oak_fence"` to its `u16` type ID, if known.
    pub fn findBlockByName(self: *const BlockRegistry, id_text: []const u8) ?u16 {
        return self.name_to_id.get(id_text);
    }

    /// Fetch the `BlockSpec` for `block_type`, safely returning an air-like default if an out-of-range
    /// ID ever arrives from a corrupt or older save file.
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

    /// Total number of registered block types (`block_type` IDs run `0 .. count() - 1`).
    pub fn count(self: *const BlockRegistry) usize {
        return self.specs.items.len;
    }

    /// Populate Cubyz's canonical built-in block set (air, stone, soils, water, timber, glass,
    /// fence, torch, ores, bedrock) plus the three default underground ore distributions.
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
        self.built_ins.spruce_log = try self.registerBlock(.{
            .id = "cubyz:spruce_log",
            .rotation_kind = .log,
            .block_health = 12.0,
            .preview_color_rgba = .{ 78, 54, 34, 255 },
        });
        self.built_ins.spruce_leaves = try self.registerBlock(.{
            .id = "cubyz:spruce_leaves",
            .rotation_kind = .decayable,
            .block_health = 2.0,
            .transparent = true,
            .degradable = true,
            .absorbed_light = 0x101010,
            .preview_color_rgba = .{ 34, 82, 52, 240 },
        });
        self.built_ins.birch_log = try self.registerBlock(.{
            .id = "cubyz:birch_log",
            .rotation_kind = .log,
            .block_health = 11.0,
            .preview_color_rgba = .{ 230, 226, 218, 255 },
        });
        self.built_ins.birch_leaves = try self.registerBlock(.{
            .id = "cubyz:birch_leaves",
            .rotation_kind = .decayable,
            .block_health = 2.0,
            .transparent = true,
            .degradable = true,
            .absorbed_light = 0x0C0C0C,
            .preview_color_rgba = .{ 118, 168, 66, 235 },
        });
        self.built_ins.scree_gravel = try self.registerBlock(.{
            .id = "cubyz:scree_gravel",
            .rotation_kind = .stairs,
            .block_health = 7.0,
            .friction = 5.0,
            .preview_color_rgba = .{ 124, 126, 132, 255 },
        });
        self.built_ins.river_pebbles = try self.registerBlock(.{
            .id = "cubyz:river_pebbles",
            .rotation_kind = .stairs,
            .block_health = 8.0,
            .preview_color_rgba = .{ 108, 114, 118, 255 },
        });
        self.built_ins.berry_bush = try self.registerBlock(.{
            .id = "cubyz:berry_bush",
            .rotation_kind = .decayable,
            .block_health = 1.5,
            .transparent = true,
            .collides = false,
            .degradable = true,
            .absorbed_light = 0x080808,
            .preview_color_rgba = .{ 58, 118, 52, 240 },
        });
        self.built_ins.pine_log = try self.registerBlock(.{
            .id = "cubyz:pine_log",
            .rotation_kind = .log,
            .block_health = 11.0,
            .preview_color_rgba = .{ 168, 104, 66, 255 },
        });
        self.built_ins.pine_leaves = try self.registerBlock(.{
            .id = "cubyz:pine_leaves",
            .rotation_kind = .decayable,
            .block_health = 2.0,
            .transparent = true,
            .degradable = true,
            .absorbed_light = 0x0C0C0C,
            .preview_color_rgba = .{ 62, 112, 70, 240 },
        });
        self.built_ins.maple_leaves = try self.registerBlock(.{
            .id = "cubyz:maple_leaves",
            .rotation_kind = .decayable,
            .block_health = 2.0,
            .transparent = true,
            .degradable = true,
            .absorbed_light = 0x101010,
            .preview_color_rgba = .{ 196, 84, 38, 235 },
        });
        self.built_ins.dead_log = try self.registerBlock(.{
            .id = "cubyz:dead_log",
            .rotation_kind = .log,
            .block_health = 7.0,
            .preview_color_rgba = .{ 158, 150, 138, 255 },
        });
        self.built_ins.mossy_stone = try self.registerBlock(.{
            .id = "cubyz:mossy_stone",
            .rotation_kind = .stairs,
            .block_health = 16.0,
            .block_resistance = 1.0,
            .preview_color_rgba = .{ 96, 118, 84, 255 },
        });
        self.built_ins.flower_meadow = try self.registerBlock(.{
            .id = "cubyz:flower_meadow",
            .rotation_kind = .stairs,
            .block_health = 6.5,
            .preview_color_rgba = .{ 128, 164, 88, 255 },
        });
        // What grows no higher than the knees, and reeds: whoever walks there walks through.
        self.built_ins.fern = try self.registerBlock(.{
            .id = "cubyz:fern",
            .rotation_kind = .decayable,
            .block_health = 0.6,
            .transparent = true,
            .collides = false,
            .degradable = true,
            .absorbed_light = 0x080808,
            .preview_color_rgba = .{ 74, 138, 56, 240 },
        });
        self.built_ins.reed = try self.registerBlock(.{
            .id = "cubyz:reed",
            .rotation_kind = .decayable,
            .block_health = 0.8,
            .transparent = true,
            .collides = false,
            .degradable = true,
            .absorbed_light = 0x080808,
            .preview_color_rgba = .{ 164, 160, 84, 240 },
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

/// Recompute neighbor-driven connection bits in `in_out_block.data` (for example, oak fences
/// attaching rails to neighboring solid walls or other fences). Returns true if `data` actually
/// changed so the caller knows whether to mark the chunk dirty for remeshing.
///
/// Called by `ServerWorld.setBlock` and `ServerWorld.tickSimulation` (`world_sim.zig`) whenever a
/// block is placed or broken next to an existing neighbor-aware block.
pub fn updateBlockFromNeighbor(
    registry: *const BlockRegistry,
    in_out_block: *Block,
    neighbor_direction: Neighbor,
    neighbor_block: Block,
) bool {
    const block_spec: BlockSpec = registry.blockSpec(in_out_block.typ);
    if (!block_spec.rotation_kind.dependsOnNeighbors()) {
        return false;
    }
    const neighbor_spec: BlockSpec = registry.blockSpec(neighbor_block.typ);
    const neighbor_is_solid_wall: bool = !neighbor_spec.replaceable and
        !neighbor_spec.transparent and
        neighbor_spec.collides;

    switch (block_spec.rotation_kind) {
        .fence => {
            var connections: FenceConnections = @bitCast(@as(u4, @truncate(in_out_block.data)));
            const previous_bits: u4 = @bitCast(connections);
            const should_connect_fence: bool = neighbor_is_solid_wall or
                neighbor_spec.rotation_kind == .fence;
            switch (neighbor_direction) {
                .neg_x => connections.neg_x = should_connect_fence,
                .pos_x => connections.pos_x = should_connect_fence,
                .neg_y => connections.neg_y = should_connect_fence,
                .pos_y => connections.pos_y = should_connect_fence,
                .up, .down => return false,
            }
            const updated_bits: u4 = @bitCast(connections);
            if (updated_bits == previous_bits) {
                return false;
            }
            in_out_block.data = updated_bits;
            return true;
        },
        .branch => {
            var mask: SixWayMask = @bitCast(@as(u6, @truncate(in_out_block.data)));
            const previous_bits: u6 = @bitCast(mask);
            const should_connect_branch: bool = neighbor_is_solid_wall or
                neighbor_block.typ == in_out_block.typ;
            switch (neighbor_direction) {
                .up => mask.up = should_connect_branch,
                .down => mask.down = should_connect_branch,
                .pos_x => mask.pos_x = should_connect_branch,
                .neg_x => mask.neg_x = should_connect_branch,
                .pos_y => mask.pos_y = should_connect_branch,
                .neg_y => mask.neg_y = should_connect_branch,
            }
            const updated_bits: u6 = @bitCast(mask);
            if (updated_bits == previous_bits) {
                return false;
            }
            in_out_block.data = updated_bits;
            return true;
        },
        else => return false,
    }
}

/// Append the exact block-local `[0, 1]^3` collision AABBs for `block` into `out_boxes`.
///
/// Called by `physics.emitVoxelColliderCell` (`physics.zig`) whenever `zimrphysics` queries a
/// non-cube block like a chiseled stair (rasterized into a 16^3 `CollisionGrid16` and collapsed via
/// `greedyMergeCollisionGrid`) or a fence (emitted analytically as 1 center post + up to 4 rails so
/// hot physics queries skip grid rasterization). Full cubes and non-colliding blocks short-circuit.
pub fn blockCollisionBoxes(
    registry: *const BlockRegistry,
    block: Block,
    allocator: Allocator,
    out_boxes: *ArrayList(CollisionBox),
) Allocator.Error!void {
    const block_spec: BlockSpec = registry.blockSpec(block.typ);
    if (!block_spec.collides or block.isAir()) {
        return;
    }
    switch (block_spec.rotation_kind) {
        .stairs => {
            const stair_bits: u8 = @truncate(block.data);
            if (stair_bits == 0) {
                try out_boxes.append(allocator, .{ .min = .{ 0, 0, 0 }, .max = .{ 1, 1, 1 } });
                return;
            }
            var grid: CollisionGrid16 = .{};
            var octant_x: u2 = 0;
            while (octant_x < 2) : (octant_x += 1) {
                var octant_y: u2 = 0;
                while (octant_y < 2) : (octant_y += 1) {
                    var octant_z: u2 = 0;
                    while (octant_z < 2) : (octant_z += 1) {
                        const octant_bit: u8 = stairSubBlockBit(
                            @intCast(octant_x),
                            @intCast(octant_y),
                            @intCast(octant_z),
                        );
                        const octant_is_solid: bool = (stair_bits & octant_bit) == 0;
                        if (octant_is_solid) {
                            const min_cell_x: usize = @as(usize, octant_x) * 8;
                            const min_cell_y: usize = @as(usize, octant_y) * 8;
                            const min_cell_z: usize = @as(usize, octant_z) * 8;
                            grid.setFilledBox(
                                .{ min_cell_x, min_cell_y, min_cell_z },
                                .{ min_cell_x + 8, min_cell_y + 8, min_cell_z + 8 },
                            );
                        }
                    }
                }
            }
            try greedyMergeCollisionGrid(&grid, allocator, out_boxes);
        },
        .fence => {
            // Analytical 1..5 non-overlapping boxes (avoids allocating/merging a 16^3 bit grid on hot physics queries).
            const fence_connections: FenceConnections = @bitCast(@as(u4, @truncate(block.data)));
            try out_boxes.append(allocator, .{
                .min = .{ 6.0 / 16.0, 6.0 / 16.0, 0.0 },
                .max = .{ 10.0 / 16.0, 10.0 / 16.0, 1.0 },
            });
            if (fence_connections.neg_x) {
                try out_boxes.append(allocator, .{
                    .min = .{ 0.0, 7.0 / 16.0, 3.0 / 16.0 },
                    .max = .{ 6.0 / 16.0, 9.0 / 16.0, 14.0 / 16.0 },
                });
            }
            if (fence_connections.pos_x) {
                try out_boxes.append(allocator, .{
                    .min = .{ 10.0 / 16.0, 7.0 / 16.0, 3.0 / 16.0 },
                    .max = .{ 1.0, 9.0 / 16.0, 14.0 / 16.0 },
                });
            }
            if (fence_connections.neg_y) {
                try out_boxes.append(allocator, .{
                    .min = .{ 7.0 / 16.0, 0.0, 3.0 / 16.0 },
                    .max = .{ 9.0 / 16.0, 6.0 / 16.0, 14.0 / 16.0 },
                });
            }
            if (fence_connections.pos_y) {
                try out_boxes.append(allocator, .{
                    .min = .{ 7.0 / 16.0, 10.0 / 16.0, 3.0 / 16.0 },
                    .max = .{ 9.0 / 16.0, 1.0, 14.0 / 16.0 },
                });
            }
        },
        else => {
            try out_boxes.append(allocator, .{ .min = .{ 0, 0, 0 }, .max = .{ 1, 1, 1 } });
        },
    }
}

/// World-space origin (always aligned to `chunkWidthBlocks()`) and LOD scale of one 32x32x32 chunk.
///
/// Serves as the hash map key everywhere chunks are indexed: `ServerWorld.loaded_chunks` (`world_sim.zig`),
/// `MeshStorage.entries` (`meshing.zig`), `WorldRenderer.pos_to_slot` (`renderer.zig`), and
/// `physics.LocalChunkLookupCache` (`physics.zig`).
pub const ChunkPosition = struct {
    world_x: i32,
    world_y: i32,
    world_z: i32,
    voxel_size: u31 = 1,

    /// Snap any world-space block coordinate `(x, y, z)` down to the chunk containing it at `lod_level`.
    pub fn fromWorldPos(world_pos: [3]i32, lod_level: LodLevel) ChunkPosition {
        return .{
            .world_x = lod_level.alignWorldCoord(world_pos[0]),
            .world_y = lod_level.alignWorldCoord(world_pos[1]),
            .world_z = lod_level.alignWorldCoord(world_pos[2]),
            .voxel_size = lod_level.voxelSize(),
        };
    }

    /// World-space width of this chunk in full-resolution blocks (`32 * voxel_size`).
    pub fn chunkWidthBlocks(self: ChunkPosition) u31 {
        return self.voxel_size * chunk_size;
    }

    /// The chunk that lies `steps` chunks away along x, y and z, in the same level.
    pub fn beside(self: ChunkPosition, steps: [3]i32) ChunkPosition {
        const width: i32 = self.chunkWidthBlocks();
        return .{
            .world_x = self.world_x + steps[0] * width,
            .world_y = self.world_y + steps[1] * width,
            .world_z = self.world_z + steps[2] * width,
            .voxel_size = self.voxel_size,
        };
    }

    /// The blocks of full detail in the chunk's place.
    pub fn box(self: ChunkPosition) BlockBox {
        const last: i32 = @as(i32, self.chunkWidthBlocks()) - 1;
        return .{
            .low = .{ self.world_x, self.world_y, self.world_z },
            .high = .{ self.world_x + last, self.world_y + last, self.world_z + last },
        };
    }

    /// The column of chunks this one lies in: its chunk at height 0.
    pub fn column(self: ChunkPosition) ChunkPosition {
        return .{ .world_x = self.world_x, .world_y = self.world_y, .world_z = 0, .voxel_size = self.voxel_size };
    }

    /// How much lower than its blocks this chunk is drawn, in blocks of full detail: 0 at full detail itself.
    ///
    /// A voxel of a coarse level is filled as soon as the ground reaches its bottom, so its top stands up to
    /// `voxel_size` blocks above the ground's bottom. The sea, one block high at full detail, would be 2, 4, 8, 16 and
    /// 32 high, and under the rim of every level one would look through the world into the sky. Drawn this much lower,
    /// the sea has one height at every level, and no ground stands above the ground it was sampled from.
    pub fn drawnLowerBy(self: ChunkPosition) i32 {
        return self.voxel_size - 1;
    }

    /// Fast 64-bit integer hash used by `HashContext` on every chunk map lookup.
    /// Uses a direct SplitMix64 integer mix instead of hashing bytes on the stack so physics and
    /// meshing chunk probes stay cheap.
    pub fn hashCode(self: ChunkPosition) u64 {
        // Fast SplitMix64 integer mix (avoids 16-byte stack copy + Wyhash on every voxel lookup).
        const ux: u64 = @as(u32, @bitCast(self.world_x));
        const uy: u64 = @as(u32, @bitCast(self.world_y));
        const uz: u64 = @as(u32, @bitCast(self.world_z));
        const uv: u64 = @as(u32, self.voxel_size);
        var mixed: u64 = (ux *% 0x9E37_79B9_7F4A_7C15) ^
            ((uy *% 0xBF58_476D_1CE4_E5B9) +% 0x94D0_49BB_1331_11EB) ^
            ((uz *% 0x94D0_49BB_1331_11EB) +% (uv << 17));
        mixed ^= mixed >> 30;
        mixed *%= 0xBF58_476D_1CE4_E5B9;
        mixed ^= mixed >> 27;
        mixed *%= 0x94D0_49BB_1331_11EB;
        return mixed ^ (mixed >> 31);
    }

    /// Exact coordinate + LOD equality test used by `HashContext` and chunk lookup caches.
    pub fn eqlPos(self: ChunkPosition, other: ChunkPosition) bool {
        return self.world_x == other.world_x and
            self.world_y == other.world_y and
            self.world_z == other.world_z and
            self.voxel_size == other.voxel_size;
    }

    /// `std.hash_map.Custom` context wiring `hashCode` and `eqlPos` for chunk tables.
    pub const HashContext = struct {
        pub fn hash(_: HashContext, chunk_pos: ChunkPosition) u64 {
            return chunk_pos.hashCode();
        }
        pub fn eql(
            _: HashContext,
            first_pos: ChunkPosition,
            second_pos: ChunkPosition,
        ) bool {
            return first_pos.eqlPos(second_pos);
        }
    };
};

/// 15-bit local voxel coordinate inside a 32x32x32 chunk (`0..31` on each axis).
///
/// Notice the bit order: `z` is in the lowest 5 bits (`(x << 10) | (y << 5) | z`). Keeping vertical
/// columns contiguous in memory makes terrain column fills (`terrain.zig`), sunlight scans
/// (`meshing.zig`), and vertical physics checks (`physics.zig`) hit sequential cache lines.
pub const LocalBlockPos = bitpack struct(u15) {
    z: u5,
    y: u5,
    x: u5,

    /// Construct a local voxel coordinate from `(x, y, z)` in `0..31`.
    pub fn init(x: u5, y: u5, z: u5) LocalBlockPos {
        return .{ .x = x, .y = y, .z = z };
    }

    /// Mask any signed world coordinate `(world_x, world_y, world_z)` down to its chunk-local
    /// `0..31` offset (works identically for negative coordinates thanks to two's complement).
    pub fn fromWorldCoords(world_x: i32, world_y: i32, world_z: i32) LocalBlockPos {
        return .{
            .x = @intCast(world_x & chunk_mask),
            .y = @intCast(world_y & chunk_mask),
            .z = @intCast(world_z & chunk_mask),
        };
    }

    /// Reinterpret `(x, y, z)` as its flat `0..32767` voxel array index.
    pub fn toIndex(self: LocalBlockPos) u15 {
        return @bitCast(self);
    }

    /// Inverse of `toIndex`: unpack a flat `0..32767` index back into `(x, y, z)`.
    pub fn fromIndex(index: u15) LocalBlockPos {
        return @bitCast(index);
    }

    /// Result of stepping one voxel in a `Neighbor` direction; `crossed_chunk_border` tells the
    /// caller when the wrapped `pos` actually belongs to the adjacent chunk.
    pub const NeighborStep = struct {
        pos: LocalBlockPos,
        crossed_chunk_border: bool,
    };

    /// Step one voxel in `direction`, wrapping cleanly modulo 32 and flagging border crossings.
    /// Useful for light flood-fills and neighbor walks that want to stay branch-light inside a chunk.
    pub fn neighbor(self: LocalBlockPos, direction: Neighbor) NeighborStep {
        return switch (direction) {
            .up => .{ .pos = LocalBlockPos.init(self.x, self.y, self.z +% 1), .crossed_chunk_border = self.z == 31 },
            .down => .{ .pos = LocalBlockPos.init(self.x, self.y, self.z -% 1), .crossed_chunk_border = self.z == 0 },
            .pos_x => .{ .pos = LocalBlockPos.init(self.x +% 1, self.y, self.z), .crossed_chunk_border = self.x == 31 },
            .neg_x => .{ .pos = LocalBlockPos.init(self.x -% 1, self.y, self.z), .crossed_chunk_border = self.x == 0 },
            .pos_y => .{ .pos = LocalBlockPos.init(self.x, self.y +% 1, self.z), .crossed_chunk_border = self.y == 31 },
            .neg_y => .{ .pos = LocalBlockPos.init(self.x, self.y -% 1, self.z), .crossed_chunk_border = self.y == 0 },
        };
    }
};

/// Power-of-two bit-width tiers for `PaletteVoxelGrid`.
///
/// Picking only powers of two means a voxel index NEVER straddles two `u64` words, so reading and
/// writing packed indices stays pure shifts and masks with zero integer divisions:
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

    /// Pick the tightest bit-width tier that can index `entry_count` distinct palette blocks.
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

    /// Maximum number of distinct palette entries addressable at this bit width (`1, 2, 4, 16, 256, 65536`).
    pub fn maxEntries(self: PaletteBitWidth) usize {
        return @as(usize, 1) << @backingInt(self);
    }

    /// Number of `u64` words needed to pack all 32,768 voxel indices at this bit width (`0` for uniform).
    pub fn wordCount(self: PaletteBitWidth) usize {
        const bits: usize = @backingInt(self);
        if (bits == 0) {
            return 0;
        }
        return (chunk_volume * bits) >> 6;
    }
};

/// Errors returned by DEFLATE compression/decompression and chunk grid deserialization.
pub const VoxelSerializeError = error{
    OutOfMemory,
    CompressionFailed,
    CorruptChunkData,
};

/// Hard upper bound for inflating one serialized chunk grid (64k palette + 16-bit packed words).
pub const max_serialized_chunk_bytes: usize = 4 + 65536 * 4 + chunk_volume * 2;
/// Hard upper bound for general-purpose archive inflation (`64 MiB`) to prevent zip-bomb OOMs.
pub const max_default_inflate_bytes: usize = 64 * 1024 * 1024;

/// Compress `input` with pure-Zig raw DEFLATE (`std.compress.flate`), returning an owned slice.
///
/// Called by `PaletteVoxelGrid.serializeCompressed` (for `.region` saves, worker replies, and
/// network chunk packets) and by `world_sim.exportWorldArchive` (for `.cubyzsave` downloads).
///
/// Two practical tricks keep this fast and safe everywhere:
///   1. Tiny payloads (`<= 64` bytes, like 8-byte uniform air/stone chunks) emit a valid RFC 1951
///      uncompressed stored block directly, skipping the ~224 KiB DEFLATE hash-chain setup.
///   2. On WebAssembly, the large `Compress` state and window live on the heap so small browser
///      WASM stacks never overflow.
pub fn deflateBytes(allocator: Allocator, input: []const u8) VoxelSerializeError![]u8 {
    if (input.len <= 64) {
        const stored_bytes: []u8 = try allocator.alloc(u8, 5 + input.len);
        const payload_len: u16 = @intCast(input.len);
        stored_bytes[0] = 0x01; // BFINAL=1, BTYPE=00 (uncompressed stored RFC 1951 block)
        writeInt(u16, stored_bytes[1..3], payload_len, .little);
        writeInt(u16, stored_bytes[3..5], ~payload_len, .little);
        @memcpy(stored_bytes[5..], input);
        return stored_bytes;
    }

    var out_writer: Io.Writer.Allocating = Io.Writer.Allocating.initCapacity(allocator, 512) catch {
        return error.OutOfMemory;
    };
    errdefer out_writer.deinit();

    if (comptime builtin.cpu.arch.isWasm()) {
        const deflate_window_buffer: []u8 = try allocator.alloc(u8, std.compress.flate.max_window_len);
        defer allocator.free(deflate_window_buffer);

        // Heap-allocate `Compress` (~224 KiB) on WebAssembly so small WASM stacks never overflow.
        const compressor: *Compress = try allocator.create(Compress);
        defer allocator.destroy(compressor);

        compressor.* = Compress.init(&out_writer.writer, deflate_window_buffer, .raw, .default) catch {
            return error.CompressionFailed;
        };
        compressor.writer.writeAll(input) catch return error.CompressionFailed;
        compressor.finish() catch return error.CompressionFailed;
    } else {
        var deflate_window_buffer: [std.compress.flate.max_window_len]u8 = undefined;
        var compressor: Compress = Compress.init(&out_writer.writer, &deflate_window_buffer, .raw, .default) catch {
            return error.CompressionFailed;
        };
        compressor.writer.writeAll(input) catch return error.CompressionFailed;
        compressor.finish() catch return error.CompressionFailed;
    }
    out_writer.writer.flush() catch return error.CompressionFailed;

    return out_writer.toOwnedSlice() catch return error.OutOfMemory;
}

/// Decompress a pure-Zig raw DEFLATE buffer into an owned slice, rejecting streams that exceed
/// `max_output_bytes` so untrusted network packets or corrupt save files cannot cause an OOM bomb.
/// Called directly by `PaletteVoxelGrid.deserializeCompressed` and wrapped by `inflateBytes`.
pub fn inflateBytesBounded(
    allocator: Allocator,
    compressed: []const u8,
    max_output_bytes: usize,
) VoxelSerializeError![]u8 {
    var reader: Io.Reader = .fixed(compressed);
    var stack_window_buffer: [if (builtin.cpu.arch.isWasm()) 1 else std.compress.flate.max_window_len]u8 =
        undefined;
    const inflate_window_buffer: []u8 = if (comptime builtin.cpu.arch.isWasm())
        try allocator.alloc(u8, std.compress.flate.max_window_len)
    else
        &stack_window_buffer;
    defer if (comptime builtin.cpu.arch.isWasm()) {
        allocator.free(inflate_window_buffer);
    };

    var decompressor: Decompress = .init(&reader, .raw, inflate_window_buffer);
    const estimated_cap: usize = @max(compressed.len * 4, 512);
    const initial_cap: usize = @min(max_output_bytes, estimated_cap);
    var out_writer: Io.Writer.Allocating = Io.Writer.Allocating.initCapacity(allocator, initial_cap) catch {
        return error.OutOfMemory;
    };
    errdefer out_writer.deinit();

    var total_written: usize = 0;
    var chunk_scratch: [4096]u8 = undefined;
    while (true) {
        const bytes_read: usize = decompressor.reader.readSliceShort(&chunk_scratch) catch {
            return error.CorruptChunkData;
        };
        if (bytes_read == 0) {
            break;
        }
        if (bytes_read > max_output_bytes - total_written) {
            return error.CorruptChunkData;
        }
        out_writer.writer.writeAll(chunk_scratch[0..bytes_read]) catch return error.OutOfMemory;
        total_written += bytes_read;
    }

    return out_writer.toOwnedSlice() catch return error.OutOfMemory;
}

/// Convenience wrapper around `inflateBytesBounded` capped at `max_default_inflate_bytes` (64 MiB).
/// Called by `world_sim.importWorldArchive` when unpacking `.cubyzsave` archives.
pub fn inflateBytes(allocator: Allocator, compressed: []const u8) VoxelSerializeError![]u8 {
    return inflateBytesBounded(allocator, compressed, max_default_inflate_bytes);
}

/// Palette-compressed storage for a 32x32x32 voxel chunk (`Chunk.voxels`).
///
/// Most chunks in a voxel world only contain 1 to 10 distinct block types, so storing small packed
/// palette indices cuts RAM dramatically compared to a raw `[32768]Block` (128 KiB). Every palette
/// slot also tracks its exact voxel reference count (`palette_occupancy`) so dead entries can be
/// reused on edits and collapsed all the way back down to 0 index bytes via `optimizePalette`.
pub const PaletteVoxelGrid = struct {
    bit_width: PaletteBitWidth = .bits_0,
    /// Packed palette indices (empty when `bit_width == .bits_0`).
    packed_words: []u64 = &.{},
    /// Active palette mapping small palette index -> full 32-bit `Block`.
    palette_blocks: ArrayList(Block) = .empty,
    /// Exact number of voxels referencing each palette slot (sums to `chunk_volume`).
    palette_occupancy: ArrayList(u32) = .empty,

    pub const SerializeError = VoxelSerializeError;

    /// Create a zero-index-byte uniform grid filled with `uniform_block`.
    /// Called by `Chunk.init` whenever a brand-new chunk starts out as solid air.
    pub fn initUniform(allocator: Allocator, uniform_block: Block) Allocator.Error!PaletteVoxelGrid {
        var grid: PaletteVoxelGrid = .{};
        errdefer grid.deinit(allocator);
        try grid.palette_blocks.append(allocator, uniform_block);
        try grid.palette_occupancy.append(allocator, @intCast(chunk_volume));
        return grid;
    }

    /// Free the packed word array and palette lists, resetting the struct to an empty shell.
    pub fn deinit(self: *PaletteVoxelGrid, allocator: Allocator) void {
        if (self.packed_words.len > 0) {
            allocator.free(self.packed_words);
        }
        self.palette_blocks.deinit(allocator);
        self.palette_occupancy.deinit(allocator);
        self.* = .{};
    }

    /// Replace all 32,768 voxels with `uniform_block` and release `packed_words` back to 0 bytes.
    /// Called by `assignFromDenseIndices` and `optimizePalette` whenever a chunk collapses to 1 block type.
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

    /// True when every voxel in the chunk is identical (`bit_width == .bits_0`).
    /// Checked as a fast-path early-out in `meshing.zig` and `physics.zig` to skip empty air or
    /// solid underground chunks without scanning 32,768 blocks.
    pub fn isUniform(self: *const PaletteVoxelGrid) bool {
        return self.bit_width == .bits_0;
    }

    /// Total heap bytes currently held by this chunk's packed words and palette metadata.
    pub fn memoryUsageBytes(self: *const PaletteVoxelGrid) usize {
        return self.packed_words.len * @sizeOf(u64) +
            self.palette_blocks.items.len * @sizeOf(Block) +
            self.palette_occupancy.items.len * @sizeOf(u32);
    }

    /// Read one voxel's palette index out of `words` using pure bit shifts (no divisions).
    fn readPackedIndex(
        words: []const u64,
        bit_width: PaletteBitWidth,
        voxel_index: usize,
    ) u16 {
        const bits: u6 = @backingInt(bit_width);
        if (bits == 0) {
            return 0;
        }
        // Power-of-two bit widths (1, 2, 4, 8, 16) never straddle a u64 word: zero integer divisions.
        const total_bit_offset: usize = voxel_index * @as(usize, bits);
        const word_index: usize = total_bit_offset >> 6;
        const bit_offset: u6 = @intCast(total_bit_offset & 63);
        const entry_mask: u64 = (@as(u64, 1) << bits) - 1;
        return @intCast((words[word_index] >> bit_offset) & entry_mask);
    }

    /// Overwrite one voxel's palette index inside `words` in-place.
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
        const total_bit_offset: usize = voxel_index * @as(usize, bits);
        const word_index: usize = total_bit_offset >> 6;
        const bit_offset: u6 = @intCast(total_bit_offset & 63);
        const entry_mask: u64 = (@as(u64, 1) << bits) - 1;
        const cleared_word: u64 = words[word_index] & ~(entry_mask << bit_offset);
        words[word_index] = cleared_word | (@as(u64, palette_index) << bit_offset);
    }

    /// Look up the `Block` at `local_pos` (the core getter behind `Chunk.getBlock`).
    pub fn getBlock(self: *const PaletteVoxelGrid, local_pos: LocalBlockPos) Block {
        if (self.palette_blocks.items.len == 0) {
            return Block.air;
        }
        const palette_index: u16 = readPackedIndex(self.packed_words, self.bit_width, local_pos.toIndex());
        return self.palette_blocks.items[palette_index];
    }

    /// Writes for each of the 32,768 voxels, in `LocalBlockPos` order, the byte that `byte_of_entry` has for its place
    /// in the palette, which may hold up to 256 blocks. An empty grid is air, and gets the first byte.
    ///
    /// Called by `meshing.ChunkSurroundings.copyChunk` (`meshing.zig`) right before lighting and meshing a chunk.
    /// Dispatching on `bit_width` once at the top lets the inner loop stream straight through `packed_words` with zero
    /// per-voxel branching.
    pub fn unpackBytes(
        self: *const PaletteVoxelGrid,
        byte_of_entry: *const [256]u8,
        out_bytes: *[chunk_volume]u8,
    ) void {
        zm.assert(self.palette_blocks.items.len <= byte_of_entry.len, @src());
        switch (self.bit_width) {
            .bits_0 => @memset(out_bytes, byte_of_entry[0]),
            .bits_1 => unpackWordsByShift(1, self.packed_words, byte_of_entry, out_bytes),
            .bits_2 => unpackWordsByShift(2, self.packed_words, byte_of_entry, out_bytes),
            .bits_4 => unpackWordsByShift(4, self.packed_words, byte_of_entry, out_bytes),
            .bits_8 => unpackWordsByShift(8, self.packed_words, byte_of_entry, out_bytes),
            .bits_16 => unpackWordsByShift(16, self.packed_words, byte_of_entry, out_bytes),
        }
    }

    /// Comptime-specialized word unpacker backing `unpackBytes` so each bit width compiles
    /// into a tight shift-and-mask loop over sequential `u64` words.
    fn unpackWordsByShift(
        comptime bits: u6,
        words: []const u64,
        byte_of_entry: *const [256]u8,
        out_bytes: *[chunk_volume]u8,
    ) void {
        const entries_per_word: usize = 64 / @as(usize, bits);
        const entry_mask: u64 = (@as(u64, 1) << bits) - 1;
        var out_index: usize = 0;
        for (words) |raw_word| {
            var remaining_word: u64 = raw_word;
            var lane: usize = 0;
            while (lane < entries_per_word) : (lane += 1) {
                const palette_index: usize = @intCast(remaining_word & entry_mask);
                out_bytes[out_index] = byte_of_entry[palette_index];
                out_index += 1;
                remaining_word >>= bits;
            }
        }
    }

    /// Populate this grid in one pass from a dense `[chunk_volume]u8` local-index buffer.
    ///
    /// Called once per chunk at the tail of `terrain.generateChunk`.
    /// Instead of calling `setBlock` 32,768 times and widening `packed_words` repeatedly mid-generation,
    /// terrain writes flat bytes into a reusable scratch array and hands it here to allocate once at
    /// the exact final bit width (or collapse straight to 0 bytes if the whole chunk is air or stone).
    pub fn assignFromDenseIndices(
        self: *PaletteVoxelGrid,
        allocator: Allocator,
        candidate_palette: []const Block,
        dense_indices: *const [chunk_volume]u8,
        candidate_occupancies: []const u32,
    ) Allocator.Error!void {
        var active_count: usize = 0;
        var single_active_block: Block = Block.air;
        var remap_table: [256]u8 = @splat(0);

        for (candidate_palette, candidate_occupancies, 0..) |block, occupancy, candidate_index| {
            if (occupancy > 0) {
                remap_table[candidate_index] = @intCast(active_count);
                active_count += 1;
                single_active_block = block;
            }
        }
        if (active_count <= 1) {
            try self.fillUniform(allocator, single_active_block);
            return;
        }

        const target_width: PaletteBitWidth = .fromPaletteCount(active_count);
        const target_word_count: usize = target_width.wordCount();
        const new_words: []u64 = try allocator.alloc(u64, target_word_count);
        errdefer allocator.free(new_words);

        var new_palette: ArrayList(Block) = .empty;
        errdefer new_palette.deinit(allocator);
        var new_occupancy: ArrayList(u32) = .empty;
        errdefer new_occupancy.deinit(allocator);
        try new_palette.ensureTotalCapacity(allocator, active_count);
        try new_occupancy.ensureTotalCapacity(allocator, active_count);

        for (candidate_palette, candidate_occupancies) |block, occupancy| {
            if (occupancy > 0) {
                new_palette.appendAssumeCapacity(block);
                new_occupancy.appendAssumeCapacity(occupancy);
            }
        }

        switch (target_width) {
            .bits_1 => packDenseByShift(1, dense_indices, &remap_table, new_words),
            .bits_2 => packDenseByShift(2, dense_indices, &remap_table, new_words),
            .bits_4 => packDenseByShift(4, dense_indices, &remap_table, new_words),
            .bits_8 => packDenseByShift(8, dense_indices, &remap_table, new_words),
            .bits_0, .bits_16 => unreachable,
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

    /// Comptime-specialized dense packer backing `assignFromDenseIndices`: remaps each candidate
    /// index through `remap_table` and shifts it straight into sequential `u64` words.
    fn packDenseByShift(
        comptime bits: u6,
        dense_indices: *const [chunk_volume]u8,
        remap_table: *const [256]u8,
        out_words: []u64,
    ) void {
        const entries_per_word: usize = 64 / @as(usize, bits);
        var voxel_index: usize = 0;
        for (out_words) |*out_word| {
            var packed_word: u64 = 0;
            var lane: usize = 0;
            var bit_shift: u6 = 0;
            while (lane < entries_per_word) : (lane += 1) {
                const compacted_index: u64 = remap_table[dense_indices[voxel_index]];
                packed_word |= compacted_index << bit_shift;
                voxel_index += 1;
                bit_shift +%= bits;
            }
            out_word.* = packed_word;
        }
    }

    /// Reallocate `packed_words` at `target_width` and copy every voxel's palette index across.
    /// Called by `findOrInsertPaletteSlot` whenever a chunk edit introduces a new block type that
    /// pushes the palette past its current power-of-two capacity.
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
                    const palette_index: u16 = readPackedIndex(self.packed_words, self.bit_width, voxel_index);
                    writePackedIndex(new_words, target_width, voxel_index, palette_index);
                }
            }
        }
        if (self.packed_words.len > 0) {
            allocator.free(self.packed_words);
        }
        self.packed_words = new_words;
        self.bit_width = target_width;
    }

    /// Find `block`'s slot in the palette, reuse an abandoned zero-occupancy slot if one exists, or
    /// append a fresh slot (widening `bit_width` via `repackBitWidth` first if needed). Called by `setBlock`.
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

    /// Set one voxel at `local_pos` to `new_block`, keeping `palette_occupancy` exact even on OOM.
    /// Underlying writer for `Chunk.setBlock` (called on block edits, showcase carving, and tests).
    pub fn setBlock(
        self: *PaletteVoxelGrid,
        allocator: Allocator,
        local_pos: LocalBlockPos,
        new_block: Block,
    ) Allocator.Error!void {
        if (self.palette_blocks.items.len == 0) {
            try self.fillUniform(allocator, Block.air);
        }
        const voxel_index: usize = local_pos.toIndex();
        const old_palette_index: u16 = readPackedIndex(self.packed_words, self.bit_width, voxel_index);
        const old_block: Block = self.palette_blocks.items[old_palette_index];
        if (old_block == new_block) {
            return;
        }

        // Decrement first so replacing the sole voxel of a palette entry reuses its slot without repacking.
        self.palette_occupancy.items[old_palette_index] -= 1;
        errdefer self.palette_occupancy.items[old_palette_index] += 1;

        const new_palette_index: u16 = try self.findOrInsertPaletteSlot(allocator, new_block);
        self.palette_occupancy.items[new_palette_index] += 1;
        writePackedIndex(self.packed_words, self.bit_width, voxel_index, new_palette_index);
    }

    /// Drop zero-occupancy palette entries and repack `packed_words` down to the tightest bit width
    /// (including collapsing all the way back to 0 index bytes when only one block type remains).
    /// Called by `ServerWorld.saveModifiedRegions` (`world_sim.zig`) right before writing `.region`
    /// files and exercised in `cubyz.runReleaseBenchmarks`.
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

        for (self.palette_blocks.items, self.palette_occupancy.items, 0..) |block, occupancy, old_palette_index| {
            if (occupancy > 0) {
                old_to_new_palette[old_palette_index] = @intCast(new_palette.items.len);
                try new_palette.append(allocator, block);
                try new_occupancy.append(allocator, occupancy);
            } else {
                old_to_new_palette[old_palette_index] = 0;
            }
        }

        const new_word_count: usize = target_width.wordCount();
        const new_words: []u64 = try allocator.alloc(u64, new_word_count);
        @memset(new_words, 0);

        var voxel_index: usize = 0;
        while (voxel_index < chunk_volume) : (voxel_index += 1) {
            const old_palette_index: u16 = readPackedIndex(self.packed_words, self.bit_width, voxel_index);
            writePackedIndex(new_words, target_width, voxel_index, old_to_new_palette[old_palette_index]);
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

    /// Encode this palette-compressed grid into a pure-Zig DEFLATE byte stream with wire layout:
    ///   `[u8 version=1][u8 bit_width][u16le palette_count][palette_count * u32le blocks][packed u64le words]`
    ///
    /// Called in three places: `ServerWorld.saveModifiedRegions` (`world_sim.zig`) when saving to
    /// `.region` files, `net_protocol.handleServerGameplayFrame` (`net_protocol.zig`) when streaming
    /// chunks to multiplayer clients, and `column_kernel.buildColumn` when sending newly generated
    /// chunks back from worker threads.
    pub fn serializeCompressed(self: *const PaletteVoxelGrid, allocator: Allocator) SerializeError![]u8 {
        const palette_len: usize = self.palette_blocks.items.len;
        const word_bytes: usize = self.packed_words.len * @sizeOf(u64);
        const uncompressed_len: usize = 4 + palette_len * 4 + word_bytes;
        const uncompressed_bytes: []u8 = try allocator.alloc(u8, uncompressed_len);
        defer allocator.free(uncompressed_bytes);

        uncompressed_bytes[0] = 1; // format version
        uncompressed_bytes[1] = @backingInt(self.bit_width);
        writeInt(u16, uncompressed_bytes[2..4], @intCast(palette_len), .little);

        var cursor: usize = 4;
        for (self.palette_blocks.items) |block| {
            writeInt(u32, uncompressed_bytes[cursor..][0..4], block.toU32(), .little);
            cursor += 4;
        }
        for (self.packed_words) |word| {
            writeInt(u64, uncompressed_bytes[cursor..][0..8], word, .little);
            cursor += 8;
        }

        return deflateBytes(allocator, uncompressed_bytes);
    }

    /// Decode a DEFLATE chunk payload produced by `serializeCompressed`, validating every header
    /// field and palette index and reconstructing exact `palette_occupancy` counts.
    ///
    /// Called by `ServerWorld.getOrGenerateChunk` and `ServerWorld.insertCompressedChunk`
    /// (`world_sim.zig`), and by multiplayer smoke tests in `cubyz.zig`. Rejects malformed or oversized
    /// streams with `CorruptChunkData`.
    pub fn deserializeCompressed(allocator: Allocator, compressed: []const u8) SerializeError!PaletteVoxelGrid {
        const uncompressed_bytes: []u8 = try inflateBytesBounded(
            allocator,
            compressed,
            max_serialized_chunk_bytes,
        );
        defer allocator.free(uncompressed_bytes);

        if (uncompressed_bytes.len < 4 or uncompressed_bytes[0] != 1) {
            return error.CorruptChunkData;
        }
        const bit_width: PaletteBitWidth = switch (uncompressed_bytes[1]) {
            0 => .bits_0,
            1 => .bits_1,
            2 => .bits_2,
            4 => .bits_4,
            8 => .bits_8,
            16 => .bits_16,
            else => return error.CorruptChunkData,
        };
        const palette_len: usize = readInt(u16, uncompressed_bytes[2..4], .little);
        if (palette_len == 0 or palette_len > bit_width.maxEntries()) {
            return error.CorruptChunkData;
        }
        const expected_words: usize = bit_width.wordCount();
        const expected_len: usize = 4 + palette_len * 4 + expected_words * 8;
        if (uncompressed_bytes.len != expected_len) {
            return error.CorruptChunkData;
        }

        var grid: PaletteVoxelGrid = .{ .bit_width = bit_width };
        errdefer grid.deinit(allocator);

        try grid.palette_blocks.ensureTotalCapacity(allocator, palette_len);
        try grid.palette_occupancy.ensureTotalCapacity(allocator, palette_len);
        var cursor: usize = 4;
        var palette_slot_index: usize = 0;
        while (palette_slot_index < palette_len) : (palette_slot_index += 1) {
            const block: Block = .fromU32(readInt(u32, uncompressed_bytes[cursor..][0..4], .little));
            grid.palette_blocks.appendAssumeCapacity(block);
            grid.palette_occupancy.appendAssumeCapacity(0);
            cursor += 4;
        }

        if (expected_words > 0) {
            grid.packed_words = try allocator.alloc(u64, expected_words);
            for (grid.packed_words) |*word| {
                word.* = readInt(u64, uncompressed_bytes[cursor..][0..8], .little);
                cursor += 8;
            }
            var voxel_index: usize = 0;
            while (voxel_index < chunk_volume) : (voxel_index += 1) {
                const palette_index: u16 = readPackedIndex(grid.packed_words, bit_width, voxel_index);
                if (palette_index >= palette_len) {
                    return error.CorruptChunkData;
                }
                grid.palette_occupancy.items[palette_index] += 1;
            }
        } else {
            grid.palette_occupancy.items[0] = @intCast(chunk_volume);
        }

        return grid;
    }
};

/// The lowest and the highest block that the columns of a chunk show from above, wherever the chunk itself lies in
/// them: the ground or the water over it, and what grows there. The streamer (`streaming.zig`) loads the layers of
/// chunks between the two.
pub const GroundSpan = struct {
    low: i32,
    high: i32,

    /// The span that holds both.
    pub fn joined(self: GroundSpan, other: GroundSpan) GroundSpan {
        return .{ .low = @min(self.low, other.low), .high = @max(self.high, other.high) };
    }
};

/// One 32x32x32 voxel chunk owned explicitly by `ServerWorld.loaded_chunks` (`world_sim.zig`) or
/// allocated temporarily on worker threads (`kernels.zig`). Tracks `is_modified` so only dirty chunks
/// get rewritten to `.region` files on save.
pub const Chunk = struct {
    pos: ChunkPosition,
    voxels: PaletteVoxelGrid,
    /// Whether it holds what the generator makes at its place, with nothing built or dug.
    is_natural: bool = false,
    is_modified: bool = false,

    /// Allocate a brand-new chunk at `pos` initialized uniformly to air (`0` packed index bytes).
    pub fn init(allocator: Allocator, pos: ChunkPosition) Allocator.Error!Chunk {
        return .{
            .pos = pos,
            .voxels = try PaletteVoxelGrid.initUniform(allocator, Block.air),
        };
    }

    /// Release the underlying `PaletteVoxelGrid` storage.
    pub fn deinit(self: *Chunk, allocator: Allocator) void {
        self.voxels.deinit(allocator);
    }

    /// Read the voxel at chunk-local `(local_x, local_y, local_z)` in `0..31`.
    pub fn getBlock(self: *const Chunk, local_x: u5, local_y: u5, local_z: u5) Block {
        return self.voxels.getBlock(LocalBlockPos.init(local_x, local_y, local_z));
    }

    /// Write `block` at chunk-local `(local_x, local_y, local_z)` in `0..31`.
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

    /// Fill a vertical column slice `[z_start_inclusive, z_end_inclusive]` at `(local_x, local_y)`
    /// with `block`. Handy for pillars, walls, and test fixtures.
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

/// Portable 3D voxel structure template (trees, houses, WorldEdit-style copy/paste selections).
/// Stores blocks in a dense `(x, y, z)` slab so structures can be rotated cleanly around +Z
/// (rotating every fence, stair, log, and sign inside them) and stamped into any target `Chunk`.
pub const Blueprint = struct {
    width_x: u32,
    depth_y: u32,
    height_z: u32,
    blocks: []Block,

    /// Allocate an air-filled `(width_x, depth_y, height_z)` blueprint buffer.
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

    /// Free the blueprint's block array and reset dimensions to zero.
    pub fn deinit(self: *Blueprint, allocator: Allocator) void {
        allocator.free(self.blocks);
        self.* = .{ .width_x = 0, .depth_y = 0, .height_z = 0, .blocks = &.{} };
    }

    /// Flat array index for `(x, y, z)` using Z-fastest column order matching `LocalBlockPos`.
    pub fn indexOf(self: *const Blueprint, x: u32, y: u32, z: u32) usize {
        return (@as(usize, x) * @as(usize, self.depth_y) + @as(usize, y)) * @as(usize, self.height_z) + @as(usize, z);
    }

    /// Read one block out of the blueprint at `(x, y, z)`.
    pub fn get(self: *const Blueprint, x: u32, y: u32, z: u32) Block {
        return self.blocks[self.indexOf(x, y, z)];
    }

    /// Write one block into the blueprint at `(x, y, z)`.
    pub fn set(
        self: *Blueprint,
        x: u32,
        y: u32,
        z: u32,
        block: Block,
    ) void {
        self.blocks[self.indexOf(x, y, z)] = block;
    }

    /// Return a new `Blueprint` rotated counterclockwise around +Z by `angle`, transforming both
    /// block coordinates and each block's rotation/connectivity metadata via `rotateBlockDataZ`.
    pub fn rotateZ(
        self: *const Blueprint,
        allocator: Allocator,
        registry: *const BlockRegistry,
        angle: Degrees,
    ) Allocator.Error!Blueprint {
        const swap_xy: bool = angle == .deg_90 or angle == .deg_270;
        const rotated_width_x: u32 = if (swap_xy) self.depth_y else self.width_x;
        const rotated_depth_y: u32 = if (swap_xy) self.width_x else self.depth_y;
        var rotated: Blueprint = try .initEmpty(allocator, rotated_width_x, rotated_depth_y, self.height_z);

        var source_x: u32 = 0;
        while (source_x < self.width_x) : (source_x += 1) {
            var source_y: u32 = 0;
            while (source_y < self.depth_y) : (source_y += 1) {
                const rotated_x: u32 = switch (angle) {
                    .deg_0 => source_x,
                    .deg_90 => rotated_width_x - 1 - source_y,
                    .deg_180 => rotated_width_x - 1 - source_x,
                    .deg_270 => source_y,
                };
                const rotated_y: u32 = switch (angle) {
                    .deg_0 => source_y,
                    .deg_90 => source_x,
                    .deg_180 => rotated_depth_y - 1 - source_y,
                    .deg_270 => rotated_depth_y - 1 - source_x,
                };
                var source_z: u32 = 0;
                while (source_z < self.height_z) : (source_z += 1) {
                    var block: Block = self.get(source_x, source_y, source_z);
                    const rotation_kind: BlockRotationKind = registry.blockSpec(block.typ).rotation_kind;
                    block.data = rotateBlockDataZ(rotation_kind, block.data, angle);
                    rotated.set(rotated_x, rotated_y, source_z, block);
                }
            }
        }
        return rotated;
    }

    /// Stamp every non-air block of this blueprint into `out_chunk` at chunk-relative `origin`,
    /// quietly clipping any overhang outside `0..31` so multi-chunk structures paste cleanly.
    pub fn pasteIntoChunk(
        self: *const Blueprint,
        allocator: Allocator,
        origin: [3]i32,
        out_chunk: *Chunk,
    ) Allocator.Error!void {
        var source_x: u32 = 0;
        while (source_x < self.width_x) : (source_x += 1) {
            const chunk_local_x: i32 = origin[0] + _i32(source_x);
            if (chunk_local_x < 0 or chunk_local_x >= chunk_size) {
                continue;
            }
            var source_y: u32 = 0;
            while (source_y < self.depth_y) : (source_y += 1) {
                const chunk_local_y: i32 = origin[1] + _i32(source_y);
                if (chunk_local_y < 0 or chunk_local_y >= chunk_size) {
                    continue;
                }
                var source_z: u32 = 0;
                while (source_z < self.height_z) : (source_z += 1) {
                    const chunk_local_z: i32 = origin[2] + _i32(source_z);
                    if (chunk_local_z < 0 or chunk_local_z >= chunk_size) {
                        continue;
                    }
                    const block: Block = self.get(source_x, source_y, source_z);
                    if (!block.isAir()) {
                        try out_chunk.setBlock(
                            allocator,
                            @intCast(chunk_local_x),
                            @intCast(chunk_local_y),
                            @intCast(chunk_local_z),
                            block,
                        );
                    }
                }
            }
        }
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

test "a box knows which blocks it holds, which boxes it meets and where its middle lies" {
    const block: [3]i32 = .{ 40, -7, 12 };
    const alone: BlockBox = .around(block, 0);
    const wide: BlockBox = .around(block, 2);
    try expectEqual(BlockBox{ .low = block, .high = block }, alone);
    try expectEqual(BlockBox{ .low = .{ 38, -9, 10 }, .high = .{ 42, -5, 14 } }, wide);
    for (middleOf(block), alone.middle(), wide.middle()) |expected, of_one, of_all| {
        try expect(@abs(of_one - expected) < 1.0e-12 and @abs(of_all - expected) < 1.0e-12);
    }
    try expectEqual(.{ 0.5, 1.5, -0.5 }, (BlockBox{ .low = .{ 0, 3, -3 }, .high = .{ 2, 5, -1 } }).middle());
    for (0..6) |side| {
        const axis: usize = side / 2;
        const out: i32 = if (side % 2 == 0) 1 else -1;
        var last_inside: [3]i32 = block;
        last_inside[axis] += 2 * out;
        var first_outside: [3]i32 = block;
        first_outside[axis] += 3 * out;
        try expect(wide.holds(last_inside) and !wide.holds(first_outside));
        try expect(!alone.holds(last_inside));
        const beyond: BlockBox = .around(first_outside, 0);
        try expect(!wide.meets(beyond) and !beyond.meets(wide));
        const touching: BlockBox = .around(first_outside, 1);
        try expect(wide.meets(touching) and touching.meets(wide));
    }
}

test "every block lies where its corner, its middle and its number say, near the world's corner and far from it" {
    for ([_]i32{ 0, 1, 2, 3, 1000, -1, -2, -3, -999, 3_000_001 }) |number| {
        const block: [3]i32 = .{ number, -number, number + 1 };
        try expectEqual(block, blockAt(cornerOf(block)));
        try expectEqual(block, blockAt(middleOf(block)));
        try expectEqual(cornerOf(block)[0], heightOf(number));
        try expectEqual(.{ middleOf(block)[0], middleOf(block)[1], cornerOf(block)[2] }, floorOf(block));
        // From an origin nearby, in meters, as the physics and the GPU count.
        const near: i32 = @divFloor(number, 96) * 32;
        const origin_m: [3]i32 = .{ near, @divFloor(-number, 96) * 32, near };
        try expectEqual(block, blockAtLocal(origin_m, localCornerOf(origin_m, block)));
        try expectEqual(block, blockAtLocal(origin_m, localMiddleOf(origin_m, block)));
        const local: Vec3 = localMiddleOf(origin_m, block);
        const place: [3]f64 = middleOf(block);
        for (0..3) |axis| {
            const along: [3]f32 = local;
            try expect(@abs(_f64(origin_m[axis]) + _f64(along[axis]) - place[axis]) < 1.0e-5);
        }
    }
}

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
