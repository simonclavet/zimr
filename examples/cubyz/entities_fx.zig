//! Cubyz 3D Entities, Dropped Items, Break Particles, 3D Signs & Held Viewmodel
//! (examples/cubyz/entities_fx.zig)
//!
//! Pure-Zig, zero-global simulation and oriented-box instance emitter for everything that moves
//! or animates over the static voxel terrain:
//!   - `WorldMob`: articulated voxel meadow creatures (foxes, deer, wandering explorers) that
//!     patrol smoothly over real voxel terrain height with leg/arm walk cycles;
//!   - `DroppedItemFx`: spinning, bobbing 3D textured miniature voxel drops spawned on block
//!     breaks, settling onto solid terrain and magnetically collected into player inventory;
//!   - `VoxelParticle`: gravity + bounce miniature textured voxel shards burst on block break/place;
//!   - 3D wooden signposts generated directly from `world_sim.ServerWorld.block_entities`;
//!   - First-person held item / forged procedural pickaxe emitted in camera space for rendering
//!     inside `renderer.zig`'s `0.0..0.001` depth-sliced viewport (zero terrain wall clipping).
//!
//! Architectural invariant: ZERO mutable module globals, ZERO GPU/C dependencies.
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");
const voxel = @import("voxel.zig");
const items = @import("items.zig");
const world_sim = @import("world_sim.zig");
const meshing = @import("meshing.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const _f32 = zm._f32;
const _f64 = zm._f64;
const atan2Rad = zm.atan2Rad;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const pi = zm.pi;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const _u32 = zm._u32;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;
const AutoHashMapUnmanaged = std.AutoHashMapUnmanaged;

/// Maximum oriented 3D boxes emitted per frame (world pass or held-item pass).
pub const max_world_boxes: usize = 2048;
pub const max_held_boxes: usize = 64;

/// GPU-ready 64-byte oriented box descriptor matching `entity_box_vs.zig` (`4 x vec4<f32>`).
/// Supports arbitrary 3D `zimrphysics` rigid-body unit quaternions `(x, y, z, w)` with zero gimbal lock.
pub const OrientedBoxInstance = extern struct {
    /// xyz = box center (floating-origin local space for world pass; camera space for held pass).
    center_pad: [4]f32,
    /// xyz = box half-extents in meters.
    half_pad: [4]f32,
    /// xyzw = unit quaternion orientation `(x, y, z, w)`.
    quat: [4]f32,
    /// rgb = surface albedo or texture tint in linear [0, 1],
    /// w   = `BlockTextureLayer` index (>= 0) or `-1.0` for solid untextured albedo.
    color_layer: [4]f32,

    /// Build an instance from a `zimrphysics` body position and unit quaternion `(x, y, z, w)`.
    pub fn fromQuat(
        center: [3]f32,
        half_extents: [3]f32,
        q: [4]f32,
        rgb: [3]f32,
        layer: f32,
    ) OrientedBoxInstance {
        return .{
            .center_pad = .{ center[0], center[1], center[2], 0.0 },
            .half_pad = .{ half_extents[0], half_extents[1], half_extents[2], 0.0 },
            .quat = q,
            .color_layer = .{ rgb[0], rgb[1], rgb[2], layer },
        };
    }

    /// Build an instance from Z-up yaw followed by local-X pitch (`q = q_yaw * q_pitch`).
    pub fn fromYawPitch(
        center: [3]f32,
        half_extents: [3]f32,
        yaw: f32,
        pitch: f32,
        rgb: [3]f32,
        layer: f32,
    ) OrientedBoxInstance {
        const hy: f32 = yaw * 0.5;
        const hp: f32 = pitch * 0.5;
        const cz: f32 = cosRad(hy);
        const sz: f32 = sinRad(hy);
        const cx: f32 = cosRad(hp);
        const sx: f32 = sinRad(hp);
        return .{
            .center_pad = .{ center[0], center[1], center[2], 0.0 },
            .half_pad = .{ half_extents[0], half_extents[1], half_extents[2], 0.0 },
            .quat = .{ cz * sx, sz * sx, sz * cx, cz * cx },
            .color_layer = .{ rgb[0], rgb[1], rgb[2], layer },
        };
    }
};

/// Resolved tint RGB and texture array layer for one voxel box instance.
pub const BoxVisual = struct {
    tint: [3]f32,
    layer: f32,
};

/// Species archetypes for peaceful articulated voxel wildlife and explorers.
pub const MobKind = enum(u8) {
    meadow_fox,
    forest_deer,
    voxel_explorer,
};

/// One articulated 3D voxel creature strolling across the terrain.
pub const WorldMob = struct {
    kind: MobKind,
    world_pos: [3]f64,
    home_xy: [2]f64,
    yaw_rad: f32,
    target_yaw_rad: f32,
    move_speed: f32,
    stride_phase: f32,
    wander_timer: f32,
    seed: u32,
};

/// One spinning, bobbing miniature textured block drop resting in the world.
pub const DroppedItemFx = struct {
    world_pos: [3]f64,
    vel: [3]f32,
    item_id: u16,
    block_type: u16,
    count: u16,
    age_sec: f32 = 0.0,
    spin_phase: f32 = 0.0,
};

/// One tumbling miniature voxel shard emitted when breaking or placing a block.
pub const VoxelParticle = struct {
    world_pos: [3]f64,
    vel: [3]f32,
    half_size: f32,
    yaw_rad: f32,
    pitch_rad: f32,
    spin_yaw: f32,
    spin_pitch: f32,
    color_rgb: [3]f32,
    texture_layer: f32,
    age_sec: f32,
    lifetime_sec: f32,
};

/// Deterministic 32-bit xorshift PRNG for particle bursts and mob wandering (zero global state).
fn nextRandU32(state: *u32) u32 {
    var x: u32 = state.*;
    if (x == 0) {
        x = 0x9E37_79B9;
    }
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state.* = x;
    return x;
}

fn nextRandF32(state: *u32) f32 {
    const bits: u32 = nextRandU32(state) & 0x00FF_FFFF;
    return _f32(bits) / _f32(@as(u32, 0x0100_0000));
}

fn nextRandSigned(state: *u32) f32 {
    return nextRandF32(state) * 2.0 - 1.0;
}

/// Resolve albedo tint RGB and texture layer for rendering a block type as a 3D drop or particle.
pub fn boxVisualForBlock(
    blocks: *const voxel.BlockRegistry,
    block_type: u16,
) BoxVisual {
    const app: meshing.FaceAppearance = meshing.appearanceForBlockFace(blocks, block_type, .up);
    const tint: [3]f32 = switch (app.tint) {
        .none => .{ 1.0, 1.0, 1.0 },
        .grass => .{ 0.56, 0.88, 0.40 },
        .foliage => .{ 0.42, 0.78, 0.34 },
        .water => .{ 0.24, 0.62, 0.94 },
    };
    return .{
        .tint = tint,
        .layer = _f32(app.texture_layer),
    };
}

/// Sample the top solid block surface Z near `(wx, wy, hint_z)` so mobs and drops stay grounded.
pub fn findGroundSurfaceZ(
    world: *const world_sim.ServerWorld,
    wx: i32,
    wy: i32,
    hint_z: i32,
) f64 {
    const z_top: i32 = hint_z + 10;
    const z_bot: i32 = hint_z - 16;
    var z: i32 = z_top;
    while (z >= z_bot) : (z -= 1) {
        const blk: voxel.Block = world.getLoadedBlock(wx, wy, z) orelse continue;
        const spec: voxel.BlockSpec = world.block_registry.blockSpec(blk.typ);
        if (spec.collides) {
            return _f64(z + 1);
        }
    }
    return _f64(world.terrain_generator.sampleColumn(wx, wy).surface_height + 1);
}

fn isSolidAt(world: *const world_sim.ServerWorld, wx: i32, wy: i32, wz: i32) bool {
    const blk: voxel.Block = world.getLoadedBlock(wx, wy, wz) orelse return false;
    return world.block_registry.blockSpec(blk.typ).collides;
}

fn isWaterAt(world: *const world_sim.ServerWorld, wx: i32, wy: i32, wz: i32) bool {
    const blk: voxel.Block = world.getLoadedBlock(wx, wy, wz) orelse return false;
    return world.block_registry.blockSpec(blk.typ).is_fluid;
}

fn findItemIdForBlock(item_reg: *const items.ItemRegistry, block_type: u16) u16 {
    var idx: usize = 0;
    while (idx < item_reg.specs.items.len) : (idx += 1) {
        const spec: items.BaseItemSpec = item_reg.specs.items[idx];
        if (spec.placed_block_type) |placed| {
            if (placed == block_type) {
                return @intCast(idx);
            }
        }
    }
    return item_reg.built_ins.cobblestone;
}

fn appendBox(
    out_boxes: []OrientedBoxInstance,
    io_count: *usize,
    box: OrientedBoxInstance,
) void {
    if (io_count.* >= out_boxes.len) {
        return;
    }
    out_boxes[io_count.*] = box;
    io_count.* += 1;
}

fn rotateYawPitchLocal(v: [3]f32, yaw: f32, pitch: f32) [3]f32 {
    const cp: f32 = cosRad(pitch);
    const sp: f32 = sinRad(pitch);
    const py: f32 = v[1] * cp - v[2] * sp;
    const pz: f32 = v[1] * sp + v[2] * cp;

    const cy: f32 = cosRad(yaw);
    const sy: f32 = sinRad(yaw);
    const rx: f32 = v[0] * cy - py * sy;
    const ry: f32 = v[0] * sy + py * cy;
    return .{ rx, ry, pz };
}

fn appendRotatedLocalBox(
    out_boxes: []OrientedBoxInstance,
    io_count: *usize,
    origin: [3]f32,
    yaw: f32,
    pitch: f32,
    local_offset: [3]f32,
    half_extents: [3]f32,
    rgb: [3]f32,
    layer: f32,
) void {
    const rot: [3]f32 = rotateYawPitchLocal(local_offset, yaw, pitch);
    appendBox(out_boxes, io_count, OrientedBoxInstance.fromYawPitch(
        .{ origin[0] + rot[0], origin[1] + rot[1], origin[2] + rot[2] },
        half_extents,
        yaw,
        pitch,
        rgb,
        layer,
    ));
}

fn appendPivotedLimbBox(
    out_boxes: []OrientedBoxInstance,
    io_count: *usize,
    origin: [3]f32,
    yaw: f32,
    pivot_local: [3]f32,
    limb_from_pivot: [3]f32,
    limb_pitch: f32,
    half_extents: [3]f32,
    rgb: [3]f32,
    layer: f32,
) void {
    const pivot_rot: [3]f32 = rotateYawPitchLocal(pivot_local, yaw, 0.0);
    const limb_rot: [3]f32 = rotateYawPitchLocal(limb_from_pivot, yaw, limb_pitch);
    appendBox(out_boxes, io_count, OrientedBoxInstance.fromYawPitch(
        .{
            origin[0] + pivot_rot[0] + limb_rot[0],
            origin[1] + pivot_rot[1] + limb_rot[1],
            origin[2] + pivot_rot[2] + limb_rot[2],
        },
        half_extents,
        yaw,
        limb_pitch,
        rgb,
        layer,
    ));
}

fn appendMobBoxes(
    mob: WorldMob,
    floating_origin: [3]i32,
    out_boxes: []OrientedBoxInstance,
    io_count: *usize,
) void {
    const base: [3]f32 = .{
        @floatCast(mob.world_pos[0] - _f64(floating_origin[0])),
        @floatCast(mob.world_pos[1] - _f64(floating_origin[1])),
        @floatCast(mob.world_pos[2] - _f64(floating_origin[2])),
    };
    const swing: f32 = sinRad(mob.stride_phase) * 0.42;

    switch (mob.kind) {
        .meadow_fox => {
            const fur: [3]f32 = .{ 0.88, 0.42, 0.14 };
            const cream: [3]f32 = .{ 0.96, 0.92, 0.84 };
            const dark: [3]f32 = .{ 0.16, 0.14, 0.16 };
            appendRotatedLocalBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                0.0,
                .{ 0.0, 0.0, 0.46 },
                .{ 0.22, 0.44, 0.20 },
                fur,
                -1.0,
            );
            appendRotatedLocalBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                0.0,
                .{ 0.0, 0.48, 0.62 },
                .{ 0.21, 0.22, 0.20 },
                fur,
                -1.0,
            );
            appendRotatedLocalBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                0.0,
                .{ 0.0, 0.70, 0.56 },
                .{ 0.11, 0.10, 0.09 },
                cream,
                -1.0,
            );
            appendRotatedLocalBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                0.0,
                .{ -0.14, 0.48, 0.86 },
                .{ 0.06, 0.05, 0.09 },
                dark,
                -1.0,
            );
            appendRotatedLocalBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                0.0,
                .{ 0.14, 0.48, 0.86 },
                .{ 0.06, 0.05, 0.09 },
                dark,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                .{ 0.0, -0.42, 0.46 },
                .{ 0.0, -0.22, 0.0 },
                -0.25,
                .{ 0.12, 0.24, 0.12 },
                fur,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                .{ 0.0, -0.42, 0.46 },
                .{ 0.0, -0.46, 0.0 },
                -0.25,
                .{ 0.10, 0.12, 0.10 },
                cream,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                .{ -0.14, 0.26, 0.34 },
                .{ 0.0, 0.0, -0.17 },
                swing,
                .{ 0.07, 0.07, 0.18 },
                dark,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                .{ 0.14, 0.26, 0.34 },
                .{ 0.0, 0.0, -0.17 },
                -swing,
                .{ 0.07, 0.07, 0.18 },
                dark,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                .{ -0.14, -0.26, 0.34 },
                .{ 0.0, 0.0, -0.17 },
                -swing,
                .{ 0.07, 0.07, 0.18 },
                dark,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                .{ 0.14, -0.26, 0.34 },
                .{ 0.0, 0.0, -0.17 },
                swing,
                .{ 0.07, 0.07, 0.18 },
                dark,
                -1.0,
            );
        },
        .forest_deer => {
            const coat: [3]f32 = .{ 0.66, 0.46, 0.28 };
            const belly: [3]f32 = .{ 0.88, 0.82, 0.72 };
            const antler: [3]f32 = .{ 0.86, 0.78, 0.62 };
            const hoof: [3]f32 = .{ 0.24, 0.18, 0.14 };
            appendRotatedLocalBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                0.0,
                .{ 0.0, 0.0, 0.96 },
                .{ 0.28, 0.56, 0.28 },
                coat,
                -1.0,
            );
            appendRotatedLocalBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                0.0,
                .{ 0.0, 0.0, 0.72 },
                .{ 0.22, 0.48, 0.08 },
                belly,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                .{ 0.0, 0.44, 1.12 },
                .{ 0.0, 0.04, 0.24 },
                -0.22,
                .{ 0.14, 0.16, 0.28 },
                coat,
                -1.0,
            );
            appendRotatedLocalBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                0.0,
                .{ 0.0, 0.62, 1.68 },
                .{ 0.17, 0.26, 0.16 },
                coat,
                -1.0,
            );
            appendRotatedLocalBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                0.0,
                .{ -0.16, 0.54, 1.98 },
                .{ 0.04, 0.04, 0.22 },
                antler,
                -1.0,
            );
            appendRotatedLocalBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                0.0,
                .{ 0.16, 0.54, 1.98 },
                .{ 0.04, 0.04, 0.22 },
                antler,
                -1.0,
            );
            appendRotatedLocalBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                0.0,
                .{ -0.24, 0.54, 2.04 },
                .{ 0.10, 0.04, 0.04 },
                antler,
                -1.0,
            );
            appendRotatedLocalBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                0.0,
                .{ 0.24, 0.54, 2.04 },
                .{ 0.10, 0.04, 0.04 },
                antler,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                .{ -0.18, 0.36, 0.76 },
                .{ 0.0, 0.0, -0.38 },
                swing * 0.85,
                .{ 0.07, 0.07, 0.40 },
                hoof,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                .{ 0.18, 0.36, 0.76 },
                .{ 0.0, 0.0, -0.38 },
                -swing * 0.85,
                .{ 0.07, 0.07, 0.40 },
                hoof,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                .{ -0.18, -0.36, 0.76 },
                .{ 0.0, 0.0, -0.38 },
                -swing * 0.85,
                .{ 0.07, 0.07, 0.40 },
                hoof,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                .{ 0.18, -0.36, 0.76 },
                .{ 0.0, 0.0, -0.38 },
                swing * 0.85,
                .{ 0.07, 0.07, 0.40 },
                hoof,
                -1.0,
            );
        },
        .voxel_explorer => {
            const tunic: [3]f32 = .{ 0.20, 0.54, 0.72 };
            const pants: [3]f32 = .{ 0.24, 0.28, 0.38 };
            const skin: [3]f32 = .{ 0.88, 0.72, 0.56 };
            const hair: [3]f32 = .{ 0.30, 0.20, 0.12 };
            const pack: [3]f32 = .{ 0.58, 0.38, 0.20 };
            appendRotatedLocalBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                0.0,
                .{ 0.0, 0.0, 1.06 },
                .{ 0.24, 0.14, 0.34 },
                tunic,
                -1.0,
            );
            appendRotatedLocalBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                0.0,
                .{ 0.0, -0.20, 1.08 },
                .{ 0.19, 0.10, 0.24 },
                pack,
                -1.0,
            );
            appendRotatedLocalBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                0.0,
                .{ 0.0, 0.0, 1.62 },
                .{ 0.21, 0.21, 0.21 },
                skin,
                -1.0,
            );
            appendRotatedLocalBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                0.0,
                .{ 0.0, -0.02, 1.78 },
                .{ 0.22, 0.22, 0.08 },
                hair,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                .{ -0.34, 0.0, 1.34 },
                .{ 0.0, 0.0, -0.28 },
                swing,
                .{ 0.09, 0.10, 0.30 },
                tunic,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                .{ 0.34, 0.0, 1.34 },
                .{ 0.0, 0.0, -0.28 },
                -swing,
                .{ 0.09, 0.10, 0.30 },
                tunic,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                .{ -0.11, 0.0, 0.72 },
                .{ 0.0, 0.0, -0.36 },
                -swing,
                .{ 0.10, 0.11, 0.36 },
                pants,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                base,
                mob.yaw_rad,
                .{ 0.11, 0.0, 0.72 },
                .{ 0.0, 0.0, -0.36 },
                swing,
                .{ 0.10, 0.11, 0.36 },
                pants,
                -1.0,
            );
        },
    }
}

/// Zero-global owner of all live client-side 3D creatures, dropped items, particles, and viewmodel state.
pub const WorldFxState = struct {
    allocator: Allocator,
    rng_state: u32 = 0xC0B7_2026,
    mobs: ArrayList(WorldMob) = .empty,
    drops: ArrayList(DroppedItemFx) = .empty,
    particles: ArrayList(VoxelParticle) = .empty,
    swing_progress: f32 = 0.0,
    walk_bob_phase: f32 = 0.0,
    walk_bob_blend: f32 = 0.0,
    collected_count_total: u64 = 0,

    pub fn init(allocator: Allocator, seed: u64) WorldFxState {
        const mixed: u32 = @truncate((seed ^ (seed >> 32)) *% 0x45D9_F3B);
        return .{
            .allocator = allocator,
            .rng_state = if (mixed != 0) mixed else 0xC0B7_2026,
        };
    }

    pub fn deinit(self: *WorldFxState) void {
        self.mobs.deinit(self.allocator);
        self.drops.deinit(self.allocator);
        self.particles.deinit(self.allocator);
    }

    pub fn clear(self: *WorldFxState) void {
        self.mobs.clearRetainingCapacity();
        self.drops.clearRetainingCapacity();
        self.particles.clearRetainingCapacity();
        self.swing_progress = 0.0;
        self.walk_bob_phase = 0.0;
        self.walk_bob_blend = 0.0;
    }

    /// Trigger the first-person held-item swing animation (called on block break / place).
    pub fn triggerSwing(self: *WorldFxState) void {
        self.swing_progress = 0.001;
    }

    /// Populate peaceful meadow wildlife and a few scenic dropped blocks around the spawn point.
    pub fn populateSpawnScene(
        self: *WorldFxState,
        world: *const world_sim.ServerWorld,
        item_reg: *const items.ItemRegistry,
        spawn_xy: [2]i32,
        spawn_z: i32,
    ) Allocator.Error!void {
        self.clear();

        // Spawn 5 articulated voxel creatures along the meadow vista in front of spawn (+Y).
        const offsets = [_][2]i32{
            .{ -3, 7 },
            .{ 1, 13 },
            .{ -6, 13 },
            .{ 7, 13 },
            .{ -1, 17 },
        };
        const kinds = [_]MobKind{
            .meadow_fox,
            .voxel_explorer,
            .forest_deer,
            .meadow_fox,
            .forest_deer,
        };

        for (offsets, kinds, 0..) |off, kind, idx| {
            const mx: i32 = spawn_xy[0] + off[0];
            const my: i32 = spawn_xy[1] + off[1];
            const ground_z: f64 = findGroundSurfaceZ(world, mx, my, spawn_z);
            const speed: f32 = switch (kind) {
                .meadow_fox => 1.65,
                .forest_deer => 1.30,
                .voxel_explorer => 1.05,
            };
            const initial_yaw: f32 = _f32(idx) * 1.15 - 0.8;
            try self.mobs.append(self.allocator, .{
                .kind = kind,
                .world_pos = .{ _f64(mx) + 0.5, _f64(my) + 0.5, ground_z },
                .home_xy = .{ _f64(mx) + 0.5, _f64(my) + 0.5 },
                .yaw_rad = initial_yaw,
                .target_yaw_rad = initial_yaw,
                .move_speed = speed,
                .stride_phase = _f32(idx) * 1.4,
                .wander_timer = 1.5 + _f32(idx) * 0.7,
                .seed = 0x1001 +% _u32(idx) *% 997,
            });
        }

        // Place 3 gleaming spinning collectible block drops near the scenic pond / pavilion.
        const b_items: items.BuiltInItems = item_reg.built_ins;
        const b_blocks: voxel.BuiltInBlocks = world.block_registry.built_ins;
        const demo_drops = [_]struct { dx: i32, dy: i32, item_id: u16, blk: u16 }{
            .{ .dx = -2, .dy = 5, .item_id = b_items.gold_ingot, .blk = b_blocks.gold_ore },
            .{ .dx = 1, .dy = 6, .item_id = b_items.oak_planks, .blk = b_blocks.oak_planks },
            .{ .dx = 2, .dy = 8, .item_id = b_items.glass, .blk = b_blocks.glass },
        };
        for (demo_drops, 0..) |d, idx| {
            const gx: i32 = spawn_xy[0] + d.dx;
            const gy: i32 = spawn_xy[1] + d.dy;
            const gz: f64 = findGroundSurfaceZ(world, gx, gy, spawn_z);
            try self.drops.append(self.allocator, .{
                .world_pos = .{ _f64(gx) + 0.5, _f64(gy) + 0.5, gz + 0.36 },
                .vel = .{ 0.0, 0.0, 0.0 },
                .item_id = d.item_id,
                .block_type = d.blk,
                .count = 1,
                .age_sec = _f32(idx) * 0.7,
                .spin_phase = _f32(idx) * 1.2,
            });
        }
    }

    /// Emit a lively burst of miniature tumbling voxel shards at `(wx, wy, wz)` when a block breaks.
    pub fn spawnBlockBreakBurst(
        self: *WorldFxState,
        blocks: *const voxel.BlockRegistry,
        wx: i32,
        wy: i32,
        wz: i32,
        block_type: u16,
        shard_count: u32,
    ) Allocator.Error!void {
        const vis: BoxVisual = boxVisualForBlock(blocks, block_type);
        var i: u32 = 0;
        while (i < shard_count) : (i += 1) {
            if (self.particles.items.len >= 384) {
                _ = self.particles.orderedRemove(0);
            }
            const ox: f64 = _f64(wx) + 0.18 + _f64(nextRandF32(&self.rng_state)) * 0.64;
            const oy: f64 = _f64(wy) + 0.18 + _f64(nextRandF32(&self.rng_state)) * 0.64;
            const oz: f64 = _f64(wz) + 0.18 + _f64(nextRandF32(&self.rng_state)) * 0.64;
            const vx: f32 = nextRandSigned(&self.rng_state) * 2.8;
            const vy: f32 = nextRandSigned(&self.rng_state) * 2.8;
            const vz: f32 = 1.8 + nextRandF32(&self.rng_state) * 3.4;
            const half_size: f32 = 0.045 + nextRandF32(&self.rng_state) * 0.045;
            try self.particles.append(self.allocator, .{
                .world_pos = .{ ox, oy, oz },
                .vel = .{ vx, vy, vz },
                .half_size = half_size,
                .yaw_rad = nextRandF32(&self.rng_state) * 2.0 * pi,
                .pitch_rad = nextRandF32(&self.rng_state) * 2.0 * pi,
                .spin_yaw = nextRandSigned(&self.rng_state) * 7.5,
                .spin_pitch = nextRandSigned(&self.rng_state) * 7.5,
                .color_rgb = vis.tint,
                .texture_layer = vis.layer,
                .age_sec = 0.0,
                .lifetime_sec = 0.55 + nextRandF32(&self.rng_state) * 0.55,
            });
        }
    }

    /// Spawn a spinning collectible 3D block drop from a broken voxel at `(wx, wy, wz)`.
    pub fn spawnDroppedBlock(
        self: *WorldFxState,
        item_reg: *const items.ItemRegistry,
        wx: i32,
        wy: i32,
        wz: i32,
        block_type: u16,
    ) Allocator.Error!void {
        if (self.drops.items.len >= 96) {
            _ = self.drops.orderedRemove(0);
        }
        const matched_item: u16 = findItemIdForBlock(item_reg, block_type);
        try self.drops.append(self.allocator, .{
            .world_pos = .{ _f64(wx) + 0.5, _f64(wy) + 0.5, _f64(wz) + 0.45 },
            .vel = .{
                nextRandSigned(&self.rng_state) * 1.4,
                nextRandSigned(&self.rng_state) * 1.4,
                3.2,
            },
            .item_id = matched_item,
            .block_type = block_type,
            .count = 1,
            .age_sec = 0.0,
            .spin_phase = nextRandF32(&self.rng_state) * 2.0 * pi,
        });
    }

    /// Advance all creatures, dropped items, particles, and viewmodel swing/bob state by `dt` seconds.
    pub fn step(
        self: *WorldFxState,
        world: *const world_sim.ServerWorld,
        item_reg: *const items.ItemRegistry,
        player_world_pos: [3]f64,
        player_horiz_speed: f32,
        player_grounded: bool,
        player_inv: ?*items.Inventory,
        dt: f32,
    ) void {
        // 1. First-person walk bob & swing progress.
        const moving: bool = player_grounded and player_horiz_speed > 0.25;
        const target_bob: f32 = if (moving) clamp01(player_horiz_speed / 4.5) else 0.0;
        self.walk_bob_blend += (target_bob - self.walk_bob_blend) * clamp01(dt * 10.0);
        if (self.walk_bob_blend > 0.01) {
            self.walk_bob_phase += dt * (7.2 + player_horiz_speed * 0.65);
        }
        if (self.swing_progress > 0.0) {
            self.swing_progress += dt * 4.6;
            if (self.swing_progress >= 1.0) {
                self.swing_progress = 0.0;
            }
        }

        // 2. Step articulated voxel mobs patrolling smoothly across dry terrain.
        for (self.mobs.items) |*mob| {
            mob.wander_timer -= dt;
            if (mob.wander_timer <= 0.0) {
                mob.wander_timer = 2.4 + nextRandF32(&mob.seed) * 3.0;
                const dx_home: f32 = @floatCast(mob.home_xy[0] - mob.world_pos[0]);
                const dy_home: f32 = @floatCast(mob.home_xy[1] - mob.world_pos[1]);
                const home_dist_sq: f32 = dx_home * dx_home + dy_home * dy_home;
                if (home_dist_sq > 64.0) {
                    mob.target_yaw_rad = atan2Rad(dy_home, dx_home) - pi * 0.5;
                } else {
                    mob.target_yaw_rad = nextRandSigned(&mob.seed) * pi;
                }
            }

            // Smooth shortest-angle yaw interpolation.
            var diff: f32 = mob.target_yaw_rad - mob.yaw_rad;
            while (diff > pi) {
                diff -= 2.0 * pi;
            }
            while (diff < -pi) {
                diff += 2.0 * pi;
            }
            mob.yaw_rad += diff * clamp01(dt * 3.5);

            // Forward direction for yaw=0 is +Y (`(-sin(yaw), cos(yaw))`).
            const fwd_x: f32 = -sinRad(mob.yaw_rad);
            const fwd_y: f32 = cosRad(mob.yaw_rad);
            const next_x: f64 = mob.world_pos[0] + _f64(fwd_x * mob.move_speed * dt);
            const next_y: f64 = mob.world_pos[1] + _f64(fwd_y * mob.move_speed * dt);
            const nbx: i32 = @floor(next_x);
            const nby: i32 = @floor(next_y);
            const cur_bz: i32 = @floor(mob.world_pos[2]);
            const next_ground_z: f64 = findGroundSurfaceZ(world, nbx, nby, cur_bz);
            const next_gz_i: i32 = @floor(next_ground_z);
            const step_delta: f64 = next_ground_z - mob.world_pos[2];
            const water_ahead: bool = isWaterAt(world, nbx, nby, next_gz_i);
            const can_step: bool = step_delta <= 1.25 and step_delta >= -2.0 and !water_ahead;

            if (can_step) {
                mob.world_pos[0] = next_x;
                mob.world_pos[1] = next_y;
                mob.world_pos[2] += (next_ground_z - mob.world_pos[2]) * _f64(clamp01(dt * 12.0));
                mob.stride_phase += dt * mob.move_speed * 4.4;
            } else {
                // Gently turn around obstacles, cliffs, and water edges.
                mob.target_yaw_rad += pi * 0.65;
                mob.wander_timer = 1.2;
            }
        }

        // 3. Step spinning 3D dropped items (gravity, bounce, magnetic pickup into inventory).
        var d_idx: usize = 0;
        while (d_idx < self.drops.items.len) {
            var drop: *DroppedItemFx = &self.drops.items[d_idx];
            drop.age_sec += dt;
            drop.spin_phase += dt * 2.1;

            drop.vel[2] -= 16.0 * dt;
            drop.world_pos[0] += _f64(drop.vel[0] * dt);
            drop.world_pos[1] += _f64(drop.vel[1] * dt);
            drop.world_pos[2] += _f64(drop.vel[2] * dt);

            const bx: i32 = @floor(drop.world_pos[0]);
            const by: i32 = @floor(drop.world_pos[1]);
            const bz: i32 = @floor(drop.world_pos[2] - 0.36);
            if (isSolidAt(world, bx, by, bz) and drop.vel[2] <= 0.0) {
                drop.world_pos[2] = _f64(bz + 1) + 0.36;
                drop.vel[2] = 0.0;
                drop.vel[0] *= 0.68;
                drop.vel[1] *= 0.68;
            }

            // Magnetic pickup into player inventory once drop is older than 0.45 s.
            const dx_p: f32 = @floatCast(player_world_pos[0] - drop.world_pos[0]);
            const dy_p: f32 = @floatCast(player_world_pos[1] - drop.world_pos[1]);
            const dz_p: f32 = @floatCast((player_world_pos[2] + 0.9) - drop.world_pos[2]);
            const dist: f32 = sqrt(dx_p * dx_p + dy_p * dy_p + dz_p * dz_p);
            const can_collect: bool = drop.age_sec > 0.45 and player_inv != null;
            if (can_collect and dist < 2.2) {
                const pull: f32 = clamp01(dt * 8.0);
                drop.world_pos[0] += _f64(dx_p * pull);
                drop.world_pos[1] += _f64(dy_p * pull);
                drop.world_pos[2] += _f64(dz_p * pull);
            }
            if (can_collect and dist < 0.72) {
                const leftover: u16 = player_inv.?.insertStack(
                    item_reg,
                    items.ItemStack.fromBaseItem(drop.item_id, drop.count),
                );
                if (leftover == 0) {
                    self.collected_count_total += drop.count;
                    _ = self.drops.swapRemove(d_idx);
                    continue;
                }
            }
            d_idx += 1;
        }

        // 4. Step block-break voxel shard particles (gravity, ground bounce, shrink/expire).
        var p_idx: usize = 0;
        while (p_idx < self.particles.items.len) {
            var pt: *VoxelParticle = &self.particles.items[p_idx];
            pt.age_sec += dt;
            if (pt.age_sec >= pt.lifetime_sec) {
                _ = self.particles.swapRemove(p_idx);
                continue;
            }
            pt.vel[2] -= 18.0 * dt;
            pt.world_pos[0] += _f64(pt.vel[0] * dt);
            pt.world_pos[1] += _f64(pt.vel[1] * dt);
            pt.world_pos[2] += _f64(pt.vel[2] * dt);
            pt.yaw_rad += pt.spin_yaw * dt;
            pt.pitch_rad += pt.spin_pitch * dt;

            const bx: i32 = @floor(pt.world_pos[0]);
            const by: i32 = @floor(pt.world_pos[1]);
            const bz: i32 = @floor(pt.world_pos[2] - _f64(pt.half_size));
            if (isSolidAt(world, bx, by, bz) and pt.vel[2] < 0.0) {
                pt.world_pos[2] = _f64(bz + 1) + _f64(pt.half_size);
                pt.vel[2] = -pt.vel[2] * 0.35;
                pt.vel[0] *= 0.65;
                pt.vel[1] *= 0.65;
            }
            p_idx += 1;
        }
    }

    /// Emit all world-space 3D oriented boxes (mobs, spinning drops, particles, 3D wooden signs)
    /// in floating-origin local coordinates into `out_boxes`, returning the instance count written.
    pub fn buildWorldBoxInstances(
        self: *const WorldFxState,
        world: *const world_sim.ServerWorld,
        floating_origin: [3]i32,
        out_boxes: []OrientedBoxInstance,
    ) u32 {
        var count: usize = 0;

        // 1. Articulated voxel wildlife & explorers.
        for (self.mobs.items) |mob| {
            appendMobBoxes(mob, floating_origin, out_boxes, &count);
        }

        // 2. Spinning, bobbing 3D textured dropped items.
        for (self.drops.items) |drop| {
            if (count >= out_boxes.len) {
                break;
            }
            const vis: BoxVisual = boxVisualForBlock(world.block_registry, drop.block_type);
            const bob: f32 = sinRad(drop.age_sec * 3.0 + drop.spin_phase) * 0.07;
            const lx: f32 = @floatCast(drop.world_pos[0] - _f64(floating_origin[0]));
            const ly: f32 = @floatCast(drop.world_pos[1] - _f64(floating_origin[1]));
            const lz: f32 = @floatCast(drop.world_pos[2] - _f64(floating_origin[2]));
            out_boxes[count] = OrientedBoxInstance.fromYawPitch(
                .{ lx, ly, lz + bob },
                .{ 0.16, 0.16, 0.16 },
                drop.spin_phase,
                0.24,
                vis.tint,
                vis.layer,
            );
            count += 1;
        }

        // 3. Tumbling miniature textured voxel break particles.
        for (self.particles.items) |pt| {
            if (count >= out_boxes.len) {
                break;
            }
            const life_rem: f32 = clamp01(1.0 - pt.age_sec / @max(pt.lifetime_sec, 0.01));
            const s: f32 = pt.half_size * (0.35 + 0.65 * life_rem);
            const lx: f32 = @floatCast(pt.world_pos[0] - _f64(floating_origin[0]));
            const ly: f32 = @floatCast(pt.world_pos[1] - _f64(floating_origin[1]));
            const lz: f32 = @floatCast(pt.world_pos[2] - _f64(floating_origin[2]));
            out_boxes[count] = OrientedBoxInstance.fromYawPitch(
                .{ lx, ly, lz },
                .{ s, s, s },
                pt.yaw_rad,
                pt.pitch_rad,
                pt.color_rgb,
                pt.texture_layer,
            );
            count += 1;
        }

        // 4. 3D wooden signposts from `ServerWorld.block_entities`.
        const plank_layer: f32 = _f32(@backingInt(meshing.BlockTextureLayer.oak_planks));
        const bark_layer: f32 = _f32(@backingInt(meshing.BlockTextureLayer.oak_bark));
        var be_iter: AutoHashMapUnmanaged([3]i32, items.BlockEntityData).Iterator =
            world.block_entities.entities.iterator();
        while (be_iter.next()) |entry| {
            if (entry.value_ptr.* != .sign) {
                continue;
            }
            const pos: [3]i32 = entry.key_ptr.*;
            const sx: f32 = _f32(pos[0] - floating_origin[0]) + 0.5;
            const sy: f32 = _f32(pos[1] - floating_origin[1]) + 0.5;
            const sz: f32 = _f32(pos[2] - floating_origin[2]);
            appendBox(out_boxes, &count, OrientedBoxInstance.fromYawPitch(
                .{ sx, sy, sz + 0.42 },
                .{ 0.06, 0.06, 0.42 },
                0.0,
                0.0,
                .{ 0.86, 0.78, 0.68 },
                bark_layer,
            ));
            appendBox(out_boxes, &count, OrientedBoxInstance.fromYawPitch(
                .{ sx, sy, sz + 0.86 },
                .{ 0.46, 0.05, 0.24 },
                0.35,
                0.0,
                .{ 1.0, 0.96, 0.88 },
                plank_layer,
            ));
            appendBox(out_boxes, &count, OrientedBoxInstance.fromYawPitch(
                .{ sx + 0.018, sy - 0.048, sz + 0.86 },
                .{ 0.39, 0.012, 0.18 },
                0.35,
                0.0,
                .{ 0.92, 0.87, 0.74 },
                -1.0,
            ));
        }

        return @intCast(count);
    }

    /// Emit camera-space 3D boxes for the player's currently held hotbar item (articulated forged
    /// pickaxe or textured 3D voxel block) to render inside the `0.0..0.001` depth slice.
    pub fn buildHeldItemInstances(
        self: *const WorldFxState,
        blocks: *const voxel.BlockRegistry,
        item_reg: *const items.ItemRegistry,
        held_stack: items.ItemStack,
        out_boxes: []OrientedBoxInstance,
    ) u32 {
        var count: usize = 0;

        // Smooth figure-8 walk bob + dynamic LMB/RMB swing arc.
        const bob_x: f32 = cosRad(self.walk_bob_phase) * 0.022 * self.walk_bob_blend;
        const bob_z: f32 = @abs(sinRad(self.walk_bob_phase)) * 0.020 * self.walk_bob_blend;
        const swing_arc: f32 = if (self.swing_progress > 0.0) sinRad(self.swing_progress * pi) else 0.0;

        const base_x: f32 = 0.44 + bob_x - swing_arc * 0.16;
        const base_y: f32 = 0.80 + swing_arc * 0.12;
        const base_z: f32 = -0.34 + bob_z - swing_arc * 0.10;
        const base_yaw: f32 = -0.52 + swing_arc * 0.42;
        const base_pitch: f32 = -0.18 - swing_arc * 0.88;

        switch (held_stack.payload) {
            .procedural_tool => {
                // Iconic angled 3D Forged Pickaxe: oak shaft, gold collar, curved twin-tip steel head.
                const pick_yaw: f32 = -1.12 + swing_arc * 0.55;
                const pick_pitch: f32 = -0.26 - swing_arc * 0.92;
                appendRotatedLocalBox(
                    out_boxes,
                    &count,
                    .{ base_x, base_y, base_z },
                    pick_yaw,
                    pick_pitch,
                    .{ 0.0, 0.0, 0.02 },
                    .{ 0.022, 0.022, 0.25 },
                    .{ 0.78, 0.56, 0.34 },
                    _f32(@backingInt(meshing.BlockTextureLayer.oak_planks)),
                );
                appendRotatedLocalBox(
                    out_boxes,
                    &count,
                    .{ base_x, base_y, base_z },
                    pick_yaw,
                    pick_pitch,
                    .{ 0.0, 0.0, 0.22 },
                    .{ 0.042, 0.042, 0.036 },
                    .{ 0.94, 0.78, 0.28 },
                    -1.0,
                );
                appendRotatedLocalBox(
                    out_boxes,
                    &count,
                    .{ base_x, base_y, base_z },
                    pick_yaw,
                    pick_pitch,
                    .{ 0.0, 0.0, 0.26 },
                    .{ 0.030, 0.145, 0.036 },
                    .{ 0.76, 0.81, 0.88 },
                    -1.0,
                );
                appendRotatedLocalBox(
                    out_boxes,
                    &count,
                    .{ base_x, base_y, base_z },
                    pick_yaw,
                    pick_pitch,
                    .{ 0.0, 0.19, 0.21 },
                    .{ 0.024, 0.068, 0.026 },
                    .{ 0.88, 0.92, 0.98 },
                    -1.0,
                );
                appendRotatedLocalBox(
                    out_boxes,
                    &count,
                    .{ base_x, base_y, base_z },
                    pick_yaw,
                    pick_pitch,
                    .{ 0.0, -0.19, 0.21 },
                    .{ 0.024, 0.068, 0.026 },
                    .{ 0.66, 0.72, 0.80 },
                    -1.0,
                );
            },
            .base_item => |item_id| {
                const spec: items.BaseItemSpec = item_reg.specOf(item_id);
                if (spec.placed_block_type) |blk_type| {
                    const vis: BoxVisual = boxVisualForBlock(blocks, blk_type);
                    const is_torch: bool = blk_type == blocks.built_ins.torch;
                    if (is_torch) {
                        appendRotatedLocalBox(
                            out_boxes,
                            &count,
                            .{ base_x, base_y, base_z },
                            base_yaw,
                            base_pitch,
                            .{ 0.0, 0.0, 0.0 },
                            .{ 0.032, 0.032, 0.16 },
                            .{ 0.85, 0.64, 0.38 },
                            _f32(@backingInt(meshing.BlockTextureLayer.oak_bark)),
                        );
                        appendRotatedLocalBox(
                            out_boxes,
                            &count,
                            .{ base_x, base_y, base_z },
                            base_yaw,
                            base_pitch,
                            .{ 0.0, 0.0, 0.18 },
                            .{ 0.044, 0.044, 0.048 },
                            .{ 1.0, 0.84, 0.32 },
                            -1.0,
                        );
                    } else {
                        appendBox(out_boxes, &count, OrientedBoxInstance.fromYawPitch(
                            .{ base_x, base_y, base_z + 0.04 },
                            .{ 0.145, 0.145, 0.145 },
                            base_yaw - 0.15,
                            base_pitch + 0.20,
                            vis.tint,
                            vis.layer,
                        ));
                    }
                } else {
                    const col: [3]f32 = if (item_id == item_reg.built_ins.gold_ingot)
                        .{ 0.96, 0.78, 0.26 }
                    else if (item_id == item_reg.built_ins.iron_ingot)
                        .{ 0.80, 0.84, 0.88 }
                    else
                        .{ 0.34, 0.34, 0.38 };
                    appendBox(out_boxes, &count, OrientedBoxInstance.fromYawPitch(
                        .{ base_x, base_y, base_z + 0.02 },
                        .{ 0.11, 0.06, 0.045 },
                        base_yaw,
                        base_pitch + 0.25,
                        col,
                        -1.0,
                    ));
                }
            },
            .empty => {
                appendBox(out_boxes, &count, OrientedBoxInstance.fromYawPitch(
                    .{ base_x + 0.05, base_y - 0.06, base_z - 0.04 },
                    .{ 0.075, 0.18, 0.075 },
                    base_yaw + 0.12,
                    base_pitch - 0.10,
                    .{ 0.86, 0.68, 0.54 },
                    -1.0,
                ));
            },
        }

        return @intCast(count);
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

test "WorldFxState spawns particles, updates mobs/drops, collects magnetic drops, and emits held tool boxes" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    try block_reg.registerBuiltInBlocks();

    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    try item_reg.registerBuiltInItems(&block_reg);

    var world: world_sim.ServerWorld = .init(testing_allocator, 12345, &block_reg, &item_reg);
    defer world.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(testing_allocator);
    defer vfs.deinit();
    _ = try world.getOrGenerateChunk(&vfs, .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 });
    try world.block_entities.putSign(.{ 2, 3, 20 }, "Welcome to Cubyz");

    const player: *world_sim.PlayerRecord = try world.addPlayer("Tester");
    const inv: *items.Inventory = world.inventories.get(player.inventory_id).?;

    var fx: WorldFxState = .init(testing_allocator, 99);
    defer fx.deinit();

    try fx.populateSpawnScene(&world, &item_reg, .{ 8, 8 }, 24);
    try expectEqual(@as(usize, 5), fx.mobs.items.len);
    try expectEqual(@as(usize, 3), fx.drops.items.len);

    try fx.spawnBlockBreakBurst(&block_reg, 4, 4, 24, block_reg.built_ins.stone, 12);
    try expectEqual(@as(usize, 12), fx.particles.items.len);

    // Trigger swing and advance time so particles decay and mobs stride.
    fx.triggerSwing();
    var step_i: usize = 0;
    while (step_i < 20) : (step_i += 1) {
        fx.step(&world, &item_reg, .{ 100.0, 100.0, 30.0 }, 3.5, true, inv, 0.05);
    }
    try expect(fx.particles.items.len < 12);

    // Move player directly onto the first drop -> magnetic pickup inserts into inventory.
    const target_pos: [3]f64 = fx.drops.items[0].world_pos;
    const before_drops: usize = fx.drops.items.len;
    step_i = 0;
    while (step_i < 20) : (step_i += 1) {
        fx.step(&world, &item_reg, target_pos, 0.0, true, inv, 0.05);
    }
    try expect(fx.drops.items.len < before_drops);
    try expect(fx.collected_count_total >= 1);

    // Emit world boxes (mobs + drops + 3D sign) and held pickaxe boxes.
    var world_boxes: [max_world_boxes]OrientedBoxInstance = undefined;
    const world_count: u32 = fx.buildWorldBoxInstances(&world, .{ 0, 0, 0 }, &world_boxes);
    try expect(world_count > 30);

    const pickaxe: items.ProceduralTool = item_reg.forgeTool(
        0xABC,
        item_reg.built_ins.iron_ingot,
        item_reg.built_ins.stick,
        item_reg.built_ins.stick,
    );
    var held_boxes: [max_held_boxes]OrientedBoxInstance = undefined;
    const held_count: u32 = fx.buildHeldItemInstances(
        &block_reg,
        &item_reg,
        items.ItemStack.fromTool(pickaxe),
        &held_boxes,
    );
    try expectEqual(@as(u32, 5), held_count);
}
