//! Cubyz 3D Entities, Dropped Items, Break Particles, 3D Signs & Held Viewmodel
//! (examples/cubyz/entities_fx.zig)
//!
//! Think of this file as the home for everything that moves, bobs, tumbles, or swings on top of
//! the static voxel terrain. Rather than dragging in a separate skeletal mesh format, every dynamic
//! visual in Cubyz is built from instanced 64-byte `OrientedBoxInstance` primitives that `renderer.zig`
//! draws in one batch through `entity_box_vs.zig` / `entity_box_fs.zig`:
//!   - `WorldMob`: articulated voxel meadow creatures (foxes, deer, wandering explorers) that
//!     patrol dry terrain with smooth stride animations;
//!   - `DroppedItemFx`: spinning, bobbing miniature textured block drops spawned on block breaks,
//!     settling onto ground and magnetically flying into the player's inventory;
//!   - `VoxelParticle`: short-lived gravity + bounce shards bursting out when blocks break or place;
//!   - 3D wooden signposts materialized straight out of `world_sim.ServerWorld.block_entities`;
//!   - First-person held item / forged procedural pickaxe emitted in camera space for `renderer.zig`'s
//!     `0.0..0.001` depth-sliced viewport so your pickaxe never clips into walls you stand against.
//!
//! `physics.zig` also reuses `OrientedBoxInstance` and `boxVisualForBlock` when rendering dynamic
//! rigid-body crates, barrels, and minecarts, so all dynamic 3D boxes share a single GPU pipeline.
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
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const _f64 = zm._f64;
const atan2Rad = zm.atan2Rad;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const pi = zm.pi;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const _u32 = zm._u32;
const vec = zm.vec;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

/// Per-frame instance caps matching the storage buffers allocated by `WorldRenderer` in `renderer.zig`.
pub const max_world_boxes: usize = 4096;
pub const max_held_boxes: usize = 64;

/// Dynamic viewmodel feedback passed from `BackcountryState` into `buildHeldItemInstances`
/// (live spring-damped compass needle yaw, active trail-flag color, and match/bow-drill flare state).
pub const HeldItemVisualState = struct {
    compass_needle_rel_yaw: f32 = 0.0,
    active_flag_color: u8 = 0,
    match_flare_t: f32 = 0.0,
    bow_drill_t: f32 = 0.0,
};

/// GPU-ready 64-byte oriented box descriptor matching `entity_box_vs.zig` (`4 x vec4<f32>`).
///
/// Built both here (for mobs, drops, particles, signs, and held tools), in `physics.zig` (for
/// rigid-body crates, arches, boats, and minecarts), and in `backcountry.zig` (for firewood,
/// flames, cooking food, trail flags, cairns, and smoke), then uploaded to the GPU each frame by
/// `WorldRenderer.renderWorld` (`renderer.zig`). Using a full unit quaternion `(x, y, z, w)`
/// means arbitrary tumbling physics bodies render cleanly with zero gimbal lock.
pub const OrientedBoxInstance = extern struct {
    /// xyz = box center (floating-origin local space for world pass; camera space for held pass).
    center_pad: [4]f32,
    /// xyz = box half-extents in meters, w = optional HDR emissive boost (0 = standard lit surface).
    half_pad: [4]f32,
    /// xyzw = unit quaternion orientation `(x, y, z, w)`.
    quat: [4]f32,
    /// rgb = surface albedo or texture tint in linear [0, 1],
    /// w   = `BlockTextureLayer` index (>= 0) or `-1.0` for solid untextured albedo.
    color_layer: [4]f32,

    /// Build an instance directly from a center and unit quaternion `(x, y, z, w)`.
    /// Called by `physics.VoxelPhysicsWorld.emitDynamicBodyInstances` for simulated rigid bodies
    /// and by `appendMobBodyBox` / `appendPivotedLimbBox` below using precomputed mob trig bases.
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

    /// Build a full-quaternion instance carrying an HDR emissive boost in `half_pad[3]`
    /// (used by `backcountry.zig` for blooming flame tongues, glowing char crusts, and sparks).
    pub fn fromQuatEmissive(
        center: [3]f32,
        half_extents: [3]f32,
        q: [4]f32,
        rgb: [3]f32,
        layer: f32,
        emissive_boost: f32,
    ) OrientedBoxInstance {
        return .{
            .center_pad = .{ center[0], center[1], center[2], 0.0 },
            .half_pad = .{ half_extents[0], half_extents[1], half_extents[2], emissive_boost },
            .quat = q,
            .color_layer = .{ rgb[0], rgb[1], rgb[2], layer },
        };
    }

    /// Build an instance from a Z-up yaw followed by a local-X pitch (`q = q_yaw * q_pitch`).
    /// Handy for spinning item drops, tumbling particles, wooden signs, and held-item pieces that
    /// are naturally animated with Euler angles rather than full rigid-body quaternions.
    pub fn fromYawPitch(
        center: [3]f32,
        half_extents: [3]f32,
        yaw: f32,
        pitch: f32,
        rgb: [3]f32,
        layer: f32,
    ) OrientedBoxInstance {
        return fromYawPitchEmissive(center, half_extents, yaw, pitch, rgb, layer, 0.0);
    }

    /// Build a yaw+pitch instance carrying an HDR emissive boost in `half_pad[3]`.
    pub fn fromYawPitchEmissive(
        center: [3]f32,
        half_extents: [3]f32,
        yaw: f32,
        pitch: f32,
        rgb: [3]f32,
        layer: f32,
        emissive_boost: f32,
    ) OrientedBoxInstance {
        const hy: f32 = yaw * 0.5;
        const hp: f32 = pitch * 0.5;
        const cz: f32 = cosRad(hy);
        const sz: f32 = sinRad(hy);
        const cx: f32 = cosRad(hp);
        const sx: f32 = sinRad(hp);
        return .{
            .center_pad = .{ center[0], center[1], center[2], 0.0 },
            .half_pad = .{ half_extents[0], half_extents[1], half_extents[2], emissive_boost },
            .quat = .{ cz * sx, sz * sx, sz * cx, cz * cx },
            .color_layer = .{ rgb[0], rgb[1], rgb[2], layer },
        };
    }
};

/// Resolved tint RGB and texture array layer for rendering a block type as a textured 3D box.
pub const BoxVisual = struct {
    tint: [3]f32,
    layer: f32,
};

/// Species archetypes for the peaceful articulated voxel wildlife and explorers roaming spawn.
pub const MobKind = enum(u8) {
    meadow_fox,
    forest_deer,
    voxel_explorer,
};

/// One articulated 3D voxel creature strolling across the terrain.
/// Stepped every frame by `WorldFxState.step` and turned into 8..12 limb boxes by `appendMobBoxes`.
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

/// One spinning, bobbing miniature textured block drop resting in the world until the player walks
/// close enough to magnetically scoop it into their inventory.
pub const DroppedItemFx = struct {
    world_pos: [3]f64,
    vel: [3]f32,
    item_id: u16,
    block_type: u16,
    count: u16,
    age_sec: f32 = 0.0,
    spin_phase: f32 = 0.0,
};

/// One short-lived tumbling voxel shard emitted in a burst when breaking or placing a block.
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

/// Tiny deterministic 32-bit xorshift PRNG for particle bursts and mob wandering.
/// Takes an explicit `*u32` state so every `WorldFxState` and `WorldMob` stays deterministic with
/// zero shared global RNG state.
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

/// Uniform pseudo-random float in `[0, 1)` built from the low 24 bits of `nextRandU32`.
fn nextRandF32(state: *u32) f32 {
    const bits: u32 = nextRandU32(state) & 0x00FF_FFFF;
    return _f32(bits) / _f32(@as(u32, 0x0100_0000));
}

/// Uniform pseudo-random float in `[-1, 1)` for symmetric scatter velocities and wander angles.
fn nextRandSigned(state: *u32) f32 {
    return nextRandF32(state) * 2.0 - 1.0;
}

/// Resolve the albedo tint RGB and texture-array layer for drawing `block_type` as a 3D box.
/// Called by `spawnBlockBreakBurst`, `buildWorldBoxInstances`, `buildHeldItemInstances`, and also
/// by `physics.VoxelPhysicsWorld.emitDynamicBodyInstances` (`physics.zig`) so falling voxel debris
/// matches the terrain textures it came from.
pub fn boxVisualForBlock(
    block_registry: *const voxel.BlockRegistry,
    block_type: u16,
) BoxVisual {
    const appearance: meshing.FaceAppearance = meshing.appearanceForBlockFace(block_registry, block_type, .up);
    const tint: [3]f32 = switch (appearance.tint) {
        .none => .{ 1.0, 1.0, 1.0 },
        .grass => .{ 0.56, 0.88, 0.40 },
        .foliage => .{ 0.42, 0.78, 0.34 },
        .water => .{ 0.24, 0.62, 0.94 },
    };
    return .{
        .tint = tint,
        .layer = _f32(appearance.texture_layer),
    };
}

/// Find the top solid walkable surface Z near `(world_x, world_y, hint_z)`, skipping tree leaf
/// canopies so wildlife, dropped items, and spawn props land on actual ground instead of treetops.
///
/// Called by `populateSpawnScene` here, by `physics.VoxelPhysicsWorld.populateSpawnSandbox`, and by
/// `ClientApp.buildSpawnShowcase` in `cubyz.zig` when placing the pond, pavilion, and welcome
/// signpost. Falls back to the analytical terrain height if the column's chunks are not loaded yet.
pub fn findGroundSurfaceZ(
    world: *const world_sim.ServerWorld,
    world_x: i32,
    world_y: i32,
    hint_z: i32,
) f64 {
    const leaves_type: u16 = world.block_registry.built_ins.oak_leaves;
    const scan_top_z: i32 = hint_z + 10;
    const scan_bottom_z: i32 = hint_z - 16;
    var scan_z: i32 = scan_top_z;
    while (scan_z >= scan_bottom_z) : (scan_z -= 1) {
        const block: voxel.Block = world.getLoadedBlock(world_x, world_y, scan_z) orelse continue;
        if (block.typ == leaves_type) {
            continue;
        }
        const spec: voxel.BlockSpec = world.block_registry.blockSpec(block.typ);
        if (spec.collides) {
            return _f64(scan_z + 1);
        }
    }
    return _f64(world.terrain_generator.sampleColumn(world_x, world_y).surface_height + 1);
}

/// Fast narrow ground scan (`[hint_z + 2 .. hint_z - 3]`) called every frame by `WorldFxState.step`
/// for walking mobs taking small horizontal steps. Drops back to the wider `findGroundSurfaceZ` only
/// if the mob walks up to a cliff or sudden drop-off.
fn findGroundSurfaceNearZ(
    world: *const world_sim.ServerWorld,
    world_x: i32,
    world_y: i32,
    hint_z: i32,
) f64 {
    const leaves_type: u16 = world.block_registry.built_ins.oak_leaves;
    var scan_z: i32 = hint_z + 2;
    const scan_bottom_z: i32 = hint_z - 3;
    while (scan_z >= scan_bottom_z) : (scan_z -= 1) {
        const block: voxel.Block = world.getLoadedBlock(world_x, world_y, scan_z) orelse continue;
        if (block.typ == leaves_type) {
            continue;
        }
        if (world.block_registry.blockSpec(block.typ).collides) {
            return _f64(scan_z + 1);
        }
    }
    return findGroundSurfaceZ(world, world_x, world_y, hint_z);
}

/// Quick solid-collision lookup used by `WorldFxState.step` to settle drops and bounce particles.
fn isSolidAt(
    world: *const world_sim.ServerWorld,
    world_x: i32,
    world_y: i32,
    world_z: i32,
) bool {
    const block: voxel.Block = world.getLoadedBlock(world_x, world_y, world_z) orelse return false;
    return world.block_registry.blockSpec(block.typ).collides;
}

/// Quick fluid check used by `WorldFxState.step` so wandering meadow mobs turn away from ponds.
fn isWaterAt(
    world: *const world_sim.ServerWorld,
    world_x: i32,
    world_y: i32,
    world_z: i32,
) bool {
    const block: voxel.Block = world.getLoadedBlock(world_x, world_y, world_z) orelse return false;
    return world.block_registry.blockSpec(block.typ).is_fluid;
}

/// Map a broken world `block_type` to the collectible item ID it drops (ores yield coal or metal
/// ingots, grass drops dirt, smooth stone drops cobblestone, and everything else matches its
/// placeable item spec). Called by `spawnDroppedBlock` here and by
/// `ClientApp.stepPlayerAndWorldInteractions` (`cubyz.zig`) when breaking blocks in Survival mode.
pub fn findItemIdForBlock(
    block_registry: *const voxel.BlockRegistry,
    item_registry: *const items.ItemRegistry,
    block_type: u16,
) u16 {
    const built_in_blocks: voxel.BuiltInBlocks = block_registry.built_ins;
    const built_in_items: items.BuiltInItems = item_registry.built_ins;
    if (block_type == built_in_blocks.coal_ore) {
        return built_in_items.coal;
    }
    if (block_type == built_in_blocks.iron_ore) {
        return built_in_items.iron_ingot;
    }
    if (block_type == built_in_blocks.gold_ore) {
        return built_in_items.gold_ingot;
    }
    if (block_type == built_in_blocks.grass) {
        return built_in_items.dirt;
    }
    if (block_type == built_in_blocks.stone) {
        return built_in_items.cobblestone;
    }
    if (block_type == built_in_blocks.berry_bush) {
        return built_in_items.wild_berries;
    }
    var item_index: usize = 0;
    while (item_index < item_registry.specs.items.len) : (item_index += 1) {
        const spec: items.BaseItemSpec = item_registry.specs.items[item_index];
        if (spec.placed_block_type) |placed_block| {
            if (placed_block == block_type) {
                return @intCast(item_index);
            }
        }
    }
    return built_in_items.cobblestone;
}

/// Bounds-checked append into the caller's fixed `OrientedBoxInstance` slice so overflowing
/// `max_world_boxes` or `max_held_boxes` silently drops extra boxes instead of crashing.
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

/// Precomputed Z-up yaw trig values shared across all 8..12 body and limb boxes of one mob, or the 3..6 of one trap.
/// Computing `sin`/`cos` of `yaw` and `yaw/2` once per creature in `appendMobBoxes` avoids calling
/// trig functions dozens of times per mob every frame.
pub const YawTrigBasis = struct {
    yaw_rad: f32,
    cos_yaw: f32,
    sin_yaw: f32,
    half_cos_yaw: f32,
    half_sin_yaw: f32,

    fn init(yaw_rad: f32) YawTrigBasis {
        const half_yaw: f32 = yaw_rad * 0.5;
        return .{
            .yaw_rad = yaw_rad,
            .cos_yaw = cosRad(yaw_rad),
            .sin_yaw = sinRad(yaw_rad),
            .half_cos_yaw = cosRad(half_yaw),
            .half_sin_yaw = sinRad(half_yaw),
        };
    }

    /// The basis of something turned the way a player is. A player's yaw grows to the right (`horizontalForward` in
    /// `physics.zig` is (sin, cos)), a box's grows to the left, so its sign changes here.
    pub fn fromPlayerYaw(player_yaw_rad: f32) YawTrigBasis {
        return YawTrigBasis.init(-player_yaw_rad);
    }

    /// Where a part lies that is `local_offset` away from `origin` before the whole is turned.
    pub fn place(self: YawTrigBasis, origin: [3]f32, local_offset: [3]f32) [3]f32 {
        const turned: [3]f32 = self.rotateHorizontal(local_offset);
        return .{ origin[0] + turned[0], origin[1] + turned[1], origin[2] + turned[2] };
    }

    /// Rotate a local offset by local-X `pitch_rad` first, then by this basis's Z-up yaw.
    fn rotateLocal(self: YawTrigBasis, local_vec: [3]f32, pitch_rad: f32) [3]f32 {
        const cos_pitch: f32 = cosRad(pitch_rad);
        const sin_pitch: f32 = sinRad(pitch_rad);
        const pitched_y: f32 = local_vec[1] * cos_pitch - local_vec[2] * sin_pitch;
        const pitched_z: f32 = local_vec[1] * sin_pitch + local_vec[2] * cos_pitch;
        return .{
            local_vec[0] * self.cos_yaw - pitched_y * self.sin_yaw,
            local_vec[0] * self.sin_yaw + pitched_y * self.cos_yaw,
            pitched_z,
        };
    }

    /// Fast yaw-only rotation for unpitched body parts and limb hip/shoulder pivots.
    fn rotateHorizontal(self: YawTrigBasis, local_vec: [3]f32) [3]f32 {
        return .{
            local_vec[0] * self.cos_yaw - local_vec[1] * self.sin_yaw,
            local_vec[0] * self.sin_yaw + local_vec[1] * self.cos_yaw,
            local_vec[2],
        };
    }

    /// Compose `q_yaw * q_pitch` using the cached half-yaw sine and cosine.
    fn quatWithPitch(self: YawTrigBasis, pitch_rad: f32) [4]f32 {
        const half_pitch: f32 = pitch_rad * 0.5;
        const cos_half_pitch: f32 = cosRad(half_pitch);
        const sin_half_pitch: f32 = sinRad(half_pitch);
        return .{
            self.half_cos_yaw * sin_half_pitch,
            self.half_sin_yaw * sin_half_pitch,
            self.half_sin_yaw * cos_half_pitch,
            self.half_cos_yaw * cos_half_pitch,
        };
    }
};

/// One-shot yaw+pitch vector rotation used by `appendRotatedLocalBox` for held-item assemblies.
fn rotateYawPitchLocal(local_vec: [3]f32, yaw_rad: f32, pitch_rad: f32) [3]f32 {
    const basis: YawTrigBasis = .init(yaw_rad);
    return basis.rotateLocal(local_vec, pitch_rad);
}

/// Emit one box attached at `local_offset` from `origin`, rotated together by `(yaw_rad, pitch_rad)`.
/// Used by `buildHeldItemInstances` to assemble multi-part tools like the 5-piece forged pickaxe and
/// 2-piece torch so all pieces swing rigidly as one unit.
fn appendRotatedLocalBox(
    out_boxes: []OrientedBoxInstance,
    io_count: *usize,
    origin: [3]f32,
    yaw_rad: f32,
    pitch_rad: f32,
    local_offset: [3]f32,
    half_extents: [3]f32,
    color_rgb: [3]f32,
    texture_layer: f32,
) void {
    const rotated_offset: [3]f32 = rotateYawPitchLocal(local_offset, yaw_rad, pitch_rad);
    appendBox(out_boxes, io_count, OrientedBoxInstance.fromYawPitch(
        .{ origin[0] + rotated_offset[0], origin[1] + rotated_offset[1], origin[2] + rotated_offset[2] },
        half_extents,
        yaw_rad,
        pitch_rad,
        color_rgb,
        texture_layer,
    ));
}

/// Emit an unpitched body part (torso, head, ears, antlers, backpack) using a mob's shared yaw basis.
/// Called by `appendMobBoxes`.
fn appendMobBodyBox(
    out_boxes: []OrientedBoxInstance,
    io_count: *usize,
    origin: [3]f32,
    basis: YawTrigBasis,
    local_offset: [3]f32,
    half_extents: [3]f32,
    color_rgb: [3]f32,
    texture_layer: f32,
) void {
    const rotated_offset: [3]f32 = basis.rotateHorizontal(local_offset);
    appendBox(out_boxes, io_count, OrientedBoxInstance.fromQuat(
        .{ origin[0] + rotated_offset[0], origin[1] + rotated_offset[1], origin[2] + rotated_offset[2] },
        half_extents,
        .{ 0.0, 0.0, basis.half_sin_yaw, basis.half_cos_yaw },
        color_rgb,
        texture_layer,
    ));
}

/// Emit an articulated limb (leg, arm, tail, or deer neck) hinged at `pivot_local` and swung by
/// `limb_pitch`, offset by `limb_from_pivot` from that joint. Called by `appendMobBoxes`.
fn appendPivotedLimbBox(
    out_boxes: []OrientedBoxInstance,
    io_count: *usize,
    origin: [3]f32,
    basis: YawTrigBasis,
    pivot_local: [3]f32,
    limb_from_pivot: [3]f32,
    limb_pitch: f32,
    half_extents: [3]f32,
    color_rgb: [3]f32,
    texture_layer: f32,
) void {
    const pivot_rotated: [3]f32 = basis.rotateHorizontal(pivot_local);
    const limb_rotated: [3]f32 = basis.rotateLocal(limb_from_pivot, limb_pitch);
    appendBox(out_boxes, io_count, OrientedBoxInstance.fromQuat(
        .{
            origin[0] + pivot_rotated[0] + limb_rotated[0],
            origin[1] + pivot_rotated[1] + limb_rotated[1],
            origin[2] + pivot_rotated[2] + limb_rotated[2],
        },
        half_extents,
        basis.quatWithPitch(limb_pitch),
        color_rgb,
        texture_layer,
    ));
}

/// Convert one `WorldMob` into floating-origin-local `OrientedBoxInstance` boxes (fox, deer, or
/// voxel explorer) with stride-synchronized leg and arm swings. Called by `buildWorldBoxInstances`.
fn appendMobBoxes(
    mob: WorldMob,
    floating_origin: [3]i32,
    out_boxes: []OrientedBoxInstance,
    io_count: *usize,
) void {
    const local_base: [3]f32 = .{
        @floatCast(mob.world_pos[0] - _f64(floating_origin[0])),
        @floatCast(mob.world_pos[1] - _f64(floating_origin[1])),
        @floatCast(mob.world_pos[2] - _f64(floating_origin[2])),
    };
    const basis: YawTrigBasis = .init(mob.yaw_rad);
    const stride_swing: f32 = sinRad(mob.stride_phase) * 0.42;

    switch (mob.kind) {
        .meadow_fox => {
            const fur_color: [3]f32 = .{ 0.88, 0.42, 0.14 };
            const cream_color: [3]f32 = .{ 0.96, 0.92, 0.84 };
            const dark_color: [3]f32 = .{ 0.16, 0.14, 0.16 };
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.0, 0.0, 0.46 },
                .{ 0.22, 0.44, 0.20 },
                fur_color,
                -1.0,
            );
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.0, 0.48, 0.62 },
                .{ 0.21, 0.22, 0.20 },
                fur_color,
                -1.0,
            );
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.0, 0.70, 0.56 },
                .{ 0.11, 0.10, 0.09 },
                cream_color,
                -1.0,
            );
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ -0.14, 0.48, 0.86 },
                .{ 0.06, 0.05, 0.09 },
                dark_color,
                -1.0,
            );
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.14, 0.48, 0.86 },
                .{ 0.06, 0.05, 0.09 },
                dark_color,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.0, -0.42, 0.46 },
                .{ 0.0, -0.22, 0.0 },
                -0.25,
                .{ 0.12, 0.24, 0.12 },
                fur_color,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.0, -0.42, 0.46 },
                .{ 0.0, -0.46, 0.0 },
                -0.25,
                .{ 0.10, 0.12, 0.10 },
                cream_color,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ -0.14, 0.26, 0.34 },
                .{ 0.0, 0.0, -0.17 },
                stride_swing,
                .{ 0.07, 0.07, 0.18 },
                dark_color,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.14, 0.26, 0.34 },
                .{ 0.0, 0.0, -0.17 },
                -stride_swing,
                .{ 0.07, 0.07, 0.18 },
                dark_color,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ -0.14, -0.26, 0.34 },
                .{ 0.0, 0.0, -0.17 },
                -stride_swing,
                .{ 0.07, 0.07, 0.18 },
                dark_color,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.14, -0.26, 0.34 },
                .{ 0.0, 0.0, -0.17 },
                stride_swing,
                .{ 0.07, 0.07, 0.18 },
                dark_color,
                -1.0,
            );
        },
        .forest_deer => {
            const coat_color: [3]f32 = .{ 0.66, 0.46, 0.28 };
            const belly_color: [3]f32 = .{ 0.88, 0.82, 0.72 };
            const antler_color: [3]f32 = .{ 0.86, 0.78, 0.62 };
            const hoof_color: [3]f32 = .{ 0.24, 0.18, 0.14 };
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.0, 0.0, 0.96 },
                .{ 0.28, 0.56, 0.28 },
                coat_color,
                -1.0,
            );
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.0, 0.0, 0.72 },
                .{ 0.22, 0.48, 0.08 },
                belly_color,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.0, 0.44, 1.12 },
                .{ 0.0, 0.04, 0.24 },
                -0.22,
                .{ 0.14, 0.16, 0.28 },
                coat_color,
                -1.0,
            );
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.0, 0.62, 1.68 },
                .{ 0.17, 0.26, 0.16 },
                coat_color,
                -1.0,
            );
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ -0.16, 0.54, 1.98 },
                .{ 0.04, 0.04, 0.22 },
                antler_color,
                -1.0,
            );
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.16, 0.54, 1.98 },
                .{ 0.04, 0.04, 0.22 },
                antler_color,
                -1.0,
            );
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ -0.24, 0.54, 2.04 },
                .{ 0.10, 0.04, 0.04 },
                antler_color,
                -1.0,
            );
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.24, 0.54, 2.04 },
                .{ 0.10, 0.04, 0.04 },
                antler_color,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ -0.18, 0.36, 0.76 },
                .{ 0.0, 0.0, -0.38 },
                stride_swing * 0.85,
                .{ 0.07, 0.07, 0.40 },
                hoof_color,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.18, 0.36, 0.76 },
                .{ 0.0, 0.0, -0.38 },
                -stride_swing * 0.85,
                .{ 0.07, 0.07, 0.40 },
                hoof_color,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ -0.18, -0.36, 0.76 },
                .{ 0.0, 0.0, -0.38 },
                -stride_swing * 0.85,
                .{ 0.07, 0.07, 0.40 },
                hoof_color,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.18, -0.36, 0.76 },
                .{ 0.0, 0.0, -0.38 },
                stride_swing * 0.85,
                .{ 0.07, 0.07, 0.40 },
                hoof_color,
                -1.0,
            );
        },
        .voxel_explorer => {
            const tunic_color: [3]f32 = .{ 0.20, 0.54, 0.72 };
            const pants_color: [3]f32 = .{ 0.24, 0.28, 0.38 };
            const skin_color: [3]f32 = .{ 0.88, 0.72, 0.56 };
            const hair_color: [3]f32 = .{ 0.30, 0.20, 0.12 };
            const pack_color: [3]f32 = .{ 0.58, 0.38, 0.20 };
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.0, 0.0, 1.06 },
                .{ 0.24, 0.14, 0.34 },
                tunic_color,
                -1.0,
            );
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.0, -0.20, 1.08 },
                .{ 0.19, 0.10, 0.24 },
                pack_color,
                -1.0,
            );
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.0, 0.0, 1.62 },
                .{ 0.21, 0.21, 0.21 },
                skin_color,
                -1.0,
            );
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.0, -0.02, 1.78 },
                .{ 0.22, 0.22, 0.08 },
                hair_color,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ -0.34, 0.0, 1.34 },
                .{ 0.0, 0.0, -0.28 },
                stride_swing,
                .{ 0.09, 0.10, 0.30 },
                tunic_color,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.34, 0.0, 1.34 },
                .{ 0.0, 0.0, -0.28 },
                -stride_swing,
                .{ 0.09, 0.10, 0.30 },
                tunic_color,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ -0.11, 0.0, 0.72 },
                .{ 0.0, 0.0, -0.36 },
                -stride_swing,
                .{ 0.10, 0.11, 0.36 },
                pants_color,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.11, 0.0, 0.72 },
                .{ 0.0, 0.0, -0.36 },
                stride_swing,
                .{ 0.10, 0.11, 0.36 },
                pants_color,
                -1.0,
            );
        },
    }
}

/// Maximum concurrent remote co-op hikers rendered in 16-player star P2P sessions.
pub const max_remote_hikers: usize = 16;

/// Live smoothed state for one remote co-op hiker synced over Channel 0 P2P snapshots.
pub const RemoteHikerAvatar = struct {
    active: bool = false,
    peer_id: u32 = 0,
    world_pos: [3]f64 = .{ 0.0, 0.0, 0.0 },
    target_pos: [3]f64 = .{ 0.0, 0.0, 0.0 },
    yaw_rad: f32 = 0.0,
    target_yaw: f32 = 0.0,
    pitch_rad: f32 = 0.0,
    speed_mps: f32 = 0.0,
    walk_phase: f32 = 0.0,
    flags: u8 = 0,
    held_item_id: u16 = 0,
    age_since_update_sec: f32 = 0.0,
    name_buf: [16]u8 = @splat(0),
    name_len: u8 = 0,

    pub fn nameSlice(self: *const RemoteHikerAvatar) []const u8 {
        return self.name_buf[0..@min(self.name_len, self.name_buf.len)];
    }
};

/// Deterministic 16-color backcountry shell-jacket palette so each co-op hiker is immediately
/// recognizable around a campfire or across an alpine ridge with zero extra UI clutter.
pub fn trailJacketColor(peer_id: u32) [3]f32 {
    const palette = [16][3]f32{
        .{ 0.80, 0.30, 0.16 }, // Rust
        .{ 0.18, 0.50, 0.30 }, // Pine green
        .{ 0.84, 0.62, 0.18 }, // Ochre
        .{ 0.24, 0.46, 0.72 }, // Slate blue
        .{ 0.62, 0.16, 0.24 }, // Burgundy
        .{ 0.78, 0.44, 0.14 }, // Burnt orange
        .{ 0.36, 0.56, 0.42 }, // Alpine sage
        .{ 0.22, 0.34, 0.64 }, // Cobalt
        .{ 0.54, 0.26, 0.52 }, // Mountain plum
        .{ 0.74, 0.36, 0.26 }, // Terracotta
        .{ 0.16, 0.54, 0.56 }, // Glacier teal
        .{ 0.76, 0.20, 0.34 }, // Cranberry
        .{ 0.46, 0.52, 0.22 }, // Moss olive
        .{ 0.32, 0.28, 0.58 }, // Dusk indigo
        .{ 0.76, 0.52, 0.30 }, // Copper
        .{ 0.28, 0.58, 0.76 }, // Sky blue
    };
    return palette[@intCast(peer_id % palette.len)];
}

/// Explicit, zero-global owner of all client-side animated visuals: roaming meadow wildlife,
/// 16 remote co-op hiker avatars, spinning collectible drops, block-break particle bursts, and
/// first-person held-item motion.
///
/// Owned by `ClientApp` (`cubyz.zig`), stepped once per frame during gameplay, and flushed into
/// the shared `OrientedBoxInstance` upload buffers inside `WorldRenderer.renderWorld`.
pub const WorldFxState = struct {
    allocator: Allocator,
    rng_state: u32 = 0xC0B7_2026,
    mobs: ArrayList(WorldMob) = .empty,
    drops: ArrayList(DroppedItemFx) = .empty,
    particles: ArrayList(VoxelParticle) = .empty,
    remote_hikers: [max_remote_hikers]RemoteHikerAvatar = @splat(.{}),
    swing_progress: f32 = 0.0,
    walk_bob_phase: f32 = 0.0,
    walk_bob_blend: f32 = 0.0,
    collected_count_total: u64 = 0,

    /// Create an empty FX container seeded from `seed` (never zero, since xorshift32 stalls at 0).
    /// Called once during `ClientApp.initState` in `cubyz.zig`.
    pub fn init(allocator: Allocator, seed: u64) WorldFxState {
        const mixed: u32 = @truncate((seed ^ (seed >> 32)) *% 0x45D9_F3B);
        return .{
            .allocator = allocator,
            .rng_state = if (mixed != 0) mixed else 0xC0B7_2026,
        };
    }

    /// Free all dynamic mob, drop, and particle arrays when shutting down `ClientApp`.
    pub fn deinit(self: *WorldFxState) void {
        self.mobs.deinit(self.allocator);
        self.drops.deinit(self.allocator);
        self.particles.deinit(self.allocator);
    }

    /// Clear all active remote co-op hiker avatars (called on P2P disconnect or world teardown).
    pub fn clearRemoteHikers(self: *WorldFxState) void {
        self.remote_hikers = @splat(.{});
    }

    /// Empty all live mobs, drops, remote hikers, and particles while keeping capacity for reuse.
    /// Called by `populateSpawnScene` when launching a new world and when returning to the title screen.
    pub fn clear(self: *WorldFxState) void {
        self.mobs.clearRetainingCapacity();
        self.drops.clearRetainingCapacity();
        self.particles.clearRetainingCapacity();
        self.clearRemoteHikers();
        self.swing_progress = 0.0;
        self.walk_bob_phase = 0.0;
        self.walk_bob_blend = 0.0;
    }

    /// Insert or refresh one remote co-op hiker target pose received from a P2P Channel 0 snapshot.
    pub fn upsertRemoteHiker(
        self: *WorldFxState,
        peer_id: u32,
        world_pos: [3]f64,
        yaw_rad: f32,
        pitch_rad: f32,
        speed_mps: f32,
        flags: u8,
        held_item_id: u16,
        name: []const u8,
    ) void {
        if (peer_id == 0) {
            return;
        }
        var target_slot: ?*RemoteHikerAvatar = null;
        for (&self.remote_hikers) |*slot| {
            if (slot.active and slot.peer_id == peer_id) {
                target_slot = slot;
                break;
            }
        }
        if (target_slot == null) {
            for (&self.remote_hikers) |*slot| {
                if (!slot.active) {
                    slot.* = .{
                        .active = true,
                        .peer_id = peer_id,
                        .world_pos = world_pos,
                        .target_pos = world_pos,
                        .yaw_rad = yaw_rad,
                        .target_yaw = yaw_rad,
                    };
                    target_slot = slot;
                    break;
                }
            }
        }
        const hiker: *RemoteHikerAvatar = target_slot orelse return;
        hiker.target_pos = world_pos;
        hiker.target_yaw = yaw_rad;
        hiker.pitch_rad = pitch_rad;
        hiker.speed_mps = speed_mps;
        hiker.flags = flags;
        hiker.held_item_id = held_item_id;
        hiker.age_since_update_sec = 0.0;
        const n: usize = @min(name.len, hiker.name_buf.len);
        @memcpy(hiker.name_buf[0..n], name[0..n]);
        hiker.name_len = @intCast(n);
    }

    /// Remove a remote co-op hiker immediately when their peer disconnects.
    pub fn removeRemoteHiker(self: *WorldFxState, peer_id: u32) void {
        for (&self.remote_hikers) |*slot| {
            if (slot.active and slot.peer_id == peer_id) {
                slot.* = .{};
            }
        }
    }

    /// Smoothly interpolate remote co-op hiker positions/yaw and advance stride walk phases.
    pub fn stepRemoteHikers(self: *WorldFxState, dt: f32) void {
        const blend: f32 = clamp01(dt * 12.0);
        for (&self.remote_hikers) |*h| {
            if (!h.active) {
                continue;
            }
            h.age_since_update_sec += dt;
            if (h.age_since_update_sec > 8.0) {
                h.* = .{};
                continue;
            }
            const dx: f64 = h.target_pos[0] - h.world_pos[0];
            const dy: f64 = h.target_pos[1] - h.world_pos[1];
            const dz: f64 = h.target_pos[2] - h.world_pos[2];
            if (dx * dx + dy * dy + dz * dz > 144.0) {
                h.world_pos = h.target_pos;
            } else {
                h.world_pos[0] += dx * _f64(blend);
                h.world_pos[1] += dy * _f64(blend);
                h.world_pos[2] += dz * _f64(blend);
            }
            var dyaw: f32 = h.target_yaw - h.yaw_rad;
            while (dyaw > pi) {
                dyaw -= 2.0 * pi;
            }
            while (dyaw < -pi) {
                dyaw += 2.0 * pi;
            }
            h.yaw_rad += dyaw * blend;
            if (h.speed_mps > 0.25) {
                h.walk_phase += h.speed_mps * dt * 2.4;
            }
        }
    }

    /// Emit Tier-1 (highest priority) articulated 3D hiker avatars for all active co-op peers:
    /// deterministic jacket color, backpack + rolled sleeping pad, knit beanie, swinging limbs,
    /// crouching posture, and right-hand HDR lit match flame or brass compass.
    pub fn emitTier1RemoteHikers(
        self: *const WorldFxState,
        floating_origin: [3]i32,
        out_boxes: []OrientedBoxInstance,
        io_count: *usize,
    ) void {
        for (self.remote_hikers) |h| {
            if (!h.active) {
                continue;
            }
            if (io_count.* + 12 > out_boxes.len) {
                break;
            }
            const crouching: bool = (h.flags & 1) != 0;
            const match_lit: bool = (h.flags & 4) != 0;
            const compass_held: bool = (h.flags & 8) != 0;
            const crouch_z: f32 = if (crouching) -0.22 else 0.0;
            // `world_pos` is player capsule center (~0.88 m above boots), so feet sit at z - 0.88.
            const local_base: [3]f32 = .{
                @floatCast(h.world_pos[0] - _f64(floating_origin[0])),
                @floatCast(h.world_pos[1] - _f64(floating_origin[1])),
                @floatCast(h.world_pos[2] - 0.88 - _f64(floating_origin[2])),
            };
            const basis: YawTrigBasis = .fromPlayerYaw(h.yaw_rad);
            const swing_amp: f32 = clamp01(h.speed_mps / 4.5) * 0.55;
            const stride_swing: f32 = sinRad(h.walk_phase) * swing_amp;

            const jacket_color: [3]f32 = trailJacketColor(h.peer_id);
            const pants_color: [3]f32 = .{ 0.24, 0.26, 0.30 };
            const skin_color: [3]f32 = .{ 0.88, 0.72, 0.56 };
            const pack_color: [3]f32 = .{ 0.44, 0.34, 0.22 };
            const pad_color: [3]f32 = .{ 0.78, 0.72, 0.58 };
            const beanie_color: [3]f32 = .{
                clamp01(jacket_color[0] * 0.72 + 0.14),
                clamp01(jacket_color[1] * 0.72 + 0.14),
                clamp01(jacket_color[2] * 0.72 + 0.14),
            };

            // Torso shell jacket + expedition backpack + top rolled camp pad.
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.0, 0.0, 1.06 + crouch_z },
                .{ 0.24, 0.14, 0.34 },
                jacket_color,
                -1.0,
            );
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.0, -0.22, 1.08 + crouch_z },
                .{ 0.20, 0.11, 0.28 },
                pack_color,
                -1.0,
            );
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.0, -0.22, 1.40 + crouch_z },
                .{ 0.24, 0.07, 0.07 },
                pad_color,
                -1.0,
            );
            // Head + knit alpine beanie.
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.0, 0.0, 1.60 + crouch_z },
                .{ 0.20, 0.20, 0.20 },
                skin_color,
                -1.0,
            );
            appendMobBodyBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.0, 0.0, 1.77 + crouch_z },
                .{ 0.215, 0.215, 0.08 },
                beanie_color,
                -1.0,
            );
            // Swinging arms (right arm raises when holding a lit match or brass compass).
            const right_arm_pitch: f32 = if (match_lit or compass_held) 0.75 else -stride_swing;
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ -0.34, 0.0, 1.32 + crouch_z },
                .{ 0.0, 0.0, -0.28 },
                stride_swing,
                .{ 0.09, 0.10, 0.30 },
                jacket_color,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.34, 0.0, 1.32 + crouch_z },
                .{ 0.0, 0.0, -0.28 },
                right_arm_pitch,
                .{ 0.09, 0.10, 0.30 },
                jacket_color,
                -1.0,
            );
            // Right-hand prop: blooming HDR match flame OR brass compass disc.
            if (match_lit) {
                const hand_off: [3]f32 = basis.rotateHorizontal(.{ 0.34, 0.42, 1.16 + crouch_z });
                const hand_local: [3]f32 = .{
                    local_base[0] + hand_off[0],
                    local_base[1] + hand_off[1],
                    local_base[2] + hand_off[2],
                };
                appendBox(out_boxes, io_count, OrientedBoxInstance.fromQuatEmissive(
                    hand_local,
                    .{ 0.045, 0.045, 0.075 },
                    basis.quatWithPitch(0.0),
                    .{ 1.0, 0.72, 0.22 },
                    -1.0,
                    3.6,
                ));
            } else if (compass_held) {
                appendMobBodyBox(
                    out_boxes,
                    io_count,
                    local_base,
                    basis,
                    .{ 0.32, 0.36, 1.12 + crouch_z },
                    .{ 0.075, 0.075, 0.022 },
                    .{ 0.84, 0.66, 0.24 },
                    -1.0,
                );
            }
            // Swinging hiking legs.
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ -0.11, 0.0, 0.72 + crouch_z * 0.5 },
                .{ 0.0, 0.0, -0.36 },
                -stride_swing,
                .{ 0.10, 0.11, 0.36 },
                pants_color,
                -1.0,
            );
            appendPivotedLimbBox(
                out_boxes,
                io_count,
                local_base,
                basis,
                .{ 0.11, 0.0, 0.72 + crouch_z * 0.5 },
                .{ 0.0, 0.0, -0.36 },
                stride_swing,
                .{ 0.10, 0.11, 0.36 },
                pants_color,
                -1.0,
            );
        }
    }

    /// Kick off the first-person held-item swing arc (progress runs `0 -> 1` inside `step`).
    /// Called by `ClientApp.stepPlayerAndWorldInteractions` (`cubyz.zig`) on block breaks/placements.
    pub fn triggerSwing(self: *WorldFxState) void {
        self.swing_progress = 0.001;
    }

    /// Populate peaceful meadow wildlife (foxes, deer, and an explorer) plus three scenic spinning
    /// drops in front of the player's spawn clearing. Called by `ClientApp.launchSessionWithWorld`
    /// (`cubyz.zig`) right after the initial terrain chunks and spawn clearing are carved.
    pub fn populateSpawnScene(
        self: *WorldFxState,
        world: *const world_sim.ServerWorld,
        item_registry: *const items.ItemRegistry,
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

        for (offsets, kinds, 0..) |offset, kind, mob_index| {
            const mob_world_x: i32 = spawn_xy[0] + offset[0];
            const mob_world_y: i32 = spawn_xy[1] + offset[1];
            const ground_z: f64 = findGroundSurfaceZ(world, mob_world_x, mob_world_y, spawn_z);
            const move_speed: f32 = switch (kind) {
                .meadow_fox => 1.65,
                .forest_deer => 1.30,
                .voxel_explorer => 1.05,
            };
            const initial_yaw: f32 = _f32(mob_index) * 1.15 - 0.8;
            try self.mobs.append(self.allocator, .{
                .kind = kind,
                .world_pos = .{ _f64(mob_world_x) + 0.5, _f64(mob_world_y) + 0.5, ground_z },
                .home_xy = .{ _f64(mob_world_x) + 0.5, _f64(mob_world_y) + 0.5 },
                .yaw_rad = initial_yaw,
                .target_yaw_rad = initial_yaw,
                .move_speed = move_speed,
                .stride_phase = _f32(mob_index) * 1.4,
                .wander_timer = 1.5 + _f32(mob_index) * 0.7,
                .seed = 0x1001 +% _u32(mob_index) *% 997,
            });
        }

        // Place 3 gleaming spinning collectible block drops near the scenic pond / pavilion.
        const built_in_items: items.BuiltInItems = item_registry.built_ins;
        const built_in_blocks: voxel.BuiltInBlocks = world.block_registry.built_ins;
        const demo_drops = [_]struct { dx: i32, dy: i32, item_id: u16, block_type: u16 }{
            .{ .dx = -2, .dy = 5, .item_id = built_in_items.gold_ingot, .block_type = built_in_blocks.gold_ore },
            .{ .dx = 1, .dy = 6, .item_id = built_in_items.oak_planks, .block_type = built_in_blocks.oak_planks },
            .{ .dx = 2, .dy = 8, .item_id = built_in_items.glass, .block_type = built_in_blocks.glass },
        };
        for (demo_drops, 0..) |demo_drop, drop_index| {
            const drop_world_x: i32 = spawn_xy[0] + demo_drop.dx;
            const drop_world_y: i32 = spawn_xy[1] + demo_drop.dy;
            const ground_z: f64 = findGroundSurfaceZ(world, drop_world_x, drop_world_y, spawn_z);
            try self.drops.append(self.allocator, .{
                .world_pos = .{ _f64(drop_world_x) + 0.5, _f64(drop_world_y) + 0.5, ground_z + 0.36 },
                .vel = .{ 0.0, 0.0, 0.0 },
                .item_id = demo_drop.item_id,
                .block_type = demo_drop.block_type,
                .count = 1,
                .age_sec = _f32(drop_index) * 0.7,
                .spin_phase = _f32(drop_index) * 1.2,
            });
        }
    }

    /// Emit `shard_count` tumbling miniature textured voxel shards at `(world_x, world_y, world_z)`.
    /// Called by `ClientApp.stepPlayerAndWorldInteractions` (`cubyz.zig`) on block breaks/placements.
    /// Caps the live pool at 384 shards (evicting index 0 via `swapRemove`) so rapid mining stays O(1).
    pub fn spawnBlockBreakBurst(
        self: *WorldFxState,
        block_registry: *const voxel.BlockRegistry,
        world_x: i32,
        world_y: i32,
        world_z: i32,
        block_type: u16,
        shard_count: u32,
    ) Allocator.Error!void {
        const visual: BoxVisual = boxVisualForBlock(block_registry, block_type);
        var shard_index: u32 = 0;
        while (shard_index < shard_count) : (shard_index += 1) {
            if (self.particles.items.len >= 384) {
                _ = self.particles.swapRemove(0);
            }
            const pos_x: f64 = _f64(world_x) + 0.18 + _f64(nextRandF32(&self.rng_state)) * 0.64;
            const pos_y: f64 = _f64(world_y) + 0.18 + _f64(nextRandF32(&self.rng_state)) * 0.64;
            const pos_z: f64 = _f64(world_z) + 0.18 + _f64(nextRandF32(&self.rng_state)) * 0.64;
            const vel_x: f32 = nextRandSigned(&self.rng_state) * 2.8;
            const vel_y: f32 = nextRandSigned(&self.rng_state) * 2.8;
            const vel_z: f32 = 1.8 + nextRandF32(&self.rng_state) * 3.4;
            const half_size: f32 = 0.045 + nextRandF32(&self.rng_state) * 0.045;
            try self.particles.append(self.allocator, .{
                .world_pos = .{ pos_x, pos_y, pos_z },
                .vel = .{ vel_x, vel_y, vel_z },
                .half_size = half_size,
                .yaw_rad = nextRandF32(&self.rng_state) * 2.0 * pi,
                .pitch_rad = nextRandF32(&self.rng_state) * 2.0 * pi,
                .spin_yaw = nextRandSigned(&self.rng_state) * 7.5,
                .spin_pitch = nextRandSigned(&self.rng_state) * 7.5,
                .color_rgb = visual.tint,
                .texture_layer = visual.layer,
                .age_sec = 0.0,
                .lifetime_sec = 0.55 + nextRandF32(&self.rng_state) * 0.55,
            });
        }
    }

    /// Spawn a lightweight kinematic spinning block drop at `(world_x, world_y, world_z)`.
    /// Useful when you want classic bobbing drops without a full `zimrphysics` rigid body; caps
    /// the live list at 96 entries.
    pub fn spawnDroppedBlock(
        self: *WorldFxState,
        block_registry: *const voxel.BlockRegistry,
        item_registry: *const items.ItemRegistry,
        world_x: i32,
        world_y: i32,
        world_z: i32,
        block_type: u16,
    ) Allocator.Error!void {
        if (self.drops.items.len >= 96) {
            _ = self.drops.swapRemove(0);
        }
        const matched_item_id: u16 = findItemIdForBlock(block_registry, item_registry, block_type);
        try self.drops.append(self.allocator, .{
            .world_pos = .{ _f64(world_x) + 0.5, _f64(world_y) + 0.5, _f64(world_z) + 0.45 },
            .vel = .{
                nextRandSigned(&self.rng_state) * 1.4,
                nextRandSigned(&self.rng_state) * 1.4,
                3.2,
            },
            .item_id = matched_item_id,
            .block_type = block_type,
            .count = 1,
            .age_sec = 0.0,
            .spin_phase = nextRandF32(&self.rng_state) * 2.0 * pi,
        });
    }

    /// Advance all creatures, kinematic drops, shard particles, and viewmodel swing/bob animation.
    ///
    /// Called once per frame during active gameplay by `ClientApp.stepPlayerAndWorldInteractions`
    /// (`cubyz.zig`). Clamps `delta_seconds` to `0.05 s` so alt-tabbing or browser tab switches
    /// never launch particles or mobs through floors.
    pub fn step(
        self: *WorldFxState,
        world: *const world_sim.ServerWorld,
        item_registry: *const items.ItemRegistry,
        player_world_pos: [3]f64,
        player_horiz_speed: f32,
        player_grounded: bool,
        player_inventory: ?*items.Inventory,
        delta_seconds: f32,
    ) void {
        const clamped_dt: f32 = if (delta_seconds < 0.0) 0.0 else @min(delta_seconds, 0.05);
        const ground_slide_damping: f32 = clamp01(1.0 - clamped_dt * 12.0);

        // 1. First-person walk bob & swing progress.
        const is_moving_on_ground: bool = player_grounded and player_horiz_speed > 0.25;
        const target_bob: f32 = if (is_moving_on_ground) clamp01(player_horiz_speed / 4.5) else 0.0;
        self.walk_bob_blend += (target_bob - self.walk_bob_blend) * clamp01(clamped_dt * 10.0);
        if (self.walk_bob_blend > 0.01) {
            self.walk_bob_phase += clamped_dt * (7.2 + player_horiz_speed * 0.65);
        }
        if (self.swing_progress > 0.0) {
            self.swing_progress += clamped_dt * 4.6;
            if (self.swing_progress >= 1.0) {
                self.swing_progress = 0.0;
            }
        }

        // 2. Step articulated voxel mobs patrolling smoothly across dry terrain.
        for (self.mobs.items) |*mob| {
            mob.wander_timer -= clamped_dt;
            if (mob.wander_timer <= 0.0) {
                mob.wander_timer = 2.4 + nextRandF32(&mob.seed) * 3.0;
                const delta_home_x: f32 = @floatCast(mob.home_xy[0] - mob.world_pos[0]);
                const delta_home_y: f32 = @floatCast(mob.home_xy[1] - mob.world_pos[1]);
                const home_dist_sq: f32 = delta_home_x * delta_home_x + delta_home_y * delta_home_y;
                if (home_dist_sq > 64.0) {
                    mob.target_yaw_rad = atan2Rad(delta_home_y, delta_home_x) - pi * 0.5;
                } else {
                    mob.target_yaw_rad = nextRandSigned(&mob.seed) * pi;
                }
            }

            // Smooth shortest-angle yaw interpolation.
            var yaw_diff: f32 = mob.target_yaw_rad - mob.yaw_rad;
            while (yaw_diff > pi) {
                yaw_diff -= 2.0 * pi;
            }
            while (yaw_diff < -pi) {
                yaw_diff += 2.0 * pi;
            }
            mob.yaw_rad += yaw_diff * clamp01(clamped_dt * 3.5);
            if (mob.yaw_rad > pi) {
                mob.yaw_rad -= 2.0 * pi;
            } else if (mob.yaw_rad < -pi) {
                mob.yaw_rad += 2.0 * pi;
            }

            // Forward direction for yaw=0 is +Y (`(-sin(yaw), cos(yaw))`).
            const forward_x: f32 = -sinRad(mob.yaw_rad);
            const forward_y: f32 = cosRad(mob.yaw_rad);
            const next_x: f64 = mob.world_pos[0] + _f64(forward_x * mob.move_speed * clamped_dt);
            const next_y: f64 = mob.world_pos[1] + _f64(forward_y * mob.move_speed * clamped_dt);
            const next_block_x: i32 = @floor(next_x);
            const next_block_y: i32 = @floor(next_y);
            const current_block_z: i32 = @floor(mob.world_pos[2]);
            const next_ground_z: f64 = findGroundSurfaceNearZ(world, next_block_x, next_block_y, current_block_z);
            const next_ground_z_i32: i32 = @floor(next_ground_z);
            const step_delta_z: f64 = next_ground_z - mob.world_pos[2];
            const water_ahead: bool = isWaterAt(world, next_block_x, next_block_y, next_ground_z_i32);
            const can_step: bool = step_delta_z <= 1.25 and step_delta_z >= -2.0 and !water_ahead;

            if (can_step) {
                mob.world_pos[0] = next_x;
                mob.world_pos[1] = next_y;
                mob.world_pos[2] += (next_ground_z - mob.world_pos[2]) * _f64(clamp01(clamped_dt * 12.0));
                mob.stride_phase += clamped_dt * mob.move_speed * 4.4;
            } else {
                // Gently turn around obstacles, cliffs, and water edges (keep target_yaw_rad bounded).
                mob.target_yaw_rad += pi * 0.65;
                if (mob.target_yaw_rad > pi) {
                    mob.target_yaw_rad -= 2.0 * pi;
                }
                mob.wander_timer = 1.2;
            }
        }

        // 3. Step spinning 3D dropped items (gravity, ground settle, magnetic pickup into inventory).
        var drop_index: usize = 0;
        while (drop_index < self.drops.items.len) {
            var drop: *DroppedItemFx = &self.drops.items[drop_index];
            drop.age_sec += clamped_dt;
            drop.spin_phase += clamped_dt * 2.1;

            drop.vel[2] -= 16.0 * clamped_dt;
            drop.world_pos[0] += _f64(drop.vel[0] * clamped_dt);
            drop.world_pos[1] += _f64(drop.vel[1] * clamped_dt);
            drop.world_pos[2] += _f64(drop.vel[2] * clamped_dt);

            const block_x: i32 = @floor(drop.world_pos[0]);
            const block_y: i32 = @floor(drop.world_pos[1]);
            const block_z: i32 = @floor(drop.world_pos[2] - 0.36);
            if (isSolidAt(world, block_x, block_y, block_z) and drop.vel[2] <= 0.0) {
                drop.world_pos[2] = _f64(block_z + 1) + 0.36;
                drop.vel[2] = 0.0;
                drop.vel[0] *= ground_slide_damping;
                drop.vel[1] *= ground_slide_damping;
            }

            // Magnetic pickup into player inventory once drop is older than 0.45 s and inventory has room.
            const delta_player_x: f32 = @floatCast(player_world_pos[0] - drop.world_pos[0]);
            const delta_player_y: f32 = @floatCast(player_world_pos[1] - drop.world_pos[1]);
            const delta_player_z: f32 = @floatCast((player_world_pos[2] + 0.9) - drop.world_pos[2]);
            const player_dist: f32 = sqrt(
                delta_player_x * delta_player_x + delta_player_y * delta_player_y + delta_player_z * delta_player_z,
            );
            if (drop.age_sec > 0.45 and player_dist < 2.2) {
                if (player_inventory) |inventory| {
                    const drop_stack: items.ItemStack = .fromBaseItem(drop.item_id, drop.count);
                    const can_accept_any: bool =
                        inventory.simulateInsertRemaining(item_registry, drop_stack) < drop.count;
                    if (can_accept_any) {
                        const pull_weight: f32 = clamp01(clamped_dt * 8.0);
                        drop.world_pos[0] += _f64(delta_player_x * pull_weight);
                        drop.world_pos[1] += _f64(delta_player_y * pull_weight);
                        drop.world_pos[2] += _f64(delta_player_z * pull_weight);
                        if (player_dist < 0.72) {
                            const leftover: u16 = inventory.insertStack(item_registry, drop_stack);
                            self.collected_count_total += drop.count - leftover;
                            if (leftover == 0) {
                                _ = self.drops.swapRemove(drop_index);
                                continue;
                            }
                            drop.count = leftover;
                        }
                    }
                }
            }
            drop_index += 1;
        }

        // 4. Step block-break voxel shard particles (gravity, ground bounce, shrink/expire).
        var particle_index: usize = 0;
        while (particle_index < self.particles.items.len) {
            var particle: *VoxelParticle = &self.particles.items[particle_index];
            particle.age_sec += clamped_dt;
            if (particle.age_sec >= particle.lifetime_sec) {
                _ = self.particles.swapRemove(particle_index);
                continue;
            }
            particle.vel[2] -= 18.0 * clamped_dt;
            particle.world_pos[0] += _f64(particle.vel[0] * clamped_dt);
            particle.world_pos[1] += _f64(particle.vel[1] * clamped_dt);
            particle.world_pos[2] += _f64(particle.vel[2] * clamped_dt);
            particle.yaw_rad += particle.spin_yaw * clamped_dt;
            particle.pitch_rad += particle.spin_pitch * clamped_dt;

            const block_x: i32 = @floor(particle.world_pos[0]);
            const block_y: i32 = @floor(particle.world_pos[1]);
            const block_z: i32 = @floor(particle.world_pos[2] - _f64(particle.half_size));
            if (isSolidAt(world, block_x, block_y, block_z) and particle.vel[2] < 0.0) {
                particle.world_pos[2] = _f64(block_z + 1) + _f64(particle.half_size);
                particle.vel[2] = -particle.vel[2] * 0.35;
                particle.vel[0] *= 0.65;
                particle.vel[1] *= 0.65;
            }
            particle_index += 1;
        }

        // 5. Smoothly interpolate remote 16-player co-op hiker avatars.
        self.stepRemoteHikers(clamped_dt);
    }

    /// Pack all world-space animated visuals (mobs, spinning drops, break shards, and 3D wooden
    /// signposts from `world.block_entities`) into `out_boxes` in floating-origin local coordinates.
    ///
    /// Called every frame by `WorldRenderer.renderWorld` (`renderer.zig`) right before appending
    /// simulated rigid bodies (`physics.VoxelPhysicsWorld.emitDynamicBodyInstances`) and uploading
    /// the combined array to `entity_world_buf`.
    pub fn buildWorldBoxInstances(
        self: *const WorldFxState,
        world: *const world_sim.ServerWorld,
        floating_origin: [3]i32,
        out_boxes: []OrientedBoxInstance,
    ) u32 {
        var box_count: usize = 0;

        // 1. Articulated voxel wildlife & explorers.
        for (self.mobs.items) |mob| {
            appendMobBoxes(mob, floating_origin, out_boxes, &box_count);
        }

        // 2. Spinning, bobbing 3D textured dropped items.
        for (self.drops.items) |drop| {
            if (box_count >= out_boxes.len) {
                break;
            }
            const visual: BoxVisual = boxVisualForBlock(world.block_registry, drop.block_type);
            const bob_offset_z: f32 = sinRad(drop.age_sec * 3.0 + drop.spin_phase) * 0.07;
            const local_x: f32 = @floatCast(drop.world_pos[0] - _f64(floating_origin[0]));
            const local_y: f32 = @floatCast(drop.world_pos[1] - _f64(floating_origin[1]));
            const local_z: f32 = @floatCast(drop.world_pos[2] - _f64(floating_origin[2]));
            out_boxes[box_count] = OrientedBoxInstance.fromYawPitch(
                .{ local_x, local_y, local_z + bob_offset_z },
                .{ 0.16, 0.16, 0.16 },
                drop.spin_phase,
                0.24,
                visual.tint,
                visual.layer,
            );
            box_count += 1;
        }

        // 3. Tumbling miniature textured voxel break particles.
        for (self.particles.items) |particle| {
            if (box_count >= out_boxes.len) {
                break;
            }
            const remaining_life: f32 = clamp01(1.0 - particle.age_sec / @max(particle.lifetime_sec, 0.01));
            const scaled_half: f32 = particle.half_size * (0.35 + 0.65 * remaining_life);
            const local_x: f32 = @floatCast(particle.world_pos[0] - _f64(floating_origin[0]));
            const local_y: f32 = @floatCast(particle.world_pos[1] - _f64(floating_origin[1]));
            const local_z: f32 = @floatCast(particle.world_pos[2] - _f64(floating_origin[2]));
            out_boxes[box_count] = OrientedBoxInstance.fromYawPitch(
                .{ local_x, local_y, local_z },
                .{ scaled_half, scaled_half, scaled_half },
                particle.yaw_rad,
                particle.pitch_rad,
                particle.color_rgb,
                particle.texture_layer,
            );
            box_count += 1;
        }

        // 4. 3D wooden signposts from `ServerWorld.block_entities`.
        const plank_layer: f32 = _f32(@backingInt(meshing.BlockTextureLayer.oak_planks));
        const bark_layer: f32 = _f32(@backingInt(meshing.BlockTextureLayer.oak_bark));
        var entity_iter: std.hash_map.Auto([3]i32, items.BlockEntityData).Iterator =
            world.block_entities.entities.iterator();
        while (entity_iter.next()) |entry| {
            if (entry.value_ptr.* != .sign) {
                continue;
            }
            const sign_pos: [3]i32 = entry.key_ptr.*;
            const local_x: f32 = _f32(sign_pos[0] - floating_origin[0]) + 0.5;
            const local_y: f32 = _f32(sign_pos[1] - floating_origin[1]) + 0.5;
            const local_z: f32 = _f32(sign_pos[2] - floating_origin[2]);
            appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitch(
                .{ local_x, local_y, local_z + 0.42 },
                .{ 0.06, 0.06, 0.42 },
                0.0,
                0.0,
                .{ 0.86, 0.78, 0.68 },
                bark_layer,
            ));
            appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitch(
                .{ local_x, local_y, local_z + 0.86 },
                .{ 0.46, 0.05, 0.24 },
                0.35,
                0.0,
                .{ 1.0, 0.96, 0.88 },
                plank_layer,
            ));
            appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitch(
                .{ local_x + 0.018, local_y - 0.048, local_z + 0.86 },
                .{ 0.39, 0.012, 0.18 },
                0.35,
                0.0,
                .{ 0.92, 0.87, 0.74 },
                -1.0,
            ));
        }

        return @intCast(box_count);
    }

    /// Build camera-space 3D boxes for whatever sits in the active hotbar slot (a 5-piece forged
    /// pickaxe, glowing torch, textured voxel block, handheld 3D Brass Compass with live magnetic
    /// needle, matches with flare spark, bow drill, firewood pieces, river stone, colored trail flag,
    /// wild food, stick, metal ingot, or bare hand).
    ///
    /// Called every frame by `WorldRenderer.renderWorld` (`renderer.zig`) and drawn inside its
    /// `0.0..0.001` depth-sliced viewport so the viewmodel always sits cleanly in front of nearby
    /// walls without poking through blocks.
    pub fn buildHeldItemInstances(
        self: *const WorldFxState,
        block_registry: *const voxel.BlockRegistry,
        item_registry: *const items.ItemRegistry,
        held_stack: items.ItemStack,
        visual_state: HeldItemVisualState,
        out_boxes: []OrientedBoxInstance,
    ) u32 {
        var box_count: usize = 0;

        // Smooth figure-8 walk bob + dynamic LMB/RMB swing arc.
        const bob_x: f32 = cosRad(self.walk_bob_phase) * 0.022 * self.walk_bob_blend;
        const bob_z: f32 = @abs(sinRad(self.walk_bob_phase)) * 0.020 * self.walk_bob_blend;
        const swing_arc: f32 = if (self.swing_progress > 0.0) sinRad(self.swing_progress * pi) else 0.0;

        const base_x: f32 = 0.44 + bob_x - swing_arc * 0.16;
        const base_y: f32 = 0.80 + swing_arc * 0.12;
        const base_z: f32 = -0.34 + bob_z - swing_arc * 0.10;
        const base_yaw: f32 = -0.52 + swing_arc * 0.42;
        const base_pitch: f32 = -0.18 - swing_arc * 0.88;
        const bi: items.BuiltInItems = item_registry.built_ins;
        const bark_layer: f32 = _f32(@backingInt(meshing.BlockTextureLayer.spruce_bark));
        const oak_bark_layer: f32 = _f32(@backingInt(meshing.BlockTextureLayer.oak_bark));

        switch (held_stack.payload) {
            .procedural_tool => {
                // Iconic angled 3D Forged Pickaxe: oak shaft, gold collar, curved twin-tip steel head.
                const pickaxe_yaw: f32 = -1.12 + swing_arc * 0.55;
                const pickaxe_pitch: f32 = -0.26 - swing_arc * 0.92;
                appendRotatedLocalBox(
                    out_boxes,
                    &box_count,
                    .{ base_x, base_y, base_z },
                    pickaxe_yaw,
                    pickaxe_pitch,
                    .{ 0.0, 0.0, 0.02 },
                    .{ 0.022, 0.022, 0.25 },
                    .{ 0.78, 0.56, 0.34 },
                    _f32(@backingInt(meshing.BlockTextureLayer.oak_planks)),
                );
                appendRotatedLocalBox(
                    out_boxes,
                    &box_count,
                    .{ base_x, base_y, base_z },
                    pickaxe_yaw,
                    pickaxe_pitch,
                    .{ 0.0, 0.0, 0.22 },
                    .{ 0.042, 0.042, 0.036 },
                    .{ 0.94, 0.78, 0.28 },
                    -1.0,
                );
                appendRotatedLocalBox(
                    out_boxes,
                    &box_count,
                    .{ base_x, base_y, base_z },
                    pickaxe_yaw,
                    pickaxe_pitch,
                    .{ 0.0, 0.0, 0.26 },
                    .{ 0.030, 0.145, 0.036 },
                    .{ 0.76, 0.81, 0.88 },
                    -1.0,
                );
                appendRotatedLocalBox(
                    out_boxes,
                    &box_count,
                    .{ base_x, base_y, base_z },
                    pickaxe_yaw,
                    pickaxe_pitch,
                    .{ 0.0, 0.19, 0.21 },
                    .{ 0.024, 0.068, 0.026 },
                    .{ 0.88, 0.92, 0.98 },
                    -1.0,
                );
                appendRotatedLocalBox(
                    out_boxes,
                    &box_count,
                    .{ base_x, base_y, base_z },
                    pickaxe_yaw,
                    pickaxe_pitch,
                    .{ 0.0, -0.19, 0.21 },
                    .{ 0.024, 0.068, 0.026 },
                    .{ 0.66, 0.72, 0.80 },
                    -1.0,
                );
            },
            .base_item => |item_id| {
                const spec: items.BaseItemSpec = item_registry.specOf(item_id);
                if (spec.placed_block_type) |block_type| {
                    const visual: BoxVisual = boxVisualForBlock(block_registry, block_type);
                    const is_torch: bool = block_type == block_registry.built_ins.torch;
                    if (is_torch) {
                        appendRotatedLocalBox(
                            out_boxes,
                            &box_count,
                            .{ base_x, base_y, base_z },
                            base_yaw,
                            base_pitch,
                            .{ 0.0, 0.0, 0.0 },
                            .{ 0.032, 0.032, 0.16 },
                            .{ 0.85, 0.64, 0.38 },
                            oak_bark_layer,
                        );
                        appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitchEmissive(
                            .{
                                base_x + rotateYawPitchLocal(.{ 0.0, 0.0, 0.18 }, base_yaw, base_pitch)[0],
                                base_y + rotateYawPitchLocal(.{ 0.0, 0.0, 0.18 }, base_yaw, base_pitch)[1],
                                base_z + rotateYawPitchLocal(.{ 0.0, 0.0, 0.18 }, base_yaw, base_pitch)[2],
                            },
                            .{ 0.044, 0.044, 0.048 },
                            base_yaw,
                            base_pitch,
                            .{ 1.0, 0.84, 0.32 },
                            -1.0,
                            2.8,
                        ));
                    } else {
                        appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitch(
                            .{ base_x, base_y, base_z + 0.04 },
                            .{ 0.145, 0.145, 0.145 },
                            base_yaw - 0.15,
                            base_pitch + 0.20,
                            visual.tint,
                            visual.layer,
                        ));
                    }
                } else if (item_id == bi.brass_compass) {
                    // Handheld 3D Brass Compass held level right in front of lower-right view so the
                    // hiker can read magnetic North clearly without any HUD compass bar.
                    const cx: f32 = 0.24 + bob_x * 0.6;
                    const cy: f32 = 0.68;
                    const cz: f32 = -0.24 + bob_z * 0.5;
                    const tilt_pitch: f32 = 0.72;
                    // Octagonal-stepped machined brass body + rim.
                    appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitch(
                        .{ cx, cy, cz },
                        .{ 0.105, 0.105, 0.016 },
                        0.0,
                        tilt_pitch,
                        .{ 0.78, 0.60, 0.22 },
                        -1.0,
                    ));
                    appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitch(
                        .{ cx, cy, cz },
                        .{ 0.105, 0.105, 0.015 },
                        0.7854,
                        tilt_pitch,
                        .{ 0.72, 0.54, 0.18 },
                        -1.0,
                    ));
                    // Recessed ivory dial face.
                    const dial_off: [3]f32 = rotateYawPitchLocal(.{ 0.0, 0.0, 0.014 }, 0.0, tilt_pitch);
                    appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitch(
                        .{ cx + dial_off[0], cy + dial_off[1], cz + dial_off[2] },
                        .{ 0.082, 0.082, 0.005 },
                        0.0,
                        tilt_pitch,
                        .{ 0.94, 0.90, 0.80 },
                        -1.0,
                    ));
                    // Subtle brass bezel rim ring (top/bottom/left/right ticks).
                    const ticks = [_][3]f32{
                        .{ 0.0, 0.070, 0.019 },
                        .{ 0.0, -0.070, 0.019 },
                        .{ 0.070, 0.0, 0.019 },
                        .{ -0.070, 0.0, 0.019 },
                    };
                    for (ticks, 0..) |tk, idx| {
                        const t_off: [3]f32 = rotateYawPitchLocal(tk, 0.0, tilt_pitch);
                        const tick_col: [3]f32 = if (idx == 0) .{ 0.82, 0.16, 0.12 } else .{ 0.28, 0.24, 0.18 };
                        appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitch(
                            .{ cx + t_off[0], cy + t_off[1], cz + t_off[2] },
                            .{ 0.007, 0.012, 0.004 },
                            0.0,
                            tilt_pitch,
                            tick_col,
                            -1.0,
                        ));
                    }
                    // Two-tone spring-damped magnetic needle rotating in the dial's local plane.
                    // `compass_needle_rel_yaw == 0` points straight ahead along +Y (North!).
                    const nyaw: f32 = visual_state.compass_needle_rel_yaw;
                    const nx: f32 = -sinRad(nyaw);
                    const ny: f32 = cosRad(nyaw);
                    // Build full rotation: first spin around dial Z by `nyaw`, then tilt by `tilt_pitch`.
                    const hp: f32 = tilt_pitch * 0.5;
                    const hy: f32 = nyaw * 0.5;
                    const cx_q: f32 = cosRad(hp);
                    const sx_q: f32 = sinRad(hp);
                    const cz_q: f32 = cosRad(hy);
                    const sz_q: f32 = sinRad(hy);
                    // Hamilton product q_pitch_x * q_yaw_z:
                    const needle_quat: [4]f32 = .{
                        sx_q * cz_q,
                        -sx_q * sz_q,
                        cx_q * sz_q,
                        cx_q * cz_q,
                    };
                    const n_tip_local: [3]f32 = rotateYawPitchLocal(
                        .{ nx * 0.032, ny * 0.032, 0.024 },
                        0.0,
                        tilt_pitch,
                    );
                    appendBox(out_boxes, &box_count, OrientedBoxInstance.fromQuat(
                        .{ cx + n_tip_local[0], cy + n_tip_local[1], cz + n_tip_local[2] },
                        .{ 0.009, 0.034, 0.004 },
                        needle_quat,
                        .{ 0.90, 0.14, 0.10 },
                        -1.0,
                    ));
                    const s_tip_local: [3]f32 = rotateYawPitchLocal(
                        .{ -nx * 0.028, -ny * 0.028, 0.024 },
                        0.0,
                        tilt_pitch,
                    );
                    appendBox(out_boxes, &box_count, OrientedBoxInstance.fromQuat(
                        .{ cx + s_tip_local[0], cy + s_tip_local[1], cz + s_tip_local[2] },
                        .{ 0.008, 0.030, 0.004 },
                        needle_quat,
                        .{ 0.24, 0.28, 0.34 },
                        -1.0,
                    ));
                    // Center brass pivot pin.
                    const pin_off: [3]f32 = rotateYawPitchLocal(.{ 0.0, 0.0, 0.027 }, 0.0, tilt_pitch);
                    appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitch(
                        .{ cx + pin_off[0], cy + pin_off[1], cz + pin_off[2] },
                        .{ 0.011, 0.011, 0.005 },
                        0.0,
                        tilt_pitch,
                        .{ 0.92, 0.74, 0.28 },
                        -1.0,
                    ));
                } else if (item_id == bi.matches) {
                    // Matchbox + held pine matchstick with crimson phosphorus head (+ live strike flare!).
                    appendRotatedLocalBox(
                        out_boxes,
                        &box_count,
                        .{ base_x + 0.06, base_y - 0.04, base_z - 0.02 },
                        base_yaw + 0.22,
                        base_pitch + 0.15,
                        .{ 0.0, 0.0, 0.0 },
                        .{ 0.068, 0.092, 0.028 },
                        .{ 0.76, 0.24, 0.18 },
                        -1.0,
                    );
                    appendRotatedLocalBox(
                        out_boxes,
                        &box_count,
                        .{ base_x + 0.06, base_y - 0.04, base_z - 0.02 },
                        base_yaw + 0.22,
                        base_pitch + 0.15,
                        .{ 0.070, 0.0, 0.0 },
                        .{ 0.006, 0.086, 0.024 },
                        .{ 0.26, 0.18, 0.14 },
                        -1.0,
                    );
                    appendRotatedLocalBox(
                        out_boxes,
                        &box_count,
                        .{ base_x - 0.07, base_y + 0.05, base_z + 0.02 },
                        base_yaw - 0.35,
                        base_pitch - 0.15,
                        .{ 0.0, 0.0, 0.06 },
                        .{ 0.010, 0.010, 0.11 },
                        .{ 0.90, 0.78, 0.56 },
                        -1.0,
                    );
                    const head_off: [3]f32 = rotateYawPitchLocal(
                        .{ 0.0, 0.0, 0.17 },
                        base_yaw - 0.35,
                        base_pitch - 0.15,
                    );
                    const head_pos: [3]f32 = .{
                        base_x - 0.07 + head_off[0],
                        base_y + 0.05 + head_off[1],
                        base_z + 0.02 + head_off[2],
                    };
                    appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitch(
                        head_pos,
                        .{ 0.016, 0.016, 0.020 },
                        base_yaw - 0.35,
                        base_pitch - 0.15,
                        .{ 0.86, 0.18, 0.14 },
                        -1.0,
                    ));
                    if (visual_state.match_flare_t > 0.01) {
                        const flare_s: f32 = 0.028 + visual_state.match_flare_t * 0.038;
                        appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitchEmissive(
                            .{ head_pos[0], head_pos[1], head_pos[2] + 0.025 },
                            .{ flare_s, flare_s, flare_s * 1.4 },
                            base_yaw,
                            0.0,
                            .{ 1.0, 0.68, 0.18 },
                            -1.0,
                            4.2,
                        ));
                    }
                } else if (item_id == bi.bow_drill) {
                    const spin_jitter: f32 = if (visual_state.bow_drill_t > 0.0)
                        sinRad(visual_state.bow_drill_t * 28.0) * 0.03
                    else
                        0.0;
                    appendRotatedLocalBox(
                        out_boxes,
                        &box_count,
                        .{ base_x + spin_jitter, base_y, base_z },
                        base_yaw,
                        base_pitch,
                        .{ 0.0, 0.0, 0.06 },
                        .{ 0.16, 0.018, 0.018 },
                        .{ 0.62, 0.42, 0.24 },
                        oak_bark_layer,
                    );
                    appendRotatedLocalBox(
                        out_boxes,
                        &box_count,
                        .{ base_x, base_y, base_z },
                        base_yaw,
                        base_pitch,
                        .{ 0.0, 0.0, 0.02 },
                        .{ 0.016, 0.016, 0.18 },
                        .{ 0.78, 0.58, 0.34 },
                        oak_bark_layer,
                    );
                    if (visual_state.bow_drill_t > 0.05) {
                        appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitchEmissive(
                            .{ base_x, base_y + 0.08, base_z - 0.08 },
                            .{ 0.022, 0.022, 0.022 },
                            0.0,
                            0.0,
                            .{ 1.0, 0.36, 0.08 },
                            -1.0,
                            visual_state.bow_drill_t * 3.0,
                        ));
                    }
                } else if (item_id == bi.firewood_twig) {
                    appendRotatedLocalBox(
                        out_boxes,
                        &box_count,
                        .{ base_x, base_y, base_z },
                        base_yaw - 0.30,
                        base_pitch - 0.08,
                        .{ 0.0, 0.0, 0.04 },
                        .{ 0.020, 0.020, 0.21 },
                        .{ 0.74, 0.54, 0.34 },
                        bark_layer,
                    );
                } else if (item_id == bi.firewood_branch) {
                    appendRotatedLocalBox(
                        out_boxes,
                        &box_count,
                        .{ base_x, base_y, base_z },
                        base_yaw - 0.22,
                        base_pitch - 0.04,
                        .{ 0.0, 0.0, 0.03 },
                        .{ 0.042, 0.042, 0.25 },
                        .{ 0.68, 0.48, 0.30 },
                        bark_layer,
                    );
                } else if (item_id == bi.firewood_log) {
                    appendRotatedLocalBox(
                        out_boxes,
                        &box_count,
                        .{ base_x, base_y, base_z },
                        base_yaw - 0.14,
                        base_pitch + 0.04,
                        .{ 0.0, 0.0, 0.02 },
                        .{ 0.072, 0.072, 0.28 },
                        .{ 0.62, 0.44, 0.28 },
                        oak_bark_layer,
                    );
                } else if (item_id == bi.river_stone) {
                    appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitch(
                        .{ base_x, base_y, base_z + 0.02 },
                        .{ 0.095, 0.082, 0.062 },
                        base_yaw,
                        base_pitch + 0.18,
                        .{ 0.62, 0.66, 0.70 },
                        _f32(@backingInt(meshing.BlockTextureLayer.river_pebbles)),
                    ));
                } else if (item_id == bi.trail_flag) {
                    const flag_rgb: [3]f32 = switch (visual_state.active_flag_color & 3) {
                        0 => .{ 0.98, 0.46, 0.08 }, // blazing trail orange
                        1 => .{ 0.96, 0.86, 0.16 }, // snare yellow
                        2 => .{ 0.20, 0.62, 0.98 }, // creek blue
                        else => .{ 0.92, 0.18, 0.18 }, // camp crimson
                    };
                    appendRotatedLocalBox(
                        out_boxes,
                        &box_count,
                        .{ base_x, base_y, base_z },
                        base_yaw,
                        base_pitch + 0.12,
                        .{ 0.0, 0.0, 0.06 },
                        .{ 0.056, 0.012, 0.16 },
                        flag_rgb,
                        -1.0,
                    );
                    appendRotatedLocalBox(
                        out_boxes,
                        &box_count,
                        .{ base_x, base_y, base_z },
                        base_yaw + 0.18,
                        base_pitch + 0.18,
                        .{ 0.03, 0.01, -0.02 },
                        .{ 0.036, 0.010, 0.12 },
                        flag_rgb,
                        -1.0,
                    );
                } else if (item_id == bi.plant_fiber) {
                    appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitch(
                        .{ base_x, base_y, base_z + 0.02 },
                        .{ 0.085, 0.065, 0.055 },
                        base_yaw,
                        base_pitch + 0.12,
                        .{ 0.76, 0.66, 0.42 },
                        -1.0,
                    ));
                } else if (item_id == bi.raw_rabbit or item_id == bi.cooked_rabbit or item_id == bi.charred_meat) {
                    const meat_col: [3]f32 = if (item_id == bi.raw_rabbit)
                        .{ 0.84, 0.44, 0.42 }
                    else if (item_id == bi.cooked_rabbit)
                        .{ 0.66, 0.36, 0.16 }
                    else
                        .{ 0.14, 0.12, 0.12 };
                    appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitch(
                        .{ base_x, base_y, base_z + 0.02 },
                        .{ 0.095, 0.065, 0.048 },
                        base_yaw,
                        base_pitch + 0.18,
                        meat_col,
                        -1.0,
                    ));
                } else if (item_id == bi.raw_trout or item_id == bi.cooked_trout) {
                    const fish_col: [3]f32 = if (item_id == bi.raw_trout)
                        .{ 0.60, 0.74, 0.78 }
                    else
                        .{ 0.78, 0.56, 0.28 };
                    appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitch(
                        .{ base_x, base_y, base_z + 0.02 },
                        .{ 0.135, 0.038, 0.046 },
                        base_yaw - 0.20,
                        base_pitch + 0.16,
                        fish_col,
                        -1.0,
                    ));
                } else if (item_id == bi.wild_berries) {
                    appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitch(
                        .{ base_x, base_y, base_z + 0.02 },
                        .{ 0.062, 0.062, 0.048 },
                        base_yaw,
                        base_pitch + 0.14,
                        .{ 0.78, 0.14, 0.24 },
                        -1.0,
                    ));
                } else if (item_id == bi.rabbit_snare) {
                    appendRotatedLocalBox(
                        out_boxes,
                        &box_count,
                        .{ base_x, base_y, base_z },
                        base_yaw - 0.15,
                        base_pitch + 0.12,
                        .{ -0.04, 0.0, 0.02 },
                        .{ 0.018, 0.018, 0.16 },
                        .{ 0.66, 0.46, 0.28 },
                        bark_layer,
                    );
                    appendRotatedLocalBox(
                        out_boxes,
                        &box_count,
                        .{ base_x, base_y, base_z },
                        base_yaw,
                        base_pitch + 0.25,
                        .{ 0.03, 0.0, 0.05 },
                        .{ 0.075, 0.014, 0.014 },
                        .{ 0.86, 0.78, 0.56 },
                        -1.0,
                    );
                    appendRotatedLocalBox(
                        out_boxes,
                        &box_count,
                        .{ base_x, base_y, base_z },
                        base_yaw,
                        base_pitch + 0.25,
                        .{ 0.03, 0.0, -0.02 },
                        .{ 0.062, 0.012, 0.012 },
                        .{ 0.86, 0.78, 0.56 },
                        -1.0,
                    );
                } else if (item_id == bi.fish_trap) {
                    appendRotatedLocalBox(
                        out_boxes,
                        &box_count,
                        .{ base_x, base_y, base_z },
                        base_yaw - 0.18,
                        base_pitch + 0.16,
                        .{ 0.0, 0.0, 0.02 },
                        .{ 0.115, 0.078, 0.078 },
                        .{ 0.68, 0.52, 0.28 },
                        oak_bark_layer,
                    );
                    appendRotatedLocalBox(
                        out_boxes,
                        &box_count,
                        .{ base_x, base_y, base_z },
                        base_yaw - 0.18,
                        base_pitch + 0.16,
                        .{ 0.08, 0.0, 0.02 },
                        .{ 0.028, 0.056, 0.056 },
                        .{ 0.24, 0.17, 0.10 },
                        -1.0,
                    );
                } else if (item_id == bi.stick) {
                    appendRotatedLocalBox(
                        out_boxes,
                        &box_count,
                        .{ base_x, base_y, base_z },
                        base_yaw - 0.35,
                        base_pitch - 0.10,
                        .{ 0.0, 0.0, 0.04 },
                        .{ 0.024, 0.024, 0.22 },
                        .{ 0.82, 0.60, 0.36 },
                        oak_bark_layer,
                    );
                } else {
                    const ingot_color: [3]f32 = if (item_id == bi.gold_ingot)
                        .{ 0.96, 0.78, 0.26 }
                    else if (item_id == bi.iron_ingot)
                        .{ 0.80, 0.84, 0.88 }
                    else
                        .{ 0.34, 0.34, 0.38 };
                    appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitch(
                        .{ base_x, base_y, base_z + 0.02 },
                        .{ 0.11, 0.06, 0.045 },
                        base_yaw,
                        base_pitch + 0.25,
                        ingot_color,
                        -1.0,
                    ));
                }
            },
            .empty => {
                appendBox(out_boxes, &box_count, OrientedBoxInstance.fromYawPitch(
                    .{ base_x + 0.05, base_y - 0.06, base_z - 0.04 },
                    .{ 0.075, 0.18, 0.075 },
                    base_yaw + 0.12,
                    base_pitch - 0.10,
                    .{ 0.86, 0.68, 0.54 },
                    -1.0,
                ));
            },
        }

        return @intCast(box_count);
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

    // Emit world boxes (mobs + drops + 3D sign) onto a heap buffer (keeping WASM stack lean).
    const world_boxes: []OrientedBoxInstance = try testing_allocator.alloc(OrientedBoxInstance, max_world_boxes);
    defer testing_allocator.free(world_boxes);
    const world_count: u32 = fx.buildWorldBoxInstances(&world, .{ 0, 0, 0 }, world_boxes);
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
        .{},
        &held_boxes,
    );
    try expectEqual(@as(u32, 5), held_count);
}

/// How far the middle of box `to` lies from that of box `from`, along the horizontal direction `axis`. For the test.
fn boxOffsetAlong(axis: Vec3, from: OrientedBoxInstance, to: OrientedBoxInstance) f32 {
    return axis[0] * (to.center_pad[0] - from.center_pad[0]) + axis[1] * (to.center_pad[1] - from.center_pad[1]);
}

test "a co-op hiker is drawn facing the way their own player walks" {
    const physics = @import("physics.zig");
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    try block_reg.registerBuiltInBlocks();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    try item_reg.registerBuiltInItems(&block_reg);
    var world: world_sim.ServerWorld = .init(testing_allocator, 12345, &block_reg, &item_reg);
    defer world.deinit();
    const hiker_pos: [3]f64 = .{ 4.0, 4.0, 13.0 };
    var player: physics.VoxelPhysicsWorld = try .init(testing_allocator, &world, hiker_pos);
    defer player.deinit();

    for ([_]f32{ 0.0, 0.9, 0.5 * pi, -2.2 }) |player_yaw_rad| {
        // What the hiker's own game does with that yaw, against what the others draw when they receive it.
        player.yaw_rad = player_yaw_rad;
        const forward: Vec3 = player.horizontalForward();
        const right: Vec3 = player.horizontalRight();
        var fx: WorldFxState = .init(testing_allocator, 99);
        defer fx.deinit();
        fx.upsertRemoteHiker(7, hiker_pos, player_yaw_rad, 0.0, 0.0, 0, 0, "Tester");
        var boxes: [12]OrientedBoxInstance = undefined;
        var box_count: usize = 0;
        fx.emitTier1RemoteHikers(player.floating_origin, &boxes, &box_count);
        try expectEqual(@as(usize, 9), box_count);

        const torso: OrientedBoxInstance = boxes[0];
        const backpack: OrientedBoxInstance = boxes[1];
        const right_arm: OrientedBoxInstance = boxes[6];
        try expectApproxEqAbs(@as(f32, -0.22), boxOffsetAlong(forward, torso, backpack), 1.0e-4);
        try expectApproxEqAbs(@as(f32, 0.34), boxOffsetAlong(right, torso, right_arm), 1.0e-4);
        // The boxes themselves turn too: the torso's local +Y points ahead.
        const torso_ahead: Vec = zm.rotate(torso.quat, vec(0.0, 1.0, 0.0));
        try expectApproxEqAbs(@as(f32, 1.0), torso_ahead[0] * forward[0] + torso_ahead[1] * forward[1], 1.0e-4);
    }
}
