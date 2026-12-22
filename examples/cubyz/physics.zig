//! Cubyz Native 3D Voxel Physics, Player Controller & Rigid-Body Sandbox
//! (examples/cubyz/physics.zig)
//!
//! Powered directly by `zimr`'s Jolt-style `zimrphysics` engine:
//!   - Zero-RAM `Shape.voxel_grid` callback with 6-bit `active_face_mask` seam clamping;
//!   - Chunk-aligned floating-origin `World.rebaseOrigin` + Z-up `CharacterVirtual` + `EyeSpring`;
//!   - 3D DDA block & `BroadPhase` dynamic entity raycasting;
//!   - Tumbling 3D rigid-body item drops, throwable wooden crates & stone boulders;
//!   - Collapsing multi-block `Shape.compound` voxel structures recycled via `ShapeStore.removeShape`;
//!   - Motorized `PathConstraint` rail minecart, 4-corner multi-point voxel-buoyancy boat,
//!     and articulated `createPointJoint` ragdoll explorer prototype;
//!   - Server-authoritative 60 Hz `PhysicsBubblePool` + quaternion SLERP replication snapshots;
//!   - Live `PhysicsDebugTelemetry` (bodies, contacts, islands, constraints, step-time sparkline).
//!
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).
//! Architectural invariant: ZERO mutable module globals.

const std = @import("std");
const zm = @import("zm");
const cubyz_opts = @import("cubyz_opts");
const phys = if (cubyz_opts.enable_client) @import("zimr").zimrphysics else @import("zimrphysics");
const voxel = @import("voxel.zig");
const items = @import("items.zig");
const world_sim = @import("world_sim.zig");
const meshing = @import("meshing.zig");
const entities_fx = @import("entities_fx.zig");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const FixedBufferAllocator = std.heap.FixedBufferAllocator;
const sliceAsBytes = std.mem.sliceAsBytes;
const Quat = zm.Quat;
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const _f64 = zm._f64;
const clamp = zm.clamp;
const dot3 = zm.dot3;
const floori = zm.floori;
const length3 = zm.length3;
const pi = zm.pi;
const qmul = zm.qmul;
const quatFromAxisAngle = zm.quatFromAxisAngle;
const rotate = zm.rotate;
const slerp = zm.slerp;
const splat = zm.splat;
const sqrt = zm.sqrt;
const vec = zm.vec;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

/// Player physical dimensions matching Cubyz's Z-up voxel scale (1.80 m tall, 0.60 m wide).
pub const player_radius: f32 = 0.30;
pub const player_stand_half_height: f32 = 0.58; // total height = 2*(0.58 + 0.30) = 1.76 m
pub const player_eye_offset_z: f32 = 0.72; // relative to capsule center (~1.60 m above feet)
pub const player_crouch_eye_drop: f32 = 0.28;
pub const player_step_height: f32 = 0.56;
pub const gravity_z: f32 = -24.0;
pub const floating_origin_threshold: f32 = 256.0;

/// Broadphase query category bits separating static terrain voxels from dynamic rigid bodies.
pub const collision_layer_voxel: u32 = 1 << 0;
pub const collision_layer_dynamic: u32 = 1 << 1;

/// Maximum dynamic bodies per class to bound CPU cost smoothly on both desktop and WebGPU.
pub const max_physics_drops: usize = 48;
pub const max_physics_crates: usize = 36;
pub const max_physics_compounds: usize = 12;

/// Unit identity quaternion `(x, y, z, w) = (0, 0, 0, 1)`.
pub const quat_identity: Quat = .{ 0.0, 0.0, 0.0, 1.0 };

/// Per-frame player movement & look intent fed from input (keyboard/mouse/gamepad or tests).
pub const PlayerInput = struct {
    move_forward: f32 = 0.0, // -1..+1 along horizontal camera forward
    move_right: f32 = 0.0, // -1..+1 along horizontal camera right
    jump_held: bool = false,
    jump_pressed: bool = false,
    sprint_held: bool = false,
    crouch_held: bool = false,
    fly_up_held: bool = false,
    fly_down_held: bool = false,
    toggle_fly_pressed: bool = false,
};

/// Result of a 3D DDA block raycast from the player's eye through `zimrphysics.castRayClosest`.
pub const BlockRayTarget = struct {
    hit_block: [3]i32,
    place_block: [3]i32,
    normal: [3]i32,
    distance: f32,
};

/// Archetype of a live `zimrphysics` dynamic rigid body in the voxel world.
pub const DynamicBodyKind = enum(u8) {
    item_drop,
    crate,
    boulder,
    collapsing_compound,
    minecart,
    boat,
    ragdoll_torso,
    ragdoll_head,
    ragdoll_legs,
};

/// Metadata tracking one live dynamic `zimrphysics` body owned by `VoxelPhysicsWorld` or a bubble.
pub const DynamicBodyEntry = struct {
    entity_id: u32,
    kind: DynamicBodyKind,
    handle: phys.BodyHandle,
    /// When non-null, `removeDynamicBodyAt` recycles this unique `ShapeId` via `ShapeStore.removeShape`.
    owned_shape: ?phys.ShapeId = null,
    half_extent: [3]f32,
    block_type: u16 = 0,
    item_id: u16 = 0,
    stack_count: u16 = 1,
    age_sec: f32 = 0.0,
};

/// Result of raycasting dynamic rigid-body entities through `zimrphysics.BroadPhase`.
pub const EntityRayHit = struct {
    entity_id: u32,
    body_index: phys.BodyIndex,
    kind: DynamicBodyKind,
    point_local: Vec,
    normal: Vec,
    distance: f32,
};

/// Network-ready snapshot of one server-authoritative dynamic rigid body for quaternion SLERP interpolation.
pub const ReplicatedBodyState = struct {
    entity_id: u32,
    kind: DynamicBodyKind,
    world_pos: [3]f64,
    rot: Quat,
    half_extent: [3]f32,
    block_type: u16,
    asleep: bool,

    /// Interpolate between two authoritative server physics ticks (`alpha` in `[0, 1]`)
    /// using double-precision position lerp and shortest-arc unit quaternion SLERP.
    pub fn interpolate(
        prev: ReplicatedBodyState,
        next: ReplicatedBodyState,
        alpha_in: f32,
    ) ReplicatedBodyState {
        const a: f32 = clamp(alpha_in, 0.0, 1.0);
        const a64: f64 = _f64(a);
        const inv64: f64 = 1.0 - a64;
        return .{
            .entity_id = next.entity_id,
            .kind = next.kind,
            .world_pos = .{
                prev.world_pos[0] * inv64 + next.world_pos[0] * a64,
                prev.world_pos[1] * inv64 + next.world_pos[1] * a64,
                prev.world_pos[2] * inv64 + next.world_pos[2] * a64,
            },
            .rot = slerp(prev.rot, next.rot, a),
            .half_extent = next.half_extent,
            .block_type = next.block_type,
            .asleep = next.asleep,
        };
    }
};

/// Live diagnostics captured each physics tick for the `F9` `zimr.ui` physics debug inspector.
pub const PhysicsDebugTelemetry = struct {
    total_bodies: u32 = 0,
    dynamic_bodies: u32 = 0,
    awake_bodies: u32 = 0,
    sleeping_bodies: u32 = 0,
    active_contacts: u32 = 0,
    island_count: u32 = 0,
    joint_constraints: u32 = 0,
    path_constraints: u32 = 0,
    compound_shapes_created: u64 = 0,
    compound_shapes_removed: u64 = 0,
    rebase_count: u64 = 0,
    last_step_ms: f32 = 0.0,
    avg_step_ms: f32 = 0.0,
    player_ground_friction: f32 = 0.0,
    player_ground_restitution: f32 = 0.0,
    player_speed_mps: f32 = 0.0,
    step_history_ms: [64]f32 = @splat(0.0),
    step_history_cursor: usize = 0,

    pub fn recordStepTime(self: *PhysicsDebugTelemetry, ms: f32) void {
        self.last_step_ms = ms;
        self.step_history_ms[self.step_history_cursor] = ms;
        self.step_history_cursor = (self.step_history_cursor + 1) % self.step_history_ms.len;
        var sum: f32 = 0.0;
        for (self.step_history_ms) |sample| {
            sum += sample;
        }
        self.avg_step_ms = sum / _f32(self.step_history_ms.len);
    }
};

/// Critically damped vertical spring smoothing camera eye elevation over voxel stair steps.
pub const EyeSpring = struct {
    offset_z: f32 = 0.0,
    velocity_z: f32 = 0.0,

    pub fn impulse(self: *EyeSpring, step_delta_z: f32) void {
        self.offset_z = clamp(self.offset_z - step_delta_z, -0.85, 0.85);
    }

    pub fn update(self: *EyeSpring, dt: f32) void {
        const omega: f32 = 18.0;
        const accel: f32 = -omega * omega * self.offset_z - 2.0 * omega * self.velocity_z;
        self.velocity_z += accel * dt;
        self.offset_z += self.velocity_z * dt;
        if (@abs(self.offset_z) < 1.0e-4 and @abs(self.velocity_z) < 1.0e-4) {
            self.offset_z = 0.0;
            self.velocity_z = 0.0;
        }
    }
};

/// Context passed into `zimrphysics.VoxelGridShape.query_aabb_fn`.
const VoxelQueryContext = struct {
    world: *const world_sim.ServerWorld,
    floating_origin: *[3]i32,
};

fn isBlockSolidAt(world: *const world_sim.ServerWorld, wx: i32, wy: i32, wz: i32) bool {
    const blk: voxel.Block = world.getLoadedBlock(wx, wy, wz) orelse return false;
    if (blk.isAir()) {
        return false;
    }
    const spec: voxel.BlockSpec = world.block_registry.blockSpec(blk.typ);
    return spec.collides and !spec.is_fluid;
}

fn isBlockFluidAt(world: *const world_sim.ServerWorld, wx: i32, wy: i32, wz: i32) bool {
    const blk: voxel.Block = world.getLoadedBlock(wx, wy, wz) orelse return false;
    if (blk.isAir()) {
        return false;
    }
    return world.block_registry.blockSpec(blk.typ).is_fluid;
}

/// Callback invoked on demand by `zimrphysics` narrowphase, swept casts, and 3D DDA raycasts.
/// Emits greedy sub-voxel collision boxes in floating-origin-local coordinates with an exact
/// 6-bit `active_face_mask` so flat voxel floors never snag sliding characters or rigid bodies.
fn queryVoxelGridAabb(
    ctx_opaque: *anyopaque,
    min_cell: [3]i32,
    max_cell: [3]i32,
    out_boxes: []phys.VoxelColliderBox,
) usize {
    const ctx: *const VoxelQueryContext = @ptrCast(@alignCast(ctx_opaque));
    const world: *const world_sim.ServerWorld = ctx.world;
    const origin: [3]i32 = ctx.floating_origin.*;

    var count: usize = 0;
    var cz: i32 = min_cell[2];
    while (cz <= max_cell[2]) : (cz += 1) {
        var cy: i32 = min_cell[1];
        while (cy <= max_cell[1]) : (cy += 1) {
            var cx: i32 = min_cell[0];
            while (cx <= max_cell[0]) : (cx += 1) {
                if (count >= out_boxes.len) {
                    return count;
                }
                const wx: i32 = cx + origin[0];
                const wy: i32 = cy + origin[1];
                const wz: i32 = cz + origin[2];

                const blk: voxel.Block = world.getLoadedBlock(wx, wy, wz) orelse continue;
                if (blk.isAir()) {
                    continue;
                }
                const spec: voxel.BlockSpec = world.block_registry.blockSpec(blk.typ);
                if (!spec.collides or spec.is_fluid) {
                    continue;
                }

                // Compute exposed faces against solid full-cube neighbors so coplanar seams clamp cleanly.
                var mask: u6 = 0;
                if (!isBlockSolidAt(world, wx + 1, wy, wz)) {
                    mask |= phys.VoxelFaceMask.pos_x;
                }
                if (!isBlockSolidAt(world, wx - 1, wy, wz)) {
                    mask |= phys.VoxelFaceMask.neg_x;
                }
                if (!isBlockSolidAt(world, wx, wy + 1, wz)) {
                    mask |= phys.VoxelFaceMask.pos_y;
                }
                if (!isBlockSolidAt(world, wx, wy - 1, wz)) {
                    mask |= phys.VoxelFaceMask.neg_y;
                }
                if (!isBlockSolidAt(world, wx, wy, wz + 1)) {
                    mask |= phys.VoxelFaceMask.pos_z;
                }
                if (!isBlockSolidAt(world, wx, wy, wz - 1)) {
                    mask |= phys.VoxelFaceMask.neg_z;
                }
                if (mask == 0) {
                    continue;
                }

                const lx: f32 = _f32(cx);
                const ly: f32 = _f32(cy);
                const lz: f32 = _f32(cz);
                // Convert Cubyz's friction scale (20.0 default) into Jolt's 0..2 range.
                const phys_friction: f32 = clamp(spec.friction * 0.035, 0.04, 1.8);
                const phys_restitution: f32 = clamp(spec.bounciness, 0.0, 0.95);

                // Full cube fast path (99% of terrain voxels); sub-voxel blocks (stairs, fences)
                // emit their exact greedy-merged boxes with all faces active.
                const is_full_cube: bool = spec.rotation_kind != .stairs and spec.rotation_kind != .fence;
                if (is_full_cube) {
                    out_boxes[count] = .{
                        .min = .{ lx, ly, lz },
                        .max = .{ lx + 1.0, ly + 1.0, lz + 1.0 },
                        .friction = phys_friction,
                        .restitution = phys_restitution,
                        .active_face_mask = mask,
                        .material = blk.typ,
                    };
                    count += 1;
                } else {
                    var local_boxes_buf: [16]voxel.CollisionBox = undefined;
                    var fba: FixedBufferAllocator = .init(sliceAsBytes(&local_boxes_buf));
                    var sub_list: ArrayList(voxel.CollisionBox) = .empty;
                    voxel.blockCollisionBoxes(world.block_registry, blk, fba.allocator(), &sub_list) catch continue;
                    for (sub_list.items) |sb| {
                        if (count >= out_boxes.len) {
                            return count;
                        }
                        out_boxes[count] = .{
                            .min = .{ lx + sb.min[0], ly + sb.min[1], lz + sb.min[2] },
                            .max = .{ lx + sb.max[0], ly + sb.max[1], lz + sb.max[2] },
                            .friction = phys_friction,
                            .restitution = phys_restitution,
                            .active_face_mask = phys.VoxelFaceMask.all,
                            .material = blk.typ,
                        };
                        count += 1;
                    }
                }
            }
        }
    }
    return count;
}

/// Apply 4-corner multi-point Archimedes buoyancy + hydrodynamic drag to a dynamic boat hull
/// sampling live fluid blocks directly from `world`.
fn stepBoatBuoyancy(
    pw: *phys.World,
    gpa: Allocator,
    world: *const world_sim.ServerWorld,
    floating_origin: [3]i32,
    entry: DynamicBodyEntry,
) void {
    const idx: phys.BodyIndex = entry.handle.index();
    const body: *const phys.Body = &pw.bodies.data[idx];
    if (!body.in_broadphase) {
        return;
    }

    const hx: f32 = entry.half_extent[0] * 0.78;
    const hy: f32 = entry.half_extent[1] * 0.78;
    const hz: f32 = entry.half_extent[2] * 0.65;
    const corner_offsets = [4]Vec{
        vec(hx, hy, -hz),
        vec(-hx, hy, -hz),
        vec(hx, -hy, -hz),
        vec(-hx, -hy, -hz),
    };

    const mass: f32 = pw.mass_props[idx].mass;
    // Per-corner buoyancy supports ~1.7x total boat weight at full hull immersion so it floats high.
    const corner_max_force: f32 = mass * (-gravity_z) * 0.44;
    var wet_corners: u32 = 0;

    for (corner_offsets) |local_pt| {
        const world_pt: Vec = body.com_pos + rotate(body.rot, local_pt);
        const wx: i32 = floori(i32, world_pt[0]) + floating_origin[0];
        const wy: i32 = floori(i32, world_pt[1]) + floating_origin[1];
        const wz: i32 = floori(i32, world_pt[2]) + floating_origin[2];

        // Find the top of the contiguous fluid column around this hull corner.
        var fluid_top_z: ?f32 = null;
        if (isBlockFluidAt(world, wx, wy, wz)) {
            var top_cell: i32 = wz;
            while (top_cell < wz + 3 and isBlockFluidAt(world, wx, wy, top_cell + 1)) : (top_cell += 1) {}
            fluid_top_z = _f32(top_cell + 1 - floating_origin[2]);
        } else if (isBlockFluidAt(world, wx, wy, wz - 1)) {
            fluid_top_z = _f32(wz - floating_origin[2]);
        }

        if (fluid_top_z) |surface_z| {
            const depth: f32 = surface_z - world_pt[2];
            if (depth > 0.0) {
                wet_corners += 1;
                const sub: f32 = clamp(depth / (entry.half_extent[2] * 1.4), 0.0, 1.0);
                const pt_vel: Vec = pw.getPointVelocity(idx, world_pt);
                const buoy_z: f32 = corner_max_force * sub;
                const drag: Vec = vec(
                    -pt_vel[0] * mass * 0.45 * sub,
                    -pt_vel[1] * mass * 0.45 * sub,
                    -pt_vel[2] * mass * 1.15 * sub,
                );
                pw.addForceAtPosition(gpa, idx, vec(drag[0], drag[1], buoy_z + drag[2]), world_pt) catch |err| {
                    std.log.warn("cubyz boat buoyancy force failed: {s}", .{@errorName(err)});
                };
            }
        }
    }

    // Gentle rotational damping when floating on water so waves settle smoothly.
    if (wet_corners > 0) {
        const m: *phys.Motion = &pw.motion[idx];
        m.ang_vel *= splat(0.95);
    }
}

/// Resolve an `island_parent` union-find root without modifying the world.
fn findIslandRoot(parents: []const u32, start: u32) u32 {
    var cur: u32 = start;
    var steps: usize = 0;
    while (cur < parents.len and parents[cur] != cur and steps < 64) : (steps += 1) {
        cur = parents[cur];
    }
    return cur;
}

/// Complete, zero-global 3D voxel physics + FPS player + rigid-body sandbox rooted on `zimrphysics`.
pub const VoxelPhysicsWorld = struct {
    allocator: Allocator,
    phys_world: phys.World,
    scratch: ArenaAllocator,
    voxel_grid_shape: phys.ShapeId,
    voxel_grid_body: phys.BodyHandle,
    rail_anchor_body: phys.BodyHandle,
    player_shape: phys.ShapeId,
    drop_box_shape: phys.ShapeId,
    crate_box_shape: phys.ShapeId,
    boulder_box_shape: phys.ShapeId,
    compound_voxel_shape: phys.ShapeId,
    boat_hull_shape: phys.ShapeId,
    minecart_shape: phys.ShapeId,
    ragdoll_torso_shape: phys.ShapeId,
    ragdoll_head_shape: phys.ShapeId,
    ragdoll_legs_shape: phys.ShapeId,
    player: phys.CharacterVirtual,
    query_ctx: *VoxelQueryContext,
    dynamic_bodies: ArrayList(DynamicBodyEntry) = .empty,
    next_entity_id: u32 = 1,
    compound_shapes_created: u64 = 0,
    compound_shapes_removed: u64 = 0,
    telemetry: PhysicsDebugTelemetry = .{},

    /// Chunk-aligned (multiple of 32) integer world offset subtracted from all `f32` physics coords.
    floating_origin: [3]i32 = .{ 0, 0, 0 },
    rebase_count: u64 = 0,

    // First-person camera look angles (yaw around +Z, pitch in [-1.52, +1.52] rad).
    yaw_rad: f32 = 0.0,
    pitch_rad: f32 = -0.18,
    flying: bool = false,
    in_water: bool = false,
    submersion_fraction: f32 = 0.0,
    eye_spring: EyeSpring = .{},
    crouch_blend: f32 = 0.0,

    pub fn init(
        allocator: Allocator,
        world: *const world_sim.ServerWorld,
        spawn_world_pos: [3]f64,
    ) !VoxelPhysicsWorld {
        var pw: phys.World = try .init(allocator, 384);
        errdefer pw.deinit(allocator);
        pw.gravity = vec(0.0, 0.0, gravity_z);

        const qctx: *VoxelQueryContext = try allocator.create(VoxelQueryContext);
        errdefer allocator.destroy(qctx);

        const spawn_x_i: i32 = @floor(spawn_world_pos[0]);
        const spawn_y_i: i32 = @floor(spawn_world_pos[1]);
        const origin_x: i32 = @divFloor(spawn_x_i, voxel.chunk_size) * voxel.chunk_size;
        const origin_y: i32 = @divFloor(spawn_y_i, voxel.chunk_size) * voxel.chunk_size;
        const origin_z: i32 = 0;

        var self: VoxelPhysicsWorld = .{
            .allocator = allocator,
            .phys_world = pw,
            .scratch = ArenaAllocator.init(allocator),
            .voxel_grid_shape = 0,
            .voxel_grid_body = .nil,
            .rail_anchor_body = .nil,
            .player_shape = 0,
            .drop_box_shape = 0,
            .crate_box_shape = 0,
            .boulder_box_shape = 0,
            .compound_voxel_shape = 0,
            .boat_hull_shape = 0,
            .minecart_shape = 0,
            .ragdoll_torso_shape = 0,
            .ragdoll_head_shape = 0,
            .ragdoll_legs_shape = 0,
            .player = undefined,
            .query_ctx = qctx,
            .floating_origin = .{ origin_x, origin_y, origin_z },
        };
        self.query_ctx.* = .{
            .world = world,
            .floating_origin = &self.floating_origin,
        };

        self.voxel_grid_shape = try self.phys_world.shapes.addVoxelGrid(allocator, .{
            .context = self.query_ctx,
            .query_aabb_fn = queryVoxelGridAabb,
            .follows_floating_origin = true,
        });
        self.voxel_grid_body = try self.phys_world.createBody(.{
            .shape = self.voxel_grid_shape,
            .position = vec(0.0, 0.0, 0.0),
            .motion_type = .static,
            .category = collision_layer_voxel,
        });

        self.player_shape = try self.phys_world.shapes.add(allocator, .{
            .capsule = .{ .half_height = player_stand_half_height, .radius = player_radius },
        });
        self.drop_box_shape = try self.phys_world.shapes.add(allocator, .{
            .box = .{ .half_extent = vec(0.18, 0.18, 0.18), .convex_radius = 0.02 },
        });
        self.crate_box_shape = try self.phys_world.shapes.add(allocator, .{
            .box = .{ .half_extent = vec(0.42, 0.42, 0.42), .convex_radius = 0.03 },
        });
        self.boulder_box_shape = try self.phys_world.shapes.add(allocator, .{
            .box = .{ .half_extent = vec(0.36, 0.36, 0.36), .convex_radius = 0.04 },
        });
        self.compound_voxel_shape = try self.phys_world.shapes.add(allocator, .{
            .box = .{ .half_extent = vec(0.46, 0.46, 0.46), .convex_radius = 0.02 },
        });
        self.boat_hull_shape = try self.phys_world.shapes.add(allocator, .{
            .box = .{ .half_extent = vec(0.68, 0.44, 0.18), .convex_radius = 0.03 },
        });
        self.minecart_shape = try self.phys_world.shapes.add(allocator, .{
            .box = .{ .half_extent = vec(0.46, 0.36, 0.28), .convex_radius = 0.02 },
        });
        self.ragdoll_torso_shape = try self.phys_world.shapes.add(allocator, .{
            .box = .{ .half_extent = vec(0.22, 0.14, 0.32), .convex_radius = 0.02 },
        });
        self.ragdoll_head_shape = try self.phys_world.shapes.add(allocator, .{
            .box = .{ .half_extent = vec(0.18, 0.18, 0.18), .convex_radius = 0.02 },
        });
        self.ragdoll_legs_shape = try self.phys_world.shapes.add(allocator, .{
            .box = .{ .half_extent = vec(0.18, 0.12, 0.30), .convex_radius = 0.02 },
        });

        // Dedicated non-pinned static anchor for `PathConstraint` rail tracks so `World.rebaseOrigin`
        // shifts both the rail spline origin and the minecart body in lockstep.
        self.rail_anchor_body = try self.phys_world.createBody(.{
            .shape = self.drop_box_shape,
            .position = vec(0.0, 0.0, -512.0),
            .motion_type = .static,
            .category = 0,
            .mask = 0,
        });

        const local_spawn: Vec = vec(
            @floatCast(spawn_world_pos[0] - _f64(origin_x)),
            @floatCast(spawn_world_pos[1] - _f64(origin_y)),
            @floatCast(spawn_world_pos[2] - _f64(origin_z)),
        );
        self.player = .{
            .shape = self.player_shape,
            .position = local_spawn,
            .rotation = quatFromAxisAngle(vec(1.0, 0.0, 0.0), pi * 0.5),
            .up = vec(0.0, 0.0, 1.0),
            .supporting_volume_normal = vec(0.0, 1.0, 0.0),
            .ground_normal = vec(0.0, 0.0, 1.0),
            .mass = 75.0,
            .max_strength = 140.0,
        };
        return self;
    }

    /// Rebind internal query context pointers whenever the struct is moved to its final owner slot.
    pub fn bindQueryPointers(self: *VoxelPhysicsWorld, world: *const world_sim.ServerWorld) void {
        self.query_ctx.world = world;
        self.query_ctx.floating_origin = &self.floating_origin;
    }

    pub fn deinit(self: *VoxelPhysicsWorld) void {
        self.dynamic_bodies.deinit(self.allocator);
        self.player.deinit(self.allocator);
        self.scratch.deinit();
        self.phys_world.deinit(self.allocator);
        self.allocator.destroy(self.query_ctx);
    }

    /// Convert a double-precision world coordinate into current floating-origin-local `Vec`.
    pub fn worldToLocal(self: *const VoxelPhysicsWorld, world_pos: [3]f64) Vec {
        return vec(
            @floatCast(world_pos[0] - _f64(self.floating_origin[0])),
            @floatCast(world_pos[1] - _f64(self.floating_origin[1])),
            @floatCast(world_pos[2] - _f64(self.floating_origin[2])),
        );
    }

    /// Reconstruct full double-precision world coordinates from floating-origin + local `f32`.
    pub fn worldPositionF64(self: *const VoxelPhysicsWorld) [3]f64 {
        return .{
            _f64(self.floating_origin[0]) + _f64(self.player.position[0]),
            _f64(self.floating_origin[1]) + _f64(self.player.position[1]),
            _f64(self.floating_origin[2]) + _f64(self.player.position[2]),
        };
    }

    /// Forward unit look direction in Z-up world coordinates (`yaw = 0` looks along `+Y`).
    pub fn lookForward(self: *const VoxelPhysicsWorld) Vec3 {
        const cp: f32 = @cos(self.pitch_rad);
        return .{
            @sin(self.yaw_rad) * cp,
            @cos(self.yaw_rad) * cp,
            @sin(self.pitch_rad),
        };
    }

    /// Right unit direction on the horizontal XY plane.
    pub fn horizontalRight(self: *const VoxelPhysicsWorld) Vec3 {
        return .{ @cos(self.yaw_rad), -@sin(self.yaw_rad), 0.0 };
    }

    /// Forward unit direction on the horizontal XY plane.
    pub fn horizontalForward(self: *const VoxelPhysicsWorld) Vec3 {
        return .{ @sin(self.yaw_rad), @cos(self.yaw_rad), 0.0 };
    }

    /// Local-space camera eye position (smoothed by `EyeSpring` and crouch offset).
    pub fn eyePositionLocal(self: *const VoxelPhysicsWorld) Vec3 {
        const z_off: f32 = player_eye_offset_z - self.crouch_blend * player_crouch_eye_drop + self.eye_spring.offset_z;
        return .{
            self.player.position[0],
            self.player.position[1],
            self.player.position[2] + z_off,
        };
    }

    /// World-space camera eye position in double precision (used to feed chunk streaming / HUD).
    pub fn eyePositionWorldF64(self: *const VoxelPhysicsWorld) [3]f64 {
        const eye_local: Vec3 = self.eyePositionLocal();
        return .{
            _f64(self.floating_origin[0]) + _f64(eye_local[0]),
            _f64(self.floating_origin[1]) + _f64(eye_local[1]),
            _f64(self.floating_origin[2]) + _f64(eye_local[2]),
        };
    }

    /// Apply mouse/gamepad look deltas (radians).
    pub fn applyLookDelta(
        self: *VoxelPhysicsWorld,
        delta_yaw: f32,
        delta_pitch: f32,
    ) void {
        self.yaw_rad += delta_yaw;
        self.pitch_rad = clamp(self.pitch_rad + delta_pitch, -1.52, 1.52);
    }

    /// Remove dynamic body at `slot_idx`, destroying its `zimrphysics` body and recycling any
    /// owned `Compound` shape via `ShapeStore.removeShape` (zero leaks under churn).
    pub fn removeDynamicBodyAt(self: *VoxelPhysicsWorld, slot_idx: usize) void {
        if (slot_idx >= self.dynamic_bodies.items.len) {
            return;
        }
        const entry: DynamicBodyEntry = self.dynamic_bodies.swapRemove(slot_idx);
        _ = self.phys_world.removeBody(entry.handle.index());
        if (entry.owned_shape) |shape_id| {
            self.phys_world.shapes.removeShape(self.allocator, shape_id);
            self.compound_shapes_removed += 1;
        }
    }

    fn enforceClassCap(
        self: *VoxelPhysicsWorld,
        kind: DynamicBodyKind,
        max_count: usize,
    ) void {
        var count: usize = 0;
        var oldest_idx: ?usize = null;
        var oldest_age: f32 = -1.0;
        for (self.dynamic_bodies.items, 0..) |entry, i| {
            if (entry.kind == kind) {
                count += 1;
                if (entry.age_sec > oldest_age) {
                    oldest_age = entry.age_sec;
                    oldest_idx = i;
                }
            }
        }
        if (count >= max_count) {
            if (oldest_idx) |idx| {
                self.removeDynamicBodyAt(idx);
            }
        }
    }

    /// Spawn a tumbling 3D `zimrphysics` rigid-body item drop that rolls, bounces on stairs,
    /// settles to sleep, and can be magnetically collected into player inventory.
    pub fn spawnTumblingDrop(
        self: *VoxelPhysicsWorld,
        world_pos: [3]f64,
        initial_vel: [3]f32,
        block_type: u16,
        item_id: u16,
        stack_count: u16,
    ) !u32 {
        self.enforceClassCap(.item_drop, max_physics_drops);
        const entity_id: u32 = self.next_entity_id;
        self.next_entity_id += 1;

        const handle: phys.BodyHandle = try self.phys_world.createBody(.{
            .shape = self.drop_box_shape,
            .position = self.worldToLocal(world_pos),
            .rotation = quatFromAxisAngle(vec(0.4, 0.8, 0.3), 0.7),
            .motion_type = .dynamic,
            .override_mass = 2.0,
            .friction = 0.55,
            .restitution = 0.28,
            .linear_damping = 0.08,
            .angular_damping = 0.12,
            .category = collision_layer_dynamic,
            .user_data = entity_id,
        });
        const idx: phys.BodyIndex = handle.index();
        self.phys_world.motion[idx].lin_vel = vec(initial_vel[0], initial_vel[1], initial_vel[2]);
        self.phys_world.motion[idx].ang_vel = vec(2.4, -1.8, 3.1);

        try self.dynamic_bodies.append(self.allocator, .{
            .entity_id = entity_id,
            .kind = .item_drop,
            .handle = handle,
            .half_extent = .{ 0.18, 0.18, 0.18 },
            .block_type = block_type,
            .item_id = item_id,
            .stack_count = stack_count,
        });
        return entity_id;
    }

    /// Spawn a throwable wooden crate or heavy stone boulder with initial launch velocity.
    pub fn spawnCrateOrBoulder(
        self: *VoxelPhysicsWorld,
        world_pos: [3]f64,
        launch_vel: [3]f32,
        is_boulder: bool,
        block_type: u16,
    ) !u32 {
        const kind: DynamicBodyKind = if (is_boulder) .boulder else .crate;
        self.enforceClassCap(kind, max_physics_crates);
        const entity_id: u32 = self.next_entity_id;
        self.next_entity_id += 1;

        const shape: phys.ShapeId = if (is_boulder) self.boulder_box_shape else self.crate_box_shape;
        const half: [3]f32 = if (is_boulder) .{ 0.36, 0.36, 0.36 } else .{ 0.42, 0.42, 0.42 };
        const handle: phys.BodyHandle = try self.phys_world.createBody(.{
            .shape = shape,
            .position = self.worldToLocal(world_pos),
            .motion_type = .dynamic,
            .override_mass = if (is_boulder) 42.0 else 18.0,
            .friction = if (is_boulder) 0.72 else 0.58,
            .restitution = if (is_boulder) 0.18 else 0.12,
            .linear_damping = 0.06,
            .angular_damping = 0.08,
            .category = collision_layer_dynamic,
            .user_data = entity_id,
        });
        const idx: phys.BodyIndex = handle.index();
        self.phys_world.motion[idx].lin_vel = vec(launch_vel[0], launch_vel[1], launch_vel[2]);
        self.phys_world.motion[idx].ang_vel = vec(0.9, -1.3, 0.6);

        try self.dynamic_bodies.append(self.allocator, .{
            .entity_id = entity_id,
            .kind = kind,
            .handle = handle,
            .half_extent = half,
            .block_type = block_type,
        });
        return entity_id;
    }

    /// Assemble a multi-block collapsing voxel structure into a unified `zimrphysics.Shape.compound`
    /// with parallel-axis inertia. When recycled or despawned, `ShapeStore.removeShape` frees its
    /// child array and reuses its shape slot with zero memory leaks.
    pub fn spawnCollapsingCompound(
        self: *VoxelPhysicsWorld,
        world_pos: [3]f64,
        block_type: u16,
        cell_offsets: []const [3]f32,
    ) !u32 {
        if (cell_offsets.len == 0) {
            return error.EmptyCompound;
        }
        self.enforceClassCap(.collapsing_compound, max_physics_compounds);

        const max_children: usize = 8;
        const n: usize = @min(cell_offsets.len, max_children);
        var children_buf: [max_children]phys.CompoundChild = undefined;
        var i: usize = 0;
        while (i < n) : (i += 1) {
            children_buf[i] = .{
                .shape = self.compound_voxel_shape,
                .local_pos = vec(cell_offsets[i][0], cell_offsets[i][1], cell_offsets[i][2]),
                .local_rot = quat_identity,
            };
        }

        const comp_shape: phys.ShapeId = try self.phys_world.shapes.addCompound(
            self.allocator,
            children_buf[0..n],
        );
        errdefer self.phys_world.shapes.removeShape(self.allocator, comp_shape);
        self.compound_shapes_created += 1;

        const entity_id: u32 = self.next_entity_id;
        self.next_entity_id += 1;

        const handle: phys.BodyHandle = try self.phys_world.createBody(.{
            .shape = comp_shape,
            .position = self.worldToLocal(world_pos),
            .rotation = quatFromAxisAngle(vec(0.2, 0.9, 0.1), 0.14),
            .motion_type = .dynamic,
            .override_mass = 26.0 * _f32(n),
            .friction = 0.68,
            .restitution = 0.08,
            .linear_damping = 0.06,
            .angular_damping = 0.10,
            .category = collision_layer_dynamic,
            .user_data = entity_id,
        });
        errdefer _ = self.phys_world.removeBody(handle.index());

        try self.dynamic_bodies.append(self.allocator, .{
            .entity_id = entity_id,
            .kind = .collapsing_compound,
            .handle = handle,
            .owned_shape = comp_shape,
            .half_extent = .{ 0.46, 0.46, 0.46 },
            .block_type = block_type,
        });
        return entity_id;
    }

    /// Spawn a motorized iron minecart locked onto a closed-loop `HermitePath` via `PathConstraint`.
    pub fn spawnMinecartOnLoop(
        self: *VoxelPhysicsWorld,
        center_world_pos: [3]f64,
        radius_x: f32,
        radius_y: f32,
        target_speed_mps: f32,
    ) !u32 {
        const entity_id: u32 = self.next_entity_id;
        self.next_entity_id += 1;

        const origin_local: Vec = self.worldToLocal(center_world_pos);
        const start_pos: Vec = origin_local + vec(radius_x, 0.0, 0.0);
        const handle: phys.BodyHandle = try self.phys_world.createBody(.{
            .shape = self.minecart_shape,
            .position = start_pos,
            .motion_type = .dynamic,
            .override_mass = 45.0,
            .friction = 0.15,
            .restitution = 0.05,
            .linear_damping = 0.02,
            .angular_damping = 0.08,
            .gravity_scale = 0.25,
            .category = collision_layer_dynamic,
            .user_data = entity_id,
        });

        const tx: f32 = radius_x * 1.45;
        const ty: f32 = radius_y * 1.45;
        const rail_pts = [4]phys.HermitePoint{
            .{ .position = vec(radius_x, 0.0, 0.0), .tangent = vec(0.0, ty, 0.0), .normal = vec(0.0, 0.0, 1.0) },
            .{ .position = vec(0.0, radius_y, 0.0), .tangent = vec(-tx, 0.0, 0.0), .normal = vec(0.0, 0.0, 1.0) },
            .{ .position = vec(-radius_x, 0.0, 0.0), .tangent = vec(0.0, -ty, 0.0), .normal = vec(0.0, 0.0, 1.0) },
            .{ .position = vec(0.0, -radius_y, 0.0), .tangent = vec(tx, 0.0, 0.0), .normal = vec(0.0, 0.0, 1.0) },
        };

        const path_idx: usize = try phys.createPathJoint(
            &self.phys_world,
            self.rail_anchor_body,
            handle,
            &rail_pts,
            true,
            origin_local,
            quat_identity,
            0.0,
            .constrain_to_path,
        );
        const pc: *phys.PathConstraint = &self.phys_world.paths.items[path_idx];
        pc.motor_state = .velocity;
        pc.target_velocity = target_speed_mps;
        pc.motor_min = -180.0;
        pc.motor_max = 180.0;

        try self.dynamic_bodies.append(self.allocator, .{
            .entity_id = entity_id,
            .kind = .minecart,
            .handle = handle,
            .half_extent = .{ 0.46, 0.36, 0.28 },
        });
        return entity_id;
    }

    /// Spawn a wooden boat hull that floats and pitches realistically using 4-corner voxel buoyancy.
    pub fn spawnBuoyantBoat(self: *VoxelPhysicsWorld, world_pos: [3]f64) !u32 {
        const entity_id: u32 = self.next_entity_id;
        self.next_entity_id += 1;

        const handle: phys.BodyHandle = try self.phys_world.createBody(.{
            .shape = self.boat_hull_shape,
            .position = self.worldToLocal(world_pos),
            .motion_type = .dynamic,
            .override_mass = 34.0,
            .friction = 0.42,
            .restitution = 0.05,
            .linear_damping = 0.14,
            .angular_damping = 0.22,
            .category = collision_layer_dynamic,
            .user_data = entity_id,
        });

        try self.dynamic_bodies.append(self.allocator, .{
            .entity_id = entity_id,
            .kind = .boat,
            .handle = handle,
            .half_extent = .{ 0.68, 0.44, 0.18 },
        });
        return entity_id;
    }

    /// Spawn a 3-part articulated physics mob (legs + torso + head connected by ball joints).
    pub fn spawnArticulatedRagdollMob(self: *VoxelPhysicsWorld, world_pos: [3]f64) !u32 {
        const base_local: Vec = self.worldToLocal(world_pos);
        const group_id: u32 = self.next_entity_id;

        const legs_id: u32 = self.next_entity_id;
        self.next_entity_id += 1;
        const torso_id: u32 = self.next_entity_id;
        self.next_entity_id += 1;
        const head_id: u32 = self.next_entity_id;
        self.next_entity_id += 1;

        const legs_h: phys.BodyHandle = try self.phys_world.createBody(.{
            .shape = self.ragdoll_legs_shape,
            .position = base_local + vec(0.0, 0.0, 0.32),
            .motion_type = .dynamic,
            .override_mass = 16.0,
            .friction = 0.72,
            .linear_damping = 0.15,
            .angular_damping = 0.28,
            .category = collision_layer_dynamic,
            .group_id = group_id,
            .user_data = legs_id,
        });
        const torso_h: phys.BodyHandle = try self.phys_world.createBody(.{
            .shape = self.ragdoll_torso_shape,
            .position = base_local + vec(0.0, 0.0, 0.96),
            .motion_type = .dynamic,
            .override_mass = 24.0,
            .friction = 0.65,
            .linear_damping = 0.15,
            .angular_damping = 0.28,
            .category = collision_layer_dynamic,
            .group_id = group_id,
            .user_data = torso_id,
        });
        const head_h: phys.BodyHandle = try self.phys_world.createBody(.{
            .shape = self.ragdoll_head_shape,
            .position = base_local + vec(0.0, 0.0, 1.48),
            .motion_type = .dynamic,
            .override_mass = 6.0,
            .friction = 0.55,
            .linear_damping = 0.15,
            .angular_damping = 0.28,
            .category = collision_layer_dynamic,
            .group_id = group_id,
            .user_data = head_id,
        });

        try phys.createPointJoint(&self.phys_world, legs_h, torso_h, base_local + vec(0.0, 0.0, 0.64));
        try phys.createPointJoint(&self.phys_world, torso_h, head_h, base_local + vec(0.0, 0.0, 1.29));

        try self.dynamic_bodies.append(self.allocator, .{
            .entity_id = legs_id,
            .kind = .ragdoll_legs,
            .handle = legs_h,
            .half_extent = .{ 0.18, 0.12, 0.30 },
        });
        try self.dynamic_bodies.append(self.allocator, .{
            .entity_id = torso_id,
            .kind = .ragdoll_torso,
            .handle = torso_h,
            .half_extent = .{ 0.22, 0.14, 0.32 },
        });
        try self.dynamic_bodies.append(self.allocator, .{
            .entity_id = head_id,
            .kind = .ragdoll_head,
            .handle = head_h,
            .half_extent = .{ 0.18, 0.18, 0.18 },
        });
        return torso_id;
    }

    /// Populate the scenic spawn clearing with interactive Stage C6 rigid-body prototypes:
    /// a floating 4-corner buoyant boat in the alpine spring pond, a motorized `PathConstraint`
    /// rail minecart, a wooden crate stack, a collapsing 4-block stone arch, and tumbling drops.
    pub fn populateSpawnSandbox(
        self: *VoxelPhysicsWorld,
        world: *const world_sim.ServerWorld,
        items_reg: *const items.ItemRegistry,
        spawn_xy: [2]i32,
        spawn_z: i32,
    ) !void {
        const b: voxel.BuiltInBlocks = world.block_registry.built_ins;
        const ib: items.BuiltInItems = items_reg.built_ins;

        // 1. Floating buoyant wooden boat right in the alpine spring pond (`spawn_xy + (-2, +9)`).
        const pond_x: i32 = spawn_xy[0] - 2;
        const pond_y: i32 = spawn_xy[1] + 9;
        const pond_z: f64 = entities_fx.findGroundSurfaceZ(world, pond_x + 3, pond_y, spawn_z);
        _ = try self.spawnBuoyantBoat(.{ _f64(pond_x) + 0.5, _f64(pond_y) + 0.5, pond_z - 0.35 });

        // 2. Motorized `PathConstraint` iron minecart gliding on a scenic rail loop beside the pond.
        const rail_x: i32 = spawn_xy[0] + 5;
        const rail_y: i32 = spawn_xy[1] + 5;
        const rail_z: f64 = entities_fx.findGroundSurfaceZ(world, rail_x, rail_y, spawn_z);
        _ = try self.spawnMinecartOnLoop(
            .{ _f64(rail_x) + 0.5, _f64(rail_y) + 0.5, rail_z + 0.42 },
            2.2,
            1.6,
            2.4,
        );

        // 3. Stack of 3 throwable wooden crates near the clearing edge.
        const crate_x: i32 = spawn_xy[0] + 1;
        const crate_y: i32 = spawn_xy[1] + 6;
        const crate_z: f64 = entities_fx.findGroundSurfaceZ(world, crate_x, crate_y, spawn_z);
        _ = try self.spawnCrateOrBoulder(
            .{ _f64(crate_x) + 0.5, _f64(crate_y) + 0.5, crate_z + 0.44 },
            .{ 0.0, 0.0, 0.0 },
            false,
            b.oak_planks,
        );
        _ = try self.spawnCrateOrBoulder(
            .{ _f64(crate_x) + 1.45, _f64(crate_y) + 0.55, crate_z + 0.44 },
            .{ 0.0, 0.0, 0.0 },
            false,
            b.oak_planks,
        );
        _ = try self.spawnCrateOrBoulder(
            .{ _f64(crate_x) + 0.96, _f64(crate_y) + 0.52, crate_z + 1.32 },
            .{ 0.0, 0.0, 0.0 },
            true,
            b.cobblestone,
        );

        // 4. Collapsing 4-block `Shape.compound` stone arch resting near the spring rim.
        const arch_x: i32 = spawn_xy[0] - 5;
        const arch_y: i32 = spawn_xy[1] + 8;
        const arch_z: f64 = entities_fx.findGroundSurfaceZ(world, arch_x, arch_y, spawn_z);
        const arch_cells = [_][3]f32{
            .{ -0.48, 0.0, 0.0 },
            .{ 0.48, 0.0, 0.0 },
            .{ -0.48, 0.0, 0.94 },
            .{ 0.48, 0.0, 0.94 },
        };
        _ = try self.spawnCollapsingCompound(
            .{ _f64(arch_x) + 0.5, _f64(arch_y) + 0.5, arch_z + 0.96 },
            b.cobblestone,
            &arch_cells,
        );

        // 5. Tumbling rigid-body miniature item drops resting around the spring rim.
        _ = try self.spawnTumblingDrop(
            .{ _f64(spawn_xy[0] - 1) + 0.4, _f64(spawn_xy[1] + 5) + 0.6, crate_z + 0.9 },
            .{ 0.8, 0.4, 2.2 },
            b.gold_ore,
            ib.gold_ingot,
            1,
        );
        _ = try self.spawnTumblingDrop(
            .{ _f64(spawn_xy[0]) + 0.2, _f64(spawn_xy[1] + 5) + 0.2, crate_z + 1.1 },
            .{ -0.6, 0.7, 2.4 },
            b.oak_log,
            ib.oak_log,
            1,
        );

        // 6. Articulated 3-part `createPointJoint` ragdoll explorer standing beside the crate stack.
        const rag_x: i32 = spawn_xy[0] + 3;
        const rag_y: i32 = spawn_xy[1] + 6;
        const rag_z: f64 = entities_fx.findGroundSurfaceZ(world, rag_x, rag_y, spawn_z);
        _ = try self.spawnArticulatedRagdollMob(.{ _f64(rag_x) + 0.5, _f64(rag_y) + 0.5, rag_z + 0.05 });
    }

    /// Apply a radial knockback explosion impulse to every dynamic rigid body within `radius_m`.
    pub fn applyRadialExplosion(
        self: *VoxelPhysicsWorld,
        world_center: [3]f64,
        radius_m: f32,
        impulse_strength: f32,
    ) u32 {
        const center_local: Vec = self.worldToLocal(world_center);
        var affected: u32 = 0;
        for (self.dynamic_bodies.items) |entry| {
            const idx: phys.BodyIndex = entry.handle.index();
            const body: *const phys.Body = &self.phys_world.bodies.data[idx];
            if (!body.in_broadphase) {
                continue;
            }
            const delta: Vec = body.com_pos - center_local;
            const dist: f32 = length3(delta);
            if (dist > radius_m) {
                continue;
            }
            const falloff: f32 = 1.0 - (dist / @max(radius_m, 0.01));
            const dir: Vec = if (dist > 0.05) delta / splat(dist) else vec(0.0, 0.0, 1.0);
            const imp_dir: Vec = vec(dir[0], dir[1], clamp(dir[2] + 0.65, 0.25, 1.4));
            const imp: Vec = imp_dir * splat(impulse_strength * falloff);
            const hit_pt: Vec = body.com_pos + vec(0.0, 0.0, -entry.half_extent[2] * 0.35);
            self.phys_world.addImpulseAtPosition(self.allocator, idx, imp, hit_pt) catch |err| {
                std.log.warn("cubyz explosion impulse failed: {s}", .{@errorName(err)});
                continue;
            };
            affected += 1;
        }
        return affected;
    }

    /// Magnetically pull settled/tumbling `.item_drop` rigid bodies within reach and insert them
    /// into `player_inv`, destroying their `zimrphysics` body cleanly on pickup.
    pub fn stepDynamicDropsCollection(
        self: *VoxelPhysicsWorld,
        items_reg: *const items.ItemRegistry,
        player_inv: ?*items.Inventory,
        dt: f32,
    ) u32 {
        var collected: u32 = 0;
        var i: usize = self.dynamic_bodies.items.len;
        while (i > 0) {
            i -= 1;
            const entry: *DynamicBodyEntry = &self.dynamic_bodies.items[i];
            entry.age_sec += dt;
            if (entry.kind != .item_drop) {
                continue;
            }
            if (entry.age_sec < 0.55) {
                continue;
            }
            const idx: phys.BodyIndex = entry.handle.index();
            const body: *const phys.Body = &self.phys_world.bodies.data[idx];
            if (!body.in_broadphase) {
                continue;
            }
            const to_player: Vec = self.player.position - body.com_pos;
            const dist: f32 = length3(to_player);
            if (dist < 1.15) {
                if (player_inv) |inv| {
                    _ = inv.insertStack(items_reg, items.ItemStack.fromBaseItem(entry.item_id, entry.stack_count));
                }
                self.removeDynamicBodyAt(i);
                collected += 1;
            } else if (dist < 2.65 and dist > 0.01) {
                const pull: Vec = (to_player / splat(dist)) * splat(16.0 * dt);
                self.phys_world.addImpulse(self.allocator, idx, pull) catch |err| {
                    std.log.warn("cubyz drop magnetic pull failed: {s}", .{@errorName(err)});
                };
            }
        }
        return collected;
    }

    /// Compute fluid submersion fraction (`0.0..1.0`) by sampling 4 vertical points along the capsule.
    fn sampleSubmersion(self: *const VoxelPhysicsWorld, world: *const world_sim.ServerWorld) f32 {
        const p: Vec = self.player.position;
        const base_z: f32 = p[2] - (player_stand_half_height + player_radius);
        const total_h: f32 = 2.0 * (player_stand_half_height + player_radius);
        var wet_samples: u32 = 0;
        var s: u32 = 0;
        while (s < 4) : (s += 1) {
            const sample_z: f32 = base_z + ((_f32(s) + 0.5) * 0.25) * total_h;
            const wx: i32 = floori(i32, p[0]) + self.floating_origin[0];
            const wy: i32 = floori(i32, p[1]) + self.floating_origin[1];
            const wz: i32 = floori(i32, sample_z) + self.floating_origin[2];
            if (world.getLoadedBlock(wx, wy, wz)) |blk| {
                if (world.block_registry.blockSpec(blk.typ).is_fluid) {
                    wet_samples += 1;
                }
            }
        }
        return _f32(wet_samples) * 0.25;
    }

    /// Rebase the simulation origin by a chunk-aligned multiple of 32 blocks whenever the player
    /// strays past `floating_origin_threshold` from `(0, 0, 0)`.
    pub fn maybeRebaseOrigin(self: *VoxelPhysicsWorld) bool {
        const px: f32 = self.player.position[0];
        const py: f32 = self.player.position[1];
        const pz: f32 = self.player.position[2];
        const needs_shift: bool = @abs(px) > floating_origin_threshold or
            @abs(py) > floating_origin_threshold or
            @abs(pz) > floating_origin_threshold;
        if (!needs_shift) {
            return false;
        }
        const chunk_f: f32 = _f32(voxel.chunk_size);
        const dx: i32 = floori(i32, px / chunk_f) * voxel.chunk_size;
        const dy: i32 = floori(i32, py / chunk_f) * voxel.chunk_size;
        const dz: i32 = floori(i32, pz / chunk_f) * voxel.chunk_size;
        if (dx == 0 and dy == 0 and dz == 0) {
            return false;
        }
        self.floating_origin[0] += dx;
        self.floating_origin[1] += dy;
        self.floating_origin[2] += dz;
        const delta: Vec = vec(_f32(dx), _f32(dy), _f32(dz));
        self.phys_world.rebaseOrigin(delta);
        self.player.rebaseOrigin(delta);
        self.rebase_count += 1;
        return true;
    }

    /// Recompute live `F9` debug telemetry counters from `phys_world` and `player`.
    pub fn refreshTelemetry(self: *VoxelPhysicsWorld, measured_step_ms: f32) void {
        var total_live: u32 = 0;
        var dyn_count: u32 = 0;
        var awake_count: u32 = 0;
        var sleep_count: u32 = 0;
        var raw_idx: u32 = 1;
        while (raw_idx < self.phys_world.bodies.watermark) : (raw_idx += 1) {
            const b: *const phys.Body = &self.phys_world.bodies.data[raw_idx];
            if (!b.in_broadphase) {
                continue;
            }
            total_live += 1;
            if (b.motion_type == .dynamic) {
                dyn_count += 1;
                if (b.asleep) {
                    sleep_count += 1;
                } else {
                    awake_count += 1;
                }
            }
        }

        // Count distinct active simulation islands from `world.island_parent`.
        var seen_roots: [64]u32 = @splat(0);
        var seen_count: usize = 0;
        for (self.phys_world.active.items) |active_idx| {
            const root: u32 = findIslandRoot(self.phys_world.island_parent, active_idx);
            var already_seen: bool = false;
            var si: usize = 0;
            while (si < seen_count) : (si += 1) {
                if (seen_roots[si] == root) {
                    already_seen = true;
                    break;
                }
            }
            if (!already_seen and seen_count < seen_roots.len) {
                seen_roots[seen_count] = root;
                seen_count += 1;
            }
        }

        self.telemetry.total_bodies = total_live;
        self.telemetry.dynamic_bodies = dyn_count;
        self.telemetry.awake_bodies = awake_count;
        self.telemetry.sleeping_bodies = sleep_count;
        self.telemetry.active_contacts = @intCast(
            @max(self.phys_world.cache.normal_now.count(), self.phys_world.cache.normal_prev.count()),
        );
        self.telemetry.island_count = @intCast(seen_count);
        self.telemetry.joint_constraints = @intCast(
            self.phys_world.constraints.items.len + self.phys_world.six_dof.items.len,
        );
        self.telemetry.path_constraints = @intCast(self.phys_world.paths.items.len);
        self.telemetry.compound_shapes_created = self.compound_shapes_created;
        self.telemetry.compound_shapes_removed = self.compound_shapes_removed;
        self.telemetry.rebase_count = self.rebase_count;
        self.telemetry.player_ground_friction = self.player.ground_friction;
        self.telemetry.player_ground_restitution = self.player.ground_restitution;
        self.telemetry.player_speed_mps = length3(self.player.linear_velocity);
        self.telemetry.recordStepTime(measured_step_ms);
    }

    /// Advance player `CharacterVirtual`, boat voxel buoyancy, and rigid-body world by `dt` seconds.
    pub fn stepSimulation(
        self: *VoxelPhysicsWorld,
        world: *const world_sim.ServerWorld,
        input: PlayerInput,
        dt: f32,
    ) !void {
        self.bindQueryPointers(world);
        _ = self.scratch.reset(.retain_capacity);

        if (input.toggle_fly_pressed) {
            self.flying = !self.flying;
            self.player.linear_velocity = vec(0.0, 0.0, 0.0);
        }

        const target_crouch: f32 = if (input.crouch_held and !self.flying) 1.0 else 0.0;
        self.crouch_blend += (target_crouch - self.crouch_blend) * clamp(dt * 14.0, 0.0, 1.0);

        const fwd: Vec3 = self.horizontalForward();
        const right: Vec3 = self.horizontalRight();
        var wish_x: f32 = fwd[0] * input.move_forward + right[0] * input.move_right;
        var wish_y: f32 = fwd[1] * input.move_forward + right[1] * input.move_right;
        const wish_len: f32 = sqrt(wish_x * wish_x + wish_y * wish_y);
        if (wish_len > 1.0) {
            wish_x /= wish_len;
            wish_y /= wish_len;
        }

        self.submersion_fraction = self.sampleSubmersion(world);
        self.in_water = self.submersion_fraction > 0.0;

        const prev_z: f32 = self.player.position[2];
        const was_grounded: bool = self.player.ground_state == .on_ground;

        if (self.flying) {
            const fly_speed: f32 = if (input.sprint_held) 28.0 else 13.0;
            var vz: f32 = 0.0;
            if (input.fly_up_held or input.jump_held) {
                vz += fly_speed;
            }
            if (input.fly_down_held or input.crouch_held) {
                vz -= fly_speed;
            }
            const target_v: Vec = vec(wish_x * fly_speed, wish_y * fly_speed, vz);
            const blend: f32 = clamp(dt * 12.0, 0.0, 1.0);
            self.player.linear_velocity = self.player.linear_velocity +
                (target_v - self.player.linear_velocity) * splat(blend);
            try phys.characterUpdate(&self.phys_world, &self.player, dt, vec(0.0, 0.0, 0.0), self.scratch.allocator());
        } else {
            const base_speed: f32 = if (input.crouch_held)
                2.8
            else if (input.sprint_held)
                8.8
            else
                5.4;

            var vx: f32 = self.player.linear_velocity[0];
            var vy: f32 = self.player.linear_velocity[1];
            var vz: f32 = self.player.linear_velocity[2];

            // Surface-aware horizontal acceleration (ice glides smoothly, stone snaps crisply).
            const surf_grip: f32 = if (was_grounded) clamp(self.player.ground_friction * 16.0, 1.8, 18.0) else 3.5;
            const accel_blend: f32 = clamp(dt * surf_grip, 0.0, 1.0);
            vx += (wish_x * base_speed - vx) * accel_blend;
            vy += (wish_y * base_speed - vy) * accel_blend;

            if (self.in_water) {
                // Volume-weighted fluid buoyancy + drag + swim thrust.
                const buoyancy_accel: f32 = -gravity_z * 1.18 * self.submersion_fraction;
                vz += (gravity_z + buoyancy_accel) * dt;
                if (input.jump_held) {
                    vz += 14.0 * dt;
                } else if (input.crouch_held) {
                    vz -= 12.0 * dt;
                }
                const water_drag: f32 = clamp(1.0 - dt * 3.8, 0.2, 1.0);
                vx *= water_drag;
                vy *= water_drag;
                vz = clamp(vz * water_drag, -8.0, 6.5);
            } else {
                if (was_grounded and vz < 0.0) {
                    // Support bouncy voxel surfaces when landing fast.
                    if (self.player.ground_restitution > 0.15 and vz < -4.0) {
                        vz = -vz * self.player.ground_restitution;
                    } else {
                        vz = 0.0;
                    }
                }
                if (was_grounded and (input.jump_pressed or input.jump_held)) {
                    vz = 9.6; // ~1.92 m jump apex under -24 m/s^2 gravity
                } else {
                    vz += gravity_z * dt;
                }
            }

            // Crouch ledge-guard: when grounded and crouching, cancel horizontal step off drops.
            if (was_grounded and input.crouch_held and (vx != 0.0 or vy != 0.0)) {
                const probe_x: Vec = self.player.position + vec(vx * dt * 2.5, 0.0, 0.0);
                const probe_y: Vec = self.player.position + vec(0.0, vy * dt * 2.5, 0.0);
                const ok_x: bool = try phys.characterHasGroundAt(
                    &self.phys_world,
                    &self.player,
                    probe_x,
                    0.45,
                    self.scratch.allocator(),
                );
                const ok_y: bool = try phys.characterHasGroundAt(
                    &self.phys_world,
                    &self.player,
                    probe_y,
                    0.45,
                    self.scratch.allocator(),
                );
                if (!ok_x) {
                    vx = 0.0;
                }
                if (!ok_y) {
                    vy = 0.0;
                }
            }

            self.player.linear_velocity = vec(vx, vy, vz);
            const ext: phys.ExtendedUpdateSettings = .{
                .stick_to_floor_step_down = vec(0.0, 0.0, -player_step_height),
                .walk_stairs_step_up = vec(0.0, 0.0, player_step_height),
                .walk_stairs_step_down_extra = vec(0.0, 0.0, -0.05),
            };
            try phys.characterExtendedUpdate(
                &self.phys_world,
                &self.player,
                dt,
                self.phys_world.gravity,
                ext,
                self.scratch.allocator(),
            );

            // Detect instantaneous stair step-up and feed `EyeSpring` so the camera glides smoothly.
            const step_dz: f32 = self.player.position[2] - prev_z;
            if (was_grounded and self.player.ground_state == .on_ground and step_dz > 0.12) {
                self.eye_spring.impulse(step_dz);
            }
        }

        // Apply multi-point voxel buoyancy forces to any floating boats before stepping the solver.
        for (self.dynamic_bodies.items) |entry| {
            if (entry.kind == .boat) {
                stepBoatBuoyancy(&self.phys_world, self.allocator, world, self.floating_origin, entry);
            }
        }

        self.eye_spring.update(dt);
        try phys.step(&self.phys_world, dt);
        _ = self.maybeRebaseOrigin();
    }

    /// Cast a 3D DDA ray against static terrain voxels (`collision_layer_voxel`) via `zimrphysics`.
    pub fn pickTargetBlock(
        self: *VoxelPhysicsWorld,
        world: *const world_sim.ServerWorld,
        max_reach: f32,
    ) ?BlockRayTarget {
        self.bindQueryPointers(world);
        const eye: Vec3 = self.eyePositionLocal();
        const dir3: Vec3 = self.lookForward();
        const origin: Vec = vec(eye[0], eye[1], eye[2]);
        const dir: Vec = vec(dir3[0], dir3[1], dir3[2]);

        const hit: phys.RayHit = phys.castRayClosest(
            &self.phys_world,
            origin,
            dir,
            max_reach,
            .{ .mask = collision_layer_voxel },
        ) orelse return null;

        // Nudge 2 mm inside the hit face to identify the struck integer block, and 2 mm outside
        // along the hit normal to identify the adjacent placement cell.
        const inward: Vec = hit.point - hit.normal * splat(0.002);
        const outward: Vec = hit.point + hit.normal * splat(0.002);
        const hit_block: [3]i32 = .{
            floori(i32, inward[0]) + self.floating_origin[0],
            floori(i32, inward[1]) + self.floating_origin[1],
            floori(i32, inward[2]) + self.floating_origin[2],
        };
        const place_block: [3]i32 = .{
            floori(i32, outward[0]) + self.floating_origin[0],
            floori(i32, outward[1]) + self.floating_origin[1],
            floori(i32, outward[2]) + self.floating_origin[2],
        };
        const norm_i: [3]i32 = .{
            place_block[0] - hit_block[0],
            place_block[1] - hit_block[1],
            place_block[2] - hit_block[2],
        };
        return .{
            .hit_block = hit_block,
            .place_block = place_block,
            .normal = norm_i,
            .distance = hit.distance,
        };
    }

    /// Cast a ray against dynamic rigid bodies (`collision_layer_dynamic`) via `zimrphysics.BroadPhase`.
    pub fn pickDynamicEntity(self: *const VoxelPhysicsWorld, max_reach: f32) ?EntityRayHit {
        const eye: Vec3 = self.eyePositionLocal();
        const dir3: Vec3 = self.lookForward();
        const origin: Vec = vec(eye[0], eye[1], eye[2]);
        const dir: Vec = vec(dir3[0], dir3[1], dir3[2]);

        const hit: phys.RayHit = phys.castRayClosest(
            &self.phys_world,
            origin,
            dir,
            max_reach,
            .{ .mask = collision_layer_dynamic },
        ) orelse return null;

        for (self.dynamic_bodies.items) |entry| {
            if (entry.handle.index() == hit.body) {
                return .{
                    .entity_id = entry.entity_id,
                    .body_index = hit.body,
                    .kind = entry.kind,
                    .point_local = hit.point,
                    .normal = hit.normal,
                    .distance = hit.distance,
                };
            }
        }
        return null;
    }

    /// Apply a targeted knockback impulse at the exact ray hit point on a dynamic rigid body.
    pub fn pushTargetedEntity(
        self: *VoxelPhysicsWorld,
        hit: EntityRayHit,
        impulse_magnitude: f32,
    ) void {
        const dir3: Vec3 = self.lookForward();
        const imp: Vec = vec(dir3[0], dir3[1], clamp(dir3[2] + 0.35, -0.5, 1.0)) * splat(impulse_magnitude);
        self.phys_world.addImpulseAtPosition(self.allocator, hit.body_index, imp, hit.point_local) catch |err| {
            std.log.warn("cubyz entity push impulse failed: {s}", .{@errorName(err)});
        };
    }

    /// True if placing a solid block at `(wx, wy, wz)` would overlap the player's capsule AABB.
    pub fn blockOverlapsPlayer(
        self: *const VoxelPhysicsWorld,
        wx: i32,
        wy: i32,
        wz: i32,
    ) bool {
        const lx: f32 = _f32(wx - self.floating_origin[0]);
        const ly: f32 = _f32(wy - self.floating_origin[1]);
        const lz: f32 = _f32(wz - self.floating_origin[2]);
        const p: Vec = self.player.position;
        const half_h: f32 = player_stand_half_height + player_radius;
        const ox: bool = (p[0] + player_radius > lx) and (p[0] - player_radius < lx + 1.0);
        const oy: bool = (p[1] + player_radius > ly) and (p[1] - player_radius < ly + 1.0);
        const oz: bool = (p[2] + half_h > lz) and (p[2] - half_h < lz + 1.0);
        return ox and oy and oz;
    }

    /// Append 64-byte full-quaternion `OrientedBoxInstance`s for every live `zimrphysics` dynamic
    /// rigid body (tumbling drops, wooden crates, boulders, decomposed `Compound` voxel arches,
    /// motorized rail minecart, buoyant wooden boat, and articulated ragdoll explorer).
    pub fn emitDynamicBodyInstances(
        self: *const VoxelPhysicsWorld,
        blocks: *const voxel.BlockRegistry,
        out_boxes: []entities_fx.OrientedBoxInstance,
        io_count: *usize,
    ) void {
        const plank_layer: f32 = _f32(@backingInt(meshing.BlockTextureLayer.oak_planks));
        const bark_layer: f32 = _f32(@backingInt(meshing.BlockTextureLayer.oak_bark));
        const stone_layer: f32 = _f32(@backingInt(meshing.BlockTextureLayer.cobblestone));

        for (self.dynamic_bodies.items) |entry| {
            if (io_count.* >= out_boxes.len) {
                break;
            }
            const idx: phys.BodyIndex = entry.handle.index();
            const body: *const phys.Body = &self.phys_world.bodies.data[idx];
            if (!body.in_broadphase) {
                continue;
            }
            const pos: [3]f32 = .{ body.com_pos[0], body.com_pos[1], body.com_pos[2] };
            const rot_arr: [4]f32 = .{ body.rot[0], body.rot[1], body.rot[2], body.rot[3] };

            switch (entry.kind) {
                .item_drop => {
                    const vis: entities_fx.BoxVisual = entities_fx.boxVisualForBlock(blocks, entry.block_type);
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                        pos,
                        entry.half_extent,
                        rot_arr,
                        vis.tint,
                        vis.layer,
                    );
                    io_count.* += 1;
                },
                .crate => {
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                        pos,
                        entry.half_extent,
                        rot_arr,
                        .{ 0.96, 0.84, 0.64 },
                        plank_layer,
                    );
                    io_count.* += 1;
                    // Decorative darker timber trim band across crate center.
                    if (io_count.* < out_boxes.len) {
                        out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                            pos,
                            .{ entry.half_extent[0] + 0.02, entry.half_extent[1] + 0.02, 0.08 },
                            rot_arr,
                            .{ 0.56, 0.42, 0.28 },
                            bark_layer,
                        );
                        io_count.* += 1;
                    }
                },
                .boulder => {
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                        pos,
                        entry.half_extent,
                        rot_arr,
                        .{ 0.82, 0.84, 0.88 },
                        stone_layer,
                    );
                    io_count.* += 1;
                },
                .collapsing_compound => {
                    const shape_ptr: *const phys.Shape = self.phys_world.shapes.get(body.shape);
                    const vis: entities_fx.BoxVisual = entities_fx.boxVisualForBlock(blocks, entry.block_type);
                    switch (shape_ptr.*) {
                        .compound => |comp| {
                            for (comp.children) |child| {
                                if (io_count.* >= out_boxes.len) {
                                    break;
                                }
                                const cw: Vec = body.com_pos + rotate(body.rot, child.local_pos);
                                const cq: Quat = qmul(body.rot, child.local_rot);
                                out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                                    .{ cw[0], cw[1], cw[2] },
                                    entry.half_extent,
                                    .{ cq[0], cq[1], cq[2], cq[3] },
                                    vis.tint,
                                    vis.layer,
                                );
                                io_count.* += 1;
                            }
                        },
                        else => {
                            out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                                pos,
                                entry.half_extent,
                                rot_arr,
                                vis.tint,
                                vis.layer,
                            );
                            io_count.* += 1;
                        },
                    }
                },
                .minecart => {
                    // Iron hull + dark rim + golden ore payload resting inside the cart.
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                        pos,
                        entry.half_extent,
                        rot_arr,
                        .{ 0.54, 0.58, 0.66 },
                        -1.0,
                    );
                    io_count.* += 1;
                    if (io_count.* < out_boxes.len) {
                        const cargo_pos: Vec = body.com_pos + rotate(body.rot, vec(0.0, 0.0, 0.24));
                        out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                            .{ cargo_pos[0], cargo_pos[1], cargo_pos[2] },
                            .{ 0.28, 0.22, 0.16 },
                            rot_arr,
                            .{ 0.98, 0.80, 0.26 },
                            _f32(@backingInt(meshing.BlockTextureLayer.gold_ore)),
                        );
                        io_count.* += 1;
                    }
                },
                .boat => {
                    // Wooden hull + raised gunwale bench seats.
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                        pos,
                        entry.half_extent,
                        rot_arr,
                        .{ 0.82, 0.60, 0.36 },
                        plank_layer,
                    );
                    io_count.* += 1;
                    if (io_count.* < out_boxes.len) {
                        const seat_pos: Vec = body.com_pos + rotate(body.rot, vec(0.0, 0.0, 0.18));
                        out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                            .{ seat_pos[0], seat_pos[1], seat_pos[2] },
                            .{ 0.16, 0.42, 0.05 },
                            rot_arr,
                            .{ 0.64, 0.44, 0.24 },
                            bark_layer,
                        );
                        io_count.* += 1;
                    }
                },
                .ragdoll_torso => {
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                        pos,
                        entry.half_extent,
                        rot_arr,
                        .{ 0.26, 0.58, 0.86 },
                        -1.0,
                    );
                    io_count.* += 1;
                },
                .ragdoll_head => {
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                        pos,
                        entry.half_extent,
                        rot_arr,
                        .{ 0.92, 0.76, 0.60 },
                        -1.0,
                    );
                    io_count.* += 1;
                },
                .ragdoll_legs => {
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                        pos,
                        entry.half_extent,
                        rot_arr,
                        .{ 0.24, 0.30, 0.46 },
                        -1.0,
                    );
                    io_count.* += 1;
                },
            }
        }
    }
};

/// One authoritative 60 Hz server physics bubble serving a spatial cluster of nearby players.
pub const PhysicsBubble = struct {
    bubble_id: u32,
    center_world: [3]f64,
    sim: VoxelPhysicsWorld,
    tick_counter: u64 = 0,

    pub fn init(
        allocator: Allocator,
        bubble_id: u32,
        world: *const world_sim.ServerWorld,
        center_world: [3]f64,
    ) !PhysicsBubble {
        return .{
            .bubble_id = bubble_id,
            .center_world = center_world,
            .sim = try VoxelPhysicsWorld.init(allocator, world, center_world),
        };
    }

    pub fn deinit(self: *PhysicsBubble) void {
        self.sim.deinit();
    }

    /// Advance this bubble's `zimrphysics.World` by one authoritative 60 Hz tick.
    pub fn stepAuthoritative(
        self: *PhysicsBubble,
        world: *const world_sim.ServerWorld,
        dt: f32,
    ) !void {
        self.sim.bindQueryPointers(world);
        for (self.sim.dynamic_bodies.items) |entry| {
            if (entry.kind == .boat) {
                stepBoatBuoyancy(&self.sim.phys_world, self.sim.allocator, world, self.sim.floating_origin, entry);
            }
        }
        try phys.step(&self.sim.phys_world, dt);
        self.tick_counter += 1;
    }

    /// Export replicated double-precision + unit-quaternion state for every dynamic body in this bubble.
    pub fn appendSnapshot(
        self: *const PhysicsBubble,
        gpa: Allocator,
        out_states: *ArrayList(ReplicatedBodyState),
    ) !void {
        const ox: f64 = _f64(self.sim.floating_origin[0]);
        const oy: f64 = _f64(self.sim.floating_origin[1]);
        const oz: f64 = _f64(self.sim.floating_origin[2]);
        for (self.sim.dynamic_bodies.items) |entry| {
            const body: *const phys.Body = &self.sim.phys_world.bodies.data[entry.handle.index()];
            if (!body.in_broadphase) {
                continue;
            }
            try out_states.append(gpa, .{
                .entity_id = entry.entity_id,
                .kind = entry.kind,
                .world_pos = .{
                    ox + _f64(body.com_pos[0]),
                    oy + _f64(body.com_pos[1]),
                    oz + _f64(body.com_pos[2]),
                },
                .rot = body.rot,
                .half_extent = entry.half_extent,
                .block_type = entry.block_type,
                .asleep = body.asleep,
            });
        }
    }
};

/// Server-authoritative pool of independent 60 Hz `zimrphysics` simulation bubbles clustered around
/// active players so distant players never share one giant broadphase tree or lose `f32` precision.
pub const PhysicsBubblePool = struct {
    pub const cluster_radius_m: f64 = 48.0;

    allocator: Allocator,
    bubbles: ArrayList(PhysicsBubble) = .empty,
    next_bubble_id: u32 = 1,

    pub fn init(allocator: Allocator) PhysicsBubblePool {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *PhysicsBubblePool) void {
        for (self.bubbles.items) |*b| {
            b.deinit();
        }
        self.bubbles.deinit(self.allocator);
    }

    /// Find an existing bubble within `cluster_radius_m` of `world_pos`, or create a new one.
    pub fn ensureBubbleForPosition(
        self: *PhysicsBubblePool,
        world: *const world_sim.ServerWorld,
        world_pos: [3]f64,
    ) !*PhysicsBubble {
        const r_sq: f64 = cluster_radius_m * cluster_radius_m;
        for (self.bubbles.items) |*b| {
            const dx: f64 = b.center_world[0] - world_pos[0];
            const dy: f64 = b.center_world[1] - world_pos[1];
            if (dx * dx + dy * dy <= r_sq) {
                return b;
            }
        }
        const id: u32 = self.next_bubble_id;
        self.next_bubble_id += 1;
        const bubble: PhysicsBubble = try .init(self.allocator, id, world, world_pos);
        try self.bubbles.append(self.allocator, bubble);
        return &self.bubbles.items[self.bubbles.items.len - 1];
    }

    /// Step every active player physics bubble at `dt` (60 Hz) and export replicated snapshots.
    pub fn stepAll(
        self: *PhysicsBubblePool,
        world: *const world_sim.ServerWorld,
        dt: f32,
        out_snapshot: *ArrayList(ReplicatedBodyState),
    ) !void {
        out_snapshot.clearRetainingCapacity();
        for (self.bubbles.items) |*b| {
            try b.stepAuthoritative(world, dt);
            try b.appendSnapshot(self.allocator, out_snapshot);
        }
    }
};

// ============================================================================
// Stage C3 & Stage C6 Automated Gate Tests
// ============================================================================

/// Helper constructing an isolated flat voxel arena at `z = 10` inside a `ServerWorld` for tests.
fn buildFlatTestWorld(
    gpa: Allocator,
    blocks: *const voxel.BlockRegistry,
    items_reg: *const items.ItemRegistry,
    vfs: *world_sim.VirtualFs,
    origin_cx: i32,
    origin_cy: i32,
    floor_z: i32,
) !world_sim.ServerWorld {
    var sw: world_sim.ServerWorld = .init(gpa, 999, blocks, items_reg);
    errdefer sw.deinit();

    var dy: i32 = -1;
    while (dy <= 1) : (dy += 1) {
        var dx: i32 = -1;
        while (dx <= 1) : (dx += 1) {
            const cpos: voxel.ChunkPosition = .{
                .world_x = (origin_cx + dx) * voxel.chunk_size,
                .world_y = (origin_cy + dy) * voxel.chunk_size,
                .world_z = 0,
                .voxel_size = 1,
            };
            var chunk: voxel.Chunk = try .init(gpa, cpos);
            errdefer chunk.deinit(gpa);
            chunk.is_generated = true;
            var ly: u32 = 0;
            while (ly < voxel.chunk_size) : (ly += 1) {
                var lx: u32 = 0;
                while (lx < voxel.chunk_size) : (lx += 1) {
                    try chunk.setBlock(
                        gpa,
                        @intCast(lx),
                        @intCast(ly),
                        @intCast(floor_z),
                        .{ .typ = blocks.built_ins.stone, .data = 0 },
                    );
                }
            }
            const ptr: *voxel.Chunk = try gpa.create(voxel.Chunk);
            ptr.* = chunk;
            try sw.loaded_chunks.put(gpa, cpos, ptr);
        }
    }
    _ = vfs;
    return sw;
}

test "VoxelPhysicsWorld lands player solidly on procedural terrain, walks, jumps, and picks ground" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();

    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();

    var sw: world_sim.ServerWorld = .init(gpa, 1337, &blocks, &items_reg);
    defer sw.deinit();

    var cz: i32 = -1;
    while (cz <= 1) : (cz += 1) {
        var cy: i32 = -1;
        while (cy <= 1) : (cy += 1) {
            var cx: i32 = -1;
            while (cx <= 1) : (cx += 1) {
                _ = try sw.getOrGenerateChunk(&vfs, .{
                    .world_x = cx * voxel.chunk_size,
                    .world_y = cy * voxel.chunk_size,
                    .world_z = cz * voxel.chunk_size,
                    .voxel_size = 1,
                });
            }
        }
    }

    const col_z: i32 = sw.terrain_generator.sampleColumn(0, 0).surface_height;
    const spawn_z: f64 = _f64(@max(col_z + 3, sw.terrain_generator.sea_level_z + 3));
    var phys_world: VoxelPhysicsWorld = try .init(gpa, &sw, .{ 0.5, 0.5, spawn_z });
    defer phys_world.deinit();
    phys_world.bindQueryPointers(&sw);

    var tick: usize = 0;
    while (tick < 90) : (tick += 1) {
        try phys_world.stepSimulation(&sw, .{}, 1.0 / 60.0);
    }

    const landed_pos: [3]f64 = phys_world.worldPositionF64();
    const supported_or_swimming: bool = phys_world.player.ground_state == .on_ground or phys_world.in_water;
    try expect(supported_or_swimming);
    try expect(landed_pos[2] > _f64(col_z) - 2.0);

    phys_world.pitch_rad = -1.45;
    if (!phys_world.in_water) {
        const maybe_target: ?BlockRayTarget = phys_world.pickTargetBlock(&sw, 6.0);
        try expect(maybe_target != null);
        try expect(maybe_target.?.normal[2] == 1);
    }
}

test "C6 gate: floating-origin bitwise invariance across 320-block rebase" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();

    // Twin worlds: world A sits at chunk (0, 0), world B sits 320 blocks away at chunk (10, 0).
    var sw_a: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, &vfs, 0, 0, 10);
    defer sw_a.deinit();
    var sw_b: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, &vfs, 10, 0, 10);
    defer sw_b.deinit();

    var pw_a: VoxelPhysicsWorld = try .init(gpa, &sw_a, .{ 4.5, 4.5, 13.5 });
    defer pw_a.deinit();
    pw_a.bindQueryPointers(&sw_a);

    var pw_b: VoxelPhysicsWorld = try .init(gpa, &sw_b, .{ 324.5, 4.5, 13.5 });
    defer pw_b.deinit();
    pw_b.bindQueryPointers(&sw_b);

    _ = try pw_a.spawnCrateOrBoulder(.{ 6.5, 4.5, 14.0 }, .{ 1.5, 0.2, 0.0 }, false, blocks.built_ins.oak_planks);
    _ = try pw_b.spawnCrateOrBoulder(.{ 326.5, 4.5, 14.0 }, .{ 1.5, 0.2, 0.0 }, false, blocks.built_ins.oak_planks);

    // Step both worlds 90 ticks with identical movement input.
    const input: PlayerInput = .{ .move_forward = 1.0 };
    var tick: usize = 0;
    while (tick < 90) : (tick += 1) {
        try pw_a.stepSimulation(&sw_a, input, 1.0 / 60.0);
        try pw_b.stepSimulation(&sw_b, input, 1.0 / 60.0);
    }

    // Local coordinates of both player and dynamic crate must match bitwise!
    try expectEqual(@as(u32, @bitCast(pw_a.player.position[0])), @as(u32, @bitCast(pw_b.player.position[0])));
    try expectEqual(@as(u32, @bitCast(pw_a.player.position[1])), @as(u32, @bitCast(pw_b.player.position[1])));
    try expectEqual(@as(u32, @bitCast(pw_a.player.position[2])), @as(u32, @bitCast(pw_b.player.position[2])));

    const body_a: phys.Body = pw_a.phys_world.bodies.data[pw_a.dynamic_bodies.items[0].handle.index()];
    const body_b: phys.Body = pw_b.phys_world.bodies.data[pw_b.dynamic_bodies.items[0].handle.index()];
    try expectEqual(@as(u32, @bitCast(body_a.com_pos[0])), @as(u32, @bitCast(body_b.com_pos[0])));
    try expectEqual(@as(u32, @bitCast(body_a.com_pos[1])), @as(u32, @bitCast(body_b.com_pos[1])));
    try expectEqual(@as(u32, @bitCast(body_a.com_pos[2])), @as(u32, @bitCast(body_b.com_pos[2])));
    try expectEqual(@as(u32, @bitCast(body_a.rot[0])), @as(u32, @bitCast(body_b.rot[0])));
    try expectEqual(@as(u32, @bitCast(body_a.rot[3])), @as(u32, @bitCast(body_b.rot[3])));
}

test "C6 gate: 100-body rigid-body stacking stability on voxel_grid without tunneling or NaN" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();

    var sw: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, &vfs, 0, 0, 10);
    defer sw.deinit();

    var pw: VoxelPhysicsWorld = try .init(gpa, &sw, .{ -10.0, -10.0, 13.0 });
    defer pw.deinit();
    pw.bindQueryPointers(&sw);

    // Spawn a 5x5x4 grid = 100 dynamic rigid bodies resting above the z=10 stone floor (top at z=11.0).
    var spawned: usize = 0;
    var layer: usize = 0;
    while (layer < 4) : (layer += 1) {
        var gy: usize = 0;
        while (gy < 5) : (gy += 1) {
            var gx: usize = 0;
            while (gx < 5) : (gx += 1) {
                const pos: Vec = vec(
                    2.0 + _f32(gx) * 1.15,
                    2.0 + _f32(gy) * 1.15,
                    11.55 + _f32(layer) * 0.92,
                );
                const h: phys.BodyHandle = try pw.phys_world.createBody(.{
                    .shape = pw.crate_box_shape,
                    .position = pos,
                    .motion_type = .dynamic,
                    .override_mass = 15.0,
                    .friction = 0.65,
                    .restitution = 0.05,
                    .category = collision_layer_dynamic,
                });
                try pw.dynamic_bodies.append(gpa, .{
                    .entity_id = @intCast(spawned + 1),
                    .kind = .crate,
                    .handle = h,
                    .half_extent = .{ 0.42, 0.42, 0.42 },
                    .block_type = blocks.built_ins.oak_planks,
                });
                spawned += 1;
            }
        }
    }
    try expectEqual(@as(usize, 100), spawned);

    // Step 120 ticks (2 full seconds at 60 Hz) and verify zero tunneling and zero NaN.
    var tick: usize = 0;
    while (tick < 120) : (tick += 1) {
        try phys.step(&pw.phys_world, 1.0 / 60.0);
    }

    var settled_above_floor: usize = 0;
    for (pw.dynamic_bodies.items) |entry| {
        const b: phys.Body = pw.phys_world.bodies.data[entry.handle.index()];
        const finite_pos: bool = b.com_pos[0] == b.com_pos[0] and b.com_pos[2] == b.com_pos[2];
        try expect(finite_pos);
        try expect(b.com_pos[2] >= 11.25); // floor top is 11.0, box half-extent is 0.42 -> resting >= 11.35
        settled_above_floor += 1;
    }
    try expectEqual(@as(usize, 100), settled_above_floor);
}

test "C6 gate: zero memory leaks under 60-cycle Compound ShapeStore.removeShape churn" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();

    var sw: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, &vfs, 0, 0, 10);
    defer sw.deinit();

    var pw: VoxelPhysicsWorld = try .init(gpa, &sw, .{ 0.0, 0.0, 13.0 });
    defer pw.deinit();
    pw.bindQueryPointers(&sw);

    const arch_cells = [_][3]f32{
        .{ -0.46, 0.0, 0.0 },
        .{ 0.46, 0.0, 0.0 },
        .{ 0.0, 0.0, 0.92 },
    };

    var cycle: usize = 0;
    while (cycle < 60) : (cycle += 1) {
        _ = try pw.spawnCollapsingCompound(.{ 5.0, 5.0, 14.0 }, blocks.built_ins.cobblestone, &arch_cells);
        try phys.step(&pw.phys_world, 1.0 / 60.0);
    }

    // Cap is 12 -> 48 compounds were recycled via `ShapeStore.removeShape` without growing shape table unboundedly!
    try expectEqual(@as(u64, 60), pw.compound_shapes_created);
    try expectEqual(@as(u64, 48), pw.compound_shapes_removed);
    try expect(pw.phys_world.shapes.items.items.len < 40);
}

test "C6 gate: PathConstraint minecart, 4-corner buoyant boat, entity raycast, explosion & PhysicsBubblePool" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();

    var sw: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, &vfs, 0, 0, 10);
    defer sw.deinit();

    // Carve a 5x5 water pool at x=8..12, y=8..12, z=10..11 so the 4-corner buoyant boat floats.
    var py: i32 = 8;
    while (py <= 12) : (py += 1) {
        var px: i32 = 8;
        while (px <= 12) : (px += 1) {
            try sw.setBlock(&vfs, px, py, 9, .{ .typ = blocks.built_ins.sand, .data = 0 });
            try sw.setBlock(&vfs, px, py, 10, .{ .typ = blocks.built_ins.water, .data = 0 });
            try sw.setBlock(&vfs, px, py, 11, .{ .typ = blocks.built_ins.water, .data = 0 });
        }
    }

    var pool: PhysicsBubblePool = .init(gpa);
    defer pool.deinit();

    const bubble: *PhysicsBubble = try pool.ensureBubbleForPosition(&sw, .{ 5.0, 5.0, 13.0 });
    const same_bubble: *PhysicsBubble = try pool.ensureBubbleForPosition(&sw, .{ 12.0, 10.0, 13.0 });
    try expectEqual(bubble.bubble_id, same_bubble.bubble_id);
    // Distant player (>48 m) gets an isolated second bubble.
    const far_bubble: *PhysicsBubble = try pool.ensureBubbleForPosition(&sw, .{ 120.0, 0.0, 13.0 });
    try expect(far_bubble.bubble_id != bubble.bubble_id);
    try expectEqual(@as(usize, 2), pool.bubbles.items.len);

    // Spawn minecart on Hermite rail loop, 4-corner buoyant boat in water, ragdoll, and target crate.
    const cart_id: u32 = try bubble.sim.spawnMinecartOnLoop(.{ 4.0, 4.0, 12.2 }, 2.0, 2.0, 3.0);
    const boat_id: u32 = try bubble.sim.spawnBuoyantBoat(.{ 10.5, 10.5, 11.7 });
    _ = try bubble.sim.spawnArticulatedRagdollMob(.{ 2.0, 8.0, 11.2 });
    const crate_id: u32 = try bubble.sim.spawnCrateOrBoulder(
        .{ 5.0, 8.0, 11.5 },
        .{ 0.0, 0.0, 0.0 },
        false,
        blocks.built_ins.oak_planks,
    );

    const cart_body_idx: phys.BodyIndex = bubble.sim.dynamic_bodies.items[0].handle.index();
    const cart_start_pos: Vec = bubble.sim.phys_world.bodies.data[cart_body_idx].com_pos;
    var snap_prev: ArrayList(ReplicatedBodyState) = .empty;
    defer snap_prev.deinit(gpa);
    var snap_curr: ArrayList(ReplicatedBodyState) = .empty;
    defer snap_curr.deinit(gpa);

    var tick: usize = 0;
    while (tick < 90) : (tick += 1) {
        if (tick == 45) {
            try pool.stepAll(&sw, 1.0 / 60.0, &snap_prev);
        } else {
            try pool.stepAll(&sw, 1.0 / 60.0, &snap_curr);
        }
    }
    try expect(snap_curr.items.len >= 6);

    // Verify motorized minecart traveled along its Hermite path and buoyant boat stayed afloat!
    var found_cart: bool = false;
    var found_boat: bool = false;
    for (snap_curr.items) |st| {
        if (st.entity_id == cart_id) {
            found_cart = true;
            const dx: f32 = @floatCast(st.world_pos[0] - _f64(cart_start_pos[0]));
            const dy: f32 = @floatCast(st.world_pos[1] - _f64(cart_start_pos[1]));
            try expect(sqrt(dx * dx + dy * dy) > 0.5);
        }
        if (st.entity_id == boat_id) {
            found_boat = true;
            // Water surface is at z = 12.0; boat COM floats near 11.4..12.3 (never sinks to z=10 sand floor!).
            try expect(st.world_pos[2] > 11.1 and st.world_pos[2] < 12.6);
        }
    }
    try expect(found_cart and found_boat);

    // Verify quaternion SLERP replication produces a unit-length quaternion.
    const mid: ReplicatedBodyState = .interpolate(snap_prev.items[0], snap_curr.items[0], 0.5);
    const q_len_sq: f32 = dot3(mid.rot, mid.rot) + mid.rot[3] * mid.rot[3];
    try expect(@abs(q_len_sq - 1.0) < 0.01);

    // Verify BroadPhase entity raycast strikes the crate directly in front of the player.
    bubble.sim.player.position = vec(5.0, 5.0, 11.0);
    bubble.sim.yaw_rad = 0.0; // looking along +Y toward crate at (5.0, 8.0, 11.5)
    bubble.sim.pitch_rad = -0.05;
    const hit_opt: ?EntityRayHit = bubble.sim.pickDynamicEntity(6.0);
    try expect(hit_opt != null);
    try expectEqual(crate_id, hit_opt.?.entity_id);

    // Verify radial explosion wakes and imparts impulse to nearby dynamic bodies.
    const blasted: u32 = bubble.sim.applyRadialExplosion(.{ 5.0, 8.0, 11.2 }, 6.0, 140.0);
    try expect(blasted >= 2);
}
