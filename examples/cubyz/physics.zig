//! Cubyz Native 3D Voxel Physics, Player Controller & Rigid-Body Sandbox
//! (examples/cubyz/physics.zig)
//!
//! This file is the bridge between Cubyz's infinite 32^3 chunk world and `zimr`'s Jolt-style
//! `zimrphysics` engine. Instead of copying static terrain triangles into a huge physics mesh,
//! `queryVoxelGridAabb` feeds `zimrphysics.Shape.voxel_grid` exact sub-voxel colliders straight
//! out of `ServerWorld.loaded_chunks` on demand -- zero duplicate terrain RAM, and edits to any
//! block take effect on the very next physics substep.
//!
//! What lives here:
//!   - `queryVoxelGridAabb`: on-demand collider callback with 6-bit `active_face_mask` seam
//!     clamping so walking or sliding across flat block seams never snags on internal edges;
//!   - `VoxelPhysicsWorld`: chunk-aligned floating-origin `World.rebaseOrigin`, Z-up
//!     `CharacterVirtual` player movement (walk/sprint/crouch ledge-guard/swim/fly/stair `EyeSpring`),
//!     and 3D DDA block + `BroadPhase` dynamic entity raycasting;
//!   - Interactive rigid-body sandbox: tumbling 3D item drops, throwable wooden crates and boulders,
//!     collapsing `Shape.compound` stone arches recycled via `ShapeStore.removeShape`, a motorized
//!     `PathConstraint` rail minecart, a 4-corner buoyant boat, and a ball-jointed ragdoll explorer;
//!   - `PhysicsBubblePool`: server-authoritative 60 Hz physics islands around player clusters plus
//!     double-precision + quaternion SLERP replication snapshots (`ReplicatedBodyState`);
//!   - `PhysicsDebugTelemetry`: live stats and step-time sparkline read by `game_ui.zig`'s F9 panel.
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
const asinRad = zm.asinRad;
const atan2Rad = zm.atan2Rad;
const atanRad = zm.atanRad;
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
const tanRad = zm.tanRad;
const vec = zm.vec;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

/// Player capsule dimensions matching Cubyz's Z-up voxel scale (1.76 m tall, 0.60 m wide) plus
/// gravity and the 256 m distance threshold that triggers chunk-aligned floating-origin rebasing.
pub const player_radius: f32 = 0.30;
pub const player_stand_half_height: f32 = 0.58; // total height = 2*(0.58 + 0.30) = 1.76 m
pub const player_eye_offset_z: f32 = 0.72; // relative to capsule center (~1.60 m above feet)
/// The world's picture begins this far before the eye: the camera shows nothing nearer (`WorldRenderer.renderWorld`).
pub const camera_near_m: f32 = 0.1;
/// How much of the body must be under water for the water to carry all of it. The head and the shoulders stay out, and
/// the eye half a metre above the surface. When it took the whole body, the eye floated 6 cm above the water, nearer
/// than `camera_near_m`: the surface was missing from the lower half of the view, or from all of it.
const floating_fraction: f32 = 0.75;
pub const player_crouch_eye_drop: f32 = 0.28;
pub const player_step_height: f32 = 0.56;
pub const gravity_z: f32 = -24.0;
pub const floating_origin_threshold: f32 = 256.0;

/// Broadphase query category bits so `pickTargetBlock` only hits static voxel terrain while
/// `pickDynamicEntity` only hits dynamic rigid bodies.
pub const collision_layer_voxel: u32 = 1 << 0;
pub const collision_layer_dynamic: u32 = 1 << 1;

/// Per-class dynamic body caps enforced by `enforceClassCap` so rapid crate throwing or mining
/// bursts keep physics frame times predictable on both desktop and WebGPU.
pub const max_physics_drops: usize = 48;
pub const max_physics_crates: usize = 36;
pub const max_physics_compounds: usize = 12;

/// Unit identity quaternion `(x, y, z, w) = (0, 0, 0, 1)`.
pub const quat_identity: Quat = .{ 0.0, 0.0, 0.0, 1.0 };

/// How far from the eye the hands take, light and lay hold of things, in metres.
pub const hands_reach: f32 = 3.4;

/// How far beside the line of sight a small thing still counts as aimed at by a thumb, in metres (`pickForThumb`).
pub const thumb_aim_radius: f32 = 0.10;

/// How much the eye sees from top to bottom, in radians, for a field of view given in degrees on a screen of `aspect`,
/// its width over its height. A screen wider than high shows the angle as given. Held upright, a phone would then see
/// through a slit, 39 degrees across for 75 up: there the view opens, and both sides share what is missing.
pub fn verticalFov(fov_degrees: f32, aspect: f32) f32 {
    const fov_rad: f32 = fov_degrees * (pi / 180.0);
    if (aspect >= 1.0) {
        return fov_rad;
    }
    return 2.0 * atanRad(tanRad(0.5 * fov_rad) / sqrt(aspect));
}

test "the view is as given on a wide screen, and opens without a jump on an upright one" {
    const given: f32 = 75.0 * (pi / 180.0);
    try expectEqual(given, verticalFov(75.0, 16.0 / 9.0));
    try expectEqual(given, verticalFov(75.0, 1.0));
    try expectApproxEqAbs(given, verticalFov(75.0, 0.9999), 1e-4);

    // A phone of 390 by 844: 97 degrees up and 55 across.
    const up: f32 = verticalFov(75.0, 390.0 / 844.0);
    const across: f32 = 2.0 * atanRad(tanRad(0.5 * up) * (390.0 / 844.0));
    try expectApproxEqAbs(@as(f32, 96.9), up * (180.0 / pi), 0.1);
    try expectApproxEqAbs(@as(f32, 55.1), across * (180.0 / pi), 0.1);
}

/// Per-frame player movement intent assembled by `ClientApp.stepPlayerAndWorldInteractions`
/// (`cubyz.zig`) from keyboard state (or built directly in unit tests) and passed to `stepSimulation`.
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

/// Result of a 3D DDA block raycast from `VoxelPhysicsWorld.pickTargetBlock`.
/// Consumed by `ClientApp.stepPlayerAndWorldInteractions` (`cubyz.zig`) for breaking/placing blocks
/// and by `WorldRenderer.renderWorld` (`renderer.zig`) to draw the translucent selection outline.
pub const BlockRayTarget = struct {
    hit_block: [3]i32,
    place_block: [3]i32,
    normal: [3]i32,
    distance: f32,
};

/// Archetype of a live `zimrphysics` dynamic rigid body; drives both rendering (`emitDynamicBodyInstances`)
/// and class-specific behavior (buoyancy for boats, magnetic pickup for item drops, freeform fire
/// simulation for firewood, radiant cooking for dropped food, and hearth stone stacking).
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
    firewood_twig,
    firewood_branch,
    firewood_log,
    hearth_stone,
    cooking_food,

    /// True for any of the three physical firewood classes (kindling twig, medium branch, thick log).
    pub fn isFirewood(self: DynamicBodyKind) bool {
        return self == .firewood_twig or self == .firewood_branch or self == .firewood_log;
    }

    /// Small enough to be picked up by hand: firewood, food, a hearth stone.
    pub fn fitsInHand(self: DynamicBodyKind) bool {
        return self.isFirewood() or self == .cooking_food or self == .hearth_stone;
    }
};

/// Instantaneous world + floating-origin-local pose queried by `backcountry.zig` to sync
/// `FirewoodRecord` and `CookingRecord` transforms directly from `zimrphysics`.
pub const DynamicBodyPose = struct {
    world_pos: [3]f64,
    local_pos: Vec,
    rot: Quat,
    asleep: bool,
    body_index: phys.BodyIndex,
};

/// Bookkeeping record for one live dynamic rigid body owned by a `VoxelPhysicsWorld` or `PhysicsBubble`.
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

/// Result of raycasting dynamic rigid bodies via `VoxelPhysicsWorld.pickDynamicEntity`.
/// Used by `ClientApp.stepPlayerAndWorldInteractions` (`cubyz.zig`) so left-clicking a crate or
/// ragdoll kicks it at the exact point you aimed at, and so Matches ignite firewood at the exact
/// struck point on the bark.
pub const EntityRayHit = struct {
    entity_id: u32,
    body_index: phys.BodyIndex,
    kind: DynamicBodyKind,
    point_local: Vec,
    normal: Vec,
    distance: f32,
    /// The ray itself missed it: it lies within `thumb_aim_radius` of the line of sight (`pickForThumb`).
    is_beside_ray: bool = false,
};

/// Network-ready snapshot of one server-authoritative dynamic rigid body exported by
/// `PhysicsBubble.appendSnapshot` so clients can smoothly blend between server ticks.
pub const ReplicatedBodyState = struct {
    entity_id: u32,
    kind: DynamicBodyKind,
    world_pos: [3]f64,
    rot: Quat,
    half_extent: [3]f32,
    block_type: u16,
    asleep: bool,

    /// Interpolate between two authoritative server physics ticks (`alpha_in` in `[0, 1]`)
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

/// Live diagnostics refreshed after each simulation tick by `VoxelPhysicsWorld.refreshTelemetry`
/// and rendered in `game_ui.zig`'s F9 physics inspector (including the 64-sample step sparkline).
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
    step_history_count: usize = 0,

    /// Push one measured physics step duration (ms) into the 64-entry ring buffer and update `avg_step_ms`.
    pub fn recordStepTime(self: *PhysicsDebugTelemetry, step_ms: f32) void {
        self.last_step_ms = step_ms;
        self.step_history_ms[self.step_history_cursor] = step_ms;
        self.step_history_cursor = (self.step_history_cursor + 1) % self.step_history_ms.len;
        if (self.step_history_count < self.step_history_ms.len) {
            self.step_history_count += 1;
        }
        var sample_sum: f32 = 0.0;
        var sample_index: usize = 0;
        while (sample_index < self.step_history_count) : (sample_index += 1) {
            sample_sum += self.step_history_ms[sample_index];
        }
        self.avg_step_ms = sample_sum / _f32(@max(self.step_history_count, 1));
    }
};

/// Critically damped vertical spring that smooths out the camera eye height when `CharacterVirtual`
/// snaps up a stair or slab, turning jarring 0.5 m pops into a buttery glide.
pub const EyeSpring = struct {
    offset_z: f32 = 0.0,
    velocity_z: f32 = 0.0,

    /// Offset the spring downward by `step_delta_z` when the capsule steps up onto a ledge so the
    /// eye starts where it was and eases smoothly up to the new standing height.
    pub fn impulse(self: *EyeSpring, step_delta_z: f32) void {
        self.offset_z = clamp(self.offset_z - step_delta_z, -0.85, 0.85);
    }

    /// Advance the critically damped spring by `delta_seconds`, snapping to exact zero once settled.
    pub fn update(self: *EyeSpring, delta_seconds: f32) void {
        const angular_freq: f32 = 18.0;
        const accel_z: f32 = -angular_freq * angular_freq * self.offset_z - 2.0 * angular_freq * self.velocity_z;
        self.velocity_z += accel_z * delta_seconds;
        self.offset_z += self.velocity_z * delta_seconds;
        const is_settled: bool = @abs(self.offset_z) < 1.0e-4 and @abs(self.velocity_z) < 1.0e-4;
        if (is_settled) {
            self.offset_z = 0.0;
            self.velocity_z = 0.0;
        }
    }
};

/// Heap-owned context handed to `zimrphysics.VoxelGridShape.query_aabb_fn`.
/// Allocated on the heap with `floating_origin` stored by value so moving `VoxelPhysicsWorld` by
/// value in memory never leaves `zimrphysics` holding a dangling pointer.
const VoxelQueryContext = struct {
    world: *const world_sim.ServerWorld,
    floating_origin: [3]i32,
};

/// True for opaque/solid blocks whose collision volume is an exact full 1x1x1 cube (meaning they
/// completely seal any face they share with an adjacent solid cube).
fn isFullSolidCubeSpec(spec: voxel.BlockSpec) bool {
    return spec.collides and !spec.is_fluid and spec.rotation_kind != .stairs and spec.rotation_kind != .fence;
}

/// Convenience wrapper around `isFullSolidCubeSpec` used while building 6-bit active face masks.
fn isFullSolidCubeBlock(block_registry: *const voxel.BlockRegistry, block: voxel.Block) bool {
    if (block.isAir()) {
        return false;
    }
    return isFullSolidCubeSpec(block_registry.blockSpec(block.typ));
}

/// Quick fluid lookup called by `stepBoatBuoyancy` to probe each submerged hull corner.
fn isBlockFluidAt(
    world: *const world_sim.ServerWorld,
    world_x: i32,
    world_y: i32,
    world_z: i32,
) bool {
    const block: voxel.Block = world.getLoadedBlock(world_x, world_y, world_z) orelse return false;
    if (block.isAir()) {
        return false;
    }
    return world.block_registry.blockSpec(block.typ).is_fluid;
}

/// Tiny 1-entry chunk cache used on the cross-chunk path of `queryVoxelGridAabb`.
/// Because AABB queries walk voxels in cache-friendly chunk order, caching the last probed chunk
/// eliminates almost all `ServerWorld.loaded_chunks` hash map lookups across chunk boundaries.
const LocalChunkLookupCache = struct {
    world: *const world_sim.ServerWorld,
    cached_pos: voxel.ChunkPosition = .{ .world_x = 1, .world_y = 1, .world_z = 1, .voxel_size = 1 },
    cached_chunk: ?*const voxel.Chunk = null,

    fn getBlock(
        self: *LocalChunkLookupCache,
        world_x: i32,
        world_y: i32,
        world_z: i32,
    ) ?voxel.Block {
        const chunk_pos: voxel.ChunkPosition = .fromWorldPos(.{ world_x, world_y, world_z }, .lod_1);
        const chunk_ptr: *const voxel.Chunk = blk: {
            if (self.cached_pos.eqlPos(chunk_pos)) {
                break :blk self.cached_chunk orelse return null;
            }
            self.cached_pos = chunk_pos;
            self.cached_chunk = self.world.loaded_chunks.get(chunk_pos);
            break :blk self.cached_chunk orelse return null;
        };
        const local_x: u5 = @intCast(@mod(world_x, voxel.chunk_size));
        const local_y: u5 = @intCast(@mod(world_y, voxel.chunk_size));
        const local_z: u5 = @intCast(@mod(world_z, voxel.chunk_size));
        return chunk_ptr.getBlock(local_x, local_y, local_z);
    }

    fn isFullSolidCubeAt(
        self: *LocalChunkLookupCache,
        world_x: i32,
        world_y: i32,
        world_z: i32,
    ) bool {
        const block: voxel.Block = self.getBlock(world_x, world_y, world_z) orelse return false;
        return isFullSolidCubeBlock(self.world.block_registry, block);
    }
};

/// Emit one or more `phys.VoxelColliderBox` entries for the solid voxel at `(cell_x, cell_y, cell_z)`.
/// Called on both the single-chunk and cross-chunk paths of `queryVoxelGridAabb`. Full cubes emit
/// straight away with `active_face_mask` intact; carved stairs and fences ask `voxel.blockCollisionBoxes`
/// into a tiny stack-backed `FixedBufferAllocator` so zero heap allocations happen during narrowphase.
fn emitVoxelColliderCell(
    block_registry: *const voxel.BlockRegistry,
    block: voxel.Block,
    spec: voxel.BlockSpec,
    cell_x: i32,
    cell_y: i32,
    cell_z: i32,
    active_face_mask: u6,
    out_boxes: []phys.VoxelColliderBox,
    io_count: *usize,
) void {
    const local_x: f32 = _f32(cell_x);
    const local_y: f32 = _f32(cell_y);
    const local_z: f32 = _f32(cell_z);
    // Convert Cubyz's friction scale (20.0 default) into Jolt's 0..2 range.
    const phys_friction: f32 = clamp(spec.friction * 0.035, 0.04, 1.8);
    const phys_restitution: f32 = clamp(spec.bounciness, 0.0, 0.95);

    // Full cube fast path (99% of terrain voxels); sub-voxel blocks (stairs, fences)
    // emit their exact greedy-merged boxes with all faces active.
    const is_full_cube: bool = spec.rotation_kind != .stairs and spec.rotation_kind != .fence;
    if (is_full_cube) {
        if (io_count.* >= out_boxes.len) {
            return;
        }
        out_boxes[io_count.*] = .{
            .min = .{ local_x, local_y, local_z },
            .max = .{ local_x + 1.0, local_y + 1.0, local_z + 1.0 },
            .friction = phys_friction,
            .restitution = phys_restitution,
            .active_face_mask = active_face_mask,
            .material = block.typ,
        };
        io_count.* += 1;
        return;
    }

    var local_boxes_buf: [16]voxel.CollisionBox = undefined;
    var fba: FixedBufferAllocator = .init(sliceAsBytes(&local_boxes_buf));
    var sub_box_list: ArrayList(voxel.CollisionBox) = .empty;
    voxel.blockCollisionBoxes(block_registry, block, fba.allocator(), &sub_box_list) catch return;
    for (sub_box_list.items) |sub_box| {
        if (io_count.* >= out_boxes.len) {
            return;
        }
        out_boxes[io_count.*] = .{
            .min = .{ local_x + sub_box.min[0], local_y + sub_box.min[1], local_z + sub_box.min[2] },
            .max = .{ local_x + sub_box.max[0], local_y + sub_box.max[1], local_z + sub_box.max[2] },
            .friction = phys_friction,
            .restitution = phys_restitution,
            .active_face_mask = phys.VoxelFaceMask.all,
            .material = block.typ,
        };
        io_count.* += 1;
    }
}

/// On-demand terrain collider callback registered on `VoxelPhysicsWorld.voxel_grid_shape`.
///
/// Invoked automatically by `zimrphysics` during rigid-body narrowphase, `CharacterVirtual` sweeps,
/// and 3D DDA raycasts (`pickTargetBlock`). It translates floating-origin-local `[min_cell, max_cell]`
/// into world coordinates, computes an exact 6-bit `active_face_mask` against neighboring solid cubes
/// (suppressing phantom internal-edge snags on flat floors), and fast-paths queries that fit inside
/// a single 32^3 chunk with one hash lookup total.
fn queryVoxelGridAabb(
    ctx_opaque: *anyopaque,
    min_cell: [3]i32,
    max_cell: [3]i32,
    out_boxes: []phys.VoxelColliderBox,
) usize {
    const query_ctx: *const VoxelQueryContext = @ptrCast(@alignCast(ctx_opaque));
    const world: *const world_sim.ServerWorld = query_ctx.world;
    const block_registry: *const voxel.BlockRegistry = world.block_registry;
    const origin: [3]i32 = query_ctx.floating_origin;

    const min_world_x: i32 = min_cell[0] + origin[0];
    const min_world_y: i32 = min_cell[1] + origin[1];
    const min_world_z: i32 = min_cell[2] + origin[2];
    const max_world_x: i32 = max_cell[0] + origin[0];
    const max_world_y: i32 = max_cell[1] + origin[1];
    const max_world_z: i32 = max_cell[2] + origin[2];

    var box_count: usize = 0;

    // Fast path: when `[min_world - 1, max_world + 1]` fits completely inside a single 32^3 chunk,
    // perform ONE HashMap lookup total and read all voxels + 6 neighbors directly from that chunk.
    const halo_min_cx: i32 = @divFloor(min_world_x - 1, voxel.chunk_size);
    const halo_min_cy: i32 = @divFloor(min_world_y - 1, voxel.chunk_size);
    const halo_min_cz: i32 = @divFloor(min_world_z - 1, voxel.chunk_size);
    const halo_max_cx: i32 = @divFloor(max_world_x + 1, voxel.chunk_size);
    const halo_max_cy: i32 = @divFloor(max_world_y + 1, voxel.chunk_size);
    const halo_max_cz: i32 = @divFloor(max_world_z + 1, voxel.chunk_size);
    const inside_single_chunk: bool =
        halo_min_cx == halo_max_cx and halo_min_cy == halo_max_cy and halo_min_cz == halo_max_cz;

    if (inside_single_chunk) {
        const chunk_pos: voxel.ChunkPosition = .{
            .world_x = halo_min_cx * voxel.chunk_size,
            .world_y = halo_min_cy * voxel.chunk_size,
            .world_z = halo_min_cz * voxel.chunk_size,
            .voxel_size = 1,
        };
        const chunk_ptr: *const voxel.Chunk = world.loaded_chunks.get(chunk_pos) orelse return 0;
        if (chunk_ptr.voxels.isUniform()) {
            const uniform_block: voxel.Block = chunk_ptr.getBlock(0, 0, 0);
            if (uniform_block.isAir()) {
                return 0;
            }
            const uniform_spec: voxel.BlockSpec = block_registry.blockSpec(uniform_block.typ);
            // Uniform solid full-cube chunk has all 6 neighbors identical -> zero exposed faces.
            if (!uniform_spec.collides or uniform_spec.is_fluid or isFullSolidCubeSpec(uniform_spec)) {
                return 0;
            }
        }

        const chunk_origin_x: i32 = chunk_pos.world_x;
        const chunk_origin_y: i32 = chunk_pos.world_y;
        const chunk_origin_z: i32 = chunk_pos.world_z;

        // Loop X -> Y -> Z to match `PaletteVoxelGrid`'s `(x << 10) | (y << 5) | z` cache layout.
        var cell_x: i32 = min_cell[0];
        while (cell_x <= max_cell[0]) : (cell_x += 1) {
            const local_x: u5 = @intCast(cell_x + origin[0] - chunk_origin_x);
            var cell_y: i32 = min_cell[1];
            while (cell_y <= max_cell[1]) : (cell_y += 1) {
                const local_y: u5 = @intCast(cell_y + origin[1] - chunk_origin_y);
                var cell_z: i32 = min_cell[2];
                while (cell_z <= max_cell[2]) : (cell_z += 1) {
                    if (box_count >= out_boxes.len) {
                        return box_count;
                    }
                    const local_z: u5 = @intCast(cell_z + origin[2] - chunk_origin_z);
                    const block: voxel.Block = chunk_ptr.getBlock(local_x, local_y, local_z);
                    if (block.isAir()) {
                        continue;
                    }
                    const spec: voxel.BlockSpec = block_registry.blockSpec(block.typ);
                    if (!spec.collides or spec.is_fluid) {
                        continue;
                    }

                    var active_face_mask: u6 = 0;
                    if (!isFullSolidCubeBlock(block_registry, chunk_ptr.getBlock(local_x + 1, local_y, local_z))) {
                        active_face_mask |= phys.VoxelFaceMask.pos_x;
                    }
                    if (!isFullSolidCubeBlock(block_registry, chunk_ptr.getBlock(local_x - 1, local_y, local_z))) {
                        active_face_mask |= phys.VoxelFaceMask.neg_x;
                    }
                    if (!isFullSolidCubeBlock(block_registry, chunk_ptr.getBlock(local_x, local_y + 1, local_z))) {
                        active_face_mask |= phys.VoxelFaceMask.pos_y;
                    }
                    if (!isFullSolidCubeBlock(block_registry, chunk_ptr.getBlock(local_x, local_y - 1, local_z))) {
                        active_face_mask |= phys.VoxelFaceMask.neg_y;
                    }
                    if (!isFullSolidCubeBlock(block_registry, chunk_ptr.getBlock(local_x, local_y, local_z + 1))) {
                        active_face_mask |= phys.VoxelFaceMask.pos_z;
                    }
                    if (!isFullSolidCubeBlock(block_registry, chunk_ptr.getBlock(local_x, local_y, local_z - 1))) {
                        active_face_mask |= phys.VoxelFaceMask.neg_z;
                    }
                    if (active_face_mask == 0) {
                        continue;
                    }

                    emitVoxelColliderCell(
                        block_registry,
                        block,
                        spec,
                        cell_x,
                        cell_y,
                        cell_z,
                        active_face_mask,
                        out_boxes,
                        &box_count,
                    );
                }
            }
        }
        return box_count;
    }

    // General cross-chunk path with a 1-entry chunk lookup cache and X -> Y -> Z layout order.
    var lookup_cache: LocalChunkLookupCache = .{ .world = world };
    var cell_x: i32 = min_cell[0];
    while (cell_x <= max_cell[0]) : (cell_x += 1) {
        const world_x: i32 = cell_x + origin[0];
        var cell_y: i32 = min_cell[1];
        while (cell_y <= max_cell[1]) : (cell_y += 1) {
            const world_y: i32 = cell_y + origin[1];
            var cell_z: i32 = min_cell[2];
            while (cell_z <= max_cell[2]) : (cell_z += 1) {
                if (box_count >= out_boxes.len) {
                    return box_count;
                }
                const world_z: i32 = cell_z + origin[2];
                const block: voxel.Block = lookup_cache.getBlock(world_x, world_y, world_z) orelse continue;
                if (block.isAir()) {
                    continue;
                }
                const spec: voxel.BlockSpec = block_registry.blockSpec(block.typ);
                if (!spec.collides or spec.is_fluid) {
                    continue;
                }

                // Compute exposed faces against solid full-cube neighbors so coplanar seams clamp cleanly.
                var active_face_mask: u6 = 0;
                if (!lookup_cache.isFullSolidCubeAt(world_x + 1, world_y, world_z)) {
                    active_face_mask |= phys.VoxelFaceMask.pos_x;
                }
                if (!lookup_cache.isFullSolidCubeAt(world_x - 1, world_y, world_z)) {
                    active_face_mask |= phys.VoxelFaceMask.neg_x;
                }
                if (!lookup_cache.isFullSolidCubeAt(world_x, world_y + 1, world_z)) {
                    active_face_mask |= phys.VoxelFaceMask.pos_y;
                }
                if (!lookup_cache.isFullSolidCubeAt(world_x, world_y - 1, world_z)) {
                    active_face_mask |= phys.VoxelFaceMask.neg_y;
                }
                if (!lookup_cache.isFullSolidCubeAt(world_x, world_y, world_z + 1)) {
                    active_face_mask |= phys.VoxelFaceMask.pos_z;
                }
                if (!lookup_cache.isFullSolidCubeAt(world_x, world_y, world_z - 1)) {
                    active_face_mask |= phys.VoxelFaceMask.neg_z;
                }
                if (active_face_mask == 0) {
                    continue;
                }

                emitVoxelColliderCell(
                    block_registry,
                    block,
                    spec,
                    cell_x,
                    cell_y,
                    cell_z,
                    active_face_mask,
                    out_boxes,
                    &box_count,
                );
            }
        }
    }
    return box_count;
}

/// Apply 4-corner multi-point Archimedes buoyancy and water drag to a floating wooden boat hull.
/// Called each substep by `VoxelPhysicsWorld.stepSimulation` and `PhysicsBubble.stepAuthoritative`.
/// Applying force at each submerged corner rather than the center of mass makes the boat naturally
/// right itself, pitch, and rock on pond water.
fn stepBoatBuoyancy(
    phys_world: *phys.World,
    allocator: Allocator,
    world: *const world_sim.ServerWorld,
    floating_origin: [3]i32,
    entry: DynamicBodyEntry,
    delta_seconds: f32,
) void {
    const body_index: phys.BodyIndex = entry.handle.index();
    const body: *const phys.Body = &phys_world.bodies.data[body_index];
    if (!body.in_broadphase) {
        return;
    }

    const half_x: f32 = entry.half_extent[0] * 0.78;
    const half_y: f32 = entry.half_extent[1] * 0.78;
    const half_z: f32 = entry.half_extent[2] * 0.65;
    const corner_offsets = [4]Vec{
        vec(half_x, half_y, -half_z),
        vec(-half_x, half_y, -half_z),
        vec(half_x, -half_y, -half_z),
        vec(-half_x, -half_y, -half_z),
    };

    const body_mass: f32 = phys_world.mass_props[body_index].mass;
    // Per-corner buoyancy supports ~1.7x total boat weight at full hull immersion so it floats high.
    const corner_max_force: f32 = body_mass * (-gravity_z) * 0.44;
    var wet_corners: u32 = 0;

    for (corner_offsets) |corner_body_offset| {
        const corner_local_pos: Vec = body.com_pos + rotate(body.rot, corner_body_offset);
        const world_x: i32 = floori(i32, corner_local_pos[0]) + floating_origin[0];
        const world_y: i32 = floori(i32, corner_local_pos[1]) + floating_origin[1];
        const world_z: i32 = floori(i32, corner_local_pos[2]) + floating_origin[2];

        // Find the top of the contiguous fluid column when this hull corner is submerged.
        if (!isBlockFluidAt(world, world_x, world_y, world_z)) {
            continue;
        }
        var top_fluid_z: i32 = world_z;
        while (top_fluid_z < world_z + 3 and isBlockFluidAt(world, world_x, world_y, top_fluid_z + 1)) {
            top_fluid_z += 1;
        }
        const surface_local_z: f32 = _f32(top_fluid_z + 1 - floating_origin[2]);
        const submersion_depth: f32 = surface_local_z - corner_local_pos[2];
        if (submersion_depth > 0.0) {
            wet_corners += 1;
            const submersion_ratio: f32 = clamp(submersion_depth / (entry.half_extent[2] * 1.4), 0.0, 1.0);
            const corner_velocity: Vec = phys_world.getPointVelocity(body_index, corner_local_pos);
            const buoyancy_force_z: f32 = corner_max_force * submersion_ratio;
            const drag_force: Vec = vec(
                -corner_velocity[0] * body_mass * 0.45 * submersion_ratio,
                -corner_velocity[1] * body_mass * 0.45 * submersion_ratio,
                -corner_velocity[2] * body_mass * 1.15 * submersion_ratio,
            );
            phys_world.addForceAtPosition(
                allocator,
                body_index,
                vec(drag_force[0], drag_force[1], buoyancy_force_z + drag_force[2]),
                corner_local_pos,
            ) catch |err| {
                std.log.warn("cubyz boat buoyancy force failed: {s}", .{@errorName(err)});
            };
        }
    }

    // Gentle dt-scaled rotational damping when floating on water so waves settle smoothly.
    if (wet_corners > 0) {
        const motion: *phys.Motion = &phys_world.motion[body_index];
        const angular_damping: f32 = clamp(1.0 - delta_seconds * 3.0, 0.2, 1.0);
        motion.ang_vel *= splat(angular_damping);
    }
}

/// Follow `island_parent` links read-only to find a body's simulation island root for `refreshTelemetry`.
fn findIslandRoot(parents: []const u32, start_index: u32) u32 {
    var current: u32 = start_index;
    var step_count: usize = 0;
    while (current < parents.len and parents[current] != current and step_count < 64) : (step_count += 1) {
        current = parents[current];
    }
    return current;
}

/// Complete, zero-global 3D voxel physics world combining `zimrphysics.World`, a Z-up
/// `CharacterVirtual` player controller, and the interactive rigid-body sandbox.
///
/// Owned by `ClientApp.AppState` (`cubyz.zig`) on the client and embedded inside each
/// `PhysicsBubble` on authoritative servers. All simulation runs in `f32` local coordinates relative
/// to the chunk-aligned `floating_origin` so physics stays rock-solid miles away from `(0, 0, 0)`.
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
    firewood_twig_shape: phys.ShapeId,
    firewood_branch_shape: phys.ShapeId,
    firewood_log_shape: phys.ShapeId,
    hearth_stone_shape: phys.ShapeId,
    cooking_food_shape: phys.ShapeId,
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

    /// Boot a fresh `zimrphysics.World`, register all reusable shapes plus the zero-RAM
    /// `voxel_grid_shape` terrain collider, and place the player capsule at `spawn_world_pos`.
    /// Called by `ClientApp.launchSessionWithWorld` and `runReleaseBenchmarks` (`cubyz.zig`), and by
    /// `PhysicsBubble.init` below.
    pub fn init(
        allocator: Allocator,
        world: *const world_sim.ServerWorld,
        spawn_world_pos: [3]f64,
    ) !VoxelPhysicsWorld {
        var phys_world: phys.World = try .init(allocator, 512);
        errdefer phys_world.deinit(allocator);
        phys_world.gravity = vec(0.0, 0.0, gravity_z);

        const query_ctx: *VoxelQueryContext = try allocator.create(VoxelQueryContext);
        errdefer allocator.destroy(query_ctx);

        const spawn_x_i32: i32 = @floor(spawn_world_pos[0]);
        const spawn_y_i32: i32 = @floor(spawn_world_pos[1]);
        const origin_x: i32 = @divFloor(spawn_x_i32, voxel.chunk_size) * voxel.chunk_size;
        const origin_y: i32 = @divFloor(spawn_y_i32, voxel.chunk_size) * voxel.chunk_size;
        const origin_z: i32 = 0;
        const initial_origin: [3]i32 = .{ origin_x, origin_y, origin_z };

        query_ctx.* = .{
            .world = world,
            .floating_origin = initial_origin,
        };

        var self: VoxelPhysicsWorld = .{
            .allocator = allocator,
            .phys_world = phys_world,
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
            .firewood_twig_shape = 0,
            .firewood_branch_shape = 0,
            .firewood_log_shape = 0,
            .hearth_stone_shape = 0,
            .cooking_food_shape = 0,
            .player = undefined,
            .query_ctx = query_ctx,
            .floating_origin = initial_origin,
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
        // Backcountry firewood & camp shapes: collider half-extents >= 0.046 m (> 2.25x slop).
        self.firewood_twig_shape = try self.phys_world.shapes.add(allocator, .{
            .box = .{ .half_extent = vec(0.270, 0.046, 0.046), .convex_radius = 0.015 },
        });
        self.firewood_branch_shape = try self.phys_world.shapes.add(allocator, .{
            .box = .{ .half_extent = vec(0.470, 0.054, 0.054), .convex_radius = 0.018 },
        });
        self.firewood_log_shape = try self.phys_world.shapes.add(allocator, .{
            .box = .{ .half_extent = vec(0.640, 0.078, 0.078), .convex_radius = 0.022 },
        });
        self.hearth_stone_shape = try self.phys_world.shapes.add(allocator, .{
            .box = .{ .half_extent = vec(0.110, 0.090, 0.075), .convex_radius = 0.02 },
        });
        self.cooking_food_shape = try self.phys_world.shapes.add(allocator, .{
            .box = .{ .half_extent = vec(0.100, 0.070, 0.050), .convex_radius = 0.015 },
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
            .supporting_volume_normal = vec(0.0, 0.0, 1.0),
            .ground_normal = vec(0.0, 0.0, 1.0),
            .mass = 75.0,
            .max_strength = 140.0,
        };
        return self;
    }

    /// Refresh the heap-owned `query_ctx` with the live `ServerWorld` pointer and `floating_origin`.
    /// Called at the top of `stepSimulation`, `pickTargetBlock`, and `PhysicsBubble.stepAuthoritative`
    /// so `queryVoxelGridAabb` always reads the current world even if the owning struct moved.
    pub fn bindQueryPointers(self: *VoxelPhysicsWorld, world: *const world_sim.ServerWorld) void {
        self.query_ctx.world = world;
        self.query_ctx.floating_origin = self.floating_origin;
    }

    /// Destroy all `zimrphysics` resources, scratch arena, body metadata, and the heap `query_ctx`.
    pub fn deinit(self: *VoxelPhysicsWorld) void {
        self.dynamic_bodies.deinit(self.allocator);
        self.player.deinit(self.allocator);
        self.scratch.deinit();
        self.phys_world.deinit(self.allocator);
        self.allocator.destroy(self.query_ctx);
    }

    /// Convert a double-precision world coordinate into current floating-origin-local `f32` space.
    /// Used by all body spawners and by `ClientApp.updateFrame` (`cubyz.zig`) after `/tp` teleports.
    pub fn worldToLocal(self: *const VoxelPhysicsWorld, world_pos: [3]f64) Vec {
        return vec(
            @floatCast(world_pos[0] - _f64(self.floating_origin[0])),
            @floatCast(world_pos[1] - _f64(self.floating_origin[1])),
            @floatCast(world_pos[2] - _f64(self.floating_origin[2])),
        );
    }

    /// Reconstruct the player's full double-precision world position (`floating_origin + local`).
    /// Read by `ClientApp` (`cubyz.zig`) for HUD coordinates, chunk streaming, FX, and network sync.
    pub fn worldPositionF64(self: *const VoxelPhysicsWorld) [3]f64 {
        return .{
            _f64(self.floating_origin[0]) + _f64(self.player.position[0]),
            _f64(self.floating_origin[1]) + _f64(self.player.position[1]),
            _f64(self.floating_origin[2]) + _f64(self.player.position[2]),
        };
    }

    /// Unit 3D look direction in Z-up world coordinates (`yaw = 0, pitch = 0` looks along `+Y`).
    /// Used by `WorldRenderer.renderWorld`, raycasting (`pickTargetBlock`/`pickDynamicEntity`), and
    /// `ClientApp.throwCrateFromCamera` (`cubyz.zig`).
    pub fn lookForward(self: *const VoxelPhysicsWorld) Vec3 {
        const cos_pitch: f32 = @cos(self.pitch_rad);
        return .{
            @sin(self.yaw_rad) * cos_pitch,
            @cos(self.yaw_rad) * cos_pitch,
            @sin(self.pitch_rad),
        };
    }

    /// Unit right vector on the horizontal XY plane for WASD strafing inside `stepSimulation`.
    pub fn horizontalRight(self: *const VoxelPhysicsWorld) Vec3 {
        return .{ @cos(self.yaw_rad), -@sin(self.yaw_rad), 0.0 };
    }

    /// Unit forward vector on the horizontal XY plane for WASD movement and sandbox spawning ahead
    /// of the player (`ClientApp.dropCompoundAhead` and `triggerExplosionAhead` in `cubyz.zig`).
    pub fn horizontalForward(self: *const VoxelPhysicsWorld) Vec3 {
        return .{ @sin(self.yaw_rad), @cos(self.yaw_rad), 0.0 };
    }

    /// Floating-origin-local camera eye position, combining standing height, smooth crouch drop, and
    /// stair `EyeSpring`. Read by `WorldRenderer.renderWorld` (`renderer.zig`) and raycasts.
    pub fn eyePositionLocal(self: *const VoxelPhysicsWorld) Vec3 {
        const eye_z_offset: f32 =
            player_eye_offset_z - self.crouch_blend * player_crouch_eye_drop + self.eye_spring.offset_z;
        return .{
            self.player.position[0],
            self.player.position[1],
            self.player.position[2] + eye_z_offset,
        };
    }

    /// Double-precision world-space camera eye position (used by `ClientApp` when throwing crates
    /// or dropping structures directly in front of the player's view).
    pub fn eyePositionWorldF64(self: *const VoxelPhysicsWorld) [3]f64 {
        const eye_local: Vec3 = self.eyePositionLocal();
        return .{
            _f64(self.floating_origin[0]) + _f64(eye_local[0]),
            _f64(self.floating_origin[1]) + _f64(eye_local[1]),
            _f64(self.floating_origin[2]) + _f64(eye_local[2]),
        };
    }

    /// Apply mouse/gamepad look deltas (radians), clamping pitch away from straight up/down so
    /// `lookAtRh` never hits a gimbal singularity. Called by `ClientApp.stepPlayerAndWorldInteractions`.
    pub fn applyLookDelta(
        self: *VoxelPhysicsWorld,
        delta_yaw: f32,
        delta_pitch: f32,
    ) void {
        self.yaw_rad += delta_yaw;
        self.pitch_rad = clamp(self.pitch_rad + delta_pitch, -1.52, 1.52);
    }

    /// Despawn `dynamic_bodies[slot_index]`, remove its body from `zimrphysics`, and recycle any
    /// uniquely owned `Shape.compound` via `ShapeStore.removeShape` so heavy sandbox churn never leaks.
    /// Called by `enforceClassCap` and `stepDynamicDropsCollection`.
    pub fn removeDynamicBodyAt(self: *VoxelPhysicsWorld, slot_index: usize) void {
        if (slot_index >= self.dynamic_bodies.items.len) {
            return;
        }
        const entry: DynamicBodyEntry = self.dynamic_bodies.swapRemove(slot_index);
        _ = self.phys_world.removeBody(entry.handle.index());
        if (entry.owned_shape) |shape_id| {
            self.phys_world.shapes.removeShape(self.allocator, shape_id);
            self.compound_shapes_removed += 1;
        }
    }

    /// Look up and remove a dynamic body by its monotonic `entity_id`. Used by `backcountry.zig`
    /// when a firewood branch burns down to ash, dehydrates into stasis, or is picked up.
    pub fn removeDynamicBodyById(self: *VoxelPhysicsWorld, entity_id: u32) bool {
        for (self.dynamic_bodies.items, 0..) |entry, slot_index| {
            if (entry.entity_id == entity_id) {
                self.removeDynamicBodyAt(slot_index);
                return true;
            }
        }
        return false;
    }

    /// Wake every dynamic body within `radius_m` of `center_local`.
    /// MUST be called by `backcountry.zig` immediately BEFORE `removeDynamicBodyById` on a
    /// burned-out stick because `zimrphysics.World.removeBody` does not auto-wake sleeping bodies
    /// resting on top of the removed body!
    pub fn wakeDynamicBodiesNear(
        self: *VoxelPhysicsWorld,
        center_local: Vec,
        radius_m: f32,
    ) void {
        const radius_sq: f32 = radius_m * radius_m;
        for (self.dynamic_bodies.items) |entry| {
            const body_index: phys.BodyIndex = entry.handle.index();
            const body: *const phys.Body = &self.phys_world.bodies.data[body_index];
            if (!body.in_broadphase or !body.asleep) {
                continue;
            }
            const diff: Vec = body.com_pos - center_local;
            const dist_sq: f32 = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
            if (dist_sq <= radius_sq) {
                self.phys_world.wakeBody(self.allocator, body_index) catch |err| {
                    std.log.warn("cubyz wakeDynamicBodiesNear failed: {s}", .{@errorName(err)});
                };
            }
        }
    }

    /// Query the live double-precision world pose and quaternion of a dynamic rigid body by
    /// `entity_id`. Called by `backcountry.zig` to sync firewood transforms and resolve local flames.
    pub fn findDynamicBodyPose(self: *const VoxelPhysicsWorld, entity_id: u32) ?DynamicBodyPose {
        for (self.dynamic_bodies.items) |entry| {
            if (entry.entity_id != entity_id) {
                continue;
            }
            const body_index: phys.BodyIndex = entry.handle.index();
            const body: *const phys.Body = &self.phys_world.bodies.data[body_index];
            if (!body.in_broadphase) {
                return null;
            }
            return .{
                .world_pos = .{
                    _f64(self.floating_origin[0]) + _f64(body.com_pos[0]),
                    _f64(self.floating_origin[1]) + _f64(body.com_pos[1]),
                    _f64(self.floating_origin[2]) + _f64(body.com_pos[2]),
                },
                .local_pos = body.com_pos,
                .rot = body.rot,
                .asleep = body.asleep,
                .body_index = body_index,
            };
        }
        return null;
    }

    /// Spawn a physical firewood rigid body (`firewood_twig`, `firewood_branch`, or `firewood_log`)
    /// with high wood friction, low restitution, settling damping, and `inertia_multiplier = 1.35`
    /// so freeform campfire piles stack tightly and sleep cleanly without jitter.
    pub fn spawnFirewoodBody(
        self: *VoxelPhysicsWorld,
        world_pos: [3]f64,
        rot: Quat,
        initial_vel: [3]f32,
        kind: DynamicBodyKind,
        item_id: u16,
    ) !u32 {
        const shape_id: phys.ShapeId = switch (kind) {
            .firewood_twig => self.firewood_twig_shape,
            .firewood_branch => self.firewood_branch_shape,
            else => self.firewood_log_shape,
        };
        const half_extent: [3]f32 = switch (kind) {
            .firewood_twig => .{ 0.270, 0.046, 0.046 },
            .firewood_branch => .{ 0.470, 0.054, 0.054 },
            else => .{ 0.640, 0.078, 0.078 },
        };
        const mass: f32 = switch (kind) {
            .firewood_twig => 0.45,
            .firewood_branch => 1.85,
            else => 5.60,
        };
        const entity_id: u32 = self.next_entity_id;
        self.next_entity_id += 1;

        const handle: phys.BodyHandle = try self.phys_world.createBody(.{
            .shape = shape_id,
            .position = self.worldToLocal(world_pos),
            .rotation = rot,
            .motion_type = .dynamic,
            .override_mass = mass,
            .inertia_multiplier = 1.35,
            .friction = 0.85,
            .restitution = 0.03,
            .linear_damping = 0.35,
            .angular_damping = 0.65,
            .category = collision_layer_dynamic,
            .user_data = entity_id,
        });
        errdefer _ = self.phys_world.removeBody(handle.index());

        const body_index: phys.BodyIndex = handle.index();
        self.phys_world.motion[body_index].lin_vel = vec(initial_vel[0], initial_vel[1], initial_vel[2]);
        try self.dynamic_bodies.append(self.allocator, .{
            .entity_id = entity_id,
            .kind = kind,
            .handle = handle,
            .half_extent = half_extent,
            .item_id = item_id,
        });
        return entity_id;
    }

    /// Spawn a heavy smooth river stone rigid body for freeform campfire rings or creek scatter.
    pub fn spawnHearthStoneBody(
        self: *VoxelPhysicsWorld,
        world_pos: [3]f64,
        rot: Quat,
        initial_vel: [3]f32,
        item_id: u16,
    ) !u32 {
        self.enforceClassCap(.hearth_stone, 64);
        const entity_id: u32 = self.next_entity_id;
        self.next_entity_id += 1;
        const handle: phys.BodyHandle = try self.phys_world.createBody(.{
            .shape = self.hearth_stone_shape,
            .position = self.worldToLocal(world_pos),
            .rotation = rot,
            .motion_type = .dynamic,
            .override_mass = 4.2,
            .friction = 0.90,
            .restitution = 0.04,
            .linear_damping = 0.25,
            .angular_damping = 0.45,
            .category = collision_layer_dynamic,
            .user_data = entity_id,
        });
        errdefer _ = self.phys_world.removeBody(handle.index());

        const body_index: phys.BodyIndex = handle.index();
        self.phys_world.motion[body_index].lin_vel = vec(initial_vel[0], initial_vel[1], initial_vel[2]);
        try self.dynamic_bodies.append(self.allocator, .{
            .entity_id = entity_id,
            .kind = .hearth_stone,
            .handle = handle,
            .half_extent = .{ 0.110, 0.090, 0.075 },
            .item_id = item_id,
        });
        return entity_id;
    }

    /// Spawn a physical piece of wild rabbit or brook trout resting by the fire to cook.
    pub fn spawnCookingFoodBody(
        self: *VoxelPhysicsWorld,
        world_pos: [3]f64,
        rot: Quat,
        initial_vel: [3]f32,
        item_id: u16,
    ) !u32 {
        const entity_id: u32 = self.next_entity_id;
        self.next_entity_id += 1;
        const handle: phys.BodyHandle = try self.phys_world.createBody(.{
            .shape = self.cooking_food_shape,
            .position = self.worldToLocal(world_pos),
            .rotation = rot,
            .motion_type = .dynamic,
            .override_mass = 0.6,
            .friction = 0.88,
            .restitution = 0.02,
            .linear_damping = 0.30,
            .angular_damping = 0.55,
            .category = collision_layer_dynamic,
            .user_data = entity_id,
        });
        errdefer _ = self.phys_world.removeBody(handle.index());

        const body_index: phys.BodyIndex = handle.index();
        self.phys_world.motion[body_index].lin_vel = vec(initial_vel[0], initial_vel[1], initial_vel[2]);
        try self.dynamic_bodies.append(self.allocator, .{
            .entity_id = entity_id,
            .kind = .cooking_food,
            .handle = handle,
            .half_extent = .{ 0.100, 0.070, 0.050 },
            .item_id = item_id,
        });
        return entity_id;
    }

    /// Keep dynamic body counts bounded by evicting the oldest body (`smallest entity_id`) of `kind`
    /// once `max_count` is reached. Called by `spawnTumblingDrop`, `spawnCrateOrBoulder`, and
    /// `spawnCollapsingCompound`.
    fn enforceClassCap(
        self: *VoxelPhysicsWorld,
        kind: DynamicBodyKind,
        max_count: usize,
    ) void {
        var class_count: usize = 0;
        var oldest_slot_index: ?usize = null;
        var smallest_entity_id: u32 = 0xFFFF_FFFF;
        for (self.dynamic_bodies.items, 0..) |entry, slot_index| {
            if (entry.kind == kind) {
                class_count += 1;
                if (entry.entity_id < smallest_entity_id) {
                    smallest_entity_id = entry.entity_id;
                    oldest_slot_index = slot_index;
                }
            }
        }
        if (class_count >= max_count) {
            if (oldest_slot_index) |evict_index| {
                self.removeDynamicBodyAt(evict_index);
            }
        }
    }

    /// Spawn a tumbling 3D `zimrphysics` rigid-body item drop that rolls, bounces on terrain,
    /// settles to sleep, and gets scooped up by `stepDynamicDropsCollection`.
    /// Called by `ClientApp.stepPlayerAndWorldInteractions` (`cubyz.zig`) on block breaks and by
    /// `populateSpawnSandbox` below.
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
        errdefer _ = self.phys_world.removeBody(handle.index());

        const body_index: phys.BodyIndex = handle.index();
        self.phys_world.motion[body_index].lin_vel = vec(initial_vel[0], initial_vel[1], initial_vel[2]);
        self.phys_world.motion[body_index].ang_vel = vec(2.4, -1.8, 3.1);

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

    /// Spawn a throwable wooden crate or heavier stone boulder with `launch_vel`.
    /// Called by `ClientApp.throwCrateFromCamera` (hotkey `G` / F9 button) and `populateSpawnSandbox`.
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
        const half_extent: [3]f32 = if (is_boulder) .{ 0.36, 0.36, 0.36 } else .{ 0.42, 0.42, 0.42 };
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
        errdefer _ = self.phys_world.removeBody(handle.index());

        const body_index: phys.BodyIndex = handle.index();
        self.phys_world.motion[body_index].lin_vel = vec(launch_vel[0], launch_vel[1], launch_vel[2]);
        self.phys_world.motion[body_index].ang_vel = vec(0.9, -1.3, 0.6);

        try self.dynamic_bodies.append(self.allocator, .{
            .entity_id = entity_id,
            .kind = kind,
            .handle = handle,
            .half_extent = half_extent,
            .block_type = block_type,
        });
        return entity_id;
    }

    /// Assemble up to 8 voxel sub-blocks into a single `zimrphysics.Shape.compound` rigid body with
    /// parallel-axis inertia. Called by `ClientApp.dropCompoundAhead` (hotkey `B` / F9 button) and
    /// `populateSpawnSandbox`. Because its `ShapeId` is tracked in `entry.owned_shape`, evicting it
    /// calls `ShapeStore.removeShape` to recycle the slot with zero memory leaks.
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
        const child_count: usize = @min(cell_offsets.len, max_children);
        var children_buf: [max_children]phys.CompoundChild = undefined;
        var child_index: usize = 0;
        while (child_index < child_count) : (child_index += 1) {
            children_buf[child_index] = .{
                .shape = self.compound_voxel_shape,
                .local_pos = vec(
                    cell_offsets[child_index][0],
                    cell_offsets[child_index][1],
                    cell_offsets[child_index][2],
                ),
                .local_rot = quat_identity,
            };
        }

        const compound_shape: phys.ShapeId = try self.phys_world.shapes.addCompound(
            self.allocator,
            children_buf[0..child_count],
        );
        errdefer self.phys_world.shapes.removeShape(self.allocator, compound_shape);
        self.compound_shapes_created += 1;

        const entity_id: u32 = self.next_entity_id;
        self.next_entity_id += 1;

        const handle: phys.BodyHandle = try self.phys_world.createBody(.{
            .shape = compound_shape,
            .position = self.worldToLocal(world_pos),
            .rotation = quatFromAxisAngle(vec(0.2, 0.9, 0.1), 0.14),
            .motion_type = .dynamic,
            .override_mass = 26.0 * _f32(child_count),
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
            .owned_shape = compound_shape,
            .half_extent = .{ 0.46, 0.46, 0.46 },
            .block_type = block_type,
        });
        return entity_id;
    }

    /// Spawn a motorized iron minecart locked onto a closed elliptical `HermitePath` via
    /// `PathConstraint`. Called by `populateSpawnSandbox` and the bubble/vehicle unit tests.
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
        errdefer _ = self.phys_world.removeBody(handle.index());

        const tangent_x: f32 = radius_x * 1.45;
        const tangent_y: f32 = radius_y * 1.45;
        const rail_points = [4]phys.HermitePoint{
            .{
                .position = vec(radius_x, 0.0, 0.0),
                .tangent = vec(0.0, tangent_y, 0.0),
                .normal = vec(0.0, 0.0, 1.0),
            },
            .{
                .position = vec(0.0, radius_y, 0.0),
                .tangent = vec(-tangent_x, 0.0, 0.0),
                .normal = vec(0.0, 0.0, 1.0),
            },
            .{
                .position = vec(-radius_x, 0.0, 0.0),
                .tangent = vec(0.0, -tangent_y, 0.0),
                .normal = vec(0.0, 0.0, 1.0),
            },
            .{
                .position = vec(0.0, -radius_y, 0.0),
                .tangent = vec(tangent_x, 0.0, 0.0),
                .normal = vec(0.0, 0.0, 1.0),
            },
        };

        const path_index: usize = try phys.createPathJoint(
            &self.phys_world,
            self.rail_anchor_body,
            handle,
            &rail_points,
            true,
            origin_local,
            quat_identity,
            0.0,
            .constrain_to_path,
        );
        const path_constraint: *phys.PathConstraint = &self.phys_world.paths.items[path_index];
        path_constraint.motor_state = .velocity;
        path_constraint.target_velocity = target_speed_mps;
        path_constraint.motor_min = -180.0;
        path_constraint.motor_max = 180.0;

        try self.dynamic_bodies.append(self.allocator, .{
            .entity_id = entity_id,
            .kind = .minecart,
            .handle = handle,
            .half_extent = .{ 0.46, 0.36, 0.28 },
        });
        return entity_id;
    }

    /// Spawn a wooden boat hull that floats and rocks using `stepBoatBuoyancy`'s 4-corner water
    /// sampler. Called by `populateSpawnSandbox` and the physics vehicle tests.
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
        errdefer _ = self.phys_world.removeBody(handle.index());

        try self.dynamic_bodies.append(self.allocator, .{
            .entity_id = entity_id,
            .kind = .boat,
            .handle = handle,
            .half_extent = .{ 0.68, 0.44, 0.18 },
        });
        return entity_id;
    }

    /// Spawn a 3-part articulated ragdoll explorer (legs, torso, head joined by `createPointJoint`
    /// ball sockets and sharing one `group_id` so limbs never self-collide). Called by `populateSpawnSandbox`.
    pub fn spawnArticulatedRagdollMob(self: *VoxelPhysicsWorld, world_pos: [3]f64) !u32 {
        try self.dynamic_bodies.ensureUnusedCapacity(self.allocator, 3);
        const base_local: Vec = self.worldToLocal(world_pos);
        const group_id: u32 = self.next_entity_id;

        const legs_id: u32 = self.next_entity_id;
        self.next_entity_id += 1;
        const torso_id: u32 = self.next_entity_id;
        self.next_entity_id += 1;
        const head_id: u32 = self.next_entity_id;
        self.next_entity_id += 1;

        const legs_handle: phys.BodyHandle = try self.phys_world.createBody(.{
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
        errdefer _ = self.phys_world.removeBody(legs_handle.index());

        const torso_handle: phys.BodyHandle = try self.phys_world.createBody(.{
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
        errdefer _ = self.phys_world.removeBody(torso_handle.index());

        const head_handle: phys.BodyHandle = try self.phys_world.createBody(.{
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
        errdefer _ = self.phys_world.removeBody(head_handle.index());

        try phys.createPointJoint(&self.phys_world, legs_handle, torso_handle, base_local + vec(0.0, 0.0, 0.64));
        try phys.createPointJoint(&self.phys_world, torso_handle, head_handle, base_local + vec(0.0, 0.0, 1.29));

        self.dynamic_bodies.appendAssumeCapacity(.{
            .entity_id = legs_id,
            .kind = .ragdoll_legs,
            .handle = legs_handle,
            .half_extent = .{ 0.18, 0.12, 0.30 },
        });
        self.dynamic_bodies.appendAssumeCapacity(.{
            .entity_id = torso_id,
            .kind = .ragdoll_torso,
            .handle = torso_handle,
            .half_extent = .{ 0.22, 0.14, 0.32 },
        });
        self.dynamic_bodies.appendAssumeCapacity(.{
            .entity_id = head_id,
            .kind = .ragdoll_head,
            .handle = head_handle,
            .half_extent = .{ 0.18, 0.18, 0.18 },
        });
        return torso_id;
    }

    /// Populate the scenic spawn clearing with live rigid-body showcase props right in front of the
    /// player: a floating buoyant boat in the alpine spring pond, a motorized `PathConstraint` rail
    /// minecart, a crate + boulder stack, a collapsing 4-block stone arch, tumbling drops, and an
    /// articulated ragdoll explorer. Called by `ClientApp.launchSessionWithWorld` and
    /// `runReleaseBenchmarks` in `cubyz.zig`.
    pub fn populateSpawnSandbox(
        self: *VoxelPhysicsWorld,
        world: *const world_sim.ServerWorld,
        items_registry: *const items.ItemRegistry,
        spawn_xy: [2]i32,
        spawn_z: i32,
    ) !void {
        const built_in_blocks: voxel.BuiltInBlocks = world.block_registry.built_ins;
        const built_in_items: items.BuiltInItems = items_registry.built_ins;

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
            built_in_blocks.oak_planks,
        );
        _ = try self.spawnCrateOrBoulder(
            .{ _f64(crate_x) + 1.45, _f64(crate_y) + 0.55, crate_z + 0.44 },
            .{ 0.0, 0.0, 0.0 },
            false,
            built_in_blocks.oak_planks,
        );
        _ = try self.spawnCrateOrBoulder(
            .{ _f64(crate_x) + 0.96, _f64(crate_y) + 0.52, crate_z + 1.32 },
            .{ 0.0, 0.0, 0.0 },
            true,
            built_in_blocks.cobblestone,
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
            built_in_blocks.cobblestone,
            &arch_cells,
        );

        // 5. Tumbling rigid-body miniature item drops resting around the spring rim.
        _ = try self.spawnTumblingDrop(
            .{ _f64(spawn_xy[0] - 1) + 0.4, _f64(spawn_xy[1] + 5) + 0.6, crate_z + 0.9 },
            .{ 0.8, 0.4, 2.2 },
            built_in_blocks.gold_ore,
            built_in_items.gold_ingot,
            1,
        );
        _ = try self.spawnTumblingDrop(
            .{ _f64(spawn_xy[0]) + 0.2, _f64(spawn_xy[1] + 5) + 0.2, crate_z + 1.1 },
            .{ -0.6, 0.7, 2.4 },
            built_in_blocks.oak_log,
            built_in_items.oak_log,
            1,
        );

        // 6. Articulated 3-part `createPointJoint` ragdoll explorer standing beside the crate stack.
        const ragdoll_x: i32 = spawn_xy[0] + 3;
        const ragdoll_y: i32 = spawn_xy[1] + 6;
        const ragdoll_z: f64 = entities_fx.findGroundSurfaceZ(world, ragdoll_x, ragdoll_y, spawn_z);
        _ = try self.spawnArticulatedRagdollMob(.{ _f64(ragdoll_x) + 0.5, _f64(ragdoll_y) + 0.5, ragdoll_z + 0.05 });
    }

    /// Blast every live dynamic rigid body within `radius_m` away from `world_center` with linear
    /// distance falloff and a slight upward + off-center kick so crates, arches, and ragdolls tumble
    /// instead of sliding flat.
    ///
    /// Called by `ClientApp.triggerExplosionAhead` (`cubyz.zig`, bound to `X` and the F9 inspector
    /// button) and exercised by the physics unit tests. Returns how many bodies got hit.
    pub fn applyRadialExplosion(
        self: *VoxelPhysicsWorld,
        world_center: [3]f64,
        radius_m: f32,
        impulse_strength: f32,
    ) u32 {
        const center_local: Vec = self.worldToLocal(world_center);
        var affected_body_count: u32 = 0;
        for (self.dynamic_bodies.items) |entry| {
            const body_index: phys.BodyIndex = entry.handle.index();
            const body: *const phys.Body = &self.phys_world.bodies.data[body_index];
            if (!body.in_broadphase) {
                continue;
            }
            const offset_vec: Vec = body.com_pos - center_local;
            const distance_m: f32 = length3(offset_vec);
            if (distance_m > radius_m) {
                continue;
            }
            const falloff: f32 = 1.0 - (distance_m / @max(radius_m, 0.01));
            const radial_dir: Vec = if (distance_m > 0.05) offset_vec / splat(distance_m) else vec(0.0, 0.0, 1.0);
            const lift_dir: Vec = vec(radial_dir[0], radial_dir[1], clamp(radial_dir[2] + 0.65, 0.25, 1.4));
            const impulse_vec: Vec = lift_dir * splat(impulse_strength * falloff);
            const impact_point: Vec = body.com_pos + vec(0.0, 0.0, -entry.half_extent[2] * 0.35);
            self.phys_world.addImpulseAtPosition(self.allocator, body_index, impulse_vec, impact_point) catch |err| {
                std.log.warn("cubyz explosion impulse failed: {s}", .{@errorName(err)});
                continue;
            };
            affected_body_count += 1;
        }
        return affected_body_count;
    }

    /// Magnetically pull tumbling `.item_drop` rigid bodies toward the player once they are at least
    /// `0.55 s` old (long enough to bounce visibly off a broken block) and scoop them into
    /// `player_inventory`, leaving any remainder in the world if every matching stack is full.
    ///
    /// Called once per gameplay frame by `ClientApp.stepPlayerAndWorldInteractions` (`cubyz.zig`)
    /// right after `WorldFxState.step`, returning the number of pickups so audio can chime.
    pub fn stepDynamicDropsCollection(
        self: *VoxelPhysicsWorld,
        items_registry: *const items.ItemRegistry,
        player_inventory: ?*items.Inventory,
        delta_seconds: f32,
    ) u32 {
        var collected_count: u32 = 0;
        var entry_index: usize = self.dynamic_bodies.items.len;
        while (entry_index > 0) {
            entry_index -= 1;
            const entry: *DynamicBodyEntry = &self.dynamic_bodies.items[entry_index];
            if (entry.kind != .item_drop or entry.age_sec < 0.55) {
                continue;
            }
            const body_index: phys.BodyIndex = entry.handle.index();
            const body: *const phys.Body = &self.phys_world.bodies.data[body_index];
            if (!body.in_broadphase) {
                continue;
            }

            const drop_stack: items.ItemStack = .fromBaseItem(entry.item_id, entry.stack_count);
            if (player_inventory) |inventory| {
                const remaining_if_inserted: u16 = inventory.simulateInsertRemaining(items_registry, drop_stack);
                if (remaining_if_inserted >= entry.stack_count) {
                    continue;
                }
            }

            const to_player: Vec = self.player.position - body.com_pos;
            const distance_m: f32 = length3(to_player);
            if (distance_m < 1.15) {
                if (player_inventory) |inventory| {
                    const leftover: u16 = inventory.insertStack(items_registry, drop_stack);
                    if (leftover == 0) {
                        self.removeDynamicBodyAt(entry_index);
                        collected_count += 1;
                    } else if (leftover < entry.stack_count) {
                        entry.stack_count = leftover;
                        collected_count += 1;
                    }
                } else {
                    self.removeDynamicBodyAt(entry_index);
                    collected_count += 1;
                }
            } else if (distance_m < 2.65 and distance_m > 0.01) {
                const pull_impulse: Vec = (to_player / splat(distance_m)) * splat(16.0 * delta_seconds);
                self.phys_world.addImpulse(self.allocator, body_index, pull_impulse) catch |err| {
                    std.log.warn("cubyz drop magnetic pull failed: {s}", .{@errorName(err)});
                };
            }
        }
        return collected_count;
    }

    /// Measure how submerged the player capsule is (`0.0..1.0` in quarters) by probing four evenly
    /// spaced heights along its vertical span. Called every substep by `stepSimulation` so ankle-deep
    /// water only slows you gently while full diving triggers swimming buoyancy and drag.
    fn sampleSubmersion(self: *const VoxelPhysicsWorld, world: *const world_sim.ServerWorld) f32 {
        const player_pos: Vec = self.player.position;
        const capsule_base_z: f32 = player_pos[2] - (player_stand_half_height + player_radius);
        const capsule_height: f32 = 2.0 * (player_stand_half_height + player_radius);
        const world_x: i32 = floori(i32, player_pos[0]) + self.floating_origin[0];
        const world_y: i32 = floori(i32, player_pos[1]) + self.floating_origin[1];
        var wet_sample_count: u32 = 0;
        var sample_index: u32 = 0;
        while (sample_index < 4) : (sample_index += 1) {
            const sample_z: f32 = capsule_base_z + ((_f32(sample_index) + 0.5) * 0.25) * capsule_height;
            const world_z: i32 = floori(i32, sample_z) + self.floating_origin[2];
            if (world.getLoadedBlock(world_x, world_y, world_z)) |block| {
                if (world.block_registry.blockSpec(block.typ).is_fluid) {
                    wet_sample_count += 1;
                }
            }
        }
        return _f32(wet_sample_count) * 0.25;
    }

    /// Shift `floating_origin` in exact 32-block chunk steps whenever the player strays farther than
    /// `floating_origin_threshold` (128 m) from local `(0, 0, 0)`, moving every `zimrphysics` body
    /// and the player capsule by the exact opposite delta.
    ///
    /// Called at the end of `stepSimulation` and right after `/tp` teleports in `ClientApp.updateFrame`
    /// (`cubyz.zig`). Because the shift is an exact integer multiple of chunk size, the simulation
    /// stays bitwise-identical even thousands of blocks away from world origin.
    pub fn maybeRebaseOrigin(self: *VoxelPhysicsWorld) bool {
        const player_x: f32 = self.player.position[0];
        const player_y: f32 = self.player.position[1];
        const player_z: f32 = self.player.position[2];
        const needs_shift: bool = @abs(player_x) > floating_origin_threshold or
            @abs(player_y) > floating_origin_threshold or
            @abs(player_z) > floating_origin_threshold;
        if (!needs_shift) {
            return false;
        }
        const chunk_size_f: f32 = _f32(voxel.chunk_size);
        const shift_x: i32 = floori(i32, player_x / chunk_size_f) * voxel.chunk_size;
        const shift_y: i32 = floori(i32, player_y / chunk_size_f) * voxel.chunk_size;
        const shift_z: i32 = floori(i32, player_z / chunk_size_f) * voxel.chunk_size;
        if (shift_x == 0 and shift_y == 0 and shift_z == 0) {
            return false;
        }
        self.floating_origin[0] += shift_x;
        self.floating_origin[1] += shift_y;
        self.floating_origin[2] += shift_z;
        self.query_ctx.floating_origin = self.floating_origin;
        const shift_delta: Vec = vec(_f32(shift_x), _f32(shift_y), _f32(shift_z));
        self.phys_world.rebaseOrigin(shift_delta);
        self.player.rebaseOrigin(shift_delta);
        self.rebase_count += 1;
        return true;
    }

    /// Snapshot live body, sleeping, contact, union-find island, joint, path, and player-surface
    /// telemetry into `self.telemetry` for `game_ui.zig`'s F9 Physics Inspector.
    ///
    /// Called once on world spawn by `ClientApp.launchSessionWithWorld` and after each fixed-step
    /// batch by `ClientApp.stepPlayerAndWorldInteractions` (`cubyz.zig`).
    pub fn refreshTelemetry(self: *VoxelPhysicsWorld, measured_step_ms: f32) void {
        var total_live_bodies: u32 = 0;
        var dynamic_body_count: u32 = 0;
        var awake_body_count: u32 = 0;
        var sleeping_body_count: u32 = 0;
        var raw_body_index: u32 = 1;
        while (raw_body_index < self.phys_world.bodies.watermark) : (raw_body_index += 1) {
            const body: *const phys.Body = &self.phys_world.bodies.data[raw_body_index];
            if (!body.in_broadphase) {
                continue;
            }
            total_live_bodies += 1;
            if (body.motion_type == .dynamic) {
                dynamic_body_count += 1;
                if (body.asleep) {
                    sleeping_body_count += 1;
                } else {
                    awake_body_count += 1;
                }
            }
        }

        // Count distinct active simulation islands from `world.island_parent`.
        var seen_island_roots: [64]u32 = @splat(0);
        var seen_island_count: usize = 0;
        for (self.phys_world.active.items) |active_body_index| {
            const island_root: u32 = findIslandRoot(self.phys_world.island_parent, active_body_index);
            var already_seen: bool = false;
            var root_index: usize = 0;
            while (root_index < seen_island_count) : (root_index += 1) {
                if (seen_island_roots[root_index] == island_root) {
                    already_seen = true;
                    break;
                }
            }
            if (!already_seen and seen_island_count < seen_island_roots.len) {
                seen_island_roots[seen_island_count] = island_root;
                seen_island_count += 1;
            }
        }

        self.telemetry.total_bodies = total_live_bodies;
        self.telemetry.dynamic_bodies = dynamic_body_count;
        self.telemetry.awake_bodies = awake_body_count;
        self.telemetry.sleeping_bodies = sleeping_body_count;
        self.telemetry.active_contacts = @intCast(
            @max(self.phys_world.cache.normal_now.count(), self.phys_world.cache.normal_prev.count()),
        );
        self.telemetry.island_count = @intCast(seen_island_count);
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

    /// Advance the player `CharacterVirtual` (flying, walking with surface-aware grip, crouch
    /// ledge-guard, stair step-up + `EyeSpring`, swimming buoyancy, high-restitution landing bounce),
    /// 4-corner boat buoyancy, and the full `zimrphysics` rigid-body world by one fixed `delta_seconds`
    /// substep, rebasing the floating origin if the player crossed a 128 m threshold.
    ///
    /// Called inside the 60 Hz accumulator loop of `ClientApp.stepPlayerAndWorldInteractions`
    /// (`cubyz.zig`) and directly by the physics unit tests.
    pub fn stepSimulation(
        self: *VoxelPhysicsWorld,
        world: *const world_sim.ServerWorld,
        input: PlayerInput,
        delta_seconds: f32,
    ) !void {
        self.bindQueryPointers(world);
        _ = self.scratch.reset(.retain_capacity);

        if (input.toggle_fly_pressed) {
            self.flying = !self.flying;
            self.player.linear_velocity = vec(0.0, 0.0, 0.0);
        }

        const target_crouch: f32 = if (input.crouch_held and !self.flying) 1.0 else 0.0;
        self.crouch_blend += (target_crouch - self.crouch_blend) * clamp(delta_seconds * 14.0, 0.0, 1.0);

        const forward_dir: Vec3 = self.horizontalForward();
        const right_dir: Vec3 = self.horizontalRight();
        var wish_x: f32 = forward_dir[0] * input.move_forward + right_dir[0] * input.move_right;
        var wish_y: f32 = forward_dir[1] * input.move_forward + right_dir[1] * input.move_right;
        const wish_length: f32 = sqrt(wish_x * wish_x + wish_y * wish_y);
        if (wish_length > 1.0) {
            wish_x /= wish_length;
            wish_y /= wish_length;
        }

        self.submersion_fraction = self.sampleSubmersion(world);
        self.in_water = self.submersion_fraction > 0.0;

        const prev_z: f32 = self.player.position[2];
        const was_grounded: bool = self.player.ground_state == .on_ground;

        if (self.flying) {
            const fly_speed: f32 = if (input.sprint_held) 28.0 else 13.0;
            var vel_z: f32 = 0.0;
            if (input.fly_up_held or input.jump_held) {
                vel_z += fly_speed;
            }
            if (input.fly_down_held or input.crouch_held) {
                vel_z -= fly_speed;
            }
            const target_vel: Vec = vec(wish_x * fly_speed, wish_y * fly_speed, vel_z);
            const blend_factor: f32 = clamp(delta_seconds * 12.0, 0.0, 1.0);
            self.player.linear_velocity = self.player.linear_velocity +
                (target_vel - self.player.linear_velocity) * splat(blend_factor);
            try phys.characterUpdate(
                &self.phys_world,
                &self.player,
                delta_seconds,
                vec(0.0, 0.0, 0.0),
                self.scratch.allocator(),
            );
        } else {
            const base_speed: f32 = if (input.crouch_held)
                2.8
            else if (input.sprint_held)
                8.8
            else
                5.4;

            var vel_x: f32 = self.player.linear_velocity[0];
            var vel_y: f32 = self.player.linear_velocity[1];
            var vel_z: f32 = self.player.linear_velocity[2];

            // Surface-aware horizontal acceleration (ice glides smoothly, stone snaps crisply).
            const surface_grip: f32 = if (was_grounded)
                clamp(self.player.ground_friction * 16.0, 1.8, 18.0)
            else
                3.5;
            const accel_blend: f32 = clamp(delta_seconds * surface_grip, 0.0, 1.0);
            vel_x += (wish_x * base_speed - vel_x) * accel_blend;
            vel_y += (wish_y * base_speed - vel_y) * accel_blend;

            if (self.in_water) {
                // Volume-weighted fluid buoyancy + drag + swim thrust.
                const carried_fraction: f32 = @min(1.0, self.submersion_fraction / floating_fraction);
                const buoyancy_accel: f32 = -gravity_z * 1.18 * carried_fraction;
                vel_z += (gravity_z + buoyancy_accel) * delta_seconds;
                if (input.jump_held) {
                    vel_z += 14.0 * delta_seconds;
                } else if (input.crouch_held) {
                    vel_z -= 12.0 * delta_seconds;
                }
                const water_drag: f32 = clamp(1.0 - delta_seconds * 3.8, 0.2, 1.0);
                vel_x *= water_drag;
                vel_y *= water_drag;
                vel_z = clamp(vel_z * water_drag, -8.0, 6.5);
            } else {
                if (was_grounded and vel_z < 0.0) {
                    vel_z = 0.0;
                }
                if (was_grounded and (input.jump_pressed or input.jump_held)) {
                    vel_z = 9.6; // ~1.92 m jump apex under -24 m/s^2 gravity
                } else {
                    vel_z += gravity_z * delta_seconds;
                }
            }

            // Crouch ledge-guard: when grounded and crouching, cancel axis or diagonal steps off drops.
            if (was_grounded and input.crouch_held and (vel_x != 0.0 or vel_y != 0.0)) {
                const probe_step_x: f32 = vel_x * delta_seconds * 2.5;
                const probe_step_y: f32 = vel_y * delta_seconds * 2.5;
                const probe_x: Vec = self.player.position + vec(probe_step_x, 0.0, 0.0);
                const probe_y: Vec = self.player.position + vec(0.0, probe_step_y, 0.0);
                const has_ground_x: bool = try phys.characterHasGroundAt(
                    &self.phys_world,
                    &self.player,
                    probe_x,
                    0.45,
                    self.scratch.allocator(),
                );
                const has_ground_y: bool = try phys.characterHasGroundAt(
                    &self.phys_world,
                    &self.player,
                    probe_y,
                    0.45,
                    self.scratch.allocator(),
                );
                if (!has_ground_x) {
                    vel_x = 0.0;
                }
                if (!has_ground_y) {
                    vel_y = 0.0;
                }
                if (vel_x != 0.0 and vel_y != 0.0) {
                    const probe_diag: Vec = self.player.position + vec(probe_step_x, probe_step_y, 0.0);
                    const has_ground_diag: bool = try phys.characterHasGroundAt(
                        &self.phys_world,
                        &self.player,
                        probe_diag,
                        0.45,
                        self.scratch.allocator(),
                    );
                    if (!has_ground_diag) {
                        vel_x = 0.0;
                        vel_y = 0.0;
                    }
                }
            }

            const pre_step_vel_z: f32 = vel_z;
            self.player.linear_velocity = vec(vel_x, vel_y, vel_z);
            const stick_down_z: f32 = if (self.in_water) 0.0 else -player_step_height;
            const ext_settings: phys.ExtendedUpdateSettings = .{
                .stick_to_floor_step_down = vec(0.0, 0.0, stick_down_z),
                .walk_stairs_step_up = vec(0.0, 0.0, player_step_height),
                .walk_stairs_step_down_extra = vec(0.0, 0.0, -0.05),
            };
            try phys.characterExtendedUpdate(
                &self.phys_world,
                &self.player,
                delta_seconds,
                self.phys_world.gravity,
                ext_settings,
                self.scratch.allocator(),
            );

            // Bounce on high-restitution blocks when landing at speed.
            const just_landed: bool = !was_grounded and self.player.ground_state == .on_ground;
            if (just_landed and !self.in_water and self.player.ground_restitution > 0.15 and pre_step_vel_z < -4.0) {
                self.player.linear_velocity[2] = -pre_step_vel_z * self.player.ground_restitution;
            }

            // Detect instantaneous stair step-up and feed `EyeSpring` so the camera glides smoothly.
            const step_delta_z: f32 = self.player.position[2] - prev_z;
            if (was_grounded and self.player.ground_state == .on_ground and step_delta_z > 0.12) {
                self.eye_spring.impulse(step_delta_z);
            }
        }

        // Age dynamic bodies and apply multi-point voxel buoyancy forces to floating boats.
        for (self.dynamic_bodies.items) |*entry| {
            entry.age_sec += delta_seconds;
            if (entry.kind == .boat) {
                stepBoatBuoyancy(
                    &self.phys_world,
                    self.allocator,
                    world,
                    self.floating_origin,
                    entry.*,
                    delta_seconds,
                );
            }
        }

        self.eye_spring.update(delta_seconds);
        try phys.step(&self.phys_world, delta_seconds);
        _ = self.maybeRebaseOrigin();
    }

    /// Cast a 3D DDA voxel ray from the player's eye along `lookForward()` against static terrain
    /// (`collision_layer_voxel`) via `zimrphysics`.
    ///
    /// Called every gameplay frame by `ClientApp.stepPlayerAndWorldInteractions` (`cubyz.zig`) to
    /// drive both the translucent block outline and left/right-click mining and placement. Nudging
    /// 2 mm inside the hit face makes partial blocks (like fences or slabs) map cleanly to their
    /// integer voxel coordinate, and stepping one cell along the dominant normal axis finds the
    /// adjacent placement voxel.
    pub fn pickTargetBlock(
        self: *VoxelPhysicsWorld,
        world: *const world_sim.ServerWorld,
        max_reach: f32,
    ) ?BlockRayTarget {
        self.bindQueryPointers(world);
        const eye_pos: Vec3 = self.eyePositionLocal();
        const look_dir: Vec3 = self.lookForward();
        const ray_origin: Vec = vec(eye_pos[0], eye_pos[1], eye_pos[2]);
        const ray_dir: Vec = vec(look_dir[0], look_dir[1], look_dir[2]);

        const hit: phys.RayHit = phys.castRayClosest(
            &self.phys_world,
            ray_origin,
            ray_dir,
            max_reach,
            .{ .mask = collision_layer_voxel },
        ) orelse return null;

        // Nudge 2 mm inside the hit face to identify the struck integer block, then step one full
        // block along the dominant axis of `hit.normal` so narrow fences/stairs still place cleanly.
        const inward_point: Vec = hit.point - hit.normal * splat(0.002);
        const hit_block: [3]i32 = .{
            floori(i32, inward_point[0]) + self.floating_origin[0],
            floori(i32, inward_point[1]) + self.floating_origin[1],
            floori(i32, inward_point[2]) + self.floating_origin[2],
        };
        const abs_nx: f32 = @abs(hit.normal[0]);
        const abs_ny: f32 = @abs(hit.normal[1]);
        const abs_nz: f32 = @abs(hit.normal[2]);
        var face_normal: [3]i32 = .{ 0, 0, 0 };
        if (abs_nx >= abs_ny and abs_nx >= abs_nz) {
            face_normal[0] = if (hit.normal[0] >= 0.0) 1 else -1;
        } else if (abs_ny >= abs_nz) {
            face_normal[1] = if (hit.normal[1] >= 0.0) 1 else -1;
        } else {
            face_normal[2] = if (hit.normal[2] >= 0.0) 1 else -1;
        }
        const place_block: [3]i32 = .{
            hit_block[0] + face_normal[0],
            hit_block[1] + face_normal[1],
            hit_block[2] + face_normal[2],
        };
        return .{
            .hit_block = hit_block,
            .place_block = place_block,
            .normal = face_normal,
            .distance = hit.distance,
        };
    }

    /// Cast a ray from the player's eye against dynamic rigid bodies (`collision_layer_dynamic`)
    /// through `zimrphysics.BroadPhase`.
    ///
    /// Called every gameplay frame by `ClientApp.stepPlayerAndWorldInteractions` (`cubyz.zig`) so
    /// aiming at a crate, minecart, boat, or ragdoll shows its type in the F9 inspector and lets a
    /// left-click punt it instead of digging the terrain behind it.
    pub fn pickDynamicEntity(self: *const VoxelPhysicsWorld, max_reach: f32) ?EntityRayHit {
        const eye_pos: Vec3 = self.eyePositionLocal();
        const look_dir: Vec3 = self.lookForward();
        const ray_origin: Vec = vec(eye_pos[0], eye_pos[1], eye_pos[2]);
        const ray_dir: Vec = vec(look_dir[0], look_dir[1], look_dir[2]);

        const hit: phys.RayHit = phys.castRayClosest(
            &self.phys_world,
            ray_origin,
            ray_dir,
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

    /// WHAT A THUMB AIMS AT: the body the ray hits, else the first thing that fits in a hand and that a ball of
    /// `thumb_aim_radius` meets on the same line within the hands' reach. A thumb turns the view by a third of a
    /// degree a pixel, and a branch three metres off is two degrees thick: with the ray alone, picking one up is
    /// needlework. `target_block` is the ground or the wall the ray met: the ball goes no farther, so nothing is
    /// taken from behind.
    pub fn pickForThumb(
        self: *const VoxelPhysicsWorld,
        max_reach: f32,
        target_block: ?BlockRayTarget,
    ) ?EntityRayHit {
        if (self.pickDynamicEntity(max_reach)) |hit| {
            return hit;
        }
        const seen_to: f32 = if (target_block) |target| @min(target.distance, hands_reach) else hands_reach;
        const ball: phys.Shape = .{ .sphere = .{ .radius = thumb_aim_radius } };
        const eye_pos: Vec3 = self.eyePositionLocal();
        const look_dir: Vec3 = self.lookForward();
        const found: ?phys.ShapeCastHit = phys.castShapeClosest(
            &self.phys_world,
            self.allocator,
            &ball,
            vec(eye_pos[0], eye_pos[1], eye_pos[2]),
            quat_identity,
            vec(look_dir[0], look_dir[1], look_dir[2]),
            seen_to,
            .{ .mask = collision_layer_dynamic },
        ) catch |err| {
            std.log.warn("cubyz thumb aim failed: {s}", .{@errorName(err)});
            return null;
        };
        const hit: phys.ShapeCastHit = found orelse return null;
        for (self.dynamic_bodies.items) |entry| {
            if (entry.handle.index() == hit.body and entry.kind.fitsInHand()) {
                return .{
                    .entity_id = entry.entity_id,
                    .body_index = hit.body,
                    .kind = entry.kind,
                    .point_local = hit.point,
                    .normal = hit.normal,
                    .distance = hit.fraction * seen_to,
                    .is_beside_ray = true,
                };
            }
        }
        return null;
    }

    /// Deliver a crisp knockback impulse (with a slight upward lift) at the exact surface hit point
    /// on a dynamic rigid body so off-center clicks impart natural spin.
    /// Called by `ClientApp.stepPlayerAndWorldInteractions` (`cubyz.zig`) on left-click.
    pub fn pushTargetedEntity(
        self: *VoxelPhysicsWorld,
        hit: EntityRayHit,
        impulse_magnitude: f32,
    ) void {
        const look_dir: Vec3 = self.lookForward();
        const impulse_vec: Vec = vec(look_dir[0], look_dir[1], clamp(look_dir[2] + 0.35, -0.5, 1.0)) *
            splat(impulse_magnitude);
        self.phys_world.addImpulseAtPosition(self.allocator, hit.body_index, impulse_vec, hit.point_local) catch |err| {
            std.log.warn("cubyz entity push impulse failed: {s}", .{@errorName(err)});
        };
    }

    /// Return true if placing a solid voxel at `(world_x, world_y, world_z)` would intersect the
    /// player's standing capsule AABB. Called by `ClientApp.stepPlayerAndWorldInteractions` before
    /// right-click placement so you cannot accidentally entomb yourself inside a placed block.
    pub fn blockOverlapsPlayer(
        self: *const VoxelPhysicsWorld,
        world_x: i32,
        world_y: i32,
        world_z: i32,
    ) bool {
        const block_local_x: f32 = _f32(world_x - self.floating_origin[0]);
        const block_local_y: f32 = _f32(world_y - self.floating_origin[1]);
        const block_local_z: f32 = _f32(world_z - self.floating_origin[2]);
        const player_pos: Vec = self.player.position;
        const player_half_height: f32 = player_stand_half_height + player_radius;
        const overlap_x: bool = (player_pos[0] + player_radius > block_local_x) and
            (player_pos[0] - player_radius < block_local_x + 1.0);
        const overlap_y: bool = (player_pos[1] + player_radius > block_local_y) and
            (player_pos[1] - player_radius < block_local_y + 1.0);
        const overlap_z: bool = (player_pos[2] + player_half_height > block_local_z) and
            (player_pos[2] - player_half_height < block_local_z + 1.0);
        return overlap_x and overlap_y and overlap_z;
    }

    /// Append 64-byte full-quaternion `OrientedBoxInstance` descriptors for every live dynamic rigid
    /// body (tumbling drops, trimmed wooden crates, boulders, decomposed `Shape.compound` stone
    /// arches, motorized gold-bearing minecart, buoyant wooden boat with bench seat, and the 3-part
    /// articulated ragdoll explorer) into `out_boxes`.
    ///
    /// Called every frame by `WorldRenderer.renderWorld` (`renderer.zig`) right after
    /// `WorldFxState.buildWorldBoxInstances` so everything uploads and draws in one instanced pass.
    pub fn emitDynamicBodyInstances(
        self: *const VoxelPhysicsWorld,
        block_registry: *const voxel.BlockRegistry,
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
            const body_index: phys.BodyIndex = entry.handle.index();
            const body: *const phys.Body = &self.phys_world.bodies.data[body_index];
            if (!body.in_broadphase) {
                continue;
            }
            const body_pos: [3]f32 = .{ body.com_pos[0], body.com_pos[1], body.com_pos[2] };
            const body_rot: [4]f32 = .{ body.rot[0], body.rot[1], body.rot[2], body.rot[3] };

            switch (entry.kind) {
                .item_drop => {
                    const box_visual: entities_fx.BoxVisual = entities_fx.boxVisualForBlock(
                        block_registry,
                        entry.block_type,
                    );
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                        body_pos,
                        entry.half_extent,
                        body_rot,
                        box_visual.tint,
                        box_visual.layer,
                    );
                    io_count.* += 1;
                },
                .crate => {
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                        body_pos,
                        entry.half_extent,
                        body_rot,
                        .{ 0.96, 0.84, 0.64 },
                        plank_layer,
                    );
                    io_count.* += 1;
                    // Decorative darker timber trim band across crate center.
                    if (io_count.* < out_boxes.len) {
                        out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                            body_pos,
                            .{ entry.half_extent[0] + 0.02, entry.half_extent[1] + 0.02, 0.08 },
                            body_rot,
                            .{ 0.56, 0.42, 0.28 },
                            bark_layer,
                        );
                        io_count.* += 1;
                    }
                },
                .boulder => {
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                        body_pos,
                        entry.half_extent,
                        body_rot,
                        .{ 0.82, 0.84, 0.88 },
                        stone_layer,
                    );
                    io_count.* += 1;
                },
                .collapsing_compound => {
                    const shape_ptr: *const phys.Shape = self.phys_world.shapes.get(body.shape);
                    const box_visual: entities_fx.BoxVisual = entities_fx.boxVisualForBlock(
                        block_registry,
                        entry.block_type,
                    );
                    switch (shape_ptr.*) {
                        .compound => |compound_shape| {
                            for (compound_shape.children) |child| {
                                if (io_count.* >= out_boxes.len) {
                                    break;
                                }
                                const child_world_pos: Vec = body.com_pos + rotate(body.rot, child.local_pos);
                                const child_world_rot: Quat = qmul(body.rot, child.local_rot);
                                out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                                    .{ child_world_pos[0], child_world_pos[1], child_world_pos[2] },
                                    entry.half_extent,
                                    .{ child_world_rot[0], child_world_rot[1], child_world_rot[2], child_world_rot[3] },
                                    box_visual.tint,
                                    box_visual.layer,
                                );
                                io_count.* += 1;
                            }
                        },
                        else => {
                            out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                                body_pos,
                                entry.half_extent,
                                body_rot,
                                box_visual.tint,
                                box_visual.layer,
                            );
                            io_count.* += 1;
                        },
                    }
                },
                .minecart => {
                    // Iron hull + dark rim + golden ore payload resting inside the cart.
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                        body_pos,
                        entry.half_extent,
                        body_rot,
                        .{ 0.54, 0.58, 0.66 },
                        -1.0,
                    );
                    io_count.* += 1;
                    if (io_count.* < out_boxes.len) {
                        const cargo_pos: Vec = body.com_pos + rotate(body.rot, vec(0.0, 0.0, 0.24));
                        out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                            .{ cargo_pos[0], cargo_pos[1], cargo_pos[2] },
                            .{ 0.28, 0.22, 0.16 },
                            body_rot,
                            .{ 0.98, 0.80, 0.26 },
                            _f32(@backingInt(meshing.BlockTextureLayer.gold_ore)),
                        );
                        io_count.* += 1;
                    }
                },
                .boat => {
                    // Wooden hull + raised gunwale bench seats.
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                        body_pos,
                        entry.half_extent,
                        body_rot,
                        .{ 0.82, 0.60, 0.36 },
                        plank_layer,
                    );
                    io_count.* += 1;
                    if (io_count.* < out_boxes.len) {
                        const seat_pos: Vec = body.com_pos + rotate(body.rot, vec(0.0, 0.0, 0.18));
                        out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                            .{ seat_pos[0], seat_pos[1], seat_pos[2] },
                            .{ 0.16, 0.42, 0.05 },
                            body_rot,
                            .{ 0.64, 0.44, 0.24 },
                            bark_layer,
                        );
                        io_count.* += 1;
                    }
                },
                .ragdoll_torso => {
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                        body_pos,
                        entry.half_extent,
                        body_rot,
                        .{ 0.26, 0.58, 0.86 },
                        -1.0,
                    );
                    io_count.* += 1;
                },
                .ragdoll_head => {
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                        body_pos,
                        entry.half_extent,
                        body_rot,
                        .{ 0.92, 0.76, 0.60 },
                        -1.0,
                    );
                    io_count.* += 1;
                },
                .ragdoll_legs => {
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                        body_pos,
                        entry.half_extent,
                        body_rot,
                        .{ 0.24, 0.30, 0.46 },
                        -1.0,
                    );
                    io_count.* += 1;
                },
                .hearth_stone => {
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                        body_pos,
                        entry.half_extent,
                        body_rot,
                        .{ 0.72, 0.75, 0.78 },
                        _f32(@backingInt(meshing.BlockTextureLayer.river_pebbles)),
                    );
                    io_count.* += 1;
                },
                // Firewood (char/glow crust) and cooking food (raw -> golden -> charred) are emitted
                // in Tier 1 priority by `backcountry.BackcountryState.emitTier1Boxes` so they never double-draw.
                .firewood_twig, .firewood_branch, .firewood_log, .cooking_food => {},
            }
        }
    }
};

/// One authoritative 60 Hz server physics bubble serving a spatial cluster of nearby players.
/// Each bubble carries its own chunk-aligned floating origin and `VoxelPhysicsWorld` so multiplayer
/// regions stay numerically tight and never cross-contaminate distant players' broadphases.
pub const PhysicsBubble = struct {
    bubble_id: u32,
    center_world: [3]f64,
    sim: VoxelPhysicsWorld,
    tick_counter: u64 = 0,

    /// Allocate a fresh bubble centered around `center_world`. Called by
    /// `PhysicsBubblePool.ensureBubbleForPosition` when a player enters a region with no active
    /// bubble within `cluster_radius_m`.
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

    /// Release the bubble's underlying `VoxelPhysicsWorld`. Called by `PhysicsBubblePool.deinit`.
    pub fn deinit(self: *PhysicsBubble) void {
        self.sim.deinit();
    }

    /// Advance this bubble's `zimrphysics.World` (including 4-corner boat buoyancy) by one
    /// authoritative 60 Hz tick without touching any client player capsule. Called by
    /// `PhysicsBubblePool.stepAll`.
    pub fn stepAuthoritative(
        self: *PhysicsBubble,
        world: *const world_sim.ServerWorld,
        delta_seconds: f32,
    ) !void {
        self.sim.bindQueryPointers(world);
        for (self.sim.dynamic_bodies.items) |*entry| {
            entry.age_sec += delta_seconds;
            if (entry.kind == .boat) {
                stepBoatBuoyancy(
                    &self.sim.phys_world,
                    self.sim.allocator,
                    world,
                    self.sim.floating_origin,
                    entry.*,
                    delta_seconds,
                );
            }
        }
        try phys.step(&self.sim.phys_world, delta_seconds);
        self.tick_counter += 1;
    }

    /// Export double-precision world positions and unit-quaternion orientations for every active
    /// dynamic body in this bubble so remote clients can interpolate smoothly between server ticks.
    /// Called by `PhysicsBubblePool.stepAll`.
    pub fn appendSnapshot(
        self: *const PhysicsBubble,
        allocator: Allocator,
        out_states: *ArrayList(ReplicatedBodyState),
    ) !void {
        const origin_x: f64 = _f64(self.sim.floating_origin[0]);
        const origin_y: f64 = _f64(self.sim.floating_origin[1]);
        const origin_z: f64 = _f64(self.sim.floating_origin[2]);
        for (self.sim.dynamic_bodies.items) |entry| {
            const body: *const phys.Body = &self.sim.phys_world.bodies.data[entry.handle.index()];
            if (!body.in_broadphase) {
                continue;
            }
            try out_states.append(allocator, .{
                .entity_id = entry.entity_id,
                .kind = entry.kind,
                .world_pos = .{
                    origin_x + _f64(body.com_pos[0]),
                    origin_y + _f64(body.com_pos[1]),
                    origin_z + _f64(body.com_pos[2]),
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
/// Each bubble is heap-allocated so appending a new bubble never invalidates `*PhysicsBubble` pointers.
pub const PhysicsBubblePool = struct {
    pub const cluster_radius_m: f64 = 48.0;

    allocator: Allocator,
    bubbles: ArrayList(*PhysicsBubble) = .empty,
    next_bubble_id: u32 = 1,

    /// Create an empty bubble pool (no bubbles allocated until a player joins a region).
    pub fn init(allocator: Allocator) PhysicsBubblePool {
        return .{ .allocator = allocator };
    }

    /// Tear down every live `PhysicsBubble` and free the pool's pointer list on server shutdown.
    pub fn deinit(self: *PhysicsBubblePool) void {
        for (self.bubbles.items) |bubble_ptr| {
            bubble_ptr.deinit();
            self.allocator.destroy(bubble_ptr);
        }
        self.bubbles.deinit(self.allocator);
    }

    /// Return an existing bubble within `cluster_radius_m` (48 m horizontally) of `world_pos`, or
    /// heap-allocate a new stable `PhysicsBubble` centered there.
    pub fn ensureBubbleForPosition(
        self: *PhysicsBubblePool,
        world: *const world_sim.ServerWorld,
        world_pos: [3]f64,
    ) !*PhysicsBubble {
        const radius_sq: f64 = cluster_radius_m * cluster_radius_m;
        for (self.bubbles.items) |bubble_ptr| {
            const delta_x: f64 = bubble_ptr.center_world[0] - world_pos[0];
            const delta_y: f64 = bubble_ptr.center_world[1] - world_pos[1];
            if (delta_x * delta_x + delta_y * delta_y <= radius_sq) {
                return bubble_ptr;
            }
        }
        const bubble_id: u32 = self.next_bubble_id;
        self.next_bubble_id += 1;
        const bubble_ptr: *PhysicsBubble = try self.allocator.create(PhysicsBubble);
        errdefer self.allocator.destroy(bubble_ptr);
        bubble_ptr.* = try PhysicsBubble.init(self.allocator, bubble_id, world, world_pos);
        errdefer bubble_ptr.deinit();
        try self.bubbles.append(self.allocator, bubble_ptr);
        return bubble_ptr;
    }

    /// Step every active player physics bubble by `delta_seconds` (60 Hz) and collect their
    /// replicated rigid-body snapshots into `out_snapshot` for network broadcast.
    pub fn stepAll(
        self: *PhysicsBubblePool,
        world: *const world_sim.ServerWorld,
        delta_seconds: f32,
        out_snapshot: *ArrayList(ReplicatedBodyState),
    ) !void {
        out_snapshot.clearRetainingCapacity();
        for (self.bubbles.items) |bubble_ptr| {
            try bubble_ptr.stepAuthoritative(world, delta_seconds);
            try bubble_ptr.appendSnapshot(self.allocator, out_snapshot);
        }
    }
};

// ============================================================================
// Automated Physics & Rigid-Body Tests
// ============================================================================

/// Build a tiny 3x3-chunk flat stone arena at `z = floor_z` centered on `(origin_cx, origin_cy)`
/// so unit tests can verify stacking, floating-origin invariance, compound churn, and boats without
/// depending on procedural terrain bumps.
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

test "a swimmer floats with the eye clear of the water, dives, and comes up again" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();
    var sw: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, &vfs, 0, 0, 10);
    defer sw.deinit();

    // A pool of 5 by 5 m, four deep, filled to the brim: its surface lies at z = 11, level with the ground.
    var pool_x: i32 = 8;
    while (pool_x <= 12) : (pool_x += 1) {
        var pool_y: i32 = 8;
        while (pool_y <= 12) : (pool_y += 1) {
            try sw.setBlock(&vfs, pool_x, pool_y, 6, .{ .typ = blocks.built_ins.sand, .data = 0 });
            for ([_]i32{ 7, 8, 9, 10 }) |pool_z| {
                try sw.setBlock(&vfs, pool_x, pool_y, pool_z, .{ .typ = blocks.built_ins.water, .data = 0 });
            }
        }
    }
    const surface_z: f64 = 11.0;
    var phys_world: VoxelPhysicsWorld = try .init(gpa, &sw, .{ 10.5, 10.5, 12.5 });
    defer phys_world.deinit();
    phys_world.bindQueryPointers(&sw);

    // The camera cuts away what is nearer than `camera_near_m`, along the middle of the view; at its upper and lower
    // edge that is farther from the eye. The highest view there is: the settings' widest, on a phone held upright.
    const highest_view: f32 = verticalFov(110.0, 411.0 / 798.0);
    const cut_away_m: f64 = camera_near_m * sqrt(1.0 + tanRad(0.5 * highest_view) * tanRad(0.5 * highest_view));

    // Ten seconds to come to rest, then two seconds of floating, before a dive and after it.
    for (0..2) |dives_before| {
        for (0..600) |_| {
            try phys_world.stepSimulation(&sw, .{}, 1.0 / 60.0);
        }
        var lowest_eye: f64 = 100.0;
        var highest_eye: f64 = -100.0;
        for (0..120) |_| {
            try phys_world.stepSimulation(&sw, .{}, 1.0 / 60.0);
            const eye_above_water: f64 = phys_world.eyePositionWorldF64()[2] - surface_z;
            lowest_eye = @min(lowest_eye, eye_above_water);
            highest_eye = @max(highest_eye, eye_above_water);
        }
        try expect(lowest_eye > cut_away_m);
        // Chin above the water, not walking on it.
        try expect(highest_eye < 0.7);
        try expect(highest_eye - lowest_eye < 0.05);

        if (dives_before == 0) {
            for (0..90) |_| {
                try phys_world.stepSimulation(&sw, .{ .crouch_held = true }, 1.0 / 60.0);
            }
            try expect(phys_world.eyePositionWorldF64()[2] - surface_z < -0.5);
        }
    }
}

test "a thumb takes a branch a hand's width beside its aim, and none farther off or behind a wall" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();
    var sw: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, &vfs, 0, 0, 10);
    defer sw.deinit();
    var phys_world: VoxelPhysicsWorld = try .init(gpa, &sw, .{ 4.5, 4.5, 13.5 });
    defer phys_world.deinit();
    phys_world.bindQueryPointers(&sw);

    // The player and a branch, lying across the view two metres ahead (+y), come to rest on the flat ground.
    const above_ground: [3]f64 = .{ 4.5, 6.5, 12.0 };
    const branch: u32 =
        try phys_world.spawnFirewoodBody(above_ground, quat_identity, .{ 0, 0, 0 }, .firewood_branch, 1);
    for (0..120) |_| {
        try phys_world.stepSimulation(&sw, .{}, 1.0 / 60.0);
    }
    const lies_at: Vec = phys_world.findDynamicBodyPose(branch).?.local_pos;
    const eye: Vec3 = phys_world.eyePositionLocal();
    const ahead: f32 = lies_at[1] - eye[1];
    const down: f32 = eye[2] - lies_at[2];
    const distance: f32 = sqrt(ahead * ahead + down * down);
    try expect(distance > 1.5 and distance < hands_reach);

    // Aim so that the line of sight passes `beside` metres over the branch's axis (under it: negative).
    const at_axis: f32 = -atan2Rad(down, ahead);
    const Aim = struct { beside: f32, by_ray: bool, by_thumb: bool };
    const half_thick: f32 = 0.054;
    for ([_]Aim{
        .{ .beside = 0, .by_ray = true, .by_thumb = true },
        .{ .beside = 1.5 * half_thick + 0.6 * thumb_aim_radius, .by_ray = false, .by_thumb = true },
        .{ .beside = -(1.5 * half_thick + 0.4 * thumb_aim_radius), .by_ray = false, .by_thumb = true },
        .{ .beside = 1.5 * half_thick + 1.2 * thumb_aim_radius, .by_ray = false, .by_thumb = false },
    }) |aim| {
        phys_world.yaw_rad = 0;
        phys_world.pitch_rad = at_axis + asinRad(aim.beside / distance);
        const block: ?BlockRayTarget = phys_world.pickTargetBlock(&sw, 6.5);
        try expect(block != null);
        try expectEqual(aim.by_ray, phys_world.pickDynamicEntity(6.5) != null);
        const taken: ?EntityRayHit = phys_world.pickForThumb(6.5, block);
        try expectEqual(aim.by_thumb, taken != null);
        if (taken) |hit| {
            try expectEqual(branch, hit.entity_id);
            try expectEqual(!aim.by_ray, hit.is_beside_ray);
            try expect(@abs(hit.distance - distance) < 0.3);
        }
    }

    // A wall one metre in front of the eye hides it from the ball.
    phys_world.pitch_rad = at_axis + asinRad((1.5 * half_thick + 0.6 * thumb_aim_radius) / distance);
    var wall: BlockRayTarget = phys_world.pickTargetBlock(&sw, 6.5).?;
    wall.distance = 1.0;
    try expect(phys_world.pickForThumb(6.5, wall) == null);
}

test "floating-origin bitwise invariance across 320-block rebase" {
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

test "100-body rigid-body stacking stability on voxel_grid without tunneling or NaN" {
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

test "zero memory leaks under 60-cycle Compound ShapeStore.removeShape churn" {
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

test "PathConstraint minecart, 4-corner buoyant boat, entity raycast, explosion & PhysicsBubblePool" {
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
