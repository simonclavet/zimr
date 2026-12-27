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
const expectError = std.testing.expectError;
const zm = @import("zm");
const cubyz_opts = @import("cubyz_opts");
const phys = if (cubyz_opts.enable_client) @import("zimr").zimrphysics else @import("zimrphysics");
const voxel = @import("voxel.zig");
const items = @import("items.zig");
const world_sim = @import("world_sim.zig");
const meshing = @import("meshing.zig");
const entities_fx = @import("entities_fx.zig");
const landmarks = @import("landmarks.zig");
const stream_chute = @import("stream_chute.zig");
const water_surface = @import("water_surface.zig");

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
const _i32 = zm._i32;
const asinRad = zm.asinRad;
const atan2Rad = zm.atan2Rad;
const atanRad = zm.atanRad;
const clamp = zm.clamp;
const cosRad = zm.cosRad;
const dot3 = zm.dot3;
const exp = zm.exp;
const length3 = zm.length3;
const pi = zm.pi;
const qmul = zm.qmul;
const quatFromAxisAngle = zm.quatFromAxisAngle;
const rotate = zm.rotate;
const slerp = zm.slerp;
const splat = zm.splat;
const splat3 = zm.splat3;
const sqrt = zm.sqrt;
const tanRad = zm.tanRad;
const vec = zm.vec;
const blocks_per_m = voxel.blocks_per_m;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

/// The player's capsule, and how far from the floating origin the player may go before it moves along. All in meters.
/// The body is just under five blocks tall and one block wide (`voxel.block_m`): 1.62 m and 0.28 m, and the skin of
/// `character_padding` that it keeps from all it touches adds 0.04 m to both. So it walks between two trunks that
/// stand one block apart, and under branches that begin five blocks up.
pub const player_radius: f32 = 0.14;
pub const player_stand_half_height: f32 = 0.67; // total height = 2*(0.67 + 0.14) = 1.62 m
pub const player_eye_offset_z: f32 = 0.69; // relative to capsule center (1.50 m above feet)
/// The air that stays between the body and all it touches, in meters: what `CharacterVirtual` starts with.
const player_skin_m: f32 = 0.02;
comptime {
    const middle_m: f32 = player_stand_half_height + player_radius + player_skin_m;
    if (@abs(entities_fx.player_middle_m - middle_m) > 1.0e-6) {
        @compileError("entities_fx.player_middle_m does not fit the player's capsule any more");
    }
}
/// The world's picture begins this far before the eye: the camera shows nothing nearer (`WorldRenderer.renderWorld`).
/// The eye comes as near to a trunk as `player_radius`, and the corners of a wide view lie three times as far from it
/// as the middle: at 0.1 m they cut the trunk open.
pub const camera_near_m: f32 = 0.05;
/// How much of the body must be under water for the water to carry all of it. The head and the shoulders stay out, and
/// the eye half a metre above the surface. When it took the whole body, the eye floated so low that the camera cut the
/// surface away: it was missing from the lower half of the view, or from all of it.
const floating_fraction: f32 = 0.75;
pub const player_crouch_eye_drop: f32 = 0.28;
/// How high a step the legs take without a jump: one block, and not two.
pub const player_step_height: f32 = 0.45;
/// The steepest ground the feet stand on, in radians: 37 degrees. The capsule's round end lies on a block's edge as on
/// a slope. On a steeper edge the walker takes it as a step, and goes on as fast as before; were 50 degrees allowed,
/// each step would all but stop the walker for a moment.
const player_steepest_slope: f32 = 0.646;
/// How far ahead the legs look for the flat top of a step.
const player_step_look: f32 = 0.2;
/// So long after the feet left the ground a jump is still taken, in seconds. On the way down small steps they leave it
/// for a moment at each.
const player_late_jump_s: f32 = 0.1;
/// Flat-ground player locomotion speeds in meters per second (walk and run reduced 30% from 5.4 / 8.8 m/s).
pub const player_walk_speed_mps: f32 = 3.78;
pub const player_run_speed_mps: f32 = 6.16;
pub const player_crouch_speed_mps: f32 = 2.8;
/// Initial upward speed of a jump, in meters per second (~1.92 m apex under `gravity_z`).
pub const player_jump_vel_z: f32 = 9.6;
/// Spatial averaging length (meters) for tracking uphill grade across discrete 33 cm voxel steps.
const uphill_grade_window_m: f32 = 1.4;
/// How strongly uphill grade (`rise / run`) slows grounded horizontal speed: `1 / (1 + drag * grade)`.
const uphill_grade_drag: f32 = 0.75;
/// Floor for the uphill speed multiplier so steep 45-degree slopes stay steady without stalling.
const uphill_min_speed_scale: f32 = 0.45;
/// Time constant (seconds) for uphill grade decay while standing still.
const uphill_idle_decay_s: f32 = 0.5;
/// Maximum horizontal speed fraction while jumping or airborne (relative to flat walk/run speed),
/// below steep-slope walking speed so bunny-hopping uphill is slower than walking or running.
pub const jump_horiz_speed_scale: f32 = 0.52;
/// Horizontal velocity fraction kept on touchdown after a jump or real fall.
const landing_horiz_keep: f32 = 0.50;
/// Starting grounded speed multiplier right on touchdown, ramping back to 1.0 over `landing_slow_duration_s`.
const landing_min_speed_scale: f32 = 0.50;
/// Seconds of horizontal speed recovery after landing from a jump or real fall.
const landing_slow_duration_s: f32 = 0.35;
/// Minimum airtime (seconds) for an un-jumped drop to count as a landing rather than a 1-block step-down.
const landing_fall_min_air_s: f32 = 0.16;
pub const gravity_z: f32 = -24.0;
pub const floating_origin_threshold: f32 = 256.0;
/// The floating origin lies on the corner of a chunk and moves by whole chunks: as many meters as a chunk has blocks to
/// a side are `voxel.blocks_per_m` chunks.
pub const origin_step_m: i32 = voxel.chunk_size;

/// Broadphase query category bits so `pickTargetBlock` only hits static voxel terrain while
/// `pickDynamicEntity` only hits dynamic rigid bodies.
pub const collision_layer_voxel: u32 = 1 << 0;
pub const collision_layer_dynamic: u32 = 1 << 1;

/// Per-class dynamic body caps enforced by `enforceClassCap` so rapid crate throwing or mining
/// bursts keep physics frame times predictable on both desktop and WebGPU.
pub const max_physics_drops: usize = 48;
pub const max_physics_crates: usize = 36;
pub const max_physics_compounds: usize = 12;

/// Half the side of a dug block that lies about, in meters: it has to find room in the hole that one block leaves.
pub const drop_half_extent: f32 = 0.11;

/// Unit identity quaternion `(x, y, z, w) = (0, 0, 0, 1)`.
pub const quat_identity: Quat = .{ 0.0, 0.0, 0.0, 1.0 };

/// How far from the eye the hands take, light and lay hold of things, in metres.
pub const hands_reach: f32 = 3.4;

/// How far from the eye a stroke reaches, in meters.
pub const stroke_reach: f32 = 6.5;

/// The `mask` of a body that touches all others, and of one that touches none.
const touches_all: u32 = 0xFFFF_FFFF;
const touches_nothing: u32 = 0;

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
    /// Load speed multiplier from `thing_kinds.speedShare(carried_kg)` (`1.0` when unencumbered).
    speed_scale: f32 = 1.0,
    jump_held: bool = false,
    jump_pressed: bool = false,
    sprint_held: bool = false,
    crouch_held: bool = false,
    fly_up_held: bool = false,
    fly_down_held: bool = false,
    toggle_fly_pressed: bool = false,
};

/// The block the eye looks at (`VoxelPhysicsWorld.pickTargetBlock`), and the one before the side it sees.
/// Consumed by `ClientApp.stepPlayerAndWorldInteractions` (`cubyz.zig`) for breaking/placing blocks
/// and by `WorldRenderer.renderWorld` (`renderer.zig`) to draw the translucent selection outline.
pub const BlockRayTarget = struct {
    hit_block: [3]i32,
    place_block: [3]i32,
    normal: [3]i32,
    distance: f32,

    fn seenOn(hit_block: [3]i32, normal: [3]i32, distance: f32) BlockRayTarget {
        return .{
            .hit_block = hit_block,
            .place_block = .{ hit_block[0] + normal[0], hit_block[1] + normal[1], hit_block[2] + normal[2] },
            .normal = normal,
            .distance = distance,
        };
    }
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
    thing,

    /// True for any of the three physical firewood classes (kindling twig, medium branch, thick log).
    pub fn isFirewood(self: DynamicBodyKind) bool {
        return self == .firewood_twig or self == .firewood_branch or self == .firewood_log;
    }

    /// Small enough to be picked up by hand: firewood, food, a hearth stone, or any unified Thing.
    pub fn fitsInHand(self: DynamicBodyKind) bool {
        return self.isFirewood() or self == .cooking_food or self == .hearth_stone or self == .thing;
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
    /// Minimum age before magnetic pickup pulls an `.item_drop` into the backpack.
    pickup_delay_sec: f32 = 0.55,
    /// True when tossed out of the backpack: stays resting ahead until walked over after `pickup_delay_sec`.
    dropped_by_player: bool = false,
    /// Forged tool carried by an `.item_drop` so durability survives dropping and picking back up.
    dropped_tool: ?items.ProceduralTool = null,
    /// Optional RGB override for non-block `.item_drop` parcels tossed out of the backpack.
    drop_tint: ?[3]f32 = null,
    /// Non-zero network ID shared across P2P peers for player-dropped stones and item stacks.
    net_id: u32 = 0,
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

/// WHAT KEEPS THE VIEW CALM while the feet go up and down the cubes, a third of a meter at a time. The eye follows the
/// body like a weight on a damped spring: a step taken on the ground is first kept from the eye whole, and given to it
/// over the next tenths of a second, on the way down as on the way up. So a stair is a slope to the eye.
pub const EyeSpring = struct {
    /// How far above its place the eye is, in meters: below it, and so negative, after a step up.
    offset_z: f32 = 0.0,
    velocity_z: f32 = 0.0,
    /// The part of `offset_z` that the spring has not felt yet: most of a step that was taken just now.
    unfelt_z: f32 = 0.0,

    /// How fast the eye comes back to its place, in radians a second: of a single step nine tenths are done after half
    /// a second, and in a walk up a slope of small steps three centimeters of each are still felt.
    const rate: f32 = 8.0;
    /// This far from its place it comes back twice as fast, and faster still beyond: a run up a steep hill leaves the
    /// eye three quarters of a meter behind, and not more. One step alone stays under it.
    const far_m: f32 = 0.4;
    /// A step reaches the spring bit by bit, over about so many seconds. Without this the spring, stiff as it is in a
    /// run down a steep hill, would jerk at the eye with every step.
    const feels_for_s: f32 = 0.02;

    /// Keeps a step of the body from the eye, for now.
    pub fn absorb(self: *EyeSpring, step_delta_z: f32) void {
        self.offset_z -= step_delta_z;
        self.unfelt_z -= step_delta_z;
    }

    /// Puts the eye `offset_z` above its place and lets it rest there.
    pub fn holdAt(self: *EyeSpring, offset_z: f32) void {
        self.* = .{ .offset_z = offset_z };
    }

    /// Lets the eye come back for `delta_seconds`.
    pub fn update(self: *EyeSpring, delta_seconds: f32) void {
        self.unfelt_z *= exp(-delta_seconds / feels_for_s);
        const felt_z: f32 = self.offset_z - self.unfelt_z;
        const away: f32 = felt_z / far_m;
        const stiffened: f32 = rate * (1.0 + away * away);
        // How a critically damped spring moves, exact for any length of time.
        const pull: f32 = self.velocity_z + stiffened * felt_z;
        const fade: f32 = exp(-stiffened * delta_seconds);
        self.offset_z = (felt_z + pull * delta_seconds) * fade + self.unfelt_z;
        self.velocity_z = (self.velocity_z - stiffened * pull * delta_seconds) * fade;
        const is_settled: bool = @abs(self.offset_z) < 1.0e-4 and @abs(self.velocity_z) < 1.0e-4;
        if (is_settled) {
            self.* = .{};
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

/// Whether the feet, the hands and every other body meet the whole cube of `block`. Such a block seals each side that
/// it shares with another one: nothing catches on the seams of a floor or a wall made of them. The ground can be
/// carved (`.stairs`), and is whole as long as nobody has.
fn isFullSolidCubeBlock(block_registry: *const voxel.BlockRegistry, block: voxel.Block) bool {
    if (block.isAir()) {
        return false;
    }
    const spec: voxel.BlockSpec = block_registry.blockSpec(block.typ);
    const is_carved: bool = spec.rotation_kind == .stairs and @as(u8, @truncate(block.data)) != 0;
    return spec.collides and !spec.is_fluid and spec.rotation_kind != .fence and !is_carved;
}

/// Quick fluid lookup called by `stepBoatBuoyancy` to probe each submerged hull corner.
fn isBlockFluidAt(
    world: *const world_sim.ServerWorld,
    world_x: i32,
    world_y: i32,
    world_z: i32,
) bool {
    const block: voxel.Block = world.getLoadedBlock(world_x, world_y, world_z) orelse return false;
    return !block.isAir() and world.block_registry.blockSpec(block.typ).is_fluid;
}

/// Whether a body bumps into the block there. Land that is not loaded counts as solid.
fn isBlockSolidAt(
    world: *const world_sim.ServerWorld,
    world_x: i32,
    world_y: i32,
    world_z: i32,
) bool {
    const block: voxel.Block = world.getLoadedBlock(world_x, world_y, world_z) orelse return true;
    if (block.isAir()) {
        return false;
    }
    const spec: voxel.BlockSpec = world.block_registry.blockSpec(block.typ);
    return spec.collides and !spec.is_fluid;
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

/// Emit one or more `phys.VoxelColliderBox` entries, in meters, for the solid voxel at `(cell_x, cell_y, cell_z)`,
/// which counts blocks from the floating origin.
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
    // Convert Cubyz's friction scale (20.0 default) into Jolt's 0..2 range.
    const phys_friction: f32 = clamp(spec.friction * 0.035, 0.04, 1.8);
    const phys_restitution: f32 = clamp(spec.bounciness, 0.0, 0.95);

    // Full cube fast path (99% of terrain voxels); carved blocks and fences emit their exact greedy-merged boxes with
    // all faces active.
    if (isFullSolidCubeBlock(block_registry, block)) {
        if (io_count.* >= out_boxes.len) {
            return;
        }
        // Two blocks that touch give their common side the same number, for each counts it from the same whole one.
        out_boxes[io_count.*] = .{
            .min = .{ _f32(cell_x) / blocks_per_m, _f32(cell_y) / blocks_per_m, _f32(cell_z) / blocks_per_m },
            .max = .{
                _f32(cell_x + 1) / blocks_per_m,
                _f32(cell_y + 1) / blocks_per_m,
                _f32(cell_z + 1) / blocks_per_m,
            },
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
            .min = .{
                (_f32(cell_x) + sub_box.min[0]) / blocks_per_m,
                (_f32(cell_y) + sub_box.min[1]) / blocks_per_m,
                (_f32(cell_z) + sub_box.min[2]) / blocks_per_m,
            },
            .max = .{
                (_f32(cell_x) + sub_box.max[0]) / blocks_per_m,
                (_f32(cell_y) + sub_box.max[1]) / blocks_per_m,
                (_f32(cell_z) + sub_box.max[2]) / blocks_per_m,
            },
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
    // The floating origin in blocks: a cell is a block, counted from there.
    const origin: [3]i32 = .{
        query_ctx.floating_origin[0] * blocks_per_m,
        query_ctx.floating_origin[1] * blocks_per_m,
        query_ctx.floating_origin[2] * blocks_per_m,
    };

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
            const has_no_body: bool = !uniform_spec.collides or uniform_spec.is_fluid;
            // Uniform solid full-cube chunk has all 6 neighbors identical -> zero exposed faces.
            if (has_no_body or isFullSolidCubeBlock(block_registry, uniform_block)) {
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
        const block: [3]i32 = voxel.blockAtLocal(floating_origin, .{
            corner_local_pos[0],
            corner_local_pos[1],
            corner_local_pos[2],
        });

        // Find the top of the contiguous fluid column when this hull corner is submerged.
        if (!isBlockFluidAt(world, block[0], block[1], block[2])) {
            continue;
        }
        const highest_looked_at: i32 = block[2] + 3 * blocks_per_m;
        var above_water: [3]i32 = .{ block[0], block[1], block[2] + 1 };
        while (above_water[2] <= highest_looked_at and
            isBlockFluidAt(world, above_water[0], above_water[1], above_water[2]))
        {
            above_water[2] += 1;
        }
        const surface_local_z: f32 = voxel.localCornerOf(floating_origin, above_water)[2];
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

/// Apply unified `stream_chute.WaterSample` buoyancy, downstream rapids current, and turbulence torque to
/// dynamic bodies inside an active waterfall or rocky stream (Decision 4 = C & future canoe seam).
/// Wood (twigs, branches, logs, crates, boats) floats buoyantly down the falls and rapids into the lake;
/// heavy stones sink and tumble gently along the pebble bed.
fn stepStreamBodyFlow(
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
    const world_pos: Vec3 = .{
        @floatCast(_f64(floating_origin[0]) + _f64(body.com_pos[0])),
        @floatCast(_f64(floating_origin[1]) + _f64(body.com_pos[1])),
        @floatCast(_f64(floating_origin[2]) + _f64(body.com_pos[2])),
    };
    const flow: stream_chute.WaterSample = world.terrain_generator.streamFlowAt(world_pos);
    if (!flow.wet) {
        return;
    }

    const body_mass: f32 = phys_world.mass_props[body_index].mass;
    const motion: *phys.Motion = &phys_world.motion[body_index];
    const is_buoyant: bool = switch (entry.kind) {
        .firewood_twig, .firewood_branch, .firewood_log, .boat, .crate, .cooking_food, .item_drop => true,
        else => false,
    };

    const rel_vx: f32 = flow.velocity[0] - motion.lin_vel[0];
    const rel_vy: f32 = flow.velocity[1] - motion.lin_vel[1];
    const rel_vz: f32 = flow.velocity[2] - motion.lin_vel[2];

    if (is_buoyant) {
        // Two-point (bow/stern) buoyancy for elongated logs & boats so they align and pitch over rapids!
        const long_half: f32 = @max(entry.half_extent[0], entry.half_extent[1]) * 0.72;
        const axis_local: Vec = if (entry.half_extent[0] >= entry.half_extent[1])
            vec(long_half, 0.0, 0.0)
        else
            vec(0.0, long_half, 0.0);
        const offsets = [2]Vec{ axis_local, vec(-axis_local[0], -axis_local[1], 0.0) };
        const half_buoy: f32 = body_mass * (-gravity_z) * 0.88;
        for (offsets) |off| {
            const pt_local: Vec = body.com_pos + rotate(body.rot, off);
            const pt_world: Vec3 = .{
                @floatCast(_f64(floating_origin[0]) + _f64(pt_local[0])),
                @floatCast(_f64(floating_origin[1]) + _f64(pt_local[1])),
                @floatCast(_f64(floating_origin[2]) + _f64(pt_local[2])),
            };
            const pt_flow: stream_chute.WaterSample = world.terrain_generator.streamFlowAt(pt_world);
            if (!pt_flow.wet) {
                continue;
            }
            const sub_m: f32 = pt_flow.surface_z - pt_world[2];
            const sub_ratio: f32 = clamp(sub_m / @max(entry.half_extent[2] * 1.6, 0.22), 0.0, 1.0);
            if (sub_ratio <= 0.0) {
                continue;
            }
            const pt_vel: Vec = phys_world.getPointVelocity(body_index, pt_local);
            const drag_scale: f32 = body_mass * (1.85 + 1.15 * pt_flow.turbulence) * sub_ratio;
            const force: Vec = vec(
                (pt_flow.velocity[0] - pt_vel[0]) * drag_scale,
                (pt_flow.velocity[1] - pt_vel[1]) * drag_scale,
                half_buoy * sub_ratio + (pt_flow.velocity[2] - pt_vel[2]) * body_mass * 1.6 * sub_ratio,
            );
            // lint:off catch-suppression: dynamic water impulse degrades gracefully under OOM
            phys_world.addForceAtPosition(allocator, body_index, force, pt_local) catch {};
        }
        const ang_damp: f32 = clamp(1.0 - delta_seconds * 2.6, 0.25, 1.0);
        motion.ang_vel *= splat(ang_damp);
    } else {
        // Heavy stones & boulders sink to the pebble bed and roll gently with strong rapids.
        const stone_drag: f32 = body_mass * 0.55 * (0.4 + 0.6 * flow.turbulence);
        const stone_force: Vec = vec(rel_vx * stone_drag, rel_vy * stone_drag, rel_vz * body_mass * 0.15);
        // lint:off catch-suppression: dynamic water impulse degrades gracefully under OOM
        phys_world.addForceAtPosition(allocator, body_index, stone_force, body.com_pos) catch {};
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

    /// The place all `f32` physics coordinates count from, in whole meters: a multiple of `origin_step_m`, the corner
    /// of a chunk.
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
    /// How long ago the feet last stood on the ground, in seconds.
    off_ground_s: f32 = 0.0,
    /// Smoothed uphill climb grade (`rise / run`, >= 0) integrated across grounded voxel steps.
    uphill_grade: f32 = 0.0,
    /// Remaining seconds of post-landing horizontal recovery slowdown.
    landing_slow_s: f32 = 0.0,
    /// Elapsed airborne seconds outside water and bank climbs (drives fall-landing detection).
    fall_air_s: f32 = 0.0,
    /// True from jump takeoff until the feet land back on solid ground (or enter water/fly).
    jumped_this_air: bool = false,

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
        const origin_x: i32 = @divFloor(spawn_x_i32, origin_step_m) * origin_step_m;
        const origin_y: i32 = @divFloor(spawn_y_i32, origin_step_m) * origin_step_m;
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
            .cell_size = voxel.block_m,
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
            .box = .{
                .half_extent = vec(drop_half_extent, drop_half_extent, drop_half_extent),
                .convex_radius = 0.02,
            },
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
            .max_slope_cos = cosRad(player_steepest_slope),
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

    /// Assign a P2P-replicated network ID onto an existing dynamic body.
    pub fn setBodyNetId(self: *VoxelPhysicsWorld, entity_id: u32, net_id: u32) void {
        for (self.dynamic_bodies.items) |*entry| {
            if (entry.entity_id == entity_id) {
                entry.net_id = net_id;
                return;
            }
        }
    }

    /// True if any dynamic body already holds the given P2P `net_id`.
    pub fn hasBodyWithNetId(self: *const VoxelPhysicsWorld, net_id: u32) bool {
        if (net_id == 0) {
            return false;
        }
        for (self.dynamic_bodies.items) |entry| {
            if (entry.net_id == net_id) {
                return true;
            }
        }
        return false;
    }

    /// Remove dynamic body `entity_id` and return its P2P `net_id` (or 0 if local-only/absent).
    pub fn removeDynamicBodyByIdWithNetId(self: *VoxelPhysicsWorld, entity_id: u32) u32 {
        for (self.dynamic_bodies.items, 0..) |entry, slot_index| {
            if (entry.entity_id == entity_id) {
                const net_id: u32 = entry.net_id;
                self.removeDynamicBodyAt(slot_index);
                return net_id;
            }
        }
        return 0;
    }

    /// Remove the dynamic body tagged with P2P `net_id` when another peer picks it up.
    pub fn removeDynamicBodyByNetId(self: *VoxelPhysicsWorld, net_id: u32) bool {
        if (net_id == 0) {
            return false;
        }
        for (self.dynamic_bodies.items, 0..) |entry, slot_index| {
            if (entry.net_id == net_id) {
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

    /// Wakes every loose body that lies in the blocks of `box` or beside them: what held it up may be gone, or a block
    /// may be where it lies. Called by `ClientApp.applyEdit` (`cubyz.zig`) after each change of the land.
    pub fn wakeBodiesAt(self: *VoxelPhysicsWorld, box: voxel.BlockBox) !void {
        const beside_m: Vec3 = splat3(0.1);
        const low: Vec3 = voxel.localCornerOf(self.floating_origin, box.low) - beside_m;
        const high: Vec3 = voxel.localCornerOf(self.floating_origin, .{
            box.high[0] + 1,
            box.high[1] + 1,
            box.high[2] + 1,
        }) + beside_m;
        for (self.dynamic_bodies.items) |entry| {
            const body_index: phys.BodyIndex = entry.handle.index();
            const body: *const phys.Body = &self.phys_world.bodies.data[body_index];
            if (!body.in_broadphase or !body.asleep) {
                continue;
            }
            const body_low: Vec3 = .{ body.bounds.min[0], body.bounds.min[1], body.bounds.min[2] };
            const body_high: Vec3 = .{ body.bounds.max[0], body.bounds.max[1], body.bounds.max[2] };
            if (@reduce(.And, body_high > low) and @reduce(.And, body_low < high)) {
                try self.phys_world.wakeBody(self.allocator, body_index);
            }
        }
    }

    /// Whether the land around a place, in meters, is there in full detail. A body would fall through where it is yet
    /// to come, or has gone already.
    pub fn isLandThere(self: *const VoxelPhysicsWorld, place_m: [3]f64) bool {
        // Nothing here is longer.
        const reach_m: f64 = 0.7;
        for ([_][2]f64{ .{ -1.0, -1.0 }, .{ -1.0, 1.0 }, .{ 1.0, -1.0 }, .{ 1.0, 1.0 } }) |aside| {
            const block: [3]i32 = voxel.blockAt(.{
                place_m[0] + aside[0] * reach_m,
                place_m[1] + aside[1] * reach_m,
                place_m[2],
            });
            if (!self.query_ctx.world.isKnown(block)) {
                return false;
            }
        }
        return true;
    }

    /// Holds every body in its place whose land is not there, and lets it go when the land has come back.
    fn holdBodiesWithoutLand(self: *VoxelPhysicsWorld) !void {
        for (self.dynamic_bodies.items) |entry| {
            const body_index: phys.BodyIndex = entry.handle.index();
            const body: *const phys.Body = &self.phys_world.bodies.data[body_index];
            const is_held: bool = body.motion_type == .static;
            if (!body.in_broadphase or (body.asleep and !is_held)) {
                continue;
            }
            const is_land_there: bool = self.isLandThere(.{
                _f64(self.floating_origin[0]) + _f64(body.com_pos[0]),
                _f64(self.floating_origin[1]) + _f64(body.com_pos[1]),
                _f64(self.floating_origin[2]) + _f64(body.com_pos[2]),
            });
            if (is_land_there == is_held) {
                const motion: phys.MotionType = if (is_land_there) .dynamic else .static;
                try self.phys_world.setMotionType(self.allocator, body_index, motion, true);
            }
        }
    }

    /// The height that brings a body to the open which is caught in the ground: its middle, at `middle_m`, lies in a
    /// whole cube, where no side is open that could push it out. It comes out on top, or underneath where that is
    /// nearer, as under the roof of a cave. Null for a body that is in the open already.
    fn heightInTheOpen(
        self: *const VoxelPhysicsWorld,
        middle_m: [3]f64,
        half_height_m: f32,
    ) ?f64 {
        const world: *const world_sim.ServerWorld = self.query_ctx.world;
        const caught: [3]i32 = voxel.blockAt(middle_m);
        const around: voxel.Block = world.getLoadedBlock(caught[0], caught[1], caught[2]) orelse return null;
        if (!isFullSolidCubeBlock(world.block_registry, around)) {
            return null;
        }
        // Higher than any mountain.
        const most_blocks: i32 = 1024;
        var aside: i32 = 1;
        while (aside < most_blocks) : (aside += 1) {
            const above: ?voxel.Block = world.getLoadedBlock(caught[0], caught[1], caught[2] + aside);
            if (above == null or !isFullSolidCubeBlock(world.block_registry, above.?)) {
                return voxel.heightOf(caught[2] + aside) + half_height_m;
            }
            // Under the world there is nothing, and no way back.
            const below: voxel.Block =
                world.getLoadedBlock(caught[0], caught[1], caught[2] - aside) orelse continue;
            if (!isFullSolidCubeBlock(world.block_registry, below)) {
                return voxel.heightOf(caught[2] - aside + 1) - half_height_m;
            }
        }
        return null;
    }

    /// Brings every loose body back to the open that is caught in the ground, as a stone is when somebody sets a block
    /// down where it lies.
    fn freeCaughtBodies(self: *VoxelPhysicsWorld) !void {
        for (self.dynamic_bodies.items) |entry| {
            const body_index: phys.BodyIndex = entry.handle.index();
            const body: *const phys.Body = &self.phys_world.bodies.data[body_index];
            // The middle of a body of several parts may lie between them.
            const has_parts: bool = entry.kind == .collapsing_compound;
            const flies: bool = body.mask == touches_nothing;
            if (!body.in_broadphase or body.asleep or body.motion_type == .static or has_parts or flies) {
                continue;
            }
            const middle_z_m: f64 = _f64(self.floating_origin[2]) + _f64(body.com_pos[2]);
            const free_z_m: f64 = self.heightInTheOpen(.{
                _f64(self.floating_origin[0]) + _f64(body.com_pos[0]),
                _f64(self.floating_origin[1]) + _f64(body.com_pos[1]),
                middle_z_m,
            }, @min(entry.half_extent[0], entry.half_extent[1], entry.half_extent[2])) orelse continue;
            const place: Vec = body.com_pos + vec(0.0, 0.0, @floatCast(free_z_m - middle_z_m));
            self.phys_world.motion[body_index].lin_vel = splat(0.0);
            try self.phys_world.setTransform(self.allocator, body_index, place, body.rot);
        }
    }

    /// Whether a loose body has come to rest, on land that is there.
    pub fn liesStill(self: *const VoxelPhysicsWorld, entity_id: u32) bool {
        const pose: DynamicBodyPose = self.findDynamicBodyPose(entity_id) orelse return false;
        return pose.asleep and self.phys_world.bodies.data[pose.body_index].motion_type != .static;
    }

    /// Puts a loose body at `place_m`, turned by `rot` and at rest, unless both of its ends are within `near_m` of
    /// there already. Called where another game knows better where it lies (`BackcountryState.followHost`).
    pub fn putBodyAt(
        self: *VoxelPhysicsWorld,
        entity_id: u32,
        place_m: [3]f64,
        rot: Quat,
        near_m: f32,
    ) void {
        const place: Vec = self.worldToLocal(place_m);
        for (self.dynamic_bodies.items) |entry| {
            const body_index: phys.BodyIndex = entry.handle.index();
            const body: *const phys.Body = &self.phys_world.bodies.data[body_index];
            if (entry.entity_id != entity_id or !body.in_broadphase) {
                continue;
            }
            const half_length: Vec = vec(entry.half_extent[0], 0.0, 0.0);
            var farthest_m: f32 = 0.0;
            for ([_]f32{ -1.0, 1.0 }) |end| {
                const is_at: Vec = body.com_pos + rotate(body.rot, half_length * splat(end));
                const goes_to: Vec = place + rotate(rot, half_length * splat(end));
                farthest_m = @max(farthest_m, length3(goes_to - is_at));
            }
            if (farthest_m <= near_m) {
                return;
            }
            self.phys_world.motion[body_index].lin_vel = splat(0.0);
            self.phys_world.motion[body_index].ang_vel = splat(0.0);
            self.phys_world.setTransform(self.allocator, body_index, place, rot) catch |err| {
                std.log.warn("cubyz body stays where it is: {s}", .{@errorName(err)});
            };
            return;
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

    pub const CollectDropOutcome = enum { missing, inventory_full, collected };

    /// Look up a live `DynamicBodyEntry` by `entity_id` (read-only).
    pub fn findDynamicBodyEntry(self: *const VoxelPhysicsWorld, entity_id: u32) ?*const DynamicBodyEntry {
        for (self.dynamic_bodies.items) |*entry| {
            if (entry.entity_id == entity_id) {
                return entry;
            }
        }
        return null;
    }

    /// Look up a live `DynamicBodyEntry` by `entity_id` (mutable, e.g. to update tool durability).
    pub fn findDynamicBodyEntryMut(self: *VoxelPhysicsWorld, entity_id: u32) ?*DynamicBodyEntry {
        for (self.dynamic_bodies.items) |*entry| {
            if (entry.entity_id == entity_id) {
                return entry;
            }
        }
        return null;
    }

    /// Wake and launch a dynamic body with explicit linear and angular velocities (charged throw).
    pub fn launchDynamicBody(
        self: *VoxelPhysicsWorld,
        entity_id: u32,
        lin_vel: [3]f32,
        ang_vel: [3]f32,
    ) !bool {
        const pose: DynamicBodyPose = self.findDynamicBodyPose(entity_id) orelse return false;
        try self.phys_world.wakeBody(self.allocator, pose.body_index);
        self.phys_world.motion[pose.body_index].lin_vel = vec(lin_vel[0], lin_vel[1], lin_vel[2]);
        self.phys_world.motion[pose.body_index].ang_vel = vec(ang_vel[0], ang_vel[1], ang_vel[2]);
        return true;
    }

    /// Clamp a released dynamic body's linear speed so gentle lay-down sets it cleanly instead of
    /// flinging it across the clearing.
    pub fn dampDynamicBody(
        self: *VoxelPhysicsWorld,
        entity_id: u32,
        max_speed_mps: f32,
    ) void {
        const pose: DynamicBodyPose = self.findDynamicBodyPose(entity_id) orelse return;
        const lv: Vec = self.phys_world.motion[pose.body_index].lin_vel;
        const speed: f32 = length3(lv);
        if (speed > max_speed_mps and speed > 1e-5) {
            self.phys_world.motion[pose.body_index].lin_vel = lv * splat(max_speed_mps / speed);
        }
        self.phys_world.motion[pose.body_index].ang_vel *= splat(0.35);
    }

    /// Explicitly stow a targeted or hand-held `.item_drop` (preserving forged tool durability)
    /// into `player_inventory`, returning its P2P `net_id` when fully collected.
    pub fn collectDynamicDropByEntityId(
        self: *VoxelPhysicsWorld,
        entity_id: u32,
        items_registry: *const items.ItemRegistry,
        player_inventory: *items.Inventory,
        out_net_id: *u32,
    ) CollectDropOutcome {
        out_net_id.* = 0;
        for (self.dynamic_bodies.items, 0..) |*entry, idx| {
            if (entry.entity_id != entity_id or entry.kind != .item_drop) {
                continue;
            }
            const stack: items.ItemStack = if (entry.dropped_tool) |tool|
                items.ItemStack.fromTool(tool)
            else
                items.ItemStack.fromBaseItem(entry.item_id, entry.stack_count);
            if (stack.isEmpty()) {
                const net_id: u32 = entry.net_id;
                self.removeDynamicBodyAt(idx);
                out_net_id.* = net_id;
                return .collected;
            }
            const remaining: u16 = player_inventory.insertStack(items_registry, stack);
            if (remaining >= stack.count) {
                return .inventory_full;
            }
            entry.stack_count = remaining;
            if (remaining == 0) {
                const net_id: u32 = entry.net_id;
                self.removeDynamicBodyAt(idx);
                out_net_id.* = net_id;
            }
            return .collected;
        }
        return .missing;
    }

    /// Steer an active dynamic rigid body toward `target_world_pos` with bounded velocity (person's
    /// strength, never teleporting through walls or trunks). Returns the current distance in meters
    /// to `target_world_pos`, or `null` if `entity_id` is not active. Called by `building.Hold.step`
    /// inside the 60 Hz physics fixed step.
    pub fn steerDynamicBodyToward(
        self: *VoxelPhysicsWorld,
        entity_id: u32,
        target_world_pos: [3]f64,
        gain_per_sec: f32,
        max_speed_mps: f32,
    ) !?f32 {
        const pose: DynamicBodyPose = self.findDynamicBodyPose(entity_id) orelse return null;
        try self.phys_world.wakeBody(self.allocator, pose.body_index);
        const dx: f32 = _f32(target_world_pos[0] - pose.world_pos[0]);
        const dy: f32 = _f32(target_world_pos[1] - pose.world_pos[1]);
        const dz: f32 = _f32(target_world_pos[2] - pose.world_pos[2]);
        const dist: f32 = @sqrt(dx * dx + dy * dy + dz * dz);
        var vx: f32 = dx * gain_per_sec;
        var vy: f32 = dy * gain_per_sec;
        // Compensate one 60 Hz step of `gravity_z = -24.0 m/s^2` so carried things do not sag.
        var vz: f32 = dz * gain_per_sec + (-gravity_z / 60.0);
        const speed: f32 = @sqrt(vx * vx + vy * vy + vz * vz);
        if (speed > max_speed_mps and speed > 1e-5) {
            const scale: f32 = max_speed_mps / speed;
            vx *= scale;
            vy *= scale;
            vz *= scale;
        }
        self.phys_world.motion[pose.body_index].lin_vel = vec(vx, vy, vz);
        self.phys_world.motion[pose.body_index].ang_vel *= @splat(0.80);
        return dist;
    }

    /// Lead a remote-owned dynamic body smoothly toward `(target_world_pos, target_rot)` within
    /// roughly a tenth of a second (used by `together.zig` for P2P co-op things whose `mover` is
    /// another hiker). Snaps cleanly if > 4 m out of sync; otherwise blends velocity and rotation.
    pub fn leadDynamicBodyToward(
        self: *VoxelPhysicsWorld,
        entity_id: u32,
        target_world_pos: [3]f64,
        target_rot: Quat,
        dt_sec: f32,
    ) !bool {
        const pose: DynamicBodyPose = self.findDynamicBodyPose(entity_id) orelse return false;
        const dist: f32 = (try self.steerDynamicBodyToward(
            entity_id,
            target_world_pos,
            10.0,
            14.0,
        )) orelse return false;
        const body: *phys.Body = &self.phys_world.bodies.data[pose.body_index];
        if (dist > 4.0) {
            body.com_pos = self.worldToLocal(target_world_pos);
            body.rot = target_rot;
            self.phys_world.motion[pose.body_index].lin_vel = vec(0.0, 0.0, 0.0);
            self.phys_world.motion[pose.body_index].ang_vel = vec(0.0, 0.0, 0.0);
        } else {
            const blend: f32 = clamp(dt_sec * 10.0, 0.0, 1.0);
            body.rot = slerp(pose.rot, target_rot, blend);
        }
        return true;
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

    /// Spawn a dynamic rigid body for one loose `Thing` (`things.zig`), owning a dedicated box
    /// shape recycled automatically on `removeDynamicBodyByEntityId`. Registered in
    /// `self.dynamic_bodies` so `wakeBodiesAt`, `holdBodiesWithoutLand`, `freeCaughtBodies`, and
    /// floating-origin rebase all keep it grounded and stable.
    pub fn spawnThingBody(
        self: *VoxelPhysicsWorld,
        world_pos: [3]f64,
        rot: Quat,
        initial_vel: [3]f32,
        half_extent: [3]f32,
        mass_kg: f32,
        block_type: u16,
        thing_kind_raw: u16,
    ) !u32 {
        const shape_id: phys.ShapeId = try self.phys_world.shapes.add(self.allocator, .{
            .box = .{
                .half_extent = vec(half_extent[0], half_extent[1], half_extent[2]),
                .convex_radius = 0.015,
            },
        });
        errdefer self.phys_world.shapes.removeShape(self.allocator, shape_id);

        const entity_id: u32 = self.next_entity_id;
        self.next_entity_id += 1;

        const handle: phys.BodyHandle = try self.phys_world.createBody(.{
            .shape = shape_id,
            .position = self.worldToLocal(world_pos),
            .rotation = rot,
            .motion_type = .dynamic,
            .override_mass = @max(mass_kg, 0.1),
            .inertia_multiplier = 1.35,
            .friction = 0.85,
            .restitution = 0.04,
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
            .kind = .thing,
            .handle = handle,
            .owned_shape = shape_id,
            .half_extent = half_extent,
            .block_type = block_type,
            .item_id = thing_kind_raw,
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
            .half_extent = @splat(drop_half_extent),
            .block_type = block_type,
            .item_id = item_id,
            .stack_count = stack_count,
        });
        return entity_id;
    }

    /// Spawn a tumbling rigid-body stack dragged out of the backpack. Unlike freshly mined blocks
    /// (`spawnTumblingDrop`), a player-dropped stack waits `2.2 s` before auto-collection and only
    /// scoops back up once the hiker walks close (`1.45 m`), so it rests ahead without boomeranging.
    pub fn spawnDroppedStack(
        self: *VoxelPhysicsWorld,
        world_pos: [3]f64,
        initial_vel: [3]f32,
        block_type: u16,
        stack: items.ItemStack,
        drop_tint: ?[3]f32,
    ) !u32 {
        self.enforceClassCap(.item_drop, max_physics_drops);
        const entity_id: u32 = self.next_entity_id;
        self.next_entity_id += 1;

        const is_tool: bool = stack.payload == .procedural_tool;
        const half_extent: [3]f32 = if (is_tool) .{ 0.24, 0.14, 0.05 } else @splat(drop_half_extent);
        const owned_shape: ?phys.ShapeId = if (is_tool) try self.phys_world.shapes.add(self.allocator, .{
            .box = .{
                .half_extent = vec(half_extent[0], half_extent[1], half_extent[2]),
                .convex_radius = 0.015,
            },
        }) else null;
        errdefer if (owned_shape) |sid| self.phys_world.shapes.removeShape(self.allocator, sid);

        const handle: phys.BodyHandle = try self.phys_world.createBody(.{
            .shape = owned_shape orelse self.drop_box_shape,
            .position = self.worldToLocal(world_pos),
            .rotation = quatFromAxisAngle(vec(0.4, 0.8, 0.3), 0.7),
            .motion_type = .dynamic,
            .override_mass = if (is_tool) 2.4 else 2.0,
            .inertia_multiplier = if (is_tool) 1.35 else 1.0,
            .friction = if (is_tool) 0.78 else 0.65,
            .restitution = if (is_tool) 0.08 else 0.16,
            .linear_damping = if (is_tool) 0.26 else 0.18,
            .angular_damping = if (is_tool) 0.42 else 0.24,
            .category = collision_layer_dynamic,
            .user_data = entity_id,
        });
        errdefer _ = self.phys_world.removeBody(handle.index());

        const body_index: phys.BodyIndex = handle.index();
        self.phys_world.motion[body_index].lin_vel = vec(initial_vel[0], initial_vel[1], initial_vel[2]);
        self.phys_world.motion[body_index].ang_vel = vec(1.8, -1.4, 2.2);

        const item_id: u16 = switch (stack.payload) {
            .base_item => |id| id,
            .procedural_tool, .empty => 0,
        };
        const tool_opt: ?items.ProceduralTool = switch (stack.payload) {
            .procedural_tool => |tool| tool,
            .base_item, .empty => null,
        };
        try self.dynamic_bodies.append(self.allocator, .{
            .entity_id = entity_id,
            .kind = .item_drop,
            .handle = handle,
            .owned_shape = owned_shape,
            .half_extent = half_extent,
            .block_type = block_type,
            .item_id = item_id,
            .stack_count = stack.count,
            .pickup_delay_sec = 2.2,
            .dropped_by_player = true,
            .dropped_tool = tool_opt,
            .drop_tint = drop_tint,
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
    /// articulated ragdoll explorer. `spawn_m` is where the player starts, in meters. Called by
    /// `ClientApp.launchSessionWithWorld` and `runReleaseBenchmarks` in `cubyz.zig`.
    pub fn populateSpawnSandbox(
        self: *VoxelPhysicsWorld,
        world: *const world_sim.ServerWorld,
        items_registry: *const items.ItemRegistry,
        spawn_m: [3]f64,
    ) !void {
        const built_in_blocks: voxel.BuiltInBlocks = world.block_registry.built_ins;
        const built_in_items: items.BuiltInItems = items_registry.built_ins;
        const spawn_x: f64 = spawn_m[0];
        const spawn_y: f64 = spawn_m[1];
        const spawn_z: f64 = spawn_m[2];

        // 1. Floating buoyant wooden boat right in the alpine spring pond, 2 m to the left and 9 m ahead.
        const pond_x: f64 = spawn_x - 2.0;
        const pond_y: f64 = spawn_y + 9.0;
        const pond_z: f64 = entities_fx.findGroundSurfaceZ(world, pond_x + 3.0, pond_y, spawn_z);
        _ = try self.spawnBuoyantBoat(.{ pond_x, pond_y, pond_z - 0.35 });

        // 2. Motorized `PathConstraint` iron minecart gliding on a scenic rail loop beside the pond.
        const rail_x: f64 = spawn_x + 5.0;
        const rail_y: f64 = spawn_y + 5.0;
        const rail_z: f64 = entities_fx.findGroundSurfaceZ(world, rail_x, rail_y, spawn_z);
        _ = try self.spawnMinecartOnLoop(
            .{ rail_x, rail_y, rail_z + 0.42 },
            2.2,
            1.6,
            2.4,
        );

        // 3. Stack of 3 throwable wooden crates near the clearing edge.
        const crate_x: f64 = spawn_x + 1.0;
        const crate_y: f64 = spawn_y + 6.0;
        const crate_z: f64 = entities_fx.findGroundSurfaceZ(world, crate_x, crate_y, spawn_z);
        _ = try self.spawnCrateOrBoulder(
            .{ crate_x, crate_y, crate_z + 0.44 },
            .{ 0.0, 0.0, 0.0 },
            false,
            built_in_blocks.oak_planks,
        );
        _ = try self.spawnCrateOrBoulder(
            .{ crate_x + 0.95, crate_y + 0.05, crate_z + 0.44 },
            .{ 0.0, 0.0, 0.0 },
            false,
            built_in_blocks.oak_planks,
        );
        _ = try self.spawnCrateOrBoulder(
            .{ crate_x + 0.46, crate_y + 0.02, crate_z + 1.32 },
            .{ 0.0, 0.0, 0.0 },
            true,
            built_in_blocks.cobblestone,
        );

        // 4. Collapsing 4-block `Shape.compound` stone arch resting near the spring rim.
        const arch_x: f64 = spawn_x - 5.0;
        const arch_y: f64 = spawn_y + 8.0;
        const arch_z: f64 = entities_fx.findGroundSurfaceZ(world, arch_x, arch_y, spawn_z);
        const arch_cells = [_][3]f32{
            .{ -0.48, 0.0, 0.0 },
            .{ 0.48, 0.0, 0.0 },
            .{ -0.48, 0.0, 0.94 },
            .{ 0.48, 0.0, 0.94 },
        };
        _ = try self.spawnCollapsingCompound(
            .{ arch_x, arch_y, arch_z + 0.96 },
            built_in_blocks.cobblestone,
            &arch_cells,
        );

        // 5. Tumbling rigid-body miniature item drops resting around the spring rim.
        _ = try self.spawnTumblingDrop(
            .{ spawn_x - 1.1, spawn_y + 5.1, crate_z + 0.9 },
            .{ 0.8, 0.4, 2.2 },
            built_in_blocks.gold_ore,
            built_in_items.gold_ingot,
            1,
        );
        _ = try self.spawnTumblingDrop(
            .{ spawn_x - 0.3, spawn_y + 4.7, crate_z + 1.1 },
            .{ -0.6, 0.7, 2.4 },
            built_in_blocks.oak_log,
            built_in_items.oak_log,
            1,
        );

        // 6. Articulated 3-part `createPointJoint` ragdoll explorer standing beside the crate stack.
        const ragdoll_x: f64 = spawn_x + 3.0;
        const ragdoll_y: f64 = spawn_y + 6.0;
        const ragdoll_z: f64 = entities_fx.findGroundSurfaceZ(world, ragdoll_x, ragdoll_y, spawn_z);
        _ = try self.spawnArticulatedRagdollMob(.{ ragdoll_x, ragdoll_y, ragdoll_z + 0.05 });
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

    /// Puts dug blocks into `player_inventory`. For half a second each tumbles about where it was dug. Then it flies to
    /// the player, through whatever is in its way, so that nothing stays behind in a deep hole or a crooked one. What
    /// lies farther away than strokes reach, and what finds no room in the pack, stays in the world as any other body.
    ///
    /// Called once per gameplay frame by `ClientApp.stepPlayerAndWorldInteractions` (`cubyz.zig`)
    /// right after `WorldFxState.step`, returning the number of pickups so audio can chime.
    pub fn stepDynamicDropsCollection(
        self: *VoxelPhysicsWorld,
        items_registry: *const items.ItemRegistry,
        player_inventory: ?*items.Inventory,
    ) u32 {
        var ignored_count: usize = 0;
        return self.stepDynamicDropsCollectionTracked(items_registry, player_inventory, &.{}, &ignored_count);
    }

    /// Collect nearby `.item_drop` bodies into `player_inventory`, recording any fully collected
    /// P2P-replicated `net_id`s into `out_taken_net_ids` so other peers remove the same drop.
    pub fn stepDynamicDropsCollectionTracked(
        self: *VoxelPhysicsWorld,
        items_registry: *const items.ItemRegistry,
        player_inventory: ?*items.Inventory,
        out_taken_net_ids: []u32,
        out_taken_count: *usize,
    ) u32 {
        out_taken_count.* = 0;
        const taken_at_m: f32 = 1.15;
        // It may have rolled away a little.
        const comes_from_m: f32 = stroke_reach + 1.0;
        const eye_local: Vec3 = self.eyePositionLocal();
        const eye: Vec = vec(eye_local[0], eye_local[1], eye_local[2]);
        const inventory: *items.Inventory = player_inventory orelse return 0;
        var collected_count: u32 = 0;
        var entry_index: usize = self.dynamic_bodies.items.len;
        while (entry_index > 0) {
            entry_index -= 1;
            const entry: *DynamicBodyEntry = &self.dynamic_bodies.items[entry_index];
            if (entry.kind != .item_drop or entry.dropped_by_player) {
                continue;
            }
            const body: *phys.Body = &self.phys_world.bodies.data[entry.handle.index()];
            const stack: items.ItemStack = if (entry.dropped_tool) |tool|
                items.ItemStack.fromTool(tool)
            else
                items.ItemStack.fromBaseItem(entry.item_id, entry.stack_count);
            const comes: bool = body.in_broadphase and
                entry.age_sec >= entry.pickup_delay_sec and
                length3(eye - body.com_pos) < comes_from_m and
                inventory.simulateInsertRemaining(items_registry, stack) < stack.count;
            body.mask = if (comes) touches_nothing else touches_all;
            if (!comes) {
                continue;
            }
            const to_player: Vec = self.player.position - body.com_pos;
            const distance_m: f32 = length3(to_player);
            if (distance_m < taken_at_m) {
                collected_count += 1;
                entry.stack_count = inventory.insertStack(items_registry, stack);
                if (entry.stack_count == 0) {
                    const net_id: u32 = entry.net_id;
                    self.removeDynamicBodyAt(entry_index);
                    if (net_id != 0 and out_taken_count.* < out_taken_net_ids.len) {
                        out_taken_net_ids[out_taken_count.*] = net_id;
                        out_taken_count.* += 1;
                    }
                }
                continue;
            }
            const speed: f32 = @min(2.0 + 20.0 * (entry.age_sec - entry.pickup_delay_sec), 12.0);
            const flight: Vec = to_player * splat(speed / distance_m);
            self.phys_world.setLinearVelocity(self.allocator, entry.handle, flight) catch |err| {
                std.log.warn("cubyz: a dug block cannot fly: {s}", .{@errorName(err)});
            };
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
        var wet_sample_count: u32 = 0;
        var sample_index: u32 = 0;
        while (sample_index < 4) : (sample_index += 1) {
            const sample_z: f32 = capsule_base_z + ((_f32(sample_index) + 0.5) * 0.25) * capsule_height;
            const block: [3]i32 =
                voxel.blockAtLocal(self.floating_origin, .{ player_pos[0], player_pos[1], sample_z });
            wet_sample_count += @intFromBool(isBlockFluidAt(world, block[0], block[1], block[2]));
        }
        return _f32(wet_sample_count) * 0.25;
    }

    /// How far the feet have to rise, in meters, for somebody in the water to get onto the bank right where they want
    /// to go, along (`toward_x`, `toward_y`), a unit vector: at most `highest_bank` blocks over the water, with room
    /// for the body on it. 0 where there is none, where it takes no more than a step, and for who is not in the water.
    fn riseToBank(
        self: *const VoxelPhysicsWorld,
        world: *const world_sim.ServerWorld,
        toward_x: f32,
        toward_y: f32,
    ) f32 {
        const highest_bank: i32 = 2;
        const body_blocks: i32 = @ceil(2.0 * (player_stand_half_height + player_radius) * blocks_per_m);
        const feet_m: f32 = self.player.position[2] - player_stand_half_height - player_radius;
        const feet: [3]i32 =
            voxel.blockAtLocal(self.floating_origin, .{ self.player.position[0], self.player.position[1], feet_m });
        // The water's surface where the body is, from the head down to where the feet leave it on the way up.
        var surface: i32 = feet[2] + body_blocks;
        while (!isBlockFluidAt(world, feet[0], feet[1], surface)) : (surface -= 1) {
            const is_dry_ground: bool = surface < feet[2] and isBlockSolidAt(world, feet[0], feet[1], surface);
            if (is_dry_ground or surface < feet[2] - highest_bank - 1) {
                return 0.0;
            }
        }
        const reach_m: f32 = player_radius + 0.12;
        const ahead: [3]i32 = voxel.blockAtLocal(self.floating_origin, .{
            self.player.position[0] + toward_x * reach_m,
            self.player.position[1] + toward_y * reach_m,
            feet_m,
        });
        var top: i32 = surface + highest_bank;
        while (!isBlockSolidAt(world, ahead[0], ahead[1], top)) : (top -= 1) {
            if (top <= feet[2]) {
                return 0.0;
            }
        }
        var over: i32 = 1;
        while (over <= body_blocks) : (over += 1) {
            if (isBlockSolidAt(world, ahead[0], ahead[1], top + over)) {
                return 0.0;
            }
        }
        const top_m: f32 = voxel.localCornerOf(self.floating_origin, .{ ahead[0], ahead[1], top + 1 })[2];
        const rise_m: f32 = @max(top_m - feet_m, 0.0);
        return if (self.player.isSupported() and rise_m <= player_step_height) 0.0 else rise_m;
    }

    /// Shift `floating_origin` by whole steps of `origin_step_m` whenever the player strays farther than
    /// `floating_origin_threshold` from local `(0, 0, 0)`, moving every `zimrphysics` body and the
    /// player capsule by the exact opposite delta.
    ///
    /// Called at the end of `stepSimulation` and right after `/tp` teleports in `ClientApp.updateFrame`
    /// (`cubyz.zig`). Because the shift is a whole number of chunks and of meters, the simulation
    /// stays bitwise-identical even kilometers away from the world's corner.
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
        const steps_x: i32 = @floor(player_x / _f32(origin_step_m));
        const steps_y: i32 = @floor(player_y / _f32(origin_step_m));
        const steps_z: i32 = @floor(player_z / _f32(origin_step_m));
        const shift_x: i32 = steps_x * origin_step_m;
        const shift_y: i32 = steps_y * origin_step_m;
        const shift_z: i32 = steps_z * origin_step_m;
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

    /// Whether the player would jump now if asked to.
    pub fn canJump(self: *const VoxelPhysicsWorld) bool {
        return !self.flying and !self.in_water and self.off_ground_s < player_late_jump_s;
    }

    /// Keeps an eye that is still above its place, after a step down, out of a low ceiling: no nearer to it than the
    /// eye of somebody who just fits underneath.
    fn keepEyeUnderCeiling(self: *VoxelPhysicsWorld) void {
        if (self.eye_spring.offset_z <= 0.0) {
            return;
        }
        const head_room_m: f32 = player_stand_half_height + player_radius - player_eye_offset_z;
        const eye: Vec3 = self.eyePositionLocal();
        const hit: phys.RayHit = phys.castRayClosest(
            &self.phys_world,
            vec(eye[0], eye[1], eye[2] - self.eye_spring.offset_z),
            vec(0.0, 0.0, 1.0),
            self.eye_spring.offset_z + head_room_m,
            .{ .mask = collision_layer_voxel },
        ) orelse return;
        self.eye_spring.holdAt(@max(hit.distance - head_room_m, 0.0));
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

    /// Whether a player who crouches may go to `to`. On the land, the ground under their middle has to be no deeper
    /// than a step: the round end of the capsule still finds hold on an edge that the middle has left. On a thing that
    /// lies on the land, a crate or a log, the feet have to find something level.
    fn isSafeToCrouchTo(
        self: *VoxelPhysicsWorld,
        world: *const world_sim.ServerWorld,
        to: Vec,
    ) !bool {
        const feet_z: f32 = to[2] - player_stand_half_height - player_radius;
        const feet: [3]i32 = voxel.blockAtLocal(self.floating_origin, .{ to[0], to[1], feet_z });
        const deepest: [3]i32 =
            voxel.blockAtLocal(self.floating_origin, .{ to[0], to[1], feet_z - player_step_height });
        var layer: i32 = deepest[2];
        while (layer <= feet[2]) : (layer += 1) {
            const block: voxel.Block = world.getLoadedBlock(feet[0], feet[1], layer) orelse continue;
            if (block.isAir()) {
                continue;
            }
            const spec: voxel.BlockSpec = world.block_registry.blockSpec(block.typ);
            if (spec.collides and !spec.is_fluid) {
                return true;
            }
        }
        if (self.player.ground_body == self.voxel_grid_body.index()) {
            return false;
        }
        return phys.characterHasGroundAt(
            &self.phys_world,
            &self.player,
            to,
            player_step_height,
            self.scratch.allocator(),
        );
    }

    /// Advance the player `CharacterVirtual` (flying, walking with surface-aware grip, crouch
    /// ledge-guard, stair step-up + `EyeSpring`, swimming buoyancy, high-restitution landing bounce),
    /// 4-corner boat buoyancy, and the full `zimrphysics` rigid-body world by one fixed `delta_seconds`
    /// substep, rebasing the floating origin if the player strayed too far from it.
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

        // Whoever is caught in the ground, by a `/tp` or by a block that somebody else has set down, comes out of it.
        const middle_m: [3]f64 = self.worldPositionF64();
        const half_height_m: f32 = player_stand_half_height + player_radius + player_skin_m;
        if (self.heightInTheOpen(middle_m, half_height_m)) |free_z_m| {
            self.player.position[2] += @floatCast(free_z_m - middle_m[2]);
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

        const prev_x: f32 = self.player.position[0];
        const prev_y: f32 = self.player.position[1];
        const prev_z: f32 = self.player.position[2];
        const was_grounded: bool = self.player.ground_state == .on_ground;
        const was_supported: bool = self.player.isSupported();
        const jumps: bool = self.canJump() and (input.jump_pressed or input.jump_held);
        const wants_out: bool = wish_length > 0.1 and !input.crouch_held and !self.flying;
        const bank_rise_m: f32 = if (wants_out)
            self.riseToBank(world, wish_x / @min(wish_length, 1.0), wish_y / @min(wish_length, 1.0))
        else
            0.0;
        const climbs_out: bool = bank_rise_m > 0.0;

        if (self.flying) {
            self.uphill_grade = 0.0;
            self.landing_slow_s = 0.0;
            self.fall_air_s = 0.0;
            self.jumped_this_air = false;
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
            const raw_speed: f32 = if (input.crouch_held)
                player_crouch_speed_mps
            else if (input.sprint_held)
                player_run_speed_mps
            else
                player_walk_speed_mps;
            const base_speed: f32 = raw_speed * clamp(input.speed_scale, 0.1, 1.0);
            const uphill_scale: f32 = @max(
                1.0 / (1.0 + uphill_grade_drag * self.uphill_grade),
                uphill_min_speed_scale,
            );
            const landing_frac: f32 = clamp(self.landing_slow_s / landing_slow_duration_s, 0.0, 1.0);
            const landing_scale: f32 = 1.0 - (1.0 - landing_min_speed_scale) * landing_frac;
            const is_air_limited: bool = !self.in_water and !climbs_out and
                (jumps or self.jumped_this_air or (!was_grounded and self.fall_air_s >= player_late_jump_s));
            const target_speed: f32 = if (self.in_water)
                base_speed
            else if (is_air_limited)
                @min(base_speed * jump_horiz_speed_scale, base_speed * landing_scale)
            else
                base_speed * uphill_scale * landing_scale;

            var vel_x: f32 = self.player.linear_velocity[0];
            var vel_y: f32 = self.player.linear_velocity[1];
            var vel_z: f32 = self.player.linear_velocity[2];

            // Surface-aware horizontal acceleration (ice glides smoothly, stone snaps crisply).
            const surface_grip: f32 = if (was_grounded)
                clamp(self.player.ground_friction * 16.0, 1.8, 18.0)
            else
                3.5;
            const accel_blend: f32 = clamp(delta_seconds * surface_grip, 0.0, 1.0);
            vel_x += (wish_x * target_speed - vel_x) * accel_blend;
            vel_y += (wish_y * target_speed - vel_y) * accel_blend;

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
                // Gentle, escapable downstream current when wading through active waterfall spray or rapids.
                const feet_world: Vec3 = .{
                    @floatCast(_f64(self.floating_origin[0]) + _f64(self.player.position[0])),
                    @floatCast(_f64(self.floating_origin[1]) + _f64(self.player.position[1])),
                    @floatCast(_f64(self.floating_origin[2]) + _f64(self.player.position[2]) - 0.45),
                };
                const stream_flow: stream_chute.WaterSample = world.terrain_generator.streamFlowAt(feet_world);
                if (stream_flow.wet) {
                    const push_gain: f32 = (0.55 + 0.35 * stream_flow.turbulence) * delta_seconds;
                    vel_x += (stream_flow.velocity[0] * 0.65 - vel_x * 0.25) * push_gain;
                    vel_y += (stream_flow.velocity[1] * 0.65 - vel_y * 0.25) * push_gain;
                    if (stream_flow.kind == .waterfall and vel_z > -4.0) {
                        vel_z -= 2.2 * delta_seconds;
                    }
                }
                if (was_grounded and vel_z < 0.0) {
                    vel_z = 0.0;
                }
                if (jumps) {
                    // Trim horizontal launch speed so jumping cannot preserve full flat sprint momentum uphill.
                    const horiz_speed: f32 = sqrt(vel_x * vel_x + vel_y * vel_y);
                    if (horiz_speed > target_speed and horiz_speed > 1.0e-5) {
                        const trim: f32 = target_speed / horiz_speed;
                        vel_x *= trim;
                        vel_y *= trim;
                    }
                    vel_z = player_jump_vel_z; // ~1.92 m jump apex under -24 m/s^2 gravity
                    self.off_ground_s = player_late_jump_s;
                    self.jumped_this_air = true;
                } else {
                    vel_z += gravity_z * delta_seconds;
                }
            }
            if (climbs_out) {
                // Up along the bank, slower at the end, and a hand's width over its edge.
                const most_speed: f32 = 3.6;
                const climb_speed: f32 = @min(most_speed, sqrt(-2.0 * gravity_z * (bank_rise_m + 0.1)));
                vel_z = @max(vel_z, climb_speed);
            }

            // Crouch ledge-guard: when grounded and crouching, cancel axis or diagonal steps off drops.
            if (was_grounded and input.crouch_held and (vel_x != 0.0 or vel_y != 0.0)) {
                const probe_step_x: f32 = vel_x * delta_seconds * 2.5;
                const probe_step_y: f32 = vel_y * delta_seconds * 2.5;
                const here: Vec = self.player.position;
                if (!try self.isSafeToCrouchTo(world, here + vec(probe_step_x, 0.0, 0.0))) {
                    vel_x = 0.0;
                }
                if (!try self.isSafeToCrouchTo(world, here + vec(0.0, probe_step_y, 0.0))) {
                    vel_y = 0.0;
                }
                if (vel_x != 0.0 and vel_y != 0.0) {
                    if (!try self.isSafeToCrouchTo(world, here + vec(probe_step_x, probe_step_y, 0.0))) {
                        vel_x = 0.0;
                        vel_y = 0.0;
                    }
                }
            }

            const pre_step_vel_z: f32 = vel_z;
            self.player.linear_velocity = vec(vel_x, vel_y, vel_z);
            const stick_down_z: f32 = if (self.in_water or climbs_out) 0.0 else -player_step_height;
            const ext_settings: phys.ExtendedUpdateSettings = .{
                .stick_to_floor_step_down = vec(0.0, 0.0, stick_down_z),
                .walk_stairs_step_up = vec(0.0, 0.0, player_step_height),
                .walk_stairs_step_forward_test = player_step_look,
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

            // Decay existing post-landing recovery before checking for a fresh touchdown.
            if (was_grounded and !self.in_water) {
                self.landing_slow_s = @max(self.landing_slow_s - delta_seconds, 0.0);
            }

            // Plant feet on touchdown after a jump or real fall, and bounce on high-restitution blocks.
            const was_jumping_air: bool = self.jumped_this_air;
            const just_landed: bool = !was_grounded and self.player.ground_state == .on_ground;
            if (just_landed and !self.in_water) {
                const hard_landing: bool = was_jumping_air or
                    (self.fall_air_s >= landing_fall_min_air_s and pre_step_vel_z < -4.0);
                if (hard_landing) {
                    self.player.linear_velocity[0] *= landing_horiz_keep;
                    self.player.linear_velocity[1] *= landing_horiz_keep;
                    self.landing_slow_s = landing_slow_duration_s;
                }
                if (self.player.ground_restitution > 0.15 and pre_step_vel_z < -4.0) {
                    self.player.linear_velocity[2] = -pre_step_vel_z * self.player.ground_restitution;
                }
            }
            if (self.player.ground_state == .on_ground or self.in_water) {
                self.jumped_this_air = false;
            }
            if (self.player.ground_state == .on_ground or self.in_water or climbs_out) {
                self.fall_air_s = 0.0;
            } else {
                self.fall_air_s += delta_seconds;
            }

            // The feet take the blocks one by one, up and down; the eye glides after them. In a jump and in a fall it
            // goes with the body, but for what an edge lifts the feet over it.
            const dx: f32 = self.player.position[0] - prev_x;
            const dy: f32 = self.player.position[1] - prev_y;
            const rise: f32 = self.player.position[2] - prev_z;
            const is_on_foot: bool = !jumps and !climbs_out and (was_supported or self.player.isSupported());
            self.eye_spring.absorb(if (is_on_foot) rise else @max(rise - vel_z * delta_seconds, 0.0));

            // Track uphill grade across discrete 33 cm voxel steps via a distance-domain leaky integrator so its
            // spatial average matches the true geometric slope (`rise / run`) without per-step pulsing.
            if (self.in_water) {
                self.uphill_grade = 0.0;
                self.landing_slow_s = 0.0;
            } else if (is_on_foot and !was_jumping_air and !just_landed) {
                const horiz_dist: f32 = sqrt(dx * dx + dy * dy);
                const clamped_rise: f32 = clamp(rise, -player_step_height, player_step_height);
                const dist_decay: f32 = exp(-horiz_dist / uphill_grade_window_m);
                const idle_decay: f32 = if (horiz_dist < 1.0e-3) exp(-delta_seconds / uphill_idle_decay_s) else 1.0;
                const next_grade: f32 = self.uphill_grade * dist_decay * idle_decay +
                    clamped_rise / uphill_grade_window_m;
                self.uphill_grade = clamp(next_grade, 0.0, 2.0);
            } else if (!self.player.isSupported()) {
                self.uphill_grade *= exp(-delta_seconds / 1.2);
            }
        }
        if (self.player.ground_state == .on_ground) {
            self.off_ground_s = 0.0;
        } else {
            self.off_ground_s += delta_seconds;
        }

        // Age dynamic bodies and apply lake buoyancy plus active waterfall/rapids flow forces.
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
            stepStreamBodyFlow(
                &self.phys_world,
                self.allocator,
                world,
                self.floating_origin,
                entry.*,
                delta_seconds,
            );
        }

        self.eye_spring.update(delta_seconds);
        self.keepEyeUnderCeiling();
        try self.holdBodiesWithoutLand();
        try self.freeCaughtBodies();
        try phys.step(&self.phys_world, delta_seconds);
        _ = self.maybeRebaseOrigin();
    }

    /// Pack the player capsule plus up to three nearby floating logs, boats, crates, or boulders into the
    /// shared `stream_chute.WaterObstacle` array consumed by GPU water particle `pressure` (and later the
    /// local 2D shallow-water ripple solver). Zero allocations, deterministic priority order.
    pub fn collectStreamObstacles(
        self: *const VoxelPhysicsWorld,
        out: *[stream_chute.max_water_obstacles]stream_chute.WaterObstacle,
    ) usize {
        for (out) |*slot| {
            slot.* = .{};
        }
        const player_world: [3]f64 = self.worldPositionF64();
        const player_pos: Vec3 = .{
            @floatCast(player_world[0]),
            @floatCast(player_world[1]),
            @floatCast(player_world[2]),
        };
        out[0] = .{
            .center_m = player_pos,
            .axis_m = .{ 0.0, 0.0, 1.0 },
            .half_length_m = 0.62,
            .radius_m = 0.34,
            .velocity = .{
                self.player.linear_velocity[0],
                self.player.linear_velocity[1],
                self.player.linear_velocity[2],
            },
            .active = true,
        };
        var count: usize = 1;

        var best_scores: [stream_chute.max_water_obstacles]f32 = @splat(0.0);
        for (self.dynamic_bodies.items) |entry| {
            const weight: f32 = switch (entry.kind) {
                .boat => 5.0,
                .firewood_log => 2.6,
                .crate, .boulder => 2.2,
                .firewood_branch => 1.5,
                .thing => 1.1,
                else => 0.0,
            };
            if (weight <= 0.0) {
                continue;
            }
            const body_index: phys.BodyIndex = entry.handle.index();
            const body: *const phys.Body = &self.phys_world.bodies.data[body_index];
            if (!body.in_broadphase) {
                continue;
            }
            const center: Vec3 = .{
                @floatCast(_f64(self.floating_origin[0]) + _f64(body.com_pos[0])),
                @floatCast(_f64(self.floating_origin[1]) + _f64(body.com_pos[1])),
                @floatCast(_f64(self.floating_origin[2]) + _f64(body.com_pos[2])),
            };
            const dx: f32 = center[0] - player_pos[0];
            const dy: f32 = center[1] - player_pos[1];
            const dz: f32 = center[2] - player_pos[2];
            const dist_sq: f32 = dx * dx + dy * dy + dz * dz;
            if (dist_sq > 18.0 * 18.0) {
                continue;
            }
            const hx: f32 = entry.half_extent[0];
            const hy: f32 = entry.half_extent[1];
            const hz: f32 = entry.half_extent[2];
            const major: f32 = @max(hx, @max(hy, hz));
            const score: f32 = weight * (0.4 + major) / (1.0 + 0.14 * sqrt(dist_sq));

            // Pick either an unused slot or the lowest-scoring active dynamic slot (`1..max-1`).
            var target_slot: ?usize = null;
            if (count < stream_chute.max_water_obstacles) {
                target_slot = count;
                count += 1;
            } else {
                var worst_idx: usize = 1;
                var slot_i: usize = 2;
                while (slot_i < stream_chute.max_water_obstacles) : (slot_i += 1) {
                    if (best_scores[slot_i] < best_scores[worst_idx]) {
                        worst_idx = slot_i;
                    }
                }
                if (score > best_scores[worst_idx]) {
                    target_slot = worst_idx;
                }
            }
            const dst: usize = target_slot orelse continue;

            var local_axis: Vec = vec(1.0, 0.0, 0.0);
            var radius: f32 = @max(hy, hz);
            if (hy >= hx and hy >= hz) {
                local_axis = vec(0.0, 1.0, 0.0);
                radius = @max(hx, hz);
            } else if (hz >= hx and hz >= hy) {
                local_axis = vec(0.0, 0.0, 1.0);
                radius = @max(hx, hy);
            }
            const world_axis: Vec = rotate(body.rot, local_axis);
            const motion: *const phys.Motion = &self.phys_world.motion[body_index];
            best_scores[dst] = score;
            out[dst] = .{
                .center_m = center,
                .axis_m = .{ world_axis[0], world_axis[1], world_axis[2] },
                .half_length_m = @max(major - radius, 0.0),
                .radius_m = @max(radius, 0.16),
                .velocity = .{ motion.lin_vel[0], motion.lin_vel[1], motion.lin_vel[2] },
                .active = true,
            };
        }
        return count;
    }

    /// Pack up to `water_surface.max_splash_bodies` nearby dynamic bodies (boats, firewood logs, boulders,
    /// crates, branches, thrown stones/things) within the 32x32 m lake ripple bubble. Zero allocations.
    pub fn collectWaterSplashBodies(
        self: *const VoxelPhysicsWorld,
        out: *[water_surface.max_splash_bodies]water_surface.DynamicSplashBody,
    ) usize {
        const player_world: [3]f64 = self.worldPositionF64();
        const px: f32 = @floatCast(player_world[0]);
        const py: f32 = @floatCast(player_world[1]);
        var count: usize = 0;

        for (self.dynamic_bodies.items) |entry| {
            if (count >= water_surface.max_splash_bodies) {
                break;
            }
            const is_boat: bool = entry.kind == .boat;
            const eligible: bool = switch (entry.kind) {
                .boat, .firewood_log, .firewood_branch, .crate, .boulder, .thing => true,
                else => false,
            };
            if (!eligible) {
                continue;
            }
            const body_index: phys.BodyIndex = entry.handle.index();
            const body: *const phys.Body = &self.phys_world.bodies.data[body_index];
            if (!body.in_broadphase) {
                continue;
            }
            const cx: f32 = @floatCast(_f64(self.floating_origin[0]) + _f64(body.com_pos[0]));
            const cy: f32 = @floatCast(_f64(self.floating_origin[1]) + _f64(body.com_pos[1]));
            const cz: f32 = @floatCast(_f64(self.floating_origin[2]) + _f64(body.com_pos[2]));
            const dx: f32 = cx - px;
            const dy: f32 = cy - py;
            if (dx * dx + dy * dy > 16.0 * 16.0) {
                continue;
            }
            const motion: *const phys.Motion = &self.phys_world.motion[body_index];
            var fwd_xy: [2]f32 = .{ 1.0, 0.0 };
            if (is_boat) {
                const local_fwd: Vec = if (entry.half_extent[1] >= entry.half_extent[0])
                    vec(0.0, 1.0, 0.0)
                else
                    vec(1.0, 0.0, 0.0);
                const wf: Vec = rotate(body.rot, local_fwd);
                const len_xy: f32 = sqrt(wf[0] * wf[0] + wf[1] * wf[1]);
                if (len_xy > 1.0e-4) {
                    fwd_xy = .{ wf[0] / len_xy, wf[1] / len_xy };
                }
            }
            out[count] = .{
                .world_pos = .{ cx, cy, cz },
                .velocity = .{ motion.lin_vel[0], motion.lin_vel[1], motion.lin_vel[2] },
                .forward_xy = fwd_xy,
                .half_extent = .{ entry.half_extent[0], entry.half_extent[1], entry.half_extent[2] },
                .is_boat = is_boat,
            };
            count += 1;
        }
        return count;
    }

    /// The block that the eye looks at, at most `max_reach` meters away: the first one on the line of sight that is
    /// neither air nor water. The physics world knows what holds a body up, down to the thin posts of a fence. All
    /// else, a bush or a torch, is found by walking from block to block.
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
        return self.pickTargetBlockFromRay(world, self.eyePositionLocal(), self.lookForward(), max_reach);
    }

    /// Cast a block selection ray from an explicit floating-origin-local `origin_local` along unit
    /// `look_dir` up to `max_reach` meters. Used directly by close third-person aiming (`camera.AimRay`)
    /// so interaction starts cleanly past the hiker's chest with zero parallax or back-occlusion.
    pub fn pickTargetBlockFromRay(
        self: *VoxelPhysicsWorld,
        world: *const world_sim.ServerWorld,
        origin_local: Vec3,
        look_dir: Vec3,
        max_reach: f32,
    ) ?BlockRayTarget {
        self.bindQueryPointers(world);
        const ray_origin: Vec = vec(origin_local[0], origin_local[1], origin_local[2]);
        const ray_dir: Vec = vec(look_dir[0], look_dir[1], look_dir[2]);

        const hit: phys.RayHit = phys.castRayClosest(
            &self.phys_world,
            ray_origin,
            ray_dir,
            max_reach,
            .{ .mask = collision_layer_voxel },
        ) orelse return self.pickPassableBlockFromRay(world, origin_local, look_dir, max_reach);
        if (self.pickPassableBlockFromRay(world, origin_local, look_dir, hit.distance)) |target| {
            return target;
        }

        // Nudge 2 mm inside the hit face to identify the struck integer block, then step one full
        // block along the dominant axis of `hit.normal` so narrow fences/stairs still place cleanly.
        const inward_point: Vec = hit.point - hit.normal * splat(0.002);
        const hit_block: [3]i32 = voxel.blockAtLocal(self.floating_origin, .{
            inward_point[0],
            inward_point[1],
            inward_point[2],
        });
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
        return .seenOn(hit_block, face_normal, hit.distance);
    }

    /// The first block on the line of sight from `origin_local` along `look_dir` that is something
    /// and yet holds nobody up, before `farthest_m`. The cell `origin_local` itself is in does not count.
    fn pickPassableBlockFromRay(
        self: *const VoxelPhysicsWorld,
        world: *const world_sim.ServerWorld,
        origin_local: Vec3,
        look_dir: Vec3,
        farthest_m: f32,
    ) ?BlockRayTarget {
        var at: [3]i32 = voxel.blockAtLocal(self.floating_origin, origin_local);
        const from_corner: [3]f32 = origin_local - voxel.localCornerOf(self.floating_origin, at);
        // For each axis: which way the look goes along it, how far off the next wall between two blocks is on the line
        // of sight, and how far it is from one such wall to the next.
        const look: [3]f32 = look_dir;
        var step: [3]i32 = undefined;
        var to_wall_m: [3]f32 = undefined;
        var between_walls_m: [3]f32 = undefined;
        for (look, from_corner, 0..) |along, from_low_wall, axis| {
            const goes_up: bool = along >= 0.0;
            const line_per_m: f32 = 1.0 / @max(@abs(along), 1.0e-6);
            step[axis] = if (goes_up) 1 else -1;
            to_wall_m[axis] = (if (goes_up) voxel.block_m - from_low_wall else from_low_wall) * line_per_m;
            between_walls_m[axis] = voxel.block_m * line_per_m;
        }
        while (true) {
            var axis: usize = if (to_wall_m[1] < to_wall_m[0]) 1 else 0;
            if (to_wall_m[2] < to_wall_m[axis]) {
                axis = 2;
            }
            const distance: f32 = to_wall_m[axis];
            if (distance >= farthest_m) {
                return null;
            }
            at[axis] += step[axis];
            to_wall_m[axis] += between_walls_m[axis];
            const block: voxel.Block = world.getLoadedBlock(at[0], at[1], at[2]) orelse continue;
            const spec: voxel.BlockSpec = world.block_registry.blockSpec(block.typ);
            if (!block.isAir() and !spec.collides and !spec.is_fluid) {
                var face_normal: [3]i32 = .{ 0, 0, 0 };
                face_normal[axis] = -step[axis];
                return .seenOn(at, face_normal, distance);
            }
        }
    }

    /// Cast a ray from the player's eye against dynamic rigid bodies (`collision_layer_dynamic`)
    /// through `zimrphysics.BroadPhase`.
    ///
    /// Called every gameplay frame by `ClientApp.stepPlayerAndWorldInteractions` (`cubyz.zig`) so
    /// aiming at a crate, minecart, boat, or ragdoll shows its type in the F9 inspector and lets a
    /// left-click punt it instead of digging the terrain behind it.
    pub fn pickDynamicEntity(self: *const VoxelPhysicsWorld, max_reach: f32) ?EntityRayHit {
        return self.pickDynamicEntityFromRay(self.eyePositionLocal(), self.lookForward(), max_reach);
    }

    /// Cast a ray from an explicit floating-origin-local `origin_local` along unit `look_dir` against
    /// dynamic rigid bodies (`collision_layer_dynamic`), used by close third-person aiming (`camera.AimRay`).
    pub fn pickDynamicEntityFromRay(
        self: *const VoxelPhysicsWorld,
        origin_local: Vec3,
        look_dir: Vec3,
        max_reach: f32,
    ) ?EntityRayHit {
        const ray_origin: Vec = vec(origin_local[0], origin_local[1], origin_local[2]);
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
        return self.pickForThumbFromRay(self.eyePositionLocal(), self.lookForward(), max_reach, target_block);
    }

    /// Thumb aim starting from an explicit floating-origin-local `origin_local` along `look_dir`
    /// (`camera.AimRay` in close third-person).
    pub fn pickForThumbFromRay(
        self: *const VoxelPhysicsWorld,
        origin_local: Vec3,
        look_dir: Vec3,
        max_reach: f32,
        target_block: ?BlockRayTarget,
    ) ?EntityRayHit {
        if (self.pickDynamicEntityFromRay(origin_local, look_dir, max_reach)) |hit| {
            return hit;
        }
        const seen_to: f32 = if (target_block) |target| @min(target.distance, hands_reach) else hands_reach;
        const ball: phys.Shape = .{ .sphere = .{ .radius = thumb_aim_radius } };
        const found: ?phys.ShapeCastHit = phys.castShapeClosest(
            &self.phys_world,
            self.allocator,
            &ball,
            vec(origin_local[0], origin_local[1], origin_local[2]),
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
            const grabbable: bool = entry.kind.fitsInHand() or (entry.kind == .item_drop and entry.dropped_by_player);
            if (entry.handle.index() == hit.body and grabbable) {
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

    /// Return true if solid blocks in all of `box` would intersect the player's standing capsule AABB. Called by
    /// `ClientApp.stepPlayerAndWorldInteractions` before right-click placement so you cannot accidentally entomb
    /// yourself inside placed blocks.
    pub fn boxOverlapsPlayer(self: *const VoxelPhysicsWorld, box: voxel.BlockBox) bool {
        const low: Vec3 = voxel.localCornerOf(self.floating_origin, box.low);
        const high: Vec3 = voxel.localCornerOf(self.floating_origin, .{
            box.high[0] + 1,
            box.high[1] + 1,
            box.high[2] + 1,
        });
        const player_pos: Vec = self.player.position;
        const middle: Vec3 = .{ player_pos[0], player_pos[1], player_pos[2] };
        const half: Vec3 = .{ player_radius, player_radius, player_stand_half_height + player_radius };
        return @reduce(.And, middle + half > low) and @reduce(.And, middle - half < high);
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
                    if (entry.dropped_tool != null) {
                        const PickPart = struct {
                            offset: [3]f32,
                            half: [3]f32,
                            tint: [3]f32,
                            layer: f32,
                        };
                        const parts = [_]PickPart{
                            // Oak shaft along X.
                            .{
                                .offset = .{ -0.02, 0.0, 0.0 },
                                .half = .{ 0.24, 0.022, 0.022 },
                                .tint = .{ 0.78, 0.56, 0.34 },
                                .layer = plank_layer,
                            },
                            // Gold collar near head.
                            .{
                                .offset = .{ 0.18, 0.0, 0.0 },
                                .half = .{ 0.036, 0.042, 0.042 },
                                .tint = .{ 0.94, 0.78, 0.28 },
                                .layer = -1.0,
                            },
                            // Central steel pick head across Y.
                            .{
                                .offset = .{ 0.22, 0.0, 0.0 },
                                .half = .{ 0.036, 0.135, 0.030 },
                                .tint = .{ 0.76, 0.81, 0.88 },
                                .layer = -1.0,
                            },
                            // Twin curved pickaxe tips.
                            .{
                                .offset = .{ 0.17, 0.175, 0.0 },
                                .half = .{ 0.026, 0.062, 0.024 },
                                .tint = .{ 0.88, 0.92, 0.98 },
                                .layer = -1.0,
                            },
                            .{
                                .offset = .{ 0.17, -0.175, 0.0 },
                                .half = .{ 0.026, 0.062, 0.024 },
                                .tint = .{ 0.66, 0.72, 0.80 },
                                .layer = -1.0,
                            },
                        };
                        for (parts) |part| {
                            if (io_count.* >= out_boxes.len) {
                                break;
                            }
                            const off_w: Vec = rotate(body.rot, vec(part.offset[0], part.offset[1], part.offset[2]));
                            out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                                .{ body_pos[0] + off_w[0], body_pos[1] + off_w[1], body_pos[2] + off_w[2] },
                                part.half,
                                body_rot,
                                part.tint,
                                part.layer,
                            );
                            io_count.* += 1;
                        }
                    } else if (entry.drop_tint) |tint| {
                        out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                            body_pos,
                            entry.half_extent,
                            body_rot,
                            tint,
                            _f32(@backingInt(meshing.BlockTextureLayer.snow)),
                        );
                        io_count.* += 1;
                    } else {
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
                    }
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
                // Firewood (char/glow crust), cooking food, and unified Things are emitted from their
                // dedicated box specs so they never double-draw.
                .firewood_twig, .firewood_branch, .firewood_log, .cooking_food, .thing => {},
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

/// The upper side of the floor in `buildFlatTestWorld`, in meters.
const test_floor_top_m: i32 = 11;

/// A floor of stone, one meter thick and 96 m by 96 m, with the chunk (`middle_chunk_x`, 0) in its middle and air for
/// ten meters above it.
fn buildFlatTestWorld(
    gpa: Allocator,
    blocks: *const voxel.BlockRegistry,
    items_reg: *const items.ItemRegistry,
    middle_chunk_x: i32,
) !world_sim.ServerWorld {
    var world: world_sim.ServerWorld = .init(gpa, 999, blocks, items_reg);
    errdefer world.deinit();
    const stone: voxel.Block = .fromType(blocks.built_ins.stone);
    const past_floor: i32 = test_floor_top_m * blocks_per_m;
    const first_floor: i32 = past_floor - blocks_per_m;
    for (0..9 * 9 * 2) |which| {
        const pos: voxel.ChunkPosition = .{
            .world_x = (middle_chunk_x + _i32(which / 18) - 4) * voxel.chunk_size,
            .world_y = (_i32((which / 2) % 9) - 4) * voxel.chunk_size,
            .world_z = _i32(which % 2) * voxel.chunk_size,
        };
        const chunk: *voxel.Chunk = try gpa.create(voxel.Chunk);
        chunk.* = voxel.Chunk.init(gpa, pos) catch |err| {
            gpa.destroy(chunk);
            return err;
        };
        world.loaded_chunks.put(gpa, pos, chunk) catch |err| {
            chunk.deinit(gpa);
            gpa.destroy(chunk);
            return err;
        };
        const low: i32 = @max(first_floor - pos.world_z, 0);
        const past: i32 = @min(past_floor - pos.world_z, voxel.chunk_size);
        if (low >= past) {
            continue;
        }
        for (0..voxel.chunk_size) |x| {
            for (0..voxel.chunk_size) |y| {
                try chunk.setColumnRange(gpa, @intCast(x), @intCast(y), @intCast(low), @intCast(past - 1), stone);
            }
        }
    }
    return world;
}

/// Fills whole cubic meters, from the one with its lowest corner at `low_m` to the one at `high_m`.
fn fillMeters(
    world: *world_sim.ServerWorld,
    vfs: *const world_sim.VirtualFs,
    low_m: [3]i32,
    high_m: [3]i32,
    block_type: u16,
) !void {
    var box: voxel.BlockBox = undefined;
    for (low_m, high_m, &box.low, &box.high) |from_m, to_m, *low, *high| {
        low.* = from_m * blocks_per_m;
        high.* = (to_m + 1) * blocks_per_m - 1;
    }
    try world.setBlocks(vfs, box, .fromType(block_type));
}

test "the eye glides through a run of steps, stays near the head, and comes to rest" {
    // Steps of one block, up and then down, as fast as somebody takes them who runs up a slope of 45 degrees.
    for ([_]f32{ voxel.block_m, -voxel.block_m }) |step| {
        var spring: EyeSpring = .{};
        const dt: f32 = 1.0 / 60.0;
        var body: f32 = 0.0;
        var last_eye: f32 = 0.0;
        var last_speed: f32 = 0.0;
        var hardest_jerk: f32 = 0.0;
        var farthest: f32 = 0.0;
        for (0..240) |tick| {
            if (tick < 120 and tick % 4 == 0) {
                body += step;
                spring.absorb(step);
            }
            spring.update(dt);
            const eye: f32 = body + spring.offset_z;
            const speed: f32 = (eye - last_eye) / dt;
            hardest_jerk = @max(hardest_jerk, @abs(speed - last_speed));
            farthest = @max(farthest, @abs(spring.offset_z));
            last_eye = eye;
            last_speed = speed;
        }
        // At each step the body goes at 20 m/s for one tick, and stands still in the next.
        try expect(hardest_jerk < 3.0);
        try expect(farthest > 0.5 and farthest < 0.75);
        try expectEqual(0.0, spring.offset_z);
        try expectApproxEqAbs(30.0 * step, last_eye, 1.0e-3);
    }
}

/// How a walk went, in meters and seconds: `walkAndWatch`.
const Walk = struct {
    average_speed: f64,
    slowest: f64 = 100.0,
    /// The most that the speed of the eye, up or down, changed in one tick.
    hardest_jerk: f64 = 0.0,
    farthest_eye: f32 = 0.0,
    could_always_jump: bool = true,
};

/// Walks straight on, along the second axis, until it has passed `to_y`, and watches from where it passes `from_y`.
fn walkAndWatch(
    phys_world: *VoxelPhysicsWorld,
    world: *const world_sim.ServerWorld,
    is_running: bool,
    from_y: f64,
    to_y: f64,
) !Walk {
    const onward: f64 = if (to_y > from_y) 1.0 else -1.0;
    phys_world.yaw_rad = if (to_y > from_y) 0.0 else pi;
    var walk: Walk = .{ .average_speed = 0.0 };
    var watched_ticks: usize = 0;
    var last_eye_speed: f64 = 0.0;
    for (0..1200) |_| {
        const before: [3]f64 = phys_world.worldPositionF64();
        const eye_before: f64 = phys_world.eyePositionWorldF64()[2];
        try phys_world.stepSimulation(world, .{ .move_forward = 1.0, .sprint_held = is_running }, 1.0 / 60.0);
        const after: [3]f64 = phys_world.worldPositionF64();
        if ((before[1] - to_y) * onward >= 0.0) {
            walk.average_speed /= _f64(watched_ticks);
            return walk;
        }
        const eye_speed: f64 = (phys_world.eyePositionWorldF64()[2] - eye_before) * 60.0;
        if ((before[1] - from_y) * onward >= 0.0) {
            const speed: f64 = (after[1] - before[1]) * onward * 60.0;
            watched_ticks += 1;
            walk.average_speed += speed;
            walk.slowest = @min(walk.slowest, speed);
            walk.hardest_jerk = @max(walk.hardest_jerk, @abs(eye_speed - last_eye_speed));
            walk.farthest_eye = @max(walk.farthest_eye, @abs(phys_world.eye_spring.offset_z));
            walk.could_always_jump = walk.could_always_jump and phys_world.canJump();
        }
        last_eye_speed = eye_speed;
    }
    return error.NeverArrived;
}

/// How high the middle of somebody is who stands on the floor of the test world: half a body over it, and the skin
/// under the feet.
const standing_z_m: f64 = _f64(test_floor_top_m) + player_stand_half_height + player_radius + player_skin_m;

test "slopes of one-block steps are walked up and down like slopes, and a ledge of two blocks is not" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();
    var world: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
    defer world.deinit();

    // Three lanes side by side, each 3 m wide, from 8 m on: a block up every meter, a block up every block, a ledge.
    const steps: i32 = 12;
    const floor_top: i32 = test_floor_top_m * blocks_per_m;
    const first_y: i32 = 8 * blocks_per_m;
    const lane_width: i32 = 3 * blocks_per_m;
    const stone: voxel.Block = .fromType(blocks.built_ins.stone);
    for ([_]i32{ 3, 1 }, 0..) |deep, lane| {
        for (0..steps) |which| {
            const step: i32 = _i32(which);
            try world.setBlocks(&vfs, .{
                .low = .{ _i32(lane) * lane_width, first_y + step * deep, floor_top + step },
                .high = .{ (_i32(lane) + 1) * lane_width - 1, 40 * blocks_per_m, floor_top + step },
            }, stone);
        }
    }
    try world.setBlocks(&vfs, .{
        .low = .{ 2 * lane_width, first_y, floor_top },
        .high = .{ 3 * lane_width - 1, 40 * blocks_per_m, floor_top + 1 },
    }, stone);

    const Slope = struct {
        lane: f64,
        end_y: f64,
        is_running: bool,
        hardest_jerk: f64,
        min_up_share: f64,
        max_up_share: f64,
    };
    var gentle_up_speed: [2]f64 = .{ 0.0, 0.0 };
    for ([_]Slope{
        .{
            .lane = 0,
            .end_y = 20.0,
            .is_running = false,
            .hardest_jerk = 0.7,
            .min_up_share = 0.65,
            .max_up_share = 0.90,
        },
        .{
            .lane = 0,
            .end_y = 20.0,
            .is_running = true,
            .hardest_jerk = 1.2,
            .min_up_share = 0.65,
            .max_up_share = 0.90,
        },
        .{
            .lane = 1,
            .end_y = 12.0,
            .is_running = false,
            .hardest_jerk = 2.0,
            .min_up_share = 0.48,
            .max_up_share = 0.72,
        },
        .{
            .lane = 1,
            .end_y = 12.0,
            .is_running = true,
            .hardest_jerk = 4.5,
            .min_up_share = 0.48,
            .max_up_share = 0.72,
        },
    }) |slope| {
        const flat_speed: f64 = if (slope.is_running) _f64(player_run_speed_mps) else _f64(player_walk_speed_mps);
        const middle_x: f64 = (slope.lane + 0.5) * 3.0;
        var phys_world: VoxelPhysicsWorld = try .init(gpa, &world, .{ middle_x, 3.0, _f64(test_floor_top_m) + 1.0 });
        defer phys_world.deinit();
        phys_world.bindQueryPointers(&world);

        const up: Walk = try walkAndWatch(&phys_world, &world, slope.is_running, 7.0, slope.end_y);
        try expectApproxEqAbs(standing_z_m + 4.0, phys_world.worldPositionF64()[2], 0.03);
        try expect(up.average_speed > slope.min_up_share * flat_speed);
        try expect(up.average_speed < slope.max_up_share * flat_speed);
        try expect(up.slowest > 0.40 * up.average_speed);
        const run_idx: usize = @intFromBool(slope.is_running);
        if (slope.lane == 0.0) {
            gentle_up_speed[run_idx] = up.average_speed;
        } else {
            // A steeper 1:1 climb must stay slower than a gentler 1:3 climb.
            try expect(up.average_speed < gentle_up_speed[run_idx]);
        }

        _ = try walkAndWatch(&phys_world, &world, slope.is_running, slope.end_y, slope.end_y + 3.0);
        const down: Walk = try walkAndWatch(&phys_world, &world, slope.is_running, slope.end_y, 7.0);
        try expectApproxEqAbs(standing_z_m, phys_world.worldPositionF64()[2], 0.03);
        try expect(down.average_speed > 0.97 * flat_speed);

        // The feet go up or down by a block in one or two ticks, at up to 20 m/s.
        for ([_]Walk{ up, down }) |walk| {
            try expect(walk.could_always_jump);
            try expect(walk.hardest_jerk < slope.hardest_jerk);
            try expect(walk.farthest_eye < 0.8);
        }
    }

    for ([_]bool{ false, true }) |is_running| {
        var phys_world: VoxelPhysicsWorld = try .init(gpa, &world, .{ 7.5, 3.0, _f64(test_floor_top_m) + 1.0 });
        defer phys_world.deinit();
        phys_world.bindQueryPointers(&world);
        try expectError(error.NeverArrived, walkAndWatch(&phys_world, &world, is_running, 7.0, 8.5));
        try expectApproxEqAbs(standing_z_m, phys_world.worldPositionF64()[2], 0.03);
    }
}

test "jumping and landing slow horizontal speed so walking and running beat spam-jumping uphill" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();
    var world: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
    defer world.deinit();

    // Verify 30% speed reduction relative to previous 5.4 / 8.8 m/s constants.
    try expectApproxEqAbs(@as(f32, 3.78), player_walk_speed_mps, 1.0e-5);
    try expectApproxEqAbs(@as(f32, 6.16), player_run_speed_mps, 1.0e-5);

    // 1. Single jump on flat ground: horizontal speed drops mid-air and on touchdown, then recovers smoothly.
    for ([_]bool{ false, true }) |is_running| {
        const flat_speed: f32 = if (is_running) player_run_speed_mps else player_walk_speed_mps;
        var phys_world: VoxelPhysicsWorld = try .init(gpa, &world, .{ 0.0, 0.0, _f64(test_floor_top_m) + 1.0 });
        defer phys_world.deinit();
        phys_world.bindQueryPointers(&world);

        // Build up to full flat speed.
        for (0..90) |_| {
            try phys_world.stepSimulation(&world, .{ .move_forward = 1.0, .sprint_held = is_running }, 1.0 / 60.0);
        }
        try expectApproxEqAbs(flat_speed, phys_world.player.linear_velocity[1], 0.08 * flat_speed);

        // Press jump once while moving forward.
        try phys_world.stepSimulation(
            &world,
            .{ .move_forward = 1.0, .sprint_held = is_running, .jump_pressed = true, .jump_held = true },
            1.0 / 60.0,
        );
        var max_air_horiz: f32 = 0.0;
        var landed: bool = false;
        var landing_horiz: f32 = 0.0;
        for (0..90) |_| {
            const was_grounded: bool = phys_world.player.ground_state == .on_ground;
            try phys_world.stepSimulation(&world, .{ .move_forward = 1.0, .sprint_held = is_running }, 1.0 / 60.0);
            const vy: f32 = phys_world.player.linear_velocity[1];
            if (phys_world.player.ground_state != .on_ground) {
                max_air_horiz = @max(max_air_horiz, vy);
            } else if (!was_grounded and !landed) {
                landed = true;
                landing_horiz = vy;
                break;
            }
        }
        try expect(landed);
        try expect(max_air_horiz <= flat_speed * (jump_horiz_speed_scale + 0.03));
        try expect(landing_horiz < max_air_horiz * 0.70);
        try expect(phys_world.landing_slow_s > 0.25);

        // After 0.6 s of grounded movement, speed recovers back to full flat speed.
        for (0..36) |_| {
            try phys_world.stepSimulation(&world, .{ .move_forward = 1.0, .sprint_held = is_running }, 1.0 / 60.0);
        }
        try expect(phys_world.player.linear_velocity[1] > flat_speed * 0.94);
    }

    // 2. Uphill race: walking/running smoothly up 1:3 and 1:1 slopes must beat spam-jumping up them.
    const steps: i32 = 12;
    const floor_top: i32 = test_floor_top_m * blocks_per_m;
    const first_y: i32 = 8 * blocks_per_m;
    const lane_width: i32 = 3 * blocks_per_m;
    const stone: voxel.Block = .fromType(blocks.built_ins.stone);
    for ([_]i32{ 3, 1 }, 0..) |deep, lane| {
        for (0..steps) |which| {
            const step: i32 = _i32(which);
            try world.setBlocks(&vfs, .{
                .low = .{ _i32(lane) * lane_width, first_y + step * deep, floor_top + step },
                .high = .{ (_i32(lane) + 1) * lane_width - 1, 40 * blocks_per_m, floor_top + step },
            }, stone);
        }
    }

    const Race = struct { lane: f64, end_y: f64 };
    for ([_]Race{ .{ .lane = 0, .end_y = 20.0 }, .{ .lane = 1, .end_y = 12.0 } }) |race| {
        const middle_x: f64 = (race.lane + 0.5) * 3.0;
        const start_pos: [3]f64 = .{ middle_x, 3.0, _f64(test_floor_top_m) + 1.0 };
        for ([_]bool{ false, true }) |is_running| {
            var smooth_phys: VoxelPhysicsWorld = try .init(gpa, &world, start_pos);
            defer smooth_phys.deinit();
            smooth_phys.bindQueryPointers(&world);
            const smooth_up: Walk = try walkAndWatch(&smooth_phys, &world, is_running, 7.0, race.end_y);

            var hop_phys: VoxelPhysicsWorld = try .init(gpa, &world, start_pos);
            defer hop_phys.deinit();
            hop_phys.bindQueryPointers(&world);
            var hop_ticks: usize = 0;
            var hop_started: bool = false;
            var hop_start_y: f64 = 0.0;
            for (0..1800) |_| {
                const pos: [3]f64 = hop_phys.worldPositionF64();
                if (!hop_started and pos[1] >= 7.0) {
                    hop_started = true;
                    hop_start_y = pos[1];
                }
                if (hop_started and pos[1] >= race.end_y) {
                    break;
                }
                try hop_phys.stepSimulation(&world, .{
                    .move_forward = 1.0,
                    .sprint_held = is_running,
                    .jump_held = hop_started,
                    .jump_pressed = hop_started and hop_phys.canJump(),
                }, 1.0 / 60.0);
                if (hop_started) {
                    hop_ticks += 1;
                }
            }
            try expect(hop_started and hop_ticks > 0);
            const hop_avg_speed: f64 = (hop_phys.worldPositionF64()[1] - hop_start_y) / (_f64(hop_ticks) / 60.0);
            try expect(smooth_up.average_speed > hop_avg_speed * 1.15);
        }
    }
}

test "who crouches goes over one-block steps, and stops before a ledge of two blocks" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();
    var world: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
    defer world.deinit();

    // Six blocks up from 8 m on, one every meter, and six down from 16 m on. Then two up, and at 28 m the ledge.
    const floor_top: i32 = test_floor_top_m * blocks_per_m;
    for (8 * blocks_per_m..28 * blocks_per_m) |row| {
        const y: i32 = _i32(row);
        const at_m: i32 = @divFloor(y, blocks_per_m);
        const hill: i32 = if (at_m < 16) @min(at_m - 7, 6) else @max(21 - at_m, 0);
        const height: i32 = if (at_m < 24) hill else @min(at_m - 23, 2);
        if (height > 0) {
            try world.setBlocks(&vfs, .{
                .low = .{ -40 * blocks_per_m, y, floor_top },
                .high = .{ 40 * blocks_per_m, y, floor_top + height - 1 },
            }, .fromType(blocks.built_ins.stone));
        }
    }

    // Straight on, and aslant.
    for ([_]f32{ 0.0, 0.5, 1.0 }) |sideways| {
        var phys_world: VoxelPhysicsWorld = try .init(gpa, &world, .{ -20.0, 4.0, _f64(test_floor_top_m) + 1.0 });
        defer phys_world.deinit();
        phys_world.bindQueryPointers(&world);
        for (0..900) |_| {
            const input: PlayerInput = .{ .move_forward = 1.0, .move_right = sideways, .crouch_held = true };
            try phys_world.stepSimulation(&world, input, 1.0 / 60.0);
        }
        const place: [3]f64 = phys_world.worldPositionF64();
        try expectApproxEqAbs(28.0, place[1], 0.25);
        try expectApproxEqAbs(standing_z_m + 0.667, place[2], 0.08);
    }
}

test "on the way down a low stair the eye stays out of the ceiling" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();
    var world: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
    defer world.deinit();

    // Three steps down, one behind the other, and two blocks past the last of them the lowest ceiling that anybody can
    // stand under, five blocks over the floor.
    const floor_top: i32 = test_floor_top_m * blocks_per_m;
    const last_edge: i32 = 12 * blocks_per_m;
    const stone: voxel.Block = .fromType(blocks.built_ins.stone);
    for (0..3) |which| {
        const step: i32 = _i32(which);
        try world.setBlocks(&vfs, .{
            .low = .{ 0, 0, floor_top + step },
            .high = .{ 8, last_edge - 1 - step, floor_top + step },
        }, stone);
    }
    try world.setBlocks(&vfs, .{
        .low = .{ 0, last_edge + 2, floor_top + 5 },
        .high = .{ 8, last_edge + 20, floor_top + 7 },
    }, stone);
    var phys_world: VoxelPhysicsWorld = try .init(gpa, &world, .{ 1.5, 3.0, _f64(test_floor_top_m) + 2.0 });
    defer phys_world.deinit();
    phys_world.bindQueryPointers(&world);
    const ceiling_from: f64 = _f64(last_edge + 2) / blocks_per_m;
    var offset_before: f32 = 0.0;
    var offset_there: f32 = 0.0;
    for (0..180) |_| {
        try phys_world.stepSimulation(&world, .{ .move_forward = 1.0, .sprint_held = true }, 1.0 / 60.0);
        const eye: [3]f64 = phys_world.eyePositionWorldF64();
        const just_above: [3]i32 = voxel.blockAt(.{ eye[0], eye[1], eye[2] + 0.11 });
        try expect(world.getLoadedBlock(just_above[0], just_above[1], just_above[2]).?.isAir());
        if (eye[1] < ceiling_from) {
            offset_before = phys_world.eye_spring.offset_z;
        } else if (offset_there == 0.0) {
            offset_there = phys_world.eye_spring.offset_z;
        }
    }
    try expect(phys_world.worldPositionF64()[1] > ceiling_from + 5.0);
    // Before the ceiling it is still far above its place, and under it as high as there is room.
    try expect(offset_before > 0.25);
    try expect(offset_there > 0.02 and offset_there < 0.03);
}

test "over the seams of a floor, and along those of a wall, the body goes evenly" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    const built_ins: *const voxel.BuiltInBlocks = &blocks.built_ins;
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();
    var world: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
    defer world.deinit();

    // Each row of blocks across the way is made of something else, and so is the wall, which begins at 6 m.
    const floor_top: i32 = test_floor_top_m * blocks_per_m;
    const kinds = [_]u16{
        built_ins.stone,
        built_ins.dirt,
        built_ins.grass,
        built_ins.sand,
        built_ins.snow,
        built_ins.oak_log,
    };
    for (0..60 * blocks_per_m) |row| {
        const y: i32 = _i32(row) - 20 * blocks_per_m;
        const kind: voxel.Block = .fromType(kinds[row % kinds.len]);
        try world.setBlocks(&vfs, .{
            .low = .{ -20 * blocks_per_m, y, floor_top - 1 },
            .high = .{ 6 * blocks_per_m - 1, y, floor_top - 1 },
        }, kind);
        try world.setBlocks(&vfs, .{
            .low = .{ 6 * blocks_per_m, y, floor_top },
            .high = .{ 6 * blocks_per_m, y, floor_top + 6 },
        }, kind);
    }

    const Way = struct { from_x: f64, yaw: f32 };
    for ([_]Way{
        .{ .from_x = -9.93, .yaw = 0.0 },
        .{ .from_x = -9.93, .yaw = 0.3 },
        .{ .from_x = -16.0, .yaw = 0.785 },
        // Along the wall, leaning on it.
        .{ .from_x = 5.7, .yaw = 0.5 },
    }) |way| {
        for ([_]bool{ false, true }) |is_running| {
            const start: [3]f64 = .{ way.from_x, -14.9, _f64(test_floor_top_m) + 1.0 };
            var phys_world: VoxelPhysicsWorld = try .init(gpa, &world, start);
            defer phys_world.deinit();
            phys_world.bindQueryPointers(&world);
            phys_world.yaw_rad = way.yaw;
            const speed: f64 = (if (is_running) _f64(player_run_speed_mps) else _f64(player_walk_speed_mps)) *
                _f64(cosRad(way.yaw));
            var last_y: f64 = 0.0;
            for (0..180) |tick| {
                const input: PlayerInput = .{ .move_forward = 1.0, .sprint_held = is_running };
                try phys_world.stepSimulation(&world, input, 1.0 / 60.0);
                const place: [3]f64 = phys_world.worldPositionF64();
                // It has fallen half a foot and come up to speed.
                if (tick > 90) {
                    try expectApproxEqAbs(speed, (place[1] - last_y) * 60.0, 0.01 * speed);
                    try expectApproxEqAbs(standing_z_m, place[2], 1.0e-3);
                }
                last_y = place[1];
            }
        }
    }
}

test "a gap one block wide and five high lets a body through, and one of four does not" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();
    var world: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
    defer world.deinit();

    // A wall across the way, three blocks thick and eight high, and two gaps in it, eight meters apart.
    const floor_top: i32 = test_floor_top_m * blocks_per_m;
    const wall_y: i32 = 8 * blocks_per_m;
    const Gap = struct { x: i32, height: i32 };
    const low_gap: Gap = .{ .x = -4 * blocks_per_m, .height = 4 };
    const high_gap: Gap = .{ .x = 4 * blocks_per_m, .height = 5 };
    try world.setBlocks(&vfs, .{
        .low = .{ -12 * blocks_per_m, wall_y, floor_top },
        .high = .{ 12 * blocks_per_m, wall_y + 2, floor_top + 7 },
    }, .fromType(blocks.built_ins.oak_log));
    for ([_]Gap{ low_gap, high_gap }) |gap| {
        try world.setBlocks(&vfs, .{
            .low = .{ gap.x, wall_y, floor_top },
            .high = .{ gap.x, wall_y + 2, floor_top + gap.height - 1 },
        }, .air);
    }

    for ([_]Gap{ low_gap, high_gap }) |gap| {
        const middle_x: f64 = (_f64(gap.x) + 0.5) / blocks_per_m;
        // Straight at it, and up to 12 cm beside: the round front of the body finds its way in.
        for ([_]f64{ -0.12, 0.0, 0.07 }) |beside| {
            for ([_]bool{ false, true }) |is_running| {
                const start: [3]f64 = .{ middle_x + beside, 4.0, _f64(test_floor_top_m) + 1.0 };
                var phys_world: VoxelPhysicsWorld = try .init(gpa, &world, start);
                defer phys_world.deinit();
                phys_world.bindQueryPointers(&world);
                const walk: anyerror!Walk = walkAndWatch(&phys_world, &world, is_running, 7.0, 10.0);
                if (gap.height == high_gap.height) {
                    _ = try walk;
                } else {
                    try expectError(error.NeverArrived, walk);
                    try expect(phys_world.worldPositionF64()[1] < 8.0);
                }
            }
        }
    }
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

    // The layer of chunks that the ground lies in, and the ones above and below it.
    const col_z: i32 = sw.terrain_generator.sampleColumn(1, 1).surface_height;
    for (0..27) |which| {
        _ = try sw.getOrGenerateChunk(&vfs, .{
            .world_x = (_i32(which / 9) - 1) * voxel.chunk_size,
            .world_y = (_i32((which / 3) % 3) - 1) * voxel.chunk_size,
            .world_z = (@divFloor(col_z, voxel.chunk_size) + _i32(which % 3) - 1) * voxel.chunk_size,
        });
    }

    const ground_m: f64 = voxel.heightOf(@max(col_z, sw.terrain_generator.sea_level_z) + 1);
    var phys_world: VoxelPhysicsWorld = try .init(gpa, &sw, .{ 0.5, 0.5, ground_m + 2.0 });
    defer phys_world.deinit();
    phys_world.bindQueryPointers(&sw);

    var tick: usize = 0;
    while (tick < 90) : (tick += 1) {
        try phys_world.stepSimulation(&sw, .{}, 1.0 / 60.0);
    }

    const landed_pos: [3]f64 = phys_world.worldPositionF64();
    const supported_or_swimming: bool = phys_world.player.ground_state == .on_ground or phys_world.in_water;
    try expect(supported_or_swimming);
    // The middle of the body is most of a meter above the ground, or it swims.
    try expect(landed_pos[2] > voxel.heightOf(col_z) - 1.0 and landed_pos[2] < ground_m + 1.5);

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
    var sw: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
    defer sw.deinit();

    // A pool of 5 by 5 m, four deep, filled to the brim: its surface is level with the ground.
    try fillMeters(&sw, &vfs, .{ 8, 8, 6 }, .{ 12, 12, 6 }, blocks.built_ins.sand);
    try fillMeters(&sw, &vfs, .{ 8, 8, 7 }, .{ 12, 12, 10 }, blocks.built_ins.water);
    const surface_z: f64 = _f64(test_floor_top_m);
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

test "who is in the water gets out over a bank of up to two blocks, from any depth, and not over one of four" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    const past_floor: i32 = test_floor_top_m * blocks_per_m;
    for ([_]i32{ 0, 1, 2, 4 }) |bank| {
        for ([_]i32{ 1, 2, 3, 5, 9 }) |depth| {
            var vfs: world_sim.VirtualFs = .initMemory(gpa);
            defer vfs.deinit();
            var sw: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
            defer sw.deinit();
            // A pool of 3 by 6 m whose surface lies `bank` blocks under the ground around it.
            try fillMeters(&sw, &vfs, .{ 4, 1, 5 }, .{ 15, 14, test_floor_top_m - 2 }, blocks.built_ins.dirt);
            var pool: voxel.BlockBox =
                .{ .low = .{ 24, 15, past_floor - bank - depth }, .high = .{ 33, 32, past_floor - 1 } };
            try sw.setBlocks(&vfs, pool, .air);
            pool.high[2] = past_floor - bank - 1;
            try sw.setBlocks(&vfs, pool, .fromType(blocks.built_ins.water));

            const surface_m: f64 = voxel.heightOf(past_floor - bank);
            var phys_world: VoxelPhysicsWorld = try .init(gpa, &sw, .{ 9.67, 8.0, surface_m + 0.4 });
            defer phys_world.deinit();
            for (0..120) |_| {
                try phys_world.stepSimulation(&sw, .{}, 1.0 / 60.0);
            }
            var highest_m: f64 = 0.0;
            for (0..220) |_| {
                try phys_world.stepSimulation(&sw, .{ .move_forward = 1.0 }, 1.0 / 60.0);
                highest_m = @max(highest_m, phys_world.worldPositionF64()[2]);
            }
            const place: [3]f64 = phys_world.worldPositionF64();
            if (bank == 4) {
                try expect(place[1] < 11.0);
                try expect(phys_world.in_water);
            } else {
                // On the dry ground, and over the edge without a leap.
                try expect(place[1] > 12.0);
                try expectApproxEqAbs(standing_z_m, place[2], 0.03);
                try expect(highest_m < standing_z_m + 0.35);
            }
        }
    }
}

test "the eye meets a bush and a torch that nobody bumps into, and what is behind them once they are gone" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    const built_ins: *const voxel.BuiltInBlocks = &blocks.built_ins;
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();
    var sw: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
    defer sw.deinit();
    var phys_world: VoxelPhysicsWorld = try .init(gpa, &sw, .{ -3.4, 4.6, _f64(test_floor_top_m) + 5.0 });
    defer phys_world.deinit();
    const eye_m: [3]f64 = phys_world.eyePositionWorldF64();
    const eye: [3]i32 = voxel.blockAt(eye_m);

    // Along +y: water, two blocks of bush, a torch and a wall. The eye is in a bush itself.
    const InTheWay = struct { ahead: i32, typ: u16 };
    const row = [_]InTheWay{
        .{ .ahead = 4, .typ = built_ins.berry_bush },
        .{ .ahead = 5, .typ = built_ins.berry_bush },
        .{ .ahead = 7, .typ = built_ins.torch },
        .{ .ahead = 9, .typ = built_ins.stone },
    };
    for (row) |thing| {
        try sw.setBlock(&vfs, eye[0], eye[1] + thing.ahead, eye[2], .fromType(thing.typ));
    }
    try sw.setBlock(&vfs, eye[0], eye[1], eye[2], .fromType(built_ins.berry_bush));
    try sw.setBlock(&vfs, eye[0], eye[1] + 2, eye[2], .fromType(built_ins.water));
    phys_world.yaw_rad = 0.0;
    phys_world.pitch_rad = 0.0;
    for (row) |thing| {
        const side_m: f64 = voxel.cornerOf(.{ 0, eye[1] + thing.ahead, 0 })[1];
        const target: BlockRayTarget = phys_world.pickTargetBlock(&sw, 6.5).?;
        try expectEqual([3]i32{ eye[0], eye[1] + thing.ahead, eye[2] }, target.hit_block);
        try expectEqual([3]i32{ eye[0], eye[1] + thing.ahead - 1, eye[2] }, target.place_block);
        try expectEqual([3]i32{ 0, -1, 0 }, target.normal);
        try expectApproxEqAbs(side_m - eye_m[1], target.distance, 1.0e-3);
        try expectEqual(null, phys_world.pickTargetBlock(&sw, target.distance - 0.01));
        try sw.setBlock(&vfs, eye[0], eye[1] + thing.ahead, eye[2], .air);
    }

    // Aslant, up and down and to every side: one bush, wherever the look goes in 1.7 m.
    for (0..24) |which| {
        phys_world.yaw_rad = 0.13 + _f32(which) * 0.53;
        phys_world.pitch_rad = -1.1 + _f32(which % 7) * 0.37;
        const look: [3]f32 = phys_world.lookForward();
        const at: [3]i32 = voxel.blockAt(.{
            eye_m[0] + 1.7 * _f64(look[0]),
            eye_m[1] + 1.7 * _f64(look[1]),
            eye_m[2] + 1.7 * _f64(look[2]),
        });
        try sw.setBlock(&vfs, at[0], at[1], at[2], .fromType(built_ins.berry_bush));
        const target: BlockRayTarget = phys_world.pickTargetBlock(&sw, 3.0).?;
        try expectEqual(at, target.hit_block);
        // The place it is seen at lies in the side that the normal stands on.
        const low_m: [3]f64 = voxel.cornerOf(at);
        for (low_m, eye_m, look, target.normal) |low, from, along, normal| {
            const seen_at: f64 = from + _f64(along * target.distance) - low;
            const side_at: f64 = if (normal > 0) voxel.block_m else 0.0;
            try expect(seen_at > -1.0e-3 and seen_at < voxel.block_m + 1.0e-3);
            try expect(normal == 0 or (@abs(seen_at - side_at) < 1.0e-3 and along * _f32(normal) < 0.0));
        }
        try sw.setBlock(&vfs, at[0], at[1], at[2], .air);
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
    var sw: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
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

test "far from the world's corner everything moves bit for bit as it does near it" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();

    // Twin worlds: B lies 320 m from A, which is 30 chunks.
    var sw_a: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
    defer sw_a.deinit();
    var sw_b: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 30);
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

test "a crate waits in its place while its land is away, and falls on once it is back" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var world: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
    defer world.deinit();
    var physics_world: VoxelPhysicsWorld = try .init(gpa, &world, .{ 25.0, 25.0, 12.0 });
    defer physics_world.deinit();
    const crate: u32 =
        try physics_world.spawnCrateOrBoulder(.{ 5.0, 5.0, 14.0 }, .{ 0.0, 0.0, 0.0 }, false, blocks.built_ins.dirt);
    for (0..10) |_| {
        try physics_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }

    // The land under the crate goes, and what is left of it is a chunk away.
    const under: [2]voxel.ChunkPosition = .{
        .{ .world_x = 0, .world_y = 0, .world_z = 0 },
        .{ .world_x = 0, .world_y = 0, .world_z = voxel.chunk_size },
    };
    var taken: [2]*voxel.Chunk = undefined;
    for (under, &taken) |pos, *chunk| {
        chunk.* = world.loaded_chunks.get(pos).?;
        _ = world.loaded_chunks.remove(pos);
    }
    const before: [3]f64 = physics_world.findDynamicBodyPose(crate).?.world_pos;
    try expect(before[2] > 13.0);
    for (0..120) |_| {
        try physics_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }
    const waiting: [3]f64 = physics_world.findDynamicBodyPose(crate).?.world_pos;
    for (under, taken) |pos, chunk| {
        try world.loaded_chunks.put(gpa, pos, chunk);
    }
    try expectEqual(before, waiting);

    for (0..120) |_| {
        try physics_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }
    const landed: [3]f64 = physics_world.findDynamicBodyPose(crate).?.world_pos;
    try expect(@abs(landed[2] - (_f64(test_floor_top_m) + 0.42)) < 0.03);
}

test "what a stroke dug comes to the hand from wherever the stroke reaches" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();
    var world: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
    defer world.deinit();
    try fillMeters(&world, &vfs, .{ 0, 0, 1 }, .{ 31, 31, test_floor_top_m - 1 }, blocks.built_ins.dirt);
    const digger: *world_sim.PlayerRecord = try world.addPlayer("Digger");
    const pack: *items.Inventory = world.inventories.get(digger.inventory_id).?;
    const dirt: items.ItemId = items_reg.built_ins.dirt;

    // Straight down until the digger stands in the hole, along a slope into the depth, and far away across the ground,
    // where a crate stands in the way. The last time there is no room in the pack.
    for ([_]f32{ -1.45, -0.75, -0.25, -0.75 }, 0..) |look_pitch, which| {
        const place_m: f64 = 4.1 + 6.0 * _f64(which);
        var phys_world: VoxelPhysicsWorld = try .init(gpa, &world, .{ place_m, place_m, standing_z_m });
        defer phys_world.deinit();
        phys_world.pitch_rad = look_pitch;
        const has_room: bool = which < 3;
        if (!has_room) {
            @memset(pack.slots, .fromBaseItem(items_reg.built_ins.river_stone, 1));
        }
        const crate_m: [3]f64 = .{ place_m, place_m + 2.5, _f64(test_floor_top_m) + 0.42 };
        const crate: ?u32 =
            if (which == 2) try phys_world.spawnCrateOrBoulder(crate_m, @splat(0.0), false, dirt) else null;
        const had: u32 = pack.countBaseItem(dirt);
        var dug: u32 = 0;
        var taken: u32 = 0;
        var farthest_m: f32 = 0.0;
        for (0..16 * 12 + 150) |tick| {
            const strikes: bool = tick % 12 == 0 and tick < 16 * 12;
            if (if (strikes) phys_world.pickTargetBlock(&world, stroke_reach) else null) |target| {
                try world.setBlock(&vfs, target.hit_block[0], target.hit_block[1], target.hit_block[2], .air);
                const from_m: [3]f64 = voxel.middleOf(target.hit_block);
                _ = try phys_world.spawnTumblingDrop(from_m, .{ 0.0, 0.0, 3.0 }, blocks.built_ins.dirt, dirt, 1);
                farthest_m = @max(farthest_m, target.distance);
                dug += 1;
            }
            try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
            taken += phys_world.stepDynamicDropsCollection(&items_reg, pack);
        }
        try expect(farthest_m > 2.0);
        try expectEqual(if (has_room) dug else 0, taken);
        try expectEqual(had + taken, pack.countBaseItem(dirt));
        if (crate) |id| {
            const stands_at: [3]f64 = phys_world.findDynamicBodyPose(id).?.world_pos;
            for (crate_m, stands_at) |before, now| {
                try expectApproxEqAbs(before, now, 0.01);
            }
            try expect(phys_world.removeDynamicBodyById(id));
        }
        try expectEqual(dug - taken, phys_world.dynamic_bodies.items.len);
    }
}

test "who is caught in the ground comes out of it, by the shorter way" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();
    var world: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
    defer world.deinit();
    // The floor is seven meters thick here, with a cave in it, two meters high and three meters down.
    const floor_m: i32 = test_floor_top_m;
    try fillMeters(&world, &vfs, .{ 0, 0, floor_m - 7 }, .{ 15, 15, floor_m - 1 }, blocks.built_ins.dirt);
    try fillMeters(&world, &vfs, .{ 8, 0, floor_m - 5 }, .{ 15, 15, floor_m - 4 }, blocks.built_ins.air);

    // In the middle of a block and where four of them meet.
    for ([_]f64{ 3.5, 3.0 }) |aside| {
        for ([_]f64{ 0.04, 0.2, 0.33, 0.5, 0.9, 1.3, 1.7, 2.5, 4.0 }) |depth_m| {
            var phys_world: VoxelPhysicsWorld = try .init(gpa, &world, .{ aside, aside, standing_z_m - depth_m });
            defer phys_world.deinit();
            for (0..30) |_| {
                try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
            }
            try expectApproxEqAbs(standing_z_m, phys_world.worldPositionF64()[2], 0.01);
        }
    }
    // A meter over the cave's roof, and two under the grass.
    var phys_world: VoxelPhysicsWorld = try .init(gpa, &world, .{ 11.5, 5.5, _f64(floor_m) - 2.2 });
    defer phys_world.deinit();
    for (0..60) |_| {
        try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }
    try expectApproxEqAbs(standing_z_m - 5.0, phys_world.worldPositionF64()[2], 0.01);
}

test "the ground alone pushes a crate up that is sunk in it to its middle" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var world: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
    defer world.deinit();
    const floor_m: f64 = _f64(test_floor_top_m);
    // In the middle of a block and where four of them meet.
    for ([_]f64{ 8.5, 8.0 }) |aside| {
        for ([_]f64{ -0.3, 0.05, 0.15, 0.25 }) |depth_m| {
            var phys_world: VoxelPhysicsWorld = try .init(gpa, &world, .{ 2.5, 2.5, standing_z_m });
            defer phys_world.deinit();
            // Not one of `dynamic_bodies`, so `freeCaughtBodies` does not help it.
            const crate: phys.BodyHandle = try phys_world.phys_world.createBody(.{
                .shape = phys_world.crate_box_shape,
                .position = phys_world.worldToLocal(.{ aside, aside, floor_m - depth_m }),
                .motion_type = .dynamic,
                .override_mass = 18.0,
                .friction = 0.58,
                .category = collision_layer_dynamic,
            });
            for (0..180) |_| {
                try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
            }
            const place: Vec = phys_world.phys_world.bodies.data[crate.index()].com_pos;
            const middle_m: f64 = _f64(phys_world.floating_origin[2]) + _f64(place[2]);
            try expectApproxEqAbs(floor_m + 0.42, middle_m, 0.03);
        }
    }
}

test "a stone comes to lie on a block that is set down where it lay, and falls when that one is dug up" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();
    var world: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
    defer world.deinit();
    var phys_world: VoxelPhysicsWorld = try .init(gpa, &world, .{ 2.5, 2.5, standing_z_m });
    defer phys_world.deinit();
    const floor_m: f64 = _f64(test_floor_top_m);
    const at_m: [3]f64 = .{ 8.5, 8.5, floor_m + 0.1 };
    const stone: u32 = try phys_world.spawnHearthStoneBody(at_m, quat_identity, .{ 0.0, 0.0, 0.0 }, 0);
    for (0..180) |_| {
        try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }
    // It sleeps by now.
    const lying: DynamicBodyPose = phys_world.findDynamicBodyPose(stone).?;
    try expect(lying.asleep);
    try expect(lying.world_pos[2] < floor_m + 0.12);

    const box: voxel.BlockBox = .around(voxel.blockAt(lying.world_pos), 0);
    try world.setBlocks(&vfs, box, .fromType(blocks.built_ins.dirt));
    try phys_world.wakeBodiesAt(box);
    for (0..180) |_| {
        try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }
    const lifted: DynamicBodyPose = phys_world.findDynamicBodyPose(stone).?;
    try expect(lifted.asleep);
    try expectApproxEqAbs(lying.world_pos[2] + voxel.block_m, lifted.world_pos[2], 0.03);

    try world.setBlocks(&vfs, box, .air);
    try phys_world.wakeBodiesAt(box);
    for (0..180) |_| {
        try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }
    const fallen: DynamicBodyPose = phys_world.findDynamicBodyPose(stone).?;
    try expectApproxEqAbs(lying.world_pos[2], fallen.world_pos[2], 0.03);
}

test "100-body rigid-body stacking stability on voxel_grid without tunneling or NaN" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();

    var sw: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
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

    var sw: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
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

    var sw: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
    defer sw.deinit();

    // A pool of 5 by 5 m, two meters deep, on the floor and in it, for the boat to float in.
    try fillMeters(&sw, &vfs, .{ 8, 8, 9 }, .{ 12, 12, 9 }, blocks.built_ins.sand);
    try fillMeters(&sw, &vfs, .{ 8, 8, 10 }, .{ 12, 12, 11 }, blocks.built_ins.water);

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

    // Explicit aim-ray origin ahead of the crate must ignore the crate behind it (zero back-occlusion).
    const behind_hit: ?EntityRayHit = bubble.sim.pickDynamicEntityFromRay(.{ 5.0, 9.5, 11.5 }, .{ 0.0, 1.0, 0.0 }, 6.0);
    try expect(behind_hit == null);
    const ahead_hit: ?EntityRayHit = bubble.sim.pickDynamicEntityFromRay(.{ 5.0, 6.0, 11.5 }, .{ 0.0, 1.0, 0.0 }, 6.0);
    try expect(ahead_hit != null);
    try expectEqual(crate_id, ahead_hit.?.entity_id);

    // Verify radial explosion wakes and imparts impulse to nearby dynamic bodies.
    const blasted: u32 = bubble.sim.applyRadialExplosion(.{ 5.0, 8.0, 11.2 }, 6.0, 140.0);
    try expect(blasted >= 2);
}

test "player-dropped stack waits before pickup, stays ahead without boomeranging, and keeps tool durability" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var sw: world_sim.ServerWorld = try buildFlatTestWorld(gpa, &blocks, &items_reg, 0);
    defer sw.deinit();

    var sim: VoxelPhysicsWorld = try .init(gpa, &sw, .{ 5.0, 5.0, 11.0 });
    defer sim.deinit();

    var slots: [9]items.ItemStack = @splat(items.ItemStack.empty);
    var pack: items.Inventory = .{ .slots = &slots, .is_active = true };

    var pickaxe: items.ProceduralTool = items_reg.forgeTool(
        0x1234,
        items_reg.built_ins.iron_ingot,
        items_reg.built_ins.stick,
        items_reg.built_ins.stick,
    );
    _ = pickaxe.consumeDurability(7);
    const saved_durability: u32 = pickaxe.durability;

    // Dropped 2.2 m ahead of the player: stays physically on the ground even after 3 seconds.
    const drop_eid: u32 = try sim.spawnDroppedStack(
        .{ 5.0, 7.2, 11.2 },
        .{ 0.0, 0.0, 0.0 },
        0,
        items.ItemStack.fromTool(pickaxe),
        .{ 0.65, 0.70, 0.78 },
    );
    sim.setBodyNetId(drop_eid, 77);
    sim.dynamic_bodies.items[0].age_sec = 3.0;
    try expectEqual(@as(u32, 0), sim.stepDynamicDropsCollection(&items_reg, &pack));
    try expectEqual(@as(usize, 1), sim.dynamic_bodies.items.len);

    // Even standing right beside a player-dropped tool must keep it resting on the ground (no auto-vacuum).
    sim.player.position = vec(5.0, 7.2, 11.2);
    sim.dynamic_bodies.items[0].age_sec = 5.0;
    try expectEqual(@as(u32, 0), sim.stepDynamicDropsCollection(&items_reg, &pack));
    try expectEqual(@as(usize, 1), sim.dynamic_bodies.items.len);

    // Explicit stow (`E`) collects it cleanly with identical forged tool durability and returns its net_id.
    var taken_net_id: u32 = 0;
    try expectEqual(
        VoxelPhysicsWorld.CollectDropOutcome.collected,
        sim.collectDynamicDropByEntityId(drop_eid, &items_reg, &pack, &taken_net_id),
    );
    try expectEqual(@as(u32, 77), taken_net_id);
    try expectEqual(@as(usize, 0), sim.dynamic_bodies.items.len);
    try expect(pack.slots[0].payload == .procedural_tool);
    try expectEqual(saved_durability, pack.slots[0].payload.procedural_tool.durability);
}

test "stream chute floats firewood logs downstream and exports WaterObstacles" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();

    var sw: world_sim.ServerWorld = .init(gpa, 42, &blocks, &items_reg);
    defer sw.deinit();

    const lm: landmarks.Landmark = sw.terrain_generator.landmarkIn(0, 0) orelse return error.TestUnexpectedResult;
    const chute: stream_chute.StreamChute = lm.chute;
    try expect(chute.active);
    const mid: stream_chute.Node = chute.nodes[9];
    const mid_z: f32 = chute.water_m + mid.bed_rise_m;
    const start_pos: [3]f64 = .{
        _f64(mid.xy[0]),
        _f64(mid.xy[1]),
        _f64(mid_z + 0.55),
    };
    const mid_block: [3]i32 = .{
        @floor(mid.xy[0] * _f32(blocks_per_m)),
        @floor(mid.xy[1] * _f32(blocks_per_m)),
        @floor(mid_z * _f32(blocks_per_m)),
    };
    const base_cp: voxel.ChunkPosition = .{
        .world_x = @divFloor(mid_block[0], voxel.chunk_size) * voxel.chunk_size,
        .world_y = @divFloor(mid_block[1], voxel.chunk_size) * voxel.chunk_size,
        .world_z = @divFloor(mid_block[2], voxel.chunk_size) * voxel.chunk_size,
    };
    var cx: i32 = -1;
    while (cx <= 1) : (cx += 1) {
        var cy: i32 = -1;
        while (cy <= 1) : (cy += 1) {
            var cz: i32 = -1;
            while (cz <= 1) : (cz += 1) {
                _ = try sw.getOrGenerateChunk(&vfs, .{
                    .world_x = base_cp.world_x + cx * voxel.chunk_size,
                    .world_y = base_cp.world_y + cy * voxel.chunk_size,
                    .world_z = base_cp.world_z + cz * voxel.chunk_size,
                });
            }
        }
    }

    var pw: VoxelPhysicsWorld = try .init(gpa, &sw, .{
        _f64(mid.xy[0]) + 2.5,
        _f64(mid.xy[1]),
        _f64(mid_z) + 1.5,
    });
    defer pw.deinit();
    pw.bindQueryPointers(&sw);

    const log_id: u32 = try pw.spawnFirewoodBody(
        start_pos,
        quat_identity,
        .{ 0.0, 0.0, 0.0 },
        .firewood_log,
        0,
    );

    const input: PlayerInput = .{};
    var tick: usize = 0;
    while (tick < 90) : (tick += 1) {
        try pw.stepSimulation(&sw, input, 1.0 / 60.0);
    }

    const pose: DynamicBodyPose = pw.findDynamicBodyPose(log_id) orelse return error.TestUnexpectedResult;
    const end_dx: f32 = @floatCast(pose.world_pos[0] - start_pos[0]);
    const end_dy: f32 = @floatCast(pose.world_pos[1] - start_pos[1]);
    const drift_m: f32 = sqrt(end_dx * end_dx + end_dy * end_dy);
    try expect(drift_m > 0.6);

    // Move player near the log so `collectStreamObstacles` captures both player and floating log.
    pw.player.position = pw.worldToLocal(.{ pose.world_pos[0] + 1.5, pose.world_pos[1], pose.world_pos[2] + 0.5 });
    var obstacles: [stream_chute.max_water_obstacles]stream_chute.WaterObstacle = undefined;
    const obs_count: usize = pw.collectStreamObstacles(&obstacles);
    try expect(obs_count >= 2);
    try expect(obstacles[0].active and obstacles[1].active);
    try expect(obstacles[1].radius_m > 0.1);
}
