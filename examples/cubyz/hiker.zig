//! Single Hiker Door: Physics Capsule, MatchedCharacter & Outline Silhouette Skeleton
//! (`examples/cubyz/hiker.zig`)
//!
//! Implements the `Hiker` seam from `src/notes/robot_oft_plan.md` (section 7.2) plus Alex's and
//! Charlie3's shared pose contract:
//!   - Drives `VoxelPhysicsWorld` from `buttons.Asked` (or syncs cleanly from an externally stepped
//!     physics capsule during transition);
//!   - Uses `zimr.matched_character` (`Motions`, `MatchedCharacter`, `character_input.CharacterInput`)
//!     when `cubyz_opts.enable_client` is enabled, supporting both direct take loading and off-thread
//!     background `Motions` installation (`installMotions`), with Geno's exact `y_up_to_z_up` bridge;
//!   - Smooths ground height under the hips (`smoothed_ground_z`) until `src/robot_climb.zig` lays
//!     feet onto uneven terrain columns frame by frame;
//!   - Exposes one unified `PoseSnapshot` read/set door (`readPose` / `setPose`) with the root
//!     (pelvis) first followed by every limb part in `pose_part_order` fixed order, shared by
//!     Charlie3's P2P pose replication and Alex's DynaFlow walking body;
//!   - Emits `[]OutlineSegment` capsules every frame so `renderer.zig` can draw the close local
//!     player as a clean see-through outline (and `shadow_casters.zig` can cast moving shadows from
//!     the exact same capsule list).
//!
//! Architectural invariant: ZERO mutable module globals.
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const endsWith = std.mem.endsWith;
const startsWith = std.mem.startsWith;
const zm = @import("zm");
const cubyz_opts = @import("cubyz_opts");
const world_sim = @import("world_sim.zig");
const physics = @import("physics.zig");
const buttons = @import("buttons.zig");

const has_matched_character: bool = cubyz_opts.enable_client;
const mm = if (has_matched_character) @import("zimr").motion_matching else void;
const mc = if (has_matched_character) @import("zimr").matched_character else void;
const ci = if (has_matched_character) @import("zimr").character_input else void;

const Allocator = std.mem.Allocator;
const Quat = zm.Quat;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _usize = zm._usize;
const atan2Rad = zm.atan2Rad;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const conjugate = zm.conjugate;
const cosRad = zm.cosRad;
const exp = zm.exp;
const length3 = zm.length3;
const pi = zm.pi;
const qmul = zm.qmul;
const quatFromAxisAngle = zm.quatFromAxisAngle;
const quat_identity = zm.quat_identity;
const rotate = zm.rotate;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const vec = zm.vec;
const wrapAngleRad = zm.wrapAngleRad;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

/// Exact Y-up -> Z-up rotation used by Geno and DynaFlow (`src/robot_geno.zig`, +90 deg around X):
/// Y-up `+X -> +X`, `+Y (up) -> +Z (up)`, `+Z -> -Y`.
pub const y_up_to_z_up: Quat = .{ 0.70710678, 0.0, 0.0, 0.70710678 };

/// Distance from `VoxelPhysicsWorld.player.position` (capsule center) down to the soles of the feet.
pub const capsule_center_to_feet_m: f32 = physics.player_stand_half_height + physics.player_radius + 0.02;
/// Full standing height of the hiker's capsule collider, in meters.
pub const capsule_total_height_m: f32 = 2.0 * (physics.player_stand_half_height + physics.player_radius);
/// Re-anchor distance for the motion matching f32 local frame so distant worlds stay crisp.
pub const mm_reanchor_distance_m: f64 = 128.0;
/// Maximum number of outline capsule segments emitted by one hiker pose.
pub const max_outline_segments: usize = 48;

/// Which hand is being opened or closed (section 7.2).
pub const Hand = enum(u8) { left = 0, right = 1 };

/// High-level physical activity state of the hiker (section 7.2 `doing()`).
pub const Doing = enum(u8) {
    standing,
    walking,
    running,
    crouching,
    crawling,
    sitting,
    wading,
    swimming,
    falling,
    climbing,
    lying,
    getting_up,
};

/// Which animation backend currently drives the hiker's pose.
pub const PoseSource = enum(u8) {
    procedural,
    matched_character,
    external_pose,
};

/// Semantic body region for each articulated joint / silhouette capsule.
pub const BodyPart = enum(u8) {
    pelvis,
    spine,
    chest,
    neck,
    head,
    upper_arm_l,
    forearm_l,
    hand_l,
    upper_arm_r,
    forearm_r,
    hand_r,
    thigh_l,
    shin_l,
    foot_l,
    thigh_r,
    shin_r,
    foot_r,
    backpack,
};

/// Fixed part order for reading and setting a hiker's full articulated pose in one place
/// (shared by local motion matching, Alex's DynaFlow walking body, and Charlie3's P2P sync).
/// Index 0 is always the root (`.pelvis`), followed by spine, head, arms, and legs.
pub const pose_part_order = [_]BodyPart{
    .pelvis,
    .spine,
    .chest,
    .neck,
    .head,
    .upper_arm_l,
    .forearm_l,
    .hand_l,
    .upper_arm_r,
    .forearm_r,
    .hand_r,
    .thigh_l,
    .shin_l,
    .foot_l,
    .thigh_r,
    .shin_r,
    .foot_r,
};

/// Number of articulated parts carried in `PoseSnapshot` (root + 16 body parts).
pub const pose_part_count: usize = pose_part_order.len;

/// Index of a part inside `pose_part_order`, or null for non-skeleton accessories like `.backpack`.
pub fn posePartIndex(part: BodyPart) ?usize {
    return switch (part) {
        .pelvis => 0,
        .spine => 1,
        .chest => 2,
        .neck => 3,
        .head => 4,
        .upper_arm_l => 5,
        .forearm_l => 6,
        .hand_l => 7,
        .upper_arm_r => 8,
        .forearm_r => 9,
        .hand_r => 10,
        .thigh_l => 11,
        .shin_l => 12,
        .foot_l => 13,
        .thigh_r => 14,
        .shin_r => 15,
        .foot_r => 16,
        .backpack => null,
    };
}

/// Parent index in `pose_part_order` for each articulated part (`-1` for root `.pelvis`).
pub const pose_part_parents = [pose_part_count]i8{
    -1, // 0: pelvis (root)
    0, // 1: spine -> pelvis
    1, // 2: chest -> spine
    2, // 3: neck -> chest
    3, // 4: head -> neck
    2, // 5: upper_arm_l -> chest
    5, // 6: forearm_l -> upper_arm_l
    6, // 7: hand_l -> forearm_l
    2, // 8: upper_arm_r -> chest
    8, // 9: forearm_r -> upper_arm_r
    9, // 10: hand_r -> forearm_r
    0, // 11: thigh_l -> pelvis
    11, // 12: shin_l -> thigh_l
    12, // 13: foot_l -> shin_l
    0, // 14: thigh_r -> pelvis
    14, // 15: shin_r -> thigh_r
    15, // 16: foot_r -> shin_r
};

/// Floating-origin-local capsule endpoints returned by `OutlineSegment.toLocalEndpoints`.
pub const LocalEndpoints = struct {
    from: Vec3,
    to: Vec3,
};

/// One world-space capsule segment emitted for the local player's see-through outline silhouette
/// pass (and reusable verbatim for moving capsule shadows).
pub const OutlineSegment = struct {
    from_world: [3]f64,
    to_world: [3]f64,
    radius_m: f32,
    part: BodyPart,

    /// Convert both endpoints into floating-origin-local `f32` coordinates for GPU upload.
    pub fn toLocalEndpoints(self: OutlineSegment, floating_origin: [3]i32) LocalEndpoints {
        return .{
            .from = .{
                @floatCast(self.from_world[0] - _f64(floating_origin[0])),
                @floatCast(self.from_world[1] - _f64(floating_origin[1])),
                @floatCast(self.from_world[2] - _f64(floating_origin[2])),
            },
            .to = .{
                @floatCast(self.to_world[0] - _f64(floating_origin[0])),
                @floatCast(self.to_world[1] - _f64(floating_origin[1])),
                @floatCast(self.to_world[2] - _f64(floating_origin[2])),
            },
        };
    }
};

/// World pose of one semantic body part (section 7.2 `partPlace`).
pub const PartPose = struct {
    pos_world: [3]f64,
    rot_zup: Quat,
};

/// Complete articulated pose of one hiker: root first (`parts[0]` = `.pelvis`), then every limb
/// part in `pose_part_order` fixed order. Read via `Hiker.readPose` and applied via `Hiker.setPose`.
pub const PoseSnapshot = struct {
    /// World-space position of the root (`.pelvis`, Z-up meters).
    root_pos_world: [3]f64 = .{ 0.0, 0.0, 0.86 },
    /// World-space orientation of the root (`.pelvis`, unit Z-up quaternion).
    root_rot_zup: Quat = quat_identity,
    /// Articulated parts in `pose_part_order` (`parts[0]` always mirrors the root).
    parts: [pose_part_count]PartPose = @splat(.{
        .pos_world = .{ 0.0, 0.0, 0.0 },
        .rot_zup = quat_identity,
    }),
    /// High-level activity state when captured.
    doing: Doing = .standing,
};

/// Convert a Y-up motion-matching position or velocity vector to Cubyz Z-up.
pub fn yUpToZUp(v_yup: Vec) Vec {
    return rotate(y_up_to_z_up, v_yup);
}

/// Convert a Cubyz Z-up position or velocity vector to Y-up motion-matching space.
pub fn zUpToYUp(v_zup: Vec) Vec {
    return rotate(conjugate(y_up_to_z_up), v_zup);
}

/// Convert a Y-up motion-matching joint quaternion to Cubyz Z-up.
pub fn yUpQuatToZUp(q_yup: Quat) Quat {
    return qmul(y_up_to_z_up, q_yup);
}

/// Convert a horizontal Z-up facing direction `(dx, dy)` into Y-up motion-matching anchor yaw
/// (`+Z` forward at `yaw = 0`, `+X` right at `yaw = +pi/2`).
pub fn zUpDirToYUpYaw(dir_xy: Vec2) f32 {
    const dir_yup: Vec = zUpToYUp(vec(dir_xy[0], dir_xy[1], 0.0));
    return atan2Rad(dir_yup[0], dir_yup[2]);
}

/// Convert a Y-up motion-matching anchor yaw back into a unit horizontal Z-up direction `(dx, dy)`.
pub fn yUpYawToZUpDir(yaw_yup: f32) Vec2 {
    const dir_yup: Vec = vec(sinRad(yaw_yup), 0.0, cosRad(yaw_yup));
    const dir_zup: Vec = yUpToZUp(dir_yup);
    return .{ dir_zup[0], dir_zup[1] };
}

/// Convert Cubyz camera/player yaw (`0` -> `+Y` north, `+pi/2` -> `+X` east) to a unit Z-up XY vector.
pub fn cubyzYawToDirXY(yaw_rad: f32) Vec2 {
    return .{ sinRad(yaw_rad), cosRad(yaw_rad) };
}

/// Convert a horizontal Z-up direction vector to Cubyz yaw (`0` -> `+Y` north, `+pi/2` -> `+X` east).
pub fn dirXYToCubyzYaw(dir_xy: Vec2) f32 {
    return atan2Rad(dir_xy[0], dir_xy[1]);
}

/// Capsule radius heuristic per semantic body part for a natural readable close-up outline.
pub fn radiusForPart(part: BodyPart) f32 {
    return switch (part) {
        .pelvis => 0.135,
        .spine => 0.140,
        .chest => 0.155,
        .neck => 0.062,
        .head => 0.108,
        .upper_arm_l, .upper_arm_r => 0.056,
        .forearm_l, .forearm_r => 0.046,
        .hand_l, .hand_r => 0.038,
        .thigh_l, .thigh_r => 0.078,
        .shin_l, .shin_r => 0.058,
        .foot_l, .foot_r => 0.046,
        .backpack => 0.150,
    };
}

/// ASCII case-insensitive substring match without allocations.
fn containsAsciiCaseInsensitive(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) {
        return false;
    }
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        var matched: bool = true;
        var j: usize = 0;
        while (j < needle.len) : (j += 1) {
            if (std.ascii.toLower(haystack[i + j]) != std.ascii.toLower(needle[j])) {
                matched = false;
                break;
            }
        }
        if (matched) {
            return true;
        }
    }
    return false;
}

/// Classify a skeleton joint name (LAFAN1 / Geno / Mixamo conventions) into a `BodyPart`.
fn classifyJointName(name: []const u8) BodyPart {
    const is_left: bool = containsAsciiCaseInsensitive(name, "left") or
        startsWith(u8, name, "L_") or
        endsWith(u8, name, "_L");
    if (containsAsciiCaseInsensitive(name, "head")) {
        return .head;
    }
    if (containsAsciiCaseInsensitive(name, "neck")) {
        return .neck;
    }
    if (containsAsciiCaseInsensitive(name, "spine2") or containsAsciiCaseInsensitive(name, "chest")) {
        return .chest;
    }
    if (containsAsciiCaseInsensitive(name, "spine")) {
        return .spine;
    }
    if (containsAsciiCaseInsensitive(name, "hip") or containsAsciiCaseInsensitive(name, "pelvis")) {
        return .pelvis;
    }
    if (containsAsciiCaseInsensitive(name, "upleg") or containsAsciiCaseInsensitive(name, "thigh")) {
        return if (is_left) .thigh_l else .thigh_r;
    }
    if (containsAsciiCaseInsensitive(name, "leg") or containsAsciiCaseInsensitive(name, "shin")) {
        return if (is_left) .shin_l else .shin_r;
    }
    if (containsAsciiCaseInsensitive(name, "foot") or containsAsciiCaseInsensitive(name, "toe")) {
        return if (is_left) .foot_l else .foot_r;
    }
    if (containsAsciiCaseInsensitive(name, "forearm") or containsAsciiCaseInsensitive(name, "lowerarm")) {
        return if (is_left) .forearm_l else .forearm_r;
    }
    if (containsAsciiCaseInsensitive(name, "hand") or containsAsciiCaseInsensitive(name, "wrist")) {
        return if (is_left) .hand_l else .hand_r;
    }
    if (containsAsciiCaseInsensitive(name, "arm") or containsAsciiCaseInsensitive(name, "shoulder")) {
        return if (is_left) .upper_arm_l else .upper_arm_r;
    }
    return .spine;
}

/// Normalize a 2D vector or return null when near zero length.
fn normalize2OrNull(v: Vec2) ?Vec2 {
    const len_sq: f32 = v[0] * v[0] + v[1] * v[1];
    if (len_sq <= 1.0e-8) {
        return null;
    }
    const inv_len: f32 = 1.0 / sqrt(len_sq);
    return .{ v[0] * inv_len, v[1] * inv_len };
}

/// Derive high-level `Doing` state from posture, support, water depth, and horizontal speed.
fn classifyDoing(
    height: buttons.Wish.Height,
    on_ground: bool,
    water_depth_m: f32,
    horiz_speed_mps: f32,
) Doing {
    if (water_depth_m >= 1.05) {
        return .swimming;
    }
    if (!on_ground) {
        return .falling;
    }
    if (water_depth_m >= 0.25) {
        return .wading;
    }
    return switch (height) {
        .sitting => .sitting,
        .crawling => .crawling,
        .crouching => .crouching,
        .upright => if (horiz_speed_mps >= 2.6)
            .running
        else if (horiz_speed_mps >= 0.25)
            .walking
        else
            .standing,
    };
}

/// Emit `OutlineSegment` capsules from a `PoseSnapshot`'s fixed parent hierarchy.
pub fn emitSegmentsFromPose(
    pose: *const PoseSnapshot,
    wearing_backpack: bool,
    out: []OutlineSegment,
) []OutlineSegment {
    var count: usize = 0;
    for (pose_part_order, pose_part_parents, 0..) |part, parent_idx, idx| {
        if (parent_idx < 0 or count >= out.len) {
            continue;
        }
        const from: [3]f64 = pose.parts[@intCast(parent_idx)].pos_world;
        const to: [3]f64 = pose.parts[idx].pos_world;
        const dx: f64 = to[0] - from[0];
        const dy: f64 = to[1] - from[1];
        const dz: f64 = to[2] - from[2];
        if (dx * dx + dy * dy + dz * dz < 1.0e-4) {
            continue;
        }
        out[count] = .{
            .from_world = from,
            .to_world = to,
            .radius_m = radiusForPart(part),
            .part = part,
        };
        count += 1;
    }
    if (wearing_backpack and count < out.len) {
        const chest: [3]f64 = pose.parts[2].pos_world;
        const spine: [3]f64 = pose.parts[1].pos_world;
        const back_dir: Vec = rotate(pose.parts[2].rot_zup, vec(0.0, -0.18, 0.0));
        out[count] = .{
            .from_world = .{
                spine[0] + _f64(back_dir[0]),
                spine[1] + _f64(back_dir[1]),
                spine[2] + _f64(back_dir[2]),
            },
            .to_world = .{
                chest[0] + _f64(back_dir[0]),
                chest[1] + _f64(back_dir[1]),
                chest[2] + _f64(back_dir[2]),
            },
            .radius_m = radiusForPart(.backpack),
            .part = .backpack,
        };
        count += 1;
    }
    return out[0..count];
}

/// Matched-character runtime owned inside `Hiker` when compiled for client builds.
/// Wraps `zimr.matched_character.Motions` + `MatchedCharacter` so standing holds steady,
/// travel/turn/lie/get-up share one input (`CharacterInput`), and off-thread jobs can hand
/// completed `Motions` straight in via `installMotions`.
const MotionState = if (has_matched_character) struct {
    motions: ?mc.Motions = null,
    character: ?mc.MatchedCharacter = null,
    search_heap: mm.SearchHeap = .{ .lower_bounds = &.{}, .nodes = &.{} },
    origin_world: [3]f64 = .{ 0.0, 0.0, 0.0 },
    needs_snap: bool = true,

    fn deinit(self: *MotionState, gpa: Allocator) void {
        if (self.character) |*ch| {
            ch.deinit(gpa);
            self.character = null;
        }
        self.search_heap.deinit(gpa);
        self.search_heap = .{ .lower_bounds = &.{}, .nodes = &.{} };
        if (self.motions) |*m| {
            m.deinit();
            self.motions = null;
        }
    }

    fn snapOrigin(self: *MotionState, feet_world: [3]f64) void {
        self.origin_world = feet_world;
        self.needs_snap = true;
    }

    fn isActive(self: *const MotionState) bool {
        return self.motions != null and self.character != null;
    }

    /// Take ownership of an already-built `mc.Motions` (e.g. decoded in a background job after
    /// the first picture) and initialize `MatchedCharacter` + `SearchHeap`.
    fn installMotions(
        self: *MotionState,
        gpa: Allocator,
        new_motions: mc.Motions,
        feet_world: [3]f64,
    ) !void {
        var owned_motions: mc.Motions = new_motions;
        errdefer owned_motions.deinit();

        var new_heap: mm.SearchHeap = try owned_motions.database.makeSearchHeap(gpa);
        errdefer new_heap.deinit(gpa);

        var settings: mc.Settings = .{};
        settings.controller.mirrors = owned_motions.database.hasMirrorImages();
        settings.controller.steering.velocity_share = 0.85;
        settings.controller.steering.turning_share = 0.85;
        const new_char: mc.MatchedCharacter = try .init(gpa, &owned_motions, settings);

        self.deinit(gpa);
        self.motions = owned_motions;
        self.search_heap = new_heap;
        self.character = new_char;
        self.origin_world = feet_world;
        self.needs_snap = true;
    }

    /// Synchronous convenience loader for travel takes (tests / fallback).
    fn loadTakes(
        self: *MotionState,
        gpa: Allocator,
        take_slices: []const []const u8,
        feet_world: [3]f64,
    ) !usize {
        if (take_slices.len == 0) {
            return 0;
        }
        const files: []mc.TakeFile = try gpa.alloc(mc.TakeFile, take_slices.len);
        defer gpa.free(files);
        for (take_slices, files) |bytes, *entry| {
            entry.* = .{
                .take = .{ .name = "travel", .use = .travel },
                .bytes = bytes,
            };
        }
        const built: mc.Motions = try .init(gpa, files, null);
        try self.installMotions(gpa, built, feet_world);
        return take_slices.len;
    }

    fn step(
        self: *MotionState,
        feet_world: [3]f64,
        ground_z: f64,
        facing_xy: Vec2,
        asked: buttons.Asked,
        dt: f32,
    ) ?[3]f64 {
        const motions: *const mc.Motions = &(self.motions orelse return null);
        const ch: *mc.MatchedCharacter = &(self.character orelse return null);
        const ctrl: *mm.Controller = &ch.controller;

        // Re-center the f32 motion-matching local origin when hiking far across the island.
        const dx_orig: f64 = feet_world[0] - self.origin_world[0];
        const dy_orig: f64 = feet_world[1] - self.origin_world[1];
        const dz_orig: f64 = ground_z - self.origin_world[2];
        if (dx_orig * dx_orig + dy_orig * dy_orig + dz_orig * dz_orig >
            mm_reanchor_distance_m * mm_reanchor_distance_m)
        {
            self.origin_world = .{ feet_world[0], feet_world[1], ground_z };
            self.needs_snap = true;
        }

        const rel_zup: Vec = vec(
            @floatCast(feet_world[0] - self.origin_world[0]),
            @floatCast(feet_world[1] - self.origin_world[1]),
            0.0,
        );
        const target_yup: Vec = zUpToYUp(rel_zup);
        const target_yaw_yup: f32 = zUpDirToYUpYaw(facing_xy);

        const anchor_err: f32 = length3(vec(
            target_yup[0] - ctrl.anchor_position[0],
            0.0,
            target_yup[2] - ctrl.anchor_position[2],
        ));
        const pull_share: f32 = if (self.needs_snap or anchor_err > 1.5)
            1.0
        else
            clamp01(1.0 - exp(-10.0 * dt));

        ctrl.pullAnchor(.{
            .position = target_yup,
            .yaw = target_yaw_yup,
            .share = pull_share,
            .toes = .go_along,
        });
        self.needs_snap = false;

        const vel_yup: Vec = zUpToYUp(vec(asked.velocity[0], asked.velocity[1], 0.0));
        const aim_yup: ?Vec = if (asked.facing) |f| zUpToYUp(vec(f[0], f[1], 0.0)) else null;
        const input: ci.CharacterInput = .{
            .velocity = vel_yup,
            .aim_direction = aim_yup,
            .action = .move,
        };
        ch.step(motions, &self.search_heap, input, .{}, dt);

        const first_take: mm.PreparedTake = motions.database.takes.items[0];
        const chest_yup: Vec = ctrl.global_positions[first_take.roles.chest];
        const chest_zup: Vec = yUpToZUp(chest_yup);
        return .{
            self.origin_world[0] + _f64(chest_zup[0]),
            self.origin_world[1] + _f64(chest_zup[1]),
            ground_z + _f64(chest_zup[2]),
        };
    }

    fn readPose(
        self: *const MotionState,
        ground_z: f64,
        doing_state: Doing,
    ) ?PoseSnapshot {
        const motions: *const mc.Motions = &(self.motions orelse return null);
        const ch: *const mc.MatchedCharacter = &(self.character orelse return null);
        const ctrl: *const mm.Controller = &ch.controller;
        const first_take: mm.PreparedTake = motions.database.takes.items[0];
        const names: []const []const u8 = first_take.skeleton.names;
        const roles: mm.TakeRoles = first_take.roles;

        var pose: PoseSnapshot = .{ .doing = doing_state };
        var filled: [pose_part_count]bool = @splat(false);

        const writeJoint = struct {
            fn at(
                origin_w: [3]f64,
                gz: f64,
                pos_yup: Vec,
                rot_yup: Quat,
            ) PartPose {
                const pos_zup: Vec = yUpToZUp(pos_yup);
                return .{
                    .pos_world = .{
                        origin_w[0] + _f64(pos_zup[0]),
                        origin_w[1] + _f64(pos_zup[1]),
                        gz + _f64(pos_zup[2]),
                    },
                    .rot_zup = yUpQuatToZUp(rot_yup),
                };
            }
        }.at;

        // Assign known canonical role joints first so root, torso, head, legs, and hands are exact.
        const role_map = [_]struct { idx: usize, joint: usize }{
            .{ .idx = 0, .joint = roles.hips },
            .{ .idx = 1, .joint = roles.spine },
            .{ .idx = 2, .joint = roles.chest },
            .{ .idx = 4, .joint = roles.head },
            .{ .idx = 11, .joint = roles.legs[0].thigh },
            .{ .idx = 12, .joint = roles.legs[0].shin },
            .{ .idx = 13, .joint = roles.legs[0].foot },
            .{ .idx = 14, .joint = roles.legs[1].thigh },
            .{ .idx = 15, .joint = roles.legs[1].shin },
            .{ .idx = 16, .joint = roles.legs[1].foot },
        };
        for (role_map) |rm| {
            pose.parts[rm.idx] = writeJoint(
                self.origin_world,
                ground_z,
                ctrl.global_positions[rm.joint],
                ctrl.global_rotations[rm.joint],
            );
            filled[rm.idx] = true;
        }
        if (roles.hands[0]) |lh| {
            pose.parts[7] = writeJoint(
                self.origin_world,
                ground_z,
                ctrl.global_positions[lh],
                ctrl.global_rotations[lh],
            );
            filled[7] = true;
        }
        if (roles.hands[1]) |rh| {
            pose.parts[10] = writeJoint(
                self.origin_world,
                ground_z,
                ctrl.global_positions[rh],
                ctrl.global_rotations[rh],
            );
            filled[10] = true;
        }

        // Fill neck, upper arms, and forearms from skeleton joint names.
        for (names, 0..) |name, j_idx| {
            const part: BodyPart = classifyJointName(name);
            const p_idx: usize = posePartIndex(part) orelse continue;
            if (!filled[p_idx]) {
                pose.parts[p_idx] = writeJoint(
                    self.origin_world,
                    ground_z,
                    ctrl.global_positions[j_idx],
                    ctrl.global_rotations[j_idx],
                );
                filled[p_idx] = true;
            }
        }
        // Any unfilled slot falls back to its parent pose so every part stays valid in world space.
        for (pose_part_parents, 0..) |parent_idx, idx| {
            if (!filled[idx] and parent_idx >= 0) {
                pose.parts[idx] = pose.parts[@intCast(parent_idx)];
            }
        }
        pose.root_pos_world = pose.parts[0].pos_world;
        pose.root_rot_zup = pose.parts[0].rot_zup;
        return pose;
    }

    fn emitSegments(
        self: *const MotionState,
        ground_z: f64,
        out: []OutlineSegment,
    ) []OutlineSegment {
        const motions: *const mc.Motions = &(self.motions orelse return out[0..0]);
        const ch: *const mc.MatchedCharacter = &(self.character orelse return out[0..0]);
        const ctrl: *const mm.Controller = &ch.controller;
        const first_take: mm.PreparedTake = motions.database.takes.items[0];
        const parents: []const i32 = first_take.skeleton.parents;
        const names: []const []const u8 = first_take.skeleton.names;
        var count: usize = 0;

        for (parents, 0..) |parent_idx, joint_idx| {
            if (parent_idx < 0 or count >= out.len) {
                continue;
            }
            const p_from_yup: Vec = ctrl.global_positions[_usize(parent_idx)];
            const p_to_yup: Vec = ctrl.global_positions[joint_idx];
            if (length3(p_to_yup - p_from_yup) < 0.03) {
                continue;
            }
            const p_from_zup: Vec = yUpToZUp(p_from_yup);
            const p_to_zup: Vec = yUpToZUp(p_to_yup);
            const part: BodyPart = classifyJointName(names[joint_idx]);
            out[count] = .{
                .from_world = .{
                    self.origin_world[0] + _f64(p_from_zup[0]),
                    self.origin_world[1] + _f64(p_from_zup[1]),
                    ground_z + _f64(p_from_zup[2]),
                },
                .to_world = .{
                    self.origin_world[0] + _f64(p_to_zup[0]),
                    self.origin_world[1] + _f64(p_to_zup[1]),
                    ground_z + _f64(p_to_zup[2]),
                },
                .radius_m = radiusForPart(part),
                .part = part,
            };
            count += 1;
        }
        return out[0..count];
    }
} else struct {
    fn deinit(self: *MotionState, gpa: Allocator) void {
        _ = self;
        _ = gpa;
    }

    fn snapOrigin(self: *MotionState, feet_world: [3]f64) void {
        _ = self;
        _ = feet_world;
    }

    fn isActive(self: *const MotionState) bool {
        _ = self;
        return false;
    }

    fn loadTakes(
        self: *MotionState,
        gpa: Allocator,
        take_slices: []const []const u8,
        feet_world: [3]f64,
    ) usize {
        _ = self;
        _ = gpa;
        _ = take_slices;
        _ = feet_world;
        return 0;
    }

    fn step(
        self: *MotionState,
        feet_world: [3]f64,
        ground_z: f64,
        facing_xy: Vec2,
        asked: buttons.Asked,
        dt: f32,
    ) ?[3]f64 {
        _ = self;
        _ = feet_world;
        _ = ground_z;
        _ = facing_xy;
        _ = asked;
        _ = dt;
        return null;
    }

    fn readPose(
        self: *const MotionState,
        ground_z: f64,
        doing_state: Doing,
    ) ?PoseSnapshot {
        _ = self;
        _ = ground_z;
        _ = doing_state;
        return null;
    }

    fn emitSegments(
        self: *const MotionState,
        ground_z: f64,
        out: []OutlineSegment,
    ) []OutlineSegment {
        _ = self;
        _ = ground_z;
        return out[0..0];
    }
};

/// Single hiker body door combining voxel physics locomotion, matched character, unified pose
/// read/set (`PoseSnapshot`), and outline capsule output.
pub const Hiker = struct {
    allocator: Allocator,
    asked: buttons.Asked = .{},
    feet_world: [3]f64 = .{ 0.0, 0.0, 0.0 },
    /// Smoothed ground elevation under the hips until `src/robot_climb.zig` lays feet on terrain.
    smoothed_ground_z: f64 = 0.0,
    vel_world: [3]f32 = .{ 0.0, 0.0, 0.0 },
    facing_xy: Vec2 = .{ 0.0, 1.0 },
    torso_world: [3]f64 = .{ 0.0, 0.0, 1.18 },
    on_ground: bool = true,
    water_depth_m: f32 = 0.0,
    doing_state: Doing = .standing,
    stride_phase_rad: f32 = 0.0,
    smoothed_speed_mps: f32 = 0.0,
    crouch_blend: f32 = 0.0,
    crawl_blend: f32 = 0.0,
    sit_blend: f32 = 0.0,
    wearing_backpack: bool = false,
    held_things: [2]?u32 = .{ null, null },
    /// Optional externally driven pose (Alex's DynaFlow walking body or Charlie3's remote friend).
    external_pose: ?PoseSnapshot = null,
    motion: MotionState = .{},

    /// Initialize a hiker standing at `spawn_feet_world` facing `facing_yaw_rad` (Cubyz Z-up yaw).
    pub fn init(
        allocator: Allocator,
        spawn_feet_world: [3]f64,
        facing_yaw_rad: f32,
    ) Hiker {
        var hiker: Hiker = .{
            .allocator = allocator,
            .feet_world = spawn_feet_world,
            .smoothed_ground_z = spawn_feet_world[2],
            .facing_xy = cubyzYawToDirXY(facing_yaw_rad),
            .torso_world = .{
                spawn_feet_world[0],
                spawn_feet_world[1],
                spawn_feet_world[2] + 1.18,
            },
        };
        hiker.motion.snapOrigin(spawn_feet_world);
        return hiker;
    }

    /// Release matched-character motions, search heap, and controller allocations.
    pub fn deinit(self: *Hiker) void {
        self.motion.deinit(self.allocator);
    }

    /// Load one or more baked `.ztake` or `.bvh` travel takes synchronously into `MatchedCharacter`.
    /// Returns the number of takes added (`0` in headless `test-cubyz` builds).
    pub fn loadMotionTakes(self: *Hiker, take_slices: []const []const u8) !usize {
        if (comptime !has_matched_character) {
            return self.motion.loadTakes(self.allocator, take_slices, self.feet_world);
        }
        return try self.motion.loadTakes(self.allocator, take_slices, self.feet_world);
    }

    /// Install an already-built `zimr.matched_character.Motions` decoded off-thread in a job.
    pub fn installMotions(
        self: *Hiker,
        new_motions: if (has_matched_character) mc.Motions else void,
    ) !void {
        if (comptime !has_matched_character) {
            return;
        }
        try self.motion.installMotions(self.allocator, new_motions, self.feet_world);
    }

    /// True once `MatchedCharacter` has loaded motions and is ready to animate.
    pub fn hasMotionMatching(self: *const Hiker) bool {
        return self.motion.isActive();
    }

    /// Which pose generator currently drives `readPose` and `emitOutlineSegments`.
    pub fn poseSource(self: *const Hiker) PoseSource {
        if (self.external_pose != null) {
            return .external_pose;
        }
        if (self.hasMotionMatching() and
            self.asked.height != .crawling and
            self.asked.height != .sitting)
        {
            return .matched_character;
        }
        return .procedural;
    }

    /// Read the hiker's full articulated pose in one place: root (`.pelvis`) first, then every
    /// part in `pose_part_order` fixed order (Charlie3's P2P + Alex's walking-body contract).
    pub fn readPose(self: *const Hiker) PoseSnapshot {
        if (self.external_pose) |ext| {
            return ext;
        }
        if (self.poseSource() == .matched_character) {
            if (self.motion.readPose(self.smoothed_ground_z, self.doing_state)) |pose| {
                return pose;
            }
        }
        return self.buildProceduralPose();
    }

    /// Set the hiker's full articulated pose in one place (root first, then fixed part order).
    /// Used by Alex's DynaFlow walking body and Charlie3's remote co-op hikers.
    pub fn setPose(self: *Hiker, pose: PoseSnapshot) void {
        var normalized: PoseSnapshot = pose;
        normalized.parts[0] = .{
            .pos_world = pose.root_pos_world,
            .rot_zup = pose.root_rot_zup,
        };
        self.external_pose = normalized;
        self.doing_state = normalized.doing;
        self.torso_world = normalized.parts[2].pos_world;
        const foot_z: f64 = @min(normalized.parts[13].pos_world[2], normalized.parts[16].pos_world[2]);
        self.feet_world = .{ normalized.root_pos_world[0], normalized.root_pos_world[1], foot_z };
        self.smoothed_ground_z = foot_z;
    }

    /// Return pose control from an external body/network snapshot back to `MatchedCharacter`/procedural.
    pub fn clearExternalPose(self: *Hiker) void {
        self.external_pose = null;
    }

    /// Record what the player or AI asks the hiker to do on the upcoming step (section 7.2).
    pub fn ask(self: *Hiker, asked: buttons.Asked) void {
        self.asked = asked;
    }

    /// Close left or right hand around a physical `Thing` ID (section 7.2).
    pub fn closeHand(self: *Hiker, hand: Hand, thing_id: u32) void {
        self.held_things[@backingInt(hand)] = thing_id;
    }

    /// Release any `Thing` held in left or right hand (section 7.2).
    pub fn openHand(self: *Hiker, hand: Hand) void {
        self.held_things[@backingInt(hand)] = null;
    }

    /// Teleport the hiker cleanly to `feet_world` facing `facing_yaw_rad` (spawn, load, `/tp`).
    pub fn putAt(self: *Hiker, feet_world: [3]f64, facing_yaw_rad: f32) void {
        self.feet_world = feet_world;
        self.smoothed_ground_z = feet_world[2];
        self.vel_world = .{ 0.0, 0.0, 0.0 };
        self.facing_xy = cubyzYawToDirXY(facing_yaw_rad);
        self.torso_world = .{
            feet_world[0],
            feet_world[1],
            feet_world[2] + _f64(self.currentTorsoHeight()),
        };
        self.motion.snapOrigin(feet_world);
    }

    /// Full section 7.2 door step: drives `phys_world` from `self.asked`, then updates pose.
    pub fn step(
        self: *Hiker,
        phys_world: *physics.VoxelPhysicsWorld,
        world: *const world_sim.ServerWorld,
        dt: f32,
    ) !void {
        const input: physics.PlayerInput = self.buildPhysicsInput(phys_world.yaw_rad);
        try phys_world.stepSimulation(world, input, dt);
        self.syncFromPhysics(phys_world, dt);
    }

    /// Sync hiker state and advance matched character / procedural pose after `phys_world` stepped.
    pub fn syncFromPhysics(
        self: *Hiker,
        phys_world: *const physics.VoxelPhysicsWorld,
        dt: f32,
    ) void {
        const center_world: [3]f64 = phys_world.worldPositionF64();
        const feet_pos: [3]f64 = .{
            center_world[0],
            center_world[1],
            center_world[2] - _f64(capsule_center_to_feet_m),
        };
        const vel: [3]f32 = .{
            phys_world.player.linear_velocity[0],
            phys_world.player.linear_velocity[1],
            phys_world.player.linear_velocity[2],
        };
        const grounded: bool = phys_world.player.ground_state == .on_ground;
        const water_depth: f32 = phys_world.submersion_fraction * capsule_total_height_m;
        self.stepPose(feet_pos, vel, grounded, water_depth, dt);
    }

    /// Advance animation, facing, smoothed hip ground height, and `Doing` state directly from
    /// kinematic state (also callable directly in headless unit tests).
    pub fn stepPose(
        self: *Hiker,
        feet_world: [3]f64,
        vel_world: [3]f32,
        on_ground: bool,
        water_depth_m: f32,
        dt: f32,
    ) void {
        const safe_dt: f32 = clamp(dt, 0.0, 0.1);
        self.feet_world = feet_world;
        self.vel_world = vel_world;
        self.on_ground = on_ground;
        self.water_depth_m = @max(water_depth_m, 0.0);

        // Smooth ground height under hips until `src/robot_climb.zig` lays feet onto uneven cubes.
        const dz_ground: f64 = feet_world[2] - self.smoothed_ground_z;
        if (@abs(dz_ground) > 0.6 or !on_ground) {
            self.smoothed_ground_z = feet_world[2];
        } else {
            const ground_alpha: f64 = _f64(1.0 - exp(-12.0 * safe_dt));
            self.smoothed_ground_z += dz_ground * ground_alpha;
        }

        const horiz_speed: f32 = sqrt(vel_world[0] * vel_world[0] + vel_world[1] * vel_world[1]);
        const speed_alpha: f32 = 1.0 - exp(-10.0 * safe_dt);
        self.smoothed_speed_mps += (horiz_speed - self.smoothed_speed_mps) * speed_alpha;

        // Smooth facing toward asked facing (or horizontal velocity when free-facing).
        const target_dir_opt: ?Vec2 = if (self.asked.facing) |f|
            normalize2OrNull(f)
        else if (horiz_speed > 0.15)
            .{ vel_world[0] / horiz_speed, vel_world[1] / horiz_speed }
        else
            null;
        if (target_dir_opt) |target_dir| {
            const cur_yaw: f32 = dirXYToCubyzYaw(self.facing_xy);
            const target_yaw: f32 = dirXYToCubyzYaw(target_dir);
            const turn_delta: f32 = wrapAngleRad(target_yaw - cur_yaw);
            const turn_alpha: f32 = 1.0 - exp(-12.0 * safe_dt);
            self.facing_xy = cubyzYawToDirXY(cur_yaw + turn_delta * turn_alpha);
        }

        // Smooth stance blends for procedural rig and torso height estimate.
        const stance_alpha: f32 = 1.0 - exp(-10.0 * safe_dt);
        const want_crouch: f32 = if (self.asked.height == .crouching) 1.0 else 0.0;
        const want_crawl: f32 = if (self.asked.height == .crawling) 1.0 else 0.0;
        const want_sit: f32 = if (self.asked.height == .sitting) 1.0 else 0.0;
        self.crouch_blend += (want_crouch - self.crouch_blend) * stance_alpha;
        self.crawl_blend += (want_crawl - self.crawl_blend) * stance_alpha;
        self.sit_blend += (want_sit - self.sit_blend) * stance_alpha;

        // Advance gait phase proportional to ground speed (~1.35 m stride length).
        if (on_ground and horiz_speed > 0.08 and self.asked.height != .sitting) {
            const cadence_rad_s: f32 = (horiz_speed / 1.35) * (2.0 * pi);
            self.stride_phase_rad = wrapAngleRad(self.stride_phase_rad + cadence_rad_s * safe_dt);
        } else {
            self.stride_phase_rad *= exp(-6.0 * safe_dt);
        }

        self.doing_state = classifyDoing(self.asked.height, on_ground, water_depth_m, horiz_speed);

        if (self.poseSource() == .matched_character) {
            if (self.motion.step(
                self.feet_world,
                self.smoothed_ground_z,
                self.facing_xy,
                self.asked,
                safe_dt,
            )) |chest_world| {
                self.torso_world = chest_world;
                return;
            }
        }
        self.torso_world = .{
            self.feet_world[0],
            self.feet_world[1],
            self.smoothed_ground_z + _f64(self.currentTorsoHeight()),
        };
    }

    /// World position of the hiker's feet (section 7.2 `feet()`).
    pub fn feet(self: *const Hiker) [3]f64 {
        return self.feet_world;
    }

    /// Current linear velocity in Z-up world meters/sec (section 7.2 `velocity()`).
    pub fn velocity(self: *const Hiker) [3]f32 {
        return self.vel_world;
    }

    /// Whether the hiker's feet are supported on solid ground (section 7.2 `isOnGround()`).
    pub fn isOnGround(self: *const Hiker) bool {
        return self.on_ground;
    }

    /// Water depth above the hiker's feet in meters (section 7.2 `depthInWater()`).
    pub fn depthInWater(self: *const Hiker) f32 {
        return self.water_depth_m;
    }

    /// World position of the center of the hiker's chest/torso (reticle reference point).
    pub fn torsoCenter(self: *const Hiker) [3]f64 {
        return self.torso_world;
    }

    /// Current high-level physical state (section 7.2 `doing()`).
    pub fn doing(self: *const Hiker) Doing {
        return self.doing_state;
    }

    /// Query the world-space pose of one semantic body part (section 7.2 `partPlace`).
    pub fn partPlace(self: *const Hiker, part: BodyPart) ?PartPose {
        const idx: usize = posePartIndex(part) orelse return null;
        const pose: PoseSnapshot = self.readPose();
        return pose.parts[idx];
    }

    /// Emit the hiker's current capsule skeleton into `out` for outline-only silhouette rendering
    /// (Neon2) and moving capsule shadow casting (bob3). Returns the written prefix slice.
    pub fn emitOutlineSegments(self: *const Hiker, out: []OutlineSegment) []OutlineSegment {
        return switch (self.poseSource()) {
            .external_pose => emitSegmentsFromPose(&self.external_pose.?, self.wearing_backpack, out),
            .matched_character => self.motion.emitSegments(self.smoothed_ground_z, out),
            .procedural => blk: {
                const pose: PoseSnapshot = self.buildProceduralPose();
                break :blk emitSegmentsFromPose(&pose, self.wearing_backpack, out);
            },
        };
    }

    /// Convert `self.asked` into `physics.PlayerInput` relative to `phys_world.yaw_rad`.
    fn buildPhysicsInput(self: *const Hiker, camera_yaw_rad: f32) physics.PlayerInput {
        const sin_yaw: f32 = sinRad(camera_yaw_rad);
        const cos_yaw: f32 = cosRad(camera_yaw_rad);
        const asked_fwd_mps: f32 = self.asked.velocity[0] * sin_yaw + self.asked.velocity[1] * cos_yaw;
        const asked_right_mps: f32 = self.asked.velocity[0] * cos_yaw - self.asked.velocity[1] * sin_yaw;
        const crouch_like: bool = self.asked.height == .crouching or self.asked.height == .crawling;
        const ref_speed_mps: f32 = if (crouch_like)
            2.8
        else if (self.asked.sprints)
            8.8
        else
            5.4;
        return .{
            .move_forward = clamp(asked_fwd_mps / ref_speed_mps, -1.0, 1.0),
            .move_right = clamp(asked_right_mps / ref_speed_mps, -1.0, 1.0),
            .jump_held = self.asked.jumps,
            .jump_pressed = self.asked.jumps,
            .sprint_held = self.asked.sprints,
            .crouch_held = crouch_like or self.asked.height == .sitting,
        };
    }

    /// Nominal torso height above feet for the current blended posture.
    fn currentTorsoHeight(self: *const Hiker) f32 {
        return 1.18 * (1.0 - self.crouch_blend - self.crawl_blend - self.sit_blend) +
            0.86 * self.crouch_blend +
            0.44 * self.crawl_blend +
            0.70 * self.sit_blend;
    }

    /// Build a crisp 1.62 m procedural humanoid `PoseSnapshot` (used in `test-cubyz`, while
    /// background takes finish loading, and while crawling/sitting until N2 captures arrive).
    fn buildProceduralPose(self: *const Hiker) PoseSnapshot {
        const fwd_x: f64 = _f64(self.facing_xy[0]);
        const fwd_y: f64 = _f64(self.facing_xy[1]);
        const right_x: f64 = fwd_y;
        const right_y: f64 = -fwd_x;
        const yaw_rot: Quat = quatFromAxisAngle(vec(0.0, 0.0, 1.0), -dirXYToCubyzYaw(self.facing_xy));

        const swing_amp: f32 = clamp(self.smoothed_speed_mps / 3.5, 0.0, 1.0) * (1.0 - self.sit_blend);
        const leg_swing: f32 = sinRad(self.stride_phase_rad) * 0.30 * swing_amp;
        const arm_swing: f32 = -sinRad(self.stride_phase_rad) * 0.24 * swing_amp;
        const lift_l: f32 = @max(cosRad(self.stride_phase_rad), 0.0) * 0.09 * swing_amp;
        const lift_r: f32 = @max(-cosRad(self.stride_phase_rad), 0.0) * 0.09 * swing_amp;

        const h_scale: f32 = 1.0 - 0.24 * self.crouch_blend - 0.60 * self.crawl_blend - 0.36 * self.sit_blend;
        const lean_fwd: f32 = 0.04 * swing_amp + 0.14 * self.crouch_blend + 0.55 * self.crawl_blend;

        const pt = struct {
            fn at(
                base: [3]f64,
                rx: f64,
                ry: f64,
                fx: f64,
                fy: f64,
                right_m: f32,
                fwd_m: f32,
                up_m: f32,
            ) [3]f64 {
                return .{
                    base[0] + rx * _f64(right_m) + fx * _f64(fwd_m),
                    base[1] + ry * _f64(right_m) + fy * _f64(fwd_m),
                    base[2] + _f64(up_m),
                };
            }
        }.at;

        const b: [3]f64 = .{ self.feet_world[0], self.feet_world[1], self.smoothed_ground_z };
        const pelvis: [3]f64 = pt(b, right_x, right_y, fwd_x, fwd_y, 0.0, -0.10 * self.crawl_blend, 0.86 * h_scale);
        const spine: [3]f64 = pt(b, right_x, right_y, fwd_x, fwd_y, 0.0, 0.35 * lean_fwd, 1.06 * h_scale);
        const chest: [3]f64 = pt(b, right_x, right_y, fwd_x, fwd_y, 0.0, 0.72 * lean_fwd, 1.28 * h_scale);
        const neck: [3]f64 = pt(b, right_x, right_y, fwd_x, fwd_y, 0.0, 0.85 * lean_fwd, 1.40 * h_scale);
        const head: [3]f64 = pt(b, right_x, right_y, fwd_x, fwd_y, 0.0, 0.92 * lean_fwd, 1.54 * h_scale);

        const sh_l: [3]f64 = pt(b, right_x, right_y, fwd_x, fwd_y, -0.19, 0.70 * lean_fwd, 1.32 * h_scale);
        const sh_r: [3]f64 = pt(b, right_x, right_y, fwd_x, fwd_y, 0.19, 0.70 * lean_fwd, 1.32 * h_scale);
        const elb_l: [3]f64 = pt(
            b,
            right_x,
            right_y,
            fwd_x,
            fwd_y,
            -0.22,
            0.65 * lean_fwd + arm_swing * 0.5,
            1.05 * h_scale,
        );
        const elb_r: [3]f64 = pt(
            b,
            right_x,
            right_y,
            fwd_x,
            fwd_y,
            0.22,
            0.65 * lean_fwd - arm_swing * 0.5,
            1.05 * h_scale,
        );
        const hand_l: [3]f64 = pt(
            b,
            right_x,
            right_y,
            fwd_x,
            fwd_y,
            -0.21,
            0.72 * lean_fwd + arm_swing,
            0.80 * h_scale,
        );
        const hand_r: [3]f64 = pt(
            b,
            right_x,
            right_y,
            fwd_x,
            fwd_y,
            0.21,
            0.72 * lean_fwd - arm_swing,
            0.80 * h_scale,
        );

        const knee_l: [3]f64 = pt(
            b,
            right_x,
            right_y,
            fwd_x,
            fwd_y,
            -0.11,
            leg_swing * 0.55 + 0.24 * self.sit_blend,
            0.45 * h_scale + lift_l * 0.5,
        );
        const knee_r: [3]f64 = pt(
            b,
            right_x,
            right_y,
            fwd_x,
            fwd_y,
            0.11,
            -leg_swing * 0.55 + 0.24 * self.sit_blend,
            0.45 * h_scale + lift_r * 0.5,
        );
        const foot_l: [3]f64 = pt(
            b,
            right_x,
            right_y,
            fwd_x,
            fwd_y,
            -0.11,
            leg_swing + 0.32 * self.sit_blend,
            0.05 + lift_l,
        );
        const foot_r: [3]f64 = pt(
            b,
            right_x,
            right_y,
            fwd_x,
            fwd_y,
            0.11,
            -leg_swing + 0.32 * self.sit_blend,
            0.05 + lift_r,
        );

        const hip_l: [3]f64 = pt(b, right_x, right_y, fwd_x, fwd_y, -0.10, -0.10 * self.crawl_blend, 0.84 * h_scale);
        const hip_r: [3]f64 = pt(b, right_x, right_y, fwd_x, fwd_y, 0.10, -0.10 * self.crawl_blend, 0.84 * h_scale);

        return .{
            .root_pos_world = pelvis,
            .root_rot_zup = yaw_rot,
            .parts = .{
                .{ .pos_world = pelvis, .rot_zup = yaw_rot },
                .{ .pos_world = spine, .rot_zup = yaw_rot },
                .{ .pos_world = chest, .rot_zup = yaw_rot },
                .{ .pos_world = neck, .rot_zup = yaw_rot },
                .{ .pos_world = head, .rot_zup = yaw_rot },
                .{ .pos_world = sh_l, .rot_zup = yaw_rot },
                .{ .pos_world = elb_l, .rot_zup = yaw_rot },
                .{ .pos_world = hand_l, .rot_zup = yaw_rot },
                .{ .pos_world = sh_r, .rot_zup = yaw_rot },
                .{ .pos_world = elb_r, .rot_zup = yaw_rot },
                .{ .pos_world = hand_r, .rot_zup = yaw_rot },
                .{ .pos_world = hip_l, .rot_zup = yaw_rot },
                .{ .pos_world = knee_l, .rot_zup = yaw_rot },
                .{ .pos_world = foot_l, .rot_zup = yaw_rot },
                .{ .pos_world = hip_r, .rot_zup = yaw_rot },
                .{ .pos_world = knee_r, .rot_zup = yaw_rot },
                .{ .pos_world = foot_r, .rot_zup = yaw_rot },
            },
            .doing = self.doing_state,
        };
    }
};

comptime {
    _ = &Hiker.init;
    _ = &Hiker.deinit;
    _ = &Hiker.loadMotionTakes;
    _ = &Hiker.installMotions;
    _ = &Hiker.hasMotionMatching;
    _ = &Hiker.poseSource;
    _ = &Hiker.readPose;
    _ = &Hiker.setPose;
    _ = &Hiker.clearExternalPose;
    _ = &Hiker.ask;
    _ = &Hiker.step;
    _ = &Hiker.syncFromPhysics;
    _ = &Hiker.stepPose;
    _ = &Hiker.putAt;
    _ = &Hiker.emitOutlineSegments;
    _ = &Hiker.partPlace;
}

// =================================================================================================
// Unit Tests
// =================================================================================================

test "y_up_to_z_up matches Geno convention and round-trips all 8 compass headings" {
    const up_z: Vec = yUpToZUp(vec(0.0, 1.0, 0.0));
    try expectApproxEqAbs(@as(f32, 0.0), up_z[0], 1.0e-5);
    try expectApproxEqAbs(@as(f32, 0.0), up_z[1], 1.0e-5);
    try expectApproxEqAbs(@as(f32, 1.0), up_z[2], 1.0e-5);

    const back_y: Vec = zUpToYUp(up_z);
    try expectApproxEqAbs(@as(f32, 0.0), back_y[0], 1.0e-5);
    try expectApproxEqAbs(@as(f32, 1.0), back_y[1], 1.0e-5);
    try expectApproxEqAbs(@as(f32, 0.0), back_y[2], 1.0e-5);

    var step_i: usize = 0;
    while (step_i < 8) : (step_i += 1) {
        const cubyz_yaw: f32 = _f32(step_i) * (pi * 0.25);
        const dir_zup: Vec2 = cubyzYawToDirXY(cubyz_yaw);
        const yaw_yup: f32 = zUpDirToYUpYaw(dir_zup);
        const round_trip: Vec2 = yUpYawToZUpDir(yaw_yup);
        try expectApproxEqAbs(dir_zup[0], round_trip[0], 1.0e-5);
        try expectApproxEqAbs(dir_zup[1], round_trip[1], 1.0e-5);
    }
}

test "hiker emits full silhouette skeleton, updates Doing state, and lowers cleanly for crouch/crawl" {
    var hiker: Hiker = .init(testing_allocator, .{ 10.0, 20.0, 30.0 }, 0.0);
    defer hiker.deinit();

    // Standing idle.
    hiker.ask(.{ .velocity = .{ 0.0, 0.0 }, .facing = .{ 0.0, 1.0 }, .height = .upright });
    hiker.stepPose(.{ 10.0, 20.0, 30.0 }, .{ 0.0, 0.0, 0.0 }, true, 0.0, 1.0 / 60.0);
    try expectEqual(Doing.standing, hiker.doing());

    var segs: [max_outline_segments]OutlineSegment = undefined;
    const standing_segs: []OutlineSegment = hiker.emitOutlineSegments(&segs);
    // 16 non-root articulated segments (spine, chest, neck, head, 6 arm segments, 6 leg segments).
    try expectEqual(@as(usize, 16), standing_segs.len);
    const head_stand: PartPose = hiker.partPlace(.head) orelse return error.MissingHead;
    try expect(head_stand.pos_world[2] > 31.45);

    // Wearing backpack adds a 17th capsule segment.
    hiker.wearing_backpack = true;
    try expectEqual(@as(usize, 17), hiker.emitOutlineSegments(&segs).len);

    // Running updates Doing to .running.
    hiker.ask(.{ .velocity = .{ 0.0, 3.2 }, .facing = .{ 0.0, 1.0 }, .height = .upright, .sprints = false });
    var i: usize = 0;
    while (i < 20) : (i += 1) {
        hiker.stepPose(.{ 10.0, 20.0 + _f64(i) * 0.05, 30.0 }, .{ 0.0, 3.2, 0.0 }, true, 0.0, 1.0 / 60.0);
    }
    try expectEqual(Doing.running, hiker.doing());

    // Crawling lowers head and chest cleanly below 30.75 m.
    hiker.ask(.{ .velocity = .{ 0.0, 0.5 }, .facing = .{ 0.0, 1.0 }, .height = .crawling });
    i = 0;
    while (i < 60) : (i += 1) {
        hiker.stepPose(.{ 10.0, 21.0, 30.0 }, .{ 0.0, 0.5, 0.0 }, true, 0.0, 1.0 / 60.0);
    }
    try expectEqual(Doing.crawling, hiker.doing());
    const head_crawl: PartPose = hiker.partPlace(.head) orelse return error.MissingHead;
    try expect(head_crawl.pos_world[2] < 30.75);

    // Deep water switches Doing to swimming; hand close/open stores thing ID cleanly.
    hiker.stepPose(.{ 10.0, 21.0, 30.0 }, .{ 0.0, 0.0, 0.0 }, false, 1.2, 1.0 / 60.0);
    try expectEqual(Doing.swimming, hiker.doing());
    hiker.closeHand(.right, 42);
    try expectEqual(@as(?u32, 42), hiker.held_things[1]);
    hiker.openHand(.right);
    try expectEqual(@as(?u32, null), hiker.held_things[1]);
}

test "PoseSnapshot readPose and setPose round-trip root first and all parts in fixed order" {
    var local_hiker: Hiker = .init(testing_allocator, .{ 5.0, -3.0, 12.0 }, 0.4);
    defer local_hiker.deinit();
    local_hiker.ask(.{ .velocity = .{ 1.2, 2.0 }, .facing = .{ 0.0, 1.0 }, .height = .upright });
    local_hiker.stepPose(.{ 5.0, -3.0, 12.0 }, .{ 1.2, 2.0, 0.0 }, true, 0.0, 1.0 / 60.0);

    const snap: PoseSnapshot = local_hiker.readPose();
    // Root is always parts[0] (pelvis).
    try expectEqual(BodyPart.pelvis, pose_part_order[0]);
    try expectApproxEqAbs(snap.root_pos_world[0], snap.parts[0].pos_world[0], 1.0e-6);
    try expectApproxEqAbs(snap.root_pos_world[1], snap.parts[0].pos_world[1], 1.0e-6);
    try expectApproxEqAbs(snap.root_pos_world[2], snap.parts[0].pos_world[2], 1.0e-6);

    var remote_hiker: Hiker = .init(testing_allocator, .{ 0.0, 0.0, 0.0 }, 0.0);
    defer remote_hiker.deinit();
    remote_hiker.setPose(snap);
    try expectEqual(PoseSource.external_pose, remote_hiker.poseSource());

    const read_back: PoseSnapshot = remote_hiker.readPose();
    for (snap.parts, read_back.parts) |expected_p, actual_p| {
        try expectApproxEqAbs(expected_p.pos_world[0], actual_p.pos_world[0], 1.0e-6);
        try expectApproxEqAbs(expected_p.pos_world[1], actual_p.pos_world[1], 1.0e-6);
        try expectApproxEqAbs(expected_p.pos_world[2], actual_p.pos_world[2], 1.0e-6);
    }

    var local_segs: [max_outline_segments]OutlineSegment = undefined;
    var remote_segs: [max_outline_segments]OutlineSegment = undefined;
    const ls: []OutlineSegment = local_hiker.emitOutlineSegments(&local_segs);
    const rs: []OutlineSegment = remote_hiker.emitOutlineSegments(&remote_segs);
    try expectEqual(ls.len, rs.len);

    remote_hiker.clearExternalPose();
    try expectEqual(PoseSource.procedural, remote_hiker.poseSource());
}
