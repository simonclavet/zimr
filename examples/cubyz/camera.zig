//! Close Centered Third-Person Camera with Torso-Stabilized Reticle (`examples/cubyz/camera.zig`)
//!
//! Designed specifically for Outfirst Trails' signature close third-person look:
//!   - Camera orbits closely behind the hiker (~1.35 m default, zero horizontal shoulder offset) so
//!     the player silhouette fills a generous portion of the viewport;
//!   - Local player mesh is rendered outline-only (see-through interior), placing the center reticle
//!     dead-center and rock-steady in the middle of the torso;
//!   - Footstep vertical bob and stride sway are filtered out of the camera anchor while stance
//!     transitions (`upright`, `crouching`, `crawling`, `sitting`) glide smoothly;
//!   - `aimRay` starts cleanly in front of the hiker's chest along the exact center camera ray so
//!     there is zero horizontal/vertical reticle parallax and zero self-hitting or back-occlusion;
//!   - Voxel collision pullback is instant when backing into trunks, cliffs, or cave walls and
//!     eases smoothly back out once clear, fading outline opacity cleanly in tight crawlspaces.
//!
//! Architectural invariant: ZERO mutable module globals, ZERO heap allocations.
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");
const voxel = @import("voxel.zig");
const items = @import("items.zig");
const world_sim = @import("world_sim.zig");
const physics = @import("physics.zig");
const buttons = @import("buttons.zig");

const Allocator = std.mem.Allocator;
const Vec3 = zm.Vec3;
const _f64 = zm._f64;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const exp = zm.exp;
const pi = zm.pi;
const sinRad = zm.sinRad;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const testing_allocator = std.testing.allocator;

/// Pitch clamp away from vertical singularities (~79 degrees).
pub const max_pitch_rad: f32 = 1.38;
/// Default close third-person distance behind the torso center, in meters.
pub const default_close_distance_m: f32 = 1.35;
/// Closest distance allowed under extreme wall/cave compression, in meters.
pub const min_pullback_distance_m: f32 = 0.28;
/// Clearance kept between camera eye and solid voxel walls so the 0.05 m near plane never clips.
pub const wall_margin_m: f32 = 0.18;
/// Forward offset past the torso center where interaction rays begin (clear of the chest).
pub const chest_clearance_m: f32 = 0.16;

/// Tuning parameters for the close centered third-person camera.
pub const CameraConfig = struct {
    /// Nominal close distance behind torso center when upright (meters).
    upright_distance_m: f32 = default_close_distance_m,
    /// Slightly tighter distance when crouching.
    crouch_distance_m: f32 = 1.20,
    /// Tighter distance when crawling inside huts or cave mouths.
    crawl_distance_m: f32 = 1.00,
    /// Comfortable close distance when sitting by a fire.
    sit_distance_m: f32 = 1.30,
    /// Minimum user-selectable close distance via zoom wheel (meters).
    min_user_distance_m: f32 = 0.70,
    /// Maximum user-selectable close distance via zoom wheel (meters).
    max_user_distance_m: f32 = 2.10,
    /// Horizontal offset from spine centerline (0.0 keeps reticle strictly centered in the torso).
    shoulder_offset_m: f32 = 0.0,
    /// Distance below which the local player's outline begins fading for tight crawlspaces.
    outline_fade_start_m: f32 = 0.60,
    /// Distance at which outline opacity reaches its minimum floor.
    outline_fade_end_m: f32 = 0.30,
    /// Minimum outline alpha when compressed right up against a wall.
    outline_min_alpha: f32 = 0.25,
    /// Exponential recovery speed when backing away from an obstacle (1/s).
    ease_out_rate: f32 = 6.5,
    /// Exponential smoothing speed for stance torso height transitions (1/s).
    stance_height_rate: f32 = 10.0,
    /// Exponential smoothing speed for small terrain steps / vertical anchor stability (1/s).
    vertical_anchor_rate: f32 = 14.0,
    /// Maximum vertical lag allowed before clamping during fast falls or jumps (meters).
    max_vertical_lag_m: f32 = 0.40,
};

/// Center-screen interaction ray starting cleanly past the hiker's chest.
pub const AimRay = struct {
    /// Double-precision world origin just ahead of the torso on the exact camera center line.
    origin_world: [3]f64,
    /// Unit Z-up look direction matching the camera center reticle.
    direction: Vec3,
    /// Distance from camera eye to `origin_world` along `direction` (meters).
    start_from_eye_m: f32,
    /// Maximum reach from `origin_world` forward into the world (meters).
    max_reach_m: f32,

    /// Compute the floating-origin-local origin matching `VoxelPhysicsWorld.floating_origin`.
    pub fn originLocal(self: AimRay, floating_origin: [3]i32) Vec3 {
        return .{
            @floatCast(self.origin_world[0] - _f64(floating_origin[0])),
            @floatCast(self.origin_world[1] - _f64(floating_origin[1])),
            @floatCast(self.origin_world[2] - _f64(floating_origin[2])),
        };
    }

    /// World point along the aim ray at distance `t_m` forward from `origin_world`.
    pub fn pointAt(self: AimRay, t_m: f32) [3]f64 {
        return .{
            self.origin_world[0] + _f64(self.direction[0] * t_m),
            self.origin_world[1] + _f64(self.direction[1] * t_m),
            self.origin_world[2] + _f64(self.direction[2] * t_m),
        };
    }
};

/// Complete solved camera pose for one frame, consumed by `renderer.zig`, `cubyz.zig`, and `hands.zig`.
pub const CameraFrame = struct {
    eye_world: [3]f64,
    anchor_world: [3]f64,
    look_dir: Vec3,
    right_dir: Vec3,
    up_dir: Vec3,
    yaw_rad: f32,
    pitch_rad: f32,
    distance_m: f32,
    /// Suggested opacity multiplier `[outline_min_alpha, 1.0]` for the local see-through outline.
    outline_alpha: f32,
    aim_ray: AimRay,

    /// Floating-origin-local camera eye position matching `VoxelPhysicsWorld.floating_origin`.
    pub fn eyeLocal(self: CameraFrame, floating_origin: [3]i32) Vec3 {
        return .{
            @floatCast(self.eye_world[0] - _f64(floating_origin[0])),
            @floatCast(self.eye_world[1] - _f64(floating_origin[1])),
            @floatCast(self.eye_world[2] - _f64(floating_origin[2])),
        };
    }
};

/// Nominal torso center height above the hiker's feet for each posture (meters).
pub fn torsoHeightForStance(height: buttons.Wish.Height) f32 {
    return switch (height) {
        .upright => 1.08,
        .crouching => 0.82,
        .crawling => 0.44,
        .sitting => 0.70,
    };
}

/// Desired close camera distance behind the torso for each posture (meters), scaled by user offset.
pub fn desiredDistanceForStance(
    config: CameraConfig,
    height: buttons.Wish.Height,
    user_offset_m: f32,
) f32 {
    const base: f32 = switch (height) {
        .upright => config.upright_distance_m,
        .crouching => config.crouch_distance_m,
        .crawling => config.crawl_distance_m,
        .sitting => config.sit_distance_m,
    };
    return clamp(base + user_offset_m, config.min_user_distance_m, config.max_user_distance_m);
}

/// Orthonormal Z-up camera basis vectors matching `physics.zig` (`yaw = 0` looks `+Y` north).
pub const CameraBasis = struct {
    forward: Vec3,
    right: Vec3,
    up: Vec3,
};

/// Unit Z-up look basis matching `physics.zig` (`yaw = 0, pitch = 0` looks along `+Y` north).
pub fn basisFromAngles(yaw_rad: f32, pitch_rad: f32) CameraBasis {
    const sin_yaw: f32 = sinRad(yaw_rad);
    const cos_yaw: f32 = cosRad(yaw_rad);
    const sin_pitch: f32 = sinRad(pitch_rad);
    const cos_pitch: f32 = cosRad(pitch_rad);

    const forward: Vec3 = .{ sin_yaw * cos_pitch, cos_yaw * cos_pitch, sin_pitch };
    const right: Vec3 = .{ cos_yaw, -sin_yaw, 0.0 };
    // Right-handed Z-up: up = right x forward.
    const up: Vec3 = .{
        right[1] * forward[2] - right[2] * forward[1],
        right[2] * forward[0] - right[0] * forward[2],
        right[0] * forward[1] - right[1] * forward[0],
    };
    return .{ .forward = forward, .right = right, .up = up };
}

/// Check whether a single world point falls inside a solid colliding voxel block.
fn isSolidPoint(world: *const world_sim.ServerWorld, pos_world: [3]f64) bool {
    const cell: [3]i32 = voxel.blockAt(pos_world);
    const block: voxel.Block = world.getLoadedBlock(cell[0], cell[1], cell[2]) orelse return false;
    if (block.isAir()) {
        return false;
    }
    const spec: voxel.BlockSpec = world.block_registry.blockSpec(block.typ);
    return spec.collides and !spec.is_fluid;
}

/// Check whether a padded camera probe around `eye_world` intersects any solid terrain voxel.
/// Samples the center plus 4 corners orthogonal to the view ray at `wall_margin_m` so the near
/// clip plane cannot slice into adjacent trunks or cave ceilings.
fn isCameraProbeBlocked(
    world: *const world_sim.ServerWorld,
    eye_world: [3]f64,
    right_dir: Vec3,
    up_dir: Vec3,
    back_dir: Vec3,
) bool {
    if (isSolidPoint(world, eye_world)) {
        return true;
    }
    const pad: f64 = _f64(wall_margin_m);
    const back_pad: f64 = _f64(wall_margin_m * 0.65);
    const offsets = [_][3]f64{
        .{ _f64(right_dir[0]) * pad, _f64(right_dir[1]) * pad, _f64(right_dir[2]) * pad },
        .{ -_f64(right_dir[0]) * pad, -_f64(right_dir[1]) * pad, -_f64(right_dir[2]) * pad },
        .{ _f64(up_dir[0]) * pad, _f64(up_dir[1]) * pad, _f64(up_dir[2]) * pad },
        .{ -_f64(up_dir[0]) * pad, -_f64(up_dir[1]) * pad, -_f64(up_dir[2]) * pad },
        .{ _f64(back_dir[0]) * back_pad, _f64(back_dir[1]) * back_pad, _f64(back_dir[2]) * back_pad },
    };
    for (offsets) |off| {
        const sample: [3]f64 = .{
            eye_world[0] + off[0],
            eye_world[1] + off[1],
            eye_world[2] + off[2],
        };
        if (isSolidPoint(world, sample)) {
            return true;
        }
    }
    return false;
}

/// Trace backwards from `anchor_world` along `back_dir` up to `max_distance_m`, returning the
/// farthest unobstructed distance with binary refinement at the first solid contact.
pub fn probeUnobstructedDistance(
    world: *const world_sim.ServerWorld,
    anchor_world: [3]f64,
    back_dir: Vec3,
    right_dir: Vec3,
    up_dir: Vec3,
    max_distance_m: f32,
) f32 {
    const step_m: f32 = 0.08;
    var clear_dist: f32 = min_pullback_distance_m;
    var probe_dist: f32 = min_pullback_distance_m;

    // First check minimum pullback distance; if already inside solid geometry, stay at minimum.
    const min_eye: [3]f64 = .{
        anchor_world[0] + _f64(back_dir[0] * probe_dist),
        anchor_world[1] + _f64(back_dir[1] * probe_dist),
        anchor_world[2] + _f64(back_dir[2] * probe_dist),
    };
    if (isCameraProbeBlocked(world, min_eye, right_dir, up_dir, back_dir)) {
        return min_pullback_distance_m;
    }

    while (probe_dist < max_distance_m) {
        const next_dist: f32 = @min(probe_dist + step_m, max_distance_m);
        const test_eye: [3]f64 = .{
            anchor_world[0] + _f64(back_dir[0] * next_dist),
            anchor_world[1] + _f64(back_dir[1] * next_dist),
            anchor_world[2] + _f64(back_dir[2] * next_dist),
        };
        if (isCameraProbeBlocked(world, test_eye, right_dir, up_dir, back_dir)) {
            // Refine hit boundary with 4 bisection steps (~5 mm precision).
            var low: f32 = clear_dist;
            var high: f32 = next_dist;
            var iter: usize = 0;
            while (iter < 4) : (iter += 1) {
                const mid: f32 = 0.5 * (low + high);
                const mid_eye: [3]f64 = .{
                    anchor_world[0] + _f64(back_dir[0] * mid),
                    anchor_world[1] + _f64(back_dir[1] * mid),
                    anchor_world[2] + _f64(back_dir[2] * mid),
                };
                if (isCameraProbeBlocked(world, mid_eye, right_dir, up_dir, back_dir)) {
                    high = mid;
                } else {
                    low = mid;
                }
            }
            return @max(low, min_pullback_distance_m);
        }
        clear_dist = next_dist;
        probe_dist = next_dist;
    }
    return max_distance_m;
}

/// Stateful close third-person camera keeping the center reticle rock-steady in the hiker's torso.
pub const CloseThirdPersonCamera = struct {
    config: CameraConfig = .{},
    yaw_rad: f32 = 0.0,
    pitch_rad: f32 = -0.14,
    user_distance_offset_m: f32 = 0.0,
    current_distance_m: f32 = default_close_distance_m,
    smoothed_torso_height_m: f32 = 1.08,
    smoothed_anchor_z: f64 = 0.0,
    initialized: bool = false,

    /// Create a camera aimed at `(yaw_rad, pitch_rad)` at the default close torso distance.
    pub fn init(
        yaw_rad: f32,
        pitch_rad: f32,
        config: CameraConfig,
    ) CloseThirdPersonCamera {
        return .{
            .config = config,
            .yaw_rad = yaw_rad,
            .pitch_rad = clamp(pitch_rad, -max_pitch_rad, max_pitch_rad),
            .current_distance_m = config.upright_distance_m,
            .smoothed_torso_height_m = torsoHeightForStance(.upright),
        };
    }

    /// Apply mouse/gamepad/touch look deltas in radians (`+delta_yaw` turns right, `+delta_pitch` up).
    pub fn applyLookDelta(
        self: *CloseThirdPersonCamera,
        delta_yaw_rad: f32,
        delta_pitch_rad: f32,
    ) void {
        self.yaw_rad += delta_yaw_rad;
        self.pitch_rad = clamp(self.pitch_rad + delta_pitch_rad, -max_pitch_rad, max_pitch_rad);
    }

    /// Adjust the preferred close distance slightly (positive = farther, negative = closer).
    pub fn adjustDistance(self: *CloseThirdPersonCamera, delta_m: f32) void {
        const min_off: f32 = self.config.min_user_distance_m - self.config.upright_distance_m;
        const max_off: f32 = self.config.max_user_distance_m - self.config.upright_distance_m;
        self.user_distance_offset_m = clamp(self.user_distance_offset_m + delta_m, min_off, max_off);
    }

    /// Snap smoothing state immediately after a teleport, spawn, or world load.
    pub fn snapToFeet(
        self: *CloseThirdPersonCamera,
        feet_world: [3]f64,
        stance: buttons.Wish.Height,
        yaw_rad: f32,
        pitch_rad: f32,
    ) void {
        self.yaw_rad = yaw_rad;
        self.pitch_rad = clamp(pitch_rad, -max_pitch_rad, max_pitch_rad);
        self.smoothed_torso_height_m = torsoHeightForStance(stance);
        self.smoothed_anchor_z = feet_world[2] + _f64(self.smoothed_torso_height_m);
        self.current_distance_m = desiredDistanceForStance(self.config, stance, self.user_distance_offset_m);
        self.initialized = true;
    }

    /// Step the camera for one frame around `feet_world` (capsule/feet base in double-precision
    /// world meters). Pass `world_opt = null` only when no terrain collision check is desired.
    ///
    /// Anchoring horizontally to `feet_world` XY and vertically to a low-pass-filtered torso height
    /// isolates the center reticle from motion-matched footstep bob and shoulder sway so aim stays
    /// razor-steady right through the center of the transparent torso outline.
    pub fn step(
        self: *CloseThirdPersonCamera,
        feet_world: [3]f64,
        stance: buttons.Wish.Height,
        world_opt: ?*const world_sim.ServerWorld,
        max_aim_reach_m: f32,
        dt: f32,
    ) CameraFrame {
        const safe_dt: f32 = clamp(dt, 0.0, 0.1);
        const target_torso_h: f32 = torsoHeightForStance(stance);

        if (!self.initialized) {
            self.smoothed_torso_height_m = target_torso_h;
            self.smoothed_anchor_z = feet_world[2] + _f64(target_torso_h);
            self.current_distance_m = desiredDistanceForStance(self.config, stance, self.user_distance_offset_m);
            self.initialized = true;
        } else {
            const stance_alpha: f32 = 1.0 - exp(-self.config.stance_height_rate * safe_dt);
            self.smoothed_torso_height_m += (target_torso_h - self.smoothed_torso_height_m) * stance_alpha;

            const raw_anchor_z: f64 = feet_world[2] + _f64(self.smoothed_torso_height_m);
            const z_alpha: f64 = _f64(1.0 - exp(-self.config.vertical_anchor_rate * safe_dt));
            self.smoothed_anchor_z += (raw_anchor_z - self.smoothed_anchor_z) * z_alpha;

            // Clamp vertical lag so dropping off a cliff or jumping keeps the torso framed.
            const max_lag: f64 = _f64(self.config.max_vertical_lag_m);
            const err_z: f64 = raw_anchor_z - self.smoothed_anchor_z;
            if (err_z > max_lag) {
                self.smoothed_anchor_z = raw_anchor_z - max_lag;
            } else if (err_z < -max_lag) {
                self.smoothed_anchor_z = raw_anchor_z + max_lag;
            }
        }

        const basis: CameraBasis = basisFromAngles(self.yaw_rad, self.pitch_rad);
        const anchor_world: [3]f64 = .{
            feet_world[0] + _f64(basis.right[0] * self.config.shoulder_offset_m),
            feet_world[1] + _f64(basis.right[1] * self.config.shoulder_offset_m),
            self.smoothed_anchor_z,
        };

        const desired_dist: f32 = desiredDistanceForStance(self.config, stance, self.user_distance_offset_m);
        const back_dir: Vec3 = .{ -basis.forward[0], -basis.forward[1], -basis.forward[2] };
        const clear_dist: f32 = if (world_opt) |world|
            probeUnobstructedDistance(world, anchor_world, back_dir, basis.right, basis.up, desired_dist)
        else
            desired_dist;

        if (clear_dist < self.current_distance_m) {
            // Pull in immediately so camera never clips inside a tree trunk or cave wall.
            self.current_distance_m = clear_dist;
        } else {
            const ease_alpha: f32 = 1.0 - exp(-self.config.ease_out_rate * safe_dt);
            self.current_distance_m += (clear_dist - self.current_distance_m) * ease_alpha;
        }

        const eye_world: [3]f64 = .{
            anchor_world[0] + _f64(back_dir[0] * self.current_distance_m),
            anchor_world[1] + _f64(back_dir[1] * self.current_distance_m),
            anchor_world[2] + _f64(back_dir[2] * self.current_distance_m),
        };

        // Aim ray starts cleanly past the chest on the exact center look ray (zero reticle parallax).
        const start_from_eye: f32 = self.current_distance_m + chest_clearance_m;
        const aim_origin: [3]f64 = .{
            eye_world[0] + _f64(basis.forward[0] * start_from_eye),
            eye_world[1] + _f64(basis.forward[1] * start_from_eye),
            eye_world[2] + _f64(basis.forward[2] * start_from_eye),
        };

        const fade_span: f32 = @max(self.config.outline_fade_start_m - self.config.outline_fade_end_m, 1.0e-4);
        const fade_t: f32 = clamp01((self.current_distance_m - self.config.outline_fade_end_m) / fade_span);
        const outline_alpha: f32 = self.config.outline_min_alpha +
            (1.0 - self.config.outline_min_alpha) * fade_t;

        return .{
            .eye_world = eye_world,
            .anchor_world = anchor_world,
            .look_dir = basis.forward,
            .right_dir = basis.right,
            .up_dir = basis.up,
            .yaw_rad = self.yaw_rad,
            .pitch_rad = self.pitch_rad,
            .distance_m = self.current_distance_m,
            .outline_alpha = outline_alpha,
            .aim_ray = .{
                .origin_world = aim_origin,
                .direction = basis.forward,
                .start_from_eye_m = start_from_eye,
                .max_reach_m = max_aim_reach_m,
            },
        };
    }
};

// =================================================================================================
// Unit Tests
// =================================================================================================

test "reticle aim ray and torso anchor stay strictly collinear at any yaw and pitch" {
    const feet: [3]f64 = .{ 12.5, -4.25, 42.0 };
    const angles = [_][2]f32{
        .{ 0.0, 0.0 },
        .{ 0.75, -0.35 },
        .{ -2.10, 0.60 },
        .{ pi, -1.10 },
    };

    for (angles) |pair| {
        var cam: CloseThirdPersonCamera = .init(pair[0], pair[1], .{});
        const frame: CameraFrame = cam.step(feet, .upright, null, physics.hands_reach, 1.0 / 60.0);

        // Vector from eye to anchor must match look_dir * distance_m.
        const to_anchor: [3]f64 = .{
            frame.anchor_world[0] - frame.eye_world[0],
            frame.anchor_world[1] - frame.eye_world[1],
            frame.anchor_world[2] - frame.eye_world[2],
        };
        try expectApproxEqAbs(_f64(frame.look_dir[0] * frame.distance_m), to_anchor[0], 1.0e-5);
        try expectApproxEqAbs(_f64(frame.look_dir[1] * frame.distance_m), to_anchor[1], 1.0e-5);
        try expectApproxEqAbs(_f64(frame.look_dir[2] * frame.distance_m), to_anchor[2], 1.0e-5);

        // Aim ray origin sits strictly past the chest on the same center ray.
        const to_aim: [3]f64 = .{
            frame.aim_ray.origin_world[0] - frame.anchor_world[0],
            frame.aim_ray.origin_world[1] - frame.anchor_world[1],
            frame.aim_ray.origin_world[2] - frame.anchor_world[2],
        };
        try expectApproxEqAbs(_f64(frame.look_dir[0] * chest_clearance_m), to_aim[0], 1.0e-5);
        try expectApproxEqAbs(_f64(frame.look_dir[1] * chest_clearance_m), to_aim[1], 1.0e-5);
        try expectApproxEqAbs(_f64(frame.look_dir[2] * chest_clearance_m), to_aim[2], 1.0e-5);
        try expectApproxEqAbs(@as(f32, 1.0), frame.outline_alpha, 1.0e-5);
    }
}

test "camera smoothly tracks stance height and rejects high-frequency vertical jitter" {
    var cam: CloseThirdPersonCamera = .init(0.0, 0.0, .{});
    const base_feet: [3]f64 = .{ 0.0, 0.0, 10.0 };
    _ = cam.step(base_feet, .upright, null, physics.hands_reach, 1.0 / 60.0);

    // Inject rapid +-0.04 m single-frame micro-jitter (simulating noisy floor contact); anchor stays calm.
    var max_dev: f64 = 0.0;
    const expected_z: f64 = 10.0 + _f64(torsoHeightForStance(.upright));
    var step_i: usize = 0;
    while (step_i < 60) : (step_i += 1) {
        const sign_v: f64 = if ((step_i & 1) == 0) 1.0 else -1.0;
        const noisy_feet: [3]f64 = .{ 0.0, 0.0, 10.0 + sign_v * 0.04 };
        const f: CameraFrame = cam.step(noisy_feet, .upright, null, physics.hands_reach, 1.0 / 60.0);
        max_dev = @max(max_dev, @abs(f.anchor_world[2] - expected_z));
    }
    try expect(max_dev < 0.015);

    // Transition to crawling smoothly lowers torso anchor height within 0.6 s.
    var crawl_frame: CameraFrame = undefined;
    var crawl_i: usize = 0;
    while (crawl_i < 40) : (crawl_i += 1) {
        crawl_frame = cam.step(base_feet, .crawling, null, physics.hands_reach, 1.0 / 60.0);
    }
    try expect(crawl_frame.anchor_world[2] < 10.0 + 0.55);
}

test "camera pulls in immediately before a solid stone wall and eases back out smoothly" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();

    var world: world_sim.ServerWorld = .init(gpa, 0xCAFE, &blocks, &items_reg);
    defer world.deinit();

    // Create a flat empty air chunk at (0, 0, 0) covering [0..10.67 m] on all axes.
    const chunk_pos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 };
    const chunk_ptr: *voxel.Chunk = try gpa.create(voxel.Chunk);
    chunk_ptr.* = try voxel.Chunk.init(gpa, chunk_pos);
    try world.loaded_chunks.put(gpa, chunk_pos, chunk_ptr);

    const stone: voxel.Block = .{ .typ = blocks.built_ins.stone, .data = 0 };
    // Place hiker at (5.0, 5.0, 3.0) looking +Y north; camera wants to sit behind at y = 5.0 - 1.35 = 3.65 m.
    const feet: [3]f64 = .{ 5.0, 5.0, 3.0 };
    // Build a solid stone wall at y_block = 12 (y = 4.00..4.33 m, ~0.67 m behind torso).
    var bx: usize = 10;
    while (bx <= 20) : (bx += 1) {
        var bz: usize = 8;
        while (bz <= 18) : (bz += 1) {
            try chunk_ptr.setBlock(gpa, @intCast(bx), 12, @intCast(bz), stone);
        }
    }

    var cam: CloseThirdPersonCamera = .init(0.0, 0.0, .{});
    const blocked: CameraFrame = cam.step(feet, .upright, &world, physics.hands_reach, 1.0 / 60.0);
    // Wall face is at y = 4.333 m (0.667 m behind y = 5.0), minus 0.18 m margin -> distance <= ~0.52 m!
    try expect(blocked.distance_m < 0.62);
    try expect(blocked.distance_m >= min_pullback_distance_m);
    // Outline alpha fades slightly when compressed tight against wall.
    try expect(blocked.outline_alpha < 1.0);

    // Clear the wall: camera eases back out smoothly rather than jumping in 1 frame.
    bx = 10;
    while (bx <= 20) : (bx += 1) {
        var bz: usize = 8;
        while (bz <= 18) : (bz += 1) {
            try chunk_ptr.setBlock(gpa, @intCast(bx), 12, @intCast(bz), voxel.Block.air);
        }
    }
    const after_one: CameraFrame = cam.step(feet, .upright, &world, physics.hands_reach, 1.0 / 60.0);
    try expect(after_one.distance_m > blocked.distance_m);
    try expect(after_one.distance_m < default_close_distance_m - 0.1);

    var final_frame: CameraFrame = after_one;
    var step_i: usize = 0;
    while (step_i < 90) : (step_i += 1) {
        final_frame = cam.step(feet, .upright, &world, physics.hands_reach, 1.0 / 60.0);
    }
    try expectApproxEqAbs(default_close_distance_m, final_frame.distance_m, 0.02);
    try expectApproxEqAbs(@as(f32, 1.0), final_frame.outline_alpha, 1.0e-3);
}
