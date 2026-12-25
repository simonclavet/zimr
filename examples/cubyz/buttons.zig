//! Unified Player Input Seam: Keyboard/Mouse, Gamepad & Touch -> Wish -> Asked
//! (`examples/cubyz/buttons.zig`)
//!
//! Implements the `Wish` and `Asked` seam types from `src/notes/robot_oft_plan.md` (sections 5.7
//! and 7.2) so `hiker.zig`, `camera.zig`, `hands.zig`, and `together.zig` share one clean,
//! device-independent control contract.
//!
//! Key responsibilities:
//!   - Smooth radial deadzone + circular clamping for analog sticks and touch thumbs;
//!   - Edge-latched `Wish.Press` tracking across high-refresh render frames until a fixed 60 Hz
//!     simulation step consumes the edge (no lost clicks or jumps on 120/240 Hz monitors);
//!   - `StanceController` implementing section 5.7's single lower button (`C` / pad `B`): short tap
//!     cycles `upright -> crouching -> crawling -> upright`, holding >= 0.45 s sits down, and
//!     jumping or pushing the walk stick stands back up;
//!   - `wishToAsked`: transforms camera-relative `Wish` into Z-up world `Asked` velocity and
//!     facing direction, scaled by `thing_kinds.speedShare(carried_kg)` and hiker strength.
//!
//! Architectural invariant: ZERO mutable module globals, ZERO heap allocations.
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");
const thing_kinds = @import("thing_kinds.zig");

const Vec2 = zm.Vec2;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const pi = zm.pi;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;

/// Default inner radial deadzone for analog thumbsticks.
pub const default_stick_inner_deadzone: f32 = 0.15;
/// Default outer saturation radius for analog thumbsticks.
pub const default_stick_outer_deadzone: f32 = 0.95;
/// Seconds the lower button (`C` / pad `B`) must be held to sit down (section 5.7).
pub const sit_hold_seconds: f32 = 0.45;
/// Minimum stick deflection that wakes a seated hiker back up to `.upright`.
pub const stand_up_stick_threshold: f32 = 0.35;

/// Human locomotion speeds in meters per second (section 7.5 L1.4: walk ~1.45, jog ~2.9, sprint 4.5).
pub const SpeedProfile = struct {
    /// Natural hiking stroll speed at moderate stick deflection.
    walk_mps: f32 = 1.45,
    /// Brisk walk / light jog speed at full stick deflection without sprint.
    jog_mps: f32 = 2.90,
    /// Full sprint speed when sprint is held and upright.
    sprint_mps: f32 = 4.50,
    /// Crouching speed (never sprints).
    crouch_mps: f32 = 1.20,
    /// Crawling speed under roofs and into caves (never sprints).
    crawl_mps: f32 = 0.65,
    /// Minimum speed factor retained when exhausted (`strength = 0`).
    min_strength_share: f32 = 0.35,
};

/// How the hiker's torso facing relates to the camera in close third-person.
pub const FacingMode = enum(u8) {
    /// Face camera horizontal forward so the close outline torso stays square behind the center
    /// reticle while motion matching handles strafing and backpedaling cleanly.
    aim_forward,
    /// Face movement direction while walking, keeping current facing when standing still.
    travel_direction,
};

/// What the player asks for in one frame, whichever buttons, stick or fingers said it (section 7.2).
pub const Wish = struct {
    /// Where to go, seen from the camera: `x` to the right, `y` ahead. Length <= 1.0.
    walk: Vec2 = .{ 0.0, 0.0 },
    /// How far the camera turns in this frame, to the right (`+x`) and up (`+y`), in radians.
    look: Vec2 = .{ 0.0, 0.0 },
    sprints: bool = false,
    height: Height = .upright,
    take: Press = .{},
    use: Press = .{},
    jump: Press = .{},
    bag: Press = .{},
    /// Push-to-talk / voice toggle (`V` / pad center / phone mic icon, section 5.7).
    mic: Press = .{},
    /// The wheel or pinch: nearer below zero, farther above.
    reach_steps: f32 = 0.0,
    /// What a touch finger points at, from 0 to 1 across the picture and down. Null: screen center.
    aims_at: ?Vec2 = null,

    /// Requested vertical posture of the hiker.
    pub const Height = enum(u8) {
        upright,
        crouching,
        crawling,
        sitting,
    };

    /// A button press state; edges stay latched until a fixed simulation step consumes them.
    pub const Press = struct {
        went_down: bool = false,
        is_down: bool = false,
        went_up: bool = false,

        /// Combine two sources for the same logical button (e.g. mouse + gamepad trigger).
        pub fn combine(a: Press, b: Press) Press {
            return .{
                .went_down = a.went_down or b.went_down,
                .is_down = a.is_down or b.is_down,
                .went_up = a.went_up or b.went_up,
            };
        }

        /// Clear one-shot edges after a fixed step has observed them, preserving held state.
        pub fn consumeEdges(self: *Press) void {
            self.went_down = false;
            self.went_up = false;
        }
    };

    /// Clear all one-shot press edges and accumulated look/scroll deltas after consumption.
    pub fn consumeStepEvents(self: *Wish) void {
        self.look = .{ 0.0, 0.0 };
        self.reach_steps = 0.0;
        self.take.consumeEdges();
        self.use.consumeEdges();
        self.jump.consumeEdges();
        self.bag.consumeEdges();
        self.mic.consumeEdges();
    }
};

/// What the hiker's body is asked until the next command. World coordinates: meters, Z-up (section 7.2).
pub const Asked = struct {
    /// Desired horizontal ground velocity in Z-up world coordinates (`x` east, `y` north), m/s.
    velocity: Vec2 = .{ 0.0, 0.0 },
    /// Desired unit horizontal facing in Z-up world coordinates. Null: face travel direction.
    facing: ?Vec2 = null,
    /// Requested posture.
    height: Wish.Height = .upright,
    /// World targets for left (`[0]`) and right (`[1]`) hands. Null: free / procedural.
    hands: [2]?[3]f64 = .{ null, null },
    /// From 1 down to 0: what hunger, cold and a hard fall have left of the hiker's strength.
    strength: f32 = 1.0,
    /// From 0 up to 1: cold shivering intensity.
    shiver: f32 = 0.0,
    /// True on the step a jump is requested while upright.
    jumps: bool = false,
    /// True while sprinting upright.
    sprints: bool = false,
};

/// Raw per-frame digital and analog device sample fed into `InputAssembler.sample`.
pub const RawInput = struct {
    // Keyboard & mouse.
    key_forward: bool = false,
    key_back: bool = false,
    key_left: bool = false,
    key_right: bool = false,
    key_sprint: bool = false,
    key_lower: bool = false,
    key_jump: bool = false,
    key_bag: bool = false,
    key_mic: bool = false,
    mouse_take: bool = false,
    mouse_use: bool = false,
    /// Mouse look delta already scaled to radians (`+x` turns right, `+y` looks up).
    mouse_look_rad: Vec2 = .{ 0.0, 0.0 },
    wheel_steps: f32 = 0.0,

    // Gamepad (optional; leave zeroed when disconnected).
    pad_left_stick: Vec2 = .{ 0.0, 0.0 },
    pad_right_stick: Vec2 = .{ 0.0, 0.0 },
    pad_look_rate_rad_s: f32 = 2.6,
    pad_sprint: bool = false,
    pad_lower: bool = false,
    pad_jump: bool = false,
    pad_bag: bool = false,
    pad_mic: bool = false,
    pad_take: bool = false,
    pad_use: bool = false,
    pad_reach_steps: f32 = 0.0,

    // Touch controls (optional; leave zeroed on desktop).
    touch_walk: Vec2 = .{ 0.0, 0.0 },
    touch_look_rad: Vec2 = .{ 0.0, 0.0 },
    touch_sprint: bool = false,
    touch_lower: bool = false,
    touch_jump: bool = false,
    touch_bag: bool = false,
    touch_mic: bool = false,
    touch_take: bool = false,
    touch_use: bool = false,
    touch_reach_steps: f32 = 0.0,
    touch_aims_at: ?Vec2 = null,
};

/// Latches button edges across fast render frames so a fixed 60 Hz step never drops a brief tap.
pub const PressLatch = struct {
    was_down: bool = false,
    latched: Wish.Press = .{},

    /// Feed current physical held state during a render/input frame.
    pub fn update(self: *PressLatch, is_down: bool) void {
        if (is_down and !self.was_down) {
            self.latched.went_down = true;
        }
        if (!is_down and self.was_down) {
            self.latched.went_up = true;
        }
        self.latched.is_down = is_down;
        self.was_down = is_down;
    }

    /// Read current latched state without clearing edges.
    pub fn peek(self: *const PressLatch) Wish.Press {
        return self.latched;
    }

    /// Read current latched state and clear one-shot edges for the next simulation step.
    pub fn take(self: *PressLatch) Wish.Press {
        const result: Wish.Press = self.latched;
        self.latched.consumeEdges();
        return result;
    }

    /// Reset completely (e.g. behind Escape menu or focus loss).
    pub fn reset(self: *PressLatch) void {
        self.was_down = false;
        self.latched = .{};
    }
};

/// Smooth radial deadzone mapping `[inner, outer]` linearly onto `[0, 1]` with circular clamping.
pub fn applyRadialDeadzone(raw: Vec2, inner: f32, outer: f32) Vec2 {
    const len_sq: f32 = raw[0] * raw[0] + raw[1] * raw[1];
    if (len_sq <= 1.0e-12) {
        return .{ 0.0, 0.0 };
    }
    const len: f32 = sqrt(len_sq);
    if (len <= inner) {
        return .{ 0.0, 0.0 };
    }
    const span: f32 = @max(outer - inner, 1.0e-4);
    const scaled: f32 = clamp01((len - inner) / span);
    const factor: f32 = scaled / len;
    return .{ raw[0] * factor, raw[1] * factor };
}

/// Clamp any 2D vector to unit length without distorting vectors already inside the unit disk.
pub fn clampUnit2(v: Vec2) Vec2 {
    const len_sq: f32 = v[0] * v[0] + v[1] * v[1];
    if (len_sq <= 1.0) {
        return v;
    }
    const inv_len: f32 = 1.0 / sqrt(len_sq);
    return .{ v[0] * inv_len, v[1] * inv_len };
}

/// State machine for section 5.7's single lower button (`C` / pad `B` / phone left pad):
///   - short tap cycles `upright -> crouching -> crawling -> upright` (or stands from `sitting`);
///   - holding >= `sit_hold_seconds` sits down;
///   - pressing jump while lowered stands back up (consuming the jump so you do not hop);
///   - pushing the walk stick past `stand_up_stick_threshold` while seated stands back up.
pub const StanceController = struct {
    height: Wish.Height = .upright,
    lower_held_s: f32 = 0.0,
    sat_during_hold: bool = false,

    /// Advance posture state; returns `true` when `jump_went_down` was consumed to stand up.
    pub fn step(
        self: *StanceController,
        lower_press: Wish.Press,
        jump_went_down: bool,
        walk_mag: f32,
        dt: f32,
    ) bool {
        const safe_dt: f32 = @max(dt, 0.0);

        if (lower_press.went_down) {
            self.lower_held_s = 0.0;
            self.sat_during_hold = false;
        }

        if (lower_press.is_down) {
            self.lower_held_s += safe_dt;
            if (!self.sat_during_hold and self.lower_held_s >= sit_hold_seconds) {
                self.height = .sitting;
                self.sat_during_hold = true;
            }
        }

        if (lower_press.went_up) {
            if (!self.sat_during_hold) {
                self.height = switch (self.height) {
                    .upright => .crouching,
                    .crouching => .crawling,
                    .crawling => .upright,
                    .sitting => .upright,
                };
            }
            self.lower_held_s = 0.0;
            self.sat_during_hold = false;
        }

        if (self.height == .sitting and walk_mag >= stand_up_stick_threshold and !lower_press.is_down) {
            self.height = .upright;
        }

        if (jump_went_down and self.height != .upright) {
            self.height = switch (self.height) {
                .upright => .upright,
                .crouching => .upright,
                .crawling => .crouching,
                .sitting => .upright,
            };
            return true;
        }

        return false;
    }

    /// Force a specific stance (e.g. loading a saved game or waking after a fall).
    pub fn setHeight(self: *StanceController, height: Wish.Height) void {
        self.height = height;
        self.lower_held_s = 0.0;
        self.sat_during_hold = false;
    }
};

/// Stateful assembler turning per-frame `RawInput` from mouse/keys, gamepad, and touch into a
/// single `Wish` with latched edges and consistent stance transitions.
pub const InputAssembler = struct {
    inner_deadzone: f32 = default_stick_inner_deadzone,
    outer_deadzone: f32 = default_stick_outer_deadzone,
    stance: StanceController = .{},
    take_latch: PressLatch = .{},
    use_latch: PressLatch = .{},
    jump_latch: PressLatch = .{},
    lower_latch: PressLatch = .{},
    bag_latch: PressLatch = .{},
    mic_latch: PressLatch = .{},
    accumulated_look: Vec2 = .{ 0.0, 0.0 },
    accumulated_reach_steps: f32 = 0.0,
    latest_walk: Vec2 = .{ 0.0, 0.0 },
    latest_sprints: bool = false,
    latest_aims_at: ?Vec2 = null,

    /// Sample devices during a render frame (may run faster or slower than the 60 Hz step).
    pub fn sampleFrame(self: *InputAssembler, raw: RawInput, frame_dt: f32) void {
        const safe_dt: f32 = @max(frame_dt, 0.0);

        const kb_x: f32 = (if (raw.key_right) @as(f32, 1.0) else @as(f32, 0.0)) -
            (if (raw.key_left) @as(f32, 1.0) else @as(f32, 0.0));
        const kb_y: f32 = (if (raw.key_forward) @as(f32, 1.0) else @as(f32, 0.0)) -
            (if (raw.key_back) @as(f32, 1.0) else @as(f32, 0.0));
        const kb_walk: Vec2 = clampUnit2(.{ kb_x, kb_y });
        const pad_walk: Vec2 = applyRadialDeadzone(raw.pad_left_stick, self.inner_deadzone, self.outer_deadzone);
        const touch_walk: Vec2 = clampUnit2(raw.touch_walk);

        self.latest_walk = clampUnit2(.{
            kb_walk[0] + pad_walk[0] + touch_walk[0],
            kb_walk[1] + pad_walk[1] + touch_walk[1],
        });

        const pad_look: Vec2 = applyRadialDeadzone(raw.pad_right_stick, self.inner_deadzone, self.outer_deadzone);
        const look_delta: Vec2 = .{
            raw.mouse_look_rad[0] + raw.touch_look_rad[0] + pad_look[0] * raw.pad_look_rate_rad_s * safe_dt,
            raw.mouse_look_rad[1] + raw.touch_look_rad[1] + pad_look[1] * raw.pad_look_rate_rad_s * safe_dt,
        };
        self.accumulated_look = .{
            self.accumulated_look[0] + look_delta[0],
            self.accumulated_look[1] + look_delta[1],
        };
        self.accumulated_reach_steps += raw.wheel_steps + raw.pad_reach_steps + raw.touch_reach_steps;
        self.latest_sprints = raw.key_sprint or raw.pad_sprint or raw.touch_sprint;
        self.latest_aims_at = raw.touch_aims_at;

        self.take_latch.update(raw.mouse_take or raw.pad_take or raw.touch_take);
        self.use_latch.update(raw.mouse_use or raw.pad_use or raw.touch_use);
        self.jump_latch.update(raw.key_jump or raw.pad_jump or raw.touch_jump);
        self.lower_latch.update(raw.key_lower or raw.pad_lower or raw.touch_lower);
        self.bag_latch.update(raw.key_bag or raw.pad_bag or raw.touch_bag);
        self.mic_latch.update(raw.key_mic or raw.pad_mic or raw.touch_mic);
    }

    /// Consume accumulated look deltas for smooth camera rotation every render frame.
    pub fn consumeLookDelta(self: *InputAssembler) Vec2 {
        const delta: Vec2 = self.accumulated_look;
        self.accumulated_look = .{ 0.0, 0.0 };
        return delta;
    }

    /// Produce one `Wish` for a fixed simulation step of `step_dt` seconds and clear latched edges.
    pub fn consumeWishForStep(self: *InputAssembler, step_dt: f32) Wish {
        const lower_press: Wish.Press = self.lower_latch.take();
        var jump_press: Wish.Press = self.jump_latch.take();
        const walk_mag: f32 = sqrt(
            self.latest_walk[0] * self.latest_walk[0] + self.latest_walk[1] * self.latest_walk[1],
        );
        const jump_used_to_stand: bool = self.stance.step(lower_press, jump_press.went_down, walk_mag, step_dt);
        if (jump_used_to_stand) {
            jump_press.went_down = false;
            jump_press.is_down = false;
        }

        const reach: f32 = self.accumulated_reach_steps;
        self.accumulated_reach_steps = 0.0;
        const look: Vec2 = self.consumeLookDelta();

        return .{
            .walk = self.latest_walk,
            .look = look,
            .sprints = self.latest_sprints and self.stance.height == .upright,
            .height = self.stance.height,
            .take = self.take_latch.take(),
            .use = self.use_latch.take(),
            .jump = jump_press,
            .bag = self.bag_latch.take(),
            .mic = self.mic_latch.take(),
            .reach_steps = reach,
            .aims_at = self.latest_aims_at,
        };
    }

    /// Produce an empty `Wish` and clear all held states (used behind the Escape menu, section 7.2).
    pub fn clearForMenu(self: *InputAssembler) Wish {
        self.take_latch.reset();
        self.use_latch.reset();
        self.jump_latch.reset();
        self.lower_latch.reset();
        self.bag_latch.reset();
        self.mic_latch.reset();
        self.accumulated_look = .{ 0.0, 0.0 };
        self.accumulated_reach_steps = 0.0;
        self.latest_walk = .{ 0.0, 0.0 };
        self.latest_sprints = false;
        self.latest_aims_at = null;
        return .{ .height = self.stance.height };
    }
};

/// Convert camera-relative `Wish` into Z-up world `Asked` velocity and facing, using `physics.zig`'s
/// exact horizontal yaw basis (`yaw = 0` looks along `+Y` north, right is `+X` east).
pub fn wishToAsked(
    wish: Wish,
    camera_yaw_rad: f32,
    carried_kg: f32,
    strength: f32,
    shiver: f32,
    facing_mode: FacingMode,
    speeds: SpeedProfile,
) Asked {
    const clamped_strength: f32 = clamp01(strength);
    const clamped_shiver: f32 = clamp01(shiver);
    const load_share: f32 = thing_kinds.speedShare(carried_kg);
    const strength_share: f32 = speeds.min_strength_share + (1.0 - speeds.min_strength_share) * clamped_strength;
    const speed_scale: f32 = load_share * strength_share;

    // Exact Cubyz Z-up horizontal basis: forward = (sin(yaw), cos(yaw)), right = (cos(yaw), -sin(yaw)).
    const sin_yaw: f32 = sinRad(camera_yaw_rad);
    const cos_yaw: f32 = cosRad(camera_yaw_rad);
    const forward_xy: Vec2 = .{ sin_yaw, cos_yaw };
    const right_xy: Vec2 = .{ cos_yaw, -sin_yaw };

    const walk: Vec2 = clampUnit2(wish.walk);
    const walk_mag: f32 = sqrt(walk[0] * walk[0] + walk[1] * walk[1]);

    const raw_speed_mps: f32 = switch (wish.height) {
        .sitting => 0.0,
        .crawling => walk_mag * speeds.crawl_mps,
        .crouching => walk_mag * speeds.crouch_mps,
        .upright => blk: {
            if (walk_mag <= 1.0e-5) {
                break :blk 0.0;
            }
            if (wish.sprints and walk_mag > 0.25) {
                break :blk walk_mag * speeds.sprint_mps;
            }
            // Piecewise smooth analog curve: 0..0.55 maps to stroll/walk, 0.55..1.0 ramps to jog.
            if (walk_mag <= 0.55) {
                const t: f32 = walk_mag / 0.55;
                break :blk t * speeds.walk_mps;
            }
            const t: f32 = (walk_mag - 0.55) / 0.45;
            break :blk speeds.walk_mps + t * (speeds.jog_mps - speeds.walk_mps);
        },
    };

    const target_speed_mps: f32 = raw_speed_mps * speed_scale;
    const world_vel: Vec2 = if (walk_mag > 1.0e-5 and target_speed_mps > 0.0) blk: {
        const dir_x: f32 = (right_xy[0] * walk[0] + forward_xy[0] * walk[1]) / walk_mag;
        const dir_y: f32 = (right_xy[1] * walk[0] + forward_xy[1] * walk[1]) / walk_mag;
        break :blk .{ dir_x * target_speed_mps, dir_y * target_speed_mps };
    } else .{ 0.0, 0.0 };

    const facing: ?Vec2 = switch (facing_mode) {
        .aim_forward => forward_xy,
        .travel_direction => null,
    };

    const can_sprint: bool = wish.sprints and wish.height == .upright and walk_mag > 0.25 and load_share >= 0.65;
    return .{
        .velocity = world_vel,
        .facing = facing,
        .height = wish.height,
        .strength = clamped_strength,
        .shiver = clamped_shiver,
        .jumps = wish.jump.went_down and wish.height == .upright,
        .sprints = can_sprint,
    };
}

// =================================================================================================
// Unit Tests
// =================================================================================================

test "radial deadzone filters drift, scales smoothly, and clamps diagonals to unit circle" {
    const tiny: Vec2 = applyRadialDeadzone(.{ 0.08, -0.10 }, 0.15, 0.95);
    try expectEqual(@as(f32, 0.0), tiny[0]);
    try expectEqual(@as(f32, 0.0), tiny[1]);

    const mid: Vec2 = applyRadialDeadzone(.{ 0.55, 0.0 }, 0.15, 0.95);
    try expectApproxEqAbs(@as(f32, 0.5), mid[0], 1.0e-4);
    try expectApproxEqAbs(@as(f32, 0.0), mid[1], 1.0e-4);

    const diag: Vec2 = applyRadialDeadzone(.{ 1.0, 1.0 }, 0.15, 0.95);
    const diag_len: f32 = sqrt(diag[0] * diag[0] + diag[1] * diag[1]);
    try expectApproxEqAbs(@as(f32, 1.0), diag_len, 1.0e-4);
    try expectApproxEqAbs(diag[0], diag[1], 1.0e-4);
}

test "stance controller cycles on tap, sits on hold, and stands on jump or stick" {
    var stance: StanceController = .{};
    try expectEqual(Wish.Height.upright, stance.height);

    // Tap C -> crouching.
    _ = stance.step(.{ .went_down = true, .is_down = true }, false, 0.0, 1.0 / 60.0);
    _ = stance.step(.{ .is_down = false, .went_up = true }, false, 0.0, 1.0 / 60.0);
    try expectEqual(Wish.Height.crouching, stance.height);

    // Tap C again -> crawling.
    _ = stance.step(.{ .went_down = true, .is_down = true }, false, 0.0, 1.0 / 60.0);
    _ = stance.step(.{ .is_down = false, .went_up = true }, false, 0.0, 1.0 / 60.0);
    try expectEqual(Wish.Height.crawling, stance.height);

    // Jump while crawling consumes jump and rises to crouching.
    const consumed: bool = stance.step(.{}, true, 0.0, 1.0 / 60.0);
    try expect(consumed);
    try expectEqual(Wish.Height.crouching, stance.height);

    // Hold C >= 0.45 s -> sitting; releasing afterwards stays sitting.
    _ = stance.step(.{ .went_down = true, .is_down = true }, false, 0.0, 0.25);
    _ = stance.step(.{ .is_down = true }, false, 0.0, 0.25);
    try expectEqual(Wish.Height.sitting, stance.height);
    _ = stance.step(.{ .went_up = true }, false, 0.0, 1.0 / 60.0);
    try expectEqual(Wish.Height.sitting, stance.height);

    // Pushing stick > threshold wakes seated hiker back to upright.
    _ = stance.step(.{}, false, 0.6, 1.0 / 60.0);
    try expectEqual(Wish.Height.upright, stance.height);
}

test "input assembler latches brief clicks across fast frames until fixed step consumes them" {
    var assembler: InputAssembler = .{};

    // Frame 1: click down.
    assembler.sampleFrame(.{ .mouse_take = true, .mouse_look_rad = .{ 0.05, 0.01 } }, 1.0 / 240.0);
    // Frame 2: click already released before the 60 Hz step fires.
    assembler.sampleFrame(.{ .mouse_take = false, .mouse_look_rad = .{ 0.05, -0.01 } }, 1.0 / 240.0);

    const wish: Wish = assembler.consumeWishForStep(1.0 / 60.0);
    try expect(wish.take.went_down);
    try expect(wish.take.went_up);
    try expect(!wish.take.is_down);
    try expectApproxEqAbs(@as(f32, 0.10), wish.look[0], 1.0e-5);
    try expectApproxEqAbs(@as(f32, 0.00), wish.look[1], 1.0e-5);

    // Next step sees no stale edge.
    const next_wish: Wish = assembler.consumeWishForStep(1.0 / 60.0);
    try expect(!next_wish.take.went_down);
    try expect(!next_wish.take.went_up);
}

test "wishToAsked maps camera yaw basis and slows accurately with carried weight" {
    const speeds: SpeedProfile = .{};
    const forward_wish: Wish = .{ .walk = .{ 0.0, 1.0 }, .sprints = false, .height = .upright };

    // yaw = 0 faces +Y north.
    const north: Asked = wishToAsked(forward_wish, 0.0, 0.0, 1.0, 0.0, .aim_forward, speeds);
    try expectApproxEqAbs(@as(f32, 0.0), north.velocity[0], 1.0e-4);
    try expectApproxEqAbs(speeds.jog_mps, north.velocity[1], 1.0e-4);
    try expectApproxEqAbs(@as(f32, 0.0), north.facing.?[0], 1.0e-4);
    try expectApproxEqAbs(@as(f32, 1.0), north.facing.?[1], 1.0e-4);

    // yaw = +pi/2 faces +X east.
    const east: Asked = wishToAsked(forward_wish, pi * 0.5, 0.0, 1.0, 0.0, .aim_forward, speeds);
    try expectApproxEqAbs(speeds.jog_mps, east.velocity[0], 1.0e-4);
    try expectApproxEqAbs(@as(f32, 0.0), east.velocity[1], 1.0e-4);

    // Carrying 55 kg (full 30 kg bag + 25 kg rock cube) halves speed per thing_kinds.speedShare.
    const heavy: Asked = wishToAsked(forward_wish, 0.0, 55.0, 1.0, 0.0, .aim_forward, speeds);
    try expectApproxEqAbs(speeds.jog_mps * 0.5, heavy.velocity[1], 1.0e-3);
}
