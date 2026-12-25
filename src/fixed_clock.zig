//! fixed_clock - how many steps of a simulation a displayed frame owes, so that a world goes at one speed on every
//! screen. A simulation advances by steps of one length; a display shows 60, 90, 120 or 144 frames a second, and now
//! and then misses one. The clock keeps what a frame leaves over for the next one:
//!
//!     clock: z.FixedClock = .{ .step_seconds = 1.0 / 180.0, .most_steps = 4 },
//!     ...
//!     for (0..s.clock.stepsFor(f.time.delta_time)) |_| {
//!         step(s);
//!     }
//!
//! To slow the world down or speed it up, multiply `delta_time`; to pause it, do not ask.

const std = @import("std");
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const zm = @import("zm");
const _f32 = zm._f32;

/// Says how many steps of one length a frame has to take, and keeps the rest of its time for the next.
pub const FixedClock = struct {
    /// How long one step is, in the world's seconds.
    step_seconds: f32,
    /// The most steps one frame takes. On a machine too slow for its steps the world then goes slower; without a limit
    /// each late frame would owe more steps than the last, and the page would stop.
    most_steps: u32,
    /// The time shown and not yet simulated, in steps: at most one, and a little below zero when a step was taken
    /// early. A drawing can add it to what moves, for a screen faster than the steps.
    left_over: f32 = 0,

    /// How early a step may be taken, in steps. Frames never last exactly the same time: without this, a frame that
    /// should have three steps would have sometimes two and sometimes four.
    const early_allowance: f32 = 0.1;

    /// How many steps to take in a frame `delta_time` seconds after the last.
    pub fn stepsFor(clock: *FixedClock, delta_time: f32) u32 {
        const owed: f32 = clock.left_over + delta_time / clock.step_seconds;
        const due: f32 = @floor(owed + early_allowance);
        if (due > _f32(clock.most_steps)) {
            // Too late to catch up: what is over the limit is forgotten.
            clock.left_over = 0;
            return clock.most_steps;
        }
        clock.left_over = owed - due;
        return @trunc(due);
    }
};

/// How fast the frames and the steps come, over the last half second: numbers one can read, not the flicker of each
/// frame. Count every frame.
pub const Pace = struct {
    frames_per_second: f32 = 0,
    steps_per_second: f32 = 0,
    /// Whether the last frame counted brought new numbers: a good moment to measure other things too.
    is_fresh: bool = false,
    seconds: f32 = 0,
    frames: u32 = 0,
    steps: u32 = 0,

    /// Counts a frame that came `delta_time` seconds after the last, with so many steps. It wants the time as it was,
    /// `f.time.raw_delta_time`: the other one never says more than a tenth of a second, however long the frame took.
    pub fn count(pace: *Pace, delta_time: f32, steps: u32) void {
        pace.seconds += delta_time;
        pace.frames += 1;
        pace.steps += steps;
        pace.is_fresh = pace.seconds >= 0.5;
        if (pace.is_fresh) {
            pace.frames_per_second = _f32(pace.frames) / pace.seconds;
            pace.steps_per_second = _f32(pace.steps) / pace.seconds;
            pace.seconds = 0;
            pace.frames = 0;
            pace.steps = 0;
        }
    }
};

test "Pace: the frames and the steps of a second" {
    var pace: Pace = .{};
    var fresh_numbers: u32 = 0;
    for (0..96) |_| {
        pace.count(1.0 / 90.0, 2);
        fresh_numbers += @intFromBool(pace.is_fresh);
    }
    try expectApproxEqAbs(90, pace.frames_per_second, 0.01);
    try expectApproxEqAbs(180, pace.steps_per_second, 0.01);
    try expectEqual(2, fresh_numbers);
}

test "FixedClock: a world goes at one speed on every screen" {
    for ([_]f32{ 24, 59.94, 60, 75, 90, 120, 144, 240 }) |frames_per_second| {
        var clock: FixedClock = .{ .step_seconds = 1.0 / 180.0, .most_steps = 8 };
        const frame_count: u32 = @round(10 * frames_per_second);
        var steps: u32 = 0;
        for (0..frame_count) |_| {
            steps += clock.stepsFor(1 / frames_per_second);
        }
        // Ten seconds are 1,800 steps; the frame count was rounded, and the last frame may still owe a step.
        try expectApproxEqAbs(180 * _f32(frame_count) / frames_per_second, _f32(steps), 1.01);
    }
}

test "FixedClock: frames that are a little early or late still get the same steps" {
    var clock: FixedClock = .{ .step_seconds = 1.0 / 180.0, .most_steps = 8 };
    for (0..600) |frame| {
        const jitter: f32 = if (frame % 2 == 0) 0.0003 else -0.0003;
        try expectEqual(@as(u32, 3), clock.stepsFor(1.0 / 60.0 + jitter));
    }
}

test "FixedClock: a slow frame is cut, and nothing of it is owed later" {
    var clock: FixedClock = .{ .step_seconds = 1.0 / 180.0, .most_steps = 4 };
    try expectEqual(@as(u32, 4), clock.stepsFor(0.1));
    try expectEqual(@as(u32, 3), clock.stepsFor(1.0 / 60.0));
    try expectEqual(@as(u32, 0), clock.stepsFor(0));
    try expect(@abs(clock.left_over) < 0.01);
}
