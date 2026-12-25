//! fastest_clock - how many steps of a simulation a frame has room for: as many as this machine can take and still show
//! 60 frames a second. It is for a world with no right speed of its own, which one would rather see grow than wait for:
//! a life, a crystal, a pattern that spreads. Water has a right speed, and a thrown ball too: theirs is `FixedClock`.
//!
//!     clock: z.FastestClock = .{},
//!     ...
//!     for (0..s.clock.stepsFor(f.time.raw_delta_time)) |_| {
//!         step(s);
//!     }
//!
//! Few machines say how busy their GPU is, and none how fast it could be: a phone's goes slowly until it has more to
//! do. But with too much to do, frames come late, and that shows everywhere. So the clock finds the most steps by
//! trying:
//!
//!     steps
//!       |        _
//!       |       | |                  /|                                          /|
//!       |       | |_________________/ |_________________________________________/ |____
//!       |     __|
//!       |   __|
//!       | __|
//!       +------------------------------------------------------------------------------- time
//!         doubles  late: fewer,     tries    late again: back,                  tries
//!                  and stays        more     and stays twice as long            more
//!
//! When the machine has more room than before, a trial goes well, and the next one follows at once.

const std = @import("std");
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const FramePacer = @import("frame_pacer.zig").FramePacer;
const host = @import("host.zig");
const zm = @import("zm");
const _f32 = zm._f32;
const _f64 = zm._f64;
const clamp = zm.clamp;

/// Says how many steps a frame takes: as many as the machine can, at 60 frames a second.
pub const FastestClock = struct {
    /// More it never takes, however fast the machine is.
    most_steps: u32 = 64,
    /// How many steps a frame has now.
    steps: u32 = 1,
    /// How many it had before the clock tried more: those were not too many. 0 once it has gone back.
    steps_before: u32 = 0,
    /// The frames since the number of steps changed.
    frames: u32 = 0,
    /// How far the frames are behind, in frames.
    lateness: f32 = 0,
    /// After how many frames in time the clock tries more.
    tries_after: u32 = frames_to_double,
    /// How many frames it last stayed after it had gone back; 0 as long as it never had to.
    patience: u32 = 0,

    pub const frames_per_second: f32 = 60;
    /// The first frames after a change still show what was before it: a GPU works a little behind.
    const frames_under_way: u32 = 4;
    /// So far behind, there were too many steps. A frame or two alone are a hiccup, and those have many reasons.
    const most_lateness: f32 = 2.5;
    /// What a frame in time makes good: after a second or two, a hiccup is forgotten.
    const made_good: f32 = 0.03;
    /// The longest a single frame counts, in frames: the page was loading, or nobody was looking at it.
    const longest_frame: f32 = 2.4;
    /// Of the steps that would just fit, how many it takes: the browser wants to draw its page too.
    const share_taken: f32 = 0.8;
    const frames_to_double: u32 = 20;
    const frames_to_add: u32 = 30;
    /// Two seconds, and two minutes.
    const first_patience: u32 = 120;
    const most_patience: u32 = 7200;

    /// There were too many: it takes fewer, and stays there for twice as long as the last time.
    fn goBack(clock: *FastestClock, frames_seen: u32) void {
        // With one step there is nothing to take away.
        if (clock.steps > 1) {
            // The sooner the frames fell behind, the more there were too many.
            const slowness: f32 = 1 + most_lateness / _f32(frames_seen);
            // On some displays a frame that is a little late waits for a whole one more, and all looks far too slow.
            // But what was in time a moment ago would be again.
            const fitting: f32 = @max(_f32(clock.steps) / slowness, _f32(clock.steps_before) + 0.5);
            const fewer: u32 = @round(share_taken * fitting);
            clock.steps = clamp(fewer, 1, clock.steps - 1);
            clock.patience = clamp(clock.patience * 2, first_patience, most_patience);
            clock.tries_after = clock.patience;
        }
        clock.steps_before = 0;
        clock.frames = 0;
        clock.lateness = 0;
    }

    /// In time for long enough: twice as many steps as long as there never were too many, and later a few more.
    fn tryMore(clock: *FastestClock) void {
        const knows_too_many: bool = clock.patience > 0;
        const more: u32 = if (knows_too_many) @max(clock.steps / 16, 1) else clock.steps;
        clock.steps_before = clock.steps;
        clock.steps += more;
        clock.tries_after = if (knows_too_many) frames_to_add else frames_to_double;
        clock.frames = 0;
        clock.lateness = 0;
    }

    /// Goes back when the frames fall behind, and tries more when they were in time for long enough.
    fn watch(clock: *FastestClock, delta_time: f32) void {
        const frame_length: f32 = @min(delta_time * frames_per_second, longest_frame);
        clock.lateness = @max(clock.lateness + frame_length - 1 - made_good, 0);
        const frames_seen: u32 = clock.frames - frames_under_way;
        if (clock.lateness > most_lateness) {
            clock.goBack(frames_seen);
        } else if (frames_seen >= clock.tries_after and clock.steps < clock.most_steps) {
            clock.tryMore();
        }
    }

    /// How many steps to take in a frame `delta_time` seconds after the last. It wants the time as it was,
    /// `f.time.raw_delta_time`: in the other one, late frames are smoothed away. Ask once a frame, and not while the
    /// world stands still.
    pub fn stepsFor(clock: *FastestClock, delta_time: f32) u32 {
        if (comptime host.kind == .headless) {
            // These frames come out of a script: they are never late, and every run has to be the same run.
            return 1;
        }
        clock.frames += 1;
        if (clock.frames > frames_under_way) {
            clock.watch(delta_time);
        }
        clock.steps = @min(clock.steps, clock.most_steps);
        return clock.steps;
    }

    /// Something else is simulated now, more of it or less: the search begins again.
    pub fn startOver(clock: *FastestClock) void {
        const most_steps: u32 = clock.most_steps;
        clock.* = .{ .most_steps = most_steps };
    }
};

// ---- Tests, on machines that are made up ----

/// A machine to try the clock on: a GPU that takes its time for each picture and each step, a display, and a browser
/// that lets the app be a frame or two ahead of the GPU.
const Machine = struct {
    step_ms: f64,
    picture_ms: f64 = 2,
    display_frames_per_second: f64 = 60,
    /// How many frames may be under way at once: 1 or 2. With 1, a frame that is a little late makes the next one wait
    /// for a whole frame of the display.
    frames_ahead: usize = 2,
    now_ms: f64 = 0,
    /// When the GPU is done with the last frame, and with the one before it.
    done_ms: [2]f64 = .{ 0, 0 },
    pacer: FramePacer = .{},
    /// How long the last frame was, in seconds.
    delta_time: f32 = 0,

    /// What one sees of a machine in some seconds.
    const Seen = struct { steps_a_frame: f64, frames_per_second: f64 };

    /// How many steps fit in a frame, whole ones: one at least.
    fn stepsThatFit(machine: Machine) f64 {
        const display_ms: f64 = 1000 / machine.display_frames_per_second;
        const frame_ms: f64 = 1000.0 / 60.0;
        // One at a time, each has to be done when the display wants the next: some are shorter than others where the
        // display's own rate is no multiple of 60.
        const shortest_ms: f64 = @floor(frame_ms / display_ms + 1e-6) * display_ms;
        const time_ms: f64 = if (machine.frames_ahead == 1) shortest_ms else frame_ms;
        return @max(@floor((time_ms - machine.picture_ms) / machine.step_ms), 1);
    }

    fn drawFrame(machine: *Machine, steps: u32) void {
        const one_before_ms: f64 = machine.done_ms[0];
        const work_ms: f64 = machine.picture_ms + _f64(steps) * machine.step_ms;
        machine.done_ms = .{ @max(machine.now_ms, one_before_ms) + work_ms, one_before_ms };
        const last_ms: f64 = machine.now_ms;
        var is_next_drawn: bool = false;
        while (!is_next_drawn) {
            machine.now_ms += 1000 / machine.display_frames_per_second;
            const may_go_on: bool = machine.done_ms[machine.frames_ahead - 1] <= machine.now_ms;
            is_next_drawn = may_go_on and machine.pacer.shouldRun(machine.now_ms, 60);
        }
        machine.delta_time = @floatCast((machine.now_ms - last_ms) / 1000);
    }

    fn runFor(machine: *Machine, clock: *FastestClock, seconds: f64) Seen {
        const begin_ms: f64 = machine.now_ms;
        var frames: f64 = 0;
        var steps: f64 = 0;
        while (machine.now_ms < begin_ms + seconds * 1000) {
            const steps_now: u32 = clock.stepsFor(machine.delta_time);
            machine.drawFrame(steps_now);
            steps += _f64(steps_now);
            frames += 1;
        }
        const seconds_seen: f64 = (machine.now_ms - begin_ms) / 1000;
        return .{ .steps_a_frame = steps / frames, .frames_per_second = frames / seconds_seen };
    }
};

test "FastestClock: most of the steps that fit, at 60 frames a second, on machines of every kind" {
    for ([_]f64{ 0.5, 1, 3, 6.5 }) |step_ms| {
        for ([_]f64{ 60, 90, 120, 144 }) |display_frames_per_second| {
            for ([_]usize{ 1, 2 }) |frames_ahead| {
                var machine: Machine = .{
                    .step_ms = step_ms,
                    .display_frames_per_second = display_frames_per_second,
                    .frames_ahead = frames_ahead,
                };
                var clock: FastestClock = .{};
                // It is there after a few seconds...
                const at_first: Machine.Seen = machine.runFor(&clock, 5);
                try expect(at_first.frames_per_second > 55);
                // ... and stays.
                const later: Machine.Seen = machine.runFor(&clock, 60);
                try expect(later.steps_a_frame > 0.75 * machine.stepsThatFit());
                // Its trials go a little over it.
                try expect(later.steps_a_frame < machine.stepsThatFit() + 0.1);
                try expect(later.frames_per_second > 59.4);
            }
        }
    }
}

test "FastestClock: one step at least, on a machine too slow for it, and never more than the most" {
    var slow: Machine = .{ .step_ms = 30 };
    var clock: FastestClock = .{};
    try expectEqual(1, slow.runFor(&clock, 60).steps_a_frame);

    var fast: Machine = .{ .step_ms = 0.01 };
    clock = .{ .most_steps = 12 };
    _ = fast.runFor(&clock, 10);
    try expectEqual(12, fast.runFor(&clock, 10).steps_a_frame);
    // Someone turns it down while it runs.
    clock.most_steps = 3;
    try expectEqual(3, fast.runFor(&clock, 10).steps_a_frame);
}

test "FastestClock: a hiccup is no reason for fewer steps, however long it is" {
    var machine: Machine = .{ .step_ms = 1 };
    var clock: FastestClock = .{};
    // Long enough for it to stay where it is for a good while.
    _ = machine.runFor(&clock, 60);
    for ([_]f32{ 0.034, 0.1, 3 }) |hiccup| {
        const steps: u32 = clock.steps;
        try expect(clock.stepsFor(hiccup) >= steps);
        try expect(machine.runFor(&clock, 1.5).steps_a_frame >= _f64(steps));
    }
}

test "FastestClock: fewer steps within two seconds when the machine gets slower, more again when it can" {
    var machine: Machine = .{ .step_ms = 0.5 };
    var clock: FastestClock = .{};
    _ = machine.runFor(&clock, 20);
    // A phone gets warm, and slows itself down.
    machine.step_ms = 1.5;
    _ = machine.runFor(&clock, 2);
    const warm: Machine.Seen = machine.runFor(&clock, 20);
    try expect(warm.steps_a_frame > 0.75 * machine.stepsThatFit());
    try expect(warm.frames_per_second > 59);
    // It has cooled down. The clock does not know, and finds out at its next trial.
    machine.step_ms = 0.5;
    _ = machine.runFor(&clock, 180);
    try expect(machine.runFor(&clock, 20).steps_a_frame > 0.75 * machine.stepsThatFit());
}

test "FastestClock: a machine that gets a little too slow for two steps gets one" {
    var machine: Machine = .{ .step_ms = 6.5 };
    var clock: FastestClock = .{};
    _ = machine.runFor(&clock, 60);
    try expectEqual(2, clock.steps);
    machine.step_ms = 8;
    _ = machine.runFor(&clock, 5);
    try expectEqual(1, clock.steps);
}

test "FastestClock: something else to simulate is searched for at once" {
    var machine: Machine = .{ .step_ms = 10 };
    var clock: FastestClock = .{ .most_steps = 24 };
    _ = machine.runFor(&clock, 120);
    try expectEqual(1, clock.steps);
    machine.step_ms = 0.1;
    clock.startOver();
    _ = machine.runFor(&clock, 5);
    try expectEqual(24, clock.steps);
}

test "FastestClock: it disturbs less and less" {
    var machine: Machine = .{ .step_ms = 1 };
    var clock: FastestClock = .{};
    _ = machine.runFor(&clock, 300);
    // Of the 18,000 frames of five minutes, a dozen are missed.
    try expect(machine.runFor(&clock, 300).frames_per_second > 59.95);
}
