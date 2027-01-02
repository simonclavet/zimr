//! tool_swing - A TOOL SWUNG BY ONE ARM OR TWO, by force and weight: the tool leads, and the body follows it
//!
//!     Tool       what is swung: its weight, where the hands hold it, where its edge is
//!     Settings   how strong the arms are, how far they swing, and what they forgive
//!     Meter      the bar on the screen that is the swing: where to press and to release, and how long all takes
//!     Blow       the timing: a press brings the tool down, and it goes up again when the finger leaves
//!     Figure     a body of seventeen joints, as whoever moves it has it at this moment
//!     Swing      the three together: the tool on its way, and the figure turned, bent and reaching to hold it
//!
//! ONE NUMBER IS THE SWING. A cursor runs along a bar, from the wood on the left to the top on the right (`Meter`), and
//! the tool is where the cursor is. The button brings it down, and its release lets it rise. Each side has a zone for
//! the next of the two, and whoever keeps to both strikes the hardest. What the blow is worth comes from force and
//! weight: at its best it has the speed that the work of the arms gives to what they move, v = sqrt(2 F s / m). What
//! it met takes it in, throws it back or lets it through, and it moves on from there.
//!
//! WHERE THE TOOL GOES. The arc ends where the edge meets the spot, and there the edge goes ahead (`Arc`). Back from
//! there everything turns in one plane: the arms about the shoulders, and the tool about the hands. Both do not turn
//! alike: up, the hands go first and the head of the tool trails; down, the arms go first and the head comes last and
//! fastest, as a whip does. The tool is a body on springs that draw it along that arc (`Held`), so it never jumps, and
//! what it meets goes through it into the hands.
//!
//! THE FIGURE COMES LAST. Whatever walks or stands there, its torso turns with the blow and leans as far as the arms
//! are too short, the knees give way for a low spot, and each arm is bent so that its hand lies on the handle
//! (`bendLimb`). So the same swing goes over any pose.
//!
//! COORDINATES: z up, metres. All places are seen from one point near the feet, chosen by the caller, who says how far
//! it has moved between two steps (`Wish.moved`).

const std = @import("std");
const zm = @import("zm");

const Quat = zm.Quat;
const Vec = zm.Vec;
const _f32 = zm._f32;
const atan2Rad = zm.atan2Rad;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const conjugate = zm.conjugate;
const cross = zm.cross;
const dot3 = zm.dot3;
const exp = zm.exp;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const fromTwoAxis = zm.fromTwoAxis;
const length3 = zm.length3;
const lerp = zm.lerp;
const normalize3 = zm.normalize3;
const pi = zm.pi;
const pow = zm.pow;
const qmul = zm.qmul;
const quat2Vel = zm.quat2Vel;
const quatFromAxisAngle = zm.quatFromAxisAngle;
const quatFromTo = zm.quatFromTo;
const quat_identity = zm.quat_identity;
const rotate = zm.rotate;
const slerp = zm.slerp;
const smoothStep01 = zm.smoothStep01;
const splat = zm.splat;
const sqrt = zm.sqrt;
const vec = zm.vec;
const vec_zero = zm.vec_zero;

const up: Vec = .{ 0.0, 0.0, 1.0, 0.0 };

/// WHAT IS SWUNG, along its own axes: x along the handle to the head, y where the edge looks.
pub const Tool = struct {
    weight_kg: f32,
    /// Where on the handle the strong hand holds it, along x, and the other hand if it takes both.
    grip_m: f32,
    other_grip_m: ?f32 = null,
    /// Where the hand holds it while nobody swings it.
    carried_grip_m: f32,
    /// The middle of its edge, or its point.
    edge: Vec,

    fn takesBoth(tool: *const Tool) bool {
        return tool.other_grip_m != null;
    }

    /// The middle between the hands, along x.
    fn middleGrip(tool: *const Tool) f32 {
        return if (tool.other_grip_m) |other_m| 0.5 * (tool.grip_m + other_m) else tool.grip_m;
    }
};

/// The button that swings, in one step.
pub const Finger = struct {
    is_pressed: bool = false,
    is_down: bool = false,
};

/// A blow as it meets its spot.
pub const Touch = struct {
    speed_mps: f32,
    /// Its speed beside the fastest that these arms can give this tool: 1 for whoever pressed at the best moment.
    speed_share: f32,
    /// What the tool brings along, in joules, and what the rhythm adds.
    energy_j: f32,
    /// It began at rest, and not with a press in the beat.
    is_first: bool = false,
};

/// What is there where the tool arrives.
pub const Met = union(enum) {
    /// Air, leaves, or what breaks with the blow: the tool goes on behind it with this share of its speed.
    lets_it_through: f32,
    /// Wood, earth: the edge goes in so far, in metres, and stays.
    takes_it_in: f32,
    /// Stone: the tool comes back with this share of its speed.
    throws_it_back: f32,
};

/// How well the finger did something.
pub const Verdict = enum {
    best,
    good,
    early,
    late,

    pub fn isInZone(verdict: Verdict) bool {
        return verdict == .best or verdict == .good;
    }
};

/// THE METER OF A SWING: one bar from the wood (0) to the top (1), and a cursor on it that is the tool.
///
///     0  [ release ]  . . . . . . . .  [ press ]  1
///            ^ the blade touches here
///
/// A held button brings the cursor to the left, and a released one lets it run to the right. Each side has a zone for
/// the next thing to do. Whoever misses it sees the cursor pass, slow down and stand at the end. Every time, place and
/// share of a swing is here.
pub const Meter = struct {
    /// The zone in which to release, and where in it the blade touches.
    release_from: f32 = 0.08,
    release_to: f32 = 0.34,
    touch_at: f32 = 0.28,
    /// The zone in which to press.
    press_from: f32 = 0.66,
    press_to: f32 = 0.90,
    /// What of each zone is its core, where nothing could be better. That of the press is in the middle, and that of
    /// the release begins at the touch.
    core_share: f32 = 0.40,
    /// Where a tool begins that was at rest.
    rests_at: f32 = 0.50,

    /// From the middle of the press zone down to the touch.
    fall_s: f32 = 0.34,
    /// The same for the first blow, which comes out of the hand at rest.
    first_fall_s: f32 = 0.42,
    /// In so much time the wood slows the cursor to a third of its speed.
    bites_s: f32 = 0.24,
    /// From the release to the middle of the press zone, wherever it began: the beat.
    rise_s: f32 = 0.70,
    /// So long it takes to wrench out a tool that was released too late.
    stuck_s: f32 = 0.25,

    /// The speed of a blow beside the best: pressed at the edge of the zone, outside of it, as the first one, and when
    /// the finger left right after the press.
    good_share: f32 = 0.85,
    missed_share: f32 = 0.75,
    first_share: f32 = 0.60,
    loose_share: f32 = 0.55,
    /// So much more energy for each step of the rhythm, and how many there are.
    rhythm_gain: f32 = 0.10,
    rhythm_most: f32 = 3.0,

    pub fn pressMiddle(meter: *const Meter) f32 {
        return 0.5 * (meter.press_from + meter.press_to);
    }

    /// From where to where a press is the best, and a release.
    pub fn pressCore(meter: *const Meter) [2]f32 {
        const half: f32 = 0.5 * meter.core_share * (meter.press_to - meter.press_from);
        return .{ meter.pressMiddle() - half, meter.pressMiddle() + half };
    }

    pub fn releaseCore(meter: *const Meter) [2]f32 {
        const wide: f32 = meter.core_share * (meter.release_to - meter.release_from);
        return .{ @max(meter.touch_at - wide, meter.release_from), meter.touch_at };
    }

    pub fn judgePress(meter: *const Meter, cursor: f32) Verdict {
        const core: [2]f32 = meter.pressCore();
        if (cursor < meter.press_from) {
            return .early;
        }
        if (cursor > meter.press_to) {
            return .late;
        }
        return if (cursor >= core[0] and cursor <= core[1]) .best else .good;
    }

    pub fn judgeRelease(meter: *const Meter, cursor: f32) Verdict {
        const core: [2]f32 = meter.releaseCore();
        if (cursor > meter.release_to) {
            return .early;
        }
        if (cursor < meter.release_from) {
            return .late;
        }
        return if (cursor >= core[0] and cursor <= core[1]) .best else .good;
    }

    /// The speed of a blow that is pressed with the cursor there, beside the best.
    pub fn pressShare(meter: *const Meter, cursor: f32) f32 {
        switch (meter.judgePress(cursor)) {
            .best => return 1.0,
            .late => return meter.missed_share,
            .early => {
                // The less the tool was raised the less room it has to gain speed.
                const room: f32 = @max(meter.press_from - meter.touch_at, 0.01);
                return meter.missed_share * sqrt(clamp01((cursor - meter.touch_at) / room));
            },
            .good => {
                const core: [2]f32 = meter.pressCore();
                const outside: f32 = @max(core[0] - cursor, cursor - core[1]);
                const rim: f32 = @max(core[0] - meter.press_from, 1.0e-4);
                return lerp(1.0, meter.good_share, clamp01(outside / rim));
            },
        }
    }

    /// How long the cursor falls from there to the touch. All falls have the same pull, as those of a stone have.
    fn fallSeconds(meter: *const Meter, cursor: f32, is_first: bool) f32 {
        if (is_first) {
            return @max(meter.first_fall_s, 0.05);
        }
        const whole: f32 = @max(meter.pressMiddle() - meter.touch_at, 0.01);
        return @max(meter.fall_s * sqrt(@max(cursor - meter.touch_at, 0.0) / whole), 0.02);
    }

    /// Where the cursor is so long after it left `from` upward: soon at an even pace, and slower behind the zone.
    fn risen(meter: *const Meter, from: f32, seconds: f32) f32 {
        // For this part of the time it gets faster.
        const starts: f32 = 0.25;
        const time: f32 = seconds / @max(meter.rise_s, 0.05);
        const pace: f32 = 1.0 / (1.0 - 0.5 * starts);
        const gone: f32 = if (time < starts) pace * time * time / (2.0 * starts) else pace * (time - 0.5 * starts);
        const even: f32 = from + (meter.pressMiddle() - from) * gone;
        const room: f32 = @max(1.0 - meter.press_to, 1.0e-3);
        const over: f32 = even - meter.press_to;
        return if (over <= 0.0) even else 1.0 - room * exp(-over / room);
    }
};

/// How strong the arms are and how a blow feels. Any of it may be changed while a tool is raised.
pub const Settings = struct {
    /// What one arm pulls with, and both together, in newtons.
    one_arm_n: f32 = 130.0,
    two_arms_n: f32 = 220.0,
    /// What of an arm goes along with the tool.
    arm_kg: f32 = 1.2,
    /// Over this way the arms pull in the best blow.
    best_way_m: f32 = 2.2,
    /// How far the tool can be raised, in best ways.
    widest: f32 = 1.45,
    /// Whoever holds it raised for so long lets it sink again.
    tires_s: f32 = 4.0,
    /// How stiffly the hands hold the tool to its arc while it rises and while it falls, in 1/s.
    rise_hold: f32 = 26.0,
    fall_hold: f32 = 70.0,
    /// How far the torso turns back for a blow from the side.
    torso_rad: f32 = 0.75,
    /// The times, places and shares of the bar.
    meter: Meter = .{},
};

/// What the finger should do now.
pub const Order = enum { none, hold, release, press };

/// THE TIMING OF A BLOW.
///
///     rests --press--> falls --touch--> stays --finger up--> rises --press--> falls
///                        |                                     ^ |
///                        +-- finger up: it still lands --------+ +--nobody presses--> rests
///
/// The cursor (`Meter`) says where it is, and `way` is the same for the arms (`Arc.Turned`).
pub const Blow = struct {
    pub const Stage = enum {
        /// It hangs in the hand.
        rests,
        /// It goes up by itself, and waits at the top.
        rises,
        /// It comes down.
        falls,
        /// It has met something, and is where that has left it.
        stays,
    };

    stage: Stage = .rests,
    /// Where the cursor of the meter is, and where it was when this stage began.
    cursor: f32 = 0.0,
    cursor_from: f32 = 0.0,
    /// For how long this stage goes on. Under 0 the tool is being wrenched out.
    stage_s: f32 = 0.0,
    /// How far the tool has to come to the spot: 1 is the middle of the press zone, 0 the touch. Under 0 it has gone
    /// through.
    way: f32 = 0.0,
    way_from: f32 = 0.0,
    /// How fast that grows, in 1/s.
    speed: f32 = 0.0,
    /// From where it was let fall.
    fell_from: f32 = 1.0,
    /// What the blow on its way will have of the best speed.
    fell_share: f32 = 1.0,
    is_first: bool = false,
    /// The finger has left before the touch.
    is_loose: bool = false,
    /// The edge is in wood or earth, which holds it.
    is_held_fast: bool = false,
    /// Steps of the rhythm, from 0 to `Meter.rhythm_most`.
    rhythm: f32 = 0.0,
    /// How the last press and the last release were, and where the cursor was then. Null before there was one.
    pressed: ?Verdict = null,
    pressed_at: f32 = 0.0,
    released: ?Verdict = null,
    released_at: f32 = 0.0,
    waited_s: f32 = 0.0,

    /// What the arms have to do with: the tool alone, what moves with it, and what they pull with.
    pub const Load = struct {
        tool_kg: f32,
        moved_kg: f32,
        pull_n: f32,

        pub fn of(tool: *const Tool, settings: *const Settings) Load {
            const arms: f32 = if (tool.takesBoth()) 2.0 else 1.0;
            return .{
                .tool_kg = tool.weight_kg,
                .moved_kg = tool.weight_kg + arms * settings.arm_kg,
                .pull_n = if (tool.takesBoth()) settings.two_arms_n else settings.one_arm_n,
            };
        }

        /// The speed at the touch after the best way: all the work goes into what moves.
        pub fn bestSpeed(load: Load, settings: *const Settings) f32 {
            return sqrt(2.0 * load.pull_n * settings.best_way_m / load.moved_kg);
        }
    };

    /// What the finger should do now. Nothing while the tool is on its way up: a word there would be obeyed too early.
    pub fn order(blow: *const Blow, meter: *const Meter) Order {
        return switch (blow.stage) {
            .rests => .none,
            .falls => if (blow.is_loose) .none else if (blow.cursor <= meter.release_to) .release else .hold,
            .stays => if (blow.is_loose) .none else .release,
            .rises => if (blow.cursor >= meter.press_from) .press else .none,
        };
    }

    /// Lets the tool sink back into the hand: whoever swings has gone away, or needs the hands.
    pub fn rest(blow: *Blow) void {
        blow.stage = .rests;
        blow.speed = 0.0;
        blow.rhythm = 0.0;
    }

    fn enter(blow: *Blow, stage: Stage) void {
        blow.stage = stage;
        blow.stage_s = 0.0;
        blow.cursor_from = blow.cursor;
        blow.way_from = blow.way;
    }

    fn press(blow: *Blow, settings: *const Settings) void {
        const meter: *const Meter = &settings.meter;
        if (blow.stage == .rests) {
            blow.* = .{ .cursor = meter.rests_at, .fell_share = meter.first_share, .is_first = true };
            blow.way = wayAt(blow.cursor, settings);
        } else {
            const verdict: Verdict = meter.judgePress(blow.cursor);
            const was_in_time: bool = if (blow.released) |last| last.isInZone() else false;
            const goes_on: bool = verdict.isInZone() and was_in_time;
            blow.rhythm = if (goes_on) @min(blow.rhythm + 1.0, meter.rhythm_most) else 0.0;
            blow.fell_share = meter.pressShare(blow.cursor);
            blow.pressed = verdict;
            blow.pressed_at = blow.cursor;
            blow.is_first = false;
        }
        blow.is_loose = false;
        blow.is_held_fast = false;
        // Pressed before the tool was out of the wood, it falls by hardly anything.
        blow.cursor = @max(blow.cursor, meter.touch_at + 0.01);
        blow.way = @max(blow.way, 0.02);
        blow.fell_from = blow.way;
        blow.speed = 0.0;
        blow.enter(.falls);
    }

    fn release(blow: *Blow, settings: *const Settings) void {
        const meter: *const Meter = &settings.meter;
        const verdict: Verdict = meter.judgeRelease(blow.cursor);
        blow.released = verdict;
        blow.released_at = blow.cursor;
        if (!verdict.isInZone()) {
            blow.rhythm = 0.0;
        }
        if (blow.stage == .falls) {
            // What has begun to fall lands. The arms have pulled it only for a part of the way.
            blow.is_loose = true;
            if (verdict == .early) {
                const pulled: f32 = blow.stage_s / meter.fallSeconds(blow.cursor_from, blow.is_first);
                blow.fell_share *= lerp(meter.loose_share, 1.0, clamp01(pulled));
            }
        } else {
            blow.goUp(if (verdict == .late and blow.is_held_fast) meter.stuck_s else 0.0);
        }
    }

    fn goUp(blow: *Blow, stuck_s: f32) void {
        blow.enter(.rises);
        blow.stage_s = -stuck_s;
        blow.waited_s = 0.0;
    }

    /// How far the tool is raised with the cursor there.
    fn wayAt(cursor: f32, settings: *const Settings) f32 {
        const meter: *const Meter = &settings.meter;
        const middle: f32 = meter.pressMiddle();
        return if (cursor <= middle)
            @max(cursor - meter.touch_at, 0.0) / @max(middle - meter.touch_at, 0.01)
        else
            lerp(1.0, settings.widest, clamp01((cursor - middle) / @max(1.0 - middle, 0.01)));
    }

    /// Goes through `seconds`, and says how the tool met its spot in the step in which it did.
    pub fn step(
        blow: *Blow,
        finger: Finger,
        load: Load,
        settings: *const Settings,
        seconds: f32,
    ) ?Touch {
        const meter: *const Meter = &settings.meter;
        switch (blow.stage) {
            .rests, .rises => if (finger.is_pressed) {
                blow.press(settings);
            },
            .falls, .stays => if (!finger.is_down and !blow.is_loose) {
                blow.release(settings);
            },
        }

        const longest_s: f32 = 1.0 / 240.0;
        const count: u32 = @ceil(@max(seconds, 0.0) / longest_s);
        const part_s: f32 = if (count > 0) seconds / _f32(count) else 0.0;
        for (0..count) |_| {
            blow.stage_s += part_s;
            const way_was: f32 = blow.way;
            switch (blow.stage) {
                .rests => return null,
                .rises => {
                    blow.cursor = meter.risen(blow.cursor_from, @max(blow.stage_s, 0.0));
                    const middle: f32 = meter.pressMiddle();
                    const gone: f32 = (blow.cursor - blow.cursor_from) / @max(middle - blow.cursor_from, 0.01);
                    blow.way = if (blow.cursor <= middle)
                        lerp(blow.way_from, 1.0, clamp01(gone))
                    else
                        wayAt(blow.cursor, settings);
                    blow.speed = (blow.way - way_was) / part_s;
                    if (blow.cursor > 0.99) {
                        blow.waited_s += part_s;
                        if (blow.waited_s > settings.tires_s) {
                            blow.rest();
                        }
                    }
                },
                .falls => {
                    const time: f32 = blow.stage_s / meter.fallSeconds(blow.cursor_from, blow.is_first);
                    const left: f32 = 1.0 - @min(time * time, 1.0);
                    blow.cursor = lerp(meter.touch_at, blow.cursor_from, left);
                    blow.way = blow.fell_from * left;
                    blow.speed = (blow.way - way_was) / part_s;
                    if (time >= 1.0) {
                        blow.enter(.stays);
                        blow.speed = 0.0;
                        const speed_mps: f32 = blow.fell_share * load.bestSpeed(settings);
                        const more: f32 = 1.0 + meter.rhythm_gain * blow.rhythm;
                        // Whoever hears of the touch says what was there before it goes on.
                        return .{
                            .speed_mps = speed_mps,
                            .speed_share = blow.fell_share,
                            .energy_j = 0.5 * load.tool_kg * speed_mps * speed_mps * more,
                            .is_first = blow.is_first,
                        };
                    }
                },
                .stays => {
                    blow.cursor = blow.cursor_from * exp(-blow.stage_s / @max(meter.bites_s, 0.01));
                    // What went through or was thrown back slows down in the hands.
                    const slows: f32 = 0.5 * load.pull_n / (load.moved_kg * settings.best_way_m);
                    const loses: f32 = slows * part_s;
                    blow.speed = if (blow.speed > 0.0) @max(blow.speed - loses, 0.0) else @min(blow.speed + loses, 0.0);
                    blow.way += blow.speed * part_s;
                    if (blow.way < -through_most) {
                        blow.way = -through_most;
                        blow.speed = 0.0;
                    }
                    if (blow.is_loose) {
                        blow.goUp(0.0);
                    }
                },
            }
        }
        return null;
    }

    /// No arm swings on for longer than this behind the spot, in best ways.
    const through_most: f32 = 0.40;

    /// What the tool found where it arrived. Asked for right after `step` has told of the touch.
    pub fn meet(
        blow: *Blow,
        met: Met,
        touch: Touch,
        settings: *const Settings,
    ) void {
        const came_with: f32 = touch.speed_mps / settings.best_way_m;
        blow.is_held_fast = met == .takes_it_in;
        blow.speed = switch (met) {
            .lets_it_through => |share| -share * came_with,
            .takes_it_in => 0.0,
            .throws_it_back => |share| share * came_with,
        };
    }
};

/// A place, and how what is there is turned.
pub const Joint = struct {
    place: Vec = vec_zero,
    turn: Quat = quat_identity,

    fn between(from: Joint, to: Joint, along: f32) Joint {
        return .{ .place = lerp(from.place, to.place, along), .turn = slerp(from.turn, to.turn, along) };
    }

    /// Where a point of it is.
    fn at(joint: Joint, point: Vec) Vec {
        return joint.place + rotate(joint.turn, point);
    }
};

/// BENDS AN ARM OR A LEG so that its last joint comes to `goal`, its middle one on the side of `toward`. Its two bones
/// and the way to the goal are the sides of a triangle, and that has only one shape. Where the goal is too far the
/// limb is straight and its end falls short of it.
pub fn bendLimb(limb: *[3]Joint, goal: Vec, toward: Vec) void {
    const upper: Vec = limb[1].place - limb[0].place;
    const lower: Vec = limb[2].place - limb[1].place;
    const upper_m: f32 = length3(upper);
    const lower_m: f32 = length3(lower);
    const to_goal: Vec = goal - limb[0].place;
    const goal_m: f32 = @max(length3(to_goal), 1.0e-4);
    const ahead: Vec = to_goal / splat(goal_m);
    const reach_m: f32 = clamp(goal_m, @abs(upper_m - lower_m) + 1.0e-3, upper_m + lower_m - 1.0e-3);
    const along_m: f32 = (upper_m * upper_m - lower_m * lower_m + reach_m * reach_m) / (2.0 * reach_m);
    const aside_m: f32 = sqrt(@max(upper_m * upper_m - along_m * along_m, 0.0));
    const to_side: Vec = toward - limb[0].place;
    var aside: Vec = to_side - ahead * splat(dot3(to_side, ahead));
    if (length3(aside) < 1.0e-4) {
        aside = upper - ahead * splat(dot3(upper, ahead)) + up * splat(-1.0e-3);
    }
    limb[1].place = limb[0].place + ahead * splat(along_m) + normalize3(aside) * splat(aside_m);
    limb[2].place = limb[0].place + ahead * splat(reach_m);
    const upper_turns: Quat = quatFromTo(normalize3(upper), normalize3(limb[1].place - limb[0].place));
    const lower_turns: Quat = quatFromTo(normalize3(lower), normalize3(limb[2].place - limb[1].place));
    limb[0].turn = qmul(upper_turns, limb[0].turn);
    limb[1].turn = qmul(lower_turns, limb[1].turn);
    limb[2].turn = qmul(lower_turns, limb[2].turn);
}

/// A BODY AT ONE MOMENT. Of each pair the left one is first. An arm is its shoulder, its elbow and its wrist, a leg
/// its hip, its knee and its heel. The y of a joint in an arm looks along the bone that begins there.
pub const Figure = struct {
    pelvis: Joint = .{},
    spine: Joint = .{},
    chest: Joint = .{},
    neck: Joint = .{},
    head: Joint = .{},
    arms: [2][3]Joint = @splat(@splat(.{})),
    legs: [2][3]Joint = @splat(@splat(.{})),

    const strong: usize = 1;
    /// From the wrist to the middle of a closed hand.
    const palm_m: f32 = 0.06;

    fn armLength(arm: *const [3]Joint) f32 {
        return length3(arm[1].place - arm[0].place) + length3(arm[2].place - arm[1].place) + palm_m;
    }

    fn shouldersMiddle(figure: *const Figure) Vec {
        return splat(0.5) * (figure.arms[0][0].place + figure.arms[1][0].place);
    }

    fn turnAbout(joint: *Joint, center: Vec, turn: Quat, moved: Vec) void {
        joint.place = center + moved + rotate(turn, joint.place - center);
        joint.turn = qmul(turn, joint.turn);
    }

    /// Turns the torso by `turn`, the pelvis by a part of it and the chest by all of it, and lets the pelvis sink by
    /// `sinks_m` meanwhile. The heels stay where they are, and the eyes look on as they did.
    fn bendTorso(figure: *Figure, turn: Quat, sinks_m: f32) void {
        const of_pelvis: Quat = slerp(quat_identity, turn, 0.35);
        const of_spine: Quat = slerp(quat_identity, turn, 0.70);
        const pelvis_was: Vec = figure.pelvis.place;
        const spine_was: Vec = figure.spine.place;
        const chest_was: Vec = figure.chest.place;
        const neck_was: Vec = figure.neck.place;
        const sunk: Vec = up * splat(-sinks_m);

        figure.pelvis.place = pelvis_was + sunk;
        figure.pelvis.turn = qmul(of_pelvis, figure.pelvis.turn);
        figure.spine.place = figure.pelvis.place + rotate(of_pelvis, spine_was - pelvis_was);
        figure.spine.turn = qmul(of_spine, figure.spine.turn);
        figure.chest.place = figure.spine.place + rotate(of_spine, chest_was - spine_was);
        figure.chest.turn = qmul(turn, figure.chest.turn);
        const chest_moved: Vec = figure.chest.place - chest_was;
        turnAbout(&figure.neck, chest_was, turn, chest_moved);
        const head_from_neck: Vec = figure.head.place - neck_was;
        figure.head.place = figure.neck.place + rotate(turn, head_from_neck);
        figure.head.turn = qmul(slerp(quat_identity, turn, 0.35), figure.head.turn);
        for (&figure.arms) |*arm| {
            for (arm) |*joint| {
                turnAbout(joint, chest_was, turn, chest_moved);
            }
        }
        for (&figure.legs) |*leg| {
            const knee_was: Vec = leg[1].place;
            const heel: Joint = leg[2];
            const hip: Vec = figure.pelvis.place + rotate(of_pelvis, leg[0].place - pelvis_was);
            const hip_moved: Vec = hip - leg[0].place;
            for (leg) |*joint| {
                joint.place += hip_moved;
            }
            bendLimb(leg, heel.place, knee_was + (knee_was - splat(0.5) * (hip + heel.place)));
            leg[2].turn = heel.turn;
        }
    }
};

/// Where a blow is to land.
pub const Spot = struct {
    place: Vec,
    /// Out of the surface there, of length 1, or zero in the open air.
    out: Vec = vec_zero,
};

/// THE ARC OF A BLOW: how the tool touches the spot, and what everything turns about on its way back from there.
pub const Arc = struct {
    /// The tool at the touch.
    touches: Joint,
    /// Against a turn about this axis the tool is raised, and with it it comes down, its edge ahead.
    axis: Vec,
    /// What the hands turn about, and where they are at the touch, seen from there.
    shoulders: Vec,
    hands: Vec,
    /// How far the arms and the tool are turned back at the best moment.
    arms_rad: f32,
    tool_rad: f32,
    /// 0 for a blow from the side, 1 for one from above.
    from_above: f32,
    /// How much nearer whoever swings has to go so that a little leaning brings the hands there, in metres.
    too_far_m: f32,

    /// Which way a blow goes is not asked of whoever aims: a wall is struck from the right side and from above at once,
    /// the lower the more from above; the ground from above; and what hangs overhead from below.
    fn biteOf(spot: Spot, ahead: Vec, right: Vec, shoulders: Vec) Vec {
        if (spot.out[2] > 0.5) {
            return normalize3(up * splat(-0.72) - ahead * splat(0.62) - right * splat(0.10));
        }
        if (spot.out[2] < -0.5) {
            return normalize3(up * splat(0.80) + ahead * splat(0.25) - right * splat(0.35));
        }
        const into: Vec = normalize3(ahead * splat(0.6) - vec(spot.out[0], spot.out[1], 0.0));
        const higher_m: f32 = spot.place[2] - shoulders[2];
        const rises: f32 = clamp(0.7 * higher_m - 0.45, -0.85, 0.25);
        return normalize3(into * splat(0.66) - right * splat(0.42) + up * splat(rises));
    }

    /// How far `now` has to turn against `axis` to look as much as it can as `wanted` does.
    fn turnBack(axis: Vec, now: Vec, wanted: Vec) f32 {
        const from: Vec = wanted - axis * splat(dot3(wanted, axis));
        const to: Vec = now - axis * splat(dot3(now, axis));
        const turn_rad: f32 = atan2Rad(dot3(cross(from, to), axis), dot3(from, to));
        return if (turn_rad < -0.5 * pi) turn_rad + 2.0 * pi else turn_rad;
    }

    pub fn of(figure: *const Figure, facing: Vec, spot: Spot, tool: *const Tool) Arc {
        const ahead: Vec = facing;
        const right: Vec = cross(ahead, up);
        const shoulders: Vec = if (tool.takesBoth())
            figure.shouldersMiddle()
        else
            figure.arms[Figure.strong][0].place;
        const bites: Vec = biteOf(spot, ahead, right, shoulders);
        const from_above: f32 = if (spot.out[2] > 0.5) 1.0 else 0.0;

        // The handle comes from where the hands like to be, and square to the way of the edge.
        const hands_like: Vec = shoulders + ahead * splat(0.33) - up * splat(0.12);
        const to_spot: Vec = spot.place - hands_like + ahead * splat(0.20) + right * splat(0.12);
        const across: Vec = to_spot - bites * splat(dot3(to_spot, bites));
        const along: Vec = if (length3(across) > 0.05) normalize3(across) else normalize3(cross(bites, right));
        const axis: Vec = cross(along, bites);
        const turn: Quat = fromTwoAxis(.{ along[0], along[1], along[2], bites[0], bites[1], bites[2] });
        const touches: Joint = .{ .place = spot.place - rotate(turn, tool.edge), .turn = turn };
        const hands: Vec = touches.at(vec(tool.middleGrip(), 0.0, 0.0)) - shoulders;

        // Raised, the hands are over the right shoulder, or over the head, and the tool looks up and back.
        const hands_from_side: Vec = normalize3(right * splat(0.75) + up * splat(0.65) - ahead * splat(0.05));
        const hands_from_above: Vec = normalize3(up + right * splat(0.10) + ahead * splat(0.10));
        const tool_from_side: Vec = normalize3(right * splat(0.30) - ahead * splat(0.60) + up * splat(0.70));
        const tool_from_above: Vec = normalize3(up * splat(0.55) - ahead * splat(0.75) + right * splat(0.05));
        const hands_raised: Vec = lerp(hands_from_side, hands_from_above, from_above);
        const tool_raised: Vec = lerp(tool_from_side, tool_from_above, from_above);

        // Nearer by the level is all that legs can do. For what lies low the knees and the back bring the shoulders
        // down as well, and what hangs too high is no nearer from right under it.
        const reach_m: f32 = Figure.armLength(&figure.arms[Figure.strong]) + leans_m;
        const level_m: f32 = dot3(hands, ahead);
        const sideways_m: f32 = dot3(hands, right);
        const upright_m: f32 = if (hands[2] < 0.0) @min(hands[2] + bows_m, 0.0) else hands[2];
        const left_over: f32 = reach_m * reach_m - sideways_m * sideways_m - upright_m * upright_m;
        const level_reach_m: f32 = sqrt(@max(left_over, 0.0));
        return .{
            .touches = touches,
            .axis = axis,
            .shoulders = shoulders,
            .hands = hands,
            .arms_rad = clamp(turnBack(axis, hands, hands_raised), 0.7, 2.8),
            .tool_rad = clamp(turnBack(axis, along, tool_raised), 1.3, 3.0),
            .from_above = from_above,
            .too_far_m = @max(level_m - level_reach_m, 0.0),
        };
    }

    /// So much of the way to the spot the back gives without looking bent.
    const leans_m: f32 = 0.16;
    /// So much lower the hands get when knees and back are bent.
    const bows_m: f32 = 0.62;

    /// How much of its turn back each part has made: the arms, the tool and the torso. 0 is the touch, 1 the best
    /// moment.
    pub const Turned = struct {
        arms: f32,
        tool: f32,
        torso: f32,

        /// On the way up the hands go first, and the head of the tool hangs behind them.
        fn rising(way: f32) Turned {
            const low: f32 = clamp01(way);
            const beyond: f32 = @max(way - 1.0, 0.0);
            const arms: f32 = 1.0 - pow(1.0 - low, @as(f32, 1.6)) + 0.30 * beyond;
            return .{ .arms = arms, .tool = pow(low, @as(f32, 1.25)) + 0.80 * beyond, .torso = arms };
        }

        /// On the way down the torso goes first, then the arms, and the tool comes last and the fastest.
        fn falling(way: f32, fell_from: f32) Turned {
            const top: Turned = rising(fell_from);
            const left: f32 = clamp01(way / fell_from);
            return .{
                .arms = top.arms * pow(left, @as(f32, 1.5)),
                .tool = top.tool * (1.0 - pow(1.0 - left, @as(f32, 1.6))),
                .torso = top.torso * pow(left, @as(f32, 2.0)),
            };
        }

        /// Behind the spot the tool swings out, and draws the arms along.
        fn through(way: f32) Turned {
            const gone: f32 = clamp01(-way / Blow.through_most);
            return .{ .arms = -0.35 * gone * gone, .tool = -0.55 * gone * (2.0 - gone), .torso = -0.5 * gone };
        }

        fn of(blow: *const Blow) Turned {
            if (blow.way < 0.0) {
                return through(blow.way);
            }
            return switch (blow.stage) {
                .falls => falling(blow.way, blow.fell_from),
                .rests, .rises, .stays => rising(blow.way),
            };
        }
    };

    /// Where the tool is on the arc.
    fn toolAt(arc: *const Arc, turned: Turned, tool: *const Tool) Joint {
        const raised_m: f32 = if (tool.takesBoth()) 0.36 else 0.42;
        const hands_m: f32 = length3(arc.hands);
        const drawn_in: f32 = lerp(1.0, raised_m / @max(hands_m, 0.05), smoothStep01(clamp01(turned.arms)));
        const arms_turn: Quat = quatFromAxisAngle(arc.axis, -turned.arms * arc.arms_rad);
        const tool_turn: Quat = quatFromAxisAngle(arc.axis, -turned.tool * arc.tool_rad);
        const hands: Vec = arc.shoulders + rotate(arms_turn, arc.hands) * splat(drawn_in);
        const turn: Quat = qmul(tool_turn, arc.touches.turn);
        return .{ .place = hands - rotate(turn, vec(tool.middleGrip(), 0.0, 0.0)), .turn = turn };
    }
};

/// THE TOOL IN THE HANDS: a body that springs draw along with a goal. It starts and stops as something that has weight
/// does, and trembles when it is thrown back.
const Held = struct {
    at: Joint = .{},
    velocity: Vec = vec_zero,
    spin: Vec = vec_zero,

    /// Draws it from where the goal was to where it is, `seconds` later. `hold` is how stiffly, in 1/s, and `calm` how
    /// soon it comes to rest: 1 without swinging over.
    fn draw(
        held: *Held,
        goal_was: Joint,
        goal: Joint,
        hold: f32,
        calm: f32,
        seconds: f32,
    ) void {
        if (seconds <= 0.0) {
            return;
        }
        const goal_velocity: Vec = (goal.place - goal_was.place) / splat(seconds);
        const goal_spin: Vec = quat2Vel(qmul(goal.turn, conjugate(goal_was.turn))) / splat(seconds);
        const longest_s: f32 = 1.0 / 480.0;
        const count: u32 = @ceil(seconds / longest_s);
        const part_s: f32 = seconds / _f32(count);
        for (0..count) |index| {
            const now: Joint = .between(goal_was, goal, _f32(index + 1) / _f32(count));
            const slows: Vec = splat(2.0 * calm * hold);
            const pull: Vec = splat(hold * hold);
            const off: Vec = now.place - held.at.place;
            held.velocity += (pull * off + slows * (goal_velocity - held.velocity)) * splat(part_s);
            held.at.place += held.velocity * splat(part_s);
            const turned_off: Vec = quat2Vel(qmul(now.turn, conjugate(held.at.turn)));
            held.spin += (pull * turned_off + slows * (goal_spin - held.spin)) * splat(part_s);
            const spin_rps: f32 = length3(held.spin);
            if (spin_rps > 1.0e-6) {
                const turns: Quat = quatFromAxisAngle(held.spin, spin_rps * part_s);
                held.at.turn = zm.normalizeQuat(qmul(turns, held.at.turn));
            }
        }
    }
};

/// What a step of a swing is told.
pub const Wish = struct {
    finger: Finger = .{},
    tool: *const Tool,
    /// The body as it stands or walks without a swing.
    figure: *const Figure,
    /// Where it faces: level, of length 1.
    facing: Vec,
    spot: Spot,
    /// Where the tool is while it hangs in the hand.
    carried: Joint,
    /// How far the point has gone from which all places are seen, since the last step.
    moved: Vec = vec_zero,
};

/// What a step of a swing brings.
pub const News = struct {
    /// The tool goes up, from the hand or anew after a blow.
    is_raised: bool = false,
    is_let_fall: bool = false,
    /// It has met its spot. Whoever hears it says what was there (`Swing.meet`).
    touched: ?Touch = null,
    /// How well the finger pressed or released in this step. The first press of all is not judged.
    pressed: ?Verdict = null,
    released: ?Verdict = null,
};

/// A TOOL IN SOMEBODY's HANDS, from step to step.
pub const Swing = struct {
    blow: Blow = .{},
    settings: Settings = .{},
    /// How far the tool has left the pose in which it is carried: 0 there, 1 on its arc.
    taken_up: f32 = 0.0,
    held: Held = .{},
    goal: Joint = .{},
    arc: Arc = undefined,
    /// The spot, and the way out of it, as they are drawn after what is aimed at.
    spot: Spot = .{ .place = vec_zero },
    /// How far the torso has turned back, in `Arc.Turned.torso`.
    torso: f32 = 0.0,
    /// What a blow leaves in the body: a turn that dies away.
    jolt: Vec = vec_zero,
    jolt_speed: Vec = vec_zero,
    /// How deep the edge is in what took it in.
    sunk_m: f32 = 0.0,

    /// Whether the arms have to do with it now. While they have not, the tool hangs in the hand and the figure is as
    /// it was.
    pub fn isAtWork(swing: *const Swing) bool {
        return swing.blow.stage != .rests or swing.taken_up > 0.0;
    }

    /// Whether it is up, or on its way there or down.
    pub fn isArmed(swing: *const Swing) bool {
        return swing.blow.stage != .rests;
    }

    /// Lets the tool sink back into the hand.
    pub fn rest(swing: *Swing) void {
        swing.blow.rest();
    }

    pub fn step(swing: *Swing, wish: *const Wish, seconds: f32) News {
        const settings: *const Settings = &swing.settings;
        const load: Blow.Load = .of(wish.tool, settings);
        const was_at_work: bool = swing.isAtWork();
        const stage_was: Blow.Stage = swing.blow.stage;
        const was_loose: bool = swing.blow.is_loose;
        const touched: ?Touch = swing.blow.step(wish.finger, load, settings, seconds);
        const stage: Blow.Stage = swing.blow.stage;
        if (!swing.isAtWork()) {
            swing.sunk_m = 0.0;
            return .{};
        }

        // The spot is drawn after the aim, so that nothing jumps from one side of an edge to the other. An edge that
        // is in the wood stays where it is, wherever the eyes go, and leaves it on the way that it came.
        const is_free: f32 = switch (stage) {
            .rests, .falls => 1.0,
            .rises => clamp01(swing.blow.way / 0.3),
            .stays => 0.0,
        };
        const follows: f32 = if (was_at_work) 1.0 - exp(-is_free * seconds / 0.06) else 1.0;
        swing.spot.place = lerp(swing.spot.place - wish.moved, wish.spot.place, follows);
        const out: Vec = lerp(swing.spot.out, wish.spot.out, follows);
        swing.spot.out = out;
        swing.arc = .of(wish.figure, wish.facing, swing.spot, wish.tool);

        const lifts_s: f32 = if (stage == .rests) 0.35 else 0.26;
        const toward: f32 = if (stage == .rests) -1.0 else 1.0;
        swing.taken_up = clamp01(swing.taken_up + toward * seconds / lifts_s);

        const turned: Arc.Turned = .of(&swing.blow);
        var goal: Joint = swing.arc.toolAt(turned, wish.tool);
        if (stage == .stays) {
            goal.place += rotate(swing.arc.touches.turn, vec(0.0, swing.sunk_m, 0.0));
        }
        goal = .between(wish.carried, goal, smoothStep01(swing.taken_up));
        if (!was_at_work) {
            swing.held = .{ .at = wish.carried };
            swing.goal = wish.carried;
        }
        const goal_was: Joint = .{ .place = swing.goal.place - wish.moved, .turn = swing.goal.turn };
        swing.held.at.place -= wish.moved;
        const hold: f32 = if (stage == .falls or stage == .stays) settings.fall_hold else settings.rise_hold;
        swing.held.draw(goal_was, goal, hold, if (stage == .stays) 0.45 else 0.9, seconds);
        swing.goal = goal;

        swing.torso += (turned.torso - swing.torso) * (1.0 - exp(-seconds / 0.05));
        const jolt_hold: f32 = 16.0;
        const parts: u32 = 4;
        const part_s: f32 = seconds / _f32(parts);
        for (0..parts) |_| {
            const pull: Vec = splat(-jolt_hold * jolt_hold) * swing.jolt;
            swing.jolt_speed += (pull - splat(0.7 * jolt_hold) * swing.jolt_speed) * splat(part_s);
            swing.jolt += swing.jolt_speed * splat(part_s);
        }
        const is_raised: bool = stage == .rises and stage_was != .rises;
        const is_let_fall: bool = (stage == .falls or touched != null) and (stage_was == .rises or stage_was == .rests);
        const has_released: bool = !was_loose and (swing.blow.is_loose or (is_raised and stage_was == .stays));
        return .{
            .is_raised = is_raised,
            .is_let_fall = is_let_fall,
            .touched = touched,
            .pressed = if (is_let_fall and stage_was == .rises) swing.blow.pressed else null,
            .released = if (has_released) swing.blow.released else null,
        };
    }

    /// What the tool found where it arrived, told right after the step that brought the touch.
    pub fn meet(swing: *Swing, met: Met, touch: Touch) void {
        swing.blow.meet(met, touch, &swing.settings);
        const axis: Vec = swing.arc.axis;
        const hardness: f32 = touch.speed_share;
        switch (met) {
            .lets_it_through => |share| {
                swing.sunk_m = 0.0;
                swing.jolt_speed += axis * splat(-0.9 * hardness * (1.0 - share));
            },
            .takes_it_in => |deep_m| {
                swing.sunk_m = deep_m;
                swing.held.velocity *= splat(0.12);
                swing.held.spin *= splat(-0.10);
                swing.jolt_speed += axis * splat(-0.9 * hardness);
            },
            .throws_it_back => |share| {
                swing.sunk_m = 0.0;
                swing.held.velocity *= splat(-share);
                swing.held.spin *= splat(-1.4 * share);
                swing.jolt_speed += axis * splat(-2.4 * hardness);
            },
        }
    }

    /// Where the tool is now.
    pub fn toolNow(swing: *const Swing) Joint {
        return swing.held.at;
    }

    /// How fast the tool comes down, in metres a second. Below 0 while it goes up.
    pub fn speed(swing: *const Swing) f32 {
        return -swing.blow.speed * swing.settings.best_way_m;
    }

    /// Bends `figure` to the tool: the torso with the blow, the knees and the back as far as the arms are too short,
    /// and the arms so that the hands lie on the handle. Returns where the tool is then. That is where it wants to be,
    /// unless no bending brings the hands so far: a hand never lets go of its handle, so the tool falls short.
    pub fn bend(
        swing: *const Swing,
        figure: *Figure,
        facing: Vec,
        tool: *const Tool,
    ) Joint {
        const taken: f32 = smoothStep01(swing.taken_up);
        const right: Vec = cross(facing, up);
        const from_above: f32 = swing.arc.from_above;
        const raised: f32 = @max(swing.torso, 0.0);
        const gone: f32 = @max(-swing.torso, 0.0);
        var at: Joint = swing.held.at;

        const yaw_raised: f32 = -lerp(swing.settings.torso_rad, 0.15, from_above);
        const yaw_touch: f32 = lerp(@as(f32, 0.22), 0.05, from_above);
        const pitch_raised: f32 = -lerp(@as(f32, 0.08), 0.22, from_above);
        const yaw: f32 = taken * (lerp(yaw_touch, yaw_raised, raised) + 0.5 * gone);
        const pitch: f32 = taken * pitch_raised * raised;
        var turn: Quat = qmul(quatFromAxisAngle(up, yaw), quatFromAxisAngle(right, -pitch));
        const jolt_rad: f32 = length3(swing.jolt);
        if (jolt_rad > 1.0e-5) {
            turn = qmul(quatFromAxisAngle(swing.jolt, jolt_rad), turn);
        }

        const grip: Vec = vec(lerp(tool.carried_grip_m, tool.grip_m, taken), 0.0, 0.0);
        const other_grip: ?Vec = if (tool.other_grip_m) |other_m| vec(other_m, 0.0, 0.0) else null;
        const straight: Figure = figure.*;
        const arm_m: f32 = 0.97 * Figure.armLength(&straight.arms[Figure.strong]);

        // The knees give way for what lies low.
        const low_m: f32 = straight.pelvis.place[2] - at.at(grip)[2];
        const sinks_m: f32 = taken * clamp(0.70 * low_m, 0.0, 0.36) * (1.0 - clamp01(raised));
        figure.bendTorso(turn, sinks_m);
        // The back leans toward the hands as far as an arm is too short, a little more each time that it is looked at,
        // and no farther than until it points at them.
        const lever: Vec = figure.shouldersMiddle() - figure.pelvis.place;
        const to_hands: Vec = at.at(grip) - figure.pelvis.place;
        const leans_about: Vec = cross(lever, to_hands);
        const most_rad: f32 = @min(atan2Rad(length3(leans_about), dot3(lever, to_hands)), 1.25);
        var leans_rad: f32 = 0.0;
        while (length3(leans_about) > 1.0e-3 and leans_rad < most_rad) {
            const short_m: f32 = @max(
                length3(at.at(grip) - figure.arms[Figure.strong][0].place) - arm_m,
                if (other_grip) |other| taken * (length3(at.at(other) - figure.arms[0][0].place) - arm_m) else 0.0,
            );
            if (short_m < 0.004) {
                break;
            }
            leans_rad = @min(leans_rad + 1.2 * short_m / @max(length3(lever), 0.1) + 0.01, most_rad);
            figure.* = straight;
            figure.bendTorso(qmul(quatFromAxisAngle(leans_about, leans_rad), turn), sinks_m);
        }
        // What is still missing the tool gives, for either hand.
        for ([_]usize{ Figure.strong, 0 }) |side| {
            const held_at: Vec = at.at(if (side == Figure.strong) grip else other_grip orelse continue);
            const from_shoulder: Vec = held_at - figure.arms[side][0].place;
            const away_m: f32 = length3(from_shoulder);
            const weight: f32 = if (side == Figure.strong) 1.0 else taken;
            if (away_m > arm_m) {
                at.place -= from_shoulder * splat(weight * (away_m - arm_m) / away_m);
            }
        }

        const chest_right: Vec = rotate(turn, right);
        const chest_ahead: Vec = rotate(turn, facing);
        const strong: *[3]Joint = &figure.arms[Figure.strong];
        const strong_elbow: Vec = strong[0].place + chest_right * splat(0.5) - up * splat(0.45) -
            chest_ahead * splat(0.10);
        holdWith(strong, at, at.at(grip), strong_elbow, taken);
        const other: *[3]Joint = &figure.arms[0];
        const other_elbow: Vec = other[0].place - chest_right * splat(0.40) - up * splat(0.50);
        if (other_grip) |place| {
            holdWith(other, at, lerp(other[2].place, at.at(place), taken), other_elbow, taken);
        } else {
            // The free arm keeps the balance: ahead while the tool is back, and back as it comes.
            const balance: Vec = other[0].place - chest_right * splat(0.20) - up * splat(0.16) +
                chest_ahead * splat(0.10 + 0.26 * clamp01(raised));
            bendLimb(other, lerp(other[2].place, balance, 0.7 * taken), other_elbow);
        }
        return at;
    }

    /// Brings the hand of `arm` to `grip` on the handle of the tool at `at`. The fist goes on along the forearm.
    fn holdWith(
        arm: *[3]Joint,
        at: Joint,
        grip: Vec,
        elbow_toward: Vec,
        taken: f32,
    ) void {
        const was: [3]Joint = arm.*;
        bendLimb(arm, grip, elbow_toward);
        const along: Vec = normalize3(grip - arm[1].place);
        const wrist: Vec = grip - along * splat(Figure.palm_m * taken);
        arm.* = was;
        bendLimb(arm, wrist, elbow_toward);
        const handle: Vec = rotate(at.turn, vec(1.0, 0.0, 0.0));
        const fist: Quat = fromTwoAxis(.{ along[0], along[1], along[2], handle[0], handle[1], handle[2] });
        // Of the fist x is known, and y is to look along it.
        const along_y: Quat = qmul(fist, quatFromAxisAngle(vec(0.0, 0.0, 1.0), -0.5 * pi));
        arm[2].turn = slerp(arm[2].turn, along_y, taken);
    }
};

// ---- Tests ----

/// Somebody 1.7 m tall who stands and looks along y, the arms hanging.
const somebody: Figure = .{
    .pelvis = .{ .place = .{ 0.0, 0.0, 0.93, 0.0 } },
    .spine = .{ .place = .{ 0.0, 0.0, 1.05, 0.0 } },
    .chest = .{ .place = .{ 0.0, -0.01, 1.22, 0.0 } },
    .neck = .{ .place = .{ 0.0, -0.01, 1.46, 0.0 } },
    .head = .{ .place = .{ 0.0, 0.02, 1.56, 0.0 } },
    .arms = .{
        .{
            .{ .place = .{ -0.18, -0.01, 1.42, 0.0 } },
            .{ .place = .{ -0.23, -0.04, 1.15, 0.0 } },
            .{ .place = .{ -0.24, 0.06, 0.92, 0.0 } },
        },
        .{
            .{ .place = .{ 0.18, -0.01, 1.42, 0.0 } },
            .{ .place = .{ 0.23, -0.04, 1.15, 0.0 } },
            .{ .place = .{ 0.24, 0.06, 0.92, 0.0 } },
        },
    },
    .legs = .{
        .{
            .{ .place = .{ -0.09, 0.0, 0.89, 0.0 } },
            .{ .place = .{ -0.11, 0.03, 0.49, 0.0 } },
            .{ .place = .{ -0.12, -0.02, 0.09, 0.0 } },
        },
        .{
            .{ .place = .{ 0.09, 0.0, 0.89, 0.0 } },
            .{ .place = .{ 0.11, 0.03, 0.49, 0.0 } },
            .{ .place = .{ 0.12, -0.02, 0.09, 0.0 } },
        },
    },
};
const test_axe: Tool = .{
    .weight_kg = 2.4,
    .grip_m = -0.10,
    .other_grip_m = -0.25,
    .carried_grip_m = -0.198,
    .edge = .{ 0.22, 0.135, 0.0, 0.0 },
};
const test_blade: Tool = .{
    .weight_kg = 1.1,
    .grip_m = -0.15,
    .carried_grip_m = -0.175,
    .edge = .{ 0.19, 0.032, 0.0, 0.0 },
};

/// A whole blow by `somebody`, step by step.
const TestBlow = struct {
    swing: Swing = .{},
    tool: *const Tool,
    spot: Spot,
    frame_s: f32 = 1.0 / 60.0,
    /// Where the cursor is when it is let fall.
    falls_at: f32 = 0.78,
    figure: Figure = somebody,
    at: Joint = .{},
    passed_s: f32 = 0.0,

    const pressed: Finger = .{ .is_pressed = true, .is_down = true };
    const held: Finger = .{ .is_down = true };

    fn step(self: *TestBlow, finger: Finger) News {
        const hand: Vec = somebody.arms[1][2].place;
        const carried: Joint = .{ .place = hand - vec(self.tool.carried_grip_m, 0.0, 0.0) };
        const wish: Wish = .{
            .finger = finger,
            .tool = self.tool,
            .figure = &somebody,
            .facing = vec(0.0, 1.0, 0.0),
            .spot = self.spot,
            .carried = carried,
        };
        const news: News = self.swing.step(&wish, self.frame_s);
        self.passed_s += self.frame_s;
        self.figure = somebody;
        self.at = if (self.swing.isAtWork()) self.swing.bend(&self.figure, wish.facing, self.tool) else carried;
        return news;
    }

    /// Presses now and holds until it touches.
    fn fall(self: *TestBlow) ?Touch {
        self.passed_s = 0.0;
        var news: News = self.step(pressed);
        while (news.touched == null and self.passed_s < 2.0) {
            news = self.step(held);
        }
        return news.touched;
    }

    /// Holds until the cursor is at `place` or left of it, releases, and waits until it is at `falls_at`.
    fn raise(self: *TestBlow, place: f32) void {
        while (self.swing.blow.cursor > place) {
            _ = self.step(held);
        }
        _ = self.step(.{});
        while (self.swing.blow.cursor < self.falls_at) {
            _ = self.step(.{});
        }
    }

    /// The first blow, a good release, and the blow that is pressed at `falls_at`.
    fn strike(self: *TestBlow) ?Touch {
        self.swing.meet(.{ .takes_it_in = 0.04 }, self.fall().?);
        self.raise(0.22);
        return self.fall();
    }

    const trunk: Spot = .{ .place = .{ 0.15, 0.85, 1.20, 0.0 }, .out = .{ 0.0, -1.0, 0.0, 0.0 } };
};

test "the speed of a blow is the work of the arms, at any frame rate" {
    const Case = struct { tool: *const Tool, speed_mps: f32, energy_j: f32 };
    // Two arms pull 4.8 kg with 220 N over 2.2 m, one arm pulls 2.3 kg with 130 N: v = sqrt(2 F s / m). One step of
    // the rhythm gives a tenth more energy.
    for ([_]Case{
        .{ .tool = &test_axe, .speed_mps = 14.2, .energy_j = 266.0 },
        .{ .tool = &test_blade, .speed_mps = 15.8, .energy_j = 150.5 },
    }) |case| {
        for ([_]f32{ 1.0 / 240.0, 1.0 / 144.0, 1.0 / 60.0, 1.0 / 30.0 }) |frame_s| {
            var blow: TestBlow = .{ .tool = case.tool, .spot = TestBlow.trunk, .frame_s = frame_s };
            const touch: Touch = blow.strike().?;
            try expectApproxEqAbs(case.speed_mps, touch.speed_mps, 0.1);
            try expectApproxEqAbs(case.energy_j, touch.energy_j, 1.5);
        }
    }
}

test "the beat is the same wherever the tool was released, and a stuck one comes later" {
    const meter: Meter = .{};
    for ([_]f32{ 0.28, 0.20, 0.10, 0.03 }) |released_at| {
        var blow: TestBlow = .{ .tool = &test_axe, .spot = TestBlow.trunk, .frame_s = 1.0 / 240.0 };
        blow.swing.meet(.{ .takes_it_in = 0.04 }, blow.fall().?);
        while (blow.swing.blow.cursor > released_at) {
            _ = blow.step(TestBlow.held);
        }
        blow.passed_s = 0.0;
        while (blow.swing.blow.cursor < meter.pressMiddle()) {
            _ = blow.step(.{});
        }
        const is_late: bool = released_at < meter.release_from;
        const waits_s: f32 = if (is_late) meter.stuck_s else 0.0;
        try expectApproxEqAbs(meter.rise_s + waits_s, blow.passed_s, 0.015);
    }
}

test "the windows are long enough for a hand" {
    const frame_s: f32 = 1.0 / 240.0;
    const meter: Meter = .{};
    var blow: TestBlow = .{ .tool = &test_axe, .spot = TestBlow.trunk, .frame_s = frame_s };
    blow.swing.meet(.{ .takes_it_in = 0.04 }, blow.fall().?);
    var in_time: TestBlow = blow;
    var release_s: f32 = 0.0;
    while (meter.judgeRelease(blow.swing.blow.cursor).isInZone()) : (release_s += frame_s) {
        _ = blow.step(TestBlow.held);
    }
    try expect(release_s > 0.25 and release_s < 0.40);
    in_time.falls_at = meter.press_from;
    in_time.raise(0.22);
    var press_s: f32 = 0.0;
    while (meter.judgePress(in_time.swing.blow.cursor).isInZone()) : (press_s += frame_s) {
        _ = in_time.step(.{});
    }
    try expect(press_s > 0.22 and press_s < 0.35);
}

test "whoever does nothing sees the cursor pass the zone, slow down and stand at the end" {
    const meter: Meter = .{};
    var blow: TestBlow = .{ .tool = &test_axe, .spot = TestBlow.trunk };
    try expectEqual(Order.none, blow.swing.blow.order(&meter));
    _ = blow.step(TestBlow.pressed);
    try expectEqual(Order.hold, blow.swing.blow.order(&meter));
    var was: f32 = blow.swing.blow.cursor;
    for (0..120) |_| {
        _ = blow.step(TestBlow.held);
        try expect(blow.swing.blow.cursor <= was);
        was = blow.swing.blow.cursor;
    }
    try expect(was >= 0.0 and was < 0.01);
    try expectEqual(Order.release, blow.swing.blow.order(&meter));

    var fastest: f32 = 0.0;
    var last: f32 = 0.0;
    for (0..120) |_| {
        _ = blow.step(.{});
        last = blow.swing.blow.cursor - was;
        try expect(last >= 0.0);
        fastest = @max(fastest, last);
        const is_there: bool = blow.swing.blow.cursor >= meter.press_from;
        try expectEqual(if (is_there) Order.press else Order.none, blow.swing.blow.order(&meter));
        was = blow.swing.blow.cursor;
    }
    try expect(was > 0.97 and was <= 1.0 and last < 0.05 * fastest);
}

test "a press in the zone is the fastest, and outside of it the blow is weak but lands" {
    const meter: Meter = .{};
    try expectEqual(Verdict.best, meter.judgePress(meter.pressMiddle()));
    try expectEqual(Verdict.good, meter.judgePress(meter.press_from + 0.01));
    try expectEqual(Verdict.early, meter.judgePress(meter.press_from - 0.01));
    try expectEqual(Verdict.late, meter.judgePress(meter.press_to + 0.01));
    try expectEqual(@as(f32, 1.0), meter.pressShare(meter.pressMiddle()));
    try expectApproxEqAbs(meter.good_share, meter.pressShare(meter.press_to), 1.0e-3);
    try expectEqual(meter.missed_share, meter.pressShare(1.0));
    var share: f32 = -1.0;
    for (0..40) |index| {
        const earlier: f32 = share;
        share = meter.pressShare(lerp(meter.touch_at, meter.pressMiddle(), _f32(index) / 39.0));
        try expect(share >= earlier);
    }
    for ([_]f32{ 0.45, 0.68, 0.78, 0.98 }) |falls_at| {
        var blow: TestBlow = .{ .tool = &test_axe, .spot = TestBlow.trunk, .falls_at = falls_at };
        const touch: Touch = blow.strike().?;
        try expect(!touch.is_first and touch.speed_share > 0.3);
        try expectEqual(falls_at == 0.78, touch.speed_share == 1.0);
    }
}

test "the rhythm grows with each good pair, and a miss on either side ends it" {
    var blow: TestBlow = .{ .tool = &test_axe, .spot = TestBlow.trunk };
    try expect(blow.fall().?.is_first);
    for ([_]f32{ 1.0, 2.0, 3.0, 3.0 }) |steps| {
        blow.raise(0.22);
        _ = blow.fall().?;
        try expectEqual(steps, blow.swing.blow.rhythm);
    }
    // Released too late.
    blow.raise(0.05);
    try expectEqual(Verdict.late, blow.swing.blow.released.?);
    _ = blow.fall().?;
    try expectEqual(@as(f32, 0.0), blow.swing.blow.rhythm);
    blow.raise(0.22);
    _ = blow.fall().?;
    try expectEqual(@as(f32, 1.0), blow.swing.blow.rhythm);
    // Pressed too late.
    blow.falls_at = 0.95;
    blow.raise(0.22);
    _ = blow.fall().?;
    try expectEqual(@as(f32, 0.0), blow.swing.blow.rhythm);
}

/// The joules that a finger brings into wood in 20 s, which presses and releases where it is told.
fn energyOf(press_at: f32, release_at: f32) f32 {
    var blow: TestBlow = .{ .tool = &test_axe, .spot = TestBlow.trunk };
    var energy_j: f32 = 0.0;
    var is_down: bool = true;
    var finger: Finger = TestBlow.pressed;
    while (blow.passed_s < 20.0) {
        if (blow.step(finger).touched) |touch| {
            blow.swing.meet(.{ .takes_it_in = 0.04 }, touch);
            energy_j += touch.energy_j;
        }
        const now: *const Blow = &blow.swing.blow;
        const was_down: bool = is_down;
        is_down = switch (now.stage) {
            .rests => true,
            .rises => now.cursor >= press_at,
            .falls, .stays => now.cursor > release_at,
        };
        finger = .{ .is_pressed = is_down and !was_down, .is_down = is_down };
    }
    return energy_j;
}

test "rhythm is worth several times as much as being late, and taps are the slowest" {
    const in_rhythm_j: f32 = energyOf(0.78, 0.22);
    const on_sight_j: f32 = energyOf(0.86, 0.11);
    const too_late_j: f32 = energyOf(0.97, 0.04);
    const in_haste_j: f32 = energyOf(0.36, 0.45);
    try expect(on_sight_j > 0.60 * in_rhythm_j and on_sight_j < in_rhythm_j);
    try expect(in_rhythm_j > 2.0 * too_late_j and in_rhythm_j < 5.0 * too_late_j);
    try expect(in_haste_j < too_late_j);
}

test "the tool goes with the finger: down as long as it stays, and up again as soon as it leaves" {
    var blow: TestBlow = .{ .tool = &test_axe, .spot = TestBlow.trunk };
    try expect(!blow.swing.isAtWork());
    try expect(blow.step(TestBlow.pressed).is_let_fall);
    // Let go before it touches: a loose blow lands all the same, and the tool rises by itself.
    var loose: ?Touch = null;
    while (blow.swing.blow.stage != .rises) {
        loose = blow.step(.{}).touched orelse loose;
    }
    const meter: Meter = .{};
    try expect(loose.?.speed_share < 0.7 * meter.first_share);
    try expectEqual(Verdict.early, blow.swing.blow.released.?);
    while (blow.swing.blow.cursor < 0.78) {
        try expect(blow.step(.{}).touched == null);
    }
    // Held until it touches: one blow. It stays in the wood for as long as the finger does, and rises after that.
    var touches: u32 = 0;
    _ = blow.step(TestBlow.pressed);
    for (0..120) |_| {
        const touched: ?Touch = blow.step(TestBlow.held).touched;
        if (touched) |touch| {
            blow.swing.meet(.{ .takes_it_in = 0.04 }, touch);
            touches += 1;
        }
    }
    try expectEqual(@as(u32, 1), touches);
    try expectEqual(Blow.Stage.stays, blow.swing.blow.stage);
    const edge_in_wood: Vec = blow.at.at(blow.tool.edge);
    try expect(length3(edge_in_wood - TestBlow.trunk.place) < 0.07);
    // It stays there although the eyes go elsewhere, and leaves the wood the way that it came.
    blow.spot.place[0] -= 0.5;
    for (0..30) |_| {
        _ = blow.step(.{ .is_down = true });
    }
    try expect(length3(blow.at.at(blow.tool.edge) - edge_in_wood) < 0.01);
    try expect(blow.step(.{}).is_raised);
    while (blow.swing.blow.way < 0.05) {
        _ = blow.step(.{});
    }
    try expect(blow.at.at(blow.tool.edge)[0] > edge_in_wood[0] - 0.05);

    // Put to rest it sinks back into the hand, and touches nothing on its way.
    blow.swing.rest();
    for (0..60) |_| {
        try expect(blow.step(.{}).touched == null);
    }
    try expect(!blow.swing.isAtWork());
}

test "a blow through the air swings out, and the tool comes back from there" {
    var blow: TestBlow = .{ .tool = &test_axe, .spot = .{ .place = TestBlow.trunk.place } };
    blow.swing.blow.meet(.{ .lets_it_through = 1.0 }, blow.strike().?, &blow.swing.settings);
    for (0..60) |_| {
        _ = blow.step(.{ .is_down = true });
    }
    const swung_out: f32 = blow.swing.blow.way;
    try expect(swung_out < -0.3);
    _ = blow.step(.{});
    try expect(blow.swing.blow.way >= swung_out);
    for (0..60) |_| {
        _ = blow.step(.{});
    }
    try expect(blow.swing.blow.way > 0.5);
}

test "a raised tool waits, and whoever forgets it lets it sink" {
    var blow: TestBlow = .{ .tool = &test_blade, .spot = TestBlow.trunk };
    _ = blow.fall().?;
    blow.passed_s = 0.0;
    var widest: f32 = 0.0;
    while (blow.swing.isArmed() and blow.passed_s < 20.0) {
        _ = blow.step(.{});
        widest = @max(widest, blow.swing.blow.way);
    }
    const settings: Settings = .{};
    try expectApproxEqAbs(settings.widest, widest, 0.02);
    try expect(blow.passed_s > settings.tires_s and blow.passed_s < settings.tires_s + 2.0);
}

test "what it met takes the tool in, throws it back or lets it through" {
    const Case = struct { met: Met, least: f32, most: f32 };
    for ([_]Case{
        .{ .met = .{ .takes_it_in = 0.04 }, .least = 0.0, .most = 0.0 },
        .{ .met = .{ .throws_it_back = 0.4 }, .least = 0.10, .most = 0.60 },
        .{ .met = .{ .lets_it_through = 1.0 }, .least = -0.41, .most = -0.30 },
        .{ .met = .{ .lets_it_through = 0.4 }, .least = -0.35, .most = -0.10 },
    }) |case| {
        var blow: TestBlow = .{ .tool = &test_axe, .spot = TestBlow.trunk };
        const touch: Touch = blow.strike().?;
        blow.swing.meet(case.met, touch);
        for (0..60) |_| {
            _ = blow.step(.{ .is_down = true });
        }
        try expect(blow.swing.blow.way >= case.least and blow.swing.blow.way <= case.most);
    }
}

/// The middle of the hand is on the handle between the two grips.
fn expectHandOn(
    arm: [3]Joint,
    at: Joint,
    grip_m: f32,
    carried_grip_m: f32,
) !void {
    const from_wrist: Vec = rotate(conjugate(at.turn), arm[2].place - at.place);
    const along_m: f32 = clamp(from_wrist[0], @min(grip_m, carried_grip_m), @max(grip_m, carried_grip_m));
    try expect(length3(from_wrist - vec(along_m, 0.0, 0.0)) < Figure.palm_m + 0.02);
}

fn expectBonesOf(want: *const Figure, got: *const Figure) !void {
    for (want.arms ++ want.legs, got.arms ++ got.legs) |limb, bent| {
        for (0..2) |bone| {
            const bone_m: f32 = length3(limb[bone + 1].place - limb[bone].place);
            try expectApproxEqAbs(bone_m, length3(bent[bone + 1].place - bent[bone].place), 2.0e-3);
        }
    }
    try expectApproxEqAbs(
        length3(want.neck.place - want.chest.place),
        length3(got.neck.place - got.chest.place),
        1.0e-3,
    );
}

test "wherever the spot is the edge comes to it, the hands stay on the handle and no bone changes its length" {
    const spots = [_]Spot{
        TestBlow.trunk,
        .{ .place = .{ 0.15, 0.75, 0.40, 0.0 }, .out = .{ 0.0, -1.0, 0.0, 0.0 } },
        .{ .place = .{ 0.15, 0.75, 1.95, 0.0 }, .out = .{ 0.0, -1.0, 0.0, 0.0 } },
        .{ .place = .{ -0.25, 0.80, 1.10, 0.0 }, .out = .{ 1.0, 0.0, 0.0, 0.0 } },
        .{ .place = .{ 0.45, 0.75, 1.30, 0.0 }, .out = .{ -1.0, 0.0, 0.0, 0.0 } },
        .{ .place = .{ 0.15, 0.80, 0.00, 0.0 }, .out = .{ 0.0, 0.0, 1.0, 0.0 } },
        .{ .place = .{ 0.15, 0.70, 0.66, 0.0 }, .out = .{ 0.0, 0.0, 1.0, 0.0 } },
        .{ .place = .{ 0.15, 0.60, 2.00, 0.0 }, .out = .{ 0.0, 0.0, -1.0, 0.0 } },
        .{ .place = .{ 0.15, 0.85, 1.25, 0.0 } },
    };
    for ([_]*const Tool{ &test_axe, &test_blade }) |tool| {
        for (spots) |spot| {
            var blow: TestBlow = .{ .tool = tool, .spot = spot };
            _ = blow.step(TestBlow.pressed);
            var was: Joint = blow.at;
            var touched_at: ?usize = null;
            for (0..180) |frame| {
                const is_let_fall: bool = blow.swing.blow.stage == .rises and blow.swing.blow.way >= 1.0;
                const is_released: bool = blow.swing.blow.stage == .stays and blow.swing.blow.cursor < 0.15;
                const news: News = blow.step(.{ .is_pressed = is_let_fall, .is_down = !is_released });
                if (news.touched) |touch| {
                    touched_at = frame;
                    blow.swing.meet(.{ .takes_it_in = 0.04 }, touch);
                }
                if (blow.swing.blow.stage == .stays) {
                    const at_frame: usize = touched_at.?;
                    // The springs of the hands bring it those last centimetres within the next frames, and the wood
                    // has taken in four.
                    const beside_m: f32 = length3(blow.at.at(tool.edge) - spot.place);
                    const most_m: f32 = if (frame < at_frame + 4) 0.18 else 0.08;
                    try expect(beside_m < most_m + blow.swing.arc.too_far_m);
                }
                // No faster than the fastest whip of a head, 25 m/s.
                const head: Vec = vec(0.25, 0.0, 0.0);
                try expect(length3(blow.at.at(head) - was.at(head)) < 25.0 * blow.frame_s);
                was = blow.at;
                try expectBonesOf(&somebody, &blow.figure);
                try expectHandOn(blow.figure.arms[1], blow.at, tool.grip_m, tool.carried_grip_m);
                if (tool.other_grip_m) |other_m| {
                    if (blow.swing.taken_up == 1.0) {
                        try expectHandOn(blow.figure.arms[0], blow.at, other_m, other_m);
                    }
                }
            }
            try expect(touched_at != null);
        }
    }
}
