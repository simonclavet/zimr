//! tool_swing - A TOOL SWUNG BY ONE ARM OR TWO, by force and weight: the tool leads, and the body follows it
//!
//!     Tool       what is swung: its weight, where the hands hold it, where its edge is
//!     Settings   how strong the arms are, how far they swing, and what they forgive
//!     Blow       the timing: a tap raises the tool, the next press brings it down for as long as the finger stays
//!     Figure     a body of seventeen joints, as whoever moves it has it at this moment
//!     Swing      the three together: the tool on its way, and the figure turned, bent and reaching to hold it
//!
//! NOTHING IS PLAYED BACK. A blow is one number, how far the tool still has to come (`Blow.way`), moved by forces:
//!
//!     raised         the arms lift the tool with a part of their strength: a heavy one goes up more slowly
//!     let fall       they pull it down with all of it. At the touch it has the speed that work gives to weight,
//!                    v = sqrt(2 F s / m): a longer way, a stronger pull or a lighter tool make it faster
//!     met            what it met takes it in, throws it back or lets it through, and it moves on from there
//!
//! THE BEST MOMENT. An arm is strongest neither bent up nor drawn out. So there is one way from which a blow is the
//! fastest (`Settings.best_way_m`), and a game can show it: a circle that grows with the way, beside one that stands
//! still. Let fall too early the tool had no room to gain speed, and too late the arms are too far back to pull well.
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
const gravity_mps2: f32 = 9.81;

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

/// How strong the arms are and how a blow feels. Any of it may be changed while a tool is raised.
pub const Settings = struct {
    /// What one arm pulls with, and both together, in newtons.
    one_arm_n: f32 = 130.0,
    two_arms_n: f32 = 220.0,
    /// What of an arm goes along with the tool.
    arm_kg: f32 = 1.2,
    /// The way from which a blow is the fastest.
    best_way_m: f32 = 2.2,
    /// How far the tool can be raised, in best ways.
    widest: f32 = 1.45,
    /// What is left of the speed for whoever is far beside the best moment.
    slowest: f32 = 0.55,
    /// So far beside the best way, as a share of it, a blow has lost two thirds of what it can lose.
    forgives: f32 = 0.30,
    /// The arms raise the tool with this share of their strength, and no faster than `rise_mps`.
    rise_share: f32 = 0.50,
    rise_mps: f32 = 4.4,
    /// Whoever holds it raised for so long lets it sink again.
    tires_s: f32 = 4.0,
    /// How stiffly the hands hold the tool to its arc while it rises and while it falls, in 1/s.
    rise_hold: f32 = 26.0,
    fall_hold: f32 = 70.0,
    /// How far the torso turns back for a blow from the side.
    torso_rad: f32 = 0.75,
    /// Exact time after releasing the button when the growing circle meets the target circle for a 100% swing.
    release_best_s: f32 = 0.50,
    /// Holding the first press from rest for this long fires a ~50% velocity first hit; releasing sooner is a tap.
    first_hold_s: f32 = 0.16,
    /// Speed share of a first swing fired by holding the initial press from rest.
    first_hold_share: f32 = 0.52,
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
    /// What the tool brings along, in joules.
    energy_j: f32,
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

/// THE TIMING OF A BLOW.
///
///     rests --tap--> rises (release_s 0..0.5s) --press--> falls --touch--> stays
///        |                                         ^         | finger up      | finger up
///        +--hold (0.16s)--> falls (50% hit) -------+---------+----------------+
///
/// Every release starts a fresh `release_s` timer; only waiting the full `release_best_s` (0.5 s) earns a full-speed
/// swing, while the visual growing circle smoothly converges from its current radius onto the rising release timer.
pub const Blow = struct {
    pub const Stage = enum {
        /// It hangs in the hand.
        rests,
        /// It goes up by itself, and waits where it can go no farther.
        rises,
        /// It comes down.
        falls,
        /// It has met something, and is where that has left it.
        stays,
    };

    stage: Stage = .rests,
    /// How far the tool has to come to the spot, in best ways: 1 is the best moment, 0 the touch. Under 0 it has gone
    /// through.
    way: f32 = 0.0,
    /// How fast that grows, in 1/s.
    speed: f32 = 0.0,
    /// From where it was let fall.
    fell_from: f32 = 1.0,
    /// Committed speed share (`0..1`) for the current falling stroke (from `release_s` or `first_hold_share`).
    fell_share: f32 = 1.0,
    /// Seconds elapsed since the last button release; reset to 0 on every release so quick re-presses cannot exploit.
    release_s: f32 = 0.0,
    /// Growing circle radius (`1.0` = target circle) smoothly converging from its current value onto `release_s`.
    circle_r: f32 = 0.0,
    /// True while the initial button press from `.rests` is still held down (deciding tap vs first-hold hit).
    is_first_press: bool = false,
    first_hold_s: f32 = 0.0,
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

    /// What the speed at the touch is beside the best one, for a blow let fall at normalized release ratio `ratio`
    /// (`1.0` = exact `settings.release_best_s` after release).
    pub fn speedShare(ratio: f32, settings: *const Settings) f32 {
        const beside: f32 = (ratio - 1.0) / @max(settings.forgives, 0.01);
        const of_the_moment: f32 = settings.slowest + (1.0 - settings.slowest) * exp(-beside * beside);
        return @min(of_the_moment, sqrt(@max(ratio, 0.0)));
    }

    /// Current timing quality (`0..1`) based on true elapsed release time (or committed share while falling).
    pub fn timingShare(blow: *const Blow, settings: *const Settings) f32 {
        if (blow.stage == .falls) {
            return blow.fell_share;
        }
        if (blow.stage != .rises or blow.is_first_press) {
            return 0.0;
        }
        const best_s: f32 = @max(settings.release_best_s, 0.05);
        return speedShare(blow.release_s / best_s, settings);
    }

    /// Lets the tool sink back into the hand: whoever swings has gone away, or needs the hands.
    pub fn rest(blow: *Blow) void {
        blow.stage = .rests;
        blow.speed = 0.0;
        blow.is_first_press = false;
        blow.first_hold_s = 0.0;
        blow.release_s = 0.0;
        blow.circle_r = 0.0;
    }

    /// Goes through `seconds`, and says how the tool met its spot in the step in which it did.
    pub fn step(
        blow: *Blow,
        finger: Finger,
        load: Load,
        settings: *const Settings,
        seconds: f32,
    ) ?Touch {
        const best_s: f32 = @max(settings.release_best_s, 0.05);
        if (finger.is_pressed and blow.stage == .rests) {
            blow.* = .{ .stage = .rises, .is_first_press = true };
        } else if (blow.stage == .rises and blow.is_first_press) {
            if (!finger.is_down) {
                // Clean tap released: start the growing-circle timer fresh at this release.
                blow.is_first_press = false;
                blow.first_hold_s = 0.0;
                blow.release_s = 0.0;
            }
        } else if (finger.is_pressed and blow.stage == .rises) {
            blow.stage = .falls;
            blow.fell_from = @max(blow.way, 0.02);
            blow.way = blow.fell_from;
            blow.fell_share = speedShare(blow.release_s / best_s, settings);
            // The press counts at once: nothing of the way up is left to be stopped first.
            blow.speed = @min(blow.speed, 0.0);
        } else if ((!finger.is_down or finger.is_pressed) and (blow.stage == .falls or blow.stage == .stays)) {
            // Every release starts a fresh 0.5 s release timer; circle_r keeps its value and smoothly converges.
            blow.stage = .rises;
            blow.is_first_press = false;
            blow.release_s = 0.0;
            blow.waited_s = 0.0;
        }

        const longest_s: f32 = 1.0 / 240.0;
        const count: u32 = @ceil(@max(seconds, 0.0) / longest_s);
        const part_s: f32 = if (count > 0) seconds / _f32(count) else 0.0;
        for (0..count) |_| {
            switch (blow.stage) {
                .rests => return null,
                .rises => {
                    if (blow.is_first_press) {
                        blow.first_hold_s += part_s;
                        // Raise slightly while deciding tap vs hold; holding launches a 50% first swing!
                        blow.rise(load, settings, part_s);
                        if (finger.is_down and blow.first_hold_s >= settings.first_hold_s) {
                            blow.is_first_press = false;
                            blow.stage = .falls;
                            blow.fell_from = @max(blow.way, 0.32);
                            blow.way = blow.fell_from;
                            blow.fell_share = settings.first_hold_share;
                            blow.circle_r = blow.way;
                            blow.speed = @min(blow.speed, 0.0);
                        }
                    } else {
                        const prev_desired: f32 = @min(blow.release_s / best_s, settings.widest);
                        blow.release_s += part_s;
                        const next_desired: f32 = @min(blow.release_s / best_s, settings.widest);
                        // Exponential offset decay: zero steady-state lag on a clean rise, smooth pull-in after abort.
                        const offset: f32 = (blow.circle_r - prev_desired) * exp(-part_s * 10.5);
                        blow.circle_r = clamp(next_desired + offset, 0.0, settings.widest);
                        blow.rise(load, settings, part_s);
                    }
                },
                .falls => {
                    const best_mps: f32 = load.bestSpeed(settings);
                    const share: f32 = blow.fell_share;
                    const wanted: f32 = share * best_mps / settings.best_way_m;
                    // The pull that gives this speed over this way is the same all the way down.
                    blow.speed -= 0.5 * wanted * wanted / blow.fell_from * part_s;
                    blow.way += blow.speed * part_s;
                    blow.circle_r = @max(blow.way, 0.0);
                    if (blow.way <= 0.0) {
                        blow.way = 0.0;
                        blow.circle_r = 0.0;
                        blow.stage = .stays;
                        const speed_mps: f32 = share * best_mps;
                        return .{
                            .speed_mps = speed_mps,
                            .speed_share = share,
                            .energy_j = 0.5 * load.tool_kg * speed_mps * speed_mps,
                        };
                    }
                },
                .stays => {
                    // What went through or was thrown back slows down in the hands.
                    const slows: f32 = 0.5 * load.pull_n / (load.moved_kg * settings.best_way_m);
                    const loses: f32 = slows * part_s;
                    blow.speed = if (blow.speed > 0.0) @max(blow.speed - loses, 0.0) else @min(blow.speed + loses, 0.0);
                    blow.way += blow.speed * part_s;
                    if (blow.way < -through_most) {
                        blow.way = -through_most;
                        blow.speed = 0.0;
                    }
                },
            }
        }
        return null;
    }

    /// No arm swings on for longer than this behind the spot, in best ways.
    const through_most: f32 = 0.40;

    fn rise(
        blow: *Blow,
        load: Load,
        settings: *const Settings,
        seconds: f32,
    ) void {
        const all: f32 = load.pull_n / (load.moved_kg * settings.best_way_m);
        const lifting_n: f32 = settings.rise_share * load.pull_n - load.tool_kg * gravity_mps2;
        // Whatever the arms can swing they can raise as well, at the least slowly.
        const lifts: f32 = @max(lifting_n, 0.06 * load.pull_n) / (load.moved_kg * settings.best_way_m);
        const room: f32 = @max(settings.widest - blow.way, 0.0);
        const fastest: f32 = @min(settings.rise_mps / settings.best_way_m, sqrt(all * room));
        if (blow.speed < 0.0) {
            blow.speed += all * seconds;
        } else if (blow.speed < fastest) {
            blow.speed = @min(blow.speed + lifts * seconds, fastest);
        } else {
            blow.speed = @max(blow.speed - all * seconds, fastest);
        }
        blow.way = @min(blow.way + blow.speed * seconds, settings.widest);
        if (room < 0.02 and !blow.is_first_press) {
            blow.waited_s += seconds;
            if (blow.waited_s > settings.tires_s) {
                blow.rest();
            }
        }
    }

    /// What the tool found where it arrived. Asked for right after `step` has told of the touch.
    pub fn meet(
        blow: *Blow,
        met: Met,
        touch: Touch,
        settings: *const Settings,
    ) void {
        const came_with: f32 = touch.speed_mps / settings.best_way_m;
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
        return .{
            .is_raised = stage == .rises and stage_was != .rises,
            .is_let_fall = (stage == .falls or touched != null) and stage_was == .rises,
            .touched = touched,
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

    /// How large the growing circle is beside the target circle (`1.0` at `release_best_s` after release).
    pub fn circle(swing: *const Swing) f32 {
        return if (swing.blow.stage == .rises) @max(swing.blow.circle_r, 0.0) else @max(swing.blow.way, 0.0);
    }

    /// Current timing quality (`0..1`) from the true release timer (or committed share while falling).
    pub fn timingShareNow(swing: *const Swing) f32 {
        return swing.blow.timingShare(&swing.settings);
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
    /// How high it is let fall, in best ways.
    falls_from: f32 = 1.0,
    figure: Figure = somebody,
    at: Joint = .{},
    passed_s: f32 = 0.0,
    is_pressed: bool = false,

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

    /// A tap, and a press once the growing circle reaches `falls_from`. Returns the touch, or null if none comes.
    fn strike(self: *TestBlow) ?Touch {
        _ = self.step(.{ .is_pressed = true, .is_down = true });
        while (self.swing.circle() < self.falls_from) {
            _ = self.step(.{});
        }
        self.passed_s = 0.0;
        var news: News = self.step(.{ .is_pressed = true, .is_down = true });
        while (news.touched == null and self.passed_s < 2.0) {
            news = self.step(.{ .is_down = true });
        }
        return news.touched;
    }

    const trunk: Spot = .{ .place = .{ 0.15, 0.85, 1.20, 0.0 }, .out = .{ 0.0, -1.0, 0.0, 0.0 } };
};

test "the speed of a blow is the work of the arms, at any frame rate" {
    const Case = struct { tool: *const Tool, speed_mps: f32, energy_j: f32 };
    // Two arms pull 4.8 kg with 220 N over 2.2 m, one arm pulls 2.3 kg with 130 N: v = sqrt(2 F s / m).
    for ([_]Case{
        .{ .tool = &test_axe, .speed_mps = 14.2, .energy_j = 242.0 },
        .{ .tool = &test_blade, .speed_mps = 15.8, .energy_j = 137.0 },
    }) |case| {
        for ([_]f32{ 1.0 / 240.0, 1.0 / 144.0, 1.0 / 60.0, 1.0 / 30.0 }) |frame_s| {
            var blow: TestBlow = .{ .tool = case.tool, .spot = TestBlow.trunk, .frame_s = frame_s };
            const touch: Touch = blow.strike().?;
            // At 30 frames a second nobody presses at the very best moment.
            try expectApproxEqAbs(case.speed_mps, touch.speed_mps, 0.45);
            try expectApproxEqAbs(case.energy_j, touch.energy_j, 16.0);
        }
    }
}

test "aborting a late swing resets the 0.5s release timer and smoothly converges the growing circle" {
    var blow: TestBlow = .{ .tool = &test_blade, .spot = TestBlow.trunk };
    // Tap, wait a long time so the tool is fully raised past the target circle (way = widest = 1.45).
    _ = blow.step(.{ .is_pressed = true, .is_down = true });
    for (0..80) |_| {
        _ = blow.step(.{});
    }
    try expect(blow.swing.blow.way > 1.35);
    // Press briefly so way falls down near 1.0, then immediately release and re-press after only 0.05 s.
    _ = blow.step(.{ .is_pressed = true, .is_down = true });
    for (0..6) |_| {
        _ = blow.step(.{ .is_down = true });
    }
    // Release: circle starts from its current radius (no snap) while release_s resets to 0.
    const before_release_r: f32 = blow.swing.circle();
    _ = blow.step(.{});
    try expect(@abs(blow.swing.circle() - before_release_r) < 0.25);
    for (0..2) |_| {
        _ = blow.step(.{});
    }
    var news: News = blow.step(.{ .is_pressed = true, .is_down = true });
    while (news.touched == null and blow.passed_s < 4.0) {
        news = blow.step(.{ .is_down = true });
    }
    // Exploit is gone: quick re-press after only ~0.05 s must be weak (< 0.45), not a fast swing.
    try expect(news.touched.?.speed_share < 0.45);

    // Now release and wait the full 0.50 s: the growing circle reaches 1.0 and delivers a 100% swing.
    _ = blow.step(.{});
    for (0..29) |_| {
        _ = blow.step(.{});
    }
    try expectApproxEqAbs(@as(f32, 1.0), blow.swing.circle(), 0.06);
    var timed: News = blow.step(.{ .is_pressed = true, .is_down = true });
    while (timed.touched == null and blow.passed_s < 8.0) {
        timed = blow.step(.{ .is_down = true });
    }
    try expect(timed.touched.?.speed_share > 0.96);
}

test "holding the first press fires a ~50% first hit while tapping starts the growing circle" {
    var held: TestBlow = .{ .tool = &test_blade, .spot = TestBlow.trunk };
    var news: News = held.step(.{ .is_pressed = true, .is_down = true });
    var touched: ?Touch = news.touched;
    for (0..60) |_| {
        news = held.step(.{ .is_down = true });
        if (news.touched) |t| {
            touched = t;
            break;
        }
    }
    try expect(touched != null);
    try expectApproxEqAbs(held.swing.settings.first_hold_share, touched.?.speed_share, 0.02);

    // By contrast, a quick tap stays in .rises and grows the circle without swinging yet.
    var tapped: TestBlow = .{ .tool = &test_blade, .spot = TestBlow.trunk };
    _ = tapped.step(.{ .is_pressed = true, .is_down = true });
    for (0..15) |_| {
        try expect(tapped.step(.{}).touched == null);
    }
    try expectEqual(Blow.Stage.rises, tapped.swing.blow.stage);
    try expect(tapped.swing.circle() > 0.35 and tapped.swing.circle() < 0.70);
}

test "a blow is the fastest at the best moment, and one pressed at once is hardly any" {
    const settings: Settings = .{};
    try expectApproxEqAbs(1.0, Blow.speedShare(1.0, &settings), 1.0e-5);
    var share: f32 = 0.0;
    for (1..11) |tenth| {
        const earlier: f32 = share;
        share = Blow.speedShare(0.1 * _f32(tenth), &settings);
        try expect(share > earlier);
    }
    for (11..15) |tenth| {
        const earlier: f32 = share;
        share = Blow.speedShare(0.1 * _f32(tenth), &settings);
        try expect(share < earlier and share > settings.slowest);
    }
    var hasty: TestBlow = .{ .tool = &test_axe, .spot = TestBlow.trunk, .falls_from = 0.02 };
    try expect(hasty.strike().?.energy_j < 0.15 * 242.0);
}

test "the tool goes with the finger: down as long as it stays, and up again as soon as it leaves" {
    var blow: TestBlow = .{ .tool = &test_axe, .spot = TestBlow.trunk };
    try expect(!blow.swing.isAtWork());
    try expect(blow.step(.{ .is_pressed = true, .is_down = true }).is_raised);
    while (blow.swing.blow.way < 1.0) {
        try expect(blow.step(.{}).touched == null);
    }
    try expect(blow.step(.{ .is_pressed = true, .is_down = true }).is_let_fall);
    for (0..8) |_| {
        try expect(blow.step(.{ .is_down = true }).touched == null);
    }
    // Let go before it touches: no blow, and it rises again without another tap.
    const let_go_at: f32 = blow.swing.blow.way;
    try expect(let_go_at > 0.1 and let_go_at < 0.95);
    try expect(blow.step(.{}).is_raised);
    var lowest: f32 = let_go_at;
    while (blow.swing.blow.way < 1.0) {
        try expect(blow.step(.{}).touched == null);
        lowest = @min(lowest, blow.swing.blow.way);
    }
    try expect(lowest > 0.0);
    // Held until it touches: one blow. It stays in the wood for as long as the finger does, and rises after that.
    var touches: u32 = 0;
    _ = blow.step(.{ .is_pressed = true, .is_down = true });
    for (0..120) |_| {
        const touched: ?Touch = blow.step(.{ .is_down = true }).touched;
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
    _ = blow.step(.{ .is_pressed = true, .is_down = true });
    var widest: f32 = 0.0;
    while (blow.swing.isArmed() and blow.passed_s < 20.0) {
        _ = blow.step(.{});
        widest = @max(widest, blow.swing.circle());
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
        blow.swing.blow = .{};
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
            _ = blow.step(.{ .is_pressed = true, .is_down = true });
            var was: Joint = blow.at;
            var touched_at: ?usize = null;
            for (0..150) |frame| {
                const is_let_fall: bool = blow.swing.blow.stage == .rises and blow.swing.blow.way >= 1.0;
                const news: News = blow.step(.{ .is_pressed = is_let_fall, .is_down = frame > 1 });
                if (news.touched) |touch| {
                    touched_at = frame;
                    blow.swing.meet(.{ .takes_it_in = 0.04 }, touch);
                }
                if (touched_at) |at_frame| {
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
