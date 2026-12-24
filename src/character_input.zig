//! WHAT GAMEPLAY ASKS OF A CHARACTER, every frame, and how a policy reads it (`src/notes/robotgpu_plan.md` 4.5, D34).
//!
//! `CharacterInput` is the one input of a steered character, whatever moves him: motion matching, a policy, or one
//! led by the other. A game fills it from a stick, a script or its own logic; `numbersInto` turns it into the
//! `number_count` numbers a network reads, the same way in training, for the judge and at play.
//!
//! COORDINATES are a game's own: metres, y up. The ground is x and z, and the height of a direction given here is
//! ignored. A character's LEFT is up x forward: +x for one who faces +z, as Geno does at rest. The robot's world is z
//! up; whoever feeds one turns the input there, once, and nothing here knows of it.
//!
//! `courseInput` is a player who cannot be argued with: the minute of inputs every policy is judged by (the plan's
//! section 7), a function of the character's number and the time alone.

const std = @import("std");
const Random = std.Random;
const zm = @import("zm");

const SplitMix64 = Random.SplitMix64;
const testing = std.testing;
const expect = testing.expect;
const expectEqual = testing.expectEqual;
const expectApproxEqAbs = testing.expectApproxEqAbs;

const Vec = zm.Vec;
const vec = zm.vec;
const splat = zm.splat;
const dot3 = zm.dot3;
const cross = zm.cross;
const length3 = zm.length3;
const sincosRad = zm.sincosRad;
const assertf = zm.assertf;
const nan = zm.nan;
const pi = zm.pi;
const tau = zm.tau;
const clamp = zm.clamp;
const distance = zm.distance;
const floatMax = zm.floatMax;
const _f32 = zm._f32;

const up: Vec = vec(0, 1, 0);

/// Under this length, a direction along the ground is none: a velocity (m/s) that small is standing still.
const least_length: f32 = 1.0e-3;

/// The unit direction of `direction` along the ground, null where it has none.
fn alongGround(direction: Vec) ?Vec {
    const flat: Vec = vec(direction[0], 0, direction[2]);
    const flat_length: f32 = length3(flat);
    return if (flat_length > least_length) flat / splat(flat_length) else null;
}

/// What gameplay asks of the character, every frame. In the game's world: metres, y up.
pub const CharacterInput = struct {
    /// Where to go and how fast, in m/s along the ground. Zero: stand still.
    velocity: Vec = splat(0),
    /// The way to face, along the ground, of any length. Null: the way he goes.
    aim_direction: ?Vec = null,
    /// What to do. Asking a character that lies down to move gets him up, running if a speed is asked.
    action: Action = .move,

    /// A network reads the action by its place here: an order that a trained policy holds, added to only at its end.
    pub const Action = enum {
        move,
        lie_on_back,
        lie_on_front,
        lie_on_side,
        dance,

        /// Whether the action asks him to lie down, on whichever side.
        pub fn isLie(self: Action) bool {
            return switch (self) {
                .lie_on_back, .lie_on_front, .lie_on_side => true,
                .move, .dance => false,
            };
        }
    };

    /// The way he is asked to face, along the ground (unit): `aim_direction`, else the way he goes, else `forward`,
    /// the way he faces now. A direction with nothing along the ground asks for nothing.
    pub fn facing(self: CharacterInput, forward: Vec) Vec {
        if (self.aim_direction) |aim| {
            if (alongGround(aim)) |aimed| {
                return aimed;
            }
        }
        return alongGround(self.velocity) orelse forward;
    }

    /// WHETHER `self` ASKS FOR SOMETHING ELSE THAN `before` DID: another velocity, another way to face, another action.
    /// The same thing asked twice may differ by the rounding of the turn that placed it (`robot_dynaflow`'s
    /// `placedInput`): a millimetre a second, or a thousandth of a radian, asks for nothing new.
    pub fn asksAnew(self: CharacterInput, before: CharacterInput) bool {
        return self.asksElseBy(before, 1.0e-3);
    }

    /// WHETHER IT ASKS FOR SO MUCH ELSE THAN `before` that what was begun for that is not worth going on with. A thumb
    /// never holds a stick quite still, and a camera that turns turns what its keys ask: each asks anew at every frame.
    pub fn asksMuchElse(self: CharacterInput, before: CharacterInput) bool {
        return self.asksElseBy(before, 0.2);
    }

    /// Another action; or a velocity, or a way to face, farther than `least_change` from `before`'s - in m/s, and, near
    /// enough, in radians.
    fn asksElseBy(self: CharacterInput, before: CharacterInput, least_change: f32) bool {
        const asks_another_action: bool = self.action != before.action;
        const asks_another_velocity: bool = distance(self.velocity, before.velocity) > least_change;
        const aim_now: ?Vec = if (self.aim_direction) |aim| alongGround(aim) else null;
        const aim_before: ?Vec = if (before.aim_direction) |aim| alongGround(aim) else null;
        const asks_another_facing: bool = if (aim_now) |aim|
            aim_before == null or distance(aim, aim_before.?) > least_change
        else
            aim_before != null;
        return asks_another_action or asks_another_velocity or asks_another_facing;
    }
};

/// How many numbers `numbersInto` writes: the velocity 2, the facing 2, the action 5.
pub const number_count: usize = 9;

/// The input as a policy reads it, seen from `forward`: the way he faces along the ground (unit, its y 0).
///
///     0, 1    the velocity asked, ahead and to his left, in m/s
///     2, 3    the facing asked (`CharacterInput.facing`): the cosine and the sine of its angle from `forward`, a
///             turn to his left positive. As he faces now: 1, 0
///     4 to 8  the action: 1 at its place in `CharacterInput.Action`, 0 elsewhere
pub fn numbersInto(input: CharacterInput, forward: Vec, out: *[number_count]f32) void {
    const is_unit_along_ground: bool = @abs(length3(forward) - 1) < 1.0e-3 and @abs(forward[1]) < 1.0e-3;
    assertf(is_unit_along_ground, @src(), "numbersInto: forward ({d}, {d}, {d}) is no unit direction on the ground", .{
        forward[0], forward[1], forward[2],
    });
    const left: Vec = cross(up, forward);
    const facing: Vec = input.facing(forward);
    out[0] = dot3(input.velocity, forward);
    out[1] = dot3(input.velocity, left);
    out[2] = dot3(facing, forward);
    out[3] = dot3(facing, left);
    const out_action: []f32 = out[4..];
    @memset(out_action, 0);
    out_action[@backingInt(input.action)] = 1;
}

// -------- The judge's course --------

/// What the course asks for, phase after phase.
pub const CoursePhase = enum {
    stand,
    walk,
    /// A quarter turn to the left while walking.
    walk_turning,
    run,
    /// The opposite way at once, at a run.
    run_back,
    stop,
    /// To get down and stay there about 2 s.
    lie,
    /// Up from the floor and running, the way he ran before.
    get_up_running,
    /// Round to the left, `course_circle_radius` wide.
    run_a_circle,
    stop_again,
    dance,
    stop_at_last,

    const count: usize = std.enums.values(CoursePhase).len;
};

/// How long the course lasts, for every character.
pub const course_seconds: f32 = 60;

/// The radius of the circle it asks for, in m, whatever the speed.
pub const course_circle_radius: f32 = 4;

/// Each phase's length in seconds, `course_seconds` in all, before a character's own shifts.
const phase_seconds = [CoursePhase.count]f32{ 2, 6, 4, 6, 5, 3, 5, 6, 8, 3, 10, 2 };

/// The speeds it asks for, in m/s, before a character's own share more or less: walking, running, and running again
/// from the floor on.
const walking_speed: f32 = 1.4;
const running_speed: f32 = 3;
const second_running_speed: f32 = 2.5;

/// What makes one character's course his own: at most this share more or less on each speed and on each phase's length.
const speed_variation: f32 = 0.15;
const length_variation: f32 = 0.1;

/// Where a character is in the course: his phase, and since how many seconds, of how many.
pub const CourseMoment = struct {
    phase: CoursePhase,
    seconds_in: f32,
    phase_seconds: f32,
};

/// A number from -1 to 1 that is `character`'s own, another for each `what`: always the same, whatever the machine.
fn characterVariation(character: u32, what: u32) f32 {
    var random: SplitMix64 = .init((@as(u64, character) << 32) | what);
    const bits: u32 = @truncate(random.next() >> 40);
    return 2 * _f32(bits) / _f32((1 << 24) - 1) - 1;
}

/// Where `character` is `seconds` into the course. Before it begins he is at its start, after it at its end.
///
/// THE MOMENTS BETWEEN THE PHASES are what differs, not the lengths one by one, so that every course ends at
/// `course_seconds`: each moves by at most half of `length_variation` of the shorter of its two phases, so that a
/// phase, moved at both ends, stays within `length_variation` of its length.
pub fn courseMoment(character: u32, seconds: f32) CourseMoment {
    const now: f32 = clamp(seconds, 0, course_seconds);
    var phase_start: f32 = 0;
    // Where the phase would end, were no moment moved.
    var plain_end: f32 = 0;
    for (phase_seconds, 0..) |length, index| {
        plain_end += length;
        const is_last: bool = index + 1 == phase_seconds.len;
        const phase_end: f32 = if (is_last) course_seconds else moved: {
            const shorter: f32 = @min(length, phase_seconds[index + 1]);
            const most: f32 = 0.5 * length_variation * shorter;
            break :moved plain_end + most * characterVariation(character, @intCast(index));
        };
        if (now < phase_end or is_last) {
            return .{
                .phase = @fromBackingInt(@intCast(index)),
                .seconds_in = now - phase_start,
                .phase_seconds = phase_end - phase_start,
            };
        }
        phase_start = phase_end;
    }
    unreachable;
}

/// THE JUDGE'S COURSE: what `character`'s player asks for `seconds` into its minute (`CoursePhase`). A function of its
/// two arguments alone, so every policy judged by it is asked the same.
///
/// It starts along +z, and its directions are the world's: a character who has drifted is still asked to go the way the
/// course goes. Each character's differs: an odd one's is mirrored, left for right; one lies on his back, the next on
/// his front, the next on his side; and speeds and lengths vary with his number. He is never told where to look: he
/// faces the way he goes.
pub fn courseInput(character: u32, seconds: f32) CharacterInput {
    const moment: CourseMoment = courseMoment(character, seconds);
    const speed: f32 = switch (moment.phase) {
        .stand, .stop, .lie, .stop_again, .dance, .stop_at_last => 0,
        .walk, .walk_turning => walking_speed * (1 + speed_variation * characterVariation(character, 100)),
        .run, .run_back => running_speed * (1 + speed_variation * characterVariation(character, 101)),
        .get_up_running, .run_a_circle => second_running_speed *
            (1 + speed_variation * characterVariation(character, 102)),
    };
    // The way he is asked to go: the angle from +z, a turn to the left positive.
    const way: f32 = switch (moment.phase) {
        .walk_turning => 0.5 * pi * moment.seconds_in / moment.phase_seconds,
        .run => 0.5 * pi,
        .run_back, .get_up_running => 1.5 * pi,
        .run_a_circle => 1.5 * pi + speed / course_circle_radius * moment.seconds_in,
        .stand, .walk, .stop, .lie, .stop_again, .dance, .stop_at_last => 0,
    };
    const to_the_left: f32, const ahead: f32 = sincosRad(way);
    const is_mirrored: bool = character % 2 == 1;
    const x: f32 = if (is_mirrored) -to_the_left else to_the_left;
    const lies: CharacterInput.Action = switch (character % 3) {
        0 => .lie_on_back,
        1 => .lie_on_front,
        else => .lie_on_side,
    };
    return .{
        .velocity = vec(speed * x, 0, speed * ahead),
        .action = switch (moment.phase) {
            .lie => lies,
            .dance => .dance,
            else => .move,
        },
    };
}

// -------- Tests --------

/// The numbers of `input` seen from `forward`, each within 1e-5 of `expected`.
fn expectNumbers(expected: [number_count]f32, input: CharacterInput, forward: Vec) !void {
    var numbers: [number_count]f32 = @splat(nan(f32));
    numbersInto(input, forward, &numbers);
    for (expected, numbers) |wanted, number| {
        try expectApproxEqAbs(wanted, number, 1.0e-5);
    }
}

test "asksAnew: another velocity, another way to face or another action, and never the same thing turned" {
    const walk: CharacterInput = .{ .velocity = vec(0, 0, 1.4) };
    const walk_aimed: CharacterInput = .{ .velocity = vec(0, 0, 1.4), .aim_direction = vec(2, 0, 0) };
    try expect(!walk.asksAnew(walk));
    try expect(!walk_aimed.asksAnew(walk_aimed));
    // The same direction to face at any length; and what a turn's rounding leaves.
    try expect(!walk_aimed.asksAnew(.{ .velocity = vec(0, 0, 1.4), .aim_direction = vec(5, 0, 0) }));
    try expect(!walk.asksAnew(.{ .velocity = vec(1.0e-7, 0, 1.4000001) }));
    // Each part alone, both ways round.
    const others = [_]CharacterInput{
        .{ .velocity = vec(0, 0, 0) },
        .{ .velocity = vec(0.01, 0, 1.4) },
        .{ .velocity = vec(0, 0, 1.4), .action = .dance },
        walk_aimed,
    };
    for (others) |other| {
        try expect(walk.asksAnew(other));
        try expect(other.asksAnew(walk));
    }
    try expect(walk_aimed.asksAnew(.{ .velocity = vec(0, 0, 1.4), .aim_direction = vec(2, 0, 0.01) }));
}

test "asksMuchElse: a stick that trembles asks for nothing else, one that is pushed elsewhere does" {
    const walk: CharacterInput = .{ .velocity = vec(0, 0, 1.4), .aim_direction = vec(1, 0, 0) };
    const trembles: CharacterInput = .{ .velocity = vec(0.1, 0, 1.3), .aim_direction = vec(3, 0, 0.3) };
    try expect(trembles.asksAnew(walk) and !trembles.asksMuchElse(walk));
    // Each part alone, both ways round.
    const others = [_]CharacterInput{
        .{ .velocity = vec(0.3, 0, 1.4), .aim_direction = vec(1, 0, 0) },
        .{ .velocity = vec(0, 0, 1.4), .aim_direction = vec(1, 0, 0.3) },
        .{ .velocity = vec(0, 0, 1.4) },
        .{ .velocity = vec(0, 0, 1.4), .aim_direction = vec(1, 0, 0), .action = .dance },
    };
    for (others) |other| {
        try expect(other.asksMuchElse(walk) and walk.asksMuchElse(other));
    }
}

test "numbersInto: the velocity ahead and to his left, whichever way he faces" {
    // He faces +z, as Geno does at rest: his left is +x (his left thigh's offset in the captures is +11.3 cm along x).
    try expectNumbers(
        .{ 2, 0.5, 1, 0, 1, 0, 0, 0, 0 },
        .{ .velocity = vec(0.5, 0, 2), .aim_direction = vec(0, 0, 1) },
        vec(0, 0, 1),
    );
    // A quarter turn to his left: he faces +x, his left is -z.
    try expectNumbers(
        .{ 2, 0.5, 1, 0, 1, 0, 0, 0, 0 },
        .{ .velocity = vec(2, 0, -0.5), .aim_direction = vec(1, 0, 0) },
        vec(1, 0, 0),
    );
    // Half a turn: he faces -z, his left is -x.
    try expectNumbers(
        .{ 2, 0.5, 1, 0, 1, 0, 0, 0, 0 },
        .{ .velocity = vec(-0.5, 0, -2), .aim_direction = vec(0, 0, -1) },
        vec(0, 0, -1),
    );
    // A quarter turn to his right: he faces -x, his left is +z. Asked to back off to his right.
    try expectNumbers(
        .{ -1, -3, 1, 0, 1, 0, 0, 0, 0 },
        .{ .velocity = vec(1, 0, -3), .aim_direction = vec(-1, 0, 0) },
        vec(-1, 0, 0),
    );
    // The velocity's height is not read.
    try expectNumbers(
        .{ 2, 0, 1, 0, 1, 0, 0, 0, 0 },
        .{ .velocity = vec(0, 7, 2), .aim_direction = vec(0, 0, 1) },
        vec(0, 0, 1),
    );
}

test "numbersInto: the facing asked, a turn to his left positive, and what stands in for one not given" {
    const ahead: Vec = vec(0, 0, 1);
    const half: f32 = 0.5;
    const root3_over_2: f32 = 0.8660254;
    // 30 degrees to his left, then to his right, the aim's length and height without effect.
    try expectNumbers(.{ 0, 0, root3_over_2, half, 1, 0, 0, 0, 0 }, .{
        .aim_direction = vec(3 * half, 4, 3 * root3_over_2),
    }, ahead);
    try expectNumbers(.{ 0, 0, root3_over_2, -half, 1, 0, 0, 0, 0 }, .{
        .aim_direction = vec(-half, 0, root3_over_2),
    }, ahead);
    // Behind him.
    try expectNumbers(.{ 0, 0, -1, 0, 1, 0, 0, 0, 0 }, .{ .aim_direction = vec(0, 0, -1) }, ahead);
    // The aim leads, not the way he goes: running to his left while he looks ahead.
    try expectNumbers(.{ 0, 3, 1, 0, 1, 0, 0, 0, 0 }, .{ .velocity = vec(3, 0, 0), .aim_direction = ahead }, ahead);
    // No aim: the way he goes. No velocity either: as he faces now, whichever way that is.
    try expectNumbers(.{ 0, 3, 0, 1, 1, 0, 0, 0, 0 }, .{ .velocity = vec(3, 0, 0) }, ahead);
    try expectNumbers(.{ 0, 0, 1, 0, 1, 0, 0, 0, 0 }, .{}, ahead);
    try expectNumbers(.{ 0, 0, 1, 0, 1, 0, 0, 0, 0 }, .{}, vec(-1, 0, 0));
    // An aim straight up asks for nothing along the ground: the way he goes, again.
    try expectNumbers(.{ 0, 3, 0, 1, 1, 0, 0, 0, 0 }, .{ .velocity = vec(3, 0, 0), .aim_direction = up }, ahead);
}

test "numbersInto: each action has its own number, in the enum's order" {
    const ahead: Vec = vec(0, 0, 1);
    try expectNumbers(.{ 0, 0, 1, 0, 1, 0, 0, 0, 0 }, .{ .action = .move }, ahead);
    try expectNumbers(.{ 0, 0, 1, 0, 0, 1, 0, 0, 0 }, .{ .action = .lie_on_back }, ahead);
    try expectNumbers(.{ 0, 0, 1, 0, 0, 0, 1, 0, 0 }, .{ .action = .lie_on_front }, ahead);
    try expectNumbers(.{ 0, 0, 1, 0, 0, 0, 0, 1, 0 }, .{ .action = .lie_on_side }, ahead);
    try expectNumbers(.{ 0, 0, 1, 0, 0, 0, 0, 0, 1 }, .{ .action = .dance }, ahead);
    // Every action has a number, and `number_count` counts them all.
    try expectEqual(number_count, 4 + std.enums.values(CharacterInput.Action).len);
    try expect(CharacterInput.Action.lie_on_back.isLie());
    try expect(CharacterInput.Action.lie_on_front.isLie());
    try expect(CharacterInput.Action.lie_on_side.isLie());
    try expect(!CharacterInput.Action.move.isLie());
    try expect(!CharacterInput.Action.dance.isLie());
}

test "numbersInto: a world turned with him in it reads the same" {
    const input: CharacterInput = .{ .velocity = vec(1.2, 0, -0.7), .aim_direction = vec(-0.6, 0, 0.8) };
    const forward: Vec = vec(0.28, 0, 0.96);
    var numbers: [number_count]f32 = undefined;
    numbersInto(input, forward, &numbers);
    // The speed and the unit facing are kept, so the four numbers are a turn of what was asked, not a scaling.
    try expectApproxEqAbs(@as(f32, 1.2 * 1.2 + 0.7 * 0.7), numbers[0] * numbers[0] + numbers[1] * numbers[1], 1.0e-5);
    try expectApproxEqAbs(@as(f32, 1), numbers[2] * numbers[2] + numbers[3] * numbers[3], 1.0e-5);
    for (1..12) |twelfths| {
        const sine, const cosine = sincosRad(_f32(twelfths) * tau / 12.0);
        const Turn = struct {
            fn aboutUp(v: Vec, s: f32, c: f32) Vec {
                return vec(c * v[0] + s * v[2], v[1], c * v[2] - s * v[0]);
            }
        };
        const turned: CharacterInput = .{
            .velocity = Turn.aboutUp(input.velocity, sine, cosine),
            .aim_direction = Turn.aboutUp(input.aim_direction.?, sine, cosine),
        };
        try expectNumbers(numbers, turned, Turn.aboutUp(forward, sine, cosine));
    }
}

test "courseInput: every phase in its order, at its length, sixty seconds for all" {
    // The course as it was asked for (robotgpu_plan.md, section 7), in seconds.
    const asked = [_]struct { CoursePhase, f32 }{
        .{ .stand, 2 },        .{ .walk, 6 },       .{ .walk_turning, 4 }, .{ .run, 6 },
        .{ .run_back, 5 },     .{ .stop, 3 },       .{ .lie, 5 },          .{ .get_up_running, 6 },
        .{ .run_a_circle, 8 }, .{ .stop_again, 3 }, .{ .dance, 10 },       .{ .stop_at_last, 2 },
    };
    const steps_a_second: usize = 240;
    var longest_first: f32 = 0;
    var shortest_first: f32 = floatMax(f32);
    for (0..48) |character| {
        // Each phase's length, counted from outside.
        var steps_in: [asked.len]usize = @splat(0);
        var last_index: usize = 0;
        for (0..60 * steps_a_second) |step| {
            const moment: CourseMoment = courseMoment(@intCast(character), _f32(step) / _f32(steps_a_second));
            const index: usize = @backingInt(moment.phase);
            try expect(index == last_index or index == last_index + 1);
            try expect(moment.seconds_in >= 0 and moment.seconds_in <= moment.phase_seconds);
            steps_in[index] += 1;
            last_index = index;
        }
        for (asked, steps_in, 0..) |phase_asked, steps, index| {
            const phase: CoursePhase, const seconds_asked: f32 = phase_asked;
            try expectEqual(phase, @as(CoursePhase, @fromBackingInt(@intCast(index))));
            const seconds: f32 = _f32(steps) / _f32(steps_a_second);
            try expectApproxEqAbs(seconds_asked, seconds, 0.1 * seconds_asked + 0.01);
        }
        const first: f32 = _f32(steps_in[1]) / _f32(steps_a_second);
        longest_first = @max(longest_first, first);
        shortest_first = @min(shortest_first, first);
    }
    // They do differ: the walks alone by a third of a second.
    try expect(longest_first - shortest_first > 0.3);
}

test "courseInput: where each phase goes, how fast, and an odd character's mirrored" {
    // 1.4, 3 and 2.5 m/s, each at most 15% more or less.
    var fastest_run: f32 = 0;
    var slowest_run: f32 = floatMax(f32);
    for (0..48) |index| {
        const character: u32 = @intCast(index);
        const left: f32 = if (index % 2 == 0) 1 else -1;
        // The middle of each phase, by the lengths asked for: no moment moves that far.
        try expectEqual(@as(f32, 0), length3(courseInput(character, 1).velocity));
        const walk: Vec = courseInput(character, 5).velocity;
        try expectApproxEqAbs(@as(f32, 1.4), walk[2], 0.15 * 1.4 + 1.0e-4);
        try expectApproxEqAbs(@as(f32, 0), walk[0], 1.0e-5);
        const run: Vec = courseInput(character, 15).velocity;
        try expectApproxEqAbs(@as(f32, 3), left * run[0], 0.15 * 3 + 1.0e-4);
        try expectApproxEqAbs(@as(f32, 0), run[2], 1.0e-5);
        const back: Vec = courseInput(character, 20).velocity;
        try expectApproxEqAbs(@as(f32, 0), length3(back + run), 1.0e-5);
        const up_running: Vec = courseInput(character, 34).velocity;
        try expectApproxEqAbs(@as(f32, 2.5), -left * up_running[0], 0.15 * 2.5 + 1.0e-4);
        fastest_run = @max(fastest_run, length3(run));
        slowest_run = @min(slowest_run, length3(run));
        // Halfway through its turn, the walk goes as much to the left as ahead, no slower.
        const turn_start: CourseMoment = courseMoment(character, 10);
        try expectEqual(CoursePhase.walk_turning, turn_start.phase);
        const halfway: f32 = 10 - turn_start.seconds_in + 0.5 * turn_start.phase_seconds;
        const turning: Vec = courseInput(character, halfway).velocity;
        try expectApproxEqAbs(left * turning[0], turning[2], 1.0e-4);
        try expectApproxEqAbs(length3(walk), length3(turning), 1.0e-5);

        // What he is asked to do, all along.
        const lies = [3]CharacterInput.Action{ .lie_on_back, .lie_on_front, .lie_on_side };
        try expectEqual(lies[index % 3], courseInput(character, 28.5).action);
        try expectEqual(@as(f32, 0), length3(courseInput(character, 28.5).velocity));
        try expectEqual(CharacterInput.Action.dance, courseInput(character, 53).action);
        for ([_]f32{ 0, 5, 10, 15, 20, 24.5, 34, 41, 46.5, 59, 60, 1000, -3 }) |seconds| {
            try expectEqual(CharacterInput.Action.move, courseInput(character, seconds).action);
        }
        // Outside its minute he is asked to stand.
        try expectEqual(@as(f32, 0), length3(courseInput(character, -3).velocity));
        try expectEqual(@as(f32, 0), length3(courseInput(character, 1000).velocity));
        try expectEqual(@as(f32, 0), courseMoment(character, -3).seconds_in);
        const ended: CourseMoment = courseMoment(character, 1000);
        try expectEqual(CoursePhase.stop_at_last, ended.phase);
        try expectEqual(ended.phase_seconds, ended.seconds_in);
    }
    try expect(fastest_run > 3.3 and slowest_run < 2.7);
}

test "courseInput: the circle is 4 m in radius, to the left" {
    for (0..48) |index| {
        const character: u32 = @intCast(index);
        const left: f32 = if (index % 2 == 0) 1 else -1;
        const inside: CourseMoment = courseMoment(character, 41);
        try expectEqual(CoursePhase.run_a_circle, inside.phase);
        const start: f32 = 41 - inside.seconds_in;
        // Where he would be, had he gone exactly as asked: more than half a circle, so its two farthest places are a
        // diameter apart.
        var places: [400]Vec = undefined;
        var place: Vec = splat(0);
        const step_seconds: f32 = inside.phase_seconds / _f32(places.len + 1);
        for (&places, 0..) |*kept, step| {
            kept.* = place;
            const middle: f32 = start + (_f32(step) + 0.5) * step_seconds;
            place += courseInput(character, middle).velocity * splat(step_seconds);
        }
        var widest: f32 = 0;
        for (places, 0..) |here, step| {
            for (places[0..step]) |there| {
                widest = @max(widest, distance(here, there));
            }
        }
        try expectApproxEqAbs(@as(f32, 8), widest, 0.01);
        // To the left: a little later he goes a little more that way.
        const early: Vec = courseInput(character, start + 1).velocity;
        const late: Vec = courseInput(character, start + 1.2).velocity;
        try expect(left * dot3(late, cross(up, early)) > 0.1);
    }
}
