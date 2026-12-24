//! steered_character_tutorial - every example in steered-character-tutorial.html, as real code that runs.
//!
//! The page shows no program that is not in here: each example is a test, and each of the page's code blocks names the
//! declaration it shows (`data-src`, `data-decl`), which `zig build doc-folds` fills in. An example that stops doing
//! what the text says of it fails here.
//!
//! Run them with `zig build test-steered_character_tutorial`; what they print, with `-Dtest-report=true`.

const std = @import("std");
const zm = @import("zm");
const zn = @import("zn");
const assets = @import("assets");
const character_input = @import("character_input.zig");
const matched_character = @import("matched_character.zig");
const motion_matching = @import("motion_matching.zig");
const report = @import("test_report.zig");
const robot_stream = @import("robot_stream.zig");

const Allocator = std.mem.Allocator;
const CharacterInput = character_input.CharacterInput;
const MatchedCharacter = matched_character.MatchedCharacter;
const Motions = matched_character.Motions;
const SearchHeap = motion_matching.SearchHeap;
const SteeringSettings = motion_matching.SteeringSettings;
const Together = robot_stream.Together;

const testing_allocator = std.testing.allocator;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqualStrings = std.testing.expectEqualStrings;

const Vec = zm.Vec;
const vec = zm.vec;
const distance = zm.distance;
const inf = zm.inf;
const tanh = zm.tanh;
const _f32 = zm._f32;

/// He plays for `seconds`, asked `input` all along, a step for every frame of a 60 Hz screen. Where his hips are then.
fn playFor(
    character: *MatchedCharacter,
    motions: *const Motions,
    heap: *SearchHeap,
    input: CharacterInput,
    seconds: u32,
) Vec {
    const frame_seconds: f32 = 1.0 / 60.0;
    for (0..60 * seconds) |_| {
        character.step(motions, heap, input, .{}, frame_seconds);
    }
    const hips: usize = motions.database.takes.items[0].roles.hips;
    return character.controller.global_positions[hips];
}

test "steered 1: a stick moves a character" {
    const gpa: Allocator = testing_allocator;
    // Two captures are all he knows: an actor who walks, and one who runs.
    const files = [_]matched_character.TakeFile{
        .{ .take = .{ .name = "walk", .use = .travel }, .bytes = assets.walk_bvh.bytes() },
        .{ .take = .{ .name = "run", .use = .travel }, .bytes = assets.run_bvh.bytes() },
    };
    var motions: Motions = try .init(gpa, &files, null);
    defer motions.deinit();
    var heap: SearchHeap = try motions.database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);

    // First he goes as the two actors did, and nothing else; then he is steered to what is asked.
    var walked_metres: [2]f32 = undefined;
    for ([_]f32{ 0, 1 }, &walked_metres) |share, *metres| {
        const steering: SteeringSettings = .{ .velocity_share = share, .turning_share = share };
        var character: MatchedCharacter = try .init(gpa, &motions, .{ .controller = .{ .steering = steering } });
        defer character.deinit(gpa);

        // The stick held ahead, for 1.2 m/s: a second to get going, then four that are measured.
        const walk: CharacterInput = .{ .velocity = vec(0, 0, 1.2) };
        const from: Vec = playFor(&character, &motions, &heap, walk, 1);
        const to: Vec = playFor(&character, &motions, &heap, walk, 4);
        metres.* = to[2] - from[2];

        // The stick let go of: two seconds to come to a stand, then ten of standing.
        const stand: CharacterInput = .{};
        const stopped: Vec = playFor(&character, &motions, &heap, stand, 2);
        const stands: Vec = playFor(&character, &motions, &heap, stand, 10);
        report.print("\n  steered {d}: {d:.2} m ahead in 4 s, and {d:.3} m gone in 10 s of standing\n", .{
            share,
            metres.*,
            distance(stands, stopped),
        });
        try expect(distance(stands, stopped) < 0.03);
    }
    // 4.8 m were asked. The actor who walks goes slower than that, and not quite straight ahead.
    try expect(walked_metres[0] > 2.5 and walked_metres[0] < 3.5);
    try expectApproxEqAbs(4.8, walked_metres[1], 0.05);
}

/// WHERE A FLOW PUSHES A POINT that is on its way from noise to one of two steps, +1 or -1, at a time from 0, all
/// noise, to 1, the step itself. A network learns this from examples; for two steps it can be written down.
fn pushToAStep(point: f32, time: f32) f32 {
    const time_left: f32 = 1 - time;
    // Which of the two is this point on its way to? 1 is surely the one, -1 surely the other, 0 nobody can tell yet.
    const leaning: f32 = tanh(point * time / (time_left * time_left));
    return (leaning - point) / time_left;
}

test "steered 2: the mean of two good steps is no step, and a flow takes one of them" {
    // Feet together, he may step off with the left foot or with the right: say +1 and -1. Both are good.
    const good_steps = [2]f32{ 1, -1 };

    // A NETWORK TAUGHT TO BE NEAR THEM ALL ends at the answer whose mean squared distance to them is least.
    var nearest_to_all: f32 = -1;
    var least_distance: f32 = inf(f32);
    for (0..201) |index| {
        const answer: f32 = -1 + 0.01 * _f32(index);
        var distance_sum: f32 = 0;
        for (good_steps) |step| {
            distance_sum += (answer - step) * (answer - step);
        }
        if (distance_sum < least_distance) {
            least_distance = distance_sum;
            nearest_to_all = answer;
        }
    }

    // A FLOW begins at noise, another each time, and is pushed four times.
    const looks: usize = 4;
    const draws: usize = 1000;
    const noise: zn.Rng = .init(1);
    var left_steps: u32 = 0;
    var right_steps: u32 = 0;
    for (0..draws) |draw| {
        var point: f32 = noise.normal(f32, @intCast(draw));
        for (0..looks) |look| {
            const time: f32 = _f32(look) / _f32(looks);
            point += pushToAStep(point, time) / _f32(looks);
        }
        left_steps += @intFromBool(point > 0.9);
        right_steps += @intFromBool(point < -0.9);
    }
    report.print("\n  nearest to both steps: {d:.2}. Of {d} draws, {d} step left and {d} right\n", .{
        nearest_to_all,
        draws,
        left_steps,
        right_steps,
    });
    try expect(@abs(nearest_to_all) < 0.011);
    try expect(left_steps + right_steps > 850);
    try expect(left_steps > 400 and right_steps > 400);
}

test "steered 3: he saves himself where his pose has left his leader's" {
    const together: Together = .{};
    // How far his pose is from his leader's before each decision, in metres. He is shoved at the fifth.
    const apart = [_]f32{ 0.03, 0.04, 0.04, 0.05, 0.13, 0.16, 0.15, 0.13, 0.10, 0.08, 0.06, 0.04 };
    // What he plays at each: h, his leader's motion, handed to him; s, saving himself, from noise.
    var played: [apart.len]u8 = undefined;
    var saves_himself: bool = false;
    const chunk_decisions: u32 = 3;
    var decisions_of_chunk: u32 = 0;
    for (apart, &played) |metres_apart, *letter| {
        const is_chunk_over: bool = decisions_of_chunk == chunk_decisions;
        const was_saving_himself: bool = saves_himself;
        saves_himself = together.savesHimself(was_saving_himself, metres_apart, is_chunk_over);
        // Whatever changes, he draws a fresh chunk at once: he does not wait for the end of the one he is in.
        const draws_a_chunk: bool = is_chunk_over or saves_himself != was_saving_himself;
        decisions_of_chunk = if (draws_a_chunk) 1 else decisions_of_chunk + 1;
        letter.* = if (saves_himself) 's' else 'h';
    }
    report.print("\n  what he plays: {s}\n", .{&played});
    // Two chunks of his own: the second because he was still off as the first ended, and whole, though he was back on
    // his leader's motion in the middle of it.
    try expectEqualStrings("hhhhsssssshh", &played);
}
