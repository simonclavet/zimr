//! robot_walker_tests - THE WALKER's TESTS AND THE CROWD's: robot_walker.zig, robot_walker_practice.zig
//!
//! WHY THEY LIVE HERE. A walker is tested in the small game that the crowd practises in; that game's file imports the
//! walker's, so the walker's own file cannot import the game. A file that imports both is a test file, above them.
//!
//!     zbuild test-robot_walker_tests                                      all of them
//!     zbuild test-robot_walker_tests "-Dtest-filter=networks measured" -Dtest-optimize=ReleaseFast -Dtest-report
//!                                                                         the game's own measure of a network, and of
//!                                                                         every player's file in zig-out/walkers

const std = @import("std");
const assets = @import("assets");
const zm = @import("zm");
const dynaflow = @import("robot_dynaflow.zig");
const dynaflow_learner = @import("robot_dynaflow_learner.zig");
const geno = @import("robot_geno.zig");
const jobs = @import("jobs.zig");
const matched_character = @import("matched_character.zig");
const motion_jobs = @import("motion_jobs.zig");
const page_heap = @import("page_heap.zig");
const practice = @import("robot_walker_practice.zig");
const rbt = @import("robot");
const report = @import("test_report.zig");
const robot_ground = @import("robot_ground.zig");
const robot_stream = @import("robot_stream.zig");
const robot_walker = @import("robot_walker.zig");
const track = @import("robot_track.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const Random = std.Random;
const eql = std.mem.eql;
const testing_allocator = std.testing.allocator;
const testing_io = std.testing.io;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;

const Quat = zm.Quat;
const Vec = zm.Vec;
const VecDouble = zm.VecDouble;
const splat = zm.splat;
const loadArr3 = zm.loadArr3;
const qmul = zm.qmul;
const quatFromAxisAngle = zm.quatFromAxisAngle;
const rotate = zm.rotate;
const storeArr3 = zm.storeArr3;
const vec = zm.vec;
const length3 = zm.length3;
const cosRad = zm.cosRad;
const sinRad = zm.sinRad;
const hypot = zm.hypot;
const tau = zm.tau;
const degFromRad = zm.degFromRad;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _i32 = zm._i32;

const Asked = practice.Asked;
const Column = robot_ground.Column;
const Course = practice.Course;
const Crowd = practice.Crowd;
const Hold = practice.Hold;
const HostForward = dynaflow_learner.HostForward;
const Judgement = practice.Judgement;
const Measures = practice.Measures;
const PageHeap = page_heap.PageHeap;
const Player = @import("robot_dynaflow_trainer.zig").Player;
const Round = practice.Round;
const Settings = robot_walker.Settings;
const SmallGame = practice.SmallGame;
const TakeFile = matched_character.TakeFile;
const Tally = practice.Tally;
const Walker = robot_walker.Walker;
const Worth = practice.Worth;
const frame_seconds: f32 = robot_stream.frame_seconds;
const goOn = practice.goOn;
const light_joints = robot_walker.light_joints;
const run_speed: f32 = practice.run_speed;
const told_width: usize = practice.told_width;
const walk_speed: f32 = practice.walk_speed;

/// Three minutes of a walk and a run, and a minute and a half of steps aside and back.
fn testTakes() [7]TakeFile {
    return .{
        .{ .take = .{ .name = "walk", .use = .travel }, .bytes = assets.starter_walk_from_3s.bytes() },
        .{ .take = .{ .name = "walk on", .use = .travel }, .bytes = assets.starter_walk_from_45s.bytes() },
        .{ .take = .{ .name = "run", .use = .travel }, .bytes = assets.starter_run_from_15s.bytes() },
        .{ .take = .{ .name = "run on", .use = .travel }, .bytes = assets.starter_run_from_120s.bytes() },
        .{ .take = .{ .name = "aside", .use = .travel }, .bytes = assets.aside_walk_from_148s.bytes() },
        .{ .take = .{ .name = "aside again", .use = .travel }, .bytes = assets.aside_walk_from_218s.bytes() },
        .{ .take = .{ .name = "aside at a run", .use = .travel }, .bytes = assets.aside_run_from_77s.bytes() },
    };
}

/// A game played and measured (`robot_walker_practice.play`).
fn play(game: *SmallGame, walker: *Walker, asked: []const Asked) !Measures {
    return practice.play(testing_io, game, walker, asked);
}

/// A game on `land` with `walker` in it, who has the say there that his settings give him.
fn gameWith(walker: *const Walker, land: SmallGame.Land) SmallGame {
    var game: SmallGame = .beginAt(land, .{ 0, 0 }, 0);
    game.walker = walker;
    return game;
}

/// A row of a table that was asked for, or of a check that failed.
fn printRow(measures: Measures, label: []const u8) void {
    var buffer: [1024]u8 = undefined;
    const row: []const u8 = measures.line(&buffer, label) catch "a row too long";
    report.print("{s}\n", .{row});
}

/// A walker with two walks and a run, made in a fraction of the time that all takes need.
fn testWalker(gpa: Allocator) !*Walker {
    const takes: [7]TakeFile = testTakes();
    return Walker.create(gpa, assets.geno_policy_ground.bytes(), takes[0..3], .{});
}

test "robot_walker: up and down stairs he stays behind the capsule, upright, and is never begun again" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    for ([_]f32{ walk_speed, run_speed }) |speed| {
        var game: SmallGame = gameWith(walker, .{ .stairs = 4 });
        const seconds: f32 = 11.5 / speed;
        const asked = [_]Asked{ .{ .seconds = 0.5 }, .{ .seconds = seconds, .velocity = vec(speed, 0, 0) } };
        const measures: Measures = try play(&game, walker, &asked);
        errdefer printRow(measures, "four stairs up and down");
        if (report.requested()) {
            report.print("\n", .{});
            printRow(measures, "four stairs up and down");
        }
        try expectEqual(0, measures.times_begun);
        try expectEqual(0, measures.low_frames);
        try expect(measures.away_sum / _f64(measures.frames) < 0.2);
        try expect(measures.most_away < 1);
    }
}

test "robot_walker: against a ledge that the capsule does not step up he stays below with it" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    for ([_]i32{ 2, 5 }) |blocks| {
        var game: SmallGame = gameWith(walker, .{ .ledge = blocks });
        walker.end();
        const running: Asked = .{ .seconds = 1, .velocity = vec(run_speed, 0, 0) };
        try goOn(&game, walker, running);
        // A second of it, pressed against the ledge.
        const one_frame: Asked = .{ .seconds = frame_seconds, .velocity = running.velocity };
        const frames: usize = 60;
        var heights: f32 = 0;
        for (0..frames) |_| {
            try goOn(&game, walker, one_frame);
            heights += walker.fromCapsule()[2];
        }
        const too_high: f32 = heights / _f32(frames);
        errdefer report.print("\n  before {d} blocks his hips are {d:.2} m too high\n", .{ blocks, too_high });
        if (report.requested()) {
            report.print("\n  before {d} blocks his hips are {d:.2} m too high\n", .{ blocks, too_high });
        }
        try expect(game.capsule.place[2] == 0);
        try expect(@abs(too_high) < 0.25);
    }
}

test "robot_walker: at something that he does not feel he stays with the capsule, though it is pushed to and fro" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    var game: SmallGame = gameWith(walker, .level);
    walker.end();
    const walking: Asked = .{ .seconds = 1, .velocity = vec(walk_speed, 0, 0) };
    try goOn(&game, walker, walking);
    // Two seconds of it. The game takes back each step that the capsule makes, but for 5 mm to and fro: 0.3 m/s.
    const place: VecDouble = game.capsule.place;
    var away: f32 = 0;
    const frames: usize = 120;
    for (0..frames) |frame| {
        game.step(walking, false);
        const is_out: bool = frame % 2 == 0;
        game.capsule.place = place;
        game.capsule.place[0] += if (is_out) 0.005 else 0;
        game.capsule.velocity = vec(if (is_out) 0.3 else -0.3, 0, 0);
        game.tellLand(walker);
        try walker.step(game.capsule, frame_seconds);
        away += if (frame < frames / 2) 0 else walker.metresAway();
    }
    away /= _f32(frames / 2);
    errdefer report.print("\n  he stands {d:.2} m from it\n", .{away});
    if (report.requested()) {
        report.print("\n  he stands {d:.2} m from it\n", .{away});
    }
    try expect(away < 0.25);
}

/// LEVEL LAND WITH A WALL ACROSS THE WAY, two metres ahead, and a gap in it as wide as one column: what the game's slim
/// capsule walks through. `heights` holds it.
const gap_land_bits: u5 = 6;
const GapHeights = [1 << (2 * gap_land_bits)]f32;
fn landWithAGap(
    heights: *GapHeights,
    blocks: i32,
    deep: i32,
) SmallGame.Land {
    const side: i32 = 1 << gap_land_bits;
    for (heights, 0..) |*height, index| {
        const along: i32 = _i32(index) & (side - 1);
        const across: i32 = _i32(index) >> gap_land_bits;
        const is_the_wall: bool = along >= 6 and along < 6 + deep and across != 0;
        height.* = if (is_the_wall) _f32(SmallGame.block) * _f32(blocks) else 0;
    }
    return .{ .hills = .{ .side_bits = gap_land_bits, .heights = heights } };
}

test "robot_walker: where the capsule fits between two walls he does too, though his shoulders are wider" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    var heights: GapHeights = undefined;
    const Gap = struct { blocks: i32, deep: i32, speed: f32 };
    const two_trunks: Gap = .{ .blocks = 9, .deep = 1, .speed = walk_speed };
    const lane_between_rocks: Gap = .{ .blocks = 9, .deep = 4, .speed = walk_speed };
    const stones_to_his_knees: Gap = .{ .blocks = 2, .deep = 1, .speed = walk_speed };
    const at_a_run: Gap = .{ .blocks = 9, .deep = 1, .speed = run_speed };
    for ([_]Gap{ two_trunks, lane_between_rocks, stones_to_his_knees, at_a_run }) |gap| {
        var game: SmallGame = gameWith(walker, landWithAGap(&heights, gap.blocks, gap.deep));
        walker.end();
        const ahead: Asked = .{ .seconds = 1.5 + 6 / gap.speed, .velocity = vec(gap.speed, 0, 0) };
        const measures: Measures = try play(&game, walker, &.{ .{ .seconds = 0.5 }, ahead });
        errdefer printRow(measures, "through a gap one column wide");
        if (report.requested()) {
            printRow(measures, "through a gap one column wide");
        }
        // The gap lies two metres on. Held there he was half a metre behind.
        try expect(game.capsule.place[0] > 5);
        try expect(measures.most_away < 0.35);
    }
}

test "robot_walker: he jumps against a wall and comes down at its foot, where the capsule is" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    // A wall just higher than a jump, over whose edge a leg can hang, and one far higher.
    for ([_]i32{ 6, 6, 6, 9 }, [_]f32{ 0.2, 0.3, 0.4, 0.3 }) |blocks, seconds| {
        var game: SmallGame = gameWith(walker, .{ .ledge = blocks });
        walker.end();
        const ahead: Vec = vec(run_speed, 0, 0);
        try goOn(&game, walker, .{ .seconds = 0.3 });
        try goOn(&game, walker, .{ .seconds = seconds, .velocity = ahead });
        try goOn(&game, walker, .{ .seconds = 1.5, .velocity = ahead, .jumps = true });
        try goOn(&game, walker, .{ .seconds = 0.5 });
        const too_high: f32 = walker.fromCapsule()[2];
        errdefer report.print("\n  at {d} blocks after {d:.1} s: {d:.2} m too high\n", .{ blocks, seconds, too_high });
        try expect(game.capsule.place[2] == 0);
        try expect(@abs(too_high) < 0.25);
        try expect(walker.metresAway() < 0.25);
    }
}

test "robot_walker: he walks off a ledge and does not hang on its edge" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    for ([_]f64{ 4.6, 4.7, 4.8, 4.9 }) |from| {
        var game: SmallGame = gameWith(walker, .{ .ledge = 5 });
        game.capsule.place[0] = from;
        game.capsule.place[2] = game.topAt(SmallGame.columnOf(game.capsule.place));
        walker.end();
        try goOn(&game, walker, .{ .seconds = 0.4 });
        var most_away: f32 = 0;
        var most_over: f32 = 0;
        for (0..120) |_| {
            try goOn(&game, walker, .{ .seconds = frame_seconds, .velocity = vec(-walk_speed, 0, 0) });
            most_away = @max(most_away, walker.metresAway());
            most_over = @max(most_over, walker.fromCapsule()[2]);
        }
        const told: []const u8 = "\n  from {d:.1} m: {d:.2} m away at most, and {d:.2} m too high\n";
        errdefer report.print(told, .{ from, most_away, most_over });
        if (report.requested()) {
            report.print(told, .{ from, most_away, most_over });
        }
        try expect(most_away < 0.5);
        try expect(most_over < 0.25);
        try expect(game.capsule.place[2] == 0);
    }
}

/// A run, a turn right about and one to the side: what parts the two the most.
const sharp_turns = [_]Asked{
    .{ .seconds = 0.5 },
    .{ .seconds = 1, .velocity = vec(run_speed, 0, 0) },
    .{ .seconds = 1, .velocity = vec(-run_speed, 0, 0), .facing = .{ -1, 0, 0, 0 } },
    .{ .seconds = 1, .velocity = vec(0, run_speed, 0), .facing = .{ 0, 1, 0, 0 } },
};

test "robot_walker: on the leash he keeps near a capsule that turns at a run, and is never begun again" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    // Pulled by four times his weight he is braked by the leash. By his weight alone he cannot run so: with half the
    // say the capsule slows down to him.
    for ([_]Settings{ .firm, .{} }, [_]f32{ 4, 1 }) |held, most_share| {
        walker.settings = held;
        walker.settings.help.most_share = most_share;
        var game: SmallGame = gameWith(walker, .level);
        const measures: Measures = try play(&game, walker, &sharp_turns);
        errdefer printRow(measures, "turns at a run");
        try expectEqual(0, measures.times_begun);
        // His hips are not quite where his centre of mass is.
        try expect(measures.most_away < walker.settings.leash_metres + 0.35);
    }
}

test "robot_walker: idle and turning on the spot stay calm" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    const Scenario = struct {
        name: []const u8,
        frames: usize,
        walk_frames: usize = 0,
        sweep_rad: f32 = 0,
        sweep_hz: f32 = 0,
        step_turn_rad: f32 = 0,
        step_every: usize = 0,
        max_cap_m: f32,
        max_away_m: f32,
    };
    const scenarios = [_]Scenario{
        .{ .name = "idle 4s", .frames = 240, .max_cap_m = 0.005, .max_away_m = 0.035 },
        .{
            .name = "bag sweep +-45 deg 5s",
            .frames = 300,
            .sweep_rad = 0.785,
            .sweep_hz = 0.45,
            .max_cap_m = 0.005,
            .max_away_m = 0.035,
        },
        .{
            .name = "turn 90/180 on spot 6s",
            .frames = 360,
            .step_turn_rad = 1.5708,
            .step_every = 90,
            .max_cap_m = 0.005,
            .max_away_m = 0.04,
        },
        .{
            .name = "walk 1s then stop+turn 4s",
            .frames = 240,
            .walk_frames = 60,
            .step_turn_rad = 1.5708,
            .step_every = 120,
            .max_cap_m = 0.04,
            .max_away_m = 0.045,
        },
    };
    for (scenarios) |sc| {
        var game: SmallGame = gameWith(walker, .level);
        walker.settings = .{ .still = .{} };
        walker.end();
        try goOn(&game, walker, .{ .seconds = 0.5 });
        if (sc.walk_frames > 0) {
            for (0..sc.walk_frames) |_| {
                try goOn(&game, walker, .{
                    .seconds = frame_seconds,
                    .velocity = vec(walk_speed, 0, 0),
                    .facing = .{ 1, 0, 0, 0 },
                });
            }
            // Let braking deceleration finish before checking steady turn-in-place hold.
            try goOn(&game, walker, .{ .seconds = 0.45 });
        }
        const start_cap: VecDouble = game.capsule.place;
        const start_hips_off: Vec = walker.fromCapsule();
        const start_hips: VecDouble = .{
            start_cap[0] + _f64(start_hips_off[0]),
            start_cap[1] + _f64(start_hips_off[1]),
            start_cap[2],
        };
        var max_cap_drift: f32 = 0;
        var max_hips_drift: f32 = 0;
        var max_away: f32 = 0;
        var away_sum: f64 = 0;
        var pull_sum: f64 = 0;
        var yaw: f32 = 0;
        for (0..sc.frames) |frame| {
            const elapsed: f32 = _f32(frame) * frame_seconds;
            if (sc.step_every > 0 and frame > 0 and frame % sc.step_every == 0) {
                yaw += sc.step_turn_rad;
            }
            const look_yaw: f32 = yaw + sc.sweep_rad * sinRad(elapsed * sc.sweep_hz * tau);
            const facing: Vec = vec(cosRad(look_yaw), sinRad(look_yaw), 0);
            try goOn(&game, walker, .{ .seconds = frame_seconds, .velocity = vec(0, 0, 0), .facing = facing });
            const cap_dx: f32 = _f32(game.capsule.place[0] - start_cap[0]);
            const cap_dy: f32 = _f32(game.capsule.place[1] - start_cap[1]);
            max_cap_drift = @max(max_cap_drift, hypot(cap_dx, cap_dy));
            const off: Vec = walker.fromCapsule();
            const hips_dx: f32 = _f32(game.capsule.place[0] + _f64(off[0]) - start_hips[0]);
            const hips_dy: f32 = _f32(game.capsule.place[1] + _f64(off[1]) - start_hips[1]);
            max_hips_drift = @max(max_hips_drift, hypot(hips_dx, hips_dy));
            const away: f32 = walker.metresAway();
            max_away = @max(max_away, away);
            away_sum += _f64(away);
            pull_sum += _f64(walker.pulledBy());
        }
        const final_cap: f32 = hypot(
            _f32(game.capsule.place[0] - start_cap[0]),
            _f32(game.capsule.place[1] - start_cap[1]),
        );
        const line: []const u8 =
            "\n  {s:<26} cap={d:4.1}cm(end {d:4.1}) | hips={d:4.1}cm | away={d:3.1}/{d:3.1}cm | pull={d:.2}\n";
        errdefer report.print(line, .{
            sc.name,
            100 * max_cap_drift,
            100 * final_cap,
            100 * max_hips_drift,
            100 * away_sum / _f64(sc.frames),
            100 * max_away,
            pull_sum / _f64(sc.frames),
        });
        if (report.requested()) {
            report.print(line, .{
                sc.name,
                100 * max_cap_drift,
                100 * final_cap,
                100 * max_hips_drift,
                100 * away_sum / _f64(sc.frames),
                100 * max_away,
                pull_sum / _f64(sc.frames),
            });
        }
        try expect(max_cap_drift <= sc.max_cap_m);
        try expect(max_away <= sc.max_away_m);
    }
    // Unhelped (`help.most_share = 0`) never applies the standing hold even when `.still` is set.
    var free_game: SmallGame = gameWith(walker, .level);
    walker.settings = .{ .leads_share = 1, .still = .{} };
    walker.settings.help.most_share = 0;
    walker.end();
    try goOn(&free_game, walker, .{ .seconds = 0.5 });
    try expectEqual(@as(f32, 0), walker.still_share);
    try expectEqual(@as(f32, 0), walker.pulledBy());
}

/// The jobs that a game gives to have a walker made: with room for the longest take and for all the rows.
const TestJobs = jobs.Registry(motion_jobs.job_kernels, .{ .max_input = 2 << 20, .max_output = 4 << 20 });

/// He, made a piece a step as a game makes him; how long each took is told with `-Dtest-report`.
fn madeByPieces(making: *Walker.Making, room: []u8) !*Walker {
    while (true) {
        // lint:off own-clock: a measurement's own timing, on the host
        const started: Io.Timestamp = Io.Clock.now(.awake, testing_io);
        const made: ?*Walker = try making.step(TestJobs, room);
        if (report.requested()) {
            const milliseconds: f64 = _f64(started.untilNow(testing_io, .awake).nanoseconds) * 1.0e-6;
            report.print("  a piece of {d:.2} ms\n", .{milliseconds});
        }
        if (made) |walker| {
            return walker;
        }
        try testing_io.sleep(.fromMilliseconds(5), .awake);
    }
}

test "robot_walker: made a piece a step, by jobs, he goes as one who was made at once" {
    const gpa: Allocator = testing_allocator;
    const takes: [7]TakeFile = testTakes();
    const at_once: *Walker = try testWalker(gpa);
    defer at_once.destroy();
    const room: []u8 = try gpa.alloc(u8, TestJobs.max_output);
    defer gpa.free(room);
    var making: Walker.Making = .{
        .gpa = gpa,
        .network = assets.geno_policy_ground.bytes(),
        .takes = takes[0..3],
        .settings = .{},
        .plays_from_file = true,
    };
    defer making.deinit();
    const by_pieces: *Walker = try madeByPieces(&making, room);
    defer by_pieces.destroy();
    const turning: usize = 1;
    const course: Course = .{ .label = "stairs", .land = .{ .stairs = 4 }, .speed = walk_speed };
    const one: Measures = try course.playWay(testing_io, at_once, turning);
    const other: Measures = try course.playWay(testing_io, by_pieces, turning);
    try expectEqual(one.pull_sum, other.pull_sum);
    try expectEqual(one.apart_sum, other.apart_sum);
    try expectEqual(one.first_seconds_sum, other.first_seconds_sum);
}

test "robot_walker: he takes little of a page's memory, and no more of it when he is begun anew" {
    const room: []u8 = try testing_allocator.alloc(u8, TestJobs.max_output);
    defer testing_allocator.free(room);
    var page: PageHeap = .{ .child = testing_allocator };
    const takes: [7]TakeFile = testTakes();
    var making: Walker.Making = .{
        .gpa = page.allocator(),
        .network = assets.geno_policy_ground.bytes(),
        .takes = &takes,
        .settings = .{},
        .plays_from_file = true,
    };
    defer making.deinit();
    const walker: *Walker = try madeByPieces(&making, room);
    defer walker.destroy();
    const made_bytes: usize = page.grown_bytes;
    var game: SmallGame = gameWith(walker, .level);
    const walking: Asked = .{ .seconds = 1.0 / 60.0, .velocity = vec(walk_speed, 0, 0) };
    try goOn(&game, walker, walking);
    const walking_bytes: usize = page.grown_bytes;
    report.print("  made he has taken {d:.1} MB, with his first step {d:.1} MB, {d:.1} MB of them in use\n", .{
        _f64(made_bytes) / (1 << 20),
        _f64(walking_bytes) / (1 << 20),
        _f64(page.live_bytes) / (1 << 20),
    });
    // MEASURED on Dec 29: 22.0 and 25.1 MB. That morning the game's page had grown by 68 MB for him and his files.
    try expect(made_bytes < 24 << 20);
    try expect(walking_bytes < 27 << 20);
    for (0..2) |_| {
        walker.end();
        for (0..30) |_| {
            try goOn(&game, walker, walking);
        }
    }
    try expectEqual(walking_bytes, page.grown_bytes);
}

test "robot_walker: given up while he is being made, wherever that is, he leaves nothing behind" {
    const gpa: Allocator = testing_allocator;
    const takes: [7]TakeFile = testTakes();
    const room: []u8 = try gpa.alloc(u8, TestJobs.max_output);
    defer gpa.free(room);
    // With one take: his network, what his body is built from, the body, the loader, the take asked for and read, its
    // rows, their tree asked for.
    for (0..9) |pieces| {
        const network: []const u8 = assets.geno_policy_ground.bytes();
        var making: Walker.Making = .{ .gpa = gpa, .network = network, .takes = takes[0..1], .settings = .{} };
        defer making.deinit();
        for (0..pieces) |_| {
            try expectEqual(null, try making.step(TestJobs, room));
            try testing_io.sleep(.fromMilliseconds(40), .awake);
        }
    }
}

test "robot_walker: over land the force takes him along, hardly lifts him, and lets his hips swing" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    const usual: f32 = (Settings{}).help.lifts_share;
    var pulls: [3]f64 = undefined;
    for ([3]f32{ 1, usual, usual }, [3]f32{ 0, 0, 0.05 }, &pulls) |lifts_share, swings_metres, *pull| {
        walker.settings = .firm;
        walker.settings.help.lifts_share = lifts_share;
        walker.settings.letSwing(swings_metres);
        var game: SmallGame = gameWith(walker, .level);
        const walking: Asked = .{ .seconds = 4, .velocity = vec(walk_speed, 0, 0) };
        const measures: Measures = try play(&game, walker, &.{ .{ .seconds = 0.5 }, walking });
        errdefer printRow(measures, "straight on");
        try expectEqual(0, measures.times_begun);
        try expectEqual(0, measures.low_frames);
        try expect(measures.most_away < 0.4);
        pull.* = measures.pull_sum / _f64(measures.frames);
    }
    const told: []const u8 = "\n  pulled by {d:.2} of his weight, lifted fully {d:.2}, with a free play {d:.2}\n";
    errdefer report.print(told, .{ pulls[1], pulls[0], pulls[2] });
    if (report.requested()) {
        report.print(told, .{ pulls[1], pulls[0], pulls[2] });
    }
    try expect(pulls[1] < 0.8 * pulls[0]);
    try expect(pulls[2] < 0.8 * pulls[1]);
}

test "robot_walker: with light joints the ground meets him more softly, and he has them as soon as they are asked for" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    const running: Asked = .{ .seconds = 6, .velocity = vec(run_speed, 0, 0) };
    var lands_with: [2]f64 = undefined;
    for ([2]?geno.Drive{ null, light_joints }, &lands_with) |drive, *weights| {
        walker.settings = .{ .drive = drive };
        var game: SmallGame = gameWith(walker, .level);
        const measures: Measures = try play(&game, walker, &.{ .{ .seconds = 0.5 }, running });
        errdefer printRow(measures, "straight on");
        try expectEqual(0, measures.times_begun);
        try expectEqual(0, measures.low_frames);
        // As he sets off at a run he is left behind for a moment, on the leash.
        try expect(measures.most_away < walker.settings.leash_metres + 0.35);
        weights.* = measures.landsWith();
        // The joints are changed on his way: he is begun again once, beside the capsule, and goes on.
        walker.settings.drive = if (drive == null) light_joints else null;
        try goOn(&game, walker, .{ .seconds = 1, .velocity = running.velocity });
        try expectEqual(2, walker.times_begun);
        try expect(walker.metresAway() < 0.4);
    }
    const told: []const u8 = "\n  the ground meets him with {d:.1} times his weight, with light joints {d:.1}\n";
    errdefer report.print(told, .{ lands_with[0], lands_with[1] });
    if (report.requested()) {
        report.print(told, .{ lands_with[0], lands_with[1] });
    }
    try expect(lands_with[1] < 0.8 * lands_with[0]);
}

test "robot_walker: where he leads the capsule stays with him, as calm as a walk, and comes where the keys say" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    for ([_]f32{ 1, 0 }) |most_share| {
        // By himself he walks on the joints that he learned with.
        walker.settings = .firm;
        walker.settings.leads_share = 1;
        walker.settings.help.most_share = most_share;
        var game: SmallGame = gameWith(walker, .level);
        const walking: Asked = .{ .seconds = 1, .velocity = vec(walk_speed, 0, 0) };
        const measures: Measures = try play(&game, walker, &.{ .{ .seconds = 0.5 }, walking, walking });
        errdefer printRow(measures, "led by him");
        try expectEqual(0, measures.times_begun);
        try expect(measures.most_away < 0.35);
        try expect(game.capsule.place[0] > 2);
        // A second more of it: in no step does the capsule speed up faster than a player's own keys have it.
        for (0..60) |_| {
            const before: Vec = game.capsule.velocity;
            try goOn(&game, walker, .{ .seconds = frame_seconds, .velocity = walking.velocity });
            const speeds_up: f32 = length3(game.capsule.velocity - before) / frame_seconds;
            try expect(speeds_up < 14 * walk_speed);
        }
    }
}

test "robot_walker: who is slower than the keys say is asked for more, and then keeps their speed better" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    var lacks_mps: [2]f64 = @splat(0);
    for (&lacks_mps, [_]f32{ 0, Settings.light.asks_more_share }) |*lacks, share| {
        // Held lightly he goes ahead, aside and slanting, and looks ahead all the time. The more he is turned upright
        // the slower he is: with four times the usual spring he lacks enough to tell what the asking does.
        walker.settings = .light;
        walker.settings.help.turning_frequency *= 2;
        walker.settings.catches = null;
        walker.settings.asks_more_share = share;
        for ([_]Vec{ vec(1, 0, 0), vec(0, 1, 0), vec(0.7, -0.7, 0) }) |way| {
            var game: SmallGame = gameWith(walker, .level);
            const walking: Asked = .{ .seconds = 1.5, .velocity = way * splat(walk_speed) };
            _ = try play(&game, walker, &.{ .{ .seconds = 0.5 }, walking });
            const from: VecDouble = game.capsule.place;
            const steps: usize = 180;
            for (0..steps) |_| {
                try goOn(&game, walker, .{ .seconds = frame_seconds, .velocity = walking.velocity });
            }
            const gone: VecDouble = game.capsule.place - from;
            const along: f64 = gone[0] * _f64(way[0]) + gone[1] * _f64(way[1]);
            lacks.* += walk_speed - along / (steps * frame_seconds);
        }
    }
    report.print("  {d:.2} m/s too slow; asked for it, {d:.2}\n", .{ lacks_mps[0] / 3, lacks_mps[1] / 3 });
    try expect(lacks_mps[1] < 0.8 * lacks_mps[0]);
}

test "robot_walker: after a turn right about nobody asks him for more than he has made by then" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    // All of the new wish due at once, and by as much as a body can.
    var shoots_past_mps: [2]f32 = @splat(0);
    for (&shoots_past_mps, [_]f32{ 1.0e6, Settings.light.due_mps2 }) |*shoots_past, due_mps2| {
        walker.settings = .light;
        walker.settings.due_mps2 = due_mps2;
        var game: SmallGame = gameWith(walker, .level);
        const ahead: Asked = .{ .seconds = 2, .velocity = vec(practice.run_speed, 0, 0) };
        _ = try play(&game, walker, &.{ .{ .seconds = 0.5 }, ahead });
        for (0..120) |_| {
            const back: Asked = .{ .seconds = frame_seconds, .velocity = -ahead.velocity, .facing = vec(-1, 0, 0) };
            try goOn(&game, walker, back);
            shoots_past.* = @max(shoots_past.*, -game.capsule.velocity[0] - practice.run_speed);
        }
    }
    const all_at_once: f32, const by_what_is_due: f32 = shoots_past_mps;
    report.print("  {d:.2} m/s past the speed asked, {d:.2} by what is due\n", .{ all_at_once, by_what_is_due });
    try expect(by_what_is_due < 0.7 * all_at_once);
}

test "robot_walker: turned right about at the run his leader's legs reach its feet, and he keeps his speed better" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    const paces = [_]f32{ 1, (Settings{}).most_pace };
    // The most that both of his leader's legs were too short for its feet at once; and what he made of it.
    var short_metres: [paces.len]f32 = @splat(0);
    var off_mps: [paces.len]f32 = @splat(0);
    for (paces, &short_metres, &off_mps) |most_pace, *short, *off| {
        walker.settings = .{ .most_pace = most_pace };
        var game: SmallGame = gameWith(walker, .level);
        try goOn(&game, walker, .{ .seconds = 0.5 });
        // To and fro. His leader has half a second to turn each time, and he has it to come to his speed.
        const turns: usize = 6;
        const turning_frames: usize = 30;
        const frames_a_way: usize = 90;
        const counted: f32 = _f32(turns * (frames_a_way - turning_frames));
        for (0..turns * frames_a_way) |frame| {
            const goes_back: bool = (frame / frames_a_way) % 2 == 1;
            const way: Vec = vec(if (goes_back) -1 else 1, 0, 0);
            const velocity: Vec = way * splat(practice.run_speed);
            try goOn(&game, walker, .{ .seconds = frame_seconds, .velocity = velocity, .facing = way });
            const left, const right = walker.mover.matched.controller.virtual_toes;
            const both_short: f32 = @min(left.leg_short_by, right.leg_short_by);
            short.* = @max(short.*, both_short);
            const has_turned: bool = frame % frames_a_way >= turning_frames;
            if (has_turned) {
                off.* += length3(game.velocityMissing()) / counted;
            }
        }
        report.print("  at most {d:.1} times as fast as captured: both legs up to {d:.2} m too short, " ++
            "{d:.2} m/s off\n", .{ most_pace, short.*, off.* });
    }
    try expect(short_metres[1] < 0.6 * short_metres[0]);
    try expect(off_mps[1] < off_mps[0]);
}

/// The character tipped over his feet to +x, stiff, with the speeds he has.
fn tipOver(fleet: *track.Fleet, angle_rad: f32) void {
    const data: *rbt.Data = &fleet.data[0];
    const tip: Quat = quatFromAxisAngle(vec(0, 1, 0), angle_rad);
    const root: Vec = loadArr3(data.joint_positions[0..3].*);
    const feet: Vec = vec(root[0], root[1], fleet.levelUnder(0));
    storeArr3(data.joint_positions[0..3], feet + rotate(tip, root - feet));
    @memcpy(data.joint_positions[3..7], &@as([4]f32, qmul(tip, data.joint_positions[3..7].*)));
    data.stage = .stale;
    rbt.forward(fleet.m, data);
}

test "robot_walker: who is about to fall is caught, and while he stands or walks no hand is there" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    for ([_]f32{ 30, 45, 60 }) |tipped| {
        for ([_]?Settings.Catch{ null, .{} }) |hand| {
            walker.settings = .light;
            walker.settings.catches = hand;
            const usual_hertz: f32 = walker.settings.help.turning_frequency;
            var game: SmallGame = gameWith(walker, .level);
            const walks: Asked = .{ .seconds = 2, .velocity = .{ practice.walk_speed, 0, 0, 0 } };
            _ = try play(&game, walker, &.{ .{ .seconds = 1 }, walks });
            const fleet: *track.Fleet = walker.show.?.fleet;
            const helped: *const track.Help = &fleet.options.task.help;
            try expect(helped.turning_frequency < 1.1 * usual_hertz);
            tipOver(fleet, tipped * tau / 360);
            const leaned: f32 = degFromRad(walker.leansRad());
            var most_hertz: f32 = 0;
            for (0..90) |_| {
                try goOn(&game, walker, .{ .seconds = frame_seconds });
                most_hertz = @max(most_hertz, helped.turning_frequency);
            }
            const leans: f32 = degFromRad(walker.leansRad());
            report.print("  leans {d:.0} degrees, {s}: helped at up to {d:.1} Hz, 1.5 s later leans {d:.0}\n", .{
                leaned,
                if (hand == null) "nobody there" else "caught",
                most_hertz,
                leans,
            });
            if (hand != null) {
                try expect(most_hertz > 2 * usual_hertz and leans < 20);
                try expectEqual(usual_hertz, helped.turning_frequency);
            } else {
                try expect(most_hertz == usual_hertz and leans > 30);
            }
        }
    }
}

test "robot_walker: far out in a world he goes as he goes in its middle" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    const asked = [_]Asked{ .{ .seconds = 0.2 }, .{ .seconds = 1, .velocity = vec(walk_speed, 0, 0) } };
    const corners = [_]Column{ .{ 0, 0 }, .{ 96_005, -64_011 } };
    const heights = [_]f64{ 0, 1234.5 };
    var hips_from_capsule: [2]Vec = undefined;
    for (&hips_from_capsule, corners, heights) |*from_capsule, corner, height| {
        var game: SmallGame = .beginAt(.{ .stairs = 2 }, corner, height);
        game.walker = walker;
        _ = try play(&game, walker, &asked);
        from_capsule.* = walker.fromCapsule();
    }
    const apart: f32 = length3(hips_from_capsule[1] - hips_from_capsule[0]);
    errdefer report.print("\n  32 km out: {d:.4} m from where he is in the middle\n", .{apart});
    try expect(apart < 0.05);
}

test "robot_walker: he starts with a key, jumps as the capsule does, and stands beside it wherever it is put" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    var game: SmallGame = gameWith(walker, .level);
    _ = try play(&game, walker, &.{.{ .seconds = 0.5 }});

    // A third of a second after the key is down he goes at half the speed asked, or faster.
    const starting: Asked = .{ .seconds = 1.0 / 3.0, .velocity = vec(walk_speed, 0, 0) };
    try goOn(&game, walker, starting);
    const speed: f32 = walker.show.?.fleet.data[0].joint_velocities[0];
    errdefer report.print("\n  {d:.2} m/s after a third of a second\n", .{speed});
    try expect(speed > 0.5 * walk_speed);

    // In the middle of a jump his hips are as much higher as the capsule is, to a third.
    try goOn(&game, walker, .{ .seconds = 1, .velocity = vec(walk_speed, 0, 0) });
    try goOn(&game, walker, .{ .seconds = 0.4, .velocity = vec(walk_speed, 0, 0), .jumps = true });
    const jumped: f32 = _f32(game.capsule.place[2]);
    const lag: f32 = @abs(walker.fromCapsule()[2]);
    errdefer report.print("\n  the capsule {d:.2} m up, he {d:.2} m from it\n", .{ jumped, lag });
    try expect(jumped > 1.5);
    try expect(lag < jumped / 3);
    try goOn(&game, walker, .{ .seconds = 1 });
    try expectEqual(1, walker.times_begun);

    // Put elsewhere by its game, he is there with it at once.
    game.capsule.place[0] += 300;
    try goOn(&game, walker, .{ .seconds = 0.1 });
    try expectEqual(2, walker.times_begun);
    try expect(walker.metresAway() < 0.2);
}

/// A WAY TO HOLD HIM, by its name in the measuring test.
const Held = struct { label: []const u8, settings: Settings };

/// THE LAST ONE IS A TRIAL OF HIS BALANCE, for a turn that soft no longer holds him upright: how much of the time he is
/// low tells how well he does it himself.
const measured_ways = [_]Held{
    .{ .label = "as he begins", .settings = .{} },
    .{ .label = "as he begins, on the joints that he learned with", .settings = .{ .drive = null } },
    .{ .label = "firmly", .settings = .firm },
    .{
        .label = "by at most his weight, and the capsule goes where he goes",
        .settings = he_leads: {
            var held: Settings = .{ .leads_share = 1 };
            held.help.most_share = 1;
            break :he_leads held;
        },
    },
    .{
        .label = "as he begins, but turned at 2 Hz",
        .settings = softly: {
            var held: Settings = .{};
            held.help.turning_frequency = 2;
            break :softly held;
        },
    },
};

/// ONE NETWORK's ROWS, a mean of five plays each with hardly different waits: one throw of the dice says little, 0.03
/// of his weight more or less, and two good networks lie no further apart than that. In each of `measured_ways`.
fn measureNetwork(gpa: Allocator, name: []const u8, network: []const u8) !void {
    const takes: [7]TakeFile = testTakes();
    const walker: *Walker = try .create(gpa, network, &takes, .{});
    defer walker.destroy();
    const hills: []f32 = try (robot_ground.Hills{}).make(gpa);
    defer gpa.free(hills);
    const courses: [6]Course = Course.all(.{ .side_bits = 6, .heights = hills });
    for (measured_ways) |held| {
        var by_course: [courses.len]Measures = @splat(.{});
        var by_way: [Course.way_count]Measures = @splat(.{});
        var sum: Measures = .{};
        for ([_]f32{ 0.58, 0.59, 0.6, 0.61, 0.62 }) |waits_share| {
            walker.settings = held.settings;
            walker.settings.waits_share = waits_share;
            for (courses, &by_course) |course, *of_course| {
                const all: Measures = try course.playAll(testing_io, walker, &by_way);
                of_course.add(all);
                sum.add(all);
            }
        }
        report.print("\n{s}, {s}:\n", .{ name, held.label });
        for (courses, by_course) |course, of_course| {
            printRow(of_course, course.label);
        }
        for (Course.way_labels, by_way) |label, of_way| {
            printRow(of_way, label);
        }
        printRow(sum, "all of it");
    }
}

/// NETWORKS TO MEASURE BESIDE THE GAME's OWN: a folder of players' files (`geno_trainer --judge-saved --player=`), each
/// under the name that its rows are to have. Where the folder is not there, the game's own is measured alone.
const measured_folder: []const u8 = "zig-out/walkers";

test "robot_walker: networks measured - the game's own and a folder's, held as he begins and in other ways" {
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const io: Io = testing_io;
    try measureNetwork(gpa, "the game's own", assets.geno_policy_ground.bytes());
    const opened: Io.Dir.OpenError!Io.Dir = Io.Dir.cwd().openDir(io, measured_folder, .{ .iterate = true });
    if (opened == error.FileNotFound) {
        return;
    }
    var folder: Io.Dir = try opened;
    defer folder.close(io);
    var files: Io.Dir.Iterator = folder.iterate();
    while (try files.next(io)) |file| {
        const network: []u8 = try folder.readFileAlloc(io, file.name, gpa, .unlimited);
        defer gpa.free(network);
        try measureNetwork(gpa, file.name, network);
    }
}

// =============================================================================
// The crowd that practises
// =============================================================================

/// A quarter of a crowd in each hold.
const every_hold = [_]Hold{
    Hold.looser.sharedBy(0.25),
    Hold.lighter.sharedBy(0.25),
    Hold.own_legs.sharedBy(0.25),
    Hold.none.sharedBy(0.25),
};

/// A small crowd for a test, with the game's network. Memory: `gpa` serves many threads.
fn testCrowd(gpa: Allocator, options: Crowd.Options) !*Crowd {
    const takes: [7]TakeFile = testTakes();
    return Crowd.init(gpa, assets.geno_policy_ground.bytes(), takes[0..3], options);
}

test "robot_walker_practice: whoever is answered with his own network's words goes as he goes by himself" {
    const gpa: Allocator = std.heap.smp_allocator;
    const network: []const u8 = assets.geno_policy_ground.bytes();
    const takes: [7]TakeFile = testTakes();
    const by_himself: *Walker = try .create(gpa, network, takes[0..3], Hold.looser.settings());
    defer by_himself.destroy();
    const answered: *Walker = try .createBeside(gpa, by_himself, Hold.looser.settings());
    defer answered.destroy();
    const widths: [4]u32 = by_himself.player.forward.widths;
    var forward: HostForward = try .init(gpa, widths[0], widths[1], widths[3]);
    defer forward.deinit(gpa);
    const row: []f32 = try gpa.alloc(f32, widths[0]);
    defer gpa.free(row);
    const choices: []f32 = try gpa.alloc(f32, widths[3]);
    defer gpa.free(choices);

    var first_game: SmallGame = .beginAt(.{ .stairs = 9 }, .{ 0, 0 }, 0);
    var second_game: SmallGame = first_game;
    first_game.walker = by_himself;
    second_game.walker = answered;
    const wishes = [_]Asked{
        .{ .seconds = 0.4 },
        .{ .seconds = 1.2, .velocity = .{ walk_speed, 0, 0, 0 } },
        .{ .seconds = 0.8, .velocity = .{ 0, run_speed, 0, 0 }, .facing = .{ 0, 1, 0, 0 }, .jumps = true },
    };
    var chunks: u32 = 0;
    for (wishes) |asked| {
        const frames: usize = @round(asked.seconds / frame_seconds);
        for (0..frames) |frame| {
            inline for (.{ &first_game, &second_game }, .{ by_himself, answered }) |game, walker| {
                game.step(asked, asked.jumps and frame == 0);
                game.tellLand(walker);
            }
            try by_himself.step(first_game.capsule, frame_seconds);
            var decides: bool = try answered.beginStep(second_game.capsule, frame_seconds);
            while (decides) {
                if (answered.ask(row)) {
                    forward.act(answered.player.weights, row, choices);
                    answered.answer(choices);
                    chunks += 1;
                }
                decides = answered.finishDecision();
            }
            try expectEqual(first_game.capsule.place, second_game.capsule.place);
            const own: []const Vec = by_himself.show.?.fleet.data[0].body_positions;
            for (own, answered.show.?.fleet.data[0].body_positions) |his, others| {
                try expectEqual(his, others);
            }
        }
    }
    // Three decisions of two frames each to a chunk, or fewer where something came between.
    try expect(chunks >= 24);
}

/// `course`'s `way` played by `walker` into `out`, on whichever thread this is.
fn playInto(course: Course, way: usize, walker: *Walker, out: *anyerror!Measures) void {
    out.* = course.playWay(testing_io, walker, way);
}

test "robot_walker_practice: walkers of one network, at the same time on their threads, go as each goes alone" {
    const gpa: Allocator = std.heap.smp_allocator;
    const io: Io = testing_io;
    const network: []const u8 = assets.geno_policy_ground.bytes();
    const takes: [7]TakeFile = testTakes();
    const first: *Walker = try .create(gpa, network, takes[0..3], Hold.looser.settings());
    defer first.destroy();
    var walkers: [3]*Walker = undefined;
    for (&walkers) |*walker| {
        walker.* = try .createBeside(gpa, first, Hold.looser.settings());
    }
    defer for (walkers) |walker| {
        walker.destroy();
    };
    const courses: [Judgement.course_count]Course = Course.all(.{ .side_bits = 0, .heights = &.{0} });
    const turning: usize = 1;
    var alone: [walkers.len]anyerror!Measures = undefined;
    for (walkers, &alone, 0..) |walker, *measures, course| {
        playInto(courses[course], turning, walker, measures);
    }
    var together: [walkers.len]anyerror!Measures = undefined;
    var group: Io.Group = .init;
    for (walkers, &together, 0..) |walker, *measures, course| {
        group.async(io, playInto, .{ courses[course], turning, walker, measures });
    }
    try group.await(io);
    for (alone, together) |one, other| {
        const by_himself: Measures = try one;
        const beside_others: Measures = try other;
        try expectEqual(by_himself.pull_sum, beside_others.pull_sum);
        try expectEqual(by_himself.apart_sum, beside_others.apart_sum);
        try expectEqual(by_himself.first_seconds_sum, beside_others.first_seconds_sum);
    }
}

test "robot_walker_practice: a round is the same whoever plays it, and goes on where the last one ended" {
    const gpa: Allocator = std.heap.smp_allocator;
    const io: Io = testing_io;
    var options: Crowd.Options = .{ .pupils = 16, .chunks = 3, .threads = 1, .spread = 0.1 };
    const alone: *Crowd = try testCrowd(gpa, options);
    defer alone.destroy();
    options.threads = 3;
    const together: *Crowd = try testCrowd(gpa, options);
    defer together.destroy();
    for (0..2) |_| {
        const asked_at: usize = alone.round.chunkCount() * alone.round.row_width;
        const last_asked: []f32 = try gpa.dupe(f32, alone.round.rows[asked_at..]);
        defer gpa.free(last_asked);
        try alone.play(io);
        try together.play(io);
        const names = [_][]const u8{ "rows", "choices", "log_probabilities", "scores", "carries" };
        inline for (names) |name| {
            const one: []const f32 = @field(alone.round, name);
            const other: []const f32 = @field(together.round, name);
            try expectEqualSlices(f32, one, other);
        }
        if (alone.rounds_played == 2) {
            try expectEqualSlices(f32, last_asked, alone.round.rows[0..last_asked.len]);
        }
    }
    // What was done is what the network says, and chance; and how likely that was.
    const table: *const Round = &alone.round;
    const layout: dynaflow.ChunkLayout = alone.first.player.layout;
    const means: []f32 = try gpa.alloc(f32, table.choice_width);
    defer gpa.free(means);
    alone.desks[0].forward.act(alone.weights(), table.rowOf(1, 5)[told_width..], means);
    try expectEqual(layout.outputWidth(), table.choice_width);
    const numbers: usize = layout.action_width;
    const choices: []const f32 = table.choicesOf(1, 5);
    var likely: f32 = 0;
    var tried: usize = 0;
    for (0..numbers) |number| {
        const off: f32 = choices[number] - means[number];
        for (1..layout.decisions) |decision| {
            const at: usize = decision * numbers + number;
            try expectApproxEqAbs(off, choices[at] - means[at], 1e-5);
        }
        // Chance leaves the spine, the neck and the head alone, which are the first joints, and the stiffnesses, which
        // come last.
        const is_a_limb: bool = number >= 21 and number < 69;
        try expectEqual(is_a_limb, off != 0);
        if (is_a_limb) {
            tried += 1;
            likely -= 0.5 * (off / 0.1) * (off / 0.1) + @log(@as(f32, 0.1)) + 0.5 * @log(@as(f32, tau));
        }
    }
    // Two legs and two arms of four joints each, three numbers a joint.
    try expectEqual(@as(usize, 48), tried);
    try expectApproxEqAbs(likely, table.log_probabilities[table.at(1, 5)], 0.02);
}

test "robot_walker_practice: whoever becomes as another is goes on as he does, to the bit, through falls too" {
    const gpa: Allocator = std.heap.smp_allocator;
    const io: Io = testing_io;
    const crowd: *Crowd = try testCrowd(gpa, .{
        .pupils = 8,
        .chunks = 10,
        .threads = 1,
        .spread = 0.3,
        .lessons = .{ .holds = &every_hold, .shortest_life = 2, .longest_life = 6 },
    });
    defer crowd.destroy();
    // Two seconds of chance: each has gone his own way, with a land, a wish and a leader of his own.
    for (0..2) |_| {
        try crowd.play(io);
    }
    const table: *const Round = &crowd.round;
    const next: usize = table.chunks;
    try expect(!eql(f32, table.rowOf(next, 0), table.rowOf(next, 1)));
    var twin: usize = 1;
    while (twin < crowd.pupils.len) : (twin += 2) {
        crowd.pupils[twin].becomeLike(&crowd.pupils[twin - 1]);
        @memcpy(table.rowOf(next, twin), table.rowOf(next, twin - 1));
    }
    // From here on nothing is left to chance but what each has drawn already, his wishes and his next lands.
    crowd.spreadAs(0);
    var falls: usize = 0;
    var begun: usize = 0;
    for (0..12) |_| {
        const before: u32 = crowd.pupils[6].walker.times_begun;
        try crowd.play(io);
        for (0..table.chunks) |chunk| {
            twin = 1;
            while (twin < crowd.pupils.len) : (twin += 2) {
                try expectEqualSlices(f32, table.rowOf(chunk, twin - 1), table.rowOf(chunk, twin));
                try expectEqual(table.scores[table.at(chunk, twin - 1)], table.scores[table.at(chunk, twin)]);
                falls += @intFromBool(table.carries[table.at(chunk, twin)] == 0);
            }
        }
        begun += crowd.pupils[6].walker.times_begun - before;
    }
    // By themselves they fall every few seconds, and lives end: all of that went alike too.
    try expect(falls > 0 and begun > 1);
}

test "robot_walker_practice: how much better than expected each chunk went - against sums done by hand" {
    var played: Round = try .init(testing_allocator, .{
        .stretches = 1,
        .chunks = 3,
        .row_width = 1,
        .choice_width = 1,
    });
    defer played.deinit(testing_allocator);
    // Three chunks: he falls in the second, and the third is another life, still going on.
    @memcpy(played.scores, &[_]f32{ 1, 2, 4 });
    @memcpy(played.carries, &[_]f32{ 0.5, 0, 0.5 });
    @memcpy(played.values, &[_]f32{ 10, 20, 30, 40 });
    played.compare(0.8);
    // The third: 4 and half of the 40 to come, for the 30 expected. The second: 2 for 20, and nothing after a fall. The
    // first: 1 and half of 20 for 10, and of the second's surprise 0.5 * 0.8.
    const third: f32 = 4 + 0.5 * 40 - 30;
    const second: f32 = 2 - 20;
    const first: f32 = 1 + 0.5 * 20 - 10 + 0.5 * 0.8 * second;
    const by_hand = [_]f32{ first, second, third };
    for (played.advantages, by_hand, played.returns, played.values[0..3]) |advantage, want, came, expected| {
        try expectApproxEqAbs(want, advantage, 1.0e-5);
        try expectApproxEqAbs(want + expected, came, 1.0e-5);
    }
    played.evenOut();
    var sum: f32 = 0;
    var squares: f32 = 0;
    for (played.advantages) |advantage| {
        sum += advantage;
        squares += advantage * advantage;
    }
    try expectApproxEqAbs(0, sum, 1.0e-5);
    try expectApproxEqAbs(3, squares, 1.0e-4);
}

test "robot_walker_practice: in pairs the second begins a stretch as the first, and does the opposite of his chance" {
    const gpa: Allocator = std.heap.smp_allocator;
    const io: Io = testing_io;
    const pupils: usize = 8;
    const crowd: *Crowd = try testCrowd(gpa, .{
        .pupils = pupils,
        .stretches = 3,
        .chunks = 2,
        .in_pairs = true,
        .threads = 2,
        .spread = 0.2,
        .lessons = .{ .holds = &every_hold, .shortest_life = 0.3, .longest_life = 1 },
    });
    defer crowd.destroy();
    // A pair in each hold.
    for (every_hold, 0..) |hold, pair| {
        for (crowd.pupils[2 * pair ..][0..2]) |pupil| {
            try expectEqual(pair, pupil.hold);
            try expectEqual(hold.settings(), pupil.walker.settings);
        }
    }
    const table: *const Round = &crowd.round;
    try expectEqual(@as(usize, 3 * pupils), table.stretches);
    const both: []f32 = try gpa.alloc(f32, 2 * table.choice_width);
    defer gpa.free(both);
    const means: []f32 = both[0..table.choice_width];
    const others_means: []f32 = both[table.choice_width..];
    for (0..3) |_| {
        try crowd.play(io);
        var went_on: usize = 0;
        var first: usize = 0;
        while (first < table.stretches) : (first += 2) {
            const other: usize = first + 1;
            const pupil: usize = first % pupils;
            try expectEqual(crowd.pupils[pupil].hold, crowd.pupils[pupil + 1].hold);
            try expectEqualSlices(f32, table.rowOf(0, first), table.rowOf(0, other));
            for (0..table.chunks) |chunk| {
                crowd.desks[0].forward.act(crowd.weights(), table.rowOf(chunk, first)[told_width..], means);
                crowd.desks[0].forward.act(crowd.weights(), table.rowOf(chunk, other)[told_width..], others_means);
                for (0..table.choice_width) |number| {
                    const did: f32 = table.choicesOf(chunk, first)[number] - means[number];
                    const other_did: f32 = table.choicesOf(chunk, other)[number] - others_means[number];
                    try expectApproxEqAbs(did, -other_did, 1.0e-4);
                }
            }
            // What he felt is kept, also of where the stretch ends.
            for (0..table.chunks + 1) |chunk| {
                crowd.desks[0].forward.act(crowd.weights(), table.rowOf(chunk, other)[told_width..], means);
                const felt: []const f32 = table.feelingsOf(chunk, other);
                try expectEqualSlices(f32, crowd.desks[0].forward.feelings(0), felt[0 .. felt.len - 1]);
                try expectEqual(@as(f32, 1), felt[felt.len - 1]);
            }
            // What they did parts them, and the next stretch goes on from where the first of them came.
            try expect(!eql(f32, table.rowOf(1, first), table.rowOf(1, other)));
            if (first + pupils < table.stretches) {
                const last: []const f32 = table.rowOf(table.chunks, first);
                went_on += @intFromBool(eql(f32, last, table.rowOf(0, first + pupils)));
            }
        }
        try expect(went_on >= pupils / 2);
    }
}

test "robot_walker_practice: a player's file of whoever has learned on - his weights, his joints, all else as it was" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.geno_policy_ground.bytes();
    var before: Player = try .read(gpa, bytes);
    defer before.deinit(gpa);
    const weights: []f32 = try gpa.dupe(f32, before.weights);
    defer gpa.free(weights);
    for (weights, 0..) |*weight, index| {
        weight.* += 0.001 * _f32(index % 7);
    }
    const written: []u8 = try Player.encodeLearned(gpa, bytes, weights, robot_walker.light_joints);
    defer gpa.free(written);
    var after: Player = try .read(gpa, written);
    defer after.deinit(gpa);
    try expectEqualSlices(f32, weights, after.weights);
    try expectEqual(robot_walker.light_joints, after.drive);
    try expectEqual(before.layout, after.layout);
    try expectEqual(before.shares, after.shares);
    try expectEqualSlices(u32, before.times_ahead, after.times_ahead);
    // And back in the joints of before, with his weights of before, he is the file that he was.
    const back: []u8 = try Player.encodeLearned(gpa, written, before.weights, before.drive);
    defer gpa.free(back);
    try expectEqualSlices(u8, bytes, back);
}

test "robot_walker_practice: with the last layer of one who practised a player says what that one says, to the bit" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.geno_policy_ground.bytes();
    var player: Player = try .readInPlace(gpa, bytes);
    defer player.deinit(gpa);
    var practised: Player = try .read(gpa, bytes);
    defer practised.deinit(gpa);
    const head_count: usize = practised.forward.headCount();
    for (practised.weights[practised.weights.len - head_count ..], 0..) |*weight, index| {
        // As its own file tells it, in bfloat16.
        weight.* = zm.bfloat16ToFloat(zm.floatToBfloat16(weight.* * (1 + 0.1 * _f32(index % 3))));
    }
    const widths: [4]u32 = practised.forward.widths;
    const head: []u8 = try Player.encodeHead(gpa, widths, practised.weights);
    defer gpa.free(head);
    try expect(head.len < 500_000);
    var prng: Random.DefaultPrng = .init(7);
    const reads: []f32 = try gpa.alloc(f32, widths[0]);
    defer gpa.free(reads);
    for (reads) |*number| {
        number.* = prng.random().floatNorm(f32);
    }
    const said: []f32 = try gpa.alloc(f32, 3 * widths[3]);
    defer gpa.free(said);
    const by_himself: []f32 = said[0..widths[3]];
    const by_practised: []f32 = said[widths[3]..][0..widths[3]];
    const with_head: []f32 = said[2 * widths[3] ..];
    player.forward.act(&.{}, reads, by_himself);
    practised.forward.act(practised.weights, reads, by_practised);
    try player.wearHead(head);
    player.forward.act(&.{}, reads, with_head);
    try expectEqualSlices(f32, by_practised, with_head);
    try expect(!eql(f32, by_himself, with_head));
    // A file that is no last layer of his is refused, and he goes on with the one that he has.
    try expectError(error.NotANetworkFile, player.wearHead(head[0 .. head.len - 1]));
    try expectError(error.BlockMissing, player.wearHead(bytes));
    player.forward.act(&.{}, reads, with_head);
    try expectEqualSlices(f32, by_practised, with_head);
    // And without it he is who he was.
    try player.wearHead(null);
    player.forward.act(&.{}, reads, with_head);
    try expectEqualSlices(f32, by_himself, with_head);
}

test "robot_walker_practice: crowd measured - decisions a second, and what each of them is worth" {
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const io: Io = testing_io;
    const gpa: Allocator = std.heap.smp_allocator;
    const threads: usize = std.Thread.getCpuCount() catch 1;
    const options: Crowd.Options = .{ .pupils = 32, .chunks = 16, .threads = threads };
    const crowd: *Crowd = try .init(gpa, assets.geno_policy_ground.bytes(), testTakes()[0..3], options);
    defer crowd.destroy();
    for (0..6) |_| {
        // lint:off own-clock: a measurement's own timing, on the host
        const started: Io.Timestamp = Io.Clock.now(.awake, io);
        try crowd.play(io);
        const seconds: f64 = _f64(started.untilNow(io, .awake).nanoseconds) * 1.0e-9;
        var all: Tally = .{};
        for (crowd.tallies[0..options.lessons.holds.len], options.lessons.holds) |tally, hold| {
            const decisions: f64 = _f64(@max(tally.decisions, 1));
            report.print("  {s:<8} {d:5} decisions, {d:3} falls, {d:.2} m/s off, pulled {d:.2}, turned {d:.2}:", .{
                hold.name,
                tally.decisions,
                tally.falls,
                tally.speed_off_sum / decisions,
                tally.pull_sum / decisions,
                tally.turn_sum / decisions,
            });
            inline for (Worth.part_names) |name| {
                report.print(" {s} {d:.3}", .{ name, @field(tally.worth, name) / decisions });
            }
            report.print("\n", .{});
            all.add(tally);
        }
        report.print("round of {d} decisions in {d:.0} ms on {d} threads: {d:.0} a second\n", .{
            all.decisions,
            seconds * 1000,
            threads,
            _f64(all.decisions) / seconds,
        });
    }
}
