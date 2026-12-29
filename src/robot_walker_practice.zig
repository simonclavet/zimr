//! robot_walker_practice - A GAME IN SMALL, WHERE A WALKER IS MEASURED, AND WHERE A CROWD OF THEM PRACTISES
//!
//!     Asked        what a player asks for a while: which way, how fast, looking where, with a jump or not
//!     SmallGame    a capsule that goes as it is asked, over level land, stairs, a ledge or hills
//!     Measures     how soon the player is where the keys want him, how hard the walker is held, how his feet slide
//!     Course       the lands and speeds that every network is measured on
//!     Crowd        many walkers (`robot_walker.Walker`), each in a game of his own, who try things out
//!
//! WHY HE PRACTISES IN THE GAME ITSELF. A network can learn from the physics' own slopes: how a joint's command would
//! have to change for his hips to go faster (`robot_track_gradient`). But a slope goes through one body and the force
//! that holds him, not through a capsule, a leash or a leader who waits; and in the night to Dec 29 what such lessons
//! measured did not come through into the game (examples/geno_lab/recipes/twenty_third_night/README.md). LEARNING BY
//! TRIAL needs no slope. He does a little otherwise than his network says, and what went better than expected is made
//! likelier. So the game itself can be the place where it goes better: the same capsule, the same keys, the same hold.
//!
//! A CROWD's ROUND (`Crowd.play`). Each pupil's player asks something else every second or so. Whenever a pupil is due
//! to choose his next three decisions, a tenth of a second of movement, he writes down what his network would read
//! (`Walker.ask`); the network answers eight of them at once, each answer is changed by a little chance
//! (`Options.spread`), and they do it (`Walker.answer`). After each decision it is counted what it was worth to a
//! player (`Prices`). A pupil who falls is begun again somewhere else, and what comes after the fall counts nothing:
//! that is what a fall costs. All of it stays in the round's rows (`Round`) for whoever learns from it
//! (`tools/walker_trainer.zig`).
//!
//! EVERY MOMENT TWICE (`Options.in_pairs`). How well a tenth of a second goes hangs on a hundred things, and what
//! chance did to his legs is the least of them. So the pupils go in pairs: before each stretch of a few chunks the
//! second is made the same as the first, to the bit (`Walker.becomeLike`), in the same moment of the same game. Then
//! one does what chance says, and the other the opposite of it. All that the two share - the land, the wish, how he
//! stood, what the critic had wrong - is the same in both, and falls out where one's worth is taken from the other's:
//! what is left is what chance did. A critic of their own learns to tell that early, from what the two feel
//! (`twin_critic.zig`, `Round.feelings`).
//!
//! COORDINATES are the walker's: z up, metres, places in the game's world in f64.

const std = @import("std");
const zm = @import("zm");
const zn = @import("zn");
const rbt = @import("robot");
const dynaflow = @import("robot_dynaflow.zig");
const dynaflow_learner = @import("robot_dynaflow_learner.zig");
const lab = @import("robot_lab.zig");
const last_layer = @import("last_layer.zig");
const matched_character = @import("matched_character.zig");
const robot_ground = @import("robot_ground.zig");
const robot_stream = @import("robot_stream.zig");
const robot_walker = @import("robot_walker.zig");
const track = @import("robot_track.zig");
const twin_critic = @import("twin_critic.zig");

const Allocator = std.mem.Allocator;
const Atomic = std.atomic.Value;
const Io = std.Io;
const indexOf = std.mem.indexOf;

const Vec = zm.Vec;
const VecDouble = zm.VecDouble;
const vec = zm.vec;
const vec_zero = zm.vec_zero;
const splat = zm.splat;
const clamp = zm.clamp;
const clampLength2 = zm.clampLength2;
const length3 = zm.length3;
const lerp = zm.lerp;
const assertf = zm.assertf;
const assertUnreachable = zm.assertUnreachable;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _u32 = zm._u32;
const roundi = zm.roundi;
const tau = zm.tau;
const trunci = zm.trunci;

const Capsule = robot_walker.Capsule;
const ChunkShow = lab.ChunkShow;
const Column = robot_ground.Column;
const HostForward = dynaflow_learner.HostForward;
const Settings = robot_walker.Settings;
const TakeFile = matched_character.TakeFile;
const Walker = robot_walker.Walker;
const told_columns: i32 = robot_walker.told_columns;
const frame_seconds: f32 = robot_stream.frame_seconds;

/// WHAT A PLAYER ASKS for a while: to go at `velocity`, looking along `facing`, and to jump as it begins.
pub const Asked = struct {
    seconds: f32,
    velocity: Vec = vec_zero,
    facing: Vec = .{ 1, 0, 0, 0 },
    jumps: bool = false,
};

/// The game's walk and its run, in m/s.
pub const walk_speed: f32 = 3.78;
pub const run_speed: f32 = 6.16;

/// The frames that one of his steps takes, about: he makes 2.5 in a second.
const step_frames: usize = 24;

/// A GAME, as far as a walker knows one: a capsule that goes as it is asked within a tenth of a second and slower
/// uphill, takes a step of one block up or down, stops at a higher one, jumps, and falls.
pub const SmallGame = struct {
    land: Land,
    /// Where column 0, 0 of the land lies in the game's world, in blocks along x and y, and how high it is.
    corner: Column = .{ 0, 0 },
    height: f64 = 0,
    capsule: Capsule = .{ .place = .{ 0, 0, 0 } },
    /// How steep the last metre and a half went up.
    grade: f32 = 0,
    /// Who has a say in where the capsule goes, by his own settings (`Walker.leadCapsule`). Without him it goes as it
    /// is asked, which only a walker whose `leads_share` is 0 reckons with.
    walker: ?*const Walker = null,

    /// Level land; stairs up along x, two blocks deep each, a landing, and as many down; a ledge across x, so many
    /// blocks high; or a field's hills.
    pub const Land = union(enum) { level, stairs: i32, ledge: i32, hills: robot_ground.Field };
    pub const block: f64 = 1.0 / 3.0;
    /// How many times the gap to the speed asked the soles close in a second, and what they give at most, in m/s2.
    const soles_grip: f32 = 11.2;
    const most_acceleration: f32 = 30;

    pub fn beginAt(land: Land, corner: Column, height: f64) SmallGame {
        var game: SmallGame = .{ .land = land, .corner = corner, .height = height };
        const x: f64 = block * (_f64(corner[0]) + 0.5);
        const y: f64 = block * (_f64(corner[1]) + 0.5);
        game.capsule = .{ .place = .{ x, y, 0 }, .facing = .{ 1, 0, 0, 0 } };
        game.capsule.place[2] = game.topAt(columnOf(game.capsule.place));
        return game;
    }

    pub fn columnOf(place: VecDouble) Column {
        return .{ @floor(place[0] / block), @floor(place[1] / block) };
    }

    pub fn topAt(game: *const SmallGame, column: Column) f64 {
        const here: Column = .{ column[0] - game.corner[0], column[1] - game.corner[1] };
        return game.height + switch (game.land) {
            .level => 0,
            .hills => |field| _f64(field.heightAt(here)),
            .ledge => |blocks| if (here[0] >= 6) block * _f64(blocks) else 0,
            .stairs => |steps| of_the_stairs: {
                const run_up: i32 = 6;
                const landing: i32 = 8;
                const gone: i32 = here[0] - run_up;
                const up: i32 = @divFloor(gone, 2) + 1;
                const down: i32 = 2 * steps - @divFloor(gone - landing, 2);
                break :of_the_stairs block * _f64(clamp(@min(up, down), 0, steps));
            },
        };
    }

    /// One step of the physics, a sixtieth of a second.
    pub fn step(game: *SmallGame, asked: Asked, jumps: bool) void {
        const seconds: f32 = frame_seconds;
        const capsule: *Capsule = &game.capsule;
        const uphill_share: f32 = @max(0.45, 1 / (1 + 0.75 * game.grade));
        const flies: bool = jumps or capsule.is_in_the_air;
        capsule.facing = asked.facing;
        capsule.wanted_velocity = asked.velocity * splat(if (flies) 0.52 else uphill_share);
        const level: Vec = vec(capsule.velocity[0], capsule.velocity[1], 0);
        const missing: Vec = capsule.wanted_velocity - level;
        const grip: f32 = if (capsule.is_in_the_air) 3.5 else soles_grip;
        var goes: Vec = level + clampLength2(missing * splat(seconds * grip), 0, most_acceleration * seconds);
        if (game.walker) |walker| {
            goes = walker.leadCapsule(.{
                .place = capsule.place,
                .velocity = level,
                .keys_velocity = goes,
                .seconds = seconds,
            });
        }
        var next: VecDouble = capsule.place;
        next[0] += _f64(goes[0] * seconds);
        next[1] += _f64(goes[1] * seconds);
        const highest_step: f64 = if (flies) 0 else 0.45;
        const is_a_wall: bool = game.topAt(columnOf(next)) - capsule.place[2] > highest_step;
        if (is_a_wall) {
            next = capsule.place;
            goes = vec_zero;
        }
        const top: f64 = game.topAt(columnOf(next));
        const is_a_drop: bool = capsule.place[2] - top > highest_step;
        const metres: f32 = length3(goes) * seconds;
        const kept_share: f32 = @exp(-metres / 1.4 - (if (metres < 0.001) 2 * seconds else 0));
        const rise: f32 = if (flies or is_a_drop) 0 else _f32(top - capsule.place[2]);
        game.grade = clamp(game.grade * kept_share + rise / 1.4, 0, 2);
        var upward: f32 = if (jumps) 9.6 else capsule.velocity[2];
        capsule.is_in_the_air = flies or is_a_drop;
        if (capsule.is_in_the_air) {
            upward -= 24 * seconds;
            next[2] += _f64(upward * seconds);
        }
        const stands: bool = !capsule.is_in_the_air or next[2] <= top;
        if (stands) {
            capsule.is_in_the_air = false;
            next[2] = top;
            upward = 0;
        }
        capsule.place = next;
        capsule.velocity = vec(goes[0], goes[1], upward);
    }

    /// What the capsule's velocity over the ground lacks of the one that it is asked for, and how much that is, in m/s.
    pub fn velocityMissing(game: *const SmallGame) Vec {
        const missing: Vec = game.capsule.wanted_velocity - game.capsule.velocity;
        return vec(missing[0], missing[1], 0);
    }

    pub fn speedOff(game: *const SmallGame) f32 {
        return length3(game.velocityMissing());
    }

    /// The land about the capsule, told to `walker`.
    pub fn tellLand(game: *const SmallGame, walker: *Walker) void {
        const middle: Column = columnOf(game.capsule.place);
        var y: i32 = middle[1] - told_columns;
        while (y <= middle[1] + told_columns) : (y += 1) {
            var x: i32 = middle[0] - told_columns;
            while (x <= middle[0] + told_columns) : (x += 1) {
                walker.setTop(.{ x, y }, game.topAt(.{ x, y }));
            }
        }
    }
};

/// WHAT IS MEASURED OF A WALKER while a game is played.
pub const Measures = struct {
    frames: u32 = 0,
    away_sum: f64 = 0,
    most_away: f32 = 0,
    /// How far his leader is from over the capsule, at the body's own moment.
    leader_away_sum: f64 = 0,
    most_leader_away: f32 = 0,
    pull_sum: f64 = 0,
    most_pull: f32 = 0,
    turn_sum: f64 = 0,
    /// How hard the ground pushed him up at most in one step.
    most_borne: f32 = 0,
    /// HOW HARD HE LANDS: how many times his weight the ground bears as it meets him after a step without it, summed
    /// over those landings; and what it bore the frame before.
    landing_sum: f64 = 0,
    landings: u32 = 0,
    borne_before: f32 = 1,
    apart_sum: f64 = 0,
    most_apart: f32 = 0,
    /// How fast his feet go over the ground that they touch, summed over those that touch it (`track.QualityStep`),
    /// and how fast his leader's do.
    slide_sum: f64 = 0,
    feet_down: u32 = 0,
    leaders_slide_sum: f64 = 0,
    leaders_feet_down: u32 = 0,
    /// HOW SOON THE PLAYER IS WHERE HIS KEYS ASK HIM TO BE: of what each wish to go somewhere asks for in its first
    /// second, how much of the way the capsule makes, summed over the wishes. The camera goes with the capsule.
    first_seconds_sum: f64 = 0,
    wishes: u32 = 0,
    /// AND HOW EXACTLY HE KEEPS TO WHAT THEY ASK, once that second is over: how fast the capsule goes otherwise than
    /// asked, over the ground, summed over those frames, in m/s.
    speed_off_sum: f64 = 0,
    steady_frames: u32 = 0,
    /// THE SAME WITHOUT THE SWING OF EACH STEP: whoever runs is slowed by every foot that he puts down, pushes off with
    /// it again, and sways over it. How fast the capsule goes otherwise than asked on average over `step_frames`.
    step_off_sum: f64 = 0,
    /// Frames with his head under a metre over the land he stands on.
    low_frames: u32 = 0,
    /// Frames in which he leans so far that the hand is there (`Settings.Catch`).
    caught_frames: u32 = 0,
    times_begun: u32 = 0,
    decide_milliseconds: f64 = 0,
    longest_milliseconds: f64 = 0,
    decisions: u32 = 0,

    pub fn note(measures: *Measures, walker: *const Walker) void {
        const show: *const ChunkShow = &walker.show.?;
        const fleet: *const track.Fleet = show.fleet;
        const away: f32 = walker.metresAway();
        const leader_hips: []const f32 = show.following.?.slot.pose(fleet.frame[0])[0..3];
        const body_seconds: f32 = show.decision_seconds - show.owed_seconds;
        const leader_way: Vec =
            vec(leader_hips[0], leader_hips[1], leader_hips[2]) - walker.capsuleIn(body_seconds);
        const leader_away: f32 = length3(vec(leader_way[0], leader_way[1], 0));
        measures.frames += 1;
        measures.away_sum += _f64(away);
        measures.most_away = @max(measures.most_away, away);
        measures.leader_away_sum += _f64(leader_away);
        measures.most_leader_away = @max(measures.most_leader_away, leader_away);
        measures.pull_sum += _f64(walker.pulledBy());
        measures.most_pull = @max(measures.most_pull, walker.pulledBy());
        measures.turn_sum += _f64(walker.turnedBy());
        const borne: f32 = walker.borneByGround();
        measures.most_borne = @max(measures.most_borne, borne);
        const has_landed: bool = measures.borne_before < 0.05 and borne > 0.05;
        if (has_landed) {
            measures.landing_sum += _f64(borne);
            measures.landings += 1;
        }
        measures.borne_before = borne;
        measures.apart_sum += _f64(fleet.poseApart(0));
        measures.most_apart = @max(measures.most_apart, fleet.poseApart(0));
        measures.slide_sum += _f64(fleet.quality[0].slip_speed_sum);
        measures.feet_down += fleet.quality[0].contacts;
        measures.leaders_slide_sum += _f64(fleet.quality[0].reference_slip_speed_sum);
        measures.leaders_feet_down += fleet.quality[0].reference_contacts;
        measures.low_frames += @intFromBool(walker.headHeight() < 1);
        const is_caught: bool = if (walker.settings.catches) |hand| walker.leansRad() > hand.from_rad else false;
        measures.caught_frames += @intFromBool(is_caught);
    }

    pub fn add(measures: *Measures, more: Measures) void {
        measures.frames += more.frames;
        measures.away_sum += more.away_sum;
        measures.most_away = @max(measures.most_away, more.most_away);
        measures.leader_away_sum += more.leader_away_sum;
        measures.most_leader_away = @max(measures.most_leader_away, more.most_leader_away);
        measures.pull_sum += more.pull_sum;
        measures.most_pull = @max(measures.most_pull, more.most_pull);
        measures.turn_sum += more.turn_sum;
        measures.most_borne = @max(measures.most_borne, more.most_borne);
        measures.landing_sum += more.landing_sum;
        measures.landings += more.landings;
        measures.apart_sum += more.apart_sum;
        measures.most_apart = @max(measures.most_apart, more.most_apart);
        measures.slide_sum += more.slide_sum;
        measures.feet_down += more.feet_down;
        measures.leaders_slide_sum += more.leaders_slide_sum;
        measures.leaders_feet_down += more.leaders_feet_down;
        measures.first_seconds_sum += more.first_seconds_sum;
        measures.wishes += more.wishes;
        measures.speed_off_sum += more.speed_off_sum;
        measures.steady_frames += more.steady_frames;
        measures.step_off_sum += more.step_off_sum;
        measures.low_frames += more.low_frames;
        measures.caught_frames += more.caught_frames;
        measures.times_begun += more.times_begun;
        measures.decide_milliseconds += more.decide_milliseconds;
        measures.longest_milliseconds = @max(measures.longest_milliseconds, more.longest_milliseconds);
        measures.decisions += more.decisions;
    }

    /// As how many times his weight the ground meets him, on average, when he has been off it.
    pub fn landsWith(measures: Measures) f64 {
        return measures.landing_sum / _f64(@max(measures.landings, 1));
    }

    /// All of it as one line of text, in `buffer`.
    pub fn line(
        measures: Measures,
        buffer: []u8,
        label: []const u8,
    ) Io.Writer.Error![]const u8 {
        const frames: f64 = _f64(@max(measures.frames, 1));
        var text: Io.Writer = .fixed(buffer);
        try text.print("  {s:<20} {d:5.1} s: first second {d:3.0} %, then {d:.2} m/s off, {d:.2} over a step; ", .{
            label,
            frames * _f64(frame_seconds),
            100 * measures.first_seconds_sum / _f64(@max(measures.wishes, 1)),
            measures.speed_off_sum / _f64(@max(measures.steady_frames, 1)),
            measures.step_off_sum / _f64(@max(measures.steady_frames, 1)),
        });
        try text.print("{d:4.1} cm away {d:3.0} most, leader {d:4.1} {d:3.0}; ", .{
            100 * measures.away_sum / frames,
            100 * measures.most_away,
            100 * measures.leader_away_sum / frames,
            100 * measures.most_leader_away,
        });
        try text.print("pulled {d:.2} {d:4.1}, turned {d:.2} m, borne {d:4.1}, lands with {d:.1}; ", .{
            measures.pull_sum / frames,
            measures.most_pull,
            measures.turn_sum / frames,
            measures.most_borne,
            measures.landsWith(),
        });
        try text.print("apart {d:4.1} cm {d:3.0}; ", .{
            100 * measures.apart_sum / frames,
            100 * measures.most_apart,
        });
        try text.print("feet slide {d:3.0} cm/s, leader's {d:3.0}; low {d:.1} %, caught {d:.1} %; begun again {d}; ", .{
            100 * measures.slide_sum / _f64(@max(measures.feet_down, 1)),
            100 * measures.leaders_slide_sum / _f64(@max(measures.leaders_feet_down, 1)),
            100 * _f64(measures.low_frames) / frames,
            100 * _f64(measures.caught_frames) / frames,
            measures.times_begun,
        });
        try text.print("{d:.2} ms a decision {d:.0} most", .{
            measures.decide_milliseconds / _f64(@max(measures.decisions, 1)),
            measures.longest_milliseconds,
        });
        return text.buffered();
    }
};

/// The game goes on as `asked`, and the walker with it: a drawn frame is a step of its physics.
pub fn goOn(game: *SmallGame, walker: *Walker, asked: Asked) !void {
    const frames: usize = @round(asked.seconds / frame_seconds);
    for (0..frames) |frame| {
        game.step(asked, asked.jumps and frame == 0);
        game.tellLand(walker);
        try walker.step(game.capsule, frame_seconds);
    }
}

/// A game played with a walker behind its capsule, and measured: as `asked`, one after another. `io` tells the time.
pub fn play(io: Io, game: *SmallGame, walker: *Walker, asked: []const Asked) !Measures {
    var measures: Measures = .{};
    walker.end();
    walker.times_begun = 0;
    const a_second: usize = @round(1 / frame_seconds);
    var missed: Vec = vec_zero;
    for (asked) |one| {
        const frames: usize = @round(one.seconds / frame_seconds);
        const from: VecDouble = game.capsule.place;
        const speed: f32 = length3(one.velocity);
        for (0..frames) |frame| {
            game.step(one, one.jumps and frame == 0);
            const has_had_its_second: bool = speed > 0 and frame + 1 == a_second;
            if (has_had_its_second) {
                const way: VecDouble = game.capsule.place - from;
                const along: f64 = way[0] * _f64(one.velocity[0]) + way[1] * _f64(one.velocity[1]);
                measures.first_seconds_sum += along / _f64(speed * speed);
                measures.wishes += 1;
            }
            const is_steady: bool = speed > 0 and frame >= a_second;
            if (is_steady) {
                measures.speed_off_sum += _f64(game.speedOff());
                measures.steady_frames += 1;
                missed += game.velocityMissing();
                const steady: usize = frame + 1 - a_second;
                if (steady % step_frames == 0 or frame + 1 == frames) {
                    measures.step_off_sum += _f64(length3(missed));
                    missed = vec_zero;
                }
            }
            game.tellLand(walker);
            // lint:off own-clock: a measurement's own timing, on the host
            const started: Io.Timestamp = Io.Clock.now(.awake, io);
            try walker.step(game.capsule, frame_seconds);
            const milliseconds: f64 = _f64(started.untilNow(io, .awake).nanoseconds) * 1.0e-6;
            const has_decided: bool = walker.show.?.owed_seconds < 0.5 * frame_seconds;
            if (has_decided) {
                measures.decisions += 1;
                measures.decide_milliseconds += milliseconds;
                measures.longest_milliseconds = @max(measures.longest_milliseconds, milliseconds);
            }
            measures.note(walker);
        }
    }
    measures.times_begun = walker.times_begun - 1;
    return measures;
}

/// THE COURSES he is measured on: a land and a speed, and on each he goes straight on, turns, strafes, jumps, and turns
/// right about.
pub const Course = struct {
    label: []const u8,
    land: SmallGame.Land,
    speed: f32,

    /// The ways that it is played in, one after the other.
    pub const way_labels = [_][]const u8{ "straight on", "turning", "strafing", "jumping", "right about" };
    pub const way_count: usize = way_labels.len;

    /// THE COURSES THAT EVERY NETWORK IS MEASURED ON: level land, nine stairs and `hills`, at the game's walk and at
    /// its run.
    pub fn all(hills: robot_ground.Field) [6]Course {
        return .{
            .{ .label = "level, the walk", .land = .level, .speed = walk_speed },
            .{ .label = "level, the run", .land = .level, .speed = run_speed },
            .{ .label = "stairs, the walk", .land = .{ .stairs = 9 }, .speed = walk_speed },
            .{ .label = "stairs, the run", .land = .{ .stairs = 9 }, .speed = run_speed },
            .{ .label = "hills, the walk", .land = .{ .hills = hills }, .speed = walk_speed },
            .{ .label = "hills, the run", .land = .{ .hills = hills }, .speed = run_speed },
        };
    }

    /// One of the ways, played with the walker's own settings: where he leads, the game's capsule goes by him.
    pub fn playWay(course: Course, io: Io, walker: *Walker, way: usize) !Measures {
        const ahead: Vec = vec(course.speed, 0, 0);
        const aside: Vec = vec(0, course.speed, 0);
        const slanting: Vec = vec(0.7 * course.speed, -0.7 * course.speed, 0);
        const straight = [_]Asked{ .{ .seconds = 1 }, .{ .seconds = 6, .velocity = ahead }, .{ .seconds = 1 } };
        const about = [_]Asked{
            .{ .seconds = 1 },
            .{ .seconds = 1.5, .velocity = ahead },
            .{ .seconds = 1.5, .velocity = aside, .facing = .{ 0, 1, 0, 0 } },
            .{ .seconds = 1.5, .velocity = -ahead, .facing = .{ -1, 0, 0, 0 } },
            .{ .seconds = 1.5, .velocity = slanting, .facing = .{ 0.7, -0.7, 0, 0 } },
            .{ .seconds = 1 },
        };
        const strafing = [_]Asked{
            .{ .seconds = 1 },
            .{ .seconds = 1.5, .velocity = aside },
            .{ .seconds = 1.5, .velocity = -ahead },
            .{ .seconds = 1.5, .velocity = -aside },
            .{ .seconds = 1.5, .velocity = ahead },
            .{ .seconds = 1 },
        };
        const jumping = [_]Asked{
            .{ .seconds = 1 },
            .{ .seconds = 1.5, .jumps = true },
            .{ .seconds = 1, .velocity = ahead },
            .{ .seconds = 1.5, .velocity = ahead, .jumps = true },
            .{ .seconds = 1.5, .velocity = ahead, .jumps = true },
            .{ .seconds = 1 },
        };
        const right_about = [_]Asked{
            .{ .seconds = 1 },
            .{ .seconds = 1.5, .velocity = ahead },
            .{ .seconds = 1.5, .velocity = -ahead, .facing = .{ -1, 0, 0, 0 } },
            .{ .seconds = 1.5, .velocity = ahead, .facing = .{ 1, 0, 0, 0 } },
            .{ .seconds = 1.5, .velocity = -ahead, .facing = .{ 1, 0, 0, 0 } },
            .{ .seconds = 1 },
        };
        const ways = [way_count][]const Asked{ &straight, &about, &strafing, &jumping, &right_about };
        var game: SmallGame = .beginAt(course.land, .{ 0, 0 }, 0);
        game.walker = walker;
        return play(io, &game, walker, ways[way]);
    }

    /// All of them, one after the other. What each measured is added to `by_way`; all of it together is given back.
    pub fn playAll(
        course: Course,
        io: Io,
        walker: *Walker,
        by_way: *[way_count]Measures,
    ) !Measures {
        var sum: Measures = .{};
        for (by_way, 0..) |*of_way, way| {
            const measures: Measures = try course.playWay(io, walker, way);
            sum.add(measures);
            of_way.add(measures);
        }
        return sum;
    }
};

// =============================================================================
// A crowd that practises
// =============================================================================

/// HOW HE IS HELD while he practises, or while he is judged: the numbers of `robot_walker.Settings` that say how much
/// he is helped. Nothing tells his network which.
pub const Hold = struct {
    name: []const u8,
    /// So many of all pupils are held so, for good: those whom nobody holds fall every few seconds, and would hardly be
    /// seen where each new life drew its hold. At 0 he is only judged so.
    share: f32 = 0,
    /// At most so many times his weight draws him along; and how quickly he is turned upright, in Hz.
    most_share: f32,
    turning_hertz: f32 = Settings.light.help.turning_frequency,
    /// Of what his joints would need to do as his leader does, he is given so much.
    joints_share: f32 = Settings.light.help.joints_share,
    leads_share: f32 = Settings.light.leads_share,
    asks_more_share: f32 = Settings.light.asks_more_share,
    most_pace: f32 = Settings.light.most_pace,
    catches: ?Settings.Catch = Settings.light.catches,

    /// Not more than so many in a recipe.
    pub const most_of_them: usize = 8;

    /// As a game holds him from the start (`robot_walker.Settings`): at most twice his weight draws him along, and half
    /// the say where the player goes is his.
    pub const looser: Hold = .of("looser", .{});
    /// As he can be held once he needs less of it (`robot_walker.Settings.light`): at most his weight draws him along.
    pub const lighter: Hold = .of("lighter", .light);
    /// ON HIS OWN LEGS: kept upright as in `lighter`, and drawn along by at most half his weight. What he lacks then is
    /// speed and not balance: he goes slower, and falls no more often. So whoever practises so learns to push off.
    pub const own_legs: Hold = .{ .name = "own_legs", .most_share = 0.5 };
    /// Not at all: he goes where his legs take him, and the capsule comes after him. Asked for more he only falls.
    pub const none: Hold = .{ .name = "none", .most_share = 0, .leads_share = 1, .asks_more_share = 0 };

    pub fn of(name: []const u8, held: Settings) Hold {
        return .{
            .name = name,
            .most_share = held.help.most_share,
            .turning_hertz = held.help.turning_frequency,
            .joints_share = held.help.joints_share,
            .leads_share = held.leads_share,
            .asks_more_share = held.asks_more_share,
            .most_pace = held.most_pace,
            .catches = held.catches,
        };
    }

    /// The same for `share` of the pupils.
    pub fn sharedBy(hold: Hold, share: f32) Hold {
        var shared: Hold = hold;
        shared.share = share;
        return shared;
    }

    pub fn settings(hold: Hold) Settings {
        var held: Settings = .{
            .leads_share = hold.leads_share,
            .asks_more_share = hold.asks_more_share,
            .most_pace = hold.most_pace,
            .catches = hold.catches,
        };
        held.help.most_share = hold.most_share;
        held.help.turning_frequency = hold.turning_hertz;
        held.help.joints_share = hold.joints_share;
        return held;
    }
};

/// WHAT A DECISION IS WORTH, a thirtieth of a second of a player's time (`Worth`).
pub const Prices = struct {
    /// To be on his feet at all: so that no other price ever makes a fall the better bargain.
    up: f32 = 0.5,
    /// THE SPEED ASKED, half of it for being near and half for being exact. The near half falls evenly to nothing where
    /// the capsule goes otherwise than asked by `far_mps`: so each m/s towards it is worth as much to him who stands
    /// still as to him who is almost there. The exact half is worth a third at `exact_mps`.
    speed: f32 = 1.5,
    far_mps: f32 = 6,
    exact_mps: f32 = 0.5,
    /// His leader's pose and motion: all of it where he moves as his leader does.
    pose: f32 = 1,
    /// WHAT HOLDS HIM, so that he needs less of it: each of his weights that pulled him, and each metre of lever that
    /// they turned him on.
    pull: f32 = 0.3,
    turn: f32 = 0.3,
    /// Each m/s that a foot slides over the ground it stands on.
    slide: f32 = 0.05,
    /// HIS JOINTS' EFFORT (`robot_dynaflow.AuxWeights`): their torques and how suddenly they speed up.
    torque: f32 = 0.05,
    acceleration: f32 = 2.5e-5,
};

/// WHAT DECISIONS WERE WORTH, part by part, each with its price in it already.
pub const Worth = struct {
    up: f64 = 0,
    speed: f64 = 0,
    pose: f64 = 0,
    pull: f64 = 0,
    turn: f64 = 0,
    slide: f64 = 0,
    effort: f64 = 0,

    pub const part_names = std.meta.fieldNames(Worth);

    pub fn total(worth: Worth) f64 {
        var sum: f64 = 0;
        inline for (part_names) |name| {
            sum += @field(worth, name);
        }
        return sum;
    }

    fn add(worth: *Worth, more: Worth) void {
        inline for (part_names) |name| {
            @field(worth, name) += @field(more, name);
        }
    }
};

/// WHAT THE PUPILS' PLAYERS ASK, over what land and in what hold: shares of the pupils, of their lives, or of the
/// wishes.
pub const Lessons = struct {
    /// How they are held, and in which other ways he is judged. The shares make a whole.
    holds: []const Hold = &.{
        .looser,
        Hold.lighter.sharedBy(0.5),
        Hold.own_legs.sharedBy(0.5),
        .none,
    },
    /// Level land, stairs, and hills for the rest.
    level_share: f32 = 0.35,
    stairs_share: f32 = 0.2,
    /// A life ends after so many seconds, though he did not fall: another land.
    shortest_life: f32 = 8,
    longest_life: f32 = 24,
    /// A wish lasts so long: a short one oftener than a long one.
    shortest_wish: f32 = 0.35,
    longest_wish: f32 = 3.5,
    stands_share: f32 = 0.12,
    runs_share: f32 = 0.5,
    /// He looks where he goes, but for this share of the wishes, which look elsewhere: he goes aside or backward.
    looks_elsewhere_share: f32 = 0.2,
    jumps_share: f32 = 0.05,

    /// Which of the holds is that of pupil `index` of `count`.
    fn holdOf(lessons: Lessons, index: usize, count: usize) usize {
        const before: f32 = (_f32(index) + 0.5) / _f32(count);
        var held_so_far: f32 = 0;
        for (lessons.holds, 0..) |hold, which| {
            held_so_far += hold.share;
            if (before < held_so_far) {
                return which;
            }
        }
        std.debug.panic("lessons.holds: their shares make {d}, and not 1", .{held_so_far});
    }
};

/// WHERE HE TRIES THINGS OUT, times `Crowd.Options.spread`: 0 leaves a part of his body to his network. Of 120,000
/// tenths of a second, how each went said something about what chance had done to his legs and arms, and hardly
/// anything about the rest; and only about what it had done alike to a chunk's three decisions, for the joints follow a
/// command slowly. What teaches nothing is noise to what does.
pub const Tries = struct {
    legs: f32 = 1,
    arms: f32 = 1,
    spine: f32 = 0,
    head: f32 = 0,
    /// How stiff each of his limbs is.
    stiffnesses: f32 = 0,

    /// At the joint of the body named `name`.
    fn at(tries: Tries, name: []const u8) f32 {
        const Part = struct { names: []const []const u8, tries: f32 };
        const parts = [_]Part{
            .{ .names = &.{ "Leg", "Foot", "Toe" }, .tries = tries.legs },
            .{ .names = &.{ "Shoulder", "Arm", "Hand" }, .tries = tries.arms },
            .{ .names = &.{"Spine"}, .tries = tries.spine },
            .{ .names = &.{ "Neck", "Head" }, .tries = tries.head },
        };
        for (parts) |part| {
            for (part.names) |part_name| {
                if (indexOf(u8, name, part_name) != null) {
                    return part.tries;
                }
            }
        }
        return 0;
    }
};

/// His life is over with his head lower than this over the ground, or his hips so far from over the capsule: in metres.
const least_head_height: f32 = 0.95;
const most_metres_away: f32 = 1.75;
/// How many numbers the critic is told beside the network's row, those of the player's next wishes after the others,
/// and what speeds are told as, times m/s.
const told_now: usize = 24;
const told_a_wish: usize = 4;
const wishes_to_come: usize = 3;
pub const told_width: usize = told_now + wishes_to_come * told_a_wish;
const speed_told: f32 = 0.25;

/// `way` as one sees it who looks along `heading_rad`: ahead, to the left, up.
fn seenAlong(heading_rad: f32, way: Vec) Vec {
    const cos: f32 = @cos(heading_rad);
    const sin: f32 = @sin(heading_rad);
    return vec(cos * way[0] + sin * way[1], cos * way[1] - sin * way[0], way[2]);
}

/// THE LANDS THEY PRACTISE ON, beside level ground: hills more and less steep, and stairs along x and along y, each a
/// field that goes on without end.
const Lands = struct {
    hills: [6][]f32,
    stairs: [2][]f32,

    const side_bits: u5 = 6;

    fn init(gpa: Allocator) !Lands {
        var lands: Lands = undefined;
        var made: usize = 0;
        errdefer for (lands.hills[0..made]) |heights| {
            gpa.free(heights);
        };
        for (&lands.hills, 0..) |*heights, index| {
            const steepest = [3]f32{ 0.15, 0.3, 0.45 };
            const hills: robot_ground.Hills = .{
                .side_bits = side_bits,
                .steepest = steepest[index % steepest.len],
                .seed = _u32(index) + 2,
            };
            heights.* = try hills.make(gpa);
            made += 1;
        }
        lands.stairs[0] = try makeStairs(gpa, false);
        errdefer gpa.free(lands.stairs[0]);
        lands.stairs[1] = try makeStairs(gpa, true);
        return lands;
    }

    fn deinit(lands: Lands, gpa: Allocator) void {
        for (lands.stairs) |heights| {
            gpa.free(heights);
        }
        for (lands.hills) |heights| {
            gpa.free(heights);
        }
    }

    /// The small game's stairs of nine steps (`SmallGame.Land`), up and down and again, along x or along y.
    fn makeStairs(gpa: Allocator, along_y: bool) ![]f32 {
        const side: usize = @as(usize, 1) << side_bits;
        const heights: []f32 = try gpa.alloc(f32, side * side);
        const stairs: SmallGame = .{ .land = .{ .stairs = 9 }, .capsule = .{ .place = .{ 0, 0, 0 } } };
        for (heights, 0..) |*height, index| {
            const along: usize = if (along_y) index / side else index % side;
            height.* = _f32(stairs.topAt(.{ @intCast(along), 0 }));
        }
        return heights;
    }

    fn fieldOf(heights: []const f32) robot_ground.Field {
        return .{ .side_bits = side_bits, .heights = heights };
    }
};

/// ONE OF THE CROWD: a walker, his game, and what its player asks.
const Pupil = struct {
    walker: *Walker,
    game: SmallGame,
    /// Which of `Lessons.holds` is his, in every life.
    hold: usize,
    asked: Asked = .{ .seconds = 0 },
    /// What the player will ask after that, one wish after another. Only the critic is told: a wish is not the walker's
    /// doing, and what it costs him is no surprise to whoever knew that it would come (Mao 2018, "Variance Reduction
    /// for Reinforcement Learning in Input-Driven Environments").
    to_come: [wishes_to_come]Asked = @splat(.{ .seconds = 0 }),
    /// Which way the player goes, about the vertical, in the last of them.
    heading_rad: f32 = 0,
    wish_frame: u32 = 0,
    wish_frames: u32 = 0,
    life_frame: u32 = 0,
    life_frames: u32 = 0,
    /// How often his walker had been begun as this life began.
    begun_before: u32 = 0,
    /// His own chances, and how many of them he has drawn.
    rng: zn.Rng,
    drawn: u32 = 0,

    /// HE BECOMES AS `other` IS, in the same moment of the same game, with the same wishes and chances to come.
    pub fn becomeLike(pupil: *Pupil, other: *const Pupil) void {
        const own: *Walker = pupil.walker;
        own.becomeLike(other.walker);
        pupil.* = other.*;
        pupil.walker = own;
        pupil.game.walker = own;
    }

    fn chance(pupil: *Pupil) f32 {
        pupil.drawn +%= 1;
        return pupil.rng.unitFloat(f32, pupil.drawn);
    }

    fn between(pupil: *Pupil, low: f32, high: f32) f32 {
        return lerp(low, high, pupil.chance());
    }

    /// A NEW LIFE: somewhere else, standing.
    fn begin(pupil: *Pupil, lessons: Lessons, lands: Lands) void {
        const land_drawn: f32 = pupil.chance();
        const fields: []const []f32 =
            if (land_drawn < lessons.level_share + lessons.stairs_share) &lands.stairs else &lands.hills;
        const field: usize = @min(trunci(usize, pupil.chance() * _f32(fields.len)), fields.len - 1);
        const is_level: bool = land_drawn < lessons.level_share;
        pupil.game = .beginAt(if (is_level) .level else .{ .hills = Lands.fieldOf(fields[field]) }, .{ 0, 0 }, 0);
        const side: f32 = _f32(@as(u32, 1) << Lands.side_bits);
        const place: *VecDouble = &pupil.game.capsule.place;
        inline for (0..2) |axis| {
            place[axis] = SmallGame.block * (@floor(_f64(pupil.chance() * side)) + 0.5);
        }
        place[2] = pupil.game.topAt(SmallGame.columnOf(place.*));
        pupil.heading_rad = pupil.between(0, tau);
        const facing: Vec = vec(@cos(pupil.heading_rad), @sin(pupil.heading_rad), 0);
        pupil.game.capsule.facing = facing;
        pupil.game.walker = pupil.walker;
        pupil.walker.end();
        pupil.begun_before = pupil.walker.times_begun;
        // He stands for a moment first, as a player does.
        pupil.asked = .{ .seconds = pupil.between(0.1, 0.6), .facing = facing };
        var before: Asked = pupil.asked;
        for (&pupil.to_come) |*wish| {
            wish.* = pupil.wishAfter(before, lessons);
            before = wish.*;
        }
        pupil.wish_frame = 0;
        pupil.wish_frames = framesOf(pupil.asked.seconds);
        pupil.life_frame = 0;
        pupil.life_frames = framesOf(pupil.between(lessons.shortest_life, lessons.longest_life));
    }

    fn framesOf(seconds: f32) u32 {
        return @max(1, roundi(u32, seconds / frame_seconds));
    }

    /// THE PLAYER's NEXT WISH after `before`: a little to the side of it, across it, or back.
    fn wishAfter(pupil: *Pupil, before: Asked, lessons: Lessons) Asked {
        const shortness: f32 = pupil.chance();
        const seconds: f32 = lerp(lessons.shortest_wish, lessons.longest_wish, shortness * shortness);
        const turn_drawn: f32 = pupil.chance();
        const most_turn: f32 = if (turn_drawn < 0.4) 0.125 else if (turn_drawn < 0.8) 0.375 else 0.5;
        pupil.heading_rad += tau * pupil.between(-most_turn, most_turn);
        const way: Vec = vec(@cos(pupil.heading_rad), @sin(pupil.heading_rad), 0);
        const stands: bool = pupil.chance() < lessons.stands_share;
        const speed: f32 = if (pupil.chance() < lessons.runs_share) run_speed else walk_speed;
        const looks_elsewhere: bool = pupil.chance() < lessons.looks_elsewhere_share;
        return .{
            .seconds = seconds,
            .velocity = if (stands) vec_zero else way * splat(speed),
            .facing = if (stands or looks_elsewhere) before.facing else way,
            .jumps = pupil.chance() < lessons.jumps_share,
        };
    }

    /// One frame of his game. True where he is to decide (`Walker.beginStep`).
    fn goOneFrame(pupil: *Pupil, lessons: Lessons) !bool {
        if (pupil.wish_frame == pupil.wish_frames) {
            const last: usize = pupil.to_come.len - 1;
            pupil.asked = pupil.to_come[0];
            for (pupil.to_come[0..last], pupil.to_come[1..]) |*wish, later| {
                wish.* = later;
            }
            pupil.to_come[last] = pupil.wishAfter(pupil.to_come[last], lessons);
            pupil.wish_frame = 0;
            pupil.wish_frames = framesOf(pupil.asked.seconds);
        }
        pupil.game.step(pupil.asked, pupil.asked.jumps and pupil.wish_frame == 0);
        pupil.game.tellLand(pupil.walker);
        pupil.wish_frame += 1;
        pupil.life_frame += 1;
        return pupil.walker.beginStep(pupil.game.capsule, frame_seconds);
    }

    /// Whether his life is over: he lies, or is about to get up from there, or the capsule has lost him.
    fn isDown(pupil: *const Pupil) bool {
        const walker: *const Walker = pupil.walker;
        const lies: bool = walker.headHeight() < least_head_height or walker.show.?.is_rising;
        return lies or !(walker.metresAway() < most_metres_away);
    }

    /// WHAT THE CRITIC IS TOLD OF HIM beside what his network reads (`told_width`): the capsule from his hips and what
    /// is asked of it and will be, as he sees it, and how he is held.
    fn tellCritic(pupil: *const Pupil, out: *[told_width]f32) void {
        const walker: *const Walker = pupil.walker;
        const fleet: *const track.Fleet = walker.show.?.fleet;
        const capsule: Capsule = pupil.game.capsule;
        const heading_rad: f32 = fleet.headingRad(fleet.data[0].body_orientations[fleet.root]);
        const to_capsule: Vec = seenAlong(heading_rad, -walker.fromCapsule());
        const goes: Vec = seenAlong(heading_rad, walker.centre_velocity);
        const capsule_goes: Vec = seenAlong(heading_rad, capsule.velocity);
        const wanted: Vec = seenAlong(heading_rad, capsule.wanted_velocity);
        const faces: Vec = seenAlong(heading_rad, capsule.facing orelse vec_zero);
        const seconds_left: f32 = _f32(pupil.wish_frames - pupil.wish_frame) * frame_seconds;
        out[0..told_now].* = .{
            to_capsule[0],
            to_capsule[1],
            to_capsule[2],
            goes[0] * speed_told,
            goes[1] * speed_told,
            goes[2] * speed_told,
            capsule_goes[0] * speed_told,
            capsule_goes[1] * speed_told,
            capsule_goes[2] * speed_told,
            wanted[0] * speed_told,
            wanted[1] * speed_told,
            faces[0],
            faces[1],
            @floatFromInt(@intFromBool(capsule.is_in_the_air)),
            @min(seconds_left, 2),
            @min(_f32(pupil.wish_frame) * frame_seconds, 2),
            walker.settings.help.most_share,
            walker.settings.help.turning_frequency * 0.5,
            walker.pulledBy(),
            walker.turnedBy(),
            @floatFromInt(@intFromBool(walker.show.?.is_saving_itself)),
            pupil.game.grade,
            walker.headHeight(),
            fleet.poseApart(0),
        };
        for (pupil.to_come, 0..) |wish, index| {
            const wanted_then: Vec = seenAlong(heading_rad, wish.velocity);
            out[told_now + index * told_a_wish ..][0..told_a_wish].* = .{
                wanted_then[0] * speed_told,
                wanted_then[1] * speed_told,
                @floatFromInt(@intFromBool(wish.jumps)),
                @min(wish.seconds, 2),
            };
        }
    }
};

/// WHAT A ROUND LEAVES TO LEARN FROM, chunk after chunk of every stretch that a pupil played: a table of `chunks` times
/// `stretches` rows, and one chunk's rows more, which are asked and not answered yet.
pub const Round = struct {
    /// All pupils' first stretches, then all pupils' second ones.
    stretches: usize,
    chunks: usize,
    /// The numbers of a row, `told_width` first, for the critic alone; and of a chunk's choices.
    row_width: usize,
    choice_width: usize,
    /// How many numbers chance may change in a choice, and how many numbers of what he feels are kept.
    numbers: usize,
    feels: usize,
    rows: []f32,
    choices: []f32,
    /// How likely the network was to choose so, as a logarithm.
    log_probabilities: []f32,
    /// What the chunk's decisions were worth, the later ones a little less (`Options.discount`), in a measure where a
    /// decision's worth for ever after sums up to that same worth; and what of the time after it still counts: nothing
    /// once he fell.
    scores: []f32,
    carries: []f32,
    /// What the critic expected of each row, asked ones too; and, once they are told (`compare`), how much better than
    /// that it went, and what the critic should have said.
    values: []f32,
    advantages: []f32,
    returns: []f32,
    /// What chance did to each number of a chunk's choices, in parts of its spread (`Crowd.spreads`).
    chances: []f32,
    /// WHAT HE FELT as he was asked, `feels` numbers for each of the rows: what his network made of what it read,
    /// before its last layer, and a 1 after that: he is there.
    feelings: []f32,

    pub const Sizes = struct {
        stretches: usize,
        chunks: usize,
        row_width: usize,
        choice_width: usize,
        /// None where nobody asks for them.
        numbers: usize = 0,
        feels: usize = 0,
    };

    pub fn init(gpa: Allocator, sizes: Sizes) !Round {
        const stretches: usize = sizes.stretches;
        const row_width: usize = sizes.row_width;
        const count: usize = stretches * sizes.chunks;
        var made: Round = undefined;
        inline for (@typeInfo(Sizes).@"struct".field_names) |name| {
            @field(made, name) = @field(sizes, name);
        }
        made.rows = try gpa.alloc(f32, (count + stretches) * row_width);
        errdefer gpa.free(made.rows);
        made.choices = try gpa.alloc(f32, count * sizes.choice_width);
        errdefer gpa.free(made.choices);
        made.values = try gpa.alloc(f32, count + stretches);
        errdefer gpa.free(made.values);
        made.chances = try gpa.alloc(f32, count * sizes.numbers);
        errdefer gpa.free(made.chances);
        made.feelings = try gpa.alloc(f32, (count + stretches) * sizes.feels);
        errdefer gpa.free(made.feelings);
        // Five numbers a chunk.
        const five: []f32 = try gpa.alloc(f32, 5 * count);
        made.log_probabilities = five[0..count];
        made.scores = five[count..][0..count];
        made.carries = five[2 * count ..][0..count];
        made.advantages = five[3 * count ..][0..count];
        made.returns = five[4 * count ..][0..count];
        return made;
    }

    pub fn deinit(round: Round, gpa: Allocator) void {
        gpa.free(round.log_probabilities.ptr[0 .. 5 * round.log_probabilities.len]);
        gpa.free(round.feelings);
        gpa.free(round.chances);
        gpa.free(round.values);
        gpa.free(round.choices);
        gpa.free(round.rows);
    }

    /// How many chunks were answered, and are there to learn from.
    pub fn chunkCount(round: *const Round) usize {
        return round.stretches * round.chunks;
    }

    /// Which of the table's rows is chunk `chunk` of stretch `stretch`.
    pub fn at(round: *const Round, chunk: usize, stretch: usize) usize {
        return chunk * round.stretches + stretch;
    }

    pub fn rowOf(round: *const Round, chunk: usize, stretch: usize) []f32 {
        return round.rows[round.at(chunk, stretch) * round.row_width ..][0..round.row_width];
    }

    pub fn choicesOf(round: *const Round, chunk: usize, stretch: usize) []f32 {
        return round.choices[round.at(chunk, stretch) * round.choice_width ..][0..round.choice_width];
    }

    pub fn chancesOf(round: *const Round, chunk: usize, stretch: usize) []f32 {
        return round.chances[round.at(chunk, stretch) * round.numbers ..][0..round.numbers];
    }

    pub fn feelingsOf(round: *const Round, chunk: usize, stretch: usize) []f32 {
        return round.feelings[round.at(chunk, stretch) * round.feels ..][0..round.feels];
    }

    /// The round for a critic of pairs, where the crowd played in pairs.
    pub fn asPairs(round: *const Round) twin_critic.Played {
        return .{
            .stretches = round.stretches,
            .chunks = round.chunks,
            .feelings = round.feelings,
            .scores = round.scores,
            .carries = round.carries,
        };
    }

    /// The round for whoever learns his last layer alone (`last_layer.zig`), once the advantages are known.
    pub fn asTried(round: *const Round) last_layer.Tried {
        return .{
            .feelings = round.feelings[0 .. round.chunkCount() * round.feels],
            .chances = round.chances,
            .better = round.advantages,
        };
    }

    /// HOW MUCH BETTER THAN EXPECTED EACH CHUNK WENT, once `values` holds what the critic expected: what it was worth
    /// itself and what came after it, for as long as a fall does not end it. What came long after counts by less, by
    /// `fades` a chunk, and the critic's word for it by as much more (generalised advantage estimation, Schulman 2015).
    pub fn compare(round: *Round, fades: f32) void {
        for (0..round.stretches) |stretch| {
            var advantage: f32 = 0;
            var chunk: usize = round.chunks;
            while (chunk > 0) {
                chunk -= 1;
                const row: usize = round.at(chunk, stretch);
                const carries: f32 = round.carries[row];
                const later: f32 = round.values[row + round.stretches];
                const surprise: f32 = round.scores[row] + carries * later - round.values[row];
                advantage = surprise + carries * fades * advantage;
                round.advantages[row] = advantage;
                round.returns[row] = advantage + round.values[row];
            }
        }
    }

    /// `advantages` shifted and scaled to a mean of 0 and a spread of 1, as whoever learns from them wants them.
    pub fn evenOut(round: *Round) void {
        const mean: f64 = meanOf(round.advantages);
        const spread: f64 = @sqrt(scatterOf(round.advantages, mean));
        for (round.advantages) |*advantage| {
            advantage.* = _f32((_f64(advantage.*) - mean) / @max(spread, 1.0e-6));
        }
    }

    /// HOW MUCH OF WHAT CAME THE CRITIC FORESAW: 1 where it knew it all, 0 where it knew no more than the mean, and
    /// less than that where it was misled.
    pub fn foreseen(round: *const Round) f64 {
        const unforeseen: f64 = scatterOf(round.advantages, meanOf(round.advantages));
        return 1 - unforeseen / @max(scatterOf(round.returns, meanOf(round.returns)), 1.0e-12);
    }

    /// HOW FAR WHAT CAME WAS FROM WHAT THE CRITIC EXPECTED, as a spread: what he did himself has to show in it.
    pub fn surprised(round: *const Round) f64 {
        return @sqrt(scatterOf(round.advantages, meanOf(round.advantages)));
    }

    fn meanOf(numbers: []const f32) f64 {
        var sum: f64 = 0;
        for (numbers) |number| {
            sum += _f64(number);
        }
        return sum / _f64(numbers.len);
    }

    /// The mean of how far they are from `mean`, squared.
    fn scatterOf(numbers: []const f32, mean: f64) f64 {
        var sum: f64 = 0;
        for (numbers) |number| {
            const off: f64 = _f64(number) - mean;
            sum += off * off;
        }
        return sum / _f64(numbers.len);
    }
};

/// A ROUND SHARED AMONG THREADS: the pupils in eights, which go through the network together, a chunk at a time and the
/// eight furthest behind first. So all threads work until the last chunk. (Whole rounds handed out, 32 eights to 14
/// threads: for a third of the time ten of them waited for the last four.)
const Turns = struct {
    eights: []Eight,
    chunks: u32,
    /// How many eights have played all their chunks.
    finished: Atomic(usize) = .init(0),

    const Eight = struct {
        next_chunk: Atomic(u32) = .init(0),
        is_taken: Atomic(bool) = .init(false),
    };

    const Turn = struct { eight: usize, chunk: u32 };

    /// The next turn, no other thread's; null once the round is played.
    fn take(turns: *Turns) ?Turn {
        while (turns.finished.load(.acquire) < turns.eights.len) {
            var furthest_behind: ?usize = null;
            var least: u32 = turns.chunks;
            for (turns.eights, 0..) |*eight, index| {
                const next_chunk: u32 = eight.next_chunk.load(.monotonic);
                const is_free: bool = !eight.is_taken.load(.monotonic);
                if (is_free and next_chunk < least) {
                    least = next_chunk;
                    furthest_behind = index;
                }
            }
            const index: usize = furthest_behind orelse {
                std.Thread.yield() catch {}; // lint:off catch-suppression: then it waits without giving way
                continue;
            };
            const eight: *Eight = &turns.eights[index];
            // Another thread may have taken it since, or taken it and played it on: then another look.
            if (eight.is_taken.cmpxchgStrong(false, true, .acquire, .monotonic) != null) {
                continue;
            }
            const chunk: u32 = eight.next_chunk.load(.monotonic);
            if (chunk < turns.chunks) {
                return .{ .eight = index, .chunk = chunk };
            }
            eight.is_taken.store(false, .release);
        }
        return null;
    }

    /// `turn` is played: whoever takes the eight next sees all that it did.
    fn giveBack(turns: *Turns, turn: Turn) void {
        const eight: *Eight = &turns.eights[turn.eight];
        eight.next_chunk.store(turn.chunk + 1, .monotonic);
        eight.is_taken.store(false, .release);
        if (turn.chunk + 1 == turns.chunks) {
            _ = turns.finished.fetchAdd(1, .release);
        }
    }
};

/// WHAT A ROUND SHOWED OF ONE HOLD's PUPILS, sums over their decisions.
pub const Tally = struct {
    decisions: u64 = 0,
    falls: u64 = 0,
    worth: Worth = .{},
    speed_off_sum: f64 = 0,
    pull_sum: f64 = 0,
    turn_sum: f64 = 0,

    pub fn add(tally: *Tally, more: Tally) void {
        tally.decisions += more.decisions;
        tally.falls += more.falls;
        tally.worth.add(more.worth);
        tally.speed_off_sum += more.speed_off_sum;
        tally.pull_sum += more.pull_sum;
        tally.turn_sum += more.turn_sum;
    }

    /// WHAT A DECISION WAS WORTH WITH ALL THAT IT LED TO, where the next one counts `discount` of it: what one is worth
    /// by itself on average, and less by as much as falls cut off what was to come.
    pub fn worthWithFalls(tally: Tally, discount: f64) f64 {
        const decisions: f64 = _f64(@max(tally.decisions, 1));
        const goes_on: f64 = 1 - _f64(tally.falls) / decisions;
        return tally.worth.total() / decisions * (1 - discount) / (1 - discount * goes_on);
    }

    /// How long they stayed on their feet, on average: all their seconds, where nobody fell.
    pub fn secondsPerFall(tally: Tally) f64 {
        return _f64(tally.decisions) * decision_seconds / _f64(@max(tally.falls, 1));
    }

    const decision_seconds: f64 = 2 * _f64(frame_seconds);
};

/// THE GAME's OWN MEASURE of a network (`Crowd.judge`): by course, by way, and all of it.
pub const Judgement = struct {
    by_course: [course_count]Measures = @splat(.{}),
    by_way: [Course.way_count]Measures = @splat(.{}),
    all: Measures = .{},

    pub const course_count: usize = 6;
};

/// MANY WALKERS PRACTISING AT ONCE (this file's head).
pub const Crowd = struct {
    gpa: Allocator,
    options: Options,
    /// He whose body, network and motions they all have: he walks nowhere himself.
    first: *Walker,
    pupils: []Pupil,
    lands: Lands,
    judged_hills: []f32,
    /// One for each thread.
    desks: []Desk,
    round: Round,
    turns: Turns,
    rounds_played: u32 = 0,
    /// Of the last round, by hold.
    tallies: [Hold.most_of_them]Tally = @splat(.{}),
    /// How far chance changes each number of a decision, alike in all of a chunk's, and what that is worth in a
    /// logarithm of a likelihood.
    spreads: []f32,
    log_spread_sum: f32 = 0,
    rng: zn.Rng,

    pub const Options = struct {
        /// How many of them: a multiple of the eight that go through the network together.
        pupils: usize = 256,
        /// How many stretches each plays in a round, and of how many chunks.
        stretches: usize = 1,
        chunks: usize = 16,
        /// Every moment twice (this file's head): the second of two pupils begins each stretch as the first, and does
        /// the opposite of what chance has the first do.
        in_pairs: bool = false,
        threads: usize = 4,
        /// How far chance changes each number that he chooses: 1 is 0.6 rad at a joint.
        spread: f32 = 0.05,
        tries: Tries = .{},
        /// What the next decision is worth of what this one is.
        discount: f32 = 0.99,
        prices: Prices = .{},
        lessons: Lessons = .{},
        seed: u32 = 1,
    };

    /// WHAT ONE THREAD WORKS WITH: eight rows on their way through the network, a walker to judge it with, and what it
    /// has seen.
    const Desk = struct {
        forward: HostForward,
        rows: []f32,
        means: []f32,
        judge: *Walker,
        tallies: [Hold.most_of_them]Tally = @splat(.{}),
        judgement: Judgement = .{},
        failure: ?anyerror = null,
    };

    /// A crowd with the network `network` (a player's file) and the motions of `takes`. `gpa` serves many threads.
    pub fn init(
        gpa: Allocator,
        network: []const u8,
        takes: []const TakeFile,
        options: Options,
    ) !*Crowd {
        const goes_evenly: bool = options.pupils > 0 and options.pupils % HostForward.rows_at_once == 0;
        assertf(goes_evenly, @src(), "a crowd of {d}: not a multiple of {d}", .{
            options.pupils,
            HostForward.rows_at_once,
        });
        const crowd: *Crowd = try gpa.create(Crowd);
        errdefer gpa.destroy(crowd);
        const first: *Walker = try Walker.create(gpa, network, takes, Hold.looser.settings());
        errdefer first.destroy();
        const layout: dynaflow.ChunkLayout = first.player.layout;
        const rng: zn.Rng = .init(options.seed);
        crowd.* = .{
            .gpa = gpa,
            .options = options,
            .first = first,
            .pupils = &.{},
            .lands = try Lands.init(gpa),
            .judged_hills = &.{},
            .desks = &.{},
            .round = undefined,
            .turns = .{ .eights = &.{}, .chunks = _u32(options.stretches * options.chunks) },
            .spreads = &.{},
            .rng = rng,
        };
        errdefer crowd.lands.deinit(gpa);
        crowd.judged_hills = try (robot_ground.Hills{}).make(gpa);
        errdefer gpa.free(crowd.judged_hills);
        crowd.round = try Round.init(gpa, .{
            .stretches = options.pupils * options.stretches,
            .chunks = options.chunks,
            .row_width = told_width + layout.inputWidth(),
            .choice_width = layout.outputWidth(),
            .numbers = layout.action_width,
            .feels = if (options.in_pairs) first.player.forward.widths[2] + 1 else 0,
        });
        errdefer crowd.round.deinit(gpa);
        crowd.turns.eights = try gpa.alloc(Turns.Eight, options.pupils / HostForward.rows_at_once);
        errdefer gpa.free(crowd.turns.eights);
        crowd.spreads = try gpa.alloc(f32, layout.action_width);
        errdefer gpa.free(crowd.spreads);
        crowd.spreadAs(options.spread);
        try crowd.seat();
        return crowd;
    }

    /// The pupils and the desks made.
    fn seat(crowd: *Crowd) !void {
        const gpa: Allocator = crowd.gpa;
        const pupils: []Pupil = try gpa.alloc(Pupil, crowd.options.pupils);
        errdefer gpa.free(pupils);
        var seated: usize = 0;
        errdefer for (pupils[0..seated]) |pupil| {
            pupil.walker.destroy();
        };
        for (pupils, 0..) |*pupil, index| {
            // Two and two alike: a pair is held in one way.
            const lessons: Lessons = crowd.options.lessons;
            const hold: usize = lessons.holdOf(index / 2 * 2, pupils.len);
            pupil.* = .{
                .walker = try Walker.createBeside(gpa, crowd.first, lessons.holds[hold].settings()),
                .hold = hold,
                .game = .beginAt(.level, .{ 0, 0 }, 0),
                .rng = crowd.rng.split(0).split(_u32(index)),
            };
            seated += 1;
        }
        const forward: *const HostForward = &crowd.first.player.forward;
        const layout: dynaflow.ChunkLayout = crowd.first.player.layout;
        const desks: []Desk = try gpa.alloc(Desk, crowd.options.threads);
        errdefer gpa.free(desks);
        for (desks) |*desk| {
            desk.* = .{
                .forward = try HostForward.init(gpa, forward.widths[0], forward.widths[1], forward.widths[3]),
                .rows = try gpa.alloc(f32, HostForward.rows_at_once * layout.inputWidth()),
                .means = try gpa.alloc(f32, HostForward.rows_at_once * layout.outputWidth()),
                .judge = try Walker.createBeside(gpa, crowd.first, Hold.looser.settings()),
            };
        }
        crowd.pupils = pupils;
        crowd.desks = desks;
    }

    pub fn destroy(crowd: *Crowd) void {
        const gpa: Allocator = crowd.gpa;
        for (crowd.desks) |*desk| {
            desk.judge.destroy();
            gpa.free(desk.means);
            gpa.free(desk.rows);
            desk.forward.deinit(gpa);
        }
        gpa.free(crowd.desks);
        for (crowd.pupils) |pupil| {
            pupil.walker.destroy();
        }
        gpa.free(crowd.pupils);
        gpa.free(crowd.spreads);
        gpa.free(crowd.turns.eights);
        crowd.round.deinit(gpa);
        gpa.free(crowd.judged_hills);
        crowd.lands.deinit(gpa);
        crowd.first.destroy();
        gpa.destroy(crowd);
    }

    /// The weights that every one of them acts with, for whoever learns: changed between two rounds only.
    pub fn weights(crowd: *Crowd) []f32 {
        return crowd.first.player.weights;
    }

    /// Chance changes the numbers of the joints that he tries things out with by `spread` from now on.
    pub fn spreadAs(crowd: *Crowd, spread: f32) void {
        crowd.options.spread = spread;
        const tries: Tries = crowd.options.tries;
        const model: *const rbt.Model = &crowd.first.imported.model;
        const root_dofs: u32 = rbt.rootDofCount(model);
        // A decision's numbers are the joints' in the model's order, but for the root's, and after them the limbs'.
        @memset(crowd.spreads, spread * tries.stiffnesses);
        for (0..model.joint_count) |joint| {
            const at_joint: f32 = spread * tries.at(crowd.first.imported.names[model.joint_body[joint]]);
            const first_dof: u32 = model.joint_first_dof[joint];
            for (first_dof..first_dof + model.joint_type[joint].dofCount()) |dof| {
                if (dof >= root_dofs) {
                    crowd.spreads[dof - root_dofs] = at_joint;
                }
            }
        }
        crowd.log_spread_sum = 0;
        for (crowd.spreads) |of_number| {
            if (of_number > 0) {
                crowd.log_spread_sum += @log(of_number) + 0.5 * @log(@as(f32, tau));
            }
        }
    }

    // ---- a round ----

    /// A ROUND: every pupil plays `Options.stretches` times `Options.chunks` chunks on from where the last one left
    /// him, on `io`'s threads, and leaves in `round` what there is to learn from it. Its critic's values are still to
    /// be asked for.
    pub fn play(crowd: *Crowd, io: Io) !void {
        crowd.rounds_played += 1;
        for (crowd.turns.eights) |*eight| {
            eight.* = .{};
        }
        crowd.turns.finished = Atomic(usize).init(0);
        var group: Io.Group = .init;
        for (crowd.desks) |*desk| {
            desk.tallies = @splat(.{});
            group.async(io, playTurns, .{ crowd, desk });
        }
        group.await(io) catch |err| {
            assertUnreachable(@src(), "the pupils' tasks were canceled: {s}", .{@errorName(err)});
        };
        crowd.tallies = @splat(.{});
        for (crowd.desks) |desk| {
            if (desk.failure) |failure| {
                return failure;
            }
            for (&crowd.tallies, desk.tallies) |*tally, more| {
                tally.add(more);
            }
        }
    }

    /// One of `play`'s tasks: whichever eight pupils are furthest behind, a chunk at a time.
    fn playTurns(crowd: *Crowd, desk: *Desk) void {
        while (crowd.turns.take()) |turn| {
            crowd.playTogether(turn, desk) catch |err| {
                desk.failure = err;
            };
            crowd.turns.giveBack(turn);
        }
    }

    /// Eight pupils' part of the round, for one chunk: they are answered together, and each plays on until he asks
    /// again.
    fn playTogether(crowd: *Crowd, turn: Turns.Turn, desk: *Desk) !void {
        const table: *Round = &crowd.round;
        const pupils: usize = crowd.pupils.len;
        const chunk: usize = turn.chunk % table.chunks;
        const before: usize = turn.chunk / table.chunks * pupils;
        const first: usize = turn.eight * HostForward.rows_at_once;
        const end: usize = first + HostForward.rows_at_once;
        if (chunk == 0) {
            for (first..end) |index| {
                try crowd.beginStretch(index, before + index, desk);
            }
        }
        crowd.askNetwork(chunk, before + first, desk);
        for (first..end, 0..) |index, seat_index| {
            const pupil: *Pupil = &crowd.pupils[index];
            const stretch: usize = before + index;
            const row: usize = table.at(chunk, stretch);
            const choices: []f32 = table.choicesOf(chunk, stretch);
            const chances: []f32 = table.chancesOf(chunk, stretch);
            crowd.drawChances(index, turn.chunk, chances);
            @memcpy(choices, desk.means[seat_index * table.choice_width ..][0..table.choice_width]);
            table.log_probabilities[row] = crowd.changeByChance(chances, choices);
            pupil.walker.answer(choices);
            const lived: Lived =
                try crowd.playUntilHeAsks(pupil, table.rowOf(chunk + 1, stretch), desk, .{ .is_answered = true });
            table.scores[row] = lived.score;
            table.carries[row] = lived.carries;
        }
        // And what each feels where his stretch ends, for whoever judges how he stands there.
        const is_the_last: bool = chunk + 1 == table.chunks;
        if (is_the_last and table.feels > 0) {
            crowd.askNetwork(table.chunks, before + first, desk);
        }
    }

    /// What the network says to chunk `chunk` of eight stretches, from `first` on, into the desk's means; and what it
    /// feels, where that is kept.
    fn askNetwork(crowd: *Crowd, chunk: usize, first: usize, desk: *Desk) void {
        const table: *Round = &crowd.round;
        const input_width: usize = table.row_width - told_width;
        for (0..HostForward.rows_at_once) |seat_index| {
            const row: []const f32 = table.rowOf(chunk, first + seat_index);
            @memcpy(desk.rows[seat_index * input_width ..][0..input_width], row[told_width..]);
        }
        desk.forward.act(crowd.first.player.weights, desk.rows, desk.means);
        if (table.feels > 0) {
            for (0..HostForward.rows_at_once) |seat_index| {
                const kept: []f32 = table.feelingsOf(chunk, first + seat_index);
                @memcpy(kept[0 .. kept.len - 1], desk.forward.feelings(seat_index));
                kept[kept.len - 1] = 1;
            }
        }
    }

    /// PUPIL `index`'s FIRST QUESTION OF A STRETCH: his last one's last, or a new life's first. The second of a pair
    /// becomes as the first is, and asks what the first asks.
    fn beginStretch(crowd: *Crowd, index: usize, stretch: usize, desk: *Desk) !void {
        const table: *Round = &crowd.round;
        const pupil: *Pupil = &crowd.pupils[index];
        const row: []f32 = table.rowOf(0, stretch);
        const is_the_second: bool = crowd.options.in_pairs and index % 2 == 1;
        // Everybody begins once by himself: only who stands somewhere can become as another is.
        const is_his_first: bool = crowd.rounds_played == 1 and stretch == index;
        const is_over: bool = pupil.life_frame >= pupil.life_frames;
        if (is_his_first or (is_over and !is_the_second)) {
            pupil.begin(crowd.options.lessons, crowd.lands);
            _ = try crowd.playUntilHeAsks(pupil, row, desk, .{});
        } else if (!is_the_second) {
            const pupils: usize = crowd.pupils.len;
            const last: usize = if (stretch >= pupils) stretch - pupils else table.stretches - pupils + index;
            @memcpy(row, table.rowOf(table.chunks, last));
        }
        if (is_the_second) {
            pupil.becomeLike(&crowd.pupils[index - 1]);
            @memcpy(row, table.rowOf(0, stretch - 1));
        }
    }

    /// What chance does to a pupil's chunk `chunk` of this round; to the other of a pair, the opposite.
    fn drawChances(crowd: *const Crowd, pupil: usize, chunk: usize, chances: []f32) void {
        const in_pairs: bool = crowd.options.in_pairs;
        const side: f32 = if (in_pairs and pupil % 2 == 1) -1 else 1;
        const draws: usize = if (in_pairs) pupil / 2 else pupil;
        const rng: zn.Rng = crowd.rng.split(crowd.rounds_played).split(_u32(draws));
        const first_draw: u32 = _u32(chunk * chances.len);
        for (chances, crowd.spreads, 0..) |*chance, spread, number| {
            chance.* = if (spread == 0) 0 else side * rng.normal(f32, first_draw + _u32(number));
        }
    }

    /// `choices` changed by chance: a number by as much in each of the chunk's decisions. Returned: how likely that
    /// was, as a logarithm.
    fn changeByChance(crowd: *const Crowd, chances: []const f32, choices: []f32) f32 {
        var squares: f32 = 0;
        for (chances, crowd.spreads, 0..) |chance, spread, number| {
            squares += chance * chance;
            var at: usize = number;
            while (at < choices.len) : (at += chances.len) {
                choices[at] += spread * chance;
            }
        }
        return -0.5 * squares - crowd.log_spread_sum;
    }

    /// WHAT CAME OF A CHUNK (`Round.scores`, `Round.carries`).
    const Lived = struct { score: f32 = 0, carries: f32 = 1, is_answered: bool = false };

    /// A PUPIL PLAYS ON UNTIL HE ASKS AGAIN, first what he was answered, if he was: his question goes into `row`. Where
    /// he falls on the way he is begun again, and asks from there.
    fn playUntilHeAsks(
        crowd: *const Crowd,
        pupil: *Pupil,
        row: []f32,
        desk: *Desk,
        begun: Lived,
    ) !Lived {
        const lessons: Lessons = crowd.options.lessons;
        var lived: Lived = begun;
        var decides: bool = begun.is_answered;
        while (true) {
            var is_over: bool = false;
            if (decides) {
                _ = pupil.walker.finishDecision();
                is_over = pupil.isDown();
                crowd.count(pupil, &lived, is_over, &desk.tallies[pupil.hold]);
            }
            if (!is_over) {
                decides = try pupil.goOneFrame(lessons);
                // The walker himself saw that he had lost the capsule, and began again beside it.
                is_over = pupil.walker.times_begun > pupil.begun_before + 1;
            }
            if (is_over) {
                lived.carries = 0;
                decides = false;
                pupil.begin(lessons, crowd.lands);
                continue;
            }
            const asks: bool = decides and pupil.walker.ask(row[told_width..]);
            if (asks) {
                pupil.tellCritic(row[0..told_width]);
                return lived;
            }
        }
    }

    /// WHAT THE DECISION JUST TAKEN WAS WORTH (`Prices`), added to what his chunk has lived, and to `tally`.
    fn count(
        crowd: *const Crowd,
        pupil: *const Pupil,
        lived: *Lived,
        is_over: bool,
        tally: *Tally,
    ) void {
        const prices: Prices = crowd.options.prices;
        const walker: *const Walker = pupil.walker;
        const fleet: *const track.Fleet = walker.show.?.fleet;
        const off: f32 = pupil.game.speedOff();
        const near: f32 = @max(1 - off / prices.far_mps, 0);
        const exact: f32 = @exp(-off * off / (prices.exact_mps * prices.exact_mps));
        const like_his_leader: f32 =
            @max(fleet.super_mimic_rewards[0], 0) / fleet.options.task.super_mimic.maxStepTracking();
        const effort: rbt.BodyEffort = fleet.body_efforts[0];
        const effort_weights: dynaflow.AuxWeights = .{ .torque = prices.torque, .acceleration = prices.acceleration };
        const effort_cost: rbt.BodyEffort = effort_weights.effortCost(fleet);
        const worth: Worth = .{
            .up = _f64(prices.up),
            .speed = _f64(prices.speed * 0.5 * (near + exact)),
            .pose = _f64(prices.pose * like_his_leader),
            .pull = _f64(-prices.pull * walker.pulledBy()),
            .turn = _f64(-prices.turn * walker.turnedBy()),
            .slide = _f64(-prices.slide * fleet.quality[0].slip_speed_sum),
            .effort = _f64(-(effort_cost.torque_squares * effort.torque_squares +
                effort_cost.acceleration_squares * effort.acceleration_squares)),
        };
        const discount: f32 = crowd.options.discount;
        lived.score += lived.carries * (1 - discount) * _f32(worth.total());
        lived.carries *= discount;
        tally.decisions += 1;
        tally.falls += @intFromBool(is_over);
        tally.worth.add(worth);
        tally.speed_off_sum += _f64(off);
        tally.pull_sum += _f64(walker.pulledBy());
        tally.turn_sum += _f64(walker.turnedBy());
    }

    // ---- the game's own measure ----

    /// THE GAME's OWN MEASURE OF THE NETWORK AS IT IS NOW, nothing left to chance: every course in every way, held as
    /// `hold` says, once for each of `waits` (`Settings.waits_share`) - one throw of the dice says little.
    pub fn judge(crowd: *Crowd, io: Io, hold: Hold, waits: []const f32) !Judgement {
        var queue: track.CharacterQueue = .{
            .count = Judgement.course_count * Course.way_count * waits.len,
            .taken_at_once = 1,
        };
        var group: Io.Group = .init;
        for (crowd.desks) |*desk| {
            desk.judgement = .{};
            group.async(io, judgeFrom, .{ crowd, io, &queue, desk, hold, waits });
        }
        group.await(io) catch |err| {
            assertUnreachable(@src(), "the judges' tasks were canceled: {s}", .{@errorName(err)});
        };
        var judgement: Judgement = .{};
        for (crowd.desks) |desk| {
            if (desk.failure) |failure| {
                return failure;
            }
            for (&judgement.by_course, desk.judgement.by_course) |*measures, more| {
                measures.add(more);
            }
            for (&judgement.by_way, desk.judgement.by_way) |*measures, more| {
                measures.add(more);
            }
            judgement.all.add(desk.judgement.all);
        }
        return judgement;
    }

    /// One of `judge`'s tasks: the queue's plays, one at a time.
    fn judgeFrom(
        crowd: *Crowd,
        io: Io,
        queue: *track.CharacterQueue,
        desk: *Desk,
        hold: Hold,
        waits: []const f32,
    ) void {
        const courses: [Judgement.course_count]Course = Course.all(Lands.fieldOf(crowd.judged_hills));
        while (queue.take()) |taken| {
            const course: usize = taken.first % courses.len;
            const way: usize = (taken.first / courses.len) % Course.way_count;
            desk.judge.settings = hold.settings();
            desk.judge.settings.waits_share = waits[taken.first / (courses.len * Course.way_count)];
            const measures: Measures = courses[course].playWay(io, desk.judge, way) catch |err| {
                desk.failure = err;
                return;
            };
            desk.judgement.by_course[course].add(measures);
            desk.judgement.by_way[way].add(measures);
            desk.judgement.all.add(measures);
        }
    }
};
