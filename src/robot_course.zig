//! robot_course - THE MINUTES A POLICY IS JUDGED BY (robotgpu_plan.md v10, section 7)
//!
//! A player who cannot be argued with asks each character the same minute of inputs every time (`Stick`): THE COURSE -
//! stand, walk, turn, run, turn back, stop, lie down, get up running, run a circle, stop, dance, stop - or a gentle
//! stick, or a wild one. What the motion matching character does of it is played beforehand (`Minutes`). A policy
//! (`Judged`) is then watched
//!
//!     FOLLOWING him, every site given: how many fall, and how far from him they are - a leader who goes on without
//!         him, or begins again from him, or an imaginer in motion matching's place (`Way`);
//!     ALONE, asked the same and shown nothing of him: how many fall, whether they lie down and get up where they are
//!         asked to, how fast and which way they go - and how lively they are beside him, for a character who only ever
//!         stands never falls.
//!
//! WHO HAS FALLEN is read against motion matching for the leader who goes on, and against what was ASKED for everybody
//! else (`Watched`): a leader begun again from a falling body falls with him, and would excuse him.
//!
//! HOW HE GOES is read beside motion matching asked the same (`Gait`): the length of his steps, his toes sliding, the
//! share of a dance he hardly moves in. A policy judged by its falls alone is taught to stand (Simon, Dec 23: "The
//! character does not generate any dance or walking now. It is clearly going to the average").
//!
//! COORDINATES: the robot's, z up, metres; what is asked is in the game's, y up (`character_input.zig`).

const std = @import("std");
const Random = std.Random;
const Io = std.Io;
const zm = @import("zm");
const rbt = @import("robot");
const character_input = @import("character_input.zig");
const dance = @import("robot_dance.zig");
const dynaflow = @import("robot_dynaflow.zig");
const geno = @import("robot_geno.zig");
const learner = @import("robot_dynaflow_learner.zig");
const matched_character = @import("matched_character.zig");
const robot_climb = @import("robot_climb.zig");
const robot_ground = @import("robot_ground.zig");
const robot_imaginer = @import("robot_imaginer.zig");
const robot_stream = @import("robot_stream.zig");
const track = @import("robot_track.zig");
const trainer = @import("robot_dynaflow_trainer.zig");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const eql = std.mem.eql;
const sliceAsBytes = std.mem.sliceAsBytes;
const Prng = Random.DefaultPrng;
const ChunkActor = learner.ChunkActor;
const Climber = robot_climb.Climber;
const CharacterInput = character_input.CharacterInput;
const Crowd = robot_imaginer.Crowd;
const Doing = matched_character.Doing;
const GenoMotions = robot_stream.GenoMotions;
const Imaginer = robot_imaginer.Imaginer;
const Mover = robot_stream.Mover;
const Room = robot_stream.Room;
const SlotShape = robot_stream.SlotShape;

const testing_allocator = std.testing.allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualDeep = std.testing.expectEqualDeep;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectEqualStrings = std.testing.expectEqualStrings;
const endsWith = std.mem.endsWith;
const startsWith = std.mem.startsWith;
const splitScalar = std.mem.splitScalar;
const copyForwards = std.mem.copyForwards;

const Vec = zm.Vec;
const Quat = zm.Quat;
const vec = zm.vec;
const splat = zm.splat;
const inf = zm.inf;
const sinTurns = zm.sinTurns;
const cosTurns = zm.cosTurns;
const rotate = zm.rotate;
const dot3 = zm.dot3;
const length3 = zm.length3;
const clamp = zm.clamp;
const lerp = zm.lerp;
const hypot = zm.hypot;
const atan2Rad = zm.atan2Rad;
const wrapAngleRad = zm.wrapAngleRad;
const radFromDeg = zm.radFromDeg;
const rotateAboutYUp = zm.rotateAboutYUp;
const pi = zm.pi;
const assertUnreachable = zm.assertUnreachable;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _u32 = zm._u32;

const frame_seconds: f32 = robot_stream.frame_seconds;
const strayed_metres: f32 = robot_stream.strayed_metres;
const Together = robot_stream.Together;

// ------------------------------------------------------------------------------------------------------------------
// WHAT IS ASKED
// ------------------------------------------------------------------------------------------------------------------

/// A STICK THAT WANDERS, gentle or wild: one velocity held for a while, then another. Last night's policy was measured
/// behind these two (Dec 22: a fall every 15 s, and every 5 s).
const Wandering = struct {
    draws: Prng,
    is_wild: bool,
    heading_rad: f32 = 0,
    held_until: f32 = 0,
    input: CharacterInput = .{},

    fn init(is_wild: bool, character: u32) Wandering {
        // Apart from every other use of a character's number.
        const seed: u64 = (@as(u64, 0x57_1c_4b) << 32) | (@as(u64, @intFromBool(is_wild)) << 31) | character;
        return .{ .draws = Prng.init(seed), .is_wild = is_wild };
    }

    fn between(wandering: *Wandering, low: f32, high: f32) f32 {
        return low + (high - low) * wandering.draws.random().float(f32);
    }

    /// What is asked at `now`, in seconds: asked in the order of time.
    fn inputAt(wandering: *Wandering, now: f32) CharacterInput {
        const is_still_held: bool = now < wandering.held_until;
        if (is_still_held) {
            return wandering.input;
        }
        const pick: f32 = wandering.between(0, 1);
        const stands: bool = pick < 0.15;
        var speed: f32 = 0;
        if (wandering.is_wild) {
            wandering.held_until = now + wandering.between(0.5, 3);
            const pace: [2]f32 = if (pick < 0.45) .{ 0.6, 1.6 } else if (pick < 0.75) .{ 1.6, 3 } else .{ 3, 4.5 };
            speed = wandering.between(pace[0], pace[1]);
            const turns_back: bool = wandering.between(0, 1) < 0.2;
            wandering.heading_rad += if (turns_back) pi else wandering.between(-2.4, 2.4);
        } else {
            wandering.held_until = now + wandering.between(2, 4);
            const pace: [2]f32 = if (pick < 0.7) .{ 0.7, 1.5 } else .{ 1.5, 2.8 };
            speed = wandering.between(pace[0], pace[1]);
            wandering.heading_rad += wandering.between(-1.2, 1.2);
        }
        const way: Vec = vec(@sin(wandering.heading_rad), 0, @cos(wandering.heading_rad));
        wandering.input = .{ .velocity = if (stands) splat(0) else way * splat(speed) };
        return wandering.input;
    }
};

/// WHO ASKS: a function of the character's number and the time alone, on numbers no training stream's player draws.
pub const Stick = enum {
    /// `character_input.courseInput`: everything a character is asked for, once.
    course,
    /// Strolls, walks and jogs, each held 2 to 4 s, turning by up to 70 degrees.
    gentle,
    /// From standing to a sprint, held half a second to 3 s, turned any way, reversed, let go.
    wild,
    /// A second of standing, then straight on at a run: what a shove is judged in.
    running,
    /// A second of standing, then a dance: each character a piece of the dances of his own (`Minutes.playFromQueue`).
    dancing,
    /// Twenty seconds of standing, once the stick is let go of: after two seconds of walking, or, every other
    /// character, never touched. What the lab asks before anything else, and longer than any other stick does.
    standing,
    /// A run turned about every three seconds: at 2 m/s or at 3, straight back or up to 40 degrees short of it, by the
    /// character. What a player's keys ask all day, and where he fell the most (robotgpu_plan.md, 4.20).
    turning,
    /// Down on his back, his front or his side, by the character, for nine seconds; then up, and six seconds later off
    /// at a walk. No other stick lets him lie so long: in the lab he then stayed there (robotgpu_plan.md, 4.18).
    lying,
    /// A walk with his facing held: ahead, aside, aslant and back, three seconds each. It is how the game is played,
    /// where he faces the way the camera looks (Simon, Dec 25).
    strafing,
    /// WHAT A GAME's KEYS ASK, AT ITS OWN SPEEDS (`robot_walker.zig`): its walk, 3.78 m/s, any of eight ways with the
    /// facing held, and every third time its run, 6.16 m/s, straight ahead; two seconds each.
    keys,

    /// How long it asks, in seconds.
    pub fn seconds(stick: Stick) f32 {
        return switch (stick) {
            .course, .gentle, .wild => character_input.course_seconds,
            .running => 12,
            .dancing => 21,
            .standing => let_go_at + 20,
            .turning => 1 + 8 * leg_seconds,
            .lying => off_at + 4,
            .strafing => 1 + 8 * strafe_seconds,
            .keys => 1 + 12 * key_seconds,
        };
    }

    pub fn text(stick: Stick) []const u8 {
        return switch (stick) {
            .course => "the course",
            .gentle => "a gentle stick",
            .wild => "a wild stick",
            .running => "a straight run",
            .dancing => "a dance",
            .standing => "a long stand",
            .turning => "turns about",
            .lying => "a long lie",
            .strafing => "a walk with the facing held",
            .keys => "a game's keys",
        };
    }

    const running_speed: f32 = 3;
    const walking_speed: f32 = 1.4;
    /// When whoever walks before he stands is asked to stop, in seconds.
    const let_go_at: f32 = 3;
    /// How long whoever turns about runs one way.
    const leg_seconds: f32 = 3;
    /// When whoever lies is asked up, and when off, in seconds.
    const up_at: f32 = 10;
    const off_at: f32 = 16;
    /// How long whoever walks with his facing held goes one way.
    const strafe_seconds: f32 = 3;
    /// A game's walk and its run, in m/s, and how long one of its keys is held.
    const keys_walk: f32 = 3.78;
    const keys_run: f32 = 6.16;
    const key_seconds: f32 = 2;

    /// WHAT `character`'s PLAYER ASKS, an input a frame of a slot (`robot_stream.SlotShape`: frame 1 is the present),
    /// into `out`. He changes his mind only where a chunk of the policy's begins, every `chunk_frames`, as the players
    /// of a training stream do.
    pub fn askInto(
        stick: Stick,
        character: u32,
        chunk_frames: u32,
        out: []CharacterInput,
    ) void {
        const is_wild: bool = stick == .wild;
        var wandering: Wandering = .init(is_wild, character);
        const first_asked: usize = SlotShape.present + 1;
        for (out, 0..) |*input, frame| {
            const frames_in: usize = frame -| first_asked;
            const may_change: bool = frames_in % chunk_frames == 0;
            if (!may_change) {
                input.* = out[frame - 1];
                continue;
            }
            const now: f32 = _f32(frames_in) * frame_seconds;
            const stands_first: bool = now < 1;
            const walks_now: bool = character % 2 == 1 and !stands_first and now < let_go_at;
            input.* = switch (stick) {
                .course => character_input.courseInput(character, now),
                .gentle, .wild => wandering.inputAt(now),
                .running => .{ .velocity = if (stands_first) splat(0) else vec(0, 0, running_speed) },
                .dancing => .{ .action = if (stands_first) .move else .dance },
                .standing => .{ .velocity = if (walks_now) vec(0, 0, walking_speed) else splat(0) },
                .turning => .{ .velocity = if (stands_first) splat(0) else turningVelocity(character, now - 1) },
                .lying => lyingInput(character, now),
                .strafing => if (stands_first) .{} else strafingInput(character, now - 1),
                .keys => if (stands_first) .{} else keysInput(character, now - 1),
            };
        }
    }

    /// Out along z and back, a leg of each, `running_for` seconds into it.
    fn turningVelocity(character: u32, running_for: f32) Vec {
        const speed: f32 = if (character % 2 == 0) 2 else running_speed;
        const leg: u32 = @trunc(running_for / leg_seconds);
        const comes_back: bool = leg % 2 == 1;
        const short_of_back_deg: f32 = _f32(20 * ((character / 2) % 3));
        const heading_rad: f32 = if (comes_back) pi - radFromDeg(short_of_back_deg) else 0;
        return vec(@sin(heading_rad), 0, @cos(heading_rad)) * splat(speed);
    }

    /// Facing z all along: each of the eight ways once, every next one 135 degrees from the last, begun at another by
    /// each character.
    fn strafingInput(character: u32, walking_for: f32) CharacterInput {
        const leg: u32 = @trunc(walking_for / strafe_seconds);
        const eighths: u32 = (character + 3 * leg) % 8;
        const way_rad: f32 = _f32(eighths) * (pi / 4.0);
        return .{
            .velocity = vec(@sin(way_rad), 0, @cos(way_rad)) * splat(walking_speed),
            .aim_direction = vec(0, 0, 1),
        };
    }

    /// Facing z all along: two walks, each the way 135 degrees from the last one's, then a run straight ahead.
    fn keysInput(character: u32, playing_for: f32) CharacterInput {
        const key: u32 = @trunc(playing_for / key_seconds);
        const runs: bool = key % 3 == 2;
        const walks_before: u32 = key - key / 3;
        const eighths: u32 = (character + 3 * walks_before) % 8;
        const way_rad: f32 = if (runs) 0 else _f32(eighths) * (pi / 4.0);
        return .{
            .velocity = vec(@sin(way_rad), 0, @cos(way_rad)) * splat(if (runs) keys_run else keys_walk),
            .aim_direction = vec(0, 0, 1),
        };
    }

    fn lyingInput(character: u32, now: f32) CharacterInput {
        const sides = [_]CharacterInput.Action{ .lie_on_back, .lie_on_front, .lie_on_side };
        const lies: bool = now >= 1 and now < up_at;
        return .{
            .action = if (lies) sides[character % sides.len] else .move,
            .velocity = if (now >= off_at) vec(0, 0, walking_speed) else splat(0),
        };
    }
};

// ------------------------------------------------------------------------------------------------------------------
// WHAT MOTION MATCHING DOES OF IT
// ------------------------------------------------------------------------------------------------------------------

/// THE THREADS A PIECE OF WORK IS SHARED AMONG: `count` tasks on `io`, or the caller's own.
pub const Threads = struct {
    count: usize = 1,
    io: ?Io = null,
};

/// MINUTES IMAGINED TOGETHER, a few characters' on one thread: their chunks are drawn side by side, which costs a
/// fraction of drawing each alone (`kit_host`).
const Band = struct {
    imaginer: *const Imaginer,
    clips: []dance.Clip,
    inputs: []const []CharacterInput,
    crowd: Crowd,
    room: Imaginer.Room,
    /// [character]: what each is asked now.
    asked: [most_characters]?CharacterInput = @splat(null),

    const most_characters: usize = 8;

    fn init(
        gpa: Allocator,
        stage: *const GenoMotions,
        imaginer: *const Imaginer,
        clips: []dance.Clip,
        inputs: []const []CharacterInput,
        seed: u64,
    ) !Band {
        var crowd: Crowd = try imaginer.makeCrowd(gpa, stage, clips.len, seed);
        errdefer crowd.deinit();
        for (clips, 0..) |clip, character| {
            const width: usize = clip.nq;
            const before: []const f32 = clip.targets[(SlotShape.present - 1) * width ..][0..width];
            const now: []const f32 = clip.targets[SlotShape.present * width ..][0..width];
            try crowd.putOnMotion(character, before, now);
        }
        const room: Imaginer.Room = try .init(gpa, imaginer, most_characters);
        return .{ .imaginer = imaginer, .clips = clips, .inputs = inputs, .crowd = crowd, .room = room };
    }

    fn deinit(band: *Band) void {
        band.room.deinit();
        band.crowd.deinit();
    }

    /// The minutes, from the frame after the present to their ends: a whole number of the imaginer's frames.
    fn play(band: *Band) void {
        const count: usize = band.clips.len;
        const last_frame: usize = band.clips[0].frame_count - 1;
        var now: usize = SlotShape.present;
        while (now < last_frame) : (now += robot_imaginer.frames_apart) {
            for (band.asked[0..count], band.inputs) |*asked, inputs| {
                asked.* = inputs[now + 1];
            }
            band.imaginer.goOn(&band.room, &band.crowd, band.asked[0..count]);
            for (band.clips, 0..) |clip, character| {
                const width: usize = clip.nq;
                const poses: []f32 = clip.targets[now * width ..][0 .. 3 * width];
                const halfway: []f32 = poses[width..][0..width];
                band.crowd.playTwoFrames(character, poses[0..width], halfway, poses[2 * width ..]);
            }
        }
    }

    const Queue = struct {
        bands: []Band,
        next: std.atomic.Value(usize) = .init(0),

        fn playAll(queue: *Queue) void {
            while (true) {
                const index: usize = queue.next.fetchAdd(1, .monotonic);
                if (index >= queue.bands.len) {
                    return;
                }
                queue.bands[index].play();
            }
        }
    };
};

/// WHAT A STICK ASKS, PLAYED: a motion matching character each, from standing, as a clip on Geno and the inputs that
/// played it, a frame each. Played once; judged by at every judgement.
pub const Minutes = struct {
    gpa: Allocator,
    /// What motion matching plays: for a leader who begins again from his follower (`Way.isAnswered`), who has none
    /// without it.
    stage: ?*const GenoMotions = null,
    stick: Stick,
    clips: []dance.Clip,
    pointers: []*const dance.Clip,
    inputs: [][]CharacterInput,
    /// What motion matching was doing at each frame of each, where it played them itself; else none.
    doings: [][]Doing = &.{},

    pub const Options = struct {
        characters: usize = 32,
        chunk_frames: u32 = (robot_stream.PlayerSettings{}).chunk_frames,
        /// How motion matching goes.
        character: matched_character.Settings = robot_stream.default_settings,
        /// How many threads play them, and on what: without an `Io`, the caller's own.
        threads: usize = 1,
        io: ?Io = null,
    };

    /// He stands this long before his minute begins, for his feet to settle.
    const settling_frames: usize = 60;

    pub fn init(
        gpa: Allocator,
        stage: *const GenoMotions,
        stick: Stick,
        options: Options,
    ) !Minutes {
        var arena_state: ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena: Allocator = arena_state.allocator();
        const count: usize = options.characters;
        const rounded_frames: usize = @round(stick.seconds() / frame_seconds);
        const frame_count: usize = SlotShape.present + 1 + rounded_frames;
        const clips: []dance.Clip = try gpa.alloc(dance.Clip, count);
        errdefer gpa.free(clips);
        const inputs: [][]CharacterInput = try gpa.alloc([]CharacterInput, count);
        errdefer gpa.free(inputs);
        const pointers: []*const dance.Clip = try gpa.alloc(*const dance.Clip, count);
        errdefer gpa.free(pointers);
        const doings: [][]Doing = try gpa.alloc([]Doing, count);
        errdefer gpa.free(doings);
        var made: usize = 0;
        errdefer for (clips[0..made], inputs[0..made], doings[0..made]) |*clip, asked, done| {
            clip.deinit();
            gpa.free(asked);
            gpa.free(done);
        };
        for (clips, inputs, pointers, doings, 0..) |*clip, *asked, *pointer, *done, character| {
            asked.* = try gpa.alloc(CharacterInput, frame_count);
            errdefer gpa.free(asked.*);
            done.* = try gpa.alloc(Doing, frame_count);
            errdefer gpa.free(done.*);
            stick.askInto(@intCast(character), options.chunk_frames, asked.*);
            clip.* = try robot_stream.emptyClip(gpa, frame_count, stage.coordinateCount());
            pointer.* = clip;
            made += 1;
        }
        const movers: []Mover = try arena.alloc(Mover, count);
        for (movers) |*mover| {
            mover.* = try Mover.init(arena, stage, options.character);
        }
        const rooms: []Room = try arena.alloc(Room, @max(options.threads, 1));
        for (rooms) |*room| {
            room.* = try Room.init(arena, stage);
        }
        const minutes: Minutes = .{
            .gpa = gpa,
            .stage = stage,
            .stick = stick,
            .clips = clips,
            .pointers = pointers,
            .inputs = inputs,
            .doings = doings,
        };
        var queue: track.CharacterQueue = .{ .count = count };
        if (options.io) |io| {
            var group: Io.Group = .init;
            for (rooms) |*room| {
                group.async(io, playFromQueue, .{ minutes, stage, movers, room, &queue });
            }
            group.await(io) catch |err| {
                assertUnreachable(@src(), "the minutes' tasks were canceled: {s}", .{@errorName(err)});
            };
        } else {
            playFromQueue(minutes, stage, movers, &rooms[0], &queue);
        }
        return minutes;
    }

    /// THE SAME MINUTES PLAYED BY AN IMAGINER, asked the same, each from where motion matching stands as his begins.
    /// Nobody follows it, and it answers nobody: what it does alone, without physics.
    pub fn initImagined(
        gpa: Allocator,
        stage: *const GenoMotions,
        matched: *const Minutes,
        imaginer: *const Imaginer,
        threads: Threads,
    ) !Minutes {
        const count: usize = matched.clips.len;
        var arena_state: ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena: Allocator = arena_state.allocator();
        const clips: []dance.Clip = try gpa.alloc(dance.Clip, count);
        errdefer gpa.free(clips);
        const inputs: [][]CharacterInput = try gpa.alloc([]CharacterInput, count);
        errdefer gpa.free(inputs);
        const pointers: []*const dance.Clip = try gpa.alloc(*const dance.Clip, count);
        errdefer gpa.free(pointers);
        var made: usize = 0;
        errdefer for (clips[0..made], inputs[0..made]) |*clip, asked| {
            clip.deinit();
            gpa.free(asked);
        };
        for (clips, inputs, pointers, matched.clips, matched.inputs) |*clip, *asked, *pointer, played, asked_there| {
            asked.* = try gpa.dupe(CharacterInput, asked_there);
            errdefer gpa.free(asked.*);
            clip.* = try robot_stream.emptyClip(gpa, played.frame_count, played.nq);
            const begun: usize = (SlotShape.present + 1) * played.nq;
            @memcpy(clip.targets[0..begun], played.targets[0..begun]);
            pointer.* = clip;
            made += 1;
        }
        // Made before any thread plays one, for the memory is shared.
        const bands: []Band = try arena.alloc(Band, (count + Band.most_characters - 1) / Band.most_characters);
        var bands_made: usize = 0;
        defer for (bands[0..bands_made]) |*band| {
            band.deinit();
        };
        for (bands, 0..) |*band, index| {
            const first: usize = index * Band.most_characters;
            const end: usize = @min(first + Band.most_characters, count);
            band.* = try Band.init(gpa, stage, imaginer, clips[first..end], inputs[first..end], index + 1);
            bands_made += 1;
        }
        var queue: Band.Queue = .{ .bands = bands };
        if (threads.io) |io| {
            var group: Io.Group = .init;
            for (0..threads.count) |_| {
                group.async(io, Band.Queue.playAll, .{&queue});
            }
            group.await(io) catch |err| {
                assertUnreachable(@src(), "the bands' tasks were canceled: {s}", .{@errorName(err)});
            };
        } else {
            queue.playAll();
        }
        return .{
            .gpa = gpa,
            .stage = stage,
            .stick = matched.stick,
            .clips = clips,
            .pointers = pointers,
            .inputs = inputs,
        };
    }

    pub fn deinit(minutes: *Minutes) void {
        const gpa: Allocator = minutes.gpa;
        for (minutes.clips, minutes.inputs) |*clip, asked| {
            clip.deinit();
            gpa.free(asked);
        }
        for (minutes.doings) |done| {
            gpa.free(done);
        }
        gpa.free(minutes.doings);
        gpa.free(minutes.clips);
        gpa.free(minutes.pointers);
        gpa.free(minutes.inputs);
        minutes.* = undefined;
    }

    /// What motion matching was doing at each frame of character `character`'s minute; none, where nobody kept it.
    fn doingsOf(minutes: *const Minutes, character: usize) []const Doing {
        return if (minutes.doings.len == 0) &.{} else minutes.doings[character];
    }

    fn playFromQueue(
        minutes: Minutes,
        stage: *const GenoMotions,
        movers: []Mover,
        room: *Room,
        queue: *track.CharacterQueue,
    ) void {
        while (queue.take()) |taken| {
            for (taken.first..taken.end) |character| {
                const clip: *dance.Clip = &minutes.clips[character];
                const mover: *Mover = &movers[character];
                // The piece that fits best is the same for all who stand alike: one minute of one dance, 32 times over.
                const draw: f32 = (_f32(character) + 0.5) / _f32(minutes.clips.len);
                const taste: matched_character.Taste = .anyDance(&stage.motions, draw);
                for (0..settling_frames) |_| {
                    mover.step(stage, room, .{}, .{}, clip.targets[0..clip.nq]);
                }
                for (minutes.inputs[character], 0..) |input, frame| {
                    mover.step(stage, room, input, taste, clip.targets[frame * clip.nq ..][0..clip.nq]);
                    minutes.doings[character][frame] = mover.matched.doing;
                    clip.helps[frame] = mover.help();
                }
            }
        }
    }
};

// ------------------------------------------------------------------------------------------------------------------
// WHO IS JUDGED, AND WHAT IS READ
// ------------------------------------------------------------------------------------------------------------------

/// THE LAND SOMEBODY IS JUDGED ON: `field`'s steps, `steepness` times as high as they are. Each begins on a flat place
/// of his own, and motion matching leads him, which knows of no land: what it plays is laid on the steps
/// (`robot_climb.Climber`), as in training.
pub const Land = struct {
    field: robot_ground.Field,
    steepness: f32 = 1,

    /// The ground under `character`, whose minute begins at `pose`.
    fn groundFor(land: Land, character: usize, pose: []const f32) robot_ground.Ground {
        const here: Vec = vec(pose[0], pose[1], 0);
        return .{
            .field = land.field,
            .place = robot_stream.Stream.placeToBegin(land.field, character, here, land.steepness),
        };
    }
};

/// WHO IS JUDGED: a chunk policy, how it follows - every site given, in the tracking regime or from noise - and how it
/// plays alone, none given; on fleets made with `options`, its judge's (`robot_dynaflow_trainer.Run.judge_options`).
/// `imaginer` leads him where an imaginer does (`Way.imagined`); without one he is not judged that way.
pub const Judged = struct {
    model: *rbt.Model,
    options: track.Fleet.Options,
    played: ChunkActor.Played,
    following: learner.ActorSettings,
    from_noise: learner.ActorSettings,
    alone: learner.ActorSettings,
    /// How he saves himself (`Together.savesHimself`); null: as he follows from noise.
    saving: ?learner.ActorSettings = null,
    imaginer: ?*const Imaginer = null,
    /// How he and a leader who answers him keep together (`Way.isAnswered`).
    together: Together = .{},
    /// The steps he is judged on, behind motion matching that begins again from him; null, a flat floor.
    land: ?Land = null,

    /// `following` is how he follows in the tracking regime, and `alone` how he plays by himself: from noise, as he
    /// follows from noise with every site given.
    pub fn init(
        model: *rbt.Model,
        options: track.Fleet.Options,
        played: ChunkActor.Played,
        following: learner.ActorSettings,
        alone: learner.ActorSettings,
    ) Judged {
        var from_noise: learner.ActorSettings = alone;
        from_noise.site_mask = dynaflow.every_site;
        return .{
            .model = model,
            .options = options,
            .played = played,
            .following = following,
            .from_noise = from_noise,
            .alone = alone,
        };
    }

    /// A POLICY READ FROM ITS FILE, judged as its run judges it, to the bit: the run's `recipe` and `seed` say how
    /// (`robot_dynaflow_trainer.Player.judgeSettings`), and `base` is the fleets' task and bodies. It takes no learner
    /// and no device.
    pub fn ofPlayer(
        model: *rbt.Model,
        player: *const trainer.Player,
        recipe: trainer.Recipe,
        seed: u32,
        base: track.Fleet.Options,
    ) !Judged {
        const sites: dynaflow.ConditionSites = dynaflow.ConditionSites.find(base.body_names) orelse {
            return error.NoConditionSites;
        };
        const following: learner.ActorSettings = player.judgeSettings(recipe, seed);
        const alone: learner.ActorSettings = trainer.playedSettingsOf(recipe, following, recipe.play_steps);
        return init(model, player.fleetOptions(base), player.played(sites), following, alone);
    }
};

/// WHO LEADS, AND HOW HE FOLLOWS.
pub const Way = enum {
    /// Motion matching, which goes on without him; he follows in the tracking regime.
    following,
    /// The same, but it begins again from his body when he has strayed (`strayed_metres`), as training's does.
    answered,
    /// It begins again from his body once a round of training besides (`longest_led_seconds`), and he follows FROM
    /// NOISE, as he does alone: how the lab plays behind motion matching one who was handed little in training.
    from_noise,
    /// An imaginer (`Judged.imaginer`) in motion matching's place, which begins again from his body when he has
    /// strayed; he follows in the tracking regime.
    imagined,
    /// Nobody: he is asked, and does it alone.
    alone,

    fn hasLeader(way: Way) bool {
        return way != .alone;
    }

    fn isAnswered(way: Way) bool {
        return way == .answered or way == .from_noise or way == .imagined;
    }

    /// He is handed his leader's motion, by one who answers him.
    fn isHandedAndAnswered(way: Way) bool {
        return way == .answered or way == .imagined;
    }
};

/// THE FIRST OF `names`, commas between them, THAT IS NONE OF `Named`'s, a `Way` or a `Stick`; null where each is one,
/// or no name is given. Whoever judges by names refuses it: its trials would be left out without a word.
pub fn firstUnknown(comptime Named: type, names: []const u8) ?[]const u8 {
    if (names.len == 0) {
        return null;
    }
    var each: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, names, ',');
    return while (each.next()) |name| {
        const is_known: bool = std.meta.stringToEnum(Named, name) != null;
        if (!is_known) {
            break name;
        }
    } else null;
}

/// A SHOVE to every character at once, `at_seconds` into the minute: `speed` of it added to all of him, one way after
/// another round the circle from `way_rad`. He may be down for `up_again_seconds` after it.
pub const Shove = struct {
    at_seconds: f32 = 5,
    speed: f32 = 3,
    way_rad: f32 = 0,
    up_again_seconds: f32 = 6,

    /// So hard that nobody stays on his feet: what a character led up from the floor is judged by.
    pub const to_the_floor: Shove = .{ .speed = 6 };

    /// In the middle of a dance, as hard as Stubborn's robot is pushed in one (arXiv 2606.12814; robotgpu_plan.md,
    /// 4.30). What counts is whether he comes back behind his leader (`Comeback`): he has the rest of the dance for it.
    pub const in_a_dance: Shove = .{ .speed = 5, .up_again_seconds = 16 };
};

/// Standing, his head is this high at least, of its height as his minute begins; down, no higher than that.
const up_share: f32 = robot_stream.up_share;
const down_share: f32 = robot_stream.down_share;

/// Bent over for this long while motion matching stands, he has fallen though he is on his feet: he can settle so and
/// stay, which a count of heads on the floor calls up (Charlie2, Dec 22).
const most_bent_seconds: f32 = 1;

/// Following from noise, his leader begins again from him after so long at the latest: a round of training, 33
/// decisions, where one who is told the input alone is shown a motion from his own body.
const longest_led_seconds: f32 = 1.1;

/// Asked to be up again after a lie, he has this long; and led up from where a shove put him, he is shown a way from
/// where he lies again as often, as the lab shows him (`robot_lab.ChunkShow.follower_rise_seconds`).
const rise_seconds: f32 = robot_stream.rise_seconds;

/// Up after a shove once his head has been up this long: one thrown through the air is not on his feet.
const held_up_seconds: f32 = 0.5;

/// Back behind his leader after a shove (`Comeback`): his pose no farther from its than this, in metres, for so long on
/// end. Farther than this he saves himself, and does not follow; unshoved, he dances at half of it.
const back_apart_metres: f32 = (robot_stream.Together{}).saves_himself_apart_metres;
const held_back_seconds: f32 = 1;

/// The same velocity asked this long is one he has had the time to take up: from then on it is read how he goes.
const settled_seconds: f32 = 1.5;

/// Under this, in m/s, he is not asked to go anywhere.
const least_asked_speed: f32 = 0.3;

/// How fast he drifts is his velocity averaged over about this long: a sway is not a walk.
const drift_seconds: f32 = 0.5;

/// A foot swings while it goes over the floor at this speed at least, in m/s; a swing of so many moments and more that
/// goes farther than this, in metres, is a step.
const least_swing_speed: f32 = 0.4;
const least_swing_moments: u32 = 3;
const least_step_metres: f32 = 0.05;

/// A toe is on the floor while it is no higher than this above where it rests, in metres.
const toe_down_metres: f32 = 0.025;

/// Feet and hands that go slower than this beside the root, in m/s, hardly move.
const still_speed: f32 = 0.25;

/// Steps are read once he has been asked the same for so long, in seconds.
const taken_up_seconds: f32 = 1;

/// WHERE A MOTION WOULD HAVE TO PUSH THE FLOOR is read from its centre of mass now, so many moments before and so many
/// after: 0.1 s each way, where a moment is a decision.
const push_moments: usize = 3;

/// How far a sole goes on behind the ankle and beyond the toes' joint, and half as wide as it is, in metres.
const heel_metres: f32 = 0.05;
const toe_tip_metres: f32 = 0.07;
const half_sole_metres: f32 = 0.04;

/// A push farther than this outside of the feet, in metres, is one that no body could have made.
const most_outside_metres: f32 = 0.1;

/// HOW FAR SOMETHING WAS, decision after decision: a count for every half centimetre up to four metres, for a sprint's
/// step is over two; the last those farther.
const Spread = struct {
    counts: [bin_count]u32 = @splat(0),

    const bin_count: usize = 800;
    const bin_metres: f32 = 0.005;

    fn see(spread: *Spread, metres: f32) void {
        const bin: usize = @trunc(@min(metres / bin_metres, _f32(bin_count - 1)));
        spread.counts[bin] += 1;
    }

    fn add(spread: *Spread, other: Spread) void {
        for (&spread.counts, other.counts) |*count, more| {
            count.* += more;
        }
    }

    fn total(spread: Spread) u64 {
        var sum: u64 = 0;
        for (spread.counts) |count| {
            sum += count;
        }
        return sum;
    }

    /// What `share` of them were under, in metres: the middle of its half centimetre. 0 where nothing was seen.
    pub fn ofShare(spread: Spread, share: f64) f32 {
        const seen: u64 = spread.total();
        if (seen == 0) {
            return 0;
        }
        var bin: usize = 0;
        var under: u64 = spread.counts[0];
        while (_f64(under) < share * _f64(seen)) {
            bin += 1;
            under += spread.counts[bin];
        }
        return (_f32(bin) + 0.5) * bin_metres;
    }

    pub fn median(spread: Spread) f32 {
        return spread.ofShare(0.5);
    }

    /// The share of them that were `metres` or more.
    pub fn shareOver(spread: Spread, metres: f32) f64 {
        const first: usize = @round(metres / bin_metres);
        var over: u64 = 0;
        for (spread.counts[@min(first, bin_count)..]) |count| {
            over += count;
        }
        return _f64(over) / _f64(@max(spread.total(), 1));
    }
};

/// A BODY AT ONE MOMENT, as far as it is read.
const BodyMoment = struct {
    head_height: f32,
    root_velocity: Vec,
    heading_rad: f32,
    /// Its bodies' mean speed beside its root's, in m/s.
    limbs_speed: f32,

    /// `state` where the ground's level is `level`.
    fn of(
        state: track.State,
        fleet: *const track.Fleet,
        head: usize,
        level: f32,
    ) BodyMoment {
        const root: usize = fleet.root;
        const root_velocity: Vec = state.velocities[root];
        var speed_sum: f32 = 0;
        for (state.velocities[1..]) |velocity| {
            speed_sum += length3(velocity - root_velocity);
        }
        return .{
            .head_height = state.positions[head][2] - level,
            .root_velocity = root_velocity,
            .heading_rad = fleet.headingRad(state.rotations[root]),
            .limbs_speed = speed_sum / _f32(state.velocities.len - 1),
        };
    }
};

/// THE BODIES A GAIT IS READ FROM, by their places in `model`.
pub const GaitBodies = struct {
    model: *const rbt.Model,
    root: usize,
    head: usize,
    feet: [2]usize,
    toes: [2]usize,
    hands: [2]usize,

    /// Where they are at a moment, and the whole body's centre of mass.
    pub const Places = struct {
        root: Vec,
        head: Vec,
        feet: [2]Vec,
        toes: [2]Vec,
        hands: [2]Vec,
        centre_of_mass: Vec,
        /// What pushes it beside the floor, as a share of its weight: a helping hand (`dance.Clip.helps`).
        help: Vec = splat(0),
    };

    /// Geno's, among `body_names`.
    pub fn find(model: *const rbt.Model, body_names: []const []const u8) !GaitBodies {
        var found: [8]usize = undefined;
        const names = [found.len][]const u8{
            "Hips", "Head", "LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase", "LeftHand", "RightHand",
        };
        for (&found, names) |*body, name| {
            body.* = track.bodyIndexByName(body_names, name) orelse return error.UnknownGaitBody;
        }
        return .{
            .model = model,
            .root = found[0],
            .head = found[1],
            .feet = found[2..4].*,
            .toes = found[4..6].*,
            .hands = found[6..8].*,
        };
    }

    /// Of a figure whose bodies are at `positions`, turned by `rotations`.
    fn placesOf(
        bodies: GaitBodies,
        positions: []const Vec,
        rotations: []const Quat,
    ) Places {
        const model: *const rbt.Model = bodies.model;
        const offsets: []const Vec = model.body_centre_of_mass_offset;
        var mass: f32 = 0;
        var weighted: Vec = splat(0);
        for (positions, rotations, model.body_mass, offsets) |position, rotation, body_mass, offset| {
            mass += body_mass;
            weighted += (position + rotate(rotation, offset)) * splat(body_mass);
        }
        return .{
            .root = positions[bodies.root],
            .head = positions[bodies.head],
            .feet = .{ positions[bodies.feet[0]], positions[bodies.feet[1]] },
            .toes = .{ positions[bodies.toes[0]], positions[bodies.toes[1]] },
            .hands = .{ positions[bodies.hands[0]], positions[bodies.hands[1]] },
            .centre_of_mass = weighted / splat(mass),
        };
    }

    /// Of the figure that `clip` has at `frame`. `data` is scratch.
    fn placesAt(
        bodies: GaitBodies,
        data: *rbt.Data,
        clip: *const dance.Clip,
        frame: usize,
    ) Places {
        @memcpy(data.joint_positions, clip.targets[frame * clip.nq ..][0..clip.nq]);
        rbt.kinematics(bodies.model, data);
        var places: Places = bodies.placesOf(data.body_positions, data.body_orientations);
        places.help = clip.helpAt(frame);
        return places;
    }
};

/// HOW A FIGURE GOES, which a count of those who stay up cannot see: one who shuffles, or only stands, seldom falls.
/// Read from where its bodies are and nothing else (`GaitReader`), so that whatever plays it is read alike.
pub const Gait = struct {
    /// ITS STEPS, asked to go somewhere: how far a foot goes over the floor in one swing, and how high it is lifted of
    /// it. And how far as it dances, which is less.
    step_lengths: Spread = .{},
    step_lifts: Spread = .{},
    dance_step_lengths: Spread = .{},
    /// ITS SPEED the way it is asked to go: in the first second after it was asked, and from then on.
    at_first: Going = .{},
    going: Going = .{},
    /// ITS TOES ON THE FLOOR, whatever is asked, while it is up: how far they slid, and for how long they were there.
    metres_slid: f64 = 0,
    seconds_on_toes: f64 = 0,
    /// ITS DANCE: how many moments of it, and in how many of those its feet and hands hardly moved.
    danced_moments: u32 = 0,
    still_moments: u32 = 0,
    /// COULD A BODY DO IT? How far outside of the feet on the floor its motion would have to push it, while it is up
    /// (`GaitReader.pushOutside`). A simulated body's lie in its feet or within a few centimetres of them. Twice: as it
    /// was read until Dec 27, which takes a foot for up until its toe is down, and all of the push for the floor's; and
    /// with the feet that stand on their heels, and without the helping hand's push.
    pushes_outside: Spread = .{},
    pushes_left: Spread = .{},

    /// How far it went the way asked, of how far it was asked to go.
    pub const Going = struct {
        metres: f64 = 0,
        asked_metres: f64 = 0,

        pub fn share(going: Going) f64 {
            return going.metres / @max(going.asked_metres, 1.0e-9);
        }

        fn add(going: *Going, other: Going) void {
            going.metres += other.metres;
            going.asked_metres += other.asked_metres;
        }
    };

    /// How fast its toes slide while they are on the floor, in m/s.
    pub fn slideSpeed(gait: Gait) f64 {
        return gait.metres_slid / @max(gait.seconds_on_toes, 1.0e-9);
    }

    /// The share of its dance it hardly moves in.
    pub fn stillShare(gait: Gait) f64 {
        return _f64(gait.still_moments) / _f64(@max(gait.danced_moments, 1));
    }

    /// The share of its moments that no body could have done.
    pub fn impossibleShare(gait: Gait) f64 {
        return gait.pushes_outside.shareOver(most_outside_metres);
    }

    /// And of those that none could have done on its heels and with the help that it had.
    pub fn impossibleShareLeft(gait: Gait) f64 {
        return gait.pushes_left.shareOver(most_outside_metres);
    }

    fn add(gait: *Gait, other: Gait) void {
        inline for (.{
            "step_lengths",
            "step_lifts",
            "dance_step_lengths",
            "at_first",
            "going",
            "pushes_outside",
            "pushes_left",
        }) |name| {
            @field(gait, name).add(@field(other, name));
        }
        inline for (.{ "metres_slid", "seconds_on_toes", "danced_moments", "still_moments" }) |name| {
            @field(gait, name) += @field(other, name);
        }
    }
};

/// WHAT HIS GOING COSTS HIS BODY (`rbt.BodyEffort`), while he is on his feet and asked to go somewhere, and how stiff
/// he makes himself for it: what no look at where his bodies are tells (`Gait`). Motion matching has neither, for
/// nothing drives it.
pub const Effort = struct {
    /// How far he went the way he was asked, in metres, and for how long.
    metres: f64 = 0,
    seconds: f64 = 0,
    /// The work of his joints for each kilogram of him, in joules: what they give and what they brake alike.
    work: f64 = 0,
    /// The mean square of the torques about his joints' axes, in (N m)^2, times how long; and of their accelerations,
    /// in (rad/s^2)^2.
    torque_square_seconds: f64 = 0,
    acceleration_square_seconds: f64 = 0,
    /// HOW FAST THE SPRINGS OF HIS LIMBS ARE, his own choice (`rbt.limbSpringFrequency`), by what a limb does.
    leg_down: Springs = .{},
    leg_up: Springs = .{},
    arms: Springs = .{},
    back: Springs = .{},

    /// Springs seen decision after decision: their frequencies in Hz, summed as logarithms, for twice as fast and half
    /// as fast are as far from each other.
    pub const Springs = struct {
        seen: f64 = 0,
        octaves: f64 = 0,
        octave_squares: f64 = 0,

        fn see(springs: *Springs, frequency: f32) void {
            const octave: f64 = @log2(@max(_f64(frequency), 1.0e-3));
            springs.seen += 1;
            springs.octaves += octave;
            springs.octave_squares += octave * octave;
        }

        /// The middle of them, in Hz; 0 where none was seen.
        pub fn middle(springs: Springs) f64 {
            return if (springs.seen == 0) 0 else @exp2(springs.octaves / springs.seen);
        }

        /// How many times faster than the middle a fast one is, or slower a slow one: two of three lie within.
        pub fn factor(springs: Springs) f64 {
            const seen: f64 = @max(springs.seen, 1);
            const mean: f64 = springs.octaves / seen;
            return @exp2(@sqrt(@max(springs.octave_squares / seen - mean * mean, 0)));
        }
    };

    /// Joules for each kilogram and metre. All that a person burns to walk is about 3.3, in food (Wikipedia, "Cost of
    /// transport").
    pub fn workAMetre(effort: Effort) f64 {
        return effort.work / @max(effort.metres, 1.0e-9);
    }

    /// The torque about an axis of his joints, in N m: the root of its mean square.
    pub fn torque(effort: Effort) f64 {
        return @sqrt(effort.torque_square_seconds / @max(effort.seconds, 1.0e-9));
    }

    /// The acceleration about an axis of his joints, in rad/s^2: the root of its mean square. Of 28, a calm walk needs
    /// about 10; the rest is trembling (robotgpu_plan.md, 4.34).
    pub fn acceleration(effort: Effort) f64 {
        return @sqrt(effort.acceleration_square_seconds / @max(effort.seconds, 1.0e-9));
    }

    fn add(effort: *Effort, other: Effort) void {
        inline for (@typeInfo(Effort).@"struct".field_names) |name| {
            if (@TypeOf(@field(effort, name)) == Springs) {
                inline for (@typeInfo(Springs).@"struct".field_names) |number| {
                    @field(@field(effort, name), number) += @field(@field(other, name), number);
                }
            } else {
                @field(effort, name) += @field(other, name);
            }
        }
    }
};

/// WHAT IS ASKED, and for how long it has been the same.
const AskedFor = struct {
    input: CharacterInput = .{},
    seconds: f32 = 0,

    /// `seconds` on, `input` is asked. A jump makes it new: a stick that turns a little at every moment, as the
    /// course's does, goes on asking for one thing.
    fn see(asked: *AskedFor, input: CharacterInput, seconds: f32) void {
        const is_new: bool = input.asksMuchElse(asked.input);
        asked.* = .{ .input = input, .seconds = if (is_new) 0 else asked.seconds + seconds };
    }

    fn isToGo(asked: AskedFor) bool {
        return asked.input.action == .move and length3(asked.input.velocity) > least_asked_speed;
    }

    fn isToDance(asked: AskedFor) bool {
        return asked.input.action == .dance;
    }

    /// He has had the time to take it up.
    fn isTakenUp(asked: AskedFor) bool {
        return asked.seconds >= taken_up_seconds;
    }
};

/// A FIGURE's GAIT READ AS IT GOES, a moment after another.
const GaitReader = struct {
    /// As it was first seen, standing: its head's height, its toes', and its ankles'.
    standing_height: f32,
    resting_heights: [2]f32,
    resting_ankles: [2]f32,
    /// Where it was at the last moments, the newest last.
    last: [2 * push_moments + 1]GaitBodies.Places,
    /// Each foot's swing so far.
    swings: [2]Swing = @splat(.{}),

    const Swing = struct {
        moments: u32 = 0,
        from: Vec = splat(0),
        highest: f32 = 0,
    };

    /// First seen at `places`, standing.
    fn init(places: GaitBodies.Places) GaitReader {
        return .{
            .standing_height = places.head[2],
            .resting_heights = .{ places.toes[0][2], places.toes[1][2] },
            .resting_ankles = .{ places.feet[0][2], places.feet[1][2] },
            .last = @splat(places),
        };
    }

    fn overFloor(from: Vec, to: Vec) f32 {
        return hypot(to[0] - from[0], to[1] - from[1]);
    }

    fn isDown(reader: *const GaitReader, side: usize, toe: Vec) bool {
        return toe[2] < reader.resting_heights[side] + toe_down_metres;
    }

    /// Its ankle is as low as over a heel that stands, whose toe may still point up: a walker's heel comes down 0.1 to
    /// 0.16 s before the toe.
    fn isOnTheHeel(reader: *const GaitReader, side: usize, foot: Vec) bool {
        return foot[2] < reader.resting_ankles[side] + toe_down_metres;
    }

    /// `seconds` on, it is at `now`, having been asked `asked`.
    fn see(
        reader: *GaitReader,
        gait: *Gait,
        now: GaitBodies.Places,
        asked: AskedFor,
        seconds: f32,
    ) void {
        const before: GaitBodies.Places = reader.last[reader.last.len - 1];
        copyForwards(GaitBodies.Places, reader.last[0 .. reader.last.len - 1], reader.last[1..]);
        reader.last[reader.last.len - 1] = now;
        reader.seeSteps(gait, before, now, asked, seconds);
        if (asked.isToGo()) {
            const speed: f32 = length3(asked.input.velocity);
            const asked_way: Vec = dynaflow.toRobotWorld(asked.input.velocity) / splat(speed);
            const going: *Gait.Going = if (asked.isTakenUp()) &gait.going else &gait.at_first;
            going.metres += dot3(now.root - before.root, asked_way);
            going.asked_metres += speed * seconds;
        }
        const is_up: bool = now.head[2] > up_share * reader.standing_height;
        if (is_up) {
            for (before.toes, now.toes, 0..) |toe_before, toe_now, side| {
                const stays_down: bool = reader.isDown(side, toe_before) and reader.isDown(side, toe_now);
                if (stays_down) {
                    gait.metres_slid += overFloor(toe_before, toe_now);
                    gait.seconds_on_toes += seconds;
                }
            }
            if (reader.pushOutside(seconds, .floor_alone_on_toes)) |metres| {
                gait.pushes_outside.see(metres);
            }
            if (reader.pushOutside(seconds, .helped_on_heels_too)) |metres| {
                gait.pushes_left.see(metres);
            }
        }
        const dances: bool = asked.isToDance() and asked.isTakenUp();
        if (dances) {
            var gone: f32 = 0;
            for ([_][2]Vec{ before.feet, before.hands }, [_][2]Vec{ now.feet, now.hands }) |were, are| {
                for (were, are) |was, is| {
                    gone += length3((is - now.root) - (was - before.root));
                }
            }
            const feet_and_hands: f32 = 4;
            const hardly_moves: bool = gone / (feet_and_hands * seconds) < still_speed;
            gait.danced_moments += 1;
            gait.still_moments += if (hardly_moves) 1 else 0;
        }
    }

    /// Its feet, from `before` to `now`: a swing is a step where it ends, whole, by what is asked then.
    fn seeSteps(
        reader: *GaitReader,
        gait: *Gait,
        before: GaitBodies.Places,
        now: GaitBodies.Places,
        asked: AskedFor,
        seconds: f32,
    ) void {
        for (&reader.swings, before.feet, now.feet) |*swing, foot_before, foot_now| {
            const speed: f32 = overFloor(foot_before, foot_now) / seconds;
            const swings_on: bool = speed >= least_swing_speed;
            if (swings_on) {
                const begins: bool = swing.moments == 0;
                if (begins) {
                    swing.* = .{ .from = foot_before, .highest = foot_before[2] };
                }
                swing.moments += 1;
                swing.highest = @max(swing.highest, foot_now[2]);
                continue;
            }
            const gone: f32 = overFloor(swing.from, foot_before);
            const was_a_step: bool = swing.moments >= least_swing_moments and gone > least_step_metres;
            const counts: bool = was_a_step and asked.isTakenUp();
            if (counts and asked.isToGo()) {
                gait.step_lengths.see(gone);
                gait.step_lifts.see(swing.highest - @min(swing.from[2], foot_before[2]));
            } else if (counts and asked.isToDance()) {
                gait.dance_step_lengths.see(gone);
            }
            swing.moments = 0;
        }
    }

    /// HOW FAR OUTSIDE OF ITS FEET ON THE FLOOR ITS MOTION WOULD HAVE TO PUSH IT, in metres, at the middle of the last
    /// moments; null while it flies, or while neither foot is down.
    ///
    /// The floor's push speeds the body up, and turns it over unless it points at the centre of mass c. So a body going
    /// at the acceleration a is pushed at one place, c - a * height / (g + a's own height). Where that is not under a
    /// foot, no body could have moved so: it would have fallen over. What its limbs' own turning adds is left out.
    ///
    /// Read `.floor_alone_on_toes`, a foot whose toe is down pushes with all of its sole. Read `.helped_on_heels_too`,
    /// a is what the helping hand leaves for the floor to give, and a foot pushes with what of it is down, its heel,
    /// its toes or both: captured walks then read 0 to 1 % impossible, where the other reading finds 3 to 9 %.
    fn pushOutside(
        reader: *const GaitReader,
        seconds: f32,
        how: enum { floor_alone_on_toes, helped_on_heels_too },
    ) ?f32 {
        const is_helped: bool = how == .helped_on_heels_too;
        const middle: GaitBodies.Places = reader.last[push_moments];
        const centre: Vec = middle.centre_of_mass;
        const change: Vec =
            reader.last[0].centre_of_mass - splat(2) * centre + reader.last[2 * push_moments].centre_of_mass;
        const span: f32 = _f32(push_moments) * seconds;
        const gravity: f32 = 9.81;
        const helped: Vec = if (is_helped) middle.help * splat(gravity) else splat(0);
        const acceleration: Vec = change / splat(span * span) - helped;
        const push: f32 = gravity + acceleration[2];
        const least_push: f32 = 0.3 * gravity;
        if (push < least_push) {
            return null;
        }
        const pushed_at: Vec = centre - acceleration * splat(centre[2] / push);
        var corners: [16]Vec = undefined;
        var corner_count: usize = 0;
        for (middle.feet, middle.toes, 0..) |foot, toe, side| {
            const toes_are_down: bool = reader.isDown(side, toe);
            const heel_is_down: bool = if (is_helped) reader.isOnTheHeel(side, foot) else toes_are_down;
            const sole: Vec = toe - foot;
            const along: Vec = vec(sole[0], sole[1], 0) / splat(@max(hypot(sole[0], sole[1]), 1.0e-6));
            const across: Vec = vec(-along[1], along[0], 0) * splat(half_sole_metres);
            const heel: [2]Vec = .{ foot - along * splat(heel_metres), foot + along * splat(heel_metres) };
            const toes: [2]Vec = .{ toe - along * splat(heel_metres), toe + along * splat(toe_tip_metres) };
            for ([2][2]Vec{ heel, toes }, [2]bool{ heel_is_down, toes_are_down }) |ends, is_down| {
                if (!is_down) {
                    continue;
                }
                for (ends) |end| {
                    corners[corner_count..][0..2].* = .{ end - across, end + across };
                    corner_count += 2;
                }
            }
        }
        if (corner_count == 0) {
            return null;
        }
        // Outside of the shape around them by the most that it is past all of them, whichever way one looks.
        const way_count: usize = 64;
        var outside: f32 = 0;
        for (0..way_count) |index| {
            const turns: f32 = _f32(index) / way_count;
            const way: Vec = vec(cosTurns(turns), sinTurns(turns), 0);
            var reach: f32 = -inf(f32);
            for (corners[0..corner_count]) |corner| {
                reach = @max(reach, dot3(corner, way));
            }
            outside = @max(outside, dot3(pushed_at, way) - reach);
        }
        return outside;
    }
};

/// HIS GAIT AND MOTION MATCHING's, read at the same moments of the same minute, both asked the same.
const GaitWatch = struct {
    own: GaitReader,
    matched: GaitReader,
    asked: AskedFor = .{},

    fn init(own: GaitBodies.Places, matched: GaitBodies.Places) GaitWatch {
        return .{ .own = GaitReader.init(own), .matched = GaitReader.init(matched) };
    }

    /// `seconds` on, both asked `input`: he is at `own`, it at `matched`.
    fn see(
        watch: *GaitWatch,
        own_gait: *Gait,
        matched_gait: *Gait,
        own: GaitBodies.Places,
        matched: GaitBodies.Places,
        input: CharacterInput,
        seconds: f32,
    ) void {
        watch.asked.see(input, seconds);
        watch.own.see(own_gait, own, watch.asked, seconds);
        watch.matched.see(matched_gait, matched, watch.asked, seconds);
    }
};

/// WHAT A JUDGEMENT READ, as sums over its characters.
pub const Reading = struct {
    characters: u32 = 0,
    /// Those who fell - behind a leader who goes on, as the judge's fleets end an episode; the others, down when they
    /// are not asked to be, a rise's time given; either way, bent over for a second - how many of them were so, never
    /// down; and how long the characters were watched: each to his fall, or the minute's end.
    fell: u32 = 0,
    bent: u32 = 0,
    seconds_watched: f64 = 0,
    /// FOLLOWING: how far his root was from motion matching's, drift and all, and how far his bodies were, both roots
    /// put together; and, of those who fell behind a leader who goes on, how many had lost their place a second before
    /// (`Straying`).
    root_apart: Spread = .{},
    bodies_apart: Spread = .{},
    strayed: u32 = 0,
    /// How many times his leader began again from him (`Way.isAnswered`).
    answers: u32 = 0,
    /// WITH A LEADER WHO ANSWERS HIM: for how long he saved himself (`Together.saves_himself_apart_metres`).
    seconds_saving_himself: f64 = 0,
    /// ON THE LAND: how far the ground's level went up and down under his hips, both ways added up, until he fell.
    metres_climbed: f64 = 0,
    /// WHERE A FORCE HELPS HIM (`track.Help`): how hard it pulled, as a share of his weight, times how long.
    helped_share_seconds: f64 = 0,
    /// ALONE, OR WITH A LEADER WHO BEGINS AGAIN FROM HIM. Asked to lie down: how many were, how many lay as it was last
    /// asked, and how many were up again in time.
    asked_to_lie: u32 = 0,
    lay: u32 = 0,
    rose: u32 = 0,
    /// SHOVED (`Shove`): how many went down of it, how many of those were up again in the time they had, and how long
    /// these took, from the shove to their feet.
    floored: u32 = 0,
    got_up: u32 = 0,
    seconds_to_rise: f64 = 0,
    /// SHOVED, WITH A LEADER WHO BEGINS AGAIN FROM HIM: how many were on their feet until then, how many of those were
    /// back behind their leader as the minute ended (`Comeback`), and how long after the shove these had been back.
    shoved: u32 = 0,
    came_back: u32 = 0,
    seconds_to_come_back: f64 = 0,
    /// Going somewhere, as asked for a while (`settled_seconds`): his speed that way over the speed asked, and how far
    /// from the way he is asked to face he faces, in radians, summed over so many decisions (`seeGoing`).
    going: u32 = 0,
    speed_share_sum: f64 = 0,
    turned_away_sum: f64 = 0,
    /// HOW HE GOES, whoever leads him, and how motion matching does at the same moments.
    gait: Gait = .{},
    matched_gait: Gait = .{},
    /// What it costs him.
    effort: Effort = .{},
    /// How fast his limbs move, his bodies' mean speed beside his root's, and motion matching's at the same moments:
    /// asked to go somewhere, and asked to dance.
    travelling: Limbs = .{},
    dancing: Limbs = .{},
    /// Asked to stand, for a while already (`settled_seconds`): how far he drifts in a second (`drift_seconds`).
    standing: Spread = .{},
    /// Those on their feet as the minute ended.
    up_at_the_end: u32 = 0,

    const Limbs = struct {
        own_sum: f64 = 0,
        matched_sum: f64 = 0,

        /// His limbs' speed, as a share of motion matching's.
        pub fn share(limbs: Limbs) f64 {
            return limbs.own_sum / @max(limbs.matched_sum, 1.0e-9);
        }

        fn see(limbs: *Limbs, own: BodyMoment, matched: BodyMoment) void {
            limbs.own_sum += own.limbs_speed;
            limbs.matched_sum += matched.limbs_speed;
        }

        fn add(limbs: *Limbs, other: Limbs) void {
            limbs.own_sum += other.own_sum;
            limbs.matched_sum += other.matched_sum;
        }
    };

    fn add(reading: *Reading, other: Reading) void {
        inline for (.{
            "characters",      "fell",                   "bent",    "seconds_watched", "asked_to_lie",
            "lay",             "rose",                   "going",   "speed_share_sum", "turned_away_sum",
            "up_at_the_end",   "strayed",                "answers", "floored",         "got_up",
            "seconds_to_rise", "seconds_saving_himself", "shoved",  "came_back",       "seconds_to_come_back",
            "metres_climbed",  "helped_share_seconds",
        }) |name| {
            @field(reading, name) += @field(other, name);
        }
        reading.gait.add(other.gait);
        reading.matched_gait.add(other.matched_gait);
        reading.effort.add(other.effort);
        reading.root_apart.add(other.root_apart);
        reading.bodies_apart.add(other.bodies_apart);
        reading.travelling.add(other.travelling);
        reading.dancing.add(other.dancing);
        reading.standing.add(other.standing);
    }

    /// How many seconds of watching a fall: all of it, where nobody fell.
    pub fn secondsAFall(reading: Reading) f64 {
        return reading.seconds_watched / _f64(@max(reading.fell, 1));
    }

    /// His speed the way he is asked to go, as a share of the speed asked.
    pub fn speedShare(reading: Reading) f64 {
        return reading.speed_share_sum / _f64(@max(reading.going, 1));
    }

    /// One more moment of going somewhere as asked: at `root_velocity`, facing `heading_rad`, in the robot's world.
    fn seeGoing(
        reading: *Reading,
        input: CharacterInput,
        root_velocity: Vec,
        heading_rad: f32,
    ) void {
        const asked_speed: f32 = length3(input.velocity);
        const asked_way: Vec = dynaflow.toRobotWorld(input.velocity) / splat(asked_speed);
        const asked_facing: Vec = if (input.aim_direction) |aim| dynaflow.toRobotWorld(aim) else asked_way;
        const facing_rad: f32 = atan2Rad(asked_facing[1], asked_facing[0]);
        reading.going += 1;
        reading.speed_share_sum += dot3(root_velocity, asked_way) / asked_speed;
        reading.turned_away_sum += @abs(wrapAngleRad(heading_rad - facing_rad));
    }

    /// HOW MOTION MATCHING ITSELF GOES where its player asks it to, in `minutes`: its speed and its facing, and nothing
    /// else. Whoever follows it goes no better: read it beside his.
    pub fn ofItsLeader(minutes: *const Minutes) Reading {
        const model: *const rbt.Model = minutes.stage.?.model;
        const rest_rotation: Quat = model.body_rest_rotation[1];
        const root_facing: Vec = rbt.rootAxisAtRest(rest_rotation, geno.tracking_task.rest_facing);
        const root_up: Vec = rbt.rootUpAxis(rest_rotation);
        var reading: Reading = .{ .characters = _u32(minutes.clips.len) };
        for (minutes.clips, minutes.inputs) |*clip, inputs| {
            var asked: AskedFor = .{};
            for (SlotShape.present + 1..clip.frame_count) |frame| {
                const input: CharacterInput = inputs[frame];
                asked.see(input, frame_seconds);
                const has_settled: bool = asked.seconds >= settled_seconds;
                if (!asked.isToGo() or !has_settled) {
                    continue;
                }
                const now: []const f32 = clip.targets[frame * clip.nq ..][0..clip.nq];
                const before: []const f32 = clip.targets[(frame - 1) * clip.nq ..][0..clip.nq];
                const root_velocity: Vec = vec(now[0] - before[0], now[1] - before[1], 0) / splat(frame_seconds);
                const root_rotation: Quat = now[3..7].*;
                const heading_rad: f32 = track.untiltedHeadingRad(root_rotation, root_facing, root_up);
                reading.seeGoing(input, root_velocity, heading_rad);
            }
        }
        return reading;
    }

    /// HOW A LEADER GOES BY ITSELF, nobody behind it: all that is read of it beside whoever follows it - its speed and
    /// its facing (`ofItsLeader`), its gait, as `gait`, a moment every `decide_every` frames, and the helping hand's
    /// push that it names (`dance.Clip.helps`).
    pub fn ofLeaderAlone(
        gpa: Allocator,
        bodies: GaitBodies,
        minutes: *const Minutes,
        decide_every: usize,
    ) !Reading {
        var reading: Reading = .ofItsLeader(minutes);
        const beside_itself: Reading = try .ofMinutes(gpa, bodies, minutes, minutes, decide_every);
        reading.gait = beside_itself.gait;
        for (minutes.clips) |*clip| {
            for (SlotShape.present + 1..clip.frame_count) |frame| {
                reading.helped_share_seconds += length3(clip.helpAt(frame)) * frame_seconds;
                reading.seconds_watched += frame_seconds;
            }
        }
        return reading;
    }

    /// HOW THE CHARACTERS OF `own` GO BESIDE THOSE OF `matched`, the same minutes played by another: their gaits, and
    /// nothing else, a moment every `decide_every` frames after the present, as a judged character's.
    pub fn ofMinutes(
        gpa: Allocator,
        bodies: GaitBodies,
        own: *const Minutes,
        matched: *const Minutes,
        decide_every: usize,
    ) !Reading {
        var data: rbt.Data = try .init(gpa, bodies.model);
        defer data.deinit();
        const seconds: f32 = _f32(decide_every) * frame_seconds;
        var reading: Reading = .{ .characters = _u32(own.clips.len) };
        for (own.clips, matched.clips, matched.inputs) |*own_clip, *matched_clip, inputs| {
            const first: usize = SlotShape.present + decide_every;
            var gaits: GaitWatch = .init(
                bodies.placesAt(&data, own_clip, first),
                bodies.placesAt(&data, matched_clip, first),
            );
            var frame: usize = first + decide_every;
            while (frame < own_clip.frame_count) : (frame += decide_every) {
                const own_places: GaitBodies.Places = bodies.placesAt(&data, own_clip, frame);
                const matched_places: GaitBodies.Places = bodies.placesAt(&data, matched_clip, frame);
                const input: CharacterInput = inputs[frame];
                gaits.see(&reading.gait, &reading.matched_gait, own_places, matched_places, input, seconds);
            }
        }
        return reading;
    }

    /// WHAT OF HIS GOING IS NOT MOTION MATCHING's (robotgpu_plan.md, 4.23): each a reason to look at him before his
    /// falls are counted, for whoever stands about seldom falls.
    pub const Lack = enum {
        /// Steps under nine tenths of its own.
        short_steps,
        /// Under 85 % of its speed the way they are asked to go.
        slow,
        /// Toes that slide more than three times as fast.
        sliding_feet,
        /// Hardly moving in a twentieth more of the dance.
        hardly_dances,
        /// Faster than 0.1 m/s where he is asked to stand.
        drifts,

        fn text(lack: Lack) []const u8 {
            return switch (lack) {
                .short_steps => "his steps are short",
                .slow => "he is slow",
                .sliding_feet => "his feet slide",
                .hardly_dances => "he hardly dances",
                .drifts => "he drifts where he is to stand",
            };
        }
    };

    pub const Lacks = std.EnumSet(Lack);

    pub fn lacks(reading: Reading) Lacks {
        const own: Gait = reading.gait;
        const matched: Gait = reading.matched_gait;
        return Lacks.init(.{
            .short_steps = own.step_lengths.median() < 0.9 * matched.step_lengths.median(),
            .slow = own.going.share() < 0.85 * matched.going.share(),
            .sliding_feet = own.slideSpeed() > 3 * matched.slideSpeed(),
            .hardly_dances = own.stillShare() > matched.stillShare() + 0.05,
            .drifts = reading.standing.median() > 0.1,
        });
    }

    /// How long they took from a shove that floored them to their feet, on average.
    pub fn secondsToRise(reading: Reading) f64 {
        return reading.seconds_to_rise / _f64(@max(reading.got_up, 1));
    }

    /// How long after the shove those who came back behind their leader had come back, on average.
    pub fn secondsToComeBack(reading: Reading) f64 {
        return reading.seconds_to_come_back / _f64(@max(reading.came_back, 1));
    }

    /// How far from the way he is asked to go he faces, in degrees.
    pub fn turnedAwayDegrees(reading: Reading) f64 {
        const degrees_a_radian: f64 = 180.0 / @as(f64, pi);
        return degrees_a_radian * reading.turned_away_sum / _f64(@max(reading.going, 1));
    }

    /// The columns of `writeRow`, after the round and the minutes trained that whoever keeps the file writes first.
    /// `shoved_at`: how hard everyone was shoved, in m/s; 0, nobody was.
    pub const csv_header: []const u8 = "iteration,minutes,stick,way,shoved_at,characters,fell,bent,strayed," ++
        "seconds_watched,seconds_a_fall," ++
        "bodies_apart_cm,root_apart_cm,asked_to_lie,lay,rose,speed_share,turned_away_deg,travelling_limbs," ++
        "dancing_limbs,up_at_the_end,answers,standing_speed,floored,got_up,seconds_to_rise," ++
        "shoved,came_back,seconds_to_come_back,at_first_share,matched_at_first_share,going_share," ++
        "matched_going_share,step_cm,matched_step_cm,lift_cm,matched_lift_cm," ++
        "slide_cm_s,matched_slide_cm_s,dance_step_cm,matched_dance_step_cm,still_share,matched_still_share," ++
        "impossible_share,matched_impossible_share,work_j_kg_m,torque_nm,acceleration_rad_s2,leg_down_hz,leg_up_hz," ++
        "arms_hz,back_hz," ++
        "lacks\n";

    /// What was read as a row of a file (`csv_header`).
    pub fn writeRow(
        reading: Reading,
        writer: *Io.Writer,
        stick: Stick,
        way: Way,
        shove: ?Shove,
    ) Io.Writer.Error!void {
        const shoved_at: f32 = if (shove) |one| one.speed else 0;
        try writer.print("{s},{s},{d},{d},{d},{d},{d},{d:.1},{d:.2},{d:.2},{d:.2},", .{
            @tagName(stick),
            @tagName(way),
            shoved_at,
            reading.characters,
            reading.fell,
            reading.bent,
            reading.strayed,
            reading.seconds_watched,
            reading.secondsAFall(),
            100 * reading.bodies_apart.median(),
            100 * reading.root_apart.median(),
        });
        try writer.print("{d},{d},{d},{d:.3},{d:.1},{d:.3},{d:.3},{d},{d},{d:.3},{d},{d},{d:.2},", .{
            reading.asked_to_lie,
            reading.lay,
            reading.rose,
            reading.speedShare(),
            reading.turnedAwayDegrees(),
            reading.travelling.share(),
            reading.dancing.share(),
            reading.up_at_the_end,
            reading.answers,
            reading.standing.median(),
            reading.floored,
            reading.got_up,
            reading.secondsToRise(),
        });
        try writer.print("{d},{d},{d:.2},", .{ reading.shoved, reading.came_back, reading.secondsToComeBack() });
        const own: Gait = reading.gait;
        const matched: Gait = reading.matched_gait;
        try writer.print("{d:.3},{d:.3},{d:.3},{d:.3},", .{
            own.at_first.share(),
            matched.at_first.share(),
            own.going.share(),
            matched.going.share(),
        });
        try writer.print("{d:.1},{d:.1},{d:.1},{d:.1},{d:.1},{d:.1},", .{
            100 * own.step_lengths.median(),
            100 * matched.step_lengths.median(),
            100 * own.step_lifts.median(),
            100 * matched.step_lifts.median(),
            100 * own.slideSpeed(),
            100 * matched.slideSpeed(),
        });
        try writer.print("{d:.1},{d:.1},{d:.3},{d:.3},{d:.3},{d:.3},", .{
            100 * own.dance_step_lengths.median(),
            100 * matched.dance_step_lengths.median(),
            own.stillShare(),
            matched.stillShare(),
            own.impossibleShare(),
            matched.impossibleShare(),
        });
        const effort: Effort = reading.effort;
        try writer.print("{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},", .{
            effort.workAMetre(),
            effort.torque(),
            effort.acceleration(),
            effort.leg_down.middle(),
            effort.leg_up.middle(),
            effort.arms.middle(),
            effort.back.middle(),
        });
        // All he lacks in one column, a space between.
        const lacking: Lacks = reading.lacks();
        var between: []const u8 = "";
        for (std.enums.values(Lack)) |lack| {
            if (lacking.contains(lack)) {
                try writer.print("{s}{s}", .{ between, @tagName(lack) });
                between = " ";
            }
        }
        try writer.writeByte('\n');
    }

    /// HOW HE GOES BESIDE MOTION MATCHING, in words, a semicolon before each: his steps, his feet, his dance, and all
    /// that he lacks.
    pub fn writeGait(reading: Reading, writer: *Io.Writer) Io.Writer.Error!void {
        const own: Gait = reading.gait;
        const matched: Gait = reading.matched_gait;
        const matched_step: f32 = matched.step_lengths.median();
        if (matched_step > 0) {
            try writer.print("; steps of {d:.2} m, motion matching's of {d:.2} (medians)", .{
                own.step_lengths.median(),
                matched_step,
            });
        }
        if (matched.going.asked_metres > 0) {
            try writer.print("; {d:.0}% of the way asked in the first second and {d:.0}% after, it {d:.0}% and " ++
                "{d:.0}%", .{
                100 * own.at_first.share(),
                100 * own.going.share(),
                100 * matched.at_first.share(),
                100 * matched.going.share(),
            });
        }
        if (matched.seconds_on_toes > 0) {
            try writer.print("; toes sliding at {d:.0} cm/s, its own at {d:.0}", .{
                100 * own.slideSpeed(),
                100 * matched.slideSpeed(),
            });
        }
        if (matched.danced_moments > 0) {
            try writer.print("; dancing, steps of {d:.2} m, motion matching's of {d:.2} (medians); hardly moving in " ++
                "{d:.0}% of the dance, it in {d:.0}%", .{
                own.dance_step_lengths.median(),
                matched.dance_step_lengths.median(),
                100 * own.stillShare(),
                100 * matched.stillShare(),
            });
        }
        if (matched.pushes_outside.total() > 0) {
            try writer.print("; moves as no body could in {d:.0}% of the moments, it in {d:.0}% - with the heels " ++
                "and the help counted, in {d:.0}%, it in {d:.0}%", .{
                100 * own.impossibleShare(),
                100 * matched.impossibleShare(),
                100 * own.impossibleShareLeft(),
                100 * matched.impossibleShareLeft(),
            });
        }
        try reading.writeEffort(writer);
        const lacking: Lacks = reading.lacks();
        var before: []const u8 = "; NOT AS IT GOES: ";
        for (std.enums.values(Lack)) |lack| {
            if (lacking.contains(lack)) {
                try writer.print("{s}{s}", .{ before, lack.text() });
                before = ", ";
            }
        }
    }

    /// WHAT IT COSTS HIM, in words, a semicolon before each: his joints' work, torques and accelerations, and how he
    /// holds his limbs.
    fn writeEffort(reading: Reading, writer: *Io.Writer) Io.Writer.Error!void {
        const effort: Effort = reading.effort;
        if (effort.metres <= 0) {
            return;
        }
        try writer.print("; his joints work {d:.2} J for each kilogram and metre, at {d:.1} N m and {d:.1} rad/s^2 " ++
            "(root mean squares)", .{ effort.workAMetre(), effort.torque(), effort.acceleration() });
        if (effort.leg_down.seen == 0) {
            return;
        }
        try writer.print("; his springs at", .{});
        const names = [_][]const u8{ "a leg on the floor", "in the air", "the arms", "the back" };
        const seen = [names.len]Effort.Springs{ effort.leg_down, effort.leg_up, effort.arms, effort.back };
        for (names, seen, 0..) |name, springs, index| {
            const between: []const u8 = if (index == 0) "" else ",";
            try writer.print("{s} {d:.1} Hz ({s}, within {d:.2} times)", .{
                between,
                springs.middle(),
                name,
                springs.factor(),
            });
        }
    }

    /// WHAT WAS READ, IN ONE LINE.
    pub fn write(
        reading: Reading,
        writer: *Io.Writer,
        stick: Stick,
        way: Way,
    ) Io.Writer.Error!void {
        const stayed_up: u32 = reading.characters - reading.fell;
        const how: []const u8 = switch (way) {
            .following => "following motion matching behind",
            .answered => "led by motion matching, which begins again from him, behind",
            .from_noise => "from noise, led by motion matching, which begins again from him, behind",
            .imagined => "led by the imaginer, which begins again from him, behind",
            .alone => "alone, asked",
        };
        try writer.print("{s} {s}: {d} of {d} never fell in {d:.0} s, a fall every {d:.1} s", .{
            how,
            stick.text(),
            stayed_up,
            reading.characters,
            stick.seconds(),
            reading.secondsAFall(),
        });
        if (reading.bent > 0) {
            try writer.print(" ({d} of them stayed bent over, on their feet)", .{reading.bent});
        }
        if (way.hasLeader()) {
            try writer.print("; {d:.1} cm off its poses, {d:.1} cm from its place (medians)", .{
                100 * reading.bodies_apart.median(),
                100 * reading.root_apart.median(),
            });
            if (reading.strayed > 0) {
                try writer.print("; {d} fell half a metre and more from it", .{reading.strayed});
            }
            if (reading.answers > 0) {
                const seconds_between: f64 = reading.seconds_watched / _f64(reading.answers);
                try writer.print("; begun again from him every {d:.1} s", .{seconds_between});
            }
            if (reading.seconds_saving_himself > 0) {
                const saving_share: f64 = reading.seconds_saving_himself / @max(reading.seconds_watched, 1.0e-9);
                try writer.print("; saving himself {d:.0}% of the time", .{100 * saving_share});
            }
        }
        if (reading.metres_climbed > 0) {
            const minutes_watched: f64 = @max(reading.seconds_watched, 1.0e-9) / 60;
            try writer.print("; {d:.1} m up and down a minute", .{reading.metres_climbed / minutes_watched});
        }
        if (reading.helped_share_seconds > 0) {
            const helped_share: f64 = reading.helped_share_seconds / @max(reading.seconds_watched, 1.0e-9);
            try writer.print("; helped with {d:.1}% of his weight", .{100 * helped_share});
        }
        if (way == .following) {
            return reading.writeGait(writer);
        }
        if (reading.going > 0) {
            try writer.print("; {d:.0}% of the speed asked, facing {d:.0} degrees off", .{
                100 * reading.speedShare(),
                reading.turnedAwayDegrees(),
            });
        }
        if (reading.travelling.matched_sum > 0) {
            try writer.print("; limbs at {d:.0}% of motion matching's speed on the way", .{
                100 * reading.travelling.share(),
            });
        }
        if (reading.dancing.matched_sum > 0) {
            try writer.print("; dancing at {d:.0}%", .{100 * reading.dancing.share()});
        }
        const standing_speed: f32 = reading.standing.median();
        if (standing_speed > 0) {
            try writer.print("; asked to stand, he goes at {d:.2} m/s (median)", .{standing_speed});
        }
        if (reading.asked_to_lie > 0) {
            try writer.print("; {d} lay down as asked, {d} were up again in {d:.0} s", .{
                reading.lay,
                reading.rose,
                rise_seconds,
            });
        }
        if (reading.floored > 0) {
            try writer.print("; {d} went down of the shove, {d} got up again, in {d:.1} s on average", .{
                reading.floored,
                reading.got_up,
                reading.secondsToRise(),
            });
        }
        if (reading.shoved > 0) {
            try writer.print("; {d} of {d} shoved were back behind their leader, {d:.1} s after it on average", .{
                reading.came_back,
                reading.shoved,
                reading.secondsToComeBack(),
            });
        }
        try writer.print("; {d} on their feet at the end", .{reading.up_at_the_end});
        try reading.writeGait(writer);
    }
};

/// A TRIAL's MINUTES KEPT TO BE WATCHED (`judge`): where every body was, his own and motion matching's, and what was
/// asked, a decision after another. One who has fallen is watched on to the end of his minute, but behind a leader who
/// goes on without him: whether he gets up is not in the reading, it is seen here.
pub const Recording = struct {
    characters: []Recorded,

    /// ONE CHARACTER's MINUTE, as much of it as was played.
    pub const Recorded = struct {
        /// Where the bodies were, all of them a moment: in metres, z up.
        own: []Vec,
        matched: []Vec,
        inputs: []CharacterInput,
        moment_count: usize = 0,
        /// The moment his fall was read in; null: he never fell.
        fell_at: ?usize = null,

        /// One moment more.
        pub fn see(
            recorded: *Recorded,
            own: []const Vec,
            matched: []const Vec,
            input: CharacterInput,
        ) void {
            const first: usize = recorded.moment_count * own.len;
            @memcpy(recorded.own[first..][0..own.len], own);
            @memcpy(recorded.matched[first..][0..own.len], matched);
            recorded.inputs[recorded.moment_count] = input;
            recorded.moment_count += 1;
        }

        fn noteFall(recorded: *Recorded) void {
            const is_his_first: bool = recorded.fell_at == null;
            if (is_his_first) {
                recorded.fell_at = recorded.moment_count -| 1;
            }
        }
    };

    /// Room for every character of `minutes`, `body_count` bodies each, decided for every `decide_every` frames.
    /// Memory: `arena`'s, all of it.
    pub fn init(
        arena: Allocator,
        minutes: *const Minutes,
        body_count: usize,
        decide_every: usize,
    ) Allocator.Error!Recording {
        const characters: []Recorded = try arena.alloc(Recorded, minutes.clips.len);
        for (characters, minutes.clips) |*recorded, clip| {
            const most_moments: usize = clip.frame_count / decide_every;
            recorded.* = .{
                .own = try arena.alloc(Vec, most_moments * body_count),
                .matched = try arena.alloc(Vec, most_moments * body_count),
                .inputs = try arena.alloc(CharacterInput, most_moments),
            };
        }
        return .{ .characters = characters };
    }

    /// `own` seen beside `matched`, the same minutes played by another: a moment every `decide_every` frames after the
    /// present, as a judged character's. Memory: `arena`'s, all of it.
    pub fn ofMinutes(
        arena: Allocator,
        model: *const rbt.Model,
        own: *const Minutes,
        matched: *const Minutes,
        decide_every: usize,
    ) !Recording {
        const recording: Recording = try .init(arena, matched, model.body_count, decide_every);
        var own_data: rbt.Data = try .init(arena, model);
        var matched_data: rbt.Data = try .init(arena, model);
        for (recording.characters, own.clips, matched.clips, matched.inputs) |*recorded, own_clip, clip, inputs| {
            var frame: usize = SlotShape.present + decide_every;
            while (frame < clip.frame_count) : (frame += decide_every) {
                const first: usize = frame * clip.nq;
                @memcpy(own_data.joint_positions, own_clip.targets[first..][0..clip.nq]);
                @memcpy(matched_data.joint_positions, clip.targets[first..][0..clip.nq]);
                rbt.kinematics(model, &own_data);
                rbt.kinematics(model, &matched_data);
                recorded.see(own_data.body_positions, matched_data.body_positions, inputs[frame]);
            }
        }
        return recording;
    }
};

/// MOTIONS AS A PAGE READS THEM, OR WHOEVER MEASURES THEIR STEPS (`Recording`s, as JSON): the first characters of every
/// trial, a moment a decision.
pub const WatchedCourse = struct {
    seconds_a_moment: f32,
    /// Each body's parent in the model, the world's body first: the bones to draw.
    parents: []const u32,
    trials: []const Trial,

    /// How many of a trial's characters a page is given.
    pub const characters_a_trial: usize = 8;

    pub const Trial = struct {
        stick: Stick,
        way: Way,
        is_shoved: bool,
        characters: []const Character,
    };

    pub const Character = struct {
        own: Figure,
        matched: Figure,
        /// What was asked, each from the moment it changed.
        asked: []const Asked,
        /// The moment his fall was read in; null: he never fell.
        fell_at: ?usize,
    };

    pub const Asked = struct {
        from_moment: usize,
        /// In m/s over the robot's ground, x and y.
        velocity: [2]f32,
        action: CharacterInput.Action,
    };

    /// ONE BODY's MINUTE: base64 of little-endian whole millimetres. A minute's run is 200 m long, more than 16 bits
    /// hold: where he is stands apart from how he stands.
    pub const Figure = struct {
        /// His root's x and y a moment, in 32 bits each.
        places: []const u8,
        /// Every body's x, y and z from there, a moment after another, in 16 bits each; zero for the world's own.
        bodies: []const u8,

        /// Memory: `arena`'s.
        fn of(
            arena: Allocator,
            positions: []const Vec,
            body_count: usize,
        ) Allocator.Error!Figure {
            const places: [][2]i32 = try arena.alloc([2]i32, positions.len / body_count);
            const bodies: [][3]i16 = try arena.alloc([3]i16, positions.len);
            @memset(bodies, @splat(0));
            for (places, 0..) |*place, moment| {
                const all: []const Vec = positions[moment * body_count ..][0..body_count];
                const root: Vec = all[root_body];
                place.* = .{ @round(1000 * root[0]), @round(1000 * root[1]) };
                const out_all: [][3]i16 = bodies[moment * body_count ..][0..body_count];
                for (all[root_body..], out_all[root_body..]) |position, *out_body| {
                    const from_there: Vec = position - vec(root[0], root[1], 0);
                    out_body.* = .{
                        shortMillimetres(from_there[0]),
                        shortMillimetres(from_there[1]),
                        shortMillimetres(from_there[2]),
                    };
                }
            }
            return .{
                .places = try inBase64(arena, sliceAsBytes(places)),
                .bodies = try inBase64(arena, sliceAsBytes(bodies)),
            };
        }
    };

    /// The world's own body comes first in a model, then the robot's root.
    const root_body: usize = 1;

    fn shortMillimetres(metres: f32) i16 {
        return @round(1000 * clamp(metres, -32, 32));
    }

    fn inBase64(arena: Allocator, bytes: []const u8) Allocator.Error![]const u8 {
        const encoder: std.base64.Base64Encoder = std.base64.standard.Encoder;
        return encoder.encode(try arena.alloc(u8, encoder.calcSize(bytes.len)), bytes);
    }

    /// A trial's first characters, `most_characters` of them, as `recording` kept them. Memory: `arena`'s.
    pub fn charactersOf(
        arena: Allocator,
        recording: *const Recording,
        body_count: usize,
        most_characters: usize,
    ) Allocator.Error![]const Character {
        const count: usize = @min(most_characters, recording.characters.len);
        const characters: []Character = try arena.alloc(Character, count);
        for (characters, recording.characters[0..count]) |*character, recorded| {
            const position_count: usize = recorded.moment_count * body_count;
            var asked: ArrayList(Asked) = .empty;
            for (recorded.inputs[0..recorded.moment_count], 0..) |input, moment| {
                const velocity: Vec = dynaflow.toRobotWorld(input.velocity);
                const now: Asked = .{
                    .from_moment = moment,
                    .velocity = .{ velocity[0], velocity[1] },
                    .action = input.action,
                };
                const is_new: bool = if (asked.getLastOrNull()) |last|
                    last.action != now.action or !eql(f32, &last.velocity, &now.velocity)
                else
                    true;
                if (is_new) {
                    try asked.append(arena, now);
                }
            }
            character.* = .{
                .own = try .of(arena, recorded.own[0..position_count], body_count),
                .matched = try .of(arena, recorded.matched[0..position_count], body_count),
                .asked = asked.items,
                .fell_at = recorded.fell_at,
            };
        }
        return characters;
    }
};

/// WHETHER A FOLLOWER HAD LOST HIS PLACE BEFORE HE FELL, a second before: one who runs and trips is a metre behind by
/// the time he lies.
const Straying = struct {
    /// How far from his place he was over the last second, a decision after another, the oldest at `seen`.
    metres: [30]f32 = @splat(0),
    seen: usize = 0,

    fn hadStrayed(straying: *const Straying) bool {
        return straying.metres[straying.seen % straying.metres.len] > strayed_metres;
    }

    fn see(straying: *Straying, metres_away: f32) void {
        straying.metres[straying.seen % straying.metres.len] = metres_away;
        straying.seen += 1;
    }
};

/// ONE CHARACTER WATCHED BY WHAT HE IS ASKED, a decision after another (`see`): what that was lately, and what he has
/// done of it.
const Watched = struct {
    /// How high his head was as his minute began, standing.
    standing_height: f32,
    asked: AskedFor = .{},
    is_asked_to_lie: bool = false,
    is_down: bool = false,
    has_fallen: bool = false,
    /// He lay as asked, and is to be up again.
    is_to_rise: bool = false,
    /// So long yet he may be down unasked: he was just asked up, or shoved.
    forgiven_seconds: f32 = 0,
    /// SHOVED so long ago, until he is up again from the floor (`isFloored`): when he went down of it, and for how
    /// long his head has been up since. Null: not shoved, or up again.
    shoved_for: ?f32 = null,
    is_floored: bool = false,
    held_up_for: f32 = 0,
    /// So long he has been bent over (`isBentOver`).
    bent_seconds: f32 = 0,
    /// His velocity over the ground, averaged over the last moments (`drift_seconds`).
    drift: Vec = splat(0),

    /// WHETHER HE STAYS BENT OVER: his head under a stander's height while motion matching's is up, for
    /// `most_bent_seconds` on end, this decision of `seconds` the last.
    fn isBentOver(
        watched: *Watched,
        own: BodyMoment,
        matched: BodyMoment,
        seconds: f32,
    ) bool {
        const up_height: f32 = up_share * watched.standing_height;
        const stoops: bool = own.head_height <= up_height and matched.head_height > up_height;
        watched.bent_seconds = if (stoops) watched.bent_seconds + seconds else 0;
        return watched.bent_seconds >= most_bent_seconds;
    }

    /// He was shoved, or asked up: `seconds` to be on his feet.
    fn forgive(watched: *Watched, seconds: f32) void {
        watched.forgiven_seconds = @max(watched.forgiven_seconds, seconds);
    }

    /// Shoved at this moment, with `up_again_seconds` to be on his feet.
    fn shove(watched: *Watched, up_again_seconds: f32) void {
        watched.forgive(up_again_seconds);
        watched.shoved_for = 0;
        watched.is_floored = false;
        watched.held_up_for = 0;
    }

    /// A decision of `seconds` after his shove: whether he goes down of it, and is up again.
    fn seeShoved(watched: *Watched, reading: *Reading, is_up: bool, seconds: f32) void {
        const shoved_before: f32 = watched.shoved_for orelse return;
        const shoved_for: f32 = shoved_before + seconds;
        watched.shoved_for = shoved_for;
        const is_of_the_shove: bool = watched.forgiven_seconds > 0;
        const goes_down: bool = watched.is_down and !watched.is_floored and is_of_the_shove;
        reading.floored += @intFromBool(goes_down);
        watched.is_floored = watched.is_floored or goes_down;
        watched.held_up_for = if (is_up) watched.held_up_for + seconds else 0;
        const has_risen: bool = watched.is_floored and watched.held_up_for >= held_up_seconds;
        if (has_risen) {
            reading.got_up += 1;
            reading.seconds_to_rise += shoved_for - watched.held_up_for;
            watched.shoved_for = null;
            watched.is_floored = false;
        }
    }

    /// A decision of `seconds` that ended with him as `own`, motion matching as `matched`, both asked `input`. Nothing
    /// more is read of him once he has fallen.
    fn see(
        watched: *Watched,
        reading: *Reading,
        input: CharacterInput,
        own: BodyMoment,
        matched: BodyMoment,
        seconds: f32,
    ) void {
        if (watched.has_fallen) {
            return;
        }
        reading.seconds_watched += seconds;
        const was_down: bool = watched.is_down;
        watched.is_down = own.head_height < down_share * watched.standing_height;
        const is_up: bool = own.head_height > up_share * watched.standing_height;
        watched.seeShoved(reading, is_up, seconds);

        // THE FLOOR: whether he lies as asked, and is up again.
        const lies: bool = input.action.isLie();
        const lie_begins: bool = lies and !watched.is_asked_to_lie;
        const lie_ends: bool = !lies and watched.is_asked_to_lie;
        watched.is_asked_to_lie = lies;
        reading.asked_to_lie += @intFromBool(lie_begins);
        watched.forgiven_seconds = @max(watched.forgiven_seconds - seconds, 0);
        if (lie_ends) {
            reading.lay += @intFromBool(was_down);
            watched.is_to_rise = was_down;
            watched.forgive(rise_seconds);
        }
        const may_be_down: bool = lies or watched.forgiven_seconds > 0;
        const rises_now: bool = watched.is_to_rise and is_up;
        if (rises_now) {
            reading.rose += 1;
            watched.is_to_rise = false;
        }
        const is_bent_over: bool = watched.isBentOver(own, matched, seconds);
        const falls_now: bool = (watched.is_down or is_bent_over) and !may_be_down;
        if (falls_now) {
            reading.fell += 1;
            reading.bent += @intFromBool(!watched.is_down);
            watched.has_fallen = true;
            return;
        }

        // THE WAY: his speed along it and where he faces, once he has had the time to take it up.
        watched.asked.see(input, seconds);
        const asked_speed: f32 = length3(input.velocity);
        const goes_somewhere: bool = input.action == .move and asked_speed > least_asked_speed and !may_be_down;
        if (goes_somewhere) {
            reading.travelling.see(own, matched);
        }
        const has_settled: bool = watched.asked.seconds >= settled_seconds;
        const over_ground: Vec = vec(own.root_velocity[0], own.root_velocity[1], 0);
        watched.drift = lerp(watched.drift, over_ground, @min(seconds / drift_seconds, 1));
        const is_to_stand: bool = input.action == .move and !goes_somewhere and !may_be_down;
        if (is_to_stand and has_settled) {
            reading.standing.see(length3(watched.drift));
        }
        if (goes_somewhere and has_settled) {
            reading.seeGoing(input, own.root_velocity, own.heading_rad);
        }
        if (input.action == .dance) {
            reading.dancing.see(own, matched);
        }
    }
};

/// WHETHER ONE WHO WAS SHOVED IS BACK BEHIND HIS LEADER, a decision after another (`see`): on his feet, his pose on its
/// (`back_apart_metres`), and it not begun again from him, for `held_back_seconds` on end - a leader who has just stood
/// himself on a body that falls is on its pose too. Down once more, he is not back any longer.
const Comeback = struct {
    seconds_since: f32 = 0,
    held_for: f32 = 0,
    /// How long after the shove he had come back; null: he has not, or has gone down since.
    back_after: ?f32 = null,

    fn see(
        comeback: *Comeback,
        own: BodyMoment,
        standing_height: f32,
        apart_metres: f32,
        has_begun_again: bool,
        seconds: f32,
    ) void {
        comeback.seconds_since += seconds;
        const is_up: bool = own.head_height > up_share * standing_height;
        const is_down: bool = own.head_height < down_share * standing_height;
        const follows: bool = is_up and apart_metres <= back_apart_metres and !has_begun_again;
        comeback.held_for = if (follows) comeback.held_for + seconds else 0;
        const is_back_now: bool = comeback.back_after == null and comeback.held_for >= held_back_seconds;
        if (is_down) {
            comeback.back_after = null;
        } else if (is_back_now) {
            comeback.back_after = comeback.seconds_since - comeback.held_for;
        }
    }
};

/// WHETHER HE IS SHOWN A WAY UP FROM WHERE HE LIES, by a leader who begins again from him there, as the lab shows him:
/// at once when a shove has put him on the floor (`Watched.is_floored`, and not the decision before), and once more
/// each time he has been led for as long as he has to stand.
fn isShownAWayUp(
    is_floored: bool,
    was_floored: bool,
    led_for: u32,
    rise_decisions: u32,
) bool {
    const has_just_gone_down: bool = is_floored and !was_floored;
    const has_had_the_time: bool = is_floored and led_for >= rise_decisions;
    return has_just_gone_down or has_had_the_time;
}

// ------------------------------------------------------------------------------------------------------------------
// THE JUDGE
// ------------------------------------------------------------------------------------------------------------------

/// A LEADER WHO BEGINS AGAIN FROM HIS FOLLOWER (`Way.isAnswered`), as training's does where one who strays goes on
/// (`robot_stream.Stream.answerStrayed`): the follower's own copy of the minute, played on from his body - by motion
/// matching, or by an imaginer - as far ahead as he reads.
const Leader = struct {
    stage: *const GenoMotions,
    /// The minute's clip, whose frames ahead are written again; a pointer to it, as an input's book asks for clips.
    clip: dance.Clip,
    pointer: [1]*const dance.Clip,
    /// The last frame of it that is played.
    played_to: usize,
    /// HOW FAR ALL IT PLAYS IS MOVED over the floor (`giveWay`): the motion matching or the imaginer that plays it
    /// stays where it was and knows nothing of it.
    moved: [2]f32 = .{ 0, 0 },
    /// A frame where its player left it: what an imaginer's next two are written from.
    unmoved: []f32,
    motion: union(enum) { matched: Matched, imagined: Imagined },

    const Matched = struct {
        mover: Mover,
        room: Room,
        /// What the one who played the minute was doing at each of its frames (`Minutes.doings`): what this one was, at
        /// his first answer - he has played none of it. None after that.
        minute_doings: []const Doing = &.{},
        /// On the land: what lays his motion on its steps. He himself knows of a flat floor at 0 alone.
        laid: ?Laid = null,
    };

    const Laid = struct {
        ground: robot_ground.Ground,
        climber: Climber = .{},
        /// A frame as he plays it on his flat floor, and the one before it.
        played: []f32,
        played_before: []f32,
        /// The body he begins again from, taken down onto that floor.
        positions: []f32,
        velocities: []f32,
    };

    /// A crowd of one, on his own draws.
    const Imagined = struct {
        imaginer: *const Imaginer,
        crowd: Crowd,
        room: Imaginer.Room,
    };

    /// How far ahead a follower reads a motion: his chunk's end, and as far beyond it as he is told.
    const read_ahead: usize = (robot_stream.PlayerSettings{}).chunk_frames + (SlotShape{}).ahead_frames;

    /// Motion matching's, on `minute`, which it has played to the end, doing `minute_doings`. Memory: `arena`'s, all
    /// of it.
    fn init(
        arena: Allocator,
        stage: *const GenoMotions,
        minute: *const dance.Clip,
        minute_doings: []const Doing,
    ) !*Leader {
        const leader: *Leader = try arena.create(Leader);
        leader.* = .{
            .stage = stage,
            .clip = try robot_stream.emptyClip(arena, minute.frame_count, minute.nq),
            .pointer = .{&leader.clip},
            .played_to = minute.frame_count - 1,
            .unmoved = try arena.alloc(f32, minute.nq),
            .motion = .{ .matched = .{
                .mover = try Mover.init(arena, stage, robot_stream.default_settings),
                .room = try Room.init(arena, stage),
                .minute_doings = minute_doings,
            } },
        };
        @memcpy(leader.clip.targets, minute.targets[0..leader.clip.targets.len]);
        for (leader.clip.helps, 0..) |*help, frame| {
            help.* = minute.helpAt(frame);
        }
        return leader;
    }

    /// An imaginer's, from where motion matching is as `minute` begins; its draws are `seed`'s. What it works in is
    /// `gpa`'s, which other threads may use beside it.
    fn initImagined(
        gpa: Allocator,
        arena: Allocator,
        stage: *const GenoMotions,
        imaginer: *const Imaginer,
        minute: *const dance.Clip,
        seed: u64,
    ) !*Leader {
        const leader: *Leader = try .init(arena, stage, minute, &.{});
        @memset(leader.clip.helps, splat(0));
        const present: usize = SlotShape.present;
        var crowd: Crowd = try imaginer.makeCrowd(gpa, stage, 1, seed);
        errdefer crowd.deinit();
        try crowd.putOnMotion(0, leader.poseAt(present - 1), leader.poseAt(present));
        const room: Imaginer.Room = try .init(gpa, imaginer, 1);
        leader.motion = .{ .imagined = .{ .imaginer = imaginer, .crowd = crowd, .room = room } };
        leader.played_to = present;
        return leader;
    }

    fn deinit(leader: *Leader) void {
        switch (leader.motion) {
            .matched => {},
            .imagined => |*imagined| {
                imagined.room.deinit();
                imagined.crowd.deinit();
            },
        }
    }

    /// LED OVER THE LAND FROM NOW ON: the minute he has played already is laid on `ground`, which is flat where the
    /// minute begins, and so is all he plays after. Memory: `arena`'s. An imaginer's motion is not laid yet.
    fn layOn(leader: *Leader, arena: Allocator, ground: robot_ground.Ground) !void {
        const matched: *Matched = switch (leader.motion) {
            .matched => |*one| one,
            .imagined => return error.NoLeaderOnTheLand,
        };
        const coordinates: usize = leader.clip.nq;
        matched.laid = .{
            .ground = ground,
            .played = try arena.alloc(f32, coordinates),
            .played_before = try arena.alloc(f32, coordinates),
            .positions = try arena.alloc(f32, coordinates),
            .velocities = try arena.alloc(f32, leader.stage.bodyNumbers() - coordinates),
        };
        const laid: *Laid = &matched.laid.?;
        for (SlotShape.present + 1..leader.played_to + 1) |frame| {
            const pose: []f32 = leader.poseAt(frame);
            @memcpy(laid.played, pose);
            laid.climber.lay(leader.stage.figure(), ground, frame_seconds, laid.played, pose);
        }
    }

    fn poseAt(leader: *Leader, frame: usize) []f32 {
        return leader.clip.targets[frame * leader.clip.nq ..][0..leader.clip.nq];
    }

    /// `pose` moved over the floor by `step`: its root's two coordinates there are its first.
    fn move(pose: []f32, step: [2]f32) void {
        pose[0] += step[0];
        pose[1] += step[1];
    }

    /// IT GIVES WAY by `step` over the floor: all it has played from frame `now` on is moved, and the frame before
    /// `now`, from which its speeds are read - they stay what they were - and so is all it plays after.
    fn giveWay(leader: *Leader, now: usize, step: [2]f32) void {
        for (now - 1..leader.played_to + 1) |frame| {
            move(leader.poseAt(frame), step);
        }
        leader.moved = .{ leader.moved[0] + step[0], leader.moved[1] + step[1] };
    }

    /// Played as far ahead of frame `now` as a follower there reads, asked what `inputs` ask at each frame.
    fn playAhead(leader: *Leader, now: usize, inputs: []const CharacterInput) void {
        const last_frame: usize = leader.clip.frame_count - 1;
        const wanted: usize = @min(now + read_ahead, last_frame);
        switch (leader.motion) {
            .matched => |*matched| {
                while (leader.played_to < wanted) {
                    leader.played_to += 1;
                    const pose: []f32 = leader.poseAt(leader.played_to);
                    const played: []f32 = if (matched.laid) |laid| laid.played else pose;
                    matched.mover.step(leader.stage, &matched.room, inputs[leader.played_to], .{}, played);
                    leader.clip.helps[leader.played_to] = matched.mover.help();
                    if (matched.laid) |*laid| {
                        laid.climber.lay(leader.stage.figure(), laid.ground, frame_seconds, played, pose);
                    }
                    move(pose, leader.moved);
                }
            },
            .imagined => |*imagined| {
                // Two frames at a time: a minute holds a whole number of them after its present.
                while (leader.played_to < wanted) {
                    const from: usize = leader.played_to;
                    imagined.imaginer.goOn(&imagined.room, &imagined.crowd, &.{inputs[from + 1]});
                    const halfway: []f32 = leader.poseAt(from + 1);
                    const next: []f32 = leader.poseAt(from + 2);
                    @memcpy(leader.unmoved, leader.poseAt(from));
                    move(leader.unmoved, .{ -leader.moved[0], -leader.moved[1] });
                    imagined.crowd.playTwoFrames(0, leader.unmoved, halfway, next);
                    move(halfway, leader.moved);
                    move(next, leader.moved);
                    leader.played_to = from + 2;
                }
            },
        }
    }

    /// Begun again from the body `data` at frame `now`: what it had played after that is forgotten.
    fn beginFrom(
        leader: *Leader,
        data: *const rbt.Data,
        now: usize,
        inputs: []const CharacterInput,
    ) !void {
        const before: []f32 = leader.poseAt(now - 1);
        const on_the_body: []f32 = leader.poseAt(now);
        const positions: []const f32 = data.joint_positions;
        const velocities: []const f32 = data.joint_velocities;
        switch (leader.motion) {
            .matched => |*matched| {
                const input: CharacterInput = inputs[now + 1];
                const room: *Room = &matched.room;
                const is_his_first: bool = matched.minute_doings.len > 0;
                if (is_his_first) {
                    matched.mover.matched.doing = matched.minute_doings[now];
                    matched.minute_doings = &.{};
                }
                if (matched.laid) |*laid| {
                    const figure: robot_climb.Figure = leader.stage.figure();
                    const body: track.BodyState = .{ .positions = positions, .velocities = velocities };
                    laid.climber.takeDown(figure, laid.ground, frame_seconds, body, laid.positions, laid.velocities);
                    matched.mover.answerBody(
                        leader.stage,
                        room,
                        laid.positions,
                        laid.velocities,
                        input,
                        laid.played_before,
                        laid.played,
                    );
                    laid.climber.layAsHeIs(figure, laid.played_before, before);
                    laid.climber.layAsHeIs(figure, laid.played, on_the_body);
                } else {
                    matched.mover.answerBody(leader.stage, room, positions, velocities, input, before, on_the_body);
                }
            },
            .imagined => |*imagined| {
                const body: track.BodyState = .{ .positions = positions, .velocities = velocities };
                try imagined.crowd.answerBody(0, body, before, on_the_body);
            },
        }
        leader.played_to = now;
        leader.moved = .{ 0, 0 };
    }
};

/// ONE CHARACTER's MINUTE: a fleet of his own, on the motion he follows or is measured beside, and who acts for him.
const Seat = struct {
    judging: track.Judging,
    chunk_actor: ChunkActor,
    watched: Watched,
    gait_bodies: GaitBodies,
    gaits: GaitWatch,
    straying: Straying = .{},
    head: usize,
    own: track.State,
    matched: track.ReferenceScratch,
    /// His minute as motion matching played it with nobody to answer, and where it stands: what he is watched beside,
    /// for a leader begun again from his falling body goes down with him.
    minute: *const dance.Clip,
    unanswered: track.ReferenceScratch,
    /// Empty until he is played: one who never is counts nowhere.
    reading: Reading = .{},
    /// Where he is kept to be watched, if he is.
    recorded: ?*Recording.Recorded = null,
    /// Who leads him, where it is one who begins again from him; and for how many decisions since he last did.
    leader: ?*Leader = null,
    led_for: u32 = 0,
    together: Together,
    /// How he follows, and how he saves himself (`Together.saves_himself_apart_metres`): which of the two he does, and
    /// how far his pose was from his leader's at his last decision.
    handed: learner.ActorSettings,
    saving: learner.ActorSettings,
    is_saving_himself: bool = false,
    pose_apart: f32 = 0,
    /// Whether he is being led up from the floor a shove put him on.
    is_led_up: bool = false,
    /// Since he was shoved, on his feet until then; null: he was not.
    comeback: ?Comeback = null,
    /// Whether he is on the land (`Judged.land`), and the ground's level under him as he began, or a decision ago.
    is_on_the_land: bool = false,
    level: f32 = 0,
    /// What stopped his minute before its end, where something did: no memory left.
    problem: ?anyerror = null,

    /// The level of the ground under `state`'s hips, which its heights are read from: 0 on a flat floor.
    fn levelUnder(seat: *const Seat, state: track.State) f32 {
        const fleet: *const track.Fleet = seat.judging.fleet;
        const ground: robot_ground.Ground = fleet.groundOf(0) orelse return 0;
        return ground.levelAt(state.positions[fleet.root]);
    }

    /// From the minute's first decision to its end, or his fall. Kept to be watched, he is played on after his fall -
    /// but not behind a leader who goes on without him; nothing of that is read.
    fn play(
        seat: *Seat,
        inputs: []const CharacterInput,
        way: Way,
        shove: ?Shove,
    ) !void {
        const fleet: *track.Fleet = seat.judging.fleet;
        const clip: *const dance.Clip = fleet.clips[0];
        const seconds: f32 = track.secondsPerDecision(clip.frame_time, fleet.options.decide_every);
        const reading: *Reading = &seat.reading;
        reading.* = .{ .characters = 1 };
        const shoved_at: ?usize = if (shove) |one| @round(one.at_seconds / seconds) else null;
        const most_decisions: usize = clip.frame_count / fleet.options.decide_every;
        var together: Together = seat.together;
        if (way == .from_noise) {
            together.begins_again_seconds = @min(together.begins_again_seconds, longest_led_seconds);
        }
        // How much of the way over to him his leader goes a decision.
        const given_share: f32 = together.givenShare(seconds);
        const gives_way: bool = way.isAnswered() and given_share > 0;
        for (0..most_decisions) |decision| {
            const is_shoved_now: bool = shoved_at != null and decision == shoved_at.?;
            if (is_shoved_now) {
                fleet.push(0, shove.?.speed, shove.?.way_rad);
                seat.watched.shove(shove.?.up_again_seconds);
                const has_who_answers: bool = way.isAnswered() and !seat.watched.has_fallen;
                seat.comeback = if (has_who_answers) .{} else null;
                reading.shoved += @intFromBool(has_who_answers);
            }
            if (seat.leader) |leader| {
                const played_before: usize = leader.played_to;
                leader.playAhead(fleet.frame[0], inputs);
                fleet.refreshClipRootsBetween(0, played_before + 1, leader.played_to + 1);
            }
            if (way.isHandedAndAnswered()) {
                seat.saveHimselfOrNot();
            }
            const is_over: bool = seat.judging.advance(seat.chunk_actor.actor(), 1);
            if (is_over) {
                // The minute's end; his fall, behind a leader who goes on; or a body whose numbers broke.
                const is_lost: bool = fleet.ends[0] != .clip_end and !seat.watched.has_fallen;
                reading.fell += @intFromBool(is_lost);
                if (is_lost) {
                    seat.noteFall();
                }
                if (way == .following) {
                    reading.seconds_watched += seconds;
                    reading.up_at_the_end += @intFromBool(!is_lost);
                    reading.strayed += @intFromBool(is_lost and seat.straying.hadStrayed());
                } else {
                    const is_up: bool = !is_lost and !seat.watched.has_fallen and !seat.watched.is_down;
                    reading.up_at_the_end += @intFromBool(is_up);
                    if (is_up) {
                        seat.noteComeback();
                    }
                }
                return;
            }
            const clock: rbt.ReferenceClock = fleet.clockOf(0);
            fleet.referenceOfClock(clip, clock, &seat.matched);
            track.stateOf(fleet.m, &fleet.data[0], &seat.own);
            const level: f32 = seat.levelUnder(seat.own);
            reading.metres_climbed += if (seat.watched.has_fallen) 0 else @abs(level - seat.level);
            seat.level = level;
            reading.helped_share_seconds += if (seat.watched.has_fallen) 0 else fleet.helped_shares[0] * seconds;
            const own: BodyMoment = .of(seat.own, fleet, seat.head, level);
            const his_leaders: track.State = seat.matched.state;
            const matched: BodyMoment = .of(his_leaders, fleet, seat.head, seat.levelUnder(his_leaders));
            const last_frame: u32 = @intCast(clip.frame_count - 1);
            const frame: u32 = clock.head.clipTime(last_frame).frame;
            const input: CharacterInput = inputs[frame];
            if (seat.recorded) |recorded| {
                recorded.see(seat.own.positions, seat.matched.state.positions, input);
            }
            const quality: track.QualityStep = fleet.quality[0];
            seat.pose_apart = fleet.poseApart(0);
            if (way.hasLeader() and !seat.watched.has_fallen) {
                reading.root_apart.see(quality.root_distance);
                reading.bodies_apart.see(seat.pose_apart);
                reading.seconds_saving_himself += if (seat.is_saving_himself) seconds else 0;
            }
            const root: usize = fleet.root;
            const from_his_place: Vec = seat.own.positions[root] - seat.matched.state.positions[root];
            const metres_away: f32 = length3(vec(from_his_place[0], from_his_place[1], 0));
            if (way == .following) {
                reading.seconds_watched += seconds;
                const is_bent_over: bool = seat.watched.isBentOver(own, matched, seconds);
                if (is_bent_over) {
                    reading.fell += 1;
                    reading.bent += 1;
                    reading.strayed += @intFromBool(seat.straying.hadStrayed());
                    seat.noteFall();
                    return;
                }
                seat.straying.see(metres_away);
                seat.seeGaits(input, seat.matched.state, clip, frame, seconds);
                continue;
            }
            fleet.referenceOfClock(seat.minute, clock, &seat.unanswered);
            // The minute itself was played on a flat floor at 0, and stays there.
            const unanswered: BodyMoment = .of(seat.unanswered.state, fleet, seat.head, 0);
            seat.watched.see(reading, input, own, unanswered, seconds);
            if (seat.watched.has_fallen) {
                seat.noteFall();
                if (seat.recorded == null) {
                    return;
                }
            } else {
                seat.seeGaits(input, seat.unanswered.state, seat.minute, frame, seconds);
            }
            seat.led_for += 1;
            const has_lost_it: bool =
                together.beginsAgain(metres_away, seat.pose_apart, seconds * _f32(seat.led_for));
            const is_floored: bool = seat.watched.is_floored;
            const rise_decisions: u32 = @round(rise_seconds / seconds);
            const is_shown_up: bool = isShownAWayUp(is_floored, seat.is_led_up, seat.led_for, rise_decisions);
            seat.is_led_up = is_floored;
            const begins_again: bool = way.isAnswered() and (has_lost_it or is_shown_up);
            if (seat.comeback) |*comeback| {
                comeback.see(own, seat.watched.standing_height, seat.pose_apart, begins_again, seconds);
            }
            if (begins_again) {
                const now: usize = fleet.frame[0];
                try seat.leader.?.beginFrom(&fleet.data[0], now, inputs);
                fleet.refreshClipRootsBetween(0, now - 1, now + 1);
                fleet.noteReferenceOnBody(0);
                seat.pose_apart = 0;
                seat.led_for = 0;
                reading.answers += @intFromBool(!seat.watched.has_fallen);
            } else if (gives_way) {
                const now: usize = fleet.frame[0];
                const leader: *Leader = seat.leader.?;
                leader.giveWay(now, .{ given_share * from_his_place[0], given_share * from_his_place[1] });
                fleet.refreshClipRootsBetween(0, now - 1, leader.played_to + 1);
            }
        }
        assertUnreachable(@src(), "a minute of {d} frames not over in {d} decisions", .{
            clip.frame_count,
            most_decisions,
        });
    }

    /// HE SAVES HIMSELF, or is handed his leader's motion again (`Together.savesHimself`).
    fn saveHimselfOrNot(seat: *Seat) void {
        const is_chunk_over: bool = seat.chunk_actor.drawsChunkNext(seat.judging.fleet, 0);
        const was_saving: bool = seat.is_saving_himself;
        const saves_himself: bool = seat.together.savesHimself(was_saving, seat.pose_apart, is_chunk_over);
        if (saves_himself != was_saving) {
            seat.is_saving_himself = saves_himself;
            seat.chunk_actor.useSettings(if (saves_himself) seat.saving else seat.handed);
        }
    }

    /// His gait beside `matched`'s, who is as `matched_clip` has him at `frame`; a decision of `seconds` on. On the
    /// land it is not read: a step and a sliding toe are told by their heights over one floor.
    fn seeGaits(
        seat: *Seat,
        input: CharacterInput,
        matched: track.State,
        matched_clip: *const dance.Clip,
        frame: usize,
        seconds: f32,
    ) void {
        if (seat.is_on_the_land) {
            return;
        }
        const fleet: *const track.Fleet = seat.judging.fleet;
        const given_share: f32 = fleet.options.task.help.leaders_share;
        var own_places: GaitBodies.Places = seat.gait_bodies.placesOf(seat.own.positions, seat.own.rotations);
        own_places.help = fleet.clips[0].helpAt(frame) * splat(given_share);
        var matched_places: GaitBodies.Places = seat.gait_bodies.placesOf(matched.positions, matched.rotations);
        matched_places.help = matched_clip.helpAt(frame);
        const reading: *Reading = &seat.reading;
        seat.gaits.see(&reading.gait, &reading.matched_gait, own_places, matched_places, input, seconds);
        const is_up: bool = own_places.head[2] > up_share * seat.watched.standing_height;
        if (is_up and seat.gaits.asked.isToGo()) {
            seat.seeEffort(own_places, input, seconds);
        }
    }

    /// WHAT THE DECISION JUST TAKEN COST HIM (`Effort`), at `places` now, asked to go by `input`.
    fn seeEffort(
        seat: *Seat,
        places: GaitBodies.Places,
        input: CharacterInput,
        seconds: f32,
    ) void {
        const effort: *Effort = &seat.reading.effort;
        const fleet: *const track.Fleet = seat.judging.fleet;
        const model: *const rbt.Model = fleet.m;
        const asked_way: Vec = dynaflow.toRobotWorld(input.velocity) / splat(length3(input.velocity));
        effort.metres += dot3(seat.own.velocities[fleet.root], asked_way) * seconds;
        effort.seconds += seconds;
        const spent: track.Fleet.Spent = fleet.spentBy(0);
        effort.work += spent.work;
        effort.torque_square_seconds += spent.torque_square * seconds;
        effort.acceleration_square_seconds += spent.acceleration_square * seconds;
        const bodies: GaitBodies = seat.gait_bodies;
        const own: *const GaitReader = &seat.gaits.own;
        for (0..model.limb_count) |limb| {
            const frequency: f32 = fleet.limbFrequency(0, limb) orelse return;
            const springs: *Effort.Springs = for (bodies.feet, bodies.hands, 0..) |foot, hand, side| {
                if (limbOfBody(model, foot) == limb) {
                    const heel_is_down: bool = own.isOnTheHeel(side, places.feet[side]);
                    const is_down: bool = heel_is_down or own.isDown(side, places.toes[side]);
                    break if (is_down) &effort.leg_down else &effort.leg_up;
                }
                if (limbOfBody(model, hand) == limb) {
                    break &effort.arms;
                }
            } else &effort.back;
            springs.see(frequency);
        }
    }

    /// The limb that `body`'s own joint belongs to (`rbt.dofLimbs`).
    fn limbOfBody(model: *const rbt.Model, body: usize) u32 {
        for (model.joint_body, model.joint_first_dof) |joint_body, first_dof| {
            if (joint_body == body) {
                return model.dof_limb[first_dof];
            }
        }
        return rbt.no_limb;
    }

    fn noteFall(seat: *Seat) void {
        if (seat.recorded) |recorded| {
            recorded.noteFall();
        }
    }

    /// His minute is over and he stands: whether a shove in it is behind him (`Comeback`).
    fn noteComeback(seat: *Seat) void {
        const comeback: Comeback = seat.comeback orelse return;
        const back_after: f32 = comeback.back_after orelse return;
        seat.reading.came_back += 1;
        seat.reading.seconds_to_come_back += back_after;
    }
};

/// THE CHARACTERS STILL TO BE JUDGED, taken one at a time: a minute costs far more than the taking.
const SeatQueue = struct {
    seats: []Seat,
    minutes: *const Minutes,
    way: Way,
    shove: ?Shove,
    next: std.atomic.Value(usize) = .init(0),

    fn playAll(queue: *SeatQueue) void {
        while (true) {
            const character: usize = queue.next.fetchAdd(1, .monotonic);
            if (character >= queue.seats.len) {
                return;
            }
            // Shoved ways all round the circle.
            var own_shove: ?Shove = queue.shove;
            if (own_shove) |*one| {
                one.way_rad += 2 * pi * _f32(character) / _f32(queue.seats.len);
            }
            const seat: *Seat = &queue.seats[character];
            seat.play(queue.minutes.inputs[character], queue.way, own_shove) catch |err| {
                seat.problem = err;
            };
        }
    }
};

/// HOW `judged` DOES IN `minutes`, each of their characters once: following motion matching, or alone - and, where a
/// `shove` is given, shoved in the middle of it. The same policy reads the same on any number of threads, and the same
/// where the minutes are kept to be watched (`recording`, made for them). Memory: `gpa`'s, freed before the return.
pub fn judge(
    gpa: Allocator,
    judged: Judged,
    minutes: *const Minutes,
    way: Way,
    shove: ?Shove,
    threads: Threads,
    recording: ?*const Recording,
) !Reading {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    // A leader who gives way is moved over the floor, to where the steps are others.
    const gives_way_on_the_land: bool = judged.land != null and judged.together.gives_way_seconds > 0;
    if (gives_way_on_the_land) {
        return error.GivesWayOnTheLand;
    }
    const count: usize = minutes.clips.len;
    const head: usize = try track.headBody(judged.options.task.head_body, judged.options.body_names) orelse {
        return error.UnknownHeadBody;
    };
    const gait_bodies: GaitBodies = try .find(judged.model, judged.options.body_names);
    const seats: []Seat = try arena.alloc(Seat, count);
    var made: usize = 0;
    defer for (seats[0..made]) |*seat| {
        seat.judging.deinit();
        if (seat.leader) |leader| {
            leader.deinit();
        }
    };
    // Every fleet made before any thread steps one: what a fleet is made of - the model, the allocators - is shared.
    for (seats, minutes.pointers, 0..) |*seat, minute, character| {
        const first_frame = [1]usize{SlotShape.present};
        const leader: ?*Leader = if (way.isAnswered()) led: {
            const stage: *const GenoMotions = minutes.stage orelse return error.NoMotions;
            if (way != .imagined) {
                break :led try Leader.init(arena, stage, minute, minutes.doingsOf(character));
            }
            const imaginer: *const Imaginer = judged.imaginer orelse return error.NoImaginer;
            break :led try Leader.initImagined(gpa, arena, stage, imaginer, minute, character + 1);
        } else null;
        errdefer if (leader) |one| {
            one.deinit();
        };
        const ground: ?robot_ground.Ground = if (judged.land) |land| on_steps: {
            const his: robot_ground.Ground = land.groundFor(character, minute.pose(SlotShape.present));
            const his_leader: *Leader = leader orelse return error.NoLeaderOnTheLand;
            try his_leader.layOn(arena, his);
            break :on_steps his;
        } else null;
        var options: track.Fleet.Options = judged.options;
        if (ground) |his| {
            options.task.ground = his.field;
        }
        const clip: *const dance.Clip = if (leader) |one| &one.clip else minute;
        var judging: track.Judging = try .init(gpa, judged.model, clip, options, &first_frame);
        errdefer judging.deinit();
        const fleet: *track.Fleet = judging.fleet;
        if (ground) |his| {
            // It is flat under him, so that he stands as he was put.
            fleet.ground_places[0] = his.place;
        }
        var settings: learner.ActorSettings = switch (way) {
            .following, .answered, .imagined => judged.following,
            .from_noise => judged.from_noise,
            .alone => judged.alone,
        };
        var saving: learner.ActorSettings = judged.saving orelse judged.from_noise;
        for ([_]*learner.ActorSettings{ &settings, &saving }) |own_settings| {
            // What is asked is read where the motion that answers it stands, as in training; and each draws his own
            // noise.
            own_settings.inputs = .{ .reference = .{
                .clips = if (leader) |one| &one.pointer else minutes.pointers[character..][0..1],
                .inputs = minutes.inputs[character..][0..1],
            } };
            own_settings.seed +%= _u32(character);
        }
        if (way != .following) {
            // He may be anywhere and lie where motion matching stands: only a body whose numbers break is stopped.
            fleet.options.task.termination = trainer.neverEnding(fleet.options.task.termination);
        }
        // The network's scratch is written as it runs: one a character.
        const forward: *learner.HostForward = try arena.create(learner.HostForward);
        const widths: [4]u32 = judged.played.forward.widths;
        forward.* = try learner.HostForward.init(arena, widths[0], widths[1], widths[3]);
        var played: ChunkActor.Played = judged.played;
        played.forward = forward;
        const begun: *const rbt.Data = &fleet.data[0];
        const standing: GaitBodies.Places = gait_bodies.placesOf(begun.body_positions, begun.body_orientations);
        seat.* = .{
            .judging = judging,
            .chunk_actor = try ChunkActor.init(arena, fleet, played, settings),
            .watched = .{ .standing_height = fleet.data[0].body_positions[head][2] },
            .gait_bodies = gait_bodies,
            .gaits = GaitWatch.init(standing, standing),
            .head = head,
            .own = try track.State.init(arena, judged.model.body_count),
            .matched = try track.ReferenceScratch.init(arena, judged.model),
            .minute = minute,
            .unanswered = try track.ReferenceScratch.init(arena, judged.model),
            .recorded = if (recording) |kept| &kept.characters[character] else null,
            .is_on_the_land = ground != null,
            .level = if (ground) |his| his.levelAt(begun.body_positions[fleet.root]) else 0,
            .leader = leader,
            .together = judged.together,
            .handed = settings,
            .saving = saving,
        };
        made += 1;
    }
    var queue: SeatQueue = .{ .seats = seats, .minutes = minutes, .way = way, .shove = shove };
    if (threads.io) |io| {
        var group: Io.Group = .init;
        for (0..threads.count) |_| {
            group.async(io, SeatQueue.playAll, .{&queue});
        }
        group.await(io) catch |err| {
            assertUnreachable(@src(), "the judge's tasks were canceled: {s}", .{@errorName(err)});
        };
    } else {
        queue.playAll();
    }
    var reading: Reading = .{};
    for (seats) |seat| {
        if (seat.problem) |problem| {
            return problem;
        }
        reading.add(seat.reading);
    }
    return reading;
}

// ------------------------------------------------------------------------------------------------------------------
// TESTS
// ------------------------------------------------------------------------------------------------------------------

test "robot_course: a way or a player that there is none of is found among the names given" {
    try expect(firstUnknown(Way, "") == null);
    for (std.enums.values(Way)) |way| {
        try expect(firstUnknown(Way, @tagName(way)) == null);
    }
    try expect(firstUnknown(Way, "answered,imagined,from_noise") == null);
    try expect(firstUnknown(Stick, "gentle,standing") == null);
    try expectEqualStrings("from_noises", firstUnknown(Way, "answered,from_noises,alone").?);
    // A player is no way; and a space after a comma, or nothing after it, is no name either.
    try expectEqualStrings("gentle", firstUnknown(Way, "answered,gentle").?);
    try expectEqualStrings(" imagined", firstUnknown(Way, "answered, imagined").?);
    try expectEqualStrings("", firstUnknown(Stick, "gentle,").?);
}

test "robot_course: a stick changes its mind only where a chunk begins, and asks each character his own" {
    const gpa: Allocator = testing_allocator;
    const frame_count: usize = 60 * 60 + 2;
    const asked: []CharacterInput = try gpa.alloc(CharacterInput, frame_count);
    defer gpa.free(asked);
    const again: []CharacterInput = try gpa.alloc(CharacterInput, frame_count);
    defer gpa.free(again);
    const others: []CharacterInput = try gpa.alloc(CharacterInput, frame_count);
    defer gpa.free(others);
    const chunk_frames: usize = 6;
    for ([_]Stick{ .course, .gentle, .wild }) |stick| {
        var fastest: f32 = 0;
        var changes: usize = 0;
        var shortest_hold: usize = frame_count;
        for (0..8) |character| {
            stick.askInto(@intCast(character), chunk_frames, asked);
            stick.askInto(@intCast(character), chunk_frames, again);
            try expectEqualDeep(asked, again);
            stick.askInto(@intCast(character + 8), chunk_frames, others);
            var differs: bool = false;
            var held: usize = 0;
            for (asked[1..], asked[0 .. frame_count - 1], others[1..], 1..) |now, before, other, frame| {
                const has_changed: bool = !std.meta.eql(now, before);
                if (has_changed) {
                    // Frame 1 is the present, frame 2 the first a chunk is told of.
                    try expect(frame > 2 and (frame - 2) % chunk_frames == 0);
                    changes += 1;
                    shortest_hold = @min(shortest_hold, held);
                    held = 0;
                }
                held += 1;
                fastest = @max(fastest, length3(now.velocity));
                differs = differs or !std.meta.eql(now, other);
            }
            try expect(differs);
        }
        switch (stick) {
            // Eight minutes: something new every 2 to 4 s, 2.8 m/s at most.
            .gentle => {
                try expect(fastest > 2 and fastest <= 2.8);
                try expect(changes > 8 * 14 and changes < 8 * 31);
            },
            // Every half second to 3 s, up to a sprint.
            .wild => {
                try expect(fastest > 4 and fastest <= 4.5);
                try expect(changes > 8 * 25 and shortest_hold < 60);
            },
            else => try expect(fastest > 2.5 and fastest < 3.5),
        }
    }
    // The long stand: one character is never asked to move; the next walks for two seconds, and is then left alone for
    // twenty.
    const stand_frames: []CharacterInput = asked[0 .. SlotShape.present + 1 + 23 * 60];
    try expectEqual(@as(f32, 23), Stick.standing.seconds());
    for ([_]u32{ 0, 1, 6, 7 }) |character| {
        Stick.standing.askInto(character, chunk_frames, stand_frames);
        const walks_first: bool = character % 2 == 1;
        for (stand_frames[SlotShape.present + 1 ..], 0..) |input, frame| {
            const walks_now: bool = walks_first and frame >= 60 and frame < 3 * 60;
            try expectEqual(CharacterInput.Action.move, input.action);
            try expectApproxEqAbs(@as(f32, if (walks_now) 1.4 else 0), length3(input.velocity), 1.0e-6);
        }
    }
    // Turned about every three seconds: character 0 at 2 m/s and straight back, character 5 at 3 and 40 degrees short.
    const turn_frames: []CharacterInput = asked[0 .. SlotShape.present + 1 + 25 * 60];
    try expectEqual(@as(f32, 25), Stick.turning.seconds());
    for ([_]u32{ 0, 5 }, [_]f32{ 2, 3 }, [_]f32{ 180, 140 }) |character, speed, back_deg| {
        Stick.turning.askInto(character, chunk_frames, turn_frames);
        const ways = [_]Vec{ vec(0, 0, speed), rotateAboutYUp(vec(0, 0, speed), radFromDeg(back_deg)) };
        for (turn_frames[SlotShape.present + 1 ..], 0..) |input, frame| {
            const stands: bool = frame < 60;
            const expected: Vec = if (stands) splat(0) else ways[((frame - 60) / 180) % 2];
            try expect(length3(input.velocity - expected) < 1.0e-5 and input.action == .move);
        }
    }
    // A walk with the facing held: a second of standing, then each of the eight ways for three, none of them twice.
    const strafe_frames: []CharacterInput = asked[0 .. SlotShape.present + 1 + 25 * 60];
    try expectEqual(@as(f32, 25), Stick.strafing.seconds());
    for (0..3) |character| {
        Stick.strafing.askInto(@intCast(character), chunk_frames, strafe_frames);
        const asked_after: []const CharacterInput = strafe_frames[SlotShape.present + 1 ..];
        var sum_of_ways: Vec = splat(0);
        for (asked_after, 0..) |input, frame| {
            const stands: bool = frame < 60;
            try expectEqual(CharacterInput.Action.move, input.action);
            try expectApproxEqAbs(@as(f32, if (stands) 0 else 1.4), length3(input.velocity), 1.0e-6);
            try expect(stands == (input.aim_direction == null));
            const is_a_legs_first: bool = !stands and (frame - 60) % 180 == 0;
            if (is_a_legs_first) {
                try expectEqual(vec(0, 0, 1), input.aim_direction.?);
                sum_of_ways += input.velocity;
                for (0..(frame - 60) / 180) |earlier| {
                    try expect(length3(input.velocity - asked_after[60 + 180 * earlier].velocity) > 1);
                }
            }
        }
        try expect(length3(sum_of_ways) < 1.0e-5);
    }
    // A game's keys: a second of standing, then two walks and a run, over and over, two seconds each, facing z: in all
    // each of the eight ways once, and four runs ahead.
    const key_frames: []CharacterInput = asked[0 .. SlotShape.present + 1 + 25 * 60];
    try expectEqual(@as(f32, 25), Stick.keys.seconds());
    for (0..3) |character| {
        Stick.keys.askInto(@intCast(character), chunk_frames, key_frames);
        var ways_gone: [8]u32 = @splat(0);
        for (key_frames[SlotShape.present + 1 ..], 0..) |input, frame| {
            const stands: bool = frame < 60;
            const key: usize = (frame -| 60) / 120;
            const runs: bool = key % 3 == 2;
            const speed: f32 = if (stands) 0 else if (runs) 6.16 else 3.78;
            try expectApproxEqAbs(speed, length3(input.velocity), 1.0e-5);
            try expect(stands == (input.aim_direction == null));
            const is_a_keys_first: bool = !stands and (frame - 60) % 120 == 0;
            if (is_a_keys_first and runs) {
                try expect(length3(input.velocity - vec(0, 0, 6.16)) < 1.0e-5);
            } else if (is_a_keys_first) {
                const way_rad: f32 = atan2Rad(input.velocity[0], input.velocity[2]);
                const eighth: i32 = @round(way_rad / (pi / 4.0));
                ways_gone[@intCast(@mod(eighth, 8))] += 1;
            }
        }
        try expectEqual(@as([8]u32, @splat(1)), ways_gone);
    }
    // Down for nine seconds, each on his own side, up at ten and off at sixteen.
    const lie_frames: []CharacterInput = asked[0 .. SlotShape.present + 1 + 20 * 60];
    try expectEqual(@as(f32, 20), Stick.lying.seconds());
    const sides = [_]CharacterInput.Action{ .lie_on_back, .lie_on_front, .lie_on_side, .lie_on_back };
    for (sides, 0..) |side, character| {
        Stick.lying.askInto(@intCast(character), chunk_frames, lie_frames);
        for (lie_frames[SlotShape.present + 1 ..], 0..) |input, frame| {
            const lies: bool = frame >= 60 and frame < 600;
            const goes: bool = frame >= 960;
            try expectEqual(if (lies) side else CharacterInput.Action.move, input.action);
            try expectApproxEqAbs(@as(f32, if (goes) 1.4 else 0), length3(input.velocity), 1.0e-6);
        }
    }
    // The course as it is written, ten seconds in: a rounding of the time apart.
    Stick.course.askInto(3, chunk_frames, asked);
    const written: Vec = character_input.courseInput(3, 10).velocity;
    try expect(length3(written) > 1);
    try expect(length3(asked[602].velocity - written) < 1.0e-4);
}

/// A character's moment by hand: his head's height, and his speed along +y of the robot's world, 90 degrees from x.
fn momentOf(
    head_height: f32,
    speed: f32,
    heading_degrees: f32,
    limbs_speed: f32,
) BodyMoment {
    return .{
        .head_height = head_height,
        .root_velocity = vec(0, speed, 0),
        .heading_rad = heading_degrees * pi / 180.0,
        .limbs_speed = limbs_speed,
    };
}

test "robot_course: what is read of a character alone - his way, his limbs, his lie, his fall" {
    const decision: f32 = 1.0 / 30.0;
    const second: usize = 30;
    // Two metres a second along the robot's +y, the game's -z.
    const going: CharacterInput = .{ .velocity = vec(0, 0, -2) };
    const lying: CharacterInput = .{ .action = .lie_on_back };
    const matched: BodyMoment = momentOf(1.6, 2, 90, 0.8);
    const standing: BodyMoment = momentOf(1.6, 0, 90, 0.1);
    const down: BodyMoment = momentOf(0.3, 0, 90, 0.1);

    // He goes at half the speed, facing 30 degrees off, his limbs at half motion matching's.
    var reading: Reading = .{ .characters = 1 };
    var watched: Watched = .{ .standing_height = 1.6 };
    for (0..3 * second) |_| {
        watched.see(&reading, going, momentOf(1.6, 1, 120, 0.4), matched, decision);
    }
    try expectApproxEqAbs(@as(f64, 0.5), reading.speedShare(), 1.0e-4);
    try expectApproxEqAbs(@as(f64, 30), reading.turnedAwayDegrees(), 1.0e-3);
    try expectApproxEqAbs(@as(f64, 0.5), reading.travelling.share(), 1.0e-5);
    // Read once the same has been asked for a second and a half.
    try expect(reading.going >= 44 and reading.going <= 46);

    // Asked down he lies, asked up he is up in 2 s: no fall.
    for (0..3 * second) |_| {
        watched.see(&reading, lying, down, matched, decision);
    }
    for (0..5 * second) |step| {
        watched.see(&reading, going, if (step < 2 * second) down else standing, matched, decision);
    }
    try expectEqual([3]u32{ 1, 1, 1 }, [3]u32{ reading.asked_to_lie, reading.lay, reading.rose });
    try expectEqual(@as(u32, 0), reading.fell);
    // Shoved, he may be down for as long as he is given; then he falls, and nothing more is read of him.
    watched.shove(3);
    for (0..2 * second) |_| {
        watched.see(&reading, going, down, matched, decision);
    }
    try expectEqual(@as(u32, 0), reading.fell);
    for (0..2 * second) |_| {
        watched.see(&reading, going, down, matched, decision);
    }
    try expectEqual(@as(u32, 1), reading.fell);
    try expectApproxEqAbs(@as(f64, 3 + 3 + 5 + 3), reading.seconds_watched, 0.1);
    try expectEqual([2]u32{ 1, 0 }, [2]u32{ reading.floored, reading.got_up });

    // Shoved to the floor he is up 2.5 s later, his head thrown up a third of a second on the way: down once, up once.
    // Whoever goes down once he is no longer forgiven has fallen by himself: no shove floored him.
    var riser: Reading = .{ .characters = 1 };
    watched = .{ .standing_height = 1.6 };
    watched.shove(6);
    for (0..8 * second) |step| {
        const is_thrown: bool = step >= second and step < second + second / 3;
        const is_down: bool = step >= second / 2 and step < 5 * second / 2 and !is_thrown;
        watched.see(&riser, .{}, if (is_down) down else standing, standing, decision);
    }
    try expectEqual([3]u32{ 1, 1, 0 }, [3]u32{ riser.floored, riser.got_up, riser.fell });
    try expectApproxEqAbs(@as(f64, 2.5), riser.secondsToRise(), 0.05);
    watched.shove(1);
    for (0..3 * second) |step| {
        watched.see(&riser, .{}, if (step > 2 * second) down else standing, standing, decision);
    }
    try expectEqual([3]u32{ 1, 1, 1 }, [3]u32{ riser.floored, riser.got_up, riser.fell });

    // Asked to stand, he walks on at 0.3 m/s: read once it has been asked for a second and a half. One who sways at
    // 0.3 m/s, half a second each way, is all but still; and nothing is read of a stand while he is asked to go.
    var walker: Reading = .{ .characters = 1 };
    watched = .{ .standing_height = 1.6 };
    for (0..2 * second) |_| {
        watched.see(&walker, going, matched, matched, decision);
    }
    try expectEqual(@as(f32, 0), walker.standing.median());
    for (0..4 * second) |_| {
        watched.see(&walker, .{}, momentOf(1.6, 0.3, 90, 0.1), standing, decision);
    }
    // To a centimetre a second: what is left of the walk before it has not all faded.
    try expectApproxEqAbs(@as(f32, 0.3), walker.standing.median(), 0.01);
    var seen: u32 = 0;
    for (walker.standing.counts) |count| {
        seen += count;
    }
    try expect(seen >= 74 and seen <= 76);
    var swayer: Reading = .{ .characters = 1 };
    watched = .{ .standing_height = 1.6 };
    for (0..6 * second) |step| {
        const speed: f32 = if (step % second < second / 2) 0.3 else -0.3;
        watched.see(&swayer, .{}, momentOf(1.6, speed, 90, 0.1), standing, decision);
    }
    try expect(swayer.standing.median() > 0 and swayer.standing.median() < 0.12);

    // Asked to dance, and then to stand: both ask for no velocity, but the stand is new. Nothing is read of it as he
    // slows down.
    var dancer: Reading = .{ .characters = 1 };
    watched = .{ .standing_height = 1.6 };
    for (0..5 * second) |step| {
        const asked: CharacterInput = if (step < 4 * second) .{ .action = .dance } else .{};
        watched.see(&dancer, asked, momentOf(1.6, 0.8, 90, 0.5), matched, decision);
    }
    for (dancer.standing.counts) |count| {
        try expectEqual(0, count);
    }

    // One who bends over while motion matching stands has fallen after a second of it; half a second is a stoop, and
    // as long as motion matching stoops too, so may he.
    const bent: BodyMoment = momentOf(1.2, 0, 90, 0.1);
    var bender: Reading = .{ .characters = 1 };
    watched = .{ .standing_height = 1.6 };
    for (0..4 * second) |step| {
        const stoops: bool = step % second < second / 2;
        watched.see(&bender, going, if (stoops) bent else standing, matched, decision);
    }
    for (0..3 * second) |_| {
        watched.see(&bender, going, bent, bent, decision);
    }
    try expectEqual(@as(u32, 0), bender.fell);
    for (0..3 * second) |_| {
        watched.see(&bender, going, bent, matched, decision);
    }
    try expectEqual([2]u32{ 1, 1 }, [2]u32{ bender.fell, bender.bent });
    try expectApproxEqAbs(@as(f64, 4 + 3 + most_bent_seconds), bender.seconds_watched, 0.1);

    // One who stands when he is asked to lie never lay, and has nothing to rise from.
    var stander: Reading = .{ .characters = 1 };
    watched = .{ .standing_height = 1.6 };
    for (0..2 * second) |_| {
        watched.see(&stander, lying, standing, matched, decision);
    }
    for (0..5 * second) |_| {
        watched.see(&stander, .{}, standing, matched, decision);
    }
    try expectEqual([4]u32{ 1, 0, 0, 0 }, [4]u32{ stander.asked_to_lie, stander.lay, stander.rose, stander.fell });
    try expectEqual(@as(u32, 0), stander.going);

    // One who lies as asked and stays down has fallen, his four seconds over.
    var sleeper: Reading = .{ .characters = 1 };
    watched = .{ .standing_height = 1.6 };
    for (0..2 * second) |_| {
        watched.see(&sleeper, lying, down, matched, decision);
    }
    for (0..6 * second) |_| {
        watched.see(&sleeper, .{}, down, matched, decision);
    }
    try expectEqual([4]u32{ 1, 1, 0, 1 }, [4]u32{ sleeper.asked_to_lie, sleeper.lay, sleeper.rose, sleeper.fell });
    try expectEqual(@as(u32, 0), sleeper.bent);
    try expectApproxEqAbs(@as(f64, 2 + rise_seconds), sleeper.seconds_watched, 0.1);
}

test "robot_course: one who was shoved is back once he has followed on his feet for a second, and until he is down" {
    const decision: f32 = 1.0 / 30.0;
    const second: usize = 30;
    const standing: BodyMoment = momentOf(1.6, 0, 90, 0.5);
    const down: BodyMoment = momentOf(0.3, 0, 90, 0.1);
    const near: f32 = 0.06;
    const far: f32 = 0.2;

    // Two seconds on the floor, his pose his leader's: it has begun from him there. Then on his feet, but 20 cm off its
    // pose for a second, and after that on it: back three seconds after the shove.
    var comeback: Comeback = .{};
    for (0..2 * second) |_| {
        comeback.see(down, 1.6, 0, false, decision);
    }
    for (0..second) |_| {
        comeback.see(standing, 1.6, far, false, decision);
    }
    for (0..second - 2) |_| {
        comeback.see(standing, 1.6, near, false, decision);
    }
    try expectEqual(@as(?f32, null), comeback.back_after);
    for (0..4) |_| {
        comeback.see(standing, 1.6, near, false, decision);
    }
    try expectApproxEqAbs(@as(f32, 3), comeback.back_after.?, 0.05);
    // Off its pose for a moment, as a dancer is, he stays back, and since the same time however long he follows then.
    comeback.see(standing, 1.6, far, false, decision);
    for (0..2 * second) |_| {
        comeback.see(standing, 1.6, near, false, decision);
    }
    try expectApproxEqAbs(@as(f32, 3), comeback.back_after.?, 0.05);
    // Down once more he is not back, until he has followed again.
    for (0..second) |_| {
        comeback.see(down, 1.6, near, false, decision);
    }
    try expectEqual(@as(?f32, null), comeback.back_after);
    for (0..2 * second) |_| {
        comeback.see(standing, 1.6, near, false, decision);
    }
    try expectApproxEqAbs(@as(f32, 7.1), comeback.back_after.?, 0.1);

    // A leader who has to begin again from him twice a second is on his pose each time, and he does not follow it.
    var led_again: Comeback = .{};
    for (0..5 * second) |step| {
        const has_begun_again: bool = step % (second / 2) == 0;
        led_again.see(standing, 1.6, near, has_begun_again, decision);
    }
    try expectEqual(@as(?f32, null), led_again.back_after);
}

test "robot_course: one on the floor is shown a way up at once, and again once he has had the time; nobody else is" {
    const rise_decisions: u32 = 120;
    // Just down, however long he had been led before; then not until he has had the time.
    try expect(isShownAWayUp(true, false, 3, rise_decisions));
    try expect(!isShownAWayUp(true, true, rise_decisions - 1, rise_decisions));
    try expect(isShownAWayUp(true, true, rise_decisions, rise_decisions));
    // On his feet, just up or for long.
    try expect(!isShownAWayUp(false, true, 1000, rise_decisions));
    try expect(!isShownAWayUp(false, false, 1000, rise_decisions));
}

/// A reading whose every number is `number`.
fn readingOf(number: u32) Reading {
    const limbs: Reading.Limbs = .{ .own_sum = _f64(number), .matched_sum = _f64(number) };
    const spread: Spread = .{ .counts = @splat(number) };
    const gait: Gait = .{
        .step_lengths = spread,
        .step_lifts = spread,
        .dance_step_lengths = spread,
        .metres_slid = _f64(number),
        .seconds_on_toes = _f64(number),
        .danced_moments = number,
        .still_moments = number,
    };
    const springs: Effort.Springs = .{ .seen = _f64(number), .octaves = _f64(number), .octave_squares = _f64(number) };
    const effort: Effort = .{
        .metres = _f64(number),
        .seconds = _f64(number),
        .work = _f64(number),
        .torque_square_seconds = _f64(number),
        .acceleration_square_seconds = _f64(number),
        .leg_down = springs,
        .leg_up = springs,
        .arms = springs,
        .back = springs,
    };
    var reading: Reading = .{};
    inline for (@typeInfo(Reading).@"struct".field_names) |name| {
        @field(reading, name) = switch (@TypeOf(@field(reading, name))) {
            u32 => number,
            f64 => _f64(number),
            Reading.Limbs => limbs,
            Spread => spread,
            Gait => gait,
            Effort => effort,
            else => @compileError("a kind of number this does not know: " ++ name),
        };
    }
    return reading;
}

test "robot_course: characters' readings are added up, every number of them" {
    // One and two of everything are three: a number `add` forgets stays one.
    var sum: Reading = readingOf(1);
    sum.add(readingOf(2));
    try expectEqualDeep(readingOf(3), sum);
}

test "robot_course: a follower had strayed when he was half a metre from his place a second before he fell" {
    // He runs a second and a half in his place, trips, and is a metre behind half a second later: he had not strayed.
    // Nor had he a moment later; but one who has been half a metre away for a whole second had.
    var straying: Straying = .{};
    try expect(!straying.hadStrayed());
    for (0..45) |_| {
        straying.see(0.1);
    }
    for (0..15) |step| {
        straying.see(0.1 + 0.06 * _f32(step));
    }
    // He passed half a metre at the 53rd decision, and thirty are a second.
    try expect(!straying.hadStrayed());
    for (0..21) |_| {
        straying.see(1);
    }
    try expect(!straying.hadStrayed());
    straying.see(1);
    try expect(straying.hadStrayed());
}

test "robot_course: a stick that turns all along asks for one thing, and one that jumps for another" {
    // Round a circle of 4 m at 3 m/s, as on the course: 7.5 cm/s at every moment, and never the same twice.
    const moment_seconds: f32 = 1.0 / 30.0;
    var asked: AskedFor = .{};
    for (0..60) |moment| {
        const way_rad: f32 = 0.75 * moment_seconds * _f32(moment);
        asked.see(.{ .velocity = vec(3 * @sin(way_rad), 0, 3 * @cos(way_rad)) }, moment_seconds);
    }
    try expect(asked.isTakenUp() and asked.isToGo());
    asked.see(.{ .velocity = vec(0, 0, -3) }, moment_seconds);
    try expect(!asked.isTakenUp());
}

test "robot_course: a gait's steps, speed, sliding toes and still dance, off a figure of points" {
    // Walking, the left foot goes 0.8 m in half a second and is lifted 12 cm, stands for half a second, and so on; the
    // right one stands, its toe sliding at 0.2 m/s; the hands hang, or wave.
    const Figure = struct {
        walks: bool = true,
        waves: bool = false,
        is_down: bool = false,

        fn placesAt(figure: @This(), moment: usize) GaitBodies.Places {
            const walked: usize = if (figure.walks) moment else 0;
            const into_step: f32 = @min(_f32(walked % 30) / 15, 1);
            const lift: f32 = 0.12 * sinTurns(0.5 * into_step);
            const left: Vec = vec(0.8 * (_f32(walked / 30) + into_step), 0.1, 0.1 + lift);
            const root: Vec = vec(0.8 * _f32(walked) / 30, 0, 1);
            const wave: f32 = if (figure.waves) 0.2 * @sin(_f32(moment)) else 0;
            return .{
                .root = root,
                .head = root + vec(0, 0, if (figure.is_down) -0.5 else 0.7),
                .feet = .{ left, vec(0, -0.1, 0.1) },
                .toes = .{ left + vec(0.1, 0, -0.07), vec(0.1 + 0.2 * _f32(walked) / 30, -0.1, 0.03) },
                .hands = .{ root + vec(0, 0.4, wave), root + vec(0, -0.4, -wave) },
                .centre_of_mass = root,
            };
        }

        /// Ten seconds of it, after it was first seen standing, asked `input` for a while already.
        fn read(figure: @This(), input: CharacterInput) Gait {
            const standing: @This() = .{};
            var reader: GaitReader = .init(standing.placesAt(0));
            var gait: Gait = .{};
            for (1..300) |moment| {
                reader.see(&gait, figure.placesAt(moment), .{ .input = input, .seconds = 1 }, 1.0 / 30.0);
            }
            return gait;
        }
    };
    const to_go: CharacterInput = .{ .velocity = vec(1, 0, 0) };
    const to_dance: CharacterInput = .{ .action = .dance };
    const walker: Figure = .{};
    const walks: Gait = walker.read(to_go);
    try expectApproxEqAbs(@as(f32, 0.8), walks.step_lengths.median(), 0.003);
    try expectApproxEqAbs(@as(f32, 0.12), walks.step_lifts.median(), 0.003);
    try expectEqual(@as(u64, 10), walks.step_lengths.total());
    try expectApproxEqAbs(@as(f64, 0.8), walks.going.share(), 1.0e-3);
    try expectEqual(Gait.Going{}, walks.at_first);
    // The right toe is down all along and slides 2 m; the left one is down where its foot stands, half of the time, and
    // slides as it leaves the floor and comes back.
    try expect(walks.metres_slid > 2 and walks.metres_slid < 3.5);
    try expect(walks.seconds_on_toes > 14 and walks.seconds_on_toes < 16.5);
    try expectApproxEqAbs(walks.metres_slid / walks.seconds_on_toes, walks.slideSpeed(), 1.0e-9);
    try expectEqual([2]u32{ 0, 0 }, [2]u32{ walks.danced_moments, walks.still_moments });

    // Asked nothing of the kind, no step counts, though his toes are watched all the same; down on the floor, not even
    // they are.
    const unasked: Gait = walker.read(.{});
    try expectEqual(Spread{}, unasked.step_lengths);
    try expectEqual(Gait.Going{}, unasked.going);
    try expectEqual(walks.metres_slid, unasked.metres_slid);
    const crawler: Figure = .{ .is_down = true };
    try expectEqual(@as(f64, 0), crawler.read(to_go).seconds_on_toes);
    try expectEqual(@as(u64, 0), crawler.read(to_go).pushes_outside.total());

    // What he is asked changes halfway through a swing: that step counts whole, or not at all. And what he goes in the
    // first second after it counts by itself.
    for ([2]CharacterInput{ to_go, .{} }, [2]u64{ 1, 0 }) |then_asked, step_count| {
        var reader: GaitReader = .init(walker.placesAt(0));
        var gait: Gait = .{};
        for (1..30) |moment| {
            const is_first_half: bool = moment < 8;
            const input: CharacterInput = if (is_first_half) .{} else then_asked;
            reader.see(&gait, walker.placesAt(moment), .{ .input = input, .seconds = 1 }, 1.0 / 30.0);
        }
        try expectEqual(step_count, gait.step_lengths.total());
        try expectEqual(if (step_count == 0) @as(f32, 0) else 0.8025, gait.step_lengths.median());
        reader.see(&gait, walker.placesAt(30), .{ .input = to_go, .seconds = 0.9 }, 1.0 / 30.0);
        try expectApproxEqAbs(@as(f64, 0.8), gait.at_first.share(), 1.0e-3);
    }

    // Dancing, his steps count as well, apart from a walk's. He moves while he steps, or waves; on his feet with his
    // hands hanging, never.
    const dances: Gait = walker.read(to_dance);
    try expectEqual(walks.step_lengths, dances.dance_step_lengths);
    try expectEqual([2]Spread{ .{}, .{} }, [2]Spread{ dances.step_lengths, walks.dance_step_lengths });
    try expectEqual([2]u32{ 299, 0 }, [2]u32{ dances.danced_moments, dances.still_moments });
    const waver: Figure = .{ .walks = false, .waves = true };
    try expect(waver.read(to_dance).stillShare() < 0.1);
    const stander: Figure = .{ .walks = false };
    try expectEqual(@as(f64, 1), stander.read(to_dance).stillShare());
}

test "robot_course: a motion would have to push the floor under its centre of mass, or behind it as it speeds up" {
    // His ankles side by side, his toes' joints 14 cm before them, his centre of mass 0.9 m up.
    const Stander = struct {
        centre_ahead: f32,
        acceleration: Vec = splat(0),
        left_foot_ahead: f32 = 0,
        toes_up: f32 = 0,
        help: Vec = splat(0),

        fn outside(stander: @This()) ?f32 {
            return stander.read(.floor_alone_on_toes);
        }

        fn read(stander: @This(), comptime how: anytype) ?f32 {
            const seconds: f32 = 1.0 / 30.0;
            const left: Vec = vec(stander.left_foot_ahead, 0.1, 0.1);
            const right: Vec = vec(0, -0.1, 0.1);
            const toes_from_ankle: Vec = vec(0.14, 0, -0.07);
            var places: GaitBodies.Places = .{
                .root = vec(0, 0, 1),
                .head = vec(0, 0, 1.6),
                .feet = .{ left, right },
                .toes = .{ left + toes_from_ankle, right + toes_from_ankle },
                .hands = @splat(splat(0)),
                .centre_of_mass = vec(stander.centre_ahead, 0, 0.9),
                .help = stander.help,
            };
            var reader: GaitReader = .init(places);
            for (&places.toes) |*toe| {
                toe.* += vec(0, 0, stander.toes_up);
            }
            const centre: Vec = places.centre_of_mass;
            for (&reader.last, 0..) |*last, index| {
                const since: f32 = seconds * (_f32(index) - _f32(push_moments));
                places.centre_of_mass = centre + stander.acceleration * splat(0.5 * since * since);
                last.* = places;
            }
            return reader.pushOutside(seconds, how);
        }
    };
    const over_his_feet: Stander = .{ .centre_ahead = 0.1 };
    try expectEqual(@as(?f32, 0), over_his_feet.outside());
    // Leaning farther than his toes' tips, 21 cm before his ankles, or to a side, 14 cm from the middle.
    const leaning: Stander = .{ .centre_ahead = 0.41 };
    try expectApproxEqAbs(@as(f32, 0.2), leaning.outside().?, 1.0e-3);
    // Speeding up at 3 m/s^2 he would have to be pushed 27.5 cm behind his centre of mass, and his heels end 5 cm
    // behind his ankles. With a foot 30 cm behind the other, and leaning over the one before, he can.
    const starting: Stander = .{ .centre_ahead = 0.1, .acceleration = vec(3, 0, 0) };
    try expectApproxEqAbs(@as(f32, 0.1252), starting.outside().?, 1.0e-3);
    const starting_well: Stander = .{ .centre_ahead = 0.35, .acceleration = vec(3, 0, 0), .left_foot_ahead = 0.3 };
    try expectEqual(@as(?f32, 0), starting_well.outside());
    // In the air nothing pushes him, and with no foot down there is nowhere to.
    const flying: Stander = .{ .centre_ahead = 0.5, .acceleration = vec(0, 0, -9) };
    try expectEqual(@as(?f32, null), flying.outside());
    const on_no_foot: Stander = .{ .centre_ahead = 0.1, .toes_up = 0.05 };
    try expectEqual(@as(?f32, null), on_no_foot.outside());
    // Read with the heels, he stands on them, which end 5 cm before his ankles and 5 cm behind; and flat on his feet,
    // on all of them.
    try expectApproxEqAbs(@as(f32, 0.05), on_no_foot.read(.helped_on_heels_too).?, 1.0e-3);
    try expectEqual(@as(?f32, 0), over_his_feet.read(.helped_on_heels_too));
    try expectApproxEqAbs(@as(f32, 0.2), leaning.read(.helped_on_heels_too).?, 1.0e-3);
    // Helped by a tenth of his weight as he starts, he has to be pushed 9 cm less far behind him.
    const helped: Stander = .{ .centre_ahead = 0.1, .acceleration = vec(3, 0, 0), .help = vec(0.1, 0, 0) };
    try expectApproxEqAbs(@as(f32, 0.1252), helped.read(.floor_alone_on_toes).?, 1.0e-3);
    try expectApproxEqAbs(@as(f32, 0.1252 - 0.09), helped.read(.helped_on_heels_too).?, 1.0e-3);
}

test "robot_course: what a character lacks of motion matching's going, each lack by itself" {
    var alike: Reading = .{};
    alike.standing.see(0.02);
    for ([_]*Gait{ &alike.gait, &alike.matched_gait }) |gait| {
        gait.* = .{ .metres_slid = 10, .seconds_on_toes = 100, .danced_moments = 100, .still_moments = 2 };
        gait.going = .{ .metres = 80, .asked_metres = 100 };
        gait.step_lengths.see(1);
    }
    try expect(alike.lacks().eql(.empty));
    for (std.enums.values(Reading.Lack)) |lack| {
        var lacking: Reading = alike;
        switch (lack) {
            .short_steps => {
                lacking.gait.step_lengths = .{};
                lacking.gait.step_lengths.see(0.88);
            },
            .slow => lacking.gait.going.metres = 66,
            .sliding_feet => lacking.gait.metres_slid = 31,
            .hardly_dances => lacking.gait.still_moments = 8,
            .drifts => {
                lacking.standing = .{};
                lacking.standing.see(0.12);
            },
        }
        try expect(lacking.lacks().eql(.initOne(lack)));
        var line: Io.Writer.Allocating = .init(testing_allocator);
        defer line.deinit();
        try lacking.writeGait(&line.writer);
        try expect(endsWith(u8, line.written(), lack.text()));
        // The last of a row's columns, and as many of those as the header names.
        line.clearRetainingCapacity();
        try line.writer.writeAll("0,0,");
        try lacking.writeRow(&line.writer, .course, .alone, .{ .speed = 6 });
        const row: []const u8 = line.written();
        try expect(startsWith(u8, row, "0,0,course,alone,6,"));
        try expect(endsWith(u8, row[0 .. row.len - 1], @tagName(lack)));
        try expectEqual(std.mem.countScalar(u8, Reading.csv_header, ','), std.mem.countScalar(u8, row, ','));
    }
}

test "robot_course: minutes are read as a judged character's: the same going twice, and one who only stands" {
    const gpa: Allocator = testing_allocator;
    const made: *robot_stream.TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    const bodies: GaitBodies = try .find(stage.model, made.imported.names);
    var minutes: Minutes = try .init(gpa, stage, .running, .{ .characters = 2 });
    defer minutes.deinit();
    const alike: Reading = try .ofMinutes(gpa, bodies, &minutes, &minutes, 2);
    try expectEqualDeep(alike.matched_gait, alike.gait);
    try expect(alike.lacks().eql(.empty));
    try expect(alike.gait.step_lengths.median() > 0.5);
    try expect(alike.gait.seconds_on_toes > 1);
    // The few takes of a test's stage run at a fifth of the speed asked.
    try expect(alike.gait.going.share() > 0.15);

    var stands: Minutes = try .init(gpa, stage, .running, .{ .characters = 2 });
    defer stands.deinit();
    for (stands.clips) |clip| {
        for (1..clip.frame_count) |frame| {
            @memcpy(clip.targets[frame * clip.nq ..][0..clip.nq], clip.targets[0..clip.nq]);
        }
    }
    const still: Reading = try .ofMinutes(gpa, bodies, &stands, &minutes, 2);
    try expectEqual(alike.matched_gait, still.matched_gait);
    try expect(still.lacks().eql(.initMany(&.{ .short_steps, .slow })));
    // Standing on his feet, as he does, a body can: his centre of mass is where a body's is.
    try expectEqual(@as(f64, 0), still.gait.impossibleShare());
}

test "robot_course: asked to dance, each dances a piece of his own, and the same one at every judgement" {
    // Three pieces, and each fits: of six characters two dance each, and a second later they are still alike.
    const gpa: Allocator = testing_allocator;
    const made: *robot_stream.TestStage = try .initWithTwoDances(gpa);
    defer made.deinit(gpa);
    var goes: matched_character.Settings = robot_stream.default_settings;
    goes.fits_within = 100;
    var minutes: Minutes = try .init(gpa, &made.stage, .dancing, .{ .characters = 6, .character = goes });
    defer minutes.deinit();
    var again: Minutes = try .init(gpa, &made.stage, .dancing, .{ .characters = 6, .character = goes });
    defer again.deinit();
    const second: usize = @round(1 / frame_seconds);
    // The joints alone: where he stands and which way he faces are the root's seven numbers.
    const first_joint: usize = (SlotShape.present + 1 + 2 * second) * minutes.clips[0].nq + 7;
    const joint_count: usize = minutes.clips[0].nq - 7;
    for (minutes.clips, again.clips, 0..) |clip, played_again, character| {
        const joints: []const f32 = clip.targets[first_joint..][0..joint_count];
        try expect(eql(f32, joints, played_again.targets[first_joint..][0..joint_count]));
        for (minutes.clips[0..character], 0..) |other, before_him| {
            const is_his_piece: bool = before_him / 2 == character / 2;
            try expectEqual(is_his_piece, eql(f32, joints, other.targets[first_joint..][0..joint_count]));
        }
    }
}

test "robot_course: a spread's median is the middle one's half centimetre" {
    var spread: Spread = .{};
    try expectEqual(@as(f32, 0), spread.median());
    for ([_]f32{ 0.001, 0.012, 0.032, 0.05, 99 }) |metres| {
        spread.see(metres);
    }
    try expectApproxEqAbs(@as(f32, 0.0325), spread.median(), 1.0e-6);
    try expectApproxEqAbs(@as(f32, 0.0525), spread.ofShare(0.8), 1.0e-6);
    try expectEqual(@as(f64, 0.6), spread.shareOver(0.03));
    try expectEqual(@as(f64, 0), (Spread{}).shareOver(0));
    // A sprint's step is told from a run's.
    var sprint: Spread = .{};
    sprint.see(2.602);
    try expectApproxEqAbs(@as(f32, 2.6025), sprint.median(), 1.0e-6);
}

test "robot_course: minutes imagined begin as motion matching's, and are the same on any number of threads" {
    // Ten characters, more than a band; the imaginer's networks are zeros, and he goes on as he stood.
    const gpa: Allocator = testing_allocator;
    const made: *robot_stream.TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    var imaginer: Imaginer = try .initUntaught(gpa, stage);
    defer imaginer.deinit();
    var minutes: Minutes = try .init(gpa, stage, .running, .{ .characters = 10 });
    defer minutes.deinit();
    var by_one: Minutes = try .initImagined(gpa, stage, &minutes, &imaginer, .{});
    defer by_one.deinit();
    var threaded: Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    var by_three: Minutes = try .initImagined(gpa, stage, &minutes, &imaginer, .{ .count = 3, .io = threaded.io() });
    defer by_three.deinit();
    for (minutes.clips, by_one.clips, by_three.clips) |matched, one, three| {
        const width: usize = matched.nq;
        try expect(eql(f32, one.targets, three.targets));
        try expect(eql(f32, matched.targets[0 .. 2 * width], one.targets[0 .. 2 * width]));
        const last: usize = one.frame_count - 1;
        const matched_end: []const f32 = matched.targets[last * width ..][0..2];
        const own_end: []const f32 = one.targets[last * width ..][0..2];
        // Asked to go for eleven seconds, motion matching has, on the few captures it has here; he has not moved.
        const begun: []const f32 = one.targets[width..][0..2];
        try expect(hypot(matched_end[0] - begun[0], matched_end[1] - begun[1]) > 5);
        try expect(hypot(own_end[0] - begun[0], own_end[1] - begun[1]) < 0.5);
    }
    // Each step is drawn for what is asked at the frame after the one he is at: asked something else at the last but
    // one, he has read it by the end.
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const asked: []CharacterInput = try arena.dupe(CharacterInput, minutes.inputs[0]);
    asked[asked.len - 2] = .{ .action = .dance };
    var band: Band = try .init(gpa, stage, &imaginer, by_three.clips[0..1], &.{asked}, 1);
    defer band.deinit();
    band.play();
    try expectEqual(CharacterInput.Action.dance, band.crowd.asked[0].action);

    // Seen side by side, a moment is each one's own pose there.
    const recording: Recording = try .ofMinutes(arena, stage.model, &by_one, &minutes, 2);
    const kept: Recording.Recorded = recording.characters[7];
    try expectEqual((minutes.clips[7].frame_count - 2) / 2, kept.moment_count);
    const root: usize = 100 * stage.model.body_count + 1;
    const frame: usize = SlotShape.present + 2 * 101;
    const own_place: []const f32 = by_one.clips[7].targets[frame * minutes.clips[7].nq ..][0..3];
    const matched_place: []const f32 = minutes.clips[7].targets[frame * minutes.clips[7].nq ..][0..3];
    const own_root: [4]f32 = kept.own[root];
    const matched_root: [4]f32 = kept.matched[root];
    for (own_place, own_root[0..3], matched_place, matched_root[0..3]) |own, seen, others, seen_there| {
        try expectApproxEqAbs(own, seen, 1.0e-5);
        try expectApproxEqAbs(others, seen_there, 1.0e-5);
    }
}

test "robot_course: a leader who gives way plays what it would have, so far over the floor" {
    // Whoever leads, motion matching or an imaginer of zeros: two alike, of whom one gives way a little each decision.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const made: *robot_stream.TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    var imaginer: Imaginer = try .initUntaught(gpa, stage);
    defer imaginer.deinit();
    var minutes: Minutes = try .init(gpa, stage, .running, .{ .characters = 1 });
    defer minutes.deinit();
    const minute: *const dance.Clip = &minutes.clips[0];
    const inputs: []const CharacterInput = minutes.inputs[0];
    const width: usize = minute.nq;
    const begins_at: usize = SlotShape.present + 360;
    var data: rbt.Data = try .init(gpa, stage.model);
    defer data.deinit();
    @memcpy(data.joint_positions, minute.targets[begins_at * width ..][0..width]);
    const pose_before: []const f32 = minute.targets[(begins_at - 1) * width ..][0..width];
    rbt.differentiatePos(stage.model, data.joint_velocities, pose_before, data.joint_positions, frame_seconds);

    for ([_]bool{ false, true }) |is_imagined| {
        var leaders: [2]*Leader = undefined;
        var made_count: usize = 0;
        defer for (leaders[0..made_count]) |leader| {
            leader.deinit();
        };
        for (&leaders) |*leader| {
            leader.* = if (is_imagined)
                try Leader.initImagined(gpa, arena, stage, &imaginer, minute, 1)
            else
                try Leader.init(arena, stage, minute, minutes.doingsOf(0));
            made_count += 1;
            try leader.*.beginFrom(&data, begins_at, inputs);
        }
        const keeps_its_place: *Leader = leaders[0];
        const gives_way: *Leader = leaders[1];
        const step: [2]f32 = .{ 0.02, -0.01 };
        var given: f32 = 0;
        for (0..30) |decision| {
            const now: usize = begins_at + 2 * decision;
            for (leaders) |leader| {
                leader.playAhead(now, inputs);
            }
            gives_way.giveWay(now, step);
            given += 1;
            // From the frame before now to the last it has played; what lies behind stays where he was led by it.
            const first_moved: usize = now - 1;
            const before: usize = first_moved -| 1;
            for (before..gives_way.played_to + 1) |frame| {
                const steps_given: f32 = if (frame < first_moved) given - 1 else given;
                const kept: []const f32 = keeps_its_place.poseAt(frame);
                const moved: []const f32 = gives_way.poseAt(frame);
                const was_played: bool = frame >= begins_at - 1;
                if (!was_played) {
                    continue;
                }
                for (step, kept[0..2], moved[0..2]) |one, was, is| {
                    try expectApproxEqAbs(was + steps_given * one, is, 1.0e-5);
                }
                try expect(eql(f32, kept[2..], moved[2..]));
            }
        }
        // Begun again from a body, it is where that body is.
        const later: usize = begins_at + 60;
        for (leaders) |leader| {
            try leader.beginFrom(&data, later, inputs);
            leader.playAhead(later, inputs);
        }
        for (later - 1..gives_way.played_to + 1) |frame| {
            try expect(eql(f32, keeps_its_place.poseAt(frame), gives_way.poseAt(frame)));
        }
    }
}

test "robot_course: a leader who begins again for the first time was doing what the minute's own player was" {
    // A minute that lies down and gets up. A body half way up, as motion matching has it there: by its height alone it
    // could be standing up or stumbling. A leader who is not told what was done there has it walk; one who is has it go
    // on getting up. What he does after that is his own.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const made: *robot_stream.TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    var minutes: Minutes = try .init(gpa, stage, .lying, .{ .characters = 1 });
    defer minutes.deinit();
    const minute: *const dance.Clip = &minutes.clips[0];
    const inputs: []const CharacterInput = minutes.inputs[0];
    const doings: []const Doing = minutes.doingsOf(0);
    try expectEqual(minute.frame_count, doings.len);
    const width: usize = minute.nq;
    var data: rbt.Data = try .init(gpa, stage.model);
    defer data.deinit();
    const told: *Leader = try .init(arena, stage, minute, doings);
    const untold: *Leader = try .init(arena, stage, minute, &.{});
    var walked_untold: u32 = 0;
    for (doings, 0..) |doing, now| {
        const is_getting_up: bool = doing == .getting_up and now % 6 == 0 and now + 1 < minute.frame_count;
        if (!is_getting_up) {
            continue;
        }
        @memcpy(data.joint_positions, minute.targets[now * width ..][0..width]);
        const pose_before: []const f32 = minute.targets[(now - 1) * width ..][0..width];
        rbt.differentiatePos(stage.model, data.joint_velocities, pose_before, data.joint_positions, frame_seconds);
        // Each time as if it were the first: both of them walked until now.
        untold.motion.matched.mover.matched.doing = .travelling;
        told.motion.matched.mover.matched.doing = .travelling;
        try untold.beginFrom(&data, now, inputs);
        const walks_untold: bool = untold.motion.matched.mover.matched.doing == .travelling;
        told.motion.matched.minute_doings = doings;
        try told.beginFrom(&data, now, inputs);
        try expectEqual(@as(usize, 0), told.motion.matched.minute_doings.len);
        const walks_told: bool = told.motion.matched.mover.matched.doing == .travelling;
        // Standing, or all but: either walks. Lower than that, he who was told gets up.
        const stands: bool = walks_told and walks_untold;
        try expect(stands or told.motion.matched.mover.matched.doing == .getting_up);
        walked_untold += @intFromBool(walks_untold and !walks_told);
    }
    try expect(walked_untold > 1);
}

test "robot_course: a leader on the land plays what he would on a flat floor, laid on its steps" {
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const made: *robot_stream.TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    var minutes: Minutes = try .init(gpa, stage, .running, .{ .characters = 1 });
    defer minutes.deinit();
    const minute: *const dance.Clip = &minutes.clips[0];
    const inputs: []const CharacterInput = minutes.inputs[0];
    const hills: robot_ground.Hills = .{ .seed = 2 };
    const field: robot_ground.Field = .{ .side_bits = hills.side_bits, .heights = try hills.make(arena) };
    // Where he is begun again: where the land lifts or lowers him the most, or six seconds in on a flat floor.
    var now: usize = SlotShape.present + 360;
    var highest: f32 = 0;
    // On steps of no height he is the leader of the flat floor, to the bit, begun again or not; on whole ones he is
    // where that one is, higher or lower by the steps.
    for ([_]f32{ 0, 1 }) |steepness| {
        const land: Land = .{ .field = field, .steepness = steepness };
        const ground: robot_ground.Ground = land.groundFor(0, minute.pose(SlotShape.present));
        const on_the_flat: *Leader = try .init(arena, stage, minute, minutes.doingsOf(0));
        const on_the_land: *Leader = try .init(arena, stage, minute, minutes.doingsOf(0));
        try on_the_land.layOn(arena, ground);
        for (SlotShape.present..minute.frame_count) |frame| {
            const flat: []const f32 = on_the_flat.poseAt(frame);
            const laid: []const f32 = on_the_land.poseAt(frame);
            if (steepness == 0) {
                try expectEqualSlices(f32, flat, laid);
                continue;
            }
            try expectApproxEqAbs(flat[0], laid[0], 0.001);
            try expectApproxEqAbs(flat[1], laid[1], 0.001);
            const lifted: f32 = @abs(laid[2] - flat[2]);
            const can_go_on: bool = frame + Leader.read_ahead < minute.frame_count;
            if (can_go_on and lifted > highest) {
                highest = lifted;
                now = frame;
            }
        }
        const wanted: usize = now + Leader.read_ahead;
        const height_after: f32 = on_the_land.poseAt(wanted)[2];
        // Begun again from the body that stands where he is: he goes on from there, on the land as it is there.
        var data: rbt.Data = try .init(gpa, stage.model);
        defer data.deinit();
        @memcpy(data.joint_positions, on_the_land.poseAt(now));
        const before: []const f32 = on_the_land.poseAt(now - 1);
        rbt.differentiatePos(stage.model, data.joint_velocities, before, data.joint_positions, frame_seconds);
        const body_height: f32 = data.joint_positions[2];
        try on_the_land.beginFrom(&data, now, inputs);
        on_the_land.playAhead(now, inputs);
        try expectEqual(wanted, on_the_land.played_to);
        try expectApproxEqAbs(body_height, on_the_land.poseAt(now)[2], 0.02);
        // A quarter of a second on he is about as high as if he had never begun again.
        try expectApproxEqAbs(height_after, on_the_land.poseAt(wanted)[2], 0.1);
        if (steepness == 0) {
            try on_the_flat.beginFrom(&data, now, inputs);
            on_the_flat.playAhead(now, inputs);
            for (now - 1..wanted + 1) |frame| {
                try expectEqualSlices(f32, on_the_flat.poseAt(frame), on_the_land.poseAt(frame));
            }
        }
    }
    // His minute leads over one of the game's cubes.
    try expect(highest > 0.9 * robot_ground.column_width);
}

test "robot_course: a leader is played as far ahead as he is read, and begins again from the body he is given" {
    // Whoever leads: motion matching, or an imaginer of zeros, who goes on as the body went.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const made: *robot_stream.TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    var imaginer: Imaginer = try .initUntaught(gpa, stage);
    defer imaginer.deinit();
    var minutes: Minutes = try .init(gpa, stage, .running, .{ .characters = 1 });
    defer minutes.deinit();
    const minute: *const dance.Clip = &minutes.clips[0];
    const inputs: []const CharacterInput = minutes.inputs[0];
    const width: usize = minute.nq;
    // Six seconds in, motion matching runs: a body that does what it does there, a metre aside.
    const now: usize = SlotShape.present + 360;
    var data: rbt.Data = try .init(gpa, stage.model);
    defer data.deinit();
    @memcpy(data.joint_positions, minute.targets[now * width ..][0..width]);
    const pose_before: []const f32 = minute.targets[(now - 1) * width ..][0..width];
    rbt.differentiatePos(stage.model, data.joint_velocities, pose_before, data.joint_positions, frame_seconds);
    data.joint_positions[0] += 1;
    const last_frame: usize = minute.frame_count - 1;
    const read_ahead: usize = Leader.read_ahead;
    try expectEqual(@as(usize, 14), read_ahead);

    const matched: *Leader = try .init(arena, stage, minute, minutes.doingsOf(0));
    defer matched.deinit();
    try expectEqual(last_frame, matched.played_to);
    const imagined: *Leader = try .initImagined(gpa, arena, stage, &imaginer, minute, 1);
    defer imagined.deinit();
    try expectEqual(@as(usize, SlotShape.present), imagined.played_to);
    imagined.playAhead(SlotShape.present, inputs);
    try expectEqual(SlotShape.present + read_ahead, imagined.played_to);
    // Nothing more until he has gone on.
    imagined.playAhead(SlotShape.present, inputs);
    try expectEqual(SlotShape.present + read_ahead, imagined.played_to);

    // He goes on as motion matching went: from where it runs, at its speed.
    var running: dance.Clip = minute.*;
    running.targets = minute.targets[(now - SlotShape.present) * width ..];
    running.frame_count = minute.frame_count - (now - SlotShape.present);
    const at_a_run: *Leader = try .initImagined(gpa, arena, stage, &imaginer, &running, 1);
    defer at_a_run.deinit();
    at_a_run.playAhead(SlotShape.present, inputs);
    const begun: []const f32 = at_a_run.poseAt(SlotShape.present);
    const gone_to: []const f32 = at_a_run.poseAt(SlotShape.present + read_ahead);
    for (0..2) |axis| {
        const went: f32 = _f32(read_ahead) * frame_seconds * data.joint_velocities[axis];
        try expectApproxEqAbs(went, gone_to[axis] - begun[axis], 0.08);
    }

    // Each of the imaginer's steps is drawn for what is asked at the frame after it begins, motion matching's for what
    // is asked at its own.
    const asked: []CharacterInput = try arena.dupe(CharacterInput, inputs);
    asked[now + read_ahead - 1] = .{ .action = .dance };
    try imagined.beginFrom(&data, now, asked);
    imagined.playAhead(now, asked);
    try expectEqual(CharacterInput.Action.dance, imagined.motion.imagined.crowd.asked[0].action);
    asked[now + read_ahead - 1] = inputs[now];
    asked[now + read_ahead] = .{ .action = .dance };
    try matched.beginFrom(&data, now, asked);
    matched.playAhead(now, asked);
    try expect(matched.motion.matched.mover.matched.doing == .dancing);

    for ([2]*Leader{ matched, imagined }) |leader| {
        try leader.beginFrom(&data, now, inputs);
        try expectEqual(now, leader.played_to);
        leader.playAhead(now, inputs);
        try expectEqual(now + read_ahead, leader.played_to);
        // A frame before, where the body was; and on at the body's 3 m/s.
        for ([_]usize{ 0, 3, read_ahead + 1 }) |frames_on| {
            const seconds: f32 = (_f32(frames_on) - 1) * frame_seconds;
            const most_apart: f32 = if (frames_on == 0) 0.01 else 0.08;
            const pose: []const f32 = leader.poseAt(now + frames_on - 1);
            for (0..2) |axis| {
                const expected: f32 = data.joint_positions[axis] + seconds * data.joint_velocities[axis];
                try expectApproxEqAbs(expected, pose[axis], most_apart);
            }
        }
        // To the minute's end, and no further.
        leader.playAhead(last_frame - 3, inputs);
        try expectEqual(last_frame, leader.played_to);
    }
}
