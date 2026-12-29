//! robot_stream - THE MOTION MATCHING CHARACTER ON GENO, AND THE STREAM OF HIM A POLICY TRAINS ON
//! (robotgpu_plan.md v10, 4.1, 4.2 and 4.4 to 4.6)
//!
//!     GenoMotions   what the character can do (`matched_character.Motions`), with what puts him on Geno
//!     Mover         one character's frames on Geno, one after another - or on from where a simulated body is
//!     Character     a mover with a room of his own to work in: the lab's
//!     Player        who asks for the motions in training
//!     RowBook       how often each motion is fallen in: what the player asks for more of
//!     Stream        a mover, a player and a SLOT for each character of a fleet: a clip of a round's frames, written
//!                   again before every round
//!     Together      how a follower and his leader keep together at play: the judge's rules and the lab's
//!     Growth        how steep the land becomes under each character of a stream
//!
//! THE STREAM. A fleet's character tracks the clip in his slot. Between two rounds each slot's last frames, those the
//! policy has already been shown, become its first ones, and the rest are played anew - or, for a character who is
//! told what a game tells and no more, the mover starts again from his simulated body, so that what he is asked to
//! follow is always what motion matching would do from where he really is (D32). Nothing in a slot changes while a
//! round runs. Its first characters may have ANOTHER LEADER (`OtherLeader`): the imaginer they are to follow at play.
//!
//! ON THE LAND (`Stream.Options.on_land`). The leaders know a flat floor. Their slots stay on it, and the fleet follows
//! others, each laid on the land under its character (`robot_climb`); a body they go on from is taken down to them.
//!
//! COORDINATES: the robot's, z up, metres, Geno's joints in the model's own order; the mover's are y up inside.

const std = @import("std");
const Io = std.Io;
const zm = @import("zm");
const rbt = @import("robot");
const character_flow = @import("character_flow.zig");
const character_input = @import("character_input.zig");
const codecs = @import("codecs.zig");
const dance = @import("robot_dance.zig");
const geno = @import("robot_geno.zig");
const matched_character = @import("matched_character.zig");
const motion_jobs = @import("motion_jobs.zig");
const motion_matching = @import("motion_matching.zig");
const native_os = @import("native_os.zig");
const robot_climb = @import("robot_climb.zig");
const robot_ground = @import("robot_ground.zig");
const robot_mjcf = @import("robot_mjcf.zig");
const track = @import("robot_track.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const allocPrint = std.fmt.allocPrint;
const join = std.fs.path.join;
const testing_allocator = std.testing.allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const Random = std.Random;

const Vec = zm.Vec;
const Quat = zm.Quat;
const angleBetween = zm.angleBetween;
const vec = zm.vec;
const splat = zm.splat;
const qmul = zm.qmul;
const rotate = zm.rotate;
const conjugate = zm.conjugate;
const rotateAboutYUp = zm.rotateAboutYUp;
const wrapAngleRad = zm.wrapAngleRad;
const yawOfDirectionYUpRad = zm.yawOfDirectionYUpRad;
const inf = zm.inf;
const length3 = zm.length3;
const clamp = zm.clamp;
const lerp = zm.lerp;
const degFromRad = zm.degFromRad;
const radFromDeg = zm.radFromDeg;
const assertf = zm.assertf;
const assertUnreachable = zm.assertUnreachable;
const _f32 = zm._f32;
const _u32 = zm._u32;
const _usize = zm._usize;
const pi = zm.pi;
const tau = zm.tau;

const CharacterInput = character_input.CharacterInput;
const Climber = robot_climb.Climber;
pub const BodyState = track.BodyState;
const Doing = matched_character.Doing;
const MatchedCharacter = matched_character.MatchedCharacter;
const Motions = matched_character.Motions;
const SearchHeap = motion_matching.SearchHeap;
const TakeFile = matched_character.TakeFile;
const TakeUse = matched_character.TakeUse;
const Taste = matched_character.Taste;

/// The mover's frames come 60 a second, as the takes' and the physics' do.
pub const frame_seconds: f32 = 1.0 / 60.0;

/// Up, a man's head is this high at least, as a share of a stander's; down, no higher than that. The judge's rule of a
/// fall (`robot_course`), and the training's (`Footing`).
pub const up_share: f32 = 0.8;
pub const down_share: f32 = 0.6;

/// Asked to be up again after a lie, he has this long.
pub const rise_seconds: f32 = 4;

/// The most joints a take's skeleton may have here.
const most_joints: usize = 64;

// ------------------------------------------------------------------------------------------------------------------
// WHAT HE CAN DO, ON GENO
// ------------------------------------------------------------------------------------------------------------------

/// How far above the floor a frame's lowest point is put, in metres: the baked takes' own clearance.
const floor_clearance: f32 = 0.001;

/// How far the pose in `probe`'s coordinates must rise for its lowest point to be at the floor's clearance; below 0
/// for one in the air.
fn liftNeeded(model: *const rbt.Model, probe: *rbt.Data) f32 {
    probe.stage = .stale;
    rbt.kinematics(model, probe);
    return floor_clearance - rbt.lowestPoint(model, probe);
}

/// How fast a lift comes and goes, in m/s: over a take's frames, and as he enters and leaves a stretch.
const lift_change_speed: f32 = 0.5;

/// How many frames on each side the corners of a take's lifts are rounded over.
const rounded_over: usize = 2;

/// THE LIFTS OF A TAKE, NEVER UNDER WHAT A FRAME NEEDS: the least that change no faster than `lift_change_speed` - so
/// that they are the needs themselves wherever those change slowly, and a hand that dips through the floor for two
/// frames raises him over ten and not at once - and then their corners rounded: each frame takes the most within
/// `rounded_over` frames of it, then the mean of those, every one of which is at least the frame's own.
fn smoothLifts(
    gpa: Allocator,
    needs: []const f32,
    out_lifts: []f32,
) Allocator.Error!void {
    const most_change: f32 = lift_change_speed * frame_seconds;
    const least: []f32 = try gpa.dupe(f32, needs);
    defer gpa.free(least);
    for (1..least.len) |frame| {
        least[frame] = @max(least[frame], least[frame - 1] - most_change);
    }
    for (1..least.len) |frames_from_the_end| {
        const frame: usize = least.len - 1 - frames_from_the_end;
        least[frame] = @max(least[frame], least[frame + 1] - most_change);
    }
    const most_around: []f32 = try gpa.alloc(f32, needs.len);
    defer gpa.free(most_around);
    for (most_around, 0..) |*most, frame| {
        const first: usize = frame -| rounded_over;
        const end: usize = @min(frame + rounded_over + 1, needs.len);
        most.* = std.mem.max(f32, least[first..end]);
    }
    for (out_lifts, 0..) |*lift, frame| {
        const first: usize = frame -| rounded_over;
        const end: usize = @min(frame + rounded_over + 1, needs.len);
        var sum: f32 = 0;
        for (most_around[first..end]) |most| {
            sum += most;
        }
        lift.* = sum / _f32(end - first);
    }
}

/// WHAT THE CHARACTER CAN DO, ON GENO: read once, then only read by every mover, on any thread.
pub const GenoMotions = struct {
    gpa: Allocator,
    motions: Motions,
    model: *const rbt.Model,
    copier: geno.Copier,
    /// Each joint's turn in the first take's first frame: what a joint that no body of Geno carries - a bone's end -
    /// keeps when a body is read back.
    resting_turns: []Quat,
    /// Each take's name, its file's.
    take_names: [][]u8,
    /// Every frame of every take on Geno, one after another: what the joints' boxes are measured on (`jointBoxes`).
    take_frames: []f32,
    /// HOW FAR EACH FRAME OF A TAKE PLAYED IN STRETCHES IS LIFTED to stand on the floor, smoothed over the frames
    /// around it (`smoothLifts`); a searched take's list is empty, each of its frames lifted as it is met.
    lifts: [][]f32,
    /// How whoever plays them keeps his balance (`keepBalance`): he does not, unless asked to.
    balance: motion_matching.BalanceSettings = .{},

    /// The motions of `files` on the robot `imported`, whose rest `bind` is (`geno.readPose` of `geno.bind_bvh`).
    pub fn init(
        gpa: Allocator,
        imported: *const robot_mjcf.Imported,
        bind: geno.Posed,
        files: []const TakeFile,
    ) !GenoMotions {
        var reader: TakeReader = .{
            .gpa = gpa,
            .imported = imported,
            .bind = bind,
            .probe = try rbt.Data.initPosed(gpa, &imported.model),
        };
        defer reader.probe.deinit();
        errdefer reader.discard();
        const motions: Motions = try .init(gpa, files, .{ .context = &reader, .takeRead = TakeReader.takeRead });
        return .onGeno(motions, &reader, files);
    }

    /// `of_takes`, with what `reader` has read of them, which is theirs from here on. Where it fails `of_takes` is let
    /// go, and the reader's stays the reader's.
    fn onGeno(
        of_takes: Motions,
        reader: *TakeReader,
        files: []const TakeFile,
    ) !GenoMotions {
        const gpa: Allocator = reader.gpa;
        var motions: Motions = of_takes;
        errdefer motions.deinit();
        const take_names: [][]u8 = try gpa.alloc([]u8, files.len);
        errdefer gpa.free(take_names);
        var named: usize = 0;
        errdefer for (take_names[0..named]) |name| {
            gpa.free(name);
        };
        for (take_names, files) |*name, file| {
            name.* = try gpa.dupe(u8, file.take.name);
            named += 1;
        }
        const lifts: [][]f32 = try reader.lifts.toOwnedSlice(gpa);
        errdefer reader.lifts = .fromOwnedSlice(lifts);
        return .{
            .gpa = gpa,
            .motions = motions,
            .model = &reader.imported.model,
            .copier = reader.copier.?,
            .resting_turns = reader.resting_turns,
            .take_names = take_names,
            .take_frames = try reader.frames.toOwnedSlice(gpa),
            .lifts = lifts,
        };
    }

    /// THEM MADE WHILE THE GAME GOES ON, a piece a step (`motion_jobs.MotionsLoader`), for whoever moves by them and
    /// measures nothing on their frames: `take_frames` stays empty, so there are no boxes of joints to be had
    /// (`jointBoxes`).
    pub const Loader = struct {
        /// On the heap: the loader of the motions tells it of each take.
        reader: *TakeReader,
        motions: motion_jobs.MotionsLoader,

        /// As `GenoMotions.init`. `imported`, `bind` and the bytes of `files` stay the caller's until he is done.
        pub fn init(
            gpa: Allocator,
            imported: *const robot_mjcf.Imported,
            bind: geno.Posed,
            files: []const TakeFile,
        ) !Loader {
            const reader: *TakeReader = try gpa.create(TakeReader);
            errdefer gpa.destroy(reader);
            reader.* = .{
                .gpa = gpa,
                .imported = imported,
                .bind = bind,
                .probe = try rbt.Data.initPosed(gpa, &imported.model),
                .keeps_frames = false,
            };
            errdefer reader.probe.deinit();
            return .{ .reader = reader, .motions = motion_jobs.MotionsLoader.init(gpa, files, .{
                .context = reader,
                .looks_at_all = false,
                .takeRead = TakeReader.takeRead,
            }) };
        }

        pub fn deinit(loader: *Loader) void {
            const gpa: Allocator = loader.reader.gpa;
            loader.motions.deinit();
            loader.reader.discard();
            loader.reader.probe.deinit();
            gpa.destroy(loader.reader);
            loader.* = undefined;
        }

        /// One piece more, and the motions on Geno when that was the last one (`MotionsLoader.step`).
        pub fn step(loader: *Loader, comptime registry: type, room: []u8) !?GenoMotions {
            const motions: Motions = try loader.motions.step(registry, room) orelse return null;
            return try loader.handOver(motions);
        }

        /// All that is left, here and now.
        pub fn finish(loader: *Loader) !GenoMotions {
            return loader.handOver(try loader.motions.finish());
        }

        fn handOver(loader: *Loader, motions: Motions) !GenoMotions {
            const made: GenoMotions = try .onGeno(motions, loader.reader, loader.motions.files);
            // What the reader had is theirs now.
            loader.reader.copier = null;
            loader.reader.resting_turns = &.{};
            return made;
        }
    };

    /// EVERY MOVER MADE FROM NOW ON KEEPS HIS BALANCE as `balance` says: his own body is moved only as his feet can
    /// push it, and the search looks for frames whose feet stand as his do.
    pub fn keepBalance(stage: *GenoMotions, balance: motion_matching.BalanceSettings) Allocator.Error!void {
        const database: *motion_matching.Database = &stage.motions.database;
        var features: motion_matching.FeatureSettings = database.features;
        const support: usize = @backingInt(motion_matching.FeatureKind.support);
        features.weights[support] = if (balance.is_on) balance.support_weight else 0;
        try database.rebuild(stage.gpa, features);
        stage.balance = balance;
    }

    pub fn deinit(stage: *GenoMotions) void {
        const gpa: Allocator = stage.gpa;
        stage.motions.deinit();
        stage.copier.deinit(gpa);
        gpa.free(stage.resting_turns);
        for (stage.take_names, stage.lifts) |name, take_lifts| {
            gpa.free(name);
            gpa.free(take_lifts);
        }
        gpa.free(stage.take_names);
        gpa.free(stage.take_frames);
        gpa.free(stage.lifts);
        stage.* = undefined;
    }

    /// What of Geno it takes to lay his motions on the land.
    pub fn figure(stage: *const GenoMotions) robot_climb.Figure {
        const take: motion_matching.PreparedTake = stage.motions.database.takes.items[0];
        return .{
            .model = stage.model,
            .copier = stage.copier,
            .resting_turns = stage.resting_turns,
            .parents = take.skeleton.parents,
            .offsets = take.skeleton.offsets,
            .legs = take.roles.legs,
        };
    }

    /// How many numbers a frame of Geno's coordinates holds.
    pub fn coordinateCount(stage: *const GenoMotions) usize {
        return stage.model.coordinate_count;
    }

    /// How many numbers a body of his holds, its coordinates and its velocities.
    pub fn bodyNumbers(stage: *const GenoMotions) usize {
        return stage.model.coordinate_count + stage.model.dof_count;
    }

    /// The smoothed lift of take `take` at `frame`, between two frames their mix; 0 for a searched take.
    fn liftAt(stage: *const GenoMotions, take: usize, frame: f64) f32 {
        const take_lifts: []const f32 = stage.lifts[take];
        if (take_lifts.len == 0) {
            return 0;
        }
        const last: usize = take_lifts.len - 1;
        const whole_frame: u32 = @trunc(@max(frame, 0));
        const before: usize = @min(whole_frame, last);
        const after: usize = @min(before + 1, last);
        const share: f32 = clamp(_f32(frame) - _f32(before), 0, 1);
        return take_lifts[before] + (take_lifts[after] - take_lifts[before]) * share;
    }

    /// THE BOX EACH BALL JOINT MAY TURN IN (`rbt.rotationBoxes`), wide enough for every frame of every take and of
    /// `also`'s clips, and for `margin` radians more: `out_boxes`, one a joint, null for one that is no ball.
    pub fn jointBoxes(
        stage: *const GenoMotions,
        gpa: Allocator,
        also: []const *const dance.Clip,
        margin: f32,
        out_boxes: []?rbt.RotationBox,
    ) Allocator.Error!void {
        var frames: ArrayList(f32) = .empty;
        defer frames.deinit(gpa);
        try frames.appendSlice(gpa, stage.take_frames);
        for (also) |clip| {
            try frames.appendSlice(gpa, clip.targets);
        }
        const frame_count: usize = frames.items.len / stage.coordinateCount();
        rbt.rotationBoxes(stage.model, frames.items, frame_count, margin, out_boxes);
    }

    /// What reads the takes on their way into the motions (`matched_character.TakeWatcher`).
    const TakeReader = struct {
        gpa: Allocator,
        imported: *const robot_mjcf.Imported,
        bind: geno.Posed,
        probe: rbt.Data,
        /// Made from the first take: every take has its skeleton.
        copier: ?geno.Copier = null,
        resting_turns: []Quat = &.{},
        lifts: ArrayList([]f32) = .empty,
        frames: ArrayList(f32) = .empty,
        /// Whether each frame's pose is kept (`GenoMotions.take_frames`). Without them a searched take is hardly
        /// looked at.
        keeps_frames: bool = true,

        fn discard(reader: *TakeReader) void {
            if (reader.copier) |*copier| {
                copier.deinit(reader.gpa);
            }
            reader.gpa.free(reader.resting_turns);
            for (reader.lifts.items) |take_lifts| {
                reader.gpa.free(take_lifts);
            }
            reader.lifts.deinit(reader.gpa);
            reader.frames.deinit(reader.gpa);
        }

        fn takeRead(
            context: *anyopaque,
            take: character_flow.Take,
            use: TakeUse,
        ) anyerror!void {
            const reader: *TakeReader = @ptrCast(@alignCast(context));
            const gpa: Allocator = reader.gpa;
            const joint_count: usize = take.skeleton.jointCount();
            if (joint_count > most_joints) {
                return error.TooManyJoints;
            }
            const is_the_first: bool = reader.copier == null;
            if (is_the_first) {
                var one_frame: character_flow.Take = take;
                one_frame.frame_count = 1;
                var capture: codecs.bvh.Data = try character_flow.captureOfTake(gpa, one_frame);
                defer capture.deinit();
                reader.resting_turns = try gpa.dupe(Quat, take.local_rotations[0..joint_count]);
                reader.copier = try geno.Copier.init(gpa, reader.imported, reader.bind, capture);
            }
            const lifted_as_met: bool = use == .travel;
            if (lifted_as_met and !reader.keeps_frames) {
                try reader.lifts.append(gpa, &.{});
                return;
            }
            const needs: []f32 = try gpa.alloc(f32, take.frame_count);
            defer gpa.free(needs);
            for (needs, 0..) |*need, frame| {
                const first: usize = take.at(frame, 0);
                const turns: []const Quat = take.local_rotations[first..][0..joint_count];
                const pose: []f32 = reader.probe.joint_positions;
                reader.copier.?.write(turns, take.local_positions[first], pose);
                if (reader.keeps_frames) {
                    try reader.frames.appendSlice(gpa, pose);
                }
                need.* = @max(liftNeeded(&reader.imported.model, &reader.probe), 0);
            }
            if (lifted_as_met) {
                try reader.lifts.append(gpa, &.{});
                return;
            }
            const smoothed: []f32 = try gpa.alloc(f32, take.frame_count);
            errdefer gpa.free(smoothed);
            try smoothLifts(gpa, needs, smoothed);
            try reader.lifts.append(gpa, smoothed);
        }
    };
};

/// The list of a folder's takes (`readTakeFolder`).
pub const take_list_name: []const u8 = "motions.zon";

/// The most bytes a file of the folder's may hold: LAFAN1's longest takes are some tens of megabytes of text.
const most_file_bytes: usize = 256 << 20;

/// THE TAKES OF A FOLDER ON DISK, read whole: those its list names, `motions.zon` (`matched_character.MotionTake`),
/// each from `<name>.bvh` beside it. `error.TakesNotRead` where the list or a take cannot be, `out_why` then saying
/// which and why. All in `arena`: needed only until the motions are made of them.
pub fn readTakeFolder(
    arena: Allocator,
    io: Io,
    folder: []const u8,
    out_why: *[]const u8,
) ![]TakeFile {
    const MotionTake: type = matched_character.MotionTake;
    const list_path: []const u8 = try join(arena, &.{ folder, take_list_name });
    const list_bytes: []const u8 = try native_os.readWhole(arena, io, list_path, most_file_bytes) orelse {
        out_why.* = try allocPrint(arena, "{s} is not there", .{list_path});
        return error.TakesNotRead;
    };
    var diagnostics: std.zon.parse.Diagnostics = undefined;
    const listed: []const MotionTake = std.zon.parse.fromSlice([]const MotionTake, .{
        .gpa = arena,
        .arena = arena,
        .source = try arena.dupeSentinel(u8, list_bytes, 0),
        .diagnostics = &diagnostics,
    }) catch |err| {
        if (err == error.ParseZon) {
            out_why.* = try allocPrint(arena, "{f}", .{diagnostics.fmt(list_path)});
            return error.TakesNotRead;
        }
        return err;
    };
    const files: []TakeFile = try arena.alloc(TakeFile, listed.len);
    for (files, listed) |*file, take| {
        const file_name: []const u8 = try allocPrint(arena, "{s}.bvh", .{take.name});
        const path: []const u8 = try join(arena, &.{ folder, file_name });
        const bytes: []const u8 = try native_os.readWhole(arena, io, path, most_file_bytes) orelse {
            out_why.* = try allocPrint(arena, "{s} is not there", .{path});
            return error.TakesNotRead;
        };
        file.* = .{ .take = take, .bytes = bytes };
    }
    return files;
}

/// A CLIP OF `frame_count` FRAMES TO BE PLAYED INTO: a stage's motion, `coordinate_count` numbers a frame, of which
/// none is written yet. The caller's, freed by its `deinit`.
pub fn emptyClip(
    gpa: Allocator,
    frame_count: usize,
    coordinate_count: usize,
) Allocator.Error!dance.Clip {
    const targets: []f32 = try gpa.alloc(f32, frame_count * coordinate_count);
    errdefer gpa.free(targets);
    const residual: []f32 = try gpa.alloc(f32, frame_count);
    errdefer gpa.free(residual);
    const residual_body: []u32 = try gpa.alloc(u32, frame_count);
    errdefer gpa.free(residual_body);
    const helps: []Vec = try gpa.alloc(Vec, frame_count);
    @memset(residual, 0);
    @memset(residual_body, 0);
    @memset(helps, splat(0));
    return .{
        .gpa = gpa,
        .frame_count = frame_count,
        .frame_time = frame_seconds,
        .nq = coordinate_count,
        .targets = targets,
        .residual = residual,
        .residual_body = residual_body,
        .helps = helps,
    };
}

// ------------------------------------------------------------------------------------------------------------------
// ONE CHARACTER, FRAME BY FRAME
// ------------------------------------------------------------------------------------------------------------------

/// WHAT A THREAD STEPS MOVERS IN: the search's heap, and a body to measure poses on.
pub const Room = struct {
    heap: SearchHeap,
    probe: rbt.Data,
    /// A body's speeds, held to what is carried on from it (`Mover.answerBody`): one for each of the model's freedoms.
    velocities: []f32,

    pub fn init(gpa: Allocator, stage: *const GenoMotions) !Room {
        var heap: SearchHeap = try stage.motions.database.makeSearchHeap(gpa);
        errdefer heap.deinit(gpa);
        const velocities: []f32 = try gpa.alloc(f32, stage.model.dof_count);
        errdefer gpa.free(velocities);
        return .{ .heap = heap, .probe = try rbt.Data.initPosed(gpa, stage.model), .velocities = velocities };
    }

    pub fn deinit(room: *Room, gpa: Allocator) void {
        room.heap.deinit(gpa);
        room.probe.deinit();
        gpa.free(room.velocities);
        room.* = undefined;
    }
};

/// A mover's settings (`matched_character.Settings`): the wanted velocity is reached at 6 m/s2, and the takes' own
/// speeds and accelerations are motion matching's to keep.
pub const default_settings: matched_character.Settings = .{};

/// How fast a joint of a body still turns as he goes on from it, at most, in rad/s. The shin of a body that hits the
/// floor whips at three times that (Dec 22: 29 rad/s in one of a hundred): carried on, it swung through the floor and
/// threw him up 25 cm.
const most_carried_turning: f32 = 10;

/// A CHARACTER AS WHOEVER ASKS HIM SEES HIM: the way he faces along the ground and where he is on it, in his own world,
/// y up; what he is doing; and by which of the takes' ways, if by one.
pub const Seen = struct {
    forward: Vec,
    place: Vec,
    doing: Doing,
    way: ?u32 = null,
};

/// THE CHARACTER ON GENO: motion matching's frames, each copied onto Geno's joints and lifted onto the floor.
pub const Mover = struct {
    matched: MatchedCharacter,
    /// The lift of the stretch he plays (`GenoMotions.lifts`): from one stretch to the next it changes no faster than
    /// `lift_change_speed`.
    stretch_lift: f32 = 0,
    /// What his newest frame needed over that.
    more_lift: f32 = 0,
    /// How deep the body he was last put on stood in the floor.
    sunk_at_first: f32 = 0,
    /// Put on a body, and not yet lifted by all that his frames need (`liftOf`).
    is_settling: bool = false,

    pub fn init(
        gpa: Allocator,
        stage: *const GenoMotions,
        settings: matched_character.Settings,
    ) Allocator.Error!Mover {
        var goes: matched_character.Settings = settings;
        if (stage.balance.is_on) {
            goes.controller.balance = stage.balance;
            // the captured actor's own speed says nothing to him: he goes as his player asks, as far as his feet let
            // him
            goes.controller.steering.velocity_share = 1;
        }
        return .{ .matched = try MatchedCharacter.init(gpa, &stage.motions, goes) };
    }

    pub fn deinit(mover: *Mover, gpa: Allocator) void {
        mover.matched.deinit(gpa);
        mover.* = undefined;
    }

    /// This mover made as `other` is (`motion_matching.Controller.copyFrom`): stepped alike, the two go on alike.
    pub fn copyFrom(mover: *Mover, other: *const Mover) void {
        const own_matched: MatchedCharacter = mover.matched;
        mover.* = other.*;
        mover.matched = own_matched;
        mover.matched.copyFrom(&other.matched);
    }

    /// ONE FRAME, asked `input`, into `out_coordinates`. Allocates nothing.
    pub fn step(
        mover: *Mover,
        stage: *const GenoMotions,
        room: *Room,
        input: CharacterInput,
        taste: Taste,
        out_coordinates: []f32,
    ) void {
        mover.matched.step(&stage.motions, &room.heap, input, taste, frame_seconds);
        const controller: *const motion_matching.Controller = &mover.matched.controller;
        const joint_count: usize = controller.local_rotations.len;
        var turns: [most_joints]Quat = undefined;
        @memcpy(turns[0..joint_count], controller.local_rotations);
        turns[0] = controller.global_rotations[0];
        stage.copier.write(turns[0..joint_count], controller.global_positions[0], out_coordinates);
        out_coordinates[2] += mover.liftOf(stage, room, out_coordinates);
    }

    /// The helping hand that his newest frame took, as a share of his weight, in the robot's world
    /// (`dance.Clip.helps`).
    pub fn help(mover: *const Mover) Vec {
        return rotate(geno.y_up_to_z_up, mover.matched.controller.help);
    }

    /// How far the frame `coordinates` is lifted: as its stretch is, and by what it needs over that.
    ///
    /// PUT ON A BODY, which is where it is, he comes to that as the gap to it closes. The stretch's lift is given in
    /// step with it: while his pose goes down to where the take lies, the lift takes him up by as much. What a frame
    /// needs over that comes and goes no faster than `lift_change_speed`: the hand of a body still falling swings
    /// through the floor, and lifted at once he was thrown up 25 cm. It is let through instead.
    fn liftOf(
        mover: *Mover,
        stage: *const GenoMotions,
        room: *Room,
        coordinates: []const f32,
    ) f32 {
        @memcpy(room.probe.joint_positions, coordinates);
        const needed: f32 = liftNeeded(stage.model, &room.probe);
        const most_change: f32 = lift_change_speed * frame_seconds;
        mover.stretch_lift += clamp(mover.liftOfStretch(stage) - mover.stretch_lift, -most_change, most_change);
        const closed_share: f32 = mover.matched.controller.gapClosedShare();
        const given: f32 = mover.stretch_lift * closed_share;
        const still_sunk: f32 = mover.sunk_at_first * (1 - closed_share);
        const change: f32 = @max(needed - still_sunk - given, 0) - mover.more_lift;
        const has_settled: bool = closed_share == 1 and @abs(change) <= most_change;
        mover.is_settling = mover.is_settling and !has_settled;
        mover.more_lift += if (mover.is_settling) clamp(change, -most_change, most_change) else change;
        return given + mover.more_lift;
    }

    /// The lift of the stretch he plays now, where he is in it; none of a search's finds.
    fn liftOfStretch(mover: *const Mover, stage: *const GenoMotions) f32 {
        const progress: ?motion_matching.StretchProgress =
            mover.matched.controller.stretchProgress(&stage.motions.database);
        return if (progress) |played| stage.liftAt(played.stretch.take, played.frame) else 0;
    }

    /// PUT WHERE A SIMULATED BODY IS (`MatchedCharacter.answerBody`), its joints at `positions` moving at `velocities`,
    /// and asked `input`: `out_now` is the body's own pose, `out_before` where it was a frame earlier at those
    /// velocities - no joint turning faster than `most_carried_turning` - and the frames he steps from here go on from
    /// them.
    pub fn answerBody(
        mover: *Mover,
        stage: *const GenoMotions,
        room: *Room,
        positions: []const f32,
        velocities: []const f32,
        input: CharacterInput,
        out_before: []f32,
        out_now: []f32,
    ) void {
        @memcpy(out_now, positions);
        @memcpy(out_before, positions);
        @memcpy(room.velocities, velocities);
        holdTurning(stage.model, room.velocities);
        rbt.integratePos(stage.model, out_before, room.velocities, -frame_seconds);
        const joint_count: usize = stage.resting_turns.len;
        var turns_now: [most_joints]Quat = undefined;
        var turns_before: [most_joints]Quat = undefined;
        @memcpy(turns_now[0..joint_count], stage.resting_turns);
        @memcpy(turns_before[0..joint_count], stage.resting_turns);
        var place_now: Vec = undefined;
        var place_before: Vec = undefined;
        stage.copier.read(out_now, turns_now[0..joint_count], &place_now);
        stage.copier.read(out_before, turns_before[0..joint_count], &place_before);
        const body: motion_matching.Body = .{
            .now = .{ .root_position = place_now, .local_rotations = turns_now[0..joint_count] },
            .before = .{ .root_position = place_before, .local_rotations = turns_before[0..joint_count] },
            .seconds_between = frame_seconds,
        };
        mover.matched.answerBody(&stage.motions, &room.heap, body, input);
        @memcpy(room.probe.joint_positions, out_now);
        mover.sunk_at_first = @max(liftNeeded(stage.model, &room.probe), 0);
        mover.stretch_lift = mover.liftOfStretch(stage);
        mover.more_lift = 0;
        mover.is_settling = true;
    }

    /// The root's turning and each joint's held to `most_carried_turning`, the axis kept.
    pub fn holdTurning(model: *const rbt.Model, velocities: []f32) void {
        for (0..model.joint_count) |joint| {
            const is_last: bool = joint + 1 == model.joint_count;
            const end: usize = if (is_last) model.dof_count else model.joint_first_dof[joint + 1];
            const first: usize = model.joint_first_dof[joint];
            const is_root: bool = model.joint_type[joint] == .free;
            const turning: []f32 = velocities[if (is_root) first + 3 else first..end];
            var square_sum: f32 = 0;
            for (turning) |speed| {
                square_sum += speed * speed;
            }
            const speed: f32 = @sqrt(square_sum);
            const share: f32 = if (speed > most_carried_turning) most_carried_turning / speed else 1;
            for (turning) |*one| {
                one.* *= share;
            }
        }
    }

    /// Him, as whoever asks him sees him.
    fn seen(mover: *const Mover, stage: *const GenoMotions) Seen {
        return .{
            .forward = mover.matched.forward(&stage.motions),
            .place = mover.matched.controller.anchor_position,
            .doing = mover.matched.doing,
            .way = mover.matched.way,
        };
    }

    /// His root in the robot's world, as his newest frame before its lift.
    fn root(mover: *const Mover) rbt.Pose {
        const controller: *const motion_matching.Controller = &mover.matched.controller;
        return .{
            .pos = rotate(geno.y_up_to_z_up, controller.global_positions[0]),
            .rot = qmul(geno.y_up_to_z_up, controller.global_rotations[0]),
        };
    }

    /// The way the root `root_pose` faces along the ground, its tilt undone: a yaw about up, in radians.
    fn headingOf(stage: *const GenoMotions, root_pose: rbt.Pose) f32 {
        const roles: motion_matching.TakeRoles = stage.motions.database.takes.items[0].roles;
        const in_y_up: Quat = qmul(conjugate(geno.y_up_to_z_up), root_pose.rot);
        const forward: Vec = motion_matching.untiltedForward(in_y_up, roles.hips_forward, roles.hips_up);
        return yawOfDirectionYUpRad(forward);
    }

    /// PULLED A SHARE OF THE WAY TO A BODY, whose root is `body_root` where his own was `own_root`: his place and his
    /// facing move by that share of what lies between the two, his pose and his toes with them.
    fn pullTowards(
        mover: *Mover,
        stage: *const GenoMotions,
        own_root: rbt.Pose,
        body_root: rbt.Pose,
        share: f32,
    ) void {
        const turn: f32 = wrapAngleRad(headingOf(stage, body_root) - headingOf(stage, own_root));
        const to_y_up: Quat = conjugate(geno.y_up_to_z_up);
        const own_place: Vec = rotate(to_y_up, own_root.pos);
        const body_place: Vec = rotate(to_y_up, body_root.pos);
        const controller: *motion_matching.Controller = &mover.matched.controller;
        controller.pullAnchor(.{
            .position = body_place + rotateAboutYUp(controller.anchor_position - own_place, turn),
            .yaw = wrapAngleRad(controller.anchor_yaw + turn),
            .share = share,
            .toes = .go_along,
        });
    }
};

/// THE LAB's CHARACTER: a mover with a room of his own, his newest frame, and where his root was in the frames before.
pub const Character = struct {
    gpa: Allocator,
    stage: *const GenoMotions,
    mover: Mover,
    room: Room,
    coordinates: []f32,
    /// His last roots, the newest at `frame_number % kept_roots`.
    roots: [kept_roots]rbt.Pose,
    frame_number: usize = 0,
    /// How often he was asked to dance, and whether he is: each time he is given another piece of the dances.
    dances_asked: u32 = 0,
    is_asked_to_dance: bool = false,

    /// How many frames back a body may be compared with him.
    pub const kept_roots: usize = 16;

    /// A character standing at the origin.
    pub fn init(gpa: Allocator, stage: *const GenoMotions) !Character {
        var mover: Mover = try .init(gpa, stage, default_settings);
        errdefer mover.deinit(gpa);
        var room: Room = try .init(gpa, stage);
        errdefer room.deinit(gpa);
        const coordinates: []f32 = try gpa.alloc(f32, stage.coordinateCount());
        @memcpy(coordinates, stage.model.reference_joint_positions);
        var character: Character = .{
            .gpa = gpa,
            .stage = stage,
            .mover = mover,
            .room = room,
            .coordinates = coordinates,
            .roots = @splat(mover.root()),
        };
        character.step(.{});
        return character;
    }

    pub fn deinit(character: *Character) void {
        character.mover.deinit(character.gpa);
        character.room.deinit(character.gpa);
        character.gpa.free(character.coordinates);
        character.* = undefined;
    }

    /// One frame, 1/60 s, asked `input`.
    pub fn step(character: *Character, input: CharacterInput) void {
        const was_asked_to_dance: bool = character.is_asked_to_dance;
        character.is_asked_to_dance = input.action == .dance;
        const is_a_new_dance: bool = character.is_asked_to_dance and !was_asked_to_dance;
        character.dances_asked += @intFromBool(is_a_new_dance);
        // Steps of the golden ratio fall evenly among the pieces, however many there are.
        const draws: f32 = 0.618034 * _f32(character.dances_asked);
        const taste: Taste = .anyDance(&character.stage.motions, draws - @floor(draws));
        character.mover.step(character.stage, &character.room, input, taste, character.coordinates);
        character.frame_number += 1;
        character.roots[character.frame_number % kept_roots] = character.mover.root();
    }

    /// Geno's joint coordinates of the newest frame: the root's place and turn, then each joint's; z up, metres.
    pub fn poseInto(character: *const Character, out_coordinates: []f32) void {
        @memcpy(out_coordinates, character.coordinates);
    }

    /// PULLED TOWARDS THE BODY THAT FOLLOWS HIM: `body_root` is its root where it follows his frame of `frames_ago`
    /// before the newest; his place and his facing move by `share` of the gap there was then.
    pub fn pullTowards(
        character: *Character,
        body_root: rbt.Pose,
        frames_ago: u32,
        share: f32,
    ) void {
        const is_kept: bool = frames_ago < kept_roots and frames_ago <= character.frame_number;
        assertf(is_kept, @src(), "pullTowards: {d} frames ago, {d} at most", .{ frames_ago, kept_roots - 1 });
        const own_root: rbt.Pose = character.roots[(character.frame_number - frames_ago) % kept_roots];
        character.mover.pullTowards(character.stage, own_root, body_root, share);
    }
};

// ------------------------------------------------------------------------------------------------------------------
// WHO ASKS, IN TRAINING
// ------------------------------------------------------------------------------------------------------------------

/// How fast a travel is asked, in m/s: a stroll, a walk, a jog, a run - unless he asks for more
/// (`PlayerSettings.most_speed`).
const paces = [_][2]f32{ .{ 0.6, 1.2 }, .{ 1.2, 2.0 }, .{ 2.0, 3.2 }, .{ 3.2, 4.5 } };

/// The last of them: nobody is asked to strafe at it (`PlayerSettings.strafe_share`).
const sprint_pace: usize = paces.len - 1;

/// What a travel asks of the way he goes.
const TravelKind = enum(u32) { straight, turn, turn_back, start, stop };

const travel_kind_count: u32 = @typeInfo(TravelKind).@"enum".field_names.len;

/// THE ROWS: everything that can be asked for, numbered - the travels (each pace, each kind), the ways down, the ways
/// up, the pieces of the dance, in that order.
pub const Rows = struct {
    ways_down: u32,
    ways_up: u32,
    dance_pieces: u32,

    pub const travels: u32 = paces.len * travel_kind_count;

    pub fn of(motions: *const Motions) Rows {
        return .{
            .ways_down = @intCast(motions.ways_down.items.len),
            .ways_up = @intCast(motions.ways_up.items.len),
            .dance_pieces = motions.dance_piece_count,
        };
    }

    pub fn count(rows: Rows) usize {
        return _usize(travels) + rows.ways_down + rows.ways_up + rows.dance_pieces;
    }

    pub fn ofWayDown(way: u32) u32 {
        return travels + way;
    }

    pub fn ofWayUp(rows: Rows, way: u32) u32 {
        return travels + rows.ways_down + way;
    }

    pub fn ofDancePiece(rows: Rows, piece: u32) u32 {
        return travels + rows.ways_down + rows.ways_up + piece;
    }

    /// The four groups a draw is made within, as ranges of rows: the first row, and the one after the last.
    pub fn groups(rows: Rows) [4][2]usize {
        const down: usize = travels;
        const up: usize = down + rows.ways_down;
        const pieces: usize = up + rows.ways_up;
        return .{ .{ 0, down }, .{ down, up }, .{ up, pieces }, .{ pieces, rows.count() } };
    }
};

/// HOW OFTEN EACH ROW IS FALLEN IN, and how much of it is asked for: half of a group's draws even, half as its rows'
/// falls a second are, and none more than `most_share` times its even share. What was seen fades, so that a row
/// learned is asked for less.
pub const RowBook = struct {
    rows: Rows,
    seconds: []f32,
    falls: []f32,
    /// Each row's share of its group's draws.
    weights: []f32,

    const most_share: f32 = 4;
    /// What a round's fold keeps of what was seen before: half of it goes in 100 rounds, three minutes.
    const kept_a_round: f32 = 0.9931;
    /// Every row begins as if it had been met this long, with one fall in it.
    const seconds_at_first: f32 = 30;

    pub fn init(gpa: Allocator, rows: Rows) Allocator.Error!RowBook {
        const seconds: []f32 = try gpa.alloc(f32, rows.count());
        errdefer gpa.free(seconds);
        const falls: []f32 = try gpa.alloc(f32, rows.count());
        errdefer gpa.free(falls);
        const weights: []f32 = try gpa.alloc(f32, rows.count());
        @memset(seconds, 0);
        @memset(falls, 0);
        var book: RowBook = .{ .rows = rows, .seconds = seconds, .falls = falls, .weights = weights };
        book.weigh();
        return book;
    }

    pub fn deinit(book: *RowBook, gpa: Allocator) void {
        gpa.free(book.seconds);
        gpa.free(book.falls);
        gpa.free(book.weights);
        book.* = undefined;
    }

    /// Row `row`'s falls a second.
    pub fn fallRate(book: RowBook, row: usize) f32 {
        return (book.falls[row] + 1) / (book.seconds[row] + seconds_at_first);
    }

    /// WHAT WAS SEEN FADES A ROUND, and every row is weighed again.
    fn fold(book: *RowBook) void {
        for (book.seconds, book.falls) |*seconds, *falls| {
            seconds.* *= kept_a_round;
            falls.* *= kept_a_round;
        }
        book.weigh();
    }

    fn weigh(book: *RowBook) void {
        for (book.rows.groups()) |group| {
            const weights: []f32 = book.weights[group[0]..group[1]];
            var rate_sum: f32 = 0;
            for (group[0]..group[1]) |row| {
                rate_sum += book.fallRate(row);
            }
            const even_share: f32 = 1 / _f32(@max(weights.len, 1));
            for (weights, group[0]..) |*weight, row| {
                weight.* = 0.5 * even_share + 0.5 * book.fallRate(row) / rate_sum;
            }
            holdUnder(weights, @min(most_share * even_share, 1));
        }
    }

    /// WEIGHTS THAT ADD UP TO 1, NONE OVER `most`: what the ones over it lose goes to the others, each by its share,
    /// until none is over. `most` is at least the even share.
    fn holdUnder(weights: []f32, most: f32) void {
        for (weights) |_| {
            var held_sum: f32 = 0;
            var others_sum: f32 = 0;
            var is_any_over: bool = false;
            for (weights) |weight| {
                is_any_over = is_any_over or weight > most;
                if (weight >= most) {
                    held_sum += most;
                } else {
                    others_sum += weight;
                }
            }
            if (!is_any_over) {
                return;
            }
            const grown: f32 = (1 - held_sum) / others_sum;
            for (weights) |*weight| {
                weight.* = if (weight.* >= most) most else weight.* * grown;
            }
        }
    }

    /// The weights of one group's rows, by its place in `Rows.groups`.
    fn weightsOf(book: RowBook, group_index: usize) []const f32 {
        const group: [2]usize = book.rows.groups()[group_index];
        return book.weights[group[0]..group[1]];
    }

    /// One of a group's rows drawn by the weights, counted from the group's first; `draw` from 0 up to 1.
    fn drawn(book: RowBook, group_index: usize, draw: f32) u32 {
        const weights: []const f32 = book.weightsOf(group_index);
        var left: f32 = draw;
        for (weights, 0..) |weight, index| {
            left -= weight;
            if (left < 0) {
                return @intCast(index);
            }
        }
        return @intCast(weights.len - 1);
    }

    /// What his ways up and the dance's pieces are weighed by (`matched_character.Taste`).
    fn taste(book: RowBook, way_down: ?u32, draw: f32) Taste {
        return .{
            .way_down = way_down,
            .ways_up = book.weightsOf(2),
            .dance_pieces = book.weightsOf(3),
            .draw = draw,
        };
    }
};

/// HOW A PLAYER SHARES HIS TIME (4.6), and what he asks for.
pub const PlayerSettings = struct {
    seed: u32 = 1,
    /// Of his errands: how many are to lie down, how many to dance; the others travel.
    floor_share: f32 = 0.095,
    dance_share: f32 = 0.031,
    /// Of the travels at a stroll or a walk, how many are asked to face another way than they go.
    aimed_share: f32 = 0.1,
    /// STRAFES: of the travels that are no sprint, how many ask him to face on where he faces, whatever way he goes.
    /// What turns is the way he goes, and it turns from the way he last went: left, then right, then back, as one plays
    /// with the keys while the camera holds still. The other travels turn from the way he faces.
    strafe_share: f32 = 0,
    /// How far the camera turns from one strafe to the next, in degrees, to either side at most.
    strafe_look_degrees: f32 = 30,
    /// THE FASTEST HE ASKS FOR, in m/s: `paces` are stretched to end there, and begin where they do. A game may walk at
    /// 3.8 and run at 6.2, where the paces end at 4.5: whoever is to play there has to be asked for as much here.
    most_speed: f32 = paces[sprint_pace][1],
    /// How long a travel lasts, in seconds, from the shortest to the longest: the shorter, the more often he is asked
    /// for something else.
    travel_seconds: [2]f32 = .{ 0.5, 3 },
    /// Of the times he asks to stand - a stop, or up from a lie and not off at once - how many are long:
    /// `long_stand_seconds` in place of 3 s at most. WHY: whoever lets go of the stick asks it for as long as he likes.
    /// Asked for 3 s at most in training, alone he stood for one and walked on (Dec 22: 0.11 m/s in the first half
    /// second of a stand from rest, 0.40 in the fourth).
    long_stand_share: f32 = 0,
    /// Fallen, the chance that he asks for the same row again next.
    again_share: f32 = 0.5,
    /// Farther than this from where the world begins, in metres, a travel is turned back towards it.
    field_radius: f32 = 40,
    /// How many frames a chunk of the policy's lasts: he changes his mind only where one begins.
    chunk_frames: u32 = 6,

    /// How fast a travel of the pace `pace` is asked, in m/s, from the slowest to the fastest: `paces`, stretched to
    /// `most_speed`.
    fn speedsOf(settings: PlayerSettings, pace: usize) [2]f32 {
        const slowest: f32 = paces[0][0];
        const stretch: f32 = (settings.most_speed - slowest) / (paces[sprint_pace][1] - slowest);
        var speeds: [2]f32 = paces[pace];
        if (stretch != 1) {
            for (&speeds) |*speed| {
                speed.* = slowest + (speed.* - slowest) * stretch;
            }
        }
        return speeds;
    }

    /// As many frames as `seconds` hold, in whole chunks, one at least.
    fn wholeChunks(settings: PlayerSettings, seconds: f32) u32 {
        const chunk_seconds: f32 = _f32(settings.chunk_frames) * frame_seconds;
        const chunks: u32 = @trunc(@max(@round(seconds / chunk_seconds), 1));
        return chunks * settings.chunk_frames;
    }
};

/// WHO ASKS IN TRAINING. He wants one thing for a while - to travel somehow, to lie, to dance - then draws another;
/// every draw is a function of the seed, the character and how many errands came before.
pub const Player = struct {
    world: u32,
    errand: Errand = .{ .travel = .{} },
    errand_number: u32 = 0,
    row: u32 = 0,
    /// How much of the errand's time has run, in frames - counted only while he does what is asked - and since when he
    /// has had it.
    frames_done: u32 = 0,
    frames_since: u32 = 0,
    /// The row to ask for next, fallen in.
    again: ?u32 = null,
    /// What he asks now.
    input: CharacterInput = .{},

    /// What he wants for a while.
    const Errand = union(enum) {
        travel: Travel,
        lie: Lie,
        dance: struct { frames: u32 = 300 },
    };

    /// To go somewhere: one velocity, then another - the first of no time but for a start and a stop.
    const Travel = struct {
        first_velocity: Vec = splat(0),
        first_frames: u32 = 0,
        velocity: Vec = splat(0),
        frames: u32 = 60,
        aim_direction: ?Vec = null,
    };

    /// To lie down by a way: a moment on his feet at the way's own speed, then down, then still.
    const Lie = struct {
        way: u32,
        side: matched_character.Side,
        approach_velocity: Vec,
        lying_frames: u32,

        const approach_frames: u32 = 60;
    };

    /// The longest he waits for an errand to be done, in frames: 20 s.
    const most_frames: u32 = 1200;

    /// How long a long stand lasts (`PlayerSettings.long_stand_share`): to the length of an episode.
    const long_stand_seconds: [2]f32 = .{ 3, 10 };

    /// The draws an errand is made of, by their place in the counter's index.
    const Draw = enum(u32) {
        kind,
        row,
        speed,
        turn,
        side,
        length,
        first_length,
        aim,
        aim_turn,
        again,
        taste,
        facing,
        stand,
        stand_length,
        strafe,
    };

    fn uniform(player: *const Player, settings: PlayerSettings, draw: Draw) f32 {
        const counter: u32 = player.errand_number;
        return rbt.drawUniform(settings.seed, player.world, counter, .start_clip, @backingInt(draw));
    }

    fn between(
        player: *const Player,
        settings: PlayerSettings,
        draw: Draw,
        range: [2]f32,
    ) f32 {
        return range[0] + (range[1] - range[0]) * player.uniform(settings, draw);
    }

    /// WHAT HE ASKS FROM HERE, at a frame where a chunk of the policy's may begin: the errand he has goes on, or
    /// another is drawn. `seen` is him as his last frame left him.
    ///
    /// To lie or to dance he asks for no way to face, as whoever plays does. Until Dec 23 he asked for the way the
    /// motion faced, anew every chunk: a wish that never held still, and that told the policy how far its body had
    /// turned from the motion's - what nobody tells it at play.
    fn think(
        player: *Player,
        stage: *const GenoMotions,
        settings: PlayerSettings,
        book: RowBook,
        seen: Seen,
    ) void {
        if (player.isDone()) {
            player.drawErrand(stage, settings, book, seen);
        }
        player.input = switch (player.errand) {
            .travel => |travel| .{
                .velocity = if (player.frames_done < travel.first_frames) travel.first_velocity else travel.velocity,
                .aim_direction = travel.aim_direction,
            },
            .lie => |lie| input: {
                const comes_to_it: bool = player.frames_since < Lie.approach_frames;
                break :input .{
                    .velocity = if (comes_to_it) lie.approach_velocity else splat(0),
                    .action = if (comes_to_it) .move else lie.side.action(),
                };
            },
            .dance => .{ .action = .dance },
        };
    }

    fn isDone(player: *const Player) bool {
        const is_overdue: bool = player.frames_since >= most_frames;
        const frames: u32 = switch (player.errand) {
            .travel => |travel| travel.first_frames + travel.frames,
            .lie => |lie| lie.lying_frames,
            .dance => |asked| asked.frames,
        };
        return player.frames_done >= frames or is_overdue;
    }

    /// A frame gone by, `doing` what he was doing in it.
    fn count(player: *Player, doing: Doing) void {
        const does_what_is_asked: bool = switch (player.errand) {
            .travel => doing == .travelling,
            .lie => doing == .lying,
            .dance => doing == .dancing,
        };
        player.frames_done += @intFromBool(does_what_is_asked);
        player.frames_since += 1;
    }

    /// Which row the frame just played belongs to: what he was doing, by which way, or the travel that was asked. None
    /// where he lay, got up or danced by no way of the takes'.
    fn rowOf(player: *const Player, rows: Rows, seen: Seen) ?u32 {
        return switch (seen.doing) {
            .travelling => player.row,
            .going_down, .lying => if (seen.way) |way| Rows.ofWayDown(way) else null,
            .getting_up => if (seen.way) |way| rows.ofWayUp(way) else null,
            .dancing => if (seen.way) |way| rows.ofDancePiece(way) else null,
        };
    }

    fn drawErrand(
        player: *Player,
        stage: *const GenoMotions,
        settings: PlayerSettings,
        book: RowBook,
        seen: Seen,
    ) void {
        const lay: bool = player.errand == .lie;
        player.errand_number +%= 1;
        player.frames_done = 0;
        player.frames_since = 0;
        if (lay) {
            // What he fell in is asked for once he is up again.
            player.riseErrand(settings, seen);
            return;
        }
        if (player.again) |row| {
            player.again = null;
            player.errandOfRow(stage, settings, book, seen, row);
            return;
        }
        const kind: f32 = player.uniform(settings, .kind);
        const row_draw: f32 = player.uniform(settings, .row);
        const rows: Rows = book.rows;
        const lies: bool = kind < settings.floor_share and rows.ways_down > 0;
        const dances: bool = kind >= 1 - settings.dance_share and rows.dance_pieces > 0;
        const row: u32 = if (lies)
            Rows.ofWayDown(book.drawn(1, row_draw))
        else if (dances)
            rows.ofDancePiece(book.drawn(3, row_draw))
        else
            book.drawn(0, row_draw);
        player.errandOfRow(stage, settings, book, seen, row);
    }

    /// The errand that asks for row `row`. A way up cannot be asked for by itself: he is asked to lie on its side.
    fn errandOfRow(
        player: *Player,
        stage: *const GenoMotions,
        settings: PlayerSettings,
        book: RowBook,
        seen: Seen,
        row: u32,
    ) void {
        const groups: [4][2]usize = book.rows.groups();
        const motions: *const Motions = &stage.motions;
        if (row < groups[0][1]) {
            player.travelErrand(settings, seen, row);
        } else if (row < groups[1][1]) {
            player.lieErrand(stage, settings, seen, row - _u32(groups[1][0]));
        } else if (row < groups[2][1]) {
            const side: matched_character.Side = motions.ways_up.items[row - groups[2][0]].side;
            const way_down: ?usize = for (motions.ways_down.items, 0..) |way, index| {
                if (way.side == side) {
                    break index;
                }
            } else null;
            const way: usize = way_down orelse book.drawn(1, player.uniform(settings, .row));
            player.lieErrand(stage, settings, seen, _u32(way));
        } else {
            player.row = row;
            const seconds: f32 = player.between(settings, .length, .{ 5, 15 });
            player.errand = .{ .dance = .{ .frames = settings.wholeChunks(seconds) } };
        }
    }

    /// TRAVEL ROW `row`: its pace and its kind, the way turned from where he faces now.
    fn travelErrand(
        player: *Player,
        settings: PlayerSettings,
        seen: Seen,
        row: u32,
    ) void {
        const pace: usize = row / travel_kind_count;
        const kind: TravelKind = @fromBackingInt(row % travel_kind_count);
        const speed: f32 = player.between(settings, .speed, settings.speedsOf(pace));
        const turns_left: bool = player.uniform(settings, .side) < 0.5;
        const turned_degrees: f32 = switch (kind) {
            .straight, .stop => player.between(settings, .turn, .{ 0, 10 }),
            .turn => player.between(settings, .turn, .{ 20, 90 }),
            .turn_back => player.between(settings, .turn, .{ 120, 180 }),
            .start => player.between(settings, .turn, .{ 0, 120 }),
        };
        const turn_rad: f32 = radFromDeg(if (turns_left) turned_degrees else -turned_degrees);
        const strafes: bool = pace != sprint_pace and player.uniform(settings, .strafe) < settings.strafe_share;
        const last_speed: f32 = length3(player.input.velocity);
        const was_going: bool = last_speed > 0.1;
        const last_way: Vec = if (was_going) player.input.velocity / splat(last_speed) else seen.forward;
        const turned_from: Vec = if (strafes) last_way else seen.forward;
        const place: Vec = seen.place;
        const from_the_middle: Vec = vec(place[0], 0, place[2]);
        const distance: f32 = length3(from_the_middle);
        const is_far: bool = distance > settings.field_radius;
        const ahead: Vec = if (is_far)
            rotateAboutYUp(-from_the_middle / splat(distance), 0.3 * turn_rad)
        else
            rotateAboutYUp(turned_from, turn_rad);
        const velocity: Vec = ahead * splat(speed);
        const first_seconds: f32 = player.between(settings, .first_length, .{ 0.6, 1.6 });
        const first_frames: u32 = settings.wholeChunks(first_seconds);
        const seconds: f32 = player.between(settings, .length, settings.travel_seconds);
        var travel: Travel = .{ .velocity = velocity, .frames = settings.wholeChunks(seconds) };
        switch (kind) {
            .straight, .turn, .turn_back => {},
            .start => travel.first_frames = first_frames,
            .stop => {
                travel.first_velocity = velocity;
                travel.first_frames = first_frames;
                travel.velocity = splat(0);
                travel.frames = player.standFrames(settings, travel.frames);
            },
        }
        const is_slow: bool = pace < 2;
        const is_aimed: bool = is_slow and player.uniform(settings, .aim) < settings.aimed_share;
        if (strafes) {
            const looked: Vec = player.input.aim_direction orelse seen.forward;
            const most_degrees: f32 = settings.strafe_look_degrees;
            const look_degrees: f32 = player.between(settings, .aim_turn, .{ -most_degrees, most_degrees });
            travel.aim_direction = rotateAboutYUp(looked, radFromDeg(look_degrees));
        } else if (is_aimed) {
            const aim_degrees: f32 = player.between(settings, .aim_turn, .{ -180, 180 });
            travel.aim_direction = rotateAboutYUp(ahead, radFromDeg(aim_degrees));
        }
        player.row = row;
        player.errand = .{ .travel = travel };
    }

    fn lieErrand(
        player: *Player,
        stage: *const GenoMotions,
        settings: PlayerSettings,
        seen: Seen,
        way: u32,
    ) void {
        const way_down: matched_character.WayDown = stage.motions.ways_down.items[way];
        const forward: Vec = seen.forward;
        const seconds: f32 = player.between(settings, .length, .{ 1, 5 });
        player.row = Rows.ofWayDown(way);
        player.errand = .{ .lie = .{
            .way = way,
            .side = way_down.side,
            .approach_velocity = forward * splat(way_down.entry_speed),
            .lying_frames = settings.wholeChunks(seconds),
        } };
    }

    /// AFTER A LIE: up, half the time to stand, half the time off at once at a jog or a run. Its row is a start's.
    fn riseErrand(player: *Player, settings: PlayerSettings, seen: Seen) void {
        const runs: bool = player.uniform(settings, .kind) < 0.5;
        const speed: f32 = if (runs) player.between(settings, .speed, .{ 1.5, 3.5 }) else 0;
        const turn_degrees: f32 = player.between(settings, .turn, .{ -60, 60 });
        const forward: Vec = seen.forward;
        const seconds: f32 = player.between(settings, .length, .{ 0.5, 2 });
        const pace: u32 = if (speed < paces[1][1]) 1 else 2;
        const frames: u32 = settings.wholeChunks(seconds);
        player.row = pace * travel_kind_count + @backingInt(TravelKind.start);
        player.errand = .{ .travel = .{
            .velocity = rotateAboutYUp(forward, radFromDeg(turn_degrees)) * splat(speed),
            .frames = if (runs) frames else player.standFrames(settings, frames),
        } };
    }

    /// HOW LONG HE ASKS TO STAND: `frames`, or, for a share of the stands (`PlayerSettings.long_stand_share`), long.
    fn standFrames(player: *const Player, settings: PlayerSettings, frames: u32) u32 {
        const is_long: bool = player.uniform(settings, .stand) < settings.long_stand_share;
        if (!is_long) {
            return frames;
        }
        return settings.wholeChunks(player.between(settings, .stand_length, long_stand_seconds));
    }

    /// The way down he has in mind, and what the ways up and the dance's pieces are drawn by.
    fn taste(player: *const Player, settings: PlayerSettings, book: RowBook) Taste {
        const way_down: ?u32 = switch (player.errand) {
            .lie => |lie| lie.way,
            .travel, .dance => null,
        };
        return book.taste(way_down, player.uniform(settings, .taste));
    }
};

// ------------------------------------------------------------------------------------------------------------------
// THE STREAM: a slot for each character of a fleet
// ------------------------------------------------------------------------------------------------------------------

/// THE SHAPE OF A SLOT. Frame 0 is the one before the present, which the present's speeds are read from; frame 1 is the
/// present, where a round begins; then the round's own frames, and those its last sites look ahead at.
pub const SlotShape = struct {
    round_frames: u32 = 66,
    ahead_frames: u32 = 8,

    /// Where a round begins.
    pub const present: u32 = 1;

    /// How many of a slot's last frames are the next round's first.
    pub fn keptFrames(shape: SlotShape) u32 {
        return present + 1 + shape.ahead_frames;
    }

    pub fn frameCount(shape: SlotShape) u32 {
        return shape.keptFrames() + shape.round_frames;
    }
};

/// WHETHER A MAN ON HIS FEET GOES DOWN UNASKED, a decision after another, by the judge's rule (`robot_course`). The
/// references lost do not say it: where a motion begins again on the body of a man who is falling
/// (`Stream.Options.answers_followers`), it goes down with him, and nothing is lost.
const Footing = struct {
    /// He has been up since he last went down, or since his episode began.
    is_watched: bool = false,
    /// So long yet he may be down: he was asked to lie until now.
    may_lie_seconds: f32 = 0,
    /// He was pushed in the last `pushed_seconds`.
    is_pushed: bool = false,

    const pushed_seconds: f32 = 3;

    fn isOnHisFeet(footing: Footing) bool {
        return footing.is_watched and footing.may_lie_seconds == 0;
    }

    /// A decision of `seconds` that ended with his head at `height`, a share of a stander's: did he go down in it.
    fn see(footing: *Footing, height: f32, lies: bool, seconds: f32) bool {
        footing.may_lie_seconds = if (lies) rise_seconds else @max(footing.may_lie_seconds - seconds, 0);
        footing.is_watched = footing.is_watched or height > up_share;
        const goes_down: bool = footing.isOnHisFeet() and height < down_share;
        if (goes_down) {
            footing.is_watched = false;
        }
        return goes_down;
    }

    /// His episode is over: whether he was on his feet to its end. The next one's body is another.
    fn end(footing: *Footing) bool {
        const was_on_his_feet: bool = footing.isOnHisFeet();
        footing.* = .{};
        return was_on_his_feet;
    }
};

/// HOW MANY GO DOWN IN A ROUND, unasked and unpushed, as a share of those on the flat floor and of those on the land.
pub const GoingDown = struct {
    on_the_floor: f32 = 0,
    on_the_land: f32 = 0,
};

/// HOW STEEP THE LAND BECOMES UNDER THE CHARACTERS, a share of the field's own steps: one for all of them, for one
/// policy walks them all (`Stream.growSteps`). ITS MEASURE IS THOSE ON THE FLAT FLOOR, beside them in the same rounds:
/// while the others go down hardly more often, the steps grow, and else they shrink. A bar in falls a minute would be
/// another one for every run: with nothing rehearsed he goes down thirty times a minute, after a night three times.
pub const Growth = struct {
    /// Where it begins: 0 for who has never climbed.
    begins: f32 = 0,
    /// What a round adds or takes away. 0: it stays where it begins.
    by: f32 = 0.002,
    /// How many times as often as on the flat floor they may go down while it grows.
    falls_more: f32 = 2,
    /// Over about how many rounds both are counted.
    rounds_counted: f32 = 50,
    /// Of the characters, how many stay on a flat floor for good, and under how many the land is as steep as this says;
    /// under the others evenly spread between the two.
    flat_share: f32 = 0.25,
    whole_share: f32 = 0.25,

    /// Going down in one round of a hundred is seldom, whatever those on the flat floor do.
    const seldom: f32 = 0.01;

    /// How much of it is under `character`, one of `count`: from none to all.
    fn partFor(growth: Growth, character: usize, count: usize) f32 {
        // It goes round every twenty characters: those another leader leads have the same spread as the others.
        const place: f32 = _f32((character * 7) % 20) / 19;
        const is_on_the_flat: bool = place < growth.flat_share or count == 1;
        const share_between: f32 = 1 - growth.flat_share - growth.whole_share;
        return if (is_on_the_flat) 0 else clamp((place - growth.flat_share) / share_between, 0, 1);
    }

    /// The next round's, after one of `steepness`.
    fn next(growth: Growth, steepness: f32, going_down: GoingDown) f32 {
        const may_go_down: f32 = growth.falls_more * @max(going_down.on_the_floor, seldom);
        const keeps_his_feet: bool = going_down.on_the_land <= may_go_down;
        return clamp(steepness + (if (keeps_his_feet) growth.by else -growth.by), 0, 1);
    }

    /// `so_far` with one round more, in which those of `went_down` went down: the rounds before it fade over about
    /// `rounds_counted`. Whom the force of `help` takes along is not counted, for he hardly ever goes down.
    fn withRound(
        growth: Growth,
        so_far: GoingDown,
        went_down: []const bool,
        help: track.Help,
    ) GoingDown {
        var of_the_floor: [2]f32 = .{ 0, 0 };
        var of_the_land: [2]f32 = .{ 0, 0 };
        for (went_down, 0..) |goes_down, character| {
            if (help.of(character).holds()) {
                continue;
            }
            const is_on_the_floor: bool = growth.partFor(character, went_down.len) == 0;
            const of_his: *[2]f32 = if (is_on_the_floor) &of_the_floor else &of_the_land;
            of_his[0] += _f32(@intFromBool(goes_down));
            of_his[1] += 1;
        }
        const newest: f32 = 1 / growth.rounds_counted;
        return .{
            .on_the_floor = lerp(so_far.on_the_floor, of_the_floor[0] / @max(of_the_floor[1], 1), newest),
            .on_the_land = lerp(so_far.on_the_land, of_the_land[0] / @max(of_the_land[1], 1), newest),
        };
    }
};

/// WHAT BECAME OF THOSE ON THEIR FEET (`Footing`), in so many seconds of it: how many went down, and how many lost
/// their reference first, their episode ended there.
pub const FallCount = struct {
    went_down: u32 = 0,
    lost: u32 = 0,
    seconds: f32 = 0,
};

/// THE STREAM (this file's head).
pub const Stream = struct {
    gpa: Allocator,
    stage: *const GenoMotions,
    options: Options,
    movers: []Mover,
    players: []Player,
    /// One a thread.
    rooms: []Room,
    /// A slot a character: its frames as a clip, what was asked at each, and the row each belongs to, if to one.
    clips: []dance.Clip,
    inputs: [][]CharacterInput,
    rows: [][]?u16,
    /// THE SLOTS AS THE FLEET FOLLOWS THEM: `clips` themselves on a flat floor; on the land (`Options.on_land`), clips
    /// of their own, each laid on the land under its character.
    followed: []dance.Clip,
    /// On the land, how high each character's motion is laid, and each one's body as his leader is given it, down on
    /// the flat floor: its coordinates, then its velocities. Else none.
    climbers: []Climber,
    bodies_taken_down: []f32,
    /// Who went down in the round just run, unasked and unpushed (`Growth`).
    went_down: []bool,
    book: RowBook,
    /// How many rounds have been played.
    round_number: u32 = 0,
    /// What `turnOver` works with: the body each character's round began on, if on one - the fleet's own numbers, and
    /// so that body until the fleet steps -; whether he was told the input alone in the round just run; and a pose to
    /// begin an episode on.
    bodies: []?BodyState,
    was_told_nothing: []bool,
    start_pose: []f32,
    turned: TurnCounts = .{},
    /// Whether a learner's round has been played on the slots (`beginRound`); and, on the land, whether each character
    /// has his own place on it (`growSteps`).
    has_begun: bool = false,
    is_on_its_land: bool = false,
    /// On the land: how steep it is now, and how many go down on it and on the flat floor (`Growth`).
    steepness: f32 = 0,
    going_down: GoingDown = .{},
    /// Each character watched for a fall (`watchFalls`), and how high a stander's head is (`standingHeadHeight`).
    footings: []Footing,
    standing_height: f32 = 0,

    /// EPISODES BEGUN ON BODIES THAT NO TAKE HOLDS (`turnOver`): fallen limp, or as another episode left one.
    pub const BodyStarts = struct {
        /// Of the episodes, how many. 0: none.
        share: f32 = 0.2,
        /// Of those, how many on a body that an episode left; the others on a limp fall's.
        left_share: f32 = 0.5,
        /// None begins while this share of the characters is in such an episode.
        most_at_once: f32 = 0.25,
    };

    /// What the turns did, counted since the counts were last taken (`takeCounts`).
    pub const TurnCounts = struct {
        turns: u32 = 0,
        /// Characters whose motion was begun again on their body as a round began, and those who strayed in the middle
        /// of one (`answerStrayed`); and episodes begun on bodies that no take holds.
        answered: u32 = 0,
        answered_midway: u32 = 0,
        begun_on_bodies: u32 = 0,
        /// References lost; and how many of them another leader's (`OtherLeader`).
        lost: u32 = 0,
        lost_by_other: u32 = 0,
        /// THE FALLS (`watchFalls`): behind motion matching, behind another leader; and, whoever leads, in the seconds
        /// after a push - in the minutes a judge counts, nobody is pushed.
        behind_matching: FallCount = .{},
        behind_other: FallCount = .{},
        after_a_push: FallCount = .{},

        /// The falls in one line.
        pub fn writeFallCounts(counts: TurnCounts, writer: *Io.Writer) Io.Writer.Error!void {
            const names = [3][]const u8{ "behind motion matching", "behind the imaginer", "just after a push" };
            const by_name = [3]FallCount{ counts.behind_matching, counts.behind_other, counts.after_a_push };
            for (names, by_name, 0..) |name, count, place| {
                const minutes: f32 = count.seconds / 60;
                const divisor: f32 = @max(minutes, 1.0 / 60.0);
                try writer.print("{s}{s} {d:.2} go down and {d:.2} lose their reference a minute, in {d:.0} min", .{
                    if (place == 0) "" else "; ",
                    name,
                    _f32(count.went_down) / divisor,
                    _f32(count.lost) / divisor,
                    minutes,
                });
            }
        }
    };

    /// WHO PLAYS SOME OF A STREAM's SLOTS IN MOTION MATCHING'S PLACE: those of its first `characters`. He is
    /// `robot_imaginer.Leaders`, whose file reads this one: this one cannot name him. At every round `playFn` writes
    /// their slots, as `playSlot` does the others' - on from each one's last frames (`keepLastFrames`), or, where
    /// `bodies` holds one for him, from his body - asks their players (`askedAt`) and counts what is played
    /// (`countFrame`).
    pub const OtherLeader = struct {
        characters: usize,
        context: *anyopaque,
        playFn: *const fn (
            context: *anyopaque,
            stream: *Stream,
            bodies: []const ?BodyState,
        ) void,
    };

    pub const Options = struct {
        characters: usize = 256,
        shape: SlotShape = .{},
        player: PlayerSettings = .{},
        body_starts: BodyStarts = .{},
        answers_followers: bool = false,
        /// Begun again from him, too, whose pose is farther than this from his slot's motion as a round ends, as far as
        /// it is measured at play (`Together.begins_again_apart_metres`). Never, where it is infinite; else the fleet
        /// measures it (`track.Fleet.Options.measures_quality`).
        answers_apart_metres: f32 = inf(f32),
        /// Who leads its first characters, if not motion matching; his for as long as the stream lives.
        other_leader: ?OtherLeader = null,
        /// Its fleet walks on the land (`track.Task.ground`), which grows steeper under each of them.
        on_land: bool = false,
        growth: Growth = .{},
        character: matched_character.Settings = default_settings,
        /// How many threads step the movers, and on what: without an `Io`, the caller's own.
        threads: usize = 1,
        io: ?Io = null,
    };

    /// A stream whose every slot is played: each character set going from a travel frame of his own, and played for
    /// `warm_up_rounds` first, so that they are not all at the same thing.
    pub fn init(gpa: Allocator, stage: *const GenoMotions, options: Options) !*Stream {
        const stream: *Stream = try gpa.create(Stream);
        errdefer gpa.destroy(stream);
        const count: usize = options.characters;
        const frame_count: usize = options.shape.frameCount();
        const coordinate_count: usize = stage.coordinateCount();
        stream.* = .{
            .gpa = gpa,
            .stage = stage,
            .options = options,
            .movers = try gpa.alloc(Mover, count),
            .players = try gpa.alloc(Player, count),
            .rooms = try gpa.alloc(Room, @max(options.threads, 1)),
            .clips = try gpa.alloc(dance.Clip, count),
            .inputs = try gpa.alloc([]CharacterInput, count),
            .rows = try gpa.alloc([]?u16, count),
            .followed = undefined,
            .climbers = try gpa.alloc(Climber, if (options.on_land) count else 0),
            .bodies_taken_down = try gpa.alloc(f32, if (options.on_land) count * stage.bodyNumbers() else 0),
            .went_down = try gpa.alloc(bool, count),
            .book = try RowBook.init(gpa, .of(&stage.motions)),
            .bodies = try gpa.alloc(?BodyState, count),
            .was_told_nothing = try gpa.alloc(bool, count),
            .start_pose = try gpa.alloc(f32, coordinate_count),
            .footings = try gpa.alloc(Footing, count),
        };
        @memset(stream.bodies, null);
        @memset(stream.was_told_nothing, false);
        @memset(stream.footings, .{});
        @memset(stream.climbers, .{});
        @memset(stream.went_down, false);
        for (stream.rooms) |*room| {
            room.* = try Room.init(gpa, stage);
        }
        for (0..count) |character| {
            stream.movers[character] = try Mover.init(gpa, stage, options.character);
            stream.players[character] = .{ .world = @intCast(character) };
            stream.clips[character] = try emptyClip(gpa, frame_count, coordinate_count);
            stream.inputs[character] = try gpa.alloc(CharacterInput, frame_count);
            stream.rows[character] = try gpa.alloc(?u16, frame_count);
            stream.setGoing(character);
        }
        stream.followed = if (options.on_land) try gpa.alloc(dance.Clip, count) else stream.clips;
        if (options.on_land) {
            for (stream.followed, stream.clips) |*clip, made| {
                clip.* = try emptyClip(gpa, frame_count, coordinate_count);
                @memcpy(clip.targets, made.targets);
            }
        }
        for (0..warm_up_rounds) |_| {
            stream.playRound(&.{});
        }
        return stream;
    }

    /// Four seconds and a half.
    const warm_up_rounds: usize = 4;

    pub fn deinit(stream: *Stream) void {
        const gpa: Allocator = stream.gpa;
        if (stream.options.on_land) {
            for (stream.followed) |*clip| {
                clip.deinit();
            }
            gpa.free(stream.followed);
        }
        gpa.free(stream.climbers);
        gpa.free(stream.bodies_taken_down);
        gpa.free(stream.went_down);
        for (stream.movers, stream.clips, stream.inputs, stream.rows) |*mover, *clip, inputs, rows| {
            mover.deinit(gpa);
            clip.deinit();
            gpa.free(inputs);
            gpa.free(rows);
        }
        for (stream.rooms) |*room| {
            room.deinit(gpa);
        }
        gpa.free(stream.movers);
        gpa.free(stream.players);
        gpa.free(stream.rooms);
        gpa.free(stream.clips);
        gpa.free(stream.inputs);
        gpa.free(stream.rows);
        gpa.free(stream.bodies);
        gpa.free(stream.was_told_nothing);
        gpa.free(stream.start_pose);
        gpa.free(stream.footings);
        stream.book.deinit(gpa);
        gpa.destroy(stream);
    }

    /// Character `character` put at a travel frame of his own, near where the world begins, and his whole slot played.
    fn setGoing(stream: *Stream, character: usize) void {
        const stage: *const GenoMotions = stream.stage;
        const database: *const motion_matching.Database = &stage.motions.database;
        const seed: u32 = stream.options.player.seed;
        const frames: []const motion_matching.TakeFrame = database.searchTable(0).frames;
        const world: u32 = @intCast(character);
        const draw: f32 = rbt.drawUniform(seed, world, 0, .start_frame, 0);
        const drawn_index: usize = @trunc(draw * _f32(frames.len));
        const drawn: usize = @min(drawn_index, frames.len - 1);
        const mover: *Mover = &stream.movers[character];
        const controller: *motion_matching.Controller = &mover.matched.controller;
        controller.startAt(database, frames[drawn].take, frames[drawn].frame);
        controller.pullAnchor(.{
            .position = splat(0),
            .yaw = tau * rbt.drawUniform(seed, world, 0, .start_frame, 1),
            .share = 1,
            .toes = .go_along,
        });
        const asked_frames: usize = 0;
        for (0..stream.options.shape.frameCount()) |frame| {
            stream.playFrame(&stream.rooms[0], character, frame, asked_frames);
        }
    }

    /// How many of its characters, its first, motion matching does not lead.
    pub fn otherLedCount(stream: *const Stream) usize {
        return if (stream.options.other_leader) |leader| leader.characters else 0;
    }

    /// The clips, as a fleet takes them: one pointer a slot, in the characters' order.
    pub fn clipPointers(stream: *const Stream, gpa: Allocator) Allocator.Error![]*const dance.Clip {
        const pointers: []*const dance.Clip = try gpa.alloc(*const dance.Clip, stream.followed.len);
        for (pointers, stream.followed) |*pointer, *clip| {
            pointer.* = clip;
        }
        return pointers;
    }

    /// THE NEXT ROUND PLAYED, between two of the learner's: each slot's last frames made its first, and the rest played
    /// - on from there, or, where `bodies` holds one for the character, from it. `bodies` holds one for every
    /// character, or is empty: none. Nobody follows him, and he goes over a flat floor.
    pub fn playRound(stream: *Stream, bodies: []const ?BodyState) void {
        stream.playRoundUnder(null, bodies);
    }

    /// The same, under the characters of `fleet`, on whose land the slots are laid.
    fn playRoundUnder(
        stream: *Stream,
        fleet: ?*const track.Fleet,
        bodies: []const ?BodyState,
    ) void {
        stream.playSlots(bodies, &.{});
        stream.layOnTheLand(fleet, bodies, &.{});
        stream.countMet();
        stream.round_number += 1;
    }

    /// EVERY CHARACTER's SLOT PLAYED, on the stream's threads: the next round (`playSlot`), without `moments`; with
    /// them, the rest of this one for those who have a body, each from his own moment, a frame of his slot.
    fn playSlots(
        stream: *Stream,
        bodies: []const ?BodyState,
        moments: []const u32,
    ) void {
        if (stream.options.other_leader) |leader| {
            assertf(moments.len == 0, @src(), "another leader answers nobody in the middle of a round", .{});
            leader.playFn(leader.context, stream, bodies);
        }
        var queue: track.CharacterQueue = .{ .count = stream.clips.len - stream.otherLedCount() };
        const io: Io = stream.options.io orelse {
            stream.playFromQueue(&queue, &stream.rooms[0], bodies, moments);
            return;
        };
        var group: Io.Group = .init;
        for (stream.rooms) |*room| {
            group.async(io, playFromQueue, .{ stream, &queue, room, bodies, moments });
        }
        group.await(io) catch |err| {
            assertUnreachable(@src(), "the stream's tasks were canceled: {s}", .{@errorName(err)});
        };
    }

    fn playFromQueue(
        stream: *Stream,
        queue: *track.CharacterQueue,
        room: *Room,
        bodies: []const ?BodyState,
        moments: []const u32,
    ) void {
        const first: usize = stream.otherLedCount();
        while (queue.take()) |taken| {
            for (first + taken.first..first + taken.end) |character| {
                const body: ?BodyState = if (bodies.len > 0) bodies[character] else null;
                if (moments.len == 0) {
                    stream.playSlot(room, character, body);
                } else if (body) |strayed| {
                    const asked_frames: usize = stream.options.shape.frameCount();
                    stream.playFromBody(room, character, moments[character], strayed, asked_frames);
                }
            }
        }
    }

    fn playSlot(stream: *Stream, room: *Room, character: usize, body: ?BodyState) void {
        const shape: SlotShape = stream.options.shape;
        const kept: usize = shape.keptFrames();
        stream.keepLastFrames(character);
        if (body) |state| {
            stream.playFromBody(room, character, SlotShape.present, state, kept);
            return;
        }
        for (kept..shape.frameCount()) |frame| {
            stream.playFrame(room, character, frame, kept);
        }
    }

    /// WHAT HAS JUST BEEN PLAYED LAID ON THE LAND, for the fleet to follow (`followed`): every slot's new frames; or,
    /// with `moments`, the rest of the slots of those who have a body, each from his own. `fleet` says where on the
    /// land each of them walks; none, and it is a flat floor.
    fn layOnTheLand(
        stream: *Stream,
        fleet: ?*const track.Fleet,
        bodies: []const ?BodyState,
        moments: []const u32,
    ) void {
        if (!stream.options.on_land) {
            return;
        }
        var queue: track.CharacterQueue = .{ .count = stream.clips.len };
        const io: Io = stream.options.io orelse {
            stream.layFromQueue(&queue, fleet, bodies, moments);
            return;
        };
        var group: Io.Group = .init;
        for (0..@max(stream.options.threads, 1)) |_| {
            group.async(io, layFromQueue, .{ stream, &queue, fleet, bodies, moments });
        }
        group.await(io) catch |err| {
            assertUnreachable(@src(), "the stream's tasks were canceled: {s}", .{@errorName(err)});
        };
    }

    fn layFromQueue(
        stream: *Stream,
        queue: *track.CharacterQueue,
        fleet: ?*const track.Fleet,
        bodies: []const ?BodyState,
        moments: []const u32,
    ) void {
        const is_a_new_round: bool = moments.len == 0;
        while (queue.take()) |taken| {
            for (taken.first..taken.end) |character| {
                const goes_on_from_a_body: bool = bodies.len > 0 and bodies[character] != null;
                if (is_a_new_round) {
                    stream.keepLastPoses(&stream.followed[character]);
                    stream.laySlot(fleet, character, if (goes_on_from_a_body) SlotShape.present else null);
                } else if (goes_on_from_a_body) {
                    stream.laySlot(fleet, character, moments[character]);
                }
            }
        }
    }

    /// CHARACTER `character`'s SLOT LAID, to its end: from frame `on_body`, where he was put on a body, and the one
    /// before it; or on from the round before.
    fn laySlot(
        stream: *Stream,
        fleet: ?*const track.Fleet,
        character: usize,
        on_body: ?usize,
    ) void {
        const figure: robot_climb.Figure = stream.stage.figure();
        const ground: ?robot_ground.Ground = if (fleet) |its| its.groundOf(character) else null;
        const climber: *Climber = &stream.climbers[character];
        const made: dance.Clip = stream.clips[character];
        const laid: dance.Clip = stream.followed[character];
        const width: usize = laid.nq;
        var next: usize = stream.options.shape.keptFrames();
        if (on_body) |now| {
            for ([2]usize{ now - 1, now }) |frame| {
                climber.layAsHeIs(figure, made.pose(frame), laid.targets[frame * width ..][0..width]);
            }
            next = now + 1;
        }
        for (next..made.frame_count) |frame| {
            const out_pose: []f32 = laid.targets[frame * width ..][0..width];
            climber.lay(figure, ground, frame_seconds, made.pose(frame), out_pose);
            laid.helps[frame] = made.helps[frame];
        }
    }

    /// CHARACTER `character`'s SIMULATED BODY, AS HIS LEADER GOES ON FROM IT: the body itself, or, where it stands on
    /// the land, that body taken down onto the flat floor (`Climber.takeDown`).
    fn bodyForHisLeader(
        stream: *Stream,
        fleet: *const track.Fleet,
        character: usize,
    ) BodyState {
        const data: *const rbt.Data = &fleet.data[character];
        const body: BodyState = .{ .positions = data.joint_positions, .velocities = data.joint_velocities };
        const ground: robot_ground.Ground = fleet.groundOf(character) orelse return body;
        const stage: *const GenoMotions = stream.stage;
        const numbers: usize = stage.bodyNumbers();
        const its: []f32 = stream.bodies_taken_down[character * numbers ..][0..numbers];
        const positions: []f32 = its[0..stage.coordinateCount()];
        const velocities: []f32 = its[stage.coordinateCount()..];
        stream.climbers[character].takeDown(stage.figure(), ground, frame_seconds, body, positions, velocities);
        return .{ .positions = positions, .velocities = velocities };
    }

    /// THE STEPS GROW OR SHRINK after a round (`Growth`): the land under each character stays where it is, and what is
    /// around it rises or falls. After their first round, which is played on a flat floor, each is given his own place
    /// on the land (`placeToBegin`). Under whom a force takes along (`Recipe.taken_along`) they are whole from the
    /// start, as in the game that has such a force.
    fn growSteps(stream: *Stream, fleet: *const track.Fleet) void {
        const field: robot_ground.Field = fleet.options.task.ground orelse return;
        const growth: Growth = stream.options.growth;
        const count: usize = stream.went_down.len;
        const help: track.Help = fleet.options.task.help;
        const begins: bool = !stream.is_on_its_land;
        stream.is_on_its_land = true;
        if (begins) {
            stream.steepness = growth.begins;
        } else {
            stream.going_down = growth.withRound(stream.going_down, stream.went_down, help);
            stream.steepness = growth.next(stream.steepness, stream.going_down);
        }
        @memset(stream.went_down, false);
        for (fleet.ground_places, fleet.data, 0..) |*place, *data, character| {
            const here: Vec = data.body_positions[fleet.root];
            const is_taken_along: bool = help.of(character).holds();
            const grown: f32 = if (is_taken_along) 1 else stream.steepness;
            const steepness: f32 = grown * growth.partFor(character, count);
            if (begins) {
                place.* = placeToBegin(field, character, here, steepness);
            } else if (steepness != place.steepness) {
                const as_it_was: robot_ground.Ground = .{ .field = field, .place = place.* };
                place.* = as_it_was.withSteepness(here, steepness).place;
            }
        }
    }

    /// WHERE CHARACTER `character` BEGINS ON THE LAND, `here` on a flat floor at 0: on a flat place of the field's,
    /// another for each, a metre to every side, so that nothing changes under him.
    pub fn placeToBegin(
        field: robot_ground.Field,
        character: usize,
        here: Vec,
        steepness: f32,
    ) robot_ground.Place {
        const side: usize = field.side();
        const from: robot_ground.Column = .{ @intCast(11 * character), @intCast(17 * character + character / side) };
        const flat: robot_ground.Column = robot_ground.flatPlaceFrom(field, from, 3) orelse from;
        return .beginningOn(field, flat, here, steepness);
    }

    /// `clips` LAID ON THE LAND where its steps are the highest, each from a flat place of its own, as clips of their
    /// own: what the joints' boxes are to be wide enough for, beside the motions on a flat floor
    /// (`GenoMotions.jointBoxes`). The caller frees the clips and their list.
    pub fn laidOnTheLand(
        stream: *const Stream,
        gpa: Allocator,
        clips: []const dance.Clip,
        field: robot_ground.Field,
    ) ![]dance.Clip {
        const width: usize = stream.stage.coordinateCount();
        const figure: robot_climb.Figure = stream.stage.figure();
        const laid_clips: []dance.Clip = try gpa.alloc(dance.Clip, clips.len);
        errdefer gpa.free(laid_clips);
        var made: usize = 0;
        errdefer for (laid_clips[0..made]) |*clip| {
            clip.deinit();
        };
        for (laid_clips, clips, 0..) |*laid, clip, character| {
            laid.* = try emptyClip(gpa, clip.frame_count, width);
            made += 1;
            const begun_at: []const f32 = clip.pose(0);
            const place: robot_ground.Place = placeToBegin(field, character, vec(begun_at[0], begun_at[1], 0), 1);
            var climber: Climber = .{};
            for (0..clip.frame_count) |frame| {
                const out_pose: []f32 = laid.targets[frame * width ..][0..width];
                climber.lay(figure, .{ .field = field, .place = place }, frame_seconds, clip.pose(frame), out_pose);
            }
        }
        return laid_clips;
    }

    /// CHARACTER `character`'s LAST FRAMES MADE THE FIRST OF HIS NEXT ROUND: the poses, what was asked, the rows.
    pub fn keepLastFrames(stream: *Stream, character: usize) void {
        const shape: SlotShape = stream.options.shape;
        const kept: usize = shape.keptFrames();
        const round_frames: usize = shape.round_frames;
        stream.keepLastPoses(&stream.clips[character]);
        const inputs: []CharacterInput = stream.inputs[character];
        @memmove(inputs[0..kept], inputs[round_frames..][0..kept]);
        const rows: []?u16 = stream.rows[character];
        @memmove(rows[0..kept], rows[round_frames..][0..kept]);
    }

    fn keepLastPoses(stream: *const Stream, slot: *dance.Clip) void {
        const shape: SlotShape = stream.options.shape;
        const kept_numbers: usize = shape.keptFrames() * slot.nq;
        const last: []const f32 = slot.targets[shape.round_frames * slot.nq ..][0..kept_numbers];
        @memmove(slot.targets[0..kept_numbers], last);
        const kept: usize = shape.keptFrames();
        @memmove(slot.helps[0..kept], slot.helps[shape.round_frames..][0..kept]);
    }

    /// A SLOT PLAYED ON FROM A BODY, to its end: at frame `now` of the slot he is where `body` is, at the frame before
    /// where it was, and he goes on from there. Its first `asked_frames` frames keep what was asked.
    fn playFromBody(
        stream: *Stream,
        room: *Room,
        character: usize,
        now: usize,
        body: BodyState,
        asked_frames: usize,
    ) void {
        const clip: *dance.Clip = &stream.clips[character];
        const width: usize = clip.nq;
        const pose_before: []f32 = clip.targets[(now - 1) * width ..][0..width];
        const pose_now: []f32 = clip.targets[now * width ..][0..width];
        const input: CharacterInput = stream.inputs[character][now + 1];
        stream.movers[character].answerBody(
            stream.stage,
            room,
            body.positions,
            body.velocities,
            input,
            pose_before,
            pose_now,
        );
        for (now + 1..stream.options.shape.frameCount()) |frame| {
            stream.playFrame(room, character, frame, asked_frames);
        }
    }

    /// FRAME `frame` OF A SLOT PLAYED: asked what the player asks - or, among the slot's first `asked_frames`, what he
    /// had asked already - and written.
    fn playFrame(
        stream: *Stream,
        room: *Room,
        character: usize,
        frame: usize,
        asked_frames: usize,
    ) void {
        const stage: *const GenoMotions = stream.stage;
        const mover: *Mover = &stream.movers[character];
        const input: CharacterInput = stream.askedAt(character, frame, asked_frames, mover.seen(stage));
        const taste: Taste = stream.players[character].taste(stream.options.player, stream.book);
        const clip: *dance.Clip = &stream.clips[character];
        const pose: []f32 = clip.targets[frame * clip.nq ..][0..clip.nq];
        mover.step(stage, room, input, taste, pose);
        clip.helps[frame] = mover.help();
        stream.countFrame(character, frame, asked_frames, mover.seen(stage));
    }

    /// WHAT CHARACTER `character` IS ASKED AT FRAME `frame` OF HIS SLOT, about to be played, `seen` as the frame before
    /// left him: what his player asks, who changes his mind only where a chunk of the policy's may begin - or, among
    /// the slot's first `asked_frames`, what he had asked already.
    pub fn askedAt(
        stream: *Stream,
        character: usize,
        frame: usize,
        asked_frames: usize,
        seen: Seen,
    ) CharacterInput {
        const settings: PlayerSettings = stream.options.player;
        const player: *Player = &stream.players[character];
        const input: *CharacterInput = &stream.inputs[character][frame];
        const is_new: bool = frame >= asked_frames;
        if (is_new) {
            const is_first_asked: usize = SlotShape.present + 1;
            const may_change: bool = frame % settings.chunk_frames == is_first_asked % settings.chunk_frames;
            if (may_change) {
                player.think(stream.stage, settings, stream.book, seen);
            }
            input.* = player.input;
        }
        return input.*;
    }

    /// THAT FRAME PLAYED, `seen` in it: counted by his player, if it is new, and given its row.
    pub fn countFrame(
        stream: *Stream,
        character: usize,
        frame: usize,
        asked_frames: usize,
        seen: Seen,
    ) void {
        const player: *Player = &stream.players[character];
        const is_new: bool = frame >= asked_frames;
        if (is_new) {
            player.count(seen.doing);
        }
        // A travel asked before keeps the row it was asked as: the player may be on another errand by now.
        const row: *?u16 = &stream.rows[character][frame];
        const was_a_travel: bool = if (row.*) |known| known < Rows.travels else false;
        const keeps_its_row: bool = !is_new and seen.doing == .travelling and was_a_travel;
        if (!keeps_its_row) {
            row.* = if (player.rowOf(stream.book.rows, seen)) |its| @intCast(its) else null;
        }
    }

    /// The round's frames counted as met, each in its row; and the book folded.
    fn countMet(stream: *Stream) void {
        const shape: SlotShape = stream.options.shape;
        for (stream.rows) |rows| {
            for (rows[SlotShape.present..][0..shape.round_frames]) |row| {
                if (row) |known| {
                    stream.book.seconds[known] += frame_seconds;
                }
            }
        }
        stream.book.fold();
    }

    /// THE STREAM MADE READY FOR THE LEARNER's NEXT ROUND (`turnOver`); its first is played on the slots as they stand,
    /// each character of `fleet` having begun on his own.
    pub fn beginRound(
        stream: *Stream,
        fleet: *track.Fleet,
        told_nothing: []const bool,
        limp_falls: []const track.FallenPose,
    ) void {
        if (stream.has_begun) {
            stream.turnOver(fleet, told_nothing, limp_falls);
            return;
        }
        stream.has_begun = true;
        @memcpy(stream.was_told_nothing, told_nothing);
        stream.standing_height = standingHeadHeight(fleet);
    }

    /// HOW HIGH A STANDER's HEAD IS, read off `fleet`'s characters as they begin, each on his own motion: the height
    /// that a quarter of them are above. Under it are those who crouch or lie, over it those who leap.
    fn standingHeadHeight(fleet: *const track.Fleet) f32 {
        const head: usize = fleet.head orelse return 1;
        const most_above: usize = fleet.data.len / 4;
        var lowest: f32 = inf(f32);
        for (fleet.data, 0..) |*data, character| {
            const height: f32 = data.body_positions[head][2] - fleet.levelUnder(character);
            var above: usize = 0;
            for (fleet.data, 0..) |*other, others_index| {
                const others_height: f32 = other.body_positions[head][2] - fleet.levelUnder(others_index);
                above += @intFromBool(others_height > height);
            }
            if (above <= most_above) {
                lowest = @min(lowest, height);
            }
        }
        return lowest;
    }

    /// EVERY CHARACTER WATCHED FOR A FALL (`Footing`), a decision of `fleet`'s just taken: counted by who leads him, or
    /// apart where he was just pushed.
    pub fn watchFalls(stream: *Stream, fleet: *const track.Fleet) void {
        const head: usize = fleet.head orelse return;
        const seconds: f32 = _f32(fleet.options.decide_every) * frame_seconds;
        for (stream.footings, stream.inputs, fleet.data, 0..) |*footing, inputs, *data, character| {
            const is_over: bool = fleet.dones[character];
            // An episode that has just ended took its pushes with it: what was known of them a decision before holds.
            const since_push: f32 = _f32(fleet.decisions_since_push[character]) * seconds;
            const is_pushed: bool = if (is_over) footing.is_pushed else since_push < Footing.pushed_seconds;
            const count: *FallCount = if (is_pushed)
                &stream.turned.after_a_push
            else if (character < stream.otherLedCount())
                &stream.turned.behind_other
            else
                &stream.turned.behind_matching;
            if (is_over) {
                const was_on_his_feet: bool = footing.end();
                const is_lost: bool = was_on_his_feet and fleet.failures[character];
                count.lost += @intFromBool(is_lost);
                stream.went_down[character] = stream.went_down[character] or (is_lost and !is_pushed);
                continue;
            }
            footing.is_pushed = is_pushed;
            const height: f32 = (data.body_positions[head][2] - fleet.levelUnder(character)) / stream.standing_height;
            const frame: usize = @min(fleet.frame[character], inputs.len - 1);
            const goes_down: bool = footing.see(height, inputs[frame].action.isLie(), seconds);
            count.went_down += @intFromBool(goes_down);
            stream.went_down[character] = stream.went_down[character] or (goes_down and !is_pushed);
            count.seconds += if (footing.isOnHisFeet()) seconds else 0;
        }
    }

    /// THE STREAM TURNED OVER UNDER ITS FLEET (`track.Fleet.Options.slots`), between two of the learner's rounds:
    ///   1. what was lost in the round just run is counted, each loss in its frame's row (`countFall`);
    ///   2. some of the episodes that began in it are begun again on bodies that no take holds (`BodyStarts`);
    ///   3. the next round is played - FROM HIS SIMULATED BODY for a character who is told the input alone in it
    ///      (`told_nothing`), or was in the one before and has strayed from his slot's motion (`isBeside`,
    ///      `answers_apart_metres`) - with `answers_followers`, whoever has -, whose reference a push has carried off
    ///      with him, or who begins on such a body - and for the others on from where the slot was: a motion a little
    ///      ahead of him, or beside him, is what he learns to come back to;
    ///   4. the fleet's clocks are put back on the slots' present.
    /// `limp_falls`: bodies fallen in physics, their positions and velocities alone read; none: no episode begins on
    /// one.
    pub fn turnOver(
        stream: *Stream,
        fleet: *track.Fleet,
        told_nothing: []const bool,
        limp_falls: []const track.FallenPose,
    ) void {
        const losses: []const track.SlotLoss = fleet.slotLosses();
        for (losses) |loss| {
            stream.countFall(loss.character, loss.frame);
            stream.turned.lost_by_other += @intFromBool(loss.character < stream.otherLedCount());
        }
        stream.turned.turns += 1;
        stream.turned.lost += _u32(losses.len);
        @memset(stream.bodies, null);
        const walks_on_land: bool = fleet.options.task.ground != null;
        const are_one: bool = walks_on_land == stream.options.on_land;
        assertf(are_one, @src(), "a stream and its fleet, one on the land and one on a flat floor", .{});
        stream.growSteps(fleet);
        stream.beginOnBodies(fleet, limp_falls);
        for (stream.bodies, told_nothing, stream.was_told_nothing, 0..) |*body, is_alone, *was_alone, character| {
            const placement: rbt.ReferencePlacement = fleet.placements[character];
            const is_where_it_was_written: bool = placement.isNone();
            const begins_on_a_body: bool = body.* != null;
            const data: *const rbt.Data = &fleet.data[character];
            const slot_now: []const f32 = stream.followed[character].pose(fleet.frame[character]);
            const may_have_strayed: bool = was_alone.* or stream.options.answers_followers;
            const is_apart: bool = fleet.poseApart(character) > stream.options.answers_apart_metres;
            const has_strayed: bool = may_have_strayed and (is_apart or !isBeside(data.joint_positions, slot_now));
            const is_answered: bool = is_alone or has_strayed or !is_where_it_was_written or begins_on_a_body;
            body.* = if (is_answered) stream.bodyForHisLeader(fleet, character) else null;
            if (is_answered) {
                fleet.noteReferenceOnBody(character);
            }
            was_alone.* = is_alone;
            stream.turned.answered += @intFromBool(is_answered);
        }
        stream.playRoundUnder(fleet, stream.bodies);
        fleet.turnSlotsOver();
    }

    /// WHOEVER STRAYED AT THE DECISION JUST TAKEN AND GOES ON (`track.Fleet.went_on`) IS ANSWERED, in the middle of a
    /// round: the rest of his slot is played again from his body, from the moment his clock stands at. What was asked
    /// stays asked, and the frames before that moment stay as they were.
    pub fn answerStrayed(stream: *Stream, fleet: *track.Fleet) void {
        var answered: u32 = 0;
        for (stream.bodies, fleet.went_on, 0..) |*body, went_on, character| {
            body.* = if (went_on) stream.bodyForHisLeader(fleet, character) else null;
            answered += @intFromBool(went_on);
        }
        if (answered == 0) {
            return;
        }
        stream.playSlots(stream.bodies, fleet.frame);
        stream.layOnTheLand(fleet, stream.bodies, fleet.frame);
        @memset(stream.bodies, null);
        for (fleet.went_on, fleet.clip_of, 0..) |went_on, clip_index, character| {
            if (went_on) {
                fleet.refreshClipRoots(clip_index);
                fleet.noteReferenceOnBody(character);
            }
        }
        stream.turned.answered_midway += answered;
    }

    /// WHETHER A BODY IS STILL BESIDE THE MOTION IT IS HELD AGAINST, whose pose now is `reference`: its root no more
    /// than a step away, and turned no more than 45 degrees from it - near enough to come back to it without falling.
    fn isBeside(body: []const f32, reference: []const f32) bool {
        const between: Vec = vec(body[0] - reference[0], body[1] - reference[1], body[2] - reference[2]);
        const turned_rad: f32 = angleBetween(body[3..7].*, reference[3..7].*);
        return length3(between) < 0.3 and turned_rad < 0.25 * pi;
    }

    /// EPISODES BEGUN ON BODIES (`BodyStarts`): of the characters whose episode began in the round just run, some are
    /// put on a limp fall or on a body another episode left, where they stand. Each is marked in `bodies`.
    fn beginOnBodies(
        stream: *Stream,
        fleet: *track.Fleet,
        limp_falls: []const track.FallenPose,
    ) void {
        const starts: BodyStarts = stream.options.body_starts;
        const character_count: usize = stream.bodies.len;
        var on_bodies: usize = 0;
        for (fleet.start_kinds) |kind| {
            on_bodies += @intFromBool(kind == .fallen);
        }
        const most: usize = @trunc(starts.most_at_once * _f32(character_count));
        const decisions_a_round: u32 = stream.options.shape.round_frames / fleet.options.decide_every;
        const seed: u32 = stream.options.player.seed;
        for (stream.bodies, 0..) |*body, character| {
            const has_just_begun: bool = fleet.steps[character] < decisions_a_round;
            if (!has_just_begun or on_bodies >= most) {
                continue;
            }
            const world: u32 = @intCast(character);
            const round_number: u32 = stream.round_number;
            const is_to_begin: bool = rbt.drawUniform(seed, world, round_number, .start_fallen, 0) < starts.share;
            if (!is_to_begin) {
                continue;
            }
            const left_count: usize = fleet.leftBodyCount();
            const whose: f32 = rbt.drawUniform(seed, world, round_number, .start_carried, 0);
            const wants_a_left_one: bool = whose < starts.left_share;
            const takes_a_left_one: bool = left_count > 0 and (wants_a_left_one or limp_falls.len == 0);
            const count: usize = if (takes_a_left_one) left_count else limp_falls.len;
            if (count == 0) {
                continue;
            }
            const index: usize = rbt.drawBelow(seed, world, round_number, .start_left_body, 0, _u32(count));
            const fallen: BodyState = if (takes_a_left_one)
                fleet.leftBody(index)
            else
                .{ .positions = limp_falls[index].positions, .velocities = limp_falls[index].velocities };
            // Where he stands, not where that one fell.
            const data: *const rbt.Data = &fleet.data[character];
            @memcpy(stream.start_pose, fallen.positions);
            @memcpy(stream.start_pose[0..2], data.joint_positions[0..2]);
            stream.start_pose[2] += fleet.levelUnder(character);
            fleet.startOnSlotBody(character, stream.start_pose, fallen.velocities);
            body.* = .{ .positions = data.joint_positions, .velocities = data.joint_velocities };
            on_bodies += 1;
            stream.turned.begun_on_bodies += 1;
        }
    }

    /// What the turns did since they were last taken, and the counts begun again.
    pub fn takeCounts(stream: *Stream) TurnCounts {
        const counts: TurnCounts = stream.turned;
        stream.turned = .{};
        return counts;
    }

    /// THE STREAM AS A SAMPLE: `rounds` rounds played, each character's frames as one clip of his own - what a
    /// normaliser or the joints' boxes are measured on. The caller frees the clips and their list.
    pub fn sampleClips(stream: *Stream, gpa: Allocator, rounds: usize) ![]dance.Clip {
        const round_frames: usize = stream.options.shape.round_frames;
        const width: usize = stream.stage.coordinateCount();
        const clips: []dance.Clip = try gpa.alloc(dance.Clip, stream.clips.len);
        errdefer gpa.free(clips);
        var made: usize = 0;
        errdefer for (clips[0..made]) |*clip| {
            clip.deinit();
        };
        for (clips) |*clip| {
            clip.* = try emptyClip(gpa, rounds * round_frames, width);
            made += 1;
        }
        for (0..rounds) |round| {
            stream.playRound(&.{});
            for (clips, stream.clips) |*clip, slot| {
                const played: []const f32 = slot.targets[SlotShape.present * width ..][0 .. round_frames * width];
                @memcpy(clip.targets[round * round_frames * width ..][0..played.len], played);
            }
        }
        return clips;
    }

    /// WHAT IS FALLEN IN, IN ONE LINE: each group's falls a minute, and the rows fallen in most, named.
    pub fn writeFalls(stream: *const Stream, writer: *Io.Writer) Io.Writer.Error!void {
        const book: RowBook = stream.book;
        const group_names = [4][]const u8{ "travelling", "going down", "getting up", "dancing" };
        for (book.rows.groups(), group_names, 0..) |group, name, place| {
            var falls: f32 = 0;
            var seconds: f32 = 0;
            for (group[0]..group[1]) |row| {
                falls += book.falls[row];
                seconds += book.seconds[row];
            }
            const falls_a_minute: f32 = 60 * falls / @max(seconds, 1);
            const separator: []const u8 = if (place == 0) "" else ", ";
            try writer.print("{s}{s} {d:.1}", .{ separator, name, falls_a_minute });
        }
        try writer.print(" lost a minute; most in", .{});
        var told: [3]?usize = @splat(null);
        for (0..told.len) |place| {
            var worst: ?usize = null;
            for (0..book.rows.count()) |row| {
                const is_told: bool = for (told) |already| {
                    if (already == row) {
                        break true;
                    }
                } else false;
                const has_been_met: bool = book.seconds[row] >= 1;
                if (is_told or !has_been_met) {
                    continue;
                }
                const is_worse: bool = if (worst) |so_far| book.fallRate(row) > book.fallRate(so_far) else true;
                if (is_worse) {
                    worst = row;
                }
            }
            told[place] = worst;
            const row: usize = worst orelse break;
            try writer.print("{s} ", .{if (place == 0) "" else ","});
            try stream.writeRowName(writer, row);
            try writer.print(" ({d:.1})", .{60 * book.falls[row] / book.seconds[row]});
        }
    }

    /// Row `row`, as a reader knows it: a travel's pace and kind, a way's take, a dance's take and second.
    pub fn writeRowName(
        stream: *const Stream,
        writer: *Io.Writer,
        row: usize,
    ) Io.Writer.Error!void {
        const motions: *const Motions = &stream.stage.motions;
        const names: []const []const u8 = stream.stage.take_names;
        const groups: [4][2]usize = stream.book.rows.groups();
        if (row < groups[0][1]) {
            const pace: [2]f32 = stream.options.player.speedsOf(row / travel_kind_count);
            const kind: TravelKind = @fromBackingInt(_u32(row % travel_kind_count));
            try writer.print("{s} at {d:.1} to {d:.1} m/s", .{ @tagName(kind), pace[0], pace[1] });
        } else if (row < groups[1][1]) {
            try writer.print("down {s}", .{names[motions.ways_down.items[row - groups[1][0]].take]});
        } else if (row < groups[2][1]) {
            try writer.print("up {s}", .{names[motions.ways_up.items[row - groups[2][0]].take]});
        } else {
            const piece: u32 = @intCast(row - groups[3][0]);
            const danced: matched_character.Dance = motions.danceOfPiece(piece);
            const second: u32 = (piece - danced.first_piece) * matched_character.dance_piece_frames / 60;
            try writer.print("{s} at {d} s", .{ names[danced.take], second });
        }
    }

    /// CHARACTER `character` FELL at frame `frame` of his slot, in the round just run: counted in the frame's row, if
    /// it has one, which his player may ask for again next.
    pub fn countFall(stream: *Stream, character: usize, frame: usize) void {
        const rows: []const ?u16 = stream.rows[character];
        const row: u16 = rows[@min(frame, rows.len - 1)] orelse return;
        stream.book.falls[row] += 1;
        const player: *Player = &stream.players[character];
        const settings: PlayerSettings = stream.options.player;
        const asks_again: bool = player.uniform(settings, .again) < settings.again_share;
        if (asks_again) {
            player.again = row;
        }
    }
};

/// THE LAND A TRAINING RUN's CHARACTERS WALK ON (`Recipe.land`): its hills, and how fast their steps grow.
pub const Land = struct {
    hills: robot_ground.Hills = .{},
    growth: Growth = .{},
};

/// THE STREAM IN A TRAINING RUN's RECIPE (`run.zon`'s `task.stream`). With a `folder`, each character of the training
/// fleet follows a motion matching character of his own, played anew before every round, and the motion's own clips
/// are the judge's alone. Without: clips, as ever.
pub const Recipe = struct {
    /// Where its takes are (`readTakeFolder`), told from the run's folder.
    folder: []const u8 = "",
    /// How many times as fast as they were captured they are played, all of them, over 0
    /// (`matched_character.MotionTake.pace`, beside each one's own). Whoever leads goes as fast as his player asks, at
    /// any pace: played faster, his feet land more often, and he can push sooner after a new wish.
    pace: f32 = 1,
    /// Whether whoever leads keeps his balance, and how (`GenoMotions.keepBalance`).
    balance: motion_matching.BalanceSettings = .{},
    /// How much of the helping hand that whoever leads names at every frame (`dance.Clip.helps`) pushes who follows it
    /// too (`track.Help.leaders_share`): in training, and where the course judges him.
    pushes_share: f32 = 0,
    /// THE FORCE THAT TAKES WHOEVER FOLLOWS ALONG IN TRAINING, as a game's does at play (`robot_walker.Settings.help`):
    /// how strong it is, how far his joints are his leader's, and how many of the characters it takes along
    /// (`track.Help.taken_share`). `pushes_share` is then theirs who go by themselves, and its own `leaders_share` that
    /// of whom it takes along. Without a leash: whoever leads here waits for nobody. The course judges him without the
    /// force. None by default.
    taken_along: track.Help = .{},
    player: PlayerSettings = .{},
    body_starts: Stream.BodyStarts = .{},
    /// The land they walk on; null: a flat floor. The policy sees it with `dynaflow.InputDraw.sees_ground`.
    land: ?Land = null,
    /// Whether one who follows and has strayed gets his leader back before the next round: begun again from his body,
    /// as his leader at play does. Without, only one who was told the input alone.
    answers_followers: bool = false,
    /// And so, with `answers_followers`, is he whose pose is farther than this from its as the round ends, both hips
    /// put together, in metres (`Together.begins_again_apart_metres`). Infinite: not for his pose.
    answers_apart_metres: f32 = inf(f32),
    /// How many bodies are let fall limp as the run starts, for episodes to begin on.
    limp_falls: u32 = 256,
    /// How many rounds are played before the first is learned from, to measure what the policy's inputs are
    /// normalised by and how far each joint turns: 1.1 s of each character a round.
    measured_rounds: u32 = 3,
    /// How many characters its policy is judged on in each player's minute (`robot_course`), where it reads the input.
    /// 0: none.
    course_characters: u32 = 32,
    /// Led in which ways he is judged, by their names with commas between them (`robot_course.Way`):
    /// "answered,imagined" for a policy that only ever follows. Empty: every way.
    course_ways: []const u8 = "",
    /// The file of an imaginer (`robot_imaginer.Imaginer`), told from the run's folder: the policy is judged behind it
    /// too. Empty: none.
    imaginer: []const u8 = "",
    /// Of the characters, how many it leads in training, in motion matching's place (`robot_imaginer.Leaders`).
    imagined_share: f32 = 0,
    /// How many of motion matching's answers to the policy's bodies are kept (`robot_imaginer.Answers`), for an
    /// imaginer to learn: written into the run's folder once there are so many. 0: none.
    kept_answers: u32 = 0,

    pub fn isOn(recipe: Recipe) bool {
        return recipe.folder.len > 0;
    }

    /// What makes it impossible to train on, by its field's name in a run's file; null: nothing.
    pub fn problem(recipe: Recipe) ?[]const u8 {
        const player: PlayerSettings = recipe.player;
        const errands_fit: bool = player.floor_share >= 0 and player.dance_share >= 0 and
            player.floor_share + player.dance_share <= 1;
        if (!errands_fit) {
            return "task.stream.player: floor_share and dance_share, shares that add up to 1 at most";
        }
        const starts: Stream.BodyStarts = recipe.body_starts;
        const shares = [_]f32{
            player.aimed_share,
            player.strafe_share,
            player.again_share,
            player.long_stand_share,
            starts.share,
            starts.left_share,
            starts.most_at_once,
            recipe.imagined_share,
        };
        for (shares) |share| {
            if (!(share >= 0 and share <= 1)) {
                return "task.stream: player's aimed_share, strafe_share, again_share and long_stand_share, " ++
                    "body_starts' share, left_share and most_at_once, and imagined_share, from 0 to 1";
            }
        }
        if (recipe.imagined_share > 0 and recipe.imaginer.len == 0) {
            return "task.stream.imagined_share: with an imaginer (task.stream.imaginer), who leads them";
        }
        const looks_about: bool = player.strafe_look_degrees >= 0 and player.strafe_look_degrees <= 180;
        const lasts: bool = player.travel_seconds[0] > 0 and player.travel_seconds[1] >= player.travel_seconds[0];
        if (!looks_about or !lasts) {
            return "task.stream.player: strafe_look_degrees from 0 to 180; travel_seconds over 0, the shorter first";
        }
        if (!(player.field_radius > 0)) {
            return "task.stream.player.field_radius: in metres, over 0";
        }
        if (!(player.most_speed > paces[0][0] and player.most_speed < inf(f32))) {
            return "task.stream.player.most_speed: in m/s, over the slowest stroll's 0.6";
        }
        if (!(recipe.pace > 0 and recipe.pace < inf(f32))) {
            return "task.stream.pace: over 0 (1: as captured)";
        }
        if (recipe.measured_rounds == 0) {
            return "task.stream.measured_rounds: 1 or more";
        }
        const force: track.Help = recipe.taken_along;
        const is_force_usable: bool = force.most_share >= 0 and force.joints_share >= 0 and force.joints_share < 1 and
            force.leash == null and force.frequency > 0 and force.turning_frequency > 0 and force.taken_share >= 0 and
            force.taken_share <= 1;
        if (!is_force_usable) {
            return "task.stream.taken_along: most_share 0 or above, joints_share under 1, frequencies above 0, no " ++
                "leash, taken_share from 0 to 1";
        }
        if (recipe.land) |land| {
            const hills: robot_ground.Hills = land.hills;
            const makes_hills: bool = hills.side_bits >= 3 and hills.side_bits <= 10 and hills.waves > 0;
            const growth: Growth = land.growth;
            const has_shares: bool = growth.flat_share >= 0 and growth.whole_share >= 0 and
                growth.flat_share + growth.whole_share < 1;
            const begins_in_range: bool = growth.begins >= 0 and growth.begins <= 1;
            const has_a_measure: bool = growth.by >= 0 and growth.falls_more > 0 and growth.rounds_counted >= 1;
            if (!makes_hills) {
                return "task.stream.land.hills: 3 to 10 side_bits, a wave or more";
            }
            if (!has_shares or !begins_in_range or !has_a_measure) {
                return "task.stream.land.growth: flat_share and whole_share under 1 together; begins from 0 to 1; " ++
                    "by 0 or more, falls_more over 0, rounds_counted 1 or more";
            }
            if (recipe.kept_answers > 0) {
                return "task.stream.land: an imaginer learns the answers given on a flat floor; no kept_answers";
            }
        }
        return null;
    }
};

// ------------------------------------------------------------------------------------------------------------------
// A FOLLOWER AND HIS LEADER, AT PLAY
// ------------------------------------------------------------------------------------------------------------------

/// A FOLLOWER HAS LOST HIS PLACE this far from it, over the floor, in metres: where a training episode ends
/// (`track.Task.drift_end`), and so farther than he has ever been shown.
pub const strayed_metres: f32 = 0.5;

/// HOW A FOLLOWER AND A LEADER WHO ANSWERS HIM KEEP TOGETHER, decision after decision: the judge's course
/// (`robot_course`) and the lab (`robot_lab.ChunkShow`) go by the same rules. His pose is apart from its by how far his
/// bodies are from its, both hips put together (their root mean square), in metres: that comes before most falls (Dec
/// 23), and says so when his place no longer can.
pub const Together = struct {
    /// It begins again from him once he is farther than this from it, over the floor, in metres,
    begins_again_metres: f32 = strayed_metres,
    /// or once his pose is this far apart from its,
    begins_again_apart_metres: f32 = 0.18,
    /// or once it has led him for so long, in seconds.
    begins_again_seconds: f32 = inf(f32),
    /// AND BEFORE THAT IT GIVES WAY TO HIM: its place goes over to his at this time constant, in seconds, so that he
    /// follows its poses and its speed and never leans after a place he has fallen behind. 0: it keeps its place.
    gives_way_seconds: f32 = 0,
    /// HE SAVES HIMSELF once his pose is this far apart from its: his chunks are drawn from noise, its sites given,
    /// where otherwise its own motion is handed to him. From noise he hardly falls, and steps a sixth shorter. Saving
    /// himself so for a twentieth of the time he fell half as often in four hours and a half (46 times for 82), his
    /// steps as long as before (Dec 23). That is for a policy that has learned to play from noise with every site given
    /// (`dynaflow.WindowDraw.saves_himself_apart_metres`); one that had not gained little.
    saves_himself_apart_metres: f32 = 0.12,

    /// Begun again it stands on his body, and closes what gap there is within a second: his pose is not held against it
    /// for so long.
    const least_led_seconds: f32 = 1.0 / 3.0;

    /// Whether it begins again from him, who is `metres_away` from it over the floor and his pose `apart_metres` from
    /// its, `seconds_led` after it last did.
    pub fn beginsAgain(
        together: Together,
        metres_away: f32,
        apart_metres: f32,
        seconds_led: f32,
    ) bool {
        const has_strayed: bool = metres_away > together.begins_again_metres;
        const is_apart: bool = apart_metres > together.begins_again_apart_metres;
        const has_come_apart: bool = is_apart and seconds_led >= least_led_seconds;
        const is_due: bool = seconds_led >= together.begins_again_seconds;
        return has_strayed or has_come_apart or is_due;
    }

    /// The share of the way from its place to his that it goes in one decision of `seconds`.
    pub fn givenShare(together: Together, seconds: f32) f32 {
        return if (together.gives_way_seconds > 0) 1 - @exp(-seconds / together.gives_way_seconds) else 0;
    }

    /// Whether he saves himself in his next decision, his pose `apart_metres` from its: at once where it has left it,
    /// and on until a chunk of his ends (`is_chunk_over`) with his pose back on it.
    pub fn savesHimself(
        together: Together,
        was_saving_himself: bool,
        apart_metres: f32,
        is_chunk_over: bool,
    ) bool {
        const is_apart: bool = apart_metres > together.saves_himself_apart_metres;
        return is_apart or (was_saving_himself and !is_chunk_over);
    }
};

// ------------------------------------------------------------------------------------------------------------------
// TESTS
// ------------------------------------------------------------------------------------------------------------------

const assets = @import("assets");
const mjcf = @import("mjcf.zig");
const report = @import("test_report.zig");
const expectApproxEqAbs = std.testing.expectApproxEqAbs;

test "robot_stream: a take's lifts are never under what a frame needs, change slowly, and are no more than they must" {
    // A need that creeps by a millimetre a frame, as a body that rolls over lying down; and a hand that dips 9 cm
    // through the floor for one frame.
    const gpa: Allocator = testing_allocator;
    var needs: [120]f32 = @splat(0);
    for (needs[60..], 0..) |*need, frame| {
        need.* = 0.001 * @min(_f32(frame), 40);
    }
    needs[30] = 0.09;
    var lifts: [120]f32 = undefined;
    try smoothLifts(gpa, &needs, &lifts);
    var most_over: f32 = 0;
    for (needs, lifts, 0..) |need, lift, frame| {
        try expect(lift >= need - 1.0e-6);
        const creeps: bool = frame > 58;
        most_over = if (creeps) @max(most_over, lift - need) else most_over;
    }
    report.print("\n  the need creeping by 1 mm a frame, the lift is {d:.2} mm over it at most\n", .{most_over * 1000});
    try expect(most_over < 0.0025);
    const most_change: f32 = lift_change_speed * frame_seconds;
    for (lifts[1..], lifts[0 .. lifts.len - 1]) |lift, lift_before| {
        try expect(@abs(lift - lift_before) <= most_change + 1.0e-6);
    }
    // Eleven frames of climbing to the hand's need, and the corners.
    try expectEqual(@as(f32, 0), lifts[30 - 11 - 2 * rounded_over]);
    try expect(lifts[30] >= 0.09 - 1.0e-6);
}

/// Geno, and the repository's own captures as his motions: a walk and a run, one visit to the floor - down on his back
/// and up again - and five seconds of a dance.
pub const TestStage = struct {
    imported: robot_mjcf.Imported,
    stage: GenoMotions,

    pub fn init(gpa: Allocator) !*TestStage {
        return initOfTakes(gpa, 4);
    }

    /// The same, and a second dance: the walk once more, twenty seconds, two pieces.
    pub fn initWithTwoDances(gpa: Allocator) !*TestStage {
        return initOfTakes(gpa, 5);
    }

    fn initOfTakes(gpa: Allocator, take_count: usize) !*TestStage {
        const made: *TestStage = try gpa.create(TestStage);
        errdefer gpa.destroy(made);
        made.* = .{ .imported = undefined, .stage = undefined };
        var document: codecs.xml.Document = try codecs.xml.parse(gpa, assets.geno_xml.bytes(), null);
        defer document.deinit();
        var described: mjcf.Robot = try mjcf.readRobot(gpa, &document);
        defer described.deinit();
        made.imported = try robot_mjcf.build(gpa, &described, geno.physicsOptions());
        errdefer made.imported.deinit();
        var bind: geno.Posed = try geno.readPose(gpa, geno.bind_bvh);
        defer bind.deinit(gpa);
        const visit: matched_character.FloorVisit = .{ .first = 59, .down = 272, .rise = 545, .last = 779 };
        const fall: []const u8 = assets.fall_and_get_up_bvh.bytes();
        const files = [_]TakeFile{
            .{ .take = .{ .name = "walk", .use = .travel }, .bytes = assets.walk_bvh.bytes() },
            .{ .take = .{ .name = "run", .use = .travel }, .bytes = assets.run_bvh.bytes() },
            .{ .take = .{ .name = "floor", .use = .{ .floor = visit } }, .bytes = fall },
            .{ .take = .{ .name = "dance", .use = .dance }, .bytes = assets.dance1_300_frames_bvh.bytes() },
            .{ .take = .{ .name = "long", .use = .dance }, .bytes = assets.walk_bvh.bytes() },
        };
        made.stage = try GenoMotions.init(gpa, &made.imported, bind, files[0..take_count]);
        return made;
    }

    pub fn deinit(made: *TestStage, gpa: Allocator) void {
        made.stage.deinit();
        made.imported.deinit();
        gpa.destroy(made);
    }
};

/// The farthest any coordinate but the root's place goes between two poses, as a speed: rad/s, the root's own turn
/// with the joints'.
fn fastestTurn(
    gpa: Allocator,
    model: *const rbt.Model,
    before: []const f32,
    now: []const f32,
) !f32 {
    const velocities: []f32 = try gpa.alloc(f32, model.dof_count);
    defer gpa.free(velocities);
    rbt.differentiatePos(model, velocities, before, now, frame_seconds);
    var fastest: f32 = 0;
    for (velocities[3..]) |speed| {
        fastest = @max(fastest, @abs(speed));
    }
    return fastest;
}

test "robot_stream: a leader begins again from who has strayed, come apart, or been led long enough, by itself each" {
    const by_place: Together = .{ .begins_again_apart_metres = inf(f32) };
    try expect(!by_place.beginsAgain(0.49, 3, 100));
    try expect(by_place.beginsAgain(0.51, 0, 0));
    const by_pose: Together = .{ .begins_again_apart_metres = 0.18 };
    try expect(!by_pose.beginsAgain(0, 0.17, 100));
    try expect(by_pose.beginsAgain(0, 0.19, 0.4));
    // Just begun on his body it is not held to his pose.
    try expect(!by_pose.beginsAgain(0, 0.19, 0.3));
    const by_time: Together = .{ .begins_again_seconds = 1.1 };
    try expect(!by_time.beginsAgain(0, 0, 1.05));
    try expect(by_time.beginsAgain(0, 0, 1.11));
}

test "robot_stream: he saves himself at once, and is handed the motion again only where a chunk ends with him on it" {
    const together: Together = .{ .saves_himself_apart_metres = 0.12 };
    try expect(!together.savesHimself(false, 0.11, false));
    try expect(!together.savesHimself(false, 0.11, true));
    try expect(together.savesHimself(false, 0.13, false));
    try expect(together.savesHimself(true, 0.11, false));
    try expect(!together.savesHimself(true, 0.11, true));
    try expect(together.savesHimself(true, 0.13, true));
}

test "robot_stream: a leader who keeps his balance names the push he had at every frame, and his slot keeps it" {
    const gpa: Allocator = testing_allocator;
    var made: *TestStage = try .init(gpa);
    defer made.deinit(gpa);
    try made.stage.keepBalance(.{ .is_on = true });
    const characters: usize = 4;
    var stream: *Stream = try .init(gpa, &made.stage, .{ .characters = characters });
    defer stream.deinit();
    const shape: SlotShape = stream.options.shape;
    const kept: usize = shape.keptFrames();
    var last_helps: [characters][16]Vec = undefined;
    var frames: usize = 0;
    var pushed_frames: usize = 0;
    var hardest: f32 = 0;
    for (0..24) |_| {
        for (stream.clips, &last_helps) |clip, *last| {
            @memcpy(last[0..kept], clip.helps[shape.round_frames..][0..kept]);
        }
        stream.playRound(&.{});
        for (stream.clips, stream.movers, &last_helps) |clip, *mover, *last| {
            try expectEqualSlices(Vec, last[0..kept], clip.helps[0..kept]);
            const newest: Vec = clip.helps[clip.frame_count - 1];
            try expectEqual(@as(f32, 0), length3(newest - mover.help()));
            for (clip.helps[kept..]) |help| {
                // It lies along the floor: nobody is carried.
                try expectApproxEqAbs(0, help[2], 1.0e-6);
                hardest = @max(hardest, length3(help));
                pushed_frames += @intFromBool(length3(help) > 0.01);
                frames += 1;
            }
        }
    }
    const pushed_percent: f32 = 100 * _f32(pushed_frames) / _f32(frames);
    report.print("\n  pushed in {d:.0}% of {d} frames, by {d:.2} of his weight at most\n", .{
        pushed_percent,
        frames,
        hardest,
    });
    try expect(pushed_percent > 5);
    try expect(hardest > 0.05 and hardest < 1);
}

test "robot_stream: a slot's last frames are the next round's first, and he goes on from them" {
    const gpa: Allocator = testing_allocator;
    var made: *TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const model: *const rbt.Model = made.stage.model;
    const characters: usize = 3;
    var stream: *Stream = try .init(gpa, &made.stage, .{ .characters = characters });
    defer stream.deinit();
    const shape: SlotShape = stream.options.shape;
    const kept: usize = shape.keptFrames();
    const width: usize = made.stage.coordinateCount();
    try expectEqual(@as(usize, 76), stream.clips[0].frame_count);
    const last_frames: []f32 = try gpa.alloc(f32, characters * kept * width);
    defer gpa.free(last_frames);
    var last_inputs: [characters][16]CharacterInput = undefined;
    var probe: rbt.Data = try .init(gpa, model);
    defer probe.deinit();
    var fastest: f32 = 0;
    var deepest: f32 = 0;
    for (0..6) |_| {
        for (stream.clips, stream.inputs, 0..) |clip, inputs, character| {
            const frames: []const f32 = clip.targets[shape.round_frames * width ..];
            @memcpy(last_frames[character * kept * width ..][0 .. kept * width], frames);
            @memcpy(last_inputs[character][0..kept], inputs[shape.round_frames..]);
        }
        stream.playRound(&.{});
        for (stream.clips, stream.inputs, 0..) |clip, inputs, character| {
            const kept_frames: []const f32 = last_frames[character * kept * width ..][0 .. kept * width];
            try expectEqualSlices(f32, kept_frames, clip.targets[0 .. kept * width]);
            for (last_inputs[character][0..kept], inputs[0..kept]) |was, is| {
                try expect(std.meta.eql(was, is));
            }
            for (1..clip.frame_count) |frame| {
                fastest = @max(fastest, try fastestTurn(gpa, model, clip.pose(frame - 1), clip.pose(frame)));
                @memcpy(probe.joint_positions, clip.pose(frame));
                deepest = @max(deepest, liftNeeded(model, &probe));
            }
        }
    }
    // Geno's root is the controller's, turned as it is and where it is, but for the lift.
    for (stream.clips, stream.movers) |clip, *mover| {
        const pose: []const f32 = clip.pose(clip.frame_count - 1);
        @memcpy(probe.joint_positions, pose);
        probe.stage = .stale;
        rbt.kinematics(model, &probe);
        const root: usize = model.joint_body[0];
        const own_root: rbt.Pose = mover.root();
        const apart: Vec = probe.body_positions[root] - own_root.pos;
        try expect(length3(vec(apart[0], apart[1], 0)) < 1.0e-4);
        try expect(angleBetween(probe.body_orientations[root], own_root.rot) < 1.0e-3);
    }
    report.print("\n  {d} characters, 6 rounds: the fastest joint {d:.1} rad/s, the deepest frame {d:.2} mm\n", .{
        characters,
        fastest,
        deepest * 1000,
    });
    // The takes' own fastest joint, a dancer's forearm, is under 40 rad/s; what jumped by half a radian would be at 30
    // more.
    try expect(fastest < 45);
    try expect(deepest < 1.0e-5);
}

test "robot_stream: a slot answered from a body begins on it, as it moves, and what was asked stays asked" {
    const gpa: Allocator = testing_allocator;
    var made: *TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const model: *const rbt.Model = made.stage.model;
    var stream: *Stream = try .init(gpa, &made.stage, .{ .characters = 2 });
    defer stream.deinit();
    const shape: SlotShape = stream.options.shape;
    const kept: usize = shape.keptFrames();
    // A body like the slot's own present to come, a hand's breadth off, turned a little, and moving.
    const positions: []f32 = try gpa.dupe(f32, stream.clips[0].pose(shape.round_frames + 1));
    defer gpa.free(positions);
    const velocities: []f32 = try gpa.alloc(f32, model.dof_count);
    defer gpa.free(velocities);
    var random_source: Random.DefaultPrng = .init(3);
    const random: Random = random_source.random();
    for (velocities) |*velocity| {
        velocity.* = random.floatNorm(f32) * 0.5;
    }
    rbt.integratePos(model, positions, velocities, 0.1);
    var asked: [16]CharacterInput = undefined;
    @memcpy(asked[0..kept], stream.inputs[0][shape.round_frames..]);
    const first_kept: usize = shape.round_frames * model.coordinate_count;
    const others_kept: []f32 = try gpa.dupe(f32, stream.clips[1].targets[first_kept..]);
    defer gpa.free(others_kept);
    const bodies = [_]?BodyState{ .{ .positions = positions, .velocities = velocities }, null };
    stream.playRound(&bodies);

    const clip: dance.Clip = stream.clips[0];
    try expectEqualSlices(f32, positions, clip.pose(SlotShape.present));
    const back: []f32 = try gpa.alloc(f32, model.dof_count);
    defer gpa.free(back);
    rbt.differentiatePos(model, back, clip.pose(0), clip.pose(1), frame_seconds);
    var worst: f32 = 0;
    for (back, velocities) |read_back, given| {
        worst = @max(worst, @abs(read_back - given));
    }
    // The next frame goes on as the body moved.
    const onwards: f32 = try fastestTurn(gpa, model, clip.pose(1), clip.pose(2));
    report.print("\n  the body's velocities are read back within {d:.4}; the next frame turns at {d:.2} rad/s\n", .{
        worst,
        onwards,
    });
    try expect(worst < 2.0e-3);
    try expect(onwards < 6);
    for (asked[0..kept], stream.inputs[0][0..kept]) |was, is| {
        try expect(std.meta.eql(was, is));
    }
    // The other goes on as if nothing had been.
    try expectEqualSlices(f32, others_kept, stream.clips[1].targets[0..others_kept.len]);

    // A TRAVEL ASKED BEFORE KEEPS ITS ROW, though his player is on another errand by now: round after round, begun
    // again from where he is about to be anyway.
    var changes: usize = 0;
    for (0..40) |_| {
        const about_to_be: []const f32 = stream.clips[0].pose(shape.round_frames + SlotShape.present);
        @memcpy(positions, about_to_be);
        @memset(velocities, 0);
        var rows_before: [16]?u16 = undefined;
        @memcpy(rows_before[0..kept], stream.rows[0][shape.round_frames..]);
        stream.playRound(&bodies);
        const first: ?u16 = rows_before[SlotShape.present + 1];
        const last: ?u16 = rows_before[kept - 1];
        var all_travels: bool = true;
        for (rows_before[0..kept], stream.rows[0][0..kept]) |was, is| {
            all_travels = all_travels and was.? < Rows.travels and is.? < Rows.travels;
        }
        if (all_travels) {
            try expectEqualSlices(?u16, rows_before[0..kept], stream.rows[0][0..kept]);
            changes += @intFromBool(first.? != last.?);
        }
    }
    report.print("  on another errand by the slot's end {d} times\n", .{changes});
    try expect(changes > 0);
}

test "robot_stream: put on a body that stands in the floor, he is raised out of it little by little" {
    // A simulated foot stands a few millimetres in the floor. He begins there, to the bit, and comes out of it as the
    // gap closes, over a tenth of a second: he is not thrown up, and he never stands deeper than he began - not in this
    // lie either, whose take lies 13 cm under the floor for a body as thick as Geno's. At its end his frame hangs a
    // centimetre up, as it was captured, and he comes to that too. A body that hits the floor may stand six centimetres
    // in it: he comes out of that at a metre a second.
    const gpa: Allocator = testing_allocator;
    var made: *TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    var room: Room = try .init(gpa, stage);
    defer room.deinit(gpa);
    var probe: rbt.Data = try .init(gpa, stage.model);
    defer probe.deinit();
    const width: usize = stage.coordinateCount();
    const pose: []f32 = try gpa.alloc(f32, 3 * width);
    defer gpa.free(pose);
    const still: []f32 = try gpa.alloc(f32, stage.model.dof_count);
    defer gpa.free(still);
    @memset(still, 0);
    const Asked = struct {
        input: CharacterInput,
        seconds: f32,
        doing: Doing,
        sunk: f32 = 0.003,
        most_rise: f32 = 0.0036,
    };
    const walk: CharacterInput = .{ .velocity = vec(0, 0, 1.4) };
    const lie: CharacterInput = .{ .action = .lie_on_back };
    const cases = [_]Asked{
        .{ .input = walk, .seconds = 2, .doing = .travelling },
        .{ .input = .{ .action = .dance }, .seconds = 1.5, .doing = .dancing },
        .{ .input = lie, .seconds = 5.5, .doing = .lying },
        .{ .input = lie, .seconds = 8, .doing = .lying },
        .{ .input = lie, .seconds = 5.5, .doing = .lying, .sunk = 0.06, .most_rise = 0.018 },
    };
    for (cases) |case| {
        var mover: Mover = try .init(gpa, stage, default_settings);
        defer mover.deinit(gpa);
        const now: []f32 = pose[0..width];
        const step_count: usize = @trunc(case.seconds / frame_seconds);
        for (0..step_count) |_| {
            mover.step(stage, &room, case.input, .{}, now);
        }
        try expectEqual(case.doing, mover.matched.doing);
        // His own pose, lowered until its lowest point is that far in the floor.
        @memcpy(probe.joint_positions, now);
        now[2] += liftNeeded(stage.model, &probe) - floor_clearance - case.sunk;
        const on_the_body: []f32 = pose[width..][0..width];
        mover.answerBody(stage, &room, now, still, case.input, pose[2 * width ..][0..width], on_the_body);
        try expectEqualSlices(f32, now, on_the_body);
        var depth: f32 = case.sunk;
        var deepest: f32 = 0;
        var fastest_rise: f32 = 0;
        for (0..40) |_| {
            mover.step(stage, &room, case.input, .{}, now);
            @memcpy(probe.joint_positions, now);
            const depth_now: f32 = liftNeeded(stage.model, &probe) - floor_clearance;
            fastest_rise = @max(fastest_rise, depth - depth_now);
            deepest = @max(deepest, depth_now);
            depth = depth_now;
        }
        report.print("\n  {s}: {d:.1} mm in the floor, he rises {d:.2} mm a frame at most, to {d:.2} mm above it", .{
            @tagName(case.doing),
            case.sunk * 1000,
            fastest_rise * 1000,
            -depth * 1000,
        });
        try expect(fastest_rise < case.most_rise);
        try expect(deepest < case.sunk + 1.0e-4);
        try expect(depth < 0);
    }
    report.print("\n", .{});
}

test "robot_stream: while he settles on a body his lift changes no faster than a take's, and then it is exact" {
    // THE HAND OF A FALLING BODY swings through the floor, 20 cm deep, for three frames after the first: he rises by
    // 8 mm in each, half a metre a second, and comes down again as slowly. Lifted at once he was thrown up. Once the
    // gap has closed a frame is lifted by what it needs, all at once.
    const gpa: Allocator = testing_allocator;
    var made: *TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    const walk: CharacterInput = .{ .velocity = vec(0, 0, 1.4) };
    var room: Room = try .init(gpa, stage);
    defer room.deinit(gpa);
    const width: usize = stage.coordinateCount();
    const poses: []f32 = try gpa.alloc(f32, 3 * width);
    defer gpa.free(poses);
    const still: []f32 = try gpa.alloc(f32, stage.model.dof_count);
    defer gpa.free(still);
    @memset(still, 0);
    var mover: Mover = try .init(gpa, stage, default_settings);
    defer mover.deinit(gpa);
    const now: []f32 = poses[0..width];
    for (0..60) |_| {
        mover.step(stage, &room, walk, .{}, now);
    }
    mover.answerBody(stage, &room, now, still, walk, poses[width..][0..width], poses[2 * width ..][0..width]);
    const swung_through: []f32 = poses[2 * width ..][0..width];
    swung_through[2] -= 0.2;
    const most_change: f32 = 0.5 * frame_seconds;
    var lifts: [7]f32 = undefined;
    for (&lifts, 0..) |*lift, frame| {
        const has_swung_through: bool = frame > 0 and frame < 4;
        lift.* = mover.liftOf(stage, &room, if (has_swung_through) swung_through else now);
    }
    report.print("\n  20 cm in the floor for three frames, he is lifted by {d:.1} mm at most\n", .{lifts[3] * 1000});
    const wanted = [_]f32{ 0, most_change, 2 * most_change, 3 * most_change, 2 * most_change, most_change, 0 };
    for (wanted, lifts) |want, got| {
        try expectApproxEqAbs(want, got, 1.0e-4);
    }
    for (0..30) |_| {
        mover.step(stage, &room, walk, .{}, now);
    }
    @memcpy(swung_through, now);
    swung_through[2] -= 0.2;
    const at_once: f32 = mover.liftOf(stage, &room, swung_through);
    try expectApproxEqAbs(@as(f32, 0.2), at_once, 0.005);
}

test "robot_stream: a body's joints go on turning at ten radians a second at most, about their own axes" {
    // The shin of a body that hits the floor whips at 40 rad/s, and the body rolls at 20: he goes on from it with the
    // two held to ten, about the axes they turned about. How fast it falls stays, and so does what turns more slowly.
    const gpa: Allocator = testing_allocator;
    var made: *TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    const model: *const rbt.Model = stage.model;
    const walk: CharacterInput = .{ .velocity = vec(0, 0, 1.4) };
    var room: Room = try .init(gpa, stage);
    defer room.deinit(gpa);
    const width: usize = stage.coordinateCount();
    const poses: []f32 = try gpa.alloc(f32, 3 * width);
    defer gpa.free(poses);
    const speeds: []f32 = try gpa.alloc(f32, 3 * model.dof_count);
    defer gpa.free(speeds);
    var mover: Mover = try .init(gpa, stage, default_settings);
    defer mover.deinit(gpa);
    const now: []f32 = poses[0..width];
    for (0..60) |_| {
        mover.step(stage, &room, walk, .{}, now);
    }
    const given: []f32 = speeds[0..model.dof_count];
    const wanted: []f32 = speeds[model.dof_count..][0..model.dof_count];
    const got: []f32 = speeds[2 * model.dof_count ..];
    // Its joints are balls, of three freedoms each, but for the root's.
    const shin: usize = model.joint_first_dof[17];
    const slow: usize = model.joint_first_dof[3];
    try expectEqual(rbt.JointType.ball, model.joint_type[17]);
    try expectEqual(rbt.JointType.ball, model.joint_type[3]);
    @memset(given, 0);
    given[0..6].* = .{ 1, 2, -3, 0, 0, 20 };
    given[shin..][0..3].* = .{ 24, 0, -32 };
    given[slow..][0..3].* = .{ 0, 9, 0 };
    @memcpy(wanted, given);
    wanted[5] = 10;
    wanted[shin..][0..3].* = .{ 6, 0, -8 };
    const before: []f32 = poses[width..][0..width];
    const on_the_body: []f32 = poses[2 * width ..];
    mover.answerBody(stage, &room, now, given, walk, before, on_the_body);
    rbt.differentiatePos(model, got, before, on_the_body, frame_seconds);
    for (wanted, got, 0..) |want, read_back, freedom| {
        errdefer report.print("\n  freedom {d}: {d:.3}, not {d:.3}\n", .{ freedom, read_back, want });
        try expectApproxEqAbs(want, read_back, 0.02);
    }
}

test "robot_stream: pulled to a body, he goes on from where it is as he would have gone on from where he was" {
    // THE LAB's PULL. He walks, and the body that follows him is half a metre aside of where he was six frames ago,
    // and turned 40 degrees from him. Pulled the whole way, his next frame is the one he would have had, moved as the
    // body is from him: his root, his facing, and each of his joints as it would have been - his feet are not left
    // behind. Pulled half the way he is halfway, and turned by half of it.
    const gpa: Allocator = testing_allocator;
    var made: *TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    const walk: CharacterInput = .{ .velocity = vec(0, 0, 1.4) };
    const frames_ago: u32 = 6;
    const turned_rad: f32 = radFromDeg(40.0);
    const turn: Quat = zm.quatFromAxisAngle(vec(0, 0, 1), turned_rad);
    for ([_]f32{ 1, 0.5 }) |share| {
        var twin: Character = try .init(gpa, stage);
        defer twin.deinit();
        var pulled: Character = try .init(gpa, stage);
        defer pulled.deinit();
        for (0..90) |_| {
            twin.step(walk);
            pulled.step(walk);
        }
        const then: rbt.Pose = twin.roots[(twin.frame_number - frames_ago) % Character.kept_roots];
        const body: rbt.Pose = .{ .pos = then.pos + vec(0.4, -0.3, 0), .rot = qmul(turn, then.rot) };
        pulled.pullTowards(body, frames_ago, share);
        twin.step(walk);
        pulled.step(walk);
        const his: rbt.Pose = twin.mover.root();
        const whole_way: Vec = body.pos + rotate(turn, his.pos - then.pos);
        const wanted: Vec = his.pos + splat(share) * (whole_way - his.pos);
        const got: rbt.Pose = pulled.mover.root();
        const off_metres: f32 = length3(got.pos - wanted);
        const got_turned: f32 = wrapAngleRad(Mover.headingOf(stage, got) - Mover.headingOf(stage, his));
        var worst_joint: f32 = 0;
        for (twin.coordinates[7..], pulled.coordinates[7..]) |own, other| {
            worst_joint = @max(worst_joint, @abs(own - other));
        }
        report.print("\n  pulled {d:.0}%: {d:.1} mm from there, turned {d:.1} degrees, a joint {d:.4} off at most", .{
            share * 100,
            off_metres * 1000,
            got_turned * 180.0 / pi,
            worst_joint,
        });
        try expect(off_metres < 0.01);
        try expect(@abs(got_turned - share * turned_rad) < 0.02);
        try expect(worst_joint < 0.01);
    }
    report.print("\n", .{});
}

test "robot_stream: a mover made as another is goes on as it does, to the bit, and each by itself" {
    // What a game's walker does before each decision (`robot_walker.Walker.lookAgain`): his leader goes a few frames
    // ahead, is taken back to where he was, and goes them again.
    const gpa: Allocator = testing_allocator;
    var made: *TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    var room: Room = try .init(gpa, stage);
    defer room.deinit(gpa);
    var goes: Mover = try .init(gpa, stage, .{});
    defer goes.deinit(gpa);
    var kept: Mover = try .init(gpa, stage, .{});
    defer kept.deinit(gpa);
    const width: usize = stage.coordinateCount();
    const frames: usize = 40;
    const poses: []f32 = try gpa.alloc(f32, 2 * frames * width);
    defer gpa.free(poses);
    const walk: CharacterInput = .{ .velocity = vec(0, 0, 1.4) };
    const turned_about: CharacterInput = .{ .velocity = vec(-2.4, 0, 0) };
    for (0..70) |_| {
        goes.step(stage, &room, walk, .{}, poses[0..width]);
    }
    kept.copyFrom(&goes);
    for ([_]*Mover{ &goes, &kept }, 0..) |mover, which| {
        for (0..frames) |frame| {
            mover.step(stage, &room, turned_about, .{}, poses[(which * frames + frame) * width ..][0..width]);
        }
    }
    try expectEqualSlices(f32, poses[0 .. frames * width], poses[frames * width ..]);
}

test "robot_stream: the same stream on one thread and on four, to the bit" {
    const gpa: Allocator = testing_allocator;
    var made: *TestStage = try .init(gpa);
    defer made.deinit(gpa);
    var threaded: Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    const characters: usize = 9;
    var alone: *Stream = try .init(gpa, &made.stage, .{ .characters = characters });
    defer alone.deinit();
    var together: *Stream = try .init(gpa, &made.stage, .{
        .characters = characters,
        .threads = 4,
        .io = threaded.io(),
    });
    defer together.deinit();
    for (0..3) |round| {
        for ([_]*Stream{ alone, together }) |stream| {
            // One in three starts again from the body in its slot's middle, at rest.
            const still: []f32 = try gpa.alloc(f32, made.stage.model.dof_count);
            defer gpa.free(still);
            @memset(still, 0);
            var bodies: [characters]?BodyState = @splat(null);
            for (&bodies, stream.clips, 0..) |*body, clip, character| {
                if ((character + round) % 3 == 0) {
                    body.* = .{ .positions = try gpa.dupe(f32, clip.pose(40)), .velocities = still };
                }
            }
            defer for (bodies) |body| {
                if (body) |state| {
                    gpa.free(state.positions);
                }
            };
            stream.playRound(&bodies);
            stream.countFall(round, 30);
        }
        for (alone.clips, together.clips, alone.rows, together.rows) |clip, other, rows, other_rows| {
            try expectEqualSlices(f32, clip.targets, other.targets);
            try expectEqualSlices(?u16, rows, other_rows);
        }
        try expectEqualSlices(f32, alone.book.weights, together.book.weights);
    }
}

test "robot_stream: of the stands he asks for a share are long, and nothing else he asks for changes" {
    // Every travel, and up from a lie, asked by 200 players: with no long stand, with half of them long, and with all.
    const gpa: Allocator = testing_allocator;
    var made: *TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    var mover: Mover = try .init(gpa, stage, default_settings);
    defer mover.deinit(gpa);
    const all_settings = [3]PlayerSettings{ .{}, .{ .long_stand_share = 0.5 }, .{ .long_stand_share = 1 } };
    const second: u32 = 60;
    var stands: u32 = 0;
    var long_stands: u32 = 0;
    for (0..200) |world| {
        for (0..Rows.travels + 1) |row| {
            var travels: [3]Player.Travel = undefined;
            var rows: [3]u32 = undefined;
            for (&travels, &rows, all_settings) |*travel, *asked_row, settings| {
                var player: Player = .{ .world = @intCast(world), .errand_number = @intCast(row) };
                if (row < Rows.travels) {
                    player.travelErrand(settings, mover.seen(stage), @intCast(row));
                } else {
                    player.riseErrand(settings, mover.seen(stage));
                }
                travel.* = player.errand.travel;
                asked_row.* = player.row;
            }
            const plain: Player.Travel = travels[0];
            const is_a_stand: bool = length3(plain.velocity) == 0;
            for (travels, rows) |travel, asked_row| {
                var with_its_frames: Player.Travel = plain;
                with_its_frames.frames = travel.frames;
                try expect(std.meta.eql(with_its_frames, travel));
                try expectEqual(rows[0], asked_row);
                try expect(is_a_stand or travel.frames == plain.frames);
            }
            if (!is_a_stand) {
                continue;
            }
            const half: u32 = travels[1].frames;
            const long: u32 = travels[2].frames;
            try expect(plain.frames <= 3 * second);
            try expect(long >= 3 * second and long <= 10 * second);
            try expect(half == plain.frames or half == long);
            stands += 1;
            long_stands += @intFromBool(half == long);
        }
    }
    report.print("\n  {d} stands asked for, {d} of them long\n", .{ stands, long_stands });
    try expect(stands > 800);
    try expectApproxEqAbs(@as(f32, 0.5), _f32(long_stands) / _f32(stands), 0.06);
}

/// How far `to` is turned from `from` about y, up, in radians: from -pi to pi.
fn angleAboutYUp(from: Vec, to: Vec) f32 {
    return wrapAngleRad(yawOfDirectionYUpRad(to) - yawOfDirectionYUpRad(from));
}

test "robot_stream: strafing he faces on where he faced and turns from the way he last went; a sprint is no strafe" {
    // Every travel, asked by 200 players who were just strafing: with no strafes, with half, and with all of them.
    const gpa: Allocator = testing_allocator;
    var made: *TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    var mover: Mover = try .init(gpa, stage, default_settings);
    defer mover.deinit(gpa);
    const seen: Seen = mover.seen(stage);
    const looked: Vec = rotateAboutYUp(seen.forward, 0.5 * pi);
    const went: Vec = rotateAboutYUp(seen.forward, -0.75 * pi);
    const last_input: CharacterInput = .{ .velocity = went * splat(1.7), .aim_direction = looked };
    const shares = [3]f32{ 0, 0.5, 1 };
    var could_strafe: u32 = 0;
    var strafed: u32 = 0;
    for (0..200) |world| {
        for (0..Rows.travels) |row| {
            var travels: [shares.len]Player.Travel = undefined;
            for (&travels, shares) |*travel, share| {
                const settings: PlayerSettings = .{ .strafe_share = share, .aimed_share = 0 };
                var player: Player = .{ .world = @intCast(world), .errand_number = @intCast(row), .input = last_input };
                player.travelErrand(settings, seen, @intCast(row));
                travel.* = player.errand.travel;
            }
            const plain: Player.Travel = travels[0];
            const strafe: Player.Travel = travels[2];
            const half_is_plain: bool = std.meta.eql(travels[1], plain);
            const half_strafes: bool = std.meta.eql(travels[1], strafe);
            try expect(half_is_plain or half_strafes);
            try expect(plain.aim_direction == null);
            const is_a_sprint: bool = row / travel_kind_count == sprint_pace;
            if (is_a_sprint) {
                try expect(std.meta.eql(strafe, plain));
                continue;
            }
            could_strafe += 1;
            strafed += @intFromBool(half_strafes);
            const kind: TravelKind = @fromBackingInt(_u32(row % travel_kind_count));
            const turned_degrees: [2]f32 = switch (kind) {
                .straight, .stop => .{ 0, 10 },
                .turn => .{ 20, 90 },
                .turn_back => .{ 120, 180 },
                .start => .{ 0, 120 },
            };
            const way: Vec = if (kind == .stop) strafe.first_velocity else strafe.velocity;
            const plain_way: Vec = if (kind == .stop) plain.first_velocity else plain.velocity;
            const from_last_way: f32 = degFromRad(@abs(angleAboutYUp(went, way)));
            const plain_from_facing: f32 = degFromRad(@abs(angleAboutYUp(seen.forward, plain_way)));
            try expect(from_last_way > turned_degrees[0] - 0.01 and from_last_way < turned_degrees[1] + 0.01);
            try expectApproxEqAbs(plain_from_facing, from_last_way, 0.01);
            try expectApproxEqAbs(length3(plain_way), length3(way), 1.0e-5);
            const look_degrees: f32 = degFromRad(@abs(angleAboutYUp(looked, strafe.aim_direction.?)));
            try expect(look_degrees <= 30.01);
        }
    }
    report.print("\n  of {d} travels that may be strafes {d} are\n", .{ could_strafe, strafed });
    try expectApproxEqAbs(@as(f32, 0.5), _f32(strafed) / _f32(could_strafe), 0.04);
}

test "robot_stream: a player who asks for more speed asks for the same ways, each as much faster as its pace" {
    // Every travel, asked by 200 players: as ever, and up to 7 m/s. The slowest stroll stays, the fastest run is 7.
    const gpa: Allocator = testing_allocator;
    var made: *TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    var mover: Mover = try .init(gpa, stage, default_settings);
    defer mover.deinit(gpa);
    const seen: Seen = mover.seen(stage);
    var fastest: f32 = 0;
    for (0..200) |world| {
        for (0..Rows.travels) |row| {
            var travels: [2]Player.Travel = undefined;
            for (&travels, [2]PlayerSettings{ .{}, .{ .most_speed = 7 } }) |*travel, settings| {
                var player: Player = .{ .world = @intCast(world), .errand_number = @intCast(row) };
                player.travelErrand(settings, seen, @intCast(row));
                travel.* = player.errand.travel;
            }
            const is_a_stop: bool = row % travel_kind_count == @backingInt(TravelKind.stop);
            const as_ever: Vec = if (is_a_stop) travels[0].first_velocity else travels[0].velocity;
            const faster: Vec = if (is_a_stop) travels[1].first_velocity else travels[1].velocity;
            // From 0.6 to 4.5 there, from 0.6 to 7 here.
            const expected: f32 = 0.6 + (length3(as_ever) - 0.6) * (7.0 - 0.6) / (4.5 - 0.6);
            try expectApproxEqAbs(expected, length3(faster), 1.0e-4);
            try expect(@abs(angleAboutYUp(as_ever, faster)) < 1.0e-3);
            try expectEqual(travels[0].frames, travels[1].frames);
            fastest = @max(fastest, length3(faster));
        }
    }
    try expect(fastest > 6.9 and fastest <= 7.001);
    try expect((Recipe{ .player = .{ .most_speed = 0.5 } }).problem() != null);
}

test "robot_stream: to lie or to dance he asks for no way to face, and while he asks the same nothing of it changes" {
    // What a learner is told of an input is held to what a player says at play: an action, and no facing.
    const gpa: Allocator = testing_allocator;
    var made: *TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const lies_and_dances: PlayerSettings = .{ .floor_share = 0.5, .dance_share = 0.4 };
    var stream: *Stream = try .init(gpa, &made.stage, .{ .characters = 6, .player = lies_and_dances });
    defer stream.deinit();
    const frame_count: usize = stream.options.shape.frameCount();
    var still_asked: usize = 0;
    for (0..8) |_| {
        stream.playRound(&.{});
        for (stream.inputs) |inputs| {
            for (inputs[1..frame_count], inputs[0 .. frame_count - 1]) |input, before| {
                if (input.action == .move) {
                    continue;
                }
                try expect(input.aim_direction == null);
                if (input.action == before.action) {
                    try expect(!input.asksAnew(before));
                    still_asked += 1;
                }
            }
        }
    }
    report.print("\n  {d} frames asked to lie or to dance on\n", .{still_asked});
    try expect(still_asked > 1000);
}

test "robot_stream: a row he fell in on his way down is asked for again once he is up, not forgotten" {
    // HE LIES, and has fallen on the way down: the way down is to be asked for again (`Player.again`). First he is
    // asked up, as after every lie; the errand after that is the same way down. Then no more of it.
    const gpa: Allocator = testing_allocator;
    var made: *TestStage = try .init(gpa);
    defer made.deinit(gpa);
    var book: RowBook = try .init(gpa, .of(&made.stage.motions));
    defer book.deinit(gpa);
    var mover: Mover = try .init(gpa, &made.stage, default_settings);
    defer mover.deinit(gpa);
    const seen: Seen = mover.seen(&made.stage);
    const settings: PlayerSettings = .{};
    const way_down: u32 = Rows.ofWayDown(0);
    var player: Player = .{ .world = 0 };
    player.errandOfRow(&made.stage, settings, book, seen, way_down);
    try expect(player.errand == .lie);
    player.again = way_down;
    player.drawErrand(&made.stage, settings, book, seen);
    try expect(player.errand == .travel);
    try expectEqual(@as(?u32, way_down), player.again);
    player.drawErrand(&made.stage, settings, book, seen);
    try expect(player.errand == .lie);
    try expectEqual(@as(?u32, null), player.again);
}

test "robot_stream: a man on his feet goes down once a fall, and not while he may lie" {
    // Decisions of a thirtieth of a second, his head's height a share of a stander's:
    //
    //     asked to    he                                           falls
    //     go          begins on the floor, and gets up             none: he had not been up
    //                 goes down, and stays down for a second       one
    //                 is up again, stoops, goes down               one more, as he goes down
    //     lie         is up, and lies                              none
    //     go          lies on for three seconds, and is up         none: he has four
    //     lie, go     lies on for five seconds                     one, his four seconds over
    const seconds: f32 = 1.0 / 30.0;
    const Stretch = struct {
        height: f32,
        lies: bool = false,
        decisions: u32,
        falls: u32 = 0,
    };
    const stretches = [_]Stretch{
        .{ .height = 0.2, .decisions = 30 },
        .{ .height = 1, .decisions = 30 },
        .{ .height = 0.5, .decisions = 30, .falls = 1 },
        .{ .height = 0.95, .decisions = 10 },
        .{ .height = 0.7, .decisions = 60 },
        .{ .height = 0.5, .decisions = 10, .falls = 1 },
        .{ .height = 1, .decisions = 10 },
        .{ .height = 0.2, .lies = true, .decisions = 60 },
        .{ .height = 0.2, .decisions = 90 },
        .{ .height = 1, .decisions = 60 },
        .{ .height = 0.2, .lies = true, .decisions = 60 },
        .{ .height = 0.2, .decisions = 150, .falls = 1 },
    };
    var footing: Footing = .{};
    for (stretches) |stretch| {
        var falls: u32 = 0;
        for (0..stretch.decisions) |_| {
            falls += @intFromBool(footing.see(stretch.height, stretch.lies, seconds));
        }
        try expectEqual(stretch.falls, falls);
    }
    // AT HIS EPISODE's END he is on his feet if he has been up since he went down, and does not lie as asked. The next
    // begins with nothing known of him.
    try expect(!footing.end());
    _ = footing.see(1, false, seconds);
    try expect(footing.end());
    try expect(!footing.end());
    _ = footing.see(1, false, seconds);
    _ = footing.see(0.2, true, seconds);
    try expect(!footing.end());
}

test "robot_stream: a row fallen in is asked for more, none is asked for more than four times its share, and it fades" {
    const gpa: Allocator = testing_allocator;
    const rows: Rows = .{ .ways_down = 6, .ways_up = 8, .dance_pieces = 9 };
    var book: RowBook = try .init(gpa, rows);
    defer book.deinit(gpa);
    try expectEqual(@as(usize, 20 + 6 + 8 + 9), rows.count());
    const even_way_up: f32 = 1.0 / 8.0;
    try expectApproxEqAbs(even_way_up, book.weights[rows.ofWayUp(3)], 1.0e-6);
    for (0..100) |_| {
        for (book.seconds) |*seconds| {
            seconds.* += 1;
        }
        book.falls[rows.ofWayUp(3)] += 1;
        book.falls[rows.ofWayUp(4)] += 0.1;
        book.fold();
        for (rows.groups()) |group| {
            var sum: f32 = 0;
            const even_share: f32 = 1 / _f32(group[1] - group[0]);
            for (book.weights[group[0]..group[1]]) |weight| {
                sum += weight;
                try expect(weight > 0.4 * even_share);
            }
            try expectApproxEqAbs(@as(f32, 1), sum, 1.0e-5);
        }
    }
    const often: f32 = book.weights[rows.ofWayUp(3)];
    const seldom: f32 = book.weights[rows.ofWayUp(4)];
    const never: f32 = book.weights[rows.ofWayUp(5)];
    try expect(often > seldom and seldom > never);
    try expect(often > 3 * even_way_up and often <= 4 * even_way_up + 1.0e-6);
    // Never fallen in again, it comes back to its share: half of what was seen goes in 100 rounds, so a thousandth of
    // its 72 falls is left after 1,000.
    for (0..1000) |_| {
        for (book.seconds) |*seconds| {
            seconds.* += 1;
        }
        book.fold();
    }
    try expect(book.weights[rows.ofWayUp(3)] < 1.2 * even_way_up);
    // One travel takes every fall: four times its share, and no more; the others keep the rest between them.
    const worst_travel: usize = 7;
    book.falls[worst_travel] = 10_000;
    book.weigh();
    const even_travel: f32 = 1 / _f32(Rows.travels);
    try expectApproxEqAbs(4 * even_travel, book.weights[worst_travel], 1.0e-6);
    var travel_sum: f32 = 0;
    for (book.weightsOf(0)) |weight| {
        travel_sum += weight;
    }
    try expectApproxEqAbs(@as(f32, 1), travel_sum, 1.0e-5);
    try expectApproxEqAbs((1 - 4 * even_travel) / _f32(Rows.travels - 1), book.weights[0], 1.0e-4);
    // A draw lands in each row as often as its weight says.
    var drawn: [8]f32 = @splat(0);
    for (0..1000) |index| {
        drawn[book.drawn(2, _f32(index) / 1000)] += 0.001;
    }
    for (drawn, book.weightsOf(2)) |share, weight| {
        try expectApproxEqAbs(weight, share, 2.0e-3);
    }
}

/// FRAME `frame` OF THE TAKE IN `bytes`, on Geno, resting on the floor.
fn readTakeFrame(
    gpa: Allocator,
    stage: *const GenoMotions,
    bytes: []const u8,
    frame: usize,
    out_coordinates: []f32,
) !void {
    var take: character_flow.Take = try character_flow.readTake(gpa, bytes, .{});
    defer take.deinit(gpa);
    const first: usize = take.at(frame, 0);
    const turns: []const Quat = take.local_rotations[first..][0..take.skeleton.jointCount()];
    stage.copier.write(turns, take.local_positions[first], out_coordinates);
    var probe: rbt.Data = try .init(gpa, stage.model);
    defer probe.deinit();
    @memcpy(probe.joint_positions, out_coordinates);
    out_coordinates[2] += liftNeeded(stage.model, &probe);
}

test "robot_stream: who strays in the middle of a round goes on from his body there and then, asked as before" {
    // Four characters, a deviation end of half a metre, the first two to go on when they stray. After four decisions
    // the first and the third are shifted 60 cm aside, and the second is tipped over. At the next decision all three
    // have lost their reference. The third is put back on his, and so is the second, who fell. The first is where he
    // was, and the rest of his slot is played again from there: the frames he has left behind stay, and so does all
    // that was asked. Nothing changes in the other three slots. A decision later he is beside his reference.
    const gpa: Allocator = testing_allocator;
    var made: *TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const model: *rbt.Model = &made.imported.model;
    const characters: usize = 4;
    var stream: *Stream = try .init(gpa, &made.stage, .{
        .characters = characters,
        .body_starts = .{ .share = 0 },
    });
    defer stream.deinit();
    const width: usize = made.stage.coordinateCount();
    const slot_length: usize = stream.options.shape.frameCount() * width;
    const clips: []*const dance.Clip = try stream.clipPointers(gpa);
    defer gpa.free(clips);
    var task: track.Task = geno.tracking_task;
    task.termination_rule = .super_mimic_fall;
    task.termination.grace_steps = 0;
    task.drift_end = 0.5;
    const fleet: *track.Fleet = try .init(gpa, model, clips, .{
        .envs = characters,
        .capacity = 4,
        .decide_every = 2,
        .limb_stiffness = true,
        .command = .pose,
        .task = task,
        .body_names = made.imported.names,
        .clip_assignment = .by_character,
        .slots = true,
    });
    defer fleet.deinit();
    // Each holds the pose he began in.
    const actions: []f32 = try gpa.dupe(f32, fleet.previous_actions);
    defer gpa.free(actions);
    @memcpy(fleet.goes_on, &[characters]bool{ true, true, false, false });
    for (0..4) |_| {
        _ = fleet.step(actions);
        stream.answerStrayed(fleet);
    }
    try expectEqual(@as(usize, 0), fleet.slotLosses().len);
    const tip: []f32 = try gpa.alloc(f32, model.dof_count);
    defer gpa.free(tip);
    @memset(tip, 0);
    tip[3] = 0.5 * pi;
    rbt.integratePos(model, fleet.data[1].joint_positions, tip, 1);
    fleet.data[0].joint_positions[0] += 0.6;
    fleet.data[2].joint_positions[0] += 0.6;
    for (fleet.data[0..3]) |*moved| {
        rbt.forward(model, moved);
    }
    const slots_before: []f32 = try gpa.alloc(f32, characters * slot_length);
    defer gpa.free(slots_before);
    for (stream.clips, 0..) |clip, character| {
        @memcpy(slots_before[character * slot_length ..][0..slot_length], clip.targets);
    }
    const asked: []CharacterInput = try gpa.dupe(CharacterInput, stream.inputs[0]);
    defer gpa.free(asked);

    _ = fleet.step(actions);
    try expectEqualSlices(bool, &.{ true, true, true, false }, fleet.dones);
    try expect(fleet.fallen[1]);
    try expectEqualSlices(bool, &.{ true, false, false, false }, fleet.went_on);
    for ([_]usize{ 1, 2 }) |put_back| {
        const his_reference: []const f32 = stream.clips[put_back].pose(fleet.frame[put_back]);
        try expect(@abs(fleet.data[put_back].joint_positions[0] - his_reference[0]) < 0.01);
    }
    const now: usize = fleet.frame[0];
    try expectEqual(SlotShape.present + 10, now);
    stream.answerStrayed(fleet);

    const slot: dance.Clip = stream.clips[0];
    const body: []const f32 = fleet.data[0].joint_positions;
    try expectEqualSlices(f32, body, slot.pose(now));
    try expectEqualSlices(f32, slots_before[0 .. (now - 1) * width], slot.targets[0 .. (now - 1) * width]);
    const shifted_by: f32 = body[0] - slots_before[now * width];
    try expect(shifted_by > 0.5);
    for (asked, stream.inputs[0]) |was, is| {
        try expect(std.meta.eql(was, is));
    }
    for (stream.clips[1..], 1..) |clip, character| {
        try expectEqualSlices(f32, slots_before[character * slot_length ..][0..slot_length], clip.targets);
    }
    // The fleet has read the slot's roots again.
    const root_now: Vec = fleet.clip_roots[fleet.clip_root_starts[0] + now].pos;
    try expectApproxEqAbs(body[0], root_now[0], 1.0e-4);
    _ = fleet.step(actions);
    try expect(!fleet.dones[0] and !fleet.went_on[0]);
    const reference_now: []const f32 = slot.pose(fleet.frame[0]);
    const apart: f32 = body[0] - reference_now[0];
    report.print("\n  shifted by {d:.2} m, and {d:.3} m from his reference a decision later\n", .{ shifted_by, apart });
    try expect(@abs(apart) < 0.1);
    const counts: Stream.TurnCounts = stream.takeCounts();
    try expect(std.meta.eql(Stream.TurnCounts{ .answered_midway = 1 }, counts));
}

/// WHAT A LAID SLOT IS JUDGED BY: how deep the deepest sole is in the top under it and how high a standing one is over
/// it, in metres, and how fast his hips are lifted at the most, in m/s.
const LaidMeasures = struct {
    /// How deep a toe joint came into the ground under it, at the most: under the height it stands at.
    deepest: f32 = 0,
    /// In how many frames of how many a toe joint was deeper than 2, 5, 10 and 20 cm.
    deeper_than: [depths.len]usize = @splat(0),
    feet_seen: usize = 0,
    /// How high a standing foot was over the highest place under its sole, at the most; and in how many frames it was
    /// higher than 2, 5, 10 and 20 cm.
    highest_standing: f32 = 0,
    stands_higher_than: [depths.len]usize = @splat(0),
    fastest_lift: f32 = 0,
    standing_frames: usize = 0,
    steps_met: f32 = 0,

    const depths = [_]f32{ 0.02, 0.05, 0.1, 0.2 };
    /// A toe joint's height where its foot stands, in metres.
    const toe_height: f32 = 0.036;

    /// The lowest and the highest the ground is within a centimetre of a place: one that near a step's face, on the one
    /// side or the other, is neither in the step nor over the edge.
    fn topsNear(ground: robot_ground.Ground, place: Vec) robot_ground.Tops {
        var lowest: f32 = ground.topUnder(place);
        var highest: f32 = lowest;
        for ([4]Vec{ vec(1, 1, 0), vec(1, -1, 0), vec(-1, 1, 0), vec(-1, -1, 0) }) |corner| {
            const top: f32 = ground.topUnder(place + splat(0.01) * corner);
            lowest = @min(lowest, top);
            highest = @max(highest, top);
        }
        return .{ .lowest = lowest, .highest = highest };
    }

    /// The highest the ground is under a sole, from the heel behind `ankle` to `ball`, looked at every 2 cm.
    fn highestUnder(ground: robot_ground.Ground, ankle: Vec, ball: Vec) f32 {
        const heel: Vec = ankle + splat(0.3) * (ankle - ball);
        var highest: f32 = topsNear(ground, ball).highest;
        for (0..12) |place| {
            const share: Vec = splat(_f32(place) / 11);
            highest = @max(highest, topsNear(ground, heel + share * (ball - heel)).highest);
        }
        return highest;
    }

    /// Of the frames of `laid` from `first` on, whose motion was `made` on a flat floor.
    fn see(
        measures: *LaidMeasures,
        model: *const rbt.Model,
        toes: [2]usize,
        ankles: [2]usize,
        ground: robot_ground.Ground,
        made: dance.Clip,
        laid: dance.Clip,
        first: usize,
        probe: *rbt.Data,
    ) void {
        for (first..laid.frame_count) |frame| {
            const lift: f32 = laid.pose(frame)[2] - made.pose(frame)[2];
            const lift_before: f32 = laid.pose(frame - 1)[2] - made.pose(frame - 1)[2];
            measures.fastest_lift = @max(measures.fastest_lift, @abs(lift - lift_before) / frame_seconds);
            measures.steps_met = @max(measures.steps_met, @abs(lift));
            for (toes, ankles) |toe, ankle| {
                poseOf(model, probe, made.pose(frame - 1));
                const before: Vec = probe.body_positions[toe];
                poseOf(model, probe, made.pose(frame));
                const on_the_floor: Vec = probe.body_positions[toe];
                poseOf(model, probe, laid.pose(frame));
                const on_land: Vec = probe.body_positions[toe];
                const speed: f32 = zm.distance(on_the_floor, before) / frame_seconds;
                const over_its_top: f32 = on_land[2] - topsNear(ground, on_land).lowest;
                const deep: f32 = @min(on_the_floor[2], toe_height) - over_its_top;
                measures.deepest = @max(measures.deepest, deep);
                measures.feet_seen += 1;
                for (&measures.deeper_than, depths) |*count, depth| {
                    count.* += @intFromBool(deep > depth);
                }
                const stands: bool = speed < 0.1 and on_the_floor[2] < 0.05;
                if (stands) {
                    const under_the_sole: f32 = highestUnder(ground, probe.body_positions[ankle], on_land);
                    const over_it: f32 = on_land[2] - under_the_sole - on_the_floor[2];
                    measures.standing_frames += 1;
                    measures.highest_standing = @max(measures.highest_standing, over_it);
                    for (&measures.stands_higher_than, depths) |*count, height| {
                        count.* += @intFromBool(over_it > height);
                    }
                }
            }
        }
    }

    fn poseOf(model: *const rbt.Model, probe: *rbt.Data, coordinates: []const f32) void {
        @memcpy(probe.joint_positions, coordinates);
        rbt.kinematics(model, probe);
    }
};

test "robot_stream: a slot laid on a flat place is the slot itself, and on steps each foot stands on its own" {
    const gpa: Allocator = testing_allocator;
    var made: *TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const figure: robot_climb.Figure = made.stage.figure();
    const width: usize = made.stage.coordinateCount();
    const toes: [2]usize = .{
        track.bodyIndexByName(made.imported.names, "LeftToeBase").?,
        track.bodyIndexByName(made.imported.names, "RightToeBase").?,
    };
    const ankles: [2]usize = .{
        track.bodyIndexByName(made.imported.names, "LeftFoot").?,
        track.bodyIndexByName(made.imported.names, "RightFoot").?,
    };
    const characters: usize = 6;
    const walks: PlayerSettings = .{ .floor_share = 0, .dance_share = 0 };
    var stream: *Stream = try .init(gpa, &made.stage, .{ .characters = characters, .player = walks });
    defer stream.deinit();
    const hills: robot_ground.Hills = .{};
    const heights: []f32 = try hills.make(gpa);
    defer gpa.free(heights);
    const field: robot_ground.Field = .{ .side_bits = hills.side_bits, .heights = heights };
    var probe: rbt.Data = try .init(gpa, made.stage.model);
    defer probe.deinit();
    var laid: dance.Clip = try emptyClip(gpa, stream.clips[0].frame_count, width);
    defer laid.deinit();
    var measures: LaidMeasures = .{};
    const kept: usize = stream.options.shape.keptFrames();
    var climbers: [characters]Climber = @splat(.{});
    var climbers_on_the_flat: [characters]Climber = @splat(.{});
    for (0..12) |_| {
        stream.playRound(&.{});
        for (stream.clips, &climbers, &climbers_on_the_flat, 0..) |clip, *climber, *climber_on_the_flat, character| {
            const flat: robot_ground.Ground = .{ .field = field, .place = .{ .base = 0 } };
            for (kept..clip.frame_count) |frame| {
                const out_pose: []f32 = laid.targets[frame * width ..][0..width];
                climber_on_the_flat.lay(figure, flat, frame_seconds, clip.pose(frame), out_pose);
                try expectEqualSlices(f32, clip.pose(frame), out_pose);
            }
            const shift: robot_ground.Column = .{ @intCast(11 * character), @intCast(17 * character) };
            const ground: robot_ground.Ground = .{ .field = field, .place = .{ .shift = shift, .steepness = 1 } };
            const has_just_begun: bool = climber.balls_before == null;
            if (has_just_begun) {
                // He begins at the land's height.
                const level: f32 = ground.levelAt(vec(clip.pose(kept)[0], clip.pose(kept)[1], 0));
                climber.* = .{ .hips = .atRest(level), .feet = @splat(.atRest(level)) };
            }
            for (kept..clip.frame_count) |frame| {
                const out_pose: []f32 = laid.targets[frame * width ..][0..width];
                climber.lay(figure, ground, frame_seconds, clip.pose(frame), out_pose);
            }
            const settled: bool = !has_just_begun;
            if (settled) {
                measures.see(made.stage.model, toes, ankles, ground, clip, laid, kept + 1, &probe);
            }
        }
    }
    report.print("\n  laid on steps of 33 cm: {any}\n", .{measures});
    try expect(measures.steps_met > 0.3);
    try expect(measures.standing_frames > 500);
    // A foot grazes a step's face in some frames of a thousand, and stepping down it is late in some of a hundred.
    const grazing: f32 = _f32(measures.deeper_than[0]) / _f32(measures.feet_seen);
    const late: f32 = _f32(measures.stands_higher_than[1]) / _f32(measures.standing_frames);
    try expect(grazing < 0.005);
    try expect(measures.deepest < 0.2);
    try expect(late < 0.02);
    try expect(measures.fastest_lift < 2);
}

test "robot_stream: a body on the land taken down onto the flat floor, and laid again, is where it was" {
    const gpa: Allocator = testing_allocator;
    var made: *TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const model: *const rbt.Model = made.stage.model;
    const figure: robot_climb.Figure = made.stage.figure();
    const width: usize = made.stage.coordinateCount();
    const characters: usize = 8;
    var stream: *Stream = try .init(gpa, &made.stage, .{ .characters = characters });
    defer stream.deinit();
    const hills: robot_ground.Hills = .{};
    const heights: []f32 = try hills.make(gpa);
    defer gpa.free(heights);
    const field: robot_ground.Field = .{ .side_bits = hills.side_bits, .heights = heights };
    const on_land: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(on_land);
    const a_frame_before: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(a_frame_before);
    const taken_down: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(taken_down);
    const laid_again: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(laid_again);
    const velocities: []f32 = try gpa.alloc(f32, model.dof_count);
    defer gpa.free(velocities);
    const velocities_on_the_floor: []f32 = try gpa.alloc(f32, model.dof_count);
    defer gpa.free(velocities_on_the_floor);
    var probe: rbt.Data = try .init(gpa, model);
    defer probe.deinit();
    var farthest: f32 = 0;
    var lifted: f32 = 0;
    for (0..8) |_| {
        stream.playRound(&.{});
        for (stream.clips, 0..) |clip, character| {
            const shift: robot_ground.Column = .{ @intCast(11 * character), @intCast(17 * character) };
            const ground: robot_ground.Ground = .{ .field = field, .place = .{ .shift = shift, .steepness = 1 } };
            const level: f32 = ground.levelAt(vec(clip.pose(20)[0], clip.pose(20)[1], 0));
            var climber: Climber = .{ .hips = .atRest(level), .feet = @splat(.atRest(level)) };
            for (20..50) |frame| {
                @memcpy(a_frame_before, on_land);
                climber.lay(figure, ground, frame_seconds, clip.pose(frame), on_land);
            }
            lifted = @max(lifted, @abs(on_land[2] - clip.pose(49)[2]));
            rbt.differentiatePos(model, velocities, a_frame_before, on_land, frame_seconds);
            const body: BodyState = .{ .positions = on_land, .velocities = velocities };
            climber.takeDown(figure, ground, frame_seconds, body, taken_down, velocities_on_the_floor);
            climber.layAsHeIs(figure, taken_down, laid_again);
            LaidMeasures.poseOf(model, &probe, on_land);
            const places: []Vec = try gpa.dupe(Vec, probe.body_positions);
            defer gpa.free(places);
            LaidMeasures.poseOf(model, &probe, laid_again);
            for (places, probe.body_positions) |place, place_again| {
                farthest = @max(farthest, zm.distance(place, place_again));
            }
        }
    }
    report.print("\n  taken down and laid again: {d:.4} m off at most, lifted {d:.2} m\n", .{ farthest, lifted });
    try expect(lifted > 0.3);
    // A leg asked to be longer than it is gives up some millimetres on the way down.
    try expect(farthest < 0.01);
}

test "robot_stream: the steps grow while those on the land go down hardly more often than those on the flat floor" {
    const growth: Growth = .{ .by = 0.25, .falls_more = 2, .rounds_counted = 4 };
    // As often, or twice as often, it grows; more often, it shrinks; and it stays from 0 to 1.
    try expectEqual(@as(f32, 0.75), growth.next(0.5, .{ .on_the_floor = 0.25, .on_the_land = 0.25 }));
    try expectEqual(@as(f32, 0.75), growth.next(0.5, .{ .on_the_floor = 0.25, .on_the_land = 0.5 }));
    try expectEqual(@as(f32, 0.25), growth.next(0.5, .{ .on_the_floor = 0.25, .on_the_land = 0.625 }));
    try expectEqual(@as(f32, 1), growth.next(0.875, .{ .on_the_floor = 0.25, .on_the_land = 0.25 }));
    try expectEqual(@as(f32, 0), growth.next(0.125, .{ .on_the_floor = 0.25, .on_the_land = 1 }));
    // Nobody on the floor went down: seldom is still allowed on the land.
    try expectEqual(@as(f32, 0.75), growth.next(0.5, .{ .on_the_floor = 0, .on_the_land = 0.015625 }));
    try expectEqual(@as(f32, 0.25), growth.next(0.5, .{ .on_the_floor = 0, .on_the_land = 0.03125 }));
    // EACH ROUND COUNTS A QUARTER, over twenty characters. Five are on the flat floor, and all of them go down; of the
    // fifteen on the land three do. In the next round nobody does.
    var went_down: [20]bool = @splat(false);
    var on_the_floor: usize = 0;
    var on_the_land: usize = 0;
    for (&went_down, 0..) |*goes_down, character| {
        const is_on_the_floor: bool = growth.partFor(character, went_down.len) == 0;
        goes_down.* = is_on_the_floor or on_the_land < 3;
        on_the_floor += @intFromBool(is_on_the_floor);
        on_the_land += @intFromBool(!is_on_the_floor);
    }
    try expectEqual(@as(usize, 5), on_the_floor);
    var going_down: GoingDown = growth.withRound(.{}, &went_down, .{});
    try expectApproxEqAbs(@as(f32, 0.25), going_down.on_the_floor, 1.0e-6);
    try expectApproxEqAbs(@as(f32, 0.05), going_down.on_the_land, 1.0e-6);
    going_down = growth.withRound(going_down, &@as([20]bool, @splat(false)), .{});
    try expectApproxEqAbs(@as(f32, 0.1875), going_down.on_the_floor, 1.0e-6);
    try expectApproxEqAbs(@as(f32, 0.0375), going_down.on_the_land, 1.0e-6);
    // WHOM A FORCE TAKES ALONG IS NOT COUNTED: of forty, half taken along, the first twenty as above and all of the
    // others down, it is as if there were the twenty alone.
    const of_forty: [40]bool = went_down ++ @as([20]bool, @splat(true));
    const half: track.Help = .{ .most_share = 4, .taken_share = 0.5 };
    const by_twenty: GoingDown = growth.withRound(.{}, &went_down, .{});
    try expectEqual(by_twenty, growth.withRound(.{}, &of_forty, half));
}

test "robot_stream: turned over on the land - each goes on from his body there, his leader from it on a flat floor" {
    // FOUR CHARACTERS on Geno's fleet, on stairs: every tread two columns wide, eight steps up and eight down, so that
    // nobody finds a flat place to begin on. For four rounds they are told the input alone: as each begins, the slot
    // one follows is where his body is, and his leader's slot is that body taken down onto a flat floor, over the same
    // place. THE STEPS are a quarter of the field's after the first round; then a quarter more after a round in which
    // everybody kept his feet, and less after one in which somebody on the land did not, each under him as far as his
    // part goes; and the first's floor stays flat. TOLD EVERYTHING for two rounds, nobody is answered in the second:
    // the slot goes on from what its frame 67 held.
    const gpa: Allocator = testing_allocator;
    var made: *TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const model: *rbt.Model = &made.imported.model;
    const characters: usize = 4;
    const growth: Growth = .{
        .begins = 0.25,
        .by = 0.25,
        .rounds_counted = 1,
        .flat_share = 0.01,
        .whole_share = 0,
    };
    var stream: *Stream = try .init(gpa, &made.stage, .{
        .characters = characters,
        .body_starts = .{ .share = 0 },
        .on_land = true,
        .growth = growth,
    });
    defer stream.deinit();
    const side_bits: u5 = 6;
    const side: usize = 1 << side_bits;
    var heights: [side * side]f32 = undefined;
    for (&heights, 0..) |*height, index| {
        const stair: usize = ((index % side) / 2) % 16;
        height.* = robot_ground.column_width * _f32(@min(stair, 16 - stair));
    }
    const clips: []*const dance.Clip = try stream.clipPointers(gpa);
    defer gpa.free(clips);
    var task: track.Task = geno.tracking_task;
    task.termination.grace_steps = 0;
    task.drift_end = 0.5;
    task.ground = .{ .side_bits = side_bits, .heights = &heights };
    const fleet: *track.Fleet = try .init(gpa, model, clips, .{
        .envs = characters,
        .capacity = 4,
        .decide_every = 2,
        .limb_stiffness = true,
        .command = .pose,
        .task = task,
        .body_names = made.imported.names,
        .clip_assignment = .by_character,
        .slots = true,
    });
    defer fleet.deinit();
    stream.standing_height = Stream.standingHeadHeight(fleet);
    try expect(stream.standing_height > 1.3 and stream.standing_height < 1.9);
    const actions: []f32 = try gpa.alloc(f32, characters * fleet.action_width);
    defer gpa.free(actions);
    @memset(actions, 0);
    const shape: SlotShape = stream.options.shape;
    const present: usize = SlotShape.present;
    const width: usize = made.stage.coordinateCount();
    const ahead: []f32 = try gpa.alloc(f32, characters * width);
    defer gpa.free(ahead);
    var farthest_from_his_body: f32 = 0;
    var highest_lift: f32 = 0;
    var wanted: f32 = 0;
    for (0..6) |round| {
        for (0..shape.round_frames / 2) |_| {
            _ = fleet.step(actions);
        }
        for (stream.followed, 0..) |clip, character| {
            @memcpy(ahead[character * width ..][0..width], clip.pose(present + shape.round_frames));
        }
        const somebody_went_down: bool = round == 3;
        @memset(stream.went_down, false);
        stream.went_down[2] = somebody_went_down;
        const change: f32 = if (somebody_went_down) -growth.by else growth.by;
        wanted = if (round == 0) growth.begins else clamp(wanted + change, 0, 1);
        const is_told_nothing: bool = round < 4;
        stream.turnOver(fleet, &@as([characters]bool, @splat(is_told_nothing)), &.{});

        for (fleet.ground_places, 0..) |place, character| {
            try expectEqual(wanted * growth.partFor(character, characters), place.steepness);
        }
        try expectEqual(@as(f32, 0), fleet.ground_places[0].steepness);
        for (stream.followed, stream.clips, fleet.data, 0..) |laid, made_flat, data, character| {
            const his: []const f32 = laid.pose(present);
            const leaders: []const f32 = made_flat.pose(present);
            highest_lift = @max(highest_lift, @abs(his[2] - leaders[2]));
            const nobody_is_answered: bool = round == 5;
            if (nobody_is_answered) {
                try expectEqualSlices(f32, ahead[character * width ..][0..width], his);
                continue;
            }
            if (is_told_nothing) {
                for (data.joint_positions[0..2], leaders[0..2]) |bodys, wanted_the_same| {
                    try expectApproxEqAbs(bodys, wanted_the_same, 1.0e-4);
                }
                // Over a flat floor, from lying to standing: lying on a tread beside a higher one, half a step lower.
                const half_a_step: f32 = 0.5 * robot_ground.column_width * fleet.ground_places[character].steepness;
                try expect(leaders[2] > 0.03 - half_a_step and leaders[2] < 1.1);
                for (his, data.joint_positions) |number, bodys| {
                    farthest_from_his_body = @max(farthest_from_his_body, @abs(number - bodys));
                }
            }
        }
    }
    report.print("\n  turned over on the land: {d:.4} m from his body at the most, lifted by {d:.3} m", .{
        farthest_from_his_body,
        highest_lift,
    });
    try expect(farthest_from_his_body < 0.02);
    try expect(highest_lift > 0.05);
}

test "robot_stream: turned over under a fleet - each goes on, from his body where he is told nothing" {
    // FOUR CHARACTERS on Geno's fleet, their clips the stream's slots. A round of decisions that ask for nothing: they
    // fall about. Then the stream is turned over, all but the third told the input alone in the round to come.
    // THEY are followed from where their bodies are: the slot's present is the body's pose, to the bit. THE THIRD,
    // neither told so nor pushed, is followed from where his slot was: its present is what frame 67 held. Every loss
    // is counted, in all, and the clocks are back on the present. NEXT ROUND they are told everything again. The first
    // has strayed 45 cm from his slot's motion - not lost, half a metre off - and the last has turned 50 degrees from
    // it: they begin on their bodies once more. The second, who walked a metre meanwhile, is a hand's breadth from
    // his: it goes on. The third's goes on too, as far off as the first: he followed it, and no follower is answered.
    // IN THE THIRD ROUND the third is pushed, and his reference slides with him: it is no longer where his slot was
    // written, and he too begins on his body. IN THE FOURTH, told everything, they stray as they did, the third by a
    // hand's breadth, and followers are answered: the first and the last begin on their bodies. IN THE FIFTH each is
    // a hand's breadth from his, the second's pose 20 cm apart from it and the third's 17: from 18 on a leader begins
    // again for his pose, and the second alone begins on his body. WHOEVER DOES is nowhere from his motion then, and it
    // slides with no push of his any more; the others are as far from theirs as they were.
    // THEN EVERY EPISODE THAT HAS JUST BEGUN is begun again on a body fallen limp - here the get-up take's lying frame:
    // he lies where he stood, and his slot is a way up from there, whose first frames keep him down.
    const gpa: Allocator = testing_allocator;
    var made: *TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const model: *rbt.Model = &made.imported.model;
    const characters: usize = 4;
    var stream: *Stream = try .init(gpa, &made.stage, .{
        .characters = characters,
        .body_starts = .{ .share = 0 },
    });
    defer stream.deinit();
    const shape: SlotShape = stream.options.shape;
    const present: usize = SlotShape.present;
    const width: usize = made.stage.coordinateCount();
    const clips: []*const dance.Clip = try stream.clipPointers(gpa);
    defer gpa.free(clips);
    var task: track.Task = geno.tracking_task;
    task.termination.grace_steps = 0;
    task.drift_end = 0.5;
    const fleet: *track.Fleet = try .init(gpa, model, clips, .{
        .envs = characters,
        .capacity = 4,
        .decide_every = 2,
        .limb_stiffness = true,
        .command = .pose,
        .task = task,
        .body_names = made.imported.names,
        .clip_assignment = .by_character,
        .slots = true,
    });
    defer fleet.deinit();
    const actions: []f32 = try gpa.alloc(f32, characters * fleet.action_width);
    defer gpa.free(actions);
    @memset(actions, 0);
    const decisions: usize = shape.round_frames / 2;
    const ahead: []f32 = try gpa.alloc(f32, characters * width);
    defer gpa.free(ahead);
    var told_nothing = [characters]bool{ true, true, false, true };
    // Where they are put as the lone round and the fourth end: so far aside of their slots' motion, turned so far.
    const Strayed = struct { metres: f32, turned_rad: f32 = 0 };
    var strayed_ones = [characters]Strayed{
        .{ .metres = 0.45 },
        .{ .metres = 0.1, .turned_rad = 0.2 },
        .{ .metres = 0.45 },
        .{ .metres = 0.1, .turned_rad = 50.0 * pi / 180.0 },
    };
    const turn: []f32 = try gpa.alloc(f32, model.dof_count);
    defer gpa.free(turn);
    @memset(turn, 0);
    var losses: usize = 0;
    stream.standing_height = Stream.standingHeadHeight(fleet);
    try expect(stream.standing_height > 1.3 and stream.standing_height < 1.9);
    for (0..5) |round| {
        for (0..decisions) |_| {
            _ = fleet.step(actions);
            stream.watchFalls(fleet);
        }
        stream.options.answers_followers = round >= 3;
        const pushes: bool = round == 2;
        if (pushes) {
            fleet.push(2, 1.5, 0.4);
            try expect(fleet.slideWithPush(2, 0.35, 0.1));
        }
        const comes_apart: bool = round == 4;
        if (comes_apart) {
            stream.options.answers_apart_metres = 0.18;
            strayed_ones = @splat(.{ .metres = 0.1 });
            for ([characters]f32{ 0, 0.2, 0.17, 0 }, fleet.quality, fleet.steps) |metres, *quality, *steps| {
                quality.body_position_error = metres * metres;
                steps.* = @max(steps.*, 1);
            }
        }
        const strays: bool = round == 1 or round >= 3;
        if (strays) {
            for (strayed_ones, stream.clips, fleet.data) |strayed, clip, *data| {
                const body: []f32 = data.joint_positions;
                @memcpy(body, clip.pose(present + shape.round_frames));
                body[0] += strayed.metres;
                turn[5] = strayed.turned_rad;
                rbt.integratePos(model, body, turn, 1);
            }
            strayed_ones[2].metres = 0.1;
        }
        try expectEqual(present + shape.round_frames, fleet.frame[0]);
        losses += fleet.slotLosses().len;
        var were_apart: [characters]f32 = undefined;
        for (stream.clips, &were_apart, 0..) |clip, *was_apart, character| {
            @memcpy(ahead[character * width ..][0..width], clip.pose(present + shape.round_frames));
            was_apart.* = fleet.poseApart(character);
        }
        stream.turnOver(fleet, &told_nothing, &.{});
        if (pushes) {
            try expect(!fleet.slideWithPush(2, 0.35, 0.1));
        }
        for (stream.clips, fleet.data, fleet.frame, 0..) |clip, body, frame, character| {
            try expectEqual(_u32(present), frame);
            const is_answered: bool = switch (round) {
                0 => character != 2,
                2 => character == 2,
                4 => character == 1,
                else => character == 0 or character == 3,
            };
            const its_ahead: []const f32 = ahead[character * width ..][0..width];
            const wanted: []const f32 = if (is_answered) body.joint_positions else its_ahead;
            try expectEqualSlices(f32, wanted, clip.pose(present));
            const wanted_apart: f32 = if (is_answered) 0 else were_apart[character];
            try expectEqual(wanted_apart, fleet.poseApart(character));
        }
        told_nothing = @splat(false);
    }
    try expect(losses > 0);
    const counts: Stream.TurnCounts = stream.takeCounts();
    try expect(counts.turns == 5 and counts.answered == 9 and counts.lost == losses);
    try expect(counts.answered_midway == 0 and counts.begun_on_bodies == 0 and counts.lost_by_other == 0);
    // Commanded to a pose nobody stands in, they lose their references; and nobody but motion matching leads them.
    const watched_seconds: f32 = counts.behind_matching.seconds + counts.after_a_push.seconds;
    const played_seconds: f32 = _f32(5 * characters * decisions) * 2 * frame_seconds;
    try expect(counts.behind_matching.lost > 0 and watched_seconds > 1 and watched_seconds < played_seconds);
    try expect(std.meta.eql(FallCount{}, counts.behind_other));
    var falls: f32 = 0;
    for (stream.book.falls) |row_falls| {
        falls += row_falls;
    }
    // Each fades a little with every round after its own.
    try expect(falls > 0.97 * _f32(losses) and falls < _f32(losses));

    // The bodies fallen limp.
    var lying: rbt.Data = try .init(gpa, model);
    defer lying.deinit();
    const way_up: matched_character.WayUp = made.stage.motions.ways_up.items[0];
    try readTakeFrame(gpa, &made.stage, assets.fall_and_get_up_bvh.bytes(), way_up.rise, lying.joint_positions);
    @memset(lying.joint_velocities, 0);
    lying.joint_positions[2] += 0.01;
    const limp_falls = [_]track.FallenPose{
        .{ .positions = lying.joint_positions, .velocities = lying.joint_velocities, .clip = 0, .frame = 0 },
    };
    stream.options.body_starts = .{ .share = 1, .left_share = 0, .most_at_once = 1 };
    var stood_at: [characters][2]f32 = undefined;
    for (&stood_at, fleet.data, 0..) |*place, body, character| {
        fleet.restart(character);
        place.* = body.joint_positions[0..2].*;
    }
    stream.turnOver(fleet, &told_nothing, &limp_falls);
    try expectEqual(_u32(characters), stream.takeCounts().begun_on_bodies);
    for (stream.clips, fleet.data, fleet.start_kinds, stood_at) |clip, body, kind, place| {
        try expectEqual(rbt.StartKind.fallen, kind);
        try expectEqualSlices(f32, &place, body.joint_positions[0..2]);
        try expectEqualSlices(f32, lying.joint_positions[2..], body.joint_positions[2..]);
        try expectEqualSlices(f32, body.joint_positions, clip.pose(present));
        try expect(clip.pose(present + 12)[2] < 0.35);
    }
}
