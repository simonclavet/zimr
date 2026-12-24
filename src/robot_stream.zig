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
//!
//! THE STREAM. A fleet's character tracks the clip in his slot. Between two rounds each slot's last frames, those the
//! policy has already been shown, become its first ones, and the rest are played anew - or, for a character who is
//! told what a game tells and no more, the mover starts again from his simulated body, so that what he is asked to
//! follow is always what motion matching would do from where he really is (D32). Nothing in a slot changes while a
//! round runs. Its first characters may have ANOTHER LEADER (`OtherLeader`): the imaginer they are to follow at play.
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
const motion_matching = @import("motion_matching.zig");
const native_os = @import("native_os.zig");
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
const radFromDeg = zm.radFromDeg;
const assertf = zm.assertf;
const assertUnreachable = zm.assertUnreachable;
const _f32 = zm._f32;
const _u32 = zm._u32;
const _usize = zm._usize;
const pi = zm.pi;
const tau = zm.tau;

const CharacterInput = character_input.CharacterInput;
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
            .probe = try rbt.Data.init(gpa, &imported.model),
        };
        defer reader.probe.deinit();
        errdefer reader.discard();
        var motions: Motions = try .init(gpa, files, .{ .context = &reader, .takeRead = TakeReader.takeRead });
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
        return .{
            .gpa = gpa,
            .motions = motions,
            .model = &imported.model,
            .copier = reader.copier.?,
            .resting_turns = reader.resting_turns,
            .take_names = take_names,
            .take_frames = try reader.frames.toOwnedSlice(gpa),
            .lifts = try reader.lifts.toOwnedSlice(gpa),
        };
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

    /// How many numbers a frame of Geno's coordinates holds.
    pub fn coordinateCount(stage: *const GenoMotions) usize {
        return stage.model.coordinate_count;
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
            const needs: []f32 = try gpa.alloc(f32, take.frame_count);
            defer gpa.free(needs);
            for (needs, 0..) |*need, frame| {
                const first: usize = take.at(frame, 0);
                const turns: []const Quat = take.local_rotations[first..][0..joint_count];
                const pose: []f32 = reader.probe.joint_positions;
                reader.copier.?.write(turns, take.local_positions[first], pose);
                try reader.frames.appendSlice(gpa, pose);
                need.* = @max(liftNeeded(&reader.imported.model, &reader.probe), 0);
            }
            const lifted_as_met: bool = use == .travel;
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
    @memset(residual, 0);
    @memset(residual_body, 0);
    return .{
        .gpa = gpa,
        .frame_count = frame_count,
        .frame_time = frame_seconds,
        .nq = coordinate_count,
        .targets = targets,
        .residual = residual,
        .residual_body = residual_body,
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
        return .{ .heap = heap, .probe = try rbt.Data.init(gpa, stage.model), .velocities = velocities };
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
        return .{ .matched = try MatchedCharacter.init(gpa, &stage.motions, settings) };
    }

    pub fn deinit(mover: *Mover, gpa: Allocator) void {
        mover.matched.deinit(gpa);
        mover.* = undefined;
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

/// How fast a travel is asked, in m/s: a stroll, a walk, a jog, a run.
const paces = [_][2]f32{ .{ 0.6, 1.2 }, .{ 1.2, 2.0 }, .{ 2.0, 3.2 }, .{ 3.2, 4.5 } };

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
        const speed: f32 = player.between(settings, .speed, paces[pace]);
        const turns_left: bool = player.uniform(settings, .side) < 0.5;
        const turned_degrees: f32 = switch (kind) {
            .straight, .stop => player.between(settings, .turn, .{ 0, 10 }),
            .turn => player.between(settings, .turn, .{ 20, 90 }),
            .turn_back => player.between(settings, .turn, .{ 120, 180 }),
            .start => player.between(settings, .turn, .{ 0, 120 }),
        };
        const turn_rad: f32 = radFromDeg(if (turns_left) turned_degrees else -turned_degrees);
        const forward: Vec = seen.forward;
        const place: Vec = seen.place;
        const from_the_middle: Vec = vec(place[0], 0, place[2]);
        const distance: f32 = length3(from_the_middle);
        const is_far: bool = distance > settings.field_radius;
        const ahead: Vec = if (is_far)
            rotateAboutYUp(-from_the_middle / splat(distance), 0.3 * turn_rad)
        else
            rotateAboutYUp(forward, turn_rad);
        const velocity: Vec = ahead * splat(speed);
        const first_seconds: f32 = player.between(settings, .first_length, .{ 0.6, 1.6 });
        const first_frames: u32 = settings.wholeChunks(first_seconds);
        const seconds: f32 = player.between(settings, .length, .{ 0.5, 3 });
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
        if (is_aimed) {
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
    /// Whether a learner's round has been played on the slots (`beginRound`).
    has_begun: bool = false,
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
            .book = try RowBook.init(gpa, .of(&stage.motions)),
            .bodies = try gpa.alloc(?BodyState, count),
            .was_told_nothing = try gpa.alloc(bool, count),
            .start_pose = try gpa.alloc(f32, coordinate_count),
            .footings = try gpa.alloc(Footing, count),
        };
        @memset(stream.bodies, null);
        @memset(stream.was_told_nothing, false);
        @memset(stream.footings, .{});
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
        for (0..warm_up_rounds) |_| {
            stream.playRound(&.{});
        }
        return stream;
    }

    /// Four seconds and a half.
    const warm_up_rounds: usize = 4;

    pub fn deinit(stream: *Stream) void {
        const gpa: Allocator = stream.gpa;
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
        const pointers: []*const dance.Clip = try gpa.alloc(*const dance.Clip, stream.clips.len);
        for (pointers, stream.clips) |*pointer, *clip| {
            pointer.* = clip;
        }
        return pointers;
    }

    /// THE NEXT ROUND PLAYED, between two of the learner's: each slot's last frames made its first, and the rest played
    /// - on from there, or, where `bodies` holds one for the character, from it. `bodies` holds one for every
    /// character, or is empty: none.
    pub fn playRound(stream: *Stream, bodies: []const ?BodyState) void {
        stream.playSlots(bodies, &.{});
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

    /// CHARACTER `character`'s LAST FRAMES MADE THE FIRST OF HIS NEXT ROUND: the poses, what was asked, the rows.
    pub fn keepLastFrames(stream: *Stream, character: usize) void {
        const shape: SlotShape = stream.options.shape;
        const kept: usize = shape.keptFrames();
        const round_frames: usize = shape.round_frames;
        const clip: *dance.Clip = &stream.clips[character];
        const width: usize = clip.nq;
        @memmove(clip.targets[0 .. kept * width], clip.targets[round_frames * width ..][0 .. kept * width]);
        const inputs: []CharacterInput = stream.inputs[character];
        @memmove(inputs[0..kept], inputs[round_frames..][0..kept]);
        const rows: []?u16 = stream.rows[character];
        @memmove(rows[0..kept], rows[round_frames..][0..kept]);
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
        for (fleet.data) |*data| {
            const height: f32 = data.body_positions[head][2];
            var above: usize = 0;
            for (fleet.data) |*other| {
                above += @intFromBool(other.body_positions[head][2] > height);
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
                count.lost += @intFromBool(was_on_his_feet and fleet.failures[character]);
                continue;
            }
            footing.is_pushed = is_pushed;
            const height: f32 = data.body_positions[head][2] / stream.standing_height;
            const frame: usize = @min(fleet.frame[character], inputs.len - 1);
            const goes_down: bool = footing.see(height, inputs[frame].action.isLie(), seconds);
            count.went_down += @intFromBool(goes_down);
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
        stream.beginOnBodies(fleet, limp_falls);
        for (stream.bodies, told_nothing, stream.was_told_nothing, 0..) |*body, is_alone, *was_alone, character| {
            const placement: rbt.ReferencePlacement = fleet.placements[character];
            const is_where_it_was_written: bool = placement.isNone();
            const begins_on_a_body: bool = body.* != null;
            const data: *const rbt.Data = &fleet.data[character];
            const slot_now: []const f32 = stream.clips[character].pose(fleet.frame[character]);
            const may_have_strayed: bool = was_alone.* or stream.options.answers_followers;
            const is_apart: bool = fleet.poseApart(character) > stream.options.answers_apart_metres;
            const has_strayed: bool = may_have_strayed and (is_apart or !isBeside(data.joint_positions, slot_now));
            const is_answered: bool = is_alone or has_strayed or !is_where_it_was_written or begins_on_a_body;
            body.* = if (is_answered)
                .{ .positions = data.joint_positions, .velocities = data.joint_velocities }
            else
                null;
            if (is_answered) {
                fleet.noteReferenceOnBody(character);
            }
            was_alone.* = is_alone;
            stream.turned.answered += @intFromBool(is_answered);
        }
        stream.playRound(stream.bodies);
        fleet.turnSlotsOver();
    }

    /// WHOEVER STRAYED AT THE DECISION JUST TAKEN AND GOES ON (`track.Fleet.went_on`) IS ANSWERED, in the middle of a
    /// round: the rest of his slot is played again from his body, from the moment his clock stands at. What was asked
    /// stays asked, and the frames before that moment stay as they were.
    pub fn answerStrayed(stream: *Stream, fleet: *track.Fleet) void {
        var answered: u32 = 0;
        for (stream.bodies, fleet.went_on, fleet.data) |*body, went_on, *data| {
            body.* = if (went_on)
                .{ .positions = data.joint_positions, .velocities = data.joint_velocities }
            else
                null;
            answered += @intFromBool(went_on);
        }
        if (answered == 0) {
            return;
        }
        stream.playSlots(stream.bodies, fleet.frame);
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
            const pace: [2]f32 = paces[row / travel_kind_count];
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

/// THE STREAM IN A TRAINING RUN's RECIPE (`run.zon`'s `task.stream`). With a `folder`, each character of the training
/// fleet follows a motion matching character of his own, played anew before every round, and the motion's own clips
/// are the judge's alone. Without: clips, as ever.
pub const Recipe = struct {
    /// Where its takes are (`readTakeFolder`), told from the run's folder.
    folder: []const u8 = "",
    player: PlayerSettings = .{},
    body_starts: Stream.BodyStarts = .{},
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
            player.again_share,
            player.long_stand_share,
            starts.share,
            starts.left_share,
            starts.most_at_once,
            recipe.imagined_share,
        };
        for (shares) |share| {
            if (!(share >= 0 and share <= 1)) {
                return "task.stream: player's aimed_share, again_share and long_stand_share, body_starts' share, " ++
                    "left_share and most_at_once, and imagined_share, from 0 to 1";
            }
        }
        if (recipe.imagined_share > 0 and recipe.imaginer.len == 0) {
            return "task.stream.imagined_share: with an imaginer (task.stream.imaginer), who leads them";
        }
        if (!(player.field_radius > 0)) {
            return "task.stream.player.field_radius: in metres, over 0";
        }
        if (recipe.measured_rounds == 0) {
            return "task.stream.measured_rounds: 1 or more";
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
