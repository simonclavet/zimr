//! matched_character - THE MOTION MATCHING CHARACTER THAT DOES WHAT GAMEPLAY ASKS (robotgpu_plan.md v10, 4.2 and 4.3)
//!
//! `MatchedCharacter` takes a `CharacterInput` a frame and plays it on motion matching's controller: he travels as the
//! stick asks, lies down on the side asked, gets up - running on where a speed is asked - and dances. He may also be
//! put where a body is, standing, falling or lying (`answerBody`): from there he shows the way on.
//!
//!     Motions            what he can do, read from takes: the travel takes, which are searched; and those only played,
//!                        in stretches - dances, and visits to the floor, cut into WAYS DOWN and WAYS UP
//!     Postures           each frame that is played in stretches, as thirteen joints' places and speeds: the frame a
//!                        body is nearest to, whichever way it is turned about the vertical
//!     MatchedCharacter   what he is doing (`Doing`), and the step that takes him from one thing to the next
//!
//! No physics and no GPU: y up, metres, the takes' own joints. `robot_stream` copies him onto Geno, for a policy to
//! train on and for the lab.

const std = @import("std");
const zm = @import("zm");
const character_flow = @import("character_flow.zig");
const character_input = @import("character_input.zig");
const motion_matching = @import("motion_matching.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const EnumSet = std.EnumSet;
const testing_allocator = std.testing.allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqualDeep = std.testing.expectEqualDeep;
const Random = std.Random;

const Vec = zm.Vec;
const Quat = zm.Quat;
const angleBetween = zm.angleBetween;
const vec = zm.vec;
const splat = zm.splat;
const rotate = zm.rotate;
const rotateAboutYUp = zm.rotateAboutYUp;
const atan2Rad = zm.atan2Rad;
const dot3 = zm.dot3;
const length3 = zm.length3;
const clamp = zm.clamp;
const smootherStep01 = zm.smootherStep01;
const wrapAngleRad = zm.wrapAngleRad;
const yawOfDirectionYUpRad = zm.yawOfDirectionYUpRad;
const degFromRad = zm.degFromRad;
const radFromDeg = zm.radFromDeg;
const inf = zm.inf;
const assertf = zm.assertf;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _u32 = zm._u32;
const _usize = zm._usize;
const tau = zm.tau;

const CharacterInput = character_input.CharacterInput;
const Controller = motion_matching.Controller;
const Database = motion_matching.Database;
const PreparedTake = motion_matching.PreparedTake;
const SearchHeap = motion_matching.SearchHeap;
const Stretch = motion_matching.Stretch;
const TakeRoles = motion_matching.TakeRoles;

// ------------------------------------------------------------------------------------------------------------------
// THE MOTIONS: what each take is for
// ------------------------------------------------------------------------------------------------------------------

/// WHICH SIDE A BODY LIES ON.
pub const Side = enum {
    back,
    front,
    side,

    /// The side a body lies on whose hips face `hips_forward` (unit): up, down, or neither.
    fn ofForward(hips_forward: Vec) Side {
        const faces_up: bool = hips_forward[1] > 0.6;
        const faces_down: bool = hips_forward[1] < -0.6;
        return if (faces_up) .back else if (faces_down) .front else .side;
    }

    /// What asks for it.
    pub fn action(side: Side) CharacterInput.Action {
        return switch (side) {
            .back => .lie_on_back,
            .front => .lie_on_front,
            .side => .lie_on_side,
        };
    }

    /// The side `asked` asks for, null where it asks for no lie.
    pub fn asked(asked_action: CharacterInput.Action) ?Side {
        return switch (asked_action) {
            .lie_on_back => .back,
            .lie_on_front => .front,
            .lie_on_side => .side,
            .move, .dance => null,
        };
    }
};

/// ONE VISIT TO THE FLOOR, in its take's frames: he goes down from `first`, lies from `down` to `rise`, and is on his
/// feet again at `last`.
pub const FloorVisit = struct {
    first: u32,
    down: u32,
    rise: u32,
    last: u32,
    /// Whether its way down, and its way up, are among those the character takes.
    goes_down: bool = true,
    gets_up: bool = true,
};

/// WHAT A TAKE IS FOR.
pub const TakeUse = union(enum) {
    /// Searched as he travels.
    travel,
    /// Danced: from the frame that fits him best, on to its end.
    dance,
    /// Gone down by, and got up by.
    floor: FloorVisit,
};

/// A take of the character's motions: its file's name, without its folder or `.bvh`, and what it is for. A list of
/// these is a file of its own (`motions.zon`).
pub const MotionTake = struct {
    name: []const u8,
    use: TakeUse,
    /// So many times as fast as it was captured: `Motions.init` reads it so (`motion_matching.DropChoices.pace`).
    pace: f32 = 1,
};

/// A take's file, read: a BVH on Geno's skeleton, y up, in centimetres.
pub const TakeFile = struct {
    take: MotionTake,
    bytes: []const u8,
};

/// WHO WATCHES THE TAKES AS THEY ARE READ (`Motions.init`): told each one, in order, while its poses are at hand - they
/// are not kept.
pub const TakeWatcher = struct {
    context: *anyopaque,
    takeRead: *const fn (
        context: *anyopaque,
        take: character_flow.Take,
        use: TakeUse,
    ) anyerror!void,
};

/// A WAY DOWN: from his feet to lying still.
pub const WayDown = struct {
    /// Its take, among the database's.
    take: u32,
    first: u32,
    /// The first frame he lies.
    down: u32,
    /// The last frame he lies on `side`: held, for as long as the lie is asked.
    hold: u32,
    side: Side,
    /// How fast he comes into it, in m/s.
    entry_speed: f32,
};

/// A way up that ends faster than this, in m/s, runs on.
const running_on_from: f32 = 1.5;

/// A WAY UP: from lying to his feet.
pub const WayUp = struct {
    take: u32,
    /// He lies on `side` from here to `rise`: he may be taken over at any of these frames.
    from: u32,
    rise: u32,
    last: u32,
    side: Side,
    /// How fast he goes at its end, in m/s.
    exit_speed: f32,

    /// Whether he is off at a run, where the others leave him standing or strolling.
    pub fn runsOn(way: WayUp) bool {
        return way.exit_speed >= running_on_from;
    }
};

/// The dances are counted in pieces of this many frames: ten seconds at 60 a second.
pub const dance_piece_frames: u32 = 600;

/// A TAKE HE DANCES BY, to its last frame. Its pieces are numbered on from the dance before it.
pub const Dance = struct {
    take: u32,
    last: u32,
    first_piece: u32,

    /// The piece that frame `frame` is of.
    pub fn pieceOf(dance: Dance, frame: f64) u32 {
        const whole_frame: u32 = @trunc(@max(frame, 0));
        return dance.first_piece + whole_frame / dance_piece_frames;
    }
};

// ------------------------------------------------------------------------------------------------------------------
// THE POSTURES: which frame a body is nearest to
// ------------------------------------------------------------------------------------------------------------------

/// The joints a posture is read by: the hips, the chest, the head, the elbows, the hands, the knees, the ankles, the
/// toes.
pub const posture_joint_count: usize = 13;

/// A joint's speed counts as the distance it goes in this long: 1 m/s beside 0.2 m.
const posture_velocity_seconds: f32 = 0.2;

/// WHICH JOINTS a take's postures are read by.
const PostureJoints = struct {
    joints: [posture_joint_count]usize,

    /// The joints of `roles`' take, whose parents are `parents`. A take without hands has its chest in their place, and
    /// in the elbows'.
    fn of(roles: TakeRoles, parents: []const i32) PostureJoints {
        const left_hand: usize = roles.hands[0] orelse roles.chest;
        const right_hand: usize = roles.hands[1] orelse roles.chest;
        const left_elbow: usize = if (roles.hands[0]) |hand| _usize(parents[hand]) else roles.chest;
        const right_elbow: usize = if (roles.hands[1]) |hand| _usize(parents[hand]) else roles.chest;
        return .{ .joints = .{
            roles.hips,
            roles.chest,
            roles.head,
            left_elbow,
            right_elbow,
            left_hand,
            right_hand,
            roles.legs[0].shin,
            roles.legs[1].shin,
            roles.legs[0].foot,
            roles.legs[1].foot,
            roles.legs[0].toe,
            roles.legs[1].toe,
        } };
    }
};

/// A POSTURE: each joint's place from the point of the floor under the hips, and its velocity times
/// `posture_velocity_seconds`. The first joint is the hips.
pub const Posture = struct {
    places: [posture_joint_count]Vec,
    velocities: [posture_joint_count]Vec,

    /// The posture of joints at `now` that were at `before` `seconds` earlier.
    pub fn of(
        now: [posture_joint_count]Vec,
        before: [posture_joint_count]Vec,
        seconds: f32,
    ) Posture {
        const under_the_hips: Vec = vec(now[0][0], 0, now[0][2]);
        var posture: Posture = undefined;
        for (&posture.places, &posture.velocities, now, before) |*place, *velocity, there, there_before| {
            place.* = there - under_the_hips;
            velocity.* = (there - there_before) * splat(posture_velocity_seconds / seconds);
        }
        return posture;
    }
};

/// How far apart two postures are, once the second is turned about the vertical to lie on the first as well as it can.
pub const PostureDistance = struct {
    /// The root mean square over the joints, their places and their speeds together, in metres.
    metres: f32,
    /// The turn that was given to the second, in radians.
    turn_rad: f32,
};

/// HOW FAR `other` IS FROM `body` (`PostureDistance`): in closed form. Turned by an angle a, the sum over the joints of
/// |p - R(a) q|^2 is |p|^2 + |q|^2 less twice the heights' part and less twice (C cos a + S sin a), which is least at
/// a = atan2(S, C).
pub fn postureDistance(body: Posture, other: Posture) PostureDistance {
    var squares: f32 = 0;
    var heights: f32 = 0;
    var along: f32 = 0;
    var across: f32 = 0;
    for (body.places ++ body.velocities, other.places ++ other.velocities) |p, q| {
        squares += dot3(p, p) + dot3(q, q);
        heights += p[1] * q[1];
        // `rotateAboutYUp` carries q to (qx cos + qz sin, qy, -qx sin + qz cos).
        along += p[0] * q[0] + p[2] * q[2];
        across += p[0] * q[2] - p[2] * q[0];
    }
    const least_squares: f32 = squares - 2 * heights - 2 * @sqrt(along * along + across * across);
    return .{
        .metres = @sqrt(@max(least_squares, 0) / _f32(posture_joint_count)),
        .turn_rad = atan2Rad(across, along),
    };
}

/// WHAT A FRAME THAT IS PLAYED IN STRETCHES IS PART OF.
pub const PostureKind = enum {
    /// A way down's first third of a second, where he is taken over from his feet.
    entering,
    /// The rest of a way down.
    going_down,
    /// Lying at the end of a way down.
    lying,
    /// Lying at the start of a way up.
    about_to_rise,
    rising,
    dancing,
};

/// How long a way down may be entered for, in frames.
const entry_frames: u32 = 20;

/// Where a posture comes from: a frame of a take, and the way - or the dance's piece - it belongs to.
pub const PostureRow = struct {
    take: u32,
    frame: u32,
    kind: PostureKind,
    way: u32,
    /// The side he lies on at the way's lying end; a dance's says nothing.
    side: Side,
};

/// The posture nearest to a body, and how near.
pub const NearestPosture = struct {
    row: PostureRow,
    metres: f32,
};

/// EVERY FRAME THAT IS PLAYED IN STRETCHES, AS A POSTURE - one in two, 30 a second.
pub const Postures = struct {
    rows: ArrayList(PostureRow) = .empty,
    postures: ArrayList(Posture) = .empty,

    fn deinit(postures: *Postures, gpa: Allocator) void {
        postures.rows.deinit(gpa);
        postures.postures.deinit(gpa);
        postures.* = undefined;
    }

    /// Which rows a search reads.
    pub const Among = struct {
        kinds: EnumSet(PostureKind),
        side: ?Side = null,

        fn holds(among: Among, row: PostureRow) bool {
            const is_of_a_kind: bool = among.kinds.contains(row.kind);
            const is_on_the_side: bool = if (among.side) |side| row.side == side else true;
            return is_of_a_kind and is_on_the_side;
        }
    };

    /// The row nearest to `body` among those, or null: there is none.
    pub fn nearest(postures: Postures, body: Posture, among: Among) ?NearestPosture {
        var best: ?NearestPosture = null;
        for (postures.rows.items, postures.postures.items) |row, posture| {
            if (!among.holds(row)) {
                continue;
            }
            const metres: f32 = postureDistance(body, posture).metres;
            const is_nearer: bool = if (best) |so_far| metres < so_far.metres else true;
            if (is_nearer) {
                best = .{ .row = row, .metres = metres };
            }
        }
        return best;
    }

    /// Of each way among those, its row nearest to `body`, into `out_of_each` - a place a way, null where it has none.
    pub fn nearestOfEach(
        postures: Postures,
        body: Posture,
        among: Among,
        out_of_each: []?NearestPosture,
    ) void {
        @memset(out_of_each, null);
        for (postures.rows.items, postures.postures.items) |row, posture| {
            if (!among.holds(row)) {
                continue;
            }
            const metres: f32 = postureDistance(body, posture).metres;
            const so_far: *?NearestPosture = &out_of_each[row.way];
            const is_nearer: bool = if (so_far.*) |best| metres < best.metres else true;
            if (is_nearer) {
                so_far.* = .{ .row = row, .metres = metres };
            }
        }
    }
};

/// The most ways down, ways up, or pieces of dance.
pub const most_ways: usize = 64;

/// One weight each, all alike: for whoever draws among them all.
const all_alike: [most_ways]f32 = @splat(1);

// ------------------------------------------------------------------------------------------------------------------
// WHAT HE CAN DO
// ------------------------------------------------------------------------------------------------------------------

/// HOW HIS TAKES ARE PREPARED: the anchor and the aim both the hips' own, untilted, which hold as he lies down
/// (`motion_matching.untiltedForward`).
pub const preparation: motion_matching.TakePreparation = .{ .anchor = .steady(.hips), .aim_from = .hips };

/// How long after he touches down a body has settled on the side it will lie on, in frames.
const settling_frames: u32 = 12;

/// How long before it rises a way up may be taken over, in frames: three quarters of a second.
const take_over_frames: u32 = 45;

/// How high the chest is over the lowest joint.
fn chestHeight(joints: [posture_joint_count]Vec) f32 {
    var lowest: f32 = inf(f32);
    for (joints) |joint| {
        lowest = @min(lowest, joint[1]);
    }
    return joints[1][1] - lowest;
}

/// EVERYTHING THE CHARACTER CAN DO: read once, then only read - one of these serves any number of characters.
pub const Motions = struct {
    gpa: Allocator,
    /// The takes, in the order they were given; the travel takes in its first search table, the others in none.
    database: Database,
    ways_down: ArrayList(WayDown) = .empty,
    ways_up: ArrayList(WayUp) = .empty,
    /// The dances, and how many pieces they have together; none given: he cannot dance.
    dances: ArrayList(Dance) = .empty,
    dance_piece_count: u32 = 0,
    postures: Postures = .{},
    posture_joints: PostureJoints,
    /// How high a standing chest is over the lowest joint, in metres: the mean over the first travel take.
    standing_chest_height: f32,

    /// A take already read and prepared off the page's thread (`motion_matching.readDrop` with
    /// `units = .centimetres`, `up = .y_up`, `preparation = matched_character.preparation`), paired with its use.
    pub const ReadingTake = struct {
        take: MotionTake,
        reading: motion_matching.DropReading,
    };

    pub const Error = error{
        /// A take that could not be read as a character.
        UnreadableTake,
        /// No travel take: he could not stand.
        NoTravelTake,
        /// A visit whose frames are not in order, or not in its take; more ways, or pieces of dance, than `most_ways`.
        BadMotionList,
    };

    /// The motions of `files`, every take read and prepared, `watcher` told each. The files' bytes are not kept.
    pub fn init(
        gpa: Allocator,
        files: []const TakeFile,
        watcher: ?TakeWatcher,
    ) !Motions {
        var new_takes: ArrayList(motion_matching.NewTake) = .empty;
        defer new_takes.deinit(gpa);
        var taken_over: bool = false;
        defer {
            if (!taken_over) {
                for (new_takes.items) |*new_take| {
                    new_take.prepared.deinit(gpa);
                }
            }
        }
        var motions: Motions = .{
            .gpa = gpa,
            .database = .{ .features = .{} },
            .posture_joints = undefined,
            .standing_chest_height = 0,
        };
        errdefer {
            motions.ways_down.deinit(gpa);
            motions.ways_up.deinit(gpa);
            motions.dances.deinit(gpa);
            motions.postures.deinit(gpa);
        }
        for (files, 0..) |file, take_index| {
            var reading: motion_matching.DropReading = try motion_matching.readDrop(gpa, file.bytes, .{
                .units = .centimetres,
                .up = .y_up,
                .preparation = preparation,
                .pace = file.take.pace,
            });
            try motions.takeReading(gpa, &new_takes, take_index, file.take, &reading, watcher);
        }
        try motions.finishInit(gpa, new_takes.items);
        taken_over = true;
        return motions;
    }

    /// The motions of `readings`, already read and prepared in background jobs (`init` reads raw bytes inline).
    /// Takes ownership of every `reading` (and frees any remaining readings on error).
    pub fn initFromReadings(
        gpa: Allocator,
        readings: []ReadingTake,
        watcher: ?TakeWatcher,
    ) !Motions {
        var new_takes: ArrayList(motion_matching.NewTake) = .empty;
        defer new_takes.deinit(gpa);
        var taken_over: bool = false;
        defer {
            if (!taken_over) {
                for (new_takes.items) |*new_take| {
                    new_take.prepared.deinit(gpa);
                }
            }
        }
        var consumed: usize = 0;
        errdefer {
            for (readings[consumed..]) |*entry| {
                entry.reading.deinit(gpa);
            }
        }
        var motions: Motions = .{
            .gpa = gpa,
            .database = .{ .features = .{} },
            .posture_joints = undefined,
            .standing_chest_height = 0,
        };
        errdefer {
            motions.ways_down.deinit(gpa);
            motions.ways_up.deinit(gpa);
            motions.dances.deinit(gpa);
            motions.postures.deinit(gpa);
        }
        for (readings, 0..) |*entry, take_index| {
            consumed = take_index + 1;
            try motions.takeReading(gpa, &new_takes, take_index, entry.take, &entry.reading, watcher);
        }
        try motions.finishInit(gpa, new_takes.items);
        taken_over = true;
        return motions;
    }

    fn takeReading(
        motions: *Motions,
        gpa: Allocator,
        new_takes: *ArrayList(motion_matching.NewTake),
        take_index: usize,
        take: MotionTake,
        reading: *motion_matching.DropReading,
        watcher: ?TakeWatcher,
    ) !void {
        const character: *motion_matching.DroppedCharacter = switch (reading.*) {
            .character => |*character| character,
            else => {
                reading.deinit(gpa);
                return error.UnreadableTake;
            },
        };
        defer character.roled.deinit(gpa);
        const is_searched: bool = take.use == .travel;
        new_takes.append(gpa, .{
            .prepared = character.prepared,
            .table = if (is_searched) 0 else null,
        }) catch |err| {
            character.prepared.deinit(gpa);
            return err;
        };
        if (watcher) |told| {
            try told.takeRead(told.context, character.roled.take, take.use);
        }
        motions.posture_joints = .of(character.roled.roles, character.roled.take.skeleton.parents);
        const needs_poses: bool = take.use != .travel or motions.standing_chest_height == 0;
        if (!needs_poses) {
            return;
        }
        var poses: motion_matching.TakePoses = try motion_matching.posesOfTake(gpa, character.roled.take);
        defer poses.deinit(gpa);
        const read: ReadTake = .{
            .index = @intCast(take_index),
            .poses = poses,
            .roles = character.roled.roles,
            .prepared = character.prepared,
        };
        switch (take.use) {
            .travel => motions.standing_chest_height = motions.meanChestHeight(read),
            .dance => try motions.addDance(read),
            .floor => |visit| try motions.addVisit(read, visit),
        }
    }

    fn finishInit(
        motions: *Motions,
        gpa: Allocator,
        new_takes: []const motion_matching.NewTake,
    ) !void {
        const can_stand: bool = motions.standing_chest_height > 0;
        if (!can_stand) {
            return error.NoTravelTake;
        }
        const too_many_ways: bool = motions.ways_down.items.len > most_ways or
            motions.ways_up.items.len > most_ways or motions.dance_piece_count > most_ways;
        if (too_many_ways) {
            return error.BadMotionList;
        }
        try motions.database.addTakes(gpa, new_takes);
    }

    pub fn deinit(motions: *Motions) void {
        const gpa: Allocator = motions.gpa;
        motions.database.deinit(gpa);
        motions.ways_down.deinit(gpa);
        motions.ways_up.deinit(gpa);
        motions.dances.deinit(gpa);
        motions.postures.deinit(gpa);
        motions.* = undefined;
    }

    /// A take being read: its place among the takes, its poses, its joints' roles, and what is kept of it.
    const ReadTake = struct {
        index: u32,
        poses: motion_matching.TakePoses,
        roles: TakeRoles,
        prepared: PreparedTake,

        fn hipsForward(read: ReadTake, frame: usize) Vec {
            const hips_rotation: Quat = read.poses.global_rotations[read.poses.at(frame, read.roles.hips)];
            return rotate(hips_rotation, read.roles.hips_forward);
        }

        fn anchorSpeed(read: ReadTake, frame: usize) f32 {
            return length3(read.prepared.motion.velocities[frame]);
        }
    };

    fn jointsOfFrame(
        motions: *const Motions,
        read: ReadTake,
        frame: usize,
    ) [posture_joint_count]Vec {
        var joints: [posture_joint_count]Vec = undefined;
        for (&joints, motions.posture_joints.joints) |*place, joint| {
            place.* = read.poses.global_positions[read.poses.at(frame, joint)];
        }
        return joints;
    }

    fn meanChestHeight(motions: *const Motions, read: ReadTake) f32 {
        var height_sum: f32 = 0;
        for (0..read.poses.frame_count) |frame| {
            height_sum += chestHeight(motions.jointsOfFrame(read, frame));
        }
        return height_sum / _f32(read.poses.frame_count);
    }

    /// Frame `frame` of `read` added to the postures: one of `kind`, of way `way`.
    fn addPosture(
        motions: *Motions,
        read: ReadTake,
        frame: u32,
        kind: PostureKind,
        way: usize,
        side: Side,
    ) !void {
        const frame_before: usize = frame -| 1;
        const frame_at: usize = frame_before + 1;
        const posture: Posture = .of(
            motions.jointsOfFrame(read, frame_at),
            motions.jointsOfFrame(read, frame_before),
            read.prepared.frame_seconds,
        );
        try motions.postures.rows.append(motions.gpa, .{
            .take = read.index,
            .frame = frame,
            .kind = kind,
            .way = _u32(way),
            .side = side,
        });
        try motions.postures.postures.append(motions.gpa, posture);
    }

    fn addDance(motions: *Motions, read: ReadTake) !void {
        const frame_count: u32 = @intCast(read.poses.frame_count);
        const dance: Dance = .{
            .take = read.index,
            .last = frame_count - 1,
            .first_piece = motions.dance_piece_count,
        };
        try motions.dances.append(motions.gpa, dance);
        motions.dance_piece_count += (frame_count + dance_piece_frames - 1) / dance_piece_frames;
        // He dances on for two seconds at least from wherever he enters it.
        const last_entry: u32 = frame_count -| 120;
        var frame: u32 = 0;
        while (frame < last_entry) : (frame += 2) {
            try motions.addPosture(read, frame, .dancing, dance.pieceOf(_f64(frame)), .side);
        }
    }

    /// `visit`'s way down and its way up, as far as it is taken by them.
    fn addVisit(motions: *Motions, read: ReadTake, visit: FloorVisit) !void {
        const in_order: bool = visit.first < visit.down and visit.down < visit.rise and visit.rise < visit.last;
        const in_the_take: bool = visit.last < read.poses.frame_count;
        if (!in_order or !in_the_take) {
            return error.BadMotionList;
        }
        if (visit.goes_down) {
            const settled: u32 = @min(visit.down + settling_frames, visit.rise);
            const side: Side = .ofForward(read.hipsForward(settled));
            var hold: u32 = settled;
            while (hold < visit.rise and Side.ofForward(read.hipsForward(hold + 1)) == side) {
                hold += 1;
            }
            const way: usize = motions.ways_down.items.len;
            try motions.ways_down.append(motions.gpa, .{
                .take = read.index,
                .first = visit.first,
                .down = visit.down,
                .hold = hold,
                .side = side,
                .entry_speed = read.anchorSpeed(visit.first),
            });
            var frame: u32 = visit.first;
            while (frame <= hold) : (frame += 2) {
                const is_entering: bool = frame < visit.first + entry_frames;
                const is_lying: bool = frame >= visit.down;
                const kind: PostureKind = if (is_entering) .entering else if (is_lying) .lying else .going_down;
                try motions.addPosture(read, frame, kind, way, side);
            }
        }
        if (visit.gets_up) {
            const side: Side = .ofForward(read.hipsForward(visit.rise));
            const earliest: u32 = @max(visit.down, visit.rise -| take_over_frames);
            var from: u32 = visit.rise;
            while (from > earliest and Side.ofForward(read.hipsForward(from - 1)) == side) {
                from -= 1;
            }
            const way: usize = motions.ways_up.items.len;
            try motions.ways_up.append(motions.gpa, .{
                .take = read.index,
                .from = from,
                .rise = visit.rise,
                .last = visit.last,
                .side = side,
                .exit_speed = read.anchorSpeed(visit.last),
            });
            var frame: u32 = from;
            while (frame <= visit.last) : (frame += 2) {
                const lies_still: bool = frame <= visit.rise;
                try motions.addPosture(read, frame, if (lies_still) .about_to_rise else .rising, way, side);
            }
        }
    }

    /// The dance that piece `piece` is of.
    pub fn danceOfPiece(motions: *const Motions, piece: u32) Dance {
        var found: Dance = motions.dances.items[0];
        for (motions.dances.items) |dance| {
            const begins_by_then: bool = dance.first_piece <= piece;
            if (begins_by_then) {
                found = dance;
            }
        }
        return found;
    }
};

// ------------------------------------------------------------------------------------------------------------------
// THE CHARACTER
// ------------------------------------------------------------------------------------------------------------------

/// WHAT HE IS DOING.
pub const Doing = enum {
    travelling,
    going_down,
    lying,
    getting_up,
    dancing,

    /// Whether he lies, or is on his way down or up.
    pub fn isOnTheFloor(doing: Doing) bool {
        return switch (doing) {
            .going_down, .lying, .getting_up => true,
            .travelling, .dancing => false,
        };
    }
};

/// WHICH WAY HE TAKES, WHERE SEVERAL FIT HIM. By default the one that fits him best: at play, and in answer to a body.
/// A player in training, who wants the hard ones met, names a way down, and weighs the ways up and the dances' pieces:
/// drawn, then, among those that fit.
pub const Taste = struct {
    /// The way down taken if it fits, and approached at its own speed until it does.
    way_down: ?u32 = null,
    /// One weight a way up; none: no draw.
    ways_up: []const f32 = &.{},
    /// One weight a piece of the dances; none: no draw.
    dance_pieces: []const f32 = &.{},
    /// What they are drawn by, from 0 up to 1.
    draw: f32 = 0,

    /// ANY DANCE: every piece alike, `draw` picking among those that fit him. Without it he takes the piece that fits
    /// best, and from standing that is always the same one.
    pub fn anyDance(motions: *const Motions, draw: f32) Taste {
        return .{ .dance_pieces = all_alike[0..motions.dance_piece_count], .draw = draw };
    }
};

/// HOW HE GOES FROM ONE THING TO THE NEXT.
pub const Settings = struct {
    /// Motion matching's own.
    controller: motion_matching.ControllerSettings = .{},
    /// A way fits him that is no further from his posture than this, in metres (`PostureDistance`).
    fits_within: f32 = 0.25,
    /// Asked to lie where no way fits, he slows to the nearest one's speed, for this long at most.
    approach_seconds: f32 = 1,
    /// How long each is blended in over.
    down_blend_seconds: f32 = 0.25,
    up_blend_seconds: f32 = 0.4,
    dance_blend_seconds: f32 = 0.3,
    /// How much further a way up may be, in metres, that runs on as he is asked to, or stands as he is asked to.
    run_on_metres: f32 = 0.15,
    /// He is down with his chest under this share of its standing height, and up again over that one.
    down_share: f32 = 0.65,
    up_share: f32 = 0.9,
    /// A body that is down is still falling while its chest comes down faster than this, in m/s.
    falling_speed: f32 = 0.5,
    /// A stand is held where he stands (`MatchedCharacter.controllerSettings`).
    holds_stands: bool = true,
};

/// HOW LITTLE THE TAKES STILL MOVE HIM, in m/s, and turn him, in rad/s, for a stand to be held: wholly up to the first
/// of the two, not at all from the second on. A step in place goes faster, and is left as it is.
const held_speeds = [2]f32{ 0.1, 0.25 };
const held_yaw_rates = [2]f32{ 0.2, 0.5 };

/// A STAND THAT HAS LASTED is held whatever the takes do: from the first of these on, in seconds, and wholly from the
/// second. Takes that know no stand play a slow step's quarter of a second for ever, and he glided on it (Dec 23).
const lasting_seconds = [2]f32{ 1, 1.5 };

/// How far from its place a foot may stand in a stand, in metres (`FeetSettings.unlock_distance`).
const standing_unlock_distance: f32 = 0.06;

/// The share of `amount` that is held: 1 up to the first of `bounds`, 0 from the second on.
fn heldShare(amount: f32, bounds: [2]f32) f32 {
    return 1 - smootherStep01((amount - bounds[0]) / (bounds[1] - bounds[0]));
}

/// HOW LONG THE GAP between a body and the frame it goes on from takes to close, in seconds: a tenth where it is small,
/// a second at most, for a limp heap - so that no joint has to turn much faster than 2.5 rad/s for it, nor the root go
/// much faster than 0.7 m/s.
fn closingSeconds(gap: motion_matching.BodyGap) f32 {
    return clamp(@max(gap.worst_joint_rad / 2.5, gap.root_metres / 0.7), 0.1, 1);
}

/// ONE OF `candidates` - a place a way, null where a way has none: the nearest; or, with `weights`, one a way, drawn
/// among those within `fits_within` - by `draw`, from 0 up to 1 - and the nearest where none is. Null: there is none.
fn chooseAmong(
    candidates: []const ?NearestPosture,
    weights: []const f32,
    draw: f32,
    fits_within: f32,
) ?NearestPosture {
    var nearest: ?NearestPosture = null;
    var weight_sum: f32 = 0;
    for (candidates, 0..) |candidate, way| {
        const found: NearestPosture = candidate orelse continue;
        const is_nearer: bool = if (nearest) |so_far| found.metres < so_far.metres else true;
        if (is_nearer) {
            nearest = found;
        }
        const is_drawn_among: bool = weights.len > 0 and found.metres <= fits_within;
        weight_sum += if (is_drawn_among) weights[way] else 0;
    }
    if (weight_sum <= 0) {
        return nearest;
    }
    var left: f32 = draw * weight_sum;
    var last_drawn: ?NearestPosture = null;
    for (candidates, weights) |candidate, weight| {
        const found: NearestPosture = candidate orelse continue;
        const can_be_drawn: bool = found.metres <= fits_within and weight > 0;
        if (!can_be_drawn) {
            continue;
        }
        last_drawn = found;
        left -= weight;
        if (left < 0) {
            break;
        }
    }
    return last_drawn;
}

/// The most joints a skeleton may have here.
const most_joints: usize = 128;

/// The joints a posture is read by, of the body `pose` on the takes' skeleton.
fn jointsOfBody(motions: *const Motions, pose: motion_matching.BodyPose) [posture_joint_count]Vec {
    const skeleton: character_flow.Skeleton = motions.database.takes.items[0].skeleton;
    const joint_count: usize = skeleton.jointCount();
    assertf(joint_count <= most_joints, @src(), "a skeleton of {d} joints, {d} at most", .{ joint_count, most_joints });
    var local_positions: [most_joints]Vec = undefined;
    var global_positions: [most_joints]Vec = undefined;
    var global_rotations: [most_joints]Quat = undefined;
    @memcpy(local_positions[0..joint_count], skeleton.offsets);
    local_positions[0] = pose.root_position;
    character_flow.forwardKinematics(
        skeleton.parents,
        local_positions[0..joint_count],
        pose.local_rotations,
        global_positions[0..joint_count],
        global_rotations[0..joint_count],
    );
    var joints: [posture_joint_count]Vec = undefined;
    for (&joints, motions.posture_joints.joints) |*place, joint| {
        place.* = global_positions[joint];
    }
    return joints;
}

/// The way the body `pose` faces along the ground: its hips', their tilt undone. The hips are the skeleton's root.
fn forwardOfBody(motions: *const Motions, pose: motion_matching.BodyPose) Vec {
    const roles: TakeRoles = motions.database.takes.items[0].roles;
    const hips_rotation: Quat = pose.local_rotations[roles.hips];
    return motion_matching.untiltedForward(hips_rotation, roles.hips_forward, roles.hips_up);
}

/// THE MOTION MATCHING CHARACTER (this file's head).
pub const MatchedCharacter = struct {
    settings: Settings,
    controller: Controller,
    doing: Doing = .travelling,
    /// Which way down, way up or piece of the dances: what `doing` says.
    way: u32 = 0,
    /// How long he has been asked to lie and has not yet begun to.
    approach_seconds: f32 = 0,
    /// How long he has stood (`isToStand`): 0 while he does not.
    stood_seconds: f32 = 0,
    /// His joints a step ago, and how long that step was: his posture's speeds.
    joints_before: [posture_joint_count]Vec = @splat(splat(0)),
    seconds_before: f32 = 0,

    /// A character standing at the origin, facing +z.
    pub fn init(
        gpa: Allocator,
        motions: *const Motions,
        settings: Settings,
    ) Allocator.Error!MatchedCharacter {
        return .{
            .settings = settings,
            .controller = try Controller.init(gpa, &motions.database, settings.controller),
        };
    }

    pub fn deinit(character: *MatchedCharacter, gpa: Allocator) void {
        character.controller.deinit(gpa);
        character.* = undefined;
    }

    /// This character made as `other` is (`Controller.copyFrom`).
    pub fn copyFrom(character: *MatchedCharacter, other: *const MatchedCharacter) void {
        const own_controller: Controller = character.controller;
        character.* = other.*;
        character.controller = own_controller;
        character.controller.copyFrom(&other.controller);
    }

    /// The way he faces along the ground (unit): his hips', their tilt undone, so that it holds as he lies.
    pub fn forward(character: *const MatchedCharacter, motions: *const Motions) Vec {
        const roles: TakeRoles = motions.database.takes.items[0].roles;
        const hips_rotation: Quat = character.controller.global_rotations[roles.hips];
        return motion_matching.untiltedForward(hips_rotation, roles.hips_forward, roles.hips_up);
    }

    /// ONE STEP OF `seconds`, asked `input`: what he does next is decided (`decide`), then the controller steps.
    /// Allocates nothing. `heap` is the thread's own (`Database.makeSearchHeap`).
    pub fn step(
        character: *MatchedCharacter,
        motions: *const Motions,
        heap: *SearchHeap,
        input: CharacterInput,
        taste: Taste,
        seconds: f32,
    ) void {
        const velocity: Vec = character.decide(motions, input, taste, seconds);
        character.joints_before = character.joints(motions);
        character.seconds_before = seconds;
        const asked: motion_matching.ControlInput = .{
            .velocity = velocity,
            .aim_direction = input.facing(character.forward(motions)),
        };
        character.stood_seconds = if (character.isToStand(velocity)) character.stood_seconds + seconds else 0;
        character.controller.settings = character.controllerSettings(input);
        character.controller.step(&motions.database, heap, asked, seconds);
    }

    /// Whether he is to stand where he is, asked to go at `velocity`: at none, and come to a stop. A body he has just
    /// been put on ends its own motion first.
    fn isToStand(character: *const MatchedCharacter, velocity: Vec) bool {
        const controller: *const Controller = &character.controller;
        const is_asked_to_stand: bool = character.doing == .travelling and length3(velocity) == 0;
        const has_stopped: bool = length3(controller.control_velocity) == 0 and controller.gapClosedShare() == 1;
        return is_asked_to_stand and has_stopped;
    }

    /// THE CONTROLLER's SETTINGS FOR A STEP: `Settings.controller` - and A STAND IS HELD (`Settings.holds_stands`).
    ///
    /// Asked to stand, the search plays the stillest quarter of a second it knows again and again, and what the actor
    /// swayed in it adds up: his hips went a centimetre a second over feet that stayed where they were, and turned by
    /// up to three degrees (Dec 23), until no body could have stood so. So what the takes still move him, once they
    /// hardly do or he has stood for a while, the steering takes back; and what they still turn him, unless he is asked
    /// to face somewhere - then the search brings him there and keeps him there. And a foot that he stopped on out of
    /// its place steps there, instead of staying up to `FeetSettings.unlock_distance` from it.
    fn controllerSettings(
        character: *const MatchedCharacter,
        input: CharacterInput,
    ) motion_matching.ControllerSettings {
        const controller: *const Controller = &character.controller;
        var settings: motion_matching.ControllerSettings = character.settings.controller;
        const is_held: bool = character.settings.holds_stands and character.stood_seconds > 0;
        if (!is_held) {
            return settings;
        }
        settings.feet.unlock_distance = @min(settings.feet.unlock_distance, standing_unlock_distance);
        const steering: *motion_matching.SteeringSettings = &settings.steering;
        const own_velocity: Vec = controller.anchor_velocity - controller.steering_velocity;
        const still_share: f32 = heldShare(length3(own_velocity), held_speeds);
        const lasting_share: f32 = 1 - heldShare(character.stood_seconds, lasting_seconds);
        steering.velocity_share = @max(steering.velocity_share, still_share, lasting_share);
        const asks_no_facing: bool = input.aim_direction == null;
        if (asks_no_facing) {
            // The facing asked is his own: he is there, whatever his hips do about it, and is not to be turned.
            const never: f32 = 1.0e6;
            steering.facing_seconds = never;
            const unturned_share: f32 = still_share * heldShare(@abs(controller.yaw_rate), held_yaw_rates);
            steering.turning_share = @max(unturned_share, lasting_share);
        }
        return settings;
    }

    /// His joints, as a posture reads them.
    fn joints(character: *const MatchedCharacter, motions: *const Motions) [posture_joint_count]Vec {
        var places: [posture_joint_count]Vec = undefined;
        for (&places, motions.posture_joints.joints) |*place, joint| {
            place.* = character.controller.global_positions[joint];
        }
        return places;
    }

    /// His posture now. Before his first step he has no speed.
    fn posture(character: *const MatchedCharacter, motions: *const Motions) Posture {
        const now: [posture_joint_count]Vec = character.joints(motions);
        const has_stepped: bool = character.seconds_before > 0;
        return if (has_stepped) .of(now, character.joints_before, character.seconds_before) else .of(now, now, 1);
    }

    /// WHAT HE DOES NEXT, from what he is doing and what he is asked. Returns the velocity the controller is asked:
    /// the input's own, or, on the way to a way down, that way's.
    fn decide(
        character: *MatchedCharacter,
        motions: *const Motions,
        input: CharacterInput,
        taste: Taste,
        seconds: f32,
    ) Vec {
        const side_asked: ?Side = .asked(input.action);
        const dance_asked: bool = input.action == .dance and motions.dance_piece_count > 0;
        const progress: ?motion_matching.StretchProgress = character.controller.stretchProgress(&motions.database);
        switch (character.doing) {
            .travelling => {
                if (side_asked) |side| {
                    return character.goDown(motions, input, side, taste, seconds);
                }
                character.approach_seconds = 0;
                if (dance_asked) {
                    character.dance(motions, taste);
                }
            },
            .going_down => {
                const way: WayDown = motions.ways_down.items[character.way];
                const frame: f64 = if (progress) |played| played.frame else _f64(way.hold);
                const has_landed: bool = frame >= _f64(way.down);
                if (has_landed) {
                    character.doing = .lying;
                }
            },
            .lying => {
                // Put on a body, he lies only once the gap to it has closed: a way up begun before that would be
                // blended in from where he is not.
                const has_come_to_lie: bool = character.controller.gapClosedShare() == 1;
                const is_to_get_up: bool = side_asked == null and has_come_to_lie;
                if (is_to_get_up) {
                    character.getUp(motions, input, taste);
                }
            },
            .getting_up => {
                const is_up: bool = progress == null;
                if (is_up) {
                    character.doing = .travelling;
                }
            },
            .dancing => {
                if (!dance_asked) {
                    character.controller.endStretch();
                    character.doing = .travelling;
                } else if (progress) |played| {
                    character.way = motions.danceOfPiece(character.way).pieceOf(played.frame);
                } else {
                    character.dance(motions, taste);
                }
            },
        }
        return input.velocity;
    }

    /// HE GOES DOWN on `side`: by the way wished for or, without a wish, the one nearest to him - entered in its first
    /// moments. Until that one fits he comes to its speed - the velocity returned - and once the approach is over he
    /// goes down by the nearest one, whatever the wish.
    fn goDown(
        character: *MatchedCharacter,
        motions: *const Motions,
        input: CharacterInput,
        side: Side,
        taste: Taste,
        seconds: f32,
    ) Vec {
        var of_each: [most_ways]?NearestPosture = undefined;
        const candidates: []?NearestPosture = of_each[0..motions.ways_down.items.len];
        const entries: EnumSet(PostureKind) = .initOne(.entering);
        const body: Posture = character.posture(motions);
        motions.postures.nearestOfEach(body, .{ .kinds = entries, .side = side }, candidates);
        const nearest: NearestPosture = chooseAmong(candidates, &.{}, 0, 0) orelse return input.velocity;
        const wished: NearestPosture = if (taste.way_down) |way| candidates[way] orelse nearest else nearest;
        character.approach_seconds += seconds;
        const fits: bool = wished.metres <= character.settings.fits_within;
        const has_waited: bool = character.approach_seconds > character.settings.approach_seconds;
        if (!fits and !has_waited) {
            const ahead: Vec = character.forward(motions);
            return ahead * splat(motions.ways_down.items[wished.row.way].entry_speed);
        }
        const chosen: NearestPosture = if (fits) wished else nearest;
        const way: WayDown = motions.ways_down.items[chosen.row.way];
        character.approach_seconds = 0;
        character.doing = .going_down;
        character.way = chosen.row.way;
        character.controller.playStretch(&motions.database, .{
            .take = way.take,
            .first_frame = chosen.row.frame,
            .last_frame = way.hold,
            .blend_seconds = character.settings.down_blend_seconds,
            .at_the_end = .hold,
        });
        return input.velocity;
    }

    /// HE GETS UP, from lying: by a way whose lying start fits him - one that runs on where a speed is asked, one that
    /// stays where none is.
    fn getUp(
        character: *MatchedCharacter,
        motions: *const Motions,
        input: CharacterInput,
        taste: Taste,
    ) void {
        var of_each: [most_ways]?NearestPosture = undefined;
        const candidates: []?NearestPosture = of_each[0..motions.ways_up.items.len];
        const lying_starts: EnumSet(PostureKind) = .initOne(.about_to_rise);
        const body: Posture = character.posture(motions);
        motions.postures.nearestOfEach(body, .{ .kinds = lying_starts }, candidates);
        const is_to_run: bool = length3(input.velocity) >= running_on_from;
        for (candidates, motions.ways_up.items) |*candidate, way| {
            const ends_as_asked: bool = way.runsOn() == is_to_run;
            if (candidate.*) |*found| {
                found.metres += if (ends_as_asked) 0 else character.settings.run_on_metres;
            }
        }
        const fits_within: f32 = character.settings.fits_within;
        const chosen: NearestPosture = chooseAmong(candidates, taste.ways_up, taste.draw, fits_within) orelse return;
        const way: WayUp = motions.ways_up.items[chosen.row.way];
        character.doing = .getting_up;
        character.way = chosen.row.way;
        character.controller.playStretch(&motions.database, .{
            .take = way.take,
            .first_frame = chosen.row.frame,
            .last_frame = way.last,
            .blend_seconds = character.settings.up_blend_seconds,
            .at_the_end = .search,
        });
    }

    /// HE DANCES: from the frame of a dance that fits him, on to that dance's end.
    fn dance(character: *MatchedCharacter, motions: *const Motions, taste: Taste) void {
        var of_each: [most_ways]?NearestPosture = undefined;
        const candidates: []?NearestPosture = of_each[0..motions.dance_piece_count];
        const dancing: EnumSet(PostureKind) = .initOne(.dancing);
        const body: Posture = character.posture(motions);
        motions.postures.nearestOfEach(body, .{ .kinds = dancing }, candidates);
        const fits_within: f32 = character.settings.fits_within;
        const chosen: NearestPosture = chooseAmong(candidates, taste.dance_pieces, taste.draw, fits_within) orelse
            return;
        const danced: Dance = motions.danceOfPiece(chosen.row.way);
        character.doing = .dancing;
        character.way = chosen.row.way;
        character.controller.playStretch(&motions.database, .{
            .take = danced.take,
            .first_frame = chosen.row.frame,
            .last_frame = danced.last,
            .blend_seconds = character.settings.dance_blend_seconds,
            .at_the_end = .search,
        });
    }

    /// PUT WHERE A BODY IS (4.3), and asked `input`: his first frame is the body's, moving as it moves, and he goes on
    /// from the frame nearest to it.
    ///   * A BODY THAT IS UP travels on, goes down or dances, as asked.
    ///   * A BODY THAT IS DOWN - lying, or on its way down or up - lies on where a lie is asked, on the side asked if
    ///     it is near, and gets up where none is: from the frame nearest to it, lying at a way up's start or half way
    ///     up one. ONE STILL FALLING (`Settings.falling_speed`) may go down to the floor first. Only that one: put on a
    ///     way down's last frames, a body that lay still was shown to lie on for most of a second before it rose, and
    ///     answered anew every second, as in training, it could be shown to lie there again each time (Dec 22: 16 of 48
    ///     limp falls were put there; 12 of them rose after 45 to 61 frames, 4 not within a round's 66).
    ///   * BETWEEN THE TWO (`Settings.down_share`, `up_share`) it is down where he himself is, whose motion it followed
    ///     until now (`Doing.isOnTheFloor`). What his last ANSWER had found said so until Dec 24: led down and half way
    ///     up without one, a body was shown to stand up within a second, and one answered as it lay and never since was
    ///     shown a way up wherever it stumbled, whatever was asked.
    /// `gap_seconds` says how long the gap between the body and that frame takes to close (`closingSeconds`).
    pub fn answerBody(
        character: *MatchedCharacter,
        motions: *const Motions,
        heap: *SearchHeap,
        body: motion_matching.Body,
        input: CharacterInput,
    ) void {
        const database: *const Database = &motions.database;
        const now: [posture_joint_count]Vec = jointsOfBody(motions, body.now);
        const before: [posture_joint_count]Vec = jointsOfBody(motions, body.before);
        const body_posture: Posture = .of(now, before, body.seconds_between);
        const standing_share: f32 = chestHeight(now) / motions.standing_chest_height;
        const is_low: bool = standing_share < character.settings.down_share;
        const is_high: bool = standing_share > character.settings.up_share;
        const is_down: bool = is_low or (!is_high and character.doing.isOnTheFloor());
        character.approach_seconds = 0;
        const chest_comes_down_at: f32 = (before[1][1] - now[1][1]) / body.seconds_between;
        const is_falling: bool = chest_comes_down_at > character.settings.falling_speed;
        const fall: BodysFall = .{ .is_down = is_down, .is_falling = is_falling };
        const found: ?NearestPosture = character.nearestToBody(motions, body_posture, fall, input.action);
        const nearest: NearestPosture = found orelse {
            const asked: motion_matching.ControlInput = .{
                .velocity = input.velocity,
                .aim_direction = input.facing(forwardOfBody(motions, body.now)),
            };
            const match: ?motion_matching.BodyMatch =
                character.controller.nearestToBody(database, heap, body, asked);
            const has_a_match: bool = match != null;
            assertf(has_a_match, @src(), "answerBody: no travel frame to start from", .{});
            character.doing = .travelling;
            character.way = 0;
            const start: motion_matching.BodyStart = .{ .frame = match.?.take_frame };
            character.controller.startFromBody(database, body, start, closingSeconds(match.?.gap));
            character.keepJoints(before, body.seconds_between);
            return;
        };
        const row: PostureRow = nearest.row;
        character.way = row.way;
        character.doing = switch (row.kind) {
            .entering, .going_down => .going_down,
            .lying => .lying,
            .about_to_rise, .rising => .getting_up,
            .dancing => .dancing,
        };
        const last_frame: u32 = switch (character.doing) {
            .travelling => row.frame,
            .going_down, .lying => motions.ways_down.items[row.way].hold,
            .getting_up => motions.ways_up.items[row.way].last,
            .dancing => motions.danceOfPiece(row.way).last,
        };
        const holds: bool = character.doing == .going_down or character.doing == .lying;
        const stretch: Stretch = .{
            .take = row.take,
            .first_frame = row.frame,
            .last_frame = last_frame,
            .at_the_end = if (holds) .hold else .search,
        };
        const take_frame: motion_matching.TakeFrame = .{ .take = row.take, .frame = row.frame };
        const gap: motion_matching.BodyGap = motion_matching.gapToBody(database, body, take_frame);
        character.controller.startFromBody(database, body, .{ .stretch = stretch }, closingSeconds(gap));
        character.keepJoints(before, body.seconds_between);
    }

    fn keepJoints(
        character: *MatchedCharacter,
        before: [posture_joint_count]Vec,
        seconds: f32,
    ) void {
        character.joints_before = before;
        character.seconds_before = seconds;
    }

    /// How a body stands to the floor (`answerBody`): on it, or on its way there or back; and still falling.
    const BodysFall = struct { is_down: bool, is_falling: bool };

    /// The posture a body goes on from (`answerBody`), or null: it is up, and travels.
    fn nearestToBody(
        character: *const MatchedCharacter,
        motions: *const Motions,
        body: Posture,
        fall: BodysFall,
        action: CharacterInput.Action,
    ) ?NearestPosture {
        const postures: Postures = motions.postures;
        if (Side.asked(action)) |side| {
            const ways_down: EnumSet(PostureKind) = if (fall.is_down)
                .initMany(&.{ .going_down, .lying })
            else
                .initMany(&.{ .entering, .going_down });
            const on_the_side: ?NearestPosture = postures.nearest(body, .{ .kinds = ways_down, .side = side });
            const on_any: ?NearestPosture = postures.nearest(body, .{ .kinds = ways_down });
            const asked: NearestPosture = on_the_side orelse return on_any;
            const is_near_enough: bool = asked.metres <= on_any.?.metres + character.settings.fits_within;
            return if (is_near_enough) asked else on_any;
        }
        if (fall.is_down) {
            const to_his_feet: EnumSet(PostureKind) = if (fall.is_falling)
                .initMany(&.{ .going_down, .about_to_rise, .rising })
            else
                .initMany(&.{ .about_to_rise, .rising });
            return postures.nearest(body, .{ .kinds = to_his_feet });
        }
        const is_to_dance: bool = action == .dance;
        return if (is_to_dance) postures.nearest(body, .{ .kinds = .initOne(.dancing) }) else null;
    }
};

// ------------------------------------------------------------------------------------------------------------------
// TESTS
// ------------------------------------------------------------------------------------------------------------------

const assets = @import("assets");
const report = @import("test_report.zig");

const step_seconds: f32 = 1.0 / 60.0;

/// The repository's visit to the floor, down on his back and up again, by the frames of its file.
const test_visit: FloorVisit = .{ .first = 59, .down = 272, .rise = 545, .last = 779 };

/// The repository's own captures as a character's motions: a walk and a run, one visit to the floor, and five seconds
/// of a dance.
fn testMotions(gpa: Allocator) !Motions {
    const files = [_]TakeFile{
        .{ .take = .{ .name = "walk", .use = .travel }, .bytes = assets.walk_bvh.bytes() },
        .{ .take = .{ .name = "run", .use = .travel }, .bytes = assets.run_bvh.bytes() },
        .{ .take = .{ .name = "floor", .use = .{ .floor = test_visit } }, .bytes = assets.fall_and_get_up_bvh.bytes() },
        .{ .take = .{ .name = "dance", .use = .dance }, .bytes = assets.dance1_300_frames_bvh.bytes() },
    };
    return Motions.init(gpa, &files, null);
}

/// A character's body as a simulated one would be handed to `answerBody`: his pose now, and a step ago.
const TestBody = struct {
    now_rotations: [most_joints]Quat = undefined,
    before_rotations: [most_joints]Quat = undefined,
    now_place: Vec = splat(0),
    before_place: Vec = splat(0),
    joint_count: usize = 0,

    /// Kept after every step: what was now is before.
    fn keep(body: *TestBody, controller: *const Controller) void {
        body.before_rotations = body.now_rotations;
        body.before_place = body.now_place;
        body.joint_count = controller.local_rotations.len;
        @memcpy(body.now_rotations[0..body.joint_count], controller.local_rotations);
        body.now_rotations[0] = controller.global_rotations[0];
        body.now_place = controller.global_positions[0];
    }

    fn asBody(body: *const TestBody) motion_matching.Body {
        return .{
            .now = .{ .root_position = body.now_place, .local_rotations = body.now_rotations[0..body.joint_count] },
            .before = .{
                .root_position = body.before_place,
                .local_rotations = body.before_rotations[0..body.joint_count],
            },
            .seconds_between = step_seconds,
        };
    }
};

/// How far the joint that went farthest went, from `before` to the controller's pose now, in metres.
fn farthestStep(controller: *const Controller, before: []const Vec) f32 {
    var farthest: f32 = 0;
    for (controller.global_positions, before) |there, there_before| {
        farthest = @max(farthest, length3(there - there_before));
    }
    return farthest;
}

test "matched_character: two postures are as far apart as at the best of all turns" {
    var random_source: Random.DefaultPrng = .init(7);
    const random: Random = random_source.random();
    for (0..20) |_| {
        var postures: [2]Posture = undefined;
        for (&postures) |*posture| {
            for (&posture.places, &posture.velocities) |*place, *velocity| {
                place.* = vec(random.floatNorm(f32) * 0.3, random.float(f32), random.floatNorm(f32) * 0.3);
                velocity.* = splat(0.1) * vec(random.floatNorm(f32), random.floatNorm(f32), random.floatNorm(f32));
            }
        }
        const body: Posture = postures[0];
        const other: Posture = postures[1];
        const found: PostureDistance = postureDistance(body, other);
        var least: f32 = inf(f32);
        const turn_count: usize = 720;
        for (0..turn_count) |turn| {
            const angle: f32 = tau * _f32(turn) / _f32(turn_count);
            var squares: f32 = 0;
            for (body.places ++ body.velocities, other.places ++ other.velocities) |p, q| {
                const apart: Vec = p - rotateAboutYUp(q, angle);
                squares += dot3(apart, apart);
            }
            least = @min(least, @sqrt(squares / _f32(posture_joint_count)));
        }
        try expectApproxEqAbs(least, found.metres, 1.0e-3);
        // Turned by the angle it gives, the other is that far away.
        var squares: f32 = 0;
        for (body.places ++ body.velocities, other.places ++ other.velocities) |p, q| {
            const apart: Vec = p - rotateAboutYUp(q, found.turn_rad);
            squares += dot3(apart, apart);
        }
        try expectApproxEqAbs(found.metres, @sqrt(squares / _f32(posture_joint_count)), 1.0e-4);
    }
}

test "matched_character: the frame nearest to a body is found, of all and of each way, of what is asked" {
    const gpa: Allocator = testing_allocator;
    var postures: Postures = .{};
    defer postures.deinit(gpa);
    // Row i holds its hands i metres over the hips: a body that holds them at 2.2 m is nearest to row 2, then 3.
    const Row = struct { kind: PostureKind, way: u32, side: Side };
    const rows = [_]Row{
        .{ .kind = .lying, .way = 0, .side = .back },
        .{ .kind = .lying, .way = 0, .side = .back },
        .{ .kind = .rising, .way = 1, .side = .front },
        .{ .kind = .lying, .way = 1, .side = .front },
        .{ .kind = .lying, .way = 1, .side = .front },
    };
    var body: Posture = .{ .places = @splat(splat(0)), .velocities = @splat(splat(0)) };
    for (rows, 0..) |row, index| {
        body.places[5] = vec(0, _f32(index), 0);
        try postures.postures.append(gpa, body);
        const frame: u32 = @intCast(index);
        const kept: PostureRow = .{ .take = 0, .frame = frame, .kind = row.kind, .way = row.way, .side = row.side };
        try postures.rows.append(gpa, kept);
    }
    body.places[5] = vec(0, 2.2, 0);
    const every_kind: EnumSet(PostureKind) = .full;
    const lying: EnumSet(PostureKind) = .initOne(.lying);
    try expectEqual(@as(u32, 2), postures.nearest(body, .{ .kinds = every_kind }).?.row.frame);
    try expectEqual(@as(u32, 3), postures.nearest(body, .{ .kinds = lying }).?.row.frame);
    try expectEqual(@as(u32, 1), postures.nearest(body, .{ .kinds = lying, .side = .back }).?.row.frame);
    try expect(postures.nearest(body, .{ .kinds = lying, .side = .side }) == null);
    var of_each: [3]?NearestPosture = undefined;
    postures.nearestOfEach(body, .{ .kinds = lying }, &of_each);
    try expectEqual(@as(u32, 1), of_each[0].?.row.frame);
    try expectEqual(@as(u32, 3), of_each[1].?.row.frame);
    try expect(of_each[2] == null);
}

test "matched_character: with weights a way is drawn among those that fit, without them the nearest is taken" {
    const near: PostureRow = .{ .take = 0, .frame = 1, .kind = .entering, .way = 0, .side = .back };
    var far: PostureRow = near;
    far.way = 1;
    var middle: PostureRow = near;
    middle.way = 3;
    const candidates = [_]?NearestPosture{
        .{ .row = near, .metres = 0.1 },
        .{ .row = far, .metres = 0.5 },
        null,
        .{ .row = middle, .metres = 0.2 },
    };
    const weights = [_]f32{ 1, 100, 5, 3 };
    try expectEqual(@as(u32, 0), chooseAmong(&candidates, &.{}, 0.9, 0.25).?.row.way);
    // Of the two that fit, one time in four the first, and three the other: never the far one, however heavy.
    try expectEqual(@as(u32, 0), chooseAmong(&candidates, &weights, 0.24, 0.25).?.row.way);
    try expectEqual(@as(u32, 3), chooseAmong(&candidates, &weights, 0.26, 0.25).?.row.way);
    try expectEqual(@as(u32, 3), chooseAmong(&candidates, &weights, 0.999, 0.25).?.row.way);
    // Where none fits, the nearest.
    try expectEqual(@as(u32, 0), chooseAmong(&candidates, &weights, 0.5, 0.05).?.row.way);
    const none = [_]?NearestPosture{ null, null };
    try expect(chooseAmong(&none, &.{}, 0, 1) == null);
}

test "matched_character: a visit to the floor is a way down and a way up, on the side he lies" {
    const gpa: Allocator = testing_allocator;
    var motions: Motions = try testMotions(gpa);
    defer motions.deinit();
    try expectEqual(@as(usize, 1), motions.ways_down.items.len);
    try expectEqual(@as(usize, 1), motions.ways_up.items.len);
    const way_down: WayDown = motions.ways_down.items[0];
    const way_up: WayUp = motions.ways_up.items[0];
    report.print("\n  down from frame {d} on, lying from {d}, held at {d}, on his {s}, entered at {d:.2} m/s\n", .{
        way_down.first,
        way_down.down,
        way_down.hold,
        @tagName(way_down.side),
        way_down.entry_speed,
    });
    report.print("  up from frame {d}, rising at {d}, up at {d}, from his {s}, leaving at {d:.2} m/s\n", .{
        way_up.from,
        way_up.rise,
        way_up.last,
        @tagName(way_up.side),
        way_up.exit_speed,
    });
    try expectEqual(Side.back, way_down.side);
    try expectEqual(Side.back, way_up.side);
    // He lies on his back to the end of the lie, where the way up takes over.
    try expect(way_down.hold > way_down.down + settling_frames);
    try expect(way_down.hold <= test_visit.rise);
    try expect(way_up.from >= test_visit.rise - take_over_frames and way_up.from < way_up.rise);
    try expect(!way_up.runsOn());
    // Geno's chest stands about 1.2 m over his toes.
    try expectApproxEqAbs(@as(f32, 1.2), motions.standing_chest_height, 0.15);
    try expectEqual(@as(u32, 1), motions.dance_piece_count);
}

test "matched_character: he walks, lies down, gets up, runs and dances as he is asked, and nothing jumps" {
    const gpa: Allocator = testing_allocator;
    var motions: Motions = try testMotions(gpa);
    defer motions.deinit();
    var heap: SearchHeap = try motions.database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var character: MatchedCharacter = try .init(gpa, &motions, .{});
    defer character.deinit(gpa);

    const Asked = struct { seconds: f32, input: CharacterInput, ends: Doing };
    const script = [_]Asked{
        .{ .seconds = 3, .input = .{ .velocity = vec(0, 0, 1.4) }, .ends = .travelling },
        // Two seconds past the end of the capture's own lie.
        .{ .seconds = 11, .input = .{ .action = .lie_on_back }, .ends = .lying },
        .{ .seconds = 6, .input = .{}, .ends = .travelling },
        .{ .seconds = 3, .input = .{ .velocity = vec(3, 0, 0) }, .ends = .travelling },
        .{ .seconds = 3, .input = .{ .action = .dance }, .ends = .dancing },
        .{ .seconds = 2, .input = .{}, .ends = .travelling },
    };
    const joint_count: usize = character.controller.global_positions.len;
    const before: []Vec = try gpa.alloc(Vec, joint_count);
    defer gpa.free(before);
    var fastest: f32 = 0;
    for (script, 0..) |asked, part| {
        const step_count: usize = @trunc(asked.seconds / step_seconds);
        for (0..step_count) |step_index| {
            @memcpy(before, character.controller.global_positions);
            character.step(&motions, &heap, asked.input, .{}, step_seconds);
            const is_the_first: bool = part == 0 and step_index == 0;
            const speed: f32 = farthestStep(&character.controller, before) / step_seconds;
            if (!is_the_first) {
                fastest = @max(fastest, speed);
            }
        }
        const chest: f32 = chestHeight(character.joints(&motions)) / motions.standing_chest_height;
        report.print("  {d}: asked {s}, he ends {s}, his chest at {d:.2} of its height, at {d:.2} m/s\n", .{
            part,
            @tagName(asked.input.action),
            @tagName(character.doing),
            chest,
            length3(character.controller.root_velocity),
        });
        try expectEqual(asked.ends, character.doing);
        const lies: bool = asked.ends == .lying;
        try expect(if (lies) chest < 0.4 else chest > 0.85);
    }
    report.print("  the fastest joint went {d:.1} m/s\n", .{fastest});
    // The fastest goes 4.5 m/s; with no blend into the way down it goes 6.7, and into the dance 7.5.
    try expect(fastest < 6);
}

test "matched_character: asked to stand he stands where he is, his hips over his feet, however long" {
    const gpa: Allocator = testing_allocator;
    var motions: Motions = try testMotions(gpa);
    defer motions.deinit();
    var heap: SearchHeap = try motions.database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    const roles: TakeRoles = motions.database.takes.items[0].roles;
    // How far his hips go over the middle of his toes, and turn, in the last twenty seconds of a stand.
    const Stood = struct { metres: f32, turned_rad: f32 };
    var stood: [2]Stood = undefined;
    for ([_]bool{ false, true }, &stood) |holds_stands, *out_stood| {
        var character: MatchedCharacter = try .init(gpa, &motions, .{ .holds_stands = holds_stands });
        defer character.deinit(gpa);
        const walk: CharacterInput = .{ .velocity = vec(0, 0, 1.2) };
        for (0..2 * 60) |_| {
            character.step(&motions, &heap, walk, .{}, step_seconds);
        }
        const settling_steps: usize = 3 * 60;
        var hips_over_toes: Vec = splat(0);
        var facing_rad: f32 = 0;
        out_stood.* = .{ .metres = 0, .turned_rad = 0 };
        for (0..settling_steps + 20 * 60) |step_index| {
            character.step(&motions, &heap, .{}, .{}, step_seconds);
            const controller: *const Controller = &character.controller;
            const toes: [2]Vec = .{ controller.virtual_toes[0].position, controller.virtual_toes[1].position };
            const hips: Vec = controller.global_positions[roles.hips];
            const over_toes: Vec = hips - (toes[0] + toes[1]) * splat(0.5);
            const facing_now_rad: f32 = yawOfDirectionYUpRad(character.forward(&motions));
            if (step_index == settling_steps) {
                hips_over_toes = over_toes;
                facing_rad = facing_now_rad;
            }
            if (step_index > settling_steps) {
                const gone: Vec = over_toes - hips_over_toes;
                out_stood.metres = @max(out_stood.metres, length3(vec(gone[0], 0, gone[2])));
                out_stood.turned_rad = @max(out_stood.turned_rad, @abs(wrapAngleRad(facing_now_rad - facing_rad)));
            }
        }
        report.print("\n  held {}: his hips go {d:.3} m over his toes, and turn {d:.1} degrees\n", .{
            holds_stands,
            out_stood.metres,
            degFromRad(out_stood.turned_rad),
        });
        // Off again, however long he stood: nothing of the stand is held any more, from his first step on.
        try expect(character.stood_seconds > 20);
        character.step(&motions, &heap, walk, .{}, step_seconds);
        try expectEqual(@as(f32, 0), character.stood_seconds);
        try expectEqualDeep(character.settings.controller, character.controller.settings);
    }
    try expect(stood[1].metres < 0.02);
    try expect(stood[1].turned_rad < radFromDeg(@as(f32, 3)));
    try expect(stood[0].metres > 2 * stood[1].metres);
}

test "matched_character: he comes to rest whatever he stops from, though his takes know no stand" {
    // An actor who walks and one who runs: the stillest quarter of a second of theirs is a slow step's.
    const gpa: Allocator = testing_allocator;
    const files = [_]TakeFile{
        .{ .take = .{ .name = "walk", .use = .travel }, .bytes = assets.walk_bvh.bytes() },
        .{ .take = .{ .name = "run", .use = .travel }, .bytes = assets.run_bvh.bytes() },
    };
    var motions: Motions = try .init(gpa, &files, null);
    defer motions.deinit();
    var heap: SearchHeap = try motions.database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    const hips: usize = motions.database.takes.items[0].roles.hips;
    var farthest: f32 = 0;
    for ([_]f32{ 0.8, 1.2, 1.6, 2.4 }) |speed| {
        for ([_]usize{ 2, 5 }) |walked_seconds| {
            var character: MatchedCharacter = try .init(gpa, &motions, .{});
            defer character.deinit(gpa);
            for (0..walked_seconds * 60) |_| {
                character.step(&motions, &heap, .{ .velocity = vec(0, 0, speed) }, .{}, step_seconds);
            }
            for (0..3 * 60) |_| {
                character.step(&motions, &heap, .{}, .{}, step_seconds);
            }
            const stopped_at: Vec = character.controller.global_positions[hips];
            for (0..10 * 60) |_| {
                character.step(&motions, &heap, .{}, .{}, step_seconds);
            }
            const gone: f32 = length3(character.controller.global_positions[hips] - stopped_at);
            farthest = @max(farthest, gone);
            report.print("\n  {d} s at {d:.1} m/s: then {d:.3} m in ten seconds of standing\n", .{
                walked_seconds, speed, gone,
            });
        }
    }
    try expect(farthest < 0.03);
}

test "matched_character: a stand is held where the takes hardly move him or it lasts, and nothing else is" {
    const gpa: Allocator = testing_allocator;
    var motions: Motions = try testMotions(gpa);
    defer motions.deinit();
    var character: MatchedCharacter = try .init(gpa, &motions, .{});
    defer character.deinit(gpa);
    const unheld: motion_matching.ControllerSettings = character.settings.controller;
    const stand: CharacterInput = .{};
    // He just came to a stop: all that the takes move him and turn him is taken back, and a foot 10 cm off steps.
    character.stood_seconds = step_seconds;
    const held: motion_matching.ControllerSettings = character.controllerSettings(stand);
    try expectEqual(@as(f32, 1), held.steering.velocity_share);
    try expectEqual(@as(f32, 1), held.steering.turning_share);
    try expect(held.feet.unlock_distance < 0.1 and unheld.feet.unlock_distance > 0.1);
    // A step in place takes him along at 0.3 m/s: it is left as it is - and held all the same once he has long stood.
    character.controller.anchor_velocity = vec(0.3, 0, 0);
    const stepping: motion_matching.ControllerSettings = character.controllerSettings(stand);
    try expectEqual(@as(f32, 0), stepping.steering.velocity_share);
    try expectEqual(@as(f32, 0), stepping.steering.turning_share);
    character.stood_seconds = 2;
    const lasting: motion_matching.ControllerSettings = character.controllerSettings(stand);
    try expectEqual(@as(f32, 1), lasting.steering.velocity_share);
    try expectEqual(@as(f32, 1), lasting.steering.turning_share);
    // Asked to face somewhere, the search turns him.
    const facing: CharacterInput = .{ .aim_direction = vec(1, 0, 0) };
    const turning: motion_matching.ControllerSettings = character.controllerSettings(facing);
    try expectEqual(unheld.steering.turning_share, turning.steering.turning_share);
    // What the steering itself moves him is none of the takes'.
    character.stood_seconds = step_seconds;
    character.controller.steering_velocity = character.controller.anchor_velocity;
    const steered: motion_matching.ControllerSettings = character.controllerSettings(stand);
    try expectEqual(@as(f32, 1), steered.steering.velocity_share);
    // While he goes he does not stand, and nothing is held.
    character.stood_seconds = 0;
    try expectEqualDeep(unheld, character.controllerSettings(stand));
    try expect(character.isToStand(splat(0)) and !character.isToStand(vec(0, 0, 1)));
}

test "matched_character: of two dances he dances the one drawn, to its own end, and is put on the one a body dances" {
    const gpa: Allocator = testing_allocator;
    const files = [_]TakeFile{
        .{ .take = .{ .name = "walk", .use = .travel }, .bytes = assets.walk_bvh.bytes() },
        // Twenty seconds, two pieces: the walk once more, as a dance.
        .{ .take = .{ .name = "long", .use = .dance }, .bytes = assets.walk_bvh.bytes() },
        .{ .take = .{ .name = "short", .use = .dance }, .bytes = assets.dance1_300_frames_bvh.bytes() },
    };
    var motions: Motions = try .init(gpa, &files, null);
    defer motions.deinit();
    const long: Dance = motions.danceOfPiece(1);
    const short: Dance = motions.danceOfPiece(2);
    try expectEqual(@as(u32, 3), motions.dance_piece_count);
    try expectEqual(@as(u32, 1), long.take);
    try expectEqual(@as(u32, 2), short.take);
    try expectEqual(@as(u32, 299), short.last);
    try expectEqual(@as(u32, 1), long.pieceOf(700));
    try expectEqual(@as(u32, 2), short.pieceOf(299));

    var heap: SearchHeap = try motions.database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    const asked: CharacterInput = .{ .action = .dance };
    for ([_]Dance{ long, short }, [_][3]f32{ .{ 1, 0, 0 }, .{ 0, 0, 1 } }) |drawn, weights| {
        // Every frame fits him: the weights alone say which is danced.
        var character: MatchedCharacter = try .init(gpa, &motions, .{ .fits_within = 100 });
        defer character.deinit(gpa);
        var body: TestBody = .{};
        const taste: Taste = .{ .dance_pieces = &weights, .draw = 0.5 };
        var begun: u32 = 0;
        var furthest_piece: u32 = 0;
        var frame_before: f64 = inf(f64);
        for (0..720) |_| {
            character.step(&motions, &heap, asked, taste, step_seconds);
            body.keep(&character.controller);
            const progress: ?motion_matching.StretchProgress = character.controller.stretchProgress(&motions.database);
            // Between a dance's end and its next beginning he is on none for a step.
            const played: motion_matching.StretchProgress = progress orelse continue;
            begun += @intFromBool(played.frame < frame_before);
            furthest_piece = @max(furthest_piece, character.way);
            frame_before = played.frame;
            try expectEqual(drawn.take, played.stretch.take);
            // Which piece it is he reads before he steps.
            const is_its_piece: bool = character.way == drawn.pieceOf(played.frame) or
                character.way == drawn.pieceOf(played.frame - 1);
            try expect(is_its_piece);
            try expect(played.frame <= _f64(drawn.last));
        }
        report.print("  take {d}, begun {d} times in 12 s, to piece {d}\n", .{ drawn.take, begun, furthest_piece });
        // The short one is over after five seconds, and begun again; the long one goes on into its second piece.
        try expectEqual(@as(u32, if (drawn.take == long.take) 1 else 2), furthest_piece);
        try expect(drawn.take == long.take or begun >= 3);
        character.answerBody(&motions, &heap, body.asBody(), asked);
        try expectEqual(Doing.dancing, character.doing);
        try expectEqual(drawn.take, motions.danceOfPiece(character.way).take);
    }
    // Any dance: of three pieces that all fit, a third of the draws each.
    for ([_]f32{ 0.1, 0.5, 0.9 }, 0..) |draw, piece| {
        var character: MatchedCharacter = try .init(gpa, &motions, .{ .fits_within = 100 });
        defer character.deinit(gpa);
        character.step(&motions, &heap, asked, .anyDance(&motions, draw), step_seconds);
        try expectEqual(Doing.dancing, character.doing);
        try expectEqual(piece, character.way);
    }
}

test "matched_character: put where a body is, he begins on it - and goes on, lies on or gets up as asked" {
    const gpa: Allocator = testing_allocator;
    var motions: Motions = try testMotions(gpa);
    defer motions.deinit();
    var heap: SearchHeap = try motions.database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var leader: MatchedCharacter = try .init(gpa, &motions, .{});
    defer leader.deinit(gpa);
    var character: MatchedCharacter = try .init(gpa, &motions, .{});
    defer character.deinit(gpa);
    var body: TestBody = .{};

    const Case = struct {
        /// How long the leader has been lying down for, or walking.
        seconds: f32,
        input: CharacterInput,
        asked: CharacterInput,
        first: Doing,
    };
    const walks: CharacterInput = .{ .velocity = vec(0, 0, 1.4) };
    const lies: CharacterInput = .{ .action = .lie_on_back };
    const cases = [_]Case{
        .{ .seconds = 2, .input = walks, .asked = walks, .first = .travelling },
        .{ .seconds = 8, .input = lies, .asked = lies, .first = .lying },
        .{ .seconds = 0.1, .input = lies, .asked = walks, .first = .getting_up },
        .{ .seconds = 8, .input = walks, .asked = walks, .first = .travelling },
    };
    const joint_count: usize = leader.controller.global_positions.len;
    const before: []Vec = try gpa.alloc(Vec, joint_count);
    defer gpa.free(before);
    for (cases) |case| {
        const step_count: usize = @trunc(case.seconds / step_seconds);
        for (0..step_count) |_| {
            leader.step(&motions, &heap, case.input, .{}, step_seconds);
            body.keep(&leader.controller);
        }
        @memcpy(before, leader.controller.global_positions);
        character.answerBody(&motions, &heap, body.asBody(), case.asked);
        const first: Doing = character.doing;
        // He is in the body's posture and moves as it does: what his next way is chosen by.
        const apart: PostureDistance = postureDistance(leader.posture(&motions), character.posture(&motions));
        try expect(apart.metres < 1.0e-3);
        character.step(&motions, &heap, case.asked, .{}, step_seconds);
        const step_away: f32 = farthestStep(&character.controller, before);
        report.print("  asked {s}: he is {s}, and his first step carries a joint {d:.1} mm\n", .{
            @tagName(case.asked.action),
            @tagName(first),
            step_away * 1000,
        });
        try expectEqual(case.first, first);
        // One step on from the body: as far as its own fastest joint goes in a step, and no jump.
        try expect(step_away < 0.08);
        // Eleven seconds on, past the end of any stretch he was put on: he lies on where he was asked to, and is up
        // where he was not.
        for (0..660) |_| {
            character.step(&motions, &heap, case.asked, .{}, step_seconds);
        }
        const lies_on: bool = first == .lying;
        const height: f32 = chestHeight(character.joints(&motions)) / motions.standing_chest_height;
        try expectEqual(if (lies_on) Doing.lying else Doing.travelling, character.doing);
        try expect(if (lies_on) height < 0.4 else height > 0.85);
    }

    // A BODY THAT LIES WITH ITS HEAD TURNED ASIDE, and that is to get up: it does once the gap has closed, and no
    // sooner - a way up begun before was blended in from where he was not, and a falling body turned over at 27 rad/s.
    const head: usize = motions.database.takes.items[0].roles.head;
    for (0..480) |_| {
        leader.step(&motions, &heap, lies, .{}, step_seconds);
        body.keep(&leader.controller);
    }
    const well_aside: Quat = zm.quatFromNormAxisAngle(vec(0, 1, 0), 1);
    for ([_]*[most_joints]Quat{ &body.now_rotations, &body.before_rotations }) |rotations| {
        rotations[head] = zm.qmul(rotations[head], well_aside);
    }
    character.answerBody(&motions, &heap, body.asBody(), lies);
    try expectEqual(Doing.lying, character.doing);
    var frames_lying: usize = 0;
    while (character.doing == .lying and frames_lying < 120) : (frames_lying += 1) {
        character.step(&motions, &heap, walks, .{}, step_seconds);
        const rose_too_soon: bool = character.doing != .lying and character.controller.gapClosedShare() < 1;
        try expect(!rose_too_soon);
    }
    report.print("  asked to get up as he lands, he does {d} frames later\n", .{frames_lying});
    try expectEqual(Doing.getting_up, character.doing);
    try expect(frames_lying > 12 and frames_lying < 30);
    for (0..480) |_| {
        leader.step(&motions, &heap, walks, .{}, step_seconds);
        body.keep(&leader.controller);
    }

    // A BODY THAT NO TAKE HOLDS, its head turned a radian aside: he brings it back, and in no jump - 2.5 rad/s on the
    // whole (`closingSeconds`), under twice that at the fastest.
    const aside: Quat = zm.quatFromNormAxisAngle(vec(0, 1, 0), 1);
    for ([_]*[most_joints]Quat{ &body.now_rotations, &body.before_rotations }) |rotations| {
        rotations[head] = zm.qmul(rotations[head], aside);
    }
    character.answerBody(&motions, &heap, body.asBody(), walks);
    const turned_aside: Quat = character.controller.local_rotations[head];
    try expect(angleBetween(turned_aside, body.now_rotations[head]) < 1.0e-3);
    var fastest_turn: f32 = 0;
    for (0..30) |_| {
        const head_before: Quat = character.controller.local_rotations[head];
        character.step(&motions, &heap, walks, .{}, step_seconds);
        const turned: f32 = angleBetween(character.controller.local_rotations[head], head_before);
        fastest_turn = @max(fastest_turn, turned / step_seconds);
    }
    const brought_back: f32 = angleBetween(character.controller.local_rotations[head], turned_aside);
    report.print("  his head, a radian aside, comes back {d:.2} rad in half a second, at {d:.1} rad/s at most\n", .{
        brought_back,
        fastest_turn,
    });
    try expect(brought_back > 0.8);
    try expect(fastest_turn < 5.5);
}

test "matched_character: between lying and standing a body is down where he was, whatever he found at his last answer" {
    // HE LIES DOWN AND GETS UP and answers nobody meanwhile. His own body, answered at a frame of the way up at which
    // its chest is between the two heights: he goes on getting up from every one of them. THEN he answers a body as he
    // lies, gets up and walks, and answers nobody. One of those bodies, handed to him now, has stumbled: he walks on.
    const gpa: Allocator = testing_allocator;
    var motions: Motions = try testMotions(gpa);
    defer motions.deinit();
    var heap: SearchHeap = try motions.database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    const walks: CharacterInput = .{ .velocity = vec(0, 0, 1.4) };
    const lies: CharacterInput = .{ .action = .lie_on_back };
    var frames_between: usize = 0;
    var half_way_up: TestBody = .{};
    // The first frame whose chest is between the two, then every fifth after it, each on a character of its own.
    var is_over: bool = false;
    while (!is_over) {
        var leader: MatchedCharacter = try .init(gpa, &motions, .{});
        defer leader.deinit(gpa);
        var body: TestBody = .{};
        for (0..480) |_| {
            leader.step(&motions, &heap, lies, .{}, step_seconds);
        }
        try expectEqual(Doing.lying, leader.doing);
        var seen_between: usize = 0;
        while (seen_between <= frames_between) {
            leader.step(&motions, &heap, walks, .{}, step_seconds);
            body.keep(&leader.controller);
            const chest_share: f32 = chestHeight(leader.joints(&motions)) / motions.standing_chest_height;
            const is_low: bool = chest_share < leader.settings.down_share;
            const is_high: bool = chest_share > leader.settings.up_share;
            is_over = leader.doing == .travelling;
            if (is_over) {
                break;
            }
            seen_between += @intFromBool(!is_low and !is_high and leader.doing == .getting_up);
        }
        if (!is_over) {
            half_way_up = body;
            leader.answerBody(&motions, &heap, body.asBody(), walks);
            try expectEqual(Doing.getting_up, leader.doing);
            // Every fifth of them, for time.
            frames_between += 5;
        }
    }
    report.print("  half way up for {d} frames, and he goes on getting up from each fifth\n", .{frames_between});
    try expect(frames_between > 15);

    var leader: MatchedCharacter = try .init(gpa, &motions, .{});
    defer leader.deinit(gpa);
    var body: TestBody = .{};
    for (0..480) |_| {
        leader.step(&motions, &heap, lies, .{}, step_seconds);
        body.keep(&leader.controller);
    }
    leader.answerBody(&motions, &heap, body.asBody(), lies);
    try expectEqual(Doing.lying, leader.doing);
    for (0..660) |_| {
        leader.step(&motions, &heap, walks, .{}, step_seconds);
    }
    try expectEqual(Doing.travelling, leader.doing);
    leader.answerBody(&motions, &heap, half_way_up.asBody(), walks);
    try expectEqual(Doing.travelling, leader.doing);
}

test "matched_character: a body that is down and asked to go is shown its way up at once, unless it still falls" {
    // He goes down, slowly, and at each frame of the way his body is answered twice, asked to walk: stopped where it
    // is, and falling there at three times the bar.
    const gpa: Allocator = testing_allocator;
    var motions: Motions = try testMotions(gpa);
    defer motions.deinit();
    var heap: SearchHeap = try motions.database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var leader: MatchedCharacter = try .init(gpa, &motions, .{});
    defer leader.deinit(gpa);
    var character: MatchedCharacter = try .init(gpa, &motions, .{});
    defer character.deinit(gpa);
    var body: TestBody = .{};
    const walks: CharacterInput = .{ .velocity = vec(0, 0, 1.4) };
    const lies: CharacterInput = .{ .action = .lie_on_back };
    body.keep(&leader.controller);
    var frames_down: usize = 0;
    for (0..480) |_| {
        leader.step(&motions, &heap, lies, .{}, step_seconds);
        body.keep(&leader.controller);
        const chest_share: f32 = chestHeight(leader.joints(&motions)) / motions.standing_chest_height;
        const is_on_the_way: bool = leader.doing == .going_down and chest_share < character.settings.down_share;
        if (!is_on_the_way) {
            continue;
        }
        frames_down += 1;
        var stopped: TestBody = body;
        stopped.before_rotations = stopped.now_rotations;
        stopped.before_place = stopped.now_place;
        character.answerBody(&motions, &heap, stopped.asBody(), walks);
        try expectEqual(Doing.getting_up, character.doing);
        var falling: TestBody = stopped;
        falling.before_place[1] += 3 * character.settings.falling_speed * step_seconds;
        character.answerBody(&motions, &heap, falling.asBody(), walks);
        try expectEqual(Doing.going_down, character.doing);
    }
    report.print("  on his way down {d} frames, his chest under {d:.2} of its height\n", .{
        frames_down,
        character.settings.down_share,
    });
    try expect(frames_down > 100);
}

test "matched_character: initFromReadings matches init for pre-decoded travel takes" {
    const gpa: Allocator = testing_allocator;
    const files = [_]TakeFile{
        .{ .take = .{ .name = "walk", .use = .travel }, .bytes = assets.walk_bvh.bytes() },
        .{ .take = .{ .name = "run", .use = .travel }, .bytes = assets.run_bvh.bytes() },
    };
    var direct: Motions = try .init(gpa, &files, null);
    defer direct.deinit();

    var readings: [files.len]Motions.ReadingTake = undefined;
    var read_count: usize = 0;
    errdefer {
        for (readings[0..read_count]) |*entry| {
            entry.reading.deinit(gpa);
        }
    }
    for (files, 0..) |file, index| {
        readings[index] = .{
            .take = file.take,
            .reading = try motion_matching.readDrop(gpa, file.bytes, .{
                .units = .centimetres,
                .up = .y_up,
                .preparation = preparation,
            }),
        };
        read_count = index + 1;
    }
    var from_readings: Motions = try .initFromReadings(gpa, &readings, null);
    defer from_readings.deinit();

    try expectApproxEqAbs(direct.standing_chest_height, from_readings.standing_chest_height, 1.0e-5);
    try expectEqual(direct.database.takes.items.len, from_readings.database.takes.items.len);
    try expectEqual(direct.database.tables[0].frames.len, from_readings.database.tables[0].frames.len);
    try expectEqual(direct.posture_joints, from_readings.posture_joints);
}
