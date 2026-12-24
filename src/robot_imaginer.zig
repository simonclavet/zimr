//! robot_imaginer - THE MOTION A STICK ASKS FOR, IMAGINED (robotgpu_plan.md 4.23 E, D36)
//!
//! A policy that writes its own motion shuffles: asked to walk, it takes the mean of all the steps it might take, and
//! the mean of a left step and a right one is no step. Handed the next steps of a character who walks, the same policy
//! takes them whole (Dec 23: 1.18 m of 1.19). So the steps are drawn here, by a flow over chunks of motion
//! (`character_flow_kit.ChunkCodeFlow`): from how he stands and moves, and what is asked of him, it draws the next half
//! second at once - one motion out of all that he might do, another each time, never their mean.
//!
//!     what the player asks ----+
//!                              +--> THE FLOW draws a chunk, `chunk_frames` of them; he plays the first few, then it
//!     the frame he is at ------+    draws again from the last one played, on what is asked by then
//!
//! What the flow draws is a CODE of the chunk (`Kept.Code`): an autoencoder's, taught first, or one written by hand,
//! which nobody teaches (`motion_code.MotionCode`): the chunk's cosines, and how much movement there is in them.
//!
//! It is taught by the motion matching character (`robot_stream`), who does what the training's players ask of him:
//! `Tracks` are hours of him, `Table` the same as the flow's frames, and beside each frame what was asked.
//!
//! A FRAME is the kinematic flow's pose vector (`character_flow.PoseLayout`), 30 a second: every joint's turn and its
//! speed, and how the simulation bone - him on the floor, smoothed, facing the way he faces - moves. Where he is in the
//! world is no part of it: `character_flow.PoseFrame` carries that from frame to frame.
//!
//! A policy learns to follow him in training (`Leaders`), where he leads some of a stream's characters.
//!
//! COORDINATES: the flow's and the player's are the game's, y up; Geno's (`Reader.writeCoordinates`) the robot's, z up.

const std = @import("std");
const Io = std.Io;
const zm = @import("zm");
const rbt = @import("robot");
const character_flow = @import("character_flow.zig");
const character_flow_kit = @import("character_flow_kit.zig");
const character_input = @import("character_input.zig");
const codecs = @import("codecs.zig");
const dance = @import("robot_dance.zig");
const geno = @import("robot_geno.zig");
const kit_host = @import("kit_host.zig");
const kit_mlp = @import("kit_mlp.zig");
const matched_character = @import("matched_character.zig");
const motion_code = @import("motion_code.zig");
const motion_matching = @import("motion_matching.zig");
const robot_stream = @import("robot_stream.zig");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const Random = std.Random;
const concat = std.mem.concat;
const BodyState = robot_stream.BodyState;
const CharacterInput = character_input.CharacterInput;
const CodeFlowShape = character_flow_kit.CodeFlowShape;
const Doing = matched_character.Doing;
const FlowAnswers = character_flow_kit.FlowAnswers;
const FlowExamples = character_flow.FlowExamples;
const FlowGoal = character_flow.FlowGoal;
const GenoMotions = robot_stream.GenoMotions;
const HostNetwork = kit_host.HostNetwork;
const HostSkipNetwork = kit_host.HostSkipNetwork;
const Body = motion_code.Body;
const Limbs = motion_code.Limbs;
const MotionCode = motion_code.MotionCode;
const NetworkFile = kit_mlp.NetworkFile;
const PoseFrame = character_flow.PoseFrame;
const PoseStatistics = character_flow.PoseStatistics;
const PreparedTake = character_flow.PreparedTake;
const RootPlace = character_flow.RootPlace;
const SlotShape = robot_stream.SlotShape;
const Stream = robot_stream.Stream;
const TakeRange = character_flow.TakeRange;

const testing_allocator = std.testing.allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqualDeep = std.testing.expectEqualDeep;
const expectError = std.testing.expectError;
const eql = std.mem.eql;

const Vec = zm.Vec;
const Quat = zm.Quat;
const vec = zm.vec;
const dot3 = zm.dot3;
const qmul = zm.qmul;
const quatFromAxisAngle = zm.quatFromAxisAngle;
const rotate = zm.rotate;
const length3 = zm.length3;
const distance = zm.distance;
const degFromRad = zm.degFromRad;
const hypot = zm.hypot;
const acosRad = zm.acosRad;
const splat = zm.splat;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const lerp = zm.lerp;
const golden_ratio = zm.golden_ratio;
const restSpringRate = zm.restSpringRate;
const restSpringShare = zm.restSpringShare;
const assertf = zm.assertf;
const assertUnreachable = zm.assertUnreachable;
const _f32 = zm._f32;
const _i32 = zm._i32;
const _f64 = zm._f64;
const _u32 = zm._u32;

/// THE FLOW's FRAMES COME 30 A SECOND, one a decision of the policy's: every second frame of the stream's.
pub const frames_apart: usize = 2;
pub const frame_seconds: f32 = _f32(frames_apart) * robot_stream.frame_seconds;

/// The numbers that say how lively he dances (`Liveliness`): how lively, and 1 where it is told.
const liveliness_numbers: usize = 2;
const untold_liveliness: [liveliness_numbers]f32 = .{ 0, 0 };
const untold_goal_width: usize = FlowGoal.width + character_input.number_count;

/// The numbers of a frame's goal: the kinematic flow's own, which nothing asks here, the player's, then how lively he
/// dances (`Liveliness`): how lively, and 1 where it is told. An imaginer taught before Dec 24 reads all but those two.
pub const goal_width: usize = untold_goal_width + liveliness_numbers;

/// Of those, how many the kinematic flow has not (`KinematicFlowSettings.goal_input_numbers`).
pub const goal_input_numbers: usize = goal_width - FlowGoal.width;

/// How a track is read as the flow's frames: the reference's windows (`character_flow.Preparation`), as long in seconds
/// at half its rate; and the way he faces untilted, for he lies down.
pub const track_preparation: character_flow.Preparation = .{
    .position_window = 15,
    .direction_window = 31,
    .direction_reading = .untilted,
    .contact_vote_frames = 3,
};

/// How a body is read as one of them, nothing known of its past: nothing smoothed.
const body_preparation: character_flow.Preparation = .{
    .position_window = 1,
    .direction_window = 1,
    .polynomial_order = 0,
    .direction_reading = .untilted,
    .contact_vote_frames = 1,
};

/// The most joints a take's skeleton may have here.
const most_joints: usize = 64;

/// THE JUMP FROM A BODY TO THE MOTION BEGUN ON IT (`Crowd.easeJump`) is eased away as motion matching eases a cut's:
/// half of it is left after 0.1 s, and after half a second none.
const jump_rate: f32 = restSpringRate(f32, 0.1);
const eased_frames: usize = 15;

// ------------------------------------------------------------------------------------------------------------------
// THE FLOW's FRAMES AND GOALS
// ------------------------------------------------------------------------------------------------------------------

/// GENO's COORDINATES READ AS THE FLOW's FRAMES, AND WRITTEN BACK.
pub const Reader = struct {
    stage: *const GenoMotions,
    /// Him at rest, as a capture whose joints are the takes' in their order: what his coordinates are read through.
    rest: codecs.bvh.Data,
    /// Whether a frame also says where his toes and hands are (`character_flow.addLimbs`), as a code written by hand
    /// wants it.
    has_limbs: bool = false,

    pub fn init(gpa: Allocator, stage: *const GenoMotions) !Reader {
        const skeleton: character_flow.Skeleton = takesSkeleton(stage);
        const at_rest: character_flow.Take = .{
            .skeleton = skeleton,
            .frame_count = 1,
            .frame_seconds = frame_seconds,
            .local_positions = skeleton.offsets,
            .local_rotations = stage.resting_turns,
        };
        return .{ .stage = stage, .rest = try character_flow.captureOfTake(gpa, at_rest) };
    }

    pub fn deinit(reader: *Reader) void {
        reader.rest.deinit();
        reader.* = undefined;
    }

    fn takesSkeleton(stage: *const GenoMotions) character_flow.Skeleton {
        return stage.motions.database.takes.items[0].skeleton;
    }

    /// How many bones a frame has: the simulation bone, then the takes' joints.
    pub fn boneCount(reader: *const Reader) usize {
        return takesSkeleton(reader.stage).jointCount() + 1;
    }

    /// His legs and arms, as joints of a prepared take's skeleton.
    pub fn limbsOf(reader: *const Reader, prepared: character_flow.Skeleton) error{NoHands}!Limbs {
        return Limbs.ofRoles(prepared, reader.stage.motions.database.takes.items[0].roles);
    }

    /// Coordinates one frame after another, `frame_seconds` apart, prepared as the flow's frames. The caller's, from
    /// `gpa`.
    pub fn prepare(
        reader: *const Reader,
        gpa: Allocator,
        coordinates: []const f32,
        preparation: character_flow.Preparation,
    ) !PreparedTake {
        var take: character_flow.Take = try geno.takeOfRagdollPoses(
            gpa,
            reader.stage.copier,
            reader.rest,
            takesSkeleton(reader.stage),
            coordinates,
            reader.stage.coordinateCount(),
            frame_seconds,
        );
        defer take.deinit(gpa);
        var prepared: PreparedTake = try character_flow.prepareTake(gpa, take, preparation);
        errdefer prepared.deinit(gpa);
        if (reader.has_limbs) {
            const limbs: Limbs = try reader.limbsOf(prepared.skeleton);
            try character_flow.addLimbs(&prepared, gpa, limbs.ends());
        }
        return prepared;
    }

    /// A BODY AS THE FRAME THE FLOW GOES ON FROM: his joints at `positions` moving at `velocities`, normalised into
    /// `out_frame`, and where he is into `out_place`. His past is not known, so nothing is smoothed: his simulation
    /// bone is under his chest and faces as he does, a few centimetres and degrees from where a track's would be. What
    /// is past anything the table holds - a thrown body's speed - is held to the table's most.
    pub fn readBody(
        reader: *const Reader,
        gpa: Allocator,
        statistics: PoseStatistics,
        positions: []const f32,
        velocities: []const f32,
        out_frame: []f32,
        out_place: *PoseFrame,
    ) !void {
        // Five frames of him going on as he goes, he the middle one: what the speeds are differenced from.
        const around: usize = 2;
        const frame_count: usize = 2 * around + 1;
        const coordinates: []f32 = try gpa.alloc(f32, frame_count * positions.len);
        defer gpa.free(coordinates);
        for (0..frame_count) |frame| {
            const pose: []f32 = coordinates[frame * positions.len ..][0..positions.len];
            @memcpy(pose, positions);
            const seconds: f32 = (_f32(frame) - _f32(around)) * frame_seconds;
            rbt.integratePos(reader.stage.model, pose, velocities, seconds);
        }
        var prepared: PreparedTake = try reader.prepare(gpa, coordinates, body_preparation);
        defer prepared.deinit(gpa);
        const pose_vector: []f32 = try gpa.alloc(f32, out_frame.len);
        defer gpa.free(pose_vector);
        character_flow.writePoseVector(prepared, around, pose_vector);
        statistics.normalise(pose_vector, out_frame);
        statistics.clipNormalised(out_frame);
        placeOf(prepared, around, out_place);
    }

    /// Frame `frame` of `prepared` as he is there, in the world.
    pub fn placeOf(prepared: PreparedTake, frame: usize, out_place: *PoseFrame) void {
        const first: usize = prepared.at(frame, 0);
        const bone_count: usize = out_place.local_positions.len;
        @memcpy(out_place.local_positions, prepared.local_positions[first..][0..bone_count]);
        @memcpy(out_place.local_rotations, prepared.local_rotations[first..][0..bone_count]);
        @memcpy(out_place.local_velocities, prepared.local_velocities[first..][0..bone_count]);
        @memcpy(out_place.local_angular_velocities, prepared.local_angular_velocities[first..][0..bone_count]);
        out_place.contacts = .{ prepared.contacts[2 * frame] > 0.5, prepared.contacts[2 * frame + 1] > 0.5 };
    }

    /// Geno's coordinates where he is as `place` says, into `out_coordinates`.
    pub fn writeCoordinates(
        reader: *const Reader,
        place: PoseFrame,
        out_coordinates: []f32,
    ) void {
        const joint_count: usize = place.local_rotations.len - 1;
        var turns: [most_joints]Quat = undefined;
        @memcpy(turns[0..joint_count], place.local_rotations[1..]);
        const facing: Quat = place.local_rotations[0];
        turns[0] = qmul(facing, place.local_rotations[1]);
        const hips: Vec = place.local_positions[0] + rotate(facing, place.local_positions[1]);
        reader.stage.copier.write(turns[0..joint_count], hips, out_coordinates);
    }
};

/// THE POSE HALFWAY between `before` and `after`, two of the flow's frames: the one the physics has between them.
/// `scratch` holds a number a degree of freedom.
pub fn writeHalfway(
    model: *const rbt.Model,
    before: []const f32,
    after: []const f32,
    scratch: []f32,
    out_pose: []f32,
) void {
    rbt.differentiatePos(model, scratch, before, after, 1);
    @memcpy(out_pose, before);
    rbt.integratePos(model, out_pose, scratch, 0.5);
}

/// WHAT IS ASKED, AS THE FLOW READS IT, seen from a simulation bone turned `facing`: nothing in the kinematic flow's
/// own numbers, the player's (`character_input.numbersInto`), then how lively he is to dance, in m/s - null: he is not
/// told (`Liveliness`).
pub fn writeGoal(
    input: CharacterInput,
    facing: Quat,
    liveliness: ?f32,
    out_goal: *[goal_width]f32,
) void {
    out_goal[0..FlowGoal.width].* = FlowGoal.none;
    const forward: Vec = rotate(facing, vec(0, 0, 1));
    character_input.numbersInto(input, forward, out_goal[FlowGoal.width..untold_goal_width]);
    out_goal[untold_goal_width..].* = if (liveliness) |lively| .{ lively, 1 } else untold_liveliness;
}

/// HOW LIVELY HE DANCES, told to the flow beside what the player asks: how fast his hands and feet go beside his hips,
/// in m/s, the mean over the chunk to come.
///
/// WHY. A dance is anything from a sway to a leap, and nobody says which. Left to himself he reads it off the frame a
/// chunk begins on, and dances on as lively as that; but a chunk read back from its code has lost a little of its
/// speed, so that each began slower than the last. After some seconds 97 of his chunks in a hundred were as slow as
/// the slowest fifth of the takes' (Dec 24). Told how lively to be, he can be so from wherever he is.
///
/// A RANK is how lively among the takes' own dances, a number anybody can give: 0 their stillest chunk, 1 their
/// wildest, 0.5 the one that half of them are under (`Ranks`). Where nobody gives one, his wanders from chunk to chunk
/// as the takes' does (`wandered`).
pub const Liveliness = struct {
    /// How lively the dances' chunks are at the ranks 0, 1/32, 2/32 and so on to 1.
    pub const Ranks = [rank_count]f32;
    const rank_count: usize = 33;

    /// The joints whose speed it is.
    const limb_ends = [_][]const u8{ "LeftHand", "RightHand", "LeftFoot", "RightFoot" };

    /// HOW FAR A RANK WANDERS IN A CHUNK: this, times a number drawn from N(0, 1). How lively a chunk of nine frames of
    /// the takes' is goes with how lively the last one was, their correlation 0.82 (Dec 24): so does a rank that takes
    /// such steps and turns back at 0 and at 1 (0.81).
    const wander_step: f32 = 0.2;

    /// `rank` a chunk later, `unit` drawn from N(0, 1).
    fn wandered(rank: f32, unit: f32) f32 {
        const gone: f32 = @abs(rank + wander_step * unit);
        return clamp01(1 - @abs(1 - gone));
    }

    /// How lively `rank` is, in m/s.
    pub fn atRank(ranks: Ranks, rank: f32) f32 {
        const place: f32 = clamp01(rank) * _f32(ranks.len - 1);
        const whole: usize = @trunc(place);
        const under: usize = @min(whole, ranks.len - 2);
        return lerp(ranks[under], ranks[under + 1], place - _f32(under));
    }

    /// The ranks among `of_chunks`, how lively each of them is; they are left sorted.
    fn ranksAmong(of_chunks: []f32) Ranks {
        std.mem.sortUnstable(f32, of_chunks, {}, std.sort.asc(f32));
        var ranks: Ranks = undefined;
        for (&ranks, 0..) |*lively, rank| {
            lively.* = of_chunks[rank * (of_chunks.len - 1) / (ranks.len - 1)];
        }
        return ranks;
    }

    /// HOW LIVELY THE CHUNK IS THAT BEGINS WITH EACH FRAME of a prepared take, into `out_of_frames`: the mean over the
    /// chunk's frames, as many of them as the take has, of how fast `limb_ends` came there from the frame before.
    fn ofTake(
        gpa: Allocator,
        prepared: PreparedTake,
        chunk_frames: usize,
        out_of_frames: []f32,
    ) !void {
        const skeleton: character_flow.Skeleton = prepared.skeleton;
        // A prepared take's first bone is the simulation bone, its second the hips.
        const hips: usize = 1;
        var limb_joints: [limb_ends.len]usize = undefined;
        for (&limb_joints, limb_ends) |*joint, name| {
            joint.* = skeleton.jointNamed(name) orelse return error.NoSuchJoint;
        }
        const bone_count: usize = skeleton.jointCount();
        const positions: []Vec = try gpa.alloc(Vec, bone_count);
        defer gpa.free(positions);
        const rotations: []Quat = try gpa.alloc(Quat, bone_count);
        defer gpa.free(rotations);
        const speeds: []f32 = try gpa.alloc(f32, prepared.frame_count);
        defer gpa.free(speeds);
        var before: [limb_ends.len]Vec = @splat(splat(0));
        for (speeds, 0..) |*speed, frame| {
            const first: usize = prepared.at(frame, 0);
            character_flow.forwardKinematics(
                skeleton.parents,
                prepared.local_positions[first..][0..bone_count],
                prepared.local_rotations[first..][0..bone_count],
                positions,
                rotations,
            );
            var gone: f32 = 0;
            for (limb_joints, &before) |joint, *place_before| {
                const place: Vec = positions[joint] - positions[hips];
                gone += distance(place, place_before.*);
                place_before.* = place;
            }
            const has_one_before: bool = frame > 0;
            speed.* = if (has_one_before) gone / (_f32(limb_ends.len) * prepared.frame_seconds) else 0;
        }
        for (out_of_frames, 0..) |*lively, first| {
            const of_chunk: []const f32 = speeds[first..@min(first + chunk_frames, speeds.len)];
            var sum: f32 = 0;
            for (of_chunk) |speed| {
                sum += speed;
            }
            lively.* = sum / _f32(of_chunk.len);
        }
    }
};

// ------------------------------------------------------------------------------------------------------------------
// WHAT THE FLOW LEARNS FROM
// ------------------------------------------------------------------------------------------------------------------

/// HOURS OF THE MOTION MATCHING CHARACTER, as the training's players ask: a track a character, every second frame of
/// what he did and what was asked as it was made. Nothing puts him on a body: each track is one motion.
pub const Tracks = struct {
    gpa: Allocator,
    track_count: usize,
    /// Of each track.
    frame_count: usize,
    coordinate_count: usize,
    /// Geno's coordinates, [track][frame][coordinate]; the inputs, [track][frame].
    coordinates: []f32,
    inputs: []CharacterInput,

    /// `seconds` of every character of a stream made as `options` say.
    pub fn play(
        gpa: Allocator,
        stage: *const GenoMotions,
        options: Stream.Options,
        seconds: f32,
    ) !Tracks {
        const shape: SlotShape = options.shape;
        const is_whole: bool = shape.round_frames % frames_apart == 0;
        assertf(is_whole, @src(), "rounds of {d} frames, every {d}th kept", .{ shape.round_frames, frames_apart });
        const stream: *Stream = try .init(gpa, stage, options);
        defer stream.deinit();
        const kept_a_round: usize = shape.round_frames / frames_apart;
        const rounds_of_it: f32 = seconds / (_f32(shape.round_frames) * robot_stream.frame_seconds);
        const round_count: usize = @ceil(rounds_of_it);
        const track_count: usize = options.characters;
        const frame_count: usize = round_count * kept_a_round;
        const coordinate_count: usize = stage.coordinateCount();
        const coordinates: []f32 = try gpa.alloc(f32, track_count * frame_count * coordinate_count);
        errdefer gpa.free(coordinates);
        const inputs: []CharacterInput = try gpa.alloc(CharacterInput, track_count * frame_count);
        errdefer gpa.free(inputs);
        // A slot's frames that a round has just made, from the first at which the policy decides.
        const first_new: usize = shape.keptFrames();
        const first_decided: usize = first_new + (first_new - SlotShape.present) % frames_apart;
        for (0..round_count) |round| {
            stream.playRound(&.{});
            for (stream.clips, stream.inputs, 0..) |clip, asked, track_index| {
                for (0..kept_a_round) |kept| {
                    const slot_frame: usize = first_decided + kept * frames_apart;
                    const at: usize = track_index * frame_count + round * kept_a_round + kept;
                    const pose: []const f32 = clip.targets[slot_frame * coordinate_count ..][0..coordinate_count];
                    @memcpy(coordinates[at * coordinate_count ..][0..coordinate_count], pose);
                    inputs[at] = asked[slot_frame];
                }
            }
        }
        return .{
            .gpa = gpa,
            .track_count = track_count,
            .frame_count = frame_count,
            .coordinate_count = coordinate_count,
            .coordinates = coordinates,
            .inputs = inputs,
        };
    }

    pub fn deinit(tracks: *Tracks) void {
        tracks.gpa.free(tracks.coordinates);
        tracks.gpa.free(tracks.inputs);
        tracks.* = undefined;
    }

    pub fn coordinatesOf(tracks: Tracks, track_index: usize) []const f32 {
        const count: usize = tracks.frame_count * tracks.coordinate_count;
        return tracks.coordinates[track_index * count ..][0..count];
    }

    pub fn inputsOf(tracks: Tracks, track_index: usize) []const CharacterInput {
        return tracks.inputs[track_index * tracks.frame_count ..][0..tracks.frame_count];
    }

    pub fn hours(tracks: Tracks) f32 {
        return _f32(tracks.track_count * tracks.frame_count) * frame_seconds / 3600;
    }
};

/// NUMBERS OF A FILE (`kit_mlp.NetworkFile`), and the counts they are laid out for.
pub const FileBlock = struct {
    shape: []const u32,
    numbers: []const f32,

    /// Block `name` of a file, of a shape of `shape_counts` counts, whatever they are. In `arena`.
    fn read(
        arena: Allocator,
        bytes: []const u8,
        name: []const u8,
        shape_counts: usize,
    ) !FileBlock {
        const shape: []u32 = try arena.alloc(u32, shape_counts);
        try NetworkFile.readShape(bytes, name, shape);
        const numbers: []f32 = try arena.alloc(f32, try NetworkFile.blockNumberCount(bytes, name, shape));
        try NetworkFile.readBlock(bytes, name, shape, numbers);
        return .{ .shape = shape, .numbers = numbers };
    }

    /// Row `row` of numbers in rows: a shape of two counts, the rows' and their width.
    fn rowOf(block: FileBlock, row: usize) []const f32 {
        const width: usize = block.shape[1];
        return block.numbers[row * width ..][0..width];
    }
};

/// WHAT MOTION MATCHING DID FROM THE BODIES A TRAINING LEFT, kept for an imaginer to learn (`Table`). Behind a policy
/// he begins again from its body whenever it strays - fallen, pushed, lying as physics left it - and no track of
/// `Tracks` ever begins on such a body.
///
/// AN ANSWER is that body and the frames motion matching played on from it, to the end of the stream's slot: every
/// second one, with what was asked as it was made, as in `Tracks`; and the velocities the body had.
///
/// OR FROM WHERE AN IMAGINER COMES TO BY HIMSELF (`answerImaginer`), which no track holds either. Each chunk goes on
/// from the last one's end, errors and all: his codes lost a tenth of a dance, the next chunk began slower, and after
/// two seconds he stood (Dec 23). Answered there, he learns the way back. Such an answer begins with how he came there,
/// for the smoothing alone, and keeps his frame as he has it.
pub const Answers = struct {
    gpa: Allocator,
    /// Of each answer; and which of them is the body: those before it are how he came there.
    frame_count: usize,
    body_frame: usize,
    coordinate_count: usize,
    velocity_count: usize,
    /// How many are kept, and how many there is room for.
    count: usize = 0,
    most: usize,
    /// Geno's coordinates, [answer][frame][coordinate]; the body's velocities, [answer][number]; the inputs,
    /// [answer][frame].
    coordinates: []f32,
    velocities: []f32,
    inputs: []CharacterInput,
    /// An imaginer's own frames where he was answered: the pose vectors, [answer][number], and his simulation bone's
    /// place. Empty for bodies, which are read as at play (`Reader.readBody`).
    own_frames: []f32,
    own_places: []RootPlace,

    const Counts = struct {
        frames: usize,
        body_frame: usize = 0,
        coordinates: usize,
        velocities: usize,
        /// Of a pose vector, where an imaginer's own frames are kept; 0: none is.
        own_numbers: usize = 0,
    };

    const pose_block: []const u8 = "answer_coordinates";
    const velocity_block: []const u8 = "answer_velocities";
    const input_block: []const u8 = "answer_inputs";
    /// An input in the file: the velocity's x and z, the aim's - 0, 0 for none -, and the action's place in its enum.
    const input_width: usize = 5;
    const action_count: usize = std.enums.values(CharacterInput.Action).len;
    /// Of the characters, a round keeps the answers of one in so many, the others' in the rounds after it: one
    /// character's are seconds apart, and the policy's bodies come from a good stretch of its training.
    const rounds_apart: usize = 4;
    /// How many frames of how he came there an imaginer's answer begins with: what the smoothing of the way he faces
    /// reaches over (`track_preparation`). And of its chunks, how many begin after his own frame: a few.
    const own_past: usize = 15;
    const own_later_chunks: usize = 4;
    /// Of an imaginer's characters answered, one in so many is asked something else just there.
    const answers_a_change: usize = 4;

    /// Whose wish `character` is asked at his answer: his own, or, once in `answers_a_change` rounds, the next one's.
    fn askedAs(character: usize, round_number: usize, character_count: usize) usize {
        const changes_his_mind: bool = (character + round_number) % answers_a_change == 0;
        return if (changes_his_mind) (character + 1) % character_count else character;
    }

    /// Room for `most` of them, of a stream whose slots are of `shape`.
    pub fn init(
        gpa: Allocator,
        stage: *const GenoMotions,
        shape: SlotShape,
        most: usize,
    ) !Answers {
        return initCounts(gpa, .{
            .frames = (shape.frameCount() - 1 - SlotShape.present) / frames_apart + 1,
            .coordinates = stage.coordinateCount(),
            .velocities = stage.model.dof_count,
        }, most);
    }

    fn initCounts(gpa: Allocator, counts: Counts, most: usize) !Answers {
        const coordinates: []f32 = try gpa.alloc(f32, most * counts.frames * counts.coordinates);
        errdefer gpa.free(coordinates);
        const velocities: []f32 = try gpa.alloc(f32, most * counts.velocities);
        errdefer gpa.free(velocities);
        const inputs: []CharacterInput = try gpa.alloc(CharacterInput, most * counts.frames);
        errdefer gpa.free(inputs);
        const own_frames: []f32 = try gpa.alloc(f32, most * counts.own_numbers);
        errdefer gpa.free(own_frames);
        const own_place_count: usize = if (counts.own_numbers > 0) most else 0;
        const own_places: []RootPlace = try gpa.alloc(RootPlace, own_place_count);
        return .{
            .gpa = gpa,
            .frame_count = counts.frames,
            .body_frame = counts.body_frame,
            .coordinate_count = counts.coordinates,
            .velocity_count = counts.velocities,
            .most = most,
            .coordinates = coordinates,
            .velocities = velocities,
            .inputs = inputs,
            .own_frames = own_frames,
            .own_places = own_places,
        };
    }

    pub fn deinit(answers: *Answers) void {
        answers.gpa.free(answers.coordinates);
        answers.gpa.free(answers.velocities);
        answers.gpa.free(answers.inputs);
        answers.gpa.free(answers.own_frames);
        answers.gpa.free(answers.own_places);
        answers.* = undefined;
    }

    /// WHERE HE WAS ANSWERED, AS HE READS IT AT PLAY: the frame, normalised, into `out_frame`, and his simulation
    /// bone's place - an imaginer's own, or as a body is read. `scratch` is a frame's room.
    fn readStart(
        answers: *const Answers,
        gpa: Allocator,
        reader: *const Reader,
        statistics: PoseStatistics,
        answer: usize,
        out_frame: []f32,
        scratch: *PoseFrame,
    ) !RootPlace {
        const is_his_own: bool = answers.own_places.len > 0;
        if (is_his_own) {
            statistics.normalise(answers.ownFrameOf(answer), out_frame);
            statistics.clipNormalised(out_frame);
            return answers.own_places[answer];
        }
        const body: []const f32 = answers.poseAt(answer, answers.body_frame);
        try reader.readBody(gpa, statistics, body, answers.velocitiesOf(answer), out_frame, scratch);
        return .{ .position = scratch.local_positions[0], .rotation = scratch.local_rotations[0] };
    }

    pub fn isFull(answers: Answers) bool {
        return answers.count == answers.most;
    }

    /// The answers of the round `stream` has just been turned over to (`Stream.turnOver`), before its fleet steps: of
    /// the characters motion matching leads, those whose slot begins on a body. No more than there is room for.
    pub fn keep(answers: *Answers, stream: *const Stream) void {
        for (stream.otherLedCount()..stream.bodies.len) |character| {
            const body: BodyState = stream.bodies[character] orelse continue;
            const is_his_turn: bool = (character + stream.round_number) % rounds_apart == 0;
            if (!is_his_turn) {
                continue;
            }
            if (answers.isFull()) {
                return;
            }
            const answer: usize = answers.count;
            const clip: dance.Clip = stream.clips[character];
            const poses: []f32 = answers.posesAt(answer);
            for (answers.inputsAt(answer), 0..) |*input, frame| {
                const slot_frame: usize = SlotShape.present + frame * frames_apart;
                @memcpy(poses[frame * answers.coordinate_count ..][0..answers.coordinate_count], clip.pose(slot_frame));
                input.* = stream.inputs[character][slot_frame];
            }
            @memcpy(answers.velocities[answer * answers.velocity_count ..][0..answers.velocity_count], body.velocities);
            answers.count += 1;
        }
    }

    fn posesAt(answers: Answers, answer: usize) []f32 {
        const count: usize = answers.frame_count * answers.coordinate_count;
        return answers.coordinates[answer * count ..][0..count];
    }

    fn inputsAt(answers: Answers, answer: usize) []CharacterInput {
        return answers.inputs[answer * answers.frame_count ..][0..answers.frame_count];
    }

    fn poseAt(answers: Answers, answer: usize, frame: usize) []f32 {
        return answers.posesAt(answer)[frame * answers.coordinate_count ..][0..answers.coordinate_count];
    }

    fn velocitiesOf(answers: Answers, answer: usize) []f32 {
        return answers.velocities[answer * answers.velocity_count ..][0..answers.velocity_count];
    }

    fn ownFrameOf(answers: Answers, answer: usize) []f32 {
        const width: usize = answers.own_frames.len / answers.most;
        return answers.own_frames[answer * width ..][0..width];
    }

    /// Those kept, as a file's bytes: the caller's, from `gpa`. A policy's bodies' alone: an imaginer's own are made
    /// again in less time than a file of them is read.
    pub fn encode(answers: Answers, gpa: Allocator) ![]u8 {
        assertf(answers.own_places.len == 0, @src(), "an imaginer's own answers have no file", .{});
        const frame_total: usize = answers.count * answers.frame_count;
        const input_numbers: []f32 = try gpa.alloc(f32, frame_total * input_width);
        defer gpa.free(input_numbers);
        for (answers.inputs[0..frame_total], 0..) |input, index| {
            const aim: Vec = input.aim_direction orelse splat(0);
            input_numbers[index * input_width ..][0..input_width].* = .{
                input.velocity[0], input.velocity[2], aim[0], aim[2], _f32(@backingInt(input.action)),
            };
        }
        const pose_shape = [3]u32{ _u32(answers.count), _u32(answers.frame_count), _u32(answers.coordinate_count) };
        const velocity_shape = [2]u32{ _u32(answers.count), _u32(answers.velocity_count) };
        const input_shape = [3]u32{ _u32(answers.count), _u32(answers.frame_count), input_width };
        const poses: []const f32 = answers.coordinates[0 .. frame_total * answers.coordinate_count];
        const velocities: []const f32 = answers.velocities[0 .. answers.count * answers.velocity_count];
        const blocks = [_]NetworkFile.Block{
            .{ .name = pose_block, .shape = &pose_shape, .numbers = poses },
            .{ .name = velocity_block, .shape = &velocity_shape, .numbers = velocities },
            .{ .name = input_block, .shape = &input_shape, .numbers = input_numbers },
        };
        return NetworkFile.encode(gpa, &blocks);
    }

    /// `bytes` read back, for the body `stage` has: full.
    pub fn decode(gpa: Allocator, stage: *const GenoMotions, bytes: []const u8) !Answers {
        var arena_state: ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena: Allocator = arena_state.allocator();
        const poses: FileBlock = try .read(arena, bytes, pose_block, 3);
        const velocities: FileBlock = try .read(arena, bytes, velocity_block, 2);
        const inputs: FileBlock = try .read(arena, bytes, input_block, 3);
        const count: usize = poses.shape[0];
        const frame_count: usize = poses.shape[1];
        const agrees: bool = poses.shape[2] == stage.coordinateCount() and velocities.shape[0] == count and
            velocities.shape[1] == stage.model.dof_count and inputs.shape[0] == count and
            inputs.shape[1] == frame_count and inputs.shape[2] == input_width and frame_count > 0;
        if (!agrees) {
            return error.NotAnswers;
        }
        var answers: Answers = try .initCounts(gpa, .{
            .frames = frame_count,
            .coordinates = poses.shape[2],
            .velocities = velocities.shape[1],
        }, count);
        errdefer answers.deinit();
        answers.count = count;
        @memcpy(answers.coordinates, poses.numbers);
        @memcpy(answers.velocities, velocities.numbers);
        for (answers.inputs, 0..) |*input, index| {
            const numbers: *const [input_width]f32 = inputs.numbers[index * input_width ..][0..input_width];
            const aim: Vec = vec(numbers[2], 0, numbers[3]);
            const has_aim: bool = numbers[2] != 0 or numbers[3] != 0;
            const action_index: u32 = @round(numbers[4]);
            if (action_index >= action_count) {
                return error.NotAnswers;
            }
            input.* = .{
                .velocity = vec(numbers[0], 0, numbers[1]),
                .aim_direction = if (has_aim) aim else null,
                .action = @fromBackingInt(@intCast(action_index)),
            };
        }
        return answers;
    }
};

/// THE TRACKS AS THE FLOW LEARNS FROM THEM: every frame as its pose vector, normalised, and beside it its goal - what
/// was asked as it was made, seen from the frame before (`writeGoal`), which is where the flow stands when it draws it.
///
/// A WINDOW IS ASKED ONE THING. A track is cut where he is asked anew, each stretch beginning at the last frame before
/// the change, so that a chunk is always what he does of what is asked at its start; a stretch too short to hold a
/// chunk is left out.
///
/// Each frame's simulation bone steps from where the frame before has it to where the track has this one
/// (`character_flow.writeRootStep`), so that a chunk played stays on its track.
///
/// ANSWERS, where it is given some, are its last rows (`first_answer_row`), each from where he was answered on, as he
/// reads that at play (`Answers.readStart`): a body unsmoothed, a few centimetres and degrees from where a track's
/// frame would be; an imaginer's own frame as he had it.
pub const Table = struct {
    gpa: Allocator,
    /// The takes' skeleton with the simulation bone before it.
    skeleton: character_flow.Skeleton,
    statistics: PoseStatistics,
    examples: FlowExamples,
    /// [row][number], `goal_width` a row of the examples. Nobody is told how lively he dances (`tellHowLively`).
    goals: []f32,
    /// [row]: how lively the chunk that begins with that frame is (`Liveliness.ofTake`).
    liveliness: []f32,
    /// The first row of an answer's, and how many of them are where he was answered: the row count and 0 without any.
    first_answer_row: usize,
    body_count: usize,
    /// The first row of the last set of answers, which `answerAnew` writes over: the row count without any.
    last_set_row: usize,

    /// WHAT A PREPARED TAKE WAS MADE OF: a track, or answer `answer` of a set. `from` is the first of its frames that
    /// is learned from.
    const Source = struct {
        coordinates: []const f32,
        inputs: []const CharacterInput,
        from: usize = edge_frames,
        answers: ?*const Answers = null,
        answer: usize = 0,

        /// Answers `first` to `end` of `set`, that one left out, added to `sources`.
        fn addAnswers(
            gpa: Allocator,
            set: *const Answers,
            first: usize,
            end: usize,
            sources: *ArrayList(Source),
        ) !void {
            for (first..end) |answer| {
                try sources.append(gpa, .{
                    .coordinates = set.posesAt(answer),
                    .inputs = set.inputsAt(answer),
                    .from = set.body_frame,
                    .answers = set,
                    .answer = answer,
                });
            }
        }
    };

    /// THE SOURCES PREPARED, and the stretches of each that are asked one thing (`cutTrack`), source after source: a
    /// row of the table for every frame of theirs.
    const Stretches = struct {
        sources: []const Source,
        /// A range points at its take: none of them moves.
        prepared: ArrayList(PreparedTake) = .empty,
        ranges: ArrayList(TakeRange) = .empty,

        fn init(
            gpa: Allocator,
            reader: *const Reader,
            sources: []const Source,
            chunk_frames: usize,
        ) !Stretches {
            var stretches: Stretches = .{ .sources = sources };
            errdefer stretches.deinit(gpa);
            try stretches.prepared.ensureTotalCapacityPrecise(gpa, sources.len);
            for (sources) |source| {
                const one: PreparedTake = try reader.prepare(gpa, source.coordinates, track_preparation);
                stretches.prepared.appendAssumeCapacity(one);
            }
            for (stretches.prepared.items, sources) |*one, source| {
                try cutTrack(gpa, one, source.inputs, source.from, chunk_frames, &stretches.ranges);
            }
            return stretches;
        }

        fn deinit(stretches: *Stretches, gpa: Allocator) void {
            for (stretches.prepared.items) |*one| {
                one.deinit(gpa);
            }
            stretches.prepared.deinit(gpa);
            stretches.ranges.deinit(gpa);
            stretches.* = undefined;
        }

        fn sourceOf(stretches: Stretches, range: TakeRange) Source {
            const bytes_before: usize = @intFromPtr(range.prepared) - @intFromPtr(stretches.prepared.items.ptr);
            return stretches.sources[bytes_before / @sizeOf(PreparedTake)];
        }

        /// A range that begins where he was answered.
        fn isAnAnswer(stretches: Stretches, range: TakeRange) bool {
            const source: Source = stretches.sourceOf(range);
            return source.answers != null and range.first == source.from;
        }
    };

    /// Of `tracks`, and of every set of `answers`.
    pub fn init(
        gpa: Allocator,
        reader: *const Reader,
        tracks: Tracks,
        answers: []const Answers,
        chunk_frames: usize,
    ) !Table {
        // The tracks, then the answers.
        var sources: ArrayList(Source) = .empty;
        defer sources.deinit(gpa);
        for (0..tracks.track_count) |track_index| {
            const coordinates: []const f32 = tracks.coordinatesOf(track_index);
            try sources.append(gpa, .{ .coordinates = coordinates, .inputs = tracks.inputsOf(track_index) });
        }
        for (answers) |*set| {
            try Source.addAnswers(gpa, set, 0, set.count, &sources);
        }
        var stretches: Stretches = try .init(gpa, reader, sources.items, chunk_frames);
        defer stretches.deinit(gpa);
        const ranges: []const TakeRange = stretches.ranges.items;
        var statistics: PoseStatistics = try .ofRanges(gpa, ranges);
        errdefer statistics.deinit(gpa);
        var examples: FlowExamples = try .ofRanges(gpa, statistics, ranges);
        errdefer examples.deinit(gpa);
        const goals: []f32 = try gpa.alloc(f32, examples.frame_count * goal_width);
        errdefer gpa.free(goals);
        const liveliness: []f32 = try gpa.alloc(f32, examples.frame_count);
        errdefer gpa.free(liveliness);
        var table: Table = .{
            .gpa = gpa,
            .skeleton = try character_flow.copySkeleton(gpa, stretches.prepared.items[0].skeleton),
            .statistics = statistics,
            .examples = examples,
            .goals = goals,
            .liveliness = liveliness,
            .first_answer_row = examples.frame_count,
            .body_count = 0,
            .last_set_row = examples.frame_count,
        };
        errdefer table.skeleton.deinit(gpa);
        var row: usize = 0;
        var last_set: ?*const Answers = null;
        for (ranges) |range| {
            const source: Source = stretches.sourceOf(range);
            const begins_a_set: bool = source.answers != null and source.answers != last_set;
            if (begins_a_set) {
                table.first_answer_row = @min(table.first_answer_row, row);
                table.last_set_row = row;
                last_set = source.answers;
            }
            table.body_count += @intFromBool(stretches.isAnAnswer(range));
            row += range.count;
        }
        try table.writeBeside(reader, stretches, chunk_frames, 0);
        return table;
    }

    /// THE LAST SET OF ANSWERS GIVEN ANEW: `answers`, as many and as long, in its rows, by the numbers that the table
    /// was normalised by. A lesson goes on with them as it is, for it knows its windows by their rows, and every answer
    /// has as many. Nobody is told how lively he dances there (`tellRows`).
    pub fn answerAnew(
        table: *Table,
        reader: *const Reader,
        answers: *const Answers,
        chunk_frames: usize,
    ) !void {
        const gpa: Allocator = table.gpa;
        const examples: FlowExamples = table.examples;
        // Some at a time: a prepared take is many times as large as its rows.
        const answers_together: usize = 1024;
        var sources: ArrayList(Source) = .empty;
        defer sources.deinit(gpa);
        var row: usize = table.last_set_row;
        var first: usize = 0;
        while (first < answers.count) : (first += answers_together) {
            sources.clearRetainingCapacity();
            const end: usize = @min(first + answers_together, answers.count);
            try Source.addAnswers(gpa, answers, first, end, &sources);
            var stretches: Stretches = try .init(gpa, reader, sources.items, chunk_frames);
            defer stretches.deinit(gpa);
            var anew: FlowExamples = try .ofRanges(gpa, table.statistics, stretches.ranges.items);
            defer anew.deinit(gpa);
            const have_room: bool = row + anew.frame_count <= examples.frame_count;
            assertf(have_room, @src(), "{d} answers for a set's {d} rows", .{
                answers.count,
                examples.frame_count - table.last_set_row,
            });
            @memcpy(examples.normalised[row * examples.width ..][0..anew.normalised.len], anew.normalised);
            try table.writeBeside(reader, stretches, chunk_frames, row);
            row += anew.frame_count;
        }
        assertf(row == examples.frame_count, @src(), "{d} answers' rows for a set's {d}", .{
            row - table.last_set_row,
            examples.frame_count - table.last_set_row,
        });
    }

    /// WHAT STANDS BESIDE EACH FRAME of `stretches`, whose normalised frames are the table's rows from `first_row` on:
    /// its goal, how lively the chunk is that begins with it, and the simulation bone's step to it. The first of an
    /// answer is the frame where he was answered, as he had it (`Answers.readStart`).
    fn writeBeside(
        table: *Table,
        reader: *const Reader,
        stretches: Stretches,
        chunk_frames: usize,
        first_row: usize,
    ) !void {
        const gpa: Allocator = table.gpa;
        const examples: FlowExamples = table.examples;
        const goals: []f32 = table.goals;
        var place: PoseFrame = try .init(gpa, reader.boneCount());
        defer place.deinit(gpa);
        // How lively the chunk is that begins with each frame of the take at hand: its ranges are together.
        var lively: ArrayList(f32) = .empty;
        defer lively.deinit(gpa);
        var lively_take: ?*const PreparedTake = null;
        var row: usize = first_row;
        for (stretches.ranges.items) |range| {
            const source: Source = stretches.sourceOf(range);
            const is_another_take: bool = lively_take != range.prepared;
            if (is_another_take) {
                try lively.resize(gpa, range.prepared.frame_count);
                try Liveliness.ofTake(gpa, range.prepared.*, chunk_frames, lively.items);
                lively_take = range.prepared;
            }
            @memcpy(table.liveliness[row..][0..range.count], lively.items[range.first..][0..range.count]);
            const inputs: []const CharacterInput = source.inputs;
            for (range.first..range.first + range.count) |frame| {
                // The goal of a range's first frame is nobody's: no chunk begins with it.
                const seen_from: usize = range.prepared.at(frame -| 1, 0);
                const facing: Quat = range.prepared.local_rotations[seen_from];
                writeGoal(inputs[frame], facing, null, goals[row * goal_width ..][0..goal_width]);
                row += 1;
            }
            const range_row: usize = row - range.count;
            const rows: []f32 = examples.normalised[range_row * examples.width ..][0 .. range.count * examples.width];
            var before: RootPlace = rootPlaceOf(range.prepared.*, range.first);
            if (stretches.isAnAnswer(range)) {
                const set: *const Answers = source.answers.?;
                const first_numbers: []f32 = rows[0..examples.width];
                before = try set.readStart(gpa, reader, table.statistics, source.answer, first_numbers, &place);
                const next_goal: *[goal_width]f32 = goals[(range_row + 1) * goal_width ..][0..goal_width];
                writeGoal(inputs[range.first + 1], before.rotation, null, next_goal);
            }
            for (1..range.count) |step| {
                const after: RootPlace = rootPlaceOf(range.prepared.*, range.first + step);
                const frame_numbers: []f32 = rows[step * examples.width ..][0..examples.width];
                character_flow.writeRootStep(table.statistics, before, after, frame_numbers);
                before = after;
            }
        }
    }

    /// WHO DANCES IS TOLD HOW LIVELY (`Liveliness`), at `share` of the rows where that is asked, each drawn by itself:
    /// the chunk that begins there is as lively as his goal then says. The ranks among the tracks' own, by which he is
    /// told at play; null where nobody dances.
    pub fn tellHowLively(table: *Table, share: f32, seed: u64) !?Liveliness.Ranks {
        const gpa: Allocator = table.gpa;
        var generator: Random.DefaultPrng = .init(seed);
        table.tellRows(0, share, generator.random());
        var of_dances: ArrayList(f32) = .empty;
        defer of_dances.deinit(gpa);
        for (table.liveliness[0..table.first_answer_row], 0..) |lively, row| {
            if (isToDance(table.goals[row * goal_width ..][0..goal_width])) {
                try of_dances.append(gpa, lively);
            }
        }
        return if (of_dances.items.len > 0) Liveliness.ranksAmong(of_dances.items) else null;
    }

    /// The rows from `first_row` on alone: those of the answers given anew (`answerAnew`).
    pub fn tellRows(
        table: *Table,
        first_row: usize,
        share: f32,
        random: Random,
    ) void {
        for (table.liveliness[first_row..], first_row..) |lively, row| {
            const goal: *[goal_width]f32 = table.goals[row * goal_width ..][0..goal_width];
            if (!isToDance(goal)) {
                continue;
            }
            const is_told: bool = random.float(f32) < share;
            goal[untold_goal_width..].* = if (is_told) .{ lively, 1 } else untold_liveliness;
        }
    }

    /// Of a goal: its action is to dance (`character_input.numbersInto`).
    pub fn isToDance(goal: *const [goal_width]f32) bool {
        const first_action: usize = untold_goal_width - std.enums.values(CharacterInput.Action).len;
        return goal[first_action + @backingInt(CharacterInput.Action.dance)] == 1;
    }

    fn rootPlaceOf(prepared: PreparedTake, frame: usize) RootPlace {
        const bone_at: usize = prepared.at(frame, 0);
        return .{ .position = prepared.local_positions[bone_at], .rotation = prepared.local_rotations[bone_at] };
    }

    pub fn deinit(table: *Table) void {
        const gpa: Allocator = table.gpa;
        gpa.free(table.goals);
        gpa.free(table.liveliness);
        table.examples.deinit(gpa);
        table.statistics.deinit(gpa);
        table.skeleton.deinit(gpa);
        table.* = undefined;
    }

    /// The frames at each end of a track that are left out: smoothed and differenced from one side alone.
    const edge_frames: usize = 8;

    /// The stretches of a track from its frame `from` on, into `ranges`.
    fn cutTrack(
        gpa: Allocator,
        prepared: *const PreparedTake,
        inputs: []const CharacterInput,
        from: usize,
        chunk_frames: usize,
        ranges: *ArrayList(TakeRange),
    ) !void {
        const end: usize = prepared.frame_count - edge_frames;
        var first: usize = from;
        for (from + 1..end + 1) |frame| {
            const is_the_end: bool = frame == end;
            const is_cut: bool = is_the_end or inputs[frame].asksAnew(inputs[frame - 1]);
            if (!is_cut) {
                continue;
            }
            const holds_a_chunk: bool = frame - first >= chunk_frames + 1;
            if (holds_a_chunk) {
                try ranges.append(gpa, .{ .prepared = prepared, .first = first, .count = frame - first });
            }
            first = frame - 1;
        }
    }
};

// ------------------------------------------------------------------------------------------------------------------
// AN IMAGINER KEPT
// ------------------------------------------------------------------------------------------------------------------

/// THE CHUNK AUTOENCODER's SHAPE, by its counts' names in the file's order (`ChunkAutoencoder.weightShape`).
const AutoencoderShape = struct {
    pose_width: u32,
    chunk_frames: u32,
    code_width: u32,
    hidden_layers: u32,
    hidden_width: u32,

    const count: usize = @typeInfo(AutoencoderShape).@"struct".field_names.len;

    fn ofCounts(counts: []const u32) AutoencoderShape {
        return .{
            .pose_width = counts[0],
            .chunk_frames = counts[1],
            .code_width = counts[2],
            .hidden_layers = counts[3],
            .hidden_width = counts[4],
        };
    }

    /// The encoder's layers, from the frame before a chunk and the chunk's frames to its code. Its weights lie first.
    fn encoderWidths(shape: AutoencoderShape, arena: Allocator) ![]usize {
        return shape.layerWidths(arena, (shape.chunk_frames + 1) * shape.pose_width, shape.code_width);
    }

    /// The decoder's layers, from the frame he is at and a code to the chunk's frames. Its weights lie last.
    fn decoderWidths(shape: AutoencoderShape, arena: Allocator) ![]usize {
        return shape.layerWidths(arena, shape.pose_width + shape.code_width, shape.chunk_frames * shape.pose_width);
    }

    fn layerWidths(
        shape: AutoencoderShape,
        arena: Allocator,
        input_width: usize,
        output_width: usize,
    ) ![]usize {
        const widths: []usize = try arena.alloc(usize, shape.hidden_layers + 2);
        @memset(widths, shape.hidden_width);
        widths[0] = input_width;
        widths[widths.len - 1] = output_width;
        return widths;
    }

    /// How many weights the layers of a network `widths` wide have.
    fn weightCount(widths: []const usize) usize {
        var count_of_all: usize = 0;
        for (widths[0 .. widths.len - 1], widths[1..]) |from, to| {
            count_of_all += (from + 1) * to;
        }
        return count_of_all;
    }
};

/// A CODE WRITTEN BY HAND AS A FILE HOLDS IT: what each of its numbers is (`motion_code.MotionCode`), and the body it
/// is played on.
pub const WrittenCode = struct {
    chunk_frames: u32,
    rows: []const motion_code.Row,
    sizes: []const motion_code.Size,
    body: Body,

    const rows_block: []const u8 = "motion_code";
    const sizes_block: []const u8 = "motion_code_sizes";
    const parents_block: []const u8 = "skeleton_parents";
    const limbs_block: []const u8 = "skeleton_limbs";
    const row_numbers: usize = 5;
    /// Of a side: the leg's five joints and its knee's axis, the arm's four joints, and how high the toe stands.
    const limb_numbers: usize = 13;

    /// Its blocks, in `arena`.
    fn blocks(written: WrittenCode, arena: Allocator) ![4]NetworkFile.Block {
        const rows: []f32 = try arena.alloc(f32, written.rows.len * row_numbers);
        for (written.rows, 0..) |row, place| {
            rows[place * row_numbers ..][0..row_numbers].* = .{
                _f32(row.column),
                _f32(row.cosine),
                _f32(@backingInt(row.reading)),
                row.metres,
                _f32(row.size),
            };
        }
        const sizes: []f32 = try arena.alloc(f32, written.sizes.len * 2);
        for (written.sizes, 0..) |size, place| {
            sizes[2 * place ..][0..2].* = .{ _f32(size.first), _f32(size.count) };
        }
        const body: Body = written.body;
        const parents: []f32 = try arena.alloc(f32, body.parents.len);
        for (parents, body.parents) |*number, parent| {
            number.* = _f32(parent);
        }
        const limbs: []f32 = try arena.alloc(f32, 2 * limb_numbers);
        for (body.limbs.legs, body.limbs.arms, body.toes_stand_at, 0..) |leg, arm, toe_stands_at, side| {
            limbs[side * limb_numbers ..][0..limb_numbers].* = .{
                _f32(leg.hips),  _f32(leg.thigh),  _f32(leg.shin),   _f32(leg.foot),
                _f32(leg.toe),   leg.knee_axis[0], leg.knee_axis[1], leg.knee_axis[2],
                _f32(arm.blade), _f32(arm.upper),  _f32(arm.lower),  _f32(arm.hand),
                toe_stands_at,
            };
        }
        const rows_shape: []const u32 = try arena.dupe(u32, &.{ @intCast(written.rows.len), written.chunk_frames });
        const sizes_shape: []const u32 = try arena.dupe(u32, &.{ @intCast(written.sizes.len), 2 });
        const parents_shape: []const u32 = try arena.dupe(u32, &.{@intCast(body.parents.len)});
        const limbs_shape: []const u32 = try arena.dupe(u32, &.{ 2, limb_numbers });
        return .{
            .{ .name = rows_block, .shape = rows_shape, .numbers = rows },
            .{ .name = sizes_block, .shape = sizes_shape, .numbers = sizes },
            .{ .name = parents_block, .shape = parents_shape, .numbers = parents },
            .{ .name = limbs_block, .shape = limbs_shape, .numbers = limbs },
        };
    }

    /// Read back, all of it in `arena`.
    fn read(arena: Allocator, bytes: []const u8) !WrittenCode {
        const row_block: FileBlock = try .read(arena, bytes, rows_block, 2);
        const size_block: FileBlock = try .read(arena, bytes, sizes_block, 2);
        const parent_block: FileBlock = try .read(arena, bytes, parents_block, 1);
        const limb_block: FileBlock = try .read(arena, bytes, limbs_block, 2);
        const row_count: usize = row_block.shape[0];
        const is_whole: bool = row_block.numbers.len == row_count * row_numbers and
            size_block.numbers.len == 2 * size_block.shape[0] and limb_block.numbers.len == 2 * limb_numbers;
        if (!is_whole) {
            return error.NotAnImaginer;
        }
        const rows: []motion_code.Row = try arena.alloc(motion_code.Row, row_count);
        for (rows, 0..) |*row, place| {
            const numbers: []const f32 = row_block.numbers[place * row_numbers ..][0..row_numbers];
            row.* = .{
                .column = @trunc(numbers[0]),
                .cosine = @trunc(numbers[1]),
                .reading = if (numbers[2] == 0) .change else .value,
                .metres = numbers[3],
                .size = @trunc(numbers[4]),
            };
        }
        const sizes: []motion_code.Size = try arena.alloc(motion_code.Size, size_block.shape[0]);
        for (sizes, 0..) |*size, place| {
            const numbers: []const f32 = size_block.rowOf(place);
            size.* = .{ .first = @trunc(numbers[0]), .count = @trunc(numbers[1]) };
        }
        const parents: []i32 = try arena.alloc(i32, parent_block.numbers.len);
        for (parents, parent_block.numbers) |*parent, number| {
            parent.* = @trunc(number);
        }
        var body: Body = .{ .parents = parents, .limbs = undefined, .toes_stand_at = undefined };
        for (&body.limbs.legs, &body.limbs.arms, &body.toes_stand_at, 0..) |*leg, *arm, *toe_stands_at, side| {
            const numbers: []const f32 = limb_block.rowOf(side);
            leg.* = .{
                .hips = @trunc(numbers[0]),
                .thigh = @trunc(numbers[1]),
                .shin = @trunc(numbers[2]),
                .foot = @trunc(numbers[3]),
                .toe = @trunc(numbers[4]),
                .knee_axis = vec(numbers[5], numbers[6], numbers[7]),
            };
            arm.* = .{
                .blade = @trunc(numbers[8]),
                .upper = @trunc(numbers[9]),
                .lower = @trunc(numbers[10]),
                .hand = @trunc(numbers[11]),
            };
            toe_stands_at.* = numbers[12];
        }
        return .{ .chunk_frames = row_block.shape[1], .rows = rows, .sizes = sizes, .body = body };
    }

    /// Whether its numbers are all of a frame laid out so, and of this chunk; its body's bones all there, each after
    /// its parent.
    fn fits(written: WrittenCode, layout: character_flow.PoseLayout) bool {
        const bone_count: usize = layout.bone_count;
        for (written.rows) |row| {
            const has_its_size: bool = row.size == motion_code.Row.no_size or row.size < written.sizes.len;
            if (row.column >= layout.width() or row.cosine >= written.chunk_frames or !has_its_size) {
                return false;
            }
        }
        for (written.body.parents, 0..) |parent, bone| {
            if (parent >= _i32(bone)) {
                return false;
            }
        }
        for (written.body.limbs.legs, written.body.limbs.arms) |leg, arm| {
            const joints = [_]usize{
                leg.hips,  leg.thigh, leg.shin,  leg.foot, leg.toe,
                arm.blade, arm.upper, arm.lower, arm.hand,
            };
            if (std.mem.max(usize, &joints) >= bone_count) {
                return false;
            }
        }
        for (written.sizes) |size| {
            if (size.first + size.count > written.rows.len) {
                return false;
            }
        }
        return written.body.parents.len == bone_count and written.chunk_frames >= 2;
    }

    /// All of it copied into `arena`.
    fn copy(written: WrittenCode, arena: Allocator) !WrittenCode {
        const rows: []const motion_code.Row = try arena.dupe(motion_code.Row, written.rows);
        const sizes: []const motion_code.Size = try arena.dupe(motion_code.Size, written.sizes);
        var body: Body = written.body;
        body.parents = try arena.dupe(i32, written.body.parents);
        return .{ .chunk_frames = written.chunk_frames, .rows = rows, .sizes = sizes, .body = body };
    }
};

/// WHAT AN IMAGINER IS: its networks' weights, and the numbers its frames and its codes are normalised by. As a file
/// (`kit_mlp.NetworkFile`), a block each.
pub const Kept = struct {
    /// Of the frames, with the weight of each of their numbers (`character_flow.writePoseWeights`).
    statistics: PoseStatistics,
    pose_weights: []const f32,
    /// Of the codes (`character_flow_kit.LatentStatistics`).
    codes: CodeNumbers,
    /// What turns a motion into a code and back: an autoencoder, or nobody's lesson.
    code: Code,
    /// Laid out as `ChunkCodeFlow.weightShape` says.
    flow: FileBlock,
    /// How lively the dances he learned are; null: he was never told how lively to dance, and is not at play.
    liveliness: ?Liveliness.Ranks = null,

    pub const CodeNumbers = struct {
        offsets: []const f32,
        scales: []const f32,
        spreads: []const f32,
        lowest: []const f32,
        highest: []const f32,
    };

    pub const Code = union(enum) {
        /// The autoencoder's weights, laid out as `ChunkAutoencoder.weightShape` says.
        learned: FileBlock,
        written: WrittenCode,

        fn width(code: Code) usize {
            return switch (code) {
                .learned => |weights| AutoencoderShape.ofCounts(weights.shape).code_width,
                .written => |written| written.rows.len + written.sizes.len,
            };
        }

        fn chunkFrames(code: Code) usize {
            return switch (code) {
                .learned => |weights| AutoencoderShape.ofCounts(weights.shape).chunk_frames,
                .written => |written| written.chunk_frames,
            };
        }

        /// How many of a chunk's frames can be played: of one written by hand all but the last, for a frame's speed is
        /// read from the next one's (`motion_code.Player`).
        fn mostPlayedFrames(code: Code) usize {
            return switch (code) {
                .learned => code.chunkFrames(),
                .written => code.chunkFrames() - 1,
            };
        }
    };

    const frame_block: []const u8 = "frame_numbers";
    const rest_block: []const u8 = "frame_rest_positions";
    const code_block: []const u8 = "code_numbers";
    const autoencoder_block: []const u8 = "chunk_autoencoder";
    const flow_block: []const u8 = "code_flow";
    const liveliness_block: []const u8 = "dance_liveliness";
    const liveliness_shape = [1]u32{Liveliness.rank_count};

    /// The file's bytes, the caller's, from `gpa`.
    pub fn encode(kept: Kept, gpa: Allocator) ![]u8 {
        var arena_state: ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena: Allocator = arena_state.allocator();
        const statistics: PoseStatistics = kept.statistics;
        const codes: CodeNumbers = kept.codes;
        const frame_rows = [6][]const f32{
            statistics.offsets, statistics.scales,  statistics.spreads,
            statistics.lowest,  statistics.highest, kept.pose_weights,
        };
        const code_rows = [5][]const f32{ codes.offsets, codes.scales, codes.spreads, codes.lowest, codes.highest };
        const frame_numbers: []f32 = try concat(arena, f32, &frame_rows);
        const code_numbers: []f32 = try concat(arena, f32, &code_rows);
        const bone_count: usize = statistics.reference_positions.len;
        const rest_positions: []f32 = try arena.alloc(f32, 3 * bone_count);
        for (statistics.reference_positions, 0..) |position, bone| {
            rest_positions[3 * bone ..][0..3].* = .{ position[0], position[1], position[2] };
        }
        const frame_shape = [2]u32{ frame_rows.len, @intCast(statistics.offsets.len) };
        const code_shape = [2]u32{ code_rows.len, @intCast(codes.offsets.len) };
        const rest_shape = [2]u32{ @intCast(bone_count), 3 };
        var blocks: ArrayList(NetworkFile.Block) = .empty;
        try blocks.appendSlice(arena, &.{
            .{ .name = frame_block, .shape = &frame_shape, .numbers = frame_numbers },
            .{ .name = rest_block, .shape = &rest_shape, .numbers = rest_positions },
            .{ .name = code_block, .shape = &code_shape, .numbers = code_numbers },
        });
        switch (kept.code) {
            .learned => |weights| {
                const of_the_code: NetworkFile.Block =
                    .{ .name = autoencoder_block, .shape = weights.shape, .numbers = weights.numbers };
                try blocks.append(arena, of_the_code);
            },
            .written => |written| {
                const of_the_code: [4]NetworkFile.Block = try written.blocks(arena);
                try blocks.appendSlice(arena, &of_the_code);
            },
        }
        try blocks.append(arena, .{ .name = flow_block, .shape = kept.flow.shape, .numbers = kept.flow.numbers });
        if (kept.liveliness) |*ranks| {
            try blocks.append(arena, .{ .name = liveliness_block, .shape = &liveliness_shape, .numbers = ranks });
        }
        return NetworkFile.encode(gpa, blocks.items);
    }

    /// All of it copied into `arena`, but the networks' weights.
    fn withoutWeights(kept: Kept, arena: Allocator) !Kept {
        const statistics: PoseStatistics = kept.statistics;
        const codes: CodeNumbers = kept.codes;
        const code: Code = switch (kept.code) {
            .learned => |weights| .{ .learned = .{ .shape = try arena.dupe(u32, weights.shape), .numbers = &.{} } },
            .written => |written| .{ .written = try written.copy(arena) },
        };
        return .{
            .statistics = .{
                .layout = statistics.layout,
                .frame_seconds = statistics.frame_seconds,
                .offsets = try arena.dupe(f32, statistics.offsets),
                .scales = try arena.dupe(f32, statistics.scales),
                .spreads = try arena.dupe(f32, statistics.spreads),
                .lowest = try arena.dupe(f32, statistics.lowest),
                .highest = try arena.dupe(f32, statistics.highest),
                .reference_positions = try arena.dupe(Vec, statistics.reference_positions),
            },
            .pose_weights = try arena.dupe(f32, kept.pose_weights),
            .codes = .{
                .offsets = try arena.dupe(f32, codes.offsets),
                .scales = try arena.dupe(f32, codes.scales),
                .spreads = try arena.dupe(f32, codes.spreads),
                .lowest = try arena.dupe(f32, codes.lowest),
                .highest = try arena.dupe(f32, codes.highest),
            },
            .code = code,
            .flow = .{ .shape = try arena.dupe(u32, kept.flow.shape), .numbers = &.{} },
            .liveliness = kept.liveliness,
        };
    }

    /// `bytes` read back, all of it in `arena`: its networks of whatever shape the file says.
    pub fn decode(arena: Allocator, bytes: []const u8) !Kept {
        const rest: FileBlock = try .read(arena, bytes, rest_block, 2);
        const bone_count: usize = rest.shape[0];
        const is_written: bool = try NetworkFile.hasBlock(bytes, WrittenCode.rows_block);
        const layout: character_flow.PoseLayout = .{ .bone_count = bone_count, .has_limbs = is_written };
        const frames: FileBlock = try .read(arena, bytes, frame_block, 2);
        const codes: FileBlock = try .read(arena, bytes, code_block, 2);
        const code: Code = if (is_written)
            .{ .written = try WrittenCode.read(arena, bytes) }
        else
            .{ .learned = try FileBlock.read(arena, bytes, autoencoder_block, AutoencoderShape.count) };
        const flow: FileBlock = try .read(arena, bytes, flow_block, CodeFlowShape.count);
        const is_an_imaginer: bool = rest.shape[1] == 3 and frames.shape[0] == 6 and codes.shape[0] == 5 and
            frames.shape[1] == layout.width();
        const is_of_these_bones: bool = switch (code) {
            .learned => true,
            .written => |written| written.fits(layout),
        };
        if (!is_an_imaginer or !is_of_these_bones) {
            return error.NotAnImaginer;
        }
        const reference_positions: []Vec = try arena.alloc(Vec, bone_count);
        for (reference_positions, 0..) |*position, bone| {
            const numbers: []const f32 = rest.rowOf(bone);
            position.* = vec(numbers[0], numbers[1], numbers[2]);
        }
        const liveliness: ?Liveliness.Ranks = liveliness: {
            const is_told: bool = try NetworkFile.hasBlock(bytes, liveliness_block);
            if (!is_told) {
                break :liveliness null;
            }
            var ranks: Liveliness.Ranks = undefined;
            try NetworkFile.readBlock(bytes, liveliness_block, &liveliness_shape, &ranks);
            break :liveliness ranks;
        };
        return .{
            .statistics = .{
                .layout = layout,
                .frame_seconds = frame_seconds,
                .offsets = try arena.dupe(f32, frames.rowOf(0)),
                .scales = try arena.dupe(f32, frames.rowOf(1)),
                .spreads = try arena.dupe(f32, frames.rowOf(2)),
                .lowest = try arena.dupe(f32, frames.rowOf(3)),
                .highest = try arena.dupe(f32, frames.rowOf(4)),
                .reference_positions = reference_positions,
            },
            .pose_weights = frames.rowOf(5),
            .codes = .{
                .offsets = codes.rowOf(0),
                .scales = codes.rowOf(1),
                .spreads = codes.rowOf(2),
                .lowest = codes.rowOf(3),
                .highest = codes.rowOf(4),
            },
            .code = code,
            .flow = flow,
            .liveliness = liveliness,
        };
    }
};

// ------------------------------------------------------------------------------------------------------------------
// HE, IMAGINED
// ------------------------------------------------------------------------------------------------------------------

/// CHARACTERS IMAGINED SIDE BY SIDE, each asked something of his own. The networks draw the chunks, on the device or on
/// the processor (`Imaginer.draw`), all that are needed at a time; the crowd keeps where each is, and what he plays.
///
///     putOnMotion, putOnBody    where he begins, or begins again
///     gather(inputs)            who needs a chunk: whoever has played his, or is asked something new. A row for each:
///                               the frame he is at (`starts`), what is asked (`goals`), the noise his chunk is drawn
///                               from
///     ... the networks draw a chunk a row, into `chunkOf(rows[row])` ...
///     step(character)           he plays the next frame of his; `playTwoFrames`: that, and the one before it
///
/// `Imaginer.goOn` is the two in the middle.
pub const Crowd = struct {
    gpa: Allocator,
    /// All it keeps but its reader.
    arena: ArenaAllocator,
    reader: Reader,
    statistics: *const PoseStatistics,
    settings: Settings,
    /// [character]: where he is in the world, how many frames of his chunk he has played, and what it was drawn for.
    places: []PoseFrame,
    played: []usize,
    asked: []CharacterInput,
    /// [character]: how lively he dances, a rank among the takes' dances (`Liveliness`).
    dance_ranks: []f32,
    /// [character][number]: the frame each is at, normalised.
    now: []f32,
    /// [character][played frame][number]: the chunk each plays, normalised, its first frame the one after `now`'s.
    chunks: []f32,

    /// Whose chunks are drawn next, a row each.
    rows: ArrayList(u32),
    /// [row][number]: the frames they are at, what is asked of them, and N(0, I) for each number of a code.
    starts: []f32,
    goals: []f32,
    noise: []f32,
    generator: Random.DefaultPrng,

    /// FROM THE BODY HE WAS LAST PUT ON TO HIS MOTION (`easeJump`), of each character: where that body was going, a
    /// frame later, [character][coordinate]; how far from there his first frame was, [character][number], a number a
    /// degree of freedom; and how many frames he has played since.
    carried: []f32,
    jumps: []f32,
    played_since: []usize,

    /// A frame's room: one character stepped at a time. `speeds` and `held_speeds` hold a number a degree of freedom.
    decoded: PoseFrame,
    pose_vector: []f32,
    speeds: []f32,
    held_speeds: []f32,

    pub const Settings = struct {
        characters: usize,
        code_width: usize,
        /// How many frames of a chunk he plays before the next is drawn.
        played_frames: usize,
        /// The dances his imaginer learned, by which everyone is told how lively to dance; null: nobody is.
        liveliness: ?Liveliness.Ranks = null,
        /// Everyone's rank among them, always; null: each his own, which wanders.
        dance_rank: ?f32 = null,
        seed: u64 = 1,
    };

    pub fn init(
        gpa: Allocator,
        stage: *const GenoMotions,
        statistics: *const PoseStatistics,
        settings: Settings,
    ) !Crowd {
        var reader: Reader = try .init(gpa, stage);
        errdefer reader.deinit();
        reader.has_limbs = statistics.layout.has_limbs;
        var arena_state: ArenaAllocator = .init(gpa);
        errdefer arena_state.deinit();
        const arena: Allocator = arena_state.allocator();
        const count: usize = settings.characters;
        const width: usize = statistics.layout.width();
        const bone_count: usize = reader.boneCount();
        const places: []PoseFrame = try arena.alloc(PoseFrame, count);
        for (places) |*place| {
            place.* = try PoseFrame.init(arena, bone_count);
        }
        const played: []usize = try arena.alloc(usize, count);
        @memset(played, settings.played_frames);
        const asked: []CharacterInput = try arena.alloc(CharacterInput, count);
        @memset(asked, .{});
        // From the first each dances his own way: the golden ratio's multiples, less their whole parts, lie evenly
        // however many there are.
        const dance_ranks: []f32 = try arena.alloc(f32, count);
        for (dance_ranks, 0..) |*rank, character| {
            const multiple: f32 = golden_ratio * (_f32(character) + 0.5);
            rank.* = multiple - @floor(multiple);
        }
        const now: []f32 = try arena.alloc(f32, count * width);
        const chunks: []f32 = try arena.alloc(f32, count * settings.played_frames * width);
        const rows: ArrayList(u32) = try .initCapacity(arena, count);
        const starts: []f32 = try arena.alloc(f32, count * width);
        const goals: []f32 = try arena.alloc(f32, count * goal_width);
        const noise: []f32 = try arena.alloc(f32, count * settings.code_width);
        const carried: []f32 = try arena.alloc(f32, count * stage.coordinateCount());
        const jumps: []f32 = try arena.alloc(f32, count * stage.model.dof_count);
        const played_since: []usize = try arena.alloc(usize, count);
        @memset(played_since, eased_frames);
        const decoded: PoseFrame = try .init(arena, bone_count);
        const pose_vector: []f32 = try arena.alloc(f32, width);
        const speeds: []f32 = try arena.alloc(f32, stage.model.dof_count);
        const held_speeds: []f32 = try arena.alloc(f32, stage.model.dof_count);
        return .{
            .gpa = gpa,
            .arena = arena_state,
            .reader = reader,
            .statistics = statistics,
            .settings = settings,
            .places = places,
            .played = played,
            .asked = asked,
            .dance_ranks = dance_ranks,
            .now = now,
            .chunks = chunks,
            .rows = rows,
            .starts = starts,
            .goals = goals,
            .noise = noise,
            .generator = Random.DefaultPrng.init(settings.seed),
            .carried = carried,
            .jumps = jumps,
            .played_since = played_since,
            .decoded = decoded,
            .pose_vector = pose_vector,
            .speeds = speeds,
            .held_speeds = held_speeds,
        };
    }

    pub fn deinit(crowd: *Crowd) void {
        crowd.reader.deinit();
        crowd.arena.deinit();
        crowd.* = undefined;
    }

    fn poseWidth(crowd: *const Crowd) usize {
        return crowd.statistics.layout.width();
    }

    fn nowOf(crowd: *Crowd, character: usize) []f32 {
        const width: usize = crowd.poseWidth();
        return crowd.now[character * width ..][0..width];
    }

    /// The chunk he plays, [played frame][number]: where the networks write the one drawn for him.
    pub fn chunkOf(crowd: *Crowd, character: usize) []f32 {
        const chunk_numbers: usize = crowd.settings.played_frames * crowd.poseWidth();
        return crowd.chunks[character * chunk_numbers ..][0..chunk_numbers];
    }

    /// He is where a body is (`Reader.readBody`), and what he played is forgotten.
    pub fn putOnBody(
        crowd: *Crowd,
        character: usize,
        positions: []const f32,
        velocities: []const f32,
    ) !void {
        const place: *PoseFrame = &crowd.places[character];
        const now: []f32 = crowd.nowOf(character);
        try crowd.reader.readBody(crowd.gpa, crowd.statistics.*, positions, velocities, now, place);
        crowd.played[character] = crowd.settings.played_frames;
        const model: *const rbt.Model = crowd.reader.stage.model;
        const carried: []f32 = crowd.carriedOf(character);
        @memcpy(carried, positions);
        @memcpy(crowd.held_speeds, velocities);
        robot_stream.Mover.holdTurning(model, crowd.held_speeds);
        rbt.integratePos(model, carried, crowd.held_speeds, frame_seconds);
        crowd.played_since[character] = 0;
    }

    fn carriedOf(crowd: *Crowd, character: usize) []f32 {
        const count: usize = crowd.reader.stage.coordinateCount();
        return crowd.carried[character * count ..][0..count];
    }

    /// How far his first frame after the body he was last put on was from where that body was going: a turn of each
    /// joint and a way of his root (`rbt.differentiatePos`).
    pub fn jumpOf(crowd: *Crowd, character: usize) []f32 {
        const count: usize = crowd.reader.stage.model.dof_count;
        return crowd.jumps[character * count ..][0..count];
    }

    /// THE JUMP EASED AWAY. Begun on a body, his motion does not go on from it exactly: a track's simulation bone is
    /// smoothed over what comes after and a body's cannot be, so his first frame would stand a few centimetres and
    /// degrees from where the body was going. That frame is put there, and what lay between is eased out of those that
    /// follow. The networks go on from his own frames, and see nothing of it.
    fn easeJump(crowd: *Crowd, character: usize, coordinates: []f32) void {
        const played: usize = crowd.played_since[character];
        if (played >= eased_frames) {
            return;
        }
        crowd.played_since[character] = played + 1;
        const model: *const rbt.Model = crowd.reader.stage.model;
        const jump: []f32 = crowd.jumpOf(character);
        if (played == 0) {
            rbt.differentiatePos(model, jump, coordinates, crowd.carriedOf(character), 1);
        }
        const share_left: f32 = restSpringShare(f32, jump_rate, _f32(played) * frame_seconds);
        rbt.integratePos(model, coordinates, jump, share_left);
    }

    /// As `putOnBody`, and the stream's two frames there: the body's own pose into `out_now`, and into `out_before`
    /// where it was a frame earlier.
    pub fn answerBody(
        crowd: *Crowd,
        character: usize,
        body: BodyState,
        out_before: []f32,
        out_now: []f32,
    ) !void {
        @memcpy(out_now, body.positions);
        @memcpy(out_before, body.positions);
        rbt.integratePos(crowd.reader.stage.model, out_before, body.velocities, -robot_stream.frame_seconds);
        try crowd.putOnBody(character, body.positions, body.velocities);
    }

    /// He is where a motion has him: at `now`, a frame of the stream's after `before`.
    pub fn putOnMotion(
        crowd: *Crowd,
        character: usize,
        before: []const f32,
        now: []const f32,
    ) !void {
        const model: *const rbt.Model = crowd.reader.stage.model;
        rbt.differentiatePos(model, crowd.speeds, before, now, robot_stream.frame_seconds);
        try crowd.putOnBody(character, now, crowd.speeds);
    }

    /// Everyone needs a chunk, wherever he is in his: the next `gather` has a row for each.
    pub fn forgetChunks(crowd: *Crowd) void {
        @memset(crowd.played, crowd.settings.played_frames);
    }

    /// WHO NEEDS A CHUNK, each asked what `inputs` say - null: he does not play now -: a row for each of them. Before
    /// any of them steps, his chunk is drawn (`chunkOf`).
    pub fn gather(crowd: *Crowd, inputs: []const ?CharacterInput) void {
        const width: usize = crowd.poseWidth();
        const code_width: usize = crowd.settings.code_width;
        const random: Random = crowd.generator.random();
        crowd.rows.clearRetainingCapacity();
        for (inputs, 0..) |asked, character| {
            const input: CharacterInput = asked orelse continue;
            const has_played_his: bool = crowd.played[character] >= crowd.settings.played_frames;
            const goes_on: bool = !has_played_his and !input.asksMuchElse(crowd.asked[character]);
            if (goes_on) {
                continue;
            }
            const row: usize = crowd.rows.items.len;
            crowd.rows.appendAssumeCapacity(@intCast(character));
            crowd.asked[character] = input;
            crowd.played[character] = 0;
            @memcpy(crowd.starts[row * width ..][0..width], crowd.nowOf(character));
            const facing: Quat = crowd.places[character].local_rotations[0];
            const liveliness: ?f32 = if (input.action == .dance) crowd.nextLiveliness(character) else null;
            writeGoal(input, facing, liveliness, crowd.goals[row * goal_width ..][0..goal_width]);
            for (crowd.noise[row * code_width ..][0..code_width]) |*number| {
                number.* = random.floatNorm(f32);
            }
        }
    }

    /// How lively his next chunk of a dance is to be, in m/s; null where nobody is told.
    fn nextLiveliness(crowd: *Crowd, character: usize) ?f32 {
        const ranks: Liveliness.Ranks = crowd.settings.liveliness orelse return null;
        const rank: *f32 = &crowd.dance_ranks[character];
        const unit: f32 = crowd.generator.random().floatNorm(f32);
        rank.* = crowd.settings.dance_rank orelse Liveliness.wandered(rank.*, unit);
        return Liveliness.atRank(ranks, rank.*);
    }

    /// He plays the next frame of his chunk, and is there. His coordinates into `out_coordinates`.
    pub fn step(crowd: *Crowd, character: usize, out_coordinates: []f32) void {
        const width: usize = crowd.poseWidth();
        const frame: []const f32 = crowd.chunkOf(character)[crowd.played[character] * width ..][0..width];
        const place: *PoseFrame = &crowd.places[character];
        const unsmoothed: f32 = 0;
        const statistics: PoseStatistics = crowd.statistics.*;
        character_flow.advancePoseFrame(statistics, frame, unsmoothed, crowd.pose_vector, &crowd.decoded, place);
        @memcpy(crowd.nowOf(character), frame);
        crowd.played[character] += 1;
        crowd.reader.writeCoordinates(place.*, out_coordinates);
        crowd.easeJump(character, out_coordinates);
    }

    /// He plays the next frame of his chunk: the stream's next two after `now`, where he is.
    pub fn playTwoFrames(
        crowd: *Crowd,
        character: usize,
        now: []const f32,
        out_halfway: []f32,
        out_next: []f32,
    ) void {
        crowd.step(character, out_next);
        writeHalfway(crowd.reader.stage.model, now, out_next, crowd.speeds, out_halfway);
    }
};

/// AN IMAGINER ON THE PROCESSOR, read from its file: its flow and its decoder laid out for many rows together
/// (`kit_host`). It draws as `ChunkCodeFlow.sampleRollouts` does, and decodes no more of a chunk than is played.
pub const Imaginer = struct {
    gpa: Allocator,
    /// What the file holds but the networks' weights, which are kept laid out again: their numbers in `kept` are
    /// empty.
    arena: ArenaAllocator,
    kept: Kept,
    settings: Settings,
    flow: HostSkipNetwork,
    /// What the flow's network says of a code, and whether it reads each of its numbers at one size.
    answers: FlowAnswers,
    unit_inputs: bool,
    decoder: Decoder,

    /// WHAT TURNS A CODE INTO FRAMES: an autoencoder's half, or the code itself where it is written by hand, which
    /// each room's own player plays.
    pub const Decoder = union(enum) {
        learned: HostNetwork,
        written: MotionCode,

        fn deinit(decoder: *Decoder, gpa: Allocator) void {
            switch (decoder.*) {
                .learned => |*network| network.deinit(gpa),
                .written => |*code| code.deinit(),
            }
            decoder.* = undefined;
        }
    };

    pub const Settings = struct {
        /// How many frames of a chunk are played before the next is drawn: 0.3 s.
        played_frames: usize = 9,
        /// HOW MANY LOOKS THE FLOW TAKES AT A CHUNK, and whether in pairs (`drawChunks`). A step that goes as the look
        /// at its start says falls short: of what nothing decides, four of them keep 0.72 of the size it should have.
        /// In pairs the second look is from halfway, and the step goes as it says: two such steps keep 0.98.
        euler_steps: usize = 4,
        looks_in_pairs: bool = false,
        /// HOW MANY TIMES WHAT IS ASKED COUNTS (`countGoals`): above 1 he does more of it than he learned to, and what
        /// he does is less varied. 1: once, and each look is taken once in place of twice.
        goal_guidance: f32 = 1,
        /// How lively he dances, a rank among the dances he learned (`Liveliness`); null: up and down, as they go.
        dance_rank: ?f32 = null,
        /// Of a code written by hand (`motion_code.Player`): how movement is brought to the size that the flow says -
        /// null: it is played as it was drawn -, and whether the feet and the hands are reached for.
        energy: ?motion_code.Energy = .{},
        reaches: bool = true,
    };

    pub fn init(gpa: Allocator, file_bytes: []const u8, settings: Settings) !Imaginer {
        var read_arena: ArenaAllocator = .init(gpa);
        defer read_arena.deinit();
        const read: Kept = try .decode(read_arena.allocator(), file_bytes);
        const code_width: usize = read.codes.offsets.len;
        const pose_width: usize = read.statistics.layout.width();
        const flow_counts: []const u32 = read.flow.shape;
        const flow_shape: CodeFlowShape = .{
            .code_width = flow_counts[0],
            .pose_width = flow_counts[1],
            .goal_width = flow_counts[2],
            .hidden_width = flow_counts[3],
            .depth = flow_counts[4],
            .path_scaling = flow_counts[5],
            .shortcut_levels = flow_counts[6],
            .mean_flow = flow_counts[7],
            .goal_gain_column = flow_counts[8],
            .answers = flow_counts[9],
            .unit_inputs = flow_counts[10],
        };
        const answers: FlowAnswers = std.enums.fromInt(FlowAnswers, flow_shape.answers) orelse {
            return error.NotAnImaginer;
        };
        const is_plain: bool = flow_shape.path_scaling == 1 and flow_shape.shortcut_levels == 0 and
            flow_shape.mean_flow == 0 and flow_shape.goal_gain_column == 0;
        const can_be_told: bool = flow_shape.goal_width == goal_width;
        const is_never_told: bool = flow_shape.goal_width == untold_goal_width and read.liveliness == null;
        const goes_together: bool = (can_be_told or is_never_told) and flow_shape.code_width == code_width and
            read.code.width() == code_width and flow_shape.pose_width == pose_width and
            settings.played_frames <= read.code.mostPlayedFrames();
        const network_shape: kit_mlp.KitSkipNetwork.Shape = .{
            .input_width = flow_shape.code_width + flow_shape.pose_width + flow_shape.goal_width + 1,
            .hidden_width = flow_shape.hidden_width,
            .depth = flow_shape.depth,
            .output_width = flow_shape.code_width,
        };
        const has_its_weights: bool = read.flow.numbers.len == kit_mlp.KitSkipNetwork.parameterCountOf(network_shape);
        if (!is_plain or !goes_together or !has_its_weights) {
            return error.NotAnImaginer;
        }
        var flow: HostSkipNetwork = try .init(gpa, network_shape, read.flow.numbers);
        errdefer flow.deinit(gpa);
        var decoder: Decoder = try makeDecoder(gpa, read_arena.allocator(), read, settings.played_frames);
        errdefer decoder.deinit(gpa);
        var arena: ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        return .{
            .gpa = gpa,
            .kept = try read.withoutWeights(arena.allocator()),
            .arena = arena,
            .settings = settings,
            .flow = flow,
            .answers = answers,
            .unit_inputs = flow_shape.unit_inputs != 0,
            .decoder = decoder,
        };
    }

    /// What turns the codes of what was `read` into frames: the last of the autoencoder's weights, or the code itself.
    fn makeDecoder(
        gpa: Allocator,
        arena: Allocator,
        read: Kept,
        played_frames: usize,
    ) !Decoder {
        const weights: FileBlock = switch (read.code) {
            .learned => |weights| weights,
            .written => |written| {
                const code: MotionCode = try .ofRows(gpa, written.chunk_frames, written.rows, written.sizes);
                return .{ .written = code };
            },
        };
        const shape: AutoencoderShape = .ofCounts(weights.shape);
        const pose_width: usize = read.statistics.layout.width();
        const widths: []const usize = try shape.decoderWidths(arena);
        const its_weights: usize = AutoencoderShape.weightCount(widths);
        const has_its_weights: bool = shape.pose_width == pose_width and weights.numbers.len > its_weights;
        if (!has_its_weights) {
            return error.NotAnImaginer;
        }
        const numbers: []const f32 = weights.numbers[weights.numbers.len - its_weights ..];
        return .{ .learned = try HostNetwork.init(gpa, widths, numbers, played_frames * pose_width) };
    }

    /// How many numbers the played frames of a chunk are.
    pub fn chunkNumbers(imaginer: *const Imaginer) usize {
        return imaginer.settings.played_frames * imaginer.kept.statistics.layout.width();
    }

    /// ONE NOBODY TAUGHT, for tests: networks of zeros, whose chunks hold the frame they begin on. He goes on as he
    /// went, stiff. Its frames are read as ten seconds of two characters are.
    pub fn initUntaught(gpa: Allocator, stage: *const GenoMotions) !Imaginer {
        return initUnlearned(gpa, stage, goal_width, 0);
    }

    /// As `initUntaught`, reading so many of a goal's numbers, its weights drawn from N(0, 1) times `weight_spread`.
    fn initUnlearned(
        gpa: Allocator,
        stage: *const GenoMotions,
        asked_width: u32,
        weight_spread: f32,
    ) !Imaginer {
        var arena_state: ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena: Allocator = arena_state.allocator();
        var tracks: Tracks = try .play(gpa, stage, .{ .characters = 2 }, 10);
        defer tracks.deinit();
        var reader: Reader = try .init(gpa, stage);
        defer reader.deinit();
        var table: Table = try .init(gpa, &reader, tracks, &.{}, 16);
        defer table.deinit();
        const pose_width: u32 = @intCast(table.statistics.layout.width());
        const code_width: u32 = 4;
        const hidden_width: u32 = 8;
        const encoder_numbers: usize = (17 * pose_width + 1) * hidden_width + (hidden_width + 1) * code_width;
        const decoder_numbers: usize =
            (pose_width + code_width + 1) * hidden_width + (hidden_width + 1) * 16 * pose_width;
        const flow_numbers: usize = kit_mlp.KitSkipNetwork.parameterCountOf(.{
            .input_width = code_width + pose_width + asked_width + 1,
            .hidden_width = hidden_width,
            .depth = 2,
            .output_width = code_width,
        });
        const weights: []f32 = try arena.alloc(f32, encoder_numbers + decoder_numbers + flow_numbers);
        var generator: Random.DefaultPrng = .init(1);
        for (weights) |*weight| {
            weight.* = weight_spread * generator.random().floatNorm(f32);
        }
        const zeros: []f32 = try arena.alloc(f32, code_width);
        @memset(zeros, 0);
        const ones: []f32 = try arena.alloc(f32, pose_width);
        @memset(ones, 1);
        const kept: Kept = .{
            .statistics = table.statistics,
            .pose_weights = ones,
            .codes = .{
                .offsets = zeros,
                .scales = ones[0..code_width],
                .spreads = ones[0..code_width],
                .lowest = zeros,
                .highest = ones[0..code_width],
            },
            .code = .{ .learned = .{
                .shape = &.{ pose_width, 16, code_width, 1, hidden_width },
                .numbers = weights[0 .. encoder_numbers + decoder_numbers],
            } },
            .flow = .{
                .shape = &.{ code_width, pose_width, asked_width, hidden_width, 2, 1, 0, 0, 0, 0, 0 },
                .numbers = weights[encoder_numbers + decoder_numbers ..],
            },
        };
        return Imaginer.init(gpa, try kept.encode(arena), .{});
    }

    pub fn deinit(imaginer: *Imaginer) void {
        imaginer.decoder.deinit(imaginer.gpa);
        imaginer.flow.deinit(imaginer.gpa);
        imaginer.arena.deinit();
        imaginer.* = undefined;
    }

    /// A crowd whose chunks this imaginer draws.
    pub fn makeCrowd(
        imaginer: *const Imaginer,
        gpa: Allocator,
        stage: *const GenoMotions,
        characters: usize,
        seed: u64,
    ) !Crowd {
        return Crowd.init(gpa, stage, &imaginer.kept.statistics, .{
            .characters = characters,
            .code_width = imaginer.kept.codes.offsets.len,
            .played_frames = imaginer.settings.played_frames,
            .liveliness = imaginer.kept.liveliness,
            .dance_rank = imaginer.settings.dance_rank,
            .seed = seed,
        });
    }

    /// WHAT DRAWING WORKS IN, for as many rows together as it is made for: one a thread.
    pub const Room = struct {
        arena: ArenaAllocator,
        most_rows: usize,
        /// [row][number], packed: the flow's inputs, the codes on their way and halfway along a step, the flow's
        /// velocities - and those with nothing asked (`countGoals`); a learned decoder's inputs, and the chunks.
        inputs: []f32,
        points: []f32,
        halfway: []f32,
        velocities: []f32,
        free_velocities: []f32,
        decoder_inputs: []f32,
        chunks: []f32,
        flow: HostSkipNetwork.Room,
        decoder: []f32,
        /// Of a code written by hand: who plays it.
        player: ?motion_code.Player,

        pub fn init(gpa: Allocator, imaginer: *const Imaginer, most_rows: usize) !Room {
            var arena_state: ArenaAllocator = .init(gpa);
            errdefer arena_state.deinit();
            const arena: Allocator = arena_state.allocator();
            const shape: kit_mlp.KitSkipNetwork.Shape = imaginer.flow.shape;
            const inputs: []f32 = try arena.alloc(f32, most_rows * shape.input_width);
            const points: []f32 = try arena.alloc(f32, most_rows * shape.output_width);
            const halfway: []f32 = try arena.alloc(f32, most_rows * shape.output_width);
            const velocities: []f32 = try arena.alloc(f32, most_rows * shape.output_width);
            const free_velocities: []f32 = try arena.alloc(f32, most_rows * shape.output_width);
            const chunks: []f32 = try arena.alloc(f32, most_rows * imaginer.chunkNumbers());
            const flow: HostSkipNetwork.Room = try .init(arena, shape, most_rows);
            var decoder_inputs: []f32 = &.{};
            var decoder: []f32 = &.{};
            var player: ?motion_code.Player = null;
            switch (imaginer.decoder) {
                .learned => |network| {
                    decoder_inputs = try arena.alloc(f32, most_rows * network.input_width);
                    decoder = try arena.alloc(f32, network.roomNumbers(most_rows));
                },
                .written => |*code| {
                    const written: WrittenCode = imaginer.kept.code.written;
                    const played: motion_code.Player.Settings = .{
                        .played_frames = imaginer.settings.played_frames,
                        .energy = imaginer.settings.energy,
                        .reaches = imaginer.settings.reaches,
                    };
                    const statistics: *const PoseStatistics = &imaginer.kept.statistics;
                    player = try motion_code.Player.init(gpa, code, statistics, written.body, played);
                },
            }
            return .{
                .arena = arena_state,
                .most_rows = most_rows,
                .inputs = inputs,
                .points = points,
                .halfway = halfway,
                .velocities = velocities,
                .free_velocities = free_velocities,
                .decoder_inputs = decoder_inputs,
                .chunks = chunks,
                .flow = flow,
                .decoder = decoder,
                .player = player,
            };
        }

        pub fn deinit(room: *Room) void {
            if (room.player) |*player| {
                player.deinit();
            }
            room.arena.deinit();
            room.* = undefined;
        }
    };

    /// EVERYONE IN A CROWD HAS A CHUNK TO PLAY, each asked what `inputs` say - null: he does not play now -: whoever
    /// needs one is drawn his.
    pub fn goOn(
        imaginer: *const Imaginer,
        room: *Room,
        crowd: *Crowd,
        inputs: []const ?CharacterInput,
    ) void {
        crowd.gather(inputs);
        const row_count: usize = crowd.rows.items.len;
        var first_row: usize = 0;
        while (first_row < row_count) : (first_row += room.most_rows) {
            imaginer.draw(room, crowd, first_row, @min(first_row + room.most_rows, row_count));
        }
    }

    /// THE CHUNKS OF A CROWD's ROWS from `first_row` to `end_row`, drawn: each into the chunk of whom it is for.
    pub fn draw(
        imaginer: *const Imaginer,
        room: *Room,
        crowd: *Crowd,
        first_row: usize,
        end_row: usize,
    ) void {
        const pose_width: usize = crowd.poseWidth();
        const code_width: usize = crowd.settings.code_width;
        const chunks: []const f32 = imaginer.drawChunks(
            room,
            crowd.starts[first_row * pose_width .. end_row * pose_width],
            crowd.goals[first_row * goal_width .. end_row * goal_width],
            crowd.noise[first_row * code_width .. end_row * code_width],
        );
        const chunk_numbers: usize = imaginer.chunkNumbers();
        for (crowd.rows.items[first_row..end_row], 0..) |character, row| {
            @memcpy(crowd.chunkOf(character), chunks[row * chunk_numbers ..][0..chunk_numbers]);
        }
    }

    /// A CHUNK FOR EACH OF MANY ROWS: `starts` the frames they go on from, `goals` what is asked of them, `noise` what
    /// each is drawn from, [row][number]. From its noise, spread as the codes are, a code is carried to where codes lie
    /// by the flow's velocities (`look`), in steps of time as the settings say; decoded, it is the chunk's frames
    /// (`ChunkCodeFlow.sampleChunkHost`). The played ones, [row][frame][number], in `room`.
    pub fn drawChunks(
        imaginer: *const Imaginer,
        room: *Room,
        starts: []const f32,
        goals: []const f32,
        noise: []const f32,
    ) []const f32 {
        const statistics: PoseStatistics = imaginer.kept.statistics;
        const codes: Kept.CodeNumbers = imaginer.kept.codes;
        const code_width: usize = codes.offsets.len;
        const pose_width: usize = statistics.layout.width();
        const row_count: usize = starts.len / pose_width;
        const fits: bool = row_count <= room.most_rows and goals.len == row_count * goal_width and
            noise.len == row_count * code_width;
        assertf(fits, @src(), "{d} rows in a room for {d}", .{ row_count, room.most_rows });
        // A row of the flow's: the code on its way, the frame, what is asked, the time.
        imaginer.putStarts(room, starts);
        imaginer.putGoals(room, row_count, goals);
        const points: []f32 = room.points[0 .. row_count * code_width];
        for (points, noise, 0..) |*point, unit, place| {
            point.* = codes.spreads[place % code_width] * unit;
        }
        const velocities: []const f32 = room.velocities[0..points.len];
        const in_pairs: bool = imaginer.settings.looks_in_pairs;
        const steps: usize = if (in_pairs) imaginer.settings.euler_steps / 2 else imaginer.settings.euler_steps;
        const step_share: f32 = 1 / _f32(steps);
        for (0..steps) |step| {
            const time: f32 = _f32(step) * step_share;
            imaginer.look(room, row_count, goals, points, time);
            if (in_pairs) {
                const halfway: []f32 = room.halfway[0..points.len];
                for (halfway, points, velocities) |*there, point, velocity| {
                    there.* = point + 0.5 * step_share * velocity;
                }
                imaginer.look(room, row_count, goals, halfway, time + 0.5 * step_share);
            }
            for (points, velocities) |*point, velocity| {
                point.* += step_share * velocity;
            }
        }
        for (points, 0..) |*point, place| {
            const number: usize = place % code_width;
            const held: f32 = clamp(point.*, codes.lowest[number], codes.highest[number]);
            point.* = held * codes.scales[number] + codes.offsets[number];
        }
        return imaginer.decodeChunks(room, starts, points);
    }

    /// HOW MUCH OF CODES HE LEAVES UNEXPLAINED, seen through `noise` as they are at the flow time `time`: `codes` as an
    /// `Encoder` writes them, [row][number], of the chunks that go on from `starts`. Of every number, what lies between
    /// the clean code he takes this for and the code itself, over that number's own spread, squared; the mean of them
    /// all. Who knows a motion leaves nothing, and who knows no more than what codes are like at large leaves 1.
    pub fn unexplained(
        imaginer: *const Imaginer,
        room: *Room,
        starts: []const f32,
        goals: []const f32,
        codes: []const f32,
        noise: []const f32,
        time: f32,
    ) f32 {
        const numbers: Kept.CodeNumbers = imaginer.kept.codes;
        const code_width: usize = numbers.offsets.len;
        const row_count: usize = codes.len / code_width;
        assertf(row_count <= room.most_rows, @src(), "{d} rows in a room for {d}", .{ row_count, room.most_rows });
        const points: []f32 = room.points[0..codes.len];
        const clean: []f32 = room.halfway[0..codes.len];
        for (points, clean, codes, noise, 0..) |*point, *its_clean, code, unit, place| {
            const number: usize = place % code_width;
            its_clean.* = (code - numbers.offsets[number]) / numbers.scales[number];
            point.* = (1 - time) * numbers.spreads[number] * unit + time * its_clean.*;
        }
        imaginer.putStarts(room, starts);
        imaginer.putGoals(room, row_count, goals);
        imaginer.look(room, row_count, goals, points, time);
        var squares: f64 = 0;
        for (points, clean, room.velocities[0..codes.len], 0..) |point, its_clean, velocity, place| {
            const taken_for: f32 = point + (1 - time) * velocity;
            const off: f32 = (taken_for - its_clean) / numbers.spreads[place % code_width];
            squares += off * off;
        }
        return @floatCast(squares / _f64(codes.len));
    }

    /// THE FLOW's VELOCITIES at `points`, the codes on their way at `time`, into `room.velocities`: what the network
    /// says there (`FlowAnswers`), what is asked counted as often as the settings say.
    fn look(
        imaginer: *const Imaginer,
        room: *Room,
        row_count: usize,
        goals: []const f32,
        points: []const f32,
        time: f32,
    ) void {
        const spreads: []const f32 = imaginer.kept.codes.spreads;
        const code_width: usize = spreads.len;
        const input_width: usize = imaginer.flow.shape.input_width;
        // Halfway between noise and code a point is smaller than at either end: read as large at every time.
        const path_scale: f32 = 1 / @sqrt(time * time + (1 - time) * (1 - time));
        for (0..row_count) |row| {
            const input: []f32 = room.inputs[row * input_width ..][0..input_width];
            input[input_width - 1] = time;
            const of_row: []const f32 = points[row * code_width ..][0..code_width];
            for (input[0..code_width], of_row, spreads) |*read, point, spread| {
                read.* = path_scale * point * character_flow_kit.inputScaleHost(imaginer.unit_inputs, spread);
            }
        }
        const velocities: []f32 = room.velocities[0..points.len];
        imaginer.flow.forward(row_count, room.inputs, room.flow, velocities);
        const counts_once: bool = imaginer.settings.goal_guidance == 1;
        if (!counts_once) {
            imaginer.countGoals(room, row_count, goals);
        }
        for (velocities, points, 0..) |*velocity, point, place| {
            const answer: f32 = spreads[place % code_width] * velocity.*;
            velocity.* = imaginer.answers.velocityAt(answer, point, time);
        }
    }

    /// The frame that each row's chunk goes on from, into the flow's inputs.
    fn putStarts(imaginer: *const Imaginer, room: *Room, starts: []const f32) void {
        const input_width: usize = imaginer.flow.shape.input_width;
        const code_width: usize = imaginer.flow.shape.output_width;
        const pose_width: usize = imaginer.kept.statistics.layout.width();
        for (0..starts.len / pose_width) |row| {
            const input: []f32 = room.inputs[row * input_width ..][0..input_width];
            @memcpy(input[code_width..][0..pose_width], starts[row * pose_width ..][0..pose_width]);
        }
    }

    /// What is asked of each row, into the flow's inputs: of a goal, as many numbers as this imaginer reads. Null:
    /// nothing is, every number 0, as where a goal was left out while he learned
    /// (`KinematicFlowSettings.goal_drop_share`).
    fn putGoals(
        imaginer: *const Imaginer,
        room: *Room,
        row_count: usize,
        goals: ?[]const f32,
    ) void {
        const input_width: usize = imaginer.flow.shape.input_width;
        const goal_at: usize = imaginer.flow.shape.output_width + imaginer.kept.statistics.layout.width();
        const time_at: usize = input_width - 1;
        for (0..row_count) |row| {
            const read: []f32 = room.inputs[row * input_width ..][goal_at..time_at];
            if (goals) |asked| {
                @memcpy(read, asked[row * goal_width ..][0..read.len]);
            } else {
                @memset(read, 0);
            }
        }
    }

    /// WHAT IS ASKED COUNTED `Settings.goal_guidance` TIMES (classifier-free guidance): the look `room.velocities` was
    /// taken at is taken again with nothing asked, and what the asking changed is counted so many times.
    fn countGoals(
        imaginer: *const Imaginer,
        room: *Room,
        row_count: usize,
        goals: []const f32,
    ) void {
        const count: usize = row_count * imaginer.flow.shape.output_width;
        const free_velocities: []f32 = room.free_velocities[0..count];
        imaginer.putGoals(room, row_count, null);
        imaginer.flow.forward(row_count, room.inputs, room.flow, free_velocities);
        imaginer.putGoals(room, row_count, goals);
        for (room.velocities[0..count], free_velocities) |*velocity, free| {
            velocity.* = free + imaginer.settings.goal_guidance * (velocity.* - free);
        }
    }

    /// The chunks that codes say, as the encoder writes them, each after its frame of `starts`: the played frames,
    /// [row][frame][number], in `room`.
    pub fn decodeChunks(
        imaginer: *const Imaginer,
        room: *Room,
        starts: []const f32,
        codes: []const f32,
    ) []const f32 {
        const statistics: PoseStatistics = imaginer.kept.statistics;
        const pose_width: usize = statistics.layout.width();
        const code_width: usize = imaginer.kept.codes.offsets.len;
        const row_count: usize = starts.len / pose_width;
        const chunk_numbers: usize = imaginer.chunkNumbers();
        const chunks: []f32 = room.chunks[0 .. row_count * chunk_numbers];
        const decoder: HostNetwork = switch (imaginer.decoder) {
            .learned => |network| network,
            .written => {
                const player: *motion_code.Player = &room.player.?;
                for (0..row_count) |row| {
                    const start: []const f32 = starts[row * pose_width ..][0..pose_width];
                    const code: []const f32 = codes[row * code_width ..][0..code_width];
                    player.play(start, code, chunks[row * chunk_numbers ..][0..chunk_numbers]);
                }
                return chunks;
            },
        };
        const decoder_width: usize = pose_width + code_width;
        for (0..row_count) |row| {
            const input: []f32 = room.decoder_inputs[row * decoder_width ..][0..decoder_width];
            @memcpy(input[0..pose_width], starts[row * pose_width ..][0..pose_width]);
            @memcpy(input[pose_width..], codes[row * code_width ..][0..code_width]);
        }
        decoder.forward(row_count, room.decoder_inputs, room.decoder, chunks);
        for (0..row_count) |row| {
            const start: []const f32 = starts[row * pose_width ..][0..pose_width];
            const chunk: []f32 = chunks[row * chunk_numbers ..][0..chunk_numbers];
            for (0..imaginer.settings.played_frames) |frame| {
                const pose: []f32 = chunk[frame * pose_width ..][0..pose_width];
                for (pose, start, statistics.spreads) |*number, before, spread| {
                    const change: f32 = number.*;
                    number.* = before + spread * change;
                }
                statistics.clipNormalised(pose);
            }
        }
        return chunks;
    }
};

/// AN IMAGINER's ENCODER ON THE PROCESSOR: a chunk of frames as its code. Play has no use for it; it is here to measure
/// what a code keeps of a motion.
pub const Encoder = struct {
    gpa: Allocator,
    writer: Writer,
    chunk_frames: usize,
    window_width: usize,
    code_width: usize,

    const Writer = union(enum) {
        learned: HostNetwork,
        written: ByHand,
    };

    /// A code written by hand, and what the frames it is written of are normalised by, in `arena`.
    const ByHand = struct {
        arena: ArenaAllocator,
        code: MotionCode,
        statistics: PoseStatistics,
    };

    pub fn init(gpa: Allocator, file_bytes: []const u8) !Encoder {
        var arena_state: ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena: Allocator = arena_state.allocator();
        const kept: Kept = try .decode(arena, file_bytes);
        const chunk_frames: usize = kept.code.chunkFrames();
        const code_width: usize = kept.code.width();
        const writer: Writer = switch (kept.code) {
            .learned => |weights| learned: {
                const shape: AutoencoderShape = .ofCounts(weights.shape);
                const widths: []const usize = try shape.encoderWidths(arena);
                const encoder_weights: []const f32 = weights.numbers[0..AutoencoderShape.weightCount(widths)];
                break :learned .{ .learned = try HostNetwork.init(gpa, widths, encoder_weights, code_width) };
            },
            .written => |written| by_hand: {
                var own_arena: ArenaAllocator = .init(gpa);
                errdefer own_arena.deinit();
                const own: Kept = try kept.withoutWeights(own_arena.allocator());
                const code: MotionCode = try .ofRows(gpa, chunk_frames, written.rows, written.sizes);
                break :by_hand .{ .written = .{ .arena = own_arena, .code = code, .statistics = own.statistics } };
            },
        };
        return .{
            .gpa = gpa,
            .writer = writer,
            .chunk_frames = chunk_frames,
            .window_width = (chunk_frames + 1) * kept.statistics.layout.width(),
            .code_width = code_width,
        };
    }

    pub fn deinit(encoder: *Encoder) void {
        switch (encoder.writer) {
            .learned => |*network| network.deinit(encoder.gpa),
            .written => |*by_hand| {
                by_hand.code.deinit();
                by_hand.arena.deinit();
            },
        }
        encoder.* = undefined;
    }

    /// How many numbers `encode` works in, for so many rows.
    pub fn roomNumbers(encoder: *const Encoder, row_count: usize) usize {
        return switch (encoder.writer) {
            .learned => |network| network.roomNumbers(row_count),
            .written => 0,
        };
    }

    /// The codes of windows, [row][number]: each the frame before a chunk and the chunk's frames, normalised.
    /// `room` holds `roomNumbers(row_count)` numbers.
    pub fn encode(
        encoder: *const Encoder,
        windows: []const f32,
        room: []f32,
        out_codes: []f32,
    ) void {
        const width: usize = encoder.window_width;
        const row_count: usize = windows.len / width;
        switch (encoder.writer) {
            .learned => |network| network.forward(row_count, windows, room, out_codes),
            .written => |by_hand| {
                for (0..row_count) |row| {
                    const out_code: []f32 = out_codes[row * encoder.code_width ..][0..encoder.code_width];
                    by_hand.code.write(by_hand.statistics, windows[row * width ..][0..width], out_code);
                }
            },
        }
    }
};

/// ONE CHARACTER, STEERED AS HE PLAYS: an imaginer's, a frame of the stream's at a time, as motion matching's is
/// (`robot_stream.Character`). He makes two frames together, and is asked anew at the first of them.
pub const Character = struct {
    gpa: Allocator,
    imaginer: *const Imaginer,
    crowd: Crowd,
    room: Imaginer.Room,
    /// His newest frame; and the one after it, where it is made already.
    coordinates: []f32,
    coming: []f32,
    is_next_made: bool = false,
    halfway: []f32,

    /// Where a motion has him: at `now`, a frame of the stream's after `before`. His draws are `seed`'s.
    pub fn init(
        gpa: Allocator,
        stage: *const GenoMotions,
        imaginer: *const Imaginer,
        seed: u64,
        before: []const f32,
        now: []const f32,
    ) !Character {
        const one: usize = 1;
        var crowd: Crowd = try imaginer.makeCrowd(gpa, stage, one, seed);
        errdefer crowd.deinit();
        try crowd.putOnMotion(0, before, now);
        var room: Imaginer.Room = try .init(gpa, imaginer, one);
        errdefer room.deinit();
        const coordinates: []f32 = try gpa.dupe(f32, now);
        errdefer gpa.free(coordinates);
        const coming: []f32 = try gpa.alloc(f32, now.len);
        errdefer gpa.free(coming);
        const halfway: []f32 = try gpa.alloc(f32, now.len);
        return .{
            .gpa = gpa,
            .imaginer = imaginer,
            .crowd = crowd,
            .room = room,
            .coordinates = coordinates,
            .coming = coming,
            .halfway = halfway,
        };
    }

    pub fn deinit(character: *Character) void {
        character.room.deinit();
        character.crowd.deinit();
        character.gpa.free(character.coordinates);
        character.gpa.free(character.coming);
        character.gpa.free(character.halfway);
        character.* = undefined;
    }

    /// One frame, 1/60 s, asked `input`.
    pub fn step(character: *Character, input: CharacterInput) void {
        const now: []f32 = character.coordinates;
        if (character.is_next_made) {
            @memcpy(now, character.coming);
            character.is_next_made = false;
            return;
        }
        character.imaginer.goOn(&character.room, &character.crowd, &.{input});
        character.crowd.playTwoFrames(0, now, character.halfway, character.coming);
        @memcpy(now, character.halfway);
        character.is_next_made = true;
    }

    /// Geno's joint coordinates of the newest frame, as `robot_stream.Character.poseInto`.
    pub fn poseInto(character: *const Character, out_coordinates: []f32) void {
        @memcpy(out_coordinates, character.coordinates);
    }

    /// BEGUN AGAIN FROM A BODY, whose own pose goes into `out_now`, and where it was a frame earlier into `out_before`.
    pub fn answerBody(
        character: *Character,
        body: BodyState,
        out_before: []f32,
        out_now: []f32,
    ) !void {
        try character.crowd.answerBody(0, body, out_before, out_now);
        @memcpy(character.coordinates, out_now);
        character.is_next_made = false;
    }
};

// ------------------------------------------------------------------------------------------------------------------
// A STREAM LED BY HIM
// ------------------------------------------------------------------------------------------------------------------

/// How low his hips are when he lies, and how high when he is on his feet, in metres.
const lying_under: f32 = 0.35;
const on_his_feet_over: f32 = 0.7;

/// WHAT HE IS DOING, in motion matching's words, asked `action` and his hips `hips_height` over the floor: no way of
/// the takes' says it for him.
fn doingOf(action: CharacterInput.Action, hips_height: f32) Doing {
    const is_on_his_feet: bool = hips_height > on_his_feet_over;
    if (action.isLie()) {
        return if (hips_height < lying_under) .lying else .going_down;
    }
    if (!is_on_his_feet) {
        return .getting_up;
    }
    return if (action == .dance) .dancing else .travelling;
}

/// LEADERS IMAGINED, for a training stream's first characters (`Stream.OtherLeader`). Behind motion matching alone a
/// policy never meets the leader it is to follow at play, whose feet slide a little and whose steps are his own.
/// (CLoSD's tracker got up 98 times of 100 trained behind its planner, 53 before: arXiv 2410.03441.)
///
/// THEY PLAY IN BANDS, `band_characters` side by side on one thread, their chunks drawn IN STEP: everyone's at once as
/// a round begins and every `played_frames` after, and between two of those only his who is asked something new. A row
/// drawn alone costs five of a band's (`kit_host`).
///
/// They are one stream's for as long as it lives: each goes on, round after round, from where he is.
pub const Leaders = struct {
    gpa: Allocator,
    characters: usize,
    bands: []Band,

    pub const Options = struct {
        characters: usize,
        band_characters: usize = 8,
        seed: u64 = 1,
    };

    pub fn init(
        gpa: Allocator,
        stage: *const GenoMotions,
        imaginer: *const Imaginer,
        options: Options,
    ) !Leaders {
        const most_a_band: usize = options.band_characters;
        const bands: []Band = try gpa.alloc(Band, (options.characters + most_a_band - 1) / most_a_band);
        errdefer gpa.free(bands);
        var made: usize = 0;
        errdefer for (bands[0..made]) |*band| {
            band.deinit(gpa);
        };
        for (bands, 0..) |*band, index| {
            const first: usize = index * most_a_band;
            const count: usize = @min(most_a_band, options.characters - first);
            band.* = try Band.init(gpa, stage, imaginer, first, count, options.seed + index);
            made += 1;
        }
        return .{ .gpa = gpa, .characters = options.characters, .bands = bands };
    }

    pub fn deinit(leaders: *Leaders) void {
        for (leaders.bands) |*band| {
            band.deinit(leaders.gpa);
        }
        leaders.gpa.free(leaders.bands);
        leaders.* = undefined;
    }

    /// One of a crowd.
    const Member = struct { crowd: *Crowd, member: usize };

    fn memberOf(leaders: *Leaders, character: usize) Member {
        const most_a_band: usize = leaders.bands[0].asked.len;
        const band: *Band = &leaders.bands[character / most_a_band];
        return .{ .crowd = &band.crowd, .member = character - band.first };
    }

    /// Them, as a stream asks for them. It keeps the pointer.
    pub fn asOtherLeader(leaders: *Leaders) Stream.OtherLeader {
        return .{ .characters = leaders.characters, .context = leaders, .playFn = play };
    }

    /// THE NEXT ROUND's SLOTS OF ALL OF THEM, on the stream's threads.
    fn play(context: *anyopaque, stream: *Stream, bodies: []const ?BodyState) void {
        const leaders: *Leaders = @ptrCast(@alignCast(context));
        var queue: Queue = .{ .bands = leaders.bands, .stream = stream, .bodies = bodies };
        const io: Io = stream.options.io orelse {
            queue.playAll();
            return;
        };
        var group: Io.Group = .init;
        for (0..stream.options.threads) |_| {
            group.async(io, Queue.playAll, .{&queue});
        }
        group.await(io) catch |err| {
            assertUnreachable(@src(), "the leaders' tasks were canceled: {s}", .{@errorName(err)});
        };
    }

    const Queue = struct {
        bands: []Band,
        stream: *Stream,
        bodies: []const ?BodyState,
        next: std.atomic.Value(usize) = .init(0),

        fn playAll(queue: *Queue) void {
            while (true) {
                const index: usize = queue.next.fetchAdd(1, .monotonic);
                if (index >= queue.bands.len) {
                    return;
                }
                queue.bands[index].play(queue.stream, queue.bodies);
            }
        }
    };

    /// A FEW OF THEM, played by one thread at a time: the stream's characters from `first` on, one a member.
    const Band = struct {
        imaginer: *const Imaginer,
        first: usize,
        crowd: Crowd,
        room: Imaginer.Room,
        /// [member]: what each is asked now, null while he does not play; and the frame of his slot he plays on from.
        asked: []?CharacterInput,
        plays_from: []usize,
        /// Whether a round has been played: until then motion matching's last frames are where he begins.
        has_begun: bool = false,

        fn init(
            gpa: Allocator,
            stage: *const GenoMotions,
            imaginer: *const Imaginer,
            first: usize,
            count: usize,
            seed: u64,
        ) !Band {
            var crowd: Crowd = try imaginer.makeCrowd(gpa, stage, count, seed);
            errdefer crowd.deinit();
            var room: Imaginer.Room = try .init(gpa, imaginer, count);
            errdefer room.deinit();
            const asked: []?CharacterInput = try gpa.alloc(?CharacterInput, count);
            errdefer gpa.free(asked);
            const plays_from: []usize = try gpa.alloc(usize, count);
            return .{
                .imaginer = imaginer,
                .first = first,
                .crowd = crowd,
                .room = room,
                .asked = asked,
                .plays_from = plays_from,
            };
        }

        fn deinit(band: *Band, gpa: Allocator) void {
            gpa.free(band.plays_from);
            gpa.free(band.asked);
            band.room.deinit();
            band.crowd.deinit();
        }

        /// THE NEXT ROUND's SLOTS OF THE BAND: two of the stream's frames at a time, from the present to the slot's
        /// end. Whoever begins on a body plays from the present, asked what he had been; the others from their last
        /// frame.
        fn play(band: *Band, stream: *Stream, bodies: []const ?BodyState) void {
            const shape: SlotShape = stream.options.shape;
            const kept: usize = shape.keptFrames();
            const last_frame: usize = shape.frameCount() - 1;
            const present: usize = SlotShape.present;
            const last_kept: usize = kept - 1;
            const falls_in_step: bool = (last_kept - present) % frames_apart == 0 and
                shape.round_frames % frames_apart == 0;
            assertf(falls_in_step, @src(), "{d} frames kept, rounds of {d}", .{ kept, shape.round_frames });
            for (band.plays_from, band.first.., 0..) |*plays_from, character, member| {
                stream.keepLastFrames(character);
                const clip: dance.Clip = stream.clips[character];
                const body: ?BodyState = if (bodies.len > 0) bodies[character] else null;
                plays_from.* = if (body != null) present else last_kept;
                const begun: anyerror!void = if (body) |state|
                    band.crowd.answerBody(member, state, poseOf(clip, present - 1), poseOf(clip, present))
                else if (!band.has_begun)
                    band.crowd.putOnMotion(member, clip.pose(last_kept - 1), clip.pose(last_kept));
                begun catch |err| {
                    assertUnreachable(@src(), "a leader could not begin: {s}", .{@errorName(err)});
                };
            }
            band.has_begun = true;
            const frames_a_beat: usize = frames_apart * band.crowd.settings.played_frames;
            var now: usize = present;
            while (now < last_frame) : (now += frames_apart) {
                const is_a_beat: bool = now >= last_kept and (now - last_kept) % frames_a_beat == 0;
                if (is_a_beat) {
                    band.crowd.forgetChunks();
                }
                for (band.asked, band.plays_from, band.first.., 0..) |*asked, plays_from, character, member| {
                    asked.* = if (now >= plays_from) band.askedAfter(stream, character, member, now) else null;
                }
                band.imaginer.goOn(&band.room, &band.crowd, band.asked);
                for (band.asked, band.first.., 0..) |asked, character, member| {
                    if (asked) |input| {
                        band.playAfter(stream, character, member, now, input);
                    }
                }
            }
        }

        /// What `character` is asked at the two frames after `now`: a player never changes his mind between them.
        fn askedAfter(
            band: *const Band,
            stream: *Stream,
            character: usize,
            member: usize,
            now: usize,
        ) CharacterInput {
            const kept: usize = stream.options.shape.keptFrames();
            const seen: robot_stream.Seen = band.seenDoing(member, .travelling);
            const input: CharacterInput = stream.askedAt(character, now + 1, kept, seen);
            _ = stream.askedAt(character, now + 2, kept, seen);
            return input;
        }

        /// The two frames after `now` played, asked `input`, and counted.
        fn playAfter(
            band: *Band,
            stream: *Stream,
            character: usize,
            member: usize,
            now: usize,
            input: CharacterInput,
        ) void {
            const kept: usize = stream.options.shape.keptFrames();
            const clip: dance.Clip = stream.clips[character];
            const halfway: []f32 = poseOf(clip, now + 1);
            const next: []f32 = poseOf(clip, now + 2);
            band.crowd.playTwoFrames(member, clip.pose(now), halfway, next);
            for ([_][]const f32{ halfway, next }, now + 1..) |pose, frame| {
                const doing: Doing = doingOf(input.action, pose[2]);
                stream.countFrame(character, frame, kept, band.seenDoing(member, doing));
            }
        }

        fn seenDoing(band: *const Band, member: usize, doing: Doing) robot_stream.Seen {
            const place: PoseFrame = band.crowd.places[member];
            const forward: Vec = rotate(place.local_rotations[0], vec(0, 0, 1));
            return .{ .forward = forward, .place = place.local_positions[0], .doing = doing };
        }

        fn poseOf(clip: dance.Clip, frame: usize) []f32 {
            return clip.targets[frame * clip.nq ..][0..clip.nq];
        }
    };
};

/// `most` ANSWERS FROM WHERE `imaginer` COMES TO BY HIMSELF, for chunks of `chunk_frames`. He leads every
/// character of a stream made as `options` say, asked what a training's players ask, and nobody puts him on a
/// body. At the end of each round motion matching goes on from every one of them, asked what he is, or for a few
/// what another is.
pub fn answerImaginer(
    gpa: Allocator,
    stage: *const GenoMotions,
    imaginer: *const Imaginer,
    options: Stream.Options,
    chunk_frames: usize,
    most: usize,
) !Answers {
    var leaders: Leaders = try .init(gpa, stage, imaginer, .{ .characters = options.characters });
    defer leaders.deinit();
    var led_by_him: Stream.Options = options;
    led_by_him.other_leader = leaders.asOtherLeader();
    const stream: *Stream = try .init(gpa, stage, led_by_him);
    defer stream.deinit();
    var mover: robot_stream.Mover = try .init(gpa, stage, options.character);
    defer mover.deinit(gpa);
    var room: robot_stream.Room = try .init(gpa, stage);
    defer room.deinit(gpa);
    var answers: Answers = try .initCounts(gpa, .{
        .frames = Answers.own_past + 1 + chunk_frames + Answers.own_later_chunks + Table.edge_frames,
        .body_frame = Answers.own_past,
        .coordinates = stage.coordinateCount(),
        .velocities = stage.model.dof_count,
        .own_numbers = imaginer.kept.statistics.layout.width(),
    }, most);
    errdefer answers.deinit();
    const pose_before: []f32 = try gpa.alloc(f32, stage.coordinateCount());
    defer gpa.free(pose_before);
    const last: usize = options.shape.frameCount() - 1;
    const holds_his_past: bool = last >= Answers.own_past * frames_apart;
    assertf(holds_his_past, @src(), "slots of {d} frames, {d} of his past", .{ last + 1, Answers.own_past });
    while (!answers.isFull()) {
        stream.playRound(&.{});
        for (stream.clips, 0..) |clip, character| {
            if (answers.isFull()) {
                break;
            }
            const answer: usize = answers.count;
            answers.count += 1;
            const asked_as: usize = Answers.askedAs(character, stream.round_number, stream.clips.len);
            const input: CharacterInput = stream.inputs[asked_as][last];
            @memset(answers.inputsAt(answer), input);
            for (0..Answers.own_past) |frame| {
                const slot_frame: usize = last - (Answers.own_past - frame) * frames_apart;
                @memcpy(answers.poseAt(answer, frame), clip.pose(slot_frame));
            }
            const now: []const f32 = clip.pose(last);
            const velocities: []f32 = answers.velocitiesOf(answer);
            rbt.differentiatePos(stage.model, velocities, clip.pose(last - 1), now, robot_stream.frame_seconds);
            const body: []f32 = answers.poseAt(answer, Answers.own_past);
            // One mover answers them all, and what the body before was doing is not what this one does: between lying
            // and standing (`matched_character.Settings.down_share`), who is asked to dance bends, and anybody else is
            // on his way up or down.
            mover.matched.doing = if (input.action == .dance) .dancing else .lying;
            mover.answerBody(stage, &room, now, velocities, input, pose_before, body);
            for (Answers.own_past + 1..answers.frame_count) |frame| {
                for (0..frames_apart) |_| {
                    mover.step(stage, &room, input, .{}, answers.poseAt(answer, frame));
                }
            }
            const his: Leaders.Member = leaders.memberOf(character);
            imaginer.kept.statistics.denormalise(his.crowd.nowOf(his.member), answers.ownFrameOf(answer));
            const place: PoseFrame = his.crowd.places[his.member];
            answers.own_places[answer] = .{
                .position = place.local_positions[0],
                .rotation = place.local_rotations[0],
            };
        }
    }
    return answers;
}

// ------------------------------------------------------------------------------------------------------------------
// TESTS
// ------------------------------------------------------------------------------------------------------------------

const report = @import("test_report.zig");
const robot_track = @import("robot_track.zig");

test "robot_imaginer: the way he faces is motion matching's, on his feet and lying" {
    // Three characters who lie down and get up; nothing smoothed. The hips' turn in the world does not depend on the
    // way he is said to face, so that motion matching's own reading of it is a check.
    const gpa: Allocator = testing_allocator;
    const made: *robot_stream.TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    const lies_often: robot_stream.PlayerSettings = .{ .floor_share = 0.9 };
    var tracks: Tracks = try .play(gpa, stage, .{ .characters = 3, .player = lies_often }, 20);
    defer tracks.deinit();
    var reader: Reader = try .init(gpa, stage);
    defer reader.deinit();
    const roles: motion_matching.TakeRoles = stage.motions.database.takes.items[0].roles;
    var lying_frames: usize = 0;
    var least_agreement: f32 = 1;
    for (0..tracks.track_count) |track_index| {
        var prepared: PreparedTake = try reader.prepare(gpa, tracks.coordinatesOf(track_index), body_preparation);
        defer prepared.deinit(gpa);
        for (0..prepared.frame_count) |frame| {
            const facing: Quat = prepared.local_rotations[prepared.at(frame, 0)];
            const hips: Quat = qmul(facing, prepared.local_rotations[prepared.at(frame, 1)]);
            const forward: Vec = motion_matching.untiltedForward(hips, roles.hips_forward, roles.hips_up);
            least_agreement = @min(least_agreement, dot3(forward, rotate(facing, vec(0, 0, 1))));
            const hips_height: f32 = prepared.local_positions[prepared.at(frame, 1)][1];
            lying_frames += @intFromBool(hips_height < 0.3);
        }
    }
    report.print("\n  {d} frames lying; facings agree to {d:.6}\n", .{ lying_frames, least_agreement });
    try expect(lying_frames > 100 and least_agreement > 0.9999);
}

test "robot_imaginer: what is kept in a file is read back, and another file is refused" {
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const bone_count: usize = 3;
    const layout: character_flow.PoseLayout = .{ .bone_count = bone_count };
    const width: usize = layout.width();
    // Every number another one.
    const numbers: []f32 = try arena.alloc(f32, 6 * width + 5 * 4 + 7 + 11);
    for (numbers, 0..) |*number, index| {
        number.* = 0.25 * _f32(index) - 3;
    }
    const codes: []f32 = numbers[6 * width ..];
    var rest_positions = [bone_count]Vec{ vec(1, 2, 3), vec(4, 5, 6), vec(7, 8, 9) };
    const kept: Kept = .{
        .statistics = .{
            .layout = layout,
            .frame_seconds = frame_seconds,
            .offsets = numbers[0..width],
            .scales = numbers[width..][0..width],
            .spreads = numbers[2 * width ..][0..width],
            .lowest = numbers[3 * width ..][0..width],
            .highest = numbers[4 * width ..][0..width],
            .reference_positions = &rest_positions,
        },
        .pose_weights = numbers[5 * width ..][0..width],
        .codes = .{
            .offsets = codes[0..4],
            .scales = codes[4..8],
            .spreads = codes[8..12],
            .lowest = codes[12..16],
            .highest = codes[16..20],
        },
        .code = .{ .learned = .{ .shape = &.{ 21, 16, 4, 2, 9 }, .numbers = codes[20..27] } },
        .flow = .{ .shape = &.{ 4, 21, 14, 9, 3, 1, 0, 0, 0, 0, 0 }, .numbers = codes[27..38] },
        .liveliness = numbers[0..33].*,
    };
    // With how lively his dances are, and without.
    var untold: Kept = kept;
    untold.liveliness = null;
    const untold_bytes: []u8 = try untold.encode(gpa);
    defer gpa.free(untold_bytes);
    try expectEqualDeep(untold, try Kept.decode(arena, untold_bytes));
    const bytes: []u8 = try kept.encode(gpa);
    defer gpa.free(bytes);
    try expectEqualDeep(kept, try Kept.decode(arena, bytes));
    // Networks of these shapes would hold other counts of weights: such a file is no imaginer's.
    try expectError(error.NotAnImaginer, Imaginer.init(gpa, bytes, .{}));
    bytes[0] = 'Y';
    try expectError(error.NotANetworkFile, Kept.decode(arena, bytes));
}

/// How far any joint of Geno's is between two poses, in metres.
fn farthestBody(
    gpa: Allocator,
    model: *const rbt.Model,
    first: []const f32,
    second: []const f32,
) !f32 {
    var places: [2]rbt.Data = undefined;
    for (&places, [2][]const f32{ first, second }) |*data, pose| {
        data.* = try rbt.Data.init(gpa, model);
        @memcpy(data.joint_positions, pose);
        rbt.kinematics(model, data);
    }
    defer for (&places) |*data| {
        data.deinit();
    };
    var farthest: f32 = 0;
    for (places[0].body_positions, places[1].body_positions) |one, other| {
        farthest = @max(farthest, distance(one, other));
    }
    return farthest;
}

/// Where his hands and feet are beside his hips at `pose`, by the physics' kinematics.
fn limbPlaces(
    gpa: Allocator,
    made: *const robot_stream.TestStage,
    pose: []const f32,
) ![4]Vec {
    var data: rbt.Data = try .init(gpa, made.stage.model);
    defer data.deinit();
    @memcpy(data.joint_positions, pose);
    rbt.kinematics(made.stage.model, &data);
    const wanted = [5][]const u8{ "Hips", "LeftHand", "RightHand", "LeftFoot", "RightFoot" };
    var places: [5]Vec = undefined;
    for (&places, wanted) |*place, name| {
        const body: usize = robot_track.bodyIndexByName(made.imported.names, name) orelse return error.NoSuchBody;
        place.* = data.body_positions[body];
    }
    const hips: Vec = places[0];
    return .{ places[1] - hips, places[2] - hips, places[3] - hips, places[4] - hips };
}

test "robot_imaginer: a track read as the flow's frames and written back is the track, and its goals what was asked" {
    // Two characters, ten seconds each, as the training's players ask.
    //   1. A frame written back from where he is (`placeOf`) is the pose it was read from.
    //   2. A chunk of the table's own frames played by a crowd from the frame before it follows the track.
    //   3. How lively that chunk is said to be is how fast his hands and feet go beside his hips, on the physics' body.
    //   4. Every window asks one thing, and its goal is what the track was asked, seen from the frame before.
    const gpa: Allocator = testing_allocator;
    const made: *robot_stream.TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    var tracks: Tracks = try .play(gpa, stage, .{ .characters = 2 }, 10);
    defer tracks.deinit();
    var reader: Reader = try .init(gpa, stage);
    defer reader.deinit();
    const width: usize = tracks.coordinate_count;
    var prepared: PreparedTake = try reader.prepare(gpa, tracks.coordinatesOf(0), track_preparation);
    defer prepared.deinit(gpa);
    var place: PoseFrame = try .init(gpa, reader.boneCount());
    defer place.deinit(gpa);
    const written: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(written);
    var most_apart: f32 = 0;
    for ([_]usize{ 0, 31, 150, 299 }) |frame| {
        Reader.placeOf(prepared, frame, &place);
        reader.writeCoordinates(place, written);
        const read: []const f32 = tracks.coordinatesOf(0)[frame * width ..][0..width];
        most_apart = @max(most_apart, try farthestBody(gpa, stage.model, read, written));
    }
    report.print("\n  read and written back, no body is further than {d:.4} mm off\n", .{most_apart * 1000});
    try expect(most_apart < 1.0e-4);

    const chunk_frames: usize = 16;
    var table: Table = try .init(gpa, &reader, tracks, &.{}, chunk_frames);
    defer table.deinit();
    const examples: FlowExamples = table.examples;
    const alone: Crowd.Settings = .{ .characters = 1, .code_width = 4, .played_frames = chunk_frames };
    var crowd: Crowd = try .init(gpa, stage, &table.statistics, alone);
    defer crowd.deinit();
    // The second window of the first track: begun where the track is, then the table's own frames.
    var ranges: ArrayList(TakeRange) = .empty;
    defer ranges.deinit(gpa);
    try Table.cutTrack(gpa, &prepared, tracks.inputsOf(0), Table.edge_frames, chunk_frames, &ranges);
    const first_row: usize = 1;
    const first_frame: usize = ranges.items[0].first + first_row;
    Reader.placeOf(prepared, first_frame, &crowd.places[0]);
    @memcpy(crowd.now, examples.normalised[first_row * examples.width ..][0..examples.width]);
    crowd.gather(&.{tracks.inputsOf(0)[first_frame + 1]});
    try expectEqual(@as(usize, 1), crowd.rows.items.len);
    // What he is asked there is the table's goal of the window's first frame.
    try expectEqualSlices(f32, table.goals[(first_row + 1) * goal_width ..][0..goal_width], crowd.goals);
    const window: []const f32 = examples.normalised[(first_row + 1) * examples.width ..];
    @memcpy(crowd.chunkOf(0), window[0 .. chunk_frames * examples.width]);
    var farthest: f32 = 0;
    for (1..chunk_frames + 1) |frame| {
        crowd.step(0, written);
        const track_pose: []const f32 = tracks.coordinatesOf(0)[(first_frame + frame) * width ..][0..width];
        farthest = @max(farthest, try farthestBody(gpa, stage.model, track_pose, written));
    }
    report.print("  half a second played from the table's frames, no body strays {d:.1} mm\n", .{farthest * 1000});
    try expect(farthest < 0.002);
    const track: []const f32 = tracks.coordinatesOf(0);
    var gone: f32 = 0;
    for (first_frame + 1..first_frame + 1 + chunk_frames) |frame| {
        const before: [4]Vec = try limbPlaces(gpa, made, track[(frame - 1) * width ..][0..width]);
        const after: [4]Vec = try limbPlaces(gpa, made, track[frame * width ..][0..width]);
        for (before, after) |from, to| {
            gone += distance(from, to);
        }
    }
    const speed_there: f32 = gone / (4 * _f32(chunk_frames) * frame_seconds);
    report.print("  its hands and feet go at {d:.3} m/s beside the hips\n", .{speed_there});
    try expect(speed_there > 0.1);
    try expectApproxEqAbs(speed_there, table.liveliness[first_row + 1], 0.002 * speed_there);

    // Two frames that follow one another in a window are asked one thing, seen from where he faced before each.
    var followed: usize = 0;
    var turned: usize = 0;
    for (examples.previous_rows[1..], examples.next_rows[1..], 0..) |before, after, pair_before| {
        const goal: []const f32 = table.goals[after * goal_width ..][0..goal_width];
        for (goal[0..FlowGoal.width]) |number| {
            try expectEqual(@as(f32, 0), number);
        }
        const asked: []const f32 = goal[FlowGoal.width..];
        const is_in_the_same_window: bool = examples.next_rows[pair_before] == before;
        if (!is_in_the_same_window) {
            continue;
        }
        const asked_before: []const f32 = table.goals[before * goal_width ..][FlowGoal.width..goal_width];
        try expectEqualSlices(f32, asked_before[4..], asked[4..]);
        const speed: f32 = @sqrt(asked[0] * asked[0] + asked[1] * asked[1]);
        const speed_before: f32 = @sqrt(asked_before[0] * asked_before[0] + asked_before[1] * asked_before[1]);
        try expectApproxEqAbs(speed_before, speed, 1.0e-3);
        turned += @intFromBool(@abs(asked[0] - asked_before[0]) > 1.0e-4);
        followed += 1;
    }
    report.print("  {d} frames follow one in their window, {d} of them seen from another way\n", .{ followed, turned });
    try expect(followed > 300 and turned > 50);
}

test "robot_imaginer: who dances is told how lively, and at play it wanders among the dances he learned" {
    // Four who dance about half of the time, 20 s each.
    //   1. The table: half of the dance's rows are told, and told what they are; the others, and no dance, nothing.
    //   2. The ranks rise, and half of the dances' chunks are under the middle one.
    //   3. Play: a crowd's goals say one of them where he dances and nothing where he walks; held to a rank, that one.
    //   4. A rank that wanders stays between 0 and 1, is as often in one half as in the other, and goes with what it
    //      was a chunk before as the takes' does.
    const gpa: Allocator = testing_allocator;
    const made: *robot_stream.TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    const dancers: Stream.Options = .{ .characters = 4, .player = .{ .floor_share = 0, .dance_share = 0.5 } };
    var tracks: Tracks = try .play(gpa, stage, dancers, 20);
    defer tracks.deinit();
    var reader: Reader = try .init(gpa, stage);
    defer reader.deinit();
    var table: Table = try .init(gpa, &reader, tracks, &.{}, 16);
    defer table.deinit();
    for (0..table.examples.frame_count) |row| {
        try expectEqual(untold_liveliness, table.goals[(row + 1) * goal_width - liveliness_numbers ..][0..2].*);
    }
    const ranks: Liveliness.Ranks = (try table.tellHowLively(0.5, 1)).?;
    var dance_rows: usize = 0;
    var told: usize = 0;
    var under_the_middle: usize = 0;
    for (table.liveliness, 0..) |lively, row| {
        const goal: []const f32 = table.goals[row * goal_width ..][0..goal_width];
        const dances: bool = goal[FlowGoal.width + 4 + @backingInt(CharacterInput.Action.dance)] == 1;
        const is_told: bool = goal[goal_width - 1] == 1;
        try expect(dances or !is_told);
        try expectEqual(if (is_told) lively else 0, goal[goal_width - 2]);
        dance_rows += @intFromBool(dances);
        told += @intFromBool(is_told);
        under_the_middle += @intFromBool(dances and lively < ranks[16]);
    }
    report.print("\n  {d} rows of dances, {d} told; ranks 0, 0.5 and 1: {d:.2}, {d:.2} and {d:.2} m/s\n", .{
        dance_rows,
        told,
        ranks[0],
        ranks[16],
        ranks[32],
    });
    try expect(dance_rows > 500 and dance_rows + 500 < table.examples.frame_count);
    try expectApproxEqAbs(@as(f32, 0.5), _f32(told) / _f32(dance_rows), 0.07);
    try expectApproxEqAbs(@as(f32, 0.5), _f32(under_the_middle) / _f32(dance_rows), 0.01);
    try expect(std.sort.isSorted(f32, &ranks, {}, std.sort.asc(f32)) and ranks[0] < ranks[32]);
    // Told from the middle on, nobody: the rows before it are as they were.
    const middle_row: usize = table.examples.frame_count / 2;
    const goals_before: []const f32 = try gpa.dupe(f32, table.goals[0 .. middle_row * goal_width]);
    defer gpa.free(goals_before);
    var telling: Random.DefaultPrng = .init(1);
    table.tellRows(middle_row, 0, telling.random());
    try expectEqualSlices(f32, goals_before, table.goals[0 .. middle_row * goal_width]);
    for (middle_row..table.examples.frame_count) |row| {
        try expectEqual(untold_liveliness, table.goals[(row + 1) * goal_width - liveliness_numbers ..][0..2].*);
    }

    var asked: Crowd.Settings = .{ .characters = 2, .code_width = 4, .played_frames = 9, .liveliness = ranks };
    for ([_]?f32{ null, 0.5 }) |dance_rank| {
        asked.dance_rank = dance_rank;
        var crowd: Crowd = try .init(gpa, stage, &table.statistics, asked);
        defer crowd.deinit();
        @memset(crowd.now, 0);
        const rank_before: f32 = crowd.dance_ranks[0];
        crowd.gather(&.{ .{ .action = .dance }, .{ .velocity = vec(0, 0, 1) } });
        const his: [2]f32 = crowd.goals[goal_width - 2 ..][0..2].*;
        try expect(his[0] > ranks[0] and his[0] < ranks[32] and his[1] == 1);
        try expect((his[0] == ranks[16]) == (dance_rank != null));
        try expect(crowd.dance_ranks[0] != rank_before);
        try expectEqual(untold_liveliness, crowd.goals[2 * goal_width - 2 ..][0..2].*);
    }

    var generator: Random.DefaultPrng = .init(1);
    const steps: usize = 200_000;
    var rank: f32 = 0.5;
    var sum: f64 = 0;
    var squares: f64 = 0;
    var products: f64 = 0;
    for (0..steps) |_| {
        const next: f32 = Liveliness.wandered(rank, generator.random().floatNorm(f32));
        try expect(next >= 0 and next <= 1);
        sum += next;
        squares += next * next;
        products += rank * next;
        rank = next;
    }
    const count: f64 = _f64(steps);
    const middle: f64 = sum / count;
    const goes_with: f64 = (products / count - middle * middle) / (squares / count - middle * middle);
    report.print("  a wandering rank is {d:.3} on average, and goes {d:.3} with the last\n", .{ middle, goes_with });
    try expectApproxEqAbs(@as(f64, 0.5), middle, 0.01);
    try expectApproxEqAbs(@as(f64, 0.82), goes_with, 0.02);
}

test "robot_imaginer: what is asked counts as often as he is guided to, and an imaginer of before reads less of it" {
    // Three rows drawn in one look by networks of weights drawn at random.
    //   1. Guided three times over, the look's velocities are those with nothing asked and three times what asking
    //      changes.
    //   2. The last two numbers of a goal, how lively he dances, change what one draws who reads them, and nothing of
    //      what one draws whose flow was laid out before there were any.
    const gpa: Allocator = testing_allocator;
    const made: *robot_stream.TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const row_count: usize = 3;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    for ([_]u32{ goal_width, untold_goal_width }) |asked_width| {
        var imaginer: Imaginer = try .initUnlearned(gpa, &made.stage, asked_width, 0.3);
        defer imaginer.deinit();
        imaginer.settings.euler_steps = 1;
        var room: Imaginer.Room = try .init(gpa, &imaginer, row_count);
        defer room.deinit();
        const pose_width: usize = imaginer.kept.statistics.layout.width();
        const code_width: usize = imaginer.kept.codes.offsets.len;
        var generator: Random.DefaultPrng = .init(7);
        const drawn: []f32 = try arena.alloc(f32, row_count * (pose_width + goal_width + code_width));
        for (drawn) |*number| {
            number.* = generator.random().floatNorm(f32);
        }
        const starts: []const f32 = drawn[0 .. row_count * pose_width];
        const goals: []f32 = drawn[starts.len..][0 .. row_count * goal_width];
        const noise: []const f32 = drawn[starts.len + goals.len ..];
        const nothing: []f32 = try arena.alloc(f32, goals.len);
        @memset(nothing, 0);
        const velocity_count: usize = row_count * code_width;
        _ = imaginer.drawChunks(&room, starts, nothing, noise);
        const free: []const f32 = try arena.dupe(f32, room.velocities[0..velocity_count]);
        _ = imaginer.drawChunks(&room, starts, goals, noise);
        const asked: []const f32 = try arena.dupe(f32, room.velocities[0..velocity_count]);
        imaginer.settings.goal_guidance = 3;
        _ = imaginer.drawChunks(&room, starts, goals, noise);
        var most_changed: f32 = 0;
        for (free, asked, room.velocities[0..velocity_count]) |unasked, once, guided| {
            try expectApproxEqAbs(unasked + 3 * (once - unasked), guided, 1.0e-5);
            most_changed = @max(most_changed, @abs(once - unasked));
        }
        try expect(most_changed > 0.01);
        imaginer.settings.goal_guidance = 1;
        for (0..row_count) |row| {
            goals[(row + 1) * goal_width - 1] += 1;
        }
        _ = imaginer.drawChunks(&room, starts, goals, noise);
        const reads_them: bool = asked_width == goal_width;
        try expectEqual(reads_them, !eql(f32, asked, room.velocities[0..velocity_count]));
    }
}

/// The frame of a track where he goes the fastest, `edge_frames` from its ends: his root's x and y are his first two
/// coordinates.
fn fastestFrame(track: []const f32, width: usize) usize {
    var fastest: usize = Table.edge_frames;
    var farthest_gone: f32 = 0;
    for (Table.edge_frames..track.len / width - Table.edge_frames) |frame| {
        const before: []const f32 = track[(frame - 1) * width ..][0..width];
        const after: []const f32 = track[(frame + 1) * width ..][0..width];
        const gone: f32 = hypot(after[0] - before[0], after[1] - before[1]);
        fastest = if (gone > farthest_gone) frame else fastest;
        farthest_gone = @max(farthest_gone, gone);
    }
    return fastest;
}

test "robot_imaginer: a body is read as the frame its track has there, and he goes on from where it is" {
    const gpa: Allocator = testing_allocator;
    const made: *robot_stream.TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    var tracks: Tracks = try .play(gpa, stage, .{ .characters = 2 }, 10);
    defer tracks.deinit();
    var reader: Reader = try .init(gpa, stage);
    defer reader.deinit();
    const chunk_frames: usize = 16;
    var table: Table = try .init(gpa, &reader, tracks, &.{}, chunk_frames);
    defer table.deinit();
    var prepared: PreparedTake = try reader.prepare(gpa, tracks.coordinatesOf(0), track_preparation);
    defer prepared.deinit(gpa);
    const played_frames: usize = 9;
    const two: Crowd.Settings = .{ .characters = 2, .code_width = 4, .played_frames = played_frames };
    var crowd: Crowd = try .init(gpa, stage, &table.statistics, two);
    defer crowd.deinit();
    const width: usize = tracks.coordinate_count;
    const track: []const f32 = tracks.coordinatesOf(0);
    const frame: usize = fastestFrame(track, width);
    const velocities: []f32 = try gpa.alloc(f32, stage.model.dof_count);
    defer gpa.free(velocities);
    const before: []const f32 = track[(frame - 1) * width ..][0..width];
    const now: []const f32 = track[frame * width ..][0..width];
    const after: []const f32 = track[(frame + 1) * width ..][0..width];
    rbt.differentiatePos(stage.model, velocities, before, after, 2 * frame_seconds);
    try crowd.putOnBody(0, now, velocities);
    const written: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(written);
    reader.writeCoordinates(crowd.places[0], written);
    try expect(try farthestBody(gpa, stage.model, now, written) < 1.0e-4);
    // The same frame as the track's, but for the simulation bone's smoothing.
    const track_facing: Vec = rotate(prepared.local_rotations[prepared.at(frame, 0)], vec(0, 0, 1));
    const body_facing: Vec = rotate(crowd.places[0].local_rotations[0], vec(0, 0, 1));
    const apart: Vec = prepared.local_positions[prepared.at(frame, 0)] - crowd.places[0].local_positions[0];
    const speed: f32 = hypot(after[0] - before[0], after[1] - before[1]) / (2 * frame_seconds);
    report.print("\n  at {d:.2} m/s a body's simulation bone is {d:.1} cm from its track's, facing {d:.1} deg off\n", .{
        speed,
        length3(apart) * 100,
        degFromRad(acosRad(@min(dot3(track_facing, body_facing), 1))),
    });
    try expect(length3(apart) < 0.06 and dot3(track_facing, body_facing) > 0.95);
    // Both need a chunk; the first is asked to go ahead at 1.5 m/s, seen from where he faces.
    try crowd.putOnBody(1, now, velocities);
    const ahead: CharacterInput = .{ .velocity = body_facing * splat(1.5) };
    crowd.gather(&.{ ahead, .{} });
    try expectEqualSlices(u32, &.{ 0, 1 }, crowd.rows.items);
    try expectApproxEqAbs(@as(f32, 1.5), crowd.goals[FlowGoal.width], 1.0e-4);
    try expectApproxEqAbs(@as(f32, 0), crowd.goals[FlowGoal.width + 1], 1.0e-4);
    try expectEqual(@as(f32, 0), crowd.goals[goal_width + FlowGoal.width]);
    // A chunk each, of the table's; five frames on, only who is asked anew needs another; nine frames on, both do.
    const examples: FlowExamples = table.examples;
    for (0..2) |character| {
        const chunk: []f32 = crowd.chunkOf(character);
        @memcpy(chunk, examples.normalised[(1 + 40 * character) * examples.width ..][0..chunk.len]);
    }
    for (0..played_frames) |played| {
        if (played == 5) {
            crowd.gather(&.{ ahead, .{} });
            try expectEqual(@as(usize, 0), crowd.rows.items.len);
            crowd.gather(&.{ ahead, .{ .action = .dance } });
            try expectEqualSlices(u32, &.{1}, crowd.rows.items);
            try expectEqualSlices(f32, crowd.nowOf(1), crowd.starts[0..examples.width]);
            crowd.asked[1] = .{};
            crowd.played[1] = played;
            // Under a stick that trembles he goes on; what small pushes add up to is another wish.
            const trembles: CharacterInput = .{ .velocity = ahead.velocity * splat(1.1) };
            const pushed_on: CharacterInput = .{ .velocity = ahead.velocity * splat(1.2) };
            crowd.gather(&.{ trembles, .{} });
            try expectEqual(@as(usize, 0), crowd.rows.items.len);
            crowd.gather(&.{ pushed_on, .{} });
            try expectEqualSlices(u32, &.{0}, crowd.rows.items);
            crowd.asked[0] = ahead;
            crowd.played[0] = played;
        }
        for (0..2) |character| {
            crowd.step(character, written);
            const row: usize = 1 + played + 40 * character;
            const table_frame: []const f32 = examples.normalised[row * examples.width ..][0..examples.width];
            try expectEqualSlices(f32, table_frame, crowd.nowOf(character));
        }
    }
    crowd.gather(&.{ ahead, .{} });
    try expectEqualSlices(u32, &.{ 0, 1 }, crowd.rows.items);
}

test "robot_imaginer: begun on a body he goes on from it, and what lay between it and his motion is eased away" {
    // Two on one body, given one chunk of quite another motion: the second plays it as it is.
    const gpa: Allocator = testing_allocator;
    const made: *robot_stream.TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    const model: *const rbt.Model = stage.model;
    var tracks: Tracks = try .play(gpa, stage, .{ .characters = 2 }, 10);
    defer tracks.deinit();
    var reader: Reader = try .init(gpa, stage);
    defer reader.deinit();
    const chunk_frames: usize = 24;
    var table: Table = try .init(gpa, &reader, tracks, &.{}, chunk_frames);
    defer table.deinit();
    const two: Crowd.Settings = .{ .characters = 2, .code_width = 4, .played_frames = chunk_frames };
    var crowd: Crowd = try .init(gpa, stage, &table.statistics, two);
    defer crowd.deinit();
    const width: usize = tracks.coordinate_count;
    const track: []const f32 = tracks.coordinatesOf(0);
    const frame: usize = fastestFrame(track, width);
    const speeds: []f32 = try gpa.alloc(f32, 2 * model.dof_count);
    defer gpa.free(speeds);
    const velocities: []f32 = speeds[0..model.dof_count];
    const left: []f32 = speeds[model.dof_count..];
    const body: []const f32 = track[frame * width ..][0..width];
    rbt.differentiatePos(model, velocities, track[(frame - 1) * width ..][0..width], body, frame_seconds);
    const poses: []f32 = try gpa.alloc(f32, 3 * width);
    defer gpa.free(poses);
    const eased: []f32 = poses[0..width];
    const plain: []f32 = poses[width..][0..width];
    const next: []f32 = poses[2 * width ..];
    for (0..2) |character| {
        try crowd.putOnBody(character, body, velocities);
    }
    crowd.gather(&.{ .{}, .{} });
    for (0..2) |character| {
        const chunk: []f32 = crowd.chunkOf(character);
        @memcpy(chunk, table.examples.normalised[table.examples.width..][0..chunk.len]);
    }
    crowd.played_since[1] = eased_frames;
    // Where the body is a frame on, by its own velocities: no joint of his turns so fast that it would be held.
    @memcpy(next, body);
    rbt.integratePos(model, next, velocities, frame_seconds);
    var whole_jump: f32 = 0;
    for (0..chunk_frames) |played| {
        crowd.step(0, eased);
        crowd.step(1, plain);
        // What the networks go on from is his motion's own.
        try expectEqualSlices(f32, crowd.nowOf(1), crowd.nowOf(0));
        rbt.differentiatePos(model, left, plain, eased, 1);
        var square_sum: f32 = 0;
        for (left) |number| {
            square_sum += number * number;
        }
        const jump: f32 = @sqrt(square_sum);
        switch (played) {
            0 => {
                whole_jump = jump;
                try expect(try farthestBody(gpa, model, next, eased) < 1.0e-4);
                try expect(try farthestBody(gpa, model, next, plain) > 0.1);
            },
            // A tenth of a second on.
            3 => try expectApproxEqAbs(@as(f32, 0.5), jump / whole_jump, 1.0e-3),
            else => if (played >= eased_frames) {
                try expectEqualSlices(f32, plain, eased);
            },
        }
    }
    report.print("\n  a jump of {d:.2}, radians and metres together\n", .{whole_jump});

    // A body that spins is carried on no faster than motion matching would.
    for (velocities) |*speed| {
        speed.* *= 100;
    }
    try crowd.putOnBody(0, body, velocities);
    rbt.differentiatePos(model, left, body, crowd.carriedOf(0), frame_seconds);
    var fastest_turn: f32 = 0;
    for (left[3..]) |speed| {
        fastest_turn = @max(fastest_turn, @abs(speed));
    }
    try expect(fastest_turn > 1 and fastest_turn < 10.01);
}

test "robot_imaginer: who has learned nothing leaves the noise that is left unexplained, or every code whole" {
    // An untaught flow answers 0. Said of a velocity: he takes what he sees for the code, and is off by the noise that
    // is left in it. Said of a clean code: he takes every code for the mean one, whatever he sees.
    const gpa: Allocator = testing_allocator;
    const made: *robot_stream.TestStage = try .init(gpa);
    defer made.deinit(gpa);
    var imaginer: Imaginer = try .initUntaught(gpa, &made.stage);
    defer imaginer.deinit();
    const code_width: usize = 4;
    const row_count: usize = 3;
    const offsets = [code_width]f32{ 1, -2, 0.5, 3 };
    const scales = [code_width]f32{ 2, 0.5, 1, 4 };
    const spreads = [code_width]f32{ 0.5, 1, 1.5, 0.25 };
    imaginer.kept.codes.offsets = &offsets;
    imaginer.kept.codes.scales = &scales;
    imaginer.kept.codes.spreads = &spreads;
    var generator: Random.DefaultPrng = .init(3);
    const random: Random = generator.random();
    var codes: [row_count * code_width]f32 = undefined;
    var noise: [row_count * code_width]f32 = undefined;
    var noise_from_code: f32 = 0;
    var code_from_mean: f32 = 0;
    for (&codes, &noise, 0..) |*code, *of_noise, place| {
        const number: usize = place % code_width;
        const unit: f32 = random.floatNorm(f32);
        of_noise.* = random.floatNorm(f32);
        code.* = offsets[number] + scales[number] * spreads[number] * unit;
        noise_from_code += (of_noise.* - unit) * (of_noise.* - unit) / _f32(codes.len);
        code_from_mean += unit * unit / _f32(codes.len);
    }
    const starts: []f32 = try gpa.alloc(f32, row_count * imaginer.kept.statistics.layout.width());
    defer gpa.free(starts);
    @memset(starts, 0);
    const goals: [row_count * goal_width]f32 = @splat(0);
    var room: Imaginer.Room = try .init(gpa, &imaginer, row_count);
    defer room.deinit();
    for ([_]f32{ 0, 0.25, 0.75 }) |time| {
        imaginer.answers = .velocity;
        const takes_what_he_sees: f32 = imaginer.unexplained(&room, starts, &goals, &codes, &noise, time);
        try expectApproxEqAbs((1 - time) * (1 - time) * noise_from_code, takes_what_he_sees, 1e-5);
        imaginer.answers = .clean;
        const takes_the_mean: f32 = imaginer.unexplained(&room, starts, &goals, &codes, &noise, time);
        try expectApproxEqAbs(code_from_mean, takes_the_mean, 1e-5);
    }
}

test "robot_imaginer: an imaginer of zeros goes on as he went, two of the stream's frames at a time" {
    // One walks, one stands, each drawn chunk after chunk for two seconds. Stiff, he goes as far in every frame as in
    // the one before, seen from the way he faces, and is midway halfway; his joints, which were turning, are eased
    // back to where they were.
    const gpa: Allocator = testing_allocator;
    const made: *robot_stream.TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    var imaginer: Imaginer = try .initUntaught(gpa, stage);
    defer imaginer.deinit();
    const travels: robot_stream.PlayerSettings = .{ .floor_share = 0, .dance_share = 0 };
    var tracks: Tracks = try .play(gpa, stage, .{ .characters = 1, .player = travels }, 10);
    defer tracks.deinit();
    const width: usize = tracks.coordinate_count;
    const track: []const f32 = tracks.coordinatesOf(0);
    const fastest: usize = fastestFrame(track, width);
    const poses: []f32 = try gpa.alloc(f32, 4 * width);
    defer gpa.free(poses);
    const before: []f32 = poses[0..width];
    const now: []f32 = poses[width..][0..width];
    const halfway: []f32 = poses[2 * width ..][0..width];
    const next: []f32 = poses[3 * width ..];
    var crowd: Crowd = try imaginer.makeCrowd(gpa, stage, 2, 1);
    defer crowd.deinit();
    // The stream's frame before the fastest: midway to the track's.
    const scratch: []f32 = try gpa.alloc(f32, stage.model.dof_count);
    defer gpa.free(scratch);
    @memcpy(now, track[fastest * width ..][0..width]);
    writeHalfway(stage.model, track[(fastest - 1) * width ..][0..width], now, scratch, before);
    try crowd.putOnMotion(0, before, now);
    try crowd.putOnMotion(1, now, now);
    var room: Imaginer.Room = try .init(gpa, &imaginer, 1);
    defer room.deinit();
    const speed: f32 = hypot(now[0] - before[0], now[1] - before[1]) / robot_stream.frame_seconds;
    const bone_speed: f32 = length3(crowd.places[0].local_velocities[0]);
    // The bone is under his chest, and his root sways beside it.
    report.print("\n  his root goes at {d:.2} m/s, his simulation bone at {d:.2}\n", .{ speed, bone_speed });
    try expect(speed > 1.2 and @abs(speed - bone_speed) < 0.4);
    const standing: Vec = crowd.places[1].local_positions[0];
    const began: []const f32 = track[fastest * width ..][0..width];
    for (0..60) |played| {
        const inputs = [2]?CharacterInput{ .{ .velocity = vec(0, 0, 2) }, .{} };
        imaginer.goOn(&room, &crowd, &inputs);
        const bone: Vec = crowd.places[0].local_positions[0];
        crowd.playTwoFrames(0, now, halfway, next);
        const gone: f32 = distance(crowd.places[0].local_positions[0], bone);
        try expectApproxEqAbs(bone_speed * frame_seconds, gone, 1.0e-4);
        for (0..2) |axis| {
            try expectApproxEqAbs(0.5 * (now[axis] + next[axis]), halfway[axis], 1.0e-4);
        }
        // His joints are held: every coordinate after his root's place and turn.
        const is_eased: bool = played >= eased_frames;
        for (began[7..], next[7..]) |held, number| {
            if (is_eased) {
                try expectApproxEqAbs(held, number, 1.0e-4);
            }
        }
        @memcpy(now, next);
        crowd.playTwoFrames(1, now, halfway, next);
    }
    try expect(distance(standing, crowd.places[1].local_positions[0]) < 1.0e-3);
}

/// How far two rows of numbers are from each other, over all of them.
fn meanApart(one: []const f32, other: []const f32) f32 {
    var sum: f32 = 0;
    for (one, other) |here, there| {
        sum += @abs(here - there);
    }
    return sum / _f32(one.len);
}

test "robot_imaginer: a code written by hand goes through his file, his flow and his player, and a take comes back" {
    // A network of zeros answers nothing, whatever it reads. Where its answer is the code itself, nothing is the middle
    // of the codes: here the code of one chunk of motion matching's, the one that moves the most.
    //   1. Three characters, each drawn from noise of his own, are all given that chunk: they are where the take is,
    //      to a small part of how far it went.
    //   2. Answered as a velocity, nothing moves the noise, and they are not.
    //   3. The encoder made from the file writes the chunk as the code does.
    //   4. One of a crowd plays the chunk again and again, and travels as fast as the take did.
    const gpa: Allocator = testing_allocator;
    const made: *robot_stream.TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const travels: robot_stream.PlayerSettings = .{ .floor_share = 0, .dance_share = 0 };
    var tracks: Tracks = try .play(gpa, stage, .{ .characters = 2, .player = travels }, 10);
    defer tracks.deinit();
    var reader: Reader = try .init(gpa, stage);
    defer reader.deinit();
    reader.has_limbs = true;
    const chunk_frames: u32 = 16;
    var table: Table = try .init(gpa, &reader, tracks, &.{}, chunk_frames);
    defer table.deinit();
    const statistics: PoseStatistics = table.statistics;
    const examples: FlowExamples = table.examples;
    const pose_width: u32 = @intCast(examples.width);
    const limbs: Limbs = try reader.limbsOf(table.skeleton);
    var code: MotionCode = try .init(gpa, statistics, table.skeleton, limbs, .{ .chunk_frames = chunk_frames });
    defer code.deinit();
    const body: Body = try .init(gpa, statistics, table.skeleton.parents, limbs, examples.normalised);

    const played: Imaginer.Settings = .{};
    var windows: character_flow_kit.ExampleWindows =
        try .init(gpa, examples.previous_rows, examples.next_rows, chunk_frames);
    defer windows.deinit(gpa);
    var window: []const f32 = &.{};
    var farthest: f32 = 0;
    for (windows.eligible) |pair| {
        const first_row: usize = examples.previous_rows[pair];
        const its_window: []const f32 = examples.normalised[first_row * pose_width ..][0 .. 17 * pose_width];
        const last: []const f32 = its_window[played.played_frames * pose_width ..][0..pose_width];
        const moved: f32 = meanApart(its_window[0..pose_width], last);
        window = if (moved > farthest) its_window else window;
        farthest = @max(farthest, moved);
    }
    const start: []const f32 = window[0..pose_width];
    const take: []const f32 = window[pose_width..][0 .. played.played_frames * pose_width];

    const code_width: u32 = @intCast(code.width());
    const numbers: []f32 = try arena.alloc(f32, 4 * code_width);
    const middle: []f32 = numbers[0..code_width];
    code.write(statistics, window, middle);
    const ones: []f32 = numbers[code_width..][0..code_width];
    @memset(ones, 1);
    const lowest: []f32 = numbers[2 * code_width ..][0..code_width];
    @memset(lowest, -10);
    const highest: []f32 = numbers[3 * code_width ..];
    @memset(highest, 10);
    const hidden_width: u32 = 8;
    const asked_width: u32 = goal_width;
    const zeros: []f32 = try arena.alloc(f32, kit_mlp.KitSkipNetwork.parameterCountOf(.{
        .input_width = code_width + pose_width + asked_width + 1,
        .hidden_width = hidden_width,
        .depth = 2,
        .output_width = code_width,
    }));
    @memset(zeros, 0);
    const row_count: usize = 3;
    var generator: Random.DefaultPrng = .init(3);
    const noise: []f32 = try arena.alloc(f32, row_count * code_width);
    for (noise) |*number| {
        number.* = generator.random().floatNorm(f32);
    }
    const goals: []f32 = try arena.alloc(f32, row_count * goal_width);
    @memset(goals, 0);
    const starts: []f32 = try arena.alloc(f32, row_count * pose_width);
    for (0..row_count) |row| {
        @memcpy(starts[row * pose_width ..][0..pose_width], start);
    }
    var stayed: f32 = 0;
    for (0..played.played_frames) |frame| {
        stayed += meanApart(start, take[frame * pose_width ..][0..pose_width]) / _f32(played.played_frames);
    }

    for ([_]FlowAnswers{ .clean, .velocity }) |answers| {
        const as_kept: u32 = @backingInt(answers);
        const kept: Kept = .{
            .statistics = statistics,
            .pose_weights = start,
            .codes = .{
                .offsets = middle,
                .scales = ones,
                .spreads = ones,
                .lowest = lowest,
                .highest = highest,
            },
            .code = .{ .written = .{
                .chunk_frames = chunk_frames,
                .rows = code.rows,
                .sizes = code.sizes,
                .body = body,
            } },
            .flow = .{
                .shape = &.{ code_width, pose_width, asked_width, hidden_width, 2, 1, 0, 0, 0, as_kept, 1 },
                .numbers = zeros,
            },
        };
        const bytes: []const u8 = try kept.encode(arena);
        try expectEqualDeep(kept.code, (try Kept.decode(arena, bytes)).code);
        var imaginer: Imaginer = try .init(gpa, bytes, played);
        defer imaginer.deinit();
        var room: Imaginer.Room = try .init(gpa, &imaginer, row_count);
        defer room.deinit();
        const chunks: []const f32 = imaginer.drawChunks(&room, starts, goals, noise);
        for (0..row_count) |row| {
            const apart: f32 = meanApart(chunks[row * take.len ..][0..take.len], take);
            report.print("\n  {t}: {d:.3} from the take, who stayed {d:.3}\n", .{ answers, apart, stayed });
            const is_the_take: bool = apart < 0.2 * stayed;
            try expectEqual(answers == .clean, is_the_take);
        }
        if (answers == .velocity) {
            continue;
        }

        var encoder: Encoder = try .init(gpa, bytes);
        defer encoder.deinit();
        const written: []f32 = try arena.alloc(f32, code_width);
        encoder.encode(window, &.{}, written);
        try expectEqualSlices(f32, middle, written);

        // Each row is played by its own code: the take's, and one of zeros, by which he goes nowhere.
        const two_codes: []f32 = try arena.alloc(f32, 2 * code_width);
        @memcpy(two_codes[0..code_width], middle);
        @memset(two_codes[code_width..], 0);
        const two: []const f32 = imaginer.decodeChunks(&room, starts[0 .. 2 * pose_width], two_codes);
        try expect(meanApart(two[0..take.len], take) < 0.2 * stayed);
        try expect(meanApart(two[take.len..], take) > 0.5 * stayed);

        var crowd: Crowd = try imaginer.makeCrowd(gpa, stage, 1, 1);
        defer crowd.deinit();
        const track: []const f32 = tracks.coordinatesOf(0);
        const track_width: usize = tracks.coordinate_count;
        const pose: []const f32 = track[fastestFrame(track, track_width) * track_width ..][0..track_width];
        try crowd.putOnMotion(0, pose, pose);
        const his: []f32 = try arena.alloc(f32, 3 * track_width);
        const inputs = [1]?CharacterInput{.{}};
        // Along his way, which may be a circle.
        var gone: f32 = 0;
        const frame_count: usize = 60;
        for (0..frame_count) |_| {
            imaginer.goOn(&room, &crowd, &inputs);
            const before: Vec = crowd.places[0].local_positions[0];
            const now: []f32 = his[0..track_width];
            const halfway: []f32 = his[track_width..][0..track_width];
            crowd.playTwoFrames(0, now, halfway, his[2 * track_width ..]);
            gone += distance(crowd.places[0].local_positions[0], before);
        }
        const his_speed: f32 = gone / (_f32(frame_count) * frame_seconds);
        const frame: []f32 = try arena.alloc(f32, pose_width);
        var takes_speed: f32 = 0;
        for (0..played.played_frames) |played_frame| {
            statistics.denormalise(take[played_frame * pose_width ..][0..pose_width], frame);
            const root: []const f32 = frame[statistics.layout.rangeOf(.root_velocity).first..][0..3];
            takes_speed += length3(vec(root[0], root[1], root[2])) / _f32(played.played_frames);
        }
        report.print("  he goes at {d:.2} m/s, the take went at {d:.2}\n", .{ his_speed, takes_speed });
        try expect(takes_speed > 0.5 and @abs(his_speed - takes_speed) < 0.1 * takes_speed);
    }
}

test "robot_imaginer: steered a frame at a time he plays what a crowd of one does two at a time, also from a body" {
    const gpa: Allocator = testing_allocator;
    const made: *robot_stream.TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    var imaginer: Imaginer = try .initUntaught(gpa, stage);
    defer imaginer.deinit();
    const travels: robot_stream.PlayerSettings = .{ .floor_share = 0, .dance_share = 0 };
    var tracks: Tracks = try .play(gpa, stage, .{ .characters = 1, .player = travels }, 10);
    defer tracks.deinit();
    const width: usize = tracks.coordinate_count;
    const track: []const f32 = tracks.coordinatesOf(0);
    const fastest: usize = fastestFrame(track, width);
    const poses: []f32 = try gpa.alloc(f32, 7 * width);
    defer gpa.free(poses);
    const before: []f32 = poses[0..width];
    const now: []f32 = poses[width..][0..width];
    const halfway: []f32 = poses[2 * width ..][0..width];
    const next: []f32 = poses[3 * width ..][0..width];
    const shown: []f32 = poses[4 * width ..][0..width];
    const shown_before: []f32 = poses[5 * width ..][0..width];
    const speeds: []f32 = poses[6 * width ..][0..stage.model.dof_count];
    @memcpy(now, track[fastest * width ..][0..width]);
    writeHalfway(stage.model, track[(fastest - 1) * width ..][0..width], now, speeds, before);
    const seed: u64 = 7;
    var crowd: Crowd = try imaginer.makeCrowd(gpa, stage, 1, seed);
    defer crowd.deinit();
    try crowd.putOnMotion(0, before, now);
    var room: Imaginer.Room = try .init(gpa, &imaginer, 1);
    defer room.deinit();
    var character: Character = try .init(gpa, stage, &imaginer, seed, before, now);
    defer character.deinit();
    character.poseInto(shown);
    try expectEqualSlices(f32, now, shown);
    const stands: CharacterInput = .{};
    const walks: CharacterInput = .{ .velocity = vec(0, 0, 1.2) };
    for (0..30) |pair| {
        // His mind changes between the two frames of the seventh pair: he is asked it at the eighth's first.
        const first_ask: CharacterInput = if (pair <= 6) stands else walks;
        const second_ask: CharacterInput = if (pair < 6) stands else walks;
        imaginer.goOn(&room, &crowd, &.{first_ask});
        crowd.playTwoFrames(0, now, halfway, next);
        character.step(first_ask);
        character.poseInto(shown);
        try expectEqualSlices(f32, halfway, shown);
        character.step(second_ask);
        try expectEqualDeep(first_ask, character.crowd.asked[0]);
        character.poseInto(shown);
        try expectEqualSlices(f32, next, shown);
        @memcpy(now, next);
    }
    // Between the two frames of a pair, a body: what he had made for the second is forgotten.
    character.step(walks);
    @memcpy(now, track[(fastest - 3) * width ..][0..width]);
    rbt.differentiatePos(stage.model, speeds, now, track[(fastest - 2) * width ..][0..width], frame_seconds);
    const body: BodyState = .{ .positions = now, .velocities = speeds };
    try character.answerBody(body, shown_before, shown);
    try expectEqualSlices(f32, now, shown);
    rbt.differentiatePos(stage.model, crowd.speeds, shown_before, shown, robot_stream.frame_seconds);
    for (speeds, crowd.speeds) |body_speed, shown_speed| {
        try expectApproxEqAbs(body_speed, shown_speed, 2.0e-2);
    }
    try crowd.putOnBody(0, now, speeds);
    imaginer.goOn(&room, &crowd, &.{walks});
    crowd.playTwoFrames(0, now, halfway, next);
    character.step(walks);
    character.poseInto(shown);
    try expectEqualSlices(f32, halfway, shown);
    character.step(walks);
    character.poseInto(shown);
    try expectEqualSlices(f32, next, shown);
}

/// A stream of five whose first three an imaginer of zeros leads, in bands of two: stiff, he holds every joint as it
/// was when he began, and goes on as he went.
const LedStream = struct {
    made: *robot_stream.TestStage,
    imaginer: Imaginer,
    leaders: Leaders,
    stream: *Stream,

    const characters: usize = 5;
    const led: usize = 3;

    /// In place: the stream keeps pointers to it.
    fn init(
        self: *LedStream,
        gpa: Allocator,
        player: robot_stream.PlayerSettings,
        threads: usize,
        io: ?Io,
    ) !void {
        const made: *robot_stream.TestStage = try .init(gpa);
        errdefer made.deinit(gpa);
        self.* = .{ .made = made, .imaginer = undefined, .leaders = undefined, .stream = undefined };
        self.imaginer = try Imaginer.initUntaught(gpa, &made.stage);
        errdefer self.imaginer.deinit();
        const options: Leaders.Options = .{ .characters = led, .band_characters = 2 };
        self.leaders = try Leaders.init(gpa, &made.stage, &self.imaginer, options);
        errdefer self.leaders.deinit();
        self.stream = try Stream.init(gpa, &made.stage, .{
            .characters = characters,
            .player = player,
            .other_leader = self.leaders.asOtherLeader(),
            .threads = threads,
            .io = io,
        });
    }

    fn deinit(self: *LedStream, gpa: Allocator) void {
        self.stream.deinit();
        self.leaders.deinit();
        self.imaginer.deinit();
        self.made.deinit(gpa);
    }

    /// How far a joint of `character`'s turns over his slot's frames from `first` on, at most, in radians.
    fn mostTurned(self: *const LedStream, character: usize, first: usize) f32 {
        const clip: dance.Clip = self.stream.clips[character];
        var most: f32 = 0;
        for (first + 1..clip.frame_count) |frame| {
            for (clip.pose(first)[7..], clip.pose(frame)[7..]) |held, number| {
                most = @max(most, @abs(number - held));
            }
        }
        return most;
    }
};

test "robot_imaginer: he leads a stream's first characters, asked as he is seen, and motion matching the others" {
    const gpa: Allocator = testing_allocator;
    const travels: robot_stream.PlayerSettings = .{ .floor_share = 0, .dance_share = 0, .aimed_share = 0 };
    var five: LedStream = undefined;
    try five.init(gpa, travels, 1, null);
    defer five.deinit(gpa);
    const stream: *Stream = five.stream;
    const shape: SlotShape = stream.options.shape;
    const kept: usize = shape.keptFrames();
    const width: usize = five.made.stage.coordinateCount();
    const last_frames: []f32 = try gpa.alloc(f32, LedStream.characters * kept * width);
    defer gpa.free(last_frames);
    var last_inputs: [LedStream.characters][16]CharacterInput = undefined;
    // Reads the way a pose faces, off the slot.
    var onlooker: Crowd = try five.imaginer.makeCrowd(gpa, &five.made.stage, 1, 1);
    defer onlooker.deinit();
    const still: []f32 = try gpa.alloc(f32, five.made.stage.model.dof_count);
    defer gpa.free(still);
    @memset(still, 0);
    var turned_about: usize = 0;
    var went_on: usize = 0;
    for (0..16) |_| {
        for (stream.clips, stream.inputs, 0..) |clip, inputs, character| {
            const frames: []const f32 = clip.targets[shape.round_frames * width ..];
            @memcpy(last_frames[character * kept * width ..][0 .. kept * width], frames);
            @memcpy(last_inputs[character][0..kept], inputs[shape.round_frames..]);
        }
        stream.playRound(&.{});
        for (stream.clips, stream.inputs, stream.rows, 0..) |clip, inputs, rows, character| {
            const kept_frames: []const f32 = last_frames[character * kept * width ..][0 .. kept * width];
            try expectEqualSlices(f32, kept_frames, clip.targets[0 .. kept * width]);
            for (last_inputs[character][0..kept], inputs[0..kept]) |was, is| {
                try expect(!is.asksAnew(was));
            }
            const is_led: bool = character < LedStream.led;
            const turned_rad: f32 = five.mostTurned(character, kept - 1);
            try expect(if (is_led) turned_rad < 1.0e-3 else turned_rad > 0.1);
            if (!is_led) {
                continue;
            }
            // THE WAY HE IS ASKED TO GO is told from the way HE faces: straight on, or back.
            for (kept..clip.frame_count) |frame| {
                const input: CharacterInput = inputs[frame];
                const row: u32 = rows[frame] orelse return error.TestUnexpectedResult;
                const is_asked_anew: bool = input.asksAnew(inputs[frame - 1]);
                const speed: f32 = length3(input.velocity);
                const before: []const f32 = clip.pose(frame - 1);
                const is_far: bool = hypot(before[0], before[1]) > 35;
                if (!is_asked_anew or speed == 0 or is_far) {
                    continue;
                }
                try onlooker.putOnBody(0, before, still);
                const facing: Vec = rotate(onlooker.places[0].local_rotations[0], vec(0, 0, 1));
                const apart_deg: f32 = degFromRad(acosRad(clamp(dot3(facing, input.velocity) / speed, -1, 1)));
                // The rows of a pace: straight on, a turn, back, a start, a stop.
                const kind: u32 = row % 5;
                const goes_straight: bool = kind == 0;
                const turns_back: bool = kind == 2;
                if (goes_straight) {
                    try expect(apart_deg < 25);
                    went_on += 1;
                } else if (turns_back) {
                    try expect(apart_deg > 105);
                    turned_about += 1;
                }
            }
        }
    }
    report.print("\n  asked to go straight on {d} times, back {d}\n", .{ went_on, turned_about });
    try expect(went_on >= 2 and turned_about >= 2);
}

test "robot_imaginer: a band's chunks are drawn in step, and between the beats only his who is asked something new" {
    // How far into his chunk each stands as a round ends, against what his slot says he was asked: all chunks are drawn
    // where the slot's frames 9, 27, 45 and 63 are now, and a frame after 63 only for a new wish.
    const gpa: Allocator = testing_allocator;
    var five: LedStream = undefined;
    try five.init(gpa, .{ .floor_share = 0.2, .dance_share = 0.2 }, 1, null);
    defer five.deinit(gpa);
    const stream: *Stream = five.stream;
    const last_beat: usize = 63;
    var in_step: usize = 0;
    var asked_since: usize = 0;
    for (0..24) |_| {
        stream.playRound(&.{});
        for (stream.inputs[0..LedStream.led], 0..) |inputs, character| {
            const last_frame: usize = inputs.len - 1;
            try expectEqual(@as(usize, 75), last_frame);
            var drawn_at: usize = last_beat;
            var now: usize = last_beat + frames_apart;
            while (now < last_frame) : (now += frames_apart) {
                if (inputs[now + 1].asksAnew(inputs[drawn_at + 1])) {
                    drawn_at = now;
                }
            }
            const band: Leaders.Band = five.leaders.bands[character / 2];
            try expectEqual((last_frame - drawn_at) / frames_apart, band.crowd.played[character % 2]);
            in_step += @intFromBool(drawn_at == last_beat);
            asked_since += @intFromBool(drawn_at != last_beat);
        }
    }
    report.print("\n  in step {d} times, asked something new since {d}\n", .{ in_step, asked_since });
    try expect(in_step > 8 and asked_since > 1);
}

test "robot_imaginer: he begins again from a body, asked what he had been, and the others go on" {
    const gpa: Allocator = testing_allocator;
    var five: LedStream = undefined;
    try five.init(gpa, .{}, 1, null);
    defer five.deinit(gpa);
    const stream: *Stream = five.stream;
    const stage: *const GenoMotions = &five.made.stage;
    const model: *const rbt.Model = stage.model;
    const shape: SlotShape = stream.options.shape;
    const kept: usize = shape.keptFrames();
    // The second and the fourth are put on a body: as the fifth will be, a metre aside, moving the way it faces.
    const velocities: []f32 = try gpa.alloc(f32, model.dof_count);
    defer gpa.free(velocities);
    @memset(velocities, 0);
    const positions: []f32 = try gpa.dupe(f32, stream.clips[4].pose(shape.round_frames + 1));
    defer gpa.free(positions);
    positions[0] += 1;
    var onlooker: Crowd = try five.imaginer.makeCrowd(gpa, stage, 1, 1);
    defer onlooker.deinit();
    try onlooker.putOnBody(0, positions, velocities);
    const facing: Vec = rotate(onlooker.places[0].local_rotations[0], vec(0, 0, 1));
    // The robot's x and y are the game's x and minus its z.
    const speed: f32 = 0.6;
    velocities[0] = speed * facing[0];
    velocities[1] = -speed * facing[2];
    var bodies: [LedStream.characters]?BodyState = @splat(null);
    bodies[1] = .{ .positions = positions, .velocities = velocities };
    bodies[3] = bodies[1];
    var asked_before: [LedStream.characters][16]CharacterInput = undefined;
    const last_frames: []f32 = try gpa.alloc(f32, LedStream.characters * kept * model.coordinate_count);
    defer gpa.free(last_frames);
    const kept_numbers: usize = kept * model.coordinate_count;
    for (stream.clips, stream.inputs, 0..) |clip, inputs, character| {
        @memcpy(asked_before[character][0..kept], inputs[shape.round_frames..]);
        const frames: []const f32 = clip.targets[shape.round_frames * model.coordinate_count ..];
        @memcpy(last_frames[character * kept_numbers ..][0..kept_numbers], frames);
    }
    stream.playRound(&bodies);
    for (stream.clips, stream.inputs, bodies, 0..) |clip, inputs, body, character| {
        for (asked_before[character][0..kept], inputs[0..kept]) |was, is| {
            try expect(!is.asksAnew(was));
        }
        const were: []const f32 = last_frames[character * kept_numbers ..][0..kept_numbers];
        if (body == null) {
            try expectEqualSlices(f32, were, clip.targets[0..kept_numbers]);
            continue;
        }
        try expectEqualSlices(f32, positions, clip.pose(SlotShape.present));
        for (0..2) |axis| {
            const earlier: f32 = positions[axis] - velocities[axis] * robot_stream.frame_seconds;
            try expectApproxEqAbs(earlier, clip.pose(0)[axis], 1.0e-4);
        }
        // On from there: no frame of his is where he had been, and the first few are a step from the body.
        const third: []const f32 = clip.pose(SlotShape.present + 2);
        try expect(hypot(third[0] - positions[0], third[1] - positions[1]) < 0.1);
        const is_led: bool = character < LedStream.led;
        if (is_led) {
            const turned_rad: f32 = five.mostTurned(character, SlotShape.present);
            try expect(turned_rad < 1.0e-3);
            const last: []const f32 = clip.pose(clip.frame_count - 1);
            const seconds: f32 = _f32(clip.frame_count - 1 - SlotShape.present) * robot_stream.frame_seconds;
            var worst: f32 = 0;
            for (0..2) |axis| {
                worst = @max(worst, @abs(positions[axis] + velocities[axis] * seconds - last[axis]));
            }
            report.print("\n  he ends {d:.3} m from where the body went\n", .{worst});
            try expect(worst < 0.1);
        }
    }
}

/// Every character of `five`'s stream begun on one body, `rounds` rounds one after the other, and motion matching's
/// answers kept in `answers`: the body's pose in `positions`, its velocities in `velocities`.
fn keepRounds(
    five: *const LedStream,
    answers: *Answers,
    rounds: usize,
    positions: []const f32,
    velocities: []const f32,
) void {
    const stream: *Stream = five.stream;
    for (0..rounds) |_| {
        for (stream.bodies) |*body| {
            body.* = .{ .positions = positions, .velocities = velocities };
        }
        stream.playRound(stream.bodies);
        answers.keep(stream);
    }
}

test "robot_imaginer: what motion matching answered bodies with is kept whole, and read back from its file" {
    const gpa: Allocator = testing_allocator;
    var five: LedStream = undefined;
    try five.init(gpa, .{}, 1, null);
    defer five.deinit(gpa);
    const stream: *Stream = five.stream;
    const stage: *const GenoMotions = &five.made.stage;
    const width: usize = stage.coordinateCount();
    const velocities: []f32 = try gpa.alloc(f32, stage.model.dof_count);
    defer gpa.free(velocities);
    for (velocities, 0..) |*speed, number| {
        speed.* = 0.01 * _f32(number) - 0.1;
    }
    const positions: []f32 = try gpa.dupe(f32, stream.clips[4].pose(40));
    defer gpa.free(positions);
    var answers: Answers = try .init(gpa, stage, stream.options.shape, 5);
    defer answers.deinit();
    // The last two are motion matching's, and each is kept once in four rounds: ten rounds hold five answers.
    var kept_of: [LedStream.characters]usize = @splat(0);
    for (0..10) |_| {
        const kept_before: usize = answers.count;
        keepRounds(&five, &answers, 1, positions, velocities);
        try expect(answers.count <= kept_before + 1);
        for (kept_before..answers.count) |answer| {
            const poses: []const f32 = answers.posesAt(answer);
            const last: []const f32 = poses[poses.len - width ..];
            const whose: usize = for (stream.clips, 0..) |clip, character| {
                if (eql(f32, clip.pose(75), last)) {
                    break character;
                }
            } else return error.TestUnexpectedResult;
            kept_of[whose] += 1;
            try expectEqual(@as(usize, 38), poses.len / width);
            for (answers.inputsAt(answer), 0..) |input, frame| {
                try expectEqualSlices(f32, stream.clips[whose].pose(1 + 2 * frame), poses[frame * width ..][0..width]);
                try expectEqualDeep(stream.inputs[whose][1 + 2 * frame], input);
            }
            try expectEqualSlices(f32, positions, poses[0..width]);
            try expectEqualSlices(f32, velocities, answers.velocitiesOf(answer));
        }
    }
    try expectEqual(@as(usize, 5), answers.count);
    try expectEqual(@as(usize, 5), kept_of[3] + kept_of[4]);
    try expect(kept_of[3] >= 2 and kept_of[4] >= 2);

    const bytes: []u8 = try answers.encode(gpa);
    defer gpa.free(bytes);
    var read: Answers = try .decode(gpa, stage, bytes);
    defer read.deinit();
    try expect(read.isFull());
    try expectEqualSlices(f32, answers.coordinates, read.coordinates);
    try expectEqualSlices(f32, answers.velocities, read.velocities);
    try expectEqualDeep(answers.inputs, read.inputs);
    bytes[0] = 'Y';
    try expectError(error.NotANetworkFile, Answers.decode(gpa, stage, bytes));

    // Asked another thing at every frame, with an aim and without, he is read back asked each at its own.
    const changing: []CharacterInput = stream.inputs[3];
    const actions: []const CharacterInput.Action = std.enums.values(CharacterInput.Action);
    for (changing, 0..) |*input, frame| {
        const has_aim: bool = frame % 3 > 0;
        input.* = .{
            .velocity = vec(_f32(frame), 0, -0.5),
            .aim_direction = if (has_aim) vec(0.6, 0, 0.8) else null,
            .action = actions[frame % actions.len],
        };
    }
    stream.round_number = 1;
    var one: Answers = try .init(gpa, stage, stream.options.shape, 1);
    defer one.deinit();
    one.keep(stream);
    const bytes_of_one: []u8 = try one.encode(gpa);
    defer gpa.free(bytes_of_one);
    var one_read: Answers = try .decode(gpa, stage, bytes_of_one);
    defer one_read.deinit();
    try expectEqual(@as(usize, 1), one_read.count);
    for (one_read.inputsAt(0), 0..) |input, frame| {
        try expectEqualDeep(changing[1 + 2 * frame], input);
    }
    // The file's last number is the last input's action: one there is not.
    const last_action: *[4]u8 = bytes_of_one[bytes_of_one.len - 4 ..][0..4];
    last_action.* = @bitCast(_f32(actions.len));
    try expectError(error.NotAnswers, Answers.decode(gpa, stage, bytes_of_one));
}

test "robot_imaginer: an answer is learned from its body on, as he reads it and is asked there at play" {
    const gpa: Allocator = testing_allocator;
    var five: LedStream = undefined;
    const travels: robot_stream.PlayerSettings = .{ .floor_share = 0, .dance_share = 0 };
    try five.init(gpa, travels, 1, null);
    defer five.deinit(gpa);
    const stage: *const GenoMotions = &five.made.stage;
    const width: usize = stage.coordinateCount();
    var tracks: Tracks = try .play(gpa, stage, .{ .characters = 2, .player = travels }, 10);
    defer tracks.deinit();
    // The body runs, and no motion holds it: it leans to a side.
    const track: []const f32 = tracks.coordinatesOf(0);
    const fastest: usize = fastestFrame(track, width);
    const velocities: []f32 = try gpa.alloc(f32, stage.model.dof_count);
    defer gpa.free(velocities);
    const positions: []f32 = try gpa.dupe(f32, track[fastest * width ..][0..width]);
    defer gpa.free(positions);
    rbt.differentiatePos(stage.model, velocities, track[(fastest - 1) * width ..][0..width], positions, frame_seconds);
    const lean: Quat = quatFromAxisAngle(vec(1, 0, 0), 0.4);
    const leaning: Quat = qmul(lean, positions[3..7].*);
    positions[3..7].* = leaning;
    var answers: Answers = try .init(gpa, stage, five.stream.options.shape, 6);
    defer answers.deinit();
    keepRounds(&five, &answers, 12, positions, velocities);
    try expect(answers.isFull());

    var reader: Reader = try .init(gpa, stage);
    defer reader.deinit();
    const chunk_frames: usize = 16;
    var without: Table = try .init(gpa, &reader, tracks, &.{}, chunk_frames);
    defer without.deinit();
    var table: Table = try .init(gpa, &reader, tracks, &.{answers}, chunk_frames);
    defer table.deinit();
    const examples: FlowExamples = table.examples;
    try expectEqual(without.examples.frame_count, without.first_answer_row);
    try expectEqual(without.examples.frame_count, table.first_answer_row);
    try expectEqual(@as(usize, 0), without.body_count);

    const alone: Crowd.Settings = .{ .characters = 1, .code_width = 4, .played_frames = chunk_frames };
    var crowd: Crowd = try .init(gpa, stage, &table.statistics, alone);
    defer crowd.deinit();
    const written: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(written);
    var row: usize = table.first_answer_row;
    var bodies: usize = 0;
    var farthest: f32 = 0;
    for (0..answers.count) |answer| {
        var prepared: PreparedTake = try reader.prepare(gpa, answers.posesAt(answer), track_preparation);
        defer prepared.deinit(gpa);
        var ranges: ArrayList(TakeRange) = .empty;
        defer ranges.deinit(gpa);
        try Table.cutTrack(gpa, &prepared, answers.inputsAt(answer), 0, chunk_frames, &ranges);
        for (ranges.items) |range| {
            defer row += range.count;
            if (range.first > 0) {
                continue;
            }
            bodies += 1;
            // He is put there as at play: what he goes on from and what he is asked are the table's.
            try crowd.putOnBody(0, positions, velocities);
            try expectEqualSlices(f32, examples.rowOf(row), crowd.nowOf(0));
            crowd.gather(&.{answers.inputsAt(answer)[1]});
            try expectEqualSlices(f32, table.goals[(row + 1) * goal_width ..][0..goal_width], crowd.goals);
            // And the table's chunk after it, as it is drawn, is motion matching's answer.
            const window: []const f32 = examples.normalised[(row + 1) * examples.width ..];
            @memcpy(crowd.chunkOf(0), window[0 .. chunk_frames * examples.width]);
            for (1..chunk_frames + 1) |frame| {
                crowd.step(0, written);
                const answered: []const f32 = answers.posesAt(answer)[frame * width ..][0..width];
                crowd.reader.writeCoordinates(crowd.places[0], written);
                farthest = @max(farthest, try farthestBody(gpa, stage.model, answered, written));
            }
        }
    }
    report.print("\n  {d} bodies of {d}; played from the table, no joint strays {d:.1} mm from the answer\n", .{
        bodies,
        answers.count,
        farthest * 1000,
    });
    try expectEqual(examples.frame_count, row);
    try expectEqual(bodies, table.body_count);
    try expect(bodies >= 3 and farthest < 0.002);
}

test "robot_imaginer: one answer in four is asked what the next character is" {
    const character_count: usize = 6;
    for (0..character_count) |character| {
        var changes: usize = 0;
        for (3..7) |round_number| {
            const asked_as: usize = Answers.askedAs(character, round_number, character_count);
            const is_the_next: bool = asked_as == (character + 1) % character_count;
            try expect(is_the_next or asked_as == character);
            changes += @intFromBool(is_the_next);
        }
        try expectEqual(1, changes);
    }
}

/// THE LAST ROWS OF `table` ARE `answers`, an imaginer's own: from the frame that he had, the rows after it take him
/// along motion matching's answer, from where he was.
fn holdAgainstAnswers(
    gpa: Allocator,
    stage: *const GenoMotions,
    table: Table,
    answers: Answers,
    chunk_frames: usize,
) !void {
    const width: usize = stage.coordinateCount();
    const body: usize = answers.body_frame;
    const examples: FlowExamples = table.examples;
    const statistics: PoseStatistics = table.statistics;
    const rows_an_answer: usize = answers.frame_count - body - Table.edge_frames;
    const alone: Crowd.Settings = .{ .characters = 1, .code_width = 4, .played_frames = chunk_frames };
    var crowd: Crowd = try .init(gpa, stage, &statistics, alone);
    defer crowd.deinit();
    const written: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(written);
    const his_frame: []f32 = try gpa.alloc(f32, examples.width);
    defer gpa.free(his_frame);
    const lowest: []const f32 = statistics.lowest;
    const highest: []const f32 = statistics.highest;
    var farthest: f32 = 0;
    var farthest_from_him: f32 = 0;
    var held_numbers: usize = 0;
    for (0..answers.count) |answer| {
        const row: usize = table.last_set_row + answer * rows_an_answer;
        // His frame is the row's, but where a number of it is past any the table holds.
        statistics.normalise(answers.ownFrameOf(answer), his_frame);
        for (his_frame, examples.rowOf(row), lowest, highest) |own, read, low, high| {
            const is_held: bool = (own < low and read == low) or (own > high and read == high);
            held_numbers += @intFromBool(is_held);
            farthest_from_him = if (is_held) farthest_from_him else @max(farthest_from_him, @abs(read - own));
        }
        // It is he himself: played as a frame, his body is the one that was answered.
        crowd.forgetChunks();
        crowd.gather(&.{answers.inputsAt(answer)[0]});
        statistics.normalise(answers.ownFrameOf(answer), crowd.chunkOf(0)[0..examples.width]);
        crowd.step(0, written);
        for (answers.poseAt(answer, body)[7..], written[7..]) |held, own| {
            try expectApproxEqAbs(held, own, 2.0e-3);
        }
        const place: *PoseFrame = &crowd.places[0];
        place.local_positions[0] = answers.own_places[answer].position;
        place.local_rotations[0] = answers.own_places[answer].rotation;
        crowd.forgetChunks();
        crowd.gather(&.{answers.inputsAt(answer)[0]});
        try expectEqualSlices(f32, table.goals[(row + 1) * goal_width ..][0..goal_width], crowd.goals);
        const window: []const f32 = examples.normalised[(row + 1) * examples.width ..];
        @memcpy(crowd.chunkOf(0), window[0 .. chunk_frames * examples.width]);
        for (body + 1..body + chunk_frames + 1) |frame| {
            crowd.step(0, written);
            farthest = @max(farthest, try farthestBody(gpa, stage.model, answers.poseAt(answer, frame), written));
        }
    }
    report.print("\n  his numbers {e:.1} apart, {d} of {d} held; no joint strays {d:.1} mm from the answer\n", .{
        farthest_from_him,
        held_numbers,
        answers.count * examples.width,
        farthest * 1000,
    });
    const few_are_held: bool = 20 * held_numbers < answers.count * examples.width;
    try expect(farthest_from_him < 1.0e-3 and few_are_held and farthest < 0.002);
}

test "robot_imaginer: answered where he comes to by himself, his chunk from there is motion matching's" {
    const gpa: Allocator = testing_allocator;
    const made: *robot_stream.TestStage = try .init(gpa);
    defer made.deinit(gpa);
    const stage: *const GenoMotions = &made.stage;
    var imaginer: Imaginer = try .initUntaught(gpa, stage);
    defer imaginer.deinit();
    const travels: robot_stream.PlayerSettings = .{ .floor_share = 0, .dance_share = 0 };
    const chunk_frames: usize = 16;
    // Two rounds of three characters, and one of the third.
    const options: Stream.Options = .{ .characters = 3, .player = travels };
    var answers: Answers = try answerImaginer(gpa, stage, &imaginer, options, chunk_frames, 7);
    defer answers.deinit();
    try expect(answers.isFull());
    const body: usize = answers.body_frame;
    for (0..answers.count) |answer| {
        // Nobody taught him: he came there stiff, and motion matching steps on.
        const posture: []const f32 = answers.poseAt(answer, body)[7..];
        var most_stiff: f32 = 0;
        var most_moved: f32 = 0;
        for (0..answers.frame_count) |frame| {
            for (posture, answers.poseAt(answer, frame)[7..]) |held, coordinate| {
                const change: f32 = @abs(coordinate - held);
                most_stiff = if (frame < body) @max(most_stiff, change) else most_stiff;
                most_moved = if (frame > body) @max(most_moved, change) else most_moved;
            }
        }
        // His root goes on as it went: the answer's frames are as far apart in time as his.
        const root_velocity: []const f32 = answers.velocitiesOf(answer)[0..2];
        const root_before: []const f32 = answers.poseAt(answer, body)[0..2];
        const root_after: []const f32 = answers.poseAt(answer, body + 1)[0..2];
        const stepped: f32 = hypot(root_after[0] - root_before[0], root_after[1] - root_before[1]) / frame_seconds;
        const went: f32 = hypot(root_velocity[0], root_velocity[1]);
        report.print("\n  he had moved {e:.1} rad, and moves {d:.2}; he went {d:.2} m/s, and goes {d:.2}\n", .{
            most_stiff,
            most_moved,
            went,
            stepped,
        });
        try expect(most_stiff < 1.0e-3 and most_moved > 0.1);
        try expect(went > 0.2 and @abs(stepped - went) < 0.25 * went);
        for (answers.inputsAt(answer)) |input| {
            try expect(!input.asksAnew(answers.inputsAt(answer)[0]));
        }
    }

    var reader: Reader = try .init(gpa, stage);
    defer reader.deinit();
    var tracks: Tracks = try .play(gpa, stage, .{ .characters = 2, .player = travels }, 10);
    defer tracks.deinit();
    var table: Table = try .init(gpa, &reader, tracks, &.{answers}, chunk_frames);
    defer table.deinit();
    const examples: FlowExamples = table.examples;
    try expectEqual(answers.count, table.body_count);
    const rows_an_answer: usize = answers.frame_count - body - Table.edge_frames;
    try expectEqual(examples.frame_count, table.first_answer_row + answers.count * rows_an_answer);

    try holdAgainstAnswers(gpa, stage, table, answers, chunk_frames);

    // Answered anew, as other players of his: the rows hold those answers, and the tracks' rows are what they were.
    var asking_others: Stream.Options = options;
    asking_others.player.seed +%= 1;
    var others: Answers = try answerImaginer(gpa, stage, &imaginer, asking_others, chunk_frames, answers.most);
    defer others.deinit();
    const tracks_numbers: []const f32 = examples.normalised[0 .. table.last_set_row * examples.width];
    const tracks_before: []const f32 = try gpa.dupe(f32, tracks_numbers);
    defer gpa.free(tracks_before);
    try expectEqual(table.first_answer_row, table.last_set_row);
    try table.answerAnew(&reader, &others, chunk_frames);
    try expectEqualSlices(f32, tracks_before, tracks_numbers);
    try holdAgainstAnswers(gpa, stage, table, others, chunk_frames);
}

test "robot_imaginer: the same led stream on one thread and on three, to the bit" {
    const gpa: Allocator = testing_allocator;
    var threaded: Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    const asks: robot_stream.PlayerSettings = .{ .floor_share = 0.2, .dance_share = 0.2 };
    var alone: LedStream = undefined;
    try alone.init(gpa, asks, 1, null);
    defer alone.deinit(gpa);
    var together: LedStream = undefined;
    try together.init(gpa, asks, 3, threaded.io());
    defer together.deinit(gpa);
    for (0..3) |round| {
        for ([_]*Stream{ alone.stream, together.stream }) |stream| {
            const still: []f32 = try gpa.alloc(f32, alone.made.stage.model.dof_count);
            defer gpa.free(still);
            @memset(still, 0);
            const body: []f32 = try gpa.dupe(f32, stream.clips[round].pose(40));
            defer gpa.free(body);
            var bodies: [LedStream.characters]?BodyState = @splat(null);
            bodies[round] = .{ .positions = body, .velocities = still };
            stream.playRound(&bodies);
        }
        const one: *const Stream = alone.stream;
        const three: *const Stream = together.stream;
        for (one.clips, three.clips, one.rows, three.rows) |clip, other, rows, other_rows| {
            try expectEqualSlices(f32, clip.targets, other.targets);
            try expectEqualSlices(?u16, rows, other_rows);
        }
    }
}

test "robot_imaginer: what he is doing is read off what he is asked and his hips, and a fall by no way counts nowhere" {
    try expectEqual(Doing.travelling, doingOf(.move, 0.9));
    try expectEqual(Doing.getting_up, doingOf(.move, 0.5));
    try expectEqual(Doing.getting_up, doingOf(.dance, 0.2));
    try expectEqual(Doing.dancing, doingOf(.dance, 0.9));
    try expectEqual(Doing.going_down, doingOf(.lie_on_back, 0.9));
    try expectEqual(Doing.going_down, doingOf(.lie_on_side, 0.5));
    try expectEqual(Doing.lying, doingOf(.lie_on_front, 0.2));
    // Stiff on his feet, asked to lie or to dance, he does neither by a take's way.
    const gpa: Allocator = testing_allocator;
    var five: LedStream = undefined;
    try five.init(gpa, .{ .floor_share = 0.5, .dance_share = 0.4 }, 1, null);
    defer five.deinit(gpa);
    const stream: *Stream = five.stream;
    var by_no_way: usize = 0;
    var by_one: usize = 0;
    for (0..6) |_| {
        stream.playRound(&.{});
        for (stream.rows, stream.inputs, 0..) |rows, inputs, character| {
            const frame: usize = 40;
            const is_led: bool = character < LedStream.led;
            const is_a_travel: bool = inputs[frame].action == .move;
            try expectEqual(is_led and !is_a_travel, rows[frame] == null);
            var falls_before: f32 = 0;
            for (stream.book.falls) |falls| {
                falls_before += falls;
            }
            stream.players[character].again = null;
            stream.countFall(character, frame);
            var falls_after: f32 = 0;
            for (stream.book.falls) |falls| {
                falls_after += falls;
            }
            const counted: f32 = if (rows[frame] == null) 0 else 1;
            try expectApproxEqAbs(counted, falls_after - falls_before, 1.0e-3);
            by_no_way += @intFromBool(rows[frame] == null);
            by_one += @intFromBool(rows[frame] != null);
        }
    }
    report.print("\n  {d} falls by no way, {d} by one\n", .{ by_no_way, by_one });
    try expect(by_no_way > 3 and by_one > 3);
}
