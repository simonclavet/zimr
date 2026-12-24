//! motion_code - HALF A SECOND OF MOTION AS A FEW HUNDRED NUMBERS, WRITTEN BY HAND (robotgpu_plan.md 4.28)
//!
//! A flow draws a chunk of motion whole, as the numbers of a code (`character_flow_kit.ChunkCodeFlow`). A code that a
//! network has learned gives each chunk back slower than it was, by a seventh of its speed; each chunk begins where the
//! last one ended, and within seconds a dance stands still (Dec 24). Nobody learns this one. It is a sum of cosines,
//! and a motion written in it and read back is the motion.
//!
//! A CHUNK is the frame he is at, x_0, and the C frames after it (`character_flow.PoseLayout`, with the limbs). Of each
//! number p of a frame that moves, the code has some cosines over the chunk, each of unit length:
//!
//!     b_j(k) = sqrt((j ? 2 : 1) / C) cos(pi j (k - 1/2) / C)                      k = 1 .. C
//!
//!     of its CHANGE from frame to frame      c_j = m_j sum_k b_j(k) (p_k - p_(k-1))
//!     of the number itself (`Reading`)       c_j = m_j sum_k b_j(k) p_k           where it is a speed, or a contact
//!
//! so that a chunk goes on from wherever he is. m_j is what a unit of the number moves, in metres, times the cosine's
//! weight (`cosineWeight`): a flow that errs by so much in one number of the code errs by as much in any other.
//!
//!     what                                     numbers   cosines
//!     the joints' turns, two axes each             144         4      the pose; the limbs have places of their own:
//!     the hands' places, seen from him               6         8      reached by the arms (`reachWithArm`)
//!     the toes' velocities in the world              6         8      reached by the legs (`solveLegIk`)
//!     the hips' place                                3         8
//!     his way over the floor, and his turn           3         8
//!     the contacts                                   2         8
//!
//! THE SIZES are the last numbers of a code (`Size`): how much each hand, the trunk, the hips and each toe move in the
//! chunk, slow, middle and fast movement each by itself. WHY. Where he could go this way or that, what a flow draws has
//! something of both, and the mean of two ways is slower than either; but both are as fast, and so their mean speed is
//! right. So how fast is said beside which way, and what was drawn is brought to the speed that was said (`giveBack`).
//! Sound is coded so (Opus: "gain and shape"): whatever is lost of a band's shape, it is as loud as it was.
//!
//! READ BACK (`Player.play`), a code is a motion he can do: his way added up from where he is, the pose put on it, each
//! toe where its velocities lead - on the floor, at rest, while it is down (`nextToe`) - and the leg reaching for it,
//! each hand likewise.

const std = @import("std");
const zm = @import("zm");
const character_flow = @import("character_flow.zig");
const motion_matching = @import("motion_matching.zig");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const sortSlice = std.mem.sort;
const LegJoints = motion_matching.LegJoints;
const LimbEnds = character_flow.LimbEnds;
const PoseKind = character_flow.PoseKind;
const PoseLayout = character_flow.PoseLayout;
const PoseRange = character_flow.PoseRange;
const PoseStatistics = character_flow.PoseStatistics;
const Skeleton = character_flow.Skeleton;
const SkeletonPose = motion_matching.SkeletonPose;
const TakeRoles = motion_matching.TakeRoles;

const Vec = zm.Vec;
const Quat = zm.Quat;
const vec = zm.vec;
const splat = zm.splat;
const cross = zm.cross;
const length3 = zm.length3;
const normalize3 = zm.normalize3;
const qmul = zm.qmul;
const conjugate = zm.conjugate;
const rotate = zm.rotate;
const normalizeQuat = zm.normalizeQuat;
const quatFromTo = zm.quatFromTo;
const quatFromNormAxisAngle = zm.quatFromNormAxisAngle;
const quat_identity = zm.quat_identity;
const twoAxis = zm.twoAxis;
const fromTwoAxis = zm.fromTwoAxis;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const lerp = zm.lerp;
const smoothStep = zm.smoothStep;
const cosRad = zm.cosRad;
const acosRad = zm.acosRad;
const pi = zm.pi;
const assertf = zm.assertf;
const _f32 = zm._f32;
const _f64 = zm._f64;

/// HOW A CODE IS CUT.
pub const Shape = struct {
    /// The frames of a chunk, 30 a second.
    chunk_frames: u32 = 16,
    /// The cosines of a joint's turns: over 16 frames four keep 0.963 of the hands' and the feet's speed (Dec 24).
    joint_cosines: u32 = 4,
    /// And of every other number: eight keep 0.997.
    cosines: u32 = 8,
};

/// HOW A NUMBER OF A FRAME IS READ over a chunk: its change from frame to frame, or itself.
pub const Reading = enum(u32) { change, value };

/// A NUMBER OF A CODE: one cosine of one of a frame's numbers.
pub const Row = struct {
    /// Which of a frame's numbers, and which cosine of it.
    column: u32,
    cosine: u32,
    reading: Reading,
    /// What a unit of the number is in the code: the metres it moves, times the cosine's weight.
    metres: f32,
    /// The size that it is brought to (`MotionCode.sizes`); `no_size`: none.
    size: u32,

    pub const no_size: u32 = 0xffff;
};

/// HOW MUCH A PART OF HIM MOVES in a chunk: the length of `count` numbers of the code from `first`, all of them
/// together, times `size_weight`.
pub const Size = struct { first: u32, count: u32 };

/// How much a size weighs beside the numbers it is of: a flow has fourteen of them to get right among seven hundred.
pub const size_weight: f32 = 2;

/// THE JOINTS OF AN ARM: the shoulder blade's, the arm's, the elbow and the hand, each the next one's parent.
pub const ArmJoints = struct {
    blade: usize,
    upper: usize,
    lower: usize,
    hand: usize,
};

/// HIS LEGS AND ARMS as joints of a prepared skeleton, whose first bone is the simulation bone: the left, then the
/// right.
pub const Limbs = struct {
    legs: [2]LegJoints,
    arms: [2]ArmJoints,

    /// From the roles of the take it was made of, whose joints are each a place earlier.
    pub fn ofRoles(skeleton: Skeleton, roles: TakeRoles) error{NoHands}!Limbs {
        var limbs: Limbs = undefined;
        for (&limbs.legs, roles.legs) |*leg, of_take| {
            leg.* = .{
                .hips = of_take.hips + 1,
                .thigh = of_take.thigh + 1,
                .shin = of_take.shin + 1,
                .foot = of_take.foot + 1,
                .toe = of_take.toe + 1,
                .knee_axis = of_take.knee_axis,
            };
        }
        for (&limbs.arms, roles.hands) |*arm, hand_of_take| {
            const hand: usize = (hand_of_take orelse return error.NoHands) + 1;
            const lower: usize = @intCast(skeleton.parents[hand]);
            const upper: usize = @intCast(skeleton.parents[lower]);
            const blade: usize = @intCast(skeleton.parents[upper]);
            arm.* = .{ .blade = blade, .upper = upper, .lower = lower, .hand = hand };
        }
        return limbs;
    }

    /// Where they end.
    pub fn ends(limbs: Limbs) LimbEnds {
        return .{
            .toes = .{ limbs.legs[0].toe, limbs.legs[1].toe },
            .hands = .{ limbs.arms[0].hand, limbs.arms[1].hand },
        };
    }
};

/// THE BODY a code is played on: a prepared skeleton, by each bone's parent, its legs and arms, and how high over the
/// floor its left and its right toe are where he stands on them.
pub const Body = struct {
    parents: []const i32,
    limbs: Limbs,
    toes_stand_at: [2]f32,

    /// His whose `frames` are, normalised by `statistics`, [frame][number]: a toe stands at the middle of the heights
    /// that it is at while it is down and he is on his feet. `parents` stays the caller's.
    pub fn init(
        gpa: Allocator,
        statistics: PoseStatistics,
        parents: []const i32,
        limbs: Limbs,
        frames: []const f32,
    ) !Body {
        const pose_width: usize = statistics.layout.width();
        const frame_count: usize = frames.len / pose_width;
        const most_read: usize = 100_000;
        const one_in: usize = @max(frame_count / most_read, 1);
        const hips_height: usize = statistics.layout.rangeOf(.hips_position).first + 1;
        const contacts: usize = statistics.layout.rangeOf(.contacts).first;
        const toe_places: usize = statistics.layout.rangeOf(.toe_places).first;
        const numbers: []f32 = try gpa.alloc(f32, pose_width);
        defer gpa.free(numbers);
        var heights: [2]ArrayList(f32) = @splat(.empty);
        defer for (&heights) |*of_side| {
            of_side.deinit(gpa);
        };
        var body: Body = .{ .parents = parents, .limbs = limbs, .toes_stand_at = undefined };
        var frame: usize = 0;
        while (frame < frame_count) : (frame += one_in) {
            statistics.denormalise(frames[frame * pose_width ..][0..pose_width], numbers);
            if (body.onHisFeet(statistics, numbers[hips_height]) < 1) {
                continue;
            }
            for (&heights, 0..) |*of_side, side| {
                const is_down: bool = numbers[contacts + side] > 0.5;
                if (is_down) {
                    try of_side.append(gpa, numbers[toe_places + 3 * side + 1]);
                }
            }
        }
        for (&body.toes_stand_at, &heights) |*stands_at, *of_side| {
            if (of_side.items.len == 0) {
                return error.NeverOnHisFeet;
            }
            sortSlice(f32, of_side.items, {}, std.sort.asc(f32));
            stands_at.* = of_side.items[of_side.items.len / 2];
        }
        return body;
    }

    /// HOW MUCH HE IS ON HIS FEET, 0 to 1, by how high his hips are: wholly from six tenths of a leg's length, and not
    /// at all under four, where he sits or lies and his toes are anywhere.
    fn onHisFeet(body: Body, statistics: PoseStatistics, hips_height: f32) f32 {
        const leg: LegJoints = body.limbs.legs[0];
        const thigh: f32 = length3(statistics.reference_positions[leg.shin]);
        const shin: f32 = length3(statistics.reference_positions[leg.foot]);
        const leg_length: f32 = thigh + shin;
        return smoothStep(0.4 * leg_length, 0.6 * leg_length, hips_height);
    }
};

// ------------------------------------------------------------------------------------------------------------------
// THE CODE
// ------------------------------------------------------------------------------------------------------------------

/// THE COSINES OVER A CHUNK, [cosine][frame - 1]: b_j(k), and S_j(k), what they add up to from the first frame to that
/// one.
const Cosines = struct {
    frames: usize,
    values: []const f32,
    sums: []const f32,

    fn init(arena: Allocator, frames: usize, count: usize) !Cosines {
        const values: []f32 = try arena.alloc(f32, count * frames);
        const sums: []f32 = try arena.alloc(f32, count * frames);
        for (0..count) |cosine| {
            const size: f32 = @sqrt(@as(f32, if (cosine == 0) 1 else 2) / _f32(frames));
            var sum: f32 = 0;
            for (0..frames) |frame| {
                const value: f32 = size * cosRad(pi * _f32(cosine) * (_f32(frame) + 0.5) / _f32(frames));
                sum += value;
                values[cosine * frames + frame] = value;
                sums[cosine * frames + frame] = sum;
            }
        }
        return .{ .frames = frames, .values = values, .sums = sums };
    }

    /// A cosine over the chunk's frames.
    fn valuesOf(cosines: Cosines, cosine: usize) []const f32 {
        return cosines.values[cosine * cosines.frames ..][0..cosines.frames];
    }

    fn sumsOf(cosines: Cosines, cosine: usize) []const f32 {
        return cosines.sums[cosine * cosines.frames ..][0..cosines.frames];
    }
};

/// THE CODE of an imaginer's chunks (this file's head): what each of its numbers is.
pub const MotionCode = struct {
    arena: ArenaAllocator,
    chunk_frames: usize,
    /// Its numbers but for the last, which are the sizes.
    rows: []const Row,
    sizes: []const Size,
    cosines: Cosines,

    /// Slow movement is under so many cycles a second, fast movement above so many.
    const slow_under_hertz: f32 = 0.7;
    const fast_over_hertz: f32 = 2.4;
    const band_count: usize = 3;

    /// A number of a frame as it is written: `cosines` of them, a unit of it worth `metres`.
    const Column = struct {
        number: usize,
        metres: f32,
        cosines: usize,
        reading: Reading,
    };

    /// Whose the joints are: the hips themselves, the trunk and the head, a leg's or an arm's.
    const Part = enum { hips, trunk, left_leg, right_leg, left_arm, right_arm };

    /// A code being written.
    const Writing = struct {
        arena: Allocator,
        statistics: *const PoseStatistics,
        shape: Shape,
        cosines: Cosines,
        rows: ArrayList(Row) = .empty,
        sizes: ArrayList(Size) = .empty,

        /// The numbers of `range` that move at all, written so into `columns`.
        fn addColumns(
            writing: *Writing,
            columns: *ArrayList(Column),
            range: PoseRange,
            metres: f32,
            cosine_count: usize,
            reading: Reading,
        ) !void {
            for (range.first..range.first + range.count) |number| {
                const is_still: bool = writing.statistics.spreads[number] < PoseStatistics.stillest_spread;
                if (is_still) {
                    continue;
                }
                try columns.append(writing.arena, .{
                    .number = number,
                    .metres = metres,
                    .cosines = cosine_count,
                    .reading = reading,
                });
            }
        }

        /// `columns`' cosines from `first` up to `end`, cosine after cosine.
        fn addRows(
            writing: *Writing,
            columns: []const Column,
            first: usize,
            end: usize,
            size: u32,
        ) !void {
            for (first..end) |cosine| {
                for (columns) |column| {
                    if (cosine >= column.cosines) {
                        continue;
                    }
                    try writing.rows.append(writing.arena, .{
                        .column = @intCast(column.number),
                        .cosine = @intCast(cosine),
                        .reading = column.reading,
                        .metres = column.metres * cosineWeight(writing.cosines.sumsOf(cosine)),
                        .size = size,
                    });
                }
            }
        }

        /// `counted`, and `moved` with them, in as many sizes as `edges` say, a size from each to the next: of the
        /// cosines there, how long `counted`'s are together.
        fn addSized(
            writing: *Writing,
            counted: []const Column,
            moved: []const Column,
            edges: []const usize,
        ) !void {
            for (edges[0 .. edges.len - 1], edges[1..]) |first, end| {
                const size: u32 = @intCast(writing.sizes.items.len);
                const first_row: usize = writing.rows.items.len;
                try writing.addRows(counted, first, end, size);
                const count: usize = writing.rows.items.len - first_row;
                try writing.sizes.append(writing.arena, .{ .first = @intCast(first_row), .count = @intCast(count) });
                try writing.addRows(moved, first, end, size);
            }
        }
    };

    /// HOW MUCH A COSINE WEIGHS, by what it adds up to over the chunk: 1 for the speed it is, and a twenty-fifth, a
    /// frame, of the square of how far it leads. A slow cosine goes a long way, and an error in it is a hand in the
    /// wrong place; a fast one comes back.
    fn cosineWeight(sums: []const f32) f32 {
        const a_place_counts: f32 = 0.04;
        var squares: f32 = 0;
        for (sums) |sum| {
            squares += sum * sum;
        }
        return @sqrt(1 + a_place_counts * squares);
    }

    /// THE METRES THAT A UNIT OF A JOINT's TWO AXES MOVES: they change by 1.2 where he turns by a radian, about any
    /// axis on average; and that moves what hangs on the joint, as far as the farthest of it is. Of a limb, whose end
    /// is reached for, half. No less than a hand's breadth.
    fn metresOfTurn(farthest: f32, is_a_limb: bool) f32 {
        const axes_a_radian: f32 = 1.2;
        const least: f32 = 0.08;
        const share: f32 = if (is_a_limb) 0.5 else 1;
        return @max(share * farthest / axes_a_radian, least);
    }

    /// The code of chunks cut as `shape` says, of frames whose numbers are `statistics`'. `skeleton` is the prepared
    /// takes'. All it keeps is its own, from `gpa`.
    pub fn init(
        gpa: Allocator,
        statistics: PoseStatistics,
        skeleton: Skeleton,
        limbs: Limbs,
        shape: Shape,
    ) !MotionCode {
        const layout: PoseLayout = statistics.layout;
        const is_usable: bool = layout.has_limbs and shape.cosines <= shape.chunk_frames and
            shape.joint_cosines >= 1 and shape.joint_cosines <= shape.cosines;
        assertf(is_usable, @src(), "a code of {d} and {d} cosines over {d} frames, frames with limbs: {}", .{
            shape.joint_cosines,
            shape.cosines,
            shape.chunk_frames,
            layout.has_limbs,
        });
        var scratch_arena: ArenaAllocator = .init(gpa);
        defer scratch_arena.deinit();
        const scratch: Allocator = scratch_arena.allocator();
        const all_cosines: Cosines = try .init(scratch, shape.chunk_frames, shape.cosines);
        var writing: Writing = .{
            .arena = scratch,
            .statistics = &statistics,
            .shape = shape,
            .cosines = all_cosines,
        };
        const frame_seconds: f32 = statistics.frame_seconds;
        const all: usize = shape.cosines;
        const few: usize = shape.joint_cosines;

        // Every joint's axes, by whose it is.
        const bone_count: usize = layout.bone_count;
        const parts: []Part = try scratch.alloc(Part, bone_count);
        const farthest: []f32 = try scratch.alloc(f32, bone_count);
        @memset(farthest, 0);
        for (0..bone_count) |from_the_last| {
            // As far as the bones after it are long, straightened, less a fifth of it: they never are.
            const bone: usize = bone_count - 1 - from_the_last;
            if (bone > 0) {
                const parent: usize = @intCast(skeleton.parents[bone]);
                farthest[parent] = @max(farthest[parent], farthest[bone] + 0.8 * length3(skeleton.offsets[bone]));
            }
        }
        var turns: [@typeInfo(Part).@"enum".field_names.len]ArrayList(Column) = @splat(.empty);
        const rotations: PoseRange = layout.rangeOf(.rotations);
        for (1..bone_count) |bone| {
            const parent: usize = @intCast(skeleton.parents[bone]);
            const part: Part = if (bone == 1)
                .hips
            else if (bone == limbs.legs[0].thigh)
                .left_leg
            else if (bone == limbs.legs[1].thigh)
                .right_leg
            else if (bone == limbs.arms[0].blade)
                .left_arm
            else if (bone == limbs.arms[1].blade)
                .right_arm
            else if (parent == 1) .trunk else parts[parent];
            parts[bone] = part;
            const is_a_limb: bool = part != .hips and part != .trunk;
            const axes: PoseRange = .{ .first = rotations.first + 6 * (bone - 1), .count = 6 };
            const metres: f32 = metresOfTurn(farthest[bone], is_a_limb);
            try writing.addColumns(&turns[@backingInt(part)], axes, metres, few, .change);
        }

        // The hands, the trunk and the hips: slow, middle and fast movement, each a size.
        const hertz_a_cosine: f32 = 1 / (2 * _f32(shape.chunk_frames) * frame_seconds);
        const middle_from: usize = @ceil(slow_under_hertz / hertz_a_cosine);
        const fast_from: usize = @ceil(fast_over_hertz / hertz_a_cosine);
        const bands = [band_count + 1]usize{ 0, @min(middle_from, all), @min(fast_from, all), all };
        const hand_places: PoseRange = layout.rangeOf(.hand_places);
        for ([2]Part{ .left_arm, .right_arm }, 0..) |part, side| {
            var hand: ArrayList(Column) = .empty;
            const places: PoseRange = .{ .first = hand_places.first + 3 * side, .count = 3 };
            try writing.addColumns(&hand, places, 1, all, .change);
            try writing.addSized(hand.items, turns[@backingInt(part)].items, &bands);
        }
        try writing.addSized(turns[@backingInt(Part.trunk)].items, &.{}, &bands);
        const hips: *ArrayList(Column) = &turns[@backingInt(Part.hips)];
        try writing.addColumns(hips, layout.rangeOf(.hips_position), 1, all, .change);
        try writing.addSized(hips.items, &.{}, &bands);

        // The toes, a size each: one that stands has none, and so stands on. The legs follow them.
        const toe_velocities: PoseRange = layout.rangeOf(.toe_velocities);
        for (0..2) |side| {
            var toe: ArrayList(Column) = .empty;
            const velocities: PoseRange = .{ .first = toe_velocities.first + 3 * side, .count = 3 };
            try writing.addColumns(&toe, velocities, frame_seconds, all, .value);
            try writing.addSized(toe.items, &.{}, &.{ 0, all });
        }
        for ([2]Part{ .left_leg, .right_leg }) |part| {
            try writing.addRows(turns[@backingInt(part)].items, 0, few, Row.no_size);
        }

        // His way, his turn - an outstretched hand's breadth of a metre a radian - and his contacts.
        var way: ArrayList(Column) = .empty;
        const metres_a_radian: f32 = 0.5;
        const turn_metres: f32 = metres_a_radian * frame_seconds;
        try writing.addColumns(&way, layout.rangeOf(.root_velocity), frame_seconds, all, .value);
        try writing.addColumns(&way, layout.rangeOf(.root_angular_velocity), turn_metres, all, .value);
        try writing.addRows(way.items, 0, all, Row.no_size);
        var contacts: ArrayList(Column) = .empty;
        const metres_a_contact: f32 = 0.02;
        try writing.addColumns(&contacts, layout.rangeOf(.contacts), metres_a_contact, all, .value);
        try writing.addRows(contacts.items, 0, all, Row.no_size);
        return ofRows(gpa, shape.chunk_frames, writing.rows.items, writing.sizes.items);
    }

    /// The code whose numbers are `rows`, then `sizes`: one read from a file.
    pub fn ofRows(
        gpa: Allocator,
        chunk_frames: usize,
        rows: []const Row,
        sizes: []const Size,
    ) !MotionCode {
        var arena_state: ArenaAllocator = .init(gpa);
        errdefer arena_state.deinit();
        const arena: Allocator = arena_state.allocator();
        var cosine_count: usize = 0;
        for (rows) |row| {
            cosine_count = @max(cosine_count, row.cosine + 1);
        }
        const own_rows: []const Row = try arena.dupe(Row, rows);
        const own_sizes: []const Size = try arena.dupe(Size, sizes);
        const cosines: Cosines = try .init(arena, chunk_frames, cosine_count);
        return .{
            .arena = arena_state,
            .chunk_frames = chunk_frames,
            .rows = own_rows,
            .sizes = own_sizes,
            .cosines = cosines,
        };
    }

    pub fn deinit(code: *MotionCode) void {
        code.arena.deinit();
        code.* = undefined;
    }

    /// How many numbers a code has.
    pub fn width(code: MotionCode) usize {
        return code.rows.len + code.sizes.len;
    }

    /// How much the part that `size` is of moves, by a code's numbers.
    pub fn sizeOf(numbers: []const f32, size: Size) f32 {
        var squares: f32 = 0;
        for (numbers[size.first..][0..size.count]) |number| {
            squares += number * number;
        }
        return size_weight * @sqrt(squares);
    }

    /// A NUMBER AS A SUM OVER THE CHUNK, as a device takes it too (`zn_mlp.code_cosines`): `factor` times the sum of
    /// its cosine times what is read of the normalised frames, and `bias` more.
    pub const Sum = struct { factor: f32, bias: f32 };

    /// What a frame's numbers were normalised by comes in here: the scale of each, and where a number itself is read
    /// its offset.
    pub fn sumOf(code: MotionCode, statistics: PoseStatistics, row: Row) Sum {
        const factor: f32 = row.metres * statistics.scales[row.column];
        const over_the_chunk: f32 = switch (row.reading) {
            .change => 0,
            .value => code.cosines.sumsOf(row.cosine)[code.chunk_frames - 1],
        };
        return .{ .factor = factor, .bias = row.metres * statistics.offsets[row.column] * over_the_chunk };
    }

    /// A CHUNK WRITTEN: `window` [frame][number], normalised, the frame he is at and the chunk's frames after it.
    pub fn write(
        code: MotionCode,
        statistics: PoseStatistics,
        window: []const f32,
        out_numbers: []f32,
    ) void {
        const pose_width: usize = statistics.layout.width();
        const fits: bool = window.len == (code.chunk_frames + 1) * pose_width and out_numbers.len == code.width();
        assertf(fits, @src(), "a window of {d} numbers for {d} frames of {d}, and a code of {d} for {d}", .{
            window.len,
            code.chunk_frames + 1,
            pose_width,
            out_numbers.len,
            code.width(),
        });
        for (out_numbers[0..code.rows.len], code.rows) |*number, row| {
            const whole: Sum = code.sumOf(statistics, row);
            var sum: f32 = 0;
            for (code.cosines.valuesOf(row.cosine), 1..) |cosine, frame| {
                const now: f32 = window[frame * pose_width + row.column];
                const before: f32 = window[(frame - 1) * pose_width + row.column];
                sum += cosine * switch (row.reading) {
                    .change => now - before,
                    .value => now,
                };
            }
            number.* = whole.factor * sum + whole.bias;
        }
        for (out_numbers[code.rows.len..], code.sizes) |*number, size| {
            number.* = sizeOf(out_numbers, size);
        }
    }

    /// A CODE READ BACK BY A NETWORK's ONE PLAIN LAYER (`character_flow_kit.ChunkAutoencoder`'s decoder), its weights
    /// input-major then its biases (`kit_mlp.KitLayer`): from the frame he is at and a code to how far each of the
    /// chunk's frames is from that frame, in the spreads' units. The chunk as its cosines say it, and nothing more: no
    /// size is looked at and nothing is reached for, and a number that the code has not stays as it was.
    pub fn writeDecoder(
        code: MotionCode,
        statistics: PoseStatistics,
        out_weights: []f32,
        out_biases: []f32,
    ) void {
        const pose_width: usize = statistics.layout.width();
        const input_width: usize = pose_width + code.width();
        const output_width: usize = code.chunk_frames * pose_width;
        const fits: bool = out_weights.len == input_width * output_width and out_biases.len == output_width;
        assertf(fits, @src(), "{d} weights and {d} biases", .{ out_weights.len, out_biases.len });
        @memset(out_weights, 0);
        @memset(out_biases, 0);
        for (code.rows, 0..) |row, number| {
            const spread: f32 = statistics.spreads[row.column];
            const a_unit: f32 = 1 / (row.metres * statistics.scales[row.column] * spread);
            const over_the_chunk: []const f32 = switch (row.reading) {
                .change => code.cosines.sumsOf(row.cosine),
                .value => code.cosines.valuesOf(row.cosine),
            };
            for (over_the_chunk, 0..) |share, frame| {
                const output: usize = frame * pose_width + row.column;
                out_weights[(pose_width + number) * output_width + output] = share * a_unit;
                const is_read_whole: bool = row.reading == .value and row.cosine == 0;
                if (is_read_whole) {
                    // Not what it changes by but what it is: the frame he is at taken away again.
                    out_weights[row.column * output_width + output] = -1 / spread;
                    out_biases[output] = -statistics.offsets[row.column] / (statistics.scales[row.column] * spread);
                }
            }
        }
    }
};

// ------------------------------------------------------------------------------------------------------------------
// WHAT A FLOW LOSES, GIVEN BACK
// ------------------------------------------------------------------------------------------------------------------

/// HOW A CHUNK's MOVEMENT IS BROUGHT TO THE SIZES IT SAYS.
pub const Energy = struct {
    /// 1: to what was said. Above, everything he does is larger and faster than he learned it.
    strength: f32 = 1,
    /// No part of him is brought to less than this share of what was drawn, nor to more than this many times it.
    least: f32 = 0.8,
    most: f32 = 1.6,

    /// What moves no faster than this is as good as still, in m/s: its size is not to be trusted.
    const still_speed: f32 = 0.03;
};

/// EACH PART OF HIM BROUGHT TO HOW MUCH IT WAS SAID TO MOVE: a code's `numbers`, the cosines of each size's rows times
///
///     (said + still) / (own + still)            own: how much they move as drawn, said: the size drawn beside them
///
/// So a motion that the flow has averaged half away comes back whole, and one it drew right is left as it is.
pub fn giveBack(
    code: MotionCode,
    energy: Energy,
    frame_seconds: f32,
    numbers: []f32,
) void {
    const still: f32 = size_weight * Energy.still_speed * frame_seconds * @sqrt(_f32(code.chunk_frames));
    var times: [64]f32 = undefined;
    for (code.sizes, 0..) |size, place| {
        const own: f32 = MotionCode.sizeOf(numbers, size);
        const said: f32 = energy.strength * @max(numbers[code.rows.len + place], 0);
        times[place] = clamp((said + still) / (own + still), energy.least, energy.most);
    }
    for (numbers[0..code.rows.len], code.rows) |*number, row| {
        const has_a_size: bool = row.size != Row.no_size;
        if (has_a_size) {
            number.* *= times[row.size];
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// A CODE AS A MOTION HE CAN DO
// ------------------------------------------------------------------------------------------------------------------

/// THE FLOOR UNDER A TOE: how high over it the toe is where he stands on it, and how much that counts
/// (`Body.onHisFeet`).
const Footing = struct { stands_at: f32, counts: f32 };

/// WHERE A TOE IS NEXT, from where it was. Down, it stays. In the air it takes the `step` that was drawn for it, and on
/// the way comes nearer to where the drawn pose has it over the floor, by no more than a share of that step. Left more
/// than a hand's breadth behind by the body, it is let go.
///
/// AND THE FLOOR IS WHERE IT IS, whatever was drawn: a toe that is down near it comes to stand on it, to within a
/// centimetre, and none goes under. Only a chunk's changes are drawn, and without a floor their errors add up: after a
/// quarter of an hour's lesson his toes stood anywhere from 2 to 9 cm over it, and the takes' at 3 to 5 (Dec 24).
fn nextToe(
    was_at: Vec,
    drawn_at: Vec,
    step: Vec,
    is_down: bool,
    footing: Footing,
) Vec {
    const catches_up_by: f32 = 0.3;
    const most_behind: f32 = 0.08;
    const near_the_floor: f32 = 0.1;
    const stands_within: f32 = 0.01;
    const comes_down_by: f32 = 0.4;
    const gone_to: Vec = if (is_down) was_at else was_at + step;
    const comes_to_stand: bool = is_down and was_at[1] < footing.stands_at + near_the_floor;
    var behind: Vec = drawn_at - gone_to;
    // HOW HIGH a foot goes is the toe's own. The pose that it is drawn in is an average's, whose knees bend too little:
    // pulled to it, a foot that swings goes over the floor and does not leave it.
    behind[1] *= 1 - footing.counts;
    const gap: f32 = length3(behind);
    const caught_up: f32 = if (is_down) 0 else @min(gap, catches_up_by * length3(step));
    const share: f32 = if (gap > 1.0e-6) @max(caught_up, gap - most_behind) / gap else 0;
    var next: Vec = gone_to + splat(share) * behind;
    if (comes_to_stand) {
        const too_high: f32 = @max(next[1] - (footing.stands_at + stands_within), 0);
        next[1] -= footing.counts * comes_down_by * too_high;
    }
    next[1] = @max(next[1], footing.counts * (footing.stands_at - stands_within));
    return next;
}

/// THE ANGLE between the sides `first` and `second` of a triangle, the third across from it.
fn angleAcross(first: f32, second: f32, across: f32) f32 {
    const cosine: f32 = (first * first + second * second - across * across) / (2 * first * second);
    return acosRad(clamp(cosine, -1, 1));
}

/// A HAND BROUGHT TO `target` by the two bones above it, or as far towards it as `most_correction` and its arm allow;
/// its turn in the world stays. The elbow bends in the plane it bends in, and an arm that is as good as straight, which
/// has no plane, is swung and not bent. Every global transform is refreshed.
fn reachWithArm(pose: SkeletonPose, arm: ArmJoints, target: Vec) void {
    const most_correction: f32 = 0.15;
    const shoulder_at: Vec = pose.global_positions[arm.upper];
    const elbow_at: Vec = pose.global_positions[arm.lower];
    const hand_at: Vec = pose.global_positions[arm.hand];
    const hand_turn: Quat = pose.global_rotations[arm.hand];
    const correction: Vec = target - hand_at;
    const correction_length: f32 = length3(correction);
    if (correction_length < 1.0e-5) {
        return;
    }
    const wanted_at: Vec = hand_at + splat(@min(1, most_correction / correction_length)) * correction;
    const upper_bone: Vec = elbow_at - shoulder_at;
    const lower_bone: Vec = hand_at - elbow_at;
    const upper: f32 = length3(upper_bone);
    const lower: f32 = length3(lower_bone);
    const reach_now: f32 = length3(hand_at - shoulder_at);
    const wanted_reach: f32 = length3(wanted_at - shoulder_at);
    const is_an_arm: bool = @min(upper, lower) > 1.0e-3 and @min(reach_now, wanted_reach) > 1.0e-3;
    if (!is_an_arm) {
        return;
    }
    const across_the_bend: Vec = cross(upper_bone, lower_bone);
    const sine_of_the_bend: f32 = length3(across_the_bend) / (upper * lower);
    // From 6 degrees of bend its plane begins to count, from 17 it counts whole.
    const bends: f32 = clamp01((sine_of_the_bend - 0.1) / 0.2);
    const allowed_reach: f32 = clamp(wanted_reach, 1.02 * @abs(upper - lower), 0.998 * (upper + lower));
    const reach: f32 = lerp(reach_now, allowed_reach, bends);
    // Bent more, the hand comes nearer along the line it is on: the arm turns away from the line, and the forearm back.
    const turns_away: f32 = angleAcross(upper, reach_now, lower) - angleAcross(upper, reach, lower);
    const bends_more: f32 = angleAcross(upper, lower, reach_now) - angleAcross(upper, lower, reach);
    const axis: Vec = if (bends > 0) normalize3(across_the_bend) else vec(0, 1, 0);
    const swing: Quat = quatFromTo(normalize3(hand_at - shoulder_at), normalize3(wanted_at - shoulder_at));
    const upper_turn: Quat = qmul(swing, quatFromNormAxisAngle(axis, turns_away));
    const lower_turn: Quat = qmul(swing, quatFromNormAxisAngle(axis, turns_away + bends_more));
    const upper_global: Quat = qmul(upper_turn, pose.global_rotations[arm.upper]);
    const lower_global: Quat = qmul(lower_turn, pose.global_rotations[arm.lower]);
    const blade_global: Quat = pose.global_rotations[arm.blade];
    pose.local_rotations[arm.upper] = normalizeQuat(qmul(conjugate(blade_global), upper_global));
    pose.local_rotations[arm.lower] = normalizeQuat(qmul(conjugate(upper_global), lower_global));
    pose.local_rotations[arm.hand] = normalizeQuat(qmul(conjugate(lower_global), hand_turn));
    character_flow.forwardKinematics(
        pose.parents,
        pose.local_positions,
        pose.local_rotations,
        pose.global_positions,
        pose.global_rotations,
    );
}

/// Three numbers of `numbers` from `first`, as a vector; and a vector into them.
fn loadVec(numbers: []const f32, first: usize) Vec {
    return vec(numbers[first], numbers[first + 1], numbers[first + 2]);
}

fn storeVec(numbers: []f32, first: usize, value: Vec) void {
    numbers[first..][0..3].* = .{ value[0], value[1], value[2] };
}

/// CODES PLAYED: from the frame he is at and a code to the frames that follow. One a thread: it works in its own room.
pub const Player = struct {
    arena: ArenaAllocator,
    code: *const MotionCode,
    statistics: *const PoseStatistics,
    body: Body,
    settings: Settings,
    /// A code's numbers, as they are brought to their sizes.
    numbers: []f32,
    /// [frame][number], in the numbers' own units: the frame he is at, those that are played, and one after them.
    frames: []f32,
    /// [frame][bone]: the same as poses, the simulation bone's place seen from where it was at the first.
    local_positions: []Vec,
    local_rotations: []Quat,
    /// Of the frame at hand.
    global_positions: []Vec,
    global_rotations: []Quat,
    /// [frame][side], in the world.
    toes: [][2]Vec,
    hands: [][2]Vec,
    /// The places of the frame before the one he is at (`easeIn`): a pose vector.
    one_before: []f32,

    pub const Settings = struct {
        /// How many of a chunk's frames are played: fewer than it has, for a frame's speed is read from the next one's.
        played_frames: usize = 9,
        /// How movement is brought to the size that was said; null: it is played as it was drawn.
        energy: ?Energy = .{},
        /// Whether the feet and the hands are reached for. Neither is, and no size is looked at, where a code is only
        /// to be read as `MotionCode.writeDecoder`'s layer reads it.
        reaches: bool = true,
        /// Into a chunk at the speed he had (`easeIn`): of what lies between his last step and the chunk's first, the
        /// share that is taken up in it, and in how many frames the rest of it goes. A share of 0: none is.
        taken_up: f32 = 0.55,
        taken_up_over: f32 = 1.5,

        /// How far off the chunk he is, `frame` frames into it, in steps as large as the difference.
        fn off(settings: Settings, frame: usize) f32 {
            const frames: f32 = _f32(frame);
            return settings.taken_up * frames * @exp(-(frames - 1) / settings.taken_up_over);
        }
    };

    pub fn init(
        gpa: Allocator,
        code: *const MotionCode,
        statistics: *const PoseStatistics,
        body: Body,
        settings: Settings,
    ) !Player {
        const bone_count: usize = statistics.layout.bone_count;
        const is_usable: bool = settings.played_frames >= 1 and settings.played_frames < code.chunk_frames and
            body.parents.len == bone_count and code.sizes.len <= 64;
        assertf(is_usable, @src(), "{d} frames played of a chunk of {d}, {d} parents for {d} bones, {d} sizes", .{
            settings.played_frames,
            code.chunk_frames,
            body.parents.len,
            bone_count,
            code.sizes.len,
        });
        var arena_state: ArenaAllocator = .init(gpa);
        errdefer arena_state.deinit();
        const arena: Allocator = arena_state.allocator();
        const frame_count: usize = settings.played_frames + 2;
        var own_body: Body = body;
        own_body.parents = try arena.dupe(i32, body.parents);
        const numbers: []f32 = try arena.alloc(f32, code.width());
        const frames: []f32 = try arena.alloc(f32, frame_count * statistics.layout.width());
        const local_positions: []Vec = try arena.alloc(Vec, frame_count * bone_count);
        const local_rotations: []Quat = try arena.alloc(Quat, frame_count * bone_count);
        const global_positions: []Vec = try arena.alloc(Vec, bone_count);
        const global_rotations: []Quat = try arena.alloc(Quat, bone_count);
        const toes: [][2]Vec = try arena.alloc([2]Vec, frame_count);
        const hands: [][2]Vec = try arena.alloc([2]Vec, frame_count);
        const one_before: []f32 = try arena.alloc(f32, statistics.layout.width());
        return .{
            .arena = arena_state,
            .code = code,
            .statistics = statistics,
            .body = own_body,
            .settings = settings,
            .numbers = numbers,
            .frames = frames,
            .local_positions = local_positions,
            .local_rotations = local_rotations,
            .global_positions = global_positions,
            .global_rotations = global_rotations,
            .toes = toes,
            .hands = hands,
            .one_before = one_before,
        };
    }

    pub fn deinit(player: *Player) void {
        player.arena.deinit();
        player.* = undefined;
    }

    fn frameOf(player: *Player, frame: usize) []f32 {
        const pose_width: usize = player.statistics.layout.width();
        return player.frames[frame * pose_width ..][0..pose_width];
    }

    /// THE FRAMES AFTER `start`, the frame he is at, as `code_numbers` say them: [played frame][number], normalised and
    /// held within the takes' own range. Of each frame's numbers the speeds are read again from the frames themselves,
    /// as a prepared take's are, so that they go with what is played.
    pub fn play(
        player: *Player,
        start: []const f32,
        code_numbers: []const f32,
        out_frames: []f32,
    ) void {
        const statistics: PoseStatistics = player.statistics.*;
        const pose_width: usize = statistics.layout.width();
        const played: usize = player.settings.played_frames;
        const fits: bool = start.len == pose_width and code_numbers.len == player.code.width() and
            out_frames.len == played * pose_width;
        assertf(fits, @src(), "a frame of {d}, a code of {d} and room for {d} numbers", .{
            start.len,
            code_numbers.len,
            out_frames.len,
        });
        @memcpy(player.numbers, code_numbers);
        const is_whole: bool = player.settings.reaches;
        if (is_whole) {
            if (player.settings.energy) |energy| {
                giveBack(player.code.*, energy, statistics.frame_seconds, player.numbers);
            }
        }
        statistics.denormalise(start, player.frameOf(0));
        player.addCosines();
        if (is_whole) {
            player.easeIn();
            player.placePoses();
            player.readFrames();
        }
        for (0..played) |frame| {
            const out_frame: []f32 = out_frames[frame * pose_width ..][0..pose_width];
            statistics.normalise(player.frameOf(frame + 1), out_frame);
            statistics.clipNormalised(out_frame);
        }
    }

    /// Every frame after the first, as the cosines add up to it. What the code has not stays as it was in the first.
    fn addCosines(player: *Player) void {
        const code: *const MotionCode = player.code;
        const pose_width: usize = player.statistics.layout.width();
        const frame_count: usize = player.settings.played_frames + 2;
        const start: []const f32 = player.frameOf(0);
        for (1..frame_count) |frame| {
            @memcpy(player.frameOf(frame), start);
        }
        for (code.rows) |row| {
            const is_read_whole: bool = row.reading == .value and row.cosine == 0;
            if (is_read_whole) {
                for (1..frame_count) |frame| {
                    player.frames[frame * pose_width + row.column] = 0;
                }
            }
        }
        for (code.rows, player.numbers[0..code.rows.len]) |row, number| {
            const units: f32 = number / row.metres;
            const over_the_chunk: []const f32 = switch (row.reading) {
                .change => code.cosines.sumsOf(row.cosine),
                .value => code.cosines.valuesOf(row.cosine),
            };
            for (1..frame_count) |frame| {
                player.frames[frame * pose_width + row.column] += units * over_the_chunk[frame - 1];
            }
        }
    }

    /// INTO THE CHUNK AT THE SPEED HE HAD. A chunk is drawn from the pose he is in, and nothing makes its first step go
    /// on as fast as his last: his hands changed their speed by 21 m/s2 as a chunk of a dance began, and by 13 in any
    /// other frame of it (Dec 24). What lies between the two steps is taken up as by a spring: the first steps go by a
    /// part of it as he did, and a few frames later he is where the chunk was drawn.
    ///
    /// His last step is read from the speeds of the frame he is at: the joints', the hips' and, by the joints, the
    /// hands'. The simulation bone's and the toes' numbers are speeds themselves.
    fn easeIn(player: *Player) void {
        const settings: Settings = player.settings;
        if (settings.taken_up == 0) {
            return;
        }
        const layout: PoseLayout = player.statistics.layout;
        const bone_count: usize = layout.bone_count;
        const seconds: Vec = splat(player.statistics.frame_seconds);
        const start: []const f32 = player.frameOf(0);
        const first: []const f32 = player.frameOf(1);

        // The frame before the one he is at, as far as its places go.
        const rotations: usize = layout.rangeOf(.rotations).first;
        const angular_velocities: usize = layout.rangeOf(.angular_velocities).first;
        const hips_position: usize = layout.rangeOf(.hips_position).first;
        const hips_velocity: usize = layout.rangeOf(.hips_velocity).first;
        const hand_places: usize = layout.rangeOf(.hand_places).first;
        const one_before: []f32 = player.one_before;
        const positions: []Vec = player.local_positions[0..bone_count];
        const turns: []Quat = player.local_rotations[0..bone_count];
        @memcpy(positions, player.statistics.reference_positions);
        positions[0] = splat(0);
        positions[1] = loadVec(start, hips_position) - seconds * loadVec(start, hips_velocity);
        storeVec(one_before, hips_position, positions[1]);
        turns[0] = quat_identity;
        for (turns[1..], 0..) |*turn, bone| {
            const now: Quat = fromTwoAxis(start[rotations + 6 * bone ..][0..6].*);
            const back: Vec = -seconds * loadVec(start, angular_velocities + 3 * bone);
            turn.* = normalizeQuat(qmul(character_flow.rotationOfScaledAngleAxis(back), now));
            one_before[rotations + 6 * bone ..][0..6].* = twoAxis(turn.*);
        }
        character_flow.forwardKinematics(
            player.body.parents,
            positions,
            turns,
            player.global_positions,
            player.global_rotations,
        );
        for (player.body.limbs.arms, 0..) |arm, side| {
            storeVec(one_before, hand_places + 3 * side, player.global_positions[arm.hand]);
        }

        const pose_width: usize = layout.width();
        for ([_]PoseKind{ .rotations, .hips_position, .hand_places }) |kind| {
            const range: PoseRange = layout.rangeOf(kind);
            for (range.first..range.first + range.count) |column| {
                const between: f32 = (start[column] - one_before[column]) - (first[column] - start[column]);
                for (1..settings.played_frames + 2) |frame| {
                    player.frames[frame * pose_width + column] += between * settings.off(frame);
                }
            }
        }
        for ([_]PoseKind{ .root_velocity, .root_angular_velocity, .toe_velocities }) |kind| {
            const range: PoseRange = layout.rangeOf(kind);
            for (range.first..range.first + range.count) |column| {
                const between: f32 = start[column] - first[column];
                for (1..settings.played_frames + 2) |frame| {
                    const over_the_frame: f32 = settings.off(frame) - settings.off(frame - 1);
                    player.frames[frame * pose_width + column] += between * over_the_frame;
                }
            }
        }
    }

    /// THE FRAMES AS POSES, one after another from the one he is at: the simulation bone where its speeds lead, the
    /// joints as drawn, then each toe and each hand reached for.
    fn placePoses(player: *Player) void {
        const statistics: *const PoseStatistics = player.statistics;
        const body: Body = player.body;
        const layout: PoseLayout = statistics.layout;
        const bone_count: usize = layout.bone_count;
        const seconds: Vec = splat(statistics.frame_seconds);
        const root_velocity: usize = layout.rangeOf(.root_velocity).first;
        const root_turning: usize = layout.rangeOf(.root_angular_velocity).first;
        const hips_position: usize = layout.rangeOf(.hips_position).first;
        const rotations: usize = layout.rangeOf(.rotations).first;
        const contacts: usize = layout.rangeOf(.contacts).first;
        const toe_velocities: usize = layout.rangeOf(.toe_velocities).first;
        const hand_places: usize = layout.rangeOf(.hand_places).first;
        var facing: Quat = quat_identity;
        var root_at: Vec = splat(0);
        var toes_go_to: [2]Vec = undefined;
        for (0..player.settings.played_frames + 2) |frame| {
            const numbers: []const f32 = player.frameOf(frame);
            const facing_before: Quat = facing;
            const has_one_before: bool = frame > 0;
            if (has_one_before) {
                root_at += seconds * rotate(facing_before, loadVec(numbers, root_velocity));
                const turn: Vec = seconds * rotate(facing_before, loadVec(numbers, root_turning));
                const turned: Quat = character_flow.rotationOfScaledAngleAxis(turn);
                facing = normalizeQuat(qmul(turned, facing_before));
            }
            const positions: []Vec = player.local_positions[frame * bone_count ..][0..bone_count];
            const turns: []Quat = player.local_rotations[frame * bone_count ..][0..bone_count];
            @memcpy(positions, statistics.reference_positions);
            positions[0] = root_at;
            positions[1] = loadVec(numbers, hips_position);
            turns[0] = facing;
            for (turns[1..], 0..) |*turn, bone| {
                turn.* = fromTwoAxis(numbers[rotations + 6 * bone ..][0..6].*);
            }
            const pose: SkeletonPose = .{
                .parents = body.parents,
                .local_positions = positions,
                .local_rotations = turns,
                .global_positions = player.global_positions,
                .global_rotations = player.global_rotations,
            };
            character_flow.forwardKinematics(
                pose.parents,
                pose.local_positions,
                pose.local_rotations,
                pose.global_positions,
                pose.global_rotations,
            );
            const on_his_feet: f32 = body.onHisFeet(statistics.*, positions[1][1]);
            for (body.limbs.legs, &toes_go_to, 0..) |leg, *toe_at, side| {
                const drawn_at: Vec = pose.global_positions[leg.toe];
                if (has_one_before) {
                    const velocity: Vec = rotate(facing_before, loadVec(numbers, toe_velocities + 3 * side));
                    const is_down: bool = numbers[contacts + side] > 0.5;
                    const footing: Footing = .{ .stands_at = body.toes_stand_at[side], .counts = on_his_feet };
                    toe_at.* = nextToe(toe_at.*, drawn_at, seconds * velocity, is_down, footing);
                    _ = motion_matching.solveLegIk(pose, leg, toe_at.*);
                } else {
                    toe_at.* = drawn_at;
                }
            }
            for (body.limbs.arms, 0..) |arm, side| {
                if (has_one_before) {
                    const hand_at: Vec = loadVec(numbers, hand_places + 3 * side);
                    reachWithArm(pose, arm, root_at + rotate(facing, hand_at));
                }
            }
            for (body.limbs.legs, body.limbs.arms, 0..) |leg, arm, side| {
                player.toes[frame][side] = pose.global_positions[leg.toe];
                player.hands[frame][side] = pose.global_positions[arm.hand];
            }
        }
    }

    /// THE POSES AS FRAMES AGAIN, those that are played: every joint's turn as it was reached, the speeds between one
    /// frame and the next as a prepared take has them (`character_flow.prepareTake`), a contact 1 or 0, and the limbs'
    /// numbers where the limbs are.
    fn readFrames(player: *Player) void {
        const layout: PoseLayout = player.statistics.layout;
        const bone_count: usize = layout.bone_count;
        const a_second: Vec = splat(1 / player.statistics.frame_seconds);
        const half_a_second: Vec = splat(0.5) * a_second;
        const rotations: usize = layout.rangeOf(.rotations).first;
        const angular_velocities: usize = layout.rangeOf(.angular_velocities).first;
        const hips_velocity: usize = layout.rangeOf(.hips_velocity).first;
        const contacts: usize = layout.rangeOf(.contacts).first;
        const toe_places: usize = layout.rangeOf(.toe_places).first;
        const toe_velocities: usize = layout.rangeOf(.toe_velocities).first;
        const hand_places: usize = layout.rangeOf(.hand_places).first;
        for (1..player.settings.played_frames + 1) |frame| {
            const numbers: []f32 = player.frameOf(frame);
            const before: usize = (frame - 1) * bone_count;
            const now: usize = frame * bone_count;
            const after: usize = (frame + 1) * bone_count;
            for (1..bone_count) |bone| {
                const turn_before: Quat = player.local_rotations[before + bone];
                const turn_now: Quat = player.local_rotations[now + bone];
                const turn_after: Quat = player.local_rotations[after + bone];
                numbers[rotations + 6 * (bone - 1) ..][0..6].* = twoAxis(turn_now);
                const turning: Vec = character_flow.turnBetween(turn_before, turn_now) +
                    character_flow.turnBetween(turn_now, turn_after);
                storeVec(numbers, angular_velocities + 3 * (bone - 1), half_a_second * turning);
            }
            const hips_go: Vec = player.local_positions[after + 1] - player.local_positions[before + 1];
            storeVec(numbers, hips_velocity, half_a_second * hips_go);
            const into_his_frame: Quat = conjugate(player.local_rotations[now]);
            const into_the_one_before: Quat = conjugate(player.local_rotations[before]);
            const root_at: Vec = player.local_positions[now];
            for (0..2) |side| {
                const is_down: bool = numbers[contacts + side] > 0.5;
                numbers[contacts + side] = if (is_down) 1 else 0;
                const toe_at: Vec = player.toes[frame][side];
                const toe_step: Vec = toe_at - player.toes[frame - 1][side];
                storeVec(numbers, toe_places + 3 * side, rotate(into_his_frame, toe_at - root_at));
                storeVec(numbers, toe_velocities + 3 * side, rotate(into_the_one_before, toe_step * a_second));
                storeVec(numbers, hand_places + 3 * side, rotate(into_his_frame, player.hands[frame][side] - root_at));
            }
        }
    }
};

// ------------------------------------------------------------------------------------------------------------------
// TESTS
// ------------------------------------------------------------------------------------------------------------------

const testing_allocator = std.testing.allocator;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const Random = std.Random;
/// The motions the tests read (`test_assets` in build.zig): the tests' alone.
const assets = @import("assets");
const codecs = @import("codecs.zig");
const report = @import("test_report.zig");
const dot3 = zm.dot3;
const PreparedTake = character_flow.PreparedTake;
const RootPlace = character_flow.RootPlace;

/// A CAPTURE AS AN IMAGINER HAS IT: 30 frames a second, prepared, its limbs read, and every frame's numbers,
/// normalised, [frame][number], each with the step that led to it.
const TestMotion = struct {
    prepared: PreparedTake,
    body: Body,
    statistics: PoseStatistics,
    frames: []f32,

    fn init(gpa: Allocator, capture: assets.Asset) !TestMotion {
        var data: codecs.bvh.Data = try codecs.bvh.parseOrLoadBaked(gpa, capture.bytes(), null);
        defer data.deinit();
        const centimetres_a_metre: f32 = 100;
        const read: motion_matching.TakeReading =
            try motion_matching.takeWithRoles(gpa, data, centimetres_a_metre, .y);
        var roled: motion_matching.RoledTake = switch (read) {
            .ready => |ready| ready,
            .missing, .not_in_chain => return error.NoRoles,
        };
        defer roled.deinit(gpa);
        var sampled: character_flow.Take = try character_flow.resampleTake(gpa, roled.take, 1.0 / 30.0);
        defer sampled.deinit(gpa);
        var prepared: PreparedTake = try character_flow.prepareTake(gpa, sampled, .{});
        errdefer prepared.deinit(gpa);
        const limbs: Limbs = try .ofRoles(prepared.skeleton, roled.roles);
        try character_flow.addLimbs(&prepared, gpa, limbs.ends());
        const all: character_flow.TakeRange = .{ .prepared = &prepared, .first = 0, .count = prepared.frame_count };
        var statistics: PoseStatistics = try .ofRanges(gpa, &.{all});
        errdefer statistics.deinit(gpa);
        const pose_width: usize = statistics.layout.width();
        const frames: []f32 = try gpa.alloc(f32, prepared.frame_count * pose_width);
        errdefer gpa.free(frames);
        const numbers: []f32 = try gpa.alloc(f32, pose_width);
        defer gpa.free(numbers);
        for (0..prepared.frame_count) |frame| {
            const of_frame: []f32 = frames[frame * pose_width ..][0..pose_width];
            character_flow.writePoseVector(prepared, frame, numbers);
            statistics.normalise(numbers, of_frame);
            if (frame > 0) {
                const before: RootPlace = placeOf(prepared, frame - 1);
                character_flow.writeRootStep(statistics, before, placeOf(prepared, frame), of_frame);
            }
        }
        const body: Body = try .init(gpa, statistics, prepared.skeleton.parents, limbs, frames);
        return .{ .prepared = prepared, .body = body, .statistics = statistics, .frames = frames };
    }

    fn deinit(motion: *TestMotion, gpa: Allocator) void {
        gpa.free(motion.frames);
        motion.statistics.deinit(gpa);
        motion.prepared.deinit(gpa);
        motion.* = undefined;
    }

    fn placeOf(prepared: PreparedTake, frame: usize) RootPlace {
        const at: usize = prepared.at(frame, 0);
        return .{ .position = prepared.local_positions[at], .rotation = prepared.local_rotations[at] };
    }

    /// The code of its chunks, 16 frames each.
    fn code(motion: TestMotion, gpa: Allocator) !MotionCode {
        return MotionCode.init(gpa, motion.statistics, motion.prepared.skeleton, motion.body.limbs, .{});
    }

    /// How much each number of a code varies over the take: the caller's to free.
    fn spreadsOf(motion: TestMotion, gpa: Allocator, code_of_chunks: MotionCode) ![]f32 {
        const spreads: []f32 = try gpa.alloc(f32, code_of_chunks.width());
        errdefer gpa.free(spreads);
        const numbers: []f32 = try gpa.alloc(f32, code_of_chunks.width());
        defer gpa.free(numbers);
        @memset(spreads, 0);
        var chunk_count: usize = 0;
        var first: usize = 0;
        while (first + code_of_chunks.chunk_frames < motion.prepared.frame_count) : (first += 13) {
            code_of_chunks.write(motion.statistics, motion.window(first, code_of_chunks.chunk_frames + 1), numbers);
            for (spreads, numbers) |*spread, number| {
                spread.* += number * number;
            }
            chunk_count += 1;
        }
        for (spreads) |*spread| {
            spread.* = @sqrt(spread.* / _f32(chunk_count));
        }
        return spreads;
    }

    /// A chunk's numbers put off, each by a share `off_by` of how much it varies, as a flow does; the feet's contacts
    /// and the sizes stay as they are.
    fn putOff(
        motion: TestMotion,
        code_of_chunks: MotionCode,
        spreads: []const f32,
        off_by: f32,
        random: Random,
        numbers: []f32,
    ) void {
        const row_count: usize = code_of_chunks.rows.len;
        const contacts: PoseRange = motion.statistics.layout.rangeOf(.contacts);
        for (numbers[0..row_count], code_of_chunks.rows, spreads[0..row_count]) |*number, row, spread| {
            const is_a_contact: bool = row.column >= contacts.first and row.column < contacts.first + contacts.count;
            if (!is_a_contact) {
                number.* += off_by * spread * random.floatNorm(f32);
            }
        }
    }

    /// `count` frames from `first`.
    fn window(motion: TestMotion, first: usize, count: usize) []const f32 {
        const pose_width: usize = motion.statistics.layout.width();
        return motion.frames[first * pose_width ..][0 .. count * pose_width];
    }
};

/// WHERE HIS JOINTS ARE over the frames a player has played, and where the take has them: both from the first frame's
/// simulation bone, [frame][bone].
const TestPlaces = struct {
    played: []Vec,
    in_the_take: []Vec,
    bone_count: usize,

    fn read(
        arena: Allocator,
        motion: TestMotion,
        player: *const Player,
        first: usize,
    ) !TestPlaces {
        const bone_count: usize = motion.prepared.skeleton.jointCount();
        const frame_count: usize = player.settings.played_frames + 1;
        const played: []Vec = try arena.alloc(Vec, frame_count * bone_count);
        const in_the_take: []Vec = try arena.alloc(Vec, frame_count * bone_count);
        const turns: []Quat = try arena.alloc(Quat, bone_count);
        const start: RootPlace = TestMotion.placeOf(motion.prepared, first);
        const into_the_start: Quat = conjugate(start.rotation);
        for (0..frame_count) |frame| {
            const at: usize = frame * bone_count;
            const parents: []const i32 = motion.prepared.skeleton.parents;
            const his_positions: []const Vec = player.local_positions[at..][0..bone_count];
            const his_turns: []const Quat = player.local_rotations[at..][0..bone_count];
            character_flow.forwardKinematics(parents, his_positions, his_turns, played[at..][0..bone_count], turns);
            const of_take: usize = motion.prepared.at(first + frame, 0);
            const take_positions: []const Vec = motion.prepared.local_positions[of_take..][0..bone_count];
            const take_turns: []const Quat = motion.prepared.local_rotations[of_take..][0..bone_count];
            const places: []Vec = in_the_take[at..][0..bone_count];
            character_flow.forwardKinematics(parents, take_positions, take_turns, places, turns);
            for (places) |*place| {
                place.* = rotate(into_the_start, place.* - start.position);
            }
        }
        return .{ .played = played, .in_the_take = in_the_take, .bone_count = bone_count };
    }

    /// The mean speed of the hands and the toes beside the hips over the frames, in metres a frame.
    fn liveliness(places: TestPlaces, of: []const Vec, ends: LimbEnds) f32 {
        const frame_count: usize = of.len / places.bone_count;
        var way: f32 = 0;
        for (1..frame_count) |frame| {
            const now: []const Vec = of[frame * places.bone_count ..][0..places.bone_count];
            const before: []const Vec = of[(frame - 1) * places.bone_count ..][0..places.bone_count];
            for (ends.toes ++ ends.hands) |end| {
                way += length3((now[end] - now[1]) - (before[end] - before[1]));
            }
        }
        return way / _f32(4 * (frame_count - 1));
    }

    /// How much their steps change from frame to frame, in metres a frame a frame: what trembles changes most.
    fn unevenness(places: TestPlaces, of: []const Vec, ends: LimbEnds) f32 {
        const frame_count: usize = of.len / places.bone_count;
        var change: f32 = 0;
        for (1..frame_count - 1) |frame| {
            for (ends.toes ++ ends.hands) |end| {
                const at: usize = frame * places.bone_count + end;
                change += length3(of[at + places.bone_count] - splat(2) * of[at] + of[at - places.bone_count]);
            }
        }
        return change / _f32(4 * (frame_count - 2));
    }
};

test "motion_code: a motion written in the code and read back is the motion" {
    // A walk, a run, a dance and a fall with its way up. A chunk from every eleventh frame, written and played: how far
    // his joints are from the take's, in the world, over the frames that are played; how fast his hands and feet go
    // beside his hips, of how fast the take's do; and how uneven they go.
    const gpa: Allocator = testing_allocator;
    const Trial = struct { name: []const u8, capture: assets.Asset };
    const trials = [_]Trial{
        .{ .name = "walk", .capture = assets.walk },
        .{ .name = "run", .capture = assets.run },
        .{ .name = "dance", .capture = assets.dance1 },
        .{ .name = "fall and get up", .capture = assets.fall_and_get_up },
    };
    var checks: report.Checks = .{};
    for (trials) |trial| {
        var motion: TestMotion = try .init(gpa, trial.capture);
        defer motion.deinit(gpa);
        var code: MotionCode = try motion.code(gpa);
        defer code.deinit();
        var player: Player = try .init(gpa, &code, &motion.statistics, motion.body, .{});
        defer player.deinit();
        const pose_width: usize = motion.statistics.layout.width();
        const numbers: []f32 = try gpa.alloc(f32, code.width());
        defer gpa.free(numbers);
        const played: []f32 = try gpa.alloc(f32, player.settings.played_frames * pose_width);
        defer gpa.free(played);
        var arena_state: ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const ends: LimbEnds = motion.body.limbs.ends();
        var off: f64 = 0;
        var farthest_off: f32 = 0;
        var led_off: f64 = 0;
        var toes_off: f64 = 0;
        var hands_off: f64 = 0;
        var speed: f64 = 0;
        var take_speed: f64 = 0;
        var unevenness: f64 = 0;
        var take_unevenness: f64 = 0;
        var chunk_count: usize = 0;
        var first: usize = 0;
        while (first + code.chunk_frames < motion.prepared.frame_count) : (first += 11) {
            _ = arena_state.reset(.retain_capacity);
            const window: []const f32 = motion.window(first, code.chunk_frames + 1);
            code.write(motion.statistics, window, numbers);
            player.play(window[0..pose_width], numbers, played);
            const places: TestPlaces = try .read(arena_state.allocator(), motion, &player, first);
            for (places.played, places.in_the_take) |his, takes| {
                const apart: f32 = length3(his - takes);
                off += apart;
                farthest_off = @max(farthest_off, apart);
            }
            const toes_go: usize = motion.statistics.layout.rangeOf(.toe_velocities).first;
            for (0..2) |side| {
                for (1..player.settings.played_frames + 1) |frame| {
                    const toe: usize = frame * places.bone_count + ends.toes[side];
                    const hand: usize = frame * places.bone_count + ends.hands[side];
                    toes_off += length3(places.played[toe] - places.in_the_take[toe]);
                    hands_off += length3(places.played[hand] - places.in_the_take[hand]);
                    // As whoever reads the frame: from where the toe was, the way its numbers say.
                    const facing_before: Quat = player.local_rotations[(frame - 1) * places.bone_count];
                    const of_frame: []f32 = played[(frame - 1) * pose_width ..][0..pose_width];
                    motion.statistics.denormalise(of_frame, of_frame);
                    const step: Vec = rotate(facing_before, loadVec(of_frame, toes_go + 3 * side));
                    motion.statistics.normalise(of_frame, of_frame);
                    const led_to: Vec = places.played[toe - places.bone_count] + step / splat(30);
                    led_off += length3(places.played[toe] - led_to);
                }
            }
            speed += places.liveliness(places.played, ends);
            take_speed += places.liveliness(places.in_the_take, ends);
            unevenness += places.unevenness(places.played, ends);
            take_unevenness += places.unevenness(places.in_the_take, ends);
            chunk_count += 1;
        }
        const played_count: f64 = @floatFromInt(chunk_count * player.settings.played_frames);
        const bone_count: f64 = @floatFromInt(motion.body.parents.len);
        const mean_off: f64 = off / (played_count * bone_count);
        const mean_led_off: f64 = led_off / (2 * played_count);
        report.print("\n  {s}: {d} chunks of {d} numbers; {d:.1} mm off, {d:.0} at most; toes {d:.1}, " ++
            "hands {d:.1} mm; speed {d:.3} of the take's {d:.2} m/s, unevenness {d:.3}\n", .{
            trial.name,
            chunk_count,
            code.width(),
            1000 * mean_off,
            1000 * farthest_off,
            1000 * toes_off / (2 * played_count),
            1000 * hands_off / (2 * played_count),
            speed / take_speed,
            take_speed * 30 / _f64(chunk_count),
            unevenness / take_unevenness,
        });
        checks.holds(mean_off < 0.006, "{s}: {d:.1} mm off\n", .{ trial.name, 1000 * mean_off });
        const keeps_its_speed: bool = @abs(speed / take_speed - 1) < 0.025;
        checks.holds(keeps_its_speed, "{s}: {d:.3} of its speed\n", .{ trial.name, speed / take_speed });
        checks.holds(mean_led_off < 0.0002, "{s}: {d:.2} mm from where its speed leads a toe\n", .{
            trial.name,
            1000 * mean_led_off,
        });
    }
    try checks.finish();
}

test "motion_code: a network's plain layer with its weights reads a code as it is played" {
    const gpa: Allocator = testing_allocator;
    var motion: TestMotion = try .init(gpa, assets.dance1);
    defer motion.deinit(gpa);
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const code: MotionCode = try motion.code(arena);
    const pose_width: usize = motion.statistics.layout.width();
    const code_width: usize = code.width();
    const output_width: usize = code.chunk_frames * pose_width;
    const window: []const f32 = motion.window(200, code.chunk_frames + 1);
    const numbers: []f32 = try arena.alloc(f32, code_width);
    code.write(motion.statistics, window, numbers);
    const decoder_weights: []f32 = try arena.alloc(f32, (pose_width + code_width) * output_width);
    const decoder_biases: []f32 = try arena.alloc(f32, output_width);
    code.writeDecoder(motion.statistics, decoder_weights, decoder_biases);
    const as_the_layer: Player.Settings = .{ .played_frames = code.chunk_frames - 1, .reaches = false };
    var player: Player = try .init(arena, &code, &motion.statistics, motion.body, as_the_layer);
    const played: []f32 = try arena.alloc(f32, as_the_layer.played_frames * pose_width);
    player.play(window[0..pose_width], numbers, played);
    var frames_off: f32 = 0;
    for (played, 0..) |number, output| {
        var sum: f32 = decoder_biases[output];
        for (window[0..pose_width], 0..) |input, at| {
            sum += input * decoder_weights[at * output_width + output];
        }
        for (numbers, pose_width..) |input, at| {
            sum += input * decoder_weights[at * output_width + output];
        }
        const column: usize = output % pose_width;
        const by_the_layer: f32 = window[column] + motion.statistics.spreads[column] * sum;
        const held: f32 = clamp(by_the_layer, motion.statistics.lowest[column], motion.statistics.highest[column]);
        frames_off = @max(frames_off, @abs(held - number));
    }
    report.print("\n  the frames' numbers {e:.1} of a scale apart\n", .{frames_off});
    try expect(frames_off < 1.0e-4);
}

test "motion_code: the mean of two ways to go on is slower than either, and is given its speed back" {
    // Two chunks of a dance, from anywhere in it, and their mean: what a flow draws that knows not which of the two.
    // 1. As it is it has under 0.8 of their speed. Brought to the size that is their mean size, over 0.9.
    // 2. A chunk that is only made smaller comes back as it was; one that is right is left alone.
    const gpa: Allocator = testing_allocator;
    var motion: TestMotion = try .init(gpa, assets.dance1);
    defer motion.deinit(gpa);
    var code: MotionCode = try motion.code(gpa);
    defer code.deinit();
    const width: usize = code.width();
    const all: []f32 = try gpa.alloc(f32, 3 * width);
    defer gpa.free(all);
    const one: []f32 = all[0..width];
    const other: []f32 = all[width..][0..width];
    const mean: []f32 = all[2 * width ..][0..width];
    var generator: Random.DefaultPrng = .init(1);
    const random: Random = generator.random();
    const seconds: f32 = motion.statistics.frame_seconds;
    const frames_to_begin_at: usize = motion.prepared.frame_count - code.chunk_frames;
    // What the rows of the sizes move together: of the two, of their mean, and of that given its speed back.
    var of_two: f32 = 0;
    var of_mean: f32 = 0;
    var of_given_back: f32 = 0;
    for (0..200) |_| {
        const first: usize = random.uintLessThan(usize, frames_to_begin_at);
        const second: usize = random.uintLessThan(usize, frames_to_begin_at);
        code.write(motion.statistics, motion.window(first, code.chunk_frames + 1), one);
        code.write(motion.statistics, motion.window(second, code.chunk_frames + 1), other);
        for (mean, one, other) |*number, first_number, second_number| {
            number.* = 0.5 * (first_number + second_number);
        }
        for (code.sizes) |size| {
            of_two += 0.5 * (MotionCode.sizeOf(one, size) + MotionCode.sizeOf(other, size));
            of_mean += MotionCode.sizeOf(mean, size);
        }
        giveBack(code, .{}, seconds, mean);
        for (code.sizes) |size| {
            of_given_back += MotionCode.sizeOf(mean, size);
        }
    }
    report.print("\n  the mean of two has {d:.2} of their speed, and given it back {d:.2}\n", .{
        of_mean / of_two,
        of_given_back / of_two,
    });
    try expect(of_mean / of_two < 0.8);
    try expect(of_given_back / of_two > 0.9 and of_given_back / of_two < 1.02);

    for ([_]f32{ 0.8, 1 }) |share| {
        @memcpy(other, one);
        for (other[0..code.rows.len]) |*number| {
            number.* *= share;
        }
        giveBack(code, .{}, seconds, other);
        for (other[0..code.rows.len], one[0..code.rows.len], code.rows) |number, whole, row| {
            const has_a_size: bool = row.size != Row.no_size;
            const expected: f32 = if (has_a_size) whole else share * whole;
            // The slowest parts, as good as still, are not brought back all the way.
            try expectApproxEqAbs(expected, number, 0.004 + 0.06 * @abs(expected));
        }
    }
}

test "motion_code: a toe that is down comes to stand on the floor, none goes under it, and who lies is left alone" {
    const stands_at: f32 = 0.03;
    const within: f32 = 0.011;
    // 1. A toe said to be down, 6 cm too high, or where it stands, or under the floor: after the frames that a chunk
    //    plays it stands, and has not moved over the floor. Lying, it is where it was.
    for ([_]f32{ 0.09, 0.03, -0.01 }) |height| {
        const was_at: Vec = vec(0.4, height, -0.2);
        const drawn_at: Vec = vec(0.42, height, -0.2);
        var standing: Vec = was_at;
        var lying: Vec = was_at;
        for (0..9) |_| {
            standing = nextToe(standing, drawn_at, splat(0), true, .{ .stands_at = stands_at, .counts = 1 });
            lying = nextToe(lying, drawn_at, splat(0), true, .{ .stands_at = stands_at, .counts = 0 });
        }
        try expectApproxEqAbs(stands_at, standing[1], within);
        try expect(standing[0] == was_at[0] and standing[2] == was_at[2]);
        try expectApproxEqAbs(@max(height, 0), lying[1], 1.0e-6);
    }
    // 2. One that is drawn down through the floor, a metre a second, stops on it.
    var falling: Vec = vec(0, 0.12, 0);
    for (0..9) |_| {
        const step: Vec = vec(0.02, -0.033, 0);
        falling = nextToe(falling, falling + step, step, false, .{ .stands_at = stands_at, .counts = 1 });
    }
    try expectApproxEqAbs(stands_at, falling[1], within);
    try expectApproxEqAbs(@as(f32, 0.18), falling[0], 1.0e-4);
    // 3. One that stands stays, though the pose is drawn 10 cm over it.
    const stands: Vec = vec(0.4, stands_at, -0.2);
    const drawn_over: Vec = stands + vec(0, 0.1, 0);
    const held: Vec = nextToe(stands, drawn_over, splat(0), true, .{ .stands_at = stands_at, .counts = 1 });
    try expect(@reduce(.And, held == stands));
    // 4. One that swings comes nearer to its pose over the floor, but goes as high as its own steps take it, though the
    //    pose has it 5 cm lower. Of one who lies the height comes nearer too.
    const swings: Vec = vec(0.4, 0.1, -0.2);
    const swing: Vec = vec(0.05, 0, 0);
    const drawn_lower: Vec = swings + swing + vec(0.04, -0.05, 0);
    const lifted: Vec = nextToe(swings, drawn_lower, swing, false, .{ .stands_at = stands_at, .counts = 1 });
    try expectApproxEqAbs(swings[1], lifted[1], 1.0e-6);
    try expect(lifted[0] > swings[0] + swing[0] + 0.01);
    const lowered: Vec = nextToe(swings, drawn_lower, swing, false, .{ .stands_at = stands_at, .counts = 0 });
    try expect(lowered[1] < swings[1] - 0.01);

    // 5. Where a body's toes stand is where they are in the first frame of a fall, in which he stands: also of one who
    //    lies on the floor ten times as long as he did.
    const gpa: Allocator = testing_allocator;
    var fall: TestMotion = try .init(gpa, assets.fall_and_get_up);
    defer fall.deinit(gpa);
    const layout: PoseLayout = fall.statistics.layout;
    const pose_width: usize = layout.width();
    const hips_height: usize = layout.rangeOf(.hips_position).first + 1;
    const toe_places: usize = layout.rangeOf(.toe_places).first;
    const numbers: []f32 = try gpa.alloc(f32, 2 * pose_width);
    defer gpa.free(numbers);
    const at_first: []f32 = numbers[0..pose_width];
    const now: []f32 = numbers[pose_width..];
    fall.statistics.denormalise(fall.window(0, 1), at_first);
    var frames: ArrayList(f32) = .empty;
    defer frames.deinit(gpa);
    try frames.appendSlice(gpa, fall.frames);
    var lowest_hips: f32 = 1;
    for (0..fall.prepared.frame_count) |frame| {
        fall.statistics.denormalise(fall.window(frame, 1), now);
        lowest_hips = @min(lowest_hips, now[hips_height]);
        const lies: bool = now[hips_height] < 0.3;
        if (lies) {
            for (0..9) |_| {
                try frames.appendSlice(gpa, fall.window(frame, 1));
            }
        }
    }
    try expect(frames.items.len > 3 * fall.frames.len);
    const mostly_lies: Body =
        try .init(gpa, fall.statistics, fall.body.parents, fall.body.limbs, frames.items);
    for ([_]Body{ fall.body, mostly_lies }) |body| {
        for (body.toes_stand_at, 0..) |toe_stands_at, side| {
            try expectApproxEqAbs(at_first[toe_places + 3 * side + 1], toe_stands_at, 0.01);
        }
    }
    try expect(fall.body.onHisFeet(fall.statistics, at_first[hips_height]) == 1);
    try expect(fall.body.onHisFeet(fall.statistics, lowest_hips) == 0);
}

test "motion_code: a chunk begins at the speed he had, and ends where it was drawn" {
    // Chunks of a dance and of a run, each number of their codes put off by a third of how much it varies, played as
    // they are and eased into. By the frame of the chunk, how much the hands and the toes change their speed in the
    // dance, and the hips in the run, in the world: at the first frame from the take's own last step.
    const gpa: Allocator = testing_allocator;
    const Trial = struct { name: []const u8, capture: assets.Asset, watches_the_ends: bool };
    const trials = [_]Trial{
        .{ .name = "a dance's hands and toes", .capture = assets.dance1, .watches_the_ends = true },
        .{ .name = "a run's hips", .capture = assets.run, .watches_the_ends = false },
    };
    var checks: report.Checks = .{};
    for (trials) |trial| {
        var motion: TestMotion = try .init(gpa, trial.capture);
        defer motion.deinit(gpa);
        var code: MotionCode = try motion.code(gpa);
        defer code.deinit();
        var plain: Player = try .init(gpa, &code, &motion.statistics, motion.body, .{ .taken_up = 0 });
        defer plain.deinit();
        var eased: Player = try .init(gpa, &code, &motion.statistics, motion.body, .{});
        defer eased.deinit();
        const pose_width: usize = motion.statistics.layout.width();
        const played_count: usize = eased.settings.played_frames;
        var arena_state: ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena: Allocator = arena_state.allocator();
        const numbers: []f32 = try arena.alloc(f32, code.width());
        const played: []f32 = try arena.alloc(f32, played_count * pose_width);
        const spreads: []const f32 = try motion.spreadsOf(arena, code);
        const ends: LimbEnds = motion.body.limbs.ends();
        const hands_and_toes: [4]usize = ends.toes ++ ends.hands;
        const watched: []const usize = if (trial.watches_the_ends) &hands_and_toes else &.{1};
        var generator: Random.DefaultPrng = .init(24);
        const random: Random = generator.random();
        var changes: [2][9]f64 = @splat(@splat(0));
        var apart_at_the_end: f64 = 0;
        var chunk_count: usize = 0;
        var first: usize = 1;
        while (first + code.chunk_frames < motion.prepared.frame_count) : (first += 11) {
            const window: []const f32 = motion.window(first, code.chunk_frames + 1);
            code.write(motion.statistics, window, numbers);
            motion.putOff(code, spreads, 0.33, random, numbers);
            var places: [2]TestPlaces = undefined;
            for ([_]*Player{ &plain, &eased }, &places) |player, *its_places| {
                player.play(window[0..pose_width], numbers, played);
                its_places.* = try .read(arena, motion, player, first);
            }
            const bone_count: usize = places[0].bone_count;
            const before: TestPlaces = try .read(arena, motion, &plain, first - 1);
            const start: Quat = TestMotion.placeOf(motion.prepared, first).rotation;
            const from_the_one_before: Quat =
                qmul(conjugate(start), TestMotion.placeOf(motion.prepared, first - 1).rotation);
            for (watched) |bone| {
                const last_step: Vec = before.in_the_take[bone_count + bone] - before.in_the_take[bone];
                for (&changes, places) |*its_changes, its_places| {
                    var step_before: Vec = rotate(from_the_one_before, last_step);
                    for (its_changes, 0..) |*change, frame| {
                        const at: usize = frame * bone_count + bone;
                        const step: Vec = its_places.played[at + bone_count] - its_places.played[at];
                        change.* += length3(step - step_before);
                        step_before = step;
                    }
                }
                const at_the_end: usize = played_count * bone_count + bone;
                apart_at_the_end += length3(places[1].played[at_the_end] - places[0].played[at_the_end]);
            }
            chunk_count += 1;
        }
        // In metres a second a second, 30 frames a second.
        const change_count: f64 = @floatFromInt(watched.len * chunk_count);
        report.print("\n  {s}, changes of speed by the chunk's frame, m/s2:", .{trial.name});
        for (&changes, [_][]const u8{ "as drawn", "eased" }) |*its_changes, name| {
            report.print("\n    {s:<9}", .{name});
            for (its_changes) |*change| {
                change.* *= 900 / change_count;
                report.print(" {d:.1}", .{change.*});
            }
        }
        const off_at_the_end: f64 = apart_at_the_end / change_count;
        report.print("\n    {d:.1} mm apart at the end, {d} chunks\n", .{ 1000 * off_at_the_end, chunk_count });
        // As drawn, the first frame is the worst of all. Eased, it is not, and no other becomes as bad.
        const worst_as_drawn: f64 = std.mem.max(f64, &changes[0]);
        const worst_eased: f64 = std.mem.max(f64, &changes[1]);
        checks.holds(worst_as_drawn == changes[0][0], "{s}: its first frame is not the worst\n", .{trial.name});
        const begins_as_he_went: bool = changes[1][0] < 0.7 * worst_as_drawn and worst_eased < 0.95 * worst_as_drawn;
        checks.holds(begins_as_he_went, "{s}: {d:.1} m/s2 at first and {d:.1} at worst, as drawn {d:.1}\n", .{
            trial.name,
            changes[1][0],
            worst_eased,
            worst_as_drawn,
        });
        checks.holds(off_at_the_end < 0.003, "{s}: {d:.1} mm off at the end\n", .{ trial.name, 1000 * off_at_the_end });
    }
    try checks.finish();
}

test "motion_code: a foot said to be down stays, and no knee nor elbow turns over, however badly he is drawn" {
    // Chunks of a run, each number of their codes put off by a share of how much it varies: a tenth, as a fair flow
    // does, and a fifth, as a poor one. The feet's contacts are said well. Read back:
    // 1. A toe that is down does not move over the floor, but for a body that has left it more than a hand's breadth
    //    behind; and none is under the floor.
    // 2. A knee bends forwards, and an elbow to the side it was drawn bent to.
    const gpa: Allocator = testing_allocator;
    var motion: TestMotion = try .init(gpa, assets.run);
    defer motion.deinit(gpa);
    var code: MotionCode = try motion.code(gpa);
    defer code.deinit();
    const layout: PoseLayout = motion.statistics.layout;
    const pose_width: usize = layout.width();
    const width: usize = code.width();
    var reaching: Player = try .init(gpa, &code, &motion.statistics, motion.body, .{ .energy = null });
    defer reaching.deinit();
    // The same with nothing reached for: how his elbows were drawn.
    var drawn: Player = try .init(gpa, &code, &motion.statistics, motion.body, .{ .reaches = false });
    defer drawn.deinit();
    const played_count: usize = reaching.settings.played_frames;
    const played: []f32 = try gpa.alloc(f32, played_count * pose_width);
    defer gpa.free(played);
    const numbers: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(numbers);

    const spreads: []f32 = try motion.spreadsOf(gpa, code);
    defer gpa.free(spreads);

    var generator: Random.DefaultPrng = .init(2);
    const random: Random = generator.random();
    const contacts: usize = layout.rangeOf(.contacts).first;
    const rotations: usize = layout.rangeOf(.rotations).first;
    // Bent by more than 12 degrees: straighter than that, a limb has no side.
    const bent: f32 = 0.2;
    for ([_]f32{ 0.1, 0.2 }) |off_by| {
        var down: usize = 0;
        var moved_while_down: usize = 0;
        var lowest: f32 = 1;
        var knees: usize = 0;
        var elbows: usize = 0;
        var knees_over: usize = 0;
        var elbows_over: usize = 0;
        var first: usize = 0;
        while (first + code.chunk_frames < motion.prepared.frame_count) : (first += 7) {
            const window: []const f32 = motion.window(first, code.chunk_frames + 1);
            code.write(motion.statistics, window, numbers);
            motion.putOff(code, spreads, off_by, random, numbers);
            drawn.play(window[0..pose_width], numbers, played);
            reaching.play(window[0..pose_width], numbers, played);
            for (1..played_count + 1) |frame| {
                const of_frame: []const f32 = reaching.frameOf(frame);
                for (reaching.toes[frame], reaching.toes[frame - 1], 0..) |toe, toe_before, side| {
                    const is_down: bool = of_frame[contacts + side] == 1;
                    if (is_down) {
                        const moved: Vec = toe - toe_before;
                        down += 1;
                        moved_while_down += @intFromBool(length3(vec(moved[0], 0, moved[2])) > 0.002);
                    }
                    lowest = @min(lowest, toe[1] - motion.body.toes_stand_at[side]);
                }
                const at: usize = frame * layout.bone_count;
                const positions: []const Vec = reaching.local_positions[at..][0..layout.bone_count];
                const turns: []const Quat = reaching.local_rotations[at..][0..layout.bone_count];
                // Each in the frame of the bone above the joint.
                for (motion.body.limbs.legs) |leg| {
                    const thigh: Vec = normalize3(positions[leg.shin]);
                    const shin: Vec = rotate(turns[leg.shin], normalize3(positions[leg.foot]));
                    const bend: Vec = cross(shin, thigh);
                    if (length3(bend) > bent) {
                        knees += 1;
                        knees_over += @intFromBool(dot3(bend, leg.knee_axis) < 0);
                    }
                }
                for (motion.body.limbs.arms) |arm| {
                    const upper: Vec = normalize3(positions[arm.lower]);
                    const hand: Vec = normalize3(positions[arm.hand]);
                    const axes: [6]f32 = drawn.frameOf(frame)[rotations + 6 * (arm.lower - 1) ..][0..6].*;
                    const bend: Vec = cross(upper, rotate(turns[arm.lower], hand));
                    const bend_as_drawn: Vec = cross(upper, rotate(fromTwoAxis(axes), hand));
                    const is_bent: bool = @min(length3(bend), length3(bend_as_drawn)) > bent;
                    if (is_bent) {
                        elbows += 1;
                        elbows_over += @intFromBool(dot3(bend, bend_as_drawn) < 0);
                    }
                }
            }
        }
        report.print("\n  off by {d:.1}: a toe down {d} times, moved {d}, the lowest {d:.1} cm from where it " ++
            "stands; {d} bent knees, {d} over; {d} elbows, {d}\n", .{
            off_by,
            down,
            moved_while_down,
            100 * lowest,
            knees,
            knees_over,
            elbows,
            elbows_over,
        });
        try expect(down > 400 and knees > 400 and elbows > 400);
        try expect(knees_over == 0 and elbows_over == 0);
        try expect(lowest > -0.0101);
        const is_fair: bool = off_by < 0.15;
        if (is_fair) {
            try expect(moved_while_down * 30 < down);
        }
    }
}
