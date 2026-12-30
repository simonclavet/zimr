//! MOTION MATCHING, NATIVE TO ZIMR: Simon's flomo (`C:\dev\tests202601\Flomo`, C++ and raylib) ported by
//! `src/notes/motion_matching_plan.md` - its database of feature rows and pose segments, its search, its controller
//! of blended cursors and lookahead dragging, its virtual toes and its leg IK - checked, stage by stage, against the
//! numbers flomo itself computes (the plan's D10).
//!
//! What is here so far:
//!   * MM0: `FlomoDump`, the reader of the files flomo's `-dumpmm` mode writes, and the tests that read the two
//!     fixtures in `src/tests/fixtures/motion_matching/` (its README says how each was made).
//!   * MM1: `gaussianSmooth`, flomo's smoothing of the anchor's velocity and acceleration, and `solveLegIk`, its leg
//!     IK, with three changes from flomo's, which `kneePlaneNormal`, `idealKneePosition` and `solveLegIk` explain.
//!   * MM2: a capture read as a character (`takeWithRoles`), its anchor, its feature rows and its segment rows
//!     (`prepareTake`), and the `Database` of prepared takes; `readDrop`, which does it all for a dropped file.
//!   * MM3: the search, by brute force and by the ball tree (`SearchTable.search`).
//!   * MM4: the `Controller`: the stick's input in, a pose out, step by step.
//!   * MM5: its feet: virtual toes that move no faster than the takes' own, and the legs that reach for them.
//!   * What `src/notes/motion_matching_better_plan.md` adds: tables of takes, stretches played as captured, a foot that
//!     steps, a start from any body, a character steered to what it is asked, and the captures' mirror images.
//!
//! COORDINATES are a capture's own: y up, metres. Rotations are zimrmath's quaternions. flomo's `Rot6d` - the first
//! two columns of a rotation's matrix, the turned x axis and then the turned y axis - is `zm.twoAxis`, number for
//! number.

const std = @import("std");
const Io = std.Io;
const zm = @import("zm");
const normalize4 = zm.normalize4;
const character_flow = @import("character_flow.zig");
const codecs = @import("codecs.zig");
const zn = @import("zn");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const eql = std.mem.eql;
const readInt = std.mem.readInt;
const findScalar = std.mem.findScalar;
const indexOf = std.mem.indexOf;
const allocPrint = std.fmt.allocPrint;
const splitScalar = std.mem.splitScalar;
const SplitIterator = std.mem.SplitIterator;
const sortSlice = std.mem.sort;
const asc = std.sort.asc;
const testing_allocator = std.testing.allocator;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectEqualStrings = std.testing.expectEqualStrings;
const expectError = std.testing.expectError;
const Writer = Io.Writer;
const asBytes = std.mem.asBytes;
const sliceAsBytes = std.mem.sliceAsBytes;
const enumFromInt = std.enums.fromInt;
const isError = std.meta.isError;
const copyForwards = std.mem.copyForwards;
const native_endian = @import("builtin").cpu.arch.endian();
const optimize_mode = @import("builtin").mode;
const EnumArray = std.EnumArray;
const enumValues = std.enums.values;

const Vec = zm.Vec;
const Quat = zm.Quat;
const vec = zm.vec;
const splat = zm.splat;
const qmul = zm.qmul;
const rotate = zm.rotate;
const conjugate = zm.conjugate;
const normalize3 = zm.normalize3;
const safeNormalize3 = zm.safeNormalize3;
const normalizeQuat = zm.normalizeQuat;
const length3 = zm.length3;
const dot3 = zm.dot3;
const cross = zm.cross;
const quatFromTo = zm.quatFromTo;
const quatFromNormAxisAngle = zm.quatFromNormAxisAngle;
const acosRad = zm.acosRad;
const angleBetween = zm.angleBetween;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const sign = zm.sign;
const isFinite = zm.isFinite;
const assertf = zm.assertf;
const panicf = zm.panicf;
const _usize = zm._usize;
const quat_identity = zm.quat_identity;
const quat2Vel = zm.quat2Vel;
const rotateQuatByAngularVel = zm.rotateQuatByAngularVel;
const Pose = zm.Pose;
const _f32 = zm._f32;
const floatMax = zm.floatMax;
const exp = zm.exp;
const sinRad = zm.sinRad;
const cosRad = zm.cosRad;
const atan2Rad = zm.atan2Rad;
const radFromDeg = zm.radFromDeg;
const degFromRad = zm.degFromRad;
const yawOfDirectionYUpRad = zm.yawOfDirectionYUpRad;
const lerpAngleRad = zm.lerpAngleRad;
const wrapAngleRad = zm.wrapAngleRad;
const twoAxis = zm.twoAxis;
const fromTwoAxis = zm.fromTwoAxis;
const DoubleSpring = zm.DoubleSpring;
const lerp = zm.lerp;
const smoothStep = zm.smoothStep;
const slerp = zm.slerp;
const smootherStep01 = zm.smootherStep01;
const pi = zm.pi;
const quatFromYawYUp = zm.quatFromYawYUp;
const rotateAboutYUp = zm.rotateAboutYUp;
const signedAngleAboutYUpRad = zm.signedAngleAboutYUpRad;
const sqrt = zm.sqrt;
const _f64 = zm._f64;
const _u32 = zm._u32;
const _i32 = zm._i32;
const maxInt = zm.maxInt;

// ------------------------------------------------------------------------------------------------------------------
// FLOMO's OWN NUMBERS
// ------------------------------------------------------------------------------------------------------------------

/// FLOMO's OWN NUMBERS FOR ONE TAKE: what `flomo.exe -dumpmm <take.bvh> <out.mmdump>` wrote (`flomo.cpp`,
/// `DumpMotionMatchingGolden`) after building its motion database from that one take exactly as its window builds it -
/// `CharacterDataLoadFromFile`, `flomo_config.json`, `AnimDatabaseRebuild`. It holds the anchor's tracks over the
/// whole take, the poses at sampled frames, the features raw and normalised, and the answers of flomo's brute-force
/// search to 100 queries. Read in place, by section name: nothing is copied.
///
/// The file is "FLOMOMM1" and a u32 version (1), then sections to its end, each a 48-byte name padded with zeros, a
/// u32 kind (0 f32, 1 i32, 2 text), u32 rows and u32 cols, then rows x cols values - all little endian. The values are
/// not aligned (a text section can have any length), so each one is read on its own.
pub const FlomoDump = struct {
    bytes: []const u8,

    /// What a section holds.
    pub const Kind = enum(u32) { float = 0, integer = 1, text = 2 };

    /// One section: its kind, its shape and its values' bytes, in place.
    pub const Section = struct {
        kind: Kind,
        rows: usize,
        cols: usize,
        values: []const u8,
    };

    /// A float section as a row-major table.
    pub const FloatTable = struct {
        rows: usize,
        cols: usize,
        values: []const u8,

        /// The value at row `row`, column `col`.
        pub fn at(table: FloatTable, row: usize, col: usize) f32 {
            const index: usize = row * table.cols + col;
            const bits: u32 = readInt(u32, table.values[index * 4 ..][0..4], .little);
            return @bitCast(bits);
        }
    };

    /// An integer section as a row-major table.
    pub const IntTable = struct {
        rows: usize,
        cols: usize,
        values: []const u8,

        /// The value at row `row`, column `col`.
        pub fn at(table: IntTable, row: usize, col: usize) i32 {
            const index: usize = row * table.cols + col;
            return readInt(i32, table.values[index * 4 ..][0..4], .little);
        }
    };

    pub const Error = error{
        NotAFlomoDump,
        UnknownVersion,
        TruncatedSection,
        UnknownKind,
        MissingSection,
        WrongKind,
        WrongShape,
        NoSuchLine,
    };

    const magic: []const u8 = "FLOMOMM1";
    const supported_version: u32 = 1;
    const name_size: usize = 48;
    const section_header_size: usize = name_size + 3 * 4;
    const file_header_size: usize = magic.len + 4;

    /// The dump in `bytes`, its magic and version checked.
    pub fn init(bytes: []const u8) Error!FlomoDump {
        const long_enough: bool = bytes.len >= file_header_size;
        if (!long_enough or !eql(u8, bytes[0..magic.len], magic)) {
            return error.NotAFlomoDump;
        }
        const version: u32 = readInt(u32, bytes[magic.len..][0..4], .little);
        if (version != supported_version) {
            return error.UnknownVersion;
        }
        return .{ .bytes = bytes };
    }

    /// The section named `name`: the sections are walked from the first, each one's length known from its header.
    pub fn section(dump: FlomoDump, name: []const u8) Error!Section {
        var offset: usize = file_header_size;
        while (offset < dump.bytes.len) {
            if (offset + section_header_size > dump.bytes.len) {
                return error.TruncatedSection;
            }
            const padded_name: []const u8 = dump.bytes[offset..][0..name_size];
            const name_length: usize = findScalar(u8, padded_name, 0) orelse name_size;
            const kind_number: u32 = readInt(u32, dump.bytes[offset + name_size ..][0..4], .little);
            const rows: usize = readInt(u32, dump.bytes[offset + name_size + 4 ..][0..4], .little);
            const cols: usize = readInt(u32, dump.bytes[offset + name_size + 8 ..][0..4], .little);
            const kind: Kind = switch (kind_number) {
                0 => .float,
                1 => .integer,
                2 => .text,
                else => return error.UnknownKind,
            };
            const value_size: usize = if (kind == .text) 1 else 4;
            const values_start: usize = offset + section_header_size;
            const values_length: usize = rows * cols * value_size;
            if (values_start + values_length > dump.bytes.len) {
                return error.TruncatedSection;
            }
            if (eql(u8, padded_name[0..name_length], name)) {
                return .{
                    .kind = kind,
                    .rows = rows,
                    .cols = cols,
                    .values = dump.bytes[values_start..][0..values_length],
                };
            }
            offset = values_start + values_length;
        }
        return error.MissingSection;
    }

    /// The float section named `name`.
    pub fn floats(dump: FlomoDump, name: []const u8) Error!FloatTable {
        const found: Section = try dump.section(name);
        if (found.kind != .float) {
            return error.WrongKind;
        }
        return .{ .rows = found.rows, .cols = found.cols, .values = found.values };
    }

    /// The float section named `name`, which must be `rows` x `cols`.
    pub fn floatsShaped(
        dump: FlomoDump,
        name: []const u8,
        rows: usize,
        cols: usize,
    ) Error!FloatTable {
        const table: FloatTable = try dump.floats(name);
        if (table.rows != rows or table.cols != cols) {
            return error.WrongShape;
        }
        return table;
    }

    /// The integer section named `name`.
    pub fn ints(dump: FlomoDump, name: []const u8) Error!IntTable {
        const found: Section = try dump.section(name);
        if (found.kind != .integer) {
            return error.WrongKind;
        }
        return .{ .rows = found.rows, .cols = found.cols, .values = found.values };
    }

    /// The one integer of the 1 x 1 section named `name`.
    pub fn integer(dump: FlomoDump, name: []const u8) Error!i32 {
        const table: IntTable = try dump.ints(name);
        if (table.rows != 1 or table.cols != 1) {
            return error.WrongShape;
        }
        return table.at(0, 0);
    }

    /// The one number of the 1 x 1 section named `name`.
    pub fn number(dump: FlomoDump, name: []const u8) Error!f32 {
        const table: FloatTable = try dump.floatsShaped(name, 1, 1);
        return table.at(0, 0);
    }

    /// The text of the section named `name`.
    pub fn text(dump: FlomoDump, name: []const u8) Error![]const u8 {
        const found: Section = try dump.section(name);
        if (found.kind != .text) {
            return error.WrongKind;
        }
        return found.values;
    }
};

/// Line `index` of a text that holds one name a line - a dump's joint names or feature names.
pub fn lineAt(lines: []const u8, index: usize) FlomoDump.Error![]const u8 {
    var line_iterator: SplitIterator(u8, .scalar) = splitScalar(u8, lines, '\n');
    var line_index: usize = 0;
    while (line_iterator.next()) |line| : (line_index += 1) {
        if (line_index == index) {
            return line;
        }
    }
    return error.NoSuchLine;
}

// ------------------------------------------------------------------------------------------------------------------
// SMOOTHING (flomo's Gaussian over a take, anim_database.h :1950 and :2044)
// ------------------------------------------------------------------------------------------------------------------

/// FLOMO's GAUSSIAN SMOOTHING of a signal one value a frame: each frame's value the weighted mean of its neighbours
/// within half of `window_seconds` either side, weighted by a Gaussian of their distance in time whose sigma is a
/// quarter of the window - so the window spans about two sigmas each side. Near the take's ends the frames that are
/// not there are left out and the weights renormalised, so an end is not pulled toward zero. flomo smooths the
/// anchor's velocity over 0.2 s and its acceleration over 0.4 s this way.
pub fn gaussianSmooth(
    values: []const Vec,
    frame_seconds: f32,
    window_seconds: f32,
    out_smoothed: []Vec,
) void {
    const sigma: f32 = window_seconds / 4;
    const reach_frames: usize = @ceil(window_seconds / (2 * frame_seconds));
    const frame_count: usize = values.len;
    for (out_smoothed, 0..) |*smoothed, frame| {
        const first: usize = frame -| reach_frames;
        const last: usize = @min(frame + reach_frames, frame_count - 1);
        var weighted_sum: Vec = splat(0);
        var weight_sum: f32 = 0;
        for (first..last + 1) |neighbour| {
            const frames_away: f32 = _f32(neighbour) - _f32(frame);
            const seconds_away: f32 = frames_away * frame_seconds;
            const weight: f32 = exp(-(seconds_away * seconds_away) / (2 * sigma * sigma));
            weighted_sum += values[neighbour] * splat(weight);
            weight_sum += weight;
        }
        const has_weight: bool = weight_sum > 1.0e-8;
        smoothed.* = if (has_weight) weighted_sum / splat(weight_sum) else values[frame];
    }
}

// ------------------------------------------------------------------------------------------------------------------
// THE LEG IK (flomo's leg_ik.h, the plan's 2.5)
// ------------------------------------------------------------------------------------------------------------------

/// A LEG's JOINTS in a skeleton: the hips the thigh hangs from, then the thigh, the shin, the foot and the toe, each
/// the next one's parent.
pub const LegJoints = struct {
    hips: usize,
    thigh: usize,
    shin: usize,
    foot: usize,
    toe: usize,
    /// THE AXIS THE KNEE BENDS ABOUT, IN THE THIGH's OWN FRAME, read from the take's poses (`readKneeAxes`; F33): the
    /// normal of the plane thigh and shin lie in, on the side that makes a turn about it carry the thigh ahead of the
    /// line to the ankle - the body's right. About -x on Geno.
    knee_axis: Vec = vec(-1, 0, 0),
};

/// ONE POSE OF A SKELETON, joint by joint, every parent before its children: the local transforms the leg IK reads
/// and turns, and the global ones it reads and refreshes.
pub const SkeletonPose = struct {
    parents: []const i32,
    local_positions: []const Vec,
    local_rotations: []Quat,
    global_positions: []Vec,
    global_rotations: []Quat,
};

/// WHAT THE LEG IK DID with the line from the thigh joint to the ankle: the reach its clamp allowed it at most, the
/// reach it gave, how far that leaves the toe from its target, and by how much the heel was lifted about the toe, in
/// radians.
pub const LegIkReach = struct {
    allowed: f32,
    given: f32,
    short_by: f32,
    heel_lift: f32 = 0,
};

/// THE SHORTEST TURN CARRYING DIRECTION `from` ONTO DIRECTION `to` (`zm.quatFromTo`), with the one case it has no
/// axis for made safe: two directions opposite, or as near as 1e-5 of it, turn by half a turn about an axis
/// perpendicular to `from`. flomo's `QuaternionFromVector3ToVector3` has the same hole (the plan's 2.5).
fn shortestTurn(from: Vec, to: Vec) Quat {
    const from_unit: Vec = normalize3(from);
    const to_unit: Vec = normalize3(to);
    const nearly_opposite: bool = dot3(from_unit, to_unit) < -0.99999;
    if (nearly_opposite) {
        const helper: Vec = if (@abs(from_unit[0]) < 0.9) vec(1, 0, 0) else vec(0, 1, 0);
        const axis: Vec = normalize3(cross(from_unit, helper));
        const half_turn: Quat = .{ axis[0], axis[1], axis[2], 0 };
        return half_turn;
    }
    return quatFromTo(from_unit, to_unit);
}

/// flomo's `AlignBone`: `rotation` turned, from the left, by the shortest turn carrying `current_direction` onto
/// `wanted_direction` - so the bone keeps its twist about itself. Left as it is when either direction is shorter
/// than a centimetre.
fn alignBone(rotation: Quat, current_direction: Vec, wanted_direction: Vec) Quat {
    const smallest_squared_length: f32 = 0.0001;
    const too_short: bool = dot3(current_direction, current_direction) < smallest_squared_length or
        dot3(wanted_direction, wanted_direction) < smallest_squared_length;
    if (too_short) {
        return rotation;
    }
    return qmul(shortestTurn(current_direction, wanted_direction), rotation);
}

/// flomo's `SoftClampDistance`, linear as flomo has it (its sine ease is commented out there): `distance` as it is up
/// to `soft_start`, [soft_start, max_input] mapped onto [soft_start, limit], and `limit` from `max_input` on.
fn softClampDistance(distance: f32, soft_start: f32, limit: f32, max_input: f32) f32 {
    if (distance <= soft_start) {
        return distance;
    }
    if (distance >= max_input) {
        return limit;
    }
    const share: f32 = (distance - soft_start) / (max_input - soft_start);
    return soft_start + (limit - soft_start) * share;
}

/// The unit direction of `direction`, and its length.
const DirectionAndLength = struct {
    direction: Vec,
    length: f32,
};

fn directionAndLength(direction: Vec) DirectionAndLength {
    const direction_length: f32 = length3(direction);
    const has_a_direction: bool = direction_length > 0;
    const unit: Vec = if (has_a_direction) direction / splat(direction_length) else vec(0, 0, 0);
    return .{ .direction = unit, .length = direction_length };
}

/// Some unit direction perpendicular to the unit direction `direction`: across it from whichever of x and y it leans
/// on less (flomo's last resort, for a knee's plane that does not hold the line to the ankle).
fn anyPerpendicular(direction: Vec) Vec {
    const helper: Vec = if (@abs(direction[0]) < @abs(direction[1])) vec(1, 0, 0) else vec(0, 1, 0);
    return normalize3(cross(direction, helper));
}

/// THE PLANE A KNEE BENDS IN, by its normal: the leg's own, through thigh and shin as the pose has them, where the knee
/// is bent; and THE KNEE's (`knee_axis`: `LegJoints.knee_axis` as the pose's thigh holds it) where the leg is too near
/// straight, or folded, to have one. A knee is a hinge: the two planes are one but for the few degrees a captured knee
/// gives, so that going over from one to the other as a leg straightens turns nothing round. A knee bent backward is
/// put right by it. One bent PAST ITS FOLD, as what is left of a body's own pose can add up to (`ClosingGap`), keeps
/// the side it is on: the leg that bends the right way to the same ankle is nearly half a turn away.
///
/// NOT FLOMO's (F33), which goes over to the plane of the reach and the foot's forward. A foot that points back along
/// its leg - a body lying down, a toe pointed - has that plane AGAINST the knee's: the mix of the two passes through no
/// plane at all, and the knee went to the other side of its leg in a single frame, at up to 67 rad/s on Geno.
fn kneePlaneNormal(hip_to_knee: Vec, knee_to_ankle: Vec, knee_axis: Vec) Vec {
    const own_plane: DirectionAndLength = directionAndLength(-cross(hip_to_knee, knee_to_ankle));
    const is_bent_past_a_right_angle: bool = dot3(hip_to_knee, knee_to_ankle) < 0;
    const is_past_its_fold: bool = is_bent_past_a_right_angle and dot3(own_plane.direction, knee_axis) < 0;
    const axis: Vec = if (is_past_its_fold) -knee_axis else knee_axis;
    const bones_multiplied: f32 = length3(hip_to_knee) * length3(knee_to_ankle);
    const sine_of_the_bend: f32 = own_plane.length / @max(bones_multiplied, 1.0e-12);
    // the leg's own plane alone from about 20 degrees of bend, and up to as near the fold
    const sine_with_a_plane: f32 = 0.35;
    const share_by_the_bend: f32 = clamp01(sine_of_the_bend / sine_with_a_plane);
    // and within 60 degrees of the knee's, no captured knee being near that: less beyond, none against it
    const share_by_the_side: f32 = clamp01(2 * dot3(own_plane.direction, axis));
    return normalize3(lerp(axis, own_plane.direction, share_by_the_bend * share_by_the_side));
}

/// THE KNEE WHERE IT SHOULD BE (flomo's `CalculateIdealKneePos`), from the thigh joint, in the hips' frame: the
/// thigh's length along the line to the ankle's target, turned off that line by the law of cosines' angle at the hip
/// - cos a = (thigh^2 + reach^2 - shin^2) / (2 thigh reach) - about the normal of the plane the knee bends in
/// (`kneePlaneNormal`).
fn idealKneePosition(
    hip_to_target: Vec,
    hip_to_knee: Vec,
    knee_to_ankle: Vec,
    knee_axis: Vec,
    thigh_length: f32,
    shin_length: f32,
) Vec {
    const reach: DirectionAndLength = directionAndLength(hip_to_target);
    const target_at_the_hip: bool = reach.length < 1.0e-6;
    if (target_at_the_hip) {
        return hip_to_knee;
    }
    const cos_angle_at_hip: f32 = (thigh_length * thigh_length + reach.length * reach.length -
        shin_length * shin_length) / (2 * thigh_length * reach.length);
    const angle_at_hip: f32 = acosRad(clamp(cos_angle_at_hip, -1, 1));
    // ANOTHER CHANGE FROM FLOMO's: the turn is about the plane's normal made perpendicular to the reach, so that the
    // thigh leaves the reach line at the law of cosines' angle exactly and the shin ends on the ankle's target. The
    // plane holds the leg as it is, not the line to a new target: turning about its normal as it is, as flomo does,
    // turns the thigh off the line by less than that angle, and the ankle falls short - by 0.35 mm on Geno's aiming
    // cut (frame 180, the toe moved 3 cm), and past the tests' 0.1 mm on the hand-made leg.
    const plane_normal: Vec = kneePlaneNormal(hip_to_knee, knee_to_ankle, knee_axis);
    const normal_across_the_reach: DirectionAndLength =
        directionAndLength(plane_normal - reach.direction * splat(dot3(plane_normal, reach.direction)));
    const plane_holds_the_reach: bool = normal_across_the_reach.length > 0.0001;
    const bend_axis: Vec = if (plane_holds_the_reach)
        normal_across_the_reach.direction
    else
        anyPerpendicular(reach.direction);
    const turn_off_the_line: Quat = quatFromNormAxisAngle(bend_axis, angle_at_hip);
    return rotate(turn_off_the_line, reach.direction) * splat(thigh_length);
}

/// HOW FAR A POSE MAY BEND A KNEE before its leg begins to go over from the leg IK to the pose, and by where it has.
/// Geno's walk, run and fall bend one by 151 degrees at most.
const reaches_to_degrees: f32 = 145;
const folded_from_degrees: f32 = 163;

/// HOW FAR A LEG MAY GO to reach its toe's place (`solveLegIkWithin`).
const LegStretch = struct {
    /// The share of the slack left to a straight leg that it may use: flomo's.
    slack_share: f32 = 0.5,
    /// A foot that pushes the body goes over onto its toe before its leg is too short, as at the end of every step.
    rolls_over_its_toe: bool = false,
    /// How far its heel is lifted about the toe whatever the leg needs, in radians: what is left of a roll.
    least_heel_lift: f32 = 0,
};

/// BY HOW MUCH THE HEEL HAS TO GO UP ABOUT THE TOE, in radians, for the ankle to be within `reach` of the thigh joint:
/// `to_ankle` and `to_thigh` lead there from the toe, and `pitch_axis`, level and across the foot, is what it turns
/// about.
fn heelLiftToReach(to_ankle: Vec, to_thigh: Vec, pitch_axis: Vec, reach: f32) f32 {
    const aside: f32 = dot3(to_thigh - to_ankle, pitch_axis);
    const ankle: Vec = to_ankle - pitch_axis * splat(dot3(to_ankle, pitch_axis));
    const thigh: Vec = to_thigh - pitch_axis * splat(dot3(to_thigh, pitch_axis));
    const foot_length: f32 = length3(ankle);
    const thigh_distance: f32 = length3(thigh);
    const angle_between: f32 = atan2Rad(dot3(cross(ankle, thigh), pitch_axis), dot3(ankle, thigh));
    const thigh_is_behind: bool = angle_between <= 0;
    if (thigh_is_behind) {
        return 0;
    }
    // the law of cosines, for the angle that the foot may keep from the line to the thigh joint
    const reach_in_the_plane: f32 = sqrt(@max(reach * reach - aside * aside, 0));
    const cos_angle_kept: f32 = (thigh_distance * thigh_distance + foot_length * foot_length -
        reach_in_the_plane * reach_in_the_plane) / @max(2 * foot_length * thigh_distance, 1.0e-6);
    return @max(angle_between - acosRad(clamp(cos_angle_kept, -1, 1)), 0);
}

/// `solveLegIk` for a leg that may go as far as `stretch` says.
fn solveLegIkWithin(
    pose: SkeletonPose,
    leg: LegJoints,
    toe_target: Vec,
    stretch: LegStretch,
) LegIkReach {
    const is_one_chain: bool = pose.parents[leg.thigh] == leg.hips and pose.parents[leg.shin] == leg.thigh and
        pose.parents[leg.foot] == leg.shin and pose.parents[leg.toe] == leg.foot;
    assertf(is_one_chain, @src(), "solveLegIk: joints {d} {d} {d} {d} {d} are not one chain", .{
        leg.hips,
        leg.thigh,
        leg.shin,
        leg.foot,
        leg.toe,
    });
    const hips_position: Vec = pose.global_positions[leg.hips];
    const hips_rotation: Quat = pose.global_rotations[leg.hips];
    const into_hips_frame: Quat = conjugate(hips_rotation);
    // each joint's offset from its parent: the thigh joint's from the hips, the knee's, the ankle's, the toe's
    const thigh_offset: Vec = pose.local_positions[leg.thigh];
    const knee_offset: Vec = pose.local_positions[leg.shin];
    const ankle_offset: Vec = pose.local_positions[leg.foot];
    const toe_offset: Vec = pose.local_positions[leg.toe];
    const thigh_length: f32 = length3(knee_offset);
    const shin_length: f32 = length3(ankle_offset);
    var thigh_rotation: Quat = pose.local_rotations[leg.thigh];
    var shin_rotation: Quat = pose.local_rotations[leg.shin];
    const foot_rotation: Quat = pose.local_rotations[leg.foot];

    // 1. the ankle's target from the thigh joint, in the hips' frame, the foot's global rotation kept
    const thigh_joint: Vec = hips_position + rotate(hips_rotation, thigh_offset);
    const foot_in_pose: Quat = qmul(qmul(qmul(hips_rotation, thigh_rotation), shin_rotation), foot_rotation);
    const straight_leg: f32 = thigh_length + shin_length;
    const knee_now: Vec = rotate(thigh_rotation, knee_offset);
    const knee_to_ankle_now: Vec = rotate(qmul(thigh_rotation, shin_rotation), ankle_offset);
    const ankle_now: Vec = knee_now + knee_to_ankle_now;
    const extension_now: f32 = length3(ankle_now);
    const slack: f32 = (straight_leg - extension_now) * stretch.slack_share;
    const allowed: f32 = extension_now + slack;
    const soft_start: f32 = extension_now + 0.5 * stretch.slack_share * slack;
    var foot_global: Quat = foot_in_pose;
    var heel_lift: f32 = stretch.least_heel_lift;
    if (stretch.rolls_over_its_toe or heel_lift > 0) {
        const to_ankle: Vec = -rotate(foot_in_pose, toe_offset);
        // about it the ankle goes up and over the toe
        const across: Vec = vec(-to_ankle[2], 0, to_ankle[0]);
        const pitch_axis: Vec = safeNormalize3(across, vec(1, 0, 0));
        if (stretch.rolls_over_its_toe) {
            heel_lift = @max(heel_lift, heelLiftToReach(to_ankle, thigh_joint - toe_target, pitch_axis, soft_start));
        }
        foot_global = qmul(quatFromNormAxisAngle(pitch_axis, heel_lift), foot_in_pose);
    }
    const hip_to_ankle: Vec = toe_target - rotate(foot_global, toe_offset) - thigh_joint;
    const ankle_wanted: Vec = rotate(into_hips_frame, hip_to_ankle);

    // 2. the soft clamp, from the pose's own extension (the thigh joint to the ankle)
    const reach_wanted: f32 = length3(ankle_wanted);
    var reach_given: f32 = reach_wanted;
    const reaches_into_the_clamp: bool = reach_wanted > soft_start and straight_leg > soft_start + 0.001;
    if (reaches_into_the_clamp) {
        reach_given = softClampDistance(reach_wanted, soft_start, allowed, straight_leg);
    } else if (reach_wanted > straight_leg) {
        reach_given = straight_leg;
    }
    const reach_shortened: bool = reach_given != reach_wanted;
    const ankle_in_reach: Vec = if (reach_shortened) normalize3(ankle_wanted) * splat(reach_given) else ankle_wanted;

    // 3. the pose's own ankle for a leg that the pose folds up
    const cos_bend: f32 = dot3(knee_now, knee_to_ankle_now) / (thigh_length * shin_length);
    const cos_folded: f32 = cosRad(radFromDeg(folded_from_degrees));
    const cos_reaching: f32 = cosRad(radFromDeg(reaches_to_degrees));
    const reaching_share: f32 = clamp01((cos_bend - cos_folded) / (cos_reaching - cos_folded));
    const is_folding: bool = reaching_share < 1;
    const target_ankle: Vec = if (is_folding) lerp(ankle_now, ankle_in_reach, reaching_share) else ankle_in_reach;

    // 4. the knee, then the thigh onto it, the shin onto the ankle, the foot back to its global rotation
    const ideal_knee: Vec = idealKneePosition(
        target_ankle,
        knee_now,
        knee_to_ankle_now,
        rotate(thigh_rotation, leg.knee_axis),
        thigh_length,
        shin_length,
    );
    thigh_rotation = normalizeQuat(alignBone(thigh_rotation, knee_now, ideal_knee));
    const shin_in_hips_after_thigh: Quat = qmul(thigh_rotation, shin_rotation);
    const shin_direction_now: Vec = rotate(shin_in_hips_after_thigh, ankle_offset);
    const shin_wanted: Vec = target_ankle - ideal_knee;
    const shin_turned: Quat = alignBone(shin_in_hips_after_thigh, shin_direction_now, shin_wanted);
    shin_rotation = normalizeQuat(qmul(conjugate(thigh_rotation), shin_turned));
    const leg_down_to_the_shin: Quat = qmul(qmul(hips_rotation, thigh_rotation), shin_rotation);
    pose.local_rotations[leg.thigh] = thigh_rotation;
    pose.local_rotations[leg.shin] = shin_rotation;
    pose.local_rotations[leg.foot] = normalizeQuat(qmul(conjugate(leg_down_to_the_shin), foot_global));
    character_flow.forwardKinematics(
        pose.parents,
        pose.local_positions,
        pose.local_rotations,
        pose.global_positions,
        pose.global_rotations,
    );
    const left_short: Vec = ankle_wanted - target_ankle;
    return .{
        .allowed = allowed,
        .given = length3(target_ankle),
        .short_by = length3(left_short),
        .heel_lift = heel_lift,
    };
}

/// FLOMO's LEG IK (`leg_ik.h`, `SolveLegIK` and `SolveLegIKInPlace`): the leg's toe put on `toe_target`, the foot
/// keeping the global rotation the pose gives it, the knee bending in the plane the pose bends it in.
///
///   1. The ankle's target is the toe's, less the toe's offset turned by the foot's kept rotation.
///   2. A SOFT CLAMP keeps the leg from straightening past the pose: the line from the thigh joint to the ankle may
///      reach the pose's own extension plus half of the slack left to a straight leg, eased in linearly from a
///      quarter of that slack - and never past the straight leg.
///   3. NOT FLOMO's (F33): A LEG THAT THE POSE FOLDS UP IS LEFT TO THE POSE, more and more from
///      `reaches_to_degrees` of bend and wholly from `folded_from_degrees`. Its ankle is so near its thigh joint that
///      the line from there to a target a few centimetres off points anywhere, and the whole leg would turn after it.
///   4. The knee goes where `idealKneePosition` puts it; the thigh turns onto it (`alignBone`), the shin onto the
///      ankle's target, and the foot's local rotation is set back to its kept global one.
///
/// The leg's local rotations are rewritten and every global transform refreshed (`character_flow.forwardKinematics`).
pub fn solveLegIk(pose: SkeletonPose, leg: LegJoints, toe_target: Vec) LegIkReach {
    return solveLegIkWithin(pose, leg, toe_target, .{});
}

// ------------------------------------------------------------------------------------------------------------------
// A TAKE PREPARED: ITS ROLES, ITS POSES, ITS ANCHOR (MM2; the plan's 7.2, 7.5 and 7.6)
// ------------------------------------------------------------------------------------------------------------------

/// A TAKE's ROLES AS JOINTS OF THE TAKE (`takeWithRoles`): the capture's roles (`codecs.bvh.findRoles`) carried through
/// the take reader's map (`character_flow.takeOfCapture`).
pub const TakeRoles = struct {
    hips: usize,
    /// The spine joint the anchor stands on (flomo's Spine1), or the chest where there is none.
    spine: usize,
    /// flomo's "spine3" (Spine2 on Geno), or the spine joint where there is none.
    chest: usize,
    head: usize,
    /// The left leg, then the right; each `LegJoints.hips` is the joint its thigh hangs from, which the leg IK reads.
    legs: [2]LegJoints,
    /// The left hand, then the right; null where the capture has none.
    hands: [2]?usize,
    /// WHICH WAY THE BODY FACES, IN THE HIPS' OWN FRAME AND IN THE HEAD's: directions their rotations turn into the
    /// forward in the world, read from the take's poses (`readForwards`; the plan's F18). +z on Geno, as flomo takes
    /// it on every skeleton; +y on LAFAN1's own.
    hips_forward: Vec = vec(0, 0, 1),
    head_forward: Vec = vec(0, 0, 1),
    /// WHICH WAY IS UP IN THE HIPS' OWN FRAME, square to `hips_forward`: what their tilt is undone by
    /// (`untiltedForward`; F26). +y on Geno; +x on LAFAN1's own skeleton.
    hips_up: Vec = vec(0, 1, 0),
};

/// A CAPTURE MADE A TAKE, WITH ITS ROLES (`takeWithRoles`).
pub const RoledTake = struct {
    take: character_flow.Take,
    roles: TakeRoles,

    pub fn deinit(roled: *RoledTake, gpa: Allocator) void {
        roled.take.deinit(gpa);
        roled.* = undefined;
    }
};

/// WHAT READING A CAPTURE AS A CHARACTER GIVES (`takeWithRoles`): the take and its roles, or the role that is missing
/// or out of its leg's chain - the reason a page gives when it refuses a drop (M-G5).
pub const TakeReading = union(enum) {
    ready: RoledTake,
    missing: codecs.bvh.Role,
    not_in_chain: codecs.bvh.Role,
};

/// The capture's roles as the take's joints. A required role left out of the take - a name the finger rule drops -
/// is `error.RoleLeftOut`; a hand left out is no hand.
fn takeRolesOf(
    roles: codecs.bvh.SkeletonRoles,
    take_joint_of: []const ?usize,
    take_parents: []const i32,
) error{RoleLeftOut}!TakeRoles {
    var legs: [2]LegJoints = undefined;
    var hands: [2]?usize = undefined;
    for (roles.legs, roles.hands, 0..) |leg, hand, side| {
        const thigh: usize = take_joint_of[leg.thigh] orelse return error.RoleLeftOut;
        legs[side] = .{
            .hips = _usize(take_parents[thigh]),
            .thigh = thigh,
            .shin = take_joint_of[leg.shin] orelse return error.RoleLeftOut,
            .foot = take_joint_of[leg.foot] orelse return error.RoleLeftOut,
            .toe = take_joint_of[leg.toe] orelse return error.RoleLeftOut,
        };
        hands[side] = if (hand) |capture_hand| take_joint_of[capture_hand] else null;
    }
    return .{
        .hips = take_joint_of[roles.hips] orelse return error.RoleLeftOut,
        .spine = take_joint_of[roles.spine] orelse return error.RoleLeftOut,
        .chest = take_joint_of[roles.chest] orelse return error.RoleLeftOut,
        .head = take_joint_of[roles.head] orelse return error.RoleLeftOut,
        .legs = legs,
        .hands = hands,
    };
}

/// How many of a take's frames say how its figure stands (`stanceOfCapture`) and which way it faces (`readForwards`):
/// its first, and others spread evenly after it.
const pose_sample_frames: usize = 32;

/// The one of a joint's own axes, taken either way, nearest `direction`.
fn nearestOwnAxis(direction: Vec) Vec {
    const sizes: Vec = @abs(direction);
    const is_along_x: bool = sizes[0] >= sizes[1] and sizes[0] >= sizes[2];
    if (is_along_x) {
        return vec(sign(direction[0]), 0, 0);
    }
    const is_along_y: bool = sizes[1] >= sizes[2];
    return if (is_along_y) vec(0, sign(direction[1]), 0) else vec(0, 0, sign(direction[2]));
}

/// THE FORWARDS OF `roles`, AND THE HIPS' UP, READ FROM `take`'s POSES (`TakeRoles.hips_forward`,
/// `TakeRoles.head_forward`, `TakeRoles.hips_up`; F18, F26).
/// * The hips': the way from the right thigh to the left, crossed with the way up to the spine joint - bones the hips
///   hold, so a body lying down or crawling says the same as one standing. It is the hips' own axis nearest that way
///   when that axis is square to the thighs, as every capture at hand has it, so that Geno's is exactly flomo's +z.
/// * The hips' up: square to that forward and to the thighs, on the spine's side - not the way to the spine itself,
///   which leans 13 degrees back on Geno - and the hips' own axis where it is one, so that Geno's is exactly +y.
/// * The head's: the hips' forward as the head sees it, summed over the sampled frames, the upright ones counting most.
///   It is the hips' own direction when the two are within 60 degrees - a clip spent looking aside does not turn it -
///   and the head's nearest axis otherwise.
/// A take whose thighs and spine give no direction keeps +z for both, and +y for the up.
///
/// And each leg's `LegJoints.knee_axis` as the hips alone say it, for a take that does not bend its knees: the way
/// across them, from the left thigh to the right, as that leg's thigh sees it.
fn readForwards(gpa: Allocator, take: character_flow.Take, roles: *TakeRoles) !void {
    const joint_count: usize = take.skeleton.jointCount();
    const positions: []Vec = try gpa.alloc(Vec, joint_count);
    defer gpa.free(positions);
    const rotations: []Quat = try gpa.alloc(Quat, joint_count);
    defer gpa.free(rotations);
    const sample_count: usize = @min(take.frame_count, pose_sample_frames);
    var left_in_hips: Vec = splat(0);
    var up_in_hips: Vec = splat(0);
    var right_in_thighs: [2]Vec = @splat(splat(0));
    var hips_seen_by_head: [pose_sample_frames]Quat = undefined;
    var uprightness: [pose_sample_frames]f32 = undefined;
    for (0..sample_count) |sample| {
        const first: usize = take.at(sample * take.frame_count / sample_count, 0);
        character_flow.forwardKinematics(
            take.skeleton.parents,
            take.local_positions[first..][0..joint_count],
            take.local_rotations[first..][0..joint_count],
            positions,
            rotations,
        );
        const left_thigh: Vec = positions[roles.legs[0].thigh];
        const right_thigh: Vec = positions[roles.legs[1].thigh];
        const into_hips: Quat = conjugate(rotations[roles.hips]);
        left_in_hips += rotate(into_hips, left_thigh - right_thigh);
        up_in_hips += rotate(into_hips, positions[roles.spine] - (left_thigh + right_thigh) * splat(0.5));
        for (&right_in_thighs, roles.legs) |*right_in_thigh, leg| {
            right_in_thigh.* += rotate(conjugate(rotations[leg.thigh]), right_thigh - left_thigh);
        }
        hips_seen_by_head[sample] = qmul(conjugate(rotations[roles.head]), rotations[roles.hips]);
        const hips_to_head: Vec = positions[roles.head] - positions[roles.hips];
        const rise: f32 = clamp01(hips_to_head[1] / @max(length3(hips_to_head), 1.0e-6));
        uprightness[sample] = rise * rise;
    }
    for (&roles.legs, right_in_thighs) |*leg, right_in_thigh| {
        leg.knee_axis = safeNormalize3(right_in_thigh, leg.knee_axis);
    }
    const across_the_hips: Vec = cross(left_in_hips, up_in_hips);
    const has_a_direction: bool = length3(across_the_hips) > 1.0e-6;
    if (!has_a_direction) {
        return;
    }
    const measured_forward: Vec = normalize3(across_the_hips);
    const own_axis: Vec = nearestOwnAxis(measured_forward);
    const degrees_off_square: f32 = 12;
    const axis_is_square_to_thighs: bool =
        @abs(dot3(own_axis, normalize3(left_in_hips))) < sinRad(radFromDeg(degrees_off_square));
    roles.hips_forward = if (axis_is_square_to_thighs) own_axis else measured_forward;
    const measured_up: Vec = normalize3(cross(roles.hips_forward, left_in_hips));
    const own_up_axis: Vec = nearestOwnAxis(measured_up);
    const up_is_an_own_axis: bool = axis_is_square_to_thighs and
        dot3(own_up_axis, measured_up) > cosRad(radFromDeg(degrees_off_square));
    roles.hips_up = if (up_is_an_own_axis) own_up_axis else measured_up;
    var forward_in_head: Vec = splat(0);
    for (hips_seen_by_head[0..sample_count], uprightness[0..sample_count]) |hips_turn, weight| {
        forward_in_head += rotate(hips_turn, roles.hips_forward) * splat(weight);
    }
    const degrees_aside: f32 = 60;
    const is_near_the_hips_own: bool =
        dot3(forward_in_head, roles.hips_forward) >= length3(forward_in_head) * cosRad(radFromDeg(degrees_aside));
    roles.head_forward = if (is_near_the_hips_own) roles.hips_forward else nearestOwnAxis(forward_in_head);
}

/// THE AXIS EACH KNEE OF `roles` BENDS ABOUT, READ FROM `take`'s POSES (`LegJoints.knee_axis`; F33): the normal of the
/// plane thigh and shin lie in, as the thigh sees it, summed over every frame - each as long as the sine of the bend,
/// so that the frames that bend the knee say most. In Geno's walk, run and fall a knee bent by more than 40 degrees
/// stays within 15 degrees of that one axis, 2 to 5 on average. A take that bends a knee by less than a degree or so
/// says nothing of it, and leaves the axis as `readForwards` found it, across the hips.
fn readKneeAxes(take: character_flow.Take, roles: *TakeRoles) void {
    for (&roles.legs) |*leg| {
        const hip_to_knee: Vec = take.skeleton.offsets[leg.shin];
        const ankle_offset: Vec = take.skeleton.offsets[leg.foot];
        var normals: Vec = splat(0);
        for (0..take.frame_count) |frame| {
            const knee_to_ankle: Vec = rotate(take.local_rotations[take.at(frame, leg.shin)], ankle_offset);
            normals -= cross(hip_to_knee, knee_to_ankle);
        }
        const normals_of_right_angles: f32 = _f32(take.frame_count) * length3(hip_to_knee) * length3(ankle_offset);
        const sine_of_a_degree_or_so: f32 = 0.02;
        const is_bent_at_times: bool = length3(normals) > normals_of_right_angles * sine_of_a_degree_or_so;
        if (is_bent_at_times) {
            leg.knee_axis = normalize3(normals);
        }
    }
}

/// `takeWithRoles`, each joint left where the capture puts it, frame by frame - what flomo's database reads, so what
/// the tests against flomo's own numbers read.
fn takeAsCaptured(
    gpa: Allocator,
    data: codecs.bvh.Data,
    units_per_metre: f32,
    up_axis: codecs.bvh.UpAxis,
) !TakeReading {
    const capture_roles: codecs.bvh.SkeletonRoles = switch (codecs.bvh.findRoles(data.joints)) {
        .found => |found| found,
        .missing => |role| return .{ .missing = role },
        .not_in_chain => |role| return .{ .not_in_chain = role },
    };
    var kept_end_sites: [2]usize = undefined;
    var kept_count: usize = 0;
    for (capture_roles.legs) |leg| {
        if (leg.toe_is_end_site) {
            kept_end_sites[kept_count] = leg.toe;
            kept_count += 1;
        }
    }
    const take_joint_of: []?usize = try gpa.alloc(?usize, data.joints.len);
    defer gpa.free(take_joint_of);
    const reading: character_flow.CaptureReading = .{
        .units_per_metre = units_per_metre,
        .up_axis = up_axis,
        .kept_end_sites = kept_end_sites[0..kept_count],
    };
    var take: character_flow.Take = try character_flow.takeOfCapture(gpa, data, .{}, reading, take_joint_of);
    errdefer take.deinit(gpa);
    var roles: TakeRoles = try takeRolesOf(capture_roles, take_joint_of, take.skeleton.parents);
    try readForwards(gpa, take, &roles);
    readKneeAxes(take, &roles);
    return .{ .ready = .{ .take = take, .roles = roles } };
}

/// `take`'s BONES EACH OF ONE LENGTH (the plan's F15, D19): every joint but the root put at the skeleton's offset in
/// every frame. A capture with positions on every joint lets its bones stretch - LAFAN1's knees stray up to 5 mm from
/// their average place, itself within 2 mm of the offset - and the controller poses the skeleton by its offsets: read
/// so, the database's toes and head are measured on the very bones the controller plays.
fn fixBoneLengths(take: character_flow.Take) void {
    for (0..take.frame_count) |frame| {
        for (take.skeleton.offsets[1..], 1..) |offset, joint| {
            take.local_positions[take.at(frame, joint)] = offset;
        }
    }
}

/// A CAPTURE READ AS A CHARACTER: its roles found by name (`codecs.bvh.findRoles`); then its take (`character_flow
/// .takeOfCapture`, every joint but the fingers) at `units_per_metre` and turned from `up_axis`, a foot's end site
/// kept where the skeleton has no toe joint; then the roles as the take's joints; then its bones made each of one
/// length (`fixBoneLengths`). The take is the caller's (`RoledTake.deinit`).
pub fn takeWithRoles(
    gpa: Allocator,
    data: codecs.bvh.Data,
    units_per_metre: f32,
    up_axis: codecs.bvh.UpAxis,
) !TakeReading {
    const reading: TakeReading = try takeAsCaptured(gpa, data, units_per_metre, up_axis);
    switch (reading) {
        .ready => |roled| fixBoneLengths(roled.take),
        .missing, .not_in_chain => {},
    }
    return reading;
}

/// `vector` without its height.
fn overTheFloor(vector: Vec) Vec {
    return vec(vector[0], 0, vector[2]);
}

/// THE TURN ABOUT THE VERTICAL NEAREST TO `rotation`, in [-pi, pi): once it is undone, what is left is a tilt.
fn nearestYawRad(rotation: Quat) f32 {
    return wrapAngleRad(2 * atan2Rad(rotation[1], rotation[3]));
}

/// A BODY's POSE, whoever has it - a simulation, another character: its root's place in the world, and each joint's
/// rotation in its parent's frame - the root's, the first, in the world. Its bones are the takes' skeleton's.
pub const BodyPose = struct {
    root_position: Vec,
    local_rotations: []const Quat,

    /// Where joint `joint` is in the world, found by going up from it to the root.
    fn jointPlace(pose: BodyPose, skeleton: character_flow.Skeleton, joint: usize) Pose {
        var place: Pose = .identity;
        var ancestor: usize = joint;
        while (true) {
            const is_the_root: bool = skeleton.parents[ancestor] < 0;
            const from_its_parent: Pose = .{
                .pos = if (is_the_root) pose.root_position else skeleton.offsets[ancestor],
                .rot = normalizeQuat(pose.local_rotations[ancestor]),
            };
            place = from_its_parent.compose(place);
            if (is_the_root) {
                return place;
            }
            ancestor = @intCast(skeleton.parents[ancestor]);
        }
    }

    /// The root.
    fn root(pose: BodyPose) Pose {
        return .{ .pos = pose.root_position, .rot = normalizeQuat(pose.local_rotations[0]) };
    }
};

/// Where a body's root was, and how it was turned, in the world.
pub const BodyRoot = struct {
    position: Vec,
    rotation: Quat,
};

/// A BODY THAT A CHARACTER GOES ON FROM (`Controller.startFromBody`; 4.8 of `motion_matching_better_plan.md`): its pose
/// now, and its pose `seconds_between` before, which says how it moves.
pub const Body = struct {
    now: BodyPose,
    before: BodyPose,
    seconds_between: f32 = 1.0 / 60.0,
    /// Its root `FeatureSettings.past_seconds` ago - or null: where its speed now would have had it.
    past: ?BodyRoot = null,

    /// Its root's velocity over the floor.
    fn floorVelocity(body: Body) Vec {
        return overTheFloor(body.now.root_position - body.before.root_position) / splat(body.seconds_between);
    }

    /// Joint `joint`'s rotation `seconds_between` from now, if it goes on turning as it did.
    fn rotationNext(body: Body, joint: usize) Quat {
        const now: Quat = normalizeQuat(body.now.local_rotations[joint]);
        const before: Quat = normalizeQuat(body.before.local_rotations[joint]);
        return qmul(qmul(now, conjugate(before)), now);
    }

    /// Its root then.
    fn rootNext(body: Body) Pose {
        const way: Vec = body.now.root_position - body.before.root_position;
        return .{ .pos = body.now.root_position + way, .rot = body.rotationNext(0) };
    }

    /// Where the anchor stood `seconds` ago if it stands at `anchor_position` now: under the root as it was then
    /// (`past`) as it stands under it now - or on the way that the root's speed comes from.
    fn anchorBefore(body: Body, anchor_position: Vec, seconds: f32) Vec {
        const past: BodyRoot = body.past orelse {
            return anchor_position - body.floorVelocity() * splat(seconds);
        };
        const now: Pose = body.now.root();
        const turned: f32 = nearestYawRad(qmul(normalizeQuat(past.rotation), conjugate(now.rot)));
        const anchor_from_root: Vec = overTheFloor(anchor_position - now.pos);
        return overTheFloor(past.position) + rotateAboutYUp(anchor_from_root, turned);
    }
};

/// THE JOINTS A BODY IS MEASURED BY, where they are in the world at one moment: what its anchor (`rawAnchor`) and its
/// aim (`aimOfPose`) are read from. A take's frame (`TakePoses.places`), the controller's own pose and a body from
/// outside (`ofBody`) are so measured by the same functions, and can never be measured differently.
const RolePlaces = struct {
    hips: Pose,
    spine: Pose,
    chest: Pose,
    head: Pose,
    right_hand: ?Pose,

    /// Of a pose whose every joint has been placed.
    fn ofPose(
        global_positions: []const Vec,
        global_rotations: []const Quat,
        roles: TakeRoles,
    ) RolePlaces {
        return .{
            .hips = .{ .pos = global_positions[roles.hips], .rot = global_rotations[roles.hips] },
            .spine = .{ .pos = global_positions[roles.spine], .rot = global_rotations[roles.spine] },
            .chest = .{ .pos = global_positions[roles.chest], .rot = global_rotations[roles.chest] },
            .head = .{ .pos = global_positions[roles.head], .rot = global_rotations[roles.head] },
            .right_hand = if (roles.hands[1]) |right_hand|
                .{ .pos = global_positions[right_hand], .rot = global_rotations[right_hand] }
            else
                null,
        };
    }

    /// Of a body on `skeleton`, whose joints are placed here one by one.
    fn ofBody(
        skeleton: character_flow.Skeleton,
        pose: BodyPose,
        roles: TakeRoles,
    ) RolePlaces {
        return .{
            .hips = pose.jointPlace(skeleton, roles.hips),
            .spine = pose.jointPlace(skeleton, roles.spine),
            .chest = pose.jointPlace(skeleton, roles.chest),
            .head = pose.jointPlace(skeleton, roles.head),
            .right_hand = if (roles.hands[1]) |right_hand| pose.jointPlace(skeleton, right_hand) else null,
        };
    }
};

/// A TAKE's POSES IN THE WORLD (`posesOfTake`): every frame's global joint positions and rotations, frame-major as the
/// take's own arrays are.
pub const TakePoses = struct {
    joint_count: usize,
    frame_count: usize,
    global_positions: []Vec,
    global_rotations: []Quat,

    /// Where joint `joint` of frame `frame` is in the arrays.
    pub fn at(poses: TakePoses, frame: usize, joint: usize) usize {
        return frame * poses.joint_count + joint;
    }

    /// The joints that frame `frame` is measured by.
    fn places(poses: TakePoses, roles: TakeRoles, frame: usize) RolePlaces {
        const first: usize = poses.at(frame, 0);
        const joint_count: usize = poses.joint_count;
        return .ofPose(
            poses.global_positions[first..][0..joint_count],
            poses.global_rotations[first..][0..joint_count],
            roles,
        );
    }

    pub fn deinit(poses: *TakePoses, gpa: Allocator) void {
        gpa.free(poses.global_positions);
        gpa.free(poses.global_rotations);
        poses.* = undefined;
    }
};

/// Every frame of `take` through forward kinematics (`character_flow.forwardKinematics`). The poses are the caller's
/// (`TakePoses.deinit`).
pub fn posesOfTake(gpa: Allocator, take: character_flow.Take) !TakePoses {
    const joint_count: usize = take.skeleton.jointCount();
    const global_positions: []Vec = try gpa.alloc(Vec, take.frame_count * joint_count);
    errdefer gpa.free(global_positions);
    const global_rotations: []Quat = try gpa.alloc(Quat, take.frame_count * joint_count);
    for (0..take.frame_count) |frame| {
        const first: usize = take.at(frame, 0);
        character_flow.forwardKinematics(
            take.skeleton.parents,
            take.local_positions[first..][0..joint_count],
            take.local_rotations[first..][0..joint_count],
            global_positions[first..][0..joint_count],
            global_rotations[first..][0..joint_count],
        );
    }
    return .{
        .joint_count = joint_count,
        .frame_count = take.frame_count,
        .global_positions = global_positions,
        .global_rotations = global_rotations,
    };
}

/// WHERE THE ANCHOR's POSITION COMES FROM (`AnchorSettings`): a weighted mean of the hips, the spine joint and the
/// chest, dropped to the floor. The weights are divided by their sum.
pub const AnchorPosition = struct {
    hips: f32 = 0,
    spine: f32 = 1,
    chest: f32 = 0,
};

/// WHERE THE ANCHOR's FACING COMES FROM (`AnchorSettings`), each seen on the floor: the hips' forward
/// (`TakeRoles.hips_forward`) as it is, which is flomo's; the hips' forward once their tilt is undone
/// (`untiltedForward`), which holds while a body falls, lies and gets up; or the direction from the head to the right
/// hand.
pub const FacingSource = enum {
    hips,
    hips_untilted,
    head_to_right_hand,
};

/// WHERE THE AIM COMES FROM (`anchorMotionOfTake`): flomo's three aim modes (`AimDirectionMode`) - the direction from
/// the head to the right hand, or the head's or the hips' forward (`TakeRoles.head_forward`, `TakeRoles.hips_forward`)
/// - each seen on the floor, the hips' once their tilt is undone (`untiltedForward`), where flomo drops it there as it
/// is. A skeleton without a right hand aims with its head (the plan's 7.5).
pub const AimSource = enum(u8) {
    head_to_right_hand,
    head,
    hips,
};

/// THE ANCHOR, CONFIGURABLE (the plan's 7.6, D6): the root on the floor that root motion moves, that the hips hang
/// from, and that the features are measured in. flomo's magic anchor and Holden's simulation bone are two of its
/// settings (`flomo`, `holden`); the page of `examples/motion_matching` uses a third (`steady`).
pub const AnchorSettings = struct {
    position: AnchorPosition = .{},
    /// Seconds of zero-phase Gaussian smoothing on the position (`gaussianSmooth`); 0 leaves it raw.
    position_smoothing_seconds: f32 = 0,
    facing_from: FacingSource = .hips,
    /// A second facing, and the share of the way toward it the facing turns, the shorter way (`lerpAngleRad`).
    facing_toward: FacingSource = .head_to_right_hand,
    facing_share: f32 = 0,
    /// Seconds of smoothing on the facing's DIRECTION, which is then made a yaw again: no angle is ever unwrapped, so
    /// a turn through half a turn is smoothed as any other. 0 leaves it raw.
    facing_smoothing_seconds: f32 = 0,
    /// Seconds of smoothing on the root's velocity, on top of the anchor's own derivative (`anchorMotionOfTake`).
    root_velocity_smoothing_seconds: f32 = 0,
    /// Seconds of smoothing on the anchor's acceleration, which the features read (flomo's 0.4).
    acceleration_smoothing_seconds: f32 = 0.4,

    /// flomo's magic anchor: Spine1 on the floor, raw; the hips' forward halfway toward head-to-right-hand, raw; the
    /// root's velocity smoothed over 0.2 s.
    pub const flomo: AnchorSettings = .{ .facing_share = 0.5, .root_velocity_smoothing_seconds = 0.2 };
    /// Holden's simulation bone: the chest (Spine2 on Geno) on the floor, smoothed over about half a second; the hips'
    /// forward, smoothed over about a second.
    pub const holden: AnchorSettings = .{
        .position = .{ .spine = 0, .chest = 1 },
        .position_smoothing_seconds = 0.5,
        .facing_smoothing_seconds = 1,
    };

    /// THE ANCHOR FOR TAKES WHOSE AIM IS READ FROM `aim_from` (F21): Spine1 on the floor and the facing, each smoothed
    /// over a quarter of a second, the root moving by the anchor's own derivative. It faces the way the aim is read:
    /// with the hips, their tilt undone (F26) - or, where the aim is the right hand's, as in takes with a rifle,
    /// halfway from the hips toward it, as flomo's does. With the hand at a walker's side that half turns the anchor 40
    /// degrees to the right, and back and forth as the arm swings: the hips, which hang from it, shake.
    pub fn steady(aim_from: AimSource) AnchorSettings {
        const aims_with_the_hand: bool = aim_from == .head_to_right_hand;
        return .{
            .facing_from = .hips_untilted,
            .position_smoothing_seconds = 0.25,
            .facing_share = if (aims_with_the_hand) 0.5 else 0,
            .facing_smoothing_seconds = 0.25,
        };
    }
};

/// THE ANCHOR OVER A TAKE (`anchorOfTake`): where it stands at every frame, on the floor, and its yaw
/// (`yawOfDirectionYUpRad`), wrapped into [-pi, pi).
pub const AnchorTrack = struct {
    positions: []Vec,
    yaws: []f32,

    pub fn deinit(track: *AnchorTrack, gpa: Allocator) void {
        gpa.free(track.positions);
        gpa.free(track.yaws);
        track.* = undefined;
    }
};

/// THE WAY TILTED HIPS FACE (F26): where their forward would point once the shortest turn stood them up again - a unit
/// direction on the floor. Dropped on the floor as it is, the forward swings half way round as the hips tip past the
/// vertical, so that a body going down faces backward for a while. This one holds until the hips are upside down, where
/// any facing has to turn somewhere. That shortest turn takes the hips' up u onto +y; of the forward f, which is square
/// to u, it makes f - f.y / (1 + u.y) (u + y), level and of length 1.
pub fn untiltedForward(rotation: Quat, forward_in_hips: Vec, up_in_hips: Vec) Vec {
    const forward: Vec = rotate(rotation, forward_in_hips);
    const up: Vec = rotate(rotation, up_in_hips);
    const share_of_up: f32 = forward[1] / @max(1 + up[1], 1.0e-4);
    const on_the_floor: Vec = vec(forward[0] - share_of_up * up[0], 0, forward[2] - share_of_up * up[2]);
    return safeNormalize3(on_the_floor, vec(0, 0, 1));
}

/// The yaw `source` gives. The hips' forward as it is, too close to vertical to have a heading, gives 0, as in flomo; a
/// skeleton without a right hand faces with its hips, untilted (the plan's 7.6, its fallbacks).
fn facingYaw(source: FacingSource, places: RolePlaces, roles: TakeRoles) f32 {
    const faces_with_the_hand: bool = source == .head_to_right_hand and places.right_hand != null;
    if (faces_with_the_hand) {
        return yawOfDirectionYUpRad(places.right_hand.?.pos - places.head.pos);
    }
    const hips_rotation: Quat = places.hips.rot;
    const takes_it_as_it_is: bool = source == .hips;
    if (takes_it_as_it_is) {
        const hips_forward: Vec = rotate(hips_rotation, roles.hips_forward);
        const on_the_floor: Vec = vec(hips_forward[0], 0, hips_forward[2]);
        const has_a_heading: bool = length3(on_the_floor) > 1.0e-6;
        return if (has_a_heading) yawOfDirectionYUpRad(on_the_floor) else 0;
    }
    return yawOfDirectionYUpRad(untiltedForward(hips_rotation, roles.hips_forward, roles.hips_up));
}

/// WHERE AN ANCHOR STANDS on the floor, and its yaw.
const AnchorPlace = struct {
    position: Vec,
    yaw: f32,
};

/// THE ANCHOR OF ONE MOMENT, before any smoothing: the weighted mean of its position joints dropped to the floor, and
/// its facing - from one source, a share of the way toward the other.
fn rawAnchor(places: RolePlaces, roles: TakeRoles, settings: AnchorSettings) AnchorPlace {
    const weights: AnchorPosition = settings.position;
    const weight_sum: f32 = weights.hips + weights.spine + weights.chest;
    assertf(weight_sum > 0, @src(), "rawAnchor: the position weights sum to {d}", .{weight_sum});
    const weighted: Vec = places.hips.pos * splat(weights.hips) + places.spine.pos * splat(weights.spine) +
        places.chest.pos * splat(weights.chest);
    const mean: Vec = weighted / splat(weight_sum);
    const yaw_from: f32 = facingYaw(settings.facing_from, places, roles);
    const turns_toward: bool = settings.facing_share != 0;
    const yaw_toward: f32 = if (turns_toward) facingYaw(settings.facing_toward, places, roles) else yaw_from;
    return .{
        .position = vec(mean[0], 0, mean[2]),
        .yaw = wrapAngleRad(lerpAngleRad(yaw_from, yaw_toward, settings.facing_share)),
    };
}

/// THE ANCHOR OF A TAKE, AS `settings` SAY: each frame's own (`rawAnchor`), then smoothed as set, the position as a
/// position and the facing as a direction on the floor (`gaussianSmooth`). A smoothed direction too short to have a
/// heading - a spin faster than the window - keeps that frame's raw facing. The track is the caller's.
pub fn anchorOfTake(
    gpa: Allocator,
    poses: TakePoses,
    roles: TakeRoles,
    settings: AnchorSettings,
    frame_seconds: f32,
) !AnchorTrack {
    const frame_count: usize = poses.frame_count;
    const positions: []Vec = try gpa.alloc(Vec, frame_count);
    errdefer gpa.free(positions);
    const yaws: []f32 = try gpa.alloc(f32, frame_count);
    errdefer gpa.free(yaws);
    for (positions, yaws, 0..) |*position, *yaw, frame| {
        const raw_anchor: AnchorPlace = rawAnchor(poses.places(roles, frame), roles, settings);
        position.* = raw_anchor.position;
        yaw.* = raw_anchor.yaw;
    }
    const smooths_position: bool = settings.position_smoothing_seconds > 0;
    const smooths_facing: bool = settings.facing_smoothing_seconds > 0;
    if (smooths_position or smooths_facing) {
        const raw: []Vec = try gpa.alloc(Vec, frame_count);
        defer gpa.free(raw);
        if (smooths_position) {
            @memcpy(raw, positions);
            gaussianSmooth(raw, frame_seconds, settings.position_smoothing_seconds, positions);
        }
        if (smooths_facing) {
            const smoothed_directions: []Vec = try gpa.alloc(Vec, frame_count);
            defer gpa.free(smoothed_directions);
            for (raw, yaws) |*direction, yaw| {
                direction.* = vec(sinRad(yaw), 0, cosRad(yaw));
            }
            gaussianSmooth(raw, frame_seconds, settings.facing_smoothing_seconds, smoothed_directions);
            for (yaws, smoothed_directions) |*yaw, direction| {
                const has_a_heading: bool = length3(direction) > 1.0e-4;
                if (has_a_heading) {
                    yaw.* = yawOfDirectionYUpRad(direction);
                }
            }
        }
    }
    return .{ .positions = positions, .yaws = yaws };
}

/// THE ANCHOR's MOTION, AND THE HIPS, TOES AND AIM SEEN FROM IT (`anchorMotionOfTake`): flomo's magic-anchor tracks
/// (anim_database.h :1904-2375), frame by frame.
pub const AnchorMotion = struct {
    /// The anchor's velocity in the world: its position's FORWARD difference - the velocity that carries it to the
    /// next frame, which the controller's forward integration plays back exactly - the last frame taking the one
    /// before it; then smoothed (`AnchorSettings.root_velocity_smoothing_seconds`).
    velocities: []Vec,
    /// Its acceleration: the smoothed velocity's backward difference, the first and last frames taking their
    /// neighbour's (F11: flomo's first is zero), smoothed (`AnchorSettings.acceleration_smoothing_seconds`).
    accelerations: []Vec,
    /// The velocity in the anchor's own frame - turned by minus its yaw: the root motion a cursor plays.
    root_velocities: []Vec,
    /// Its yaw's forward difference, wrapped, per second; the last frame taking the one before it.
    yaw_rates: []f32,
    /// The hips in the anchor's frame: where they are from it and how they are turned, both turned by minus its yaw
    /// (F12: flomo turns the position by plus the yaw, and so places the hips wrongly whenever it faces away from +z).
    hips_positions: []Vec,
    hips_rotations: []Quat,
    /// Each toe in the anchor's frame, the left then the right.
    toe_positions: [2][]Vec,
    /// The aim, a unit direction on the floor in the world; and its yaw rate - the signed angle to the next frame's
    /// aim, per second, the last frame taking the one before it.
    aim_directions: []Vec,
    aim_yaw_rates: []f32,

    pub fn deinit(motion: *AnchorMotion, gpa: Allocator) void {
        gpa.free(motion.velocities);
        gpa.free(motion.accelerations);
        gpa.free(motion.root_velocities);
        gpa.free(motion.yaw_rates);
        gpa.free(motion.hips_positions);
        gpa.free(motion.hips_rotations);
        gpa.free(motion.toe_positions[0]);
        gpa.free(motion.toe_positions[1]);
        gpa.free(motion.aim_directions);
        gpa.free(motion.aim_yaw_rates);
        motion.* = undefined;
    }
};

/// The aim `source` gives for one pose, on the floor, made unit length; +z where it has no heading, as in flomo.
/// Without a right hand, the head's forward.
fn aimOfPose(source: AimSource, places: RolePlaces, roles: TakeRoles) Vec {
    const aims_with_the_hand: bool = source == .head_to_right_hand and places.right_hand != null;
    const aim: Vec = if (aims_with_the_hand)
        places.right_hand.?.pos - places.head.pos
    else if (source == .hips)
        untiltedForward(places.hips.rot, roles.hips_forward, roles.hips_up)
    else
        rotate(places.head.rot, roles.head_forward);
    const on_the_floor: Vec = vec(aim[0], 0, aim[2]);
    const floor_length: f32 = length3(on_the_floor);
    const has_a_heading: bool = floor_length > 1.0e-6;
    return if (has_a_heading) on_the_floor / splat(floor_length) else vec(0, 0, 1);
}

/// `values`' forward difference per second into `out_differences`, the last frame taking the one before it - zero for
/// a single frame.
fn forwardDifferences(values: []const Vec, per_second: f32, out_differences: []Vec) void {
    const frame_count: usize = values.len;
    if (frame_count < 2) {
        @memset(out_differences, splat(0));
        return;
    }
    for (0..frame_count - 1) |frame| {
        out_differences[frame] = (values[frame + 1] - values[frame]) * splat(per_second);
    }
    out_differences[frame_count - 1] = out_differences[frame_count - 2];
}

/// `values` smoothed over `window_seconds` into `out_smoothed` (`gaussianSmooth`), or copied when the window is 0.
fn smoothedOrCopied(
    values: []const Vec,
    frame_seconds: f32,
    window_seconds: f32,
    out_smoothed: []Vec,
) void {
    const smooths: bool = window_seconds > 0;
    if (smooths) {
        gaussianSmooth(values, frame_seconds, window_seconds, out_smoothed);
    } else {
        @memcpy(out_smoothed, values);
    }
}

/// THE ANCHOR's MOTION OVER A TAKE (`AnchorMotion`), from its poses, roles and anchor track, as flomo's database builds
/// its magic-anchor tracks - with F11 and F12 fixed. The motion is the caller's (`AnchorMotion.deinit`).
pub fn anchorMotionOfTake(
    gpa: Allocator,
    poses: TakePoses,
    roles: TakeRoles,
    anchor: AnchorTrack,
    settings: AnchorSettings,
    aim_from: AimSource,
    frame_seconds: f32,
) !AnchorMotion {
    const frame_count: usize = poses.frame_count;
    const per_second: f32 = 1 / frame_seconds;
    const velocities: []Vec = try gpa.alloc(Vec, frame_count);
    errdefer gpa.free(velocities);
    const accelerations: []Vec = try gpa.alloc(Vec, frame_count);
    errdefer gpa.free(accelerations);
    const root_velocities: []Vec = try gpa.alloc(Vec, frame_count);
    errdefer gpa.free(root_velocities);
    const yaw_rates: []f32 = try gpa.alloc(f32, frame_count);
    errdefer gpa.free(yaw_rates);
    const hips_positions: []Vec = try gpa.alloc(Vec, frame_count);
    errdefer gpa.free(hips_positions);
    const hips_rotations: []Quat = try gpa.alloc(Quat, frame_count);
    errdefer gpa.free(hips_rotations);
    const left_toe_positions: []Vec = try gpa.alloc(Vec, frame_count);
    errdefer gpa.free(left_toe_positions);
    const right_toe_positions: []Vec = try gpa.alloc(Vec, frame_count);
    errdefer gpa.free(right_toe_positions);
    const aim_directions: []Vec = try gpa.alloc(Vec, frame_count);
    errdefer gpa.free(aim_directions);
    const aim_yaw_rates: []f32 = try gpa.alloc(f32, frame_count);
    errdefer gpa.free(aim_yaw_rates);
    const raw: []Vec = try gpa.alloc(Vec, frame_count);
    defer gpa.free(raw);
    // the velocity, smoothed; the acceleration, its first frame its second's, smoothed
    forwardDifferences(anchor.positions, per_second, raw);
    smoothedOrCopied(raw, frame_seconds, settings.root_velocity_smoothing_seconds, velocities);
    const has_an_acceleration: bool = frame_count >= 3;
    if (has_an_acceleration) {
        for (1..frame_count - 1) |frame| {
            raw[frame] = (velocities[frame] - velocities[frame - 1]) * splat(per_second);
        }
        raw[0] = raw[1];
        raw[frame_count - 1] = raw[frame_count - 2];
    } else {
        @memset(raw, splat(0));
    }
    smoothedOrCopied(raw, frame_seconds, settings.acceleration_smoothing_seconds, accelerations);
    // the root velocity, the hips, the toes and the aim, frame by frame
    const toe_positions: [2][]Vec = .{ left_toe_positions, right_toe_positions };
    for (0..frame_count) |frame| {
        const yaw: f32 = anchor.yaws[frame];
        const into_anchor_frame: Quat = quatFromYawYUp(-yaw);
        const turned_velocity: Vec = rotateAboutYUp(velocities[frame], -yaw);
        root_velocities[frame] = vec(turned_velocity[0], 0, turned_velocity[2]);
        const hips_from_anchor: Vec = poses.global_positions[poses.at(frame, roles.hips)] - anchor.positions[frame];
        hips_positions[frame] = rotateAboutYUp(hips_from_anchor, -yaw);
        hips_rotations[frame] = qmul(into_anchor_frame, poses.global_rotations[poses.at(frame, roles.hips)]);
        for (toe_positions, roles.legs) |side_toe_positions, leg| {
            const toe_from_anchor: Vec = poses.global_positions[poses.at(frame, leg.toe)] - anchor.positions[frame];
            side_toe_positions[frame] = rotateAboutYUp(toe_from_anchor, -yaw);
        }
        aim_directions[frame] = aimOfPose(aim_from, poses.places(roles, frame), roles);
    }
    // the yaw rates: each frame's turn to the next, per second, the last frame taking the one before it
    for (yaw_rates, aim_yaw_rates, 0..) |*yaw_rate, *aim_yaw_rate, frame| {
        const next: usize = @min(frame + 1, frame_count - 1);
        const from: usize = if (next == frame) frame -| 1 else frame;
        yaw_rate.* = wrapAngleRad(anchor.yaws[next] - anchor.yaws[from]) * per_second;
        aim_yaw_rate.* = signedAngleAboutYUpRad(aim_directions[from], aim_directions[next]) / frame_seconds;
    }
    return .{
        .velocities = velocities,
        .accelerations = accelerations,
        .root_velocities = root_velocities,
        .yaw_rates = yaw_rates,
        .hips_positions = hips_positions,
        .hips_rotations = hips_rotations,
        .toe_positions = toe_positions,
        .aim_directions = aim_directions,
        .aim_yaw_rates = aim_yaw_rates,
    };
}

// ------------------------------------------------------------------------------------------------------------------
// WHERE A BODY's WEIGHT IS, AND WHERE ITS FEET STAND (4.32 c of `robotgpu_plan.md`)
// ------------------------------------------------------------------------------------------------------------------

/// Gravity, in m/s^2.
const gravity: f32 = 9.81;

/// A PART OF A BODY (`partsOfBody`): the joint it hangs from, its share of the whole weight, and where its middle is,
/// in that joint's own frame.
pub const BodyPart = struct {
    joint: usize,
    share: f32,
    middle: Vec,
};

/// The pelvis, the belly, the chest and the head, then two legs and two arms of three parts each.
const body_part_count: usize = 16;

/// The upper arm, the forearm and the hand of an arm whose hand is joint `hand`; null where it has none.
fn armOf(skeleton: character_flow.Skeleton, hand: ?usize) ?[3]usize {
    const the_hand: usize = hand orelse return null;
    const forearm: i32 = skeleton.parents[the_hand];
    const upper_arm: i32 = if (forearm >= 0) skeleton.parents[_usize(forearm)] else -1;
    return if (upper_arm >= 0) .{ _usize(upper_arm), _usize(forearm), the_hand } else null;
}

/// THE PARTS THAT THE WEIGHT OF A BODY ON `skeleton` IS IN, each with the share it has of a grown body's and its middle
/// as far along it (Winter, Biomechanics and Motor Control of Human Movement, table 4.1). An arm with no hand has its
/// weight in the chest.
fn partsOfBody(skeleton: character_flow.Skeleton, roles: TakeRoles) [body_part_count]BodyPart {
    const offsets: []const Vec = skeleton.offsets;
    var above_the_chest: usize = roles.head;
    while (skeleton.parents[above_the_chest] >= 0 and _usize(skeleton.parents[above_the_chest]) != roles.chest) {
        above_the_chest = _usize(skeleton.parents[above_the_chest]);
    }
    const chest_is_under_the_head: bool = skeleton.parents[above_the_chest] >= 0;
    var parts: [body_part_count]BodyPart = undefined;
    parts[0..4].* = .{
        .{ .joint = roles.hips, .share = 0.142, .middle = splat(0) },
        .{ .joint = roles.spine, .share = 0.139, .middle = splat(0) },
        .{
            .joint = roles.chest,
            .share = 0.216,
            .middle = if (chest_is_under_the_head) offsets[above_the_chest] else splat(0),
        },
        .{ .joint = roles.head, .share = 0.081, .middle = splat(0) },
    };
    const shares_of_a_leg = [3]f32{ 0.1, 0.0465, 0.0145 };
    const shares_of_an_arm = [3]f32{ 0.028, 0.016, 0.006 };
    const middle_along: f32 = 0.433;
    for (roles.legs, roles.hands, 0..) |leg, hand, side| {
        const of_the_leg: []BodyPart = parts[4 + 6 * side ..][0..3];
        of_the_leg[0..3].* = .{
            .{ .joint = leg.thigh, .share = shares_of_a_leg[0], .middle = offsets[leg.shin] * splat(middle_along) },
            .{ .joint = leg.shin, .share = shares_of_a_leg[1], .middle = offsets[leg.foot] * splat(middle_along) },
            .{ .joint = leg.foot, .share = shares_of_a_leg[2], .middle = offsets[leg.toe] * splat(0.5) },
        };
        const of_the_arm: []BodyPart = parts[7 + 6 * side ..][0..3];
        const arm: [3]usize = armOf(skeleton, hand) orelse {
            of_the_arm[0..3].* = @splat(.{ .joint = roles.chest, .share = 0, .middle = splat(0) });
            for (shares_of_an_arm) |share| {
                parts[2].share += share;
            }
            continue;
        };
        const upper_arm: usize, const forearm: usize, const the_hand: usize = arm;
        of_the_arm[0..3].* = .{
            .{ .joint = upper_arm, .share = shares_of_an_arm[0], .middle = offsets[forearm] * splat(middle_along) },
            .{ .joint = forearm, .share = shares_of_an_arm[1], .middle = offsets[the_hand] * splat(middle_along) },
            .{ .joint = the_hand, .share = shares_of_an_arm[2], .middle = splat(0) },
        };
    }
    return parts;
}

/// THE CENTRE OF MASS of a body whose every joint has been placed: the middles of its parts, each by its share.
fn centreOfMass(
    parts: [body_part_count]BodyPart,
    global_positions: []const Vec,
    global_rotations: []const Quat,
) Vec {
    var centre: Vec = splat(0);
    for (parts) |part| {
        const middle: Vec = global_positions[part.joint] + rotate(global_rotations[part.joint], part.middle);
        centre += middle * splat(part.share);
    }
    return centre;
}

/// The same of `pose`, the pose of a body.
fn centreOfPose(
    pose: BodyPose,
    skeleton: character_flow.Skeleton,
    parts: [body_part_count]BodyPart,
) Vec {
    var sum: Vec = splat(0);
    for (parts) |part| {
        const place: Pose = pose.jointPlace(skeleton, part.joint);
        sum += (place.pos + rotate(place.rot, part.middle)) * splat(part.share);
    }
    return sum;
}

/// THE CENTRE OF MASS OVER A TAKE (`centreOfTake`), in the world, frame by frame.
pub const CentreTrack = struct {
    positions: []Vec,
    velocities: []Vec,
    /// HOW MUCH A PUSH FROM ASIDE SPEEDS IT UP. The floor's push goes through it, or the body would turn over; so
    /// pushed from the place p of the floor, the centre c speeds up over the floor by stiffness times c - p, where the
    /// stiffness is g, and how fast it speeds up upward, over its height. About 10 a second squared; 0 in the air.
    stiffnesses: []f32,
    /// Whether the body runs, 0 to 1: it does where it flies for a tenth of the time around a frame, and more.
    runs: []f32,

    pub fn deinit(centre: *CentreTrack, gpa: Allocator) void {
        gpa.free(centre.positions);
        gpa.free(centre.velocities);
        gpa.free(centre.stiffnesses);
        gpa.free(centre.runs);
        centre.* = undefined;
    }
};

/// The centre's places are smoothed over this long, for its speeds and what pushes it to be read from them.
const centre_smoothing_seconds: f32 = 0.12;

/// Pushed up by less than about a third of its weight, a body is as good as in the air.
const least_stiffness: f32 = 3;

/// THE CENTRE OF MASS OVER A TAKE, from its poses. The track is the caller's (`CentreTrack.deinit`).
fn centreOfTake(
    gpa: Allocator,
    poses: TakePoses,
    parts: [body_part_count]BodyPart,
    frame_seconds: f32,
) Allocator.Error!CentreTrack {
    const frame_count: usize = poses.frame_count;
    const joint_count: usize = poses.joint_count;
    const raw: []Vec = try gpa.alloc(Vec, frame_count);
    defer gpa.free(raw);
    for (raw, 0..) |*centre, frame| {
        const first: usize = poses.at(frame, 0);
        centre.* = centreOfMass(
            parts,
            poses.global_positions[first..][0..joint_count],
            poses.global_rotations[first..][0..joint_count],
        );
    }
    const positions: []Vec = try gpa.alloc(Vec, frame_count);
    errdefer gpa.free(positions);
    const velocities: []Vec = try gpa.alloc(Vec, frame_count);
    errdefer gpa.free(velocities);
    const stiffnesses: []f32 = try gpa.alloc(f32, frame_count);
    errdefer gpa.free(stiffnesses);
    gaussianSmooth(raw, frame_seconds, centre_smoothing_seconds, positions);
    for (velocities, stiffnesses, positions, 0..) |*velocity, *stiffness, position, frame| {
        const before: Vec = positions[frame -| 1];
        const after: Vec = positions[@min(frame + 1, frame_count - 1)];
        const frames_between: usize = @min(frame + 1, frame_count - 1) - (frame -| 1);
        velocity.* = (after - before) / splat(_f32(@max(frames_between, 1)) * frame_seconds);
        const has_both_neighbours: bool = frames_between == 2;
        const bend: f32 = after[1] - 2 * position[1] + before[1];
        const speeding_up: f32 = if (has_both_neighbours) bend / (frame_seconds * frame_seconds) else 0;
        const least_height: f32 = 0.3;
        stiffness.* = clamp(gravity + speeding_up, 0, 3 * gravity) / @max(position[1], least_height);
    }
    const runs: []f32 = try gpa.alloc(f32, frame_count);
    const seconds_around: f32 = 0.35;
    const frames_around: usize = @round(seconds_around / frame_seconds);
    for (runs, 0..) |*run, frame| {
        const around: []const f32 = stiffnesses[frame -| frames_around..@min(frame + frames_around + 1, frame_count)];
        var frames_in_the_air: usize = 0;
        for (around) |stiffness| {
            frames_in_the_air += if (stiffness < least_stiffness) 1 else 0;
        }
        const a_runners_share: f32 = 0.1;
        run.* = clamp01(_f32(frames_in_the_air) / _f32(around.len) / a_runners_share);
    }
    return .{ .positions = positions, .velocities = velocities, .stiffnesses = stiffnesses, .runs = runs };
}

/// A FOOTHOLD OF A TAKE (`footholdsOfToe`, `beginOnTheHeel`): where a toe stands in the world, and in which frames its
/// foot is on the floor, on its heel, its toe or both.
pub const Foothold = struct {
    first_frame: u32,
    last_frame: u32,
    place: Vec,
};

/// A toe that goes faster than this over the floor, in m/s, is in the middle of a step: its foot is in the air.
const stepping_toe_speed: f32 = 0.4;
/// And an ankle faster than this, as a foot turns about its heel on the floor.
const rolling_ankle_speed: f32 = 0.7;

/// THE FOOTHOLDS OF ONE TOE, whose places over a take are `toes` and its velocities `toe_velocities`: the frames in
/// which it hardly moves, low, one stand after another. A stand that a twist of the foot breaks in two is one. The
/// footholds are the caller's.
fn footholdsOfToe(
    gpa: Allocator,
    toes: []const Vec,
    toe_velocities: []const Vec,
) Allocator.Error![]Foothold {
    var lowest: f32 = floatMax(f32);
    for (toes) |toe| {
        lowest = @min(lowest, toe[1]);
    }
    const low_metres: f32 = 0.07;
    const least_frames: u32 = 2;
    const twist_frames: u32 = 3;
    const twist_metres: f32 = 0.08;
    var footholds: ArrayList(Foothold) = .empty;
    errdefer footholds.deinit(gpa);
    var frame: usize = 0;
    while (frame < toes.len) {
        const first: usize = frame;
        var sum: Vec = splat(0);
        while (frame < toes.len) : (frame += 1) {
            const speed: f32 = length3(vec(toe_velocities[frame][0], 0, toe_velocities[frame][2]));
            const stands: bool = speed <= stepping_toe_speed and toes[frame][1] < lowest + low_metres;
            if (!stands) {
                break;
            }
            sum += toes[frame];
        }
        const frame_count: u32 = _u32(frame - first);
        frame += 1;
        if (frame_count < least_frames) {
            continue;
        }
        const foothold: Foothold = .{
            .first_frame = _u32(first),
            .last_frame = _u32(first) + frame_count - 1,
            .place = sum / splat(_f32(frame_count)),
        };
        if (footholds.items.len > 0) {
            const last: *Foothold = &footholds.items[footholds.items.len - 1];
            const is_the_same: bool = foothold.first_frame - last.last_frame <= twist_frames + 1 and
                length3(overTheFloor(foothold.place - last.place)) < twist_metres;
            if (is_the_same) {
                last.last_frame = foothold.last_frame;
                continue;
            }
        }
        try footholds.append(gpa, foothold);
    }
    return footholds.toOwnedSlice(gpa);
}

/// An ankle higher than this over where it is on a flat foot has its heel off the floor, in metres.
const heel_off_metres: f32 = 0.04;

/// EACH OF `footholds` BEGINS AS THE HEEL COMES DOWN: in a walk that is about a tenth of a second before the toe does,
/// and from then on the floor pushes that foot. The heel is down where the ankle, in `ankles`, is about as low as in a
/// foot that stands flat, and goes no faster than the foot turns about its heel.
fn beginOnTheHeel(
    footholds: []Foothold,
    ankles: []const Vec,
    standing_ankle_height: f32,
    frame_seconds: f32,
) void {
    var earliest: u32 = 0;
    for (footholds) |*foothold| {
        while (foothold.first_frame > earliest) {
            const ankle: Vec = ankles[foothold.first_frame - 1];
            const way: Vec = overTheFloor(ankles[foothold.first_frame] - ankle);
            const heel_is_down: bool = ankle[1] < standing_ankle_height + heel_off_metres and
                length3(way) < rolling_ankle_speed * frame_seconds;
            if (!heel_is_down) {
                break;
            }
            foothold.first_frame -= 1;
        }
        earliest = foothold.last_frame + 1;
    }
}

// ------------------------------------------------------------------------------------------------------------------
// THE PREPARED TAKE (MM2; the plan's 7.2)
// ------------------------------------------------------------------------------------------------------------------

/// WHERE A DRAGGED POSE's LOOK AHEAD IS WORKED OUT (`BlendMode.lookahead_dragging`; F25).
pub const LookAhead = enum {
    /// AT THE STEP: the rows hold the pose itself, and the drag looks ahead along the very move each cursor makes in
    /// the step. It lands on the take exactly, at any length of step, and a cursor that stands still looks nowhere
    /// (F27).
    at_the_step,
    /// IN THE ROWS, flomo's way: each row holds the pose `lookahead_seconds` ahead of its frame, along the step to the
    /// NEXT frame. The drag then follows the step ahead of the one it makes: it smooths the motion, a runner's joints
    /// by 11 mm on average, 19 cm at worst.
    in_the_rows,
};

/// HOW A TAKE IS PREPARED (`prepareTake`): its anchor and aim, how long a cursor started on a frame must be able to
/// play (which frames are legal, `frameIsLegal`), and how far ahead a dragged pose looks (flomo's 0.07 s), and where.
/// The takes of one database look ahead alike.
pub const TakePreparation = struct {
    anchor: AnchorSettings = .flomo,
    aim_from: AimSource = .head_to_right_hand,
    segment_seconds: f32 = 0.3,
    lookahead_seconds: f32 = 0.07,
    look_ahead: LookAhead = .at_the_step,
};

/// A stretch of a take's frames: from `first` up to `end`, which is not in it.
pub const FrameRange = struct {
    first: usize,
    end: usize,
};

/// HOW A TAKE's ROWS ARE READ IN A MIRROR, its left side for its right (`rowMirrorOf`; idea 12 of
/// `motion_matching_better_plan.md`): each number of a mirrored row is one of the take's own, kept or turned round. So
/// the mirror image of a capture is played with no copy of it (`RowPlace`), and is found by the mirror image of the
/// query (`FeatureInputs.mirrored`).
pub const RowMirror = struct {
    /// For each column of a mirrored row: the take's column that it is read from, and its sign, 1 or -1.
    columns: []u32,
    signs: []f32,

    pub fn deinit(mirror: *RowMirror, gpa: Allocator) void {
        gpa.free(mirror.columns);
        gpa.free(mirror.signs);
        mirror.* = undefined;
    }

    /// Whether it has a column that a row has for each of the row's `width`: a cursor reads through it without asking
    /// (`readDropReading`).
    fn isWhole(mirror: RowMirror, width: usize) bool {
        const has_every_column: bool = mirror.columns.len == width and mirror.signs.len == width;
        if (!has_every_column) {
            return false;
        }
        for (mirror.columns) |column| {
            const is_in_the_row: bool = column < width;
            if (!is_in_the_row) {
                return false;
            }
        }
        return true;
    }
};

/// A TAKE PREPARED FOR THE DATABASE (`prepareTake`, the plan's 7.2): what a cursor plays - each frame's segment row -
/// and what the feature rows are gathered from - the anchor, its motion, the head and the toes' velocities in its
/// frame - with the skeleton and its roles. The poses are not kept: a change of feature settings gathers the rows
/// again from these (`featuresOfTake`), without the take.
pub const PreparedTake = struct {
    skeleton: character_flow.Skeleton,
    roles: TakeRoles,
    frame_count: usize,
    frame_seconds: f32,
    preparation: TakePreparation,
    anchor: AnchorTrack,
    motion: AnchorMotion,
    /// The head in the anchor's frame, frame by frame.
    head_positions: []Vec,
    /// The toes' velocities in the anchor's frame (`toeVelocitiesAtFrame`, D9), the left then the right.
    toe_velocities: [2][]Vec,
    /// The parts its body's weight is in, its centre of mass, and where its feet stand, the left then the right.
    parts: [body_part_count]BodyPart,
    centre: CentreTrack,
    footholds: [2][]Foothold,
    /// How high a toe joint is over the floor on a foot that stands, and an ankle over one that stands flat.
    standing_toe_height: f32,
    standing_ankle_height: f32,
    /// Each frame's segment row (`segmentRowsOfTake`), `segmentRowWidth(skeleton.jointCount())` numbers each.
    segment_rows: []f32,
    /// The take without the binding pose it may open or close on (`framesOfMotion`; F19).
    motion_frames: FrameRange,
    /// How its rows are read in a mirror; null where it has no mirror image to play (`rowMirrorOf`).
    row_mirror: ?RowMirror = null,

    pub fn deinit(prepared: *PreparedTake, gpa: Allocator) void {
        prepared.skeleton.deinit(gpa);
        prepared.anchor.deinit(gpa);
        prepared.motion.deinit(gpa);
        gpa.free(prepared.head_positions);
        gpa.free(prepared.toe_velocities[0]);
        gpa.free(prepared.toe_velocities[1]);
        prepared.centre.deinit(gpa);
        gpa.free(prepared.footholds[0]);
        gpa.free(prepared.footholds[1]);
        gpa.free(prepared.segment_rows);
        if (prepared.row_mirror) |*mirror| {
            mirror.deinit(gpa);
        }
        prepared.* = undefined;
    }
};

// ------------------------------------------------------------------------------------------------------------------
// THE FEATURES (MM2; the plan's 2.2 and 7.1)
// ------------------------------------------------------------------------------------------------------------------

/// THE KINDS OF FEATURE: twelve in flomo's order (`FeatureType`, definitions.h:112) and one of our own - the order of a
/// feature row. THE SUPPORT is what a body moves on: which feet stand, where they are from its centre of mass, and how
/// fast that goes (`Support`).
pub const FeatureKind = enum(u8) {
    toe_position,
    toe_velocity,
    toe_position_difference,
    future_velocity,
    future_velocity_clamped,
    future_speed,
    past_position,
    future_aim_direction,
    future_aim_velocity,
    head_to_slowest_toe,
    head_to_toe_average,
    future_acceleration_clamped,
    support,
};

pub const feature_kind_count: usize = @typeInfo(FeatureKind).@"enum".field_names.len;
/// How many of them flomo has.
const flomo_kind_count: usize = 12;

/// The most future times a row looks at.
pub const max_future_points: usize = 4;

const support_width: usize = 10;

/// The widest a feature row can be: every kind, every future point.
pub const max_row_width: usize = 16 + 10 * max_future_points + support_width;

/// WHAT A FEATURE ROW HOLDS (the plan's 2.2): each kind's weight - a kind weighted 0 is left out of the row, as flomo's
/// `IsFeatureEnabled` leaves it - the future times the trajectory kinds look at, and how far back the past position
/// is. The defaults are Simon's tuning (`flomo_config.json`): 34 numbers.
pub const FeatureSettings = struct {
    weights: [feature_kind_count]f32 = .{ 0, 1.3, 1.3, 0, 0.8, 0.2, 0.1, 0.6, 0.1, 0, 0.1, 0.6, 0 },
    future_seconds: [max_future_points]f32 = .{ 0.2, 0.4, 0.8, 0 },
    future_count: usize = 3,
    past_seconds: f32 = 0.1,

    /// Whether `kind` has a place in the row.
    pub fn includes(settings: FeatureSettings, kind: FeatureKind) bool {
        return settings.weights[@backingInt(kind)] > 0;
    }

    /// How many numbers `kind` writes, whether the row includes it or not.
    pub fn widthOf(settings: FeatureSettings, kind: FeatureKind) usize {
        return switch (kind) {
            .toe_position, .toe_velocity => 4,
            .toe_position_difference, .past_position, .head_to_slowest_toe, .head_to_toe_average => 2,
            .support => support_width,
            .future_velocity,
            .future_velocity_clamped,
            .future_aim_direction,
            .future_acceleration_clamped,
            => 2 * settings.future_count,
            .future_speed, .future_aim_velocity => settings.future_count,
        };
    }

    /// How many numbers a row holds.
    pub fn rowWidth(settings: FeatureSettings) usize {
        var width: usize = 0;
        for (0..feature_kind_count) |kind_index| {
            const kind: FeatureKind = @fromBackingInt(@intCast(kind_index));
            if (settings.includes(kind)) {
                width += settings.widthOf(kind);
            }
        }
        return width;
    }
};

/// The kind of each column of a row under `settings`, into `out_kinds` (`settings.rowWidth()` of them).
pub fn columnKinds(settings: FeatureSettings, out_kinds: []FeatureKind) void {
    assertf(out_kinds.len == settings.rowWidth(), @src(), "columnKinds: {d} for a row of {d}", .{
        out_kinds.len,
        settings.rowWidth(),
    });
    var column: usize = 0;
    for (0..feature_kind_count) |kind_index| {
        const kind: FeatureKind = @fromBackingInt(@intCast(kind_index));
        if (!settings.includes(kind)) {
            continue;
        }
        for (0..settings.widthOf(kind)) |_| {
            out_kinds[column] = kind;
            column += 1;
        }
    }
}

/// `vector`, seen from the anchor, as a mirror between the body's two sides shows it: across the plane x = 0.
fn inTheMirror(vector: Vec) Vec {
    return vec(-vector[0], vector[1], vector[2]);
}

/// WHAT A BODY MOVES ON (`FeatureKind.support`), in its anchor's frame: whether each foot stands, the left then the
/// right, where its toe then is over the floor from the centre of mass, and how fast that goes, up and down too - which
/// tells a body that has just jumped from one that is about to land.
pub const Support = struct {
    stands: [2]bool,
    places: [2]Vec,
    velocity: Vec,
    /// Whether it runs, 0 to 1 (`CentreTrack.runs`).
    runs: f32,

    /// As the numbers of a feature row, all of them metres: a foot that stands where the other's is in the air counts
    /// half a metre, and so does a run where the other walks; a speed counts what a body at that speed goes on for
    /// before a foot under it has stopped it.
    fn write(support: Support, out_numbers: []f32) void {
        const metres_for_a_foot: f32 = 0.5;
        const seconds_to_stop: f32 = 0.31;
        for (support.stands, support.places, 0..) |stands, place, side| {
            const numbers: *[3]f32 = out_numbers[3 * side ..][0..3];
            numbers.* = if (stands) .{ metres_for_a_foot, place[0], place[2] } else @splat(0);
        }
        const way: Vec = support.velocity * splat(seconds_to_stop);
        out_numbers[6..][0..4].* = .{ way[0], way[1], way[2], support.runs * metres_for_a_foot };
    }
};

/// EVERYTHING A FEATURE ROW IS MADE OF, IN THE ANCHOR's FRAME (the plan's 7.1): gathered from the take for the database
/// (`featureInputsOfFrame`), from the controller's pose, cursors and plans for the query - and turned into a row by
/// the one `writeFeatureRow`, so the two can never be measured differently (F3).
pub const FeatureInputs = struct {
    /// The left toe, then the right.
    toe_positions: [2]Vec,
    support: Support,
    /// Their velocities: one central difference in the anchor's frame (D9).
    toe_velocities: [2]Vec,
    head_position: Vec,
    /// Where the anchor stood `FeatureSettings.past_seconds` ago.
    past_anchor_position: Vec,
    /// At each future time: the anchor's velocity and acceleration on the floor, the aim on the floor, its yaw rate.
    future_velocities: [max_future_points]Vec,
    future_accelerations: [max_future_points]Vec,
    future_aim_directions: [max_future_points]Vec,
    future_aim_rates: [max_future_points]f32,

    /// THE SAME IN A MIRROR: the left toe for the right one, and what goes to one side going to the other. The row
    /// written from it is as far from a take's row as the inputs' own row is from that row's mirror image: each number
    /// has its image among those of its kind, which have one spread (`FeatureNormalisation`).
    pub fn mirrored(inputs: FeatureInputs) FeatureInputs {
        var image: FeatureInputs = undefined;
        for (0..2) |side| {
            image.toe_positions[side] = inTheMirror(inputs.toe_positions[1 - side]);
            image.toe_velocities[side] = inTheMirror(inputs.toe_velocities[1 - side]);
        }
        image.support = .{
            .stands = .{ inputs.support.stands[1], inputs.support.stands[0] },
            .places = .{ inTheMirror(inputs.support.places[1]), inTheMirror(inputs.support.places[0]) },
            .velocity = inTheMirror(inputs.support.velocity),
            .runs = inputs.support.runs,
        };
        image.head_position = inTheMirror(inputs.head_position);
        image.past_anchor_position = inTheMirror(inputs.past_anchor_position);
        for (0..max_future_points) |point| {
            image.future_velocities[point] = inTheMirror(inputs.future_velocities[point]);
            image.future_accelerations[point] = inTheMirror(inputs.future_accelerations[point]);
            image.future_aim_directions[point] = inTheMirror(inputs.future_aim_directions[point]);
            image.future_aim_rates[point] = -inputs.future_aim_rates[point];
        }
        return image;
    }
};

/// How much a body runs that goes at `speed`, in m/s, or is asked to: people walk up to about 2 m/s, and run from
/// there.
fn runsAt(speed: f32) f32 {
    return smootherStep01((speed - 1.9) / 0.5);
}

/// The fastest a clamped future velocity may be, in m/s (flomo's `MaxFutureVelClampedMag`).
const clamped_velocity_limit: f32 = 1;
/// An acceleration below this, in m/s^2, counts as none (flomo's `accelDeadZone`).
const acceleration_dead_zone: f32 = 1;
/// The largest acceleration a feature gives, in m/s^2 (flomo's `accelMaxMag`).
const acceleration_cap: f32 = 3;

/// A floor acceleration as flomo's FutureAccelClamped writes it: nothing inside the dead zone; outside it, its length
/// remapped from [dead zone, ...) onto [0, ...) at a slope that would reach the cap at the cap, and capped there.
fn clampedAcceleration(acceleration: Vec) Vec {
    const magnitude: f32 = length3(acceleration);
    const inside_the_dead_zone: bool = magnitude <= acceleration_dead_zone;
    if (inside_the_dead_zone) {
        return splat(0);
    }
    const remap_slope: f32 = acceleration_cap / (acceleration_cap - acceleration_dead_zone);
    const remapped: f32 = @min((magnitude - acceleration_dead_zone) * remap_slope, acceleration_cap);
    return acceleration * splat(remapped / magnitude);
}

/// A FEATURE ROW FROM ITS INPUTS: each kind the settings include, in `FeatureKind`'s order, written as flomo's
/// `ComputeRawFeaturesForFrame` writes it (anim_database.h:935) - x then z for a direction on the floor; the clamped
/// velocity no faster than 1 m/s; the slowest toe the toes' positions weighted each by the OTHER's speed; the clamped
/// acceleration through its dead zone and cap. `out_row` holds `settings.rowWidth()` numbers.
pub fn writeFeatureRow(
    settings: FeatureSettings,
    inputs: FeatureInputs,
    out_row: []f32,
) void {
    assertf(out_row.len == settings.rowWidth(), @src(), "writeFeatureRow: {d} numbers for a row of {d}", .{
        out_row.len,
        settings.rowWidth(),
    });
    const left: Vec = inputs.toe_positions[0];
    const right: Vec = inputs.toe_positions[1];
    const points: usize = settings.future_count;
    var column: usize = 0;
    for (0..feature_kind_count) |kind_index| {
        const kind: FeatureKind = @fromBackingInt(@intCast(kind_index));
        if (!settings.includes(kind)) {
            continue;
        }
        switch (kind) {
            .support => {
                inputs.support.write(out_row[column..][0..support_width]);
                column += support_width;
            },
            .toe_position => {
                for ([_]Vec{ left, right }) |toe| {
                    out_row[column] = toe[0];
                    out_row[column + 1] = toe[2];
                    column += 2;
                }
            },
            .toe_velocity => {
                for (inputs.toe_velocities) |velocity| {
                    out_row[column] = velocity[0];
                    out_row[column + 1] = velocity[2];
                    column += 2;
                }
            },
            .toe_position_difference => {
                out_row[column] = left[0] - right[0];
                out_row[column + 1] = left[2] - right[2];
                column += 2;
            },
            .future_velocity => {
                for (inputs.future_velocities[0..points]) |velocity| {
                    out_row[column] = velocity[0];
                    out_row[column + 1] = velocity[2];
                    column += 2;
                }
            },
            .future_velocity_clamped => {
                for (inputs.future_velocities[0..points]) |velocity| {
                    const speed: f32 = length3(velocity);
                    const too_fast: bool = speed > clamped_velocity_limit;
                    const clamped: Vec = if (too_fast) velocity * splat(clamped_velocity_limit / speed) else velocity;
                    out_row[column] = clamped[0];
                    out_row[column + 1] = clamped[2];
                    column += 2;
                }
            },
            .future_speed => {
                for (inputs.future_velocities[0..points]) |velocity| {
                    out_row[column] = length3(velocity);
                    column += 1;
                }
            },
            .past_position => {
                out_row[column] = inputs.past_anchor_position[0];
                out_row[column + 1] = inputs.past_anchor_position[2];
                column += 2;
            },
            .future_aim_direction => {
                for (inputs.future_aim_directions[0..points]) |direction| {
                    out_row[column] = direction[0];
                    out_row[column + 1] = direction[2];
                    column += 2;
                }
            },
            .future_aim_velocity => {
                for (inputs.future_aim_rates[0..points]) |rate| {
                    out_row[column] = rate;
                    column += 1;
                }
            },
            .head_to_slowest_toe => {
                const left_speed: f32 = length3(inputs.toe_velocities[0]);
                const right_speed: f32 = length3(inputs.toe_velocities[1]);
                const total_speed: f32 = left_speed + right_speed;
                const both_still: bool = total_speed < 1.0e-6;
                const left_weight: f32 = if (both_still) 0.5 else right_speed / total_speed;
                const right_weight: f32 = if (both_still) 0.5 else left_speed / total_speed;
                const slowest_toe: Vec = left * splat(left_weight) + right * splat(right_weight);
                const head_to_toe: Vec = slowest_toe - inputs.head_position;
                out_row[column] = head_to_toe[0];
                out_row[column + 1] = head_to_toe[2];
                column += 2;
            },
            .head_to_toe_average => {
                const average_toe: Vec = (left + right) * splat(0.5);
                const head_to_toe: Vec = average_toe - inputs.head_position;
                out_row[column] = head_to_toe[0];
                out_row[column + 1] = head_to_toe[2];
                column += 2;
            },
            .future_acceleration_clamped => {
                for (inputs.future_accelerations[0..points]) |acceleration| {
                    const clamped: Vec = clampedAcceleration(acceleration);
                    out_row[column] = clamped[0];
                    out_row[column + 1] = clamped[2];
                    column += 2;
                }
            },
        }
    }
}

/// The frame `seconds` from `frame` (negative: before it), rounded to the nearest frame as flomo rounds it - half a
/// frame up - and kept inside the take.
fn frameAtSeconds(
    frame: usize,
    seconds: f32,
    frame_seconds: f32,
    frame_count: usize,
) usize {
    const frames_away: usize = @trunc(@abs(seconds) / frame_seconds + 0.5);
    const is_before: bool = seconds < 0;
    const unclamped: usize = if (is_before) frame -| frames_away else frame + frames_away;
    return @min(unclamped, frame_count - 1);
}

/// A position or velocity in the world, on the floor - its y dropped - and turned into the anchor's frame.
fn intoAnchorFrame(vector: Vec, yaw: f32) Vec {
    return rotateAboutYUp(vec(vector[0], 0, vector[2]), -yaw);
}

/// THE TOES' VELOCITIES AT A FRAME, the left then the right, in the anchor's frame: one central difference (D9 - the
/// feature rows, the segment rows and the query all read this one definition; flomo's database read a backward one
/// for its features and a forward one for its segments, F3), the take's first and last frames taking the one-sided
/// difference, and a take of one frame none.
fn toeVelocitiesAtFrame(
    poses: TakePoses,
    roles: TakeRoles,
    anchor: AnchorTrack,
    frame: usize,
    frame_seconds: f32,
) [2]Vec {
    const before: usize = frame -| 1;
    const after: usize = @min(frame + 1, poses.frame_count - 1);
    const spanned_seconds: f32 = _f32(after - before) * frame_seconds;
    const has_a_span: bool = after > before;
    var velocities: [2]Vec = undefined;
    for (roles.legs, &velocities) |leg, *velocity| {
        const travelled: Vec = poses.global_positions[poses.at(after, leg.toe)] -
            poses.global_positions[poses.at(before, leg.toe)];
        const world_velocity: Vec = if (has_a_span) travelled / splat(spanned_seconds) else splat(0);
        velocity.* = rotateAboutYUp(world_velocity, -anchor.yaws[frame]);
    }
    return velocities;
}

/// The first of `footholds`, which come one after another, whose `edge` is at `frame_position` or after it.
fn firstFoothold(
    footholds: []const Foothold,
    comptime edge: enum { first_frame, last_frame },
    frame_position: f32,
) ?Foothold {
    var first: usize = 0;
    var end: usize = footholds.len;
    while (first < end) {
        const middle: usize = (first + end) / 2;
        const is_before: bool = _f32(@field(footholds[middle], @tagName(edge))) < frame_position;
        if (is_before) {
            first = middle + 1;
        } else {
            end = middle;
        }
    }
    return if (first < footholds.len) footholds[first] else null;
}

/// What the body of a take moves on at `frame`.
fn supportOfFrame(prepared: PreparedTake, frame: usize) Support {
    const yaw: f32 = prepared.anchor.yaws[frame];
    const centre: Vec = overTheFloor(prepared.centre.positions[frame]);
    var support: Support = .{
        .stands = @splat(false),
        .places = @splat(splat(0)),
        .velocity = rotateAboutYUp(prepared.centre.velocities[frame], -yaw),
        .runs = prepared.centre.runs[frame],
    };
    for (&support.stands, &support.places, prepared.footholds) |*stands, *place, footholds| {
        const foothold: Foothold = firstFoothold(footholds, .last_frame, _f32(frame)) orelse continue;
        stands.* = foothold.first_frame <= frame;
        place.* = rotateAboutYUp(overTheFloor(foothold.place) - centre, -yaw);
    }
    return support;
}

/// THE DATABASE's FEATURE INPUTS AT A FRAME (the plan's 7.1), gathered from a prepared take as flomo's database
/// measures them - but for the toes' velocities, the central difference the take was prepared with (D9; flomo's
/// database takes a backward one, F3). Future and past frames are rounded as flomo rounds them and kept inside the
/// take.
pub fn featureInputsOfFrame(
    prepared: PreparedTake,
    settings: FeatureSettings,
    frame: usize,
) FeatureInputs {
    const frame_count: usize = prepared.frame_count;
    const frame_seconds: f32 = prepared.frame_seconds;
    const anchor: AnchorTrack = prepared.anchor;
    const motion: AnchorMotion = prepared.motion;
    const yaw: f32 = anchor.yaws[frame];
    const anchor_position: Vec = anchor.positions[frame];
    var inputs: FeatureInputs = undefined;
    inputs.toe_positions = .{ motion.toe_positions[0][frame], motion.toe_positions[1][frame] };
    inputs.toe_velocities = .{ prepared.toe_velocities[0][frame], prepared.toe_velocities[1][frame] };
    inputs.support = supportOfFrame(prepared, frame);
    inputs.head_position = prepared.head_positions[frame];
    const past_frame: usize = frameAtSeconds(frame, -settings.past_seconds, frame_seconds, frame_count);
    inputs.past_anchor_position = rotateAboutYUp(anchor.positions[past_frame] - anchor_position, -yaw);
    for (0..max_future_points) |point| {
        const is_used: bool = point < settings.future_count;
        const future_frame: usize = if (is_used)
            frameAtSeconds(frame, settings.future_seconds[point], frame_seconds, frame_count)
        else
            frame;
        inputs.future_velocities[point] = intoAnchorFrame(motion.velocities[future_frame], yaw);
        inputs.future_accelerations[point] = intoAnchorFrame(motion.accelerations[future_frame], yaw);
        inputs.future_aim_directions[point] = rotateAboutYUp(motion.aim_directions[future_frame], -yaw);
        inputs.future_aim_rates[point] = motion.aim_yaw_rates[future_frame];
    }
    return inputs;
}

/// EVERY FRAME's FEATURE ROW of a prepared take, row after row (`settings.rowWidth()` numbers each), into
/// `out_rows`.
pub fn writeFeatureRowsOfTake(
    prepared: PreparedTake,
    settings: FeatureSettings,
    out_rows: []f32,
) void {
    const width: usize = settings.rowWidth();
    assertf(out_rows.len == prepared.frame_count * width, @src(), "writeFeatureRowsOfTake: {d} for {d} rows", .{
        out_rows.len,
        prepared.frame_count,
    });
    for (0..prepared.frame_count) |frame| {
        const inputs: FeatureInputs = featureInputsOfFrame(prepared, settings, frame);
        writeFeatureRow(settings, inputs, out_rows[frame * width ..][0..width]);
    }
}

/// EVERY FRAME's FEATURE ROW of a prepared take (`writeFeatureRowsOfTake`), the caller's.
pub fn featuresOfTake(
    gpa: Allocator,
    prepared: PreparedTake,
    settings: FeatureSettings,
) ![]f32 {
    const rows: []f32 = try gpa.alloc(f32, prepared.frame_count * settings.rowWidth());
    writeFeatureRowsOfTake(prepared, settings, rows);
    return rows;
}

// ------------------------------------------------------------------------------------------------------------------
// THE NORMALISATION AND THE LEGAL FRAMES (MM2; the plan's 2.3 and 7.2, F5)
// ------------------------------------------------------------------------------------------------------------------

/// HOW FEATURE ROWS ARE MADE COMPARABLE (`normalisationOfFeatures`), as flomo's database makes them (anim_database.h
/// :2447-2525): each column's mean, and one spread per KIND - the standard deviation pooled over all its columns - so
/// a kind's directions keep their proportions. A row is normalised as (x - mean) / its kind's spread, times its kind's
/// weight (`normaliseRow`).
pub const FeatureNormalisation = struct {
    means: []f32,
    /// Each kind's pooled standard deviation; 1 for a kind no column holds, or one that never varies.
    kind_deviations: [feature_kind_count]f32,

    /// `raw` normalised and weighted into `out_normalised`, column by column - for the database's rows and the
    /// query alike.
    pub fn normaliseRow(
        normalisation: FeatureNormalisation,
        settings: FeatureSettings,
        raw: []const f32,
        out_normalised: []f32,
    ) void {
        var kinds: [max_row_width]FeatureKind = undefined;
        const width: usize = settings.rowWidth();
        columnKinds(settings, kinds[0..width]);
        for (raw, out_normalised, normalisation.means, kinds[0..width]) |value, *normalised, mean, kind| {
            const kind_index: usize = @backingInt(kind);
            const spread_out: f32 = (value - mean) / normalisation.kind_deviations[kind_index];
            normalised.* = spread_out * settings.weights[kind_index];
        }
    }

    pub fn deinit(normalisation: *FeatureNormalisation, gpa: Allocator) void {
        gpa.free(normalisation.means);
        normalisation.* = undefined;
    }
};

/// THE NORMALISATION OF A DATABASE's FEATURE ROWS (`rows`: `settings.rowWidth()` numbers each, every take's rows one
/// after the other): the means and the pooled spreads, summed in f64 as flomo sums them. The normalisation is the
/// caller's (`FeatureNormalisation.deinit`).
pub fn normalisationOfFeatures(
    gpa: Allocator,
    settings: FeatureSettings,
    rows: []const f32,
) !FeatureNormalisation {
    const width: usize = settings.rowWidth();
    const row_count: usize = rows.len / width;
    var kinds: [max_row_width]FeatureKind = undefined;
    columnKinds(settings, kinds[0..width]);
    const means: []f32 = try gpa.alloc(f32, width);
    for (means, 0..) |*mean, column| {
        var sum: f64 = 0;
        for (0..row_count) |row| {
            sum += rows[row * width + column];
        }
        mean.* = _f32(sum / _f64(row_count));
    }
    var squared_sums: [feature_kind_count]f64 = @splat(0);
    var counts: [feature_kind_count]usize = @splat(0);
    for (means, kinds[0..width], 0..) |mean, kind, column| {
        const kind_index: usize = @backingInt(kind);
        for (0..row_count) |row| {
            const difference: f64 = rows[row * width + column] - mean;
            squared_sums[kind_index] += difference * difference;
        }
        counts[kind_index] += row_count;
    }
    var kind_deviations: [feature_kind_count]f32 = @splat(1);
    for (&kind_deviations, squared_sums, counts) |*deviation, squared_sum, count| {
        if (count == 0) {
            continue;
        }
        const variance: f64 = squared_sum / _f64(count);
        const pooled: f32 = _f32(sqrt(variance));
        const ever_varies: bool = pooled >= 1.0e-8;
        deviation.* = if (ever_varies) pooled else 1;
    }
    return .{ .means = means, .kind_deviations = kind_deviations };
}

/// WHETHER A FRAME MAY BE SEARCHED FOR AND JUMPED TO (F5, decided by D9: one rule, from seconds): a full segment
/// (`segment_seconds`, what a cursor needs to play) and the farthest future time must fit ahead of it inside the take,
/// and the past time behind it - so no feature it is matched on was clamped to the take's ends.
pub fn frameIsLegal(
    settings: FeatureSettings,
    segment_seconds: f32,
    frame: usize,
    frame_count: usize,
    frame_seconds: f32,
) bool {
    var ahead_seconds: f32 = segment_seconds;
    for (settings.future_seconds[0..settings.future_count]) |seconds| {
        ahead_seconds = @max(ahead_seconds, seconds);
    }
    // a hair below each, so a time that is a whole number of frames is not pushed a frame further by rounding
    // (0.3 s at 60 fps is 18.0000005 frames in f32)
    const frames_needed_ahead: usize = @ceil(ahead_seconds / frame_seconds - 1.0e-4);
    const frames_needed_behind: usize = @ceil(settings.past_seconds / frame_seconds - 1.0e-4);
    const frames_ahead: usize = frame_count - 1 - frame;
    return frame >= frames_needed_behind and frames_ahead >= frames_needed_ahead;
}

/// Whether a search may land on `frame` of `prepared`: what its features and its segment need fits around it
/// (`frameIsLegal`), and it is motion, not a binding pose.
fn isSearchable(prepared: PreparedTake, features: FeatureSettings, frame: usize) bool {
    const is_motion: bool = frame >= prepared.motion_frames.first and frame < prepared.motion_frames.end;
    const segment_seconds: f32 = prepared.preparation.segment_seconds;
    return is_motion and
        frameIsLegal(features, segment_seconds, frame, prepared.frame_count, prepared.frame_seconds);
}

// ------------------------------------------------------------------------------------------------------------------
// THE SEGMENT ROWS (MM2; the plan's 7.2 - flomo's PoseFeatures)
// ------------------------------------------------------------------------------------------------------------------

/// How many of them are flomo's `PoseFeatures` (definitions.h:354), 6 j + 21 - 231 for Geno without fingers.
fn flomoRowWidth(joint_count: usize) usize {
    return 6 * joint_count + 21;
}

/// HOW MANY NUMBERS A SEGMENT ROW HOLDS (`segmentRowsOfTake`) for a skeleton of `joint_count` joints: those of flomo's
/// (`flomoRowWidth`), and three of the centre of mass.
pub fn segmentRowWidth(joint_count: usize) usize {
    return flomoRowWidth(joint_count) + 3;
}

/// Where each part of a segment row begins, after its 6 j numbers of rotations (`segmentRowsOfTake`): the root's
/// position, its velocity on the floor (x then z), the yaw rate, the toes' places, their velocities, the way on the
/// floor from the right toe to the left one (x then z), the difference of their speeds, how much faster than the root
/// the centre of mass goes over the floor as it sways from foot to foot (x then z), and how much a push from aside
/// speeds it up (`CentreTrack.stiffnesses`).
const segment_root_position_column: usize = 0;
const segment_root_velocity_column: usize = 3;
const segment_yaw_rate_column: usize = 5;
const segment_toe_positions_column: usize = 6;
const segment_toe_velocities_column: usize = 12;
const segment_way_between_toes_column: usize = 18;
const segment_toe_speed_difference_column: usize = 20;
const segment_sway_column: usize = 21;
const segment_stiffness_column: usize = 23;

/// Six numbers of two axes (`zm.twoAxis`) made orthonormal again, as flomo's `Rot6dNormalize` makes them after mixing:
/// the first axis made unit length, the second straightened against it and made unit length - exactly, where flomo
/// takes the fast inverse square root (math_utils.h:472, up to 0.18% off).
fn orthonormalTwoAxis(axes: [6]f32) [6]f32 {
    const first: Vec = normalize3(vec(axes[0], axes[1], axes[2]));
    const second: Vec = vec(axes[3], axes[4], axes[5]);
    const straightened: Vec = normalize3(second - first * splat(dot3(first, second)));
    return .{ first[0], first[1], first[2], straightened[0], straightened[1], straightened[2] };
}

/// `current` carried `lookahead_frames` frames ahead along its step to `next` - (1 - n) current + n next - as flomo
/// extrapolates its lookahead pose (the plan's F6).
fn lookaheadOf(current: Vec, next: Vec, lookahead_frames: f32) Vec {
    return current * splat(1 - lookahead_frames) + next * splat(lookahead_frames);
}

/// EVERY FRAME's SEGMENT ROW (`segmentRowWidth` numbers each), as flomo's database writes its `PoseFeatures`
/// (anim_database.h :1805-1906 and :2530-2590), `lookahead_seconds` ahead - flomo's 0.07, or 0 for the frame's own pose
/// (`LookAhead`):
///   * each joint's local rotation, as two axes, carried ahead - the root's, joint 0, taken from the anchor
///     (`AnchorMotion.hips_rotations`) - and made orthonormal again;
///   * the root's position from the anchor, carried ahead (F12 fixed);
///   * the root velocity on the floor carried ahead, and the yaw rate as it is;
///   * each toe's position from the anchor, carried ahead - each frame's in its own anchor's frame;
///   * each toe's velocity (`toeVelocitiesAtFrame`, D9), the toes' difference on the floor, and the difference of their
///     speeds on the floor;
///   * not flomo's: the velocity on the floor of the centre of mass, and how much a push from aside speeds it up
///     (`centreOfTake`), as they are.
/// A take's last frame has nothing ahead and carries nothing. The rows are the caller's.
pub fn segmentRowsOfTake(
    gpa: Allocator,
    take: character_flow.Take,
    poses: TakePoses,
    roles: TakeRoles,
    anchor: AnchorTrack,
    motion: AnchorMotion,
    centre: CentreTrack,
    lookahead_seconds: f32,
) ![]f32 {
    assertf(roles.hips == 0, @src(), "segmentRowsOfTake: the hips are joint {d}, not the root", .{roles.hips});
    const joint_count: usize = take.skeleton.jointCount();
    const frame_count: usize = take.frame_count;
    const frame_seconds: f32 = take.frame_seconds;
    const width: usize = segmentRowWidth(joint_count);
    const rows: []f32 = try gpa.alloc(f32, frame_count * width);
    const lookahead_frames: f32 = lookahead_seconds / frame_seconds;
    for (0..frame_count) |frame| {
        const has_a_next_frame: bool = frame + 1 < frame_count;
        const next: usize = if (has_a_next_frame) frame + 1 else frame;
        const carried: f32 = if (has_a_next_frame) lookahead_frames else 0;
        const row: []f32 = rows[frame * width ..][0..width];
        for (0..joint_count) |joint| {
            const is_the_root: bool = joint == 0;
            const rotation_now: Quat = if (is_the_root)
                motion.hips_rotations[frame]
            else
                take.local_rotations[take.at(frame, joint)];
            const rotation_next: Quat = if (is_the_root)
                motion.hips_rotations[next]
            else
                take.local_rotations[take.at(next, joint)];
            const axes_now: [6]f32 = twoAxis(rotation_now);
            const axes_next: [6]f32 = twoAxis(rotation_next);
            var carried_axes: [6]f32 = undefined;
            for (&carried_axes, axes_now, axes_next) |*axis_number, now, ahead| {
                axis_number.* = now * (1 - carried) + ahead * carried;
            }
            @memcpy(row[6 * joint ..][0..6], &orthonormalTwoAxis(carried_axes));
        }
        var column: usize = 6 * joint_count;
        const root_position: Vec = lookaheadOf(motion.hips_positions[frame], motion.hips_positions[next], carried);
        @memcpy(row[column..][0..3], &[3]f32{ root_position[0], root_position[1], root_position[2] });
        column += 3;
        const root_velocity: Vec = lookaheadOf(motion.root_velocities[frame], motion.root_velocities[next], carried);
        row[column] = root_velocity[0];
        row[column + 1] = root_velocity[2];
        row[column + 2] = motion.yaw_rates[frame];
        column += 3;
        for (motion.toe_positions) |toe_positions| {
            const toe: Vec = lookaheadOf(toe_positions[frame], toe_positions[next], carried);
            @memcpy(row[column..][0..3], &[3]f32{ toe[0], toe[1], toe[2] });
            column += 3;
        }
        const toe_velocities: [2]Vec = toeVelocitiesAtFrame(poses, roles, anchor, frame, frame_seconds);
        for (toe_velocities) |velocity| {
            @memcpy(row[column..][0..3], &[3]f32{ velocity[0], velocity[1], velocity[2] });
            column += 3;
        }
        const left_toe: Vec = motion.toe_positions[0][frame];
        const right_toe: Vec = motion.toe_positions[1][frame];
        row[column] = left_toe[0] - right_toe[0];
        row[column + 1] = left_toe[2] - right_toe[2];
        const left_speed: f32 = length3(vec(toe_velocities[0][0], 0, toe_velocities[0][2]));
        const right_speed: f32 = length3(vec(toe_velocities[1][0], 0, toe_velocities[1][2]));
        row[column + 2] = @abs(left_speed - right_speed);
        column += 3;
        const sway: Vec = rotateAboutYUp(centre.velocities[frame] - motion.velocities[frame], -anchor.yaws[frame]);
        row[column] = sway[0];
        row[column + 1] = sway[2];
        row[column + 2] = centre.stiffnesses[frame];
        column += 3;
        assertf(column == width, @src(), "segmentRowsOfTake: wrote {d} of {d}", .{ column, width });
    }
    return rows;
}

/// Whether two joints' names are one name on the body's two sides: the same but that the one has "Left" where the other
/// has "Right", or an L where the other has an R (`L_Wrist_End`, `lThigh`).
fn areNamesOfTwoSides(name: []const u8, other_name: []const u8) bool {
    const shorter_length: usize = @min(name.len, other_name.len);
    var same_at_the_start: usize = 0;
    while (same_at_the_start < shorter_length and name[same_at_the_start] == other_name[same_at_the_start]) {
        same_at_the_start += 1;
    }
    var same_at_the_end: usize = 0;
    while (same_at_the_end < shorter_length - same_at_the_start and
        name[name.len - 1 - same_at_the_end] == other_name[other_name.len - 1 - same_at_the_end])
    {
        same_at_the_end += 1;
    }
    const own_part: []const u8 = name[same_at_the_start .. name.len - same_at_the_end];
    const other_part: []const u8 = other_name[same_at_the_start .. other_name.len - same_at_the_end];
    // "Left" and "Right" both end in a t, which is then among what is the same
    const left_parts = [_][]const u8{ "Lef", "lef", "LEF", "L", "l" };
    const right_parts = [_][]const u8{ "Righ", "righ", "RIGH", "R", "r" };
    for (left_parts, right_parts) |left, right| {
        const are_left_and_right: bool = eql(u8, own_part, left) and eql(u8, other_part, right);
        const are_right_and_left: bool = eql(u8, own_part, right) and eql(u8, other_part, left);
        if (are_left_and_right or are_right_and_left) {
            return true;
        }
    }
    return false;
}

/// EACH JOINT's PARTNER ON THE BODY's OTHER SIDE, into `out_partners`: the joint of that name there
/// (`areNamesOfTwoSides`) which hangs from the parent's own partner - and where there is none, as for the spine, the
/// joint itself. Returns whether every joint then hangs from its parent in the mirror too: not where one side has a
/// joint that the other has not, a rifle in a hand.
fn findPartners(skeleton: character_flow.Skeleton, out_partners: []usize) bool {
    const parents: []const i32 = skeleton.parents;
    for (skeleton.names, parents, 0..) |name, parent, joint| {
        out_partners[joint] = joint;
        const is_the_root: bool = parent < 0;
        if (is_the_root) {
            continue;
        }
        // parents come before their children, so this one's partner is known
        const parent_across: i32 = _i32(out_partners[_usize(parent)]);
        for (skeleton.names, parents, 0..) |other_name, other_parent, other| {
            const hangs_across: bool = other_parent == parent_across;
            if (hangs_across and areNamesOfTwoSides(name, other_name)) {
                out_partners[joint] = other;
                break;
            }
        }
        const hangs_from_it: bool = parents[out_partners[joint]] == parent_across;
        if (!hangs_from_it) {
            return false;
        }
    }
    return true;
}

/// A bone may end this share of a leg's length from where the mirror has its partner's: the two sides of a body as it
/// was measured for a capture are not quite alike. The worst of Geno's is a hand's, 19 mm on a leg of 0.86 m.
const mirror_misfit_share: f32 = 0.1;

/// WHICH OF A JOINT's OWN AXES THE MIRROR TURNS ROUND, as the signs of the three - the same ones for every joint of
/// `skeleton`, whose `partners` are `findPartners`'s: those under which each bone, as its parent sees it, lies as its
/// partner's does. Three signs whose product is -1: with the mirror's own they make a rotation again. Null where under
/// no such signs every bone ends within `most_misfit` of its partner.
fn ownAxesInTheMirror(
    skeleton: character_flow.Skeleton,
    partners: []const usize,
    most_misfit: f32,
) ?[3]f32 {
    const candidates = [_][3]f32{ .{ -1, 1, 1 }, .{ 1, -1, 1 }, .{ 1, 1, -1 }, .{ -1, -1, -1 } };
    var best: ?[3]f32 = null;
    var least_misfit: f32 = most_misfit;
    for (candidates) |signs| {
        var worst: f32 = 0;
        for (skeleton.offsets[1..], partners[1..]) |offset, partner| {
            const in_the_mirror: Vec = offset * vec(signs[0], signs[1], signs[2]);
            worst = @max(worst, length3(in_the_mirror - skeleton.offsets[partner]));
        }
        const fits_best: bool = worst < least_misfit;
        if (fits_best) {
            best = signs;
            least_misfit = worst;
        }
    }
    return best;
}

/// HOW THE ROWS OF A TAKE ON `skeleton` ARE READ IN A MIRROR (`RowMirror`): the mirror stands along the way the anchor
/// faces, between the body's two sides. With p a joint's partner on the other side (`findPartners`), R a global
/// rotation seen from the anchor, L one in the parent's frame, S = diag(-1, 1, 1) the mirror and M the joints' own axes
/// that it turns round (`ownAxesInTheMirror`):
///
///     R' = S R_p M        so        L' = M L_p M,   and the root's, whose parent is the anchor,   L' = S L_p M
///
/// a row's two axes of a joint are then its partner's, each number with a sign of its own; what is in the anchor's
/// frame has its x turned round, the toes' left and right exchanged, and the root turns the other way.
///
/// Null for a body with no mirror image to play: one side has a joint that the other has not, the bones do not match,
/// or the hips or the head would face another way than their roles say. And for a take that is read by its RIGHT HAND,
/// for its aim or its anchor: in a mirror the rifle is in the left one.
fn rowMirrorOf(
    gpa: Allocator,
    skeleton: character_flow.Skeleton,
    roles: TakeRoles,
    preparation: TakePreparation,
) Allocator.Error!?RowMirror {
    const anchor: AnchorSettings = preparation.anchor;
    const anchor_reads_the_hand: bool = anchor.facing_from == .head_to_right_hand or
        (anchor.facing_share != 0 and anchor.facing_toward == .head_to_right_hand);
    const is_read_by_the_hand: bool = preparation.aim_from == .head_to_right_hand or anchor_reads_the_hand;
    if (is_read_by_the_hand) {
        return null;
    }
    const joint_count: usize = skeleton.jointCount();
    const partners: []usize = try gpa.alloc(usize, joint_count);
    defer gpa.free(partners);
    const hangs_alike: bool = findPartners(skeleton, partners);
    if (!hangs_alike) {
        return null;
    }
    const leg: LegJoints = roles.legs[0];
    const leg_length: f32 = length3(skeleton.offsets[leg.shin]) + length3(skeleton.offsets[leg.foot]);
    const own: [3]f32 = ownAxesInTheMirror(skeleton, partners, mirror_misfit_share * leg_length) orelse return null;
    for ([_]Vec{ roles.hips_forward, roles.hips_up, roles.head_forward }) |direction| {
        const degrees_off: f32 = 20;
        const in_the_mirror: Vec = direction * vec(own[0], own[1], own[2]);
        const stays: bool = dot3(in_the_mirror, direction) > cosRad(radFromDeg(degrees_off));
        if (!stays) {
            return null;
        }
    }

    const width: usize = segmentRowWidth(joint_count);
    const columns: []u32 = try gpa.alloc(u32, width);
    errdefer gpa.free(columns);
    const signs: []f32 = try gpa.alloc(f32, width);
    for (partners, 0..) |partner, joint| {
        const is_the_root: bool = joint == 0;
        const of_the_parent: [3]f32 = if (is_the_root) .{ -1, 1, 1 } else own;
        // the turned x axis, then the turned y axis
        for (own[0..2], 0..) |of_the_axis, axis| {
            for (of_the_parent, 0..) |of_the_number, number| {
                const place: usize = 3 * axis + number;
                columns[6 * joint + place] = _u32(6 * partner + place);
                signs[6 * joint + place] = of_the_number * of_the_axis;
            }
        }
    }
    const motion_column: usize = 6 * joint_count;
    for (columns[motion_column..], signs[motion_column..], motion_column..) |*column, *own_sign, own_column| {
        column.* = _u32(own_column);
        own_sign.* = 1;
    }
    for ([_]usize{ segment_toe_positions_column, segment_toe_velocities_column }) |toes_column| {
        for (0..3) |axis| {
            const of_the_left: usize = motion_column + toes_column + axis;
            const of_the_right: usize = of_the_left + 3;
            columns[of_the_left] = _u32(of_the_right);
            columns[of_the_right] = _u32(of_the_left);
        }
        signs[motion_column + toes_column] = -1;
        signs[motion_column + toes_column + 3] = -1;
    }
    signs[motion_column + segment_root_position_column] = -1;
    signs[motion_column + segment_root_velocity_column] = -1;
    signs[motion_column + segment_yaw_rate_column] = -1;
    // from the right toe to the left one: the two exchanged turn it round, and the mirror turns its x round again
    signs[motion_column + segment_way_between_toes_column + 1] = -1;
    signs[motion_column + segment_sway_column] = -1;
    return .{ .columns = columns, .signs = signs };
}

/// Hands this share of the figure's height apart, or more, are held out to the sides: a T-pose's are 0.84 of it apart
/// on Geno, an A-pose's 0.65 (its arms 45 degrees down), a standing body's 0.3 to 0.4.
const arms_out_share: f32 = 0.6;
/// How long the arms take to come down from a binding pose, or to go up to one.
const arms_down_seconds: f32 = 0.5;

/// The speed over which a frame counts as moving, in m/s (`Database.movingSpeed`): standing still, a body sways its
/// spine at a tenth or two of a metre a second.
const moving_speed: f32 = 0.3;

/// Whether the body stands still at `frame` with its arms held out to the sides: `hands` further apart than
/// `arms_out_share` of the height from its lower toe to its head, and the anchor slower than `moving_speed`.
fn standsWithArmsOut(
    poses: TakePoses,
    roles: TakeRoles,
    hands: [2]usize,
    velocities: []const Vec,
    frame: usize,
) bool {
    const left_hand: Vec = poses.global_positions[poses.at(frame, hands[0])];
    const right_hand: Vec = poses.global_positions[poses.at(frame, hands[1])];
    const head: Vec = poses.global_positions[poses.at(frame, roles.head)];
    const left_toe: Vec = poses.global_positions[poses.at(frame, roles.legs[0].toe)];
    const right_toe: Vec = poses.global_positions[poses.at(frame, roles.legs[1].toe)];
    const height: f32 = head[1] - @min(left_toe[1], right_toe[1]);
    const arms_are_out: bool = length3(left_hand - right_hand) > arms_out_share * height;
    const stands_still: bool = length3(velocities[frame]) < moving_speed;
    return arms_are_out and stands_still;
}

/// THE FRAMES OF A TAKE THAT ARE MOTION: all of them but A BINDING POSE HELD AT EITHER END (the plan's F19). A capture
/// opens, and may close, on its actor standing still with the arms out, for a skeleton to be fitted to - every LAFAN1
/// take for 2 to 3 s. No feature sees the arms, so a search for a standing frame lands there as readily as on a real
/// one: with whole takes, a character that stopped stood in a T for a fifth of the time. Half a second beside the pose
/// goes with it, while the arms come down. A take that holds its arms out from end to end, or whose hands have no
/// name, keeps every frame.
fn framesOfMotion(
    poses: TakePoses,
    roles: TakeRoles,
    velocities: []const Vec,
    frame_seconds: f32,
) FrameRange {
    const whole_take: FrameRange = .{ .first = 0, .end = poses.frame_count };
    const left_hand: usize = roles.hands[0] orelse return whole_take;
    const right_hand: usize = roles.hands[1] orelse return whole_take;
    const hands: [2]usize = .{ left_hand, right_hand };
    var first: usize = 0;
    while (first < whole_take.end and standsWithArmsOut(poses, roles, hands, velocities, first)) {
        first += 1;
    }
    const never_moves_on: bool = first == whole_take.end;
    if (never_moves_on) {
        return whole_take;
    }
    // `first` is no binding pose, so this stops at it at the latest
    var end: usize = whole_take.end;
    while (standsWithArmsOut(poses, roles, hands, velocities, end - 1)) {
        end -= 1;
    }
    const frames_beside: usize = @ceil(arms_down_seconds / frame_seconds);
    const opens_on_it: bool = first > 0;
    const closes_on_it: bool = end < whole_take.end;
    if (opens_on_it) {
        first = @min(first + frames_beside, end);
    }
    if (closes_on_it) {
        end = @max(end -| frames_beside, first);
    }
    return .{ .first = first, .end = end };
}

/// A TAKE PREPARED (the plan's 7.2): its poses (`posesOfTake`), its anchor (`anchorOfTake`) and that anchor's motion
/// (`anchorMotionOfTake`), the head and the toes' velocities in the anchor's frame, and its segment rows
/// (`segmentRowsOfTake`) - everything the database needs, and the skeleton copied; the poses are dropped. A pure
/// function of its inputs, so a job can run it. The prepared take is the caller's (`PreparedTake.deinit`); `take`
/// stays the caller's too.
pub fn prepareTake(
    gpa: Allocator,
    take: character_flow.Take,
    roles: TakeRoles,
    preparation: TakePreparation,
) !PreparedTake {
    const frame_count: usize = take.frame_count;
    const frame_seconds: f32 = take.frame_seconds;
    var poses: TakePoses = try posesOfTake(gpa, take);
    defer poses.deinit(gpa);
    var anchor: AnchorTrack = try anchorOfTake(gpa, poses, roles, preparation.anchor, frame_seconds);
    errdefer anchor.deinit(gpa);
    var motion: AnchorMotion =
        try anchorMotionOfTake(gpa, poses, roles, anchor, preparation.anchor, preparation.aim_from, frame_seconds);
    errdefer motion.deinit(gpa);
    const head_positions: []Vec = try gpa.alloc(Vec, frame_count);
    errdefer gpa.free(head_positions);
    const left_toe_velocities: []Vec = try gpa.alloc(Vec, frame_count);
    errdefer gpa.free(left_toe_velocities);
    const right_toe_velocities: []Vec = try gpa.alloc(Vec, frame_count);
    errdefer gpa.free(right_toe_velocities);
    for (0..frame_count) |frame| {
        const head_from_anchor: Vec = poses.global_positions[poses.at(frame, roles.head)] - anchor.positions[frame];
        head_positions[frame] = rotateAboutYUp(head_from_anchor, -anchor.yaws[frame]);
        const toe_velocities: [2]Vec = toeVelocitiesAtFrame(poses, roles, anchor, frame, frame_seconds);
        left_toe_velocities[frame] = toe_velocities[0];
        right_toe_velocities[frame] = toe_velocities[1];
    }
    const parts: [body_part_count]BodyPart = partsOfBody(take.skeleton, roles);
    var centre: CentreTrack = try centreOfTake(gpa, poses, parts, frame_seconds);
    errdefer centre.deinit(gpa);
    const toe_places: []Vec = try gpa.alloc(Vec, frame_count);
    defer gpa.free(toe_places);
    for (toe_places, 0..) |*toe_place, frame| {
        toe_place.* = poses.global_positions[poses.at(frame, roles.legs[0].toe)];
    }
    const left_footholds: []Foothold = try footholdsOfToe(gpa, toe_places, left_toe_velocities);
    errdefer gpa.free(left_footholds);
    for (toe_places, 0..) |*toe_place, frame| {
        toe_place.* = poses.global_positions[poses.at(frame, roles.legs[1].toe)];
    }
    const right_footholds: []Foothold = try footholdsOfToe(gpa, toe_places, right_toe_velocities);
    errdefer gpa.free(right_footholds);
    var standing_toe_height: f32 = 0;
    var standing_ankle_height: f32 = floatMax(f32);
    for ([_][]const Foothold{ left_footholds, right_footholds }, roles.legs) |footholds, leg| {
        for (footholds) |foothold| {
            standing_toe_height += foothold.place[1];
            for (foothold.first_frame..foothold.last_frame + 1) |frame| {
                const ankle: Vec = poses.global_positions[poses.at(frame, leg.foot)];
                standing_ankle_height = @min(standing_ankle_height, ankle[1]);
            }
        }
    }
    const foothold_count: usize = left_footholds.len + right_footholds.len;
    const stands_somewhere: bool = foothold_count > 0;
    standing_toe_height = if (stands_somewhere) standing_toe_height / _f32(foothold_count) else 0;
    standing_ankle_height = if (stands_somewhere) standing_ankle_height else 0;
    for ([_][]Foothold{ left_footholds, right_footholds }, roles.legs) |footholds, leg| {
        const ankle_places: []Vec = toe_places;
        for (ankle_places, 0..) |*ankle_place, frame| {
            ankle_place.* = poses.global_positions[poses.at(frame, leg.foot)];
        }
        beginOnTheHeel(footholds, ankle_places, standing_ankle_height, frame_seconds);
    }
    const seconds_ahead_in_rows: f32 = switch (preparation.look_ahead) {
        .at_the_step => 0,
        .in_the_rows => preparation.lookahead_seconds,
    };
    const segment_rows: []f32 =
        try segmentRowsOfTake(gpa, take, poses, roles, anchor, motion, centre, seconds_ahead_in_rows);
    errdefer gpa.free(segment_rows);
    var row_mirror: ?RowMirror = try rowMirrorOf(gpa, take.skeleton, roles, preparation);
    errdefer {
        if (row_mirror) |*mirror| {
            mirror.deinit(gpa);
        }
    }
    const skeleton: character_flow.Skeleton = try character_flow.copySkeleton(gpa, take.skeleton);
    return .{
        .skeleton = skeleton,
        .roles = roles,
        .frame_count = frame_count,
        .frame_seconds = frame_seconds,
        .preparation = preparation,
        .anchor = anchor,
        .motion = motion,
        .head_positions = head_positions,
        .toe_velocities = .{ left_toe_velocities, right_toe_velocities },
        .parts = parts,
        .centre = centre,
        .footholds = .{ left_footholds, right_footholds },
        .standing_toe_height = standing_toe_height,
        .standing_ankle_height = standing_ankle_height,
        .segment_rows = segment_rows,
        .motion_frames = framesOfMotion(poses, roles, motion.velocities, frame_seconds),
        .row_mirror = row_mirror,
    };
}

/// WHERE A DATABASE's ROW COMES FROM: its take, and its frame there. What a search finds may be that frame's mirror
/// image (`ControllerSettings.mirrors`).
pub const TakeFrame = struct {
    take: u32,
    frame: u32,
    mirrored: bool = false,
};

/// HOW MANY CHILDREN A NODE OF THE SEARCH TREE HOLDS: 8 (the plan's D18, Dec 21) - the fastest on our tables, every
/// node size answering as the brute force (M-G4's timing table, which keeps trying 8, 16, 32 and 64). Simon's flomo
/// used 64, tuned for 800,000 points of 20 numbers.
pub const search_tree_children: usize = 8;

/// THE BALL TREE OVER A DATABASE's SEARCH TABLE (E4, D5): zimrnum's `BallTree`, built with the table
/// (`Database.rebuild`) or by the database's owner (`TreeBuilder`).
pub const SearchTree = zn.BallTree(search_tree_children);

/// THE TREE OF A SEARCH TABLE, the same whoever builds it (`TreeBuilder`): of `search_rows`, whole rows of `width`
/// numbers, at least one. Errors: `SearchTree.build`'s.
pub fn searchTreeOf(
    gpa: Allocator,
    search_rows: []const f32,
    width: usize,
) zn.Error!SearchTree {
    return SearchTree.build(gpa, search_rows, width, .{});
}

/// The tree of a database's own table (`searchTreeOf`), whose shape is right: only the memory for it may be missing.
fn treeOfTable(
    gpa: Allocator,
    search_rows: []const f32,
    width: usize,
) Allocator.Error!SearchTree {
    return searchTreeOf(gpa, search_rows, width) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.DomainError, error.ShapeMismatch, error.UnsupportedShape, error.OutOfRange => panicf(
            @src(),
            "the search table's {d} numbers, {d} a row, make no tree: {s}",
            .{ search_rows.len, width, @errorName(err) },
        ),
    };
}

/// THE HEAP A SEARCH WORKS IN: the balls of the tree that wait to be looked into. Whoever searches lends it
/// (`SearchTable.search`, `Controller.step`), and a database is then only read: threads that each have a heap search
/// one database at the same time, and a thread needs one for all the controllers it steps, whatever their number. It
/// serves any tree that has no more nodes than it has room for (`Database.makeSearchHeap`).
pub const SearchHeap = zn.BallTreeScratch;

/// WHO BUILDS A DATABASE's TREES (`Database.tree_builder`), nearly all of what a rebuild costs: 39 of the 44 ms that
/// one 4-minute take (14,018 legal frames) takes to be added on the laptop, and in its browser two to three times
/// that - frames that a page would miss.
pub const TreeBuilder = enum {
    /// `Database.rebuild`, before it returns.
    rebuild,
    /// The database's owner, elsewhere and later - a page in a job: it hands back the tree of a table's rows
    /// (`searchTreeOf`, `SearchTable.installTree`). Until then a search reads every legal row, and answers the same.
    owner,
};

/// HOW A TABLE IS SEARCHED (`SearchTable.search`): by reading every legal row - the brute force, the plan's E2, the
/// oracle and the fallback - or through the ball tree, best first (E4).
pub const SearchMethod = enum {
    brute_force,
    tree,
};

/// A SEARCH's CHOICES (`SearchTable.search`): its method, and for the tree a budget of rows read - the answer then
/// approximate, and usually close, the likeliest balls being read first - or none, for the exact answer.
pub const SearchOptions = struct {
    method: SearchMethod = .tree,
    row_budget: ?u32 = null,
};

/// WHERE A SEARCH LANDED (`SearchTable.search`): the row of the search table nearest the query, the take and frame it
/// is, its squared distance to the query - the cost flomo's search minimises - and how many rows were read to find
/// it. Where a frame's mirror image was the nearest (`SearchTable.searchFor`), the row is the frame's own.
pub const SearchResult = struct {
    search_row: usize,
    take_frame: TakeFrame,
    squared_distance: f32,
    rows_read: usize,
};

/// HOW MANY SEARCH TABLES A DATABASE HAS (`SearchTable`): one a kind of motion that a character may be asked for.
pub const most_tables: usize = 4;

/// ONE SEARCH TABLE OF A DATABASE (4.5 of `motion_matching_better_plan.md`): the frames that a search may land on of
/// the takes that are in it (`NewTake.table`). Running is in one and a dance in another: a character that runs is then
/// never sent into the dance, and each table's rows are made comparable by the spreads of its own motion alone.
pub const SearchTable = struct {
    /// How many numbers a row holds: the features' width.
    width: usize = 0,
    /// Its scales, over every frame of its takes but the ranges left out - the ones too near an end to be searched too.
    normalisation: FeatureNormalisation = .{ .means = &.{}, .kind_deviations = @splat(1) },
    /// The legal frames' normalised feature rows (`frameIsLegal`), one after another, and the take and frame of each.
    rows: []f32 = &.{},
    frames: []TakeFrame = &.{},
    /// The tree over the rows; null while no frame is legal, and until the owner's comes (`TreeBuilder.owner`).
    tree: ?SearchTree = null,
    /// Which rows these are: one more with each rebuild of the database, so that the tree of earlier ones is told
    /// (`installTree`).
    version: u32 = 0,

    /// THE TREE ITS OWNER BUILT (`TreeBuilder.owner`), the table's from here. `tree` is of the rows that `version`
    /// names: the table's own when they were handed over. The tree of earlier rows is not taken - the rows it numbers
    /// are others now. Returns whether it was: a tree not taken stays the caller's. The searches need a heap with room
    /// for it from now on (`SearchTree.makeScratch`).
    pub fn installTree(
        table: *SearchTable,
        gpa: Allocator,
        tree: SearchTree,
        version: u32,
    ) bool {
        const is_of_these_rows: bool = version == table.version;
        if (!is_of_these_rows) {
            return false;
        }
        const has_its_shape: bool = tree.dimension == table.width and tree.row_count == table.frames.len;
        assertf(has_its_shape, @src(), "installTree: a tree of {d} rows of {d}, a table of {d} rows of {d}", .{
            tree.row_count,
            tree.dimension,
            table.frames.len,
            table.width,
        });
        if (table.tree) |*replaced| {
            replaced.deinit(gpa);
        }
        table.tree = tree;
        return true;
    }

    /// THE LEGAL FRAME NEAREST `query` (MM3; the plan's E2, E4 and M-G4): `query` a feature row made comparable by the
    /// table's own scales (`FeatureNormalisation.normaliseRow`), every number finite; the answer its row at the least
    /// squared distance - the lowest-numbered at a tie, by either method, so that the two agree to the bit - or null
    /// while no frame is legal. The tree's search works in `heap` and writes nowhere else. While the owner's tree has
    /// not come (`TreeBuilder.owner`), `.tree` reads every row too, whatever its budget.
    pub fn search(
        table: *const SearchTable,
        heap: *SearchHeap,
        query: []const f32,
        options: SearchOptions,
    ) ?SearchResult {
        const no_frame_is_legal: bool = table.frames.len == 0;
        if (no_frame_is_legal) {
            return null;
        }
        const has_its_width: bool = query.len == table.width;
        assertf(has_its_width, @src(), "search: a query of {d} numbers, a row of {d}", .{ query.len, table.width });
        for (query, 0..) |number, column| {
            assertf(isFinite(number), @src(), "search: the query's number {d} is {d}", .{ column, number });
        }
        switch (options.method) {
            .brute_force => return table.searchEveryRow(query),
            .tree => {
                const tree: SearchTree = table.tree orelse return table.searchEveryRow(query);
                const tree_search: zn.BallTreeSearch = .{ .row_budget = options.row_budget };
                const answer: zn.BallTreeAnswer = tree.nearest(query, tree_search, heap) catch |err|
                    panicf(@src(), "search: a tree of {d} nodes over {d} rows of {d}, a heap for {d} nodes: {s}", .{
                        tree.nodes.len,
                        table.frames.len,
                        table.width,
                        heap.nodes.len,
                        @errorName(err),
                    });
                return table.resultOf(answer.nearest, answer.rows_read);
            },
        }
    }

    /// THE FRAME NEAREST TO WHAT `inputs` ASK (`search`), whose row is left in `out_query` as it is written and in
    /// `out_normalised_query` made comparable - and, where `mirrors` asks for them, THE MIRROR IMAGES of the frames
    /// too, of which every take of the table must have one (`Database.hasMirrorImages`). An image is as far from the
    /// query as its frame is from the query's own image, so that one more search finds the nearest; at a tie it is the
    /// frame as it was captured.
    fn searchFor(
        table: *const SearchTable,
        heap: *SearchHeap,
        features: FeatureSettings,
        inputs: FeatureInputs,
        mirrors: bool,
        out_query: []f32,
        out_normalised_query: []f32,
    ) ?SearchResult {
        writeFeatureRow(features, inputs, out_query);
        table.normalisation.normaliseRow(features, out_query, out_normalised_query);
        const as_captured: SearchResult = table.search(heap, out_normalised_query, .{}) orelse return null;
        if (!mirrors) {
            return as_captured;
        }
        var image_query: [max_row_width]f32 = undefined;
        var normalised_image_query: [max_row_width]f32 = undefined;
        writeFeatureRow(features, inputs.mirrored(), image_query[0..table.width]);
        const normalised: []f32 = normalised_image_query[0..table.width];
        table.normalisation.normaliseRow(features, image_query[0..table.width], normalised);
        const in_the_mirror: SearchResult = table.search(heap, normalised, .{}) orelse return as_captured;
        const image_is_nearer: bool = in_the_mirror.squared_distance < as_captured.squared_distance;
        var nearest: SearchResult = if (image_is_nearer) in_the_mirror else as_captured;
        nearest.take_frame.mirrored = image_is_nearer;
        nearest.rows_read = as_captured.rows_read + in_the_mirror.rows_read;
        return nearest;
    }

    /// THE BRUTE FORCE (E2): the row nearest `query`, every one of them read.
    fn searchEveryRow(table: *const SearchTable, query: []const f32) SearchResult {
        const row_count: usize = table.frames.len;
        const nearest: zn.NearestRow = zn.nearestRow(table.rows, table.width, query) catch |err| {
            panicf(@src(), "search: the brute force over {d} rows of {d}: {s}", .{
                row_count,
                table.width,
                @errorName(err),
            });
        };
        return table.resultOf(nearest, row_count);
    }

    /// The row `nearest` names, as a search's result.
    fn resultOf(
        table: *const SearchTable,
        nearest: zn.NearestRow,
        rows_read: usize,
    ) SearchResult {
        return .{
            .search_row = nearest.row,
            .take_frame = table.frames[nearest.row],
            .squared_distance = nearest.squared_distance,
            .rows_read = rows_read,
        };
    }

    fn deinit(table: *SearchTable, gpa: Allocator) void {
        table.normalisation.deinit(gpa);
        gpa.free(table.rows);
        gpa.free(table.frames);
        if (table.tree) |*tree| {
            tree.deinit(gpa);
        }
        table.* = undefined;
    }
};

/// A TAKE FOR THE DATABASE (`Database.addTakes`): the search table it goes into, or none - it is then played only by a
/// stretch - and the ranges of its frames that no search may land on, nor its table's scales be taken over: somebody
/// who sits down in the middle of a walk. A cursor that plays on into one leaves it at its next search.
pub const NewTake = struct {
    prepared: PreparedTake,
    table: ?usize = 0,
    not_searched: []const FrameRange = &.{},
};

/// WHERE A TAKE OF THE DATABASE IS SEARCHED (`NewTake`), the ranges its own copy.
const TakePlace = struct {
    table: ?usize,
    not_searched: []FrameRange,

    fn leavesOut(place: TakePlace, frame: usize) bool {
        for (place.not_searched) |range| {
            const is_in_it: bool = frame >= range.first and frame < range.end;
            if (is_in_it) {
                return true;
            }
        }
        return false;
    }
};

/// THE MOTION DATABASE (the plan's 7.2): prepared takes of one skeleton, one after the other, and - rebuilt from them
/// whenever takes are added or the feature settings change (`rebuild`) - the tables that are searched for their frames
/// (`SearchTable`), each with its ball tree, which the database's owner may build instead (`TreeBuilder`).
pub const Database = struct {
    features: FeatureSettings,
    tree_builder: TreeBuilder = .rebuild,
    takes: ArrayList(PreparedTake) = .empty,
    /// Where each take is searched, take by take.
    take_places: ArrayList(TakePlace) = .empty,
    tables: [most_tables]SearchTable = @splat(.{}),

    pub const Error = error{
        /// A take whose skeleton is not the database's - other joint names or other parents (D15: the page replaces
        /// the database then).
        OtherSkeleton,
    } || Allocator.Error;

    /// How many frames all its takes hold.
    pub fn rowCount(database: Database) usize {
        var count: usize = 0;
        for (database.takes.items) |prepared| {
            count += prepared.frame_count;
        }
        return count;
    }

    /// Whether every take of it has a mirror image to play (`PreparedTake.row_mirror`, `ControllerSettings.mirrors`).
    pub fn hasMirrorImages(database: Database) bool {
        for (database.takes.items) |prepared| {
            const has_one: bool = prepared.row_mirror != null;
            if (!has_one) {
                return false;
            }
        }
        return true;
    }

    /// Its search table numbered `table`, from 0 up to `most_tables`.
    pub fn searchTable(database: *const Database, table: usize) *const SearchTable {
        assertf(table < most_tables, @src(), "search table {d} asked for, of {d}", .{ table, most_tables });
        return &database.tables[table];
    }

    /// HOW FAST A TABLE's TAKES MOVE (D14: the stick's full deflection asks for the data's fast end): the speed, in
    /// m/s, that `share` of its moving frames - the legal ones whose anchor goes faster than `moving_speed` - do not
    /// pass. Frames that stand are left out, so a capture that also stands for a minute is not a slower one. Null when
    /// no frame moves.
    pub fn movingSpeed(
        database: *const Database,
        gpa: Allocator,
        table: usize,
        share: f32,
    ) Allocator.Error!?f32 {
        const frames: []const TakeFrame = database.searchTable(table).frames;
        const speeds: []f32 = try gpa.alloc(f32, frames.len);
        defer gpa.free(speeds);
        var moving_count: usize = 0;
        for (frames) |take_frame| {
            const prepared: PreparedTake = database.takes.items[take_frame.take];
            const speed: f32 = length3(prepared.motion.velocities[take_frame.frame]);
            const moves: bool = speed > moving_speed;
            if (moves) {
                speeds[moving_count] = speed;
                moving_count += 1;
            }
        }
        const nothing_moves: bool = moving_count == 0;
        if (nothing_moves) {
            return null;
        }
        const moving_speeds: []f32 = speeds[0..moving_count];
        sortSlice(f32, moving_speeds, {}, asc(f32));
        return zn.quantileSorted(f32, moving_speeds, share) catch |err| {
            panicf(@src(), "movingSpeed: a share of {d}, not one from 0 to 1: {s}", .{ share, @errorName(err) });
        };
    }

    /// Whether `prepared` is a take of the character that `first` is one of: the same joints under the same parents.
    /// Prepared to look ahead otherwise, it stops the program.
    fn isOfTheCharacter(first: PreparedTake, prepared: PreparedTake) bool {
        const same_joints: bool = first.skeleton.jointCount() == prepared.skeleton.jointCount() and
            eql(i32, first.skeleton.parents, prepared.skeleton.parents);
        if (!same_joints) {
            return false;
        }
        for (first.skeleton.names, prepared.skeleton.names) |name, other_name| {
            if (!eql(u8, name, other_name)) {
                return false;
            }
        }
        // the controller drags every cursor by the first take's look ahead
        const theirs: TakePreparation = first.preparation;
        const looks_ahead_alike: bool = theirs.look_ahead == prepared.preparation.look_ahead and
            theirs.lookahead_seconds == prepared.preparation.lookahead_seconds;
        assertf(looks_ahead_alike, @src(), "addTakes: {d} s ahead {s}, the database's takes {d} s {s}", .{
            prepared.preparation.lookahead_seconds,
            @tagName(prepared.preparation.look_ahead),
            theirs.lookahead_seconds,
            @tagName(theirs.look_ahead),
        });
        return true;
    }

    /// `prepared` added to the first table, every legal frame of it searched (`addTakes`).
    pub fn addTake(
        database: *Database,
        gpa: Allocator,
        prepared: PreparedTake,
    ) Error!void {
        return database.addTakes(gpa, &.{.{ .prepared = prepared }});
    }

    /// Adds `new_takes`, each into its table, then rebuilds, once for them all: the database owns their prepared takes
    /// from there, and has its own copy of their ranges. On any error - a take of another skeleton
    /// (`error.OtherSkeleton`), or no memory - every one of them stays the caller's and the database is as it was.
    pub fn addTakes(
        database: *Database,
        gpa: Allocator,
        new_takes: []const NewTake,
    ) Error!void {
        const count_before: usize = database.takes.items.len;
        for (new_takes) |new_take| {
            const first: PreparedTake = if (count_before > 0) database.takes.items[0] else new_takes[0].prepared;
            if (!isOfTheCharacter(first, new_take.prepared)) {
                return error.OtherSkeleton;
            }
            if (new_take.table) |table| {
                assertf(table < most_tables, @src(), "addTakes: search table {d}, of {d}", .{ table, most_tables });
            }
            for (new_take.not_searched) |range| {
                const is_in_the_take: bool = range.first <= range.end and range.end <= new_take.prepared.frame_count;
                assertf(is_in_the_take, @src(), "addTakes: frames {d} to {d} left out of a take of {d}", .{
                    range.first,
                    range.end,
                    new_take.prepared.frame_count,
                });
            }
        }
        try database.takes.ensureUnusedCapacity(gpa, new_takes.len);
        try database.take_places.ensureUnusedCapacity(gpa, new_takes.len);
        errdefer {
            for (database.take_places.items[count_before..]) |place| {
                gpa.free(place.not_searched);
            }
            database.take_places.items.len = count_before;
            database.takes.items.len = count_before;
        }
        for (new_takes) |new_take| {
            const not_searched: []FrameRange = try gpa.dupe(FrameRange, new_take.not_searched);
            database.take_places.appendAssumeCapacity(.{ .table = new_take.table, .not_searched = not_searched });
            database.takes.appendAssumeCapacity(new_take.prepared);
        }
        try database.rebuild(gpa, database.features);
    }

    /// Table `table_index` made of the takes that are in it, its rows under `features`; its tree too, unless the
    /// owner builds that (`TreeBuilder`).
    fn makeTable(
        database: *const Database,
        gpa: Allocator,
        features: FeatureSettings,
        table_index: usize,
    ) Allocator.Error!SearchTable {
        const width: usize = features.rowWidth();
        const takes: []const PreparedTake = database.takes.items;
        var table: SearchTable = .{ .width = width };
        errdefer table.deinit(gpa);
        // every frame its scales are taken over
        var members: ArrayList(TakeFrame) = .empty;
        defer members.deinit(gpa);
        var legal_count: usize = 0;
        for (takes, database.take_places.items, 0..) |prepared, place, take_index| {
            const is_in_the_table: bool = place.table == table_index;
            if (!is_in_the_table) {
                continue;
            }
            for (0..prepared.frame_count) |frame| {
                if (place.leavesOut(frame)) {
                    continue;
                }
                try members.append(gpa, .{ .take = @intCast(take_index), .frame = @intCast(frame) });
                legal_count += if (isSearchable(prepared, features, frame)) 1 else 0;
            }
        }
        const is_empty: bool = members.items.len == 0;
        if (is_empty) {
            return table;
        }
        const raw_rows: []f32 = try gpa.alloc(f32, members.items.len * width);
        defer gpa.free(raw_rows);
        for (members.items, 0..) |member, row| {
            const inputs: FeatureInputs = featureInputsOfFrame(takes[member.take], features, member.frame);
            writeFeatureRow(features, inputs, raw_rows[row * width ..][0..width]);
        }
        table.normalisation = try normalisationOfFeatures(gpa, features, raw_rows);
        table.rows = try gpa.alloc(f32, legal_count * width);
        table.frames = try gpa.alloc(TakeFrame, legal_count);
        var search_row: usize = 0;
        for (members.items, 0..) |member, row| {
            if (!isSearchable(takes[member.take], features, member.frame)) {
                continue;
            }
            const raw_row: []const f32 = raw_rows[row * width ..][0..width];
            table.normalisation.normaliseRow(features, raw_row, table.rows[search_row * width ..][0..width]);
            table.frames[search_row] = member;
            search_row += 1;
        }
        const builds_the_tree: bool = legal_count > 0 and database.tree_builder == .rebuild;
        if (builds_the_tree) {
            table.tree = try treeOfTable(gpa, table.rows, width);
        }
        return table;
    }

    /// EVERY TABLE MADE AGAIN under `features` from the prepared takes (`makeTable`), all of them before the old ones
    /// go, so that a failure leaves the database as it was. A weight or future-time change costs this, never the poses.
    pub fn rebuild(
        database: *Database,
        gpa: Allocator,
        features: FeatureSettings,
    ) Allocator.Error!void {
        var made: [most_tables]SearchTable = @splat(.{});
        errdefer {
            for (&made) |*table| {
                table.deinit(gpa);
            }
        }
        for (&made, database.tables, 0..) |*table, replaced, table_index| {
            table.* = try database.makeTable(gpa, features, table_index);
            table.version = replaced.version +% 1;
        }
        for (&database.tables, made) |*table, new_table| {
            table.deinit(gpa);
            table.* = new_table;
        }
        database.features = features;
    }

    /// A HEAP FOR THIS DATABASE's SEARCHES, with room for the largest tree of its tables - and none while they have no
    /// tree, when a search reads every row. The caller's (`SearchHeap.deinit`).
    pub fn makeSearchHeap(database: *const Database, gpa: Allocator) Allocator.Error!SearchHeap {
        var node_count: usize = 0;
        for (database.tables) |table| {
            const own_count: usize = if (table.tree) |tree| tree.nodes.len else 0;
            node_count = @max(node_count, own_count);
        }
        // a heap's only failure is its allocation
        return SearchHeap.init(gpa, node_count) catch error.OutOfMemory;
    }

    pub fn deinit(database: *Database, gpa: Allocator) void {
        for (&database.tables) |*table| {
            table.deinit(gpa);
        }
        for (database.takes.items, database.take_places.items) |*prepared, place| {
            prepared.deinit(gpa);
            gpa.free(place.not_searched);
        }
        database.takes.deinit(gpa);
        database.take_places.deinit(gpa);
        database.* = undefined;
    }
};

// ------------------------------------------------------------------------------------------------------------------
// A DROP READ AS A CHARACTER, AND ITS BYTES (MM2v; D2 - one take a job)
// ------------------------------------------------------------------------------------------------------------------

/// THE UNIT A DROP IS READ IN (D14): the file's own when it says (an FBX's `UnitScaleFactor`), else the one that makes
/// its figure, by its bones, `auto_figure_height_metres` tall (`auto`) - or one the person picks.
pub const UnitChoice = enum(u8) {
    auto,
    metres,
    centimetres,
    inches,
    feet,
};

/// THE UP AXIS A DROP IS READ WITH (D14): the one the file declares, else the one its figure stands along (`auto`,
/// `stanceOfCapture`) - or one picked.
pub const UpChoice = enum(u8) {
    auto,
    y_up,
    z_up,
};

/// How tall a person `UnitChoice.auto` takes a capture's figure for when its file names no unit, from the soles to the
/// top of the head (`figureHeightOf`).
pub const auto_figure_height_metres: f32 = 1.8;

/// The fewest frames a dropped take may have: its motion is a difference between frames (`anchorMotionOfTake`).
pub const min_drop_frames: usize = 2;

/// HOW A DROP IS READ (`readDrop`): its unit, its up axis, and how its take is prepared.
pub const DropChoices = struct {
    units: UnitChoice = .auto,
    up: UpChoice = .auto,
    preparation: TakePreparation = .{},
    /// So many times as fast as it was captured, over 0: the same poses, so much closer together in time. Every speed
    /// in it, and how often its feet land, so many times what they were; how far it goes, and its steps, as they were.
    pace: f32 = 1,
};

/// A DROP READ AS A CHARACTER (`readDrop`): its take with its roles - what a page plays - and the same take prepared
/// as the database prepares it, with the unit and up axis it was read in. Both are the caller's (`deinit`); a
/// database takes the prepared one over (`Database.addTake`).
pub const DroppedCharacter = struct {
    roled: RoledTake,
    prepared: PreparedTake,
    units_per_metre: f32,
    up_axis: codecs.bvh.UpAxis,
    /// Whether the file declared its up axis, rather than its poses showing it.
    up_axis_declared: bool,

    pub fn deinit(character: *DroppedCharacter, gpa: Allocator) void {
        character.roled.deinit(gpa);
        character.prepared.deinit(gpa);
        character.* = undefined;
    }
};

/// The longest reader's error name an unreadable drop keeps (`UnreadableDrop`); a longer one is cut.
const max_drop_error_name_bytes: usize = 47;

/// WHY A FILE COULD NOT BE READ AT ALL (`readDrop`): the reader's error, by name, and the line it stopped at - 0 for
/// a file without lines (an FBX) or an error before the first.
pub const UnreadableDrop = struct {
    error_name_bytes: [max_drop_error_name_bytes]u8,
    error_name_length: u8,
    line: u32,

    fn of(error_name: []const u8, line: u32) UnreadableDrop {
        var unreadable: UnreadableDrop = .{ .error_name_bytes = @splat(0), .error_name_length = 0, .line = line };
        const kept_length: usize = @min(error_name.len, max_drop_error_name_bytes);
        @memcpy(unreadable.error_name_bytes[0..kept_length], error_name[0..kept_length]);
        unreadable.error_name_length = @intCast(kept_length);
        return unreadable;
    }

    pub fn errorName(unreadable: *const UnreadableDrop) []const u8 {
        return unreadable.error_name_bytes[0..unreadable.error_name_length];
    }
};

/// WHAT A DROPPED FILE's BYTES GIVE (`readDrop`): a character, or the reason a page refuses it (M-G5) - a file that
/// cannot be read, a capture missing a role or with one out of its leg's chain, or a take too short to move.
pub const DropReading = union(enum) {
    character: DroppedCharacter,
    unreadable: UnreadableDrop,
    missing: codecs.bvh.Role,
    not_in_chain: codecs.bvh.Role,
    /// The take's frame count, under `min_drop_frames`.
    too_short: u32,

    pub fn deinit(reading: *DropReading, gpa: Allocator) void {
        switch (reading.*) {
            .character => |*character| character.deinit(gpa),
            .unreadable, .missing, .not_in_chain, .too_short => {},
        }
        reading.* = undefined;
    }
};

/// HOW A CAPTURE's FIGURE STANDS (`stanceOfCapture`), in the file's own axes and units: which axis its poses say is up,
/// and how tall it is by its bones (`figureHeightOf`).
const CaptureStance = struct {
    up_axis: codecs.bvh.UpAxis,
    figure_height: ?f32,
};

/// What share of a person's height the bones of `figureHeightOf` add up to: a thigh and a shin 0.491, the back from the
/// hips to the chin, where a skeleton has its head's joint, 0.340 (Drillis and Contini's proportions of the body).
const bones_share_of_height: f32 = 0.491 + 0.340;

/// HOW TALL A FIGURE IS BY ITS BONES, soles to the top of the head, in its skeleton's own units: a thigh, a shin and
/// the back from the hips up to the head, which are `bones_share_of_height` of it - null for bones with no length.
///
/// The same for every take of a skeleton, however its figure stands, so that takes read each in a job of its own agree
/// on their unit (F20). By how high the head is at the first frame, flomo's rule, Geno's takes read at 81 to 92 units a
/// metre, by the pose they begin in - and a character going from one to another had its hips 12 percent higher over the
/// same legs.
fn figureHeightOf(skeleton: character_flow.Skeleton, roles: TakeRoles) ?f32 {
    var bones_length: f32 = 0;
    for (roles.legs) |leg| {
        const thigh_and_shin: f32 = length3(skeleton.offsets[leg.shin]) + length3(skeleton.offsets[leg.foot]);
        bones_length += thigh_and_shin / 2.0;
    }
    // up the back, joint by joint; a head that does not hang from the hips is followed to the root
    var joint: usize = roles.head;
    while (joint != roles.hips and skeleton.parents[joint] >= 0) {
        bones_length += length3(skeleton.offsets[joint]);
        joint = _usize(skeleton.parents[joint]);
    }
    const has_a_length: bool = bones_length > 1.0e-6;
    return if (has_a_length) bones_length / bones_share_of_height else null;
}

/// `data`'s figure measured as the file writes it - null when it cannot be a character, and the real reading then says
/// why. UP IS THE WAY FROM THE TOES TO THE HEAD, summed over a few frames spread over the take (`pose_sample_frames`),
/// so that a capture that starts lying down, or spends its time on the floor, reads as it should. The bones' offsets
/// cannot say it (`codecs.bvh.guessUpAxis`): LAFAN1's own skeleton lays each bone along x, and its rotations stand it
/// up - by its offsets it reads as z up, and its walk lies on its side.
fn stanceOfCapture(gpa: Allocator, data: codecs.bvh.Data) !?CaptureStance {
    const sample_count: usize = @min(data.frame_count, pose_sample_frames);
    const has_a_first_frame: bool = sample_count > 0;
    if (!has_a_first_frame) {
        return null;
    }
    // The same capture with the sampled frames alone: `data`'s joints, copies of its rows.
    const sampled_rows: []f32 = try gpa.alloc(f32, sample_count * data.channel_count);
    defer gpa.free(sampled_rows);
    for (0..sample_count) |sample| {
        const frame: usize = sample * data.frame_count / sample_count;
        @memcpy(sampled_rows[sample * data.channel_count ..][0..data.channel_count], data.frame(frame));
    }
    var sampled: codecs.bvh.Data = data;
    sampled.frame_count = sample_count;
    sampled.motion = sampled_rows;
    var reading: TakeReading = try takeWithRoles(gpa, sampled, 1, .y);
    const roled: *RoledTake = switch (reading) {
        .ready => |*ready| ready,
        .missing, .not_in_chain => return null,
    };
    defer roled.deinit(gpa);
    var poses: TakePoses = try posesOfTake(gpa, roled.take);
    defer poses.deinit(gpa);
    const roles: TakeRoles = roled.roles;
    var toes_to_head: Vec = splat(0);
    for (0..sample_count) |sample| {
        const head: Vec = poses.global_positions[poses.at(sample, roles.head)];
        const left_toe: Vec = poses.global_positions[poses.at(sample, roles.legs[0].toe)];
        const right_toe: Vec = poses.global_positions[poses.at(sample, roles.legs[1].toe)];
        toes_to_head += head - (left_toe + right_toe) * splat(0.5);
    }
    const head_is_up_along_z: bool = toes_to_head[2] > toes_to_head[1];
    return .{
        .up_axis = if (head_is_up_along_z) .z else .y,
        .figure_height = figureHeightOf(roled.take.skeleton, roles),
    };
}

/// How many of the capture's own units make a metre under `choice` (D14). `auto` takes the file's unit when it names
/// one; otherwise it makes the figure `auto_figure_height_metres` tall - and reads a capture with nothing to measure
/// in centimetres, a BVH's usual unit.
fn unitsPerMetreOf(
    capture: codecs.bvh.DroppedCapture,
    choice: UnitChoice,
    stance: ?CaptureStance,
) f32 {
    return switch (choice) {
        .metres => 1,
        .centimetres => 100,
        .inches => 1.0 / 0.0254,
        .feet => 1.0 / 0.3048,
        .auto => auto: {
            if (capture.metres_per_unit) |metres_per_unit| {
                break :auto 1 / metres_per_unit;
            }
            const measured: CaptureStance = stance orelse break :auto 100;
            const figure_height: f32 = measured.figure_height orelse break :auto 100;
            break :auto figure_height / auto_figure_height_metres;
        },
    };
}

/// The up axis a capture is read with under `choice`. `auto` takes the one the file declares, else the one its figure
/// stands along; a capture with no figure to measure keeps the guess of its bones.
fn upAxisOf(
    capture: codecs.bvh.DroppedCapture,
    choice: UpChoice,
    stance: ?CaptureStance,
) codecs.bvh.UpAxis {
    return switch (choice) {
        .auto => auto: {
            if (capture.up_axis_declared) {
                break :auto capture.up_axis;
            }
            const measured: CaptureStance = stance orelse break :auto capture.up_axis;
            break :auto measured.up_axis;
        },
        .y_up => .y,
        .z_up => .z,
    };
}

/// A DROPPED FILE's BYTES READ AS A CHARACTER - what a page's job does with each drop (D2, one take a job): the bytes
/// read whatever they are (`codecs.bvh.readDroppedCapture`), at the unit and up axis `choices` name; the roles found
/// and the take made (`takeWithRoles`); the take prepared as the database prepares it (`prepareTake`). A file that
/// cannot be a character gives its reason instead. A pure function of its inputs, so a job runs it, and the page
/// reads its result back from bytes (`writeDropReading`, `readDropReading`). The reading is the caller's
/// (`DropReading.deinit`).
pub fn readDrop(gpa: Allocator, bytes: []const u8, choices: DropChoices) !DropReading {
    var diagnostic: codecs.bvh.Diagnostic = .{};
    var capture: codecs.bvh.DroppedCapture = codecs.bvh.readDroppedCapture(gpa, bytes, &diagnostic) catch |err| {
        const ran_out_of_memory: bool = err == error.OutOfMemory;
        if (ran_out_of_memory) {
            return error.OutOfMemory;
        }
        return .{ .unreadable = .of(@errorName(err), diagnostic.line) };
    };
    defer capture.deinit();
    const goes_forward: bool = choices.pace > 0;
    assertf(goes_forward, @src(), "readDrop: a take at {d} times its pace", .{choices.pace});
    capture.data.frame_time /= choices.pace;
    const stance: ?CaptureStance = try stanceOfCapture(gpa, capture.data);
    const up_axis: codecs.bvh.UpAxis = upAxisOf(capture, choices.up, stance);
    const units_per_metre: f32 = unitsPerMetreOf(capture, choices.units, stance);
    var roled: RoledTake = switch (try takeWithRoles(gpa, capture.data, units_per_metre, up_axis)) {
        .ready => |ready| ready,
        .missing => |role| return .{ .missing = role },
        .not_in_chain => |role| return .{ .not_in_chain = role },
    };
    const frame_count: usize = roled.take.frame_count;
    const is_too_short: bool = frame_count < min_drop_frames;
    if (is_too_short) {
        roled.deinit(gpa);
        return .{ .too_short = _u32(frame_count) };
    }
    errdefer roled.deinit(gpa);
    const prepared: PreparedTake = try prepareTake(gpa, roled.take, roled.roles, choices.preparation);
    return .{ .character = .{
        .roled = roled,
        .prepared = prepared,
        .units_per_metre = units_per_metre,
        .up_axis = up_axis,
        .up_axis_declared = capture.up_axis_declared,
    } };
}

/// The bytes of a drop's reading begin with these (`writeDropReading`): bytes of another kind, or of a layout this
/// reader does not know, are refused rather than read as a take. Its digit is the layout's version.
const drop_reading_magic: []const u8 = "zimr motion matching drop 6\n";

/// The bytes of a search tree begin with these (`writeSearchTree`), for the same reasons.
const search_tree_magic: []const u8 = "zimr motion matching tree 1\n";

// WHAT A JOB HANDS ITS PAGE AS BYTES (`writeResult`, `readResult`) - a drop's reading, a search tree: its magic, then
// every field in its declared order, each number little-endian in its own width (a `usize` in 64 bits), an enum or a
// union's tag as its value in 32 bits, an optional as a byte saying whether it holds one, a slice as its length and
// then its elements, the arrays of numbers in one copy.

/// Whether a slice of `T` goes to bytes in one copy (`writeValue`): a number of a width every target agrees on, or a
/// vector of them - never `usize`, whose width is the target's.
fn isPlainNumbers(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .int => T != usize and T != isize,
        .float => true,
        .vector => |vector| isPlainNumbers(vector.child),
        else => false,
    };
}

/// One value of a job's result as bytes (`writeResult`), whatever kind of value the result holds - and a compile error
/// for a kind it does not, so a field that a result gains is written, or the build says why not.
fn writeValue(comptime T: type, value: T, out: *Writer) Writer.Error!void {
    switch (@typeInfo(T)) {
        .void => {},
        .bool => try out.writeByte(@intFromBool(value)),
        .int => |int| {
            if (int.bits % 8 != 0) {
                @compileError("writeResult: a " ++ @typeName(T) ++ " is not a whole number of bytes");
            }
            const Wire: type = if (T == usize) u64 else if (T == isize) i64 else T;
            const wire_value: Wire = value;
            try out.writeAll(asBytes(&wire_value));
        },
        .float => {
            if (T != f32) {
                @compileError("writeResult: a job's result holds f32 numbers, not " ++ @typeName(T));
            }
            const bits: u32 = @bitCast(value);
            try writeValue(u32, bits, out);
        },
        .vector => |vector| {
            inline for (0..vector.len) |lane| {
                try writeValue(vector.child, value[lane], out);
            }
        },
        .@"enum" => {
            const tag_value: u32 = @backingInt(value);
            try writeValue(u32, tag_value, out);
        },
        .optional => |optional| {
            if (value) |held| {
                try out.writeByte(1);
                try writeValue(optional.child, held, out);
            } else {
                try out.writeByte(0);
            }
        },
        .array => |array| {
            for (value) |element| {
                try writeValue(array.child, element, out);
            }
        },
        .@"struct" => |info| {
            inline for (info.field_names, info.field_types) |field_name, Field| {
                try writeValue(Field, @field(value, field_name), out);
            }
        },
        .@"union" => |info| {
            const Tag: type = info.tag_type orelse @compileError("writeResult: an untagged union cannot be read");
            const tag: Tag = value;
            try writeValue(Tag, tag, out);
            switch (value) {
                inline else => |payload| try writeValue(@TypeOf(payload), payload, out),
            }
        },
        .pointer => |pointer| {
            if (pointer.size != .slice) {
                @compileError("writeResult: a pointer means nothing in another program: " ++ @typeName(T));
            }
            try writeValue(usize, value.len, out);
            if (comptime isPlainNumbers(pointer.child)) {
                try out.writeAll(sliceAsBytes(value));
            } else {
                for (value) |element| {
                    try writeValue(pointer.child, element, out);
                }
            }
        },
        else => @compileError("writeResult: a job's result holds no " ++ @typeName(T)),
    }
}

/// A job's result as bytes: `magic`, then `result` (`writeValue`).
fn writeResult(
    comptime T: type,
    magic: []const u8,
    result: T,
    out: *Writer,
) Writer.Error!void {
    comptime {
        if (native_endian != .little) {
            @compileError("writeResult copies numbers as they lie in memory: a little-endian target's layout");
        }
    }
    try out.writeAll(magic);
    try writeValue(T, result, out);
}

/// A DROP's READING AS BYTES - what the job that read the drop hands the page (`readDropReading` reads them back, bit
/// for bit).
pub fn writeDropReading(reading: DropReading, out: *Writer) Writer.Error!void {
    return writeResult(DropReading, drop_reading_magic, reading, out);
}

/// A SEARCH TREE AS BYTES - what the job that built it (`TreeBuilder.owner`) hands the page (`readSearchTree` reads
/// them back, bit for bit).
pub fn writeSearchTree(tree: SearchTree, out: *Writer) Writer.Error!void {
    return writeResult(SearchTree, search_tree_magic, tree, out);
}

/// THE BYTES OF A JOB's RESULT, being read (`readResult`): where the next value starts.
const ResultBytes = struct {
    bytes: []const u8,
    next: usize = 0,

    /// The next `count` bytes - `error.MalformedBytes` past the end.
    fn take(cursor: *ResultBytes, count: usize) error{MalformedBytes}![]const u8 {
        const bytes_left: usize = cursor.bytes.len - cursor.next;
        const has_them: bool = count <= bytes_left;
        if (!has_them) {
            return error.MalformedBytes;
        }
        const taken: []const u8 = cursor.bytes[cursor.next..][0..count];
        cursor.next += count;
        return taken;
    }

    fn bytesLeft(cursor: ResultBytes) usize {
        return cursor.bytes.len - cursor.next;
    }
};

/// Why a job's result is not read back (`readDropReading`, `readSearchTree`): no memory, or bytes that its writer did
/// not write.
pub const ReadBackError = Allocator.Error || error{MalformedBytes};

/// What `readValue` allocated for a value, freed: a value read only in part is freed as far as it was read.
fn freeValue(comptime T: type, gpa: Allocator, value: T) void {
    switch (@typeInfo(T)) {
        .optional => |optional| {
            if (value) |held| {
                freeValue(optional.child, gpa, held);
            }
        },
        .array => |array| {
            for (value) |element| {
                freeValue(array.child, gpa, element);
            }
        },
        .@"struct" => |info| {
            inline for (info.field_names, info.field_types) |field_name, Field| {
                freeValue(Field, gpa, @field(value, field_name));
            }
        },
        .@"union" => {
            switch (value) {
                inline else => |payload| freeValue(@TypeOf(payload), gpa, payload),
            }
        },
        .pointer => |pointer| {
            if (comptime !isPlainNumbers(pointer.child)) {
                for (value) |element| {
                    freeValue(pointer.child, gpa, element);
                }
            }
            gpa.free(value);
        },
        else => {},
    }
}

/// One value of a job's result read back (`readResult`), as `writeValue` wrote it; every slice allocated from `gpa`. On
/// an error nothing read is kept.
fn readValue(
    comptime T: type,
    gpa: Allocator,
    cursor: *ResultBytes,
) ReadBackError!T {
    switch (@typeInfo(T)) {
        .void => return {},
        .bool => {
            const byte: u8 = (try cursor.take(1))[0];
            return switch (byte) {
                0 => false,
                1 => true,
                else => error.MalformedBytes,
            };
        },
        .int => {
            const Wire: type = if (T == usize) u64 else if (T == isize) i64 else T;
            const wire_bytes: []const u8 = try cursor.take(@sizeOf(Wire));
            const wire_value: Wire = readInt(Wire, wire_bytes[0..@sizeOf(Wire)], .little);
            const fits: bool = wire_value <= maxInt(T);
            if (!fits) {
                return error.MalformedBytes;
            }
            return @intCast(wire_value);
        },
        .float => {
            const bits: u32 = try readValue(u32, gpa, cursor);
            return @bitCast(bits);
        },
        .vector => |vector| {
            var result: T = undefined;
            inline for (0..vector.len) |lane| {
                result[lane] = try readValue(vector.child, gpa, cursor);
            }
            return result;
        },
        .@"enum" => {
            const tag_value: u32 = try readValue(u32, gpa, cursor);
            return enumFromInt(T, tag_value) orelse error.MalformedBytes;
        },
        .optional => |optional| {
            const holds_a_value: bool = try readValue(bool, gpa, cursor);
            if (!holds_a_value) {
                return null;
            }
            return try readValue(optional.child, gpa, cursor);
        },
        .array => |array| {
            var result: T = undefined;
            var elements_read: usize = 0;
            errdefer {
                for (result[0..elements_read]) |element| {
                    freeValue(array.child, gpa, element);
                }
            }
            for (&result) |*element| {
                element.* = try readValue(array.child, gpa, cursor);
                elements_read += 1;
            }
            return result;
        },
        .@"struct" => |info| {
            var result: T = undefined;
            var fields_read: usize = 0;
            errdefer {
                inline for (info.field_names, info.field_types, 0..) |field_name, Field, field_index| {
                    const field_was_read: bool = field_index < fields_read;
                    if (field_was_read) {
                        freeValue(Field, gpa, @field(result, field_name));
                    }
                }
            }
            inline for (info.field_names, info.field_types) |field_name, Field| {
                @field(result, field_name) = try readValue(Field, gpa, cursor);
                fields_read += 1;
            }
            return result;
        },
        .@"union" => |info| {
            const Tag: type = info.tag_type orelse @compileError("readResult: an untagged union cannot be read");
            const tag: Tag = try readValue(Tag, gpa, cursor);
            switch (tag) {
                inline else => |known_tag| {
                    const Payload: type = @FieldType(T, @tagName(known_tag));
                    const payload: Payload = try readValue(Payload, gpa, cursor);
                    return @unionInit(T, @tagName(known_tag), payload);
                },
            }
        },
        .pointer => |pointer| {
            const element_count: usize = try readValue(usize, gpa, cursor);
            // Every element takes at least a byte, so a length past the bytes left is malformed - checked before the
            // allocation it would size.
            const element_bytes: usize = if (comptime isPlainNumbers(pointer.child)) @sizeOf(pointer.child) else 1;
            const fits_in_the_bytes_left: bool = element_count <= cursor.bytesLeft() / element_bytes;
            if (!fits_in_the_bytes_left) {
                return error.MalformedBytes;
            }
            const elements: []pointer.child = try gpa.alloc(pointer.child, element_count);
            var elements_read: usize = 0;
            errdefer {
                if (comptime !isPlainNumbers(pointer.child)) {
                    for (elements[0..elements_read]) |element| {
                        freeValue(pointer.child, gpa, element);
                    }
                }
                gpa.free(elements);
            }
            if (comptime isPlainNumbers(pointer.child)) {
                @memcpy(sliceAsBytes(elements), try cursor.take(element_count * element_bytes));
                return elements;
            }
            for (elements) |*element| {
                element.* = try readValue(pointer.child, gpa, cursor);
                elements_read += 1;
            }
            return elements;
        },
        else => @compileError("readResult: a job's result holds no " ++ @typeName(T)),
    }
}

/// A job's result read back from the bytes `writeResult` wrote with `magic`, every slice allocated from `gpa`. Bytes of
/// another kind, cut short or running on past the result are `error.MalformedBytes`, and nothing is kept.
fn readResult(
    comptime T: type,
    gpa: Allocator,
    magic: []const u8,
    bytes: []const u8,
) ReadBackError!T {
    var cursor: ResultBytes = .{ .bytes = bytes };
    const first_bytes: []const u8 = try cursor.take(magic.len);
    const is_this_kind: bool = eql(u8, first_bytes, magic);
    if (!is_this_kind) {
        return error.MalformedBytes;
    }
    const result: T = try readValue(T, gpa, &cursor);
    const every_byte_is_read: bool = cursor.bytesLeft() == 0;
    if (!every_byte_is_read) {
        freeValue(T, gpa, result);
        return error.MalformedBytes;
    }
    return result;
}

/// A DROP's READING READ BACK from the bytes `writeDropReading` wrote - in a page, the result of the job that read the
/// drop. Every array is allocated from `gpa` (`DropReading.deinit`). Bytes of another kind, cut short, running on past
/// the reading, or of a mirror that points outside a row (`RowMirror.isWhole`) are `error.MalformedBytes`, and nothing
/// is kept.
pub fn readDropReading(gpa: Allocator, bytes: []const u8) ReadBackError!DropReading {
    var reading: DropReading = try readResult(DropReading, gpa, drop_reading_magic, bytes);
    const can_be_played: bool = switch (reading) {
        .character => |character| of_its_mirror: {
            const mirror: RowMirror = character.prepared.row_mirror orelse break :of_its_mirror true;
            break :of_its_mirror mirror.isWhole(segmentRowWidth(character.prepared.skeleton.jointCount()));
        },
        else => true,
    };
    if (!can_be_played) {
        reading.deinit(gpa);
        return error.MalformedBytes;
    }
    return reading;
}

/// A SEARCH TREE READ BACK from the bytes `writeSearchTree` wrote - in a page, the result of the job that built it -
/// for `SearchTable.installTree`. Its arrays are allocated from `gpa` (`SearchTree.deinit`). Bytes of another kind, cut
/// short, running on past the tree, or of a tree that points outside itself or its table (`zn.BallTree(K).isWhole`: a
/// search follows it without a look) are `error.MalformedBytes`, and nothing is kept.
pub fn readSearchTree(gpa: Allocator, bytes: []const u8) ReadBackError!SearchTree {
    var tree: SearchTree = try readResult(SearchTree, gpa, search_tree_magic, bytes);
    const can_be_searched: bool = tree.isWhole();
    if (!can_be_searched) {
        tree.deinit(gpa);
        return error.MalformedBytes;
    }
    return tree;
}

// ------------------------------------------------------------------------------------------------------------------
// THE CONTROLLER (MM4 and MM5; the plan's 2.4, 7.3 and 7.7 - flomo's ControlledCharacterUpdate, its 13 steps)
// ------------------------------------------------------------------------------------------------------------------

/// The most cursors a controller plays at once (flomo's `MAX_BLEND_CURSORS`).
pub const max_cursors: usize = 10;

/// Two axes of no rotation (flomo's `Rot6dIdentity`).
const identity_two_axis = [6]f32{ 1, 0, 0, 0, 1, 0 };

/// HOW THE CURSORS' BLEND BECOMES THE POSE (the plan's 7.7; flomo's `CursorBlendMode`).
pub const BlendMode = enum {
    /// The blend as it is: the pose the cursors stand at - with the look ahead in the rows, the one they are coming to.
    basic,
    /// A pose dragged after the cursors (Simon's alternative to inertialisation): each step it goes a share of the way
    /// (`dragShare`) to a point as much further along their own move. While they play on, it stands where they stand
    /// (F14, F25); a jump of theirs - a new cursor - is smoothed over about the lookahead time.
    lookahead_dragging,
};

/// HOW A CONTROLLER BLENDS ITS CURSORS (the plan's 7.7, D7): flomo's choices, made settings; the defaults its config's
/// (`flomo_config.json`).
pub const BlendSettings = struct {
    mode: BlendMode = .lookahead_dragging,
    /// About how long a cursor's weight takes to come in, or to go out (flomo's `defaultBlendTime`).
    blend_seconds: f32 = 0.16,
    /// The quicker springs the yaw rate is blended with (flomo's 0.07 s).
    yaw_spring_seconds: f32 = 0.07,
    /// Dragging: the root's velocity dragged as the pose is (flomo always did); the yaw rate dragged too, which flomo
    /// turned off because turns came out imprecise.
    drag_root_velocity: bool = true,
    drag_yaw_rate: bool = false,
    /// At most this many cursors at once, from 1 to `max_cursors` (flomo's 10).
    cursor_count: usize = max_cursors,
};

/// WHAT A TOE DOES THAT IS LEFT TOO FAR BEHIND its place (`FeetSettings.unlock_distance`).
pub const LeftBehind = enum {
    /// It stays where it is held, as near as its leg reaches.
    stays,
    /// It slides there over the floor (flomo's `enableTimedUnlocking`).
    slides,
    /// It steps there (4.7): lifted as high as the distance asks, over its place before it comes down. It waits for the
    /// other foot to be down - unless its own is in the air as it is, or its leg reaches it no more.
    steps,
};

/// HOW A CONTROLLER KEEPS ITS FEET ON THE GROUND (MM5, the plan's H): flomo's choices, made settings; the defaults its
/// config's (`flomo_config.json`), but for the step.
pub const FeetSettings = struct {
    /// The legs reach for the virtual toes (flomo's `enableFootIK`). Without it the pose is the blend's own, and its
    /// feet slide; the virtual toes go on being moved, so that the legs may take them up again at any step.
    leg_ik: bool = true,
    /// A virtual toe left more than `unlock_distance` behind, in metres over the floor, catches up within
    /// `unlock_seconds` - one foot at a time.
    left_behind: LeftBehind = .steps,
    unlock_distance: f32 = 0.18,
    unlock_seconds: f32 = 0.35,
    /// How high a step lifts the toe at the least, in metres: the sole has to clear the floor.
    least_step_height: f32 = 0.04,
};

/// HOW MUCH A CONTROLLER STEERS its character to what it is asked (idea 8 of `motion_matching_better_plan.md`). What a
/// search finds goes about where the stick asks, not quite there; the steering makes up for a share of what is missing,
/// from 0 to 1, by moving the anchor as no take moves it. At 0 the character is left to the takes, flomo's way; at 1 it
/// goes as the virtual control does. THE FEET PAY FOR IT: they stride further than in the takes, as far as the body
/// goes further (`steeredFurther`), and the one that is left behind all the same steps after it.
pub const SteeringSettings = struct {
    /// The share of the way from the takes' own velocity to the virtual control's.
    velocity_share: f32 = 0,
    /// The share of the way from the takes' own turning to the one that has the character face where it is asked to
    /// within about `facing_seconds`, which are over 0, at `ControllerSettings.max_aim_rate` at most. None while no
    /// facing is asked.
    turning_share: f32 = 0,
    facing_seconds: f32 = 0.25,
    /// HOW MANY TIMES AS FAST AS CAPTURED ITS TAKES PLAY, at most, while it is asked to go faster than they go. Asked
    /// for twice their speed it steps 1.4 times as fast and strides 1.4 times as far, about as somebody who walks or
    /// runs does. At 1 its strides alone make up for it, and no leg is long enough: turned right about at 6 m/s it
    /// began to run back by a take of 1.5, its strides were 4.7 times as long, and for half a second both of its feet
    /// lay up to 1.9 m behind it (Dec 29). Not in a stretch, and not while it keeps its balance (`BalanceSettings`).
    most_pace: f32 = 1,
};

/// HOW A CONTROLLER KEEPS ITS CHARACTER TO WHAT A BODY CAN DO (4.32 c of `robotgpu_plan.md`).
///
/// A body speeds up only as something pushes it, and the floor pushes it through the feet that stand. Its push goes
/// through the centre of mass c, or the body would turn over; so, pushed from the place p under those feet, it speeds
/// up over the floor by
///
///     stiffness (c - p),    stiffness = (g + how fast it speeds up upward) / its height,   about 10 a second squared
///
/// TWO RULES THEN MOVE THE CHARACTER, in place of the takes' own root motion and the steering's:
///   * its centre of mass speeds up as it is asked, as far as a place under its standing feet can push it so
///     (`Controller.moveCentre`), and its anchor is wherever its pose then has its centre there;
///   * a foot in the air lands where the next push is needed (`NextStep.furtherFor`).
/// They hold in `ControlMode.motion_matching`, while no stretch plays, and with `SteeringSettings.velocity_share` at 1:
/// the takes say how it moves, and its player where to.
pub const BalanceSettings = struct {
    is_on: bool = false,
    /// THE HELPING HAND: a force on all of the body beside the floor's, as a share of its weight: at most so much, and
    /// so much more for each m/s that the body does not go as it is asked to. A hundredth of the weight does what the
    /// floor would do from a centimetre further out than the feet. As it is here, one who walks on as he is asked has
    /// no help, and one at 1.4 m/s who is to turn back has a quarter of his weight at first.
    help_share: f32 = 0,
    help_share_per_speed: f32 = 0.1,
    /// About how long it takes to go as it is asked, where its feet let it.
    answer_seconds: f32 = 0.2,
    /// The most it is asked to speed up by, in m/s^2, of which it gets what its feet and the helping hand can give.
    /// Null: as much as its virtual control (`ControllerSettings.max_acceleration`).
    most_acceleration: ?f32 = null,
    /// A foot lands no further than this from under the centre of mass, over the floor - or as far as in the take.
    reach_metres: f32 = 0.5,
    /// The search plans from how fast the body goes, and not from the virtual control, which is ahead of it; and that
    /// it speeds up by so much, in m/s^2.
    plans_from_the_body: bool = true,
    planned_acceleration: f32 = 5.92,
    /// How much it counts in the search that a frame's feet stand as its own do (`FeatureKind.support`).
    support_weight: f32 = 1,

    /// The most that the helping hand gives a body whose velocity is `missing` as much, in m/s.
    fn helpShare(balance: BalanceSettings, missing: Vec) f32 {
        return balance.help_share + balance.help_share_per_speed * length3(missing);
    }
};

/// WHAT A CONTROLLER PLAYS (flomo's `AnimationMode`, without the networks').
pub const ControlMode = enum {
    /// The query searched every `search_period_seconds` - sooner after a big change of the stick - and blended to.
    motion_matching,
    /// A random legal frame every `switch_seconds`: the database shown, with no control.
    random_switch,
    /// The take as it is: one cursor at full weight, sent back to the take's first frame at its end - played back
    /// exactly (M-G1).
    playback,
};

/// A CONTROLLER's SETTINGS (the plan's 7.3): flomo's, from its config where it has one.
pub const ControllerSettings = struct {
    mode: ControlMode = .motion_matching,
    blend: BlendSettings = .{},
    feet: FeetSettings = .{},
    steering: SteeringSettings = .{},
    balance: BalanceSettings = .{},
    /// Seconds between searches (flomo's `mmSearchPeriod`).
    search_period_seconds: f32 = 0.23,
    /// THE MIRROR IMAGES of the captures are searched and played too, which every take must then have
    /// (`Database.hasMirrorImages`): twice the motion to choose from, for one more search each time and no memory.
    mirrors: bool = false,
    /// A change of the wanted velocity of more than this (m/s), or of the wanted aim of more than this (the length of
    /// the difference of two unit directions), brings the next search within 0.02 s - at most once every
    /// `early_search_cooldown_seconds` (flomo's input-decided search).
    early_search_velocity_jump: f32 = 1,
    early_search_aim_jump: f32 = 0.5,
    early_search_cooldown_seconds: f32 = 0.2,
    /// Seconds between random switches (flomo's `switchInterval`).
    switch_seconds: f32 = 0.41,
    /// How fast the wanted velocity is chased, in m/s^2: by the virtual control, by the trajectory the query plans, and
    /// by the steering - one acceleration for all (F2, D9; flomo's `virtualControlMaxAcceleration`).
    max_acceleration: f32 = 5.92,
    /// How fast the planned aim turns toward the wanted one, in rad/s: flomo's half a turn in half a second.
    max_aim_rate: f32 = pi / 0.5,
    /// The random switch's draws.
    seed: u32 = 0,
};

/// WHAT THE PLAYER ASKS (flomo's `PlayerControlInput`): a velocity on the floor, in the world, and a direction on the
/// floor to aim at - by which motion, the database's search table of that number (`SearchTable`).
pub const ControlInput = struct {
    velocity: Vec = splat(0),
    aim_direction: Vec = vec(0, 0, 1),
    table: usize = 0,
};

/// WHAT COMES AT A STRETCH's LAST FRAME (`Stretch`): the search takes over, or the frame is held until something else
/// is played.
pub const StretchEnd = enum { search, hold };

/// A STRETCH OF A TAKE to be played as it was captured, with no search until its end (`Controller.playStretch`; 4.6 of
/// `motion_matching_better_plan.md`): how a character lies down, gets up or dances. Its take may be in any search table
/// or in none, and its frames among those left out of a table.
pub const Stretch = struct {
    take: usize,
    /// Both are played.
    first_frame: usize,
    last_frame: usize,
    /// Its mirror image instead, which its take must have (`PreparedTake.row_mirror`).
    mirrored: bool = false,
    /// About how long it takes to come in over what plays, as `BlendSettings.blend_seconds`; 0 is a cut.
    blend_seconds: f32 = 0.16,
    at_the_end: StretchEnd = .search,
};

/// WHERE THE STRETCH THAT PLAYS IS (`Controller.stretchProgress`): the frame of its take that is shown, and how long it
/// has left: none when it is held at its last frame.
pub const StretchProgress = struct {
    stretch: Stretch,
    frame: f64,
    seconds_left: f32,
};

/// THE ROOT's MOTION over a step: its velocity on the floor, in the anchor's frame, and its yaw rate.
const RootMotion = struct {
    velocity: Vec = splat(0),
    yaw_rate: f32 = 0,
};

/// A CURSOR (flomo's `BlendCursor`): one take's rows playing forward, read in place, from `first_frame` to
/// `last_frame`, where it stands still - with the springs of its weight, and the root's motion it sampled this step.
const Cursor = struct {
    take: usize = 0,
    first_frame: usize = 0,
    last_frame: usize = 0,
    /// It plays the take's mirror image.
    mirrored: bool = false,
    /// Seconds after its first frame: where it stood before this step, and where it now stands. In f64, for a stretch
    /// played long: an f32 clock is 29 ms behind after 300 s of sixtieths.
    seconds_before: f64 = 0,
    seconds: f64 = 0,
    target_weight: f32 = 0,
    weight: DoubleSpring(f32) = .atRest(0),
    fast_weight: DoubleSpring(f32) = .atRest(0),
    /// Its share of the cursors' weights, and of their quicker weights - what its sample is blended by.
    normalised_weight: f32 = 0,
    fast_normalised_weight: f32 = 0,
    /// The share of this step that it moved for: 1, less where it came to its last frame, 0 where it stands.
    moved_share: f32 = 0,
    /// The root's motion at the place the cursor left this step (F13), and at the one it left the step before; none
    /// sampled yet when it has just been spawned.
    root: ?RootMotion = null,
    root_before: RootMotion = .{},
    active: bool = false,
};

/// A PLACE AMONG A TAKE's ROWS, read there: on the smooth curve that goes through every row (Catmull and Rom's), where
/// each number is a sum of the four rows around the place. The straight lines from row to row of flomo's way turn a
/// corner at each: with 30 rows a second they pass 0.10 degrees from a runner's joints half way between two rows, the
/// curve 0.015 (F31). EVERY NUMBER THAT IS PLAYED IS READ HERE, so a cursor plays a take's mirror image by this alone.
const RowPlace = struct {
    rows: [4][]const f32,
    weights: [4]f32,
    /// How the rows are read in a mirror, for a cursor that plays the take's mirror image.
    mirror: ?RowMirror,

    /// `seconds` after `cursor`'s first frame, in its take `prepared` - which has no rows before its first nor after
    /// its last.
    fn of(prepared: PreparedTake, cursor: Cursor, seconds: f64) RowPlace {
        const width: usize = segmentRowWidth(prepared.skeleton.jointCount());
        const last_row: usize = prepared.frame_count - 1;
        const row_position: f64 = clamp(
            _f64(cursor.first_frame) + seconds / prepared.frame_seconds,
            0,
            _f64(last_row),
        );
        const row: usize = @trunc(row_position);
        const past_it: f32 = _f32(row_position - _f64(row));
        var place: RowPlace = undefined;
        // the take's first and last rows stand for those that would be beyond them
        for (&place.rows, [_]usize{ row -| 1, row, row + 1, row + 2 }) |*numbers, index| {
            numbers.* = prepared.segment_rows[@min(index, last_row) * width ..][0..width];
        }
        place.weights = .{
            past_it * (-0.5 + past_it * (1 - 0.5 * past_it)),
            1 + past_it * past_it * (-2.5 + 1.5 * past_it),
            past_it * (0.5 + past_it * (2 - 1.5 * past_it)),
            past_it * past_it * (-0.5 + 0.5 * past_it),
        };
        place.mirror = if (cursor.mirrored) prepared.row_mirror else null;
        const has_the_image: bool = !cursor.mirrored or prepared.row_mirror != null;
        assertf(has_the_image, @src(), "take {d} has no mirror image to play", .{cursor.take});
        return place;
    }

    /// The `count` numbers from column `first_column` that are played there, summed side by side. They are much of what
    /// a step does, six a joint and twice a cursor: summed one by one, each asking about the mirror, they made it more
    /// than a tenth slower.
    fn numbersFrom(
        place: RowPlace,
        comptime count: usize,
        first_column: usize,
    ) [count]f32 {
        const Numbers = @Vector(count, f32);
        var sums: Numbers = @splat(0);
        const mirror: RowMirror = place.mirror orelse {
            for (place.rows, place.weights) |row, weight| {
                const own_numbers: Numbers = row[first_column..][0..count].*;
                sums += own_numbers * @as(Numbers, @splat(weight));
            }
            return sums;
        };
        // the take's own, from the columns of the other side, then each with its sign
        const own_columns: []const u32 = mirror.columns[first_column..][0..count];
        for (place.rows, place.weights) |row, weight| {
            var own_numbers: [count]f32 = undefined;
            for (&own_numbers, own_columns) |*own_number, own_column| {
                own_number.* = row[own_column];
            }
            sums += @as(Numbers, own_numbers) * @as(Numbers, @splat(weight));
        }
        const own_signs: Numbers = mirror.signs[first_column..][0..count].*;
        return own_signs * sums;
    }

    /// The number of column `column` that is played there.
    fn number(place: RowPlace, column: usize) f32 {
        return place.numbersFrom(1, column)[0];
    }

    /// Three numbers from `column`, as a vector.
    fn vector(place: RowPlace, column: usize) Vec {
        const xyz: [3]f32 = place.numbersFrom(3, column);
        return vec(xyz[0], xyz[1], xyz[2]);
    }

    /// Joint `joint`'s rotation there, its two axes as the row has them.
    fn axes(place: RowPlace, joint: usize) [6]f32 {
        return place.numbersFrom(6, 6 * joint);
    }

    /// The root's motion there; `motion_column` is where a row's numbers begin after its rotations.
    fn rootMotion(place: RowPlace, motion_column: usize) RootMotion {
        const velocity_column: usize = motion_column + segment_root_velocity_column;
        return .{
            .velocity = vec(place.number(velocity_column), 0, place.number(velocity_column + 1)),
            .yaw_rate = place.number(motion_column + segment_yaw_rate_column),
        };
    }
};

/// `velocity` moved toward `wanted` by at most `largest_change` (flomo's virtual control, and the velocities its query
/// plans).
fn chasedVelocity(velocity: Vec, wanted: Vec, largest_change: f32) Vec {
    const change: Vec = wanted - velocity;
    const change_length: f32 = length3(change);
    const within_reach: bool = change_length <= largest_change;
    if (within_reach) {
        return wanted;
    }
    const has_a_direction: bool = change_length > 1.0e-6;
    if (!has_a_direction) {
        return velocity;
    }
    return velocity + change * splat(largest_change / change_length);
}

/// THE SHARE OF THE WAY A DRAGGED POSE MOVES TOWARD ITS TARGET IN A STEP OF `dt` (F14): dt / (T + dt), T the
/// lookahead. A target T ahead of the frame shown is then held exactly in steady motion: after the step the pose is the
/// frame shown. flomo's dt / max(dt, T) leads steady motion by a frame.
fn dragShare(dt: f32, lookahead_seconds: f32) f32 {
    return dt / (lookahead_seconds + dt);
}

/// HOW A STEP PULLS A VALUE AFTER THE CURSORS' OWN: `share` of the way from where it is to a target, and the target
/// `reach` of the way along the move each cursor makes in the step - 0 is where it stood, 1 where it now stands. When
/// each is one over the other, the pull is EXACT (F25): a value that stood where the cursors stood comes to stand where
/// they now stand, whatever way they went; one that stood elsewhere keeps 1 - share of the difference.
const Pull = struct {
    share: f32,
    reach: f32,

    /// To where the cursors now stand, at once.
    const at_once: Pull = .{ .share = 1, .reach = 1 };
};

/// `direction` on the floor, made unit length - null where it has no heading.
fn floorDirection(direction: Vec) ?Vec {
    const on_the_floor: Vec = vec(direction[0], 0, direction[2]);
    const floor_length: f32 = length3(on_the_floor);
    const has_a_heading: bool = floor_length > 1.0e-6;
    return if (has_a_heading) on_the_floor / splat(floor_length) else null;
}

/// THE TRAJECTORY PLANNED TOWARD `input` by a character that goes at `velocity` and aims along `aim`, both in the
/// world, written into `out_inputs` as the anchor turned by `yaw` sees it: at each future time, the velocity the
/// virtual control would have, chasing the wanted velocity at `max_acceleration` (F2), and its acceleration - none once
/// the wanted velocity is reached; the aim turned toward the wanted one at `max_aim_rate`, and its rate.
fn planTrajectory(
    settings: ControllerSettings,
    features: FeatureSettings,
    velocity: Vec,
    aim: Vec,
    input: ControlInput,
    yaw: f32,
    out_inputs: *FeatureInputs,
) void {
    const velocity_change: Vec = input.velocity - velocity;
    const change_length: f32 = length3(velocity_change);
    const has_a_change: bool = change_length > 1.0e-6;
    const control_acceleration: Vec = if (has_a_change)
        velocity_change * splat(settings.max_acceleration / change_length)
    else
        splat(0);
    const wanted_aim: Vec = floorDirection(input.aim_direction) orelse aim;
    const aim_turn: f32 = signedAngleAboutYUpRad(aim, wanted_aim);
    const turn_sign: f32 = if (aim_turn >= 0) 1 else -1;
    for (features.future_seconds, 0..) |seconds, point| {
        const future_velocity: Vec = chasedVelocity(velocity, input.velocity, settings.max_acceleration * seconds);
        out_inputs.future_velocities[point] = rotateAboutYUp(future_velocity, -yaw);
        const velocity_reached: bool = change_length <= settings.max_acceleration * seconds;
        const future_acceleration: Vec = if (velocity_reached) splat(0) else control_acceleration;
        out_inputs.future_accelerations[point] = rotateAboutYUp(future_acceleration, -yaw);
        const largest_turn: f32 = settings.max_aim_rate * seconds;
        const aim_reached: bool = @abs(aim_turn) <= largest_turn;
        const future_aim: Vec = if (aim_reached) wanted_aim else rotateAboutYUp(aim, turn_sign * largest_turn);
        out_inputs.future_aim_directions[point] = rotateAboutYUp(future_aim, -yaw);
        out_inputs.future_aim_rates[point] = if (aim_reached) 0 else turn_sign * settings.max_aim_rate;
    }
}

/// How often the anchor's place is written into its history, and how long it is kept (flomo's 10 ms and 0.5 s).
const history_sample_seconds: f64 = 0.01;
const history_seconds: f64 = 0.5;
/// Room for the kept history: one sample every `history_sample_seconds` at most, and one more.
const history_capacity: usize = 64;

/// THE ANCHOR's RECENT PLACES (flomo's `positionHistory`): a ring of samples, oldest first, each with its time on the
/// controller's own clock (F1).
const AnchorHistory = struct {
    positions: [history_capacity]Vec = undefined,
    seconds: [history_capacity]f64 = undefined,
    first: usize = 0,
    count: usize = 0,

    /// Where the `index`th oldest sample is in the ring.
    fn slotOf(history: *const AnchorHistory, index: usize) usize {
        return (history.first + index) % history_capacity;
    }

    /// `position` written at `now` when `history_sample_seconds` have passed since the newest sample, and the samples
    /// older than `history_seconds` let go.
    fn sample(history: *AnchorHistory, position: Vec, now: f64) void {
        const has_samples: bool = history.count > 0;
        if (has_samples) {
            const newest_seconds: f64 = history.seconds[history.slotOf(history.count - 1)];
            const too_soon: bool = now - newest_seconds < history_sample_seconds;
            if (too_soon) {
                return;
            }
        }
        const is_full: bool = history.count == history_capacity;
        if (is_full) {
            history.first = history.slotOf(1);
            history.count -= 1;
        }
        const slot: usize = history.slotOf(history.count);
        history.positions[slot] = position;
        history.seconds[slot] = now;
        history.count += 1;
        const oldest_kept_seconds: f64 = now - history_seconds;
        while (history.count > 0 and history.seconds[history.first] < oldest_kept_seconds) {
            history.first = history.slotOf(1);
            history.count -= 1;
        }
    }

    /// The sample whose time is nearest `target_seconds` - the oldest of equally near ones - or null with none.
    fn nearest(history: *const AnchorHistory, target_seconds: f64) ?Vec {
        var best: ?Vec = null;
        var best_gap: f64 = 0;
        for (0..history.count) |index| {
            const slot: usize = history.slotOf(index);
            const gap: f64 = @abs(history.seconds[slot] - target_seconds);
            const is_nearer: bool = best == null or gap < best_gap;
            if (is_nearer) {
                best = history.positions[slot];
                best_gap = gap;
            }
        }
        return best;
    }
};

/// How high a step lifts a toe for each metre that it is left behind (`VirtualToe.stepOff`).
const step_height_a_metre: f32 = 0.2;

/// The last part of a step's time, in which the toe only comes down: it is over its place by then.
const coming_down_share: f32 = 0.2;

/// A leg that falls this much short of its toe, in metres, does not reach it any more.
const out_of_reach_from: f32 = 0.02;

/// A VIRTUAL TOE (flomo's `virtualToePos`): where a foot's toe is held in the world. It follows the place the blend has
/// for the toe, but over the floor no faster than the takes move theirs: a foot that stands in the takes stands in the
/// world, whatever the blend and the anchor do. The leg IK reaches for it.
pub const VirtualToe = struct {
    position: Vec = splat(0),
    /// Where the toe would be if nothing held it: the blend's place for it, dragged as the pose is - in the anchor's
    /// frame, and in the world.
    free_from_anchor: Vec = splat(0),
    free_position: Vec = splat(0),
    /// Where the pose alone has the toe, in the world: its free place is further on by what the steering, or the
    /// balance, takes it further.
    pose_position: Vec = splat(0),
    /// Catching up: how many seconds of it are left - none when the toe is not - and how far behind it began.
    unlock_seconds_left: f32 = 0,
    unlock_start_distance: f32 = 0,
    /// It does so in a step, and how high that lifts it halfway; or it slides, and how high it was when it began to.
    is_a_step: bool = false,
    lift: f32 = 0,
    /// By how much its leg fell short of it at the last step, in metres.
    leg_short_by: f32 = 0,
    /// How far its heel is lifted about it so that the leg reaches it, in radians, and what is left at least of what
    /// that was a step ago (`LegStretch`).
    heel_lift: f32 = 0,
    least_heel_lift: f32 = 0,
    /// Its foot stands on the floor and can push (`BalanceSettings`).
    stands: bool = false,
    /// How fast it went over the floor in the last step, in the world.
    velocity: Vec = splat(0),

    /// THE TOE LET GO, wherever it is, to slide: from here on it may be no further behind its free place than a
    /// distance that shrinks to nothing within `unlock_seconds`, slowly at both ends (`catchUp`). One that was in the
    /// middle of a step comes down on the way.
    fn letGo(toe: *VirtualToe, unlock_seconds: f32) void {
        toe.unlock_seconds_left = unlock_seconds;
        toe.unlock_start_distance = length3(overTheFloor(toe.free_position - toe.position));
        toe.is_a_step = false;
        toe.lift = toe.position[1] - toe.free_position[1];
    }

    /// THE TOE LIFTED, to step to its free place instead.
    fn stepOff(toe: *VirtualToe, settings: FeetSettings) void {
        toe.letGo(settings.unlock_seconds);
        toe.is_a_step = true;
        toe.lift = @max(step_height_a_metre * toe.unlock_start_distance, settings.least_step_height);
    }

    /// A step of `dt` seconds of a toe that was let go. Once its time is up it is on its free place - or, if it
    /// stepped there, where its foot came down: from when it is over its place, nothing pulls it there any more.
    fn catchUp(toe: *VirtualToe, unlock_seconds: f32, dt: f32) void {
        const way_ends_at: f32 = if (toe.is_a_step) coming_down_share else 0;
        const is_over_its_place: bool = toe.is_a_step and toe.unlock_seconds_left <= way_ends_at * unlock_seconds;
        toe.unlock_seconds_left = @max(toe.unlock_seconds_left - dt, 0);
        const has_time_left: bool = toe.unlock_seconds_left > 0;
        const time_left: f32 = if (has_time_left) toe.unlock_seconds_left / unlock_seconds else 0;
        const share_left: f32 = smootherStep01((time_left - way_ends_at) / (1 - way_ends_at));
        const furthest_behind: f32 = toe.unlock_start_distance * share_left;
        const way: Vec = overTheFloor(toe.free_position - toe.position);
        const distance_behind: f32 = length3(way);
        const is_pulled: bool = distance_behind > furthest_behind and !is_over_its_place;
        if (is_pulled) {
            toe.position += way * splat(1 - furthest_behind / distance_behind);
        }
        const lift_share: f32 = if (toe.is_a_step) smootherStep01(2 * @min(time_left, 1 - time_left)) else share_left;
        toe.position[1] = toe.free_position[1] + toe.lift * lift_share;
    }
};

/// Slower than this in the takes, in m/s, a character stands or turns more than it walks, and its stride says less and
/// less of where the steering takes its feet.
const least_stride_speed: f32 = 0.8;

/// HOW MUCH FURTHER ON THAN IN THE TAKES A TOE BELONGS under a character that the steering moves at `steering_velocity`
/// besides the takes' `own_velocity`; the takes have the toe `from_anchor`, all three as the world has them. With x
/// that way and v the own velocity, the anchor comes over the toe in x . v / |v|^2 seconds, or was over it so long ago,
/// and in that time the steering carries it so much further. A foot that stands in the takes then stands in the world,
/// and one in the air comes down further on.
fn steeredFurther(from_anchor: Vec, own_velocity: Vec, steering_velocity: Vec) Vec {
    const speed_squared: f32 = @max(dot3(own_velocity, own_velocity), least_stride_speed * least_stride_speed);
    return steering_velocity * splat(dot3(from_anchor, own_velocity) / speed_squared);
}

/// Within about how long a character comes to the pace that it is to have (`SteeringSettings.most_pace`). Takes that go
/// slower than `least_hurried_speed`, in m/s, count as going so fast: off a stand it hurries as much as its speed asks.
const pace_seconds: f32 = 0.05;
const least_hurried_speed: f32 = 1;

/// HOW MANY TIMES AS FAST AS IN THE TAKES ITS TOES GO over the floor: as its body does, but twice at most.
fn steeredPace(own_velocity: Vec, steering_velocity: Vec) f32 {
    const least_own_speed: f32 = 0.4;
    const own_speed: f32 = length3(own_velocity);
    const speed: f32 = length3(own_velocity + steering_velocity);
    return @min(1 + (speed - own_speed) / @max(own_speed, least_own_speed), 2);
}

/// WHAT THE TOES DO IN THE TAKES the cursors play, blended and put in the world: what a step of the virtual toes
/// follows.
const ToesOfTakes = struct {
    /// How fast each toe goes over the floor.
    speeds: [2]f32,
    /// Where each toe is heading: what its free place is pulled toward (`Pull`), the lookahead ahead of the pose.
    places_ahead: [2]Vec,
    /// How much faster the left toe moves over the floor than the right one; under zero where the right one does.
    speed_difference: f32,
    /// How many times as fast as that the toes of a steered character go (`steeredPace`).
    pace: f32 = 1,
};

/// THE VIRTUAL TOES MOVED FOR A STEP of `dt` seconds (flomo's steps 9 to 11; the plan's 2.4). Only their places over
/// the floor are held: each toe's height is its free place's, and what a step lifts it.
fn moveVirtualToes(
    toes: *[2]VirtualToe,
    takes: ToesOfTakes,
    settings: FeetSettings,
    dt: f32,
) void {
    const places_before: [2]Vec = .{ toes[0].position, toes[1].position };

    // 9. EACH TOWARD ITS FREE PLACE, at most a tenth faster than the takes move it when it is slow (0.5 m/s), three
    // tenths when it is fast (2 m/s): a planted foot stays, and a foot in the air can make up for being late. Under a
    // steered character the takes' own speeds count for as many times as much as its pace says.
    const slow_allowance: f32 = 1.1;
    const fast_allowance: f32 = 1.3;
    for (toes, takes.speeds) |*toe, speed_in_takes| {
        const way: Vec = overTheFloor(toe.free_position - toe.position);
        const way_length: f32 = length3(way);
        const allowance: f32 = lerp(slow_allowance, fast_allowance, smoothStep(0.5, 2, speed_in_takes));
        const longest_step: f32 = speed_in_takes * takes.pace * allowance * dt;
        const share: f32 = if (way_length > longest_step) longest_step / way_length else 1;
        toe.position += way * splat(share);
        toe.position[1] = toe.free_position[1];
    }

    // 10. THE DIFFERENCE OF THEIR SPEEDS brought to the takes' own, so that one foot swings while the other stands: the
    // toe that should be faster hurried toward its place ahead, or slowed down along its own step - each toe's part of
    // the correction its share of the speed in the takes, and a small error corrected softly.
    var steps: [2]Vec = undefined;
    var speeds: [2]f32 = undefined;
    for (&steps, &speeds, toes, places_before) |*step, *speed, toe, place_before| {
        step.* = overTheFloor(toe.position - place_before);
        speed.* = length3(step.*) / dt;
    }
    const either_moves: bool = speeds[0] + speeds[1] > 1.0e-4;
    if (either_moves) {
        const wanted_difference: f32 = takes.speed_difference * takes.pace;
        const error_now: f32 = wanted_difference - (speeds[0] - speeds[1]);
        const corrected_in_full_from: f32 = @max(0.2, 0.5 * @abs(wanted_difference));
        const correction: f32 = error_now * smoothStep(0, corrected_in_full_from, @abs(error_now));
        const speed_in_takes: f32 = takes.speeds[0] + takes.speeds[1];
        const left_share: f32 = if (speed_in_takes > 1.0e-4) takes.speeds[0] / speed_in_takes else 0.5;
        const speed_changes: [2]f32 = .{ correction * left_share, -correction * (1 - left_share) };
        for (toes, 0..) |*toe, side| {
            const speed_change: f32 = speed_changes[side];
            const is_hurried: bool = speed_change > 0;
            if (is_hurried) {
                const way: Vec = overTheFloor(takes.places_ahead[side] - toe.position);
                const way_length: f32 = length3(way);
                const has_a_way: bool = way_length > 1.0e-6;
                if (has_a_way) {
                    toe.position += way * splat(@min(speed_change * dt / way_length, 1));
                }
            } else if (speeds[side] > 1.0e-6) {
                const kept_share: f32 = @max(speeds[side] + speed_change, 0) / speeds[side];
                toe.position += steps[side] * splat(kept_share - 1);
            }
        }
    }

    // 11. CATCHING UP: a toe held too far behind its free place is let go, unless the other one is.
    for (toes, 0..) |*toe, side| {
        const other: VirtualToe = toes[1 - side];
        const distance_behind: f32 = length3(overTheFloor(toe.free_position - toe.position));
        const is_left_behind: bool = toe.unlock_seconds_left == 0 and other.unlock_seconds_left == 0 and
            distance_behind > settings.unlock_distance;
        if (is_left_behind) {
            switch (settings.left_behind) {
                .stays => {},
                .slides => toe.letGo(settings.unlock_seconds),
                .steps => {
                    const is_in_the_air: bool = takes.speeds[side] > stepping_toe_speed;
                    const other_is_down: bool = takes.speeds[1 - side] <= stepping_toe_speed;
                    const is_out_of_reach: bool = toe.leg_short_by > out_of_reach_from;
                    const may_step: bool = is_in_the_air or other_is_down or is_out_of_reach;
                    if (may_step) {
                        toe.stepOff(settings);
                    }
                },
            }
        }
        const is_catching_up: bool = toe.unlock_seconds_left > 0;
        if (is_catching_up) {
            toe.catchUp(settings.unlock_seconds, dt);
        }
    }
}

/// A take's track between two of its frames.
fn placeAt(places: []const Vec, frame_position: f32) Vec {
    const frame: usize = @trunc(frame_position);
    const next: usize = @min(frame + 1, places.len - 1);
    return lerp(places[frame], places[next], frame_position - _f32(frame));
}

fn yawAt(yaws: []const f32, frame_position: f32) f32 {
    const frame: usize = @trunc(frame_position);
    const next: usize = @min(frame + 1, yaws.len - 1);
    return lerpAngleRad(yaws[frame], yaws[next], frame_position - _f32(frame));
}

/// `v`, or as much of it as is `longest` long.
fn noLongerThan(v: Vec, longest: f32) Vec {
    const own_length: f32 = length3(v);
    return if (own_length > longest) v * splat(longest / own_length) else v;
}

/// THE NEXT STAND OF A FOOT IN A TAKE (`NextStep.of`), seen from where its centre of mass is now, in its anchor's
/// frame.
const NextStep = struct {
    /// In how many seconds the foot lands: none for one that stands.
    seconds: f32,
    /// How long it stands from then on; for one that stands, from now.
    stand_seconds: f32,
    /// How fast the centre of mass goes over the floor when it lands, and where the toe stands from there.
    centre_velocity: Vec,
    place: Vec,
    /// How long it then is until the other foot lands, how fast the root goes by then, and how much a push from aside
    /// speeds the body up in that time, while it stands (`CentreTrack.stiffnesses`).
    step_seconds: f32,
    velocity_after: Vec,
    stiffness: f32,

    /// HOW MUCH FURTHER FROM UNDER THE BODY THAN IN ITS TAKE THE FOOT IS TO LAND, in the world, where its anchor is
    /// turned by `yaw`: so that the body, which arrives there at the velocity `arriving` (`Controller.velocityAhead`),
    /// goes as it is asked to, at `asked`, by the time that the next foot lands.
    ///
    /// Over a foot set down f ahead of it a body slows, and speeds up again: it is pushed away from that foot by r^2
    /// for each metre that it is from it - g over its height in a walk, twice that in a run. One that goes at v as the
    /// foot lands goes at v cosh(r T) - f r sinh(r T) by T seconds later. The captured body did so over its own
    /// foothold. So one that arrives faster than it by V, and is to go on faster than it by W, sets its foot down
    /// further ahead by
    ///
    ///     (V cosh(r T) - W) / (r sinh(r T)),    0.34 V - 0.13 W for a step of half a second:
    ///
    /// one that is to stop or to turn back plants it ahead and is pushed back by it, and one that is to speed up leaves
    /// it behind. No further from under it, though, than `reach_metres`, or than the captured body did.
    fn furtherFor(
        next: NextStep,
        arriving: Vec,
        asked: Vec,
        yaw: f32,
        reach_metres: f32,
    ) Vec {
        const rate: f32 = sqrt(next.stiffness);
        const growth: f32 = exp(rate * @min(next.step_seconds, next.stand_seconds));
        const step_cosh: f32 = (growth + 1 / growth) / 2;
        const step_sinh: f32 = (growth - 1 / growth) / 2;
        const arrives_faster: Vec = arriving - rotateAboutYUp(next.centre_velocity, yaw);
        const goes_on_faster: Vec = asked - rotateAboutYUp(next.velocity_after, yaw);
        const further: Vec = (arrives_faster * splat(step_cosh) - goes_on_faster) / splat(rate * step_sinh);
        const own_place: Vec = rotateAboutYUp(next.place, yaw);
        return noLongerThan(own_place + further, @max(reach_metres, length3(own_place))) - own_place;
    }

    /// `of`, or, where the take ends before the foot has landed, as if it stood there under the body for good.
    fn orStanding(prepared: PreparedTake, cursor: Cursor, side: usize) NextStep {
        return NextStep.of(prepared, cursor, side) orelse .{
            .seconds = 0,
            .stand_seconds = 1,
            .centre_velocity = splat(0),
            .place = splat(0),
            .step_seconds = 1,
            .velocity_after = splat(0),
            .stiffness = gravity,
        };
    }

    /// Of the character's foot `side`, where `cursor` stands in its take `prepared`; null where the take ends first.
    fn of(prepared: PreparedTake, cursor: Cursor, side: usize) ?NextStep {
        const own_side: usize = if (cursor.mirrored) 1 - side else side;
        const frame_seconds: f32 = prepared.frame_seconds;
        const last_frame: usize = prepared.frame_count - 1;
        const frame_position: f32 = @min(
            _f32(cursor.first_frame) + _f32(cursor.seconds / prepared.frame_seconds),
            _f32(last_frame),
        );
        const foothold: Foothold = firstFoothold(prepared.footholds[own_side], .last_frame, frame_position) orelse
            return null;
        const landing: f32 = @max(_f32(foothold.first_frame), frame_position);
        const after: ?Foothold = firstFoothold(prepared.footholds[1 - own_side], .first_frame, landing + 0.5);
        const least_step_seconds: f32 = 0.2;
        const most_step_seconds: f32 = 1;
        const step_seconds: f32 = if (after) |next|
            clamp((_f32(next.first_frame) - landing) * frame_seconds, least_step_seconds, most_step_seconds)
        else
            most_step_seconds;
        const yaw: f32 = yawAt(prepared.anchor.yaws, frame_position);
        const centres: []const Vec = prepared.centre.positions;
        const centre_then: Vec = placeAt(centres, landing);
        const end: f32 = @min(landing + step_seconds / frame_seconds, _f32(last_frame));
        const mirror: Vec = vec(if (cursor.mirrored) -1 else 1, 1, 1);
        const end_frame: usize = @trunc(end);
        const landing_frame: usize = @trunc(landing);
        const lift_off: usize = @min(foothold.last_frame, end_frame);
        const first_standing: usize = @min(landing_frame, lift_off);
        var stiffness_sum: f32 = 0;
        for (prepared.centre.stiffnesses[first_standing .. lift_off + 1]) |stiffness| {
            stiffness_sum += stiffness;
        }
        const velocity_then: Vec = placeAt(prepared.centre.velocities, landing);
        return .{
            .seconds = (landing - frame_position) * frame_seconds,
            .stand_seconds = @max(_f32(foothold.last_frame) - landing, 1) * frame_seconds,
            .centre_velocity = intoAnchorFrame(overTheFloor(velocity_then), yaw) * mirror,
            .place = intoAnchorFrame(overTheFloor(foothold.place - centre_then), yaw) * mirror,
            .step_seconds = step_seconds,
            .velocity_after = intoAnchorFrame(overTheFloor(placeAt(prepared.motion.velocities, end)), yaw) * mirror,
            .stiffness = @max(stiffness_sum / _f32(lift_off + 1 - first_standing), least_stiffness),
        };
    }
};

/// HOW THE FEET OF A CHARACTER THAT KEEPS ITS BALANCE ARE TO MOVE (`moveBalancingToes`).
const FeetToMove = struct {
    /// What the take that leads has each foot do next, whether its body flies now - and this one goes up, so that it
    /// can - for how long no foot has stood, and how much it runs (`runsAt`).
    steps: [2]NextStep,
    take_flies: bool,
    air_seconds: f32,
    runs: f32,
    /// How high each toe is over the floor when its foot, turned as in the pose, just touches it: with the toe itself,
    /// or, where the toe points up, with the heel.
    floor_heights: [2]f32,
    /// How far outside of its feet the place is that would stop the body, and that place.
    falls_by: f32,
    stops_at: Vec,
    /// Where the pose alone had the toes a step ago.
    pose_places_before: [2]Vec,
    /// Which of them the body needs: over the other one alone it would fall.
    are_needed: [2]bool,
};

/// THE FEET OF A CHARACTER THAT KEEPS ITS BALANCE (`BalanceSettings`), MOVED FOR A STEP of `dt` seconds. The take that
/// leads says which of them should stand, and what pushes the body has the last word: a foot that stands is lifted only
/// once the other one stands and the body does not need it more, or as the captured body flies too.
///
/// IN THE AIR it goes as in the pose, and the way that it is aside from there turns, by the time that it lands, into
/// the way that it is to land aside (`NextStep.furtherFor`). IT LANDS BY THE CLOCK, on its heel or its toe: when its
/// step ends it comes down where it is, near its place or not, for a body that no foot pushes falls. One that waited
/// until it was within 4 cm of its place, which goes on with the body, came down late, and nothing stood for a third of
/// the time.
///
/// A foot steps by itself, whatever the take does, once its leg no longer reaches it - a leg at its full length pushes
/// nothing - and so does the further one when the body goes over feet that both stand, in the take as here.
fn moveBalancingToes(toes: *[2]VirtualToe, feet: FeetToMove, dt: f32) void {
    const own_step_seconds: f32 = 0.3;
    const own_step_height: f32 = 0.08;
    const most_speed: f32 = 8;
    const most_climbing: f32 = 2.5;
    const least_landing_seconds: f32 = 0.1;
    const gives_way_metres: f32 = 0.03;
    const longest_reach: f32 = 0.08;
    const longest_flight: f32 = 0.3;
    const first_to_land: usize = if (feet.steps[0].seconds <= feet.steps[1].seconds) 0 else 1;
    const both_stand: bool = toes[0].stands and toes[1].stands;
    const take_stands: bool = feet.steps[0].seconds == 0 and feet.steps[1].seconds == 0;
    const further_side: usize = if (length3(overTheFloor(toes[0].position - feet.stops_at)) >
        length3(overTheFloor(toes[1].position - feet.stops_at))) 0 else 1;
    for (toes, feet.steps, feet.floor_heights, 0..) |*toe, step, floor_height, side| {
        const other_stands: bool = toes[1 - side].stands;
        const stood: bool = toe.stands;
        if (stood) {
            const can_go: bool = other_stands and !feet.are_needed[side];
            const is_lifted_in_the_take: bool = step.seconds > 0 and (can_go or feet.take_flies);
            const saves_the_body: bool = both_stand and take_stands and feet.falls_by > gives_way_metres and
                side == further_side;
            const is_a_little_far: bool = toe.leg_short_by > out_of_reach_from and step.seconds == 0 and other_stands;
            const is_too_far: bool = toe.leg_short_by > longest_reach;
            const steps_by_itself: bool = saves_the_body or is_a_little_far or is_too_far;
            toe.stands = !(is_lifted_in_the_take or steps_by_itself);
            toe.unlock_seconds_left = if (steps_by_itself and !is_lifted_in_the_take) own_step_seconds else 0;
        } else {
            toe.unlock_seconds_left = @max(toe.unlock_seconds_left - dt, 0);
        }
        if (toe.stands) {
            toe.position[1] = floor_height;
            continue;
        }
        const is_its_own_step: bool = toe.unlock_seconds_left > 0;
        const planned_seconds: f32 = if (is_its_own_step) toe.unlock_seconds_left else step.seconds;
        const lands_first: bool = !other_stands and side == first_to_land;
        const flight_left: f32 = @max(longest_flight * feet.runs - feet.air_seconds, 0);
        const landing_seconds: f32 = if (lands_first) @min(planned_seconds, flight_left) else planned_seconds;
        const is_to_stand: bool = landing_seconds == 0;
        const share_left: f32 = 1 - dt / @max(landing_seconds + dt, least_landing_seconds);
        const aside_now: Vec = toe.position - feet.pose_places_before[side];
        const aside_at_landing: Vec = toe.free_position - toe.pose_position;
        const aside: Vec = lerp(aside_at_landing, aside_now, share_left * share_left);
        const way: Vec = overTheFloor(toe.pose_position + aside - toe.position);
        const way_length: f32 = length3(way);
        toe.position += way * splat(if (way_length > most_speed * dt) most_speed * dt / way_length else 1);
        const step_time: f32 = toe.unlock_seconds_left / own_step_seconds;
        const own_height: f32 = own_step_height * smootherStep01(2 * @min(step_time, 1 - step_time));
        const height_in_the_air: f32 = @max(toe.free_position[1], floor_height + own_height);
        const climb: f32 = (if (is_to_stand) floor_height else height_in_the_air) - toe.position[1];
        toe.position[1] += clamp(climb, -most_climbing * dt, most_climbing * dt);
        const has_come_down: bool = toe.position[1] <= floor_height + 0.005;
        toe.stands = is_to_stand and has_come_down;
    }
}

/// THE PLACE NEAREST TO `wanted` UNDER THE FEET: in the shape around `corners`, all of them on the floor as it is.
fn nearestUnderFeet(corners: []const Vec, wanted: Vec) Vec {
    // the edges of the shape are among the lines from corner to corner, and none of those leaves it
    var nearest: Vec = corners[0];
    var least_distance: f32 = floatMax(f32);
    for (corners, 1..) |from, others| {
        for (corners[others..]) |to| {
            const line: Vec = to - from;
            const along: f32 = clamp01(dot3(wanted - from, line) / @max(dot3(line, line), 1.0e-12));
            const place: Vec = from + line * splat(along);
            const distance: f32 = length3(wanted - place);
            const is_nearer: bool = distance < least_distance;
            if (is_nearer) {
                nearest = place;
                least_distance = distance;
            }
        }
    }
    // seen from outside, all of it lies on the nearest place's side
    const way: Vec = nearest - wanted;
    for (corners) |corner| {
        const lies_the_other_way: bool = dot3(corner - wanted, way) <= 0;
        if (lies_the_other_way) {
            return wanted;
        }
    }
    return nearest;
}

/// THE PUSH ON A BODY (`Push.toward`).
const Push = struct {
    /// How much it speeds the centre of mass up over the floor, in m/s^2.
    acceleration: Vec = splat(0),
    /// What of it is help: a force from outside, as a share of the body's weight.
    help: Vec = splat(0),

    /// THE PUSH THAT COMES NEAREST TO SPEEDING A BODY UP BY `wanted`, in m/s^2, no more than `max_acceleration`. The
    /// floor speeds a body up away from the place that it pushes, by `stiffness` for each metre that its `centre` of
    /// mass is from there, and it pushes under the feet, whose soles have the `corners`. What is missing then is the
    /// helping hand's, up to `help_share` of the body's weight.
    fn toward(
        wanted: Vec,
        centre: Vec,
        stiffness: f32,
        corners: []const Vec,
        help_share: f32,
        max_acceleration: f32,
    ) Push {
        const asked: Vec = noLongerThan(wanted, max_acceleration);
        var from_the_floor: Vec = splat(0);
        const the_floor_pushes: bool = corners.len > 0 and stiffness > least_stiffness;
        if (the_floor_pushes) {
            const asked_place: Vec = centre - asked / splat(stiffness);
            from_the_floor = (centre - nearestUnderFeet(corners, asked_place)) * splat(stiffness);
        }
        const helped: Vec = noLongerThan(asked - from_the_floor, help_share * gravity);
        return .{ .acceleration = from_the_floor + helped, .help = helped / splat(gravity) };
    }
};

/// HOW THE CENTRE OF MASS SWAYS IN THE TAKES over a step, in the anchor's frame as the step begins.
const Sway = struct {
    /// How much faster than the root it goes over the floor at the step's end, and by how much that changed: a walker
    /// is fastest as one foot takes over from the other, and goes a little toward the one it stands on.
    velocity: Vec = splat(0),
    change: Vec = splat(0),
    /// How much a push from aside speeds it up (`CentreTrack.stiffnesses`).
    stiffness: f32 = 0,

    /// Over the move of a cursor that turned at `yaw_rate`, from the place `before` in its take to `now`.
    fn of(
        before: RowPlace,
        now: RowPlace,
        motion_column: usize,
        yaw_rate: f32,
        dt: f32,
    ) Sway {
        const column: usize = motion_column + segment_sway_column;
        const velocity_before: Vec = vec(before.number(column), 0, before.number(column + 1));
        const velocity_now: Vec = vec(now.number(column), 0, now.number(column + 1));
        const velocity: Vec = rotateAboutYUp(velocity_now, yaw_rate * dt);
        return .{
            .velocity = velocity,
            .change = velocity - velocity_before,
            .stiffness = now.number(motion_column + segment_stiffness_column),
        };
    }

    fn add(sum: *Sway, other: Sway, weight: f32) void {
        sum.velocity += other.velocity * splat(weight);
        sum.change += other.change * splat(weight);
        sum.stiffness += other.stiffness * weight;
    }

    /// In a take a while after where `cursor` stands in it, seen from where its anchor stands now; no change of it.
    fn ahead(prepared: PreparedTake, cursor: Cursor, seconds_ahead: f32) Sway {
        const last_frame: f32 = _f32(prepared.frame_count - 1);
        const played_frames: f32 = _f32(cursor.seconds / prepared.frame_seconds);
        const frame_now: f32 = @min(_f32(cursor.first_frame) + played_frames, last_frame);
        const frame_then: f32 = @min(frame_now + seconds_ahead / prepared.frame_seconds, last_frame);
        const yaw: f32 = yawAt(prepared.anchor.yaws, frame_now);
        const velocity: Vec =
            placeAt(prepared.centre.velocities, frame_then) - placeAt(prepared.motion.velocities, frame_then);
        const frame: usize = @trunc(frame_then);
        return .{
            .velocity = intoAnchorFrame(overTheFloor(velocity), yaw) * vec(if (cursor.mirrored) -1 else 1, 1, 1),
            .stiffness = prepared.centre.stiffnesses[frame],
        };
    }
};

/// How far behind the ankle and beyond the toe joint the floor can push a foot, and how far to each side, in metres.
const heel_metres: f32 = 0.05;
const toe_tip_metres: f32 = 0.07;
const half_sole_metres: f32 = 0.04;
/// A toe higher than this over where it stands is in the air, in metres.
const toe_off_metres: f32 = 0.025;

/// No fall is reckoned further ahead than this, in seconds: small errors grow with it.
const most_foreseen_seconds: f32 = 0.6;

/// Asked to go nowhere, a character slower than this, in m/s, is at rest if its feet can hold it.
const resting_speed: f32 = 0.25;
const resting_metres: f32 = 0.05;

/// WHAT THE VIRTUAL TOES DO when the anchor is pulled.
pub const PulledToes = enum {
    /// They stay where they are in the world: a planted foot does not slide, its leg takes the pull up. For small
    /// pulls, step after step.
    stay,
    /// They go along with the body. For a large pull at once - half a metre, after a shove - where a toe left behind
    /// would have its leg reach back for it.
    go_along,
};

/// A PULL ON THE ANCHOR (`Controller.pullAnchor`).
pub const AnchorPull = struct {
    /// Where to: a place on the floor, its height not read, and a yaw, gone to the shorter way round.
    position: Vec,
    yaw: f32,
    /// How much of the way, from 0 to 1.
    share: f32,
    toes: PulledToes = .stay,
};

/// HOW FAR `shown` IS TURNED FROM `played`: the rotation vector that turns `played` into it from the left (`turnedBy`),
/// the shorter way round.
fn turnBetween(shown: Quat, played: Quat) Vec {
    return quat2Vel(qmul(shown, conjugate(played)));
}

/// `rotation` turned from the left by a rotation vector.
fn turnedBy(turn: Vec, rotation: Quat) Quat {
    return qmul(rotateQuatByAngularVel(quat_identity, turn, 1), rotation);
}

/// A turn has two rotation vectors, one each way round: of `turn`'s, the one nearer to `near`.
fn sameTurnNear(turn: Vec, near: Vec) Vec {
    const angle: f32 = length3(turn);
    const has_an_axis: bool = angle > 1.0e-6;
    if (!has_an_axis) {
        return turn;
    }
    const the_other_way: Vec = turn * splat((angle - 2 * pi) / angle);
    const is_nearer: bool = length3(the_other_way - near) < length3(turn - near);
    return if (is_nearer) the_other_way else turn;
}

/// Where the anchor of a take's row stands when it is turned by `yaw` and the row's root is over the same spot as
/// `root_position`. `motion_column` is where a row's numbers begin after its rotations.
fn anchorOfRoot(
    root_position: Vec,
    row: RowPlace,
    motion_column: usize,
    yaw: f32,
) Vec {
    const root_from_anchor: Vec = row.vector(motion_column + segment_root_position_column);
    return overTheFloor(root_position - rotateAboutYUp(root_from_anchor, yaw));
}

/// THE ANCHOR OF A TAKE's ROW LAID UNDER A BODY: turned so that the row's root is turned as nearly as the body's as a
/// turn on the floor allows, and placed so that the two roots are over one spot (`anchorOfRoot`). It compares the whole
/// rotations, so that it holds for a body that lies on its side, where a facing fails (F26). Of a body that is half a
/// turn over from the row it may be any yaw: one is as near as another.
fn anchorUnder(body_root: Pose, row: RowPlace, motion_column: usize) AnchorPlace {
    const yaw: f32 = nearestYawRad(qmul(body_root.rot, conjugate(fromTwoAxis(row.axes(0)))));
    return .{ .position = anchorOfRoot(body_root.pos, row, motion_column, yaw), .yaw = yaw };
}

/// How far a body's joint `joint`, whose rotation is `rotation`, is turned from a take's row under it, whose anchor is
/// turned by `anchor_yaw`: in its parent's frame, or the root in the anchor's.
fn turnFromRow(
    rotation: Quat,
    joint: usize,
    row: RowPlace,
    anchor_yaw: f32,
) Vec {
    const is_the_root: bool = joint == 0;
    const as_the_row_has_it: Quat = if (is_the_root) qmul(quatFromYawYUp(-anchor_yaw), rotation) else rotation;
    return turnBetween(as_the_row_has_it, fromTwoAxis(row.axes(joint)));
}

/// HOW FAR A BODY IS FROM A FRAME OF A TAKE (`gapToBody`): the joint that is turned the furthest from the frame's, by
/// how much, and how much higher or lower the root is.
pub const BodyGap = struct {
    worst_joint: usize,
    worst_joint_rad: f32,
    root_metres: f32,
};

/// HOW FAR `body` IS FROM A FRAME OF A TAKE laid under it (`anchorUnder`): what a start there has to close, and so how
/// long it should take (`Controller.startFromBody`).
pub fn gapToBody(database: *const Database, body: Body, take_frame: TakeFrame) BodyGap {
    const prepared: PreparedTake = database.takes.items[take_frame.take];
    const joint_count: usize = prepared.skeleton.jointCount();
    const motion_column: usize = 6 * joint_count;
    const standing: Cursor = .{
        .take = take_frame.take,
        .first_frame = take_frame.frame,
        .mirrored = take_frame.mirrored,
    };
    const row: RowPlace = .of(prepared, standing, 0);
    const anchor: AnchorPlace = anchorUnder(body.now.root(), row, motion_column);
    const row_root_position: Vec = row.vector(motion_column + segment_root_position_column);
    var gap: BodyGap = .{
        .worst_joint = 0,
        .worst_joint_rad = 0,
        .root_metres = @abs(body.now.root_position[1] - row_root_position[1]),
    };
    for (body.now.local_rotations, 0..) |rotation, joint| {
        const turn: f32 = length3(turnFromRow(normalizeQuat(rotation), joint, row, anchor.yaw));
        const is_the_worst_yet: bool = turn > gap.worst_joint_rad;
        if (is_the_worst_yet) {
            gap.worst_joint = joint;
            gap.worst_joint_rad = turn;
        }
    }
    return gap;
}

/// THE FRAME THAT A BODY GOES ON FROM BEST (`Controller.nearestToBody`), its distance in the search table, and how far
/// the body is from it.
pub const BodyMatch = struct {
    take_frame: TakeFrame,
    squared_distance: f32,
    gap: BodyGap,
};

/// WHAT A CHARACTER PUT ON A BODY PLAYS (`Controller.startFromBody`): a frame and on from it, as if a search had found
/// it; or a stretch (`Controller.playStretch`).
pub const BodyStart = union(enum) {
    frame: TakeFrame,
    stretch: Stretch,
};

/// Whether the foot of `leg` of `body` stands: its toe or its heel is on the floor, and goes no faster than in a foot
/// that rolls over the floor. `prepared` says how high they are on it.
fn bodyStandsOn(
    body: Body,
    leg: LegJoints,
    skeleton: character_flow.Skeleton,
    prepared: PreparedTake,
) bool {
    const highest_toe: f32 = prepared.standing_toe_height + toe_off_metres;
    const highest_ankle: f32 = prepared.standing_ankle_height + heel_off_metres;
    const joints: [2]usize = .{ leg.toe, leg.foot };
    for (joints, [2]f32{ highest_toe, highest_ankle }, [2]f32{ stepping_toe_speed, rolling_ankle_speed }) |
        joint,
        highest,
        fastest,
    | {
        const place: Vec = body.now.jointPlace(skeleton, joint).pos;
        const way: Vec = overTheFloor(place - body.before.jointPlace(skeleton, joint).pos);
        const is_on_the_floor: bool = place[1] < highest and length3(way) <= fastest * body.seconds_between;
        if (is_on_the_floor) {
            return true;
        }
    }
    return false;
}

/// What `body` moves on, asked to go at `asked_speed`, seen from an anchor turned by `yaw`.
fn supportOfBody(
    body: Body,
    skeleton: character_flow.Skeleton,
    prepared: PreparedTake,
    yaw: f32,
    asked_speed: f32,
) Support {
    const centre: Vec = centreOfPose(body.now, skeleton, prepared.parts);
    const centre_before: Vec = centreOfPose(body.before, skeleton, prepared.parts);
    const velocity: Vec = (centre - centre_before) / splat(body.seconds_between);
    var support: Support = .{
        .stands = undefined,
        .places = undefined,
        .velocity = rotateAboutYUp(velocity, -yaw),
        .runs = runsAt(@max(length3(overTheFloor(velocity)), asked_speed)),
    };
    for (&support.stands, &support.places, prepared.roles.legs) |*stands, *place, leg| {
        stands.* = bodyStandsOn(body, leg, skeleton, prepared);
        const toe: Vec = body.now.jointPlace(skeleton, leg.toe).pos;
        place.* = rotateAboutYUp(overTheFloor(toe - centre), -yaw);
    }
    return support;
}

/// ONE GAP between what is shown and what is played, as a character is put on a body: how wide it was - a rotation
/// vector, or metres - and how fast it was widening, a second.
const Gap = struct {
    width: Vec = splat(0),
    rate: Vec = splat(0),
};

/// How fast the floor pushes a character up out of it, in m/s (`ClosingGap.heldUpBy`).
const floor_push_speed: f32 = 0.5;

/// How long the speeds of a body that a character is put on last, at most (`ClosingGap`).
const most_speed_seconds: f32 = 0.2;

/// What is left, `seconds` on, of something that goes away smoothly in `all_seconds`: a share of it, none when they are
/// over.
fn shareLeft(seconds: f32, all_seconds: f32) f32 {
    const is_over: bool = seconds >= all_seconds;
    return if (is_over) 0 else 1 - smootherStep01(seconds / all_seconds);
}

/// How high the lowest joint of a pose is.
fn lowestJoint(positions: []const Vec) f32 {
    var lowest: f32 = floatMax(f32);
    for (positions) |position| {
        lowest = @min(lowest, position[1]);
    }
    return lowest;
}

/// THE GAP TO THE BODY THAT THE CHARACTER WAS PUT ON (`Controller.startFromBody`), closing: what is laid over whatever
/// he plays, so that he is the body at first and moves as it moves. Of a gap x0 wide that widened at v0 there is left,
/// t seconds on,
///
///     (1 - S(t / T)) x0 + (1 - S(t / Tv)) t v0
///
/// where S is `smootherStep01`, T `closing_seconds`, and Tv the same but no longer than `most_speed_seconds`. So it
/// starts with the body's own speeds and no jump of acceleration, and at T it is nothing. A critically damped spring
/// would be at its hardest at once: one that closes in 0.1 s takes a fifth of the gap in the first sixtieth.
///
/// THE FLOOR STOPS A BODY THAT FALLS (`heldUpBy`): while the gap closes no joint is shown under it, or under the lowest
/// one of the body or of the played motion where that is lower still - all of the character is held up by as much.
/// Fallen at 3 m/s it would else go on for a moment, 18 cm into the floor. But the floor does not throw him up: a limb
/// that only swings through it is let through.
const ClosingGap = struct {
    /// Each joint's rotation, in its parent's frame, the root's in the anchor's. The caller's memory, as the pose's is.
    joints: []Gap,
    /// The root's height, the only gap that its place has: over the floor the anchor stands under it.
    root: Gap = .{},
    /// What the leg IK takes from a leg whose toe is in its place already - its thigh, its shin and its foot, each in
    /// its parent's frame (F32) - so that the body's own legs are shown at first.
    legs: [2][3]Vec = @splat(@splat(splat(0))),
    /// How high the body's lowest joint was.
    lowest_at_first: f32 = 0,
    /// How far all of him is held up now, and how high his root would be if he were not.
    held_up_by: f32 = 0,
    root_height: f32 = 0,
    /// What the body had of speed over the floor, and of turning, that the take has not: the anchor takes it over. A
    /// body that was shoved goes on and slows, where a gap that closes would pull it back; in the world, so that one
    /// that spins goes on the way it was shoved.
    velocity: Vec = splat(0),
    yaw_rate: f32 = 0,
    /// How fast each toe of the body went over the floor. The virtual toes go as fast at first, and then more and more
    /// as the takes' do: one that stands does not leap up to the speed of the take's, nor does one that slides stop
    /// dead.
    toe_speeds: [2]f32 = @splat(0),
    seconds: f32 = 0,
    closing_seconds: f32 = 0,

    fn isOpen(closing: ClosingGap) bool {
        return closing.seconds < closing.closing_seconds;
    }

    /// The share of its width that is left.
    fn widthShare(closing: ClosingGap) f32 {
        return shareLeft(closing.seconds, closing.closing_seconds);
    }

    /// How long the body's own speeds last: as long as the gap, but no longer than `most_speed_seconds`.
    fn speedSeconds(closing: ClosingGap) f32 {
        return @min(closing.closing_seconds, most_speed_seconds);
    }

    /// The share of them that is left.
    fn speedShare(closing: ClosingGap) f32 {
        return shareLeft(closing.seconds, closing.speedSeconds());
    }

    /// What is left of `gap`.
    fn left(closing: ClosingGap, gap: Gap) Vec {
        return gap.width * splat(closing.widthShare()) + gap.rate * splat(closing.seconds * closing.speedShare());
    }

    /// How far the floor holds him up after a step of `dt` seconds that has brought his root to `root_height` and his
    /// lowest joint `under_the_floor`. It takes hold as fast as the root comes down and lets go as fast as that comes
    /// up by itself: he stays where he fell. Beyond that it moves him at `floor_push_speed` at most, both ways - but
    /// for what must be gone when the gap has closed.
    fn heldUpBy(
        closing: *ClosingGap,
        under_the_floor: f32,
        root_height: f32,
        dt: f32,
    ) f32 {
        const root_rises_by: f32 = root_height - closing.root_height;
        const most_push: f32 = floor_push_speed * dt;
        const seconds_left: f32 = closing.closing_seconds - closing.seconds;
        const let_go_by: f32 = @max(most_push, closing.held_up_by * dt / seconds_left);
        const least: f32 = closing.held_up_by - @max(root_rises_by, 0) - let_go_by;
        const most: f32 = closing.held_up_by + @max(-root_rises_by, 0) + most_push;
        closing.held_up_by = clamp(under_the_floor, least, most);
        closing.root_height = root_height;
        return closing.held_up_by;
    }
};

/// THE CONTROLLER (the plan's 7.3; flomo's `ControlledCharacter`): a character driven over a database - its cursors,
/// its pose and where it stands, the virtual control the stick steers, and the anchor's recent history. `step` does
/// flomo's update, in its order, in one function. Its database must keep the skeleton it was made with.
pub const Controller = struct {
    settings: ControllerSettings,
    /// The anchor: where the character stands on the floor, and its yaw (radians about +y).
    anchor_position: Vec = splat(0),
    anchor_yaw: f32 = 0,
    /// How fast the last step moved it over the floor, in the world: as the takes go (`root_velocity`), as it is
    /// steered, and as a body went that it has just been put on.
    anchor_velocity: Vec = splat(0),
    /// The pose of the last step, its legs reaching for the virtual toes (`FeetSettings.leg_ik`): each joint's local
    /// position and rotation - the root's in the anchor's frame - and its place and rotation in the world.
    local_positions: []Vec,
    local_rotations: []Quat,
    global_positions: []Vec,
    global_rotations: []Quat,
    /// THE POSE BEFORE THE LEG IK, as the rows hold poses: each joint's rotation as two axes, and the root's place from
    /// the anchor; the toes' are `VirtualToe.free_from_anchor`. Each step pulls it after the cursors' own
    /// (`target_rotations`, a step's work) - the first at once, from no pose at all. The axes stay as the sums make
    /// them, neither unit nor square: made a rotation between a sum and a pull, they would no longer land on the take
    /// (F25).
    dragged_rotations: [][6]f32,
    target_rotations: [][6]f32,
    dragged_root_position: Vec = splat(0),
    is_posed: bool = false,
    /// The root's motion this step: its velocity in the anchor's frame, and its yaw rate.
    root_velocity: Vec = splat(0),
    yaw_rate: f32 = 0,
    /// The toes' velocities this step, blended from the cursors' rows, in the anchor's frame (F3: one central
    /// difference) - what the query reads.
    toe_velocities: [2]Vec = .{ splat(0), splat(0) },
    /// Where the toes are in the last step's pose before the leg IK, in the anchor's frame - what the query reads,
    /// since the takes' rows know nothing of the IK.
    toes_before_ik: [2]Vec,
    /// The virtual toes, and whether a step has put them down.
    virtual_toes: [2]VirtualToe = @splat(.{}),
    virtual_toes_are_down: bool = false,
    /// How much of the leg IK the pose has, before it is eased: all of it, but none in a stretch, whose legs and feet
    /// are the capture's own. It goes from one to the other in `FeetSettings.unlock_seconds`.
    leg_ik_share: f32 = 1,
    /// What is left of the gap to the body that the character was put on (`startFromBody`).
    closing: ClosingGap,
    cursors: [max_cursors]Cursor = @splat(.{}),
    /// The one spawned last, which the others fade for.
    leading_cursor: usize = 0,
    /// The stretch that it plays, in place of what the mode would have (`playStretch`).
    playing_stretch: ?Stretch = null,
    /// How long it takes to come in, when that is not the settings' to say (`Stretch.blend_seconds`).
    own_blend_seconds: ?f32 = null,
    /// The virtual control: a velocity chasing the wanted one at `max_acceleration` (flomo's smoothed velocity).
    control_velocity: Vec = splat(0),
    /// What the steering adds to the root's own motion (`SteeringSettings`): a velocity over the floor, in the world,
    /// and a yaw rate.
    steering_velocity: Vec = splat(0),
    steering_yaw_rate: DoubleSpring(f32) = .atRest(0),
    /// ITS CENTRE OF MASS (`BalanceSettings`), as the last step left it: where it is over the floor, in the world, how
    /// fast it goes, and how much it was sped up by what pushed it, in m/s^2.
    centre_position: Vec = splat(0),
    centre_velocity: Vec = splat(0),
    centre_push: Vec = splat(0),
    /// Whether these are its own: not before a step has posed it, or it was put on a body.
    has_a_centre: bool = false,
    /// So many times as fast as they were captured its takes play now (`SteeringSettings.most_pace`).
    pace: f32 = 1,
    /// Its soles' corners on the floor, as the last step left them, in the world (`soleOf`).
    soles: [2][4]Vec = @splat(@splat(splat(0))),
    /// THE HELPING HAND in the last step: its force over the floor, in the world, as a share of the body's weight.
    help: Vec = splat(0),
    /// It is asked to go nowhere, and its feet hold it where it is.
    is_at_rest: bool = false,
    /// THE PLACE THAT WOULD STOP IT, pushed from there: as far ahead of its centre of mass as it goes in about 0.31 s;
    /// and how far outside of the feet that stand that is. No foot stands: as far as can be.
    stops_at: Vec = splat(0),
    falls_by: f32 = 0,
    /// How fast its centre of mass goes up, and for how long no foot has stood.
    centre_rise: f32 = 0,
    air_seconds: f32 = 0,
    /// Which feet that body needs (`FeetToMove.are_needed`).
    needed_feet: [2]bool = @splat(false),
    /// In how many seconds each foot lands, as the take that leads has it: none for one that is to stand.
    landing_seconds: [2]f32 = @splat(0),
    /// In the anchor's frame: by how much the leg IK moved its centre of mass from where the pose has it; and from
    /// where, half way between its toes, the pose has it.
    centre_moved_by_ik: Vec = splat(0),
    centre_from_toes: Vec = splat(0),
    /// How high it is.
    centre_height: f32 = 1,
    /// The searches' timer, the early search's cooldown, and the wanted input as sampled every 15 ms.
    search_timer_seconds: f32 = 0,
    early_search_cooldown_seconds: f32 = 0,
    input_sample_timer_seconds: f32 = 0,
    /// Null: a body has just been taken over, and what the input was is not known.
    sampled_input: ?ControlInput = .{},
    /// The random switch's timer, and how many draws it has made.
    switch_timer_seconds: f32 = 0,
    switch_count: u32 = 0,
    /// The controller's own clock (F1), and the anchor's history on it.
    clock_seconds: f64 = 0,
    history: AnchorHistory = .{},
    /// The last search: its query as gathered and as normalised, where it landed, and how many searches there were.
    query: [max_row_width]f32 = @splat(0),
    normalised_query: [max_row_width]f32 = @splat(0),
    last_search: ?SearchResult = null,
    search_count: u32 = 0,
    /// The search table that the last step's search looked into: another one asked for is searched at once.
    searched_table: usize = 0,

    /// A controller for `database`'s skeleton, standing at the origin facing +z, its pose the skeleton at rest until
    /// its first step. It needs a database with a take; its arrays are the caller's (`deinit`).
    pub fn init(
        gpa: Allocator,
        database: *const Database,
        settings: ControllerSettings,
    ) Allocator.Error!Controller {
        assertf(database.takes.items.len > 0, @src(), "Controller.init: a database with no take", .{});
        const cursor_count: usize = settings.blend.cursor_count;
        const cursor_count_allowed: bool = cursor_count >= 1 and cursor_count <= max_cursors;
        assertf(cursor_count_allowed, @src(), "Controller.init: {d} cursors, from 1 to {d}", .{
            cursor_count,
            max_cursors,
        });
        const skeleton: character_flow.Skeleton = database.takes.items[0].skeleton;
        const legs: [2]LegJoints = database.takes.items[0].roles.legs;
        const joint_count: usize = skeleton.jointCount();
        const local_positions: []Vec = try gpa.alloc(Vec, joint_count);
        errdefer gpa.free(local_positions);
        const local_rotations: []Quat = try gpa.alloc(Quat, joint_count);
        errdefer gpa.free(local_rotations);
        const global_positions: []Vec = try gpa.alloc(Vec, joint_count);
        errdefer gpa.free(global_positions);
        const global_rotations: []Quat = try gpa.alloc(Quat, joint_count);
        errdefer gpa.free(global_rotations);
        const dragged_rotations: [][6]f32 = try gpa.alloc([6]f32, joint_count);
        errdefer gpa.free(dragged_rotations);
        const target_rotations: [][6]f32 = try gpa.alloc([6]f32, joint_count);
        errdefer gpa.free(target_rotations);
        const joint_gaps: []Gap = try gpa.alloc(Gap, joint_count);
        @memcpy(local_positions, skeleton.offsets);
        @memset(local_rotations, quat_identity);
        character_flow.forwardKinematics(
            skeleton.parents,
            local_positions,
            local_rotations,
            global_positions,
            global_rotations,
        );
        @memset(dragged_rotations, identity_two_axis);
        @memset(target_rotations, identity_two_axis);
        var controller: Controller = .{
            .settings = settings,
            .local_positions = local_positions,
            .local_rotations = local_rotations,
            .global_positions = global_positions,
            .global_rotations = global_rotations,
            .dragged_rotations = dragged_rotations,
            .target_rotations = target_rotations,
            .toes_before_ik = .{ global_positions[legs[0].toe], global_positions[legs[1].toe] },
            .closing = .{ .joints = joint_gaps },
        };
        controller.history.sample(controller.anchor_position, controller.clock_seconds);
        return controller;
    }

    pub fn deinit(controller: *Controller, gpa: Allocator) void {
        gpa.free(controller.local_positions);
        gpa.free(controller.local_rotations);
        gpa.free(controller.global_positions);
        gpa.free(controller.global_rotations);
        gpa.free(controller.dragged_rotations);
        gpa.free(controller.target_rotations);
        gpa.free(controller.closing.joints);
        controller.* = undefined;
    }

    /// THIS CONTROLLER MADE AS `other` IS, one of the same database: asked the same from here on, the two play the
    /// same, to the bit. Each keeps its own arrays. So what a character is about to do can be looked at and taken back.
    pub fn copyFrom(controller: *Controller, other: *const Controller) void {
        const own: Controller = controller.*;
        controller.* = other.*;
        @memcpy(own.local_positions, other.local_positions);
        @memcpy(own.local_rotations, other.local_rotations);
        @memcpy(own.global_positions, other.global_positions);
        @memcpy(own.global_rotations, other.global_rotations);
        @memcpy(own.dragged_rotations, other.dragged_rotations);
        @memcpy(own.target_rotations, other.target_rotations);
        @memcpy(own.closing.joints, other.closing.joints);
        controller.local_positions = own.local_positions;
        controller.local_rotations = own.local_rotations;
        controller.global_positions = own.global_positions;
        controller.global_rotations = own.global_rotations;
        controller.dragged_rotations = own.dragged_rotations;
        controller.target_rotations = own.target_rotations;
        controller.closing.joints = own.closing.joints;
    }

    /// How many cursors play.
    pub fn activeCursorCount(controller: *const Controller) usize {
        var count: usize = 0;
        for (controller.cursors) |cursor| {
            if (cursor.active) {
                count += 1;
            }
        }
        return count;
    }

    /// THE CONTROLLER PUT AT FRAME `frame` OF TAKE `take`: standing where the take's anchor stands there, with its yaw,
    /// playing it with one cursor at full weight and no other. The pose, the history and the virtual toes start over.
    pub fn startAt(
        controller: *Controller,
        database: *const Database,
        take: usize,
        frame: usize,
    ) void {
        const prepared: PreparedTake = database.takes.items[take];
        controller.anchor_position = prepared.anchor.positions[frame];
        controller.anchor_yaw = prepared.anchor.yaws[frame];
        controller.cursors = @splat(.{});
        controller.pace = 1;
        controller.is_posed = false;
        controller.virtual_toes_are_down = false;
        controller.leg_ik_share = 1;
        controller.closing.closing_seconds = 0;
        controller.anchor_velocity = splat(0);
        controller.steering_velocity = splat(0);
        controller.steering_yaw_rate = .atRest(0);
        controller.has_a_centre = false;
        controller.history = .{};
        controller.history.sample(controller.anchor_position, controller.clock_seconds);
        controller.spawnCursor(database, .{ .take = _u32(take), .frame = _u32(frame) }, true);
    }

    /// Whether its searches look at the mirror images too, which every take must then have.
    fn searchesMirrorImages(controller: *const Controller, database: *const Database) bool {
        const mirrors: bool = controller.settings.mirrors;
        const has_them: bool = !mirrors or database.hasMirrorImages();
        assertf(has_them, @src(), "ControllerSettings.mirrors: a take that has no mirror image", .{});
        return mirrors;
    }

    /// THE FRAME THAT A BODY GOES ON FROM BEST toward what `input` asks (4.8), in the table that it asks for, or null
    /// where that holds none: the search that a step makes, its query gathered from the body by the same measures - the
    /// anchor it would have (`rawAnchor`), its toes and its head from there, the way it came, and the trajectory
    /// planned from its own speed and aim. The controller, whose settings plan it, is left as it is.
    pub fn nearestToBody(
        controller: *const Controller,
        database: *const Database,
        heap: *SearchHeap,
        body: Body,
        input: ControlInput,
    ) ?BodyMatch {
        const table: *const SearchTable = database.searchTable(input.table);
        const holds_frames: bool = table.frames.len > 0;
        if (!holds_frames) {
            return null;
        }
        const features: FeatureSettings = database.features;
        const inputs: FeatureInputs = controller.queryInputsOfBody(database, body, input);
        const width: usize = features.rowWidth();
        var query: [max_row_width]f32 = undefined;
        var normalised_query: [max_row_width]f32 = undefined;
        const mirrors: bool = controller.searchesMirrorImages(database);
        const found: SearchResult = table.searchFor(
            heap,
            features,
            inputs,
            mirrors,
            query[0..width],
            normalised_query[0..width],
        ) orelse return null;
        return .{
            .take_frame = found.take_frame,
            .squared_distance = found.squared_distance,
            .gap = gapToBody(database, body, found.take_frame),
        };
    }

    /// What `nearestToBody`'s query is written from: `queryInputs`, of a body.
    fn queryInputsOfBody(
        controller: *const Controller,
        database: *const Database,
        body: Body,
        input: ControlInput,
    ) FeatureInputs {
        const features: FeatureSettings = database.features;
        const prepared: PreparedTake = database.takes.items[0];
        const skeleton: character_flow.Skeleton = prepared.skeleton;
        const roles: TakeRoles = prepared.roles;
        const places: RolePlaces = .ofBody(skeleton, body.now, roles);
        const anchor: AnchorPlace = rawAnchor(places, roles, prepared.preparation.anchor);
        var inputs: FeatureInputs = undefined;
        for (roles.legs, &inputs.toe_positions, &inputs.toe_velocities) |leg, *toe_position, *toe_velocity| {
            const toe: Vec = body.now.jointPlace(skeleton, leg.toe).pos;
            const toe_before: Vec = body.before.jointPlace(skeleton, leg.toe).pos;
            toe_position.* = rotateAboutYUp(toe - anchor.position, -anchor.yaw);
            toe_velocity.* = rotateAboutYUp((toe - toe_before) / splat(body.seconds_between), -anchor.yaw);
        }
        inputs.support = supportOfBody(body, skeleton, prepared, anchor.yaw, length3(input.velocity));
        inputs.head_position = rotateAboutYUp(places.head.pos - anchor.position, -anchor.yaw);
        const anchor_before: Vec = body.anchorBefore(anchor.position, features.past_seconds);
        inputs.past_anchor_position = rotateAboutYUp(anchor_before - anchor.position, -anchor.yaw);
        const aim: Vec = aimOfPose(prepared.preparation.aim_from, places, roles);
        planTrajectory(controller.settings, features, body.floorVelocity(), aim, input, anchor.yaw, &inputs);
        return inputs;
    }

    /// THE CHARACTER PUT WHERE A BODY IS, to go on from there (4.8). His pose is the body's at once; from the next step
    /// on he moves as the body moved, and within `closing_seconds` becomes what `start` plays (`ClosingGap`) - how long
    /// that should be is the caller's to say, from the gap (`gapToBody`). Everything starts over, the clock too: the
    /// same start gives the same bits, whatever was played before it, and the next search is a whole period away.
    ///   * WHERE HE STANDS: the take's anchor is laid under the body (`anchorUnder`).
    ///   * THE FEET: a toe that stands is held where it stands. One in the middle of a step rides on the pose's own for
    ///     as long as the body's speeds last, then lands. In a stretch both ride, and the legs are the capture's
    ///     (`playStretch`).
    pub fn startFromBody(
        controller: *Controller,
        database: *const Database,
        body: Body,
        start: BodyStart,
        closing_seconds: f32,
    ) void {
        const skeleton: character_flow.Skeleton = database.takes.items[0].skeleton;
        const legs: [2]LegJoints = database.takes.items[0].roles.legs;
        const joint_count: usize = controller.local_rotations.len;
        const is_on_the_skeleton: bool = body.now.local_rotations.len == joint_count and
            body.before.local_rotations.len == joint_count and skeleton.jointCount() == joint_count;
        assertf(is_on_the_skeleton, @src(), "startFromBody: a body of {d} joints, then of {d}, a character of {d}", .{
            body.before.local_rotations.len,
            body.now.local_rotations.len,
            joint_count,
        });
        const takes_time: bool = closing_seconds > 0 and body.seconds_between > 0;
        assertf(takes_time, @src(), "startFromBody: a gap closed in {d} s, poses {d} s apart", .{
            closing_seconds,
            body.seconds_between,
        });

        // 1. EVERYTHING STARTS OVER, but for the settings and the arrays: one cursor, at full weight at once.
        const kept: Controller = controller.*;
        const take: usize = switch (start) {
            .frame => |take_frame| take_frame.take,
            .stretch => |stretch| stretch.take,
        };
        controller.* = .{
            .settings = kept.settings,
            .local_positions = kept.local_positions,
            .local_rotations = kept.local_rotations,
            .global_positions = kept.global_positions,
            .global_rotations = kept.global_rotations,
            .dragged_rotations = kept.dragged_rotations,
            .target_rotations = kept.target_rotations,
            .toes_before_ik = @splat(splat(0)),
            .closing = .{ .joints = kept.closing.joints, .closing_seconds = closing_seconds },
            .is_posed = true,
            .virtual_toes_are_down = true,
            .control_velocity = body.floorVelocity(),
            .sampled_input = null,
            .search_timer_seconds = kept.settings.search_period_seconds,
            .switch_timer_seconds = kept.settings.switch_seconds,
            .searched_table = database.take_places.items[take].table orelse 0,
        };
        switch (start) {
            .frame => |take_frame| controller.spawnCursor(database, take_frame, true),
            .stretch => |stretch| controller.playStretch(database, stretch),
        }

        // 2. WHERE HE STANDS, and where he would stand after a step as long as the body's two poses are apart, the body
        // and the take both going on: what the body has of speed over the floor and of turning that the take has not is
        // the anchor's to carry. It turns by what the body turns about the vertical, less what the row's root does, and
        // not to the yaw under the body then, which half a turn over from the row leaps by radians (`anchorUnder`).
        const prepared: PreparedTake = database.takes.items[take];
        const motion_column: usize = 6 * joint_count;
        const cursor: *Cursor = &controller.cursors[controller.leading_cursor];
        const end_seconds: f64 = _f64(cursor.last_frame - cursor.first_frame) * prepared.frame_seconds;
        const next_seconds: f64 = @min(body.seconds_between, end_seconds);
        const row: RowPlace = .of(prepared, cursor.*, 0);
        const next_row: RowPlace = .of(prepared, cursor.*, next_seconds);
        const root_now: Pose = body.now.root();
        const root_next: Pose = body.rootNext();
        const anchor: AnchorPlace = anchorUnder(root_now, row, motion_column);
        const body_turn: Vec = turnBetween(root_next.rot, root_now.rot);
        const row_turn: Vec = turnBetween(fromTwoAxis(next_row.axes(0)), fromTwoAxis(row.axes(0)));
        const anchor_turn: f32 = body_turn[1] - row_turn[1];
        const next_yaw: f32 = anchor.yaw + anchor_turn;
        const next_position: Vec = anchorOfRoot(root_next.pos, next_row, motion_column, next_yaw);
        controller.anchor_position = anchor.position;
        controller.anchor_yaw = anchor.yaw;
        const root_motion: RootMotion = row.rootMotion(motion_column);
        cursor.root = root_motion;
        controller.root_velocity = root_motion.velocity;
        controller.yaw_rate = root_motion.yaw_rate;
        const per_second: f32 = 1 / body.seconds_between;
        const moved_share: f32 = _f32(next_seconds) * per_second;
        const velocity: Vec = (next_position - anchor.position) * splat(per_second);
        const takes_velocity: Vec = rotateAboutYUp(root_motion.velocity, anchor.yaw) * splat(moved_share);
        controller.closing.velocity = velocity - takes_velocity;
        controller.closing.yaw_rate = anchor_turn * per_second - root_motion.yaw_rate * moved_share;

        // 3. THE GAPS that are left, their widths now and their rates over that step; and what is played, which is the
        // take's row.
        for (controller.closing.joints, controller.dragged_rotations, 0..) |*gap, *dragged, joint| {
            const width: Vec = turnFromRow(normalizeQuat(body.now.local_rotations[joint]), joint, row, anchor.yaw);
            const width_next: Vec = turnFromRow(body.rotationNext(joint), joint, next_row, next_yaw);
            gap.* = .{ .width = width, .rate = (sameTurnNear(width_next, width) - width) * splat(per_second) };
            dragged.* = row.axes(joint);
        }
        const root_column: usize = motion_column + segment_root_position_column;
        const height: f32 = body.now.root_position[1] - row.vector(root_column)[1];
        const height_next: f32 = root_next.pos[1] - next_row.vector(root_column)[1];
        const height_rate: f32 = (height_next - height) * per_second;
        controller.closing.root = .{ .width = vec(0, height, 0), .rate = vec(0, height_rate, 0) };
        controller.dragged_root_position = row.vector(root_column);
        controller.closing.root_height = body.now.root_position[1];
        const toe_moves: [2]Vec = controller.poseFromAnchor(skeleton, legs, 0);
        controller.closing.lowest_at_first = lowestJoint(controller.global_positions);

        // 4. THE CENTRE OF MASS, the body's own; and THE TOES, put down where the body has them, and their speeds.
        const keeps_its_balance: bool = controller.settings.balance.is_on;
        if (keeps_its_balance) {
            const centre: Vec = centreOfPose(body.now, skeleton, prepared.parts);
            const centre_before: Vec = centreOfPose(body.before, skeleton, prepared.parts);
            controller.centre_position = overTheFloor(centre);
            controller.centre_velocity = overTheFloor(centre - centre_before) * splat(per_second);
            controller.has_a_centre = true;
        }
        for (&controller.virtual_toes, toe_moves, legs, 0..) |*toe, toe_move, leg, side| {
            toe.free_from_anchor = row.vector(motion_column + segment_toe_positions_column + 3 * side);
            toe.free_position = anchor.position + rotateAboutYUp(toe.free_from_anchor + toe_move, anchor.yaw);
            toe.pose_position = toe.free_position;
            toe.position = toe.free_position;
            const place: Vec = body.now.jointPlace(skeleton, leg.toe).pos;
            const place_before: Vec = body.before.jointPlace(skeleton, leg.toe).pos;
            const toe_speed: f32 = length3(overTheFloor(place - place_before)) * per_second;
            controller.closing.toe_speeds[side] = toe_speed;
            controller.toe_velocities[side] = row.vector(motion_column + segment_toe_velocities_column + 3 * side);
            const is_stepping: bool = toe_speed > stepping_toe_speed;
            toe.unlock_start_distance = 0;
            toe.unlock_seconds_left = if (is_stepping and !keeps_its_balance) controller.closing.speedSeconds() else 0;
            toe.stands = bodyStandsOn(body, leg, skeleton, prepared);
        }

        // 5. THE LEGS: what the leg IK makes of the body's own, and how far theirs are from it.
        if (controller.settings.feet.leg_ik) {
            const pose: SkeletonPose = controller.poseToReachWith(skeleton);
            for (legs, controller.toes_before_ik, &controller.closing.legs) |leg, toe_place, *gaps| {
                const leg_joints: [3]usize = .{ leg.thigh, leg.shin, leg.foot };
                var own_rotations: [3]Quat = undefined;
                for (&own_rotations, leg_joints) |*own_rotation, joint| {
                    own_rotation.* = controller.local_rotations[joint];
                }
                _ = solveLegIk(pose, leg, toe_place);
                for (gaps, own_rotations, leg_joints) |*gap, own_rotation, joint| {
                    gap.* = turnBetween(own_rotation, controller.local_rotations[joint]);
                    controller.local_rotations[joint] = own_rotation;
                }
            }
            controller.placeJoints(skeleton);
        }
        controller.putPoseInWorld();

        // 6. THE WAY HE CAME, for the next query.
        const past_seconds: f32 = database.features.past_seconds;
        const anchor_before: Vec = body.anchorBefore(anchor.position, past_seconds);
        const sample_count: usize = 8;
        for (0..sample_count + 1) |index| {
            const share: f32 = _f32(index) / sample_count;
            controller.history.sample(lerp(anchor_before, anchor.position, share), -past_seconds * (1 - share));
        }
    }

    /// How much of the gap to the body that he was put on has closed: 0 on the body, 1 once he plays what
    /// `startFromBody` was given - or where he was put on none - and between them as the gap itself closes.
    pub fn gapClosedShare(controller: *const Controller) f32 {
        return 1 - controller.closing.widthShare();
    }

    /// Every joint's place and rotation from the local ones, in the anchor's frame.
    fn placeJoints(controller: *Controller, skeleton: character_flow.Skeleton) void {
        character_flow.forwardKinematics(
            skeleton.parents,
            controller.local_positions,
            controller.local_rotations,
            controller.global_positions,
            controller.global_rotations,
        );
    }

    /// The pose as `solveLegIk` reads and turns it.
    fn poseToReachWith(controller: *Controller, skeleton: character_flow.Skeleton) SkeletonPose {
        return .{
            .parents = skeleton.parents,
            .local_positions = controller.local_positions,
            .local_rotations = controller.local_rotations,
            .global_positions = controller.global_positions,
            .global_rotations = controller.global_rotations,
        };
    }

    /// THE POSE BEFORE THE LEG IK, in the anchor's frame: the dragged one, whose axes are only here made rotations;
    /// then, over it, what is left of the gap to a body, held up by the floor (`ClosingGap`). Every joint's place with
    /// it, and the toes' (`toes_before_ik`), after a step of `dt` seconds. Returns how far the gap moves each toe.
    fn poseFromAnchor(
        controller: *Controller,
        skeleton: character_flow.Skeleton,
        legs: [2]LegJoints,
        dt: f32,
    ) [2]Vec {
        for (controller.local_rotations, controller.dragged_rotations) |*rotation, dragged| {
            rotation.* = fromTwoAxis(dragged);
        }
        @memcpy(controller.local_positions[1..], skeleton.offsets[1..]);
        controller.local_positions[0] = controller.dragged_root_position;
        controller.placeJoints(skeleton);
        for (&controller.toes_before_ik, legs) |*toe_before_ik, leg| {
            toe_before_ik.* = controller.global_positions[leg.toe];
        }
        var toe_moves: [2]Vec = @splat(splat(0));
        const closing: *ClosingGap = &controller.closing;
        if (closing.isOpen()) {
            const the_floor: f32 = @min(0, closing.lowest_at_first, lowestJoint(controller.global_positions));
            for (controller.local_rotations, closing.joints) |*rotation, gap| {
                rotation.* = turnedBy(closing.left(gap), rotation.*);
            }
            controller.local_positions[0] += closing.left(closing.root);
            controller.placeJoints(skeleton);
            const under_the_floor: f32 = @max(0, the_floor - lowestJoint(controller.global_positions));
            const held_up_by: f32 = closing.heldUpBy(under_the_floor, controller.local_positions[0][1], dt);
            controller.local_positions[0][1] += held_up_by;
            for (controller.global_positions) |*position| {
                position.*[1] += held_up_by;
            }
            for (&toe_moves, &controller.toes_before_ik, legs) |*toe_move, *toe_before_ik, leg| {
                const toe: Vec = controller.global_positions[leg.toe];
                toe_move.* = toe - toe_before_ik.*;
                toe_before_ik.* = toe;
            }
        }
        return toe_moves;
    }

    /// The pose put in the world, where the anchor stands.
    fn putPoseInWorld(controller: *Controller) void {
        const anchor_rotation: Quat = quatFromYawYUp(controller.anchor_yaw);
        for (controller.global_positions, controller.global_rotations) |*position, *rotation| {
            position.* = controller.anchor_position + rotateAboutYUp(position.*, controller.anchor_yaw);
            rotation.* = qmul(anchor_rotation, rotation.*);
        }
    }

    /// THE ANCHOR PULLED A SHARE OF THE WAY TO A PLACE AND A YAW (the plan's MM10, "no drift": the character kept
    /// beside a simulated body). To be called before a step, which has the legs reach for the virtual toes again.
    ///   * THE BODY GOES ALONG, as one rigid move about the anchor: its pose, and the anchor's history. The next query
    ///     finds the toes, the head and the past where they were, from the anchor.
    ///   * THE PLAYER's INPUT STAYS, in the world, and the virtual control chasing it: a turned anchor sees the wanted
    ///     trajectory turned the other way, and that is what brings the heading back.
    ///   * THE VIRTUAL TOES stay or go along, as the pull says (`PulledToes`).
    pub fn pullAnchor(controller: *Controller, pull: AnchorPull) void {
        const is_a_share: bool = pull.share >= 0 and pull.share <= 1;
        assertf(is_a_share, @src(), "pullAnchor: a share of {d}, from 0 to 1", .{pull.share});
        const old_position: Vec = controller.anchor_position;
        const new_position: Vec = old_position + overTheFloor(pull.position - old_position) * splat(pull.share);
        const turned: f32 = wrapAngleRad(pull.yaw - controller.anchor_yaw) * pull.share;
        const turn: Quat = quatFromYawYUp(turned);
        controller.anchor_position = new_position;
        controller.anchor_yaw = wrapAngleRad(controller.anchor_yaw + turned);
        controller.centre_position = new_position + rotateAboutYUp(controller.centre_position - old_position, turned);
        for (controller.global_positions, controller.global_rotations) |*position, *rotation| {
            position.* = new_position + rotateAboutYUp(position.* - old_position, turned);
            rotation.* = qmul(turn, rotation.*);
        }
        for (0..controller.history.count) |index| {
            const past_position: *Vec = &controller.history.positions[controller.history.slotOf(index)];
            past_position.* = new_position + rotateAboutYUp(past_position.* - old_position, turned);
        }
        if (pull.toes == .go_along) {
            for (&controller.virtual_toes) |*toe| {
                toe.position = new_position + rotateAboutYUp(toe.position - old_position, turned);
                toe.free_position = new_position + rotateAboutYUp(toe.free_position - old_position, turned);
                toe.pose_position = new_position + rotateAboutYUp(toe.pose_position - old_position, turned);
            }
        }
    }

    /// A STRETCH PLAYED FROM THE NEXT STEP ON, in place of a search's finds or of another stretch: from where the
    /// character stands, blended in over the stretch's own time - at once if nothing plays. No search is made until its
    /// end, nor before `endStretch`; meanwhile the virtual control rides on the motion, so that the search then takes
    /// over from the speed the character has and not from the one he was asked for before he lay down. THE FEET ARE THE
    /// CAPTURE's: the virtual toes are let go at once, wherever they stand - one that held on would pull at the leg of
    /// a body that falls away from it - and the leg IK is eased out.
    pub fn playStretch(
        controller: *Controller,
        database: *const Database,
        stretch: Stretch,
    ) void {
        const take_count: usize = database.takes.items.len;
        assertf(stretch.take < take_count, @src(), "playStretch: take {d}, of {d}", .{ stretch.take, take_count });
        const frame_count: usize = database.takes.items[stretch.take].frame_count;
        const is_in_the_take: bool = stretch.first_frame <= stretch.last_frame and stretch.last_frame < frame_count;
        assertf(is_in_the_take, @src(), "playStretch: frames {d} to {d} of a take of {d}", .{
            stretch.first_frame,
            stretch.last_frame,
            frame_count,
        });
        const nothing_plays: bool = controller.activeCursorCount() == 0;
        if (nothing_plays) {
            controller.leg_ik_share = 0;
        }
        for (&controller.virtual_toes) |*toe| {
            toe.letGo(controller.settings.feet.unlock_seconds);
        }
        const first: TakeFrame = .{
            .take = _u32(stretch.take),
            .frame = _u32(stretch.first_frame),
            .mirrored = stretch.mirrored,
        };
        controller.spawnCursor(database, first, nothing_plays);
        controller.playing_stretch = stretch;
        controller.own_blend_seconds = stretch.blend_seconds;
        // One that is not held plays on past its last frame while it fades, as a search's find does (F30).
        const is_held: bool = stretch.at_the_end == .hold;
        if (is_held) {
            controller.cursors[controller.leading_cursor].last_frame = stretch.last_frame;
        }
    }

    /// THE STRETCH LEFT, wherever it is: at the next step the search takes over, and what it finds is blended in over
    /// the settings' own time. Nothing happens if none plays.
    pub fn endStretch(controller: *Controller) void {
        const none_plays: bool = controller.playing_stretch == null;
        if (none_plays) {
            return;
        }
        controller.playing_stretch = null;
        controller.search_timer_seconds = 0;
    }

    /// WHERE THE STRETCH IS, as of the last step - or null: none plays, the search has taken over.
    pub fn stretchProgress(controller: *const Controller, database: *const Database) ?StretchProgress {
        const stretch: Stretch = controller.playing_stretch orelse return null;
        const cursor: Cursor = controller.cursors[controller.leading_cursor];
        const frame_seconds: f64 = database.takes.items[stretch.take].frame_seconds;
        const last_frame: f64 = _f64(stretch.last_frame);
        const frame: f64 = @min(_f64(cursor.first_frame) + cursor.seconds / frame_seconds, last_frame);
        return .{
            .stretch = stretch,
            .frame = frame,
            .seconds_left = _f32((last_frame - frame) * frame_seconds),
        };
    }

    /// A CURSOR SPAWNED AT `start` (flomo's `SpawnBlendCursor`): every other cursor's target weight set to 0; a free
    /// cursor taken, or else the faintest; its weight at once 1 when `immediate`. It plays to the take's end if it is
    /// let to, where flomo's stops after a segment's 0.3 s: the next one comes 0.23 s after it and takes 0.16 s to
    /// blend in, so that for most of its fading flomo's is a still pose (F30). A stretch that played plays no more.
    fn spawnCursor(
        controller: *Controller,
        database: *const Database,
        start: TakeFrame,
        immediate: bool,
    ) void {
        const usable: []Cursor = controller.cursors[0..controller.settings.blend.cursor_count];
        for (usable) |*cursor| {
            if (cursor.active) {
                cursor.target_weight = 0;
            }
        }
        var chosen: usize = 0;
        var found_a_free_one: bool = false;
        for (usable, 0..) |cursor, index| {
            if (!cursor.active) {
                chosen = index;
                found_a_free_one = true;
                break;
            }
        }
        if (!found_a_free_one) {
            for (usable, 0..) |cursor, index| {
                const is_fainter: bool = cursor.weight.value < usable[chosen].weight.value;
                if (is_fainter) {
                    chosen = index;
                }
            }
        }
        controller.leading_cursor = chosen;
        controller.playing_stretch = null;
        controller.own_blend_seconds = null;
        const weight_now: f32 = if (immediate) 1 else 0;
        usable[chosen] = .{
            .take = start.take,
            .first_frame = start.frame,
            .last_frame = database.takes.items[start.take].frame_count - 1,
            .mirrored = start.mirrored,
            .target_weight = 1,
            .weight = .atRest(weight_now),
            .fast_weight = .atRest(weight_now),
            .active = true,
        };
    }

    /// EACH CURSOR's SHARE of the weights, and of the quicker weights (flomo's normalised weights). A cursor whose
    /// shares are all but gone is let go, and the shares are taken again over the cursors kept, so that theirs always
    /// sum to 1 - flomo blended with the shares from before it let one go, which then summed a little under 1.
    fn shareWeights(controller: *Controller) void {
        while (true) {
            var total: f32 = 0;
            var fast_total: f32 = 0;
            for (controller.cursors) |cursor| {
                if (!cursor.active) {
                    continue;
                }
                if (cursor.weight.value > 1.0e-6) {
                    total += cursor.weight.value;
                }
                if (cursor.fast_weight.value > 1.0e-6) {
                    fast_total += cursor.fast_weight.value;
                }
            }
            var let_one_go: bool = false;
            for (&controller.cursors) |*cursor| {
                if (!cursor.active) {
                    cursor.normalised_weight = 0;
                    cursor.fast_normalised_weight = 0;
                    continue;
                }
                cursor.normalised_weight = if (total > 1.0e-6) cursor.weight.value / total else 0;
                cursor.fast_normalised_weight = if (fast_total > 1.0e-6) cursor.fast_weight.value / fast_total else 0;
                const all_but_gone: bool = cursor.normalised_weight <= 1.0e-3 and
                    cursor.fast_normalised_weight <= 1.0e-3 and cursor.target_weight <= 1.0e-3;
                if (all_but_gone) {
                    cursor.active = false;
                    let_one_go = true;
                }
            }
            if (!let_one_go) {
                return;
            }
        }
    }

    /// Which way the last step's pose aims, on the floor.
    fn poseAim(controller: *const Controller, database: *const Database) Vec {
        const prepared: PreparedTake = database.takes.items[0];
        const roles: TakeRoles = prepared.roles;
        const places: RolePlaces = .ofPose(controller.global_positions, controller.global_rotations, roles);
        return aimOfPose(prepared.preparation.aim_from, places, roles);
    }

    /// The yaw that the steering turns to where the character is asked to face: its aim's. Where the hips are the aim
    /// and the anchor faces with them it is the anchor's, which is the same but for the swing of each step.
    fn steeredYaw(controller: *const Controller, database: *const Database) f32 {
        const preparation: TakePreparation = database.takes.items[0].preparation;
        const anchor: AnchorSettings = preparation.anchor;
        const faces_with_the_hips: bool = anchor.facing_share == 0 and anchor.facing_from != .head_to_right_hand;
        const anchor_has_the_aim: bool = preparation.aim_from == .hips and faces_with_the_hips;
        return if (anchor_has_the_aim) controller.anchor_yaw else yawOfDirectionYUpRad(controller.poseAim(database));
    }

    /// THE STEERING, MOVED ON BY A STEP of `dt` seconds (`SteeringSettings`), of a character that without it goes at
    /// `own_velocity`, in the world, and turns at `own_yaw_rate`. The velocity that it adds changes no faster than the
    /// virtual control's, and the yaw rate as smoothly as the cursors' own are blended. In a stretch and in the other
    /// modes it steers nowhere, and what it added is soon gone.
    fn steer(
        controller: *Controller,
        database: *const Database,
        input: ControlInput,
        own_velocity: Vec,
        own_yaw_rate: f32,
        dt: f32,
    ) void {
        const settings: ControllerSettings = controller.settings;
        const steering: SteeringSettings = settings.steering;
        const has_its_time: bool = steering.facing_seconds > 0;
        assertf(has_its_time, @src(), "SteeringSettings.facing_seconds: {d}, not over 0", .{steering.facing_seconds});
        var wanted_velocity: Vec = splat(0);
        var wanted_yaw_rate: f32 = 0;
        const is_steered: bool = settings.mode == .motion_matching and controller.playing_stretch == null;
        if (is_steered) {
            wanted_velocity = (controller.control_velocity - own_velocity) * splat(steering.velocity_share);
            if (floorDirection(input.aim_direction)) |asked_aim| {
                const asked_yaw: f32 = yawOfDirectionYUpRad(asked_aim);
                const way_to_turn: f32 = wrapAngleRad(asked_yaw - controller.steeredYaw(database));
                const most: f32 = settings.max_aim_rate;
                const asked_yaw_rate: f32 = clamp(way_to_turn / steering.facing_seconds, -most, most);
                wanted_yaw_rate = (asked_yaw_rate - own_yaw_rate) * steering.turning_share;
            }
        }
        const largest_change: f32 = settings.max_acceleration * dt;
        controller.steering_velocity = chasedVelocity(controller.steering_velocity, wanted_velocity, largest_change);
        controller.steering_yaw_rate.step(wanted_yaw_rate, settings.blend.yaw_spring_seconds, dt);
    }

    /// Whether it keeps its balance in this step (`BalanceSettings`).
    fn keepsItsBalance(controller: *const Controller) bool {
        const settings: ControllerSettings = controller.settings;
        const matches_motion: bool = settings.mode == .motion_matching and controller.playing_stretch == null;
        return settings.balance.is_on and matches_motion and controller.has_a_centre;
    }

    /// THE CORNERS OF THE SOLE of the foot `side`, on the floor, as the last step left it: of what of it is on the
    /// floor and can be pushed - from its heel to its toe's tip, or about the heel alone as it lands, or about the toe
    /// joint as it leaves.
    fn soleOf(controller: *const Controller, prepared: PreparedTake, side: usize) [4]Vec {
        const leg: LegJoints = prepared.roles.legs[side];
        const ankle: Vec = controller.global_positions[leg.foot];
        const toe: Vec = controller.global_positions[leg.toe];
        const heel_is_off: bool = ankle[1] > prepared.standing_ankle_height + heel_off_metres;
        const toe_is_off: bool = toe[1] > prepared.standing_toe_height + toe_off_metres and !heel_is_off;
        const along: Vec = safeNormalize3(overTheFloor(toe - ankle), vec(0, 0, 1));
        const across: Vec = vec(along[2], 0, -along[0]) * splat(half_sole_metres);
        const back: Vec = overTheFloor(if (heel_is_off) toe else ankle) - along * splat(heel_metres);
        const tip: Vec = overTheFloor(if (toe_is_off) ankle else toe) +
            along * splat(if (toe_is_off) heel_metres else toe_tip_metres);
        return .{ back - across, back + across, tip - across, tip + across };
    }

    /// THE CORNERS OF THE SOLES THAT STAND: four a foot.
    fn standingSoles(controller: *const Controller, out_corners: *[8]Vec) []const Vec {
        var corner_count: usize = 0;
        for (controller.virtual_toes, controller.soles) |virtual_toe, sole| {
            if (virtual_toe.stands) {
                out_corners[corner_count..][0..4].* = sole;
                corner_count += 4;
            }
        }
        return out_corners[0..corner_count];
    }

    /// THE CENTRE OF MASS MOVED ON BY A STEP of `dt` seconds (`BalanceSettings`), asked to go at `asked_velocity`, in
    /// the world. In the takes that play it sways as `takes` says.
    ///
    /// ASKED, it would sway as in the takes, and beside that speed up toward the velocity it should have, the one asked
    /// and the sway of this moment. That asks for a push from one place on the floor. PUSHED IT IS from the place
    /// nearest to that one under the feet that stand, and by the helping hand (`Push.toward`), which is all there is in
    /// the air.
    ///
    /// AT REST it is brought to where the takes have it over its feet, or it would stay leaning.
    fn moveCentre(
        controller: *Controller,
        prepared: PreparedTake,
        takes: Sway,
        asked_velocity: Vec,
        input: ControlInput,
        dt: f32,
    ) void {
        const settings: ControllerSettings = controller.settings;
        const balance: BalanceSettings = settings.balance;
        const yaw: f32 = controller.anchor_yaw;
        const centre: Vec = controller.centre_position;
        // read here, while the pose is still where the last step left it in the world
        controller.soles = .{ controller.soleOf(prepared, 0), controller.soleOf(prepared, 1) };
        var corner_places: [8]Vec = undefined;
        const corners: []const Vec = controller.standingSoles(&corner_places);
        const stands: bool = corners.len > 0;

        var wanted_velocity: Vec = asked_velocity + rotateAboutYUp(takes.velocity, yaw);
        const catches_itself_at: Vec = centre + controller.centre_velocity / splat(controller.pendulumRate());
        const falls_by: f32 = if (stands)
            length3(catches_itself_at - nearestUnderFeet(corners, catches_itself_at))
        else
            floatMax(f32);
        controller.stops_at = catches_itself_at;
        controller.falls_by = falls_by;
        const both_stand: bool = controller.virtual_toes[0].stands and controller.virtual_toes[1].stands;
        controller.is_at_rest = both_stand and length3(input.velocity) < resting_speed and
            length3(controller.centre_velocity) < resting_speed and falls_by < resting_metres;
        if (controller.is_at_rest) {
            const toes: [2]VirtualToe = controller.virtual_toes;
            const between_the_toes: Vec = overTheFloor(toes[0].position + toes[1].position) * splat(0.5);
            const own_place: Vec = between_the_toes + rotateAboutYUp(controller.centre_from_toes, yaw);
            const seconds_back: f32 = 0.5;
            wanted_velocity += (own_place - centre) / splat(seconds_back);
        }
        const wanted_change: Vec = (wanted_velocity - controller.centre_velocity) / splat(balance.answer_seconds);
        const wanted: Vec = rotateAboutYUp(takes.change, yaw) / splat(dt) + wanted_change;
        const help_share: f32 = balance.helpShare(wanted_velocity - controller.centre_velocity);
        const most_acceleration: f32 = balance.most_acceleration orelse settings.max_acceleration;
        const push: Push = .toward(wanted, centre, takes.stiffness, corners, help_share, most_acceleration);
        controller.centre_push = push.acceleration;
        controller.help = push.help;
        // Over one foot alone it goes on falling away from that foot, the faster the further outside of its sole the
        // place is that would stop it. The foot that it would fall away from less is needed, unless the other holds it
        // too.
        const holds_it_within: f32 = 0.12;
        for (&controller.needed_feet, 0..) |*is_needed, side| {
            const own_sole: [4]Vec = controller.soles[side];
            const other_sole: [4]Vec = controller.soles[1 - side];
            const falls_from_it: f32 = length3(catches_itself_at - nearestUnderFeet(&own_sole, catches_itself_at));
            const falls_from_other: f32 = length3(catches_itself_at - nearestUnderFeet(&other_sole, catches_itself_at));
            is_needed.* = falls_from_other > holds_it_within and falls_from_other > falls_from_it;
        }
        controller.centre_velocity += push.acceleration * splat(dt);
        controller.centre_position += controller.centre_velocity * splat(dt);
    }

    /// How fast its body falls away from the place it is pushed from: by e^(rate t) in t seconds, about 3.2 a second.
    fn pendulumRate(controller: *const Controller) f32 {
        const least_height: f32 = 0.3;
        return sqrt(gravity / @max(controller.centre_height, least_height));
    }

    /// HOW FAST ITS CENTRE OF MASS WILL GO `seconds` FROM NOW, in the world, if the foot whose sole is `sole` goes on
    /// pushing it as `moveCentre` asks, and the take that leads goes on. The same rule, some steps ahead: what the foot
    /// can still set right by then is set right, and what is out of its reach grows as the body falls.
    fn velocityAhead(
        controller: *const Controller,
        prepared: PreparedTake,
        sole: []const Vec,
        seconds: f32,
        asked_velocity: Vec,
    ) Vec {
        const balance: BalanceSettings = controller.settings.balance;
        const most_acceleration: f32 = balance.most_acceleration orelse controller.settings.max_acceleration;
        const cursor: Cursor = controller.cursors[controller.leading_cursor];
        const yaw: f32 = controller.anchor_yaw;
        const longest_step: f32 = 0.04;
        const step_count: usize = @ceil(@min(seconds, most_foreseen_seconds) / longest_step);
        const dt: f32 = @min(seconds, most_foreseen_seconds) / _f32(@max(step_count, 1));
        var position: Vec = controller.centre_position;
        var velocity: Vec = controller.centre_velocity;
        var takes: Sway = .ahead(prepared, cursor, 0);
        for (0..step_count) |step_index| {
            const next: Sway = .ahead(prepared, cursor, _f32(step_index + 1) * dt);
            const change: Vec = rotateAboutYUp(next.velocity - takes.velocity, yaw) / splat(dt);
            const wanted_velocity: Vec = asked_velocity + rotateAboutYUp(next.velocity, yaw);
            const missing: Vec = wanted_velocity - velocity;
            const wanted: Vec = change + missing / splat(balance.answer_seconds);
            const help_share: f32 = balance.helpShare(missing);
            const push: Push = .toward(wanted, position, takes.stiffness, sole, help_share, most_acceleration);
            velocity += push.acceleration * splat(dt);
            position += velocity * splat(dt);
            takes = next;
        }
        return velocity;
    }

    /// THE LEGS REACH FOR THE VIRTUAL TOES, in the anchor's frame, from the pose's own: `own_legs`, the thigh, the shin
    /// and the foot of each. `ik_share` of the way (`FeetSettings.leg_ik`), and turned by what is left of the gap to a
    /// body that the character was put on (`ClosingGap.legs`).
    fn reachForToes(
        controller: *Controller,
        skeleton: character_flow.Skeleton,
        legs: [2]LegJoints,
        own_legs: [2][3]Quat,
        ik_share: f32,
    ) void {
        const pose: SkeletonPose = controller.poseToReachWith(skeleton);
        const leg_gap_share: f32 = controller.closing.widthShare();
        const is_the_reaching_leg: bool = ik_share == 1 and leg_gap_share == 0;
        for (legs, &controller.virtual_toes, controller.closing.legs, own_legs) |leg, *toe, leg_gaps, own_rotations| {
            const leg_joints: [3]usize = .{ leg.thigh, leg.shin, leg.foot };
            for (own_rotations, leg_joints) |own_rotation, joint| {
                controller.local_rotations[joint] = own_rotation;
            }
            const toe_from_anchor: Vec =
                rotateAboutYUp(toe.position - controller.anchor_position, -controller.anchor_yaw);
            const pushes: bool = toe.stands and controller.keepsItsBalance();
            const stretch: LegStretch = .{
                .slack_share = if (pushes) 0.95 else 0.5,
                .rolls_over_its_toe = pushes,
                .least_heel_lift = toe.least_heel_lift,
            };
            const reach: LegIkReach = solveLegIkWithin(pose, leg, toe_from_anchor, stretch);
            toe.leg_short_by = reach.short_by;
            toe.heel_lift = reach.heel_lift;
            if (is_the_reaching_leg) {
                continue;
            }
            for (own_rotations, leg_joints, leg_gaps) |own_rotation, joint, leg_gap| {
                const rotation: *Quat = &controller.local_rotations[joint];
                const reaching: Quat = turnedBy(leg_gap * splat(leg_gap_share), rotation.*);
                rotation.* = slerp(own_rotation, reaching, ik_share);
            }
        }
        if (!is_the_reaching_leg) {
            controller.placeJoints(skeleton);
        }
    }

    /// THE QUERY's INPUTS, GATHERED FROM THE CONTROLLER (flomo's `ComputeMotionFeatures`; the plan's 7.1 - the
    /// database gathers the same from a take, `featureInputsOfFrame`), all in the anchor's frame:
    ///   * the toes and the head from the last step's pose, before the leg IK, which does not move the head;
    ///   * the toes' velocities from the cursors' rows (F3);
    ///   * where the anchor stood `past_seconds` ago, from its history on the controller's own clock (F1);
    ///   * the trajectory planned toward `input` from the virtual control's velocity and the pose's own aim
    ///     (`planTrajectory`).
    pub fn queryInputs(
        controller: *const Controller,
        database: *const Database,
        input: ControlInput,
    ) FeatureInputs {
        const features: FeatureSettings = database.features;
        const prepared: PreparedTake = database.takes.items[0];
        const roles: TakeRoles = prepared.roles;
        const anchor_position: Vec = controller.anchor_position;
        const yaw: f32 = controller.anchor_yaw;
        var inputs: FeatureInputs = undefined;
        inputs.toe_positions = controller.toes_before_ik;
        inputs.toe_velocities = controller.toe_velocities;
        if (controller.keepsItsBalance()) {
            // its feet push it, so that they count where they stand, and not where the pose would have them
            for (&inputs.toe_positions, &inputs.toe_velocities, controller.virtual_toes) |*place, *velocity, toe| {
                place.* = rotateAboutYUp(toe.position - anchor_position, -yaw);
                velocity.* = rotateAboutYUp(toe.velocity, -yaw);
            }
        }
        inputs.support = .{
            .stands = undefined,
            .places = undefined,
            .velocity = rotateAboutYUp(controller.centre_velocity + vec(0, controller.centre_rise, 0), -yaw),
            .runs = runsAt(@max(length3(controller.centre_velocity), length3(input.velocity))),
        };
        for (&inputs.support.stands, &inputs.support.places, controller.virtual_toes) |*stands, *place, toe| {
            stands.* = toe.stands;
            place.* = rotateAboutYUp(overTheFloor(toe.position) - controller.centre_position, -yaw);
        }
        inputs.head_position = rotateAboutYUp(controller.global_positions[roles.head] - anchor_position, -yaw);
        const past_seconds: f64 = controller.clock_seconds - features.past_seconds;
        const past_position: ?Vec = controller.history.nearest(past_seconds);
        inputs.past_anchor_position = if (past_position) |past|
            rotateAboutYUp(past - anchor_position, -yaw)
        else
            splat(0);
        const pose_aim: Vec = controller.poseAim(database);
        var settings: ControllerSettings = controller.settings;
        if (controller.keepsItsBalance()) {
            settings.max_acceleration = settings.balance.planned_acceleration;
        }
        planTrajectory(settings, features, controller.control_velocity, pose_aim, input, yaw, &inputs);
        return inputs;
    }

    /// ONE SEARCH, NOW, of the table `input` asks for: the query gathered from the controller (`queryInputs`), then
    /// made a row of the table's own kind, and the legal frame nearest it, or the mirror image of one
    /// (`ControllerSettings.mirrors`) - null while none is legal. A step makes it when it is due and blends to what it
    /// finds; one made by anybody else plays nothing.
    pub fn searchNow(
        controller: *Controller,
        database: *const Database,
        heap: *SearchHeap,
        input: ControlInput,
    ) ?SearchResult {
        const width: usize = database.features.rowWidth();
        const query: []f32 = controller.query[0..width];
        const normalised_query: []f32 = controller.normalised_query[0..width];
        const table: *const SearchTable = database.searchTable(input.table);
        controller.search_count += 1;
        controller.last_search = null;
        const holds_frames: bool = table.frames.len > 0;
        if (holds_frames) {
            const inputs: FeatureInputs = controller.queryInputs(database, input);
            const mirrors: bool = controller.searchesMirrorImages(database);
            controller.last_search =
                table.searchFor(heap, database.features, inputs, mirrors, query, normalised_query);
        }
        return controller.last_search;
    }

    /// ONE STEP OF `seconds`, the player asking `input`. A step of no time does nothing. It allocates nothing, the only
    /// clock it reads is the controller's own, and it writes the controller and `heap`, the search's (`SearchHeap`),
    /// and nothing else: threads may step many controllers over one database, each thread with a heap of its own.
    ///
    /// ONE THAT HURRIES (`SteeringSettings.most_pace`) lives in a time of its own, `pace` times as fast as the world's:
    /// there the step is so much longer, it goes so much slower and is asked for so much less, and all else is as ever.
    /// Its speeds are told in the world's time again as the step ends, but for what is the takes' own (`root_velocity`,
    /// `yaw_rate`, `toe_velocities`).
    pub fn step(
        controller: *Controller,
        database: *const Database,
        heap: *SearchHeap,
        input: ControlInput,
        seconds: f32,
    ) void {
        const too_short_a_step: bool = seconds <= 1.0e-6;
        if (too_short_a_step) {
            return;
        }
        controller.pace = controller.nextPace(input, seconds);
        const pace: f32 = controller.pace;
        if (pace == 1) {
            controller.stepInItsTime(database, heap, input, seconds);
            return;
        }
        const settings: ControllerSettings = controller.settings;
        controller.settings.max_acceleration /= pace * pace;
        controller.settings.max_aim_rate /= pace;
        controller.settings.steering.facing_seconds *= pace;
        controller.scaleSpeeds(1 / pace);
        var asked: ControlInput = input;
        asked.velocity /= splat(pace);
        controller.stepInItsTime(database, heap, asked, seconds * pace);
        controller.scaleSpeeds(pace);
        controller.settings = settings;
    }

    /// HOW FAST ITS TAKES ARE TO PLAY in the step that comes: the root of how many times as fast as they go it is asked
    /// to go, and there within about `pace_seconds`.
    fn nextPace(controller: *const Controller, input: ControlInput, seconds: f32) f32 {
        const settings: ControllerSettings = controller.settings;
        const matches_motion: bool = settings.mode == .motion_matching and controller.playing_stretch == null;
        const may_hurry: bool = matches_motion and settings.steering.most_pace > 1 and !controller.keepsItsBalance();
        if (!may_hurry) {
            return 1;
        }
        const takes_go: f32 = @max(length3(controller.root_velocity), least_hurried_speed);
        const due: f32 = clamp(@sqrt(length3(input.velocity) / takes_go), 1, settings.steering.most_pace);
        const next: f32 = lerp(due, controller.pace, @exp(-seconds / pace_seconds));
        const is_the_captures: bool = due == 1 and next < 1.001;
        return if (is_the_captures) 1 else next;
    }

    /// Its speeds over the floor and its turning, told in a time that goes `1 / share` times as fast.
    fn scaleSpeeds(controller: *Controller, share: f32) void {
        controller.control_velocity *= splat(share);
        controller.steering_velocity *= splat(share);
        controller.anchor_velocity *= splat(share);
        controller.closing.velocity *= splat(share);
        controller.closing.yaw_rate *= share;
        const turning: *DoubleSpring(f32) = &controller.steering_yaw_rate;
        for ([_]*f32{ &turning.value, &turning.velocity, &turning.hidden_value, &turning.hidden_velocity }) |number| {
            number.* *= share;
        }
        for (&controller.virtual_toes, &controller.closing.toe_speeds) |*toe, *toe_speed| {
            toe.velocity *= splat(share);
            toe_speed.* *= share;
        }
        if (controller.sampled_input) |*sampled| {
            sampled.velocity *= splat(share);
        }
    }

    /// `step`, of `dt` seconds in its own time (flomo's `ControlledCharacterUpdate`, its 13 steps).
    fn stepInItsTime(
        controller: *Controller,
        database: *const Database,
        heap: *SearchHeap,
        input: ControlInput,
        dt: f32,
    ) void {
        const takes: []const PreparedTake = database.takes.items;
        assertf(takes.len > 0, @src(), "Controller.step: a database with no take", .{});
        const skeleton: character_flow.Skeleton = takes[0].skeleton;
        const joint_count: usize = skeleton.jointCount();
        const same_skeleton: bool = joint_count == controller.local_positions.len;
        assertf(same_skeleton, @src(), "Controller.step: {d} joints, the database's {d}", .{
            controller.local_positions.len,
            joint_count,
        });
        const settings: ControllerSettings = controller.settings;
        const blend: BlendSettings = settings.blend;
        const searchable_frames: []const TakeFrame = database.searchTable(input.table).frames;

        // 1. THE VIRTUAL CONTROL: a velocity chasing the wanted one, at most `max_acceleration` a second. It rides on a
        // stretch: it is then the character's own.
        const rides_on_a_stretch: bool = controller.playing_stretch != null;
        controller.control_velocity = if (rides_on_a_stretch)
            rotateAboutYUp(controller.root_velocity, controller.anchor_yaw)
        else
            chasedVelocity(controller.control_velocity, input.velocity, settings.max_acceleration * dt);

        // 2. THE EARLY SEARCH: a big change of the stick brings the next search within 0.02 s. The stick as it was is
        // sampled every 15 ms, so that slow motion cannot add small changes up into a false one. Another table asked
        // for is searched in this very step.
        const matches_motion: bool = settings.mode == .motion_matching;
        if (matches_motion) {
            controller.early_search_cooldown_seconds -= dt;
            const sampled: ControlInput = controller.sampled_input orelse input;
            const velocity_jump: f32 = length3(input.velocity - sampled.velocity);
            const aim_jump: f32 = length3(input.aim_direction - sampled.aim_direction);
            const is_a_big_change: bool = velocity_jump > settings.early_search_velocity_jump or
                aim_jump > settings.early_search_aim_jump;
            const has_cooled_down: bool = controller.early_search_cooldown_seconds <= 0;
            if (is_a_big_change and has_cooled_down) {
                controller.search_timer_seconds = @min(controller.search_timer_seconds, 0.02);
                controller.early_search_cooldown_seconds = settings.early_search_cooldown_seconds;
            }
            controller.input_sample_timer_seconds -= dt;
            const input_sample_due: bool = controller.input_sample_timer_seconds <= 0;
            if (input_sample_due) {
                controller.input_sample_timer_seconds = 0.015;
                controller.sampled_input = input;
            }
            const asks_for_another_table: bool = input.table != controller.searched_table;
            if (asks_for_another_table) {
                controller.search_timer_seconds = 0;
            }
        }

        // 3. THE MODE: the first step's cursor, at once at full weight; then, as the mode has it, a search and a
        // cursor at the frame it finds, a random legal frame, or the take from its start again. None of it while a
        // stretch plays, which is over within half a step of its last frame, unless that one is held.
        if (controller.stretchProgress(database)) |progress| {
            const is_over: bool = progress.seconds_left < 0.5 * dt and progress.stretch.at_the_end == .search;
            if (is_over) {
                controller.endStretch();
            }
        }
        const plays_a_stretch: bool = controller.playing_stretch != null;
        const has_a_cursor: bool = controller.activeCursorCount() > 0;
        if (!has_a_cursor) {
            const has_legal_frames: bool = searchable_frames.len > 0;
            const start: TakeFrame = if (has_legal_frames) searchable_frames[0] else .{ .take = 0, .frame = 0 };
            controller.is_posed = false;
            controller.spawnCursor(database, start, true);
            controller.switch_timer_seconds = settings.switch_seconds;
        } else if (plays_a_stretch) {
            // it plays on, whatever the mode
        } else switch (settings.mode) {
            .motion_matching => {
                controller.search_timer_seconds -= dt;
                const search_due: bool = controller.search_timer_seconds <= 0;
                if (search_due) {
                    controller.search_timer_seconds = settings.search_period_seconds;
                    controller.searched_table = input.table;
                    if (controller.searchNow(database, heap, input)) |found| {
                        controller.spawnCursor(database, found.take_frame, false);
                    }
                }
            },
            .random_switch => {
                controller.switch_timer_seconds -= dt;
                const switch_due: bool = controller.switch_timer_seconds <= 0 and searchable_frames.len > 0;
                if (switch_due) {
                    const rng: zn.Rng = .init(settings.seed);
                    const index: u32 = rng.intBelow(controller.switch_count, @intCast(searchable_frames.len));
                    controller.switch_count += 1;
                    const chosen: TakeFrame = searchable_frames[index];
                    controller.spawnCursor(database, chosen, false);
                    controller.switch_timer_seconds = settings.switch_seconds;
                }
            },
            .playback => {
                for (controller.cursors) |cursor| {
                    if (!cursor.active) {
                        continue;
                    }
                    const frame_seconds: f64 = takes[cursor.take].frame_seconds;
                    const end_seconds: f64 = _f64(cursor.last_frame - cursor.first_frame) * frame_seconds;
                    const at_the_end: bool = cursor.seconds >= end_seconds - 0.5 * frame_seconds;
                    if (at_the_end) {
                        controller.cursors = @splat(.{});
                        controller.spawnCursor(database, .{ .take = _u32(cursor.take), .frame = 0 }, true);
                    }
                    break;
                }
            },
        }

        // 4. THE CURSORS: each moves on by `dt`, to its last frame at most, and samples the root's motion at the place
        // it leaves, so that the anchor moves along the take's own steps (F13: flomo samples it after moving on, a
        // frame early) - for the share of the step that it moved, so that a cursor that stands still leaves the anchor
        // where it is (F27); its weight's springs step toward its target, kept within [0, 1]; a cursor whose weights
        // and target are gone is let go. Then each kept cursor's shares.
        const motion_column: usize = 6 * joint_count;
        const blend_seconds: f32 = controller.own_blend_seconds orelse blend.blend_seconds;
        // a stretch that comes in slower turns the character slower too, by as much
        const yaw_spring_seconds: f32 = if (controller.own_blend_seconds) |own_seconds|
            blend.yaw_spring_seconds * own_seconds / blend.blend_seconds
        else
            blend.yaw_spring_seconds;
        for (&controller.cursors) |*cursor| {
            if (!cursor.active) {
                continue;
            }
            const prepared: PreparedTake = takes[cursor.take];
            const a_step_ago: RowPlace = .of(prepared, cursor.*, cursor.seconds - dt);
            cursor.root_before = cursor.root orelse a_step_ago.rootMotion(motion_column);
            const leaving: RowPlace = .of(prepared, cursor.*, cursor.seconds);
            const root_there: RootMotion = leaving.rootMotion(motion_column);
            const end_seconds: f64 = _f64(cursor.last_frame - cursor.first_frame) * prepared.frame_seconds;
            cursor.seconds_before = cursor.seconds;
            cursor.seconds = @min(cursor.seconds + dt, end_seconds);
            cursor.moved_share = _f32((cursor.seconds - cursor.seconds_before) / dt);
            cursor.root = .{
                .velocity = root_there.velocity * splat(cursor.moved_share),
                .yaw_rate = root_there.yaw_rate * cursor.moved_share,
            };
            cursor.weight.step(cursor.target_weight, blend_seconds, dt);
            cursor.fast_weight.step(cursor.target_weight, yaw_spring_seconds, dt);
            cursor.weight.value = clamp(cursor.weight.value, 0, 1);
            cursor.fast_weight.value = clamp(cursor.fast_weight.value, 0, 1);
            const has_faded: bool = cursor.weight.value <= 1.0e-4 and cursor.fast_weight.value <= 1.0e-4 and
                cursor.target_weight <= 1.0e-4;
            if (has_faded) {
                cursor.active = false;
            }
        }
        controller.shareWeights();

        // 5. HOW THE STEP PULLS THE POSE: dragged, `dragShare` of the way to a target as much further along each
        // cursor's move, which is exact (`Pull`); in the basic mode, and from no pose at all, at once. Where the rows
        // look ahead themselves, flomo's way, the target is where the cursors stand.
        const preparation: TakePreparation = takes[0].preparation;
        const is_dragged: bool = blend.mode == .lookahead_dragging and controller.is_posed;
        const share: f32 = if (is_dragged) dragShare(dt, preparation.lookahead_seconds) else 1;
        const rows_look_ahead: bool = preparation.look_ahead == .in_the_rows;
        const pull: Pull = .{ .share = share, .reach = if (rows_look_ahead) 1 else 1 / share };
        const velocity_pull: Pull = if (blend.drag_root_velocity) pull else .at_once;
        const yaw_rate_pull: Pull = if (blend.drag_yaw_rate) pull else .at_once;
        controller.is_posed = true;

        // 6. SAMPLING, AND THE BLEND: each cursor read where it stood and where it now stands, and summed by its share.
        // What is pulled is read at the pull's reach along that move: each joint's rotation as two axes, the root's
        // place, the toes' places, and the root's motion, its yaw rate by the quicker shares. What is not is read where
        // the cursor now stands: the toes' velocities and the difference of their speeds - none where it stands still.
        @memset(controller.target_rotations, @splat(0));
        var target_root_position: Vec = splat(0);
        var target_root: RootMotion = .{};
        var target_toe_positions: [2]Vec = @splat(splat(0));
        var blended_toe_velocities: [2]Vec = @splat(splat(0));
        var blended_toe_speed_difference: f32 = 0;
        var sway: Sway = .{};
        var stiffness_in_leading_take: f32 = 0;
        for (controller.cursors, 0..) |cursor, cursor_index| {
            if (!cursor.active) {
                continue;
            }
            const prepared: PreparedTake = takes[cursor.take];
            const weight: f32 = cursor.normalised_weight;
            const before: RowPlace = .of(prepared, cursor, cursor.seconds_before);
            const now: RowPlace = .of(prepared, cursor, cursor.seconds);
            for (controller.target_rotations, 0..) |*target, joint| {
                for (target, before.axes(joint), now.axes(joint)) |*number, number_before, number_now| {
                    number.* += weight * lerp(number_before, number_now, pull.reach);
                }
            }
            const root_column: usize = motion_column + segment_root_position_column;
            const root_position: Vec = lerp(before.vector(root_column), now.vector(root_column), pull.reach);
            target_root_position += root_position * splat(weight);
            for (&target_toe_positions, &blended_toe_velocities, 0..) |*summed_position, *summed_velocity, side| {
                const place_column: usize = motion_column + segment_toe_positions_column + 3 * side;
                const toe_position: Vec = lerp(before.vector(place_column), now.vector(place_column), pull.reach);
                summed_position.* += toe_position * splat(weight);
                const velocity_column: usize = motion_column + segment_toe_velocities_column + 3 * side;
                summed_velocity.* += now.vector(velocity_column) * splat(weight * cursor.moved_share);
            }
            const toe_speed_difference: f32 = now.number(motion_column + segment_toe_speed_difference_column);
            blended_toe_speed_difference += toe_speed_difference * (weight * cursor.moved_share);
            const root: RootMotion = cursor.root.?;
            const root_velocity: Vec = lerp(cursor.root_before.velocity, root.velocity, velocity_pull.reach);
            target_root.velocity += root_velocity * splat(weight);
            const yaw_rate: f32 = lerp(cursor.root_before.yaw_rate, root.yaw_rate, yaw_rate_pull.reach);
            target_root.yaw_rate += yaw_rate * cursor.fast_normalised_weight;
            const own_sway: Sway = .of(before, now, motion_column, root.yaw_rate, dt);
            sway.add(own_sway, weight);
            if (cursor_index == controller.leading_cursor) {
                stiffness_in_leading_take = own_sway.stiffness;
            }
        }
        controller.toe_velocities = blended_toe_velocities;

        // 7. THE PULL: the pose, the toes' free places and the root's motion, each its share of the way.
        for (controller.dragged_rotations, controller.target_rotations) |*dragged, target| {
            for (dragged, target) |*number, target_number| {
                number.* = lerp(number.*, target_number, pull.share);
            }
        }
        controller.dragged_root_position = lerp(controller.dragged_root_position, target_root_position, pull.share);
        for (&controller.virtual_toes, target_toe_positions) |*toe, target_toe_position| {
            toe.free_from_anchor = lerp(toe.free_from_anchor, target_toe_position, pull.share);
        }
        controller.root_velocity = lerp(controller.root_velocity, target_root.velocity, velocity_pull.share);
        controller.yaw_rate = lerp(controller.yaw_rate, target_root.yaw_rate, yaw_rate_pull.share);

        // 8. THE ROOT's MOTION: the anchor moved by the root's velocity, turned into the world by its yaw before it
        // turns, then turned by the yaw rate - and by what is left of a body's speeds (`ClosingGap`), and by the
        // steering (`steer`). Then the pose in the anchor's frame. A character that keeps its balance
        // (`BalanceSettings`) has its centre of mass moved instead, and its anchor is where the pose then has its
        // centre there.
        const parts: [body_part_count]BodyPart = takes[0].parts;
        const is_balanced: bool = controller.keepsItsBalance();
        const anchor_before: Vec = controller.anchor_position;
        const yaw_before: f32 = controller.anchor_yaw;
        const body_speed_share: f32 = controller.closing.speedShare();
        const body_velocity: Vec = controller.closing.velocity * splat(body_speed_share);
        const own_velocity: Vec = rotateAboutYUp(controller.root_velocity, controller.anchor_yaw) + body_velocity;
        const own_yaw_rate: f32 = controller.yaw_rate + controller.closing.yaw_rate * body_speed_share;
        controller.steer(database, input, own_velocity, own_yaw_rate, dt);
        const asked_velocity: Vec = lerp(own_velocity, input.velocity, settings.steering.velocity_share);
        if (is_balanced) {
            controller.moveCentre(takes[0], sway, asked_velocity, input, dt);
            controller.steering_velocity =
                controller.centre_velocity - own_velocity - rotateAboutYUp(sway.velocity, yaw_before);
        }
        const steering_velocity: Vec = controller.steering_velocity;
        controller.anchor_velocity = own_velocity + steering_velocity;
        controller.anchor_position += controller.anchor_velocity * splat(dt);
        const yaw_rate: f32 = own_yaw_rate + controller.steering_yaw_rate.value;
        controller.anchor_yaw = wrapAngleRad(controller.anchor_yaw + yaw_rate * dt);
        controller.closing.seconds += dt;
        const legs: [2]LegJoints = takes[0].roles.legs;
        const toe_moves: [2]Vec = controller.poseFromAnchor(skeleton, legs, dt);
        const pose_centre: Vec = centreOfMass(parts, controller.global_positions, controller.global_rotations);
        const pose_toes: Vec = (controller.toes_before_ik[0] + controller.toes_before_ik[1]) * splat(0.5);
        controller.centre_from_toes = overTheFloor(pose_centre - pose_toes);
        controller.centre_rise = if (controller.has_a_centre) (pose_centre[1] - controller.centre_height) / dt else 0;
        controller.centre_height = pose_centre[1];
        var floor_heights: [2]f32 = undefined;
        for (&floor_heights, legs) |*floor_height, leg| {
            const places: []const Vec = controller.global_positions;
            const toe_over_ankle: f32 = places[leg.toe][1] - places[leg.foot][1];
            const on_the_heel: f32 = takes[0].standing_ankle_height + toe_over_ankle;
            floor_height.* = @max(takes[0].standing_toe_height, on_the_heel);
        }
        if (is_balanced) {
            const from_anchor: Vec = rotateAboutYUp(pose_centre + controller.centre_moved_by_ik, controller.anchor_yaw);
            controller.anchor_position = overTheFloor(controller.centre_position - from_anchor);
        }

        const toes_before: [2]Vec = .{ controller.virtual_toes[0].position, controller.virtual_toes[1].position };
        const pose_places_before: [2]Vec =
            .{ controller.virtual_toes[0].pose_position, controller.virtual_toes[1].pose_position };
        // 9 to 11. THE VIRTUAL TOES, in the world: put down at first where the blend has the toes, then moved after
        // them (`moveVirtualToes`) - or, in a stretch, on their way to their free places (`playStretch`). Those of a
        // steered character are further on, by as much as it goes further than its takes (`steeredFurther`).
        const anchor_position: Vec = controller.anchor_position;
        const anchor_yaw: f32 = controller.anchor_yaw;
        const body_toe_speeds: [2]f32 = controller.closing.toe_speeds;
        var toes_of_takes: ToesOfTakes = undefined;
        toes_of_takes.pace = steeredPace(own_velocity, steering_velocity);
        var speeds_in_takes: [2]f32 = undefined;
        const leading: Cursor = controller.cursors[controller.leading_cursor];
        const next_steps: [2]NextStep = if (is_balanced)
            .{ .orStanding(takes[leading.take], leading, 0), .orStanding(takes[leading.take], leading, 1) }
        else
            undefined;
        for (&controller.virtual_toes, toe_moves, 0..) |*toe, toe_move, side| {
            const from_anchor: Vec = rotateAboutYUp(toe.free_from_anchor + toe_move, anchor_yaw);
            const shift: Vec = if (is_balanced) lands: {
                const next: NextStep = next_steps[side];
                const steps_by_itself: bool = toe.unlock_seconds_left > 0;
                const seconds: f32 = if (steps_by_itself) toe.unlock_seconds_left else next.seconds;
                const stands_well: bool = toe.stands and seconds == 0;
                if (stands_well) {
                    break :lands splat(0);
                }
                const other: usize = 1 - side;
                const other_pushes: bool = controller.virtual_toes[other].stands;
                const pushed: []const Vec = if (other_pushes) &controller.soles[other] else &.{};
                const arriving: Vec = controller.velocityAhead(takes[leading.take], pushed, seconds, asked_velocity);
                break :lands next.furtherFor(arriving, asked_velocity, anchor_yaw, settings.balance.reach_metres);
            } else steeredFurther(from_anchor, own_velocity, steering_velocity);
            toe.pose_position = anchor_position + from_anchor;
            toe.free_position = toe.pose_position + shift;
            // on from there by the way that its pull has left
            const way_left: Vec = rotateAboutYUp(target_toe_positions[side] - toe.free_from_anchor, anchor_yaw);
            toes_of_takes.places_ahead[side] = toe.free_position + way_left;
            speeds_in_takes[side] = length3(overTheFloor(blended_toe_velocities[side]));
            toes_of_takes.speeds[side] = lerp(speeds_in_takes[side], body_toe_speeds[side], body_speed_share);
        }
        const left_is_faster: bool = speeds_in_takes[0] >= speeds_in_takes[1];
        const signed_difference: f32 = blended_toe_speed_difference * @as(f32, if (left_is_faster) 1 else -1);
        const body_difference: f32 = body_toe_speeds[0] - body_toe_speeds[1];
        toes_of_takes.speed_difference = lerp(signed_difference, body_difference, body_speed_share);
        if (!controller.virtual_toes_are_down) {
            for (&controller.virtual_toes, 0..) |*toe, side| {
                toe.position = toe.free_position;
                toe.unlock_seconds_left = 0;
                toe.stands = NextStep.orStanding(takes[leading.take], leading, side).seconds == 0;
            }
            controller.virtual_toes_are_down = true;
        } else if (plays_a_stretch) {
            for (&controller.virtual_toes) |*toe| {
                toe.catchUp(settings.feet.unlock_seconds, dt);
            }
        } else if (is_balanced and !controller.is_at_rest) {
            const feet: FeetToMove = .{
                .steps = next_steps,
                .take_flies = stiffness_in_leading_take < least_stiffness and controller.centre_rise > 0 and
                    runsAt(length3(controller.centre_velocity)) > 0,
                .air_seconds = controller.air_seconds,
                .runs = runsAt(length3(controller.centre_velocity)),
                .floor_heights = floor_heights,
                .falls_by = controller.falls_by,
                .stops_at = controller.stops_at,
                .pose_places_before = pose_places_before,
                .are_needed = controller.needed_feet,
            };
            controller.landing_seconds = .{ next_steps[0].seconds, next_steps[1].seconds };
            moveBalancingToes(&controller.virtual_toes, feet, dt);
            const stands: bool = controller.virtual_toes[0].stands or controller.virtual_toes[1].stands;
            controller.air_seconds = if (stands) 0 else controller.air_seconds + dt;
        } else {
            moveVirtualToes(&controller.virtual_toes, toes_of_takes, settings.feet, dt);
            for (&controller.virtual_toes, toes_of_takes.speeds) |*toe, speed_in_takes| {
                toe.stands = speed_in_takes <= stepping_toe_speed and toe.unlock_seconds_left == 0;
            }
        }

        for (&controller.virtual_toes, toes_before) |*toe, toe_before| {
            toe.velocity = overTheFloor(toe.position - toe_before) / splat(dt);
        }

        // 13. THE LEG IK (before 12, which reads nothing of it): each leg reaches for its virtual toe, still in the
        // anchor's frame, where `solveLegIk` poses the skeleton from its root. Then the pose is put in the world, where
        // the anchor now stands. `solveLegIk` chooses the plane of a knee that is nearly straight anew, and does not
        // give back that leg as it was even where the toe is in its place already (F32). So as a stretch begins and
        // ends the leg is part of the way from the pose's own to the reaching one; and on a body just taken over it is
        // the reaching one turned by what is left of the difference that there was at first (`ClosingGap.legs`).
        const share_step: f32 = dt / @max(settings.feet.unlock_seconds, dt);
        const share_change: f32 = if (plays_a_stretch) -share_step else share_step;
        controller.leg_ik_share = clamp(controller.leg_ik_share + share_change, 0, 1);
        const ik_share: f32 = if (settings.feet.leg_ik) smootherStep01(controller.leg_ik_share) else 0;
        if (ik_share > 0) {
            var own_legs: [2][3]Quat = undefined;
            for (&own_legs, legs) |*own_rotations, leg| {
                for (own_rotations, [3]usize{ leg.thigh, leg.shin, leg.foot }) |*own_rotation, joint| {
                    own_rotation.* = controller.local_rotations[joint];
                }
            }
            for (&controller.virtual_toes) |*toe| {
                const heel_comes_down_at: f32 = 8;
                toe.least_heel_lift = @max(toe.heel_lift - heel_comes_down_at * dt, 0);
            }
            controller.reachForToes(skeleton, legs, own_legs, ik_share);
            if (is_balanced) {
                // THE LEGS WEIGH A THIRD OF HIM, so that reaching has moved his centre: by nearly as much as in the
                // last step, which the anchor was set by, and it is set right by the rest. The feet stay, and an eighth
                // of his weight with them. The legs then reach again.
                const reached: Vec = centreOfMass(parts, controller.global_positions, controller.global_rotations);
                const centre_now: Vec = anchor_position + rotateAboutYUp(reached, anchor_yaw);
                const weight_that_follows: f32 = 0.875;
                const missed: Vec = overTheFloor(controller.centre_position - centre_now);
                controller.anchor_position += missed / splat(weight_that_follows);
                controller.reachForToes(skeleton, legs, own_legs, ik_share);
            }
        }
        const centre_from_anchor: Vec = centreOfMass(parts, controller.global_positions, controller.global_rotations);
        controller.centre_moved_by_ik = overTheFloor(centre_from_anchor - pose_centre);
        controller.putPoseInWorld();
        if (is_balanced) {
            controller.anchor_velocity = (controller.anchor_position - anchor_before) / splat(dt);
            controller.steering_velocity = controller.anchor_velocity - own_velocity;
            if (settings.balance.plans_from_the_body) {
                const swings_by: Vec = rotateAboutYUp(sway.velocity, yaw_before);
                const goes_nowhere: bool = controller.is_at_rest;
                controller.control_velocity = if (goes_nowhere) splat(0) else controller.centre_velocity - swings_by;
            }
        } else if (settings.balance.is_on) {
            const centre: Vec = controller.anchor_position + rotateAboutYUp(centre_from_anchor, controller.anchor_yaw);
            controller.centre_position = overTheFloor(centre);
            controller.centre_velocity = controller.anchor_velocity + rotateAboutYUp(sway.velocity, yaw_before);
            controller.centre_push = splat(0);
            controller.help = splat(0);
            controller.has_a_centre = true;
        }

        // 12. THE HISTORY: the anchor's place on the controller's own clock (F1), every 10 ms, the last half second.
        controller.clock_seconds += dt;
        controller.history.sample(controller.anchor_position, controller.clock_seconds);
    }
};

/// Where the centre of mass of `controller`'s pose is, in the world: read from the pose alone.
pub fn centreOfController(controller: *const Controller, database: *const Database) Vec {
    return centreOfMass(database.takes.items[0].parts, controller.global_positions, controller.global_rotations);
}

// ------------------------------------------------------------------------------------------------------------------
// TESTS
// ------------------------------------------------------------------------------------------------------------------

/// The measurement tests' tables, printed only under `-Dtest-report`.
const report = @import("test_report.zig");
/// The captures the tests read, and flomo's numbers for two of them, its dumps (`test_assets` in build.zig; each row's
/// comment in assets/assets.zon says what it is): the walk is the take flomo's walk dump was made from.
const assets = @import("assets");

/// The name of the joint whose index is the 1 x 1 integer section `role`, from the dump's joint names.
fn roleName(dump: FlomoDump, role: []const u8) ![]const u8 {
    const joint_names: []const u8 = try dump.text("joint_names");
    const joint: i32 = try dump.integer(role);
    return lineAt(joint_names, _usize(joint));
}

test "a flomo dump: the walk's sizes, roles and configuration read back as flomo printed them" {
    const dump: FlomoDump = try .init(assets.flomo_walk_dump.bytes());
    // flomo's own report of this run: 1200 frames, 46 joints (35 named and 11 end sites), 34 features, 297 pose dims
    try expectEqual(1200, try dump.integer("frame_count"));
    try expectEqual(46, try dump.integer("joint_count"));
    try expectEqual(34, try dump.integer("feature_dim"));
    try expectEqual(6 * 46 + 21, try dump.integer("pose_dim"));
    try expectEqual(0, try dump.integer("up_axis"));
    try expect(@abs(try dump.number("frame_time") - 1.0 / 60.0) < 1.0e-6);
    try expect(@abs(try dump.number("scale") - 0.01) < 1.0e-6);
    // the roles, by the names the BVH gives them
    try expectEqualStrings("Hips", try roleName(dump, "role_hips"));
    try expectEqualStrings("Spine1", try roleName(dump, "role_spine1"));
    try expectEqualStrings("Head", try roleName(dump, "role_head"));
    const joint_names: []const u8 = try dump.text("joint_names");
    const toes: FlomoDump.IntTable = try dump.ints("role_toes");
    const hands: FlomoDump.IntTable = try dump.ints("role_hands");
    try expectEqualStrings("LeftToeBase", try lineAt(joint_names, _usize(toes.at(0, 0))));
    try expectEqualStrings("RightToeBase", try lineAt(joint_names, _usize(toes.at(0, 1))));
    try expectEqualStrings("LeftHand", try lineAt(joint_names, _usize(hands.at(0, 0))));
    try expectEqualStrings("RightHand", try lineAt(joint_names, _usize(hands.at(0, 1))));
    // flomo's "spine3" role: the first joint any of its candidates names, which on Geno is Spine2, not Spine3
    try expectEqualStrings("Spine2", try roleName(dump, "role_spine3"));
    // the configuration it was built with: flomo_config.json's weights, 0.2 / 0.4 / 0.8 s ahead, 0.07 s lookahead
    const weights: FlomoDump.FloatTable = try dump.floatsShaped("config_feature_type_weights", 1, 12);
    const expected_weights: [12]f32 = .{ 0, 1.3, 1.3, 0, 0.8, 0.2, 0.1, 0.6, 0.1, 0, 0.1, 0.6 };
    for (expected_weights, 0..) |expected_weight, kind| {
        try expect(@abs(weights.at(0, kind) - expected_weight) < 1.0e-6);
    }
    const future_times: FlomoDump.FloatTable = try dump.floatsShaped("config_future_times", 1, 3);
    try expect(@abs(future_times.at(0, 2) - 0.8) < 1.0e-6);
    try expect(@abs(try dump.number("config_lookahead_time") - 0.07) < 1.0e-6);
    // a missing section, and a section of another kind, are errors rather than garbage
    try expectError(error.MissingSection, dump.section("no_such_section"));
    try expectError(error.WrongKind, dump.ints("magic_yaw"));
}

/// The largest difference between `a` and `b`, relative to the larger of 1 and |b|.
fn relativeDifference(a: f32, b: f32) f32 {
    return @abs(a - b) / @max(1.0, @abs(b));
}

test "a flomo dump: its normalised features are its raw ones, centred, divided by their kind's spread, weighted" {
    for ([_][]const u8{ assets.flomo_walk_dump.bytes(), assets.flomo_aiming_dump.bytes() }) |bytes| {
        const dump: FlomoDump = try .init(bytes);
        const frame_count: usize = _usize(try dump.integer("frame_count"));
        const feature_dim: usize = _usize(try dump.integer("feature_dim"));
        const raw: FlomoDump.FloatTable = try dump.floatsShaped("features", frame_count, feature_dim);
        const normalised: FlomoDump.FloatTable = try dump.floatsShaped("normalized_features", frame_count, feature_dim);
        const mean: FlomoDump.FloatTable = try dump.floatsShaped("features_mean", 1, feature_dim);
        const kind_spread: FlomoDump.FloatTable = try dump.floatsShaped("feature_type_std", 1, 12);
        const weights: FlomoDump.FloatTable = try dump.floatsShaped("config_feature_type_weights", 1, 12);
        const kinds: FlomoDump.IntTable = try dump.ints("feature_types");
        var largest_difference: f32 = 0;
        for (0..frame_count) |frame| {
            for (0..feature_dim) |dimension| {
                const kind: usize = _usize(kinds.at(0, dimension));
                const centred: f32 = raw.at(frame, dimension) - mean.at(0, dimension);
                const recomputed: f32 = centred / kind_spread.at(0, kind) * weights.at(0, kind);
                const difference: f32 = relativeDifference(recomputed, normalised.at(frame, dimension));
                largest_difference = @max(largest_difference, difference);
            }
        }
        try expect(largest_difference < 1.0e-5);
    }
}

test "a flomo dump: a plain scan of its normalised table answers each of its 100 queries as flomo's search did" {
    for ([_][]const u8{ assets.flomo_walk_dump.bytes(), assets.flomo_aiming_dump.bytes() }) |bytes| {
        const dump: FlomoDump = try .init(bytes);
        const frame_count: usize = _usize(try dump.integer("frame_count"));
        const feature_dim: usize = _usize(try dump.integer("feature_dim"));
        const skipped: usize = _usize(try dump.integer("search_skip_boundary_frames"));
        const table: FlomoDump.FloatTable = try dump.floatsShaped("normalized_features", frame_count, feature_dim);
        const queries: FlomoDump.FloatTable = try dump.floatsShaped("query_normalized", 100, feature_dim);
        const best_frames: FlomoDump.IntTable = try dump.ints("query_best_frames");
        const best_costs: FlomoDump.FloatTable = try dump.floatsShaped("query_best_costs", 1, 100);
        const second_frames: FlomoDump.IntTable = try dump.ints("query_second_frames");
        // one clip: flomo searched from its 60th frame to 60 before its end
        try expectEqual(1, (try dump.ints("clip_start_frames")).cols);
        for (0..100) |query| {
            var best_frame: usize = 0;
            var best_cost: f32 = floatMax(f32);
            var second_frame: usize = 0;
            var second_cost: f32 = floatMax(f32);
            for (skipped..frame_count - skipped) |frame| {
                var cost: f32 = 0;
                for (0..feature_dim) |dimension| {
                    const difference: f32 = queries.at(query, dimension) - table.at(frame, dimension);
                    cost += difference * difference;
                }
                if (cost < best_cost) {
                    second_frame = best_frame;
                    second_cost = best_cost;
                    best_frame = frame;
                    best_cost = cost;
                } else if (cost < second_cost) {
                    second_frame = frame;
                    second_cost = cost;
                }
            }
            try expectEqual(_usize(best_frames.at(0, query)), best_frame);
            try expectEqual(_usize(second_frames.at(0, query)), second_frame);
            try expect(relativeDifference(best_cost, best_costs.at(0, query)) < 1.0e-5);
        }
    }
}

/// A HAND-MADE LEG of five joints, each the next's parent: the hips 1 m up, the thigh joint 10 cm to the side, a 42 cm
/// thigh, a 40 cm shin, the toe 5 cm down and 14 cm ahead of the ankle. Facing +z, as Geno does; the thigh flexed
/// forward by half of `knee_bend_rad` and the knee bent back by all of it, so the knee is ahead of the hip-ankle line.
const TestLeg = struct {
    parents: [5]i32 = .{ -1, 0, 1, 2, 3 },
    local_positions: [5]Vec,
    local_rotations: [5]Quat,
    global_positions: [5]Vec = undefined,
    global_rotations: [5]Quat = undefined,

    const joints: LegJoints = .{ .hips = 0, .thigh = 1, .shin = 2, .foot = 3, .toe = 4 };

    fn make(knee_bend_rad: f32) TestLeg {
        const across: Vec = vec(1, 0, 0);
        var leg: TestLeg = .{
            .local_positions = .{
                vec(0, 1, 0),
                vec(0.1, 0, 0),
                vec(0, -0.42, 0),
                vec(0, -0.40, 0),
                vec(0, -0.05, 0.14),
            },
            .local_rotations = .{
                quat_identity,
                quatFromNormAxisAngle(across, -0.5 * knee_bend_rad),
                quatFromNormAxisAngle(across, knee_bend_rad),
                quatFromNormAxisAngle(across, -0.5 * knee_bend_rad),
                quat_identity,
            },
        };
        leg.refresh();
        return leg;
    }

    fn refresh(leg: *TestLeg) void {
        character_flow.forwardKinematics(
            &leg.parents,
            &leg.local_positions,
            &leg.local_rotations,
            &leg.global_positions,
            &leg.global_rotations,
        );
    }

    fn pose(leg: *TestLeg) SkeletonPose {
        return .{
            .parents = &leg.parents,
            .local_positions = &leg.local_positions,
            .local_rotations = &leg.local_rotations,
            .global_positions = &leg.global_positions,
            .global_rotations = &leg.global_rotations,
        };
    }
};

/// How far the knee sits ahead (+z) of the line from the thigh joint to the ankle.
fn kneeAheadOfTheLeg(global_positions: []const Vec, leg: LegJoints) f32 {
    const thigh_joint: Vec = global_positions[leg.thigh];
    const line: Vec = normalize3(global_positions[leg.foot] - thigh_joint);
    const to_knee: Vec = global_positions[leg.shin] - thigh_joint;
    const off_the_line: Vec = to_knee - line * splat(dot3(to_knee, line));
    return off_the_line[2];
}

/// How far a leg's knee is bent about its own axis (`LegJoints.knee_axis`): not at all when the leg is straight, pi
/// when it is folded, below zero when it is bent the wrong way.
fn kneeBendRad(
    global_positions: []const Vec,
    global_rotations: []const Quat,
    leg: LegJoints,
) f32 {
    const hip_to_knee: Vec = global_positions[leg.shin] - global_positions[leg.thigh];
    const knee_to_ankle: Vec = global_positions[leg.foot] - global_positions[leg.shin];
    const axis: Vec = rotate(global_rotations[leg.thigh], leg.knee_axis);
    return atan2Rad(-dot3(cross(hip_to_knee, knee_to_ankle), axis), dot3(hip_to_knee, knee_to_ankle));
}

test "the leg IK: a toe target in reach is reached, the foot keeps its rotation, the knee bends the way it bent" {
    const offsets: [6]Vec = .{
        vec(0, 0.05, 0),
        vec(0, 0.10, 0.05),
        vec(0.04, 0.02, 0),
        vec(-0.04, 0.03, -0.03),
        vec(0, 0.01, 0.03),
        vec(0, 0.20, 0.10),
    };
    for (offsets) |offset| {
        var leg: TestLeg = .make(0.6);
        const foot_before: Quat = leg.global_rotations[TestLeg.joints.foot];
        const toe_target: Vec = leg.global_positions[TestLeg.joints.toe] + offset;
        const reach: LegIkReach = solveLegIk(leg.pose(), TestLeg.joints, toe_target);
        try expect(reach.given <= reach.allowed + 1.0e-5);
        try expect(length3(leg.global_positions[TestLeg.joints.toe] - toe_target) < 1.0e-4);
        try expect(angleBetween(foot_before, leg.global_rotations[TestLeg.joints.foot]) < 1.0e-3);
        try expect(kneeAheadOfTheLeg(&leg.global_positions, TestLeg.joints) > 0);
    }
}

test "the leg IK: a toe out of reach - the leg stops at its clamp, the pose's extension plus half the slack" {
    var leg: TestLeg = .make(0.6);
    const toe_target: Vec = leg.global_positions[TestLeg.joints.toe] + vec(0, -1, 0);
    const reach: LegIkReach = solveLegIk(leg.pose(), TestLeg.joints, toe_target);
    const straight_leg: f32 = 0.42 + 0.40;
    // the clamp gave all it allows, short of a straight leg, and the leg holds that reach
    try expect(@abs(reach.given - reach.allowed) < 1.0e-5);
    try expect(reach.given < straight_leg - 0.01);
    const thigh_to_ankle: f32 = length3(leg.global_positions[TestLeg.joints.foot] -
        leg.global_positions[TestLeg.joints.thigh]);
    try expect(@abs(thigh_to_ankle - reach.given) < 1.0e-4);
    // the toe is as far from its target as the leg is short
    try expect(@abs(length3(leg.global_positions[TestLeg.joints.toe] - toe_target) - reach.short_by) < 1.0e-4);
}

test "the leg IK: a straight leg, and a target at the hip itself, stay finite" {
    var straight: TestLeg = .make(0);
    const lifted: Vec = straight.global_positions[TestLeg.joints.toe] + vec(0, 0.1, 0);
    _ = solveLegIk(straight.pose(), TestLeg.joints, lifted);
    try expect(length3(straight.global_positions[TestLeg.joints.toe] - lifted) < 1.0e-4);
    var folded: TestLeg = .make(0.6);
    const at_the_hip: Vec = folded.global_positions[TestLeg.joints.thigh];
    _ = solveLegIk(folded.pose(), TestLeg.joints, at_the_hip);
    for (folded.global_positions, folded.global_rotations) |position, rotation| {
        try expect(isFinite(position[0]) and isFinite(position[1]) and isFinite(position[2]));
        try expect(isFinite(rotation[3]));
    }
}

test "the leg IK: a knee bends the way knees bend, its leg straight or folded, wherever its foot points (F33)" {
    // two of them bent backward to begin with
    for ([_]f32{ -0.3, -0.05, 0, 0.02, 0.1, 0.3, 1, 2.6, 2.9, 3 }) |bend| {
        for (0..8) |eighth| {
            var leg: TestLeg = .make(bend);
            // the foot turned all the way round its shin: ahead of the leg, across it, back along it
            leg.local_rotations[TestLeg.joints.foot] = quatFromYawYUp(_f32(eighth) * pi / 4);
            leg.refresh();
            const lifted: Vec = leg.global_positions[TestLeg.joints.toe] + vec(0, 0.02, 0);
            _ = solveLegIk(leg.pose(), TestLeg.joints, lifted);
            // lifted by 2 cm, a straight leg bends its knee by 0.44 rad
            const bend_after: f32 = kneeBendRad(&leg.global_positions, &leg.global_rotations, TestLeg.joints);
            try expect(bend_after > 0.4);
        }
    }
}

test "the leg IK: a leg nearly straight bends about its knee's own axis, wherever it leans and its thigh turns (F33)" {
    const joints: LegJoints = TestLeg.joints;
    const a_degree_or_so: f32 = 0.02;
    for ([_]f32{ -1, 0, 1 }) |thigh_yaw| {
        // the little it is bent is up to 46 degrees off that axis
        for ([_]f32{ -0.8, 0, 0.8 }) |axis_yaw| {
            var leg: TestLeg = .make(a_degree_or_so);
            const bends_about: Vec = vec(cosRad(axis_yaw), 0, sinRad(axis_yaw));
            leg.local_rotations[joints.shin] = quatFromNormAxisAngle(bends_about, a_degree_or_so);
            leg.local_rotations[joints.thigh] = qmul(leg.local_rotations[joints.thigh], quatFromYawYUp(thigh_yaw));
            leg.refresh();
            const lifted: Vec = leg.global_positions[joints.toe] + vec(0, 0.1, 0);
            _ = solveLegIk(leg.pose(), joints, lifted);
            const hip_to_knee: Vec = leg.global_positions[joints.shin] - leg.global_positions[joints.thigh];
            const knee_to_ankle: Vec = leg.global_positions[joints.foot] - leg.global_positions[joints.shin];
            const normal: Vec = normalize3(-cross(hip_to_knee, knee_to_ankle));
            const bent_about: Vec = rotate(conjugate(leg.global_rotations[joints.thigh]), normal);
            try expect(length3(bent_about - joints.knee_axis) < 0.1);
        }
    }
}

test "the leg IK gives back a bent leg whose toe is in its place, though its knee bends off its axis (F32)" {
    for ([_]f32{ 0.4, 1, 2, 2.7 }) |bend| {
        // the axis the knee does bend about, up to 23 degrees off its own, as captured knees are at worst
        for ([_]f32{ -0.4, 0, 0.4 }) |axis_yaw| {
            for (0..8) |eighth| {
                var leg: TestLeg = .make(bend);
                const bends_about: Vec = vec(cosRad(axis_yaw), 0, sinRad(axis_yaw));
                leg.local_rotations[TestLeg.joints.shin] = quatFromNormAxisAngle(bends_about, bend);
                leg.local_rotations[TestLeg.joints.foot] = quatFromYawYUp(_f32(eighth) * pi / 4);
                leg.refresh();
                const rotations_before: [5]Quat = leg.local_rotations;
                _ = solveLegIk(leg.pose(), TestLeg.joints, leg.global_positions[TestLeg.joints.toe]);
                for (rotations_before, leg.local_rotations) |before, after| {
                    try expect(length3(turnBetween(before, after)) < 1.0e-3);
                }
            }
        }
    }
}

test "the leg IK: a leg folding up, and on past its fold, goes over to the pose's own, and leaps nowhere (F33)" {
    const bend_step: f32 = 0.02;
    var furthest_turned: f32 = 0;
    for ([_]Vec{ vec(0, 0.03, 0), vec(0, -0.03, 0), vec(0.03, 0, 0), vec(0, 0, 0.03), vec(0, 0, -0.03) }) |offset| {
        var rotations_before: [5]Quat = undefined;
        // from 126 degrees to 195, somewhat more than one at a time
        for (0..60) |step| {
            const bend: f32 = 2.2 + bend_step * _f32(step);
            var leg: TestLeg = .make(bend);
            const own_rotations: [5]Quat = leg.local_rotations;
            const toe_target: Vec = leg.global_positions[TestLeg.joints.toe] + offset;
            const reach: LegIkReach = solveLegIk(leg.pose(), TestLeg.joints, toe_target);
            const toe_to_target: Vec = toe_target - leg.global_positions[TestLeg.joints.toe];
            try expectApproxEqAbs(length3(toe_to_target), reach.short_by, 1.0e-4);
            const is_folded: bool = bend > radFromDeg(folded_from_degrees);
            for (own_rotations, leg.local_rotations) |own_rotation, rotation| {
                try expect(!is_folded or length3(turnBetween(own_rotation, rotation)) < 1.0e-3);
            }
            if (step > 0) {
                for (rotations_before, leg.local_rotations) |before, after| {
                    furthest_turned = @max(furthest_turned, length3(turnBetween(before, after)));
                }
            }
            rotations_before = leg.local_rotations;
        }
    }
    report.print("a leg folding up by {d:.3} rad a step turns a joint by {d:.3} at most\n", .{
        bend_step,
        furthest_turned,
    });
    try expect(furthest_turned < 4 * bend_step);
}

test "the leg IK on Geno's aiming cut: every tenth frame's toes, moved 3 cm, reached; the feet keep their rotation" {
    const gpa: Allocator = testing_allocator;
    var take: character_flow.Take = try character_flow.readTake(gpa, assets.aiming_cut_bvh.bytes(), .{});
    defer take.deinit(gpa);
    const skeleton: character_flow.Skeleton = take.skeleton;
    const joint_count: usize = skeleton.jointCount();
    const sides: [2][4][]const u8 = .{
        .{ "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase" },
        .{ "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase" },
    };
    const local_positions: []Vec = try gpa.alloc(Vec, joint_count);
    defer gpa.free(local_positions);
    const local_rotations: []Quat = try gpa.alloc(Quat, joint_count);
    defer gpa.free(local_rotations);
    const global_positions: []Vec = try gpa.alloc(Vec, joint_count);
    defer gpa.free(global_positions);
    const global_rotations: []Quat = try gpa.alloc(Quat, joint_count);
    defer gpa.free(global_rotations);
    var solves: usize = 0;
    var frame: usize = 0;
    while (frame < take.frame_count) : (frame += 10) {
        for (sides) |names| {
            const leg: LegJoints = .{
                .hips = skeleton.jointNamed("Hips").?,
                .thigh = skeleton.jointNamed(names[0]).?,
                .shin = skeleton.jointNamed(names[1]).?,
                .foot = skeleton.jointNamed(names[2]).?,
                .toe = skeleton.jointNamed(names[3]).?,
            };
            @memcpy(local_positions, take.local_positions[take.at(frame, 0)..][0..joint_count]);
            @memcpy(local_rotations, take.local_rotations[take.at(frame, 0)..][0..joint_count]);
            const pose: SkeletonPose = .{
                .parents = skeleton.parents,
                .local_positions = local_positions,
                .local_rotations = local_rotations,
                .global_positions = global_positions,
                .global_rotations = global_rotations,
            };
            character_flow.forwardKinematics(
                skeleton.parents,
                local_positions,
                local_rotations,
                global_positions,
                global_rotations,
            );
            const foot_before: Quat = global_rotations[leg.foot];
            const toe_target: Vec = global_positions[leg.toe] + vec(0.02, 0.02, -0.01);
            const reach: LegIkReach = solveLegIk(pose, leg, toe_target);
            try expect(angleBetween(foot_before, global_rotations[leg.foot]) < 1.0e-3);
            const toe_left_where_asked: bool = length3(global_positions[leg.toe] - toe_target) < 2.0e-4;
            const clamped: bool = reach.given < length3(toe_target - rotate(foot_before, local_positions[leg.toe]) -
                global_positions[leg.thigh]) - 1.0e-5;
            try expect(toe_left_where_asked or clamped);
            solves += 1;
        }
    }
    try expect(solves == 2 * ((take.frame_count + 9) / 10));
}

/// Row `row` of a float section of three columns, as a vector.
fn dumpVector(table: FlomoDump.FloatTable, row: usize) Vec {
    return vec(table.at(row, 0), table.at(row, 1), table.at(row, 2));
}

test "gaussianSmooth: flomo's anchor velocity - the forward difference of its position, smoothed over 0.2 s" {
    const gpa: Allocator = testing_allocator;
    for ([_][]const u8{ assets.flomo_walk_dump.bytes(), assets.flomo_aiming_dump.bytes() }) |bytes| {
        const dump: FlomoDump = try .init(bytes);
        const frame_count: usize = _usize(try dump.integer("frame_count"));
        const frame_seconds: f32 = try dump.number("frame_time");
        const positions: FlomoDump.FloatTable = try dump.floatsShaped("magic_position", frame_count, 3);
        const smoothed_by_flomo: FlomoDump.FloatTable =
            try dump.floatsShaped("magic_smoothed_velocity_anim", frame_count, 3);
        // flomo's raw velocity: the forward difference, the last frame taking the one before it
        const raw: []Vec = try gpa.alloc(Vec, frame_count);
        defer gpa.free(raw);
        const per_second: f32 = 1 / frame_seconds;
        for (0..frame_count - 1) |frame| {
            raw[frame] = (dumpVector(positions, frame + 1) - dumpVector(positions, frame)) * splat(per_second);
        }
        raw[frame_count - 1] = raw[frame_count - 2];
        const smoothed: []Vec = try gpa.alloc(Vec, frame_count);
        defer gpa.free(smoothed);
        gaussianSmooth(raw, frame_seconds, 0.2, smoothed);
        var largest_gap: f32 = 0;
        for (smoothed, 0..) |velocity, frame| {
            const gap: f32 = length3(velocity - dumpVector(smoothed_by_flomo, frame));
            largest_gap = @max(largest_gap, gap);
        }
        try expect(largest_gap < 1.0e-4);
    }
}

test "gaussianSmooth: flomo's anchor acceleration - its smoothed velocity's backward difference, smoothed over 0.4 s" {
    const gpa: Allocator = testing_allocator;
    for ([_][]const u8{ assets.flomo_walk_dump.bytes(), assets.flomo_aiming_dump.bytes() }) |bytes| {
        const dump: FlomoDump = try .init(bytes);
        const frame_count: usize = _usize(try dump.integer("frame_count"));
        const frame_seconds: f32 = try dump.number("frame_time");
        const velocities: FlomoDump.FloatTable = try dump.floatsShaped("magic_smoothed_velocity_anim", frame_count, 3);
        const smoothed_by_flomo: FlomoDump.FloatTable =
            try dump.floatsShaped("magic_smoothed_acceleration_anim", frame_count, 3);
        // flomo's raw acceleration: the backward difference; the last frame takes the one before it, and the first
        // frame ZERO - flomo copies it from the second before the second is computed (anim_database.h :2028)
        const raw: []Vec = try gpa.alloc(Vec, frame_count);
        defer gpa.free(raw);
        const per_second: f32 = 1 / frame_seconds;
        raw[0] = splat(0);
        for (1..frame_count - 1) |frame| {
            raw[frame] = (dumpVector(velocities, frame) - dumpVector(velocities, frame - 1)) * splat(per_second);
        }
        raw[frame_count - 1] = raw[frame_count - 2];
        const smoothed: []Vec = try gpa.alloc(Vec, frame_count);
        defer gpa.free(smoothed);
        gaussianSmooth(raw, frame_seconds, 0.4, smoothed);
        var largest_gap: f32 = 0;
        for (smoothed, 0..) |acceleration, frame| {
            const gap: f32 = length3(acceleration - dumpVector(smoothed_by_flomo, frame));
            largest_gap = @max(largest_gap, gap);
        }
        try expect(largest_gap < 5.0e-4);
    }
}

test "gaussianSmooth: a constant stays itself, a ramp stays itself inside, and an end is not pulled toward zero" {
    var values: [40]Vec = undefined;
    var smoothed: [40]Vec = undefined;
    for (&values) |*value| {
        value.* = vec(2, -1, 0.5);
    }
    gaussianSmooth(&values, 1.0 / 60.0, 0.2, &smoothed);
    for (smoothed) |value| {
        try expect(length3(value - vec(2, -1, 0.5)) < 1.0e-5);
    }
    for (&values, 0..) |*value, frame| {
        value.* = vec(_f32(frame), 0, 0);
    }
    gaussianSmooth(&values, 1.0 / 60.0, 0.2, &smoothed);
    // inside, a symmetric kernel leaves a straight line where it was; at the ends it pulls toward the inside only
    try expect(@abs(smoothed[20][0] - 20) < 1.0e-3);
    try expect(smoothed[0][0] > 0 and smoothed[0][0] < 6);
}

/// LAFAN1's walk on Geno (`assets/mocap/lafan1/walk1_subject2.bvh`), read as a dropped capture and made a take with its
/// roles, in centimetres and y up as flomo read it - each joint where the capture puts it, as flomo's database has it,
/// so that flomo's own numbers can be asked for closely (`takeAsCaptured`).
fn testWalkTake(gpa: Allocator) !RoledTake {
    var capture: codecs.bvh.DroppedCapture = try codecs.bvh.readDroppedCapture(gpa, assets.walk_bvh.bytes(), null);
    defer capture.deinit();
    const reading: TakeReading = try takeAsCaptured(gpa, capture.data, 100, .y);
    return reading.ready;
}

/// A capture's bytes read as a drop and made a take with its roles, `units_per_metre` of its units a metre, y up.
fn testRoledTakeOf(gpa: Allocator, bytes: []const u8, units_per_metre: f32) !RoledTake {
    var capture: codecs.bvh.DroppedCapture = try codecs.bvh.readDroppedCapture(gpa, bytes, null);
    defer capture.deinit();
    const reading: TakeReading = try takeWithRoles(gpa, capture.data, units_per_metre, .y);
    return reading.ready;
}

/// Whether two slices hold the same bits.
fn testSameBits(comptime T: type, left: []const T, right: []const T) bool {
    return eql(u8, sliceAsBytes(left), sliceAsBytes(right));
}

test "a capture read as a character has bones of one length: its joints at their offsets, its root and turns kept" {
    const gpa: Allocator = testing_allocator;
    var as_captured: RoledTake = try testWalkTake(gpa);
    defer as_captured.deinit(gpa);
    var character: RoledTake = try testRoledTakeOf(gpa, assets.walk_bvh.bytes(), 100);
    defer character.deinit(gpa);
    const captured: character_flow.Take = as_captured.take;
    const fixed: character_flow.Take = character.take;
    try expect(testSameBits(Quat, captured.local_rotations, fixed.local_rotations));
    try expect(testSameBits(Vec, captured.skeleton.offsets, fixed.skeleton.offsets));
    var largest_stretch: f32 = 0;
    for (0..fixed.frame_count) |frame| {
        const root: usize = fixed.at(frame, 0);
        try expectEqual(captured.local_positions[root], fixed.local_positions[root]);
        for (fixed.skeleton.offsets[1..], 1..) |offset, joint| {
            const at: usize = fixed.at(frame, joint);
            try expectEqual(offset, fixed.local_positions[at]);
            largest_stretch = @max(largest_stretch, length3(captured.local_positions[at] - offset));
        }
    }
    // the capture did stretch its bones, by millimetres: 2.7 mm at a knee
    try expect(largest_stretch > 2.0e-3 and largest_stretch < 4.0e-3);
}

/// The index, among the dump's joints (`joint_names`, one a line), of the joint named `name`.
fn testDumpJointNamed(dump: FlomoDump, name: []const u8) !usize {
    const names: []const u8 = try dump.text("joint_names");
    var line_iterator: SplitIterator(u8, .scalar) = splitScalar(u8, names, '\n');
    var index: usize = 0;
    while (line_iterator.next()) |line| : (index += 1) {
        if (eql(u8, line, name)) {
            return index;
        }
    }
    return error.NoSuchJoint;
}

test "the walk read as a drop: flomo's roles, and flomo's poses at its sampled frames, joint by joint" {
    const gpa: Allocator = testing_allocator;
    const dump: FlomoDump = try .init(assets.flomo_walk_dump.bytes());
    // the roles, on the capture's joints - end sites among them, as flomo keeps them
    var capture: codecs.bvh.DroppedCapture = try codecs.bvh.readDroppedCapture(gpa, assets.walk_bvh.bytes(), null);
    defer capture.deinit();
    try expectEqual(_usize(try dump.integer("joint_count")), capture.data.joints.len);
    const roles: codecs.bvh.SkeletonRoles = codecs.bvh.findRoles(capture.data.joints).found;
    try expectEqual(_usize(try dump.integer("role_hips")), roles.hips);
    try expectEqual(_usize(try dump.integer("role_spine1")), roles.spine);
    try expectEqual(_usize(try dump.integer("role_spine3")), roles.chest);
    try expectEqual(_usize(try dump.integer("role_head")), roles.head);
    const sides: [4]FlomoDump.IntTable = .{
        try dump.ints("role_thighs"),
        try dump.ints("role_shins"),
        try dump.ints("role_feet"),
        try dump.ints("role_toes"),
    };
    const hands: FlomoDump.IntTable = try dump.ints("role_hands");
    for (roles.legs, 0..) |leg, side| {
        try expectEqual(_usize(sides[0].at(0, side)), leg.thigh);
        try expectEqual(_usize(sides[1].at(0, side)), leg.shin);
        try expectEqual(_usize(sides[2].at(0, side)), leg.foot);
        try expectEqual(_usize(sides[3].at(0, side)), leg.toe);
        try expectEqual(_usize(hands.at(0, side)), roles.hands[side].?);
    }
    // the poses: every joint of the take at every sampled frame, against flomo's, found by name
    var roled: RoledTake = try testWalkTake(gpa);
    defer roled.deinit(gpa);
    var poses: TakePoses = try posesOfTake(gpa, roled.take);
    defer poses.deinit(gpa);
    const joint_count: usize = _usize(try dump.integer("joint_count"));
    const sample_frames: FlomoDump.IntTable = try dump.ints("sample_frames");
    const sample_count: usize = sample_frames.cols;
    const positions: FlomoDump.FloatTable =
        try dump.floatsShaped("joint_positions_anim", sample_count, 3 * joint_count);
    const rotations: FlomoDump.FloatTable =
        try dump.floatsShaped("joint_rotations_anim", sample_count, 6 * joint_count);
    try expectEqual(_usize(try dump.integer("frame_count")), poses.frame_count);
    var largest_position_gap: f32 = 0;
    var largest_rotation_gap: f32 = 0;
    for (roled.take.skeleton.names, 0..) |name, joint| {
        const flomo_joint: usize = try testDumpJointNamed(dump, name);
        for (0..sample_count) |sample| {
            const frame: usize = _usize(sample_frames.at(0, sample));
            const flomo_position: Vec = vec(
                positions.at(sample, 3 * flomo_joint),
                positions.at(sample, 3 * flomo_joint + 1),
                positions.at(sample, 3 * flomo_joint + 2),
            );
            const position_gap: f32 = length3(poses.global_positions[poses.at(frame, joint)] - flomo_position);
            largest_position_gap = @max(largest_position_gap, position_gap);
            const two_axis: [6]f32 = twoAxis(poses.global_rotations[poses.at(frame, joint)]);
            for (two_axis, 0..) |number, column| {
                const rotation_gap: f32 = @abs(number - rotations.at(sample, 6 * flomo_joint + column));
                largest_rotation_gap = @max(largest_rotation_gap, rotation_gap);
            }
        }
    }
    try expect(largest_position_gap < 1.0e-4);
    try expect(largest_rotation_gap < 1.0e-4);
}

test "the FLOMO anchor on the walk is flomo's magic anchor: Spine1 on the floor, the hips halfway to the right hand" {
    const gpa: Allocator = testing_allocator;
    const dump: FlomoDump = try .init(assets.flomo_walk_dump.bytes());
    var roled: RoledTake = try testWalkTake(gpa);
    defer roled.deinit(gpa);
    var poses: TakePoses = try posesOfTake(gpa, roled.take);
    defer poses.deinit(gpa);
    var anchor: AnchorTrack = try anchorOfTake(gpa, poses, roled.roles, .flomo, roled.take.frame_seconds);
    defer anchor.deinit(gpa);
    const frame_count: usize = poses.frame_count;
    const flomo_positions: FlomoDump.FloatTable = try dump.floatsShaped("magic_position", frame_count, 3);
    const flomo_yaws: FlomoDump.FloatTable = try dump.floatsShaped("magic_yaw", frame_count, 1);
    var largest_position_gap: f32 = 0;
    var largest_yaw_gap: f32 = 0;
    for (anchor.positions, anchor.yaws, 0..) |position, yaw, frame| {
        largest_position_gap = @max(largest_position_gap, length3(position - dumpVector(flomo_positions, frame)));
        largest_yaw_gap = @max(largest_yaw_gap, @abs(wrapAngleRad(yaw - flomo_yaws.at(frame, 0))));
    }
    try expect(largest_position_gap < 1.0e-4);
    try expect(largest_yaw_gap < 1.0e-4);
}

test "the steady anchor faces the way the aim is read: with the hips, or halfway from them to the right hand (F21)" {
    const gpa: Allocator = testing_allocator;
    var roled: RoledTake = try testWalkTake(gpa);
    defer roled.deinit(gpa);
    var poses: TakePoses = try posesOfTake(gpa, roled.take);
    defer poses.deinit(gpa);
    const roles: TakeRoles = roled.roles;
    const frame_seconds: f32 = roled.take.frame_seconds;
    var with_the_hips: AnchorTrack = try anchorOfTake(gpa, poses, roles, .steady(.hips), frame_seconds);
    defer with_the_hips.deinit(gpa);
    var toward_the_hand: AnchorTrack = try anchorOfTake(gpa, poses, roles, .steady(.head_to_right_hand), frame_seconds);
    defer toward_the_hand.deinit(gpa);
    const most_degrees_from_the_hips: f32 = 3;
    const most_from_the_hips: f32 = radFromDeg(most_degrees_from_the_hips);
    var summed_toward_the_hand: f32 = 0;
    for (with_the_hips.yaws, toward_the_hand.yaws, 0..) |yaw_with_the_hips, yaw_toward_the_hand, frame| {
        // the way Geno's hips face: their +z, seen on the floor
        const hips_forward: Vec = rotate(poses.global_rotations[poses.at(frame, roles.hips)], vec(0, 0, 1));
        const hips_yaw: f32 = yawOfDirectionYUpRad(vec(hips_forward[0], 0, hips_forward[2]));
        try expect(@abs(wrapAngleRad(yaw_with_the_hips - hips_yaw)) < most_from_the_hips);
        summed_toward_the_hand += wrapAngleRad(yaw_toward_the_hand - hips_yaw);
    }
    // a walker's right hand hangs at its side: half the way toward it is some 40 degrees to the right, a negative yaw
    const mean_degrees_toward_the_hand: f32 = degFromRad(summed_toward_the_hand / _f32(poses.frame_count));
    try expect(mean_degrees_toward_the_hand < -30);
    try expect(mean_degrees_toward_the_hand > -45);
}

/// A rotation drawn at random, every one as likely: four normal numbers, made a unit quaternion.
fn testRandomRotation(rng: zn.Rng, draw: u32) Quat {
    return normalize4(.{
        rng.normal(f32, 4 * draw),
        rng.normal(f32, 4 * draw + 1),
        rng.normal(f32, 4 * draw + 2),
        rng.normal(f32, 4 * draw + 3),
    });
}

test "untiltedForward is the forward after the shortest turn that stands the up on end, for any hips but upside down" {
    const rng: zn.Rng = .init(26);
    var draw: u32 = 0;
    var tried: usize = 0;
    while (tried < 2000) : (draw += 1) {
        // the hips' own frame, any way round - up is y in Geno's and x in LAFAN1's own skeleton - and a tilt of them
        const own_frame: Quat = testRandomRotation(rng, 2 * draw);
        const rotation: Quat = testRandomRotation(rng, 2 * draw + 1);
        const forward_in_hips: Vec = rotate(own_frame, vec(0, 0, 1));
        const up_in_hips: Vec = rotate(own_frame, vec(0, 1, 0));
        const up: Vec = rotate(rotation, up_in_hips);
        const is_nearly_upside_down: bool = up[1] < -0.95;
        if (is_nearly_upside_down) {
            continue;
        }
        tried += 1;
        const stood_up: Quat = quatFromTo(up, vec(0, 1, 0));
        const expected: Vec = rotate(stood_up, rotate(rotation, forward_in_hips));
        try expect(length3(untiltedForward(rotation, forward_in_hips, up_in_hips) - expected) < 2.0e-5);
    }
}

test "the untilted facing holds while a body falls and gets up: it turns little more than the hips themselves (F26)" {
    const gpa: Allocator = testing_allocator;
    var reading: DropReading = try readDrop(gpa, assets.fall_and_get_up.bytes(), .{ .units = .centimetres });
    defer reading.deinit(gpa);
    const take: character_flow.Take = reading.character.roled.take;
    const roles: TakeRoles = reading.character.roled.roles;
    var poses: TakePoses = try posesOfTake(gpa, take);
    defer poses.deinit(gpa);
    // of a turn w of the hips, once their tilt is undone by the shortest way, a turn about the vertical is left of
    // w . (up + y) / (1 + up.y): at most the square root of 2 times w while their up is above the horizon
    const most_of_the_hips_turn: f32 = 1.45;
    var most_as_it_is: f32 = 0;
    var frames_going_down: usize = 0;
    for (1..poses.frame_count) |frame| {
        const before: Quat = poses.global_rotations[poses.at(frame - 1, roles.hips)];
        const now: Quat = poses.global_rotations[poses.at(frame, roles.hips)];
        const lower_up: f32 = @min(rotate(before, roles.hips_up)[1], rotate(now, roles.hips_up)[1]);
        const up_is_above_the_horizon: bool = lower_up >= 0;
        if (!up_is_above_the_horizon) {
            continue;
        }
        const hips_turn: f32 = angleBetween(before, now);
        const places_before: RolePlaces = poses.places(roles, frame - 1);
        const places: RolePlaces = poses.places(roles, frame);
        const yaw_before: f32 = facingYaw(.hips_untilted, places_before, roles);
        const turn: f32 = @abs(wrapAngleRad(facingYaw(.hips_untilted, places, roles) - yaw_before));
        try expect(turn < most_of_the_hips_turn * hips_turn + 1.0e-4);
        const turns_enough_to_tell: bool = hips_turn > 0.02;
        if (turns_enough_to_tell) {
            const raw_before: f32 = facingYaw(.hips, places_before, roles);
            const raw_turn: f32 = @abs(wrapAngleRad(facingYaw(.hips, places, roles) - raw_before));
            most_as_it_is = @max(most_as_it_is, raw_turn / hips_turn);
        }
        frames_going_down += if (lower_up < 0.5) 1 else 0;
    }
    // the capture tells the two apart: the hips lie down in it, and their forward as it is swings round as they do
    try expect(frames_going_down > 100);
    try expect(most_as_it_is > 4);
    // and the steady anchor is the untilted facing, smoothed
    var anchor: AnchorTrack = try anchorOfTake(gpa, poses, roles, .steady(.hips), take.frame_seconds);
    defer anchor.deinit(gpa);
    var largest_gap: f32 = 0;
    for (anchor.yaws, 0..) |yaw, frame| {
        const rotation: Quat = poses.global_rotations[poses.at(frame, roles.hips)];
        const stood_up: Quat = quatFromTo(rotate(rotation, roles.hips_up), vec(0, 1, 0));
        const facing: Vec = rotate(stood_up, rotate(rotation, roles.hips_forward));
        largest_gap = @max(largest_gap, @abs(wrapAngleRad(yaw - yawOfDirectionYUpRad(facing))));
    }
    report.print("the fall: the hips' forward as it is turns {d:.1} times as much as they do; the steady anchor is " ++
        "{d:.3} rad from the untilted facing at most\n", .{ most_as_it_is, largest_gap });
    try expect(largest_gap < 0.1);
}

test "the anchor's facing smoothed as a direction: a spin in place keeps its heading through half a turn and back" {
    const gpa: Allocator = testing_allocator;
    // one joint plays every role; it spins at 3 rad/s for 4 s, crossing half a turn three times
    const frame_count: usize = 240;
    const frame_seconds: f32 = 1.0 / 60.0;
    const spin_per_second: f32 = 3;
    const global_positions: []Vec = try gpa.alloc(Vec, frame_count);
    defer gpa.free(global_positions);
    const global_rotations: []Quat = try gpa.alloc(Quat, frame_count);
    defer gpa.free(global_rotations);
    for (global_positions, global_rotations, 0..) |*position, *rotation, frame| {
        position.* = vec(0, 1, 0);
        rotation.* = quatFromYawYUp(spin_per_second * _f32(frame) * frame_seconds);
    }
    const poses: TakePoses = .{
        .joint_count = 1,
        .frame_count = frame_count,
        .global_positions = global_positions,
        .global_rotations = global_rotations,
    };
    const one_joint: LegJoints = .{ .hips = 0, .thigh = 0, .shin = 0, .foot = 0, .toe = 0 };
    const roles: TakeRoles = .{
        .hips = 0,
        .spine = 0,
        .chest = 0,
        .head = 0,
        .legs = .{ one_joint, one_joint },
        .hands = .{ null, null },
    };
    var smoothed: AnchorTrack = try anchorOfTake(gpa, poses, roles, .{ .facing_smoothing_seconds = 1 }, frame_seconds);
    defer smoothed.deinit(gpa);
    // away from the ends, a symmetric window over a steady spin points where the spin points
    for (30..frame_count - 30) |frame| {
        const raw_yaw: f32 = wrapAngleRad(spin_per_second * _f32(frame) * frame_seconds);
        try expect(@abs(wrapAngleRad(smoothed.yaws[frame] - raw_yaw)) < 2.0e-3);
    }
}

/// The walk prepared as flomo prepared it: its take with its roles, its poses, its FLOMO anchor and that anchor's
/// motion (aim from the head to the right hand, flomo's `aimDirectionMode` 0).
const TestWalk = struct {
    roled: RoledTake,
    poses: TakePoses,
    prepared: PreparedTake,

    fn init(gpa: Allocator) !TestWalk {
        var roled: RoledTake = try testWalkTake(gpa);
        errdefer roled.deinit(gpa);
        var poses: TakePoses = try posesOfTake(gpa, roled.take);
        errdefer poses.deinit(gpa);
        const prepared: PreparedTake = try prepareTake(gpa, roled.take, roled.roles, .{});
        return .{ .roled = roled, .poses = poses, .prepared = prepared };
    }

    fn deinit(walk: *TestWalk, gpa: Allocator) void {
        walk.prepared.deinit(gpa);
        walk.poses.deinit(gpa);
        walk.roled.deinit(gpa);
    }
};

/// The largest distance, frame by frame from `first_frame` on, between `values` and a three-column dump section.
fn testLargestGap(
    values: []const Vec,
    table: FlomoDump.FloatTable,
    first_frame: usize,
) f32 {
    var largest_gap: f32 = 0;
    for (values[first_frame..], first_frame..) |value, frame| {
        largest_gap = @max(largest_gap, length3(value - dumpVector(table, frame)));
    }
    return largest_gap;
}

/// The largest difference, frame by frame, between `values` and a one-column dump section.
fn testLargestNumberGap(values: []const f32, table: FlomoDump.FloatTable) f32 {
    var largest_gap: f32 = 0;
    for (values, 0..) |value, frame| {
        largest_gap = @max(largest_gap, @abs(value - table.at(frame, 0)));
    }
    return largest_gap;
}

test "the FLOMO anchor's motion is flomo's: velocity, acceleration past F11's reach, root velocity, yaw rate" {
    const gpa: Allocator = testing_allocator;
    const dump: FlomoDump = try .init(assets.flomo_walk_dump.bytes());
    var walk: TestWalk = try .init(gpa);
    defer walk.deinit(gpa);
    const frame_count: usize = walk.poses.frame_count;
    const motion: AnchorMotion = walk.prepared.motion;
    const velocity: FlomoDump.FloatTable = try dump.floatsShaped("magic_smoothed_velocity_anim", frame_count, 3);
    const acceleration: FlomoDump.FloatTable =
        try dump.floatsShaped("magic_smoothed_acceleration_anim", frame_count, 3);
    const root_velocity: FlomoDump.FloatTable = try dump.floatsShaped("magic_velocity_root", frame_count, 3);
    const yaw_rate: FlomoDump.FloatTable = try dump.floatsShaped("magic_yaw_rate", frame_count, 1);
    try expect(testLargestGap(motion.velocities, velocity, 0) < 1.0e-4);
    // flomo's first raw acceleration is zero (F11); the 0.4 s window carries it 12 frames in
    try expect(testLargestGap(motion.accelerations, acceleration, 13) < 5.0e-4);
    try expect(testLargestGap(motion.root_velocities, root_velocity, 0) < 1.0e-4);
    try expect(testLargestNumberGap(motion.yaw_rates, yaw_rate) < 1.0e-3);
}

test "the aim and the toes seen from the FLOMO anchor on the walk are flomo's" {
    const gpa: Allocator = testing_allocator;
    const dump: FlomoDump = try .init(assets.flomo_walk_dump.bytes());
    var walk: TestWalk = try .init(gpa);
    defer walk.deinit(gpa);
    const frame_count: usize = walk.poses.frame_count;
    const motion: AnchorMotion = walk.prepared.motion;
    const aim: FlomoDump.FloatTable = try dump.floatsShaped("aim_direction_anim", frame_count, 3);
    const aim_rate: FlomoDump.FloatTable = try dump.floatsShaped("aim_yaw_rate", frame_count, 1);
    const left_toe: FlomoDump.FloatTable = try dump.floatsShaped("toe_position_root_left", frame_count, 3);
    const right_toe: FlomoDump.FloatTable = try dump.floatsShaped("toe_position_root_right", frame_count, 3);
    try expect(testLargestGap(motion.aim_directions, aim, 0) < 1.0e-4);
    try expect(testLargestNumberGap(motion.aim_yaw_rates, aim_rate) < 1.0e-3);
    try expect(testLargestGap(motion.toe_positions[0], left_toe, 0) < 1.0e-4);
    try expect(testLargestGap(motion.toe_positions[1], right_toe, 0) < 1.0e-4);
}

test "the hips seen from the anchor, placed back by it, land where the take had them; flomo's are turned twice (F12)" {
    const gpa: Allocator = testing_allocator;
    const dump: FlomoDump = try .init(assets.flomo_walk_dump.bytes());
    var walk: TestWalk = try .init(gpa);
    defer walk.deinit(gpa);
    const frame_count: usize = walk.poses.frame_count;
    const motion: AnchorMotion = walk.prepared.motion;
    const hips: usize = walk.roled.roles.hips;
    const flomo_position: FlomoDump.FloatTable = try dump.floatsShaped("hip_position_in_magic", frame_count, 3);
    const flomo_rotation: FlomoDump.FloatTable = try dump.floatsShaped("hip_rotation_in_magic", frame_count, 6);
    var largest_placement_gap: f32 = 0;
    var largest_turn_gap: f32 = 0;
    var largest_flomo_position_gap: f32 = 0;
    var largest_flomo_rotation_gap: f32 = 0;
    for (0..frame_count) |frame| {
        const yaw: f32 = walk.prepared.anchor.yaws[frame];
        // placed back: the anchor's position, plus the hips' position turned by the anchor's yaw
        const placed: Vec = walk.prepared.anchor.positions[frame] + rotateAboutYUp(motion.hips_positions[frame], yaw);
        const placed_gap: f32 = length3(placed - walk.poses.global_positions[walk.poses.at(frame, hips)]);
        largest_placement_gap = @max(largest_placement_gap, placed_gap);
        const turned: Quat = qmul(quatFromYawYUp(yaw), motion.hips_rotations[frame]);
        const turn_gap: f32 = angleBetween(turned, walk.poses.global_rotations[walk.poses.at(frame, hips)]);
        largest_turn_gap = @max(largest_turn_gap, turn_gap);
        // flomo's position: ours turned by twice the yaw; its rotation: ours
        const flomo_gap: f32 = length3(rotateAboutYUp(motion.hips_positions[frame], 2 * yaw) -
            dumpVector(flomo_position, frame));
        largest_flomo_position_gap = @max(largest_flomo_position_gap, flomo_gap);
        const two_axis: [6]f32 = twoAxis(motion.hips_rotations[frame]);
        for (two_axis, 0..) |number, column| {
            const rotation_gap: f32 = @abs(number - flomo_rotation.at(frame, column));
            largest_flomo_rotation_gap = @max(largest_flomo_rotation_gap, rotation_gap);
        }
    }
    try expect(largest_placement_gap < 1.0e-5);
    try expect(largest_turn_gap < 1.0e-3);
    try expect(largest_flomo_position_gap < 1.0e-4);
    try expect(largest_flomo_rotation_gap < 1.0e-4);
}

test "the walk's feature rows are flomo's, column by column - but the toe velocity (D9) and early acceleration (F11)" {
    const gpa: Allocator = testing_allocator;
    const dump: FlomoDump = try .init(assets.flomo_walk_dump.bytes());
    var walk: TestWalk = try .init(gpa);
    defer walk.deinit(gpa);
    const settings: FeatureSettings = .{};
    const frame_count: usize = walk.poses.frame_count;
    const width: usize = settings.rowWidth();
    try expectEqual(_usize(try dump.integer("feature_dim")), width);
    // the settings are the dump's
    const weights: FlomoDump.FloatTable = try dump.floatsShaped("config_feature_type_weights", 1, flomo_kind_count);
    for (settings.weights[0..flomo_kind_count], 0..) |weight, kind_index| {
        try expectEqual(weights.at(0, kind_index), weight);
    }
    const future_seconds: FlomoDump.FloatTable = try dump.floatsShaped("config_future_times", 1, settings.future_count);
    for (settings.future_seconds[0..settings.future_count], 0..) |seconds, point| {
        try expectEqual(future_seconds.at(0, point), seconds);
    }
    try expectEqual(try dump.number("config_past_time_offset"), settings.past_seconds);
    // the layout: every column's kind
    var kinds: [64]FeatureKind = undefined;
    columnKinds(settings, kinds[0..width]);
    const flomo_kinds: FlomoDump.IntTable = try dump.ints("feature_types");
    for (kinds[0..width], 0..) |kind, column| {
        try expectEqual(@backingInt(kind), flomo_kinds.at(0, column));
    }
    // the values
    const rows: []f32 = try featuresOfTake(gpa, walk.prepared, settings);
    defer gpa.free(rows);
    const flomo_rows: FlomoDump.FloatTable = try dump.floatsShaped("features", frame_count, width);
    var largest_gap: f32 = 0;
    for (0..frame_count) |frame| {
        for (kinds[0..width], 0..) |kind, column| {
            const is_toe_velocity: bool = kind == .toe_velocity;
            const within_f11_reach: bool = kind == .future_acceleration_clamped and frame < 13;
            if (is_toe_velocity or within_f11_reach) {
                continue;
            }
            const tolerance: f32 = if (kind == .future_aim_velocity) 1.0e-3 else 1.0e-4;
            const gap: f32 = @abs(rows[frame * width + column] - flomo_rows.at(frame, column));
            try expect(gap < tolerance);
            largest_gap = @max(largest_gap, gap / tolerance);
        }
    }
    try expect(largest_gap < 1);
}

test "the toes' velocity in a feature row is their central difference, in the anchor's frame (D9)" {
    const gpa: Allocator = testing_allocator;
    var walk: TestWalk = try .init(gpa);
    defer walk.deinit(gpa);
    const settings: FeatureSettings = .{};
    const frame_seconds: f32 = walk.roled.take.frame_seconds;
    const poses: TakePoses = walk.poses;
    for ([_]usize{ 1, 200, 640, poses.frame_count - 2 }) |frame| {
        const inputs: FeatureInputs =
            featureInputsOfFrame(walk.prepared, settings, frame);
        for (walk.roled.roles.legs, inputs.toe_velocities) |leg, velocity| {
            const ahead: Vec = poses.global_positions[poses.at(frame + 1, leg.toe)];
            const behind: Vec = poses.global_positions[poses.at(frame - 1, leg.toe)];
            const world_velocity: Vec = (ahead - behind) / splat(2 * frame_seconds);
            const expected: Vec = rotateAboutYUp(world_velocity, -walk.prepared.anchor.yaws[frame]);
            try expect(length3(velocity - expected) < 1.0e-3);
        }
    }
}

test "writeFeatureRow: the clamped velocity, the acceleration's dead zone, remap and cap, the slowest toe's weights" {
    var settings: FeatureSettings = .{ .future_count = 3 };
    settings.weights = @splat(1);
    var inputs: FeatureInputs = .{
        .toe_positions = .{ vec(0.1, 0, 0.2), vec(-0.1, 0, -0.3) },
        // the left toe planted, the right one swinging
        .toe_velocities = .{ vec(0, 0, 0), vec(0, 0.5, 2) },
        .head_position = vec(0, 1.6, 0),
        .past_anchor_position = vec(0, 0, -0.1),
        .future_velocities = .{ vec(2, 0, 0), vec(0, 0, 0.5), vec(0, 0, 1), vec(0, 0, 0) },
        .future_accelerations = .{ vec(0.5, 0, 0), vec(0, 0, 2), vec(-10, 0, 0), vec(0, 0, 0) },
        .future_aim_directions = .{ vec(0, 0, 1), vec(1, 0, 0), vec(0, 0, -1), vec(0, 0, 1) },
        .future_aim_rates = .{ 0.5, -1, 2, 0 },
        .support = .{
            .stands = .{ true, false },
            .places = .{ vec(0.1, 0, -0.2), vec(0.7, 0, 0.7) },
            .velocity = vec(0.2, -0.1, 1),
            .runs = 0.5,
        },
    };
    var row: [64]f32 = undefined;
    const width: usize = settings.rowWidth();
    try expectEqual(@as(usize, 4 + 4 + 2 + 6 + 6 + 3 + 2 + 6 + 3 + 2 + 2 + 6 + support_width), width);
    writeFeatureRow(settings, inputs, row[0..width]);
    var kinds: [64]FeatureKind = undefined;
    columnKinds(settings, kinds[0..width]);
    const clamped_velocity: usize = findScalar(FeatureKind, kinds[0..width], .future_velocity_clamped).?;
    // 2 m/s along x clamped to 1; 0.5 m/s along z kept
    try expectEqual(@as(f32, 1), row[clamped_velocity]);
    try expectEqual(@as(f32, 0.5), row[clamped_velocity + 3]);
    const speed: usize = findScalar(FeatureKind, kinds[0..width], .future_speed).?;
    try expectEqual(@as(f32, 2), row[speed]);
    const acceleration: usize = findScalar(FeatureKind, kinds[0..width], .future_acceleration_clamped).?;
    // 0.5 inside the dead zone: none; 2 remapped to (2 - 1) x 1.5 = 1.5; 10 capped at 3, its direction kept
    try expectEqual(@as(f32, 0), row[acceleration]);
    try expect(@abs(row[acceleration + 3] - 1.5) < 1.0e-6);
    try expect(@abs(row[acceleration + 4] - -3) < 1.0e-6);
    // the foot that stands and where, nothing of the one in the air, how fast the body goes, and that it half runs
    const support: usize = findScalar(FeatureKind, kinds[0..width], .support).?;
    const support_numbers = [support_width]f32{ 0.5, 0.1, -0.2, 0, 0, 0, 0.062, -0.031, 0.31, 0.25 };
    for (row[support..][0..support_width], support_numbers) |number, expected_number| {
        try expect(@abs(number - expected_number) < 1.0e-6);
    }
    // the slowest toe: the planted left one, whole, since each toe is weighted by the other's speed
    const slowest: usize = findScalar(FeatureKind, kinds[0..width], .head_to_slowest_toe).?;
    try expect(@abs(row[slowest] - 0.1) < 1.0e-6 and @abs(row[slowest + 1] - 0.2) < 1.0e-6);
    // both toes still: halfway between them
    inputs.toe_velocities = .{ splat(0), splat(0) };
    writeFeatureRow(settings, inputs, row[0..width]);
    try expect(@abs(row[slowest]) < 1.0e-6 and @abs(row[slowest + 1] - -0.05) < 1.0e-6);
}

test "normalisationOfFeatures on flomo's own rows gives back flomo's means, kind spreads and normalised rows" {
    const gpa: Allocator = testing_allocator;
    const dump: FlomoDump = try .init(assets.flomo_walk_dump.bytes());
    const settings: FeatureSettings = .{};
    const width: usize = settings.rowWidth();
    const frame_count: usize = _usize(try dump.integer("frame_count"));
    const flomo_rows: FlomoDump.FloatTable = try dump.floatsShaped("features", frame_count, width);
    const rows: []f32 = try gpa.alloc(f32, frame_count * width);
    defer gpa.free(rows);
    for (rows, 0..) |*value, index| {
        value.* = flomo_rows.at(index / width, index % width);
    }
    var normalisation: FeatureNormalisation = try normalisationOfFeatures(gpa, settings, rows);
    defer normalisation.deinit(gpa);
    const flomo_means: FlomoDump.FloatTable = try dump.floatsShaped("features_mean", 1, width);
    for (normalisation.means, 0..) |mean, column| {
        try expect(@abs(mean - flomo_means.at(0, column)) < 1.0e-6 * (1 + @abs(mean)));
    }
    const flomo_spreads: FlomoDump.FloatTable = try dump.floatsShaped("feature_type_std", 1, flomo_kind_count);
    for (normalisation.kind_deviations[0..flomo_kind_count], 0..) |deviation, kind_index| {
        try expect(@abs(deviation - flomo_spreads.at(0, kind_index)) < 1.0e-6 * deviation);
    }
    const flomo_normalised: FlomoDump.FloatTable = try dump.floatsShaped("normalized_features", frame_count, width);
    var normalised: [max_row_width]f32 = undefined;
    for (0..frame_count) |frame| {
        normalisation.normaliseRow(settings, rows[frame * width ..][0..width], normalised[0..width]);
        for (normalised[0..width], 0..) |value, column| {
            try expect(@abs(value - flomo_normalised.at(frame, column)) < 1.0e-5 * (1 + @abs(value)));
        }
    }
}

test "the walk's features normalised: every column's mean 0, every kind's pooled spread 1, before the weights" {
    const gpa: Allocator = testing_allocator;
    var walk: TestWalk = try .init(gpa);
    defer walk.deinit(gpa);
    var settings: FeatureSettings = .{};
    const rows: []f32 = try featuresOfTake(gpa, walk.prepared, settings);
    defer gpa.free(rows);
    var normalisation: FeatureNormalisation = try normalisationOfFeatures(gpa, settings, rows);
    defer normalisation.deinit(gpa);
    // every included kind weighted 1, so the normalised numbers are the spread-out ones
    for (&settings.weights) |*weight| {
        weight.* = if (weight.* > 0) 1 else 0;
    }
    const width: usize = settings.rowWidth();
    const frame_count: usize = rows.len / width;
    var kinds: [max_row_width]FeatureKind = undefined;
    columnKinds(settings, kinds[0..width]);
    var column_sums: [max_row_width]f64 = @splat(0);
    var kind_squared_sums: [feature_kind_count]f64 = @splat(0);
    var kind_counts: [feature_kind_count]f64 = @splat(0);
    var normalised: [max_row_width]f32 = undefined;
    for (0..frame_count) |frame| {
        normalisation.normaliseRow(settings, rows[frame * width ..][0..width], normalised[0..width]);
        for (normalised[0..width], kinds[0..width], 0..) |value, kind, column| {
            column_sums[column] += value;
            kind_squared_sums[@backingInt(kind)] += value * value;
            kind_counts[@backingInt(kind)] += 1;
        }
    }
    for (column_sums[0..width]) |sum| {
        try expect(@abs(sum / _f64(frame_count)) < 1.0e-4);
    }
    for (kind_squared_sums, kind_counts) |squared_sum, count| {
        if (count > 0) {
            try expect(@abs(squared_sum / count - 1) < 1.0e-4);
        }
    }
}

test "frameIsLegal on the walk: the past time behind, a segment and the farthest future time ahead" {
    const settings: FeatureSettings = .{};
    const frame_seconds: f32 = 1.0 / 60.0;
    const frame_count: usize = 1200;
    // 0.1 s behind is 6 frames; 0.8 s ahead (more than the 0.3 s segment) is 48
    try expect(!frameIsLegal(settings, 0.3, 5, frame_count, frame_seconds));
    try expect(frameIsLegal(settings, 0.3, 6, frame_count, frame_seconds));
    try expect(frameIsLegal(settings, 0.3, 1151, frame_count, frame_seconds));
    try expect(!frameIsLegal(settings, 0.3, 1152, frame_count, frame_seconds));
    // a longer segment than the farthest future time decides the end: 1.5 s is 90 frames
    try expect(frameIsLegal(settings, 1.5, 1109, frame_count, frame_seconds));
    try expect(!frameIsLegal(settings, 1.5, 1110, frame_count, frame_seconds));
}

test "the walk's segment rows are flomo's at its sampled frames - but its root position (F12) and toe velocities (D9)" {
    const gpa: Allocator = testing_allocator;
    const dump: FlomoDump = try .init(assets.flomo_walk_dump.bytes());
    var walk: TestWalk = try .init(gpa);
    defer walk.deinit(gpa);
    const take: character_flow.Take = walk.roled.take;
    const lookahead_seconds: f32 = try dump.number("config_lookahead_time");
    const flomos_way: TakePreparation = .{ .lookahead_seconds = lookahead_seconds, .look_ahead = .in_the_rows };
    var prepared: PreparedTake = try prepareTake(gpa, take, walk.roled.roles, flomos_way);
    defer prepared.deinit(gpa);
    const rows: []const f32 = prepared.segment_rows;
    const joint_count: usize = take.skeleton.jointCount();
    const width: usize = segmentRowWidth(joint_count);
    const flomo_joint_count: usize = _usize(try dump.integer("joint_count"));
    const flomo_width: usize = flomoRowWidth(flomo_joint_count);
    try expectEqual(_usize(try dump.integer("pose_dim")), flomo_width);
    const sample_frames: FlomoDump.IntTable = try dump.ints("sample_frames");
    const flomo_rows: FlomoDump.FloatTable =
        try dump.floatsShaped("pose_gen_features", sample_frames.cols, flomo_width);
    // the numbers after the rotations, where they sit in flomo's row and in ours
    const flomo_tail: usize = 6 * flomo_joint_count;
    const tail: usize = 6 * joint_count;
    for (0..sample_frames.cols) |sample| {
        const frame: usize = _usize(sample_frames.at(0, sample));
        const row: []const f32 = rows[frame * width ..][0..width];
        for (take.skeleton.names, 0..) |name, joint| {
            const flomo_joint: usize = try testDumpJointNamed(dump, name);
            for (0..6) |number| {
                const gap: f32 = @abs(row[6 * joint + number] - flomo_rows.at(sample, 6 * flomo_joint + number));
                try expect(gap < 4.0e-3);
            }
        }
        // the root velocity on the floor and the yaw rate
        try expect(@abs(row[tail + 3] - flomo_rows.at(sample, flomo_tail + 3)) < 1.0e-4);
        try expect(@abs(row[tail + 4] - flomo_rows.at(sample, flomo_tail + 4)) < 1.0e-4);
        try expect(@abs(row[tail + 5] - flomo_rows.at(sample, flomo_tail + 5)) < 1.0e-3);
        // the toes' lookahead positions, then (past their velocities) their difference on the floor
        for (6..12) |number| {
            try expect(@abs(row[tail + number] - flomo_rows.at(sample, flomo_tail + number)) < 1.0e-4);
        }
        for (18..20) |number| {
            try expect(@abs(row[tail + number] - flomo_rows.at(sample, flomo_tail + number)) < 1.0e-4);
        }
    }
}

test "a take that looks ahead at the step has the frames' own poses in its rows: rotations, root and toes (F25)" {
    const gpa: Allocator = testing_allocator;
    var walk: TestWalk = try .init(gpa);
    defer walk.deinit(gpa);
    const take: character_flow.Take = walk.roled.take;
    try expectEqual(LookAhead.at_the_step, walk.prepared.preparation.look_ahead);
    const rows: []const f32 = walk.prepared.segment_rows;
    const joint_count: usize = take.skeleton.jointCount();
    const width: usize = segmentRowWidth(joint_count);
    for ([_]usize{ 0, 333, take.frame_count - 1 }) |frame| {
        const row: []const f32 = rows[frame * width ..][0..width];
        for (0..joint_count) |joint| {
            const rotation: Quat = if (joint == 0)
                walk.prepared.motion.hips_rotations[frame]
            else
                take.local_rotations[take.at(frame, joint)];
            const axes: [6]f32 = twoAxis(rotation);
            for (axes, row[6 * joint ..][0..6]) |expected, written| {
                try expect(@abs(expected - written) < 1.0e-6);
            }
        }
        const tail: usize = 6 * joint_count;
        const root: Vec = walk.prepared.motion.hips_positions[frame];
        try expect(length3(vec(row[tail], row[tail + 1], row[tail + 2]) - root) < 1.0e-6);
        const left_toe: Vec = walk.prepared.motion.toe_positions[0][frame];
        try expect(length3(vec(row[tail + 6], row[tail + 7], row[tail + 8]) - left_toe) < 1.0e-6);
    }
}

/// Expects two tables to be the same to the bit, scales and tree included, where take t of `right` is take
/// `take_numbers[t]` of `left`.
fn testExpectSameTable(
    left: SearchTable,
    right: SearchTable,
    take_numbers: []const u32,
) !void {
    try expectEqual(right.width, left.width);
    try expect(testSameBits(f32, left.normalisation.means, right.normalisation.means));
    try expectEqual(right.normalisation.kind_deviations, left.normalisation.kind_deviations);
    try expect(testSameBits(f32, left.rows, right.rows));
    try expectEqual(right.frames.len, left.frames.len);
    for (left.frames, right.frames) |own, other| {
        try expectEqual(TakeFrame{ .take = take_numbers[other.take], .frame = other.frame }, own);
    }
    try expectEqualSlices(SearchTree.Node, right.tree.?.nodes, left.tree.?.nodes);
    try expect(testSameBits(f32, left.tree.?.representative_rows, right.tree.?.representative_rows));
}

/// `bytes` read, prepared and added to `database`.
fn testAddTake(gpa: Allocator, database: *Database, bytes: []const u8) !void {
    var roled: RoledTake = try testRoledTakeOf(gpa, bytes, 100);
    defer roled.deinit(gpa);
    var prepared: PreparedTake = try prepareTake(gpa, roled.take, roled.roles, .{});
    database.addTake(gpa, prepared) catch |err| {
        prepared.deinit(gpa);
        return err;
    };
}

test "the database of the walk and the aiming cut: each take's own rows, normalised together, the legal rows searched" {
    const gpa: Allocator = testing_allocator;
    var database: Database = .{ .features = .{} };
    defer database.deinit(gpa);
    try testAddTake(gpa, &database, assets.walk_bvh.bytes());
    try testAddTake(gpa, &database, assets.aiming_cut_bvh.bytes());
    const settings: FeatureSettings = database.features;
    const width: usize = settings.rowWidth();
    try expectEqual(@as(usize, 2), database.takes.items.len);
    const walk_frames: usize = database.takes.items[0].frame_count;
    const aiming_frames: usize = database.takes.items[1].frame_count;
    try expectEqual(walk_frames + aiming_frames, database.rowCount());
    // the table's scales are those of every row of both takes, one after the other
    const raw_rows: []f32 = try gpa.alloc(f32, database.rowCount() * width);
    defer gpa.free(raw_rows);
    writeFeatureRowsOfTake(database.takes.items[0], settings, raw_rows[0 .. walk_frames * width]);
    writeFeatureRowsOfTake(database.takes.items[1], settings, raw_rows[walk_frames * width ..]);
    var normalisation: FeatureNormalisation = try normalisationOfFeatures(gpa, settings, raw_rows);
    defer normalisation.deinit(gpa);
    try expect(eql(f32, normalisation.means, database.tables[0].normalisation.means));
    try expect(eql(f32, &normalisation.kind_deviations, &database.tables[0].normalisation.kind_deviations));
    // The search table: every legal frame of each take, in order, its normalised row bit for bit - but the walk's
    // binding pose (F19). It opens on a T-pose, its hands 0.83 of its height apart, which come within 0.6 of it at
    // frame 34; half a second more goes with it.
    const walk_moves_from: usize = 34 + 30;
    var expected_count: usize = 0;
    var search_row: usize = 0;
    for (database.takes.items, [_]usize{ 0, walk_frames }, 0..) |prepared, first_row, take_index| {
        for (0..prepared.frame_count) |frame| {
            const segment_seconds: f32 = prepared.preparation.segment_seconds;
            const is_the_binding_pose: bool = take_index == 0 and frame < walk_moves_from;
            const is_legal: bool =
                frameIsLegal(settings, segment_seconds, frame, prepared.frame_count, prepared.frame_seconds);
            if (is_the_binding_pose or !is_legal) {
                continue;
            }
            expected_count += 1;
            const where: TakeFrame = database.tables[0].frames[search_row];
            try expect(where.take == take_index and where.frame == frame);
            var normalised_row: [max_row_width]f32 = undefined;
            const raw_row: []const f32 = raw_rows[(first_row + frame) * width ..][0..width];
            normalisation.normaliseRow(settings, raw_row, normalised_row[0..width]);
            try expect(eql(f32, normalised_row[0..width], database.tables[0].rows[search_row * width ..][0..width]));
            search_row += 1;
        }
    }
    try expectEqual(expected_count, database.tables[0].frames.len);
    try expect(database.tables[0].frames[0].take == 0 and database.tables[0].frames[0].frame == walk_moves_from);
    // every number finite
    for (database.tables[0].rows) |number| {
        try expect(isFinite(number));
    }
    for (database.takes.items) |prepared| {
        for (prepared.segment_rows) |number| {
            try expect(isFinite(number));
        }
    }
}

test "a weight and future-time change rebuilds the database bit for bit as a fresh build does" {
    const gpa: Allocator = testing_allocator;
    var changed: FeatureSettings = .{ .future_seconds = .{ 0.25, 0.5, 1.0, 0 } };
    changed.weights[1] = 2;
    changed.weights[3] = 0.5;
    var rebuilt: Database = .{ .features = .{} };
    defer rebuilt.deinit(gpa);
    try testAddTake(gpa, &rebuilt, assets.walk_bvh.bytes());
    try rebuilt.rebuild(gpa, changed);
    var fresh: Database = .{ .features = changed };
    defer fresh.deinit(gpa);
    try testAddTake(gpa, &fresh, assets.walk_bvh.bytes());
    try expectEqual(changed.rowWidth(), rebuilt.features.rowWidth());
    try testExpectSameTable(rebuilt.tables[0], fresh.tables[0], &.{0});
    // 1.0 s ahead now: the walk's last legal frame moves from 1151 to 1139
    const frames: []const TakeFrame = rebuilt.tables[0].frames;
    try expectEqual(@as(u32, 1139), frames[frames.len - 1].frame);
}

test "the data's fast end is its moving frames': the share asked lies under it, and a take that only stands leaves it" {
    const gpa: Allocator = testing_allocator;
    var database: Database = .{ .features = .{} };
    defer database.deinit(gpa);
    try testAddTake(gpa, &database, assets.walk_bvh.bytes());
    const share: f32 = 0.95;
    const fast_speed: f32 = (try database.movingSpeed(gpa, 0, share)).?;
    var moving_count: usize = 0;
    var under_count: usize = 0;
    for (database.tables[0].frames) |take_frame| {
        const speed: f32 = length3(database.takes.items[0].motion.velocities[take_frame.frame]);
        if (speed > 0.3) {
            moving_count += 1;
            if (speed <= fast_speed) {
                under_count += 1;
            }
        }
    }
    const share_under: f32 = _f32(under_count) / _f32(moving_count);
    try expect(@abs(share_under - share) < 0.01);
    // the walk's first frame held for its 20 s, as a second take: a stand, which is no slower a walk
    var standing: RoledTake = try testRoledTakeOf(gpa, assets.walk_bvh.bytes(), 100);
    defer standing.deinit(gpa);
    const joint_count: usize = standing.take.skeleton.jointCount();
    for (1..standing.take.frame_count) |frame| {
        const first: usize = standing.take.at(frame, 0);
        @memcpy(standing.take.local_positions[first..][0..joint_count], standing.take.local_positions[0..joint_count]);
        @memcpy(standing.take.local_rotations[first..][0..joint_count], standing.take.local_rotations[0..joint_count]);
    }
    var standing_only: Database = .{ .features = .{} };
    defer standing_only.deinit(gpa);
    for ([_]*Database{ &database, &standing_only }) |destination| {
        var prepared: PreparedTake = try prepareTake(gpa, standing.take, standing.roles, .{});
        destination.addTake(gpa, prepared) catch |err| {
            prepared.deinit(gpa);
            return err;
        };
    }
    try expectEqual(fast_speed, (try database.movingSpeed(gpa, 0, share)).?);
    try expectEqual(@as(?f32, null), try standing_only.movingSpeed(gpa, 0, share));
}

test "a binding pose at a take's ends is not searched: the walk with a T-pose held before it and after it" {
    const gpa: Allocator = testing_allocator;
    var walk: RoledTake = try testRoledTakeOf(gpa, assets.walk_bvh.bytes(), 100);
    defer walk.deinit(gpa);
    var stance: RoledTake = try testRoledTakeOf(gpa, assets.lafan1_geno_stance.bytes(), 100);
    defer stance.deinit(gpa);
    const take: character_flow.Take = walk.take;
    const joint_count: usize = take.skeleton.jointCount();
    try expectEqual(joint_count, stance.take.skeleton.jointCount());
    // the T-pose - every joint's turn but the root's - over the first 90 frames and the last 60, the root still
    const t_pose: []const Quat = stance.take.local_rotations[1..joint_count];
    const opening: FrameRange = .{ .first = 0, .end = 90 };
    const closing: FrameRange = .{ .first = 1140, .end = 1200 };
    for ([_]FrameRange{ opening, closing }, [_]usize{ 90, 1139 }) |held, walked_frame| {
        const walked: usize = take.at(walked_frame, 0);
        for (held.first..held.end) |frame| {
            const first: usize = take.at(frame, 0);
            take.local_positions[first] = take.local_positions[walked];
            take.local_rotations[first] = take.local_rotations[walked];
            @memcpy(take.local_rotations[first + 1 ..][0..t_pose.len], t_pose);
        }
    }
    var prepared: PreparedTake = try prepareTake(gpa, take, walk.roles, .{});
    var database: Database = .{ .features = .{} };
    defer database.deinit(gpa);
    database.addTake(gpa, prepared) catch |err| {
        prepared.deinit(gpa);
        return err;
    };
    // half a second beside each goes with it; what is left, frames 120 to 1109, is all legal
    const frames: []const TakeFrame = database.tables[0].frames;
    try expectEqual(@as(usize, 1110 - 120), frames.len);
    try expectEqual(TakeFrame{ .take = 0, .frame = 120 }, frames[0]);
    try expectEqual(TakeFrame{ .take = 0, .frame = 1109 }, frames[frames.len - 1]);
}

/// The walk and the aiming cut in one database, read in centimetres as flomo read them: the search's fixture.
fn testWalkAndAimingDatabase(gpa: Allocator) !Database {
    var database: Database = .{ .features = .{} };
    errdefer database.deinit(gpa);
    try testAddTake(gpa, &database, assets.walk_bvh.bytes());
    try testAddTake(gpa, &database, assets.aiming_cut_bvh.bytes());
    return database;
}

/// `bytes` read and prepared as `testAddTake` does; the caller's until a database takes it.
fn testPreparedOf(gpa: Allocator, bytes: []const u8) !PreparedTake {
    var roled: RoledTake = try testRoledTakeOf(gpa, bytes, 100);
    defer roled.deinit(gpa);
    return prepareTake(gpa, roled.take, roled.roles, .{});
}

/// `new_takes` added to `database`, or let go on an error.
fn testAddTakes(gpa: Allocator, database: *Database, new_takes: []NewTake) !void {
    database.addTakes(gpa, new_takes) catch |err| {
        for (new_takes) |*new_take| {
            new_take.prepared.deinit(gpa);
        }
        return err;
    };
}

test "each search table is its own takes' alone, as if no other were there; a take in no table is in none (4.5)" {
    const gpa: Allocator = testing_allocator;
    var new_takes = [_]NewTake{
        .{ .prepared = try testPreparedOf(gpa, assets.walk_bvh.bytes()) },
        .{ .prepared = try testPreparedOf(gpa, assets.run_bvh.bytes()), .table = 2 },
        .{ .prepared = try testPreparedOf(gpa, assets.dance1_300_frames_bvh.bytes()), .table = null },
        .{ .prepared = try testPreparedOf(gpa, assets.aiming_cut_bvh.bytes()), .table = 2 },
    };
    var database: Database = .{ .features = .{} };
    defer database.deinit(gpa);
    try testAddTakes(gpa, &database, &new_takes);
    try expectEqual(@as(usize, 4), database.takes.items.len);
    var walk_alone: Database = .{ .features = .{} };
    defer walk_alone.deinit(gpa);
    try testAddTake(gpa, &walk_alone, assets.walk_bvh.bytes());
    var run_and_aiming: Database = .{ .features = .{} };
    defer run_and_aiming.deinit(gpa);
    try testAddTake(gpa, &run_and_aiming, assets.run_bvh.bytes());
    try testAddTake(gpa, &run_and_aiming, assets.aiming_cut_bvh.bytes());
    try testExpectSameTable(database.tables[0], walk_alone.tables[0], &.{0});
    try testExpectSameTable(database.tables[2], run_and_aiming.tables[0], &.{ 1, 3 });
    const fast_speed: f32 = (try run_and_aiming.movingSpeed(gpa, 0, 0.95)).?;
    try expectEqual(@as(?f32, fast_speed), try database.movingSpeed(gpa, 2, 0.95));
    for ([_]usize{ 1, 3 }) |empty_table| {
        try expectEqual(@as(usize, 0), database.tables[empty_table].frames.len);
        try expect(database.tables[empty_table].tree == null);
        try expectEqual(@as(?f32, null), try database.movingSpeed(gpa, empty_table, 0.95));
    }
    // one heap serves the smaller tree and the larger
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    try expect(database.tables[0].tree.?.nodes.len != database.tables[2].tree.?.nodes.len);
    for ([_]usize{ 0, 2 }) |table_index| {
        const table: *const SearchTable = database.searchTable(table_index);
        for ([_]usize{ 0, table.frames.len / 2, table.frames.len - 1 }) |row| {
            const query: []const f32 = table.rows[row * table.width ..][0..table.width];
            const found: SearchResult = table.search(&heap, query, .{}) orelse return error.NoLegalFrame;
            try expectEqual(@as(f32, 0), found.squared_distance);
        }
    }
}

test "frames left out of a search table are not found, and its scales are taken without them (4.5)" {
    const gpa: Allocator = testing_allocator;
    const ranges = [_]FrameRange{
        .{ .first = 200, .end = 500 },
        .{ .first = 450, .end = 520 },
        .{ .first = 700, .end = 701 },
    };
    var new_takes = [_]NewTake{
        .{ .prepared = try testPreparedOf(gpa, assets.walk_bvh.bytes()), .not_searched = &ranges },
    };
    var database: Database = .{ .features = .{} };
    defer database.deinit(gpa);
    try testAddTakes(gpa, &database, &new_takes);
    var whole: Database = .{ .features = .{} };
    defer whole.deinit(gpa);
    try testAddTake(gpa, &whole, assets.walk_bvh.bytes());
    // the frames found are the whole walk's but those from 200 to 519, and 700
    var kept: usize = 0;
    for (whole.tables[0].frames) |take_frame| {
        const frame: u32 = take_frame.frame;
        const is_left_out: bool = (frame >= 200 and frame < 520) or frame == 700;
        if (is_left_out) {
            continue;
        }
        try expectEqual(take_frame, database.tables[0].frames[kept]);
        kept += 1;
    }
    try expectEqual(kept, database.tables[0].frames.len);
    try expectEqual(whole.tables[0].frames.len - 321, kept);
    // the scales are those of the rows that are left
    const settings: FeatureSettings = database.features;
    const width: usize = settings.rowWidth();
    const rows: []f32 = try featuresOfTake(gpa, whole.takes.items[0], settings);
    defer gpa.free(rows);
    @memmove(rows[200 * width .. 380 * width], rows[520 * width .. 700 * width]);
    @memmove(rows[380 * width .. rows.len - 321 * width], rows[701 * width ..]);
    var expected: FeatureNormalisation = try normalisationOfFeatures(gpa, settings, rows[0 .. rows.len - 321 * width]);
    defer expected.deinit(gpa);
    try expect(testSameBits(f32, expected.means, database.tables[0].normalisation.means));
    try expectEqual(expected.kind_deviations, database.tables[0].normalisation.kind_deviations);
    try expect(!testSameBits(f32, expected.means, whole.tables[0].normalisation.means));
}

test "takes added at once are the takes added one by one; one of another skeleton, or no memory, adds none (4.5)" {
    const gpa: Allocator = testing_allocator;
    const range = [_]FrameRange{.{ .first = 300, .end = 400 }};
    var database: Database = try testWalkAndAimingDatabase(gpa);
    defer database.deinit(gpa);
    const version_before: u32 = database.tables[0].version;
    var one_by_one: Database = try testWalkAndAimingDatabase(gpa);
    defer one_by_one.deinit(gpa);
    try testAddTake(gpa, &one_by_one, assets.run_bvh.bytes());
    try testAddTake(gpa, &one_by_one, assets.dance1_300_frames_bvh.bytes());
    var new_takes = [_]NewTake{
        .{ .prepared = try testPreparedOf(gpa, assets.run_bvh.bytes()) },
        .{ .prepared = try testPreparedOf(gpa, assets.dance1_300_frames_bvh.bytes()) },
    };
    var are_the_databases: bool = false;
    defer {
        if (!are_the_databases) {
            for (&new_takes) |*new_take| {
                new_take.prepared.deinit(gpa);
            }
        }
    }
    // a joint of the second named otherwise: neither is taken
    const own_name: []const u8 = new_takes[1].prepared.skeleton.names[3];
    new_takes[1].prepared.skeleton.names[3] = "another joint";
    try expectError(error.OtherSkeleton, database.addTakes(gpa, &new_takes));
    new_takes[1].prepared.skeleton.names[3] = own_name;
    // each allocation failing in turn: the ranges' copies, the tables' rows, their trees
    new_takes[0].not_searched = &range;
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        try expectEqual(@as(usize, 2), database.takes.items.len);
        try expectEqual(@as(usize, 2), database.take_places.items.len);
        try expectEqual(version_before, database.tables[0].version);
        var failing_allocator: std.testing.FailingAllocator = .init(gpa, .{ .fail_index = fail_index });
        const failing: Allocator = failing_allocator.allocator();
        database.addTakes(failing, &new_takes) catch |err| {
            try expectEqual(error.OutOfMemory, err);
            continue;
        };
        break;
    }
    are_the_databases = true;
    try expect(fail_index > 8);
    try expectEqual(@as(usize, 4), database.takes.items.len);
    try expect(database.tables[0].frames.len < one_by_one.tables[0].frames.len);
    // with its range let go they are the takes added one by one
    gpa.free(database.take_places.items[2].not_searched);
    database.take_places.items[2].not_searched = &.{};
    try database.rebuild(gpa, database.features);
    try testExpectSameTable(database.tables[0], one_by_one.tables[0], &.{ 0, 1, 2, 3 });
}

test "arms held out by a body that moves are motion, and stay searched: the run, its first second in the T-pose" {
    const gpa: Allocator = testing_allocator;
    var run: RoledTake = try testRoledTakeOf(gpa, assets.run_bvh.bytes(), 100);
    defer run.deinit(gpa);
    var stance: RoledTake = try testRoledTakeOf(gpa, assets.lafan1_geno_stance.bytes(), 100);
    defer stance.deinit(gpa);
    const t_pose: []const Quat = stance.take.local_rotations[1..run.take.skeleton.jointCount()];
    // the run from the first frame that keeps moving for a second
    var whole: PreparedTake = try prepareTake(gpa, run.take, run.roles, .{});
    defer whole.deinit(gpa);
    var moving_frames: usize = 0;
    var frame: usize = 0;
    while (moving_frames < 60) : (frame += 1) {
        const moves: bool = length3(whole.motion.velocities[frame]) > 0.5;
        moving_frames = if (moves) moving_frames + 1 else 0;
    }
    const first_row: usize = run.take.at(frame - 60, 0);
    var from_there: character_flow.Take = run.take;
    from_there.local_positions = run.take.local_positions[first_row..];
    from_there.local_rotations = run.take.local_rotations[first_row..];
    from_there.frame_count = run.take.frame_count - (frame - 60);
    for (0..60) |held_frame| {
        const first: usize = from_there.at(held_frame, 0);
        @memcpy(from_there.local_rotations[first + 1 ..][0..t_pose.len], t_pose);
    }
    var prepared: PreparedTake = try prepareTake(gpa, from_there, run.roles, .{});
    defer prepared.deinit(gpa);
    try expectEqual(FrameRange{ .first = 0, .end = from_there.frame_count }, prepared.motion_frames);
}

test "a take of another skeleton is refused, and stays the caller's to free: LAFAN1's own, beside Geno's walk" {
    const gpa: Allocator = testing_allocator;
    var database: Database = .{ .features = .{} };
    defer database.deinit(gpa);
    try testAddTake(gpa, &database, assets.walk_bvh.bytes());
    const rows_before: usize = database.rowCount();
    var roled: RoledTake = try testRoledTakeOf(gpa, assets.walk1_subject5_cut_bvh.bytes(), 100);
    defer roled.deinit(gpa);
    var prepared: PreparedTake = try prepareTake(gpa, roled.take, roled.roles, .{});
    const answer: Database.Error!void = database.addTake(gpa, prepared);
    // a take let in would be the database's to free: this test must then fail, not free it twice
    const is_the_callers: bool = isError(answer);
    defer if (is_the_callers) {
        prepared.deinit(gpa);
    };
    try expectError(error.OtherSkeleton, answer);
    try expectEqual(rows_before, database.rowCount());
    try expectEqual(@as(usize, 1), database.takes.items.len);
}

test "a database out of memory for a rebuild hands the take back and stays as it was" {
    var failing_allocator: std.testing.FailingAllocator = .init(testing_allocator, .{});
    const gpa: Allocator = failing_allocator.allocator();
    var database: Database = .{ .features = .{} };
    defer database.deinit(testing_allocator);
    var roled: RoledTake = try testRoledTakeOf(testing_allocator, assets.walk_bvh.bytes(), 100);
    defer roled.deinit(testing_allocator);
    var prepared: PreparedTake = try prepareTake(testing_allocator, roled.take, roled.roles, .{});
    defer prepared.deinit(testing_allocator);
    // the very first allocation of the rebuild fails: nothing added, nothing leaked, the take still ours
    failing_allocator.fail_index = failing_allocator.alloc_index + 2;
    try expectError(error.OutOfMemory, database.addTake(gpa, prepared));
    try expectEqual(@as(usize, 0), database.takes.items.len);
    try expectEqual(@as(usize, 0), database.rowCount());
}

/// `frame_count` frames of the walk's BVH from `first_frame` on: its hierarchy, a frame count saying so, its frame
/// time, and those lines of motion.
fn testWalkFrames(gpa: Allocator, first_frame: usize, frame_count: usize) ![]u8 {
    const walk: []const u8 = assets.walk_bvh.bytes();
    const frames_line: usize = indexOf(u8, walk, "Frames:") orelse return error.NoMotion;
    const frame_time_line: usize = indexOf(u8, walk, "Frame Time:") orelse return error.NoMotion;
    const motion_lines: usize = frame_time_line + 1 + (findScalar(u8, walk[frame_time_line..], '\n') orelse
        return error.NoMotion);
    var cut_start: usize = motion_lines;
    for (0..first_frame) |_| {
        cut_start += 1 + (findScalar(u8, walk[cut_start..], '\n') orelse return error.NoMotion);
    }
    var cut_end: usize = cut_start;
    for (0..frame_count) |_| {
        cut_end += 1 + (findScalar(u8, walk[cut_end..], '\n') orelse return error.NoMotion);
    }
    return allocPrint(gpa, "{s}Frames: {d}\n{s}{s}", .{
        walk[0..frames_line],
        frame_count,
        walk[frame_time_line..motion_lines],
        walk[cut_start..cut_end],
    });
}

/// The walk's BVH cut to its first `frame_count` frames.
fn testWalkCut(gpa: Allocator, frame_count: usize) ![]u8 {
    return testWalkFrames(gpa, 0, frame_count);
}

/// Expects two skeletons to be the same, bit for bit.
fn testExpectSameSkeleton(left: character_flow.Skeleton, right: character_flow.Skeleton) !void {
    try expectEqual(left.names.len, right.names.len);
    for (left.names, right.names) |left_name, right_name| {
        try expectEqualStrings(left_name, right_name);
    }
    try expect(testSameBits(i32, left.parents, right.parents));
    try expect(testSameBits(Vec, left.offsets, right.offsets));
}

/// Expects two takes to be the same, bit for bit.
fn testExpectSameTake(left: character_flow.Take, right: character_flow.Take) !void {
    try testExpectSameSkeleton(left.skeleton, right.skeleton);
    try expectEqual(left.frame_count, right.frame_count);
    try expectEqual(@as(u32, @bitCast(left.frame_seconds)), @as(u32, @bitCast(right.frame_seconds)));
    try expect(testSameBits(Vec, left.local_positions, right.local_positions));
    try expect(testSameBits(Quat, left.local_rotations, right.local_rotations));
}

/// Expects two prepared takes to be the same, bit for bit - every field named here, one by one, rather than walked as
/// the serialisation walks them, so that the check does not share its way of finding them.
fn testExpectSamePreparedTake(left: PreparedTake, right: PreparedTake) !void {
    try testExpectSameSkeleton(left.skeleton, right.skeleton);
    try expectEqual(left.roles, right.roles);
    try expectEqual(left.frame_count, right.frame_count);
    try expectEqual(@as(u32, @bitCast(left.frame_seconds)), @as(u32, @bitCast(right.frame_seconds)));
    try expectEqual(left.preparation, right.preparation);
    try expectEqual(left.motion_frames, right.motion_frames);
    try expect(testSameBits(Vec, left.anchor.positions, right.anchor.positions));
    try expect(testSameBits(f32, left.anchor.yaws, right.anchor.yaws));
    try expect(testSameBits(Vec, left.motion.velocities, right.motion.velocities));
    try expect(testSameBits(Vec, left.motion.accelerations, right.motion.accelerations));
    try expect(testSameBits(Vec, left.motion.root_velocities, right.motion.root_velocities));
    try expect(testSameBits(f32, left.motion.yaw_rates, right.motion.yaw_rates));
    try expect(testSameBits(Vec, left.motion.hips_positions, right.motion.hips_positions));
    try expect(testSameBits(Quat, left.motion.hips_rotations, right.motion.hips_rotations));
    for (left.motion.toe_positions, right.motion.toe_positions) |left_toes, right_toes| {
        try expect(testSameBits(Vec, left_toes, right_toes));
    }
    try expect(testSameBits(Vec, left.motion.aim_directions, right.motion.aim_directions));
    try expect(testSameBits(f32, left.motion.aim_yaw_rates, right.motion.aim_yaw_rates));
    try expect(testSameBits(Vec, left.head_positions, right.head_positions));
    for (left.toe_velocities, right.toe_velocities) |left_toes, right_toes| {
        try expect(testSameBits(Vec, left_toes, right_toes));
    }
    try expect(testSameBits(f32, left.segment_rows, right.segment_rows));
    const left_mirror: RowMirror = left.row_mirror orelse return expect(right.row_mirror == null);
    const right_mirror: RowMirror = right.row_mirror orelse return error.TestUnexpectedResult;
    try expectEqualSlices(u32, left_mirror.columns, right_mirror.columns);
    try expect(testSameBits(f32, left_mirror.signs, right_mirror.signs));
}

/// What a drop's reading is - a character, or which refusal - without what it holds.
const TestDropKind: type = @typeInfo(DropReading).@"union".tag_type.?;

/// Expects two drop readings to be the same, bit for bit.
fn testExpectSameDropReading(left: DropReading, right: DropReading) !void {
    try expectEqual(@as(TestDropKind, left), @as(TestDropKind, right));
    switch (left) {
        .character => |left_character| {
            const right_character: DroppedCharacter = right.character;
            try testExpectSameTake(left_character.roled.take, right_character.roled.take);
            try expectEqual(left_character.roled.roles, right_character.roled.roles);
            try testExpectSamePreparedTake(left_character.prepared, right_character.prepared);
            const left_units_bits: u32 = @bitCast(left_character.units_per_metre);
            const right_units_bits: u32 = @bitCast(right_character.units_per_metre);
            try expectEqual(left_units_bits, right_units_bits);
            try expectEqual(left_character.up_axis, right_character.up_axis);
            try expectEqual(left_character.up_axis_declared, right_character.up_axis_declared);
        },
        .unreadable => |left_unreadable| {
            try expectEqualStrings(left_unreadable.errorName(), right.unreadable.errorName());
            try expectEqual(left_unreadable.line, right.unreadable.line);
        },
        .missing => |role| try expectEqual(role, right.missing),
        .not_in_chain => |role| try expectEqual(role, right.not_in_chain),
        .too_short => |frame_count| try expectEqual(frame_count, right.too_short),
    }
}

/// How the page prepares its takes: the steady anchor, the aim the hips', and else the defaults - the look ahead at
/// the step.
const test_page_preparation: TakePreparation = .{ .anchor = .steady(.hips), .aim_from = .hips };

/// `reading` written as bytes (`writeDropReading`), whose caller owns them.
fn testDropReadingBytes(gpa: Allocator, reading: DropReading) ![]u8 {
    var allocating: Writer.Allocating = .init(gpa);
    errdefer allocating.deinit();
    try writeDropReading(reading, &allocating.writer);
    return allocating.toOwnedSlice();
}

test "a drop read as a character: y up as it stands, and in centimetres, which its bones tell within a twentieth" {
    const gpa: Allocator = testing_allocator;
    var reading: DropReading = try readDrop(gpa, assets.walk_bvh.bytes(), .{});
    defer reading.deinit(gpa);
    const character: DroppedCharacter = reading.character;
    try expectEqual(codecs.bvh.UpAxis.y, character.up_axis);
    try expect(!character.up_axis_declared);
    try expect(@abs(character.units_per_metre - 100) < 5);
}

test "takes of one skeleton read in one unit, whatever pose each begins in: the walk, from its T-pose and from later" {
    const gpa: Allocator = testing_allocator;
    var whole: DropReading = try readDrop(gpa, assets.walk_bvh.bytes(), .{});
    defer whole.deinit(gpa);
    const first_frames = [_]usize{ 300, 450, 700 };
    var lowest_head: f32 = floatMax(f32);
    for (first_frames) |first_frame| {
        const later_cut: []u8 = try testWalkFrames(gpa, first_frame, 60);
        defer gpa.free(later_cut);
        var later: DropReading = try readDrop(gpa, later_cut, .{});
        defer later.deinit(gpa);
        try expectEqual(whole.character.units_per_metre, later.character.units_per_metre);
        lowest_head = @min(lowest_head, later.character.prepared.head_positions[0][1]);
    }
    // the cuts do begin in lower poses than the whole take: a unit read from the first pose would differ
    try expect(whole.character.prepared.head_positions[0][1] > lowest_head + 0.02);
}

/// A y-up BVH's text as the z-up BVH of the same motion, the caller's to free: every vector (x, y, z) become
/// (x, -z, y), and every turn about y become one about z, about z one about -y. Channels are renamed and numbers
/// negated, so no number is rounded.
fn testTurnedZUp(gpa: Allocator, y_up_bytes: []const u8) ![]u8 {
    var capture: codecs.bvh.Data = try codecs.bvh.parse(gpa, y_up_bytes, null);
    defer capture.deinit();
    const arena: Allocator = capture.arena.allocator();
    const joints: []codecs.bvh.Joint = try arena.dupe(codecs.bvh.Joint, capture.joints);
    const motion: []f32 = try arena.dupe(f32, capture.motion);
    var column: usize = 0;
    for (joints) |*joint| {
        const y_up_offset: [3]f32 = joint.offset;
        joint.offset = .{ y_up_offset[0], -y_up_offset[2], y_up_offset[1] };
        const channels: []codecs.bvh.Channel = try arena.dupe(codecs.bvh.Channel, joint.channels);
        for (channels) |*channel| {
            const goes_to_minus_y: bool = channel.* == .z_position or channel.* == .z_rotation;
            if (goes_to_minus_y) {
                for (0..capture.frame_count) |frame| {
                    motion[frame * capture.channel_count + column] *= -1;
                }
            }
            channel.* = switch (channel.*) {
                .x_position => .x_position,
                .y_position => .z_position,
                .z_position => .y_position,
                .x_rotation => .x_rotation,
                .y_rotation => .z_rotation,
                .z_rotation => .y_rotation,
            };
            column += 1;
        }
        joint.channels = channels;
    }
    capture.joints = joints;
    capture.motion = motion;
    return codecs.bvh.encode(gpa, capture);
}

test "a drop's up axis is the way its figure stands: LAFAN1's own skeleton, its bones along x, y up and turned z up" {
    const gpa: Allocator = testing_allocator;
    var reading: DropReading = try readDrop(gpa, assets.walk1_subject5_cut_bvh.bytes(), .{});
    defer reading.deinit(gpa);
    const character: DroppedCharacter = reading.character;
    try expectEqual(codecs.bvh.UpAxis.y, character.up_axis);
    // in centimetres: its bones tell the unit within a twentieth, though they lie along x
    try expect(@abs(character.units_per_metre - 100) < 5);
    const z_up_bytes: []u8 = try testTurnedZUp(gpa, assets.walk1_subject5_cut_bvh.bytes());
    defer gpa.free(z_up_bytes);
    var z_up_reading: DropReading = try readDrop(gpa, z_up_bytes, .{});
    defer z_up_reading.deinit(gpa);
    const z_up_character: DroppedCharacter = z_up_reading.character;
    try expectEqual(codecs.bvh.UpAxis.z, z_up_character.up_axis);
    try expect(@abs(z_up_character.units_per_metre - character.units_per_metre) < 1.0e-3);
    try expectEqual(character.roled.roles, z_up_character.roled.roles);
    // the same motion, whichever way the file had up
    var poses: TakePoses = try posesOfTake(gpa, character.roled.take);
    defer poses.deinit(gpa);
    var z_up_poses: TakePoses = try posesOfTake(gpa, z_up_character.roled.take);
    defer z_up_poses.deinit(gpa);
    try expectEqual(poses.global_positions.len, z_up_poses.global_positions.len);
    for (poses.global_positions, z_up_poses.global_positions) |position, z_up_position| {
        try expect(length3(position - z_up_position) < 1.0e-4);
    }
}

test "the body's forward and up are read from its bones: +z and +y on Geno; on LAFAN1's own skeleton, with the feet" {
    const gpa: Allocator = testing_allocator;
    var walk: RoledTake = try testWalkTake(gpa);
    defer walk.deinit(gpa);
    try expectEqual(vec(0, 0, 1), walk.roles.hips_forward);
    try expectEqual(vec(0, 0, 1), walk.roles.head_forward);
    try expectEqual(vec(0, 1, 0), walk.roles.hips_up);
    var own_skeleton: RoledTake = try testRoledTakeOf(gpa, assets.walk1_subject5_cut_bvh.bytes(), 100);
    defer own_skeleton.deinit(gpa);
    const roles: TakeRoles = own_skeleton.roles;
    var poses: TakePoses = try posesOfTake(gpa, own_skeleton.take);
    defer poses.deinit(gpa);
    const degrees_from_the_feet: f32 = 25;
    const most_from_the_feet: f32 = radFromDeg(degrees_from_the_feet);
    const most_degrees_of_tilt: f32 = 5;
    for (0..poses.frame_count) |frame| {
        // where the feet point, each from its ankle to its toe: a direction `readForwards` never looks at
        var feet_forward: Vec = splat(0);
        for (roles.legs) |leg| {
            feet_forward += poses.global_positions[poses.at(frame, leg.toe)];
            feet_forward -= poses.global_positions[poses.at(frame, leg.foot)];
        }
        feet_forward[1] = 0;
        for ([_]AimSource{ .hips, .head }) |source| {
            const forward: Vec = aimOfPose(source, poses.places(roles, frame), roles);
            try expect(@abs(signedAngleAboutYUpRad(feet_forward, forward)) < most_from_the_feet);
        }
        for ([_]FacingSource{ .hips, .hips_untilted }) |source| {
            const hips_yaw: f32 = facingYaw(source, poses.places(roles, frame), roles);
            const facing: Vec = vec(sinRad(hips_yaw), 0, cosRad(hips_yaw));
            try expect(@abs(signedAngleAboutYUpRad(feet_forward, facing)) < most_from_the_feet);
        }
        // it walks: the hips' own up, whichever of their axes that is, is the world's within a few degrees
        const up: Vec = rotate(poses.global_rotations[poses.at(frame, roles.hips)], roles.hips_up);
        try expect(up[1] > cosRad(radFromDeg(most_degrees_of_tilt)));
    }
}

test "the axis a knee bends about, read from the takes, Geno's and LAFAN1's own; from the hips if no knee bends (F33)" {
    const gpa: Allocator = testing_allocator;
    var walk: RoledTake = try testWalkTake(gpa);
    defer walk.deinit(gpa);
    var own_skeleton: RoledTake = try testRoledTakeOf(gpa, assets.walk1_subject5_cut_bvh.bytes(), 100);
    defer own_skeleton.deinit(gpa);
    for ([_]RoledTake{ walk, own_skeleton }) |roled| {
        const roles: TakeRoles = roled.roles;
        var poses: TakePoses = try posesOfTake(gpa, roled.take);
        defer poses.deinit(gpa);
        var bent_knees: usize = 0;
        var worst_off: f32 = 0;
        var worst_from_the_right: f32 = 0;
        for (0..poses.frame_count) |frame| {
            const right_of_the_hips: Vec = cross(roles.hips_forward, roles.hips_up);
            const right: Vec = rotate(poses.global_rotations[poses.at(frame, roles.hips)], right_of_the_hips);
            for (roles.legs) |leg| {
                const knee: Vec = poses.global_positions[poses.at(frame, leg.shin)];
                const hip_to_knee: Vec = knee - poses.global_positions[poses.at(frame, leg.thigh)];
                const knee_to_ankle: Vec = poses.global_positions[poses.at(frame, leg.foot)] - knee;
                const axis: Vec = rotate(poses.global_rotations[poses.at(frame, leg.thigh)], leg.knee_axis);
                worst_from_the_right = @max(worst_from_the_right, acosRad(clamp(dot3(axis, right), -1, 1)));
                const normal: Vec = -cross(hip_to_knee, knee_to_ankle);
                // by 20 degrees: where the leg IK takes the leg's own plane for the knee's
                const is_well_bent: bool = length3(normal) > 0.35 * length3(hip_to_knee) * length3(knee_to_ankle);
                if (is_well_bent) {
                    bent_knees += 1;
                    worst_off = @max(worst_off, acosRad(clamp(dot3(axis, normalize3(normal)), -1, 1)));
                }
            }
        }
        report.print("a knee's axis: {d} bent knees within {d:.3} rad of it, it within {d:.3} of the body's right\n", .{
            bent_knees,
            worst_off,
            worst_from_the_right,
        });
        try expect(bent_knees > poses.frame_count / 4);
        try expect(worst_off < 0.5);
        try expect(worst_from_the_right < 1);
    }
    // LAFAN1's own again, its knees held straight: the way across the hips, not far from the axis they bend about
    const read_from_the_knees: [2]LegJoints = own_skeleton.roles.legs;
    const offsets: []const Vec = own_skeleton.take.skeleton.offsets;
    for (&own_skeleton.roles.legs) |*leg| {
        leg.knee_axis = splat(0);
        for (0..own_skeleton.take.frame_count) |frame| {
            const shin: usize = own_skeleton.take.at(frame, leg.shin);
            own_skeleton.take.local_rotations[shin] = shortestTurn(offsets[leg.foot], offsets[leg.shin]);
        }
    }
    try readForwards(gpa, own_skeleton.take, &own_skeleton.roles);
    readKneeAxes(own_skeleton.take, &own_skeleton.roles);
    for (own_skeleton.roles.legs, read_from_the_knees) |leg, bent_leg| {
        const off: f32 = acosRad(clamp(dot3(leg.knee_axis, bent_leg.knee_axis), -1, 1));
        report.print("  with its knees held straight: {d:.3} rad from that\n", .{off});
        try expect(off < 0.6);
    }
}

test "a drop that starts lying down keeps its up axis: the walk, laid flat for the first third of its frames" {
    const gpa: Allocator = testing_allocator;
    const walk_cut: []u8 = try testWalkCut(gpa, 90);
    defer gpa.free(walk_cut);
    var capture: codecs.bvh.Data = try codecs.bvh.parse(gpa, walk_cut, null);
    defer capture.deinit();
    const hips_channels = [_]codecs.bvh.Channel{
        .x_position,
        .y_position,
        .z_position,
        .z_rotation,
        .y_rotation,
        .x_rotation,
    };
    try expectEqualSlices(codecs.bvh.Channel, &hips_channels, capture.joints[0].channels);
    const motion: []f32 = try capture.arena.allocator().dupe(f32, capture.motion);
    for (0..capture.frame_count / 3) |frame| {
        // a quarter turn about x and nothing else: from the toes to the head is along z
        const hips_turns: *[3]f32 = motion[frame * capture.channel_count ..][3..6];
        hips_turns.* = .{ 0, 0, 90 };
    }
    capture.motion = motion;
    const bytes: []u8 = try codecs.bvh.encode(gpa, capture);
    defer gpa.free(bytes);
    var reading: DropReading = try readDrop(gpa, bytes, .{});
    defer reading.deinit(gpa);
    try expectEqual(codecs.bvh.UpAxis.y, reading.character.up_axis);
}

test "a drop read in centimetres is its capture's take with its roles, prepared as the database prepares it" {
    const gpa: Allocator = testing_allocator;
    var reading: DropReading = try readDrop(gpa, assets.walk_bvh.bytes(), .{ .units = .centimetres });
    defer reading.deinit(gpa);
    const character: DroppedCharacter = reading.character;
    var walk: RoledTake = try testRoledTakeOf(gpa, assets.walk_bvh.bytes(), 100);
    defer walk.deinit(gpa);
    try testExpectSameTake(walk.take, character.roled.take);
    try expectEqual(walk.roles, character.roled.roles);
    var prepared: PreparedTake = try prepareTake(gpa, walk.take, walk.roles, .{});
    defer prepared.deinit(gpa);
    try testExpectSamePreparedTake(prepared, character.prepared);
    try expectEqual(@as(f32, 100), character.units_per_metre);
}

test "a drop read at a pace is the same motion so much faster: its poses and its way as they were, its speeds more" {
    const gpa: Allocator = testing_allocator;
    const pace: f32 = 1.4;
    const bytes: []const u8 = assets.walk_bvh.bytes();
    var captured: DropReading = try readDrop(gpa, bytes, .{ .units = .centimetres });
    defer captured.deinit(gpa);
    var hurried: DropReading = try readDrop(gpa, bytes, .{ .units = .centimetres, .pace = pace });
    defer hurried.deinit(gpa);
    const as_captured: character_flow.Take = captured.character.roled.take;
    const faster: character_flow.Take = hurried.character.roled.take;
    try expectApproxEqAbs(as_captured.frame_seconds, pace * faster.frame_seconds, 1.0e-6);
    try expectEqualSlices(Quat, as_captured.local_rotations, faster.local_rotations);
    try expectEqualSlices(Vec, as_captured.local_positions, faster.local_positions);
    // Smoothed over the same seconds, which are more of its frames, its speed is about so much higher.
    var mean_speeds: [2]f32 = @splat(0);
    for (&mean_speeds, [_]PreparedTake{ captured.character.prepared, hurried.character.prepared }) |*mean, prepared| {
        for (prepared.motion.velocities) |velocity| {
            mean.* += length3(velocity) / _f32(prepared.frame_count);
        }
    }
    try expectApproxEqAbs(pace, mean_speeds[1] / mean_speeds[0], 0.02);
}

test "a drop's reading written as bytes and read back is itself, bit for bit: a character and each kind of refusal" {
    const gpa: Allocator = testing_allocator;
    const headless_walk: []u8 = try gpa.dupe(u8, assets.walk_bvh.bytes());
    defer gpa.free(headless_walk);
    // Its Head and its HeadEnd renamed: the role search takes any joint named like a head.
    var head_names_renamed: usize = 0;
    while (indexOf(u8, headless_walk, "JOINT Head")) |head_at| : (head_names_renamed += 1) {
        @memcpy(headless_walk[head_at..][0.."JOINT Hood".len], "JOINT Hood");
    }
    try expectEqual(@as(usize, 2), head_names_renamed);
    const one_frame_walk: []u8 = try testWalkCut(gpa, 1);
    defer gpa.free(one_frame_walk);
    const Drop = struct { bytes: []const u8, preparation: TakePreparation = .{}, kind: TestDropKind };
    for ([_]Drop{
        .{ .bytes = assets.walk_bvh.bytes(), .kind = .character },
        // read by its hips, not by its hand, it has a mirror image as well
        .{ .bytes = assets.walk_bvh.bytes(), .preparation = test_page_preparation, .kind = .character },
        .{ .bytes = "not a capture at all", .kind = .unreadable },
        .{ .bytes = headless_walk, .kind = .missing },
        .{ .bytes = one_frame_walk, .kind = .too_short },
    }) |drop| {
        var reading: DropReading = try readDrop(gpa, drop.bytes, .{ .preparation = drop.preparation });
        defer reading.deinit(gpa);
        try expectEqual(drop.kind, @as(TestDropKind, reading));
        const bytes: []u8 = try testDropReadingBytes(gpa, reading);
        defer gpa.free(bytes);
        var read_back: DropReading = try readDropReading(gpa, bytes);
        defer read_back.deinit(gpa);
        try testExpectSameDropReading(reading, read_back);
    }
    var headless_reading: DropReading = try readDrop(gpa, headless_walk, .{});
    defer headless_reading.deinit(gpa);
    try expectEqual(codecs.bvh.Role.head, headless_reading.missing);
    var one_frame_reading: DropReading = try readDrop(gpa, one_frame_walk, .{});
    defer one_frame_reading.deinit(gpa);
    try expectEqual(@as(u32, 1), one_frame_reading.too_short);
}

test "a drop's reading refuses bytes it did not write - cut short anywhere, run on, of another kind - and keeps none" {
    const gpa: Allocator = testing_allocator;
    var reading: DropReading = try readDrop(gpa, assets.walk_bvh.bytes(), .{ .preparation = test_page_preparation });
    defer reading.deinit(gpa);
    const bytes: []u8 = try testDropReadingBytes(gpa, reading);
    defer gpa.free(bytes);
    // Cut inside the magic, right after it, inside the skeleton's names, and at 31 places spread over the arrays: each
    // is refused, and whatever was read before the cut is freed (the testing allocator counts every byte).
    const early_cuts = [_]usize{ 3, drop_reading_magic.len, drop_reading_magic.len + 6, drop_reading_magic.len + 40 };
    for (early_cuts) |cut| {
        try expectError(error.MalformedBytes, readDropReading(gpa, bytes[0..cut]));
    }
    for (1..32) |part| {
        const cut: usize = part * bytes.len / 32;
        try expectError(error.MalformedBytes, readDropReading(gpa, bytes[0..cut]));
    }
    const run_on: []u8 = try allocPrint(gpa, "{s}!", .{bytes});
    defer gpa.free(run_on);
    try expectError(error.MalformedBytes, readDropReading(gpa, run_on));
    bytes[0] ^= 1;
    try expectError(error.MalformedBytes, readDropReading(gpa, bytes));
    // a mirror that a cursor would read past a row's last number, or past its own, without a look
    const mirror: RowMirror = reading.character.prepared.row_mirror orelse return error.TestUnexpectedResult;
    defer reading.character.prepared.row_mirror = mirror;
    const width: usize = mirror.columns.len;
    const outside_the_row: []u32 = try gpa.dupe(u32, mirror.columns);
    defer gpa.free(outside_the_row);
    outside_the_row[7] = _u32(width);
    for ([_]RowMirror{
        .{ .columns = outside_the_row, .signs = mirror.signs },
        .{ .columns = mirror.columns[0 .. width - 1], .signs = mirror.signs },
        .{ .columns = mirror.columns, .signs = mirror.signs[0 .. width - 1] },
    }) |broken| {
        reading.character.prepared.row_mirror = broken;
        const broken_bytes: []u8 = try testDropReadingBytes(gpa, reading);
        defer gpa.free(broken_bytes);
        try expectError(error.MalformedBytes, readDropReading(gpa, broken_bytes));
    }
}

test "a drop of two frames prepares, every number finite; of one frame it is too short to move" {
    const gpa: Allocator = testing_allocator;
    const two_frame_walk: []u8 = try testWalkCut(gpa, 2);
    defer gpa.free(two_frame_walk);
    var reading: DropReading = try readDrop(gpa, two_frame_walk, .{});
    defer reading.deinit(gpa);
    const prepared: PreparedTake = reading.character.prepared;
    try expectEqual(@as(usize, 2), prepared.frame_count);
    const vector_tracks = [_][]const Vec{
        prepared.anchor.positions,
        prepared.motion.velocities,
        prepared.motion.accelerations,
        prepared.motion.root_velocities,
        prepared.motion.hips_positions,
        prepared.motion.toe_positions[0],
        prepared.motion.toe_positions[1],
        prepared.motion.aim_directions,
        prepared.head_positions,
        prepared.toe_velocities[0],
        prepared.toe_velocities[1],
    };
    for (vector_tracks) |track| {
        for (track) |value| {
            try expect(isFinite(value[0]) and isFinite(value[1]) and isFinite(value[2]));
        }
    }
    for (prepared.segment_rows) |number| {
        try expect(isFinite(number));
    }
    for (prepared.anchor.yaws, prepared.motion.yaw_rates, prepared.motion.aim_yaw_rates) |yaw, rate, aim_rate| {
        try expect(isFinite(yaw) and isFinite(rate) and isFinite(aim_rate));
    }
}

// ---- MM3: the search ---------------------------------------------------------------------------------------------

/// Row `row` of the search table with noise of spread `spread` added to each of its numbers - a normal draw of `rng`
/// at the number's own place in the table - into `out_query`. The table is normalised: a spread of 1 is a kind's own
/// spread, before its weight.
fn testNoisyQuery(
    database: Database,
    row: usize,
    spread: f32,
    rng: zn.Rng,
    out_query: []f32,
) void {
    const width: usize = database.features.rowWidth();
    const numbers: []const f32 = database.tables[0].rows[row * width ..][0..width];
    for (out_query, numbers, 0..) |*query_number, number, column| {
        const draw_index: u32 = @intCast(row * width + column);
        query_number.* = number + spread * rng.normal(f32, draw_index);
    }
}

/// Expects the tree and the brute force to answer `query` alike: the same row, the same squared distance to the bit.
fn testExpectTreeAsBruteForce(
    database: *const Database,
    heap: *SearchHeap,
    query: []const f32,
) !SearchResult {
    const by_brute_force: SearchResult = database.tables[0].search(heap, query, .{ .method = .brute_force }) orelse
        return error.NoLegalFrame;
    const by_tree: SearchResult = database.tables[0].search(heap, query, .{ .method = .tree }) orelse
        return error.NoLegalFrame;
    try expectEqual(by_brute_force.search_row, by_tree.search_row);
    try expectEqual(by_brute_force.take_frame, by_tree.take_frame);
    const brute_force_bits: u32 = @bitCast(by_brute_force.squared_distance);
    const tree_bits: u32 = @bitCast(by_tree.squared_distance);
    try expectEqual(brute_force_bits, tree_bits);
    return by_tree;
}

test "the search: the tree answers each legal row of the walk and aiming cut, noise added, as the brute force (M-G4)" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testWalkAndAimingDatabase(gpa);
    defer database.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    const query: []f32 = try gpa.alloc(f32, database.features.rowWidth());
    defer gpa.free(query);
    // No noise - each row finds itself, or an identical row before it - then a tenth of a spread, one, and three.
    const spreads = [_]f32{ 0, 0.1, 1, 3 };
    for (spreads, 0..) |spread, spread_index| {
        const rng: zn.Rng = .init(@intCast(spread_index + 1));
        for (0..database.tables[0].frames.len) |row| {
            testNoisyQuery(database, row, spread, rng, query);
            const answer: SearchResult = try testExpectTreeAsBruteForce(&database, &heap, query);
            const without_noise: bool = spread == 0;
            if (without_noise) {
                try expectEqual(@as(f32, 0), answer.squared_distance);
                try expect(answer.search_row <= row);
            }
        }
    }
}

test "the search: a feature change rebuilds the tree with the table - its width - and it answers as the brute force" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testWalkAndAimingDatabase(gpa);
    defer database.deinit(gpa);
    const width_before: usize = database.features.rowWidth();
    var features: FeatureSettings = database.features;
    features.weights[@backingInt(FeatureKind.future_velocity)] = 0.5;
    try database.rebuild(gpa, features);
    const width: usize = database.features.rowWidth();
    try expect(width != width_before);
    try expectEqual(width, database.tables[0].tree.?.dimension);
    try expectEqual(database.tables[0].frames.len, database.tables[0].tree.?.row_count);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    const query: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(query);
    const rng: zn.Rng = .init(11);
    var row: usize = 0;
    while (row < database.tables[0].frames.len) : (row += 5) {
        testNoisyQuery(database, row, 0.5, rng, query);
        _ = try testExpectTreeAsBruteForce(&database, &heap, query);
    }
}

test "the search: within a budget the tree reads under the budget and a node more, and is never nearer than exact" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testWalkAndAimingDatabase(gpa);
    defer database.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    const query: []f32 = try gpa.alloc(f32, database.features.rowWidth());
    defer gpa.free(query);
    const rng: zn.Rng = .init(13);
    const row_budget: u32 = 64;
    var row: usize = 0;
    while (row < database.tables[0].frames.len) : (row += 3) {
        testNoisyQuery(database, row, 0.5, rng, query);
        const exact: SearchResult = database.tables[0].search(&heap, query, .{}) orelse return error.NoLegalFrame;
        const budgeted: SearchResult = database.tables[0].search(&heap, query, .{ .row_budget = row_budget }) orelse
            return error.NoLegalFrame;
        // The budget is looked at before each node, and a node reads at most its children.
        try expect(budgeted.rows_read < row_budget + search_tree_children);
        try expect(budgeted.squared_distance >= exact.squared_distance);
    }
}

test "the search: a database with no legal frame - a take of two frames - answers nothing, by either method" {
    const gpa: Allocator = testing_allocator;
    const two_frame_walk: []u8 = try testWalkCut(gpa, 2);
    defer gpa.free(two_frame_walk);
    var reading: DropReading = try readDrop(gpa, two_frame_walk, .{ .units = .centimetres });
    const character: *DroppedCharacter = &reading.character;
    defer character.roled.deinit(gpa);
    var database: Database = .{ .features = .{} };
    defer database.deinit(gpa);
    database.addTake(gpa, character.prepared) catch |err| {
        character.prepared.deinit(gpa);
        return err;
    };
    try expectEqual(@as(usize, 0), database.tables[0].frames.len);
    try expect(database.tables[0].tree == null);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    const query: []f32 = try gpa.alloc(f32, database.features.rowWidth());
    defer gpa.free(query);
    @memset(query, 0);
    try expect(database.tables[0].search(&heap, query, .{ .method = .brute_force }) == null);
    try expect(database.tables[0].search(&heap, query, .{ .method = .tree }) == null);
}

/// `tree` as bytes (`writeSearchTree`), the caller's.
fn testSearchTreeBytes(gpa: Allocator, tree: SearchTree) ![]u8 {
    var allocating: Writer.Allocating = .init(gpa);
    errdefer allocating.deinit();
    try writeSearchTree(tree, &allocating.writer);
    return allocating.toOwnedSlice();
}

test "the search: the owner's tree, across as bytes, answers as the rebuild's, and before it every row is read" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testWalkAndAimingDatabase(gpa);
    defer database.deinit(gpa);
    var owned: Database = .{ .features = .{}, .tree_builder = .owner };
    defer owned.deinit(gpa);
    try testAddTake(gpa, &owned, assets.walk_bvh.bytes());
    try testAddTake(gpa, &owned, assets.aiming_cut_bvh.bytes());
    try expectEqual(@as(u32, 2), owned.tables[0].version);
    try expect(owned.tables[0].tree == null);
    const width: usize = owned.features.rowWidth();
    // the owner's tree, as its job builds it and its page reads it back
    var built: SearchTree = try searchTreeOf(gpa, owned.tables[0].rows, width);
    defer built.deinit(gpa);
    const bytes: []u8 = try testSearchTreeBytes(gpa, built);
    defer gpa.free(bytes);
    var read_back: SearchTree = try readSearchTree(gpa, bytes);
    var is_the_databases: bool = false;
    defer {
        if (!is_the_databases) {
            read_back.deinit(gpa);
        }
    }
    // the tree the rebuild made of the same takes, node for node and number for number
    const rebuilt: SearchTree = database.tables[0].tree.?;
    try expectEqual(rebuilt.dimension, read_back.dimension);
    try expectEqual(rebuilt.row_count, read_back.row_count);
    try expectEqualSlices(SearchTree.Node, rebuilt.nodes, read_back.nodes);
    try expect(testSameBits(f32, rebuilt.representative_rows, read_back.representative_rows));
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    const query: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(query);
    const rng: zn.Rng = .init(19);
    const row_count: usize = owned.tables[0].frames.len;
    for ([_]bool{ false, true }) |has_its_tree| {
        if (has_its_tree) {
            is_the_databases = owned.tables[0].installTree(gpa, read_back, owned.tables[0].version);
            try expect(is_the_databases);
        }
        var row: usize = 0;
        while (row < row_count) : (row += 7) {
            testNoisyQuery(owned, row, 0.5, rng, query);
            const expected: SearchResult = database.tables[0].search(&heap, query, .{}) orelse
                return error.NoLegalFrame;
            const answer: SearchResult = owned.tables[0].search(&heap, query, .{}) orelse return error.NoLegalFrame;
            try expectEqual(expected.search_row, answer.search_row);
            try expectEqual(expected.squared_distance, answer.squared_distance);
            const expected_rows_read: usize = if (has_its_tree) expected.rows_read else row_count;
            try expectEqual(expected_rows_read, answer.rows_read);
        }
    }
}

test "the search: the tree of an earlier table is not taken, and the next rebuild lets the owner's tree go" {
    const gpa: Allocator = testing_allocator;
    var database: Database = .{ .features = .{}, .tree_builder = .owner };
    defer database.deinit(gpa);
    try testAddTake(gpa, &database, assets.walk_bvh.bytes());
    const width: usize = database.features.rowWidth();
    const first_version: u32 = database.tables[0].version;
    var early: SearchTree = try searchTreeOf(gpa, database.tables[0].rows, width);
    defer early.deinit(gpa);
    try testAddTake(gpa, &database, assets.aiming_cut_bvh.bytes());
    try expect(!database.tables[0].installTree(gpa, early, first_version));
    try expect(database.tables[0].tree == null);
    var late: SearchTree = try searchTreeOf(gpa, database.tables[0].rows, width);
    var is_the_databases: bool = false;
    defer {
        if (!is_the_databases) {
            late.deinit(gpa);
        }
    }
    is_the_databases = database.tables[0].installTree(gpa, late, database.tables[0].version);
    try expect(is_the_databases);
    try expect(database.tables[0].tree != null);
    // the same features again: the same rows, but another table, whose tree the owner has yet to build
    try database.rebuild(gpa, database.features);
    try expect(database.tables[0].tree == null);
}

test "the search: a tree's bytes are refused cut short, run on, of another kind, or pointing outside the tree" {
    const gpa: Allocator = testing_allocator;
    var database: Database = .{ .features = .{} };
    defer database.deinit(gpa);
    try testAddTake(gpa, &database, assets.walk_bvh.bytes());
    const tree: SearchTree = database.tables[0].tree.?;
    const bytes: []u8 = try testSearchTreeBytes(gpa, tree);
    defer gpa.free(bytes);
    for ([_]usize{ 3, search_tree_magic.len, search_tree_magic.len + 10, bytes.len / 2, bytes.len - 1 }) |cut| {
        try expectError(error.MalformedBytes, readSearchTree(gpa, bytes[0..cut]));
    }
    const run_on: []u8 = try allocPrint(gpa, "{s}!", .{bytes});
    defer gpa.free(run_on);
    try expectError(error.MalformedBytes, readSearchTree(gpa, run_on));
    // a drop's reading is another kind
    try expectError(error.MalformedBytes, readDropReading(gpa, bytes));
    // the root's first child node: the root itself, which a search would visit for ever
    const nodes: []SearchTree.Node = try gpa.dupe(SearchTree.Node, tree.nodes);
    defer gpa.free(nodes);
    nodes[0].child_nodes[0] = 0;
    var circular: SearchTree = tree;
    circular.nodes = nodes;
    const circular_bytes: []u8 = try testSearchTreeBytes(gpa, circular);
    defer gpa.free(circular_bytes);
    try expectError(error.MalformedBytes, readSearchTree(gpa, circular_bytes));
}

test "a rebuild out of memory at any one of its allocations leaves the database as it was, and still searchable" {
    var database: Database = try testWalkAndAimingDatabase(testing_allocator);
    defer database.deinit(testing_allocator);
    const width_before: usize = database.features.rowWidth();
    const rows_before: []f32 = try testing_allocator.dupe(f32, database.tables[0].rows);
    defer testing_allocator.free(rows_before);
    var heap: SearchHeap = try database.makeSearchHeap(testing_allocator);
    defer heap.deinit(testing_allocator);
    const query: []f32 = try testing_allocator.alloc(f32, width_before);
    defer testing_allocator.free(query);
    const rng: zn.Rng = .init(17);
    testNoisyQuery(database, 100, 0.5, rng, query);
    const answer_before: SearchResult = database.tables[0].search(&heap, query, .{}) orelse return error.NoLegalFrame;
    var features: FeatureSettings = database.features;
    features.weights[@backingInt(FeatureKind.future_velocity)] = 0.5;
    // Each allocation of the rebuild fails in turn - the rows', the normalisation's, the search table's, the tree's -
    // until one rebuild goes through.
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing_allocator: std.testing.FailingAllocator = .init(testing_allocator, .{ .fail_index = fail_index });
        database.rebuild(failing_allocator.allocator(), features) catch |err| {
            try expectEqual(error.OutOfMemory, err);
            try expectEqual(width_before, database.features.rowWidth());
            try expect(testSameBits(f32, rows_before, database.tables[0].rows));
            const answer: SearchResult = database.tables[0].search(&heap, query, .{}) orelse return error.NoLegalFrame;
            try expectEqual(answer_before.search_row, answer.search_row);
            continue;
        };
        break;
    }
    // Five arrays and a tree, so more than five allocations: each was made to fail once.
    try expect(fail_index > 5);
    try expect(database.features.rowWidth() != width_before);
}

/// `bytes` read as a drop in centimetres and added to `database`; the take with its roles let go.
fn testAddDrop(gpa: Allocator, database: *Database, bytes: []const u8) !void {
    var reading: DropReading = try readDrop(gpa, bytes, .{ .units = .centimetres });
    const is_a_character: bool = reading == .character;
    if (!is_a_character) {
        reading.deinit(gpa);
        return error.NotACharacter;
    }
    const character: *DroppedCharacter = &reading.character;
    character.roled.deinit(gpa);
    database.addTake(gpa, character.prepared) catch |err| {
        character.prepared.deinit(gpa);
        return err;
    };
}

/// The node sizes the timing table tries, the database's own 8 (D18) among them: how K trades the rows a search reads
/// against the bookkeeping of a deeper tree.
const test_timing_children = [_]usize{ 8, 16, 32, 64 };

/// The noise the timing table's queries carry, in kind-spreads: near the table, a third of a spread off, and far.
const test_timing_spreads = [_]f32{ 0.1, 0.3, 1 };

/// Prints, under `-Dtest-report`, what a tree of `children` children a node costs over `database`'s search table: its
/// build, and `queries` searched exactly - their time against `brute_force_seconds`, and the rows read - and expects
/// every answer to be the brute force's (`brute_force_rows`).
fn testReportTreeTimings(
    comptime children: usize,
    gpa: Allocator,
    database: Database,
    queries: []const f32,
    brute_force_rows: []const usize,
    brute_force_seconds: f64,
) !void {
    const io: Io = std.testing.io;
    const width: usize = database.features.rowWidth();
    // lint:off own-clock: a measurement test's own timing, on the host
    const build_started: Io.Timestamp = Io.Clock.now(.awake, io);
    var tree: zn.BallTree(children) = try .build(gpa, database.tables[0].rows, width, .{});
    defer tree.deinit(gpa);
    // lint:off own-clock: a measurement test's own timing, on the host
    const build_finished: Io.Timestamp = Io.Clock.now(.awake, io);
    var scratch: zn.BallTreeScratch = try tree.makeScratch(gpa);
    defer scratch.deinit(gpa);
    var rows_read: usize = 0;
    var disagreements: usize = 0;
    // lint:off own-clock: a measurement test's own timing, on the host
    const search_started: Io.Timestamp = Io.Clock.now(.awake, io);
    for (brute_force_rows, 0..) |brute_force_row, query_index| {
        const query: []const f32 = queries[query_index * width ..][0..width];
        const answer: zn.BallTreeAnswer = try tree.nearest(query, .{}, &scratch);
        rows_read += answer.rows_read;
        const disagrees: bool = answer.nearest.row != brute_force_row;
        if (disagrees) {
            disagreements += 1;
        }
    }
    // lint:off own-clock: a measurement test's own timing, on the host
    const search_finished: Io.Timestamp = Io.Clock.now(.awake, io);
    const search_seconds: f64 = _f64(search_finished.nanoseconds - search_started.nanoseconds) * 1.0e-9;
    const build_seconds: f64 = _f64(build_finished.nanoseconds - build_started.nanoseconds) * 1.0e-9;
    const query_count: f64 = _f64(brute_force_rows.len);
    report.print("    tree K = {d}: {d:.1} us a search ({d:.2}x the brute force's speed), {d:.0} rows read; " ++
        "built in {d:.1} ms\n", .{
        children,
        search_seconds / query_count * 1.0e6,
        brute_force_seconds / search_seconds,
        _f64(rows_read) / query_count,
        build_seconds * 1.0e3,
    });
    try expectEqual(@as(usize, 0), disagreements);
}

/// Prints, under `-Dtest-report`, what a search of `database` costs (M-G4): for each noise of `test_timing_spreads`, a
/// thousand queries - rows of the table spread over it, with that noise - searched by brute force through the database,
/// then by trees of each node size of `test_timing_children`; and expects every tree to answer as the brute force.
fn testReportSearchTimings(
    gpa: Allocator,
    label: []const u8,
    database: *Database,
) !void {
    const io: Io = std.testing.io;
    const width: usize = database.features.rowWidth();
    const row_count: usize = database.tables[0].frames.len;
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    const query_count: usize = 1000;
    const queries: []f32 = try gpa.alloc(f32, query_count * width);
    defer gpa.free(queries);
    const brute_force_rows: []usize = try gpa.alloc(usize, query_count);
    defer gpa.free(brute_force_rows);
    report.print("{s}: {d} legal rows of {d} numbers\n", .{ label, row_count, width });
    for (test_timing_spreads, 0..) |spread, spread_index| {
        const rng: zn.Rng = .init(@intCast(19 + spread_index));
        for (0..query_count) |query_index| {
            const row: usize = query_index * row_count / query_count;
            testNoisyQuery(database.*, row, spread, rng, queries[query_index * width ..][0..width]);
        }
        // lint:off own-clock: a measurement test's own timing, on the host
        const started: Io.Timestamp = Io.Clock.now(.awake, io);
        for (brute_force_rows, 0..) |*brute_force_row, query_index| {
            const query: []const f32 = queries[query_index * width ..][0..width];
            const answer: SearchResult = database.tables[0].search(&heap, query, .{ .method = .brute_force }) orelse
                return error.NoLegalFrame;
            brute_force_row.* = answer.search_row;
        }
        // lint:off own-clock: a measurement test's own timing, on the host
        const finished: Io.Timestamp = Io.Clock.now(.awake, io);
        const brute_force_seconds: f64 = _f64(finished.nanoseconds - started.nanoseconds) * 1.0e-9;
        report.print("  noise {d:.1}: brute force {d:.1} us a search, every row read\n", .{
            spread,
            brute_force_seconds / _f64(query_count) * 1.0e6,
        });
        inline for (test_timing_children) |children| {
            try testReportTreeTimings(children, gpa, database.*, queries, brute_force_rows, brute_force_seconds);
        }
    }
}

test "the search's timings, by brute force and by the tree: the fixture, and every Geno take of the assets (M-G4)" {
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var fixture: Database = try testWalkAndAimingDatabase(gpa);
    defer fixture.deinit(gpa);
    try testReportSearchTimings(gpa, "the walk and the aiming cut", &fixture);
    var largest: Database = .{ .features = .{} };
    defer largest.deinit(gpa);
    const geno_takes = [_][]const u8{
        assets.walk.bytes(),
        assets.run.bytes(),
        assets.dance1.bytes(),
        assets.dance2.bytes(),
        assets.fall_and_get_up.bytes(),
    };
    for (geno_takes) |bytes| {
        try testAddDrop(gpa, &largest, bytes);
    }
    try testReportSearchTimings(gpa, "every Geno take of the assets", &largest);
}

// ---- MM4: the controller -----------------------------------------------------------------------------------------

/// The walk alone in a database, prepared as `preparation` says.
fn testWalkDatabase(gpa: Allocator, preparation: TakePreparation) !Database {
    var roled: RoledTake = try testRoledTakeOf(gpa, assets.walk_bvh.bytes(), 100);
    defer roled.deinit(gpa);
    var prepared: PreparedTake = try prepareTake(gpa, roled.take, roled.roles, preparation);
    var database: Database = .{ .features = .{} };
    errdefer database.deinit(gpa);
    database.addTake(gpa, prepared) catch |err| {
        prepared.deinit(gpa);
        return err;
    };
    return database;
}

/// The walk prepared to be played back exactly: its anchor's root velocity unsmoothed - played forward, it lands on
/// the take's own anchor (the plan's 7.6) - and no lookahead.
fn testExactWalkDatabase(gpa: Allocator) !Database {
    var anchor: AnchorSettings = .flomo;
    anchor.root_velocity_smoothing_seconds = 0;
    return testWalkDatabase(gpa, .{ .anchor = anchor, .lookahead_seconds = 0 });
}

test "the controller plays the walk back exactly - one cursor, no lookahead: its poses and anchor the take's (M-G1)" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testExactWalkDatabase(gpa);
    defer database.deinit(gpa);
    // the legs left as the take has them: the feet have their own tests, below
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var controller: Controller = try .init(gpa, &database, .{
        .mode = .playback,
        .blend = .{ .mode = .basic },
        .feet = .{ .leg_ik = false },
    });
    defer controller.deinit(gpa);
    const prepared: PreparedTake = database.takes.items[0];
    var walk: RoledTake = try testRoledTakeOf(gpa, assets.walk_bvh.bytes(), 100);
    defer walk.deinit(gpa);
    var poses: TakePoses = try posesOfTake(gpa, walk.take);
    defer poses.deinit(gpa);
    var largest_joint_gap: f32 = 0;
    var largest_anchor_gap: f32 = 0;
    var largest_yaw_gap: f32 = 0;
    // two seconds from each start
    for ([_]usize{ 100, 500, 900 }) |start_frame| {
        controller.startAt(&database, 0, start_frame);
        for (1..121) |steps| {
            controller.step(&database, &heap, .{}, prepared.frame_seconds);
            const frame: usize = start_frame + steps;
            for (controller.global_positions, 0..) |position, joint| {
                const joint_gap: f32 = length3(position - poses.global_positions[poses.at(frame, joint)]);
                largest_joint_gap = @max(largest_joint_gap, joint_gap);
            }
            const anchor_gap: f32 = length3(controller.anchor_position - prepared.anchor.positions[frame]);
            largest_anchor_gap = @max(largest_anchor_gap, anchor_gap);
            const yaw_gap: f32 = @abs(wrapAngleRad(controller.anchor_yaw - prepared.anchor.yaws[frame]));
            largest_yaw_gap = @max(largest_yaw_gap, yaw_gap);
        }
    }
    report.print("exact playback: joints {e} m, anchor {e} m, yaw {e} rad at most\n", .{
        largest_joint_gap,
        largest_anchor_gap,
        largest_yaw_gap,
    });
    // the bones have one length, in the take and in the controller's pose (F15, D19): every joint lands
    try expect(largest_joint_gap < 1.0e-5);
    try expect(largest_anchor_gap < 1.0e-5);
    try expect(largest_yaw_gap < 1.0e-5);
}

/// A controller that plays what it is given: the page's own settings - dragged, in the matching mode - but no search
/// ever due and the legs left as the takes have them.
fn testPlayer(gpa: Allocator, database: *Database) !Controller {
    var controller: Controller = try .init(gpa, database, .{ .feet = .{ .leg_ik = false } });
    controller.search_timer_seconds = floatMax(f32);
    controller.early_search_cooldown_seconds = floatMax(f32);
    return controller;
}

/// The largest gaps of a controller from a take (`note`): a joint's in metres, the anchor's, and its yaw's in radians.
const TestPlaybackGaps = struct {
    joint: f32 = 0,
    anchor: f32 = 0,
    yaw: f32 = 0,

    /// `controller`, after a step that brought it to frame `frame` of `prepared`, whose own poses are `poses`.
    fn note(
        gaps: *TestPlaybackGaps,
        controller: Controller,
        prepared: PreparedTake,
        poses: TakePoses,
        frame: usize,
    ) void {
        for (controller.global_positions, 0..) |position, joint| {
            gaps.joint = @max(gaps.joint, length3(position - poses.global_positions[poses.at(frame, joint)]));
        }
        gaps.anchor = @max(gaps.anchor, length3(controller.anchor_position - prepared.anchor.positions[frame]));
        gaps.yaw = @max(gaps.yaw, @abs(wrapAngleRad(controller.anchor_yaw - prepared.anchor.yaws[frame])));
    }
};

test "a take dragged after its cursor is played back exactly, looking ahead at the step: the whole walk (F25)" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testWalkDatabase(gpa, test_page_preparation);
    defer database.deinit(gpa);
    const prepared: PreparedTake = database.takes.items[0];
    var walk: RoledTake = try testRoledTakeOf(gpa, assets.walk_bvh.bytes(), 100);
    defer walk.deinit(gpa);
    var poses: TakePoses = try posesOfTake(gpa, walk.take);
    defer poses.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var controller: Controller = try testPlayer(gpa, &database);
    defer controller.deinit(gpa);
    try expectEqual(BlendMode.lookahead_dragging, controller.settings.blend.mode);
    controller.startAt(&database, 0, 0);
    var gaps: TestPlaybackGaps = .{};
    for (1..prepared.frame_count) |frame| {
        controller.step(&database, &heap, .{}, prepared.frame_seconds);
        gaps.note(controller, prepared, poses, frame);
    }
    report.print("the whole walk, dragged: joints {e} m, anchor {e} m, yaw {e} rad at most\n", .{
        gaps.joint,
        gaps.anchor,
        gaps.yaw,
    });
    // twenty seconds of steps added up in f32, where two seconds from each start are under 1e-5
    try expect(gaps.joint < 5.0e-5);
    try expect(gaps.anchor < 5.0e-5);
    try expect(gaps.yaw < 5.0e-5);
}

/// `position` as the anchor sees it.
fn testFromAnchor(controller: *const Controller, position: Vec) Vec {
    return rotateAboutYUp(position - controller.anchor_position, -controller.anchor_yaw);
}

test "a dragged take is the take at every length of step, though it changes from one step to the next (F25)" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testWalkDatabase(gpa, test_page_preparation);
    defer database.deinit(gpa);
    const prepared: PreparedTake = database.takes.items[0];
    const joint_count: usize = prepared.skeleton.jointCount();
    var walk: RoledTake = try testRoledTakeOf(gpa, assets.walk_bvh.bytes(), 100);
    defer walk.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var controller: Controller = try testPlayer(gpa, &database);
    defer controller.deinit(gpa);
    const local_positions: []Vec = try gpa.dupe(Vec, prepared.skeleton.offsets);
    defer gpa.free(local_positions);
    const local_rotations: []Quat = try gpa.alloc(Quat, joint_count);
    defer gpa.free(local_rotations);
    const global_positions: []Vec = try gpa.alloc(Vec, joint_count);
    defer gpa.free(global_positions);
    const global_rotations: []Quat = try gpa.alloc(Quat, joint_count);
    defer gpa.free(global_rotations);
    const start_frame: usize = 200;
    controller.startAt(&database, 0, start_frame);
    // a page's frames: a fast screen's, a slow one's, a hitch
    const step_lengths = [_]f32{ 1.0 / 144.0, 1.0 / 144.0, 1.0 / 37.0, 1.0 / 60.0, 0.05, 1.0 / 90.0 };
    var seconds: f64 = 0;
    var gap_sum: f64 = 0;
    var largest_gap: f32 = 0;
    const step_count: usize = 500;
    for (0..step_count) |step_index| {
        const dt: f32 = step_lengths[step_index % step_lengths.len];
        controller.step(&database, &heap, .{}, dt);
        seconds += dt;
        // the take there, from its own frames and not from its rows: each joint along the arc from one to the next
        const frames: f64 = _f64(start_frame) + seconds / prepared.frame_seconds;
        const frame: usize = @trunc(frames);
        const share: f32 = _f32(frames - _f64(frame));
        for (local_rotations, 0..) |*rotation, joint| {
            const frame_before: Quat = walk.take.local_rotations[walk.take.at(frame, joint)];
            const frame_after: Quat = walk.take.local_rotations[walk.take.at(frame + 1, joint)];
            rotation.* = zm.slerp(frame_before, frame_after, share);
        }
        const hips: []const Quat = prepared.motion.hips_rotations;
        local_rotations[0] = zm.slerp(hips[frame], hips[frame + 1], share);
        const roots: []const Vec = prepared.motion.hips_positions;
        local_positions[0] = lerp(roots[frame], roots[frame + 1], share);
        character_flow.forwardKinematics(
            prepared.skeleton.parents,
            local_positions,
            local_rotations,
            global_positions,
            global_rotations,
        );
        for (controller.global_positions, global_positions) |position, expected| {
            const gap: f32 = length3(testFromAnchor(&controller, position) - expected);
            gap_sum += gap;
            largest_gap = @max(largest_gap, gap);
        }
    }
    const mean_gap: f32 = _f32(gap_sum / _f64(step_count * joint_count));
    report.print("the walk at changing steps, dragged: a joint {e} m from the take's, {e} at most\n", .{
        mean_gap,
        largest_gap,
    });
    // between two frames nobody knows the take: the arc of this pose and the curve through the rows (F31) part by a
    // millimetre or so where it moves the most
    try expect(mean_gap < 1.0e-4);
    try expect(largest_gap < 3.0e-3);
}

test "between two rows the pose is on the curve through them: every other frame of the run left out, and met (F31)" {
    const gpa: Allocator = testing_allocator;
    var reading: DropReading = try readDrop(gpa, assets.run.bytes(), .{ .units = .auto });
    defer reading.deinit(gpa);
    const run: character_flow.Take = reading.character.roled.take;
    var halved: character_flow.Take = try character_flow.resampleTake(gpa, run, 2 * run.frame_seconds);
    defer halved.deinit(gpa);
    try expectEqual(run.frame_count / 2, halved.frame_count);
    var database: Database = .{ .features = .{} };
    defer database.deinit(gpa);
    var prepared: PreparedTake =
        try prepareTake(gpa, halved, reading.character.roled.roles, test_page_preparation);
    database.addTake(gpa, prepared) catch |err| {
        prepared.deinit(gpa);
        return err;
    };
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var controller: Controller = try testPlayer(gpa, &database);
    defer controller.deinit(gpa);
    const start_frame: usize = 2;
    controller.startAt(&database, 0, start_frame / 2);
    var gap_sum: f64 = 0;
    var gap_count: usize = 0;
    for (start_frame + 1..run.frame_count - 3) |frame| {
        controller.step(&database, &heap, .{}, run.frame_seconds);
        const was_left_out: bool = frame % 2 == 1;
        if (!was_left_out) {
            continue;
        }
        // but the hips, whose turn is seen from an anchor smoothed over the rows that are left
        for (1..run.skeleton.jointCount()) |joint| {
            gap_sum += angleBetween(controller.local_rotations[joint], run.local_rotations[run.at(frame, joint)]);
            gap_count += 1;
        }
    }
    const mean_degrees_off: f32 = degFromRad(_f32(gap_sum / _f64(gap_count)));
    report.print("the run, half its frames left out: a joint {d:.4} degrees off at those, on average\n", .{
        mean_degrees_off,
    });
    try expect(mean_degrees_off < 0.03);
}

test "a cursor that goes on where the last one stands leaves no trace: its pose, its anchor and its speed (F25)" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testWalkDatabase(gpa, test_page_preparation);
    defer database.deinit(gpa);
    const prepared: PreparedTake = database.takes.items[0];
    var walk: RoledTake = try testRoledTakeOf(gpa, assets.walk_bvh.bytes(), 100);
    defer walk.deinit(gpa);
    var poses: TakePoses = try posesOfTake(gpa, walk.take);
    defer poses.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var controller: Controller = try testPlayer(gpa, &database);
    defer controller.deinit(gpa);
    const start_frame: usize = 200;
    controller.startAt(&database, 0, start_frame);
    var gaps: TestPlaybackGaps = .{};
    var most_playing: usize = 0;
    for (1..241) |steps| {
        controller.step(&database, &heap, .{}, prepared.frame_seconds);
        const frame: usize = start_frame + steps;
        gaps.note(controller, prepared, poses, frame);
        most_playing = @max(most_playing, controller.activeCursorCount());
        // a search that finds the very frame it stands at, every 14 steps
        const finds_where_it_stands: bool = steps % 14 == 0;
        if (finds_where_it_stands) {
            controller.spawnCursor(&database, .{ .take = 0, .frame = _u32(frame) }, false);
        }
    }
    report.print("cursors going on where the last stood: joints {e} m, anchor {e} m, yaw {e} rad at most\n", .{
        gaps.joint,
        gaps.anchor,
        gaps.yaw,
    });
    try expect(most_playing >= 2);
    try expect(gaps.joint < 1.0e-5);
    try expect(gaps.anchor < 1.0e-5);
    try expect(gaps.yaw < 1.0e-5);
}

test "two moments of a take blended half and half are dragged exactly too: the axes stay raw until shown (F25)" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testWalkDatabase(gpa, test_page_preparation);
    defer database.deinit(gpa);
    const prepared: PreparedTake = database.takes.items[0];
    var walk: RoledTake = try testRoledTakeOf(gpa, assets.walk_bvh.bytes(), 100);
    defer walk.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var controller: Controller = try testPlayer(gpa, &database);
    defer controller.deinit(gpa);
    const start_frames = [2]usize{ 500, 800 };
    controller.startAt(&database, 0, start_frames[0]);
    for (controller.cursors[0..2], start_frames) |*cursor, start_frame| {
        cursor.* = .{
            .first_frame = start_frame,
            .last_frame = prepared.frame_count - 1,
            .target_weight = 0.5,
            .weight = .atRest(0.5),
            .fast_weight = .atRest(0.5),
            .active = true,
        };
    }
    var largest_gap: f32 = 0;
    var shortest_axis: f32 = 1;
    for (1..241) |steps| {
        controller.step(&database, &heap, .{}, prepared.frame_seconds);
        for (controller.local_rotations, 0..) |rotation, joint| {
            // the mean of the two frames' own axes, which only then is made a rotation
            var mean_axes: [6]f32 = @splat(0);
            for (start_frames) |start_frame| {
                const frame: usize = start_frame + steps;
                const joint_is_the_hips: bool = joint == 0;
                const of_the_frame: Quat = if (joint_is_the_hips)
                    prepared.motion.hips_rotations[frame]
                else
                    walk.take.local_rotations[walk.take.at(frame, joint)];
                for (&mean_axes, twoAxis(of_the_frame)) |*number, axis_number| {
                    number.* += 0.5 * axis_number;
                }
            }
            shortest_axis = @min(shortest_axis, length3(vec(mean_axes[0], mean_axes[1], mean_axes[2])));
            largest_gap = @max(largest_gap, angleBetween(rotation, fromTwoAxis(mean_axes)));
        }
    }
    report.print("two moments of the walk, half and half: a joint {e} rad from their mean at most\n", .{largest_gap});
    // two moments far enough apart for a mean axis to be well short of a unit one
    try expect(shortest_axis < 0.9);
    try expect(largest_gap < 1.0e-5);
}

test "a cursor that comes to its last frame stands still there, its pose and its anchor (F27)" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testWalkDatabase(gpa, test_page_preparation);
    defer database.deinit(gpa);
    const prepared: PreparedTake = database.takes.items[0];
    var walk: RoledTake = try testRoledTakeOf(gpa, assets.walk_bvh.bytes(), 100);
    defer walk.deinit(gpa);
    var poses: TakePoses = try posesOfTake(gpa, walk.take);
    defer poses.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var controller: Controller = try testPlayer(gpa, &database);
    defer controller.deinit(gpa);
    // where the walker moves off, turning: played on for the second and a half below, it would turn right round
    const last_frame: usize = 500;
    try expect(length3(prepared.motion.velocities[last_frame]) > 0.5);
    try expect(@abs(prepared.motion.yaw_rates[last_frame]) > 3);
    controller.startAt(&database, 0, last_frame - 5);
    controller.cursors[0].last_frame = last_frame;
    var gaps: TestPlaybackGaps = .{};
    for (last_frame - 4..last_frame) |frame| {
        controller.step(&database, &heap, .{}, prepared.frame_seconds);
        gaps.note(controller, prepared, poses, frame);
    }
    // one frame is left to it, and the steps from here are half as long again: the first goes as far as that frame is
    // long, the others nowhere
    for (0..60) |_| {
        controller.step(&database, &heap, .{}, 1.5 * prepared.frame_seconds);
        gaps.note(controller, prepared, poses, last_frame);
    }
    report.print("stood still at its last frame: joints {e} m, anchor {e} m, yaw {e} rad at most\n", .{
        gaps.joint,
        gaps.anchor,
        gaps.yaw,
    });
    try expect(gaps.joint < 1.0e-5);
    try expect(gaps.anchor < 1.0e-5);
    try expect(gaps.yaw < 1.0e-5);
    // its feet too: a toe that is held behind is not drawn after its place by a motion that does not go on
    const behind: Vec = vec(0.1, 0, 0.05);
    var held_at: [2]Vec = undefined;
    for (&controller.virtual_toes, &held_at) |*toe, *place| {
        toe.position = toe.free_position + behind;
        place.* = toe.position;
    }
    for (0..30) |_| {
        controller.step(&database, &heap, .{}, prepared.frame_seconds);
    }
    for (controller.virtual_toes, held_at, controller.toe_velocities) |toe, place, velocity| {
        try expect(length3(overTheFloor(toe.position - place)) < 1.0e-6);
        try expectEqual(@as(f32, 0), length3(velocity));
    }
}

test "the query a controller gathers playing the walk back is the walk's own row: its toes, head and past (M-G1)" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testExactWalkDatabase(gpa);
    defer database.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var controller: Controller = try .init(gpa, &database, .{ .mode = .playback, .blend = .{ .mode = .basic } });
    defer controller.deinit(gpa);
    const prepared: PreparedTake = database.takes.items[0];
    const start_frame: usize = 300;
    controller.startAt(&database, 0, start_frame);
    for (1..61) |steps| {
        controller.step(&database, &heap, .{}, prepared.frame_seconds);
        // the past position needs a tenth of a second of history
        const has_its_past: bool = steps >= 6;
        if (!has_its_past) {
            continue;
        }
        const gathered: FeatureInputs = controller.queryInputs(&database, .{});
        const expected: FeatureInputs = featureInputsOfFrame(prepared, database.features, start_frame + steps);
        for (gathered.toe_positions, expected.toe_positions) |gathered_toe, expected_toe| {
            try expect(length3(gathered_toe - expected_toe) < 1.0e-4);
        }
        for (gathered.toe_velocities, expected.toe_velocities) |gathered_toe, expected_toe| {
            try expect(length3(gathered_toe - expected_toe) < 1.0e-4);
        }
        try expect(length3(gathered.head_position - expected.head_position) < 1.0e-4);
        try expect(length3(gathered.past_anchor_position - expected.past_anchor_position) < 1.0e-4);
    }
}

test "the controller's cursors share their weight: the shares of those playing sum to 1 at each step of a random tour" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testWalkAndAimingDatabase(gpa);
    defer database.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var controller: Controller = try .init(gpa, &database, .{ .mode = .random_switch, .switch_seconds = 0.1 });
    defer controller.deinit(gpa);
    var most_playing: usize = 0;
    for (0..600) |_| {
        controller.step(&database, &heap, .{}, 1.0 / 60.0);
        var shares: f32 = 0;
        var fast_shares: f32 = 0;
        var playing: usize = 0;
        for (controller.cursors) |cursor| {
            if (cursor.active) {
                shares += cursor.normalised_weight;
                fast_shares += cursor.fast_normalised_weight;
                playing += 1;
            }
        }
        try expect(@abs(shares - 1) < 1.0e-5);
        try expect(@abs(fast_shares - 1) < 1.0e-5);
        most_playing = @max(most_playing, playing);
    }
    // a switch every 0.1 s, each blend 0.16 s long: the blends overlapped, and the weight was shared
    try expect(most_playing >= 3);
}

/// The stick at `seconds` into a scripted course (M-G2's kind): ahead, then to the right, a stop, then back and to the
/// left while aiming to the right.
fn testCourseInput(seconds: f32) ControlInput {
    if (seconds < 2) {
        return .{ .velocity = vec(0, 0, 1.2) };
    }
    if (seconds < 4) {
        return .{ .velocity = vec(1.2, 0, 0) };
    }
    if (seconds < 5) {
        return .{};
    }
    return .{ .velocity = vec(-0.8, 0, 0.8), .aim_direction = vec(1, 0, 0) };
}

test "a scripted course played twice is played the same to the bit - searching as it goes, and moving" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testWalkAndAimingDatabase(gpa);
    defer database.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var first: Controller = try .init(gpa, &database, .{});
    defer first.deinit(gpa);
    var second: Controller = try .init(gpa, &database, .{});
    defer second.deinit(gpa);
    const dt: f32 = 1.0 / 60.0;
    for (0..420) |step_index| {
        const input: ControlInput = testCourseInput(_f32(step_index) * dt);
        first.step(&database, &heap, input, dt);
        second.step(&database, &heap, input, dt);
        try expect(testSameBits(Vec, first.global_positions, second.global_positions));
        try expect(testSameBits(Quat, first.global_rotations, second.global_rotations));
    }
    try expect(first.search_count > 20);
    try expect(length3(first.anchor_position) > 1);
}

/// The walk in the first search table, the aiming cut in the second, and the run in none, prepared as the page prepares
/// them.
fn testTablesDatabase(gpa: Allocator) !Database {
    var new_takes: [3]NewTake = undefined;
    var made: usize = 0;
    var are_the_databases: bool = false;
    defer {
        if (!are_the_databases) {
            for (new_takes[0..made]) |*new_take| {
                new_take.prepared.deinit(gpa);
            }
        }
    }
    const sources = [_][]const u8{ assets.walk_bvh.bytes(), assets.aiming_cut_bvh.bytes(), assets.run_bvh.bytes() };
    const tables = [_]?usize{ 0, 1, null };
    for (&new_takes, sources, tables) |*new_take, bytes, table| {
        var roled: RoledTake = try testRoledTakeOf(gpa, bytes, 100);
        defer roled.deinit(gpa);
        const prepared: PreparedTake = try prepareTake(gpa, roled.take, roled.roles, test_page_preparation);
        new_take.* = .{ .prepared = prepared, .table = table };
        made += 1;
    }
    var database: Database = .{ .features = .{} };
    errdefer database.deinit(gpa);
    try database.addTakes(gpa, &new_takes);
    are_the_databases = true;
    return database;
}

test "a character asked for another search table is sent into it in that very step, and plays on if it is empty (4.5)" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testTablesDatabase(gpa);
    defer database.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var controller: Controller = try .init(gpa, &database, .{});
    defer controller.deinit(gpa);
    const dt: f32 = 1.0 / 60.0;
    var input: ControlInput = .{ .velocity = vec(0, 0, 1) };
    for (0..200) |_| {
        controller.step(&database, &heap, input, dt);
        try expectEqual(@as(usize, 0), controller.cursors[controller.leading_cursor].take);
    }
    // just after a search, when none is due for a fifth of a second
    while (controller.search_timer_seconds < 0.2) {
        controller.step(&database, &heap, input, dt);
    }
    // the aiming cut, the walk again, and a table that holds nothing
    const tables = [_]usize{ 1, 0, 3 };
    const takes_found = [_]?u32{ 1, 0, null };
    for (tables, takes_found) |table, take| {
        const searches_before: u32 = controller.search_count;
        input.table = table;
        controller.step(&database, &heap, input, dt);
        try expectEqual(searches_before + 1, controller.search_count);
        if (take) |expected_take| {
            try expectEqual(expected_take, controller.last_search.?.take_frame.take);
            try expectEqual(@as(usize, expected_take), controller.cursors[controller.leading_cursor].take);
            // the query made comparable by that table's scales
            var comparable: [max_row_width]f32 = undefined;
            const width: usize = database.tables[table].width;
            const normalisation: FeatureNormalisation = database.tables[table].normalisation;
            normalisation.normaliseRow(database.features, controller.query[0..width], comparable[0..width]);
            try expect(testSameBits(f32, comparable[0..width], controller.normalised_query[0..width]));
        } else {
            // it plays on what it played, and is not searched for again before its time
            try expect(controller.last_search == null);
            try expectEqual(@as(usize, 0), controller.cursors[controller.leading_cursor].take);
        }
        controller.step(&database, &heap, input, dt);
        try expectEqual(searches_before + 1, controller.search_count);
    }
}

test "a stretch is played as it was captured, no search in it, and the search takes over from its speed (4.6)" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testTablesDatabase(gpa);
    defer database.deinit(gpa);
    var run: RoledTake = try testRoledTakeOf(gpa, assets.run_bvh.bytes(), 100);
    defer run.deinit(gpa);
    var poses: TakePoses = try posesOfTake(gpa, run.take);
    defer poses.deinit(gpa);
    const prepared: PreparedTake = database.takes.items[2];
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var controller: Controller = try .init(gpa, &database, .{});
    defer controller.deinit(gpa);
    const dt: f32 = prepared.frame_seconds;
    for (0..120) |_| {
        controller.step(&database, &heap, .{ .velocity = vec(1, 0, 0) }, dt);
    }
    try expectEqual(@as(?StretchProgress, null), controller.stretchProgress(&database));
    // of a take in no search table, while the stick asks to stand and to face the other way
    const stretch: Stretch = .{ .take = 2, .first_frame = 480, .last_frame = 630, .blend_seconds = 0.25 };
    const input: ControlInput = .{ .aim_direction = vec(0, 0, -1) };
    controller.playStretch(&database, stretch);
    const searches_before: u32 = controller.search_count;
    var largest_turn: f32 = 0;
    var largest_root_gap: f32 = 0;
    for (stretch.first_frame + 1..stretch.last_frame + 1) |frame| {
        controller.step(&database, &heap, input, dt);
        const progress: StretchProgress = controller.stretchProgress(&database) orelse return error.EndedEarly;
        try expectApproxEqAbs(_f64(frame), progress.frame, 1.0e-3);
        try expectApproxEqAbs(_f32(stretch.last_frame - frame) * dt, progress.seconds_left, 1.0e-4);
        const has_come_in: bool = frame > stretch.first_frame + 90;
        if (!has_come_in) {
            continue;
        }
        // every joint's turn - the bones are the character's, the first take's, 0.2 mm off this file's - and the root
        for (controller.local_rotations[1..], 1..) |rotation, joint| {
            const captured: Quat = run.take.local_rotations[run.take.at(frame, joint)];
            largest_turn = @max(largest_turn, angleBetween(rotation, captured));
        }
        const root_from_anchor: Vec = poses.global_positions[poses.at(frame, 0)] - prepared.anchor.positions[frame];
        const captured_root: Vec = rotateAboutYUp(root_from_anchor, -prepared.anchor.yaws[frame]);
        largest_root_gap = @max(largest_root_gap, length3(controller.local_positions[0] - captured_root));
    }
    try expectEqual(searches_before, controller.search_count);
    report.print("a stretch of the run, blended in: a joint {e} rad from the capture's, the root {e} m at most\n", .{
        largest_turn,
        largest_root_gap,
    });
    try expect(largest_turn < 1.0e-5);
    try expect(largest_root_gap < 1.0e-5);
    // the last frame has been shown: the next step searches, the character at the run's speed, whatever was asked
    const stood: Vec = controller.anchor_position;
    controller.step(&database, &heap, input, dt);
    try expectEqual(@as(?StretchProgress, null), controller.stretchProgress(&database));
    try expectEqual(searches_before + 1, controller.search_count);
    const velocity: Vec = (controller.anchor_position - stood) / splat(dt);
    try expect(length3(velocity) > 1);
    try expect(length3(controller.control_velocity - velocity) < 0.1);
    // and from there the stick is chased again
    controller.step(&database, &heap, input, dt);
    const slowed_by: f32 = length3(controller.control_velocity) - length3(velocity);
    try expect(slowed_by < -0.5 * controller.settings.max_acceleration * dt);
}

test "a stretch held at its last frame stays there, still, until another is played or it is ended (4.6)" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testTablesDatabase(gpa);
    defer database.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var controller: Controller = try .init(gpa, &database, .{});
    defer controller.deinit(gpa);
    const positions_before: []Vec = try gpa.dupe(Vec, controller.global_positions);
    defer gpa.free(positions_before);
    const dt: f32 = database.takes.items[2].frame_seconds;
    // before any step: with nothing to blend from it is there at once
    const held: Stretch = .{ .take = 2, .first_frame = 400, .last_frame = 430, .at_the_end = .hold };
    controller.playStretch(&database, held);
    controller.step(&database, &heap, .{}, dt);
    try expectEqual(@as(f32, 1), controller.cursors[controller.leading_cursor].normalised_weight);
    for (0..90) |_| {
        controller.step(&database, &heap, .{ .velocity = vec(2, 0, 0) }, dt);
    }
    @memcpy(positions_before, controller.global_positions);
    for (0..300) |_| {
        controller.step(&database, &heap, .{ .velocity = vec(2, 0, 0) }, dt);
    }
    for (controller.global_positions, positions_before) |now, before| {
        try expect(length3(now - before) < 1.0e-5);
    }
    const waiting: StretchProgress = controller.stretchProgress(&database) orelse return error.NotHeld;
    try expectEqual(@as(f64, 430), waiting.frame);
    try expectEqual(@as(f32, 0), waiting.seconds_left);
    try expectEqual(@as(u32, 0), controller.search_count);
    // another takes its place, and is left half way: the search takes over at the next step
    controller.playStretch(&database, .{ .take = 2, .first_frame = 430, .last_frame = 600 });
    for (0..60) |_| {
        controller.step(&database, &heap, .{}, dt);
    }
    try expectApproxEqAbs(@as(f64, 490), controller.stretchProgress(&database).?.frame, 1.0e-3);
    try expectEqual(@as(u32, 0), controller.search_count);
    controller.endStretch();
    try expectEqual(@as(?StretchProgress, null), controller.stretchProgress(&database));
    controller.step(&database, &heap, .{}, dt);
    try expectEqual(@as(u32, 1), controller.search_count);
    // with none playing there is nothing to end: no search is hastened
    const timer_before: f32 = controller.search_timer_seconds;
    controller.endStretch();
    try expectEqual(timer_before, controller.search_timer_seconds);
    // and put elsewhere while one is held, the character is out of it
    controller.playStretch(&database, held);
    controller.step(&database, &heap, .{}, dt);
    controller.startAt(&database, 0, 100);
    try expectEqual(@as(?StretchProgress, null), controller.stretchProgress(&database));
}

test "a stretch played before anything else is the capture's from its first step, legs and all (4.6)" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testTablesDatabase(gpa);
    defer database.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    const run: PreparedTake = database.takes.items[2];
    // begun all over a second and a half of the run: on bent legs, and on straight ones, whose knee the leg IK moves
    for (0..12) |start_index| {
        const first_frame: usize = 400 + 8 * start_index;
        var controller: Controller = try .init(gpa, &database, .{});
        defer controller.deinit(gpa);
        controller.playStretch(&database, .{ .take = 2, .first_frame = first_frame, .last_frame = first_frame + 60 });
        controller.step(&database, &heap, .{}, run.frame_seconds);
        const captured: RowPlace = .of(run, .{ .first_frame = first_frame + 1 }, 0);
        for (controller.local_rotations, 0..) |rotation, joint| {
            var axes: [6]f32 = undefined;
            for (&axes, 6 * joint..) |*number, column| {
                number.* = captured.number(column);
            }
            try expect(angleBetween(rotation, fromTwoAxis(axes)) < 1.0e-4);
        }
    }
}

test "as a stretch begins the toes that were held are let go, and brought to the capture's without a jump (4.6)" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testTablesDatabase(gpa);
    defer database.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    const legs: [2]LegJoints = database.takes.items[0].roles.legs;
    const skeleton: character_flow.Skeleton = database.takes.items[0].skeleton;
    const posed_positions: []Vec = try gpa.alloc(Vec, skeleton.jointCount());
    defer gpa.free(posed_positions);
    const posed_rotations: []Quat = try gpa.alloc(Quat, skeleton.jointCount());
    defer gpa.free(posed_rotations);
    const dt: f32 = 1.0 / 60.0;
    var fastest_toe: f32 = 0;
    var fastest_turn: f32 = 0;
    // at moments of the walk when its toes are up to 0.18, 0.16 and 0.23 m behind
    for ([_]usize{ 90, 120, 140 }) |walked_for| {
        var controller: Controller = try .init(gpa, &database, .{});
        defer controller.deinit(gpa);
        for (0..walked_for) |_| {
            controller.step(&database, &heap, .{ .velocity = vec(1, 0, 0) }, dt);
        }
        controller.playStretch(&database, .{ .take = 2, .first_frame = 480, .last_frame = 630, .blend_seconds = 0.25 });
        for (0..30) |_| {
            var toes_before: [2]Vec = undefined;
            var turns_before: [2][3]Quat = undefined;
            for (legs, &toes_before, &turns_before) |leg, *toe_before, *turn_before| {
                toe_before.* = controller.global_positions[leg.toe];
                turn_before.* = .{
                    controller.local_rotations[leg.thigh],
                    controller.local_rotations[leg.shin],
                    controller.local_rotations[leg.foot],
                };
            }
            controller.step(&database, &heap, .{}, dt);
            for (legs, toes_before, turns_before) |leg, toe_before, turn_before| {
                const moved: f32 = length3(controller.global_positions[leg.toe] - toe_before);
                fastest_toe = @max(fastest_toe, moved / dt);
                for ([_]usize{ leg.thigh, leg.shin, leg.foot }, turn_before) |joint, before| {
                    fastest_turn = @max(fastest_turn, angleBetween(controller.local_rotations[joint], before) / dt);
                }
            }
            // each joint where the turns shown have it, while the legs go from one way to the other
            character_flow.forwardKinematics(
                skeleton.parents,
                controller.local_positions,
                controller.local_rotations,
                posed_positions,
                posed_rotations,
            );
            for (posed_positions, controller.global_positions) |posed, shown| {
                const in_the_world: Vec = controller.anchor_position + rotateAboutYUp(posed, controller.anchor_yaw);
                try expect(length3(in_the_world - shown) < 1.0e-5);
            }
        }
        // half a second later they are where the capture has them
        for (controller.virtual_toes) |toe| {
            try expect(length3(toe.free_position - toe.position) < 1.0e-6);
        }
    }
    // put there at once a toe went at 13.8 m/s, a leg's joint turned at 20.9 rad/s
    report.print("a stretch begun in a walk: a toe at {d:.2} m/s, a leg's joint at {d:.1} rad/s at most\n", .{
        fastest_toe,
        fastest_turn,
    });
    try expect(fastest_toe < 2.5);
    try expect(fastest_turn < 5);
}

test "a stretch comes in over its own time, and what is found after it over the settings' again (4.6)" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testTablesDatabase(gpa);
    defer database.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    const dt: f32 = 1.0 / 60.0;
    const blend_times = [_]f32{ 0.2, 0.4 };
    var weights: [blend_times.len][2][24]f32 = undefined;
    for (blend_times, &weights) |blend_seconds, *of_each_step| {
        var controller: Controller = try .init(gpa, &database, .{});
        defer controller.deinit(gpa);
        for (0..60) |_| {
            controller.step(&database, &heap, .{}, dt);
        }
        controller.playStretch(&database, .{
            .take = 2,
            .first_frame = 300,
            .last_frame = 330,
            .blend_seconds = blend_seconds,
        });
        for (0..24) |step_index| {
            controller.step(&database, &heap, .{}, dt);
            const cursor: Cursor = controller.cursors[controller.leading_cursor];
            of_each_step[0][step_index] = cursor.weight.value;
            of_each_step[1][step_index] = cursor.fast_weight.value;
        }
        // its last six frames, and the step that searches
        for (0..7) |_| {
            controller.step(&database, &heap, .{}, dt);
        }
        try expect(controller.playing_stretch == null);
        // what the search has found comes in over the settings' time again
        for (1..10) |_| {
            controller.step(&database, &heap, .{}, dt);
        }
        var as_set: DoubleSpring(f32) = .atRest(0);
        for (0..10) |_| {
            as_set.step(1, controller.settings.blend.blend_seconds, dt);
        }
        try expectApproxEqAbs(as_set.value, controller.cursors[controller.leading_cursor].weight.value, 1.0e-4);
    }
    // twice as many steps of the slower one: the closed form of a chain of springs, on the same place of its curve
    for (0..2) |kind| {
        for (0..12) |step_index| {
            const quick: f32 = weights[0][kind][step_index];
            const slow: f32 = weights[1][kind][2 * step_index + 1];
            try expectApproxEqAbs(quick, slow, 0.06);
        }
        try expect(weights[0][kind][5] - weights[1][kind][5] > 0.2);
    }
}

/// A BODY MADE FROM TWO FRAMES OF A TAKE (4.8), turned about the vertical and moved as if somebody else had it; its
/// numbers may then be changed, before `body` is asked.
const TestBody = struct {
    joint_count: usize,
    now: [max_joints]Quat = undefined,
    before: [max_joints]Quat = undefined,
    root_now: Vec,
    root_before: Vec,
    seconds_between: f32,
    past: ?BodyRoot = null,

    const max_joints: usize = 64;

    fn ofTake(
        take: character_flow.Take,
        frame: usize,
        yaw: f32,
        offset: Vec,
    ) TestBody {
        const joint_count: usize = take.skeleton.jointCount();
        const now_first: usize = take.at(frame, 0);
        const before_first: usize = take.at(frame - 1, 0);
        var made: TestBody = .{
            .joint_count = joint_count,
            .root_now = offset + rotateAboutYUp(take.local_positions[now_first], yaw),
            .root_before = offset + rotateAboutYUp(take.local_positions[before_first], yaw),
            .seconds_between = take.frame_seconds,
        };
        @memcpy(made.now[0..joint_count], take.local_rotations[now_first..][0..joint_count]);
        @memcpy(made.before[0..joint_count], take.local_rotations[before_first..][0..joint_count]);
        made.now[0] = qmul(quatFromYawYUp(yaw), made.now[0]);
        made.before[0] = qmul(quatFromYawYUp(yaw), made.before[0]);
        return made;
    }

    fn body(made: *const TestBody) Body {
        return .{
            .now = .{ .root_position = made.root_now, .local_rotations = made.now[0..made.joint_count] },
            .before = .{ .root_position = made.root_before, .local_rotations = made.before[0..made.joint_count] },
            .seconds_between = made.seconds_between,
            .past = made.past,
        };
    }

    /// The body a moment later, if it goes on as it moved.
    fn next(made: *const TestBody) TestBody {
        const root_next: Pose = made.body().rootNext();
        var later: TestBody = made.*;
        later.before = made.now;
        later.root_before = made.root_now;
        later.root_now = root_next.pos;
        for (0..made.joint_count) |joint| {
            later.now[joint] = made.body().rotationNext(joint);
        }
        return later;
    }
};

/// THE TAKES THAT BODIES ARE MADE FROM AND PUT ON (4.8), and the database of them prepared as the page prepares its
/// own: the walk and the run, which are searched, and somebody who falls, lies and gets up, who is only played.
const TestBodyTakes = struct {
    database: Database,
    heap: SearchHeap,
    takes: [3]character_flow.Take,

    const walk: usize = 0;
    const run: usize = 1;
    const fall: usize = 2;

    fn init(gpa: Allocator) !TestBodyTakes {
        var takes: [3]character_flow.Take = undefined;
        var new_takes: [3]NewTake = undefined;
        var made: usize = 0;
        var are_the_databases: bool = false;
        errdefer {
            for (takes[0..made], new_takes[0..made]) |*take, *new_take| {
                take.deinit(gpa);
                if (!are_the_databases) {
                    new_take.prepared.deinit(gpa);
                }
            }
        }
        const sources = [_][]const u8{
            assets.walk_bvh.bytes(),
            assets.run_bvh.bytes(),
            assets.fall_and_get_up.bytes(),
        };
        const tables = [_]?usize{ 0, 0, null };
        for (&takes, &new_takes, sources, tables) |*take, *new_take, bytes, table| {
            var reading: DropReading = try readDrop(gpa, bytes, .{
                .units = .centimetres,
                .preparation = test_page_preparation,
            });
            const is_a_character: bool = reading == .character;
            if (!is_a_character) {
                reading.deinit(gpa);
                return error.NotACharacter;
            }
            take.* = reading.character.roled.take;
            new_take.* = .{ .prepared = reading.character.prepared, .table = table };
            made += 1;
        }
        var database: Database = .{ .features = .{} };
        errdefer database.deinit(gpa);
        try database.addTakes(gpa, &new_takes);
        are_the_databases = true;
        const heap: SearchHeap = try database.makeSearchHeap(gpa);
        return .{ .database = database, .heap = heap, .takes = takes };
    }

    fn deinit(bodies: *TestBodyTakes, gpa: Allocator) void {
        bodies.heap.deinit(gpa);
        bodies.database.deinit(gpa);
        for (&bodies.takes) |*take| {
            take.deinit(gpa);
        }
        bodies.* = undefined;
    }
};

/// A BODY, AND WHAT THE CHARACTER PUT ON IT PLAYS (4.8): the frame the body is made from, and the start.
const TestBodyStart = struct {
    name: []const u8,
    body: TakeFrame,
    start: BodyStart,
    closing_seconds: f32,
};

const test_body_starts = [_]TestBodyStart{
    .{
        .name = "walking, on its own frame",
        .body = .{ .take = TestBodyTakes.walk, .frame = 661 },
        .start = .{ .frame = .{ .take = TestBodyTakes.walk, .frame = 661 } },
        .closing_seconds = 0.1,
    },
    .{
        .name = "walking, put into the run",
        .body = .{ .take = TestBodyTakes.walk, .frame = 661 },
        .start = .{ .frame = .{ .take = TestBodyTakes.run, .frame = 641 } },
        .closing_seconds = 0.6,
    },
    .{
        .name = "running, put into the walk",
        .body = .{ .take = TestBodyTakes.run, .frame = 661 },
        .start = .{ .frame = .{ .take = TestBodyTakes.walk, .frame = 201 } },
        .closing_seconds = 0.5,
    },
    .{
        .name = "just begun to lie down, and on",
        .body = .{ .take = TestBodyTakes.fall, .frame = 61 },
        .start = .{ .stretch = .{
            .take = TestBodyTakes.fall,
            .first_frame = 70,
            .last_frame = 200,
            .at_the_end = .hold,
        } },
        .closing_seconds = 0.3,
    },
    .{
        .name = "lying, and getting up",
        .body = .{ .take = TestBodyTakes.fall, .frame = 401 },
        .start = .{ .stretch = .{ .take = TestBodyTakes.fall, .first_frame = 610, .last_frame = 860 } },
        .closing_seconds = 0.6,
    },
    .{
        .name = "falling, made to walk",
        .body = .{ .take = TestBodyTakes.fall, .frame = 131 },
        .start = .{ .frame = .{ .take = TestBodyTakes.walk, .frame = 301 } },
        .closing_seconds = 1,
    },
    .{
        .name = "lying, made to run",
        .body = .{ .take = TestBodyTakes.fall, .frame = 461 },
        .start = .{ .frame = .{ .take = TestBodyTakes.run, .frame = 1061 } },
        .closing_seconds = 1,
    },
};

/// The frame that `start` begins at.
fn startedFrom(start: BodyStart) TakeFrame {
    return switch (start) {
        .frame => |take_frame| take_frame,
        .stretch => |stretch| .{ .take = @intCast(stretch.take), .frame = @intCast(stretch.first_frame) },
    };
}

test "a character put on a body is that body, and goes on as it moved (4.8)" {
    const gpa: Allocator = testing_allocator;
    var bodies: TestBodyTakes = try .init(gpa);
    defer bodies.deinit(gpa);
    const database: *const Database = &bodies.database;
    const skeleton: character_flow.Skeleton = database.takes.items[0].skeleton;
    var controller: Controller = try .init(gpa, database, .{});
    defer controller.deinit(gpa);
    for (test_body_starts) |case| {
        const test_body: TestBody = .ofTake(bodies.takes[case.body.take], case.body.frame, 2.1, vec(3, 0, -5));
        const next_body: TestBody = test_body.next();
        controller.startFromBody(database, test_body.body(), case.start, case.closing_seconds);
        var apart: f32 = 0;
        var turned_apart: f32 = 0;
        for (controller.global_positions, controller.global_rotations, 0..) |position, rotation, joint| {
            const place: Pose = test_body.body().now.jointPlace(skeleton, joint);
            apart = @max(apart, length3(position - place.pos));
            turned_apart = @max(turned_apart, length3(turnBetween(rotation, place.rot)));
        }
        controller.step(database, &bodies.heap, .{}, test_body.seconds_between);
        var next_apart: f32 = 0;
        var next_turned_apart: f32 = 0;
        var furthest: f32 = 0;
        var most_turned: f32 = 0;
        for (controller.global_positions, controller.global_rotations, 0..) |position, rotation, joint| {
            const place: Pose = test_body.body().now.jointPlace(skeleton, joint);
            const next_place: Pose = next_body.body().now.jointPlace(skeleton, joint);
            next_apart = @max(next_apart, length3(position - next_place.pos));
            next_turned_apart = @max(next_turned_apart, length3(turnBetween(rotation, next_place.rot)));
            furthest = @max(furthest, length3(position - place.pos));
            most_turned = @max(most_turned, length3(turnBetween(rotation, place.rot)));
        }
        report.print("{s}: from the body {e:.1} m, {e:.1} rad; a step later, from where it was going {d:.4} m, " ++
            "{d:.4} rad, the furthest joint {d:.3} m on, turned at {d:.1} rad/s at most\n", .{
            case.name,
            apart,
            turned_apart,
            next_apart,
            next_turned_apart,
            furthest,
            most_turned / test_body.seconds_between,
        });
        try expect(apart < 1.0e-5);
        try expect(turned_apart < 1.0e-5);
        // about where the body was going, and no joint has leapt
        try expect(next_apart < 0.005);
        try expect(next_turned_apart < 0.014);
        try expect(furthest < 0.08);
    }
}

test "a joint of a body half a turn away from the frame's goes on the way it was going round (4.8)" {
    const gpa: Allocator = testing_allocator;
    var bodies: TestBodyTakes = try .init(gpa);
    defer bodies.deinit(gpa);
    const database: *const Database = &bodies.database;
    var controller: Controller = try .init(gpa, database, .{});
    defer controller.deinit(gpa);
    const own: TakeFrame = .{ .take = TestBodyTakes.walk, .frame = 900 };
    const wrist: usize = 14;
    const dt: f32 = 1.0 / 60.0;
    // a hair short of half a turn, and a hair past it a step later: the shorter way round is then the other one
    for ([_]f32{ 1, -1 }) |way_round| {
        var test_body: TestBody = .ofTake(bodies.takes[own.take], own.frame, 0, splat(0));
        const as_captured: Quat = test_body.now[wrist];
        const turning_at: f32 = 2;
        const about: Vec = vec(way_round, 0, 0);
        test_body.now[wrist] = turnedBy(about * splat(pi - 0.01), as_captured);
        test_body.before[wrist] = turnedBy(about * splat(pi - 0.01 - turning_at * dt), as_captured);
        const next_body: TestBody = test_body.next();
        controller.startFromBody(database, test_body.body(), .{ .frame = own }, 1);
        controller.step(database, &bodies.heap, .{}, dt);
        const from_where_it_was_going: Vec = turnBetween(controller.local_rotations[wrist], next_body.now[wrist]);
        try expect(length3(from_where_it_was_going) < 0.005);
        // and by the end it has unwound
        controller.search_timer_seconds = floatMax(f32);
        for (1..60) |_| {
            controller.step(database, &bodies.heap, .{}, dt);
        }
        const row: RowPlace = .of(database.takes.items[own.take], .{ .first_frame = own.frame + 60 }, 0);
        const from_the_captures: Vec = turnBetween(controller.local_rotations[wrist], fromTwoAxis(row.axes(wrist)));
        try expect(length3(from_the_captures) < 1.0e-4);
    }
}

test "a gap closes from the speed it opened with, without a jolt, and is nothing at its time (4.8)" {
    var no_joints: [0]Gap = .{};
    const step: f32 = 1.0e-3;
    // shorter than the body's speeds may last, and longer
    for ([_]f32{ 0.1, 0.8 }) |closing_seconds| {
        var closing: ClosingGap = .{ .joints = &no_joints, .closing_seconds = closing_seconds };
        const speed_seconds: f32 = @min(closing_seconds, 0.2);
        const wide: Gap = .{ .width = vec(0.5, 0, 0) };
        const opening: Gap = .{ .rate = vec(0, 2, 0) };
        var width_before: f32 = 0.5;
        var fastest: f32 = 0;
        var furthest: f32 = 0;
        var speed_before: [2]f32 = .{ 0, 2 };
        var hardest_at_first: f32 = 0;
        const step_count: usize = @round(closing_seconds / step);
        for (1..step_count) |step_index| {
            const opened_before: f32 = closing.left(opening)[1];
            closing.seconds = _f32(step_index) * step;
            try expect(closing.isOpen());
            const width: f32 = closing.left(wide)[0];
            const opened: f32 = closing.left(opening)[1];
            // it only closes
            try expect(width <= width_before + 1.0e-6);
            const speeds = [2]f32{ (width_before - width) / step, (opened - opened_before) / step };
            const is_early: bool = step_index <= 3;
            if (is_early) {
                for (speeds, speed_before) |speed, before| {
                    hardest_at_first = @max(hardest_at_first, @abs(speed - before));
                }
            }
            speed_before = speeds;
            fastest = @max(fastest, speeds[0]);
            furthest = @max(furthest, opened);
            width_before = width;
        }
        // the smoothest way from rest to rest is 15/8 as fast as the steady one half way; of the way t (1 - S(t)) the
        // furthest is 0.2729, at t = 0.4006
        try expectApproxEqAbs(@as(f32, 1.875) * 0.5 / closing_seconds, fastest, 0.01 / closing_seconds);
        try expectApproxEqAbs(0.2729 * 2 * speed_seconds, furthest, 1.0e-3);
        try expect(hardest_at_first < 0.1);
        closing.seconds = closing_seconds;
        try expect(!closing.isOpen());
        try expectEqual(@as(Vec, splat(0)), closing.left(.{ .width = splat(1), .rate = splat(1) }));
        try expectEqual(@as(f32, 0), closing.speedShare());
    }
}

test "within its time the gap to a body is gone: he plays the capture, or walks on, as if always there (4.8)" {
    const gpa: Allocator = testing_allocator;
    var bodies: TestBodyTakes = try .init(gpa);
    defer bodies.deinit(gpa);
    const database: *const Database = &bodies.database;
    const legs: [2]LegJoints = database.takes.items[0].roles.legs;
    const root_column: usize = 6 * database.takes.items[0].skeleton.jointCount() + segment_root_position_column;
    var controller: Controller = try .init(gpa, database, .{});
    defer controller.deinit(gpa);
    const dt: f32 = 1.0 / 60.0;
    for (test_body_starts) |case| {
        const test_body: TestBody = .ofTake(bodies.takes[case.body.take], case.body.frame, -1.3, vec(-2, 0, 1));
        controller.startFromBody(database, test_body.body(), case.start, case.closing_seconds);
        // nothing found meanwhile, so that what is played is known
        controller.search_timer_seconds = floatMax(f32);
        controller.early_search_cooldown_seconds = floatMax(f32);
        const steps_to_close: usize = @ceil(case.closing_seconds / dt - 1.0e-3);
        var half_way: f32 = 0;
        try expectEqual(@as(f32, 0), controller.gapClosedShare());
        for (1..steps_to_close + 1) |step_number| {
            const closed_before: f32 = controller.gapClosedShare();
            controller.step(database, &bodies.heap, .{}, dt);
            try expect(controller.gapClosedShare() > closed_before);
            const cursor: Cursor = controller.cursors[controller.leading_cursor];
            const row: RowPlace = .of(database.takes.items[cursor.take], cursor, cursor.seconds);
            var furthest_turned: f32 = 0;
            for (controller.local_rotations, 0..) |rotation, joint| {
                const is_a_leg: bool = for (legs) |leg| {
                    if (joint == leg.thigh or joint == leg.shin or joint == leg.foot) {
                        break true;
                    }
                } else false;
                // a held toe has its leg reach for it, but in a stretch
                const is_the_captures: bool = !is_a_leg or case.start == .stretch;
                if (is_the_captures) {
                    const turned: f32 = length3(turnBetween(rotation, fromTwoAxis(row.axes(joint))));
                    furthest_turned = @max(furthest_turned, turned);
                }
            }
            const height_apart: f32 = @abs(controller.local_positions[0][1] - row.vector(root_column)[1]);
            const frame_now: f64 = _f64(cursor.first_frame) + cursor.seconds / dt;
            const started_from: TakeFrame = startedFrom(case.start);
            try expectEqual(@as(usize, started_from.take), cursor.take);
            try expectApproxEqAbs(_f64(started_from.frame + step_number), frame_now, 1.0e-3);
            const is_half_way: bool = step_number == steps_to_close / 2;
            if (is_half_way) {
                half_way = furthest_turned;
            }
            const has_closed: bool = step_number == steps_to_close;
            if (has_closed) {
                try expect(furthest_turned < 1.0e-4);
                try expect(height_apart < 1.0e-5);
                try expectEqual(@as(f32, 1), controller.gapClosedShare());
            }
        }
        // half way there a gap is half as wide: it was not closed at once
        const gap: BodyGap = gapToBody(database, test_body.body(), startedFrom(case.start));
        const is_wide: bool = gap.worst_joint_rad > 0.3;
        if (is_wide) {
            try expect(half_way > 0.3 * gap.worst_joint_rad);
        }
    }
}

test "a body put on the very frame that it is at goes where the take goes, and carries nothing of its own (4.8)" {
    const gpa: Allocator = testing_allocator;
    var bodies: TestBodyTakes = try .init(gpa);
    defer bodies.deinit(gpa);
    const database: *const Database = &bodies.database;
    var controller: Controller = try .init(gpa, database, .{});
    defer controller.deinit(gpa);
    const dt: f32 = 1.0 / 60.0;
    const step_count: usize = 30;
    // walking, running, and going down
    const owns = [_]TakeFrame{
        .{ .take = TestBodyTakes.walk, .frame = 260 },
        .{ .take = TestBodyTakes.walk, .frame = 700 },
        .{ .take = TestBodyTakes.run, .frame = 660 },
        .{ .take = TestBodyTakes.fall, .frame = 90 },
    };
    var furthest: f32 = 0;
    var furthest_turned: f32 = 0;
    var furthest_toe: f32 = 0;
    for (owns) |own| {
        const test_body: TestBody = .ofTake(bodies.takes[own.take], own.frame, 0, splat(0));
        controller.startFromBody(database, test_body.body(), .{ .frame = own }, 0.4);
        controller.search_timer_seconds = floatMax(f32);
        controller.early_search_cooldown_seconds = floatMax(f32);
        for (0..step_count) |_| {
            controller.step(database, &bodies.heap, .{}, dt);
        }
        // as the take itself was not turned nor moved, its anchor is where his is
        const anchor: AnchorTrack = database.takes.items[own.take].anchor;
        const from_the_takes: Vec = controller.anchor_position - anchor.positions[own.frame + step_count];
        const turned: f32 = wrapAngleRad(controller.anchor_yaw - anchor.yaws[own.frame + step_count]);
        furthest = @max(furthest, length3(from_the_takes));
        furthest_turned = @max(furthest_turned, @abs(turned));
        // the legs' own gap has closed too: each foot is where its toe is held
        for (database.takes.items[0].roles.legs, controller.virtual_toes) |leg, toe| {
            const toe_off_by: f32 = length3(controller.global_positions[leg.toe] - toe.position);
            furthest_toe = @max(furthest_toe, toe_off_by);
        }
    }
    report.print("put on its own frame: half a second later {d:.4} m and {d:.4} rad from where the take has gone, " ++
        "a toe {e:.1} m from where it is held\n", .{ furthest, furthest_turned, furthest_toe });
    // its speeds are those of the frame before now, and the take's of the frame after: that is all there is to carry
    try expect(furthest < 0.01);
    try expect(furthest_turned < 0.015);
    try expect(furthest_toe < 1.0e-4);
}

test "how far a body is from a frame: the joint that is turned the furthest, and how much higher the root is (4.8)" {
    const gpa: Allocator = testing_allocator;
    var bodies: TestBodyTakes = try .init(gpa);
    defer bodies.deinit(gpa);
    const database: *const Database = &bodies.database;
    // standing, and lying on the floor, where a facing says nothing
    const standing: TakeFrame = .{ .take = TestBodyTakes.walk, .frame = 300 };
    const lying: TakeFrame = .{ .take = TestBodyTakes.fall, .frame = 400 };
    for ([_]TakeFrame{ standing, lying }) |own| {
        const as_it_is: TestBody = .ofTake(bodies.takes[own.take], own.frame, 2.6, vec(4, 0, -1));
        const none: BodyGap = gapToBody(database, as_it_is.body(), own);
        try expect(none.worst_joint_rad < 1.0e-3);
        try expect(none.root_metres < 1.0e-5);
        // one joint turned by 0.4 rad, another by 0.3, the root raised by 7 cm
        var changed: TestBody = as_it_is;
        const elbow: usize = 12;
        changed.now[elbow] = turnedBy(vec(0, 0.4, 0), changed.now[elbow]);
        changed.now[elbow + 1] = turnedBy(vec(0.3, 0, 0), changed.now[elbow + 1]);
        changed.root_now[1] += 0.07;
        const gap: BodyGap = gapToBody(database, changed.body(), own);
        try expectEqual(elbow, gap.worst_joint);
        try expectApproxEqAbs(@as(f32, 0.4), gap.worst_joint_rad, 1.0e-3);
        try expectApproxEqAbs(@as(f32, 0.07), gap.root_metres, 1.0e-5);
        // the root leant over by 0.5 rad, whichever way it is turned; lowered is as far as raised
        changed.now[0] = turnedBy(vec(0.5, 0, 0), changed.now[0]);
        changed.root_now[1] -= 0.14;
        const leant: BodyGap = gapToBody(database, changed.body(), own);
        try expectEqual(@as(usize, 0), leant.worst_joint);
        const stands: bool = own.take == TestBodyTakes.walk;
        if (stands) {
            try expectApproxEqAbs(@as(f32, 0.5), leant.worst_joint_rad, 0.01);
        }
        try expectApproxEqAbs(@as(f32, 0.07), leant.root_metres, 1.0e-5);
    }
}

test "what a body is searched by is what the take's own row says of that frame, whichever way it is turned (4.8)" {
    const gpa: Allocator = testing_allocator;
    var bodies: TestBodyTakes = try .init(gpa);
    defer bodies.deinit(gpa);
    const database: *const Database = &bodies.database;
    var controller: Controller = try .init(gpa, database, .{});
    defer controller.deinit(gpa);
    const past_frames: usize = 6;
    var furthest: f32 = 0;
    var fastest: f32 = 0;
    for ([_]usize{ 600, 660, 720, 840 }) |frame| {
        const take: character_flow.Take = bodies.takes[TestBodyTakes.run];
        const prepared: PreparedTake = database.takes.items[TestBodyTakes.run];
        const yaw: f32 = 0.01 * _f32(frame);
        const offset: Vec = vec(5, 0, 7);
        var test_body: TestBody = .ofTake(take, frame, yaw, offset);
        const past_root: TestBody = .ofTake(take, frame - past_frames, yaw, offset);
        test_body.past = .{ .position = past_root.root_now, .rotation = past_root.now[0] };
        // the stick asks for the velocity that he has, and for no way to face
        const input: ControlInput = .{ .velocity = test_body.body().floorVelocity(), .aim_direction = splat(0) };
        const inputs: FeatureInputs = controller.queryInputsOfBody(database, test_body.body(), input);
        // the take's own, the joints seen from its anchor
        const anchor: AnchorTrack = prepared.anchor;
        var poses: TakePoses = try posesOfTake(gpa, take);
        defer poses.deinit(gpa);
        const own_yaw: f32 = anchor.yaws[frame];
        for (prepared.roles.legs, 0..) |leg, side| {
            const toe: Vec = poses.global_positions[poses.at(frame, leg.toe)];
            const toe_before: Vec = poses.global_positions[poses.at(frame - 1, leg.toe)];
            const place: Vec = rotateAboutYUp(toe - anchor.positions[frame], -own_yaw);
            const velocity: Vec = rotateAboutYUp((toe - toe_before) / splat(take.frame_seconds), -own_yaw);
            furthest = @max(furthest, length3(inputs.toe_positions[side] - place));
            fastest = @max(fastest, length3(inputs.toe_velocities[side] - velocity));
        }
        const head: Vec = poses.global_positions[poses.at(frame, prepared.roles.head)];
        const head_from_anchor: Vec = rotateAboutYUp(head - anchor.positions[frame], -own_yaw);
        furthest = @max(furthest, length3(inputs.head_position - head_from_anchor));
        const way_back: Vec = anchor.positions[frame - past_frames] - anchor.positions[frame];
        const past: Vec = rotateAboutYUp(way_back, -own_yaw);
        furthest = @max(furthest, length3(inputs.past_anchor_position - past));
        // asked for the velocity it has, it goes on at it
        for (inputs.future_velocities, inputs.future_accelerations) |velocity, acceleration| {
            try expectApproxEqAbs(length3(input.velocity), length3(velocity), 1.0e-4);
            try expectEqual(splat(0), acceleration);
        }
        // and faces where his hips do, which is where the anchor faces
        for (inputs.future_aim_directions, inputs.future_aim_rates) |aim, rate| {
            try expect(length3(aim - vec(0, 0, 1)) < 1.0e-3);
            try expectEqual(@as(f32, 0), rate);
        }
    }
    report.print("a running body's query against the take's rows: {d:.4} m, {d:.3} m/s off at most\n", .{
        furthest,
        fastest,
    });
    try expect(furthest < 0.06);
    try expect(fastest < 0.6);
}

test "the way a body came is its past's, in what it is searched by and in the character's own next query (4.8)" {
    const gpa: Allocator = testing_allocator;
    var bodies: TestBodyTakes = try .init(gpa);
    defer bodies.deinit(gpa);
    const database: *const Database = &bodies.database;
    var controller: Controller = try .init(gpa, database, .{});
    defer controller.deinit(gpa);
    const own: TakeFrame = .{ .take = TestBodyTakes.run, .frame = 660 };
    const yaw: f32 = 1.9;
    var test_body: TestBody = .ofTake(bodies.takes[own.take], own.frame, yaw, vec(0, 0, 2));
    const input: ControlInput = .{ .velocity = vec(0, 0, 1) };
    const past_seconds: f32 = database.features.past_seconds;
    // not told, it is on the way that its speed comes from; told, wherever its root was - here 0.3 m to the side of the
    // hips, turned a quarter round, so that the anchor, three centimetres off them, stood on another side of them
    const root_from: Vec = vec(0.3, 0, 0);
    const turned_since: f32 = 0.5 * pi;
    const pasts = [_]?BodyRoot{ null, .{
        .position = test_body.root_now + root_from,
        .rotation = qmul(quatFromYawYUp(-turned_since), test_body.now[0]),
    } };
    for (pasts) |past| {
        test_body.past = past;
        const body: Body = test_body.body();
        const of_the_body: FeatureInputs = controller.queryInputsOfBody(database, body, input);
        controller.startFromBody(database, body, .{ .frame = own }, 0.2);
        const of_the_character: FeatureInputs = controller.queryInputs(database, input);
        const anchor_from_hips: Vec = overTheFloor(controller.anchor_position - test_body.root_now);
        const way_back: Vec = if (past == null)
            body.floorVelocity() * splat(-past_seconds)
        else
            root_from - anchor_from_hips + rotateAboutYUp(anchor_from_hips, -turned_since);
        const seen: Vec = rotateAboutYUp(way_back, -controller.anchor_yaw);
        try expect(length3(of_the_character.past_anchor_position - seen) < 1.0e-3);
        // the body's anchor is not smoothed as the take's is: a few hundredths of a radian and a centimetre or two off
        try expect(length3(of_the_body.past_anchor_position - seen) < 0.02);
        for (of_the_body.toe_positions, of_the_character.toe_positions) |of_body, of_character| {
            try expect(length3(of_body - of_character) < 0.03);
        }
        try expect(length3(of_the_body.head_position - of_the_character.head_position) < 0.03);
        // both plan to go on from the speed that the body has
        const point_count: usize = database.features.future_count;
        const planned_of_the_body: []const Vec = of_the_body.future_velocities[0..point_count];
        const planned_of_the_character: []const Vec = of_the_character.future_velocities[0..point_count];
        for (planned_of_the_body, planned_of_the_character) |of_body, of_character| {
            try expect(length3(of_body - of_character) < 0.05);
        }
        // half way there he was half way
        const half_way: Vec = controller.history.nearest(-0.5 * past_seconds) orelse return error.TestUnexpectedResult;
        try expect(length3(half_way - controller.anchor_position - way_back * splat(0.5)) < 0.03);
    }
}

test "the frame that a body goes on from best is the nearest row of the table asked for, and says how far it is (4.8)" {
    const gpa: Allocator = testing_allocator;
    var bodies: TestBodyTakes = try .init(gpa);
    defer bodies.deinit(gpa);
    const database: *const Database = &bodies.database;
    const features: FeatureSettings = database.features;
    var controller: Controller = try .init(gpa, database, .{});
    defer controller.deinit(gpa);
    const width: usize = features.rowWidth();
    const table: *const SearchTable = database.searchTable(0);
    for ([_]TakeFrame{
        .{ .take = TestBodyTakes.walk, .frame = 900 },
        .{ .take = TestBodyTakes.run, .frame = 640 },
        .{ .take = TestBodyTakes.fall, .frame = 1000 },
    }) |own| {
        const test_body: TestBody = .ofTake(bodies.takes[own.take], own.frame, 0.9, vec(0, 0, 3));
        const body: Body = test_body.body();
        const input: ControlInput = .{ .velocity = body.floorVelocity() };
        const match: BodyMatch = controller.nearestToBody(database, &bodies.heap, body, input) orelse
            return error.TestUnexpectedResult;
        // every row of the table, one by one
        var query: [max_row_width]f32 = undefined;
        var normalised_query: [max_row_width]f32 = undefined;
        writeFeatureRow(features, controller.queryInputsOfBody(database, body, input), query[0..width]);
        table.normalisation.normaliseRow(features, query[0..width], normalised_query[0..width]);
        var least: f32 = floatMax(f32);
        var nearest: TakeFrame = undefined;
        for (table.frames, 0..) |take_frame, row_index| {
            var squared_distance: f32 = 0;
            for (table.rows[row_index * width ..][0..width], normalised_query[0..width]) |number, wanted| {
                squared_distance += (number - wanted) * (number - wanted);
            }
            if (squared_distance < least) {
                least = squared_distance;
                nearest = take_frame;
            }
        }
        try expectEqual(nearest, match.take_frame);
        try expectApproxEqAbs(least, match.squared_distance, 1.0e-3 * least);
        try expectEqual(gapToBody(database, body, nearest), match.gap);
        // somebody who runs is found in the run, going as fast
        const runs: bool = own.take == TestBodyTakes.run;
        if (runs) {
            try expectEqual(@as(u32, TestBodyTakes.run), match.take_frame.take);
            try expect(match.gap.worst_joint_rad < 1);
        }
    }
    // a table that holds nothing finds nothing
    const lost: TestBody = .ofTake(bodies.takes[0], 100, 0, splat(0));
    const found: ?BodyMatch = controller.nearestToBody(database, &bodies.heap, lost.body(), .{ .table = 3 });
    try expectEqual(@as(?BodyMatch, null), found);
}

test "a body that is shoved goes on that way and slows, never back to where it was shoved (4.8)" {
    const gpa: Allocator = testing_allocator;
    var bodies: TestBodyTakes = try .init(gpa);
    defer bodies.deinit(gpa);
    const database: *const Database = &bodies.database;
    var controller: Controller = try .init(gpa, database, .{});
    defer controller.deinit(gpa);
    var left_alone: Controller = try .init(gpa, database, .{});
    defer left_alone.deinit(gpa);
    // somebody who stands, and the same shoved along x at 3 m/s and spun at 4 rad/s: what is between the two is the
    // shove's doing
    const own: TakeFrame = .{ .take = TestBodyTakes.walk, .frame = 900 };
    const standing: TestBody = .ofTake(bodies.takes[own.take], own.frame, 0.7, vec(1, 0, 1));
    const shoved_at: f32 = 3;
    const spun_at: f32 = 4;
    const dt: f32 = standing.seconds_between;
    var shoved: TestBody = standing;
    shoved.root_before[0] -= shoved_at * dt;
    shoved.before[0] = qmul(quatFromYawYUp(-spun_at * dt), standing.before[0]);
    left_alone.startFromBody(database, standing.body(), .{ .frame = own }, 0.5);
    controller.startFromBody(database, shoved.body(), .{ .frame = own }, 0.5);
    left_alone.search_timer_seconds = floatMax(f32);
    controller.search_timer_seconds = floatMax(f32);
    var went_before: Vec = splat(0);
    var speed_before: f32 = shoved_at + 0.01;
    for (0..30) |step_index| {
        left_alone.step(database, &bodies.heap, .{}, dt);
        controller.step(database, &bodies.heap, .{}, dt);
        const went: Vec = controller.global_positions[0] - left_alone.global_positions[0];
        const speed: f32 = (went[0] - went_before[0]) / dt;
        const is_the_first: bool = step_index == 0;
        if (is_the_first) {
            try expectApproxEqAbs(shoved_at, speed, 0.05);
        }
        // slower at every step and never backward, but for how a standing man sways, now that he is turned
        try expect(speed < speed_before + 0.02);
        try expect(speed > -0.02);
        speed_before = speed;
        went_before = went;
    }
    // half of what it would have gone in the time that its speed lasts, and half a step; straight on, though it spins -
    // about its anchor, three centimetres from the hips
    const half_a_step: f32 = 0.5 * dt;
    try expectApproxEqAbs(shoved_at * (0.5 * most_speed_seconds + half_a_step), went_before[0], 0.03);
    try expect(@abs(went_before[2]) < 0.03);
    const spun: f32 = wrapAngleRad(controller.anchor_yaw - left_alone.anchor_yaw);
    try expectApproxEqAbs(spun_at * (0.5 * most_speed_seconds + half_a_step), spun, 0.01);
}

test "a body upside down to the frame it is put on rolls over as it closes, and is not spun about the vertical (4.8)" {
    const gpa: Allocator = testing_allocator;
    var bodies: TestBodyTakes = try .init(gpa);
    defer bodies.deinit(gpa);
    const database: *const Database = &bodies.database;
    var controller: Controller = try .init(gpa, database, .{});
    defer controller.deinit(gpa);
    // somebody who lies on one side, put on a moment of lying on the other: half a turn over, about an axis that lies
    // on the floor but for a hundredth, where the turn about the vertical nearest to it is any. He rolls at 2 rad/s
    const own: TakeFrame = .{ .take = TestBodyTakes.fall, .frame = 400 };
    const dt: f32 = 1.0 / 60.0;
    const rolling_at: f32 = 2;
    var test_body: TestBody = .ofTake(bodies.takes[own.take], own.frame, 0, splat(0));
    const as_captured: Quat = test_body.now[0];
    const axis: Vec = safeNormalize3(vec(1, 0.01, 0), vec(1, 0, 0));
    test_body.now[0] = turnedBy(axis * splat(pi - 0.02), as_captured);
    test_body.before[0] = turnedBy(axis * splat(pi - 0.02 - rolling_at * dt), as_captured);
    controller.startFromBody(database, test_body.body(), .{ .stretch = .{
        .take = own.take,
        .first_frame = own.frame,
        .last_frame = own.frame + 100,
        .at_the_end = .hold,
    } }, 1);
    const yaw_at_first: f32 = controller.anchor_yaw;
    var fastest: f32 = 0;
    var rotation_before: Quat = controller.global_rotations[0];
    for (0..60) |_| {
        controller.step(database, &bodies.heap, .{}, dt);
        fastest = @max(fastest, length3(turnBetween(controller.global_rotations[0], rotation_before)) / dt);
        rotation_before = controller.global_rotations[0];
    }
    const spun: f32 = wrapAngleRad(controller.anchor_yaw - yaw_at_first);
    report.print("half a turn over in a second: at {d:.1} rad/s at most, and {d:.3} rad about the vertical\n", .{
        fastest,
        spun,
    });
    // half a turn in a second, at its fastest 15/8 as fast as steadily, and what is left of its own rolling
    try expect(fastest < 1.875 * pi + rolling_at);
    try expect(@abs(spun) < 0.05);
}

test "a body that falls, however fast, is stopped by the floor and stays there: it is not lifted off it (4.8)" {
    const gpa: Allocator = testing_allocator;
    var bodies: TestBodyTakes = try .init(gpa);
    defer bodies.deinit(gpa);
    const database: *const Database = &bodies.database;
    var controller: Controller = try .init(gpa, database, .{});
    defer controller.deinit(gpa);
    const dt: f32 = 1.0 / 60.0;
    const fall: character_flow.Take = bodies.takes[TestBodyTakes.fall];
    var deepest: f32 = 0;
    var highest_lying: f32 = 0;
    // going down, and lying; at the take's own speed and up to 3 m/s faster; and on down, or up and walking
    for ([_]usize{ 80, 110, 140, 400 }) |frame| {
        const on_down: BodyStart = .{ .stretch = .{
            .take = TestBodyTakes.fall,
            .first_frame = frame + 10,
            .last_frame = frame + 100,
            .at_the_end = .hold,
        } };
        const up: BodyStart = .{ .frame = .{ .take = TestBodyTakes.walk, .frame = 900 } };
        for ([_]BodyStart{ on_down, up }, [_]f32{ 0.5, 1 }) |start, closing_seconds| {
            for ([_]f32{ 0, 1, 3 }) |faster_by| {
                var test_body: TestBody = .ofTake(fall, frame, 0, splat(0));
                test_body.root_before[1] += faster_by * dt;
                controller.startFromBody(database, test_body.body(), start, closing_seconds);
                controller.search_timer_seconds = floatMax(f32);
                const lowest_at_first: f32 = lowestJoint(controller.global_positions);
                for (1..70) |step_index| {
                    controller.step(database, &bodies.heap, .{}, dt);
                    const lowest_now: f32 = lowestJoint(controller.global_positions);
                    deepest = @max(deepest, @min(lowest_at_first, 0) - lowest_now);
                    const lies_there: bool = frame == 400 and start == .stretch;
                    if (lies_there) {
                        const hips_in_take: Vec = fall.local_positions[fall.at(frame + 10 + step_index, 0)];
                        highest_lying = @max(highest_lying, controller.global_positions[0][1] - hips_in_take[1]);
                    }
                }
            }
        }
    }
    report.print("a fall, up to 3 m/s too fast: {d:.4} m into the floor at most, one who lies lifted {d:.4} m\n", .{
        deepest,
        highest_lying,
    });
    // the end of a foot that swings through it as he gets up
    try expect(deepest < 0.015);
    try expect(highest_lying < 0.01);
    // one who is a metre under it, hips and all, is at first where he is
    const sunk: TestBody = .ofTake(fall, 400, 0, vec(0, -1, 0));
    const lying_on: BodyStart = .{ .frame = .{ .take = TestBodyTakes.fall, .frame = 400 } };
    controller.startFromBody(database, sunk.body(), lying_on, 0.5);
    try expectApproxEqAbs(sunk.root_now[1], controller.global_positions[0][1], 1e-5);
}

test "a limb that swings into the floor is let through it: all of him is not thrown up for it (4.8)" {
    const gpa: Allocator = testing_allocator;
    var bodies: TestBodyTakes = try .init(gpa);
    defer bodies.deinit(gpa);
    const database: *const Database = &bodies.database;
    const legs: [2]LegJoints = database.takes.items[0].roles.legs;
    var controller: Controller = try .init(gpa, database, .{});
    defer controller.deinit(gpa);
    const dt: f32 = 1.0 / 60.0;
    // somebody who lies, one leg after the other turning at the hip at 10 rad/s, every way
    const own: TakeFrame = .{ .take = TestBodyTakes.fall, .frame = 400 };
    const start: BodyStart = .{ .stretch = .{
        .take = own.take,
        .first_frame = own.frame,
        .last_frame = own.frame + 100,
        .at_the_end = .hold,
    } };
    const lying: TestBody = .ofTake(bodies.takes[own.take], own.frame, 0, splat(0));
    controller.startFromBody(database, lying.body(), start, 0.4);
    const lowest_lying: f32 = lowestJoint(controller.global_positions);
    var deepest: f32 = 0;
    // his hips' largest move in a step while a gap of 0.4 s closes, and in the step that ends one of 0.2 s
    var fastest: f32 = 0;
    var fastest_at_the_end: f32 = 0;
    for (legs) |leg| {
        for ([_]Vec{ vec(1, 0, 0), vec(0, 1, 0), vec(0, 0, 1) }) |axis| {
            for ([_]f32{ 10, -10 }) |rate| {
                for ([_]f32{ 0.4, 0.2 }) |closing_seconds| {
                    var test_body: TestBody = lying;
                    test_body.before[leg.thigh] = turnedBy(axis * splat(-rate * dt), lying.now[leg.thigh]);
                    controller.startFromBody(database, test_body.body(), start, closing_seconds);
                    for (0..30) |_| {
                        const hips_before: f32 = controller.global_positions[0][1];
                        const was_open: bool = controller.closing.isOpen();
                        controller.step(database, &bodies.heap, .{}, dt);
                        const hips_speed: f32 = @abs(controller.global_positions[0][1] - hips_before) / dt;
                        deepest = @max(deepest, lowest_lying - lowestJoint(controller.global_positions));
                        const has_closed: bool = was_open and !controller.closing.isOpen();
                        if (has_closed) {
                            fastest_at_the_end = @max(fastest_at_the_end, hips_speed);
                        }
                        if (closing_seconds == 0.4) {
                            fastest = @max(fastest, hips_speed);
                        }
                    }
                }
            }
        }
    }
    report.print("a leg whipped, lying: {d:.3} m into the floor, the hips at {d:.2} m/s, {d:.2} at the end\n", .{
        deepest,
        fastest,
        fastest_at_the_end,
    });
    try expect(deepest > 0.05);
    // the push, and how the one who lies breathes; and nothing of it is left to be let go at once
    try expect(fastest < floor_push_speed + 0.1);
    try expect(fastest_at_the_end < 0.1);
}

test "the feet of a body taken over: one that stands stays where it stands, one in a step goes on and lands (4.8)" {
    const gpa: Allocator = testing_allocator;
    var bodies: TestBodyTakes = try .init(gpa);
    defer bodies.deinit(gpa);
    const database: *const Database = &bodies.database;
    const skeleton: character_flow.Skeleton = database.takes.items[0].skeleton;
    const legs: [2]LegJoints = database.takes.items[0].roles.legs;
    var controller: Controller = try .init(gpa, database, .{});
    defer controller.deinit(gpa);
    const dt: f32 = 1.0 / 60.0;
    // somebody who stands, put on another moment of standing, a toe 14 cm elsewhere in it: his toes stay
    const standing: TestBody = .ofTake(bodies.takes[TestBodyTakes.walk], 900, 0.4, splat(0));
    controller.startFromBody(database, standing.body(), .{
        .frame = .{ .take = TestBodyTakes.run, .frame = 200 },
    }, 0.6);
    controller.search_timer_seconds = floatMax(f32);
    var furthest: f32 = 0;
    var changed: f32 = 0;
    for (0..36) |_| {
        controller.step(database, &bodies.heap, .{}, dt);
        for (legs) |leg| {
            const stood: Vec = standing.body().now.jointPlace(skeleton, leg.toe).pos;
            furthest = @max(furthest, length3(overTheFloor(controller.global_positions[leg.toe] - stood)));
            const thigh_turn: Vec = turnBetween(controller.local_rotations[leg.thigh], standing.now[leg.thigh]);
            changed = @max(changed, length3(thigh_turn));
        }
    }
    // somebody who runs, one foot swinging at 3.8 m/s, put on a moment when both of the walk's stand
    const running: TestBody = .ofTake(bodies.takes[TestBodyTakes.run], 661, 0, splat(0));
    controller.startFromBody(database, running.body(), .{
        .frame = .{ .take = TestBodyTakes.walk, .frame = 201 },
    }, 0.5);
    controller.search_timer_seconds = floatMax(f32);
    var swinging: usize = 0;
    var speed_before: f32 = 0;
    for (legs) |leg| {
        const now: Vec = running.body().now.jointPlace(skeleton, leg.toe).pos;
        const before: Vec = running.body().before.jointPlace(skeleton, leg.toe).pos;
        const speed: f32 = length3(overTheFloor(now - before)) / dt;
        if (speed > speed_before) {
            swinging = leg.toe;
            speed_before = speed;
        }
    }
    const speed_at_first: f32 = speed_before;
    var hardest_stop: f32 = 0;
    var landed_speed: f32 = 0;
    for (0..60) |step_index| {
        const toe_before: Vec = controller.global_positions[swinging];
        controller.step(database, &bodies.heap, .{}, dt);
        const speed: f32 = length3(overTheFloor(controller.global_positions[swinging] - toe_before)) / dt;
        hardest_stop = @max(hardest_stop, (speed_before - speed) / dt);
        speed_before = speed;
        const has_landed: bool = step_index >= 50;
        if (has_landed) {
            landed_speed = @max(landed_speed, speed);
        }
    }
    report.print("put on another moment: a standing toe is moved {d:.4} m, its thigh turned {d:.2} rad; one " ++
        "swinging at {d:.1} m/s is slowed by {d:.0} m/s2 at most, and goes at {d:.3} m/s once it has landed\n", .{
        furthest,
        changed,
        speed_at_first,
        hardest_stop,
        landed_speed,
    });
    try expect(changed > 0.05);
    try expect(furthest < 0.02);
    // stopped dead it would be slowed by its speed in one sixtieth: 230 m/s2
    try expect(speed_at_first > 3);
    try expect(hardest_stop < 0.4 * speed_at_first / dt);
    try expect(landed_speed < 0.1);
}

test "the same start from a body gives the same bits, whatever was played before it (4.8)" {
    const gpa: Allocator = testing_allocator;
    var bodies: TestBodyTakes = try .init(gpa);
    defer bodies.deinit(gpa);
    const database: *const Database = &bodies.database;
    const roles: TakeRoles = database.takes.items[0].roles;
    // steered too, so that what the steering had added must be gone
    const settings: ControllerSettings = .{ .steering = .{ .velocity_share = 0.5, .turning_share = 0.5 } };
    var fresh: Controller = try .init(gpa, database, settings);
    defer fresh.deinit(gpa);
    var used: Controller = try .init(gpa, database, settings);
    defer used.deinit(gpa);
    const dt: f32 = 1.0 / 60.0;
    for (test_body_starts, 0..) |case, case_index| {
        // in the middle of a course, a stretch, or a gap that is still closing
        for (0..40 + 7 * case_index) |step_index| {
            used.step(database, &bodies.heap, testCourseInput(_f32(step_index) * dt), dt);
        }
        const test_body: TestBody = .ofTake(bodies.takes[case.body.take], case.body.frame, 0.2, splat(0));
        fresh.startFromBody(database, test_body.body(), case.start, case.closing_seconds);
        used.startFromBody(database, test_body.body(), case.start, case.closing_seconds);
        for (0..90) |step_index| {
            const input: ControlInput = testCourseInput(1.3 + _f32(step_index) * dt);
            fresh.step(database, &bodies.heap, input, dt);
            used.step(database, &bodies.heap, input, dt);
            try expect(testSameBits(Vec, fresh.global_positions, used.global_positions));
            try expect(testSameBits(Quat, fresh.global_rotations, used.global_rotations));
            const past_of_fresh: Vec = fresh.queryInputs(database, input).past_anchor_position;
            const past_of_used: Vec = used.queryInputs(database, input).past_anchor_position;
            try expectEqual(past_of_fresh, past_of_used);
        }
        try expectEqual(fresh.search_count, used.search_count);
        try expectEqual(fresh.anchor_position, used.anchor_position);
        // put on a body and at once at a frame of a take instead, he keeps nothing of the body's
        const instead: TakeFrame = .{ .take = TestBodyTakes.walk, .frame = 260 };
        used.startFromBody(database, test_body.body(), case.start, case.closing_seconds);
        used.startAt(database, instead.take, instead.frame);
        used.search_timer_seconds = floatMax(f32);
        used.step(database, &bodies.heap, .{}, dt);
        const row: RowPlace = .of(database.takes.items[instead.take], .{ .first_frame = instead.frame + 1 }, 0);
        const from_the_takes: Vec = turnBetween(used.local_rotations[roles.head], fromTwoAxis(row.axes(roles.head)));
        try expect(length3(from_the_takes) < 1.0e-4);
        try expectEqual(@as(f32, 1), used.gapClosedShare());
    }
}

test "the stick that a character has from the start on a body is no change of it: he searches a period later (4.8)" {
    const gpa: Allocator = testing_allocator;
    var bodies: TestBodyTakes = try .init(gpa);
    defer bodies.deinit(gpa);
    const database: *const Database = &bodies.database;
    var controller: Controller = try .init(gpa, database, .{});
    defer controller.deinit(gpa);
    const dt: f32 = 1.0 / 60.0;
    const own: TakeFrame = .{ .take = TestBodyTakes.walk, .frame = 300 };
    const test_body: TestBody = .ofTake(bodies.takes[own.take], own.frame, 0, splat(0));
    controller.startFromBody(database, test_body.body(), .{ .frame = own }, 0.3);
    const input: ControlInput = .{ .velocity = vec(0, 0, 2), .aim_direction = vec(-1, 0, 0) };
    const steps_without: usize = @floor(controller.settings.search_period_seconds / dt);
    for (0..steps_without) |_| {
        controller.step(database, &bodies.heap, input, dt);
    }
    try expectEqual(@as(u32, 0), controller.search_count);
    controller.step(database, &bodies.heap, input, dt);
    try expectEqual(@as(u32, 1), controller.search_count);
}

/// ONE OF SEVERAL THREADS STEPPING THEIR OWN CONTROLLERS OVER ONE DATABASE: the scripted course, begun at a moment of
/// its own, with a heap of its own.
const TestStepper = struct {
    database: *const Database,
    controllers: []Controller,
    first_index: usize,
    heap: SearchHeap,

    const step_count: usize = 300;
    const dt: f32 = 1.0 / 60.0;

    /// What the controller of index `index` is asked at step `step_index`.
    fn inputOf(index: usize, step_index: usize) ControlInput {
        return testCourseInput(@mod(_f32(step_index) * dt + 0.7 * _f32(index), 7));
    }

    fn run(stepper: *TestStepper) void {
        for (0..step_count) |step_index| {
            for (stepper.controllers, stepper.first_index..) |*controller, index| {
                controller.step(stepper.database, &stepper.heap, inputOf(index, step_index), dt);
            }
        }
    }
};

test "threads step their controllers over one database, a heap each: to the bit as one thread does them all (4.4)" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testWalkAndAimingDatabase(gpa);
    defer database.deinit(gpa);
    const thread_count: usize = 4;
    const controllers_a_thread: usize = 5;
    var alone: [thread_count * controllers_a_thread]Controller = undefined;
    var in_threads: [alone.len]Controller = undefined;
    var made: usize = 0;
    defer {
        for (alone[0..made], in_threads[0..made]) |*one, *other| {
            one.deinit(gpa);
            other.deinit(gpa);
        }
    }
    for (&alone, &in_threads) |*one, *other| {
        one.* = try Controller.init(gpa, &database, .{});
        errdefer one.deinit(gpa);
        other.* = try Controller.init(gpa, &database, .{});
        made += 1;
    }
    var one_stepper: TestStepper = .{
        .database = &database,
        .controllers = &alone,
        .first_index = 0,
        .heap = try database.makeSearchHeap(gpa),
    };
    defer one_stepper.heap.deinit(gpa);
    one_stepper.run();
    var steppers: [thread_count]TestStepper = undefined;
    var heaps_made: usize = 0;
    defer {
        for (steppers[0..heaps_made]) |*stepper| {
            stepper.heap.deinit(gpa);
        }
    }
    for (&steppers, 0..) |*stepper, thread_index| {
        const first_index: usize = thread_index * controllers_a_thread;
        stepper.* = .{
            .database = &database,
            .controllers = in_threads[first_index..][0..controllers_a_thread],
            .first_index = first_index,
            .heap = try database.makeSearchHeap(gpa),
        };
        heaps_made += 1;
    }
    var threads: [thread_count]std.Thread = undefined;
    for (&threads, &steppers) |*thread, *stepper| {
        thread.* = try std.Thread.spawn(.{}, TestStepper.run, .{stepper});
    }
    for (threads) |thread| {
        thread.join();
    }
    for (alone, in_threads) |one, other| {
        try expect(one.search_count > 15);
        try expect(testSameBits(Vec, one.global_positions, other.global_positions));
        try expect(testSameBits(Quat, one.global_rotations, other.global_rotations));
        try expectEqual(one.anchor_position, other.anchor_position);
    }
    // courses begun at other moments are other courses
    try expect(length3(alone[0].anchor_position - alone[1].anchor_position) > 0.1);
}

/// ONE OF SEVERAL THREADS PUTTING THEIR CONTROLLERS ON BODIES (4.8), as a training stream does: each on another body
/// every half second, at the frame it goes on from best, and steered from there.
const TestBodyStepper = struct {
    bodies: *const TestBodyTakes,
    controllers: []Controller,
    first_index: usize,
    heap: SearchHeap,

    const step_count: usize = 200;

    fn run(stepper: *TestBodyStepper) void {
        const database: *const Database = &stepper.bodies.database;
        for (0..step_count) |step_index| {
            for (stepper.controllers, stepper.first_index..) |*controller, index| {
                const input: ControlInput = TestStepper.inputOf(index, step_index);
                const is_put_on_a_body: bool = step_index % 30 == index % 30;
                if (is_put_on_a_body) {
                    const take: character_flow.Take = stepper.bodies.takes[(index + step_index / 30) % 3];
                    const frame: usize = 10 + (97 * index + 13 * step_index) % (take.frame_count - 20);
                    const test_body: TestBody = .ofTake(take, frame, _f32(index), splat(0));
                    const body: Body = test_body.body();
                    const match: BodyMatch = controller.nearestToBody(database, &stepper.heap, body, input).?;
                    controller.startFromBody(database, body, .{ .frame = match.take_frame }, 0.3);
                }
                controller.step(database, &stepper.heap, input, TestStepper.dt);
            }
        }
    }
};

test "put on the bodies of somebody who falls and lies, no knee leaps to the other side of its leg (F33)" {
    const gpa: Allocator = testing_allocator;
    var bodies: TestBodyTakes = try .init(gpa);
    defer bodies.deinit(gpa);
    const database: *const Database = &bodies.database;
    const legs: [2]LegJoints = database.takes.items[0].roles.legs;
    var controller: Controller = try .init(gpa, database, .{});
    defer controller.deinit(gpa);
    const dt: f32 = 1.0 / 60.0;
    const fall: character_flow.Take = bodies.takes[TestBodyTakes.fall];
    const rng: zn.Rng = .init(5);
    const start_count: usize = 400;
    var fastest: f32 = 0;
    for (0..start_count) |start_index| {
        // each time from another of his frames, told to go another way
        const frame: usize = 10 + start_index * (fall.frame_count - 80) / start_count;
        const draw: u32 = @intCast(2 * start_index);
        const direction: f32 = rng.uniform(f32, draw, 0, 2 * pi);
        const speed: f32 = rng.uniform(f32, draw + 1, 0, 5);
        const velocity: Vec = vec(sinRad(direction), 0, cosRad(direction)) * splat(speed);
        const input: ControlInput = .{ .velocity = velocity, .aim_direction = velocity };
        const fallen: TestBody = .ofTake(fall, frame, 0, splat(0));
        const nearest: BodyMatch = controller.nearestToBody(database, &bodies.heap, fallen.body(), input).?;
        controller.startFromBody(database, fallen.body(), .{ .frame = nearest.take_frame }, 1);
        for (0..45) |_| {
            var shins_before: [2]Quat = undefined;
            for (&shins_before, legs) |*shin_before, leg| {
                shin_before.* = controller.local_rotations[leg.shin];
            }
            controller.step(database, &bodies.heap, input, dt);
            for (shins_before, legs) |shin_before, leg| {
                const turned_by: Vec = turnBetween(shin_before, controller.local_rotations[leg.shin]);
                fastest = @max(fastest, length3(turned_by) / dt);
            }
        }
    }
    report.print("put on {d} bodies that fall and lie: a knee at {d:.1} rad/s at most\n", .{ start_count, fastest });
    // the takes' own knees turn at 11.6 rad/s at most, and with flomo's planes a knee put on such bodies at up to 67
    try expect(fastest < 30);
}

test "threads put their controllers on bodies over one database: to the bit as one thread does them all (4.8)" {
    const gpa: Allocator = testing_allocator;
    var bodies: TestBodyTakes = try .init(gpa);
    defer bodies.deinit(gpa);
    const thread_count: usize = 4;
    const controllers_a_thread: usize = 3;
    var alone: [thread_count * controllers_a_thread]Controller = undefined;
    var in_threads: [alone.len]Controller = undefined;
    var made: usize = 0;
    defer {
        for (alone[0..made], in_threads[0..made]) |*one, *other| {
            one.deinit(gpa);
            other.deinit(gpa);
        }
    }
    for (&alone, &in_threads) |*one, *other| {
        one.* = try Controller.init(gpa, &bodies.database, .{});
        errdefer one.deinit(gpa);
        other.* = try Controller.init(gpa, &bodies.database, .{});
        made += 1;
    }
    var one_stepper: TestBodyStepper = .{
        .bodies = &bodies,
        .controllers = &alone,
        .first_index = 0,
        .heap = try bodies.database.makeSearchHeap(gpa),
    };
    defer one_stepper.heap.deinit(gpa);
    one_stepper.run();
    var steppers: [thread_count]TestBodyStepper = undefined;
    var heaps_made: usize = 0;
    defer {
        for (steppers[0..heaps_made]) |*stepper| {
            stepper.heap.deinit(gpa);
        }
    }
    for (&steppers, 0..) |*stepper, thread_index| {
        const first_index: usize = thread_index * controllers_a_thread;
        stepper.* = .{
            .bodies = &bodies,
            .controllers = in_threads[first_index..][0..controllers_a_thread],
            .first_index = first_index,
            .heap = try bodies.database.makeSearchHeap(gpa),
        };
        heaps_made += 1;
    }
    var threads: [thread_count]std.Thread = undefined;
    for (&threads, &steppers) |*thread, *stepper| {
        thread.* = try std.Thread.spawn(.{}, TestBodyStepper.run, .{stepper});
    }
    for (threads) |thread| {
        thread.join();
    }
    for (alone, in_threads) |one, other| {
        try expect(testSameBits(Vec, one.global_positions, other.global_positions));
        try expect(testSameBits(Quat, one.global_rotations, other.global_rotations));
        try expectEqual(one.anchor_position, other.anchor_position);
    }
}

test "dragging holds steady motion exactly toward a target the lookahead ahead (F14), and settles a jump in about it" {
    const dt: f32 = 1.0 / 60.0;
    const lookahead_seconds: f32 = 0.07;
    const share: f32 = dragShare(dt, lookahead_seconds);
    // a number moving at a steady speed, its target the number the lookahead ahead of the frame shown - as a segment
    // row's lookahead pose is
    const speed: f32 = 1.3;
    var dragged: f32 = 0.25;
    for (1..200) |frame| {
        const shown: f32 = 0.25 + speed * dt * _f32(frame);
        const target: f32 = shown + speed * lookahead_seconds;
        dragged = lerp(dragged, target, share);
        try expect(@abs(dragged - shown) < 1.0e-5);
    }
    // a jump of the target by 1: about e^-3 of it left after three times the lookahead and a frame
    var offset: f32 = 1;
    const settle_steps: usize = @ceil(3 * (lookahead_seconds + dt) / dt);
    for (0..settle_steps) |_| {
        offset = lerp(offset, 0, share);
    }
    try expect(offset < 0.07);
    try expect(offset > 0.02);
}

test "a blend dragged again after a while of the basic mode begins at the pose shown, not at the one it was left at" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testWalkAndAimingDatabase(gpa);
    defer database.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var controller: Controller = try .init(gpa, &database, .{ .feet = .{ .leg_ik = false } });
    defer controller.deinit(gpa);
    const rotations_before: []Quat = try gpa.alloc(Quat, controller.local_rotations.len);
    defer gpa.free(rotations_before);
    const walking: ControlInput = .{ .velocity = vec(0, 0, 1.2) };
    for (0..180) |step_index| {
        const is_basic: bool = step_index >= 60 and step_index < 120;
        controller.settings.blend.mode = if (is_basic) .basic else .lookahead_dragging;
        @memcpy(rotations_before, controller.local_rotations);
        controller.step(&database, &heap, walking, 1.0 / 60.0);
        const drags_again: bool = step_index == 120;
        if (drags_again) {
            var largest_turn: f32 = 0;
            for (rotations_before, controller.local_rotations) |before, now| {
                largest_turn = @max(largest_turn, angleBetween(before, now));
            }
            report.print("dragging begun again: a joint turns by {d:.3} rad at most in that step\n", .{largest_turn});
            try expect(largest_turn < 0.2);
        }
    }
}

test "the anchor pulled: the body goes along rigidly, the player's trajectory stays, the toes as the pull says" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testWalkAndAimingDatabase(gpa);
    defer database.deinit(gpa);
    const input: ControlInput = .{ .velocity = vec(0.9, 0, 0.8), .aim_direction = vec(1, 0, 0) };
    // a move over the floor alone, then with a turn, across the half turn where a yaw wraps
    const PullCase = struct { turn_asked: f32, toes: PulledToes };
    const cases = [_]PullCase{
        .{ .turn_asked = 0, .toes = .stay },
        .{ .turn_asked = 0.8, .toes = .stay },
        .{ .turn_asked = 0.8, .toes = .go_along },
    };
    for (cases) |case| {
        var heap: SearchHeap = try database.makeSearchHeap(gpa);
        defer heap.deinit(gpa);
        var controller: Controller = try .init(gpa, &database, .{});
        defer controller.deinit(gpa);
        for (0..150) |_| {
            controller.step(&database, &heap, input, 1.0 / 60.0);
        }
        controller.pullAnchor(.{ .position = controller.anchor_position, .yaw = pi - 0.1, .share = 1 });
        const before: FeatureInputs = controller.queryInputs(&database, input);
        const position_before: Vec = controller.anchor_position;
        const yaw_before: f32 = controller.anchor_yaw;
        const toes_before: [2]VirtualToe = controller.virtual_toes;
        var toes_from_anchor_before: [2]Vec = undefined;
        for (&toes_from_anchor_before, toes_before) |*from_anchor, toe| {
            from_anchor.* = testFromAnchor(&controller, toe.position);
        }
        const share: f32 = 0.25;
        controller.pullAnchor(.{
            .position = position_before + vec(2, 5, -1),
            .yaw = yaw_before + case.turn_asked,
            .share = share,
            .toes = case.toes,
        });
        const after: FeatureInputs = controller.queryInputs(&database, input);

        const moved: Vec = controller.anchor_position - position_before;
        try expect(length3(moved - vec(0.5, 0, -0.25)) < 1.0e-5);
        const turned: f32 = wrapAngleRad(controller.anchor_yaw - yaw_before);
        try expect(@abs(turned - share * case.turn_asked) < 1.0e-5);
        for (0..2) |side| {
            try expect(length3(after.toe_positions[side] - before.toe_positions[side]) < 1.0e-5);
            try expect(length3(after.toe_velocities[side] - before.toe_velocities[side]) < 1.0e-5);
            const toe: VirtualToe = controller.virtual_toes[side];
            switch (case.toes) {
                .stay => try expectEqual(toes_before[side].position, toe.position),
                .go_along => {
                    const from_anchor: Vec = testFromAnchor(&controller, toe.position);
                    try expect(length3(from_anchor - toes_from_anchor_before[side]) < 1.0e-5);
                },
            }
        }
        try expect(length3(after.head_position - before.head_position) < 1.0e-5);
        try expect(length3(before.past_anchor_position) > 0.02);
        try expect(length3(after.past_anchor_position - before.past_anchor_position) < 1.0e-5);
        // what the player asks is the same in the world: from the anchor, turned the other way
        const point_count: usize = database.features.future_count;
        for (after.future_velocities[0..point_count], before.future_velocities[0..point_count]) |now, then| {
            try expect(length3(now - rotateAboutYUp(then, -turned)) < 1.0e-5);
        }
    }
}

test "the virtual toes keep the difference of the takes' speeds: a toe too slow is hurried, a toe too fast slowed" {
    const dt: f32 = 1.0 / 60.0;
    // the left toe at 2 m/s in the takes and the right one still, but the left's free place goes at 1 m/s only: the
    // left is hurried toward its place ahead, by the whole metre a second it lacks
    var toes: [2]VirtualToe = @splat(.{});
    toes[0].free_position = vec(0, 0.1, dt);
    moveVirtualToes(&toes, .{
        .speeds = .{ 2, 0 },
        .places_ahead = .{ vec(0, 0.2, 0.2), splat(0) },
        .speed_difference = 2,
    }, .{}, dt);
    try expect(length3(toes[0].position - vec(0, 0.1, 2 * dt)) < 1.0e-6);
    try expect(length3(toes[1].position) < 1.0e-6);
    // the left at 1 m/s in the takes, the right at 0.5, and the right's free place still: 0.5 m/s apart is asked. The
    // left has two thirds of the speed and takes two thirds of the correction, slowed; the right one third, hurried
    toes = @splat(.{});
    toes[0].free_position = vec(0, 0, 1);
    moveVirtualToes(&toes, .{
        .speeds = .{ 1, 0.5 },
        .places_ahead = .{ vec(0, 0, 2), vec(0, 0, 1) },
        .speed_difference = 0.5,
    }, .{ .left_behind = .stays }, dt);
    // an allowance of 1.1 at 0.5 m/s and 1.3 at 2: at 1 m/s a third of the way, eased - (1/3)^2 (3 - 2/3) = 7/27
    const left_speed_alone: f32 = 1.1 + 0.2 * 7.0 / 27.0;
    const too_much: f32 = left_speed_alone - 0.5;
    try expect(@abs(toes[0].position[2] / dt - (left_speed_alone - too_much * 2.0 / 3.0)) < 1.0e-3);
    try expect(@abs(toes[1].position[2] / dt - too_much / 3.0) < 1.0e-3);
}

test "a toe that has to hurry goes on along the way that its take's toe goes" {
    const gpa: Allocator = testing_allocator;
    var bodies: TestBodyTakes = try .init(gpa);
    defer bodies.deinit(gpa);
    const database: *const Database = &bodies.database;
    const dt: f32 = 1.0 / 60.0;
    // running, the left foot in the air at 3.7 m/s: where its toe is held at three steps, one after the other
    const start: TakeFrame = .{ .take = TestBodyTakes.run, .frame = 655 };
    var controller: Controller = try .init(gpa, database, .{});
    defer controller.deinit(gpa);
    controller.startAt(database, start.take, start.frame);
    controller.search_timer_seconds = floatMax(f32);
    for (0..4) |_| {
        controller.step(database, &bodies.heap, .{}, dt);
    }
    var early: Controller = try .init(gpa, database, .{});
    defer early.deinit(gpa);
    early.startAt(database, start.take, start.frame);
    early.search_timer_seconds = floatMax(f32);
    for (0..3) |_| {
        early.step(database, &bodies.heap, .{}, dt);
    }
    const next_place: Vec = controller.virtual_toes[0].position;
    controller.step(database, &bodies.heap, .{}, dt);
    const place_after: Vec = controller.virtual_toes[0].position;
    // the other one's is already where it should be a step later: nothing moves it there, it only has to be as fast
    early.virtual_toes[0].position = next_place;
    early.step(database, &bodies.heap, .{}, dt);
    const step_in_the_air: f32 = length3(overTheFloor(place_after - next_place));
    try expect(step_in_the_air > 3 * dt);
    const off_the_way: f32 = length3(overTheFloor(early.virtual_toes[0].position - place_after));
    try expect(off_the_way < 0.15 * step_in_the_air);
}

test "virtual toes left behind catch up one at a time, each within its time, and only when they may" {
    const dt: f32 = 1.0 / 60.0;
    const standing: ToesOfTakes = .{
        .speeds = @splat(0),
        .places_ahead = @splat(splat(0)),
        .speed_difference = 0,
    };
    const wanted: [2]Vec = .{ vec(0.1, 0, 0.5), vec(-0.1, 0, 0.6) };
    var toes: [2]VirtualToe = @splat(.{});
    toes[0].free_position = wanted[0];
    toes[1].free_position = wanted[1];
    var held: [2]VirtualToe = toes;
    var arrived_at_step: [2]?usize = .{ null, null };
    for (1..61) |step_number| {
        moveVirtualToes(&toes, standing, .{}, dt);
        moveVirtualToes(&held, standing, .{ .left_behind = .stays }, dt);
        const both_let_go: bool = toes[0].unlock_seconds_left > 0 and toes[1].unlock_seconds_left > 0;
        try expect(!both_let_go);
        for (toes, wanted, &arrived_at_step) |toe, place, *arrived| {
            const is_there: bool = length3(toe.position - place) < 1.0e-6;
            if (is_there and arrived.* == null) {
                arrived.* = step_number;
            }
        }
    }
    // 0.35 s are 21 steps of a sixtieth, or 22 where the sum rounds
    const left_step: usize = arrived_at_step[0] orelse return error.TestUnexpectedResult;
    const right_step: usize = arrived_at_step[1] orelse return error.TestUnexpectedResult;
    try expect(left_step >= 20 and left_step <= 22);
    try expect(right_step >= left_step + 20 and right_step <= left_step + 22);
    // they stand in the takes, and may not be let go: they stay
    try expect(length3(held[0].position) < 1.0e-6 and length3(held[1].position) < 1.0e-6);
}

test "a toe left behind steps: up before it goes, over its place before it comes down, higher for a longer way (4.7)" {
    const dt: f32 = 1.0 / 60.0;
    const standing: ToesOfTakes = .{
        .speeds = @splat(0),
        .places_ahead = @splat(splat(0)),
        .speed_difference = 0,
    };
    // 0.19 m behind asks for the least height, 0.5 m for a fifth of the way
    for ([_]f32{ 0.19, 0.5 }, [_]f32{ 0.04, 0.1 }) |distance, height| {
        const place: Vec = vec(distance, 0.02, 0);
        var toes: [2]VirtualToe = @splat(.{});
        toes[0].position[1] = place[1];
        toes[0].free_position = place;
        var highest: f32 = 0;
        for (1..23) |step_number| {
            // its place goes on as it comes down: the foot does not go after it, nor is it far enough for another step
            const comes_down: bool = step_number > 17;
            if (comes_down) {
                toes[0].free_position = place + vec(0, 0, 0.05);
            }
            moveVirtualToes(&toes, standing, .{}, dt);
            const lifted_by: f32 = toes[0].position[1] - place[1];
            highest = @max(highest, lifted_by);
            const way_gone: f32 = toes[0].position[0] / distance;
            const is_on_its_way: bool = way_gone > 0.1 and way_gone < 1;
            if (is_on_its_way) {
                try expect(lifted_by > 0.25 * height);
            }
            const should_be_there: bool = step_number >= 17;
            if (should_be_there) {
                try expect(length3(overTheFloor(toes[0].position - place)) < 1.0e-6);
            }
            if (step_number == 17) {
                try expect(lifted_by > 0.2 * height);
            }
        }
        try expect(@abs(highest - height) < 0.02 * height);
        try expectEqual(place[1], toes[0].position[1]);
        try expectEqual(@as(f32, 0), toes[0].unlock_seconds_left);
        try expect(length3(toes[1].position) == 0);
    }
}

test "a toe that would step waits until the other foot is down, unless it is in the air or out of reach itself (4.7)" {
    const dt: f32 = 1.0 / 60.0;
    const Case = struct {
        speed: f32,
        others_speed: f32,
        leg_short_by: f32 = 0,
        steps_off: bool,
    };
    const cases = [_]Case{
        .{ .speed = 0, .others_speed = 0, .steps_off = true },
        .{ .speed = 0, .others_speed = 2, .steps_off = false },
        .{ .speed = 2, .others_speed = 2, .steps_off = true },
        .{ .speed = 0, .others_speed = 2, .leg_short_by = 0.01, .steps_off = false },
        .{ .speed = 0, .others_speed = 2, .leg_short_by = 0.03, .steps_off = true },
    };
    for (cases) |case| {
        // either foot
        for (0..2) |side| {
            const other: usize = 1 - side;
            var takes: ToesOfTakes = .{
                .speeds = undefined,
                .places_ahead = @splat(splat(0)),
                .speed_difference = 0,
            };
            takes.speeds[side] = case.speed;
            takes.speeds[other] = case.others_speed;
            var toes: [2]VirtualToe = @splat(.{});
            toes[side].free_position = vec(0, 0, 0.4);
            toes[side].leg_short_by = case.leg_short_by;
            var sliding: [2]VirtualToe = toes;
            moveVirtualToes(&toes, takes, .{}, dt);
            const has_stepped_off: bool = toes[side].unlock_seconds_left > 0;
            try expectEqual(case.steps_off, has_stepped_off);
            // one that slides waits for nothing, and is not lifted
            moveVirtualToes(&sliding, takes, .{ .left_behind = .slides }, dt);
            try expect(sliding[side].unlock_seconds_left > 0);
            try expectEqual(sliding[side].free_position[1], sliding[side].position[1]);
            // the other one down, it goes
            takes.speeds = @splat(0);
            moveVirtualToes(&toes, takes, .{}, dt);
            try expect(toes[side].unlock_seconds_left > 0 and toes[side].is_a_step);
        }
    }
}

/// The page's own database: its starter takes (LAFAN1, on Geno), prepared as `preparation` says - as its job does, with
/// `test_page_preparation`.
fn testStarterDatabase(gpa: Allocator, preparation: TakePreparation) !Database {
    var database: Database = .{ .features = .{} };
    errdefer database.deinit(gpa);
    const starters = [_][]const u8{
        assets.starter_walk_from_3s.bytes(),
        assets.starter_walk_from_45s.bytes(),
        assets.starter_run_from_15s.bytes(),
        assets.starter_run_from_120s.bytes(),
    };
    for (starters) |bytes| {
        var reading: DropReading = try readDrop(gpa, bytes, .{ .units = .auto, .preparation = preparation });
        const is_a_character: bool = reading == .character;
        if (!is_a_character) {
            reading.deinit(gpa);
            return error.NotACharacter;
        }
        const character: *DroppedCharacter = &reading.character;
        character.roled.deinit(gpa);
        database.addTake(gpa, character.prepared) catch |err| {
            character.prepared.deinit(gpa);
            return err;
        };
    }
    return database;
}

/// The stick at `seconds` into half a minute of steering, three seconds each way: a stroll, a walk, a turn aside, a
/// stop, back, a run aside, a run ahead, a stop, slantwise, a slow one aside - facing the way it goes, as the page
/// asks.
fn testSteeringInput(seconds: f32) ControlInput {
    const velocities = [_]Vec{
        vec(0, 0, 0.7),
        vec(0, 0, 1.3),
        vec(1.3, 0, 0),
        splat(0),
        vec(0, 0, -1.3),
        vec(-2, 0, 0),
        vec(0, 0, 2.7),
        splat(0),
        vec(-0.9, 0, 0.9),
        vec(0.5, 0, 0),
    };
    const index: usize = @trunc(seconds / 3);
    const velocity: Vec = velocities[index % velocities.len];
    return .{ .velocity = velocity, .aim_direction = velocity };
}

/// HOW STILL A STANDING FOOT STANDS, step by step (`note`): the speeds over the floor, in m/s, of a toe that stands in
/// the takes - under 0.15 m/s there.
const TestFeet = struct {
    /// Summed over the steps in which such a toe is not catching up: its speed in the takes, in the pose before the leg
    /// IK, and in the pose shown.
    in_takes_sum: f64 = 0,
    before_ik_sum: f64 = 0,
    shown_sum: f64 = 0,
    standing_steps: usize = 0,
    /// Its speed shown, summed over the steps in which it catches up too - a foot that slides then slides all the
    /// same - but not over those in which it is lifted.
    shown_or_catching_up_sum: f64 = 0,
    standing_or_catching_up_steps: usize = 0,
    /// How many times a toe left behind had to catch up.
    catch_ups: usize = 0,
    /// SLIDING, WHATEVER THE TAKES DO: for how many seconds a toe within 3 cm of the floor went faster than 0.4 m/s,
    /// as it is shown and in the takes, both toes' summed; and of how many.
    seconds_sliding: f64 = 0,
    seconds_sliding_in_takes: f64 = 0,
    seconds: f64 = 0,
    has_a_last_step: bool = false,
    last_before_ik: [2]Vec = undefined,
    last_shown: [2]Vec = undefined,
    was_catching_up: [2]bool = .{ false, false },

    /// `controller`, after a step of `dt` seconds; `legs` are its takes'.
    fn note(feet: *TestFeet, controller: Controller, legs: [2]LegJoints, dt: f32) void {
        for (legs, controller.virtual_toes, 0..) |leg, toe, side| {
            const from_anchor: Vec = rotateAboutYUp(controller.toes_before_ik[side], controller.anchor_yaw);
            const before_ik: Vec = controller.anchor_position + from_anchor;
            const shown: Vec = controller.global_positions[leg.toe];
            const is_catching_up: bool = toe.unlock_seconds_left > 0;
            if (is_catching_up and !feet.was_catching_up[side]) {
                feet.catch_ups += 1;
            }
            const speed_in_takes: f32 = length3(overTheFloor(controller.toe_velocities[side]));
            const speed_shown: f32 = length3(overTheFloor(shown - feet.last_shown[side])) / dt;
            if (feet.has_a_last_step) {
                const slides: bool = shown[1] < 0.03 and speed_shown > 0.4;
                const slides_in_takes: bool = toe.free_position[1] < 0.03 and speed_in_takes > 0.4;
                feet.seconds_sliding += if (slides) dt else 0;
                feet.seconds_sliding_in_takes += if (slides_in_takes) dt else 0;
            }
            const stands_in_the_takes: bool = feet.has_a_last_step and speed_in_takes < 0.15;
            if (stands_in_the_takes) {
                const is_lifted: bool = toe.position[1] - toe.free_position[1] > 0.01;
                if (!is_lifted) {
                    feet.shown_or_catching_up_sum += speed_shown;
                    feet.standing_or_catching_up_steps += 1;
                }
                if (!is_catching_up) {
                    feet.in_takes_sum += speed_in_takes;
                    feet.before_ik_sum += length3(overTheFloor(before_ik - feet.last_before_ik[side])) / dt;
                    feet.shown_sum += speed_shown;
                    feet.standing_steps += 1;
                }
            }
            feet.was_catching_up[side] = is_catching_up;
            feet.last_before_ik[side] = before_ik;
            feet.last_shown[side] = shown;
        }
        feet.has_a_last_step = true;
        feet.seconds += dt;
    }

    fn meanInTakes(feet: TestFeet) f32 {
        return _f32(feet.in_takes_sum / _f64(@max(feet.standing_steps, 1)));
    }

    fn meanBeforeIk(feet: TestFeet) f32 {
        return _f32(feet.before_ik_sum / _f64(@max(feet.standing_steps, 1)));
    }

    fn meanShown(feet: TestFeet) f32 {
        return _f32(feet.shown_sum / _f64(@max(feet.standing_steps, 1)));
    }

    fn meanShownOrCatchingUp(feet: TestFeet) f32 {
        return _f32(feet.shown_or_catching_up_sum / _f64(@max(feet.standing_or_catching_up_steps, 1)));
    }
};

test "a foot that stands in the takes stands in the world: half a minute of steering, with the leg IK and without" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testStarterDatabase(gpa, test_page_preparation);
    defer database.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var controller: Controller = try .init(gpa, &database, .{});
    defer controller.deinit(gpa);
    const legs: [2]LegJoints = database.takes.items[0].roles.legs;
    const dt: f32 = 1.0 / 60.0;
    var feet: TestFeet = .{};
    for (0..1800) |step_index| {
        controller.step(&database, &heap, testSteeringInput(_f32(step_index) * dt), dt);
        feet.note(controller, legs, dt);
    }
    report.print("a standing toe: {d:.4} m/s in the takes, {d:.4} without the leg IK, {d:.4} with it ({d} steps)\n", .{
        feet.meanInTakes(),
        feet.meanBeforeIk(),
        feet.meanShown(),
        feet.standing_steps,
    });
    report.print("toes left behind that had to catch up: {d} in half a minute\n", .{feet.catch_ups});
    try expect(feet.standing_steps > 1000);
    try expect(feet.meanBeforeIk() > 0.1);
    try expect(feet.meanShown() < 0.05);
    try expect(feet.catch_ups > 0 and feet.catch_ups < 20);
}

test "the feet leave a take played back nearly as it is: a toe within 2 cm of the take's, and none let go" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testExactWalkDatabase(gpa);
    defer database.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var controller: Controller = try .init(gpa, &database, .{ .mode = .playback, .blend = .{ .mode = .basic } });
    defer controller.deinit(gpa);
    const prepared: PreparedTake = database.takes.items[0];
    const legs: [2]LegJoints = prepared.roles.legs;
    controller.startAt(&database, 0, 100);
    var gap_sum: f32 = 0;
    var largest_gap: f32 = 0;
    const step_count: usize = 900;
    for (0..step_count) |_| {
        controller.step(&database, &heap, .{}, prepared.frame_seconds);
        for (legs, controller.virtual_toes, controller.toes_before_ik) |leg, toe, toe_before_ik| {
            const as_the_take: Vec = controller.anchor_position + rotateAboutYUp(toe_before_ik, controller.anchor_yaw);
            const gap: f32 = length3(controller.global_positions[leg.toe] - as_the_take);
            gap_sum += gap;
            largest_gap = @max(largest_gap, gap);
            try expectEqual(@as(f32, 0), toe.unlock_seconds_left);
        }
    }
    report.print("a take played back with the feet on: a toe {d:.4} m from the take's, {d:.4} at most\n", .{
        gap_sum / _f32(2 * step_count),
        largest_gap,
    });
    try expect(largest_gap < 0.02);
}

// ---- THE BENCH: what a change does to the controller, in numbers (the better plan's 4.1) --------------------------
//
//     zbuild test-motion_matching -Dtest-report -Dtest-optimize=ReleaseFast -Dtest-filter=bench
//
// It asserts nothing, and is left out of a Debug run, where it would take minutes.

/// Whether the bench is asked for: its report, and optimised code.
fn testBenchRequested() bool {
    return report.requested() and optimize_mode != .debug;
}

/// The next number from 0 to 1 of `state`'s row.
fn testNextRandom(state: *u64) f32 {
    state.* = state.* *% 6364136223846793005 +% 1442695040888963407;
    return _f32(_u32(state.* >> 40)) / (1 << 24);
}

/// A RESTLESS STICK, drawn at random: held for one to three seconds at a time, a seventh of them let go, the others 0.5
/// to 3 m/s any way over the floor, facing the way it goes.
const TestStick = struct {
    random_state: u64,
    seconds_left: f32 = 0,
    input: ControlInput = .{},

    /// Goes on by `dt` seconds; returns whether it is held another way from here.
    fn step(stick: *TestStick, dt: f32) bool {
        stick.seconds_left -= dt;
        const is_still_held: bool = stick.seconds_left > 0;
        if (is_still_held) {
            return false;
        }
        stick.seconds_left = 1 + 2 * testNextRandom(&stick.random_state);
        const is_let_go: bool = testNextRandom(&stick.random_state) < 1.0 / 7.0;
        const speed: f32 = if (is_let_go) 0 else 0.5 + 2.5 * testNextRandom(&stick.random_state);
        const way: f32 = 2 * pi * testNextRandom(&stick.random_state);
        stick.input.velocity = vec(speed * sinRad(way), 0, speed * cosRad(way));
        if (!is_let_go) {
            stick.input.aim_direction = stick.input.velocity;
        }
        return true;
    }
};

test "steered for 90 s, a foot that steps slides no more than the takes' own, and lifts only while one is down (4.7)" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testStarterDatabase(gpa, test_page_preparation);
    defer database.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    const legs: [2]LegJoints = database.takes.items[0].roles.legs;
    const dt: f32 = 1.0 / 60.0;
    var seconds_sliding: EnumArray(LeftBehind, f64) = .initFill(0);
    var seconds_in_takes: f64 = 0;
    var steps_begun: usize = 0;
    var steps_out_of_reach: usize = 0;
    for ([_]LeftBehind{ .slides, .steps }) |left_behind| {
        var controller: Controller = try .init(gpa, &database, .{ .feet = .{ .left_behind = left_behind } });
        defer controller.deinit(gpa);
        var stick: TestStick = .{ .random_state = 12345 };
        var feet: TestFeet = .{};
        for (0..5400) |_| {
            _ = stick.step(dt);
            const toes_before: [2]VirtualToe = controller.virtual_toes;
            controller.step(&database, &heap, stick.input, dt);
            feet.note(controller, legs, dt);
            for (controller.virtual_toes, toes_before, 0..) |toe, toe_before, side| {
                const has_begun: bool = toe.unlock_seconds_left > 0 and toe_before.unlock_seconds_left == 0;
                if (!has_begun) {
                    continue;
                }
                try expectEqual(left_behind == .steps, toe.is_a_step);
                steps_begun += if (toe.is_a_step) 1 else 0;
                const own_speed: f32 = length3(overTheFloor(controller.toe_velocities[side]));
                const others_speed: f32 = length3(overTheFloor(controller.toe_velocities[1 - side]));
                const leaves_none_down: bool = own_speed < 0.4 and others_speed > 0.4;
                if (toe.is_a_step and leaves_none_down) {
                    try expect(toe_before.leg_short_by > out_of_reach_from);
                    steps_out_of_reach += 1;
                }
            }
        }
        seconds_sliding.set(left_behind, 60 * feet.seconds_sliding / feet.seconds);
        seconds_in_takes = 60 * feet.seconds_sliding_in_takes / feet.seconds;
    }
    report.print("a low toe over 0.4 m/s: {d:.2} s a minute sliding, {d:.2} stepping, {d:.2} in the takes\n", .{
        seconds_sliding.get(.slides),
        seconds_sliding.get(.steps),
        seconds_in_takes,
    });
    report.print("{d} steps, {d} of them because the leg reached no further\n", .{ steps_begun, steps_out_of_reach });
    try expect(steps_begun > 20);
    try expect(steps_out_of_reach > 0 and steps_out_of_reach < steps_begun / 2);
    try expect(seconds_sliding.get(.steps) < seconds_in_takes);
    try expect(seconds_sliding.get(.steps) < 0.75 * seconds_sliding.get(.slides));
}

test "a stretch that begins in the middle of a step: the foot comes down on its way, and is not dropped (4.7)" {
    const gpa: Allocator = testing_allocator;
    var bodies: TestBodyTakes = try .init(gpa);
    defer bodies.deinit(gpa);
    const database: *const Database = &bodies.database;
    var controller: Controller = try .init(gpa, database, .{});
    defer controller.deinit(gpa);
    const dt: f32 = 1.0 / 60.0;
    // steered until a foot is halfway through a step
    var stick: TestStick = .{ .random_state = 12345 };
    var halfway: ?usize = null;
    for (0..3600) |_| {
        _ = stick.step(dt);
        controller.step(database, &bodies.heap, stick.input, dt);
        for (controller.virtual_toes, 0..) |toe, side| {
            const is_halfway: bool = toe.is_a_step and @abs(toe.unlock_seconds_left - 0.175) < 0.01;
            if (is_halfway) {
                halfway = side;
            }
        }
        if (halfway != null) {
            break;
        }
    }
    const stepping: usize = halfway orelse return error.TestUnexpectedResult;
    const toe_at_first: VirtualToe = controller.virtual_toes[stepping];
    const lifted_at_first: f32 = toe_at_first.position[1] - toe_at_first.free_position[1];
    try expect(lifted_at_first > 0.035);
    controller.playStretch(database, .{
        .take = TestBodyTakes.fall,
        .first_frame = 30,
        .last_frame = 200,
        .at_the_end = .hold,
    });
    var lifted_before: f32 = lifted_at_first;
    for (0..22) |_| {
        controller.step(database, &bodies.heap, .{}, dt);
        for (controller.virtual_toes, 0..) |toe, side| {
            const lifted_now: f32 = toe.position[1] - toe.free_position[1];
            if (side != stepping) {
                try expect(@abs(lifted_now) < 1.0e-6);
                continue;
            }
            const comes_down_by: f32 = lifted_before - lifted_now;
            try expect(comes_down_by > -1.0e-6 and comes_down_by < 0.1 * lifted_at_first);
            lifted_before = lifted_now;
        }
    }
    try expect(@abs(lifted_before) < 1.0e-6);
}

test "a character steered for a minute goes and faces as it is asked to, its share of the way, and eases there" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testStarterDatabase(gpa, test_page_preparation);
    defer database.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    const dt: f32 = 1.0 / 60.0;
    const longest_change: f32 = 5.92 * dt;
    const step_count: usize = 3600;
    const shares = [_]f32{ 0, 0.5, 1 };
    var speeds_off: [shares.len]f64 = @splat(0);
    var facings_off: [shares.len]f64 = @splat(0);
    for (shares, &speeds_off, &facings_off) |share, *speed_off, *facing_off| {
        var controller: Controller = try .init(gpa, &database, .{
            .steering = .{ .velocity_share = share, .turning_share = share },
        });
        defer controller.deinit(gpa);
        var stick: TestStick = .{ .random_state = 12345 };
        // the virtual control as this test has it: toward the stick's velocity, by so much a step
        var control: Vec = splat(0);
        var added_before: Vec = splat(0);
        // over the steps where a toe stands in the takes and the character is steered on: how fast the toe's free place
        // goes along with what is added, and what it would be if it went all the way
        var goes_along: f64 = 0;
        var all_the_way: f64 = 0;
        // over the steps where the body goes 1.3 times as fast as in the takes, or faster: how fast a toe in the air
        // goes over the floor, and how fast it goes in the takes
        var swing: f64 = 0;
        var swing_in_the_takes: f64 = 0;
        for (0..step_count) |_| {
            _ = stick.step(dt);
            const asked: Vec = stick.input.velocity;
            const change: Vec = asked - control;
            const is_there: bool = length3(change) <= longest_change;
            control = if (is_there) asked else control + change * splat(longest_change / length3(change));
            const stood_at: Vec = controller.anchor_position;
            const yaw_before: f32 = controller.anchor_yaw;
            const toes_before: [2]VirtualToe = controller.virtual_toes;
            controller.step(&database, &heap, stick.input, dt);
            const velocity: Vec = (controller.anchor_position - stood_at) / splat(dt);
            try expect(length3(velocity - controller.anchor_velocity) < 2.0e-3);
            speed_off.* += length3(velocity - control) / step_count;
            const asked_yaw: f32 = yawOfDirectionYUpRad(stick.input.aim_direction);
            facing_off.* += @abs(wrapAngleRad(controller.anchor_yaw - asked_yaw)) / step_count;
            // what it goes beside its takes, which changes no faster than the virtual control does
            const added: Vec = velocity - rotateAboutYUp(controller.root_velocity, yaw_before);
            try expect(length3(added - added_before) < longest_change + 2.0e-3);
            added_before = added;
            const own_speed: f32 = length3(controller.root_velocity);
            const goes_faster: bool = own_speed > 0.5 and length3(velocity) > 1.3 * own_speed;
            for (controller.virtual_toes, toes_before, controller.toe_velocities) |toe, toe_before, toe_velocity| {
                const speed_in_the_takes: f32 = length3(overTheFloor(toe_velocity));
                const stands_in_the_takes: bool = speed_in_the_takes < 0.15;
                const is_steered_on: bool = length3(added) > 0.3;
                if (stands_in_the_takes and is_steered_on) {
                    const place_velocity: Vec = overTheFloor(toe.free_position - toe_before.free_position) / splat(dt);
                    goes_along += dot3(place_velocity, added);
                    all_the_way += dot3(added, added);
                }
                const is_in_the_air: bool = speed_in_the_takes > 1;
                const catches_up: bool = toe.unlock_seconds_left > 0 or toe_before.unlock_seconds_left > 0;
                if (goes_faster and is_in_the_air and !catches_up) {
                    swing += length3(overTheFloor(toe.position - toe_before.position)) / dt;
                    swing_in_the_takes += speed_in_the_takes;
                }
            }
        }
        const share_along: f64 = goes_along / @max(all_the_way, 1.0e-9);
        const swing_pace: f64 = swing / @max(swing_in_the_takes, 1.0e-9);
        report.print("steered {d:.1} of the way: {d:.3} m/s off the control, {d:.3} rad off; a toe that stands goes " ++
            "along with {d:.2} of it, one in the air {d:.3} times as fast as in the takes\n", .{
            share,
            speed_off.*,
            facing_off.*,
            share_along,
            swing_pace,
        });
        // the stride: what stands in the takes stands under him too, or nearly. Without it, it goes along with all of
        // it; and it never stands wholly, as the steering itself changes
        try expect(share_along < 0.5);
        // the pace: a foot in the air goes faster as the body does, 1.6 times. Without it, 1.1 times
        if (share > 0) {
            try expect(swing_pace > 1.3);
        }
        // put elsewhere it keeps nothing of it
        controller.startAt(&database, 0, 100);
        try expectEqual(@as(Vec, splat(0)), controller.steering_velocity);
        try expectEqual(DoubleSpring(f32).atRest(0), controller.steering_yaw_rate);
    }
    const half_the_way: f64 = speeds_off[1] / speeds_off[0];
    try expect(half_the_way > 0.4 and half_the_way < 0.6);
    try expect(speeds_off[2] < 0.15 * speeds_off[0]);
    try expect(facings_off[1] < 0.75 * facings_off[0]);
    try expect(facings_off[2] < 0.6 * facings_off[0]);
}

test "asked to go faster than its takes a character plays them faster, and turned right about its feet come with it" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testStarterDatabase(gpa, test_page_preparation);
    defer database.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    const dt: f32 = 1.0 / 60.0;
    const frames_a_way: usize = 120;
    const paces = [_]f32{ 1, 1.8 };
    // by how much its legs are too short for its toes at its speed, and how fast its takes play then; and how far
    // behind it, the way that it goes, both of its feet were
    var short_by: [paces.len]f32 = @splat(0);
    var plays_at: [paces.len]f32 = @splat(0);
    var most_behind: [paces.len]f32 = @splat(0);
    for (paces, &short_by, &plays_at, &most_behind) |most_pace, *short, *pace, *behind| {
        var controller: Controller = try .init(gpa, &database, .{
            .max_acceleration = 30,
            .steering = .{ .velocity_share = 1, .turning_share = 1, .most_pace = most_pace },
        });
        defer controller.deinit(gpa);
        var frames_at_its_speed: u32 = 0;
        // to and fro, two seconds each way
        for (0..15 * frames_a_way) |frame| {
            const goes_back: bool = (frame / frames_a_way) % 2 == 1;
            const way: Vec = vec(0, 0, if (goes_back) -1 else 1);
            const asked: ControlInput = .{ .velocity = way * splat(6.2), .aim_direction = way };
            const stood_at: Vec = controller.anchor_position;
            controller.step(&database, &heap, asked, dt);
            const velocity: Vec = (controller.anchor_position - stood_at) / splat(dt);
            try expect(length3(velocity - controller.anchor_velocity) < 5.0e-3);
            const toes: [2]VirtualToe = controller.virtual_toes;
            const left_is_behind_by: f32 = dot3(controller.anchor_position - toes[0].position, way);
            const right_is_behind_by: f32 = dot3(controller.anchor_position - toes[1].position, way);
            const both_are_behind_by: f32 = @min(left_is_behind_by, right_is_behind_by);
            behind.* = @max(behind.*, both_are_behind_by);
            const is_at_its_speed: bool = frame % frames_a_way >= frames_a_way / 2;
            if (is_at_its_speed) {
                try expect(length3(velocity - asked.velocity) < 0.05);
                short.* += @max(toes[0].leg_short_by, toes[1].leg_short_by);
                pace.* += controller.pace;
                frames_at_its_speed += 1;
            }
        }
        short.* /= _f32(frames_at_its_speed);
        pace.* /= _f32(frames_at_its_speed);
        report.print("at most {d:.1} times as fast as captured, at its speed {d:.2}: its legs {d:.2} m too short; " ++
            "turned about, both feet up to {d:.2} m behind it\n", .{ most_pace, pace.*, short.*, behind.* });
    }
    try expect(plays_at[0] == 1 and plays_at[1] > 1.1);
    try expect(short_by[1] < 0.7 * short_by[0]);
    try expect(most_behind[1] < 0.6 * most_behind[0]);
}

/// A sole 26 cm long and 8 wide that points along z, its middle at `middle`.
fn testSole(middle: Vec) [4]Vec {
    var corners: [4]Vec = undefined;
    const places: [4][2]f32 = .{ .{ -0.04, -0.13 }, .{ 0.04, -0.13 }, .{ -0.04, 0.13 }, .{ 0.04, 0.13 } };
    for (&corners, places) |*corner, place| {
        corner.* = middle + vec(place[0], 0, place[1]);
    }
    return corners;
}

test "the push on a body: from where under its foot it takes to go as asked, or from the sole's edge, and what helps" {
    const stiffness: f32 = 10;
    const most: f32 = 6;
    const sole: [4]Vec = testSole(vec(2, 0, 3));
    const centre: Vec = vec(2, 0, 3.05);
    const near: f32 = 1.0e-5;
    // 0.1 m behind the centre is under the sole: so it is pushed just as asked, with no help though there would be some
    const forward: Vec = vec(0, 0, 1);
    const as_asked: Push = .toward(forward, centre, stiffness, &sole, 0.3, most);
    try expect(length3(as_asked.acceleration - forward) < near and length3(as_asked.help) < near);
    // 0.4 m behind it is not: the heel's end, 0.18 m behind, gives 1.8 m/s^2 of the 4, and a tenth of the weight 0.98
    const hard: Vec = vec(0, 0, 4);
    const from_the_heel: Push = .toward(hard, centre, stiffness, &sole, 0, most);
    try expect(length3(from_the_heel.acceleration - vec(0, 0, 1.8)) < near and length3(from_the_heel.help) == 0);
    const helped: Push = .toward(hard, centre, stiffness, &sole, 0.1, most);
    try expect(length3(helped.acceleration - vec(0, 0, 1.8 + 0.981)) < near);
    try expect(length3(helped.help - vec(0, 0, 0.1)) < near);
    // a body beside its foot goes on falling away from it, whatever it is asked
    const falling: Push = .toward(vec(-3, 0, 0), centre + vec(0.3, 0, 0), stiffness, &sole, 0, most);
    try expect(length3(falling.acceleration - vec(2.6, 0, 0)) < near);
    // no more than so much is asked for, and in the air only the hand gives any
    const far_too_hard: Push = .toward(vec(0, 0, 90), centre, stiffness, &.{}, 1, most);
    try expect(length3(far_too_hard.acceleration - vec(0, 0, most)) < near);
    const in_the_air: Push = .toward(hard, centre, stiffness, &.{}, 0.1, most);
    try expect(length3(in_the_air.acceleration - vec(0, 0, 0.981)) < near);
}

test "a body over the foot that the step law sets down goes as it is asked to by the time that the next one lands" {
    // a captured step, and a body that comes to it slower, aslant, and is to go on another way than it did
    const next: NextStep = .{
        .seconds = 0.1,
        .stand_seconds = 0.6,
        .centre_velocity = vec(0.15, 0, 1.3),
        .place = vec(0.08, 0, 0.3),
        .step_seconds = 0.5,
        .velocity_after = vec(-0.1, 0, 1.4),
        .stiffness = 10.3,
    };
    const yaw: f32 = 0.7;
    const arriving: Vec = vec(-0.3, 0, 0.9);
    const asked: Vec = vec(0.4, 0, 0.5);
    const further: Vec = next.furtherFor(arriving, asked, yaw, 10);
    // the two of them over their feet, a thousandth of the step at a time, each from where its foot lands
    const step_count: usize = 1000;
    const dt: f32 = next.step_seconds / _f32(step_count);
    const own_place: Vec = rotateAboutYUp(next.place, yaw);
    var places: [2]Vec = @splat(splat(0));
    var velocities: [2]Vec = .{ rotateAboutYUp(next.centre_velocity, yaw), arriving };
    for (0..step_count) |_| {
        for (&places, &velocities, [2]Vec{ own_place, own_place + further }) |*place, *velocity, foot| {
            const halfway: Vec = place.* + velocity.* * splat(dt / 2);
            velocity.* += (halfway - foot) * splat(next.stiffness * dt);
            place.* = halfway + velocity.* * splat(dt / 2);
        }
    }
    // as much faster than the captured body as it was to be
    const faster: Vec = velocities[1] - velocities[0];
    const to_be_faster: Vec = asked - rotateAboutYUp(next.velocity_after, yaw);
    try expect(length3(faster - to_be_faster) < 2.0e-3);
    // a foot is set down no further off than it reaches
    const held: Vec = next.furtherFor(vec(0, 0, 9), asked, yaw, 0.5);
    try expect(@abs(length3(own_place + held) - 0.5) < 1.0e-4);
}

test "the heel of a foot that pushes goes up about its toe by just as much as its leg needs" {
    // the toe on the floor, the ankle behind it and over it, the thigh joint a step ahead of both, and a bit aside
    const to_ankle: Vec = vec(0.01, 0.07, -0.14);
    const to_thigh: Vec = vec(0.1, 0.8, 0.45);
    const pitch_axis: Vec = safeNormalize3(vec(-to_ankle[2], 0, to_ankle[0]), vec(1, 0, 0));
    const reach: f32 = 0.79;
    try expect(length3(to_thigh - to_ankle) > reach + 0.1);
    const lift: f32 = heelLiftToReach(to_ankle, to_thigh, pitch_axis, reach);
    const lifted_ankle: Vec = rotate(quatFromNormAxisAngle(pitch_axis, lift), to_ankle);
    try expect(lift > 0.3 and lift < 1.5);
    try expect(lifted_ankle[1] > to_ankle[1]);
    try expect(@abs(length3(to_thigh - lifted_ankle) - reach) < 1.0e-4);
    // a leg that reaches it needs none
    try expectEqual(@as(f32, 0), heelLiftToReach(to_ankle, vec(0.1, 0.7, 0.1), pitch_axis, reach));
}

/// COULD A BODY MOVE SO? A character's own pose read from outside, step after step: where the floor would have to push
/// it for its centre of mass to go as it does, and how far that is from under the feet that are down.
const TestPushes = struct {
    /// The last steps: where the centre of mass was, the corners of the feet that were down, and the helping hand.
    centres: [span]Vec = @splat(splat(0)),
    corners: [span][8]Vec = undefined,
    corner_counts: [span]usize = @splat(0),
    helps: [span]Vec = @splat(splat(0)),
    seen: usize = 0,
    pushes: usize = 0,
    impossible: usize = 0,

    /// 0.1 s each way, at 60 steps a second.
    const half_span: usize = 6;
    const span: usize = 2 * half_span + 1;

    fn see(
        pushes: *TestPushes,
        controller: *const Controller,
        prepared: PreparedTake,
        dt: f32,
    ) void {
        const last: usize = span - 1;
        copyForwards(Vec, pushes.centres[0..last], pushes.centres[1..]);
        copyForwards([8]Vec, pushes.corners[0..last], pushes.corners[1..]);
        copyForwards(usize, pushes.corner_counts[0..last], pushes.corner_counts[1..]);
        copyForwards(Vec, pushes.helps[0..last], pushes.helps[1..]);
        pushes.centres[last] = centreOfMass(prepared.parts, controller.global_positions, controller.global_rotations);
        pushes.helps[last] = controller.help;
        pushes.corner_counts[last] = 0;
        const down_metres: f32 = 0.025;
        for (prepared.roles.legs, 0..) |leg, side| {
            const toe_height: f32 = controller.global_positions[leg.toe][1];
            const toe_is_down: bool = toe_height < prepared.standing_toe_height + down_metres;
            const ankle: Vec = controller.global_positions[leg.foot];
            const heel_is_down: bool = ankle[1] < prepared.standing_ankle_height + down_metres;
            if (toe_is_down or heel_is_down) {
                const count: usize = pushes.corner_counts[last];
                pushes.corners[last][count..][0..4].* = controller.soleOf(prepared, side);
                pushes.corner_counts[last] = count + 4;
            }
        }
        pushes.seen += 1;
        const middle: usize = half_span;
        const gives_nothing: bool = pushes.seen < span or pushes.corner_counts[middle] == 0;
        if (gives_nothing) {
            return;
        }
        const seconds: f32 = _f32(half_span) * dt;
        const centre: Vec = pushes.centres[middle];
        const change: Vec = pushes.centres[0] - splat(2) * centre + pushes.centres[last];
        const acceleration: Vec = change / splat(seconds * seconds) - pushes.helps[middle] * splat(gravity);
        const push: f32 = gravity + acceleration[1];
        if (push < 0.3 * gravity) {
            return;
        }
        const pushed_at: Vec = overTheFloor(centre - acceleration * splat(centre[1] / push));
        const corners: []const Vec = pushes.corners[middle][0..pushes.corner_counts[middle]];
        const outside: f32 = length3(pushed_at - nearestUnderFeet(corners, pushed_at));
        pushes.pushes += 1;
        pushes.impossible += @intFromBool(outside > 0.1);
    }

    fn impossibleShare(pushes: TestPushes) f64 {
        return _f64(pushes.impossible) / _f64(@max(pushes.pushes, 1));
    }
};

test "a character that keeps its balance goes as its feet can push it, where one that does not goes as no body could" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testStarterDatabase(gpa, test_page_preparation);
    defer database.deinit(gpa);
    const prepared: PreparedTake = database.takes.items[0];
    const dt: f32 = 1.0 / 60.0;
    const step_count: usize = 5400;
    const balances = [_]BalanceSettings{
        .{},
        .{ .is_on = true, .help_share = 0 },
        .{ .is_on = true, .help_share = 0, .help_share_per_speed = 0.1 },
    };
    var impossible: [balances.len]f64 = undefined;
    var speeds_off: [balances.len]f64 = @splat(0);
    for (balances, &impossible, &speeds_off) |balance, *share, *speed_off| {
        var features: FeatureSettings = .{};
        features.weights[@backingInt(FeatureKind.support)] = if (balance.is_on) balance.support_weight else 0;
        try database.rebuild(gpa, features);
        var heap: SearchHeap = try database.makeSearchHeap(gpa);
        defer heap.deinit(gpa);
        var controller: Controller = try .init(gpa, &database, .{
            .steering = .{ .velocity_share = 1, .turning_share = 1 },
            .balance = balance,
        });
        defer controller.deinit(gpa);
        var stick: TestStick = .{ .random_state = 12345 };
        var pushes: TestPushes = .{};
        var held_seconds: f32 = 0;
        var settled_steps: usize = 0;
        for (0..step_count) |step_index| {
            const is_held_another_way: bool = stick.step(dt);
            held_seconds = if (is_held_another_way) 0 else held_seconds + dt;
            const stood_at: Vec = controller.anchor_position;
            controller.step(&database, &heap, stick.input, dt);
            pushes.see(&controller, prepared, dt);
            const has_settled: bool = held_seconds > 1.5;
            if (has_settled) {
                settled_steps += 1;
                speed_off.* += length3((controller.anchor_position - stood_at) / splat(dt) - stick.input.velocity);
            }
            const has_begun: bool = step_index > 2;
            if (balance.is_on and has_begun) {
                // the pose stands where its centre of mass goes, and the help is no more than it may be
                const places: []const Vec = controller.global_positions;
                const centre: Vec = centreOfMass(prepared.parts, places, controller.global_rotations);
                try expect(length3(overTheFloor(centre) - controller.centre_position) < 0.02);
                try expect(length3(controller.help) <= balance.help_share + balance.help_share_per_speed * 9);
            }
        }
        share.* = pushes.impossibleShare();
        speed_off.* /= @floatFromInt(@max(settled_steps, 1));
        report.print("balance {}, help {d:.2} for each m/s: {d:.1} % of the pushes no body could take; {d:.2} m/s " ++
            "off the speed asked after 1.5 s\n", .{
            balance.is_on,
            balance.help_share_per_speed,
            100 * share.*,
            speed_off.*,
        });
    }
    // 44 %, 12 % and 9 % of them. The captured runs themselves read 13 to 34 %, by the moments when a foot comes down
    // or leaves the floor and hardly pushes.
    try expect(impossible[0] > 0.35 and impossible[1] < 0.15 and impossible[2] < 0.12);
    // with a hand he is nearly as fast as he is asked to be: 0.17 m/s off, 0.38 without
    try expect(speeds_off[1] < 0.5 and speeds_off[2] < 0.25);
}

test "a character that keeps its balance speeds up by as much as the balance says, or else as its virtual control" {
    // Standing, asked to run at 4 m/s within 0.2 s: 20 m/s^2, held to the most. The helping hand, all of its weight
    // here, gives what its feet cannot, so that it speeds up by just as much as it is asked to.
    const gpa: Allocator = testing_allocator;
    var database: Database = try testStarterDatabase(gpa, test_page_preparation);
    defer database.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    const dt: f32 = 1.0 / 60.0;
    const settings: ControllerSettings = .{};
    const mosts = [_]?f32{ null, 2, 9 };
    for (mosts) |most_acceleration| {
        var controller: Controller = try .init(gpa, &database, .{
            .steering = .{ .velocity_share = 1, .turning_share = 1 },
            .balance = .{ .is_on = true, .help_share = 1, .most_acceleration = most_acceleration },
        });
        defer controller.deinit(gpa);
        for (0..30) |_| {
            controller.step(&database, &heap, .{}, dt);
        }
        controller.step(&database, &heap, .{ .velocity = vec(0, 0, 4) }, dt);
        const expected: f32 = most_acceleration orelse settings.max_acceleration;
        try expectApproxEqAbs(expected, length3(controller.centre_push), 1.0e-3);
    }
}

test "the turning that the steering adds, by hand: the shorter way, no faster than an aim turns, and its share" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testWalkDatabase(gpa, test_page_preparation);
    defer database.deinit(gpa);
    var controller: Controller = try .init(gpa, &database, .{ .steering = .{ .turning_share = 0.5 } });
    defer controller.deinit(gpa);
    const Case = struct { stands_at: f32, asked: ?f32, own_yaw_rate: f32, expected: f32 };
    const cases = [_]Case{
        // 0.1 rad to go in a quarter of a second is 0.4 rad/s, of which the takes turn 0.1
        .{ .stands_at = 0.2, .asked = 0.3, .own_yaw_rate = 0.1, .expected = 0.15 },
        // from 2.6 to -2.6 is 1.0831853 rad on, not 5.2 back
        .{ .stands_at = 2.6, .asked = -2.6, .own_yaw_rate = 0, .expected = 2.1663706 },
        // 2 rad to go would be 8 rad/s; the most is half a turn in half a second
        .{ .stands_at = 0, .asked = -2, .own_yaw_rate = 1, .expected = -3.6415927 },
        // nobody asks: it is left to its takes
        .{ .stands_at = 1, .asked = null, .own_yaw_rate = 1, .expected = 0 },
    };
    for (cases) |case| {
        controller.anchor_yaw = case.stands_at;
        const aim: Vec = if (case.asked) |yaw| vec(sinRad(yaw), 0, cosRad(yaw)) else splat(0);
        for (0..120) |_| {
            controller.steer(&database, .{ .aim_direction = aim }, splat(0), case.own_yaw_rate, 1.0 / 60.0);
        }
        try expectApproxEqAbs(case.expected, controller.steering_yaw_rate.value, 1.0e-4);
        try expectEqual(@as(Vec, splat(0)), controller.steering_velocity);
    }
}

test "one who aims with his right hand is turned by that aim, by hand, and one who aims with his hips by his anchor" {
    const gpa: Allocator = testing_allocator;
    var roled: RoledTake = try testRoledTakeOf(gpa, assets.aiming_cut_bvh.bytes(), 100);
    defer roled.deinit(gpa);
    const roles: TakeRoles = roled.roles;
    const Case = struct { aim_from: AimSource, expected: f32 };
    for ([_]Case{
        // asked to face 0.9, his hand held out at 0.7 and his anchor at 0.1: half of 0.2 rad, or of 0.8, in a quarter
        // of a second
        .{ .aim_from = .head_to_right_hand, .expected = 0.4 },
        .{ .aim_from = .hips, .expected = 1.6 },
    }) |case| {
        var database: Database = .{ .features = .{} };
        defer database.deinit(gpa);
        const preparation: TakePreparation = .{ .anchor = .steady(.hips), .aim_from = case.aim_from };
        var prepared: PreparedTake = try prepareTake(gpa, roled.take, roles, preparation);
        database.addTake(gpa, prepared) catch |err| {
            prepared.deinit(gpa);
            return err;
        };
        var controller: Controller = try .init(gpa, &database, .{ .steering = .{ .turning_share = 0.5 } });
        defer controller.deinit(gpa);
        controller.anchor_yaw = 0.1;
        const head: Vec = vec(0, 1.6, 0);
        controller.global_positions[roles.head] = head;
        controller.global_positions[roles.hands[1].?] = head + vec(sinRad(0.7), -0.3, cosRad(0.7));
        const input: ControlInput = .{ .aim_direction = vec(sinRad(0.9), 0, cosRad(0.9)) };
        for (0..120) |_| {
            controller.steer(&database, input, splat(0), 0, 1.0 / 60.0);
        }
        try expectApproxEqAbs(case.expected, controller.steering_yaw_rate.value, 1.0e-4);
    }
}

test "a take played back, or shown at random, is not steered, whatever the steering is set to" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testWalkDatabase(gpa, test_page_preparation);
    defer database.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    const whole: SteeringSettings = .{ .velocity_share = 1, .turning_share = 1 };
    for ([_]ControlMode{ .playback, .random_switch }) |mode| {
        var unsteered: Controller = try .init(gpa, &database, .{ .mode = mode });
        defer unsteered.deinit(gpa);
        var controller: Controller = try .init(gpa, &database, .{ .mode = mode, .steering = whole });
        defer controller.deinit(gpa);
        var way: f32 = 0;
        for (0..300) |step_index| {
            const dt: f32 = 1.0 / 60.0;
            const input: ControlInput = testSteeringInput(_f32(step_index) * dt);
            unsteered.step(&database, &heap, input, dt);
            controller.step(&database, &heap, input, dt);
            try expect(testSameBits(Vec, unsteered.global_positions, controller.global_positions));
            way += length3(controller.anchor_velocity) * dt;
        }
        report.print("{s}, not steered: {d:.2} m gone\n", .{ @tagName(mode), way });
        try expect(way > 1);
    }
}

test "a stretch is not steered: what was added has gone when it has come in, and it goes the capture's way" {
    const gpa: Allocator = testing_allocator;
    var database: Database = try testTablesDatabase(gpa);
    defer database.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var controller: Controller = try .init(gpa, &database, .{
        .steering = .{ .velocity_share = 1, .turning_share = 1 },
    });
    defer controller.deinit(gpa);
    const run: PreparedTake = database.takes.items[2];
    const dt: f32 = run.frame_seconds;
    // asked for more than a walk has, so that much is added
    const input: ControlInput = .{ .velocity = vec(0, 0, 3), .aim_direction = vec(1, 0, 0) };
    for (0..120) |_| {
        controller.step(&database, &heap, input, dt);
    }
    try expect(length3(controller.steering_velocity) > 0.5);
    controller.playStretch(&database, .{ .take = 2, .first_frame = 480, .last_frame = 630, .blend_seconds = 0.25 });
    const has_come_in_at: usize = 570;
    for (480..has_come_in_at) |_| {
        controller.step(&database, &heap, input, dt);
    }
    try expectEqual(@as(Vec, splat(0)), controller.steering_velocity);
    const stood_at: Vec = controller.anchor_position;
    const turned: f32 = controller.anchor_yaw - run.anchor.yaws[has_come_in_at];
    for (has_come_in_at + 1..631) |frame| {
        controller.step(&database, &heap, input, dt);
        const captured_way: Vec = run.anchor.positions[frame] - run.anchor.positions[has_come_in_at];
        const way: Vec = controller.anchor_position - stood_at;
        try expect(length3(way - rotateAboutYUp(captured_way, turned)) < 1.0e-4);
        try expect(@abs(wrapAngleRad(controller.anchor_yaw - run.anchor.yaws[frame] - turned)) < 1.0e-4);
    }
}

test "a foot that stands in the takes stands under a steered character, and its toes go as fast as it does" {
    const own_velocity: Vec = vec(0.3, 0, 1.4);
    const steering_velocity: Vec = vec(0.5, 0, -0.4);
    // it goes back from the anchor as fast as the takes carry that on, and both velocities do carry it on
    const ahead_at_first: Vec = vec(0.05, 0, 0.35);
    const stood_at: Vec = ahead_at_first + steeredFurther(ahead_at_first, own_velocity, steering_velocity);
    for (1..6) |tenths| {
        const seconds: Vec = splat(0.1 * _f32(tenths));
        const from_anchor: Vec = ahead_at_first - own_velocity * seconds;
        const anchor: Vec = (own_velocity + steering_velocity) * seconds;
        const further: Vec = steeredFurther(from_anchor, own_velocity, steering_velocity);
        try expect(length3(anchor + from_anchor + further - stood_at) < 1.0e-6);
    }
    // not steered it is where the takes have it, to the bit, and so it is under one who stands in them
    try expectEqual(@as(Vec, splat(0)), steeredFurther(ahead_at_first, own_velocity, splat(0)));
    try expectEqual(@as(Vec, splat(0)), steeredFurther(ahead_at_first, splat(0), steering_velocity));
    // half as fast again, half as fast, straight on instead of aside, as fast; and twice at most
    const ahead: Vec = vec(0, 0, 1.6);
    try expectApproxEqAbs(@as(f32, 1.5), steeredPace(ahead, vec(0, 0, 0.8)), 1.0e-6);
    try expectApproxEqAbs(@as(f32, 0.5), steeredPace(ahead, vec(0, 0, -0.8)), 1.0e-6);
    try expectApproxEqAbs(@as(f32, 1.25), steeredPace(ahead, vec(1.2, 0, 0)), 1.0e-6);
    try expectEqual(@as(f32, 1), steeredPace(ahead, splat(0)));
    try expectEqual(@as(f32, 1), steeredPace(splat(0), splat(0)));
    try expectEqual(@as(f32, 2), steeredPace(splat(0), vec(0, 0, 3)));
}

test "a toe goes as many times as fast as in the takes as the pace of a steered character says, by hand" {
    const dt: f32 = 1.0 / 60.0;
    // the left toe at 2 m/s in the takes, far behind its place, and the right one still: it may go at 1.3 times that,
    // which is 0.6 m/s too much, and is slowed by 0.6^2 (3 - 2 * 0.6) of it
    const speed_alone: f32 = 2 * 1.3 - 0.6 * 0.648;
    for ([_]f32{ 1, 1.5, 2 }) |pace| {
        var toes: [2]VirtualToe = @splat(.{});
        toes[0].free_position = vec(0, 0, 1);
        moveVirtualToes(&toes, .{
            .speeds = .{ 2, 0 },
            .places_ahead = .{ vec(0, 0, 2), splat(0) },
            .speed_difference = 2,
            .pace = pace,
        }, .{ .left_behind = .stays }, dt);
        try expectApproxEqAbs(pace * speed_alone, toes[0].position[2] / dt, 1.0e-3);
        try expect(length3(toes[1].position) < 1.0e-6);
    }
}

// ---- MIRROR IMAGES (idea 12 of the better plan): a capture played and found with its left side for its right -------

/// `vector` across the plane x = 0.
fn testAcross(vector: Vec) Vec {
    return vector * vec(-1, 1, 1);
}

/// The joint across from `joint`: the one whose name has "Left" for its "Right", or "Right" for its "Left"; the joint
/// itself where it has neither.
fn testPartnerOf(gpa: Allocator, skeleton: character_flow.Skeleton, joint: usize) !usize {
    const name: []const u8 = skeleton.names[joint];
    for ([_][2][]const u8{ .{ "Left", "Right" }, .{ "Right", "Left" } }) |sides| {
        const side_at: usize = indexOf(u8, name, sides[0]) orelse continue;
        const rest: []const u8 = name[side_at + sides[0].len ..];
        const across: []u8 = try allocPrint(gpa, "{s}{s}{s}", .{ name[0..side_at], sides[1], rest });
        defer gpa.free(across);
        return skeleton.jointNamed(across) orelse error.NoPartner;
    }
    return joint;
}

/// A CAPTURE ON A BODY WHOSE TWO SIDES ARE ALIKE: `bytes` on Geno, each joint of the right side put where the mirror
/// has its partner's, the spine's in the middle, and the right knee's axis the left one's image. As Geno was measured
/// they differ, a hand's place by 19 mm.
fn testEvenTakeOf(gpa: Allocator, bytes: []const u8) !RoledTake {
    var roled: RoledTake = try testRoledTakeOf(gpa, bytes, 100);
    errdefer roled.deinit(gpa);
    const take: character_flow.Take = roled.take;
    const offsets: []Vec = take.skeleton.offsets;
    for (1..take.skeleton.jointCount()) |joint| {
        const partner: usize = try testPartnerOf(gpa, take.skeleton, joint);
        const is_on_the_right: bool = indexOf(u8, take.skeleton.names[joint], "Right") != null;
        if (partner == joint) {
            offsets[joint] = offsets[joint] * vec(0, 1, 1);
        } else if (is_on_the_right) {
            offsets[joint] = testAcross(offsets[partner]);
        }
    }
    for (0..take.frame_count) |frame| {
        for (offsets[1..], 1..) |offset, joint| {
            take.local_positions[take.at(frame, joint)] = offset;
        }
    }
    // an axis keeps its way across the mirror, and turns the rest of it round
    roled.roles.legs[1].knee_axis = roled.roles.legs[0].knee_axis * vec(1, -1, -1);
    return roled;
}

test "a take's mirror image, read from its own rows, is the take mirrored first: its rows, and what is searched (D24)" {
    const gpa: Allocator = testing_allocator;
    var walk: RoledTake = try testEvenTakeOf(gpa, assets.walk_bvh.bytes());
    defer walk.deinit(gpa);
    var prepared: PreparedTake = try prepareTake(gpa, walk.take, walk.roles, test_page_preparation);
    defer prepared.deinit(gpa);
    try expect(prepared.row_mirror != null);
    // the robots' own way of mirroring a take, which turns every joint's x axis round, as Geno's have it
    var mirrored_walk: character_flow.Take = try character_flow.mirrorTake(gpa, walk.take);
    defer mirrored_walk.deinit(gpa);
    var mirrored: PreparedTake = try prepareTake(gpa, mirrored_walk, walk.roles, test_page_preparation);
    defer mirrored.deinit(gpa);
    // every kind of number, those too that the character does not search by
    const features: FeatureSettings = .{ .weights = @splat(1) };
    const feature_width: usize = features.rowWidth();
    const joint_count: usize = prepared.skeleton.jointCount();
    // how much a push from aside speeds a body up is about ten times as large a number as the others
    const stiffness_column: usize = 6 * joint_count + segment_stiffness_column;
    var largest_gap: f32 = 0;
    var largest_stiffness_gap: f32 = 0;
    var largest_feature_gap: f32 = 0;
    for (0..prepared.frame_count) |frame| {
        const image: RowPlace = .of(prepared, .{ .first_frame = frame, .mirrored = true }, 0);
        const row: RowPlace = .of(mirrored, .{ .first_frame = frame }, 0);
        for (0..segmentRowWidth(joint_count)) |column| {
            const gap: f32 = @abs(image.number(column) - row.number(column));
            const is_the_stiffness: bool = column == stiffness_column;
            const largest: *f32 = if (is_the_stiffness) &largest_stiffness_gap else &largest_gap;
            largest.* = @max(largest.*, gap);
        }
        var image_features: [max_row_width]f32 = undefined;
        var row_features: [max_row_width]f32 = undefined;
        writeFeatureRow(
            features,
            featureInputsOfFrame(prepared, features, frame).mirrored(),
            image_features[0..feature_width],
        );
        writeFeatureRow(features, featureInputsOfFrame(mirrored, features, frame), row_features[0..feature_width]);
        for (image_features[0..feature_width], row_features[0..feature_width]) |of_the_image, of_the_row| {
            largest_feature_gap = @max(largest_feature_gap, @abs(of_the_image - of_the_row));
        }
    }
    report.print("the walk's rows in the mirror: {e} from the mirrored walk's at most, its stiffness {e}, its " ++
        "features {e}\n", .{ largest_gap, largest_stiffness_gap, largest_feature_gap });
    try expect(largest_gap < 1.0e-3);
    try expect(largest_stiffness_gap < 1.0e-2);
    try expect(largest_feature_gap < 1.0e-3);
}

test "in the mirror each joint stands where its partner does across from it: Geno, and LAFAN1's own skeleton (D24)" {
    const gpa: Allocator = testing_allocator;
    const Capture = struct { bytes: []const u8, most_apart: f32 };
    const captures = [_]Capture{
        // its bones along x, so that the mirror turns their z round
        .{ .bytes = assets.walk1_subject5_cut_bvh.bytes(), .most_apart = 1.0e-5 },
        // two sides that were measured, no bone's end more than 19 mm from its partner's, joint upon joint
        .{ .bytes = assets.walk_bvh.bytes(), .most_apart = 0.03 },
    };
    for (captures) |capture| {
        var roled: RoledTake = try testRoledTakeOf(gpa, capture.bytes, 100);
        defer roled.deinit(gpa);
        var prepared: PreparedTake = try prepareTake(gpa, roled.take, roled.roles, test_page_preparation);
        defer prepared.deinit(gpa);
        try expect(prepared.row_mirror != null);
        const joint_count: usize = prepared.skeleton.jointCount();
        const local_positions: []Vec = try gpa.dupe(Vec, prepared.skeleton.offsets);
        defer gpa.free(local_positions);
        const local_rotations: []Quat = try gpa.alloc(Quat, joint_count);
        defer gpa.free(local_rotations);
        const global_rotations: []Quat = try gpa.alloc(Quat, joint_count);
        defer gpa.free(global_rotations);
        var places: [2][]Vec = undefined;
        for (&places) |*of_the_pose| {
            of_the_pose.* = try gpa.alloc(Vec, joint_count);
        }
        defer {
            for (places) |of_the_pose| {
                gpa.free(of_the_pose);
            }
        }
        var furthest: f32 = 0;
        for (0..prepared.frame_count) |frame| {
            // the pose as it was captured, and in the mirror, each seen from its anchor
            for (places, [_]bool{ false, true }) |of_the_pose, is_mirrored| {
                const row: RowPlace = .of(prepared, .{ .first_frame = frame, .mirrored = is_mirrored }, 0);
                local_positions[0] = row.vector(6 * joint_count + segment_root_position_column);
                for (local_rotations, 0..) |*rotation, joint| {
                    rotation.* = fromTwoAxis(row.axes(joint));
                }
                character_flow.forwardKinematics(
                    prepared.skeleton.parents,
                    local_positions,
                    local_rotations,
                    of_the_pose,
                    global_rotations,
                );
            }
            for (places[1], 0..) |in_the_mirror, joint| {
                const partner: usize = try testPartnerOf(gpa, prepared.skeleton, joint);
                furthest = @max(furthest, length3(in_the_mirror - testAcross(places[0][partner])));
            }
        }
        report.print("a joint in the mirror: {e} m from across its partner's place at most\n", .{furthest});
        try expect(furthest < capture.most_apart);
    }
}

test "a search among the mirror images too finds what a brute force over the takes and their images finds (D24)" {
    const gpa: Allocator = testing_allocator;
    var walk: RoledTake = try testEvenTakeOf(gpa, assets.walk_bvh.bytes());
    defer walk.deinit(gpa);
    var mirrored_walk: character_flow.Take = try character_flow.mirrorTake(gpa, walk.take);
    defer mirrored_walk.deinit(gpa);
    var mirrored: PreparedTake = try prepareTake(gpa, mirrored_walk, walk.roles, test_page_preparation);
    defer mirrored.deinit(gpa);
    var database: Database = .{ .features = .{} };
    defer database.deinit(gpa);
    var prepared: PreparedTake = try prepareTake(gpa, walk.take, walk.roles, test_page_preparation);
    database.addTake(gpa, prepared) catch |err| {
        prepared.deinit(gpa);
        return err;
    };
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    const features: FeatureSettings = database.features;
    const table: *const SearchTable = database.searchTable(0);
    const width: usize = table.width;
    // the rows of the mirrored walk itself, made comparable by the table's own scales
    const image_rows: []f32 = try gpa.alloc(f32, mirrored.frame_count * width);
    defer gpa.free(image_rows);
    writeFeatureRowsOfTake(mirrored, features, image_rows);
    for (0..mirrored.frame_count) |frame| {
        const image_row: []f32 = image_rows[frame * width ..][0..width];
        var raw: [max_row_width]f32 = undefined;
        @memcpy(raw[0..width], image_row);
        table.normalisation.normaliseRow(features, raw[0..width], image_row);
    }
    var random_state: u64 = 7;
    var mirrored_count: usize = 0;
    const query_count: usize = 60;
    for (0..query_count) |query_index| {
        // standing as the walk does at a frame, and asked to go some other way than it goes
        const own_frame: usize = 80 + 18 * query_index;
        var inputs: FeatureInputs = featureInputsOfFrame(database.takes.items[0], features, own_frame);
        const way: f32 = 2 * pi * testNextRandom(&random_state);
        for (&inputs.future_velocities, &inputs.future_aim_directions) |*velocity, *aim| {
            aim.* = vec(sinRad(way), 0, cosRad(way));
            velocity.* = aim.* * splat(1.3);
        }
        var query: [max_row_width]f32 = undefined;
        var normalised_query: [max_row_width]f32 = undefined;
        const found: SearchResult = table.searchFor(
            &heap,
            features,
            inputs,
            true,
            query[0..width],
            normalised_query[0..width],
        ) orelse return error.TestUnexpectedResult;
        var least: f32 = floatMax(f32);
        var nearest: TakeFrame = undefined;
        for (table.frames, 0..) |take_frame, row_index| {
            const own_row: []const f32 = table.rows[row_index * width ..][0..width];
            const image_row: []const f32 = image_rows[take_frame.frame * width ..][0..width];
            for ([_][]const f32{ own_row, image_row }, [_]bool{ false, true }) |row, is_mirrored| {
                var squared_distance: f32 = 0;
                for (row, normalised_query[0..width]) |number, wanted| {
                    squared_distance += (number - wanted) * (number - wanted);
                }
                if (squared_distance < least) {
                    least = squared_distance;
                    nearest = .{ .take = take_frame.take, .frame = take_frame.frame, .mirrored = is_mirrored };
                }
            }
        }
        try expectEqual(nearest, found.take_frame);
        try expectApproxEqAbs(least, found.squared_distance, 1.0e-3 * least);
        mirrored_count += if (found.take_frame.mirrored) 1 else 0;
        // and without the images it is the search it was
        const as_captured: SearchResult = table.searchFor(
            &heap,
            features,
            inputs,
            false,
            query[0..width],
            normalised_query[0..width],
        ) orelse return error.TestUnexpectedResult;
        const plain: SearchResult = table.search(&heap, normalised_query[0..width], .{}) orelse
            return error.TestUnexpectedResult;
        try expectEqual(plain, as_captured);
    }
    report.print("of {d} searches {d} found a mirror image\n", .{ query_count, mirrored_count });
    try expect(mirrored_count > query_count / 4 and mirrored_count < 3 * query_count / 4);
}

/// Whether `joint` is a thigh, or hangs from one.
fn testIsInALeg(
    skeleton: character_flow.Skeleton,
    legs: [2]LegJoints,
    joint: usize,
) bool {
    var up_from_it: i32 = _i32(joint);
    while (up_from_it >= 0) : (up_from_it = skeleton.parents[_usize(up_from_it)]) {
        const is_a_thigh: bool = _usize(up_from_it) == legs[0].thigh or _usize(up_from_it) == legs[1].thigh;
        if (is_a_thigh) {
            return true;
        }
    }
    return false;
}

test "two characters who are each other's mirror image, and steered so, stay that: every joint, for a minute (D24)" {
    const gpa: Allocator = testing_allocator;
    var database: Database = .{ .features = .{} };
    defer database.deinit(gpa);
    for ([_][]const u8{ assets.walk_bvh.bytes(), assets.run_bvh.bytes() }) |bytes| {
        var even: RoledTake = try testEvenTakeOf(gpa, bytes);
        defer even.deinit(gpa);
        var prepared: PreparedTake = try prepareTake(gpa, even.take, even.roles, test_page_preparation);
        database.addTake(gpa, prepared) catch |err| {
            prepared.deinit(gpa);
            return err;
        };
    }
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    try expect(database.hasMirrorImages());
    const skeleton: character_flow.Skeleton = database.takes.items[0].skeleton;
    const settings: ControllerSettings = .{
        .mirrors = true,
        .steering = .{ .velocity_share = 0.3, .turning_share = 0.3 },
    };
    var character: Controller = try .init(gpa, &database, settings);
    defer character.deinit(gpa);
    var across: Controller = try .init(gpa, &database, settings);
    defer across.deinit(gpa);
    // from a stretch of the run and from its mirror image, played before anything else
    const stretch: Stretch = .{ .take = 1, .first_frame = 480, .last_frame = 540 };
    var stretch_across: Stretch = stretch;
    stretch_across.mirrored = true;
    character.playStretch(&database, stretch);
    across.playStretch(&database, stretch_across);
    const legs: [2]LegJoints = database.takes.items[0].roles.legs;
    var stick: TestStick = .{ .random_state = 12345 };
    var furthest: f32 = 0;
    var furthest_in_a_leg: f32 = 0;
    var steps_with_the_legs: usize = 0;
    var images_found: usize = 0;
    var searches: u32 = 0;
    for (0..3600) |_| {
        _ = stick.step(1.0 / 60.0);
        character.step(&database, &heap, stick.input, 1.0 / 60.0);
        across.step(&database, &heap, .{
            .velocity = testAcross(stick.input.velocity),
            .aim_direction = testAcross(stick.input.aim_direction),
        }, 1.0 / 60.0);
        // The legs are left out while a toe is on its way to its place: a right toe may go in the very step in which
        // the left one has come home, a left one the step after (`moveVirtualToes`, 11), so that one leg may be a step
        // ahead of the other's image. It then stands a few millimetres from it.
        var toes_are_home: bool = true;
        for (character.virtual_toes, across.virtual_toes) |toe, toe_across| {
            toes_are_home = toes_are_home and toe.unlock_seconds_left == 0 and toe_across.unlock_seconds_left == 0;
        }
        steps_with_the_legs += if (toes_are_home) 1 else 0;
        for (character.global_positions, 0..) |position, joint| {
            const partner: usize = try testPartnerOf(gpa, skeleton, joint);
            const from_its_image: f32 = length3(across.global_positions[partner] - testAcross(position));
            if (!testIsInALeg(skeleton, legs, joint)) {
                furthest = @max(furthest, from_its_image);
            } else if (toes_are_home) {
                furthest_in_a_leg = @max(furthest_in_a_leg, from_its_image);
            }
        }
        try expectEqual(character.search_count, across.search_count);
        const has_searched: bool = character.search_count != searches;
        if (has_searched) {
            searches = character.search_count;
            const found: TakeFrame = character.last_search.?.take_frame;
            const found_across: TakeFrame = across.last_search.?.take_frame;
            try expectEqual(found.frame, found_across.frame);
            try expectEqual(!found.mirrored, found_across.mirrored);
            images_found += if (found.mirrored) 1 else 0;
        }
    }
    report.print("a minute in the mirror: a joint {e} m from across its partner's at most, and in a leg {e}, in {d} " ++
        "steps; of {d} searches {d} found an image\n", .{
        furthest,
        furthest_in_a_leg,
        steps_with_the_legs,
        searches,
        images_found,
    });
    try expect(furthest < 1.0e-5);
    try expect(furthest_in_a_leg < 0.01);
    try expect(steps_with_the_legs > 2000);
    try expect(images_found > searches / 5 and images_found < 4 * searches / 5);
}

test "a body and its mirror image go on best from one frame, as it is and in the mirror (D24)" {
    const gpa: Allocator = testing_allocator;
    var walk: RoledTake = try testEvenTakeOf(gpa, assets.walk_bvh.bytes());
    defer walk.deinit(gpa);
    var mirrored_walk: character_flow.Take = try character_flow.mirrorTake(gpa, walk.take);
    defer mirrored_walk.deinit(gpa);
    var database: Database = .{ .features = .{} };
    defer database.deinit(gpa);
    var prepared: PreparedTake = try prepareTake(gpa, walk.take, walk.roles, test_page_preparation);
    database.addTake(gpa, prepared) catch |err| {
        prepared.deinit(gpa);
        return err;
    };
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    try expect(database.hasMirrorImages());
    var controller: Controller = try .init(gpa, &database, .{ .mirrors = true });
    defer controller.deinit(gpa);
    const input: ControlInput = .{ .velocity = vec(1, 0, 0.5), .aim_direction = vec(1, 0, 0.5) };
    const input_across: ControlInput = .{
        .velocity = testAcross(input.velocity),
        .aim_direction = testAcross(input.aim_direction),
    };
    var images_found: usize = 0;
    for ([_]usize{ 200, 330, 460, 590, 720, 850, 980, 1110 }) |frame| {
        const body: TestBody = .ofTake(walk.take, frame, 0, splat(0));
        const body_across: TestBody = .ofTake(mirrored_walk, frame, 0, splat(0));
        const match: BodyMatch = controller.nearestToBody(&database, &heap, body.body(), input) orelse
            return error.TestUnexpectedResult;
        const match_across: BodyMatch =
            controller.nearestToBody(&database, &heap, body_across.body(), input_across) orelse
            return error.TestUnexpectedResult;
        try expectEqual(match.take_frame.frame, match_across.take_frame.frame);
        try expectEqual(!match.take_frame.mirrored, match_across.take_frame.mirrored);
        try expectApproxEqAbs(match.gap.worst_joint_rad, match_across.gap.worst_joint_rad, 1.0e-3);
        try expectApproxEqAbs(match.gap.root_metres, match_across.gap.root_metres, 1.0e-4);
        images_found += if (match.take_frame.mirrored) 1 else 0;
        // put on the image of its own frame it has no gap to close
        const own_image: TakeFrame = .{ .take = 0, .frame = _u32(frame), .mirrored = true };
        try expect(gapToBody(&database, body_across.body(), own_image).worst_joint_rad < 2.0e-3);
    }
    try expect(images_found > 0 and images_found < 8);
}

test "two joints are partners by their names, the one's Left for the other's Right (D24)" {
    const Pair = struct { name: []const u8, other: []const u8, are_partners: bool };
    for ([_]Pair{
        .{ .name = "LeftUpLeg", .other = "RightUpLeg", .are_partners = true },
        .{ .name = "mixamorig:LeftHandThumb1", .other = "mixamorig:RightHandThumb1", .are_partners = true },
        .{ .name = "L_Wrist_End", .other = "R_Wrist_End", .are_partners = true },
        .{ .name = "thigh_left", .other = "thigh_right", .are_partners = true },
        .{ .name = "lThigh", .other = "rThigh", .are_partners = true },
        .{ .name = "LeftHandThumb1", .other = "RightHandThumb2", .are_partners = false },
        .{ .name = "LeftFoot", .other = "RightHand", .are_partners = false },
        .{ .name = "LeftFoot", .other = "LeftFoot", .are_partners = false },
        .{ .name = "LeftFoot", .other = "LeftToe", .are_partners = false },
        .{ .name = "Spine", .other = "Spine1", .are_partners = false },
        .{ .name = "", .other = "Hips", .are_partners = false },
    }) |pair| {
        try expectEqual(pair.are_partners, areNamesOfTwoSides(pair.name, pair.other));
        try expectEqual(pair.are_partners, areNamesOfTwoSides(pair.other, pair.name));
    }
}

test "where a name is there twice, a joint's partner is the one that hangs from its parent's partner (D24)" {
    const Joint = struct { name: []const u8, parent: i32, partner: usize };
    const joints = [_]Joint{
        .{ .name = "Hips", .parent = -1, .partner = 0 },
        .{ .name = "LeftLeg", .parent = 0, .partner = 3 },
        .{ .name = "LeftEnd", .parent = 1, .partner = 4 },
        .{ .name = "RightLeg", .parent = 0, .partner = 1 },
        .{ .name = "RightEnd", .parent = 3, .partner = 2 },
        .{ .name = "LeftArm", .parent = 0, .partner = 7 },
        .{ .name = "LeftEnd", .parent = 5, .partner = 8 },
        .{ .name = "RightArm", .parent = 0, .partner = 5 },
        .{ .name = "RightEnd", .parent = 7, .partner = 6 },
    };
    var names: [joints.len][]const u8 = undefined;
    var parents: [joints.len]i32 = undefined;
    var offsets: [joints.len]Vec = @splat(splat(0));
    for (joints, &names, &parents) |joint, *name, *parent| {
        name.* = joint.name;
        parent.* = joint.parent;
    }
    var partners: [joints.len]usize = undefined;
    const every_joint_has_one: bool =
        findPartners(.{ .names = &names, .parents = &parents, .offsets = &offsets }, &partners);
    try expect(every_joint_has_one);
    for (joints, partners) |joint, partner| {
        try expectEqual(joint.partner, partner);
    }
}

/// Expects the takes on `skeleton` to have a mirror image to play, or none (`rowMirrorOf`).
fn testExpectMirror(
    gpa: Allocator,
    skeleton: character_flow.Skeleton,
    roles: TakeRoles,
    preparation: TakePreparation,
    has_an_image: bool,
) !void {
    var mirror: ?RowMirror = try rowMirrorOf(gpa, skeleton, roles, preparation);
    defer {
        if (mirror) |*held| {
            held.deinit(gpa);
        }
    }
    try expectEqual(has_an_image, mirror != null);
}

test "a take has no mirror image where its hand is read, or where one side of the body is not as the other (D24)" {
    const gpa: Allocator = testing_allocator;
    var walk: RoledTake = try testRoledTakeOf(gpa, assets.walk_bvh.bytes(), 100);
    defer walk.deinit(gpa);
    const skeleton: character_flow.Skeleton = walk.take.skeleton;
    const Reading = struct { preparation: TakePreparation, has_an_image: bool };
    for ([_]Reading{
        .{ .preparation = test_page_preparation, .has_an_image = true },
        .{ .preparation = .{ .anchor = .holden, .aim_from = .head }, .has_an_image = true },
        .{ .preparation = .{ .anchor = .steady(.hips), .aim_from = .head_to_right_hand }, .has_an_image = false },
        .{ .preparation = .{ .anchor = .flomo, .aim_from = .hips }, .has_an_image = false },
        .{
            .preparation = .{ .anchor = .{ .facing_from = .head_to_right_hand }, .aim_from = .hips },
            .has_an_image = false,
        },
    }) |reading| {
        try testExpectMirror(gpa, skeleton, walk.roles, reading.preparation, reading.has_an_image);
        var database: Database = try testWalkDatabase(gpa, reading.preparation);
        defer database.deinit(gpa);
        try expectEqual(reading.has_an_image, database.hasMirrorImages());
    }
    // hips that would face the other way
    var turned_roles: TakeRoles = walk.roles;
    turned_roles.hips_forward = vec(1, 0, 0);
    try testExpectMirror(gpa, skeleton, turned_roles, test_page_preparation, false);
    // a hand that is held out half as far again as the other
    const left_hand: usize = walk.roles.hands[0].?;
    const offset: Vec = skeleton.offsets[left_hand];
    skeleton.offsets[left_hand] = offset * splat(1.5);
    try testExpectMirror(gpa, skeleton, walk.roles, test_page_preparation, false);
    skeleton.offsets[left_hand] = offset;
    // and something in one hand that is not in the other
    const name: []const u8 = skeleton.names[left_hand];
    skeleton.names[left_hand] = "Rifle";
    defer skeleton.names[left_hand] = name;
    try testExpectMirror(gpa, skeleton, walk.roles, test_page_preparation, false);
}

/// HOW SHARPLY THE JOINTS TURN: each step's mean, over the joints, of how fast the speed they turn at changes (`note`),
/// in rad/s2.
const TestJointAccelerations = struct {
    last_rotations: []Quat,
    last_rates: []Vec,
    of_steps: []f32,
    step_count: usize = 0,

    fn init(
        gpa: Allocator,
        joint_count: usize,
        most_steps: usize,
    ) !TestJointAccelerations {
        const last_rotations: []Quat = try gpa.alloc(Quat, joint_count);
        errdefer gpa.free(last_rotations);
        const last_rates: []Vec = try gpa.alloc(Vec, joint_count);
        errdefer gpa.free(last_rates);
        const of_steps: []f32 = try gpa.alloc(f32, most_steps);
        return .{ .last_rotations = last_rotations, .last_rates = last_rates, .of_steps = of_steps };
    }

    fn deinit(accelerations: *TestJointAccelerations, gpa: Allocator) void {
        gpa.free(accelerations.last_rotations);
        gpa.free(accelerations.last_rates);
        gpa.free(accelerations.of_steps);
    }

    /// `local_rotations`, after a step of `dt` seconds.
    fn note(
        accelerations: *TestJointAccelerations,
        local_rotations: []const Quat,
        dt: f32,
    ) void {
        var sum: f32 = 0;
        for (local_rotations, accelerations.last_rotations, accelerations.last_rates) |
            rotation,
            *last_rotation,
            *last_rate,
        | {
            const turn: Quat = qmul(rotation, conjugate(last_rotation.*));
            const the_shorter_way: f32 = if (turn[3] < 0) -1 else 1;
            // of a small turn, twice the quaternion's own vector is its axis times its angle
            const rate: Vec = vec(turn[0], turn[1], turn[2]) * splat(2 * the_shorter_way / dt);
            sum += length3(rate - last_rate.*) / dt;
            last_rate.* = rate;
            last_rotation.* = rotation;
        }
        // the first three steps have no three poses behind them
        const has_an_acceleration: bool = accelerations.step_count >= 3;
        accelerations.of_steps[accelerations.step_count] =
            if (has_an_acceleration) sum / _f32(local_rotations.len) else 0;
        accelerations.step_count += 1;
    }

    fn mean(accelerations: TestJointAccelerations) f32 {
        var sum: f64 = 0;
        for (accelerations.of_steps[0..accelerations.step_count]) |acceleration| {
            sum += acceleration;
        }
        return _f32(sum / _f64(accelerations.step_count));
    }

    /// What 99 steps in 100 stay under. It sorts the steps.
    fn sharpest(accelerations: *TestJointAccelerations) f32 {
        const of_steps: []f32 = accelerations.of_steps[0..accelerations.step_count];
        sortSlice(f32, of_steps, {}, asc(f32));
        return of_steps[of_steps.len * 99 / 100];
    }
};

/// WHAT A STEERED COURSE SHOWS OF A CONTROLLER (`testSteeredCourse`), each number over the whole of it.
const CourseNumber = enum {
    off_the_stick,
    off_the_control,
    seconds_to_follow,
    heading_off,
    toe_in_takes,
    toe_before_ik,
    toe_shown,
    toe_catching_up_too,
    toe_sliding,
    toe_sliding_in_takes,
    catch_ups,
    searches,
    found_where_it_stood,
    search_distance,
    joint_acceleration,
    sharpest_joint_acceleration,
    step_microseconds,
};

const CourseNumbers = EnumArray(CourseNumber, f32);

const course_labels: EnumArray(CourseNumber, []const u8) = .init(.{
    .off_the_stick = "the velocity off the stick's, m/s",
    .off_the_control = "the velocity off the virtual control's, m/s",
    .seconds_to_follow = "a new stick followed within 0.5 m/s, seconds",
    .heading_off = "the facing off the aim, rad",
    .toe_in_takes = "a standing toe in the takes, m/s",
    .toe_before_ik = "a standing toe before the leg IK, m/s",
    .toe_shown = "a standing toe shown, m/s",
    .toe_catching_up_too = "the same, its sliding to catch up counted, m/s",
    .toe_sliding = "a low toe over 0.4 m/s, seconds a minute",
    .toe_sliding_in_takes = "the same in the takes, seconds a minute",
    .catch_ups = "toes that had to catch up, a minute",
    .searches = "searches a minute",
    .found_where_it_stood = "searches that found where it stood, %",
    .search_distance = "what a search found, its distance",
    .joint_acceleration = "the joints' acceleration, rad/s2",
    .sharpest_joint_acceleration = "the same, 99 steps in 100 under",
    .step_microseconds = "a step, us",
});

/// Five minutes of a controller over `database` behind a restless stick (`TestStick`), its course drawn from `seed`.
fn testSteeredCourse(
    gpa: Allocator,
    database: *Database,
    settings: ControllerSettings,
    seed: u64,
) !CourseNumbers {
    const io: Io = std.testing.io;
    const dt: f32 = 1.0 / 60.0;
    const minutes: f64 = 5;
    const step_count: usize = @trunc(minutes * 60 * 60);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var controller: Controller = try .init(gpa, database, settings);
    defer controller.deinit(gpa);
    const legs: [2]LegJoints = database.takes.items[0].roles.legs;
    var accelerations: TestJointAccelerations = try .init(gpa, controller.local_rotations.len, step_count);
    defer accelerations.deinit(gpa);
    var stick: TestStick = .{ .random_state = seed };
    var feet: TestFeet = .{};
    var off_the_stick: f64 = 0;
    var off_the_control: f64 = 0;
    var heading_off: f64 = 0;
    var steps_asked_to_move: usize = 0;
    var seconds_followed: f64 = 0;
    var seconds_since_change: f32 = 0;
    var has_followed: bool = true;
    var stick_changes: usize = 0;
    var searches: usize = 0;
    var found_where_it_stood: usize = 0;
    var search_distance: f64 = 0;
    var step_nanoseconds: f64 = 0;
    var last_anchor: Vec = controller.anchor_position;
    for (0..step_count) |_| {
        seconds_since_change += dt;
        const stick_changed: bool = stick.step(dt);
        if (stick_changed) {
            // never followed before it changed again: as long as it was held
            seconds_followed += if (has_followed) 0 else seconds_since_change;
            seconds_since_change = 0;
            has_followed = false;
            stick_changes += 1;
        }
        var leading: ?Cursor = null;
        for (controller.cursors) |cursor| {
            const is_leading: bool = cursor.active and cursor.target_weight == 1;
            if (is_leading) {
                leading = cursor;
            }
        }
        const searches_before: u32 = controller.search_count;
        // lint:off own-clock: a measurement test's own timing, on the host
        const started: Io.Timestamp = Io.Clock.now(.awake, io);
        controller.step(database, &heap, stick.input, dt);
        // lint:off own-clock: a measurement test's own timing, on the host
        const finished: Io.Timestamp = Io.Clock.now(.awake, io);
        step_nanoseconds += _f64(finished.nanoseconds - started.nanoseconds);
        const has_searched: bool = controller.search_count != searches_before;
        if (has_searched) {
            const found: SearchResult = controller.last_search.?;
            searches += 1;
            search_distance += @sqrt(found.squared_distance);
            if (leading) |cursor| {
                const frame_seconds: f64 = database.takes.items[cursor.take].frame_seconds;
                const stood_at: f64 = _f64(cursor.first_frame) + cursor.seconds / frame_seconds;
                const is_the_same_place: bool = found.take_frame.take == cursor.take and
                    found.take_frame.mirrored == cursor.mirrored and
                    @abs(_f64(found.take_frame.frame) - stood_at) <= 3;
                found_where_it_stood += if (is_the_same_place) 1 else 0;
            }
        }
        const velocity: Vec = (controller.anchor_position - last_anchor) / splat(dt);
        last_anchor = controller.anchor_position;
        const gap: f32 = length3(velocity - stick.input.velocity);
        off_the_stick += gap;
        off_the_control += length3(velocity - controller.control_velocity);
        const follows_now: bool = !has_followed and gap < 0.5;
        if (follows_now) {
            has_followed = true;
            seconds_followed += seconds_since_change;
        }
        const is_asked_to_move: bool = length3(stick.input.velocity) > 0.3;
        if (is_asked_to_move) {
            const aim_yaw: f32 = yawOfDirectionYUpRad(stick.input.aim_direction);
            heading_off += @abs(wrapAngleRad(controller.anchor_yaw - aim_yaw));
            steps_asked_to_move += 1;
        }
        accelerations.note(controller.local_rotations, dt);
        feet.note(controller, legs, dt);
    }
    const steps: f64 = _f64(step_count);
    return CourseNumbers.init(.{
        .off_the_stick = _f32(off_the_stick / steps),
        .off_the_control = _f32(off_the_control / steps),
        .seconds_to_follow = _f32(seconds_followed / _f64(stick_changes)),
        .heading_off = _f32(heading_off / _f64(steps_asked_to_move)),
        .toe_in_takes = feet.meanInTakes(),
        .toe_before_ik = feet.meanBeforeIk(),
        .toe_shown = feet.meanShown(),
        .toe_catching_up_too = feet.meanShownOrCatchingUp(),
        .toe_sliding = _f32(60 * feet.seconds_sliding / feet.seconds),
        .toe_sliding_in_takes = _f32(60 * feet.seconds_sliding_in_takes / feet.seconds),
        .catch_ups = _f32(_f64(feet.catch_ups) / minutes),
        .searches = _f32(_f64(searches) / minutes),
        .found_where_it_stood = _f32(100 * _f64(found_where_it_stood) / _f64(searches)),
        .search_distance = _f32(search_distance / _f64(searches)),
        .joint_acceleration = accelerations.mean(),
        .sharpest_joint_acceleration = accelerations.sharpest(),
        .step_microseconds = _f32(step_nanoseconds / steps / 1000),
    });
}

/// Prints each number of the steered course over `database` under `settings`: its mean over five courses, the least and
/// the most of them, and the first's - whose seed is the better plan's own.
fn testReportCourses(
    gpa: Allocator,
    label: []const u8,
    database: *Database,
    settings: ControllerSettings,
) !void {
    const seeds = [_]u64{ 12345, 2, 3, 4, 5 };
    var courses: [seeds.len]CourseNumbers = undefined;
    for (&courses, seeds) |*numbers, seed| {
        numbers.* = try testSteeredCourse(gpa, database, settings, seed);
    }
    report.print("bench, steered at random, {s}: five courses' mean (the least to the most; the first)\n", .{label});
    for (enumValues(CourseNumber)) |number| {
        var sum: f32 = 0;
        var least: f32 = floatMax(f32);
        var most: f32 = 0;
        for (courses) |numbers| {
            sum += numbers.get(number);
            least = @min(least, numbers.get(number));
            most = @max(most, numbers.get(number));
        }
        report.print("  {s: <46} {d: >8.3}   ({d:.3} to {d:.3}; {d:.3})\n", .{
            course_labels.get(number),
            sum / _f32(seeds.len),
            least,
            most,
            courses[0].get(number),
        });
    }
}

/// Prints how far a take played as one stretch, dragged, is from itself: each joint seen from the anchor, after a
/// second.
fn testReportStretch(
    gpa: Allocator,
    label: []const u8,
    character: DroppedCharacter,
) !void {
    var database: Database = .{ .features = .{} };
    defer database.deinit(gpa);
    var prepared: PreparedTake = try prepareTake(
        gpa,
        character.roled.take,
        character.roled.roles,
        character.prepared.preparation,
    );
    database.addTake(gpa, prepared) catch |err| {
        prepared.deinit(gpa);
        return err;
    };
    var poses: TakePoses = try posesOfTake(gpa, character.roled.take);
    defer poses.deinit(gpa);
    var heap: SearchHeap = try database.makeSearchHeap(gpa);
    defer heap.deinit(gpa);
    var controller: Controller = try testPlayer(gpa, &database);
    defer controller.deinit(gpa);
    controller.startAt(&database, 0, 0);
    var gap_sum: f64 = 0;
    var largest_gap: f32 = 0;
    var gap_count: usize = 0;
    const frames_let_settle: usize = @trunc(1 / prepared.frame_seconds);
    for (1..prepared.frame_count) |frame| {
        controller.step(&database, &heap, .{}, prepared.frame_seconds);
        const is_settling: bool = frame < frames_let_settle;
        if (is_settling) {
            continue;
        }
        for (controller.global_positions, 0..) |position, joint| {
            const from_anchor: Vec = poses.global_positions[poses.at(frame, joint)] - prepared.anchor.positions[frame];
            const expected: Vec = rotateAboutYUp(from_anchor, -prepared.anchor.yaws[frame]);
            const gap: f32 = length3(testFromAnchor(&controller, position) - expected);
            gap_sum += gap;
            largest_gap = @max(largest_gap, gap);
            gap_count += 1;
        }
    }
    report.print("bench, one stretch, {s}: a joint {d:.3} mm from the take's, {d:.3} at most ({d} frames)\n", .{
        label,
        1000 * gap_sum / _f64(gap_count),
        1000 * largest_gap,
        prepared.frame_count,
    });
}

test "bench: a take dragged as one stretch, each of the assets', looking ahead at the step and in the rows (F25)" {
    if (!testBenchRequested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const names = [_][]const u8{ "the walk", "the run", "the first dance", "the second dance", "the fall" };
    const captures = [_][]const u8{
        assets.walk.bytes(),
        assets.run.bytes(),
        assets.dance1.bytes(),
        assets.dance2.bytes(),
        assets.fall_and_get_up.bytes(),
    };
    for (names, captures) |name, bytes| {
        for (enumValues(LookAhead)) |look_ahead| {
            var preparation: TakePreparation = test_page_preparation;
            preparation.look_ahead = look_ahead;
            var reading: DropReading = try readDrop(gpa, bytes, .{ .units = .auto, .preparation = preparation });
            defer reading.deinit(gpa);
            const label: []u8 = try allocPrint(gpa, "{s}, {s}", .{ name, @tagName(look_ahead) });
            defer gpa.free(label);
            try testReportStretch(gpa, label, reading.character);
        }
    }
}

test "bench: the page's takes steered at random, five minutes five times over, each way of looking ahead (F25)" {
    if (!testBenchRequested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    for (enumValues(LookAhead)) |look_ahead| {
        var preparation: TakePreparation = test_page_preparation;
        preparation.look_ahead = look_ahead;
        var database: Database = try testStarterDatabase(gpa, preparation);
        defer database.deinit(gpa);
        try testReportCourses(gpa, @tagName(look_ahead), &database, .{});
        if (look_ahead == test_page_preparation.look_ahead) {
            const sliding: ControllerSettings = .{ .feet = .{ .left_behind = .slides } };
            try testReportCourses(gpa, "a foot left behind slides", &database, sliding);
        }
    }
}
