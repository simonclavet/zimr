//! MOTION MATCHING, NATIVE TO ZIMR: Simon's flomo (`C:\dev\tests202601\Flomo`, C++ and raylib) ported by
//! `src/notes/motion_matching_plan.md` - its database of feature rows and pose segments, its search, its controller
//! of blended cursors and lookahead dragging, its virtual toes and its leg IK - checked, stage by stage, against the
//! numbers flomo itself computes (the plan's D10).
//!
//! What is here so far:
//!   * MM0: `FlomoDump`, the reader of the files flomo's `-dumpmm` mode writes, and the tests that read the two
//!     fixtures in `src/tests/fixtures/motion_matching/` (its README says how each was made).
//!   * MM1: `gaussianSmooth`, flomo's smoothing of the anchor's velocity and acceleration, and `solveLegIk`, its leg
//!     IK, with the one change from flomo's that `idealKneePosition` explains.
//!
//! COORDINATES are a capture's own: y up, metres. Rotations are zimrmath's quaternions. flomo's `Rot6d` - the first
//! two columns of a rotation's matrix, the turned x axis and then the turned y axis - is `zm.twoAxis`, number for
//! number.

const std = @import("std");
const zm = @import("zm");
const character_flow = @import("character_flow.zig");
const codecs = @import("codecs.zig");

const Allocator = std.mem.Allocator;
const eql = std.mem.eql;
const readInt = std.mem.readInt;
const findScalar = std.mem.findScalar;
const splitScalar = std.mem.splitScalar;
const SplitIterator = std.mem.SplitIterator;
const testing_allocator = std.testing.allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const expectError = std.testing.expectError;

const Vec = zm.Vec;
const Quat = zm.Quat;
const vec = zm.vec;
const splat = zm.splat;
const qmul = zm.qmul;
const rotate = zm.rotate;
const conjugate = zm.conjugate;
const normalize3 = zm.normalize3;
const normalizeQuat = zm.normalizeQuat;
const length3 = zm.length3;
const dot3 = zm.dot3;
const cross = zm.cross;
const quatFromTo = zm.quatFromTo;
const quatFromNormAxisAngle = zm.quatFromNormAxisAngle;
const acosRad = zm.acosRad;
const angleBetween = zm.angleBetween;
const clamp = zm.clamp;
const isFinite = zm.isFinite;
const assertf = zm.assertf;
const _usize = zm._usize;
const quat_identity = zm.quat_identity;
const _f32 = zm._f32;
const floatMax = zm.floatMax;
const exp = zm.exp;
const sinRad = zm.sinRad;
const cosRad = zm.cosRad;
const yawOfDirectionYUpRad = zm.yawOfDirectionYUpRad;
const lerpAngleRad = zm.lerpAngleRad;
const wrapAngleRad = zm.wrapAngleRad;
const twoAxis = zm.twoAxis;
const quatFromYawYUp = zm.quatFromYawYUp;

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

/// WHAT THE LEG IK DID with the line from the thigh joint to the ankle: the reach its clamp allowed it at most, and
/// the reach it gave.
pub const LegIkReach = struct {
    allowed: f32,
    given: f32,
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
/// on less (flomo's last resort for the knee's plane).
fn anyPerpendicular(direction: Vec) Vec {
    const helper: Vec = if (@abs(direction[0]) < @abs(direction[1])) vec(1, 0, 0) else vec(0, 1, 0);
    return normalize3(cross(direction, helper));
}

/// THE KNEE WHERE IT SHOULD BE (flomo's `CalculateIdealKneePos`), from the thigh joint, in the hips' frame: the
/// thigh's length along the line to the ankle's target, turned off that line by the law of cosines' angle at the hip
/// - cos a = (thigh^2 + reach^2 - shin^2) / (2 thigh reach) - about the normal of the plane the knee bends in. That
/// plane is the animation's own (thigh and shin, as they are now), blended near its degenerate end into the plane of
/// the reach and the foot's forward, then the plane of the reach and the knee, before an arbitrary one.
fn idealKneePosition(
    hip_to_target: Vec,
    hip_to_knee: Vec,
    knee_to_ankle: Vec,
    ankle_to_toe: Vec,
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
    // the planes, strongest first: each normal and its length (how far from degenerate it is)
    const animation_plane: DirectionAndLength = directionAndLength(-cross(hip_to_knee, knee_to_ankle));
    const foot_forward: Vec = directionAndLength(ankle_to_toe).direction;
    const foot_plane: DirectionAndLength = directionAndLength(cross(hip_to_target, foot_forward));
    const knee_plane: DirectionAndLength = directionAndLength(cross(hip_to_target, hip_to_knee));
    const blend_below: f32 = 0.1;
    const degenerate_below: f32 = 0.0001;
    var plane_normal: Vec = undefined;
    if (animation_plane.length > blend_below) {
        plane_normal = animation_plane.direction;
    } else if (animation_plane.length > degenerate_below and foot_plane.length > degenerate_below) {
        const share: f32 = animation_plane.length / blend_below;
        const blended: Vec = foot_plane.direction + (animation_plane.direction - foot_plane.direction) * splat(share);
        plane_normal = normalize3(blended);
    } else if (foot_plane.length > blend_below) {
        plane_normal = foot_plane.direction;
    } else if (foot_plane.length > degenerate_below and knee_plane.length > degenerate_below) {
        const share: f32 = foot_plane.length / blend_below;
        const blended: Vec = knee_plane.direction + (foot_plane.direction - knee_plane.direction) * splat(share);
        plane_normal = normalize3(blended);
    } else if (knee_plane.length > degenerate_below) {
        plane_normal = knee_plane.direction;
    } else {
        plane_normal = anyPerpendicular(reach.direction);
    }
    // ONE CHANGE FROM FLOMO's: the turn is about the plane's normal made perpendicular to the reach, so that the thigh
    // leaves the reach line at the law of cosines' angle exactly and the shin ends on the ankle's target. The
    // animation's plane holds the leg as it is, not the line to a new target: turning about its normal as it is, as
    // flomo does, turns the thigh off the line by less than that angle, and the ankle falls short - by 0.35 mm on
    // Geno's aiming cut (frame 180, the toe moved 3 cm), and past the tests' 0.1 mm on the hand-made leg.
    const normal_across_the_reach: DirectionAndLength =
        directionAndLength(plane_normal - reach.direction * splat(dot3(plane_normal, reach.direction)));
    const plane_holds_the_reach: bool = normal_across_the_reach.length > degenerate_below;
    const bend_axis: Vec = if (plane_holds_the_reach)
        normal_across_the_reach.direction
    else
        anyPerpendicular(reach.direction);
    const turn_off_the_line: Quat = quatFromNormAxisAngle(bend_axis, angle_at_hip);
    return rotate(turn_off_the_line, reach.direction) * splat(thigh_length);
}

/// FLOMO's LEG IK (`leg_ik.h`, `SolveLegIK` and `SolveLegIKInPlace`): the leg's toe put on `toe_target`, the foot
/// keeping the global rotation the pose gives it, the knee bending in the plane the pose bends it in.
///
///   1. The ankle's target is the toe's, less the toe's offset turned by the foot's kept rotation.
///   2. A SOFT CLAMP keeps the leg from straightening past the pose: the line from the thigh joint to the ankle may
///      reach the pose's own extension plus half of the slack left to a straight leg, eased in linearly from a
///      quarter of that slack - and never past the straight leg.
///   3. The knee goes where `idealKneePosition` puts it; the thigh turns onto it (`alignBone`), the shin onto the
///      ankle's target, and the foot's local rotation is set back to its kept global one.
///
/// The leg's local rotations are rewritten and every global transform refreshed (`character_flow.forwardKinematics`).
pub fn solveLegIk(pose: SkeletonPose, leg: LegJoints, toe_target: Vec) LegIkReach {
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

    // 1. the ankle's target, the foot's global rotation kept
    const thigh_joint: Vec = hips_position + rotate(hips_rotation, thigh_offset);
    const foot_global: Quat = qmul(qmul(qmul(hips_rotation, thigh_rotation), shin_rotation), foot_rotation);
    var hip_to_ankle: Vec = toe_target - rotate(foot_global, toe_offset) - thigh_joint;

    // 2. the soft clamp, from the pose's own extension (the thigh joint to the ankle, in the hips' frame)
    const straight_leg: f32 = thigh_length + shin_length;
    const knee_now: Vec = rotate(thigh_rotation, knee_offset);
    const ankle_now: Vec = knee_now + rotate(qmul(thigh_rotation, shin_rotation), ankle_offset);
    const extension_now: f32 = length3(ankle_now);
    const slack: f32 = (straight_leg - extension_now) * 0.5;
    const allowed: f32 = extension_now + slack;
    const soft_start: f32 = extension_now + 0.25 * slack;
    const reach_wanted: f32 = length3(hip_to_ankle);
    var reach_given: f32 = reach_wanted;
    const reaches_into_the_clamp: bool = reach_wanted > soft_start and straight_leg > soft_start + 0.001;
    if (reaches_into_the_clamp) {
        reach_given = softClampDistance(reach_wanted, soft_start, allowed, straight_leg);
    } else if (reach_wanted > straight_leg) {
        reach_given = straight_leg;
    }
    const reach_shortened: bool = reach_given != reach_wanted;
    if (reach_shortened) {
        hip_to_ankle = normalize3(hip_to_ankle) * splat(reach_given);
    }

    // 3. the knee, then the thigh onto it, the shin onto the ankle, the foot back to its global rotation
    const target_ankle: Vec = rotate(into_hips_frame, hip_to_ankle);
    const shin_in_hips: Quat = qmul(thigh_rotation, shin_rotation);
    const knee_to_ankle_now: Vec = rotate(shin_in_hips, ankle_offset);
    const ankle_to_toe_now: Vec = rotate(qmul(shin_in_hips, foot_rotation), toe_offset);
    const ideal_knee: Vec = idealKneePosition(
        target_ankle,
        knee_now,
        knee_to_ankle_now,
        ankle_to_toe_now,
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
    return .{ .allowed = allowed, .given = reach_given };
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

/// A CAPTURE READ AS A CHARACTER: its roles found by name (`codecs.bvh.findRoles`); then its take (`character_flow
/// .takeOfCapture`, every joint but the fingers) at `units_per_metre` and turned from `up_axis`, a foot's end site
/// kept where the skeleton has no toe joint; then the roles as the take's joints. The take is the caller's
/// (`RoledTake.deinit`).
pub fn takeWithRoles(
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
    const roles: TakeRoles = try takeRolesOf(capture_roles, take_joint_of, take.skeleton.parents);
    return .{ .ready = .{ .take = take, .roles = roles } };
}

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

/// WHERE THE ANCHOR's FACING COMES FROM (`AnchorSettings`): the hips' forward - their +z turned by their rotation, as
/// flomo takes it - or the direction from the head to the right hand; each seen on the floor.
pub const FacingSource = enum {
    hips,
    head_to_right_hand,
};

/// THE ANCHOR, CONFIGURABLE (the plan's 7.6, D6): the root on the floor that root motion moves, that the hips hang
/// from, and that the features are measured in. flomo's magic anchor and Holden's simulation bone are two of its
/// settings (`flomo`, `holden`).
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
    /// Seconds of smoothing on the root's velocity, on top of the anchor's own derivative (read by the controller).
    root_velocity_smoothing_seconds: f32 = 0,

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
};

/// THE ANCHOR OVER A TAKE (`anchorOfTake`): where it stands at every frame, on the floor, and its yaw (`
/// yawOfDirectionYUpRad`), wrapped into [-pi, pi).
pub const AnchorTrack = struct {
    positions: []Vec,
    yaws: []f32,

    pub fn deinit(track: *AnchorTrack, gpa: Allocator) void {
        gpa.free(track.positions);
        gpa.free(track.yaws);
        track.* = undefined;
    }
};

/// The yaw `source` gives at frame `frame`. The hips' forward too close to vertical to have a heading gives 0, as in
/// flomo; a skeleton without a right hand faces with its hips (the plan's 7.6, its fallbacks).
fn facingYaw(source: FacingSource, poses: TakePoses, roles: TakeRoles, frame: usize) f32 {
    const right_hand: ?usize = roles.hands[1];
    const facing_from_hips: bool = source == .hips or right_hand == null;
    if (facing_from_hips) {
        const hips_forward: Vec = rotate(poses.global_rotations[poses.at(frame, roles.hips)], vec(0, 0, 1));
        const on_the_floor: Vec = vec(hips_forward[0], 0, hips_forward[2]);
        const has_a_heading: bool = length3(on_the_floor) > 1.0e-6;
        return if (has_a_heading) yawOfDirectionYUpRad(on_the_floor) else 0;
    }
    const head: Vec = poses.global_positions[poses.at(frame, roles.head)];
    const hand: Vec = poses.global_positions[poses.at(frame, right_hand.?)];
    return yawOfDirectionYUpRad(hand - head);
}

/// THE ANCHOR OF A TAKE, AS `settings` SAY: at each frame, the weighted mean of its position joints dropped to the
/// floor, and its facing - from one source, a share of the way toward the other; then each smoothed as set, the
/// position as a position and the facing as a direction on the floor (`gaussianSmooth`). A smoothed direction too short
/// to have a heading - a spin faster than the window - keeps that frame's raw facing. The track is the caller's.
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
    const weights: AnchorPosition = settings.position;
    const weight_sum: f32 = weights.hips + weights.spine + weights.chest;
    assertf(weight_sum > 0, @src(), "anchorOfTake: the position weights sum to {d}", .{weight_sum});
    for (positions, yaws, 0..) |*position, *yaw, frame| {
        const weighted: Vec = poses.global_positions[poses.at(frame, roles.hips)] * splat(weights.hips) +
            poses.global_positions[poses.at(frame, roles.spine)] * splat(weights.spine) +
            poses.global_positions[poses.at(frame, roles.chest)] * splat(weights.chest);
        const mean: Vec = weighted / splat(weight_sum);
        position.* = vec(mean[0], 0, mean[2]);
        const yaw_from: f32 = facingYaw(settings.facing_from, poses, roles, frame);
        const turns_toward: bool = settings.facing_share != 0;
        const yaw_toward: f32 = if (turns_toward) facingYaw(settings.facing_toward, poses, roles, frame) else yaw_from;
        yaw.* = wrapAngleRad(lerpAngleRad(yaw_from, yaw_toward, settings.facing_share));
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

// ------------------------------------------------------------------------------------------------------------------
// TESTS
// ------------------------------------------------------------------------------------------------------------------

/// flomo's numbers for `assets/lafan1/walk1_subject2.bvh` (Geno, 20 s at 60 fps, no fingers).
const walk_dump_bytes: []const u8 = @embedFile("tests/fixtures/motion_matching/flomo_walk1_subject2.mmdump");
/// flomo's numbers for the aiming cut beside it (6 s of LAFAN1's aiming1_subject1: walking while aiming aside).
const aiming_dump_bytes: []const u8 = @embedFile("tests/fixtures/motion_matching/flomo_aiming1_subject1_cut.mmdump");

/// The name of the joint whose index is the 1 x 1 integer section `role`, from the dump's joint names.
fn roleName(dump: FlomoDump, role: []const u8) ![]const u8 {
    const joint_names: []const u8 = try dump.text("joint_names");
    const joint: i32 = try dump.integer(role);
    return lineAt(joint_names, _usize(joint));
}

test "a flomo dump: the walk's sizes, roles and configuration read back as flomo printed them" {
    const dump: FlomoDump = try .init(walk_dump_bytes);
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
    for ([_][]const u8{ walk_dump_bytes, aiming_dump_bytes }) |bytes| {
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
    for ([_][]const u8{ walk_dump_bytes, aiming_dump_bytes }) |bytes| {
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

/// The aiming cut beside the dumps: 6 s of Geno walking while aiming aside.
const aiming_bvh: []const u8 = @embedFile("tests/fixtures/motion_matching/aiming1_subject1_cut.bvh");

test "the leg IK on Geno's aiming cut: every tenth frame's toes, moved 3 cm, reached; the feet keep their rotation" {
    const gpa: Allocator = testing_allocator;
    var take: character_flow.Take = try character_flow.readTake(gpa, aiming_bvh, .{});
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
    for ([_][]const u8{ walk_dump_bytes, aiming_dump_bytes }) |bytes| {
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
    for ([_][]const u8{ walk_dump_bytes, aiming_dump_bytes }) |bytes| {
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

/// The captures the tests read (`test_assets` in build.zig): the walk is the take flomo's walk dump was made from.
const assets = @import("assets");

/// LAFAN1's walk on Geno (`assets/lafan1/walk1_subject2.bvh`), read as a dropped capture and made a take with its
/// roles, in centimetres and y up as flomo read it.
fn testWalkTake(gpa: Allocator) !RoledTake {
    var capture: codecs.bvh.DroppedCapture = try codecs.bvh.readDroppedCapture(gpa, assets.walk_bvh.bytes(), null);
    defer capture.deinit();
    const reading: TakeReading = try takeWithRoles(gpa, capture.data, 100, .y);
    return reading.ready;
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
    const dump: FlomoDump = try .init(walk_dump_bytes);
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
    const dump: FlomoDump = try .init(walk_dump_bytes);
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
