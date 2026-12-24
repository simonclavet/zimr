//! THE FLOW-MATCHING CHARACTER's MOTION, READ AND PREPARED ON THE CPU.
//!
//! A flow-matching kinematic character (Gou, van de Panne and Holden, "Control Operators for Interactive Character
//! Animation") learns its motion from a database of captured takes. Before any network sees them, every take is read
//! and prepared the way the paper's reference implementation prepares LAFAN1-resolved (its `train.py`), step for step:
//!
//!   1. READ: a BVH take on Geno's skeleton, the fingers left out by name; each joint's local position (the file's own
//!      position channels, centimetres to metres) and local rotation (its Euler channels composed in the order the file
//!      lists them), each joint's rotations made continuous in sign from frame to frame (`readTake`).
//!   2. MIRROR (for the mirrored copy of every take): the pose reflected across the character's sagittal plane - left
//!      and right swapped by name, every global position's x negated, every global rotation's y and z negated - and
//!      brought back to local transforms (`mirrorTake`).
//!   3. THE SIMULATION BONE: a root on the floor that moves smoothly with the character - Spine2's position dropped to
//!      the floor and smoothed over half a second, the hips' forward direction flattened onto the floor and smoothed
//!      over a second - prepended to the skeleton as its new root, the hips made local to it (`prepareTake`).
//!   4. VELOCITIES: every bone's local velocity and angular velocity by central differences at the capture's 60 frames
//!      a second, the two ends extrapolated as the reference does.
//!   5. CONTACTS: a toe is on the floor while its global speed is under 0.15 m/s, the verdict then smoothed by a median
//!      filter over six frames - a majority vote that removes flickers.
//!
//! COORDINATES are the capture's own: y up, metres, the character facing +z at rest. Quaternions are zimrmath's,
//! (x, y, z, w); the reference's are (w, x, y, z), and every formula below is written for zimrmath's order.
//!
//! The two filters are scipy's, reproduced exactly: `scipy.signal.savgol_filter` with its `interp` edges
//! (`savitzkyGolay`) and `scipy.ndimage.median_filter` with its `nearest` edges (`medianFilterNearest`).

const std = @import("std");
const sortSlice = std.mem.sort;
const zm = @import("zm");
const _isize = zm._isize;
const codecs = @import("codecs.zig");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const Io = std.Io;
const sort = sortSlice;
const ascending = std.sort.asc;
const indexOf = std.mem.indexOf;
const findScalar = std.mem.findScalar;
const eql = std.mem.eql;
const sliceAsBytes = std.mem.sliceAsBytes;
const asBytes = std.mem.asBytes;
const Md5 = std.crypto.hash.Md5;
const bytesToHex = std.fmt.bytesToHex;
const testing_allocator = std.testing.allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqualStrings = std.testing.expectEqualStrings;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectError = std.testing.expectError;
const swap = std.mem.swap;

const Vec = zm.Vec;
const Quat = zm.Quat;
const vec = zm.vec;
const splat = zm.splat;
const qmul = zm.qmul;
const rotate = zm.rotate;
const conjugate = zm.conjugate;
const normalizeQuat = zm.normalizeQuat;
const slerp = zm.slerp;
const smoothStep01 = zm.smoothStep01;
const quatFromAxisAngle = zm.quatFromAxisAngle;
const quatFromEulerXYZ = zm.quatFromEulerXYZ;
const radFromDeg = zm.radFromDeg;
const length3 = zm.length3;
const distance = zm.distance;
const dot3 = zm.dot3;
const dot4 = zm.dot4;
const cross = zm.cross;
const atan2Rad = zm.atan2Rad;
const quat_identity = zm.quat_identity;
const assertf = zm.assertf;
const _f32 = zm._f32;
const _f64 = zm._f64;
const twoAxis = zm.twoAxis;
const fromTwoAxis = zm.fromTwoAxis;
const quatToEulerXYZ = zm.quatToEulerXYZ;
const degFromRad = zm.degFromRad;
const sinRad = zm.sinRad;
const cosRad = zm.cosRad;
const clamp = zm.clamp;
const exp = zm.exp;
const acosRad = zm.acosRad;
const normalize3 = zm.normalize3;
const inf = zm.inf;
const inf_f32: f32 = inf(f32);
const pi = zm.pi;
const angleBetween = zm.angleBetween;

// ------------------------------------------------------------------------------------------------------------------
// THE VOCABULARY: which joints, a skeleton, a take, how a take is prepared, and the prepared take.
// ------------------------------------------------------------------------------------------------------------------

/// WHICH OF A CAPTURE's JOINTS THE CHARACTER KEEPS (`readTake`): every joint but those whose name holds one of
/// `dropped_fragments`, and every joint below a dropped one. By default the fingers - Geno's forty finger joints
/// all have Thumb, Index, Middle, Ring or Pinky in their names - as `tools/bvh_trim.zig` strips them: no robot here has
/// fingers, and they are more than half of Geno's 75 joints. A BVH's end sites carry no channels and are never kept.
pub const JointRule = struct {
    dropped_fragments: []const []const u8 = &.{ "Thumb", "Index", "Middle", "Ring", "Pinky" },

    /// Whether a joint named `name` is dropped by its name alone.
    pub fn dropsName(rule: JointRule, name: []const u8) bool {
        for (rule.dropped_fragments) |fragment| {
            if (indexOf(u8, name, fragment) != null) {
                return true;
            }
        }
        return false;
    }
};

/// A SKELETON: each joint's name, its parent - -1 for the root, and otherwise always a joint before it, so that
/// forward kinematics is one pass in order - and its bind offset from its parent, in metres.
pub const Skeleton = struct {
    names: [][]const u8,
    parents: []i32,
    offsets: []Vec,

    pub fn jointCount(skeleton: Skeleton) usize {
        return skeleton.names.len;
    }

    /// The index of the joint named `name`, or null.
    pub fn jointNamed(skeleton: Skeleton, name: []const u8) ?usize {
        for (skeleton.names, 0..) |joint_name, joint| {
            if (eql(u8, joint_name, name)) {
                return joint;
            }
        }
        return null;
    }

    /// Frees what `readTake` (or `copySkeleton`) allocated from `gpa`: each name, and the three arrays.
    pub fn deinit(skeleton: *Skeleton, gpa: Allocator) void {
        for (skeleton.names) |name| {
            gpa.free(name);
        }
        gpa.free(skeleton.names);
        gpa.free(skeleton.parents);
        gpa.free(skeleton.offsets);
        skeleton.* = undefined;
    }
};

/// A TAKE: its skeleton and, frame after frame, every joint's local position and local rotation - frame-major arrays,
/// joint `j` of frame `f` at `f * jointCount + j` (`at`). For the root the local transform is its global one.
pub const Take = struct {
    skeleton: Skeleton,
    frame_count: usize,
    frame_seconds: f32,
    local_positions: []Vec,
    local_rotations: []Quat,

    /// Where joint `joint` of frame `frame` is in the take's arrays.
    pub fn at(take: Take, frame: usize, joint: usize) usize {
        return frame * take.skeleton.jointCount() + joint;
    }

    /// Frees the skeleton and both arrays (all from `gpa`).
    pub fn deinit(take: *Take, gpa: Allocator) void {
        take.skeleton.deinit(gpa);
        gpa.free(take.local_positions);
        gpa.free(take.local_rotations);
        take.* = undefined;
    }
};

/// HOW A TAKE IS PREPARED (`prepareTake`) - the reference implementation's numbers, every one.
pub const Preparation = struct {
    /// THE SIMULATION BONE's POSITION: this joint's global position dropped to the floor (its y made 0), smoothed by a
    /// cubic Savitzky-Golay filter over `position_window` frames (31: half a second).
    simulation_position_joint: []const u8 = "Spine2",
    position_window: u32 = 31,
    /// ITS DIRECTION: this joint's `forward_axis` - its local +z, the way Geno's hips face - turned into the world by
    /// its global rotation, flattened onto the floor and made unit, smoothed over `direction_window` frames (61: a
    /// second) and made unit again.
    simulation_rotation_joint: []const u8 = "Hips",
    forward_axis: Vec = vec(0, 0, 1),
    direction_window: u32 = 61,
    /// How the axis is laid on the floor. The reference flattens it, which says nothing of one who lies on his back
    /// or his front: his hips face up, or down, and what is left of the axis turns round as he breathes. For a motion
    /// that lies down, untilt it (`untiltedDirection`).
    direction_reading: DirectionReading = .flattened,
    /// The smoothing polynomials' order: cubic.
    polynomial_order: u32 = 3,
    /// THE CONTACTS: these two joints are on the floor while their global speed is under `contact_speed` (m/s), the
    /// verdict then voted over `contact_vote_frames` frames (`medianFilterNearest`).
    contact_joints: [2][]const u8 = .{ "LeftToeBase", "RightToeBase" },
    contact_speed: f32 = 0.15,
    contact_vote_frames: u32 = 6,

    pub const DirectionReading = enum { flattened, untilted };

    /// The fewest frames a take prepared so must hold: each smoothing window's - a second, at the reference's.
    pub fn leastFrames(preparation: Preparation) usize {
        return @max(preparation.position_window, preparation.direction_window);
    }
};

/// THE NAME OF THE SIMULATION BONE, the prepared take's root.
pub const simulation_bone_name: []const u8 = "Simulation";

/// A PREPARED TAKE (`prepareTake`): the take's skeleton with the simulation bone prepended as its root - bone 0, the
/// take's root (the hips) its child - and, frame after frame (frame-major, as `Take`'s):
///
///     local_positions, local_rotations      bone 0 the simulation bone in the world; the hips local to it; every
///                                           other joint local to its parent, as the take holds it
///     local_velocities                      their changes a second (central differences, `velocitiesOverFrames`)
///     local_angular_velocities              the rotations' changes a second, each in its parent's frame
///     contacts                              two numbers a frame, 1 or 0: the left toe's, then the right's
///     limbs                                 where his toes and hands are, and how his toes go: `limb_numbers` a frame,
///                                           once `addLimbs` has read them; none before
pub const PreparedTake = struct {
    skeleton: Skeleton,
    frame_count: usize,
    frame_seconds: f32,
    local_positions: []Vec,
    local_rotations: []Quat,
    local_velocities: []Vec,
    local_angular_velocities: []Vec,
    contacts: []f32,
    limbs: []f32 = &.{},

    /// Where bone `bone` of frame `frame` is in the arrays (bone 0 the simulation bone).
    pub fn at(prepared: PreparedTake, frame: usize, bone: usize) usize {
        return frame * prepared.skeleton.jointCount() + bone;
    }

    /// Frees everything (all from `gpa`).
    pub fn deinit(prepared: *PreparedTake, gpa: Allocator) void {
        prepared.skeleton.deinit(gpa);
        gpa.free(prepared.local_positions);
        gpa.free(prepared.local_rotations);
        gpa.free(prepared.local_velocities);
        gpa.free(prepared.local_angular_velocities);
        gpa.free(prepared.contacts);
        gpa.free(prepared.limbs);
        prepared.* = undefined;
    }
};

// ------------------------------------------------------------------------------------------------------------------
// ROTATIONS
// ------------------------------------------------------------------------------------------------------------------

/// A quaternion with its scalar part made non-negative: the same rotation, by the shorter way round (the reference's
/// `quat.abs`).
fn shorterWayRound(rotation: Quat) Quat {
    return if (rotation[3] < 0) -rotation else rotation;
}

/// THE SCALED ANGLE-AXIS OF A ROTATION (the reference's `quat.to_scaled_angle_axis`, twice its `quat.log`): the axis
/// scaled by the angle, from a quaternion whose scalar part is non-negative. With the vector part v and the scalar
/// part w, the half angle is atan2(|v|, w) and the result 2 x atan2(|v|, w) / |v| x v; for a vector part shorter than
/// 1e-5 the limit 2 v is taken, as the reference takes it.
fn scaledAngleAxis(rotation: Quat) Vec {
    const vector_part: Vec = vec(rotation[0], rotation[1], rotation[2]);
    const vector_length: f32 = length3(vector_part);
    const smallest_length: f32 = 1.0e-5;
    if (vector_length < smallest_length) {
        return splat(2) * vector_part;
    }
    const half_angle_over_length: f32 = atan2Rad(vector_length, rotation[3]) / vector_length;
    return splat(2 * half_angle_over_length) * vector_part;
}

/// THE TURN FROM ROTATION `before` TO `after`, as a scaled angle-axis, by the shorter way round: in the frame the two
/// are expressed in, applied on the left.
pub fn turnBetween(before: Quat, after: Quat) Vec {
    return scaledAngleAxis(shorterWayRound(qmul(after, conjugate(before))));
}

/// THE ROTATION THAT TURNS DIRECTION `from` ONTO DIRECTION `to` by the shortest arc (the reference's `quat.between`,
/// then normalised): its scalar part |from| |to| + from . to, its vector part from x to, the four made unit.
fn rotationBetween(from: Vec, to: Vec) Quat {
    const lengths: f32 = @sqrt(dot3(from, from) * dot3(to, to));
    const scalar_part: f32 = lengths + dot3(from, to);
    const vector_part: Vec = cross(from, to);
    const unnormalised: Quat = .{ vector_part[0], vector_part[1], vector_part[2], scalar_part };
    return normalizeQuat(unnormalised);
}

/// THE WAY A TILTED JOINT FACES ALONG THE FLOOR, its tilt undone: stood upright again by the shortest arc from where
/// its own up points to the world's, then its `forward_axis` read. For one who stands it is the axis itself; for one on
/// his back, the way from his head to his feet, and for one on his front from his feet to his head - the way he would
/// face, stood up. With f and u the axis and the joint's up in the world, that arc takes f to
///
///     f - f_y / (1 + u_y) (u + up)          level, for f and u are square to each other
///
/// - without a value only upside down, where u_y is -1.
fn untiltedDirection(rotation: Quat, forward_axis: Vec) Vec {
    const forward: Vec = rotate(rotation, forward_axis);
    const own_up: Vec = rotate(rotation, vec(0, 1, 0));
    const share_of_up: f32 = forward[1] / @max(1 + own_up[1], 1.0e-4);
    return vec(forward[0] - share_of_up * own_up[0], 0, forward[2] - share_of_up * own_up[2]);
}

/// A rotation REFLECTED across the plane x = 0 - the sagittal plane of a character facing z (the reference's mirror:
/// (w, x, y, z) to (w, x, -y, -z), in zimrmath's order (x, -y, -z, w)).
fn reflectedRotation(rotation: Quat) Quat {
    return .{ rotation[0], -rotation[1], -rotation[2], rotation[3] };
}

/// A position reflected across the plane x = 0.
fn reflectedPosition(position: Vec) Vec {
    return vec(-position[0], position[1], position[2]);
}

// ------------------------------------------------------------------------------------------------------------------
// KINEMATICS, ONE FRAME AT A TIME
// ------------------------------------------------------------------------------------------------------------------

/// FORWARD KINEMATICS of one frame: each joint's global position and rotation from its local ones and its parent's
/// global ones - the root's global its local - in one pass, parents before children (`Skeleton.parents`).
pub fn forwardKinematics(
    parents: []const i32,
    local_positions: []const Vec,
    local_rotations: []const Quat,
    out_global_positions: []Vec,
    out_global_rotations: []Quat,
) void {
    for (parents, 0..) |parent, joint| {
        if (parent < 0) {
            out_global_positions[joint] = local_positions[joint];
            out_global_rotations[joint] = local_rotations[joint];
            continue;
        }
        const parent_index: usize = @intCast(parent);
        const parent_rotation: Quat = out_global_rotations[parent_index];
        const offset_in_world: Vec = rotate(parent_rotation, local_positions[joint]);
        out_global_positions[joint] = out_global_positions[parent_index] + offset_in_world;
        out_global_rotations[joint] = qmul(parent_rotation, local_rotations[joint]);
    }
}

/// INVERSE KINEMATICS of one frame: each joint's local position and rotation from its own global ones and its
/// parent's - the root's local its global (the reference's `quat.ik`).
pub fn inverseKinematics(
    parents: []const i32,
    global_positions: []const Vec,
    global_rotations: []const Quat,
    out_local_positions: []Vec,
    out_local_rotations: []Quat,
) void {
    for (parents, 0..) |parent, joint| {
        if (parent < 0) {
            out_local_positions[joint] = global_positions[joint];
            out_local_rotations[joint] = global_rotations[joint];
            continue;
        }
        const parent_index: usize = @intCast(parent);
        const to_parent_frame: Quat = conjugate(global_rotations[parent_index]);
        const offset_in_world: Vec = global_positions[joint] - global_positions[parent_index];
        out_local_positions[joint] = rotate(to_parent_frame, offset_in_world);
        out_local_rotations[joint] = qmul(to_parent_frame, global_rotations[joint]);
    }
}

/// FORWARD KINEMATICS WITH VELOCITIES of one frame (the reference's `quat.fk_vel`): beside each joint's global
/// position and rotation, its global velocity and angular velocity, from its local ones - an angular velocity being in
/// its parent's frame. A child moves with its parent, plus its own local velocity turned into the world, plus the
/// parent's spin carrying the child's offset round:
///
///     v_child = v_parent + R_parent v_local + w_parent x (R_parent p_local)
///     w_child = w_parent + R_parent w_local
pub fn forwardKinematicsWithVelocities(
    parents: []const i32,
    local_positions: []const Vec,
    local_rotations: []const Quat,
    local_velocities: []const Vec,
    local_angular_velocities: []const Vec,
    out_global_positions: []Vec,
    out_global_rotations: []Quat,
    out_global_velocities: []Vec,
    out_global_angular_velocities: []Vec,
) void {
    for (parents, 0..) |parent, joint| {
        if (parent < 0) {
            out_global_positions[joint] = local_positions[joint];
            out_global_rotations[joint] = local_rotations[joint];
            out_global_velocities[joint] = local_velocities[joint];
            out_global_angular_velocities[joint] = local_angular_velocities[joint];
            continue;
        }
        const parent_index: usize = @intCast(parent);
        const parent_rotation: Quat = out_global_rotations[parent_index];
        const parent_angular_velocity: Vec = out_global_angular_velocities[parent_index];
        const offset_in_world: Vec = rotate(parent_rotation, local_positions[joint]);
        const own_velocity_in_world: Vec = rotate(parent_rotation, local_velocities[joint]);
        const carried_by_the_spin: Vec = cross(parent_angular_velocity, offset_in_world);
        const own_spin_in_world: Vec = rotate(parent_rotation, local_angular_velocities[joint]);
        out_global_positions[joint] = out_global_positions[parent_index] + offset_in_world;
        out_global_rotations[joint] = qmul(parent_rotation, local_rotations[joint]);
        const parent_velocity: Vec = out_global_velocities[parent_index];
        out_global_velocities[joint] = parent_velocity + own_velocity_in_world + carried_by_the_spin;
        out_global_angular_velocities[joint] = parent_angular_velocity + own_spin_in_world;
    }
}

// ------------------------------------------------------------------------------------------------------------------
// SCIPY's TWO FILTERS
// ------------------------------------------------------------------------------------------------------------------

/// The highest polynomial order `savitzkyGolay` fits.
const largest_polynomial_order: usize = 7;

/// `base` to the power `exponent`, by `exponent` multiplications: the fits' powers are small whole numbers.
fn integerPower(base: f64, exponent: usize) f64 {
    var power: f64 = 1;
    for (0..exponent) |_| {
        power *= base;
    }
    return power;
}

/// THE WEIGHTS THAT GIVE A FITTED POLYNOMIAL's VALUE from the samples it is fitted to. A polynomial of order `order`
/// fitted by least squares to `window` samples y_0 .. y_{W-1} at the centred positions t_k = k - (W - 1) / 2 is the
/// projection of the samples onto the polynomials: with A the W x (order + 1) matrix A[k][j] = t_k^j, its
/// coefficients are c = (A^T A)^-1 A^T y, and its value at position p (0 .. W-1) is
///
///     y_hat(p) = sum over k of  weight_k(p) y_k,      weight(p) = a(p)^T (A^T A)^-1 A^T,    a(p)_j = (p - (W-1)/2)^j
///
/// - a fixed linear combination of the samples. `out_weights` receives one row of W weights for each position p,
/// position after position: the middle row is the filter's convolution, the others its fitted edges. Computed in f64;
/// the normal equations are solved by Gauss-Jordan elimination with partial pivoting.
fn fittedValueWeights(window: usize, order: usize, out_weights: []f64) void {
    const coefficient_count: usize = order + 1;
    const centre: f64 = _f64(window - 1) / 2.0;
    // The normal matrix A^T A, beside an identity that elimination turns into its inverse.
    var normal: [largest_polynomial_order + 1][largest_polynomial_order + 1]f64 = undefined;
    var inverse: [largest_polynomial_order + 1][largest_polynomial_order + 1]f64 = undefined;
    for (0..coefficient_count) |row| {
        for (0..coefficient_count) |column| {
            var sum: f64 = 0;
            for (0..window) |sample| {
                const position: f64 = _f64(sample) - centre;
                sum += integerPower(position, row + column);
            }
            normal[row][column] = sum;
            inverse[row][column] = if (row == column) 1 else 0;
        }
    }
    for (0..coefficient_count) |pivot_column| {
        var pivot_row: usize = pivot_column;
        for (pivot_column + 1..coefficient_count) |candidate| {
            if (@abs(normal[candidate][pivot_column]) > @abs(normal[pivot_row][pivot_column])) {
                pivot_row = candidate;
            }
        }
        swap([largest_polynomial_order + 1]f64, &normal[pivot_column], &normal[pivot_row]);
        swap([largest_polynomial_order + 1]f64, &inverse[pivot_column], &inverse[pivot_row]);
        const pivot: f64 = normal[pivot_column][pivot_column];
        for (0..coefficient_count) |column| {
            normal[pivot_column][column] /= pivot;
            inverse[pivot_column][column] /= pivot;
        }
        for (0..coefficient_count) |row| {
            if (row == pivot_column) {
                continue;
            }
            const factor: f64 = normal[row][pivot_column];
            for (0..coefficient_count) |column| {
                normal[row][column] -= factor * normal[pivot_column][column];
                inverse[row][column] -= factor * inverse[pivot_column][column];
            }
        }
    }
    // weight(p)_k = sum over i, j of a(p)_i (A^T A)^-1_ij t_k^j.
    for (0..window) |evaluated_at| {
        const evaluated_position: f64 = _f64(evaluated_at) - centre;
        for (0..window) |sample| {
            const sample_position: f64 = _f64(sample) - centre;
            var weight: f64 = 0;
            for (0..coefficient_count) |i| {
                const evaluated_power: f64 = integerPower(evaluated_position, i);
                for (0..coefficient_count) |j| {
                    const sample_power: f64 = integerPower(sample_position, j);
                    weight += evaluated_power * inverse[i][j] * sample_power;
                }
            }
            out_weights[evaluated_at * window + sample] = weight;
        }
    }
}

/// HOW A SERIES IS SMOOTHED (`savitzkyGolay`): over a window of `window` samples - odd, and no longer than the series
/// - by a polynomial of order `polynomial_order`, below the window.
pub const SavitzkyGolay = struct {
    window: u32,
    polynomial_order: u32 = 3,
};

/// SCIPY's SAVITZKY-GOLAY FILTER with its `interp` edges (`scipy.signal.savgol_filter(series, window, order,
/// mode='interp')`): each sample replaced by the value at its own position of the polynomial fitted by least squares
/// to the window of samples around it - for the samples a half window from either end, the polynomial fitted to the
/// first window of the series, or the last, evaluated at each of them. A polynomial of the filter's order or below is
/// left exactly as it is, to its last sample. Memory: the weights from `gpa`, freed before the return.
pub fn savitzkyGolay(
    gpa: Allocator,
    filter: SavitzkyGolay,
    series: []const f32,
    out_smoothed: []f32,
) !void {
    const window: usize = filter.window;
    const order: usize = filter.polynomial_order;
    const sample_count: usize = series.len;
    const is_window_odd: bool = window % 2 == 1;
    const fits_the_series: bool = window <= sample_count;
    const order_below_window: bool = order < window and order <= largest_polynomial_order;
    const is_usable: bool = is_window_odd and fits_the_series and order_below_window;
    assertf(is_usable, @src(), "savitzkyGolay: window {d}, order {d}, {d} samples", .{ window, order, sample_count });
    assertf(out_smoothed.len == sample_count, @src(), "savitzkyGolay: {d} out for {d}", .{
        out_smoothed.len,
        sample_count,
    });
    const weights: []f64 = try gpa.alloc(f64, window * window);
    defer gpa.free(weights);
    fittedValueWeights(window, order, weights);
    const half_window: usize = window / 2;
    for (0..sample_count) |sample| {
        // Which window is fitted - the one centred on the sample, or the first or the last of the series - and where
        // in it the sample lies.
        const window_start: usize = if (sample < half_window)
            0
        else if (sample + half_window >= sample_count)
            sample_count - window
        else
            sample - half_window;
        const position_in_window: usize = sample - window_start;
        const row: []const f64 = weights[position_in_window * window ..][0..window];
        var smoothed: f64 = 0;
        for (row, 0..) |weight, offset| {
            smoothed += weight * @as(f64, series[window_start + offset]);
        }
        out_smoothed[sample] = @floatCast(smoothed);
    }
}

/// The longest window `medianFilterNearest` takes.
const largest_median_window: usize = 16;

/// SCIPY's MEDIAN FILTER WITH ITS `nearest` EDGES (`scipy.ndimage.median_filter(values, size, mode='nearest')`): each
/// value replaced by the median of the `size` values of its window, samples i - size/2 .. i - size/2 + size - 1 (for
/// six: i - 3 .. i + 2), a window past either end repeating the end's own value. For an even size the median is the
/// UPPER of the two middle values - the sorted window's element size/2, scipy's rank. On values of 0 and 1 it is a
/// vote: for six, 1 where three or more of the window's six are 1.
pub fn medianFilterNearest(size: u32, values: []const f32, out_filtered: []f32) void {
    const window: usize = size;
    assertf(window >= 1 and window <= largest_median_window, @src(), "medianFilterNearest: size {d}", .{window});
    assertf(out_filtered.len == values.len, @src(), "medianFilterNearest: {d} out for {d}", .{
        out_filtered.len,
        values.len,
    });
    const last: isize = _isize(values.len) - 1;
    const half_window: isize = @intCast(window / 2);
    for (out_filtered, 0..) |*filtered, index| {
        var sorted: [largest_median_window]f32 = undefined;
        for (0..window) |offset| {
            const wanted: isize = _isize(index) - half_window + _isize(offset);
            const clamped: isize = if (wanted < 0) 0 else if (wanted > last) last else wanted;
            const value: f32 = values[@intCast(clamped)];
            // Insertion into the sorted part, from its end.
            var place: usize = offset;
            while (place > 0 and sorted[place - 1] > value) : (place -= 1) {
                sorted[place] = sorted[place - 1];
            }
            sorted[place] = value;
        }
        filtered.* = sorted[window / 2];
    }
}

// ------------------------------------------------------------------------------------------------------------------
// VELOCITIES OVER A TAKE's FRAMES
// ------------------------------------------------------------------------------------------------------------------

/// THE TWO ENDS OF A SERIES OF VELOCITIES, EXTRAPOLATED as the reference extrapolates them: the first from the second
/// and the change from the third to the fourth, the last from the one before and the change before it -
///
///     v_0 = v_1 - (v_3 - v_2)        v_{n-1} = v_{n-2} + (v_{n-2} - v_{n-3})
///
/// - for the bone `bone` of every frame of the frame-major `velocities`, `bone_count` bones a frame.
fn extrapolateEnds(
    frame_count: usize,
    bone_count: usize,
    bone: usize,
    velocities: []Vec,
) void {
    const first: usize = bone;
    const second: usize = bone_count + bone;
    const third: usize = 2 * bone_count + bone;
    const fourth: usize = 3 * bone_count + bone;
    velocities[first] = velocities[second] - (velocities[fourth] - velocities[third]);
    const last: usize = (frame_count - 1) * bone_count + bone;
    const before_last: usize = (frame_count - 2) * bone_count + bone;
    const two_before_last: usize = (frame_count - 3) * bone_count + bone;
    velocities[last] = velocities[before_last] + (velocities[before_last] - velocities[two_before_last]);
}

/// EVERY BONE's VELOCITY BY CENTRAL DIFFERENCES, `frames_per_second` frames a second: inside the take, the mean of
/// the two one-sided differences - half the change to the next frame plus half the change from the frame before, a
/// second's worth - and at the two ends the reference's extrapolation (`extrapolateEnds`). Frame-major arrays,
/// `bone_count` bones a frame; at least four frames.
fn velocitiesOverFrames(
    frame_count: usize,
    bone_count: usize,
    frames_per_second: f32,
    positions: []const Vec,
    out_velocities: []Vec,
) void {
    assertf(frame_count >= 4, @src(), "velocitiesOverFrames: {d} frames", .{frame_count});
    const half_a_second: Vec = splat(0.5 * frames_per_second);
    for (1..frame_count - 1) |frame| {
        for (0..bone_count) |bone| {
            const before: Vec = positions[(frame - 1) * bone_count + bone];
            const now: Vec = positions[frame * bone_count + bone];
            const after: Vec = positions[(frame + 1) * bone_count + bone];
            out_velocities[frame * bone_count + bone] = half_a_second * (after - now) + half_a_second * (now - before);
        }
    }
    for (0..bone_count) |bone| {
        extrapolateEnds(frame_count, bone_count, bone, out_velocities);
    }
}

/// EVERY BONE's ANGULAR VELOCITY, likewise: inside the take, the mean of the two one-sided increments - each the
/// rotation from one frame to the next applied on the LEFT, q_next q_now^-1, by the shorter way round, as a scaled
/// angle-axis a second - and the ends extrapolated. An increment on the left is a turn in the frame the rotation is
/// expressed in: for a local rotation, the parent's.
fn angularVelocitiesOverFrames(
    frame_count: usize,
    bone_count: usize,
    frames_per_second: f32,
    rotations: []const Quat,
    out_angular_velocities: []Vec,
) void {
    assertf(frame_count >= 4, @src(), "angularVelocitiesOverFrames: {d} frames", .{frame_count});
    const half_a_second: Vec = splat(0.5 * frames_per_second);
    for (1..frame_count - 1) |frame| {
        for (0..bone_count) |bone| {
            const before: Quat = rotations[(frame - 1) * bone_count + bone];
            const now: Quat = rotations[frame * bone_count + bone];
            const after: Quat = rotations[(frame + 1) * bone_count + bone];
            const increment_after: Quat = shorterWayRound(qmul(after, conjugate(now)));
            const increment_before: Quat = shorterWayRound(qmul(now, conjugate(before)));
            const turn_after: Vec = scaledAngleAxis(increment_after);
            const turn_before: Vec = scaledAngleAxis(increment_before);
            const angular_velocity: Vec = half_a_second * turn_after + half_a_second * turn_before;
            out_angular_velocities[frame * bone_count + bone] = angular_velocity;
        }
    }
    for (0..bone_count) |bone| {
        extrapolateEnds(frame_count, bone_count, bone, out_angular_velocities);
    }
}

// ------------------------------------------------------------------------------------------------------------------
// READING, MIRRORING AND PREPARING A TAKE
// ------------------------------------------------------------------------------------------------------------------

/// The number of centimetres in a metre: a BVH's positions and offsets are in centimetres.
const centimetres_per_metre: f32 = 100;

/// HOW A CAPTURE's NUMBERS BECOME A TAKE's (`takeOfCapture`): its unit, its up axis, and the end sites it keeps - what
/// a dropped file needs (`codecs.bvh.readDroppedCapture`, `codecs.bvh.findRoles`). The defaults read a LAFAN1 BVH:
/// centimetres, y up, no end site kept - `takeFromCapture`'s reading.
pub const CaptureReading = struct {
    /// How many of the capture's units make a metre: 100 for centimetres, 1 for metres, 39.37 for inches. Divided by,
    /// as `takeFromCapture` always has, so that its takes keep every bit.
    units_per_metre: f32 = centimetres_per_metre,
    /// A z-up capture is turned onto y up - a quarter turn about x, (x, y, z) to (x, z, -y) - its every offset and
    /// position turned, and its every local rotation's axis turned with them (the turn's conjugation, t q t*), so that
    /// forward kinematics gives the same motion, turned. A quarter turn about an axis only moves numbers about, so no
    /// number of the capture is rounded on the way.
    up_axis: codecs.bvh.UpAxis = .y,
    /// End sites kept as joints, by their index among the capture's joints: a foot's end site where the skeleton has no
    /// toe joint (`codecs.bvh.LegRoles.toe_is_end_site`). Every other end site is left out, as always.
    kept_end_sites: []const usize = &.{},
};

/// A vector of a z-up capture turned onto y up (`CaptureReading.up_axis`): (x, y, z) to (x, z, -y).
fn turnedOntoYUp(vector: Vec) Vec {
    return vec(vector[0], vector[2], -vector[1]);
}

/// A rotation of a z-up capture turned onto y up: its axis turned as `turnedOntoYUp` turns a vector, its angle kept -
/// the quarter turn's conjugation t q t*, which for a quarter turn about x moves the numbers and rounds none.
fn rotationTurnedOntoYUp(rotation: Quat) Quat {
    return .{ rotation[0], rotation[2], -rotation[1], rotation[3] };
}

/// A capture's position or offset in the take: turned onto y up for a z-up capture, then in metres.
fn inTakeUnits(vector_in_capture_units: Vec, reading: CaptureReading) Vec {
    const capture_is_z_up: bool = reading.up_axis == .z;
    const y_up: Vec = if (capture_is_z_up) turnedOntoYUp(vector_in_capture_units) else vector_in_capture_units;
    return y_up / splat(reading.units_per_metre);
}

/// A TAKE MADE FROM A PARSED CAPTURE `data`, READ AS `reading` SAYS: the joints `rule` keeps, in the file's order,
/// with the end sites `reading` keeps, each with its bind offset; and for every frame, each kept joint's local
/// position - its position channels where it has them (every LAFAN joint has six channels), its offset where not - in
/// metres, and its local rotation: its rotation channels composed in the order the file lists them, each a turn about
/// its own axis applied after the ones before it on the right (Z, Y, X listed is q_z q_y q_x - zimrmath's XYZ Euler
/// order). A z-up capture is turned onto y up (`CaptureReading.up_axis`). Then each joint's rotations are made
/// continuous in sign: a frame's quaternion is negated where it lies in the opposite hemisphere from the frame
/// before's (the reference's `quat.unroll`) - the same rotations, numbers that change smoothly.
///
/// `out_take_joint_of`, when given (one entry per joint of `data`), is told each capture joint's index in the take,
/// null for a joint left out - so that roles found among the capture's joints (`codecs.bvh.findRoles`) name the
/// take's. Everything returned is allocated from `gpa` and owned by the caller (`Take.deinit`); `data` stays the
/// caller's.
pub fn takeOfCapture(
    gpa: Allocator,
    data: codecs.bvh.Data,
    rule: JointRule,
    reading: CaptureReading,
    out_take_joint_of: ?[]?usize,
) !Take {
    const file_joint_count: usize = data.joints.len;
    // Which of the file's joints are kept, and each kept joint's index among the kept: a joint is kept if it is no
    // end site (or an end site `reading` keeps), its name is not dropped, and its parent was kept.
    const kept_index_of: []?usize = try gpa.alloc(?usize, file_joint_count);
    defer gpa.free(kept_index_of);
    var kept_count: usize = 0;
    for (data.joints, 0..) |joint, file_joint| {
        kept_index_of[file_joint] = null;
        const end_site_kept: bool = joint.end_site and findScalar(usize, reading.kept_end_sites, file_joint) != null;
        const left_out: bool = (joint.end_site and !end_site_kept) or rule.dropsName(joint.name);
        if (left_out) {
            continue;
        }
        if (joint.parent >= 0) {
            const parent_kept: bool = kept_index_of[@intCast(joint.parent)] != null;
            if (!parent_kept) {
                continue;
            }
        }
        kept_index_of[file_joint] = kept_count;
        kept_count += 1;
    }
    if (kept_count == 0) {
        return error.NoJointKept;
    }
    if (out_take_joint_of) |take_joint_of| {
        assertf(take_joint_of.len == file_joint_count, @src(), "takeOfCapture: {d} slots for {d} joints", .{
            take_joint_of.len,
            file_joint_count,
        });
        @memcpy(take_joint_of, kept_index_of);
    }
    // The skeleton.
    const names: [][]const u8 = try gpa.alloc([]const u8, kept_count);
    var names_made: usize = 0;
    errdefer {
        for (names[0..names_made]) |name| {
            gpa.free(name);
        }
        gpa.free(names);
    }
    const parents: []i32 = try gpa.alloc(i32, kept_count);
    errdefer gpa.free(parents);
    const offsets: []Vec = try gpa.alloc(Vec, kept_count);
    errdefer gpa.free(offsets);
    for (data.joints, 0..) |joint, file_joint| {
        const kept: usize = kept_index_of[file_joint] orelse continue;
        names[kept] = try gpa.dupe(u8, joint.name);
        names_made += 1;
        parents[kept] = if (joint.parent < 0) -1 else @intCast(kept_index_of[@intCast(joint.parent)].?);
        const offset_in_capture_units: Vec = vec(joint.offset[0], joint.offset[1], joint.offset[2]);
        offsets[kept] = inTakeUnits(offset_in_capture_units, reading);
    }
    // Every frame's local transforms, the channels consumed in the file's order whether their joint is kept or not.
    const frame_count: usize = data.frame_count;
    const local_positions: []Vec = try gpa.alloc(Vec, frame_count * kept_count);
    errdefer gpa.free(local_positions);
    const local_rotations: []Quat = try gpa.alloc(Quat, frame_count * kept_count);
    errdefer gpa.free(local_rotations);
    for (0..frame_count) |frame| {
        const row: []const f32 = data.frame(frame);
        var column: usize = 0;
        for (data.joints, 0..) |joint, file_joint| {
            var position_in_capture_units: Vec = vec(joint.offset[0], joint.offset[1], joint.offset[2]);
            var rotation: Quat = quat_identity;
            for (joint.channels) |channel| {
                const value: f32 = row[column];
                column += 1;
                switch (channel) {
                    .x_position => position_in_capture_units[0] = value,
                    .y_position => position_in_capture_units[1] = value,
                    .z_position => position_in_capture_units[2] = value,
                    .x_rotation => rotation = qmul(rotation, quatFromAxisAngle(vec(1, 0, 0), radFromDeg(value))),
                    .y_rotation => rotation = qmul(rotation, quatFromAxisAngle(vec(0, 1, 0), radFromDeg(value))),
                    .z_rotation => rotation = qmul(rotation, quatFromAxisAngle(vec(0, 0, 1), radFromDeg(value))),
                }
            }
            const kept: usize = kept_index_of[file_joint] orelse continue;
            const index: usize = frame * kept_count + kept;
            local_positions[index] = inTakeUnits(position_in_capture_units, reading);
            const capture_is_z_up: bool = reading.up_axis == .z;
            local_rotations[index] = if (capture_is_z_up) rotationTurnedOntoYUp(rotation) else rotation;
        }
    }
    // Each joint's rotations continuous in sign, frame after frame.
    for (1..frame_count) |frame| {
        for (0..kept_count) |joint| {
            const before: Quat = local_rotations[(frame - 1) * kept_count + joint];
            const now: *Quat = &local_rotations[frame * kept_count + joint];
            if (dot4(now.*, before) < 0) {
                now.* = -now.*;
            }
        }
    }
    const take: Take = .{
        .skeleton = .{ .names = names, .parents = parents, .offsets = offsets },
        .frame_count = frame_count,
        .frame_seconds = data.frame_time,
        .local_positions = local_positions,
        .local_rotations = local_rotations,
    };
    return take;
}

/// A TAKE MADE FROM A PARSED CAPTURE `data` - a BVH's text parsed, or a baked take loaded (`codecs.bvh.loadBakedTake`,
/// the same numbers) - read as a LAFAN1 BVH is: centimetres, y up, no end site (`takeOfCapture`, its defaults).
pub fn takeFromCapture(gpa: Allocator, data: codecs.bvh.Data, rule: JointRule) !Take {
    return takeOfCapture(gpa, data, rule, .{}, null);
}

/// A TAKE READ FROM A BVH's TEXT `bvh_source` - parsed, then made a take (`takeFromCapture`). Everything returned is
/// allocated from `gpa` and owned by the caller (`Take.deinit`).
pub fn readTake(gpa: Allocator, bvh_source: []const u8, rule: JointRule) !Take {
    var data: codecs.bvh.Data = try codecs.bvh.parse(gpa, bvh_source, null);
    defer data.deinit();
    return takeFromCapture(gpa, data, rule);
}

/// A copy of `skeleton`, every part allocated from `gpa` and owned by the caller.
pub fn copySkeleton(gpa: Allocator, skeleton: Skeleton) !Skeleton {
    const count: usize = skeleton.jointCount();
    const names: [][]const u8 = try gpa.alloc([]const u8, count);
    var names_made: usize = 0;
    errdefer {
        for (names[0..names_made]) |name| {
            gpa.free(name);
        }
        gpa.free(names);
    }
    for (skeleton.names, 0..) |name, joint| {
        names[joint] = try gpa.dupe(u8, name);
        names_made += 1;
    }
    const parents: []i32 = try gpa.dupe(i32, skeleton.parents);
    errdefer gpa.free(parents);
    const offsets: []Vec = try gpa.dupe(Vec, skeleton.offsets);
    const copy: Skeleton = .{ .names = names, .parents = parents, .offsets = offsets };
    return copy;
}

/// The longest joint name `mirrorPartners` swaps a side in.
const longest_joint_name: usize = 128;

/// EACH JOINT's MIRROR PARTNER (the reference's `mirror_bones`): for a name that holds "Right" and whose every "Right"
/// made "Left" names a joint, that joint; for one that holds "Left", likewise the other way; otherwise the joint
/// itself (the spine, the head). `out_partners` holds one index a joint.
fn mirrorPartners(skeleton: Skeleton, out_partners: []usize) void {
    for (skeleton.names, 0..) |name, joint| {
        out_partners[joint] = joint;
        const sides = [2][2][]const u8{ .{ "Right", "Left" }, .{ "Left", "Right" } };
        for (sides) |side| {
            const has_side: bool = indexOf(u8, name, side[0]) != null;
            if (!has_side) {
                continue;
            }
            const swapped_size: usize = std.mem.replacementSize(u8, name, side[0], side[1]);
            assertf(swapped_size <= longest_joint_name, @src(), "mirrorPartners: the name {s} is too long", .{name});
            var swapped_buffer: [longest_joint_name]u8 = undefined;
            _ = std.mem.replace(u8, name, side[0], side[1], &swapped_buffer);
            const swapped: []const u8 = swapped_buffer[0..swapped_size];
            if (skeleton.jointNamed(swapped)) |partner| {
                out_partners[joint] = partner;
                break;
            }
        }
    }
}

/// THE TAKE MIRRORED, left for right (the reference's mirroring): every frame's global transforms by forward
/// kinematics; each joint given its mirror partner's (`mirrorPartners`), reflected across the plane x = 0 - the
/// position's x negated, the rotation's y and z (`reflectedPosition`, `reflectedRotation`); and the result brought back
/// to local transforms by inverse kinematics. A walk that steps with its left foot steps, mirrored, with its right,
/// where the left was in the mirror. Its skeleton is the take's own. Everything returned is allocated from `gpa` and
/// owned by the caller; scratch freed before the return.
pub fn mirrorTake(gpa: Allocator, take: Take) !Take {
    const joint_count: usize = take.skeleton.jointCount();
    const frame_count: usize = take.frame_count;
    const partners: []usize = try gpa.alloc(usize, joint_count);
    defer gpa.free(partners);
    mirrorPartners(take.skeleton, partners);
    const global_positions: []Vec = try gpa.alloc(Vec, joint_count);
    defer gpa.free(global_positions);
    const global_rotations: []Quat = try gpa.alloc(Quat, joint_count);
    defer gpa.free(global_rotations);
    const mirrored_positions: []Vec = try gpa.alloc(Vec, joint_count);
    defer gpa.free(mirrored_positions);
    const mirrored_rotations: []Quat = try gpa.alloc(Quat, joint_count);
    defer gpa.free(mirrored_rotations);
    var skeleton: Skeleton = try copySkeleton(gpa, take.skeleton);
    errdefer skeleton.deinit(gpa);
    const local_positions: []Vec = try gpa.alloc(Vec, frame_count * joint_count);
    errdefer gpa.free(local_positions);
    const local_rotations: []Quat = try gpa.alloc(Quat, frame_count * joint_count);
    errdefer gpa.free(local_rotations);
    const parents: []const i32 = take.skeleton.parents;
    for (0..frame_count) |frame| {
        const first: usize = frame * joint_count;
        const frame_positions: []const Vec = take.local_positions[first..][0..joint_count];
        const frame_rotations: []const Quat = take.local_rotations[first..][0..joint_count];
        forwardKinematics(parents, frame_positions, frame_rotations, global_positions, global_rotations);
        for (partners, 0..) |partner, joint| {
            mirrored_positions[joint] = reflectedPosition(global_positions[partner]);
            mirrored_rotations[joint] = reflectedRotation(global_rotations[partner]);
        }
        const out_positions: []Vec = local_positions[first..][0..joint_count];
        const out_rotations: []Quat = local_rotations[first..][0..joint_count];
        inverseKinematics(parents, mirrored_positions, mirrored_rotations, out_positions, out_rotations);
        // Made unit again: forward then inverse kinematics multiply quaternions down the chain without normalising,
        // and an end joint twelve levels down comes back a part or two in a hundred thousand short of unit - the
        // same rotation, at a length the two-axis encoding does not expect.
        for (out_rotations) |*rotation| {
            rotation.* = normalizeQuat(rotation.*);
        }
    }
    const mirrored: Take = .{
        .skeleton = skeleton,
        .frame_count = frame_count,
        .frame_seconds = take.frame_seconds,
        .local_positions = local_positions,
        .local_rotations = local_rotations,
    };
    return mirrored;
}

/// THE TURN ABOUT THE VERTICAL THAT BRINGS ONE ROOT NEAREST ANOTHER: the turn from `from` to `to`, to from^-1, split
/// into a swing off the vertical and a twist about it - its quaternion's vector part kept along y alone, then made
/// unit - and the twist kept. A body lying face down has its forward axis on the floor's normal and no heading on the
/// floor to read, but the twist of the whole turn is defined whatever the tilt: of the turns about the vertical, the
/// one nearest the whole turn. The identity where the turn has no twist at all (a half turn about a level axis).
pub fn yawBetween(from: Quat, to: Quat) Quat {
    const turn: Quat = qmul(to, conjugate(from));
    const twist: Quat = .{ 0, turn[1], 0, turn[3] };
    return normalizeQuat(twist);
}

/// A joint of the follow as `carryIntoTake` places it: its local place and turn.
const PlacedJoint = struct {
    place: Vec,
    turn: Quat,
};

/// WHERE `carryIntoTake` PUTS THE FOLLOW: its root turned by `yaw` about the vertical and moved by `across` on the
/// floor; every other joint's local transform as it is.
const FollowPlacement = struct {
    yaw: Quat,
    across: Vec,

    /// Joint `joint_index` of the follow's frame whose root is at `frame_start` (`Take.at(frame, 0)`), placed.
    fn joint(
        placement: FollowPlacement,
        follow: Take,
        frame_start: usize,
        joint_index: usize,
    ) PlacedJoint {
        const place: Vec = follow.local_positions[frame_start + joint_index];
        const turn: Quat = follow.local_rotations[frame_start + joint_index];
        if (joint_index != 0) {
            const as_it_is: PlacedJoint = .{ .place = place, .turn = turn };
            return as_it_is;
        }
        const placed_root: PlacedJoint = .{
            .place = rotate(placement.yaw, place) + placement.across,
            .turn = qmul(placement.yaw, turn),
        };
        return placed_root;
    }
};

/// A TAKE CARRIED ON BY ANOTHER: `lead`'s frames, then `follow`'s `follow_count` frames after its frame
/// `follow_from` - the follow placed where the lead ends, and the lead's last pose carried into it.
///
///     placed     the follow's root turned about the vertical (`yawBetween` its root at frame `follow_from` and the
///                lead's last) and moved across the floor, so that it lies where the lead's ends, turned as it is: the
///                follow begins where the lead stops, wherever either was captured
///     carried    the difference left between the lead's last pose and the follow's placed frame `follow_from` -
///                each joint's turn o = r_lead r_follow^-1 and place d = p_lead - p_follow - added to the frames
///                after it, fading from the whole of it to none over `blend_frames` frames:
///
///                    r' = slerp(1, o, 1 - s(k / K)) r          p' = p + (1 - s(k / K)) d
///
///                k the frames since `follow_from`, K `blend_frames`, s the cubic ease (`zm.smoothStep01`) - so the
///                follow's frame `follow_from` would be the lead's last exactly, and its motion takes over from there
///                with no jump in pose and none in velocity at either end of the fade
///
/// A lead that ends lying in some pose - a body thrown down - goes on into a follow that rises from a lie like it:
/// its first frames bring the limbs from the lead's lie to the follow's while the follow's own motion begins. Both
/// takes share a skeleton (the root joint 0, its local transform its global one) and a frame time, and each joint's
/// turns are kept continuous in sign across the join, as `readTake` keeps them. The take's slices and skeleton from
/// `gpa` (`Take.deinit`); the scratch freed before the return.
pub fn carryIntoTake(
    gpa: Allocator,
    lead: Take,
    follow: Take,
    follow_from: usize,
    follow_count: usize,
    blend_frames: usize,
) !Take {
    const joint_count: usize = lead.skeleton.jointCount();
    assertf(follow.skeleton.jointCount() == joint_count, @src(), "a lead of {d} joints, a follow of {d}", .{
        joint_count,
        follow.skeleton.jointCount(),
    });
    const fits: bool = lead.frame_count > 0 and follow_from + follow_count < follow.frame_count and blend_frames > 0;
    assertf(fits, @src(), "{d} frames after frame {d} of {d}, a lead of {d}, a fade of {d}", .{
        follow_count,
        follow_from,
        follow.frame_count,
        lead.frame_count,
        blend_frames,
    });
    const frame_count: usize = lead.frame_count + follow_count;
    var skeleton: Skeleton = try copySkeleton(gpa, lead.skeleton);
    errdefer skeleton.deinit(gpa);
    const local_positions: []Vec = try gpa.alloc(Vec, frame_count * joint_count);
    errdefer gpa.free(local_positions);
    const local_rotations: []Quat = try gpa.alloc(Quat, frame_count * joint_count);
    errdefer gpa.free(local_rotations);
    const lead_numbers: usize = lead.frame_count * joint_count;
    @memcpy(local_positions[0..lead_numbers], lead.local_positions[0..lead_numbers]);
    @memcpy(local_rotations[0..lead_numbers], lead.local_rotations[0..lead_numbers]);
    // The follow placed: its root turned about the vertical and moved across the floor onto the lead's last.
    const lead_last: usize = lead.at(lead.frame_count - 1, 0);
    const follow_start: usize = follow.at(follow_from, 0);
    const yaw: Quat = yawBetween(follow.local_rotations[follow_start], lead.local_rotations[lead_last]);
    const placed_start: Vec = rotate(yaw, follow.local_positions[follow_start]);
    const lead_place: Vec = lead.local_positions[lead_last];
    const across: Vec = vec(lead_place[0] - placed_start[0], 0, lead_place[2] - placed_start[2]);
    const placement: FollowPlacement = .{ .yaw = yaw, .across = across };
    // What is carried: each joint's turn and place at the follow's frame `follow_from`, placed, against the lead's
    // last.
    const carried_turns: []Quat = try gpa.alloc(Quat, joint_count);
    defer gpa.free(carried_turns);
    const carried_places: []Vec = try gpa.alloc(Vec, joint_count);
    defer gpa.free(carried_places);
    for (carried_turns, carried_places, 0..) |*carried_turn, *carried_place, joint| {
        const placed: PlacedJoint = placement.joint(follow, follow_start, joint);
        carried_place.* = lead.local_positions[lead_last + joint] - placed.place;
        carried_turn.* = qmul(lead.local_rotations[lead_last + joint], conjugate(placed.turn));
    }
    // The frames after it, the carried difference fading.
    for (1..follow_count + 1) |since_start| {
        const source: usize = follow.at(follow_from + since_start, 0);
        const target: usize = (lead.frame_count + since_start - 1) * joint_count;
        const done: f32 = _f32(since_start) / _f32(blend_frames);
        const carried_share: f32 = 1 - smoothStep01(done);
        for (carried_turns, carried_places, 0..) |carried_turn, carried_place, joint| {
            const placed: PlacedJoint = placement.joint(follow, source, joint);
            const faded_turn: Quat = slerp(quat_identity, carried_turn, carried_share);
            local_positions[target + joint] = placed.place + splat(carried_share) * carried_place;
            var turn: Quat = normalizeQuat(qmul(faded_turn, placed.turn));
            // Continuous in sign: the turn nearer the frame before's.
            if (dot4(turn, local_rotations[target - joint_count + joint]) < 0) {
                turn = -turn;
            }
            local_rotations[target + joint] = turn;
        }
    }
    const carried: Take = .{
        .skeleton = skeleton,
        .frame_count = frame_count,
        .frame_seconds = lead.frame_seconds,
        .local_positions = local_positions,
        .local_rotations = local_rotations,
    };
    return carried;
}

/// One component of every frame's `vectors` of bone `bone` (frame-major, `bone_count` a frame), as a series.
fn componentSeries(
    vectors: []const Vec,
    bone_count: usize,
    bone: usize,
    comptime component: usize,
    out_series: []f32,
) void {
    for (out_series, 0..) |*value, frame| {
        value.* = vectors[frame * bone_count + bone][component];
    }
}

/// THE TAKE PREPARED (`PreparedTake`, the reference's own steps, `Preparation`'s numbers):
///
///   THE SIMULATION BONE. Its position: the global position of `simulation_position_joint` (Spine2) with its height
///   made 0, its x and z each smoothed by the cubic Savitzky-Golay filter over 31 frames. Its direction: the global
///   rotation of `simulation_rotation_joint` (the hips) applied to their forward axis, flattened onto the floor and
///   made unit, smoothed over 61 frames, made unit again. Its rotation: the turn about the vertical from +z onto that
///   direction (`rotationBetween`). The bone is prepended as the new root.
///   THE HIPS LOCAL TO IT: their position the simulation bone's inverse applied to their offset from it, their rotation
///   its inverse composed with theirs. Every other joint is local to its parent already.
///   VELOCITIES of every bone's local transforms (`velocitiesOverFrames`, `angularVelocitiesOverFrames`).
///   CONTACTS: each of the two contact joints' global speed - by forward kinematics with velocities - under
///   `contact_speed`, then voted over `contact_vote_frames` frames (`medianFilterNearest`).
///
/// The take must hold both simulation joints and both contact joints, and at least `direction_window` frames.
/// Everything returned is allocated from `gpa` and owned by the caller; scratch freed before the return.
pub fn prepareTake(gpa: Allocator, take: Take, preparation: Preparation) !PreparedTake {
    const joint_count: usize = take.skeleton.jointCount();
    const frame_count: usize = take.frame_count;
    const position_joint: usize = take.skeleton.jointNamed(preparation.simulation_position_joint) orelse
        return error.SimulationJointMissing;
    const rotation_joint: usize = take.skeleton.jointNamed(preparation.simulation_rotation_joint) orelse
        return error.SimulationJointMissing;
    const take_root: usize = 0;
    assertf(take.skeleton.parents[take_root] < 0, @src(), "prepareTake: the take's first joint is not its root", .{});
    const frames_per_second: f32 = 1.0 / take.frame_seconds;

    // The take's global transforms, frame after frame: what the simulation bone is read from.
    const global_positions: []Vec = try gpa.alloc(Vec, frame_count * joint_count);
    defer gpa.free(global_positions);
    const global_rotations: []Quat = try gpa.alloc(Quat, frame_count * joint_count);
    defer gpa.free(global_rotations);
    for (0..frame_count) |frame| {
        const first: usize = frame * joint_count;
        forwardKinematics(
            take.skeleton.parents,
            take.local_positions[first..][0..joint_count],
            take.local_rotations[first..][0..joint_count],
            global_positions[first..][0..joint_count],
            global_rotations[first..][0..joint_count],
        );
    }

    // THE SIMULATION BONE's POSITION: on the floor, its x and z smoothed.
    const series: []f32 = try gpa.alloc(f32, frame_count);
    defer gpa.free(series);
    const smoothed: []f32 = try gpa.alloc(f32, frame_count);
    defer gpa.free(smoothed);
    const simulation_positions: []Vec = try gpa.alloc(Vec, frame_count);
    defer gpa.free(simulation_positions);
    const position_filter: SavitzkyGolay = .{
        .window = preparation.position_window,
        .polynomial_order = preparation.polynomial_order,
    };
    for (simulation_positions) |*position| {
        position.* = splat(0);
    }
    const floor_components = [2]usize{ 0, 2 };
    inline for (floor_components) |component| {
        componentSeries(global_positions, joint_count, position_joint, component, series);
        try savitzkyGolay(gpa, position_filter, series, smoothed);
        for (simulation_positions, smoothed) |*position, value| {
            position.*[component] = value;
        }
    }

    // ITS DIRECTION: the hips' forward axis on the floor, unit, smoothed, unit again; and the turn onto it.
    const directions: []Vec = try gpa.alloc(Vec, frame_count);
    defer gpa.free(directions);
    for (directions, 0..) |*direction, frame| {
        const hips_rotation: Quat = global_rotations[frame * joint_count + rotation_joint];
        const forward_in_world: Vec = rotate(hips_rotation, preparation.forward_axis);
        const on_the_floor: Vec = switch (preparation.direction_reading) {
            .flattened => vec(forward_in_world[0], 0, forward_in_world[2]),
            .untilted => untiltedDirection(hips_rotation, preparation.forward_axis),
        };
        direction.* = on_the_floor / splat(length3(on_the_floor));
    }
    const direction_filter: SavitzkyGolay = .{
        .window = preparation.direction_window,
        .polynomial_order = preparation.polynomial_order,
    };
    inline for (floor_components) |component| {
        componentSeries(directions, 1, 0, component, series);
        try savitzkyGolay(gpa, direction_filter, series, smoothed);
        for (directions, smoothed) |*direction, value| {
            direction.*[component] = value;
        }
    }
    const forward_at_rest: Vec = vec(0, 0, 1);
    const simulation_rotations: []Quat = try gpa.alloc(Quat, frame_count);
    defer gpa.free(simulation_rotations);
    for (simulation_rotations, directions) |*rotation, *direction| {
        direction.* = direction.* / splat(length3(direction.*));
        rotation.* = rotationBetween(forward_at_rest, direction.*);
    }

    // THE PREPARED SKELETON: the simulation bone first, the take's joints after it, each parent one further on.
    const bone_count: usize = joint_count + 1;
    const names: [][]const u8 = try gpa.alloc([]const u8, bone_count);
    var names_made: usize = 0;
    errdefer {
        for (names[0..names_made]) |name| {
            gpa.free(name);
        }
        gpa.free(names);
    }
    names[0] = try gpa.dupe(u8, simulation_bone_name);
    names_made += 1;
    for (take.skeleton.names, 1..) |name, bone| {
        names[bone] = try gpa.dupe(u8, name);
        names_made += 1;
    }
    const parents: []i32 = try gpa.alloc(i32, bone_count);
    errdefer gpa.free(parents);
    const offsets: []Vec = try gpa.alloc(Vec, bone_count);
    errdefer gpa.free(offsets);
    parents[0] = -1;
    offsets[0] = splat(0);
    for (take.skeleton.parents, take.skeleton.offsets, 1..) |parent, offset, bone| {
        parents[bone] = if (parent < 0) 0 else parent + 1;
        offsets[bone] = offset;
    }

    // THE PREPARED LOCALS: the simulation bone in the world, the hips local to it, the rest as the take holds them.
    const local_positions: []Vec = try gpa.alloc(Vec, frame_count * bone_count);
    errdefer gpa.free(local_positions);
    const local_rotations: []Quat = try gpa.alloc(Quat, frame_count * bone_count);
    errdefer gpa.free(local_rotations);
    for (0..frame_count) |frame| {
        const simulation_position: Vec = simulation_positions[frame];
        const simulation_rotation: Quat = simulation_rotations[frame];
        const into_simulation_frame: Quat = conjugate(simulation_rotation);
        const prepared_first: usize = frame * bone_count;
        const take_first: usize = frame * joint_count;
        local_positions[prepared_first] = simulation_position;
        local_rotations[prepared_first] = simulation_rotation;
        for (0..joint_count) |joint| {
            local_positions[prepared_first + 1 + joint] = take.local_positions[take_first + joint];
            local_rotations[prepared_first + 1 + joint] = take.local_rotations[take_first + joint];
        }
        const hips: usize = prepared_first + 1 + take_root;
        const hips_offset_in_world: Vec = take.local_positions[take_first + take_root] - simulation_position;
        local_positions[hips] = rotate(into_simulation_frame, hips_offset_in_world);
        local_rotations[hips] = qmul(into_simulation_frame, take.local_rotations[take_first + take_root]);
    }

    // VELOCITIES.
    const local_velocities: []Vec = try gpa.alloc(Vec, frame_count * bone_count);
    errdefer gpa.free(local_velocities);
    const local_angular_velocities: []Vec = try gpa.alloc(Vec, frame_count * bone_count);
    errdefer gpa.free(local_angular_velocities);
    velocitiesOverFrames(frame_count, bone_count, frames_per_second, local_positions, local_velocities);
    angularVelocitiesOverFrames(frame_count, bone_count, frames_per_second, local_rotations, local_angular_velocities);

    // CONTACTS: the two toes' global speeds, under the threshold, then voted.
    var contact_bones: [2]usize = undefined;
    for (&contact_bones, preparation.contact_joints) |*contact_bone, contact_name| {
        const joint: usize = take.skeleton.jointNamed(contact_name) orelse return error.ContactJointMissing;
        contact_bone.* = joint + 1;
    }
    const scratch_positions: []Vec = try gpa.alloc(Vec, bone_count);
    defer gpa.free(scratch_positions);
    const scratch_rotations: []Quat = try gpa.alloc(Quat, bone_count);
    defer gpa.free(scratch_rotations);
    const global_velocities: []Vec = try gpa.alloc(Vec, bone_count);
    defer gpa.free(global_velocities);
    const global_angular_velocities: []Vec = try gpa.alloc(Vec, bone_count);
    defer gpa.free(global_angular_velocities);
    const raw_contacts: []f32 = try gpa.alloc(f32, 2 * frame_count);
    defer gpa.free(raw_contacts);
    for (0..frame_count) |frame| {
        const first: usize = frame * bone_count;
        forwardKinematicsWithVelocities(
            parents,
            local_positions[first..][0..bone_count],
            local_rotations[first..][0..bone_count],
            local_velocities[first..][0..bone_count],
            local_angular_velocities[first..][0..bone_count],
            scratch_positions,
            scratch_rotations,
            global_velocities,
            global_angular_velocities,
        );
        for (contact_bones, 0..) |contact_bone, side| {
            const speed: f32 = length3(global_velocities[contact_bone]);
            const is_slow: bool = speed < preparation.contact_speed;
            raw_contacts[side * frame_count + frame] = if (is_slow) 1 else 0;
        }
    }
    const contacts: []f32 = try gpa.alloc(f32, 2 * frame_count);
    errdefer gpa.free(contacts);
    const voted: []f32 = try gpa.alloc(f32, frame_count);
    defer gpa.free(voted);
    for (0..2) |side| {
        const side_raw: []const f32 = raw_contacts[side * frame_count ..][0..frame_count];
        medianFilterNearest(preparation.contact_vote_frames, side_raw, voted);
        for (voted, 0..) |contact, frame| {
            contacts[2 * frame + side] = contact;
        }
    }

    const prepared: PreparedTake = .{
        .skeleton = .{ .names = names, .parents = parents, .offsets = offsets },
        .frame_count = frame_count,
        .frame_seconds = take.frame_seconds,
        .local_positions = local_positions,
        .local_rotations = local_rotations,
        .local_velocities = local_velocities,
        .local_angular_velocities = local_angular_velocities,
        .contacts = contacts,
    };
    return prepared;
}

// ------------------------------------------------------------------------------------------------------------------
// THE POSE VECTOR: one frame of a prepared take as the numbers the flow reads and predicts
// ------------------------------------------------------------------------------------------------------------------

/// THE KINDS OF NUMBER IN A POSE VECTOR, in the vector's order (the reference's `X`, train.py:590-598). Each kind is
/// normalised by one scale of its own (`PoseStatistics.scales`), so that a kind of many numbers - the rotations - and a
/// kind of three - the root's velocity - weigh alike in a network's first layer.
///
///     root_velocity           the simulation bone's velocity, seen from its own frame                      3
///     root_angular_velocity   its angular velocity, seen from its own frame                                3
///     hips_position           the hips' position local to the simulation bone                              3
///     rotations               every bone's local rotation but the simulation bone's, as two axes           6 a bone
///     hips_velocity           the hips' local velocity                                                     3
///     angular_velocities      every bone's local angular velocity but the simulation bone's                3 a bone
///     contacts                the left toe's contact, then the right's: 1 down, 0 up                       2
///
/// And, in a layout that has them (`PoseLayout.has_limbs`), what `addLimbs` reads, the left limb's before the right's:
///
///     toe_places              the toes' places, seen from the simulation bone                              6
///     toe_velocities          their velocities in the world, seen from the simulation bone of the frame    6
///                             before: a foot that stands has none
///     hand_places             the hands' places, seen from the simulation bone                             6
pub const PoseKind = enum(u8) {
    root_velocity,
    root_angular_velocity,
    hips_position,
    rotations,
    hips_velocity,
    angular_velocities,
    contacts,
    toe_places,
    toe_velocities,
    hand_places,
};

/// Where a kind's numbers lie in a pose vector: the first, and how many.
pub const PoseRange = struct {
    first: usize,
    count: usize,
};

/// THE POSE VECTOR's LAYOUT for a prepared skeleton of `bone_count` bones, the simulation bone first: 14 + 9 (B - 1)
/// numbers - for Geno's 35 joints and the simulation bone, 329 - and the limbs' 18 where it has them.
pub const PoseLayout = struct {
    bone_count: usize,
    has_limbs: bool = false,

    pub fn ofSkeleton(skeleton: Skeleton) PoseLayout {
        const layout: PoseLayout = .{ .bone_count = skeleton.jointCount() };
        return layout;
    }

    /// A prepared take's: with the limbs' numbers where they were read (`addLimbs`).
    pub fn ofTake(prepared: PreparedTake) PoseLayout {
        return .{ .bone_count = prepared.skeleton.jointCount(), .has_limbs = prepared.limbs.len > 0 };
    }

    /// How many numbers of `kind` the vector holds.
    pub fn countOf(layout: PoseLayout, kind: PoseKind) usize {
        const bones_after_the_root: usize = layout.bone_count - 1;
        return switch (kind) {
            .root_velocity, .root_angular_velocity, .hips_position, .hips_velocity => 3,
            .rotations => 6 * bones_after_the_root,
            .angular_velocities => 3 * bones_after_the_root,
            .contacts => 2,
            .toe_places, .toe_velocities, .hand_places => if (layout.has_limbs) 6 else 0,
        };
    }

    /// Where `kind`'s numbers lie: after every kind before it.
    pub fn rangeOf(layout: PoseLayout, kind: PoseKind) PoseRange {
        var first: usize = 0;
        for (std.enums.values(PoseKind)) |earlier| {
            if (earlier == kind) {
                break;
            }
            first += layout.countOf(earlier);
        }
        const range: PoseRange = .{ .first = first, .count = layout.countOf(kind) };
        return range;
    }

    /// The vector's length: the hands' places are its last numbers, or without the limbs the contacts.
    pub fn width(layout: PoseLayout) usize {
        const last: PoseRange = layout.rangeOf(.hand_places);
        return last.first + last.count;
    }
};

/// A BONE's WEIGHT IN THE AUTOENCODER's LOSS (the reference's `weights_mesh`, train.py:28-107): the share of a skinned
/// mesh's error that comes from the bone alone being off - Holden's joint error propagation - so the hips carry a
/// quarter of it and an end joint almost none. The reference's table less its fingers, which Geno's captures do not
/// have; null for a bone it does not name.
pub fn referenceBoneWeight(name: []const u8) ?f32 {
    const BoneWeight = struct { name: []const u8, weight: f32 };
    const table = [_]BoneWeight{
        .{ .name = "Simulation", .weight = 0.00000000 },
        .{ .name = "Hips", .weight = 0.27088639 },
        .{ .name = "Spine", .weight = 0.12776886 },
        .{ .name = "Spine1", .weight = 0.10730254 },
        .{ .name = "Spine2", .weight = 0.08733685 },
        .{ .name = "Spine3", .weight = 0.07508411 },
        .{ .name = "Neck", .weight = 0.00838600 },
        .{ .name = "Neck1", .weight = 0.00639638 },
        .{ .name = "Head", .weight = 0.00515253 },
        .{ .name = "HeadEnd", .weight = 0.00063045 },
        .{ .name = "RightShoulder", .weight = 0.02654437 },
        .{ .name = "RightArm", .weight = 0.02060832 },
        .{ .name = "RightForeArm", .weight = 0.00825604 },
        .{ .name = "RightHand", .weight = 0.00213240 },
        .{ .name = "RightForeArmEnd", .weight = 0.00063045 },
        .{ .name = "RightArmEnd", .weight = 0.00063045 },
        .{ .name = "LeftShoulder", .weight = 0.02739252 },
        .{ .name = "LeftArm", .weight = 0.02113067 },
        .{ .name = "LeftForeArm", .weight = 0.00849728 },
        .{ .name = "LeftHand", .weight = 0.00210641 },
        .{ .name = "LeftForeArmEnd", .weight = 0.00063045 },
        .{ .name = "LeftArmEnd", .weight = 0.00063045 },
        .{ .name = "RightUpLeg", .weight = 0.05690333 },
        .{ .name = "RightLeg", .weight = 0.02043630 },
        .{ .name = "RightFoot", .weight = 0.00305942 },
        .{ .name = "RightToeBase", .weight = 0.00080056 },
        .{ .name = "RightToeBaseEnd", .weight = 0.00063045 },
        .{ .name = "RightLegEnd", .weight = 0.00063045 },
        .{ .name = "RightUpLegEnd", .weight = 0.00063045 },
        .{ .name = "LeftUpLeg", .weight = 0.05668447 },
        .{ .name = "LeftLeg", .weight = 0.02033588 },
        .{ .name = "LeftFoot", .weight = 0.00289429 },
        .{ .name = "LeftToeBase", .weight = 0.00078392 },
        .{ .name = "LeftToeBaseEnd", .weight = 0.00063045 },
        .{ .name = "LeftLegEnd", .weight = 0.00063045 },
        .{ .name = "LeftUpLegEnd", .weight = 0.00063045 },
    };
    for (table) |entry| {
        if (eql(u8, entry.name, name)) {
            return entry.weight;
        }
    }
    return null;
}

/// THE POSE VECTOR's WEIGHTS IN THE AUTOENCODER's LOSS (the reference's `Xwei`, train.py:614-624), into `out_weights`,
/// the layout's width: 1 for the root's velocity and turn, the hips' place and velocity, and the contacts; and each
/// joint's six rotation numbers and three angular velocity numbers its bone's weight (`referenceBoneWeight`) times the
/// count of bones after the simulation bone - so a joint of average weight weighs about 1, the hips nearly 10, an end
/// joint a fiftieth. `bone_names` are the prepared skeleton's, the simulation bone first. An error where a bone has
/// no weight.
pub fn writePoseWeights(
    layout: PoseLayout,
    bone_names: []const []const u8,
    out_weights: []f32,
) error{BoneWithoutWeight}!void {
    assertf(bone_names.len == layout.bone_count, @src(), "{d} names for {d} bones", .{
        bone_names.len,
        layout.bone_count,
    });
    assertf(out_weights.len == layout.width(), @src(), "{d} weights for a pose of {d}", .{
        out_weights.len,
        layout.width(),
    });
    @memset(out_weights, 1);
    const bones_after_the_root: f32 = _f32(layout.bone_count - 1);
    const rotations: PoseRange = layout.rangeOf(.rotations);
    const angular_velocities: PoseRange = layout.rangeOf(.angular_velocities);
    for (bone_names[1..], 0..) |name, joint| {
        const bone_weight: f32 = referenceBoneWeight(name) orelse return error.BoneWithoutWeight;
        const weight: f32 = bone_weight * bones_after_the_root;
        @memset(out_weights[rotations.first + 6 * joint ..][0..6], weight);
        @memset(out_weights[angular_velocities.first + 3 * joint ..][0..3], weight);
    }
}

/// Three numbers of `numbers` from `first`, as a vector.
fn loadVecAt(numbers: []const f32, first: usize) Vec {
    return vec(numbers[first], numbers[first + 1], numbers[first + 2]);
}

/// A vector into three numbers of `numbers` from `first`.
fn storeVecAt(numbers: []f32, first: usize, value: Vec) void {
    numbers[first] = value[0];
    numbers[first + 1] = value[1];
    numbers[first + 2] = value[2];
}

/// WHAT HIS FEET AND HANDS ARE, as joints of a prepared skeleton: the left one, then the right.
pub const LimbEnds = struct {
    toes: [2]usize,
    hands: [2]usize,
};

/// The numbers a frame has for them (`PoseKind`): the toes' places, the toes' velocities, the hands' places.
pub const limb_numbers: usize = 18;

/// WHERE HIS FEET AND HANDS ARE in every frame of a prepared take, AND HOW HIS FEET GO OVER THE FLOOR, read by its
/// kinematics into `limbs` (`PoseKind`), from `gpa`.
///
/// A TOE's VELOCITY IS IN THE WORLD: none while the foot stands, however he moves over it. It is what brought the toe
/// from the frame before to this one, turned as the simulation bone was in the frame before: from there, step on step,
/// it leads to where the toe is. The first frame has the second's.
pub fn addLimbs(prepared: *PreparedTake, gpa: Allocator, ends: LimbEnds) !void {
    const skeleton: Skeleton = prepared.skeleton;
    const bone_count: usize = skeleton.jointCount();
    const numbers: []f32 = try gpa.alloc(f32, prepared.frame_count * limb_numbers);
    errdefer gpa.free(numbers);
    const positions: []Vec = try gpa.alloc(Vec, bone_count);
    defer gpa.free(positions);
    const rotations: []Quat = try gpa.alloc(Quat, bone_count);
    defer gpa.free(rotations);
    const a_second: Vec = splat(1 / prepared.frame_seconds);
    var toes_before: [2]Vec = @splat(splat(0));
    var facing_before: Quat = quat_identity;
    for (0..prepared.frame_count) |frame| {
        const first: usize = prepared.at(frame, 0);
        forwardKinematics(
            skeleton.parents,
            prepared.local_positions[first..][0..bone_count],
            prepared.local_rotations[first..][0..bone_count],
            positions,
            rotations,
        );
        const into_his_frame: Quat = conjugate(rotations[0]);
        const of_frame: []f32 = numbers[frame * limb_numbers ..][0..limb_numbers];
        for (ends.toes, ends.hands, &toes_before, 0..) |toe, hand, *toe_before, side| {
            const step: Vec = positions[toe] - toe_before.*;
            storeVecAt(of_frame, 3 * side, rotate(into_his_frame, positions[toe] - positions[0]));
            storeVecAt(of_frame, 6 + 3 * side, rotate(conjugate(facing_before), step * a_second));
            storeVecAt(of_frame, 12 + 3 * side, rotate(into_his_frame, positions[hand] - positions[0]));
            toe_before.* = positions[toe];
        }
        facing_before = rotations[0];
    }
    if (prepared.frame_count > 1) {
        @memcpy(numbers[6..12], numbers[limb_numbers + 6 ..][0..6]);
    }
    gpa.free(prepared.limbs);
    prepared.limbs = numbers;
}

/// FRAME `frame` OF A PREPARED TAKE AS ITS POSE VECTOR (`PoseLayout`, unnormalised), into `out_pose`: the simulation
/// bone's velocity and angular velocity turned into its own frame (the reference's `quat.inv_mul_vec`), the hips' local
/// position, every bone after the simulation bone's local rotation as two axes (`zm.twoAxis`: where it turns x and y -
/// continuous, and free of a quaternion's sign), the hips' local velocity, every such bone's angular velocity, the two
/// contacts, then the limbs' numbers where the take has them.
pub fn writePoseVector(prepared: PreparedTake, frame: usize, out_pose: []f32) void {
    const layout: PoseLayout = .ofTake(prepared);
    assertf(out_pose.len == layout.width(), @src(), "writePoseVector: {d} numbers for a pose of {d}", .{
        out_pose.len,
        layout.width(),
    });
    const root_at: usize = prepared.at(frame, 0);
    const hips_at: usize = prepared.at(frame, 1);
    const into_root_frame: Quat = conjugate(prepared.local_rotations[root_at]);
    const root_velocity: Vec = rotate(into_root_frame, prepared.local_velocities[root_at]);
    const root_angular_velocity: Vec = rotate(into_root_frame, prepared.local_angular_velocities[root_at]);
    storeVecAt(out_pose, layout.rangeOf(.root_velocity).first, root_velocity);
    storeVecAt(out_pose, layout.rangeOf(.root_angular_velocity).first, root_angular_velocity);
    storeVecAt(out_pose, layout.rangeOf(.hips_position).first, prepared.local_positions[hips_at]);
    const rotations: PoseRange = layout.rangeOf(.rotations);
    const angular_velocities: PoseRange = layout.rangeOf(.angular_velocities);
    for (1..layout.bone_count) |bone| {
        const bone_at: usize = prepared.at(frame, bone);
        const axes: [6]f32 = twoAxis(prepared.local_rotations[bone_at]);
        const axes_first: usize = rotations.first + 6 * (bone - 1);
        @memcpy(out_pose[axes_first..][0..6], &axes);
        const angular_first: usize = angular_velocities.first + 3 * (bone - 1);
        storeVecAt(out_pose, angular_first, prepared.local_angular_velocities[bone_at]);
    }
    storeVecAt(out_pose, layout.rangeOf(.hips_velocity).first, prepared.local_velocities[hips_at]);
    const contacts: PoseRange = layout.rangeOf(.contacts);
    out_pose[contacts.first] = prepared.contacts[2 * frame];
    out_pose[contacts.first + 1] = prepared.contacts[2 * frame + 1];
    if (layout.has_limbs) {
        const limbs: []f32 = out_pose[layout.rangeOf(.toe_places).first..][0..limb_numbers];
        @memcpy(limbs, prepared.limbs[frame * limb_numbers ..][0..limb_numbers]);
    }
}

/// A STRETCH OF A PREPARED TAKE the flow learns from: frames [first, first + count) of `prepared` - a cut of a take
/// prepared whole, so that its edges were smoothed with the frames around them, as the reference's ranges are.
pub const TakeRange = struct {
    prepared: *const PreparedTake,
    first: usize,
    count: usize,
};

/// THE POSE VECTORS' STATISTICS over every frame of some ranges (the reference's, train.py:600-632) - how a pose is
/// NORMALISED for the flow, and how a generated one is decoded:
///
///     normalised   x = (p - offset) / scale      the offset each number's mean (`Xoffset`); the scale one a kind - the
///                                                mean of its numbers' standard deviations (`Xscale`)
///     spread       each normalised number's standard deviation (`Xdist`) - 0 for a number that never moves, or
///                  float rounding's 1e-15 where it is computed (an end joint's rotation, as two axes)
///
/// The reference's flow reads its values as they are, normalised, and scales by the spreads what it draws and what it
/// outputs: its source noise is spread x N(0, I) and its velocity spread x V, each number at its own size - a still
/// number gets no noise to speak of, and stays where the data has it (`character_flow_kit`). Every normalised number
/// has a lowest and a highest over the frames: where a generated frame is clipped (the reference's Zmin and Zmax). And
/// every bone's mean local position (the reference's `Xref_pos`): every bone after the hips is posed at it. Every
/// slice is allocated from the `gpa` given to `ofRanges` and freed by `deinit`.
pub const PoseStatistics = struct {
    /// The smallest deviation a kind's scale is: a kind none of whose numbers moves is divided by 1 - where the
    /// reference would divide by zero (no kind of its data, or of ours, is still). And the line between a number that
    /// moves and a STILL one, whose spread is 0 or float rounding's 1e-15: a weighted PCA of the poses leaves a still
    /// number out (`character_flow_kit.PrincipalAxes`).
    pub const stillest_spread: f32 = 1.0e-6;

    layout: PoseLayout,
    frame_seconds: f32,
    offsets: []f32,
    scales: []f32,
    spreads: []f32,
    lowest: []f32,
    highest: []f32,
    reference_positions: []Vec,

    /// The statistics of every frame of `ranges`, all of one prepared skeleton and one frame rate (population
    /// standard deviations, numpy's, summed in f64).
    pub fn ofRanges(gpa: Allocator, ranges: []const TakeRange) !PoseStatistics {
        assertf(ranges.len > 0, @src(), "PoseStatistics.ofRanges: no range", .{});
        const first_take: *const PreparedTake = ranges[0].prepared;
        const layout: PoseLayout = .ofTake(first_take.*);
        const width: usize = layout.width();
        const bone_count: usize = layout.bone_count;
        var frame_count: usize = 0;
        for (ranges) |range| {
            const same_skeleton: bool = range.prepared.skeleton.jointCount() == bone_count;
            assertf(same_skeleton, @src(), "PoseStatistics.ofRanges: skeletons of {d} and {d} bones", .{
                range.prepared.skeleton.jointCount(),
                bone_count,
            });
            assertf(range.first + range.count <= range.prepared.frame_count, @src(), "a range past its take", .{});
            frame_count += range.count;
        }
        assertf(frame_count > 0, @src(), "PoseStatistics.ofRanges: no frame", .{});
        const pose: []f32 = try gpa.alloc(f32, width);
        defer gpa.free(pose);
        const sums: []f64 = try gpa.alloc(f64, width);
        defer gpa.free(sums);
        const square_sums: []f64 = try gpa.alloc(f64, width);
        defer gpa.free(square_sums);
        @memset(sums, 0);
        @memset(square_sums, 0);
        const position_sums: []f64 = try gpa.alloc(f64, 3 * bone_count);
        defer gpa.free(position_sums);
        @memset(position_sums, 0);
        // 1  Every number's mean, and every bone's mean local position.
        for (ranges) |range| {
            for (range.first..range.first + range.count) |frame| {
                writePoseVector(range.prepared.*, frame, pose);
                for (sums, pose) |*sum, number| {
                    sum.* += number;
                }
                for (0..bone_count) |bone| {
                    const position: Vec = range.prepared.local_positions[range.prepared.at(frame, bone)];
                    inline for (0..3) |axis| {
                        position_sums[3 * bone + axis] += position[axis];
                    }
                }
            }
        }
        const count: f64 = _f64(frame_count);
        const offsets: []f32 = try gpa.alloc(f32, width);
        errdefer gpa.free(offsets);
        for (offsets, sums) |*offset, sum| {
            offset.* = @floatCast(sum / count);
        }
        const reference_positions: []Vec = try gpa.alloc(Vec, bone_count);
        errdefer gpa.free(reference_positions);
        for (reference_positions, 0..) |*position, bone| {
            const mean_x: f32 = @floatCast(position_sums[3 * bone] / count);
            const mean_y: f32 = @floatCast(position_sums[3 * bone + 1] / count);
            const mean_z: f32 = @floatCast(position_sums[3 * bone + 2] / count);
            position.* = vec(mean_x, mean_y, mean_z);
        }
        // 2  Every number's standard deviation about its mean.
        for (ranges) |range| {
            for (range.first..range.first + range.count) |frame| {
                writePoseVector(range.prepared.*, frame, pose);
                for (square_sums, pose, offsets) |*square_sum, number, offset| {
                    const deviation: f64 = number - offset;
                    square_sum.* += deviation * deviation;
                }
            }
        }
        const deviations: []f32 = try gpa.alloc(f32, width);
        defer gpa.free(deviations);
        for (deviations, square_sums) |*deviation, square_sum| {
            deviation.* = @floatCast(@sqrt(square_sum / count));
        }
        // 3  One scale a kind - its numbers' mean deviation - and each number's spread once normalised by it.
        const scales: []f32 = try gpa.alloc(f32, width);
        errdefer gpa.free(scales);
        for (std.enums.values(PoseKind)) |kind| {
            const range: PoseRange = layout.rangeOf(kind);
            if (range.count == 0) {
                continue;
            }
            const kind_deviations: []const f32 = deviations[range.first..][0..range.count];
            var deviation_sum: f32 = 0;
            for (kind_deviations) |deviation| {
                deviation_sum += deviation;
            }
            const mean_deviation: f32 = deviation_sum / _f32(range.count);
            const scale: f32 = if (mean_deviation > stillest_spread) mean_deviation else 1;
            @memset(scales[range.first..][0..range.count], scale);
        }
        const spreads: []f32 = try gpa.alloc(f32, width);
        errdefer gpa.free(spreads);
        for (spreads, deviations, scales) |*spread, deviation, scale| {
            spread.* = deviation / scale;
        }
        const lowest: []f32 = try gpa.alloc(f32, width);
        errdefer gpa.free(lowest);
        const highest: []f32 = try gpa.alloc(f32, width);
        errdefer gpa.free(highest);
        @memset(lowest, inf_f32);
        @memset(highest, -inf_f32);
        var statistics: PoseStatistics = .{
            .layout = layout,
            .frame_seconds = first_take.frame_seconds,
            .offsets = offsets,
            .scales = scales,
            .spreads = spreads,
            .lowest = lowest,
            .highest = highest,
            .reference_positions = reference_positions,
        };
        // 4  The normalised numbers' lowest and highest: the clip.
        const normalised: []f32 = try gpa.alloc(f32, width);
        defer gpa.free(normalised);
        for (ranges) |range| {
            for (range.first..range.first + range.count) |frame| {
                writePoseVector(range.prepared.*, frame, pose);
                statistics.normalise(pose, normalised);
                for (statistics.lowest, statistics.highest, normalised) |*low, *high, number| {
                    low.* = @min(low.*, number);
                    high.* = @max(high.*, number);
                }
            }
        }
        return statistics;
    }

    /// A pose vector normalised: x = (p - offset) / scale, number by number.
    pub fn normalise(
        statistics: PoseStatistics,
        pose: []const f32,
        out_normalised: []f32,
    ) void {
        for (out_normalised, pose, statistics.offsets, statistics.scales) |*normalised, number, offset, scale| {
            normalised.* = (number - offset) / scale;
        }
    }

    /// A normalised vector back to its pose vector: p = x scale + offset.
    pub fn denormalise(
        statistics: PoseStatistics,
        normalised: []const f32,
        out_pose: []f32,
    ) void {
        for (out_pose, normalised, statistics.offsets, statistics.scales) |*number, normalised_number, offset, scale| {
            number.* = normalised_number * scale + offset;
        }
    }

    /// A generated normalised vector held inside the data's own range, number by number (the reference's clip to Zmin
    /// and Zmax, controller.py:1006): a sample never goes where no frame went.
    pub fn clipNormalised(statistics: PoseStatistics, normalised: []f32) void {
        for (normalised, statistics.lowest, statistics.highest) |*number, low, high| {
            number.* = clamp(number.*, low, high);
        }
    }

    /// HOW FAR PAST THE TAKES A GENERATED NUMBER MAY GO AND STILL BE READ AS A POSE (`holdsPose`): this many
    /// normalised units - each its kind's `scale`, the mean of the kind's standard deviations - beyond the takes' own
    /// lowest and highest. Not a number's own `spread`: a still number's is 0, and its float noise would read as a
    /// divergence. A sample clipped into the takes (`clipNormalised`) never comes near it; the eighth night's chunk
    /// chain, which nothing clipped, drifted to 1e10 units before a decode met it - where a float's step is metres,
    /// every joint of a leg rounds to one place, and locking the feet normalised a leg of no length (`reachHeel`,
    /// robotgpu_plan.md F14). Fifty units past the takes is no pose a flow means, and still a size every decode reads
    /// to the millimetre.
    pub const normalised_pose_margin: f32 = 50;

    /// Whether `normalised` - a generated pose vector, normalised - holds a pose: every number within
    /// `normalised_pose_margin` of the takes' own range (`lowest`, `highest`). A NaN, an infinity, a number a
    /// diverging chain made, do not.
    pub fn holdsPose(statistics: PoseStatistics, normalised: []const f32) bool {
        assertf(normalised.len == statistics.lowest.len, @src(), "a pose of {d} numbers for {d}", .{
            normalised.len,
            statistics.lowest.len,
        });
        for (normalised, statistics.lowest, statistics.highest) |number, low, high| {
            // A NaN compares false either way: it is outside.
            const is_inside: bool = number >= low - normalised_pose_margin and number <= high + normalised_pose_margin;
            if (!is_inside) {
                return false;
            }
        }
        return true;
    }

    pub fn deinit(statistics: *PoseStatistics, gpa: Allocator) void {
        gpa.free(statistics.offsets);
        gpa.free(statistics.scales);
        gpa.free(statistics.spreads);
        gpa.free(statistics.lowest);
        gpa.free(statistics.highest);
        gpa.free(statistics.reference_positions);
        statistics.* = undefined;
    }
};

// ------------------------------------------------------------------------------------------------------------------
// THE CHARACTER's FRAME: a generated pose vector decoded, its root carried on, smoothed
// ------------------------------------------------------------------------------------------------------------------

/// THE ROTATION OF A SCALED ANGLE-AXIS `turn` (the reference's `quat.from_scaled_angle_axis`): about its direction, by
/// its length - the quaternion (sin(a / 2) n, cos(a / 2)) with a = |turn| and n its direction; for a turn shorter than
/// 1e-8 the limit (turn / 2, 1), made unit.
pub fn rotationOfScaledAngleAxis(turn: Vec) Quat {
    const angle: f32 = length3(turn);
    const smallest_angle: f32 = 1.0e-8;
    if (angle < smallest_angle) {
        const half_turn: Vec = splat(0.5) * turn;
        const nearly_identity: Quat = .{ half_turn[0], half_turn[1], half_turn[2], 1 };
        return normalizeQuat(nearly_identity);
    }
    const half_angle: f32 = 0.5 * angle;
    const sine_over_angle: f32 = sinRad(half_angle) / angle;
    const rotation: Quat = .{
        sine_over_angle * turn[0],
        sine_over_angle * turn[1],
        sine_over_angle * turn[2],
        cosRad(half_angle),
    };
    return rotation;
}

/// THE NORMALISED BLEND OF TWO ROTATIONS BY THE SHORTER WAY (the reference's `quat.nlerp_shortest`): `share` of
/// `toward` - turned into `from`'s hemisphere first, the same rotation - and the rest of `from`, made unit.
fn nlerpShortest(from: Quat, toward: Quat, share: f32) Quat {
    const toward_near: Quat = if (dot4(from, toward) < 0) -toward else toward;
    const blended: Quat = splat(1 - share) * from + splat(share) * toward_near;
    return normalizeQuat(blended);
}

/// A TAKE RESAMPLED AT `frame_seconds`: frames that far apart from the take's first to its last, each read between
/// the take's two frames around its time - every local position a straight blend of theirs, every local rotation a
/// normalised blend the shorter way round (`nlerpShortest`), its sign kept by the take's own continuity. A frame at
/// one of the take's own times is that frame. What a take recorded at another rate is learned at the takes' own: a
/// simulated body's poses, one a decision, read at the motion capture's frames. Memory: the take with `gpa`
/// (`Take.deinit`).
pub fn resampleTake(gpa: Allocator, take: Take, frame_seconds: f32) !Take {
    assertf(frame_seconds > 0 and take.frame_seconds > 0 and take.frame_count > 0, @src(), "{d} frames {d} s " ++
        "apart resampled at {d} s", .{ take.frame_count, take.frame_seconds, frame_seconds });
    const last_source_frame: usize = take.frame_count - 1;
    const duration: f64 = _f64(last_source_frame) * take.frame_seconds;
    // A frame's share of rounding in the count: a duration that is a whole number of the new frames keeps its last.
    const whole_frames: usize = @floor(duration / frame_seconds + 1.0e-6);
    const frame_count: usize = whole_frames + 1;
    const joint_count: usize = take.skeleton.jointCount();
    var skeleton: Skeleton = try copySkeleton(gpa, take.skeleton);
    errdefer skeleton.deinit(gpa);
    const local_positions: []Vec = try gpa.alloc(Vec, frame_count * joint_count);
    errdefer gpa.free(local_positions);
    const local_rotations: []Quat = try gpa.alloc(Quat, frame_count * joint_count);
    const source_frames_per_frame: f64 = @as(f64, frame_seconds) / take.frame_seconds;
    for (0..frame_count) |frame| {
        const source_time: f64 = _f64(frame) * source_frames_per_frame;
        const source_floor: usize = @floor(source_time);
        const before: usize = @min(source_floor, last_source_frame);
        const after: usize = @min(before + 1, last_source_frame);
        const share: f32 = @floatCast(@min(source_time - _f64(before), 1.0));
        for (0..joint_count) |joint| {
            const from_at: usize = take.at(before, joint);
            const to_at: usize = take.at(after, joint);
            const out_at: usize = frame * joint_count + joint;
            const from_position: Vec = take.local_positions[from_at];
            const to_position: Vec = take.local_positions[to_at];
            local_positions[out_at] = from_position + splat(share) * (to_position - from_position);
            const from_rotation: Quat = take.local_rotations[from_at];
            const to_rotation: Quat = take.local_rotations[to_at];
            const is_on_a_frame: bool = share == 0;
            const blended: Quat = nlerpShortest(from_rotation, to_rotation, share);
            local_rotations[out_at] = if (is_on_a_frame) from_rotation else blended;
        }
    }
    const resampled: Take = .{
        .skeleton = skeleton,
        .frame_count = frame_count,
        .frame_seconds = frame_seconds,
        .local_positions = local_positions,
        .local_rotations = local_rotations,
    };
    return resampled;
}

/// THE LAG AT WHICH ONE TAKE BEST FOLLOWS ANOTHER: `followed` - a simulated body's motion that tracked `reference`, the
/// reference's first frame given at its frame `followed_start` - read against the reference at each lag from 0 to
/// `most_lag` frames, by the mean over the frames both cover of the weighted squared distance between the reference's
/// frame f and the follower's frame `followed_start` + f + lag, both normalised (`PoseStatistics.normalise`, a
/// number's weight in `weights` as `writePoseWeights` gives it):
///
///     lag* = argmin over lag of  mean over f of  sum over n of  w_n (x_ref(f)_n - x_body(start + f + lag)_n)^2
///
/// A tracker follows its reference a few frames late - it reads the reference's next frames and its servos take time
/// to bring the body there - so its body's frame `start` + f + lag* is where the reference's frame f was lived. The
/// least lag wins a tie; a lag that leaves no frame both cover is not taken, and 0 is the answer where none does. Both
/// takes of one skeleton and frame time. Scratch from `gpa`, freed before the return.
pub fn bestLag(
    gpa: Allocator,
    statistics: PoseStatistics,
    weights: []const f32,
    reference: PreparedTake,
    followed: PreparedTake,
    followed_start: usize,
    most_lag: usize,
) !usize {
    const width: usize = statistics.layout.width();
    assertf(weights.len == width, @src(), "{d} weights for poses of {d}", .{ weights.len, width });
    if (followed_start >= followed.frame_count) {
        return 0;
    }
    const reference_count: usize = reference.frame_count;
    const followed_count: usize = followed.frame_count - followed_start;
    const reference_rows: []f32 = try gpa.alloc(f32, reference_count * width);
    defer gpa.free(reference_rows);
    const followed_rows: []f32 = try gpa.alloc(f32, followed_count * width);
    defer gpa.free(followed_rows);
    const pose: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(pose);
    for (0..reference_count) |frame| {
        writePoseVector(reference, frame, pose);
        statistics.normalise(pose, reference_rows[frame * width ..][0..width]);
    }
    for (0..followed_count) |frame| {
        writePoseVector(followed, followed_start + frame, pose);
        statistics.normalise(pose, followed_rows[frame * width ..][0..width]);
    }
    var best_lag: usize = 0;
    var best_mean: f64 = inf(f64);
    for (0..most_lag + 1) |lag| {
        if (lag >= followed_count) {
            break;
        }
        const frame_count: usize = @min(reference_count, followed_count - lag);
        var distance_sum: f64 = 0;
        for (0..frame_count) |frame| {
            const reference_row: []const f32 = reference_rows[frame * width ..][0..width];
            const followed_row: []const f32 = followed_rows[(frame + lag) * width ..][0..width];
            for (reference_row, followed_row, weights) |reference_number, followed_number, weight| {
                const gap: f32 = reference_number - followed_number;
                distance_sum += weight * gap * gap;
            }
        }
        const mean: f64 = distance_sum / _f64(frame_count);
        if (mean < best_mean) {
            best_mean = mean;
            best_lag = lag;
        }
    }
    return best_lag;
}

/// A POSE BETWEEN FRAMES (the reference controller's state, controller.py:1035-1038): every bone's local transform -
/// the simulation bone's in the world - with its velocity and angular velocity (the simulation bone's in the world,
/// every other bone's in its parent's frame; zero velocity for the bones after the hips, which stand at their mean
/// positions), and the two contacts. Its four slices are allocated by `init` from `gpa` and freed by `deinit`.
pub const PoseFrame = struct {
    local_positions: []Vec,
    local_rotations: []Quat,
    local_velocities: []Vec,
    local_angular_velocities: []Vec,
    contacts: [2]bool = .{ false, false },

    pub fn init(gpa: Allocator, bone_count: usize) !PoseFrame {
        const local_positions: []Vec = try gpa.alloc(Vec, bone_count);
        errdefer gpa.free(local_positions);
        const local_rotations: []Quat = try gpa.alloc(Quat, bone_count);
        errdefer gpa.free(local_rotations);
        const local_velocities: []Vec = try gpa.alloc(Vec, bone_count);
        errdefer gpa.free(local_velocities);
        const local_angular_velocities: []Vec = try gpa.alloc(Vec, bone_count);
        @memset(local_positions, splat(0));
        @memset(local_rotations, quat_identity);
        @memset(local_velocities, splat(0));
        @memset(local_angular_velocities, splat(0));
        const frame: PoseFrame = .{
            .local_positions = local_positions,
            .local_rotations = local_rotations,
            .local_velocities = local_velocities,
            .local_angular_velocities = local_angular_velocities,
        };
        return frame;
    }

    /// `other` copied into this frame, which has as many bones.
    pub fn copyFrom(frame: *PoseFrame, other: PoseFrame) void {
        @memcpy(frame.local_positions, other.local_positions);
        @memcpy(frame.local_rotations, other.local_rotations);
        @memcpy(frame.local_velocities, other.local_velocities);
        @memcpy(frame.local_angular_velocities, other.local_angular_velocities);
        frame.contacts = other.contacts;
    }

    pub fn deinit(frame: *PoseFrame, gpa: Allocator) void {
        gpa.free(frame.local_positions);
        gpa.free(frame.local_rotations);
        gpa.free(frame.local_velocities);
        gpa.free(frame.local_angular_velocities);
        frame.* = undefined;
    }
};

/// ONE POSE VECTOR DECODED (the reference's `decode_pose`, controller.py:1009-1040): `pose`, denormalised
/// (`PoseStatistics.denormalise`), its simulation bone carried on a frame from where `before` left it, into
/// `out_frame`:
///
///     the simulation bone   its decoded velocity and angular velocity turned into the world by its rotation before,
///                           then p' = p + dt v and q' = exp(dt w) q (`rotationOfScaledAngleAxis`, the turn on the
///                           left: the angular velocity is the world's)
///     the hips              the decoded local position, rotation, velocity and angular velocity
///     every later bone      its rotation from its two axes (`zm.fromTwoAxis`) and its angular velocity; its position
///                           its mean one (`PoseStatistics.reference_positions`), its velocity zero
///     the contacts          each decoded number above one half
pub fn decodePoseVector(
    statistics: PoseStatistics,
    pose: []const f32,
    before: PoseFrame,
    out_frame: *PoseFrame,
) void {
    const layout: PoseLayout = statistics.layout;
    const frame_seconds: f32 = statistics.frame_seconds;
    const seconds: Vec = splat(frame_seconds);
    // The simulation bone, carried on a frame.
    const root_rotation_before: Quat = before.local_rotations[0];
    const root_velocity_local: Vec = loadVecAt(pose, layout.rangeOf(.root_velocity).first);
    const root_angular_velocity_local: Vec = loadVecAt(pose, layout.rangeOf(.root_angular_velocity).first);
    const root_velocity_world: Vec = rotate(root_rotation_before, root_velocity_local);
    const root_angular_velocity_world: Vec = rotate(root_rotation_before, root_angular_velocity_local);
    const root_turn: Quat = rotationOfScaledAngleAxis(seconds * root_angular_velocity_world);
    out_frame.local_positions[0] = before.local_positions[0] + seconds * root_velocity_world;
    out_frame.local_rotations[0] = normalizeQuat(qmul(root_turn, root_rotation_before));
    out_frame.local_velocities[0] = root_velocity_world;
    out_frame.local_angular_velocities[0] = root_angular_velocity_world;
    // The hips, then every bone after them.
    out_frame.local_positions[1] = loadVecAt(pose, layout.rangeOf(.hips_position).first);
    out_frame.local_velocities[1] = loadVecAt(pose, layout.rangeOf(.hips_velocity).first);
    const rotations: PoseRange = layout.rangeOf(.rotations);
    const angular_velocities: PoseRange = layout.rangeOf(.angular_velocities);
    for (1..layout.bone_count) |bone| {
        const axes_first: usize = rotations.first + 6 * (bone - 1);
        const axes: [6]f32 = pose[axes_first..][0..6].*;
        out_frame.local_rotations[bone] = fromTwoAxis(axes);
        const angular_first: usize = angular_velocities.first + 3 * (bone - 1);
        out_frame.local_angular_velocities[bone] = loadVecAt(pose, angular_first);
        if (bone >= 2) {
            out_frame.local_positions[bone] = statistics.reference_positions[bone];
            out_frame.local_velocities[bone] = splat(0);
        }
    }
    const contacts: PoseRange = layout.rangeOf(.contacts);
    out_frame.contacts = .{ pose[contacts.first] > 0.5, pose[contacts.first + 1] > 0.5 };
}

/// Where a simulation bone is, and how it is turned.
pub const RootPlace = struct { position: Vec, rotation: Quat };

/// THE SIMULATION BONE's STEP from `before` to `after`, a frame later, over the six numbers of the normalised pose
/// vector `normalised` that say how it moves: played from `before` (`advancePoseFrame`, unsmoothed), it lands on
/// `after`. A prepared take's own velocities are central differences, and land beside it where its speed changes, by
/// half the change of a frame's step: 8 mm on average in the third of a second after a player turns his stick, and
/// 4 cm where a motion takes over from a body that moved another way.
pub fn writeRootStep(
    statistics: PoseStatistics,
    before: RootPlace,
    after: RootPlace,
    normalised: []f32,
) void {
    const a_second: Vec = splat(1 / statistics.frame_seconds);
    const into_root_frame: Quat = conjugate(before.rotation);
    const way: Vec = (after.position - before.position) * a_second;
    const turn: Vec = scaledAngleAxis(shorterWayRound(qmul(after.rotation, into_root_frame))) * a_second;
    const moves = [2]Vec{ rotate(into_root_frame, way), rotate(into_root_frame, turn) };
    const kinds = [2]PoseKind{ .root_velocity, .root_angular_velocity };
    for (moves, kinds) |move, kind| {
        var numbers: [3]f32 = undefined;
        storeVecAt(&numbers, 0, move);
        for (numbers, statistics.layout.rangeOf(kind).first..) |unnormalised, number| {
            const value: f32 = (unnormalised - statistics.offsets[number]) / statistics.scales[number];
            normalised[number] = clamp(value, statistics.lowest[number], statistics.highest[number]);
        }
    }
}

/// ONE FRAME OF THE CHARACTER (the reference controller's frame, controller.py:1132-1144): the next pose's normalised
/// vector `normalised` decoded against `pose` (`decodePoseVector`) into `decoded`, then SMOOTHED against `pose` carried
/// on by the decoded velocities - every bone's position (1 - alpha) decoded + alpha (p_pose + dt v), every rotation the
/// normalised blend of the decoded one and exp(dt w) q_pose by the shorter way, alpha of the second (`nlerpShortest`)
/// - alpha `smoothing`, the reference controller's 0.75, 0 for none. The reference calls it "quite effective at
/// removing residual noise from the Flow Matching process" (the paper, section 5). The result is written over `pose`,
/// the decoded velocities with it. `pose_scratch` holds one pose vector.
pub fn advancePoseFrame(
    statistics: PoseStatistics,
    normalised: []const f32,
    smoothing: f32,
    pose_scratch: []f32,
    decoded: *PoseFrame,
    pose: *PoseFrame,
) void {
    statistics.denormalise(normalised, pose_scratch);
    decodePoseVector(statistics, pose_scratch, pose.*, decoded);
    const seconds: Vec = splat(statistics.frame_seconds);
    const kept_share: Vec = splat(smoothing);
    const decoded_share: Vec = splat(1 - smoothing);
    for (0..statistics.layout.bone_count) |bone| {
        const carried_position: Vec = pose.local_positions[bone] + seconds * decoded.local_velocities[bone];
        const decoded_position: Vec = decoded.local_positions[bone];
        pose.local_positions[bone] = decoded_share * decoded_position + kept_share * carried_position;
        const turn: Quat = rotationOfScaledAngleAxis(seconds * decoded.local_angular_velocities[bone]);
        const carried_rotation: Quat = qmul(turn, pose.local_rotations[bone]);
        const decoded_rotation: Quat = decoded.local_rotations[bone];
        pose.local_rotations[bone] = nlerpShortest(decoded_rotation, carried_rotation, smoothing);
        pose.local_velocities[bone] = decoded.local_velocities[bone];
        pose.local_angular_velocities[bone] = decoded.local_angular_velocities[bone];
    }
    pose.contacts = decoded.contacts;
}

test "character_flow: a simulation bone's step played from where it was lands where it goes" {
    // From facing 175 degrees round to 190, past the half turn, and a step of the running kind; each number of the
    // vector normalised otherwise.
    const bone_count: usize = 2;
    const layout: PoseLayout = .{ .bone_count = bone_count };
    const width: usize = layout.width();
    var numbers: [6 * 32]f32 = @splat(0);
    const offsets: []f32 = numbers[0..width];
    const scales: []f32 = numbers[32..][0..width];
    const lowest: []f32 = numbers[64..][0..width];
    const highest: []f32 = numbers[96..][0..width];
    const normalised: []f32 = numbers[128..][0..width];
    const scratch: []f32 = numbers[160..][0..width];
    for (offsets, scales, 0..) |*offset, *scale, number| {
        offset.* = 0.1 * _f32(number) - 1;
        scale.* = 0.5 + 0.1 * _f32(number);
    }
    @memset(lowest, -100);
    @memset(highest, 100);
    var rest: [bone_count]Vec = @splat(splat(0));
    const statistics: PoseStatistics = .{
        .layout = layout,
        .frame_seconds = 1.0 / 30.0,
        .offsets = offsets,
        .scales = scales,
        .spreads = scales,
        .lowest = lowest,
        .highest = highest,
        .reference_positions = &rest,
    };
    const up: Vec = vec(0, 1, 0);
    const before: RootPlace = .{ .position = vec(3, 0, -2), .rotation = quatFromAxisAngle(up, radFromDeg(175.0)) };
    // Its quaternion written the other way round, as a turn past 180 degrees reads.
    const after: RootPlace = .{ .position = vec(3.1, 0, -1.95), .rotation = -quatFromAxisAngle(up, radFromDeg(190.0)) };
    writeRootStep(statistics, before, after, normalised);
    const gpa: Allocator = testing_allocator;
    var decoded: PoseFrame = try .init(gpa, bone_count);
    defer decoded.deinit(gpa);
    var pose: PoseFrame = try .init(gpa, bone_count);
    defer pose.deinit(gpa);
    pose.local_positions[0] = before.position;
    pose.local_rotations[0] = before.rotation;
    advancePoseFrame(statistics, normalised, 0, scratch, &decoded, &pose);
    try expect(distance(after.position, pose.local_positions[0]) < 1.0e-5);
    try expect(angleBetween(after.rotation, pose.local_rotations[0]) < 1.0e-3);
    // Fifteen degrees in a thirtieth of a second, not the long way round.
    try expectApproxEqAbs(radFromDeg(15.0) * 30, length3(pose.local_angular_velocities[0]), 1.0e-3);
}

/// THE FIRST FRAME OF A ROLLOUT (the reference controller's reset, controller.py:1072-1074): the normalised vector
/// `normalised` - a frame of the data, or any - decoded against a simulation bone at the origin, unturned, into `pose`.
/// `pose_scratch` holds one pose vector.
pub fn startPoseFrame(
    statistics: PoseStatistics,
    normalised: []const f32,
    pose_scratch: []f32,
    pose: *PoseFrame,
) void {
    @memset(pose.local_positions, splat(0));
    @memset(pose.local_rotations, quat_identity);
    statistics.denormalise(normalised, pose_scratch);
    const at_the_origin: PoseFrame = pose.*;
    // Decoded into the frame it reads from: the root reads its position and rotation before writing them.
    decodePoseVector(statistics, pose_scratch, at_the_origin, pose);
}

// ------------------------------------------------------------------------------------------------------------------
// THE FEET: LOCKED TO THE FLOOR, THE LEGS REACHING THEM
// ------------------------------------------------------------------------------------------------------------------
//
// A generated motion's feet slide: nothing in a flow's frame says that a planted toe must stay where it was planted.
// The reference controller fixes what it SHOWS, after the smoothing and never in what the flow is fed back
// (controller.py:488-781): each toe whose contact comes on is LOCKED where it is, on the floor; the place it is shown
// at moves from the pose's toe to the lock - and back when the lock is released - by a cubic inertialisation, which
// carries the gap and its velocity away to nothing over a fifth of a second with no jump in either; the pelvis is
// lowered a centimetre so that a leg is never stretched straight to reach; each leg is then bent by two-bone inverse
// kinematics until its heel is where the toe's target puts it, and the heel turned so that the toe points at its
// target. (The reference also means to turn each toe to keep its end above the floor; as its code runs, that turn is
// none - `lockFeet`'s fifth step.)

/// HOW THE FEET ARE LOCKED - the reference controller's numbers (controller.py:581-582, 616, 682, 439):
///
///     lock_distance      0.2 m     a toe whose contact comes on is locked where it is, if the place it is shown at
///                                  is this near the pose's toe (the reference's `unlockDistance`)
///     release_distance   0.01 m    a locked toe is released once the pose's toe is this far from where it is shown,
///                                  or its contact goes off - so a lock holds a toe that shakes in place, and lets
///                                  one that slides go, to be locked again where it has got to
///     blend_seconds      0.2 s     the inertialisation's time, into a lock and out of it
///     pelvis_drop        0.01 m    the pelvis lowered: a leg that reaches is never quite straight
///     reach_margin       0.005 m   how far short of a straight leg the inverse kinematics starts to give way
pub const FootLocking = struct {
    lock_distance: f32 = 0.2,
    release_distance: f32 = 0.01,
    blend_seconds: f32 = 0.2,
    pelvis_drop: f32 = 0.01,
    reach_margin: f32 = 0.005,
};

/// ONE LEG's BONES in a prepared skeleton, by the reference's names: the hip (`*UpLeg`, the thigh's joint), the knee
/// (`*Leg`), the heel (`*Foot`), the toe (`*ToeBase`) and the toe's end (`*ToeBaseEnd`).
pub const LegBones = struct {
    hip: usize,
    knee: usize,
    heel: usize,
    toe: usize,
    toe_end: usize,
};

/// The bone named `name` of a prepared skeleton, or an error naming the foot rig's need.
fn footRigBone(prepared_skeleton: Skeleton, name: []const u8) error{FootRigBoneMissing}!usize {
    return prepared_skeleton.jointNamed(name) orelse error.FootRigBoneMissing;
}

/// THE FEET's RIG: the simulation bone, the pelvis (the hips) and the two legs of a prepared skeleton, the left's
/// first; how high a toe and a heel stand above the floor in the character's bind pose (the reference's `toeHeight`
/// and `heelHeight`, controller.py:918-919) - the floor's height for each; and how the feet are locked.
pub const FeetRig = struct {
    root: usize,
    pelvis: usize,
    legs: [2]LegBones,
    toe_height: f32,
    heel_height: f32,
    locking: FootLocking = .{},

    /// The rig of `prepared_skeleton`, its heights from `bind_bvh_source` - the character's bind pose as a capture
    /// (`robot_geno.bind_bvh` for Geno): its first frame placed by forward kinematics, the left toe's height and the
    /// left heel's. Scratch from `gpa`, freed before the return.
    pub fn ofSkeleton(
        gpa: Allocator,
        prepared_skeleton: Skeleton,
        bind_bvh_source: []const u8,
        locking: FootLocking,
    ) !FeetRig {
        var legs: [2]LegBones = undefined;
        inline for (&legs, .{ "Left", "Right" }) |*leg, side| {
            leg.* = .{
                .hip = try footRigBone(prepared_skeleton, side ++ "UpLeg"),
                .knee = try footRigBone(prepared_skeleton, side ++ "Leg"),
                .heel = try footRigBone(prepared_skeleton, side ++ "Foot"),
                .toe = try footRigBone(prepared_skeleton, side ++ "ToeBase"),
                .toe_end = try footRigBone(prepared_skeleton, side ++ "ToeBaseEnd"),
            };
        }
        var bind: Take = try readTake(gpa, bind_bvh_source, .{});
        defer bind.deinit(gpa);
        const joint_count: usize = bind.skeleton.jointCount();
        const global_positions: []Vec = try gpa.alloc(Vec, joint_count);
        defer gpa.free(global_positions);
        const global_rotations: []Quat = try gpa.alloc(Quat, joint_count);
        defer gpa.free(global_rotations);
        const first_positions: []const Vec = bind.local_positions[0..joint_count];
        const first_rotations: []const Quat = bind.local_rotations[0..joint_count];
        forwardKinematics(bind.skeleton.parents, first_positions, first_rotations, global_positions, global_rotations);
        const bind_toe: usize = bind.skeleton.jointNamed("LeftToeBase") orelse return error.FootRigBoneMissing;
        const bind_heel: usize = bind.skeleton.jointNamed("LeftFoot") orelse return error.FootRigBoneMissing;
        const rig: FeetRig = .{
            .root = try footRigBone(prepared_skeleton, simulation_bone_name),
            .pelvis = try footRigBone(prepared_skeleton, "Hips"),
            .legs = legs,
            .toe_height = global_positions[bind_toe][1],
            .heel_height = global_positions[bind_heel][1],
            .locking = locking,
        };
        return rig;
    }

    /// This rig with its floor moved so that a planted toe stands at `toe_height` - the heel's height moved by as much,
    /// the foot's shape kept: the data's own floor (`plantedToeHeight`) in place of the bind pose's.
    pub fn withToeHeight(rig: FeetRig, toe_height: f32) FeetRig {
        var moved: FeetRig = rig;
        moved.heel_height = rig.heel_height + (toe_height - rig.toe_height);
        moved.toe_height = toe_height;
        return moved;
    }
};

/// THE CUBIC INERTIALISATION's FOUR WEIGHTS at `elapsed` seconds of a blend of `blend_seconds` (the reference's, after
/// Holden's "Creating Looping Animations from Motion Capture"). An offset - a gap in place and in velocity left by a
/// change of what is followed - is carried by the cubic that starts at the gap with the gap's velocity and ends at
/// nothing with no velocity, at s = elapsed / blend_seconds held in [0, 1]:
///
///     place      followed + (2 s^3 - 3 s^2 + 1) gap + (s^3 - 2 s^2 + s) T gap'
///     velocity   followed' + (6 s^2 - 6 s) / T gap + (3 s^2 - 4 s + 1) gap'          T the blend's seconds
const CubicBlend = struct {
    place_by_gap: f32,
    place_by_gap_velocity: f32,
    velocity_by_gap: f32,
    velocity_by_gap_velocity: f32,

    fn at(elapsed: f32, blend_seconds: f32) CubicBlend {
        // The reference's guard against a blend of no time.
        const smallest_blend: f32 = 1.0e-8;
        const blend: f32 = blend_seconds + smallest_blend;
        const s: f32 = clamp(elapsed / blend, 0, 1);
        const s2: f32 = s * s;
        const s3: f32 = s2 * s;
        const weights: CubicBlend = .{
            .place_by_gap = 2 * s3 - 3 * s2 + 1,
            .place_by_gap_velocity = (s3 - 2 * s2 + s) * blend_seconds,
            .velocity_by_gap = (6 * s2 - 6 * s) / blend,
            .velocity_by_gap_velocity = 3 * s2 - 4 * s + 1,
        };
        return weights;
    }
};

/// ONE TOE's LOCK (the reference's `FootLockingState`), carried from frame to frame of one motion - a motion starts
/// from `.{}`: where the toe is shown and how fast it moves there; the pose's toe and its velocity the frame before;
/// the gap the last change left and the time since it; the point it is locked to, and whether it is locked.
pub const ToeLock = struct {
    position: Vec = splat(0),
    velocity: Vec = splat(0),
    input_position: Vec = splat(0),
    input_velocity: Vec = splat(0),
    has_input: bool = false,
    gap_position: Vec = splat(0),
    gap_velocity: Vec = splat(0),
    elapsed: f32 = 0,
    contact: Vec = splat(0),
    locked: bool = false,

    /// A change of what is followed (the reference's `InertializeCubicTransition`): from `from_position` moving at
    /// `from_velocity` - plus what is left of the gap before - to `to_position` moving at `to_velocity`; the new gap is
    /// carried from nothing elapsed.
    fn change(
        lock: *ToeLock,
        from_position: Vec,
        from_velocity: Vec,
        to_position: Vec,
        to_velocity: Vec,
        blend_seconds: f32,
    ) void {
        const weights: CubicBlend = .at(lock.elapsed, blend_seconds);
        const gap_left: Vec = splat(weights.place_by_gap) * lock.gap_position +
            splat(weights.place_by_gap_velocity) * lock.gap_velocity;
        const gap_velocity_left: Vec = splat(weights.velocity_by_gap) * lock.gap_position +
            splat(weights.velocity_by_gap_velocity) * lock.gap_velocity;
        lock.gap_position = from_position + gap_left - to_position;
        lock.gap_velocity = from_velocity + gap_velocity_left - to_velocity;
        lock.elapsed = 0;
    }

    /// THE TOE's TARGET THIS FRAME (controller.py:584-629): the pose's toe at `toe` (in the world), its velocity from
    /// the frame before (none at the first); where it is shown - the lock's point, or the pose's toe while unlocked -
    /// with the gap decaying onto it (`InertializeCubicUpdate`); then locked if its contact `is_contact` is on and it
    /// is shown within the lock distance - the lock's point the toe's place set on the floor at `toe_height` - or
    /// released if its contact is off or the pose's toe has gone past the release distance. The target: where the toe
    /// is shown, never below `toe_height`.
    fn advance(
        lock: *ToeLock,
        toe: Vec,
        is_contact: bool,
        toe_height: f32,
        locking: FootLocking,
        frame_seconds: f32,
    ) Vec {
        lock.input_velocity = if (lock.has_input) (toe - lock.input_position) / splat(frame_seconds) else splat(0);
        lock.input_position = toe;
        lock.has_input = true;
        const followed_position: Vec = if (lock.locked) lock.contact else lock.input_position;
        const followed_velocity: Vec = if (lock.locked) splat(0) else lock.input_velocity;
        lock.elapsed += frame_seconds;
        const weights: CubicBlend = .at(lock.elapsed, locking.blend_seconds);
        lock.position = followed_position + splat(weights.place_by_gap) * lock.gap_position +
            splat(weights.place_by_gap_velocity) * lock.gap_velocity;
        lock.velocity = followed_velocity + splat(weights.velocity_by_gap) * lock.gap_position +
            splat(weights.velocity_by_gap_velocity) * lock.gap_velocity;
        const shown_from_pose: f32 = length3(lock.position - lock.input_position);
        const locks_now: bool = !lock.locked and is_contact and shown_from_pose < locking.lock_distance;
        const releases_now: bool = lock.locked and (!is_contact or shown_from_pose > locking.release_distance);
        if (locks_now) {
            lock.locked = true;
            lock.contact = vec(lock.input_position[0], toe_height, lock.input_position[2]);
            lock.change(lock.input_position, lock.input_velocity, lock.contact, splat(0), locking.blend_seconds);
        } else if (releases_now) {
            lock.locked = false;
            lock.change(lock.contact, splat(0), lock.input_position, lock.input_velocity, locking.blend_seconds);
        }
        const target: Vec = vec(lock.position[0], @max(lock.position[1], toe_height), lock.position[2]);
        return target;
    }
};

/// A bone placed in the world: its position and its rotation.
const Placed = struct {
    position: Vec,
    rotation: Quat,

    /// A child of this bone, at `local_position` and `local_rotation` in its frame.
    fn child(parent: Placed, local_position: Vec, local_rotation: Quat) Placed {
        const placed: Placed = .{
            .position = parent.position + rotate(parent.rotation, local_position),
            .rotation = qmul(parent.rotation, local_rotation),
        };
        return placed;
    }
};

/// One leg placed in the world from its pelvis: the hip, the knee, the heel and the toe.
const PlacedLeg = struct {
    hip: Placed,
    knee: Placed,
    heel: Placed,
    toe: Placed,

    fn of(
        pelvis: Placed,
        leg: LegBones,
        local_positions: []const Vec,
        local_rotations: []const Quat,
    ) PlacedLeg {
        const hip: Placed = pelvis.child(local_positions[leg.hip], local_rotations[leg.hip]);
        const knee: Placed = hip.child(local_positions[leg.knee], local_rotations[leg.knee]);
        const heel: Placed = knee.child(local_positions[leg.heel], local_rotations[leg.heel]);
        const toe: Placed = heel.child(local_positions[leg.toe], local_rotations[leg.toe]);
        const placed: PlacedLeg = .{ .hip = hip, .knee = knee, .heel = heel, .toe = toe };
        return placed;
    }
};

/// A leg's two new local rotations, the hip's and the knee's.
const LegTurns = struct {
    hip: Quat,
    knee: Quat,
};

/// TWO-BONE INVERSE KINEMATICS (the reference's `TwoBoneInverseKinematics`, controller.py:433-485, after Holden's
/// "Simple Two Joint IK"): the hip's and the knee's local rotations that bring the heel to `heel_target`. The target
/// is first held within reach - past a straight leg less `reach_margin`, its distance from the hip grows ever more
/// slowly, by 1 - exp(-excess / margin), so that a leg never snaps straight. The knee then bends and the thigh turns,
/// both about the axis square to the leg and to `side` (the knee's own side axis, which keeps the knee bending the way
/// it bends), each by the change the law of cosines asks of its angle - the triangle hip, knee, heel made the one
/// whose third side is the hip's distance to the target - and last the whole leg swings, the shortest way, from where
/// the heel is to the target:
///
///     hip'  = swing  bend_hip  hip         in the world; its local rotation under the pelvis's
///     knee' = bend_knee  knee              in the world, under the hip's rotation BEFORE the change
fn reachHeel(
    pelvis_rotation: Quat,
    leg: PlacedLeg,
    heel_target: Vec,
    side: Vec,
    reach_margin: f32,
) LegTurns {
    const hip_place: Vec = leg.hip.position;
    const knee_place: Vec = leg.knee.position;
    const heel_place: Vec = leg.heel.position;
    const target_offset: Vec = heel_target - hip_place;
    const target_distance: f32 = length3(target_offset);
    const thigh_length: f32 = length3(knee_place - hip_place);
    const shin_length: f32 = length3(heel_place - knee_place);
    const longest_reach: f32 = thigh_length + shin_length - reach_margin;
    var reached: Vec = heel_target;
    if (target_distance > longest_reach) {
        const excess: f32 = target_distance - longest_reach;
        const saturation: f32 = 1 - exp(-excess / reach_margin);
        const held_distance: f32 = longest_reach + reach_margin * saturation;
        reached = hip_place + splat(held_distance / target_distance) * target_offset;
    }
    const axis_down: Vec = normalize3(heel_place - hip_place);
    const axis_forward: Vec = normalize3(cross(axis_down, side));
    const axis_bend: Vec = normalize3(cross(axis_down, axis_forward));
    const reached_distance: f32 = length3(reached - hip_place);
    const heel_distance: f32 = length3(hip_place - heel_place);
    const toward_heel: Vec = (heel_place - hip_place) / splat(heel_distance);
    const toward_knee: Vec = (knee_place - hip_place) / splat(thigh_length);
    const knee_to_hip: Vec = (hip_place - knee_place) / splat(thigh_length);
    const knee_to_heel: Vec = (heel_place - knee_place) / splat(shin_length);
    const hip_angle_now: f32 = acosRad(clamp(dot3(toward_heel, toward_knee), -1, 1));
    const knee_angle_now: f32 = acosRad(clamp(dot3(knee_to_hip, knee_to_heel), -1, 1));
    const thigh_squared: f32 = thigh_length * thigh_length;
    const shin_squared: f32 = shin_length * shin_length;
    const reached_squared: f32 = reached_distance * reached_distance;
    const hip_cosine: f32 = (thigh_squared + reached_squared - shin_squared) / (2 * thigh_length * reached_distance);
    const knee_cosine: f32 = (thigh_squared + shin_squared - reached_squared) / (2 * thigh_length * shin_length);
    const hip_angle_wanted: f32 = acosRad(clamp(hip_cosine, -1, 1));
    const knee_angle_wanted: f32 = acosRad(clamp(knee_cosine, -1, 1));
    const hip_bend: Quat = quatFromAxisAngle(axis_bend, hip_angle_wanted - hip_angle_now);
    const knee_bend: Quat = quatFromAxisAngle(axis_bend, knee_angle_wanted - knee_angle_now);
    const swing: Quat = rotationBetween(heel_place - hip_place, reached - hip_place);
    const hip_world: Quat = qmul(swing, qmul(hip_bend, leg.hip.rotation));
    const knee_world: Quat = qmul(knee_bend, leg.knee.rotation);
    const turns: LegTurns = .{
        .hip = normalizeQuat(qmul(conjugate(pelvis_rotation), hip_world)),
        .knee = normalizeQuat(qmul(conjugate(leg.hip.rotation), knee_world)),
    };
    return turns;
}

/// THE FEET LOCKED AND THE LEGS REACHING THEM (the reference's `ApplyFootLockingAndInverseKinematics`,
/// controller.py:529-781), for one frame shown: `pose` - a smoothed frame of a motion, the simulation bone in the
/// world - into `out_shown`, a copy of it with the pelvis's place and the legs' rotations changed; `locks` the two
/// toes' (`ToeLock`), carried from the frame before; `frame_seconds` the frame's time. In the reference's order:
///
///   1. each toe's target from its lock (`ToeLock.advance`), the pose's toe placed by forward kinematics
///   2. the pelvis lowered by the pelvis drop, the legs placed again under it
///   3. each heel's target: the toe's target, plus the heel's offset from the toe as the leg stands, never below the
///      heel's height; each leg bent to it (`reachHeel`), its side the knee's x axis
///   4. each heel turned the shortest way so that its toe points at the toe's target
///   5. each toe given its end's world rotation: the reference means to turn the toe so that its end stays above the
///      floor, but as its code runs the turn is none (step 5's comment) - and an end joint that does not turn, as
///      Geno's do not, leaves the toe as it was
///
/// The pose itself is never changed: what the flow is fed next is its own frame.
pub fn lockFeet(
    rig: FeetRig,
    locks: *[2]ToeLock,
    pose: PoseFrame,
    frame_seconds: f32,
    out_shown: *PoseFrame,
) void {
    out_shown.copyFrom(pose);
    const locking: FootLocking = rig.locking;
    const positions: []Vec = out_shown.local_positions;
    const rotations: []Quat = out_shown.local_rotations;
    const root: Placed = .{ .position = positions[rig.root], .rotation = rotations[rig.root] };
    var pelvis: Placed = root.child(positions[rig.pelvis], rotations[rig.pelvis]);
    // 1  The toes' targets.
    var toe_targets: [2]Vec = undefined;
    for (&toe_targets, locks, rig.legs, pose.contacts) |*toe_target, *lock, leg, is_contact| {
        const placed: PlacedLeg = .of(pelvis, leg, positions, rotations);
        toe_target.* = lock.advance(placed.toe.position, is_contact, rig.toe_height, locking, frame_seconds);
    }
    // 2  The pelvis lowered.
    pelvis.position = pelvis.position - vec(0, locking.pelvis_drop, 0);
    positions[rig.pelvis] = rotate(conjugate(root.rotation), pelvis.position - root.position);
    // 3  The legs bent to the heels' targets.
    for (rig.legs, toe_targets) |leg, toe_target| {
        const placed: PlacedLeg = .of(pelvis, leg, positions, rotations);
        const heel_from_toe: Vec = placed.heel.position - placed.toe.position;
        const heel_reach: Vec = toe_target + heel_from_toe;
        const heel_target: Vec = vec(heel_reach[0], @max(heel_reach[1], rig.heel_height), heel_reach[2]);
        const knee_side: Vec = rotate(placed.knee.rotation, vec(1, 0, 0));
        const turns: LegTurns = reachHeel(pelvis.rotation, placed, heel_target, knee_side, locking.reach_margin);
        rotations[leg.hip] = turns.hip;
        rotations[leg.knee] = turns.knee;
    }
    // 4  The heels turned toward the toes' targets.
    var knees: [2]Placed = undefined;
    for (&knees, rig.legs, toe_targets) |*knee, leg, toe_target| {
        const placed: PlacedLeg = .of(pelvis, leg, positions, rotations);
        const toe_now: Vec = placed.toe.position - placed.heel.position;
        const toe_wanted: Vec = toe_target - placed.heel.position;
        const heel_world: Quat = qmul(rotationBetween(toe_now, toe_wanted), placed.heel.rotation);
        rotations[leg.heel] = normalizeQuat(qmul(conjugate(placed.knee.rotation), heel_world));
        knee.* = placed.knee;
    }
    // 5  The toes, as the reference's turn of them runs: its target is the toe end's own place raised to the floor,
    //    but numpy's slice of that place is a view, so the place the turn is measured from is raised with it and the
    //    turn is none. What is left is the toe given its end's world rotation.
    for (rig.legs, knees) |leg, knee| {
        const heel: Placed = knee.child(positions[leg.heel], rotations[leg.heel]);
        const toe: Placed = heel.child(positions[leg.toe], rotations[leg.toe]);
        const toe_end: Placed = toe.child(positions[leg.toe_end], rotations[leg.toe_end]);
        rotations[leg.toe] = normalizeQuat(qmul(conjugate(heel.rotation), toe_end.rotation));
    }
}

// ------------------------------------------------------------------------------------------------------------------
// A MOTION, AND A MOTION AS A CAPTURE
// ------------------------------------------------------------------------------------------------------------------

/// A MOTION: frame after frame, every bone of a prepared skeleton's local transform - the simulation bone's in the
/// world - and the two contacts; frame-major, bone `b` of frame `f` at `f * bone_count + b` (`at`). What a rollout of
/// the flow writes, frame by frame (`storeFrame`). Its slices are allocated by `init` from `gpa` and freed by `deinit`.
pub const Motion = struct {
    bone_count: usize,
    frame_count: usize,
    frame_seconds: f32,
    local_positions: []Vec,
    local_rotations: []Quat,
    contacts: [][2]bool,

    pub fn init(
        gpa: Allocator,
        bone_count: usize,
        frame_count: usize,
        frame_seconds: f32,
    ) !Motion {
        const local_positions: []Vec = try gpa.alloc(Vec, frame_count * bone_count);
        errdefer gpa.free(local_positions);
        const local_rotations: []Quat = try gpa.alloc(Quat, frame_count * bone_count);
        errdefer gpa.free(local_rotations);
        const contacts: [][2]bool = try gpa.alloc([2]bool, frame_count);
        const motion: Motion = .{
            .bone_count = bone_count,
            .frame_count = frame_count,
            .frame_seconds = frame_seconds,
            .local_positions = local_positions,
            .local_rotations = local_rotations,
            .contacts = contacts,
        };
        return motion;
    }

    /// A STRETCH OF A PREPARED TAKE AS A MOTION: frames [first, first + count) of `range`, every bone's local transform
    /// as the take holds it - the simulation bone's in the world - and its two contacts, each on above one half. The
    /// data's own motion, measured beside a generated one's (`MotionMeasures`). Its slices are `init`'s.
    pub fn ofRange(gpa: Allocator, range: TakeRange) !Motion {
        const prepared: *const PreparedTake = range.prepared;
        const bone_count: usize = prepared.skeleton.jointCount();
        assertf(range.first + range.count <= prepared.frame_count, @src(), "frames {d} to {d} of a take of {d}", .{
            range.first,
            range.first + range.count,
            prepared.frame_count,
        });
        const motion: Motion = try .init(gpa, bone_count, range.count, prepared.frame_seconds);
        for (0..range.count) |frame| {
            const take_frame: usize = range.first + frame;
            const source_first: usize = prepared.at(take_frame, 0);
            const target_first: usize = motion.at(frame, 0);
            const source_positions: []const Vec = prepared.local_positions[source_first..][0..bone_count];
            const source_rotations: []const Quat = prepared.local_rotations[source_first..][0..bone_count];
            @memcpy(motion.local_positions[target_first..][0..bone_count], source_positions);
            @memcpy(motion.local_rotations[target_first..][0..bone_count], source_rotations);
            const left_contact: f32 = prepared.contacts[2 * take_frame];
            const right_contact: f32 = prepared.contacts[2 * take_frame + 1];
            motion.contacts[frame] = .{ left_contact > 0.5, right_contact > 0.5 };
        }
        return motion;
    }

    pub fn at(motion: Motion, frame: usize, bone: usize) usize {
        return frame * motion.bone_count + bone;
    }

    /// `pose` as the motion's frame `frame`.
    pub fn storeFrame(motion: *Motion, frame: usize, pose: PoseFrame) void {
        const first: usize = motion.at(frame, 0);
        @memcpy(motion.local_positions[first..][0..motion.bone_count], pose.local_positions);
        @memcpy(motion.local_rotations[first..][0..motion.bone_count], pose.local_rotations);
        motion.contacts[frame] = pose.contacts;
    }

    pub fn deinit(motion: *Motion, gpa: Allocator) void {
        gpa.free(motion.local_positions);
        gpa.free(motion.local_rotations);
        gpa.free(motion.contacts);
        motion.* = undefined;
    }
};

/// The channels of every joint of a capture made by `captureOfMotion` or `captureOfTake`: the three positions, then
/// the rotations as the tracking set's captures list them - a Z turn, then a Y turn, then an X turn, composed
/// q_z q_y q_x (`readTake`).
const capture_channels = [6]codecs.bvh.Channel{
    .x_position,
    .y_position,
    .z_position,
    .z_rotation,
    .y_rotation,
    .x_rotation,
};

/// A capture's joints for `take_skeleton`, from `arena`: each named and parented as the skeleton has it, with the six
/// channels the tracking set's captures have (`capture_channels`), its offset its bind offset in centimetres.
fn captureJoints(arena: Allocator, take_skeleton: Skeleton) ![]codecs.bvh.Joint {
    const joints: []codecs.bvh.Joint = try arena.alloc(codecs.bvh.Joint, take_skeleton.jointCount());
    for (joints, 0..) |*joint, index| {
        const offset_in_centimetres: Vec = splat(centimetres_per_metre) * take_skeleton.offsets[index];
        joint.* = .{
            .parent = take_skeleton.parents[index],
            .name = try arena.dupe(u8, take_skeleton.names[index]),
            .offset = .{ offset_in_centimetres[0], offset_in_centimetres[1], offset_in_centimetres[2] },
            .channels = &capture_channels,
            .end_site = false,
        };
    }
    return joints;
}

/// One joint's six channels in a capture's frame, into `out_columns`: its local `position` in centimetres, then its
/// local `rotation` as Z, Y and X turns in degrees (`zm.quatToEulerXYZ`, the inverse of the q_z q_y q_x that
/// `readTake` composes).
fn writeCaptureChannels(position: Vec, rotation: Quat, out_columns: []f32) void {
    const position_in_centimetres: Vec = splat(centimetres_per_metre) * position;
    const angles: Vec = quatToEulerXYZ(rotation);
    out_columns[0] = position_in_centimetres[0];
    out_columns[1] = position_in_centimetres[1];
    out_columns[2] = position_in_centimetres[2];
    out_columns[3] = degFromRad(angles[2]);
    out_columns[4] = degFromRad(angles[1]);
    out_columns[5] = degFromRad(angles[0]);
}

/// A MOTION AS A CAPTURE of the take's own skeleton - the prepared skeleton without its simulation bone,
/// `take_skeleton` (the skeleton `readTake` gave): every frame's hips placed in the world by the simulation bone,
/// p = p_sim + q_sim p_hips and q = q_sim q_hips; every other joint's local transform as the motion holds it; each
/// joint with the six channels the tracking set's captures have - its position in centimetres, then its rotation as
/// Z, Y and X turns in degrees (`writeCaptureChannels`); its offset its bind offset (`captureJoints`).
/// What `robot_geno.copyClip` copies onto the ragdoll. The capture's memory is one arena from `gpa`
/// (`codecs.bvh.Data.deinit`).
pub fn captureOfMotion(
    gpa: Allocator,
    take_skeleton: Skeleton,
    motion: Motion,
) !codecs.bvh.Data {
    const joint_count: usize = take_skeleton.jointCount();
    assertf(motion.bone_count == joint_count + 1, @src(), "captureOfMotion: {d} bones for {d} joints", .{
        motion.bone_count,
        joint_count,
    });
    const arena: *ArenaAllocator = try gpa.create(ArenaAllocator);
    arena.* = ArenaAllocator.init(gpa);
    errdefer {
        arena.deinit();
        gpa.destroy(arena);
    }
    const arena_allocator: Allocator = arena.allocator();
    const joints: []codecs.bvh.Joint = try captureJoints(arena_allocator, take_skeleton);
    const channel_count: usize = joint_count * capture_channels.len;
    const values: []f32 = try arena_allocator.alloc(f32, motion.frame_count * channel_count);
    for (0..motion.frame_count) |frame| {
        const row: []f32 = values[frame * channel_count ..][0..channel_count];
        const root_position: Vec = motion.local_positions[motion.at(frame, 0)];
        const root_rotation: Quat = motion.local_rotations[motion.at(frame, 0)];
        for (0..joint_count) |joint| {
            const bone_at: usize = motion.at(frame, joint + 1);
            var position: Vec = motion.local_positions[bone_at];
            var rotation: Quat = motion.local_rotations[bone_at];
            const is_hips: bool = joint == 0;
            if (is_hips) {
                position = root_position + rotate(root_rotation, position);
                rotation = normalizeQuat(qmul(root_rotation, rotation));
            }
            const columns: []f32 = row[joint * capture_channels.len ..][0..capture_channels.len];
            writeCaptureChannels(position, rotation, columns);
        }
    }
    const capture: codecs.bvh.Data = .{
        .arena = arena,
        .joints = joints,
        .frame_count = motion.frame_count,
        .channel_count = channel_count,
        .frame_time = motion.frame_seconds,
        .motion = values,
    };
    return capture;
}

/// A TAKE AS A CAPTURE of its own skeleton - a take read from a capture (`readTake`) or made from a simulated body's
/// poses (`robot_geno.takeOfRagdollPoses`): every joint's local transform as the take holds it, the root's its place
/// in the world, written in the channels `captureOfMotion` writes; its offsets the skeleton's bind offsets. A take
/// written so and read again is the take: what a body's own motion is kept as, in the form the takes it may join are
/// read from. The capture's memory is one arena from `gpa` (`codecs.bvh.Data.deinit`).
pub fn captureOfTake(gpa: Allocator, take: Take) !codecs.bvh.Data {
    const arena: *ArenaAllocator = try gpa.create(ArenaAllocator);
    arena.* = ArenaAllocator.init(gpa);
    errdefer {
        arena.deinit();
        gpa.destroy(arena);
    }
    const arena_allocator: Allocator = arena.allocator();
    const joints: []codecs.bvh.Joint = try captureJoints(arena_allocator, take.skeleton);
    const joint_count: usize = joints.len;
    const channel_count: usize = joint_count * capture_channels.len;
    const values: []f32 = try arena_allocator.alloc(f32, take.frame_count * channel_count);
    for (0..take.frame_count) |frame| {
        const row: []f32 = values[frame * channel_count ..][0..channel_count];
        for (0..joint_count) |joint| {
            const joint_at: usize = take.at(frame, joint);
            const columns: []f32 = row[joint * capture_channels.len ..][0..capture_channels.len];
            writeCaptureChannels(take.local_positions[joint_at], take.local_rotations[joint_at], columns);
        }
    }
    const capture: codecs.bvh.Data = .{
        .arena = arena,
        .joints = joints,
        .frame_count = take.frame_count,
        .channel_count = channel_count,
        .frame_time = take.frame_seconds,
        .motion = values,
    };
    return capture;
}

// ------------------------------------------------------------------------------------------------------------------
// A MOTION's MEASURES
// ------------------------------------------------------------------------------------------------------------------

/// The bones whose contacts a pose holds - `preparation`'s contact joints, the left toe's then the right's - as bones
/// of a prepared skeleton (the simulation bone first, `prepareTake`).
pub fn contactBones(
    prepared_skeleton: Skeleton,
    preparation: Preparation,
) error{ContactJointMissing}![2]usize {
    var bones: [2]usize = undefined;
    for (&bones, preparation.contact_joints) |*bone, name| {
        bone.* = prepared_skeleton.jointNamed(name) orelse return error.ContactJointMissing;
    }
    return bones;
}

/// THE FLOOR AS THE TAKES STAND ON IT: the median height of a planted toe - either toe, on every frame of `motions`
/// its contact is on - each frame placed by forward kinematics over `parents`, the toes at `toe_bones`
/// (`contactBones`). Where the data puts the floor for the feet's locks (`FeetRig.withToeHeight`), against the bind
/// pose's. An error where no toe is ever planted. Scratch from `gpa`, freed before the return.
pub fn plantedToeHeight(
    gpa: Allocator,
    motions: []const Motion,
    parents: []const i32,
    toe_bones: [2]usize,
) !f32 {
    var heights: ArrayList(f32) = .empty;
    defer heights.deinit(gpa);
    for (motions) |motion| {
        const bone_count: usize = motion.bone_count;
        const positions: []Vec = try gpa.alloc(Vec, bone_count);
        defer gpa.free(positions);
        const rotations: []Quat = try gpa.alloc(Quat, bone_count);
        defer gpa.free(rotations);
        for (0..motion.frame_count) |frame| {
            const first: usize = motion.at(frame, 0);
            const local_positions: []const Vec = motion.local_positions[first..][0..bone_count];
            const local_rotations: []const Quat = motion.local_rotations[first..][0..bone_count];
            forwardKinematics(parents, local_positions, local_rotations, positions, rotations);
            for (toe_bones, motion.contacts[frame]) |toe, is_planted| {
                if (is_planted) {
                    try heights.append(gpa, positions[toe][1]);
                }
            }
        }
    }
    if (heights.items.len == 0) {
        return error.NoPlantedToe;
    }
    sort(f32, heights.items, {}, ascending(f32));
    return heights.items[heights.items.len / 2];
}

/// How far apart two runs of poses' joints are (`jointGap`): the mean over every joint of every frame, and the worst
/// frame's own mean, in centimetres.
pub const JointGap = struct {
    mean_centimetres: f64,
    worst_frame_centimetres: f64,
};

/// HOW FAR APART TWO RUNS OF POSES' JOINTS ARE - how well a latent rebuilds the poses, under 1 cm a joint for a good
/// autoencoder: frame by frame, the normalised poses `first` and `second` (frames of the layout's width, frame after
/// frame, as many of each) each decoded with the simulation bone at the origin and unturned (`startPoseFrame`, the
/// root then set back there, so that only the pose is compared), placed by forward kinematics over `parents`, and
/// every joint after the simulation bone measured against its twin. Scratch from `gpa`, freed before the return.
pub fn jointGap(
    gpa: Allocator,
    statistics: PoseStatistics,
    parents: []const i32,
    first: []const f32,
    second: []const f32,
) !JointGap {
    const width: usize = statistics.layout.width();
    const bone_count: usize = statistics.layout.bone_count;
    assertf(first.len == second.len and first.len > 0 and first.len % width == 0, @src(), "{d} and {d} numbers", .{
        first.len,
        second.len,
    });
    const frame_count: usize = first.len / width;
    var first_pose: PoseFrame = try .init(gpa, bone_count);
    defer first_pose.deinit(gpa);
    var second_pose: PoseFrame = try .init(gpa, bone_count);
    defer second_pose.deinit(gpa);
    const pose_scratch: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(pose_scratch);
    const first_places: []Vec = try gpa.alloc(Vec, bone_count);
    defer gpa.free(first_places);
    const second_places: []Vec = try gpa.alloc(Vec, bone_count);
    defer gpa.free(second_places);
    const rotations: []Quat = try gpa.alloc(Quat, bone_count);
    defer gpa.free(rotations);
    var gap_sum: f64 = 0;
    var worst_frame: f64 = 0;
    const joints: f64 = _f64(bone_count - 1);
    const poses: [2]*PoseFrame = .{ &first_pose, &second_pose };
    const places: [2][]Vec = .{ first_places, second_places };
    for (0..frame_count) |frame| {
        const rows: [2][]const f32 = .{ first[frame * width ..][0..width], second[frame * width ..][0..width] };
        for (poses, places, rows) |pose, placed, row| {
            startPoseFrame(statistics, row, pose_scratch, pose);
            pose.local_positions[0] = splat(0);
            pose.local_rotations[0] = quat_identity;
            forwardKinematics(parents, pose.local_positions, pose.local_rotations, placed, rotations);
        }
        var frame_sum: f64 = 0;
        for (first_places[1..], second_places[1..]) |first_place, second_place| {
            frame_sum += length3(first_place - second_place);
        }
        const frame_mean: f64 = frame_sum / joints;
        gap_sum += frame_mean;
        worst_frame = @max(worst_frame, frame_mean);
    }
    const centimetres: f64 = centimetres_per_metre;
    const gap: JointGap = .{
        .mean_centimetres = centimetres * gap_sum / _f64(frame_count),
        .worst_frame_centimetres = centimetres * worst_frame,
    };
    return gap;
}

/// THE HELD RUNS OF A LABELLED MOTION (`countSwitches`, `addTransitions`): `labels` one a frame - the clip a frame is
/// nearest, say - read as runs of one label; a run shorter than `hold_frames` is a flicker and belongs to the run
/// before it. `next` gives each change between the runs that are left, the label held before and the one after, in
/// order, and the frame where the run after it begins.
pub const HeldRuns = struct {
    labels: []const u8,
    hold_frames: usize,
    at: usize = 0,
    held: ?u8 = null,
    run_label: u8 = 0,
    run_length: usize = 0,

    /// One change between held runs, and the first frame of the run it changes to.
    pub const Change = struct {
        from: u8,
        to: u8,
        frame: usize,
    };

    /// The next change, or null at the motion's end.
    pub fn next(runs: *HeldRuns) ?Change {
        assertf(runs.hold_frames > 0, @src(), "a run held for no frame", .{});
        while (runs.at < runs.labels.len) {
            const label: u8 = runs.labels[runs.at];
            runs.at += 1;
            const continues_run: bool = runs.run_length > 0 and label == runs.run_label;
            runs.run_length = if (continues_run) runs.run_length + 1 else 1;
            runs.run_label = label;
            if (runs.run_length != runs.hold_frames) {
                continue;
            }
            // A run long enough to count: a change if it is not what was held.
            const held_before: ?u8 = runs.held;
            runs.held = label;
            const before: u8 = held_before orelse continue;
            if (before != label) {
                const run_start: usize = runs.at - runs.hold_frames;
                const change: Change = .{ .from = before, .to = label, .frame = run_start };
                return change;
            }
        }
        return null;
    }
};

/// THE BRANCHES OF A LABELLED MOTION: how many changes between its held runs (`HeldRuns`) it makes.
pub fn countSwitches(labels: []const u8, hold_frames: usize) usize {
    var runs: HeldRuns = .{ .labels = labels, .hold_frames = hold_frames };
    var switches: usize = 0;
    while (runs.next()) |_| {
        switches += 1;
    }
    return switches;
}

/// THE BRANCH GRAPH OF A LABELLED MOTION: its changes between held runs (`HeldRuns`) counted label to label, added
/// into `out_counts` - `label_count` x `label_count`, the row the label before, the column the label after - and
/// where each change happens, added into `out_distance_sums` the same way: `distances`, one a frame, how far the
/// motion is from the nearest frame of the data its labels come from, read at the first frame of the run changed to.
/// A change made through a pose the data holds reads small there; a change made through poses the data never holds
/// reads large.
pub fn addTransitions(
    labels: []const u8,
    distances: []const f32,
    hold_frames: usize,
    label_count: usize,
    out_counts: []usize,
    out_distance_sums: []f64,
) void {
    assertf(out_counts.len == label_count * label_count, @src(), "{d} counts for {d} labels", .{
        out_counts.len,
        label_count,
    });
    assertf(out_distance_sums.len == out_counts.len, @src(), "{d} sums for {d} counts", .{
        out_distance_sums.len,
        out_counts.len,
    });
    assertf(distances.len == labels.len, @src(), "{d} distances for {d} labels", .{ distances.len, labels.len });
    var runs: HeldRuns = .{ .labels = labels, .hold_frames = hold_frames };
    while (runs.next()) |change| {
        const pair: usize = @as(usize, change.from) * label_count + change.to;
        out_counts[pair] += 1;
        out_distance_sums[pair] += distances[change.frame];
    }
}

/// HOW HIGH A PLANTED TOE MAY STAND over its motion's floor, metres (`plantedWeight`): Ling et al.'s foot-skating
/// rule, the one the literature's tables use - and the judge's (`flow_judge.planted_height_cm`).
const toe_planted_height: f32 = 0.025;

/// HOW PLANTED A TOE IS at `height` metres over its motion's floor: 1 on the floor or under it, 0 at
/// `toe_planted_height` and over, and 2 - 2^(h/H) between.
fn plantedWeight(height: f32) f32 {
    const is_on_floor: bool = height <= 0;
    const is_past_bar: bool = height >= toe_planted_height;
    const weight_between: f32 = 2 - @exp2(height / toe_planted_height);
    return if (is_on_floor) 1 else if (is_past_bar) 0 else weight_between;
}

/// A MOTION's MEASURES - those the Control Operators paper reads off a model's raw output (its Table 1) - summed over
/// the frames of one motion or several (`addMotion`), read as means:
///
///     foot slip       a toe's horizontal displacement a frame, in centimetres, over the frames its contact is on: a
///                     foot that should be planted, sliding (`footSlipCentimetres`)
///     contact share   the share of the toes' frames whose contact is on (`contactShare`)
///     jitter          every joint's change of velocity a frame, |p(f + 1) - 2 p(f) + p(f - 1)|, in centimetres,
///                     averaged over the joints and the frames: the shake a smooth motion has little of
///                     (`jitterCentimetres`)
///     the hips        their lowest and highest height, in metres: a fall, or a float
///     slip by height  a toe's horizontal displacement a frame weighted by how near its motion's floor it stands, in
///                     centimetres a toe-frame (`heightSlipCentimetres`), and the planted share it weighs
///                     (`heightPlantedShare`): the literature's foot skating, no contact flag read
///
/// A motion's contacts are its own - a generated pose's contact numbers above one half, as the paper takes its
/// predicted labels - so the foot slip is counted on the frames the motion itself says a toe is planted, and a
/// rollout whose flags are wrong is read wrong by it (Dec 8: the ninth night's A, 26 times the takes' by its flags, 3
/// by its toes' height); the slip by height reads the toes alone. The same sums over the data's own motion
/// (`Motion.ofRange`) are what a generated motion's are read against.
pub const MotionMeasures = struct {
    /// The toes' horizontal displacements summed over their contact frames, in metres; those frames; and every toe's
    /// frames, contact or not - each from a motion's second frame on, the first having no displacement.
    slip_metres: f64 = 0,
    contact_frames: u64 = 0,
    toe_frames: u64 = 0,
    /// The joints' second differences' lengths summed, in metres, and how many.
    acceleration_metres: f64 = 0,
    acceleration_terms: u64 = 0,
    lowest_hips: f32 = inf_f32,
    highest_hips: f32 = -inf_f32,
    /// THE TOES' SLIP BY THEIR HEIGHT (`plantedWeight`; the judge's `ToeSlip`): each toe's step across the floor
    /// weighted by how near its motion's floor it stands, summed in metres; the weights summed; and the toe-frames
    /// read. No contact flag is read: a rollout's are the flow's own guesses, and a swing flagged planted is a slip in
    /// `slip_metres` (Dec 8, the flow plan's journal: A's 26 times the takes' by its flags, 3 by its toes' height).
    height_slip_metres: f64 = 0,
    height_planted_weight: f64 = 0,
    height_toe_frames: u64 = 0,

    /// `motion`'s frames added to the sums: each frame's bones placed in the world by forward kinematics over
    /// `parents` (its prepared skeleton's), each toe's displacement from the frame before read at `toe_bones`
    /// (`contactBones`), every joint's second difference from the two frames before - the hips are bone 1, the
    /// joints every bone after the simulation bone. Scratch from `gpa`, freed before the return.
    pub fn addMotion(
        measures: *MotionMeasures,
        gpa: Allocator,
        motion: Motion,
        parents: []const i32,
        toe_bones: [2]usize,
    ) !void {
        try measures.addFrames(gpa, motion, parents, toe_bones, null);
    }

    /// `addMotion` over the frames `counted` marks alone, one a frame - the frames near the data, say, or those far
    /// from it - every frame placed all the same, so that a counted frame's displacement and second difference are
    /// read from the frames before it, counted or not. Every frame where `counted` is null.
    pub fn addFrames(
        measures: *MotionMeasures,
        gpa: Allocator,
        motion: Motion,
        parents: []const i32,
        toe_bones: [2]usize,
        counted: ?[]const bool,
    ) !void {
        const bone_count: usize = motion.bone_count;
        assertf(parents.len == bone_count, @src(), "{d} parents for a motion of {d} bones", .{
            parents.len,
            bone_count,
        });
        if (counted) |counted_frames| {
            assertf(counted_frames.len == motion.frame_count, @src(), "{d} marks for {d} frames", .{
                counted_frames.len,
                motion.frame_count,
            });
        }
        // Three frames' global positions, the oldest overwritten by the newest: a second difference reads all three.
        const positions: []Vec = try gpa.alloc(Vec, 3 * bone_count);
        defer gpa.free(positions);
        // Every frame's two toes, for their slip by their height once the motion's floor is known (`addToesByHeight`).
        const toe_places: []Vec = try gpa.alloc(Vec, 2 * motion.frame_count);
        defer gpa.free(toe_places);
        const rotations: []Quat = try gpa.alloc(Quat, bone_count);
        defer gpa.free(rotations);
        const hips: usize = 1;
        for (0..motion.frame_count) |frame| {
            const first: usize = motion.at(frame, 0);
            const local_positions: []const Vec = motion.local_positions[first..][0..bone_count];
            const local_rotations: []const Quat = motion.local_rotations[first..][0..bone_count];
            const current: []Vec = positions[(frame % 3) * bone_count ..][0..bone_count];
            forwardKinematics(parents, local_positions, local_rotations, current, rotations);
            toe_places[2 * frame] = current[toe_bones[0]];
            toe_places[2 * frame + 1] = current[toe_bones[1]];
            const is_counted: bool = if (counted) |counted_frames| counted_frames[frame] else true;
            if (!is_counted) {
                continue;
            }
            const hips_height: f32 = current[hips][1];
            measures.lowest_hips = @min(measures.lowest_hips, hips_height);
            measures.highest_hips = @max(measures.highest_hips, hips_height);
            if (frame == 0) {
                continue;
            }
            // The toes: each one's step across the floor since the frame before, where its contact is on.
            const previous: []const Vec = positions[((frame + 2) % 3) * bone_count ..][0..bone_count];
            measures.toe_frames += 2;
            for (toe_bones, motion.contacts[frame]) |toe, is_planted| {
                if (!is_planted) {
                    continue;
                }
                const step: Vec = current[toe] - previous[toe];
                const step_across: f32 = @sqrt(step[0] * step[0] + step[2] * step[2]);
                measures.slip_metres += step_across;
                measures.contact_frames += 1;
            }
            if (frame == 1) {
                continue;
            }
            // Every joint's change of velocity over the frame before.
            const before_previous: []const Vec = positions[((frame + 1) % 3) * bone_count ..][0..bone_count];
            for (current[1..], previous[1..], before_previous[1..]) |now, then, before| {
                const second_difference: Vec = now - splat(2) * then + before;
                measures.acceleration_metres += length3(second_difference);
                measures.acceleration_terms += 1;
            }
        }
        try measures.addToesByHeight(gpa, toe_places, counted);
    }

    /// THE TOES' SLIP BY THEIR HEIGHT over a motion whose toes stood at `toe_places` ([frame][left, right]): its floor
    /// the median of its lower toe's height over every frame - a walk or a run keeps a foot down most of the time, a
    /// body lying keeps its toes on the floor - and each counted frame's toe steps from the frame before weighted by
    /// how planted they stand (`plantedWeight`). Scratch from `gpa`, freed before the return.
    fn addToesByHeight(
        measures: *MotionMeasures,
        gpa: Allocator,
        toe_places: []const Vec,
        counted: ?[]const bool,
    ) !void {
        const frame_count: usize = toe_places.len / 2;
        if (frame_count < 2) {
            return;
        }
        const lower_heights: []f32 = try gpa.alloc(f32, frame_count);
        defer gpa.free(lower_heights);
        for (lower_heights, 0..) |*height, frame| {
            height.* = @min(toe_places[2 * frame][1], toe_places[2 * frame + 1][1]);
        }
        sort(f32, lower_heights, {}, ascending(f32));
        const floor_height: f32 = lower_heights[frame_count / 2];
        for (1..frame_count) |frame| {
            const is_counted: bool = if (counted) |counted_frames| counted_frames[frame] else true;
            if (!is_counted) {
                continue;
            }
            for (0..2) |side| {
                const now: Vec = toe_places[2 * frame + side];
                const step: Vec = now - toe_places[2 * (frame - 1) + side];
                const step_across: f32 = @sqrt(step[0] * step[0] + step[2] * step[2]);
                const weight: f32 = plantedWeight(now[1] - floor_height);
                measures.height_slip_metres += weight * step_across;
                measures.height_planted_weight += weight;
                measures.height_toe_frames += 1;
            }
        }
    }

    /// `other`'s sums added to these: the measures of every motion either was given.
    pub fn addMeasures(measures: *MotionMeasures, other: MotionMeasures) void {
        measures.slip_metres += other.slip_metres;
        measures.contact_frames += other.contact_frames;
        measures.toe_frames += other.toe_frames;
        measures.acceleration_metres += other.acceleration_metres;
        measures.acceleration_terms += other.acceleration_terms;
        measures.lowest_hips = @min(measures.lowest_hips, other.lowest_hips);
        measures.highest_hips = @max(measures.highest_hips, other.highest_hips);
        measures.height_slip_metres += other.height_slip_metres;
        measures.height_planted_weight += other.height_planted_weight;
        measures.height_toe_frames += other.height_toe_frames;
    }

    /// The toes' slip by their height (`height_slip_metres`), centimetres a toe-frame - every toe-frame counted,
    /// planted or not, as the literature's tables count it; 0 where none was read.
    pub fn heightSlipCentimetres(measures: MotionMeasures) f64 {
        if (measures.height_toe_frames == 0) {
            return 0;
        }
        const slip_centimetres: f64 = measures.height_slip_metres * centimetres_per_metre;
        return slip_centimetres / _f64(measures.height_toe_frames);
    }

    /// The share of the toe-frames planted by their height, by their weights (`plantedWeight`).
    pub fn heightPlantedShare(measures: MotionMeasures) f64 {
        if (measures.height_toe_frames == 0) {
            return 0;
        }
        return measures.height_planted_weight / _f64(measures.height_toe_frames);
    }

    /// A planted toe's mean slip a frame, in centimetres; 0 where no toe was ever planted.
    pub fn footSlipCentimetres(measures: MotionMeasures) f64 {
        if (measures.contact_frames == 0) {
            return 0;
        }
        const slip_centimetres: f64 = measures.slip_metres * centimetres_per_metre;
        return slip_centimetres / _f64(measures.contact_frames);
    }

    /// The share of the toes' frames whose contact is on.
    pub fn contactShare(measures: MotionMeasures) f64 {
        if (measures.toe_frames == 0) {
            return 0;
        }
        return _f64(measures.contact_frames) / _f64(measures.toe_frames);
    }

    /// The joints' mean change of velocity a frame, in centimetres.
    pub fn jitterCentimetres(measures: MotionMeasures) f64 {
        if (measures.acceleration_terms == 0) {
            return 0;
        }
        const acceleration_centimetres: f64 = measures.acceleration_metres * centimetres_per_metre;
        return acceleration_centimetres / _f64(measures.acceleration_terms);
    }
};

// ------------------------------------------------------------------------------------------------------------------
// A GET-UP READ FROM A MOTION
// ------------------------------------------------------------------------------------------------------------------
//
// The kinematic flow is asked to get a character up from where it lies: a rollout begun at a lying pose. Whether it
// does is read from the head alone. Upright, a character's head is at its usual height - the takes' own, the height
// the head is above for one frame in ten. Lying, the head is near the floor: below a share of that height, 0.3 by
// default (`GetUpProbe`). A rollout HAS RISEN at its first frame whose head reaches a larger share, 0.8 - a
// character standing, or nearly. How soon it rises, and the highest its head reaches, say how good the get-up is;
// how its feet slip and its joints jitter say whether it is believable (`MotionMeasures`).
//
//     head height (m)  0.25  0.24  0.40  0.75  1.10  1.38  1.50      standing 1.62: lying below 0.49, risen from 1.30
//     share            0.15  0.15  0.25  0.46  0.68  0.85  0.93
//                       lying                         risen here, at the sixth frame

/// HOW THE GET-UPS ARE READ (`readGetUp`, `lyingRows`): a lying frame's head is below `lying_share` of the standing
/// head's height, a risen frame's at or above `rise_share`; the lying frames a rollout begins at are kept
/// `spacing_seconds` apart at least. A rollout is read against the take it began in, read on from the same frame
/// (`GetUpVerdict`): it RISES AS THE TAKE DOES when it rises no later than the take's own rise and `slack_seconds`
/// more (an actor lying at the start of a long lying stretch takes seconds to get up, and a flow need not be
/// quicker), and TOO FAST when it rises in under `fastest_share` of the take's own time: a pose that jumps to
/// standing, not a get-up. Its SNAP is its fastest joint over its first `snap_seconds` (`fastestJointSpeed`), beside
/// the takes' own from their lying frames.
pub const GetUpProbe = struct {
    lying_share: f32 = 0.3,
    rise_share: f32 = 0.8,
    spacing_seconds: f32 = 0.25,
    slack_seconds: f32 = 2,
    fastest_share: f32 = 1.0 / 3.0,
    snap_seconds: f32 = 0.25,
};

/// THE HEAD's HEIGHT, FRAME BY FRAME: joint `head`'s global height - y, metres, the capture's up - in every frame of
/// `motion`, whose skeleton's parents are `parents`, by forward kinematics (`forwardKinematics`). Memory: one frame's
/// global transforms from `gpa`, freed before the return.
pub fn headHeights(
    gpa: Allocator,
    motion: Motion,
    parents: []const i32,
    head: usize,
    out_heights: []f32,
) !void {
    assertf(out_heights.len == motion.frame_count, @src(), "{d} heights for {d} frames", .{
        out_heights.len,
        motion.frame_count,
    });
    const global_positions: []Vec = try gpa.alloc(Vec, motion.bone_count);
    defer gpa.free(global_positions);
    const global_rotations: []Quat = try gpa.alloc(Quat, motion.bone_count);
    defer gpa.free(global_rotations);
    for (out_heights, 0..) |*height, frame| {
        const first: usize = motion.at(frame, 0);
        const local_positions: []const Vec = motion.local_positions[first..][0..motion.bone_count];
        const local_rotations: []const Quat = motion.local_rotations[first..][0..motion.bone_count];
        forwardKinematics(parents, local_positions, local_rotations, global_positions, global_rotations);
        height.* = global_positions[head][1];
    }
}

/// THE HEAD's HEIGHTS OF A SET OF TAKES' RANGES, every frame of each range one after another - the order of their
/// flow's table (`FlowExamples`) - into `out_heights`, as long as the ranges' frames together. Memory: each range's
/// motion and the transforms from `gpa`, freed before the return.
pub fn rangesHeadHeights(
    gpa: Allocator,
    ranges: []const TakeRange,
    head: usize,
    out_heights: []f32,
) !void {
    var row: usize = 0;
    for (ranges) |range| {
        var motion: Motion = try .ofRange(gpa, range);
        defer motion.deinit(gpa);
        const parents: []const i32 = range.prepared.skeleton.parents;
        try headHeights(gpa, motion, parents, head, out_heights[row..][0..range.count]);
        row += range.count;
    }
    assertf(row == out_heights.len, @src(), "{d} heights for the ranges' {d} frames", .{ out_heights.len, row });
}

/// THE STANDING HEAD's HEIGHT of frames whose heads are `heights`: the height the head is above for one frame in ten
/// - the 90th percentile. Takes that stand, walk, run and dance most of the time put it at the head's usual upright
/// height; a crouch, a fall and a lying stretch fall below it. Memory: a sorted copy from `gpa`, freed before the
/// return.
pub fn standingHeadHeight(gpa: Allocator, heights: []const f32) !f32 {
    assertf(heights.len > 0, @src(), "the standing head of no frames", .{});
    const sorted: []f32 = try gpa.dupe(f32, heights);
    defer gpa.free(sorted);
    sort(f32, sorted, {}, ascending(f32));
    const percentile_index: usize = (sorted.len * 9) / 10;
    return sorted[@min(percentile_index, sorted.len - 1)];
}

/// THE LYING FRAMES AS ROWS OF THE FLOW's TABLE: among frames whose heads are `heights` - the ranges' frames one after
/// another (`rangesHeadHeights`), each range `range_counts` frames long - every frame whose head is below the lying
/// share of `standing_head`, kept where it lies at least `spacing_frames` after the last row kept in its range: a
/// lying stretch is many frames alike. At most `out_rows.len` rows kept, in order; returns how many.
pub fn lyingRows(
    heights: []const f32,
    range_counts: []const usize,
    standing_head: f32,
    probe: GetUpProbe,
    spacing_frames: usize,
    out_rows: []usize,
) usize {
    const lying_height: f32 = probe.lying_share * standing_head;
    var kept: usize = 0;
    var range_first: usize = 0;
    for (range_counts) |range_count| {
        var last_kept: ?usize = null;
        for (range_first..range_first + range_count) |row| {
            if (kept == out_rows.len) {
                return kept;
            }
            if (heights[row] >= lying_height) {
                continue;
            }
            const is_spaced: bool = if (last_kept) |last| row - last >= spacing_frames else true;
            if (!is_spaced) {
                continue;
            }
            out_rows[kept] = row;
            kept += 1;
            last_kept = row;
        }
        range_first += range_count;
    }
    return kept;
}

/// A GET-UP AGAINST ITS BAR (`GetUpReading.verdictAgainst`): a rollout read beside its bar - the take it began in,
/// read on from the same frame - by the probe's slack and fastest share (`GetUpProbe`). BEGAN STANDING: its first frame
/// is not lying, so its rise says nothing of a get-up - only that the pose code did not hold the lying pose. LAY ON: it
/// never rose. TOO FAST: it rose in under the fastest share of the bar's own rise - a pose that jumps to standing. AS
/// THE BAR: it rose no later than the bar's rise and the slack - the get-up a way may be made of. LATE: it rose, after
/// that. A bar that never rose - a take lying on to its range's end - sets no time: only the slack bounds the rise,
/// and no rise is too fast.
///
///     the bar rose in 1.2 s; the slack 2 s; the fastest share a third (0.4 s):
///     risen at   0 s ...... 0.4 s ...................... 3.2 s ...... never
///                 too fast   |        as the bar          |    late     lay on
pub const GetUpVerdict = enum { began_standing, lay_on, too_fast, as_the_bar, late };

/// A ROLLOUT READ AS A GET-UP (this section's head): its head at its first frame, as a share of the standing head;
/// whether its head reached the rise share, the seconds after its start it first did, and the highest its head
/// reached, as a share of standing. A rollout whose first frame is not lying - whose start, sampled from a lying
/// frame's code and decoded, came out standing - BEGAN STANDING: its rise says nothing of a get-up, only that the pose
/// code did not hold the lying pose (`beganLying`).
pub const GetUpReading = struct {
    start_share: f32 = 0,
    has_risen: bool = false,
    rise_seconds: f32 = 0,
    highest_share: f32 = 0,

    /// Whether the rollout's first frame is lying, by the probe's lying share.
    pub fn beganLying(reading: GetUpReading, probe: GetUpProbe) bool {
        return reading.start_share < probe.lying_share;
    }

    /// The rollout's verdict against `bar`, the take it began in read on from the same frame (`GetUpVerdict`): the
    /// cheap facts first - began standing, lay on - then its rise against the bar's.
    pub fn verdictAgainst(
        reading: GetUpReading,
        bar: GetUpReading,
        probe: GetUpProbe,
    ) GetUpVerdict {
        if (!reading.beganLying(probe)) {
            return .began_standing;
        }
        if (!reading.has_risen) {
            return .lay_on;
        }
        const bar_rise: f32 = if (bar.has_risen) bar.rise_seconds else 0;
        const is_too_fast: bool = bar.has_risen and reading.rise_seconds < probe.fastest_share * bar_rise;
        if (is_too_fast) {
            return .too_fast;
        }
        const is_as_the_bar: bool = reading.rise_seconds <= bar_rise + probe.slack_seconds;
        if (is_as_the_bar) {
            return .as_the_bar;
        }
        return .late;
    }
};

/// THE GET-UP OF A ROLLOUT whose heads are `heights`, a frame each `frame_seconds` apart (`GetUpReading`).
pub fn readGetUp(
    heights: []const f32,
    frame_seconds: f32,
    standing_head: f32,
    probe: GetUpProbe,
) GetUpReading {
    var reading: GetUpReading = .{};
    if (heights.len == 0) {
        return reading;
    }
    reading.start_share = heights[0] / standing_head;
    for (heights, 0..) |height, frame| {
        const share: f32 = height / standing_head;
        reading.highest_share = @max(reading.highest_share, share);
        const rises_here: bool = !reading.has_risen and share >= probe.rise_share;
        if (rises_here) {
            reading.has_risen = true;
            reading.rise_seconds = _f32(frame) * frame_seconds;
        }
    }
    return reading;
}

/// THE SNAP AT A MOTION's START (`GetUpProbe.snap_seconds`): the fastest any joint of `motion` moves between two
/// consecutive frames of its first `frame_count` - the distance between its global positions over the frame's time, in
/// metres a second - by forward kinematics, the skeleton's parents `parents`. A flow begun at a pose outside its data
/// pulls the pose into the data in its first frames - the clip to the latent's bounds, the network's own pull - and
/// the decoded pose jumps: a tracker following it would chase the jump. An actor lying still and beginning to rise
/// moves slowly; a start that snaps is faster than any of the takes' from their lying frames. Memory: two frames'
/// global transforms from `gpa`, freed before the return.
pub fn fastestJointSpeed(
    gpa: Allocator,
    motion: Motion,
    parents: []const i32,
    frame_count: usize,
) !f32 {
    const bone_count: usize = motion.bone_count;
    const frames_read: usize = @min(frame_count, motion.frame_count);
    if (frames_read < 2) {
        return 0;
    }
    const global_positions: []Vec = try gpa.alloc(Vec, 2 * bone_count);
    defer gpa.free(global_positions);
    const global_rotations: []Quat = try gpa.alloc(Quat, bone_count);
    defer gpa.free(global_rotations);
    var fastest: f32 = 0;
    for (0..frames_read) |frame| {
        const now: []Vec = global_positions[(frame % 2) * bone_count ..][0..bone_count];
        const before: []const Vec = global_positions[((frame + 1) % 2) * bone_count ..][0..bone_count];
        const first: usize = motion.at(frame, 0);
        const local_positions: []const Vec = motion.local_positions[first..][0..bone_count];
        const local_rotations: []const Quat = motion.local_rotations[first..][0..bone_count];
        forwardKinematics(parents, local_positions, local_rotations, now, global_rotations);
        if (frame == 0) {
            continue;
        }
        for (now, before) |position, previous| {
            const step: Vec = position - previous;
            const speed: f32 = @sqrt(dot3(step, step)) / motion.frame_seconds;
            fastest = @max(fastest, speed);
        }
    }
    return fastest;
}

// ------------------------------------------------------------------------------------------------------------------
// THE RISE GOAL
// ------------------------------------------------------------------------------------------------------------------
//
// Left to itself, the flow continues a lie as the takes continued it: lying on, rolling, crawling or rising, at the
// takes' pace and with fresh noise every frame - so from a lying pose it may hesitate for seconds, or never rise in a
// get-up's length. To be asked for a get-up, it is given a goal beside its previous frame: how soon its head is to be
// up. Every frame of the takes has its own, read from where its head goes next; a rollout asked to rise is given a
// countdown, one frame's time less at each frame, and then "up" for as long as it runs.
//
//     time (s)          0    0.2  0.4  ...  2.0  2.2  2.4  2.6  2.8
//     head height (m)   0.30 0.30 0.30 ...  0.40 0.90 1.35 1.60 1.60     up from 1.30, 0.8 of a standing 1.62
//     seconds to rise   2.4  2.2  2.0  ...  0.4  0.2  0    0    0        steady: up, and still up a second on
//     goal, cap 4 s     0.60 0.55 0.50 ...  0.10 0.05 0    0    0        the countdown, each with its mask 1
//
// A countdown rather than a fixed horizon ("the head up one second from now"): from a flat lie the takes seldom have
// the head up a second later - their rises from the floor take seconds - so a fixed horizon asks for motion the data
// lacks, which a flow answers by ignoring the goal or by snapping. The countdown asks for the lie's own pace, and can
// be shortened where a rise must be quick. It is the time to arrival that in-betweening conditions on, turned to the
// rise.

/// THE RISE GOAL (this section's head): a frame's goal is the seconds from it until its head is up - at least the
/// probe's rise share of the standing head (`GetUpProbe.rise_share`) - and stays up for `hold_seconds`, as two numbers
/// (`width`): that countdown in units of `cap_seconds`, and a mask.
///
///     a frame lying, its head up and staying up 2.5 s later           (0.625, 1)   with the cap at 4 s
///     a frame up, staying up for the hold                             (0, 1)
///     a frame whose steady rise is beyond the cap, or beyond what     (0, 0)       no goal
///     its range shows
///
/// A frame whose head is up but drops within the hold - a stumble, a fall beginning - counts down to its next steady
/// rise, where that is within the cap. The cap keeps the countdown where the takes have one: a frame lying for minutes
/// has no rise to count down to. A rollout asked to rise counts down from the seconds asked (`ofSeconds`), a frame's
/// time each frame, then holds at (0, 1): be up, and stay up (the flow's `flow_sample_begin`).
pub const RiseGoal = struct {
    cap_seconds: f32 = 4,
    hold_seconds: f32 = 1,

    /// The goal's numbers: the countdown, then the mask.
    pub const width: usize = 2;

    /// No goal: the free flow.
    pub const none = [width]f32{ 0, 0 };

    /// The goal of a rollout asked to rise in `seconds` - beyond the cap, the cap: the longest the takes count down
    /// from.
    pub fn ofSeconds(goal: RiseGoal, seconds: f32) [width]f32 {
        const held_seconds: f32 = clamp(seconds, 0, goal.cap_seconds);
        return .{ held_seconds / goal.cap_seconds, 1 };
    }

    /// How far a countdown runs in a frame of `frame_seconds`, in the cap's units.
    pub fn countdownStep(goal: RiseGoal, frame_seconds: f32) f32 {
        return frame_seconds / goal.cap_seconds;
    }
};

/// THE STATE A FLOW IS ASKED TO HOLD (Simon, Dec 8: "a drop down for dancing or being on the ground and normal";
/// robotgpu_plan.md KL): upright - standing, walking, running, rising; on the ground - falling, lying, crawling; or
/// dancing. One-hot in the flow's goal row after the rise goal (`FlowGoal`); each frame of the takes is given its own
/// (`writeBodyStates`).
pub const BodyState = enum(u8) {
    normal,
    ground,
    dance,

    /// How many states there are: the one-hot's numbers.
    pub const count: usize = @typeInfo(BodyState).@"enum".field_names.len;

    /// The state as the goal row holds it: 1 at its own place, 0 at the others'.
    pub fn oneHot(state: BodyState) [count]f32 {
        var numbers: [count]f32 = @splat(0);
        numbers[@backingInt(state)] = 1;
        return numbers;
    }
};

/// THE FLOW's GOAL ROW (`zn_mlp.flow_goal_width`): the rise goal's numbers (`RiseGoal`), then the state asked, one-hot
/// (`BodyState`). All zero: the free flow, as a training row whose goal was dropped.
pub const FlowGoal = struct {
    /// The goal's numbers.
    pub const width: usize = RiseGoal.width + BodyState.count;
    /// Where the state begins in the row.
    pub const state_column: usize = RiseGoal.width;
    /// No goal: the free flow.
    pub const none: [width]f32 = @splat(0);

    /// The goal of a rollout asked to rise as `rise` says (`RiseGoal.ofSeconds`; `RiseGoal.none`, not to) and to hold
    /// `state` (null, none).
    pub fn of(rise: [RiseGoal.width]f32, state: ?BodyState) [width]f32 {
        var numbers: [width]f32 = none;
        numbers[0..RiseGoal.width].* = rise;
        if (state) |asked| {
            numbers[state_column..][0..BodyState.count].* = asked.oneHot();
        }
        return numbers;
    }

    /// The goal of a rollout asked to hold `state`, with no countdown to a rise.
    pub fn ofState(state: BodyState) [width]f32 {
        return of(RiseGoal.none, state);
    }

    /// The goal of a rollout asked to rise as `rise` says (`RiseGoal.ofSeconds`), with no state asked.
    pub fn ofRise(rise: [RiseGoal.width]f32) [width]f32 {
        return of(rise, null);
    }
};

/// HOW A TABLE's FRAMES WERE GIVEN THEIR GOALS (`writeRiseGoals`): counting down to a rise, already up and staying up,
/// or none.
pub const RiseGoalCounts = struct {
    rising: usize = 0,
    up: usize = 0,
    none: usize = 0,
};

/// THE RISE GOALS OF A FLOW's TABLE (`RiseGoal`): for frames whose heads are `heights` - the ranges' frames one after
/// another (`rangesHeadHeights`), each range `range_counts` frames long, `frame_seconds` apart - each frame's goal
/// into `out_goals` ([frame][goal], `FlowGoal`'s whole rows: the rise goal, no state asked - `writeBodyStates` gives
/// the states), read within its own range: a range's frames after its last are not the take's
/// to give, so a rise the range does not show held to its end is no goal. Each range is walked backwards with two
/// things carried: how many frames from here on the head stays up without a break, and the nearest frame from here on
/// that is up and stays up for the hold - the steady rise each frame counts down to.
pub fn writeRiseGoals(
    heights: []const f32,
    range_counts: []const usize,
    standing_head: f32,
    probe: GetUpProbe,
    goal: RiseGoal,
    frame_seconds: f32,
    out_goals: []f32,
) RiseGoalCounts {
    const width: usize = FlowGoal.width;
    assertf(out_goals.len == heights.len * width, @src(), "{d} numbers for the goals of {d} frames", .{
        out_goals.len,
        heights.len,
    });
    const risen_height: f32 = probe.rise_share * standing_head;
    const hold_frames: usize = @round(goal.hold_seconds / frame_seconds);
    var counts: RiseGoalCounts = .{};
    var range_first: usize = 0;
    for (range_counts) |range_count| {
        const range_end: usize = range_first + range_count;
        var up_run: usize = 0;
        var steady_rise: ?usize = null;
        var row: usize = range_end;
        while (row > range_first) {
            row -= 1;
            const is_up: bool = heights[row] >= risen_height;
            up_run = if (is_up) up_run + 1 else 0;
            // Up for this frame and the hold's frames after it: a steady rise.
            if (up_run > hold_frames) {
                steady_rise = row;
            }
            const goal_numbers: *[FlowGoal.width]f32 = out_goals[row * width ..][0..width];
            const rise_row: usize = steady_rise orelse {
                goal_numbers.* = FlowGoal.none;
                counts.none += 1;
                continue;
            };
            const seconds: f32 = _f32(rise_row - row) * frame_seconds;
            if (seconds > goal.cap_seconds) {
                goal_numbers.* = FlowGoal.none;
                counts.none += 1;
                continue;
            }
            goal_numbers.* = FlowGoal.ofRise(.{ seconds / goal.cap_seconds, 1 });
            if (rise_row == row) {
                counts.up += 1;
            } else {
                counts.rising += 1;
            }
        }
        range_first = range_end;
    }
    assertf(range_first == heights.len, @src(), "{d} heights for the ranges' {d} frames", .{
        heights.len,
        range_first,
    });
    return counts;
}

/// HOW A TABLE's FRAMES WERE GIVEN THEIR STATES (`writeBodyStates`): the frames of each state, in `BodyState`'s order.
pub const BodyStateCounts = struct {
    frames: [BodyState.count]usize = @splat(0),
};

/// One range's states (`writeBodyStates`), its heads at `heights`, into `out_states`: walked backwards, carrying the
/// state settled at or after each frame, and writing it `lead_frames` back.
fn writeRangeStates(
    heights: []const f32,
    risen_height: f32,
    hold_frames: usize,
    lead_frames: usize,
    out_states: []BodyState,
) void {
    var up_run: usize = 0;
    var down_run: usize = 0;
    var settled: ?BodyState = null;
    var last_settled: ?BodyState = null;
    var last_settled_row: usize = 0;
    var row: usize = heights.len;
    while (row > 0) {
        row -= 1;
        const is_up: bool = heights[row] >= risen_height;
        up_run = if (is_up) up_run + 1 else 0;
        down_run = if (is_up) 0 else down_run + 1;
        // Up, or down, for this frame and the hold's frames after it: settled.
        const settles_up: bool = up_run > hold_frames;
        const settles_down: bool = down_run > hold_frames;
        const settles: bool = settles_up or settles_down;
        if (settles) {
            const state: BodyState = if (settles_up) .normal else .ground;
            settled = state;
            if (last_settled == null) {
                last_settled = state;
                last_settled_row = row;
            }
        }
        const has_frame_back: bool = row >= lead_frames;
        if (settled) |state| {
            if (has_frame_back) {
                out_states[row - lead_frames] = state;
            }
        }
    }
    // The frames whose look reaches past the last settled frame - a range never settled, every frame - take its state.
    const tail_state: BodyState = last_settled orelse .normal;
    const tail_first: usize = if (last_settled == null) 0 else (last_settled_row + 1) -| lead_frames;
    @memset(out_states[tail_first..], tail_state);
}

/// THE STATES OF A FLOW's TABLE (`BodyState`; robotgpu_plan.md KL2): for frames whose heads are `heights` - the ranges'
/// frames one after another (`rangesHeadHeights`), each range `range_counts` frames long, `frame_seconds` apart - each
/// frame's state into `out_states`. A dance range's every frame is dance (`range_is_dance`). Any other range's frame
/// takes the state its head next SETTLES in, looked for from `lead_seconds` after it: settled up where the head stays
/// at the rise's height (`GetUpProbe.rise_share` of `standing_head`, as the rise goal reads it) for that frame and
/// `hold_seconds` after it, settled down where it stays under it as long - up normal, down ground. So a fall's frames
/// are ground from a little before the head goes down, and a rise's normal from a little before it is up: a lying
/// frame is asked normal where its actor is about to rise, and asked normal, a lying body has seen how a rise begins.
/// The frames whose look reaches past the range's last settled frame take its state; a range never settled is normal.
pub fn writeBodyStates(
    heights: []const f32,
    range_counts: []const usize,
    range_is_dance: []const bool,
    standing_head: f32,
    probe: GetUpProbe,
    hold_seconds: f32,
    lead_seconds: f32,
    frame_seconds: f32,
    out_states: []BodyState,
) BodyStateCounts {
    const sizes_agree: bool = out_states.len == heights.len and range_is_dance.len == range_counts.len;
    assertf(sizes_agree, @src(), "{d} states for {d} frames, {d} dance flags for {d} ranges", .{
        out_states.len,
        heights.len,
        range_is_dance.len,
        range_counts.len,
    });
    const risen_height: f32 = probe.rise_share * standing_head;
    const hold_frames: usize = @round(hold_seconds / frame_seconds);
    const lead_frames: usize = @round(lead_seconds / frame_seconds);
    var counts: BodyStateCounts = .{};
    var range_first: usize = 0;
    for (range_counts, range_is_dance) |range_count, is_dance| {
        const range_end: usize = range_first + range_count;
        const range_states: []BodyState = out_states[range_first..range_end];
        if (is_dance) {
            @memset(range_states, .dance);
        } else {
            const range_heights: []const f32 = heights[range_first..range_end];
            writeRangeStates(range_heights, risen_height, hold_frames, lead_frames, range_states);
        }
        for (range_states) |state| {
            counts.frames[@backingInt(state)] += 1;
        }
        range_first = range_end;
    }
    assertf(range_first == heights.len, @src(), "{d} heights for the ranges' {d} frames", .{
        heights.len,
        range_first,
    });
    return counts;
}

// ------------------------------------------------------------------------------------------------------------------
// A MOTION AS A PICTURE
// ------------------------------------------------------------------------------------------------------------------

/// HOW A MOTION IS DRAWN (`pictureOfMotion`): the picture's width in pixels; the height of the panel that shows the
/// path from above; a figure every `figure_seconds`, `figures_a_row` of them to a row, at `metre_pixels` a metre.
pub const PictureStyle = struct {
    width: f32 = 1200,
    path_height: f32 = 420,
    figure_seconds: f32 = 2,
    figures_a_row: usize = 15,
    metre_pixels: f32 = 44,
};

/// What a motion's picture labels its frames with (`pictureOfMotion`): each label's name and its colour, as SVG
/// writes one ("#2471a3").
pub const PictureLabels = struct {
    names: []const []const u8,
    colours: []const []const u8,
};

/// A MOTION AS A PICTURE - the text of an SVG document, to open in a browser: `title` on the first line (plain text,
/// no markup) and the labels' legend under it; then the simulation bone's path seen from above, each stretch in the
/// colour of its frames' label, its start a ring and every second a dot; then the character every `figure_seconds`
/// seen from its side - each bone a line from its parent's joint, placed in the simulation bone's own frame so that
/// every figure faces right and stands on the floor - in its frame's label's colour, its time under it.
/// `parents` the motion's skeleton's; `frame_labels` one a frame, each an index into `labels`. Memory: the text with
/// `gpa`, the caller's to free; the scratch freed before the return.
pub fn pictureOfMotion(
    gpa: Allocator,
    motion: Motion,
    parents: []const i32,
    frame_labels: []const u8,
    labels: PictureLabels,
    title: []const u8,
    style: PictureStyle,
) ![]u8 {
    const frame_count: usize = motion.frame_count;
    const bone_count: usize = motion.bone_count;
    assertf(frame_labels.len == frame_count and frame_count > 0, @src(), "{d} labels for {d} frames", .{
        frame_labels.len,
        frame_count,
    });
    assertf(labels.names.len == labels.colours.len, @src(), "{d} names, {d} colours", .{
        labels.names.len,
        labels.colours.len,
    });
    const margin: f32 = 16;
    const header_height: f32 = 52;
    const label_height: f32 = 16;
    const cell_width: f32 = style.width / _f32(style.figures_a_row);
    const figure_height: f32 = 2 * style.metre_pixels;
    const cell_height: f32 = figure_height + label_height + 8;
    const seconds: f32 = _f32(frame_count - 1) * motion.frame_seconds;
    const whole_figures: usize = @floor(seconds / style.figure_seconds);
    const figure_count: usize = whole_figures + 1;
    const row_count: usize = (figure_count + style.figures_a_row - 1) / style.figures_a_row;
    const height: f32 = header_height + style.path_height + _f32(row_count) * cell_height + margin;
    var text: Io.Writer.Allocating = .init(gpa);
    errdefer text.deinit();
    const writer: *Io.Writer = &text.writer;
    try writer.print("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{d:.0}\" height=\"{d:.0}\" " ++
        "viewBox=\"0 0 {d:.0} {d:.0}\" font-family=\"sans-serif\">\n", .{ style.width, height, style.width, height });
    try writer.print("<rect width=\"{d:.0}\" height=\"{d:.0}\" fill=\"#ffffff\"/>\n", .{ style.width, height });
    try writer.print("<text x=\"{d:.0}\" y=\"22\" font-size=\"15\" font-weight=\"bold\">{s}</text>\n", .{
        margin,
        title,
    });
    // The legend.
    var legend_x: f32 = margin;
    for (labels.names, labels.colours) |name, colour| {
        try writer.print("<rect x=\"{d:.0}\" y=\"32\" width=\"12\" height=\"12\" fill=\"{s}\"/>", .{
            legend_x,
            colour,
        });
        try writer.print("<text x=\"{d:.0}\" y=\"43\" font-size=\"12\">{s}</text>\n", .{ legend_x + 16, name });
        legend_x += 24 + 8 * _f32(name.len);
    }
    // The path from above: the frames' places scaled into the panel, the floor's x across and its z up.
    var lowest_x: f32 = inf_f32;
    var highest_x: f32 = -inf_f32;
    var lowest_z: f32 = inf_f32;
    var highest_z: f32 = -inf_f32;
    for (0..frame_count) |frame| {
        const place: Vec = motion.local_positions[motion.at(frame, 0)];
        lowest_x = @min(lowest_x, place[0]);
        highest_x = @max(highest_x, place[0]);
        lowest_z = @min(lowest_z, place[2]);
        highest_z = @max(highest_z, place[2]);
    }
    const shortest_span: f32 = 1;
    const span_x: f32 = @max(highest_x - lowest_x, shortest_span);
    const span_z: f32 = @max(highest_z - lowest_z, shortest_span);
    const panel_width: f32 = style.width - 2 * margin;
    const panel_height: f32 = style.path_height - 2 * margin;
    const path_scale: f32 = @min(panel_width / span_x, panel_height / span_z);
    const centre_x: f32 = 0.5 * (lowest_x + highest_x);
    const centre_z: f32 = 0.5 * (lowest_z + highest_z);
    const panel_centre_x: f32 = 0.5 * style.width;
    const panel_centre_y: f32 = header_height + 0.5 * style.path_height;
    try writer.print("<rect x=\"{d:.0}\" y=\"{d:.0}\" width=\"{d:.0}\" height=\"{d:.0}\" fill=\"#f6f6f6\"/>\n", .{
        margin,
        header_height,
        panel_width,
        style.path_height - margin,
    });
    var run_first: usize = 0;
    while (run_first < frame_count) {
        const run_label: u8 = frame_labels[run_first];
        var run_end: usize = run_first + 1;
        while (run_end < frame_count and frame_labels[run_end] == run_label) : (run_end += 1) {}
        // The stretch, and the first frame of the next one so that the path has no gap.
        const last_drawn: usize = @min(run_end, frame_count - 1);
        try writer.print("<polyline fill=\"none\" stroke=\"{s}\" stroke-width=\"2\" points=\"", .{
            labels.colours[run_label],
        });
        for (run_first..last_drawn + 1) |frame| {
            const place: Vec = motion.local_positions[motion.at(frame, 0)];
            const page_x: f32 = panel_centre_x + (place[0] - centre_x) * path_scale;
            const page_y: f32 = panel_centre_y - (place[2] - centre_z) * path_scale;
            try writer.print("{d:.1},{d:.1} ", .{ page_x, page_y });
        }
        try writer.writeAll("\"/>\n");
        run_first = run_end;
    }
    const rounded_frames_a_second: usize = @round(1 / motion.frame_seconds);
    const frames_a_second: usize = @max(rounded_frames_a_second, 1);
    var second_frame: usize = 0;
    while (second_frame < frame_count) : (second_frame += frames_a_second) {
        const place: Vec = motion.local_positions[motion.at(second_frame, 0)];
        const page_x: f32 = panel_centre_x + (place[0] - centre_x) * path_scale;
        const page_y: f32 = panel_centre_y - (place[2] - centre_z) * path_scale;
        const radius: f32 = if (second_frame == 0) 6 else 1.6;
        const fill: []const u8 = if (second_frame == 0) "none" else "#000000";
        try writer.print("<circle cx=\"{d:.1}\" cy=\"{d:.1}\" r=\"{d:.1}\" fill=\"{s}\" stroke=\"#000000\"/>\n", .{
            page_x,
            page_y,
            radius,
            fill,
        });
    }
    // The figures, seen from their side in the simulation bone's frame: its forward to the right, up the page's up.
    const positions: []Vec = try gpa.alloc(Vec, bone_count);
    defer gpa.free(positions);
    const rotations: []Quat = try gpa.alloc(Quat, bone_count);
    defer gpa.free(rotations);
    const figures_top: f32 = header_height + style.path_height;
    for (0..figure_count) |figure| {
        const figure_time: f32 = _f32(figure) * style.figure_seconds;
        const nearest_frame: usize = @round(figure_time / motion.frame_seconds);
        const figure_frame: usize = @min(nearest_frame, frame_count - 1);
        const first: usize = motion.at(figure_frame, 0);
        const local_positions: []const Vec = motion.local_positions[first..][0..bone_count];
        const local_rotations: []const Quat = motion.local_rotations[first..][0..bone_count];
        forwardKinematics(parents, local_positions, local_rotations, positions, rotations);
        const into_root: Quat = conjugate(rotations[0]);
        const root_place: Vec = positions[0];
        const column: usize = figure % style.figures_a_row;
        const row: usize = figure / style.figures_a_row;
        const cell_centre_x: f32 = (_f32(column) + 0.5) * cell_width;
        const floor_y: f32 = figures_top + _f32(row) * cell_height + figure_height;
        const colour: []const u8 = labels.colours[frame_labels[figure_frame]];
        try writer.print("<line x1=\"{d:.1}\" y1=\"{d:.1}\" x2=\"{d:.1}\" y2=\"{d:.1}\" stroke=\"#bbbbbb\"/>\n", .{
            cell_centre_x - 0.4 * cell_width,
            floor_y,
            cell_centre_x + 0.4 * cell_width,
            floor_y,
        });
        for (parents, 0..) |parent, bone| {
            // The bones from the hips down: the simulation bone is no bone of the body.
            if (parent < 1) {
                continue;
            }
            const parent_bone: usize = @intCast(parent);
            const joint_in_root: Vec = rotate(into_root, positions[bone] - root_place);
            const parent_in_root: Vec = rotate(into_root, positions[parent_bone] - root_place);
            try writer.print("<line x1=\"{d:.1}\" y1=\"{d:.1}\" x2=\"{d:.1}\" y2=\"{d:.1}\" stroke=\"{s}\" " ++
                "stroke-width=\"2\" stroke-linecap=\"round\"/>\n", .{
                cell_centre_x + parent_in_root[2] * style.metre_pixels,
                floor_y - parent_in_root[1] * style.metre_pixels,
                cell_centre_x + joint_in_root[2] * style.metre_pixels,
                floor_y - joint_in_root[1] * style.metre_pixels,
                colour,
            });
        }
        try writer.print("<text x=\"{d:.1}\" y=\"{d:.1}\" font-size=\"11\" text-anchor=\"middle\">{d:.0} s</text>\n", .{
            cell_centre_x,
            floor_y + label_height,
            figure_time,
        });
    }
    try writer.writeAll("</svg>\n");
    return text.toOwnedSlice();
}

// ------------------------------------------------------------------------------------------------------------------
// THE FLOW's EXAMPLES
// ------------------------------------------------------------------------------------------------------------------

/// THE FLOW's EXAMPLES (the reference's training pairs): every frame of the ranges normalised
/// (`PoseStatistics.normalise`) into one table, range after range, frame after frame; and every PAIR a range holds - a
/// frame and the frame after it - as two row numbers of the table: the frame that was, the flow's condition, and the
/// frame that came next, its target. A pair never crosses from one range into the next. Its slices are allocated by
/// `ofRanges` from `gpa` and freed by `deinit`.
pub const FlowExamples = struct {
    width: usize,
    frame_count: usize,
    normalised: []f32,
    previous_rows: []u32,
    next_rows: []u32,

    pub fn ofRanges(
        gpa: Allocator,
        statistics: PoseStatistics,
        ranges: []const TakeRange,
    ) !FlowExamples {
        const width: usize = statistics.layout.width();
        var frame_count: usize = 0;
        var pair_count: usize = 0;
        for (ranges) |range| {
            frame_count += range.count;
            pair_count += if (range.count >= 2) range.count - 1 else 0;
        }
        const normalised: []f32 = try gpa.alloc(f32, frame_count * width);
        errdefer gpa.free(normalised);
        const previous_rows: []u32 = try gpa.alloc(u32, pair_count);
        errdefer gpa.free(previous_rows);
        const next_rows: []u32 = try gpa.alloc(u32, pair_count);
        errdefer gpa.free(next_rows);
        const pose: []f32 = try gpa.alloc(f32, width);
        defer gpa.free(pose);
        var row: usize = 0;
        var pair: usize = 0;
        for (ranges) |range| {
            for (0..range.count) |frame_in_range| {
                const frame: usize = range.first + frame_in_range;
                writePoseVector(range.prepared.*, frame, pose);
                statistics.normalise(pose, normalised[row * width ..][0..width]);
                if (frame_in_range > 0) {
                    previous_rows[pair] = @intCast(row - 1);
                    next_rows[pair] = @intCast(row);
                    pair += 1;
                }
                row += 1;
            }
        }
        const examples: FlowExamples = .{
            .width = width,
            .frame_count = frame_count,
            .normalised = normalised,
            .previous_rows = previous_rows,
            .next_rows = next_rows,
        };
        return examples;
    }

    /// Row `row` of the table: one frame's normalised pose vector.
    pub fn rowOf(examples: FlowExamples, row: usize) []const f32 {
        return examples.normalised[row * examples.width ..][0..examples.width];
    }

    /// THE EXAMPLES OF THE TABLE's FIRST `row_count` ROWS, a view of these - nothing copied: `ofRanges` lays its
    /// ranges in order, each range's pairs inside it, so the ranges laid first are the table's first rows and their
    /// pairs the first pairs. `row_count` must end a range. What the takes laid before others are, in a table that
    /// holds both. The view is never freed itself: the examples it views are.
    pub fn leading(examples: FlowExamples, row_count: usize) FlowExamples {
        assertf(row_count <= examples.frame_count, @src(), "the first {d} rows of {d}", .{
            row_count,
            examples.frame_count,
        });
        var pair_count: usize = 0;
        while (pair_count < examples.next_rows.len and examples.next_rows[pair_count] < row_count) {
            pair_count += 1;
        }
        // The first pair left out begins at the row or after it: no pair crosses it.
        const is_last_pair: bool = pair_count == examples.next_rows.len;
        const next_pair_first: usize = if (is_last_pair) row_count else examples.previous_rows[pair_count];
        assertf(next_pair_first >= row_count, @src(), "row {d} is inside a range: a pair from row {d}", .{
            row_count,
            next_pair_first,
        });
        const view: FlowExamples = .{
            .width = examples.width,
            .frame_count = row_count,
            .normalised = examples.normalised[0 .. row_count * examples.width],
            .previous_rows = examples.previous_rows[0..pair_count],
            .next_rows = examples.next_rows[0..pair_count],
        };
        return view;
    }

    pub fn pairCount(examples: FlowExamples) usize {
        return examples.next_rows.len;
    }

    pub fn deinit(examples: *FlowExamples, gpa: Allocator) void {
        gpa.free(examples.normalised);
        gpa.free(examples.previous_rows);
        gpa.free(examples.next_rows);
        examples.* = undefined;
    }
};

// ------------------------------------------------------------------------------------------------------------------
// TESTS
// ------------------------------------------------------------------------------------------------------------------

/// The motion and poses the tests read (`test_assets` in build.zig) - the tests' alone: a program that reaches this
/// file has no `assets` module, and needs none, since it compiles no `test` block.
const assets = @import("assets");

/// The walk of the tracking set: LAFAN1's walk1_subject2 on Geno, twenty seconds, its fingers already stripped - its
/// text.
const test_walk: assets.Asset = assets.walk_bvh;
/// The get-up of the tracking set: LAFAN1's fallAndGetUp2_subject2 on Geno - falls, lying, rolling and rising - its
/// text.
const test_getup: assets.Asset = assets.fall_and_get_up_bvh;

/// Whether two takes hold the same skeleton and the same numbers, bit for bit: names, parents, offsets, the clock, and
/// every frame's positions and rotations, compared as bytes (a `Vec` is four f32 lanes, no padding).
fn takesAreBitwiseEqual(left: Take, right: Take) bool {
    const same_joint_count: bool = left.skeleton.names.len == right.skeleton.names.len;
    if (!same_joint_count) {
        return false;
    }
    for (left.skeleton.names, right.skeleton.names) |left_name, right_name| {
        if (!eql(u8, left_name, right_name)) {
            return false;
        }
    }
    const same_parents: bool = eql(i32, left.skeleton.parents, right.skeleton.parents);
    const same_offsets: bool = eql(u8, sliceAsBytes(left.skeleton.offsets), sliceAsBytes(right.skeleton.offsets));
    const same_clock: bool = left.frame_count == right.frame_count and
        eql(u8, asBytes(&left.frame_seconds), asBytes(&right.frame_seconds));
    const same_positions: bool = eql(u8, sliceAsBytes(left.local_positions), sliceAsBytes(right.local_positions));
    const same_rotations: bool = eql(u8, sliceAsBytes(left.local_rotations), sliceAsBytes(right.local_rotations));
    return same_parents and same_offsets and same_clock and same_positions and same_rotations;
}

/// The MD5 of everything a take holds, as bytes: each name with a zero after it, the parents, the offsets, the clock,
/// every frame's positions and rotations.
fn takeDigest(take: Take) [32]u8 {
    var hash: Md5 = .init(.{});
    for (take.skeleton.names) |name| {
        hash.update(name);
        hash.update("\x00");
    }
    hash.update(sliceAsBytes(take.skeleton.parents));
    hash.update(sliceAsBytes(take.skeleton.offsets));
    hash.update(asBytes(&take.frame_count));
    hash.update(asBytes(&take.frame_seconds));
    hash.update(sliceAsBytes(take.local_positions));
    hash.update(sliceAsBytes(take.local_rotations));
    var digest: [Md5.digest_length]u8 = undefined;
    hash.final(&digest);
    return bytesToHex(digest, .lower);
}

test "the trainer's four minute takes, baked, make the take their BVH text made before takeFromCapture - bit for bit" {
    const gpa: Allocator = testing_allocator;
    // Each capture's text, its whole-file take from the table, and `takeDigest` of readTake's take of the text as
    // readTake was at c2790470, before it was split into the parse and takeFromCapture - measured there, Dec 20, the
    // night's takes until then: the split must leave the trainer's numbers where they were, and so must the bake.
    const Capture = struct { text: assets.Asset, baked: assets.Asset, before_the_split: []const u8 };
    const captures = [_]Capture{
        .{ .text = assets.dance1_bvh, .baked = assets.dance1, .before_the_split = "b30feda2ffab0e68297141f3f42b3741" },
        .{
            .text = assets.fall_and_get_up_bvh,
            .baked = assets.fall_and_get_up,
            .before_the_split = "8662073e4974a4fd059abfc8b7ceb013",
        },
        .{ .text = assets.walk_bvh, .baked = assets.walk, .before_the_split = "2403b34886f4d83c3c1781bbcbc3c238" },
        .{ .text = assets.run_bvh, .baked = assets.run, .before_the_split = "7e6ae583202863ba4a3869392ecae220" },
    };
    for (captures) |capture| {
        var from_text: Take = try readTake(gpa, capture.text.bytes(), .{});
        defer from_text.deinit(gpa);
        var baked: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, capture.baked.bytes());
        defer baked.deinit();
        var from_baked: Take = try takeFromCapture(gpa, baked, .{});
        defer from_baked.deinit(gpa);
        try expect(from_text.frame_count > 0);
        try expectEqualStrings(capture.before_the_split, &takeDigest(from_text));
        try expect(takesAreBitwiseEqual(from_text, from_baked));
        // And the comparison sees one bit: the last rotation's lowest bit flipped is another take.
        const last_rotation: *Quat = &from_baked.local_rotations[from_baked.local_rotations.len - 1];
        const last_lanes: *[4]u32 = @ptrCast(last_rotation);
        last_lanes[3] ^= 1;
        try expect(!takesAreBitwiseEqual(from_text, from_baked));
    }
}

test "a get-up read from the head: the worked example, the lying rows kept apart, and the get-up take rising again" {
    const gpa: Allocator = testing_allocator;
    const probe: GetUpProbe = .{};
    // The worked example (this section's head): standing 1.62, risen at the sixth frame, the highest 0.93.
    const example_heights = [_]f32{ 0.25, 0.24, 0.40, 0.75, 1.10, 1.38, 1.50 };
    const frame_seconds: f32 = 1.0 / 30.0;
    const example: GetUpReading = readGetUp(&example_heights, frame_seconds, 1.62, probe);
    try expect(example.beganLying(probe));
    try expect(example.has_risen);
    try expectApproxEqAbs(5 * frame_seconds, example.rise_seconds, 1.0e-6);
    try expectApproxEqAbs(@as(f32, 1.50 / 1.62), example.highest_share, 1.0e-6);
    // A start decoded standing: risen at once, and read as having begun standing, not as a get-up.
    const standing_heights = [_]f32{ 1.55, 1.56, 1.57 };
    const standing: GetUpReading = readGetUp(&standing_heights, frame_seconds, 1.62, probe);
    try expect(!standing.beganLying(probe));
    try expect(standing.has_risen and standing.rise_seconds == 0);
    // The verdicts against a bar risen in 1.2 s (`GetUpVerdict`'s sketch): the worked example, risen in 0.17 s, too
    // fast; risen in 3 s, as the bar; in 3.5 s, late; never, lay on; the start decoded standing, no get-up. Against a
    // bar that never rose only the slack bounds the rise: the worked example is as the bar.
    const bar: GetUpReading = .{ .start_share = 0.15, .has_risen = true, .rise_seconds = 1.2, .highest_share = 0.95 };
    const in_time: GetUpReading = .{ .start_share = 0.15, .has_risen = true, .rise_seconds = 3.0 };
    const late: GetUpReading = .{ .start_share = 0.15, .has_risen = true, .rise_seconds = 3.5 };
    const lying_on: GetUpReading = .{ .start_share = 0.15, .highest_share = 0.4 };
    const never_risen: GetUpReading = .{ .start_share = 0.15 };
    try expectEqual(GetUpVerdict.too_fast, example.verdictAgainst(bar, probe));
    try expectEqual(GetUpVerdict.as_the_bar, in_time.verdictAgainst(bar, probe));
    try expectEqual(GetUpVerdict.late, late.verdictAgainst(bar, probe));
    try expectEqual(GetUpVerdict.lay_on, lying_on.verdictAgainst(bar, probe));
    try expectEqual(GetUpVerdict.began_standing, standing.verdictAgainst(bar, probe));
    try expectEqual(GetUpVerdict.as_the_bar, example.verdictAgainst(never_risen, probe));
    // Lying rows: two ranges; below 0.3 of 1.6 (0.48) are rows 1, 2, 3 of the first and 5, 6 of the second; kept two
    // frames apart at least, within each range.
    const heights = [_]f32{ 1.5, 0.3, 0.3, 0.3, 1.5, 0.2, 0.2 };
    const range_counts = [_]usize{ 4, 3 };
    var rows: [8]usize = undefined;
    const kept: usize = lyingRows(&heights, &range_counts, 1.6, probe, 2, &rows);
    try expectEqual(@as(usize, 3), kept);
    try expectEqual([3]usize{ 1, 3, 5 }, rows[0..3].*);
    // The get-up take: its head upright at a man's height, lying frames in it, and from its first lying frame on, the
    // take itself rising again within a few seconds.
    const source: []const u8 = test_getup.bytes();
    var take: Take = try readTake(gpa, source, .{});
    defer take.deinit(gpa);
    var prepared: PreparedTake = try prepareTake(gpa, take, .{});
    defer prepared.deinit(gpa);
    const head: usize = prepared.skeleton.jointNamed("Head") orelse return error.NoHead;
    const ranges = [_]TakeRange{.{ .prepared = &prepared, .first = 0, .count = prepared.frame_count }};
    const take_heights: []f32 = try gpa.alloc(f32, prepared.frame_count);
    defer gpa.free(take_heights);
    try rangesHeadHeights(gpa, &ranges, head, take_heights);
    const standing_head: f32 = try standingHeadHeight(gpa, take_heights);
    try expect(standing_head > 1.3 and standing_head < 1.9);
    const spacing_frames: usize = @round(probe.spacing_seconds / prepared.frame_seconds);
    var take_rows: [256]usize = undefined;
    const take_counts = [_]usize{prepared.frame_count};
    const lying_count: usize = lyingRows(take_heights, &take_counts, standing_head, probe, spacing_frames, &take_rows);
    try expect(lying_count > 0);
    const first_lying: usize = take_rows[0];
    const rest: GetUpReading = readGetUp(take_heights[first_lying..], prepared.frame_seconds, standing_head, probe);
    try expect(rest.has_risen);
    try expect(rest.rise_seconds < 10);
    // The snap: two bones, the root carried 0.1 m a frame at thirty frames a second - 3 m/s - its child with it; the
    // same motion held still, none; one frame, none to read.
    const snap_parents = [_]i32{ -1, 0 };
    var carried: Motion = try .init(gpa, 2, 3, frame_seconds);
    defer carried.deinit(gpa);
    for (0..3) |frame| {
        carried.local_positions[carried.at(frame, 0)] = .{ 0.1 * _f32(frame), 0, 0, 0 };
        carried.local_positions[carried.at(frame, 1)] = .{ 0, 0.5, 0, 0 };
        carried.local_rotations[carried.at(frame, 0)] = zm.qidentity();
        carried.local_rotations[carried.at(frame, 1)] = zm.qidentity();
    }
    try expectApproxEqAbs(@as(f32, 3), try fastestJointSpeed(gpa, carried, &snap_parents, 3), 1.0e-4);
    try expectApproxEqAbs(@as(f32, 0), try fastestJointSpeed(gpa, carried, &snap_parents, 1), 0);
    for (0..3) |frame| {
        carried.local_positions[carried.at(frame, 0)] = .{ 0.2, 0, 0, 0 };
    }
    try expectApproxEqAbs(@as(f32, 0), try fastestJointSpeed(gpa, carried, &snap_parents, 3), 1.0e-6);
    // The get-up take from its first lying frame: its start no snap - an actor lying still moves slowly.
    const snap_frames: usize = @round(probe.snap_seconds / prepared.frame_seconds);
    const lying_range: TakeRange = .{ .prepared = &prepared, .first = first_lying, .count = snap_frames };
    var lying_start: Motion = try .ofRange(gpa, lying_range);
    defer lying_start.deinit(gpa);
    const take_snap: f32 = try fastestJointSpeed(gpa, lying_start, prepared.skeleton.parents, snap_frames);
    try expect(take_snap < 2);
}

test "rise goals: a countdown to the steady rise, up once there, none past the cap or the range's end" {
    // Three ranges at 60 frames a second, the head up from 0.8 of a standing 1.6 (1.28), the hold a second (60 frames),
    // the cap 4 s:
    //   1. a second lying, half a second rising, two seconds up: the rise's first frame up is the steady rise - the
    //      lying frames count down to it, the frames after it up while a second of the range is left after them, the
    //      last second none (its hold is past the range's end);
    //   2. five seconds lying, then two up: the first second's frames are more than the cap from the rise - none;
    //   3. half a second up, a stumble of ten frames, then two seconds up: the first frames, up but not for the hold,
    //      count down to the second stretch's start.
    const probe: GetUpProbe = .{};
    const goal: RiseGoal = .{};
    const frame_seconds: f32 = 1.0 / 60.0;
    const standing_head: f32 = 1.6;
    const lying_head: f32 = 0.2;
    const range_counts = [_]usize{ 210, 420, 160 };
    const second_first: usize = range_counts[0];
    const third_first: usize = second_first + range_counts[1];
    var heights: [210 + 420 + 160]f32 = undefined;
    // Range 1: 60 lying, 30 rising from 0.2 to 1.6, 120 up.
    for (heights[0..second_first], 0..) |*height, frame| {
        const rising_share: f32 = (_f32(frame) - 59.0) / 30.0;
        height.* = if (frame < 60) lying_head else if (frame < 90) lying_head + rising_share * 1.4 else standing_head;
    }
    // The rise's first frame up: 0.2 + (f - 59) x 1.4 / 30 >= 1.28, f - 59 >= 23.14, so frame 83.
    try expect(heights[82] < 1.28 and heights[83] >= 1.28);
    // Range 2: 300 lying, 120 up. Range 3: 30 up, 10 down, 120 up.
    for (heights[second_first..third_first], 0..) |*height, frame| {
        height.* = if (frame < 300) lying_head else standing_head;
    }
    for (heights[third_first..], 0..) |*height, frame| {
        height.* = if (frame >= 30 and frame < 40) 0.5 else standing_head;
    }
    var goals: [heights.len * FlowGoal.width]f32 = undefined;
    const counts: RiseGoalCounts =
        writeRiseGoals(&heights, &range_counts, standing_head, probe, goal, frame_seconds, &goals);
    const Expected = struct { row: usize, countdown: f32, mask: f32 };
    const expected = [_]Expected{
        // Range 1: frame 0 is 83 frames from the rise; frame 83 is up; 149 is the last with a second after it.
        .{ .row = 0, .countdown = 83.0 / 60.0 / 4.0, .mask = 1 },
        .{ .row = 40, .countdown = 43.0 / 60.0 / 4.0, .mask = 1 },
        .{ .row = 83, .countdown = 0, .mask = 1 },
        .{ .row = 149, .countdown = 0, .mask = 1 },
        .{ .row = 150, .countdown = 0, .mask = 0 },
        .{ .row = 209, .countdown = 0, .mask = 0 },
        // Range 2: frame 0 is 5 s from the rise, frame 59 more than 4; frame 60 is 4 s exactly; frame 200 1.67 s.
        .{ .row = second_first, .countdown = 0, .mask = 0 },
        .{ .row = second_first + 59, .countdown = 0, .mask = 0 },
        .{ .row = second_first + 60, .countdown = 1, .mask = 1 },
        .{ .row = second_first + 200, .countdown = 100.0 / 60.0 / 4.0, .mask = 1 },
        // Range 3: frame 0, up but stumbling within its second, counts down 40 frames to the second stretch.
        .{ .row = third_first, .countdown = 40.0 / 60.0 / 4.0, .mask = 1 },
        .{ .row = third_first + 35, .countdown = 5.0 / 60.0 / 4.0, .mask = 1 },
        .{ .row = third_first + 40, .countdown = 0, .mask = 1 },
    };
    for (expected) |row_goal| {
        const numbers: []const f32 = goals[row_goal.row * FlowGoal.width ..][0..FlowGoal.width];
        try expectApproxEqAbs(row_goal.countdown, numbers[0], 1.0e-5);
        try expectEqual(row_goal.mask, numbers[1]);
        // No state asked: the rise goal's rows leave it to `writeBodyStates`.
        const no_state: [BodyState.count]f32 = @splat(0);
        try expectEqualSlices(f32, &no_state, numbers[FlowGoal.state_column..]);
    }
    // Every frame counted once: range 1 has 83 rising, 67 up, 60 none at its end; range 2 has 60 none from the cap,
    // 240 rising, 60 up, 60 none at its end; range 3 has 30 up-but-stumbling and 10 down rising, 60 up, 60 none.
    try expectEqual(@as(usize, 83 + 240 + 40), counts.rising);
    try expectEqual(@as(usize, 67 + 60 + 60), counts.up);
    try expectEqual(@as(usize, 60 + 60 + 60 + 60), counts.none);
    try expectEqual(heights.len, counts.rising + counts.up + counts.none);
    // A rollout's goal: the seconds asked in the cap's units, held to the cap; the countdown's step a frame's share.
    try expectEqual([2]f32{ 0.5, 1 }, goal.ofSeconds(2));
    try expectEqual([2]f32{ 1, 1 }, goal.ofSeconds(9));
    try expectApproxEqAbs(@as(f32, 1.0 / 240.0), goal.countdownStep(frame_seconds), 1.0e-9);
}

test "body states: a fall ground before the head goes down, a rise normal before it is up, a dance all dance (KL2)" {
    // Ten frames a second, a hold of three frames and a look two frames on; the head risen at 0.8 of a standing 1.
    // One range stands six frames, falls (frame 6 already under the risen height), lies six, rises at frame 13 and
    // stands six; a dance range; a range too short to settle.
    const frame_seconds: f32 = 0.1;
    const probe: GetUpProbe = .{ .rise_share = 0.8 };
    const stand = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    const fall_and_lie = [_]f32{ 0.5, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2 };
    const rise = [_]f32{0.6};
    const heights = stand ++ fall_and_lie ++ rise ++ stand ++ [_]f32{ 0.3, 0.3, 0.3 } ++ [_]f32{ 0.1, 0.1 };
    const range_counts = [_]usize{ 20, 3, 2 };
    const range_is_dance = [_]bool{ false, true, false };
    var states: [heights.len]BodyState = undefined;
    const counts: BodyStateCounts =
        writeBodyStates(&heights, &range_counts, &range_is_dance, 1.0, probe, 0.3, 0.2, frame_seconds, &states);
    // Frames 3 to 5 stand but fall within the hold: they settle with the lying frames, and the look takes ground two
    // frames further back - from frame 1. Frames 11 to 13 lie but rise within the hold: normal from frame 9. The
    // standing frames past the last settled one (frame 16) take its state.
    const first_range = [_]BodyState{.normal} ++ @as([8]BodyState, @splat(.ground)) ++
        @as([11]BodyState, @splat(.normal));
    const expected = first_range ++ @as([3]BodyState, @splat(.dance)) ++ @as([2]BodyState, @splat(.normal));
    try expectEqualSlices(BodyState, &expected, &states);
    try expectEqual([BodyState.count]usize{ 14, 8, 3 }, counts.frames);
    // The goal row: the rise goal's two numbers, then the state one-hot.
    try expectEqual([FlowGoal.width]f32{ 0, 0, 0, 1, 0 }, FlowGoal.ofState(.ground));
    try expectEqual([FlowGoal.width]f32{ 0.5, 1, 0, 0, 0 }, FlowGoal.ofRise(.{ 0.5, 1 }));
}

test "carryIntoTake: the follow placed where the lead ends, the lead's last pose fading into it" {
    // A skeleton of three joints. The lead: two frames lying still, tilted about x, its spine bent. The follow: a root
    // turned 60 degrees about the vertical after a tilt of 80 about x, captured elsewhere on the floor and moving
    // along x, its head nodding. Carried on from the follow's frame 1 for ten frames, the lead's pose fading over four.
    const gpa: Allocator = testing_allocator;
    var names = [3][]const u8{ "Hips", "Spine", "Head" };
    var parents = [3]i32{ -1, 0, 1 };
    var offsets = [3]Vec{ vec(0, 0, 0), vec(0, 0.2, 0), vec(0, 0.3, 0) };
    const skeleton: Skeleton = .{ .names = &names, .parents = &parents, .offsets = &offsets };
    const x_axis: Vec = vec(1, 0, 0);
    const y_axis: Vec = vec(0, 1, 0);
    const z_axis: Vec = vec(0, 0, 1);
    const lead_root: Quat = quatFromAxisAngle(x_axis, radFromDeg(@as(f32, 90)));
    const lead_spine: Quat = quatFromAxisAngle(z_axis, radFromDeg(@as(f32, 30)));
    var lead_positions = [6]Vec{ vec(1, 0.1, 2), offsets[1], offsets[2], vec(1, 0.1, 2), offsets[1], offsets[2] };
    var lead_rotations = [6]Quat{ lead_root, lead_spine, quat_identity, lead_root, lead_spine, quat_identity };
    const lead: Take = .{
        .skeleton = skeleton,
        .frame_count = 2,
        .frame_seconds = 1.0 / 60.0,
        .local_positions = &lead_positions,
        .local_rotations = &lead_rotations,
    };
    const follow_yaw: Quat = quatFromAxisAngle(y_axis, radFromDeg(@as(f32, 60)));
    const follow_root: Quat = qmul(follow_yaw, quatFromAxisAngle(x_axis, radFromDeg(@as(f32, 80))));
    var follow_positions: [36]Vec = undefined;
    var follow_rotations: [36]Quat = undefined;
    for (0..12) |frame| {
        const step: f32 = _f32(frame);
        follow_positions[3 * frame] = vec(-3 + 0.01 * step, 0.2, 5);
        follow_positions[3 * frame + 1] = offsets[1];
        follow_positions[3 * frame + 2] = offsets[2];
        follow_rotations[3 * frame] = follow_root;
        follow_rotations[3 * frame + 1] = quat_identity;
        follow_rotations[3 * frame + 2] = quatFromAxisAngle(x_axis, radFromDeg(2 * step));
    }
    const follow: Take = .{
        .skeleton = skeleton,
        .frame_count = 12,
        .frame_seconds = 1.0 / 60.0,
        .local_positions = &follow_positions,
        .local_rotations = &follow_rotations,
    };
    // The yaw of a tilt then a turn about the vertical: that turn, exactly.
    const yaw_of_follow: Quat = yawBetween(quat_identity, follow_root);
    inline for (0..4) |component| {
        try expectApproxEqAbs(follow_yaw[component], yaw_of_follow[component], 1.0e-6);
    }
    var carried: Take = try carryIntoTake(gpa, lead, follow, 1, 10, 4);
    defer carried.deinit(gpa);
    try expectEqual(@as(usize, 12), carried.frame_count);
    // The lead's frames as they were.
    for (0..6) |number| {
        try expectEqual(lead_positions[number], carried.local_positions[number]);
        try expectEqual(lead_rotations[number], carried.local_rotations[number]);
    }
    // The follow placed: its root at frame 1 turned onto the lead's heading and moved onto its place across the floor.
    const yaw: Quat = yawBetween(follow_root, lead_root);
    const placed_start: Vec = rotate(yaw, follow_positions[3]);
    const across: Vec = vec(1 - placed_start[0], 0, 2 - placed_start[2]);
    // Past the fade - from four frames after frame 1 - the follow placed, exactly.
    for (4..11) |since_start| {
        const frame: usize = 1 + since_start;
        const root_place: Vec = rotate(yaw, follow_positions[3 * frame]) + across;
        const root_turn: Quat = qmul(yaw, follow_rotations[3 * frame]);
        const carried_place: Vec = carried.local_positions[carried.at(since_start + 1, 0)];
        const carried_turn: Quat = carried.local_rotations[carried.at(since_start + 1, 0)];
        inline for (0..3) |axis| {
            try expectApproxEqAbs(root_place[axis], carried_place[axis], 1.0e-5);
        }
        try expectApproxEqAbs(@as(f32, 1), @abs(dot4(root_turn, carried_turn)), 1.0e-5);
        const head_turn: Quat = carried.local_rotations[carried.at(since_start + 1, 2)];
        try expectApproxEqAbs(@as(f32, 1), @abs(dot4(follow_rotations[3 * frame + 2], head_turn)), 1.0e-5);
    }
    // Halfway through the fade, two frames after frame 1, half the lead's height carried: the place across the floor
    // is the lead's, the height between.
    const halfway_place: Vec = carried.local_positions[carried.at(3, 0)];
    const halfway_follow: Vec = rotate(yaw, follow_positions[9]) + across;
    try expectApproxEqAbs(halfway_follow[1] + 0.5 * (0.1 - 0.2), halfway_place[1], 1.0e-5);
    // The first frame after the join: one frame of the follow's motion from the lead's last pose - its spine still
    // nearly the lead's.
    const first_spine: Quat = carried.local_rotations[carried.at(2, 1)];
    try expect(@abs(dot4(first_spine, lead_spine)) > 0.995);
}

test "savitzkyGolay: scipy's five weights for a cubic, and cubics reproduced to the last sample" {
    const gpa: Allocator = testing_allocator;
    // scipy.signal.savgol_coeffs(5, 3): -3, 12, 17, 12, -3, over 35 - the middle row of the fitted value's weights.
    var weights: [25]f64 = undefined;
    fittedValueWeights(5, 3, &weights);
    const expected = [5]f64{ -3.0 / 35.0, 12.0 / 35.0, 17.0 / 35.0, 12.0 / 35.0, -3.0 / 35.0 };
    for (expected, weights[2 * 5 ..][0..5]) |expected_weight, weight| {
        try expectApproxEqAbs(expected_weight, weight, 1.0e-12);
    }
    // A cubic over 200 samples, through the two windows the simulation bone uses: unchanged everywhere, the fitted
    // edges included.
    const sample_count: usize = 200;
    var cubic: [sample_count]f32 = undefined;
    for (&cubic, 0..) |*value, sample| {
        const t: f32 = @floatFromInt(sample);
        value.* = 0.5 - 0.2 * t + 0.03 * t * t - 0.0001 * t * t * t;
    }
    var largest_size: f32 = 0;
    for (cubic) |value| {
        largest_size = @max(largest_size, @abs(value));
    }
    const windows = [2]u32{ 31, 61 };
    for (windows) |window| {
        var filtered: [sample_count]f32 = undefined;
        try savitzkyGolay(gpa, .{ .window = window }, &cubic, &filtered);
        for (cubic, filtered) |value, smoothed_value| {
            try expectApproxEqAbs(value, smoothed_value, 1.0e-5 * largest_size);
        }
    }
}

/// SCIPY's OWN OUTPUTS, for `test "the two filters are scipy's..."`: `scipy.signal.savgol_filter(x, window, 3,
/// mode='interp')` for windows 31 and 61, and `scipy.ndimage.median_filter(pattern, size=6, mode='nearest')`, printed
/// by scipy 1.18.1 on the series the test builds. Window 31's series reaches its fitted end at sample 65; window 61's
/// at 50: both fitted edges, and the convolution between them.
const scipy_smoothed_31 = [80]f32{
    -0.278441434,   -0.206373389,   -0.145443685,   -0.0948567264,  -0.0538169174,  -0.0215286622,
    0.00280363501,  0.01997557,     0.0307827386,   0.0360207366,   0.0364851597,   0.0329716039,
    0.0262756649,   0.0171929384,   0.00651902035,  -0.00495049352, -0.00862093782, -0.0168418929,
    0.0225658302,   0.00827752756,  -0.00752761193, 0.0273295997,   0.0115244598,   -0.00276384292,
    0.0366438791,   0.0284229234,   0.0658081968,   0.0474749945,   0.0256025058,   0.0523699216,
    0.0264525348,   2.95353922e-05, 0.0252801143,   0.000879564581, -0.020992924,   0.0118418394,
    -0.00194085154, 0.030893912,    0.0090214246,   -0.0153791248,  0.00987145429,  -0.0165515435,
    -0.0424689297,  -0.0157015136,  -0.0375740016,  -0.0559072034,  -0.0185219296,  -0.0267428851,
    0.0126648371,   -0.00162346588, -0.0174286057,  0.0174286057,   0.00162346588,  -0.0126648371,
    0.0267428851,   0.0185219296,   0.0559072034,   0.0375740016,   0.0157015136,   0.0424689297,
    0.0165515435,   -0.00987145429, 0.0153791248,   -0.0090214246,  -0.030893912,   -0.0390895865,
    -0.0459037498,  -0.0509787556,  -0.0539569576,  -0.0544807095,  -0.0521923648,  -0.0467342774,
    -0.0377488009,  -0.0248782889,  -0.00776509524, 0.0139484265,   0.0406199227,   0.0726070396,
    0.110267424,    0.153958721,
};
const scipy_smoothed_61 = [80]f32{
    -0.188892879,   -0.16198046,   -0.137104203,   -0.114196178,   -0.0931884527,  -0.0740130963,
    -0.0566021773,  -0.0408877646, -0.0268019269,  -0.0142767329,  -0.00324425146, 0.00636344882,
    0.0146142991,   0.0215762308,  0.027317175,    0.0319050631,   0.0354078262,   0.0378933958,
    0.0394297029,   0.040084679,   0.0399262552,   0.0390223628,   0.0374409331,   0.0352498974,
    0.0325171868,   0.0293107328,  0.0256984665,   0.0217483191,   0.0175282221,   0.0131061065,
    0.00854990375,  0.0029842894,  -0.00377213195, 0.0138300649,   0.00548590091,  -0.00325519861,
    0.0131561908,   0.00441509122, -0.00392907258, 0.0136731238,   0.00691670247,  0.0239896517,
    0.0145869924,   0.00425815003, 0.01855255,     0.00716521237,  -0.00435443665, 0.00954302757,
    -0.00144737444, -0.0117762165, -0.012669087,   -0.0134280663,  -0.0140460263,  -0.0145158392,
    -0.0148303769,  -0.0149825115, -0.0149651151,  -0.0147710598,  -0.0143932175,  -0.0138244603,
    -0.0130576603,  -0.0120856895, -0.01090142,    -0.00949772377, -0.00786747293, -0.00600353951,
    -0.00389879555, -0.0015461131, 0.00106163578,  0.00393157904,  0.00707084465,  0.0104865605,
    0.0141858547,   0.018175855,   0.0224636894,   0.027056486,    0.0319613726,   0.0371854771,
    0.0427359277,   0.0486198521,
};
const scipy_voted = [40]f32{
    1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1,
    1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0,
};

test "the two filters are scipy's - its Savitzky-Golay with fitted edges, its median with repeated ends" {
    const gpa: Allocator = testing_allocator;
    // x_i = ((37 i) mod 101) / 101 - 0.5, each rounded to f32 as scipy was given it.
    var series: [80]f32 = undefined;
    for (&series, 0..) |*value, sample| {
        const residue: f64 = @floatFromInt((37 * sample) % 101);
        const exact: f64 = residue / 101.0 - 0.5;
        value.* = @floatCast(exact);
    }
    var smoothed: [80]f32 = undefined;
    try savitzkyGolay(gpa, .{ .window = 31 }, &series, &smoothed);
    for (scipy_smoothed_31, smoothed) |expected_value, value| {
        try expectApproxEqAbs(expected_value, value, 1.0e-6);
    }
    try savitzkyGolay(gpa, .{ .window = 61 }, &series, &smoothed);
    for (scipy_smoothed_61, smoothed) |expected_value, value| {
        try expectApproxEqAbs(expected_value, value, 1.0e-6);
    }
    // The pattern 1 where (13 i) mod 7 is under 3.
    var pattern: [40]f32 = undefined;
    for (&pattern, 0..) |*value, sample| {
        const residue: usize = (13 * sample) % 7;
        value.* = if (residue < 3) 1 else 0;
    }
    var voted: [40]f32 = undefined;
    medianFilterNearest(6, &pattern, &voted);
    for (scipy_voted, voted) |expected_value, value| {
        try expectEqual(expected_value, value);
    }
}

test "medianFilterNearest: six frames voted - three of the window's six over [i - 3, i + 2], the ends repeated" {
    const raw = [10]f32{ 1, 0, 0, 1, 1, 0, 0, 0, 1, 1 };
    var voted: [10]f32 = undefined;
    medianFilterNearest(6, &raw, &voted);
    // Window of each output, the ends repeated, and its count of ones (three or more: 1):
    //   0: 1 1 1 1 0 0 -> 4     1: 1 1 1 0 0 1 -> 4     2: 1 1 0 0 1 1 -> 4     3: 1 0 0 1 1 0 -> 3
    //   4: 0 0 1 1 0 0 -> 2     5: 0 1 1 0 0 0 -> 2     6: 1 1 0 0 0 1 -> 3     7: 1 0 0 0 1 1 -> 3
    //   8: 0 0 0 1 1 1 -> 3     9: 0 0 1 1 1 1 -> 4
    const expected = [10]f32{ 1, 1, 1, 1, 0, 0, 1, 1, 1, 1 };
    for (expected, voted) |expected_value, value| {
        try expectEqual(expected_value, value);
    }
}

test "readTake: the walk's 35 joints and 1,200 frames, and the Euler channels composed in the file's order" {
    const gpa: Allocator = testing_allocator;
    const source: []const u8 = test_walk.bytes();
    var take: Take = try readTake(gpa, source, .{});
    defer take.deinit(gpa);
    try expectEqual(@as(usize, 35), take.skeleton.jointCount());
    try expectEqual(@as(usize, 1200), take.frame_count);
    try expectApproxEqAbs(@as(f32, 1.0 / 60.0), take.frame_seconds, 1.0e-6);
    try expectEqualStrings("Hips", take.skeleton.names[0]);
    try expectEqual(@as(i32, -1), take.skeleton.parents[0]);
    try expect(take.skeleton.jointNamed("LeftToeBase") != null);
    // The hips' first rotation against zimrmath's XYZ Euler order, which composes q_z q_y q_x - the file lists Z, Y,
    // X - from the file's own first row: its channels 3, 4 and 5, after the three positions. Up to sign: the
    // reading may have made it continuous with nothing before it - the first frame is never negated.
    var data: codecs.bvh.Data = try codecs.bvh.parse(gpa, source, null);
    defer data.deinit();
    const row: []const f32 = data.frame(0);
    const hips_channels: []const codecs.bvh.Channel = data.joints[0].channels;
    try expectEqual(codecs.bvh.Channel.z_rotation, hips_channels[3]);
    try expectEqual(codecs.bvh.Channel.y_rotation, hips_channels[4]);
    try expectEqual(codecs.bvh.Channel.x_rotation, hips_channels[5]);
    const angles: Vec = vec(radFromDeg(row[5]), radFromDeg(row[4]), radFromDeg(row[3]));
    const by_zimrmath: Quat = quatFromEulerXYZ(angles);
    const read_rotation: Quat = take.local_rotations[take.at(0, 0)];
    try expectApproxEqAbs(@as(f32, 1), @abs(dot4(by_zimrmath, read_rotation)), 1.0e-6);
    // Positions in metres: Geno's hips stand about 0.9 m up.
    const hips_height: f32 = take.local_positions[take.at(0, 0)][1];
    try expect(hips_height > 0.7 and hips_height < 1.1);
}

test "prepareTake: the simulation bone on the floor, turned about the vertical, and the take's own pose rebuilt" {
    const gpa: Allocator = testing_allocator;
    const source: []const u8 = test_walk.bytes();
    var take: Take = try readTake(gpa, source, .{});
    defer take.deinit(gpa);
    var prepared: PreparedTake = try prepareTake(gpa, take, .{});
    defer prepared.deinit(gpa);
    const joint_count: usize = take.skeleton.jointCount();
    const bone_count: usize = prepared.skeleton.jointCount();
    try expectEqual(joint_count + 1, bone_count);
    try expectEqualStrings(simulation_bone_name, prepared.skeleton.names[0]);
    try expectEqual(@as(i32, 0), prepared.skeleton.parents[1]);
    // Every frame's simulation bone on the floor, its rotation a turn about the vertical alone, unit.
    for (0..prepared.frame_count) |frame| {
        const position: Vec = prepared.local_positions[prepared.at(frame, 0)];
        const rotation: Quat = prepared.local_rotations[prepared.at(frame, 0)];
        try expectEqual(@as(f32, 0), position[1]);
        try expectEqual(@as(f32, 0), rotation[0]);
        try expectEqual(@as(f32, 0), rotation[2]);
        try expectApproxEqAbs(@as(f32, 1), @sqrt(dot4(rotation, rotation)), 1.0e-6);
    }
    // The take's pose rebuilt: forward kinematics of the prepared locals - the simulation bone, the hips local to it -
    // puts every one of the 35 joints where the take's own forward kinematics does, within a tenth of a millimetre,
    // over the first 200 frames.
    const take_positions: []Vec = try gpa.alloc(Vec, joint_count);
    defer gpa.free(take_positions);
    const take_rotations: []Quat = try gpa.alloc(Quat, joint_count);
    defer gpa.free(take_rotations);
    const prepared_positions: []Vec = try gpa.alloc(Vec, bone_count);
    defer gpa.free(prepared_positions);
    const prepared_rotations: []Quat = try gpa.alloc(Quat, bone_count);
    defer gpa.free(prepared_rotations);
    var largest_gap: f32 = 0;
    for (0..200) |frame| {
        forwardKinematics(
            take.skeleton.parents,
            take.local_positions[take.at(frame, 0)..][0..joint_count],
            take.local_rotations[take.at(frame, 0)..][0..joint_count],
            take_positions,
            take_rotations,
        );
        forwardKinematics(
            prepared.skeleton.parents,
            prepared.local_positions[prepared.at(frame, 0)..][0..bone_count],
            prepared.local_rotations[prepared.at(frame, 0)..][0..bone_count],
            prepared_positions,
            prepared_rotations,
        );
        for (0..joint_count) |joint| {
            const gap: f32 = length3(prepared_positions[joint + 1] - take_positions[joint]);
            largest_gap = @max(largest_gap, gap);
        }
    }
    try expect(largest_gap < 1.0e-4);
    // A walk: each toe on the floor for a good share of it, and down again and again - a step at least every two
    // seconds over the twenty.
    for (0..2) |side| {
        var frames_down: usize = 0;
        var touchdowns: usize = 0;
        for (0..prepared.frame_count) |frame| {
            const down: bool = prepared.contacts[2 * frame + side] == 1;
            frames_down += @intFromBool(down);
            const was_down: bool = frame > 0 and prepared.contacts[2 * (frame - 1) + side] == 1;
            touchdowns += @intFromBool(down and !was_down);
        }
        const share_down: f32 = _f32(frames_down) / _f32(prepared.frame_count);
        try expect(share_down > 0.2 and share_down < 0.9);
        try expect(touchdowns >= 10);
    }
}

test "mirrorTake: twice is the take, and the mirrored left toe moves as the right toe did, in the mirror" {
    const gpa: Allocator = testing_allocator;
    const source: []const u8 = test_walk.bytes();
    var take: Take = try readTake(gpa, source, .{});
    defer take.deinit(gpa);
    var mirrored: Take = try mirrorTake(gpa, take);
    defer mirrored.deinit(gpa);
    var mirrored_twice: Take = try mirrorTake(gpa, mirrored);
    defer mirrored_twice.deinit(gpa);
    // Twice is the take, to float noise: positions to a few hundredths of a millimetre - the hand is twelve joints of
    // f32 products from the root, metres from the origin - and rotations up to sign.
    for (take.local_positions, mirrored_twice.local_positions) |position, again| {
        try expect(length3(position - again) < 3.0e-5);
    }
    for (take.local_rotations, mirrored_twice.local_rotations) |rotation, again| {
        try expectApproxEqAbs(@as(f32, 1), @abs(dot4(rotation, again)), 1.0e-5);
    }
    // The mirrored left toe, frame by frame, where the right toe was with its x negated: the same height, the other
    // side.
    const joint_count: usize = take.skeleton.jointCount();
    const left_toe: usize = take.skeleton.jointNamed("LeftToeBase").?;
    const right_toe: usize = take.skeleton.jointNamed("RightToeBase").?;
    const positions: []Vec = try gpa.alloc(Vec, joint_count);
    defer gpa.free(positions);
    const rotations: []Quat = try gpa.alloc(Quat, joint_count);
    defer gpa.free(rotations);
    const mirrored_positions: []Vec = try gpa.alloc(Vec, joint_count);
    defer gpa.free(mirrored_positions);
    const mirrored_rotations: []Quat = try gpa.alloc(Quat, joint_count);
    defer gpa.free(mirrored_rotations);
    for (0..take.frame_count) |frame| {
        const first: usize = take.at(frame, 0);
        forwardKinematics(
            take.skeleton.parents,
            take.local_positions[first..][0..joint_count],
            take.local_rotations[first..][0..joint_count],
            positions,
            rotations,
        );
        forwardKinematics(
            mirrored.skeleton.parents,
            mirrored.local_positions[first..][0..joint_count],
            mirrored.local_rotations[first..][0..joint_count],
            mirrored_positions,
            mirrored_rotations,
        );
        const right_toe_in_the_mirror: Vec = reflectedPosition(positions[right_toe]);
        try expect(length3(mirrored_positions[left_toe] - right_toe_in_the_mirror) < 1.0e-4);
    }
}

test "velocities: a straight line and a steady turn, exact inside the take and at both of its ends" {
    // One bone over twelve frames at 60 a second: moving at (1.5, 0, -0.5) m/s while turning about y at 2 rad/s.
    const frame_count: usize = 12;
    const frames_per_second: f32 = 60;
    var positions: [frame_count]Vec = undefined;
    var rotations: [frame_count]Quat = undefined;
    const velocity: Vec = vec(1.5, 0, -0.5);
    const turn_rate: f32 = 2;
    for (&positions, &rotations, 0..) |*position, *rotation, frame| {
        const seconds: f32 = _f32(frame) / frames_per_second;
        position.* = vec(0.2, 0.9, 0.1) + velocity * splat(seconds);
        rotation.* = quatFromAxisAngle(vec(0, 1, 0), turn_rate * seconds);
    }
    var velocities: [frame_count]Vec = undefined;
    var angular_velocities: [frame_count]Vec = undefined;
    velocitiesOverFrames(frame_count, 1, frames_per_second, &positions, &velocities);
    angularVelocitiesOverFrames(frame_count, 1, frames_per_second, &rotations, &angular_velocities);
    for (velocities, angular_velocities) |measured_velocity, measured_turn| {
        try expect(length3(measured_velocity - velocity) < 1.0e-3);
        try expect(length3(measured_turn - vec(0, turn_rate, 0)) < 1.0e-3);
    }
}

/// The walk read and prepared, for the pose vector's tests: the take, its prepared form, freed by `deinit`.
const PreparedWalk = struct {
    take: Take,
    prepared: PreparedTake,

    fn init(gpa: Allocator) !PreparedWalk {
        const source: []const u8 = test_walk.bytes();
        var take: Take = try readTake(gpa, source, .{});
        errdefer take.deinit(gpa);
        const prepared: PreparedTake = try prepareTake(gpa, take, .{});
        const walk: PreparedWalk = .{ .take = take, .prepared = prepared };
        return walk;
    }

    fn deinit(walk: *PreparedWalk, gpa: Allocator) void {
        walk.prepared.deinit(gpa);
        walk.take.deinit(gpa);
    }
};

test "the pose vector: Geno's 35 joints and the simulation bone are 329 numbers, in the reference's order" {
    const gpa: Allocator = testing_allocator;
    var walk: PreparedWalk = try .init(gpa);
    defer walk.deinit(gpa);
    const layout: PoseLayout = .ofSkeleton(walk.prepared.skeleton);
    try expectEqual(@as(usize, 36), layout.bone_count);
    try expectEqual(@as(usize, 329), layout.width());
    // The reference's order: [root velocity 3 | root angular velocity 3 | hips 3 | 35 two axes | hips velocity 3 |
    // 35 angular velocities | 2 contacts] (train.py:590-598).
    try expectEqual(@as(usize, 0), layout.rangeOf(.root_velocity).first);
    try expectEqual(@as(usize, 6), layout.rangeOf(.hips_position).first);
    try expectEqual(@as(usize, 9), layout.rangeOf(.rotations).first);
    try expectEqual(@as(usize, 210), layout.rangeOf(.rotations).count);
    try expectEqual(@as(usize, 219), layout.rangeOf(.hips_velocity).first);
    try expectEqual(@as(usize, 222), layout.rangeOf(.angular_velocities).first);
    try expectEqual(@as(usize, 327), layout.rangeOf(.contacts).first);
    // A frame's vector: the hips' two axes are their local rotation's x and y axes, its contacts the prepared ones.
    const pose: []f32 = try gpa.alloc(f32, layout.width());
    defer gpa.free(pose);
    const frame: usize = 300;
    writePoseVector(walk.prepared, frame, pose);
    const hips_rotation: Quat = walk.prepared.local_rotations[walk.prepared.at(frame, 1)];
    const hips_axes: [6]f32 = twoAxis(hips_rotation);
    for (hips_axes, pose[9..15]) |expected_value, value| {
        try expectEqual(expected_value, value);
    }
    try expectEqual(walk.prepared.contacts[2 * frame], pose[327]);
    try expectEqual(walk.prepared.contacts[2 * frame + 1], pose[328]);
}

test "PoseStatistics: every normalised number centred, its deviation its spread - zero if still - inside its clip" {
    const gpa: Allocator = testing_allocator;
    var walk: PreparedWalk = try .init(gpa);
    defer walk.deinit(gpa);
    var mirrored_take: Take = try mirrorTake(gpa, walk.take);
    defer mirrored_take.deinit(gpa);
    var mirrored: PreparedTake = try prepareTake(gpa, mirrored_take, .{});
    defer mirrored.deinit(gpa);
    const ranges = [2]TakeRange{
        .{ .prepared = &walk.prepared, .first = 120, .count = 660 },
        .{ .prepared = &mirrored, .first = 120, .count = 660 },
    };
    var statistics: PoseStatistics = try .ofRanges(gpa, &ranges);
    defer statistics.deinit(gpa);
    const width: usize = statistics.layout.width();
    var examples: FlowExamples = try .ofRanges(gpa, statistics, &ranges);
    defer examples.deinit(gpa);
    try expectEqual(@as(usize, 1320), examples.frame_count);
    // Each normalised number over the 1,320 frames: mean 0, its standard deviation its spread - 0 for a number that
    // never moves, or the float rounding of the arithmetic that made it (1e-15 for an end joint's rotation, as two
    // axes) - and every frame inside the clip. A kind's spreads average 1: its scale is its numbers' mean deviation.
    var still_numbers: usize = 0;
    const rounding_spread: f64 = 1.0e-9;
    for (0..width) |number| {
        var sum: f64 = 0;
        var square_sum: f64 = 0;
        for (0..examples.frame_count) |row| {
            const value: f32 = examples.rowOf(row)[number];
            sum += value;
            square_sum += value * value;
            try expect(value >= statistics.lowest[number] and value <= statistics.highest[number]);
        }
        const mean: f64 = sum / _f64(examples.frame_count);
        const deviation: f64 = @sqrt(@max(square_sum / _f64(examples.frame_count) - mean * mean, 0));
        try expectApproxEqAbs(@as(f64, 0), mean, 1.0e-3);
        const spread: f64 = statistics.spreads[number];
        try expectApproxEqAbs(spread, deviation, 1.0e-3 * (1 + spread));
        const is_still: bool = spread < rounding_spread;
        still_numbers += @intFromBool(is_still);
        // A still number's clip as narrow as its spread: rounding about 0.
        if (is_still) {
            try expect(@abs(statistics.lowest[number]) < rounding_spread);
            try expect(@abs(statistics.highest[number]) < rounding_spread);
        }
    }
    for (std.enums.values(PoseKind)) |kind| {
        const kind_range: PoseRange = statistics.layout.rangeOf(kind);
        // The limbs' numbers are not in this layout.
        const has_the_kind: bool = kind_range.count > 0;
        if (!has_the_kind) {
            continue;
        }
        var spread_sum: f64 = 0;
        for (statistics.spreads[kind_range.first..][0..kind_range.count]) |spread| {
            spread_sum += spread;
        }
        try expectApproxEqAbs(@as(f64, 1), spread_sum / _f64(kind_range.count), 1.0e-4);
    }
    // A pose round-trips through the normalisation to float noise.
    const pose: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(pose);
    const normalised: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(normalised);
    const back: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(back);
    writePoseVector(walk.prepared, 400, pose);
    statistics.normalise(pose, normalised);
    statistics.denormalise(normalised, back);
    for (pose, back) |number, again| {
        try expectApproxEqAbs(number, again, 1.0e-4 * (1 + @abs(number)));
    }
    // The still numbers, exactly: the simulation bone's vertical velocity and its turn about the two horizontal axes -
    // it moves on the floor and turns about the vertical alone - and the nine of each of Geno's eleven end joints (the
    // HeadEnd, the two ForeArmEnds, ArmEnds, ToeBaseEnds, LegEnds and UpLegEnds), its rotation's six and its angular
    // velocity's three: a capture never turns a joint with no child. Their clip is rounding about 0, so a generated
    // frame holds them where the data does.
    const root_still_numbers: usize = 3;
    const end_joints: usize = 11;
    try expectEqual(root_still_numbers + 9 * end_joints, still_numbers);
}

test "writePoseWeights: the reference's weights on Geno's pose - each joint's numbers its bone's weight x 35" {
    // Geno's prepared skeleton: the hips' six rotation numbers and three angular velocity numbers 0.2709 x 35 (9.48),
    // the HeadEnd's 0.00063 x 35 (0.022), the root's, the hips' place and velocity and the contacts 1; the joints'
    // weights averaging the table's sum, 0.974 - the fingers' share missing. A skeleton with a bone the table does not
    // name is refused.
    const gpa: Allocator = testing_allocator;
    var walk: PreparedWalk = try .init(gpa);
    defer walk.deinit(gpa);
    const layout: PoseLayout = .ofSkeleton(walk.prepared.skeleton);
    const weights: []f32 = try gpa.alloc(f32, layout.width());
    defer gpa.free(weights);
    const names: []const []const u8 = walk.prepared.skeleton.names;
    try writePoseWeights(layout, names, weights);
    const bones_after_the_root: f32 = _f32(layout.bone_count - 1);
    const rotations: PoseRange = layout.rangeOf(.rotations);
    const angular_velocities: PoseRange = layout.rangeOf(.angular_velocities);
    try expectEqualStrings("Hips", names[1]);
    const hips_weight: f32 = 0.27088639 * bones_after_the_root;
    for (weights[rotations.first..][0..6]) |weight| {
        try expectEqual(hips_weight, weight);
    }
    for (weights[angular_velocities.first..][0..3]) |weight| {
        try expectEqual(hips_weight, weight);
    }
    var head_end: usize = 0;
    for (names[1..], 0..) |name, joint| {
        if (eql(u8, name, "HeadEnd")) {
            head_end = joint;
            break;
        }
    } else {
        return error.NoHeadEnd;
    }
    try expectEqual(0.00063045 * bones_after_the_root, weights[rotations.first + 6 * head_end]);
    for ([_]PoseKind{ .root_velocity, .root_angular_velocity, .hips_position, .hips_velocity, .contacts }) |kind| {
        const range: PoseRange = layout.rangeOf(kind);
        for (weights[range.first..][0..range.count]) |weight| {
            try expectEqual(@as(f32, 1), weight);
        }
    }
    var rotation_weights: f64 = 0;
    for (weights[rotations.first..][0..rotations.count]) |weight| {
        rotation_weights += weight;
    }
    try expectApproxEqAbs(0.974, rotation_weights / _f32(rotations.count), 0.001);
    // A bone the table does not name.
    const renamed: [][]const u8 = try gpa.dupe([]const u8, names);
    defer gpa.free(renamed);
    renamed[5] = "Tail";
    try expectError(error.BoneWithoutWeight, writePoseWeights(layout, renamed, weights));
}

test "decodePoseVector: the walk's own vectors rebuild the walk - every rotation, the hips, the path within 5 cm" {
    const gpa: Allocator = testing_allocator;
    var walk: PreparedWalk = try .init(gpa);
    defer walk.deinit(gpa);
    const prepared: PreparedTake = walk.prepared;
    const range = [1]TakeRange{.{ .prepared = &walk.prepared, .first = 0, .count = prepared.frame_count }};
    var statistics: PoseStatistics = try .ofRanges(gpa, &range);
    defer statistics.deinit(gpa);
    const layout: PoseLayout = statistics.layout;
    const width: usize = layout.width();
    const pose: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(pose);
    const normalised: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(normalised);
    const denormalised: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(denormalised);
    var before: PoseFrame = try .init(gpa, layout.bone_count);
    defer before.deinit(gpa);
    var decoded: PoseFrame = try .init(gpa, layout.bone_count);
    defer decoded.deinit(gpa);
    // From the walk's own simulation bone at its first frame, ten seconds of its vectors - normalised and back, as a
    // generated frame would be - decoded one after the other, each root carried on from the one before.
    before.local_positions[0] = prepared.local_positions[prepared.at(0, 0)];
    before.local_rotations[0] = prepared.local_rotations[prepared.at(0, 0)];
    var largest_path_gap: f32 = 0;
    var largest_rotation_gap: f32 = 0;
    var largest_hips_gap: f32 = 0;
    const ten_seconds: usize = 600;
    for (1..ten_seconds) |frame| {
        writePoseVector(prepared, frame, pose);
        statistics.normalise(pose, normalised);
        statistics.denormalise(normalised, denormalised);
        decodePoseVector(statistics, denormalised, before, &decoded);
        const root_position: Vec = prepared.local_positions[prepared.at(frame, 0)];
        largest_path_gap = @max(largest_path_gap, length3(decoded.local_positions[0] - root_position));
        for (1..layout.bone_count) |bone| {
            const rotation: Quat = prepared.local_rotations[prepared.at(frame, bone)];
            const alignment: f32 = @abs(dot4(rotation, decoded.local_rotations[bone]));
            largest_rotation_gap = @max(largest_rotation_gap, 1 - alignment);
        }
        const hips_position: Vec = prepared.local_positions[prepared.at(frame, 1)];
        largest_hips_gap = @max(largest_hips_gap, length3(decoded.local_positions[1] - hips_position));
        before.copyFrom(decoded);
    }
    // Every rotation from its two axes, to float noise; the hips likewise; and the root, integrated from its own local
    // velocities for ten seconds, within 5 cm of the simulation bone's path (the annex's F3; seen to fail with the
    // velocities left in the world's frame).
    try expect(largest_rotation_gap < 1.0e-5);
    try expect(largest_hips_gap < 1.0e-5);
    try expect(largest_path_gap < 0.05);
}

test "captureOfMotion: a motion written as a capture reads back as the take it came from" {
    const gpa: Allocator = testing_allocator;
    var walk: PreparedWalk = try .init(gpa);
    defer walk.deinit(gpa);
    const prepared: PreparedTake = walk.prepared;
    const take: Take = walk.take;
    // The walk's first two seconds, as a motion: the prepared skeleton's local transforms, frame by frame.
    const frame_count: usize = 120;
    const range: TakeRange = .{ .prepared = &walk.prepared, .first = 0, .count = frame_count };
    var motion: Motion = try .ofRange(gpa, range);
    defer motion.deinit(gpa);
    try expectEqual(prepared.frame_seconds, motion.frame_seconds);
    // Written, encoded as BVH text, and read back as a take.
    var capture: codecs.bvh.Data = try captureOfMotion(gpa, take.skeleton, motion);
    defer capture.deinit();
    const text: []u8 = try codecs.bvh.encode(gpa, capture);
    defer gpa.free(text);
    var read_back: Take = try readTake(gpa, text, .{});
    defer read_back.deinit(gpa);
    try expectEqual(take.skeleton.jointCount(), read_back.skeleton.jointCount());
    try expectEqual(frame_count, read_back.frame_count);
    for (take.skeleton.names, read_back.skeleton.names) |name, read_name| {
        try expectEqualStrings(name, read_name);
    }
    // Every joint's local transform where the take had it: positions to a hundredth of a millimetre, rotations up to
    // sign to float noise - the Euler angles' round trip through degrees and text.
    for (0..frame_count) |frame| {
        for (0..take.skeleton.jointCount()) |joint| {
            const original_at: usize = take.at(frame, joint);
            const read_at: usize = read_back.at(frame, joint);
            const position_gap: f32 = length3(take.local_positions[original_at] - read_back.local_positions[read_at]);
            try expect(position_gap < 1.0e-5);
            const alignment: f32 = @abs(dot4(take.local_rotations[original_at], read_back.local_rotations[read_at]));
            try expect(1 - alignment < 1.0e-6);
        }
    }
}

test "captureOfTake: a take written as a capture reads back as itself" {
    const gpa: Allocator = testing_allocator;
    var walk: PreparedWalk = try .init(gpa);
    defer walk.deinit(gpa);
    const take: Take = walk.take;
    // The whole walk, written, encoded as BVH text, and read back as a take.
    var capture: codecs.bvh.Data = try captureOfTake(gpa, take);
    defer capture.deinit();
    const text: []u8 = try codecs.bvh.encode(gpa, capture);
    defer gpa.free(text);
    var read_back: Take = try readTake(gpa, text, .{});
    defer read_back.deinit(gpa);
    try expectEqual(take.skeleton.jointCount(), read_back.skeleton.jointCount());
    try expectEqual(take.frame_count, read_back.frame_count);
    try expect(@abs(take.frame_seconds - read_back.frame_seconds) < 1.0e-6);
    for (take.skeleton.names, read_back.skeleton.names) |name, read_name| {
        try expectEqualStrings(name, read_name);
    }
    // Every joint's local transform where the take had it, to the round trip through degrees and text: positions to a
    // hundredth of a millimetre, rotations up to sign to float noise.
    for (0..take.frame_count) |frame| {
        for (0..take.skeleton.jointCount()) |joint| {
            const original_at: usize = take.at(frame, joint);
            const read_at: usize = read_back.at(frame, joint);
            const position_gap: f32 = length3(take.local_positions[original_at] - read_back.local_positions[read_at]);
            try expect(position_gap < 1.0e-5);
            const alignment: f32 = @abs(dot4(take.local_rotations[original_at], read_back.local_rotations[read_at]));
            try expect(1 - alignment < 1.0e-6);
        }
    }
}

test "resampleTake: the walk at half its rate is every other frame of it, and back again the frames between" {
    const gpa: Allocator = testing_allocator;
    var walk: PreparedWalk = try .init(gpa);
    defer walk.deinit(gpa);
    const take: Take = walk.take;
    const joint_count: usize = take.skeleton.jointCount();
    // At half the rate: every other frame, exactly.
    var half: Take = try resampleTake(gpa, take, 2 * take.frame_seconds);
    defer half.deinit(gpa);
    try expectEqual((take.frame_count - 1) / 2 + 1, half.frame_count);
    for (0..half.frame_count) |frame| {
        for (0..joint_count) |joint| {
            const original_at: usize = take.at(2 * frame, joint);
            const half_at: usize = half.at(frame, joint);
            try expectEqual(take.local_positions[original_at], half.local_positions[half_at]);
            try expectEqual(take.local_rotations[original_at], half.local_rotations[half_at]);
        }
    }
    // Back at the walk's rate: the frames between are blends of their neighbours, near the walk's own - the hips
    // within half a centimetre, every rotation within a few degrees.
    var back: Take = try resampleTake(gpa, half, take.frame_seconds);
    defer back.deinit(gpa);
    try expectEqual(2 * (half.frame_count - 1) + 1, back.frame_count);
    for (0..back.frame_count) |frame| {
        for (0..joint_count) |joint| {
            const original_at: usize = take.at(frame, joint);
            const back_at: usize = back.at(frame, joint);
            const position_gap: f32 = length3(take.local_positions[original_at] - back.local_positions[back_at]);
            try expect(position_gap < 0.005);
            const alignment: f32 = @abs(dot4(take.local_rotations[original_at], back.local_rotations[back_at]));
            try expect(1 - alignment < 1.0e-3);
        }
    }
}

/// Frames `first` to `first` + `count` of `take`, a take of their own (for `bestLag`'s test). Memory: with `gpa`
/// (`Take.deinit`).
fn takeOfFrames(gpa: Allocator, take: Take, first: usize, count: usize) !Take {
    const joint_count: usize = take.skeleton.jointCount();
    var skeleton: Skeleton = try copySkeleton(gpa, take.skeleton);
    errdefer skeleton.deinit(gpa);
    const first_at: usize = first * joint_count;
    const value_count: usize = count * joint_count;
    const local_positions: []Vec = try gpa.dupe(Vec, take.local_positions[first_at..][0..value_count]);
    errdefer gpa.free(local_positions);
    const local_rotations: []Quat = try gpa.dupe(Quat, take.local_rotations[first_at..][0..value_count]);
    const cut: Take = .{
        .skeleton = skeleton,
        .frame_count = count,
        .frame_seconds = take.frame_seconds,
        .local_positions = local_positions,
        .local_rotations = local_rotations,
    };
    return cut;
}

test "bestLag: a body three frames behind its reference found three frames late, and one on time found on time" {
    const gpa: Allocator = testing_allocator;
    var walk: PreparedWalk = try .init(gpa);
    defer walk.deinit(gpa);
    // The reference: two seconds of the walk from its frame 40, a take of its own; the follower the whole walk.
    const first: usize = 40;
    var cut: Take = try takeOfFrames(gpa, walk.take, first, 120);
    defer cut.deinit(gpa);
    var reference: PreparedTake = try prepareTake(gpa, cut, .{});
    defer reference.deinit(gpa);
    const whole = [1]TakeRange{.{ .prepared = &walk.prepared, .first = 0, .count = walk.prepared.frame_count }};
    var statistics: PoseStatistics = try .ofRanges(gpa, &whole);
    defer statistics.deinit(gpa);
    const weights: []f32 = try gpa.alloc(f32, statistics.layout.width());
    defer gpa.free(weights);
    try writePoseWeights(statistics.layout, walk.prepared.skeleton.names, weights);
    // Given at the walk's frame 37, the reference's frame f is the walk's 37 + f + 3: three frames late.
    const late: usize = try bestLag(gpa, statistics, weights, reference, walk.prepared, first - 3, 8);
    try expectEqual(@as(usize, 3), late);
    // Given at frame 40: on time.
    const on_time: usize = try bestLag(gpa, statistics, weights, reference, walk.prepared, first, 8);
    try expectEqual(@as(usize, 0), on_time);
}

test "FlowExamples: every pair a frame and the frame after it, inside one range" {
    const gpa: Allocator = testing_allocator;
    var walk: PreparedWalk = try .init(gpa);
    defer walk.deinit(gpa);
    const ranges = [2]TakeRange{
        .{ .prepared = &walk.prepared, .first = 0, .count = 100 },
        .{ .prepared = &walk.prepared, .first = 500, .count = 50 },
    };
    var statistics: PoseStatistics = try .ofRanges(gpa, &ranges);
    defer statistics.deinit(gpa);
    var examples: FlowExamples = try .ofRanges(gpa, statistics, &ranges);
    defer examples.deinit(gpa);
    try expectEqual(@as(usize, 150), examples.frame_count);
    try expectEqual(@as(usize, 99 + 49), examples.pairCount());
    for (examples.previous_rows, examples.next_rows) |previous_row, next_row| {
        try expectEqual(previous_row + 1, next_row);
        // The first range's last frame, row 99, is never followed by the second's first, row 100.
        try expect(next_row != 100);
    }
}

test "FlowExamples.leading: the first ranges' examples are a view of a table that holds more" {
    const gpa: Allocator = testing_allocator;
    var walk: PreparedWalk = try .init(gpa);
    defer walk.deinit(gpa);
    const ranges = [3]TakeRange{
        .{ .prepared = &walk.prepared, .first = 0, .count = 100 },
        .{ .prepared = &walk.prepared, .first = 500, .count = 50 },
        .{ .prepared = &walk.prepared, .first = 800, .count = 30 },
    };
    // The statistics of the first two ranges alone, as a table's of its first takes is.
    var statistics: PoseStatistics = try .ofRanges(gpa, ranges[0..2]);
    defer statistics.deinit(gpa);
    var whole: FlowExamples = try .ofRanges(gpa, statistics, &ranges);
    defer whole.deinit(gpa);
    var first_two: FlowExamples = try .ofRanges(gpa, statistics, ranges[0..2]);
    defer first_two.deinit(gpa);
    const view: FlowExamples = whole.leading(150);
    try expectEqual(first_two.frame_count, view.frame_count);
    try expectEqualSlices(f32, first_two.normalised, view.normalised);
    try expectEqualSlices(u32, first_two.previous_rows, view.previous_rows);
    try expectEqualSlices(u32, first_two.next_rows, view.next_rows);
    // The whole table and none of it are views too.
    try expectEqual(whole.pairCount(), whole.leading(180).pairCount());
    try expectEqual(@as(usize, 0), whole.leading(0).pairCount());
}

test "MotionMeasures: the walk's own, a motion standing still, and a planted toe sliding a centimetre a frame" {
    const gpa: Allocator = testing_allocator;
    var walk: PreparedWalk = try .init(gpa);
    defer walk.deinit(gpa);
    const skeleton: Skeleton = walk.prepared.skeleton;
    const toe_bones: [2]usize = try contactBones(skeleton, .{});
    try expectEqualStrings("LeftToeBase", skeleton.names[toe_bones[0]]);
    try expectEqualStrings("RightToeBase", skeleton.names[toe_bones[1]]);
    // The walk's first ten seconds: its toes planted a good share of the time and barely sliding then - a toe is
    // planted while it moves under 0.15 m/s, 0.25 cm a frame - its joints smooth, its hips at walking height.
    const range: TakeRange = .{ .prepared = &walk.prepared, .first = 0, .count = 600 };
    var motion: Motion = try .ofRange(gpa, range);
    defer motion.deinit(gpa);
    var walk_measures: MotionMeasures = .{};
    try walk_measures.addMotion(gpa, motion, skeleton.parents, toe_bones);
    // Measured: the toes planted 81% of their frames, slipping 0.023 cm a frame then; the jitter 0.060 cm a frame; the
    // hips between 0.785 and 0.829 m.
    const contact_share: f64 = walk_measures.contactShare();
    try expect(contact_share > 0.5 and contact_share < 0.95);
    try expect(walk_measures.footSlipCentimetres() < 0.1);
    const jitter: f64 = walk_measures.jitterCentimetres();
    try expect(jitter > 0.01 and jitter < 0.2);
    try expect(walk_measures.lowest_hips > 0.7 and walk_measures.highest_hips < 0.9);
    // By the toes' height, no flag read: the walk's steps weighed by how near the floor its toes stand - little
    // slides (the night's takes, all of them: 0.142 cm a toe-frame by the judge's same rule), and some of its
    // toe-frames planted, not all.
    try expect(walk_measures.heightSlipCentimetres() < 0.5);
    const planted_share: f64 = walk_measures.heightPlantedShare();
    try expect(planted_share > 0.1 and planted_share < 1);
    // Added twice, the same means.
    var doubled: MotionMeasures = walk_measures;
    doubled.addMeasures(walk_measures);
    try expectApproxEqAbs(walk_measures.footSlipCentimetres(), doubled.footSlipCentimetres(), 1.0e-9);
    try expectApproxEqAbs(walk_measures.heightSlipCentimetres(), doubled.heightSlipCentimetres(), 1.0e-9);
    try expectEqual(2 * walk_measures.contact_frames, doubled.contact_frames);
    // The first frame held: nothing slides, nothing shakes, the hips at one height.
    const bone_count: usize = motion.bone_count;
    for (1..motion.frame_count) |frame| {
        const frame_first: usize = motion.at(frame, 0);
        @memcpy(motion.local_positions[frame_first..][0..bone_count], motion.local_positions[0..bone_count]);
        @memcpy(motion.local_rotations[frame_first..][0..bone_count], motion.local_rotations[0..bone_count]);
        motion.contacts[frame] = .{ true, true };
    }
    var still_measures: MotionMeasures = .{};
    try still_measures.addMotion(gpa, motion, skeleton.parents, toe_bones);
    try expectEqual(@as(f64, 0), still_measures.footSlipCentimetres());
    try expectEqual(@as(f64, 0), still_measures.jitterCentimetres());
    try expectEqual(@as(f64, 1), still_measures.contactShare());
    try expectEqual(@as(f64, 0), still_measures.heightSlipCentimetres());
    try expectEqual(still_measures.lowest_hips, still_measures.highest_hips);
    // The held pose carried along x a centimetre a frame, both toes planted: a centimetre of slip a frame, and at a
    // steady pace no jitter.
    const root_start: Vec = motion.local_positions[0];
    for (0..motion.frame_count) |frame| {
        const carried: f32 = 0.01 * _f32(frame);
        motion.local_positions[motion.at(frame, 0)] = root_start + vec(carried, 0, 0);
    }
    var sliding_measures: MotionMeasures = .{};
    try sliding_measures.addMotion(gpa, motion, skeleton.parents, toe_bones);
    try expectApproxEqAbs(@as(f64, 1), sliding_measures.footSlipCentimetres(), 1.0e-3);
    try expect(sliding_measures.jitterCentimetres() < 1.0e-3);
    // By the toes' height: the lower toe stands on the held pose's floor - wholly planted, a centimetre a frame - and
    // the other as near as it stands, so between half a centimetre a toe-frame and one.
    const sliding_by_height: f64 = sliding_measures.heightSlipCentimetres();
    try expect(sliding_by_height > 0.5 - 1.0e-3 and sliding_by_height < 1 + 1.0e-3);
}

/// Geno's bind pose as a capture: the floor's heights for the feet (`FeetRig.ofSkeleton`) - its text.
const test_bind: assets.Asset = assets.geno_bind;

/// Frame `frame` of a prepared take as a pose to show: its bones' local transforms, its contacts on above one half.
fn poseOfPreparedFrame(prepared: PreparedTake, frame: usize, out_pose: *PoseFrame) void {
    const bone_count: usize = prepared.skeleton.jointCount();
    const first: usize = prepared.at(frame, 0);
    @memcpy(out_pose.local_positions, prepared.local_positions[first..][0..bone_count]);
    @memcpy(out_pose.local_rotations, prepared.local_rotations[first..][0..bone_count]);
    @memcpy(out_pose.local_velocities, prepared.local_velocities[first..][0..bone_count]);
    @memcpy(out_pose.local_angular_velocities, prepared.local_angular_velocities[first..][0..bone_count]);
    out_pose.contacts = .{ prepared.contacts[2 * frame] > 0.5, prepared.contacts[2 * frame + 1] > 0.5 };
}

test "reachHeel: a reachable heel target reached, an unreachable one approached along its line, a leg's length off" {
    const gpa: Allocator = testing_allocator;
    var walk: PreparedWalk = try .init(gpa);
    defer walk.deinit(gpa);
    const bind_source: []const u8 = test_bind.bytes();
    const rig: FeetRig = try .ofSkeleton(gpa, walk.prepared.skeleton, bind_source, .{});
    // Geno's floor for his toes and heels: a few centimetres up, the heel above the toe.
    try expect(rig.toe_height > 0 and rig.toe_height < 0.1);
    try expect(rig.heel_height > rig.toe_height and rig.heel_height < 0.2);
    var pose: PoseFrame = try .init(gpa, walk.prepared.skeleton.jointCount());
    defer pose.deinit(gpa);
    poseOfPreparedFrame(walk.prepared, 300, &pose);
    const positions: []Vec = pose.local_positions;
    const rotations: []Quat = pose.local_rotations;
    const root: Placed = .{ .position = positions[rig.root], .rotation = rotations[rig.root] };
    const pelvis: Placed = root.child(positions[rig.pelvis], rotations[rig.pelvis]);
    const leg: LegBones = rig.legs[0];
    const placed: PlacedLeg = .of(pelvis, leg, positions, rotations);
    const knee_side: Vec = rotate(placed.knee.rotation, vec(1, 0, 0));
    const reach_margin: f32 = rig.locking.reach_margin;
    // A heel target a few centimetres up, forward and in: reached, to a tenth of a millimetre.
    const near_target: Vec = placed.heel.position + vec(0.03, 0.05, -0.02);
    const near_turns: LegTurns = reachHeel(pelvis.rotation, placed, near_target, knee_side, reach_margin);
    rotations[leg.hip] = near_turns.hip;
    rotations[leg.knee] = near_turns.knee;
    const reached: PlacedLeg = .of(pelvis, leg, positions, rotations);
    try expect(length3(reached.heel.position - near_target) < 1.0e-4);
    // A target two metres below: the heel on its line from the hip, at the full leg's length less nothing to speak of.
    const thigh_length: f32 = length3(placed.knee.position - placed.hip.position);
    const shin_length: f32 = length3(placed.heel.position - placed.knee.position);
    const far_target: Vec = placed.hip.position - vec(0, 2, 0);
    const far_turns: LegTurns = reachHeel(pelvis.rotation, reached, far_target, knee_side, reach_margin);
    rotations[leg.hip] = far_turns.hip;
    rotations[leg.knee] = far_turns.knee;
    const stretched: PlacedLeg = .of(pelvis, leg, positions, rotations);
    const hip_to_heel: Vec = stretched.heel.position - stretched.hip.position;
    try expectApproxEqAbs(thigh_length + shin_length, length3(hip_to_heel), 1.0e-3);
    try expect(length3(normalize3(hip_to_heel) - vec(0, -1, 0)) < 1.0e-3);
}

test "ToeLock: a toe shaking on the floor held where it was planted, let go, followed again, a slide caught up" {
    const locking: FootLocking = .{};
    const toe_height: f32 = 0.02;
    const frame_seconds: f32 = 1.0 / 60.0;
    var lock: ToeLock = .{};
    // A second planted on the floor, shaking 3 mm along x: locked from the first frame, shown at its lock's point.
    const planted: Vec = vec(0.3, toe_height, -0.1);
    for (0..60) |frame| {
        const shake: f32 = if (frame % 2 == 0) 0.003 else -0.003;
        const target: Vec = lock.advance(planted + vec(shake, 0, 0), true, toe_height, locking, frame_seconds);
        try expect(lock.locked);
        try expect(length3(target - lock.contact) < 1.0e-6);
    }
    // Lifted and carried 1 cm a frame: let go at once, and followed again once the blend's 0.2 s are over.
    var lifted: Vec = planted;
    for (0..30) |frame| {
        lifted += vec(0.01, 0.002, 0);
        const target: Vec = lock.advance(lifted, false, toe_height, locking, frame_seconds);
        try expect(!lock.locked);
        const blend_frames: usize = 12;
        if (frame >= blend_frames) {
            try expect(length3(target - lifted) < 1.0e-5);
        }
    }
    // Planted again and sliding 2 mm a frame: let go each time the pose's toe gets a centimetre from where it is shown,
    // locked again where it has got to - never left more than a centimetre and a half behind.
    var sliding: Vec = vec(lifted[0], toe_height, lifted[2]);
    var locks_taken: usize = 0;
    for (0..120) |_| {
        sliding += vec(0.002, 0, 0);
        const was_locked: bool = lock.locked;
        const target: Vec = lock.advance(sliding, true, toe_height, locking, frame_seconds);
        locks_taken += @intFromBool(lock.locked and !was_locked);
        try expect(length3(target - sliding) < 0.015);
    }
    try expect(locks_taken > 5);
}

test "lockFeet: the walk shaking under its planted toes - each lock's toe within a centimetre, its slip cut" {
    // The walk's first ten seconds with its simulation bone shaken along x, 3 mm one way then the other, frame by
    // frame: every planted toe jitters. Shown through the feet's locks, a toe locked for two frames running stays
    // within a centimetre of its lock's point; the shown motion slips less than the shaken one; the pose itself is
    // never changed; and the toes keep their own turn - Geno's end joints do not turn. This walk's planted toes stand
    // 0.6 to 1.9 cm up where Geno's bind pose puts the floor at 2.3 cm, so its locks are often let go - the lock's
    // point is on that floor, and the release distance is measured in all three axes.
    const gpa: Allocator = testing_allocator;
    var walk: PreparedWalk = try .init(gpa);
    defer walk.deinit(gpa);
    const bind_source: []const u8 = test_bind.bytes();
    const skeleton: Skeleton = walk.prepared.skeleton;
    const rig: FeetRig = try .ofSkeleton(gpa, skeleton, bind_source, .{});
    const bone_count: usize = skeleton.jointCount();
    const frame_count: usize = 600;
    var shaken: Motion = try .init(gpa, bone_count, frame_count, walk.prepared.frame_seconds);
    defer shaken.deinit(gpa);
    var shown_motion: Motion = try .init(gpa, bone_count, frame_count, walk.prepared.frame_seconds);
    defer shown_motion.deinit(gpa);
    var pose: PoseFrame = try .init(gpa, bone_count);
    defer pose.deinit(gpa);
    var shown: PoseFrame = try .init(gpa, bone_count);
    defer shown.deinit(gpa);
    const global_positions: []Vec = try gpa.alloc(Vec, bone_count);
    defer gpa.free(global_positions);
    const global_rotations: []Quat = try gpa.alloc(Quat, bone_count);
    defer gpa.free(global_rotations);
    var locks: [2]ToeLock = .{ .{}, .{} };
    var was_locked: [2]bool = .{ false, false };
    var held_frames: usize = 0;
    for (0..frame_count) |frame| {
        poseOfPreparedFrame(walk.prepared, frame, &pose);
        const shake: f32 = if (frame % 2 == 0) 0.003 else -0.003;
        pose.local_positions[rig.root] += vec(shake, 0, 0);
        const pelvis_before: Vec = pose.local_positions[rig.pelvis];
        lockFeet(rig, &locks, pose, walk.prepared.frame_seconds, &shown);
        try expectEqual(pelvis_before, pose.local_positions[rig.pelvis]);
        shaken.storeFrame(frame, pose);
        shown_motion.storeFrame(frame, shown);
        const shown_positions: []const Vec = shown.local_positions;
        const shown_rotations: []const Quat = shown.local_rotations;
        forwardKinematics(skeleton.parents, shown_positions, shown_rotations, global_positions, global_rotations);
        for (locks, &was_locked, rig.legs) |lock, *locked_before, leg| {
            if (lock.locked and locked_before.*) {
                const toe: Vec = global_positions[leg.toe];
                const across: Vec = vec(toe[0] - lock.contact[0], 0, toe[2] - lock.contact[2]);
                try expect(length3(across) < 0.01);
                held_frames += 1;
            }
            locked_before.* = lock.locked;
            const toe_alignment: f32 = @abs(dot4(pose.local_rotations[leg.toe], shown.local_rotations[leg.toe]));
            try expect(1 - toe_alignment < 1.0e-5);
        }
    }
    // Measured: 28 toe-frames locked two frames running; the slip 0.60 cm a frame shaken, 0.42 shown.
    try expect(held_frames > 10);
    const toe_bones: [2]usize = try contactBones(skeleton, .{});
    var shaken_measures: MotionMeasures = .{};
    try shaken_measures.addMotion(gpa, shaken, skeleton.parents, toe_bones);
    var shown_measures: MotionMeasures = .{};
    try shown_measures.addMotion(gpa, shown_motion, skeleton.parents, toe_bones);
    try expect(shown_measures.footSlipCentimetres() < 0.8 * shaken_measures.footSlipCentimetres());
}

/// One frame of `take` through forward kinematics, into `out_positions` and `out_rotations`.
fn testFrameOfTake(
    take: Take,
    frame: usize,
    out_positions: []Vec,
    out_rotations: []Quat,
) void {
    const joint_count: usize = take.skeleton.jointCount();
    forwardKinematics(
        take.skeleton.parents,
        take.local_positions[take.at(frame, 0)..][0..joint_count],
        take.local_rotations[take.at(frame, 0)..][0..joint_count],
        out_positions,
        out_rotations,
    );
}

test "takeOfCapture: a capture read as z up is the same motion turned onto y up, every joint, every 37th frame" {
    const gpa: Allocator = testing_allocator;
    var data: codecs.bvh.Data = try codecs.bvh.parse(gpa, test_walk.bytes(), null);
    defer data.deinit();
    var as_y_up: Take = try takeOfCapture(gpa, data, .{}, .{}, null);
    defer as_y_up.deinit(gpa);
    var as_z_up: Take = try takeOfCapture(gpa, data, .{}, .{ .up_axis = .z }, null);
    defer as_z_up.deinit(gpa);
    const joint_count: usize = as_y_up.skeleton.jointCount();
    const buffers: []Vec = try gpa.alloc(Vec, 2 * joint_count);
    defer gpa.free(buffers);
    const rotation_buffers: []Quat = try gpa.alloc(Quat, 2 * joint_count);
    defer gpa.free(rotation_buffers);
    // the turn from z up onto y up, made a second way: a quarter turn about x, backwards
    const turn: Quat = quatFromAxisAngle(vec(1, 0, 0), -0.5 * pi);
    var frame: usize = 0;
    while (frame < as_y_up.frame_count) : (frame += 37) {
        testFrameOfTake(as_y_up, frame, buffers[0..joint_count], rotation_buffers[0..joint_count]);
        testFrameOfTake(as_z_up, frame, buffers[joint_count..], rotation_buffers[joint_count..]);
        for (0..joint_count) |joint| {
            const position_turned: Vec = rotate(turn, buffers[joint]);
            try expect(length3(position_turned - buffers[joint_count + joint]) < 1.0e-4);
            const rotation_turned: Quat = qmul(qmul(turn, rotation_buffers[joint]), conjugate(turn));
            try expect(angleBetween(rotation_turned, rotation_buffers[joint_count + joint]) < 1.0e-3);
        }
    }
}

test "takeOfCapture: 2FeetJump read in inches stands a person's height - every position the centimetres' times 2.54" {
    const gpa: Allocator = testing_allocator;
    var data: codecs.bvh.Data = try codecs.bvh.parse(gpa, assets.two_feet_jump_bvh.bytes(), null);
    defer data.deinit();
    const inches_per_metre: f32 = 1.0 / 0.0254;
    var in_inches: Take = try takeOfCapture(gpa, data, .{}, .{ .units_per_metre = inches_per_metre }, null);
    defer in_inches.deinit(gpa);
    var in_centimetres: Take = try takeFromCapture(gpa, data, .{});
    defer in_centimetres.deinit(gpa);
    for (in_inches.local_positions, in_centimetres.local_positions) |inches, centimetres| {
        try expect(length3(inches - centimetres * splat(2.54)) < 1.0e-5 * (1 + length3(inches)));
    }
    // its height as mocap_viewer measured it - the highest of all its joints and end sites at the first frame, 61.7
    // units (its header): 1.567 m in inches, where centimetres made a 0.62 m dancer
    var end_sites: [16]usize = undefined;
    var end_site_count: usize = 0;
    for (data.joints, 0..) |joint, index| {
        if (joint.end_site) {
            end_sites[end_site_count] = index;
            end_site_count += 1;
        }
    }
    const every_joint: JointRule = .{ .dropped_fragments = &.{} };
    const whole: CaptureReading = .{
        .units_per_metre = inches_per_metre,
        .kept_end_sites = end_sites[0..end_site_count],
    };
    var every_joint_in_inches: Take = try takeOfCapture(gpa, data, every_joint, whole, null);
    defer every_joint_in_inches.deinit(gpa);
    try expectEqual(data.joints.len, every_joint_in_inches.skeleton.jointCount());
    const joint_count: usize = data.joints.len;
    const positions: []Vec = try gpa.alloc(Vec, joint_count);
    defer gpa.free(positions);
    const rotations: []Quat = try gpa.alloc(Quat, joint_count);
    defer gpa.free(rotations);
    testFrameOfTake(every_joint_in_inches, 0, positions, rotations);
    var height: f32 = 0;
    for (positions) |position| {
        height = @max(height, position[1]);
    }
    try expect(@abs(height - 61.7 * 0.0254) < 0.0025);
}

/// The index of the capture joint named `name`, or null.
fn testCaptureJointNamed(data: codecs.bvh.Data, name: []const u8) ?usize {
    for (data.joints, 0..) |joint, index| {
        if (eql(u8, joint.name, name)) {
            return index;
        }
    }
    return null;
}

test "takeOfCapture: an end site kept as a joint, at its offset; every capture joint told its place in the take" {
    const gpa: Allocator = testing_allocator;
    var data: codecs.bvh.Data = try codecs.bvh.parse(gpa, assets.two_feet_jump_bvh.bytes(), null);
    defer data.deinit();
    const end_site: usize = testCaptureJointNamed(data, "LeftToeBase_end").?;
    const toe: usize = testCaptureJointNamed(data, "LeftToeBase").?;
    try expect(data.joints[end_site].end_site and data.joints[end_site].parent == toe);
    const take_joint_of: []?usize = try gpa.alloc(?usize, data.joints.len);
    defer gpa.free(take_joint_of);
    var with_end_site: Take = try takeOfCapture(gpa, data, .{}, .{ .kept_end_sites = &.{end_site} }, take_joint_of);
    defer with_end_site.deinit(gpa);
    var plain: Take = try takeFromCapture(gpa, data, .{});
    defer plain.deinit(gpa);
    const skeleton: Skeleton = with_end_site.skeleton;
    try expectEqual(plain.skeleton.jointCount() + 1, skeleton.jointCount());
    // the end site: under the toe, at its offset in metres, its local position the offset at every frame
    const kept: usize = take_joint_of[end_site].?;
    try expectEqualStrings("LeftToeBase_end", skeleton.names[kept]);
    try expect(skeleton.parents[kept] == take_joint_of[toe].?);
    const offset_in_centimetres: [3]f32 = data.joints[end_site].offset;
    const offset_in_metres: Vec =
        vec(offset_in_centimetres[0], offset_in_centimetres[1], offset_in_centimetres[2]) / splat(100);
    try expect(@reduce(.And, skeleton.offsets[kept] == offset_in_metres));
    try expect(@reduce(.And, with_end_site.local_positions[with_end_site.at(5, kept)] == offset_in_metres));
    // every other joint: where the take says, under its own name, with the plain take's numbers bit for bit
    for (data.joints, take_joint_of) |joint, take_joint| {
        const joint_kept: usize = take_joint orelse continue;
        try expectEqualStrings(joint.name, skeleton.names[joint_kept]);
    }
    for (plain.skeleton.names, 0..) |name, plain_joint| {
        const joint: usize = skeleton.jointNamed(name).?;
        for (0..plain.frame_count) |frame| {
            const plain_index: usize = plain.at(frame, plain_joint);
            const index: usize = with_end_site.at(frame, joint);
            const same_position: bool =
                @reduce(.And, plain.local_positions[plain_index] == with_end_site.local_positions[index]);
            const same_rotation: bool =
                @reduce(.And, plain.local_rotations[plain_index] == with_end_site.local_rotations[index]);
            try expect(same_position and same_rotation);
        }
    }
    try expect(take_joint_of[testCaptureJointNamed(data, "RightToeBase_end").?] == null);
}
