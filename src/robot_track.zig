//! robot_track.zig - TRACKING ON THE CPU: what a tracker sees and how a predicted state moves forward, the servo, how
//! well a character tracks, the replay, the fleet of characters that fills it, the judge, and the probes that push a
//! controller off its reference and watch it come back.
//!
//! -- THE FILE --
//!
//! What it holds, in order - each name in capitals is a section's banner, to search for:
//!
//!     the state, local and integrated      State, local, integrate             THE STATE A TRACKER SEES
//!     the action and the PD servo          actionWidth, CommandForm, Gains,    THE SERVO
//!                                          pdTorques
//!     the tracking error and quality       TrackingError, QualityStep,         HOW WELL A CHARACTER TRACKS
//!                                          QualitySums
//!     an episode's start and end           StartNoise, perturbStart, End,      AN EPISODE's START AND END
//!                                          resetToFrame
//!     the records and their books          Replay, LabelBooks, KeptBooks       THE REPLAY AND ITS BOOKS
//!     the task a fleet runs                Task, Pushes, ResetCurriculum,      THE TASK AND ITS SETTINGS
//!                                          LaneCounts
//!     the characters, stepping together    Fleet                               THE FLEET
//!     a world model's rows, its drift      encodeWorldInput, measureDrift      A WORLD MODEL's ROWS AND ITS DRIFT
//!     a controller judged on fixed starts  Actor, Judgement, Judging, judge    THE JUDGE
//!     a push while tracking                RecoveryProbe, probeRecovery        THE RECOVERY PROBE
//!     the ways back, the returns' lines    WayRule, ReturnRule, ReturnLine,    THE RETURNS' BOOKS
//!                                          ReturnProbe
//!     the menu of ways and its rule        WayMenu, ruledWay, followRuledWay   THE WAYS BACK FROM THE CLIPS
//!     a way read from a noise              WayCode, codedWays                  A WAY CHOSEN BY A NOISE
//!     a planner's ways, a way's promise    WayReplans, wayPromise, wayRatesOf  A PLANNER's WAYS AND A WAY's PROMISE
//!     a controller followed back           probeReturns                        THE RETURNS' PROBE RUN
//!     the judge's starts, a lifted clip    evenStarts, liftAboveFloor,         THE JUDGE's STARTS AND A CLIP ON THE
//!                                          liftPerFrame                        FLOOR
//!
//! The fleet steps robot.zig's physics on the CPU, a character at a time; the device's simulator (robotgpu) steps the
//! same physics and the same task for every world at once. The nights train on the device; the judge and the probes
//! run here, on fixed starts, the same way for every learner.
//!
//! -- THE STATE A TRACKER SEES --
//!
//! A tracking controller compares two characters: the SIMULATED one, and the KINEMATIC one the
//! reference clip describes. Both are the same eighteen rigid bodies, and both are described here
//! the same way - by a `State`: where each body is, how it is turned, and how fast it is going,
//! all in world space. That is what the simulator hands us and what a clip turns into.
//!
//! World space is the wrong thing to hand a network, though. A walk at the origin facing north and
//! the same walk twenty metres away facing south are the same motion, and a network fed world
//! coordinates has to learn that twice. So everything a network sees goes through `local`: the
//! same state, expressed in the root's own frame. What survives is the shape of the pose and how
//! it is moving; what disappears is where the character stands and which way it faces.
//!
//! Two things deliberately do NOT disappear, because they are not arbitrary:
//!
//!   * **heights** - how high each body is above the floor, kept in world z. A pose is a different
//!     pose lying down than standing up, and the floor is a real thing at a fixed height.
//!   * **the up vector** - the world's up, written in the root's frame, which says how the
//!     character is tilted. Without it, stripping the root's rotation would throw away the
//!     difference between upright and face-down.
//!
//! So `local` is invariant under a yaw (a turn about the world's up axis) and a horizontal move,
//! and nothing else - which is exactly the set of changes that leave a motion the same motion.
//!
//! Rotations are written as TWO AXES - the first two columns of the rotation matrix, six numbers -
//! rather than as quaternions. A quaternion is a bad thing for a network to predict: q and -q are
//! the same rotation, so the target is discontinuous, and normalising afterwards doesn't remove the
//! jump. Two axes vary smoothly with the rotation and are turned back into one by orthonormalising
//! (Zhou et al., 2019).
//!
//! And `integrate` is the other half: a world model predicts each body's ACCELERATION, and this
//! turns those accelerations into the next state - velocity first, then position, the same
//! semi-implicit order robot.zig steps in. Each body moves on its own here, so the result drifts
//! from what the articulated simulator would do by the usual O(dt^2) of any explicit step; over one
//! frame at 60 Hz that is a millimetre or two, and it is the same drift whether the accelerations
//! come from a network or from the simulator itself.

const std = @import("std");
const report = @import("test_report.zig");
const zm = @import("zm");
const rbt = @import("robot");
const dance = @import("robot_dance.zig");
const zimrphysics = @import("zimrphysics.zig");
const robot_physics = @import("robot_physics.zig");
const rmx = @import("robot_maximal.zig");
const robot_ground = @import("robot_ground.zig");

const Allocator = std.mem.Allocator;
const Vec = zm.Vec;
const maxInt = zm.maxInt;
const exp = zm.exp;
const Quat = zm.Quat;
const vec = zm.vec;
const splat = zm.splat;
const vec_zero = zm.vec_zero;
const clamp = zm.clamp;
const isFinite = zm.isFinite;
const inf = zm.inf;
const _f32 = zm._f32;
const pow = zm.pow;
const _f64 = zm._f64;
const expectApproxEqRel = std.testing.expectApproxEqRel;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const pi = zm.pi;
const atan2Rad = zm.atan2Rad;
const qmul = zm.qmul;
const conjugate = zm.conjugate;
const rotate = zm.rotate;
const quatFromAxisAngle = zm.quatFromAxisAngle;
const qidentity = zm.qidentity;
const cross = zm.cross;
const erfc = zm.erfc;
const dot3 = zm.dot3;
const length3 = zm.length3;
const normalize3 = zm.normalize3;
const normalize4 = zm.normalize4;
const quatFromNormAxisAngle = zm.quatFromNormAxisAngle;
const wrapAngleRad = zm.wrapAngleRad;
const smoothStep01 = zm.smoothStep01;
const assertf = zm.assertf;
const assertUnreachable = zm.assertUnreachable;
const _i64 = zm._i64;
const _u64 = zm._u64;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const Io = std.Io;
const Random = std.Random;
const SnugArena = rbt.SnugArena;
const testing_allocator = std.testing.allocator;
const indexOfScalar = std.mem.indexOfScalar;
const sortSlice = std.mem.sort;
const eql = std.mem.eql;
const ArrayList = std.ArrayList;
const expectEqualSlices = std.testing.expectEqualSlices;

// ------------------------------------------------------------------------------------------------------------------
// THE STATE A TRACKER SEES: every body's pose and velocity in world space (`State`), the same state in the root's own
// frame for a network (`local`), and predicted accelerations turned into the next state (`integrate`).
// ------------------------------------------------------------------------------------------------------------------

/// Every body's world pose and velocity: the whole state a tracker cares about.
///
/// Slices are `bodies` long and indexed the way the model indexes bodies, so body 0 is the world
/// and body `root` is the character's root. `positions` are body FRAME origins (not centres of
/// mass) and `velocities` are the velocities of those same points, so the two are consistent -
/// which matters, because a state is differentiated and integrated all over this file.
pub const State = struct {
    positions: []Vec,
    rotations: []Quat,
    velocities: []Vec,
    /// Angular velocities in WORLD axes (robot.zig's `cvel.ang` already is; a body's own frame
    /// would need a rotation, and every formula below wants world).
    angular: []Vec,
    /// Each body's LOWEST POINT above the floor (world z of its collision shapes' lowest point,
    /// `rbt.bodyLowestPoints`) - which body touches the floor, for `TrackingError.unexpected_contact`.
    /// Only `stateOf` knows the geometry, so `init` fills `rbt.no_shape_height`: a state built any other
    /// way (a world model's prediction has frames but no shapes) never reads as touching anything.
    lowest: []f32,

    pub fn init(gpa: Allocator, count: usize) !State {
        const positions: []Vec = try gpa.alloc(Vec, count);
        errdefer gpa.free(positions);
        const rotations: []Quat = try gpa.alloc(Quat, count);
        errdefer gpa.free(rotations);
        const velocities: []Vec = try gpa.alloc(Vec, count);
        errdefer gpa.free(velocities);
        const angular: []Vec = try gpa.alloc(Vec, count);
        errdefer gpa.free(angular);
        const lowest: []f32 = try gpa.alloc(f32, count);
        @memset(lowest, rbt.no_shape_height);
        return .{
            .positions = positions,
            .rotations = rotations,
            .velocities = velocities,
            .angular = angular,
            .lowest = lowest,
        };
    }

    pub fn deinit(self: *State, gpa: Allocator) void {
        gpa.free(self.positions);
        gpa.free(self.rotations);
        gpa.free(self.velocities);
        gpa.free(self.angular);
        gpa.free(self.lowest);
    }

    pub fn bodies(self: State) usize {
        return self.positions.len;
    }

    pub fn copyFrom(self: *State, other: State) void {
        @memcpy(self.positions, other.positions);
        @memcpy(self.rotations, other.rotations);
        @memcpy(self.velocities, other.velocities);
        @memcpy(self.angular, other.angular);
        @memcpy(self.lowest, other.lowest);
    }
};

/// A body's index by name. The empty name never matches (it is the world's, and every anonymous body's). One
/// search for every per-robot name a task carries (`contact_exempt`, `head_body`, `contact_feet`).
pub fn bodyIndexByName(body_names: []const []const u8, wanted: []const u8) ?usize {
    for (body_names, 0..) |name, b| {
        if (name.len > 0 and eql(u8, name, wanted)) {
            return b;
        }
    }
    return null;
}

/// Which bodies are exempt from `unexpected_contact`: `exempt` names resolved against `body_names` (indexed like the
/// model's bodies). A name that is not a body is an ERROR - a typo in a robot's exempt list would otherwise
/// silently exempt nothing, and its feet would end every stance's swing. The empty name never matches (it is the
/// world's, and every anonymous body's).
pub fn contactExemptMask(
    gpa: Allocator,
    body_count: usize,
    exempt: []const []const u8,
    body_names: []const []const u8,
) ![]bool {
    const mask: []bool = try gpa.alloc(bool, body_count);
    errdefer gpa.free(mask); // a typo returns an error - without leaking the half-built mask
    @memset(mask, false);
    if (exempt.len == 0) {
        return mask;
    }
    assertf(body_names.len == body_count, @src(), "{d} body names for {d} bodies", .{ body_names.len, body_count });
    for (exempt) |wanted| {
        const found: usize = bodyIndexByName(body_names, wanted) orelse return error.UnknownExemptBody;
        mask[found] = true;
    }
    return mask;
}

/// The robot's head (`Task.head_body`) as a body index, or null when the task names none. A name that is not a body is
/// an ERROR - the head rule would otherwise silently judge nothing.
pub fn headBody(head_body: []const u8, body_names: []const []const u8) !?usize {
    if (head_body.len == 0) {
        return null;
    }
    return bodyIndexByName(body_names, head_body) orelse error.UnknownHeadBody;
}

/// The contact term's feet (`Task.contact_feet`) as body indices, the left's then the right's, or null when the task
/// names none. One name without the other, or a name that is not a body, is an ERROR - the term would otherwise
/// silently read the wrong foot, or none.
pub fn contactFeet(names: [2][]const u8, body_names: []const []const u8) !?[2]usize {
    const names_none: bool = names[0].len == 0 and names[1].len == 0;
    if (names_none) {
        return null;
    }
    const left: usize = bodyIndexByName(body_names, names[0]) orelse return error.UnknownContactFoot;
    const right: usize = bodyIndexByName(body_names, names[1]) orelse return error.UnknownContactFoot;
    const feet: [2]usize = .{ left, right };
    return feet;
}

/// Take the exempt bodies out of contact judgement: their lowest point reads as "no shape", which never touches.
/// Applied to the CHARACTER's state only - the reference's heights stay, for the bodies that are judged.
pub fn exemptFromContact(state: *State, exempt: []const bool) void {
    for (exempt, 0..) |is_exempt, b| {
        if (is_exempt) {
            state.lowest[b] = rbt.no_shape_height;
        }
    }
}

/// Read the state out of a forward-current `Data` - the simulator's, or a clip frame's after
/// `rbt.forward`.
pub fn stateOf(m: *const rbt.Model, d: *const rbt.Data, out: *State) void {
    // The state is read from the bodies' poses and velocities: refused if they are not current (a velocity written
    // behind the simulator's back with nothing recomputed), rather than read from before the change.
    d.requireStage(.velocity, "stateOf");
    assertf(
        out.bodies() == m.body_count,
        @src(),
        "state has {d} bodies, model has {d}",
        .{ out.bodies(), m.body_count },
    );
    for (0..m.body_count) |b| {
        out.positions[b] = d.body_positions[b];
        out.rotations[b] = d.body_orientations[b];
        out.velocities[b] = dance.pointVelocity(m, d, b, d.body_positions[b]);
        out.angular[b] = d.body_velocities[b].ang;
    }
    rbt.bodyLowestPoints(m, d, out.lowest);
}

/// THE REFERENCE's STATE BETWEEN TWO FRAMES, at its speed: every body's five vectors a phase of the way from `from`'s
/// to `to`'s (`rbt.interpolateReferenceVector`) - the device's rule for its tables' rows (robotgpu's `DeviceBodies`),
/// so that the two judge against one reference - into `out`, which may be `from` itself. At a phase of 0 and a speed
/// of 1, `from`'s vectors.
pub fn interpolateState(
    from: State,
    to: State,
    phase: f32,
    speed: f32,
    out: *State,
) void {
    for (0..out.bodies()) |body| {
        const positions = [2]Vec{ from.positions[body], to.positions[body] };
        const rotations = [2]Quat{ from.rotations[body], to.rotations[body] };
        const velocities = [2]Vec{ from.velocities[body], to.velocities[body] };
        const angular = [2]Vec{ from.angular[body], to.angular[body] };
        // A lowest point as the tables hold it: the first of a vector's four numbers.
        const lowest = [2]Vec{ .{ from.lowest[body], 0, 0, 0 }, .{ to.lowest[body], 0, 0, 0 } };
        out.positions[body] = rbt.interpolateReferenceVector(.position, positions[0], positions[1], phase, speed);
        out.rotations[body] = rbt.interpolateReferenceVector(.rotation, rotations[0], rotations[1], phase, speed);
        out.velocities[body] = rbt.interpolateReferenceVector(.velocity, velocities[0], velocities[1], phase, speed);
        out.angular[body] = rbt.interpolateReferenceVector(.angular, angular[0], angular[1], phase, speed);
        out.lowest[body] = rbt.interpolateReferenceVector(.lowest, lowest[0], lowest[1], phase, speed)[0];
    }
}

/// How many numbers `local` writes (`rbt.localSize`, in robot.zig so the device's observation shares it).
pub const localSize = rbt.localSize;

/// Where body `body`'s height sits in `local`'s output, for a model of `bodies` bodies (the world, body 0, among them):
/// the blocks in `local`'s own order are every character body's position (3 numbers), its rotation's two axes (6), its
/// velocity (3), its angular velocity (3), its height (1), then the world's up (3).
pub fn localHeightColumn(bodies: usize, body: usize) usize {
    return (bodies - 1) * (3 + 6 + 3 + 3) + (body - 1);
}

/// The world's up's first column (`localHeightColumn`).
pub fn localUpColumn(bodies: usize) usize {
    return (bodies - 1) * (3 + 6 + 3 + 3 + 1);
}

/// Where body `body`'s position's first number sits in `local`'s output (`localHeightColumn`'s blocks): the first
/// block.
pub fn localPositionColumn(bodies: usize, body: usize) usize {
    assertf(body > 0 and body < bodies, @src(), "body {d} of {d}: a character body", .{ body, bodies });
    return (body - 1) * 3;
}

/// Where body `body`'s rotation's two axes begin (`localHeightColumn`'s blocks): after every body's position.
pub fn localRotationColumn(bodies: usize, body: usize) usize {
    return (bodies - 1) * 3 + (body - 1) * 6;
}

/// Where body `body`'s velocity's first number sits in `local`'s output (`localHeightColumn`'s blocks): after every
/// body's position and two axes. In the root's frame, as every block is - for the root itself, its own velocity in its
/// own frame, which the root in imagination integrates (robot_latent_kit's `ImaginedRoot`).
pub fn localVelocityColumn(bodies: usize, body: usize) usize {
    return (bodies - 1) * (3 + 6) + (body - 1) * 3;
}

/// Where body `body`'s angular velocity's first number sits (`localVelocityColumn`): after every body's velocity.
pub fn localAngularColumn(bodies: usize, body: usize) usize {
    return (bodies - 1) * (3 + 6 + 3) + (body - 1) * 3;
}

/// How the ROOT's COST in the policy's loss weighs against the bodies' features, each a share of the bodies' weight:
/// the root's position against the bodies' positions, its rotation against theirs.
pub const RootCostShares = extern struct {
    /// SuperMimic's reward weighs its root's two terms at half its body terms (`rbt.SuperMimicScales`: a root weight
    /// of 0.5 against a body weight of 1, at the same scales, 0.3 m and 0.4 rad).
    position: f32 = 0.5,
    rotation: f32 = 0.5,
};

/// The root's cost's two weights (`rootCostWeights`): per m^2 of the roots' squared distance, and per unit of the
/// squared change of the root's two axes.
pub const RootCostWeights = struct {
    position: f32,
    rotation: f32,
};

/// THE ROOT's COST's WEIGHTS (robot_latent_kit's `ImaginedRoot`): the weight on the squared distance between the
/// imagined root and the reference's (per m^2), and on the squared change of the root's two axes (`zm.poseSeenFrom`'s
/// last six numbers), set so that the root weighs against the bodies in the policy's loss as SuperMimic's reward
/// weighs its root against its bodies (`RootCostShares`).
///
/// SuperMimic's terms are w exp(-e / s^2), so near the reference each costs w / s^2 for each unit of its squared error
/// e: the bodies' positions 1 / 0.3^2 per m^2 of their mean squared distance, the root's 0.5 / 0.3^2 per m^2 - a half.
/// Our loss is a mean over the F normalised features, (1 / F) sum (dx / spread)^2, and the bodies' positions are 3 of
/// them a body. With each number's error in proportion to its spread - errors as large as the motion the number shows
/// - the N character bodies other than the root cost (N / F) / v per m^2 of their mean squared distance, v the mean
/// variance (spread^2) of their position numbers. So the root's position costs `shares.position` of that:
///
///     w_position = share x (N / F) / mean variance of the bodies' position numbers
///
/// The rotations alike: a small turn of angle t about an axis at random moves a rotation's two axes by 4/3 t^2 on
/// average (squared and summed), so the bodies' rotations cost (4/3)(N / F) / v per rad^2, the root's six numbers
/// 4/3 t^2 w_rotation, and
///
///     w_rotation = share x (N / F) / mean variance of the bodies' rotation numbers
///
/// The root's own position and two axes are left out: in its own frame they never move, their spreads floored. A
/// mean of variances, not of their inverses, so the bodies whose numbers move least - near the root - do not decide
/// it. `spreads` is a feature normaliser's (`localSize(bodies)` of them).
pub fn rootCostWeights(
    spreads: []const f32,
    bodies: usize,
    root: usize,
    shares: RootCostShares,
) RootCostWeights {
    assertf(spreads.len == localSize(bodies), @src(), "{d} spreads for {d} features", .{
        spreads.len,
        localSize(bodies),
    });
    var position_variance_sum: f64 = 0;
    var rotation_variance_sum: f64 = 0;
    var measured_bodies: usize = 0;
    for (1..bodies) |body| {
        if (body == root) {
            continue;
        }
        const position_at: usize = localPositionColumn(bodies, body);
        const rotation_at: usize = localRotationColumn(bodies, body);
        for (spreads[position_at..][0..3]) |spread| {
            position_variance_sum += @as(f64, spread) * @as(f64, spread);
        }
        for (spreads[rotation_at..][0..6]) |spread| {
            rotation_variance_sum += @as(f64, spread) * @as(f64, spread);
        }
        measured_bodies += 1;
    }
    assertf(measured_bodies > 0, @src(), "a model of {d} bodies: none beside the root to weigh it against", .{bodies});
    const body_count: f64 = @floatFromInt(measured_bodies);
    const feature_count: f64 = @floatFromInt(spreads.len);
    const position_variance: f64 = position_variance_sum / (3.0 * body_count);
    const rotation_variance: f64 = rotation_variance_sum / (6.0 * body_count);
    const bodies_per_feature: f64 = body_count / feature_count;
    const weights: RootCostWeights = .{
        .position = @floatCast(shares.position * bodies_per_feature / position_variance),
        .rotation = @floatCast(shares.rotation * bodies_per_feature / rotation_variance),
    };
    return weights;
}

fn writeVec(out: []f32, at: *usize, v: Vec) void {
    out[at.*] = v[0];
    out[at.* + 1] = v[1];
    out[at.* + 2] = v[2];
    at.* += 3;
}

/// A vector's three numbers into `out` from `at`.
fn writeVecAt(out: []f32, at: usize, v: Vec) void {
    out[at] = v[0];
    out[at + 1] = v[1];
    out[at + 2] = v[2];
}

/// The three numbers at `at` in `numbers` as a vector: `writeVecAt` read back.
fn readVecAt(numbers: []const f32, at: usize) Vec {
    return vec(numbers[at], numbers[at + 1], numbers[at + 2]);
}

/// A rotation as two axes (`zm.twoAxis`, where the device's observation and the kit's kernels share it).
pub const twoAxis = zm.twoAxis;

/// The state as a network sees it: everything in the root's frame, heights and up kept in world - each body's
/// features by `rbt.localBody`, laid out by kind, every body's position first, then every body's rotation, velocity,
/// angular velocity and height, and last the world's up seen from the root:
///
///     positions    3 per body     the body's position less the root's, in the root's frame
///     rotations    6 per body     the body's rotation in the root's frame, as two axes
///     velocities   3 per body     the velocity of the body's frame origin, in the root's frame
///     angular      3 per body     the body's angular velocity, in the root's frame
///     heights      1 per body     the body's height, in world
///     up           3              the world's up, in the root's frame
///
/// over the character's bodies - all but the world. `root` is the character's root body. `out` must be
/// `localSize(bodies)` long. The device writes the same layout from the same functions (robotgpu's
/// `observe_character`).
pub fn local(state: State, root: usize, out: []f32) void {
    assertf(out.len == localSize(state.bodies()), @src(), "local wants {d} numbers, got {d}", .{
        localSize(state.bodies()),
        out.len,
    });
    // Body 0 is the world. Rooting at it would leave every position in world space - the
    // representation would look fine and quietly carry the character's absolute position.
    assertf(root > 0 and root < state.bodies(), @src(), "root body {d} is not a character body", .{root});
    const to_local: Quat = conjugate(state.rotations[root]);
    const origin: Vec = state.positions[root];
    const layout: rbt.LocalLayout = .of(@intCast(state.bodies()));
    const rotations_at: usize = layout.rotations_at;
    const velocities_at: usize = layout.velocities_at;
    const angular_at: usize = layout.angular_at;
    const heights_at: usize = layout.heights_at;
    const up_at: usize = layout.up_at;
    for (1..state.bodies()) |b| {
        const features: rbt.LocalBody = rbt.localBody(
            to_local,
            origin,
            state.positions[b],
            state.rotations[b],
            state.velocities[b],
            state.angular[b],
        );
        const index: usize = b - 1;
        writeVecAt(out, 3 * index, features.position);
        @memcpy(out[rotations_at + 6 * index ..][0..6], &features.rotation);
        writeVecAt(out, velocities_at + 3 * index, features.velocity);
        writeVecAt(out, angular_at + 3 * index, features.angular);
        out[heights_at + index] = features.height;
    }
    // The world's up, in the root's frame: everything else here is blind to how the character is
    // tilted, and this is what tells it.
    writeVecAt(out, up_at, rotate(to_local, vec(0, 0, 1)));
}

/// THE HEIGHTS AMONG A STATE's FEATURES (`local`) READ FROM `level` and not from the world's 0 (`Fleet.levels`): the
/// same body on a hill as on a floor. The level is no part of the body, so the features' backward is the same.
pub fn lowerHeights(features: []f32, body_count: usize, level: f32) void {
    const layout: rbt.LocalLayout = .of(@intCast(body_count));
    for (features[layout.heights_at..layout.up_at]) |*height| {
        height.* -= level;
    }
}

/// THE STATE's FEATURES' GRADIENT TAKEN BACK (`local`, backward): the road from a network that reads the state - a
/// critic's value - to the bodies, as `rbt.superMimicTrackingBackward` is the reward's. `features_gradient` holds the
/// gradient of something with respect to each number `local` writes, laid as `local` lays them (`localSize`); its
/// gradient with respect to every body's state is written to `sink` (`rbt.requireTrackingGradientSink`), from where
/// `rbt.bodyStatesBackward` takes it to the joints: positions, velocities and angular velocities in the world's axes,
/// rotations as turns on the left. Each body's features by `rbt.localBodyBackward`; the root takes besides what every
/// body's features owe its pose, and what the world's up seen from it owes its rotation - (R^T g) x z, the up being
/// R z with R the root's rotation undone.
pub fn localBackward(
    comptime Sink: type,
    state: State,
    root: usize,
    features_gradient: []const f32,
    sink: Sink,
) void {
    comptime rbt.requireTrackingGradientSink(Sink);
    assertf(features_gradient.len == localSize(state.bodies()), @src(), "localBackward wants {d} numbers, got {d}", .{
        localSize(state.bodies()),
        features_gradient.len,
    });
    assertf(root > 0 and root < state.bodies(), @src(), "root body {d} is not a character body", .{root});
    const to_local: Quat = conjugate(state.rotations[root]);
    const origin: Vec = state.positions[root];
    const layout: rbt.LocalLayout = .of(@intCast(state.bodies()));
    var root_position: Vec = vec_zero;
    var root_rotation: Vec = vec_zero;
    for (1..state.bodies()) |b| {
        const index: usize = b - 1;
        const gradient: rbt.LocalBody = .{
            .position = readVecAt(features_gradient, 3 * index),
            .rotation = features_gradient[layout.rotations_at + 6 * index ..][0..6].*,
            .velocity = readVecAt(features_gradient, layout.velocities_at + 3 * index),
            .angular = readVecAt(features_gradient, layout.angular_at + 3 * index),
            .height = features_gradient[layout.heights_at + index],
        };
        const taken: rbt.LocalBodyGradient = rbt.localBodyBackward(
            to_local,
            origin,
            state.positions[b],
            state.rotations[b],
            state.velocities[b],
            state.angular[b],
            gradient,
        );
        sink.addPosition(b, taken.position);
        sink.addRotation(b, taken.rotation);
        sink.addVelocity(b, taken.velocity);
        sink.addAngular(b, taken.angular);
        root_position += taken.root_position;
        root_rotation += taken.root_rotation;
    }
    const up_gradient: Vec = rotate(state.rotations[root], readVecAt(features_gradient, layout.up_at));
    root_rotation += cross(up_gradient, vec(0, 0, 1));
    sink.addPosition(root, root_position);
    sink.addRotation(root, root_rotation);
}

/// Two axes back to a rotation (`zm.fromTwoAxis`): one definition for the learners and the device.
pub const fromTwoAxis = zm.fromTwoAxis;

/// The rotation an angular velocity produces over `dt` (exact for a constant `w`).
fn rotationOver(w: Vec, dt: f32) Quat {
    const speed: f32 = length3(w);
    if (speed < 1.0e-12) {
        return .{ 0, 0, 0, 1 };
    }
    return quatFromNormAxisAngle(w / splat(speed), speed * dt);
}

/// Move a state forward by `dt` under per-body accelerations, in world axes.
///
/// Velocity first, then position with the NEW velocity - the same semi-implicit order robot.zig
/// steps in, so a state predicted this way and a state the simulator produced can be compared
/// frame for frame. Rotations take the angular velocity on the LEFT (`exp(dt w) * q`) because `w`
/// is in world axes; on the right it would mean the body's own frame, and the two differ by the
/// whole rotation.
///
/// Each body moves independently here - nothing holds the joints together - so a long rollout
/// drifts apart. That is expected: the world model is trained to predict accelerations that keep
/// it together over the window it is rolled out for, and nothing longer.
pub fn integrate(state: *State, linear: []const Vec, angular: []const Vec, dt: f32) void {
    // From 1: body 0 is the world, and a world model that nudged it would move the floor.
    for (1..state.bodies()) |b| {
        state.velocities[b] += linear[b] * splat(dt);
        state.angular[b] += angular[b] * splat(dt);
        state.positions[b] += state.velocities[b] * splat(dt);
        state.rotations[b] = normalize4(qmul(rotationOver(state.angular[b], dt), state.rotations[b]));
    }
}

/// The accelerations that carry `from` to `to` over `dt` - the velocity differences, in world axes.
/// This is what a world model is trained to predict, and what the checks below feed to `integrate`.
pub fn accelerationsBetween(
    from: State,
    to: State,
    dt: f32,
    linear: []Vec,
    angular: []Vec,
) void {
    linear[0] = vec_zero;
    angular[0] = vec_zero;
    for (1..from.bodies()) |b| {
        linear[b] = (to.velocities[b] - from.velocities[b]) * splat(1.0 / dt);
        angular[b] = (to.angular[b] - from.angular[b]) * splat(1.0 / dt);
    }
}

/// The character's root body (`rbt.rootBody`, in robot.zig so the device's observation shares it).
pub const rootBody = rbt.rootBody;

// ------------------------------------------------------------------------------------------------------------------
// THE SERVO: the action's width, the form a policy's action takes (`CommandForm`), the gains, and the PD torques that
// pull each joint toward its target.
// ------------------------------------------------------------------------------------------------------------------

/// The degrees of freedom the free root owns, which nothing actuates (0 if the model has no free
/// joint - a welded-root copy of the same robot).
pub fn rootDofs(m: *const rbt.Model) usize {
    return rbt.rootDofCount(m);
}

/// How many numbers a policy's action has (`rbt.actionSize`, in robot.zig beside the action's use).
pub const actionSize = rbt.actionSize;

/// HOW MANY NUMBERS A FLEET's ACTION HAS: the joints' target offsets (`actionSize`), then - with its limbs' stiffness
/// on - one per limb (`rbt.Model.limb_count`), each limb's stiffness s in [-1, 1] (`rbt.limbSpringFrequency`). The
/// device's action has the same layout (robotgpu's `action_count`).
pub fn actionWidth(m: *const rbt.Model, limb_stiffness: bool) usize {
    const joint_numbers: usize = actionSize(m);
    const limb_numbers: usize = if (limb_stiffness) m.limb_count else 0;
    return joint_numbers + limb_numbers;
}

/// The action filter (`rbt.filterAction`, in robot.zig so the device's kernel shares it).
pub const filterAction = rbt.filterAction;

/// The servo's targets for one step: the reference pose, nudged by the policy's action (`rbt.applyAction`, in
/// robot.zig so the device's kernel shares it).
pub const applyAction = rbt.applyAction;

/// Every hinge put back inside its range (`rbt.clampHinges`, in robot.zig so the device's kernel shares it).
pub const clampHinges = rbt.clampHinges;

/// HOW A FLEET's ACTION COMMANDS ITS SERVO (`Fleet.Options.command`), the joints' numbers read one of three ways:
///
///     tracker     an OFFSET on the reference a physics step ahead (`applyAction`), each ball's target then clamped
///                 into its box and each hinge's into its range, the numbers filtered at the physics rate
///                 (`Options.action_filter`) - SuperTrack's form, the policy's
///     pose        a POSE COMMAND: each joint's numbers a place in its range, with no reference under them
///                 (`rbt.PoseCommandRange`, `rbt.poseCommandTargets`), reached along a straight ramp through each
///                 decision that arrives at the command on its last physics step (`rbt.poseRampShare`) - the
///                 student's form, judged on a fleet of its own
///     own_pose    a pose command MEASURED FROM THE BODY's OWN POSE (robotgpu_plan.md's D21): each joint's numbers a
///                 move from where it stands at the decision's start, in its range's units, added to that pose's own
///                 command (`rbt.poseCommandsOf`) and then a pose command in everything else (`Fleet.askedAction`) -
///                 a command of zero holds the body as it is, where a pose command's zero is every range's middle
///
/// A device commands the same worlds by pose (`rbt.TrackingSettings.pose_command_worlds`): a fleet commanded by pose
/// describes every one of its worlds so (`Fleet.trackingSettings`); the device has no form from the body's own pose,
/// and refuses a fleet commanded so. The limbs' stiffnesses read the same in every form, filtered at their own share
/// (`Options.stiffness_filter`).
pub const CommandForm = enum {
    tracker,
    pose,
    own_pose,

    /// Whether the joints' numbers are a pose command - places in the joints' ranges reached along each decision's
    /// ramp, from the ranges' middle or from the body's own pose - rather than a tracker's offsets.
    pub fn byPose(form: CommandForm) bool {
        return form != .tracker;
    }
};

/// What a joint servo is set to: a spring frequency and a damping ratio - the same two knobs the
/// dance's `Tracker` uses, rather than a gain per joint.
pub const Gains = struct {
    frequency: f32 = 20.0,
    damping: f32 = 1.0,
    /// How hard a joint may be driven, as an acceleration in rad/s^2 (or m/s^2 for a slide).
    ///
    /// A spring asked for a large enough error would demand any torque at all, and a policy that
    /// learns to rely on infinite strength learns something no actuator can do. Limiting the
    /// ACCELERATION rather than the torque keeps the limit model-scaled - the same number means the
    /// same thing for a wrist and for a thigh - and it stays exact through the torque conversion,
    /// which a torque clamp would not.
    max_acceleration: f32 = 400.0,
    /// HOW MUCH SAY A LIMB's STIFFNESS HAS, where the action gives one (`Fleet.Options.limb_stiffness`): by how many
    /// octaves a stiffness of 1 raises its springs' frequency, and one of -1 lowers it (`rbt.ServoLaw`, whose
    /// default is hardly a choice).
    stiffness_octaves: f32 = (rbt.ServoLaw{}).stiffness_octaves,
    /// How much of a helping hand the ROOT gets, from 0 (none - the real task) to 1.
    ///
    /// The root of a floating character has no actuator: everything that keeps it up has to come
    /// through the legs and the floor, which is precisely what a policy has not learned yet at the
    /// start. A hard, contact-rich motion like getting up is then barely learnable - the character
    /// falls before anything useful happens. So early in training the root gets a spring toward
    /// the reference like every joint has, realised as an EXTERNAL wrench: inverse dynamics says
    /// what wrench would hold the root on its spring, and a fraction `assist` of it is applied. The
    /// learner fades it to zero on a schedule (residual force control's idea, with the curriculum
    /// that retires it), and a policy is only ever judged at zero.
    assist: f32 = 0.0,
    /// VELOCITY FEEDFORWARD: damp each joint toward the reference's velocity over the step
    /// (`referenceVelocity`) instead of toward zero - a servo following MOTION should not brake it
    /// (`pdTorquesToward`). Off: the zero-velocity spring. SuperTrack's paper used the reference's joint
    /// velocities as targets in PhysX and zero in Havok and Bullet, with "final performance reasonably
    /// similar" (sec. 5.1.3) - and on Geno it adds 1% to the servo's survival - so off is the paper-consistent choice.
    velocity_feedforward: bool = false,

    /// The servo's law these gains give (`rbt.ServoLaw`) - the spring and its bound, which robot.zig's servo and the
    /// device's take; the root's assist and the feedforward are the CPU tracker's own.
    pub fn law(gains: Gains) rbt.ServoLaw {
        const servo_law: rbt.ServoLaw = .{
            .frequency = gains.frequency,
            .damping = gains.damping,
            .max_acceleration = gains.max_acceleration,
            .stiffness_octaves = gains.stiffness_octaves,
        };
        return servo_law;
    }
};

/// A HELPING FORCE - the game's option (Simon, Dec 25: "magic force that keeps him up and brings his speed to the
/// gameplay speed"), which the nights' training is to make needless. It has two parts, each with its own share.
///
/// THE PULL (`most_share`). Where his hips are not where the reference's are, not turned as they are or not as fast, a
/// spring pulls the whole of him there and turns him: critically damped toward the reference's own speed, so that it
/// brakes nobody who keeps up, and never with more than a share of his weight. Who is where he should be gets nothing:
/// his weight stays on his own legs. And nobody is lifted off the floor: toward hips that lie or sit there is none,
/// and as they rise it comes in.
///
/// Its turn is what keeps him up. A foot caught on a step holds him there while the pull goes on at his middle, and so
/// tips him over his own foot: the turn has to be far stronger than the pull is on a lever of a man's size. On hills of
/// the game's steps, a third of a metre, behind a gentle stick, Dec 23's policy falls every 9 s by himself; pulled by
/// at most his weight, every 9 s with a lever of 0.3 m, every 30 s with 2 m, every 68 s with 5 m (the turn's spring at
/// 1.5, 6 and 10 Hz).
///
/// THE HOLD (`joints_share`). His joints' aim gives way to the reference's own pose by this share. At 1 he is a puppet
/// of his leader's whose body still meets the ground, the walls and whoever shoves him. On those steps, with 5 m, he
/// falls every 158 s at 0.5, and no less often at 1.
///
/// AT PLAY (`robot_lab.ChunkShow.setHelp`) it does its best behind a leader who goes on without waiting for him, on
/// steps that lift him and hold no toe back (`robot_ground.Field.wall_grip` 0). Pulled by at most twice his weight,
/// behind the game's own takes, he fell once in two hours held by half and seven times not held, 5 cm from his place
/// and at the speed asked.
pub const Help = struct {
    /// The most it pulls, as a share of his weight; 0: nobody helps him.
    most_share: f32 = 0,
    /// The most it turns him: that much of his weight on a lever so long, in metres.
    lever: f32 = 5,
    /// The springs' frequencies, in Hz: the pull's, and the turn's.
    frequency: f32 = 1.5,
    turning_frequency: f32 = 10,
    /// Toward hips so high over the ground or lower, in metres, there is none; so high or higher, all of it.
    none_under: f32 = 0.45,
    all_over: f32 = 0.65,
    /// HOW MUCH OF THE PULL GOES UP AND DOWN: at 1 all that its spring asks for, and his hips are as high as the
    /// reference's; at 0 none, it only takes him along the floor, and his own legs carry him.
    lifts_share: f32 = 1,
    /// A FREE PLAY ALONG THE FLOOR: no further than this from his place, in metres, and no faster or slower than his
    /// leader by more than that, in m/s, the pull asks for nothing; past them, for what is past them. In each step
    /// everybody's hips speed up and slow down, and no two in the same moment. So a pull that holds the one to the
    /// speed of the other works against the gait itself.
    rest_metres: f32 = 0,
    rest_speed: f32 = 0,
    /// How far his joints aim at the reference's pose instead of at his network's: 0, he moves himself; 1, his joints
    /// play what the reference does, and of his network only how stiff his limbs are is left.
    joints_share: f32 = 0,
    /// HIS LEADER's OWN HELPING HAND, how much of it he gets too. A character that keeps its balance
    /// (`motion_matching.BalanceSettings`) turns round sooner than its feet could push it, by a push that it names at
    /// every frame (`dance.Clip.helps`). At 1 he is pushed as his leader was, at 0 he has to do without. No spring and
    /// no limit: what is given is a second gravity, a small one, that lies along the floor.
    leaders_share: f32 = 0,
    /// THE PULL PAST WHICH WHAT IT IS COUNTED FOR GROWS IN A LINE, not in the square (`rbt.easedSquare`,
    /// `rbt.BodyEffort.pull_squares`), as a share of his weight; 0: the square to the end. A leader who starts at once
    /// draws him with several times his weight, whatever he does, and squared that would be all that counts.
    pull_bound: f32 = 0,
    /// HE GETS NO FURTHER THAN SO FAR from a place that goes over the floor (`Leash`); null: he may. It comes with a
    /// pull (`most_share`).
    leash: ?Leash = null,
    /// HOW MANY OF A FLEET's CHARACTERS IT TAKES ALONG (`of`); the others go by themselves, with that much of their
    /// leader's push (`leaders_share`). Whoever learns inside it and nowhere else forgets to keep his balance, for its
    /// turn holds him upright and costs him nothing: after ten minutes he fell every three seconds without it
    /// (robotgpu_plan.md, 4.36 q).
    taken_share: f32 = 1,
    others_leaders_share: f32 = 0,

    /// A LEASH BETWEEN TWO WHO GO OVER A FLOOR. A spring pulls the harder the further they are apart, and so it swings
    /// them: this one does nothing to who is near, whatever way they go, and draws nobody back. All it looks at is how
    /// fast they part, and the less of the leash is left the slower they may:
    ///
    ///     how fast they may part  =  what is left of the leash / `brake_seconds`
    ///
    /// Who parts faster is slowed to that, and no further. So what is left shrinks by the same share in each second,
    /// and never to nothing: they come to its end as softly as a door on a closer, and do not swing back from it. Past
    /// its end, where a wall or a leap has put them, the same rule brings them back to it at the same calm rate.
    pub const Leash = struct {
        /// How long it is, in metres, and how softly it brakes.
        metres: f32,
        brake_seconds: f32,
        /// How much of what is too much HE gives up, the rest being the other's to give up; and the most that it pulls
        /// him for it, as a share of his weight.
        gives_up: f32 = 1,
        most_share: f32,
        /// WHAT IT IS TIED TO as his decision begins: a place in his world, and how fast that goes. Their heights are
        /// not looked at.
        place: Vec = vec_zero,
        velocity: Vec = vec_zero,

        /// BY HOW MUCH THEY PART TOO FAST: the part of `velocity`, the one's from the other, that the leash takes away
        /// where the one is `way` from the other. None, where they may go as they go.
        pub fn tooFast(leash: Leash, way: Vec, velocity: Vec) Vec {
            const along_floor: Vec = vec(way[0], way[1], 0);
            const metres_apart: f32 = length3(along_floor);
            if (metres_apart < 1.0e-4) {
                return vec_zero;
            }
            const outward: Vec = along_floor / splat(metres_apart);
            const parting_speed: f32 = dot3(velocity, outward);
            const allowed_speed: f32 = (leash.metres - metres_apart) / leash.brake_seconds;
            return outward * splat(@max(parting_speed - allowed_speed, 0));
        }
    };

    /// WHAT THE PULL AND THE TURN GAVE IN ONE STEP (`give`), as going back through it needs it (`giveBackward`).
    pub const Given = struct {
        /// The acceleration that they gave his whole body, in the root's six numbers.
        rates: [6]f32 = @splat(0),
        /// What their springs had asked, before their limits: along the world's axes, and in his own frame.
        pull: Vec = vec_zero,
        turn: Vec = vec_zero,
        /// How much of each was given.
        pull_share: f32 = 0,
        turn_share: f32 = 0,
        /// How far he was turned from his leader, in his own frame.
        turned_away: Vec = vec_zero,
        /// How hard it pulled, a share of his weight.
        pulled: f32 = 0,
        /// HOW HARD IT TURNED HIM: on a lever this long, in metres, his own weight would turn him as hard.
        turned: f32 = 0,
        /// Along the floor, the way to his place from where he will be at the step's end, and how much slower than his
        /// leader he goes: what the free play was taken from.
        away: Vec = vec_zero,
        slower: Vec = vec_zero,
    };

    /// WHAT OF `way` IS PAST A FREE PLAY that is `rest` wide all round: nothing within it.
    fn past(way: Vec, rest: f32) Vec {
        const metres: f32 = length3(way);
        return way * splat(@max(metres - rest, 0) / @max(metres, 1.0e-6));
    }

    /// And backwards: the cotangent `past_bar` of what is past it, as that of `way`. Outward all of it counts; across,
    /// as much as is left of the way.
    fn pastBackward(way: Vec, rest: f32, past_bar: Vec) Vec {
        if (rest == 0) {
            return past_bar;
        }
        const metres: f32 = length3(way);
        if (metres <= rest) {
            return vec_zero;
        }
        const left_share: f32 = 1 - rest / metres;
        const outward: Vec = way / splat(metres);
        return past_bar * splat(left_share) + outward * splat((1 - left_share) * dot3(outward, past_bar));
    }

    pub fn isOn(help: Help) bool {
        return help.holds() or help.leaders_share > 0;
    }

    /// Whether it holds him to his leader, by the pull or by his joints. Pushed as his leader was, and no more, he
    /// stands on his own feet.
    pub fn holds(help: Help) bool {
        return help.most_share > 0 or help.joints_share > 0;
    }

    /// WHAT CHARACTER `character` OF A FLEET GETS OF IT: all, or a share of his leader's push alone (`taken_share`).
    /// They are told apart by twenties, for over each twenty the land is spread whole (`robot_stream.Growth`).
    pub fn of(help: Help, character: usize) Help {
        const twenty: f32 = _f32(character / 20);
        const is_taken_along: bool = @floor((twenty + 1) * help.taken_share) > @floor(twenty * help.taken_share);
        return if (is_taken_along) help else .{ .leaders_share = help.others_leaders_share };
    }

    /// `pushed`, a share of his weight along the world's axes, on every part of him alike, added to `forces`, the joint
    /// forces: the mass matrix times an acceleration of his root alone, M(q) (a, 0), so that no joint bears any of it.
    pub fn giveLeaders(
        m: *const rbt.Model,
        d: *const rbt.Data,
        pushed: Vec,
        dense: []f32,
        forces: []f32,
    ) void {
        if (length3(pushed) == 0) {
            return;
        }
        const acceleration: Vec = pushed * splat(length3(m.opt.gravity));
        rbt.massMatrixDense(m, d, dense);
        for (forces, 0..) |*joint_force, row| {
            const inertia: []const f32 = dense[row * m.dof_count ..][0..3];
            joint_force.* += dot3(vec(inertia[0], inertia[1], inertia[2]), acceleration);
        }
    }

    /// THE SAME BACKWARDS: what a push that stays as it is does as he moves. Its joint forces are M(q) (a, 0): given
    /// their cotangent `force_bar`, that of the positions is grad[force-bar' M(q) (a, 0)], added to
    /// `out_position_bar`; of the velocities there is none. `d` is forward-current at the step's start.
    pub fn leadersBackward(
        m: *const rbt.Model,
        d: *const rbt.Data,
        pushed: Vec,
        force_bar: []const f32,
        scratch: *rbt.StepAdjointScratch,
        out_position_bar: []f32,
    ) void {
        if (length3(pushed) == 0) {
            return;
        }
        const acceleration: Vec = pushed * splat(length3(m.opt.gravity));
        const accelerations: []f32 = scratch.mass_acceleration;
        @memset(accelerations, 0);
        inline for (0..3) |axis| {
            accelerations[axis] = acceleration[axis];
        }
        rbt.inverseDynamicsBackward(
            m,
            d,
            .mass_product,
            accelerations,
            force_bar,
            &scratch.tree,
            scratch.channel_positions,
            scratch.channel_velocities,
        );
        for (out_position_bar, scratch.channel_positions) |*bar, reach| {
            bar.* += reach;
        }
    }

    /// ONE PHYSICS STEP OF IT, added to `forces`, the joint forces; returns how hard it pulls, as a share of his
    /// weight. `apart` is the way from his root to where the reference's is at the step's end, `speed` the reference's:
    /// both in the root's six, a place's three in the world, then a turn's three in his own frame. `height` is how high
    /// the reference's hips are over the ground.
    ///
    /// Every part of him is taken along alike, as by a second gravity: the mass matrix times what is asked of his root,
    /// on every row, so that his joints bear nothing of it. (Pulled by his hips alone, which weigh little, they are
    /// flung about under a body that stays behind.) He is turned about his centre of mass, so that the pull is all the
    /// force there is. What it gave of its own, without the leash, goes into `out_given`.
    fn give(
        help: Help,
        m: *const rbt.Model,
        d: *const rbt.Data,
        apart: []const f32,
        speed: []const f32,
        height: f32,
        weight: f32,
        dense: []f32,
        forces: []f32,
        out_given: *Given,
    ) f32 {
        const frequencies: [6]f32 = @as([3]f32, @splat(help.frequency)) ++ @as([3]f32, @splat(help.turning_frequency));
        const own_speeds: []const f32 = d.joint_velocities[0..6];
        var ways: [6]f32 = apart[0..6].*;
        var speeds: [6]f32 = speed[0..6].*;
        const own_velocity: Vec = vec(own_speeds[0], own_speeds[1], 0);
        const goes_on: Vec = own_velocity * splat(m.opt.timestep);
        const away: Vec = vec(ways[0], ways[1], 0) - goes_on;
        const slower: Vec = vec(speeds[0], speeds[1], 0) - own_velocity;
        const has_free_play: bool = help.rest_metres > 0 or help.rest_speed > 0;
        if (has_free_play) {
            const way: Vec = goes_on + past(away, help.rest_metres);
            const speed_asked: Vec = own_velocity + past(slower, help.rest_speed);
            inline for (0..2) |axis| {
                ways[axis] = way[axis];
                speeds[axis] = speed_asked[axis];
            }
        }
        var asked: [6]f32 = undefined;
        for (&asked, frequencies, ways, speeds, own_speeds) |*rate, hertz, way, asked_speed, own_speed| {
            rate.* = rbt.stableSpringAccelToward(way, own_speed, asked_speed, hertz, 1, m.opt.timestep);
        }
        asked[2] *= help.lifts_share;
        rbt.massMatrixDense(m, d, dense);
        const root: u32 = 1;
        const from_hips: Vec = d.subtree_centres_of_mass[root] - d.body_positions[root];
        const turning: Vec = rotate(d.body_orientations[root], vec(asked[3], asked[4], asked[5]));
        const hips_turning: Vec = -cross(turning, from_hips);
        const pulls: [6]f32 = .{ asked[0], asked[1], asked[2], 0, 0, 0 };
        const turns: [6]f32 = .{ hips_turning[0], hips_turning[1], hips_turning[2], asked[3], asked[4], asked[5] };
        const count: usize = m.dof_count;
        var force: Vec = vec_zero;
        var couple: Vec = vec_zero;
        inline for (0..3) |axis| {
            force[axis] = wholeOnRow(dense, axis, count, pulls);
            couple[axis] = wholeOnRow(dense, 3 + axis, count, turns);
        }
        const share: f32 = smoothStep01((height - help.none_under) / (help.all_over - help.none_under));
        const most_pull: f32 = share * help.most_share * weight;
        const pulled: f32 = @min(length3(force), most_pull);
        const pull_share: f32 = pulled / @max(length3(force), 1.0e-6);
        const turn_share: f32 = @min(1, most_pull * help.lever / @max(length3(couple), 1.0e-6));
        var given: [6]f32 = undefined;
        for (&given, pulls, turns) |*rate, pull, turn| {
            rate.* = pull * pull_share + turn * turn_share;
        }
        out_given.* = .{
            .rates = given,
            .pull = vec(asked[0], asked[1], asked[2]),
            .turn = vec(asked[3], asked[4], asked[5]),
            .pull_share = pull_share,
            .turn_share = turn_share,
            .turned_away = vec(apart[3], apart[4], apart[5]),
            .pulled = pulled / weight,
            .turned = length3(couple) * turn_share / weight,
            .away = away,
            .slower = slower,
        };
        // THE LEASH takes away in one step what is too much of his centre's speed as the pull leaves it.
        var leashed: f32 = 0;
        if (help.leash) |leash| {
            const mass: f32 = weight / length3(m.opt.gravity);
            var centre_velocity: Vec = vec_zero;
            inline for (0..3) |axis| {
                var momentum: f32 = 0;
                for (dense[axis * count ..][0..count], d.joint_velocities[0..count]) |inertia, own_speed| {
                    momentum += inertia * own_speed;
                }
                centre_velocity[axis] = momentum / mass + pulls[axis] * pull_share * m.opt.timestep;
            }
            const centre: Vec = d.subtree_centres_of_mass[root];
            const too_fast: Vec = leash.tooFast(centre - leash.place, centre_velocity - leash.velocity) *
                splat(leash.gives_up);
            const braking: f32 = length3(too_fast) / m.opt.timestep;
            const most_braking: f32 = leash.most_share * length3(m.opt.gravity);
            const braked_share: f32 = @min(1, most_braking / @max(braking, 1.0e-6));
            inline for (0..3) |axis| {
                given[axis] -= too_fast[axis] * braked_share / m.opt.timestep;
            }
            leashed = braking * braked_share / length3(m.opt.gravity);
        }
        for (forces, 0..) |*joint_force, row| {
            joint_force.* += wholeOnRow(dense, row, count, given);
        }
        return pulled / weight + leashed;
    }

    /// WHAT IT HAD GIVEN, `given`, GIVEN AGAIN at the same state: added to `forces`, the joint forces.
    fn giveAgain(
        m: *const rbt.Model,
        d: *const rbt.Data,
        given: Given,
        dense: []f32,
        forces: []f32,
    ) void {
        if (given.pull_share == 0) {
            return;
        }
        rbt.massMatrixDense(m, d, dense);
        for (forces, 0..) |*joint_force, row| {
            joint_force.* += wholeOnRow(dense, row, m.dof_count, given.rates);
        }
    }

    /// The joint force on row `row` of the mass matrix `mass` that speeds the whole of him up by `rates`, the root's
    /// six.
    fn wholeOnRow(mass: []const f32, row: usize, dof_count: usize, rates: [6]f32) f32 {
        var sum: f32 = 0;
        for (mass[row * dof_count ..][0..6], rates) |inertia, rate| {
            sum += inertia * rate;
        }
        return sum;
    }

    /// THE SAME BACKWARDS (`give`, the leash not). Given the cotangent `force_bar` of the joint forces, and what a unit
    /// of the pull's square is worth (`rbt.BodyEffort.pull_squares`), those of the positions, along their tangents, and
    /// of the velocities are added to `out_position_bar` and `out_velocity_bar`. `d` is forward-current at the step's
    /// start.
    ///
    ///     the joint forces are M(q) g, with g = (what was given his root, 0): they move with q as a push that stays as
    ///     it is (`leadersBackward`), and with g by the first six of M force-bar
    ///     g is the pull p, limited, and the turn t about his centre, r from his hips:  (p + r x R t, t)
    ///     p and t are what the springs ask, straight in his place, his turn and his speeds
    ///
    /// The turn's limit is taken as it stands. How high his leader's hips are does not move with him.
    fn giveBackward(
        help: Help,
        m: *const rbt.Model,
        d: *const rbt.Data,
        given: Given,
        pull_square_worth: f32,
        force_bar: []const f32,
        dense: []f32,
        scratch: *rbt.StepAdjointScratch,
        out_position_bar: []f32,
        out_velocity_bar: []f32,
    ) void {
        if (given.pull_share == 0) {
            return;
        }
        const count: usize = m.dof_count;
        const accelerations: []f32 = scratch.mass_acceleration;
        @memset(accelerations, 0);
        @memcpy(accelerations[0..6], &given.rates);
        rbt.inverseDynamicsBackward(
            m,
            d,
            .mass_product,
            accelerations,
            force_bar,
            &scratch.tree,
            scratch.channel_positions,
            scratch.channel_velocities,
        );
        for (out_position_bar, scratch.channel_positions) |*bar, reach| {
            bar.* += reach;
        }
        rbt.massMatrixDense(m, d, dense);
        var rate_bar: [6]f32 = @splat(0);
        for (&rate_bar, 0..) |*bar, row| {
            for (dense[row * count ..][0..count], force_bar) |inertia, one| {
                bar.* += inertia * one;
            }
        }
        const along_bar: Vec = vec(rate_bar[0], rate_bar[1], rate_bar[2]);
        const about_bar: Vec = vec(rate_bar[3], rate_bar[4], rate_bar[5]);
        // THE PULL. Under its limit, all that its spring asks, and its square costs; at the limit only its way is left.
        const gravity: f32 = length3(m.opt.gravity);
        const asked_pull: f32 = length3(given.pull);
        const pull_bar: Vec = if (given.pull_share < 1) at_limit: {
            const way: Vec = given.pull / splat(asked_pull);
            break :at_limit (along_bar - way * splat(dot3(way, along_bar))) * splat(given.pull_share);
        } else costs: {
            const share: Vec = given.pull / splat(gravity);
            const eased: rbt.EasedSquare = rbt.easedSquare(dot3(share, share), help.pull_bound);
            break :costs along_bar + share * splat(pull_square_worth * eased.pull / gravity);
        };
        // THE TURN, about his centre.
        const root: u32 = 1;
        const orientation: Quat = d.body_orientations[root];
        const from_hips: Vec = d.subtree_centres_of_mass[root] - d.body_positions[root];
        const swung_bar: Vec = rotate(conjugate(orientation), cross(along_bar, from_hips));
        const turn_bar: Vec = (about_bar + swung_bar) * splat(given.turn_share);
        const turned_bar: Vec = cross(given.turn, swung_bar) * splat(given.turn_share);
        // His centre moves with every joint: his mass times its way is the first three rows of M.
        const turning: Vec = rotate(orientation, given.turn);
        const from_hips_bar: Vec = cross(turning, along_bar) * splat(given.turn_share);
        const mass: f32 = dense[0];
        inline for (0..3) |axis| {
            for (out_position_bar, dense[axis * count ..][0..count]) |*bar, inertia| {
                bar.* += from_hips_bar[axis] * inertia / mass;
            }
            out_position_bar[axis] -= from_hips_bar[axis];
            out_position_bar[3 + axis] += turned_bar[axis];
        }
        // What the springs ask is straight in how far he is and in how fast he goes: their slopes are what they ask for
        // one of each alone. Along the floor that is what is past the free play, and there the way counts from where he
        // will be at the step's end.
        const dt: f32 = m.opt.timestep;
        var error_bar: rbt.JointVelocity = .{};
        const by_way: f32 = rbt.stableSpringAccelToward(1, 0, 0, help.frequency, 1, dt);
        const by_faster: f32 = rbt.stableSpringAccelToward(0, 0, 1, help.frequency, 1, dt);
        const floor_bar: Vec = vec(pull_bar[0], pull_bar[1], 0);
        const away_bar: Vec = pastBackward(given.away, help.rest_metres, floor_bar) * splat(by_way);
        const slower_bar: Vec = pastBackward(given.slower, help.rest_speed, floor_bar) * splat(by_faster);
        inline for (0..3) |axis| {
            const lifted: f32 = help.lifts_share * pull_bar[2];
            const way_bar: f32 = if (axis == 2) lifted * by_way else away_bar[axis];
            const speed_bar: f32 = if (axis == 2) lifted * by_faster else slower_bar[axis];
            // The way to his leader is as much shorter as he is further on.
            out_position_bar[axis] -= way_bar;
            out_velocity_bar[axis] -= dt * way_bar + speed_bar;
            const turned_by_way: f32 = rbt.stableSpringAccelToward(1, 0, 0, help.turning_frequency, 1, dt);
            const turned_by_speed: f32 = rbt.stableSpringAccelToward(0, 1, 0, help.turning_frequency, 1, dt);
            error_bar.numbers[axis] = turned_by_way * turn_bar[axis];
            out_velocity_bar[3 + axis] += turned_by_speed * turn_bar[axis];
        }
        var turned_away: rbt.JointVelocity = .{};
        inline for (0..3) |axis| {
            turned_away.numbers[axis] = given.turned_away[axis];
        }
        const lanes: rbt.ServoErrorLanes = rbt.servoErrorBackwardOf(.ball, turned_away, error_bar, .{});
        inline for (0..3) |axis| {
            out_position_bar[3 + axis] += lanes.positions.numbers[axis];
        }
    }
};

/// The reference's velocity over frames `f` -> `f + 1` - `rbt.differentiatePos`, the tangent difference
/// `resetToFrame` launches with (a rotation's rate is a quaternion logarithm, not a subtraction). Zero at the
/// clip's end. The velocity a body should END a step with to land on `f + 1`: semi-implicit Euler moves it by its
/// NEW velocity. One definition for every servo (the fleet's, `robot_geno.ServoRun`'s).
pub fn referenceVelocity(
    m: *const rbt.Model,
    clip: *const dance.Clip,
    f: usize,
    out: []f32,
) void {
    if (f + 1 >= clip.frame_count) {
        @memset(out, 0.0);
        return;
    }
    const root_len: usize = clip.nq - m.coordinate_count;
    rbt.differentiatePos(m, out, clip.pose(f)[root_len..], clip.pose(f + 1)[root_len..], clip.frame_time);
}

/// The helping hand, when `gains.assist` asks for one: the root's rows of full-body inverse
/// dynamics, `M a + c`, with the root given a spring toward the reference like every joint - the
/// external wrench that would hold it there - scaled by `assist` into `out`'s root rows.
///
/// Only called with assist > 0, so the unassisted path is untouched to the bit. `scratch` holds the
/// velocity-space error toward the target (the root's six entries included), `accel_scratch` the
/// joints' spring accelerations; `dense` is overwritten with the mass matrix.
fn rootAssist(
    m: *const rbt.Model,
    d: *rbt.Data,
    gains: Gains,
    dt: f32,
    scratch: []const f32,
    accel_scratch: []f32,
    dense: []f32,
    out: []f32,
) void {
    const root: usize = rootDofs(m);
    for (0..root) |k| {
        const want: f32 = rmx.stableSpringAccel(scratch[k], d.joint_velocities[k], gains.frequency, gains.damping, dt);
        accel_scratch[k] = clamp(want, -gains.max_acceleration, gains.max_acceleration);
    }
    rbt.massMatrixDense(m, d, dense);
    for (0..root) |row| {
        var wrench: f32 = d.bias_joint_forces[row];
        for (0..m.dof_count) |col| {
            wrench += dense[row * m.dof_count + col] * accel_scratch[col];
        }
        out[row] = gains.assist * wrench;
    }
}

/// `pdTorques` with VELOCITY FEEDFORWARD when `target_velocity` is given (`m.dof_count` long, the velocity the body
/// should END the step with - for a target at clip frame g, the difference g-1 -> g, since semi-implicit
/// Euler moves a body by its new velocity and that is the one that lands exactly on g): each joint's
/// spring damps toward the reference's velocity instead of zero (`rmx.stableSpringAccelToward`). A servo
/// that follows MOTION should not brake it: damping toward zero treats every moving joint as an error. With
/// `null` it is `pdTorques` to the bit - the zero-velocity spring (DReCon's; SuperTrack's paper used target
/// velocities in PhysX and zero elsewhere, with similar results - see `Gains.velocity_feedforward`).
pub fn pdTorquesToward(
    m: *const rbt.Model,
    d: *rbt.Data,
    target: []const f32,
    target_velocity: ?[]const f32,
    gains: Gains,
    limbs: ?rbt.LimbStiffness,
    dt: f32,
    accel_scratch: []f32,
    scratch: []f32,
    dense: []f32,
    full: []f32,
    out: []f32,
) void {
    // The servo's law is robot.zig's (`rbt.servoTorques`), the one robotgpu's kernels run - each limb's spring at its
    // own stiffness where `limbs` gives one; the root's assist is the CPU tracker's own.
    rbt.servoTorques(m, d, target, target_velocity, gains.law(), limbs, dt, accel_scratch, scratch, dense, full, out);
    const has_free_root: bool = rootDofs(m) > 0;
    if (has_free_root and gains.assist > 0.0) {
        rootAssist(m, d, gains, dt, scratch, accel_scratch, dense, out);
    }
}

/// The torques that drive the robot toward `target` - the law the policy acts through.
///
/// It is a spring, and a spring alone: no feedforward, no knowledge of where the reference is
/// going next, only "you are here, you should be there". What the policy adds on top of that is
/// the whole point of the offsets.
///
/// Two steps, and the second one matters more than it looks. First, the acceleration a critically
/// damped spring asks for, evaluated at the END of the step (`robot_maximal.stableSpringAccel`)
/// rather than the start, because an explicit spring stiffer than about 8 Hz explodes at 60 Hz and
/// 20 Hz is where a character servo wants to be. Then the torque that actually PRODUCES that
/// acceleration, through the model - inverse dynamics, or its floating-base cousin when the root
/// is free, since a policy cannot push on the world.
///
/// The obvious shortcut - scale the acceleration by the mass matrix's DIAGONAL and call it a PD
/// gain - does not work here, and fails in an interesting way: for a chain, a given torque buys
/// MORE acceleration than the diagonal predicts, so the damping the spring asked to apply
/// implicitly gets applied explicitly and amplified. At 20 Hz with a 60 Hz step that is
/// unconditionally unstable; measured on a walking clip, the robot passes 100 rad/s within twenty
/// frames. A game engine's per-joint PD avoids this with Tan's stable PD, which solves with the
/// mass matrix anyway - so we may as well use the one the simulator already computes.
///
/// `d` must be forward-current with `rbt.biasForce` already called. `scratch` is `m.dof_count`, `dense`
/// is `m.dof_count * m.dof_count`, `full` is `m.dof_count` (both are only touched when the root is free).
pub fn pdTorques(
    m: *const rbt.Model,
    d: *rbt.Data,
    target: []const f32,
    gains: Gains,
    dt: f32,
    accel_scratch: []f32,
    scratch: []f32,
    dense: []f32,
    full: []f32,
    out: []f32,
) void {
    pdTorquesToward(m, d, target, null, gains, null, dt, accel_scratch, scratch, dense, full, out);
}

// ------------------------------------------------------------------------------------------------------------------
// HOW WELL A CHARACTER TRACKS: the tracking error and the rewards (robot.zig's, the device's same definitions),
// SuperMimic's tracking, and the quality a judge reports (`QualityStep`, `QualitySums`).
// ------------------------------------------------------------------------------------------------------------------

/// THE TRACKER's JUDGEMENT, in robot.zig so the device judges with the same definition: the tracking error, the
/// rewards, SuperMimic's terms and the termination rule (robot.zig's section "THE TRACKER's JUDGEMENT"), each body
/// read through `rbt.BodySlices` - a `State`'s slices.
pub const TrackingError = rbt.TrackingError;
pub const contact_band = rbt.contact_band;
pub const RewardWeights = rbt.RewardWeights;
pub const reward = rbt.reward;
pub const SuperMimicScales = rbt.SuperMimicScales;
pub const SuperMimicTracking = rbt.SuperMimicTracking;
pub const superMimicActionRate = rbt.superMimicActionRate;
pub const superMimicJointLimitExcess = rbt.superMimicJointLimitExcess;
pub const Termination = rbt.Termination;
pub const terminated = rbt.terminated;
const angleBetween = rbt.angleBetween;

/// A `State` as the judgement reads bodies.
pub fn bodiesOf(state: State) rbt.BodySlices {
    const slices: rbt.BodySlices = .{
        .positions = state.positions,
        .rotations = state.rotations,
        .velocities = state.velocities,
        .angular_velocities = state.angular,
        .lowest_points = state.lowest,
    };
    return slices;
}

/// The tracking error of `sim` against `reference` (`rbt.trackingErrorOver`), with the head's height where `head`
/// names it, and SuperMimic's tilt read along the root's up axis `root_up` (`rbt.rootUpAxis`, a fleet's `root_up`).
pub fn trackingErrorWithHead(
    sim: State,
    reference: State,
    root: usize,
    head: ?usize,
    root_up: Vec,
) TrackingError {
    return rbt.trackingErrorOver(rbt.BodySlices, bodiesOf(sim), bodiesOf(reference), root, head, root_up);
}

/// SuperMimic's tracking reward of `sim` against `reference` (`rbt.superMimicTrackingOver`).
pub fn superMimicTracking(
    sim: State,
    reference: State,
    root: usize,
    scales: SuperMimicScales,
) SuperMimicTracking {
    return rbt.superMimicTrackingOver(rbt.BodySlices, bodiesOf(sim), bodiesOf(reference), root, scales);
}

/// HOW TRACKING QUALITY IS JUDGED - BlinkMimic's measures (its `tools/eval_metrics.py`), on our robot's geometry.
/// BlinkMimic counts its robot's ankle link as touching the floor when the link's origin is within 12 mm of its
/// flat-foot height; we read each foot body's own lowest point (`State.lowest`), so the same 12 mm is measured from
/// the floor itself, whatever the robot's feet.
pub const QualityRule = struct {
    /// A foot body touches the floor while its lowest point is below this height, in m.
    contact_height: f32 = 0.012,
};

/// ONE DECISION's TRACKING QUALITY for one character (`measureQuality`), the character and its reference after the
/// decision. The feet are the task's floor-touching bodies (`Task.contact_exempt`).
pub const QualityStep = struct {
    /// SuperMimic's errors: the bodies' re-anchored positions (m^2) and rotations (rad^2), the mean over the bodies;
    /// the root's distance from the reference's (m), drift and all.
    body_position_error: f32 = 0,
    body_rotation_error: f32 = 0,
    root_distance: f32 = 0,
    /// The joints' mean error, in radians: a hinge's angle difference, a ball's angle between the two rotations.
    joint_error: f32 = 0,
    /// The foot bodies looked at, and those whose contact - touching the floor, or not - is the reference's.
    feet: u32 = 0,
    contacts_agreeing: u32 = 0,
    /// The feet touching the floor, and their horizontal speeds summed (m/s): a foot that slides while it stands.
    /// The same for the reference, whose own slip - from its capture and retargeting - is the floor no policy can
    /// be asked to go below.
    contacts: u32 = 0,
    slip_speed_sum: f32 = 0,
    reference_contacts: u32 = 0,
    reference_slip_speed_sum: f32 = 0,
    /// How deep the feet are below the floor, in m: the mean over the feet of each one's depth, 0 above it.
    penetration: f32 = 0,
};

/// THE QUALITY OF ONE DECISION (`QualityStep`) but its joints' (`jointError`): `sim` and `reference` whole-body
/// states after it - `sim` read before any body is exempted from contact, so its feet's lowest points are their own -
/// the feet as the task's floor-touching bodies (`feet`, one flag a body), and the rule.
pub fn measureQuality(
    sim: State,
    reference: State,
    root: usize,
    feet: []const bool,
    rule: QualityRule,
) QualityStep {
    const scales: SuperMimicScales = .{};
    const tracking: SuperMimicTracking = superMimicTracking(sim, reference, root, scales);
    var step: QualityStep = .{
        .body_position_error = tracking.body_position_error,
        .body_rotation_error = tracking.body_rotation_error,
        .root_distance = @sqrt(tracking.root_position_error),
    };
    // The feet.
    var penetration_sum: f32 = 0;
    for (feet, 0..) |is_foot, body| {
        if (!is_foot) {
            continue;
        }
        step.feet += 1;
        const touches: bool = sim.lowest[body] < rule.contact_height;
        const reference_touches: bool = reference.lowest[body] < rule.contact_height;
        step.contacts_agreeing += @intFromBool(touches == reference_touches);
        if (touches) {
            const velocity: Vec = sim.velocities[body];
            step.contacts += 1;
            step.slip_speed_sum += @sqrt(velocity[0] * velocity[0] + velocity[1] * velocity[1]);
        }
        if (reference_touches) {
            const reference_velocity: Vec = reference.velocities[body];
            step.reference_contacts += 1;
            const reference_speed_squared: f32 =
                reference_velocity[0] * reference_velocity[0] + reference_velocity[1] * reference_velocity[1];
            step.reference_slip_speed_sum += @sqrt(reference_speed_squared);
        }
        penetration_sum += @max(-sim.lowest[body], 0);
    }
    step.penetration = penetration_sum / _f32(@max(step.feet, 1));
    return step;
}

/// THE JOINTS' MEAN ERROR, in radians, over every joint but the free root: a hinge's angle difference (a slide's
/// distance, in m), a ball's angle between its rotation and the reference's.
pub fn jointError(
    m: *const rbt.Model,
    joint_positions: []const f32,
    reference_joint_positions: []const f32,
) f32 {
    var joint_error_sum: f32 = 0;
    var joints_measured: u32 = 0;
    for (0..m.joint_count) |joint| {
        const first: usize = m.joint_first_coordinate[joint];
        const joint_error: f32 = switch (m.joint_type[joint]) {
            .free => continue,
            .ball => ball: {
                const own: Quat = joint_positions[first..][0..4].*;
                const wanted: Quat = reference_joint_positions[first..][0..4].*;
                break :ball angleBetween(own, wanted);
            },
            .hinge, .slide => @abs(joint_positions[first] - reference_joint_positions[first]),
        };
        joint_error_sum += joint_error;
        joints_measured += 1;
    }
    return joint_error_sum / _f32(@max(joints_measured, 1));
}

/// Degrees in a radian, for the quality's reports.
const degrees_per_radian: f64 = 180.0 / pi;

/// A JUDGEMENT's TRACKING QUALITY: its decisions' `QualityStep`s summed, over every start's first episode while it
/// lasted - and the means BlinkMimic reports, in its units.
pub const QualitySums = struct {
    steps: usize = 0,
    body_position_error_sum: f64 = 0,
    body_rotation_error_sum: f64 = 0,
    root_distance_sum: f64 = 0,
    joint_error_sum: f64 = 0,
    foot_steps: usize = 0,
    contacts_agreeing: usize = 0,
    contacts: usize = 0,
    slip_speed_sum: f64 = 0,
    reference_contacts: usize = 0,
    reference_slip_speed_sum: f64 = 0,
    penetration_sum: f64 = 0,

    pub fn add(sums: *QualitySums, step: QualityStep) void {
        sums.steps += 1;
        sums.body_position_error_sum += step.body_position_error;
        sums.body_rotation_error_sum += step.body_rotation_error;
        sums.root_distance_sum += step.root_distance;
        sums.joint_error_sum += step.joint_error;
        sums.foot_steps += step.feet;
        sums.contacts_agreeing += step.contacts_agreeing;
        sums.contacts += step.contacts;
        sums.slip_speed_sum += step.slip_speed_sum;
        sums.reference_contacts += step.reference_contacts;
        sums.reference_slip_speed_sum += step.reference_slip_speed_sum;
        sums.penetration_sum += step.penetration;
    }

    /// The bodies' position error, the root mean square over the decisions, in cm.
    pub fn bodyPositionCm(sums: QualitySums) f32 {
        return @floatCast(100 * @sqrt(sums.body_position_error_sum / _f64(@max(sums.steps, 1))));
    }

    /// The bodies' rotation error, the root mean square over the decisions, in degrees.
    pub fn bodyRotationDegrees(sums: QualitySums) f32 {
        return @floatCast(degrees_per_radian * @sqrt(sums.body_rotation_error_sum / _f64(@max(sums.steps, 1))));
    }

    /// The root's mean distance from the reference's, in cm.
    pub fn rootDistanceCm(sums: QualitySums) f32 {
        return @floatCast(100 * sums.root_distance_sum / _f64(@max(sums.steps, 1)));
    }

    /// The joints' mean error, in degrees.
    pub fn jointDegrees(sums: QualitySums) f32 {
        return @floatCast(degrees_per_radian * sums.joint_error_sum / _f64(@max(sums.steps, 1)));
    }

    /// The feet's mean horizontal speed while touching the floor, in cm/s.
    pub fn footSlipCmPerSecond(sums: QualitySums) f32 {
        return @floatCast(100 * sums.slip_speed_sum / _f64(@max(sums.contacts, 1)));
    }

    /// The reference's own foot slip, in cm/s.
    pub fn referenceFootSlipCmPerSecond(sums: QualitySums) f32 {
        return @floatCast(100 * sums.reference_slip_speed_sum / _f64(@max(sums.reference_contacts, 1)));
    }

    /// The share of feet, decision by decision, touching the floor exactly when the reference's do.
    pub fn contactAgreement(sums: QualitySums) f32 {
        return _f32(sums.contacts_agreeing) / _f32(@max(sums.foot_steps, 1));
    }

    /// The feet's mean depth below the floor, in mm.
    pub fn penetrationMm(sums: QualitySums) f32 {
        return @floatCast(1000 * sums.penetration_sum / _f64(@max(sums.steps, 1)));
    }
};

/// Measure one against the other. Both states are whole-body states in world space (`stateOf`);
/// `root` is the character's root body, its up axis taken as its own z - a judge of a robot whose root is up along
/// another axis, Geno's, asks `trackingErrorWithHead` with the fleet's `root_up`.
pub fn trackingError(sim: State, reference: State, root: usize) TrackingError {
    const root_up_z: Vec = vec(0, 0, 1);
    return trackingErrorWithHead(sim, reference, root, null, root_up_z);
}

// ------------------------------------------------------------------------------------------------------------------
// AN EPISODE's START AND END: the start pushed off its reference (`StartNoise`, `perturbStart`), how an episode ends
// (`End`), and a character put on its clip at a frame (`resetToFrame`).
// ------------------------------------------------------------------------------------------------------------------

/// PERTURBED STARTS (DReCon randomised its starts): how far an episode's first state is pushed off the reference.
/// Zero is the reference itself.
pub const StartNoise = struct {
    /// Radians: every non-root joint turned by a random rotation vector, this spread per axis.
    pose: f32 = 0.0,
    /// m/s: a kick to the root, this spread per horizontal axis (a random direction and size).
    velocity: f32 = 0.0,
};

/// WHERE A START's NOISE COMES FROM (`perturbStart`): its `index`th standard normal number - counter-based (`drawn`:
/// the fleet's, and the device's, the start's own draws) or a stream (`stream`: robot_geno's planners, bit for bit as
/// before; the index unused).
pub const NoiseSource = union(enum) {
    drawn: struct { seed: u32, world: u32, episode: u32 },
    stream: Random,

    /// The source's `index`th standard normal number.
    pub fn normal(source: NoiseSource, index: u32) f32 {
        switch (source) {
            .drawn => |drawn| return rbt.drawNormal(drawn.seed, drawn.world, drawn.episode, .start_noise, index),
            .stream => |random| return random.floatNorm(f32),
        }
    }
};

/// Push a state off its reference by `noise`, then rest it on the floor again - a perturbed pose must not start
/// inside the ground. The pose goes through the model's own `integratePos` (the path `applyAction` turns offsets
/// by); the kick lands on the root's linear velocity, x and y (z is up). With no noise it does nothing at all and
/// draws no random numbers, so a fleet without noise behaves bit for bit as before. It rests `clearance` above the
/// floor afterwards (the task's `rest_clearance`, as the device's rest after noise). Its normal numbers from `source`:
/// each actuated dof's turn its dof's index, the two kicks the next two. `scratch`: at least nv long.
pub fn perturbStart(
    m: *const rbt.Model,
    d: *rbt.Data,
    noise: StartNoise,
    source: NoiseSource,
    clearance: f32,
    scratch: []f32,
) void {
    if (noise.pose == 0.0 and noise.velocity == 0.0) {
        return;
    }
    const turns: []f32 = scratch[0..m.dof_count];
    @memset(turns, 0.0);
    if (noise.pose > 0.0) {
        for (turns[rootDofs(m)..], rootDofs(m)..) |*turn, dof| {
            turn.* = noise.pose * source.normal(@intCast(dof));
        }
        rbt.integratePos(m, d.joint_positions, turns, 1.0);
    }
    if (noise.velocity > 0.0) {
        const kicks_at: u32 = @intCast(m.dof_count);
        d.joint_velocities[0] += noise.velocity * source.normal(kicks_at);
        d.joint_velocities[1] += noise.velocity * source.normal(kicks_at + 1);
    }
    // The turned pose's kinematics first: the rest measures the lowest point from the bodies' and geoms' frames,
    // which the turns have moved - resting on the old frames would leave a turned foot in the floor, or lift too far.
    d.stage = .stale;
    rbt.forward(m, d);
    _ = rbt.restOnFloor(m, d, clearance);
    rbt.forward(m, d);
}

/// How an episode ended: its reference LOST (a failure - no future), the step CAP reached, or its CLIP ran
/// out (both cut short - a future the episode would have had), or its AFTERMATH over: the reference was lost some
/// steps before, and the character lived on through its fall (`Fleet.Options.aftermath_steps`) until now - a failure
/// that is over, and an episode cut, since the steps after the loss are in the data.
pub const End = enum { lost, cap, clip_end, aftermath };

/// Put the simulation exactly on the clip at `frame` - the pose, and the velocity the clip has
/// there.
///
/// This is reference-state initialisation: episodes start at a random frame rather than always at
/// the beginning, so a learner sees the middle of a run and the middle of a fall as often as it
/// sees a standing start, instead of having to survive everything before them first. The velocity
/// is the backward difference into `frame`, which is the velocity the discrete trajectory actually
/// has there (the same argument as the servo's) - so frame 0 starts at frame 1 instead, there being
/// nothing before it to difference against.
pub fn resetToFrame(
    m: *const rbt.Model,
    d: *rbt.Data,
    clip: *const dance.Clip,
    frame: usize,
) void {
    const at: usize = @max(frame, 1);
    const root_len: usize = clip.nq - m.coordinate_count;
    d.reset(m);
    @memcpy(d.joint_positions, clip.pose(at)[root_len..]);
    rbt.differentiatePos(
        m,
        d.joint_velocities,
        clip.pose(at - 1)[root_len..],
        clip.pose(at)[root_len..],
        clip.frame_time,
    );
    d.stage = .stale;
    rbt.forward(m, d);
}

// ------------------------------------------------------------------------------------------------------------------
// THE REPLAY AND ITS BOOKS: every character's records in a ring (`Replay`), the windows drawn from it, the planners'
// labels (`LabelBooks`), and the books kept for records stored on a device (`KeptBooks`).
// ------------------------------------------------------------------------------------------------------------------

/// Where a window drawn from a `Replay` may start (`Replay.sampleWindowStarting`).
pub const WindowStart = enum {
    /// Anywhere in a segment - the world model's windows: it learns from every step, falls included.
    anywhere,
    /// Only on a step taken before its episode lost the reference - a pathwise policy loss's windows, which start
    /// where tracking still means something (they may run on into the loss).
    before_loss,
    /// Only on a step taken AFTER its episode lost the reference - inside an aftermath, where a character with returns
    /// on (`Fleet.Options.return_steps`) is on its way back to a reference still running: the policy's windows over
    /// returns.
    after_loss,
};

/// WHAT WAS APPLIED JUST BEFORE A RECORD (`Replay.Books.appliedBeforeAt`): rest - every episode opens from it - or the
/// action recorded one step earlier.
pub const AppliedBefore = enum { rest, previous_record };

/// WHERE A RECORD's REFERENCE STOOD (`Replay.appendStep`): its clip, its frame and its playhead, and its motion's
/// placement and its blend - none, at a clip's own place and outside a blend.
pub const RecordedReference = struct {
    clip: u16,
    frame: u32,
    playhead: rbt.ReferencePlayhead,
    placement: rbt.ReferencePlacement = .{},
    blend: rbt.ReferenceBlend = .{},
};

/// Experience, kept per environment in a ring: what the simulator was, what was done to it, and
/// which stretch of unbroken motion it belongs to.
///
/// What goes in is the simulator's OWN state - a pose and a velocity - rather than the body-space
/// features a network eventually sees. Two reasons: it is half the memory, and it cannot disagree
/// with the model, because forward kinematics reconstructs the rest on the way out. What a learner
/// wants is windows: eight frames for a world model, thirty-two for a policy, and every frame in
/// one has to follow from the one before it.
///
/// Which is what `segment` is for. It changes at every reset and at every shove - anywhere the
/// motion was interrupted by something no model could have predicted from the state - and
/// `sampleWindow` only ever returns frames that share one. Without that a world model spends part
/// of its capacity trying to predict teleports, and a policy trains through them.
pub const Replay = struct {
    gpa: Allocator,
    envs: usize,
    capacity: usize,
    nq: usize,
    nv: usize,
    action_width: usize,
    poses: []f32,
    velocities: []f32,
    actions: []f32,
    /// The reference frame each record was tracking, so the target can be looked up again - and
    /// WHICH CLIP that frame belongs to, because a ring outlives episodes and an environment picks
    /// a new clip every time it restarts. Without it, a window older than the last restart would be
    /// rebuilt against whatever clip the environment happens to be on now.
    frames: []u32,
    clips: []u16,
    /// Each record's reference PLAYHEAD (`rbt.ReferencePlayhead`) - where its reference stood and the speed it played
    /// at, which a learner's record carries (`robot_latent_kit`'s `buildStepRecords`) and reads its reference between
    /// two rows from.
    playheads: []rbt.ReferencePlayhead,
    /// Each record's reference PLACEMENT and BLEND (`rbt.ReferencePlacement`, `rbt.ReferenceBlend`): where its motion's
    /// clip was placed in the world, and the motion it was leaving, if it was blending.
    placements: []rbt.ReferencePlacement,
    blends: []rbt.ReferenceBlend,
    segments: []u32,
    /// How far into its EPISODE each record's step was - 0 on an episode's first step - or null for a record that
    /// is not a step of a rollout at all (a teacher's label, a probe's state: `append`). The segment cannot stand in
    /// for it: a segment ends at a SHOVE as well as at a restart, and a shove ends neither the episode nor what the
    /// controller is applying. This can say what was being applied before a record: rest on an episode's first
    /// step, otherwise the action recorded one step earlier, shove or no shove.
    episode_steps: []?u32,
    /// Whether each record's step came AFTER its episode lost the reference - in the aftermath its fleet lets a lost
    /// character live through (`Fleet.Options.aftermath_steps`). A world model learns from these rows (how a body falls
    /// is knowledge); a pathwise policy loss does not start a window on one (`WindowStart.before_loss`): its tracking
    /// gradients through a fall saturate to nothing.
    after_loss: []bool,
    /// How many records this environment has ever written. The ring holds the last `capacity`.
    written: []u64,

    /// `envs` rings of `capacity` records each, every record an action of `action_width` numbers (its fleet's,
    /// `actionWidth`) beside the model's pose and velocity.
    pub fn init(
        gpa: Allocator,
        m: *const rbt.Model,
        envs: usize,
        capacity: usize,
        action_width: usize,
    ) !Replay {
        assertf(envs > 0 and capacity > 1, @src(), "{d} environments of {d} records makes no ring", .{
            envs,
            capacity,
        });
        const slots: usize = envs * capacity;
        const poses: []f32 = try gpa.alloc(f32, slots * m.coordinate_count);
        errdefer gpa.free(poses);
        const velocities: []f32 = try gpa.alloc(f32, slots * m.dof_count);
        errdefer gpa.free(velocities);
        const actions: []f32 = try gpa.alloc(f32, slots * action_width);
        errdefer gpa.free(actions);
        const frames: []u32 = try gpa.alloc(u32, slots);
        errdefer gpa.free(frames);
        const clips: []u16 = try gpa.alloc(u16, slots);
        errdefer gpa.free(clips);
        const playheads: []rbt.ReferencePlayhead = try gpa.alloc(rbt.ReferencePlayhead, slots);
        errdefer gpa.free(playheads);
        const placements: []rbt.ReferencePlacement = try gpa.alloc(rbt.ReferencePlacement, slots);
        errdefer gpa.free(placements);
        const blends: []rbt.ReferenceBlend = try gpa.alloc(rbt.ReferenceBlend, slots);
        errdefer gpa.free(blends);
        const segments: []u32 = try gpa.alloc(u32, slots);
        errdefer gpa.free(segments);
        const episode_steps: []?u32 = try gpa.alloc(?u32, slots);
        errdefer gpa.free(episode_steps);
        const after_loss: []bool = try gpa.alloc(bool, slots);
        errdefer gpa.free(after_loss);
        @memset(after_loss, false);
        const written: []u64 = try gpa.alloc(u64, envs);
        @memset(written, 0);
        return .{
            .gpa = gpa,
            .envs = envs,
            .capacity = capacity,
            .nq = m.coordinate_count,
            .nv = m.dof_count,
            .action_width = action_width,
            .poses = poses,
            .velocities = velocities,
            .actions = actions,
            .frames = frames,
            .clips = clips,
            .playheads = playheads,
            .placements = placements,
            .blends = blends,
            .segments = segments,
            .episode_steps = episode_steps,
            .after_loss = after_loss,
            .written = written,
        };
    }

    pub fn deinit(self: *Replay) void {
        self.gpa.free(self.poses);
        self.gpa.free(self.velocities);
        self.gpa.free(self.actions);
        self.gpa.free(self.frames);
        self.gpa.free(self.clips);
        self.gpa.free(self.playheads);
        self.gpa.free(self.placements);
        self.gpa.free(self.blends);
        self.gpa.free(self.segments);
        self.gpa.free(self.episode_steps);
        self.gpa.free(self.after_loss);
        self.gpa.free(self.written);
    }

    fn slot(self: Replay, env: usize, index: u64) usize {
        return self.books().slot(env, index);
    }

    /// THE REPLAY's BOOKS: what drawing a window reads of the rings - per record its segment, its step in its episode
    /// and whether that step came after the loss, per environment how many records it has written - as a view of
    /// slices, owning nothing. A replay's books are its own fields (`books`). A learner whose records are kept on a
    /// device keeps the same arrays on the host, advanced from what the device reports at each decision, and draws
    /// its windows by this same rule (`sampleWindowStarting`), so the two cannot draw differently.
    pub const Books = struct {
        envs: usize,
        capacity: usize,
        segments: []const u32,
        episode_steps: []const ?u32,
        after_loss: []const bool,
        written: []const u64,
        /// Per record, the reference frame it tracks and its clip - and each clip's frames, which the learner drawing
        /// starts gives (`sampleStart`): how much of its clip follows a record. Empty: no start can be drawn.
        frames: []const u32 = &.{},
        clips: []const u16 = &.{},
        clip_frames: []const u32 = &.{},

        /// Where environment `env`'s record `index` sits: its ring, then the record's place in it.
        pub fn slot(view: Books, env: usize, index: u64) usize {
            const place_in_ring: usize = @intCast(index % view.capacity);
            return env * view.capacity + place_in_ring;
        }

        pub fn segmentAt(view: Books, env: usize, index: u64) u32 {
            return view.segments[view.slot(env, index)];
        }

        /// WHETHER environment `env`'s record `index` CONTINUES THE RECORD BEFORE IT: the two in one segment - no
        /// restart and no push between them - so the step from one to the other is one transition of the simulation
        /// alone, which a world model can be taught. False for an environment's first record, and when the books no
        /// longer hold the record before.
        pub fn continuesAt(view: Books, env: usize, index: u64) bool {
            if (index == 0) {
                return false;
            }
            const ring_capacity: u64 = @intCast(view.capacity);
            const oldest_held: u64 = view.written[env] -| ring_capacity;
            const previous_index: u64 = index - 1;
            if (previous_index < oldest_held) {
                return false;
            }
            return view.segmentAt(env, previous_index) == view.segmentAt(env, index);
        }

        /// Whether the record's step came after its episode lost the reference.
        pub fn afterLossAt(view: Books, env: usize, index: u64) bool {
            return view.after_loss[view.slot(env, index)];
        }

        /// WHAT WAS APPLIED JUST BEFORE environment `env`'s record `index` - what a window starting there blends its
        /// first decision into, and what a policy that sees its applied action reads first:
        ///
        ///     rest              the record is its episode's first step: every episode opens from rest
        ///     previous_record   any later step: the action recorded one step earlier - ACROSS A PUSH TOO, which
        ///                       ends a segment but never an episode, so what the controller applies carries
        ///                       straight through it
        ///     null              the books cannot say: the record is no step of a rollout (`Replay.append`), or the
        ///                       record before it has left the ring
        ///
        /// The CPU learner's rule (robot_latent's `Learner.appliedBefore`), on the books. Where a window's records
        /// live in a ring of their own - a learner's on a device - that ring must hold the record before as well.
        pub fn appliedBeforeAt(view: Books, env: usize, index: u64) ?AppliedBefore {
            const episode_step: u32 = view.episode_steps[view.slot(env, index)] orelse return null;
            if (episode_step == 0) {
                return .rest;
            }
            const ring_capacity: u64 = @intCast(view.capacity);
            const oldest_held: u64 = view.written[env] -| ring_capacity;
            const previous_held: bool = index > oldest_held;
            if (!previous_held) {
                return null;
            }
            return .previous_record;
        }

        /// A window of `steps` transitions, its first record chosen as `start` says: anywhere in a segment, or only
        /// on a step taken before (or after) its episode lost the reference - or null.
        ///
        /// REJECTION SAMPLING. A candidate is drawn - a character uniformly, then a first record uniformly among
        /// those its ring still holds - and kept only if it is a window at all (every record in one segment) and
        /// starts where `start` allows; otherwise another is drawn. Keeping only the draws that pass a test, from a
        /// uniform draw, gives a uniform draw over the candidates that pass it: every acceptable window of a
        /// character stays equally likely. It also makes the rules agree exactly when no record follows a loss (a
        /// fleet with no aftermath): no draw is ever rejected for where it starts, so all consume the random stream
        /// identically and return the same windows. After 64 rejected draws the books are taken to have no window to
        /// give (null), which happens only while the rings are nearly empty.
        pub fn sampleWindowStarting(
            view: Books,
            random: Random,
            steps: usize,
            start: WindowStart,
        ) ?Window {
            assertf(steps > 0, @src(), "a window of no transitions is not a window", .{});
            // A window of `steps` transitions spans steps + 1 records: each step's state, and the one it led to.
            const records_per_window: usize = steps + 1;
            const most_draws: usize = 64;
            for (0..most_draws) |_| {
                const env: usize = random.uintLessThan(usize, view.envs);
                const records_written: u64 = view.written[env];
                if (records_written < records_per_window) {
                    continue;
                }
                // The ring holds the newest `capacity` records; a window must start late enough to lie inside it
                // and early enough to end at the newest record or before.
                const ring_capacity: u64 = @intCast(view.capacity);
                const oldest_held: u64 = records_written -| ring_capacity;
                const newest_start: u64 = records_written - records_per_window;
                if (newest_start < oldest_held) {
                    continue;
                }
                const start_choices: u64 = newest_start - oldest_held + 1;
                const first_record: u64 = oldest_held + random.uintLessThan(u64, start_choices);
                const last_record: u64 = first_record + records_per_window - 1;
                // One segment from the first record to the last: no reset and no push inside the window.
                const is_unbroken: bool = view.segmentAt(env, first_record) == view.segmentAt(env, last_record);
                if (!is_unbroken) {
                    continue;
                }
                const starts_after_loss: bool = view.afterLossAt(env, first_record);
                if (start == .before_loss and starts_after_loss) {
                    continue;
                }
                if (start == .after_loss and !starts_after_loss) {
                    continue;
                }
                return .{ .env = env, .first = first_record, .steps = steps };
            }
            return null;
        }

        /// A WINDOW ACROSS A CUT, XMimic's (`sample_windows`): `steps` transitions from any record the books hold,
        /// wherever its segment ends, each transition counted while it stays in the first record's segment - no reset
        /// and no push before it - or null. A world model's loss counts each window's first `counted_steps` and none
        /// after (`Window.counted_steps`), so every transition of an episode, its last ones included, is learned in
        /// as many windows as any other, at every open-loop depth; drawn inside one segment
        /// (`sampleWindowStarting`), an episode's last transition is in one window only, at the window's last step.
        ///
        ///     records     r    r+1   r+2   r+3   r+4   ...         segment s to r+2, a reset, then s'
        ///     transition    0     1     2     3     ...
        ///     counted       yes   yes   no    no                   2 of a window's steps
        ///
        /// A fall's last transition, into the fallen state, is in its segment - the character lives a decision on
        /// after its fall, the fallen state its episode's last record (`lab.SuperTrackLearner.aftermath_steps`) - so
        /// the window counts it. A record that ends its segment begins no transition of it, and no window. REJECTION
        /// SAMPLING as `sampleWindowStarting`: a character uniformly, then a first record uniformly among those its
        /// ring holds with the window's records after it, kept when its first transition counts - every transition of
        /// the books an equally likely first one; null after 64 rejected draws.
        pub fn sampleWindowAcrossCuts(
            view: Books,
            random: Random,
            steps: usize,
        ) ?Window {
            assertf(steps > 0, @src(), "a window of no transitions is not a window", .{});
            const records_per_window: usize = steps + 1;
            const most_draws: usize = 64;
            for (0..most_draws) |_| {
                const env: usize = random.uintLessThan(usize, view.envs);
                const records_written: u64 = view.written[env];
                if (records_written < records_per_window) {
                    continue;
                }
                const ring_capacity: u64 = @intCast(view.capacity);
                const oldest_held: u64 = records_written -| ring_capacity;
                const newest_start: u64 = records_written - records_per_window;
                if (newest_start < oldest_held) {
                    continue;
                }
                const start_choices: u64 = newest_start - oldest_held + 1;
                const first_record: u64 = oldest_held + random.uintLessThan(u64, start_choices);
                const counted_steps: usize = view.stepsInSegment(env, first_record, steps);
                if (counted_steps == 0) {
                    continue;
                }
                const window: Window = .{
                    .env = env,
                    .first = first_record,
                    .steps = steps,
                    .counted_steps = counted_steps,
                };
                return window;
            }
            return null;
        }

        /// How many of the `steps` transitions from environment `env`'s record `first` stay in that record's
        /// segment: the first transition whose record after it begins another segment ends the count. A segment id
        /// only ever increases, so once a record is past the first's segment every later one is too.
        pub fn stepsInSegment(view: Books, env: usize, first: u64, steps: usize) usize {
            const first_segment: u32 = view.segmentAt(env, first);
            for (0..steps) |step| {
                const record_after: u64 = first + step + 1;
                if (view.segmentAt(env, record_after) != first_segment) {
                    return step;
                }
            }
            return steps;
        }

        /// THE FRAMES OF ITS CLIP AFTER environment `env`'s record `index` - its clip's last frame less its own - or
        /// null where the books hold no frames or clips (`frames`, `clip_frames`).
        pub fn framesLeftAt(view: Books, env: usize, index: u64) ?u32 {
            const knows_frames: bool = view.frames.len > 0 and view.clips.len > 0 and view.clip_frames.len > 0;
            if (!knows_frames) {
                return null;
            }
            const record_slot: usize = view.slot(env, index);
            const clip: usize = view.clips[record_slot];
            const frame: u32 = view.frames[record_slot];
            const last_frame: u32 = view.clip_frames[clip] - 1;
            return last_frame -| frame;
        }

        /// A POLICY's START: one record, its first state - the rollout from it is imagined, its references read from
        /// the clip's tables - chosen as `start` says (`WindowStart`: before a loss, or inside a return), or null.
        /// Any record the books hold whose clip has at least `frames_needed` frames after its own - the policy's
        /// horizon in its clip's frames - so no start runs past its clip; a record a decision before a fall is a start
        /// like any other, where a window had to end before it (XMimic's `sample_valid_starts`). REJECTION SAMPLING
        /// as `sampleWindowStarting`: a character uniformly, then one of the records its ring holds uniformly, kept
        /// when it passes - so every acceptable start is equally likely; null after 64 rejected draws.
        pub fn sampleStart(
            view: Books,
            random: Random,
            frames_needed: u32,
            start: WindowStart,
        ) ?Window {
            return view.sampleStartAmong(random, frames_needed, start, view.capacity);
        }

        /// A START AMONG EACH CHARACTER's NEWEST RECORDS: `sampleStart`, a character's choice held to the newest
        /// `newest_records` its ring holds - every record of the ring at its capacity or more. For what is kept on
        /// a shorter span than the ring's: a pose student's records, the teacher's latest decisions
        /// (robot_latent_kit's `PoseRingShape`).
        pub fn sampleStartAmong(
            view: Books,
            random: Random,
            frames_needed: u32,
            start: WindowStart,
            newest_records: usize,
        ) ?Window {
            const knows_frames: bool = view.clip_frames.len > 0;
            assertf(knows_frames, @src(), "a start is drawn from books that know their records' frames", .{});
            const most_draws: usize = 64;
            for (0..most_draws) |_| {
                const env: usize = random.uintLessThan(usize, view.envs);
                const records_written: u64 = view.written[env];
                if (records_written == 0) {
                    continue;
                }
                const span: u64 = @intCast(@min(view.capacity, newest_records));
                const oldest_held: u64 = records_written -| span;
                const record_choices: u64 = records_written - oldest_held;
                const record: u64 = oldest_held + random.uintLessThan(u64, record_choices);
                const frames_left: u32 = view.framesLeftAt(env, record) orelse continue;
                if (frames_left < frames_needed) {
                    continue;
                }
                const is_after_loss: bool = view.afterLossAt(env, record);
                if (start == .before_loss and is_after_loss) {
                    continue;
                }
                if (start == .after_loss and !is_after_loss) {
                    continue;
                }
                return .{ .env = env, .first = record, .steps = 0 };
            }
            return null;
        }
    };

    /// This replay's books (`Books`): a view of its own fields - its records' frames and clips among them; the clips'
    /// lengths are its fleet's, given by whoever draws starts.
    pub fn books(self: Replay) Books {
        return .{
            .envs = self.envs,
            .capacity = self.capacity,
            .segments = self.segments,
            .episode_steps = self.episode_steps,
            .after_loss = self.after_loss,
            .written = self.written,
            .frames = self.frames,
            .clips = self.clips,
        };
    }

    /// Append one frame of experience for `env` that is NOT a step of a rollout - a teacher's label, a probe's
    /// state: the state, the action taken from it, the reference frame it was tracking - at the clip's own speed -
    /// and its segment. What was being applied before it is unknown, and `episodeStepAt` says so (null). A fleet's
    /// own steps go through `appendStep`, which knows.
    pub fn append(
        self: *Replay,
        env: usize,
        pose: []const f32,
        velocity: []const f32,
        action: []const f32,
        frame: u32,
        clip: u16,
        segment: u32,
    ) void {
        const reference: RecordedReference = .{ .clip = clip, .frame = frame, .playhead = .{ .origin = frame } };
        self.appendStep(env, pose, velocity, action, reference, segment, null, false);
    }

    /// Append one STEP of a rollout for `env`, `episode_step` steps into its episode (0 on its first step): the
    /// state it was in, the action applied from it, the reference frame it was tracking and the playhead it stood at
    /// (`rbt.ReferencePlayhead`), its segment, and whether the step came after its episode lost the reference
    /// (`after_loss`).
    pub fn appendStep(
        self: *Replay,
        env: usize,
        pose: []const f32,
        velocity: []const f32,
        action: []const f32,
        reference: RecordedReference,
        segment: u32,
        episode_step: ?u32,
        after_loss: bool,
    ) void {
        assertf(
            env < self.envs and pose.len == self.nq and velocity.len == self.nv and action.len == self.action_width,
            @src(),
            "env {d} of {d}, pose {d}/{d}, velocity {d}/{d}, action {d}/{d}",
            .{ env, self.envs, pose.len, self.nq, velocity.len, self.nv, action.len, self.action_width },
        );
        const at: usize = self.slot(env, self.written[env]);
        @memcpy(self.poses[at * self.nq ..][0..self.nq], pose);
        @memcpy(self.velocities[at * self.nv ..][0..self.nv], velocity);
        @memcpy(self.actions[at * self.action_width ..][0..self.action_width], action);
        self.frames[at] = reference.frame;
        self.playheads[at] = reference.playhead;
        self.clips[at] = reference.clip;
        self.placements[at] = reference.placement;
        self.blends[at] = reference.blend;
        self.segments[at] = segment;
        self.episode_steps[at] = episode_step;
        self.after_loss[at] = after_loss;
        self.written[env] += 1;
    }

    pub fn poseAt(self: Replay, env: usize, index: u64) []const f32 {
        return self.poses[self.slot(env, index) * self.nq ..][0..self.nq];
    }

    pub fn velocityAt(self: Replay, env: usize, index: u64) []const f32 {
        return self.velocities[self.slot(env, index) * self.nv ..][0..self.nv];
    }

    pub fn actionAt(self: Replay, env: usize, index: u64) []const f32 {
        return self.actions[self.slot(env, index) * self.action_width ..][0..self.action_width];
    }

    pub fn frameAt(self: Replay, env: usize, index: u64) u32 {
        return self.frames[self.slot(env, index)];
    }

    /// Which clip that frame belongs to.
    pub fn clipAt(self: Replay, env: usize, index: u64) u16 {
        return self.clips[self.slot(env, index)];
    }

    /// The playhead the record's reference stood at (`appendStep`).
    pub fn playheadAt(self: Replay, env: usize, index: u64) rbt.ReferencePlayhead {
        return self.playheads[self.slot(env, index)];
    }

    /// The placement of the record's reference's motion (`appendStep`).
    pub fn placementAt(self: Replay, env: usize, index: u64) rbt.ReferencePlacement {
        return self.placements[self.slot(env, index)];
    }

    /// The blend the record's reference was in, if any (`appendStep`).
    pub fn blendAt(self: Replay, env: usize, index: u64) rbt.ReferenceBlend {
        return self.blends[self.slot(env, index)];
    }

    pub fn segmentAt(self: Replay, env: usize, index: u64) u32 {
        return self.books().segmentAt(env, index);
    }

    /// Whether the record's step came after its episode lost the reference (`after_loss`).
    pub fn afterLossAt(self: Replay, env: usize, index: u64) bool {
        return self.books().afterLossAt(env, index);
    }

    /// How far into its episode the record's step was (0 on an episode's first step), or null when the record is
    /// not a step of a rollout (`append`).
    pub fn episodeStepAt(self: Replay, env: usize, index: u64) ?u32 {
        return self.episode_steps[self.slot(env, index)];
    }

    /// A stretch of unbroken motion from one environment: `steps` transitions, which is `steps + 1`
    /// records, all in one segment - or, drawn across a cut (`Books.sampleWindowAcrossCuts`), its first
    /// `counted_steps` transitions in its first record's segment and the rest past it.
    ///
    /// Counted in TRANSITIONS on purpose. A world model rolled out for eight steps needs nine
    /// states to compare against, and "an eight-frame window" is the kind of phrase that quietly
    /// becomes seven steps somewhere between the plan and the kernel.
    pub const Window = struct {
        env: usize,
        first: u64,
        steps: usize,
        /// The transitions in the first record's segment, where the window runs past it: what a world model's loss
        /// counts of it. Null: all `steps` are - a window inside one segment.
        counted_steps: ?usize = null,

        /// The records the window spans: one more than its transitions.
        pub fn frames(self: Window) usize {
            return self.steps + 1;
        }
    };

    /// Draw one, or null if nothing long enough has been recorded yet.
    ///
    /// The candidate is a start that is still IN the ring (not yet overwritten) with `steps + 1`
    /// records after it; it is accepted when the first and last share a segment - which is enough,
    /// since a segment id only ever increases, so equal ends mean an equal middle. A few dozen
    /// tries are plenty: segments are long compared with a window, and a ring full of short
    /// segments deserves to fail rather than to loop.
    pub fn sampleWindow(self: Replay, random: Random, steps: usize) ?Window {
        return self.sampleWindowStarting(random, steps, .anywhere);
    }

    /// `sampleWindow`, its first record chosen as `start` says - by the replay's books' rule
    /// (`Books.sampleWindowStarting`), on this replay's own books.
    pub fn sampleWindowStarting(
        self: Replay,
        random: Random,
        steps: usize,
        start: WindowStart,
    ) ?Window {
        return self.books().sampleWindowStarting(random, steps, start);
    }
};

/// A LABEL: a record whose action was a planner's, kept for the policy to learn from (`LabelBooks`) - its world, and
/// the record's index in the world's books.
pub const Label = struct {
    env: u32,
    index: u64,
};

/// THE LABELS A POLICY MAY LEARN FROM: records whose action was a planner's (`rbt.RecordMoment.labelled`), kept once
/// the stretch of plan they belong to has ended well. A STRETCH is a run of one world's labelled records from its
/// plan's first decision on (`rbt.RecordMoment.begins_plan`) - the plan followed decision after decision - until the
/// world stops following it: at the next replan, where a new plan begins, or where its policy acts again. A plan
/// followed is a plan lived exactly - the planner's lookahead ran the same physics from the same state with the same
/// actions - so every label of a stretch is the planner's answer for a state that really happened.
///
/// A stretch is SETTLED when the record after its last arrives, whose moment says how that last decision went:
///
///     a decision of the stretch failed        the plan failed: every label of it is dropped
///       (it lost the reference, or ended
///       its episode at a loss)
///     a decision of it came after a loss      dropped too: its states are a fall's, far from the reference, and its
///       (its episode living on through an     plan the best of a few drawn from a falling or fallen body
///       aftermath, `after_loss`)
///     the episode ended after the stretch     kept but for its last record, whose goal - read from the record after
///       (the next record opens another)       it, as the gather reads every goal - would be another episode's frame
///     otherwise                               kept whole: at a replan, after a push, or where the policy acts again
///
/// The labels teach the policy to keep the reference from states near it, as the policy's own windows mostly do (they
/// are drawn before a loss). A planner lives through an aftermath as every character does, and replans there as
/// anywhere: in a run whose characters live on after a loss, its stretches there would otherwise be a large share of
/// the labels.
///
/// A push ends a world's following on the device (`robotgpu.push_worlds`): the stretch before it is kept whole, its
/// plan having answered every state of it, and the record after it - the same episode's - still holding its last goal.
///
/// The kept labels live as long as the learner's ring holds their records: the newest `capacity` records of each world.
/// Each step forgets the labels whose records the ring is letting go, so at most `envs x capacity` are ever kept. The
/// books own their arrays: `init` allocates them from `gpa`, `deinit` frees them.
pub const LabelBooks = struct {
    envs: usize,
    capacity: usize,
    /// Each world's open stretch: its first record, how many records it holds (0: none open), whether a decision
    /// of it has failed, and whether one was taken after its episode lost the reference.
    stretch_first: []u64,
    stretch_length: []u32,
    stretch_failed: []bool,
    stretch_after_loss: []bool,
    /// The kept labels, in the order they were settled: the first `kept_count`.
    kept: []Label,
    kept_count: usize,
    /// Counts since the books began, for the log: the labels kept, and those dropped - with a failed plan, as a
    /// stretch's decisions after a loss, or as a stretch's last record where its episode ended.
    labels_kept: u64,
    labels_dropped_with_failed_plans: u64,
    labels_dropped_after_losses: u64,
    labels_dropped_at_episode_ends: u64,

    pub fn init(gpa: Allocator, envs: usize, capacity: usize) !LabelBooks {
        const stretch_first: []u64 = try gpa.alloc(u64, envs);
        errdefer gpa.free(stretch_first);
        const stretch_length: []u32 = try gpa.alloc(u32, envs);
        errdefer gpa.free(stretch_length);
        const stretch_failed: []bool = try gpa.alloc(bool, envs);
        errdefer gpa.free(stretch_failed);
        const stretch_after_loss: []bool = try gpa.alloc(bool, envs);
        errdefer gpa.free(stretch_after_loss);
        const most_kept: usize = envs * capacity;
        const kept: []Label = try gpa.alloc(Label, most_kept);
        @memset(stretch_first, 0);
        @memset(stretch_length, 0);
        @memset(stretch_failed, false);
        @memset(stretch_after_loss, false);
        return .{
            .envs = envs,
            .capacity = capacity,
            .stretch_first = stretch_first,
            .stretch_length = stretch_length,
            .stretch_failed = stretch_failed,
            .stretch_after_loss = stretch_after_loss,
            .kept = kept,
            .kept_count = 0,
            .labels_kept = 0,
            .labels_dropped_with_failed_plans = 0,
            .labels_dropped_after_losses = 0,
            .labels_dropped_at_episode_ends = 0,
        };
    }

    pub fn deinit(labels: LabelBooks, gpa: Allocator) void {
        gpa.free(labels.stretch_first);
        gpa.free(labels.stretch_length);
        gpa.free(labels.stretch_failed);
        gpa.free(labels.stretch_after_loss);
        gpa.free(labels.kept);
    }

    /// ONE STEP's RECORDS - record `record_index` of every world - with their moments, one a world (`moments[env]`, as
    /// the simulator stood when the record was packed): the labels whose records the ring is letting go forgotten,
    /// then each world's open stretch extended by its plan's next decision, or settled by anything else, and a new
    /// stretch opened at each label that does not extend one.
    pub fn appendStep(
        labels: *LabelBooks,
        moments: []const rbt.RecordMoment,
        record_index: u64,
    ) void {
        assertf(moments.len == labels.envs, @src(), "{d} moments for {d} worlds", .{ moments.len, labels.envs });
        // Once this step's records are in, the ring holds each world's newest `capacity`: from `oldest_held` on.
        const records_after_step: u64 = record_index + 1;
        const ring_capacity: u64 = @intCast(labels.capacity);
        const oldest_held: u64 = records_after_step -| ring_capacity;
        labels.forgetBefore(oldest_held);
        for (moments, 0..) |moment, env| {
            const plan_goes_on: bool = moment.labelled and !moment.begins_plan;
            // A push and a new episode end a world's following on the device: no plan goes on across them.
            const across_a_break: bool = plan_goes_on and moment.starts_segment;
            assertf(!across_a_break, @src(), "world {d}'s record {d} goes on with a plan across a push or a new " ++
                "episode", .{ env, record_index });
            const has_stretch: bool = labels.stretch_length[env] > 0;
            if (has_stretch) {
                // How the stretch's last decision went - this record's moment says.
                if (moment.previous_decision_failed) {
                    labels.stretch_failed[env] = true;
                }
                if (plan_goes_on) {
                    labels.stretch_length[env] += 1;
                    // This record's decision joins the stretch: taken after a loss, it drops the stretch.
                    if (moment.after_loss) {
                        labels.stretch_after_loss[env] = true;
                    }
                    continue;
                }
                const episode_ended: bool = moment.episode_step == 0;
                labels.settle(env, episode_ended, oldest_held);
            }
            // A label that does not extend a stretch opens one: a plan's first decision - or a later one where these
            // books began in the middle of its stretch, a plan lived exactly all the same.
            if (moment.labelled) {
                labels.stretch_first[env] = record_index;
                labels.stretch_length[env] = 1;
                labels.stretch_failed[env] = false;
                labels.stretch_after_loss[env] = moment.after_loss;
            }
        }
    }

    /// THE OPEN STRETCH OF WORLD `env`, SETTLED: dropped whole where a decision of it failed, or was taken after a
    /// loss; otherwise kept - all but its last record where its episode ended after it (`episode_ended`) - each label
    /// whose record the ring still holds (from `oldest_held` on; a stretch is far shorter than the ring, so all of them
    /// in practice).
    fn settle(
        labels: *LabelBooks,
        env: usize,
        episode_ended: bool,
        oldest_held: u64,
    ) void {
        const first: u64 = labels.stretch_first[env];
        const stretch_records: u32 = labels.stretch_length[env];
        labels.stretch_length[env] = 0;
        if (labels.stretch_failed[env]) {
            labels.labels_dropped_with_failed_plans += stretch_records;
            return;
        }
        if (labels.stretch_after_loss[env]) {
            labels.labels_dropped_after_losses += stretch_records;
            return;
        }
        var kept_length: u32 = stretch_records;
        if (episode_ended) {
            kept_length -= 1;
            labels.labels_dropped_at_episode_ends += 1;
        }
        var offset: u32 = 0;
        while (offset < kept_length) : (offset += 1) {
            const index: u64 = first + offset;
            if (index < oldest_held) {
                continue;
            }
            labels.keep(env, index);
        }
    }

    fn keep(labels: *LabelBooks, env: usize, index: u64) void {
        const room_left: bool = labels.kept_count < labels.kept.len;
        assertf(room_left, @src(), "{d} labels kept already, one a record the ring holds", .{labels.kept_count});
        labels.kept[labels.kept_count] = .{ .env = @intCast(env), .index = index };
        labels.kept_count += 1;
        labels.labels_kept += 1;
    }

    /// The labels whose records the ring no longer holds - those before `oldest_held` - forgotten, the rest kept in
    /// their order.
    fn forgetBefore(labels: *LabelBooks, oldest_held: u64) void {
        var still_kept: usize = 0;
        for (labels.kept[0..labels.kept_count]) |label| {
            if (label.index < oldest_held) {
                continue;
            }
            labels.kept[still_kept] = label;
            still_kept += 1;
        }
        labels.kept_count = still_kept;
    }

    /// THESE LABELS' BOOKS MADE A COPY OF `source`, of the same shape: every open stretch, every kept label in its
    /// order, every count - so the copy settles, forgets and draws exactly as its source would.
    pub fn copyFrom(labels: *LabelBooks, source: LabelBooks) void {
        const same_shape: bool = labels.envs == source.envs and labels.capacity == source.capacity;
        assertf(same_shape, @src(), "labels of {d} worlds x {d} records copied into {d} x {d}", .{
            source.envs,
            source.capacity,
            labels.envs,
            labels.capacity,
        });
        @memcpy(labels.stretch_first, source.stretch_first);
        @memcpy(labels.stretch_length, source.stretch_length);
        @memcpy(labels.stretch_failed, source.stretch_failed);
        @memcpy(labels.stretch_after_loss, source.stretch_after_loss);
        @memcpy(labels.kept[0..source.kept_count], source.keptLabels());
        labels.kept_count = source.kept_count;
        labels.labels_kept = source.labels_kept;
        labels.labels_dropped_with_failed_plans = source.labels_dropped_with_failed_plans;
        labels.labels_dropped_after_losses = source.labels_dropped_after_losses;
        labels.labels_dropped_at_episode_ends = source.labels_dropped_at_episode_ends;
    }

    /// The labels kept now, in the order they were settled.
    pub fn keptLabels(labels: LabelBooks) []const Label {
        return labels.kept[0..labels.kept_count];
    }

    /// A kept label drawn uniformly - each as likely - or null while none is kept.
    pub fn drawLabel(labels: LabelBooks, random: Random) ?Label {
        if (labels.kept_count == 0) {
            return null;
        }
        const drawn: usize = random.uintLessThan(usize, labels.kept_count);
        return labels.kept[drawn];
    }
};

/// BOOKS KEPT FOR RECORDS STORED ELSEWHERE - a learner's ring on a device, filled there by one copy a step - in the
/// layout of a replay's (`Replay.Books`), so windows are drawn from them by the same rule. Each step the host gives one
/// `rbt.RecordMoment` a world, read from the simulator after the decision before (`robotgpu.recordMomentOf`), and the
/// books advance by one record a world, in lockstep:
///
///     moment      starts_segment   episode_step   after_loss   labelled
///     record          segment          step       after_loss   labelled     a new segment id where a stretch starts
///
/// A world's first record starts its first stretch whatever its moment says. Segment ids only grow and are shared by
/// no two stretches, so two records are in one stretch exactly when their ids are equal - the property the rule reads.
/// The labels a policy may learn from are kept beside, settled from the same moments (`LabelBooks`). The books own
/// their arrays: `init` allocates them from `gpa`, `deinit` frees them.
pub const KeptBooks = struct {
    envs: usize,
    capacity: usize,
    /// Per record, as a replay keeps them: [env][slot]. Every record here is a step of a rollout, so every episode
    /// step is known; it is kept optional as a replay keeps it, so the two hand out one view (`Replay.Books`).
    segments: []u32,
    episode_steps: []?u32,
    after_loss: []bool,
    /// Whether the record's action was a planner's (`rbt.RecordMoment.labelled`): a label for the policy.
    labelled: []bool,
    /// The reference frame each record tracks, and its clip (`rbt.RecordMoment.frame`, `.clip`).
    frames: []u32,
    clips: []u16,
    /// How many records each world has ever written. The rings hold the last `capacity`.
    written: []u64,
    /// Each world's current stretch, and the next unused id.
    current_segment: []u32,
    next_segment: u32,
    /// The labels kept from the planners' stretches of plan that ended well.
    labels: LabelBooks,

    pub fn init(gpa: Allocator, envs: usize, capacity: usize) !KeptBooks {
        const record_count: usize = envs * capacity;
        const segments: []u32 = try gpa.alloc(u32, record_count);
        errdefer gpa.free(segments);
        const episode_steps: []?u32 = try gpa.alloc(?u32, record_count);
        errdefer gpa.free(episode_steps);
        const after_loss: []bool = try gpa.alloc(bool, record_count);
        errdefer gpa.free(after_loss);
        const labelled: []bool = try gpa.alloc(bool, record_count);
        errdefer gpa.free(labelled);
        const frames: []u32 = try gpa.alloc(u32, record_count);
        errdefer gpa.free(frames);
        const clips: []u16 = try gpa.alloc(u16, record_count);
        errdefer gpa.free(clips);
        const written: []u64 = try gpa.alloc(u64, envs);
        errdefer gpa.free(written);
        const current_segment: []u32 = try gpa.alloc(u32, envs);
        errdefer gpa.free(current_segment);
        const labels: LabelBooks = try .init(gpa, envs, capacity);
        @memset(segments, 0);
        @memset(episode_steps, null);
        @memset(after_loss, false);
        @memset(labelled, false);
        @memset(frames, 0);
        @memset(clips, 0);
        @memset(written, 0);
        // Every world in a stretch of its own: ids 0 to envs - 1, the next one after them.
        for (current_segment, 0..) |*segment, env| {
            segment.* = @intCast(env);
        }
        return .{
            .envs = envs,
            .capacity = capacity,
            .segments = segments,
            .episode_steps = episode_steps,
            .after_loss = after_loss,
            .labelled = labelled,
            .frames = frames,
            .clips = clips,
            .written = written,
            .current_segment = current_segment,
            .next_segment = @intCast(envs),
            .labels = labels,
        };
    }

    pub fn deinit(books: KeptBooks, gpa: Allocator) void {
        gpa.free(books.segments);
        gpa.free(books.episode_steps);
        gpa.free(books.after_loss);
        gpa.free(books.labelled);
        gpa.free(books.frames);
        gpa.free(books.clips);
        gpa.free(books.written);
        gpa.free(books.current_segment);
        books.labels.deinit(gpa);
    }

    /// One step's records, one a world: `moments[env]` is world `env`'s, as the simulator stood when the record was
    /// packed. Every world records every step, so every world's record has the same index; the labels' books advance
    /// with them (`LabelBooks.appendStep`).
    pub fn appendStep(books: *KeptBooks, moments: []const rbt.RecordMoment) void {
        assertf(moments.len == books.envs, @src(), "{d} moments for {d} worlds", .{ moments.len, books.envs });
        const step_index: u64 = books.written[0];
        for (moments, 0..) |moment, world| {
            const records_written: u64 = books.written[world];
            const in_lockstep: bool = records_written == step_index;
            assertf(in_lockstep, @src(), "world {d} has {d} records, world 0 {d}", .{
                world,
                records_written,
                step_index,
            });
            // A world's first record already has its segment (`init`): only a later record can begin a new one.
            const world_has_records: bool = records_written > 0;
            const starts_new_segment: bool = world_has_records and moment.starts_segment;
            if (starts_new_segment) {
                books.current_segment[world] = books.next_segment;
                books.next_segment += 1;
            }
            const record_index: u64 = records_written;
            const record_slot: usize = books.view().slot(world, record_index);
            books.segments[record_slot] = books.current_segment[world];
            books.episode_steps[record_slot] = moment.episode_step;
            books.after_loss[record_slot] = moment.after_loss;
            books.labelled[record_slot] = moment.labelled;
            books.frames[record_slot] = moment.frame;
            books.clips[record_slot] = moment.clip;
            books.written[world] = records_written + 1;
        }
        books.labels.appendStep(moments, step_index);
    }

    /// THESE BOOKS MADE A COPY OF `source`, of the same shape: every record's entries, every world's count and stretch,
    /// the labels' books with them - so the copy draws windows and labels exactly as its source would.
    pub fn copyFrom(books: *KeptBooks, source: KeptBooks) void {
        const same_shape: bool = books.envs == source.envs and books.capacity == source.capacity;
        assertf(same_shape, @src(), "books of {d} worlds x {d} records copied into {d} x {d}", .{
            source.envs,
            source.capacity,
            books.envs,
            books.capacity,
        });
        @memcpy(books.segments, source.segments);
        @memcpy(books.episode_steps, source.episode_steps);
        @memcpy(books.after_loss, source.after_loss);
        @memcpy(books.labelled, source.labelled);
        @memcpy(books.frames, source.frames);
        @memcpy(books.clips, source.clips);
        @memcpy(books.written, source.written);
        @memcpy(books.current_segment, source.current_segment);
        books.next_segment = source.next_segment;
        books.labels.copyFrom(source.labels);
    }

    /// How far into its episode a record's step was (0 on an episode's first step); null for a slot never written.
    pub fn episodeStepAt(books: KeptBooks, env: usize, index: u64) ?u32 {
        return books.episode_steps[books.view().slot(env, index)];
    }

    /// Whether a record's action was a planner's: a label for the policy.
    pub fn labelledAt(books: KeptBooks, env: usize, index: u64) bool {
        return books.labelled[books.view().slot(env, index)];
    }

    /// The books as a replay's (`Replay.Books`): what windows are drawn from - and, with the clips' lengths the learner
    /// gives, starts.
    pub fn view(books: KeptBooks) Replay.Books {
        return .{
            .envs = books.envs,
            .capacity = books.capacity,
            .segments = books.segments,
            .episode_steps = books.episode_steps,
            .after_loss = books.after_loss,
            .written = books.written,
            .frames = books.frames,
            .clips = books.clips,
        };
    }
};

// ------------------------------------------------------------------------------------------------------------------
// THE TASK AND ITS SETTINGS: what a policy sees, when an episode ends (`Task`), the pushes, the reference's skips and
// blends, the curriculum of starts, and the counts a fleet keeps by lane and by a rise's origin.
// ------------------------------------------------------------------------------------------------------------------

/// How many numbers a policy sees: the simulated character and the reference it is chasing, both in
/// the root's frame (section  `local`).
pub fn observationSize(m: *const rbt.Model) usize {
    return 2 * localSize(m.body_count);
}

/// WHERE A STEP'S CONTACTS COME FROM. robot.zig's own floor contacts (`rbt.pushFloorContacts`): MuJoCo's plane
/// functions on every geom, the floor alone - the contacts robotgpu's device makes, so a policy trained on the CPU or
/// on the device stands on the same floor. Or the physics engine's collision (`zimrphysics`, through the bridge): the
/// floor, and a robot's bodies against each other where the model lets them touch. Measured on Geno's servo over the
/// 10-second dance, robot.zig's floor at equal friction doubles its time to failure, and none of the physics engine's
/// contacts there is between his own bodies.
pub const ContactSource = enum { robot_floor, physics_engine };

/// WHAT ENDS A FLEET's EPISODES (`Task.termination_rule`, `taskTermination`): the task's own limits, as
/// `Task.termination` writes them - for Geno, losing the reference - or SuperMimic's fall alone, the two quantities its
/// training ends an episode on, in the robot's metres, which the fleet measures from its clips (`Fleet.metres_scale`).
pub const TerminationRule = enum {
    task_limits,
    super_mimic_fall,
};

/// The TASK a fleet trains and judges: everything that decides what the character is asked to do and when it
/// has failed - its servo, the floor, how every episode starts, the reward and the failure rule. One value, so a
/// robot's task is defined ONCE (`robot_geno.tracking_task` for Geno) and handed whole to every fleet and trainer
/// that trains or judges it: spelled out field by field at each call site, it would drift apart.
///
/// NOT part of it: the action scale (each learner has its own - DReCon's student and SuperTrack differ), the
/// sizes, the episode cap and the seed. Those are how a run is set up, not what the character is asked to do.
///
/// The defaults are the OLD robot's, whose tests pin its exact behaviour.
pub const Task = struct {
    gains: Gains = .{},
    /// What helps him stay up and keep up, beside his own joints: nothing, unless asked for.
    help: Help = .{},
    /// The floor's friction - a contact's combined with its shape's by the contact source's own rule (`contacts`):
    /// robot.zig's floor takes the larger of the two, MuJoCo's; the physics engine their geometric mean. The old
    /// robot's 0.7; Geno's feet skate at that under its servo, and use `robot_geno.floor_friction`.
    floor_friction: f32 = 0.7,
    /// Where a step's contacts come from (`ContactSource`); the floor's friction is `floor_friction` either way,
    /// combined with each geom's by the source's own rule - robot.zig's MuJoCo's, the larger of the two.
    contacts: ContactSource = .robot_floor,
    /// THE LAND THEY WALK ON (`robot_ground.zig`), which each character meets from a place of his own
    /// (`Fleet.ground_places`) with `floor_friction`; null, a flat floor at 0. Made by `.robot_floor` alone.
    ground: ?robot_ground.Field = null,
    /// Rest every reset ON the floor (`rbt.restOnFloor`, 1 mm clear): a pose copied from a capture sinks its feet
    /// into the simulated floor, and the solver kicks the body out of it on the first step - at every episode
    /// start. Off for the old robot; Geno's task sets it.
    rest_on_floor: bool = false,
    /// How far above the floor a start rests its lowest point (`rbt.restOnFloor`), in metres.
    rest_clearance: f32 = 0.001,
    weights: RewardWeights = .{},
    /// SuperMimic's reward, scored beside this task's own for the judge's measure (`Fleet.super_mimic_rewards`).
    super_mimic: SuperMimicScales = .{},
    termination: Termination = .{},
    /// What ends the episodes of a fleet given this task (`TerminationRule`): `termination`'s limits as written, or
    /// SuperMimic's fall in the fleet's metres (`taskTermination`), which the fleet puts in `termination`'s place
    /// once it has measured them.
    termination_rule: TerminationRule = .task_limits,
    /// THE DEVIATION END (dynaflow_plan.md 5.4's 4a; robotgpu_plan.md v9's B3): under SuperMimic's fall rule, an
    /// episode also ends when the root is this far from its reference's root, in metres (`Termination.root_position`)
    /// - so a chunk learner's window at a low flow time, playing the motions' mean, ends where its reference is lost
    /// and the next window starts on it - or where the character is (`Fleet.goes_on`). The task's own limits keep
    /// theirs. Off by default.
    drift_end: f32 = 1.0e30,
    /// Bodies whose floor contact is never UNEXPECTED (`TrackingError.unexpected_contact`): the ones the robot
    /// stands on. A foot is down through every stance while the reference lifts it into each swing, and a
    /// character a few frames behind still has it down - that is lag, not a fall. Named per ROBOT, never per
    /// motion; a fleet resolves them through `Fleet.Options.body_names`. Empty by default.
    contact_exempt: []const []const u8 = &.{},
    /// The body that is the robot's HEAD, for `TrackingError.head_height` (SuperTrack's failure rule).
    /// Named per robot, resolved like `contact_exempt`. Empty: no head term.
    head_body: []const u8 = "",
    /// THE WAY THE ROBOT FACES AT REST, in the world: its model's pose with every coordinate at zero, a free root's
    /// rotation the identity. Per robot, like `head_body`: what a character's heading is read along
    /// (`Fleet.root_facing`, `rootHeadingRad`) - ahead of it, behind it, to its left and right, as the recovery
    /// probe pushes (`PushDirection`). The old robot's x; Geno faces -y.
    rest_facing: Vec = vec(1, 0, 0),
    /// THE TWO FEET of the contact term SuperMimic's reward charges in imagination (`rbt.superMimicContactOver`):
    /// each foot's own body, whose origin rides at its ankle - the left's, then the right's. Named per robot, resolved
    /// like `head_body`. Empty names: the robot has no contact term.
    contact_feet: [2][]const u8 = .{ "", "" },
    /// WHEN A REFERENCE FOOT IS DOWN (`rbt.ReferenceContactRule`, BlinkMimic's rule): how far above its clip's floor,
    /// and how fast across it, one of `contact_feet` may be and still count as down - in metres, per robot.
    reference_contacts: rbt.ReferenceContactRule = .{},
};

/// SUPERMIMIC's FALL as limits, in a robot whose metres are `metres_scale` of the G1's (`rbt.superMimicTermination`),
/// the task's grace after a reset kept: the training's rule, which a fleet watches whatever rule ends its episodes
/// (`Fleet.fallen`).
pub fn fallTermination(task: Task, metres_scale: f32) Termination {
    var fall: Termination = rbt.superMimicTermination(task.super_mimic, metres_scale);
    fall.grace_steps = task.termination.grace_steps;
    return fall;
}

/// THE LIMITS A FLEET's EPISODES END AT under `task`'s rule (`TerminationRule`): the task's own limits as written; or
/// SuperMimic's fall in a robot whose metres are `metres_scale` of the G1's - the root's height off the reference
/// root's past `SuperMimicScales.fall_height` scaled to the robot, or its lean from upright off the reference's past
/// `fall_tilt`, every other limit off (`rbt.superMimicTermination`). The task's grace after a reset is kept either way.
///
/// Worked, for Geno (metres 1.049): an episode ends when his hips are 0.262 m higher or lower than the reference's,
/// or lean 0.8 further from upright, measured as the vertical part of their up axis - whatever his joints do. Under
/// SuperMimic's fall an episode also ends at the task's deviation end (`Task.drift_end`, off by default): the root that
/// far from the reference's. A fall is still a fall alone (`fallTermination`, what `Fleet.fallen` watches).
pub fn taskTermination(task: Task, metres_scale: f32) Termination {
    switch (task.termination_rule) {
        .task_limits => return task.termination,
        .super_mimic_fall => {
            var fall_or_drift: Termination = fallTermination(task, metres_scale);
            fall_or_drift.root_position = task.drift_end;
            return fall_or_drift;
        },
    }
}

/// `seconds` in steps of `step_seconds`, rounded to the nearest.
fn stepsIn(seconds: f32, step_seconds: f32) u32 {
    const steps: u32 = @round(seconds / step_seconds);
    return steps;
}

/// How a fleet pushes its characters from outside - the perturbations a policy must come back from.
///
/// A PUSH is a sudden change of the whole body's velocity: a speed, in a horizontal direction drawn uniformly round the
/// vertical, added to the root's linear velocity, so every body of the character moves with it (an impulse of the
/// character's mass times the speed, through its centre of mass). Nothing in the state saw it coming, so the stretch
/// of motion it interrupts ends there and a new segment begins (`Fleet.segment`).
///
/// Pushes come on a fixed schedule (`every` steps, for measuring robustness at a known rhythm), at random moments
/// (`rate_per_second`: each step a push with probability rate x dt - a Poisson process, the training's), or both.
/// Each push's speed is drawn uniformly between `speed_min` and the range's TOP: a small push is taken in stride, a
/// large one needs a step, a larger one is a fall - a range teaches all three.
///
/// THE BEGINNING (`rbt.PushTop.beginAtTakeOff`): the pushes begin with the run, or - given `take_off_seconds` - at
/// the training's take-off, once its characters fail no more often than once every that many seconds over the
/// recent rounds the program that trains counts (`Fleet.tellTraining`). Before it no push of any kind is given.
///
/// THE RAMP (`rbt.PushTop`), in training hours (told by the program that trains, so it holds whatever the machine's
/// speed and across a resume). The RATE is full from the beginning: early pushes are small, not rare, so the
/// characters are carried off their reference from the first pushed minute. The TOP opens along a straight line from
/// `speed_min` at the beginning to `speed_max` `full_hours` later, and holds wherever the characters stop coming back
/// from the pushes near it (`brake`, `rbt.PushBrake`). A run of eight hours, its pushes begun with it, its line full
/// at the sixth - three quarters of the run, while the learning rates are still well above their floor:
///
///     hours          0        1        2        3        4        5        6      7, 8
///     rate (1/s)     0.5      0.5      0.5      0.5      0.5      0.5      0.5    0.5
///     speeds (m/s)   0.5   0.5-1.25  0.5-2.0  0.5-2.75 0.5-3.5  0.5-4.25  0.5-5  0.5-5     (full 0.5 to 5)
///
/// Begun at the take-off instead - at 20 minutes, say - the same table holds with every hour counted from there.
pub const Pushes = struct {
    /// Steps between scheduled pushes; 0 schedules none.
    every: u32 = 0,
    /// Pushes per second at random moments, from the beginning on; 0 gives none.
    rate_per_second: f32 = 0,
    /// The range each push's speed is drawn from when fully open, in m/s.
    speed_min: f32 = 0.6,
    speed_max: f32 = 0.6,
    /// The training hours, from the pushes' beginning, at which the top's line reaches `speed_max`. 0: the full range
    /// from the beginning.
    full_hours: f32 = 0,
    /// THE TAKE-OFF the pushes wait for: they begin once the training's characters, over its recent rounds, fail no
    /// more often than once every this many seconds (`rbt.PushTop.beginAtTakeOff`). 0: they begin with the run.
    take_off_seconds: f32 = 0,
    /// The brake on the top (`rbt.PushBrake`): off unless it is given a bar.
    brake: rbt.PushBrake = .{},
    /// STARTS IN TROUBLE: the share of new episodes that begin with a push at the top of the range - as far as the
    /// top has opened, so a growing share of ever harder starts. A character starting in trouble must recover
    /// before it can track at all. 0: none.
    start_share: f32 = 0,

    /// The decisions a watched push that loses nothing is watched (`rbt.PushBrake.watch_seconds`), one at least, in
    /// decisions of `decision_seconds`.
    pub fn watchDecisions(pushes: Pushes, decision_seconds: f32) u32 {
        const decisions: u32 = stepsIn(pushes.brake.watch_seconds, decision_seconds);
        return @max(decisions, 1);
    }

    /// The top share of the open range whose pushes are watched: the brake's, and none without a brake.
    pub fn watchedShare(pushes: Pushes) f32 {
        return if (pushes.brake.isOn()) pushes.brake.watched_share else 0;
    }
};

/// THE REFERENCE's SKIPS: at random moments a character's reference jumps forward or back in its clip by a fraction of
/// a second (`rbt.drawSkip`) - a switch of pose made at once, which the character must close on its own. Its state is
/// untouched, so no stretch of motion is cut. They come as the pushes' random moments do - a Poisson process of
/// `rate_per_second` - and begin with the pushes, at the training's take-off (`Pushes.take_off_seconds`); a world being
/// pushed, or watched after a push, in its start's grace or in an aftermath, takes none. A skip that would lift or
/// lower the reference's root by more than half the termination's root height (`Termination.root_height`) is not given:
/// the rule would take the skip itself for a fall.
pub const ReferenceSkips = struct {
    /// Skips a second at random moments; 0 gives none.
    rate_per_second: f32 = 0,
    /// A skip's length, in seconds of its clip, uniform between the two.
    seconds_min: f32 = 0.1,
    seconds_max: f32 = 0.4,
    /// The share of the skips that go back in time.
    backward_share: f32 = 0.5,
};

/// THE REFERENCE's BLENDS: at random moments - a Poisson process of `rate_per_second`, made a decision at a time as the
/// pushes' and the skips' (`rbt.drawBlend`) - a character's reference blends from the motion it plays into another
/// moment of a clip over `seconds` by the cubic (`rbt.blendWeight`), joint by joint (`rbt.blendedBodyMotion`): carried
/// along the floor by the two motions' steps blended (`rbt.trajectoryStepped`), root motion as a game engine plays a
/// blend, and the arriving motion placed where the blend ends (`rbt.placementOnto`). The arriving moment is uniform
/// over the frames of the character's own clip - or with `across_clips` of any of the run's clips - that leave the
/// blend and two decisions after it, played at a speed of its own (`rbt.drawBlendSpeed`). The blends begin with the
/// pushes, at the training's take-off; a character pushed, watched after a push, in its start's grace, in an aftermath
/// or in a blend of its own takes none - nor one whose root the blend would lift or lower by more than half the
/// termination's root height, nor one whose motion runs out before the blend ends. A character blending takes no skip.
pub const ReferenceBlends = struct {
    /// Blends a second at random moments; 0 gives none.
    rate_per_second: f32 = 0,
    /// A blend's length.
    seconds: f32 = 0.3,
    /// Whether the arriving moment is drawn among every clip of the run, or in the character's own.
    across_clips: bool = false,
};

/// THE RESET CURRICULUM - SUPERMIMIC's (their `manager_terms.py`): every clip cut into bins of `bin_seconds`, each with
/// a RETURN ESTIMATE G, the discounted return of the episodes started in it. A finished episode moves its start bin's G
/// towards its return (`rbt.updateStartBinReturn`; an episode cut short rather than failed adds the tail it would have
/// earned). A start draws its clip's bin from SuperMimic's mixture (`rbt.startBinProbabilities`): part uniform, part a
/// softmax towards the bins of LOW return - the hard ones - and part that softmax's long-run average; then a frame
/// uniform within the bin. Low return, not failure alone: a section the character survives but tracks badly is hard
/// too. Over that mixture, BlinkMimic's starts before recent failures: a share of the starts drawn a bin before where
/// episodes end by failure now (`rbt.StartCurriculumRule`'s failures, each bin's rate kept by the fleet's step).
/// `bin_seconds` 0 turns the curriculum off (starts uniform over the clip).
pub const ResetCurriculum = struct {
    bin_seconds: f32 = 0,
    /// SuperMimic's shares, sharpness and memories, and BlinkMimic's failures' share and memories
    /// (`rbt.StartCurriculumRule`).
    rule: rbt.StartCurriculumRule = .{},
    /// The discount of the episode returns the bins keep.
    discount: f32 = 0.99,
    /// The largest reward one decision can earn - SuperMimic's tracking terms' weights summed (four of 1, two of 0.5):
    /// over 1 - `discount`, the largest return, the scale the softmax compares returns at.
    largest_step_reward: f32 = 5.0,

    /// The largest return: the largest step reward over 1 - the discount, the scale the softmax compares returns at
    /// (`rbt.startBinSoftmax`).
    pub fn returnScale(curriculum: ResetCurriculum) f32 {
        return curriculum.largest_step_reward / (1 - curriculum.discount);
    }
};

/// A curriculum bin's length on `clip`, in whole frames: `bin_seconds` over the frame time, rounded, at least one -
/// counting in frames keeps a bin's frames, a frame's bin and the clip's bin count exact (a 5 s clip at 60 Hz is 300
/// frames: five bins of 60, where 300 x a frame time stored as 0.016667 is 5.0001 seconds, and six bins).
pub fn binFrames(clip: *const dance.Clip, curriculum: ResetCurriculum) usize {
    const frames: usize = @round(curriculum.bin_seconds / clip.frame_time);
    return @max(frames, 1);
}

/// Where each clip's curriculum bins begin among all the clips' bins in a row, one more entry than the clips - the
/// last the total; each clip cut into bins of `bin_seconds`, the last perhaps shorter. Empty without a curriculum.
/// Memory: `owned`, the fleet's.
fn curriculumBinStarts(
    owned: Allocator,
    clips: []const *const dance.Clip,
    curriculum: ResetCurriculum,
) ![]usize {
    if (curriculum.bin_seconds <= 0) {
        return &.{};
    }
    const starts: []usize = try owned.alloc(usize, clips.len + 1);
    var total: usize = 0;
    for (clips, starts[0..clips.len]) |clip, *start| {
        start.* = total;
        const bin_frames: usize = binFrames(clip, curriculum);
        const bins: usize = (clip.frame_count + bin_frames - 1) / bin_frames;
        total += @max(bins, 1);
    }
    starts[clips.len] = total;
    return starts;
}

/// WHERE THE SERVO AIMS FROM (`Fleet.driveOnce`): the reference's playhead in its clip, and its blend - the motion it
/// leaves, in `leaving_clip` - while one lasts.
pub const ReferenceAim = struct {
    head: rbt.ReferencePlayhead,
    blend: rbt.ReferenceBlend = .{},
    leaving_clip: ?*const dance.Clip = null,
};

/// A BLEND's TWO MOTIONS AS A FLEET READS THEM (`rbt.blendedBodyMotion`'s `Motions`): each motion's features where
/// its playhead stands (`local`'s layout, between two frames as the device reads its tables'), the model's parents.
pub const FeatureMotions = struct {
    root: u32,
    parents: []const u32,
    layout: rbt.LocalLayout,
    leaving: []const f32,
    arriving: []const f32,

    /// The body in its motion's root frame, as its features hold it (`rbt.featureMotion`).
    pub fn localMotion(
        motions: FeatureMotions,
        side: rbt.BlendSide,
        body: u32,
    ) rbt.MovingPose {
        const features: []const f32 = switch (side) {
            .leaving => motions.leaving,
            .arriving => motions.arriving,
        };
        const index: u32 = body - 1;
        const layout: rbt.LocalLayout = motions.layout;
        const position: Vec = readVecAt(features, 3 * index);
        const axes: [6]f32 = features[layout.rotations_at + 6 * index ..][0..6].*;
        const velocity: Vec = readVecAt(features, layout.velocities_at + 3 * index);
        const angular: Vec = readVecAt(features, layout.angular_at + 3 * index);
        return rbt.featureMotion(position, axes, velocity, angular);
    }

    /// The body's parent in the tree.
    pub fn parentOf(motions: FeatureMotions, body: u32) u32 {
        return motions.parents[body];
    }
};

/// THE SCRATCH A REFERENCE IS EVALUATED IN (`Fleet.referenceOfClock`, `Fleet.referenceFeaturesOfClock`): the
/// reference's state and its coordinates (in `data`); for a reference between two frames, the next frame's state and
/// features; and for a blend, its two motions - each one's state, features and coordinates where its playhead stands,
/// the leaving motion's first. The evaluation writes all of it and keeps nothing between calls.
///
/// The fleet keeps one for its own readers (`Fleet.reference`: its observation, its judgement, its step). A caller that
/// evaluates a reference at another clock than the fleet's - the policy's goal a decision ahead - or on another thread
/// keeps its own, so that two evaluations never write the same numbers.
pub const ReferenceScratch = struct {
    data: rbt.Data,
    state: State,
    next_state: State,
    next_features: []f32,
    motion_states: [2]State,
    motion_features: [2][]f32,
    motion_coordinates: [2][]f32,

    /// Scratch for model `m`. Memory: `gpa`, freed by `deinit`.
    pub fn init(gpa: Allocator, m: *const rbt.Model) !ReferenceScratch {
        const feature_count: usize = localSize(m.body_count);
        // A reference is posed and never stepped (`Fleet.referenceStateInto`).
        var data: rbt.Data = try .initPosed(gpa, m);
        errdefer data.deinit();
        var state: State = try .init(gpa, m.body_count);
        errdefer state.deinit(gpa);
        var next_state: State = try .init(gpa, m.body_count);
        errdefer next_state.deinit(gpa);
        const next_features: []f32 = try gpa.alloc(f32, feature_count);
        errdefer gpa.free(next_features);
        var leaving_state: State = try .init(gpa, m.body_count);
        errdefer leaving_state.deinit(gpa);
        var arriving_state: State = try .init(gpa, m.body_count);
        errdefer arriving_state.deinit(gpa);
        const leaving_features: []f32 = try gpa.alloc(f32, feature_count);
        errdefer gpa.free(leaving_features);
        const arriving_features: []f32 = try gpa.alloc(f32, feature_count);
        errdefer gpa.free(arriving_features);
        const leaving_coordinates: []f32 = try gpa.alloc(f32, m.coordinate_count);
        errdefer gpa.free(leaving_coordinates);
        const arriving_coordinates: []f32 = try gpa.alloc(f32, m.coordinate_count);
        const scratch: ReferenceScratch = .{
            .data = data,
            .state = state,
            .next_state = next_state,
            .next_features = next_features,
            .motion_states = .{ leaving_state, arriving_state },
            .motion_features = .{ leaving_features, arriving_features },
            .motion_coordinates = .{ leaving_coordinates, arriving_coordinates },
        };
        return scratch;
    }

    /// Everything `init` allocated, back to `gpa`.
    pub fn deinit(scratch: *ReferenceScratch, gpa: Allocator) void {
        scratch.data.deinit();
        scratch.state.deinit(gpa);
        scratch.next_state.deinit(gpa);
        gpa.free(scratch.next_features);
        for (&scratch.motion_states, scratch.motion_features, scratch.motion_coordinates) |*motion, features, pose| {
            motion.deinit(gpa);
            gpa.free(features);
            gpa.free(pose);
        }
    }
};

/// THE SCRATCH ONE CHARACTER'S PHYSICS STEP WORKS IN (`Fleet.driveOnce`): the servo's targets and the reference's
/// velocity, the joint accelerations, the dense mass matrix and its factor's row, and the torques. One per task that
/// steps characters. A step reads the model and the clips, which nothing writes while it runs; writes its character's
/// own data, collision world and bridge, allocating only from its character's own arena (`Fleet.character_arenas`);
/// and works in this - so characters stepped at once on different threads share nothing, and each comes out the
/// number it would have alone.
pub const DriveScratch = struct {
    /// The reference's coordinates the servo aims at (`Fleet.driveOnce`), between two frames - and, in a blend, the
    /// arriving motion's beside the leaving one's, before the two are blended.
    reference_pose: []f32,
    arriving_pose: []f32,
    targets: []f32,
    target_velocity: []f32,
    accel: []f32,
    scratch: []f32,
    dense: []f32,
    full: []f32,
    torque: []f32,
    /// The dofs' speeds as the step began (`Fleet.axisStep`).
    speeds_before: []f32,
    /// A pull's point Jacobian (`rbt.addPullForce`), a column per dof.
    pull_jacobian: []Vec,
    /// How hard the task's helping force pulled in the last step driven, as a share of his weight (`Help`).
    helped_share: f32 = 0,
    /// What of his leader's helping hand pushed him in it, the same measure along the world's axes
    /// (`Help.leaders_share`).
    pushed: Vec = vec_zero,
    /// And what the pull and the turn gave him in it.
    given: Help.Given = .{},
    /// What the last step driven cost his body.
    body_effort: rbt.BodyEffort = .{},

    /// Scratch for model `m`. Memory: `owned`, the fleet's.
    pub fn init(owned: Allocator, m: *const rbt.Model) !DriveScratch {
        const drive: DriveScratch = .{
            .reference_pose = try owned.alloc(f32, m.coordinate_count),
            .arriving_pose = try owned.alloc(f32, m.coordinate_count),
            .targets = try owned.alloc(f32, m.coordinate_count),
            .target_velocity = try owned.alloc(f32, m.dof_count),
            .accel = try owned.alloc(f32, m.dof_count),
            .scratch = try owned.alloc(f32, m.dof_count),
            .dense = try owned.alloc(f32, m.dof_count * m.dof_count),
            .full = try owned.alloc(f32, m.dof_count),
            .torque = try owned.alloc(f32, m.dof_count),
            .speeds_before = try owned.alloc(f32, m.dof_count),
            .pull_jacobian = try owned.alloc(Vec, m.dof_count),
        };
        return drive;
    }
};

/// Which clip a character's new episode is on, when a fleet holds several.
///
///     random         a clip drawn anew at every restart - each clip's share of the TIME then follows how long its
///                    episodes last, so a harder clip, whose episodes end sooner, quietly gets less of it
///     by_character   character i always on clip i mod the clips - each clip the same share of the characters, so
///                    the same share of the time, however hard it is
pub const ClipAssignment = enum {
    random,
    by_character,
};

/// How long one decision lasts: `decide_every` physics steps of `timestep` seconds - the one definition every count of
/// a fleet's steps becomes time through (`Fleet.decisionSeconds`, the judge, the recovery probe).
pub fn secondsPerDecision(timestep: f32, decide_every: u32) f32 {
    const physics_steps: f32 = _f32(decide_every);
    return timestep * physics_steps;
}

/// WHICH WAY A PROBE's PUSH OR DRIFT GOES, against the character's heading (`rootHeadingRad`): four directions a
/// quarter turn apart, counterclockwise seen from above - so the probes' starts are read apart by the side a character
/// was pushed from, or its reference moved to, and every start gives four, not one.
pub const PushDirection = enum(u8) {
    ahead,
    left,
    behind,
    right,

    /// How many directions there are: a probe's characters per start, and its bands per speed.
    pub const count: usize = @typeInfo(PushDirection).@"enum".field_names.len;

    /// The direction's turn from the heading, in radians counterclockwise seen from above: a quarter turn each.
    pub fn turnRad(direction: PushDirection) f32 {
        const quarter_turns: f32 = _f32(@backingInt(direction));
        return quarter_turns * 0.5 * pi;
    }
};

/// A root's HEADING: the way it faces seen from above - `root_facing`, its facing in its own frame
/// (`Fleet.root_facing`), turned into the world by its `rotation` - as an angle about the vertical from the world's x,
/// counterclockwise. A root facing straight up or down has no heading, and reads one from what is left of its facing's
/// horizontal part; the probes read it only from characters standing with their reference.
pub fn rootHeadingRad(rotation: Quat, root_facing: Vec) f32 {
    const facing: Vec = rotate(rotation, root_facing);
    return atan2Rad(facing[1], facing[0]);
}

/// A root's HEADING WHATEVER ITS TILT: the yaw left in its `rotation` once the shortest turn that stands it upright is
/// taken away, as an angle about the vertical from the world's x, counterclockwise - `root_facing` and `root_up` its
/// facing and its up in its own frame (`Fleet.root_facing`, `Fleet.root_up`). With f and u the two of them in the
/// world, the turn that stands u upright lays f level: f - f_z / (1 + u_z) (u + z), whose angle is the heading.
///
/// Upright, it is `rootHeadingRad`. Tilted, that one flattens f onto the floor, and a body that lies on its back looks
/// at the sky: almost nothing of f is left, and past a quarter turn what is left points BEHIND it - half a turn's jump
/// as it lies down. This one is continuous, and a body tipped over from standing, whichever way, keeps the heading it
/// stood with. Only a body exactly upside down has none, and there it reads f's own.
pub fn untiltedHeadingRad(rotation: Quat, root_facing: Vec, root_up: Vec) f32 {
    const facing: Vec = rotate(rotation, root_facing);
    const up: Vec = rotate(rotation, root_up);
    const least_denominator: f32 = 1.0e-6; // under a tenth of a degree from upside down
    const up_share: f32 = facing[2] / @max(1 + up[2], least_denominator);
    return atan2Rad(facing[1] - up_share * up[1], facing[0] - up_share * up[0]);
}

/// HOW A CHARACTER's HEADING IS READ off its root (`Fleet.Options.heading`, `Fleet.headingRad`): its facing flattened
/// onto the floor (`rootHeadingRad`), which every policy before Dec 22 was trained with, or the yaw left once it is
/// stood upright (`untiltedHeadingRad`), which means something on the floor too.
pub const Heading = enum { flattened, untilted };

/// WHERE A CHARACTER WAS (`Fleet.placeBehind`): its root's place in the world, and its heading there
/// (`Fleet.headingRad`).
pub const PlaceBehind = struct {
    place: Vec,
    heading_rad: f32,
};

/// How many decisions back a character's path is kept (`Fleet.placeBehind`): a second at 30 decisions a second.
pub const decisions_kept_behind: u32 = 30;

/// THE RETURN LANE's COUNTS OF ONE GROUP OF ITS RETURNS (`rbt.ReturnGroup`; `Fleet.ruled_lane`, `Fleet.student_lane`,
/// `Fleet.plannedLane`): the episodes begun drifted and fallen, and the returns made in them.
pub const LaneCounts = struct {
    drifted_starts: u64 = 0,
    fallen_starts: u64 = 0,
    drifted_returns: u64 = 0,
    fallen_returns: u64 = 0,

    /// These counts less `other`'s, count by count: a round's, from the run's totals after it and before it; a
    /// group's, from everyone's less the other groups'.
    pub fn less(counts: LaneCounts, other: LaneCounts) LaneCounts {
        const difference: LaneCounts = .{
            .drifted_starts = counts.drifted_starts - other.drifted_starts,
            .fallen_starts = counts.fallen_starts - other.fallen_starts,
            .drifted_returns = counts.drifted_returns - other.drifted_returns,
            .fallen_returns = counts.fallen_returns - other.fallen_returns,
        };
        return difference;
    }
};

/// WHERE A RISE's CLIP CAME FROM, as a rise begun is counted (`Fleet.noteRiseOf`): motion capture - the motion's
/// get-up or the get-up database's takes; one of a kinematic flow's get-ups baked as ways before the tracker
/// (`WayMenu.flow_rises`); a live get-up, sampled from where the character itself lay and written into a slot; or a
/// body's own rise an earlier run kept, made a way (`WayMenu.kept_rises`).
pub const RiseOrigin = enum(u8) {
    mocap,
    flow,
    live,
    kept,

    /// How many origins there are: the length of a count kept by origin.
    pub const count: usize = @typeInfo(RiseOrigin).@"enum".field_names.len;
};

/// THE RISES BY THEIR ORIGIN (`RiseOrigin`), counted over a run (`Fleet.rises`): each rise begun; replaced by
/// another before its character came back (a planner's choice, the rule's, or a live get-up given over the rule's
/// rise); RETURNED - its character came back to the reference after it, in the same episode; and ended with its
/// episode, never returned. The rises still under way are the begun less the three. What each kind of rise brings
/// back: returned over begun less replaced.
pub const RiseCounts = struct {
    begun: [RiseOrigin.count]u64 = @splat(0),
    replaced: [RiseOrigin.count]u64 = @splat(0),
    returned: [RiseOrigin.count]u64 = @splat(0),
    ended: [RiseOrigin.count]u64 = @splat(0),
};

// ------------------------------------------------------------------------------------------------------------------
// THE FLEET: characters tracking clips on the CPU, stepping together and filling a `Replay` - the twin of the
// device's simulator, and what the judge and the probes run.
// ------------------------------------------------------------------------------------------------------------------

/// THE SHARES A DECISION's CHOICE IS BLENDED IN AT (`Fleet.decideRecorded`): the action given moves this share of the
/// way from the one given at the decision before to the policy's choice - the joints' offsets at `offsets`, the limbs'
/// stiffnesses at `stiffnesses` - as robotgpu's `filter_decision` blends a world's (the resident learner's `filter`
/// and `stiffness_filter`: 0.25 and 0.5 in the nights' recipes). 1: the choice given as it is.
pub const DecisionShares = struct {
    offsets: f32 = 1.0,
    stiffnesses: f32 = 1.0,

    /// Action number `number`'s share, the action's first `joint_numbers` being the joints' offsets.
    pub fn of(shares: DecisionShares, number: usize, joint_numbers: usize) f32 {
        const is_offset: bool = number < joint_numbers;
        return if (is_offset) shares.offsets else shares.stiffnesses;
    }
};

/// ONE DECISION OF ONE CHARACTER, AS ITS BACKWARD READS IT (`Fleet.decideRecorded`, `Fleet.decisionBackward`): the
/// policy's choice, the action given before it and the action given, the frame time the servo stepped by, and for each
/// of the decision's physics steps what it started from and aimed at (`StepRecord`). Allocated from `gpa` for a model,
/// an action's width and a decision's physics steps; freed by `deinit`.
pub const DecisionRecord = struct {
    chosen: []f32,
    given_before: []f32,
    given: []f32,
    frame_time: f32,
    steps: []StepRecord,
    /// Every number above in one block, and every step's rows' flags in another - what `deinit` frees.
    numbers: []f32,
    row_flags: []bool,

    /// ONE PHYSICS STEP's START AND AIM: the body's state and Newton's warm start where it began; the physics-rate
    /// filter's state before it and the action it applied; the reference pose a step ahead its targets were made on,
    /// and the reference's velocity the servo damps toward where the gains feed it forward, or a helping force does by
    /// its share (`Help.joints_share`); the velocities it ended with; what pushed him from outside, as a share of his
    /// weight (`Help.leaders_share`), and what the pull and the turn gave him (`Help.Given`); how many rows the solve
    /// had and which of them pushed - what a difference of the decision must leave as it was.
    pub const StepRecord = struct {
        positions: []f32,
        velocities: []f32,
        warm_accelerations: []f32,
        applied_before: []f32,
        applied: []f32,
        reference_pose: []f32,
        target_velocity: []f32,
        velocities_after: []f32,
        pushed: Vec,
        given: Help.Given,
        row_count: u32,
        active_rows: []bool,

        /// WHERE A PHYSICS STEP BEGINS, kept before it is taken (`Fleet.driveOnce`): character `d`'s state, Newton's
        /// warm start, and the physics-rate filter's state, `applied`.
        fn keepStart(
            step_record: *StepRecord,
            d: *const rbt.Data,
            applied: []const f32,
        ) void {
            @memcpy(step_record.positions, d.joint_positions);
            @memcpy(step_record.velocities, d.joint_velocities);
            @memcpy(step_record.warm_accelerations, d.warmstart_accelerations);
            @memcpy(step_record.applied_before, applied);
        }

        /// WHAT THE STEP AIMED AT AND MET, kept once it is taken: the action it applied, the reference it aimed at
        /// and the velocity fed forward with it (`drive`, the scratch the step was driven in), the velocities it ended
        /// with, its rows and which of them pushed.
        fn keepTaken(
            step_record: *StepRecord,
            d: *const rbt.Data,
            applied: []const f32,
            drive: *const DriveScratch,
        ) void {
            @memcpy(step_record.applied, applied);
            @memcpy(step_record.reference_pose, drive.reference_pose);
            @memcpy(step_record.target_velocity, drive.target_velocity);
            @memcpy(step_record.velocities_after, d.joint_velocities);
            step_record.pushed = drive.pushed;
            step_record.given = drive.given;
            const rows: u32 = d.constraint_count;
            step_record.row_count = rows;
            @memcpy(step_record.active_rows[0..rows], d.newton_active[0..rows]);
        }
    };

    pub fn init(
        gpa: Allocator,
        m: *const rbt.Model,
        width: usize,
        physics_steps: u32,
    ) !DecisionRecord {
        const coordinate_count: usize = m.coordinate_count;
        const dof_count: usize = m.dof_count;
        const step_numbers: usize = 2 * coordinate_count + 4 * dof_count + 2 * width;
        const numbers: []f32 = try gpa.alloc(f32, 3 * width + physics_steps * step_numbers);
        errdefer gpa.free(numbers);
        const row_capacity: usize = m.constraint_capacity;
        const row_flags: []bool = try gpa.alloc(bool, physics_steps * row_capacity);
        errdefer gpa.free(row_flags);
        const steps: []StepRecord = try gpa.alloc(StepRecord, physics_steps);
        var next_free: usize = 3 * width;
        for (steps, 0..) |*step_record, index| {
            const own: []f32 = numbers[next_free..][0..step_numbers];
            next_free += step_numbers;
            const after_state: usize = coordinate_count + 2 * dof_count;
            const after_actions: usize = after_state + 2 * width;
            step_record.* = .{
                .positions = own[0..coordinate_count],
                .velocities = own[coordinate_count..][0..dof_count],
                .warm_accelerations = own[coordinate_count + dof_count ..][0..dof_count],
                .applied_before = own[after_state..][0..width],
                .applied = own[after_state + width ..][0..width],
                .reference_pose = own[after_actions..][0..coordinate_count],
                .target_velocity = own[after_actions + coordinate_count ..][0..dof_count],
                .velocities_after = own[after_actions + coordinate_count + dof_count ..][0..dof_count],
                .pushed = vec_zero,
                .given = .{},
                .row_count = 0,
                .active_rows = row_flags[index * row_capacity ..][0..row_capacity],
            };
        }
        const record: DecisionRecord = .{
            .chosen = numbers[0..width],
            .given_before = numbers[width..][0..width],
            .given = numbers[2 * width ..][0..width],
            .frame_time = 0,
            .steps = steps,
            .numbers = numbers,
            .row_flags = row_flags,
        };
        return record;
    }

    pub fn deinit(record: *DecisionRecord, gpa: Allocator) void {
        gpa.free(record.steps);
        gpa.free(record.row_flags);
        gpa.free(record.numbers);
        record.* = undefined;
    }
};

/// THE COTANGENTS AT A DECISION's END (`Fleet.decisionBackward`'s input): of the state it leaves - the positions along
/// their tangents, the velocities - of the action given, which the next decision's blend reads, and of the
/// physics-rate filter's state, which the next decision's first step starts from. Zero where nothing comes after. And
/// of what the decision cost his body: a unit of each of its sums (`Fleet.body_efforts`).
pub const DecisionEndCotangents = struct {
    positions: []const f32,
    velocities: []const f32,
    given: []const f32,
    applied: []const f32,
    effort: rbt.BodyEffort = .{},
};

/// THE COTANGENTS AT A DECISION's START (`Fleet.decisionBackward`'s output, each overwritten): of the state it began
/// from (the positions along their tangents, the velocities), of the policy's choice, of the action given before and
/// of the physics-rate filter's state before.
pub const DecisionStartCotangents = struct {
    positions: []f32,
    velocities: []f32,
    chosen: []f32,
    given_before: []f32,
    applied_before: []f32,
};

/// A DECISION's ADJOINT SCRATCH (`Fleet.decisionBackward`): the step's and the servo's own (`rbt.StepAdjointScratch`,
/// `rbt.ServoAdjointScratch`); per dof the state's cotangents after and before a step, the applied torques', the
/// servo's own reach to the state, the targets' and their velocities'; per action number the applied action's cotangent
/// and the given one's, the joints' offsets' alone, and each limb's stiffness's. Allocated once for a model and an
/// action's width from `gpa`, freed by `deinit`.
pub const DecisionAdjointScratch = struct {
    step: rbt.StepAdjointScratch,
    servo: rbt.ServoAdjointScratch,
    after_positions: []f32,
    after_velocities: []f32,
    before_positions: []f32,
    before_velocities: []f32,
    torques: []f32,
    servo_positions: []f32,
    servo_velocities: []f32,
    targets: []f32,
    target_velocities: []f32,
    applied: []f32,
    given: []f32,
    offsets: []f32,
    stiffness: []f32,
    /// Every slice above in one block - what `deinit` frees.
    numbers: []f32,
    /// WHICH OF THE FLEET's DRIVE SCRATCHES THE BACKWARD WORKS IN (`Fleet.drive_scratches`, one per physics task): the
    /// first's, unless a caller walking several characters back at once gives each of its tasks its own - as the
    /// physics' tasks have theirs.
    task: usize = 0,

    pub fn init(
        gpa: Allocator,
        m: *const rbt.Model,
        width: usize,
    ) !DecisionAdjointScratch {
        var step: rbt.StepAdjointScratch = try .init(gpa, m);
        errdefer step.deinit(gpa);
        var servo: rbt.ServoAdjointScratch = try .init(gpa, m);
        errdefer servo.deinit(gpa);
        const dof_count: usize = m.dof_count;
        const joint_numbers: usize = actionSize(m);
        const total: usize = 9 * dof_count + 2 * width + joint_numbers + m.limb_count;
        const numbers: []f32 = try gpa.alloc(f32, total);
        var next_free: usize = 0;
        const Carve = struct {
            /// The next `count` numbers of the block.
            fn take(block: []f32, cursor: *usize, count: usize) []f32 {
                const taken: []f32 = block[cursor.*..][0..count];
                cursor.* += count;
                return taken;
            }
        };
        const scratch: DecisionAdjointScratch = .{
            .step = step,
            .servo = servo,
            .after_positions = Carve.take(numbers, &next_free, dof_count),
            .after_velocities = Carve.take(numbers, &next_free, dof_count),
            .before_positions = Carve.take(numbers, &next_free, dof_count),
            .before_velocities = Carve.take(numbers, &next_free, dof_count),
            .torques = Carve.take(numbers, &next_free, dof_count),
            .servo_positions = Carve.take(numbers, &next_free, dof_count),
            .servo_velocities = Carve.take(numbers, &next_free, dof_count),
            .targets = Carve.take(numbers, &next_free, dof_count),
            .target_velocities = Carve.take(numbers, &next_free, dof_count),
            .applied = Carve.take(numbers, &next_free, width),
            .given = Carve.take(numbers, &next_free, width),
            .offsets = Carve.take(numbers, &next_free, joint_numbers),
            .stiffness = Carve.take(numbers, &next_free, m.limb_count),
            .numbers = numbers,
        };
        return scratch;
    }

    pub fn deinit(scratch: *DecisionAdjointScratch, gpa: Allocator) void {
        gpa.free(scratch.numbers);
        scratch.servo.deinit(gpa);
        scratch.step.deinit(gpa);
        scratch.* = undefined;
    }
};

/// THE TRACKING's ADJOINT SCRATCH (`Fleet.trackingGradient`): the bodies' cotangents, the tree's sweeps' own, and the
/// character's state as the tracking reads it. Allocated once for a model from `gpa`, freed by `deinit`.
pub const TrackingAdjointScratch = struct {
    bodies: rbt.BodyStateCotangents,
    tree: rbt.TreeAdjointScratch,
    sim: State,

    pub fn init(gpa: Allocator, m: *const rbt.Model) !TrackingAdjointScratch {
        var bodies: rbt.BodyStateCotangents = try .init(gpa, m.body_count);
        errdefer bodies.deinit(gpa);
        var tree: rbt.TreeAdjointScratch = try .init(gpa, m);
        errdefer tree.deinit(gpa);
        const sim: State = try .init(gpa, m.body_count);
        const scratch: TrackingAdjointScratch = .{ .bodies = bodies, .tree = tree, .sim = sim };
        return scratch;
    }

    pub fn deinit(scratch: *TrackingAdjointScratch, gpa: Allocator) void {
        scratch.sim.deinit(gpa);
        scratch.tree.deinit(gpa);
        scratch.bodies.deinit(gpa);
        scratch.* = undefined;
    }
};

/// THE COTANGENTS AT A WINDOW's START (`Fleet.windowBackward`'s output, each overwritten): of the state its first
/// decision began from - the positions along their tangents, the velocities - of the action given before it, and of
/// the physics-rate filter's state then.
pub const WindowStartCotangents = struct {
    positions: []f32,
    velocities: []f32,
    given_before: []f32,
    applied_before: []f32,
};

/// A WINDOW's ADJOINT SCRATCH (`Fleet.windowBackward`): a decision's own (`DecisionAdjointScratch`), and the cotangents
/// at the end of the decision being reversed - what the decision after it handed back, and its own tracking: the
/// state's (nv each) and the actions' (the action's width each). Allocated once for a model and an action's width from
/// `gpa`, freed by `deinit`.
pub const WindowAdjointScratch = struct {
    decision: DecisionAdjointScratch,
    end_positions: []f32,
    end_velocities: []f32,
    end_given: []f32,
    end_applied: []f32,
    /// The four slices' block - what `deinit` frees with the decision's scratch.
    numbers: []f32,

    pub fn init(
        gpa: Allocator,
        m: *const rbt.Model,
        width: usize,
    ) !WindowAdjointScratch {
        var decision: DecisionAdjointScratch = try .init(gpa, m, width);
        errdefer decision.deinit(gpa);
        const dof_count: usize = m.dof_count;
        const numbers: []f32 = try gpa.alloc(f32, 2 * dof_count + 2 * width);
        const scratch: WindowAdjointScratch = .{
            .decision = decision,
            .end_positions = numbers[0..dof_count],
            .end_velocities = numbers[dof_count..][0..dof_count],
            .end_given = numbers[2 * dof_count ..][0..width],
            .end_applied = numbers[2 * dof_count + width ..][0..width],
            .numbers = numbers,
        };
        return scratch;
    }

    pub fn deinit(scratch: *WindowAdjointScratch, gpa: Allocator) void {
        gpa.free(scratch.numbers);
        scratch.decision.deinit(gpa);
        scratch.* = undefined;
    }
};

/// A DECISION's OWN MEASURE, IN THE PLACE OF SuperMimic's TRACKING (`StepRecording.tracking_measure`): a learner whose
/// objective is not SuperMimic's tracking - DynaFlow+'s, beta less a squared distance in a chunk's space
/// (dynaflow_plan.md 5.5, `robot_dynaflow.ChunkTerms`) - hands the step its own, measured where SuperMimic's is: at the
/// decision's end, before any restart (`Fleet.keepDecisionEnd`). `measureFn` returns character `env`'s value and
/// writes its gradient in the character's positions, along their tangents, and in its velocities - nv numbers each,
/// overwritten - as `Fleet.trackingGradient` does. `context` is the learner's: whatever the measure reads, its fleet
/// among it.
pub const DecisionMeasure = struct {
    context: *anyopaque,
    measureFn: *const fn (
        context: *anyopaque,
        env: usize,
        out_positions: []f32,
        out_velocities: []f32,
    ) f32,

    /// Character `env`'s measure at its decision's end, and its gradient.
    pub fn measure(
        own: DecisionMeasure,
        env: usize,
        out_positions: []f32,
        out_velocities: []f32,
    ) f32 {
        return own.measureFn(own.context, env, out_positions, out_velocities);
    }
};

/// EVERY CHARACTER's DECISION KEPT FOR ITS BACKWARD, AS THE FLEET STEPS (`Fleet.recording`, `Fleet.step`): what
/// `Fleet.decideRecorded` keeps of one character's decision, kept of every character's by the fleet's own step - on
/// its threads, with its judging and its restarts - and with it what a window's objective reads where each decision
/// ends, measured before an ended episode restarts:
///
///     records        a record a character: its physics steps' starts and aims, the action given and the frame time.
///                    The choice and the action given before are the caller's to write: the fleet is given actions
///                    already blended
///     tracking       SuperMimic's tracking total at the decision's end, a number a character
///     termination    SuperMimic's soft termination there (`rbt.superMimicSoftTermination`), a number a character
///     gradients      each one's gradient in the character's positions, along their tangents, and in its velocities -
///                    nv numbers a character each (`Fleet.keepDecisionEnd`)
///
/// The slices are the caller's, each character's numbers at its place; `scratch` is the measuring loop's, one thread's.
pub const StepRecording = struct {
    records: []DecisionRecord,
    tracking: []f32,
    termination: []f32,
    tracking_positions: []f32,
    tracking_velocities: []f32,
    termination_positions: []f32,
    termination_velocities: []f32,
    scratch: *TrackingAdjointScratch,
    /// A LEARNER's OWN MEASURE in the tracking's place (`DecisionMeasure`): null - SuperMimic's tracking total, as
    /// always - unless a learner's objective is another (dynaflow_plan.md 5.5, DF4).
    tracking_measure: ?DecisionMeasure = null,
    /// WHETHER SuperMimic's TRACKING TOTAL COUNTS THE REWARD's JOINT-LIMIT PENALTY (robotgpu_plan.md v8, D16): its
    /// value at `SuperMimicScales.joint_limit_weight` in the tracking, its slope in the tracking's gradient
    /// (`Fleet.trackingGradientOfState`). Off - the tracking terms alone, as N4a's objective has always been. A
    /// learner's own measure ignores it.
    counts_joint_limit: bool = false,
    /// WHETHER THE DECISION's END IS MEASURED (`Fleet.keepDecisionEnd`): the tracking and the soft termination with
    /// their gradients, what a window's objective reads - always, for a learner. Off: the decision's record alone
    /// (`records`), for a check of the record itself on a model whose bodies hold more than one joint, where the
    /// measures' backward does not go (`rbt.bodyStatesBackward`) - robotgpu's step record against the CPU fleet's
    /// (robot_latent_kit_tests' `expectTwinStepRecordIsTheFleets`, on the humanoid).
    measures_decision_end: bool = true,
};

/// A FLEET's CHARACTERS SHARED AMONG ITS THREADS, a few at a time as each thread finishes the ones it had: a character
/// in contact costs several times one in the air, so equal shares handed out at the start leave every thread waiting
/// for the unluckiest at each physics step. What a character's work writes is its own and its thread's scratch, so
/// who does it changes no number.
pub const CharacterQueue = struct {
    count: usize,
    next: std.atomic.Value(usize) = .init(0),
    /// The characters taken at once: few enough to even out, enough that the counter is not what the threads do.
    taken_at_once: usize = 4,

    /// CHARACTERS [`first`, `end`), a queue's taking.
    pub const Taken = struct { first: usize, end: usize };

    /// The next characters, no other thread's - or null, none left.
    pub fn take(queue: *CharacterQueue) ?Taken {
        const first: usize = queue.next.fetchAdd(queue.taken_at_once, .monotonic);
        if (first >= queue.count) {
            return null;
        }
        return .{ .first = first, .end = @min(first + queue.taken_at_once, queue.count) };
    }
};

/// A BODY FALLEN IN GENO's OWN PHYSICS, FOR A FALLEN START (`Fleet.fallen_poses`): the coordinates and velocities it
/// begins with - a limp fall's, a lie no take holds - and the moment of a clip it is to rise by, a take's get-up from
/// the pose nearest its own.
pub const FallenPose = struct {
    positions: []const f32,
    velocities: []const f32,
    clip: usize,
    frame: usize,
};

/// AN EPISODE BEGUN ON A BODY ANOTHER LEFT (`Fleet.Options.carry_on`; robotgpu_plan.md v9's 4.11). A start on its clip
/// (reference-state initialisation) throws away the body the last episode ended in - so a learner meets the states its
/// own drift leads to only up to the moment an episode ends on them, and a policy played free lives in nothing else. A
/// share of the ordinary starts takes such a body instead - lost while still on its feet, out of time, or down - moving
/// as it moved, and places on it the moment of the character's own clip NEAREST it, as motion matching picks a frame
/// (Clavet 2016; `MatchingTable`). What is learned there is the way back to the clips from where the policy really goes
/// - and, the body being any clip's, the change from one motion to another.
pub const CarryOn = struct {
    /// The share of the ordinary starts begun so. 0: none, and no body is kept.
    share: f32 = 0,
    /// The farthest the nearest moment may be from the body, in metres (`MatchingTable.Moment.distance`): past it
    /// another body is drawn, `tries` in all, and then the start is an ordinary one - a body toppling over has no walk
    /// to go on with.
    farthest: f32 = 0.3,
    tries: u32 = 4,
    /// How many bodies are kept: the last to have been left.
    kept_bodies: u32 = 512,

    /// Whether any start is begun so.
    pub fn isOn(carry_on: CarryOn) bool {
        return carry_on.share > 0;
    }
};

/// A REFERENCE LOST ON A SLOT (`Fleet.Options.slots`): whose, and at which of the slot's frames.
pub const SlotLoss = struct { character: u32, frame: u32 };

/// A BODY AS THE SIMULATOR HOLDS IT: its coordinates and its velocities.
pub const BodyState = struct {
    positions: []const f32,
    velocities: []const f32,
};

/// A BODY AN EPISODE LEFT (`CarryOn`): its coordinates and its velocities, what its filters held, and how it looks
/// (`MatchingTable.lookInto`).
const LeftBody = struct {
    positions: []f32,
    velocities: []f32,
    applied_action: []f32,
    previous_action: []f32,
    look: []Vec,
};

/// THE MOMENTS A CARRIED-ON EPISODE MAY GO ON BY (`CarryOn`): every clip's frames, `seconds_apart` apart, each as its
/// bodies LOOK from the root's trajectory frame (`rbt.trajectoryOf`: the root's point on the floor, its turn about the
/// vertical) - so that two moments are compared as they would stand once one is placed on the other.
pub const MatchingTable = struct {
    /// Every moment's look, `vectors_a_look` a moment, and its frame in its clip; the clips' moments one clip after
    /// another, clip c's from `clip_starts[c]` to `clip_starts[c + 1]`.
    looks: []const Vec = &.{},
    frames: []const u32 = &.{},
    clip_starts: []const usize = &.{},
    vectors_a_look: usize = 0,

    const seconds_apart: f32 = 1.0 / 15.0;
    /// What a velocity counts for: two bodies a metre a second apart are this many metres apart.
    const velocity_seconds: f32 = 0.15;
    /// The last moments of a clip are nobody's: an episode begun there would end at once.
    const seconds_left: f32 = 1.0;

    /// A MOMENT: its frame, and how far it is from the body it was found for - the root mean square, over the bodies,
    /// of the distance between their places and (`velocity_seconds`) between their velocities, in metres.
    pub const Moment = struct { frame: usize, distance: f32 };

    /// HOW `state`'s BODIES LOOK, from its body `root`'s trajectory frame: each body's place, then its velocity times
    /// `velocity_seconds` - the world's body left out. `out` is `vectorsALook` long.
    pub fn lookInto(state: State, root: usize, out: []Vec) void {
        const root_pose: rbt.Pose = .{ .pos = state.positions[root], .rot = state.rotations[root] };
        const frame: rbt.Pose = rbt.trajectoryOf(root_pose);
        const into_frame: Quat = conjugate(frame.rot);
        const counted: Vec = splat(velocity_seconds);
        for (state.positions[1..], state.velocities[1..], 0..) |position, velocity, body| {
            const place: Vec = rotate(into_frame, position - frame.pos);
            const turned_velocity: Vec = rotate(into_frame, velocity);
            out[2 * body] = vec(place[0], place[1], place[2]);
            out[2 * body + 1] = counted * vec(turned_velocity[0], turned_velocity[1], turned_velocity[2]);
        }
    }

    /// The vectors of a look at a model of `body_count` bodies, the world among them.
    pub fn vectorsALook(body_count: usize) usize {
        return 2 * (body_count - 1);
    }

    /// CLIP `clip`'s MOMENT NEAREST `look` - or null, a clip too short to hold one. Every moment is read: a clip has a
    /// thousand or two, and a round of training some tens of starts.
    pub fn nearest(table: MatchingTable, clip: usize, look: []const Vec) ?Moment {
        var nearest_moment: ?usize = null;
        var least: f32 = inf(f32);
        for (table.clip_starts[clip]..table.clip_starts[clip + 1]) |moment| {
            const theirs: []const Vec = table.looks[moment * table.vectors_a_look ..][0..table.vectors_a_look];
            var squares: Vec = vec_zero;
            for (theirs, look) |their_vector, own_vector| {
                const apart: Vec = their_vector - own_vector;
                squares += apart * apart;
            }
            const sum: f32 = squares[0] + squares[1] + squares[2];
            if (sum < least) {
                least = sum;
                nearest_moment = moment;
            }
        }
        const found: usize = nearest_moment orelse return null;
        const body_count: f32 = 0.5 * _f32(table.vectors_a_look);
        return .{ .frame = table.frames[found], .distance = @sqrt(least / body_count) };
    }
};

/// WHICH FRAMES A FLEET's METRES ARE MEASURED FROM (`Fleet.Options.metres_from`, `rbt.metresScale`): its standing
/// root height is the median of its clips' root heights - over EVERY FRAME, or over its STANDING FRAMES alone, those
/// whose root is at half its highest height or more (`standingRootHeights`). The median shrugs off a few lying frames,
/// not minutes of them: Geno's fall-and-get-up take, alone, measures 0.47 of the G1's metres against the dance's 1.02 -
/// its fall's leash under half the dance's, and a fleet training on falls and get-ups (the fifteenth night's get-up
/// run) ends its episodes two to two and a half times as often. Measured from its standing frames, a get-up's metres
/// are the standing body's, as the dance's are.
pub const MetresFrom = enum {
    every_frame,
    standing_frames,
};

/// A standing root against a lying one (`standingRootHeights`): at this share of the highest root height or more.
pub const standing_root_share: f32 = 0.5;

/// THE STANDING FRAMES' ROOT HEIGHTS (`MetresFrom.standing_frames`): of `heights`, those at `standing_root_share` of
/// the highest or more, in their order, into `out` (as long as `heights`); the slice of `out` they fill.
pub fn standingRootHeights(heights: []const f32, out: []f32) []f32 {
    var highest: f32 = 0;
    for (heights) |height| {
        highest = @max(highest, height);
    }
    const least_standing: f32 = standing_root_share * highest;
    var count: usize = 0;
    for (heights) |height| {
        const stands: bool = height >= least_standing;
        if (stands) {
            out[count] = height;
            count += 1;
        }
    }
    return out[0..count];
}

/// A fleet of characters tracking clips, stepping together and filling a `Replay`.
///
/// The loop per character per frame: take an action, turn it into PD targets on the reference
/// (`applyAction`), drive the servo (`pdTorques`), step, record, and look at the result - if the
/// reference has been lost, start a new episode somewhere else in a clip; every so often, shove it.
/// Resets and shoves both begin a new segment.
///
/// Actions come from outside, in one flat array for the whole fleet, because that is the shape the
/// GPU version wants and there is no reason to learn a different one here: `observe`, then act,
/// then `step`.
pub const Fleet = struct {
    pub const Options = struct {
        envs: usize = 16,
        capacity: usize = 1024,
        /// How far one unit of action reaches, in radians. The LEARNER's (see `Task` for why it is not the task's).
        action_scale: f32 = 0.2,
        /// THE ACTION FILTER AT THE PHYSICS RATE (`rbt.filterAction`), FOR THE JOINTS' OFFSETS: before each physics
        /// step a character's applied offsets move this share of the way to what its policy asked, and the servo's
        /// targets are formed from the applied ones. 1 is no filter - the asked action applied exactly - and the
        /// default: no learner models this filter yet (its world model learns from the decisions' asked actions, blind
        /// to how far each physics step has moved them - with it on, a skip model's loss stops falling). The smoothing
        /// training uses is the decision-rate filter (the trainer's `filter`, the kit's `filter` and
        /// `stiffness_filter`), modelled exactly. A run parameter, as `stiffness_filter` is.
        action_filter: f32 = 1.0,
        /// THE LIMBS' STIFFNESS FILTER: the share for each limb's stiffness, at the physics rate as `action_filter` is
        /// for the joints' offsets, set on its own - a stiffness may want to move faster or slower than a pose. 1, no
        /// filter, by default, for the reason `action_filter` gives. A run parameter, as `action_filter` is.
        stiffness_filter: f32 = 1.0,
        /// A STIFFNESS PER LIMB in the action (variable-stiffness locomotion, after Spoljaric, Yan & Lee 2025): with it
        /// on, the action has one more number per limb after the joints' offsets (`actionWidth`) - each limb's
        /// stiffness s, which sets its servo's spring to the law's frequency times 3^(s/4), filtered with the offsets.
        /// Off, the action is the offsets alone and every spring is at the law's frequency.
        limb_stiffness: bool = false,
        /// How the action's joints' numbers command the servo (`CommandForm`): an offset on the reference, or a pose
        /// command reached along each decision's ramp - from its ranges' middle, or from the body's own pose. A fleet
        /// commanded by pose begins each episode with its start pose's command applied (`startEpisodeAt`).
        command: CommandForm = .tracker,
        /// How far each ball's rotation box reaches past its captures, per rotation-vector component, in radians
        /// (`rbt.rotationBoxes`): the clamp's and the soft limit's margin.
        rotation_box_margin: f32 = 0.1745,
        /// ANOTHER FLEET's ROTATION BOXES, in place of this fleet's clips' (`rbt.rotationBoxes`), a box a joint:
        /// copied by `init`. A pose command is a place in the boxes, so a judge's fleet of one clip given its
        /// training fleet's judges a policy commanded by pose in the ranges it trained in (dynaflow_plan.md 12.6,
        /// 2a). Null, the fleet measures its own from its clips.
        rotation_boxes: ?[]const ?rbt.RotationBox = null,
        /// WHICH OF ITS CLIPS' FRAMES THE FLEET's METRES ARE MEASURED FROM (`MetresFrom`, `metres_scale`): every
        /// frame - the median root height, which a few lying frames move little - or its standing frames alone, for
        /// clips that lie for minutes.
        metres_from: MetresFrom = .every_frame,
        /// What the characters are asked to do and when they have failed - see `Task`.
        task: Task = .{},
        /// How a character's heading is read off its root, wherever one is (`Fleet.headingRad`). A policy is played
        /// with the one it was trained with.
        heading: Heading = .flattened,
        /// Whether the fleet keeps where each character was at its last `decisions_kept_behind` decisions
        /// (`placeBehind`), for a policy that reads the path behind it.
        keeps_path: bool = false,
        /// Whether each decision's TRACKING QUALITY is measured (`quality`, `measureQuality`): the judge's fleets
        /// (`judgeOptions`) - a training fleet has no use for it.
        measures_quality: bool = false,
        /// Which clip each new episode is on (`ClipAssignment`).
        clip_assignment: ClipAssignment = .random,
        /// The first clip an episode may start on: the clips before it are JUDGED ALONE - held for whatever judges
        /// the fleet's clips by index, never started on, never a fallen start's (`findLyingFrames`). A fleet that
        /// trains on a kinematic flow's rollouts keeps the motion capture it is judged on first (geno_trainer's
        /// `RunClips`); 0, every clip is trained on.
        first_trained_clip: usize = 0,
        /// The end of the TRAINED clips (`trainedClipEnd`): the clips from it on are A WAY's ALONE - a kinematic
        /// flow's get-ups, which the ways' rule rises by (`WayClips.flow_rises`) - never started on, never blended
        /// to, never a fallen start's. Null, the trained clips run to the last.
        trained_clip_end: ?usize = null,
        /// THE STARTS HELD FOR THE JUDGED CLIPS (`rbt.JudgedStarts`): this share of the starts on the clips before
        /// `judged_clip_end` - the motion the judge reads and its mirror images - however many clips are trained
        /// besides; the rest drawn over every trained clip as before. Only where the judged clips are trained on
        /// (`first_trained_clip` 0). A share of 0, none.
        judged_start_share: f32 = 0,
        judged_clip_end: usize = 0,
        /// THE PHYSICS' TASKS: how many parts the characters are split into for their physics steps, each part on a
        /// thread of `Fleet.physics_io` when the fleet is given one - 1 is one loop on the calling thread, as on the
        /// web. Only the integration runs apart: recording, measuring, ending, restarting and pushing - every random
        /// draw - stay on the calling thread in the characters' order, so the fleet's numbers are the same, to the
        /// bit, whatever this is.
        physics_threads: u32 = 1,
        /// Where each new episode starts along its clip (`ResetCurriculum`): uniform, unless a curriculum is given.
        curriculum: ResetCurriculum = .{},
        /// The model's body names, indexed like its bodies (`robot_mjcf.Imported.names`) - needed only to resolve
        /// `task.contact_exempt`, which names bodies; a task that exempts nothing needs none.
        body_names: []const []const u8 = &.{},
        /// Every reset pushed off the reference (`perturbStart`) - DReCon's perturbed starts. None by default.
        start_noise: StartNoise = .{},
        /// Pushes from outside (`Pushes`): none by default.
        pushes: Pushes = .{},
        /// The reference's skips (`ReferenceSkips`): none by default.
        skips: ReferenceSkips = .{},
        /// The reference's blends (`ReferenceBlends`): none by default. Not with the servo's feedforward, which is the
        /// captured clip's velocity.
        blends: ReferenceBlends = .{},
        /// The drifted starts (`rbt.DriftStarts`, the return lane's): none by default. A drifted episode's reference
        /// is moved along the floor at its start (`rbt.drawStartDrift`), once the pushes have begun.
        drift_starts: rbt.DriftStarts = .{},
        /// The fallen starts (`rbt.FallenStarts`, the return lane's other half): none by default. A fallen episode's
        /// character begins on one of the lying frames (`Fleet.lying_frames`), its reference the episode's drawn
        /// moment placed on it (`placeReferenceOnCharacter`), once the pushes have begun; it is neither drifted nor
        /// pushed at its start.
        fallen_starts: rbt.FallenStarts = .{},
        /// EACH CHARACTER ON A SLOT OF ITS OWN (robotgpu_plan.md v10, 4.4): a clip a second or two long, its frame 1
        /// the present, which its owner writes again between decisions while the character lives on
        /// (`robot_stream.Stream`, `turnSlotsOver`). An episode then begins where the slot's time is, never at a drawn
        /// frame; the trained clips are the slots, as many as characters, each character's its own
        /// (`ClipAssignment.by_character`); and what a slot cannot hold is off - starts fallen, drifted or carried on,
        /// blends, skips and the curriculum: its owner asks for the motions. Every reference lost is kept for it
        /// (`slotLosses`). The CPU fleet's alone. Off by default.
        slots: bool = false,
        /// THE EPISODES CARRIED ON (`CarryOn`): the share of the ordinary starts begun on a body another episode left,
        /// the nearest moment of the character's own clip placed on it. None by default. The CPU fleet's alone.
        carry_on: CarryOn = .{},
        /// WHAT THE PUSHES' BRAKE COUNTS AGAINST THEM (`rbt.PushBrake`): every reference lost, as the brake's rule has
        /// it - or, true, a fall alone (`Fleet.fallen`): a watched push whose character is lost on its feet, its
        /// reference drifted away from it, says nothing. For characters that often act without seeing their reference:
        /// they leave it pushed or not, and that is no failure of theirs. Off by default. The CPU fleet's alone.
        brake_counts_falls: bool = false,
        /// THE REFERENCE's SPEED: each episode's drawn uniform in [1 - this, 1 + this] (`rbt.drawReferenceSpeed`), the
        /// reference played at it (`rbt.ReferencePlayhead`) - every tempo between the two from the clips as captured.
        /// 0: every episode at the clips' own speed. Not with the servo's feedforward, which is the captured clip's
        /// velocity (`Gains.velocity_feedforward`).
        reference_speed_range: f32 = 0,
        /// THE REFERENCE HELD (robotgpu_plan.md v9's B4b): each episode's reference stands at its start's frame, its
        /// playhead at speed 0 - so it never reaches its clip's end, and a fall is SuperMimic's against that frame
        /// whatever the character does after it. A free generation's judge, its starts standing frames: the fall
        /// judged against standing, as a generation that follows no clip must be. Not with the servo's feedforward,
        /// nor with a speed drawn for each episode, skips or blends, which would move it on.
        reference_held: bool = false,
        /// Episodes end here even when tracking is fine, so no environment sits in one stretch of
        /// clip forever.
        max_steps: u32 = 600,
        /// WHETHER AN ENDED EPISODE RESTARTS its character (`restartEnded`): every learner's and judge's fleet does.
        /// Off - a viewer that restarts a character only when asked (`restart`) - an episode never ends: a lost
        /// reference is still judged and counted (`failures`) at every step it stays lost, the character lives on
        /// wherever it is, and the reference holds its clip's last frame once it gets there
        /// (`advanceReferenceFrame`). Read at every step, so a viewer may turn it on and off as it runs.
        restarts_episodes: bool = true,
        /// THE CLOCK: physics steps per DECISION. One `step` is one decision: the targets it is given are held for this
        /// many physics steps, the reference advancing by a frame each, and the record, the reward, the termination
        /// and the episode's end come once, at the decision's end. Every count of steps in these options
        /// (`max_steps`, `aftermath_steps`, `return_steps`, the termination's grace, the replay's capacity) then counts
        /// decisions. 1: a decision every physics step; 2: the policy at 30 Hz over 60 Hz physics.
        decide_every: u32 = 1,
        seed: u64 = 1,
        /// Physics steps a character lives on after its reference is LOST before its episode ends (`End.aftermath`).
        /// The step the failure rule fires is the failure, counted once; the character is then simulated and
        /// rewarded as usual - its fall, under the task's reward - and only after that is the episode cut and the
        /// character restarted. A learner that values a state by what follows it then sees in its own data what
        /// losing the reference leads to, with no notion of termination. Zero ends the episode at the loss itself,
        /// as every fleet always has: the judge and the learners that terminate keep it.
        aftermath_steps: u32 = 0,
        /// The share of the fleet's characters that keep that aftermath: the first round(share x envs) of them. The
        /// others end their episodes at the loss, as a fleet with no aftermath does - a POPULATION in one fleet, the
        /// resetting ones keeping the data near the reference, the living-on ones bringing falls and what follows.
        aftermath_share: f32 = 1.0,
        /// THE RETURN: steps in a row a character in its aftermath must track within the failure rule again to have
        /// RETURNED to the reference - its aftermath ends there and its EPISODE GOES ON, a later loss counting as a new
        /// failure; an aftermath that runs out first ends its episode, a failure to return. Each step of an aftermath
        /// asks the rule the other way round: not "is the reference lost?" but "is it held again?" - the reference
        /// running on all the while, so a return is to where the motion has got to, not to where it was lost. 0: no
        /// returns, every aftermath ending its episode as it always has.
        return_steps: u32 = 0,
    };

    gpa: Allocator,
    /// Everything the fleet owns comes from here, and goes back in one call. A dozen buffers
    /// allocated one at a time is a dozen chances to leak the previous eleven when the thirteenth
    /// fails; an arena has one.
    arena: SnugArena,
    /// ONE ARENA PER CHARACTER, for everything its physics step can allocate from - its data, its collision world (and
    /// that world's per-step scratch arena), its bridge - each backed by the fleet's `gpa` directly. Characters step on
    /// several threads at once (`Options.physics_threads`), and an arena is not safe to allocate from on two threads:
    /// with every character's allocations in an arena of its own, the only allocator two steps can reach at once is
    /// `gpa`, which must therefore be thread-safe (Zig's general-purpose allocators are) whenever the fleet has
    /// threads.
    character_arenas: []SnugArena,
    m: *rbt.Model,
    /// The clips themselves are BORROWED - they must outlive the fleet, and they are read every
    /// step - but the list of them is COPIED into the fleet's own memory. A caller naturally builds
    /// that list as a little local array (`&.{&clip}`), and a fleet that kept the caller's slice
    /// would be holding a pointer into a stack frame that is gone the moment the caller returns.
    /// The first phone page did exactly that, and read garbage for its clips on the first step.
    clips: []const *const dance.Clip,
    /// The character's root body, from the model rather than from an assumption about index 1.
    root: usize,
    /// The root's up axis in its own frame (`rbt.rootUpAxis`), which SuperMimic's tilt is read along.
    root_up: Vec,
    /// THE ROBOT's METRES AGAINST SUPERMIMIC's (`rbt.metresScale`): its root's median height over every frame of the
    /// fleet's clips, over the G1's standing root - what SuperMimic's falls, in the G1's metres, are scaled by.
    metres_scale: f32,
    /// THE TASK's OWN LIMITS, as the task wrote them (`Task.termination`): the episodes' rule where the task keeps them
    /// (`TerminationRule.task_limits`), and otherwise watched beside the rule that took their place
    /// (`outside_own_limits`) - so that a judge whose episodes end at a fall still sees where the reference was lost.
    own_limits: Termination,
    /// SUPERMIMIC's FALL in the fleet's metres (`fallTermination`): the rule its episodes end at where the task asks
    /// for it, and otherwise watched beside the task's own limits (`fallen`) - so that a probe on the task's limits
    /// still sees which of the characters that lost the reference fell, and which drifted and stayed up.
    fall_limits: Termination,
    /// THE ROOT's FACING in its own frame (`rbt.rootAxisAtRest` of `Task.rest_facing`), as `root_up` is its up: the way
    /// the character faces, once turned into the world by the root's rotation (`rootHeadingRad`).
    root_facing: Vec,
    options: Options,
    data: []rbt.Data,
    /// A collision world and a bridge PER ENVIRONMENT. In this engine the articulated-body
    /// dynamics (`robot`) and collision (`zimrphysics`) are separate things joined by a bridge:
    /// poses go out, contacts come back. A model with a floor geom in its text collides with
    /// nothing until somebody does that - which is how a fleet can run for thousands of frames in
    /// mid-air and look busy the whole time.
    worlds: []zimrphysics.World,
    bridges: []robot_physics.Bridge,
    clip_of: []usize,
    /// The reset curriculum's bins (`ResetCurriculum`), every clip's in a row: where each clip's bins begin
    /// (`bins_start`, one more than the clips - the last the total), each bin's running failure rate, and its long-run
    /// weight. Empty without a curriculum.
    bins_start: []usize,
    bin_returns: []f32,
    /// Scratch for one clip's bin probabilities at a start (`rbt.startBinMixture`), as long as `bin_returns`.
    bin_probabilities: []f32,
    /// Each bin's share of the hard draws (`rbt.startBinSoftmax`), refreshed once per decision with any start, after
    /// every finished episode is folded (`refreshStartBins`) - what every start of that decision reads.
    bin_softmax: []f32,
    /// THE STARTS BEFORE RECENT FAILURES (`rbt.StartCurriculumRule`'s failures): each bin's failure rate, and - through
    /// a decision - how many episodes ended in each bin and how many of them by failure, folded into the rates once
    /// every ending of the decision is counted (`foldStartBinFailures`).
    bin_failure_rates: []f32,
    bin_failed_counts: []f32,
    bin_ended_counts: []f32,
    /// Each character whose episode ended this decision, restarted once all of them are folded (`step`).
    ended_this_decision: []bool,
    /// EACH CHARACTER's EPISODE, for the curriculum: the bin it started in, its discounted return so far, the
    /// discount's power at its next decision, its rewards' sum and its decisions - folded into its start bin when it
    /// ends.
    start_bins: []usize,
    episode_discounted_returns: []f32,
    episode_discount_powers: []f32,
    episode_reward_sums: []f32,
    episode_decisions: []u32,
    bin_history_weights: []f32,
    /// EACH CHARACTER's REFERENCE PLAYHEAD (`rbt.ReferencePlayhead`): where its reference stands in its clip and the
    /// speed it plays at - and, kept from it at every change (`placePlayhead`), the clip time it reads: `frame`, and
    /// `phase`, the share of the way to the next frame. At the clips' own speed the phase is always 0.
    playheads: []rbt.ReferencePlayhead,
    frame: []u32,
    phase: []f32,
    /// EACH CHARACTER's REFERENCE PLACEMENT (`rbt.ReferencePlacement`) - where its motion's clip is placed in the
    /// world: none from an episode's start, the trajectory frame a blend ended on after one (`rbt.placementOnto`) - and
    /// its BLEND (`rbt.ReferenceBlend`), the motion it is leaving while one lasts.
    placements: []rbt.ReferencePlacement,
    blends: []rbt.ReferenceBlend,
    /// EACH CHARACTER's OWN PLACE ON THE LAND (`Task.ground`), its owner's to change between two decisions - never
    /// between a decision and its backward - and THE LEVEL his heights are read from (`takeLevel`), which a chunk's
    /// learner takes as the chunk begins and which stands still until the next. A flat floor's are 0.
    ground_places: []robot_ground.Place,
    levels: []f32,
    /// HOME AND THE WAY. A character that lost its reference may be given A WAY back - another motion placed on it,
    /// for its tracker to follow home (`beginWay`): a get-up where it lies, a walk toward where its reference went.
    /// From then on its reference IS the way: what the servo aims at, what the policy reads as its goal, what the
    /// reward judges and what its records hold. HOME is the reference it had: it goes on playing at its own time,
    /// and it is what the character has to come back to - its clip (`home_clips`) and its clock (`home_clocks`), kept
    /// and stepped beside the way while `follows_way` is set. The episode's rule - is the reference held again? - and
    /// the gap the return's potential is made of are read against home (`homeReferenceAt`, `return_gaps`). A
    /// character that follows no way is at home on its reference: its home is its reference's own clip and clock
    /// (`homeClipOf`, `homeClockOf`).
    follows_way: []bool,
    home_clips: []usize,
    home_clocks: []rbt.ReferenceClock,
    /// EACH CHARACTER's GAP FROM HOME at its last decision's end (`rbt.ReturnGap`, `rbt.returnGapOf`): the floor left
    /// to walk, the bearing and the heading left to turn, the head height left to rise.
    return_gaps: []rbt.ReturnGap,
    /// Ways begun since the fleet was made (`beginWay`), for a log.
    ways_begun: u64 = 0,
    segment: []u32,
    steps: []u32,
    next_segment: u32,
    /// The hours this fleet's training has run, told each round by the program that trains (`tellTraining`: the
    /// trainer's clock, saved with its run). 0 for a fleet nobody trains with.
    training_hours: f32 = 0,
    /// THE PUSHES' TOP (`rbt.PushTop`): how far the range of push speeds has opened - along the training clock,
    /// held by the brake. Fully open for a fleet whose pushes have no line (`Pushes.full_hours` 0).
    push_top: rbt.PushTop = .{},
    /// The pushes given at random or on the schedule, and their speeds' sum - what a run's log reads the
    /// perturbations it met from.
    pushes_given: u64,
    push_speed_sum: f64,
    /// The reference's skips given, and their lengths' sum in frames.
    skips_given: u64 = 0,
    skip_frames_sum: u64 = 0,
    /// The reference's blends begun.
    blends_given: u64 = 0,
    /// The episodes begun drifted (`Options.drift_starts`).
    drifted_starts: u64 = 0,
    /// The episodes begun fallen (`Options.fallen_starts`), and the table of lying frames they begin on - every lying
    /// frame of every trained clip, in clip order (`findLyingFrames`, in the fleet's arena; none without fallen
    /// starts). A device's tables hold the same entries in the same order (robotgpu's `ClipPoses.lying_frames`).
    fallen_starts: u64 = 0,
    lying_frames: []const rbt.LyingFrame = &.{},
    /// EACH CHARACTER's LAST PUSH (`push`) in its episode: the decisions since - the most a count holds before any -
    /// the velocity it gave, along the floor, and the share of its way the reference has slid (`slideWithPush`).
    decisions_since_push: []u32,
    push_velocities: [][2]f32,
    push_slid: []f32,
    /// WHO IS NOT PUT BACK when he strays from his reference (`Task.drift_end`): his episode ends there as another's
    /// does, and the next begins where he is, as he is (`goOnFromHere`). Set between two decisions by who trains
    /// (`robot_dynaflow_learner.GoingOn`); none as the fleet is made.
    goes_on: []bool,
    /// Who did so at the last decision: whoever writes his reference now begins another on his body
    /// (`robot_stream.Stream.answerStrayed`).
    went_on: []bool,
    /// THE FALLEN STARTS FROM PHYSICS (`FallenPose`), the caller's, given after `init`: where there are any, a fallen
    /// episode begins on one of them with its own get-up for a reference, in place of a lying frame under the episode's
    /// drawn moment. None: as before.
    fallen_poses: []const FallenPose = &.{},
    /// THE SLOTS (`Options.slots`): the references lost since they were last turned over, `slot_loss_count` of them
    /// (`slotLosses`), and a scratch a thread to read their roots with (`turnSlotsOver`). Empty without slots.
    slot_losses: []SlotLoss = &.{},
    slot_loss_count: usize = 0,
    slot_references: []ReferenceScratch = &.{},
    /// THE BODIES EPISODES LEFT (`CarryOn`): the last `Options.carry_on.kept_bodies` of them, `bodies_left` counting
    /// every one kept so far (the next goes where the count, turned round their number, says); the moments they may go
    /// on by; and the episodes begun on one, with their distances' sum. Empty where no start is carried on.
    left_bodies: []LeftBody = &.{},
    bodies_left: usize = 0,
    matching: MatchingTable = .{},
    carried_starts: u64 = 0,
    carried_distance_sum: f64 = 0,
    /// THE RETURN LANE's COUNTS: each character's episode's kind of start (`rbt.StartKind`) - its restart's, or a
    /// device's as its host makes the draw again (`robotgpu_host.countTrainerDecisions`) - and the returns of the
    /// drifted and the fallen episodes, among `returns`.
    start_kinds: []rbt.StartKind,
    drifted_returns: u64 = 0,
    fallen_returns: u64 = 0,
    /// THE COUNTS BY GROUP (`rbt.ReturnGroup`): each character's episode's group - drawn as its kind is, or the
    /// student's, as a device's host names a lane's character - and the starts and returns of the episodes drawn
    /// ruled and of the student's, each among the totals above. The planned half's are the totals less the two
    /// (`plannedLane`). Where no planners choose ways the halves are alike; where no student acts, its counts stay
    /// zero.
    start_groups: []rbt.ReturnGroup,
    ruled_lane: LaneCounts = .{},
    student_lane: LaneCounts = .{},
    /// THE CHARACTERS A POSE STUDENT ACTS IN, the fleet's first, on a device with a lane (`setStudentCharacters`):
    /// their episodes are the student's group, whatever half would be drawn for them. None by default.
    student_characters: usize = 0,
    /// THE RISES BY THEIR ORIGIN (`RiseOrigin`), on a device whose host gives ways (`noteRiseOf`): each character's
    /// rise under way - the latest begun since its episode began or its last return, or none - and the run's counts
    /// of them (`RiseCounts`): what returns each kind of rise brings back.
    rise_origins: []?RiseOrigin,
    rises: RiseCounts = .{},
    /// The watched pushes ended so far - kept, returned or failed - and those of them the characters came back from
    /// (`rbt.PushBrake`): the fleet's own, or a device's as its host reports them (`noteWatchedPush`).
    watched_pushes_settled: u64 = 0,
    watched_pushes_came_back: u64 = 0,
    rng: Random.DefaultPrng,
    replay: Replay,
    /// Per-environment scratch, allocated once.
    sim_state: State,
    /// THE FLEET's REFERENCE SCRATCH (`ReferenceScratch`): `reference.state` the reference of the character last read
    /// (`referenceAt`), its coordinates in `reference.data` - what the step's judgement and quality read.
    reference: ReferenceScratch,
    /// HOME's REFERENCE SCRATCH: `home_reference.state` the home of the character last read (`homeReferenceAt`) - what
    /// the step judges a character that follows a way against.
    home_reference: ReferenceScratch,
    /// Each clip's root pose at every frame, the clips one after another from `clip_root_starts` - the roots a blend's
    /// trajectory frame steps by (`clipRootAt`).
    clip_roots: []rbt.Pose,
    clip_root_starts: []usize,
    /// Per body: exempt from `unexpected_contact` (`Task.contact_exempt`, resolved at init).
    contact_exempt: []bool,
    /// The head's body index (`Task.head_body`, resolved at init), or null: no head term.
    head: ?usize,
    /// The contact term's two feet (`Task.contact_feet`, resolved at init), or null: the robot names none.
    contact_feet: ?[2]usize,
    /// Scratch for a start's perturbation (`startAt`), on the calling thread.
    scratch: []f32,
    /// One physics scratch per task (`Options.physics_threads`, `DriveScratch`), and each character's flag of a
    /// collision world that failed in its step - raised on whichever thread, reported after they all finish.
    drive_scratches: []DriveScratch,
    drive_failed: []bool,
    /// A HAND ON EACH CHARACTER (`rbt.Pull`), or null: set by a viewer between steps - a mouse that has grabbed one
    /// of the character's bodies - and added to its joints' forces at each physics step, after the servo's
    /// (`driveOnce`). The fleet never sets one itself; every learner's fleet leaves them null.
    pulls: []?rbt.Pull,
    /// The threads the physics' tasks run on, given by the program that owns them (`Options.physics_threads`); null:
    /// every character's step on the calling thread.
    physics_io: ?Io = null,
    /// WHERE `step` KEEPS EVERY CHARACTER's DECISION FOR ITS BACKWARD (`StepRecording`), or null: nothing kept. Set
    /// by a learner that walks its windows back through the simulator, before each step it wants kept.
    recording: ?StepRecording = null,
    /// Each environment's reward on the last step, and whether its episode ended there - which a
    /// learner needs per environment, not averaged: an advantage is about one trajectory.
    rewards: []f32,
    /// Each environment's SUPERMIMIC REWARD for the step just taken (`SuperMimicScales`): the tracking terms' total
    /// and the two penalties - beside `rewards`, for the judge's measure of a run on SuperMimic's scale.
    super_mimic_rewards: []f32,
    /// Each environment's tracking quality after the step just taken (`QualityStep`), when the fleet measures it
    /// (`Options.measures_quality`).
    quality: []QualityStep,
    /// How many numbers each environment's action has (`actionWidth`): the joints' offsets, then each limb's
    /// stiffness where `Options.limb_stiffness` is on.
    action_width: usize,
    /// The action each environment was given at its previous step (`action_width` numbers each), for SuperMimic's
    /// action rate; zero at an episode's start (`startAt`).
    previous_actions: []f32,
    /// The action each environment's servo is driven by (`action_width` numbers each): the filter's state
    /// (`Options.action_filter`), moved toward the policy's action before each physics step; zero at an episode's
    /// start.
    applied_actions: []f32,
    /// THE ACTION EACH ENVIRONMENT's DECISION IS DRIVEN TOWARD where it is not the action given (`action_width`
    /// numbers each): commanded from the body's own pose, the given's joints' numbers added to the pose command of the
    /// pose the character stood in at its decision's start (`askedAction`); unused in every other form.
    asked_actions: []f32,
    /// EACH CHARACTER's EFFORT through the current decision (`rbt.EffortSums`), zeroed at each decision's start.
    effort_sums: []rbt.EffortSums,
    /// WHAT THE SAME DECISION COST EACH ONE's BODY (`rbt.BodyEffort`), without the flywheels that its servo turns.
    body_efforts: []rbt.BodyEffort,
    /// How hard each was helped in its last decision (`Task.help`), as a share of its weight: its physics steps' mean.
    helped_shares: []f32,
    /// How hard each was turned by it in the same steps (`Help.Given.turned`), their mean.
    helped_turns: []f32,
    /// The character's weight, its effort's torque scale (`rbt.characterWeight`).
    character_weight: f32,
    /// EACH BALL's ROTATION BOX over all the fleet's clips (`rbt.rotationBoxes`): its servo's targets clamped into it,
    /// its pose charged past it by SuperMimic's soft limit. Null for a joint that is not a ball.
    rotation_boxes: []?rbt.RotationBox,
    /// THE COUNTER-BASED DRAWS' STATE (`rbt.drawWord`): the run's seed folded to 32 bits; each character's episode
    /// number, advanced at each restart - the counter of every draw its start makes; the decision number, advanced at
    /// each step - the counter of a decision's pushes. No stream to carry: the device draws the same numbers.
    draw_seed: u32,
    episode_numbers: []u32,
    decision_number: u32,
    dones: []bool,
    /// Of those endings, which were FAILURES - the reference lost - rather than the clip running out
    /// or the episode cap arriving. The difference is the whole of how a tracker is judged: running
    /// out of clip while still with the reference is success, and counting it as an ending shortens
    /// every episode to whatever was left of the clip when it started.
    failures: []bool,
    /// Whether each character's latest decision was outside the task's own limits (`own_limits`,
    /// `rbt.outsideLimits`): the reference lost by them, whether or not the rule ends the episode there. Written at
    /// every decision before a restart, as `failures` is.
    outside_own_limits: []bool,
    /// Whether each character's latest decision was past SuperMimic's fall (`fall_limits`), asked as
    /// `outside_own_limits` is - in an aftermath too: a character that lost the reference may stay up through all of
    /// it, or go down.
    fallen: []bool,
    /// WHY each ending happened (valid where `dones` is set), and the state it ended IN - captured before
    /// the restart replaces it. A learner needs both: an episode that was LOST has no future, but one CUT
    /// SHORT - by the step cap, or a clip running out - does, and its value is the critic's value of the
    /// state it ended in, not of the fresh start that took its place (MimicKit bootstraps its timeouts
    /// exactly so; ours treated every end as a death until Sep 26).
    ends: []End,
    terminal: []State,
    terminal_frame: []u32,
    terminal_clip: []usize,
    /// Physics steps left in each environment's aftermath (`Options.aftermath_steps`), zero when it is in none, and
    /// whether its last step was one of them: after its failure, so not time at risk - a learner counting exposure
    /// for a time to failure leaves such steps out.
    aftermath_steps_left: []u32,
    in_aftermath: []bool,
    /// Each character's steps in a row of its aftermath holding the reference again (`Options.return_steps`), its
    /// steps since its last loss, and whether the last step was the one it RETURNED on - that return's length being
    /// `steps_since_loss`, where `returned` is set: what a learner counts returns and their time from.
    return_streaks: []u32,
    steps_since_loss: []u32,
    returned: []bool,
    /// The decisions left of each character's watched push (`rbt.PushBrake`), 0 for none: while it lasts the
    /// character takes no other push.
    watched_push_left: []u32,
    /// THE PATH BEHIND EACH CHARACTER (`Options.keeps_path`; empty without it): `decisions_kept_behind` places a
    /// character, a ring. The place its episode's decision k began from is at k modulo the ring's length (`step`), so
    /// `steps` says which are the episode's own, and a new episode begins with none (`placeBehind`).
    places_behind: []PlaceBehind = &.{},
    /// Every return since the fleet was made, and their lengths' sum in steps.
    returns: u64 = 0,
    return_steps_sum: u64 = 0,
    /// Every failure since the fleet was made, beside `episodes`, which counts every ending.
    failed: u64 = 0,
    /// The last step's reward and how many episodes have ended, for whoever is watching.
    last_reward: f32 = 0.0,
    episodes: u64 = 0,
    steps_total: u64 = 0,

    pub fn init(
        gpa: Allocator,
        m: *rbt.Model,
        clips: []const *const dance.Clip,
        options: Options,
    ) !*Fleet {
        assertf(clips.len > 0 and clips.len <= 0xffff, @src(), "{d} clips", .{clips.len});
        const clock: u32 = options.decide_every;
        assertf(clock >= 1, @src(), "a clock of {d} physics steps a decision", .{clock});
        for (clips) |clip| {
            // The servo is driven at the clip's frame time and the simulator steps at the model's:
            // one step per frame is what makes a reference and a simulation the same trajectory,
            // and a clip at another rate would quietly servo at the wrong one.
            assertf(
                @abs(clip.frame_time - m.opt.timestep) < 1.0e-6,
                @src(),
                "clip runs at {d} s a frame, the model steps at {d}",
                .{ clip.frame_time, m.opt.timestep },
            );
            assertf(
                clip.nq == m.coordinate_count,
                @src(),
                "clip poses are {d} long, the model wants {d}",
                .{ clip.nq, m.coordinate_count },
            );
            assertf(clip.frame_count > 2, @src(), "a clip of {d} frames is too short to start in", .{clip.frame_count});
        }
        // Starts held for the judged clips only where they are trained on, and they are clips of the fleet's.
        const holds_judged_starts: bool = options.judged_start_share > 0;
        const judged_are_trained: bool = options.first_trained_clip == 0 and options.judged_clip_end > 0 and
            options.judged_clip_end <= clips.len and options.judged_start_share <= 1;
        const judged_message: []const u8 = "a share {d} of the starts held for the clips before {d}, the first " ++
            "trained clip {d}";
        assertf(!holds_judged_starts or judged_are_trained, @src(), judged_message, .{
            options.judged_start_share,
            options.judged_clip_end,
            options.first_trained_clip,
        });
        if (options.slots) {
            const trained_end: usize = @min(options.trained_clip_end orelse clips.len, clips.len);
            const slot_count: usize = trained_end - options.first_trained_clip;
            const has_one_each: bool = slot_count == options.envs and options.clip_assignment == .by_character;
            assertf(has_one_each, @src(), "{d} slots, one a character, for {d} characters", .{
                slot_count,
                options.envs,
            });
            const starts_are_its_owners: bool = options.curriculum.bin_seconds <= 0 and !options.carry_on.isOn() and
                options.fallen_starts.share == 0 and options.drift_starts.share == 0 and
                options.judged_start_share == 0;
            const plays_as_written: bool = options.blends.rate_per_second == 0 and
                options.skips.rate_per_second == 0 and options.reference_speed_range == 0 and !options.reference_held;
            assertf(starts_are_its_owners and plays_as_written, @src(), "a fleet on slots draws no start frame, " ++
                "fallen, drifted, carried-on or judged start, skip, blend or speed: its slots' owner does", .{});
        }
        const action_width: usize = actionWidth(m, options.limb_stiffness);
        const fleet: *Fleet = try gpa.create(Fleet);
        errdefer gpa.destroy(fleet);
        // whole-init-first: the whole struct first - defaults applied, every field named.
        fleet.* = .{
            .gpa = undefined,
            .arena = undefined,
            .character_arenas = &.{},
            .m = undefined,
            .clips = undefined,
            .root = undefined,
            .root_up = undefined,
            .metres_scale = undefined,
            .own_limits = undefined,
            .fall_limits = undefined,
            .root_facing = undefined,
            .options = undefined,
            .data = undefined,
            .worlds = undefined,
            .bridges = undefined,
            .clip_of = undefined,
            .bins_start = &.{},
            .bin_returns = &.{},
            .bin_probabilities = &.{},
            .bin_softmax = &.{},
            .bin_failure_rates = &.{},
            .bin_failed_counts = &.{},
            .bin_ended_counts = &.{},
            .ended_this_decision = &.{},
            .start_bins = &.{},
            .episode_discounted_returns = &.{},
            .episode_discount_powers = &.{},
            .episode_reward_sums = &.{},
            .episode_decisions = &.{},
            .bin_history_weights = &.{},
            .playheads = undefined,
            .placements = undefined,
            .blends = undefined,
            .ground_places = undefined,
            .levels = undefined,
            .follows_way = undefined,
            .home_clips = undefined,
            .home_clocks = undefined,
            .return_gaps = undefined,
            .frame = undefined,
            .phase = undefined,
            .segment = undefined,
            .steps = undefined,
            .next_segment = undefined,
            .pushes_given = undefined,
            .push_speed_sum = undefined,
            .rng = undefined,
            .replay = undefined,
            .sim_state = undefined,
            .reference = undefined,
            .home_reference = undefined,
            .clip_roots = undefined,
            .clip_root_starts = undefined,
            .contact_exempt = undefined,
            .head = undefined,
            .contact_feet = undefined,
            .drive_scratches = undefined,
            .drive_failed = undefined,
            .pulls = undefined,
            .scratch = undefined,
            .rewards = undefined,
            .super_mimic_rewards = undefined,
            .quality = undefined,
            .action_width = action_width,
            .previous_actions = undefined,
            .applied_actions = undefined,
            .asked_actions = undefined,
            .effort_sums = undefined,
            .body_efforts = undefined,
            .helped_shares = undefined,
            .helped_turns = undefined,
            .character_weight = undefined,
            .rotation_boxes = undefined,
            .draw_seed = undefined,
            .episode_numbers = undefined,
            .start_kinds = undefined,
            .start_groups = undefined,
            .rise_origins = undefined,
            .decision_number = 0,
            .dones = undefined,
            .failures = undefined,
            .outside_own_limits = undefined,
            .fallen = undefined,
            .ends = undefined,
            .terminal = undefined,
            .terminal_frame = undefined,
            .terminal_clip = undefined,
            .aftermath_steps_left = undefined,
            .in_aftermath = undefined,
            .return_streaks = undefined,
            .steps_since_loss = undefined,
            .returned = undefined,
            .watched_push_left = undefined,
            .decisions_since_push = undefined,
            .push_velocities = undefined,
            .push_slid = undefined,
            .goes_on = undefined,
            .went_on = undefined,
        };
        fleet.arena = SnugArena.init(gpa);
        errdefer fleet.arena.deinit();
        const owned: Allocator = fleet.arena.allocator();
        fleet.* = .{
            .gpa = gpa,
            .arena = fleet.arena,
            .character_arenas = try owned.alloc(SnugArena, options.envs),
            .m = m,
            .clips = try owned.dupe(*const dance.Clip, clips),
            .root = rootBody(m),
            .root_up = rbt.rootUpAxis(m.body_rest_rotation[rootBody(m)]),
            .metres_scale = 1,
            .own_limits = options.task.termination,
            .fall_limits = fallTermination(options.task, 1),
            .root_facing = rbt.rootAxisAtRest(m.body_rest_rotation[rootBody(m)], options.task.rest_facing),
            .options = options,
            .data = try owned.alloc(rbt.Data, options.envs),
            .worlds = try owned.alloc(zimrphysics.World, options.envs),
            .bridges = try owned.alloc(robot_physics.Bridge, options.envs),
            .clip_of = try owned.alloc(usize, options.envs),
            .bins_start = try curriculumBinStarts(owned, clips, options.curriculum),
            .bin_returns = &.{},
            .bin_probabilities = &.{},
            .bin_softmax = &.{},
            .bin_failure_rates = &.{},
            .bin_failed_counts = &.{},
            .bin_ended_counts = &.{},
            .start_bins = &.{},
            .episode_discounted_returns = &.{},
            .episode_discount_powers = &.{},
            .episode_reward_sums = &.{},
            .episode_decisions = &.{},
            .bin_history_weights = &.{},
            .playheads = try owned.alloc(rbt.ReferencePlayhead, options.envs),
            .frame = try owned.alloc(u32, options.envs),
            .phase = try owned.alloc(f32, options.envs),
            .placements = try owned.alloc(rbt.ReferencePlacement, options.envs),
            .blends = try owned.alloc(rbt.ReferenceBlend, options.envs),
            .ground_places = try owned.alloc(robot_ground.Place, options.envs),
            .levels = try owned.alloc(f32, options.envs),
            .follows_way = try owned.alloc(bool, options.envs),
            .home_clips = try owned.alloc(usize, options.envs),
            .home_clocks = try owned.alloc(rbt.ReferenceClock, options.envs),
            .return_gaps = try owned.alloc(rbt.ReturnGap, options.envs),
            .segment = try owned.alloc(u32, options.envs),
            .steps = try owned.alloc(u32, options.envs),
            .rewards = try owned.alloc(f32, options.envs),
            .super_mimic_rewards = try owned.alloc(f32, options.envs),
            .quality = try owned.alloc(QualityStep, options.envs),
            .action_width = action_width,
            .previous_actions = try owned.alloc(f32, options.envs * action_width),
            .applied_actions = try owned.alloc(f32, options.envs * action_width),
            .asked_actions = try owned.alloc(f32, options.envs * action_width),
            .effort_sums = try owned.alloc(rbt.EffortSums, options.envs),
            .body_efforts = try owned.alloc(rbt.BodyEffort, options.envs),
            .helped_shares = try owned.alloc(f32, options.envs),
            .helped_turns = try owned.alloc(f32, options.envs),
            .character_weight = rbt.characterWeight(m),
            .rotation_boxes = try owned.alloc(?rbt.RotationBox, m.joint_count),
            .ended_this_decision = try owned.alloc(bool, options.envs),
            .draw_seed = rbt.drawSeed(options.seed),
            .episode_numbers = try owned.alloc(u32, options.envs),
            .start_kinds = try owned.alloc(rbt.StartKind, options.envs),
            .start_groups = try owned.alloc(rbt.ReturnGroup, options.envs),
            .rise_origins = try owned.alloc(?RiseOrigin, options.envs),
            .decision_number = 0,
            .dones = try owned.alloc(bool, options.envs),
            .failures = try owned.alloc(bool, options.envs),
            .outside_own_limits = try owned.alloc(bool, options.envs),
            .fallen = try owned.alloc(bool, options.envs),
            .ends = try owned.alloc(End, options.envs),
            .terminal = try owned.alloc(State, options.envs),
            .terminal_frame = try owned.alloc(u32, options.envs),
            .terminal_clip = try owned.alloc(usize, options.envs),
            .aftermath_steps_left = try owned.alloc(u32, options.envs),
            .in_aftermath = try owned.alloc(bool, options.envs),
            .return_streaks = try owned.alloc(u32, options.envs),
            .steps_since_loss = try owned.alloc(u32, options.envs),
            .returned = try owned.alloc(bool, options.envs),
            .watched_push_left = try owned.alloc(u32, options.envs),
            .decisions_since_push = try owned.alloc(u32, options.envs),
            .push_velocities = try owned.alloc([2]f32, options.envs),
            .push_slid = try owned.alloc(f32, options.envs),
            .goes_on = try owned.alloc(bool, options.envs),
            .went_on = try owned.alloc(bool, options.envs),
            .next_segment = 0,
            .push_top = .startingWith(options.pushes.full_hours, options.pushes.take_off_seconds),
            .pushes_given = 0,
            .push_speed_sum = 0,
            .rng = Random.DefaultPrng.init(options.seed),
            .replay = try Replay.init(owned, m, options.envs, options.capacity, action_width),
            .sim_state = try State.init(owned, m.body_count),
            .reference = try ReferenceScratch.init(owned, m),
            .home_reference = try ReferenceScratch.init(owned, m),
            .clip_roots = &.{},
            .clip_root_starts = try owned.alloc(usize, clips.len),
            .contact_exempt = try contactExemptMask(
                owned,
                m.body_count,
                options.task.contact_exempt,
                options.body_names,
            ),
            .head = try headBody(options.task.head_body, options.body_names),
            .contact_feet = try contactFeet(options.task.contact_feet, options.body_names),
            .scratch = try owned.alloc(f32, m.dof_count),
            .drive_scratches = try owned.alloc(DriveScratch, @max(options.physics_threads, 1)),
            .drive_failed = try owned.alloc(bool, options.envs),
            .pulls = try owned.alloc(?rbt.Pull, options.envs),
        };
        @memset(fleet.pulls, null);
        @memset(fleet.helped_shares, 0);
        @memset(fleet.helped_turns, 0);
        @memset(fleet.quality, .{});
        @memset(fleet.rise_origins, null);
        @memset(fleet.episode_numbers, 0);
        @memset(fleet.playheads, .{});
        @memset(fleet.frame, 0);
        @memset(fleet.phase, 0);
        @memset(fleet.placements, .{});
        @memset(fleet.blends, .{});
        @memset(fleet.follows_way, false);
        @memset(fleet.home_clips, 0);
        @memset(fleet.home_clocks, .{});
        @memset(fleet.return_gaps, .{});
        // The servo's feedforward is the captured clip's velocity, at its own speed and alone - and a held reference's
        // speed is one, 0.
        const speeds_vary: bool = options.reference_speed_range > 0;
        const blends_on: bool = options.blends.rate_per_second > 0;
        const feedforward: bool = options.task.gains.velocity_feedforward;
        assertf(!((speeds_vary or blends_on or options.reference_held) and feedforward), @src(), "a reference at " ++
            "another speed, held or blended with the servo's feedforward, the captured clip's velocity", .{});
        // A held reference stands where its episode began: no speed of its own, no skip or blend moving it on.
        const reference_moves: bool = speeds_vary or blends_on or options.skips.rate_per_second > 0;
        assertf(!(options.reference_held and reference_moves), @src(), "a held reference with a speed drawn for " ++
            "each episode, skips or blends", .{});
        @memset(fleet.ended_this_decision, false);
        // No decision taken yet: none lost, none outside the task's own limits, none fallen.
        @memset(fleet.failures, false);
        @memset(fleet.outside_own_limits, false);
        @memset(fleet.fallen, false);
        @memset(fleet.goes_on, false);
        @memset(fleet.went_on, false);
        // Each ball's rotation box over every frame of every clip (`rbt.rotationBoxes`).
        var frame_total: usize = 0;
        for (clips) |box_clip| {
            frame_total += box_clip.frame_count;
        }
        const captured: []f32 = try gpa.alloc(f32, frame_total * m.coordinate_count);
        defer gpa.free(captured);
        var captured_frame: usize = 0;
        for (clips) |box_clip| {
            const root_len: usize = box_clip.nq - m.coordinate_count;
            for (0..box_clip.frame_count) |frame| {
                const pose: []const f32 = box_clip.pose(frame)[root_len..];
                @memcpy(captured[captured_frame * m.coordinate_count ..][0..m.coordinate_count], pose);
                captured_frame += 1;
            }
        }
        if (options.rotation_boxes) |given_boxes| {
            assertf(given_boxes.len == m.joint_count, @src(), "{d} rotation boxes given, {d} joints", .{
                given_boxes.len,
                m.joint_count,
            });
            @memcpy(fleet.rotation_boxes, given_boxes);
        } else {
            rbt.rotationBoxes(m, captured, frame_total, options.rotation_box_margin, fleet.rotation_boxes);
        }
        // The robot's metres against SuperMimic's, from its root's height over the same frames - a free root's third
        // coordinate. A root fixed to the world has no height of its own to fall from: its metres are SuperMimic's.
        const has_free_root: bool = m.joint_count > 0 and m.joint_type[0] == .free;
        if (has_free_root) {
            const root_height_at: usize = m.joint_first_coordinate[0] + 2;
            // Every frame's height, the standing ones' (where asked), and the median's scratch.
            const root_heights: []f32 = try gpa.alloc(f32, 3 * frame_total);
            defer gpa.free(root_heights);
            const every_height: []f32 = root_heights[0..frame_total];
            for (every_height, 0..) |*height, frame| {
                height.* = captured[frame * m.coordinate_count + root_height_at];
            }
            const measured: []const f32 = switch (options.metres_from) {
                .every_frame => every_height,
                .standing_frames => standingRootHeights(every_height, root_heights[frame_total..][0..frame_total]),
            };
            const scratch: []f32 = root_heights[2 * frame_total ..][0..measured.len];
            const scales: SuperMimicScales = options.task.super_mimic;
            fleet.metres_scale = rbt.metresScale(measured, scales, scratch);
        }
        // THE LIMITS ITS EPISODES END AT, its metres now known (`taskTermination`): what the CPU's steps, the device's
        // judgement (`trackingSettings`) and the planners' trouble all read from here on - and SuperMimic's fall in
        // the same metres, watched beside them.
        fleet.options.task.termination = taskTermination(options.task, fleet.metres_scale);
        fleet.fall_limits = fallTermination(options.task, fleet.metres_scale);
        // Every physics task's scratch, and no collision world failed yet.
        for (fleet.drive_scratches) |*drive| {
            drive.* = try DriveScratch.init(owned, m);
        }
        @memset(fleet.drive_failed, false);
        // The curriculum's running failure rates and long-run weights, one per bin, none yet.
        const bin_count: usize = if (fleet.bins_start.len > 0) fleet.bins_start[fleet.bins_start.len - 1] else 0;
        fleet.bin_returns = try owned.alloc(f32, bin_count);
        @memset(fleet.bin_returns, 0);
        fleet.bin_probabilities = try owned.alloc(f32, bin_count);
        fleet.bin_softmax = try owned.alloc(f32, bin_count);
        // No failures yet, and no ending counted.
        fleet.bin_failure_rates = try owned.alloc(f32, bin_count);
        @memset(fleet.bin_failure_rates, 0);
        fleet.bin_failed_counts = try owned.alloc(f32, bin_count);
        @memset(fleet.bin_failed_counts, 0);
        fleet.bin_ended_counts = try owned.alloc(f32, bin_count);
        @memset(fleet.bin_ended_counts, 0);

        fleet.start_bins = try owned.alloc(usize, options.envs);
        @memset(fleet.start_bins, 0);
        fleet.episode_discounted_returns = try owned.alloc(f32, options.envs);
        @memset(fleet.episode_discounted_returns, 0);
        fleet.episode_discount_powers = try owned.alloc(f32, options.envs);
        @memset(fleet.episode_discount_powers, 1);
        fleet.episode_reward_sums = try owned.alloc(f32, options.envs);
        @memset(fleet.episode_reward_sums, 0);
        fleet.episode_decisions = try owned.alloc(u32, options.envs);
        @memset(fleet.episode_decisions, 0);
        fleet.bin_history_weights = try owned.alloc(f32, bin_count);
        // Each character's data, collision world and bridge in its own arena (`character_arenas`): its physics
        // step allocates from nothing another character's can reach at the same time.
        for (fleet.character_arenas) |*character_arena| {
            character_arena.* = SnugArena.init(gpa);
        }
        // They hold `gpa`'s memory, not the fleet arena's: a later failure must free them too.
        errdefer for (fleet.character_arenas) |*character_arena| {
            character_arena.deinit();
        };
        for (fleet.data, fleet.character_arenas) |*d, *character_arena| {
            d.* = try rbt.Data.init(character_arena.allocator(), m);
        }
        for (fleet.terminal) |*state| {
            state.* = try State.init(owned, m.body_count);
        }
        for (fleet.worlds, fleet.bridges, fleet.data, fleet.character_arenas) |*world, *bridge, *d, *character_arena| {
            const character_owned: Allocator = character_arena.allocator();
            world.* = try floorWorld(character_owned, options.task.floor_friction);
            bridge.* = try robot_physics.Bridge.init(character_owned, world, m, d, 256);
            bridge.listen(world);
        }
        @memset(fleet.in_aftermath, false);
        @memset(fleet.return_streaks, 0);
        @memset(fleet.steps_since_loss, 0);
        @memset(fleet.returned, false);
        @memset(fleet.watched_push_left, 0);
        @memset(fleet.ground_places, .{});
        @memset(fleet.levels, 0);
        const has_a_ground: bool = options.task.ground != null;
        const starts_unmoved: bool = options.start_noise.pose == 0 and options.start_noise.velocity == 0;
        const ground_is_met: bool = options.task.contacts == .robot_floor and starts_unmoved;
        assertf(!has_a_ground or ground_is_met, @src(), "a ground's contacts are robot.zig's, its starts unmoved", .{});
        if (options.keeps_path) {
            fleet.places_behind = try owned.alloc(PlaceBehind, options.envs * decisions_kept_behind);
        }
        // The curriculum's first round, before the first starts read it (`refreshStartBins`) - its long-run averages
        // first set uniform within each clip, so a mixture never divides by an empty history.
        if (fleet.bins_start.len > 0) {
            for (0..clips.len) |clip_index| {
                const clip_bins_first: usize = fleet.bins_start[clip_index];
                const clip_bins_end: usize = fleet.bins_start[clip_index + 1];
                const clip_bins: []f32 = fleet.bin_history_weights[clip_bins_first..clip_bins_end];
                @memset(clip_bins, 1.0 / _f32(clip_bins.len));
            }
            fleet.refreshStartBins();
        }
        // Each clip's root pose at every frame, for the blends' steps along the floor and a fallen start's placement
        // (`clipRootAt`) - before the first starts, which may be fallen.
        var root_count: usize = 0;
        for (clips, fleet.clip_root_starts) |root_clip, *root_start| {
            root_start.* = root_count;
            root_count += root_clip.frame_count;
        }
        fleet.clip_roots = try owned.alloc(rbt.Pose, root_count);
        for (0..clips.len) |clip_index| {
            fleet.refreshClipRoots(clip_index);
        }
        // The lying frames a fallen start draws from, where the fleet has fallen starts.
        if (options.fallen_starts.share > 0) {
            fleet.lying_frames = try fleet.findLyingFrames(owned, options.fallen_starts.lying_share);
        }
        if (options.carry_on.isOn()) {
            try fleet.prepareCarryOn(gpa, owned);
        }
        if (options.slots) {
            fleet.slot_losses = try owned.alloc(SlotLoss, options.envs * most_slot_losses);
            const slot_references: []ReferenceScratch = try owned.alloc(ReferenceScratch, fleet.drive_scratches.len);
            for (slot_references) |*slot_reference| {
                slot_reference.* = try ReferenceScratch.init(owned, m);
            }
            fleet.slot_references = slot_references;
            try fleet.makeRoomForLeftBodies(owned);
        }
        for (0..options.envs) |env| {
            fleet.restart(env);
        }
        return fleet;
    }

    /// The frames clip `clip_index` had at the fleet's making - the room its roots were given here, and its rows in
    /// the simulator's tables and the learner's: a slot's frames are rewritten within it, never past it.
    pub fn madeFrameCount(self: *const Fleet, clip_index: usize) usize {
        const start: usize = self.clip_root_starts[clip_index];
        const is_last: bool = clip_index + 1 == self.clip_root_starts.len;
        const end: usize = if (is_last) self.clip_roots.len else self.clip_root_starts[clip_index + 1];
        return end - start;
    }

    /// CLIP `clip_index`'s ROOT POSE AT EVERY FRAME (`clip_roots`), read from its frames as the fleet places its
    /// reference (`referenceStateInto`) - at the fleet's making, and again whenever the clip's frames are rewritten in
    /// place: a SLOT, a clip the host writes generated motion into while the run goes on
    /// (`robotgpu_host.Sim.writeClipFrames`), keeps its place and its frame count (`madeFrameCount`), and only its
    /// frames change. A blend's steps and a way's placement read the roots, so a rewritten clip's are read again
    /// before anything plays it.
    pub fn refreshClipRoots(self: *Fleet, clip_index: usize) void {
        self.readClipRoots(clip_index, 0, self.clips[clip_index].frame_count, &self.reference);
    }

    /// The same of the frames from `first_frame` to `end_frame` alone: of a clip written as it is played.
    pub fn refreshClipRootsBetween(
        self: *Fleet,
        clip_index: usize,
        first_frame: usize,
        end_frame: usize,
    ) void {
        self.readClipRoots(clip_index, first_frame, end_frame, &self.reference);
    }

    /// `refreshClipRootsBetween`, in `reference`: a thread's own.
    fn readClipRoots(
        self: *Fleet,
        clip_index: usize,
        first_frame: usize,
        end_frame: usize,
        reference: *ReferenceScratch,
    ) void {
        const clip: *const dance.Clip = self.clips[clip_index];
        const made_frames: usize = self.madeFrameCount(clip_index);
        assertf(clip.frame_count == made_frames, @src(), "clip {d} rewritten with {d} frames, made with {d}", .{
            clip_index,
            clip.frame_count,
            made_frames,
        });
        const roots: []rbt.Pose = self.clip_roots[self.clip_root_starts[clip_index]..][0..clip.frame_count];
        for (roots[first_frame..end_frame], first_frame..) |*root_pose, frame| {
            self.referenceStateInto(clip, @intCast(frame), &reference.data, &reference.state);
            root_pose.* = .{
                .pos = reference.state.positions[self.root],
                .rot = reference.state.rotations[self.root],
            };
        }
    }

    /// The present's frame on a slot: the frame before it is what its speeds are read from.
    pub const slot_present: u32 = 1;

    /// The most losses kept a character, on average, between two turns of the slots; more are not told.
    const most_slot_losses: usize = 16;

    /// THE REFERENCES LOST ON THE SLOTS since they were last turned over (`turnSlotsOver`), in the order of the losses.
    pub fn slotLosses(self: *const Fleet) []const SlotLoss {
        return self.slot_losses[0..self.slot_loss_count];
    }

    fn keepSlotLoss(self: *Fleet, env: usize) void {
        const has_room: bool = self.slot_loss_count < self.slot_losses.len;
        if (has_room) {
            self.slot_losses[self.slot_loss_count] = .{ .character = @intCast(env), .frame = self.frame[env] };
            self.slot_loss_count += 1;
        }
    }

    /// THE GROUND CHARACTER `env` WALKS ON (`Task.ground`), seen from his own place on it; null, a flat floor at 0.
    pub fn groundOf(self: *const Fleet, env: usize) ?robot_ground.Ground {
        const field: robot_ground.Field = self.options.task.ground orelse return null;
        return .{ .field = field, .place = self.ground_places[env] };
    }

    /// THE LEVEL HIS HEIGHTS ARE READ FROM, taken where character `env` stands now (`levels`): what he and his
    /// reference are measured from until it is taken again, so a policy sees the same body on a hill as on a floor.
    pub fn takeLevel(self: *const Fleet, env: usize) void {
        self.levels[env] = self.levelUnder(env);
    }

    /// The ground's level where character `env` stands (`robot_ground.Ground.levelAt` under his root): 0 on a floor.
    pub fn levelUnder(self: *const Fleet, env: usize) f32 {
        const ground: robot_ground.Ground = self.groundOf(env) orelse return 0;
        return ground.levelAt(self.data[env].body_positions[self.root]);
    }

    /// THE LOWEST POINTS OF A STATE, his own or his reference's, READ OVER THE GROUND character `env` walks on and not
    /// over a floor at 0, where he has one (`robot_ground.bodyClearances`).
    pub fn readOverGround(self: *const Fleet, env: usize, state: *State) void {
        const ground: robot_ground.Ground = self.groundOf(env) orelse return;
        const is_flat: bool = ground.place.steepness == 0;
        if (is_flat) {
            for (state.lowest) |*height| {
                height.* -= ground.place.base;
            }
            return;
        }
        robot_ground.bodyClearances(self.m, state.positions, state.rotations, ground, state.lowest);
    }

    /// CHARACTER `env` RESTED on what he stands on, as the task rests a start (`Task.rest_clearance`).
    fn restWhereHeStands(self: *Fleet, env: usize) void {
        const clearance: f32 = self.options.task.rest_clearance;
        const data: *rbt.Data = &self.data[env];
        const is_on_a_slope: bool = self.ground_places[env].steepness != 0;
        if (is_on_a_slope) {
            _ = robot_ground.restOnGround(self.m, data, self.groundOf(env).?, clearance);
        } else {
            _ = rbt.restOnFloor(self.m, data, clearance + self.ground_places[env].base);
        }
    }

    /// THE SLOTS TURNED OVER (`Options.slots`), once their owner has written them again: each character's clock put
    /// back on the present, its reference where its slot says, and its slot's roots read again, on the fleet's threads.
    /// Between two decisions; what each character is and does goes on. The losses kept are forgotten.
    pub fn turnSlotsOver(self: *Fleet) void {
        assertf(self.options.slots, @src(), "turnSlotsOver: a fleet without slots", .{});
        self.slot_loss_count = 0;
        for (0..self.options.envs) |env| {
            self.placements[env] = .{};
            self.placePlayhead(env, .{ .origin = slot_present, .speed = 1 });
        }
        var queue: CharacterQueue = .{ .count = self.options.envs };
        const io: Io = self.physics_io orelse {
            self.readSlotRootsFrom(&queue, &self.slot_references[0]);
            return;
        };
        var group: Io.Group = .init;
        for (self.slot_references) |*slot_reference| {
            group.async(io, readSlotRootsFrom, .{ self, &queue, slot_reference });
        }
        group.await(io) catch |err| {
            assertUnreachable(@src(), "the slots' tasks were canceled: {s}", .{@errorName(err)});
        };
    }

    /// One of `turnSlotsOver`'s tasks: the queue's characters' slots read until none is left.
    fn readSlotRootsFrom(
        self: *Fleet,
        queue: *CharacterQueue,
        reference: *ReferenceScratch,
    ) void {
        while (queue.take()) |taken| {
            for (taken.first..taken.end) |env| {
                const clip_index: usize = self.clip_of[env];
                self.readClipRoots(clip_index, 0, self.clips[clip_index].frame_count, reference);
            }
        }
    }

    /// A NEW EPISODE FOR CHARACTER `env` ON A BODY OF ITS OWNER's (`Options.slots`): put at `positions`, moving at
    /// `velocities`, at the present of its slot, whose motion its owner is about to begin on that very body. Counted a
    /// fallen start.
    pub fn startOnSlotBody(
        self: *Fleet,
        env: usize,
        positions: []const f32,
        velocities: []const f32,
    ) void {
        self.beginEpisode(env);
        self.startEpisodeAt(env, self.clip_of[env], slot_present);
        self.putOnBody(env, positions, velocities);
        self.start_kinds[env] = .fallen;
        self.countStart(env, .fallen);
    }

    /// CHARACTER `env`'s REFERENCE HAS BEGUN AGAIN ON HIS OWN BODY, moving as he moves: whoever wrote it so (a stream's
    /// turn, a leader who answers him) says it here before his next decision. He is nowhere from it, though his last
    /// decision ended far from the one before (`poseApart`), and what is left of a push is in it already: it slides no
    /// further (`slideWithPush`).
    pub fn noteReferenceOnBody(self: *Fleet, env: usize) void {
        self.quality[env].body_position_error = 0;
        self.push_slid[env] = 1;
    }

    /// THE LAST BODIES THAT EPISODES LEFT (`keepLeftBody`), in no order: the `index`th of them, `leftBodyCount` in all.
    pub fn leftBody(self: *const Fleet, index: usize) BodyState {
        const left: LeftBody = self.left_bodies[index];
        return .{ .positions = left.positions, .velocities = left.velocities };
    }

    pub fn leftBodyCount(self: *const Fleet) usize {
        return @min(self.bodies_left, self.left_bodies.len);
    }

    /// Where the TRAINED clips end (`Options.trained_clip_end`): the clips from it on are a way's alone.
    pub fn trainedClipEnd(self: *const Fleet) usize {
        const end: usize = self.options.trained_clip_end orelse self.clips.len;
        return @min(end, self.clips.len);
    }

    /// THE STARTS HELD FOR THE JUDGED CLIPS (`Options.judged_start_share`), as the start's draw takes them
    /// (`rbt.drawStartClip`).
    pub fn judgedStarts(self: *const Fleet) rbt.JudgedStarts {
        const judged: rbt.JudgedStarts = .{
            .share = self.options.judged_start_share,
            .clip_end = @intCast(self.options.judged_clip_end),
        };
        return judged;
    }

    /// Whether frame `frame` of the clip whose roots are `roots` LIES: its root at most `lying_height` above the floor.
    fn isLyingFrame(roots: []const rbt.Pose, frame: usize, lying_height: f32) bool {
        return roots[frame].pos[2] <= lying_height;
    }

    /// The height under which a frame of the clip whose roots are `roots` lies: `lying_share` of its highest root.
    fn lyingHeightOf(roots: []const rbt.Pose, lying_share: f32) f32 {
        var highest_root: f32 = 0;
        for (roots) |root| {
            highest_root = @max(highest_root, root.pos[2]);
        }
        return lying_share * highest_root;
    }

    /// THE LYING FRAMES of this fleet's clips (`rbt.LyingFrame`): every frame of every trained clip whose root stands
    /// at most `lying_share` of that clip's highest root - a get-up's time on the floor, on the back, on the side or
    /// face down, as the clips lie - among the frames a start may take (from frame 1, a decision before the clip's
    /// last), in clip order then frame order. Kept a frame in every few, evenly, where they are more than a table
    /// holds (`rbt.lyingFrameStride`). Allocated from `arena`, the caller's to free with it; none where no clip lies.
    pub fn findLyingFrames(
        self: *const Fleet,
        arena: Allocator,
        lying_share: f32,
    ) ![]rbt.LyingFrame {
        // Among the trained clips alone: a fallen start is never on a clip the fleet is judged on alone, nor on a
        // way's.
        const first_trained: usize = self.options.first_trained_clip;
        const trained_end: usize = self.trainedClipEnd();
        const trained_clips: []const *const dance.Clip = self.clips[first_trained..trained_end];
        const trained_root_starts: []const usize = self.clip_root_starts[first_trained..trained_end];
        // FIRST THE COUNT, for the table's stride.
        var lying_count: u32 = 0;
        for (trained_clips, trained_root_starts) |clip, root_start| {
            const roots: []const rbt.Pose = self.clip_roots[root_start..][0..clip.frame_count];
            const lying_height: f32 = lyingHeightOf(roots, lying_share);
            const last_start: usize = self.lastStartFrame(clip);
            for (1..last_start + 1) |frame| {
                lying_count += @intFromBool(isLyingFrame(roots, frame, lying_height));
            }
        }
        const stride: u32 = rbt.lyingFrameStride(lying_count);
        const kept_count: u32 = (lying_count + stride - 1) / stride;
        const table: []rbt.LyingFrame = try arena.alloc(rbt.LyingFrame, kept_count);
        // THEN THE TABLE: the lying frames whose place among all of them is a multiple of the stride.
        var lying_place: u32 = 0;
        var kept: usize = 0;
        for (trained_clips, trained_root_starts, first_trained..) |clip, root_start, clip_index| {
            const roots: []const rbt.Pose = self.clip_roots[root_start..][0..clip.frame_count];
            const lying_height: f32 = lyingHeightOf(roots, lying_share);
            const last_start: usize = self.lastStartFrame(clip);
            for (1..last_start + 1) |frame| {
                if (!isLyingFrame(roots, frame, lying_height)) {
                    continue;
                }
                const is_kept: bool = lying_place % stride == 0;
                lying_place += 1;
                if (!is_kept) {
                    continue;
                }
                table[kept] = .{ .clip = @intCast(clip_index), .frame = @intCast(frame) };
                kept += 1;
            }
        }
        assertf(kept == table.len, @src(), "findLyingFrames: {d} kept of a table of {d}", .{ kept, table.len });
        return table;
    }

    pub fn deinit(self: *Fleet) void {
        // `rbt.Data` holds its own allocations, so each still gets a `deinit` - it just hands the
        // memory back to the arena, which is about to be thrown away anyway.
        for (self.data) |*d| {
            d.deinit();
        }
        for (self.bridges, self.worlds) |*bridge, *world| {
            bridge.deinit(world);
        }
        // Every character's arena - its world's memory with it.
        for (self.character_arenas) |*character_arena| {
            character_arena.deinit();
        }
        // The reference's scratch holds an `rbt.Data` too; its slices go back to the arena with it.
        self.reference.deinit(self.arena.allocator());
        self.home_reference.deinit(self.arena.allocator());
        for (self.slot_references) |*slot_reference| {
            slot_reference.deinit(self.arena.allocator());
        }
        const gpa: Allocator = self.gpa;
        self.arena.deinit();
        gpa.destroy(self);
    }

    /// Start an environment somewhere new: a random clip, a random frame, a fresh segment.
    /// A new episode for `env` at a RANDOM clip and frame - reference-state initialisation (`startAt`).
    pub fn restart(self: *Fleet, env: usize) void {
        self.beginEpisode(env);
        const episode: u32 = self.episode_numbers[env];
        const world: u32 = @intCast(env);
        // On the trained clips alone: those from `first_trained_clip` up to their end, as the device draws them.
        const assignment: rbt.ClipAssignment = switch (self.options.clip_assignment) {
            .random => .random,
            .by_character => .by_character,
        };
        const first_trained: u32 = @intCast(self.options.first_trained_clip);
        const trained_end: u32 = @intCast(self.trainedClipEnd());
        const seed: u32 = self.draw_seed;
        const judged: rbt.JudgedStarts = self.judgedStarts();
        const clip_index: usize =
            rbt.drawStartClip(assignment, seed, world, episode, first_trained, trained_end, judged);
        const frame: usize = self.drawStartFrame(env, clip_index);
        // The return lane's kind of start (`rbt.drawStartKind`), once the pushes have begun: kept for the counts of
        // its returns.
        const kind: rbt.StartKind = rbt.drawStartKind(self.draw_seed, world, episode, self.returnLaneStarts());
        self.start_kinds[env] = kind;
        const drawn_half: rbt.ReturnGroup = rbt.drawReturnGroup(self.draw_seed, world, episode);
        self.start_groups[env] = self.groupOfNewEpisode(env, drawn_half);
        // A FALLEN START: the character as a lying frame lies, the episode's drawn moment its reference, placed on it
        // - and nothing more, neither pushed nor drifted.
        if (kind == .fallen and self.fallen_poses.len > 0) {
            const pose_count: u32 = @intCast(self.fallen_poses.len);
            const drawn_pose: u32 = rbt.drawLyingFrame(self.draw_seed, world, episode, pose_count);
            self.startOnFallenPose(env, self.fallen_poses[drawn_pose]);
            self.countStart(env, .fallen);
            return;
        }
        if (kind == .fallen) {
            const lying_count: u32 = @intCast(self.lying_frames.len);
            const lying_entry: u32 = rbt.drawLyingFrame(self.draw_seed, world, episode, lying_count);
            const lying: rbt.LyingFrame = self.lying_frames[lying_entry];
            self.startEpisodeAt(env, lying.clip, lying.frame);
            self.placeReferenceOnCharacter(env, clip_index, frame);
            self.countStart(env, .fallen);
            return;
        }
        // CARRIED ON (`CarryOn`): on a body another episode left, where one drawn is near enough to a moment of its
        // clip - neither pushed at its start nor drifted.
        if (kind == .ordinary and self.tryCarryOn(env, clip_index)) {
            return;
        }
        self.startEpisodeAt(env, clip_index, frame);
        // A start in trouble (`Pushes.start_share`): drawn only when the fleet asks for them, so a fleet without any
        // consumes its random stream as it always has.
        const pushes: Pushes = self.options.pushes;
        if (pushes.start_share > 0) {
            const top_share: f32 = self.pushTopShare();
            const trouble_draw: f32 = rbt.drawUniform(self.draw_seed, world, episode, .start_in_trouble, 0);
            const starts_in_trouble: bool = trouble_draw < pushes.start_share * top_share;
            if (starts_in_trouble) {
                const top_speed: f32 = self.pushTopSpeed();
                const direction_draw: f32 = rbt.drawUniform(self.draw_seed, world, episode, .start_push_direction, 0);
                const push_direction_rad: f32 = 2.0 * pi * direction_draw;
                self.push(env, top_speed, push_direction_rad);
                self.pushes_given += 1;
                self.push_speed_sum += top_speed;
            }
        }
        // A DRIFTED START (`rbt.drawStartDrift`): the reference moved along the floor, the character on its own pose
        // where it was.
        if (kind == .drifted) {
            const drifts: rbt.DriftStarts = self.options.drift_starts;
            self.placements[env] = rbt.drawStartDrift(self.draw_seed, world, episode, drifts);
            self.countStart(env, .drifted);
        }
    }

    /// THE GROUP OF A NEW EPISODE of character `env` (`rbt.ReturnGroup`): the student's for one of the characters a
    /// pose student acts in (`student_characters`), else `drawn_half`, the half drawn for the episode.
    fn groupOfNewEpisode(
        self: *const Fleet,
        env: usize,
        drawn_half: rbt.ReturnGroup,
    ) rbt.ReturnGroup {
        const is_the_students: bool = env < self.student_characters;
        return if (is_the_students) .student else drawn_half;
    }

    /// THE FLEET TOLD ITS STUDENT's CHARACTERS: its first `count` are acted in by a pose student on a device - a
    /// trainer's lane (`rbt.PoseCommandWorlds`). Their episodes under way, and every one begun from now on, are the
    /// student's group (`rbt.ReturnGroup.student`): a lane's character follows no plan and is not acted by the
    /// tracker, so its starts and returns are counted apart (`student_lane`) and the two halves of the returns
    /// compare the tracker's alone. Told once, before the device's first decision.
    pub fn setStudentCharacters(self: *Fleet, count: usize) void {
        assertf(count <= self.options.envs, @src(), "setStudentCharacters: {d} of {d} characters", .{
            count,
            self.options.envs,
        });
        self.student_characters = count;
        @memset(self.start_groups[0..count], .student);
    }

    /// THE COUNTS A GROUP's STARTS AND RETURNS ARE KEPT IN beside everyone's (`rbt.ReturnGroup`): the ruled half's
    /// (`ruled_lane`), the student's (`student_lane`) - or none for the planned half, whose counts are everyone's less
    /// the two (`plannedLane`).
    fn countsOfGroup(self: *Fleet, group: rbt.ReturnGroup) ?*LaneCounts {
        return switch (group) {
            .planned => null,
            .ruled => &self.ruled_lane,
            .student => &self.student_lane,
        };
    }

    /// A START in the return lane's counts, by its kind - and in its group's own, where character `env`'s episode was
    /// drawn ruled or is the student's (`start_groups`, `countsOfGroup`).
    fn countStart(self: *Fleet, env: usize, kind: rbt.StartKind) void {
        const group_counts: ?*LaneCounts = self.countsOfGroup(self.start_groups[env]);
        switch (kind) {
            .ordinary => {},
            .drifted => {
                self.drifted_starts += 1;
                if (group_counts) |counts| {
                    counts.drifted_starts += 1;
                }
            },
            .fallen => {
                self.fallen_starts += 1;
                if (group_counts) |counts| {
                    counts.fallen_starts += 1;
                }
            },
        }
    }

    /// The return lane's settings at a restart (`rbt.ReturnLaneStarts`): whether the pushes have begun, the shares of
    /// drifted and fallen starts, and the entries of the table of lying frames the fleet found.
    pub fn returnLaneStarts(self: *const Fleet) rbt.ReturnLaneStarts {
        const starts: rbt.ReturnLaneStarts = .{
            .pushes_begun = self.pushesHaveBegun(),
            .drift_share = self.options.drift_starts.share,
            .fallen_share = self.options.fallen_starts.share,
            .lying_frame_count = @intCast(self.lying_frames.len),
        };
        return starts;
    }

    /// A RISE BEGUN for character `env`, its clip of `origin` (`RiseOrigin`), as a device's host gives it: counted
    /// begun, and the character's rise under way from now - the one before it, if the character was still on one,
    /// counted replaced.
    pub fn noteRiseOf(self: *Fleet, env: usize, origin: RiseOrigin) void {
        if (self.rise_origins[env]) |replaced_origin| {
            self.rises.replaced[@backingInt(replaced_origin)] += 1;
        }
        self.rise_origins[env] = origin;
        self.rises.begun[@backingInt(origin)] += 1;
    }

    /// A RETURN in the return lane's counts, by the kind of start of character `env`'s episode it was made in - and in
    /// its group's own, where that episode was drawn ruled or is the student's (`countsOfGroup`); and in the rises'
    /// counts, as the return of the rise the character was on (`noteRiseOf`), which then is over.
    pub fn noteReturnOf(self: *Fleet, env: usize) void {
        if (self.rise_origins[env]) |risen_origin| {
            self.rises.returned[@backingInt(risen_origin)] += 1;
            self.rise_origins[env] = null;
        }
        const group_counts: ?*LaneCounts = self.countsOfGroup(self.start_groups[env]);
        switch (self.start_kinds[env]) {
            .ordinary => {},
            .drifted => {
                self.drifted_returns += 1;
                if (group_counts) |counts| {
                    counts.drifted_returns += 1;
                }
            },
            .fallen => {
                self.fallen_returns += 1;
                if (group_counts) |counts| {
                    counts.fallen_returns += 1;
                }
            },
        }
    }

    /// THE PLANNED HALF's COUNTS (`rbt.ReturnGroup`): everyone's by kind, less the ruled half's and the student's.
    pub fn plannedLane(self: *const Fleet) LaneCounts {
        const everyone: LaneCounts = .{
            .drifted_starts = self.drifted_starts,
            .fallen_starts = self.fallen_starts,
            .drifted_returns = self.drifted_returns,
            .fallen_returns = self.fallen_returns,
        };
        return everyone.less(self.ruled_lane).less(self.student_lane);
    }

    /// A DEVICE's NEW EPISODE in the return lane's counts, as its host draws the kind and the half again
    /// (`rbt.drawStartKind`, `rbt.drawReturnGroup`): character `env`'s kind and group kept for its returns - the
    /// group the half drawn, or the student's for one of its characters (`groupOfNewEpisode`) - its start counted as
    /// the fleet's own restart counts it. A rise the character was still on ended with the episode before.
    pub fn noteDeviceStart(
        self: *Fleet,
        env: usize,
        kind: rbt.StartKind,
        drawn_half: rbt.ReturnGroup,
    ) void {
        if (self.rise_origins[env]) |ended_origin| {
            self.rises.ended[@backingInt(ended_origin)] += 1;
            self.rise_origins[env] = null;
        }
        self.start_kinds[env] = kind;
        self.start_groups[env] = self.groupOfNewEpisode(env, drawn_half);
        self.countStart(env, kind);
    }

    /// How long one of this fleet's steps lasts: one DECISION, `Options.decide_every` physics steps of the model's
    /// timestep. Every count of the fleet's steps becomes time through this.
    pub fn decisionSeconds(self: *const Fleet) f32 {
        return secondsPerDecision(self.m.opt.timestep, self.options.decide_every);
    }

    /// The last frame an episode may start at on `clip`: frame 1 is the first (a reference velocity needs the frame
    /// before it), and a start must leave a whole decision's frames before the clip's last.
    fn lastStartFrame(self: *const Fleet, clip: *const dance.Clip) usize {
        const decision_frames: usize = self.options.decide_every;
        return clip.frame_count - 1 - decision_frames;
    }

    /// A FINISHED EPISODE INTO ITS START BIN (`rbt.foldEndedEpisode`): what the character's arrays hold of it - its
    /// start bin, its discounted return, its rewards' sum and its decisions; `ended_by_failure` false for an episode
    /// cut short, whose remaining return is then estimated. A device's host folds a device's episodes by the same
    /// function, from what the device kept of each.
    fn foldEpisodeIntoStartBin(self: *Fleet, env: usize, ended_by_failure: bool) void {
        const curriculum: ResetCurriculum = self.options.curriculum;
        const ended: rbt.EndedEpisode = .{
            .start_bin = @intCast(self.start_bins[env]),
            .discounted_return = self.episode_discounted_returns[env],
            .reward_sum = self.episode_reward_sums[env],
            .decisions = self.episode_decisions[env],
            .ended_by_failure = ended_by_failure,
        };
        rbt.foldEndedEpisode(curriculum.rule, curriculum.discount, self.bin_returns, ended);
    }

    /// AN ENDED EPISODE COUNTED IN THE BIN IT ENDED IN (`rbt.StartCurriculumRule`'s failures): its home's clip's bin at
    /// home's last frame (`rbt.binOfFrame`) - one more ending there, and one more failure if it ended by one. Home is
    /// the reference the episode was judged against (`homeClipOf`): a way's own clip has no bin in this. The counts
    /// are folded into the bins' failure rates once every ending of the decision is counted (`foldStartBinFailures`).
    fn countEndingInBin(self: *Fleet, env: usize, ended_by_failure: bool) void {
        const clip_index: usize = self.homeClipOf(env);
        const clip: *const dance.Clip = self.clips[clip_index];
        const bins_first: usize = self.bins_start[clip_index];
        const bin_count: u32 = @intCast(self.bins_start[clip_index + 1] - bins_first);
        const bin_frames: u32 = @intCast(binFrames(clip, self.options.curriculum));
        const last_frame: u32 = @intCast(clip.frame_count - 1);
        const home_frame: u32 = self.homeClockOf(env).head.clipTime(last_frame).frame;
        const bin_in_clip: u32 = rbt.binOfFrame(home_frame, bin_frames, bin_count);
        const bin: usize = bins_first + bin_in_clip;
        self.bin_ended_counts[bin] += 1;
        if (ended_by_failure) {
            self.bin_failed_counts[bin] += 1;
        }
    }

    /// THE DECISION's ENDINGS INTO THE BINS' FAILURE RATES (`rbt.startBinFailureAfter`), once all are counted: every
    /// bin's rate kept at `failure_keep`, then moved toward the share of the episodes that ended in it by failure,
    /// and the counts cleared for the next decision. Called for a decision in which some episode ended
    /// (`restartEnded`), before the starts it makes are drawn.
    fn foldStartBinFailures(self: *Fleet) void {
        const rule: rbt.StartCurriculumRule = self.options.curriculum.rule;
        for (self.bin_failure_rates, self.bin_failed_counts, self.bin_ended_counts) |*rate, *failed, *ended| {
            const kept_rate: f32 = rate.* * rule.failure_keep;
            rate.* = rbt.startBinFailureAfter(rule, kept_rate, failed.*, ended.*);
            failed.* = 0;
            ended.* = 0;
        }
    }

    /// The frame a new episode on clip `clip_index` starts at: uniform over the clip without a curriculum - one draw
    /// from the fleet's stream, as always - and with one, from its mixture (`ResetCurriculum`): uniform, toward the
    /// bins failing most now, or by the bins' long-run weights. Never the clip's first or last frame: a start needs a
    /// frame before it (its velocity) and one after (its first target).
    pub fn drawStartFrame(self: *Fleet, env: usize, clip_index: usize) usize {
        const clip: *const dance.Clip = self.clips[clip_index];
        if (self.options.slots) {
            // It joins its slot's motion where that has got to: never back in it, nor on in it.
            const now: usize = self.frame[env];
            return clamp(now, slot_present, self.lastStartFrame(clip));
        }
        const curriculum: ResetCurriculum = self.options.curriculum;
        const uniform_frame: bool = curriculum.bin_seconds <= 0;
        if (uniform_frame) {
            const world: u32 = @intCast(env);
            const last: u32 = @intCast(self.lastStartFrame(clip));
            return 1 + rbt.drawBelow(self.draw_seed, world, self.episode_numbers[env], .start_frame, 0, last);
        }
        const bins_first: usize = self.bins_start[clip_index];
        const bins_end: usize = self.bins_start[clip_index + 1];
        // SuperMimic's mixture over this clip's bins, then a bin by one draw against its running sums, then a frame
        // within the bin by another - the character's own draws for this episode (`rbt.drawWord`).
        const softmax: []const f32 = self.bin_softmax[bins_first..bins_end];
        const long_run: []const f32 = self.bin_history_weights[bins_first..bins_end];
        const failure_rates: []const f32 = self.bin_failure_rates[bins_first..bins_end];
        const probabilities: []f32 = self.bin_probabilities[bins_first..bins_end];
        rbt.startBinMixture(curriculum.rule, softmax, long_run, failure_rates, probabilities);
        const world: u32 = @intCast(env);
        const episode: u32 = self.episode_numbers[env];
        const bin_draw: f32 = rbt.drawUniform(self.draw_seed, world, episode, .start_frame, 1);
        var running_total: f32 = 0;
        const bin: usize = for (probabilities, 0..) |probability, bin_index| {
            running_total += probability;
            if (bin_draw < running_total) {
                break bin_index;
            }
        } else probabilities.len - 1;
        const bin_frames: usize = binFrames(clip, curriculum);
        const bin_first: usize = bin * bin_frames;
        const bin_end: usize = @min(bin_first + bin_frames, clip.frame_count);
        const bin_width: u32 = @intCast(@max(bin_end -| bin_first, 1));
        const within: usize = rbt.drawBelow(self.draw_seed, world, episode, .start_frame, 2, bin_width);
        const last_start: usize = self.lastStartFrame(clip);
        return clamp(bin_first + within, 1, last_start);
    }

    /// SuperMimic's reward for environment `env`'s step just taken (`SuperMimicScales`): its tracking terms for `sim`
    /// against the reference state at the step's frame, the action rate of `actions` (every environment's, as the
    /// step was given them) against the environment's previous ones, and the joints' excess past their soft range -
    /// and the previous action brought up to date.
    fn superMimicReward(self: *Fleet, env: usize, actions: []const f32, sim: State) f32 {
        const scales: SuperMimicScales = self.options.task.super_mimic;
        const action_size: usize = self.action_width;
        const action: []const f32 = actions[env * action_size ..][0..action_size];
        const previous_action: []f32 = self.previous_actions[env * action_size ..][0..action_size];
        const tracking: SuperMimicTracking = superMimicTracking(sim, self.reference.state, self.root, scales);
        const action_rate: f32 = superMimicActionRate(action, previous_action);
        const joint_positions: []const f32 = self.data[env].joint_positions;
        const boxes: []const ?rbt.RotationBox = self.rotation_boxes;
        const joint_excess: f32 = superMimicJointLimitExcess(self.m, boxes, joint_positions, scales.soft_limit_share);
        @memcpy(previous_action, action);
        // The servo's effort through the decision just taken (`rbt.EffortSums`), as means: the torque's over the
        // actuated dofs and the physics steps, the energy's per unit of mass.
        const effort: rbt.EffortSums = self.effort_sums[env];
        const actuated: f32 = _f32(self.m.dof_count - rbt.rootDofCount(self.m));
        const steps_taken: f32 = _f32(self.options.decide_every);
        const effort_cost: f32 = rbt.effortCost(effort, scales, actuated, steps_taken, rbt.characterMass(self.m));
        const penalties: f32 = scales.action_rate_weight * action_rate + scales.joint_limit_weight * joint_excess +
            effort_cost;
        return tracking.total + penalties;
    }

    /// A NEW EPISODE FOR CHARACTER `env` at `clip_index`'s `frame`: its episode number advanced (`beginEpisode`), then
    /// its start (`startEpisodeAt`). Every start advances the number, so no two starts of a character share their
    /// draws.
    pub fn startAt(self: *Fleet, env: usize, clip_index: usize, frame: usize) void {
        self.beginEpisode(env);
        self.startEpisodeAt(env, clip_index, frame);
    }

    /// A FALLEN START FOR CHARACTER `env`: the character as `lying_clip` lies at `lying_frame` (`startAt`, with the
    /// start's rest and noise as any start's), and its reference `reference_frame` of `reference_clip`, placed on it.
    /// The placement puts the reference's trajectory frame (`rbt.trajectoryOf`: its root's point on the floor and its
    /// turn about the vertical) on the character's (`rbt.placementOnto`), so the reference stands where the character
    /// lies, its root over the character's root, facing the character's heading.
    ///
    /// The heading of a body on the floor is its root's turn about the vertical (`rbt.twistAboutVertical`): what is
    /// left of its rotation after the tilt that laid it down. A body that fell back from standing keeps the turn it
    /// stood with - facing its feet, the way a body getting up from its back ends up facing - where the direction its
    /// root faces, now pointing at the sky, has none (`rootHeadingRad`).
    pub fn startFallen(
        self: *Fleet,
        env: usize,
        lying_clip: usize,
        lying_frame: usize,
        reference_clip: usize,
        reference_frame: usize,
    ) void {
        self.startAt(env, lying_clip, lying_frame);
        self.placeReferenceOnCharacter(env, reference_clip, reference_frame);
    }

    /// CHARACTER `env`'s REFERENCE MADE `reference_frame` OF `reference_clip`, PLACED ON IT - a fallen start's second
    /// half (`startFallen`, `restart`): the playhead moved to the frame at its own speed, and the reference's
    /// trajectory frame put on the character's (`rbt.placementOnto`), its root over the character's root, its heading
    /// the character's. The device's `start_fallen` does the same.
    pub fn placeReferenceOnCharacter(
        self: *Fleet,
        env: usize,
        reference_clip: usize,
        reference_frame: usize,
    ) void {
        const data: *const rbt.Data = &self.data[env];
        const character_root: rbt.Pose = .{
            .pos = data.body_positions[self.root],
            .rot = data.body_orientations[self.root],
        };
        const speed: f32 = self.playheads[env].speed;
        self.clip_of[env] = reference_clip;
        self.placePlayhead(env, .{ .origin = @intCast(reference_frame), .speed = speed });
        const reference_root: rbt.Pose = self.clipRootAt(reference_clip, self.playheads[env]);
        self.placements[env] = rbt.placementOnto(rbt.trajectoryOf(character_root), reference_root);
        // The curriculum books the episode under the moment it is judged against, not the lying frame it began on:
        // the lying clip's bins keep the failures of their own starts only.
        if (self.bins_start.len > 0) {
            self.start_bins[env] = self.startBinOf(reference_clip, reference_frame);
        }
    }

    /// A DRIFTED START FOR CHARACTER `env`: the character on its reference at `frame` of `clip_index` (`startAt`),
    /// then the reference moved `distance` metres along the floor, toward `direction` turned from the character's
    /// heading (`rootHeadingRad`, `PushDirection.turnRad`) - the same pose and the same motion, somewhere else. The
    /// reference's features are seen from its own root, so they are the same wherever it is placed; only the root
    /// target shows the character where it went.
    pub fn startDrifted(
        self: *Fleet,
        env: usize,
        clip_index: usize,
        frame: usize,
        distance: f32,
        direction: PushDirection,
    ) void {
        self.startAt(env, clip_index, frame);
        const root_rotation: Quat = self.data[env].body_orientations[self.root];
        const heading_rad: f32 = self.headingRad(root_rotation);
        const toward_rad: f32 = heading_rad + direction.turnRad();
        const offset_x: f32 = distance * @cos(toward_rad);
        const offset_y: f32 = distance * @sin(toward_rad);
        self.placements[env] = .{ .offset_x = offset_x, .offset_y = offset_y };
    }

    /// The character's next episode number: the counter of every draw its start makes (`rbt.drawWord`) - its clip, its
    /// frame, its start noise, a start in trouble. Advanced once per start, before any of them is drawn.
    fn beginEpisode(self: *Fleet, env: usize) void {
        self.episode_numbers[env] +%= 1;
    }

    /// EVERY CHARACTER WHOSE EPISODE ENDED THIS DECISION, restarted together - after every finished episode is folded
    /// into its start bin and counted where it ended, with the bins' failure rates folded (`foldStartBinFailures`) and
    /// the curriculum refreshed once for the round (`refreshStartBins`), as SuperMimic's sampler draws every start of
    /// a step in one call. No character's start depends on another's place in the step's
    /// loop, and the device, resetting its worlds in parallel, can match it.
    fn restartEnded(self: *Fleet) void {
        const any_ended: bool = for (self.ended_this_decision) |ended| {
            if (ended) {
                break true;
            }
        } else false;
        if (!any_ended) {
            return;
        }
        if (self.bins_start.len > 0) {
            self.foldStartBinFailures();
            self.refreshStartBins();
        }
        // The bodies they leave, every one before any start draws among them. Who goes on leaves none.
        if (self.left_bodies.len > 0) {
            for (self.ended_this_decision, self.went_on, 0..) |ended, went_on, env| {
                const is_left: bool = ended and !went_on;
                if (is_left) {
                    self.keepLeftBody(env);
                }
            }
        }
        for (self.ended_this_decision, self.went_on, 0..) |*ended, went_on, env| {
            if (!ended.*) {
                continue;
            }
            ended.* = false;
            if (went_on) {
                self.goOnFromHere(env);
            } else {
                self.restart(env);
            }
        }
    }

    /// A NEW EPISODE FOR CHARACTER `env` WHERE HE IS, AS HE IS (`went_on`): his body, his filters and his action before
    /// stay. So does his reference, at its moment, until whoever writes it begins another on his body.
    fn goOnFromHere(self: *Fleet, env: usize) void {
        self.beginEpisode(env);
        self.beginCounts(env, self.clip_of[env], self.frame[env]);
        self.start_kinds[env] = .ordinary;
    }

    /// THE MOMENTS TO GO ON BY AND THE ROOM FOR THE BODIES LEFT (`CarryOn`), made once, with the fleet: every clip's
    /// frames `MatchingTable.seconds_apart` apart, from the first a start may take. Memory: `owned`, the fleet's.
    fn prepareCarryOn(self: *Fleet, gpa: Allocator, owned: Allocator) !void {
        const vectors_a_look: usize = MatchingTable.vectorsALook(self.m.body_count);
        var data: rbt.Data = try .init(gpa, self.m);
        defer data.deinit();
        var state: State = try .init(gpa, self.m.body_count);
        defer state.deinit(gpa);
        var frames: ArrayList(u32) = .empty;
        const clip_starts: []usize = try owned.alloc(usize, self.clips.len + 1);
        for (self.clips, clip_starts[0..self.clips.len]) |clip, *clip_start| {
            clip_start.* = frames.items.len;
            const frames_apart: usize = @round(MatchingTable.seconds_apart / clip.frame_time);
            const frames_left: usize = @round(MatchingTable.seconds_left / clip.frame_time);
            const last_frame: usize = self.lastStartFrame(clip) -| frames_left;
            var frame: usize = 1;
            while (frame <= last_frame) : (frame += @max(frames_apart, 1)) {
                try frames.append(owned, @intCast(frame));
            }
        }
        clip_starts[self.clips.len] = frames.items.len;
        const looks: []Vec = try owned.alloc(Vec, frames.items.len * vectors_a_look);
        for (self.clips, 0..) |clip, clip_index| {
            for (clip_starts[clip_index]..clip_starts[clip_index + 1]) |moment| {
                self.referenceStateInto(clip, frames.items[moment], &data, &state);
                MatchingTable.lookInto(state, self.root, looks[moment * vectors_a_look ..][0..vectors_a_look]);
            }
        }
        self.matching = .{
            .looks = looks,
            .frames = frames.items,
            .clip_starts = clip_starts,
            .vectors_a_look = vectors_a_look,
        };
        try self.makeRoomForLeftBodies(owned);
    }

    /// Room for the last `CarryOn.kept_bodies` bodies that episodes leave. Memory: `owned`, the fleet's.
    fn makeRoomForLeftBodies(self: *Fleet, owned: Allocator) !void {
        const vectors_a_look: usize = MatchingTable.vectorsALook(self.m.body_count);
        self.left_bodies = try owned.alloc(LeftBody, self.options.carry_on.kept_bodies);
        for (self.left_bodies) |*left| {
            left.* = .{
                .positions = try owned.alloc(f32, self.m.coordinate_count),
                .velocities = try owned.alloc(f32, self.m.dof_count),
                .applied_action = try owned.alloc(f32, self.action_width),
                .previous_action = try owned.alloc(f32, self.action_width),
                .look = try owned.alloc(Vec, vectors_a_look),
            };
        }
    }

    /// CHARACTER `env`'s BODY KEPT AS ITS EPISODE LEFT IT (`CarryOn`), before its restart replaces it, in the oldest
    /// one's place. One whose numbers broke is nobody's.
    fn keepLeftBody(self: *Fleet, env: usize) void {
        const data: *const rbt.Data = &self.data[env];
        for ([_][]const f32{ data.joint_positions, data.joint_velocities }) |numbers| {
            for (numbers) |number| {
                if (!isFinite(number)) {
                    return;
                }
            }
        }
        const action_size: usize = self.action_width;
        const left: LeftBody = self.left_bodies[self.bodies_left % self.left_bodies.len];
        @memcpy(left.positions, data.joint_positions);
        // As on a floor at 0, wherever he lay: the next one's ground is another.
        const root_height_at: usize = self.m.joint_first_coordinate[0] + 2;
        left.positions[root_height_at] -= self.levelUnder(env);
        @memcpy(left.velocities, data.joint_velocities);
        @memcpy(left.applied_action, self.applied_actions[env * action_size ..][0..action_size]);
        @memcpy(left.previous_action, self.previous_actions[env * action_size ..][0..action_size]);
        MatchingTable.lookInto(self.terminal[env], self.root, left.look);
        self.bodies_left += 1;
    }

    /// CHARACTER `env`'s EPISODE CARRIED ON, where its draw says so (`CarryOn.share`): on one of the bodies left, the
    /// nearest moment of clip `clip_index` placed on it - the first of `CarryOn.tries` bodies drawn that has one near
    /// enough. Its filters go on from what they held: the body does. False, nothing done, where the draw says no or no
    /// body drawn is near.
    fn tryCarryOn(self: *Fleet, env: usize, clip_index: usize) bool {
        const carry_on: CarryOn = self.options.carry_on;
        const kept: u32 = @intCast(@min(self.bodies_left, self.left_bodies.len));
        if (kept == 0) {
            return false;
        }
        const world: u32 = @intCast(env);
        const episode: u32 = self.episode_numbers[env];
        const chance: f32 = rbt.drawUniform(self.draw_seed, world, episode, .start_carried, 0);
        if (chance >= carry_on.share) {
            return false;
        }
        for (0..carry_on.tries) |attempt| {
            const index: u32 = @intCast(attempt);
            const drawn: u32 = rbt.drawBelow(self.draw_seed, world, episode, .start_left_body, index, kept);
            const left: LeftBody = self.left_bodies[drawn];
            const moment: MatchingTable.Moment = self.matching.nearest(clip_index, left.look) orelse return false;
            if (moment.distance > carry_on.farthest) {
                continue;
            }
            self.startOnBody(env, clip_index, moment.frame, left.positions, left.velocities);
            const action_size: usize = self.action_width;
            @memcpy(self.applied_actions[env * action_size ..][0..action_size], left.applied_action);
            @memcpy(self.previous_actions[env * action_size ..][0..action_size], left.previous_action);
            self.carried_starts += 1;
            self.carried_distance_sum += moment.distance;
            return true;
        }
        return false;
    }

    /// THE CURRICULUM's ROUND, once per decision with any start: each clip's softmax over its bins' returns
    /// (`rbt.startBinSoftmax`), folded into its long-run average (`rbt.foldStartBinHistory`). Every start of the round
    /// reads both, unchanged, through `rbt.startBinMixture`.
    pub fn refreshStartBins(self: *Fleet) void {
        const curriculum: ResetCurriculum = self.options.curriculum;
        const return_scale: f32 = curriculum.returnScale();
        for (0..self.clips.len) |clip_index| {
            const bins_first: usize = self.bins_start[clip_index];
            const bins_end: usize = self.bins_start[clip_index + 1];
            const returns: []const f32 = self.bin_returns[bins_first..bins_end];
            const softmax: []f32 = self.bin_softmax[bins_first..bins_end];
            const long_run: []f32 = self.bin_history_weights[bins_first..bins_end];
            rbt.startBinSoftmax(curriculum.rule, returns, return_scale, softmax);
            rbt.foldStartBinHistory(curriculum.rule, long_run, softmax);
        }
    }

    /// EVERY CLIP's MIXTURE AS RUNNING SUMS, into `out_sums`, one per bin of every clip: within each clip the bins'
    /// probabilities as they stand now (`rbt.startBinMixture` of the clip's softmax, long-run weights and failure
    /// rates), summed in order - the first bin's probability, the first two's, up to 1 at the clip's last -
    /// restarting at each clip. A start's bin is the first whose sum passes its draw (`drawStartFrame`); a device
    /// draws against these sums (robotgpu's `begin_reset`), and is given them with the bins before its first decision.
    pub fn startBinRunningSums(self: *const Fleet, out_sums: []f32) void {
        // A fleet without a curriculum has no bins, and no sums.
        if (self.bins_start.len == 0) {
            return;
        }
        const rule: rbt.StartCurriculumRule = self.options.curriculum.rule;
        for (0..self.clips.len) |clip_index| {
            const bins_first: usize = self.bins_start[clip_index];
            const bins_end: usize = self.bins_start[clip_index + 1];
            const softmax: []const f32 = self.bin_softmax[bins_first..bins_end];
            const long_run: []const f32 = self.bin_history_weights[bins_first..bins_end];
            const failure_rates: []const f32 = self.bin_failure_rates[bins_first..bins_end];
            const clip_sums: []f32 = out_sums[bins_first..bins_end];
            rbt.startBinMixture(rule, softmax, long_run, failure_rates, clip_sums);
            var running_sum: f32 = 0;
            for (clip_sums) |*probability_then_sum| {
                running_sum += probability_then_sum.*;
                probability_then_sum.* = running_sum;
            }
        }
    }

    /// The curriculum's bin of a start at `frame` of clip `clip_index`: the clip's bin the frame falls in.
    fn startBinOf(self: *const Fleet, clip_index: usize, frame: usize) usize {
        const bin_in_clip: usize = frame / binFrames(self.clips[clip_index], self.options.curriculum);
        const bins_first: usize = self.bins_start[clip_index];
        const bins_end: usize = self.bins_start[clip_index + 1];
        return @min(bins_first + bin_in_clip, bins_end - 1);
    }

    /// A new episode for `env` EXACTLY at `frame` of clip `clip_index`: the character put on the reference there
    /// (and rested on the floor, and pushed off it by `start_noise`, as the task says), its clock at that frame.
    /// `restart` calls it with a random clip and frame - the random draws in the same order as always, so a fleet's
    /// runs are bit-for-bit what they were; a JUDGE calls it with chosen ones (`judge`).
    fn startEpisodeAt(self: *Fleet, env: usize, clip_index: usize, frame: usize) void {
        const clip: *const dance.Clip = self.clips[clip_index];
        const decision_frames: usize = self.options.decide_every;
        const leaves_a_decision: bool = frame + decision_frames < clip.frame_count;
        assertf(frame >= 1 and leaves_a_decision, @src(), "start frame {d} of a {d}-frame clip", .{
            frame,
            clip.frame_count,
        });
        self.clip_of[env] = clip_index;
        resetToFrame(self.m, &self.data[env], clip, frame);
        if (self.options.task.rest_on_floor) {
            self.restWhereHeStands(env);
        }
        // The start's noise from its own draws: the character, its episode (`rbt.drawNormal`).
        const world: u32 = @intCast(env);
        const episode: u32 = self.episode_numbers[env];
        const source: NoiseSource = .{ .drawn = .{ .seed = self.draw_seed, .world = world, .episode = episode } };
        const clearance: f32 = self.options.task.rest_clearance;
        perturbStart(self.m, &self.data[env], self.options.start_noise, source, clearance, self.scratch);
        // The episode's reference at its own speed, from the start's frame (`rbt.drawReferenceSpeed`) - or held there
        // (`Options.reference_held`).
        const speed_range: f32 = self.options.reference_speed_range;
        const drawn_speed: f32 = rbt.drawReferenceSpeed(self.draw_seed, world, episode, speed_range);
        const speed: f32 = if (self.options.reference_held) 0 else drawn_speed;
        self.beginCounts(env, clip_index, frame);
        self.placePlayhead(env, .{ .origin = @intCast(frame), .speed = speed });
        // The filter starts at rest: a tracker's servo aims at the reference until the policy has spoken. A fleet
        // commanded by pose begins where its character stands: the joints' numbers applied become the pose command of
        // the start pose (`rbt.poseCommandsOf`), its servo holding the body where the start placed it - a pose command
        // of zero is the middle of every joint's range, a pose no start is in - and so does the action before (the
        // action rate's, and what the first decision's choice is blended into, `actionBefore`). Commanded from the
        // body's own pose, the action before is a move of nothing: zero. The device's `start_pose_commands` begins a
        // world so. The limbs' stiffnesses start at zero in every form.
        self.commandStartPose(env);
    }

    /// WHAT AN EPISODE of character `env` COUNTS FROM ITS START, begun again for one that starts at `frame` of clip
    /// `clip_index`: no step taken, no push borne, its reference where its clip has it.
    fn beginCounts(self: *Fleet, env: usize, clip_index: usize, frame: usize) void {
        // The curriculum's view of the new episode: the bin it starts in, nothing earned yet.
        if (self.bins_start.len > 0) {
            self.start_bins[env] = self.startBinOf(clip_index, frame);
            self.episode_discounted_returns[env] = 0;
            self.episode_discount_powers[env] = 1;
            self.episode_reward_sums[env] = 0;
            self.episode_decisions[env] = 0;
        }
        self.placements[env] = .{};
        self.blends[env] = .{};
        // A fresh episode follows no way: its reference is its home.
        self.follows_way[env] = false;
        self.steps[env] = 0;
        // No aftermath in a fresh episode. `in_aftermath` is left alone: it describes the step just taken, and the step
        // that ends an aftermath is one of its steps, even though the episode it ended is replaced here.
        self.aftermath_steps_left[env] = 0;
        self.return_streaks[env] = 0;
        // Nor a watched push: one that was pending ended with the episode before (`rbt.settleWatchedPush`).
        self.watched_push_left[env] = 0;
        self.decisions_since_push[env] = maxInt(u32);
        self.effort_sums[env] = .{};
        self.body_efforts[env] = .{};
        self.segment[env] = self.next_segment;
        self.next_segment += 1;
    }

    /// CHARACTER `env`'s FILTERS AT ITS EPISODE's START, from the pose it stands in (`startEpisodeAt` says why): at
    /// rest for a tracker, the start pose's command for a fleet commanded by pose.
    fn commandStartPose(self: *Fleet, env: usize) void {
        const action_size: usize = self.action_width;
        const previous: []f32 = self.previous_actions[env * action_size ..][0..action_size];
        const applied: []f32 = self.applied_actions[env * action_size ..][0..action_size];
        @memset(previous, 0);
        @memset(applied, 0);
        if (self.options.command.byPose()) {
            const joint_numbers: usize = actionSize(self.m);
            const start_pose: []const f32 = self.data[env].joint_positions;
            const reach: f32 = self.options.action_scale;
            rbt.poseCommandsOf(self.m, self.rotation_boxes, reach, start_pose, applied[0..joint_numbers]);
            const commands_from_middle: bool = self.options.command == .pose;
            if (commands_from_middle) {
                @memcpy(previous[0..joint_numbers], applied[0..joint_numbers]);
            }
        }
    }

    /// AN EPISODE BEGUN ON A BODY THAT IS NOT ITS CLIP's: begun at `frame` of clip `clip_index` (`startEpisodeAt`),
    /// then the character put at `positions` and moving at `velocities`, its filters holding that pose - and its
    /// reference placed on it (`placeReferenceOnCharacter`).
    fn startOnBody(
        self: *Fleet,
        env: usize,
        clip_index: usize,
        frame: usize,
        positions: []const f32,
        velocities: []const f32,
    ) void {
        self.startEpisodeAt(env, clip_index, frame);
        self.putOnBody(env, positions, velocities);
        self.placeReferenceOnCharacter(env, clip_index, frame);
    }

    /// CHARACTER `env` put at `positions`, moving at `velocities`, its filters holding that pose.
    fn putOnBody(
        self: *Fleet,
        env: usize,
        positions: []const f32,
        velocities: []const f32,
    ) void {
        const data: *rbt.Data = &self.data[env];
        @memcpy(data.joint_positions, positions);
        @memcpy(data.joint_velocities, velocities);
        data.stage = .stale;
        rbt.forward(self.m, data);
        // A body that lay across a step elsewhere may reach into the ground here.
        const lies_on_land: bool = self.options.task.ground != null;
        if (lies_on_land) {
            self.restWhereHeStands(env);
        }
        self.commandStartPose(env);
    }

    /// AN EPISODE BEGUN ON A BODY FALLEN IN PHYSICS (`FallenPose`): on the body where the fall left it, moving as it
    /// moved, the get-up its reference (`startOnBody`).
    pub fn startOnFallenPose(self: *Fleet, env: usize, fallen: FallenPose) void {
        self.startOnBody(env, fallen.clip, fallen.frame, fallen.positions, fallen.velocities);
    }

    /// What the policy sees for every environment: the simulated character and the reference it is
    /// chasing, each in the root's frame. `out` is `envs * observationSize(m)` long.
    pub fn observe(self: *Fleet, out: []f32) void {
        const size: usize = observationSize(self.m);
        assertf(out.len == self.options.envs * size, @src(), "observations are {d} long, want {d}", .{
            out.len,
            self.options.envs * size,
        });
        const half: usize = size / 2;
        for (0..self.options.envs) |env| {
            const clip: *const dance.Clip = self.clips[self.clip_of[env]];
            rbt.forward(self.m, &self.data[env]);
            stateOf(self.m, &self.data[env], &self.sim_state);
            local(self.sim_state, self.root, out[env * size ..][0..half]);
            self.referenceFeaturesAt(clip, env, out[env * size + half ..][0..half]);
        }
    }

    /// The reference's whole-body state at `frame`, into a caller's `State` with a caller's
    /// scratch `Data` - so a planner can ask about frames ahead without disturbing the fleet's own.
    pub fn referenceStateInto(
        self: *const Fleet,
        clip: *const dance.Clip,
        frame: u32,
        d: *rbt.Data,
        out: *State,
    ) void {
        const at: usize = @min(@as(usize, frame), clip.frame_count - 1);
        const root_len: usize = clip.nq - self.m.coordinate_count;
        @memcpy(d.joint_positions, clip.pose(at)[root_len..]);
        const previous: usize = if (at == 0) 0 else at - 1;
        rbt.differentiatePos(
            self.m,
            d.joint_velocities,
            clip.pose(previous)[root_len..],
            clip.pose(at)[root_len..],
            clip.frame_time,
        );
        d.stage = .stale;
        // The bodies' poses and velocities alone, not the dynamics (`rbt.forward`): the same numbers to the bit, and a
        // reference is evaluated for every character at every decision (Dec 21: the mass matrix, its factorisation and
        // the constraints were most of a learner's serial time).
        rbt.kinematics(self.m, d);
        rbt.comPos(self.m, d);
        rbt.comVel(self.m, d);
        stateOf(self.m, d, out);
    }

    /// THE REFERENCE's BODIES at every frame of `clip`, for the device's judgement: the reference's state
    /// (`referenceStateInto`, with the caller's scratch `d` and `state`), each body as `rbt.reference_body_numbers`
    /// numbers - its position, rotation, velocity and angular velocity, then its lowest point - frame after frame.
    /// `out` is `clip.frame_count * m.body_count * rbt.reference_body_numbers` long.
    pub fn clipReferenceBodies(
        self: *Fleet,
        clip: *const dance.Clip,
        d: *rbt.Data,
        state: *State,
        out: []f32,
    ) void {
        const body_count: usize = self.m.body_count;
        const per_body: usize = rbt.reference_body_numbers;
        const frame_size: usize = body_count * per_body;
        assertf(out.len == clip.frame_count * frame_size, @src(), "clipReferenceBodies: {d} numbers, want {d}", .{
            out.len,
            clip.frame_count * frame_size,
        });
        for (0..clip.frame_count) |frame| {
            self.referenceStateInto(clip, @intCast(frame), d, state);
            for (0..body_count) |body| {
                const at: []f32 = out[frame * frame_size + body * per_body ..][0..per_body];
                at[0..4].* = state.positions[body];
                at[4..8].* = state.rotations[body];
                at[8..12].* = state.velocities[body];
                at[12..16].* = state.angular[body];
                at[16..20].* = .{ state.lowest[body], 0, 0, 0 };
            }
        }
    }

    /// THE REFERENCE's HALF OF THE OBSERVATION at every frame of `clip` - what `observe` writes second, computed once
    /// for a clip rather than at every decision: frame after frame, `localSize` numbers each, the reference's state
    /// (`referenceStateInto`, with the caller's scratch `d` and `state`) in the root's frame (`local`). `out` is
    /// `clip.frame_count * localSize(m.body_count)` long. The device's observation reads these rows.
    pub fn clipReferenceFeatures(
        self: *Fleet,
        clip: *const dance.Clip,
        d: *rbt.Data,
        state: *State,
        out: []f32,
    ) void {
        const row_size: usize = localSize(self.m.body_count);
        assertf(out.len == clip.frame_count * row_size, @src(), "clipReferenceFeatures: {d} numbers, want {d}", .{
            out.len,
            clip.frame_count * row_size,
        });
        for (0..clip.frame_count) |frame| {
            self.referenceStateInto(clip, @intCast(frame), d, state);
            local(state.*, self.root, out[frame * row_size ..][0..row_size]);
        }
    }

    /// ONE MOTION's REFERENCE - `clip` at the playhead `head` - into `state`, as the clip holds it, and its coordinates
    /// into `coordinates`: at a frame at the clips' own speed, the frame's state (`referenceStateInto`); between two
    /// frames, or at another speed, the two frames' states each body's vectors a phase of the way from the one to the
    /// other (`interpolateState`) - the device's rule for its tables' rows, so the fleet and the device judge against
    /// one reference - and the coordinates between the two frames' (`rbt.interpolatePose`). With `scratch`'s data and
    /// its next state.
    fn motionStateInto(
        self: *const Fleet,
        clip: *const dance.Clip,
        head: rbt.ReferencePlayhead,
        state: *State,
        coordinates: []f32,
        scratch: *ReferenceScratch,
    ) void {
        const last_frame: u32 = @intCast(clip.frame_count - 1);
        const time: rbt.ClipTime = head.clipTime(last_frame);
        const root_len: usize = clip.nq - self.m.coordinate_count;
        const from: []const f32 = clip.pose(time.frame)[root_len..];
        self.referenceStateInto(clip, time.frame, &scratch.data, state);
        const at_a_frame: bool = time.phase == 0 and head.speed == 1;
        if (at_a_frame) {
            @memcpy(coordinates, from);
            return;
        }
        const next_frame: u32 = time.nextFrame();
        self.referenceStateInto(clip, next_frame, &scratch.data, &scratch.next_state);
        interpolateState(state.*, scratch.next_state, time.phase, head.speed, state);
        const to: []const f32 = clip.pose(next_frame)[root_len..];
        rbt.interpolatePose(self.m, from, to, time.phase, coordinates);
    }

    /// ONE MOTION's FEATURES - `clip` at the playhead `head` - `local`'s layout into `out`: at a frame at the clips'
    /// own speed, the frame's own; otherwise the two frames' features, number by number a phase of the way from the one
    /// to the other and the velocities' times the speed (`rbt.interpolateReferenceFeature`) - as the device
    /// interpolates its tables' feature rows (robotgpu's `observe_reference`). A placement changes none of them. With
    /// `scratch`'s data, state, next state and next features: its state is left the frame's, not the reference's.
    fn motionFeaturesInto(
        self: *const Fleet,
        clip: *const dance.Clip,
        head: rbt.ReferencePlayhead,
        out: []f32,
        scratch: *ReferenceScratch,
    ) void {
        const last_frame: u32 = @intCast(clip.frame_count - 1);
        const time: rbt.ClipTime = head.clipTime(last_frame);
        self.referenceStateInto(clip, time.frame, &scratch.data, &scratch.state);
        local(scratch.state, self.root, out);
        const at_a_frame: bool = time.phase == 0 and head.speed == 1;
        if (at_a_frame) {
            return;
        }
        self.referenceStateInto(clip, time.nextFrame(), &scratch.data, &scratch.next_state);
        local(scratch.next_state, self.root, scratch.next_features);
        const layout: rbt.LocalLayout = .of(@intCast(self.m.body_count));
        for (out, scratch.next_features, 0..) |*number, next_number, feature| {
            const kind: rbt.LocalFeatureKind = layout.kindOf(@intCast(feature));
            number.* = rbt.interpolateReferenceFeature(kind, number.*, next_number, time.phase, head.speed);
        }
    }

    /// A free root's coordinates placed in the world (`rbt.ReferencePlacement`): its position and its orientation. A
    /// model whose root is fixed has none to place.
    fn placeRootCoordinates(
        self: *const Fleet,
        placement: rbt.ReferencePlacement,
        coordinates: []f32,
    ) void {
        const has_free_root: bool = self.m.joint_count > 0 and self.m.joint_type[0] == .free;
        if (!has_free_root or placement.isNone()) {
            return;
        }
        const root: rbt.JointCoordinates = rbt.readJointCoordinates(self.m, 0, coordinates);
        const position: Vec = placement.placePoint(root.freePosition());
        const orientation: Quat = placement.placeRotation(root.freeOrientation());
        rbt.writeJointCoordinates(self.m, 0, .ofFree(position, orientation), coordinates);
    }

    /// THE REFERENCE PLACED in the world (`rbt.ReferencePlacement`): every body's position, rotation, velocity and
    /// angular velocity in `scratch.state`, and the free root's coordinates in `scratch.data` - nothing else is seen
    /// from the world. No placement moves nothing.
    fn placeReference(
        self: *const Fleet,
        placement: rbt.ReferencePlacement,
        scratch: *ReferenceScratch,
    ) void {
        if (placement.isNone()) {
            return;
        }
        const state: State = scratch.state;
        for (1..state.bodies()) |body| {
            state.positions[body] = placement.placePoint(state.positions[body]);
            state.rotations[body] = placement.placeRotation(state.rotations[body]);
            state.velocities[body] = placement.placeDirection(state.velocities[body]);
            state.angular[body] = placement.placeDirection(state.angular[body]);
        }
        self.placeRootCoordinates(placement, scratch.data.joint_positions);
        scratch.data.stage = .stale;
    }

    /// THE BLENDED REFERENCE, into `scratch.state` and `scratch.data`'s coordinates: the blend's two motions where
    /// their playheads stand - the one it leaves (`blend`) and the one it arrives at, `clip` at `head` - each body
    /// joint by joint from the two motions' features, the root on the blend's trajectory frame
    /// (`rbt.blendedBodyMotion`), each body's lowest point from the two motions' depths (`rbt.blendedLowestPoint`), and
    /// the coordinates joint by joint (`rbt.interpolatePose`) at the blend's weight, the free root's the blended root.
    fn blendedReferenceInto(
        self: *const Fleet,
        clip: *const dance.Clip,
        head: rbt.ReferencePlayhead,
        blend: rbt.ReferenceBlend,
        progress: rbt.BlendProgress,
        scratch: *ReferenceScratch,
    ) void {
        const leaving_clip: *const dance.Clip = self.clips[blend.leaving_clip];
        const leaving_state: *State = &scratch.motion_states[0];
        const arriving_state: *State = &scratch.motion_states[1];
        self.motionStateInto(leaving_clip, blend.leaving, leaving_state, scratch.motion_coordinates[0], scratch);
        self.motionStateInto(clip, head, arriving_state, scratch.motion_coordinates[1], scratch);
        self.motionFeaturesInto(leaving_clip, blend.leaving, scratch.motion_features[0], scratch);
        self.motionFeaturesInto(clip, head, scratch.motion_features[1], scratch);
        const root: u32 = @intCast(self.root);
        const motions: FeatureMotions = .{
            .root = root,
            .parents = self.m.body_parent,
            .layout = .of(@intCast(self.m.body_count)),
            .leaving = scratch.motion_features[0],
            .arriving = scratch.motion_features[1],
        };
        var roots: [2]rbt.MovingPose = undefined;
        for (&roots, scratch.motion_states) |*motion_root, motion_state| {
            motion_root.* = .{
                .pose = .{ .pos = motion_state.positions[root], .rot = motion_state.rotations[root] },
                .velocity = motion_state.velocities[root],
                .angular = motion_state.angular[root],
            };
        }
        const trajectory: rbt.Pose = blend.trajectory.floorPose();
        const weight: f32 = progress.weightIn(0);
        const state: State = scratch.state;
        state.positions[0] = arriving_state.positions[0];
        state.rotations[0] = arriving_state.rotations[0];
        state.velocities[0] = arriving_state.velocities[0];
        state.angular[0] = arriving_state.angular[0];
        state.lowest[0] = arriving_state.lowest[0];
        for (1..state.bodies()) |body_index| {
            const body: u32 = @intCast(body_index);
            const blended: rbt.MovingPose =
                rbt.blendedBodyMotion(FeatureMotions, motions, trajectory, roots[0], roots[1], body, progress);
            state.positions[body] = blended.pose.pos;
            state.rotations[body] = blended.pose.rot;
            state.velocities[body] = blended.velocity;
            state.angular[body] = blended.angular;
            state.lowest[body] = rbt.blendedLowestPoint(
                blended.pose.pos[2],
                leaving_state.lowest[body],
                leaving_state.positions[body][2],
                arriving_state.lowest[body],
                arriving_state.positions[body][2],
                weight,
            );
        }
        const coordinates: []f32 = scratch.data.joint_positions;
        rbt.interpolatePose(self.m, scratch.motion_coordinates[0], scratch.motion_coordinates[1], weight, coordinates);
        const has_free_root: bool = self.m.joint_count > 0 and self.m.joint_type[0] == .free;
        if (has_free_root) {
            const blended_root: rbt.JointCoordinates = .ofFree(state.positions[root], state.rotations[root]);
            rbt.writeJointCoordinates(self.m, 0, blended_root, coordinates);
        }
        scratch.data.stage = .stale;
    }

    /// THE REFERENCE AT THE CLOCK `clock` - `clip` the motion it plays, or arrives at through a blend - into
    /// `scratch.state`, and its coordinates into `scratch.data` (`motionStateInto`), placed where its motion is
    /// (`placeReference`); or, through a blend, the blended reference (`blendedReferenceInto`) - where the blend
    /// begins, the motion it leaves. Reads the fleet and writes only `scratch`: callers with scratches of their own may
    /// evaluate references at once, at any clocks.
    pub fn referenceOfClock(
        self: *const Fleet,
        clip: *const dance.Clip,
        clock: rbt.ReferenceClock,
        scratch: *ReferenceScratch,
    ) void {
        const head: rbt.ReferencePlayhead = clock.head;
        const blend: rbt.ReferenceBlend = clock.blend;
        var motion_clip: *const dance.Clip = clip;
        var motion_head: rbt.ReferencePlayhead = head;
        if (blend.isBlending()) {
            const progress: rbt.BlendProgress = blend.progressAt(head.steps, self.m.opt.timestep);
            if (progress.done > 0) {
                self.blendedReferenceInto(clip, head, blend, progress, scratch);
                return;
            }
            motion_clip = self.clips[blend.leaving_clip];
            motion_head = blend.leaving;
        }
        const coordinates: []f32 = scratch.motion_coordinates[1];
        self.motionStateInto(motion_clip, motion_head, &scratch.state, coordinates, scratch);
        const last_frame: u32 = @intCast(motion_clip.frame_count - 1);
        const at_a_frame: bool = motion_head.clipTime(last_frame).phase == 0 and motion_head.speed == 1;
        if (!at_a_frame) {
            // Its coordinates alone are current: nothing derived from them is.
            @memcpy(scratch.data.joint_positions, coordinates);
            scratch.data.stage = .stale;
        }
        self.placeReference(clock.placement, scratch);
    }

    /// THE REFERENCE OF CHARACTER `env` WHERE ITS PLAYHEAD STANDS (`referenceOfClock` at its clock), into the fleet's
    /// own scratch: `reference.state`, and its coordinates in `reference.data`.
    pub fn referenceAt(self: *Fleet, clip: *const dance.Clip, env: usize) void {
        self.referenceOfClock(clip, self.clockOf(env), &self.reference);
    }

    /// THE REFERENCE's FEATURES AT THE CLOCK `clock`, `local`'s layout into `out` (`motionFeaturesInto`) - or,
    /// through a blend, the blended reference's (`blendedReferenceInto`), each body seen from the blended root as
    /// `local` sees any state's; where the blend begins, the motion it leaves. `clip` is the motion it plays or arrives
    /// at; only `scratch` is written, and its state is left the reference's only through a blend.
    pub fn referenceFeaturesOfClock(
        self: *const Fleet,
        clip: *const dance.Clip,
        clock: rbt.ReferenceClock,
        out: []f32,
        scratch: *ReferenceScratch,
    ) void {
        const head: rbt.ReferencePlayhead = clock.head;
        const blend: rbt.ReferenceBlend = clock.blend;
        if (!blend.isBlending()) {
            self.motionFeaturesInto(clip, head, out, scratch);
            return;
        }
        const progress: rbt.BlendProgress = blend.progressAt(head.steps, self.m.opt.timestep);
        if (progress.done == 0) {
            self.motionFeaturesInto(self.clips[blend.leaving_clip], blend.leaving, out, scratch);
            return;
        }
        self.blendedReferenceInto(clip, head, blend, progress, scratch);
        local(scratch.state, self.root, out);
    }

    /// The reference's features of character `env` where its playhead stands (`referenceFeaturesOfClock` at its
    /// clock), in the fleet's own scratch.
    fn referenceFeaturesAt(
        self: *Fleet,
        clip: *const dance.Clip,
        env: usize,
        out: []f32,
    ) void {
        self.referenceFeaturesOfClock(clip, self.clockOf(env), out, &self.reference);
    }

    /// The whole-body state of a recorded frame, rebuilt by forward kinematics. `d` is scratch.
    pub fn stateAt(
        self: *Fleet,
        env: usize,
        index: u64,
        d: *rbt.Data,
        out: *State,
    ) void {
        @memcpy(d.joint_positions, self.replay.poseAt(env, index));
        @memcpy(d.joint_velocities, self.replay.velocityAt(env, index));
        d.stage = .stale;
        rbt.forward(self.m, d);
        stateOf(self.m, d, out);
    }

    /// The servo targets a recorded frame was driven toward: its reference pose, nudged by the
    /// action that was taken. `scratch` is `m.dof_count`, `out` is `m.coordinate_count`.
    pub fn targetsAt(
        self: *Fleet,
        env: usize,
        index: u64,
        scratch: []f32,
        out: []f32,
    ) void {
        // The clip this RECORD was tracking, not the one its environment is on now - they differ
        // for anything older than the environment's last restart.
        const clip: *const dance.Clip = self.clips[self.replay.clipAt(env, index)];
        // The targets the servo ACTUALLY used for this record's step: the next frame, clamped - exactly
        // as `driveOnce` aims. (This must change whenever that does: the structured world model learns
        // from these, and a target one frame off what the fleet used would be a quiet lie in its data.)
        const frame: usize = @min(@as(usize, self.replay.frameAt(env, index)) + 1, clip.frame_count - 1);
        const root_len: usize = clip.nq - self.m.coordinate_count;
        applyAction(
            self.m,
            clip.pose(frame)[root_len..],
            self.replay.actionAt(env, index),
            self.options.action_scale,
            scratch,
            out,
        );
        clampHinges(self.m, out);
    }

    /// A motion's pose `steps` physics steps ahead of the playhead `head` in `clip`, between the two frames around
    /// that time (`rbt.interpolatePose`), held at the clip's last - into `out`. A step ahead is where its servo aims
    /// during the step.
    fn aimedPose(
        m: *const rbt.Model,
        clip: *const dance.Clip,
        head: rbt.ReferencePlayhead,
        steps: u32,
        out: []f32,
    ) void {
        const root_len: usize = clip.nq - m.coordinate_count;
        const last_frame: u32 = @intCast(clip.frame_count - 1);
        const aimed: rbt.ClipTime = head.ahead(steps).clipTime(last_frame);
        const aimed_from: []const f32 = clip.pose(aimed.frame)[root_len..];
        const aimed_to: []const f32 = clip.pose(aimed.nextFrame())[root_len..];
        rbt.interpolatePose(m, aimed_from, aimed_to, aimed.phase, out);
    }

    /// THE REFERENCE `steps` PHYSICS STEPS AHEAD of `aim`'s playhead in `clip`, into `drive.reference_pose`: its
    /// motion's pose that far ahead (`aimedPose`); through a blend, the leaving motion's pose as far ahead and the two
    /// joint by joint at the blend's weight there, the arriving motion's kept meanwhile in `drive.arriving_pose`.
    /// One step ahead is where the servo aims during a step (`driveOnce`); a decision's length ahead, where the
    /// decision's last physics step aims - the reference a decision is re-expressed against between a tracker's form
    /// and a pose command's (`trackerOffsetsOfCommands`, `poseCommandsOfTrackerAim`), as robotgpu's
    /// `referenceCoordinatesAhead` reads a world's.
    fn referencePoseAhead(
        m: *const rbt.Model,
        clip: *const dance.Clip,
        aim: ReferenceAim,
        steps: u32,
        drive: *DriveScratch,
    ) void {
        const head: rbt.ReferencePlayhead = aim.head;
        aimedPose(m, clip, head, steps, drive.reference_pose);
        if (!aim.blend.isBlending()) {
            return;
        }
        const progress: rbt.BlendProgress = aim.blend.progressAt(head.steps + steps, m.opt.timestep);
        const weight: f32 = progress.weightIn(0);
        if (weight >= 1) {
            return;
        }
        @memcpy(drive.arriving_pose, drive.reference_pose);
        aimedPose(m, aim.leaving_clip.?, aim.blend.leaving, steps, drive.reference_pose);
        rbt.interpolatePose(m, drive.reference_pose, drive.arriving_pose, weight, drive.reference_pose);
    }

    /// A TRACKER's TARGETS, into `drive.targets`: the offsets `applied` (a number per actuated dof) displacing
    /// `reference_pose` (`applyAction`), each boxed ball's target then held in its box (`rbt.clampBalls`) and each
    /// limited hinge's in its limits (`clampHinges`) - the servo never aims where no capture went.
    fn trackerTargets(
        self: *const Fleet,
        reference_pose: []const f32,
        applied: []const f32,
        drive: *DriveScratch,
    ) void {
        const scale: f32 = self.options.action_scale;
        applyAction(self.m, reference_pose, applied, scale, drive.scratch, drive.targets);
        rbt.clampBalls(self.m, self.rotation_boxes, drive.targets);
        clampHinges(self.m, drive.targets);
    }

    /// THE SERVO's TARGETS IN THE FLEET's COMMAND FORM (`CommandForm`), into `drive.targets`: a pose command's placed
    /// in each joint's range (`rbt.poseCommandTargets`, the free root's the reference's), a tracker's offsets on the
    /// reference (`trackerTargets`). `driveOnce` makes the same choice; this one is for a recorded step's numbers
    /// (`stepStartRemade`), and the record's replay, to the bit, holds the two together.
    fn commandTargets(
        self: *const Fleet,
        reference_pose: []const f32,
        applied_joints: []const f32,
        drive: *DriveScratch,
    ) void {
        if (self.options.command.byPose()) {
            const scale: f32 = self.options.action_scale;
            rbt.poseCommandTargets(self.m, self.rotation_boxes, scale, applied_joints, reference_pose, drive.targets);
        } else {
            self.trackerTargets(reference_pose, applied_joints, drive);
        }
    }

    /// THE SHARE THE JOINTS' NUMBERS ARE FILTERED AT, `steps_taken` of a decision's physics steps behind them: a pose
    /// command's along its decision's ramp (`rbt.poseRampShare`), a tracker's offsets at `Options.action_filter`.
    /// `driveOnce`'s `joints_share`, for the filter's backward (`decisionBackward`).
    fn jointsShareAt(self: *const Fleet, steps_taken: u32) f32 {
        const decision_steps: u32 = self.options.decide_every;
        const share: f32 = if (self.options.command.byPose())
            rbt.poseRampShare(steps_taken, decision_steps)
        else
            self.options.action_filter;
        return share;
    }

    /// THE ACTION A DECISION's PHYSICS STEPS ARE DRIVEN TOWARD, from the action given (`given`, a character's row):
    /// the given itself - unless the fleet commands from the body's own pose (`CommandForm.own_pose`): then its joints'
    /// numbers are added to the pose command of the pose `d` stands in at the decision's start (`rbt.poseCommandsOf`),
    /// into `out_asked`, the limbs' stiffnesses copied, and the decision's ramp aims there - a command of zero at the
    /// pose the body is in. Returns the row the decision's steps read, `given` or `out_asked`. Every path that takes a
    /// decision asks once, before its first physics step - `step`, `decideRecorded`, `CharacterApart.decide` - and
    /// `decisionBackward` reverses it.
    pub fn askedAction(
        self: *const Fleet,
        d: *const rbt.Data,
        given: []const f32,
        out_asked: []f32,
    ) []const f32 {
        const width: usize = self.action_width;
        const rows_fit: bool = given.len == width and out_asked.len == width;
        assertf(rows_fit, @src(), "askedAction: given {d} and asked {d} for an action of {d}", .{
            given.len,
            out_asked.len,
            width,
        });
        const commands_from_own_pose: bool = self.options.command == .own_pose;
        if (!commands_from_own_pose) {
            return given;
        }
        const joint_numbers: usize = actionSize(self.m);
        const asked_joints: []f32 = out_asked[0..joint_numbers];
        const reach: f32 = self.options.action_scale;
        rbt.poseCommandsOf(self.m, self.rotation_boxes, reach, d.joint_positions, asked_joints);
        for (asked_joints, given[0..joint_numbers]) |*asked_number, move| {
            asked_number.* += move;
        }
        @memcpy(out_asked[joint_numbers..], given[joint_numbers..]);
        return out_asked;
    }

    /// EVERY CHARACTER's ACTION ASKED for the decision about to be stepped (`askedAction`, character by character, into
    /// `asked_actions`): `actions` themselves, `envs * action_width` numbers, unless the fleet commands from the body's
    /// own pose.
    fn askedActions(self: *Fleet, actions: []const f32) []const f32 {
        const commands_from_own_pose: bool = self.options.command == .own_pose;
        if (!commands_from_own_pose) {
            return actions;
        }
        const width: usize = self.action_width;
        for (0..self.options.envs) |env| {
            const given: []const f32 = actions[env * width ..][0..width];
            const asked: []f32 = self.asked_actions[env * width ..][0..width];
            _ = self.askedAction(&self.data[env], given, asked);
        }
        return self.asked_actions;
    }

    /// THE ACTION GIVEN AT CHARACTER `env`'s DECISION BEFORE (`previous_actions`' row): the action rate's other half,
    /// and - from an episode's start to its first decision - what that decision's choice is blended into
    /// (`rbt.givenAtDecision`): zero for a tracker, the start pose's command for a fleet commanded by pose from its
    /// ranges' middle, zero again - a move of nothing - for one commanded from the body's own pose (`startEpisodeAt`).
    pub fn actionBefore(self: *const Fleet, env: usize) []const f32 {
        const width: usize = self.action_width;
        return self.previous_actions[env * width ..][0..width];
    }

    /// Drive one character one frame: the action filtered into `applied` (the character's filter state,
    /// `Options.action_filter`), turned into servo targets on the reference, the servo run, the step taken, and the
    /// data left forward-current.
    ///
    /// Shared so that a planner imagining a step and the fleet taking one cannot drift apart: an
    /// imagined step that is not the step actually taken is a plan for a different robot.
    pub fn driveOnce(
        self: *const Fleet,
        d: *rbt.Data,
        world: *zimrphysics.World,
        bridge: *robot_physics.Bridge,
        place: robot_ground.Place,
        clip: *const dance.Clip,
        aim: ReferenceAim,
        action: []const f32,
        applied: []f32,
        decision_steps_taken: u32,
        effort: *rbt.EffortSums,
        drive: *DriveScratch,
        pull: ?rbt.Pull,
        task_help: Help,
    ) !void {
        // The servo aims where the reference is GOING: during the step from frame i to i+1 it drives
        // toward pose i+1, as SuperTrack's PD targets do (exp(a/2 o) x k_{i+1}). Aiming at pose i left
        // every step a frame (17 ms) behind the motion it was meant to follow - and the tracking error
        // measured after the step is against pose i+1, so aim and score now agree. At the playhead's
        // speed, the pose a physics step ahead of it, between the two frames around that time
        // (`rbt.interpolatePose`); clamped at the end. Through a blend, each motion's pose a step ahead, and the two
        // joint by joint at the blend's weight a step ahead (`referencePoseAhead`).
        const head: rbt.ReferencePlayhead = aim.head;
        const last_frame: u32 = @intCast(clip.frame_count - 1);
        referencePoseAhead(self.m, clip, aim, 1, drive);
        // The action filtered in its two parts, each at its own share (`actionWidth`): the joints' numbers - a
        // tracker's offsets at `action_filter`; a pose command along its decision's ramp, the share of the way left
        // that this step takes, `decision_steps_taken` of the decision's physics steps behind it
        // (`rbt.poseRampShare`) - and each limb's stiffness (into its spring) at `stiffness_filter`.
        const joint_numbers: usize = actionSize(self.m);
        const asked_joints: []const f32 = action[0..joint_numbers];
        const asked_stiffnesses: []const f32 = action[joint_numbers..];
        const filtered_joints: []f32 = applied[0..joint_numbers];
        const filtered_stiffnesses: []f32 = applied[joint_numbers..];
        const commands_pose: bool = self.options.command.byPose();
        const decision_steps: u32 = self.options.decide_every;
        const joints_share: f32 = if (commands_pose)
            rbt.poseRampShare(decision_steps_taken, decision_steps)
        else
            self.options.action_filter;
        filterAction(joints_share, asked_joints, filtered_joints);
        filterAction(self.options.stiffness_filter, asked_stiffnesses, filtered_stiffnesses);
        const applied_joints: []const f32 = filtered_joints;
        const reference_pose: []const f32 = drive.reference_pose;
        const scale: f32 = self.options.action_scale;
        if (commands_pose) {
            // Each joint's command placed in its range, nothing under it - a box's or a limit's held at its ends, so
            // no clamp follows. The free root's target is the reference's, which no servo drives.
            rbt.poseCommandTargets(self.m, self.rotation_boxes, scale, applied_joints, reference_pose, drive.targets);
        } else {
            self.trackerTargets(reference_pose, applied_joints, drive);
        }
        var help: Help = task_help;
        if (help.leash) |*leash| {
            // What it is tied to has gone on since the decision began.
            const seconds_on: f32 = _f32(decision_steps_taken) * self.m.opt.timestep;
            leash.place += leash.velocity * splat(seconds_on);
        }
        if (help.joints_share > 0) {
            rbt.interpolatePose(self.m, drive.targets, reference_pose, help.joints_share, drive.targets);
        }
        const gains: Gains = self.options.task.gains;
        // With feedforward, the velocity of the step the servo aims along: `frame` -> `frame + 1`. At the clip's end
        // the aim is clamped to the last pose - held still - and `referenceVelocity` is zero there, as it must be.
        // (It once asked for `at - 1`: at the end that was the last MOVING step's velocity, telling a joint that
        // should come to rest to keep going - and a one-frame clip underflowed.)
        // Joints held to the reference's pose by a share are not braked by that share either.
        const fed_forward: f32 = if (gains.velocity_feedforward) 1 else help.joints_share;
        var hips_speed: [6]f32 = @splat(0);
        if (fed_forward > 0 or help.most_share > 0) {
            const frame: u32 = head.clipTime(last_frame).frame;
            referenceVelocity(self.m, clip, frame, drive.target_velocity);
            if (help.most_share > 0) {
                @memcpy(&hips_speed, drive.target_velocity[0..6]);
            }
            for (drive.target_velocity) |*velocity| {
                velocity.* *= fed_forward;
            }
        }
        const moving: ?[]const f32 = if (fed_forward > 0) drive.target_velocity else null;
        try self.applyServo(d, world, bridge, place, clip.frame_time, applied, moving, drive);
        // The helping force, where the task has one: toward the reference's hips a step ahead, at their speed. The
        // servo has just left the way to them in its scratch.
        drive.helped_share = 0;
        drive.given = .{};
        if (help.most_share > 0) {
            const apart: []const f32 = drive.scratch;
            const own: []const f32 = d.joint_positions;
            const hips: Vec = vec(own[0] + apart[0], own[1] + apart[1], own[2] + apart[2]);
            const level: f32 = if (self.options.task.ground) |field| on_the_land: {
                const land: robot_ground.Ground = .{ .field = field, .place = place };
                break :on_the_land land.levelAt(hips);
            } else 0;
            const forces: []f32 = d.applied_joint_forces;
            const weight: f32 = self.character_weight;
            const height: f32 = hips[2] - level;
            const given: *Help.Given = &drive.given;
            drive.helped_share = help.give(self.m, d, apart, &hips_speed, height, weight, drive.dense, forces, given);
        }
        // And his leader's own: what pushed it into the frame that this step goes toward.
        drive.pushed = clip.helpAt(head.clipTime(last_frame).frame + 1) * splat(help.leaders_share);
        drive.helped_share += length3(drive.pushed);
        Help.giveLeaders(self.m, d, drive.pushed, drive.dense, d.applied_joint_forces);
        // A hand pulling the character, when someone holds one (`pulls`): its force at this state, on the servo's.
        if (pull) |held| {
            _ = rbt.addPullForce(self.m, d, held, drive.pull_jacobian, d.applied_joint_forces);
        }
        // The servo's effort this physics step, dof after dof (`rbt.addDofEffort`): its torques, at the velocities they
        // act through.
        for (rbt.rootDofCount(self.m)..self.m.dof_count) |dof| {
            const timestep: f32 = self.m.opt.timestep;
            const velocity: f32 = d.joint_velocities[dof];
            const weight: f32 = self.character_weight;
            rbt.addDofEffort(effort, drive.torque[dof], velocity, timestep, weight);
        }
        // `step` runs a complete `forward` of its own before it integrates, so a full one here
        // would compute the factorisation, the constraints and the dynamics solve only for the
        // next step's `step` to compute them again. What is READ between now and then is less:
        // body poses and velocities (the fleet's state, the bridge's sync) and the mass matrix
        // (the servo's torques). Exactly those four stages, in `forward`'s own order - which
        // leaves the watermark at `velocity`, and the guard above asks for no more than that.
        @memcpy(drive.speeds_before, d.joint_velocities);
        rbt.step(self.m, d);
        // And what the step cost his body, which only its end tells: the servo's torques less what turned the
        // flywheels. Beside it, how hard he was pulled.
        const pulled: f32 = drive.given.pulled;
        drive.body_effort = .{ .pull_squares = rbt.easedSquare(pulled * pulled, help.pull_bound).cost };
        for (rbt.rootDofCount(self.m)..self.m.dof_count) |dof| {
            const axis: rbt.AxisStep = self.axisStep(dof, drive.torque, drive.speeds_before, d.joint_velocities);
            drive.body_effort = drive.body_effort.plus(axis.effort());
        }
        rbt.kinematics(self.m, d);
        rbt.comPos(self.m, d);
        rbt.crb(self.m, d);
        rbt.comVel(self.m, d);
    }

    /// Dof `dof` over one physics step, by the servo's torques and every dof's speed where it began and where it ended.
    fn axisStep(
        self: *const Fleet,
        dof: usize,
        torques: []const f32,
        speeds_before: []const f32,
        speeds_after: []const f32,
    ) rbt.AxisStep {
        const axis: rbt.AxisStep = .{
            .torque = torques[dof],
            .armature = self.m.dof_armature[dof],
            .speed_before = speeds_before[dof],
            .speed_after = speeds_after[dof],
            .timestep = self.m.opt.timestep,
        };
        return axis;
    }

    /// THE LIMBS' STIFFNESS AN APPLIED ACTION CARRIES (`rbt.LimbStiffness`), after its joints' offsets - none where the
    /// fleet's action carries no stiffness (`Options.limb_stiffness`).
    fn limbsOf(self: *const Fleet, applied: []const f32) ?rbt.LimbStiffness {
        if (!self.options.limb_stiffness) {
            return null;
        }
        const joint_numbers: usize = actionSize(self.m);
        const limbs: rbt.LimbStiffness = .{ .limb_of_dof = self.m.dof_limb, .stiffness = applied[joint_numbers..] };
        return limbs;
    }

    /// WHAT A CHARACTER's LAST DECISION COST ITS BODY (`spentBy`): `work` for each kilogram of it, in joules, what its
    /// joints gave and what they braked alike; and the means over its axes and the decision's physics steps of their
    /// torques' squares, in (N m)^2, and of their accelerations', in (rad/s^2)^2.
    pub const Spent = struct {
        work: f32,
        torque_square: f32,
        acceleration_square: f32,
    };

    /// `Spent` for character `env`, out of its three sums (`rbt.BodyEffort`).
    pub fn spentBy(self: *const Fleet, env: usize) Spent {
        const sums: rbt.BodyEffort = self.body_efforts[env];
        const axes: f32 = _f32(self.m.dof_count - rbt.rootDofCount(self.m));
        const summed: f32 = axes * _f32(self.options.decide_every);
        const spent: Spent = .{
            .work = sums.work / rbt.characterMass(self.m),
            .torque_square = sums.torque_squares / summed,
            .acceleration_square = sums.acceleration_squares / summed,
        };
        return spent;
    }

    /// How fast the spring of character `env`'s limb `limb` is now, in Hz, by the action that its servo is driven with;
    /// null where the action says nothing of it (`Options.limb_stiffness`).
    pub fn limbFrequency(self: *const Fleet, env: usize, limb: usize) ?f32 {
        const applied: []const f32 = self.applied_actions[env * self.action_width ..][0..self.action_width];
        const limbs: rbt.LimbStiffness = self.limbsOf(applied) orelse return null;
        return rbt.limbSpringFrequency(self.options.task.gains.law(), limbs.stiffness[limb]);
    }

    /// THE SERVO's TORQUES FOR ONE PHYSICS STEP, APPLIED (`d.applied_joint_forces`): the body made current where
    /// something left it stale, the contacts made from its pose - the floor's, or the collision world's - its bias
    /// forces, and the servo toward `drive.targets` at the limbs' stiffness the applied action `applied` carries
    /// (`limbsOf`), the reference's velocity `moving` fed forward where the gains ask. The middle of `driveOnce`, and
    /// what `decisionBackward` makes again from a step's record: one definition, so the two cannot differ.
    fn applyServo(
        self: *const Fleet,
        d: *rbt.Data,
        world: *zimrphysics.World,
        bridge: *robot_physics.Bridge,
        place: robot_ground.Place,
        frame_time: f32,
        applied: []const f32,
        moving: ?[]const f32,
        drive: *DriveScratch,
    ) !void {
        // Only when something made the data stale - a restart, a shove, a reset. Every step ENDS
        // with the stages the next one reads, and nothing writes to the data between that and
        // here, so recomputing them would produce the same numbers from the same inputs:
        // measured, that was 28% of a step (127 of 452 us) spent reproducing what was already
        // there. The stage watermark is what makes skipping it safe rather than hopeful.
        if (!d.stage.atLeast(.velocity)) {
            rbt.forward(self.m, d);
        }
        // Collide first, so the step that follows knows about the ground it is standing on.
        switch (self.options.task.contacts) {
            .robot_floor => {
                d.clearContacts();
                const friction: f32 = self.options.task.floor_friction;
                if (self.options.task.ground) |field| {
                    const land: robot_ground.Ground = .{ .field = field, .place = place };
                    try robot_ground.pushGroundContacts(self.m, d, land, friction, 0);
                } else {
                    const ground: rbt.Floor = .{ .friction = friction };
                    try rbt.pushFloorContacts(self.m, d, ground);
                }
            },
            .physics_engine => {
                try bridge.sync(world, self.m, d);
                try zimrphysics.step(world, frame_time);
                bridge.harvest(d);
            },
        }
        rbt.biasForce(self.m, d);
        pdTorquesToward(
            self.m,
            d,
            drive.targets,
            moving,
            self.options.task.gains,
            self.limbsOf(applied),
            frame_time,
            drive.accel,
            drive.scratch,
            drive.dense,
            drive.full,
            drive.torque,
        );
        @memcpy(d.applied_joint_forces, drive.torque);
    }

    /// ONE CHARACTER's DECISION, RECORDED FOR ITS BACKWARD (`decisionBackward`): the policy's choice `chosen` blended
    /// into the action given at the decision before, `given_before`, at the decision's shares (`rbt.givenAtDecision`,
    /// as robotgpu's `filter_decision` blends it), then the decision's physics steps (`Options.decide_every`), each the
    /// fleet's own `driveOnce`, the reference advanced a frame after each as `step` advances it - what each step
    /// started from and aimed at written into `record`. Character `env` moves, its physics-rate filter's state with
    /// it; nothing else of the fleet's does - no reward, no episode's end, no push: a decision's physics alone. Uses
    /// the first task's drive scratch: never while the physics steps.
    pub fn decideRecorded(
        self: *Fleet,
        env: usize,
        chosen: []const f32,
        given_before: []const f32,
        shares: DecisionShares,
        record: *DecisionRecord,
    ) !void {
        const width: usize = self.action_width;
        const sizes_match: bool = chosen.len == width and given_before.len == width and record.chosen.len == width and
            record.steps.len == self.options.decide_every;
        assertf(sizes_match, @src(), "a choice of {d} and a record of {d} for an action of {d}; {d} steps for {d}", .{
            chosen.len,
            record.chosen.len,
            width,
            record.steps.len,
            self.options.decide_every,
        });
        @memcpy(record.chosen, chosen);
        @memcpy(record.given_before, given_before);
        const joint_numbers: usize = actionSize(self.m);
        for (record.given, chosen, given_before, 0..) |*given, choice, before, number| {
            given.* = rbt.givenAtDecision(choice, before, shares.of(number, joint_numbers));
        }
        const d: *rbt.Data = &self.data[env];
        const drive: *DriveScratch = &self.drive_scratches[0];
        const applied: []f32 = self.applied_actions[env * width ..][0..width];
        const clip: *const dance.Clip = self.clips[self.clip_of[env]];
        record.frame_time = clip.frame_time;
        // The steps driven toward the action given - or, commanded from the body's own pose, toward the given added to
        // the pose the character stands in now (`askedAction`).
        const asked: []const f32 = self.askedAction(d, record.given, self.asked_actions[env * width ..][0..width]);
        for (record.steps, 0..) |*step_record, physics_step| {
            step_record.keepStart(d, applied);
            const steps_taken: u32 = @intCast(physics_step);
            try self.driveOnce(
                d,
                &self.worlds[env],
                &self.bridges[env],
                self.ground_places[env],
                clip,
                self.aimOf(env),
                asked,
                applied,
                steps_taken,
                &self.effort_sums[env],
                drive,
                self.pulls[env],
                self.options.task.help.of(env),
            );
            self.body_efforts[env] = self.body_efforts[env].plus(drive.body_effort);
            step_record.keepTaken(d, applied, drive);
            self.advanceReferenceFrame(env);
        }
    }

    /// A RECORDED PHYSICS STEP's START, MADE AGAIN (`decisionBackward`): character `env` put back where the step
    /// began - its state and Newton's warm start - its targets made from the step's reference and applied action
    /// (`commandTargets`), the servo's torques applied (`applyServo`), the dynamics made current (`rbt.forward`): the
    /// data as the step's own `rbt.step` held it before integrating, to the bit - `driveOnce`'s own pieces on the
    /// record's numbers, in task `task`'s drive scratch (`DecisionAdjointScratch.task`): never while the physics steps.
    pub fn stepStartRemade(
        self: *Fleet,
        env: usize,
        frame_time: f32,
        step_record: DecisionRecord.StepRecord,
        task: usize,
    ) !void {
        const d: *rbt.Data = &self.data[env];
        const drive: *DriveScratch = &self.drive_scratches[task];
        @memcpy(d.joint_positions, step_record.positions);
        @memcpy(d.joint_velocities, step_record.velocities);
        @memcpy(d.warmstart_accelerations, step_record.warm_accelerations);
        d.stage = .stale;
        const joint_numbers: usize = actionSize(self.m);
        self.commandTargets(step_record.reference_pose, step_record.applied[0..joint_numbers], drive);
        const held_share: f32 = self.options.task.help.of(env).joints_share;
        if (held_share > 0) {
            rbt.interpolatePose(self.m, drive.targets, step_record.reference_pose, held_share, drive.targets);
        }
        try self.applyServo(
            d,
            &self.worlds[env],
            &self.bridges[env],
            self.ground_places[env],
            frame_time,
            step_record.applied,
            self.fedForward(env, step_record),
            drive,
        );
        Help.giveAgain(self.m, d, step_record.given, drive.dense, d.applied_joint_forces);
        Help.giveLeaders(self.m, d, step_record.pushed, drive.dense, d.applied_joint_forces);
        rbt.forward(self.m, d);
    }

    /// The velocities that the servo damped toward in a recorded step; null, where it damped toward none.
    fn fedForward(
        self: *const Fleet,
        env: usize,
        step_record: DecisionRecord.StepRecord,
    ) ?[]const f32 {
        const feeds_forward: bool = self.options.task.gains.velocity_feedforward or
            self.options.task.help.of(env).joints_share > 0;
        return if (feeds_forward) step_record.target_velocity else null;
    }

    /// A TRACKER's TARGETS BACKWARDS (`trackerTargets`): given the cotangent of each target along its tangent
    /// (`target_bar`, a number per dof), that of the offsets `applied_joints` displaced the reference by, into
    /// `out_offsets` (`actionSize`, overwritten) - a joint at a time by robot.zig's arithmetic
    /// (`rbt.trackerTargetBackwardOf`): its target made again before its hold, the hold reversed (a hinge or a slide
    /// held at its limit stops its cotangent; a ball held in its box passes it back through the box), then the
    /// offsets' own map. The root, which no offset reaches, is skipped. robotgpu's `targets_backward` takes each joint
    /// the same way.
    fn trackerTargetsBackward(
        self: *const Fleet,
        reference_pose: []const f32,
        applied_joints: []const f32,
        target_bar: []const f32,
        out_offsets: []f32,
    ) void {
        const m: *const rbt.Model = self.m;
        const scale: f32 = self.options.action_scale;
        const root: usize = rbt.rootDofCount(m);
        for (0..m.joint_count) |joint| {
            const first_dof: u32 = m.joint_first_dof[joint];
            const is_root: bool = first_dof < root;
            if (is_root) {
                continue;
            }
            const joint_type: rbt.JointType = m.joint_type[joint];
            const first_number: usize = first_dof - root;
            const joint_dofs: u32 = joint_type.dofCount();
            var applied: rbt.JointVelocity = .{};
            var joint_target_bar: rbt.JointVelocity = .{};
            for (0..joint_dofs) |lane| {
                applied.numbers[lane] = applied_joints[first_number + lane];
                joint_target_bar.numbers[lane] = target_bar[first_dof + lane];
            }
            const reference: rbt.JointCoordinates = rbt.readJointCoordinates(m, joint, reference_pose);
            const hold: rbt.TargetHold = switch (joint_type) {
                .hinge, .slide => if (m.joint_range[joint]) |range| .ofRange(range) else .{},
                .ball => if (self.rotation_boxes[joint]) |box| .ofBox(box) else .{},
                .free => .{},
            };
            const offsets: rbt.JointVelocity =
                rbt.trackerTargetBackwardOf(joint_type, reference, applied, scale, hold, joint_target_bar);
            for (0..joint_dofs) |lane| {
                out_offsets[first_number + lane] = offsets.numbers[lane];
            }
        }
    }

    /// THE SERVO's TARGETS BACKWARDS, IN THE FLEET's COMMAND FORM (`commandTargets`): given the targets' cotangent
    /// along their tangents (`target_bar`), that of the joints' applied numbers `applied_joints`, into `out_offsets`
    /// (`actionSize`, overwritten). A pose command's goes back through its joints' ranges, and a number held at -1
    /// or 1 passes nothing (`rbt.poseCommandTargetsBackward`). A tracker's offsets go back through their holds and
    /// their map (`trackerTargetsBackward`).
    fn commandTargetsBackward(
        self: *const Fleet,
        reference_pose: []const f32,
        applied_joints: []const f32,
        target_bar: []const f32,
        out_offsets: []f32,
    ) void {
        if (self.options.command.byPose()) {
            const scale: f32 = self.options.action_scale;
            rbt.poseCommandTargetsBackward(
                self.m,
                self.rotation_boxes,
                scale,
                applied_joints,
                target_bar,
                out_offsets,
            );
        } else {
            self.trackerTargetsBackward(reference_pose, applied_joints, target_bar, out_offsets);
        }
    }

    /// ONE CHARACTER's DECISION BACKWARDS, from its record (`decideRecorded`): given the cotangents at the decision's
    /// end (`at_end`), those at its start, into `out` (each overwritten). Each physics step in reverse, its start made
    /// again (`stepStartRemade`):
    ///
    ///     the step       `rbt.stepBackward`: the state's cotangent before it, and the applied torques'
    ///     the effort     `rbt.AxisStep.effortBackward`: what the step cost his body, at `at_end.effort`, by the speeds
    ///                    it ended with - these before the step - and by its torques and the speeds it began with
    ///     the servo      `rbt.servoTorquesBackward`: its own reach to the state, the targets' and the stiffnesses'
    ///     the targets    the holds reversed, then the offsets (`trackerTargetsBackward`); a pose command's through
    ///                    its joints' ranges (`commandTargetsBackward`)
    ///     the filter     applied = s given + (1 - s) applied before, at the fleet's physics-rate shares
    ///                    (`Options.action_filter`, `stiffness_filter`; a pose command's along its ramp,
    ///                    `jointsShareAt`): the given action's cotangent gains s of the applied's, the applied before
    ///                    keeps 1 - s of it
    ///
    /// then the decision's blend, given = f chosen + (1 - f) given before at `shares`: the choice's cotangent f of the
    /// given's, the given before's 1 - f. A force that takes him along goes back too (`Help.giveBackward`), and so does
    /// its hold on his joints (`rbt.interpolatePoseBackward`). Refused, for want of a backward: the collision world's
    /// contacts, a root's assist, a leash, a pull. Character `env` is left at the decision's start, forward-current.
    /// Works in the fleet's drive scratch `scratch.task` names, and touches no character but `env`: several characters
    /// may be walked back at once, each task in its own scratches.
    pub fn decisionBackward(
        self: *Fleet,
        env: usize,
        record: *const DecisionRecord,
        shares: DecisionShares,
        at_end: DecisionEndCotangents,
        scratch: *DecisionAdjointScratch,
        out: DecisionStartCotangents,
    ) !void {
        const m: *const rbt.Model = self.m;
        const gains: Gains = self.options.task.gains;
        const help: Help = self.options.task.help.of(env);
        const is_held: bool = gains.assist > 0 or help.leash != null or help.joints_share >= 1;
        const is_differentiable: bool = self.options.task.contacts == .robot_floor and !is_held and
            self.pulls[env] == null;
        assertf(is_differentiable, @src(), "a decision backwards: on the robot's floor, no root assist ({d}), no " ++
            "leash to his leader, joints not all his leader's ({d}), no pull", .{ gains.assist, help.joints_share });
        const joint_numbers: usize = actionSize(m);
        @memcpy(scratch.after_positions, at_end.positions);
        @memcpy(scratch.after_velocities, at_end.velocities);
        @memcpy(scratch.applied, at_end.applied);
        @memcpy(scratch.given, at_end.given);
        const d: *rbt.Data = &self.data[env];
        const drive: *DriveScratch = &self.drive_scratches[scratch.task];
        var physics_step: usize = record.steps.len;
        while (physics_step > 0) {
            physics_step -= 1;
            const step_record: DecisionRecord.StepRecord = record.steps[physics_step];
            try self.stepStartRemade(env, record.frame_time, step_record, scratch.task);
            // What the step cost his body, by the speeds it ended with. The servo's torques are what the start made
            // again has left in its scratch.
            const speeds_before: []const f32 = step_record.velocities;
            const speeds_after: []const f32 = step_record.velocities_after;
            for (rbt.rootDofCount(m)..m.dof_count) |dof| {
                const axis: rbt.AxisStep = self.axisStep(dof, drive.torque, speeds_before, speeds_after);
                scratch.after_velocities[dof] += axis.effortBackward(at_end.effort).speed_after;
            }
            // The step: the state before it, and the torques the servo applied.
            rbt.stepBackward(
                m,
                d,
                scratch.after_positions,
                scratch.after_velocities,
                &scratch.step,
                scratch.before_positions,
                scratch.before_velocities,
                scratch.torques,
            );
            Help.leadersBackward(m, d, step_record.pushed, scratch.torques, &scratch.step, scratch.before_positions);
            help.giveBackward(
                m,
                d,
                step_record.given,
                at_end.effort.pull_squares,
                scratch.torques,
                drive.dense,
                &scratch.step,
                scratch.before_positions,
                scratch.before_velocities,
            );
            // And what it cost his body, by its torques and by the speeds it began with.
            for (rbt.rootDofCount(m)..m.dof_count) |dof| {
                const axis: rbt.AxisStep = self.axisStep(dof, drive.torque, speeds_before, speeds_after);
                const worth: rbt.AxisStep.Cotangents = axis.effortBackward(at_end.effort);
                scratch.torques[dof] += worth.torque;
                scratch.before_velocities[dof] += worth.speed_before;
            }
            // The servo: its own reach to the state, the targets' and the limbs' stiffnesses'.
            rbt.servoTorquesBackward(
                m,
                d,
                drive.targets,
                self.fedForward(env, step_record),
                gains.law(),
                self.limbsOf(step_record.applied),
                record.frame_time,
                scratch.torques,
                &scratch.servo,
                .{
                    .positions = scratch.servo_positions,
                    .velocities = scratch.servo_velocities,
                    .target = scratch.targets,
                    .target_velocity = scratch.target_velocities,
                    .stiffness = scratch.stiffness,
                },
            );
            for (scratch.before_positions, scratch.servo_positions) |*position_bar, position_reach| {
                position_bar.* += position_reach;
            }
            for (scratch.before_velocities, scratch.servo_velocities) |*velocity_bar, velocity_reach| {
                velocity_bar.* += velocity_reach;
            }
            if (help.joints_share > 0) {
                const reference_pose: []const f32 = step_record.reference_pose;
                rbt.interpolatePoseBackward(m, drive.targets, reference_pose, help.joints_share, scratch.targets);
            }
            // The targets, back to the applied joints' numbers; the stiffnesses' straight to the applied action's.
            self.commandTargetsBackward(
                step_record.reference_pose,
                step_record.applied[0..joint_numbers],
                scratch.targets,
                scratch.offsets,
            );
            for (scratch.applied[0..joint_numbers], scratch.offsets) |*bar, reach| {
                bar.* += reach;
            }
            if (self.options.limb_stiffness) {
                for (scratch.applied[joint_numbers..], scratch.stiffness) |*bar, reach| {
                    bar.* += reach;
                }
            }
            // The physics-rate filter: what reaches the applied action splits between the given and the applied before.
            const joints_share: f32 = self.jointsShareAt(@intCast(physics_step));
            for (scratch.applied, scratch.given, 0..) |*applied_bar, *given_bar, number| {
                const is_offset: bool = number < joint_numbers;
                const share: f32 = if (is_offset) joints_share else self.options.stiffness_filter;
                given_bar.* += share * applied_bar.*;
                applied_bar.* *= 1.0 - share;
            }
            @memcpy(scratch.after_positions, scratch.before_positions);
            @memcpy(scratch.after_velocities, scratch.before_velocities);
        }
        @memcpy(out.positions, scratch.after_positions);
        @memcpy(out.velocities, scratch.after_velocities);
        // Commanded from the body's own pose, the steps were driven toward the given's numbers added to the start
        // pose's command (`askedAction`): what reached them through the steps reached that command too, and through it
        // the start pose (`rbt.poseCommandsOfBackward`) - the given's cotangent less the decision end's share, which
        // reached the given alone. The targets' scratch is free again, and takes it.
        if (self.options.command == .own_pose) {
            const start_pose: []const f32 = record.steps[0].positions;
            const asked_bar: []f32 = scratch.offsets[0..joint_numbers];
            const given_bar: []const f32 = scratch.given[0..joint_numbers];
            for (asked_bar, given_bar, at_end.given[0..joint_numbers]) |*through_steps, total, from_end| {
                through_steps.* = total - from_end;
            }
            const reach: f32 = self.options.action_scale;
            rbt.poseCommandsOfBackward(m, self.rotation_boxes, reach, start_pose, asked_bar, out.positions);
        }
        @memcpy(out.applied_before, scratch.applied);
        for (out.chosen, out.given_before, scratch.given, 0..) |*chosen_bar, *before_bar, given_bar, number| {
            const share: f32 = shares.of(number, joint_numbers);
            chosen_bar.* = share * given_bar;
            before_bar.* = (1.0 - share) * given_bar;
        }
    }

    /// THE TRACKING's TOTAL AND ITS GRADIENT, THE STATE AND THE REFERENCE IN HAND (`trackingGradient`'s second half):
    /// `scratch.sim` holds character `d`'s state (`stateOf`), the fleet's reference stands where its playhead does
    /// (`referenceAt`). The bodies' cotangents (`rbt.superMimicTrackingBackward`) read back through the tree
    /// (`rbt.bodyStatesBackward`) into `out_positions` and `out_velocities`, nv each, overwritten. With
    /// `counts_joint_limit` the total also holds the reward's joint-limit penalty, its slope in the same bodies'
    /// cotangents (`StepRecording.counts_joint_limit`).
    fn trackingGradientOfState(
        self: *const Fleet,
        d: *const rbt.Data,
        scratch: *TrackingAdjointScratch,
        counts_joint_limit: bool,
        out_positions: []f32,
        out_velocities: []f32,
    ) f32 {
        const scales: SuperMimicScales = self.options.task.super_mimic;
        const tracking: SuperMimicTracking = superMimicTracking(scratch.sim, self.reference.state, self.root, scales);
        const sim: rbt.BodySlices = bodiesOf(scratch.sim);
        const reference: rbt.BodySlices = bodiesOf(self.reference.state);
        scratch.bodies.clear();
        const total_gradient: f32 = 1.0;
        rbt.superMimicTrackingBackward(
            rbt.BodySlices,
            rbt.BodyStateCotangents,
            sim,
            reference,
            self.root,
            scales,
            total_gradient,
            scratch.bodies,
        );
        var total: f32 = tracking.total;
        // THE REWARD's JOINT-LIMIT PENALTY (robotgpu_plan.md v8, D16): read from the bodies - for Geno, whose jointed
        // bodies each hang by one boxed ball, the reward's own excess (`rbt.superMimicBodiesLimitExcess`) - at its
        // weight, its slope turning each boxed body against its parent.
        if (counts_joint_limit) {
            const limits: rbt.ModelBallLimits = .{ .m = self.m, .boxes = self.rotation_boxes };
            const excess: f32 = rbt.superMimicBodiesLimitExcess(rbt.BodySlices, rbt.ModelBallLimits, sim, limits);
            total += scales.joint_limit_weight * excess;
            rbt.superMimicBodiesLimitBackward(
                rbt.BodySlices,
                rbt.ModelBallLimits,
                rbt.BodyStateCotangents,
                sim,
                limits,
                scales.joint_limit_weight,
                scratch.bodies,
            );
        }
        rbt.bodyStatesBackward(self.m, d, scratch.bodies, &scratch.tree, out_positions, out_velocities);
        return total;
    }

    /// SUPERMIMIC's SOFT TERMINATION AND ITS GRADIENT, THE STATE AND THE REFERENCE IN HAND, as
    /// `trackingGradientOfState` takes them: how far the character has fallen, 0 to 1
    /// (`rbt.superMimicSoftTermination`, the fall's limits in this fleet's metres), returned, and its gradient in the
    /// character's positions, along their tangents, and in its velocities - the root's cotangents
    /// (`rbt.superMimicSoftTerminationBackward`) read back through the tree - into `out_positions` and
    /// `out_velocities`, nv each, overwritten.
    fn softTerminationGradientOfState(
        self: *const Fleet,
        d: *const rbt.Data,
        scratch: *TrackingAdjointScratch,
        out_positions: []f32,
        out_velocities: []f32,
    ) f32 {
        const scales: SuperMimicScales = self.options.task.super_mimic;
        const fall: rbt.SoftFall = .of(scales, self.metres_scale, self.root_up);
        const sim: rbt.BodySlices = bodiesOf(scratch.sim);
        const reference: rbt.BodySlices = bodiesOf(self.reference.state);
        scratch.bodies.clear();
        const termination_gradient: f32 = 1.0;
        rbt.superMimicSoftTerminationBackward(
            rbt.BodySlices,
            rbt.BodyStateCotangents,
            sim,
            reference,
            self.root,
            fall,
            termination_gradient,
            scratch.bodies,
        );
        rbt.bodyStatesBackward(self.m, d, scratch.bodies, &scratch.tree, out_positions, out_velocities);
        return rbt.superMimicSoftTermination(rbt.BodySlices, sim, reference, self.root, fall);
    }

    /// SUPERMIMIC's TRACKING OF CHARACTER `env` AS IT STANDS, AND ITS GRADIENT (`nablamimic_plan.md`, N2): the
    /// tracking terms' total (`superMimicTracking`) of its state against its reference where its playhead stands
    /// (`referenceAt`) - the reward's tracking part, as the step scores it after a decision - returned; and the total's
    /// gradient in the character's positions, along their tangents, and in its velocities, into `out_positions` and
    /// `out_velocities` (nv each, overwritten): the bodies' cotangents (`rbt.superMimicTrackingBackward`) read back
    /// through the tree (`rbt.bodyStatesBackward`). The character must be forward-current to its velocities, as a
    /// decision leaves it; the fleet's reference scratch is overwritten.
    pub fn trackingGradient(
        self: *Fleet,
        env: usize,
        scratch: *TrackingAdjointScratch,
        out_positions: []f32,
        out_velocities: []f32,
    ) f32 {
        const tracking_alone: bool = false;
        return self.trackingGradientCounting(env, scratch, tracking_alone, out_positions, out_velocities);
    }

    /// SUPERMIMIC's TRACKING OF CHARACTER `env` AT ITS DECISION's END, AS THE STEP MEASURES IT (`keepDecisionEnd`),
    /// from inside a learner's own measure (`DecisionMeasure`): the fleet's reference already evaluated where the
    /// character's playhead stands, as the step leaves it before the measure - so a measure can score some characters
    /// by N4a's kernels and the rest by its own terms (robotgpu_plan.md v8, D20). `scratch.sim` is overwritten with
    /// the character's state; with `counts_joint_limit`, the reward's joint-limit penalty counted (D16).
    pub fn trackingAtDecisionEnd(
        self: *const Fleet,
        env: usize,
        scratch: *TrackingAdjointScratch,
        counts_joint_limit: bool,
        out_positions: []f32,
        out_velocities: []f32,
    ) f32 {
        const d: *const rbt.Data = &self.data[env];
        stateOf(self.m, d, &scratch.sim);
        return self.trackingGradientOfState(d, scratch, counts_joint_limit, out_positions, out_velocities);
    }

    /// `trackingGradient` AS A WINDOW's RECORDING MEASURES IT (`StepRecording.counts_joint_limit`): with
    /// `counts_joint_limit`, the reward's joint-limit penalty in the total and its slope in the gradient
    /// (robotgpu_plan.md v8, D16); without, `trackingGradient` exactly. Public for the check that the two differ by the
    /// reward's penalty.
    pub fn trackingGradientCounting(
        self: *Fleet,
        env: usize,
        scratch: *TrackingAdjointScratch,
        counts_joint_limit: bool,
        out_positions: []f32,
        out_velocities: []f32,
    ) f32 {
        const d: *const rbt.Data = &self.data[env];
        const clip: *const dance.Clip = self.clips[self.clip_of[env]];
        stateOf(self.m, d, &scratch.sim);
        self.referenceAt(clip, env);
        return self.trackingGradientOfState(d, scratch, counts_joint_limit, out_positions, out_velocities);
    }

    /// SUPERMIMIC's SOFT TERMINATION OF CHARACTER `env` AS IT STANDS, AND ITS GRADIENT - `trackingGradient`'s twin for
    /// the fall: how far the character has fallen against its reference where its playhead stands, 0 to 1
    /// (`rbt.superMimicSoftTermination`), returned, and its gradient in the character's positions, along their
    /// tangents, and in its velocities, into `out_positions` and `out_velocities` (nv each, overwritten). The
    /// character must be forward-current to its velocities; the fleet's reference scratch is overwritten.
    pub fn softTerminationGradient(
        self: *Fleet,
        env: usize,
        scratch: *TrackingAdjointScratch,
        out_positions: []f32,
        out_velocities: []f32,
    ) f32 {
        const d: *const rbt.Data = &self.data[env];
        const clip: *const dance.Clip = self.clips[self.clip_of[env]];
        stateOf(self.m, d, &scratch.sim);
        self.referenceAt(clip, env);
        return self.softTerminationGradientOfState(d, scratch, out_positions, out_velocities);
    }

    /// CHARACTER `env`'s DECISION's END, KEPT (`StepRecording`) as the step measures it - after its last physics step,
    /// its reference advanced and evaluated where its playhead stands (`referenceAt`), before any restart:
    /// SuperMimic's tracking total and soft termination of its state against that reference, and each one's gradient
    /// in its positions, along their tangents, and in its velocities (`trackingGradientOfState`,
    /// `softTerminationGradientOfState`). A learner's own measure takes the tracking's place where the recording
    /// gives one (`StepRecording.tracking_measure`).
    fn keepDecisionEnd(
        self: *const Fleet,
        env: usize,
        recording: StepRecording,
    ) void {
        const dof_count: usize = self.m.dof_count;
        const d: *const rbt.Data = &self.data[env];
        const scratch: *TrackingAdjointScratch = recording.scratch;
        stateOf(self.m, d, &scratch.sim);
        const tracking_positions: []f32 = recording.tracking_positions[env * dof_count ..][0..dof_count];
        const tracking_velocities: []f32 = recording.tracking_velocities[env * dof_count ..][0..dof_count];
        const termination_positions: []f32 = recording.termination_positions[env * dof_count ..][0..dof_count];
        const termination_velocities: []f32 = recording.termination_velocities[env * dof_count ..][0..dof_count];
        // A learner's own measure where it gives one (`StepRecording.tracking_measure`), SuperMimic's tracking else.
        if (recording.tracking_measure) |own_measure| {
            recording.tracking[env] = own_measure.measure(env, tracking_positions, tracking_velocities);
        } else {
            recording.tracking[env] = self.trackingGradientOfState(
                d,
                scratch,
                recording.counts_joint_limit,
                tracking_positions,
                tracking_velocities,
            );
        }
        recording.termination[env] =
            self.softTerminationGradientOfState(d, scratch, termination_positions, termination_velocities);
    }

    /// A WINDOW's ACTION GRADIENT, THE POLICY HELD (`nablamimic_plan.md`, N2): character `env`'s decisions `records`,
    /// in the order they were taken, and each one's tracking gradient at its end (`trackingGradient`: nv numbers a
    /// decision in `end_positions` and in `end_velocities`). The window's objective is the tracking after each
    /// decision, from its first discounted by `discount` a decision - J = sum over k of discount^k T_k - and its
    /// gradient goes, in each decision's choice, into `out_choices` (the action's width a decision), and in the
    /// window's start into `out_start`, each overwritten. Each decision backwards in reverse (`decisionBackward`),
    /// handing the one before it the cotangents of what it began from: the state, the action given before it, the
    /// filter's state. The open-loop gradient: how a choice would change the policy's later choices is not followed.
    /// WHERE A DECISION's EFFORT COUNTS, `end_efforts` says what a unit of each of its sums adds to its T_k, one a
    /// decision; empty: nowhere. Character `env` is left at the window's start, forward-current.
    pub fn windowBackward(
        self: *Fleet,
        env: usize,
        records: []const DecisionRecord,
        end_positions: []const f32,
        end_velocities: []const f32,
        end_efforts: []const rbt.BodyEffort,
        discount: f32,
        shares: DecisionShares,
        scratch: *WindowAdjointScratch,
        out_choices: []f32,
        out_start: WindowStartCotangents,
    ) !void {
        const dof_count: usize = self.m.dof_count;
        const width: usize = self.action_width;
        const decision_count: usize = records.len;
        const sizes_match: bool = decision_count > 0 and end_positions.len == decision_count * dof_count and
            end_velocities.len == decision_count * dof_count and out_choices.len == decision_count * width;
        assertf(sizes_match, @src(), "a window of {d} decisions: {d} and {d} end numbers, {d} choice numbers", .{
            decision_count,
            end_positions.len,
            end_velocities.len,
            out_choices.len,
        });
        const counts_effort: bool = end_efforts.len > 0;
        const every_effort_priced: bool = !counts_effort or end_efforts.len == decision_count;
        assertf(every_effort_priced, @src(), "a window of {d} decisions, {d} efforts' prices", .{
            decision_count,
            end_efforts.len,
        });
        // After the window's last decision nothing comes: its end's cotangents are its tracking's alone.
        @memset(scratch.numbers, 0);
        var decision: usize = decision_count;
        while (decision > 0) {
            decision -= 1;
            const weight: f32 = pow(discount, _f32(decision));
            const tracking_positions: []const f32 = end_positions[decision * dof_count ..][0..dof_count];
            const tracking_velocities: []const f32 = end_velocities[decision * dof_count ..][0..dof_count];
            for (scratch.end_positions, tracking_positions) |*bar, gradient| {
                bar.* += weight * gradient;
            }
            for (scratch.end_velocities, tracking_velocities) |*bar, gradient| {
                bar.* += weight * gradient;
            }
            const effort: rbt.BodyEffort = if (counts_effort) end_efforts[decision] else .{};
            const at_end: DecisionEndCotangents = .{
                .positions = scratch.end_positions,
                .velocities = scratch.end_velocities,
                .given = scratch.end_given,
                .applied = scratch.end_applied,
                .effort = effort.times(weight),
            };
            try self.decisionBackward(env, &records[decision], shares, at_end, &scratch.decision, .{
                .positions = out_start.positions,
                .velocities = out_start.velocities,
                .chosen = out_choices[decision * width ..][0..width],
                .given_before = out_start.given_before,
                .applied_before = out_start.applied_before,
            });
            // What this decision began from is what the one before it ended with.
            @memcpy(scratch.end_positions, out_start.positions);
            @memcpy(scratch.end_velocities, out_start.velocities);
            @memcpy(scratch.end_given, out_start.given_before);
            @memcpy(scratch.end_applied, out_start.applied_before);
        }
    }

    /// Every character's physics step (`driveOnce`), `decision_steps_taken` of the decision's physics steps behind it:
    /// taken from a queue by `drive_scratches.len` tasks on `physics_io`'s threads (`CharacterQueue`) and waited for,
    /// or - without threads, or with one task - in one loop here. A character's collision world failing is flagged
    /// (`drive_failed`) for the step to report.
    fn driveEveryCharacter(
        self: *Fleet,
        actions: []const f32,
        decision_steps_taken: u32,
    ) void {
        const envs: usize = self.options.envs;
        const task_count: usize = self.drive_scratches.len;
        const io: Io = self.physics_io orelse {
            driveCharacters(self, 0, envs, actions, decision_steps_taken, 0);
            return;
        };
        if (task_count <= 1) {
            driveCharacters(self, 0, envs, actions, decision_steps_taken, 0);
            return;
        }
        var queue: CharacterQueue = .{ .count = envs };
        var group: Io.Group = .init;
        for (0..task_count) |task| {
            group.async(io, driveFromQueue, .{ self, &queue, actions, decision_steps_taken, task });
        }
        group.await(io) catch |err| {
            assertUnreachable(@src(), "the physics' tasks were canceled: {s}", .{@errorName(err)});
        };
    }

    /// One of `driveEveryCharacter`'s tasks: the queue's characters driven in `task`'s scratch until none is left.
    fn driveFromQueue(
        self: *Fleet,
        queue: *CharacterQueue,
        actions: []const f32,
        decision_steps_taken: u32,
        task: usize,
    ) void {
        while (queue.take()) |taken| {
            driveCharacters(self, taken.first, taken.end, actions, decision_steps_taken, task);
        }
    }

    /// WHERE A SERVO AIMS FROM AT `clock` (`ReferenceAim`): the clock's playhead, its blend and the clip the blend
    /// leaves - a character's own (`aimOf`), or a clock a look-ahead carries (`CharacterApart.decide`).
    pub fn aimAt(self: *const Fleet, clock: rbt.ReferenceClock) ReferenceAim {
        const blend: rbt.ReferenceBlend = clock.blend;
        const leaving_clip: *const dance.Clip = self.clips[blend.leaving_clip];
        const aim: ReferenceAim = .{ .head = clock.head, .blend = blend, .leaving_clip = leaving_clip };
        return aim;
    }

    /// Where character `env`'s servo aims from (`ReferenceAim`): its playhead, its blend and the clip it leaves.
    fn aimOf(self: *const Fleet, env: usize) ReferenceAim {
        return self.aimAt(self.clockOf(env));
    }

    /// Characters [`first`, `end`)'s physics steps, in `task`'s scratch - one of `driveEveryCharacter`'s tasks.
    fn driveCharacters(
        self: *Fleet,
        first: usize,
        end: usize,
        actions: []const f32,
        decision_steps_taken: u32,
        task: usize,
    ) void {
        const size: usize = self.action_width;
        const drive: *DriveScratch = &self.drive_scratches[task];
        for (first..end) |env| {
            const clip: *const dance.Clip = self.clips[self.clip_of[env]];
            const action: []const f32 = actions[env * size ..][0..size];
            const aim: ReferenceAim = self.aimOf(env);
            const applied: []f32 = self.applied_actions[env * size ..][0..size];
            self.drive_failed[env] = false;
            const character: *rbt.Data = &self.data[env];
            const world: *zimrphysics.World = &self.worlds[env];
            const bridge: *robot_physics.Bridge = &self.bridges[env];
            const effort: *rbt.EffortSums = &self.effort_sums[env];
            const pull: ?rbt.Pull = self.pulls[env];
            // Kept for the decision's backward, where the fleet records (`StepRecording`): where this step begins,
            // then what it aimed at and met.
            const step_record: ?*DecisionRecord.StepRecord = if (self.recording) |recording|
                &recording.records[env].steps[decision_steps_taken]
            else
                null;
            if (step_record) |kept| {
                kept.keepStart(character, applied);
            }
            self.driveOnce(
                character,
                world,
                bridge,
                self.ground_places[env],
                clip,
                aim,
                action,
                applied,
                decision_steps_taken,
                effort,
                drive,
                pull,
                self.options.task.help.of(env),
            ) catch {
                self.drive_failed[env] = true;
            };
            self.helped_shares[env] += drive.helped_share / _f32(self.options.decide_every);
            self.helped_turns[env] += drive.given.turned / _f32(self.options.decide_every);
            self.body_efforts[env] = self.body_efforts[env].plus(drive.body_effort);
            if (step_record) |kept| {
                kept.keepTaken(character, applied, drive);
            }
        }
    }

    /// THE EXPLORATION's SPREAD ON EACH NUMBER OF AN ACTION (`actionWidth`), in the number's own units, for a policy
    /// explored at `spread` in a tracker's: a tracker's every number at `spread`; commanded by pose, each joint's
    /// numbers at `rbt.poseCommandSpread` of its range (the fleet's boxes and the model's limits, the action's scale
    /// the reach) - so a target moves as many radians as a tracker's, and the servo pulls as hard - and the limbs'
    /// stiffnesses at `spread`. The rule robotgpu's `explorePoseCommand` follows on the device. Into `out`,
    /// overwritten.
    pub fn explorationSpreadsInto(self: *const Fleet, spread: f32, out: []f32) void {
        assertf(out.len == self.action_width, @src(), "{d} spreads for an action of {d} numbers", .{
            out.len,
            self.action_width,
        });
        @memset(out, spread);
        if (!self.options.command.byPose()) {
            return;
        }
        const root_dofs: usize = rbt.rootDofCount(self.m);
        const reach: f32 = self.options.action_scale;
        for (0..self.m.joint_count) |joint| {
            const joint_type: rbt.JointType = self.m.joint_type[joint];
            if (joint_type == .free) {
                continue;
            }
            const range: rbt.PoseCommandRange = rbt.poseCommandRange(self.m, self.rotation_boxes, joint, reach);
            const joint_spreads: [4]f32 = rbt.poseCommandSpread(range, reach, spread);
            const first_number: usize = self.m.joint_first_dof[joint] - root_dofs;
            const dof_count: usize = joint_type.dofCount();
            @memcpy(out[first_number..][0..dof_count], joint_spreads[0..dof_count]);
        }
    }

    /// CHARACTER `env`'s POSE COMMAND `commands` IN A TRACKER's FORM (`rbt.trackerOffsetsOfPoseCommands`), at a
    /// decision's start: the offsets on its reference at its playhead - where the decision before aimed on its last
    /// physics step, a step ahead of the playhead then - that aim where `commands` aim, into `out`, a number per
    /// actuated dof. How a policy, which reads every action as a tracker's, reads the command given before to a
    /// character commanded by pose; robotgpu's `recordCommandAsTracker` re-expresses a record's decision so. Uses the
    /// first task's drive scratch: never while the physics steps.
    pub fn trackerOffsetsOfCommands(
        self: *Fleet,
        env: usize,
        commands: []const f32,
        out: []f32,
    ) void {
        const drive: *DriveScratch = &self.drive_scratches[0];
        const clip: *const dance.Clip = self.clips[self.clip_of[env]];
        referencePoseAhead(self.m, clip, self.aimOf(env), 0, drive);
        const scale: f32 = self.options.action_scale;
        rbt.trackerOffsetsOfPoseCommands(self.m, self.rotation_boxes, scale, drive.reference_pose, commands, out);
    }

    /// CHARACTER `env`'s TRACKER AIM AS A POSE COMMAND, at a decision's start: where the offsets `applied` (a number
    /// per actuated dof) aim on the decision's last physics step - its reference a decision's length ahead of the
    /// playhead, displaced by them and held in boxes and limits (`trackerTargets`) - read as a pose command
    /// (`rbt.poseCommandsOf`), into `out`. robotgpu's `aim_pose_commands` reads a tracker world's decision so, its
    /// physics-rate filter at 1 - the one share at which the offsets given are the offsets applied on that step, so
    /// a fleet with a lower one is refused. Uses the first task's drive scratch: never while the physics steps.
    pub fn poseCommandsOfTrackerAim(
        self: *Fleet,
        env: usize,
        applied: []const f32,
        out: []f32,
    ) void {
        const applies_what_is_given: bool = self.options.action_filter == 1;
        assertf(applies_what_is_given, @src(), "a tracker's aim from given offsets, the physics-rate filter at {d}", .{
            self.options.action_filter,
        });
        const drive: *DriveScratch = &self.drive_scratches[0];
        const clip: *const dance.Clip = self.clips[self.clip_of[env]];
        referencePoseAhead(self.m, clip, self.aimOf(env), self.options.decide_every, drive);
        self.trackerTargets(drive.reference_pose, applied, drive);
        const scale: f32 = self.options.action_scale;
        rbt.poseCommandsOf(self.m, self.rotation_boxes, scale, drive.targets, out);
    }

    /// A ground to stand on: a large static box with its top face at z = 0, as the dance rungs use.
    pub fn floorWorld(gpa: Allocator, friction: f32) !zimrphysics.World {
        var world: zimrphysics.World = try .init(gpa, 64);
        errdefer world.deinit(gpa);
        world.gravity = vec(0, 0, -9.81);
        world.settings.allow_sleeping = false;
        world.settings.penetration_slop = 0.005;
        const ground: zimrphysics.ShapeId = try world.shapes.add(gpa, .{
            .box = .{ .half_extent = vec(20, 20, 0.5), .convex_radius = 0.01 },
        });
        _ = try world.createBody(.{
            .shape = ground,
            .position = vec(0, 0, -0.5),
            .motion_type = .static,
            .friction = friction,
        });
        return world;
    }

    /// Whether character `env` lives on through an aftermath after a loss (`Options.aftermath_share`).
    ///
    /// The living-on characters are the first ones by index, so the split is fixed for the fleet's whole life: a
    /// character is either one that resets at a loss or one that lives on, never one, then the other. That keeps the
    /// population's two kinds of data in fixed proportion - the share asked for - whatever the order in which the
    /// characters happen to fail.
    pub fn keepsAftermath(self: *const Fleet, env: usize) bool {
        const character_count: f32 = _f32(self.options.envs);
        const living_on_count: usize = @round(self.options.aftermath_share * character_count);
        const is_among_living_on: bool = env < living_on_count;
        return is_among_living_on;
    }

    /// THIS FLEET's TRACKING TASK AS ONE VALUE (`rbt.TrackingSettings`): its floor, its servo's law, its action's scale
    /// and filters, the limbs' stiffness, its head, its episode's rules, its judgement's weights, its starts' rest and
    /// noise, its pushes and its curriculum - everything a simulator on a device needs to run this fleet's task
    /// (robotgpu's `CpuTwin.setTracking`, the host's `Sim.setTracking`). A device mirrors a fleet in two calls, this
    /// one and its setter, and the trainer and every check build the value here: one definition.
    /// `trainer_acting` is the trainer's acting at each decision - its filters and its exploration's growth with
    /// trouble; a fleet has none of its own at that rate, so EVERY CALL STATES IT (`.{}` for none) - a setter writes
    /// every setting it is given, and settings left unsaid would switch a trainer's filter off. Built again whenever
    /// an option changes (a push schedule, an aftermath's length). The rotation boxes are the fleet's own slice: the
    /// value is used while the fleet lives.
    pub fn trackingSettings(self: *const Fleet, trainer_acting: rbt.TrainerActing) rbt.TrackingSettings {
        const task: Task = self.options.task;
        // What a device's simulator does not have: contacts other than the robot's own against the floor, a servo
        // damped toward the reference's velocity, the assist. A fleet with any of them is refused, not half-mirrored.
        const floor_contacts_only: bool = task.contacts == .robot_floor;
        assertf(floor_contacts_only, @src(), "trackingSettings: a device takes the robot's floor contacts only", .{});
        const is_helped: bool = task.gains.assist > 0 or task.help.isOn();
        const plain_servo: bool = !task.gains.velocity_feedforward and !is_helped;
        assertf(plain_servo, @src(), "trackingSettings: a device's servo has no velocity feedforward, no help", .{});
        const own_octaves: f32 = task.gains.stiffness_octaves;
        const has_the_devices_octaves: bool = own_octaves == (rbt.ServoLaw{}).stiffness_octaves;
        assertf(has_the_devices_octaves, @src(), "trackingSettings: a limb's stiffness reaches {d} octaves - a " ++
            "device's springs have the default law's alone", .{own_octaves});
        // The characters that live on through an aftermath are the first ones (`keepsAftermath`): their count.
        var living_on: u32 = 0;
        for (0..self.options.envs) |env| {
            if (self.keepsAftermath(env)) {
                living_on += 1;
            }
        }
        // THE WORLDS COMMANDED BY POSE: every one of a fleet commanded by pose (`CommandForm.pose`), else the trainer's
        // student's lane where it names one. A lane within a fleet commanded by pose would be every world already:
        // refused, as a caller's mistake.
        const commands_from_own_pose: bool = self.options.command == .own_pose;
        assertf(!commands_from_own_pose, @src(), "trackingSettings: a fleet commanded from its own pose - the " ++
            "device's pose commands are its ranges' places alone", .{});
        const commands_pose: bool = self.options.command == .pose;
        const has_lane: bool = trainer_acting.pose_lane.count > 0;
        assertf(!(commands_pose and has_lane), @src(), "trackingSettings: a lane in a fleet commanded by pose", .{});
        // A LANE's RECORDS ARE READ AS A TRACKER's: each is the lane's decision as the offsets that aim, on the
        // decision's last physics step, where its command aims (robotgpu's `recordCommandAsTracker`), and the policy
        // reads the lane's action before the same way (`tracker_actions`). A tracker given those offsets aims there
        // on that step only where its applied action is its given one - the physics-rate filter at 1. Below 1 its
        // applied action lags, and the lane's records would describe decisions no tracker took: refused.
        const lane_reads_as_a_tracker: bool = !has_lane or self.options.action_filter == 1;
        assertf(lane_reads_as_a_tracker, @src(), "trackingSettings: a student's lane with the physics-rate filter " ++
            "at {d} - its records are a tracker's only at 1", .{self.options.action_filter});
        const every_world: rbt.PoseCommandWorlds = .{ .first = 0, .count = @intCast(self.options.envs) };
        const pose_worlds: rbt.PoseCommandWorlds = if (commands_pose) every_world else trainer_acting.pose_lane;
        const curriculum: ResetCurriculum = self.options.curriculum;
        const settings: rbt.TrackingSettings = .{
            .metres_scale = self.metres_scale,
            .floor = .{ .friction = task.floor_friction },
            .law = task.gains.law(),
            .servo_mode = .toward_rest,
            .action_scale = self.options.action_scale,
            .action_filter = self.options.action_filter,
            .stiffness_filter = self.options.stiffness_filter,
            .decision_filter = trainer_acting.offsets,
            .decision_stiffness_filter = trainer_acting.stiffness,
            .decision_noise_filter = trainer_acting.noise,
            .decision_trouble = trainer_acting.trouble,
            .limb_stiffness = if (self.options.limb_stiffness) .enabled else .disabled,
            .head = self.head,
            .root_facing = self.root_facing,
            .episode = .{
                .grace_steps = task.termination.grace_steps,
                .aftermath_steps = self.options.aftermath_steps,
                .return_steps = self.options.return_steps,
                .max_steps = self.options.max_steps,
                .aftermath_world_count = living_on,
                .decision_physics_steps = self.options.decide_every,
            },
            .judgement = .{
                .reward_weights = task.weights,
                .scales = task.super_mimic,
                .termination = task.termination,
            },
            .draw_seed = self.draw_seed,
            .clip_assignment = switch (self.options.clip_assignment) {
                .random => .random,
                .by_character => .by_character,
            },
            .first_trained_clip = @intCast(self.options.first_trained_clip),
            .trained_clip_end = @intCast(self.trainedClipEnd()),
            .judged_starts = self.judgedStarts(),
            .rest_on_floor = if (task.rest_on_floor) .enabled else .disabled,
            .rest_clearance = task.rest_clearance,
            .start_noise_pose = self.options.start_noise.pose,
            .start_noise_velocity = self.options.start_noise.velocity,
            .push_every = self.options.pushes.every,
            .push_rate_per_second = self.options.pushes.rate_per_second,
            .push_speed_min = self.options.pushes.speed_min,
            .push_speed_max = self.options.pushes.speed_max,
            .push_start_share = self.options.pushes.start_share,
            .push_watched_share = self.options.pushes.watchedShare(),
            .push_watch_decisions = self.options.pushes.watchDecisions(self.decisionSeconds()),
            .drift_starts = self.options.drift_starts,
            .fallen_share = self.options.fallen_starts.share,
            .decision_seconds = self.decisionSeconds(),
            .skips = self.skipSettings(),
            .blends = self.blendSettings(),
            .reference_speed_range = self.options.reference_speed_range,
            .curriculum = if (curriculum.bin_seconds > 0) .enabled else .disabled,
            .curriculum_discount = curriculum.discount,
            .curriculum_rule = curriculum.rule,
            .curriculum_return_scale = curriculum.returnScale(),
            .rotation_boxes = self.rotation_boxes,
            .pose_command_worlds = pose_worlds,
        };
        return settings;
    }

    /// THE ACTIONS A CALLER GIVES ITS CHARACTERS, BEGUN WHERE THEIR EPISODES BEGIN: `actions`, a row per character,
    /// made the action before each character's next decision (`actionBefore`) - after its characters' starts, each
    /// start's own: zero for a tracker, its servo on the reference; its start pose's command for a fleet commanded by
    /// pose (`CommandForm.pose`), its servo holding the body where the start placed it; zero again, a move of nothing,
    /// for one commanded from the body's own pose (`CommandForm.own_pose`). A caller that keeps its actions through a
    /// filter at each decision begins the filter from them, as a device begins its worlds' (`start_pose_commands`).
    pub fn actionsBeforeInto(self: *const Fleet, actions: []f32) void {
        const row_count_matches: bool = actions.len == self.options.envs * self.action_width;
        assertf(row_count_matches, @src(), "actionsBeforeInto: {d} numbers, want {d} characters of {d}", .{
            actions.len,
            self.options.envs,
            self.action_width,
        });
        @memcpy(actions, self.previous_actions[0..actions.len]);
    }

    /// THE TRAINING TOLD - its hours (`training_hours`) and its recent failures, as the program that trains counts
    /// them: the pushes begin where the failures have passed the take-off's bar (`rbt.PushTop.beginAtTakeOff`), and
    /// their top advances to the hours (`rbt.PushTop.advanceTo`) - along the clock's line, where the last window's
    /// watched pushes allow it.
    pub fn tellTraining(
        self: *Fleet,
        hours: f32,
        recent_failures: rbt.RecentFailures,
    ) void {
        self.training_hours = hours;
        const pushes: Pushes = self.options.pushes;
        self.push_top.beginAtTakeOff(pushes.take_off_seconds, hours, recent_failures);
        self.push_top.advanceTo(pushes.brake, pushes.full_hours, hours);
    }

    /// Whether the pushes have begun (`rbt.PushTop.began_hours`).
    pub fn pushesHaveBegun(self: *const Fleet) bool {
        return self.push_top.hasBegun();
    }

    /// How far the range of push speeds has opened, from 0 to 1 (`rbt.PushTop`).
    pub fn pushTopShare(self: *const Fleet) f32 {
        return self.push_top.share;
    }

    /// The top of the range open now, in m/s: the speed the hardest push drawn can have, and a start in trouble's - 0
    /// while the pushes wait for their take-off.
    pub fn pushTopSpeed(self: *const Fleet) f32 {
        if (!self.pushesHaveBegun()) {
            return 0;
        }
        const pushes: Pushes = self.options.pushes;
        return rbt.pushSpeed(pushes.speed_min, pushes.speed_max, self.push_top.share, 1.0);
    }

    /// The top's speed where the clock's line stands at the hours told - what the top would be had no window held
    /// it; 0 while the pushes wait for their take-off.
    pub fn pushLineSpeed(self: *const Fleet) f32 {
        if (!self.pushesHaveBegun()) {
            return 0;
        }
        const pushes: Pushes = self.options.pushes;
        const line_share: f32 = self.push_top.lineShareAt(pushes.full_hours, self.training_hours);
        return rbt.pushSpeed(pushes.speed_min, pushes.speed_max, line_share, 1.0);
    }

    /// A WATCHED PUSH ENDED - kept, returned or failed - counted for the brake's window and the run's log. The
    /// fleet's step calls it for its own characters; a device's host for the worlds it reads back
    /// (`robotgpu_host.countTrainerDecisions`).
    pub fn noteWatchedPush(self: *Fleet, came_back: bool) void {
        self.watched_pushes_settled += 1;
        if (came_back) {
            self.watched_pushes_came_back += 1;
        }
        self.push_top.noteSettled(came_back);
    }

    /// THE REFERENCE's SKIPS IN THE CLOCK's FRAMES (`rbt.SkipSettings`): the lengths' seconds as frames of the clip -
    /// a frame a physics step - one at least; the root's bound half the termination's root height; and two decisions'
    /// frames kept before a clip's last, so that a skip forward leaves its episode a decision to go on.
    pub fn skipSettings(self: *const Fleet) rbt.SkipSettings {
        const skips: ReferenceSkips = self.options.skips;
        const frame_seconds: f32 = self.m.opt.timestep;
        const frames_min: u32 = @max(stepsIn(skips.seconds_min, frame_seconds), 1);
        const frames_max: u32 = @max(stepsIn(skips.seconds_max, frame_seconds), frames_min);
        const settings: rbt.SkipSettings = .{
            .rate_per_second = skips.rate_per_second,
            .frames_min = frames_min,
            .frames_max = frames_max,
            .backward_share = skips.backward_share,
            .root_height_most = 0.5 * self.options.task.termination.root_height,
            .frames_kept_after = 2 * self.options.decide_every,
        };
        return settings;
    }

    /// The reference's root height at `frame` of `clip`: its free root's - the model's first joint, as the device's
    /// servo reads it - or 0 for a model whose root is fixed, whose height no skip can move.
    fn clipRootHeight(self: *const Fleet, clip: *const dance.Clip, frame: u32) f32 {
        const has_free_root: bool = self.m.joint_count > 0 and self.m.joint_type[0] == .free;
        if (!has_free_root) {
            return 0;
        }
        const root_len: usize = clip.nq - self.m.coordinate_count;
        const height_at: usize = root_len + self.m.joint_first_coordinate[0] + 2;
        return clip.pose(frame)[height_at];
    }

    /// The skips as a decision draws them (`rbt.drawSkip`): the settings, begun with the pushes.
    pub fn skipRule(self: *const Fleet) rbt.SkipRule {
        const rule: rbt.SkipRule = .{
            .has_begun = self.pushesHaveBegun(),
            .skips = self.skipSettings(),
            .decision_seconds = self.decisionSeconds(),
            .grace_steps = self.options.task.termination.grace_steps,
        };
        return rule;
    }

    /// The pushes as a decision draws them (`rbt.drawPush`): the settings, the top as far as it has opened, and the
    /// brake's watch in decisions.
    pub fn pushRule(self: *const Fleet) rbt.PushRule {
        const pushes: Pushes = self.options.pushes;
        const decision_seconds: f32 = self.decisionSeconds();
        const rule: rbt.PushRule = .{
            .has_begun = self.pushesHaveBegun(),
            .every = pushes.every,
            .rate_per_second = pushes.rate_per_second,
            .speed_min = pushes.speed_min,
            .speed_max = pushes.speed_max,
            .top_share = self.push_top.share,
            .watched_share = pushes.watchedShare(),
            .watch_decisions = pushes.watchDecisions(decision_seconds),
            .decision_seconds = decision_seconds,
            .grace_steps = self.options.task.termination.grace_steps,
        };
        return rule;
    }

    /// Push character `env` (`Pushes`): its whole body's velocity changed by `speed` m/s in the horizontal direction
    /// `direction_rad` (0 along x, a quarter turn along y), and a new segment begun. What the random pushes, the
    /// scheduled ones and the recovery probe all do.
    ///
    /// WHY ONLY THE ROOT'S VELOCITY CHANGES. The character is a floating-base chain: its generalised velocity is the
    /// root's linear and angular velocity, then every joint's rate relative to its parent. Adding to the root's linear
    /// velocity alone moves every body by the same amount - the joints' relative rates are untouched - which is
    /// exactly an impulse of (total mass x speed) applied at the centre of mass: a push that shoves the whole body
    /// without twisting it. The first two numbers of the generalised velocity are the root's x and y.
    ///
    /// WHY A NEW SEGMENT. The replay's windows must be unbroken stretches of motion that a world model can predict
    /// from the state alone. A push comes from outside the state - nothing in the step before it could have seen it
    /// coming - so the stretch before it and the stretch after it are two segments, and no window spans the push.
    pub fn push(self: *Fleet, env: usize, speed: f32, direction_rad: f32) void {
        const character_data: *rbt.Data = &self.data[env];
        const velocity_change_x: f32 = speed * @cos(direction_rad);
        const velocity_change_y: f32 = speed * @sin(direction_rad);
        character_data.joint_velocities[0] += velocity_change_x;
        character_data.joint_velocities[1] += velocity_change_y;
        // The velocity changed behind the simulator's back: everything derived from it - the bodies' velocities a
        // policy's features read before the next step - is recomputed at once, so no reader sees the motion from
        // before the push (the device observes before it acts, to the same end).
        rbt.forward(self.m, character_data);
        self.decisions_since_push[env] = 0;
        self.push_velocities[env] = .{ velocity_change_x, velocity_change_y };
        self.push_slid[env] = 0;
        self.segment[env] = self.next_segment;
        self.next_segment += 1;
    }

    /// Character `env`'s reference a physics step on (`clockStepped`). The fleet's step calls it after each physics
    /// step; a check may move a reference alone.
    pub fn advanceReferenceFrame(self: *Fleet, env: usize) void {
        const stepped: rbt.ReferenceClock = self.clockStepped(self.clip_of[env], self.clockOf(env));
        self.placePlayhead(env, stepped.head);
        self.placements[env] = stepped.placement;
        self.blends[env] = stepped.blend;
        // Home plays on at its own time beside a way (`beginWay`).
        if (self.follows_way[env]) {
            self.home_clocks[env] = self.clockStepped(self.home_clips[env], self.home_clocks[env]);
        }
    }

    /// CHARACTER `env`'s REFERENCE CLOCK (`rbt.ReferenceClock`): its playhead, its placement and its blend - everything
    /// that says where its reference stands.
    pub fn clockOf(self: *const Fleet, env: usize) rbt.ReferenceClock {
        const clock: rbt.ReferenceClock = .{
            .head = self.playheads[env],
            .placement = self.placements[env],
            .blend = self.blends[env],
        };
        return clock;
    }

    /// HOW FAR CHARACTER `env`'s POSE WAS FROM ITS REFERENCE's as its last decision ended, both hips put together: the
    /// root mean square over the bodies, in metres (`QualityStep.body_position_error`; `Options.measures_quality`).
    /// None where its episode has just begun, or its reference on its body (`noteReferenceOnBody`).
    pub fn poseApart(self: *const Fleet, env: usize) f32 {
        const has_just_begun: bool = self.steps[env] == 0;
        return if (has_just_begun) 0 else @sqrt(self.quality[env].body_position_error);
    }

    /// THE CLIP CHARACTER `env`'s HOME PLAYS, or arrives at through a blend: the one it left for a way (`beginWay`),
    /// and its reference's own while it follows none.
    pub fn homeClipOf(self: *const Fleet, env: usize) usize {
        return if (self.follows_way[env]) self.home_clips[env] else self.clip_of[env];
    }

    /// CHARACTER `env`'s HOME CLOCK (`rbt.ReferenceClock`): where the reference it has to come back to stands - kept
    /// and stepped beside a way, and its reference's own clock while it follows none.
    pub fn homeClockOf(self: *const Fleet, env: usize) rbt.ReferenceClock {
        return if (self.follows_way[env]) self.home_clocks[env] else self.clockOf(env);
    }

    /// CHARACTER `env`'s HOME WHERE ITS CLOCK STANDS (`referenceOfClock` at `homeClockOf`), into home's own scratch:
    /// `home_reference.state`. The fleet's `reference` scratch is left as it is.
    pub fn homeReferenceAt(self: *Fleet, env: usize) void {
        const home_clip: *const dance.Clip = self.clips[self.homeClipOf(env)];
        self.referenceOfClock(home_clip, self.homeClockOf(env), &self.home_reference);
    }

    /// CHARACTER `env`'s OWN TRAJECTORY FRAME (`rbt.trajectoryOf` of its root): the point of the floor under its root,
    /// turned to its heading - where a way that is placed on the character itself is put (`rbt.Way.trajectory`).
    pub fn characterTrajectory(self: *const Fleet, env: usize) rbt.Pose {
        const data: *const rbt.Data = &self.data[env];
        const character_root: rbt.Pose = .{
            .pos = data.body_positions[self.root],
            .rot = data.body_orientations[self.root],
        };
        return rbt.trajectoryOf(character_root);
    }

    /// THE HEADING OF A ROOT TURNED BY `rotation`, a character's or its reference's, as this fleet reads one
    /// (`Options.heading`): an angle about the vertical from the world's x, counterclockwise.
    pub fn headingRad(self: *const Fleet, rotation: Quat) f32 {
        return switch (self.options.heading) {
            .flattened => rootHeadingRad(rotation, self.root_facing),
            .untilted => untiltedHeadingRad(rotation, self.root_facing, self.root_up),
        };
    }

    /// WHERE CHARACTER `character` STANDS NOW: its root's place in the world and its heading.
    fn placeNow(self: *const Fleet, character: usize) PlaceBehind {
        const data: *const rbt.Data = &self.data[character];
        data.requireStage(.position, "a character's place");
        const now: PlaceBehind = .{
            .place = data.body_positions[self.root],
            .heading_rad = self.headingRad(data.body_orientations[self.root]),
        };
        return now;
    }

    /// WHERE CHARACTER `character` WAS `decisions_ago` DECISIONS AGO, `decisions_kept_behind` at most, and which way it
    /// headed; 0 is now. Null where its episode is younger than that: a body put down somewhere has no path that led
    /// there. For a fleet that keeps the path (`Options.keeps_path`).
    pub fn placeBehind(
        self: *const Fleet,
        character: usize,
        decisions_ago: u32,
    ) ?PlaceBehind {
        const is_kept: bool = self.options.keeps_path and decisions_ago <= decisions_kept_behind;
        assertf(is_kept, @src(), "a place {d} decisions ago, of a fleet that keeps {d}", .{
            decisions_ago,
            if (self.options.keeps_path) decisions_kept_behind else 0,
        });
        if (decisions_ago == 0) {
            return self.placeNow(character);
        }
        const decisions_taken: u32 = self.steps[character];
        if (decisions_ago > decisions_taken) {
            return null;
        }
        const slot: usize = (decisions_taken - decisions_ago) % decisions_kept_behind;
        return self.places_behind[character * decisions_kept_behind + slot];
    }

    /// WHETHER CHARACTER `env` CAN BE GIVEN A WAY NOW (`beginWay`): only outside a blend. A blend lasts a fraction of a
    /// second, and a home that never blends is a clock and a placement alone - on the fleet and on a device alike.
    pub fn canBeginWay(self: *const Fleet, env: usize) bool {
        return !self.blends[env].isBlending();
    }

    /// A WAY BEGUN FOR CHARACTER `env` (`rbt.Way`), which must be outside a blend (`canBeginWay`): its reference CUT to
    /// the way's frame of the way's clip, played at the way's speed and placed with its trajectory frame on the way's.
    /// If the character followed no way, the reference it leaves becomes its HOME: its clip and its clock - a
    /// playhead and a placement, never a blend - kept and stepped from here on (`advanceReferenceFrame`), judged
    /// against (`step`) and gone back to (`returnHome`). A character already on a way keeps the home it has: a second
    /// way replaces the first. The character's own state is untouched. A device does the same (robotgpu's
    /// `begin_ways`).
    pub fn beginWay(self: *Fleet, env: usize, way: rbt.Way) void {
        assertf(self.canBeginWay(env), @src(), "beginWay: character {d} is in a blend", .{env});
        if (!self.follows_way[env]) {
            self.home_clips[env] = self.clip_of[env];
            self.home_clocks[env] = self.clockOf(env);
            self.follows_way[env] = true;
        }
        const way_clip: usize = way.clip;
        self.clip_of[env] = way_clip;
        self.blends[env] = .{};
        self.placePlayhead(env, .{ .origin = way.frame, .speed = way.speed });
        const way_root_in_its_clip: rbt.Pose = self.clipRootAt(way_clip, self.playheads[env]);
        const way_trajectory: rbt.Pose = way.trajectory.floorPose();
        self.placements[env] = rbt.placementOnto(way_trajectory, way_root_in_its_clip);
        self.ways_begun += 1;
    }

    /// CHARACTER `env`'s REFERENCE CUT BACK TO ITS HOME, where home has got to while the way was followed: home's
    /// clip, its playhead, its placement and its blend become the reference's again, and the character follows no
    /// way. Nothing for a character that follows none. The character's own state is untouched: whether it is back is
    /// the judgement's to say, from the next decision's error.
    pub fn returnHome(self: *Fleet, env: usize) void {
        if (!self.follows_way[env]) {
            return;
        }
        const home_clock: rbt.ReferenceClock = self.home_clocks[env];
        self.clip_of[env] = self.home_clips[env];
        self.placePlayhead(env, home_clock.head);
        self.placements[env] = home_clock.placement;
        self.blends[env] = home_clock.blend;
        self.follows_way[env] = false;
    }

    /// THE GAP BETWEEN A CHARACTER's STATE `character` AND ITS HOME's STATE `home` (`rbt.returnGapOf`): the two roots,
    /// the two heads' heights - the roots' own for a robot judged without a head - read along the root's facing.
    pub fn gapFromHome(self: *const Fleet, character: State, home: State) rbt.ReturnGap {
        const head_or_root: usize = self.head orelse self.root;
        const root: usize = self.root;
        const character_root: rbt.Pose = .{ .pos = character.positions[root], .rot = character.rotations[root] };
        const home_root: rbt.Pose = .{ .pos = home.positions[root], .rot = home.rotations[root] };
        const character_head_height: f32 = character.positions[head_or_root][2];
        const home_head_height: f32 = home.positions[head_or_root][2];
        return rbt.returnGapOf(
            character_root,
            character_head_height,
            home_root,
            home_head_height,
            self.root_facing,
        );
    }

    /// THE CLOCK `clock` A PHYSICS STEP ON, clip `clip_index` the motion it plays or arrives at - the one definition
    /// of a reference's step (`advanceReferenceFrame`, `clockAhead`). Its playhead a step on at its speed; through a
    /// blend, the clock's step (`rbt.ReferenceClock.blendStepped`) on the two motions' roots as the clips hold them -
    /// its trajectory frame stepped, both motions a step on, and the blend done, the arriving motion placed on the
    /// frame it has carried to. Except where episodes do not restart (`Options.restarts_episodes`), at the clip's last
    /// frame with a goal after it: there the clock holds still, and the character goes on tracking its last pose until
    /// someone restarts it.
    fn clockStepped(
        self: *const Fleet,
        clip_index: usize,
        clock: rbt.ReferenceClock,
    ) rbt.ReferenceClock {
        const clip: *const dance.Clip = self.clips[clip_index];
        const last_frame: u32 = @intCast(clip.frame_count - 1);
        const last_held_frame: u32 = last_frame - 1;
        const frame: u32 = clock.head.clipTime(last_frame).frame;
        const holds: bool = !self.options.restarts_episodes and frame >= last_held_frame;
        if (holds) {
            return clock;
        }
        if (!clock.blend.isBlending()) {
            var stepped: rbt.ReferenceClock = clock;
            stepped.head = clock.head.ahead(1);
            return stepped;
        }
        const roots: rbt.BlendStepRoots = self.blendStepRoots(clip_index, clock);
        return clock.blendStepped(roots, self.m.opt.timestep);
    }

    /// CHARACTER `env`'s REFERENCE CLOCK `steps` PHYSICS STEPS ON (`clockStepped`, step after step): where its
    /// reference will stand after them, a blend stepped and past its end its arriving motion placed - nothing of the
    /// fleet moved. A decision's steps on is where the decision's physics will have brought the reference: the
    /// policy's goal (robot_track_resident's `supertrackFeaturesInto`), and the clock of the record the decision's end
    /// writes, from which the learner reads that goal back. A blend or a skip a later decision draws, it cannot see.
    pub fn clockAhead(self: *const Fleet, env: usize, steps: u32) rbt.ReferenceClock {
        return self.clockCarried(self.clip_of[env], self.clockOf(env), steps);
    }

    /// The clock `clock` - clip `clip_index` the motion it plays or arrives at - carried `steps` physics steps on
    /// (`clockStepped`, step after step): any clock a record holds, carried as the fleet would carry it with nothing
    /// drawn between.
    pub fn clockCarried(
        self: *const Fleet,
        clip_index: usize,
        clock: rbt.ReferenceClock,
        steps: u32,
    ) rbt.ReferenceClock {
        var carried: rbt.ReferenceClock = clock;
        for (0..steps) |_| {
            carried = self.clockStepped(clip_index, carried);
        }
        return carried;
    }

    /// The roots a blend's physics step reads (`rbt.BlendStepRoots`): the leaving motion's and the arriving clip
    /// `arriving_clip`'s, each at its playhead and a step on (`clipRootAt`).
    fn blendStepRoots(
        self: *const Fleet,
        arriving_clip: usize,
        clock: rbt.ReferenceClock,
    ) rbt.BlendStepRoots {
        const leaving_clip: usize = clock.blend.leaving_clip;
        const roots: rbt.BlendStepRoots = .{
            .leaving_from = self.clipRootAt(leaving_clip, clock.blend.leaving),
            .leaving_to = self.clipRootAt(leaving_clip, clock.blend.leaving.ahead(1)),
            .arriving_from = self.clipRootAt(arriving_clip, clock.head),
            .arriving_to = self.clipRootAt(arriving_clip, clock.head.ahead(1)),
        };
        return roots;
    }

    /// The root's pose of clip `clip_index` at the playhead `head` - held at the clip's last frame - as the clip holds
    /// it: between the two frames around its time, its position on the line and its rotation along the arc
    /// (`rbt.poseBetween`, the rule of the reference between two frames).
    fn clipRootAt(
        self: *const Fleet,
        clip_index: usize,
        head: rbt.ReferencePlayhead,
    ) rbt.Pose {
        const clip: *const dance.Clip = self.clips[clip_index];
        const last_frame: u32 = @intCast(clip.frame_count - 1);
        const time: rbt.ClipTime = head.clipTime(last_frame);
        const roots: []const rbt.Pose = self.clip_roots[self.clip_root_starts[clip_index]..][0..clip.frame_count];
        return rbt.poseBetween(roots[time.frame], roots[time.nextFrame()], time.phase);
    }

    /// THE REFERENCE's ROOT AT THE CLOCK `clock`, PLACED: clip `clip_index`'s root where the clock's playhead stands
    /// (`clipRootAt`) under its placement - what `referenceOfClock` gives the root's body, without the other bodies.
    /// Not through a blend.
    pub fn referenceRootAt(
        self: *const Fleet,
        clip_index: usize,
        clock: rbt.ReferenceClock,
    ) rbt.Pose {
        assertf(!clock.blend.isBlending(), @src(), "a reference's root alone through a blend", .{});
        return clock.placement.placePose(self.clipRootAt(clip_index, clock.head));
    }

    /// THE REFERENCE TAKES CHARACTER `env`'s PUSH TOO: moved along the floor the way the push went, as far as a body
    /// that absorbs it over `absorb_seconds` has gone `seconds_ahead` from now - v tau (1 - e^(-t / tau)) in all, a
    /// third of a metre for 1 m/s over a third of a second, a metre for 3 - its heading, its clock and its motion as
    /// they were. A pushed character is then held to a stumble a body can make, not to a spot on the floor it was
    /// driven off: a reference left where it was ends the episode of any push past 1.5 m/s at half a metre, and one
    /// brought under its character wherever it went taught it to stand anyhow (Dec 21: T a decision flat at 2.5 over
    /// 160 rounds, or down to 1.8, where it rises to 3.0). Between chunks alone, for a learner that reads a chunk's
    /// target once. Returns whether it was moved.
    pub fn slideWithPush(
        self: *Fleet,
        env: usize,
        absorb_seconds: f32,
        seconds_ahead: f32,
    ) bool {
        const was_pushed: bool = self.decisions_since_push[env] != maxInt(u32);
        const slid_before: f32 = self.push_slid[env];
        const whole_enough: f32 = 0.995;
        if (!was_pushed or slid_before >= whole_enough) {
            return false;
        }
        const decision_seconds: f32 = _f32(self.options.decide_every) * self.m.opt.timestep;
        const seconds: f32 = _f32(self.decisions_since_push[env]) * decision_seconds + seconds_ahead;
        const slid: f32 = 1 - exp(-seconds / absorb_seconds);
        const further: f32 = absorb_seconds * (slid - slid_before);
        self.push_slid[env] = slid;
        self.placements[env].offset_x += further * self.push_velocities[env][0];
        self.placements[env].offset_y += further * self.push_velocities[env][1];
        return true;
    }

    /// The blends as a decision draws them (`rbt.drawBlend`), in physics steps and frames: a blend's steps; the most
    /// its root may rise or fall, as a skip's; and the frames its arriving moment must leave after it - the blend's at
    /// the fastest speed, and two decisions.
    pub fn blendSettings(self: *const Fleet) rbt.BlendSettings {
        const blends: ReferenceBlends = self.options.blends;
        const step_seconds: f32 = self.m.opt.timestep;
        const steps: u32 = @max(stepsIn(blends.seconds, step_seconds), 1);
        const blend_frames: u32 = rbt.framesReadAhead(steps, self.options.reference_speed_range);
        const settings: rbt.BlendSettings = .{
            .rate_per_second = blends.rate_per_second,
            .steps = steps,
            .root_height_most = 0.5 * self.options.task.termination.root_height,
            .frames_kept_after = blend_frames + 2 * self.options.decide_every,
            .across_clips = blends.across_clips,
        };
        return settings;
    }

    /// The blends as a decision draws them: their settings, begun with the pushes (`rbt.BlendRule`).
    pub fn blendRule(self: *const Fleet) rbt.BlendRule {
        const rule: rbt.BlendRule = .{
            .has_begun = self.pushesHaveBegun(),
            .blends = self.blendSettings(),
            .decision_seconds = self.decisionSeconds(),
            .grace_steps = self.options.task.termination.grace_steps,
            .first_trained_clip = @intCast(self.options.first_trained_clip),
        };
        return rule;
    }

    /// CHARACTER `env`'s REFERENCE BLENDED INTO `frame` of clip `clip_index`, played at `speed`, over `steps` physics
    /// steps: the motion it plays now becomes the one it leaves, its trajectory frame the blend's first (its root's,
    /// where it is placed: `rbt.trajectoryOf`), and the arriving motion its clip and playhead.
    pub fn startBlend(
        self: *Fleet,
        env: usize,
        clip_index: usize,
        frame: u32,
        speed: f32,
        steps: u32,
    ) void {
        const leaving_clip: usize = self.clip_of[env];
        const leaving: rbt.ReferencePlayhead = self.playheads[env];
        const placed_root: rbt.Pose = self.placements[env].placePose(self.clipRootAt(leaving_clip, leaving));
        self.blends[env] = .{
            .leaving_clip = @intCast(leaving_clip),
            .leaving = leaving,
            .steps = steps,
            .trajectory = .ofFloorPose(rbt.trajectoryOf(placed_root)),
        };
        self.clip_of[env] = clip_index;
        self.placePlayhead(env, .{ .origin = frame, .speed = speed });
        self.blends_given += 1;
    }

    /// A BLEND FOR CHARACTER `env` AT DECISION `decision`, if one is drawn (`rbt.drawBlend`) and kept: its frame in its
    /// clip (`rbt.drawBlendFrame`), its root within reach (`rbt.blendKeepsTheRoot`), the motion it leaves lasting the
    /// blend, its speed its own (`rbt.drawBlendSpeed`).
    fn tryBlend(
        self: *Fleet,
        env: usize,
        decision: u32,
        rule: rbt.BlendRule,
        in_aftermath: bool,
    ) void {
        // A character on a way draws no blend: its reference is the way, and its home never blends. The draws are
        // keyed by the world and the decision, so a draw not made shifts no other.
        if (self.follows_way[env]) {
            return;
        }
        const world: u32 = @intCast(env);
        const clip_now: usize = self.clip_of[env];
        const drawn: rbt.DrawnBlend = rbt.drawBlend(
            rule,
            self.draw_seed,
            world,
            decision,
            self.steps[env],
            @intCast(clip_now),
            @intCast(self.trainedClipEnd()),
            self.watched_push_left[env],
            in_aftermath,
            self.blends[env].isBlending(),
        );
        if (!drawn.is_blended) {
            return;
        }
        const arriving_frames: u32 = @intCast(self.clips[drawn.clip].frame_count);
        const kept_after: u32 = rule.blends.frames_kept_after;
        const placed: rbt.DrawnBlend =
            rbt.drawBlendFrame(drawn, self.draw_seed, world, decision, arriving_frames, kept_after);
        if (!placed.is_blended) {
            return;
        }
        const frame: u32 = placed.frame;
        const head: rbt.ReferencePlayhead = self.playheads[env];
        const leaving_last: u32 = @intCast(self.clips[clip_now].frame_count - 1);
        if (head.reachesPast(rule.blends.steps, leaving_last)) {
            return;
        }
        const root_now: rbt.Pose = self.clipRootAt(clip_now, head);
        const root_then: rbt.Pose = self.clipRootAt(drawn.clip, .{ .origin = frame });
        if (!rbt.blendKeepsTheRoot(rule.blends, root_now.pos[2], root_then.pos[2])) {
            return;
        }
        const speed: f32 = rbt.drawBlendSpeed(self.draw_seed, world, decision, self.options.reference_speed_range);
        self.startBlend(env, drawn.clip, frame, speed, rule.blends.steps);
    }

    /// CHARACTER `env`'s PLAYHEAD SET, and the clip time it reads with it (`frame`, `phase`) - the one way a
    /// character's reference moves: a start, a physics step, a skip, or a check placing it.
    pub fn placePlayhead(self: *Fleet, env: usize, head: rbt.ReferencePlayhead) void {
        const clip: *const dance.Clip = self.clips[self.clip_of[env]];
        const last_frame: u32 = @intCast(clip.frame_count - 1);
        const time: rbt.ClipTime = head.clipTime(last_frame);
        self.playheads[env] = head;
        self.frame[env] = time.frame;
        self.phase[env] = time.phase;
    }

    /// Character `env`'s reference placed at `frame` of its clip, at the speed it plays at, its steps begun again - a
    /// caller putting a character on its reference by hand, as a viewer or a check does.
    pub fn placeReferenceAt(self: *Fleet, env: usize, frame: u32) void {
        const speed: f32 = self.playheads[env].speed;
        self.placePlayhead(env, .{ .origin = frame, .speed = speed });
    }

    /// Where character `env`'s reference stands in its clip (`placePlayhead`'s frame and phase).
    pub fn clipTimeOf(self: *const Fleet, env: usize) rbt.ClipTime {
        return .{ .frame = self.frame[env], .phase = self.phase[env] };
    }

    /// One PHYSICS STEP for every character, `decision_steps_taken` of the decision's physics steps behind it (a pose
    /// command's ramp reads them: `driveOnce`), in tasks when the fleet has threads (`Options.physics_threads`) - each
    /// task touches only its character's own data, world and bridge, and its own scratch - and checked LOUDLY: a
    /// collision world that quietly stops working leaves a character quietly falling through the floor, which is
    /// exactly the failure this coupling was added for.
    fn physicsStep(self: *Fleet, actions: []const f32, decision_steps_taken: u32) void {
        self.driveEveryCharacter(actions, decision_steps_taken);
        for (self.drive_failed[0..self.options.envs], 0..) |failed, env| {
            if (failed) {
                assertUnreachable(@src(), "the collision world failed mid-step: character {d}", .{env});
            }
        }
    }

    /// One DECISION for every environment: record, drive the physics (`Options.decide_every` physics steps, the targets
    /// held), measure, and start again where needed. `actions` is `envs * action_width` long, each in [-1, 1].
    /// Returns the mean reward.
    pub fn step(self: *Fleet, actions: []const f32) f32 {
        const size: usize = self.action_width;
        // This decision's number: the counter of its pushes' draws (`rbt.drawWord`).
        self.decision_number +%= 1;
        const decision: u32 = self.decision_number;
        // The pushes as this decision draws them: the top where the training clock and the brake have brought it; the
        // reference's skips beside them.
        const push_rule: rbt.PushRule = self.pushRule();
        const skip_rule: rbt.SkipRule = self.skipRule();
        const blend_rule: rbt.BlendRule = self.blendRule();
        assertf(actions.len == self.options.envs * size, @src(), "actions are {d} long, want {d}", .{
            actions.len,
            self.options.envs * size,
        });
        var reward_total: f32 = 0.0;
        // Each character's effort counted afresh for this decision.
        @memset(self.effort_sums, .{});
        @memset(self.body_efforts, .{});
        @memset(self.helped_shares, 0);
        @memset(self.helped_turns, 0);
        // Every character's state recorded, in order.
        for (0..self.options.envs) |env| {
            const d: *rbt.Data = &self.data[env];
            const action: []const f32 = actions[env * size ..][0..size];
            const at: u32 = self.frame[env];
            // Where the decision begins, kept as it begins and not as the one before ended: whatever put the character
            // here - a step, a start, a body it was given - this is where it is.
            if (self.options.keeps_path) {
                const slot: usize = self.steps[env] % decisions_kept_behind;
                self.places_behind[env * decisions_kept_behind + slot] = self.placeNow(env);
            }

            // Record the state the action was taken FROM, so a window reads as
            // (state, action) -> the next record's state.
            // And how far into its episode this step is, which is what says what was being applied before it.
            self.replay.appendStep(
                env,
                d.joint_positions,
                d.joint_velocities,
                action,
                .{
                    .clip = @intCast(self.clip_of[env]),
                    .frame = at,
                    .playhead = self.playheads[env],
                    .placement = self.placements[env],
                    .blend = self.blends[env],
                },
                self.segment[env],
                self.steps[env],
                self.aftermath_steps_left[env] > 0,
            );
            // The decision's record, where the fleet keeps one (`StepRecording`): the action given, the frame time.
            if (self.recording) |recording| {
                const record: *DecisionRecord = &recording.records[env];
                @memcpy(record.given, action);
                record.frame_time = self.clips[self.clip_of[env]].frame_time;
            }
        }
        // THE CLOCK (`Options.decide_every`): the decision's action given for each of its physics steps, every
        // character's reference advancing a frame after each but the last, so the servo follows the moving reference
        // within the decision; the last physics step is the one measured below, its frame counted with the decision's.
        // Each step is told how many of the decision's came before it, where a pose command's ramp stands. With a clock
        // of 1 the loop never runs.
        // The physics steps are driven toward the actions given - or, commanded from the body's own pose, toward each
        // added to the pose its character stands in now (`askedActions`); the action rate reads the given.
        const asked: []const f32 = self.askedActions(actions);
        const physics_steps: u32 = self.options.decide_every;
        var physics_step: u32 = 1;
        while (physics_step < physics_steps) : (physics_step += 1) {
            self.physicsStep(asked, physics_step - 1);
            for (0..self.options.envs) |env| {
                self.advanceReferenceFrame(env);
            }
        }
        self.physicsStep(asked, physics_steps - 1);
        for (0..self.options.envs) |env| {
            const clip: *const dance.Clip = self.clips[self.clip_of[env]];
            const d: *rbt.Data = &self.data[env];
            self.advanceReferenceFrame(env);
            self.steps[env] += 1;
            self.steps_total += 1;
            self.decisions_since_push[env] +|= 1;
            stateOf(self.m, d, &self.sim_state);
            self.referenceAt(clip, env);
            self.readOverGround(env, &self.sim_state);
            self.readOverGround(env, &self.reference.state);
            // The decision's end kept for its backward, before any restart replaces the state (`StepRecording`), where
            // the recording measures it.
            if (self.recording) |recording| {
                if (recording.measures_decision_end) {
                    self.keepDecisionEnd(env, recording);
                }
            }
            // The quality before the feet are exempted from contact: their lowest points are what it reads.
            self.quality[env] = .{};
            if (self.options.measures_quality) {
                const quality_rule: QualityRule = .{};
                var quality: QualityStep =
                    measureQuality(self.sim_state, self.reference.state, self.root, self.contact_exempt, quality_rule);
                quality.joint_error = jointError(self.m, d.joint_positions, self.reference.data.joint_positions);
                self.quality[env] = quality;
            }
            exemptFromContact(&self.sim_state, self.contact_exempt);
            const sim: State = self.sim_state;
            const reference: State = self.reference.state;
            const err: TrackingError = trackingErrorWithHead(sim, reference, self.root, self.head, self.root_up);
            const earned: f32 = reward(err, self.options.task.weights);
            self.rewards[env] = earned;
            self.super_mimic_rewards[env] = self.superMimicReward(env, actions, sim);
            self.dones[env] = false;
            self.went_on[env] = false;
            reward_total += earned;
            // HOME. The rewards above are the reference's - on a way, how well the way is followed. The episode's
            // rule below - is the reference lost, is it held again, has the character fallen - and the gap the
            // return's potential is made of are read against home: the reference itself for a character that follows
            // no way, the reference it left for one that does.
            var home: State = reference;
            var err_from_home: TrackingError = err;
            if (self.follows_way[env]) {
                self.homeReferenceAt(env);
                home = self.home_reference.state;
                err_from_home = trackingErrorWithHead(sim, home, self.root, self.head, self.root_up);
            }
            self.return_gaps[env] = self.gapFromHome(sim, home);

            // The episode judged by robot.zig's one rule (`rbt.judgeEpisode`), the device's too: grace, failure,
            // aftermath, return, end - the fleet's counters carried in and out of it.
            var counters: rbt.EpisodeCounters = .{
                .steps = self.steps[env],
                .aftermath_steps_left = self.aftermath_steps_left[env],
                .return_streak = self.return_streaks[env],
                .steps_since_loss = self.steps_since_loss[env],
            };
            const rules: rbt.EpisodeRules = .{
                .grace_steps = self.options.task.termination.grace_steps,
                .aftermath_steps = self.options.aftermath_steps,
                .return_steps = self.options.return_steps,
                .max_steps = self.options.max_steps,
                .keeps_aftermath = self.keepsAftermath(env),
            };
            // Over when another decision would run home past its clip's last frame
            // (`rbt.ReferencePlayhead.reachesPast`): a way's own clip running out ends nothing.
            const home_clip: *const dance.Clip = self.clips[self.homeClipOf(env)];
            const home_last_frame: u32 = @intCast(home_clip.frame_count - 1);
            const home_playhead: rbt.ReferencePlayhead = self.homeClockOf(env).head;
            const clip_over: bool = home_playhead.reachesPast(physics_steps, home_last_frame);
            const limits: Termination = self.options.task.termination;
            const verdict: rbt.EpisodeVerdict = rbt.judgeEpisode(&counters, rules, err_from_home, limits, clip_over);
            // THE TASK's OWN LIMITS, WATCHED BESIDE THE RULE (`own_limits`): whether this decision is outside them,
            // asked as the rule is asked - past the grace, a broken character always (`rbt.outsideLimits`). Where the
            // rule is the task's own limits the two agree outside an aftermath; where it is SuperMimic's fall, this is
            // the reference lost however long the character stays up.
            const steps_now: u32 = self.steps[env];
            const outside: bool = rbt.outsideLimits(err_from_home, self.own_limits, steps_now, rules.grace_steps);
            self.outside_own_limits[env] = outside;
            // SUPERMIMIC's FALL, WATCHED BESIDE THE RULE (`fall_limits`), asked the same way: where the rule is the
            // fall the two agree outside an aftermath; where it is the task's own limits, this tells a character that
            // lost the reference and went down from one that drifted and stayed up.
            const past_fall: bool = rbt.outsideLimits(err_from_home, self.fall_limits, steps_now, rules.grace_steps);
            self.fallen[env] = past_fall;
            self.aftermath_steps_left[env] = counters.aftermath_steps_left;
            self.return_streaks[env] = counters.return_streak;
            self.steps_since_loss[env] = counters.steps_since_loss;
            self.in_aftermath[env] = verdict.in_aftermath;
            self.returned[env] = verdict.returned;
            if (verdict.returned) {
                self.returns += 1;
                self.return_steps_sum += verdict.return_length;
                self.noteReturnOf(env);
            }
            // A watched push, after the judgement (`rbt.settleWatchedPush`): one that ends counted is the brake's.
            const watched_end: rbt.WatchedPushEnd = rbt.settleWatchedPush(&self.watched_push_left[env], verdict);
            const lost_on_its_feet: bool = watched_end == .failed and !past_fall;
            const says_nothing: bool = self.options.brake_counts_falls and lost_on_its_feet;
            if (watched_end.isCounted() and !says_nothing) {
                self.noteWatchedPush(watched_end.cameBack());
            }
            const lost: bool = verdict.lost;
            // An episode ends only where ended episodes restart (`Options.restarts_episodes`): a viewer's character
            // lives on, its losses still counted.
            const finished: bool = verdict.finished and self.options.restarts_episodes;
            const was_in_aftermath: bool = verdict.in_aftermath;
            const aftermath_begins: bool = verdict.aftermath_begins;
            const ends_at_loss: bool = verdict.ends_at_loss;
            const capped: bool = verdict.capped;
            // The failure is the step the reference was lost, whether the episode ends there or lives on.
            self.failures[env] = lost;
            // The curriculum's episode return: this decision's SuperMimic reward, discounted from the episode's start.
            if (self.bins_start.len > 0) {
                const curriculum: ResetCurriculum = self.options.curriculum;
                const reward_now: f32 = self.super_mimic_rewards[env];
                self.episode_discounted_returns[env] += self.episode_discount_powers[env] * reward_now;
                self.episode_discount_powers[env] *= curriculum.discount;
                self.episode_reward_sums[env] += reward_now;
                self.episode_decisions[env] += 1;
            }
            if (lost) {
                self.failed += 1;
                if (self.options.slots) {
                    self.keepSlotLoss(env);
                }
            }
            if (finished) {
                self.episodes += 1;
                self.dones[env] = true;
                self.went_on[env] = self.goes_on[env] and ends_at_loss and !past_fall;
                // Why it ended, and where - before `restart` replaces the state just measured. An episode that ends
                // during its aftermath - by its end, the cap or the clip - ended because its reference was lost.
                const ended_in_aftermath: bool = was_in_aftermath or aftermath_begins;
                self.ends[env] = if (ends_at_loss)
                    .lost
                else if (ended_in_aftermath)
                    .aftermath
                else if (capped)
                    .cap
                else
                    .clip_end;
                self.terminal[env].copyFrom(self.sim_state);
                // Where it ended is where its home stood: the moment the episode was judged against.
                self.terminal_frame[env] = home_playhead.clipTime(home_last_frame).frame;
                self.terminal_clip[env] = self.homeClipOf(env);
                // The finished episode into its start bin: a failure, unless it was cut short at the cap - and counted
                // in the bin it ended in, for the starts before recent failures.
                if (self.bins_start.len > 0) {
                    const ended_by_failure: bool = rbt.episodeEndedByFailure(capped, ends_at_loss, was_in_aftermath);
                    self.foldEpisodeIntoStartBin(env, ended_by_failure);
                    self.countEndingInBin(env, ended_by_failure);
                }
                self.ended_this_decision[env] = true;
                continue;
            }
            // A push from outside (`Pushes`): on the schedule, or at a random moment - robot.zig's one rule
            // (`rbt.drawPush`), the device's too.
            //
            // The random moments are a POISSON PROCESS of `rate_per_second`, made one step at a time: each step pushes
            // with probability rate x dt, independently of every other step. Over a second that is about `rate`
            // pushes, with the gaps between them exponentially distributed - no rhythm a policy could learn to expect.
            // (A Bernoulli draw per step is the Poisson process exactly in the limit of small rate x dt; at 60 Hz and a
            // push every few seconds, rate x dt is below 0.01, and two pushes in one step never matter.)
            const push_world: u32 = @intCast(env);
            const still_in_aftermath: bool = self.aftermath_steps_left[env] > 0;
            const drawn: rbt.DrawnPush = rbt.drawPush(
                push_rule,
                self.draw_seed,
                push_world,
                decision,
                self.steps[env],
                self.watched_push_left[env],
                still_in_aftermath,
            );
            if (drawn.is_pushed) {
                self.push(env, drawn.speed, drawn.direction_rad);
                self.pushes_given += 1;
                self.push_speed_sum += drawn.speed;
                self.watched_push_left[env] = drawn.watch_decisions;
                continue;
            }
            // A character blending takes no skip, nor another blend.
            if (self.blends[env].isBlending()) {
                continue;
            }
            // A skip of the reference (`ReferenceSkips`), for a character not pushed at this decision - robot.zig's
            // one rule (`rbt.drawSkip`), the device's too - kept where the root stays within reach; and where none is
            // given, a blend (`tryBlend`).
            const frame_now: u32 = self.frame[env];
            const skip: rbt.DrawnSkip = rbt.drawSkip(
                skip_rule,
                self.draw_seed,
                push_world,
                decision,
                self.steps[env],
                frame_now,
                @intCast(clip.frame_count),
                self.watched_push_left[env],
                still_in_aftermath,
            );
            if (!skip.is_skipped) {
                self.tryBlend(env, decision, blend_rule, still_in_aftermath);
                continue;
            }
            const root_height_now: f32 = self.clipRootHeight(clip, frame_now);
            const root_height_then: f32 = self.clipRootHeight(clip, skip.to_frame);
            if (!rbt.skipKeepsTheRoot(skip_rule.skips, root_height_now, root_height_then)) {
                self.tryBlend(env, decision, blend_rule, still_in_aftermath);
                continue;
            }
            // The playhead begun again at the skip's frame, at its speed: a skip lands on a frame, its phase 0.
            self.placePlayhead(env, .{ .origin = skip.to_frame, .speed = self.playheads[env].speed });
            self.skips_given += 1;
            self.skip_frames_sum += if (skip.goes_back) frame_now - skip.to_frame else skip.to_frame - frame_now;
        }
        // EVERY ENDED EPISODE RESTARTS TOGETHER, once all are folded into their start bins (`restartEnded`).
        self.restartEnded();
        self.last_reward = reward_total / _f32(self.options.envs);
        return self.last_reward;
    }
};

/// ONE CHARACTER's PHYSICS APART FROM THE FLEET: its data, a collision world and the bridge between them - made as
/// `Fleet.init` makes each character's - its physics-rate filter's state, the action its decisions are given and its
/// effort. A LOOK-AHEAD's COPY (src/notes/dynaflow_plan.md 5.8): DynaFlow+'s sampler puts it where a character stands
/// (`take`), rolls the chunk its policy proposes on it a decision at a time (`decide`) and reads where the chunk led,
/// the fleet's own character never touched - a look-ahead costs the fleet nothing. On the robot's floor
/// (`Task.contacts`: contacts made from the pose alone) the copy steps exactly as the character would; on the
/// collision world its first step places the bodies where the fleet's would sweep them from where they last were
/// (`robot_physics.Bridge.teleported`). Memory: the arena's; the bridge holds the data and the world by address, so
/// the copy's parts stay where `init` makes them.
pub const CharacterApart = struct {
    data: *rbt.Data,
    world: *zimrphysics.World,
    bridge: *robot_physics.Bridge,
    /// A character's state on its way into the copy (`take`).
    passing: rbt.State,
    /// The physics-rate filter's state (`Fleet.applied_actions`'s row), and the action given at the copy's last
    /// decision (the decision-rate filter's state, which `decide` blends the next choice into).
    applied: []f32,
    given: []f32,
    /// What the copy's decision is driven toward where it is not the given (`Fleet.askedAction`).
    asked: []f32,
    effort: rbt.EffortSums = .{},
    /// The character's own place on the land (`Fleet.ground_places`).
    place: robot_ground.Place = .{},
    /// Whose copy it is (`take`): as he is taken along, so is it (`Help.of`).
    character: usize = 0,
    /// THE SCRATCH ITS PHYSICS STEPS WORK IN: null, the fleet's first. A copy that decides on a thread, beside others
    /// on theirs, is given its thread's own (`Fleet.drive_scratches`) - and is made in an arena of its own.
    drive: ?*DriveScratch = null,

    pub fn init(arena: Allocator, fleet: *const Fleet) !CharacterApart {
        const m: *const rbt.Model = fleet.m;
        const data: *rbt.Data = try arena.create(rbt.Data);
        data.* = try rbt.Data.init(arena, m);
        const world: *zimrphysics.World = try arena.create(zimrphysics.World);
        world.* = try Fleet.floorWorld(arena, fleet.options.task.floor_friction);
        const bridge: *robot_physics.Bridge = try arena.create(robot_physics.Bridge);
        bridge.* = try robot_physics.Bridge.init(arena, world, m, data, 256);
        bridge.listen(world);
        const apart: CharacterApart = .{
            .data = data,
            .world = world,
            .bridge = bridge,
            .passing = try rbt.State.init(arena, m),
            .applied = try arena.alloc(f32, fleet.action_width),
            .given = try arena.alloc(f32, fleet.action_width),
            .asked = try arena.alloc(f32, fleet.action_width),
        };
        return apart;
    }

    /// THE COPY PUT WHERE CHARACTER `env` OF `fleet` STANDS: its state (`rbt.State`, Newton's warm start with it), its
    /// physics-rate filter's state, `given_before` - the action given at its decision before - and its effort at
    /// nothing. A restore is a teleport: the copy's bodies are placed, not swept from where its last look-ahead left
    /// them; its first step makes the data current (`applyServo`).
    pub fn take(
        apart: *CharacterApart,
        fleet: *const Fleet,
        env: usize,
        given_before: []const f32,
    ) void {
        const width: usize = fleet.action_width;
        apart.passing.save(&fleet.data[env]);
        apart.passing.restore(apart.data);
        @memcpy(apart.applied, fleet.applied_actions[env * width ..][0..width]);
        @memcpy(apart.given, given_before);
        apart.effort = .{};
        apart.place = fleet.ground_places[env];
        apart.character = env;
    }

    /// ONE DECISION OF THE COPY, as the fleet's step runs a character's (`Fleet.step`, `Fleet.decideRecorded`):
    /// `chosen` blended into the action given at the copy's decision before, at the decision's shares
    /// (`rbt.givenAtDecision`), then the decision's physics steps (`Options.decide_every`), each the fleet's own
    /// `driveOnce` aimed from `clock`, the clock carried a step after each (`Fleet.clockCarried`) - clip `clip_index`
    /// the motion it plays. No reward, no episode's end, no push, no hand. Returns the clock where the decision leaves
    /// it. Works in one of the fleet's drive scratches (`drive`): never while the fleet's physics steps.
    pub fn decide(
        apart: *CharacterApart,
        fleet: *Fleet,
        clip_index: usize,
        clock: rbt.ReferenceClock,
        chosen: []const f32,
        shares: DecisionShares,
    ) !rbt.ReferenceClock {
        const joint_numbers: usize = actionSize(fleet.m);
        for (apart.given, chosen, 0..) |*given, choice, number| {
            given.* = rbt.givenAtDecision(choice, given.*, shares.of(number, joint_numbers));
        }
        const clip: *const dance.Clip = fleet.clips[clip_index];
        const drive: *DriveScratch = apart.drive orelse &fleet.drive_scratches[0];
        const asked: []const f32 = fleet.askedAction(apart.data, apart.given, apart.asked);
        var carried: rbt.ReferenceClock = clock;
        for (0..fleet.options.decide_every) |physics_step| {
            const steps_taken: u32 = @intCast(physics_step);
            try fleet.driveOnce(
                apart.data,
                apart.world,
                apart.bridge,
                apart.place,
                clip,
                fleet.aimAt(carried),
                asked,
                apart.applied,
                steps_taken,
                &apart.effort,
                drive,
                null,
                fleet.options.task.help.of(apart.character),
            );
            carried = fleet.clockCarried(clip_index, carried, 1);
        }
        return carried;
    }
};

// -- The world model: what it is asked, what it answers, and how well. --

// ------------------------------------------------------------------------------------------------------------------
// A WORLD MODEL's ROWS AND ITS DRIFT: the servo's targets, a state and an acceleration written for a network, and how
// far a predicted motion drifts from the simulated one (`measureDrift`).
// ------------------------------------------------------------------------------------------------------------------

/// How the servo's targets are written for a network: two numbers a hinge, six a ball.
///
/// A hinge angle goes in as (sin, cos) rather than as the angle, and a ball as its two axes, for
/// the same reason rotations are two axes everywhere else here - a number that wraps, or a
/// quaternion that can be negated, is a discontinuous thing to learn from. The free root has no
/// targets: nothing actuates it.
pub fn targetSize(m: *const rbt.Model) usize {
    var size: usize = 0;
    for (0..m.joint_count) |j| {
        size += switch (m.joint_type[j]) {
            .free => 0,
            .ball => 6,
            .hinge, .slide => 2,
        };
    }
    return size;
}

pub fn encodeTargets(m: *const rbt.Model, targets: []const f32, out: []f32) void {
    assertf(out.len == targetSize(m), @src(), "targets encode to {d} numbers, got {d}", .{ targetSize(m), out.len });
    var at: usize = 0;
    for (0..m.joint_count) |j| {
        const q: usize = m.joint_first_coordinate[j];
        switch (m.joint_type[j]) {
            .free => {},
            .ball => {
                const axes: [6]f32 = twoAxis(.{ targets[q], targets[q + 1], targets[q + 2], targets[q + 3] });
                @memcpy(out[at..][0..6], &axes);
                at += 6;
            },
            .hinge, .slide => {
                out[at] = @sin(targets[q]);
                out[at + 1] = @cos(targets[q]);
                at += 2;
            },
        }
    }
}

/// What a world model sees: the character in its own frame, and what the servo has been told to
/// reach for.
///
/// Not the servo's ERROR, tempting as that is - the error depends on the state, and during a
/// rollout the state is the model's own guess, so feeding the error would quietly mix the model's
/// drift into its input. The targets are known for the whole window whatever the model predicts.
pub fn worldInputSize(m: *const rbt.Model) usize {
    return localSize(m.body_count) + targetSize(m);
}

pub fn encodeWorldInput(
    m: *const rbt.Model,
    state: State,
    root: usize,
    targets: []const f32,
    out: []f32,
) void {
    const split: usize = localSize(m.body_count);
    assertf(out.len == worldInputSize(m), @src(), "world input is {d} numbers, got {d}", .{
        worldInputSize(m),
        out.len,
    });
    local(state, root, out[0..split]);
    encodeTargets(m, targets, out[split..]);
}

/// What it answers: every body's linear and angular acceleration, in the ROOT's frame and divided
/// by `acceleration_scale`.
///
/// In the root's frame because that is where the rest of the representation lives, and divided
/// because a network whose outputs sit near one learns faster than a network asked to produce a
/// hundred - the same reason the cartpole's world model divides by ten. A humanoid's bodies see
/// about ten g in a hard landing, so thirty is a scale that keeps ordinary motion inside one.
pub const acceleration_scale: f32 = 30.0;

pub fn worldOutputSize(m: *const rbt.Model) usize {
    return (m.body_count - 1) * 6;
}

/// World-frame accelerations into the model's units.
pub fn encodeAccelerations(
    state: State,
    root: usize,
    linear: []const Vec,
    angular: []const Vec,
    out: []f32,
) void {
    const to_local: Quat = conjugate(state.rotations[root]);
    var at: usize = 0;
    for (1..state.bodies()) |b| {
        writeVec(out, &at, rotate(to_local, linear[b]) * splat(1.0 / acceleration_scale));
    }
    for (1..state.bodies()) |b| {
        writeVec(out, &at, rotate(to_local, angular[b]) * splat(1.0 / acceleration_scale));
    }
}

/// And back out, into the world, ready for `integrate`.
pub fn decodeAccelerations(
    state: State,
    root: usize,
    in: []const f32,
    linear: []Vec,
    angular: []Vec,
) void {
    const to_world: Quat = state.rotations[root];
    const bodies: usize = state.bodies();
    linear[0] = vec_zero;
    angular[0] = vec_zero;
    for (1..bodies) |b| {
        const at: usize = (b - 1) * 3;
        linear[b] = rotate(to_world, vec(in[at], in[at + 1], in[at + 2])) * splat(acceleration_scale);
    }
    const half: usize = (bodies - 1) * 3;
    for (1..bodies) |b| {
        const at: usize = half + (b - 1) * 3;
        angular[b] = rotate(to_world, vec(in[at], in[at + 1], in[at + 2])) * splat(acceleration_scale);
    }
}

/// Anything that can answer the world model's question, so that the same harness can measure a
/// network, an oracle, or a baseline that barely thinks at all.
pub const Predictor = struct {
    context: *anyopaque,
    call: *const fn (context: *anyopaque, input: []const f32, out: []f32) void,

    pub fn predict(self: Predictor, input: []const f32, out: []f32) void {
        self.call(self.context, input, out);
    }
};

/// How far a predictor's rollout has drifted after each number of steps.
pub const Drift = struct {
    /// Mean over bodies and windows of the distance to where the simulator actually was (metres).
    position: []f32,
    /// The same for orientation (radians).
    rotation: []f32,
    /// And the POSE: each body's distance from where the simulator had it, measured in each
    /// character's own root frame (`TrackingError.pose_position`) - what a tracking policy is
    /// scored on, and the quantity a model predicting root-frame features is compared by.
    pose: []f32,
    /// How many rollouts went into it.
    windows: usize,
};

/// Where a rollout's accelerations come from.
///
/// The two reference sources live here rather than behind `Predictor` because neither is a model:
/// both are properties of the RECORD, and a harness that cannot measure them cannot be trusted to
/// measure a network either.
///
///   * `oracle` - the accelerations the simulator actually produced at each step. Its drift is the
///     floor: whatever an explicit integrator costs, nothing can do better.
///   * `hold_first` - the window's first real acceleration, held for the whole rollout. A model
///     that cannot beat this has learned nothing about how a humanoid moves.
pub const Source = union(enum) {
    learned: Predictor,
    oracle,
    hold_first,
};

/// Roll a source forward through recorded windows and measure how fast it drifts.
///
/// This is the diagnostic that says whether a world model is worth training a policy through: a
/// model that is excellent for one step and hopeless by eight is no use to a policy unrolled for
/// thirty-two. Each rollout starts on a recorded state, then feeds the model its OWN predictions
/// while the targets come from the record - which is exactly how it will be used.
///
/// `steps` is the horizon; `drift.position[k]` is the error after k + 1 steps.
pub fn measureDrift(
    gpa: Allocator,
    fleet: *Fleet,
    source: Source,
    draws: usize,
    steps: usize,
    random: Random,
) !Drift {
    const m: *rbt.Model = fleet.m;
    const position: []f32 = try gpa.alloc(f32, steps);
    errdefer gpa.free(position);
    const rotation: []f32 = try gpa.alloc(f32, steps);
    errdefer gpa.free(rotation);
    const pose: []f32 = try gpa.alloc(f32, steps);
    errdefer gpa.free(pose);
    @memset(position, 0.0);
    @memset(rotation, 0.0);
    @memset(pose, 0.0);

    var predicted: State = try .init(gpa, m.body_count);
    defer predicted.deinit(gpa);
    var actual: State = try .init(gpa, m.body_count);
    defer actual.deinit(gpa);
    const input: []f32 = try gpa.alloc(f32, worldInputSize(m));
    defer gpa.free(input);
    const output: []f32 = try gpa.alloc(f32, worldOutputSize(m));
    defer gpa.free(output);
    const linear: []Vec = try gpa.alloc(Vec, m.body_count);
    defer gpa.free(linear);
    const angular: []Vec = try gpa.alloc(Vec, m.body_count);
    defer gpa.free(angular);
    const targets: []f32 = try gpa.alloc(f32, m.coordinate_count);
    defer gpa.free(targets);
    const scratch: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(scratch);
    var scratch_data: rbt.Data = try .init(gpa, m);
    defer scratch_data.deinit();

    var held: State = try .init(gpa, m.body_count);
    defer held.deinit(gpa);
    const held_linear: []Vec = try gpa.alloc(Vec, m.body_count);
    defer gpa.free(held_linear);
    const held_angular: []Vec = try gpa.alloc(Vec, m.body_count);
    defer gpa.free(held_angular);
    const dt: f32 = m.opt.timestep;

    var windows: usize = 0;
    for (0..draws) |_| {
        const window: Replay.Window = fleet.replay.sampleWindow(random, steps) orelse continue;
        windows += 1;
        fleet.stateAt(window.env, window.first, &scratch_data, &predicted);
        if (source == .hold_first) {
            // The window's first real transition, kept for the whole rollout.
            fleet.stateAt(window.env, window.first + 1, &scratch_data, &held);
            accelerationsBetween(predicted, held, dt, held_linear, held_angular);
        }
        for (0..steps) |k| {
            const index: u64 = window.first + k;
            switch (source) {
                .learned => |predictor| {
                    fleet.targetsAt(window.env, index, scratch, targets);
                    encodeWorldInput(m, predicted, fleet.root, targets, input);
                    predictor.predict(input, output);
                    decodeAccelerations(predicted, fleet.root, output, linear, angular);
                },
                .oracle => {
                    // What the simulator did between these two records, in the world - the floor.
                    fleet.stateAt(window.env, index, &scratch_data, &held);
                    fleet.stateAt(window.env, index + 1, &scratch_data, &actual);
                    accelerationsBetween(held, actual, dt, linear, angular);
                },
                .hold_first => {
                    @memcpy(linear, held_linear);
                    @memcpy(angular, held_angular);
                },
            }
            integrate(&predicted, linear, angular, dt);
            fleet.stateAt(window.env, index + 1, &scratch_data, &actual);
            pose[k] += trackingError(predicted, actual, fleet.root).pose_position;
            for (1..m.body_count) |b| {
                position[k] += length3(predicted.positions[b] - actual.positions[b]) / _f32(m.body_count - 1);
                rotation[k] += angleBetween(predicted.rotations[b], actual.rotations[b]) / _f32(m.body_count - 1);
            }
        }
    }
    for (position, rotation, pose) |*p, *r, *q| {
        p.* /= _f32(@max(windows, 1));
        r.* /= _f32(@max(windows, 1));
        q.* /= _f32(@max(windows, 1));
    }
    return .{ .position = position, .rotation = rotation, .pose = pose, .windows = windows };
}

pub fn freeDrift(gpa: Allocator, drift: Drift) void {
    gpa.free(drift.position);
    gpa.free(drift.rotation);
    gpa.free(drift.pose);
}

// -- The checks. Everything above is a convention, and a convention is only worth what it can be
// caught getting wrong. --

const codecs = @import("codecs.zig");
const mjcf = @import("mjcf.zig");
const robot_mjcf = @import("robot_mjcf.zig");
/// The captures the tests retarget, as their baked takes, the stance they start from and the robot they go onto
/// (`test_assets` in build.zig) - the tests' alone: a program that reaches this file has no `assets` module, and needs
/// none, since it compiles no `test` block.
const assets = @import("assets");

/// A model and a place to put its state, for the tests below.
const Rig = struct {
    doc: codecs.xml.Document,
    robot: mjcf.Robot,
    imported: robot_mjcf.Imported,
    data: rbt.Data,

    fn init(rig: *Rig, gpa: Allocator, timestep: f32) !void {
        return rig.initAs(gpa, timestep, false);
    }

    /// `weld_root` bolts the root down by leaving the free joint out of the text, as the fixed-base
    /// rungs do.
    fn initAs(rig: *Rig, gpa: Allocator, timestep: f32, weld_root: bool) !void {
        const free_joint: []const u8 = "<freejoint name=\"root\"/>";
        const text: []const u8 = if (weld_root)
            try std.mem.replaceOwned(u8, gpa, assets.humanoid_flex2_xml.bytes(), free_joint, "")
        else
            assets.humanoid_flex2_xml.bytes();
        defer if (weld_root) gpa.free(@constCast(text));
        // whole-init-first: the whole struct first - defaults applied, every field named.
        rig.* = .{
            .doc = undefined,
            .robot = undefined,
            .imported = undefined,
            .data = undefined,
        };
        rig.doc = try codecs.xml.parse(gpa, text, null);
        errdefer rig.doc.deinit();
        rig.robot = try mjcf.readRobot(gpa, &rig.doc);
        errdefer rig.robot.deinit();
        var options: rbt.Options = .{ .timestep = timestep, .gravity = vec(0, 0, -9.81), .max_contacts = 256 };
        options.solver.algorithm = .newton;
        rig.imported = try robot_mjcf.build(gpa, &rig.robot, options);
        errdefer rig.imported.deinit();
        rig.data = try rbt.Data.init(gpa, &rig.imported.model);
    }

    fn deinit(rig: *Rig) void {
        rig.data.deinit();
        rig.imported.deinit();
        rig.robot.deinit();
        rig.doc.deinit();
    }

    fn model(rig: *Rig) *rbt.Model {
        return &rig.imported.model;
    }

    /// A pose and velocity that are nothing special: off the rest pose, moving, in the air.
    fn scatter(rig: *Rig, random: Random, reach: f32) void {
        const m: *rbt.Model = rig.model();
        const d: *rbt.Data = &rig.data;
        d.reset(m);
        var shift: [128]f32 = undefined;
        for (shift[0..m.dof_count], 0..) |*s, k| {
            s.* = reach * (2.0 * random.float(f32) - 1.0);
            d.joint_velocities[k] = reach * (2.0 * random.float(f32) - 1.0);
        }
        rbt.integratePos(m, d.joint_positions, shift[0..m.dof_count], 1.0);
        rbt.normalizeQuats(m, d.joint_positions);
        d.joint_positions[2] += 1.5; // up in the air, so nothing touches the floor
        d.stage = .stale;
        rbt.forward(m, d);
    }
};

// ------------------------------------------------------------------------------------------------------------------
// THE JUDGE: one way to say how good a controller is, used for every learner - fixed starts spread over a clip, the
// controller's MEAN action (no exploration), each start run until the task's rule loses the reference or the clip
// ends, and the servo alone on the same starts, in the same units, beside it.
// ------------------------------------------------------------------------------------------------------------------
//
// Why not the training fleet's own numbers: its starts are random, so two evaluations differ by where the starts
// happened to land, and a change that "helped" may only have drawn easier stretches. Here the starts are the same
// every time and nothing is random, so two calls give identical numbers - a difference between two runs is the
// controller's.

/// Whoever acts during a judgement: fill `actions` (one row of `actionSize` per environment) for the fleet's current
/// state - the controller's MEAN action, no exploration. A context pointer and a function, so any learner can be
/// judged without the judge knowing its type.
pub const Actor = struct {
    context: *anyopaque,
    act: *const fn (context: *anyopaque, fleet: *Fleet, actions: []f32) void,
};

/// What a judgement found. Every start's FIRST episode is counted, to its end. THE JUDGE's RULE is SuperMimic's
/// evaluation's (`judgeTask`): a judged episode ends when the character FALLS. The task's own limits are watched beside
/// it, and the first decision of each start's episode outside them counted - the reference lost, which a character can
/// do long before it falls, or without falling at all (`reference_losses`).
pub const Judgement = struct {
    starts: usize,
    /// Starts whose episode the judge's rule ended: the character fell.
    failures: usize,
    /// Starts that ran to the clip's end without falling - the clip COMPLETED, in SuperMimic's evaluation.
    reached_end: usize,
    /// Steps watched, over every start's episode: the sum, over the starts, of each first episode's length.
    watched_steps: usize,
    reward_sum: f64,
    frame_time: f32,
    /// SuperMimic's reward summed over every start's first episode (`Fleet.super_mimic_rewards`), and the steps the
    /// starts had available - each from its frame to the clip's end - which with a step's maximum make its normaliser
    /// (`superMimicNormalisedReturn`).
    super_mimic_return_sum: f64 = 0.0,
    super_mimic_available_steps: usize = 0,
    /// What the standard errors need beyond the sums above, a start's first episode lasting t steps and its failing
    /// counted f (1 when the rule ended it, else 0): the sum of every t squared, and the sum of t over the starts that
    /// failed (`meanTimeToFailureError`).
    tracked_steps_squares: f64 = 0.0,
    failed_starts_steps: f64 = 0.0,
    /// Per start, the share of the clip from its frame to the clip's end that it tracked before it fell (1 when it
    /// reached the end): their sum, and the sum of their squares (`meanTrackedShare`).
    tracked_share_sum: f64 = 0.0,
    tracked_share_squares: f64 = 0.0,
    /// The tracking quality over every start's first episode (`QualitySums`, BlinkMimic's measures).
    quality: QualitySums = .{},
    /// THE REFERENCE WATCHED BESIDE THE FALL: the starts whose episode had a decision outside the task's own limits
    /// (`Fleet.outside_own_limits`) - the reference lost by them, counted once a start - and the decisions watched with
    /// the reference kept: over every start, its episode's decisions up to and including the one it lost the
    /// reference at, or all of them where it never did (`meanTimeToReferenceLoss`).
    reference_losses: usize = 0,
    reference_kept_steps: usize = 0,

    /// Mean time to failure (seconds): the time watched per failure - the number that says how long a character
    /// stays up. With no failure at all it is the whole time watched: a lower bound.
    pub fn meanTimeToFailure(self: Judgement) f32 {
        const seconds: f32 = _f32(self.watched_steps) * self.frame_time;
        return seconds / _f32(@max(self.failures, 1));
    }

    /// MEAN TIME TO LOSING THE REFERENCE (seconds), by the task's own limits: the time watched with the reference
    /// kept, per loss of it - the time to failure's ratio, over the decisions before each start lost the reference
    /// rather than before it fell. A start whose episode ended at a fall it never lost the reference before adds its
    /// whole episode and no loss. With no loss at all it is the whole time kept: a lower bound.
    ///
    /// Worked: three starts of 90 decisions at 30 a second, the first losing the reference at its 30th decision and
    /// falling at its 60th, the second losing it at its 45th and running to the clip's end, the third never losing
    /// it: kept 30 + 45 + 90 = 165 decisions, two losses - 2.75 s; its time to failure 240 decisions over one fall,
    /// 8 s.
    pub fn meanTimeToReferenceLoss(self: Judgement) f32 {
        const seconds: f32 = _f32(self.reference_kept_steps) * self.frame_time;
        return seconds / _f32(@max(self.reference_losses, 1));
    }

    /// The STANDARD ERROR of the mean time to failure (seconds): how far the number would move between two
    /// judgements of the same controller on other starts, so that a difference between two runs can be told from
    /// noise. The mean time to failure is a RATIO of two sums over the starts - steps watched over failures, R =
    /// sum(t) / sum(f) - and its error is the delta method's for a ratio: with n starts and the mean failure f-bar,
    ///
    ///     se(R) = sqrt( sum((t - R f)^2) / (n - 1) ) / (sqrt(n) f-bar)
    ///
    /// the spread of what each start adds beyond the ratio, scaled to the mean. The sum expands to sum(t^2) -
    /// 2 R sum(t f) + R^2 sum(f) (f^2 is f), which the judgement keeps. Null with fewer than two starts or no failure:
    /// the mean time to failure is then only a lower bound.
    pub fn meanTimeToFailureError(self: Judgement) ?f32 {
        const start_count: f64 = _f64(self.starts);
        const failure_count: f64 = _f64(self.failures);
        if (self.starts < 2 or self.failures == 0) {
            return null;
        }
        const steps_sum: f64 = _f64(self.watched_steps);
        const ratio: f64 = steps_sum / failure_count;
        const squared_residual_sum: f64 = self.tracked_steps_squares - 2.0 * ratio * self.failed_starts_steps +
            ratio * ratio * failure_count;
        const residual_variance: f64 = @max(squared_residual_sum, 0.0) / (start_count - 1.0);
        const mean_failure: f64 = failure_count / start_count;
        const error_in_steps: f64 = @sqrt(residual_variance) / (@sqrt(start_count) * mean_failure);
        return @floatCast(error_in_steps * self.frame_time);
    }

    /// THE FAILURE RATE, failures a second watched: the mean time to failure read the other way up. A controller that
    /// almost never fails has a time to failure that is a ratio over a handful of failures - one more or one fewer
    /// moves it by half - while its rate sits near zero and moves by little; two controllers are compared by their
    /// rates (robot_lab's `AgainstControl`). 0 where nothing was watched.
    pub fn failureRate(self: Judgement) f32 {
        const seconds: f32 = _f32(self.watched_steps) * self.frame_time;
        if (seconds <= 0) {
            return 0;
        }
        return _f32(self.failures) / seconds;
    }

    /// The STANDARD ERROR of the failure rate (failures a second). The rate is a ratio of two sums over the starts -
    /// failures over steps watched, L = sum(f) / sum(t) - and its error is the delta method's, as the time to
    /// failure's is (`meanTimeToFailureError`), with the residuals f - L t:
    ///
    ///     se(L) = sqrt( sum((f - L t)^2) / (n - 1) ) / (sqrt(n) t-bar)
    ///
    /// the sum expanding to sum(f) - 2 L sum(t f) + L^2 sum(t^2) (f^2 is f). Over a few failures the residuals trust
    /// a handful of events too much - with none they give no error at all - so the error is at least what a count of
    /// failures has, sqrt(max(sum(f), 1)) over the time watched: the error of a rate of events arriving at random,
    /// and a judgement without a failure reads a rate of 0, give or take one failure in its time. Null with fewer than
    /// two starts, or nothing watched.
    pub fn failureRateError(self: Judgement) ?f32 {
        const steps_sum: f64 = _f64(self.watched_steps);
        if (self.starts < 2 or steps_sum <= 0) {
            return null;
        }
        const start_count: f64 = _f64(self.starts);
        const failure_count: f64 = _f64(self.failures);
        const rate_in_steps: f64 = failure_count / steps_sum;
        const squared_residual_sum: f64 = failure_count - 2.0 * rate_in_steps * self.failed_starts_steps +
            rate_in_steps * rate_in_steps * self.tracked_steps_squares;
        const residual_variance: f64 = @max(squared_residual_sum, 0.0) / (start_count - 1.0);
        const mean_steps: f64 = steps_sum / start_count;
        const residuals_error: f64 = @sqrt(residual_variance) / (@sqrt(start_count) * mean_steps);
        const count_error: f64 = @sqrt(@max(failure_count, 1.0)) / steps_sum;
        const error_in_steps: f64 = @max(residuals_error, count_error);
        return @floatCast(error_in_steps / self.frame_time);
    }

    /// The mean share of the clip a start tracked, from its frame to the clip's end, before it lost the reference:
    /// 1 for a controller that never loses it. Unlike the mean time to failure, it weighs every start alike.
    pub fn meanTrackedShare(self: Judgement) f32 {
        return @floatCast(self.tracked_share_sum / _f64(@max(self.starts, 1)));
    }

    /// The standard error of the mean tracked share: the shares' sample deviation over the square root of the number
    /// of starts. Null with fewer than two starts.
    pub fn meanTrackedShareError(self: Judgement) ?f32 {
        if (self.starts < 2) {
            return null;
        }
        const start_count: f64 = _f64(self.starts);
        const mean_share: f64 = self.tracked_share_sum / start_count;
        const squared_deviation_sum: f64 = self.tracked_share_squares - start_count * mean_share * mean_share;
        const sample_variance: f64 = @max(squared_deviation_sum, 0.0) / (start_count - 1.0);
        return @floatCast(@sqrt(sample_variance / start_count));
    }

    /// SUPERMIMIC'S NORMALISED RETURN, its evaluation's measure: the SuperMimic reward earned over every start's first
    /// episode, divided by the most those starts could have earned - a step's maximum (`maxStepTracking`) for every
    /// step from each start's frame to the clip's end. 1 for a character that coincides with its reference all the
    /// way; a start that loses the reference stops earning, so its unearned steps count against it.
    pub fn superMimicNormalisedReturn(self: Judgement, scales: SuperMimicScales) f32 {
        const step_maximum: f64 = scales.maxStepTracking();
        const most_earnable: f64 = step_maximum * _f64(@max(self.super_mimic_available_steps, 1));
        return @floatCast(self.super_mimic_return_sum / most_earnable);
    }

    /// The share of starts that reached the clip's end.
    pub fn shareToEnd(self: Judgement) f32 {
        return _f32(self.reached_end) / _f32(@max(self.starts, 1));
    }

    /// The task's reward per watched step.
    pub fn meanReward(self: Judgement) f32 {
        return @floatCast(self.reward_sum / _f64(@max(self.watched_steps, 1)));
    }
};

/// The judge's fleet options: the caller's task, action scale and body names; one environment per start, no
/// perturbation, no shoves, no skips or blends of the reference, the clips at their own speed, no grace (the task's
/// rule from the first step - a training window's grace is a learner's aid, not part of the rule), no step cap before
/// the clip's end - or, the reference held (`Fleet.Options.reference_held`, which never reaches it), the caller's own
/// cap. One definition, so every judged fleet - `Judging`'s, the recovery probe's and a learner's diagnostics' - is the
/// same fleet.
pub fn judgeOptions(
    options: Fleet.Options,
    envs: usize,
    clip: *const dance.Clip,
) Fleet.Options {
    var judged: Fleet.Options = options;
    judged.envs = envs;
    judged.capacity = 16;
    judged.start_noise = .{};
    judged.pushes = .{};
    judged.skips = .{};
    judged.blends = .{};
    judged.carry_on = .{};
    judged.reference_speed_range = 0;
    judged.max_steps = if (options.reference_held) options.max_steps else @intCast(clip.frame_count);
    judged.task.termination.grace_steps = 0;
    judged.measures_quality = true;
    return judged;
}

/// THE JUDGE's TASK: `task` with SuperMimic's evaluation's rule - a judged episode ends when the character FALLS
/// (`TerminationRule.super_mimic_fall`, in the robot's metres), whatever rule the task trains with. Its own limits are
/// kept: the judged fleet watches them beside the fall (`Fleet.outside_own_limits`), and the judgement counts the first
/// decision of each start's episode outside them (`Judgement.reference_losses`).
///
/// WHY THE FALL. SuperMimic's success - every clip completed, the clips' mean normalised return 0.82 or more - is
/// measured on episodes that end only at a fall: a character that drifts from its reference keeps earning its small
/// rewards until it falls or the clip ends. Ended at the task's own limits instead, the same character would stop
/// earning at its first drift, and its normalised return would not be the one the bar was set on.
pub fn judgeTask(task: Task) Task {
    var judged: Task = task;
    judged.termination_rule = .super_mimic_fall;
    return judged;
}

/// A judgement IN PROGRESS - so a page can spread one over frames (`advance` with a step budget each frame) instead of
/// stalling for the second or more a whole judgement takes on a phone. `judge` is the same thing run to the end.
///
/// Its fleet is `judgeOptions`'s with the judge's task (`judgeTask`: its episodes end at a fall); `options` supplies
/// the task, the action scale and the body names, as the controller was trained with.
pub const Judging = struct {
    gpa: Allocator,
    fleet: *Fleet,
    actions: []f32,
    finished: []bool,
    /// Per start: the steps its first episode has lasted so far, and the steps from its frame to the clip's end.
    first_episode_steps: []usize,
    available_steps: []usize,
    /// Per start: whether its first episode has kept the reference so far, by the task's own limits
    /// (`Judgement.reference_losses`).
    keeps_reference: []bool,
    remaining: usize,
    result: Judgement,

    pub fn init(
        gpa: Allocator,
        m: *rbt.Model,
        clip: *const dance.Clip,
        options: Fleet.Options,
        starts: []const usize,
    ) !Judging {
        var judged_options: Fleet.Options = judgeOptions(options, starts.len, clip);
        judged_options.task = judgeTask(judged_options.task);
        const fleet: *Fleet = try Fleet.init(gpa, m, &.{clip}, judged_options);
        errdefer fleet.deinit();
        for (starts, 0..) |frame, env| {
            fleet.startAt(env, 0, frame);
        }
        // An action of the fleet's own width per start: the joints' numbers, and the limbs' stiffnesses where the
        // judged fleet's action carries them (`Fleet.Options.limb_stiffness`) - each begun as the action before its
        // start (`Fleet.actionsBeforeInto`): a tracker's zero, a pose command's start pose, a move of nothing from the
        // body's own pose.
        const actions: []f32 = try gpa.alloc(f32, starts.len * fleet.action_width);
        errdefer gpa.free(actions);
        fleet.actionsBeforeInto(actions);
        const finished: []bool = try gpa.alloc(bool, starts.len);
        errdefer gpa.free(finished);
        @memset(finished, false);
        const first_episode_steps: []usize = try gpa.alloc(usize, starts.len);
        errdefer gpa.free(first_episode_steps);
        @memset(first_episode_steps, 0);
        const keeps_reference: []bool = try gpa.alloc(bool, starts.len);
        errdefer gpa.free(keeps_reference);
        @memset(keeps_reference, true);
        // An episode reaches the clip's end at its last frame: from frame f, the frames after it.
        const available_steps: []usize = try gpa.alloc(usize, starts.len);
        // In decisions: the frames after the start, a decision's frames at a time.
        const decision_frames: usize = options.decide_every;
        var available_steps_sum: usize = 0;
        for (available_steps, starts) |*available, frame| {
            available.* = (clip.frame_count - 1 - frame) / decision_frames;
            available_steps_sum += available.*;
        }
        return .{
            .gpa = gpa,
            .fleet = fleet,
            .actions = actions,
            .finished = finished,
            .first_episode_steps = first_episode_steps,
            .available_steps = available_steps,
            .keeps_reference = keeps_reference,
            .remaining = starts.len,
            .result = .{
                .starts = starts.len,
                .failures = 0,
                .reached_end = 0,
                .watched_steps = 0,
                .reward_sum = 0.0,
                .frame_time = secondsPerDecision(clip.frame_time, options.decide_every),
                .super_mimic_available_steps = available_steps_sum,
            },
        };
    }

    pub fn deinit(self: *Judging) void {
        self.gpa.free(self.keeps_reference);
        self.gpa.free(self.available_steps);
        self.gpa.free(self.first_episode_steps);
        self.gpa.free(self.finished);
        self.gpa.free(self.actions);
        self.fleet.deinit();
    }

    /// Step the judged fleet up to `budget` times with `actor` acting (null: the servo alone). True once every
    /// start's first episode has ended - `result` is then final.
    pub fn advance(self: *Judging, actor: ?Actor, budget: usize) bool {
        var left: usize = budget;
        while (self.remaining > 0 and left > 0) : (left -= 1) {
            if (actor) |who| {
                who.act(who.context, self.fleet, self.actions);
            }
            _ = self.fleet.step(self.actions);
            // After its first ending an environment restarts somewhere random; it keeps being stepped (the
            // fleet steps them all) but is no longer counted.
            for (self.finished, 0..) |*done, env| {
                if (done.*) {
                    continue;
                }
                self.result.watched_steps += 1;
                self.first_episode_steps[env] += 1;
                self.result.reward_sum += self.fleet.rewards[env];
                self.result.super_mimic_return_sum += self.fleet.super_mimic_rewards[env];
                self.result.quality.add(self.fleet.quality[env]);
                // The reference watched beside the fall: a decision taken with it still kept counts, the one it is
                // lost at among them - a fall's own decision too, which the fleet judges before it restarts the
                // episode.
                if (self.keeps_reference[env]) {
                    self.result.reference_kept_steps += 1;
                    if (self.fleet.outside_own_limits[env]) {
                        self.keeps_reference[env] = false;
                        self.result.reference_losses += 1;
                    }
                }
                if (!self.fleet.dones[env]) {
                    continue;
                }
                done.* = true;
                self.remaining -= 1;
                self.recordStart(env);
                switch (self.fleet.ends[env]) {
                    // Fallen at once, or fallen and lived on: either way the start's first episode failed.
                    .lost, .aftermath => self.result.failures += 1,
                    .clip_end => self.result.reached_end += 1,
                    .cap => {},
                }
            }
        }
        return self.remaining == 0;
    }

    /// A start's first episode, ended: its length, squared, into the sums the standard errors need, the share of the
    /// clip it tracked, and - when the rule ended it - its length among the failed starts' (`Judgement`).
    fn recordStart(self: *Judging, env: usize) void {
        const episode_steps: f64 = _f64(self.first_episode_steps[env]);
        const available: f64 = _f64(@max(self.available_steps[env], 1));
        const tracked_share: f64 = episode_steps / available;
        self.result.tracked_steps_squares += episode_steps * episode_steps;
        self.result.tracked_share_sum += tracked_share;
        self.result.tracked_share_squares += tracked_share * tracked_share;
        if (self.fleet.ends[env] == .lost) {
            self.result.failed_starts_steps += episode_steps;
        }
    }
};

/// Judge `actor` - or, with `actor` null, the SERVO ALONE (zero offsets) - on `clip` from `starts` (frames), start to
/// finish (`Judging`, run to the end).
pub fn judge(
    gpa: Allocator,
    m: *rbt.Model,
    clip: *const dance.Clip,
    options: Fleet.Options,
    starts: []const usize,
    actor: ?Actor,
) !Judgement {
    var judging: Judging = try .init(gpa, m, clip, options, starts);
    defer judging.deinit();
    // Every start's episode ends within the clip's length (the judge caps nothing before it), so one clip's worth of
    // steps finishes any judgement.
    const done: bool = judging.advance(actor, clip.frame_count);
    assertf(done, @src(), "a judgement unfinished after {d} steps", .{clip.frame_count});
    return judging.result;
}

// ------------------------------------------------------------------------------------------------------------------
// THE RECOVERY PROBE: a controller pushed while it tracks, and how it comes back (`probeRecovery`) - the band it
// returns into, how fast it gets half way, its action's rate and its root's jerk on the way.
// ------------------------------------------------------------------------------------------------------------------

/// A recovery probe's durations in its fleet's steps (`RecoveryProbe.stepsAt`).
pub const ProbeSteps = struct {
    settle: u32,
    watch: u32,
    average: u32,
    return_limit: u32,
    return_hold: u32,
};

/// One band of the recovery probe - one push speed, one direction: how its pushes ended, by two rules side by side.
/// THE TASK's OWN LIMITS say whether the reference was KEPT or LOST - for Geno a metre from its root, a quarter turn
/// off, the head 25 cm low - and, a loss followed, whether the character returned to it; SUPERMIMIC's FALL, the
/// training's rule, says whether it FELL. Every count adds up: pushes = kept + lost, and with returns probed lost =
/// returned + not returned + unresolved (`unresolved`).
pub const RecoveryBand = struct {
    speed: f32,
    /// The pushes' direction against each character's heading. A band pooled across directions (`pool`) keeps the
    /// one it began with, and stands for all of them.
    direction: PushDirection = .ahead,
    /// Starts pushed - the ones still tracking when the push came.
    pushes: usize = 0,
    /// KEPT: pushes after which the task's own limits never fired through the watch - counted at the watch's end,
    /// whatever the start's clip does after it.
    kept: usize = 0,
    /// Of those, the pushes after which tracking came back within the watch, and the steps each took, summed.
    recovered: usize = 0,
    /// How long one of the probe's steps lasts - a decision of its fleet's - which its step sums become seconds by.
    step_seconds: f32 = 0,
    recovery_steps_sum: usize = 0,
    /// FELL: pushes after which SuperMimic's fall fired within the watch (`Fleet.fallen`), kept or lost. A character
    /// that drifts a metre from its reference has lost it and may never fall: the policies of the fourth night stayed
    /// up from pushes of 4 and 5 m/s that their probe counted as lost.
    fell: usize = 0,
    /// Pushes after which the reference was lost within the watch - `pushes - kept` - and, with returns probed
    /// (`RecoveryProbe.return_seconds`), how each loss ended: RETURNED within the limit (with the steps each took from
    /// its loss, summed), NOT RETURNED when the limit ran out first or the body broke; the rest are unresolved - the
    /// clip ended before either, which says nothing about returning.
    lost: usize = 0,
    returned: usize = 0,
    return_steps_sum: usize = 0,
    not_returned: usize = 0,
    /// HOW THE RETURNS MOVED - fluid, or snapping back - over the decisions from each loss to its return, for the
    /// losses that returned: how many decisions were measured, the action's rate of change summed over them
    /// (`actionChangeRate`), and the root's jerk summed (`rootJerk`). A decision is measured once two decisions have
    /// passed since the push, so that the push itself - a jump of velocity from outside - is in no jerk.
    return_fluid_steps: usize = 0,
    return_action_rate_sum: f32 = 0,
    return_jerk_sum: f32 = 0,

    /// The share of pushes after which the reference was kept.
    pub fn keptShare(band: RecoveryBand) f32 {
        return _f32(band.kept) / _f32(@max(band.pushes, 1));
    }

    /// The share of pushes the character STAYED UP through - SuperMimic's fall never fired in the watch.
    pub fn stayedUpShare(band: RecoveryBand) f32 {
        const stayed_up: usize = band.pushes - band.fell;
        return _f32(stayed_up) / _f32(@max(band.pushes, 1));
    }

    /// The losses neither returned from nor not: their clip ended before the return or its limit.
    pub fn unresolved(band: RecoveryBand) usize {
        return band.lost - band.returned - band.not_returned;
    }

    /// The share of pushes after which tracking came back.
    pub fn recoveryRate(band: RecoveryBand) f32 {
        return _f32(band.recovered) / _f32(@max(band.pushes, 1));
    }

    /// The mean time tracking took to come back, in seconds, over the pushes it came back from.
    pub fn meanRecoverySeconds(band: RecoveryBand) f32 {
        const mean_steps: f32 = _f32(band.recovery_steps_sum) / _f32(@max(band.recovered, 1));
        return mean_steps * band.step_seconds;
    }

    /// The share of resolved losses - returned or not - followed by a return.
    pub fn returnRate(band: RecoveryBand) f32 {
        const resolved: usize = band.returned + band.not_returned;
        return _f32(band.returned) / _f32(@max(resolved, 1));
    }

    /// The mean time from a loss to its return, in seconds, over the returns.
    pub fn meanReturnSeconds(band: RecoveryBand) f32 {
        const mean_steps: f32 = _f32(band.return_steps_sum) / _f32(@max(band.returned, 1));
        return mean_steps * band.step_seconds;
    }

    /// The action's mean rate of change during the returns, in action units per second.
    pub fn meanReturnActionRate(band: RecoveryBand) f32 {
        return band.return_action_rate_sum / _f32(@max(band.return_fluid_steps, 1));
    }

    /// The root's mean jerk during the returns, in m/s^3.
    pub fn meanReturnJerk(band: RecoveryBand) f32 {
        return band.return_jerk_sum / _f32(@max(band.return_fluid_steps, 1));
    }

    /// The pushes the character CAME BACK from: the reference never lost within the watch (`kept`), or lost and then
    /// returned to (`returned`).
    pub fn cameBack(band: RecoveryBand) usize {
        return band.kept + band.returned;
    }

    /// The share of the pushes made that the character came back from (`cameBack`).
    pub fn cameBackShare(band: RecoveryBand) f32 {
        return _f32(band.cameBack()) / _f32(@max(band.pushes, 1));
    }

    /// ANOTHER BAND OF THE SAME SPEED POOLED INTO THIS ONE - another clip's, or another direction's: every count and
    /// sum added, so that each mean and share above is the pooled pushes' own, weighted by how many each band made. The
    /// decision's length is the other band's: one fleet's decisions are all of one length.
    pub fn pool(band: *RecoveryBand, other: RecoveryBand) void {
        band.pushes += other.pushes;
        band.kept += other.kept;
        band.recovered += other.recovered;
        band.recovery_steps_sum += other.recovery_steps_sum;
        band.fell += other.fell;
        band.lost += other.lost;
        band.returned += other.returned;
        band.return_steps_sum += other.return_steps_sum;
        band.not_returned += other.not_returned;
        band.return_fluid_steps += other.return_fluid_steps;
        band.return_action_rate_sum += other.return_action_rate_sum;
        band.return_jerk_sum += other.return_jerk_sum;
        band.step_seconds = other.step_seconds;
    }

    /// `bands` POOLED INTO ONE (`pool`), at least one: a speed's four directions, say, read as one band of the first's
    /// speed.
    pub fn pooled(bands: []const RecoveryBand) RecoveryBand {
        assertf(bands.len > 0, @src(), "no band to pool", .{});
        var all: RecoveryBand = .{ .speed = bands[0].speed, .direction = bands[0].direction };
        for (bands) |band| {
            all.pool(band);
        }
        return all;
    }
};

/// How the recovery probe pushes and watches (`probeRecovery`).
pub const RecoveryProbe = struct {
    /// The push speeds probed, four bands each - one a direction - in m/s: a nudge, a push that needs a step, harder
    /// ones.
    speeds: []const f32 = &.{ 0.5, 1.0, 1.5, 2.0 },
    /// How long the character tracks before the push - the reward's level over it is what recovery is measured
    /// against - and how long it is watched after it, in seconds. Every duration of the probe is in seconds and counted
    /// in its fleet's steps, decisions, by `stepsAt`.
    settle_seconds: f32 = 1.0,
    watch_seconds: f32 = 3.0,
    /// Tracking RECOVERED: the reward's running mean over `average_seconds` back to this share of its level before the
    /// push.
    recovered_share: f32 = 0.9,
    average_seconds: f32 = 0.25,
    /// Pushes only where the reference STANDS: at a start's push, the reference's head at least this share of its
    /// highest anywhere in the clip (`probeRecovery`).
    standing_share: f32 = 0.8,
    /// RETURNS: how long a pushed character that lost the reference is followed for a return to it, in seconds - the
    /// probe's fleet then keeps an aftermath that long with returns after `return_hold_seconds` holding the reference
    /// again (`Fleet.Options.return_steps`), the watch extended to cover it. 0: no returns - a loss ends its start's
    /// probe, as it always has.
    return_seconds: f32 = 0,
    return_hold_seconds: f32 = 8.0 / 60.0,

    /// The probe's BANDS: one per speed and direction, the speeds' in the order given, each speed's four directions in
    /// `PushDirection`'s order - band `speed_index * PushDirection.count + direction` (`speedBands`).
    pub fn bandCount(probe: RecoveryProbe) usize {
        return probe.speeds.len * PushDirection.count;
    }

    /// The CHARACTERS a probe's fleet holds for `start_count` starts: one per start and direction, side by side - what
    /// an actor that keeps a row per character is made for.
    pub fn charactersFor(start_count: usize) usize {
        return start_count * PushDirection.count;
    }

    /// The bands of the speed at `speed_index`: its four directions'.
    pub fn speedBands(bands: []RecoveryBand, speed_index: usize) []RecoveryBand {
        return bands[speed_index * PushDirection.count ..][0..PushDirection.count];
    }

    /// The probe's durations counted in steps of `step_seconds` - its fleet's decisions (`secondsPerDecision`) - each
    /// rounded to the nearest, the running mean at least one step long.
    pub fn stepsAt(probe: RecoveryProbe, step_seconds: f32) ProbeSteps {
        const average: u32 = stepsIn(probe.average_seconds, step_seconds);
        return .{
            .settle = stepsIn(probe.settle_seconds, step_seconds),
            .watch = stepsIn(probe.watch_seconds, step_seconds),
            .average = @max(average, 1),
            .return_limit = stepsIn(probe.return_seconds, step_seconds),
            .return_hold = stepsIn(probe.return_hold_seconds, step_seconds),
        };
    }
};

/// THE HALF-WAY SPEED of a probe: the push speed a policy comes back from half the time - kept or returned
/// (`RecoveryBand.cameBackShare`) - read between the probe's bands. Below the first band whose share falls under a
/// half, and at or above the one before it, the speed is interpolated on the straight line between the two bands'
/// shares; a policy that comes back from half or more of even the fastest band's pushes is past the probe (`above`),
/// one that comes back from fewer than half of the slowest band's is below it (`below`). One number per probe, so
/// that a run's robustness reads as a rise over its iterations and two runs compare at a glance:
///
///     band (m/s)           1      2      3      4      5
///     came back          0.97   0.81   0.62   0.38   0.10
///     half-way speed     3 + (0.62 - 0.5) / (0.62 - 0.38) = 3.5 m/s
pub const HalfWaySpeed = union(enum) {
    /// Fewer than half came back from the slowest band, of this speed.
    below: f32,
    /// The speed where the share came back falls through a half.
    at: f32,
    /// Half or more came back from the fastest band, of this speed.
    above: f32,

    /// The half-way speed of `bands`, ordered by speed from the slowest, at least one: their own pooled counts.
    pub fn of(bands: []const RecoveryBand) HalfWaySpeed {
        assertf(bands.len > 0, @src(), "a half-way speed of no band", .{});
        const half: f32 = 0.5;
        for (bands, 0..) |band, index| {
            const share: f32 = band.cameBackShare();
            if (share >= half) {
                continue;
            }
            if (index == 0) {
                return .{ .below = band.speed };
            }
            // The band before held at a half or more: the line from its share to this one's crosses a half between.
            const band_before: RecoveryBand = bands[index - 1];
            const share_before: f32 = band_before.cameBackShare();
            const fall_to_half: f32 = (share_before - half) / (share_before - share);
            const speed: f32 = band_before.speed + fall_to_half * (band.speed - band_before.speed);
            return .{ .at = speed };
        }
        return .{ .above = bands[bands.len - 1].speed };
    }
};

/// THE ACTION's RATE OF CHANGE from one decision to the next, in action units per second: the root mean square of
/// the change over the action's numbers, over the decision's seconds. A policy that holds its action scores 0; one
/// that flips every number by 0.2 each decision at 30 decisions a second scores 6.
pub fn actionChangeRate(
    previous_action: []const f32,
    action: []const f32,
    decision_seconds: f32,
) f32 {
    assertf(previous_action.len == action.len and action.len > 0, @src(), "actions of {d} and {d} numbers", .{
        previous_action.len,
        action.len,
    });
    var square_sum: f32 = 0;
    for (previous_action, action) |before, now| {
        const change: f32 = now - before;
        square_sum += change * change;
    }
    const root_mean_square: f32 = @sqrt(square_sum / _f32(action.len));
    return root_mean_square / decision_seconds;
}

/// THE ROOT's JERK, in m/s^3: the length of the second difference of three successive decisions' root velocities,
/// over the decision's seconds squared - the rate at which the root's acceleration changes. Steady motion and steady
/// acceleration score 0; a body yanked about scores high.
///
///     jerk  =  | v_now - 2 v_last + v_before_last |  /  dt^2
pub fn rootJerk(
    velocity_before_last: Vec,
    velocity_last: Vec,
    velocity_now: Vec,
    decision_seconds: f32,
) f32 {
    const second_difference: Vec = velocity_now - velocity_last - velocity_last + velocity_before_last;
    return length3(second_difference) / (decision_seconds * decision_seconds);
}

/// HOW ONE START's RETURN MOVES (`RecoveryBand`'s fluid numbers): its root's velocity at the last two decisions, and
/// the sums over the decisions measured so far.
pub const ReturnMotion = struct {
    velocity_before_last: Vec = @splat(0),
    velocity_last: Vec = @splat(0),
    measured_steps: usize = 0,
    action_rate_sum: f32 = 0,
    jerk_sum: f32 = 0,

    /// Whether a decision is measured: while the reference is lost, and once two decisions since the push stand
    /// behind it - the push, a jump of velocity from outside, then lies in no jerk. `decisions_since_push` is 1 at
    /// the decision the push begins.
    pub fn isMeasured(is_lost: bool, decisions_since_push: usize) bool {
        return is_lost and decisions_since_push >= 3;
    }

    /// One decision: its root `velocity` kept for the next two jerks - and, when `is_measured`, the decision measured:
    /// the action's rate from `action_before` to `action`, and the root's jerk over the three velocities.
    pub fn note(
        motion: *ReturnMotion,
        velocity: Vec,
        action_before: []const f32,
        action: []const f32,
        decision_seconds: f32,
        is_measured: bool,
    ) void {
        if (is_measured) {
            motion.measured_steps += 1;
            motion.action_rate_sum += actionChangeRate(action_before, action, decision_seconds);
            const jerk: f32 = rootJerk(motion.velocity_before_last, motion.velocity_last, velocity, decision_seconds);
            motion.jerk_sum += jerk;
        }
        motion.velocity_before_last = motion.velocity_last;
        motion.velocity_last = velocity;
    }
};

/// WHERE ONE OF A PROBE's CHARACTERS STANDS in its protocol (`probeSpeed`): tracking before its push; pushed and
/// watched; lost in the watch and followed for a return; or done - counted, or never pushed.
const ProbeStage = enum { settling, watching, following_loss, done };

/// One push speed of `probeRecovery`: every start tracked, then pushed once in each of the four directions against its
/// heading (`PushDirection`) - four characters a start, side by side in one fleet - watched, and counted into the
/// speed's four bands, `speed_bands`, in `PushDirection`'s order.
///
/// THE PROTOCOL, per character, in decisions:
///
///     0 .......... settle .......... settle + watch .................. + return limit
///     tracking, its reward summed | push | the watch: kept or lost?    a loss followed: returned, or not
///
/// A character lost DURING the settle was never pushed, so it says nothing about recovery and leaves the count. Through
/// the watch two rules are asked of each pushed character at every decision, side by side: THE TASK's OWN LIMITS
/// (the fleet's rule, losing the reference) and SUPERMIMIC's FALL (the training's rule, `Fleet.fallen`). A character
/// the limits never caught is KEPT, counted at the watch's end whatever its clip does after; if its reward's running
/// mean also came back to `recovered_share` of its level before the push, it RECOVERED, in the time that took. A
/// character LOST in the watch is followed - with returns probed - until it RETURNS (the reference held again for
/// `return_hold_seconds`), its deadline passes or its body breaks (NOT RETURNED), or its clip ends first, which says
/// nothing about returning (unresolved). FELL counts the pushed characters the fall caught within the watch, kept or
/// lost: a character can drift from its reference and stay up all the while. With every character counted the probe
/// stops - a speed whose pushes are all kept takes the settle and the watch, no longer.
///
/// THE RUNNING MEAN. The last `average_steps` rewards of each character sit in a small ring of its own, written at the
/// watch step's index modulo the ring's length; once the watch is that many steps old the ring is full, and its mean
/// is the reward averaged over the last `average_steps` steps. Averaging matters: one good step in the middle of a
/// stumble is not tracking come back.
fn probeSpeed(
    gpa: Allocator,
    m: *rbt.Model,
    clip: *const dance.Clip,
    options: Fleet.Options,
    starts: []const usize,
    actor: ?Actor,
    probe: RecoveryProbe,
    speed_bands: []RecoveryBand,
) !void {
    const direction_count: usize = PushDirection.count;
    assertf(speed_bands.len == direction_count, @src(), "{d} bands for {d} directions", .{
        speed_bands.len,
        direction_count,
    });
    const push_speed: f32 = speed_bands[0].speed;
    const start_count: usize = starts.len;
    // Four characters a start, each direction's together: character `d * starts + s` is start s pushed in direction d.
    const character_count: usize = RecoveryProbe.charactersFor(start_count);
    // With returns probed, an aftermath of the return limit, every character keeping it, returns after the hold.
    var probe_options: Fleet.Options = judgeOptions(options, character_count, clip);
    // The probe's durations in its fleet's steps, decisions at the fleet's clock; the bands' seconds count in them.
    const decision_seconds: f32 = secondsPerDecision(clip.frame_time, probe_options.decide_every);
    const probe_steps: ProbeSteps = probe.stepsAt(decision_seconds);
    const return_limit_steps: u32 = probe_steps.return_limit;
    const follows_returns: bool = return_limit_steps > 0;
    if (follows_returns) {
        probe_options.aftermath_steps = return_limit_steps;
        probe_options.aftermath_share = 1;
        probe_options.return_steps = probe_steps.return_hold;
    }
    for (speed_bands) |*band| {
        band.step_seconds = decision_seconds;
    }
    // The clip's last frame, and a decision's frames: where an episode's clip runs out.
    const last_frame: usize = clip.frame_count - 1;
    const decision_frames: usize = probe_options.decide_every;
    const probe_fleet: *Fleet = try Fleet.init(gpa, m, &.{clip}, probe_options);
    defer probe_fleet.deinit();
    for (0..character_count) |character| {
        const start_frame: usize = starts[character % start_count];
        probe_fleet.startAt(character, 0, start_frame);
    }
    // Each action begun as the action before its start (`Fleet.actionsBeforeInto`), of the probed fleet's own width -
    // the limbs' stiffnesses after the joints' numbers where its action carries them. With no actor the actions stay
    // so: a tracker's servo alone, tracking the reference by PD.
    const action_width: usize = probe_fleet.action_width;
    const actions: []f32 = try gpa.alloc(f32, character_count * action_width);
    defer gpa.free(actions);
    probe_fleet.actionsBeforeInto(actions);
    // Per character: its stage, its reward summed over the settle, the ring of its latest rewards, whether - and after
    // how many watch steps - its tracking came back, whether the fall has caught it, and its decisions since a loss.
    const stages: []ProbeStage = try gpa.alloc(ProbeStage, character_count);
    defer gpa.free(stages);
    @memset(stages, .settling);
    const settle_reward_sums: []f32 = try gpa.alloc(f32, character_count);
    defer gpa.free(settle_reward_sums);
    @memset(settle_reward_sums, 0);
    const ring_length: usize = probe_steps.average;
    const recent_reward_rings: []f32 = try gpa.alloc(f32, character_count * ring_length);
    defer gpa.free(recent_reward_rings);
    @memset(recent_reward_rings, 0);
    const tracking_came_back: []bool = try gpa.alloc(bool, character_count);
    defer gpa.free(tracking_came_back);
    @memset(tracking_came_back, false);
    const steps_until_back: []usize = try gpa.alloc(usize, character_count);
    defer gpa.free(steps_until_back);
    @memset(steps_until_back, 0);
    const has_fallen: []bool = try gpa.alloc(bool, character_count);
    defer gpa.free(has_fallen);
    @memset(has_fallen, false);
    const decisions_since_loss: []u32 = try gpa.alloc(u32, character_count);
    defer gpa.free(decisions_since_loss);
    @memset(decisions_since_loss, 0);
    // THE RETURN's FLUIDITY, measured while a character is lost and kept until it returns (`RecoveryBand`): the actions
    // given the decision before, each character's root velocity at the last two decisions, and its sums so far.
    const previous_actions: []f32 = try gpa.alloc(f32, actions.len);
    defer gpa.free(previous_actions);
    const motions: []ReturnMotion = try gpa.alloc(ReturnMotion, character_count);
    defer gpa.free(motions);
    @memset(motions, .{});
    // The characters not yet done; at none the probe has nothing left to see.
    var characters_followed: usize = character_count;
    // The watch, and after it - with returns probed - long enough for a loss at its last step to run its course.
    const total_probe_steps: usize = probe_steps.settle + probe_steps.watch + return_limit_steps;
    for (0..total_probe_steps) |probe_step| {
        if (characters_followed == 0) {
            break;
        }
        // The push, at the end of the settle, for every character still tracking: its direction turned from where it
        // faces now.
        if (probe_step == probe_steps.settle) {
            for (stages, 0..) |*stage, character| {
                if (stage.* != .settling) {
                    continue;
                }
                const direction_index: usize = character / start_count;
                const direction: PushDirection = @fromBackingInt(@intCast(direction_index));
                const root_rotation: Quat = probe_fleet.data[character].body_orientations[probe_fleet.root];
                const heading_rad: f32 = probe_fleet.headingRad(root_rotation);
                const push_direction_rad: f32 = heading_rad + direction.turnRad();
                probe_fleet.push(character, push_speed, push_direction_rad);
                speed_bands[direction_index].pushes += 1;
                stage.* = .watching;
            }
        }
        @memcpy(previous_actions, actions);
        if (actor) |controller| {
            controller.act(controller.context, probe_fleet, actions);
        }
        _ = probe_fleet.step(actions);
        for (stages, 0..) |*stage, character| {
            if (stage.* == .done) {
                continue;
            }
            const step_reward: f32 = probe_fleet.rewards[character];
            const lost_the_reference: bool = probe_fleet.failures[character];
            // The attempt over: the loss itself without returns, the aftermath run out with them, a broken body.
            const episode_ended: bool = probe_fleet.dones[character];
            if (stage.* == .settling) {
                // Lost before the push: nothing to recover, so the character leaves the count.
                if (lost_the_reference or episode_ended) {
                    stage.* = .done;
                    characters_followed -= 1;
                    continue;
                }
                settle_reward_sums[character] += step_reward;
                continue;
            }
            const band: *RecoveryBand = &speed_bands[character / start_count];
            const steps_since_push: usize = probe_step - probe_steps.settle + 1;
            const is_within_watch: bool = steps_since_push <= probe_steps.watch;
            // THE FALL, the training's rule, asked beside the task's limits through the watch - once a character.
            if (is_within_watch and probe_fleet.fallen[character] and !has_fallen[character]) {
                has_fallen[character] = true;
                band.fell += 1;
            }
            // THE LOSS, by the task's limits: followed from here, with returns probed - over, without.
            if (stage.* == .watching and lost_the_reference) {
                band.lost += 1;
                decisions_since_loss[character] = 0;
                stage.* = if (follows_returns) .following_loss else .done;
            } else if (stage.* == .following_loss) {
                decisions_since_loss[character] += 1;
            }
            // How it moves: measured while lost, once two decisions since the push stand behind this one.
            const is_lost: bool = stage.* == .following_loss;
            const root_velocity: []const f32 = probe_fleet.data[character].joint_velocities[0..3];
            const velocity: Vec = vec(root_velocity[0], root_velocity[1], root_velocity[2]);
            const action_now: []const f32 = actions[character * action_width ..][0..action_width];
            const action_before: []const f32 = previous_actions[character * action_width ..][0..action_width];
            const is_measured: bool = ReturnMotion.isMeasured(is_lost, steps_since_push);
            motions[character].note(velocity, action_before, action_now, decision_seconds, is_measured);
            switch (stage.*) {
                .settling => unreachable,
                // Lost without returns probed: nothing more to follow.
                .done => {
                    characters_followed -= 1;
                    continue;
                },
                .following_loss => {
                    // Back with the reference after its loss: the return, its time and how it moved.
                    if (probe_fleet.returned[character]) {
                        band.returned += 1;
                        band.return_steps_sum += decisions_since_loss[character];
                        band.return_fluid_steps += motions[character].measured_steps;
                        band.return_action_rate_sum += motions[character].action_rate_sum;
                        band.return_jerk_sum += motions[character].jerk_sum;
                        stage.* = .done;
                        characters_followed -= 1;
                        continue;
                    }
                    if (!episode_ended) {
                        continue;
                    }
                    // Over without a return: its deadline passed, or its body broke - not returned; its clip ran out
                    // before its deadline - unresolved, which says nothing about returning. The clip ran out where the
                    // episode's last frame left no room for another decision (`rbt.ReferencePlayhead.reachesPast`, at
                    // the reference's own speed).
                    const deadline_passed: bool = decisions_since_loss[character] >= return_limit_steps;
                    const ended_frame: usize = probe_fleet.terminal_frame[character];
                    const clip_ran_out: bool = ended_frame + decision_frames > last_frame;
                    if (deadline_passed or !clip_ran_out) {
                        band.not_returned += 1;
                    }
                    stage.* = .done;
                    characters_followed -= 1;
                    continue;
                },
                .watching => {},
            }
            // Watched and not lost: the clip has room for the whole watch (`probeRecovery`), so nothing else ends it.
            assertf(!episode_ended, @src(), "a probe's character {d} ended unlost {d} decisions into its watch", .{
                character,
                steps_since_push,
            });
            const reward_ring: []f32 = recent_reward_rings[character * ring_length ..][0..ring_length];
            reward_ring[steps_since_push % ring_length] = step_reward;
            const ring_is_full: bool = steps_since_push >= ring_length;
            if (ring_is_full and !tracking_came_back[character]) {
                var recent_reward_sum: f32 = 0;
                for (reward_ring) |recent_reward| {
                    recent_reward_sum += recent_reward;
                }
                const running_mean_reward: f32 = recent_reward_sum / _f32(ring_length);
                const reward_level_before_push: f32 = settle_reward_sums[character] / _f32(probe_steps.settle);
                const recovered_level: f32 = probe.recovered_share * reward_level_before_push;
                if (running_mean_reward >= recovered_level) {
                    tracking_came_back[character] = true;
                    steps_until_back[character] = steps_since_push;
                }
            }
            // KEPT through the whole watch: counted here, at its end - and recovered if its tracking came back in it.
            const watch_ends: bool = steps_since_push == probe_steps.watch;
            if (!watch_ends) {
                continue;
            }
            band.kept += 1;
            if (tracking_came_back[character]) {
                band.recovered += 1;
                band.recovery_steps_sum += steps_until_back[character];
            }
            stage.* = .done;
            characters_followed -= 1;
        }
    }
}

/// The reference's head height at every frame of `clip` - the clip's pose put on the model (`resetToFrame`) and read
/// as tracking reads a state (`stateOf`) - or null when the task names no head (`Task.head_body`). Memory: `gpa`, the
/// caller's to free.
pub fn referenceHeadHeights(
    gpa: Allocator,
    m: *rbt.Model,
    clip: *const dance.Clip,
    options: Fleet.Options,
) !?[]f32 {
    const head: usize = try headBody(options.task.head_body, options.body_names) orelse return null;
    var data: rbt.Data = try .init(gpa, m);
    defer data.deinit();
    var state: State = try .init(gpa, m.body_count);
    defer state.deinit(gpa);
    const heights: []f32 = try gpa.alloc(f32, clip.frame_count);
    errdefer gpa.free(heights);
    for (heights, 0..) |*height, frame| {
        resetToFrame(m, &data, clip, frame);
        stateOf(m, &data, &state);
        height.* = state.positions[head][2];
    }
    return heights;
}

/// A FREE GENERATION's STARTS (robotgpu_plan.md v9's B4b; `Fleet.Options.reference_held`): `count` frames of `clip`
/// where an episode may start (`Fleet.startAt`: after its first, a decision before its end) and its reference STANDS -
/// the head at least `standing_share` of its highest anywhere in the clip (`referenceHeadHeights`) - spread evenly over
/// its standing frames in order, a frame given again where it has fewer than `count`. Null where the task names no
/// head, or the clip never stands. Memory: the starts from `gpa`, the caller's.
pub fn standingStarts(
    gpa: Allocator,
    m: *rbt.Model,
    clip: *const dance.Clip,
    options: Fleet.Options,
    standing_share: f32,
    count: usize,
) !?[]usize {
    const head_heights: []f32 = try referenceHeadHeights(gpa, m, clip, options) orelse return null;
    defer gpa.free(head_heights);
    var highest_head: f32 = 0;
    for (head_heights) |height| {
        highest_head = @max(highest_head, height);
    }
    var standing_frames: ArrayList(usize) = .empty;
    defer standing_frames.deinit(gpa);
    for (head_heights[1..], 1..) |height, frame| {
        const is_standing: bool = height >= standing_share * highest_head;
        const leaves_a_decision: bool = frame + options.decide_every < clip.frame_count;
        if (is_standing and leaves_a_decision) {
            try standing_frames.append(gpa, frame);
        }
    }
    const standing_count: usize = standing_frames.items.len;
    if (standing_count == 0) {
        return null;
    }
    const starts: []usize = try gpa.alloc(usize, count);
    for (starts, 0..) |*start, index| {
        start.* = standing_frames.items[index * standing_count / count];
    }
    return starts;
}

/// THE RECOVERY PROBE: how well a controller comes back from being pushed, band by band of push speed and direction.
/// For each speed, every start of `starts` tracks for the settle - its reward's level over it recorded - is pushed once
/// in each of the four directions against its heading (`PushDirection`, `Fleet.push`), four characters a start, then
/// watched (`probeSpeed`): KEPT where the task's own limits never fire in the watch, RECOVERED where the reward's
/// running mean also comes back to `recovered_share` of its level before the push, LOST otherwise - and FELL where
/// SuperMimic's fall fires in it, kept or lost; with returns probed, each loss followed to its return or past its
/// limit. A start that loses the reference before its push is not counted - there was nothing to recover. Starts too
/// near the clip's end for a whole settle and watch are skipped. `options` is the task's fleet, judged as `judge`
/// judges it (no pushes but the probe's, no grace); the bands into `bands`, `probe.bandCount()` of them, each speed's
/// four directions in a row (`RecoveryProbe.speedBands`).
pub fn probeRecovery(
    gpa: Allocator,
    m: *rbt.Model,
    clip: *const dance.Clip,
    options: Fleet.Options,
    starts: []const usize,
    actor: ?Actor,
    probe: RecoveryProbe,
    bands: []RecoveryBand,
) !void {
    assertf(bands.len == probe.bandCount(), @src(), "{d} bands for {d} speeds and {d} directions", .{
        bands.len,
        probe.speeds.len,
        PushDirection.count,
    });
    // The probe in its fleet's steps, decisions, and those in the reference's frames: a decision is `decide_every`.
    const decision_frames: usize = options.decide_every;
    const decision_seconds: f32 = secondsPerDecision(clip.frame_time, options.decide_every);
    const probe_steps: ProbeSteps = probe.stepsAt(decision_seconds);
    const total_probe_frames: usize = (probe_steps.settle + probe_steps.watch) * decision_frames;
    // The starts with room for a whole settle and watch, and a decision more, before the clip's end: a start whose
    // clip ran out during the watch would end its episode there, which the probe would misread as a loss.
    //
    // And pushes only where the reference STANDS. The probe asks whether a character comes back when pushed - a
    // question about balance. A push landing while the reference lies on the floor would count a body already down
    // as having kept its reference, though it had no balance to keep. So a start is kept only when, at its push, the
    // reference's head is at least `standing_share` of its highest anywhere in the clip - a share of the clip's own
    // height, so the same rule holds for any clip and any robot. With no head named by the task, every start with
    // room is kept.
    const head_heights: []f32 = try referenceHeadHeights(gpa, m, clip, options) orelse &.{};
    defer gpa.free(head_heights);
    var highest_head: f32 = 0;
    for (head_heights) |height| {
        highest_head = @max(highest_head, height);
    }
    var starts_with_room: ArrayList(usize) = .empty;
    defer starts_with_room.deinit(gpa);
    for (starts) |start_frame| {
        const last_frame_needed: usize = start_frame + total_probe_frames + decision_frames;
        if (last_frame_needed >= clip.frame_count) {
            continue;
        }
        const push_frame: usize = start_frame + probe_steps.settle * decision_frames;
        const is_standing: bool = head_heights.len == 0 or
            head_heights[push_frame] >= probe.standing_share * highest_head;
        if (is_standing) {
            try starts_with_room.append(gpa, start_frame);
        }
    }
    // Every speed from the same starts, each with its own fleet of four characters a start, one band a direction.
    for (probe.speeds, 0..) |push_speed, speed_index| {
        const speed_bands: []RecoveryBand = RecoveryProbe.speedBands(bands, speed_index);
        for (speed_bands, 0..) |*band, direction_index| {
            band.* = .{ .speed = push_speed, .direction = @fromBackingInt(@intCast(direction_index)) };
        }
        if (starts_with_room.items.len == 0) {
            continue;
        }
        try probeSpeed(gpa, m, clip, options, starts_with_room.items, actor, probe, speed_bands);
    }
}

// ------------------------------------------------------------------------------------------------------------------
// THE RETURNS' BOOKS: which clips are the ways back, the rules that choose among them, and what the returns' probe
// reads and writes - its lines, its summaries, its live rises (`ReturnProbe`).
// ------------------------------------------------------------------------------------------------------------------

/// WHICH OF A FLEET's CLIPS ARE THE WAYS BACK (`Fleet.wayMenu`): the get-up, the walk and the run, each with its mirror
/// image where the fleet has one - indices into the fleet's clips, null where it has none. And three lists of rises:
/// a kinematic flow's GET-UPS, each rolled out from a simulated fall - clips past the fleet's trained ones
/// (`Options.trained_clip_end`), which the rule may rise by (`WayRule.rise_from`); a get-up database's takes; the kept
/// rises.
pub const WayClips = struct {
    get_up: ?usize = null,
    get_up_mirrored: ?usize = null,
    walk: ?usize = null,
    walk_mirrored: ?usize = null,
    run: ?usize = null,
    run_mirrored: ?usize = null,
    flow_rises: []const usize = &.{},
    /// A get-up database's takes among the clips, tracked beside the motion's own: motion capture the rule rises by
    /// as it rises by the motion's get-up (`bestRise`).
    database_rises: []const usize = &.{},
    /// Bodies' own rises an earlier run kept, among the clips as ways alone: motion a body really made, which the rule
    /// rises by beside the motion capture (`bestRise`) and counts apart (`RiseOrigin.kept`).
    kept_rises: []const usize = &.{},
};

/// WHAT KIND OF WAY BACK: rising from the floor, walking or running toward home, or home itself.
pub const WayKind = enum(u8) { rise, walk, run, home };

/// WHAT THE RULE RISES BY (`WayRule.rise_from`): the motion's get-up and its mirror image (`mocap`), a kinematic flow's
/// get-ups (`flow` - the motion's where the flow's offer no lying frame), or the lying frame nearest the body among
/// both (`both`). A planner's coded ways rise by the motion's get-up whatever this is: a code reads a side, and the
/// flow's get-ups are no pair of mirror images.
pub const RiseSource = enum { mocap, flow, both };

/// THE PLAINEST RULE FOR CHOOSING A WAY BACK (`Fleet.ruledWay`), by where the character is against its home:
///
///     DOWN   its head under `down_share` of home's head's height       RISE: the get-up from its lying frame nearest
///                                                                       the body's lie, placed on the body
///     FAR    further than `home_distance` from home along the floor,  WALK toward home - the RUN beyond
///            or turned further than `home_turn` from home's heading   `run_distance` - from the frame whose feet
///                                                                       match the body's, placed on the body and
///                                                                       turned so that its next `travel_seconds`
///                                                                       carry it toward home
///     NEAR   neither                                                  HOME: the reference cut back to home
///
/// It is asked every `choice_seconds`. A rise, once begun, plays on until the head is up. A walk or a run is placed on
/// the body again at every choice from the frame it has got to, turned toward home again: a target always a step
/// ahead, steered by where it is put rather than by what the clip does.
pub const WayRule = struct {
    down_share: f32 = 0.5,
    home_distance: f32 = 1.0,
    home_turn: f32 = 0.5 * pi,
    run_distance: f32 = 3.0,
    choice_seconds: f32 = 0.5,
    travel_seconds: f32 = 1.0,
    /// A walk's or a run's frame can begin a way only where its next `travel_seconds` carry the root this far: a frame
    /// that stands still has no direction to turn toward home.
    least_travel_metres: f32 = 0.5,
    /// A frame's match: the feet's squared distances (metres squared), plus the root's tilt from upright squared
    /// (radians squared) times this, plus the root's height's difference squared.
    tilt_weight: f32 = 0.1,
    /// What a rise is taken from (`RiseSource`).
    rise_from: RiseSource = .mocap,
};

/// THE KINDS OF START A RETURNS' PROBE MAKES (`probeReturns`): three ways to begin apart from the reference, and the
/// start that does not.
///
///     on_reference   the character on its reference, untouched - every other kind's twin
///     fallen         the character lying as a get-up lies, its reference standing over it (`Fleet.startFallen`)
///     drifted        the reference's own pose, the reference moved along the floor (`Fleet.startDrifted`)
///     blended        a second of tracking, then the reference blended into another clip's moment
pub const ReturnKind = enum(u8) {
    on_reference,
    fallen,
    drifted,
    blended,
};

/// WHAT COUNTS AS BACK in a returns' probe (`ReturnProbe.ruleAt`), in its fleet's decisions: how long a measure must
/// hold; the head's share of the reference's head's height for GOT UP; the bodies' distance for POSE BACK, and the
/// root's for PLACE BACK, in metres.
pub const ReturnRule = struct {
    hold_steps: u32,
    got_up_share: f32,
    pose_metres: f32,
    place_metres: f32,
};

/// ONE DECISION OF A FOLLOWED START, as the returns' probe reads it (`ReturnFollow.note`).
pub const ReturnReading = struct {
    /// SuperMimic's fall, as the fleet watches it (`Fleet.fallen`).
    fallen: bool = false,
    /// The head's height above the floor, the character's and its reference's, in metres.
    head_height: f32 = 0,
    reference_head_height: f32 = 0,
    /// The bodies SEEN FROM THE ROOT: the mean over the bodies of the distance between each body's position in its
    /// root's frame and its reference's in the reference root's (`TrackingError.pose_position`), in metres - the
    /// body's shape, wherever it stands and however it is tilted.
    pose_distance: f32 = 0,
    /// The root's distance from the reference's (`TrackingError.root_position`), in metres.
    root_distance: f32 = 0,
    /// THE TWIN's DRIFT, in metres: how far the same start left untouched has drifted from its own reference along the
    /// floor - its root's distance from the reference's root, their heights left out - at the same decision while the
    /// twin stays up, and as it was at its last decision up once SuperMimic's fall has caught it: the drift of a
    /// controller tracking, never the distance of one lying on the floor. 0 for the twin itself.
    twin_drift: f32 = 0,
    /// The root's point on the floor, its height 0.
    root_floor: Vec = @splat(0),
    /// The bodies' jerk at the decision, the character's and its reference's (`bodiesJerk`): read once the follow has
    /// two decisions behind this one, for the three velocities a jerk takes.
    has_jerk: bool = false,
    jerk: f32 = 0,
    reference_jerk: f32 = 0,
};

/// ONE START OF A RETURNS' PROBE, MEASURED (`probeReturns`): what kind of start it was, and how it came back - one line
/// of a run's `returns.csv`.
///
/// A measure is BACK once it has held for the rule's hold (`ReturnRule.hold_steps`) - one good decision in the middle
/// of a stumble is not a return. Its time is the decision its hold was complete at, counted from the follow's first
/// (1), and 0 if it never was: a start that holds a measure from its first decision is back at exactly the hold.
pub const ReturnLine = struct {
    kind: ReturnKind = .on_reference,
    /// The judged clip's frame the start's reference begins at.
    start_frame: u32 = 0,
    /// DRIFTED: how far the reference was moved, in metres, and to which side of the character's heading.
    drift_metres: f32 = 0,
    direction: PushDirection = .ahead,
    /// FALLEN: the lying clip's frame the character begins as.
    lying_frame: u32 = 0,
    /// BLENDED: the clip and the frame the blend arrives at.
    arriving_clip: u32 = 0,
    arriving_frame: u32 = 0,
    /// The decisions followed, and a decision's seconds.
    followed_steps: u32 = 0,
    step_seconds: f32 = 0,
    /// STAYED UP: SuperMimic's fall never caught the character in the follow - never so for a fallen start, which
    /// begins on the floor.
    stayed_up: bool = true,
    /// BACK: up, in its pose and in its place at the same decisions - the return itself, the three below at once.
    back_steps: u32 = 0,
    /// GOT UP: the head at the rule's share of the reference's head's height or above.
    got_up_steps: u32 = 0,
    /// POSE BACK: the bodies seen from the root within the rule's distance of the reference's.
    pose_back_steps: u32 = 0,
    /// PLACE BACK: the root within the rule's distance of the reference's, beyond the twin's drift at the decision.
    place_back_steps: u32 = 0,
    /// The root's PATH along the floor from the follow's first decision until its place was back - or until the
    /// follow's end - and the STRAIGHT LINE between the path's two ends, in metres: their ratio is how directly it
    /// went.
    path_metres: f32 = 0,
    straight_metres: f32 = 0,
    /// The bodies' jerk summed over the follow's decisions that read one, the character's and its reference's at the
    /// same decisions (`bodiesJerk`).
    jerk_steps: u32 = 0,
    jerk_sum: f32 = 0,
    reference_jerk_sum: f32 = 0,
    /// THE LIVE PROBE's GET-UPS (`ReturnProbe.live_rises`): how many were asked for the start's own lie, and how many
    /// given - 0 in every other probe.
    live_asked: u32 = 0,
    live_given: u32 = 0,

    pub fn isBack(line: ReturnLine) bool {
        return line.back_steps > 0;
    }

    pub fn gotUp(line: ReturnLine) bool {
        return line.got_up_steps > 0;
    }

    pub fn poseBack(line: ReturnLine) bool {
        return line.pose_back_steps > 0;
    }

    pub fn placeBack(line: ReturnLine) bool {
        return line.place_back_steps > 0;
    }

    /// THE EXCESS JERK: the bodies' jerk over the reference's own at the same decisions - 1 for a character that moves
    /// as its reference moves, more for one that yanks its way back. 0 where the reference read no jerk to compare.
    pub fn excessJerk(line: ReturnLine) f32 {
        if (line.reference_jerk_sum <= 0) {
            return 0;
        }
        return line.jerk_sum / line.reference_jerk_sum;
    }
};

/// THE RETURNS OF ONE KIND, POOLED (`of`): how many starts there were, and how many stayed up, came back, got up, and
/// came back to their pose and to their place - with the decisions each took summed where it did - the paths and
/// straight lines of the starts whose place came back, and every start's jerk and its reference's. Pooled as sums, so
/// a summary of many clips is the sum of theirs and its ratios are of sums: the path over the straight line, the jerk
/// over the reference's.
pub const ReturnSummary = struct {
    starts: usize = 0,
    stayed_up: usize = 0,
    back: usize = 0,
    got_up: usize = 0,
    pose_back: usize = 0,
    place_back: usize = 0,
    back_steps_sum: u64 = 0,
    got_up_steps_sum: u64 = 0,
    pose_back_steps_sum: u64 = 0,
    place_back_steps_sum: u64 = 0,
    step_seconds: f32 = 0,
    path_metres_sum: f32 = 0,
    straight_metres_sum: f32 = 0,
    jerk_sum: f32 = 0,
    reference_jerk_sum: f32 = 0,
    /// The live probe's get-ups asked and given, summed (`ReturnLine.live_asked`).
    live_asked: u64 = 0,
    live_given: u64 = 0,

    /// The lines of `kind` among `lines`, pooled.
    pub fn of(lines: []const ReturnLine, kind: ReturnKind) ReturnSummary {
        var summary: ReturnSummary = .{};
        for (lines) |line| {
            if (line.kind != kind) {
                continue;
            }
            summary.starts += 1;
            summary.live_asked += line.live_asked;
            summary.live_given += line.live_given;
            summary.step_seconds = line.step_seconds;
            summary.stayed_up += @intFromBool(line.stayed_up);
            summary.back += @intFromBool(line.isBack());
            summary.back_steps_sum += line.back_steps;
            summary.got_up += @intFromBool(line.gotUp());
            summary.pose_back += @intFromBool(line.poseBack());
            summary.place_back += @intFromBool(line.placeBack());
            summary.got_up_steps_sum += line.got_up_steps;
            summary.pose_back_steps_sum += line.pose_back_steps;
            summary.place_back_steps_sum += line.place_back_steps;
            summary.jerk_sum += line.jerk_sum;
            summary.reference_jerk_sum += line.reference_jerk_sum;
            if (line.placeBack()) {
                summary.path_metres_sum += line.path_metres;
                summary.straight_metres_sum += line.straight_metres;
            }
        }
        return summary;
    }

    /// `count` of the starts, as a share of them; 0 with none.
    pub fn share(summary: ReturnSummary, count: usize) f32 {
        if (summary.starts == 0) {
            return 0;
        }
        return _f32(count) / _f32(summary.starts);
    }

    /// The mean seconds over `count` starts of `steps_sum` decisions; 0 with none.
    pub fn meanSeconds(summary: ReturnSummary, steps_sum: u64, count: usize) f32 {
        if (count == 0) {
            return 0;
        }
        const mean_steps: f32 = _f32(steps_sum) / _f32(count);
        return mean_steps * summary.step_seconds;
    }

    /// The paths of the starts whose place came back over their straight lines: 1 for a walk straight back.
    pub fn pathRatio(summary: ReturnSummary) f32 {
        if (summary.straight_metres_sum <= 0) {
            return 0;
        }
        return summary.path_metres_sum / summary.straight_metres_sum;
    }

    /// The bodies' jerk over the reference's (`ReturnLine.excessJerk`), pooled.
    pub fn excessJerk(summary: ReturnSummary) f32 {
        if (summary.reference_jerk_sum <= 0) {
            return 0;
        }
        return summary.jerk_sum / summary.reference_jerk_sum;
    }
};

/// A MEASURE's HOLD at one decision (`ReturnFollow.note`): its streak of decisions grown while it holds, broken where
/// it does not; the first time the streak reaches `hold_steps`, the measure is back, at `decision` (`back_steps`). A
/// measure back stays back.
fn holdMeasure(
    streak: *u32,
    holds: bool,
    hold_steps: u32,
    decision: u32,
    back_steps: *u32,
) void {
    if (back_steps.* > 0) {
        return;
    }
    if (!holds) {
        streak.* = 0;
        return;
    }
    streak.* += 1;
    if (streak.* >= hold_steps) {
        back_steps.* = decision;
    }
}

/// ONE START FOLLOWED by a returns' probe: its line so far (`ReturnLine`), each measure's streak of decisions held, and
/// the root's first and latest points on the floor.
pub const ReturnFollow = struct {
    line: ReturnLine,
    back_streak: u32 = 0,
    got_up_streak: u32 = 0,
    pose_streak: u32 = 0,
    place_streak: u32 = 0,
    root_first: Vec = @splat(0),
    root_last: Vec = @splat(0),

    /// One decision of the follow, as read (`reading`), measured by `rule`: the fall, the path, the three measures
    /// each held (`holdMeasure`) and the three at once, the jerk.
    pub fn note(follow: *ReturnFollow, reading: ReturnReading, rule: ReturnRule) void {
        const line: *ReturnLine = &follow.line;
        line.followed_steps += 1;
        const decision: u32 = line.followed_steps;
        if (reading.fallen) {
            line.stayed_up = false;
        }
        // The path: from the first decision's point, a segment each decision until the place is back.
        if (decision == 1) {
            follow.root_first = reading.root_floor;
            follow.root_last = reading.root_floor;
        }
        if (!line.placeBack()) {
            line.path_metres += length3(reading.root_floor - follow.root_last);
            line.straight_metres = length3(reading.root_floor - follow.root_first);
        }
        follow.root_last = reading.root_floor;
        // The three measures, each held.
        const up_height: f32 = rule.got_up_share * reading.reference_head_height;
        const is_up: bool = reading.head_height >= up_height;
        holdMeasure(&follow.got_up_streak, is_up, rule.hold_steps, decision, &line.got_up_steps);
        const is_posed: bool = reading.pose_distance <= rule.pose_metres;
        holdMeasure(&follow.pose_streak, is_posed, rule.hold_steps, decision, &line.pose_back_steps);
        const place_reach: f32 = rule.place_metres + reading.twin_drift;
        const is_placed: bool = reading.root_distance <= place_reach;
        holdMeasure(&follow.place_streak, is_placed, rule.hold_steps, decision, &line.place_back_steps);
        const is_back: bool = is_up and is_posed and is_placed;
        holdMeasure(&follow.back_streak, is_back, rule.hold_steps, decision, &line.back_steps);
        // The jerk, where it can be read.
        if (reading.has_jerk) {
            line.jerk_steps += 1;
            line.jerk_sum += reading.jerk;
            line.reference_jerk_sum += reading.reference_jerk;
        }
    }
};

/// THE BODIES' JERK at one decision, in m/s^3: each body's (`rootJerk` - the second difference of its last three
/// velocities, over the decision's seconds squared) summed over the bodies, the whole body's yank at once.
pub fn bodiesJerk(
    velocities_before_last: []const Vec,
    velocities_last: []const Vec,
    velocities_now: []const Vec,
    decision_seconds: f32,
) f32 {
    const body_count: usize = velocities_now.len;
    const same_bodies: bool = velocities_before_last.len == body_count and velocities_last.len == body_count;
    assertf(same_bodies, @src(), "velocities of {d}, {d} and {d} bodies", .{
        velocities_before_last.len,
        velocities_last.len,
        body_count,
    });
    var jerk_sum: f32 = 0;
    for (velocities_before_last, velocities_last, velocities_now) |before_last, last, now| {
        jerk_sum += rootJerk(before_last, last, now, decision_seconds);
    }
    return jerk_sum;
}

/// ONE VARIANT OF A RETURNS' PROBE's START (`ReturnProbe.variantAt`): its kind, and a drifted one's distance and side.
pub const ReturnVariant = struct {
    kind: ReturnKind,
    drift_metres: f32 = 0,
    direction: PushDirection = .ahead,
};

/// A returns' probe's durations in its fleet's decisions (`ReturnProbe.stepsAt`).
pub const ReturnSteps = struct {
    follow: u32,
    blend_settle: u32,
    blend_follow: u32,

    /// Every decision the probe steps: the longer of the follow and a blended start's settle and follow.
    pub fn total(steps: ReturnSteps) u32 {
        const blended_steps: u32 = steps.blend_settle + steps.blend_follow;
        return @max(steps.follow, blended_steps);
    }

    /// The decision a kind's follow begins after: a blended start's at its blend, every other at its start.
    pub fn beginOf(steps: ReturnSteps, kind: ReturnKind) u32 {
        return if (kind == .blended) steps.blend_settle else 0;
    }

    /// How many decisions a kind is followed for.
    pub fn lengthOf(steps: ReturnSteps, kind: ReturnKind) u32 {
        return if (kind == .blended) steps.blend_follow else steps.follow;
    }
};

/// A SLOT FOR GET-UPS MADE WHILE A FLEET RUNS: a clip of `frame_count` frames `frame_seconds` apart, kept past every
/// clip the fleet trains on (`Fleet.Options.trained_clip_end`) - a way's alone - every frame `model`'s reference pose
/// until a get-up is written into it (`writeSlotClip`). It is rewritten in place: a fleet holding it sees each get-up
/// once its roots are refreshed (`Fleet.refreshClipRoots`). The trainer's live get-ups, the returns' live probe
/// (`ReturnProbe.live_rises`) and the lab's shown character each keep theirs. Memory: with `gpa`, freed by the clip's
/// `deinit`.
pub fn slotClipOf(
    gpa: Allocator,
    model: *const rbt.Model,
    frame_count: usize,
    frame_seconds: f32,
) !dance.Clip {
    const pose: []const f32 = model.reference_joint_positions;
    const nq: usize = pose.len;
    const targets: []f32 = try gpa.alloc(f32, frame_count * nq);
    errdefer gpa.free(targets);
    for (0..frame_count) |frame| {
        @memcpy(targets[frame * nq ..][0..nq], pose);
    }
    const residual: []f32 = try gpa.alloc(f32, frame_count);
    errdefer gpa.free(residual);
    @memset(residual, 0);
    const residual_body: []u32 = try gpa.alloc(u32, frame_count);
    @memset(residual_body, 0);
    const slot: dance.Clip = .{
        .gpa = gpa,
        .frame_count = frame_count,
        .frame_time = frame_seconds,
        .nq = nq,
        .targets = targets,
        .residual = residual,
        .residual_body = residual_body,
    };
    return slot;
}

/// A GET-UP WRITTEN INTO A SLOT (`slotClipOf`): `getup`'s frames from the slot's first, a get-up shorter than the
/// slot held at its last frame to the slot's end - the body standing, once risen and held, until it goes home. The
/// two agree on their poses' numbers and their frames' time.
pub fn writeSlotClip(slot: *dance.Clip, getup: *const dance.Clip) void {
    const nq: usize = slot.nq;
    const fits: bool = getup.nq == nq and getup.frame_count > 0 and @abs(getup.frame_time - slot.frame_time) < 1.0e-6;
    assertf(fits, @src(), "a get-up of {d} frames of {d} numbers {d} s apart into a slot of {d} {d} s apart", .{
        getup.frame_count,
        getup.nq,
        getup.frame_time,
        nq,
        slot.frame_time,
    });
    for (0..slot.frame_count) |frame| {
        const source_frame: usize = @min(frame, getup.frame_count - 1);
        @memcpy(slot.targets[frame * nq ..][0..nq], getup.pose(source_frame));
        slot.residual[frame] = getup.residual[source_frame];
        slot.residual_body[frame] = getup.residual_body[source_frame];
    }
}

/// WHAT ASKING FOR A LIVE GET-UP CAME TO (`LiveRiseAsk`): one given, written into the slot; none whose head rose; or
/// every one that rose refused by the audit.
pub const LiveRiseOutcome = enum(u8) { given, not_risen, refused };

/// ONE BODY ASKED A GET-UP OF (`LiveRises.give`): its joint coordinates as its physics has them, the slot its get-up is
/// written into (`writeSlotClip`), and - written by the source - what came of it and, given, the get-up's own frames:
/// from its first to the last before the slot holds it.
pub const LiveRiseAsk = struct {
    coordinates: []const f32,
    slot: *dance.Clip,
    outcome: LiveRiseOutcome = .not_risen,
    frames: u32 = 0,
};

/// A SOURCE OF GET-UPS MADE FOR A BODY's OWN LIE (`ReturnProbe.live_rises`): bodies on the floor, each given a get-up
/// that begins at its own pose, written into its slot - a clip of `slot_frames` frames `frame_seconds` apart, which the
/// probe makes (`slotClipOf`) - or told why none (`LiveRiseAsk`). What makes them is the caller's: the trainer's kept
/// flow, sampled on its pipe. An interface as `Actor` is: a context and the function given it.
pub const LiveRises = struct {
    context: *anyopaque,
    slot_frames: u32,
    frame_seconds: f32,
    give: *const fn (
        context: *anyopaque,
        gpa: Allocator,
        asks: []LiveRiseAsk,
    ) anyerror!void,
};

/// THE RETURNS' PROBE (`probeReturns`): how a controller comes back to its reference from apart - fallen, drifted, its
/// reference blended away - every start followed for a few seconds and measured as it goes (`ReturnFollow`), beside
/// its twin left on the reference. Every duration is in seconds, counted in its fleet's decisions (`stepsAt`).
pub const ReturnProbe = struct {
    /// How long a start is followed - a blended one from its blend, every other from its start.
    follow_seconds: f32 = 6.0,
    blend_follow_seconds: f32 = 3.0,
    /// A blended start tracks this long before its blend, and the blend lasts `blend_seconds`.
    blend_settle_seconds: f32 = 1.0,
    blend_seconds: f32 = 0.3,
    /// The drifted starts' distances, in metres: each in the four directions of `PushDirection`.
    drift_metres: []const f32 = &.{ 1.0, 2.0, 3.0 },
    /// How long a measure must hold to be back.
    hold_seconds: f32 = 0.5,
    /// GOT UP's share of the reference's head's height; POSE BACK's and PLACE BACK's distances, in metres.
    got_up_share: f32 = 0.8,
    pose_metres: f32 = 0.10,
    place_metres: f32 = 0.5,
    /// Starts only where the reference STANDS - its head at least this share of its highest in the judged clip, as
    /// the recovery probe's pushes - and the lying clip's LYING frames: its head at most this share of its highest.
    standing_share: f32 = 0.8,
    lying_share: f32 = 0.3,
    /// How many arriving moments a blended start draws before it falls back to its own motion (`drawReturnBlend`).
    blend_draws: u32 = 32,
    /// THE WAYS' PROBE: with `ways` given - indices into the probe's clips - every fallen and drifted start follows the
    /// plainest rule's ways back (`WayRule`, `ruledWay`): it rises while down, walks or runs toward home while far,
    /// and goes home when near, the rule asked every `way_rule.choice_seconds`. Everything is measured against home
    /// (`Fleet.homeReferenceAt`): how often the tracker comes back when a way back is shown to it - the ceiling of
    /// what plans that choose among the same ways can find. Null: the plain probe.
    ways: ?WayClips = null,
    way_rule: WayRule = .{},
    /// THE LIVE PROBE: with `ways` and `live_rises` both given, every fallen start rises by get-ups made for its own
    /// lie (`LiveRises`) and never by the rule's: at its first decision - lying as the lying clip lies, its lie - a
    /// get-up is asked for its pose, and, given, written into a slot of the start's own among the probe's clips and
    /// begun as its way, placed on its own trajectory frame. One not given is asked for again `live_retry_seconds`
    /// later from wherever the body lies; one played to its end under a body still down, at once. The walks, the runs
    /// and home are the rule's, as in the ways' probe. Only the fallen starts and their twins are followed: a get-up is
    /// what a body on the floor is asked. Null: the rule's rises.
    live_rises: ?LiveRises = null,
    live_retry_seconds: f32 = 1.0,

    /// HOW MANY VARIANTS A START HAS: its twin on the reference; a fallen one where the probe has lying frames; a
    /// drifted one for each distance and direction; and a blended one - in that order (`variantAt`). The live probe's,
    /// the twin and the fallen alone.
    pub fn variantCount(probe: ReturnProbe, has_lying: bool) usize {
        const fallen_count: usize = @intFromBool(has_lying);
        if (probe.live_rises != null) {
            return 1 + fallen_count;
        }
        const drifted_count: usize = probe.drift_metres.len * PushDirection.count;
        return 1 + fallen_count + drifted_count + 1;
    }

    /// The variant at `index` of `variantCount`'s order, the drifted ones distance by distance, each distance's four
    /// directions in `PushDirection`'s order.
    pub fn variantAt(probe: ReturnProbe, has_lying: bool, index: usize) ReturnVariant {
        assertf(index < probe.variantCount(has_lying), @src(), "variant {d} of {d}", .{
            index,
            probe.variantCount(has_lying),
        });
        if (index == 0) {
            return .{ .kind = .on_reference };
        }
        const fallen_count: usize = @intFromBool(has_lying);
        if (index <= fallen_count) {
            return .{ .kind = .fallen };
        }
        const drifted_index: usize = index - 1 - fallen_count;
        const drifted_count: usize = probe.drift_metres.len * PushDirection.count;
        if (drifted_index >= drifted_count) {
            return .{ .kind = .blended };
        }
        const distance_index: usize = drifted_index / PushDirection.count;
        const direction_index: usize = drifted_index % PushDirection.count;
        const variant: ReturnVariant = .{
            .kind = .drifted,
            .drift_metres = probe.drift_metres[distance_index],
            .direction = @fromBackingInt(@intCast(direction_index)),
        };
        return variant;
    }

    /// The most characters a probe's fleet holds for `start_count` starts: every variant of every start - fewer where
    /// starts are dropped for room, or the lying clip has no lying frames. What an actor that keeps a row per
    /// character is made for.
    pub fn charactersFor(probe: ReturnProbe, start_count: usize, has_lying: bool) usize {
        return start_count * probe.variantCount(has_lying);
    }

    /// The probe's durations in decisions of `step_seconds` (`stepsIn`), each rounded to the nearest.
    pub fn stepsAt(probe: ReturnProbe, step_seconds: f32) ReturnSteps {
        return .{
            .follow = stepsIn(probe.follow_seconds, step_seconds),
            .blend_settle = stepsIn(probe.blend_settle_seconds, step_seconds),
            .blend_follow = stepsIn(probe.blend_follow_seconds, step_seconds),
        };
    }

    /// What counts as back, its hold in decisions of `step_seconds` - at least one.
    pub fn ruleAt(probe: ReturnProbe, step_seconds: f32) ReturnRule {
        const hold_steps: u32 = @max(stepsIn(probe.hold_seconds, step_seconds), 1);
        return .{
            .hold_steps = hold_steps,
            .got_up_share = probe.got_up_share,
            .pose_metres = probe.pose_metres,
            .place_metres = probe.place_metres,
        };
    }
};

/// THE MOMENT A BLENDED START's REFERENCE ARRIVES AT (`probeReturns`), drawn by the probe's own numbers - the
/// character the world, the attempt the counter (`rbt.drawBelow`): a clip among the fleet's but the judged one (the
/// judged one where it is alone), and a frame that leaves the rest of the follow after it, `follow_frames_left` and a
/// decision. A draw is kept where it keeps the reference's root within the blend's reach (`rbt.blendKeepsTheRoot`),
/// as a training's blend is. None kept in `blend_draws` attempts, the reference blends into its own motion where it
/// stands - a blend that changes nothing, written down as such.
fn drawReturnBlend(
    fleet: *const Fleet,
    character: usize,
    judged_clip: usize,
    follow_frames_left: usize,
    blend_draws: u32,
) rbt.DrawnBlend {
    // The clips a blend may arrive in: every one before the ways' alone (`Fleet.trainedClipEnd`).
    const clip_count: usize = fleet.trainedClipEnd();
    const has_others: bool = clip_count > 1;
    const clip_choices: u32 = @intCast(if (has_others) clip_count - 1 else 1);
    const settings: rbt.BlendSettings = fleet.blendSettings();
    const head: rbt.ReferencePlayhead = fleet.playheads[character];
    const root_now: rbt.Pose = fleet.clipRootAt(judged_clip, head);
    const world: u32 = @intCast(character);
    const frames_needed: usize = follow_frames_left + fleet.options.decide_every + 1;
    for (0..blend_draws) |attempt| {
        const counter: u32 = @intCast(attempt);
        const drawn_index: usize = rbt.drawBelow(fleet.draw_seed, world, counter, .blend_clip, 0, clip_choices);
        // The judged clip left out of the draw: the indices from it on shifted past it.
        const skips_judged: bool = has_others and drawn_index >= judged_clip;
        const clip_index: usize = if (skips_judged) drawn_index + 1 else drawn_index;
        const clip: *const dance.Clip = fleet.clips[clip_index];
        if (clip.frame_count <= frames_needed + 1) {
            continue;
        }
        // Frames from 1 to the clip's count less what the follow needs after it.
        const frame_choices: u32 = @intCast(clip.frame_count - frames_needed - 1);
        const frame: u32 = 1 + rbt.drawBelow(fleet.draw_seed, world, counter, .blend_frame, 0, frame_choices);
        const root_then: rbt.Pose = fleet.clipRootAt(clip_index, .{ .origin = frame });
        if (rbt.blendKeepsTheRoot(settings, root_now.pos[2], root_then.pos[2])) {
            return .{ .is_blended = true, .clip = @intCast(clip_index), .frame = frame };
        }
    }
    const judged: *const dance.Clip = fleet.clips[judged_clip];
    const last_frame: u32 = @intCast(judged.frame_count - 1);
    const time: rbt.ClipTime = head.clipTime(last_frame);
    return .{ .is_blended = true, .clip = @intCast(judged_clip), .frame = time.frame };
}

/// The frames of `clip` its pose LIES at - the head at most `lying_share` of its highest anywhere in the clip
/// (`referenceHeadHeights`) - that a start can begin at, a decision of `decision_frames` left after them. Memory:
/// `gpa`, the caller's to free.
fn lyingFrames(
    gpa: Allocator,
    m: *rbt.Model,
    clip: *const dance.Clip,
    options: Fleet.Options,
    lying_share: f32,
) ![]usize {
    const head_heights: []f32 = try referenceHeadHeights(gpa, m, clip, options) orelse &.{};
    defer gpa.free(head_heights);
    var highest_head: f32 = 0;
    for (head_heights) |height| {
        highest_head = @max(highest_head, height);
    }
    const lying_height: f32 = lying_share * highest_head;
    const decision_frames: usize = options.decide_every;
    var frames: ArrayList(usize) = .empty;
    errdefer frames.deinit(gpa);
    for (head_heights, 0..) |height, frame| {
        const is_startable: bool = frame >= 1 and frame + decision_frames < clip.frame_count;
        if (is_startable and height <= lying_height) {
            try frames.append(gpa, frame);
        }
    }
    return frames.toOwnedSlice(gpa);
}

/// The first of `clips` with frames its pose lies at (`lyingFrames`, the head at most `lying_share` of its highest): a
/// run's get-up, where it has one - the clip the returns' probe's fallen starts lie as. Null where none lies. Memory:
/// `gpa`, for the search alone.
pub fn firstLyingClip(
    gpa: Allocator,
    m: *rbt.Model,
    clips: []const *const dance.Clip,
    options: Fleet.Options,
    lying_share: f32,
) !?usize {
    for (clips, 0..) |clip, clip_index| {
        const frames: []usize = try lyingFrames(gpa, m, clip, options, lying_share);
        defer gpa.free(frames);
        if (frames.len > 0) {
            return clip_index;
        }
    }
    return null;
}

/// HOW A BODY LIES (`lieOf`), as a run's report splits the returns' probe's fallen starts by it
/// (`robot_lab.RunsReport`, B562): on its back, its front to the sky; on a side; on its front, its face to the floor.
pub const Lie = enum(u8) {
    face_up,
    on_a_side,
    face_down,

    /// The words a report writes it in.
    pub fn text(lie: Lie) []const u8 {
        return switch (lie) {
            .face_up => "face up",
            .on_a_side => "on a side",
            .face_down => "face down",
        };
    }
};

/// The lie of a body lying with its root at `rotation` (`Lie`), the root's facing `root_facing` in its own frame
/// (`rbt.rootAxisAtRest` of the task's `rest_facing`, as `Fleet.root_facing`): the facing turned into the world, its
/// vertical part against a half - the front within 60 degrees of straight up, of straight down, or between. Of a body
/// standing the front is level, and reads as a side: only a lying body's lie means anything.
pub fn lieOf(rotation: Quat, root_facing: Vec) Lie {
    const facing_in_world: Vec = rotate(rotation, root_facing);
    const facing_up: f32 = facing_in_world[2];
    // cos 60 degrees: the steepest a front may be off straight up or down and still face that way.
    const steep: f32 = 0.5;
    if (facing_up > steep) {
        return .face_up;
    }
    if (facing_up < -steep) {
        return .face_down;
    }
    return .on_a_side;
}

/// The lie of each frame of `clip` (`lieOf`): its root's rotation read from the frame's coordinates, the root a free
/// one; the root's facing from the task's `rest_facing`. A table as long as the clip. Memory: `gpa`, the caller's to
/// free.
pub fn clipLies(
    gpa: Allocator,
    m: *const rbt.Model,
    clip: *const dance.Clip,
    rest_facing: Vec,
) ![]Lie {
    const root: u32 = rbt.rootBody(m);
    const root_joint: u32 = m.body_first_joint[root];
    assertf(m.joint_type[root_joint] == .free, @src(), "clipLies: the root's joint is a {t}, not free", .{
        m.joint_type[root_joint],
    });
    const root_facing: Vec = rbt.rootAxisAtRest(m.body_rest_rotation[root], rest_facing);
    const lies: []Lie = try gpa.alloc(Lie, clip.frame_count);
    for (lies, 0..) |*lie, frame| {
        const coordinates: []const f32 = clip.targets[frame * clip.nq ..][0..clip.nq];
        const rotation: Quat = rbt.readJointCoordinates(m, root_joint, coordinates).freeOrientation();
        lie.* = lieOf(rotation, root_facing);
    }
    return lies;
}

// ------------------------------------------------------------------------------------------------------------------
// THE WAYS BACK FROM THE CLIPS: a menu of the tracker's own motions - the get-up, the walk, the run, each with its
// mirror image - and the plainest rule that chooses among them (`Fleet.ruledWay`). A way is begun with
// `Fleet.beginWay`: a moment of a clip, placed on the floor.
// ------------------------------------------------------------------------------------------------------------------

/// ONE FRAME OF A WAY's CLIP, as a way's first frame is matched to a body: the frame; the clip's root on its own
/// trajectory frame (`rbt.rootOnTrajectory`: its height and its tilt, whatever its heading); the two feet seen from
/// that trajectory frame; and the trajectory frame's travel over the rule's `travel_seconds`, seen from it too.
pub const WayFrame = struct {
    frame: u32,
    root_on_trajectory: rbt.Pose,
    feet: [2]Vec,
    travel: Vec,
};

/// A WAY's CLIP AND THE FRAMES IT CAN BEGIN AT (`Fleet.wayMenu`).
pub const WayClipFrames = struct {
    clip: usize,
    frames: []WayFrame,
};

/// THE MENU OF WAYS BACK (`Fleet.wayMenu`): for each kind, its clip and its mirror image's, each with the frames a way
/// can begin at - a rise's the get-up's lying frames, a walk's and a run's every frame that travels far enough - and
/// the rule that chooses among them. Beside them, three lists of rises, each clip with its lying frames: a kinematic
/// flow's get-ups (`WayClips.flow_rises`), what the rule rises by when it rises from the flow (`bestRise`); a get-up
/// database's takes (`WayClips.database_rises`), motion capture risen by as the motion's get-up is; and the kept rises
/// (`WayClips.kept_rises`), bodies' own rises risen by beside them. Freed with `deinit`.
pub const WayMenu = struct {
    rises: [2]?WayClipFrames = .{ null, null },
    walks: [2]?WayClipFrames = .{ null, null },
    runs: [2]?WayClipFrames = .{ null, null },
    flow_rises: []?WayClipFrames = &.{},
    database_rises: []?WayClipFrames = &.{},
    kept_rises: []?WayClipFrames = &.{},
    rule: WayRule = .{},

    /// The menu's clips of `kind`: a clip and its mirror image, either absent. Home has none.
    pub fn clipsOf(menu: *const WayMenu, kind: WayKind) []const ?WayClipFrames {
        return switch (kind) {
            .rise => &menu.rises,
            .walk => &menu.walks,
            .run => &menu.runs,
            .home => &.{},
        };
    }

    /// Whether the menu has some clip of `kind`.
    pub fn hasKind(menu: *const WayMenu, kind: WayKind) bool {
        for (menu.clipsOf(kind)) |maybe_clip| {
            if (maybe_clip != null) {
                return true;
            }
        }
        return false;
    }

    /// WHICH SIDE OF `kind` CLIP `clip` IS - 0 the menu's first, 1 its mirror image (`WayCode.side`) - null where it
    /// is neither of the kind's clips.
    pub fn sideOf(menu: *const WayMenu, kind: WayKind, clip: usize) ?usize {
        for (menu.clipsOf(kind), 0..) |maybe_clip, side| {
            const clip_frames: WayClipFrames = maybe_clip orelse continue;
            if (clip_frames.clip == clip) {
                return side;
            }
        }
        return null;
    }

    /// Frees every clip's frames and the lists of the flow's get-ups, the database's takes and the kept rises (`gpa`,
    /// as `Fleet.wayMenu` allocated them).
    pub fn deinit(menu: *WayMenu, gpa: Allocator) void {
        const kinds = [3]WayKind{ .rise, .walk, .run };
        for (kinds) |kind| {
            for (menu.clipsOf(kind)) |maybe_clip| {
                if (maybe_clip) |clip_frames| {
                    gpa.free(clip_frames.frames);
                }
            }
        }
        const lists = [3][]?WayClipFrames{ menu.flow_rises, menu.database_rises, menu.kept_rises };
        for (lists) |list| {
            for (list) |maybe_clip| {
                if (maybe_clip) |clip_frames| {
                    gpa.free(clip_frames.frames);
                }
            }
            if (list.len > 0) {
                gpa.free(list);
            }
        }
        menu.* = undefined;
    }
};

/// WHAT IS ASKED OF A CHARACTER's REFERENCE NOW - by the rule (`ruledWay`) or by a noise's code (`codedWays`): nothing
/// new; a way begun, of a kind; or home.
pub const RuledWay = union(enum) {
    keep,
    begin: struct { kind: WayKind, way: rbt.Way },
    home,
};

/// Whether `way` is a rise by one of `list`'s clips - the menu's flow get-ups, or its kept rises.
fn isRiseAmong(list: []const ?WayClipFrames, way: RuledWay) bool {
    const rise_clip: usize = switch (way) {
        .begin => |begun| if (begun.kind == .rise) begun.way.clip else return false,
        else => return false,
    };
    for (list) |maybe_clip| {
        const clip_frames: WayClipFrames = maybe_clip orelse continue;
        if (clip_frames.clip == rise_clip) {
            return true;
        }
    }
    return false;
}

/// Whether `way` is a rise by one of `menu`'s flow get-ups (`WayMenu.flow_rises`) - what the rule's choices are
/// counted by.
pub fn isFlowRise(menu: *const WayMenu, way: RuledWay) bool {
    return isRiseAmong(menu.flow_rises, way);
}

/// Whether `way` is a rise by one of `menu`'s kept rises (`WayMenu.kept_rises`): a rise of `RiseOrigin.kept`.
pub fn isKeptRise(menu: *const WayMenu, way: RuledWay) bool {
    return isRiseAmong(menu.kept_rises, way);
}

/// A body's tilt and its two feet, as a way's frame is matched to it (`Fleet.bodyForMatching`): its root on its own
/// trajectory frame, and the feet seen from that frame - the clip's frames are read the same way (`WayFrame`).
const MatchedBody = struct {
    root_on_trajectory: rbt.Pose,
    feet: [2]Vec,
};

/// HOW FAR A FRAME IS FROM A BODY (`WayRule.tilt_weight`): the feet's squared distances, the roots' tilts' angle
/// squared times the weight, the roots' heights' difference squared. With no feet to read, the tilt and the height.
fn wayFrameCost(rule: WayRule, body: MatchedBody, frame: WayFrame, has_feet: bool) f32 {
    const tilt_angle: f32 = angleBetween(body.root_on_trajectory.rot, frame.root_on_trajectory.rot);
    const height_difference: f32 = body.root_on_trajectory.pos[2] - frame.root_on_trajectory.pos[2];
    var cost: f32 = rule.tilt_weight * tilt_angle * tilt_angle + height_difference * height_difference;
    if (has_feet) {
        for (body.feet, frame.feet) |body_foot, frame_foot| {
            const foot_gap: Vec = body_foot - frame_foot;
            cost += dot3(foot_gap, foot_gap);
        }
    }
    return cost;
}

/// A FRAME CHOSEN TO BEGIN A WAY AT: its clip, the frame, and how far it is from the body (`wayFrameCost`).
const ChosenFrame = struct {
    clip: usize,
    frame: WayFrame,
    cost: f32,
};

/// THE BEST FRAME TO BEGIN A WAY OF ONE KIND AT, among a clip and its mirror image (`clips`) - or among several clips,
/// for the lists of rises: the lowest `wayFrameCost`, the first found on a tie; null where no clip is there.
fn bestWayFrame(
    rule: WayRule,
    clips: []const ?WayClipFrames,
    body: MatchedBody,
    has_feet: bool,
) ?ChosenFrame {
    var best: ?ChosenFrame = null;
    var best_cost: f32 = 0;
    for (clips) |maybe_clip| {
        const clip_frames: WayClipFrames = maybe_clip orelse continue;
        for (clip_frames.frames) |frame| {
            const cost: f32 = wayFrameCost(rule, body, frame, has_feet);
            const is_better: bool = best == null or cost < best_cost;
            if (is_better) {
                best = .{ .clip = clip_frames.clip, .frame = frame, .cost = cost };
                best_cost = cost;
            }
        }
    }
    return best;
}

/// The nearer of two chosen frames - either absent - the first kept on a tie.
fn nearerFrame(first: ?ChosenFrame, second: ?ChosenFrame) ?ChosenFrame {
    const first_chosen: ChosenFrame = first orelse return second;
    const second_chosen: ChosenFrame = second orelse return first_chosen;
    return if (second_chosen.cost < first_chosen.cost) second_chosen else first_chosen;
}

/// THE RULE's RISE for a body matched as `body`: the lying frame nearest it (`wayFrameCost`) among the clips the rule
/// rises from (`WayRule.rise_from`) - the motion capture's (the motion's get-up and its mirror image, the get-up
/// database's takes where the run tracks them, and the kept rises beside them: motion a body really made), the flow's
/// get-ups, or both, the nearer of the two; the motion capture's where the flow's offer no lying frame. A tie keeps
/// the motion's get-up, then the database's, then a kept rise. Null where none is there.
fn bestRise(menu: *const WayMenu, body: MatchedBody) ?ChosenFrame {
    const rule: WayRule = menu.rule;
    const asks_flow: bool = rule.rise_from != .mocap;
    const flow_rise: ?ChosenFrame = if (asks_flow) bestWayFrame(rule, menu.flow_rises, body, false) else null;
    const asks_motion: bool = rule.rise_from != .flow or flow_rise == null;
    if (!asks_motion) {
        return flow_rise;
    }
    const own_rise: ?ChosenFrame = bestWayFrame(rule, &menu.rises, body, false);
    const database_rise: ?ChosenFrame = bestWayFrame(rule, menu.database_rises, body, false);
    const kept_rise: ?ChosenFrame = bestWayFrame(rule, menu.kept_rises, body, false);
    const captured_rise: ?ChosenFrame = nearerFrame(own_rise, database_rise);
    const motion_rise: ?ChosenFrame = nearerFrame(captured_rise, kept_rise);
    return nearerFrame(motion_rise, flow_rise);
}

/// THE FRAME OF THE FLOOR A WALK OR A RUN IS PLACED ON (`rbt.Way.trajectory`) so that its next seconds carry it toward
/// home: at the body's point on the floor, turned about the vertical so that the frame's travel - `travel`, seen from
/// its own trajectory frame - points along `toward_home`. If the frame's travel points at angle a in its trajectory
/// frame and home lies at angle b in the world, the frame placed at heading b - a carries the way along b.
fn wayTrajectoryTowardHome(
    body_floor_point: Vec,
    travel: Vec,
    toward_home: Vec,
) rbt.ReferencePlacement {
    const travel_angle: f32 = atan2Rad(travel[1], travel[0]);
    const home_angle: f32 = atan2Rad(toward_home[1], toward_home[0]);
    const heading: f32 = home_angle - travel_angle;
    const placed: rbt.Pose = .{ .pos = body_floor_point, .rot = quatFromAxisAngle(vec(0, 0, 1), heading) };
    return .ofFloorPose(placed);
}

/// A point seen from a frame of the floor: `point` less the frame's position, turned back by its rotation.
fn seenFrom(frame: rbt.Pose, point: Vec) Vec {
    return rotate(conjugate(frame.rot), point - frame.pos);
}

/// HOW FAR A CLIP's TRAJECTORY FRAME TRAVELS from `frame` over `travel_frames`, seen from its trajectory frame at
/// `frame` (`rbt.trajectoryOf` of the clip's root, `Fleet.clipRootAt`): which way, and how far, the clip goes next.
fn wayTravelOf(
    fleet: *const Fleet,
    clip_index: usize,
    frame: usize,
    travel_frames: usize,
) Vec {
    const later_frame: usize = frame + travel_frames;
    const root_now: rbt.Pose = fleet.clipRootAt(clip_index, .{ .origin = @intCast(frame), .speed = 1 });
    const root_later: rbt.Pose = fleet.clipRootAt(clip_index, .{ .origin = @intCast(later_frame), .speed = 1 });
    const trajectory_now: rbt.Pose = rbt.trajectoryOf(root_now);
    const trajectory_later: rbt.Pose = rbt.trajectoryOf(root_later);
    return seenFrom(trajectory_now, trajectory_later.pos);
}

/// A root and two feet as a way's frame is matched to them (`MatchedBody`): the root on its own trajectory frame, and
/// the feet - the fleet's contact feet, zeros for a robot with none - seen from that frame.
fn matchedBodyOf(
    fleet: *const Fleet,
    root_pose: rbt.Pose,
    positions: []const Vec,
) MatchedBody {
    const trajectory: rbt.Pose = rbt.trajectoryOf(root_pose);
    var body: MatchedBody = .{ .root_on_trajectory = rbt.rootOnTrajectory(root_pose), .feet = .{ splat(0), splat(0) } };
    if (fleet.contact_feet) |feet| {
        for (&body.feet, feet) |*seen_foot, foot| {
            seen_foot.* = seenFrom(trajectory, positions[foot]);
        }
    }
    return body;
}

/// ONE FRAME OF A WAY's CLIP READ (`WayFrame`): the clip's own pose at `frame`, unplaced (the fleet's
/// `referenceOfClock` into `scratch`), its root and feet as a match reads them, and its travel over `travel_frames`.
fn wayFrameOf(
    fleet: *const Fleet,
    scratch: *ReferenceScratch,
    clip_index: usize,
    frame: usize,
    travel_frames: usize,
) WayFrame {
    const clip: *const dance.Clip = fleet.clips[clip_index];
    const clock: rbt.ReferenceClock = .{ .head = .{ .origin = @intCast(frame), .speed = 1 } };
    fleet.referenceOfClock(clip, clock, scratch);
    const root: usize = fleet.root;
    const root_pose: rbt.Pose = .{ .pos = scratch.state.positions[root], .rot = scratch.state.rotations[root] };
    const body: MatchedBody = matchedBodyOf(fleet, root_pose, scratch.state.positions);
    const read: WayFrame = .{
        .frame = @intCast(frame),
        .root_on_trajectory = body.root_on_trajectory,
        .feet = body.feet,
        .travel = wayTravelOf(fleet, clip_index, frame, travel_frames),
    };
    return read;
}

/// The frames of one way's clip a way can begin at (`WayClipFrames`): of `candidates` - every frame, where null - those
/// that leave the rule's travel after them and, where `requires_travel`, travel at least `least_travel_metres` over
/// it. Memory: the frames from `gpa`, the caller's.
fn wayClipFramesOf(
    gpa: Allocator,
    fleet: *const Fleet,
    scratch: *ReferenceScratch,
    rule: WayRule,
    clip_index: usize,
    candidates: ?[]const usize,
    requires_travel: bool,
) !WayClipFrames {
    const clip: *const dance.Clip = fleet.clips[clip_index];
    const travel_frames: usize = @round(rule.travel_seconds / clip.frame_time);
    const frame_count: usize = if (candidates) |listed| listed.len else clip.frame_count;
    var frames: ArrayList(WayFrame) = .empty;
    errdefer frames.deinit(gpa);
    for (0..frame_count) |index| {
        const frame: usize = if (candidates) |listed| listed[index] else index;
        const leaves_the_travel: bool = frame + travel_frames < clip.frame_count;
        if (!leaves_the_travel) {
            continue;
        }
        const read: WayFrame = wayFrameOf(fleet, scratch, clip_index, frame, travel_frames);
        const travels_enough: bool = length3(read.travel) >= rule.least_travel_metres;
        if (requires_travel and !travels_enough) {
            continue;
        }
        try frames.append(gpa, read);
    }
    const clip_frames: WayClipFrames = .{ .clip = clip_index, .frames = try frames.toOwnedSlice(gpa) };
    return clip_frames;
}

/// THE RISES OF A LIST OF CLIPS (`WayMenu.flow_rises`, `database_rises`, `kept_rises`): each clip with its lying frames
/// (`lyingFrames`) - an empty list where there are none. Memory: the list and its frames with `gpa`, freed by
/// `WayMenu.deinit` - those made so far freed here where one fails.
fn riseClipFramesOf(
    gpa: Allocator,
    fleet: *const Fleet,
    scratch: *ReferenceScratch,
    rule: WayRule,
    clip_indices: []const usize,
    lying_share: f32,
) ![]?WayClipFrames {
    if (clip_indices.len == 0) {
        return &.{};
    }
    const rises: []?WayClipFrames = try gpa.alloc(?WayClipFrames, clip_indices.len);
    @memset(rises, null);
    errdefer {
        for (rises) |maybe_clip| {
            if (maybe_clip) |clip_frames| {
                gpa.free(clip_frames.frames);
            }
        }
        gpa.free(rises);
    }
    for (clip_indices, rises) |clip_index, *slot| {
        const lying: []usize = try lyingFrames(gpa, fleet.m, fleet.clips[clip_index], fleet.options, lying_share);
        defer gpa.free(lying);
        slot.* = try wayClipFramesOf(gpa, fleet, scratch, rule, clip_index, lying, false);
    }
    return rises;
}

/// THE MENU OF WAYS BACK among `fleet`'s clips named by `clips` (`WayMenu`), chosen by `rule`: the get-up's and its
/// mirror's LYING frames - the head at most `lying_share` of its highest (`lyingFrames`) - and every frame of the walks
/// and the runs that travels far enough. Memory: the frames from `gpa`, the menu's own (`WayMenu.deinit`); scratch
/// freed before the return.
pub fn wayMenu(
    gpa: Allocator,
    fleet: *Fleet,
    clips: WayClips,
    rule: WayRule,
    lying_share: f32,
) !WayMenu {
    var menu: WayMenu = .{ .rule = rule };
    errdefer menu.deinit(gpa);
    var scratch: ReferenceScratch = try .init(gpa, fleet.m);
    defer scratch.deinit(gpa);
    const rise_clips = [2]?usize{ clips.get_up, clips.get_up_mirrored };
    for (rise_clips, &menu.rises) |maybe_clip, *slot| {
        const clip_index: usize = maybe_clip orelse continue;
        const lying: []usize = try lyingFrames(gpa, fleet.m, fleet.clips[clip_index], fleet.options, lying_share);
        defer gpa.free(lying);
        slot.* = try wayClipFramesOf(gpa, fleet, &scratch, rule, clip_index, lying, false);
    }
    const walk_clips = [2]?usize{ clips.walk, clips.walk_mirrored };
    for (walk_clips, &menu.walks) |maybe_clip, *slot| {
        const clip_index: usize = maybe_clip orelse continue;
        slot.* = try wayClipFramesOf(gpa, fleet, &scratch, rule, clip_index, null, true);
    }
    const run_clips = [2]?usize{ clips.run, clips.run_mirrored };
    for (run_clips, &menu.runs) |maybe_clip, *slot| {
        const clip_index: usize = maybe_clip orelse continue;
        slot.* = try wayClipFramesOf(gpa, fleet, &scratch, rule, clip_index, null, true);
    }
    // The flow's get-ups, each with its lying frames as the motion's get-up has them: a fall's own lie first, then the
    // frames the rollout lies on before it rises. Then the database's takes and the kept rises, each with every frame
    // it lies on.
    menu.flow_rises = try riseClipFramesOf(gpa, fleet, &scratch, rule, clips.flow_rises, lying_share);
    menu.database_rises = try riseClipFramesOf(gpa, fleet, &scratch, rule, clips.database_rises, lying_share);
    menu.kept_rises = try riseClipFramesOf(gpa, fleet, &scratch, rule, clips.kept_rises, lying_share);
    return menu;
}

/// WHERE A CHARACTER IS AGAINST ITS HOME, as a way back is chosen for it - by the rule (`ruledWay`) or by a noise's
/// code (`codedWays`): its gap from home; its body as a way's frame is matched to it; whether it is DOWN, its head
/// under the rule's share of home's head's height, or NEAR, within the rule's distance of home and turned within the
/// rule's turn of home's heading; the direction from its root to home's along the floor; and the point of the floor
/// under its root.
const WaySituation = struct {
    gap: rbt.ReturnGap,
    body: MatchedBody,
    is_down: bool,
    is_near: bool,
    toward_home: Vec,
    body_floor_point: Vec,
};

/// A BODY AS A WAY IS CHOSEN FOR IT: its root, its head's height above the floor - its root's, for a robot judged
/// without a head - and its two contact feet in the world, zeros for a robot with none. A character's of the fleet,
/// as its physics has it (`wayBodyOf`), or a world's read back from a device: the choice of a way reads nothing else
/// of a body, so both go through the same code (`codedWaysFor`, `wayPromiseFor`).
pub const WayBody = struct {
    root: rbt.Pose,
    head_height: f32,
    feet: [2]Vec = .{ splat(0), splat(0) },
};

/// Character `env`'s body where its physics has it (`WayBody`).
pub fn wayBodyOf(fleet: *const Fleet, env: usize) WayBody {
    const data: *const rbt.Data = &fleet.data[env];
    const root: usize = fleet.root;
    const head: usize = fleet.head orelse root;
    var body: WayBody = .{
        .root = .{ .pos = data.body_positions[root], .rot = data.body_orientations[root] },
        .head_height = data.body_positions[head][2],
    };
    if (fleet.contact_feet) |feet| {
        for (&body.feet, feet) |*foot_place, foot| {
            foot_place.* = data.body_positions[foot];
        }
    }
    return body;
}

/// THE GAP BETWEEN A BODY, WHERE IT IS, AND A HOME's STATE `home` (`rbt.returnGapOf`): the body's root and head as
/// given, home's as a reference's state holds them - the heads' heights the roots' own for a robot judged without a
/// head.
pub fn bodyGapFrom(fleet: *const Fleet, body: WayBody, home: State) rbt.ReturnGap {
    const root: usize = fleet.root;
    const head: usize = fleet.head orelse root;
    const home_root: rbt.Pose = .{ .pos = home.positions[root], .rot = home.rotations[root] };
    const home_head_height: f32 = home.positions[head][2];
    return rbt.returnGapOf(body.root, body.head_height, home_root, home_head_height, fleet.root_facing);
}

/// A body's situation (`WaySituation`) against a home's state `home` under `rule`.
fn waySituationFor(
    fleet: *const Fleet,
    body: WayBody,
    home: State,
    rule: WayRule,
) WaySituation {
    const root: usize = fleet.root;
    const head: usize = fleet.head orelse root;
    const home_root_place: Vec = home.positions[root];
    const home_head_height: f32 = home.positions[head][2];
    const gap: rbt.ReturnGap = bodyGapFrom(fleet, body, home);
    const toward_home_in_space: Vec = home_root_place - body.root.pos;
    // The body as a frame is matched to it: its root on its own trajectory frame, its feet seen from that frame.
    const trajectory: rbt.Pose = rbt.trajectoryOf(body.root);
    var matched: MatchedBody = .{
        .root_on_trajectory = rbt.rootOnTrajectory(body.root),
        .feet = .{ splat(0), splat(0) },
    };
    if (fleet.contact_feet != null) {
        for (&matched.feet, body.feet) |*seen_foot, foot_place| {
            seen_foot.* = seenFrom(trajectory, foot_place);
        }
    }
    const situation: WaySituation = .{
        .gap = gap,
        .body = matched,
        .is_down = body.head_height < rule.down_share * home_head_height,
        .is_near = gap.floor_distance < rule.home_distance and gap.heading_error < rule.home_turn,
        .toward_home = vec(toward_home_in_space[0], toward_home_in_space[1], 0),
        .body_floor_point = vec(body.root.pos[0], body.root.pos[1], 0),
    };
    return situation;
}

/// THE RULE's VERDICT for a body in `situation`, on a way of kind `current` - null at home - before any clip is read:
/// `WayRule`'s table, row by row. DOWN, a rise - nothing new while it already rises; NEAR, home - nothing new at home;
/// FAR, travel toward home: a walk, or a run beyond the run's distance where the menu has one.
const RuleVerdict = union(enum) {
    keep,
    rise,
    home,
    travel: WayKind,
};

fn ruleVerdictOf(
    situation: WaySituation,
    menu: *const WayMenu,
    current: ?WayKind,
) RuleVerdict {
    if (situation.is_down) {
        return if (current == .rise) .keep else .rise;
    }
    if (situation.is_near) {
        return if (current == null) .keep else .home;
    }
    const runs_now: bool = situation.gap.floor_distance > menu.rule.run_distance and menu.hasKind(.run);
    const kind: WayKind = if (runs_now) .run else .walk;
    return .{ .travel = kind };
}

/// THE RULE's RISE AS A WAY: the lying frame nearest the body among the clips the rule rises from (`bestRise`), begun
/// on the body's own trajectory frame (`body_trajectory`) - the clip's lie laid where the body lies, facing as it
/// faces. Nothing new where no clip has a lying frame.
fn ruledRise(
    menu: *const WayMenu,
    situation: WaySituation,
    body_trajectory: rbt.Pose,
) RuledWay {
    const chosen: ChosenFrame = bestRise(menu, situation.body) orelse return .keep;
    const rise: rbt.Way = .{
        .clip = @intCast(chosen.clip),
        .frame = chosen.frame.frame,
        .trajectory = .ofFloorPose(body_trajectory),
    };
    return .{ .begin = .{ .kind = .rise, .way = rise } };
}

/// THE RULE's WALK OR RUN of `kind` AS A WAY: the frame of the kind's clips whose feet match the body's
/// (`bestWayFrame`), placed on the body's point of the floor and turned so that its next seconds carry it toward home
/// (`wayTrajectoryTowardHome`). Nothing new where the menu has no frame of the kind.
fn ruledTravel(
    fleet: *const Fleet,
    menu: *const WayMenu,
    situation: WaySituation,
    kind: WayKind,
) RuledWay {
    const has_feet: bool = fleet.contact_feet != null;
    const kind_clips: []const ?WayClipFrames = menu.clipsOf(kind);
    const chosen: ChosenFrame = bestWayFrame(menu.rule, kind_clips, situation.body, has_feet) orelse return .keep;
    const placed: rbt.ReferencePlacement =
        wayTrajectoryTowardHome(situation.body_floor_point, chosen.frame.travel, situation.toward_home);
    const way: rbt.Way = .{ .clip = @intCast(chosen.clip), .frame = chosen.frame.frame, .trajectory = placed };
    return .{ .begin = .{ .kind = kind, .way = way } };
}

/// THE WALK OR RUN CHARACTER `env` FOLLOWS, CARRIED ON: its clip from the frame it has got to, placed on the body again
/// and turned toward home again (`wayTrajectoryTowardHome`) - a target always a step ahead. Null where the clip lacks
/// the rule's travel after that frame, or travels less than `least_travel_metres` over it: the way is chosen anew.
fn carriedOnWay(
    fleet: *const Fleet,
    env: usize,
    rule: WayRule,
    situation: WaySituation,
) ?rbt.Way {
    const clip_index: usize = fleet.clip_of[env];
    const clip: *const dance.Clip = fleet.clips[clip_index];
    const frame_now: usize = fleet.clipTimeOf(env).frame;
    const travel_frames: usize = @round(rule.travel_seconds / clip.frame_time);
    const has_room: bool = frame_now + travel_frames < clip.frame_count;
    if (!has_room) {
        return null;
    }
    const travel: Vec = wayTravelOf(fleet, clip_index, frame_now, travel_frames);
    if (length3(travel) < rule.least_travel_metres) {
        return null;
    }
    const carried_on: rbt.Way = .{
        .clip = @intCast(clip_index),
        .frame = @intCast(frame_now),
        .trajectory = wayTrajectoryTowardHome(situation.body_floor_point, travel, situation.toward_home),
    };
    return carried_on;
}

/// WHAT THE PLAINEST RULE ASKS OF CHARACTER `env`'s REFERENCE NOW (`WayRule`), from its menu of ways and the kind of
/// way it follows - `current`, null at home. Home is read where it stands (`Fleet.homeReferenceAt`), and the body
/// where it is. Down, it rises (`ruledRise`); near, it goes home; far, it walks or runs toward home - the way it
/// already follows carried on from the frame it has got to (`carriedOnWay`), or else the frame whose feet match the
/// body's (`ruledTravel`). A kind the menu lacks leaves the reference as it is.
pub fn ruledWay(
    fleet: *Fleet,
    env: usize,
    menu: *const WayMenu,
    current: ?WayKind,
) RuledWay {
    fleet.homeReferenceAt(env);
    const body: WayBody = wayBodyOf(fleet, env);
    const situation: WaySituation = waySituationFor(fleet, body, fleet.home_reference.state, menu.rule);
    switch (ruleVerdictOf(situation, menu, current)) {
        .keep => return .keep,
        .home => return .home,
        .rise => return ruledRise(menu, situation, rbt.trajectoryOf(body.root)),
        .travel => |kind| {
            if (current == kind) {
                if (carriedOnWay(fleet, env, menu.rule, situation)) |carried_on| {
                    return .{ .begin = .{ .kind = kind, .way = carried_on } };
                }
            }
            return ruledTravel(fleet, menu, situation, kind);
        },
    }
}

/// WHAT THE PLAINEST RULE ASKS OF A BODY's REFERENCE (`ruledWay`'s rule), for a body where it is (`WayBody`) and its
/// home's state, the kind of way it follows `current` - null at home. As the fleet's own rule, but for a way of the
/// kind it already follows: kept as it plays - nothing re-placed, where the fleet's own carries a walk on from the
/// frame it has got to (`carriedOnWay`). The fleet is read for its clips and its task alone: the body may be a world's
/// read back from a device (`robotgpu_host.PlannerWays`).
pub fn ruledWayFor(
    fleet: *const Fleet,
    body: WayBody,
    home: State,
    menu: *const WayMenu,
    current: ?WayKind,
) RuledWay {
    const situation: WaySituation = waySituationFor(fleet, body, home, menu.rule);
    return switch (ruleVerdictOf(situation, menu, current)) {
        .keep => .keep,
        .home => .home,
        .rise => ruledRise(menu, situation, rbt.trajectoryOf(body.root)),
        .travel => |kind| if (current == kind) .keep else ruledTravel(fleet, menu, situation, kind),
    };
}

/// WHAT THE RULE ASKED, CARRIED OUT for character `env` (`ruledWay`): a way begun - where it can be begun, outside a
/// blend (`Fleet.canBeginWay`) - or home again; `kind` follows it, the kind of way the character is on, null at home.
pub fn followRuledWay(fleet: *Fleet, env: usize, ruled: RuledWay, kind: *?WayKind) void {
    switch (ruled) {
        .keep => {},
        .begin => |chosen| {
            if (!fleet.canBeginWay(env)) {
                return;
            }
            fleet.beginWay(env, chosen.way);
            kind.* = chosen.kind;
        },
        .home => {
            fleet.returnHome(env);
            kind.* = null;
        },
    }
}

// ------------------------------------------------------------------------------------------------------------------
// A WAY CHOSEN BY A NOISE. A planner draws noises, and each noise is a way: four numbers read from it (`WayCode`)
// choose the way's side, its kind, its first frame and its speed, among the same menu the rule chooses from. The
// choice is made on the host, from a body's state as it is read back (`codedWays`); a world is then told a clip, a
// frame, a speed and a placement (`rbt.Way`), as it is told the rule's ways.
// ------------------------------------------------------------------------------------------------------------------

/// THE WAY's CODE: the four numbers of an action's noise that choose a way back - the noise's parts along four fixed
/// directions (`WayCodeDirections`), each a standard normal when the noise is drawn as the exploration's is. In
/// order: the SIDE, a way's clip or its mirror image, by its sign; the KIND, among those the character is offered
/// where it stands (`CodedWays`); the FRAME the way begins at, among the few nearest the body; the SPEED it plays at.
///
/// A NORMAL IS READ AS A SHARE. Phi(x), the chance that a standard normal falls below x, is uniform over (0, 1) for
/// an x drawn as one. A choice among n takes the n-th of (0, 1) the share falls in, so each is as likely as the
/// others; a speed takes the share of the way from the slowest to the fastest:
///
///     x          -1.5     -0.5     0        0.5      1.5
///     Phi(x)     0.067    0.309    0.5      0.691    0.933
///     one of 3   first    first    second   third    third
///
/// THE CODE IS HELD WHILE ITS WAY IS KEPT (`WayCodeDirections.hold`). The exploration's noise drifts from decision to
/// decision, and a way chosen once would soon be followed under a noise that reads as another way - a left turn
/// recorded, and taught, under a noise that says right. So the four numbers stay as they were when the way was
/// chosen, and everything of the noise at right angles to their directions drifts on.
pub const WayCode = struct {
    side: f32 = 0,
    kind: f32 = 0,
    frame: f32 = 0,
    speed: f32 = 0,

    /// How many numbers a code is.
    pub const number_count: usize = 4;

    /// Phi(`normal`): the share of a standard normal's draws that fall below it.
    pub fn shareOf(normal: f32) f32 {
        const inverse_sqrt2: f32 = 0.7071067811865476;
        return 0.5 * erfc(-normal * inverse_sqrt2);
    }

    /// THE NUMBER WHOSE SHARE IS `share` (`shareOf` turned around: the standard normal's quantile), for a share inside
    /// (0, 1). Phi rises everywhere, so the number is found by halving an interval that holds it: thirty-two halvings
    /// of [-8, 8] leave an interval narrower than any reading of a code can tell apart. How a code is made to read a
    /// chosen share - a side, a kind, the nearest frame (`wayCodeOfAsked`, `drawWideCodes`).
    pub fn normalOfShare(share: f32) f32 {
        assertf(share > 0 and share < 1, @src(), "the number of the share {d}", .{share});
        var low: f32 = -8;
        var high: f32 = 8;
        for (0..32) |_| {
            const middle: f32 = 0.5 * (low + high);
            if (shareOf(middle) < share) {
                low = middle;
            } else {
                high = middle;
            }
        }
        return 0.5 * (low + high);
    }

    /// One of `count` choices, each as likely as the others for a `normal` drawn as a standard normal.
    pub fn choiceOf(normal: f32, count: usize) usize {
        const part: usize = @floor(shareOf(normal) * _f32(count));
        return @min(part, count - 1);
    }

    /// The code as its four numbers, in the directions' order.
    pub fn numbers(code: WayCode) [number_count]f32 {
        return .{ code.side, code.kind, code.frame, code.speed };
    }

    /// The code of four numbers in the directions' order.
    pub fn ofNumbers(code_numbers: [number_count]f32) WayCode {
        return .{
            .side = code_numbers[0],
            .kind = code_numbers[1],
            .frame = code_numbers[2],
            .speed = code_numbers[3],
        };
    }
};

/// THE FOUR DIRECTIONS OF THE ACTION's NOISE A WAY's CODE IS READ ALONG (`WayCode`): four vectors of the action's
/// width, each of length 1 and at right angles to the other three. A noise whose numbers are independent standard
/// normals has, along such directions, four independent standard normals: the code of a drawn noise is drawn as the
/// code's readings expect.
///
/// THE SIDE's DIRECTION CHANGES SIGN UNDER THE BODY's MIRROR; THE OTHER THREE DO NOT (`rbt.ActionMirror`). With M the
/// action's mirror - its own inverse and its own transpose - a drawn vector v gives v - M v, which M turns into its
/// opposite, and v + M v, which M leaves alone; the two kinds are at right angles whatever v was. So the mirror image
/// of a noise reads the opposite side and the same kind, frame and speed: a body's mirror image, given the mirrored
/// noise, takes the mirrored way.
///
/// THE DIRECTIONS LIE IN THE JOINTS' OFFSETS ALONE - each is zero along the limbs' stiffnesses, where the action
/// carries them. A noise need not be drawn along the stiffnesses at all - a planner's candidates leave them the
/// policy's (`rbt.PlanDrawing.stiffness_noise_spreads`, none by default) - and a direction with a part there would
/// read less than a standard normal from such a noise: the shares would crowd toward a half, and the choices toward
/// the middle of their menus. The mirror never mixes offsets with stiffnesses, so the two kinds of direction stay
/// what they are.
///
/// The directions are FIXED - drawn once from `seed`, the same for every run of a body. Everything taught under a
/// noise's code - a student that keeps the ways, a model that jumps over them - reads the code along these very
/// directions.
pub const WayCodeDirections = struct {
    /// The action's width.
    width: usize,
    /// `WayCode.number_count` rows of `width` numbers: the side's, the kind's, the frame's, the speed's.
    rows: []f32,

    /// The directions for the action `mirror` mirrors, drawn from `seed`. Refused (`error.ActionTooPlainForACode`)
    /// where the action has no part that changes sign under the mirror, or fewer parts that keep theirs than the code
    /// needs - a body with no left and right - or where the two kinds are not at right angles: a mirror that is not
    /// its own transpose. Memory: the rows from `gpa`, the directions' own (`deinit`); scratch freed before the
    /// return.
    pub fn init(
        gpa: Allocator,
        mirror: rbt.ActionMirror,
        seed: u64,
    ) !WayCodeDirections {
        const width: usize = mirror.width;
        const rows: []f32 = try gpa.alloc(f32, WayCode.number_count * width);
        errdefer gpa.free(rows);
        const drawn: []f32 = try gpa.alloc(f32, width);
        defer gpa.free(drawn);
        const image: []f32 = try gpa.alloc(f32, width);
        defer gpa.free(image);
        var generator: Random.DefaultPrng = .init(seed);
        const random: Random = generator.random();
        // Drawn in the joints' offsets, zero along the limbs' stiffnesses: the mirror keeps each kind to itself, so
        // every row built below is zero there too.
        const offset_count: usize = mirror.offset_count;
        @memset(drawn, 0);
        for (0..WayCode.number_count) |index| {
            const row: []f32 = rows[index * width ..][0..width];
            for (drawn[0..offset_count]) |*number| {
                number.* = random.floatNorm(f32);
            }
            mirror.apply(drawn, image);
            // The side's direction is the part the mirror turns into its opposite; the others the part it keeps.
            const is_the_sides: bool = index == 0;
            const image_sign: f32 = if (is_the_sides) -1 else 1;
            for (row, drawn, image) |*row_number, drawn_number, image_number| {
                row_number.* = drawn_number + image_sign * image_number;
            }
            // At right angles to the kept parts before it, then of length 1. The side's row is left out: a part the
            // mirror turns over is at right angles to every part it keeps already.
            for (0..index) |earlier_index| {
                if (earlier_index == 0) {
                    continue;
                }
                const earlier: []const f32 = rows[earlier_index * width ..][0..width];
                const along_earlier: f32 = dotOf(row, earlier);
                for (row, earlier) |*row_number, earlier_number| {
                    row_number.* -= along_earlier * earlier_number;
                }
            }
            const row_length: f32 = @sqrt(dotOf(row, row));
            const least_length: f32 = 1.0e-4;
            if (row_length < least_length) {
                return error.ActionTooPlainForACode;
            }
            for (row) |*row_number| {
                row_number.* /= row_length;
            }
        }
        // The side's row at right angles to the others: what a mirror that is its own transpose gives by itself. A
        // map that is not - a body whose two sides' joints are laid out unalike - gives the code no side to read.
        const side_row: []const f32 = rows[0..width];
        const most_overlap: f32 = 1.0e-3;
        for (1..WayCode.number_count) |index| {
            const kept_row: []const f32 = rows[index * width ..][0..width];
            if (@abs(dotOf(side_row, kept_row)) > most_overlap) {
                return error.ActionTooPlainForACode;
            }
        }
        return .{ .width = width, .rows = rows };
    }

    pub fn deinit(directions: *WayCodeDirections, gpa: Allocator) void {
        gpa.free(directions.rows);
        directions.* = undefined;
    }

    /// Direction `index`'s numbers: 0 the side's, then the kind's, the frame's, the speed's.
    pub fn rowOf(directions: WayCodeDirections, index: usize) []const f32 {
        return directions.rows[index * directions.width ..][0..directions.width];
    }

    /// THE CODE OF A NOISE: its part along each direction.
    pub fn read(directions: WayCodeDirections, noise: []const f32) WayCode {
        var code_numbers: [WayCode.number_count]f32 = undefined;
        for (&code_numbers, 0..) |*code_number, index| {
            code_number.* = dotOf(noise, directions.rowOf(index));
        }
        return .ofNumbers(code_numbers);
    }

    /// A NOISE MADE TO READ AS `code`, changed along the four directions alone: each direction's part of it replaced
    /// by the code's number, everything at right angles to the four left as it was. How a kept way's code is held
    /// while its exploration drifts - after every drift of the noise - and how a noise is given a way chosen for it.
    pub fn hold(
        directions: WayCodeDirections,
        code: WayCode,
        noise: []f32,
    ) void {
        const code_numbers: [WayCode.number_count]f32 = code.numbers();
        for (code_numbers, 0..) |code_number, index| {
            const row: []const f32 = directions.rowOf(index);
            const part_now: f32 = dotOf(noise, row);
            const change: f32 = code_number - part_now;
            for (noise, row) |*noise_number, row_number| {
                noise_number.* += change * row_number;
            }
        }
    }

    /// The sum of the products of two rows' numbers, one by one.
    fn dotOf(first: []const f32, second: []const f32) f32 {
        var sum: f32 = 0;
        for (first, second) |first_number, second_number| {
            sum += first_number * second_number;
        }
        return sum;
    }
};

/// HOW A CODE IS READ AS A WAY (`codedWays`), beside the rule its menu was built under (`WayMenu.rule`).
///
/// WHAT A CHARACTER IS OFFERED depends on where it is, as the rule's choice does. DOWN, a rise - its side and its
/// lying frame are the code's. NEAR, home. On its feet and not yet near, the code's second number chooses among:
///
///     a WALK   always
///     a RUN    beyond `run_beyond_metres` from home
///     HOME     within `home_within_metres` of it, turned within the rule's turn of its heading
///
/// The rule goes home at its own distance and runs beyond its own; between those and these, candidates differ, and
/// the plans' scores choose the moment to go home and the moment to run.
pub const CodedWays = struct {
    /// The code's third number chooses among this many frames nearest the body (`wayFrameCost`) - `most_nearest` at
    /// most - no two of them within `frame_spacing_seconds` of one another: neighbouring frames are one moment.
    nearest_frames: usize = 8,
    frame_spacing_seconds: f32 = 0.25,
    /// The speeds a way may play at: the range a reference's clock is drawn in.
    slowest_speed: f32 = 0.8,
    fastest_speed: f32 = 1.2,
    run_beyond_metres: f32 = 1.5,
    home_within_metres: f32 = 2.0,
    /// What the code's four directions are drawn from (`WayCodeDirections.init`): one seed for every run of a body,
    /// since whatever is taught under a code reads it along the same directions.
    directions_seed: u64 = 0x5741_5953,

    /// The most frames a code can choose among.
    pub const most_nearest: usize = 16;

    /// The speed `code` plays its way at: its fourth number's share of the way from the slowest to the fastest.
    pub fn speedOf(coded: CodedWays, code: WayCode) f32 {
        const share: f32 = WayCode.shareOf(code.speed);
        return coded.slowest_speed + share * (coded.fastest_speed - coded.slowest_speed);
    }
};

/// THE FEW FRAMES OF ONE CLIP NEAREST A BODY (`nearestWayFrames`), the nearest first.
const NearestWayFrames = struct {
    clip: usize,
    frames: [CodedWays.most_nearest]WayFrame = undefined,
    count: usize = 0,

    /// Whether `frame` is within `spacing_frames` of a frame already taken.
    fn isNearTaken(
        nearest: *const NearestWayFrames,
        frame: u32,
        spacing_frames: u32,
    ) bool {
        for (nearest.frames[0..nearest.count]) |taken| {
            const apart: u32 = if (frame > taken.frame) frame - taken.frame else taken.frame - frame;
            if (apart < spacing_frames) {
                return true;
            }
        }
        return false;
    }
};

/// The frames of `clip_frames` nearest `body`, `wanted` of them or as many as the clip has apart: the frame of the
/// lowest `wayFrameCost`; then the lowest among the frames at least `spacing_frames` from it; then the lowest among
/// those that far from both; and so on. Each is a moment of its own, and the first is the rule's own choice.
fn nearestWayFrames(
    rule: WayRule,
    clip_frames: WayClipFrames,
    body: MatchedBody,
    has_feet: bool,
    wanted: usize,
    spacing_frames: u32,
) NearestWayFrames {
    var nearest: NearestWayFrames = .{ .clip = clip_frames.clip };
    const wanted_count: usize = @min(wanted, CodedWays.most_nearest);
    while (nearest.count < wanted_count) {
        var best: ?WayFrame = null;
        var best_cost: f32 = 0;
        for (clip_frames.frames) |frame| {
            if (nearest.isNearTaken(frame.frame, spacing_frames)) {
                continue;
            }
            const cost: f32 = wayFrameCost(rule, body, frame, has_feet);
            const is_better: bool = best == null or cost < best_cost;
            if (is_better) {
                best = frame;
                best_cost = cost;
            }
        }
        const taken: WayFrame = best orelse break;
        nearest.frames[nearest.count] = taken;
        nearest.count += 1;
    }
    return nearest;
}

/// THE KINDS A CODE's SECOND NUMBER CHOOSES AMONG for a body that is not yet home (`CodedWays`' table), in the order
/// the number reads them: a share of (0, 1) below 1/n the first, and so on.
const OfferedWayKinds = struct {
    kinds: [3]WayKind = undefined,
    count: usize = 0,

    fn offer(offered: *OfferedWayKinds, kind: WayKind) void {
        offered.kinds[offered.count] = kind;
        offered.count += 1;
    }

    /// Where `kind` stands among the kinds offered - null where it is not one of them.
    fn indexOf(offered: *const OfferedWayKinds, kind: WayKind) ?usize {
        return indexOfScalar(WayKind, offered.kinds[0..offered.count], kind);
    }
};

/// The kinds offered to a body in `situation` (`OfferedWayKinds`): down, a rise; on its feet, a walk, a run beyond the
/// run's distance, home within home's distance once turned home. Kinds the menu lacks are not offered.
fn offeredWayKinds(
    situation: WaySituation,
    menu: *const WayMenu,
    coded: CodedWays,
) OfferedWayKinds {
    var offered: OfferedWayKinds = .{};
    if (situation.is_down) {
        if (menu.hasKind(.rise)) {
            offered.offer(.rise);
        }
        return offered;
    }
    const distance: f32 = situation.gap.floor_distance;
    const is_turned_home: bool = situation.gap.heading_error < menu.rule.home_turn;
    if (menu.hasKind(.walk)) {
        offered.offer(.walk);
    }
    if (menu.hasKind(.run) and distance > coded.run_beyond_metres) {
        offered.offer(.run);
    }
    if (distance < coded.home_within_metres and is_turned_home) {
        offered.offer(.home);
    }
    return offered;
}

/// THE WAYS A BODY's CODES CHOOSE: for a body where it is (`WayBody`) and its home where it stands (`home`, a
/// reference's state), what each of `codes` asks of the body's reference (`out_ways`, as long as `codes`) - a way
/// begun, home, or nothing where the menu has no kind to offer. One body and many codes, as a planner's candidates
/// are: the body is read once, and each clip's nearest frames are found once, when a code first chooses that clip.
/// The fleet is read for its clips and its task alone: the body may be a character's of it (`codedWays`) or a
/// world's read back from a device.
///
/// A code is read as `WayCode` and `CodedWays` say. A rise is placed on the body where it lies; a walk or a run on
/// the body's point of the floor, turned so that its next second carries it toward home (`wayTrajectoryTowardHome`).
/// A side the menu lacks is the other side's.
pub fn codedWaysFor(
    fleet: *const Fleet,
    body: WayBody,
    home: State,
    menu: *const WayMenu,
    coded: CodedWays,
    codes: []const WayCode,
    out_ways: []RuledWay,
) void {
    assertf(codes.len == out_ways.len, @src(), "{d} codes, {d} ways", .{ codes.len, out_ways.len });
    const rule: WayRule = menu.rule;
    const situation: WaySituation = waySituationFor(fleet, body, home, rule);
    const is_home_now: bool = !situation.is_down and situation.is_near;
    if (is_home_now) {
        @memset(out_ways, RuledWay.home);
        return;
    }
    const offered: OfferedWayKinds = offeredWayKinds(situation, menu, coded);
    if (offered.count == 0) {
        @memset(out_ways, RuledWay.keep);
        return;
    }
    // Each offered kind's two clips' nearest frames, found when a code first chooses the clip.
    var nearest_found: [3][2]?NearestWayFrames = @splat(@splat(null));
    const has_feet: bool = fleet.contact_feet != null;
    for (codes, out_ways) |code, *out_way| {
        const offered_index: usize = WayCode.choiceOf(code.kind, offered.count);
        const kind: WayKind = offered.kinds[offered_index];
        if (kind == .home) {
            out_way.* = .home;
            continue;
        }
        const clips: []const ?WayClipFrames = menu.clipsOf(kind);
        const asked_side: usize = if (code.side < 0) 0 else 1;
        const side: usize = if (clips[asked_side] != null) asked_side else 1 - asked_side;
        // An offered kind has a clip on one side at least (`WayMenu.hasKind`).
        const clip_frames: WayClipFrames = clips[side].?;
        if (nearest_found[offered_index][side] == null) {
            const clip: *const dance.Clip = fleet.clips[clip_frames.clip];
            const spacing_frames: u32 = @round(coded.frame_spacing_seconds / clip.frame_time);
            // A rise is matched by its lie alone, as the rule's is: a lying body's feet say little.
            const reads_feet: bool = has_feet and kind != .rise;
            nearest_found[offered_index][side] =
                nearestWayFrames(rule, clip_frames, situation.body, reads_feet, coded.nearest_frames, spacing_frames);
        }
        const nearest: *const NearestWayFrames = &nearest_found[offered_index][side].?;
        if (nearest.count == 0) {
            out_way.* = .keep;
            continue;
        }
        const first_frame: WayFrame = nearest.frames[WayCode.choiceOf(code.frame, nearest.count)];
        // A rise on the body's own trajectory frame: the point of the floor under its root, turned to its heading.
        const trajectory: rbt.ReferencePlacement = if (kind == .rise)
            .ofFloorPose(rbt.trajectoryOf(body.root))
        else
            wayTrajectoryTowardHome(situation.body_floor_point, first_frame.travel, situation.toward_home);
        const way: rbt.Way = .{
            .clip = @intCast(nearest.clip),
            .frame = first_frame.frame,
            .speed = coded.speedOf(code),
            .trajectory = trajectory,
        };
        out_way.* = .{ .begin = .{ .kind = kind, .way = way } };
    }
}

/// THE WAYS CHARACTER `env`'s CODES CHOOSE (`codedWaysFor`): its body where its physics has it, its home where
/// home's clock stands (`Fleet.homeReferenceAt`, into the fleet's home scratch).
pub fn codedWays(
    fleet: *Fleet,
    env: usize,
    menu: *const WayMenu,
    coded: CodedWays,
    codes: []const WayCode,
    out_ways: []RuledWay,
) void {
    fleet.homeReferenceAt(env);
    codedWaysFor(fleet, wayBodyOf(fleet, env), fleet.home_reference.state, menu, coded, codes, out_ways);
}

/// The way one code chooses for character `env` (`codedWays` of the one code).
pub fn codedWay(
    fleet: *Fleet,
    env: usize,
    menu: *const WayMenu,
    coded: CodedWays,
    code: WayCode,
) RuledWay {
    var ways: [1]RuledWay = undefined;
    codedWays(fleet, env, menu, coded, &.{code}, &ways);
    return ways[0];
}

/// THE CODE THAT READS AS A WAY ASKED - `codedWaysFor`'s reading turned around: for a body where it is and its home,
/// the four numbers whose reading asks what `asked` asks, each at the middle of the share that reads its part.
///
///     side    the side of the clip the way plays (`WayMenu.sideOf`): the middle of its half - shares 1/4 and 3/4,
///             the numbers -0.67 and 0.67
///     kind    the middle of the kind's share among the kinds offered here: a walk among a walk and home, 1/4
///     frame   the middle of the first share of the few frames: the nearest, as the rule's own frame is
///     speed   the way's own speed, as its share of the range from the slowest to the fastest: 1, the middle
///
/// For the rule's way (`ruledWayFor`), what the code reads is the rule's way itself: its kind is among those offered,
/// its frame the nearest on its side. A plan that follows the rule's way holds this code in its knots, so the plan's
/// noise reads the way it follows (`WayCodeDirections.hold`); a way's record says what the way was in a code's terms
/// (`WayRecord`). A reference kept, or a kind not offered here, reads as the zero code.
pub fn wayCodeOfAsked(
    fleet: *const Fleet,
    body: WayBody,
    home: State,
    menu: *const WayMenu,
    coded: CodedWays,
    asked: RuledWay,
) WayCode {
    const kind: WayKind = switch (asked) {
        .keep => return .{},
        .home => .home,
        .begin => |begun| begun.kind,
    };
    const situation: WaySituation = waySituationFor(fleet, body, home, menu.rule);
    const offered: OfferedWayKinds = offeredWayKinds(situation, menu, coded);
    const kind_index: usize = offered.indexOf(kind) orelse return .{};
    const kind_share: f32 = (_f32(kind_index) + 0.5) / _f32(offered.count);
    var code: WayCode = .{ .kind = WayCode.normalOfShare(kind_share) };
    if (asked == .home) {
        return code;
    }
    const way: rbt.Way = asked.begin.way;
    const side: usize = menu.sideOf(kind, way.clip) orelse 0;
    const side_share: f32 = if (side == 0) 0.25 else 0.75;
    code.side = WayCode.normalOfShare(side_share);
    const nearest_share: f32 = 0.5 / _f32(coded.nearest_frames);
    code.frame = WayCode.normalOfShare(nearest_share);
    const speed_range: f32 = coded.fastest_speed - coded.slowest_speed;
    const speed_share: f32 = (way.speed - coded.slowest_speed) / speed_range;
    const least_share: f32 = 1.0e-3;
    code.speed = WayCode.normalOfShare(clamp(speed_share, least_share, 1 - least_share));
    return code;
}

/// A WIDE DRAW OF CODES, as a return's planner draws its candidates' when it first chooses a way (`WayReplans`): the
/// codes in pairs, the two of a pair on the two sides - one in each half of the side's share - and alike in all
/// else, the mirror image of one another; the pairs' kinds spread evenly, the k-th pair's share of the kind drawn
/// inside the k-th of as many equal parts of (0, 1) as there are pairs. With a few more pairs than kinds, every kind
/// offered and both sides get candidates before any is drawn twice; the frame and the speed are drawn as a noise's
/// are. Six codes over a walk, a run and home - three pairs, each kind's share a third:
///
///     pair          1               2               3
///     kind share    in (0, 1/3)     in (1/3, 2/3)   in (2/3, 1)     a walk, a run, home
///     sides         first, mirror   first, mirror   first, mirror
pub fn drawWideCodes(random: Random, out_codes: []WayCode) void {
    const pair_count: usize = (out_codes.len + 1) / 2;
    for (out_codes, 0..) |*code, index| {
        const pair: usize = index / 2;
        const is_mirror: bool = index % 2 == 1;
        if (is_mirror) {
            // The pair's first, on the other side.
            const side_share: f32 = 0.5 + 0.5 * random.float(f32);
            code.* = out_codes[index - 1];
            code.side = WayCode.normalOfShare(@min(side_share, 1 - 1.0e-6));
            continue;
        }
        const side_share: f32 = 0.5 * random.float(f32);
        const kind_share: f32 = (_f32(pair) + random.float(f32)) / _f32(pair_count);
        code.* = .{
            .side = WayCode.normalOfShare(@max(side_share, 1.0e-6)),
            .kind = WayCode.normalOfShare(clamp(kind_share, 1.0e-6, 1 - 1.0e-6)),
            .frame = random.floatNorm(f32),
            .speed = random.floatNorm(f32),
        };
    }
}

// ------------------------------------------------------------------------------------------------------------------
// A PLANNER's WAYS AND A WAY's PROMISE: how a return's planner replans its way back and what it records, the gap a
// way promises from its clock (`wayPromise`), and the ways' rates read from their clips (`wayRatesOf`).
// ------------------------------------------------------------------------------------------------------------------

/// HOW A RETURN's PLANNER REPLANS ITS WAY BACK (`robotgpu_host.PlannerWays`), replan after replan:
///
///     its first choice    WIDE: the rule's way first (`ruledWayFor`, with the code that reads it), the drawn
///                         candidates' codes spread over the kinds and both sides (`drawWideCodes`)
///     once committed      the way under way first, its code held; the rule's way next where the rule would leave
///                         it; then `varied_share` of the drawn candidates VARY it - its side and kind held, its frame
///                         and speed drawn anew - and the rest are drawn wide again
///     the choice          the best candidate, but a candidate that keeps the way under way - its kind and side - is
///                         chosen as if it scored `switch_margin_decisions` decisions of the best reward more: a way
///                         is a commitment, and a left and a right are not swapped at every replan for a score's noise
///     a stuck return      a return whose potential has not risen by `stuck_rise_decisions` decisions of the best
///                         reward in `stuck_seconds` gives its planner up to the others; one still rising keeps it
///                         past its first moments
pub const WayReplans = struct {
    varied_share: f32 = 0.5,
    switch_margin_decisions: f32 = 2,
    stuck_seconds: f32 = 2,
    stuck_rise_decisions: f32 = 3,
};

/// WHERE A CANDIDATE's WAY CAME FROM at a return's replan (`WayReplans`, `WayRecord`).
pub const WayOrigin = enum(u8) {
    /// Its planner chose no way at this replan: it was not coming back.
    none,
    /// The rule's way (`ruledWayFor`), with the code that reads it (`wayCodeOfAsked`).
    ruled,
    /// The way under way, kept, its code held.
    kept,
    /// The way under way's side and kind, its frame and speed drawn anew.
    varied,
    /// A code drawn anew (`drawWideCodes`).
    drawn,
    /// The reference as it plays and no code held: the baseline - the policy itself - and the seed.
    as_is,

    /// How many origins there are.
    pub const count: usize = @typeInfo(WayOrigin).@"enum".field_names.len;
};

/// THE WAY A CANDIDATE's LOOKAHEAD WAS GIVEN, a record a candidate of a replan (`robotgpu_host.PlannerWays.records`),
/// kept beside the lookahead's own records in the candidates' ring (`robot_track_resident.CandidateRecording.waysOf`):
/// what a model of ways learns from beside the states and commands the ring's records hold - where the way came from,
/// what it asked of the reference and the code that asks it; the planner's gap from home at the lookahead's start, the
/// gap the way's clock promised at its end (`wayPromiseFor`), and the gap the candidate's body ended at, and whether it
/// lost its reference on the way - the promise against what was lived; the score the lookahead earned, and whether its
/// planner lived it. A candidate's rank among its replan's is read from its row's scores.
pub const WayRecord = struct {
    origin: WayOrigin = .none,
    asked: RuledWay = .keep,
    code: WayCode = .{},
    start_gap: rbt.ReturnGap = .{},
    promise: rbt.ReturnGap = .{},
    end_gap: rbt.ReturnGap = .{},
    lost: bool = false,
    score: f32 = 0,
    lived: bool = false,
};

/// A REFERENCE's CLOCK WITH THE CLIP IT PLAYS: home's, or the way's a body is on (`wayPromiseFor`) - a character's
/// of the fleet, or a world's read back from a device.
pub const ClipClock = struct {
    clip: usize,
    clock: rbt.ReferenceClock,
};

/// A WAY's PROMISE, READ FROM ITS CLOCK: the gap from home (`rbt.ReturnGap`) that `asked` leaves a body with `steps`
/// physics steps from now, if the body follows what it is asked to. Nothing is simulated: where a reference stands
/// at any time to come is its clock carried there (`Fleet.clockCarried`), so a thousand ways cost a thousand clocks,
/// and the potential of each promise (`rbt.ReturnPotential.of`) ranks them before any world lives one. The clock
/// says where the reference goes; whether the body follows it is for the way lived, or a model of it, to say.
///
///     a way begun, or kept    the way's reference is on the body - a way begins placed on it - so the body goes
///                             where the way goes: the way's reference then, against home then. A way begun reads
///                             the clock `Fleet.beginWay` would set; a way kept, `way_under_way`'s
///     home, or a reference    the reference is home itself, wherever the body is, and a reference that stands
///     kept off any way        elsewhere carries a body nowhere: the body where it is now, against home then
///
/// Home (`home`, its clip and its clock now) is carried as far in each case: a home that walks on leaves a body that
/// waits further behind. The fleet is read for its clips alone and is not moved; `way_scratch` and `home_scratch` are
/// written.
pub fn wayPromiseFor(
    fleet: *const Fleet,
    way_scratch: *ReferenceScratch,
    home_scratch: *ReferenceScratch,
    body: WayBody,
    home: ClipClock,
    way_under_way: ?ClipClock,
    asked: RuledWay,
    steps: u32,
) rbt.ReturnGap {
    const home_then: rbt.ReferenceClock = fleet.clockCarried(home.clip, home.clock, steps);
    fleet.referenceOfClock(fleet.clips[home.clip], home_then, home_scratch);
    const home_state: State = home_scratch.state;
    // The reference the body would follow - or none that is on the body: then the body stays where it is.
    const followed: ClipClock = switch (asked) {
        .home => return bodyGapFrom(fleet, body, home_state),
        .keep => way_under_way orelse return bodyGapFrom(fleet, body, home_state),
        .begin => |begun| begun_way: {
            const way: rbt.Way = begun.way;
            const head: rbt.ReferencePlayhead = .{ .origin = way.frame, .speed = way.speed };
            const way_root_in_its_clip: rbt.Pose = fleet.clipRootAt(way.clip, head);
            const way_clock: rbt.ReferenceClock = .{
                .head = head,
                .placement = rbt.placementOnto(way.trajectory.floorPose(), way_root_in_its_clip),
            };
            break :begun_way .{ .clip = way.clip, .clock = way_clock };
        },
    };
    const followed_then: rbt.ReferenceClock = fleet.clockCarried(followed.clip, followed.clock, steps);
    fleet.referenceOfClock(fleet.clips[followed.clip], followed_then, way_scratch);
    return fleet.gapFromHome(way_scratch.state, home_state);
}

/// THE PROMISE OF WHAT IS ASKED OF CHARACTER `env` (`wayPromiseFor`): its body where its physics has it, its home's
/// clock and - where it follows a way - its way's as the fleet holds them. Writes `scratch` and the fleet's home
/// scratch; the fleet itself is not moved.
pub fn wayPromise(
    fleet: *Fleet,
    scratch: *ReferenceScratch,
    env: usize,
    asked: RuledWay,
    steps: u32,
) rbt.ReturnGap {
    const home: ClipClock = .{ .clip = fleet.homeClipOf(env), .clock = fleet.homeClockOf(env) };
    const way_under_way: ?ClipClock = if (fleet.follows_way[env])
        .{ .clip = fleet.clip_of[env], .clock = fleet.clockOf(env) }
    else
        null;
    const body: WayBody = wayBodyOf(fleet, env);
    return wayPromiseFor(fleet, scratch, &fleet.home_reference, body, home, way_under_way, asked, steps);
}

/// THE WAY BACK's RATES, READ FROM THE CLIPS THE WAYS ARE MADE OF (`wayRatesOf`): how long the get-up takes from lying
/// to standing, and how fast the walk goes - the two numbers of the return's potential that are a motion's own
/// (`rbt.ReturnPotential.rise_seconds`, `walk_speed`). Null where the menu has no such clip.
pub const WayRates = struct {
    rise_seconds: ?f32 = null,
    walk_speed: ?f32 = null,

    /// `potential` with the rates the clips gave in place of its own; a rate no clip gave stays as it was.
    pub fn appliedTo(rates: WayRates, potential: rbt.ReturnPotential) rbt.ReturnPotential {
        var applied: rbt.ReturnPotential = potential;
        applied.rise_seconds = rates.rise_seconds orelse potential.rise_seconds;
        applied.walk_speed = rates.walk_speed orelse potential.walk_speed;
        return applied;
    }
};

/// The shares of a get-up's highest head that count as lying and as standing when its rise is timed (`wayRatesOf`):
/// the returns' probe's own (`ReturnProbe.lying_share`, `standing_share`).
pub const RiseShares = struct {
    lying_share: f32 = 0.3,
    standing_share: f32 = 0.8,
};

/// THE RATES OF `menu`'s WAYS (`WayRates`), from the clips themselves:
///
///     the rise   in the get-up `clips` names (its first, the mirror image's being the same): from each stretch of
///                lying frames - the head at most `lying_share` of its highest - the time from its last frame to the
///                first frame after it where the head is at `standing_share` of its highest; the mean over the
///                clip's rises
///     the walk   over every frame a walk can begin at, on either side, how far its next `travel_seconds` carry the
///                root along the floor, a second - the menu's own measure (`WayFrame.travel`)
///
/// Memory: the head's heights with `gpa`, freed before the return.
pub fn wayRatesOf(
    gpa: Allocator,
    fleet: *const Fleet,
    clips: WayClips,
    menu: *const WayMenu,
    shares: RiseShares,
) !WayRates {
    var rates: WayRates = .{};
    if (clips.get_up) |get_up| {
        const clip: *const dance.Clip = fleet.clips[get_up];
        const head_heights: []f32 = try referenceHeadHeights(gpa, fleet.m, clip, fleet.options) orelse &.{};
        defer gpa.free(head_heights);
        var highest_head: f32 = 0;
        for (head_heights) |height| {
            highest_head = @max(highest_head, height);
        }
        const lying_height: f32 = shares.lying_share * highest_head;
        const standing_height: f32 = shares.standing_share * highest_head;
        var last_lying_frame: ?usize = null;
        var rise_frames: usize = 0;
        var rise_count: usize = 0;
        for (head_heights, 0..) |height, frame| {
            if (height <= lying_height) {
                last_lying_frame = frame;
                continue;
            }
            const lay_at: usize = last_lying_frame orelse continue;
            if (height >= standing_height) {
                rise_frames += frame - lay_at;
                rise_count += 1;
                last_lying_frame = null;
            }
        }
        if (rise_count > 0) {
            rates.rise_seconds = clip.frame_time * _f32(rise_frames) / _f32(rise_count);
        }
    }
    var travel_metres: f32 = 0;
    var travel_frames: usize = 0;
    for (menu.walks) |maybe_walk| {
        const walk: WayClipFrames = maybe_walk orelse continue;
        for (walk.frames) |frame| {
            travel_metres += length3(frame.travel);
        }
        travel_frames += walk.frames.len;
    }
    if (travel_frames > 0) {
        rates.walk_speed = travel_metres / (_f32(travel_frames) * menu.rule.travel_seconds);
    }
    return rates;
}

// ------------------------------------------------------------------------------------------------------------------
// THE RETURNS' PROBE RUN: a controller started apart from its reference - pushed, displaced or fallen - and followed
// back, its starts, its ways and its readers (`probeReturns`).
// ------------------------------------------------------------------------------------------------------------------

/// THE LIVE PROBE's BOOKS (`ReturnProbe.live_rises`): the source of get-ups; a slot for each start, past the probe's
/// own clips among its fleet's, a fallen start's index ahead (`slotClipIndex`); and per character the decision from
/// which it may be asked a get-up and the frames of the one it was given; the asks of one choice and who made them.
/// Memory: with the `gpa` given to `init`, freed by `deinit`.
const LiveProbeBooks = struct {
    /// Where the get-ups come from.
    rises: LiveRises,
    /// A slot a fallen start: start `s`'s at `first_slot_clip + s` among the fleet's clips.
    slots: []dance.Clip,
    first_slot_clip: usize,
    start_count: usize,
    /// The decisions a body given no get-up waits before it is asked again.
    retry_steps: u32,
    /// Per character: the decision from which it may be asked, and the frames of the get-up it was given - 0 for
    /// none yet.
    ask_from: []u32,
    given_frames: []u32,
    /// One choice's asks, and the character each was made for.
    asks: []LiveRiseAsk,
    askers: []usize,

    /// The books for `start_count` starts and `character_count` characters, the slots made `rises`' shape, the first
    /// at `first_slot_clip` among the fleet's clips: every character free to be asked from its first decision.
    fn init(
        gpa: Allocator,
        m: *const rbt.Model,
        rises: LiveRises,
        start_count: usize,
        character_count: usize,
        first_slot_clip: usize,
        retry_steps: u32,
    ) !LiveProbeBooks {
        const slots: []dance.Clip = try gpa.alloc(dance.Clip, start_count);
        var slots_made: usize = 0;
        errdefer {
            for (slots[0..slots_made]) |*slot| {
                slot.deinit();
            }
            gpa.free(slots);
        }
        for (slots) |*slot| {
            slot.* = try slotClipOf(gpa, m, rises.slot_frames, rises.frame_seconds);
            slots_made += 1;
        }
        const ask_from: []u32 = try gpa.alloc(u32, character_count);
        errdefer gpa.free(ask_from);
        @memset(ask_from, 0);
        const given_frames: []u32 = try gpa.alloc(u32, character_count);
        errdefer gpa.free(given_frames);
        @memset(given_frames, 0);
        const asks: []LiveRiseAsk = try gpa.alloc(LiveRiseAsk, start_count);
        errdefer gpa.free(asks);
        const askers: []usize = try gpa.alloc(usize, start_count);
        const books: LiveProbeBooks = .{
            .rises = rises,
            .slots = slots,
            .first_slot_clip = first_slot_clip,
            .start_count = start_count,
            .retry_steps = retry_steps,
            .ask_from = ask_from,
            .given_frames = given_frames,
            .asks = asks,
            .askers = askers,
        };
        return books;
    }

    fn deinit(books: *LiveProbeBooks, gpa: Allocator) void {
        gpa.free(books.askers);
        gpa.free(books.asks);
        gpa.free(books.given_frames);
        gpa.free(books.ask_from);
        for (books.slots) |*slot| {
            slot.deinit();
        }
        gpa.free(books.slots);
        books.* = undefined;
    }

    /// The fleet's clip that is character `character`'s slot: its start's.
    fn slotClipIndex(books: *const LiveProbeBooks, character: usize) usize {
        return books.first_slot_clip + character % books.start_count;
    }

    /// Whether character `character`, on its slot's get-up, has played it: its own last frame reached - or, for a
    /// get-up as long as the slot, the frame before the slot's last, where a fleet that restarts no episode holds a
    /// clip's clock (`Fleet.clockStepped`).
    fn hasPlayedItsGetUp(
        books: *const LiveProbeBooks,
        fleet: *const Fleet,
        character: usize,
    ) bool {
        const slot_clip: usize = books.slotClipIndex(character);
        const is_on_slot: bool = fleet.follows_way[character] and fleet.clip_of[character] == slot_clip;
        if (!is_on_slot) {
            return false;
        }
        const slot_frames: usize = books.slots[character % books.start_count].frame_count;
        const held_frame: usize = slot_frames - 2;
        const played_frame: usize = @min(@as(usize, books.given_frames[character]) -| 1, held_frame);
        return fleet.clipTimeOf(character).frame >= played_frame;
    }

    /// ONE CHOICE OF THE LIVE PROBE at decision `step`, for every fallen character of `follows` (`way_kinds` the kind
    /// of way each follows): the rule asked as the ways' probe asks it (`ruledWay`), its rise alone replaced. A body
    /// down and on no way is asked a get-up once its time has come (`ask_from`); one on its get-up, played under a
    /// body still down, goes home and is asked again at once; every other answer of the rule - keep, walk, run, home
    /// - is followed (`followRuledWay`). The asks of the choice go to the source together; each given get-up's slot
    /// is refreshed in the fleet (`Fleet.refreshClipRoots`) and begun as its character's rise from its first frame,
    /// placed on the body's own trajectory frame - its first frame is the body's own pose; one not given waits
    /// `retry_steps`. Every ask and every gift is counted on its start's line.
    fn choose(
        books: *LiveProbeBooks,
        gpa: Allocator,
        fleet: *Fleet,
        menu: *const WayMenu,
        follows: []ReturnFollow,
        way_kinds: []?WayKind,
        step: u32,
    ) !void {
        var ask_count: usize = 0;
        for (follows, way_kinds, 0..) |follow, *way_kind, character| {
            if (follow.line.kind != .fallen) {
                continue;
            }
            const ruled: RuledWay = ruledWay(fleet, character, menu, way_kind.*);
            const is_rising_down: bool = ruled == .keep and way_kind.* == .rise;
            if (is_rising_down and books.hasPlayedItsGetUp(fleet, character)) {
                fleet.returnHome(character);
                way_kind.* = null;
                books.ask_from[character] = step;
            }
            const asks_for_a_rise: bool = switch (ruled) {
                .begin => |begun| begun.kind == .rise,
                .keep, .home => false,
            };
            const is_down_without_way: bool = asks_for_a_rise or (is_rising_down and way_kind.* == null);
            if (!is_down_without_way) {
                followRuledWay(fleet, character, ruled, way_kind);
                continue;
            }
            // Down with no get-up of its own - fallen off a walk, say: home, the reference standing over it, until one
            // is given.
            if (way_kind.* != null) {
                fleet.returnHome(character);
                way_kind.* = null;
            }
            if (step < books.ask_from[character]) {
                continue;
            }
            const slot: *dance.Clip = &books.slots[character % books.start_count];
            books.asks[ask_count] = .{ .coordinates = fleet.data[character].joint_positions, .slot = slot };
            books.askers[ask_count] = character;
            ask_count += 1;
        }
        if (ask_count == 0) {
            return;
        }
        const asks: []LiveRiseAsk = books.asks[0..ask_count];
        try books.rises.give(books.rises.context, gpa, asks);
        for (asks, books.askers[0..ask_count]) |ask, character| {
            const line: *ReturnLine = &follows[character].line;
            line.live_asked += 1;
            const is_given: bool = ask.outcome == .given and fleet.canBeginWay(character);
            if (!is_given) {
                books.ask_from[character] = step + books.retry_steps;
                continue;
            }
            const slot_clip: usize = books.slotClipIndex(character);
            fleet.refreshClipRoots(slot_clip);
            const rise: rbt.Way = .{
                .clip = @intCast(slot_clip),
                .frame = 0,
                .trajectory = .ofFloorPose(fleet.characterTrajectory(character)),
            };
            fleet.beginWay(character, rise);
            way_kinds[character] = .rise;
            books.given_frames[character] = ask.frames;
            line.live_given += 1;
        }
    }
};

/// THE STARTS A RETURNS' PROBE KEEPS (`probeReturns`): of `starts`, frames of `judged`, those after its first frame
/// whose clip has room for `frames_needed` more, and where the reference STANDS - its head at least `standing_share` of
/// its highest anywhere in the clip (`head_heights`, the task's head's): coming back to a reference that lies is not
/// the question. Memory: the kept starts from `gpa`, the caller's.
fn standingReturnStarts(
    gpa: Allocator,
    judged: *const dance.Clip,
    head_heights: []const f32,
    starts: []const usize,
    frames_needed: usize,
    standing_share: f32,
) ![]usize {
    var highest_head: f32 = 0;
    for (head_heights) |height| {
        highest_head = @max(highest_head, height);
    }
    var kept_starts: ArrayList(usize) = .empty;
    errdefer kept_starts.deinit(gpa);
    for (starts) |start_frame| {
        const last_frame_needed: usize = start_frame + frames_needed;
        if (start_frame < 1 or last_frame_needed >= judged.frame_count) {
            continue;
        }
        const is_standing: bool = head_heights[start_frame] >= standing_share * highest_head;
        if (is_standing) {
            try kept_starts.append(gpa, start_frame);
        }
    }
    return kept_starts.toOwnedSlice(gpa);
}

/// EVERY CHARACTER OF A RETURNS' PROBE BEGUN (`probeReturns`), and its line: character `variant * starts + start` as
/// its variant's kind of start (`ReturnProbe.variantAt`) at its start's frame of the judged clip - on the reference,
/// or on it until its blend (`startProbeBlends`); lying as the lying clip lies at one of its lying frames, spread over
/// the starts in order, the reference standing over it (`Fleet.startFallen`); or with the reference moved along the
/// floor (`Fleet.startDrifted`).
fn beginReturnStarts(
    fleet: *Fleet,
    probe: ReturnProbe,
    judged_clip: usize,
    kept_starts: []const usize,
    lying_clip: usize,
    lying_frames: []const usize,
    decision_seconds: f32,
    follows: []ReturnFollow,
) void {
    const start_count: usize = kept_starts.len;
    const has_lying: bool = lying_frames.len > 0;
    for (follows, 0..) |*follow, character| {
        const variant: ReturnVariant = probe.variantAt(has_lying, character / start_count);
        const start_index: usize = character % start_count;
        const start_frame: usize = kept_starts[start_index];
        var line: ReturnLine = .{
            .kind = variant.kind,
            .start_frame = @intCast(start_frame),
            .step_seconds = decision_seconds,
        };
        switch (variant.kind) {
            .on_reference, .blended => fleet.startAt(character, judged_clip, start_frame),
            .fallen => {
                const lying_frame: usize = lying_frames[start_index * lying_frames.len / start_count];
                fleet.startFallen(character, lying_clip, lying_frame, judged_clip, start_frame);
                line.lying_frame = @intCast(lying_frame);
            },
            .drifted => {
                fleet.startDrifted(character, judged_clip, start_frame, variant.drift_metres, variant.direction);
                line.drift_metres = variant.drift_metres;
                line.direction = variant.direction;
            },
        }
        follow.* = .{ .line = line };
    }
}

/// THE WAYS AT ONE OF A RETURNS' PROBE's CHOICES (`probeReturns`, with ways): in the live probe, every fallen start's
/// rise asked of its source (`LiveProbeBooks.choose`); otherwise every fallen and drifted character asks the rule
/// (`ruledWay`) and follows what it asks. The twins and the blended starts follow no way.
fn chooseProbeWays(
    gpa: Allocator,
    fleet: *Fleet,
    menu: *const WayMenu,
    live_books: ?*LiveProbeBooks,
    follows: []ReturnFollow,
    way_kinds: []?WayKind,
    step: u32,
) !void {
    if (live_books) |books| {
        try books.choose(gpa, fleet, menu, follows, way_kinds, step);
        return;
    }
    for (follows, way_kinds, 0..) |follow, *way_kind, character| {
        const follows_ways: bool = follow.line.kind == .fallen or follow.line.kind == .drifted;
        if (!follows_ways) {
            continue;
        }
        const ruled: RuledWay = ruledWay(fleet, character, menu, way_kind.*);
        followRuledWay(fleet, character, ruled, way_kind);
    }
}

/// A RETURNS' PROBE's BLENDS, as its blended starts' settle ends (`probeReturns`): each blended character's reference
/// blended over the fleet's blend into a moment of another clip (`drawReturnBlend`, `blend_draws` attempts, leaving
/// `blend_follow_frames` after it), at the speed it plays at; its line told where it arrives.
fn startProbeBlends(
    fleet: *Fleet,
    follows: []ReturnFollow,
    judged_clip: usize,
    blend_follow_frames: usize,
    blend_draws: u32,
) void {
    const blend_steps: u32 = fleet.blendSettings().steps;
    for (follows, 0..) |*follow, character| {
        if (follow.line.kind != .blended) {
            continue;
        }
        const drawn: rbt.DrawnBlend = drawReturnBlend(fleet, character, judged_clip, blend_follow_frames, blend_draws);
        const speed: f32 = fleet.playheads[character].speed;
        fleet.startBlend(character, drawn.clip, drawn.frame, speed, blend_steps);
        follow.line.arriving_clip = drawn.clip;
        follow.line.arriving_frame = drawn.frame;
    }
}

/// THE READINGS OF A RETURNS' PROBE, decision by decision (`probeReturns`): every character read against its HOME -
/// the reference itself for a character on no way, the reference it left for one that follows a way - and noted on
/// its line (`ReturnFollow.note`) while its kind is followed (`ReturnSteps.beginOf`, `lengthOf`). The twins - the
/// first `start_count` characters - are read first, so each start's drift is known before its other variants are
/// measured against it.
///
/// Its scratch: one character's state; each start's twin's drift along the floor and whether the fall has caught the
/// twin - the drift is kept as it was then: a controller's drift while it tracks, never a body on the floor's
/// distance; and each character's last two velocities of every body but the world, its own two then its reference's
/// two - a jerk takes three. Memory: with the `gpa` given to `init`, freed by `deinit`.
const ReturnReader = struct {
    sim_state: State,
    twin_drifts: []f32,
    twin_has_fallen: []bool,
    velocity_rings: []Vec,
    moving_bodies: usize,
    start_count: usize,

    fn init(
        gpa: Allocator,
        m: *const rbt.Model,
        character_count: usize,
        start_count: usize,
    ) !ReturnReader {
        var sim_state: State = try .init(gpa, m.body_count);
        errdefer sim_state.deinit(gpa);
        const twin_drifts: []f32 = try gpa.alloc(f32, start_count);
        errdefer gpa.free(twin_drifts);
        @memset(twin_drifts, 0);
        const twin_has_fallen: []bool = try gpa.alloc(bool, start_count);
        errdefer gpa.free(twin_has_fallen);
        @memset(twin_has_fallen, false);
        const moving_bodies: usize = m.body_count - 1;
        const velocity_rings: []Vec = try gpa.alloc(Vec, character_count * 4 * moving_bodies);
        @memset(velocity_rings, @splat(0));
        const reader: ReturnReader = .{
            .sim_state = sim_state,
            .twin_drifts = twin_drifts,
            .twin_has_fallen = twin_has_fallen,
            .velocity_rings = velocity_rings,
            .moving_bodies = moving_bodies,
            .start_count = start_count,
        };
        return reader;
    }

    fn deinit(reader: *ReturnReader, gpa: Allocator) void {
        reader.sim_state.deinit(gpa);
        gpa.free(reader.twin_drifts);
        gpa.free(reader.twin_has_fallen);
        gpa.free(reader.velocity_rings);
        reader.* = undefined;
    }

    /// CHARACTER `character` READ after the probe's decision `decision` (from 1): its state against home's, its twin's
    /// drift kept where it is a twin, its line noted while its kind is followed, its velocity ring moved on.
    fn read(
        reader: *ReturnReader,
        fleet: *Fleet,
        follow: *ReturnFollow,
        character: usize,
        decision: u32,
        steps: ReturnSteps,
        rule: ReturnRule,
        decision_seconds: f32,
    ) void {
        const kind: ReturnKind = follow.line.kind;
        const start_index: usize = character % reader.start_count;
        const head: usize = fleet.head orelse 0;
        stateOf(fleet.m, &fleet.data[character], &reader.sim_state);
        fleet.homeReferenceAt(character);
        const reference: State = fleet.home_reference.state;
        const sim_state: State = reader.sim_state;
        const err: TrackingError = trackingErrorWithHead(sim_state, reference, fleet.root, fleet.head, fleet.root_up);
        const root_position: Vec = sim_state.positions[fleet.root];
        const root_floor: Vec = vec(root_position[0], root_position[1], 0);
        // The twin's drift along the floor while it stays up; kept as it was once the fall has caught it.
        const is_twin: bool = kind == .on_reference;
        if (is_twin and !reader.twin_has_fallen[start_index]) {
            if (fleet.fallen[character]) {
                reader.twin_has_fallen[start_index] = true;
            } else {
                const reference_root: Vec = reference.positions[fleet.root];
                const reference_floor: Vec = vec(reference_root[0], reference_root[1], 0);
                reader.twin_drifts[start_index] = length3(root_floor - reference_floor);
            }
        }
        const moving_bodies: usize = reader.moving_bodies;
        const ring_length: usize = 4 * moving_bodies;
        const ring: []Vec = reader.velocity_rings[character * ring_length ..][0..ring_length];
        const sim_before_last: []Vec = ring[0..moving_bodies];
        const sim_last: []Vec = ring[moving_bodies..][0..moving_bodies];
        const reference_before_last: []Vec = ring[2 * moving_bodies ..][0..moving_bodies];
        const reference_last: []Vec = ring[3 * moving_bodies ..][0..moving_bodies];
        const sim_now: []const Vec = sim_state.velocities[1..];
        const reference_now: []const Vec = reference.velocities[1..];
        const begin: u32 = steps.beginOf(kind);
        const is_followed: bool = decision > begin and decision <= begin + steps.lengthOf(kind);
        if (is_followed) {
            // The jerk once three of the follow's velocities stand: this decision's and the two before.
            const decisions_read: u32 = decision - begin;
            const has_jerk: bool = decisions_read >= 3;
            const jerk: f32 = if (has_jerk) bodiesJerk(sim_before_last, sim_last, sim_now, decision_seconds) else 0;
            const reference_jerk: f32 = if (has_jerk)
                bodiesJerk(reference_before_last, reference_last, reference_now, decision_seconds)
            else
                0;
            const twin_drift: f32 = if (is_twin) 0 else reader.twin_drifts[start_index];
            const reading: ReturnReading = .{
                .fallen = fleet.fallen[character],
                .head_height = sim_state.positions[head][2],
                .reference_head_height = reference.positions[head][2],
                .pose_distance = err.pose_position,
                .root_distance = err.root_position,
                .twin_drift = twin_drift,
                .root_floor = root_floor,
                .has_jerk = has_jerk,
                .jerk = jerk,
                .reference_jerk = reference_jerk,
            };
            follow.note(reading, rule);
        }
        // The ring moved on: this decision's velocities the last, the last the one before.
        @memcpy(sim_before_last, sim_last);
        @memcpy(sim_last, sim_now);
        @memcpy(reference_before_last, reference_last);
        @memcpy(reference_last, reference_now);
    }
};

/// THE RETURNS' PROBE: how a controller (`actor`, or the servo alone with none) comes back to its reference from apart.
/// Every start of `starts` - frames of the judged clip, `clips[judged_clip]` - begins as each of the probe's variants
/// (`ReturnProbe.variantAt`), side by side in one fleet of every clip of `clips`, variant by variant: character
/// `variant * starts + start`.
///
///     ON THE REFERENCE   the start untouched: the twin every other variant of it is measured beside
///     FALLEN             the character as `clips[lying_clip]` lies, the reference standing over it
///     DRIFTED            the reference moved 1, 2 and 3 m ahead, left, behind and right of the character's heading
///     BLENDED            tracked a second, then the reference blended over 0.3 s into another clip's moment
///
/// Each variant is followed and read at every decision (`ReturnFollow.note`): whether it STAYED UP (SuperMimic's fall
/// never fired), and when it GOT UP (the head back to 0.8 of the reference's), its POSE came BACK (the bodies seen
/// from the root within 10 cm) and its PLACE came BACK (the root within half a metre of the reference's, beyond the
/// twin's own drift at the same decision: a controller that drifts while it tracks is not asked to come back closer
/// than it tracks), each held half a second, and when it was BACK - the three at once, held; the root's path against
/// the straight line; and the bodies' jerk against the reference's (`ReturnLine`). The twin's drift is along the floor
/// and only while the twin stays up (`ReturnReading.twin_drift`): a twin that falls would otherwise lend every variant
/// of its start the distance of a body on the floor. The fleet's episodes never restart
/// (`Fleet.Options.restarts_episodes`): a character lost or fallen is followed on, which is the point.
///
/// A start is kept where its clip has room for the whole follow and a decision more, and where the reference stands
/// at it (`ReturnProbe.standing_share`): coming back to a reference that lies is not the question. The fallen variant
/// exists where `lying_clip` has lying frames, spread over the starts in order. `options` is the task's fleet, judged
/// as `judge` judges it; the lines are appended to `lines` (`gpa`), the characters' order.
///
/// THE LIVE PROBE (`ReturnProbe.live_rises`, with ways): the twins and the fallen starts alone, each fallen start's
/// rises made for its own lie by the source given - a slot of its own among the fleet's clips, past `clips`
/// (`LiveProbeBooks`) - and its other ways the rule's: what a flow's get-ups bring back, read beside the rule's
/// motion capture on the same starts.
pub fn probeReturns(
    gpa: Allocator,
    m: *rbt.Model,
    clips: []const *const dance.Clip,
    judged_clip: usize,
    lying_clip: ?usize,
    options: Fleet.Options,
    starts: []const usize,
    actor: ?Actor,
    probe: ReturnProbe,
    lines: *ArrayList(ReturnLine),
) !void {
    const judged: *const dance.Clip = clips[judged_clip];
    const decision_frames: usize = options.decide_every;
    const decision_seconds: f32 = secondsPerDecision(judged.frame_time, options.decide_every);
    const steps: ReturnSteps = probe.stepsAt(decision_seconds);
    const rule: ReturnRule = probe.ruleAt(decision_seconds);
    const total_steps: u32 = steps.total();
    const total_frames: usize = total_steps * decision_frames;
    // The starts with room for the whole follow and a decision more, and a standing reference.
    const head_heights: []f32 = try referenceHeadHeights(gpa, m, judged, options) orelse &.{};
    defer gpa.free(head_heights);
    assertf(head_heights.len > 0, @src(), "the returns' probe reads the task's head", .{});
    const frames_needed: usize = total_frames + decision_frames;
    const kept_starts: []usize =
        try standingReturnStarts(gpa, judged, head_heights, starts, frames_needed, probe.standing_share);
    defer gpa.free(kept_starts);
    const start_count: usize = kept_starts.len;
    if (start_count == 0) {
        return;
    }
    // The lying frames, where the probe has a lying clip.
    const lying_index: usize = lying_clip orelse 0;
    const lying_frames: []usize = if (lying_clip != null)
        try lyingFrames(gpa, m, clips[lying_index], options, probe.lying_share)
    else
        &.{};
    defer gpa.free(lying_frames);
    const has_lying: bool = lying_frames.len > 0;
    // The fleet: every variant of every start, its episodes never restarted, its blends the probe's length - and, for
    // the live probe, every start's slot past the probe's clips, which none of its characters starts on.
    const variant_count: usize = probe.variantCount(has_lying);
    const character_count: usize = start_count * variant_count;
    var probe_options: Fleet.Options = judgeOptions(options, character_count, judged);
    probe_options.restarts_episodes = false;
    probe_options.blends.seconds = probe.blend_seconds;
    const asks_live: bool = probe.live_rises != null and probe.ways != null;
    var live_books: ?LiveProbeBooks = null;
    defer if (live_books) |*books| books.deinit(gpa);
    var fleet_clips: []const *const dance.Clip = clips;
    var fleet_clips_made: ?[]*const dance.Clip = null;
    defer if (fleet_clips_made) |made| gpa.free(made);
    if (asks_live) {
        const retry_steps: u32 = @max(stepsIn(probe.live_retry_seconds, decision_seconds), 1);
        const rises: LiveRises = probe.live_rises.?;
        live_books = try LiveProbeBooks.init(gpa, m, rises, start_count, character_count, clips.len, retry_steps);
        const with_slots: []*const dance.Clip = try gpa.alloc(*const dance.Clip, clips.len + start_count);
        fleet_clips_made = with_slots;
        @memcpy(with_slots[0..clips.len], clips);
        for (with_slots[clips.len..], live_books.?.slots) |*slot_pointer, *slot| {
            slot_pointer.* = slot;
        }
        fleet_clips = with_slots;
        probe_options.trained_clip_end = clips.len;
    }
    const fleet: *Fleet = try Fleet.init(gpa, m, fleet_clips, probe_options);
    defer fleet.deinit();
    const follows: []ReturnFollow = try gpa.alloc(ReturnFollow, character_count);
    defer gpa.free(follows);
    beginReturnStarts(fleet, probe, judged_clip, kept_starts, lying_index, lying_frames, decision_seconds, follows);
    // Each action begun as the action before its start (`Fleet.actionsBeforeInto`). With no actor the actions stay so:
    // a tracker's servo alone, tracking the reference by PD.
    const actions: []f32 = try gpa.alloc(f32, character_count * fleet.action_width);
    defer gpa.free(actions);
    fleet.actionsBeforeInto(actions);
    var reader: ReturnReader = try .init(gpa, m, character_count, start_count);
    defer reader.deinit(gpa);
    const blend_follow_frames: usize = steps.blend_follow * decision_frames;
    // THE WAYS, for the ways' probe: the menu from the probe's clips, the kind of way each character follows (null at
    // home), and how often they are chosen.
    var way_menu: ?WayMenu = if (probe.ways) |way_clips|
        try wayMenu(gpa, fleet, way_clips, probe.way_rule, probe.lying_share)
    else
        null;
    defer if (way_menu) |*menu| menu.deinit(gpa);
    const way_kinds: []?WayKind = try gpa.alloc(?WayKind, character_count);
    defer gpa.free(way_kinds);
    @memset(way_kinds, null);
    const way_choice_steps: u32 = @max(stepsIn(probe.way_rule.choice_seconds, decision_seconds), 1);
    const books: ?*LiveProbeBooks = if (live_books) |*made_books| made_books else null;
    // Decision by decision: the ways at a choice, the blends at the blended starts' settle's end, the actor and the
    // physics, then every character read.
    for (0..total_steps) |step_index| {
        const step: u32 = @intCast(step_index);
        const is_way_choice: bool = step % way_choice_steps == 0;
        if (way_menu) |*menu| {
            if (is_way_choice) {
                try chooseProbeWays(gpa, fleet, menu, books, follows, way_kinds, step);
            }
        }
        if (step == steps.blend_settle) {
            startProbeBlends(fleet, follows, judged_clip, blend_follow_frames, probe.blend_draws);
        }
        if (actor) |controller| {
            controller.act(controller.context, fleet, actions);
        }
        _ = fleet.step(actions);
        const decision: u32 = step + 1;
        for (follows, 0..) |*follow, character| {
            reader.read(fleet, follow, character, decision, steps, rule, decision_seconds);
        }
    }
    for (follows) |follow| {
        try lines.append(gpa, follow.line);
    }
}

// ------------------------------------------------------------------------------------------------------------------
// THE JUDGE's STARTS AND A CLIP ON THE FLOOR: starts spread evenly over a clip (`evenStarts`), and a clip raised
// clear of the floor, whole or a frame at a time (`liftAboveFloor`, `liftPerFrame`).
// ------------------------------------------------------------------------------------------------------------------

/// Starts every `every` frames across `clip`, from its first startable frame, while a step remains after them -
/// the judge's usual starts (every 0.5 s: `every` = 30 at 60 Hz).
pub fn evenStarts(gpa: Allocator, clip: *const dance.Clip, every: usize) ![]usize {
    assertf(every > 0 and clip.frame_count > 2, @src(), "every {d} frames of {d}", .{ every, clip.frame_count });
    const count: usize = (clip.frame_count - 3) / every + 1;
    const starts: []usize = try gpa.alloc(usize, count);
    for (starts, 0..) |*start, i| {
        start.* = 1 + i * every;
    }
    return starts;
}

/// Any LAFAN1 capture of the tests' `assets`, as its baked take, retargeted onto a floating flex2 and filtered at 5 Hz.
fn loadClip(gpa: Allocator, baked_take: []const u8, seconds: f32) !dance.Clip {
    var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, baked_take);
    defer capture.deinit();
    var rest: codecs.bvh.Data = try codecs.bvh.parse(gpa, assets.lafan1_geno_stance.bytes(), null);
    defer rest.deinit();
    var floating: Rig = undefined;
    try floating.init(gpa, 1.0 / 60.0);
    defer floating.deinit();
    var raw: dance.Clip = try dance.retargetClip(
        gpa,
        floating.model(),
        floating.imported.names,
        &capture,
        &rest,
        .{ .seconds = seconds },
    );
    defer raw.deinit();
    return raw.smoothed(floating.model(), 5.0);
}

/// Raise a whole clip until no part of the robot is below the floor, and say by how much.
///
/// The clip's own grounding puts the feet on the floor in the TYPICAL frame, which leaves the
/// deepest frames underneath it - a pose a simulation cannot reproduce, because the floor pushes
/// back. `d` is scratch.
pub fn liftAboveFloor(m: *const rbt.Model, clip: *dance.Clip, d: *rbt.Data) f32 {
    assertf(
        clip.nq == m.coordinate_count and m.joint_count > 0 and m.joint_type[0] == .free,
        @src(),
        "lifting moves the root's height, so the clip must be this model's and the model must have a free root",
        .{},
    );
    var deepest: f32 = 0.0;
    for (0..clip.frame_count) |f| {
        @memcpy(d.joint_positions, clip.pose(f));
        d.stage = .stale;
        rbt.kinematics(m, d);
        deepest = @min(deepest, dance.lowestBodyPoint(m, d));
    }
    if (deepest >= 0.0) {
        return 0.0;
    }
    const lift: f32 = -deepest;
    for (0..clip.frame_count) |f| {
        clip.targets[f * clip.nq + 2] += lift;
    }
    return lift;
}

/// Raise each FRAME by what that frame needs to clear the floor, smoothed in time.
///
/// A clip's grounding puts the feet on the floor in the typical frame, which leaves the deepest
/// frames underneath it. Raising the whole clip by the deepest of them fixes that and breaks the
/// opposite thing: lift a get-up by the eleven centimetres its lying-down frames need, and its
/// standing frames now float eleven centimetres in the air. Neither a simulation can reproduce.
///
/// So each frame is raised by what it needs and no more - and then the sequence of lifts is
/// smoothed (a Gaussian at `smooth_hz`), because a per-frame correction applied raw is a new source
/// of jitter, and jitter in a reference is force in a tracker. Smoothing gives a little penetration
/// back at the sharpest moments, which is the point of measuring both sides afterwards.
///
/// Returns the largest lift applied. `d` is scratch.
pub fn liftPerFrame(
    gpa: Allocator,
    m: *const rbt.Model,
    clip: *dance.Clip,
    d: *rbt.Data,
    smooth_hz: f32,
) !f32 {
    assertf(
        clip.nq == m.coordinate_count and m.joint_count > 0 and m.joint_type[0] == .free,
        @src(),
        "lifting moves the root's height, so the clip must be this model's and the model must have a free root",
        .{},
    );
    const frames: usize = clip.frame_count;
    const needed: []f32 = try gpa.alloc(f32, frames);
    defer gpa.free(needed);
    for (0..frames) |f| {
        @memcpy(d.joint_positions, clip.pose(f));
        d.stage = .stale;
        rbt.kinematics(m, d);
        needed[f] = @max(0.0, -dance.lowestBodyPoint(m, d));
    }
    // A Gaussian over time, the same shape `Clip.smoothed` uses on velocities: sigma frames for a
    // cutoff at `smooth_hz`, truncated where the weight stops mattering.
    const sigma: f32 = 1.0 / (2.0 * pi * smooth_hz * clip.frame_time);
    const reach: usize = @ceil(3.0 * sigma);
    var largest: f32 = 0.0;
    for (0..frames) |f| {
        var sum: f32 = 0.0;
        var weight: f32 = 0.0;
        const from: usize = f -| reach;
        const to: usize = @min(frames - 1, f + reach);
        for (from..to + 1) |k| {
            const dx: f32 = _f32(_i64(k) - _i64(f)) / sigma;
            const w: f32 = @exp(-0.5 * dx * dx);
            sum += w * needed[k];
            weight += w;
        }
        const lift: f32 = sum / weight;
        clip.targets[f * clip.nq + 2] += lift;
        largest = @max(largest, lift);
    }
    return largest;
}

test "robot_track: a planner's labels are kept once its stretch of plan ends well - dropped where it failed" {
    // FIVE WORLDS, twelve records each, into a ring of eight - so the labels of records 0 to 3 are forgotten by the
    // end. Each world's records, one character a record, and what each record's moment says of the decision before:
    //
    //     B   a plan's first decision            F   that decision failed: it lost the reference
    //     L   a plan's later decision            E   it ended the episode, capped: this record opens another
    //     .   the policy's                       P   it pushed the world: a new stretch of motion, the same episode
    //
    //              record   0 1 2 3 4 5 6 7 8 9 10 11
    //     world 0           B L L L B L L L B L L  L       follows every plan whole
    //     world 1           B . . . B . . . B . .  .       takes each plan's first action alone
    //     world 2           B L L L B L L L B L L  L       its decision 5 fails (F at record 6)
    //     world 3           B L L . B L L . B L L  L       its episode ends after 2 (E at 3); pushed after 6 (P at 7)
    //     world 4           B L L L B L L L B L L  L       its decision 1 fails (F at record 2), and the world lives on
    //                                                      in its aftermath: every record from 2 on is after the loss
    //
    // SETTLED, step by step:
    //     step 1   world 1's [0] kept                 step 7   world 3's [4 5 6] kept whole: the push ends it well
    //     step 3   world 3's [0 1] kept, 2 dropped:   step 8   world 0's [4 5 6 7] kept; world 2's [4 5 6 7]
    //              its goal is the next episode's              dropped with its failed plan; world 4's [4 5 6 7]
    //     step 4   worlds 0 and 2's [0 1 2 3] kept;            dropped, every decision of it after the loss
    //              world 4's [0 1 2 3] dropped        step 9   world 1's [8] kept
    //              with its failed plan
    //     step 5   world 1's [4] kept
    // and the stretches begun at 8 still open at the end. After record 11 the ring holds 4 to 11.
    const gpa: Allocator = testing_allocator;
    const world_count: usize = 5;
    const record_count: usize = 12;
    const ring_capacity: usize = 8;
    const actions = [world_count]*const [record_count]u8{
        "BLLLBLLLBLLL",
        "B...B...B...",
        "BLLLBLLLBLLL",
        "BLL.BLL.BLLL",
        "BLLLBLLLBLLL",
    };
    const events = [world_count]*const [record_count]u8{
        "............",
        "............",
        "......F.....",
        "...E...P....",
        "..F.........",
    };
    // The first record after a loss in each world that lives on after one, or none.
    const aftermath_from = [world_count]?usize{ null, null, null, null, 2 };
    var labels: LabelBooks = try .init(gpa, world_count, ring_capacity);
    defer labels.deinit(gpa);
    var episode_steps: [world_count]u32 = @splat(10);
    var moments: [world_count]rbt.RecordMoment = undefined;
    for (0..record_count) |record| {
        for (0..world_count) |world| {
            const event: u8 = events[world][record];
            const action: u8 = actions[world][record];
            const opens_episode: bool = event == 'E';
            if (opens_episode) {
                episode_steps[world] = 0;
            }
            const after_loss: bool = if (aftermath_from[world]) |first| record >= first else false;
            moments[world] = .{
                .starts_segment = opens_episode or event == 'P',
                .episode_step = episode_steps[world],
                .after_loss = after_loss,
                .labelled = action != '.',
                .begins_plan = action == 'B',
                .previous_decision_failed = event == 'F',
            };
            episode_steps[world] += 1;
        }
        labels.appendStep(&moments, record);
    }
    // KEPT, in the order settled, records 0 to 3 forgotten.
    const expected = [_]Label{
        .{ .env = 1, .index = 4 },
        .{ .env = 3, .index = 4 },
        .{ .env = 3, .index = 5 },
        .{ .env = 3, .index = 6 },
        .{ .env = 0, .index = 4 },
        .{ .env = 0, .index = 5 },
        .{ .env = 0, .index = 6 },
        .{ .env = 0, .index = 7 },
        .{ .env = 1, .index = 8 },
    };
    try expectEqualSlices(Label, &expected, labels.keptLabels());
    // The counts since the beginning: 8 + 3 + 4 + 5 kept, forgotten ones among them; world 2's four and world 4's
    // first four dropped with their failed plans, world 4's next four for their decisions after its loss; world 3's
    // record 2 dropped where its episode ended.
    try expectEqual(@as(u64, 20), labels.labels_kept);
    try expectEqual(@as(u64, 8), labels.labels_dropped_with_failed_plans);
    try expectEqual(@as(u64, 4), labels.labels_dropped_after_losses);
    try expectEqual(@as(u64, 1), labels.labels_dropped_at_episode_ends);
    // The stretches begun at record 8 still open - world 1 took its plan's first action alone, and that one is kept.
    const open_lengths = [world_count]u32{ 4, 0, 4, 4, 4 };
    try expectEqualSlices(u32, &open_lengths, labels.stretch_length);
    // DRAWN UNIFORMLY: every kept label drawn, each about as often as the others.
    var prng: Random.DefaultPrng = .init(5);
    const random: Random = prng.random();
    var draws_of: [expected.len]u32 = @splat(0);
    const draw_count: u32 = 9000;
    for (0..draw_count) |_| {
        const drawn: Label = labels.drawLabel(random) orelse return error.NothingKept;
        const at: usize = for (expected, 0..) |label, place| {
            if (label.env == drawn.env and label.index == drawn.index) {
                break place;
            }
        } else return error.DrawnLabelNotKept;
        draws_of[at] += 1;
    }
    const mean_draws: f32 = _f32(draw_count) / _f32(expected.len);
    for (draws_of) |draws| {
        try expect(@abs(_f32(draws) - mean_draws) < 0.2 * mean_draws);
    }
}

test "robot_track: a judgement's standard errors are the per-start formulas, worked from its sums - its rate's too" {
    // Four starts: their first episodes lasted 100, 50, 200 and 30 steps, the third reaching the clip's end and the
    // others losing the reference, with 200, 100, 200 and 300 steps of the clip before them. The judgement keeps only
    // sums; its errors must be the formulas worked from the starts themselves - the delta method's residuals t - R f
    // for the ratio, the shares' sample deviation for the mean share.
    const episode_steps = [4]f64{ 100, 50, 200, 30 };
    const failed = [4]f64{ 1, 1, 0, 1 };
    const available = [4]f64{ 200, 100, 200, 300 };
    var judgement: Judgement = .{
        .starts = 4,
        .failures = 3,
        .reached_end = 1,
        .watched_steps = 380,
        .reward_sum = 0,
        .frame_time = 1.0 / 60.0,
    };
    for (episode_steps, failed, available) |steps, failure, steps_available| {
        const share: f64 = steps / steps_available;
        judgement.tracked_steps_squares += steps * steps;
        judgement.failed_starts_steps += steps * failure;
        judgement.tracked_share_sum += share;
        judgement.tracked_share_squares += share * share;
    }
    // The delta method from the starts: R = 380 / 3 steps per failure, the residuals t - R f.
    const ratio: f64 = 380.0 / 3.0;
    var residual_squares: f64 = 0;
    for (episode_steps, failed) |steps, failure| {
        const residual: f64 = steps - ratio * failure;
        residual_squares += residual * residual;
    }
    const expected_steps_error: f64 = @sqrt(residual_squares / 3.0) / (@sqrt(4.0) * 0.75);
    const expected_error: f32 = @floatCast(expected_steps_error / 60.0);
    try expectApproxEqRel(expected_error, judgement.meanTimeToFailureError().?, 1.0e-5);
    // The failure rate, L = 3 / 380 failures a step, 60 steps a second; its error the larger of the delta method's,
    // from the residuals f - L t, and the count's, sqrt(3) / 380.
    const rate: f64 = 3.0 / 380.0;
    var rate_residual_squares: f64 = 0;
    for (episode_steps, failed) |steps, failure| {
        const residual: f64 = failure - rate * steps;
        rate_residual_squares += residual * residual;
    }
    const residuals_rate_error: f64 = @sqrt(rate_residual_squares / 3.0) / (@sqrt(4.0) * 95.0);
    const count_rate_error: f64 = @sqrt(3.0) / 380.0;
    const expected_rate_error: f32 = @floatCast(@max(residuals_rate_error, count_rate_error) * 60.0);
    try expectApproxEqRel(_f32(rate * 60.0), judgement.failureRate(), 1.0e-5);
    try expectApproxEqRel(expected_rate_error, judgement.failureRateError().?, 1.0e-5);
    // The mean share and its error from the shares 0.5, 0.5, 1 and 0.1.
    const shares = [4]f64{ 0.5, 0.5, 1.0, 0.1 };
    var share_deviation_squares: f64 = 0;
    for (shares) |share| {
        share_deviation_squares += (share - 0.525) * (share - 0.525);
    }
    const expected_share_error: f32 = @floatCast(@sqrt(share_deviation_squares / 3.0 / 4.0));
    try expectApproxEqRel(@as(f32, 0.525), judgement.meanTrackedShare(), 1.0e-6);
    try expectApproxEqRel(expected_share_error, judgement.meanTrackedShareError().?, 1.0e-5);
    // No failure: the mean time to failure is a lower bound, without an error; one start: no spread to measure.
    var never_failed: Judgement = judgement;
    never_failed.failures = 0;
    never_failed.failed_starts_steps = 0;
    try expectEqual(@as(?f32, null), never_failed.meanTimeToFailureError());
    // Its rate is 0, give or take one failure in the 380 steps watched.
    try expectEqual(@as(f32, 0), never_failed.failureRate());
    try expectApproxEqRel(@as(f32, 60.0 / 380.0), never_failed.failureRateError().?, 1.0e-5);
    var one_start: Judgement = judgement;
    one_start.starts = 1;
    try expectEqual(@as(?f32, null), one_start.meanTrackedShareError());
}

test "robot_track: a window across a cut - its steps counted to its first record's segment's end, by hand" {
    // One character's books of 21 records, written by hand: segment 0 from record 0 to 9 - an episode ending at its
    // fallen state, record 9 - segment 1 from 10 to 14, a push after 14, and segment 2 from 15. A window of 8
    // transitions counts its steps while each one's record after it is in its first record's segment
    // (`Books.stepsInSegment`):
    //
    //     first record    0    2    4    9    10   12
    //     counted         8    7    5    0    4    2
    //
    // A window from the fallen state counts nothing, so none is drawn from it; every window drawn across cuts
    // (`sampleWindowAcrossCuts`) counts what `stepsInSegment` counts, from a record whose whole window the books
    // hold; and the episode's last transition, 8 to 9, is counted in the eight windows from records 1 to 8, each at a
    // step of its own - where a window inside one segment counts it in one, the window from record 1.
    const capacity: usize = 32;
    var segments: [capacity]u32 = @splat(0);
    for (10..15) |record| {
        segments[record] = 1;
    }
    for (15..21) |record| {
        segments[record] = 2;
    }
    const episode_steps: [capacity]?u32 = @splat(null);
    const after_loss: [capacity]bool = @splat(false);
    const written = [_]u64{21};
    const books: Replay.Books = .{
        .envs = 1,
        .capacity = capacity,
        .segments = &segments,
        .episode_steps = &episode_steps,
        .after_loss = &after_loss,
        .written = &written,
    };
    const steps: usize = 8;
    const Expected = struct { first: u64, counted: usize };
    const expected = [_]Expected{
        .{ .first = 0, .counted = 8 },
        .{ .first = 2, .counted = 7 },
        .{ .first = 4, .counted = 5 },
        .{ .first = 9, .counted = 0 },
        .{ .first = 10, .counted = 4 },
        .{ .first = 12, .counted = 2 },
    };
    for (expected) |case| {
        try expectEqual(case.counted, books.stepsInSegment(0, case.first, steps));
    }
    // Drawn: each window's count its first record's, never 0, the window inside the books; every first record that
    // begins a counted transition drawn in time.
    var generator: Random.DefaultPrng = .init(5);
    const random: Random = generator.random();
    var drawn_firsts: [capacity]bool = @splat(false);
    for (0..2000) |_| {
        const window: Replay.Window = books.sampleWindowAcrossCuts(random, steps) orelse return error.NoWindow;
        const counted: usize = window.counted_steps orelse return error.NoCount;
        try expect(counted > 0);
        try expectEqual(books.stepsInSegment(0, window.first, steps), counted);
        try expect(window.first + steps < written[0]);
        drawn_firsts[@intCast(window.first)] = true;
    }
    for (0..13) |first| {
        const begins_a_counted_transition: bool = books.stepsInSegment(0, first, steps) > 0;
        try expectEqual(begins_a_counted_transition, drawn_firsts[first]);
    }
    // The episode's last transition, record 8 to 9: counted by every window whose first record is 1 to 8, at its
    // step 8 - first.
    var windows_counting_it: usize = 0;
    for (0..13) |first| {
        const starts_by_it: bool = first <= 8 and first + steps > 8;
        if (!starts_by_it) {
            continue;
        }
        const step_of_it: usize = 8 - first;
        if (books.stepsInSegment(0, first, steps) > step_of_it) {
            windows_counting_it += 1;
        }
    }
    try expectEqual(@as(usize, 8), windows_counting_it);
}

test "robot_track: the judge - the same starts every time, identical twice, every start counted once" {
    // The judge's known answers, on the rig and the walk. Evenly spaced starts land where they should; two judgements
    // of the same controller are IDENTICAL (nothing in the judge is random); every start's first episode is counted
    // exactly once, ended by the rule or by the clip (the judge caps nothing before the clip's end); and the servo
    // alone (no actor) is exactly an actor that asks for no offsets.
    const options = @import("build_options");
    const slow: bool = comptime @hasDecl(options, "slow_tests") and options.slow_tests;
    if (!slow) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var walk: dance.Clip = try loadClip(gpa, assets.walk.bytes(), 10.0);
    defer walk.deinit();
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    var scratch_data: rbt.Data = try .init(gpa, m);
    defer scratch_data.deinit();
    _ = try liftPerFrame(gpa, m, &walk, &scratch_data, 3.0);

    const starts: []usize = try evenStarts(gpa, &walk, 60);
    defer gpa.free(starts);
    try expect(starts[0] == 1 and starts[1] == 61);
    try expect(starts[starts.len - 1] + 1 < walk.frame_count);
    try expect(starts[starts.len - 1] + 60 + 1 >= walk.frame_count); // and no room for one more

    const servo: Judgement = try judge(gpa, m, &walk, .{}, starts, null);
    const again: Judgement = try judge(gpa, m, &walk, .{}, starts, null);
    try expect(std.meta.eql(servo, again));
    try expect(servo.failures + servo.reached_end == servo.starts);

    const NoOffsets = struct {
        fn act(context: *anyopaque, fleet: *Fleet, actions: []f32) void {
            _ = context;
            _ = fleet;
            @memset(actions, 0.0);
        }
    };
    var unused: u8 = 0;
    const zero: Judgement = try judge(gpa, m, &walk, .{}, starts, .{ .context = &unused, .act = NoOffsets.act });
    try expect(std.meta.eql(servo, zero));

    // Spread over "frames" - 7 steps at a time, as a page would - it is the same judgement.
    var judging: Judging = try .init(gpa, m, &walk, .{}, starts);
    defer judging.deinit();
    var calls: usize = 0;
    while (!judging.advance(null, 7)) {
        calls += 1;
    }
    try expect(calls > 1);
    try expect(std.meta.eql(judging.result, servo));
}

test "robot_track: two axes and back" {
    var rng: Random.DefaultPrng = .init(4);
    const random: Random = rng.random();
    var worst: f32 = 0.0;
    for (0..2000) |_| {
        const axis: Vec = normalize3(vec(random.floatNorm(f32), random.floatNorm(f32), random.floatNorm(f32)));
        const q: Quat = quatFromNormAxisAngle(axis, (2.0 * random.float(f32) - 1.0) * pi);
        var back: Quat = fromTwoAxis(twoAxis(q));
        if (dot3(vec(back[0], back[1], back[2]), vec(q[0], q[1], q[2])) + back[3] * q[3] < 0.0) {
            back = -back; // q and -q are the same rotation; compare the nearer one
        }
        worst = @max(worst, length3(vec(back[0] - q[0], back[1] - q[1], back[2] - q[2])) + @abs(back[3] - q[3]));
    }
    try expect(worst < 1.0e-6);
}

test "robot_track: the root's cost weighs against the bodies as SuperMimic's root against its bodies" {
    // A world and three character bodies, the first the root: 51 features. The two bodies beside the root move their
    // positions' numbers by 0.2 and their axes' by 0.5; the root's never move - floored at 0.001, and left out, else
    // they alone would decide. Half the bodies' weight: 0.5 x (2 / 51) / 0.2^2 per m^2 and 0.5 x (2 / 51) / 0.5^2.
    const gpa: Allocator = testing_allocator;
    const bodies: usize = 4;
    const root: usize = 1;
    const spreads: []f32 = try gpa.alloc(f32, localSize(bodies));
    defer gpa.free(spreads);
    @memset(spreads, 1.0);
    for (1..bodies) |body| {
        const is_root: bool = body == root;
        @memset(spreads[localPositionColumn(bodies, body)..][0..3], if (is_root) 1.0e-3 else 0.2);
        @memset(spreads[localRotationColumn(bodies, body)..][0..6], if (is_root) 1.0e-3 else 0.5);
    }
    const weights: RootCostWeights = rootCostWeights(spreads, bodies, root, .{});
    try expectApproxEqRel(0.5 * (2.0 / 51.0) / (0.2 * 0.2), weights.position, 1.0e-5);
    try expectApproxEqRel(0.5 * (2.0 / 51.0) / (0.5 * 0.5), weights.rotation, 1.0e-5);
    // The shares scale the weights, and a share of 0 turns a term off.
    const position_only: RootCostWeights = rootCostWeights(spreads, bodies, root, .{ .position = 1.0, .rotation = 0 });
    try expectApproxEqRel(2.0 * weights.position, position_only.position, 1.0e-5);
    try expect(position_only.rotation == 0);
}

test "robot_track: local is blind to where you stand and which way you face - and to nothing else" {
    const gpa: Allocator = testing_allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    const root: usize = 1; // the first body below the world is the character's root
    var state: State = try .init(gpa, m.body_count);
    defer state.deinit(gpa);
    var moved: State = try .init(gpa, m.body_count);
    defer moved.deinit(gpa);
    const before: []f32 = try gpa.alloc(f32, localSize(m.body_count));
    defer gpa.free(before);
    const after: []f32 = try gpa.alloc(f32, localSize(m.body_count));
    defer gpa.free(after);
    var rng: Random.DefaultPrng = .init(11);
    const random: Random = rng.random();

    var worst_invariant: f32 = 0.0;
    var weakest_control: f32 = 1.0e9;
    for (0..16) |_| {
        rig.scatter(random, 0.6);
        stateOf(m, &rig.data, &state);
        local(state, root, before);

        // Turn the whole character about the world's up axis and walk it somewhere else. The free
        // root carries a position, a quaternion, a world linear velocity and an angular velocity in
        // its own frame - so the first three turn, and the last one doesn't.
        const yaw: Quat = quatFromNormAxisAngle(vec(0, 0, 1), 2.0 * random.float(f32) - 1.0);
        const move: Vec = vec(10.0 * random.float(f32), -4.0 * random.float(f32), 0.0);
        const saved_pos: [7]f32 = rig.data.joint_positions[0..7].*;
        const saved_vel: [6]f32 = rig.data.joint_velocities[0..6].*;
        const p: Vec = rotate(yaw, vec(saved_pos[0], saved_pos[1], saved_pos[2])) + move;
        const q: Quat = qmul(yaw, .{ saved_pos[3], saved_pos[4], saved_pos[5], saved_pos[6] });
        const v: Vec = rotate(yaw, vec(saved_vel[0], saved_vel[1], saved_vel[2]));
        rig.data.joint_positions[0..3].* = .{ p[0], p[1], p[2] };
        rig.data.joint_positions[3..7].* = .{ q[0], q[1], q[2], q[3] };
        rig.data.joint_velocities[0..3].* = .{ v[0], v[1], v[2] };
        rig.data.stage = .stale;
        rbt.forward(m, &rig.data);
        stateOf(m, &rig.data, &moved);
        local(moved, root, after);
        for (before, after) |a, b| {
            worst_invariant = @max(worst_invariant, @abs(a - b));
        }

        // ...and the controls. A representation blind to everything would be useless: lifting the
        // character must change its heights, and tipping it must change the up vector.
        rig.data.joint_positions[2] += 0.25;
        rig.data.stage = .stale;
        rbt.forward(m, &rig.data);
        stateOf(m, &rig.data, &moved);
        local(moved, root, after);
        var lifted: f32 = 0.0;
        for (before, after) |a, b| {
            lifted = @max(lifted, @abs(a - b));
        }
        rig.data.joint_positions[0..7].* = saved_pos;
        const pitch: Quat = quatFromNormAxisAngle(vec(1, 0, 0), 0.3);
        const tipped: Quat = qmul(pitch, .{ saved_pos[3], saved_pos[4], saved_pos[5], saved_pos[6] });
        rig.data.joint_positions[3..7].* = .{ tipped[0], tipped[1], tipped[2], tipped[3] };
        rig.data.stage = .stale;
        rbt.forward(m, &rig.data);
        stateOf(m, &rig.data, &moved);
        local(moved, root, after);
        var tilted: f32 = 0.0;
        for (before, after) |a, b| {
            tilted = @max(tilted, @abs(a - b));
        }
        weakest_control = @min(weakest_control, @min(lifted, tilted));
    }
    report.print("\n  local: worst change under a yaw and a walk {e:.2}; " ++
        "weakest change under a lift or a tilt {d:.3}\n", .{
        worst_invariant,
        weakest_control,
    });
    try expect(worst_invariant < 1.0e-5);
    try expect(weakest_control > 0.1);
}

/// A gradient sink for a test (`rbt.requireTrackingGradientSink`): each body's gradients added up, in the world's axes.
const BodyGradients = struct {
    positions: []Vec,
    rotations: []Vec,
    velocities: []Vec,
    angular: []Vec,

    pub fn addPosition(self: *BodyGradients, body: usize, v: Vec) void {
        self.positions[body] += v;
    }

    pub fn addRotation(self: *BodyGradients, body: usize, v: Vec) void {
        self.rotations[body] += v;
    }

    pub fn addVelocity(self: *BodyGradients, body: usize, v: Vec) void {
        self.velocities[body] += v;
    }

    pub fn addAngular(self: *BodyGradients, body: usize, v: Vec) void {
        self.angular[body] += v;
    }
};

/// The weighted sum of a state's features, `weights . local(state)`, in f64 - what `localBackward`'s test
/// differentiates.
fn weightedFeatures(
    state: State,
    root: usize,
    weights: []const f32,
    features: []f32,
) f64 {
    local(state, root, features);
    var total: f64 = 0;
    for (weights, features) |weight, feature| {
        total += @as(f64, weight) * feature;
    }
    return total;
}

test "robot_track: the features' backward - each body's and the root's gradient against central differences" {
    // Five bodies - the world, a root, three more - in random poses and motion, the root among them turned and moved
    // anywhere; random weights g on every feature. L = g . local(state) is differentiated by `localBackward` and by
    // central differences in every body's position, velocity and angular velocity, and in a turn of its rotation on
    // the left about each axis of the world - the root's too, which moves every other body's features. L is linear in
    // the positions and the velocities (their differences exact but for rounding) and smooth in the rotations: a step
    // of 1e-2 leaves the turns' differences some 1e-4 off, f32's rounding some 1e-5.
    const gpa: Allocator = testing_allocator;
    const body_count: usize = 5;
    const root: usize = 1;
    var state: State = try .init(gpa, body_count);
    defer state.deinit(gpa);
    var rng: Random.DefaultPrng = .init(37);
    const random: Random = rng.random();
    for (0..body_count) |b| {
        const axis: Vec = normalize3(vec(random.floatNorm(f32), random.floatNorm(f32), random.floatNorm(f32)));
        state.rotations[b] = quatFromNormAxisAngle(axis, 3.0 * random.float(f32));
        state.positions[b] = vec(random.floatNorm(f32), random.floatNorm(f32), 1.0 + 0.3 * random.floatNorm(f32));
        state.velocities[b] = vec(random.floatNorm(f32), random.floatNorm(f32), random.floatNorm(f32));
        state.angular[b] = splat(2.0) * vec(random.floatNorm(f32), random.floatNorm(f32), random.floatNorm(f32));
    }
    const count: usize = localSize(body_count);
    const weights: []f32 = try gpa.alloc(f32, 2 * count);
    defer gpa.free(weights);
    const features: []f32 = weights[count..];
    for (weights[0..count]) |*weight| {
        weight.* = random.floatNorm(f32);
    }
    const numbers: []Vec = try gpa.alloc(Vec, 4 * body_count);
    defer gpa.free(numbers);
    @memset(numbers, vec_zero);
    var exact: BodyGradients = .{
        .positions = numbers[0..body_count],
        .rotations = numbers[body_count..][0..body_count],
        .velocities = numbers[2 * body_count ..][0..body_count],
        .angular = numbers[3 * body_count ..][0..body_count],
    };
    localBackward(*BodyGradients, state, root, weights[0..count], &exact);
    const step: f32 = 1.0e-2;
    var largest: f32 = 0;
    var worst: f32 = 0;
    for (1..body_count) |b| {
        // An inline loop: a vector's lane is named at compile time.
        inline for (0..3) |axis| {
            var unit: Vec = vec_zero;
            unit[axis] = 1.0;
            const vector_kinds = [_]struct { values: []Vec, exact: []Vec }{
                .{ .values = state.positions, .exact = exact.positions },
                .{ .values = state.velocities, .exact = exact.velocities },
                .{ .values = state.angular, .exact = exact.angular },
            };
            for (vector_kinds) |kind| {
                const kept: Vec = kind.values[b];
                kind.values[b] = kept + splat(step) * unit;
                const above: f64 = weightedFeatures(state, root, weights[0..count], features);
                kind.values[b] = kept - splat(step) * unit;
                const below: f64 = weightedFeatures(state, root, weights[0..count], features);
                kind.values[b] = kept;
                const difference: f32 = @floatCast((above - below) / (2.0 * step));
                largest = @max(largest, @abs(kind.exact[b][axis]));
                worst = @max(worst, @abs(difference - kind.exact[b][axis]));
            }
            // A turn of the rotation on the left about the world's axis.
            const kept_rotation: Quat = state.rotations[b];
            state.rotations[b] = qmul(quatFromNormAxisAngle(unit, step), kept_rotation);
            const turned_up: f64 = weightedFeatures(state, root, weights[0..count], features);
            state.rotations[b] = qmul(quatFromNormAxisAngle(unit, -step), kept_rotation);
            const turned_down: f64 = weightedFeatures(state, root, weights[0..count], features);
            state.rotations[b] = kept_rotation;
            const turn_difference: f32 = @floatCast((turned_up - turned_down) / (2.0 * step));
            largest = @max(largest, @abs(exact.rotations[b][axis]));
            worst = @max(worst, @abs(turn_difference - exact.rotations[b][axis]));
        }
    }
    report.print("\n  localBackward: the largest gradient {d:.3}, the worst difference from it {e:.2}\n", .{
        largest,
        worst,
    });
    try expect(largest > 1.0);
    try expect(worst < 2.0e-3 * largest);
}

test "robot_track: the integrator reproduces the simulator's next state" {
    const gpa: Allocator = testing_allocator;
    var coarse: f32 = 0.0;
    var fine: f32 = 0.0;
    for ([_]f32{ 1.0 / 60.0, 1.0 / 120.0 }, 0..) |dt, pass| {
        var rig: Rig = undefined;
        try rig.init(gpa, dt);
        defer rig.deinit();
        const m: *rbt.Model = rig.model();
        var before: State = try .init(gpa, m.body_count);
        defer before.deinit(gpa);
        var after: State = try .init(gpa, m.body_count);
        defer after.deinit(gpa);
        var predicted: State = try .init(gpa, m.body_count);
        defer predicted.deinit(gpa);
        const linear: []Vec = try gpa.alloc(Vec, m.body_count);
        defer gpa.free(linear);
        const angular: []Vec = try gpa.alloc(Vec, m.body_count);
        defer gpa.free(angular);
        var rng: Random.DefaultPrng = .init(23);
        const random: Random = rng.random();
        var worst_position: f32 = 0.0;
        var worst_rotation: f32 = 0.0;
        var worst_velocity: f32 = 0.0;
        var mean_position: f32 = 0.0;
        var counted: f32 = 0.0;
        for (0..16) |_| {
            rig.scatter(random, 0.6);
            stateOf(m, &rig.data, &before);
            rbt.step(m, &rig.data);
            rbt.forward(m, &rig.data);
            stateOf(m, &rig.data, &after);

            // The accelerations the simulator actually produced, fed back through the integrator:
            // the velocities then match exactly, and the positions and rotations differ only by
            // what an explicit step costs.
            accelerationsBetween(before, after, dt, linear, angular);
            predicted.copyFrom(before);
            integrate(&predicted, linear, angular, dt);
            for (1..m.body_count) |b| {
                const off: f32 = length3(predicted.positions[b] - after.positions[b]);
                worst_position = @max(worst_position, off);
                mean_position += off;
                counted += 1.0;
                worst_velocity = @max(worst_velocity, length3(predicted.velocities[b] - after.velocities[b]));
                var rel: Quat = qmul(predicted.rotations[b], conjugate(after.rotations[b]));
                if (rel[3] < 0.0) {
                    rel = -rel;
                }
                // Small angles from the VECTOR part: acos of a w near 1 loses half its digits in
                // f32, and would report its own precision floor (about 1e-3 rad) as the error.
                worst_rotation = @max(worst_rotation, 2.0 * length3(vec(rel[0], rel[1], rel[2])));
            }
        }
        mean_position /= counted;
        report.print("  integrator at {d:.0} Hz: worst position {d:.5} m (mean {d:.6}), " ++
            "rotation {d:.6} rad, velocity {e:.2}\n", .{
            1.0 / dt,
            worst_position,
            mean_position,
            worst_rotation,
            worst_velocity,
        });
        try expect(worst_velocity < 1.0e-5);
        if (pass == 0) {
            coarse = mean_position;
        } else {
            fine = mean_position;
        }
    }
    // One frame at 60 Hz costs a couple of millimetres, and halving the step quarters it - the
    // signature of an O(dt^2) local error, which is what an explicit step is allowed.
    try expect(coarse < 0.005);
    try expect(fine < 0.35 * coarse);
}

test "robot_track: a zero action is the reference, exactly" {
    const gpa: Allocator = testing_allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    try expect(actionSize(m) == m.dof_count - 6);
    var rng: Random.DefaultPrng = .init(5);
    rig.scatter(rng.random(), 0.5);
    const reference: []f32 = try gpa.dupe(f32, rig.data.joint_positions);
    defer gpa.free(reference);
    const scratch: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(scratch);
    const target: []f32 = try gpa.alloc(f32, m.coordinate_count);
    defer gpa.free(target);
    const zero: []f32 = try gpa.alloc(f32, actionSize(m));
    defer gpa.free(zero);
    @memset(zero, 0.0);
    applyAction(m, reference, zero, 0.25, scratch, target);
    // Not "close": the same numbers. A tracker's policy starts at zero, and its first step must be
    // the reference itself, not the reference plus a rounding error.
    for (reference, target) |a, b| {
        try expect(a == b);
    }
}

test "robot_track: a bounded action moves every body a bounded amount" {
    const gpa: Allocator = testing_allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    const reference_pose: []f32 = try gpa.alloc(f32, m.coordinate_count);
    defer gpa.free(reference_pose);
    const reference_xpos: []Vec = try gpa.alloc(Vec, m.body_count);
    defer gpa.free(reference_xpos);
    var moved: rbt.Data = try .init(gpa, m);
    defer moved.deinit();
    const scratch: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(scratch);
    const action: []f32 = try gpa.alloc(f32, actionSize(m));
    defer gpa.free(action);
    var rng: Random.DefaultPrng = .init(9);
    const random: Random = rng.random();
    var worst: [2]f32 = .{ 0.0, 0.0 };
    for ([_]f32{ 0.2, 0.1 }, 0..) |scale, pass| {
        var inner: Random.DefaultPrng = .init(17);
        const inner_random: Random = inner.random();
        for (0..32) |_| {
            rig.scatter(random, 0.5);
            @memcpy(reference_pose, rig.data.joint_positions);
            @memcpy(reference_xpos, rig.data.body_positions);
            for (action) |*a| {
                a.* = 2.0 * inner_random.float(f32) - 1.0;
            }
            applyAction(m, reference_pose, action, scale, scratch, moved.joint_positions);
            clampHinges(m, moved.joint_positions);
            moved.stage = .stale;
            rbt.kinematics(m, &moved);
            for (1..m.body_count) |b| {
                worst[pass] = @max(worst[pass], length3(moved.body_positions[b] - reference_xpos[b]));
            }
        }
    }
    report.print("\n  action reach: worst body moved {d:.3} m at 0.2 rad, {d:.3} m at 0.1 rad\n", .{
        worst[0],
        worst[1],
    });
    // The offsets have to be small enough that a policy nudges the reference rather than replacing
    // it, and the reach has to be roughly proportional to the scale - no joint amplifying it.
    try expect(worst[0] < 0.5);
    try expect(worst[1] < 0.62 * worst[0]);
}

/// The walk clip, retargeted onto flex2 and filtered, as every tracking test wants it.
fn loadWalk(gpa: Allocator) !dance.Clip {
    return loadClip(gpa, assets.walk.bytes(), 10.0);
}

test "robot_track: the servo on a fixed base - computed torque against the PD law" {
    // What the policy inherits. Same walk, same targets, two ways of turning them into torque:
    // exact computed torque (which knows the whole model and follows the clip to a hundredth of a
    // degree), and the joint PD servo a policy actually acts through (which knows a spring and a
    // damping ratio, and sags under gravity). The gap between them is the policy's job.
    const options = @import("build_options");
    const slow: bool = comptime @hasDecl(options, "slow_tests") and options.slow_tests;
    if (!slow) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var clip: dance.Clip = try loadWalk(gpa);
    defer clip.deinit();

    var rig: Rig = undefined;
    try rig.initAs(gpa, 1.0 / 60.0, true);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    dance.limpKeepArmature(m);
    const root_len: usize = clip.nq - m.coordinate_count;
    try expect(root_len == 7);
    var target: rbt.Data = try .init(gpa, m);
    defer target.deinit();
    var tracker: dance.Tracker = try .init(gpa, m.dof_count);
    defer tracker.deinit();
    const accel: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(accel);
    const torque: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(torque);
    const scratch: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(scratch);
    const full: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(full);
    const dense: []f32 = try gpa.alloc(f32, m.dof_count * m.dof_count);
    defer gpa.free(dense);
    const dt: f32 = clip.frame_time;

    const Law = struct { name: []const u8, gains: ?Gains };
    const laws = [_]Law{
        .{ .name = "computed torque (feedforward)", .gains = null },
        .{ .name = "spring at 20 Hz             ", .gains = .{ .frequency = 20.0 } },
        .{ .name = "spring at 10 Hz             ", .gains = .{ .frequency = 10.0 } },
        .{ .name = "spring at 40 Hz             ", .gains = .{ .frequency = 40.0 } },
    };
    var worst: [laws.len]f32 = @splat(0.0);
    var mean: [laws.len]f32 = @splat(0.0);
    for (laws, 0..) |law_spec, law| {
        rig.data.reset(m);
        @memcpy(rig.data.joint_positions, clip.pose(1)[root_len..]);
        rbt.differentiatePos(m, rig.data.joint_velocities, clip.pose(0)[root_len..], clip.pose(1)[root_len..], dt);
        rig.data.stage = .stale;
        for (1..clip.frame_count - 1) |f| {
            const before: []const f32 = clip.pose(f - 1)[root_len..];
            const now: []const f32 = clip.pose(f)[root_len..];
            const next: []const f32 = clip.pose(f + 1)[root_len..];
            rbt.forward(m, &rig.data);
            rbt.biasForce(m, &rig.data);
            if (law_spec.gains) |gains| {
                pdTorques(m, &rig.data, now, gains, dt, accel, scratch, dense, full, torque);
            } else {
                tracker.accelerations(m, &rig.data, .{ before, now, next }, 20.0, dt, accel);
                rbt.inverseDynamics(m, &rig.data, accel, torque);
            }
            @memcpy(rig.data.applied_joint_forces, torque);
            rbt.step(m, &rig.data);
            rbt.forward(m, &rig.data);
            @memcpy(target.joint_positions, next);
            target.stage = .stale;
            rbt.kinematics(m, &target);
            const off: f32 = dance.worstBodyErrorDeg(m, rig.data.body_orientations, target.body_orientations);
            worst[law] = @max(worst[law], off);
            mean[law] += off / _f32(clip.frame_count - 2);
        }
    }
    for (laws, 0..) |law_spec, law| {
        report.print("  walk, fixed base, {s}: {d:8.3} deg mean, {d:8.3} worst\n", .{
            law_spec.name,
            mean[law],
            worst[law],
        });
    }
    // Computed torque knows where the clip is going next and follows it to a hundredth of a
    // degree. The spring only knows where the clip is NOW, so it lags by a few degrees - and it
    // had better, because a spring that tracked as well as computed torque would mean something is
    // feeding the reference's velocity in behind our backs, and the policy's offsets would have
    // nothing left to do.
    try expect(mean[0] < 0.1);
    try expect(mean[1] > 1.0 and mean[1] < 6.0);
}

test "robot_track: the reward is 1 on the reference and falls from there" {
    const gpa: Allocator = testing_allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    const root: usize = 1;
    var reference: State = try .init(gpa, m.body_count);
    defer reference.deinit(gpa);
    var sim: State = try .init(gpa, m.body_count);
    defer sim.deinit(gpa);
    const scratch: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(scratch);
    const action: []f32 = try gpa.alloc(f32, actionSize(m));
    defer gpa.free(action);
    var rng: Random.DefaultPrng = .init(31);
    const random: Random = rng.random();
    rig.scatter(random, 0.5);
    stateOf(m, &rig.data, &reference);
    const reference_pose: []f32 = try gpa.dupe(f32, rig.data.joint_positions);
    defer gpa.free(reference_pose);

    // On the reference itself: every term zero, the reward exactly the weights' sum.
    const perfect: TrackingError = trackingError(reference, reference, root);
    try expect(perfect.pose_position == 0.0 and perfect.pose_rotation == 0.0);
    try expect(perfect.root_position == 0.0 and perfect.root_rotation == 0.0);
    try expect(@abs(reward(perfect, .{}) - 1.0) < 1.0e-6);

    // Drifting away from it: every step worse, and the reward monotonically lower.
    var previous: f32 = 1.0;
    var previous_error: f32 = 0.0;
    for ([_]f32{ 0.05, 0.1, 0.2, 0.4, 0.8 }) |scale| {
        for (action, 0..) |*a, k| {
            a.* = if (k % 2 == 0) 1.0 else -1.0;
        }
        applyAction(m, reference_pose, action, scale, scratch, rig.data.joint_positions);
        rig.data.stage = .stale;
        rbt.forward(m, &rig.data);
        stateOf(m, &rig.data, &sim);
        const err: TrackingError = trackingError(sim, reference, root);
        const value: f32 = reward(err, .{});
        try expect(err.pose_position > previous_error);
        try expect(value < previous);
        previous = value;
        previous_error = err.pose_position;
    }
    // And far enough off, the episode is over - by error, with the character still upright.
    try expect(terminated(trackingError(sim, reference, root), .{}));
}

test "robot_track: worst_body - one limb far off, which the mean cannot see, ends the episode at the limit" {
    // The worst body's known answer, on synthetic states so every number is exact. Six bodies (0 the world, 1 the
    // root, 2..5 limbs), every rotation the identity; the simulation is the reference with ONE body moved 0.8 m
    // along x. In the root's frame that body is 0.8 m off and the rest exact, so the mean is 0.8 / 5 = 0.16 -
    // comfortably inside the default pose limit (0.35) - while the worst body is 0.8. Height and tilt unchanged.
    const gpa: Allocator = testing_allocator;
    const bodies: usize = 6;
    var reference: State = try .init(gpa, bodies);
    defer reference.deinit(gpa);
    var sim: State = try .init(gpa, bodies);
    defer sim.deinit(gpa);
    for (0..bodies) |b| {
        reference.positions[b] = vec(0.1 * _f32(b), 0.0, 1.0);
        reference.rotations[b] = qidentity();
        reference.velocities[b] = vec(0.0, 0.0, 0.0);
        reference.angular[b] = vec(0.0, 0.0, 0.0);
        sim.positions[b] = reference.positions[b];
        sim.rotations[b] = reference.rotations[b];
        sim.velocities[b] = reference.velocities[b];
        sim.angular[b] = reference.angular[b];
    }
    const displaced: usize = 3;
    const offset: f32 = 0.8;
    sim.positions[displaced] += vec(offset, 0.0, 0.0);

    const root: usize = 1;
    const err: TrackingError = trackingError(sim, reference, root);
    try expect(@abs(err.worst_body - offset) < 1.0e-6);
    try expect(@abs(err.pose_position - offset / _f32(bodies - 1)) < 1.0e-6);
    try expect(err.height == 0.0 and err.up == 0.0);

    // The mean-based rule lets it through; a worst-body limit catches it - exactly at the limit.
    try expect(!terminated(err, .{}));
    try expect(terminated(err, .{ .worst_body = offset - 0.01 }));
    try expect(!terminated(err, .{ .worst_body = offset + 0.01 }));
    // `scaled` carries the new limit with every other one: halving 0.9 gives 0.45, under the 0.8 error.
    const leash: Termination = .{ .worst_body = 0.9 };
    try expect(terminated(err, leash.scaled(0.5)));
}

test "robot_track: unexpected contact - a knee down while the reference stands, and nothing else" {
    // Unexpected contact's known answer, on synthetic states so every number is exact. Five bodies: 0 the world, 1 the
    // root (hips), 2 a thigh, 3 a hand, 4 a foot. Standing, the reference holds the thigh's lowest point (its knee
    // end) at 0.45 m, the hand at 0.75 m, the foot on the floor. Frames and rotations match exactly, so every
    // other term is zero and only the floor heights differ between the cases.
    const gpa: Allocator = testing_allocator;
    const bodies: usize = 5;
    var reference: State = try .init(gpa, bodies);
    defer reference.deinit(gpa);
    var sim: State = try .init(gpa, bodies);
    defer sim.deinit(gpa);
    for (0..bodies) |b| {
        reference.positions[b] = vec(0.0, 0.1 * _f32(b), 1.0);
        reference.rotations[b] = qidentity();
        reference.velocities[b] = vec(0.0, 0.0, 0.0);
        reference.angular[b] = vec(0.0, 0.0, 0.0);
    }
    const standing = [_]f32{ rbt.no_shape_height, 0.80, 0.45, 0.75, 0.0 };
    @memcpy(reference.lowest, &standing);
    sim.copyFrom(reference);
    const root: usize = 1;
    const thigh: usize = 2;
    const foot: usize = 4;

    // Standing like the reference: the foot is down, but so is the reference's - nothing unexpected.
    try expect(trackingError(sim, reference, root).unexpected_contact == 0.0);

    // The character's knee goes down while the reference stands: the reference's knee height is the reading,
    // and the limit catches it - exactly at the limit.
    sim.lowest[thigh] = 0.0;
    const kneeling: TrackingError = trackingError(sim, reference, root);
    try expect(kneeling.unexpected_contact == 0.45);
    try expect(terminated(kneeling, .{ .unexpected_contact = 0.44 }));
    try expect(!terminated(kneeling, .{ .unexpected_contact = 0.46 }));

    // Both kneeling (a get-up's floor phase): the reference's knee is down too - never flagged.
    reference.lowest[thigh] = 0.0;
    try expect(trackingError(sim, reference, root).unexpected_contact == 0.0);
    reference.lowest[thigh] = 0.45;
    sim.lowest[thigh] = 0.45;

    // A swing the character lags: the reference lifts the foot 0.2 m while the character's is still down. Counted
    // when the foot is judged - and nothing once the foot is exempt, as a robot's feet are.
    reference.lowest[foot] = 0.2;
    try expect(trackingError(sim, reference, root).unexpected_contact == 0.2);
    var exempt: [bodies]bool = @splat(false);
    exempt[foot] = true;
    exemptFromContact(&sim, &exempt);
    try expect(trackingError(sim, reference, root).unexpected_contact == 0.0);

    // A reference with no geometry (a world model's prediction has frames, no shapes) accuses nothing.
    sim.lowest[thigh] = 0.0;
    reference.lowest[thigh] = rbt.no_shape_height;
    try expect(trackingError(sim, reference, root).unexpected_contact == 0.0);
}

test "robot_track: head height - SuperTrack's rule, on the head alone" {
    // The head rule's known answers, on synthetic states: the head's height gap is exact and flips the verdict at the
    // limit; any OTHER body's height leaves it at zero; without a head (`trackingError`) there is no head term.
    const gpa: Allocator = testing_allocator;
    const bodies: usize = 5;
    var reference: State = try .init(gpa, bodies);
    defer reference.deinit(gpa);
    var sim: State = try .init(gpa, bodies);
    defer sim.deinit(gpa);
    for (0..bodies) |b| {
        reference.positions[b] = vec(0.0, 0.1 * _f32(b), 1.0);
        reference.rotations[b] = qidentity();
        reference.velocities[b] = vec(0.0, 0.0, 0.0);
        reference.angular[b] = vec(0.0, 0.0, 0.0);
    }
    sim.copyFrom(reference);
    const root: usize = 1;
    const head: usize = 4;
    sim.positions[head][2] = 1.25; // 25 cm up: exact in binary
    const root_up_z: Vec = vec(0, 0, 1);
    const err: TrackingError = trackingErrorWithHead(sim, reference, root, head, root_up_z);
    try expect(err.head_height == 0.25);
    try expect(terminated(err, .{ .head_height = 0.24 }));
    try expect(!terminated(err, .{ .head_height = 0.26 }));
    try expect(trackingError(sim, reference, root).head_height == 0.0);

    sim.positions[head][2] = 1.0;
    sim.positions[2][2] = 0.5; // another body falls; the head does not
    try expect(trackingErrorWithHead(sim, reference, root, head, root_up_z).head_height == 0.0);

    const names = [_][]const u8{ "", "Hips", "Spine", "Neck", "Head" };
    try expect((try headBody("Head", &names)).? == 4);
    try expect((try headBody("", &names)) == null);
    try expectError(error.UnknownHeadBody, headBody("Haed", &names));
}

test "robot_track: contactExemptMask resolves names, refuses a typo, never matches the world's empty name" {
    const gpa: Allocator = testing_allocator;
    const names = [_][]const u8{ "", "Hips", "LeftFoot", "RightFoot" };
    const mask: []bool = try contactExemptMask(gpa, names.len, &.{ "LeftFoot", "RightFoot" }, &names);
    defer gpa.free(mask);
    try expect(!mask[0] and !mask[1] and mask[2] and mask[3]);
    // A name that is not a body is an error, not a silent no-op (the feet would then end every swing).
    try expectError(error.UnknownExemptBody, contactExemptMask(gpa, names.len, &.{"LeftFoott"}, &names));
    // The empty name is the world's (and every anonymous body's): it can never be exempted by accident.
    try expectError(error.UnknownExemptBody, contactExemptMask(gpa, names.len, &.{""}, &names));
    // Nothing to exempt needs no names at all.
    const none: []bool = try contactExemptMask(gpa, names.len, &.{}, &.{});
    defer gpa.free(none);
    try expect(indexOfScalar(bool, none, true) == null);
}

test "robot_track: stateOf's per-body lowest points agree with the whole body's lowest point" {
    // The geometry is ONE function (`rbt.geomLowestPoint`); the per-body split must not change what the
    // whole-model minimum is, on a real posed model.
    const gpa: Allocator = testing_allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    var rng: Random.DefaultPrng = .init(7);
    rig.scatter(rng.random(), 0.5);
    var state: State = try .init(gpa, m.body_count);
    defer state.deinit(gpa);
    stateOf(m, &rig.data, &state);
    var lowest_of_bodies: f32 = rbt.no_shape_height;
    for (state.lowest) |height| {
        lowest_of_bodies = @min(lowest_of_bodies, height);
    }
    try expect(lowest_of_bodies == rbt.lowestPoint(m, &rig.data));
    try expect(state.lowest[0] == rbt.no_shape_height); // the world body is the floor, never "touching" it
}

test "robot_track: Termination.scaled scales EVERY limit and keeps the grace" {
    // The struct is the list: a limit added to `Termination` must be scaled without anyone editing `scaled`.
    const limits: Termination = .{ .height = 0.4, .up = 0.8, .worst_body = 1.0, .grace_steps = 32 };
    const half: Termination = limits.scaled(0.5);
    const info = @typeInfo(Termination).@"struct";
    inline for (info.field_names, info.field_types) |name, field_type| {
        if (field_type == f32) {
            try expect(@field(half, name) == @field(limits, name) * 0.5);
        }
    }
    try expect(half.grace_steps == 32);
}

test "robot_track: reference-state initialisation lands on the clip" {
    const options = @import("build_options");
    const slow: bool = comptime @hasDecl(options, "slow_tests") and options.slow_tests;
    if (!slow) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var clip: dance.Clip = try loadClip(gpa, assets.walk.bytes(), 4.0);
    defer clip.deinit();
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    const velocity: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(velocity);
    for ([_]usize{ 0, 1, 37, 120 }) |frame| {
        resetToFrame(m, &rig.data, &clip, frame);
        const at: usize = @max(frame, 1);
        // The pose is the clip's, number for number...
        for (rig.data.joint_positions, clip.pose(at)) |got, want| {
            try expect(got == want);
        }
        // ...and the velocity is the one the clip has there.
        rbt.differentiatePos(m, velocity, clip.pose(at - 1), clip.pose(at), clip.frame_time);
        for (rig.data.joint_velocities, velocity) |got, want| {
            try expect(@abs(got - want) < 1.0e-6);
        }
    }
}

test "robot_track: the reference through the floor, left alone or lifted clear" {
    // THE FLOOR DECISION. Grounding shifts a clip by the median lowest FOOT point, which is a fair
    // rule for walking and a poor one for a clip that lies down: the walk ends up 2 cm through the
    // floor at its deepest, the get-up 10. A tracker cannot reproduce a pose that is inside the
    // floor - the contacts push back - so either the clip is lifted until nothing penetrates, or
    // the reward absorbs the difference.
    //
    // Measured with the ROOT HELD on the reference and the joints servoed: balance is taken out of
    // the question on purpose, because with a free root the character loses the reference in a
    // third of a second either way and the floor never gets a chance to matter. Held, what is left
    // is exactly the question being asked - can the simulation reproduce this reference at all?
    const options = @import("build_options");
    const slow: bool = comptime @hasDecl(options, "slow_tests") and options.slow_tests;
    if (!slow) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    var reference_data: rbt.Data = try .init(gpa, m);
    defer reference_data.deinit();
    var sim: State = try .init(gpa, m.body_count);
    defer sim.deinit(gpa);
    var want: State = try .init(gpa, m.body_count);
    defer want.deinit(gpa);
    const accel: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(accel);
    const torque: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(torque);
    const scratch: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(scratch);
    const full: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(full);
    const dense: []f32 = try gpa.alloc(f32, m.dof_count * m.dof_count);
    defer gpa.free(dense);

    const Capture = struct { name: []const u8, baked_take: []const u8 };
    const get_up: Capture = .{ .name = "fall_and_get_up", .baked_take = assets.fall_and_get_up.bytes() };
    for ([_]Capture{ .{ .name = "walk", .baked_take = assets.walk.bytes() }, get_up }) |capture| {
        // The decision's premises - left alone the clip is buried, one offset floats it - are the get-up's: it
        // lies on the floor for seconds, so its deepest frames sit far below its typical one. A walk's frames all
        // sit within a centimetre of each other, so one offset lifts it clear without floating it far, and how
        // deep or how far is a fact about the capture, not about lifting.
        const lies_down: bool = eql(u8, capture.name, get_up.name);
        const names = [_][]const u8{ "as retargeted", "lifted clear ", "lifted per frame" };
        for (0..3) |option| {
            var clip: dance.Clip = try loadClip(gpa, capture.baked_take, 12.0);
            defer clip.deinit();
            var lift: f32 = 0.0;
            if (option == 1) {
                lift = liftAboveFloor(m, &clip, &reference_data);
            } else if (option == 2) {
                lift = try liftPerFrame(gpa, m, &clip, &reference_data, 3.0);
            }
            // How the REFERENCE itself sits against the floor, before anything simulates it: how
            // deep its worst frame goes, and how high it floats in the typical one.
            var reference_deepest: f32 = 0.0;
            var floats: []f32 = try gpa.alloc(f32, clip.frame_count);
            defer gpa.free(floats);
            for (0..clip.frame_count) |f| {
                @memcpy(reference_data.joint_positions, clip.pose(f));
                reference_data.stage = .stale;
                rbt.kinematics(m, &reference_data);
                floats[f] = dance.lowestBodyPoint(m, &reference_data);
                reference_deepest = @min(reference_deepest, floats[f]);
            }
            sortSlice(f32, floats, {}, std.sort.asc(f32));
            const typical: f32 = floats[floats.len / 2];
            var mean_error: f32 = 0.0;
            var deepest_sim: f32 = 0.0;
            var starts: f32 = 0.0;
            var start: usize = 30;
            while (start + 121 < clip.frame_count) : (start += 90) {
                resetToFrame(m, &rig.data, &clip, start);
                starts += 1.0;
                var frames: usize = 0;
                var total: f32 = 0.0;
                while (frames < 120 and start + frames + 1 < clip.frame_count) : (frames += 1) {
                    const target: []const f32 = clip.pose(start + frames);
                    rbt.forward(m, &rig.data);
                    rbt.biasForce(m, &rig.data);
                    pdTorques(m, &rig.data, target, .{}, clip.frame_time, accel, scratch, dense, full, torque);
                    @memcpy(rig.data.applied_joint_forces, torque);
                    rbt.step(m, &rig.data);

                    // The root is a puppet: put it exactly where the reference has it, with the
                    // reference's own velocity, so nothing here is about balance.
                    const next: []const f32 = clip.pose(start + frames + 1);
                    @memcpy(rig.data.joint_positions[0..7], next[0..7]);
                    rbt.differentiatePos(m, scratch, target, next, clip.frame_time);
                    @memcpy(rig.data.joint_velocities[0..6], scratch[0..6]);
                    rig.data.stage = .stale;
                    rbt.forward(m, &rig.data);
                    stateOf(m, &rig.data, &sim);
                    deepest_sim = @min(deepest_sim, dance.lowestBodyPoint(m, &rig.data));
                    @memcpy(reference_data.joint_positions, next);
                    reference_data.stage = .stale;
                    rbt.forward(m, &reference_data);
                    stateOf(m, &reference_data, &want);
                    total += trackingError(sim, want, 1).pose_position;
                }
                mean_error += total / _f32(@max(frames, 1));
            }
            report.print("\n  the floor {s}, {s}: reference deepest {d:.3} m, typical frame {d:.3} m; " ++
                "sim reaches {d:.3} m; pose error {d:.4} m (lift {d:.3} m)\n", .{
                capture.name,
                names[option],
                reference_deepest,
                typical,
                deepest_sim,
                mean_error / starts,
                lift,
            });
            // The decision, asserted rather than admired: per-frame lifting is the only option
            // right on BOTH sides - the typical frame on the floor and the deepest one clear of
            // it. Leaving the get-up alone buries it; one offset for the whole of it floats it.
            // On every clip, lifting clear leaves nothing under the floor.
            switch (option) {
                0 => {
                    if (lies_down) {
                        try expect(reference_deepest < -0.02);
                    }
                },
                1 => {
                    try expect(reference_deepest > -0.001);
                    if (lies_down) {
                        try expect(typical > 0.01);
                    }
                },
                else => {
                    try expect(@abs(typical) < 0.01);
                    try expect(reference_deepest > -0.01);
                },
            }
        }
    }
}

test "robot_track: the awkward cases a network will find" {
    // Everything here is something a half-trained network, or a caller in a hurry, will do sooner
    // or later. None of it may produce a NaN, an infinity, or a silently wrong answer.
    const gpa: Allocator = testing_allocator;

    // Two axes that are zero, parallel, tiny or enormous: still a unit rotation, every time.
    const nasty = [_][6]f32{
        .{ 0, 0, 0, 0, 0, 0 },
        .{ 1, 0, 0, 1, 0, 0 }, // parallel
        .{ 1, 0, 0, -1, 0, 0 }, // antiparallel
        .{ 1.0e-9, 0, 0, 0, 1.0e-9, 0 },
        .{ 1.0e9, 0, 0, 0, 1.0e9, 0 },
        .{ 0, 0, 0, 0, 1, 0 }, // only the second axis
        .{ 3, 4, 0, 3, 4, 1.0e-12 }, // very nearly parallel
    };
    for (nasty) |axes| {
        const q: Quat = fromTwoAxis(axes);
        const norm: f32 = @sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        try expect(isFinite(norm));
        try expect(@abs(norm - 1.0) < 1.0e-4);
        // And it is a rotation, not a reflection: the axes it produces are right-handed.
        const back: [6]f32 = twoAxis(q);
        const x: Vec = vec(back[0], back[1], back[2]);
        const y: Vec = vec(back[3], back[4], back[5]);
        try expect(@abs(dot3(x, y)) < 1.0e-4);
        try expect(@abs(length3(cross(x, y)) - 1.0) < 1.0e-4);
    }

    // A window's length is its TRANSITIONS, and it spans one more record than that.
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    var replay: Replay = try .init(gpa, m, 2, 64, actionSize(m));
    defer replay.deinit();
    const pose: []f32 = try gpa.alloc(f32, m.coordinate_count);
    defer gpa.free(pose);
    const velocity: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(velocity);
    const action: []f32 = try gpa.alloc(f32, actionSize(m));
    defer gpa.free(action);
    @memset(pose, 0.0);
    @memset(velocity, 0.0);
    @memset(action, 0.0);
    for (0..40) |k| {
        replay.append(0, pose, velocity, action, @intCast(k), 0, 0);
    }
    var rng: Random.DefaultPrng = .init(2);
    const window: Replay.Window = replay.sampleWindow(rng.random(), 8) orelse return error.NoWindow;
    try expect(window.steps == 8);
    try expect(window.frames() == 9);
    // The last frame of the window is a real record, and its predecessor is the one before it -
    // so the window really does hold eight transitions to train on.
    try expect(replay.frameAt(0, window.first + window.steps) == replay.frameAt(0, window.first) + 8);

    // And the world does not move, whatever a world model predicts for it.
    var state: State = try .init(gpa, m.body_count);
    defer state.deinit(gpa);
    rig.scatter(rng.random(), 0.3);
    stateOf(m, &rig.data, &state);
    const before_position: Vec = state.positions[0];
    const before_rotation: Quat = state.rotations[0];
    const linear: []Vec = try gpa.alloc(Vec, m.body_count);
    defer gpa.free(linear);
    const angular: []Vec = try gpa.alloc(Vec, m.body_count);
    defer gpa.free(angular);
    for (linear, angular) |*a, *b| {
        a.* = vec(50, -50, 50);
        b.* = vec(50, 50, -50);
    }
    integrate(&state, linear, angular, 1.0 / 60.0);
    try expect(length3(state.positions[0] - before_position) == 0.0);
    try expect(state.rotations[0][3] == before_rotation[3]);
}

test "robot_track: a sampled window never crosses a segment" {
    // THE PROPERTY, drawn ten thousand times. The ring is filled with deliberately awkward
    // material - segments of one frame, of two, of a hundred, wrapping the ring several times over
    // - and every window that comes back has to be one unbroken stretch: the same segment
    // throughout, and consecutive frames, which is what a learner assumes when it rolls a model
    // forward through one.
    const gpa: Allocator = testing_allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    var replay: Replay = try .init(gpa, m, 4, 128, actionSize(m));
    defer replay.deinit();
    const pose: []f32 = try gpa.alloc(f32, m.coordinate_count);
    defer gpa.free(pose);
    const velocity: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(velocity);
    const action: []f32 = try gpa.alloc(f32, actionSize(m));
    defer gpa.free(action);
    @memset(pose, 0.0);
    @memset(velocity, 0.0);
    @memset(action, 0.0);

    var rng: Random.DefaultPrng = .init(77);
    const random: Random = rng.random();
    var segment: u32 = 0;
    for (0..replay.envs) |env| {
        var frame: u32 = 0;
        var written: usize = 0;
        while (written < 600) {
            // A segment of some awkward length, its frames consecutive.
            const run: usize = 1 + random.uintLessThan(usize, 100);
            for (0..run) |_| {
                replay.append(env, pose, velocity, action, frame, 0, segment);
                frame += 1;
                written += 1;
            }
            segment += 1;
            frame = if (random.boolean()) 0 else frame + 7; // a reset, or a jump: both discontinuities
        }
    }

    var drawn: usize = 0;
    for (0..10_000) |_| {
        const want: usize = 2 + random.uintLessThan(usize, 31);
        const window: Replay.Window = replay.sampleWindow(random, want) orelse continue;
        drawn += 1;
        const first_segment: u32 = replay.segmentAt(window.env, window.first);
        var previous: u32 = replay.frameAt(window.env, window.first);
        for (1..window.frames()) |k| {
            const index: u64 = window.first + k;
            try expect(replay.segmentAt(window.env, index) == first_segment);
            try expect(replay.frameAt(window.env, index) == previous + 1);
            previous += 1;
            // And every record is still IN the ring - not one the writer has since overwritten.
            try expect(index + replay.capacity > replay.written[window.env]);
        }
    }
    report.print("\n  window sampler: {d} of 10000 draws returned a window, all unbroken\n", .{drawn});
    try expect(drawn > 5000);
}

test "robot_track: a fleet tracks, falls, is shoved, and records all of it" {
    const options = @import("build_options");
    const slow: bool = comptime @hasDecl(options, "slow_tests") and options.slow_tests;
    if (!slow) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var walk: dance.Clip = try loadClip(gpa, assets.walk.bytes(), 10.0);
    defer walk.deinit();
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    var scratch_data: rbt.Data = try .init(gpa, m);
    defer scratch_data.deinit();
    _ = try liftPerFrame(gpa, m, &walk, &scratch_data, 3.0);
    const clips = [_]*const dance.Clip{&walk};

    const fleet: *Fleet = try .init(gpa, m, &clips, .{ .envs = 8, .capacity = 512, .pushes = .{ .every = 45 } });
    defer fleet.deinit();
    const actions: []f32 = try gpa.alloc(f32, 8 * actionSize(m));
    defer gpa.free(actions);
    const observations: []f32 = try gpa.alloc(f32, 8 * observationSize(m));
    defer gpa.free(observations);
    var rng: Random.DefaultPrng = .init(3);
    const random: Random = rng.random();

    // No policy yet - noise in its place, which is what the first collection of any of these
    // methods looks like anyway.
    var reward_sum: f32 = 0.0;
    const steps: usize = 600;
    for (0..steps) |_| {
        fleet.observe(observations);
        for (actions) |*a| {
            a.* = 0.3 * (2.0 * random.float(f32) - 1.0);
        }
        reward_sum += fleet.step(actions);
    }
    const mean_reward: f32 = reward_sum / _f32(steps);

    // Windows drawn out of what it recorded reconstruct into states, and the state a window's
    // action was taken from is the one before the next record - which is the whole contract a world
    // model trains against.
    var reconstructed: usize = 0;
    var worst_gap: f32 = 0.0;
    var sampled: State = try .init(gpa, m.body_count);
    defer sampled.deinit(gpa);
    for (0..200) |_| {
        const window: Replay.Window = fleet.replay.sampleWindow(random, 8) orelse continue;
        reconstructed += 1;
        for (0..window.frames()) |k| {
            @memcpy(scratch_data.joint_positions, fleet.replay.poseAt(window.env, window.first + k));
            @memcpy(scratch_data.joint_velocities, fleet.replay.velocityAt(window.env, window.first + k));
            scratch_data.stage = .stale;
            rbt.forward(m, &scratch_data);
            stateOf(m, &scratch_data, &sampled);
            // Nothing in a window may be nonsense: a humanoid a kilometre away, or a velocity no
            // servo could have produced.
            worst_gap = @max(worst_gap, length3(sampled.positions[1]));
            try expect(worst_gap < 100.0);
        }
    }
    // How often each window length can be drawn at all. The world model wants eight frames and the
    // policy thirty-two - and with noise for a policy the character loses the reference in about a
    // third of a second, so the long ones are scarce until it gets better at its job.
    var drawn: [3]usize = .{ 0, 0, 0 };
    const lengths = [_]usize{ 8, 16, 32 };
    for (lengths, 0..) |window_length, k| {
        for (0..200) |_| {
            if (fleet.replay.sampleWindow(random, window_length) != null) {
                drawn[k] += 1;
            }
        }
    }
    report.print("\n  fleet: {d} steps x 8 envs, mean reward {d:.3}, {d} episodes, {d} segments, " ++
        "{d} of 200 windows drawn; draws of 200 at length 8 / 16 / 32: {d} / {d} / {d}\n", .{
        steps,
        mean_reward,
        fleet.episodes,
        fleet.next_segment,
        reconstructed,
        drawn[0],
        drawn[1],
        drawn[2],
    });
    // Noise alone tracks badly and falls often - but it tracks SOMETHING: the reward is well above
    // what a ragdoll scores, and episodes end by losing the reference rather than by running out.
    try expect(mean_reward > 0.2);
    try expect(fleet.episodes > 8);
    try expect(fleet.next_segment > fleet.episodes);
    try expect(reconstructed > 150);
}

test "robot_track: a record remembers which clip it was tracking" {
    // A ring outlives episodes, and an environment picks a new clip whenever it restarts - so a
    // record's targets must be rebuilt from the clip THAT RECORD was tracking, not from whatever
    // its environment is on now. Two clips of different lengths make the difference visible: a
    // frame index past the short clip's end can only belong to the long one, and rebuilding it
    // against the short one would silently clamp to a different pose entirely.
    const options = @import("build_options");
    const slow: bool = comptime @hasDecl(options, "slow_tests") and options.slow_tests;
    if (!slow) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var short: dance.Clip = try loadClip(gpa, assets.walk.bytes(), 3.0);
    defer short.deinit();
    var long: dance.Clip = try loadClip(gpa, assets.run.bytes(), 12.0);
    defer long.deinit();
    try expect(long.frame_count > short.frame_count + 100);
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    const clips = [_]*const dance.Clip{ &short, &long };
    const fleet: *Fleet = try .init(gpa, m, &clips, .{ .envs = 8, .capacity = 400 });
    defer fleet.deinit();
    const actions: []f32 = try gpa.alloc(f32, 8 * actionSize(m));
    defer gpa.free(actions);
    var rng: Random.DefaultPrng = .init(41);
    const random: Random = rng.random();
    for (0..500) |_| {
        for (actions) |*a| {
            a.* = 0.3 * (2.0 * random.float(f32) - 1.0);
        }
        _ = fleet.step(actions);
    }

    const targets: []f32 = try gpa.alloc(f32, m.coordinate_count);
    defer gpa.free(targets);
    const scratch: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(scratch);
    var seen: [2]usize = .{ 0, 0 };
    var beyond_short: usize = 0;
    for (0..fleet.options.envs) |env| {
        const written: u64 = fleet.replay.written[env];
        const oldest: u64 = written -| _u64(fleet.replay.capacity);
        var index: u64 = oldest;
        while (index < written) : (index += 1) {
            const which: u16 = fleet.replay.clipAt(env, index);
            try expect(which < clips.len);
            seen[which] += 1;
            // Every record's frame is inside the clip it says it came from.
            try expect(fleet.replay.frameAt(env, index) < clips[which].frame_count);
            if (fleet.replay.frameAt(env, index) >= short.frame_count) {
                beyond_short += 1;
                try expect(which == 1);
            }
            // And its targets rebuild without reaching past that clip's end.
            fleet.targetsAt(env, index, scratch, targets);
        }
    }
    report.print("\n  records by clip: {d} short, {d} long; {d} of them past the short clip's end\n", .{
        seen[0],
        seen[1],
        beyond_short,
    });
    // Both clips were used, and enough records sit past the short clip's end that rebuilding them
    // against it could not have gone unnoticed.
    try expect(seen[0] > 100 and seen[1] > 100);
    try expect(beyond_short > 50);
}

test "robot_track: the drift harness, checked with sources that need no training" {
    // THE MEASUREMENT, BEFORE ANYTHING IS MEASURED BY IT. A world model will be judged by how fast
    // its rollout drifts from what the simulator did, so the harness is first shown two sources
    // whose answers are known: the accelerations the simulator actually produced (the floor - only
    // the integrator's own cost remains), and the window's first acceleration held throughout (the
    // baseline a model has to beat). If the floor were not near zero, the harness would be
    // measuring itself.
    const options = @import("build_options");
    const slow: bool = comptime @hasDecl(options, "slow_tests") and options.slow_tests;
    if (!slow) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var walk: dance.Clip = try loadClip(gpa, assets.walk.bytes(), 12.0);
    defer walk.deinit();
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    var scratch_data: rbt.Data = try .init(gpa, m);
    defer scratch_data.deinit();
    _ = try liftPerFrame(gpa, m, &walk, &scratch_data, 3.0);
    const clips = [_]*const dance.Clip{&walk};
    const fleet: *Fleet = try .init(gpa, m, &clips, .{ .envs = 8, .capacity = 512 });
    defer fleet.deinit();

    const actions: []f32 = try gpa.alloc(f32, 8 * actionSize(m));
    defer gpa.free(actions);
    var rng: Random.DefaultPrng = .init(19);
    const random: Random = rng.random();
    for (0..400) |_| {
        for (actions) |*a| {
            a.* = 0.3 * (2.0 * random.float(f32) - 1.0);
        }
        _ = fleet.step(actions);
    }

    // The same windows for both sources: seeded identically, so the curves differ because the
    // sources differ and for no other reason. (Sharing one generator would have drawn a different
    // sample for the second - which is how the first-step agreement below stopped holding.)
    const steps: usize = 8;
    var oracle_rng: Random.DefaultPrng = .init(101);
    var baseline_rng: Random.DefaultPrng = .init(101);
    const oracle: Drift = try measureDrift(gpa, fleet, .oracle, 200, steps, oracle_rng.random());
    defer freeDrift(gpa, oracle);
    const baseline: Drift = try measureDrift(gpa, fleet, .hold_first, 200, steps, baseline_rng.random());
    defer freeDrift(gpa, baseline);
    report.print("\n  drift over {d} windows, mean body position error (m) by step:\n" ++
        "    oracle     ", .{oracle.windows});
    for (oracle.position) |e| {
        report.print("{d:8.5}", .{e});
    }
    report.print("\n    hold first ", .{});
    for (baseline.position) |e| {
        report.print("{d:8.5}", .{e});
    }
    report.print("\n", .{});

    try expect(oracle.windows > 150 and baseline.windows > 150);
    // The two sources must agree on their first step - the baseline's first acceleration IS the
    // oracle's - and if they ever stop agreeing, the harness has grown a seam.
    try expect(@abs(baseline.position[0] - oracle.position[0]) < 1.0e-6);
    // The floor: fed the simulator's own accelerations, eight steps of an explicit integrator cost
    // a millimetre or two, and nothing else.
    try expect(oracle.position[steps - 1] < 0.01);
    // The baseline drifts, and it drifts more the further it goes - a curve, not a number.
    try expect(baseline.position[steps - 1] > 10.0 * oracle.position[steps - 1]);
    for (1..steps) |k| {
        try expect(baseline.position[k] > baseline.position[k - 1]);
    }
}

test "robot_track: skipping a forward pass that is already current changes nothing" {
    // Two fleets from the same seed. One is given the extra `forward` before every step that the
    // fleet used to do itself; the other relies on the stage watermark to skip it. Over a few
    // hundred steps - through restarts, which make the data stale and so must NOT be skipped - the
    // two must agree to the bit. Anything less and the skip was not an optimisation but a change.
    const options = @import("build_options");
    const slow: bool = comptime @hasDecl(options, "slow_tests") and options.slow_tests;
    if (!slow) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var walk: dance.Clip = try loadClip(gpa, assets.walk.bytes(), 6.0);
    defer walk.deinit();
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    var scratch_data: rbt.Data = try .init(gpa, m);
    defer scratch_data.deinit();
    _ = try liftPerFrame(gpa, m, &walk, &scratch_data, 3.0);
    const clips = [_]*const dance.Clip{&walk};
    const pushed_every_40: Fleet.Options = .{ .envs = 4, .capacity = 16, .seed = 12, .pushes = .{ .every = 40 } };
    const careful: *Fleet = try .init(gpa, m, &clips, pushed_every_40);
    defer careful.deinit();
    const quick: *Fleet = try .init(gpa, m, &clips, pushed_every_40);
    defer quick.deinit();
    const actions: []f32 = try gpa.alloc(f32, 4 * actionSize(m));
    defer gpa.free(actions);
    var rng: Random.DefaultPrng = .init(8);
    const random: Random = rng.random();
    for (0..300) |_| {
        for (actions) |*a| {
            a.* = 0.3 * (2.0 * random.float(f32) - 1.0);
        }
        for (careful.data) |*d| {
            rbt.forward(m, d); // the pass the fleet no longer does when it need not
        }
        _ = careful.step(actions);
        _ = quick.step(actions);
    }
    try expect(careful.episodes == quick.episodes and careful.episodes > 0);
    for (careful.data, quick.data) |a, b| {
        for (a.joint_positions, b.joint_positions) |x, y| {
            try expect(x == y);
        }
        for (a.joint_velocities, b.joint_velocities) |x, y| {
            try expect(x == y);
        }
    }
}

test "robot_track: the root assist holds the character up, and nothing at zero" {
    // The sign check. An assist wrench with its sign wrong would push the character DOWN, and
    // training under it would just quietly get worse - so: the servo alone, with the root assisted
    // fully, must stay with the reference far longer than without; and at zero the fleet must be
    // bitwise the fleet it always was (the assist is bypassed, not multiplied by zero).
    const options = @import("build_options");
    const slow: bool = comptime @hasDecl(options, "slow_tests") and options.slow_tests;
    if (!slow) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var walk: dance.Clip = try loadClip(gpa, assets.walk.bytes(), 8.0);
    defer walk.deinit();
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    var scratch_data: rbt.Data = try .init(gpa, m);
    defer scratch_data.deinit();
    _ = try liftPerFrame(gpa, m, &walk, &scratch_data, 3.0);
    const zero: []f32 = try gpa.alloc(f32, 4 * actionSize(m));
    defer gpa.free(zero);
    @memset(zero, 0.0);
    var ended: [2]u64 = undefined;
    for ([_]f32{ 0.0, 1.0 }, 0..) |assist, i| {
        const fleet: *Fleet = try .init(gpa, m, &.{&walk}, .{ .envs = 4, .capacity = 16, .seed = 3 });
        defer fleet.deinit();
        fleet.options.task.gains.assist = assist;
        for (0..300) |_| {
            _ = fleet.step(zero);
        }
        ended[i] = fleet.episodes;
    }
    report.print("\n  root assist: servo alone ended {d} episodes unassisted, {d} with the root held\n", .{
        ended[0],
        ended[1],
    });
    // At least halved. Not more is demanded because episodes also end when the clip runs out, and a
    // character held up well reaches the end sooner - what this guards is the DIRECTION: a wrench
    // with its sign wrong would end more episodes, not fewer. (Measured: 25 unassisted, 10 held.)
    try expect(ended[1] * 2 < ended[0]);
}

test "robot_track: a leash slows only those who part, comes to its end without passing it, and brings back" {
    const leash: Help.Leash = .{ .metres = 0.5, .brake_seconds = 0.1, .most_share = 1 };
    // Near, or on the way back, nobody feels it; nor who goes around the other at its end.
    try expectEqual(0, length3(leash.tooFast(vec(0.1, 0, 0), vec(3, 0, 0))));
    try expectEqual(0, length3(leash.tooFast(vec(0.5, 0, 0), vec(-3, 0, 0))));
    try expectEqual(0, length3(leash.tooFast(vec(0.5, 0, 2), vec(0, 4, 1))));
    // One who runs away at 6 m/s, in steps of a sixtieth, and one who begins past its end.
    const timestep: f32 = 1.0 / 60.0;
    for ([_]f32{ 0, 0.9 }) |begins_at| {
        var way: f32 = begins_at;
        for (0..60) |_| {
            const speed: f32 = 6 - leash.tooFast(vec(way, 0, 0), vec(6, 0, 0))[0];
            const before: f32 = way;
            way += speed * timestep;
            const comes_nearer_to_its_end: bool = @abs(way - leash.metres) <= @abs(before - leash.metres) + 1.0e-6;
            try expect(comes_nearer_to_its_end);
        }
        try expectApproxEqAbs(leash.metres, way, 0.001);
    }
}

test "robot_track: a free play asks for nothing within it, for the rest past it, and goes backwards" {
    const rest: f32 = 0.5;
    try expectEqual(0, length3(Help.past(vec(0.3, -0.3, 0), rest)));
    try expectEqual(0, length3(Help.pastBackward(vec(0.3, -0.3, 0), rest, vec(1, 2, 0))));
    const past: Vec = Help.past(vec(3, -4, 0), rest);
    try expectApproxEqAbs(0, length3(past - vec(2.7, -3.6, 0)), 1.0e-6);
    // Without one all of it counts, from standing still too.
    try expectEqual(0, length3(Help.pastBackward(vec_zero, 0, vec(1, 2, 0)) - vec(1, 2, 0)));
    // Backwards against central differences, near its edge and far from it.
    const past_bar: Vec = vec(0.7, -1.3, 0);
    for ([_]Vec{ vec(0.4, 0.4, 0), vec(-1.2, 0.5, 0), vec(3, -4, 0) }) |way| {
        const bar: Vec = Help.pastBackward(way, rest, past_bar);
        for ([_]Vec{ vec(0.01, 0, 0), vec(0, 0.01, 0) }) |step| {
            const changed: Vec = Help.past(way + step, rest) - Help.past(way - step, rest);
            try expectApproxEqAbs(0.5 * dot3(changed, past_bar), dot3(step, bar), 1.0e-5);
        }
    }
}

test "robot_track: the helping force turns him by a couple, and pulls him by his centre of mass" {
    // Read off the free root's six rows, whose first three are all the force from outside.
    const gpa: Allocator = testing_allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    const d: *rbt.Data = &rig.data;
    // Tipped over, so that his own frame is not the world's.
    const tipped: Quat = quatFromAxisAngle(vec(0.6, 0, 0.8), 1.0);
    d.joint_positions[3..7].* = .{ tipped[0], tipped[1], tipped[2], tipped[3] };
    rbt.forward(m, d);
    const dense: []f32 = try gpa.alloc(f32, m.dof_count * m.dof_count);
    defer gpa.free(dense);
    const forces: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(forces);
    const help: Help = .{ .most_share = 0.25, .lever = 0.2 };
    const weight: f32 = rbt.characterWeight(m);
    const still: [6]f32 = @splat(0);
    var given: Help.Given = .{};
    // Asked only to turn, by more than it may: as hard as it may, and no force.
    @memset(forces, 0);
    const turned: [6]f32 = .{ 0, 0, 0, 0.9, -1.5, 0.6 };
    const pulled_to_turn: f32 = help.give(m, d, &turned, &still, 1, weight, dense, forces, &given);
    try expectEqual(@as(f32, 0), pulled_to_turn);
    try expectApproxEqAbs(0, length3(vec(forces[0], forces[1], forces[2])) / weight, 1.0e-5);
    try expectApproxEqRel(0.25 * 0.2 * weight, length3(vec(forces[3], forces[4], forces[5])), 1.0e-3);
    // Asked only to go: there, as hard as it may, and turning nobody about his centre of mass, which is added up here
    // from his parts.
    @memset(forces, 0);
    const pulled_to_go: f32 = help.give(m, d, &.{ 0.8, 0.4, -0.2, 0, 0, 0 }, &still, 1, weight, dense, forces, &given);
    try expectApproxEqAbs(0.25, pulled_to_go, 1.0e-5);
    const pull: Vec = vec(forces[0], forces[1], forces[2]);
    const way: Vec = normalize3(vec(0.8, 0.4, -0.2));
    try expectApproxEqAbs(0, length3(pull / splat(weight) - way * splat(0.25)), 1.0e-4);
    var mass_sum: f32 = 0;
    var weighed: Vec = vec_zero;
    for (1..m.body_count) |body| {
        mass_sum += m.body_mass[body];
        weighed += d.body_centres_of_mass[body] * splat(m.body_mass[body]);
    }
    const lever: Vec = weighed / splat(mass_sum) - d.body_positions[1];
    try expect(length3(lever) > 0.05);
    const about_hips: Vec = rotate(conjugate(d.body_orientations[1]), cross(lever, pull));
    const met: Vec = vec(forces[3], forces[4], forces[5]);
    try expectApproxEqAbs(0, length3(met - about_hips) / weight, 1.0e-4);
    // The same way without its part upward: as hard as it may again, all of it along the floor.
    var along: Help = help;
    along.lifts_share = 0;
    @memset(forces, 0);
    _ = along.give(m, d, &.{ 0.8, 0.4, -0.2, 0, 0, 0 }, &still, 1, weight, dense, forces, &given);
    const along_floor: Vec = normalize3(vec(0.8, 0.4, 0)) * splat(0.25);
    try expectApproxEqAbs(0, length3(vec(forces[0], forces[1], forces[2]) / splat(weight) - along_floor), 1.0e-4);
    // Its turn is a spring of its own, whatever the pull's: one twice as stiff asks for (w / (1 + w dt))^2 as much, its
    // step taken at its own end.
    var couples: [2]f32 = undefined;
    var stiffnesses: [2]f32 = undefined;
    for ([2]f32{ 2, 4 }, &couples, &stiffnesses) |hertz, *couple, *stiffness| {
        const springs: Help = .{ .most_share = 1, .frequency = 7, .turning_frequency = hertz };
        @memset(forces, 0);
        _ = springs.give(m, d, &.{ 0, 0, 0, 0.01, 0, 0 }, &still, 1, weight, dense, forces, &given);
        couple.* = length3(vec(forces[3], forces[4], forces[5]));
        const turns_a_second: f32 = 2 * pi * hertz;
        const at_its_end: f32 = turns_a_second / (1 + turns_a_second * m.opt.timestep);
        stiffness.* = at_its_end * at_its_end;
    }
    try expectApproxEqRel(stiffnesses[1] / stiffnesses[0], couples[1] / couples[0], 1.0e-3);
}

test "robot_track: the gravity gate - a body lying with the right joint angles no longer scores like one standing" {
    // Known answer, built so every root-frame term is EXACTLY zero: a standing pose, then the same pose turned
    // 90 degrees as a rigid whole about its root and lowered to the floor. The old reward cannot tell them apart
    // beyond its two root terms (~0.80); the gated one must, and the height limit must end the episode.
    const gpa: Allocator = testing_allocator;
    var standing: State = try .init(gpa, 4);
    defer standing.deinit(gpa);
    var lying: State = try .init(gpa, 4);
    defer lying.deinit(gpa);
    const root: usize = 1;
    const offsets = [_]Vec{ vec(0, 0, 0), vec(0, 0, 0), vec(0, 0, 0.5), vec(0.2, 0, -0.5) };
    const turn: Quat = quatFromAxisAngle(vec(1, 0, 0), 0.5 * pi);
    for (0..4) |b| {
        standing.positions[b] = vec(0, 0, 1) + offsets[b];
        standing.rotations[b] = .{ 0, 0, 0, 1 };
        standing.velocities[b] = vec(0, 0, 0);
        standing.angular[b] = vec(0, 0, 0);
        lying.positions[b] = vec(0, 0, 0.2) + rotate(turn, offsets[b]);
        lying.rotations[b] = turn;
        lying.velocities[b] = vec(0, 0, 0);
        lying.angular[b] = vec(0, 0, 0);
    }
    const err: TrackingError = trackingError(lying, standing, root);
    const gate: RewardWeights = .{ .height_scale = 0.1, .up_scale = 0.5 };
    const perfect: f32 = reward(trackingError(standing, standing, root), gate);
    const blind: f32 = reward(err, .{});
    const gated: f32 = reward(err, gate);
    report.print("\n  gravity gate: lying vs standing - pose error {d:.4} m, height {d:.2} m, up {d:.2}; " ++
        "reward {d:.3} ungated, {d:.5} gated (perfect {d:.3})\n", .{
        err.pose_position,
        err.height,
        err.up,
        blind,
        gated,
        perfect,
    });
    try expect(err.pose_position < 1.0e-5 and err.pose_rotation < 1.0e-3);
    try expect(blind > 0.79);
    try expect(gated < 0.01);
    try expect(@abs(perfect - 1.0) < 1.0e-6);
    try expect(terminated(err, .{ .root_position = 100.0, .root_rotation = 100.0, .height = 0.25 }));
    try expect(!terminated(err, .{ .root_position = 100.0, .root_rotation = 100.0 }));
}

test "robot_track: a push changes the whole body's velocity by its speed, in its direction; zero changes nothing" {
    const options = @import("build_options");
    const slow: bool = comptime @hasDecl(options, "slow_tests") and options.slow_tests;
    if (!slow) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var walk: dance.Clip = try loadClip(gpa, assets.walk.bytes(), 4.0);
    defer walk.deinit();
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    const clips = [_]*const dance.Clip{&walk};
    const fleet: *Fleet = try .init(gpa, m, &clips, .{ .envs = 1, .capacity = 16 });
    defer fleet.deinit();
    fleet.startAt(0, 0, 10);
    const before: []f32 = try gpa.dupe(f32, fleet.data[0].joint_velocities);
    defer gpa.free(before);
    const segment_before: u32 = fleet.segment[0];
    // Zero: nothing moves.
    fleet.push(0, 0, 1.0);
    try expectEqualSlices(f32, before, fleet.data[0].joint_velocities);
    // 1.5 m/s a quarter turn round: along y, the whole body - only the root's linear velocity changes.
    fleet.push(0, 1.5, pi / 2.0);
    try expectApproxEqAbs(before[0], fleet.data[0].joint_velocities[0], 1e-6);
    try expectApproxEqAbs(before[1] + 1.5, fleet.data[0].joint_velocities[1], 1e-6);
    try expectEqualSlices(f32, before[2..], fleet.data[0].joint_velocities[2..]);
    // Each push begins a new segment.
    try expect(fleet.segment[0] != segment_before);
}

test "robot_track: the roots of the frames rewritten are read again, and no other's" {
    const gpa: Allocator = testing_allocator;
    var walk: dance.Clip = try loadClip(gpa, assets.walk.bytes(), 1.0);
    defer walk.deinit();
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const fleet: *Fleet = try .init(gpa, rig.model(), &.{&walk}, .{ .envs = 1, .capacity = 16 });
    defer fleet.deinit();
    const before: []rbt.Pose = try gpa.dupe(rbt.Pose, fleet.clip_roots);
    defer gpa.free(before);
    // The whole walk is a metre further on, and ten frames of it are read again.
    for (0..walk.frame_count) |frame| {
        walk.targets[frame * walk.nq] += 1;
    }
    const first: usize = 20;
    const end: usize = 30;
    fleet.refreshClipRootsBetween(0, first, end);
    for (fleet.clip_roots, before, 0..) |root, was, frame| {
        const is_read_again: bool = frame >= first and frame < end;
        const further: f32 = if (is_read_again) 1 else 0;
        try expectApproxEqAbs(further, root.pos[0] - was.pos[0], 1.0e-4);
    }
}

test "robot_track: the recovery probe - a nudge kept more often than a hard push; every loss accounted for" {
    // The probe on the servo with no policy (every action zero: PD toward the reference), on a walk: a push of 0 m/s
    // and one of 1.5 m/s, each in four directions. Harder pushes cannot keep the reference more often - the probe's
    // one sanity check, on each speed's directions pooled - and the table prints under `-Dtest-report`. Every pushed
    // start is kept or lost, and without returns nothing returns. Then the same probe with returns followed for two
    // seconds: every loss returned, not returned or unresolved - and none twice.
    const options = @import("build_options");
    const slow: bool = comptime @hasDecl(options, "slow_tests") and options.slow_tests;
    if (!slow) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var walk: dance.Clip = try loadClip(gpa, assets.walk.bytes(), 10.0);
    defer walk.deinit();
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    var scratch_data: rbt.Data = try .init(gpa, m);
    defer scratch_data.deinit();
    _ = try liftPerFrame(gpa, m, &walk, &scratch_data, 3.0);
    const starts: []usize = try evenStarts(gpa, &walk, 60);
    defer gpa.free(starts);
    const probe: RecoveryProbe = .{ .speeds = &.{ 0.0, 1.5 } };
    var bands: [2 * PushDirection.count]RecoveryBand = undefined;
    try probeRecovery(gpa, m, &walk, .{ .envs = 1, .capacity = 16 }, starts, null, probe, &bands);
    for (bands) |band| {
        report.print("  recovery probe, the servo alone: {d:.1} m/s {t} - {d} pushes, kept {d:.2}, " ++
            "recovered {d:.2}, in {d:.2} s\n", .{
            band.speed,
            band.direction,
            band.pushes,
            band.keptShare(),
            band.recoveryRate(),
            band.meanRecoverySeconds(),
        });
    }
    const nudged: RecoveryBand = .pooled(RecoveryProbe.speedBands(&bands, 0));
    const pushed: RecoveryBand = .pooled(RecoveryProbe.speedBands(&bands, 1));
    try expect(nudged.pushes > 0);
    try expect(nudged.keptShare() >= pushed.keptShare());
    for (bands) |band| {
        try expectEqual(band.pushes, band.kept + band.lost);
        try expectEqual(@as(usize, 0), band.returned + band.not_returned);
    }
    const probe_with_returns: RecoveryProbe = .{ .speeds = &.{ 0.0, 1.5 }, .return_seconds = 2 };
    var return_bands: [2 * PushDirection.count]RecoveryBand = undefined;
    try probeRecovery(gpa, m, &walk, .{ .envs = 1, .capacity = 16 }, starts, null, probe_with_returns, &return_bands);
    for (return_bands) |band| {
        report.print("  return probe, the servo alone: {d:.1} m/s {t} - {d} pushes, lost {d}, " ++
            "returned {d}, not {d}\n", .{
            band.speed,
            band.direction,
            band.pushes,
            band.lost,
            band.returned,
            band.not_returned,
        });
        try expectEqual(band.pushes, band.kept + band.lost);
        try expect(band.returned + band.not_returned <= band.lost);
    }
}

test "robot_track: a fleet that restarts nothing lives on after its losses, and a hand lifts a character" {
    // The servo alone loses the walk within a second. A fleet told not to restart its episodes
    // (`Options.restarts_episodes` off) ends none in 700 decisions - past the ten-second clip's end - while its losses
    // are still judged; its reference holds the clip's last frame with a goal after it. Beside it, a fleet that
    // restarts ends many. A third character, pulled by a hand at his root toward a point two metres above where he
    // started (`pulls`), stands higher after a second than his twin left alone.
    const options = @import("build_options");
    const slow: bool = comptime @hasDecl(options, "slow_tests") and options.slow_tests;
    if (!slow) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var walk: dance.Clip = try loadClip(gpa, assets.walk.bytes(), 10.0);
    defer walk.deinit();
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    const clips = [_]*const dance.Clip{&walk};
    const lives_on: *Fleet = try .init(gpa, m, &clips, .{ .envs = 1, .capacity = 16, .restarts_episodes = false });
    defer lives_on.deinit();
    const restarting: *Fleet = try .init(gpa, m, &clips, .{ .envs = 1, .capacity = 16 });
    defer restarting.deinit();
    const actions: []f32 = try gpa.alloc(f32, actionSize(m));
    defer gpa.free(actions);
    @memset(actions, 0.0);
    var losses_judged: usize = 0;
    for (0..700) |_| {
        _ = lives_on.step(actions);
        _ = restarting.step(actions);
        try expect(!lives_on.dones[0]);
        losses_judged += @intFromBool(lives_on.failures[0]);
    }
    try expectEqual(@as(usize, 0), lives_on.episodes);
    try expect(losses_judged > 0);
    try expectEqual(walk.frame_count - 2, @as(usize, lives_on.frame[0]));
    try expect(restarting.episodes > 3);
    // The hand: two characters from the same start, one pulled at his root.
    const pulled: *Fleet = try .init(gpa, m, &clips, .{ .envs = 1, .capacity = 16, .restarts_episodes = false });
    defer pulled.deinit();
    const alone: *Fleet = try .init(gpa, m, &clips, .{ .envs = 1, .capacity = 16, .restarts_episodes = false });
    defer alone.deinit();
    const root_body: u32 = 1;
    const start_root: Vec = pulled.data[0].body_positions[root_body];
    pulled.pulls[0] = .{
        .body = root_body,
        .point_local = vec(0, 0, 0),
        .target = start_root + vec(0, 0, 2),
        .mass = m.body_subtree_mass[root_body],
    };
    for (0..60) |_| {
        _ = pulled.step(actions);
        _ = alone.step(actions);
    }
    const pulled_height: f32 = pulled.data[0].body_positions[root_body][2];
    const alone_height: f32 = alone.data[0].body_positions[root_body][2];
    try expect(pulled_height > alone_height + 0.5);
}

test "robot_track: rows after a loss are flagged, policy windows never start on one; no aftermath changes nothing" {
    // The servo alone (every action zero) loses the walk within a second, so losses are certain. A fleet whose first
    // half lives on 30 steps after a loss (`aftermath_share` 0.5): only that half records rows after a loss, and a
    // window drawn to start before a loss never starts on one. A fleet with no aftermath: no row is flagged, and
    // the two ways of drawing - anywhere, before a loss - give the very same windows from the same seed: today's
    // trainer, row for row.
    const options = @import("build_options");
    const slow: bool = comptime @hasDecl(options, "slow_tests") and options.slow_tests;
    if (!slow) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var walk: dance.Clip = try loadClip(gpa, assets.walk.bytes(), 10.0);
    defer walk.deinit();
    var rig: Rig = undefined;
    try rig.init(gpa, 1.0 / 60.0);
    defer rig.deinit();
    const m: *rbt.Model = rig.model();
    const clips = [_]*const dance.Clip{&walk};
    const env_count: usize = 4;
    const living_on: Fleet.Options = .{
        .envs = env_count,
        .capacity = 256,
        .aftermath_steps = 30,
        .aftermath_share = 0.5,
    };
    const resetting: Fleet.Options = .{ .envs = env_count, .capacity = 256 };
    const with_aftermath: *Fleet = try .init(gpa, m, &clips, living_on);
    defer with_aftermath.deinit();
    const without_aftermath: *Fleet = try .init(gpa, m, &clips, resetting);
    defer without_aftermath.deinit();
    const actions: []f32 = try gpa.alloc(f32, env_count * actionSize(m));
    defer gpa.free(actions);
    @memset(actions, 0.0);
    for (0..240) |_| {
        _ = with_aftermath.step(actions);
        _ = without_aftermath.step(actions);
    }
    // With an aftermath: rows after a loss in the living-on half only.
    for (0..env_count) |env| {
        var flagged: usize = 0;
        const written: u64 = with_aftermath.replay.written[env];
        for (0..written) |index| {
            flagged += @intFromBool(with_aftermath.replay.afterLossAt(env, index));
        }
        const lives_on: bool = with_aftermath.keepsAftermath(env);
        try expect(lives_on == (env < 2));
        if (lives_on) {
            try expect(flagged > 0);
        } else {
            try expectEqual(@as(usize, 0), flagged);
        }
    }
    var draws: Random.DefaultPrng = .init(5);
    for (0..200) |_| {
        const window: Replay.Window = with_aftermath.replay.sampleWindowStarting(draws.random(), 8, .before_loss) orelse
            continue;
        try expect(!with_aftermath.replay.afterLossAt(window.env, window.first));
    }
    // Without one: nothing flagged, and both ways of drawing draw the same windows.
    for (0..env_count) |env| {
        for (0..without_aftermath.replay.written[env]) |index| {
            try expect(!without_aftermath.replay.afterLossAt(env, index));
        }
    }
    var anywhere_draws: Random.DefaultPrng = .init(9);
    var before_loss_draws: Random.DefaultPrng = .init(9);
    for (0..100) |_| {
        const anywhere: ?Replay.Window =
            without_aftermath.replay.sampleWindowStarting(anywhere_draws.random(), 8, .anywhere);
        const before_loss: ?Replay.Window =
            without_aftermath.replay.sampleWindowStarting(before_loss_draws.random(), 8, .before_loss);
        try expectEqual(anywhere, before_loss);
    }
}

/// A reference of six bodies in a varied pose - each its own position, rotation and velocities - for SuperMimic's
/// terms to be measured against; body 0 is the world, body 1 the root.
fn superMimicTestReference(gpa: Allocator) !State {
    const bodies: usize = 6;
    var reference: State = try .init(gpa, bodies);
    for (0..bodies) |body| {
        const index: f32 = _f32(body);
        reference.positions[body] = vec(0.1 * index, -0.05 * index, 1.0 - 0.1 * index);
        reference.rotations[body] = quatFromAxisAngle(normalize3(vec(1, index, 2)), 0.3 * index);
        reference.velocities[body] = vec(0.2 * index, 0.1, -0.1 * index);
        reference.angular[body] = vec(0.0, 0.3 * index, 0.1);
    }
    return reference;
}

/// A check of a measured number against its value by hand, within `tolerance`, named for the failure's line.
fn holdsNear(
    checks: *report.Checks,
    name: []const u8,
    found: f32,
    expected: f32,
    tolerance: f32,
) void {
    checks.holds(@abs(found - expected) <= tolerance, "{s}: {d}, {d} expected\n", .{ name, found, expected });
}

/// A check of a count against its value by hand, named for the failure's line.
fn holdsCount(
    checks: *report.Checks,
    name: []const u8,
    found: u32,
    expected: u32,
) void {
    checks.holds(found == expected, "{s}: {d}, {d} expected\n", .{ name, found, expected });
}

test "tracking quality by hand: re-anchored errors, the feet's contacts, slip and depth, and the means' units" {
    // The test reference's six bodies, bodies 4 and 5 the feet: foot 4 on the floor (5 mm), foot 5 in the air.
    //   step 1  the character is the reference lifted 5 cm and still: every body 5 cm off (re-anchoring keeps the
    //           height),
    //           the root 5 cm off; foot 4 now in the air - one foot of two agrees - and nothing touches, so
    //           nothing slips; the reference's foot 4 slips at |(0.8, 0.1)| = 0.806 m/s.
    //   step 2  the character is the reference, but foot 5 sinks 4 mm into the floor: both its feet touch, one
    //           agrees; both slip, at 0.806 and |(1.0, 0.1)| = 1.005 m/s; the depth 4 mm over two feet.
    const gpa: Allocator = testing_allocator;
    var reference: State = try superMimicTestReference(gpa);
    defer reference.deinit(gpa);
    reference.lowest[4] = 0.005;
    reference.lowest[5] = 0.3;
    var lifted: State = try superMimicTestReference(gpa);
    defer lifted.deinit(gpa);
    for (lifted.positions, lifted.lowest, reference.lowest) |*position, *lowest, reference_lowest| {
        position.* += vec(0, 0, 0.05);
        lowest.* = reference_lowest + 0.05;
    }
    // Lifted and still: the reference's slip is its own velocity's, never the character's.
    @memset(lifted.velocities, @splat(0));
    var sinking: State = try superMimicTestReference(gpa);
    defer sinking.deinit(gpa);
    @memcpy(sinking.lowest, reference.lowest);
    sinking.lowest[5] = -0.004;
    const feet = [6]bool{ false, false, false, false, true, true };
    const root: usize = 1;
    const rule: QualityRule = .{};
    const first: QualityStep = measureQuality(lifted, reference, root, &feet, rule);
    const second: QualityStep = measureQuality(sinking, reference, root, &feet, rule);
    const tolerance: f32 = 1e-5;
    var checks: report.Checks = .{};
    holdsNear(&checks, "first.body_position_error", first.body_position_error, @as(f32, 0.0025), tolerance);
    holdsNear(&checks, "first.body_rotation_error", first.body_rotation_error, @as(f32, 0), tolerance);
    holdsNear(&checks, "first.root_distance", first.root_distance, @as(f32, 0.05), tolerance);
    holdsCount(&checks, "first.feet", first.feet, 2);
    holdsCount(&checks, "first.contacts_agreeing", first.contacts_agreeing, 1);
    holdsCount(&checks, "first.contacts", first.contacts, 0);
    holdsCount(&checks, "first.reference_contacts", first.reference_contacts, 1);
    const foot_4_speed: f32 = @sqrt(0.8 * 0.8 + 0.1 * 0.1);
    const foot_5_speed: f32 = @sqrt(1.0 * 1.0 + 0.1 * 0.1);
    holdsNear(&checks, "first.reference_slip_speed_sum", first.reference_slip_speed_sum, foot_4_speed, tolerance);
    holdsNear(&checks, "first.penetration", first.penetration, @as(f32, 0), tolerance);
    holdsCount(&checks, "second.contacts", second.contacts, 2);
    holdsCount(&checks, "second.contacts_agreeing", second.contacts_agreeing, 1);
    holdsNear(&checks, "second.slip_speed_sum", second.slip_speed_sum, foot_4_speed + foot_5_speed, tolerance);
    holdsNear(&checks, "second.penetration", second.penetration, @as(f32, 0.002), tolerance);
    // The means, in BlinkMimic's units.
    var sums: QualitySums = .{};
    sums.add(first);
    sums.add(second);
    holdsNear(&checks, "sums.bodyPositionCm()", sums.bodyPositionCm(), @as(f32, 100 * @sqrt(0.0025 / 2.0)), 1e-3);
    holdsNear(&checks, "sums.rootDistanceCm()", sums.rootDistanceCm(), @as(f32, 2.5), 1e-3);
    holdsNear(
        &checks,
        "sums.footSlipCmPerSecond()",
        sums.footSlipCmPerSecond(),
        100 * (foot_4_speed + foot_5_speed) / 2,
        1e-2,
    );
    holdsNear(
        &checks,
        "sums.referenceFootSlipCmPerSecond()",
        sums.referenceFootSlipCmPerSecond(),
        100 * foot_4_speed,
        1e-2,
    );
    holdsNear(&checks, "sums.contactAgreement()", sums.contactAgreement(), @as(f32, 0.5), 1e-6);
    holdsNear(&checks, "sums.penetrationMm()", sums.penetrationMm(), @as(f32, 1.0), 1e-3);
    try checks.finish();
}

test "SuperMimic's tracking: the reference itself earns every term, 5 in all" {
    const gpa: Allocator = testing_allocator;
    var reference: State = try superMimicTestReference(gpa);
    defer reference.deinit(gpa);
    const scales: SuperMimicScales = .{};
    const root: usize = 1;
    const terms: SuperMimicTracking = superMimicTracking(reference, reference, root, scales);
    try expect(@abs(terms.total - scales.maxStepTracking()) < 1.0e-5);
    try expect(@abs(scales.maxStepTracking() - 5.0) < 1.0e-6);
}

test "SuperMimic's tracking: drift and heading forgiven in the pose, not at the root" {
    // The character is the reference turned half a radian about the vertical through its root and moved across the
    // floor: the re-anchored pose matches exactly, while the root's own position and rotation do not.
    const gpa: Allocator = testing_allocator;
    var reference: State = try superMimicTestReference(gpa);
    defer reference.deinit(gpa);
    var sim: State = try .init(gpa, reference.positions.len);
    defer sim.deinit(gpa);
    const root: usize = 1;
    const heading_turn: f32 = 0.5;
    const drift: Vec = vec(0.3, -0.2, 0.0);
    const turn: Quat = quatFromAxisAngle(vec(0, 0, 1), heading_turn);
    const reference_root: Vec = reference.positions[root];
    for (0..reference.positions.len) |body| {
        sim.positions[body] = reference_root + drift + rotate(turn, reference.positions[body] - reference_root);
        sim.rotations[body] = qmul(turn, reference.rotations[body]);
        sim.velocities[body] = reference.velocities[body];
        sim.angular[body] = reference.angular[body];
    }
    const scales: SuperMimicScales = .{};
    const terms: SuperMimicTracking = superMimicTracking(sim, reference, root, scales);
    try expect(@abs(terms.body_position - 1.0) < 1.0e-5);
    try expect(@abs(terms.body_rotation - 1.0) < 1.0e-5);
    const drift_squared: f32 = dot3(drift, drift);
    const expected_root_position: f32 = @exp(-drift_squared / (scales.root_position * scales.root_position));
    const heading_turn_squared: f32 = heading_turn * heading_turn;
    const root_rotation_scale_squared: f32 = scales.root_rotation * scales.root_rotation;
    const expected_root_rotation: f32 = @exp(-heading_turn_squared / root_rotation_scale_squared);
    try expect(@abs(terms.root_position - expected_root_position) < 1.0e-5);
    try expect(@abs(terms.root_rotation - expected_root_rotation) < 1.0e-4);
}

test "SuperMimic's tracking: a velocity error costs what its scale says" {
    const gpa: Allocator = testing_allocator;
    var reference: State = try superMimicTestReference(gpa);
    defer reference.deinit(gpa);
    var sim: State = try .init(gpa, reference.positions.len);
    defer sim.deinit(gpa);
    const velocity_error: Vec = vec(0.5, 0.0, 0.0);
    for (0..reference.positions.len) |body| {
        sim.positions[body] = reference.positions[body];
        sim.rotations[body] = reference.rotations[body];
        sim.velocities[body] = reference.velocities[body] + velocity_error;
        sim.angular[body] = reference.angular[body];
    }
    const scales: SuperMimicScales = .{};
    const root: usize = 1;
    const terms: SuperMimicTracking = superMimicTracking(sim, reference, root, scales);
    const expected: f32 = @exp(-dot3(velocity_error, velocity_error) / (scales.body_velocity * scales.body_velocity));
    try expect(@abs(terms.body_velocity - expected) < 1.0e-6);
    try expect(@abs(terms.body_position - 1.0) < 1.0e-6);
}

test "SuperMimic's action rate: the squared change of the action" {
    const action = [_]f32{ 1.0, 2.0, -0.5 };
    const previous_action = [_]f32{ 0.0, 0.0, -0.5 };
    try expect(@abs(superMimicActionRate(&action, &previous_action) - 5.0) < 1.0e-6);
    try expect(superMimicActionRate(&action, &action) == 0.0);
}

test "SuperMimic's joint limits: only past the soft range - a hinge and a slide; a ball by its box" {
    // A hinge limited to [-1, 1] (soft range [-0.9, 0.9]) and a slide to [0, 2] (soft [0.1, 1.9]), each by its one
    // coordinate; a ball by its rotation box.
    const soft_limit_share: f32 = 0.9;
    const hinge_range: [2]f32 = .{ -1.0, 1.0 };
    const slide_range: [2]f32 = .{ 0.0, 2.0 };
    try expect(rbt.jointLimitExcess(.ofSingle(0.5), .hinge, hinge_range, soft_limit_share) == 0.0);
    try expect(rbt.jointLimitExcess(.ofSingle(1.0), .slide, slide_range, soft_limit_share) == 0.0);
    // The hinge 0.1 past its soft high, the slide 0.05 below its soft low.
    try expect(@abs(rbt.jointLimitExcess(.ofSingle(1.0), .hinge, hinge_range, soft_limit_share) - 0.1) < 1.0e-6);
    try expect(@abs(rbt.jointLimitExcess(.ofSingle(0.05), .slide, slide_range, soft_limit_share) - 0.05) < 1.0e-6);
    // A ball's box [-0.2, 1.4] about x (a knee's bend), [-0.3, 0.3] about y and z: bent 1.0 inside it; bent backward
    // to -0.5, 0.3 below its low - and the rotation vector round-trips.
    const box: rbt.RotationBox = .{ .low = vec(-0.2, -0.3, -0.3), .high = vec(1.4, 0.3, 0.3) };
    try expect(rbt.ballBoxExcess(rbt.rotationOfVector(vec(1.0, 0.0, 0.0)), box) < 1.0e-6);
    const backward: f32 = rbt.ballBoxExcess(rbt.rotationOfVector(vec(-0.5, 0.0, 0.0)), box);
    try expect(@abs(backward - 0.3) < 1.0e-5);
    const round_trip: Vec = rbt.rotationVectorOf(rbt.rotationOfVector(vec(0.7, -0.2, 0.1)));
    try expect(@abs(round_trip[0] - 0.7) < 1.0e-5 and @abs(round_trip[1] + 0.2) < 1.0e-5);
}

test "the half-way speed: between the bands where the share come back falls through a half, or past either end" {
    // Bands of 32 pushes at 1 to 5 m/s, each come back from kept + returned times: 31, 26, 20, 12 and 3 - shares of
    // 0.97, 0.81, 0.62, 0.38 and 0.09. A half lies between 3 and 4 m/s: 3 + (0.625 - 0.5) / (0.625 - 0.375) = 3.5.
    const kept = [5]usize{ 30, 20, 10, 4, 0 };
    const returned = [5]usize{ 1, 6, 10, 8, 3 };
    var bands: [5]RecoveryBand = undefined;
    for (&bands, kept, returned, 1..) |*band, band_kept, band_returned, speed| {
        band.* = .{ .speed = _f32(speed), .pushes = 32, .kept = band_kept, .returned = band_returned };
    }
    try expectEqual(@as(usize, 20), bands[2].cameBack());
    try expectEqual(HalfWaySpeed{ .at = 3.5 }, HalfWaySpeed.of(&bands));
    // Fewer than half come back from the slowest band: below it. Half or more from the fastest: past it.
    try expectEqual(HalfWaySpeed{ .below = 4 }, HalfWaySpeed.of(bands[3..]));
    try expectEqual(HalfWaySpeed{ .above = 3 }, HalfWaySpeed.of(bands[0..3]));
    // Pooled, two clips' bands are one band of their summed pushes: 20 of 32 and 12 of 32 come back - 32 of 64.
    var pooled: RecoveryBand = .{ .speed = 3 };
    pooled.pool(bands[2]);
    pooled.pool(bands[3]);
    try expectEqual(@as(usize, 64), pooled.pushes);
    try expectEqual(@as(f32, 32.0 / 64.0), pooled.cameBackShare());
}

test "the recovery probe's durations: the same seconds at either clock" {
    // At 60 decisions a second the probe counts what it always counted; at 30, half - the same seconds.
    const probe: RecoveryProbe = .{ .return_seconds = 2.0 };
    const at_sixty: ProbeSteps = probe.stepsAt(1.0 / 60.0);
    const expected_at_sixty: ProbeSteps = .{
        .settle = 60,
        .watch = 180,
        .average = 15,
        .return_limit = 120,
        .return_hold = 8,
    };
    try expectEqual(expected_at_sixty, at_sixty);
    // A quarter of a second is seven and a half decisions at 30 a second. 1/60 has no exact binary form, so the
    // quotient in f32 falls just short of the half, 7.4999995, and rounds to 7 - the same on every machine, as
    // division is correctly rounded.
    const at_thirty: ProbeSteps = probe.stepsAt(secondsPerDecision(1.0 / 60.0, 2));
    const expected_at_thirty: ProbeSteps = .{
        .settle = 30,
        .watch = 90,
        .average = 7,
        .return_limit = 60,
        .return_hold = 4,
    };
    try expectEqual(expected_at_thirty, at_thirty);
}

test "the returns' probe's variants: the twin, the fallen, each distance's four directions, the blended" {
    const probe: ReturnProbe = .{};
    try expectEqual(@as(usize, 15), probe.variantCount(true));
    try expectEqual(@as(usize, 14), probe.variantCount(false));
    const twin: ReturnVariant = .{ .kind = .on_reference };
    const fallen: ReturnVariant = .{ .kind = .fallen };
    const metre_ahead: ReturnVariant = .{ .kind = .drifted, .drift_metres = 1, .direction = .ahead };
    const metre_right: ReturnVariant = .{ .kind = .drifted, .drift_metres = 1, .direction = .right };
    const three_metres_right: ReturnVariant = .{ .kind = .drifted, .drift_metres = 3, .direction = .right };
    const blended: ReturnVariant = .{ .kind = .blended };
    try expectEqual(twin, probe.variantAt(true, 0));
    try expectEqual(fallen, probe.variantAt(true, 1));
    try expectEqual(metre_ahead, probe.variantAt(true, 2));
    try expectEqual(metre_right, probe.variantAt(true, 5));
    try expectEqual(three_metres_right, probe.variantAt(true, 13));
    try expectEqual(blended, probe.variantAt(true, 14));
    // Without lying frames, no fallen variant: the drifted ones begin at 1.
    try expectEqual(metre_ahead, probe.variantAt(false, 1));
    try expectEqual(blended, probe.variantAt(false, 13));
    // At 30 decisions a second: six seconds followed, a blended start's second of settle and three after its blend.
    const steps: ReturnSteps = probe.stepsAt(secondsPerDecision(1.0 / 60.0, 2));
    const expected_steps: ReturnSteps = .{ .follow = 180, .blend_settle = 30, .blend_follow = 90 };
    try expectEqual(expected_steps, steps);
    try expectEqual(@as(u32, 180), steps.total());
    try expectEqual(@as(u32, 30), steps.beginOf(.blended));
    try expectEqual(@as(u32, 90), steps.lengthOf(.blended));
    try expectEqual(@as(u32, 0), steps.beginOf(.drifted));
    try expectEqual(@as(u32, 180), steps.lengthOf(.fallen));
}

test "the returns' measures: on the reference back at the hold, held 2 m away never in place, a walk back timed" {
    // At 30 decisions a second, the half second's hold is 15 decisions.
    const probe: ReturnProbe = .{};
    const rule: ReturnRule = probe.ruleAt(secondsPerDecision(1.0 / 60.0, 2));
    try expectEqual(@as(u32, 15), rule.hold_steps);
    // ON ITS REFERENCE from the first decision, standing still: every measure back at exactly the hold.
    const standing: ReturnReading = .{ .head_height = 1.6, .reference_head_height = 1.6 };
    var on_reference: ReturnFollow = .{ .line = .{} };
    for (0..30) |_| {
        on_reference.note(standing, rule);
    }
    const on_line: ReturnLine = on_reference.line;
    try expect(on_line.stayed_up);
    try expectEqual(@as(u32, 30), on_line.followed_steps);
    try expectEqual(@as(u32, 15), on_line.got_up_steps);
    try expectEqual(@as(u32, 15), on_line.pose_back_steps);
    try expectEqual(@as(u32, 15), on_line.place_back_steps);
    try expectEqual(@as(u32, 15), on_line.back_steps);
    // HELD STILL 2 m FROM ITS REFERENCE, beside a twin that drifts a metre: up and in its pose at the hold, never in
    // its place - 2 m is past half a metre beyond the twin's metre - so never back; its path nothing.
    var away: ReturnReading = standing;
    away.root_distance = 2.0;
    away.twin_drift = 1.0;
    away.root_floor = vec(2, 0, 0);
    var held_away: ReturnFollow = .{ .line = .{} };
    for (0..180) |_| {
        held_away.note(away, rule);
    }
    const away_line: ReturnLine = held_away.line;
    try expectEqual(@as(u32, 15), away_line.got_up_steps);
    try expectEqual(@as(u32, 15), away_line.pose_back_steps);
    try expect(!away_line.placeBack());
    try expect(!away_line.isBack());
    try expectEqual(@as(f32, 0), away_line.path_metres);
    // WALKING BACK from 2 m along a line, an eighth of a metre a decision, stopping a quarter metre short: within
    // half a metre from the 12th decision (2 - 12/8), back when that has held 15 - at the 26th. The path runs from the
    // first decision's point to where it stopped, straight: 1.875 - 0.25 = 1.625 m both.
    var walking: ReturnFollow = .{ .line = .{} };
    for (1..61) |decision| {
        const walked: f32 = 0.125 * _f32(decision);
        const distance: f32 = @max(2.0 - walked, 0.25);
        var reading: ReturnReading = standing;
        reading.root_distance = distance;
        reading.root_floor = vec(distance, 0, 0);
        walking.note(reading, rule);
    }
    const walk_line: ReturnLine = walking.line;
    try expectEqual(@as(u32, 26), walk_line.place_back_steps);
    try expectEqual(@as(u32, 26), walk_line.back_steps);
    try expectEqual(@as(f32, 1.625), walk_line.path_metres);
    try expectEqual(@as(f32, 1.625), walk_line.straight_metres);
    // A FALL BREAKS A HOLD: up for 10 decisions, down at the 11th - SuperMimic's fall with it - then up again: got up
    // when 15 more have held, at the 26th, and not stayed up.
    var stumbling: ReturnFollow = .{ .line = .{} };
    for (1..41) |decision| {
        var reading: ReturnReading = standing;
        if (decision == 11) {
            reading.head_height = 0.4;
            reading.fallen = true;
        }
        stumbling.note(reading, rule);
    }
    try expectEqual(@as(u32, 26), stumbling.line.got_up_steps);
    try expectEqual(@as(u32, 15), stumbling.line.pose_back_steps);
    try expectEqual(@as(u32, 26), stumbling.line.back_steps);
    try expect(!stumbling.line.stayed_up);
}

test "the bodies' jerk: a character moving as its reference scores an excess jerk of 1, twice its yank 2" {
    // Three bodies each accelerating steadily faster - velocity c k^2 along x at decision k - so the second difference
    // of three velocities is 2 c, and the jerk 2 c over the decision's seconds squared, at every decision.
    const decision_seconds: f32 = secondsPerDecision(1.0 / 60.0, 2);
    const yanks = [3]f32{ 0.001, 0.002, 0.003 };
    var velocities: [12][3]Vec = undefined;
    var doubled: [12][3]Vec = undefined;
    for (&velocities, &doubled, 0..) |*now, *now_doubled, decision| {
        const squared: f32 = _f32(decision * decision);
        for (now, now_doubled, yanks) |*velocity, *velocity_doubled, yank| {
            velocity.* = vec(yank * squared, 0, 0);
            velocity_doubled.* = vec(2 * yank * squared, 0, 0);
        }
    }
    const one_decision: f32 = bodiesJerk(&velocities[0], &velocities[1], &velocities[2], decision_seconds);
    const expected_jerk: f32 = 2 * (0.001 + 0.002 + 0.003) / (decision_seconds * decision_seconds);
    try expectApproxEqRel(expected_jerk, one_decision, 1e-3);
    const probe: ReturnProbe = .{};
    const rule: ReturnRule = probe.ruleAt(decision_seconds);
    var as_reference: ReturnFollow = .{ .line = .{} };
    var yanking: ReturnFollow = .{ .line = .{} };
    for (2..12) |decision| {
        const reference_jerk: f32 =
            bodiesJerk(&velocities[decision - 2], &velocities[decision - 1], &velocities[decision], decision_seconds);
        const doubled_jerk: f32 =
            bodiesJerk(&doubled[decision - 2], &doubled[decision - 1], &doubled[decision], decision_seconds);
        const read_as_reference: ReturnReading = .{
            .has_jerk = true,
            .jerk = reference_jerk,
            .reference_jerk = reference_jerk,
        };
        const read_yanking: ReturnReading = .{
            .has_jerk = true,
            .jerk = doubled_jerk,
            .reference_jerk = reference_jerk,
        };
        as_reference.note(read_as_reference, rule);
        yanking.note(read_yanking, rule);
    }
    try expectEqual(@as(u32, 10), as_reference.line.jerk_steps);
    try expectEqual(@as(f32, 1), as_reference.line.excessJerk());
    try expectApproxEqRel(@as(f32, 2), yanking.line.excessJerk(), 1e-4);
    // No reference jerk to compare: 0.
    const still: ReturnLine = .{};
    try expectEqual(@as(f32, 0), still.excessJerk());
}

test "robot_track: a body's lie - its front to the sky, level, or to the floor - read from its root's rotation" {
    // Geno's facing at rest, -y in the world. Turned a quarter about x one way, the front points down (y to -z: face
    // down), the other way up (face up); rolled a quarter about the facing itself, the body lies on a side, its front
    // still level. Near the line: tipped 55 degrees up from level the front is face up (sin 55 = 0.82 > 0.5), tipped
    // 25 degrees it is a side (sin 25 = 0.42).
    const facing: Vec = vec(0, -1, 0);
    const quarter: f32 = 0.5 * pi;
    const about_x: Vec = vec(1, 0, 0);
    try expectEqual(Lie.face_down, lieOf(quatFromNormAxisAngle(about_x, quarter), facing));
    try expectEqual(Lie.face_up, lieOf(quatFromNormAxisAngle(about_x, -quarter), facing));
    try expectEqual(Lie.on_a_side, lieOf(quatFromNormAxisAngle(vec(0, 1, 0), quarter), facing));
    const degrees: f32 = pi / 180.0;
    try expectEqual(Lie.face_up, lieOf(quatFromNormAxisAngle(about_x, -55.0 * degrees), facing));
    try expectEqual(Lie.on_a_side, lieOf(quatFromNormAxisAngle(about_x, -25.0 * degrees), facing));
    try expectEqualStrings("on a side", Lie.on_a_side.text());
}

test "robot_track: a body tipped over, any way it falls, keeps the heading it stood with (v10's 4.5)" {
    // THE HEADING BY CONSTRUCTION, the tilt last: a body stands, turned about the vertical, then is tipped about a
    // level axis by up to 175 degrees - its heading is the one it stood with, and nothing of the code's says so. Two
    // roots: one whose frame is the world's at rest and faces x; and Geno's hips, their own y up, facing -y at rest.
    // Upright, the flattened heading (`rootHeadingRad`) is the same one. On its back, tipped backward past a quarter
    // turn, the flattened one points half a turn away. Upside down there is no heading, and still a number.
    const quarter: f32 = 0.5 * pi;
    const degrees: f32 = pi / 180.0;
    const skyward: Vec = vec(0, 0, 1);
    const RootAtRest = struct { rotation: Quat, faces: Vec, faces_rad: f32 };
    const roots = [_]RootAtRest{
        .{ .rotation = .{ 0, 0, 0, 1 }, .faces = vec(1, 0, 0), .faces_rad = 0 },
        .{
            .rotation = quatFromNormAxisAngle(vec(1, 0, 0), quarter),
            .faces = vec(0, -1, 0),
            .faces_rad = -quarter,
        },
    };
    for (roots) |root| {
        const facing: Vec = rbt.rootAxisAtRest(root.rotation, root.faces);
        const up: Vec = rbt.rootUpAxis(root.rotation);
        for ([_]f32{ -2.9, -1.2, 0, 0.7, 2.4 }) |yaw_rad| {
            const standing: Quat = qmul(quatFromNormAxisAngle(skyward, yaw_rad), root.rotation);
            const stood_rad: f32 = root.faces_rad + yaw_rad;
            const standing_apart: f32 = wrapAngleRad(rootHeadingRad(standing, facing) - stood_rad);
            try expectApproxEqAbs(@as(f32, 0), standing_apart, 1.0e-5);
            for ([_]f32{ 0, 45, 90, 135, 175 }) |tilt_degrees| {
                for (0..8) |way| {
                    const axis_rad: f32 = quarter * 0.5 * _f32(way);
                    const level_axis: Vec = vec(@cos(axis_rad), @sin(axis_rad), 0);
                    const tipped: Quat = qmul(quatFromNormAxisAngle(level_axis, tilt_degrees * degrees), standing);
                    const apart_rad: f32 = wrapAngleRad(untiltedHeadingRad(tipped, facing, up) - stood_rad);
                    try expectApproxEqAbs(@as(f32, 0), apart_rad, 1.0e-3);
                }
            }
            // Tipped backward: about the axis that lifts its front, a quarter turn to its right.
            const right: Vec = vec(@sin(stood_rad), -@cos(stood_rad), 0);
            const on_its_back: Quat = qmul(quatFromNormAxisAngle(right, 135 * degrees), standing);
            try expect(rotate(on_its_back, facing)[2] > 0.5);
            const flattened_apart: f32 = @abs(wrapAngleRad(rootHeadingRad(on_its_back, facing) - stood_rad));
            try expectApproxEqAbs(pi, flattened_apart, 1.0e-4);
            const upside_down: Quat = qmul(quatFromNormAxisAngle(right, pi), standing);
            try expect(isFinite(untiltedHeadingRad(upside_down, facing, up)));
        }
    }
}
