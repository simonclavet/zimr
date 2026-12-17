//! robot_dynaflow - DynaFlow+ ON GENO (src/notes/dynaflow_plan.md): one policy that tracks and generates, trained
//! through the simulator's own gradient. What a policy's chunk aims at, how far the simulated character landed from
//! it, and that distance's gradient: pure functions of the fleet's values, called by the learner, the judge and the
//! lab (the plan's 5.11). The file grows stage by stage. It holds now:
//!
//!     THE CHUNK's SPACE (5.1, DF1)    X_1, the reference's goal over a chunk's H decisions, block by block
//!                                     (`targetBlock`), and X1-hat, the same numbers made from the simulated
//!                                     character after each decision (`rolledBlock`)
//!     THE SQUARED TERM (5.5, DF1)     l = || x-hat - x ||^2_W / |X| of one block (`squaredTerm`), and its gradient
//!                                     back to the character's bodies (`rolledBlockBackward`) and joints
//!                                     (`squaredTermOfState`)
//!     THE CONDITION (5.2, DF6)        where six of the reference's bodies will be, seen from the character's heading
//!                                     (`conditionInto`), and which of them a window gives (`MaskDraw`)
//!     THE CHUNK POLICY's ROW (5.3)    what the policy reads at a chunk's first decision (`ChunkLayout`,
//!                                     `chunkRowInto`): X_t between the noise and X_1 (`targetChunk`, `flowPointInto`),
//!                                     a flow time a decision and the step size (`flowTimesInto`), the condition, the
//!                                     state and the action before - and what a window draws for each character: its
//!                                     flow time, its mask and each chunk's noise (`WindowDraw`)
//!     THE CHUNK's TERMS (5.5, DF4)    T = beta - l at each decision's end, measured by the fleet's own step in the
//!                                     place of SuperMimic's tracking (`ChunkTerms`), so N4a's window walks back
//!                                     DynaFlow+'s objective unchanged
//!     THE POSE ERRORS (5.9, DF7)      MPJPE and G-MPJPE, MPKPE and G-MPKPE, in mm (`PoseErrors`): the paper's
//!                                     measures, beside BlinkMimic's quality
//!
//! A CHUNK, BLOCK BY BLOCK. The policy chooses H decisions at once, at the chunk's first. Block j of X_1 is the goal
//! the policy reads today for the decision j decisions on - the reference's features where its clock will be, and
//! its root seen from a viewer. Block j of X1-hat is the same numbers read off the simulated character after the
//! chunk's decision j:
//!
//!     decision    1            2            ..   H
//!     X_1         g(ref, 1)    g(ref, 2)         g(ref, H)    the reference 1..H decisions on (`Fleet.clockAhead`)
//!     X1-hat      g(sim, 1)    g(sim, 2)         g(sim, H)    the character after each of the chunk's decisions
//!     viewer      the character's root at the chunk's first decision: the same for every block of both
//!
//! A block is [ features (387 on Geno) | the root target's 9 slots ] (`blockWidth`). The features are each in their
//! own root's frame and normalised by the policy's normaliser, exactly as the resident makes the policy's goal
//! (`robot_track_resident.supertrackFeaturesInto`): X_1's first block, seen from the character's own root, IS today's
//! goal, to the bit (robot_dynaflow_tests.zig). The root slots hold a root seen from the viewer (`poseSeenFrom`), so
//! X1-hat's and X_1's differ by how far the body's path has left the reference's within the chunk - which the
//! features, each in its own root's frame, cannot show.
//!
//! THE VIEWER OWES THE TERM NOTHING. Seen from one viewer, two poses' positions differ by R_v^-1 (p - p') and their
//! axes by R_v^-1 (a - a'). A shift of the viewer moves neither difference, and a turn of it turns both alike, so
//! their squared length - the root slots' share of l, with one weight on the three position numbers and one on the
//! six axes' (`SpaceWeights`) - is the same from every viewer. The term's gradient therefore reaches only the state
//! after the block's decision: the slot N4a's tracking reward fills (`Fleet.trackingGradient`), which is what lets
//! DF4 put T_k = beta - l_k where SuperMimic's total is today.
//!
//! BELOW THE RESIDENT. The learner (robot_track_resident.zig) calls this file, so this file does not import it: the
//! resident's `FeatureRule` and `FeatureScratch` arrive as their fields (`BlockRule`, `BlockScratch`), and the tests
//! that hold this file against the resident's live in robot_dynaflow_tests.zig.

const std = @import("std");
const zm = @import("zm");
const zn = @import("zn");
const rbt = @import("robot");
const track = @import("robot_track.zig");
const dance = @import("robot_dance.zig");
const latent = @import("robot_latent.zig");

const Allocator = std.mem.Allocator;
const eql = std.mem.eql;
const assertf = zm.assertf;
const poseSeenFrom = zm.poseSeenFrom;
const vec = zm.vec;
const vec_zero = zm.vec_zero;
const conjugate = zm.conjugate;
const rotate = zm.rotate;
const quatFromAxisAngle = zm.quatFromAxisAngle;
const Vec = zm.Vec;
const Quat = zm.Quat;
const dot3 = zm.dot3;
const float64 = zm.float64;
const flowPathPoint = zn.flowPathPoint;
const flowTimeFeatures = zn.flowTimeFeatures;

/// HOW A BLOCK's NUMBERS ARE MADE - the resident's `FeatureRule`, field for field: the policy's normaliser, whether
/// the block's last slots hold the root target (zeros when they do not), and the physics steps a decision holds its
/// action for - a block j decisions on is the reference j times that many steps on.
pub const BlockRule = struct {
    normalizer: latent.Normalizer,
    root_target: bool,
    decision_steps: u32,
};

/// WHAT A BLOCK IS MADE IN - the resident's `FeatureScratch`, field for field: the character's state, the scratch the
/// reference is evaluated in (so the fleet's own is never written), and one block's raw features (`track.localSize`
/// numbers). Borrowed; the caller's.
pub const BlockScratch = struct {
    simulated: *track.State,
    reference: *track.ReferenceScratch,
    raw_features: []f32,
};

/// HOW WIDE A BLOCK IS for `feature_count` features: the features, then the root target's slots - the width of the
/// policy's goal (`robot_track_resident.supertrackGoalWidth`).
pub fn blockWidth(feature_count: usize) usize {
    return feature_count + rbt.root_target_size;
}

/// THE POSE OF BODY `body` in `state`: the root a block's slots see, or see from.
pub fn bodyPose(state: track.State, body: usize) rbt.Pose {
    const pose: rbt.Pose = .{ .pos = state.positions[body], .rot = state.rotations[body] };
    return pose;
}

/// THE SPACE's WEIGHTS W (5.1): one for each kind of number in a block - the bodies' offsets from the root, their
/// axes, velocities, angular velocities and heights, the world's up, the root target's position and its axes. All ones
/// to start; the root target's are raised if the characters drift (measured, not guessed). One weight across each
/// kind's numbers is what keeps the viewer out of the term (this file's header).
pub const SpaceWeights = struct {
    offsets: f32 = 1,
    axes: f32 = 1,
    velocities: f32 = 1,
    angular_velocities: f32 = 1,
    heights: f32 = 1,
    up: f32 = 1,
    root_position: f32 = 1,
    root_axes: f32 = 1,

    /// Each number's weight in a block of `body_count` bodies' features (`rbt.LocalLayout`), into `out`
    /// (`blockWidth` numbers).
    pub fn perNumber(weights: SpaceWeights, body_count: u32, out: []f32) void {
        const feature_count: usize = track.localSize(body_count);
        assertf(out.len == blockWidth(feature_count), @src(), "SpaceWeights.perNumber: {d} weights for {d}", .{
            out.len,
            blockWidth(feature_count),
        });
        const layout: rbt.LocalLayout = .of(body_count);
        for (out[0..feature_count], 0..) |*weight, feature| {
            weight.* = switch (layout.kindOf(@intCast(feature))) {
                .position => weights.offsets,
                .rotation_axis => weights.axes,
                .velocity => weights.velocities,
                .angular_velocity => weights.angular_velocities,
                .height => weights.heights,
                .up => weights.up,
            };
        }
        const root_slots: []f32 = out[feature_count..];
        @memset(root_slots[0..3], weights.root_position);
        @memset(root_slots[3..], weights.root_axes);
    }
};

/// X_1's BLOCK `decisions_ahead` DECISIONS ON, for character `character` of `fleet`: the reference's features where
/// its clock will be after that many of the character's decisions (`Fleet.clockAhead`, `decisions_ahead` x
/// `rule.decision_steps` physics steps), normalised, then its root seen from `viewer` - into `out_block`
/// (`blockWidth`). Made as `supertrackFeaturesInto` makes the goal, call for call: one decision on and seen from the
/// character's own root, it is the goal.
pub fn targetBlock(
    fleet: *const track.Fleet,
    character: usize,
    rule: BlockRule,
    scratch: BlockScratch,
    viewer: rbt.Pose,
    decisions_ahead: u32,
    out_block: []f32,
) void {
    const feature_count: usize = scratch.raw_features.len;
    assertf(out_block.len == blockWidth(feature_count), @src(), "targetBlock: a block of {d} for {d} features", .{
        out_block.len,
        feature_count,
    });
    const clip: *const dance.Clip = fleet.clips[fleet.clip_of[character]];
    const clock: rbt.ReferenceClock = fleet.clockAhead(character, decisions_ahead * rule.decision_steps);
    fleet.referenceFeaturesOfClock(clip, clock, scratch.raw_features, scratch.reference);
    rule.normalizer.toNormal(scratch.raw_features, out_block[0..feature_count]);
    const root_slots: *[rbt.root_target_size]f32 = out_block[feature_count..][0..rbt.root_target_size];
    if (!rule.root_target) {
        @memset(root_slots, 0);
        return;
    }
    fleet.referenceOfClock(clip, clock, scratch.reference);
    root_slots.* = poseSeenFrom(viewer, bodyPose(scratch.reference.state, fleet.root));
}

/// THE STATE AS THE POLICY READS IT, of a character's data `data` - a fleet's character or a look-ahead's copy
/// (`track.CharacterApart`), forward-current: its bodies in its root's frame (`track.local`), normalised - into
/// `out_features` (`scratch.raw_features.len` numbers), the state left in `scratch.simulated`.
pub fn dataFeaturesInto(
    fleet: *const track.Fleet,
    data: *const rbt.Data,
    rule: BlockRule,
    scratch: BlockScratch,
    out_features: []f32,
) void {
    track.stateOf(fleet.m, data, scratch.simulated);
    track.local(scratch.simulated.*, fleet.root, scratch.raw_features);
    rule.normalizer.toNormal(scratch.raw_features, out_features);
}

/// THE STATE AS THE POLICY READS IT: character `character` of `fleet` (`dataFeaturesInto`).
/// `supertrackFeaturesInto`'s state, call for call: X1-hat's blocks (`rolledBlock`) and the chunk policy's row
/// (`chunkRowInto`) read the character through it.
pub fn stateFeaturesInto(
    fleet: *const track.Fleet,
    character: usize,
    rule: BlockRule,
    scratch: BlockScratch,
    out_features: []f32,
) void {
    dataFeaturesInto(fleet, &fleet.data[character], rule, scratch, out_features);
}

/// X1-hat's BLOCK OF A CHARACTER's DATA `data` - a fleet's character or a look-ahead's copy, forward-current: its
/// features, normalised, then its root seen from `viewer` - into `out_block` (`blockWidth`). The features are the
/// state the policy reads (`dataFeaturesInto`); the same numbers as X_1's block, made from the simulated character.
pub fn rolledBlockOfData(
    fleet: *const track.Fleet,
    data: *const rbt.Data,
    rule: BlockRule,
    scratch: BlockScratch,
    viewer: rbt.Pose,
    out_block: []f32,
) void {
    const feature_count: usize = scratch.raw_features.len;
    assertf(out_block.len == blockWidth(feature_count), @src(), "rolledBlock: a block of {d} for {d} features", .{
        out_block.len,
        feature_count,
    });
    dataFeaturesInto(fleet, data, rule, scratch, out_block[0..feature_count]);
    const root_slots: *[rbt.root_target_size]f32 = out_block[feature_count..][0..rbt.root_target_size];
    if (!rule.root_target) {
        @memset(root_slots, 0);
        return;
    }
    root_slots.* = poseSeenFrom(viewer, bodyPose(scratch.simulated.*, fleet.root));
}

/// X1-hat's BLOCK: character `character` of `fleet` as it stands (`rolledBlockOfData`).
pub fn rolledBlock(
    fleet: *const track.Fleet,
    character: usize,
    rule: BlockRule,
    scratch: BlockScratch,
    viewer: rbt.Pose,
    out_block: []f32,
) void {
    rolledBlockOfData(fleet, &fleet.data[character], rule, scratch, viewer, out_block);
}

/// THE SQUARED TERM OF ONE BLOCK (5.5): l = the sum over the block's numbers of w (x-hat - x)^2, over their count |X|
/// - a mean, so a block's term does not grow with the body count - and its gradient in x-hat, 2 w (x-hat - x) / |X|,
/// into `out_rolled_gradient`. `number_weights` are `SpaceWeights.perNumber`'s; the sum is kept in f64.
pub fn squaredTerm(
    number_weights: []const f32,
    rolled: []const f32,
    target: []const f32,
    out_rolled_gradient: []f32,
) f32 {
    const width: usize = number_weights.len;
    const sizes_match: bool = rolled.len == width and target.len == width and out_rolled_gradient.len == width;
    assertf(sizes_match, @src(), "squaredTerm: {d} weights, {d} rolled, {d} target, {d} gradient", .{
        width,
        rolled.len,
        target.len,
        out_rolled_gradient.len,
    });
    const count: f32 = @floatFromInt(width);
    var total: f64 = 0;
    for (number_weights, rolled, target, out_rolled_gradient) |weight, rolled_number, target_number, *slope| {
        const difference: f32 = rolled_number - target_number;
        total += @as(f64, weight * difference * difference);
        slope.* = 2.0 * weight * difference / count;
    }
    const term: f32 = @floatCast(total / @as(f64, count));
    return term;
}

/// THE TERM's GRADIENT TAKEN BACK TO THE CHARACTER (`rolledBlock`, backward): given the gradient in each number of
/// x-hat's block (`block_gradient`, as `squaredTerm` writes it), that in character `character`'s bodies, added to
/// `sink` (`rbt.requireTrackingGradientSink`), from where `rbt.bodyStatesBackward` takes it to the joints:
///
///     the features     each number's gradient over its spread (the normaliser's (x - mean) / spread), then the
///                      features' own backward (`track.localBackward`)
///     the root slots   the character's root seen from `viewer` (`poseSeenFrom`): the root owes them what a body owes
///                      its features (`rbt.localBodyBackward`, the viewer in the root's place). The viewer's own share
///                      is dropped: X_1's root slots are seen from the same viewer, and the two shares cancel (this
///                      file's header)
///
/// The character must be forward-current, as acting leaves it; `scratch.raw_features` is overwritten with the
/// features' raw gradient.
pub fn rolledBlockBackward(
    comptime Sink: type,
    fleet: *const track.Fleet,
    character: usize,
    rule: BlockRule,
    scratch: BlockScratch,
    viewer: rbt.Pose,
    block_gradient: []const f32,
    sink: Sink,
) void {
    comptime rbt.requireTrackingGradientSink(Sink);
    const feature_count: usize = scratch.raw_features.len;
    assertf(block_gradient.len == blockWidth(feature_count), @src(), "rolledBlockBackward: {d} for {d} features", .{
        block_gradient.len,
        feature_count,
    });
    track.stateOf(fleet.m, &fleet.data[character], scratch.simulated);
    const features_gradient: []const f32 = block_gradient[0..feature_count];
    for (scratch.raw_features, features_gradient, rule.normalizer.spread) |*raw_entry, normalised, feature_spread| {
        raw_entry.* = normalised / feature_spread;
    }
    track.localBackward(Sink, scratch.simulated.*, fleet.root, scratch.raw_features, sink);
    if (!rule.root_target) {
        return;
    }
    const root: usize = fleet.root;
    const root_gradient: []const f32 = block_gradient[feature_count..][0..rbt.root_target_size];
    const seen_gradient: rbt.LocalBody = .{
        .position = vec(root_gradient[0], root_gradient[1], root_gradient[2]),
        .rotation = root_gradient[3..9].*,
        .velocity = vec_zero,
        .angular = vec_zero,
        .height = 0,
    };
    const seen: rbt.Pose = bodyPose(scratch.simulated.*, root);
    const root_owes: rbt.LocalBodyGradient = rbt.localBodyBackward(
        conjugate(viewer.rot),
        viewer.pos,
        seen.pos,
        seen.rot,
        vec_zero,
        vec_zero,
        seen_gradient,
    );
    sink.addPosition(root, root_owes.position);
    sink.addRotation(root, root_owes.rotation);
}

/// WHAT `squaredTermOfState` WORKS IN: a block's scratch, the tracking's adjoint scratch
/// (`track.TrackingAdjointScratch`: the bodies' cotangents and the tree's sweeps), and x-hat's block and its gradient
/// (`blockWidth` numbers each). Borrowed; the caller's.
pub const TermScratch = struct {
    block: BlockScratch,
    adjoint: *track.TrackingAdjointScratch,
    rolled: []f32,
    rolled_gradient: []f32,
};

/// THE SQUARED TERM AT CHARACTER `character`'s STATE, AND ITS GRADIENT IN ITS JOINTS - what the learner asks at the
/// end of each of a chunk's decisions, in the slot of N4a's tracking reward (`Fleet.trackingGradient`): x-hat's block
/// made (`rolledBlock`), its term against `target` (`squaredTerm`), the gradient back to the bodies
/// (`rolledBlockBackward`) and through the tree (`rbt.bodyStatesBackward`, B5) into `out_positions`, along their
/// tangents, and `out_velocities` - nv each, overwritten. Returns l. The character must be forward-current.
pub fn squaredTermOfState(
    fleet: *const track.Fleet,
    character: usize,
    rule: BlockRule,
    scratch: TermScratch,
    viewer: rbt.Pose,
    number_weights: []const f32,
    target: []const f32,
    out_positions: []f32,
    out_velocities: []f32,
) f32 {
    rolledBlock(fleet, character, rule, scratch.block, viewer, scratch.rolled);
    const term: f32 = squaredTerm(number_weights, scratch.rolled, target, scratch.rolled_gradient);
    const bodies: rbt.BodyStateCotangents = scratch.adjoint.bodies;
    bodies.clear();
    rolledBlockBackward(
        rbt.BodyStateCotangents,
        fleet,
        character,
        rule,
        scratch.block,
        viewer,
        scratch.rolled_gradient,
        bodies,
    );
    const d: *const rbt.Data = &fleet.data[character];
    rbt.bodyStatesBackward(fleet.m, d, bodies, &scratch.adjoint.tree, out_positions, out_velocities);
    return term;
}

// =============================================================================
// THE CONDITION (5.2, 4.10, DF6): where six of the reference's bodies will be, seen from the character
// =============================================================================

/// THE CONDITION's SITES (4.10): the six bodies a user can hold in the lab - the hips, the head, both hands and both
/// feet - by Geno's names; the paper's keypoints, the pelvis, the head and the four extremities.
pub const site_names = [_][]const u8{ "Hips", "Head", "LeftHand", "RightHand", "LeftFoot", "RightFoot" };

/// How many sites the condition reads.
pub const site_count: usize = site_names.len;

/// The numbers one time ahead gives (`conditionInto`): each site's position and velocity, then the mask's bits - 42.
pub const numbers_per_time: usize = 6 * site_count + site_count;

/// WHICH SITES A CONDITION GIVES: true where a site is given; a dropped site's numbers are zero and its bit 0.
pub const SiteMask = [site_count]bool;

/// Every site given: the tracking mode's condition and the critic's (5.7).
pub const every_site: SiteMask = @splat(true);

/// THE SITES' BODIES in a model, site by site (`site_names`).
pub const ConditionSites = struct {
    bodies: [site_count]u32,

    /// The sites among a model's body names by tree index (`robot_mjcf.Imported.names`), or null if one is missing -
    /// a model that is not Geno's.
    pub fn find(body_names: []const []const u8) ?ConditionSites {
        var sites: ConditionSites = undefined;
        for (site_names, &sites.bodies) |wanted, *site_body| {
            const found: ?usize = for (body_names, 0..) |name, body| {
                if (eql(u8, name, wanted)) {
                    break body;
                }
            } else null;
            site_body.* = @intCast(found orelse return null);
        }
        return sites;
    }
};

/// THE CONDITION's WIDTH for `times_ahead` (F5: a list of times, [4] now): `numbers_per_time` for each.
pub fn conditionWidth(times_ahead: []const u32) usize {
    return times_ahead.len * numbers_per_time;
}

/// THE HEADING FRAME of a root (5.2): at the root, turned only about the world's up, as far as the root faces
/// (`track.rootHeadingRad`, with the fleet's `root_facing`) - the root's frame with its lean and roll taken away, so a
/// site's place in it says where to reach whatever the body's tilt.
pub fn headingFrame(root: rbt.Pose, root_facing: Vec) rbt.Pose {
    const heading_rad: f32 = track.rootHeadingRad(root.rot, root_facing);
    const frame: rbt.Pose = .{ .pos = root.pos, .rot = quatFromAxisAngle(vec(0, 0, 1), heading_rad) };
    return frame;
}

/// THE CONDITION (5.2), into `out` (`conditionWidth`): for each time ahead in `times_ahead`, in decisions, the
/// reference there (`Fleet.clockAhead`, `rule.decision_steps` physics steps a decision, evaluated in
/// `scratch.reference`), and each site's body's position less the character's root's and its velocity, both turned
/// into the character's heading frame (`headingFrame`) - six numbers a site, zero where the time's mask in `masks`
/// drops it - then the mask's bits, 1 for a given site:
///
///     a time ahead    [ site 1: position, velocity | .. | site 6 | the six bits ]     42 numbers
///
/// In tracking the condition is the reference's by forward kinematics, as the paper's; the lab gives the user's
/// handles in its place. The character must be forward-current.
pub fn conditionInto(
    fleet: *const track.Fleet,
    character: usize,
    rule: BlockRule,
    sites: ConditionSites,
    scratch: BlockScratch,
    times_ahead: []const u32,
    masks: []const SiteMask,
    out: []f32,
) void {
    const sizes_match: bool = masks.len == times_ahead.len and out.len == conditionWidth(times_ahead);
    assertf(sizes_match, @src(), "conditionInto: {d} times, {d} masks, {d} numbers (want {d})", .{
        times_ahead.len,
        masks.len,
        out.len,
        conditionWidth(times_ahead),
    });
    track.stateOf(fleet.m, &fleet.data[character], scratch.simulated);
    const frame: rbt.Pose = headingFrame(bodyPose(scratch.simulated.*, fleet.root), fleet.root_facing);
    const into_frame: Quat = conjugate(frame.rot);
    const clip: *const dance.Clip = fleet.clips[fleet.clip_of[character]];
    for (times_ahead, masks, 0..) |decisions_ahead, mask, time_index| {
        const numbers: []f32 = out[time_index * numbers_per_time ..][0..numbers_per_time];
        const clock: rbt.ReferenceClock = fleet.clockAhead(character, decisions_ahead * rule.decision_steps);
        fleet.referenceOfClock(clip, clock, scratch.reference);
        const reference: track.State = scratch.reference.state;
        for (sites.bodies, mask, 0..) |body, is_given, site| {
            const site_numbers: []f32 = numbers[6 * site ..][0..6];
            if (!is_given) {
                @memset(site_numbers, 0);
                continue;
            }
            const position: Vec = rotate(into_frame, reference.positions[body] - frame.pos);
            const velocity: Vec = rotate(into_frame, reference.velocities[body]);
            inline for (0..3) |axis| {
                site_numbers[axis] = position[axis];
                site_numbers[3 + axis] = velocity[axis];
            }
        }
        const bits: []f32 = numbers[6 * site_count ..][0..site_count];
        for (bits, mask) |*bit, is_given| {
            bit.* = if (is_given) 1 else 0;
        }
    }
}

/// HOW A WINDOW's MASK IS DRAWN (4.10): each site given with probability `keep`, the six independently - except that
/// a share `none_given` of the draws gives none at all, classifier-free guidance's unconditional share (the six
/// independent alone would give none 1/64 of the time). Counter-based (`zn.Rng`): the same (rng, index) draws the
/// same mask on the host and, later, on the device - one stream for the empty draw, one for each site's.
pub const MaskDraw = struct {
    keep: f32 = 0.5,
    none_given: f32 = 0.1,

    /// The mask at `index` of `rng`'s draws.
    pub fn draw(rule: MaskDraw, rng: zn.Rng, index: u32) SiteMask {
        var mask: SiteMask = @splat(false);
        const gives_none: bool = rng.split(0).unitFloat(f32, index) < rule.none_given;
        if (gives_none) {
            return mask;
        }
        for (&mask, 0..) |*is_given, site| {
            const site_stream: u32 = @intCast(1 + site);
            is_given.* = rng.split(site_stream).unitFloat(f32, index) < rule.keep;
        }
        return mask;
    }
};

// =============================================================================
// THE CHUNK POLICY's ROW (5.3, F1, F2): what the policy reads at a chunk's first decision, and the window's draws
// =============================================================================

/// The numbers one flow time is read as (`zn.flowTimeFeatures`): three frequencies, a sine and a cosine each - the
/// toy's width (zimrrl's DynaFlow `time_feature_width`).
pub const time_feature_width: usize = 6;

/// WHERE EACH PART OF THE CHUNK POLICY's ROW LIES (5.3). At a chunk's first decision the policy reads one row and
/// writes the chunk's H choices, one a decision (`outputWidth`):
///
///     [ X_t      | a flow time a decision | the step size d | the condition | the state | the action before ]
///       H blocks   H x 6 (F1)               6 (F2)            42 a time        387         75
///
/// - 1,716 numbers on Geno at H = 3, against today's policy's 783 (its goal and its state). X_t is the flow's point
/// between the noise and X_1, block by block, each at its decision's flow time (`flowPointInto`); the times and d are
/// read as `zn.flowTimeFeatures` reads a time (`flowTimesInto`); the condition is `conditionInto`'s; the state is the
/// policy's features (`stateFeaturesInto`); the action before is the one given at the decision before - the action
/// the chunk's first choice is blended into, which today's policy reads too (its `applied` block). The toy's row
/// (zimrrl's DynaFlow `policyInputWidth`) in its order, the action before added: the toy has no action filter.
pub const ChunkLayout = struct {
    /// H: the decisions a chunk chooses, X_t's blocks.
    decisions: usize,
    /// The state's features (387 on Geno); a block is these and the root target's slots (`blockWidth`).
    feature_count: usize,
    /// The condition's numbers (`conditionWidth`).
    condition_width: usize,
    /// A decision's choice (`track.actionWidth`); the action before has as many.
    action_width: usize,

    /// X_t's numbers, and X_1's: H blocks.
    pub fn chunkWidth(layout: ChunkLayout) usize {
        return layout.decisions * blockWidth(layout.feature_count);
    }

    /// Where the flow times begin: after X_t.
    pub fn timesAt(layout: ChunkLayout) usize {
        return layout.chunkWidth();
    }

    /// Where the condition begins: after a flow time a decision and the step size d.
    pub fn conditionAt(layout: ChunkLayout) usize {
        return layout.timesAt() + time_feature_width * (layout.decisions + 1);
    }

    /// Where the state begins: after the condition.
    pub fn stateAt(layout: ChunkLayout) usize {
        return layout.conditionAt() + layout.condition_width;
    }

    /// Where the action before begins: after the state.
    pub fn actionBeforeAt(layout: ChunkLayout) usize {
        return layout.stateAt() + layout.feature_count;
    }

    /// The row's numbers.
    pub fn inputWidth(layout: ChunkLayout) usize {
        return layout.actionBeforeAt() + layout.action_width;
    }

    /// The policy's output: H choices of `action_width` numbers, the chunk's decisions in order.
    pub fn outputWidth(layout: ChunkLayout) usize {
        return layout.decisions * layout.action_width;
    }
};

/// X_1 WHOLE (5.1) for character `character`: its blocks, block j the reference j decisions on (`targetBlock`), every
/// block's root seen from `viewer` - the character's root at the chunk's first decision - into `out_chunk`, a whole
/// number of blocks. Made at the chunk's first decision, it is the clean part of the policy's row and, block by block,
/// the target of the chunk's squared terms (`squaredTermOfState`) as its decisions play.
pub fn targetChunk(
    fleet: *const track.Fleet,
    character: usize,
    rule: BlockRule,
    scratch: BlockScratch,
    viewer: rbt.Pose,
    out_chunk: []f32,
) void {
    const block_width: usize = blockWidth(scratch.raw_features.len);
    assertf(out_chunk.len % block_width == 0, @src(), "targetChunk: {d} numbers in blocks of {d}", .{
        out_chunk.len,
        block_width,
    });
    for (0..out_chunk.len / block_width) |block| {
        const decisions_ahead: u32 = @intCast(block + 1);
        const out_block: []f32 = out_chunk[block * block_width ..][0..block_width];
        targetBlock(fleet, character, rule, scratch, viewer, decisions_ahead, out_block);
    }
}

/// THE FLOW's POINT X_t (5.1) of one chunk, into `out_point`: block j between the noise and X_1 at its decision's flow
/// time `times[j]` - number by number `zn.flowPathPoint`, (1 - t) X_0 + t X_1: the noise itself at t = 0, the clean
/// chunk at t = 1. A time a block (F1): all equal while the window shares one t, the ramp's later (11.2h).
pub fn flowPointInto(
    noise: []const f32,
    clean: []const f32,
    times: []const f32,
    out_point: []f32,
) void {
    const whole_blocks: bool = times.len > 0 and clean.len % times.len == 0;
    const sizes_match: bool = whole_blocks and noise.len == clean.len and out_point.len == clean.len;
    assertf(sizes_match, @src(), "flowPointInto: {d} noise, {d} clean, {d} out, {d} times", .{
        noise.len,
        clean.len,
        out_point.len,
        times.len,
    });
    const block_width: usize = clean.len / times.len;
    for (times, 0..) |time, block| {
        const start: usize = block * block_width;
        const block_noise: []const f32 = noise[start..][0..block_width];
        const block_clean: []const f32 = clean[start..][0..block_width];
        for (out_point[start..][0..block_width], block_noise, block_clean) |*point, noise_number, clean_number| {
            point.* = flowPathPoint(f32, noise_number, clean_number, time);
        }
    }
}

/// THE FLOW TIMES AS THE POLICY READS THEM (F1, F2), into `out` (`time_feature_width` x (H + 1)): each decision's flow
/// time in `times`, then the step size `jump`, each read as `zn.flowTimeFeatures` reads a time (the toy's
/// `fillFlowTimes`). d = 0 is the instantaneous flow, the windows' own; the shortcut's jumps come with DF13.
pub fn flowTimesInto(times: []const f32, jump: f32, out: []f32) void {
    assertf(out.len == time_feature_width * (times.len + 1), @src(), "flowTimesInto: {d} numbers for {d} times", .{
        out.len,
        times.len,
    });
    for (times, 0..) |time, decision| {
        flowTimeFeatures(f32, time, out[time_feature_width * decision ..][0..time_feature_width]);
    }
    flowTimeFeatures(f32, jump, out[time_feature_width * times.len ..][0..time_feature_width]);
}

/// THE FLOW's PART OF A CHUNK's ROW: the noise X_0 and the clean chunk X_1 (`ChunkLayout.chunkWidth` numbers each), a
/// flow time for each of the chunk's decisions, and the step size d - 0, the instantaneous flow, until DF13.
pub const FlowPart = struct {
    noise: []const f32,
    clean: []const f32,
    times: []const f32,
    jump: f32 = 0,
};

/// THE ROW's PARTS AFTER X_t (`chunkRowInto`, `chunkRowAtPointInto`): the flow times and the step size, the
/// condition, the character's state and the action before, into their places in `out_row`.
fn rowAfterPointInto(
    fleet: *const track.Fleet,
    character: usize,
    rule: BlockRule,
    scratch: BlockScratch,
    layout: ChunkLayout,
    times: []const f32,
    jump: f32,
    condition: []const f32,
    action_before: []const f32,
    out_row: []f32,
) void {
    const parts_fit: bool = times.len == layout.decisions and condition.len == layout.condition_width and
        scratch.raw_features.len == layout.feature_count;
    const row_fits: bool = out_row.len == layout.inputWidth() and action_before.len == layout.action_width;
    assertf(parts_fit and row_fits, @src(), "a chunk's row of {d} (want {d}), {d} times, a condition of {d}", .{
        out_row.len,
        layout.inputWidth(),
        times.len,
        condition.len,
    });
    flowTimesInto(times, jump, out_row[layout.timesAt()..layout.conditionAt()]);
    @memcpy(out_row[layout.conditionAt()..layout.stateAt()], condition);
    stateFeaturesInto(fleet, character, rule, scratch, out_row[layout.stateAt()..layout.actionBeforeAt()]);
    @memcpy(out_row[layout.actionBeforeAt()..], action_before);
}

/// THE CHUNK POLICY's ROW (5.3) for character `character` of `fleet` at a chunk's first decision, laid as `layout`
/// says, into `out_row` (`ChunkLayout.inputWidth`): X_t and the flow times from `flow` (`flowPointInto`,
/// `flowTimesInto`), the condition given - `conditionInto`'s, made by the caller with the window's mask - the
/// character's state (`stateFeaturesInto`) and `action_before`: the action the chunk's first choice is blended into
/// (`rbt.givenAtDecision`), the one given at the character's decision before - zero at an episode's start. The
/// character must be forward-current.
pub fn chunkRowInto(
    fleet: *const track.Fleet,
    character: usize,
    rule: BlockRule,
    scratch: BlockScratch,
    layout: ChunkLayout,
    flow: FlowPart,
    condition: []const f32,
    action_before: []const f32,
    out_row: []f32,
) void {
    assertf(flow.clean.len == layout.chunkWidth(), @src(), "chunkRowInto: {d} clean numbers for a chunk of {d}", .{
        flow.clean.len,
        layout.chunkWidth(),
    });
    flowPointInto(flow.noise, flow.clean, flow.times, out_row[0..layout.chunkWidth()]);
    const times: []const f32 = flow.times;
    rowAfterPointInto(fleet, character, rule, scratch, layout, times, flow.jump, condition, action_before, out_row);
}

/// THE ROW AT A POINT X_t GIVEN (5.8): `chunkRowInto`'s row with `point` in X_t's place - a point the sampler's Euler
/// steps have moved off the line between the noise and X_1 - read at flow times `times` and step size `jump`.
pub fn chunkRowAtPointInto(
    fleet: *const track.Fleet,
    character: usize,
    rule: BlockRule,
    scratch: BlockScratch,
    layout: ChunkLayout,
    point: []const f32,
    times: []const f32,
    jump: f32,
    condition: []const f32,
    action_before: []const f32,
    out_row: []f32,
) void {
    assertf(point.len == layout.chunkWidth(), @src(), "chunkRowAtPointInto: a point of {d} for a chunk of {d}", .{
        point.len,
        layout.chunkWidth(),
    });
    @memcpy(out_row[0..layout.chunkWidth()], point);
    rowAfterPointInto(fleet, character, rule, scratch, layout, times, jump, condition, action_before, out_row);
}

/// WHAT A WINDOW DRAWS FOR EACH CHARACTER (5.4): one flow time for the whole window - the paper's shared t, every
/// decision of its chunks at it - one condition mask (`MaskDraw`), and a fresh noise X_0 for each of its chunks.
/// Counter-based on `zn.Rng`, as `MaskDraw`: window w's draws for character c are a pure function of (rng, w, c), so a
/// run's draws are its seed's and the device can draw the same. Each kind on a stream of its own (`Stream`), so a kind
/// added later - the ramp's second time (11.2h) - leaves every other as it was (the toy's rule).
pub const WindowDraw = struct {
    time_draw: zn.FlowTimeDraw(f32) = .uniform,
    mask_draw: MaskDraw = .{},

    /// The streams of a window's draws, one a kind.
    pub const Stream = enum(u32) { flow_time, mask, noise };

    /// The generator of window `window`'s draws of kind `stream`.
    fn streamOf(rng: zn.Rng, stream: Stream, window: u32) zn.Rng {
        return rng.split(@backingInt(stream)).split(window);
    }

    /// Character `character`'s flow time in window `window`.
    pub fn flowTime(rule: WindowDraw, rng: zn.Rng, window: u32, character: u32) f32 {
        return rule.time_draw.draw(streamOf(rng, .flow_time, window), character);
    }

    /// Character `character`'s condition mask in window `window`.
    pub fn siteMask(rule: WindowDraw, rng: zn.Rng, window: u32, character: u32) SiteMask {
        return rule.mask_draw.draw(streamOf(rng, .mask, window), character);
    }

    /// Character `character`'s noise X_0 for chunk `chunk` of window `window`, into `out_noise`: N(0, I) in the
    /// normalised units, number i at counter chunk x |X_0| + i of the character's own stream.
    pub fn noiseInto(
        rng: zn.Rng,
        window: u32,
        character: u32,
        chunk: u32,
        out_noise: []f32,
    ) void {
        const character_rng: zn.Rng = streamOf(rng, .noise, window).split(character);
        const chunk_width: u32 = @intCast(out_noise.len);
        for (out_noise, 0..) |*number, offset| {
            const counter: u32 = chunk * chunk_width + @as(u32, @intCast(offset));
            number.* = character_rng.normal(f32, counter);
        }
    }
};

// =============================================================================
// THE CHUNK's TERMS IN THE WINDOW (5.5, DF4): T = beta - l at each decision's end, as the fleet's step measures it
// =============================================================================

/// THE CHUNK's TERMS, AS THE FLEET's STEP MEASURES THEM (5.5, DF4). At each decision's end, in the place of
/// SuperMimic's tracking (`track.StepRecording.tracking_measure`): T = beta - l, l the squared term of the character
/// against its chunk's X_1 block for that decision (`squaredTermOfState`), and its gradient, -dl. N4a's window then
/// walks back DynaFlow+'s objective with nothing else changed - the survival, the discount, the end's value, the clip
/// and the targets as they are (`robot_track_gradient.Window`); the most a state can earn is beta / (1 - gamma) (5.7).
///
/// EACH CHARACTER's CHUNK IS ITS OWN: its X_1 (`targetChunk`, made at the chunk's first decision), the viewer its
/// blocks are seen from (the character's root there), and its PLACE in it - the decision the next step measures, 0 to
/// H - 1. The learner starts a character's chunk where the character begins one (`startChunk`: at a window's start,
/// and at the decision after a restart, where the old chunk means nothing), and moves every place on after each step
/// (`advance`).
pub const ChunkTerms = struct {
    fleet: *const track.Fleet,
    rule: BlockRule,
    scratch: TermScratch,
    /// Each number's weight in a block (`SpaceWeights.perNumber`).
    number_weights: []const f32,
    /// beta: what a decision earns at no distance (5.5) - about what SuperMimic's total earns a tracked decision, so
    /// that a fall's price is what it was.
    beta: f32,
    /// H: the decisions of a chunk.
    decisions: usize,
    /// Each character's X_1 (`decisions` blocks), the viewer its blocks are seen from, and its place in its chunk.
    targets: []f32,
    viewers: []rbt.Pose,
    places: []u32,

    /// Terms for every character of `fleet`, chunks of `decisions`, weighted by `weights`. Memory: `arena`'s.
    pub fn init(
        arena: Allocator,
        fleet: *const track.Fleet,
        rule: BlockRule,
        weights: SpaceWeights,
        beta: f32,
        decisions: usize,
    ) !ChunkTerms {
        const m: *const rbt.Model = fleet.m;
        const characters: usize = fleet.options.envs;
        const feature_count: usize = track.localSize(m.body_count);
        const block_width: usize = blockWidth(feature_count);
        const number_weights: []f32 = try arena.alloc(f32, block_width);
        weights.perNumber(@intCast(m.body_count), number_weights);
        const simulated: *track.State = try arena.create(track.State);
        simulated.* = try track.State.init(arena, m.body_count);
        const reference: *track.ReferenceScratch = try arena.create(track.ReferenceScratch);
        reference.* = try track.ReferenceScratch.init(arena, m);
        const adjoint: *track.TrackingAdjointScratch = try arena.create(track.TrackingAdjointScratch);
        adjoint.* = try track.TrackingAdjointScratch.init(arena, m);
        const scratch: TermScratch = .{
            .block = .{
                .simulated = simulated,
                .reference = reference,
                .raw_features = try arena.alloc(f32, feature_count),
            },
            .adjoint = adjoint,
            .rolled = try arena.alloc(f32, block_width),
            .rolled_gradient = try arena.alloc(f32, block_width),
        };
        const places: []u32 = try arena.alloc(u32, characters);
        @memset(places, 0);
        const terms: ChunkTerms = .{
            .fleet = fleet,
            .rule = rule,
            .scratch = scratch,
            .number_weights = number_weights,
            .beta = beta,
            .decisions = decisions,
            .targets = try arena.alloc(f32, characters * decisions * block_width),
            .viewers = try arena.alloc(rbt.Pose, characters),
            .places = places,
        };
        return terms;
    }

    /// Character `character`'s X_1: `decisions` blocks.
    pub fn chunkOf(terms: *const ChunkTerms, character: usize) []f32 {
        const chunk_width: usize = terms.decisions * terms.number_weights.len;
        return terms.targets[character * chunk_width ..][0..chunk_width];
    }

    /// CHARACTER `character` BEGINS A CHUNK where it stands: its viewer its root, its X_1 made from there
    /// (`targetChunk`), its place the chunk's first decision. The character must be forward-current.
    pub fn startChunk(terms: *ChunkTerms, character: usize) void {
        const fleet: *const track.Fleet = terms.fleet;
        track.stateOf(fleet.m, &fleet.data[character], terms.scratch.block.simulated);
        const viewer: rbt.Pose = bodyPose(terms.scratch.block.simulated.*, fleet.root);
        terms.viewers[character] = viewer;
        terms.places[character] = 0;
        targetChunk(fleet, character, terms.rule, terms.scratch.block, viewer, terms.chunkOf(character));
    }

    /// A decision taken: every character's place moved on.
    pub fn advance(terms: *ChunkTerms) void {
        for (terms.places) |*place| {
            place.* += 1;
        }
    }

    /// The measure the fleet's step calls at each character's decision's end (`track.StepRecording.tracking_measure`).
    pub fn measure(terms: *ChunkTerms) track.DecisionMeasure {
        const own_measure: track.DecisionMeasure = .{ .context = terms, .measureFn = measureOf };
        return own_measure;
    }

    /// T = beta - l for character `env` at its place in its chunk, and -dl into the two gradients.
    fn measureOf(
        context: *anyopaque,
        env: usize,
        out_positions: []f32,
        out_velocities: []f32,
    ) f32 {
        const terms: *ChunkTerms = @ptrCast(@alignCast(context));
        const place: u32 = terms.places[env];
        assertf(place < terms.decisions, @src(), "ChunkTerms: character {d} at place {d} of a chunk of {d}", .{
            env,
            place,
            terms.decisions,
        });
        const block_width: usize = terms.number_weights.len;
        const target: []const f32 = terms.chunkOf(env)[place * block_width ..][0..block_width];
        const distance: f32 = squaredTermOfState(
            terms.fleet,
            env,
            terms.rule,
            terms.scratch,
            terms.viewers[env],
            terms.number_weights,
            target,
            out_positions,
            out_velocities,
        );
        for (out_positions) |*number| {
            number.* = -number.*;
        }
        for (out_velocities) |*number| {
            number.* = -number.*;
        }
        return terms.beta - distance;
    }
};

// =============================================================================
// THE POSE ERRORS (5.9, DF7): the paper's measures, beside BlinkMimic's quality
// =============================================================================

/// THE PAPER's POSE ERRORS AT ONE MOMENT (5.9), in mm: the mean over some bodies of the distance between each simulated
/// body and the reference's - RELATIVE, each body taken from its own root (MPJPE over every body, MPKPE over the
/// condition's sites), and in the WORLD, the root's drift and all (G-MPJPE, G-MPKPE). Read beside BlinkMimic's quality
/// (`track.QualityStep`), never instead of it: SuperMimic's errors are squared and re-anchored, these are not.
pub const PoseErrors = struct {
    relative_mm: f32,
    world_mm: f32,
};

/// The pose errors over `bodies` (`PoseErrors`) of two whole-body states: the root among them counts zero relative,
/// as the paper's code counts it. The sums in f64.
pub fn poseErrorsOver(
    simulated: track.State,
    reference: track.State,
    root: usize,
    bodies: []const usize,
) PoseErrors {
    assertf(bodies.len > 0, @src(), "pose errors over no body", .{});
    const simulated_root: Vec = simulated.positions[root];
    const reference_root: Vec = reference.positions[root];
    var relative_sum: f64 = 0;
    var world_sum: f64 = 0;
    for (bodies) |body| {
        const world_gap: Vec = simulated.positions[body] - reference.positions[body];
        const simulated_from_root: Vec = simulated.positions[body] - simulated_root;
        const reference_from_root: Vec = reference.positions[body] - reference_root;
        const relative_gap: Vec = simulated_from_root - reference_from_root;
        const world_distance: f32 = @sqrt(dot3(world_gap, world_gap));
        const relative_distance: f32 = @sqrt(dot3(relative_gap, relative_gap));
        world_sum += world_distance;
        relative_sum += relative_distance;
    }
    const count: f64 = float64(bodies.len);
    const errors: PoseErrors = .{
        .relative_mm = @floatCast(1000 * relative_sum / count),
        .world_mm = @floatCast(1000 * world_sum / count),
    };
    return errors;
}

/// MPJPE and G-MPJPE: the pose errors over every body but the world's (body 0) - Geno's 24. `scratch` holds the
/// bodies' numbers, one a body of the states.
pub fn poseErrors(
    simulated: track.State,
    reference: track.State,
    root: usize,
    scratch: []usize,
) PoseErrors {
    const body_count: usize = simulated.positions.len;
    assertf(scratch.len == body_count, @src(), "poseErrors: a scratch of {d} for {d} bodies", .{
        scratch.len,
        body_count,
    });
    for (scratch[0 .. body_count - 1], 1..) |*body_number, body| {
        body_number.* = body;
    }
    return poseErrorsOver(simulated, reference, root, scratch[0 .. body_count - 1]);
}
