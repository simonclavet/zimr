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
//!     THE AUX TERMS (5.5, DF4)        l_aux beside it: the bodies' world positions, the hips' velocity and the
//!                                     feet's slip (`auxTermsOfState`, in the same sweep back to the joints), and the
//!                                     choice's rate (`choiceRate`)
//!     THE CONDITION (5.2, DF6)        where six of the reference's bodies will be, seen from the character's heading
//!                                     (`conditionInto`), and which of them a window gives (`MaskDraw`)
//!     THE ORDER (v9's 4.11)           what a player asks: a style and the path ahead (`Order`, `orderInto`) - in
//!                                     training the reference's own (`referenceOrder`), at play a stick's
//!                                     (`Steering`)
//!     THE INPUT (v10's 4.5)           what gameplay asks every frame (`character_input.zig`) and the path behind the
//!                                     body (`inputInto`), in the order's place - in training the input that played
//!                                     the reference (`InputBook`, `referenceInput`), at play the game's own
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
const robot_ground = @import("robot_ground.zig");
const dance = @import("robot_dance.zig");
const latent = @import("robot_latent.zig");
const gradient = @import("robot_track_gradient.zig");
const character_input = @import("character_input.zig");

const Allocator = std.mem.Allocator;
const CharacterInput = character_input.CharacterInput;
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
const lerp = zm.lerp;
const isFinite = zm.isFinite;
const inf = zm.inf;
const _f32 = zm._f32;
const _f64 = zm._f64;
const splat = zm.splat;
const _u32 = zm._u32;
const exp = zm.exp;
const atan2Rad = zm.atan2Rad;
const wrapAngleRad = zm.wrapAngleRad;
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
    track.lowerHeights(scratch.raw_features, fleet.m.body_count, fleet.levels[character]);
    rule.normalizer.toNormal(scratch.raw_features, out_block[0..feature_count]);
    const root_slots: *[rbt.root_target_size]f32 = out_block[feature_count..][0..rbt.root_target_size];
    if (!rule.root_target) {
        @memset(root_slots, 0);
        return;
    }
    fleet.referenceOfClock(clip, clock, scratch.reference);
    root_slots.* = poseSeenFrom(viewer, bodyPose(scratch.reference.state, fleet.root));
}

/// THE STATE AS THE POLICY READS IT, of `data` - character `character` of `fleet`, or a look-ahead's copy of it
/// (`track.CharacterApart`), forward-current: its bodies in its root's frame (`track.local`), their heights from its
/// level (`Fleet.levels`), normalised - into `out_features` (`scratch.raw_features.len` numbers). The state is left in
/// `scratch.simulated`, its lowest points over the ground the character walks on.
pub fn dataFeaturesInto(
    fleet: *const track.Fleet,
    character: usize,
    data: *const rbt.Data,
    rule: BlockRule,
    scratch: BlockScratch,
    out_features: []f32,
) void {
    track.stateOf(fleet.m, data, scratch.simulated);
    fleet.readOverGround(character, scratch.simulated);
    track.local(scratch.simulated.*, fleet.root, scratch.raw_features);
    track.lowerHeights(scratch.raw_features, fleet.m.body_count, fleet.levels[character]);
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
    dataFeaturesInto(fleet, character, &fleet.data[character], rule, scratch, out_features);
}

/// X1-hat's BLOCK OF `data` - character `character` of `fleet` or a look-ahead's copy of it, forward-current: its
/// features, normalised, then its root seen from `viewer` - into `out_block` (`blockWidth`). The features are the
/// state the policy reads (`dataFeaturesInto`); the same numbers as X_1's block, made from the simulated character.
pub fn rolledBlockOfData(
    fleet: *const track.Fleet,
    character: usize,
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
    dataFeaturesInto(fleet, character, data, rule, scratch, out_block[0..feature_count]);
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
    rolledBlockOfData(fleet, character, &fleet.data[character], rule, scratch, viewer, out_block);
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
    fleet.readOverGround(character, scratch.simulated);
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

// =============================================================================
// THE AUX TERMS (5.5, D5): l_aux beside the squared term - the bodies' world positions, the hips' velocity, the feet's
// slip, the choice's rate, the joints' torque, power and trembling
// =============================================================================

/// THE AUX TERMS' WEIGHTS (5.5, D5): what each adds to a decision's l beside the squared term - 0 leaves it out. The
/// starting weights are the plan's: revisable once DF8's first hour shows each term's share of l.
pub const AuxWeights = struct {
    /// THE BODIES' WORLD POSITIONS against the reference's: the mean over the bodies of the squared distance, in
    /// m^2 - what G-MPJPE measures (`PoseErrors`), squared.
    world_positions: f32 = 1,
    /// HIS HIPS' VELOCITY OVER THE FLOOR against the reference's: the squared distance of the two, in (m/s)^2 - how
    /// fast he goes, and which way; not up and down, which is the gait's, its steps at other times than his. A window
    /// of 0.2 s changes his velocity long before it changes his place: 30 cm off his place asks a decision for 0.06 a
    /// m/s, half a metre a second off the velocity for 1 (robotgpu_plan.md, 4.13). Off by default. A chunk aimed at a
    /// target of its own goes without: its target says no velocity (`ChunkTerms.aimAtOwnTarget`).
    root_velocity: f32 = 0,
    /// THE GAP PAST WHICH THAT TERM's PULL HARDLY GROWS, in m/s: under it the term is the square, well past it the pull
    /// is twice this, whatever the gap (`rbt.easedSquare`). 0, the square whole. Squared, a turn about asked at a run -
    /// a gap of 6 m/s as it begins - pulls twelve times as hard as a drift of 0.5: he learned to brake harder than his
    /// feet can, and fell (robotgpu_plan.md, 4.20 and 4.22).
    root_velocity_bound: f32 = 0,
    /// WHAT THAT TERM AIMS AT, from the reference's velocity, 0, to the one its player asks for, 1 (`InputBook`). A
    /// reference who keeps its balance speeds up as its own feet let it, and whoever learns to go as it does goes no
    /// faster: here he is pulled on toward what is asked, wherever his reference is on the way there. Asked for
    /// something else than to move, to lie down or to dance, the reference's.
    root_velocity_asked: f32 = 0,
    /// HOW FAR WHAT IS ASKED MAY LIE FROM THE REFERENCE's VELOCITY BEFORE HE IS PULLED TOWARD IT, in m/s: the aim stops
    /// this far before what is asked, and nearer than this it is the reference's. Everybody's hips speed up and slow
    /// down within each step, a reference's by 0.2 m/s. Pulled to a speed without that swing he learned short quick
    /// steps, which have less of it, and fell (robotgpu_plan.md, 4.36). 0: what is asked, to the end.
    root_velocity_free: f32 = 0,
    /// THE FEET's SLIP: each of the task's floor-touching bodies (`track.Task.contact_exempt`) that touches the floor
    /// - its lowest point under the judge's 12 mm (`track.QualityRule`) - its horizontal speed squared, (m/s)^2,
    /// summed over the feet. Whether a foot touches is read, never differentiated: the gradient is the speed's.
    feet_slip: f32 = 0.1,
    /// THE CHOICE's RATE: the mean over the action's numbers of the squared step from the choice before
    /// (`choiceRate`), between consecutive decisions of an episode - across a chunk's seam and a window's too.
    choice_rate: f32 = 0.1,
    /// HIS JOINTS' TORQUE (robotgpu_plan.md, 4.34): what his limbs get of it (`rbt.BodyEffort`), for each kilogram of
    /// him, squared - the mean over his joints' axes and the decision's physics steps, in (N m/kg)^2. What holding a
    /// weight costs, whether or not it moves. Off by default.
    torque: f32 = 0,
    /// THEIR POWER: what they give and what they brake, both counted, for each kilogram of him, the mean over the
    /// decision, in W/kg. Divided by his speed it is the work of a metre (`robot_course.Effort.workAMetre`). Off by
    /// default.
    power: f32 = 0,
    /// THEIR ACCELERATIONS, squared, the mean over the same, in (rad/s^2)^2: what trembling is made of. Off by default.
    acceleration: f32 = 0,
    /// THE PULL OF THE FORCE THAT TAKES HIM ALONG, where one does (`track.Help`): the square of its share of his
    /// weight, eased past the force's `pull_bound`, the mean over the decision. In a game that force draws him after
    /// his leader, and what one feels of it is a body that something carries: at this price he learns to go so that it
    /// has little to do. Off by default.
    pull: f32 = 0,

    /// Whether any of the four counts.
    pub fn countsEffort(weights: AuxWeights) bool {
        return weights.torque > 0 or weights.power > 0 or weights.acceleration > 0 or weights.pull > 0;
    }

    /// WHAT THE FOUR COST IN THE FLEET's OWN COUNT: what a unit of each of a decision's sums
    /// (`track.Fleet.body_efforts`) adds to l.
    pub fn effortCost(weights: AuxWeights, fleet: *const track.Fleet) rbt.BodyEffort {
        const m: *const rbt.Model = fleet.m;
        const mass: f32 = rbt.characterMass(m);
        const steps: f32 = _f32(fleet.options.decide_every);
        const axes: f32 = _f32(m.dof_count - rbt.rootDofCount(m));
        const cost: rbt.BodyEffort = .{
            .work = weights.power / (mass * steps * m.opt.timestep),
            .torque_squares = weights.torque / (mass * mass * axes * steps),
            .acceleration_squares = weights.acceleration / (axes * steps),
            .pull_squares = weights.pull / steps,
        };
        return cost;
    }
};

/// No aux term: l the squared term alone.
pub const no_aux: AuxWeights = .{ .world_positions = 0, .root_velocity = 0, .feet_slip = 0, .choice_rate = 0 };

/// l's PARTS AT ONE DECISION (5.5), each as l counts it - weighted, the squared term a mean over the block's numbers:
/// the squared term, the bodies' world positions, the hips' velocity, the feet's slip, the choice's rate, the joints'
/// torque, power and accelerations, and the pull of the force that takes him along.
pub const TermParts = struct {
    squared: f32 = 0,
    world_positions: f32 = 0,
    root_velocity: f32 = 0,
    feet_slip: f32 = 0,
    choice_rate: f32 = 0,
    torque: f32 = 0,
    power: f32 = 0,
    acceleration: f32 = 0,
    pull: f32 = 0,

    /// The state's part of l - the squared term and the state's aux terms, summed as the step's measure sums them
    /// (`ChunkTerms.measureOf`): l less what the decision itself costs (`ofDecision`).
    pub fn ofState(parts: TermParts) f32 {
        return parts.squared + (parts.world_positions + parts.feet_slip + parts.root_velocity);
    }

    /// The decision's own part of l, wherever it led: the choice's rate, what his joints spent, and how he was pulled.
    pub fn ofDecision(parts: TermParts) f32 {
        return parts.choice_rate + (parts.torque + parts.power + parts.acceleration) + parts.pull;
    }

    /// l: every part.
    pub fn total(parts: TermParts) f32 {
        return parts.ofState() + parts.ofDecision();
    }
};

/// WHAT THE AUX TERMS OF A STATE AIM AT, AND THEIR WEIGHTS (`auxTermsOfState`).
pub const StateAux = struct {
    /// The bodies' world positions the world positions term aims at, one a body: the reference's where the decision
    /// ended, or a chunk's own target's (`ChunkTerms.aimAtOwnTarget`).
    aimed_positions: []const Vec,
    /// The hips' body, and the velocity in the world its term aims at: the reference's where the decision ended. Null
    /// where the target says none - a chunk aimed at a target of its own: the term is then left out.
    root: usize,
    aimed_root_velocity: ?Vec,
    /// The task's feet, a flag a body (`track.Fleet.contact_exempt`).
    feet: []const bool,
    weights: AuxWeights,
};

/// THE AUX TERMS OF ONE STATE (`AuxWeights`: the world positions, the hips' velocity and the feet's slip - the rate is
/// the choices', `choiceRate`): their weighted parts of l (`TermParts`, the squared term's and the rate's left at 0),
/// and their gradient in the bodies' positions and velocities ADDED into `bodies`, so that it goes back through the
/// tree with the squared term's in one sweep (`squaredTermOfState`). `simulated` read with its lowest points
/// (`track.stateOf`), `aux` what the terms aim at and weigh (`StateAux`). Body 0 - the world - is no body.
pub fn auxTermsOfState(
    simulated: track.State,
    aux: StateAux,
    bodies: rbt.BodyStateCotangents,
) TermParts {
    const aimed_positions: []const Vec = aux.aimed_positions;
    const weights: AuxWeights = aux.weights;
    const body_count: usize = simulated.positions.len;
    assertf(aimed_positions.len == body_count, @src(), "the aux terms: {d} positions aimed at for {d} bodies", .{
        aimed_positions.len,
        body_count,
    });
    var parts: TermParts = .{};
    if (weights.world_positions != 0) {
        const per_body: f32 = weights.world_positions / _f32(body_count - 1);
        var squared_sum: f32 = 0;
        for (1..body_count) |body| {
            const gap: Vec = simulated.positions[body] - aimed_positions[body];
            squared_sum += dot3(gap, gap);
            bodies.addPosition(body, gap * splat(2 * per_body));
        }
        parts.world_positions = per_body * squared_sum;
    }
    if (weights.root_velocity != 0) {
        if (aux.aimed_root_velocity) |aimed_velocity| {
            const gap: Vec = simulated.velocities[aux.root] - aimed_velocity;
            const over_the_floor: Vec = vec(gap[0], gap[1], 0);
            const squared_gap: f32 = dot3(over_the_floor, over_the_floor);
            const eased: rbt.EasedSquare = rbt.easedSquare(squared_gap, weights.root_velocity_bound);
            bodies.addVelocity(aux.root, over_the_floor * splat(weights.root_velocity * eased.pull));
            parts.root_velocity = weights.root_velocity * eased.cost;
        }
    }
    if (weights.feet_slip != 0) {
        const contact_rule: track.QualityRule = .{};
        var slip_sum: f32 = 0;
        for (aux.feet, 0..) |is_foot, body| {
            const touches: bool = is_foot and simulated.lowest[body] < contact_rule.contact_height;
            if (!touches) {
                continue;
            }
            const velocity: Vec = simulated.velocities[body];
            const across: Vec = vec(velocity[0], velocity[1], 0);
            slip_sum += dot3(across, across);
            bodies.addVelocity(body, across * splat(2 * weights.feet_slip));
        }
        parts.feet_slip = weights.feet_slip * slip_sum;
    }
    return parts;
}

/// THE CHOICE's RATE from `before` to `now` (`AuxWeights.choice_rate`): the mean over the numbers of the squared step;
/// its gradient in `now` - the one in `before` is its negative - into `out_slope` where given.
pub fn choiceRate(
    now: []const f32,
    before: []const f32,
    out_slope: ?[]f32,
) f32 {
    const count: f32 = _f32(now.len);
    var squared_sum: f32 = 0;
    for (now, before, 0..) |number, number_before, index| {
        const step: f32 = number - number_before;
        squared_sum += step * step;
        if (out_slope) |slope| {
            slope[index] = 2 * step / count;
        }
    }
    return squared_sum / count;
}

// =============================================================================
// THE TERM AT A STATE (5.5, DF1, DF4): l - the squared term and the aux terms - and its gradient in the joints
// =============================================================================

/// WHAT `squaredTermOfState` WORKS IN: a block's scratch, the tracking's adjoint scratch
/// (`track.TrackingAdjointScratch`: the bodies' cotangents and the tree's sweeps), and x-hat's block and its gradient
/// (`blockWidth` numbers each). Borrowed; the caller's.
pub const TermScratch = struct {
    block: BlockScratch,
    adjoint: *track.TrackingAdjointScratch,
    rolled: []f32,
    rolled_gradient: []f32,
};

/// THE TERM AT CHARACTER `character`'s STATE, AND ITS GRADIENT IN ITS JOINTS - what the learner asks at the end of
/// each of a chunk's decisions, in the slot of N4a's tracking reward (`Fleet.trackingGradient`): x-hat's block made
/// (`rolledBlock`), its squared term against `target` (`squaredTerm`), its gradient back to the bodies
/// (`rolledBlockBackward`) - and, where `aux` is given, the state's aux terms beside it (`auxTermsOfState`), their
/// gradient added to the bodies' - then all of it through the tree at once (`rbt.bodyStatesBackward`, B5) into
/// `out_positions`, along their tangents, and `out_velocities` - nv each, overwritten. Returns l's parts
/// (`TermParts`): the squared term and the aux terms, the choice's rate - the choices' own - at 0. The character must
/// be forward-current.
pub fn squaredTermOfState(
    fleet: *const track.Fleet,
    character: usize,
    rule: BlockRule,
    scratch: TermScratch,
    viewer: rbt.Pose,
    number_weights: []const f32,
    target: []const f32,
    aux: ?StateAux,
    out_positions: []f32,
    out_velocities: []f32,
) TermParts {
    rolledBlock(fleet, character, rule, scratch.block, viewer, scratch.rolled);
    const squared: f32 = squaredTerm(number_weights, scratch.rolled, target, scratch.rolled_gradient);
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
    // The backward above left the character's state, its lowest points read, in the block's scratch.
    var parts: TermParts = .{};
    if (aux) |state_aux| {
        parts = auxTermsOfState(scratch.block.simulated.*, state_aux, bodies);
    }
    parts.squared = squared;
    const d: *const rbt.Data = &fleet.data[character];
    rbt.bodyStatesBackward(fleet.m, d, bodies, &scratch.adjoint.tree, out_positions, out_velocities);
    return parts;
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

/// No site given: generation FREE (12.6's 3a) - the condition's numbers all zero and its bits all 0, so no number of
/// the clip reaches the policy through it.
pub const no_site: SiteMask = @splat(false);

/// Whether `mask` gives a site at all.
pub fn givesASite(mask: SiteMask) bool {
    return for (mask) |is_given| {
        if (is_given) {
            break true;
        }
    } else false;
}

/// The bodies named `wanted` among a model's body names by tree index (`robot_mjcf.Imported.names`), in `wanted`'s
/// order - or null if one is missing: a model that is not Geno's.
fn bodiesNamed(
    comptime count: usize,
    wanted: [count][]const u8,
    body_names: []const []const u8,
) ?[count]u32 {
    var bodies: [count]u32 = undefined;
    for (wanted, &bodies) |wanted_name, *found_body| {
        const found: ?usize = for (body_names, 0..) |name, body| {
            if (eql(u8, name, wanted_name)) {
                break body;
            }
        } else null;
        found_body.* = @intCast(found orelse return null);
    }
    return bodies;
}

/// THE SITES' BODIES in a model, site by site (`site_names`).
pub const ConditionSites = struct {
    bodies: [site_count]u32,

    /// The sites among a model's body names by tree index (`robot_mjcf.Imported.names`), or null if one is missing -
    /// a model that is not Geno's.
    pub fn find(body_names: []const []const u8) ?ConditionSites {
        const bodies: [site_count]u32 = bodiesNamed(site_count, site_names, body_names) orelse return null;
        const sites: ConditionSites = .{ .bodies = bodies };
        return sites;
    }
};

/// THE BODIES A POSE IS READ BY in generation's coverage and density (5.9; 12.6's 3a): the condition's six sites and
/// the six joints between them - the shoulders, the elbows and the knees, where the upper arms', the forearms' and the
/// shins' bodies begin - by Geno's names.
pub const pose_body_names: [12][]const u8 = site_names ++ [_][]const u8{
    "LeftArm",
    "RightArm",
    "LeftForeArm",
    "RightForeArm",
    "LeftLeg",
    "RightLeg",
};

/// The numbers a pose gives (`posePointInto`): three a body - 36.
pub const pose_point_width: usize = 3 * pose_body_names.len;

/// THE POSE's BODIES in a model, body by body (`pose_body_names`).
pub const PoseBodies = struct {
    bodies: [pose_body_names.len]u32,

    /// The pose's bodies among a model's body names by tree index, or null if one is missing - a model that is not
    /// Geno's.
    pub fn find(body_names: []const []const u8) ?PoseBodies {
        const count: usize = pose_body_names.len;
        const bodies: [count]u32 = bodiesNamed(count, pose_body_names, body_names) orelse return null;
        const pose_bodies: PoseBodies = .{ .bodies = bodies };
        return pose_bodies;
    }
};

/// THE CONDITION's WIDTH for `times_ahead` (F5: a list of times, [4] now): `numbers_per_time` for each.
pub fn conditionWidth(times_ahead: []const u32) usize {
    return times_ahead.len * numbers_per_time;
}

/// THE HEADING FRAME of a root (5.2): at the root, turned only about the world's up, as far as the root heads as
/// `fleet` reads a heading (`track.Fleet.headingRad`) - the root's frame with its lean and roll taken away, so a site's
/// place in it says where to reach whatever the body's tilt.
pub fn headingFrame(fleet: *const track.Fleet, root: rbt.Pose) rbt.Pose {
    const heading_rad: f32 = fleet.headingRad(root.rot);
    const frame: rbt.Pose = .{ .pos = root.pos, .rot = quatFromAxisAngle(vec(0, 0, 1), heading_rad) };
    return frame;
}

/// A POSE AS COVERAGE READS IT (5.9): the bodies `bodies` of the whole-body state `state` seen from its root's
/// heading frame (`headingFrame`) - each body's place less the root's, turned into the frame - three numbers a body,
/// into `out_point` (`pose_point_width`). A character's state and a reference's alike, of one `fleet`: where it stands
/// and which way it faces taken away, the points of two motions compare.
pub fn posePointInto(
    fleet: *const track.Fleet,
    state: track.State,
    bodies: PoseBodies,
    out_point: []f32,
) void {
    assertf(out_point.len == pose_point_width, @src(), "posePointInto: {d} numbers for a pose of {d}", .{
        out_point.len,
        pose_point_width,
    });
    const frame: rbt.Pose = headingFrame(fleet, bodyPose(state, fleet.root));
    const into_frame: Quat = conjugate(frame.rot);
    for (bodies.bodies, 0..) |body, place| {
        const position: Vec = rotate(into_frame, state.positions[body] - frame.pos);
        inline for (0..3) |axis| {
            out_point[3 * place + axis] = position[axis];
        }
    }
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
    const frame: rbt.Pose = headingFrame(fleet, bodyPose(scratch.simulated.*, fleet.root));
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
/// independent alone would give none 1/64 of the time), and a share `every_given` gives all six, tracking's own
/// condition (the six alone, 1/64 again). Counter-based (`zn.Rng`): the same (rng, index) draws the same mask on the
/// host and, later, on the device - one stream for the empty and the full draw, one for each site's.
pub const MaskDraw = struct {
    keep: f32 = 0.5,
    none_given: f32 = 0.1,
    every_given: f32 = 0,

    /// The mask at `index` of `rng`'s draws.
    pub fn draw(rule: MaskDraw, rng: zn.Rng, index: u32) SiteMask {
        var mask: SiteMask = @splat(false);
        const whole_draw: f32 = rng.split(0).unitFloat(f32, index);
        const gives_none: bool = whole_draw < rule.none_given;
        if (gives_none) {
            return mask;
        }
        const gives_every: bool = whole_draw < rule.none_given + rule.every_given;
        if (gives_every) {
            return every_site;
        }
        for (&mask, 0..) |*is_given, site| {
            const site_stream: u32 = @intCast(1 + site);
            is_given.* = rng.split(site_stream).unitFloat(f32, index) < rule.keep;
        }
        return mask;
    }
};

// =============================================================================
// THE ORDER (robotgpu_plan.md v9's 4.11): what a player asks of the character - how to move, and where to go
// =============================================================================

/// THE STYLES AN ORDER NAMES, and the label on every frame a run trains on (`OrderBook`): dancing; travelling -
/// standing, walking, running; rising, from the floor to standing; and the floor's other half, falling and lying.
pub const Style = enum { dance, travel, rise, floor };

/// How many styles there are: the order's one-hot.
pub const style_count: usize = @typeInfo(Style).@"enum".field_names.len;

/// THE PATH's TIMES AHEAD, in decisions: a third, two thirds and a whole second at Geno's 30 decisions a second -
/// motion matching's three - where the condition's sites look 0.13 s ahead.
pub const path_times = [_]u32{ 10, 20, 30 };

/// WHERE A PATH IS AT ONE TIME AHEAD: its place on the floor of the world, and the way it faces there, in radians
/// about the vertical from +x.
pub const PathPoint = struct {
    place: Vec,
    heading_rad: f32,
};

/// A path: a point a time ahead (`path_times`).
pub const Path = [path_times.len]PathPoint;

/// WHAT A CHARACTER IS ORDERED: a style, the path its root is to take over the next second, both, or - each null -
/// neither. IN TRAINING the order is the reference's own, read off its future (`referenceOrder`): the policy learns
/// what motion carries out what order from every frame of the clips, no reward added. AT PLAY it is a user's: a
/// button's style, a stick's path (`Steering`).
pub const Order = struct {
    style: ?Style = null,
    path: ?Path = null,

    /// THE ORDER AS A PLAYER GIVES ONE (`robot_lab`'s steered show): a path goes with travel alone - who dances, rises
    /// or lies is told no way.
    pub fn asPlayed(order: Order) Order {
        const travels: bool = if (order.style) |style| style == .travel else false;
        const played: Order = .{ .style = order.style, .path = if (travels) order.path else null };
        return played;
    }
};

/// The numbers a path's point gives (`pathInto`): its place and the direction it faces, two each.
pub const numbers_per_path_point: usize = 4;

/// A path's numbers (`pathInto`): 12.
pub const path_width: usize = numbers_per_path_point * path_times.len;

/// The order's numbers in the condition, after the sites': the path's, the path's bit, the style's one-hot - 17.
pub const order_width: usize = path_width + 1 + style_count;

/// A PATH AS THE POLICY READS IT, into `out` (`path_width`), seen from the character's heading frame `frame`
/// (`headingFrame`): each point's place less the character's and the way it faces, along the frame's x and y.
fn pathInto(path: Path, frame: rbt.Pose, out: []f32) void {
    assertf(out.len == path_width, @src(), "pathInto: {d} numbers, want {d}", .{ out.len, path_width });
    const into_frame: Quat = conjugate(frame.rot);
    for (path, 0..) |point, index| {
        const place: Vec = rotate(into_frame, point.place - frame.pos);
        const facing_in_world: Vec = vec(@cos(point.heading_rad), @sin(point.heading_rad), 0);
        const facing: Vec = rotate(into_frame, facing_in_world);
        const numbers: []f32 = out[index * numbers_per_path_point ..][0..numbers_per_path_point];
        numbers[0] = place[0];
        numbers[1] = place[1];
        numbers[2] = facing[0];
        numbers[3] = facing[1];
    }
}

/// THE ORDER AS THE POLICY READS IT, into `out` (`order_width`), seen from the character's heading frame `frame`
/// (`headingFrame`): the path (`pathInto`); 1 where one is given; the style's one-hot. What is not given is zeros.
pub fn orderInto(order: Order, frame: rbt.Pose, out: []f32) void {
    assertf(out.len == order_width, @src(), "orderInto: {d} numbers, want {d}", .{ out.len, order_width });
    @memset(out, 0);
    if (order.path) |path| {
        pathInto(path, frame, out[0..path_width]);
        out[path_width] = 1;
    }
    if (order.style) |style| {
        out[path_width + 1 + @backingInt(style)] = 1;
    }
}

/// THE PATH CHARACTER `character`'s REFERENCE TAKES from where its clock stands (`Fleet.clockAhead`,
/// `rule.decision_steps` physics steps a decision): its root's place and heading at each of `path_times`.
pub fn referencePath(fleet: *const track.Fleet, character: usize, rule: BlockRule) Path {
    var path: Path = undefined;
    const clip_index: usize = fleet.clip_of[character];
    for (&path, path_times) |*point, decisions_ahead| {
        const clock: rbt.ReferenceClock = fleet.clockAhead(character, decisions_ahead * rule.decision_steps);
        const root: rbt.Pose = fleet.referenceRootAt(clip_index, clock);
        point.* = .{
            .place = vec(root.pos[0], root.pos[1], 0),
            .heading_rad = fleet.headingRad(root.rot),
        };
    }
    return path;
}

/// EVERY FRAME's STYLE, clip by clip: `styles[i]` holds a label a frame of `clips[i]`. Found by the clip itself, so
/// that a judge's fleet of one clip reads the same labels as the fleet that trains on all of them. Borrowed.
pub const OrderBook = struct {
    clips: []const *const dance.Clip = &.{},
    styles: []const []const Style = &.{},

    /// The style of `clip` at `frame` (its last frame's past the end) - or null, a clip the book does not hold.
    pub fn styleOf(book: OrderBook, clip: *const dance.Clip, frame: usize) ?Style {
        for (book.clips, book.styles) |held, labels| {
            if (held == clip) {
                return labels[@min(frame, labels.len - 1)];
            }
        }
        return null;
    }
};

/// WHICH PARTS OF ITS REFERENCE's ORDER A CHARACTER IS GIVEN (`OrderDraw`).
pub const OrderGiven = struct {
    style: bool = false,
    path: bool = false,

    /// Both: the reference's whole order.
    pub const whole: OrderGiven = .{ .style = true, .path = true };
};

/// HOW A WINDOW's ORDER IS DRAWN: whether the run's policy reads orders at all - off, its condition is the sites'
/// alone, as it was - and how often the style and the path are each given, independently: what is left out some of
/// the time the policy learns to do without, as with the sites (`MaskDraw`). Counter-based, a stream each.
pub const OrderDraw = struct {
    enabled: bool = false,
    style: f32 = 0.8,
    path: f32 = 0.5,

    pub fn draw(rule: OrderDraw, rng: zn.Rng, index: u32) OrderGiven {
        const given: OrderGiven = .{
            .style = rule.enabled and rng.split(0).unitFloat(f32, index) < rule.style,
            .path = rule.enabled and rng.split(1).unitFloat(f32, index) < rule.path,
        };
        return given;
    }
};

/// A character is DOWN with its root under this share of its reference's root's height (`referenceOrder`).
pub const down_share: f32 = 0.5;

/// THE ORDER CHARACTER `character`'s REFERENCE CARRIES OUT, the parts of it `given`: its frame's style (`book`), and
/// the path its root takes (`referencePath`) - an order read off its answer, so every frame teaches one. A character
/// that is DOWN under a reference that stands - it fell, or began its episode lying - is told to RISE, whatever its
/// reference goes on doing: at play, too, a fallen character's order is to rise before it is the user's.
pub fn referenceOrder(
    fleet: *const track.Fleet,
    character: usize,
    rule: BlockRule,
    book: OrderBook,
    given: OrderGiven,
) Order {
    var order: Order = .{};
    if (given.style) {
        const clip_index: usize = fleet.clip_of[character];
        order.style = book.styleOf(fleet.clips[clip_index], fleet.frame[character]);
        const reference_root: rbt.Pose = fleet.referenceRootAt(clip_index, fleet.clockOf(character));
        const level: f32 = fleet.levels[character];
        const root_height: f32 = fleet.data[character].body_positions[fleet.root][2] - level;
        const is_down: bool = root_height < down_share * (reference_root.pos[2] - level);
        if (is_down and order.style != null) {
            order.style = .rise;
        }
    }
    if (given.path) {
        order.path = referencePath(fleet, character, rule);
    }
    return order;
}

/// HOW A TAKE THAT FALLS AND RISES IS LABELLED (`floorStylesInto`), by its head's height: STANDING at `standing_share`
/// of its highest or more; a stretch below it that reaches `down_share` or less is a visit to the FLOOR - one that does
/// not, a crouch or a deep step, stays travel. The rise begins `rise_lead_seconds` before the head last leaves its
/// lowest: long enough that a body told to rise is shown rising within a second, not lying on. The fall is the
/// floor's from `fall_lead_seconds` before the head goes down.
pub const FloorLabels = struct {
    standing_share: f32 = 0.8,
    down_share: f32 = 0.5,
    low_margin: f32 = 0.05,
    rise_lead_seconds: f32 = 1,
    fall_lead_seconds: f32 = 0.4,
};

/// THE STYLES OF A TAKE THAT FALLS AND RISES, a label a frame from its head's heights (`FloorLabels`): travel on its
/// feet; the floor from a fall's beginning; rise from the end of each lie to standing again. A take that ends down
/// ends on the floor.
pub fn floorStylesInto(
    rule: FloorLabels,
    head_heights: []const f32,
    frame_seconds: f32,
    out: []Style,
) void {
    assertf(out.len == head_heights.len, @src(), "{d} labels for {d} frames", .{ out.len, head_heights.len });
    @memset(out, .travel);
    var highest: f32 = 0;
    for (head_heights) |height| {
        highest = @max(highest, height);
    }
    const standing_height: f32 = rule.standing_share * highest;
    const rise_lead: usize = @round(rule.rise_lead_seconds / frame_seconds);
    const fall_lead: usize = @round(rule.fall_lead_seconds / frame_seconds);
    var frame: usize = 0;
    while (frame < head_heights.len) {
        if (head_heights[frame] >= standing_height) {
            frame += 1;
            continue;
        }
        // A stretch off its feet, [first, end), and the last frame its head is at its lowest.
        const first: usize = frame;
        var end: usize = first;
        var lowest: f32 = highest;
        while (end < head_heights.len and head_heights[end] < standing_height) : (end += 1) {
            lowest = @min(lowest, head_heights[end]);
        }
        frame = end;
        const visits_the_floor: bool = lowest <= rule.down_share * highest;
        if (!visits_the_floor) {
            continue;
        }
        var last_low: usize = first;
        for (first..end) |low_frame| {
            if (head_heights[low_frame] <= lowest + rule.low_margin) {
                last_low = low_frame;
            }
        }
        const stands_again: bool = end < head_heights.len;
        const rise_from: usize = if (stands_again) @max(first, last_low -| rise_lead) else end;
        @memset(out[first -| fall_lead..rise_from], .floor);
        @memset(out[rise_from..end], .rise);
    }
}

/// WHERE A STICK LEADS (a page's, and the steering judge's): the velocity asked, taken up over `velocity_seconds` as a
/// body takes it up, and the way faced turned toward it over `heading_seconds` - the path the character is then ordered
/// (`path`), from where it stands and faces now, so that no lag of the body's builds up in it.
pub const Steering = struct {
    /// The velocity the path begins at, in m/s along the floor of the world.
    velocity: Vec = splat(0),
    velocity_seconds: f32 = 0.25,
    heading_seconds: f32 = 0.3,
    /// A stick asking for less than this, in m/s, turns nobody: the way faced is kept.
    turns_from: f32 = 0.2,

    /// `seconds` on, `asked` m/s being asked.
    pub fn advance(steering: *Steering, asked: Vec, seconds: f32) void {
        const kept: f32 = exp(-seconds / steering.velocity_seconds);
        steering.velocity = asked + (steering.velocity - asked) * splat(kept);
    }

    /// The path over the next second from the place `place`, facing `heading_rad`, with `asked` m/s being asked;
    /// `decision_seconds` a decision.
    pub fn path(
        steering: Steering,
        place: Vec,
        heading_rad: f32,
        asked: Vec,
        decision_seconds: f32,
    ) Path {
        var led: Path = undefined;
        const asked_speed: f32 = @sqrt(asked[0] * asked[0] + asked[1] * asked[1]);
        const turns: bool = asked_speed >= steering.turns_from;
        const turn_rad: f32 = if (turns) wrapAngleRad(atan2Rad(asked[1], asked[0]) - heading_rad) else 0;
        for (&led, path_times) |*point, decisions_ahead| {
            const seconds: f32 = _f32(decisions_ahead) * decision_seconds;
            const velocity_kept: f32 = exp(-seconds / steering.velocity_seconds);
            const heading_kept: f32 = exp(-seconds / steering.heading_seconds);
            const taken_up: Vec = splat(steering.velocity_seconds * (1 - velocity_kept));
            const moved: Vec = asked * splat(seconds) + (steering.velocity - asked) * taken_up;
            const reached: Vec = place + moved;
            point.* = .{
                .place = vec(reached[0], reached[1], 0),
                .heading_rad = heading_rad + turn_rad * (1 - heading_kept),
            };
        }
        return led;
    }
};

// =============================================================================
// THE INPUT (robotgpu_plan.md v10's 4.5): what gameplay asks of the character, and the path its own body has behind it
// =============================================================================

/// The input's numbers in the condition, after the sites': what is asked (`character_input.numbersInto`), the path
/// behind, its bit - 22.
pub const input_width: usize = character_input.number_count + path_width + 1;

/// WHAT A CONDITION TELLS AFTER ITS SITES: nothing more; the order (`orderInto`), which v9's policies read; the input
/// (`inputInto`), v10's; or the input and then the ground before him (`groundInto`), for who walks on more than a
/// floor.
pub const AfterSites = enum {
    nothing,
    order,
    input,
    input_on_ground,

    /// How many numbers it takes.
    pub fn width(told: AfterSites) usize {
        return switch (told) {
            .nothing => 0,
            .order => order_width,
            .input => input_width,
            .input_on_ground => input_width + robot_ground.look_width,
        };
    }

    /// Whether the input is told, with the ground or without.
    pub fn readsInput(told: AfterSites) bool {
        return told == .input or told == .input_on_ground;
    }

    /// How a fleet reads a heading for a policy told this: untilted for the input's, flattened for every other, as
    /// they were trained.
    fn heading(told: AfterSites) track.Heading {
        return if (told.readsInput()) .untilted else .flattened;
    }

    /// `base` AS THE OPTIONS OF THE FLEET A POLICY TOLD THIS IS TRAINED, JUDGED OR PLAYED ON: its heading, and the path
    /// behind each character kept where the policy reads one.
    pub fn fleetOptions(told: AfterSites, base: track.Fleet.Options) track.Fleet.Options {
        var options: track.Fleet.Options = base;
        options.heading = told.heading();
        options.keeps_path = told.readsInput();
        return options;
    }

    /// Whether a fleet of `options` is one for a policy told this (`fleetOptions`).
    pub fn fitsFleet(told: AfterSites, options: track.Fleet.Options) bool {
        const has_path: bool = options.keeps_path or !told.readsInput();
        return has_path and options.heading == told.heading();
    }
};

/// The condition's width: the sites' (`conditionWidth`), then `told`'s.
pub fn toldConditionWidth(times_ahead: []const u32, told: AfterSites) usize {
    return conditionWidth(times_ahead) + told.width();
}

/// WHAT A CONDITION OF `condition_width` NUMBERS TELLS AFTER ITS SITES: a policy's file keeps its condition's width,
/// and no two of the kinds are as wide. Null: no condition is so wide.
pub fn afterSitesOf(condition_width: usize, times_ahead: []const u32) ?AfterSites {
    for ([_]AfterSites{ .nothing, .order, .input, .input_on_ground }) |told| {
        if (condition_width == toldConditionWidth(times_ahead, told)) {
            return told;
        }
    }
    return null;
}

/// A DIRECTION OF THE ROBOT's WORLD, z up, IN THE GAME's, y up, where an input's directions are: a quarter turn about
/// x, the one Geno's captures were stood up by (`robot_geno.y_up_to_z_up`) undone.
pub fn toGameWorld(direction: Vec) Vec {
    return vec(direction[0], direction[2], -direction[1]);
}

/// A direction of the game's world in the robot's (`toGameWorld` undone).
pub fn toRobotWorld(direction: Vec) Vec {
    return vec(direction[0], -direction[2], direction[1]);
}

/// WHAT WAS ASKED AT EVERY FRAME, clip by clip: `inputs[i]` holds an input a frame of `clips[i]`, the one that played
/// it. A clip is looked for at the fleet's own index first - a stream has hundreds, a slot a character - and then by
/// itself, so that a judge's fleet of one clip reads what the fleet that trains on all of them reads. Borrowed: whoever
/// writes a slot's frames again, between two rounds, writes their inputs with them.
pub const InputBook = struct {
    clips: []const *const dance.Clip = &.{},
    inputs: []const []const CharacterInput = &.{},

    /// The inputs of `clip`, clip `clip_index` of its fleet - or null, a clip the book does not hold.
    fn ofClip(
        book: InputBook,
        clip_index: usize,
        clip: *const dance.Clip,
    ) ?[]const CharacterInput {
        const is_at_its_index: bool = clip_index < book.clips.len and book.clips[clip_index] == clip;
        if (is_at_its_index) {
            return book.inputs[clip_index];
        }
        for (book.clips, book.inputs) |held, inputs| {
            if (held == clip) {
                return inputs;
            }
        }
        return null;
    }

    /// WHETHER THE BOOK HOLDS EVERY CLIP OF `fleet`, an input a frame: what a fleet acted under its reference's inputs
    /// must have (`referenceInput`).
    pub fn holdsClipsOf(book: InputBook, fleet: *const track.Fleet) bool {
        for (fleet.clips, 0..) |clip, clip_index| {
            const inputs: []const CharacterInput = book.ofClip(clip_index, clip) orelse return false;
            if (inputs.len != clip.frame_count) {
                return false;
            }
        }
        return true;
    }
};

/// `input` as the motion it played answers it once placed: its two directions turned with the motion.
fn placedInput(input: CharacterInput, placement: rbt.ReferencePlacement) CharacterInput {
    var placed: CharacterInput = input;
    placed.velocity = toGameWorld(placement.placeDirection(toRobotWorld(input.velocity)));
    if (input.aim_direction) |aim| {
        placed.aim_direction = toGameWorld(placement.placeDirection(toRobotWorld(aim)));
    }
    return placed;
}

/// The input that played the frame where character `character`'s reference will be `steps_ahead` physics steps from
/// now, turned with its reference.
fn inputAhead(
    fleet: *const track.Fleet,
    character: usize,
    steps_ahead: u32,
    book: InputBook,
) CharacterInput {
    const clock: rbt.ReferenceClock = fleet.clockAhead(character, steps_ahead);
    const clip_index: usize = fleet.clip_of[character];
    const clip: *const dance.Clip = fleet.clips[clip_index];
    const held_inputs: ?[]const CharacterInput = book.ofClip(clip_index, clip);
    const is_held: bool = held_inputs != null;
    assertf(is_held, @src(), "clip {d} has no inputs: none of the book's {d}", .{ clip_index, book.clips.len });
    const inputs: []const CharacterInput = held_inputs.?;
    const last_frame: u32 = @intCast(clip.frame_count - 1);
    const frame: u32 = clock.head.clipTime(last_frame).frame;
    return placedInput(inputs[frame], clock.placement);
}

/// THE INPUT CHARACTER `character`'s REFERENCE ANSWERS, for a chunk that begins now. Told no site, the input that plays
/// the reference's next frame. Told some (`gives_sites`), the one that played the frame they show, `times_ahead`'s
/// first - as at play, where motion matching runs that far ahead of the body that follows it. A reference turned about
/// the vertical (`rbt.ReferencePlacement`) answers its input turned with it.
pub fn referenceInput(
    fleet: *const track.Fleet,
    character: usize,
    rule: BlockRule,
    times_ahead: []const u32,
    book: InputBook,
    gives_sites: bool,
) CharacterInput {
    const steps_ahead: u32 = if (gives_sites) times_ahead[0] * rule.decision_steps else 1;
    return inputAhead(fleet, character, steps_ahead, book);
}

/// THE PATH BEHIND CHARACTER `character`: where its own body was `path_times` decisions ago, wherever its reference
/// stood (`track.Fleet.placeBehind`) - or null, its episode too young for the farthest.
pub fn pathBehind(fleet: *const track.Fleet, character: usize) ?Path {
    var path: Path = undefined;
    for (&path, path_times) |*point, decisions_ago| {
        const behind: track.PlaceBehind = fleet.placeBehind(character, decisions_ago) orelse return null;
        point.* = .{ .place = behind.place, .heading_rad = behind.heading_rad };
    }
    return path;
}

/// THE INPUT AS THE POLICY READS IT, into `out` (`input_width`), seen from the character's heading frame `frame`
/// (`headingFrame`) - one function in training, for the judge and at play:
///
///     [ what is asked: 9 (`character_input.numbersInto`) | the path behind: 12 (`pathInto`) | 1 where one is given ]
///
/// What is asked is always there; a path that is not given is zeros.
pub fn inputInto(input: CharacterInput, behind: ?Path, frame: rbt.Pose, out: []f32) void {
    assertf(out.len == input_width, @src(), "inputInto: {d} numbers, want {d}", .{ out.len, input_width });
    @memset(out, 0);
    const asked_width: usize = character_input.number_count;
    const forward: Vec = toGameWorld(rotate(frame.rot, vec(1, 0, 0)));
    character_input.numbersInto(input, forward, out[0..asked_width]);
    if (behind) |path| {
        pathInto(path, frame, out[asked_width..][0..path_width]);
        out[asked_width + path_width] = 1;
    }
}

/// THE GROUND AS CHARACTER `character` SEES IT, into `out` (`robot_ground.look_width` numbers), after the input in the
/// condition of a policy told `.input_on_ground`: from his heading frame `frame`, over the level his heights are read
/// from (`track.Fleet.levels`). On a floor, zeros.
pub fn groundInto(
    fleet: *const track.Fleet,
    character: usize,
    frame: rbt.Pose,
    out: []f32,
) void {
    robot_ground.lookInto(fleet.groundOf(character), frame, fleet.levels[character], out);
}

/// The time a plain clip's velocity is averaged over (`inputsOfClip`): about half a step, so that what is asked is
/// where the body goes, not how its hips sway.
const asked_velocity_seconds: f32 = 0.25;

/// THE INPUTS A PLAIN CLIP ANSWERS, one a frame, for a take that no player made: at each frame the velocity of its root
/// along the ground, averaged over `asked_velocity_seconds` about the frame, the way its root heads there whatever its
/// tilt (`track.untiltedHeadingRad`), and `action`. The clip need not be one of `fleet`'s, whose model it is a motion
/// of. Memory: `gpa`'s, the caller's.
pub fn inputsOfClip(
    gpa: Allocator,
    fleet: *const track.Fleet,
    clip: *const dance.Clip,
    action: CharacterInput.Action,
) ![]CharacterInput {
    const inputs: []CharacterInput = try gpa.alloc(CharacterInput, clip.frame_count);
    errdefer gpa.free(inputs);
    const places: []Vec = try gpa.alloc(Vec, clip.frame_count);
    defer gpa.free(places);
    var data: rbt.Data = try .init(gpa, fleet.m);
    defer data.deinit();
    var state: track.State = try .init(gpa, fleet.m.body_count);
    defer state.deinit(gpa);
    for (inputs, places, 0..) |*input, *place, frame| {
        fleet.referenceStateInto(clip, @intCast(frame), &data, &state);
        const root: rbt.Pose = bodyPose(state, fleet.root);
        const heading_rad: f32 = track.untiltedHeadingRad(root.rot, fleet.root_facing, fleet.root_up);
        place.* = vec(root.pos[0], root.pos[1], 0);
        input.* = .{
            .aim_direction = toGameWorld(vec(@cos(heading_rad), @sin(heading_rad), 0)),
            .action = action,
        };
    }
    const rounded_frames: usize = @round(0.5 * asked_velocity_seconds / clip.frame_time);
    const frames_each_way: usize = @max(rounded_frames, 1);
    for (inputs, 0..) |*input, frame| {
        const first: usize = frame -| frames_each_way;
        const last: usize = @min(frame + frames_each_way, clip.frame_count - 1);
        const seconds: f32 = _f32(last - first) * clip.frame_time;
        input.velocity = toGameWorld((places[last] - places[first]) / splat(seconds));
    }
    return inputs;
}

/// WHETHER A RUN's POLICY READS THE INPUT, and in how many of its windows a character is told the path behind it as
/// well: the rest of the time it learns to do without. What is asked is told in every one - and where it `sees_ground`,
/// the ground before it (`AfterSites.input_on_ground`).
pub const InputDraw = struct {
    enabled: bool = false,
    path_behind: f32 = 0.5,
    sees_ground: bool = false,
};

// =============================================================================
// THE CHUNK POLICY's ROW (5.3, F1, F2): what the policy reads at a chunk's first decision, and the window's draws
// =============================================================================

/// The numbers one flow time is read as (`zn.flowTimeFeatures`): three frequencies, a sine and a cosine each - the
/// toy's width (zimrrl's DynaFlow `time_feature_width`).
pub const time_feature_width: usize = 6;

/// THE FLOW TIME FROM WHICH A DECISION IS TRACKING's (4.11): where `zn.FlowTimeDraw`'s tracking share begins, and
/// below the judge's t0 (0.99).
pub const tracking_regime_from: f32 = 0.95;

/// HIS LEADER's OWN POSE UNDER THE POLICY's CHOICE (robotgpu_plan.md v10's 4.26): how much of it, by the flow time.
/// Near the motion's end of the flow a chunk is his leader's own, handed to him to follow. Of the bodies he is shown, a
/// policy commanding by pose has to make the joints' angles again, every pose a lesson of its own; and through the
/// decision's filter it has to choose four times the way still to go. With his leader's pose under his choice he adds a
/// few degrees to it, as a tracker does, which learned in a sixth of the rounds (N14-2). Near the noise the motion is
/// his own to make, and nothing is under his choice. The default never leans.
pub const Lean = struct {
    /// The flow time up to which a choice stands alone.
    from: f32 = 1,
    /// The flow time from which the whole of his leader's pose is under it.
    whole_from: f32 = 1,

    /// WHILE HE FOLLOWS: none of it up to 0.9, which no look of a motion made from noise reaches (the last of five is
    /// at 0.8), and all of it where the tracking regime begins.
    pub const while_following: Lean = .{ .from = 0.9, .whole_from = tracking_regime_from };

    /// Whether some flow time has any of it.
    pub fn isOn(lean: Lean) bool {
        return lean.from < 1;
    }

    /// Whether the two times are a lean's: the one before the other, or both 1, which is never.
    pub fn isUsable(lean: Lean) bool {
        const is_off: bool = lean.from == 1 and lean.whole_from == 1;
        const opens_along_a_line: bool = lean.from >= 0 and lean.from < lean.whole_from and lean.whole_from <= 1;
        return is_off or opens_along_a_line;
    }

    /// THE SHARE OF HIS LEADER's POSE UNDER A CHOICE made at flow time `time`: along the line between the two times.
    pub fn weightAt(lean: Lean, time: f32) f32 {
        if (time <= lean.from) {
            return 0;
        }
        if (time >= lean.whole_from) {
            return 1;
        }
        return (time - lean.from) / (lean.whole_from - lean.from);
    }
};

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
    /// The condition's numbers (`toldConditionWidth`).
    condition_width: usize,
    /// A decision's choice (`track.actionWidth`); the action before has as many.
    action_width: usize,
    /// How much of his leader's own pose is under the choices, by the flow time: no part of the row.
    lean: Lean = .{},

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

/// CHARACTER `character`'s LEADER's POSE `steps_on` PHYSICS STEPS ON, AS A COMMAND: what holds each joint where his
/// leader will have it (`rbt.poseCommandsOf`), into `out_commands`, a number per actuated dof. The pose is made in
/// `scratch`'s reference.
fn leaderCommandsInto(
    fleet: *const track.Fleet,
    character: usize,
    steps_on: u32,
    scratch: BlockScratch,
    out_commands: []f32,
) void {
    const clip: *const dance.Clip = fleet.clips[fleet.clip_of[character]];
    const clock: rbt.ReferenceClock = fleet.clockAhead(character, steps_on);
    fleet.referenceOfClock(clip, clock, scratch.reference);
    const pose: []const f32 = scratch.reference.data.joint_positions;
    rbt.poseCommandsOf(fleet.m, fleet.rotation_boxes, fleet.options.action_scale, pose, out_commands);
}

/// WHAT IS UNDER THE CHOICES OF A CHUNK, character `character`'s, commanded by pose: `weight` of his leader's own pose
/// (`Lean.weightAt`), decision by decision into `out_lean` (`ChunkLayout.outputWidth`), added to what the policy
/// answers. With P_j his leader's pose j decisions on as a command (`rbt.poseCommandsOf`), and s the share of the way
/// to a choice that the decision's filter goes (`filter`, `track.DecisionShares.offsets`):
///
///     lean_j  = P_j + (1 - s) / s (P_j - P_(j-1))
///     given_j = s (answer_j + lean_j) + (1 - s) given_(j-1)
///             = P_j + s answer_j + (1 - s) (given_(j-1) - P_(j-1))
///
/// The filter then blends what he adds to his leader's pose, and the pose passes whole and on time, as it does under a
/// tracker's offsets. The limbs' stiffnesses, of which a leader has none, get nothing. The fleet is only read;
/// `scratch` is written, its features the pose of the decision before.
pub fn leanInto(
    fleet: *const track.Fleet,
    character: usize,
    rule: BlockRule,
    layout: ChunkLayout,
    filter: f32,
    weight: f32,
    scratch: BlockScratch,
    out_lean: []f32,
) void {
    const joint_numbers: usize = rbt.actionSize(fleet.m);
    const sizes_fit: bool = out_lean.len == layout.outputWidth() and layout.action_width >= joint_numbers and
        scratch.raw_features.len >= joint_numbers;
    assertf(sizes_fit and filter > 0, @src(), "a lean of {d} numbers under {d} choices, {d} joints' numbers, their " ++
        "filter's share {d}", .{ out_lean.len, layout.decisions, joint_numbers, filter });
    @memset(out_lean, 0);
    if (weight == 0) {
        return;
    }
    const pose_before: []f32 = scratch.raw_features[0..joint_numbers];
    leaderCommandsInto(fleet, character, 0, scratch, pose_before);
    const lead: f32 = (1 - filter) / filter;
    for (0..layout.decisions) |decision| {
        const lean: []f32 = out_lean[decision * layout.action_width ..][0..joint_numbers];
        const decisions_on: u32 = @intCast(decision + 1);
        leaderCommandsInto(fleet, character, decisions_on * rule.decision_steps, scratch, lean);
        for (lean, pose_before) |*number, *before| {
            const pose: f32 = number.*;
            number.* = weight * (pose + lead * (pose - before.*));
            before.* = pose;
        }
    }
}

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
    /// Whether the policy reads orders, and how often each part of one is given (`OrderDraw`).
    order_draw: OrderDraw = .{},
    /// Whether the policy reads the input, and how often the path behind is given with it (`InputDraw`). Not with
    /// orders: a condition tells one thing after its sites.
    input_draw: InputDraw = .{},
    /// Whether each chunk of a window draws a flow time of its own (`chunkFlowTime`), in place of the window's one
    /// that its chunks share (5.4, the paper's): each chunk then trains at a noise of its own, as each is sampled.
    time_per_chunk: bool = false,
    /// HE IS TRAINED TO SAVE HIMSELF AS HE DOES AT PLAY (`robot_stream.Together.saves_himself_apart_metres`): a chunk
    /// that begins with his pose farther than this from his reference's - both hips put together, the root mean square
    /// over the bodies, in metres - draws its flow time from the whole range, as a chunk is made from noise, whatever
    /// share of the others is tracking's. Infinite: none does. With `time_per_chunk`.
    saves_himself_apart_metres: f32 = inf(f32),

    /// The streams of a window's draws, one a kind.
    pub const Stream = enum(u32) { flow_time, mask, noise, order, path_behind };

    /// What the policy's condition tells after its sites.
    pub fn afterSites(rule: WindowDraw) AfterSites {
        const reads_one_at_most: bool = !(rule.order_draw.enabled and rule.input_draw.enabled);
        assertf(reads_one_at_most, @src(), "a policy that reads orders and the input both", .{});
        if (rule.order_draw.enabled) {
            return .order;
        }
        if (!rule.input_draw.enabled) {
            return .nothing;
        }
        return if (rule.input_draw.sees_ground) .input_on_ground else .input;
    }

    /// WHETHER THE POLICY LEARNS TO FOLLOW WHAT IT IS HANDED: most of its flow times tracking's, and most of its
    /// windows told every site. It is played so behind a leader. One handed less follows better from noise, as it
    /// plays alone (`robot_lab.ChunkShow.followingSettings`).
    pub fn isHandedItsMotion(rule: WindowDraw) bool {
        const half: f32 = 0.5;
        const tracking_share: f32 = switch (rule.time_draw) {
            .tracking_share => |tracking| tracking.share,
            .uniform, .logit_normal => 0,
        };
        return tracking_share > half and rule.mask_draw.every_given > half;
    }

    /// The generator of window `window`'s draws of kind `stream`.
    fn streamOf(rng: zn.Rng, stream: Stream, window: u32) zn.Rng {
        return rng.split(@backingInt(stream)).split(window);
    }

    /// Character `character`'s flow time in window `window`.
    pub fn flowTime(rule: WindowDraw, rng: zn.Rng, window: u32, character: u32) f32 {
        return rule.time_draw.draw(streamOf(rng, .flow_time, window), character);
    }

    /// Whether a chunk that begins with his pose `apart_metres` from his reference's is one in which he saves himself.
    pub fn savesHimself(rule: WindowDraw, apart_metres: f32) bool {
        return apart_metres > rule.saves_himself_apart_metres;
    }

    /// Character `character`'s flow time for its chunk `chunk` of window `window` (`time_per_chunk`), in which he may
    /// save himself: a stream of the character's own in the window's, its chunks' counters.
    pub fn chunkFlowTime(
        rule: WindowDraw,
        rng: zn.Rng,
        window: u32,
        character: u32,
        chunk: u32,
        saves_himself: bool,
    ) f32 {
        const whole_range: zn.FlowTimeDraw(f32) = .uniform;
        const time_draw: zn.FlowTimeDraw(f32) = if (saves_himself) whole_range else rule.time_draw;
        return time_draw.draw(streamOf(rng, .flow_time, window).split(character), chunk);
    }

    /// Character `character`'s condition mask in window `window`.
    pub fn siteMask(rule: WindowDraw, rng: zn.Rng, window: u32, character: u32) SiteMask {
        return rule.mask_draw.draw(streamOf(rng, .mask, window), character);
    }

    /// Which parts of its reference's order character `character` is given in window `window`.
    pub fn orderGiven(
        rule: WindowDraw,
        rng: zn.Rng,
        window: u32,
        character: u32,
    ) OrderGiven {
        return rule.order_draw.draw(streamOf(rng, .order, window), character);
    }

    /// Whether character `character` is told the path behind it in window `window`.
    pub fn pathBehindGiven(
        rule: WindowDraw,
        rng: zn.Rng,
        window: u32,
        character: u32,
    ) bool {
        const drawn: f32 = streamOf(rng, .path_behind, window).unitFloat(f32, character);
        return rule.input_draw.enabled and drawn < rule.input_draw.path_behind;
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
            // Wrapping: the same counters wherever they fit, a repeat of the stream instead of a panic past 2^32 - a
            // lab's session at best of N draws N noises a chunk.
            const counter: u32 = chunk *% chunk_width +% _u32(offset);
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
///
/// l HOLDS THE AUX TERMS (`AuxWeights`): the state's two - the world positions against the reference where the
/// decision ended (the fleet's own, evaluated there before the measure), the feet's slip - go back to the joints with
/// the squared term (`squaredTermOfState`); the choice's rate, between the choice the step takes and the one before
/// it in the episode (`choose`, `forget`), is counted in T here but its gradient is the choices' own, which the walk
/// back cannot carry: the learner adds it after (`addRateGradients`). What his body spends is summed at every physics
/// step (`track.Fleet.body_efforts`) and counted in T here; its gradient is the walk back's, at every physics step
/// again, by the price the learner's window is given (`effortPrice`).
///
/// A CHUNK AIMED AT A TARGET OF ITS OWN (`aimAtOwnTarget`; robotgpu_plan.md v9's F2b) - a shortcut's X1*, the
/// policy's own best generation: its X_1 is that target's blocks, and its world positions term aims where that target
/// puts the bodies, so that no part of its l pulls toward the reference. A chunk begun again aims at the reference.
///
/// THE FLOOR (`floor_terms`; section 9's guard). l has no bound, so beta - l goes below zero for a character far from
/// its reference - most often in the decisions before a fall - and a value to go below zero turns survival's weight
/// against living: the termination's slope then favours the earlier fall. Floored, what survival counts at a
/// decision is max(beta - l, 0), while l's own slope goes back whole: below the floor the decision's cost still
/// counts as far as the character lived - it is pulled to its reference as hard as before, and the error stays
/// squared where it is largest - but living it earns nothing and an earlier fall saves nothing. Under beta nothing
/// changes. Off in the bare terms, T = beta - l as written; the learner turns it on
/// (`robot_dynaflow_learner.Options.floor_terms`).
pub const ChunkTerms = struct {
    fleet: *const track.Fleet,
    rule: BlockRule,
    scratch: TermScratch,
    /// Each number's weight in a block (`SpaceWeights.perNumber`).
    number_weights: []const f32,
    /// The aux terms' weights, and what his body's effort costs by them (`AuxWeights.effortCost`).
    aux: AuxWeights,
    effort_cost: rbt.BodyEffort,
    /// beta: what a decision earns at no distance (5.5) - about what SuperMimic's total earns a tracked decision, so
    /// that a fall's price is what it was.
    beta: f32,
    /// H: the decisions of a chunk.
    decisions: usize,
    /// Whether survival counts a decision at zero where beta - l is below it (this struct's head).
    floor_terms: bool = false,
    /// What is asked at every frame of the references, for a hips' velocity aimed at it (`root_velocity_asked`).
    input_book: InputBook = .{},
    /// THE OBJECTIVE BY REGIME (robotgpu_plan.md v8, D20; `robot_dynaflow_learner.Objective.by_regime`): each
    /// character's decisions scored by N4a's kernels - SuperMimic's tracking total in the place of beta - l - while its
    /// chunk's flow time is the tracking regime's; the learner sets it as each chunk begins. All false: the chunk's
    /// terms alone. The choice's rate is counted either way, so its slope (`addRateGradients`) is every row's.
    scored_by_kernels: []bool,
    /// Whether the kernels count the reward's joint-limit penalty where they score (D16;
    /// `track.Fleet.trackingAtDecisionEnd`).
    kernels_count_joint_limit: bool = false,
    /// Each character's beta - l at the decision last measured, before any floor: what the round's measures read
    /// (`TermsRead`). And that l in its parts (`TermParts`) - only the choice's rate where the kernels scored it -
    /// which the learner reads of the chunks aimed at their own targets (`PartsRead`).
    earned: []f32,
    parts: []TermParts,
    /// Each character's X_1 (`decisions` blocks), the viewer its blocks are seen from, and its place in its chunk.
    targets: []f32,
    viewers: []rbt.Pose,
    places: []u32,
    /// A CHUNK AIMED AT A TARGET OF ITS OWN (`aimAtOwnTarget`): each character's flag - its world positions term aims
    /// at `aimed_positions`, not at the reference - and those positions, the body count for each of its chunk's
    /// `decisions` decisions.
    aims_own_positions: []bool,
    aimed_positions: []Vec,
    /// THE CHOICES THE RATE READS, the action's width a character each: its choice at the decision the step takes
    /// and at the one before (`choose`), and whether its episode holds them; and, kept at a window's start
    /// (`beginWindow`), the choice before the window's first decision - what the window's first rate pairs with.
    choices_now: []f32,
    choices_before: []f32,
    has_now: []bool,
    has_before: []bool,
    window_before: []f32,
    has_window_before: []bool,
    /// The rate's slope at one decision (`addRateGradients`): the action's width.
    rate_slope: []f32,

    /// Terms for every character of `fleet`, chunks of `decisions`, the squared term weighted by `weights` and the aux
    /// terms by `aux`. Memory: `arena`'s.
    pub fn init(
        arena: Allocator,
        fleet: *const track.Fleet,
        rule: BlockRule,
        weights: SpaceWeights,
        aux: AuxWeights,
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
        // No character has chosen yet.
        const has_choices: []bool = try arena.alloc(bool, 3 * characters);
        @memset(has_choices, false);
        const width: usize = fleet.action_width;
        const earned: []f32 = try arena.alloc(f32, characters);
        @memset(earned, 0);
        const parts: []TermParts = try arena.alloc(TermParts, characters);
        @memset(parts, .{});
        // No character scored by the kernels until a learner says so (`scored_by_kernels`), and no chunk aimed at a
        // target of its own (`aimAtOwnTarget`).
        const scored_by_kernels: []bool = try arena.alloc(bool, characters);
        @memset(scored_by_kernels, false);
        const aims_own_positions: []bool = try arena.alloc(bool, characters);
        @memset(aims_own_positions, false);
        const terms: ChunkTerms = .{
            .fleet = fleet,
            .rule = rule,
            .scratch = scratch,
            .number_weights = number_weights,
            .aux = aux,
            .effort_cost = aux.effortCost(fleet),
            .beta = beta,
            .decisions = decisions,
            .scored_by_kernels = scored_by_kernels,
            .earned = earned,
            .parts = parts,
            .targets = try arena.alloc(f32, characters * decisions * block_width),
            .viewers = try arena.alloc(rbt.Pose, characters),
            .places = places,
            .aims_own_positions = aims_own_positions,
            .aimed_positions = try arena.alloc(Vec, characters * decisions * m.body_count),
            .choices_now = try arena.alloc(f32, characters * width),
            .choices_before = try arena.alloc(f32, characters * width),
            .has_now = has_choices[0..characters],
            .has_before = has_choices[characters..][0..characters],
            .window_before = try arena.alloc(f32, characters * width),
            .has_window_before = has_choices[2 * characters ..][0..characters],
            .rate_slope = try arena.alloc(f32, width),
        };
        return terms;
    }

    /// WHAT A UNIT OF EACH OF A DECISION's EFFORT SUMS ADDS TO ITS T: for the window that these terms are walked
    /// back in (`gradient.Options.effort_price`).
    pub fn effortPrice(terms: *const ChunkTerms) rbt.BodyEffort {
        return terms.effort_cost.times(-1);
    }

    /// Character `character`'s row of `choices` (`choices_now`, `choices_before`, `window_before`).
    fn choiceOf(terms: *const ChunkTerms, choices: []f32, character: usize) []f32 {
        const width: usize = terms.rate_slope.len;
        return choices[character * width ..][0..width];
    }

    /// A WINDOW BEGINS: each character's choice at the decision before it kept, with whether its episode holds one -
    /// what the window's first rate pairs with, in its value and in its gradient (`addRateGradients`).
    pub fn beginWindow(terms: *ChunkTerms) void {
        @memcpy(terms.window_before, terms.choices_now);
        @memcpy(terms.has_window_before, terms.has_now);
    }

    /// CHARACTER `character` CHOSE `chosen` for the decision the next step takes: its choice before moved back - kept
    /// where its episode holds one - and `chosen` kept as the window keeps it (`gradient.Window.keepChoice`: a number
    /// not finite as zero).
    pub fn choose(terms: *ChunkTerms, character: usize, chosen: []const f32) void {
        const now: []f32 = terms.choiceOf(terms.choices_now, character);
        @memcpy(terms.choiceOf(terms.choices_before, character), now);
        terms.has_before[character] = terms.has_now[character];
        for (now, chosen) |*kept, number| {
            kept.* = if (isFinite(number)) number else 0;
        }
        terms.has_now[character] = true;
    }

    /// CHARACTER `character`'s EPISODE ENDED: its next choice is its new episode's first, with no rate before it.
    pub fn forget(terms: *ChunkTerms, character: usize) void {
        terms.has_now[character] = false;
    }

    /// THE CHOICE's RATE IN THE WINDOW's GRADIENTS, after its walk back (`gradient.Window.backward`) and before its
    /// clip (`makeTargets`). Each decision's T holds the rate from the choice before it (`measureOf`), but the rate's
    /// gradient is the choices' own: at each decision whose episode held a choice before it, the rate's slope
    /// (`choiceRate`) at the weight the walk back gave that decision's T (`gradient.Window.tracking_weights`: its
    /// survival and its discount) - taken from its choice, and given to the choice before where the window holds that
    /// one in the same piece (`gradient.Window.beginPieceAt`). The window's first decision pairs with the choice kept
    /// at its start (`beginWindow`).
    pub fn addRateGradients(terms: *ChunkTerms, window: *gradient.Window) void {
        const weight: f32 = terms.aux.choice_rate;
        if (weight == 0) {
            return;
        }
        const width: usize = window.sizes.action_width;
        for (0..window.sizes.characters) |character| {
            for (0..window.kept) |decision| {
                const row: usize = window.rowOf(decision, character);
                const has_before: bool = if (decision == 0)
                    terms.has_window_before[character]
                else
                    !window.ended[window.rowOf(decision - 1, character)];
                if (!has_before) {
                    continue;
                }
                const before: []const f32 = if (decision == 0)
                    terms.choiceOf(terms.window_before, character)
                else
                    window.records[window.rowOf(decision - 1, character)].chosen;
                _ = choiceRate(window.records[row].chosen, before, terms.rate_slope);
                const scale: f32 = weight * window.tracking_weights[row];
                for (window.gradients[row * width ..][0..width], terms.rate_slope) |*number, slope| {
                    number.* -= scale * slope;
                }
                const answers_before: bool = decision > 0 and !window.pieceStopsAt(decision - 1, character);
                if (answers_before) {
                    const row_before: usize = window.rowOf(decision - 1, character);
                    for (window.gradients[row_before * width ..][0..width], terms.rate_slope) |*number, slope| {
                        number.* += scale * slope;
                    }
                }
            }
        }
    }

    /// Character `character`'s X_1: `decisions` blocks.
    pub fn chunkOf(terms: *const ChunkTerms, character: usize) []f32 {
        const chunk_width: usize = terms.decisions * terms.number_weights.len;
        return terms.targets[character * chunk_width ..][0..chunk_width];
    }

    /// Character `character`'s aimed positions (`aimed_positions`): the body count for each of its chunk's decisions.
    pub fn aimedPositionsOf(terms: *const ChunkTerms, character: usize) []Vec {
        const chunk_positions: usize = terms.decisions * terms.fleet.m.body_count;
        return terms.aimed_positions[character * chunk_positions ..][0..chunk_positions];
    }

    /// CHARACTER `character` BEGINS A CHUNK where it stands: its viewer its root, its X_1 made from there
    /// (`targetChunk`) - the reference's, its world positions term aimed at the reference too - its place the chunk's
    /// first decision. The character must be forward-current.
    pub fn startChunk(terms: *ChunkTerms, character: usize) void {
        terms.startChunkIn(character, terms.scratch.block);
    }

    /// `startChunk` in a scratch of the caller's: every number it writes is the character's own, so characters may
    /// begin their chunks on several threads at once, a scratch each.
    pub fn startChunkIn(
        terms: *ChunkTerms,
        character: usize,
        scratch: BlockScratch,
    ) void {
        const fleet: *const track.Fleet = terms.fleet;
        // First of all: X_1 below, and every state the chunk's decisions end in, are read from this level.
        fleet.takeLevel(character);
        track.stateOf(fleet.m, &fleet.data[character], scratch.simulated);
        const viewer: rbt.Pose = bodyPose(scratch.simulated.*, fleet.root);
        terms.viewers[character] = viewer;
        terms.places[character] = 0;
        terms.aims_own_positions[character] = false;
        targetChunk(fleet, character, terms.rule, scratch, viewer, terms.chunkOf(character));
    }

    /// CHARACTER `character`'s CHUNK AIMED AT A TARGET OF ITS OWN (robotgpu_plan.md v9's F2b), after `startChunk`: a
    /// shortcut's X1* or the policy's own best generation (`robot_dynaflow_learner`) in the reference's place.
    /// `blocks` become its X_1, the squared term's target, and `positions` - where the target's decisions put the
    /// bodies in the world, the body count a decision - what its world positions term aims at: the whole of its l
    /// aims at the target, none of it at the reference.
    pub fn aimAtOwnTarget(
        terms: *ChunkTerms,
        character: usize,
        blocks: []const f32,
        positions: []const Vec,
    ) void {
        const chunk: []f32 = terms.chunkOf(character);
        const aimed: []Vec = terms.aimedPositionsOf(character);
        const sizes_match: bool = blocks.len == chunk.len and positions.len == aimed.len;
        assertf(sizes_match, @src(), "a chunk's own target: {d} numbers ({d} wanted), {d} positions ({d})", .{
            blocks.len,
            chunk.len,
            positions.len,
            aimed.len,
        });
        @memcpy(chunk, blocks);
        @memcpy(aimed, positions);
        terms.aims_own_positions[character] = true;
    }

    /// A decision taken: every character's place moved on.
    pub fn advance(terms: *ChunkTerms) void {
        for (terms.places) |*place| {
            place.* += 1;
        }
    }

    /// THE VELOCITY THAT CHARACTER `character`'s HIPS ARE PULLED TO at a decision's end, where its reference goes at
    /// `reference_velocity` (`AuxWeights.root_velocity_asked` and `root_velocity_free`), in the robot's world.
    fn aimedRootVelocity(
        terms: *const ChunkTerms,
        character: usize,
        reference_velocity: Vec,
    ) Vec {
        const asked_share: f32 = terms.aux.root_velocity_asked;
        if (asked_share == 0) {
            return reference_velocity;
        }
        const input: CharacterInput = inputAhead(terms.fleet, character, 0, terms.input_book);
        const asked_velocity: Vec = if (input.action == .move) toRobotWorld(input.velocity) else reference_velocity;
        // How much is missing over the floor, and what of it lies past the free play.
        const missing: Vec = asked_velocity - reference_velocity;
        const missing_speed: f32 = @sqrt(missing[0] * missing[0] + missing[1] * missing[1]);
        const free: f32 = terms.aux.root_velocity_free;
        const share_past_it: f32 = if (missing_speed > free) 1 - free / missing_speed else 0;
        return lerp(reference_velocity, asked_velocity, asked_share * share_past_it);
    }

    /// The measure the fleet's step calls at each character's decision's end (`track.StepRecording.tracking_measure`).
    pub fn measure(terms: *ChunkTerms) track.DecisionMeasure {
        const own_measure: track.DecisionMeasure = .{ .context = terms, .measureFn = measureOf };
        return own_measure;
    }

    /// T = beta - l for character `env` at its place in its chunk - at zero where it is below and the terms are
    /// floored (`floor_terms`) - and -dl into the two gradients, whole either way; beta - l itself kept (`earned`),
    /// and l in its parts (`parts`). A character scored by the kernels (`scored_by_kernels`, D20) earns SuperMimic's
    /// tracking total in beta - l's place, its slope in -dl's; the choice's rate and his body's effort are counted
    /// either way.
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
        // What the state it ends in earns: N4a's kernels in the tracking regime, where the objective is by regime; beta
        // less the chunk's squared term, its slope -dl, everywhere else.
        var earned_by_state: f32 = 0;
        var parts: TermParts = .{};
        if (terms.scored_by_kernels[env]) {
            earned_by_state = terms.fleet.trackingAtDecisionEnd(
                env,
                terms.scratch.adjoint,
                terms.kernels_count_joint_limit,
                out_positions,
                out_velocities,
            );
        } else {
            const block_width: usize = terms.number_weights.len;
            const target: []const f32 = terms.chunkOf(env)[place * block_width ..][0..block_width];
            // The bodies' world positions aimed at: a chunk's own target's where it has one (`aimAtOwnTarget`),
            // else the reference's where the decision ended - the fleet's own, evaluated for this character before
            // its measure.
            const body_count: usize = terms.fleet.m.body_count;
            const root: usize = terms.fleet.root;
            const reference: track.State = terms.fleet.reference.state;
            const aimed_velocity: Vec = terms.aimedRootVelocity(env, reference.velocities[root]);
            const aims_own_positions: bool = terms.aims_own_positions[env];
            const aimed_positions: []const Vec = if (aims_own_positions)
                terms.aimedPositionsOf(env)[place * body_count ..][0..body_count]
            else
                reference.positions;
            const state_aux: StateAux = .{
                .aimed_positions = aimed_positions,
                .root = root,
                .aimed_root_velocity = if (aims_own_positions) null else aimed_velocity,
                .feet = terms.fleet.contact_exempt,
                .weights = terms.aux,
            };
            parts = squaredTermOfState(
                terms.fleet,
                env,
                terms.rule,
                terms.scratch,
                terms.viewers[env],
                terms.number_weights,
                target,
                state_aux,
                out_positions,
                out_velocities,
            );
            for (out_positions) |*number| {
                number.* = -number.*;
            }
            for (out_velocities) |*number| {
                number.* = -number.*;
            }
            earned_by_state = terms.beta - parts.ofState();
        }
        // The choice's rate: its value here, its gradient the choices' (`addRateGradients`).
        if (terms.aux.choice_rate != 0 and terms.has_before[env]) {
            const now: []const f32 = terms.choiceOf(terms.choices_now, env);
            const before: []const f32 = terms.choiceOf(terms.choices_before, env);
            parts.choice_rate = terms.aux.choice_rate * choiceRate(now, before, null);
        }
        // What his body spent on the way: its value here, its gradient the walk back's (`effortPrice`).
        const spent: rbt.BodyEffort = terms.fleet.body_efforts[env];
        parts.torque = terms.effort_cost.torque_squares * spent.torque_squares;
        parts.power = terms.effort_cost.work * spent.work;
        parts.acceleration = terms.effort_cost.acceleration_squares * spent.acceleration_squares;
        parts.pull = terms.effort_cost.pull_squares * spent.pull_squares;
        const earned: f32 = earned_by_state - parts.ofDecision();
        terms.earned[env] = earned;
        terms.parts[env] = parts;
        // The floor: an `earned` that is not finite compares false, and goes out as it is.
        if (terms.floor_terms and earned < 0) {
            return 0;
        }
        return earned;
    }
};

/// A WINDOW's TERMS, READ APART (5.5; section 9's "the squared error under survival"). A round's mean T says little:
/// under U(0, 1) nineteen windows in twenty are generation's, and l has no bound - a character far from its
/// reference earns below zero, where survival's weight turns against living. This counts, over a window's played
/// decisions: those that earned below zero, and the largest l; and, apart, the decisions at a flow time of
/// `tracking_regime_from` or more - the regime the judge plays - with their l's sum. l is beta less what the decision
/// earned before any floor (`ChunkTerms.earned`), the choice's rate in it, as the round's line counts it. A T that is
/// not finite - a broken character's - is counted nowhere, as the window's mean leaves it out
/// (`gradient.finiteMeanOf`).
pub const TermsRead = struct {
    decisions: u32 = 0,
    distance_sum: f64 = 0,
    below_zero: u32 = 0,
    largest_distance: f32 = 0,
    tracking_decisions: u32 = 0,
    tracking_distance_sum: f64 = 0,

    /// One decision's `term` = `beta` - l, before any floor (`ChunkTerms.earned`), earned at the flow time
    /// `flow_time`.
    pub fn add(
        read: *TermsRead,
        term: f32,
        beta: f32,
        flow_time: f32,
    ) void {
        if (!isFinite(term)) {
            return;
        }
        const distance: f32 = beta - term;
        const wide_distance: f64 = distance;
        read.decisions += 1;
        read.distance_sum += wide_distance;
        read.below_zero += @intFromBool(term < 0);
        read.largest_distance = @max(read.largest_distance, distance);
        if (flow_time >= tracking_regime_from) {
            read.tracking_decisions += 1;
            read.tracking_distance_sum += wide_distance;
        }
    }

    /// The mean l of the decisions counted; 0 with none.
    pub fn meanDistance(read: TermsRead) f32 {
        if (read.decisions == 0) {
            return 0;
        }
        const mean: f64 = read.distance_sum / _f64(read.decisions);
        return @floatCast(mean);
    }

    /// The share of the decisions counted that earned below zero; 0 with none counted.
    pub fn belowZeroShare(read: TermsRead) f32 {
        if (read.decisions == 0) {
            return 0;
        }
        return _f32(read.below_zero) / _f32(read.decisions);
    }

    /// The mean l of tracking's decisions; null with none - a window none of whose chunks drew a tracking time.
    pub fn trackingDistance(read: TermsRead) ?f32 {
        if (read.tracking_decisions == 0) {
            return null;
        }
        const mean: f64 = read.tracking_distance_sum / _f64(read.tracking_decisions);
        return @floatCast(mean);
    }
};

/// l's PARTS OVER SOME DECISIONS (`TermParts`), summed in f64: what the round's lines say of the chunks that aim at the
/// reference, and of those aimed at their own targets (robotgpu_plan.md v9's F2b) - each part's mean, and so its share
/// of their l. A decision whose l is not finite - a broken character's - is counted nowhere, as `TermsRead` leaves it
/// out.
pub const PartsRead = struct {
    decisions: u32 = 0,
    squared_sum: f64 = 0,
    world_positions_sum: f64 = 0,
    root_velocity_sum: f64 = 0,
    feet_slip_sum: f64 = 0,
    choice_rate_sum: f64 = 0,
    torque_sum: f64 = 0,
    power_sum: f64 = 0,
    acceleration_sum: f64 = 0,
    pull_sum: f64 = 0,

    /// One decision's parts.
    pub fn add(read: *PartsRead, parts: TermParts) void {
        if (!isFinite(parts.total())) {
            return;
        }
        read.decisions += 1;
        read.squared_sum += parts.squared;
        read.world_positions_sum += parts.world_positions;
        read.root_velocity_sum += parts.root_velocity;
        read.feet_slip_sum += parts.feet_slip;
        read.choice_rate_sum += parts.choice_rate;
        read.torque_sum += parts.torque;
        read.power_sum += parts.power;
        read.acceleration_sum += parts.acceleration;
        read.pull_sum += parts.pull;
    }

    /// Each part's mean over the decisions counted; every part 0 with none.
    pub fn mean(read: PartsRead) TermParts {
        if (read.decisions == 0) {
            return .{};
        }
        const count: f64 = _f64(read.decisions);
        const means: TermParts = .{
            .squared = @floatCast(read.squared_sum / count),
            .world_positions = @floatCast(read.world_positions_sum / count),
            .root_velocity = @floatCast(read.root_velocity_sum / count),
            .feet_slip = @floatCast(read.feet_slip_sum / count),
            .choice_rate = @floatCast(read.choice_rate_sum / count),
            .torque = @floatCast(read.torque_sum / count),
            .power = @floatCast(read.power_sum / count),
            .acceleration = @floatCast(read.acceleration_sum / count),
            .pull = @floatCast(read.pull_sum / count),
        };
        return means;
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
    const count: f64 = _f64(bodies.len);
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
