//! robot_dynaflow_learner - DynaFlow+'s LEARNER ON THE CPU's FLEET (src/notes/dynaflow_plan.md: DF3's kit half, DF4's
//! chunked window). It holds now:
//!
//!     THE CHUNK POLICY (5.3, DF3)    `ChunkPolicy`: the network that reads a chunk's row and writes its H choices - a
//!                                    `kit_mlp.KitMlp` (two tanh layers and a linear head, as SuperTrack's policy),
//!                                    trained by the kit, on a device or its CPU twin, and acted by the host from a
//!                                    mirror of its weights, with a slow average beside them - what is judged (5.6);
//!                                    both kept as a file, which another policy starts from (`encodeFile`, `readFile`)
//!     THE LEARNER (5.4 to 5.6, DF4)  `Learner`: one round is a window acted in chunks, walked back, and regressed
//!                                    onto - below
//!     THE SAMPLER (5.8, F4, DF7)     `ChunkSampler`: a chunk's choices by K Euler steps of the flow from t0, each
//!                                    but the last a look-ahead on a copy of the character - tracking at t0 = 0.99
//!                                    in one step, generation from the noise in five
//!     THE ACTOR (5.8, DF8)           `ChunkActor`: the chunk policy as a `track.Actor` - each character's chunk
//!                                    drawn by the sampler at its first decision and played through the decision's
//!                                    filter - and its judgement, the judge's own (`ChunkActor.judge`)
//!
//! ONE ROUND OF THE LEARNER, in the order it happens:
//!
//!     the window      every character acts `window_chunks` chunks of H decisions. At a chunk's first decision
//!                     the policy reads the chunk's row (`robot_dynaflow.chunkRowInto`: X_t between the chunk's noise
//!                     and the reference's chunk X_1 at the window's flow time; the condition under the window's
//!                     mask; the state; the action before) and writes the chunk's H choices. Each decision plays its
//!                     choice - plus the exploration - through the decision's filter, and the fleet's own step
//!                     measures T = beta - l where the decision ends, l the squared term and the aux terms
//!                     (`robot_dynaflow.ChunkTerms`). A character whose episode ends begins a fresh chunk at its next
//!                     decision; every character begins one at the window's start
//!     the backward    N4a's (`robot_track_gradient.Window.backward`): each piece walked back through the simulator,
//!                     the objective's gradient in every choice; the choice's rate's own gradient added
//!                     (`ChunkTerms.addRateGradients`); the clip, and PODS's targets from the policy alone
//!                     (`makeTargets`) - in the choice's own space
//!     the regression  each chunk's row pulled toward its H targets - a decision the chunk did not play keeps the
//!                     policy's own output, which teaches nothing - by `regression_steps` steps of the kit, each on
//!                     rows drawn afresh from the window's chunks (`ChunkPolicy.regress`)
//!
//! THE POLICY ON THE KIT, ACTING ON THE HOST. The kit's mean-squared error and Adam train the network; acting, which
//! happens at every chunk of every character inside a window, reads the host's mirror (`ChunkPolicy.act`) - no device
//! round trip inside the window, as the resident's policy acts (`robot_track_resident.HostPolicy`). The host's forward
//! is the kit's own arithmetic: each layer's sum begins at its bias and adds its inputs in order (`zn_mlp.dense_fwd`),
//! its activation the kernel's own (`activate`).
//!
//! BESIDE THE RESIDENT, NOT IN IT (5.13): the resident is shared with another plan's session and holds every mode of
//! SuperTrack's learner; this learner is new code in a new file, reading the fleet, N4a's window and the kit.

const std = @import("std");
const zm = @import("zm");
const zn = @import("zn");
const rbt = @import("robot");
const kit_mlp = @import("kit_mlp.zig");
const compute_host = @import("compute_host.zig");
const track = @import("robot_track.zig");
const gradient = @import("robot_track_gradient.zig");
const dynaflow = @import("robot_dynaflow.zig");
const dance = @import("robot_dance.zig");
const resident = @import("robot_track_resident.zig");
const robot_critic = @import("robot_critic.zig");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const Random = std.Random;
const NetworkFile = kit_mlp.NetworkFile;
const assertf = zm.assertf;
const isFinite = zm.isFinite;
const _f32 = zm._f32;
const _f64 = zm._f64;
const sqrt = zm.sqrt;
const xPredictionStep = zn.xPredictionStep;
const polyakWarmDecay = zm.polyakWarmDecay;
const _u32 = zm._u32;

/// THE CHUNK POLICY's OPTIMISER STEP: Adam's second moment's decay, and the form - the kit's plain Adam (null, DF3's
/// first form), or N4a's policy's (`kit_mlp.ClippedMlp`: the gradient's whole length bounded, then each number, Muon on
/// the hidden-to-hidden matrix where asked). The trainer gives it N4a's own numbers, read from the recipe as N4a reads
/// them (`robot_dynaflow_trainer.Shared`), so the two learners' regressions differ only in what they regress.
pub const PolicyStep = struct {
    beta2: f32 = 0.999,
    clipped: ?kit_mlp.ClippedMlp = null,
};

/// HOW THE CHUNK POLICY IS MADE AND TRAINED (`ChunkPolicy`): its hidden layers' width - two of them, as SuperTrack's
/// policy (N4a's CPU nights: 512) - the regression's rows a step, which are also the most rows the kit's forward reads
/// at once; Adam's rate; how large its head starts (`kit_mlp.Spec.output_scale`: small, so a fresh policy asks little
/// of the servo); the slow average's keep, after each round's regression (0: the trained weights themselves), or N4a's
/// warm-up of it (`average_warm_decay`); the seed of its first weights; and how its optimiser steps (`PolicyStep`).
pub const PolicySettings = struct {
    hidden: u32 = 512,
    rows: u32 = 1024,
    rate: f32 = 3.0e-4,
    output_scale: f32 = 0.01,
    average_keep: f32 = 0.9,
    /// N4a's WARMED-UP AVERAGE (`zm.polyakWarmDecay`, the resident's `followPolicyAverage`), when above 0: the decay
    /// of one update, warmed - min(this, (1 + n) / (10 + n)) at the n-th - and a round's keep the product of its
    /// updates' own, in place of `average_keep`. The average then forgets the untrained start within a few rounds, as
    /// N4a's does, where a constant keep of 0.995 an update still holds 15% of it after 48 rounds of 8. 0: none.
    average_warm_decay: f32 = 0,
    seed: u64 = 2612,
    step: PolicyStep = .{},
};

/// THE CHUNK POLICY (5.3, DF3): [the chunk's row, `dynaflow.ChunkLayout.inputWidth`] -> [H choices,
/// `ChunkLayout.outputWidth`], a `kit_mlp.KitMlp` of two tanh layers and a linear head on `pipe`. Trained on the kit
/// (`regress`); acted on the host from the mirror of its weights (`act`), or from their slow average - what the judge
/// reads (5.6). Generic over the kit's kernel module, as `KitMlp` is.
pub fn ChunkPolicy(comptime M: type) type {
    return struct {
        const Self = @This();
        const Network = kit_mlp.KitMlp(M);
        const Pipe = compute_host.Compute(M);

        /// The policy's file's two blocks (`encodeFile`): the trained weights, and their slow average.
        pub const trained_block: []const u8 = "chunk_policy";
        pub const average_block: []const u8 = "chunk_policy_average";

        network: *Network,
        layout: dynaflow.ChunkLayout,
        settings: PolicySettings,
        /// The trained weights as the host last saw them (`regress`), and their slow average: every layer's W,
        /// [in][out], then its bias, end to end - the kit's own order.
        mirror: []f32,
        average: []f32,
        /// The layers' widths, the input's first and the head's last; and two rows of the widest, the host forward's.
        widths: [4]u32,
        scratch: [2][]f32,
        gpa: Allocator,
        /// The updates the average has followed: the kit's steps (`KitMlp.adam_step`) when it last followed.
        averaged_updates: u32 = 0,
        /// Whether the average came from a file (`readFile`): warm already, each update keeps the steady decay
        /// (`PolicySettings.average_warm_decay`) - a warm-up begun again would trade it for the live weights in a
        /// round.
        average_is_warm: bool = false,
        /// THE UPDATES THE POLICY HAD FOLLOWED BEFORE THIS PROCESS BEGAN, where its run is carried on from its folder
        /// (`robot_dynaflow_trainer.Run.carryOn`): the kit's own count starts again at zero there, and the average's
        /// warm-up counts on from these (`averageKeep`).
        carried_updates: u32 = 0,

        pub fn init(
            gpa: Allocator,
            pipe: *compute_host.Compute(M),
            layout: dynaflow.ChunkLayout,
            settings: PolicySettings,
        ) !Self {
            const hidden: u32 = settings.hidden;
            const spec: kit_mlp.Spec = .{
                .inputs = @intCast(layout.inputWidth()),
                .hidden = &.{ hidden, hidden },
                .outputs = @intCast(layout.outputWidth()),
                .act = .tanh,
                .rows = settings.rows,
                .output_scale = settings.output_scale,
                .optimizer = if (settings.step.clipped) |clipped| .{ .clipped = clipped } else .adam,
                .rate = settings.rate,
                .beta2 = settings.step.beta2,
                .seed = settings.seed,
            };
            const network: *Network = try Network.init(gpa, pipe, spec);
            errdefer network.deinit();
            const mirror: []f32 = try gpa.dupe(f32, network.parameters());
            errdefer gpa.free(mirror);
            const average: []f32 = try gpa.dupe(f32, mirror);
            errdefer gpa.free(average);
            const widest: usize = @max(hidden, spec.outputs);
            const first_row: []f32 = try gpa.alloc(f32, widest);
            errdefer gpa.free(first_row);
            const second_row: []f32 = try gpa.alloc(f32, widest);
            const policy: Self = .{
                .network = network,
                .layout = layout,
                .settings = settings,
                .mirror = mirror,
                .average = average,
                .widths = .{ spec.inputs, hidden, hidden, spec.outputs },
                .scratch = .{ first_row, second_row },
                .gpa = gpa,
            };
            return policy;
        }

        pub fn deinit(policy: *Self) void {
            const gpa: Allocator = policy.gpa;
            gpa.free(policy.scratch[1]);
            gpa.free(policy.scratch[0]);
            gpa.free(policy.average);
            gpa.free(policy.mirror);
            policy.network.deinit();
            policy.* = undefined;
        }

        /// THE POLICY ON THE HOST: each row of `inputs` (`inputWidth` numbers a row) through the layers of `weights` -
        /// the mirror, the average, or any weights laid as the kit lays them - into `out` (`outputWidth` a row). Each
        /// sum begins at its bias and adds its inputs in order, as the kit's dense kernel does (`zn_mlp.dense_fwd`).
        pub fn act(
            policy: *const Self,
            weights: []const f32,
            inputs: []const f32,
            out: []f32,
        ) void {
            const input_width: usize = policy.widths[0];
            const output_width: usize = policy.widths[3];
            const rows: usize = inputs.len / input_width;
            const sizes_match: bool = weights.len == policy.mirror.len and inputs.len == rows * input_width and
                out.len == rows * output_width;
            assertf(sizes_match, @src(), "ChunkPolicy.act: {d} weights, {d} inputs, {d} outputs for {d} rows", .{
                weights.len,
                inputs.len,
                out.len,
                rows,
            });
            const tanh_activation: u32 = @backingInt(M.Act.tanh);
            for (0..rows) |row| {
                var layer_input: []const f32 = inputs[row * input_width ..][0..input_width];
                var weights_at: usize = 0;
                for (0..3) |layer| {
                    const in_width: usize = policy.widths[layer];
                    const out_width: usize = policy.widths[layer + 1];
                    const is_head: bool = layer == 2;
                    const layer_output: []f32 = if (is_head)
                        out[row * output_width ..][0..output_width]
                    else
                        policy.scratch[layer % 2][0..out_width];
                    const layer_weights: []const f32 = weights[weights_at..][0 .. in_width * out_width];
                    const biases: []const f32 = weights[weights_at + in_width * out_width ..][0..out_width];
                    // Every sum at once, an input at a time: each output still begins at its bias and adds its
                    // inputs in order - the kit's order, to the bit - while the weights are read a row at a time, in
                    // the order they lie. (Column by column, each read strode a row of the weights: DF8's first run
                    // spent most of its round there.)
                    @memcpy(layer_output, biases);
                    for (layer_input, 0..) |input, input_index| {
                        const weights_row: []const f32 = layer_weights[input_index * out_width ..][0..out_width];
                        for (layer_output, weights_row) |*output, weight| {
                            output.* += input * weight;
                        }
                    }
                    if (!is_head) {
                        for (layer_output) |*output| {
                            output.* = M.activate(output.*, tanh_activation);
                        }
                    }
                    weights_at += in_width * out_width + out_width;
                    layer_input = layer_output;
                }
            }
        }

        /// ONE STEP OF THE REGRESSION on the kit: `rows` (`PolicySettings.rows`) rows of inputs, each pulled toward
        /// its row of `targets` by the mean squared error and Adam (`KitMlp.setBatch`, `trainSteps`). Returns the loss
        /// before the step. With `last` - the round's last step - the weights come back with it, into the mirror and
        /// the kit's own host copy, and the slow average takes them in (`average_keep`).
        ///
        /// Both come back BY REQUEST, waited for (`requestRange`): `KitMlp.trainStep` reads with `readLatest`, which
        /// on a device hands back nothing until an earlier submission's copy has landed - the twin's tests never see
        /// that, a device's first round does. The request is the same snapshot on the twin.
        pub fn regress(
            policy: *Self,
            inputs: []const f32,
            targets: []const f32,
            last: bool,
        ) !f32 {
            const network: *Network = policy.network;
            network.setBatch(inputs, targets);
            network.trainSteps(1);
            var loss: [1]f32 = undefined;
            var loss_request: Pipe.RangeRequest(.loss) = try network.pipe.requestRange(policy.gpa, .loss, 0, 1);
            loss_request.wait(&loss);
            if (last) {
                const weight_count: u32 = @intCast(policy.mirror.len);
                var weights_request: Pipe.RangeRequest(.params) =
                    try network.pipe.requestRange(policy.gpa, .params, 0, weight_count);
                weights_request.wait(policy.mirror);
                @memcpy(network.cpu_params, policy.mirror);
                const keep: f32 = policy.averageKeep();
                for (policy.average, policy.mirror) |*averaged, trained| {
                    averaged.* = keep * averaged.* + (1 - keep) * trained;
                }
                policy.averaged_updates = network.adam_step;
            }
            return loss[0];
        }

        /// THE AVERAGE's KEEP over the updates since it last followed: `average_keep`, or with N4a's warm-up the
        /// product of each update's warmed decay (`PolicySettings.average_warm_decay`) - the decay itself for an
        /// average warm already (`average_is_warm`). An update's place in the warm-up counts the updates of the run's
        /// earlier processes too (`carried_updates`).
        fn averageKeep(policy: *const Self) f32 {
            const warm_decay: f32 = policy.settings.average_warm_decay;
            if (warm_decay <= 0) {
                return policy.settings.average_keep;
            }
            var keep: f32 = 1;
            for (policy.averaged_updates + 1..policy.network.adam_step + 1) |update| {
                const followed: usize = policy.carried_updates + update;
                const warming: f32 = polyakWarmDecay(f32, warm_decay, @intCast(followed));
                keep *= if (policy.average_is_warm) warm_decay else warming;
            }
            return keep;
        }

        /// The updates the average has followed since the run's first start: this process's and the earlier ones'.
        pub fn updatesFollowed(policy: *const Self) u32 {
            return policy.carried_updates + policy.averaged_updates;
        }

        /// New weights for the network, the mirror and the average alike (`KitMlp.setParameters`): a policy file's, or
        /// a test's.
        pub fn setWeights(policy: *Self, weights: []const f32) void {
            policy.network.setParameters(weights);
            @memcpy(policy.mirror, weights);
            @memcpy(policy.average, weights);
        }

        /// WHAT THE WEIGHTS ARE LAID OUT FOR, as the policy's file keeps it beside them (`kit_mlp.NetworkFile`): the
        /// network - its row's width, its hidden layers', its chunk's - then the layout its rows were read in - H, the
        /// state's features, the condition's numbers, a choice's - and what a choice commands (`track.CommandForm`:
        /// 0 a tracker's offsets on the reference, 1 a pose). Weights read under the other command would act wrong
        /// without a word: their widths are the same.
        pub fn fileShape(policy: *const Self, command: track.CommandForm) [8]u32 {
            const layout: dynaflow.ChunkLayout = policy.layout;
            const shape: [8]u32 = .{
                policy.widths[0],
                policy.widths[1],
                policy.widths[3],
                @intCast(layout.decisions),
                @intCast(layout.feature_count),
                @intCast(layout.condition_width),
                @intCast(layout.action_width),
                @backingInt(command),
            };
            return shape;
        }

        /// THE POLICY AS A FILE's BYTES (`kit_mlp.NetworkFile`): the trained weights - the mirror, as the round's last
        /// regression step left them - and their slow average, what the judge reads, each a block laid out for
        /// `fileShape`, commanding as `command` (the fleet's). What `readFile` gives another policy. Memory: with
        /// `gpa`, the caller's.
        pub fn encodeFile(
            policy: *const Self,
            gpa: Allocator,
            command: track.CommandForm,
        ) ![]u8 {
            const shape: [8]u32 = policy.fileShape(command);
            const blocks: [2]NetworkFile.Block = policy.fileBlocks(&shape);
            return NetworkFile.encode(gpa, &blocks);
        }

        /// THE POLICY's TWO BLOCKS (`trained_block`, `average_block`), laid out for `shape` (`fileShape`) - the
        /// caller's, which outlives them: what `encodeFile` writes, for a writer that adds blocks of its own
        /// (`robot_dynaflow_trainer.Run.encodePolicy`: where the run stands).
        pub fn fileBlocks(policy: *const Self, shape: *const [8]u32) [2]NetworkFile.Block {
            const blocks: [2]NetworkFile.Block = .{
                .{ .name = trained_block, .shape = shape, .numbers = policy.mirror },
                .{ .name = average_block, .shape = shape, .numbers = policy.average },
            };
            return blocks;
        }

        /// START FROM A FILE (`encodeFile`'s bytes, of this run or another): the trained weights and their slow
        /// average, each from its block, where the file holds both laid out as this policy's and commanding as
        /// `command` (`kit_mlp.NetworkFile.readBlock`). Everything is read and checked - every number finite - before
        /// anything is written: a refused file (`kit_mlp.NetworkFile.ReadError`, `error.ChunkPolicyNotFinite`)
        /// leaves the policy as it was. The kit then trains on from the trained weights and the judge reads the
        /// file's average, warm already (`average_is_warm`); Adam's moments stay the network's own. Memory: `gpa`
        /// holds the file's numbers while they are checked, freed before this returns.
        pub fn readFile(
            policy: *Self,
            gpa: Allocator,
            bytes: []const u8,
            command: track.CommandForm,
        ) !void {
            const shape: [8]u32 = policy.fileShape(command);
            const trained: []f32 = try gpa.alloc(f32, policy.mirror.len);
            defer gpa.free(trained);
            const averaged: []f32 = try gpa.alloc(f32, policy.average.len);
            defer gpa.free(averaged);
            try NetworkFile.readBlock(bytes, trained_block, &shape, trained);
            try NetworkFile.readBlock(bytes, average_block, &shape, averaged);
            const usable: bool = robot_critic.allFinite(trained) and robot_critic.allFinite(averaged);
            if (!usable) {
                return error.ChunkPolicyNotFinite;
            }
            policy.network.setParameters(trained);
            @memcpy(policy.mirror, trained);
            @memcpy(policy.average, averaged);
            policy.average_is_warm = true;
        }
    };
}

// =============================================================================
// THE LEARNER (5.4 to 5.6, DF4): a window acted in chunks, walked back, regressed onto
// =============================================================================

/// WHAT A DECISION EARNS (`Options.objective`). The window around it - its discount, its survival, its soft
/// terminations, its walk back and its targets - is N4a's either way (`gradient.Window`); only the number a decision
/// earns and its gradient differ:
///
///     chunk_terms   DynaFlow+'s (5.5): beta less the chunk's squared distance and its aux terms
///                   (`dynaflow.ChunkTerms`), measured where the fleet measures SuperMimic's
///     kernels       N4a's: SuperMimic's tracking total, its kernels - the fleet's own measure, where no learner hands
///                   it one (`track.StepRecording.tracking_measure`); no choice-rate term. A diagnostic: the chunk
///                   learner on N4a's own objective, so that what still differs from N4a's learner is the chunk, the
///                   flow time and the row the policy reads (dynaflow_plan.md 12.6, the ladder)
///     by_regime     both, by the chunk's flow time (robotgpu_plan.md v8, D20): a chunk in the tracking regime
///                   (`dynaflow.tracking_regime_from` and above) earns N4a's kernels, every other the chunk's terms -
///                   the squared error 2.4 needs where the posterior is wide, N4a's tracking where X_t is all but the
///                   reference. The choice's rate is the chunk terms', counted in every row
///                   (`dynaflow.ChunkTerms.scored_by_kernels`)
pub const Objective = enum { chunk_terms, kernels, by_regime };

/// HOW A CHUNK's CHOICES ARE EXPLORED (`Options.chunk_exploration`; dynaflow_plan.md 12.6, 21's rule). The policy reads
/// the state once a chunk, so what is added to the chunk's later choices is noise it never sees - at H = 3 halving
/// sigma bought the tracker more than any switch before it (run 21). A chunk's own exploration, one way a run:
///
///     every_decision   each choice its own draw at the full spread - N4a's exploration at every decision, as the
///                      learner first explored
///     first_decision   the chunk's first choice explored, its later ones played as the policy chose them
///     held_draw        one draw for the chunk, its first decision's, held over its choices
///     root_h           each choice its own draw at the spread over the square root of H
pub const ChunkExploration = enum { every_decision, first_decision, held_draw, root_h };

/// ONE CHOICE EXPLORED (`ChunkExploration`): the policy's numbers `policy_alone` with the exploration added, into
/// `out_chosen` - each number at its own spread (`spreads`), its draw counted by the decision and the number on the
/// character's stream for the window (`character_rng`), so a draw is the same whatever state the character reached.
/// `decision` is the window's, `place` the choice's place in its chunk (its first at 0), `chunk_decisions` H.
pub fn exploreChoice(
    mode: ChunkExploration,
    character_rng: zn.Rng,
    decision: usize,
    place: u32,
    chunk_decisions: u32,
    spreads: []const f32,
    policy_alone: []const f32,
    out_chosen: []f32,
) void {
    const width: usize = out_chosen.len;
    const explored: bool = mode != .first_decision or place == 0;
    const drawn_at: usize = if (mode == .held_draw) decision - place else decision;
    const shrink: f32 = if (mode == .root_h) 1 / sqrt(_f32(chunk_decisions)) else 1;
    for (out_chosen, policy_alone, spreads, 0..) |*choice, alone, spread, number| {
        const counter: u32 = @intCast(drawn_at * width + number);
        const draw: f32 = if (explored) character_rng.normal(f32, counter) else 0;
        choice.* = alone + shrink * spread * draw;
    }
}

/// THE LEARNER's SETTINGS (dynaflow_plan.md 5.1 to 5.6, with D4's and N4a's numbers).
pub const Options = struct {
    /// H, the decisions a chunk chooses, and n, the chunks of a window (D4: 3 and 4).
    chunk_decisions: u32 = 3,
    window_chunks: u32 = 4,
    /// What a decision earns (`Objective`): DynaFlow+'s chunk terms, or N4a's kernels.
    objective: Objective = .chunk_terms,
    /// beta (5.5), the space's weights (5.1) and the aux terms' (5.5).
    beta: f32 = 4.5,
    /// T's FLOOR (`dynaflow.ChunkTerms`' head; section 9's guard): survival counts a decision at max(beta - l, 0), l's
    /// slope whole. Off: T = beta - l wherever l goes - the objective DF8's first runs trained on.
    floor_terms: bool = true,
    weights: dynaflow.SpaceWeights = .{},
    aux: dynaflow.AuxWeights = .{},
    /// What a window draws for each character (5.4): its flow time and its mask.
    draws: dynaflow.WindowDraw = .{},
    /// The condition's times ahead, in decisions (F5: [4]).
    times_ahead: []const u32 = &.{4},
    /// The exploration's spread on each choice, in the choice's own units (N4a's sigma), and how a chunk's choices
    /// are explored (`ChunkExploration`).
    exploration: f32 = 0.1,
    chunk_exploration: ChunkExploration = .every_decision,
    /// The decision's filter: the joints' share and the limbs' stiffnesses' (the resident's `filter` and
    /// `stiffness_filter`).
    filter: f32 = 0.25,
    stiffness_filter: f32 = 0.5,
    /// N4a's window: the discount, whether survival counts, the clip and PODS's step (`robot_track_gradient.Options`).
    discount: f32 = 0.983,
    counts_survival: bool = true,
    /// THE REWARD's PENALTIES WHERE THE LEARNER IS SCORED BY N4a's KERNELS (robotgpu_plan.md v8, D16): SuperMimic's
    /// action rate and joint-limit excess in each decision's tracking, differentiated (`robot_track_gradient.Options`
    /// `action_rate_weight` and `counts_joint_limit`). Under the chunk's terms it does nothing: they carry a rate of
    /// their own (`dynaflow.AuxWeights.choice_rate`) and replace the tracking the limit would be counted in.
    differentiates_penalties: bool = false,
    clip_ratio: f32 = 3.0,
    target_step: f32 = 0.08,
    /// The regression's steps a round, and the policy's own settings.
    regression_steps: u32 = 8,
    policy: PolicySettings = .{},
    /// THE CRITIC AT THE WINDOW's END (5.7; DF5's, `robot_critic`). Off, each piece still alive where the window ends
    /// is valued by the window's constant (`gradient.Window.aliveValue`); on, by the critic's value of its character's
    /// state there, whose gradient joins the walk back (`gradient.EndValues`), the critic fit to the window's
    /// lambda-returns after each round's walk. It reads N4a's condition - today's goal, then the state
    /// (`robot_track_resident.supertrackFeaturesInto`) - so its road to the joints is DF5's, already checked; its
    /// ceiling the most a decision earns, beta, earned for ever at the discount.
    critic: bool = false,
    critic_options: robot_critic.Options = .{},
    /// The seed of every draw (`zn.Rng`).
    seed: u32 = 2612,
};

/// WHAT A ROUND SAYS (`Learner.learnRound`): the window's mean T - as survival counted it, floored where the terms
/// are (`Options.floor_terms`) - and mean l a decision, before any floor, each over its finite rows; the
/// episodes that ended in it; the chunks its characters began; the regression's loss at its first step and at its
/// last; and the clip's and the targets' own statistics (`robot_track_gradient.Statistics`).
pub const RoundMeasures = struct {
    mean_term: f32,
    mean_distance: f32,
    ended: u32,
    chunks: u32,
    first_loss: f32,
    last_loss: f32,
    statistics: gradient.Statistics,
    /// The window's terms read apart (`dynaflow.TermsRead`): how many earned below zero, the largest l, and
    /// tracking's own.
    terms: dynaflow.TermsRead = .{},
    /// The critic's, where there is one (`Options.critic`): the mean value of the window's ends, and its fit.
    critic_end_value: f32 = 0,
    critic_fit: robot_critic.FitReport = .{},
};

/// THE LEARNER ON THE CPU's FLEET (this file's head). Borrowed: the fleet - its characters, its clips, its command and
/// its limbs' stiffness as the caller made them - the features' rule (`dynaflow.BlockRule`: the policy's normaliser,
/// the root target, the fleet's decision steps) and the condition's sites; the kit's pipe. Owned: the policy, the
/// chunk's terms, N4a's window and every buffer of a round. Generic over the kit's kernel module.
pub fn Learner(comptime M: type) type {
    return struct {
        const Self = @This();
        const Policy = ChunkPolicy(M);

        /// The learner's own streams of draws, one a kind: the window's (`dynaflow.WindowDraw`), the exploration's,
        /// the regression's rows'.
        const Stream = enum(u32) { window, exploration, regression };

        gpa: Allocator,
        arena_state: ArenaAllocator,
        options: Options,
        fleet: *track.Fleet,
        rule: dynaflow.BlockRule,
        sites: dynaflow.ConditionSites,
        layout: dynaflow.ChunkLayout,
        policy: Policy,
        terms: dynaflow.ChunkTerms,
        window: gradient.Window,
        /// The rows' own scratch, apart from the terms': a row is made while no step measures.
        scratch: dynaflow.BlockScratch,
        /// THE CRITIC (`Options.critic`): it and its round's buffers, null when off; its fit's shuffles; a character's
        /// goal and state as the critic reads them, made at each decision.
        critic: ?*resident.SimulatorCritic,
        critic_prng: Random.DefaultPrng,
        critic_goal: []f32,
        critic_state: []f32,
        rng: zn.Rng,
        /// The windows acted so far: the counter of each window's draws.
        window_number: u32 = 0,
        /// EACH CHARACTER: the action given at its decision before (the filter's state at the decision's rate, which
        /// its next choice is blended into), whether it begins a chunk at its next decision, the chunk it plays, how
        /// many chunks it has begun in this window (its noise's counter), and this window's flow time and mask.
        given: []f32,
        needs_chunk: []bool,
        chunk_of: []u32,
        chunks_begun: []u32,
        flow_times: []f32,
        masks: []dynaflow.SiteMask,
        /// EACH CHUNK BEGUN IN THE WINDOW, in the order begun: its character, the window's decision it began at, how
        /// many of its decisions were played, its flow time, the row the policy read, the policy's H choices, and its
        /// H labels.
        chunk_count: u32 = 0,
        chunk_characters: []u32,
        chunk_firsts: []u32,
        chunk_played: []u32,
        chunk_times: []f32,
        /// EACH ROW OF THE WINDOW (`gradient.Window.rowOf`): what its decision earned before any floor
        /// (`dynaflow.ChunkTerms.earned`), which the round's measures read.
        earned_rows: []f32,
        rows: []f32,
        outputs: []f32,
        labels: []f32,
        /// A chunk's making: its noise, its flow times, its condition and the masks it is made under; a decision's
        /// choice; the regression's batch.
        noise: []f32,
        times: []f32,
        condition: []f32,
        time_masks: []dynaflow.SiteMask,
        chosen: []f32,
        /// THE EXPLORATION's SPREAD ON EACH NUMBER of a choice (`track.Fleet.explorationSpreadsInto`): N4a's sigma for
        /// a tracker; commanded by pose, each joint's numbers at the spread that moves its target as many radians.
        exploration_spreads: []f32,
        batch_inputs: []f32,
        batch_targets: []f32,

        /// A learner on `fleet`, its policy on `pipe`. Memory: `gpa`'s, freed by `deinit`.
        pub fn init(
            gpa: Allocator,
            pipe: *compute_host.Compute(M),
            fleet: *track.Fleet,
            rule: dynaflow.BlockRule,
            sites: dynaflow.ConditionSites,
            options: Options,
        ) !*Self {
            const m: *const rbt.Model = fleet.m;
            const characters: usize = fleet.options.envs;
            const feature_count: usize = track.localSize(m.body_count);
            const chunk_decisions: usize = options.chunk_decisions;
            const decisions: usize = chunk_decisions * options.window_chunks;
            const rule_fits: bool = rule.normalizer.mean.len == feature_count and
                rule.decision_steps == fleet.options.decide_every;
            assertf(rule_fits, @src(), "a learner's rule: {d} features ({d} wanted), {d} steps a decision ({d})", .{
                rule.normalizer.mean.len,
                feature_count,
                rule.decision_steps,
                fleet.options.decide_every,
            });
            // The window's walk back needs the robot's floor and each row's inertia the reference pose's, as the
            // resident's simulator teacher does (`SimulatorTeacher.init`); either command form - the tracker's offsets
            // or the pose command (5.3a) - walks back (DF2: `decisionBackward` taught the pose command).
            const has_backward: bool = fleet.options.task.contacts == .robot_floor and
                m.opt.constraint_inertia == .reference_pose;
            assertf(has_backward, @src(), "a chunk learner's window walked back: on the robot's floor, each row's " ++
                "inertia the reference pose's", .{});
            // Every part made first, each under its own type; the learner written whole after them.
            var arena_state: ArenaAllocator = .init(gpa);
            errdefer arena_state.deinit();
            const arena: Allocator = arena_state.allocator();
            const layout: dynaflow.ChunkLayout = .{
                .decisions = chunk_decisions,
                .feature_count = feature_count,
                .condition_width = dynaflow.conditionWidth(options.times_ahead),
                .action_width = fleet.action_width,
            };
            const width: usize = layout.action_width;
            // The window keeps the critic's condition at each decision - N4a's: today's goal, then the state - and
            // nothing without a critic.
            const goal_width: usize = resident.supertrackGoalWidth(feature_count);
            const critic_width: usize = if (options.critic) goal_width + feature_count else 0;
            const window_sizes: gradient.Sizes = .{
                .characters = characters,
                .action_width = width,
                .condition_width = critic_width,
                .physics_steps = fleet.options.decide_every,
                .tasks = fleet.drive_scratches.len,
            };
            // The reward's penalties where N4a's kernels score the decisions and the recipe asks for them (D16).
            const penalties_counted: bool = options.differentiates_penalties and options.objective == .kernels;
            const rate_weight: f32 = fleet.options.task.super_mimic.action_rate_weight;
            const window_options: gradient.Options = .{
                .decisions = @intCast(decisions),
                .discount = options.discount,
                .clip_ratio = options.clip_ratio,
                .target_step = options.target_step,
                .counts_survival = options.counts_survival,
                .action_rate_weight = if (penalties_counted) rate_weight else 0,
                .counts_joint_limit = penalties_counted,
            };
            var window: gradient.Window = try .init(gpa, m, window_sizes, window_options);
            errdefer window.deinit();
            var policy: Policy = try .init(gpa, pipe, layout, options.policy);
            errdefer policy.deinit();
            var window_critic: ?*resident.SimulatorCritic = null;
            if (options.critic) {
                const ceiling: f32 = robot_critic.ConditionCritic.ceilingOf(options.beta, options.discount);
                const critic_seed: u32 = options.seed ^ 0xC0D1_7101;
                window_critic = try resident.SimulatorCritic.init(
                    gpa,
                    fleet,
                    &window,
                    ceiling,
                    options.critic_options,
                    critic_seed,
                );
            }
            errdefer if (window_critic) |made| made.deinit(gpa);
            const critic_prng: Random.DefaultPrng = .init(options.seed ^ 0x5EED_C717);
            var terms: dynaflow.ChunkTerms = try .init(
                arena,
                fleet,
                rule,
                options.weights,
                options.aux,
                options.beta,
                chunk_decisions,
            );
            terms.floor_terms = options.floor_terms;
            terms.kernels_count_joint_limit = options.differentiates_penalties;
            const simulated: *track.State = try arena.create(track.State);
            simulated.* = try track.State.init(arena, m.body_count);
            const reference: *track.ReferenceScratch = try arena.create(track.ReferenceScratch);
            reference.* = try track.ReferenceScratch.init(arena, m);
            const scratch: dynaflow.BlockScratch = .{
                .simulated = simulated,
                .reference = reference,
                .raw_features = try arena.alloc(f32, feature_count),
            };
            const rng: zn.Rng = .init(options.seed);
            const most_chunks: usize = characters * decisions;
            const batch_rows: usize = options.policy.rows;
            // Each character's action before its first decision: the fleet's own (`startEpisodeAt`) - zero for a
            // tracker, the start pose's command for a fleet commanded by pose, zero again from the body's own pose.
            const given: []f32 = try arena.alloc(f32, characters * width);
            fleet.actionsBeforeInto(given);
            const self: *Self = try gpa.create(Self);
            errdefer gpa.destroy(self);
            self.* = .{
                .gpa = gpa,
                .options = options,
                .fleet = fleet,
                .rule = rule,
                .sites = sites,
                .layout = layout,
                .policy = policy,
                .terms = terms,
                .window = window,
                .scratch = scratch,
                .critic = window_critic,
                .critic_prng = critic_prng,
                .critic_goal = try arena.alloc(f32, goal_width),
                .critic_state = try arena.alloc(f32, feature_count),
                .rng = rng,
                .given = given,
                .needs_chunk = try arena.alloc(bool, characters),
                .chunk_of = try arena.alloc(u32, characters),
                .chunks_begun = try arena.alloc(u32, characters),
                .flow_times = try arena.alloc(f32, characters),
                .masks = try arena.alloc(dynaflow.SiteMask, characters),
                .chunk_characters = try arena.alloc(u32, most_chunks),
                .chunk_firsts = try arena.alloc(u32, most_chunks),
                .chunk_played = try arena.alloc(u32, most_chunks),
                .chunk_times = try arena.alloc(f32, most_chunks),
                .earned_rows = try arena.alloc(f32, most_chunks),
                .rows = try arena.alloc(f32, most_chunks * layout.inputWidth()),
                .outputs = try arena.alloc(f32, most_chunks * layout.outputWidth()),
                .labels = try arena.alloc(f32, most_chunks * layout.outputWidth()),
                .noise = try arena.alloc(f32, layout.chunkWidth()),
                .times = try arena.alloc(f32, chunk_decisions),
                .condition = try arena.alloc(f32, layout.condition_width),
                .time_masks = try arena.alloc(dynaflow.SiteMask, options.times_ahead.len),
                .chosen = try arena.alloc(f32, width),
                .exploration_spreads = try arena.alloc(f32, width),
                .batch_inputs = try arena.alloc(f32, batch_rows * layout.inputWidth()),
                .batch_targets = try arena.alloc(f32, batch_rows * layout.outputWidth()),
                // Last, as `gradient.Window.init` keeps its own: the fields are made in order, and every buffer
                // above is this arena's - copied before them, the learner's arena would not hold them.
                .arena_state = arena_state,
            };
            fleet.explorationSpreadsInto(options.exploration, self.exploration_spreads);
            return self;
        }

        pub fn deinit(self: *Self) void {
            const gpa: Allocator = self.gpa;
            if (self.critic) |window_critic| {
                window_critic.deinit(gpa);
            }
            self.policy.deinit();
            self.window.deinit();
            self.arena_state.deinit();
            gpa.destroy(self);
        }

        /// Character `character`'s action given at its decision before.
        fn givenOf(self: *const Self, character: usize) []f32 {
            const width: usize = self.layout.action_width;
            return self.given[character * width ..][0..width];
        }

        /// ONE ROUND (this file's head): the window acted, walked back, and the policy regressed onto its targets.
        pub fn learnRound(self: *Self) !RoundMeasures {
            const ended: u32 = self.actWindow();
            // The window's end valued by the critic where there is one, by the window's constant where there is none
            // or it failed.
            var end_values: ?gradient.EndValues = null;
            if (self.critic) |window_critic| {
                end_values = self.criticEndValues(window_critic);
            }
            const statistics: gradient.Statistics = try self.walkBack(end_values);
            if (self.critic) |window_critic| {
                self.fitCritic(window_critic, end_values);
            }
            self.makeLabels();
            var first_loss: f32 = 0;
            var last_loss: f32 = 0;
            const steps: u32 = self.options.regression_steps;
            for (0..steps) |step| {
                const loss: f32 = try self.regressionStep(@intCast(step), step + 1 == steps);
                if (step == 0) {
                    first_loss = loss;
                }
                last_loss = loss;
            }
            const mean_term: f32 = gradient.finiteMeanOf(self.window.tracking);
            self.window_number += 1;
            var critic_end_value: f32 = 0;
            var critic_fit: robot_critic.FitReport = .{};
            if (self.critic) |window_critic| {
                critic_end_value = window_critic.mean_end_value;
                critic_fit = window_critic.fit;
            }
            const terms_read: dynaflow.TermsRead = self.readTerms();
            const measures: RoundMeasures = .{
                .mean_term = mean_term,
                .mean_distance = terms_read.meanDistance(),
                .ended = ended,
                .chunks = self.chunk_count,
                .first_loss = first_loss,
                .last_loss = last_loss,
                .statistics = statistics,
                .terms = terms_read,
                .critic_end_value = critic_end_value,
                .critic_fit = critic_fit,
            };
            return measures;
        }

        /// THE WINDOW's TERMS READ APART (`dynaflow.TermsRead`): each chunk's played decisions, at the chunk's flow
        /// time. Nothing where N4a's kernels scored the window: no chunk term was measured.
        fn readTerms(self: *const Self) dynaflow.TermsRead {
            var read: dynaflow.TermsRead = .{};
            if (self.options.objective == .kernels) {
                return read;
            }
            for (0..self.chunk_count) |chunk| {
                const character: usize = self.chunk_characters[chunk];
                // A chunk the kernels scored (by regime, D20) measured no chunk term.
                const kernels_scored: bool = self.options.objective == .by_regime and
                    self.chunk_times[chunk] >= dynaflow.tracking_regime_from;
                if (kernels_scored) {
                    continue;
                }
                for (0..self.chunk_played[chunk]) |place| {
                    const row: usize = self.window.rowOf(self.chunk_firsts[chunk] + place, character);
                    read.add(self.earned_rows[row], self.options.beta, self.chunk_times[chunk]);
                }
            }
            return read;
        }

        /// THE WINDOW WALKED BACK (5.6): every choice's gradient through the simulator, each piece that ends with the
        /// window valued by `end_values` where given and by the window's constant where not; the choice rate's
        /// gradient added (the choices' own, after the walk and before the clip); the clip and PODS's targets. Public
        /// for the critic's test, which walks one window back both ways.
        pub fn walkBack(self: *Self, end_values: ?gradient.EndValues) !gradient.Statistics {
            const shares: track.DecisionShares = .{
                .offsets = self.options.filter,
                .stiffnesses = self.options.stiffness_filter,
            };
            try self.window.backward(self.fleet, shares, end_values);
            // The choice's rate is a chunk term (5.5), counted in every row by regime too (D20); N4a's kernels alone
            // have the reward's, where they count it (D16 - `addActionRateGradients` does nothing at a weight of 0).
            if (self.options.objective == .kernels) {
                self.window.addActionRateGradients(shares);
            } else {
                self.terms.addRateGradients(&self.window);
            }
            return self.window.makeTargets();
        }

        /// The critic's features' rule and scratch: the learner's own, under the resident's names
        /// (`dynaflow.BlockRule` and `BlockScratch` are `FeatureRule` and `FeatureScratch` field for field).
        fn featureRule(self: *const Self) resident.FeatureRule {
            const rule: resident.FeatureRule = .{
                .normalizer = self.rule.normalizer,
                .root_target = self.rule.root_target,
                .decision_steps = self.rule.decision_steps,
            };
            return rule;
        }

        fn featureScratch(self: *const Self) resident.FeatureScratch {
            const scratch: resident.FeatureScratch = .{
                .simulated = self.scratch.simulated,
                .reference = self.scratch.reference,
                .raw_features = self.scratch.raw_features,
            };
            return scratch;
        }

        /// THE CRITIC's VALUE OF EACH CHARACTER's STATE WHERE THE WINDOW ENDS, AND ITS GRADIENT THERE - the
        /// resident's `criticEndValues` on this learner's fleet, the characters standing where the window's acting
        /// left them: the condition as a next decision would read it, V and its gradient in it
        /// (`ConditionCritic.valuesAndGradients`), then to the bodies (`supertrackConditionBackward`) and the joints
        /// (`rbt.bodyStatesBackward`). A fresh critic is first started at the window's constant, so the first window
        /// walks back as with none; a character whose numbers are not finite is valued by the constant, with no
        /// gradient. Null where the critic failed: the constant values every end.
        fn criticEndValues(self: *Self, window_critic: *resident.SimulatorCritic) ?gradient.EndValues {
            const fleet: *track.Fleet = self.fleet;
            const characters: usize = fleet.options.envs;
            const goal_width: usize = self.critic_goal.len;
            const condition_width: usize = self.window.sizes.condition_width;
            const dof_count: usize = self.window.dof_count;
            const rule: resident.FeatureRule = self.featureRule();
            const scratch: resident.FeatureScratch = self.featureScratch();
            const alive_value: f32 = self.window.aliveValue();
            if (window_critic.critic.isFresh()) {
                window_critic.critic.startAt(alive_value);
            }
            for (0..characters) |character| {
                const condition: []f32 =
                    window_critic.end_conditions[character * condition_width ..][0..condition_width];
                resident.supertrackFeaturesInto(
                    fleet,
                    character,
                    rule,
                    scratch,
                    condition[0..goal_width],
                    condition[goal_width..],
                );
            }
            window_critic.critic.valuesAndGradients(
                window_critic.end_conditions,
                window_critic.end_values,
                window_critic.end_condition_gradients,
            ) catch {
                window_critic.failed_rounds += 1;
                return null;
            };
            const adjoint: *track.TrackingAdjointScratch = &window_critic.adjoint;
            var value_sum: f64 = 0;
            for (0..characters) |character| {
                const value: *f32 = &window_critic.end_values[character];
                const value_gradient: []const f32 =
                    window_critic.end_condition_gradients[character * condition_width ..][0..condition_width];
                const positions: []f32 = window_critic.end_positions[character * dof_count ..][0..dof_count];
                const velocities: []f32 = window_critic.end_velocities[character * dof_count ..][0..dof_count];
                const usable: bool = isFinite(value.*) and robot_critic.allFinite(value_gradient);
                if (!usable) {
                    value.* = alive_value;
                    @memset(positions, 0);
                    @memset(velocities, 0);
                    window_critic.nonfinite_ends += 1;
                } else {
                    adjoint.bodies.clear();
                    resident.supertrackConditionBackward(
                        rbt.BodyStateCotangents,
                        fleet,
                        character,
                        rule,
                        scratch,
                        value_gradient[0..goal_width],
                        value_gradient[goal_width..],
                        adjoint.bodies,
                    );
                    const data: *const rbt.Data = &fleet.data[character];
                    rbt.bodyStatesBackward(fleet.m, data, adjoint.bodies, &adjoint.tree, positions, velocities);
                }
                value_sum += value.*;
            }
            window_critic.mean_end_value = @floatCast(value_sum / _f64(characters));
            return window_critic.endValues();
        }

        /// THE CRITIC FIT TO THE ROUND's WINDOW - the resident's `fitCritic`: V at each decision's start, from the
        /// conditions the window kept; each decision's lambda-return (`gradient.Window.valueTargets`) from those, the
        /// window's own terms and soft terminations, and `end_values` where the window ends (null: its constant);
        /// the critic regressed onto them (`robot_critic.ConditionCritic.fit`). A failure is counted, its fit not
        /// taken.
        fn fitCritic(
            self: *Self,
            window_critic: *resident.SimulatorCritic,
            end_values: ?gradient.EndValues,
        ) void {
            const window: *gradient.Window = &self.window;
            const critic: *robot_critic.ConditionCritic = window_critic.critic;
            critic.values(window.conditions, window_critic.start_values) catch {
                window_critic.failed_rounds += 1;
                return;
            };
            const end_numbers: ?[]const f32 = if (end_values) |values| values.values else null;
            window.valueTargets(window_critic.start_values, end_numbers, critic.options.lambda, window_critic.targets);
            window_critic.fit = critic.fit(window.conditions, window_critic.targets, self.critic_prng.random()) catch {
                window_critic.failed_rounds += 1;
                return;
            };
        }

        /// THE WINDOW ACTED IN CHUNKS (this file's head), kept as N4a's window keeps a round. Returns how many
        /// episodes ended in it.
        fn actWindow(self: *Self) u32 {
            const fleet: *track.Fleet = self.fleet;
            const characters: usize = fleet.options.envs;
            const width: usize = self.layout.action_width;
            const joint_numbers: usize = rbt.actionSize(fleet.m);
            const shares: track.DecisionShares = .{
                .offsets = self.options.filter,
                .stiffnesses = self.options.stiffness_filter,
            };
            const window_rng: zn.Rng = self.rng.split(@backingInt(Stream.window));
            const exploration_rng: zn.Rng = self.rng.split(@backingInt(Stream.exploration)).split(self.window_number);
            for (0..characters) |character| {
                const drawn: u32 = @intCast(character);
                self.needs_chunk[character] = true;
                self.chunks_begun[character] = 0;
                self.flow_times[character] = self.options.draws.flowTime(window_rng, self.window_number, drawn);
                self.masks[character] = self.options.draws.siteMask(window_rng, self.window_number, drawn);
            }
            self.chunk_count = 0;
            self.window.begin();
            self.terms.beginWindow();
            var ended: u32 = 0;
            const decisions: usize = self.window.options.decisions;
            for (0..decisions) |decision| {
                // The chunks begun at this decision, then the policy once for all of them: their rows are the last
                // ones kept, one after another.
                const first_new: u32 = self.chunk_count;
                for (0..characters) |character| {
                    if (self.needs_chunk[character]) {
                        self.beginChunk(character, @intCast(decision), window_rng);
                    }
                }
                const input_width: usize = self.layout.inputWidth();
                const output_width: usize = self.layout.outputWidth();
                const new_chunks: usize = self.chunk_count - first_new;
                if (new_chunks > 0) {
                    self.policy.act(
                        self.policy.mirror,
                        self.rows[first_new * input_width ..][0 .. new_chunks * input_width],
                        self.outputs[first_new * output_width ..][0 .. new_chunks * output_width],
                    );
                }
                // Each character's choice: its chunk's at its place, the exploration added, blended into its action.
                for (0..characters) |character| {
                    const chunk: u32 = self.chunk_of[character];
                    const place: u32 = self.terms.places[character];
                    const policy_alone: []const f32 = self.outputs[chunk * output_width + place * width ..][0..width];
                    const character_rng: zn.Rng = exploration_rng.split(@intCast(character));
                    exploreChoice(
                        self.options.chunk_exploration,
                        character_rng,
                        decision,
                        place,
                        self.options.chunk_decisions,
                        self.exploration_spreads,
                        policy_alone,
                        self.chosen,
                    );
                    const given: []f32 = self.givenOf(character);
                    self.terms.choose(character, self.chosen);
                    // The critic's condition at the decision's start, which its fit values (`fitCritic`).
                    var critic_goal: []const f32 = &.{};
                    var critic_state: []const f32 = &.{};
                    if (self.critic != null) {
                        resident.supertrackFeaturesInto(
                            fleet,
                            character,
                            self.featureRule(),
                            self.featureScratch(),
                            self.critic_goal,
                            self.critic_state,
                        );
                        critic_goal = self.critic_goal;
                        critic_state = self.critic_state;
                    }
                    self.window.keepChoice(decision, character, .{
                        .policy_alone = policy_alone,
                        .chosen = self.chosen,
                        .given_before = given,
                        .goal = critic_goal,
                        .state = critic_state,
                    });
                    for (given, self.chosen, 0..) |*given_number, choice, number| {
                        const share: f32 = shares.of(number, joint_numbers);
                        given_number.* = rbt.givenAtDecision(choice, given_number.*, share);
                    }
                }
                // The step, its ends measured by the chunk's terms - or, scored by N4a's kernels, by the fleet's own
                // SuperMimic tracking, which it measures where no measure is handed to it.
                const measures_terms: bool = self.options.objective != .kernels;
                var recording: track.StepRecording = self.window.recordingOf(decision);
                recording.tracking_measure = if (measures_terms) self.terms.measure() else null;
                fleet.recording = recording;
                _ = fleet.step(self.given);
                fleet.recording = null;
                if (measures_terms) {
                    for (self.terms.earned, 0..) |earned, character| {
                        self.earned_rows[self.window.rowOf(decision, character)] = earned;
                    }
                }
                self.terms.advance();
                self.window.keepEnds(decision, fleet.dones);
                for (fleet.dones, 0..) |done, character| {
                    self.chunk_played[self.chunk_of[character]] += 1;
                    if (done) {
                        ended += 1;
                        // The episode begun again from the action before the fleet began it with
                        // (`Fleet.actionBefore`): zero for a tracker, the start pose's command for a fleet commanded
                        // by pose - a command of zero is the middle of every joint's range, a pose no start is in -
                        // and zero again for one commanded from the body's own pose, where zero holds the pose.
                        @memcpy(self.givenOf(character), fleet.actionBefore(character));
                        self.terms.forget(character);
                    }
                    const chunk_over: bool = self.terms.places[character] == self.layout.decisions;
                    self.needs_chunk[character] = done or chunk_over;
                }
            }
            return ended;
        }

        /// CHARACTER `character` BEGINS A CHUNK at the window's decision `decision`: its X_1 and viewer
        /// (`ChunkTerms.startChunk`), its noise - the next of its window's (`WindowDraw.noiseInto`) - its window's
        /// flow time at every decision and its window's mask at every time ahead, its condition, and its row, kept
        /// as the window's next chunk.
        fn beginChunk(
            self: *Self,
            character: usize,
            decision: u32,
            window_rng: zn.Rng,
        ) void {
            const fleet: *track.Fleet = self.fleet;
            const chunk: u32 = self.chunk_count;
            self.chunk_count += 1;
            self.chunk_characters[chunk] = @intCast(character);
            self.chunk_firsts[chunk] = decision;
            self.chunk_played[chunk] = 0;
            self.chunk_of[character] = chunk;
            self.needs_chunk[character] = false;
            self.terms.startChunk(character);
            const drawn: u32 = @intCast(character);
            const window_number: u32 = self.window_number;
            const chunk_index: u32 = self.chunks_begun[character];
            dynaflow.WindowDraw.noiseInto(window_rng, window_number, drawn, chunk_index, self.noise);
            self.chunks_begun[character] += 1;
            // The window's one flow time, or the chunk's own (`WindowDraw.time_per_chunk`).
            const draws: dynaflow.WindowDraw = self.options.draws;
            const flow_time: f32 = if (draws.time_per_chunk)
                draws.chunkFlowTime(window_rng, window_number, drawn, chunk_index)
            else
                self.flow_times[character];
            self.chunk_times[chunk] = flow_time;
            // By regime (D20): a chunk in the tracking regime is scored by N4a's kernels.
            const in_tracking_regime: bool = flow_time >= dynaflow.tracking_regime_from;
            self.terms.scored_by_kernels[character] = self.options.objective == .by_regime and in_tracking_regime;
            @memset(self.times, flow_time);
            @memset(self.time_masks, self.masks[character]);
            const times_ahead: []const u32 = self.options.times_ahead;
            dynaflow.conditionInto(
                fleet,
                character,
                self.rule,
                self.sites,
                self.scratch,
                times_ahead,
                self.time_masks,
                self.condition,
            );
            const input_width: usize = self.layout.inputWidth();
            const flow: dynaflow.FlowPart = .{
                .noise = self.noise,
                .clean = self.terms.chunkOf(character),
                .times = self.times,
            };
            const row: []f32 = self.rows[chunk * input_width ..][0..input_width];
            dynaflow.chunkRowInto(
                fleet,
                character,
                self.rule,
                self.scratch,
                self.layout,
                flow,
                self.condition,
                self.givenOf(character),
                row,
            );
        }

        /// EACH CHUNK's LABELS: decision j's target where the chunk played it (`Window.makeTargets`, the choice's own
        /// space), the policy's own output where it did not - a window that ended first, or an episode.
        fn makeLabels(self: *Self) void {
            const width: usize = self.layout.action_width;
            const output_width: usize = self.layout.outputWidth();
            for (0..self.chunk_count) |chunk| {
                const character: usize = self.chunk_characters[chunk];
                const labels: []f32 = self.labels[chunk * output_width ..][0..output_width];
                @memcpy(labels, self.outputs[chunk * output_width ..][0..output_width]);
                for (0..self.chunk_played[chunk]) |place| {
                    const row: usize = self.window.rowOf(self.chunk_firsts[chunk] + place, character);
                    @memcpy(labels[place * width ..][0..width], self.window.targets[row * width ..][0..width]);
                }
            }
        }

        /// ONE STEP OF THE REGRESSION: the batch's rows drawn from the window's chunks, uniformly with replacement, on
        /// the regression's own stream (counter: the step's row), and the kit's step on them. Returns its loss.
        fn regressionStep(self: *Self, step: u32, last: bool) !f32 {
            const input_width: usize = self.layout.inputWidth();
            const output_width: usize = self.layout.outputWidth();
            const batch_rows: u32 = self.options.policy.rows;
            const regression_rng: zn.Rng = self.rng.split(@backingInt(Stream.regression)).split(self.window_number);
            for (0..batch_rows) |batch_row| {
                const counter: u32 = step * batch_rows + _u32(batch_row);
                const chunk: u32 = regression_rng.intBelow(counter, self.chunk_count);
                @memcpy(
                    self.batch_inputs[batch_row * input_width ..][0..input_width],
                    self.rows[chunk * input_width ..][0..input_width],
                );
                @memcpy(
                    self.batch_targets[batch_row * output_width ..][0..output_width],
                    self.labels[chunk * output_width ..][0..output_width],
                );
            }
            return self.policy.regress(self.batch_inputs, self.batch_targets, last);
        }
    };
}

// =============================================================================
// THE SAMPLER (5.8, F4, DF7): one function, every mode its settings
// =============================================================================

/// THE SAMPLER's SETTINGS (5.8): the flow time it starts from, the Euler steps that take it to t = 1, and the
/// decision's filter its look-ahead plays a chunk through. TRACKING, the default: t0 = 0.99 - the reference's chunk
/// with a hundredth of noise - in one step: one policy call, no look-ahead. GENERATION: t0 = 0 - the noise alone - in
/// K steps (five, 5.8).
pub const SamplerSettings = struct {
    start_time: f32 = 0.99,
    steps: u32 = 1,
    /// The learner's filter (`Options.filter`, `Options.stiffness_filter`).
    shares: track.DecisionShares = .{ .offsets = 0.25, .stiffnesses = 0.5 },
};

/// THE SAMPLER (5.8, F4): a character's chunk - its H choices - by K Euler steps of the x-prediction flow from t0 to 1.
/// Step i reads the flow's point X at t_i = t0 + (1 - t0) i / K in the chunk policy's row (`chunkRowAtPointInto`),
/// and the policy writes a chunk. Each step but the last rolls that chunk on a copy of the character
/// (`track.CharacterApart`: the true physics, the fleet's character untouched) and reads where it led - X1-hat, its
/// blocks seen from the character's root now, as X_1's are - and moves X toward it, number by number
/// `zn.xPredictionStep`: X <- X + (t_(i+1) - t_i) / (1 - t_i) (X1-hat - X). The last step's chunk is the one played.
/// The last X1-hat is kept (`rolled`) for warm starts and surprise (DF14). A look-ahead whose physics broke - a number
/// of X1-hat not finite - ends the steps: the chunk last written is played. ANY FLEET OF THE MODEL: the fleet is the
/// call's (`chunkFor`), so one sampler serves the learner's fleet, the judge's and the lab's alike; the one it is made
/// with only sizes its copy. Memory: the arena's.
pub fn ChunkSampler(comptime M: type) type {
    return struct {
        const Self = @This();
        const Policy = ChunkPolicy(M);

        rule: dynaflow.BlockRule,
        layout: dynaflow.ChunkLayout,
        settings: SamplerSettings,
        apart: track.CharacterApart,
        scratch: dynaflow.BlockScratch,
        /// The reference's chunk X_1, the flow's point X, the last look-ahead's X1-hat (`ChunkLayout.chunkWidth`
        /// each); the row the policy reads; the chunk it writes; a flow time a decision.
        clean: []f32,
        point: []f32,
        rolled: []f32,
        row: []f32,
        chunk: []f32,
        times: []f32,
        /// How many look-aheads the last chunk took: `rolled` is the last one's X1-hat where any was.
        look_aheads: u32 = 0,

        pub fn init(
            arena: Allocator,
            fleet: *track.Fleet,
            rule: dynaflow.BlockRule,
            layout: dynaflow.ChunkLayout,
            settings: SamplerSettings,
        ) !Self {
            const m: *const rbt.Model = fleet.m;
            const settings_usable: bool = settings.steps >= 1 and settings.start_time >= 0 and settings.start_time < 1;
            assertf(settings_usable, @src(), "a sampler of {d} steps from t0 = {d}", .{
                settings.steps,
                settings.start_time,
            });
            const simulated: *track.State = try arena.create(track.State);
            simulated.* = try track.State.init(arena, m.body_count);
            const reference: *track.ReferenceScratch = try arena.create(track.ReferenceScratch);
            reference.* = try track.ReferenceScratch.init(arena, m);
            const scratch: dynaflow.BlockScratch = .{
                .simulated = simulated,
                .reference = reference,
                .raw_features = try arena.alloc(f32, layout.feature_count),
            };
            const apart: track.CharacterApart = try .init(arena, fleet);
            const sampler: Self = .{
                .rule = rule,
                .layout = layout,
                .settings = settings,
                .apart = apart,
                .scratch = scratch,
                .clean = try arena.alloc(f32, layout.chunkWidth()),
                .point = try arena.alloc(f32, layout.chunkWidth()),
                .rolled = try arena.alloc(f32, layout.chunkWidth()),
                .row = try arena.alloc(f32, layout.inputWidth()),
                .chunk = try arena.alloc(f32, layout.outputWidth()),
                .times = try arena.alloc(f32, layout.decisions),
            };
            return sampler;
        }

        /// The flow time after `step` of the sampler's steps: t0 + (1 - t0) step / K - t0 at the first, 1 past the
        /// last.
        fn timeAfter(sampler: *const Self, step: usize) f32 {
            const start: f32 = sampler.settings.start_time;
            const share: f32 = _f32(step) / _f32(sampler.settings.steps);
            return start + (1 - start) * share;
        }

        /// THE CHUNK FOR CHARACTER `character` of `fleet` (this type's head), from `noise` - X_0,
        /// `ChunkLayout.chunkWidth` numbers - under `condition`, the action given at the character's decision before
        /// `given_before`: the policy acting with `weights` (its mirror, or its slow average where it is judged). The H
        /// choices into `out_choices` (`ChunkLayout.outputWidth`). The character must be forward-current.
        pub fn chunkFor(
            sampler: *Self,
            fleet: *track.Fleet,
            policy: *const Policy,
            weights: []const f32,
            character: usize,
            noise: []const f32,
            condition: []const f32,
            given_before: []const f32,
            out_choices: []f32,
        ) !void {
            const layout: dynaflow.ChunkLayout = sampler.layout;
            assertf(out_choices.len == layout.outputWidth(), @src(), "a chunk of {d} choices' numbers, want {d}", .{
                out_choices.len,
                layout.outputWidth(),
            });
            track.stateOf(fleet.m, &fleet.data[character], sampler.scratch.simulated);
            const viewer: rbt.Pose = dynaflow.bodyPose(sampler.scratch.simulated.*, fleet.root);
            dynaflow.targetChunk(fleet, character, sampler.rule, sampler.scratch, viewer, sampler.clean);
            @memset(sampler.times, sampler.settings.start_time);
            dynaflow.flowPointInto(noise, sampler.clean, sampler.times, sampler.point);
            sampler.look_aheads = 0;
            const steps: u32 = sampler.settings.steps;
            for (0..steps) |step| {
                const time_from: f32 = sampler.timeAfter(step);
                @memset(sampler.times, time_from);
                dynaflow.chunkRowAtPointInto(
                    fleet,
                    character,
                    sampler.rule,
                    sampler.scratch,
                    layout,
                    sampler.point,
                    sampler.times,
                    0,
                    condition,
                    given_before,
                    sampler.row,
                );
                policy.act(weights, sampler.row, sampler.chunk);
                if (step + 1 == steps) {
                    break;
                }
                const rolled_finite: bool = try sampler.lookAhead(fleet, character, given_before, viewer);
                if (!rolled_finite) {
                    break;
                }
                const time_to: f32 = sampler.timeAfter(step + 1);
                for (sampler.point, sampler.rolled) |*number, rolled_number| {
                    number.* = xPredictionStep(f32, number.*, rolled_number, time_from, time_to);
                }
            }
            @memcpy(out_choices, sampler.chunk);
        }

        /// ONE LOOK-AHEAD: the chunk the policy just wrote played on the copy, from where character `character` stands
        /// - its choices through the decision's filter from `given_before` - and X1-hat read after each decision, seen
        /// from `viewer`, into `rolled`. Returns whether every number of it is finite.
        fn lookAhead(
            sampler: *Self,
            fleet: *track.Fleet,
            character: usize,
            given_before: []const f32,
            viewer: rbt.Pose,
        ) !bool {
            const layout: dynaflow.ChunkLayout = sampler.layout;
            const width: usize = layout.action_width;
            const block_width: usize = dynaflow.blockWidth(layout.feature_count);
            const clip_index: usize = fleet.clip_of[character];
            var clock: rbt.ReferenceClock = fleet.clockOf(character);
            sampler.apart.take(fleet, character, given_before);
            for (0..layout.decisions) |decision| {
                const chosen: []const f32 = sampler.chunk[decision * width ..][0..width];
                clock = try sampler.apart.decide(fleet, clip_index, clock, chosen, sampler.settings.shares);
                const block: []f32 = sampler.rolled[decision * block_width ..][0..block_width];
                dynaflow.rolledBlockOfData(fleet, sampler.apart.data, sampler.rule, sampler.scratch, viewer, block);
            }
            sampler.look_aheads += 1;
            for (sampler.rolled) |number| {
                if (!isFinite(number)) {
                    return false;
                }
            }
            return true;
        }
    };
}

// =============================================================================
// THE CHUNK POLICY AS AN ACTOR (5.8, DF8): what the judge runs, and the lab will
// =============================================================================

/// HOW AN ACTOR PLAYS (`ChunkActor`): its sampler - tracking's t0 = 0.99 in one step by default, and the decision's
/// filter its choices are blended through, the learner's - the condition's times ahead and the sites it gives, the
/// seed its chunks' noise is drawn from, and whether it replans every decision.
pub const ActorSettings = struct {
    sampler: SamplerSettings = .{},
    times_ahead: []const u32 = &.{4},
    /// THE SITES EVERY CONDITION GIVES, at every time ahead: every site, tracking's - the default; none, generation
    /// free (`dynaflow.no_site`; 12.6's 3a, `robot_dynaflow_trainer.Run.judgeGeneration`).
    site_mask: dynaflow.SiteMask = dynaflow.every_site,
    seed: u32 = 2612,
    /// THE CHUNK REPLANNED EVERY DECISION (a receding horizon): a fresh chunk drawn at each decision and only its
    /// first choice played - the policy reading the state every decision, as the tracker does - where by default a
    /// chunk's H choices are played whole, the paper's way. A judge's switch (DF8): whether a chunk's open loop is
    /// what it costs.
    replan: bool = false,
};

/// THE CHUNK POLICY AS A `track.Actor` - what the judge runs (`judge`: `track.Judging`, the same judgement as every
/// policy's), and the lab will (DF10): each character's chunk chosen at its first decision by the sampler
/// (`ChunkSampler.chunkFor`) under the settings' sites, its H choices then played one a decision through the
/// decision's filter - the given action blended as the learner blends it - and a fresh chunk, from a zero action,
/// wherever a character's episode begins (its fleet's `steps` at 0). A chunk whose sampling failed is played as zeros
/// - the servo alone - and counted (`failed_chunks`). Each character's noise is drawn from its own counter, chunk by
/// chunk: a judgement is the same whatever else runs. Borrowed: the policy and its weights. Memory: the arena's.
pub fn ChunkActor(comptime M: type) type {
    return struct {
        const Self = @This();
        const Policy = ChunkPolicy(M);
        const Sampler = ChunkSampler(M);

        /// WHAT AN ACTOR PLAYS: the policy and the weights it acts with - its slow average where it is judged (5.6) -
        /// and how its rows are made: the block rule, the layout and the condition's sites.
        pub const Played = struct {
            policy: *const Policy,
            weights: []const f32,
            rule: dynaflow.BlockRule,
            layout: dynaflow.ChunkLayout,
            sites: dynaflow.ConditionSites,
        };

        played: Played,
        settings: ActorSettings,
        sampler: Sampler,
        rng: zn.Rng,
        /// Each character's chunk (`ChunkLayout.outputWidth`), its place in it - H when a new one is due - the action
        /// given at its last decision, and the chunks drawn for it.
        chunks: []f32,
        places: []u32,
        given: []f32,
        chunks_drawn: []u32,
        /// One chunk's noise, one condition, and every time ahead's mask: the settings' sites
        /// (`ActorSettings.site_mask`).
        noise: []f32,
        condition: []f32,
        time_masks: []dynaflow.SiteMask,
        /// The chunks whose sampling failed, played as zeros.
        failed_chunks: u32 = 0,

        /// An actor for the characters of `fleet` - the fleet it will be handed, or one of the same model and
        /// characters.
        pub fn init(
            arena: Allocator,
            fleet: *track.Fleet,
            played: Played,
            settings: ActorSettings,
        ) !Self {
            const characters: usize = fleet.options.envs;
            const layout: dynaflow.ChunkLayout = played.layout;
            assertf(fleet.action_width == layout.action_width, @src(), "an actor of {d} choices for a fleet of {d}", .{
                layout.action_width,
                fleet.action_width,
            });
            const sampler: Sampler = try .init(arena, fleet, played.rule, layout, settings.sampler);
            const places: []u32 = try arena.alloc(u32, characters);
            @memset(places, @intCast(layout.decisions));
            const given: []f32 = try arena.alloc(f32, characters * layout.action_width);
            @memset(given, 0);
            const chunks_drawn: []u32 = try arena.alloc(u32, characters);
            @memset(chunks_drawn, 0);
            const time_masks: []dynaflow.SiteMask = try arena.alloc(dynaflow.SiteMask, settings.times_ahead.len);
            @memset(time_masks, settings.site_mask);
            const chunk_actor: Self = .{
                .played = played,
                .settings = settings,
                .sampler = sampler,
                .rng = zn.Rng.init(settings.seed),
                .chunks = try arena.alloc(f32, characters * layout.outputWidth()),
                .places = places,
                .given = given,
                .chunks_drawn = chunks_drawn,
                .noise = try arena.alloc(f32, layout.chunkWidth()),
                .condition = try arena.alloc(f32, dynaflow.conditionWidth(settings.times_ahead)),
                .time_masks = time_masks,
            };
            return chunk_actor;
        }

        /// AN ACTOR FOR `characters` CHARACTERS of the fleets made with `options` on `clip`, before any is made - the
        /// recovery probe's, which makes its own fleets (`track.probeRecovery`; four characters a start at most,
        /// `track.RecoveryProbe.charactersFor`): the actor made on a fleet of that many, made only to size it.
        /// Memory: the actor's in `arena`; the sizing fleet's in `gpa`, freed before this returns.
        pub fn initSized(
            gpa: Allocator,
            arena: Allocator,
            m: *rbt.Model,
            clip: *const dance.Clip,
            options: track.Fleet.Options,
            characters: usize,
            played: Played,
            settings: ActorSettings,
        ) !Self {
            var sizing_options: track.Fleet.Options = options;
            sizing_options.envs = characters;
            const clips = [_]*const dance.Clip{clip};
            const sizing: *track.Fleet = try track.Fleet.init(gpa, m, &clips, sizing_options);
            defer sizing.deinit();
            return Self.init(arena, sizing, played, settings);
        }

        /// The actor as the judge takes it.
        pub fn actor(self: *Self) track.Actor {
            const own_actor: track.Actor = .{ .context = self, .act = actOf };
            return own_actor;
        }

        /// Character `character`'s row of `numbers`, `width` a character.
        fn rowOf(numbers: []f32, character: usize, width: usize) []f32 {
            return numbers[character * width ..][0..width];
        }

        /// EVERY CHARACTER's ACTION FOR THE DECISION `fleet` TAKES NEXT, into `actions` (this type's head).
        fn actOf(context: *anyopaque, fleet: *track.Fleet, actions: []f32) void {
            const self: *Self = @ptrCast(@alignCast(context));
            const layout: dynaflow.ChunkLayout = self.played.layout;
            const width: usize = layout.action_width;
            const chunk_decisions: u32 = @intCast(layout.decisions);
            const joint_numbers: usize = rbt.actionSize(fleet.m);
            const shares: track.DecisionShares = self.settings.sampler.shares;
            for (0..fleet.options.envs) |character| {
                const given: []f32 = rowOf(self.given, character, width);
                // A fresh episode: no action before it, and a chunk of its own.
                if (fleet.steps[character] == 0) {
                    // An episode begun: from the fleet's own action before, as the learner's (`Learner.actWindow`).
                    @memcpy(given, fleet.actionBefore(character));
                    self.places[character] = chunk_decisions;
                }
                if (self.places[character] == chunk_decisions or self.settings.replan) {
                    self.drawChunk(fleet, character);
                    self.places[character] = 0;
                }
                const chunk: []f32 = rowOf(self.chunks, character, layout.outputWidth());
                const chosen: []const f32 = chunk[self.places[character] * width ..][0..width];
                for (given, chosen, 0..) |*given_number, choice, number| {
                    given_number.* = rbt.givenAtDecision(choice, given_number.*, shares.of(number, joint_numbers));
                }
                @memcpy(rowOf(actions, character, width), given);
                self.places[character] += 1;
            }
        }

        /// Character `character`'s next chunk: its noise, the condition under the settings' sites, the sampler's
        /// choices.
        fn drawChunk(self: *Self, fleet: *track.Fleet, character: usize) void {
            const played: Played = self.played;
            const width: usize = played.layout.action_width;
            const drawn: u32 = @intCast(character);
            dynaflow.WindowDraw.noiseInto(self.rng, 0, drawn, self.chunks_drawn[character], self.noise);
            self.chunks_drawn[character] += 1;
            dynaflow.conditionInto(
                fleet,
                character,
                played.rule,
                played.sites,
                self.sampler.scratch,
                self.settings.times_ahead,
                self.time_masks,
                self.condition,
            );
            const chunk: []f32 = rowOf(self.chunks, character, played.layout.outputWidth());
            self.sampler.chunkFor(
                fleet,
                played.policy,
                played.weights,
                character,
                self.noise,
                self.condition,
                rowOf(self.given, character, width),
                chunk,
            ) catch {
                self.failed_chunks += 1;
                @memset(chunk, 0);
            };
        }

        /// THE JUDGEMENT OF A CHUNK POLICY on `clip` from `starts` (frames), start to finish: `track.Judging` - the
        /// judgement every policy gets (`track.judge`) - with this actor playing. Memory: the judging's in `gpa`,
        /// freed; the actor's in `arena`.
        pub fn judge(
            gpa: Allocator,
            arena: Allocator,
            m: *rbt.Model,
            clip: *const dance.Clip,
            options: track.Fleet.Options,
            starts: []const usize,
            played: Played,
            settings: ActorSettings,
        ) !track.Judgement {
            var judging: track.Judging = try .init(gpa, m, clip, options, starts);
            defer judging.deinit();
            var chunk_actor: Self = try .init(arena, judging.fleet, played, settings);
            const done: bool = judging.advance(chunk_actor.actor(), clip.frame_count);
            assertf(done, @src(), "a chunk policy's judgement unfinished after {d} steps", .{clip.frame_count});
            return judging.result;
        }
    };
}
