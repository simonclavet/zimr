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
const character_input = @import("character_input.zig");
const dance = @import("robot_dance.zig");
const resident = @import("robot_track_resident.zig");
const robot_critic = @import("robot_critic.zig");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const Random = std.Random;
const Io = std.Io;
const NetworkFile = kit_mlp.NetworkFile;
const CharacterInput = character_input.CharacterInput;
const assertf = zm.assertf;
const assertUnreachable = zm.assertUnreachable;
const isFinite = zm.isFinite;
const nan = zm.nan;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const lerp = zm.lerp;
const pi = zm.pi;
const _f32 = zm._f32;
const _f64 = zm._f64;
const sqrt = zm.sqrt;
const xPredictionStep = zn.xPredictionStep;
const polyakWarmDecay = zm.polyakWarmDecay;
const _u32 = zm._u32;
const inf = zm.inf;
const splat = zm.splat;
const Vec = zm.Vec;

/// THE CHUNK POLICY's OPTIMISER STEP: Adam's second moment's decay, and the form - the kit's plain Adam (null, DF3's
/// first form), or N4a's policy's (`kit_mlp.ClippedMlp`: the gradient's whole length bounded, then each number, Muon on
/// the hidden-to-hidden matrix where asked). The trainer gives it N4a's own numbers, read from the recipe as N4a reads
/// them (`robot_dynaflow_trainer.Shared`), so the two learners' regressions differ only in what they regress.
pub const PolicyStep = struct {
    beta2: f32 = 0.999,
    clipped: ?kit_mlp.ClippedMlp = null,
};

/// THE CHUNK POLICY's FORWARD ON THE HOST, apart from the kit (robotgpu_plan.md 4.9, PH2): the layers' widths - the
/// input's first, the two hidden, the head's last - and its scratch, two layers' numbers. What the judge's actor
/// runs (`ChunkPolicy.act` hands it the policy's weights) and what a page runs with no kit at all: one forward, so that
/// the two cannot drift. Each sum begins at its bias and adds its inputs in order, as the kit's dense kernel does
/// (`zn_mlp.dense_fwd`), the hidden layers through `zm.tanh` - the kit's own tanh (`zn_mlp.activate`) - so the host's
/// numbers are the kit's, to the bit.
///
/// SEVERAL ROWS GO THROUGH A LAYER TOGETHER (`rows_at_once`). A night's policy has 12 MB of weights, more than a core's
/// own caches hold: read again for every row, by fourteen threads, they are what the threads wait for, and not the sums
/// (Dec 28: 350 ms of a training round of 1.5 s). Together, four weight rows are fetched once and lie near for all of
/// them:
///
///     four rows of the weights:  row 1's sums, row 2's sums, .. row 8's      then the next four
pub const HostForward = struct {
    /// How many rows go through a layer together, at most.
    pub const rows_at_once: usize = 8;

    widths: [4]u32,
    /// `rows_at_once` rows of the widest layer, twice.
    scratch: [2][]f32,
    /// ITS WEIGHTS WHERE THEY LIE IN A PLAYER's FILE, as many as `weightCount`: then `act` reads these, and is handed
    /// none. In bfloat16 they are half the bytes of the same numbers widened, there is nothing to do before the first
    /// look, and a look is no slower, for each number is widened as it is multiplied: 0.35 ms for 0.44 in V8, the
    /// network of 3.1 million weights that the walker's game plays, on a cloud machine.
    in_file: ?NetworkFile.Numbers = null,
    /// ANOTHER LAST LAYER THAN ITS WEIGHTS HAVE, as many numbers as `headCount`, where they lie in a file of their own:
    /// whoever learns by trial learns that layer alone (`last_layer.zig`), and it is 461 KB of a player's 6.2 MB.
    head_in_file: ?NetworkFile.Numbers = null,

    /// Two hidden layers of `hidden` between `inputs` and `outputs`; its scratch from `gpa`.
    pub fn init(gpa: Allocator, inputs: u32, hidden: u32, outputs: u32) !HostForward {
        const widest: usize = @max(hidden, outputs);
        const first_layer: []f32 = try gpa.alloc(f32, rows_at_once * widest);
        errdefer gpa.free(first_layer);
        const second_layer: []f32 = try gpa.alloc(f32, rows_at_once * widest);
        const forward: HostForward = .{
            .widths = .{ inputs, hidden, hidden, outputs },
            .scratch = .{ first_layer, second_layer },
        };
        return forward;
    }

    pub fn deinit(forward: *HostForward, gpa: Allocator) void {
        gpa.free(forward.scratch[1]);
        gpa.free(forward.scratch[0]);
        forward.* = undefined;
    }

    /// How many numbers its weights are: each layer's matrix and its biases, laid as the kit lays them.
    pub fn weightCount(forward: *const HostForward) usize {
        var count: usize = 0;
        for (0..3) |layer| {
            const in_width: usize = forward.widths[layer];
            const out_width: usize = forward.widths[layer + 1];
            count += in_width * out_width + out_width;
        }
        return count;
    }

    /// How many of those are its last layer's, which lie at their end.
    pub fn headCount(forward: *const HostForward) usize {
        return @as(usize, forward.widths[2] + 1) * forward.widths[3];
    }

    /// Each row of `inputs` (`widths[0]` numbers a row) through the layers of `weights` - the mirror, the average, or
    /// any weights laid as the kit lays them - into `out` (`widths[3]` a row). Its own (`in_file`) where it has them,
    /// and in either case with another last layer where it has one (`head_in_file`).
    pub fn act(
        forward: *const HostForward,
        weights: []const f32,
        inputs: []const f32,
        out: []f32,
    ) void {
        const in_file: NetworkFile.Numbers = forward.in_file orelse {
            return forward.actBy([]const f32, weights, inputs, out);
        };
        assertf(weights.len == 0, @src(), "HostForward.act: {d} weights beside its own", .{weights.len});
        switch (in_file) {
            inline else => |numbers| forward.actBy(@TypeOf(numbers), numbers, inputs, out),
        }
    }

    /// `act` by weights of either kind, `Weights` a slice of f32 or of bfloat16's bits.
    fn actBy(
        forward: *const HostForward,
        comptime Weights: type,
        weights: Weights,
        inputs: []const f32,
        out: []f32,
    ) void {
        const input_width: usize = forward.widths[0];
        const output_width: usize = forward.widths[3];
        const rows: usize = inputs.len / input_width;
        const sizes_match: bool = weights.len == forward.weightCount() and inputs.len == rows * input_width and
            out.len == rows * output_width;
        assertf(sizes_match, @src(), "HostForward.act: {d} weights, {d} inputs, {d} outputs for {d} rows", .{
            weights.len,
            inputs.len,
            out.len,
            rows,
        });
        var first: usize = 0;
        while (first < rows) : (first += rows_at_once) {
            const end: usize = @min(first + rows_at_once, rows);
            const together: []const f32 = inputs[first * input_width .. end * input_width];
            forward.actTogether(Weights, weights, together, out[first * output_width .. end * output_width]);
        }
    }

    /// WHAT ROW `row` FELT, of the last `rows_at_once` rows or fewer that `act` was given: the outputs of the layer
    /// before the last one.
    pub fn feelings(forward: *const HostForward, row: usize) []const f32 {
        const width: usize = forward.widths[2];
        return forward.scratch[1][row * width ..][0..width];
    }

    /// A weight as it is multiplied.
    inline fn widened(weight: anytype) f32 {
        return if (@TypeOf(weight) == u16) zm.bfloat16ToFloat(weight) else weight;
    }

    /// `actBy` on `rows_at_once` rows or fewer.
    fn actTogether(
        forward: *const HostForward,
        comptime Weights: type,
        weights: Weights,
        inputs: []const f32,
        out: []f32,
    ) void {
        const row_count: usize = inputs.len / forward.widths[0];
        var layer_inputs: []const f32 = inputs;
        var weights_at: usize = 0;
        for (0..2) |layer| {
            const out_width: usize = forward.widths[layer + 1];
            const layer_count: usize = @as(usize, forward.widths[layer] + 1) * out_width;
            const layer_outputs: []f32 = forward.scratch[layer][0 .. row_count * out_width];
            throughLayer(Weights, weights[weights_at..][0..layer_count], layer_inputs, layer_outputs, out_width);
            for (layer_outputs) |*output| {
                output.* = zm.tanh(output.*);
            }
            weights_at += layer_count;
            layer_inputs = layer_outputs;
        }
        const output_width: usize = forward.widths[3];
        const head: NetworkFile.Numbers = forward.head_in_file orelse {
            return throughLayer(Weights, weights[weights_at..], layer_inputs, out, output_width);
        };
        switch (head) {
            inline else => |numbers| throughLayer(@TypeOf(numbers), numbers, layer_inputs, out, output_width),
        }
    }

    /// ONE LAYER, its matrix and its biases after it: the rows of `inputs` into those of `outputs`, `out_width` each.
    fn throughLayer(
        comptime Weights: type,
        weights: Weights,
        inputs: []const f32,
        outputs: []f32,
        out_width: usize,
    ) void {
        const row_count: usize = outputs.len / out_width;
        const in_width: usize = weights.len / out_width - 1;
        const matrix: Weights = weights[0 .. in_width * out_width];
        const biases: Weights = weights[in_width * out_width ..][0..out_width];
        for (0..row_count) |row| {
            for (outputs[row * out_width ..][0..out_width], biases) |*sum, bias| {
                sum.* = widened(bias);
            }
        }
        // Every sum at once, four inputs at a time: each output still begins at its bias and adds its inputs in
        // order - the kit's order, to the bit - while the weights are read four rows at a time, in the order they
        // lie. (Column by column, each read strode a row of the weights: DF8's first run spent most of its round
        // there. A row at a time, every sum was fetched and put back for each input.)
        const by_four: usize = in_width - in_width % 4;
        var first: usize = 0;
        while (first < by_four) : (first += 4) {
            const four_rows: Weights = matrix[first * out_width ..][0 .. 4 * out_width];
            const row_0: Weights = four_rows[0..out_width];
            const row_1: Weights = four_rows[out_width..][0..out_width];
            const row_2: Weights = four_rows[2 * out_width ..][0..out_width];
            const row_3: Weights = four_rows[3 * out_width ..][0..out_width];
            for (0..row_count) |row| {
                // Copied: a compiler that has to think of them as changed by the sums does those one by one.
                const four: [4]f32 = inputs[row * in_width + first ..][0..4].*;
                const sums: []f32 = outputs[row * out_width ..][0..out_width];
                for (sums, row_0, row_1, row_2, row_3) |*sum, weight_0, weight_1, weight_2, weight_3| {
                    const with_two: f32 = sum.* + four[0] * widened(weight_0) + four[1] * widened(weight_1);
                    sum.* = with_two + four[2] * widened(weight_2) + four[3] * widened(weight_3);
                }
            }
        }
        for (by_four..in_width) |input_index| {
            const weights_row: Weights = matrix[input_index * out_width ..][0..out_width];
            for (0..row_count) |row| {
                const input: f32 = inputs[row * in_width + input_index];
                for (outputs[row * out_width ..][0..out_width], weights_row) |*sum, weight| {
                    sum.* += input * widened(weight);
                }
            }
        }
    }
};

/// THE HEADING FRAME CHARACTER `character` STANDS IN (`dynaflow.headingFrame`): what its order or its input is seen
/// from.
fn characterFrame(fleet: *const track.Fleet, character: usize) rbt.Pose {
    const data: *const rbt.Data = &fleet.data[character];
    const root: rbt.Pose = .{
        .pos = data.body_positions[fleet.root],
        .rot = data.body_orientations[fleet.root],
    };
    return dynaflow.headingFrame(fleet, root);
}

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

/// THE POLICY's FILE's TWO BLOCKS (`ChunkPolicy.encodeFile`): the trained weights, and their slow average - names of
/// no kit, so that a reader with none finds them (a page's player, `robot_dynaflow_trainer.Player`).
pub const trained_block: []const u8 = "chunk_policy";
pub const average_block: []const u8 = "chunk_policy_average";
/// The last layer of such an average, alone in a file (`robot_dynaflow_trainer.Player.encodeHead`).
pub const head_block: []const u8 = "chunk_policy_average_head";

/// THE CHUNK POLICY (5.3, DF3): [the chunk's row, `dynaflow.ChunkLayout.inputWidth`] -> [H choices,
/// `ChunkLayout.outputWidth`], a `kit_mlp.KitMlp` of two tanh layers and a linear head on `pipe`. Trained on the kit
/// (`regress`); acted on the host from the mirror of its weights (`act`), or from their slow average - what the judge
/// reads (5.6). Generic over the kit's kernel module, as `KitMlp` is.
pub fn ChunkPolicy(comptime M: type) type {
    return struct {
        const Self = @This();
        const Network = kit_mlp.KitMlp(M);
        const Pipe = compute_host.Compute(M);

        network: *Network,
        layout: dynaflow.ChunkLayout,
        settings: PolicySettings,
        /// The trained weights as the host last saw them (`regress`), and their slow average: every layer's W,
        /// [in][out], then its bias, end to end - the kit's own order.
        mirror: []f32,
        average: []f32,
        /// Its forward on the host (`HostForward`): the layers' widths, the input's first and the head's last, and its
        /// scratch.
        host: HostForward,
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
            const host: HostForward = try .init(gpa, spec.inputs, hidden, spec.outputs);
            assertf(host.weightCount() == mirror.len, @src(), "the host's {d} weights, the kit's {d}", .{
                host.weightCount(),
                mirror.len,
            });
            const policy: Self = .{
                .network = network,
                .layout = layout,
                .settings = settings,
                .mirror = mirror,
                .average = average,
                .host = host,
                .gpa = gpa,
            };
            return policy;
        }

        pub fn deinit(policy: *Self) void {
            const gpa: Allocator = policy.gpa;
            policy.host.deinit(gpa);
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
            policy.host.act(weights, inputs, out);
        }

        /// ONE STEP OF THE REGRESSION on the kit: `rows` (`PolicySettings.rows`) rows of inputs, each pulled toward
        /// its row of `targets` by the mean squared error and Adam (`KitMlp.setBatch`, `trainSteps`). Returns the loss
        /// before the step where `reads_loss` asks for it - else 0, the device left to go on by itself: a number read
        /// back waits for the step. With `last` - the round's last step - the weights come back with it, into the
        /// mirror and the kit's own host copy, and the slow average takes them in (`average_keep`).
        ///
        /// Both come back BY REQUEST, waited for (`requestRange`): `KitMlp.trainStep` reads with `readLatest`, which
        /// on a device hands back nothing until an earlier submission's copy has landed - the twin's tests never see
        /// that, a device's first round does. The request is the same snapshot on the twin.
        pub fn regress(
            policy: *Self,
            inputs: []const f32,
            targets: []const f32,
            reads_loss: bool,
            last: bool,
        ) !f32 {
            const network: *Network = policy.network;
            network.setBatch(inputs, targets);
            network.trainSteps(1);
            if (!reads_loss and !last) {
                return 0;
            }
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
        /// 0 a tracker's offsets on the reference, 1 a pose, 2 a move from the body's own pose). Weights read under
        /// another command would act wrong without a word: their widths are the same.
        pub fn fileShape(policy: *const Self, command: track.CommandForm) [8]u32 {
            const layout: dynaflow.ChunkLayout = policy.layout;
            const shape: [8]u32 = .{
                policy.host.widths[0],
                policy.host.widths[1],
                policy.host.widths[3],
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
            try policy.readFileToldMore(gpa, bytes, command, 0);
        }

        /// `readFile`, OF ONE WHO WAS TOLD LESS: the last `more` numbers of this policy's condition are ones that the
        /// file's network has no inputs for. They come in with weights of 0, so that this policy begins by choosing
        /// what the file's does, whatever those numbers say, and learns from there what they are good for.
        pub fn readFileToldMore(
            policy: *Self,
            gpa: Allocator,
            bytes: []const u8,
            command: track.CommandForm,
            more: usize,
        ) !void {
            var shape: [8]u32 = policy.fileShape(command);
            // the row's width and, in it, the condition's (`fileShape`)
            shape[0] -= @intCast(more);
            shape[5] -= @intCast(more);
            // The first layer comes first: for each input as many weights as it has hidden numbers.
            const hidden: usize = policy.host.widths[1];
            const new_from: usize = (policy.layout.stateAt() - more) * hidden;
            const new_until: usize = policy.layout.stateAt() * hidden;
            const stored_count: usize = policy.mirror.len - (new_until - new_from);
            const numbers: []f32 = try gpa.alloc(f32, 2 * stored_count);
            defer gpa.free(numbers);
            const trained: []f32 = numbers[0..stored_count];
            const averaged: []f32 = numbers[stored_count..];
            try NetworkFile.readBlock(bytes, trained_block, &shape, trained);
            try NetworkFile.readBlock(bytes, average_block, &shape, averaged);
            const usable: bool = robot_critic.allFinite(trained) and robot_critic.allFinite(averaged);
            if (!usable) {
                return error.ChunkPolicyNotFinite;
            }
            for ([2][]f32{ policy.mirror, policy.average }, [2][]const f32{ trained, averaged }) |own, stored| {
                @memcpy(own[0..new_from], stored[0..new_from]);
                @memset(own[new_from..new_until], 0);
                @memcpy(own[new_until..], stored[new_from..]);
            }
            policy.network.setParameters(policy.mirror);
            policy.average_is_warm = true;
        }

        /// THE LIMBS' STIFFNESSES IN ANOTHER MEASURE: each of them from now on `scale` times the number that it was,
        /// the policy choosing the same springs as before. The stiffnesses stand after `joint_numbers` joints' numbers,
        /// in each choice and in the action before, which the policy reads: what its last layer answers there is
        /// multiplied, and what its first layer makes of it is divided. The trained weights and their average alike.
        pub fn measureStiffnessesAnew(
            policy: *Self,
            joint_numbers: usize,
            scale: f32,
        ) void {
            const layout: dynaflow.ChunkLayout = policy.layout;
            const hidden: usize = policy.host.widths[1];
            const output_width: usize = layout.outputWidth();
            for ([_][]f32{ policy.mirror, policy.average }) |weights| {
                for (joint_numbers..layout.action_width) |number| {
                    const input: usize = layout.actionBeforeAt() + number;
                    for (weights[input * hidden ..][0..hidden]) |*weight| {
                        weight.* /= scale;
                    }
                }
                // The last layer is the weights' end: a row of the outputs for each hidden number, then the biases.
                const last_layer: []f32 = weights[weights.len - (hidden + 1) * output_width ..];
                for (last_layer, 0..) |*weight, index| {
                    const number: usize = (index % output_width) % layout.action_width;
                    if (number >= joint_numbers) {
                        weight.* *= scale;
                    }
                }
            }
            policy.network.setParameters(policy.mirror);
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
    /// THE STEPS' SIZES TOLD (the shortcut's sampler, DF13; `Shortcut`): each step's row says the step's own size -
    /// one jump of 1 from the noise at one step - where by default it says 0, the instantaneous flow the windows
    /// train. For a policy taught to jump.
    tells_jump: bool = false,
    /// The learner's filter (`Options.filter`, `Options.stiffness_filter`).
    shares: track.DecisionShares = .{ .offsets = 0.25, .stiffnesses = 0.5 },
};

/// WHERE A ROLLED CHUNK's BLOCKS GO (`ChunkSampler.rollScored`): the viewer they are seen from - a character's root
/// where its chunk began - and the blocks (`ChunkLayout.chunkWidth`).
pub const RolledView = struct {
    viewer: rbt.Pose,
    blocks: []f32,
};

/// X1*'s TWO WEIGHTS (`ChunkSampler.shortcutTarget`). Two half jumps of D from X_t at flow time t, each moving its
/// point toward its own half's X1-hat (`zn.xPredictionStep`) - A, then B - land at X''; then
/// X1* = X_t + (1 - t) (X'' - X_t) / D, written in A and B, is
///
///     X1* = a A + b B,   a = (1 - t - D) / (2 (1 - t - D/2)),   b = (1 - t) / (2 (1 - t - D/2))
///
/// - X_t's own part cancels, and a + b = 1: X1* is a weighted mean of the two rolls, the second weighed at least as
/// much (all of it where the jump ends at t = 1). Where X1*'s decisions put the bodies in the world is then the same
/// mean of where the two rolls put them: what a jumping chunk's world positions term aims at (robotgpu_plan.md v9's
/// F2b).
pub const ShortcutWeights = struct {
    first_half: f32,
    second_half: f32,

    /// The weights of a jump of `jump` from flow time `time`.
    pub fn of(time: f32, jump: f32) ShortcutWeights {
        const path_left: f32 = 1 - time;
        const left_after_first_half: f32 = path_left - jump / 2;
        const weights: ShortcutWeights = .{
            .first_half = (path_left - jump) / (2 * left_after_first_half),
            .second_half = path_left / (2 * left_after_first_half),
        };
        return weights;
    }
};

/// THE SAMPLER (5.8, F4): a character's chunk - its H choices - by K Euler steps of the x-prediction flow from t0 to 1.
/// Step i reads the flow's point X at t_i = t0 + (1 - t0) i / K in the chunk policy's row (`chunkRowAtPointInto`), and
/// the policy writes a chunk. Each step but the last rolls that chunk on a copy of the character
/// (`track.CharacterApart`: the true physics, the fleet's character untouched) and reads where it led - X1-hat, its
/// blocks seen from the character's root now, as X_1's are - and moves X toward it, number by number
/// `zn.xPredictionStep`: X <- X + (t_(i+1) - t_i) / (1 - t_i) (X1-hat - X). The last step's chunk is the one played.
/// The last look-ahead's X1-hat is kept (`rolled`) for warm starts and surprise (DF14) - of the last chunk sampled,
/// which under best of N need not be the one played. A look-ahead whose physics broke - a number of X1-hat not finite -
/// ends the steps: the chunk last written is played. ANY FLEET OF THE MODEL: the fleet is the call's (`chunkFor`), so
/// one sampler serves the learner's fleet, the judge's and the lab's alike; the one it is made with only sizes its
/// copy. Memory: the arena's.
pub const ChunkSampler = struct {
    const Self = @This();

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
    /// What is under the last look's chunk, where the layout leans (`leanOnLeader`).
    lean: []f32,
    /// THE BODIES IN THE WORLD after each decision of the last roll - a look-ahead's or `rollScored`'s - the body
    /// count a decision: where the roll's blocks put them (robotgpu_plan.md v9's F2b). And the shortcut's first
    /// half's, kept while its second half rolls (`shortcutTarget`).
    rolled_positions: []Vec,
    first_half_positions: []Vec,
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
        // Steps told their sizes are the shortcut's jumps, taught from the noise's grid: from t0 = 0 alone.
        assertf(!settings.tells_jump or settings.start_time == 0, @src(), "a sampler telling its steps' " ++
            "sizes from t0 = {d}", .{settings.start_time});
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
            .lean = try arena.alloc(f32, layout.outputWidth()),
            .rolled_positions = try arena.alloc(Vec, layout.decisions * m.body_count),
            .first_half_positions = try arena.alloc(Vec, layout.decisions * m.body_count),
        };
        return sampler;
    }

    /// Where decision `decision` of a roll left the copy's bodies in the world - the state its block or its score
    /// just read into the scratch (`dynaflow.rolledBlockOfData`, `track.stateOf`) - into `rolled_positions`.
    fn keepRolledPositions(sampler: *Self, decision: usize) void {
        const positions: []const Vec = sampler.scratch.simulated.positions;
        @memcpy(sampler.rolled_positions[decision * positions.len ..][0..positions.len], positions);
    }

    /// The flow time after `step` of the sampler's steps: t0 + (1 - t0) step / K - t0 at the first, 1 past the
    /// last.
    fn timeAfter(sampler: *const Self, step: usize) f32 {
        const start: f32 = sampler.settings.start_time;
        const share: f32 = _f32(step) / _f32(sampler.settings.steps);
        return start + (1 - start) * share;
    }

    /// HIS LEADER's POSE PUT UNDER THE CHUNK just answered at flow time `time`, as much of it as the layout leans him
    /// on it there (`dynaflow.Lean`): what is rolled, scored and played is the two together.
    fn leanOnLeader(
        sampler: *Self,
        fleet: *const track.Fleet,
        character: usize,
        time: f32,
    ) void {
        const layout: dynaflow.ChunkLayout = sampler.layout;
        const weight: f32 = layout.lean.weightAt(time);
        if (weight == 0) {
            return;
        }
        const filter: f32 = sampler.settings.shares.offsets;
        const scratch: dynaflow.BlockScratch = sampler.scratch;
        dynaflow.leanInto(fleet, character, sampler.rule, layout, filter, weight, scratch, sampler.lean);
        for (sampler.chunk, sampler.lean) |*choice, under| {
            choice.* += under;
        }
    }

    /// THE CHUNK FOR CHARACTER `character` of `fleet` (this type's head), from `noise` - X_0,
    /// `ChunkLayout.chunkWidth` numbers - under `condition`, the action given at the character's decision before
    /// `given_before`: the policy acting with `weights` (its mirror, or its slow average where it is judged). The H
    /// choices into `out_choices` (`ChunkLayout.outputWidth`). The character must be forward-current.
    pub fn chunkFor(
        sampler: *Self,
        fleet: *track.Fleet,
        forward: *const HostForward,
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
        const viewer: rbt.Pose = sampler.beginFlow(fleet, character, noise);
        const steps: u32 = sampler.settings.steps;
        for (0..steps) |step| {
            const time_from: f32 = sampler.timeAfter(step);
            sampler.writeRow(fleet, character, step, condition, given_before);
            forward.act(weights, sampler.row, sampler.chunk);
            sampler.leanOnLeader(fleet, character, time_from);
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

    /// The flow's point X at t0, from `noise` and the reference's chunk X_1 as character `character` stands. Returns
    /// the viewer that every block of this chunk is seen from.
    fn beginFlow(
        sampler: *Self,
        fleet: *track.Fleet,
        character: usize,
        noise: []const f32,
    ) rbt.Pose {
        track.stateOf(fleet.m, &fleet.data[character], sampler.scratch.simulated);
        const viewer: rbt.Pose = dynaflow.bodyPose(sampler.scratch.simulated.*, fleet.root);
        dynaflow.targetChunk(fleet, character, sampler.rule, sampler.scratch, viewer, sampler.clean);
        @memset(sampler.times, sampler.settings.start_time);
        dynaflow.flowPointInto(noise, sampler.clean, sampler.times, sampler.point);
        sampler.look_aheads = 0;
        return viewer;
    }

    /// What the policy reads at step `step`, the flow's point standing where it does then: into `row`.
    fn writeRow(
        sampler: *Self,
        fleet: *track.Fleet,
        character: usize,
        step: usize,
        condition: []const f32,
        given_before: []const f32,
    ) void {
        const time_from: f32 = sampler.timeAfter(step);
        @memset(sampler.times, time_from);
        // The row's jump: the step's own size where the sampler tells it (the shortcut's), else 0.
        const jump: f32 = if (sampler.settings.tells_jump) sampler.timeAfter(step + 1) - time_from else 0;
        dynaflow.chunkRowAtPointInto(
            fleet,
            character,
            sampler.rule,
            sampler.scratch,
            sampler.layout,
            sampler.point,
            sampler.times,
            jump,
            condition,
            given_before,
            sampler.row,
        );
    }

    /// ONE LOOK-AHEAD: the chunk the policy just wrote played on the copy, from where character `character` stands
    /// - its choices through the decision's filter from `given_before` - and X1-hat read after each decision, seen
    /// from `viewer`, into `rolled`, the bodies in the world into `rolled_positions`. Returns whether every number
    /// of X1-hat is finite.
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
            const data: *const rbt.Data = sampler.apart.data;
            dynaflow.rolledBlockOfData(fleet, character, data, sampler.rule, sampler.scratch, viewer, block);
            sampler.keepRolledPositions(decision);
        }
        sampler.look_aheads += 1;
        for (sampler.rolled) |number| {
            if (!isFinite(number)) {
                return false;
            }
        }
        return true;
    }

    /// HOW FAR FROM A FALL CHUNK `choices` KEEPS CHARACTER `character` (robotgpu_plan.md v9's D1, best of N): the
    /// chunk played on the copy from where the character stands - through the decision's filter from
    /// `given_before`, as a look-ahead plays one - and after each decision the copy's tracking error against the
    /// reference its drive aims at (`track.Fleet.referenceOfClock` at the copy's clock) read as SuperMimic's fall
    /// reads it: its loss fraction of the fleet's fall limits (`rbt.lossFraction`), 0 at the reference's height
    /// and lean, 1 where the fall fires. The score is minus their mean over the chunk: the higher, the further from
    /// falling the chunk kept the character - a lying one's, the nearer it rose. Minus infinity where the copy's
    /// physics broke. It reads the reference only as the judge's fall does - its root's height and its lean -
    /// which a masked condition may not have given (the root is the condition's first site; the lean is none).
    /// The character must be forward-current; the fleet's is untouched.
    pub fn chunkScore(
        sampler: *Self,
        fleet: *track.Fleet,
        character: usize,
        given_before: []const f32,
        choices: []const f32,
    ) !f32 {
        return sampler.rollScored(fleet, character, given_before, choices, null);
    }

    /// CHUNK `choices` ROLLED ON THE COPY AND SCORED (`chunkScore`'s score), and - where `rolled_view` is given -
    /// each decision's block read on the way, seen from its viewer, into its `blocks` (`ChunkLayout.chunkWidth`):
    /// the chunk's X1-hat, as a look-ahead reads one. The bodies in the world after each decision into
    /// `rolled_positions`, up to a decision whose physics broke. The character must be forward-current; the
    /// fleet's is untouched.
    pub fn rollScored(
        sampler: *Self,
        fleet: *track.Fleet,
        character: usize,
        given_before: []const f32,
        choices: []const f32,
        rolled_view: ?RolledView,
    ) !f32 {
        const layout: dynaflow.ChunkLayout = sampler.layout;
        const width: usize = layout.action_width;
        const block_width: usize = dynaflow.blockWidth(layout.feature_count);
        assertf(choices.len == layout.outputWidth(), @src(), "a chunk of {d} choices' numbers, want {d}", .{
            choices.len,
            layout.outputWidth(),
        });
        const clip_index: usize = fleet.clip_of[character];
        const clip: *const dance.Clip = fleet.clips[clip_index];
        const simulated: *track.State = sampler.scratch.simulated;
        const reference: *track.ReferenceScratch = sampler.scratch.reference;
        var clock: rbt.ReferenceClock = fleet.clockOf(character);
        sampler.apart.take(fleet, character, given_before);
        var loss_sum: f64 = 0;
        for (0..layout.decisions) |decision| {
            const chosen: []const f32 = choices[decision * width ..][0..width];
            clock = try sampler.apart.decide(fleet, clip_index, clock, chosen, sampler.settings.shares);
            if (rolled_view) |view| {
                const block: []f32 = view.blocks[decision * block_width ..][0..block_width];
                const data: *const rbt.Data = sampler.apart.data;
                dynaflow.rolledBlockOfData(fleet, character, data, sampler.rule, sampler.scratch, view.viewer, block);
            }
            track.stateOf(fleet.m, sampler.apart.data, simulated);
            fleet.readOverGround(character, simulated);
            sampler.keepRolledPositions(decision);
            track.exemptFromContact(simulated, fleet.contact_exempt);
            fleet.referenceOfClock(clip, clock, reference);
            const err: rbt.TrackingError =
                track.trackingErrorWithHead(simulated.*, reference.state, fleet.root, fleet.head, fleet.root_up);
            if (rbt.trackingBroken(err)) {
                return -inf(f32);
            }
            loss_sum += rbt.lossFraction(err, fleet.fall_limits);
        }
        const mean_loss: f64 = loss_sum / _f64(layout.decisions);
        return @floatCast(-mean_loss);
    }

    /// THE SHORTCUT's TARGET X1* (dynaflow_plan.md 11.2a, DF13; robotgpu_plan.md v9's C(a)): where one jump of
    /// `jump` from the point `point` (X_t, `ChunkLayout.chunkWidth` numbers) at flow time `time` must land for two
    /// half jumps of the policy acting with `weights` - the slow average - to be matched. Each half: the policy's
    /// chunk at the point, told `half_label` (the half's size, or 0 where the half is the instantaneous flow's own
    /// step), rolled on the copy from where character `character` stands - X1-hat, A then B - and the point moved
    /// half a jump toward it (`zn.xPredictionStep`). Where the two land is X''; then
    ///
    ///     X1* = X_t + (1 - t) (X'' - X_t) / D
    ///
    /// - the clean point one Euler step of D from X_t must aim at to land on X'' - into `out_target`. And where
    /// X1*'s decisions put the bodies in the world into `out_positions` (the body count a decision): the two
    /// rolls' bodies weighed as X1* weighs their X1-hats (`ShortcutWeights`), what the jump's world positions
    /// term aims at (robotgpu_plan.md v9's F2b). False where a roll's physics broke, both outputs untouched. The
    /// character must be forward-current; the fleet's is untouched.
    pub fn shortcutTarget(
        sampler: *Self,
        fleet: *track.Fleet,
        forward: *const HostForward,
        weights: []const f32,
        character: usize,
        point: []const f32,
        time: f32,
        jump: f32,
        half_label: f32,
        condition: []const f32,
        given_before: []const f32,
        out_target: []f32,
        out_positions: []Vec,
    ) !bool {
        const layout: dynaflow.ChunkLayout = sampler.layout;
        const sizes_fit: bool = point.len == layout.chunkWidth() and out_target.len == layout.chunkWidth() and
            out_positions.len == sampler.rolled_positions.len;
        const jump_fits: bool = jump > 0 and time >= 0 and time + jump <= 1 + 1.0e-6;
        assertf(sizes_fit and jump_fits, @src(), "a shortcut's target: a jump of {d} from t = {d}", .{
            jump,
            time,
        });
        track.stateOf(fleet.m, &fleet.data[character], sampler.scratch.simulated);
        const viewer: rbt.Pose = dynaflow.bodyPose(sampler.scratch.simulated.*, fleet.root);
        @memcpy(sampler.point, point);
        const half: f32 = jump / 2;
        const half_starts = [2]f32{ time, time + half };
        for (half_starts, 0..) |time_from, half_index| {
            @memset(sampler.times, time_from);
            dynaflow.chunkRowAtPointInto(
                fleet,
                character,
                sampler.rule,
                sampler.scratch,
                layout,
                sampler.point,
                sampler.times,
                half_label,
                condition,
                given_before,
                sampler.row,
            );
            forward.act(weights, sampler.row, sampler.chunk);
            const rolled_finite: bool = try sampler.lookAhead(fleet, character, given_before, viewer);
            if (!rolled_finite) {
                return false;
            }
            const is_first_half: bool = half_index == 0;
            if (is_first_half) {
                @memcpy(sampler.first_half_positions, sampler.rolled_positions);
            }
            const time_to: f32 = time_from + half;
            for (sampler.point, sampler.rolled) |*number, rolled_number| {
                number.* = xPredictionStep(f32, number.*, rolled_number, time_from, time_to);
            }
        }
        const scale: f32 = (1 - time) / jump;
        for (out_target, point, sampler.point) |*target, start, landed| {
            target.* = start + scale * (landed - start);
        }
        // The second half's positions are the last look-ahead's.
        const halves: ShortcutWeights = .of(time, jump);
        const first_weight: Vec = splat(halves.first_half);
        const second_weight: Vec = splat(halves.second_half);
        for (out_positions, sampler.first_half_positions, sampler.rolled_positions) |*aimed, first, second| {
            aimed.* = first_weight * first + second_weight * second;
        }
        return true;
    }
};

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

/// A JUMPING CHUNK's DRAW (`Shortcut.draw`): the flow time its row reads, the jump D it is told, and what the slow
/// average's halves are told - D / 2, or 0 at the ladder's smallest jump, whose halves are the instantaneous flow's.
pub const ShortcutDraw = struct {
    time: f32,
    jump: f32,
    half_label: f32,
};

/// THE SHORTCUT (dynaflow_plan.md 11.2a, DF13; robotgpu_plan.md v9's C(a), D25): a share of each window's characters
/// whose chunks are taught to JUMP. Such a chunk's row is X_t at a flow time on its jump's grid, told the jump D (F2's
/// slot), and its squared term's target is X1* in X_1's place (F3; `ChunkSampler.shortcutTarget`): where the slow
/// average's two half jumps, each rolled on the copy, land. The chunk is played and walked back as every other - the
/// jump's loss is the squared term with another target, through the physics - and its row is drawn `weight` times as
/// often in the regression. The toy's ladder (DF0b): jumps of 1, 1/2, ... down to 2^(1 - levels) of the flow's path,
/// the smallest one's halves the instantaneous flow's own steps.
pub const Shortcut = struct {
    /// The share of a window's characters whose chunks jump, each drawn a window (`isJumping`). 0: none - the
    /// instantaneous flow alone, the paper's training.
    share: f32 = 0,
    /// The jumps taught: 2^-level of the flow's path for each level below `levels`.
    levels: u32 = 3,
    /// How many times a jumping chunk's row is among the regression's draws, against once for every other: the jump's
    /// weight beside the return (DF0b: 3; at 1 the jump hovered at the bar).
    weight: u32 = 3,
    /// The first window a chunk may jump in, none before it: a run from scratch - every night's (Simon, Dec 6) -
    /// taught to jump once its policy tracks (robotgpu_plan.md v9's F3). 0: from the first window.
    from_window: u32 = 0,

    /// The most levels a ladder may have: its smallest jump 2^-7 of the path. X1* is X_t moved (1 - t) / D of the way
    /// to where the halves land, so a smaller jump magnifies the rounding of an f32 past use.
    pub const most_levels: u32 = 8;

    /// Whether character `character` jumps in window `window`, on the shortcut's stream `rng`: never before
    /// `from_window`, and from it as a run jumping from its first window draws.
    pub fn isJumping(shortcut: Shortcut, rng: zn.Rng, window: u32, character: u32) bool {
        const has_begun: bool = window >= shortcut.from_window;
        const window_rng: zn.Rng = rng.split(0).split(window);
        return has_begun and window_rng.unitFloat(f32, character) < shortcut.share;
    }

    /// CHUNK `chunk` OF CHARACTER `character` IN WINDOW `window`, JUMPING: its level - the jump 2^-level of the path -
    /// then its place on that jump's grid, t a multiple of the jump and t + D at most 1; each counter-based on the
    /// shortcut's stream `rng`, a pure function of (rng, window, character, chunk).
    pub fn draw(
        shortcut: Shortcut,
        rng: zn.Rng,
        window: u32,
        character: u32,
        chunk: u32,
    ) ShortcutDraw {
        const chunk_rng: zn.Rng = rng.split(1).split(window).split(character);
        const level: u32 = chunk_rng.split(0).intBelow(chunk, shortcut.levels);
        const grid_points: u32 = @as(u32, 1) << @intCast(level);
        const grid_index: u32 = chunk_rng.split(1).intBelow(chunk, grid_points);
        const jump: f32 = 1 / _f32(grid_points);
        const is_smallest_jump: bool = level + 1 == shortcut.levels;
        const drawn: ShortcutDraw = .{
            .time = jump * _f32(grid_index),
            .jump = jump,
            .half_label = if (is_smallest_jump) 0 else jump / 2,
        };
        return drawn;
    }
};

/// SELF-TEACHING (robotgpu_plan.md v9's D3): a share of each window's characters whose chunks' X_1 is the policy's own
/// best generation where they stand. Of `candidates` chunks generated from noise by the slow average under the chunk's
/// condition (t0 = 0, `steps` Euler steps), the one the copy keeps furthest from a fall (`ChunkSampler.rollScored`,
/// best of N's score) - its rolled states, read from the character's root as X_1 is, in the reference's chunk's place
/// as the squared term's target (F3). Flow matching on the policy's own successes: what best of N finds at play time,
/// taught back to one call. A character that jumps (`Shortcut`) does not self-teach.
pub const SelfTeaching = struct {
    /// The share of a window's characters that self-teach, each drawn a window (`isTeaching`). 0: none.
    share: f32 = 0,
    /// The chunks generated for each self-taught chunk, and the Euler steps each is generated in.
    candidates: u32 = 8,
    steps: u32 = 5,
    /// The first window a chunk may be self-taught in, none before it - as the shortcut's (`Shortcut.from_window`):
    /// a policy that generates nothing yet has no success to teach. 0: from the first window.
    from_window: u32 = 0,

    /// Whether character `character` self-teaches in window `window`, on the self-teaching's stream `rng`: never
    /// before `from_window`, and from it as a run self-teaching from its first window draws.
    pub fn isTeaching(
        teaching: SelfTeaching,
        rng: zn.Rng,
        window: u32,
        character: u32,
    ) bool {
        const has_begun: bool = window >= teaching.from_window;
        const window_rng: zn.Rng = rng.split(0).split(window);
        return has_begun and window_rng.unitFloat(f32, character) < teaching.share;
    }
};

/// REHEARSAL (robotgpu_plan.md v9's 4.11): a share of each window's characters act EXACTLY AS AT PLAY. An ordinary
/// window's row reads the reference's own chunk under the noise, and the policy looks at it once; a player's character
/// starts each chunk from noise alone and refines ITS OWN guess in several looks, every one but the last rolled on a
/// copy of him (`ChunkSampler`) - a loop no ordinary window closes (Dec 21, the day test's policy: 3.6 s on its feet
/// in five steps, 8.7 s in one, the row a window at t = 0 trains). A rehearsing character's chunks are made by that
/// sampler, with the policy as it is, no site given and the order a player would give (`dynaflow.Order.asPlayed`); its
/// last look is the chunk's row, played, scored against the reference and walked back as every other's. Where the
/// policy reads the input, it is told what its reference answers, as every other. A character that jumps (`Shortcut`)
/// or self-teaches (`SelfTeaching`) does not rehearse.
/// SOME REHEARSE FOLLOWING (`following_share`): given every site, as he is played behind motion matching
/// (`robot_course.Way.from_noise`). Measured Dec 22 on a policy that had rehearsed only alone, on a gentle stick: a
/// fall every 212 s alone; behind motion matching every 23 s in the tracking regime, every 52 s from noise.
pub const Rehearsal = struct {
    /// The share of a window's characters that rehearse, each drawn a window (`stepsOf`). 0: none.
    share: f32 = 0,
    /// Of those, the share that plays in ONE step - the noise looked at once: the motion's middle, what a walk or a
    /// rise asks for. The others play in `steps`: a motion of their own, what a dance asks for.
    one_step_share: f32 = 0.5,
    steps: u32 = 5,
    /// How much of the noise a one-step chunk begins from. At t = 0 the noise says nothing of the motion: it only
    /// disturbs (Dec 21, the day test's policy in one step: 4 of 32 on their feet after 20 s at the whole of it, 28 at
    /// a quarter). Not 0: characters who stand alike would all move alike.
    one_step_noise: f32 = 0.25,
    /// Of those who rehearse, the share that follows, told where to be: in `following_steps`.
    following_share: f32 = 0,
    following_steps: u32 = 1,
    /// WHOEVER HAS TO SAVE HIMSELF REHEARSES IT (`dynaflow.WindowDraw.savesHimself`): his chunk is made in so many
    /// steps, whatever his window drew, as a player's is whose pose is that far from his leader's. 0: it is an ordinary
    /// row, at a flow time drawn from the whole range.
    /// WHY. An ordinary row lies between the noise and his reference's own chunk; a player's lies between the noise and
    /// his own last guess, and he had not read one like it in the hours where most fell (Dec 24, robotgpu_plan.md
    /// 4.26 b).
    saving_steps: u32 = 0,

    /// Whether anybody rehearses at all.
    pub fn isAsked(rehearsal: Rehearsal) bool {
        return rehearsal.share > 0 or rehearsal.saving_steps > 0;
    }

    /// In how many Euler steps character `character`'s chunks are played in window `window` - 0: it does not rehearse
    /// - on the rehearsal's stream `rng`.
    pub fn stepsOf(rehearsal: Rehearsal, rng: zn.Rng, window: u32, character: u32) u32 {
        const window_rng: zn.Rng = rng.split(window);
        const rehearses: bool = window_rng.split(0).unitFloat(f32, character) < rehearsal.share;
        if (!rehearses) {
            return 0;
        }
        if (rehearsal.isFollowing(rng, window, character)) {
            return rehearsal.following_steps;
        }
        const in_one_step: bool = window_rng.split(1).unitFloat(f32, character) < rehearsal.one_step_share;
        return if (in_one_step) 1 else rehearsal.steps;
    }

    /// Whether character `character` follows in window `window`, if it rehearses at all.
    pub fn isFollowing(
        rehearsal: Rehearsal,
        rng: zn.Rng,
        window: u32,
        character: u32,
    ) bool {
        return rng.split(window).split(2).unitFloat(f32, character) < rehearsal.following_share;
    }
};

/// GOING ON (robotgpu_plan.md v10's 4.10): a share of each window's characters are NOT PUT BACK on their reference when
/// they stray from it (`track.Task.drift_end`, `track.Fleet.goes_on`). Their episode ends there as another's does, and
/// the next begins where they are, with a motion that begins on their body (`Answerer`): until they fall they go on
/// from where their own choices took them, as a player's character must. The others are put back on a perfect pose, and
/// a policy that cannot follow yet learns it from that first: nobody goes on before `from_hours`.
/// NOT WHAT TO TRAIN WITH, measured Dec 22: answered the moment he strays, straying costs him nothing. Two runs from
/// one policy, round 1,440 of one put back all along, who fell every 3 s alone. With this, 625 rounds later, still
/// every 3.6 s through the judge's course and every 2.5 behind a gentle stick, at one and a half times the speed asked.
/// With nobody's episode ended for straying (`robot_dynaflow_trainer.Recipe.deviation_end` out of reach), so that he is
/// held against his motion to the round's end however far he is, 360 rounds later: every 21 s and every 62, at the
/// speed asked.
pub const GoingOn = struct {
    /// The share of them, once it is open. 0: every one is put back.
    share: f32 = 0,
    /// The hours of training before which nobody goes on.
    from_hours: f32 = 0,
    /// From then the share opens along a straight line, to all of it this many hours into the training. Not past
    /// `from_hours`: all of it at once.
    full_hours: f32 = 0,

    /// How much of the share is open `hours` into the training, from 0 to 1.
    pub fn openAt(going_on: GoingOn, hours: f32) f32 {
        const hours_to_open: f32 = going_on.full_hours - going_on.from_hours;
        const opens_along_a_line: bool = hours_to_open > 0;
        if (opens_along_a_line) {
            return clamp01((hours - going_on.from_hours) / hours_to_open);
        }
        return if (hours >= going_on.from_hours) 1 else 0;
    }

    /// Whether character `character` goes on in window `window`, `hours` into the training, on the stream `rng`.
    pub fn isGoingOn(
        going_on: GoingOn,
        rng: zn.Rng,
        window: u32,
        character: u32,
        hours: f32,
    ) bool {
        return rng.split(window).unitFloat(f32, character) < going_on.share * going_on.openAt(hours);
    }
};

/// THE POLICY's LEARNING RATE LOWERED AS THE TRAINING GOES ON, along half a cosine: whole until `from_hours` of it,
/// `to_share` of itself from `to_hours`. At one rate to its end a run swings about a level it does not leave, one
/// judgement good and the next one bad (the nights of Dec 22 and 23); nablaMimic takes its own to a tenth.
pub const RateFall = struct {
    from_hours: f32 = 0,
    /// 0: it does not fall.
    to_hours: f32 = 0,
    to_share: f32 = 0.1,

    /// What is left of the rate `hours` into the training, from 1 to `to_share`.
    pub fn at(fall: RateFall, hours: f32) f32 {
        const is_off: bool = fall.to_hours == 0;
        if (is_off) {
            return 1;
        }
        const gone: f32 = clamp01((hours - fall.from_hours) / (fall.to_hours - fall.from_hours));
        return lerp(1.0, fall.to_share, 0.5 * (1 - cosRad(pi * gone)));
    }
};

/// WHOEVER WRITES THE CHARACTERS' REFERENCES (`robot_stream.Stream`), asked in the middle of a window: a motion that
/// begins on his own body, at this moment, for every character of `fleet` that has just strayed and goes on
/// (`track.Fleet.went_on`).
pub const Answerer = struct {
    context: *anyopaque,
    answerFn: *const fn (context: *anyopaque, fleet: *track.Fleet) void,

    pub fn answer(answerer: Answerer, fleet: *track.Fleet) void {
        answerer.answerFn(answerer.context, fleet);
    }
};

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
    /// THE SHORTCUT (`Shortcut`, DF13): the characters whose chunks are taught to jump. Off by default.
    shortcut: Shortcut = .{},
    /// SELF-TEACHING (`SelfTeaching`, D3): the characters whose chunks' X_1 is the policy's own best generation. Off
    /// by default.
    self_teaching: SelfTeaching = .{},
    /// REHEARSAL (`Rehearsal`, 4.11): the characters that act as a player's do. Off by default.
    rehearsal: Rehearsal = .{},
    /// GOING ON (`GoingOn`): the characters who are not put back on their reference when they stray. Off by default;
    /// where it is on, somebody writes them another (`Learner.answerer`).
    going_on: GoingOn = .{},
    /// How the policy's rate (`policy.rate`) falls over the training's hours (`track.Fleet.training_hours`).
    rate_fall: RateFall = .{},
    /// THE DEVIATION END AS A TERMINATION (robotgpu_plan.md v9's F1): an episode the fleet ended at its deviation end
    /// (`track.Task.drift_end`: lost, not fallen) is valued 0 past its end, in the walk and the critic's targets
    /// (`gradient.Window.keepDeviationEnds`). Off: valued as an episode cut short, the window's constant of being
    /// alive.
    deviation_terminates: bool = false,
    /// The condition's times ahead, in decisions (F5: [4]).
    times_ahead: []const u32 = &.{4},
    /// THE REFERENCE TAKES A CHARACTER's PUSHES TOO (robotgpu_plan.md v9's 4.11; `track.Fleet.slideWithPush`): how long
    /// a body takes to absorb one, in seconds - at each chunk's start the reference slides to where such a body is by
    /// the chunk's middle. 0: the reference is never pushed.
    push_absorb_seconds: f32 = 0,
    /// The clips' styles, a frame each (`dynaflow.OrderBook`), which the orders name (`draws.order_draw`). Borrowed.
    order_book: dynaflow.OrderBook = .{},
    /// The input that played each frame of every clip the fleet trains on (`dynaflow.InputBook`), for a policy that
    /// reads the input (`draws.input_draw`). Borrowed: a slot's may be written again between two rounds.
    input_book: dynaflow.InputBook = .{},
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
    /// THE POLICY's OBJECTIVE A LAMBDA-RETURN (robotgpu_plan.md v9's D30, decided Dec 20: "a"; D30a): below 1, the
    /// critic's value and its gradient taken at every decision's start as the window is acted (`keepStartValues`), each
    /// piece walked as a lambda-return (`gradient.Options.policy_lambda`), and each decision's gradient taken as its
    /// own return's (`gradient.Window.takeOutHorizonDecay`). Needs the critic. 1: the critic's value at the window's
    /// end alone - and so it is for a window acted with the critic still fresh, or a window in which the critic failed.
    policy_lambda: f32 = 1,
    /// THE WALK BACK CUT WHERE HE IS TOLD SOMETHING NEW (robotgpu_plan.md v10's 4.21): a choice answers for what comes
    /// after it only while the input told stays the same (`CharacterInput.asksAnew`, `gradient.Window.beginPieceAt`).
    /// Uncut, it answers to the window's end, a second away, for whatever the player asks next, which it cannot know,
    /// and learns to be ready for it: most of what is asked after a stand is to go ahead, and asked to stand he leaned
    /// ahead and walked on. With the input told (`draws.input_draw`) alone. Off by default.
    cuts_at_new_input: bool = false,
    /// THE ROUND's LAST CHUNKS LEFT OUT OF THE LESSON (robotgpu_plan.md v10's D31): how many. A choice answers for what
    /// comes after it in its round, and the last chunk of 11 has a tenth of a second of that, where a body is lost four
    /// tenths before it is down: the paper teaches only the first of its four chunks, which saw them all. These are
    /// played like the others, and what comes of them teaches those before them. 0: every chunk is taught.
    untaught_chunks: u32 = 0,
    /// HIS LEADER's OWN POSE UNDER HIS CHOICE (robotgpu_plan.md v10's 4.26; `dynaflow.Lean`), by the flow time of the
    /// chunk: `.while_following` or, by default, never. Commanded by pose alone, and with no chunk aimed at a target of
    /// its own (`shortcut`, `self_teaching`).
    lean: dynaflow.Lean = .{},
    /// The seed of every draw (`zn.Rng`).
    seed: u32 = 2612,
};

/// ONE TASK OF THE CRITIC's ROAD TO THE JOINTS (`Learner.valuesToJoints`, on the fleet's threads; robotgpu_plan.md v9's
/// D30a): what `robot_track_resident.supertrackConditionBackward` and `rbt.bodyStatesBackward` work in for the
/// characters the task takes - the character's state, the reference evaluated beside it, one feature vector, the
/// bodies' cotangents and the tree's - and how many of its characters' numbers were not finite. Each character's road
/// touches its own rows and its task's scratch alone, so the tasks' answers are the one loop's, to the bit.
const CriticRoadTask = struct {
    simulated: track.State,
    reference: track.ReferenceScratch,
    raw_features: []f32,
    adjoint: track.TrackingAdjointScratch,
    replaced: u64 = 0,
};

/// WHERE A ROUND's TIME WENT, in milliseconds (`Learner.learnRound`): its chunks' rows made (`Learner.beginChunk`),
/// the policy's host forward, the fleet's steps, the window walked back, and the regression's steps with their labels;
/// the critic's work is in none of them. All 0 on a fleet with no threads of its own (`track.Fleet.physics_io`): no
/// clock to read.
pub const RoundTimes = struct {
    rows_ms: f32 = 0,
    policy_ms: f32 = 0,
    physics_ms: f32 = 0,
    walk_ms: f32 = 0,
    regression_ms: f32 = 0,
};

/// WHAT A ROUND SAYS (`Learner.learnRound`): the window's mean T - as survival counted it, floored where the terms
/// are (`Options.floor_terms`) - and mean l a decision, before any floor, each over its finite rows; the
/// episodes that ended in it (`WindowEnds`); the chunks its characters began; the regression's loss at its first step
/// and at its last; and the clip's and the targets' own statistics (`robot_track_gradient.Statistics`).
pub const RoundMeasures = struct {
    mean_term: f32,
    mean_distance: f32,
    ended: u32,
    /// Of the ended, those that lost the reference (`track.Fleet.failures`: the fall rule's or the deviation end's -
    /// not a clip's end, nor the cap): what N4a's push schedule counts as failures. And those that fell
    /// (`track.Fleet.fallen`).
    lost: u32 = 0,
    fell: u32 = 0,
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
    /// Whether the round's window walked the lambda-return (`Options.policy_lambda`, D30a), and the critic's explained
    /// variance of the round's targets before its fit (`robot_critic.explainedVariance`).
    lambda_return: bool = false,
    critic_explained_variance: f32 = 0,
    /// THE SHORTCUT's (`Options.shortcut`): the chunks that jumped, and those that were to jump but whose target
    /// could not be made - a roll's physics broke - and were played as ordinary chunks.
    jumped_chunks: u32 = 0,
    failed_jumps: u32 = 0,
    /// SELF-TEACHING's (`Options.self_teaching`): the chunks whose X_1 was the policy's own best generation, and those
    /// that were to be but kept the reference's - no candidate could be made.
    self_taught_chunks: u32 = 0,
    failed_self_teaching: u32 = 0,
    /// REHEARSAL's (`Options.rehearsal`): the chunks played as at play, and those of several steps a broken roll cut
    /// short - played from the last look made, or in one.
    rehearsed_chunks: u32 = 0,
    failed_rehearsals: u32 = 0,
    /// THE CHUNKS AIMED AT THEIR OWN TARGETS, l READ IN ITS PARTS (robotgpu_plan.md v9's F2b): over the jumping
    /// chunks' played decisions, and the self-taught ones' - how far the policy lands from X1*, or from its own best,
    /// and what share of that each term is.
    jump_parts: dynaflow.PartsRead = .{},
    self_taught_parts: dynaflow.PartsRead = .{},
    /// THE CHUNKS THE TERMS SCORE AGAINST THE REFERENCE, l read in its parts the same way (`ChunkAim`).
    reference_parts: dynaflow.PartsRead = .{},
    /// Where the round's time went (`RoundTimes`).
    times: RoundTimes = .{},
    /// How many times a reference slid with its character's push (`Options.push_absorb_seconds`).
    references_moved: u32 = 0,
    /// How many times a character's walk back was cut where it was told something new (`Options.cuts_at_new_input`).
    pieces_cut: u32 = 0,
    /// How many chunks began with a character's pose off its reference's, to save itself in
    /// (`dynaflow.WindowDraw.saves_himself_apart_metres`).
    saving_chunks: u32 = 0,
};

/// The episodes a window's acting ended (`Learner.actWindow`; `RoundMeasures` says what each count is).
const WindowEnds = struct {
    ended: u32 = 0,
    lost: u32 = 0,
    fell: u32 = 0,
};

/// WHAT A CHUNK IS SCORED AGAINST (`Learner.aimOf`): the reference, by the chunk's terms or by N4a's kernels, which
/// measure no chunk term (`Objective`); or a target of its own, by the terms - it jumped (`Shortcut`), or it was
/// self-taught (`SelfTeaching`).
const ChunkAim = enum { reference, kernels, jumped, self_taught };

/// WHERE A CHUNK's ROW IS MADE (`Learner.beginChunk`), one a thread: a block's scratch, the chunk's noise, its flow
/// times, its condition and the masks it is made under; the policy's forward in rows of its own
/// (`Learner.forwardChunks`); where characters rehearse, the sampler that plays their chunks
/// (`Learner.rehearsedRow`), and how many of its samplings failed in the window; how many of the window's walks back
/// were cut by the chunks begun here (`Options.cuts_at_new_input`), and in how many of them a character saves itself.
const RowScratch = struct {
    block: dynaflow.BlockScratch,
    noise: []f32,
    times: []f32,
    condition: []f32,
    time_masks: []dynaflow.SiteMask,
    forward: HostForward,
    rehearser: ?*ChunkSampler = null,
    failed_rehearsals: u32 = 0,
    pieces_cut: u32 = 0,
    saving_chunks: u32 = 0,
};

/// THE LEARNER ON THE CPU's FLEET (this file's head). Borrowed: the fleet - its characters, its clips, its command and
/// its limbs' stiffness as the caller made them - the features' rule (`dynaflow.BlockRule`: the policy's normaliser,
/// the root target, the fleet's decision steps) and the condition's sites; the kit's pipe. Owned: the policy, the
/// chunk's terms, N4a's window and every buffer of a round. Generic over the kit's kernel module.
pub fn Learner(comptime M: type) type {
    return struct {
        const Self = @This();
        const Policy = ChunkPolicy(M);
        const Sampler = ChunkSampler;

        /// The learner's own streams of draws, one a kind: the window's (`dynaflow.WindowDraw`), the exploration's,
        /// the regression's rows', the shortcut's (`Shortcut`), self-teaching's (`SelfTeaching`) - each added last,
        /// so the others draw as they did.
        const Stream = enum(u32) { window, exploration, regression, shortcut, self_teaching, rehearsal, going_on };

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
        /// The critic's road to the joints, a task each of the fleet's physics tasks (`valuesToJoints`); none without
        /// the critic.
        critic_tasks: []CriticRoadTask,
        rng: zn.Rng,
        /// The windows acted so far: the counter of each window's draws.
        window_number: u32 = 0,
        /// Who answers the characters who stray and go on (`Options.going_on`): the caller's, given after `init`.
        answerer: ?Answerer = null,
        /// EACH CHARACTER: the action given at its decision before (the filter's state at the decision's rate, which
        /// its next choice is blended into), whether it begins a chunk at its next decision, the chunk it plays, how
        /// many chunks it has begun in this window (its noise's counter), and this window's flow time and mask.
        given: []f32,
        needs_chunk: []bool,
        /// Each character's flag at a decision: its episode ended at a deviation end (`Options.deviation_terminates`).
        deviated: []bool,
        chunk_of: []u32,
        chunks_begun: []u32,
        flow_times: []f32,
        masks: []dynaflow.SiteMask,
        /// Which parts of its reference's order each character is given in this window (`dynaflow.OrderDraw`), and
        /// whether it is told the path behind it (`dynaflow.InputDraw`).
        orders_given: []dynaflow.OrderGiven,
        paths_given: []bool,
        /// The input each character was told when its last chunk began (`Options.cuts_at_new_input`).
        told_inputs: []CharacterInput,
        /// EACH CHUNK BEGUN IN THE WINDOW, in the order begun: its character, the window's decision it began at, how
        /// many of its decisions were played, its flow time, the row the policy read, the policy's H choices, and its
        /// H labels.
        chunk_count: u32 = 0,
        chunk_characters: []u32,
        chunk_firsts: []u32,
        chunk_played: []u32,
        chunk_times: []f32,
        /// EACH ROW OF THE WINDOW (`gradient.Window.rowOf`): what its decision earned before any floor
        /// (`dynaflow.ChunkTerms.earned`), and its l in its parts (`dynaflow.ChunkTerms.parts`), which the round's
        /// measures read.
        earned_rows: []f32,
        parts_rows: []dynaflow.TermParts,
        rows: []f32,
        outputs: []f32,
        /// What is under each chunk's choices (`Options.lean`): `outputs` and `labels` hold it, and what the network
        /// answers and is taught does not.
        leans: []f32,
        labels: []f32,
        /// A chunk's making: its noise, its flow times, its condition and the masks it is made under; a decision's
        /// choice; the regression's batch.
        noise: []f32,
        times: []f32,
        condition: []f32,
        time_masks: []dynaflow.SiteMask,
        /// The rows' scratches, one for each of the fleet's threads: the first is the buffers above and `scratch`, in
        /// which a chunk with a target of its own is made, alone.
        row_scratches: []RowScratch,
        /// The characters that begin a chunk at a decision, and the chunk each begins (`beginChunks`).
        beginning: []u32,
        chosen: []f32,
        /// THE EXPLORATION's SPREAD ON EACH NUMBER of a choice (`track.Fleet.explorationSpreadsInto`): N4a's sigma for
        /// a tracker; commanded by pose, each joint's numbers at the spread that moves its target as many radians.
        exploration_spreads: []f32,
        batch_inputs: []f32,
        batch_targets: []f32,
        /// THE SHORTCUT (`Options.shortcut`): whether each character jumps in this window; each chunk's jump (0: the
        /// instantaneous flow); the teacher - the sampler its two half jumps are rolled by - and a jump's point X_t,
        /// its target X1* and where X1* puts the bodies in the world; the regression's draws, a jumping chunk
        /// `Shortcut.weight` times; the round's jumped chunks and failed jumps (`RoundMeasures`).
        jumping: []bool,
        chunk_jumps: []f32,
        teacher: Sampler,
        jump_point: []f32,
        jump_target: []f32,
        jump_target_positions: []Vec,
        draw_order: []u32,
        draw_count: u32 = 0,
        jumped_chunks: u32 = 0,
        failed_jumps: u32 = 0,
        /// SELF-TEACHING (`Options.self_teaching`): whether each character self-teaches in this window; each chunk's
        /// terms aimed at a target of its own (X1* or the policy's own best - never N4a's kernels); the generator -
        /// the sampler its candidates are generated, rolled and scored by - a candidate's noise, its chunk and its
        /// rolled states, and the best's, with where the best put the bodies in the world; the round's self-taught
        /// chunks and failures (`RoundMeasures`).
        teaching: []bool,
        chunk_own_target: []bool,
        generator: Sampler,
        teaching_noise: []f32,
        candidate_chunk: []f32,
        candidate_rolled: []f32,
        best_rolled: []f32,
        best_positions: []Vec,
        self_taught_chunks: u32 = 0,
        failed_self_teaching: u32 = 0,
        /// REHEARSAL (`Options.rehearsal`): in how many steps each character's chunks are played in this window, 0
        /// where it does not rehearse; the arenas the threads' samplers live in, one each (`RowScratch.rehearser`): a
        /// copy's physics step allocates from nothing another thread's can reach; the round's rehearsed chunks.
        rehearsing: []u32,
        rehearser_arenas: []ArenaAllocator,
        rehearsed_chunks: u32 = 0,
        /// The round's time so far (`RoundMeasures.times`), and how many times a reference slid with its
        /// character's push (`Options.push_absorb_seconds`).
        round_times: RoundTimes = .{},
        references_moved: u32 = 0,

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
            const draws: dynaflow.WindowDraw = options.draws;
            const some_save_themselves: bool = draws.saves_himself_apart_metres < inf(f32);
            const sees_them_apart: bool = fleet.options.measures_quality and draws.time_per_chunk;
            const teaches_some: bool = options.untaught_chunks < options.window_chunks;
            assertf(teaches_some, @src(), "a round of {d} chunks, the last {d} of them taught nothing", .{
                options.window_chunks,
                options.untaught_chunks,
            });
            const some_aim_elsewhere: bool = options.shortcut.share > 0 or options.self_teaching.share > 0;
            const may_lean: bool = fleet.options.command == .pose and !some_aim_elsewhere;
            const lean_usable: bool = options.lean.isUsable() and (may_lean or !options.lean.isOn());
            assertf(lean_usable, @src(), "a policy leaning on its leader's pose from flow time {d}, whole from {d}: " ++
                "commanded by {s}, chunks aimed elsewhere: {}", .{
                options.lean.from,
                options.lean.whole_from,
                @tagName(fleet.options.command),
                some_aim_elsewhere,
            });
            assertf(!some_save_themselves or sees_them_apart, @src(), "characters save themselves {d} m apart, on a " ++
                "fleet whose quality is measured: {}, a flow time a chunk: {}", .{
                draws.saves_himself_apart_metres,
                fleet.options.measures_quality,
                draws.time_per_chunk,
            });
            // What the policy is told after its sites, the fleet it is told it on, and the inputs of its clips.
            const told: dynaflow.AfterSites = options.draws.afterSites();
            assertf(told.fitsFleet(fleet.options), @src(), "a policy told {s} on a fleet whose heading is {s}, its " ++
                "path kept: {} (dynaflow.AfterSites.fleetOptions)", .{
                @tagName(told),
                @tagName(fleet.options.heading),
                fleet.options.keeps_path,
            });
            const has_inputs: bool = !told.readsInput() or options.input_book.holdsClipsOf(fleet);
            assertf(has_inputs, @src(), "a policy told the input, and a clip of its fleet's {d} without one a frame", .{
                fleet.clips.len,
            });
            const layout: dynaflow.ChunkLayout = .{
                .decisions = chunk_decisions,
                .feature_count = feature_count,
                .condition_width = dynaflow.toldConditionWidth(options.times_ahead, told),
                .action_width = fleet.action_width,
                .lean = options.lean,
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
            // The lambda-return (D30a): a lambda in (0, 1], below 1 with the critic its values come from.
            const lambda_in_range: bool = options.policy_lambda > 0 and options.policy_lambda <= 1;
            const lambda_valued: bool = options.policy_lambda == 1 or options.critic;
            assertf(lambda_in_range and lambda_valued, @src(), "a policy lambda of {d}, the critic {}", .{
                options.policy_lambda,
                options.critic,
            });
            const window_options: gradient.Options = .{
                .decisions = @intCast(decisions),
                .discount = options.discount,
                .clip_ratio = options.clip_ratio,
                .target_step = options.target_step,
                .counts_survival = options.counts_survival,
                .action_rate_weight = if (penalties_counted) rate_weight else 0,
                .counts_joint_limit = penalties_counted,
                .policy_lambda = options.policy_lambda,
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
            terms.input_book = options.input_book;
            terms.kernels_count_joint_limit = options.differentiates_penalties;
            // What his body spends: the terms count it in each decision's T, the window walks it back. Scored by N4a's
            // kernels alone, no term is counted.
            if (options.objective != .kernels) {
                window.options.effort_price = terms.effortPrice();
            }
            const scratch: dynaflow.BlockScratch = try blockScratch(arena, m, feature_count);
            // The critic's road to the joints, a task each of the fleet's physics tasks, where there is a critic.
            const road_tasks: usize = if (options.critic) @max(fleet.drive_scratches.len, 1) else 0;
            const critic_tasks: []CriticRoadTask = try arena.alloc(CriticRoadTask, road_tasks);
            for (critic_tasks) |*task| {
                task.* = .{
                    .simulated = try track.State.init(arena, m.body_count),
                    .reference = try track.ReferenceScratch.init(arena, m),
                    .raw_features = try arena.alloc(f32, feature_count),
                    .adjoint = try track.TrackingAdjointScratch.init(arena, m),
                };
            }
            const rng: zn.Rng = .init(options.seed);
            const most_chunks: usize = characters * decisions;
            const batch_rows: usize = options.policy.rows;
            const shortcut: Shortcut = options.shortcut;
            const shortcut_usable: bool = shortcut.share >= 0 and shortcut.share <= 1 and shortcut.levels >= 1 and
                shortcut.levels <= Shortcut.most_levels and shortcut.weight >= 1;
            assertf(shortcut_usable, @src(), "a shortcut of share {d}, {d} levels, weight {d}", .{
                shortcut.share,
                shortcut.levels,
                shortcut.weight,
            });
            const teacher_settings: SamplerSettings = .{
                .shares = .{ .offsets = options.filter, .stiffnesses = options.stiffness_filter },
            };
            const teacher: Sampler = try .init(arena, fleet, rule, layout, teacher_settings);
            const jumping: []bool = try arena.alloc(bool, characters);
            @memset(jumping, false);
            const self_teaching: SelfTeaching = options.self_teaching;
            const teaching_usable: bool = self_teaching.share >= 0 and self_teaching.share <= 1 and
                self_teaching.candidates >= 1 and self_teaching.steps >= 1;
            assertf(teaching_usable, @src(), "self-teaching of share {d}, {d} candidates in {d} steps", .{
                self_teaching.share,
                self_teaching.candidates,
                self_teaching.steps,
            });
            // A chunk with a target of its own is measured by the chunk's terms alone (`Recipe.problem` refuses it
            // by name first).
            const has_own_targets: bool = shortcut.share > 0 or self_teaching.share > 0;
            assertf(!has_own_targets or options.objective != .kernels, @src(), "a shortcut or self-teaching " ++
                "under N4a's kernels: its targets would be thrown away", .{});
            const generator_settings: SamplerSettings = .{
                .start_time = 0,
                .steps = self_teaching.steps,
                .shares = teacher_settings.shares,
            };
            const generator: Sampler = try .init(arena, fleet, rule, layout, generator_settings);
            const teaching: []bool = try arena.alloc(bool, characters);
            @memset(teaching, false);
            // Each character's action before its first decision: the fleet's own (`startEpisodeAt`) - zero for a
            // tracker, the start pose's command for a fleet commanded by pose, zero again from the body's own pose.
            const given: []f32 = try arena.alloc(f32, characters * width);
            fleet.actionsBeforeInto(given);
            const row_scratches: []RowScratch = try arena.alloc(RowScratch, @max(fleet.drive_scratches.len, 1));
            // THE REHEARSERS, one a thread where characters rehearse, each with its thread's drive scratch.
            const rehearsal: Rehearsal = options.rehearsal;
            const rehearsal_usable: bool = rehearsal.share >= 0 and rehearsal.share <= 1 and
                rehearsal.one_step_share >= 0 and rehearsal.one_step_share <= 1 and rehearsal.steps >= 1 and
                rehearsal.following_share >= 0 and rehearsal.following_share <= 1 and
                rehearsal.following_steps >= 1 and rehearsal.one_step_noise >= 0;
            assertf(rehearsal_usable, @src(), "a rehearsal of share {d}, {d} of it in one step from {d} of the " ++
                "noise, the others in {d}", .{
                rehearsal.share,
                rehearsal.one_step_share,
                rehearsal.one_step_noise,
                rehearsal.steps,
            });
            const rehearser_count: usize = if (rehearsal.isAsked()) row_scratches.len else 0;
            const rehearser_arenas: []ArenaAllocator = try arena.alloc(ArenaAllocator, rehearser_count);
            for (rehearser_arenas) |*rehearser_arena| {
                rehearser_arena.* = ArenaAllocator.init(gpa);
            }
            errdefer for (rehearser_arenas) |*rehearser_arena| {
                rehearser_arena.deinit();
            };
            const rehearsers: []Sampler = try arena.alloc(Sampler, rehearser_count);
            const rehearser_settings: SamplerSettings = .{
                .start_time = 0,
                .steps = rehearsal.steps,
                .shares = teacher_settings.shares,
            };
            for (rehearsers, rehearser_arenas, 0..) |*rehearser, *rehearser_arena, thread| {
                rehearser.* = try Sampler.init(rehearser_arena.allocator(), fleet, rule, layout, rehearser_settings);
                rehearser.apart.drive = &fleet.drive_scratches[thread];
            }
            const rehearsing: []u32 = try arena.alloc(u32, characters);
            @memset(rehearsing, 0);
            const widths: [4]u32 = policy.host.widths;
            for (row_scratches, 0..) |*row_scratch, index| {
                const forward: HostForward = try .init(arena, widths[0], widths[1], widths[3]);
                row_scratch.* = .{
                    .block = if (index == 0) scratch else try blockScratch(arena, m, feature_count),
                    .noise = try arena.alloc(f32, layout.chunkWidth()),
                    .times = try arena.alloc(f32, chunk_decisions),
                    .condition = try arena.alloc(f32, layout.condition_width),
                    .time_masks = try arena.alloc(dynaflow.SiteMask, options.times_ahead.len),
                    .forward = forward,
                    .rehearser = if (index < rehearsers.len) &rehearsers[index] else null,
                };
            }
            const told_inputs: []CharacterInput = try arena.alloc(CharacterInput, characters);
            @memset(told_inputs, .{});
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
                .critic_tasks = critic_tasks,
                .rng = rng,
                .given = given,
                .needs_chunk = try arena.alloc(bool, characters),
                .deviated = try arena.alloc(bool, characters),
                .chunk_of = try arena.alloc(u32, characters),
                .chunks_begun = try arena.alloc(u32, characters),
                .flow_times = try arena.alloc(f32, characters),
                .masks = try arena.alloc(dynaflow.SiteMask, characters),
                .orders_given = try arena.alloc(dynaflow.OrderGiven, characters),
                .paths_given = try arena.alloc(bool, characters),
                .told_inputs = told_inputs,
                .chunk_characters = try arena.alloc(u32, most_chunks),
                .chunk_firsts = try arena.alloc(u32, most_chunks),
                .chunk_played = try arena.alloc(u32, most_chunks),
                .chunk_times = try arena.alloc(f32, most_chunks),
                .earned_rows = try arena.alloc(f32, most_chunks),
                .parts_rows = try arena.alloc(dynaflow.TermParts, most_chunks),
                .rows = try arena.alloc(f32, most_chunks * layout.inputWidth()),
                .outputs = try arena.alloc(f32, most_chunks * layout.outputWidth()),
                .leans = try arena.alloc(f32, most_chunks * layout.outputWidth()),
                .labels = try arena.alloc(f32, most_chunks * layout.outputWidth()),
                .noise = row_scratches[0].noise,
                .times = row_scratches[0].times,
                .condition = row_scratches[0].condition,
                .time_masks = row_scratches[0].time_masks,
                .row_scratches = row_scratches,
                .beginning = try arena.alloc(u32, characters),
                .chosen = try arena.alloc(f32, width),
                .exploration_spreads = try arena.alloc(f32, width),
                .batch_inputs = try arena.alloc(f32, batch_rows * layout.inputWidth()),
                .batch_targets = try arena.alloc(f32, batch_rows * layout.outputWidth()),
                .jumping = jumping,
                .chunk_jumps = try arena.alloc(f32, most_chunks),
                .teacher = teacher,
                .jump_point = try arena.alloc(f32, layout.chunkWidth()),
                .jump_target = try arena.alloc(f32, layout.chunkWidth()),
                .jump_target_positions = try arena.alloc(Vec, chunk_decisions * m.body_count),
                .draw_order = try arena.alloc(u32, most_chunks * shortcut.weight),
                .teaching = teaching,
                .chunk_own_target = try arena.alloc(bool, most_chunks),
                .generator = generator,
                .teaching_noise = try arena.alloc(f32, layout.chunkWidth()),
                .candidate_chunk = try arena.alloc(f32, layout.outputWidth()),
                .candidate_rolled = try arena.alloc(f32, layout.chunkWidth()),
                .best_rolled = try arena.alloc(f32, layout.chunkWidth()),
                .best_positions = try arena.alloc(Vec, chunk_decisions * m.body_count),
                .rehearsing = rehearsing,
                .rehearser_arenas = rehearser_arenas,
                // Last, as `gradient.Window.init` keeps its own: the fields are made in order, and every buffer
                // above is this arena's - copied before them, the learner's arena would not hold them.
                .arena_state = arena_state,
            };
            fleet.explorationSpreadsInto(options.exploration, self.exploration_spreads);
            return self;
        }

        /// A block's scratch for the model `m`, its features `feature_count` numbers. Memory: `arena`'s.
        fn blockScratch(
            arena: Allocator,
            m: *const rbt.Model,
            feature_count: usize,
        ) !dynaflow.BlockScratch {
            const simulated: *track.State = try arena.create(track.State);
            simulated.* = try track.State.init(arena, m.body_count);
            const reference: *track.ReferenceScratch = try arena.create(track.ReferenceScratch);
            reference.* = try track.ReferenceScratch.init(arena, m);
            const scratch: dynaflow.BlockScratch = .{
                .simulated = simulated,
                .reference = reference,
                .raw_features = try arena.alloc(f32, feature_count),
            };
            return scratch;
        }

        pub fn deinit(self: *Self) void {
            const gpa: Allocator = self.gpa;
            if (self.critic) |window_critic| {
                window_critic.deinit(gpa);
            }
            self.policy.deinit();
            self.window.deinit();
            for (self.rehearser_arenas) |*rehearser_arena| {
                rehearser_arena.deinit();
            }
            self.arena_state.deinit();
            gpa.destroy(self);
        }

        /// Character `character`'s action given at its decision before.
        fn givenOf(self: *const Self, character: usize) []f32 {
            const width: usize = self.layout.action_width;
            return self.given[character * width ..][0..width];
        }

        /// CHARACTER `character`'s EPISODE BEGINS: its first choice has none before it, and is blended into the action
        /// before the fleet began it with (`Fleet.actionBefore`): zero for a tracker, the start pose's command for a
        /// fleet commanded by pose - a command of zero is the middle of every joint's range, a pose no start is in -
        /// and zero again for one commanded from the body's own pose, where zero holds the pose.
        fn beginEpisode(self: *Self, character: usize) void {
            @memcpy(self.givenOf(character), self.fleet.actionBefore(character));
            self.terms.forget(character);
        }

        /// The clock a round's phases are timed on, in milliseconds (`RoundTimes`): the fleet's threads' own, or 0
        /// without one.
        fn clockMs(self: *const Self) f64 {
            const io: Io = self.fleet.physics_io orelse return 0;
            const now: Io.Timestamp = Io.Clock.now(.awake, io);
            return _f64(now.nanoseconds) / 1.0e6;
        }

        /// ONE ROUND (this file's head): the window acted, walked back, and the policy regressed onto its targets.
        pub fn learnRound(self: *Self) !RoundMeasures {
            self.round_times = .{};
            const ends: WindowEnds = self.actWindow();
            // The window's end valued by the critic where there is one, by the window's constant where there is none
            // or it failed.
            var end_values: ?gradient.EndValues = null;
            if (self.critic) |window_critic| {
                end_values = self.criticEndValues(window_critic);
            }
            const walk_started: f64 = self.clockMs();
            const statistics: gradient.Statistics = try self.walkBack(end_values);
            self.round_times.walk_ms = @floatCast(self.clockMs() - walk_started);
            if (self.critic) |window_critic| {
                self.fitCritic(window_critic, end_values);
            }
            const regression_started: f64 = self.clockMs();
            self.policy.network.spec.rate = self.policyRate();
            self.makeLabels();
            self.makeDrawOrder();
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
            self.round_times.regression_ms = @floatCast(self.clockMs() - regression_started);
            const mean_term: f32 = gradient.finiteMeanOf(self.window.tracking);
            self.window_number += 1;
            var critic_end_value: f32 = 0;
            var critic_fit: robot_critic.FitReport = .{};
            var critic_explained_variance: f32 = 0;
            if (self.critic) |window_critic| {
                critic_end_value = window_critic.mean_end_value;
                critic_fit = window_critic.fit;
                critic_explained_variance = window_critic.explained_variance;
            }
            const terms_read: dynaflow.TermsRead = self.readTerms();
            var failed_rehearsals: u32 = 0;
            var pieces_cut: u32 = 0;
            var saving_chunks: u32 = 0;
            for (self.row_scratches) |row_scratch| {
                failed_rehearsals += row_scratch.failed_rehearsals;
                pieces_cut += row_scratch.pieces_cut;
                saving_chunks += row_scratch.saving_chunks;
            }
            const measures: RoundMeasures = .{
                .mean_term = mean_term,
                .mean_distance = terms_read.meanDistance(),
                .ended = ends.ended,
                .lost = ends.lost,
                .fell = ends.fell,
                .chunks = self.chunk_count,
                .first_loss = first_loss,
                .last_loss = last_loss,
                .statistics = statistics,
                .terms = terms_read,
                .critic_end_value = critic_end_value,
                .critic_fit = critic_fit,
                .lambda_return = self.window.walksLambdaReturn(),
                .critic_explained_variance = critic_explained_variance,
                .jumped_chunks = self.jumped_chunks,
                .failed_jumps = self.failed_jumps,
                .self_taught_chunks = self.self_taught_chunks,
                .failed_self_teaching = self.failed_self_teaching,
                .rehearsed_chunks = self.rehearsed_chunks,
                .failed_rehearsals = failed_rehearsals,
                .jump_parts = self.readPartsOf(.jumped),
                .self_taught_parts = self.readPartsOf(.self_taught),
                .reference_parts = self.readPartsOf(.reference),
                .times = self.round_times,
                .references_moved = self.references_moved,
                .pieces_cut = pieces_cut,
                .saving_chunks = saving_chunks,
            };
            return measures;
        }

        /// The policy's learning rate in the round about to be regressed (`Options.rate_fall`).
        pub fn policyRate(self: *const Self) f32 {
            return self.options.policy.rate * self.options.rate_fall.at(self.fleet.training_hours);
        }

        /// WHAT CHUNK `chunk` OF THE WINDOW IS SCORED AGAINST (`ChunkAim`). One with a target of its own is never the
        /// kernels': only the chunk's terms read that target.
        fn aimOf(self: *const Self, chunk: usize) ChunkAim {
            if (self.chunk_own_target[chunk]) {
                return if (self.chunk_jumps[chunk] > 0) .jumped else .self_taught;
            }
            const kernels_score: bool = switch (self.options.objective) {
                .chunk_terms => false,
                .kernels => true,
                .by_regime => self.chunk_times[chunk] >= dynaflow.tracking_regime_from,
            };
            return if (kernels_score) .kernels else .reference;
        }

        /// THE CHUNKS OF ONE AIM, l READ IN ITS PARTS (robotgpu_plan.md v9's F2b): each such chunk's played decisions
        /// (`dynaflow.PartsRead`).
        fn readPartsOf(self: *const Self, aim: ChunkAim) dynaflow.PartsRead {
            var read: dynaflow.PartsRead = .{};
            for (0..self.chunk_count) |chunk| {
                if (self.aimOf(chunk) != aim) {
                    continue;
                }
                const character: usize = self.chunk_characters[chunk];
                for (0..self.chunk_played[chunk]) |place| {
                    const row: usize = self.window.rowOf(self.chunk_firsts[chunk] + place, character);
                    read.add(self.parts_rows[row]);
                }
            }
            return read;
        }

        /// THE WINDOW's TERMS READ APART (`dynaflow.TermsRead`): the played decisions of each chunk the terms score
        /// against the reference, at the chunk's flow time. A chunk the kernels scored measured no chunk term; one with
        /// a target of its own - jumping or self-taught - measured its distance to that target, its count on the
        /// shortcut's and self-teaching's own lines.
        fn readTerms(self: *const Self) dynaflow.TermsRead {
            var read: dynaflow.TermsRead = .{};
            for (0..self.chunk_count) |chunk| {
                const character: usize = self.chunk_characters[chunk];
                if (self.aimOf(chunk) != .reference) {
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
            // Each decision's gradient its own return's, where the window walked the lambda-return (D30a), the choice
            // rate's in it - before the clip.
            self.window.takeOutHorizonDecay();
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
            window_critic.nonfinite_ends += self.valuesToJoints(window_critic, alive_value);
            var value_sum: f64 = 0;
            for (window_critic.end_values) |value| {
                value_sum += value;
            }
            window_critic.mean_end_value = @floatCast(value_sum / _f64(characters));
            return window_critic.endValues();
        }

        /// V's GRADIENT TAKEN TO EVERY CHARACTER's JOINTS (`criticEndValues`, `keepStartValues`): the critic's values
        /// in `window_critic.end_values`, their gradients in the conditions in `.end_condition_gradients`, each
        /// character's taken to its bodies (`supertrackConditionBackward`) and its joints (`rbt.bodyStatesBackward`)
        /// into `.end_positions` and `.end_velocities` - the characters standing where their conditions were read. A
        /// character whose numbers are not finite is given `replacement` and no gradient. The characters split among
        /// the critic's road's tasks, on the fleet's threads and waited for, as the window's backward splits them
        /// (`gradient.Window.backward`); without threads, one loop. Returns how many characters were replaced.
        fn valuesToJoints(
            self: *Self,
            window_critic: *resident.SimulatorCritic,
            replacement: f32,
        ) u64 {
            const characters: usize = self.fleet.options.envs;
            const tasks: []CriticRoadTask = self.critic_tasks;
            const task_count: usize = tasks.len;
            assertf(task_count > 0, @src(), "the critic's road without a task", .{});
            for (tasks) |*task| {
                task.replaced = 0;
            }
            const threads: ?Io = if (task_count > 1) self.fleet.physics_io else null;
            if (threads) |io| {
                var group: Io.Group = .init;
                for (tasks, 0..) |*task, task_index| {
                    const first: usize = task_index * characters / task_count;
                    const end: usize = (task_index + 1) * characters / task_count;
                    group.async(io, valuesToJointsOf, .{ self, window_critic, replacement, first, end, task });
                }
                group.await(io) catch |err| {
                    assertUnreachable(@src(), "the critic's road's tasks were canceled: {s}", .{@errorName(err)});
                };
            } else {
                valuesToJointsOf(self, window_critic, replacement, 0, characters, &tasks[0]);
            }
            var replaced: u64 = 0;
            for (tasks) |task| {
                replaced += task.replaced;
            }
            return replaced;
        }

        /// Characters [`first`, `end`)'s roads to the joints (`valuesToJoints`), in `task`'s scratch - one of its
        /// tasks: each character's own rows written, the fleet and the critic's numbers only read.
        fn valuesToJointsOf(
            self: *Self,
            window_critic: *resident.SimulatorCritic,
            replacement: f32,
            first: usize,
            end: usize,
            task: *CriticRoadTask,
        ) void {
            const fleet: *track.Fleet = self.fleet;
            const goal_width: usize = self.critic_goal.len;
            const condition_width: usize = self.window.sizes.condition_width;
            const dof_count: usize = self.window.dof_count;
            const rule: resident.FeatureRule = self.featureRule();
            const scratch: resident.FeatureScratch = .{
                .simulated = &task.simulated,
                .reference = &task.reference,
                .raw_features = task.raw_features,
            };
            const adjoint: *track.TrackingAdjointScratch = &task.adjoint;
            for (first..end) |character| {
                const value: *f32 = &window_critic.end_values[character];
                const value_gradient: []const f32 =
                    window_critic.end_condition_gradients[character * condition_width ..][0..condition_width];
                const positions: []f32 = window_critic.end_positions[character * dof_count ..][0..dof_count];
                const velocities: []f32 = window_critic.end_velocities[character * dof_count ..][0..dof_count];
                const usable: bool = isFinite(value.*) and robot_critic.allFinite(value_gradient);
                if (!usable) {
                    value.* = replacement;
                    @memset(positions, 0);
                    @memset(velocities, 0);
                    task.replaced += 1;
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
            }
        }

        /// THE CRITIC's VALUE AND GRADIENT AT DECISION `decision`'s START, every character's (robotgpu_plan.md v9's
        /// D30a, piece 2): the conditions the decision kept (`gradient.Window.keepChoice`), V and its gradient in them
        /// (`robot_critic.ConditionCritic.valuesAndGradients`), taken to the joints as the window's end's are
        /// (`valuesToJoints`) - the characters stand where the decision begins - and kept in the window
        /// (`gradient.Window.keepStartValues`). A character whose numbers are not finite takes the others' mean, with
        /// no gradient. False where the critic failed: the window then walks the objective as it was.
        fn keepStartValues(
            self: *Self,
            window_critic: *resident.SimulatorCritic,
            decision: usize,
        ) bool {
            const characters: usize = self.fleet.options.envs;
            const condition_width: usize = self.window.sizes.condition_width;
            const first_row: usize = self.window.rowOf(decision, 0);
            const conditions: []const f32 =
                self.window.conditions[first_row * condition_width ..][0 .. characters * condition_width];
            window_critic.critic.valuesAndGradients(
                conditions,
                window_critic.end_values,
                window_critic.end_condition_gradients,
            ) catch {
                window_critic.failed_rounds += 1;
                return false;
            };
            const others_mean: f32 = gradient.finiteMeanOf(window_critic.end_values);
            window_critic.nonfinite_starts += self.valuesToJoints(window_critic, others_mean);
            self.window.keepStartValues(
                decision,
                window_critic.end_values,
                window_critic.end_positions,
                window_critic.end_velocities,
            );
            return true;
        }

        /// THE ROWS OF THE CHUNKS AIMED AT A TARGET OF THEIR OWN left out of the critic's fit (robotgpu_plan.md v9's
        /// F2): a jumping chunk's terms earned against X1*, a self-taught one's against its own best - not against the
        /// reference, whose value the critic learns. Their targets in `targets` (a row a decision of each character)
        /// made not a number, which the fit passes over (`robot_critic.ConditionCritic.fit`). A character jumps or
        /// self-teaches for its whole window: the pieces the critic learns from are the others' whole.
        fn ownTargetRowsLeftOut(self: *const Self, targets: []f32) void {
            for (0..self.chunk_count) |chunk| {
                if (!self.chunk_own_target[chunk]) {
                    continue;
                }
                const character: usize = self.chunk_characters[chunk];
                for (0..self.chunk_played[chunk]) |place| {
                    targets[self.window.rowOf(self.chunk_firsts[chunk] + place, character)] = nan(f32);
                }
            }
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
            self.ownTargetRowsLeftOut(window_critic.targets);
            // How much of the new targets' spread the critic's values already explained, before this fit (D30a).
            const start_values: []const f32 = window_critic.start_values;
            window_critic.explained_variance = robot_critic.explainedVariance(start_values, window_critic.targets);
            window_critic.fit = critic.fit(window.conditions, window_critic.targets, self.critic_prng.random()) catch {
                window_critic.failed_rounds += 1;
                return;
            };
        }

        /// WHAT A WINDOW DRAWS FOR ONE CHARACTER (`drawsOf`).
        const CharacterDraws = struct {
            flow_time: f32,
            mask: dynaflow.SiteMask,
            orders_given: dynaflow.OrderGiven,
            path_given: bool,
            /// Whether its chunks are taught to jump, whether they teach themselves - never both.
            jumps: bool,
            teaches: bool,
            /// In how many Euler steps it rehearses; 0 where it does not.
            rehearsed_steps: u32,
        };

        /// CHARACTER `character`'s DRAWS FOR THE WINDOW ABOUT TO BE ACTED (`window_number`): its flow time, what it is
        /// told, and which teacher it has. One that rehearses is told what a player tells: no site, or every site where
        /// it follows, and the order whole (`beginChunk` then leaves its path to travel alone).
        fn drawsOf(self: *const Self, character: usize) CharacterDraws {
            const drawn: u32 = @intCast(character);
            const window_number: u32 = self.window_number;
            const options: *const Options = &self.options;
            const window_rng: zn.Rng = self.rng.split(@backingInt(Stream.window));
            const shortcut_rng: zn.Rng = self.rng.split(@backingInt(Stream.shortcut));
            const teaching_rng: zn.Rng = self.rng.split(@backingInt(Stream.self_teaching));
            const rehearsal_rng: zn.Rng = self.rng.split(@backingInt(Stream.rehearsal));
            const jumps: bool = options.shortcut.isJumping(shortcut_rng, window_number, drawn);
            const teaches: bool = options.self_teaching.isTeaching(teaching_rng, window_number, drawn);
            const has_own_target: bool = jumps or teaches;
            const played_steps: u32 = options.rehearsal.stepsOf(rehearsal_rng, window_number, drawn);
            var draws: CharacterDraws = .{
                .flow_time = options.draws.flowTime(window_rng, window_number, drawn),
                .mask = options.draws.siteMask(window_rng, window_number, drawn),
                .orders_given = options.draws.orderGiven(window_rng, window_number, drawn),
                .path_given = options.draws.pathBehindGiven(window_rng, window_number, drawn),
                .jumps = jumps,
                .teaches = teaches and !jumps,
                .rehearsed_steps = if (has_own_target) 0 else played_steps,
            };
            if (draws.rehearsed_steps > 0) {
                const follows: bool = options.rehearsal.isFollowing(rehearsal_rng, window_number, drawn);
                draws.mask = if (follows) dynaflow.every_site else dynaflow.no_site;
                draws.orders_given = .whole;
            }
            return draws;
        }

        /// WHETHER CHARACTER `character` WILL BE TOLD NO SITE AT ALL in the next round's window, by its mask's draw or
        /// because it rehearses: the window's own draws, asked before the round (`learnRound`) by whoever writes the
        /// motion it is to be scored against.
        pub fn toldNoSite(self: *const Self, character: usize) bool {
            return !dynaflow.givesASite(self.drawsOf(character).mask);
        }

        /// THE WINDOW ACTED IN CHUNKS (this file's head), kept as N4a's window keeps a round. Returns how many
        /// episodes ended in it, how many of them lost the reference and how many fell.
        fn actWindow(self: *Self) WindowEnds {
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
            const some_go_on: bool = self.options.going_on.share > 0;
            assertf(!some_go_on or self.answerer != null, @src(), "characters go on, and nobody answers them", .{});
            const going_on_rng: zn.Rng = self.rng.split(@backingInt(Stream.going_on));
            const hours: f32 = fleet.training_hours;
            for (0..characters) |character| {
                fleet.goes_on[character] =
                    self.options.going_on.isGoingOn(going_on_rng, self.window_number, @intCast(character), hours);
                const draws: CharacterDraws = self.drawsOf(character);
                self.needs_chunk[character] = true;
                self.chunks_begun[character] = 0;
                self.flow_times[character] = draws.flow_time;
                self.masks[character] = draws.mask;
                self.orders_given[character] = draws.orders_given;
                self.paths_given[character] = draws.path_given;
                self.jumping[character] = draws.jumps;
                self.teaching[character] = draws.teaches;
                self.rehearsing[character] = draws.rehearsed_steps;
            }
            for (self.row_scratches) |*row_scratch| {
                row_scratch.failed_rehearsals = 0;
                row_scratch.pieces_cut = 0;
                row_scratch.saving_chunks = 0;
            }
            self.chunk_count = 0;
            self.references_moved = 0;
            self.jumped_chunks = 0;
            self.failed_jumps = 0;
            self.self_taught_chunks = 0;
            self.failed_self_teaching = 0;
            self.rehearsed_chunks = 0;
            // Whose episode has begun since the last window: a stream's, on a fallen body (`Fleet.startOnSlotBody`).
            for (fleet.steps, 0..) |steps, character| {
                const has_just_begun: bool = steps == 0;
                if (has_just_begun) {
                    self.beginEpisode(character);
                }
            }
            self.window.begin();
            self.terms.beginWindow();
            // The lambda-return's values (D30a): taken at every decision's start where asked and the critic is no
            // longer fresh - a fresh critic is started at the window's end (`criticEndValues`), so the run's first
            // window walks the objective as it was, and so does a window in which the critic fails.
            var values_window: ?*resident.SimulatorCritic = null;
            if (self.critic) |window_critic| {
                const values_asked: bool = self.options.policy_lambda < 1 and !window_critic.critic.isFresh();
                if (values_asked) {
                    values_window = window_critic;
                }
            }
            var ends: WindowEnds = .{};
            const decisions: usize = self.window.options.decisions;
            for (0..decisions) |decision| {
                // The chunks begun at this decision, then the policy once for all of them: their rows are the last
                // ones kept, one after another.
                const first_new: u32 = self.chunk_count;
                const rows_started: f64 = self.clockMs();
                self.beginChunks(@intCast(decision), window_rng);
                const policy_started: f64 = self.clockMs();
                self.round_times.rows_ms += @floatCast(policy_started - rows_started);
                const output_width: usize = self.layout.outputWidth();
                self.forwardChunks(first_new, self.chunk_count);
                self.round_times.policy_ms += @floatCast(self.clockMs() - policy_started);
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
                // The critic's value and gradient at the decision's start, every character's, for the lambda-return
                // (D30a): the characters stand where the decision begins.
                if (values_window) |window_critic| {
                    const kept: bool = self.keepStartValues(window_critic, decision);
                    if (!kept) {
                        values_window = null;
                    }
                }
                // The step, its ends measured by the chunk's terms - or, scored by N4a's kernels, by the fleet's own
                // SuperMimic tracking, which it measures where no measure is handed to it.
                const measures_terms: bool = self.options.objective != .kernels;
                var recording: track.StepRecording = self.window.recordingOf(decision);
                recording.tracking_measure = if (measures_terms) self.terms.measure() else null;
                fleet.recording = recording;
                const step_started: f64 = self.clockMs();
                _ = fleet.step(self.given);
                self.round_times.physics_ms += @floatCast(self.clockMs() - step_started);
                fleet.recording = null;
                if (measures_terms) {
                    for (self.terms.earned, self.terms.parts, 0..) |earned, parts, character| {
                        const row: usize = self.window.rowOf(decision, character);
                        self.earned_rows[row] = earned;
                        self.parts_rows[row] = parts;
                    }
                }
                self.terms.advance();
                self.window.keepEnds(decision, fleet.dones);
                // A deviation end kept as a termination (F1): an episode lost with the character up - its root too
                // far from its reference's - not a fall, nor a clip's end or the cap.
                if (self.options.deviation_terminates) {
                    for (self.deviated, fleet.dones, fleet.failures, fleet.fallen) |*deviated, done, lost, fell| {
                        deviated.* = done and lost and !fell;
                    }
                    self.window.keepDeviationEnds(decision, self.deviated);
                }
                for (fleet.dones, 0..) |done, character| {
                    self.chunk_played[self.chunk_of[character]] += 1;
                    if (done) {
                        ends.ended += 1;
                        ends.lost += @intFromBool(fleet.failures[character]);
                        ends.fell += @intFromBool(fleet.fallen[character]);
                        self.beginEpisode(character);
                    }
                    const chunk_over: bool = self.terms.places[character] == self.layout.decisions;
                    self.needs_chunk[character] = done or chunk_over;
                }
                // Who strayed and goes on (`GoingOn`) has his motion begun again on his body, before his next chunk.
                if (self.answerer) |answerer| {
                    answerer.answer(fleet);
                }
            }
            return ends;
        }

        /// EVERY CHARACTER THAT NEEDS A CHUNK BEGINS ONE at the window's decision `decision`: the chunks numbered in
        /// the characters' order, then each made (`beginChunk`) - on the fleet's threads, a character's writes its own
        /// and its thread's scratch. One loop here without threads, and where a chunk may aim at a target of its own
        /// (`Shortcut`, `SelfTeaching`), whose samplers are the learner's one of each.
        fn beginChunks(self: *Self, decision: u32, window_rng: zn.Rng) void {
            const characters: usize = self.fleet.options.envs;
            const step_seconds: f32 = self.fleet.m.opt.timestep;
            const chunk_steps: u32 = self.options.chunk_decisions * self.fleet.options.decide_every;
            const half_chunk_seconds: f32 = 0.5 * _f32(chunk_steps) * step_seconds;
            var beginning_count: usize = 0;
            for (0..characters) |character| {
                if (!self.needs_chunk[character]) {
                    continue;
                }
                const chunk: u32 = self.chunk_count;
                self.chunk_count += 1;
                self.chunk_characters[chunk] = @intCast(character);
                self.chunk_firsts[chunk] = decision;
                self.chunk_played[chunk] = 0;
                self.chunk_of[character] = chunk;
                self.needs_chunk[character] = false;
                self.beginning[beginning_count] = @intCast(character);
                beginning_count += 1;
                self.rehearsed_chunks += @intFromBool(self.rehearsing[character] > 0);
                const absorb_seconds: f32 = self.options.push_absorb_seconds;
                if (absorb_seconds > 0) {
                    const slides: bool = self.fleet.slideWithPush(character, absorb_seconds, half_chunk_seconds);
                    self.references_moved += @intFromBool(slides);
                }
            }
            const has_own_targets: bool = self.options.shortcut.share > 0 or self.options.self_teaching.share > 0;
            var queue: track.CharacterQueue = .{ .count = beginning_count };
            const threads: ?Io = if (has_own_targets) null else self.fleet.physics_io;
            const io: Io = threads orelse {
                self.beginChunksFrom(&queue, window_rng, &self.row_scratches[0]);
                return;
            };
            var group: Io.Group = .init;
            for (self.row_scratches) |*row_scratch| {
                group.async(io, beginChunksFrom, .{ self, &queue, window_rng, row_scratch });
            }
            group.await(io) catch |err| {
                assertUnreachable(@src(), "the chunks' tasks were canceled: {s}", .{@errorName(err)});
            };
        }

        /// One of `beginChunks`' tasks: the queue's beginning characters' chunks made in `row_scratch`.
        fn beginChunksFrom(
            self: *Self,
            queue: *track.CharacterQueue,
            window_rng: zn.Rng,
            row_scratch: *RowScratch,
        ) void {
            while (queue.take()) |taken| {
                for (self.beginning[taken.first..taken.end]) |character| {
                    self.beginChunk(character, self.chunk_of[character], window_rng, row_scratch);
                }
            }
        }

        /// THE POLICY's CHOICES FOR CHUNKS [`first`, `end`), from their rows: its forward on the fleet's threads, each
        /// in rows of its own (`RowScratch.forward`) - or one loop here without them. A row's numbers are the same
        /// whoever makes them.
        fn forwardChunks(self: *Self, first: usize, end: usize) void {
            var queue: track.CharacterQueue = .{ .count = end - first, .taken_at_once = HostForward.rows_at_once };
            const io: Io = self.fleet.physics_io orelse {
                self.forwardChunksFrom(&queue, first, &self.row_scratches[0]);
                return;
            };
            var group: Io.Group = .init;
            for (self.row_scratches) |*row_scratch| {
                group.async(io, forwardChunksFrom, .{ self, &queue, first, row_scratch });
            }
            group.await(io) catch |err| {
                assertUnreachable(@src(), "the forward's tasks were canceled: {s}", .{@errorName(err)});
            };
        }

        /// One of `forwardChunks`' tasks: the queue's chunks, counted from `first`, through `row_scratch`'s forward.
        fn forwardChunksFrom(
            self: *Self,
            queue: *track.CharacterQueue,
            first: usize,
            row_scratch: *RowScratch,
        ) void {
            const input_width: usize = self.layout.inputWidth();
            const output_width: usize = self.layout.outputWidth();
            while (queue.take()) |taken| {
                const from: usize = first + taken.first;
                const to: usize = first + taken.end;
                const choices: []f32 = self.outputs[from * output_width .. to * output_width];
                row_scratch.forward.act(self.policy.mirror, self.rows[from * input_width .. to * input_width], choices);
                if (self.layout.lean.isOn()) {
                    for (choices, self.leans[from * output_width .. to * output_width]) |*choice, under| {
                        choice.* += under;
                    }
                }
            }
        }

        /// CHARACTER `character` BEGINS A CHUNK, the window's `chunk`: its X_1 and viewer
        /// (`ChunkTerms.startChunk`), its noise - the next of its window's (`WindowDraw.noiseInto`) - its window's
        /// flow time at every decision and its window's mask at every time ahead, its condition, and its row, kept
        /// as the window's next chunk. A character that jumps this window (`Shortcut`): the chunk's row at its jump's
        /// point and time, told the jump, and its terms aimed at X1* in X_1's place (`jumpTarget`,
        /// `dynaflow.ChunkTerms.aimAtOwnTarget`). One that self-teaches (`SelfTeaching`): its terms aimed at the
        /// policy's own best generation, in X_1's place before the row reads it (`selfTaughtTarget`). One that
        /// rehearses (`Rehearsal`), all through its window or because it has to save itself: the row a player's last
        /// look reads (`rehearsedRow`) - at one step, the noise alone.
        fn beginChunk(
            self: *Self,
            character: usize,
            chunk: u32,
            window_rng: zn.Rng,
            row_scratch: *RowScratch,
        ) void {
            const fleet: *track.Fleet = self.fleet;
            const block_scratch: dynaflow.BlockScratch = row_scratch.block;
            self.terms.startChunkIn(character, block_scratch);
            const drawn: u32 = @intCast(character);
            const window_number: u32 = self.window_number;
            const chunk_index: u32 = self.chunks_begun[character];
            dynaflow.WindowDraw.noiseInto(window_rng, window_number, drawn, chunk_index, row_scratch.noise);
            self.chunks_begun[character] += 1;
            const draws: dynaflow.WindowDraw = self.options.draws;
            const saves_himself: bool = draws.savesHimself(fleet.poseApart(character));
            row_scratch.saving_chunks += @intFromBool(saves_himself);
            const has_own_aim: bool = self.jumping[character] or self.teaching[character];
            const rehearses_saving: bool = saves_himself and !has_own_aim and self.options.rehearsal.saving_steps > 0;
            const played_steps: u32 =
                if (rehearses_saving) self.options.rehearsal.saving_steps else self.rehearsing[character];
            const rehearses: bool = played_steps > 0;
            const looks_once: bool = played_steps == 1;
            if (looks_once) {
                for (row_scratch.noise) |*number| {
                    number.* *= self.options.rehearsal.one_step_noise;
                }
            }
            @memset(row_scratch.time_masks, self.masks[character]);
            const times_ahead: []const u32 = self.options.times_ahead;
            const condition: []f32 = row_scratch.condition;
            const sites_width: usize = dynaflow.conditionWidth(times_ahead);
            dynaflow.conditionInto(
                fleet,
                character,
                self.rule,
                self.sites,
                block_scratch,
                times_ahead,
                row_scratch.time_masks,
                condition[0..sites_width],
            );
            const after_sites: []f32 = condition[sites_width..];
            switch (self.options.draws.afterSites()) {
                .nothing => {},
                // THE ORDER: what of its reference's own this window gives.
                .order => {
                    const orders_given: dynaflow.OrderGiven = self.orders_given[character];
                    const book: dynaflow.OrderBook = self.options.order_book;
                    const carried_out: dynaflow.Order =
                        dynaflow.referenceOrder(fleet, character, self.rule, book, orders_given);
                    const order: dynaflow.Order = if (rehearses) carried_out.asPlayed() else carried_out;
                    dynaflow.orderInto(order, characterFrame(fleet, character), after_sites);
                },
                // THE INPUT: what its reference answers, and the path behind its own body where this window gives it.
                // And the ground before it.
                .input, .input_on_ground => {
                    const book: dynaflow.InputBook = self.options.input_book;
                    const gives_sites: bool = dynaflow.givesASite(self.masks[character]);
                    const input: CharacterInput =
                        dynaflow.referenceInput(fleet, character, self.rule, times_ahead, book, gives_sites);
                    const behind: ?dynaflow.Path =
                        if (self.paths_given[character]) dynaflow.pathBehind(fleet, character) else null;
                    const frame: rbt.Pose = characterFrame(fleet, character);
                    dynaflow.inputInto(input, behind, frame, after_sites[0..dynaflow.input_width]);
                    const sees_ground: bool = after_sites.len > dynaflow.input_width;
                    if (sees_ground) {
                        dynaflow.groundInto(fleet, character, frame, after_sites[dynaflow.input_width..]);
                    }
                    // Told something new: what comes from here on is not answered for by what he chose before.
                    const told_before: CharacterInput = self.told_inputs[character];
                    self.told_inputs[character] = input;
                    if (self.options.cuts_at_new_input and input.asksAnew(told_before)) {
                        const is_cut: bool = self.window.beginPieceAt(self.chunk_firsts[chunk], character);
                        row_scratch.pieces_cut += @intFromBool(is_cut);
                    }
                },
            }
            const input_width: usize = self.layout.inputWidth();
            const row: []f32 = self.rows[chunk * input_width ..][0..input_width];
            // The window's one flow time, or the chunk's own (`WindowDraw.time_per_chunk`) - or, jumping, its jump's.
            var flow_time: f32 = if (draws.time_per_chunk)
                draws.chunkFlowTime(window_rng, window_number, drawn, chunk_index, saves_himself)
            else
                self.flow_times[character];
            const jumping_draw: ?ShortcutDraw = if (self.jumping[character])
                self.jumpTarget(character, chunk_index)
            else
                null;
            const jumps: bool = jumping_draw != null;
            const jump: f32 = if (jumping_draw) |made| made.jump else 0;
            if (jumping_draw) |made| {
                flow_time = made.time;
            }
            // REHEARSED: in several steps, the row is made by the sampler; in one - or where a roll broke - it is the
            // ordinary row at t = 0, the noise alone.
            const sampled_time: ?f32 = if (played_steps > 1)
                self.rehearsedRow(character, chunk, played_steps, row_scratch, row)
            else
                null;
            if (rehearses) {
                flow_time = sampled_time orelse 0;
            }
            // SELF-TAUGHT: X_1 the policy's own best generation where the character stands, before the row reads it.
            const self_taught: bool = self.teaching[character] and self.selfTaughtTarget(character, chunk_index);
            if (self_taught) {
                self.terms.aimAtOwnTarget(character, self.best_rolled, self.best_positions);
            }
            const own_target: bool = jumps or self_taught;
            self.chunk_times[chunk] = flow_time;
            self.chunk_jumps[chunk] = jump;
            self.chunk_own_target[chunk] = own_target;
            const lean: dynaflow.Lean = self.layout.lean;
            if (lean.isOn()) {
                const output_width: usize = self.layout.outputWidth();
                const under: []f32 = self.leans[chunk * output_width ..][0..output_width];
                const weight: f32 = lean.weightAt(flow_time);
                const filter: f32 = self.options.filter;
                dynaflow.leanInto(fleet, character, self.rule, self.layout, filter, weight, block_scratch, under);
            }
            // By regime (D20): a chunk in the tracking regime is scored by N4a's kernels - one with a target of its
            // own never: X1* or the policy's own best, which only the chunk's terms read.
            const in_tracking_regime: bool = flow_time >= dynaflow.tracking_regime_from and !own_target;
            self.terms.scored_by_kernels[character] = self.options.objective == .by_regime and in_tracking_regime;
            if (sampled_time != null) {
                return;
            }
            @memset(row_scratch.times, flow_time);
            if (jumps) {
                // X_t the jump's point, made from X_1 before X1* takes X_1's place as the terms' target.
                dynaflow.chunkRowAtPointInto(
                    fleet,
                    character,
                    self.rule,
                    block_scratch,
                    self.layout,
                    self.jump_point,
                    row_scratch.times,
                    jump,
                    condition,
                    self.givenOf(character),
                    row,
                );
                self.terms.aimAtOwnTarget(character, self.jump_target, self.jump_target_positions);
                return;
            }
            const flow: dynaflow.FlowPart = .{
                .noise = row_scratch.noise,
                .clean = self.terms.chunkOf(character),
                .times = row_scratch.times,
            };
            dynaflow.chunkRowInto(
                fleet,
                character,
                self.rule,
                block_scratch,
                self.layout,
                flow,
                condition,
                self.givenOf(character),
                row,
            );
        }

        /// THE ROW A REHEARSED CHUNK's LAST LOOK READS (`Rehearsal`), into `out_row`: character `character`'s chunk
        /// `chunk` sampled as a player's is (`ChunkSampler.chunkFor`), from the chunk's noise in `steps` Euler steps
        /// under the scratch's condition, by the policy's acting weights, on the thread's copy. Returns the flow time
        /// the row is read at - or null where a roll could not be made, counted. The policy's choices for the row are
        /// made again with every chunk's (`forwardChunks`), to the bit. The scratch's noise and condition must be made.
        fn rehearsedRow(
            self: *Self,
            character: usize,
            chunk: u32,
            steps: u32,
            row_scratch: *RowScratch,
            out_row: []f32,
        ) ?f32 {
            const has_rehearser: bool = row_scratch.rehearser != null;
            assertf(has_rehearser, @src(), "character {d} rehearses with no sampler made for it", .{character});
            const rehearser: *Sampler = row_scratch.rehearser.?;
            rehearser.settings.steps = steps;
            const output_width: usize = self.layout.outputWidth();
            rehearser.chunkFor(
                self.fleet,
                &row_scratch.forward,
                self.policy.mirror,
                character,
                row_scratch.noise,
                row_scratch.condition,
                self.givenOf(character),
                self.outputs[chunk * output_width ..][0..output_width],
            ) catch {
                row_scratch.failed_rehearsals += 1;
                return null;
            };
            // A look-ahead whose numbers broke ended the looks early: the row is then the last look's that was made, at
            // that look's time.
            const read_at: f32 = rehearser.times[0];
            const stopped_early: bool = read_at < rehearser.timeAfter(steps - 1);
            row_scratch.failed_rehearsals += @intFromBool(stopped_early);
            @memcpy(out_row, rehearser.row);
            return read_at;
        }

        /// CHARACTER `character`'s CHUNK `chunk_index` OF THE WINDOW, TO JUMP (`Shortcut`): its draw, its point X_t
        /// from the chunk's noise and X_1 at the draw's flow time (`jump_point`), and X1* - where the slow average's
        /// two half jumps from there land (`ChunkSampler.shortcutTarget`; `jump_target`, and where it puts the bodies
        /// in the world, `jump_target_positions`), under the chunk's condition. Returns the draw - or null where the
        /// target could not be made (a roll's physics broke, counted): the chunk is then an ordinary one. The chunk's
        /// terms, noise and condition must be made.
        fn jumpTarget(self: *Self, character: usize, chunk_index: u32) ?ShortcutDraw {
            const shortcut_rng: zn.Rng = self.rng.split(@backingInt(Stream.shortcut));
            const drawn: u32 = @intCast(character);
            const shortcut: Shortcut = self.options.shortcut;
            const drawn_jump: ShortcutDraw = shortcut.draw(shortcut_rng, self.window_number, drawn, chunk_index);
            @memset(self.times, drawn_jump.time);
            dynaflow.flowPointInto(self.noise, self.terms.chunkOf(character), self.times, self.jump_point);
            const has_target: bool = self.teacher.shortcutTarget(
                self.fleet,
                &self.policy.host,
                self.policy.average,
                character,
                self.jump_point,
                drawn_jump.time,
                drawn_jump.jump,
                drawn_jump.half_label,
                self.condition,
                self.givenOf(character),
                self.jump_target,
                self.jump_target_positions,
            ) catch false;
            if (!has_target) {
                self.failed_jumps += 1;
                return null;
            }
            self.jumped_chunks += 1;
            return drawn_jump;
        }

        /// THE NOISE OF CANDIDATE `candidate` of character `character`'s chunk `chunk_index` in this window - a
        /// self-taught chunk's (`SelfTeaching`) - into `out_noise`, on self-teaching's own stream: a pure function of
        /// (the seed, the window, the character, the chunk, the candidate). Public for its check.
        pub fn selfTeachingNoise(
            self: *const Self,
            character: usize,
            chunk_index: u32,
            candidate: u32,
            out_noise: []f32,
        ) void {
            const teaching_rng: zn.Rng = self.rng.split(@backingInt(Stream.self_teaching)).split(1);
            const counter: u32 = chunk_index *% self.options.self_teaching.candidates +% candidate;
            dynaflow.WindowDraw.noiseInto(teaching_rng, self.window_number, @intCast(character), counter, out_noise);
        }

        /// CHARACTER `character`'s CHUNK `chunk_index`, SELF-TAUGHT (`SelfTeaching`): its candidates generated from
        /// noises of their own (`selfTeachingNoise`) by the slow average under the chunk's condition (`generator`),
        /// each rolled on the copy and scored (`ChunkSampler.rollScored`), the best's rolled states - seen from the
        /// character's root where the chunk begins, as X_1 is - into `best_rolled`, and where it put the bodies in the
        /// world into `best_positions`. A candidate whose sampling or roll failed, or whose states are not finite, is
        /// passed over; none left, false (counted) and the chunk keeps the reference's X_1. The chunk's terms and
        /// condition must be made.
        fn selfTaughtTarget(self: *Self, character: usize, chunk_index: u32) bool {
            const fleet: *track.Fleet = self.fleet;
            const candidates: u32 = self.options.self_teaching.candidates;
            const given: []const f32 = self.givenOf(character);
            const view: RolledView = .{ .viewer = self.terms.viewers[character], .blocks = self.candidate_rolled };
            var best_score: f32 = -inf(f32);
            var has_best: bool = false;
            for (0..candidates) |candidate| {
                self.selfTeachingNoise(character, chunk_index, @intCast(candidate), self.teaching_noise);
                self.generator.chunkFor(
                    fleet,
                    &self.policy.host,
                    self.policy.average,
                    character,
                    self.teaching_noise,
                    self.condition,
                    given,
                    self.candidate_chunk,
                ) catch continue;
                const score: f32 = self.generator.rollScored(fleet, character, given, self.candidate_chunk, view) catch
                    continue;
                const usable: bool = isFinite(score) and robot_critic.allFinite(self.candidate_rolled);
                const is_best: bool = usable and (!has_best or score > best_score);
                if (is_best) {
                    best_score = score;
                    has_best = true;
                    @memcpy(self.best_rolled, self.candidate_rolled);
                    @memcpy(self.best_positions, self.generator.rolled_positions);
                }
            }
            if (!has_best) {
                self.failed_self_teaching += 1;
                return false;
            }
            self.self_taught_chunks += 1;
            return true;
        }

        /// THE REGRESSION's DRAWS: every chunk of the window once, in order - a jumping one `Shortcut.weight` times,
        /// and one begun in the round's last chunks not at all (`Options.untaught_chunks`).
        fn makeDrawOrder(self: *Self) void {
            const weight: u32 = self.options.shortcut.weight;
            const taught_chunks: u32 = self.options.window_chunks - self.options.untaught_chunks;
            const taught_decisions: u32 = taught_chunks * self.options.chunk_decisions;
            var count: u32 = 0;
            for (0..self.chunk_count) |chunk| {
                const is_taught: bool = self.chunk_firsts[chunk] < taught_decisions;
                if (!is_taught) {
                    continue;
                }
                const copies: u32 = if (self.chunk_jumps[chunk] > 0) weight else 1;
                for (0..copies) |_| {
                    self.draw_order[count] = @intCast(chunk);
                    count += 1;
                }
            }
            self.draw_count = count;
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

        /// ONE STEP OF THE REGRESSION: the batch's rows drawn from the window's chunks (`makeDrawOrder`: each once, a
        /// jumping one `Shortcut.weight` times), uniformly with replacement, on the regression's own stream (counter:
        /// the step's row), and the kit's step on them. Returns its loss.
        fn regressionStep(self: *Self, step: u32, last: bool) !f32 {
            const input_width: usize = self.layout.inputWidth();
            const output_width: usize = self.layout.outputWidth();
            const batch_rows: u32 = self.options.policy.rows;
            const regression_rng: zn.Rng = self.rng.split(@backingInt(Stream.regression)).split(self.window_number);
            for (0..batch_rows) |batch_row| {
                const counter: u32 = step * batch_rows + _u32(batch_row);
                const chunk: u32 = self.draw_order[regression_rng.intBelow(counter, self.draw_count)];
                @memcpy(
                    self.batch_inputs[batch_row * input_width ..][0..input_width],
                    self.rows[chunk * input_width ..][0..input_width],
                );
                const targets: []f32 = self.batch_targets[batch_row * output_width ..][0..output_width];
                @memcpy(targets, self.labels[chunk * output_width ..][0..output_width]);
                // What the network answers has nothing under it.
                if (self.layout.lean.isOn()) {
                    for (targets, self.leans[chunk * output_width ..][0..output_width]) |*number, under| {
                        number.* -= under;
                    }
                }
            }
            // The round says its first step's loss and its last's: the steps between run on, nothing read back.
            const reads_loss: bool = step == 0 or last;
            return self.policy.regress(self.batch_inputs, self.batch_targets, reads_loss, last);
        }
    };
}

// =============================================================================
// THE CHUNK POLICY AS AN ACTOR (5.8, DF8): what the judge runs, and the lab will
// =============================================================================

/// WHERE AN ACTOR's ORDERS COME FROM (`dynaflow.Order`), read as each chunk is drawn: none; its reference's own, by the
/// book of its clips' styles, as in training; or one a character, the caller's - a user's, kept up to date by whoever
/// owns them.
pub const Orders = union(enum) {
    none,
    reference: dynaflow.OrderBook,
    given: []const dynaflow.Order,
};

/// WHERE AN ACTOR's INPUTS COME FROM (`character_input.CharacterInput`), read as each chunk is drawn: none, which asks
/// a character to stand still; the ones its reference answers, by the book of its clips, as in training; or one a
/// character, the caller's - a game's, kept up to date by whoever owns them.
pub const Inputs = union(enum) {
    none,
    reference: dynaflow.InputBook,
    given: []const CharacterInput,
};

/// HOW AN ACTOR PLAYS (`ChunkActor`): its sampler - tracking's t0 = 0.99 in one step by default, and the decision's
/// filter its choices are blended through, the learner's - the condition's times ahead and the sites it gives, the
/// seed its chunks' noise is drawn from, and whether it replans every decision.
pub const ActorSettings = struct {
    sampler: SamplerSettings = .{},
    times_ahead: []const u32 = &.{4},
    /// THE SITES EVERY CONDITION GIVES, at every time ahead: every site, tracking's - the default; none, generation
    /// free (`dynaflow.no_site`; 12.6's 3a, `robot_dynaflow_trainer.Run.judgeGeneration`).
    site_mask: dynaflow.SiteMask = dynaflow.every_site,
    /// WHAT EACH CHARACTER IS ORDERED (`Orders`), read by a policy whose condition holds an order; any other ignores
    /// it.
    orders: Orders = .none,
    /// WHAT EACH CHARACTER IS ASKED (`Inputs`), and whether it is told the path behind it, once its episode has one -
    /// read by a policy whose condition holds an input; any other ignores them.
    inputs: Inputs = .none,
    path_behind: bool = true,
    /// HOW MUCH OF THE NOISE EACH CHUNK BEGINS FROM: 1, as it was trained; less, nearer the middle of what the policy
    /// would do - steadier and less varied. A choice at play, which no training sees.
    noise_share: f32 = 1,
    seed: u32 = 2612,
    /// THE CHUNK REPLANNED EVERY DECISION (a receding horizon): a fresh chunk drawn at each decision and only its
    /// first choice played - the policy reading the state every decision, as the tracker does - where by default a
    /// chunk's H choices are played whole, the paper's way. A judge's switch (DF8): whether a chunk's open loop is
    /// what it costs.
    replan: bool = false,
    /// BEST OF N (robotgpu_plan.md v9's D1, "a planner of one step"): the chunks drawn at each of a character's chunk
    /// starts, each from a noise of its own, each scored on the copy by how far from a fall it keeps the character
    /// (`ChunkSampler.chunkScore`) - the best played. 1: the sampler's one chunk, unscored - today's actor.
    candidates: u32 = 1,
};

/// THE CHUNK POLICY AS A `track.Actor` - what the judge runs (`judge`: `track.Judging`, the same judgement as every
/// policy's), and the lab will (DF10): each character's chunk chosen at its first decision by the sampler
/// (`ChunkSampler.chunkFor`) under the settings' sites, its H choices then played one a decision through the
/// decision's filter - the given action blended as the learner blends it - and a fresh chunk, from a zero action,
/// wherever a character's episode begins (its fleet's `steps` at 0). A chunk whose sampling failed is played as zeros
/// - the servo alone - and counted (`failed_chunks`). Each character's noise is drawn from its own counter, chunk by
/// chunk: a judgement is the same whatever else runs. Borrowed: the policy and its weights. Memory: the arena's.
pub const ChunkActor = struct {
    const Self = @This();
    const Sampler = ChunkSampler;

    /// WHAT AN ACTOR PLAYS: the policy and the weights it acts with - its slow average where it is judged (5.6) -
    /// and how its rows are made: the block rule, the layout and the condition's sites.
    pub const Played = struct {
        forward: *const HostForward,
        weights: []const f32,
        rule: dynaflow.BlockRule,
        layout: dynaflow.ChunkLayout,
        sites: dynaflow.ConditionSites,
    };

    played: Played,
    /// What the policy is told after its sites, by its condition's width (`dynaflow.afterSitesOf`).
    told: dynaflow.AfterSites,
    settings: ActorSettings,
    sampler: Sampler,
    rng: zn.Rng,
    /// Each character's chunk (`ChunkLayout.outputWidth`), its place in it - H when a new one is due - the action
    /// given at its last decision, and the chunks drawn for it, best of N's candidates counted once - the counter
    /// its noises are drawn at.
    chunks: []f32,
    places: []u32,
    given: []f32,
    chunks_drawn: []u32,
    /// One candidate chunk, before it is chosen (`ChunkLayout.outputWidth`).
    candidate: []f32,
    /// One chunk's noise, one condition, and every time ahead's mask: the settings' sites
    /// (`ActorSettings.site_mask`).
    noise: []f32,
    condition: []f32,
    time_masks: []dynaflow.SiteMask,
    /// Whether each character's chunk for its next decision was given to it from outside (`answer`).
    is_answered: []bool,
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
        const told: ?dynaflow.AfterSites = dynaflow.afterSitesOf(layout.condition_width, settings.times_ahead);
        const is_known: bool = told != null;
        assertf(is_known, @src(), "an actor's condition of {d} numbers, its sites' {d}: neither an order nor an " ++
            "input after them", .{ layout.condition_width, dynaflow.conditionWidth(settings.times_ahead) });
        assertf(told.?.fitsFleet(fleet.options), @src(), "an actor told {s} on a fleet whose heading is {s}, its " ++
            "path kept: {} (dynaflow.AfterSites.fleetOptions)", .{
            @tagName(told.?),
            @tagName(fleet.options.heading),
            fleet.options.keeps_path,
        });
        if (told.?.readsInput()) {
            const has_inputs: bool = switch (settings.inputs) {
                .none => true,
                .reference => |book| book.holdsClipsOf(fleet),
                .given => |inputs| inputs.len == characters,
            };
            assertf(has_inputs, @src(), "an actor of {d} characters told its inputs by {s}: not one for each", .{
                characters,
                @tagName(settings.inputs),
            });
        }
        const sampler: Sampler = try .init(arena, fleet, played.rule, layout, settings.sampler);
        const places: []u32 = try arena.alloc(u32, characters);
        @memset(places, @intCast(layout.decisions));
        const given: []f32 = try arena.alloc(f32, characters * layout.action_width);
        @memset(given, 0);
        const chunks_drawn: []u32 = try arena.alloc(u32, characters);
        @memset(chunks_drawn, 0);
        const time_masks: []dynaflow.SiteMask = try arena.alloc(dynaflow.SiteMask, settings.times_ahead.len);
        @memset(time_masks, settings.site_mask);
        assertf(settings.candidates >= 1, @src(), "an actor of {d} candidates a chunk", .{settings.candidates});
        const is_answered: []bool = try arena.alloc(bool, characters);
        @memset(is_answered, false);
        const chunk_actor: Self = .{
            .played = played,
            .told = told.?,
            .settings = settings,
            .sampler = sampler,
            .rng = zn.Rng.init(settings.seed),
            .chunks = try arena.alloc(f32, characters * layout.outputWidth()),
            .places = places,
            .given = given,
            .chunks_drawn = chunks_drawn,
            .candidate = try arena.alloc(f32, layout.outputWidth()),
            .noise = try arena.alloc(f32, layout.chunkWidth()),
            .condition = try arena.alloc(f32, layout.condition_width),
            .time_masks = time_masks,
            .is_answered = is_answered,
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

    /// THE ACTOR PLAYED OTHERWISE FROM ITS NEXT DECISION (`ActorSettings`): its sampler's t0, steps and shares, its
    /// condition's sites, its replanning and its candidates - every character's next decision drawing a fresh chunk
    /// under them, so that no chunk is played on past the settings it was drawn under; the action given before it
    /// kept, the decision's filter carried across. Its noises' counters run on. The times ahead stay the actor's own:
    /// its condition is as wide as they are. What a page does to a character between tracking and rising
    /// (`robot_lab.ChunkShow`, its episodes `rises`).
    pub fn useSettings(self: *Self, settings: ActorSettings) void {
        const same_times: bool = settings.times_ahead.len == self.settings.times_ahead.len;
        const usable: bool = same_times and settings.candidates >= 1;
        assertf(usable, @src(), "an actor of {d} times ahead given {d}, {d} candidates", .{
            self.settings.times_ahead.len,
            settings.times_ahead.len,
            settings.candidates,
        });
        self.settings = settings;
        self.sampler.settings = settings.sampler;
        @memset(self.time_masks, settings.site_mask);
        @memset(self.places, @intCast(self.played.layout.decisions));
    }

    /// Whether character `character`'s next decision draws a chunk (`actOf`): its episode just begun, its chunk played
    /// out, or every decision replanned (`ActorSettings.replan`) - the decisions a viewer times apart, the sampler's.
    pub fn drawsChunkNext(
        self: *const Self,
        fleet: *const track.Fleet,
        character: usize,
    ) bool {
        const begins_episode: bool = fleet.steps[character] == 0;
        const chunk_played_out: bool = self.places[character] == self.played.layout.decisions;
        return begins_episode or chunk_played_out or self.settings.replan;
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
        const joint_numbers: usize = rbt.actionSize(fleet.m);
        const shares: track.DecisionShares = self.settings.sampler.shares;
        for (0..fleet.options.envs) |character| {
            const given: []f32 = rowOf(self.given, character, width);
            const needs_chunk: bool = !self.is_answered[character] and self.isDueAChunk(fleet, character);
            if (needs_chunk) {
                self.drawChunk(fleet, character);
                self.places[character] = 0;
            }
            self.is_answered[character] = false;
            const chunk: []f32 = rowOf(self.chunks, character, layout.outputWidth());
            const chosen: []const f32 = chunk[self.places[character] * width ..][0..width];
            for (given, chosen, 0..) |*given_number, choice, number| {
                given_number.* = rbt.givenAtDecision(choice, given_number.*, shares.of(number, joint_numbers));
            }
            @memcpy(rowOf(actions, character, width), given);
            self.places[character] += 1;
        }
    }

    /// Whether character `character` draws a chunk at the decision to come. One whose episode has just begun has no
    /// action before it but the fleet's own (`Fleet.actionBefore`, as in `Learner.actWindow`).
    fn isDueAChunk(self: *Self, fleet: *const track.Fleet, character: usize) bool {
        const chunk_decisions: u32 = @intCast(self.played.layout.decisions);
        const begins_episode: bool = fleet.steps[character] == 0;
        if (begins_episode) {
            @memcpy(rowOf(self.given, character, self.played.layout.action_width), fleet.actionBefore(character));
            self.places[character] = chunk_decisions;
        }
        return self.places[character] == chunk_decisions or self.settings.replan;
    }

    /// WHAT CHARACTER `character` ASKS ITS NETWORK at the decision to come, into `out_row`
    /// (`ChunkLayout.inputWidth`), for a caller who answers it (`answer`): many characters' rows go through a network
    /// together, and one who learns by trial does otherwise than the network says. False, and nothing written, where it
    /// has a chunk to go on with. Only for an actor whose chunks are looked at once and drawn once.
    pub fn ask(
        self: *Self,
        fleet: *track.Fleet,
        character: usize,
        out_row: []f32,
    ) bool {
        const looks_once: bool = self.settings.sampler.steps == 1 and self.settings.candidates == 1;
        assertf(looks_once and !self.played.layout.lean.isOn(), @src(), "a character that is answered from outside " ++
            "looks once: {d} steps, {d} candidates, leaning: {}", .{
            self.settings.sampler.steps,
            self.settings.candidates,
            self.played.layout.lean.isOn(),
        });
        if (!self.isDueAChunk(fleet, character)) {
            return false;
        }
        self.tellCondition(fleet, character);
        self.drawNoise(self.rng, character);
        _ = self.sampler.beginFlow(fleet, character, self.noise);
        const given: []const f32 = rowOf(self.given, character, self.played.layout.action_width);
        self.sampler.writeRow(fleet, character, 0, self.condition, given);
        @memcpy(out_row, self.sampler.row);
        return true;
    }

    /// CHARACTER `character` DOES `choices` (`ChunkLayout.outputWidth`) from its next decision on, its answer to what
    /// it asked (`ask`).
    pub fn answer(self: *Self, character: usize, choices: []const f32) void {
        @memcpy(rowOf(self.chunks, character, self.played.layout.outputWidth()), choices);
        self.places[character] = 0;
        self.chunks_drawn[character] += 1;
        self.is_answered[character] = true;
    }

    /// Character `character`'s next chunk: the condition under the settings' sites, then the sampler's choices
    /// from a noise of the character's own - or, best of N (`ActorSettings.candidates`), from each of N noises,
    /// the first the single candidate's, each candidate scored on the copy (`ChunkSampler.chunkScore`) and the
    /// best kept, the first where scores tie. A candidate whose sampling failed is passed over; none sampled, the
    /// chunk is zeros, counted failed.
    fn drawChunk(self: *Self, fleet: *track.Fleet, character: usize) void {
        const played: Played = self.played;
        const width: usize = played.layout.action_width;
        self.tellCondition(fleet, character);
        const chunk: []f32 = rowOf(self.chunks, character, played.layout.outputWidth());
        const given: []const f32 = rowOf(self.given, character, width);
        const candidates: u32 = self.settings.candidates;
        const scores_candidates: bool = candidates > 1;
        var best_score: f32 = -inf(f32);
        var has_chunk: bool = false;
        for (0..candidates) |candidate| {
            // COMMON RANDOM NUMBERS: candidate 0 draws what a single candidate draws, each other one on a split
            // stream of its own - so best of N's candidates hold best of fewer's, and N against 1 is read on the
            // same draws.
            const candidate_rng: zn.Rng = if (candidate == 0) self.rng else self.rng.split(@intCast(candidate));
            self.drawNoise(candidate_rng, character);
            self.sampler.chunkFor(
                fleet,
                played.forward,
                played.weights,
                character,
                self.noise,
                self.condition,
                given,
                self.candidate,
            ) catch continue;
            const score: f32 = if (scores_candidates)
                self.sampler.chunkScore(fleet, character, given, self.candidate) catch -inf(f32)
            else
                0;
            const is_best: bool = !has_chunk or score > best_score;
            if (is_best) {
                best_score = score;
                has_chunk = true;
                @memcpy(chunk, self.candidate);
            }
        }
        self.chunks_drawn[character] += 1;
        if (!has_chunk) {
            self.failed_chunks += 1;
            @memset(chunk, 0);
        }
    }

    /// The noise that character `character`'s next chunk begins from, of `rng`: into `noise`.
    fn drawNoise(self: *Self, rng: zn.Rng, character: usize) void {
        dynaflow.WindowDraw.noiseInto(rng, 0, @intCast(character), self.chunks_drawn[character], self.noise);
        if (self.settings.noise_share != 1) {
            for (self.noise) |*number| {
                number.* *= self.settings.noise_share;
            }
        }
    }

    /// WHAT CHARACTER `character` IS TOLD for its next chunk: the sites that the settings give it, and after them its
    /// order or its input. Into `condition`.
    fn tellCondition(self: *Self, fleet: *track.Fleet, character: usize) void {
        const played: Played = self.played;
        fleet.takeLevel(character);
        const sites_width: usize = dynaflow.conditionWidth(self.settings.times_ahead);
        dynaflow.conditionInto(
            fleet,
            character,
            played.rule,
            played.sites,
            self.sampler.scratch,
            self.settings.times_ahead,
            self.time_masks,
            self.condition[0..sites_width],
        );
        const times_ahead: []const u32 = self.settings.times_ahead;
        const after_sites: []f32 = self.condition[sites_width..];
        switch (self.told) {
            .nothing => {},
            .order => {
                const order: dynaflow.Order = switch (self.settings.orders) {
                    .none => .{},
                    .reference => |book| dynaflow.referenceOrder(fleet, character, played.rule, book, .whole),
                    .given => |orders| orders[character],
                };
                dynaflow.orderInto(order, characterFrame(fleet, character), after_sites);
            },
            .input, .input_on_ground => {
                const gives_sites: bool = dynaflow.givesASite(self.settings.site_mask);
                const input: CharacterInput = switch (self.settings.inputs) {
                    .none => .{},
                    .reference => |book| dynaflow.referenceInput(
                        fleet,
                        character,
                        played.rule,
                        times_ahead,
                        book,
                        gives_sites,
                    ),
                    .given => |inputs| inputs[character],
                };
                const behind: ?dynaflow.Path =
                    if (self.settings.path_behind) dynaflow.pathBehind(fleet, character) else null;
                const frame: rbt.Pose = characterFrame(fleet, character);
                dynaflow.inputInto(input, behind, frame, after_sites[0..dynaflow.input_width]);
                const sees_ground: bool = after_sites.len > dynaflow.input_width;
                if (sees_ground) {
                    dynaflow.groundInto(fleet, character, frame, after_sites[dynaflow.input_width..]);
                }
            },
        }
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
