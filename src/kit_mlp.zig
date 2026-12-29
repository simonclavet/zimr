//! kit_mlp - networks on the GPU learning kit (`gpu/zn_mlp.zig`), on a device or on the kit's CPU twin, which runs
//! the very same kernel code on the host.
//!
//! Two things, one built on the other:
//!
//!     KitLayout, KitNetwork    THE one definition of a network on the kit: where every number lives, and the
//!                              kernels that run a network forward and back - for every learner that places
//!                              networks in the kit's buffers (EfficientTDMPC's `robot_bmpc_kit` builds its world
//!                              model of them)
//!     KitMlp                   an ordinary multilayer perceptron with its own pipe and batch, and a training step:
//!                              give it layer sizes, get `forward`, `trainStep` (one step of Adam or SGD on
//!                              mean-squared error), `trainSteps` (many, in one submission) and `parameters` - one
//!                              `KitNetwork` and one application of it
//!
//! ---- THE KIT'S FIVE BUFFERS ----
//!
//! The kit's kernels read and write five flat arrays of f32, and a kernel learns where its numbers are from offsets
//! the host writes into its uniform before each dispatch:
//!
//!     params   every network's parameters, end to end             written by the host, and by Adam
//!     grads    their gradients, at THE SAME OFFSETS as params     written by the backward kernels
//!     acts     activations: inputs, every layer's outputs, the     written by the host (inputs) and the forward
//!              values a backward needs to read again
//!     dacts    gradients of activations, during a backward         written by the backward kernels
//!     loss     a few scalars, read back for reports                written by `mse_value` and its kind
//!
//! A parameter and its gradient share an offset - a dense layer's weight gradient kernel writes `grads[w_off + i]`
//! for the weight it read at `params[w_off + i]` - so a network is placed ONCE and both buffers follow. Adam's two
//! moments (`adam_m`, `adam_v`) are laid out like params too.
//!
//! ---- A NETWORK AND ITS APPLICATIONS ----
//!
//! A network's PARAMETERS live once. An APPLICATION of the network - one batch of rows pushed through it - needs
//! regions of its own in acts, for everything its backward will have to read again: each layer's linear outputs,
//! normalised rows, inverse spreads, scaled values and outputs. The two are kept apart because a learner may apply
//! one network many times before a single backward: EfficientTDMPC's dynamics head runs once for every step of an
//! unrolled window, and back-propagation through time needs every step's activations at once. So one network can
//! have many applications, each with its own regions, all reading the same parameters and all adding their gradients
//! into the same place:
//!
//!     params  [ encoder | head 0 | head 1 ]                         each network once
//!     grads   [ encoder | head 0 | head 1 ]                         same offsets; a head's gradient = sum over steps
//!     acts    [ window | encoder pass | head 0 step 0 | head 0 step 1 | ... | head 1 step 0 | ... ]
//!
//! ---- ONE LAYER ON THE KIT ----
//!
//! A layer is one of three shapes (`KitLayerKind`): a NORMED layer (TD-MPC2's `NormedDense`: linear, layer norm,
//! gain and bias, Mish - or SiLU in a world model in the normed form, or SimNorm at the end of an encoder or a
//! dynamics head), a dense layer with a fused tanh or relu (a `KitMlp`'s hidden layers), or a PLAIN linear layer (a
//! head). On the kit, each step of a layer is a kernel of its own wherever it needs a different shape of thread
//! (`zn_mlp`'s head draws it):
//!
//!     a normed layer      dense_fwd (linear) -> norm_fwd -> mish_fwd, silu_fwd, or simnorm_fwd for SimNorm
//!     a dense layer       dense_fwd, its tanh or relu fused in
//!     a plain layer       dense_fwd (linear)
//!
//! and its backward the same kernels' backwards, in the reverse order. A layer's parameters are its tensors in
//! zimrnum's own order (`NormedDense.tensors`): W, b, then a normed layer's gain and norm bias - which is exactly what
//! the kit's kernels read at the layer's offset, so zimrnum's numbers are copied in one after another, unchanged.
//!
//! ---- DESCRIPTORS, PASSED BY VALUE ----
//!
//! A `KitNetwork`, an `Application` - and the learners built of them (`robot_bmpc_kit`'s rollout, world model, value
//! targets, policy learner) - are DESCRIPTORS: offsets and widths, and slices into memory an arena owns. They are made
//! once and never change, so they are passed and stored by value, freely copied, and every copy describes the same
//! regions. What does change lives elsewhere: the numbers in the kit's buffers, on the device; the pipe and the
//! layout, always passed as pointers (`*Pipe`, `*KitLayout`); and the few lists a descriptor grows while it is built
//! (a rollout's latent readers), in arena memory every copy's slices share. A descriptor is a few hundred bytes at
//! most - a copy costs less than reading a few cache lines, against a dispatch's microseconds - and a test keeps them
//! that small.
//!
//! ---- KitMlp: READING BACK ----
//!
//! Reading anything out of the kit goes through `readLatest`, which on the CPU twin hands over the current buffer
//! and on a GPU hands over the most recent readback - typically a frame old. So `KitMlp.forward` and the loss
//! `trainStep` returns are exact on the twin (where the tests run) and RECENT on a device. Training does not care;
//! anything that needs this frame's numbers on a GPU keeps them on the device.

const std = @import("std");
const builtin = @import("builtin");
const zm = @import("zm");
const zn = @import("zn");
const compute_host = @import("compute_host.zig");

const Allocator = std.mem.Allocator;
const assertf = zm.assertf;
const assertUnreachable = zm.assertUnreachable;
const _f32 = zm._f32;
const floatMax = zm.floatMax;
const cosRad = zm.cosRad;
const pi = zm.pi;
const sinRad = zm.sinRad;
const Random = std.Random;
const ArenaAllocator = std.heap.ArenaAllocator;
const bytesAsSlice = std.mem.bytesAsSlice;
const eql = std.mem.eql;
const readInt = std.mem.readInt;
const writeInt = std.mem.writeInt;

// ============================================================================================================
// WHERE NUMBERS LIVE
// ============================================================================================================

/// Which of the kit's two working buffers a region lies in: the ACTIVATIONS a forward pass writes (acts), or the
/// GRADIENTS a backward pass writes (dacts). They are separate buffers with offsets of their own - an offset means
/// nothing until its buffer is named, which is why `RowColumns` carries one.
pub const KitBuffer = enum { activations, gradients };

/// A run of columns in rows laid out with a stride: row r's columns start at `offset` + r x `row_stride` +
/// `first_column`, in `buffer`. Rows of their own, packed one after another, are `packedRows`; the columns of wider
/// rows - an action inside a world model's wide rows, say - name the wide rows' stride and their first column.
pub const RowColumns = struct {
    buffer: KitBuffer = .activations,
    offset: u32,
    row_stride: u32,
    first_column: u32 = 0,

    /// Packed rows of `width` numbers each, from `offset` in the activations.
    pub fn packedRows(offset: u32, width: u32) RowColumns {
        const rows: RowColumns = .{ .offset = offset, .row_stride = width };
        return rows;
    }
};

/// EVERY BUFFER BUT THE REPLAY's CLEARED, on `pipe`, in a recording of its own: the activations, their gradients and
/// the five buffers a parameter lives in (`zero_parameter_buffers`) zero from their first number to their last - the
/// pipe as a fresh device hands it over. A trainer clears its pipe between two jobs that lay their regions over the
/// same buffers - its flow phase, then its learner: whatever the second reserves and never writes, a statistic of a
/// part it lacks or a moment no optimiser steps, then reads zero, as it would in a process of its own. The replay's
/// ring is the learner's alone, and is left as it is.
pub fn clearBuffers(comptime M: type, pipe: *compute_host.Compute(M)) void {
    pipe.beginRecording();
    pipe.params = .{ .rows = M.acts_len, .y_off = 0 };
    pipe.run("zero_rows", M.acts_len);
    pipe.params = .{ .rows = M.dacts_len, .y_off = 0 };
    pipe.run("zero_gradient_rows", M.dacts_len);
    pipe.params = .{ .count = M.config.max, .w_off = 0 };
    pipe.run("zero_parameter_buffers", M.config.max);
    pipe.submitRecording();
}

/// `column_count` columns of `row_count` rows copied from `source` to `destination`, on the kit. The kernel follows
/// the source's buffer (`copy_columns` from activations, `copy_columns_from_gradients` from gradients), so a copy says
/// which buffer it reads and cannot read the other by mistake. The destination is always in the activations: nothing
/// copies into a gradient - a backward pass writes those itself.
pub fn copyColumns(
    comptime M: type,
    pipe: *compute_host.Compute(M),
    row_count: u32,
    column_count: u32,
    source: RowColumns,
    destination: RowColumns,
) void {
    const into_activations: bool = destination.buffer == .activations;
    assertf(into_activations, @src(), "copyColumns: a copy writes into the activations, not the gradients", .{});
    pipe.params = .{
        .rows = row_count,
        .count = column_count,
        .x_off = source.offset,
        .stride = source.row_stride,
        .col = source.first_column,
        .y_off = destination.offset,
        .destination_stride = destination.row_stride,
        .destination_column = destination.first_column,
    };
    const thread_count: u32 = row_count * column_count;
    switch (source.buffer) {
        .activations => pipe.run("copy_columns", thread_count),
        .gradients => pipe.run("copy_columns_from_gradients", thread_count),
    }
}

/// WHERE A STATISTIC's CHUNKS' SUMS GO (`runStatistic`): `floats` numbers of the parameters from `at` - room for
/// floats / 3 chunks of a statistic of three sums, three times as many of one of a single sum.
pub const StatisticPartials = struct {
    at: u32,
    floats: u32,
};

/// A STATISTIC FOR THE LOG: kernel `kernel` with `inputs`, writing at `inputs.stat_off`. A statistic the kernels sum
/// in chunks (`M.ChunkedStatistic`) runs in its two passes - one thread per chunk of its terms, the chunks as short as
/// the least chunk allows and few enough for `partials` to hold their sums (`M.statisticChunkLength`), then one
/// thread adding them; any other in one thread:
///
///     3.2 million terms, room for 6,144 sums of one   ->   chunks of 1,024: 3,125 threads, then one adding 3,125
///     40,000 terms                                    ->   chunks of 1,024: 40 threads, then one adding 40
///     500 terms                                       ->   one chunk: one thread, then one adding its one sum
pub fn runStatistic(
    comptime M: type,
    pipe: *compute_host.Compute(M),
    comptime kernel: []const u8,
    inputs: M.Params,
    partials: StatisticPartials,
) void {
    if (!@hasField(M.ChunkedStatistic, kernel)) {
        pipe.params = inputs;
        pipe.run(kernel, 1);
        return;
    }
    const statistic: M.ChunkedStatistic = @field(M.ChunkedStatistic, kernel);
    const terms: u32 = M.statisticTerms(statistic, inputs.rows, inputs.count, inputs.lat_steps);
    const most_chunks: u32 = partials.floats / statistic.sumCount();
    assertf(most_chunks > 0, @src(), "runStatistic: room for no chunk's sums of {s}", .{kernel});
    const chunk_length: u32 = M.statisticChunkLength(terms, most_chunks);
    const chunk_count: u32 = M.statisticChunks(terms, chunk_length);
    var chunked: M.Params = inputs;
    chunked.stat_chunk = chunk_length;
    chunked.stat_partials_off = partials.at;
    pipe.params = chunked;
    pipe.run(kernel ++ "_partials", @max(chunk_count, 1));
    pipe.run(kernel, 1);
}

/// The offsets of everything in the kit's buffers, handed out in order - a counter per buffer, nothing more. Every
/// region a network or a rollout needs is RESERVED here first; only then are the buffers made, sized from the totals,
/// and filled. So every offset is known before a single float is allocated, and no two regions can overlap:
///
///     reserveActs(48)  -> 0        acts:  [ 0 ........ 48 )
///     reserveActs(16)  -> 48              [ 0 ........ 48 | 48 .. 64 )
///     reserveActs(32)  -> 64              [ 0 ........ 48 | 48 .. 64 | 64 ...... 96 )      acts_floats = 96
///
/// A params offset is a grads offset too (this file's head): the two buffers are laid out alike.
pub const KitLayout = struct {
    /// Floats reserved so far in each buffer - and so, at the end, the size each buffer must have. The ring's is the
    /// replay of records' own buffer, in a kernel module that has one (`zn_mlp.Buffers.ring`).
    params_floats: u32 = 0,
    acts_floats: u32 = 0,
    dacts_floats: u32 = 0,
    ring_floats: u32 = 0,

    /// `float_count` floats of params (and of grads, at the same offset): where they begin.
    pub fn reserveParams(layout: *KitLayout, float_count: u32) u32 {
        const region_start: u32 = layout.params_floats;
        layout.params_floats += float_count;
        return region_start;
    }

    /// `float_count` floats of acts: where they begin.
    pub fn reserveActs(layout: *KitLayout, float_count: u32) u32 {
        const region_start: u32 = layout.acts_floats;
        layout.acts_floats += float_count;
        return region_start;
    }

    /// `float_count` floats of dacts: where they begin.
    pub fn reserveDacts(layout: *KitLayout, float_count: u32) u32 {
        const region_start: u32 = layout.dacts_floats;
        layout.dacts_floats += float_count;
        return region_start;
    }

    /// `float_count` floats of the replay's ring buffer: where they begin.
    pub fn reserveRing(layout: *KitLayout, float_count: u32) u32 {
        const region_start: u32 = layout.ring_floats;
        layout.ring_floats += float_count;
        return region_start;
    }

    /// The floats the ring buffer of kernel module `M` holds - 0 for a module without one, so that nothing may be
    /// reserved in it.
    fn ringCapacity(comptime M: type) u32 {
        return if (@hasDecl(M, "ring_len")) M.ring_len else 0;
    }

    /// That every region this layout reserved lies inside the kit's own buffers (`M`, the kernel module): acts holds
    /// `M.acts_len` floats, dacts `M.dacts_len` (or `M.config.max` in a module that does not size it on its own),
    /// params
    /// and grads `M.config.max` each. A layout past them would have kernels read and write beyond a buffer's end - on a
    /// device, into whatever lies after it - so whoever sizes buffers from a layout asserts this before the first
    /// upload, and the message names every number.
    /// The layout against the kit's buffers, as an error naming the first that is too small - so a learner refuses a
    /// configuration that does not fit, naming the buffer to enlarge, where `requireFitsKit` would stop the program.
    pub fn checkFitsKit(
        layout: KitLayout,
        comptime M: type,
    ) error{ KitActivationsTooSmall, KitGradientsTooSmall, KitParametersTooSmall, KitRingTooSmall }!void {
        const dacts_capacity: u32 = if (@hasDecl(M, "dacts_len")) M.dacts_len else M.config.max;
        if (layout.acts_floats > M.acts_len) {
            return error.KitActivationsTooSmall;
        }
        if (layout.dacts_floats > dacts_capacity) {
            return error.KitGradientsTooSmall;
        }
        if (layout.params_floats > M.config.max) {
            return error.KitParametersTooSmall;
        }
        if (layout.ring_floats > ringCapacity(M)) {
            return error.KitRingTooSmall;
        }
    }

    pub fn requireFitsKit(layout: KitLayout, comptime M: type) void {
        const acts_capacity: u32 = M.acts_len;
        const dacts_capacity: u32 = if (@hasDecl(M, "dacts_len")) M.dacts_len else M.config.max;
        const other_capacity: u32 = M.config.max;
        const ring_capacity: u32 = ringCapacity(M);
        const acts_fit: bool = layout.acts_floats <= acts_capacity;
        const dacts_fit: bool = layout.dacts_floats <= dacts_capacity;
        const params_fit: bool = layout.params_floats <= other_capacity;
        const ring_fits: bool = layout.ring_floats <= ring_capacity;
        const message: []const u8 = "the layout needs {d} acts, {d} dacts, {d} params and {d} of the ring; " ++
            "the kit holds {d} acts, {d} dacts, {d} of each of the parameters' buffers and {d} of the ring";
        assertf(acts_fit and dacts_fit and params_fit and ring_fits, @src(), message, .{
            layout.acts_floats,
            layout.dacts_floats,
            layout.params_floats,
            layout.ring_floats,
            acts_capacity,
            dacts_capacity,
            other_capacity,
            ring_capacity,
        });
    }

    /// The largest of the three sizes: how many values of each buffer a readback must hold to see all of it
    /// (`compute_host.Compute.element_count`).
    pub fn largestBuffer(layout: KitLayout) u32 {
        const larger_of_acts_and_dacts: u32 = @max(layout.acts_floats, layout.dacts_floats);
        return @max(larger_of_acts_and_dacts, layout.params_floats);
    }
};

// ============================================================================================================
// ONE LAYER
// ============================================================================================================

/// The activation of a plain network's hidden layers (`KitNetwork.initDense`, `Spec.act`): ELU at alpha 1 is XMimic's
/// critic's (`zm.elu`).
pub const DenseActivation = enum { relu, tanh, elu };

/// What a layer is on the kit (this file's head).
pub const KitLayerKind = enum {
    /// A plain dense layer with a tanh, a relu or an ELU fused into its linear part (`dense_fwd`'s own activation): a
    /// `KitMlp`'s hidden layers, and a critic's in XMimic's form (ELU, no norm). Its backward scales the arriving
    /// gradient by the activation's slope, read from the stored output (`act_bwd`), in place.
    dense_tanh,
    dense_relu,
    dense_elu,
    /// A `NormedDense` ending in Mish: every hidden layer of every EfficientTDMPC network.
    normed_mish,
    /// A `NormedDense` ending in SiLU: every hidden layer of a world model in the normed form (`robot_latent_kit`'s
    /// `WorldForm.normed_silu`).
    normed_silu,
    /// A `NormedDense` ending in SimNorm: the last layer of the encoder and of each dynamics head, whose output is a
    /// latent state.
    normed_simnorm,
    /// A plain linear `Dense`: the last layer of a head whose outputs are logits (reward, value) or a policy's
    /// parameters.
    plain,

    /// Whether a layer of this kind is NORMED: a layer norm, a gain and a norm bias between its linear part and its
    /// activation, with regions of their own.
    pub fn isNormed(kind: KitLayerKind) bool {
        return switch (kind) {
            .normed_mish, .normed_silu, .normed_simnorm => true,
            .dense_tanh, .dense_relu, .dense_elu, .plain => false,
        };
    }

    /// The kit's code for the activation `dense_fwd` fuses into a layer of this kind - linear for every kind whose
    /// activation, if any, is a kernel of its own.
    pub fn fusedActivation(kind: KitLayerKind, comptime M: type) u32 {
        return switch (kind) {
            .dense_tanh => @backingInt(M.Act.tanh),
            .dense_relu => @backingInt(M.Act.relu),
            .dense_elu => @backingInt(M.Act.elu),
            .normed_mish, .normed_silu, .normed_simnorm, .plain => @backingInt(M.Act.linear),
        };
    }
};

/// One layer's shape, where its parameters are, and its norm's settings. Its parameters, from `weights_offset` on:
///
///     W           input_width x output_width     W[i, o] at weights_offset + i * output_width + o
///     b           output_width
///     gain        output_width                    a normed layer only
///     norm bias   output_width                    a normed layer only
pub const KitLayer = struct {
    kind: KitLayerKind,
    input_width: u32,
    output_width: u32,
    /// Where W begins in params - and its gradient in grads.
    weights_offset: u32,
    /// A normed layer's epsilon, added to the variance inside the square root.
    norm_epsilon: f32,
    /// A SimNorm layer's group: its outputs are softmaxed in consecutive groups of this many.
    simnorm_group: u32,
    /// The dropout rate on a normed layer's linear outputs (`zimrnum.NormedDense.dropout`): 0 for none. An
    /// application that drops out (`Dropout.on`) multiplies them by a mask before the norm, as the CPU graph does.
    dropout: f32 = 0,

    /// Where the gains begin: after W and b.
    pub fn gainsOffset(layer: KitLayer) u32 {
        const weight_floats: u32 = layer.input_width * layer.output_width;
        const bias_floats: u32 = layer.output_width;
        return layer.weights_offset + weight_floats + bias_floats;
    }

    /// How many floats the layer's parameters take: W and b, and for a normed layer the gain and the norm bias.
    pub fn parameterFloats(layer: KitLayer) u32 {
        const linear_floats: u32 = layer.input_width * layer.output_width + layer.output_width;
        const is_normed: bool = layer.kind.isNormed();
        const norm_floats: u32 = if (is_normed) 2 * layer.output_width else 0;
        return linear_floats + norm_floats;
    }
};

/// A LINEAR LAYER's FIRST PARAMETERS AS PYTORCH DRAWS THEM (`nn.Linear`'s `reset_parameters`): its weights and bias
/// (`parameters`, in whatever order they are laid) each uniform in [-1/sqrt(`fan_in`), 1/sqrt(`fan_in`)] - the
/// weights' Kaiming draw at a = sqrt(5) comes to that bound, and the bias's is it by definition. The Control Operators
/// networks' start (`KitSkipNetwork.writeInitialParams`, `KitNetwork.writePytorchParams`).
pub fn drawPytorchLinear(random: Random, parameters: []f32, fan_in: u32) void {
    const bound: f32 = 1 / @sqrt(_f32(fan_in));
    for (parameters) |*parameter| {
        const unit: f32 = random.float(f32);
        parameter.* = (2 * unit - 1) * bound;
    }
}

/// Where one APPLICATION keeps one layer's values (this file's head), each [rows, width] row-major. The forward
/// writes them going down; the backward walks back up, each step reading what its forward step left:
///
///     FORWARD, top to bottom                          BACKWARD, bottom to top
///
///     inputs              x                           inputs_gradient            dx
///       | dense_fwd                                     ^ dense_bwd_x            (dense_bwd_w: W's and b's)
///       v                                               |
///     linear_outputs      p = b + x W                 linear_outputs_gradient    dp
///       | norm_fwd        writes n and inv too          ^ norm_bwd               reads n, inv
///       v                                               |                        (norm_params_bwd: the gain's
///     scaled_values       s = n x gain + norm bias    scaled_values_gradient     ds   and the norm bias's)
///       | mish_fwd, silu_fwd, or simnorm_fwd            ^ mish_bwd or silu_bwd (reads s), or simnorm_bwd (reads y)
///       v                                               |
///     outputs             y                           outputs_gradient           dy  - arriving from above
///
///     n: normalised_rows, the row's values less its mean, over its spread; inv: inverse_spreads, one per row
///
/// A plain layer is the first step alone: its outputs ARE its linear outputs, and its backward is the dense one. A
/// dense layer with a fused tanh or relu is the first step too, its activation inside `dense_fwd`: its outputs are
/// the activated values, and its backward first scales the arriving gradient by the activation's slope at them.
pub const LayerRegions = struct {
    // acts
    /// The dropout mask, [rows, outputs] - reserved only for a dropout layer in an application that drops out.
    dropout_mask: u32 = 0,
    linear_outputs: u32,
    normalised_rows: u32,
    inverse_spreads: u32,
    scaled_values: u32,
    outputs: u32,
    // dacts
    scaled_values_gradient: u32,
    linear_outputs_gradient: u32,
    inputs_gradient: u32,
};

/// What one layer's backward computes, so which gradient regions it reserves: nothing (a forward alone); the
/// gradients its parameters take and the one at its inputs, which the layer below it - or whatever made the network's
/// inputs - reads in turn; or its parameters' alone, when nothing reads the one at its inputs (a fit's first layer).
pub const LayerBackward = enum {
    none,
    parameters_and_inputs,
    parameters_only,
};

/// What an application is for: a forward and its backward (a network that learns from it, and whatever made its
/// inputs from the gradient at them); a forward alone (a network read to act, to plan or to make targets) - which
/// reserves no gradient regions, a third of a layer's floats or more, and refuses a backward; or a FIT, a forward and
/// its backward into the parameters alone (a critic regressed toward its targets): nothing wants the gradient at the
/// network's inputs, so the first layer's - a whole input row wide each - is neither reserved nor computed.
pub const ApplicationUse = enum {
    forward_and_backward,
    forward_only,
    fit,

    /// What layer `layer_index`'s backward computes under this use.
    pub fn layerBackward(use: ApplicationUse, layer_index: usize) LayerBackward {
        return switch (use) {
            .forward_and_backward => .parameters_and_inputs,
            .forward_only => .none,
            .fit => if (layer_index == 0) .parameters_only else .parameters_and_inputs,
        };
    }
};

/// Whether an application drops out (`KitLayer.dropout`): the world model's value heads do while they train; the same
/// heads read as targets, and every network applied to act or to make targets, do not - as on the CPU, where dropout
/// happens only where a generator is handed in.
pub const Dropout = enum {
    off,
    on,
};

/// What a dropout mask's generator is the generator OF (`Application.writeDropoutMasks`): of the whole network, which
/// hands each layer its own split by the layer's index - as `zimrnum.Mlp.apply` does with the generator it is given -
/// or of the dropout layer itself, used as it is - as `zimrnum.Graph.resampleDropout` draws each dropout node's mask
/// from its own split of the update's generator. A network has one dropout layer at most (an `Mlp`'s first hidden one),
/// so a layer's generator is that layer's.
pub const DropoutGenerator = enum {
    network,
    layer,
};

/// What a backward does with the parameters' gradients: write them over what is in grads, add them to it, or not
/// compute them at all. A network applied once overwrites. A network applied at several steps of a window - a
/// dynamics head - must end with the SUM of every step's gradient, since every step used the same weights: its first
/// backward overwrites, and every later one adds. A network held FIXED - a world model a policy learns through -
/// passes the gradient on to its inputs and computes none for its own parameters (`none`): grads keep what they held,
/// and the parameters' kernels, a layer's largest backward work, are not run.
pub const ParameterGradients = enum {
    overwrite,
    add,
    none,

    /// The kit's `accumulate` flag for this choice - asked only where the gradients are computed: a network held fixed
    /// runs no kernel that reads it.
    fn accumulateFlag(parameter_gradients: ParameterGradients) u32 {
        const computed: bool = parameter_gradients != .none;
        assertf(computed, @src(), "accumulateFlag: a network held fixed computes no gradients to accumulate", .{});
        return switch (parameter_gradients) {
            .overwrite, .none => 0,
            .add => 1,
        };
    }
};

// ============================================================================================================
// A NETWORK
// ============================================================================================================

/// A zimrnum `Mlp(f32)` on the kit: its layers, each with where its parameters are (this file's head). `M` is the
/// kit's kernel module (`gpu/zn_mlp.zig`). It is a type parameter, as `robot_latent_kit`'s is, so that this file does
/// not import the module itself: the module is compiled for the device and for the host alike, and the code that
/// drives the kit already holds it.
pub fn KitNetwork(comptime M: type) type {
    return struct {
        const Self = @This();
        /// A pipe of the kit: the device, or the CPU twin (`compute_host.Compute.initCpu`).
        pub const Pipe = compute_host.Compute(M);

        layers: []const KitLayer,

        /// `mlp` placed on the kit: every layer's parameters reserved in `layout`, in order - the hidden layers, then
        /// the last. Memory: the layer list in `arena`.
        pub fn init(arena: Allocator, layout: *KitLayout, mlp: zn.Mlp(f32)) !Self {
            const layer_count: usize = mlp.hidden.len + 1;
            const layers: []KitLayer = try arena.alloc(KitLayer, layer_count);
            for (mlp.hidden, layers[0..mlp.hidden.len]) |hidden_layer, *layer| {
                layer.* = normedLayer(layout, hidden_layer);
            }
            const last_index: usize = layer_count - 1;
            layers[last_index] = switch (mlp.last) {
                .normed => |last_normed| normedLayer(layout, last_normed),
                .plain => |last_plain| plainLayer(layout, last_plain),
            };
            const network: Self = .{ .layers = layers };
            return network;
        }

        /// A network of plain dense layers, `input_width` -> each of `hidden_widths` -> `output_width`, the hidden
        /// layers through `hidden_activation` and the last one linear (`KitMlp`'s shape): its parameters reserved in
        /// `layout`, each layer's W then b. Memory: the layer list in `arena`.
        pub fn initDense(
            arena: Allocator,
            layout: *KitLayout,
            input_width: u32,
            hidden_widths: []const u32,
            output_width: u32,
            hidden_activation: DenseActivation,
        ) !Self {
            const layer_count: usize = hidden_widths.len + 1;
            const layers: []KitLayer = try arena.alloc(KitLayer, layer_count);
            var layer_input_width: u32 = input_width;
            for (layers, 0..) |*layer, layer_index| {
                const is_last: bool = layer_index + 1 == layer_count;
                const layer_output_width: u32 = if (is_last) output_width else hidden_widths[layer_index];
                const kind: KitLayerKind = if (is_last) .plain else switch (hidden_activation) {
                    .tanh => .dense_tanh,
                    .relu => .dense_relu,
                    .elu => .dense_elu,
                };
                layer.* = .{
                    .kind = kind,
                    .input_width = layer_input_width,
                    .output_width = layer_output_width,
                    .weights_offset = 0,
                    .norm_epsilon = 0,
                    .simnorm_group = 8,
                };
                layer.weights_offset = layout.reserveParams(layer.parameterFloats());
                layer_input_width = layer_output_width;
            }
            const network: Self = .{ .layers = layers };
            return network;
        }

        /// A `NormedDense` as a kit layer, its parameters reserved.
        fn normedLayer(layout: *KitLayout, normed: zn.NormedDense(f32)) KitLayer {
            const kind: KitLayerKind = switch (normed.activation) {
                .mish => .normed_mish,
                .silu => .normed_silu,
                .sim_norm => .normed_simnorm,
                else => normed_kind: {
                    const activation_name: []const u8 = @tagName(normed.activation);
                    assertUnreachable(@src(), "KitNetwork: a normed layer ending in {s} has no kernels on the kit", .{
                        activation_name,
                    });
                    break :normed_kind .normed_mish;
                },
            };
            // A Mish or SiLU layer's group is never read; the kit's own default stands in for it.
            const simnorm_group: u32 = switch (normed.activation) {
                .sim_norm => |group| @intCast(group),
                else => 8,
            };
            var layer: KitLayer = .{
                .kind = kind,
                .input_width = @intCast(normed.dense.weight.shape[0]),
                .output_width = @intCast(normed.dense.weight.shape[1]),
                .weights_offset = 0,
                .norm_epsilon = normed.norm.epsilon,
                .simnorm_group = simnorm_group,
                .dropout = normed.dropout,
            };
            layer.weights_offset = layout.reserveParams(layer.parameterFloats());
            return layer;
        }

        /// A plain `Dense` as a kit layer, its parameters reserved.
        fn plainLayer(layout: *KitLayout, plain: zn.Dense(f32)) KitLayer {
            var layer: KitLayer = .{
                .kind = .plain,
                .input_width = @intCast(plain.weight.shape[0]),
                .output_width = @intCast(plain.weight.shape[1]),
                .weights_offset = 0,
                .norm_epsilon = 0,
                .simnorm_group = 8,
            };
            layer.weights_offset = layout.reserveParams(layer.parameterFloats());
            return layer;
        }

        /// THE FIRST PARAMETERS OF A NETWORK OF PLAIN AND DENSE LAYERS as PyTorch draws an `nn.Linear`'s
        /// (`drawPytorchLinear`): every layer's weights and bias uniform in +-1/sqrt(its input width), into
        /// `host_params` at the layers' own offsets - the Control Operators autoencoder's start
        /// (`character_flow_kit.PoseAutoencoder`). A normed layer's gain and norm bias have no PyTorch draw to follow
        /// here, and are refused.
        pub fn writePytorchParams(
            network: Self,
            random: Random,
            host_params: []f32,
        ) void {
            for (network.layers) |layer| {
                const is_normed: bool = layer.kind.isNormed();
                assertf(!is_normed, @src(), "writePytorchParams: a {s} layer", .{@tagName(layer.kind)});
                const linear_floats: u32 = layer.input_width * layer.output_width + layer.output_width;
                const linear_parameters: []f32 = host_params[layer.weights_offset..][0..linear_floats];
                drawPytorchLinear(random, linear_parameters, layer.input_width);
            }
        }

        /// Where the network's parameters begin in params - its first layer's W.
        pub fn paramsStart(network: Self) u32 {
            return network.layers[0].weights_offset;
        }

        /// Where the network's parameters end in params: one past its last layer's last parameter. A network's
        /// layers are placed one after another (`init`), so [paramsStart, paramsEnd) is all of it.
        pub fn paramsEnd(network: Self) u32 {
            const last_layer: KitLayer = network.layers[network.layers.len - 1];
            return last_layer.weights_offset + last_layer.parameterFloats();
        }

        /// How many inputs the network reads: its first layer's.
        pub fn inputWidth(network: Self) u32 {
            return network.layers[0].input_width;
        }

        /// The network's output width: its last layer's.
        pub fn outputWidth(network: Self) u32 {
            const last_layer: KitLayer = network.layers[network.layers.len - 1];
            return last_layer.output_width;
        }

        /// The widest any layer's output is - what `forwardHost`'s scratch is sized by (two of them).
        pub fn widestOutput(network: Self) u32 {
            var widest: u32 = 0;
            for (network.layers) |layer| {
                widest = @max(widest, layer.output_width);
            }
            return widest;
        }

        /// THE NETWORK ON THE HOST, for one input row: every layer as the kit's kernels compute it, from `params`
        /// laid out as the kit lays them (this network's offsets) - for acting on the CPU from a mirror of the
        /// device's weights. Each layer, as its kind says:
        ///
        ///     linear      p_o = b_o + sum over i of x_i W_io          (the bias first, then the inputs in order:
        ///                                                              `dense_fwd`'s order)
        ///     dense_tanh  tanh(p);   dense_relu  max(0, p);   dense_elu  elu(p) at alpha 1 (`zm.elu`)
        ///     normed_*    the layer norm of p (zimrmath's row statistics, as `norm_fwd`), times the gain, plus the
        ///                 norm bias; then Mish, SiLU, or SimNorm's softmax over each group
        ///     plain       p itself
        ///
        /// `layer_scratch` holds two of the widest layer's outputs (`widestOutput`), the layers' values passed back
        /// and forth between them; the last layer writes into `output`.
        pub fn forwardHost(
            network: Self,
            params: []const f32,
            input: []const f32,
            layer_scratch: []f32,
            output: []f32,
        ) void {
            const widest: usize = network.widestOutput();
            assertf(layer_scratch.len >= 2 * widest, @src(), "scratch of {d}, the layers need {d}", .{
                layer_scratch.len,
                2 * widest,
            });
            var layer_input: []const f32 = input;
            for (network.layers, 0..) |layer, layer_index| {
                const is_last: bool = layer_index + 1 == network.layers.len;
                const scratch_half: []f32 = layer_scratch[(layer_index % 2) * widest ..][0..widest];
                const output_width: u32 = layer.output_width;
                const layer_output: []f32 = if (is_last) output[0..output_width] else scratch_half[0..output_width];
                hostLayer(layer, params, layer_input, layer_output);
                layer_input = layer_output;
            }
        }

        /// One layer of `forwardHost`, in the kernels' arithmetic.
        fn hostLayer(
            layer: KitLayer,
            params: []const f32,
            layer_input: []const f32,
            layer_output: []f32,
        ) void {
            const in_width: usize = layer.input_width;
            const out_width: usize = layer.output_width;
            const weights: []const f32 = params[layer.weights_offset..][0 .. in_width * out_width];
            const biases: []const f32 = params[layer.weights_offset + in_width * out_width ..][0..out_width];
            // ELU's alpha, the kernels' (`zn_mlp.activate`): PyTorch's default, XMimic's critic's.
            const elu_alpha: f32 = 1.0;
            for (layer_output, 0..) |*value, output_index| {
                var accumulated: f32 = biases[output_index];
                for (layer_input[0..in_width], 0..) |input_value, input_index| {
                    accumulated += input_value * weights[input_index * out_width + output_index];
                }
                value.* = switch (layer.kind) {
                    .dense_tanh => zm.tanh(accumulated),
                    .dense_relu => @max(accumulated, 0),
                    .dense_elu => zm.elu(accumulated, elu_alpha),
                    .normed_mish, .normed_silu, .normed_simnorm, .plain => accumulated,
                };
            }
            if (!layer.kind.isNormed()) {
                return;
            }
            // The layer norm over the row, then the gain and the norm bias - `norm_fwd`'s arithmetic.
            const statistics: zm.LayerNormStatistics(f32) = zm.layerNormRowStatistics(
                f32,
                zn.SliceRow(f32),
                .{ .values = layer_output },
                out_width,
                layer.norm_epsilon,
            );
            const gains: []const f32 = params[layer.gainsOffset()..][0..out_width];
            const norm_biases: []const f32 = params[layer.gainsOffset() + out_width ..][0..out_width];
            for (layer_output, gains, norm_biases) |*value, gain, norm_bias| {
                const normalised: f32 = zm.layerNormValue(f32, value.*, statistics);
                value.* = normalised * gain + norm_bias;
            }
            switch (layer.kind) {
                .normed_mish => for (layer_output) |*value| {
                    value.* = zm.mish(value.*);
                },
                .normed_silu => for (layer_output) |*value| {
                    value.* = zm.silu(value.*);
                },
                .normed_simnorm => {
                    const group: usize = layer.simnorm_group;
                    var group_start: usize = 0;
                    while (group_start < out_width) : (group_start += group) {
                        const group_values: []f32 = layer_output[group_start..][0..group];
                        const group_statistics: zm.SoftmaxGroupStatistics(f32) = zm.softmaxGroupStatistics(
                            f32,
                            zn.SliceRow(f32),
                            .{ .values = group_values },
                            0,
                            group,
                        );
                        for (group_values) |*value| {
                            value.* = zm.softmaxGroupValue(f32, value.*, group_statistics);
                        }
                    }
                },
                else => {},
            }
        }

        /// `mlp`'s numbers copied into the host's copy of params, at this network's offsets - every tensor of every
        /// layer in zimrnum's order, which is the order the kit's kernels read them in.
        pub fn writeParams(network: Self, mlp: zn.Mlp(f32), params: []f32) void {
            const hidden_layers: []const KitLayer = network.layers[0..mlp.hidden.len];
            for (mlp.hidden, hidden_layers) |hidden_layer, layer| {
                const tensors: [4]zn.Tensor(f32) = hidden_layer.tensors();
                writeTensors(params, layer.weights_offset, &tensors);
            }
            const last_layer: KitLayer = network.layers[network.layers.len - 1];
            switch (mlp.last) {
                .normed => |last_normed| {
                    const tensors: [4]zn.Tensor(f32) = last_normed.tensors();
                    writeTensors(params, last_layer.weights_offset, &tensors);
                },
                .plain => |last_plain| {
                    const tensors = [2]zn.Tensor(f32){ last_plain.weight, last_plain.bias };
                    writeTensors(params, last_layer.weights_offset, &tensors);
                },
            }
        }

        /// The numbers of `dense_layers` - zimrnum `Dense` layers, one a layer of this network - copied into the host's
        /// copy of params at this network's offsets, each layer's weight then its bias, as the kit reads them: how a
        /// plain network starts from a zimrnum start (`zn.InitScheme`), as a critic in XMimic's form starts from
        /// PyTorch's (`fan_in_uniform`). Every layer of this network must be plain, and each `Dense` its layer's shape.
        pub fn writeDenseParams(
            network: Self,
            dense_layers: []const zn.Dense(f32),
            params: []f32,
        ) void {
            const same_depth: bool = dense_layers.len == network.layers.len;
            assertf(same_depth, @src(), "{d} dense layers for a network of {d}", .{
                dense_layers.len,
                network.layers.len,
            });
            for (dense_layers, network.layers) |dense, layer| {
                const fits_layer: bool = !layer.kind.isNormed() and dense.weight.shape[0] == layer.input_width and
                    dense.weight.shape[1] == layer.output_width;
                assertf(fits_layer, @src(), "a dense layer of {d} -> {d} for a {s} layer of {d} -> {d}", .{
                    dense.weight.shape[0],
                    dense.weight.shape[1],
                    @tagName(layer.kind),
                    layer.input_width,
                    layer.output_width,
                });
                const tensors = [2]zn.Tensor(f32){ dense.weight, dense.bias };
                writeTensors(params, layer.weights_offset, &tensors);
            }
        }

        /// Tensors written one after another from `region_start`.
        fn writeTensors(
            params: []f32,
            region_start: u32,
            tensors: []const zn.Tensor(f32),
        ) void {
            var write_at: usize = region_start;
            for (tensors) |tensor| {
                @memcpy(params[write_at..][0..tensor.data.len], tensor.data);
                write_at += tensor.data.len;
            }
        }

        /// A new application of the network over `row_count` rows (this file's head), without dropout: its regions
        /// reserved in `layout`. Memory: the region list in `arena`.
        pub fn application(
            network: Self,
            arena: Allocator,
            layout: *KitLayout,
            row_count: u32,
        ) !Application {
            return network.applicationFor(arena, layout, row_count, .forward_and_backward, .off);
        }

        /// A new application over `row_count` rows for a forward alone (`ApplicationUse.forward_only`): no gradient
        /// regions, no dropout - a network read to act, to plan or to make targets. Memory: the region list in `arena`.
        pub fn forwardOnlyApplication(
            network: Self,
            arena: Allocator,
            layout: *KitLayout,
            row_count: u32,
        ) !Application {
            return network.applicationFor(arena, layout, row_count, .forward_only, .off);
        }

        /// A new application over `row_count` rows for a fit (`ApplicationUse.fit`): its backward reaches every
        /// parameter and stops there - no gradient at the inputs - without dropout. Memory: the region list in
        /// `arena`.
        pub fn fitApplication(
            network: Self,
            arena: Allocator,
            layout: *KitLayout,
            row_count: u32,
        ) !Application {
            return network.applicationFor(arena, layout, row_count, .fit, .off);
        }

        /// A new application over `row_count` rows that drops out as `dropout` says - with a mask region for every
        /// dropout layer when it does (`Application.writeDropoutMasks` fills them). Memory: the region list in
        /// `arena`.
        pub fn applicationDropping(
            network: Self,
            arena: Allocator,
            layout: *KitLayout,
            row_count: u32,
            dropout: Dropout,
        ) !Application {
            return network.applicationFor(arena, layout, row_count, .forward_and_backward, dropout);
        }

        /// A new application over `row_count` rows for `use`, dropping out as `dropout` says: each layer's regions in
        /// turn - its backward's as the use asks (`ApplicationUse.layerBackward`), then its dropout mask where it
        /// drops out. Memory: the region list in `arena`.
        fn applicationFor(
            network: Self,
            arena: Allocator,
            layout: *KitLayout,
            row_count: u32,
            use: ApplicationUse,
            dropout: Dropout,
        ) !Application {
            const all_regions: []LayerRegions = try arena.alloc(LayerRegions, network.layers.len);
            for (network.layers, all_regions, 0..) |layer, *regions, layer_index| {
                const layer_backward: LayerBackward = use.layerBackward(layer_index);
                regions.* = reserveLayerRegions(layout, layer, row_count, layer_backward);
                const drops_here: bool = dropout == .on and layer.dropout > 0;
                if (drops_here) {
                    regions.dropout_mask = layout.reserveActs(row_count * layer.output_width);
                }
            }
            const new_application: Application = .{
                .network = network,
                .row_count = row_count,
                .layer_regions = all_regions,
                .dropout = dropout,
                .use = use,
            };
            return new_application;
        }

        /// One layer's regions for `row_count` rows. A plain layer reserves only its linear outputs - which are its
        /// outputs - and the gradients its backward computes (`layer_backward`): none for a forward alone, no
        /// gradient at its inputs when its parameters' alone are wanted.
        pub fn reserveLayerRegions(
            layout: *KitLayout,
            layer: KitLayer,
            row_count: u32,
            layer_backward: LayerBackward,
        ) LayerRegions {
            const output_floats: u32 = row_count * layer.output_width;
            const input_floats: u32 = row_count * layer.input_width;
            const is_normed: bool = layer.kind.isNormed();
            const normed_output_floats: u32 = if (is_normed) output_floats else 0;
            const normed_row_floats: u32 = if (is_normed) row_count else 0;
            const has_backward: bool = layer_backward != .none;
            const gradient_scale: u32 = if (has_backward) 1 else 0;
            const has_inputs_gradient: bool = layer_backward == .parameters_and_inputs;
            const inputs_gradient_scale: u32 = if (has_inputs_gradient) 1 else 0;
            var regions: LayerRegions = .{
                .linear_outputs = layout.reserveActs(output_floats),
                .normalised_rows = layout.reserveActs(normed_output_floats),
                .inverse_spreads = layout.reserveActs(normed_row_floats),
                .scaled_values = layout.reserveActs(normed_output_floats),
                .outputs = 0,
                .scaled_values_gradient = layout.reserveDacts(gradient_scale * normed_output_floats),
                .linear_outputs_gradient = layout.reserveDacts(gradient_scale * output_floats),
                .inputs_gradient = layout.reserveDacts(inputs_gradient_scale * input_floats),
            };
            regions.outputs = if (is_normed) layout.reserveActs(output_floats) else regions.linear_outputs;
            return regions;
        }

        /// One batch of rows through the network, forward and back (this file's head).
        pub const Application = struct {
            network: Self,
            row_count: u32,
            layer_regions: []const LayerRegions,
            dropout: Dropout = .off,
            use: ApplicationUse = .forward_and_backward,
            /// THE FIRST LAYER's INPUT AFFINE (zn_mlp's `inputAffine`, `in_affine_off`): where in the parameters the
            /// network's inputs' shifts and scales are - its inputs' normaliser - the first layer reading its inputs
            /// through them in the forward and the backward alike. 0: none.
            inputs_affine: u32 = 0,

            /// Whether this application drops out at `layer`.
            fn dropsAt(app: Application, layer: KitLayer) bool {
                return app.dropout == .on and layer.dropout > 0;
            }

            /// Every dropout layer's mask set to keep every unit, unscaled - 1 everywhere: the application then
            /// computes what it would without dropout, bit for bit (an update without a generator, as the CPU's
            /// without one).
            pub fn writeKeepEverything(app: Application, acts: []f32) void {
                for (app.network.layers, app.layer_regions) |layer, regions| {
                    if (!app.dropsAt(layer)) {
                        continue;
                    }
                    const mask_floats: usize = app.row_count * layer.output_width;
                    @memset(acts[regions.dropout_mask..][0..mask_floats], 1);
                }
            }

            /// Every dropout layer's mask region uploaded from the host's copy of acts, where a mask writer filled it.
            pub fn uploadDropoutMasks(
                app: Application,
                pipe: *Pipe,
                host_acts: []const f32,
            ) void {
                for (app.network.layers, app.layer_regions) |layer, regions| {
                    if (!app.dropsAt(layer)) {
                        continue;
                    }
                    const mask_floats: u32 = app.row_count * layer.output_width;
                    pipe.uploadAt(.acts, regions.dropout_mask, host_acts[regions.dropout_mask..][0..mask_floats]);
                }
            }

            /// Every dropout layer's mask for this update, written into the host's copy of acts - drawn by zimrnum's
            /// own mask (`zimrnum.fillDropoutMask`, keep = 1 - the layer's rate) from `rng`, which is the generator of
            /// the network or of its dropout layer as `generator` says (`DropoutGenerator`): so the kit drops exactly
            /// the units the CPU agent drops with the same generator.
            pub fn writeDropoutMasks(
                app: Application,
                acts: []f32,
                rng: zn.Rng,
                generator: DropoutGenerator,
            ) !void {
                for (app.network.layers, app.layer_regions, 0..) |layer, regions, layer_index| {
                    if (!app.dropsAt(layer)) {
                        continue;
                    }
                    const layer_rng: zn.Rng = switch (generator) {
                        .network => rng.split(@intCast(layer_index)),
                        .layer => rng,
                    };
                    const mask_floats: usize = app.row_count * layer.output_width;
                    const mask_slice: []f32 = acts[regions.dropout_mask..][0..mask_floats];
                    const mask_shape = [2]usize{ app.row_count, layer.output_width };
                    const mask: zn.Tensor(f32) = try .fromSlice(mask_slice, &mask_shape);
                    const keep: f32 = 1 - layer.dropout;
                    zn.fillDropoutMask(f32, mask, layer_rng, keep);
                }
            }

            /// Where the network's outputs are after `forward`: [row_count, output width] in acts.
            pub fn outputsOffset(app: Application) u32 {
                const last_regions: LayerRegions = app.layer_regions[app.layer_regions.len - 1];
                return last_regions.outputs;
            }

            /// Where the gradient at the network's inputs is after `backward`: [rows, input width] in dacts, packed.
            pub fn inputsGradientOffset(app: Application) u32 {
                const first_regions: LayerRegions = app.layer_regions[0];
                return first_regions.inputs_gradient;
            }

            /// The forward over all `row_count` rows: the inputs from acts at `inputs_offset`, each row
            /// `inputs_row_stride` floats after the one before - 0 for packed rows (the first layer's own input width).
            /// A wider stride reads the first input-width columns of each row, so the inputs can be one part of a
            /// wider row: a dynamics head reads [z | a] from a row that holds them side by side, and the
            /// concatenation is only a layout.
            pub fn forward(
                app: Application,
                pipe: *Pipe,
                inputs_offset: u32,
                inputs_row_stride: u32,
            ) void {
                app.forwardRows(pipe, app.row_count, inputs_offset, inputs_row_stride);
            }

            /// `forward` over the first `forward_row_count` rows only - a short batch, as a `KitMlp` asked about one
            /// state at a time runs it; the rest of each region is left as it was.
            pub fn forwardRows(
                app: Application,
                pipe: *Pipe,
                forward_row_count: u32,
                inputs_offset: u32,
                inputs_row_stride: u32,
            ) void {
                var layer_inputs_offset: u32 = inputs_offset;
                var layer_inputs_row_stride: u32 = inputs_row_stride;
                for (app.network.layers, app.layer_regions, 0..) |layer, regions, layer_index| {
                    // The network's inputs' affine is the first layer's alone: every later one reads its own outputs.
                    const layer_inputs_affine: u32 = if (layer_index == 0) app.inputs_affine else 0;
                    linearForward(
                        pipe,
                        layer,
                        regions,
                        forward_row_count,
                        layer_inputs_offset,
                        layer_inputs_row_stride,
                        layer_inputs_affine,
                    );
                    // Dropout on the linear outputs, before the norm - where the CPU graph's `NormedDense` drops.
                    if (app.dropsAt(layer)) {
                        const value_count: u32 = forward_row_count * layer.output_width;
                        pipe.params = .{
                            .count = value_count,
                            .x_off = regions.linear_outputs,
                            .z_off = regions.dropout_mask,
                        };
                        pipe.run("mask_values", value_count);
                    }
                    const is_normed: bool = layer.kind.isNormed();
                    if (is_normed) {
                        normAndActivationForward(pipe, layer, regions, forward_row_count);
                    }
                    // The next layer reads this one's outputs, packed.
                    layer_inputs_offset = regions.outputs;
                    layer_inputs_row_stride = 0;
                }
            }

            /// A layer's linear part: p = b + x W, in register blocks (`dense_fwd_tiled`: the untiled kernel's sums in
            /// its order) - through the layer's fused tanh or relu for a dense layer with one, its inputs read through
            /// `layer_inputs_affine` (0: as they are).
            fn linearForward(
                pipe: *Pipe,
                layer: KitLayer,
                regions: LayerRegions,
                row_count: u32,
                layer_inputs_offset: u32,
                layer_inputs_row_stride: u32,
                layer_inputs_affine: u32,
            ) void {
                pipe.params = .{
                    .rows = row_count,
                    .in_dim = layer.input_width,
                    .out_dim = layer.output_width,
                    .act = layer.kind.fusedActivation(M),
                    .x_off = layer_inputs_offset,
                    .y_off = regions.linear_outputs,
                    .w_off = layer.weights_offset,
                    .stride = layer_inputs_row_stride,
                    .in_affine_off = layer_inputs_affine,
                };
                const invocations: u32 = M.denseTiledInvocations(row_count, layer.output_width);
                pipe.run("dense_fwd_tiled", invocations);
            }

            /// A normed layer's norm - its normalised rows, inverse spreads and scaled values, one thread per row
            /// (`norm_fwd`) - then its activation: Mish or SiLU one thread per value, SimNorm one per group.
            fn normAndActivationForward(
                pipe: *Pipe,
                layer: KitLayer,
                regions: LayerRegions,
                row_count: u32,
            ) void {
                pipe.params = .{
                    .rows = row_count,
                    .out_dim = layer.output_width,
                    .x_off = regions.linear_outputs,
                    .w_off = layer.gainsOffset(),
                    .z_off = regions.normalised_rows,
                    .y_off = regions.scaled_values,
                    .l_off = regions.inverse_spreads,
                    .norm_epsilon = layer.norm_epsilon,
                };
                pipe.run("norm_fwd", row_count);
                pipe.params = .{
                    .rows = row_count,
                    .out_dim = layer.output_width,
                    .x_off = regions.scaled_values,
                    .y_off = regions.outputs,
                    .simnorm_group = layer.simnorm_group,
                };
                const value_count: u32 = row_count * layer.output_width;
                const group_count: u32 = row_count * (layer.output_width / layer.simnorm_group);
                switch (layer.kind) {
                    .normed_mish => pipe.run("mish_fwd", value_count),
                    .normed_silu => pipe.run("silu_fwd", value_count),
                    .normed_simnorm => pipe.run("simnorm_fwd", group_count),
                    .dense_tanh, .dense_relu, .dense_elu, .plain => {},
                }
            }

            /// The backward of the forward just run (the diagram at `LayerRegions`), from the gradient at the
            /// outputs - dacts at `outputs_gradient_offset`, [backward_row_count, output width] - to the gradient at
            /// the inputs, at `inputsGradientOffset()`. The parameters' gradients go to grads at the layers' offsets,
            /// as `parameter_gradients` says (`ParameterGradients`).
            ///
            /// The backward takes the FIRST `backward_row_count` rows of the forward's: an encoder that encodes a
            /// whole window in one pass, but whose gradient arrives only at the first step's latents, back-propagates
            /// those rows alone. The first layer's weight gradient reads the inputs again, so `inputs_offset` and
            /// `inputs_row_stride` are the forward's, and the inputs must still be there.
            pub fn backward(
                app: Application,
                pipe: *Pipe,
                backward_row_count: u32,
                inputs_offset: u32,
                inputs_row_stride: u32,
                outputs_gradient_offset: u32,
                parameter_gradients: ParameterGradients,
            ) void {
                const has_backward: bool = app.use != .forward_only;
                const no_backward_message: []const u8 = "a backward through a forward-only application";
                assertf(has_backward, @src(), no_backward_message, .{});
                // The gradient arriving at the layer being worked on: the network's output gradient at first, then
                // each layer's input gradient for the layer below it.
                var arriving_gradient_offset: u32 = outputs_gradient_offset;
                var layer_index: usize = app.network.layers.len;
                while (layer_index > 0) {
                    layer_index -= 1;
                    const layer: KitLayer = app.network.layers[layer_index];
                    const regions: LayerRegions = app.layer_regions[layer_index];
                    // The layer's inputs, as its forward read them: the network's for the first layer, the layer
                    // below's outputs (packed) otherwise.
                    const is_first_layer: bool = layer_index == 0;
                    const layer_inputs_offset: u32 = if (is_first_layer)
                        inputs_offset
                    else
                        app.layer_regions[layer_index - 1].outputs;
                    const layer_inputs_row_stride: u32 = if (is_first_layer) inputs_row_stride else 0;
                    const layer_inputs_affine: u32 = if (is_first_layer) app.inputs_affine else 0;
                    // The gradient at the linear part's outputs: through the activation and the norm for a normed
                    // layer; the arriving gradient scaled by its fused activation's slope, in place, for a dense layer
                    // with one; the arriving gradient itself for a plain one, whose outputs ARE its linear outputs.
                    const linear_outputs_gradient_offset: u32 = switch (layer.kind) {
                        .normed_mish, .normed_silu, .normed_simnorm => normAndActivationBackward(
                            pipe,
                            layer,
                            regions,
                            backward_row_count,
                            arriving_gradient_offset,
                            parameter_gradients,
                        ),
                        .dense_tanh, .dense_relu, .dense_elu => fusedActivationBackward(
                            pipe,
                            layer,
                            regions,
                            backward_row_count,
                            arriving_gradient_offset,
                        ),
                        .plain => arriving_gradient_offset,
                    };
                    // Dropout's backward: a dropped unit passes no gradient, a kept one passes it scaled.
                    if (app.dropsAt(layer)) {
                        const value_count: u32 = backward_row_count * layer.output_width;
                        pipe.params = .{
                            .count = value_count,
                            .dy_off = linear_outputs_gradient_offset,
                            .z_off = regions.dropout_mask,
                        };
                        pipe.run("mask_gradients", value_count);
                    }
                    // A fit wants no gradient at the network's inputs: its first layer's is not computed.
                    const layer_backward: LayerBackward = app.use.layerBackward(layer_index);
                    const wants_inputs_gradient: bool = layer_backward == .parameters_and_inputs;
                    linearBackward(
                        pipe,
                        layer,
                        regions,
                        backward_row_count,
                        layer_inputs_offset,
                        layer_inputs_row_stride,
                        layer_inputs_affine,
                        linear_outputs_gradient_offset,
                        parameter_gradients,
                        wants_inputs_gradient,
                    );
                    arriving_gradient_offset = regions.inputs_gradient;
                }
            }

            /// A dense layer's fused activation, backward: the arriving gradient scaled, in place, by the activation's
            /// slope at the stored outputs (`act_bwd`: tanh's 1 - y^2, relu's 0 or 1, both read from y). Returns the
            /// offset of the gradient now at the linear outputs - the same region.
            fn fusedActivationBackward(
                pipe: *Pipe,
                layer: KitLayer,
                regions: LayerRegions,
                backward_row_count: u32,
                arriving_gradient_offset: u32,
            ) u32 {
                pipe.params = .{
                    .rows = backward_row_count,
                    .out_dim = layer.output_width,
                    .act = layer.kind.fusedActivation(M),
                    .y_off = regions.outputs,
                    .dy_off = arriving_gradient_offset,
                };
                const value_count: u32 = backward_row_count * layer.output_width;
                pipe.run("act_bwd", value_count);
                return arriving_gradient_offset;
            }

            /// A layer's linear part, backward: the gradients of W and b (`dense_bwd_w`, one thread per parameter,
            /// each summing over the rows) unless the network is held fixed (`ParameterGradients.none`), and the
            /// gradient at the layer's inputs (`dense_bwd_x`, one thread per input value, packed) unless nothing wants
            /// it (`wants_inputs_gradient`: a fit's first layer).
            fn linearBackward(
                pipe: *Pipe,
                layer: KitLayer,
                regions: LayerRegions,
                backward_row_count: u32,
                layer_inputs_offset: u32,
                layer_inputs_row_stride: u32,
                layer_inputs_affine: u32,
                linear_outputs_gradient_offset: u32,
                parameter_gradients: ParameterGradients,
                wants_inputs_gradient: bool,
            ) void {
                if (parameter_gradients != .none) {
                    pipe.params = .{
                        .rows = backward_row_count,
                        .in_dim = layer.input_width,
                        .out_dim = layer.output_width,
                        .x_off = layer_inputs_offset,
                        .dy_off = linear_outputs_gradient_offset,
                        .w_off = layer.weights_offset,
                        .stride = layer_inputs_row_stride,
                        .accumulate = parameter_gradients.accumulateFlag(),
                        .in_affine_off = layer_inputs_affine,
                    };
                    // The weights' rows and the bias's as one more, in register blocks (`dense_bwd_w_tiled`).
                    const weight_invocations: u32 = M.denseTiledInvocations(layer.input_width + 1, layer.output_width);
                    pipe.run("dense_bwd_w_tiled", weight_invocations);
                }
                if (!wants_inputs_gradient) {
                    return;
                }
                pipe.params = .{
                    .rows = backward_row_count,
                    .in_dim = layer.input_width,
                    .out_dim = layer.output_width,
                    .dy_off = linear_outputs_gradient_offset,
                    .w_off = layer.weights_offset,
                    .dx_off = regions.inputs_gradient,
                    .in_affine_off = layer_inputs_affine,
                };
                const input_invocations: u32 = M.denseTiledInvocations(backward_row_count, layer.input_width);
                pipe.run("dense_bwd_x_tiled", input_invocations);
            }

            /// A normed layer's activation and norm, backward, from the gradient at its outputs: the gradient at the
            /// scaled values (Mish's and SiLU's from the stored s, SimNorm's from the stored outputs), the gain's and
            /// norm bias's gradients unless the network is held fixed (`ParameterGradients.none`), and the gradient
            /// at the linear outputs - whose offset it returns.
            fn normAndActivationBackward(
                pipe: *Pipe,
                layer: KitLayer,
                regions: LayerRegions,
                backward_row_count: u32,
                arriving_gradient_offset: u32,
                parameter_gradients: ParameterGradients,
            ) u32 {
                pipe.params = .{
                    .rows = backward_row_count,
                    .out_dim = layer.output_width,
                    .x_off = regions.scaled_values,
                    .y_off = regions.outputs,
                    .dy_off = arriving_gradient_offset,
                    .dx_off = regions.scaled_values_gradient,
                    .simnorm_group = layer.simnorm_group,
                };
                const value_count: u32 = backward_row_count * layer.output_width;
                const group_count: u32 = backward_row_count * (layer.output_width / layer.simnorm_group);
                switch (layer.kind) {
                    .normed_mish => pipe.run("mish_bwd", value_count),
                    .normed_silu => pipe.run("silu_bwd", value_count),
                    .normed_simnorm => pipe.run("simnorm_bwd", group_count),
                    .dense_tanh, .dense_relu, .dense_elu, .plain => {},
                }
                // The gain's and the norm bias's gradients first: they read ds, which `norm_bwd` is allowed to
                // overwrite in place.
                if (parameter_gradients != .none) {
                    pipe.params = .{
                        .rows = backward_row_count,
                        .out_dim = layer.output_width,
                        .dy_off = regions.scaled_values_gradient,
                        .z_off = regions.normalised_rows,
                        .w_off = layer.gainsOffset(),
                        .accumulate = parameter_gradients.accumulateFlag(),
                    };
                    const gain_and_norm_bias_count: u32 = 2 * layer.output_width;
                    pipe.run("norm_params_bwd", gain_and_norm_bias_count);
                }
                pipe.params = .{
                    .rows = backward_row_count,
                    .out_dim = layer.output_width,
                    .dy_off = regions.scaled_values_gradient,
                    .w_off = layer.gainsOffset(),
                    .z_off = regions.normalised_rows,
                    .l_off = regions.inverse_spreads,
                    .dx_off = regions.linear_outputs_gradient,
                };
                pipe.run("norm_bwd", backward_row_count);
                return regions.linear_outputs_gradient;
            }
        };
    };
}

/// THE RESIDENT's POLICY's OPTIMISER ON A `KitMlp` (`MlpOptimizer.clipped`; `ClippedAdam`): the gradient's whole length
/// bounded to `gradient_clip` (0: no bound), then each number to `element_clip` (0: none), then Adam at `Spec`'s rate,
/// `beta1`, `beta2` and `epsilon` - and with `muon_hidden`, Muon (`Muon`, at its default settings) in Adam's place on
/// every square hidden-to-hidden matrix: every layer's weights but the first's and the head's, as SuperMimic's MuonAdam
/// takes them and as the resident's policy does (`robot_track_resident.Options.policy_muon`). A network on this form
/// holds its clip's and Muon's working regions in acts after every other region (`KitMlp.place`).
pub const ClippedMlp = struct {
    gradient_clip: f32 = 1,
    element_clip: f32 = 0,
    muon_hidden: bool = false,
};

/// HOW A `KitMlp` STEPS ITS WEIGHTS: Adam - the default, with `Spec`'s `beta1`, `beta2` and `epsilon` - or SGD with
/// momentum (`zn_mlp.sgd`), its velocity kept where Adam keeps its first moment. A momentum of 0 is plain SGD. Or
/// clipped (`ClippedMlp`): the resident's policy's own optimiser.
pub const MlpOptimizer = union(enum) {
    adam,
    sgd: struct { momentum: f32 = 0 },
    clipped: ClippedMlp,
};

/// What a network is: its shape, how it is trained, and how many examples at a time.
pub const Spec = struct {
    inputs: u32,
    /// Hidden layer widths, in order. Empty makes a single linear layer.
    hidden: []const u32,
    outputs: u32,
    /// The activation on every hidden layer; the output layer is always linear, because a bounded
    /// output would quietly bound whatever the network is predicting.
    act: DenseActivation = .relu,
    /// Examples per step. Every buffer is sized for this, so it is fixed for the network's life.
    rows: u32 = 256,
    /// Rows of a FORWARD-ONLY application beside the training one (`setFieldInputs`, `recordFieldForward`,
    /// `requestFieldOutputs`): the network read on inputs of the caller's choosing - zimrnum_flow's grid of the field
    /// it has learned - in the same submission as the training, the batch untouched. 0, the default, reserves nothing.
    field_rows: u32 = 0,
    /// Floats of acts kept for a table of the caller's own (`KitMlp.table_offset`), which its own kernels read -
    /// zimrnum_flow's quantile table, through which its rows' kernel draws. 0, the default, reserves nothing.
    table_floats: u32 = 0,
    /// Floats of dacts kept for the caller's own kernels (`KitMlp.caller_dacts_offset`) - zimrnum_flow's mean flow
    /// targets, which the mean flow's gradient kernel reads there. 0, the default, reserves nothing.
    caller_dacts_floats: u32 = 0,
    /// How large the OUTPUT layer starts, as a uniform range around zero. One leaves it alone.
    ///
    /// A residual policy wants this tiny. Its job is to correct an open-loop controller that is
    /// already nearly right, and a network whose first outputs are large drowns that controller in
    /// noise before it has learned anything - DReCon measured the difference (their Fig 9: 0.4
    /// against 0.2 mean reward at the start of training, and the gap never closes). It matters
    /// more here than for them, because our open-loop servo is stronger than theirs.
    output_scale: f32 = 1.0,
    /// How each step moves the weights (`MlpOptimizer`).
    optimizer: MlpOptimizer = .adam,
    rate: f32 = 1.0e-3,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    epsilon: f32 = 1.0e-8,
    seed: u64 = 1,
};

/// A NETWORK's TRAINING STATE, on the host: the weights, the two moment buffers - Adam's two moments, or SGD's velocity
/// in the first - each laid out like the weights, and the steps taken, which Adam's bias corrections read. Everything a
/// `KitMlp` carries from one step to the next, so what moves its training to another pipe, another machine or a job,
/// and back (`KitMlp.requestState`, `KitMlp.putState`). The slices are the caller's, each as long as the parameters.
pub const TrainingState = struct {
    weights: []f32,
    first_moments: []f32,
    second_moments: []f32,
    step_count: u32,
};

// ============================================================================================================
// ONE CLIPPED ADAM STEP
// ============================================================================================================

/// MUON's SETTINGS - `torch.optim.Muon`'s defaults, with SuperMimic's rate adjustment (`adjust_lr_fn=
/// "match_rms_adamw"`): the step's length is the rate times 0.2 sqrt(the matrix's longer side), which gives an update
/// of about Adam's root-mean-square size, so one learning rate serves Muon's matrices and Adam's other weights.
pub const MuonSettings = struct {
    momentum: f32 = 0.95,
    /// The Newton-Schulz quintic's coefficients (a, b, c) and its rounds.
    coefficients: [3]f32 = .{ 3.4445, -4.7750, 2.0315 },
    rounds: u32 = 5,
    /// The Frobenius length's floor before the division.
    epsilon: f32 = 1e-7,
    /// Decoupled weight decay: the weights times (1 - rate x decay) before each step. 0, none: the reproductions'
    /// MuonAdam decays nothing - BlinkMimic's sets it to 0, and XMimic's step has no decay at all - where
    /// torch.optim.Muon's default, which SuperMimic's official optimiser keeps, is 0.1. Muon's steps have a fixed size
    /// whatever the gradient's, so without a decay the weights' length grows with the number of steps, and a decay
    /// holds it where the pull toward zero balances the steps (Liu et al. 2025, whose RMS matching is used here too);
    /// over the 3,500 iterations those reproductions train, the growth does not matter.
    weight_decay: f32 = 0,
};

/// MUON ON ONE SQUARE MATRIX (`zn_mlp`'s Muon kernels; `ClippedAdam.muon`), its weights `side` x `side` from params
/// `matrix_start`. Its momentum buffer is Adam's first-moment buffer over the matrix, so the state file saves it; its
/// working matrices live in acts. One step, from the clipped gradient:
///
///     momentum      buffer <- buffer + (1 - m)(g - buffer);  X = g + m (buffer - g)        (Nesterov)
///     normalise     X <- X / max(|X|_F, epsilon)
///     orthogonalise 5 x:  G = X X^T;  U = b G + c G G;  X <- a X + U X
///     step          w <- w (1 - rate x decay) - rate x 0.2 sqrt(side) x X
///
/// The iteration runs in f32, where torch's runs in bfloat16 for speed: the same arithmetic at a higher precision, so
/// nearer the exact iteration the coefficients were chosen for. A square matrix needs no transpose (torch transposes a
/// taller-than-wide one to iterate on the smaller Gram matrix).
pub const Muon = struct {
    matrix_start: u32,
    side: u32,
    settings: MuonSettings,
    chunk_floats: u32,
    /// acts: the iterate X, the next one, the Gram matrix G, the polynomial U, the length's partial sums, its inverse.
    iterate_at: u32,
    next_at: u32,
    gram_at: u32,
    polynomial_at: u32,
    partials_at: u32,
    inverse_length_at: u32,

    /// MUON ON ANOTHER MATRIX OF `first`'s SIDE, from params `matrix_start`, sharing `first`'s working matrices: a
    /// network's Muon matrices take their steps one after another (`ClippedAdam.step`), so one set of working matrices
    /// serves them all - at 1,024 wide, four million floats each.
    pub fn reserveSharing(first: Muon, matrix_start: u32) Muon {
        var muon: Muon = first;
        muon.matrix_start = matrix_start;
        return muon;
    }

    pub fn reserve(
        layout: *KitLayout,
        matrix_start: u32,
        side: u32,
        settings: MuonSettings,
    ) Muon {
        const chunk_floats: u32 = 1024;
        const count: u32 = side * side;
        const chunk_count: u32 = (count + chunk_floats - 1) / chunk_floats;
        const muon: Muon = .{
            .matrix_start = matrix_start,
            .side = side,
            .settings = settings,
            .chunk_floats = chunk_floats,
            .iterate_at = layout.reserveActs(count),
            .next_at = layout.reserveActs(count),
            .gram_at = layout.reserveActs(count),
            .polynomial_at = layout.reserveActs(count),
            .partials_at = layout.reserveActs(chunk_count),
            .inverse_length_at = layout.reserveActs(1),
        };
        return muon;
    }

    /// One step at `learning_rate`, the gradient scaled by the clip factor at acts `clip_factor_offset`.
    pub fn step(
        muon: Muon,
        comptime M: type,
        pipe: *compute_host.Compute(M),
        learning_rate: f32,
        clip_factor_offset: u32,
    ) void {
        const side: u32 = muon.side;
        const count: u32 = side * side;
        const settings: MuonSettings = muon.settings;
        // The Nesterov momentum, into the iterate.
        pipe.params = .{
            .count = count,
            .w_off = muon.matrix_start,
            .x_off = clip_factor_offset,
            .y_off = muon.iterate_at,
            .muon_momentum = settings.momentum,
        };
        pipe.run("muon_momentum", count);
        // Normalised to unit Frobenius length.
        const chunk_count: u32 = (count + muon.chunk_floats - 1) / muon.chunk_floats;
        pipe.params = .{
            .count = count,
            .stride = muon.chunk_floats,
            .x_off = muon.iterate_at,
            .y_off = muon.partials_at,
        };
        pipe.run("muon_square_partials", chunk_count);
        pipe.params = .{
            .rows = chunk_count,
            .x_off = muon.partials_at,
            .z_off = muon.inverse_length_at,
            .epsilon = settings.epsilon,
        };
        pipe.run("muon_inverse_length", 1);
        pipe.params = .{
            .count = count,
            .x_off = muon.iterate_at,
            .y_off = muon.iterate_at,
            .z_off = muon.inverse_length_at,
        };
        pipe.run("muon_scale", count);
        // The Newton-Schulz rounds, the iterate and the next swapping places.
        const a: f32 = settings.coefficients[0];
        const b: f32 = settings.coefficients[1];
        const c: f32 = settings.coefficients[2];
        const invocations: u32 = M.denseTiledInvocations(side, side);
        var iterate_at: u32 = muon.iterate_at;
        var next_at: u32 = muon.next_at;
        var newton_round: u32 = 0;
        while (newton_round < settings.rounds) : (newton_round += 1) {
            // G = X X^T
            pipe.params = .{
                .rows = side,
                .in_dim = side,
                .out_dim = side,
                .x_off = iterate_at,
                .v_off = iterate_at,
                .y_off = muon.gram_at,
                .muon_b_transposed = 1,
            };
            pipe.run("muon_matmul_tiled", invocations);
            // U = c G G + b G
            pipe.params = .{
                .rows = side,
                .in_dim = side,
                .out_dim = side,
                .x_off = muon.gram_at,
                .v_off = muon.gram_at,
                .u_off = muon.gram_at,
                .y_off = muon.polynomial_at,
                .muon_alpha = c,
                .muon_beta = b,
            };
            pipe.run("muon_matmul_tiled", invocations);
            // X' = U X + a X
            pipe.params = .{
                .rows = side,
                .in_dim = side,
                .out_dim = side,
                .x_off = muon.polynomial_at,
                .v_off = iterate_at,
                .u_off = iterate_at,
                .y_off = next_at,
                .muon_beta = a,
            };
            pipe.run("muon_matmul_tiled", invocations);
            const previous_at: u32 = iterate_at;
            iterate_at = next_at;
            next_at = previous_at;
        }
        // The step: decay, then the orthogonalised update at the adjusted rate.
        const longer_side: f32 = _f32(side);
        const adjusted_rate: f32 = learning_rate * 0.2 * @sqrt(longer_side);
        pipe.params = .{
            .count = count,
            .w_off = muon.matrix_start,
            .x_off = iterate_at,
            .decoupled_decay = learning_rate * settings.weight_decay,
            .muon_step = adjusted_rate,
        };
        pipe.run("muon_apply", count);
    }
};

/// The most Muon matrices one `ClippedAdam` range holds: a network's hidden-to-hidden matrices.
pub const max_muon_matrices: usize = 4;

/// ONE CLIPPED ADAM STEP over a contiguous range of parameters - the optimiser step of every network on the kit that
/// learns alone (SuperTrack's critic, a flow actor), on the gradients its backward left in the gradient buffer:
///
///     clip    the range's gradients, as one vector: when its length passes `gradient_clip`, scaled down to that
///             length, its direction kept - one batch with an outlying target cannot throw the weights far. The
///             length is summed in chunks (`grad_square_partials`, one per `chunk_floats`), then the chunks'
///             sums and the factor that brings the length within the limit, 1 when it already is (`clip_factor`).
///             Then, with an `element_clip`, each number bounded on its own: a spike concentrated in a few weights
///             barely lengthens the whole vector, and is caught here instead (SuperMimic's policy: the length to
///             1.0, then each number to 0.1, in its loss's units).
///     Adam    each weight moved by its running mean of gradients over the root of its running mean of squared
///             gradients (`adam_clipped`), both means corrected for having started at zero
///             (`zn.adamCorrectionMultipliers`: after one update the first mean is (1 - beta1) g, and dividing by
///             1 - beta1^t gives g back; the correction fades as t grows).
pub const ClippedAdam = struct {
    /// The step's settings.
    pub const Settings = struct {
        learning_rate: f32 = 3e-4,
        gradient_clip: f32 = 20,
        /// Each gradient's bound after the global factor; 0: none.
        element_clip: f32 = 0,
        beta1: f32 = 0.9,
        beta2: f32 = 0.999,
        epsilon: f32 = 1e-8,
    };

    params_start: u32,
    params_count: u32,
    chunk_floats: u32,
    /// A partial sum of squares per chunk of the range, then the norm and the factor.
    partials_offset: u32,
    norm_offset: u32,
    /// MUON on square matrices inside the range (`Muon`, `addMuon`), in the order they lie: their gradients join the
    /// global length and its clip like every other, and each matrix then takes Muon's step instead of Adam's - every
    /// hidden-to-hidden matrix of a network, as SuperMimic's MuonAdam picks them (every linear layer's but the first's
    /// and the last's). None: Adam over the whole range.
    muon_matrices: [max_muon_matrices]Muon = undefined,
    muon_count: u32 = 0,

    /// The clip's regions for the `params_count` parameters from `params_start`, reserved in `layout`.
    pub fn reserve(layout: *KitLayout, params_start: u32, params_count: u32) ClippedAdam {
        const chunk_floats: u32 = 1024;
        const chunk_count: u32 = (params_count + chunk_floats - 1) / chunk_floats;
        const adam: ClippedAdam = .{
            .params_start = params_start,
            .params_count = params_count,
            .chunk_floats = chunk_floats,
            .partials_offset = layout.reserveActs(chunk_count),
            .norm_offset = layout.reserveActs(2),
        };
        return adam;
    }

    /// `muon` as the range's next Muon matrix: after the last one added, and inside the range.
    pub fn addMuon(adam: *ClippedAdam, muon: Muon) void {
        const has_room: bool = adam.muon_count < max_muon_matrices;
        assertf(has_room, @src(), "a range holds at most {d} Muon matrices", .{max_muon_matrices});
        const matrix_end: u32 = muon.matrix_start + muon.side * muon.side;
        const params_end: u32 = adam.params_start + adam.params_count;
        const inside: bool = muon.matrix_start >= adam.params_start and matrix_end <= params_end;
        assertf(inside, @src(), "a Muon matrix [{d}, {d}) outside its range [{d}, {d})", .{
            muon.matrix_start,
            matrix_end,
            adam.params_start,
            params_end,
        });
        if (adam.muon_count > 0) {
            const previous: Muon = adam.muon_matrices[adam.muon_count - 1];
            const previous_end: u32 = previous.matrix_start + previous.side * previous.side;
            assertf(muon.matrix_start >= previous_end, @src(), "Muon matrices out of order: {d} before {d}", .{
                muon.matrix_start,
                previous_end,
            });
        }
        adam.muon_matrices[adam.muon_count] = muon;
        adam.muon_count += 1;
    }

    /// Adam's step over `stretch_count` parameters from `stretch_start`, by `adam_params` otherwise.
    fn adamStretch(
        comptime M: type,
        pipe: *compute_host.Compute(M),
        adam_params: M.Params,
        stretch_start: u32,
        stretch_count: u32,
    ) void {
        if (stretch_count == 0) {
            return;
        }
        pipe.params = adam_params;
        pipe.params.w_off = stretch_start;
        pipe.params.count = stretch_count;
        pipe.run("adam_clipped", stretch_count);
    }

    /// The step (this type's head), the `update_count`-th from 1.
    pub fn step(
        adam: ClippedAdam,
        comptime M: type,
        pipe: *compute_host.Compute(M),
        settings: Settings,
        update_count: u32,
    ) void {
        const chunk_count: u32 = (adam.params_count + adam.chunk_floats - 1) / adam.chunk_floats;
        pipe.params = .{
            .count = adam.params_count,
            .stride = adam.chunk_floats,
            .w_off = adam.params_start,
            .y_off = adam.partials_offset,
        };
        pipe.run("grad_square_partials", chunk_count);
        pipe.params = .{
            .rows = chunk_count,
            .x_off = adam.partials_offset,
            .z_off = adam.norm_offset,
            .clip = settings.gradient_clip,
        };
        pipe.run("clip_factor", 1);
        const corrections: zn.AdamCorrections(f32) = zn.adamCorrectionMultipliers(
            f32,
            settings.beta1,
            settings.beta2,
            update_count,
        );
        // The factor sits right after the norm.
        const clip_factor_offset: u32 = adam.norm_offset + 1;
        const adam_params: M.Params = .{
            .count = adam.params_count,
            .w_off = adam.params_start,
            .x_off = clip_factor_offset,
            .rate = settings.learning_rate,
            .beta1 = settings.beta1,
            .beta2 = settings.beta2,
            .epsilon = settings.epsilon,
            .correction1 = corrections.first,
            .correction2 = corrections.second,
            .gradient_element_clip = settings.element_clip,
        };
        // Adam on every stretch around the Muon matrices - the whole range when there are none - then Muon on each.
        const muons: []const Muon = adam.muon_matrices[0..adam.muon_count];
        var stretch_start: u32 = adam.params_start;
        for (muons) |muon| {
            const stretch_count: u32 = muon.matrix_start - stretch_start;
            adamStretch(M, pipe, adam_params, stretch_start, stretch_count);
            stretch_start = muon.matrix_start + muon.side * muon.side;
        }
        const params_end: u32 = adam.params_start + adam.params_count;
        adamStretch(M, pipe, adam_params, stretch_start, params_end - stretch_start);
        for (muons) |muon| {
            muon.step(M, pipe, settings.learning_rate, clip_factor_offset);
        }
    }
};

// ============================================================================================================
// AN ORDINARY MLP, TRAINED
// ============================================================================================================

/// An ordinary multilayer perceptron on the kit, with its own pipe and batch (this file's head): one `KitNetwork` of
/// plain dense layers and one application of it, the batch's inputs and targets beside it, and a training step of
/// mean-squared error and Adam or SGD (`MlpOptimizer`) - one at a time, or many in one submission (`trainSteps`).
/// Generic over the kit's kernel module, as `KitNetwork` is.
pub fn KitMlp(comptime M: type) type {
    return struct {
        const Self = @This();
        const Network = KitNetwork(M);
        const Pipe = Network.Pipe;

        gpa: Allocator,
        arena: ArenaAllocator,
        pipe: *compute_host.Compute(M),
        spec: Spec,
        layout: KitLayout,
        network: Network,
        application: Network.Application,
        /// acts: the batch's inputs, [rows, inputs], and its targets, [rows, outputs].
        inputs_offset: u32,
        targets_offset: u32,
        /// dacts: the gradient at the outputs, [rows, outputs] - where the backward starts.
        outputs_gradient_offset: u32,
        /// The forward-only application over `spec.field_rows` rows - null when there are none - and, in acts, its
        /// inputs, [field_rows, inputs], and the caller's table, `spec.table_floats` long.
        field_application: ?Network.Application,
        field_inputs_offset: u32,
        table_offset: u32,
        /// dacts: the caller's own, `spec.caller_dacts_floats` long - after the outputs' gradient.
        caller_dacts_offset: u32,
        /// Total parameters: every layer's W then b, end to end from params offset 0.
        param_count: u32,
        /// A host-side mirror of the weights, as of the last `syncParameters`.
        cpu_params: []f32,
        adam_step: u32 = 0,
        /// The clipped form's regions (`MlpOptimizer.clipped`); null for the other two forms.
        clipped_adam: ?ClippedAdam = null,

        /// WHERE A NETWORK OF A SPEC LIVES in the kit's buffers: the parameters from offset 0; in acts the batch's
        /// inputs first, then the application's regions, then the targets; in dacts the application's gradients, then
        /// the outputs' gradient. After all of them, the field's inputs and its forward-only application, then the
        /// caller's table and the caller's dacts - so a spec without them is placed exactly as before, every existing
        /// caller's offsets unmoved. One placement, for `init` and for `fits`.
        const Placement = struct {
            network: Network,
            application: Network.Application,
            inputs_offset: u32,
            targets_offset: u32,
            outputs_gradient_offset: u32,
            field_application: ?Network.Application,
            field_inputs_offset: u32,
            table_offset: u32,
            caller_dacts_offset: u32,
            clipped_adam: ?ClippedAdam,
        };

        /// THE CLIPPED FORM's REGIONS (`ClippedMlp`), after every other: the clip's over every parameter of `network`
        /// - the layout's, from offset 0 - and with `muon_hidden` a Muon matrix for each square hidden-to-hidden layer,
        /// those of one side sharing the first's working matrices (`Muon.reserveSharing`: they step one after another).
        fn placeClipped(
            layout: *KitLayout,
            network: Network,
            clipped: ClippedMlp,
        ) ClippedAdam {
            var adam: ClippedAdam = .reserve(layout, 0, layout.params_floats);
            if (!clipped.muon_hidden) {
                return adam;
            }
            var first_muon: ?Muon = null;
            const layers: []const KitLayer = network.layers;
            for (layers, 0..) |layer, layer_index| {
                const is_hidden_to_hidden: bool = layer_index > 0 and layer_index + 1 < layers.len;
                const is_square: bool = layer.input_width == layer.output_width;
                if (!is_hidden_to_hidden or !is_square) {
                    continue;
                }
                const shares_first: bool = first_muon != null and first_muon.?.side == layer.input_width;
                const muon: Muon = if (shares_first)
                    first_muon.?.reserveSharing(layer.weights_offset)
                else
                    .reserve(layout, layer.weights_offset, layer.input_width, .{});
                if (first_muon == null) {
                    first_muon = muon;
                }
                adam.addMuon(muon);
            }
            return adam;
        }

        fn place(owned: Allocator, layout: *KitLayout, spec: Spec) !Placement {
            const network: Network = try .initDense(
                owned,
                layout,
                spec.inputs,
                spec.hidden,
                spec.outputs,
                spec.act,
            );
            const inputs_offset: u32 = layout.reserveActs(spec.rows * spec.inputs);
            const application: Network.Application = try network.application(owned, layout, spec.rows);
            const targets_offset: u32 = layout.reserveActs(spec.rows * spec.outputs);
            const outputs_gradient_offset: u32 = layout.reserveDacts(spec.rows * spec.outputs);
            const field_inputs_offset: u32 = layout.reserveActs(spec.field_rows * spec.inputs);
            const has_field: bool = spec.field_rows > 0;
            const field_application: ?Network.Application = if (has_field)
                try network.forwardOnlyApplication(owned, layout, spec.field_rows)
            else
                null;
            const table_offset: u32 = layout.reserveActs(spec.table_floats);
            const caller_dacts_offset: u32 = layout.reserveDacts(spec.caller_dacts_floats);
            const clipped_adam: ?ClippedAdam = switch (spec.optimizer) {
                .clipped => |clipped| placeClipped(layout, network, clipped),
                .adam, .sgd => null,
            };
            const placement: Placement = .{
                .network = network,
                .application = application,
                .inputs_offset = inputs_offset,
                .targets_offset = targets_offset,
                .outputs_gradient_offset = outputs_gradient_offset,
                .field_application = field_application,
                .field_inputs_offset = field_inputs_offset,
                .table_offset = table_offset,
                .caller_dacts_offset = caller_dacts_offset,
                .clipped_adam = clipped_adam,
            };
            return placement;
        }

        /// WHETHER A NETWORK OF `spec` FITS the kit's buffers - what `init` asserts, asked first, and answered with the
        /// buffer that is too small (`KitLayout.checkFitsKit`): a page offering a network's shape on a slider refuses
        /// the shapes that do not fit, and a job refuses them by name instead of trapping. Memory: a scratch arena.
        pub fn fits(gpa: Allocator, spec: Spec) !void {
            var scratch: ArenaAllocator = .init(gpa);
            defer scratch.deinit();
            var layout: KitLayout = .{};
            _ = try place(scratch.allocator(), &layout, spec);
            try layout.checkFitsKit(M);
        }

        pub fn init(gpa: Allocator, pipe: *compute_host.Compute(M), spec: Spec) !*Self {
            assertf(spec.inputs > 0 and spec.outputs > 0 and spec.rows > 0, @src(), "empty network", .{});
            const self: *Self = try gpa.create(Self);
            errdefer gpa.destroy(self);
            self.* = .{
                .gpa = gpa,
                .arena = ArenaAllocator.init(gpa),
                .pipe = pipe,
                .spec = spec,
                .layout = .{},
                .network = undefined,
                .application = undefined,
                .inputs_offset = 0,
                .targets_offset = 0,
                .outputs_gradient_offset = 0,
                .field_application = null,
                .field_inputs_offset = 0,
                .table_offset = 0,
                .caller_dacts_offset = 0,
                .param_count = 0,
                .cpu_params = undefined,
            };
            errdefer self.arena.deinit();
            const owned: Allocator = self.arena.allocator();
            // The hidden sizes are copied: a `Spec` is kept for the network's life, and a caller that built its layer
            // sizes in a scratch buffer would otherwise leave a dangling slice behind.
            self.spec.hidden = try owned.dupe(u32, spec.hidden);
            const layout: *KitLayout = &self.layout;
            const placement: Placement = try place(owned, layout, self.spec);
            self.network = placement.network;
            self.inputs_offset = placement.inputs_offset;
            self.application = placement.application;
            self.targets_offset = placement.targets_offset;
            self.outputs_gradient_offset = placement.outputs_gradient_offset;
            self.field_application = placement.field_application;
            self.field_inputs_offset = placement.field_inputs_offset;
            self.table_offset = placement.table_offset;
            self.caller_dacts_offset = placement.caller_dacts_offset;
            self.clipped_adam = placement.clipped_adam;
            self.param_count = layout.params_floats;
            // Every region has to fit the kit's buffers, and the parameters are what surprises you: a
            // 361 -> 512 -> 512 -> 108 network is half a million weights, twice what the kit holds. Better a message
            // naming the numbers than a kernel writing past the end of a buffer.
            layout.requireFitsKit(M);
            self.cpu_params = try owned.alloc(f32, self.param_count);
            // He initialisation for relu, Xavier for tanh: the scale that keeps a signal's variance from shrinking or
            // exploding as it passes through the layers. Biases start at zero.
            var rng: Random.DefaultPrng = .init(spec.seed);
            const random: Random = rng.random();
            for (self.network.layers, 0..) |layer, layer_index| {
                const is_last: bool = layer_index + 1 == self.network.layers.len;
                const fan_in: f32 = _f32(layer.input_width);
                const gain: f32 = if (spec.act == .relu) 2.0 else 1.0;
                const deviation: f32 = @sqrt(gain / fan_in);
                const weight_count: u32 = layer.input_width * layer.output_width;
                for (0..weight_count) |weight_index| {
                    const value: f32 = if (is_last and spec.output_scale != 1.0)
                        spec.output_scale * (2.0 * random.float(f32) - 1.0)
                    else
                        deviation * random.floatNorm(f32);
                    self.cpu_params[layer.weights_offset + weight_index] = value;
                }
                @memset(self.cpu_params[layer.weights_offset + weight_count ..][0..layer.output_width], 0.0);
            }
            self.pipe.element_count = @max(self.param_count, 1);
            self.uploadParameters();
            const zeros: []f32 = try gpa.alloc(f32, self.param_count);
            defer gpa.free(zeros);
            @memset(zeros, 0.0);
            pipe.upload(.adam_m, zeros);
            pipe.upload(.adam_v, zeros);
            // From here on, one number comes back per step - the loss. Anything wider is asked for explicitly,
            // because the readback copies its prefix out of EVERY buffer.
            pipe.element_count = 1;
            return self;
        }

        pub fn deinit(self: *Self) void {
            const gpa: Allocator = self.gpa;
            self.arena.deinit();
            gpa.destroy(self);
        }

        /// The weights as of the last successful `syncParameters`: every layer's W then its bias, end to end.
        pub fn parameters(self: *Self) []const f32 {
            return self.cpu_params;
        }

        /// Ask for the weights to come back with the next submitted work. They are not free - on a device this widens
        /// the readback of every buffer - so nothing asks by default.
        pub fn requestParameters(self: *Self) void {
            self.pipe.element_count = @max(self.pipe.element_count, self.param_count);
        }

        /// Copy the weights out of the latest readback into the host mirror; false if none has arrived yet, or if it
        /// was too short because nobody asked (`requestParameters`).
        pub fn syncParameters(self: *Self) bool {
            const params: []const f32 = self.pipe.readLatest(.params) orelse return false;
            if (params.len < self.param_count) {
                return false;
            }
            @memcpy(self.cpu_params, params[0..self.param_count]);
            return true;
        }

        pub fn setParameters(self: *Self, values: []const f32) void {
            assertf(values.len == self.param_count, @src(), "{d} parameters, wanted {d}", .{
                values.len,
                self.param_count,
            });
            @memcpy(self.cpu_params, values);
            self.uploadParameters();
        }

        fn uploadParameters(self: *Self) void {
            self.pipe.upload(.params, self.cpu_params);
        }

        /// The forward pass, from `inputs` into `out` - any number of rows up to the network's batch size: a rollout
        /// asks one state at a time, and padding it out to a full batch would be a hundred times the work for the same
        /// answer. The buffers are already the full size, so a short batch leaves the rest untouched.
        pub fn forward(self: *Self, inputs: []const f32, out: []f32) !void {
            const rows: u32 = @intCast(inputs.len / self.spec.inputs);
            const shapes_fit: bool = rows > 0 and rows <= self.spec.rows and inputs.len == rows * self.spec.inputs and
                out.len == rows * self.spec.outputs;
            const shape_message: []const u8 =
                "forward got {d} inputs and {d} outputs, which is not {d} rows of {d} and {d}";
            assertf(shapes_fit, @src(), shape_message, .{
                inputs.len,
                out.len,
                rows,
                self.spec.inputs,
                self.spec.outputs,
            });
            // What comes back: the kit copies the first `element_count` elements of each buffer, and it has to be set
            // before the work is submitted, not before the read. Widened just for this pass, then put back: a caller
            // training in a loop should not silently start paying for a forward pass it did once.
            const outputs_offset: u32 = self.application.outputsOffset();
            const outputs_end: u32 = outputs_offset + rows * self.spec.outputs;
            const previous_element_count: u32 = self.pipe.element_count;
            defer self.pipe.element_count = previous_element_count;
            self.pipe.element_count = outputs_end;
            self.pipe.uploadAt(.acts, self.inputs_offset, inputs);
            self.pipe.beginRecording();
            self.application.forwardRows(self.pipe, rows, self.inputs_offset, 0);
            self.pipe.submitRecording();
            const acts: []const f32 = self.pipe.readLatest(.acts) orelse return error.NoReadback;
            if (acts.len < outputs_end) {
                return error.NoReadback;
            }
            @memcpy(out, acts[outputs_offset..][0..out.len]);
        }

        /// THE BATCH, uploaded once: `rows` rows of inputs and of targets, which every step reads until the next call.
        /// Called before a recording begins - an upload made inside one lands before ALL of it (`compute_host`'s
        /// recording) - and again only when the batch changes.
        pub fn setBatch(self: *Self, inputs: []const f32, targets: []const f32) void {
            const rows: u32 = self.spec.rows;
            const shapes_fit: bool = inputs.len == rows * self.spec.inputs and targets.len == rows * self.spec.outputs;
            assertf(shapes_fit, @src(), "a batch is {d} inputs and {d} targets, got {d} and {d}", .{
                rows * self.spec.inputs,
                rows * self.spec.outputs,
                inputs.len,
                targets.len,
            });
            self.pipe.uploadAt(.acts, self.inputs_offset, inputs);
            self.pipe.uploadAt(.acts, self.targets_offset, targets);
        }

        /// `count` TRAINING STEPS on the batch `setBatch` placed, recorded as ONE submission - each the forward, the
        /// loss and its gradient, the backward and the optimiser's step - with nothing read back: many steps for the
        /// price of one submission. The loss before the last step is left at loss[0].
        pub fn trainSteps(self: *Self, count: u32) void {
            self.pipe.beginRecording();
            for (0..count) |_| {
                self.recordStep();
            }
            self.pipe.submitRecording();
        }

        /// ONE TRAINING STEP, into the open recording, on whatever the batch's regions hold (`inputs_offset`,
        /// `targets_offset`): `trainSteps` records them back to back on one batch, and a caller that lays its own rows
        /// on the device records each step's rows just before it - zimrnum_flow's kernel draws fresh pairs every step.
        pub fn recordStep(self: *Self) void {
            const rows: u32 = self.spec.rows;
            self.adam_step += 1;
            const outputs_offset: u32 = self.application.outputsOffset();
            self.application.forward(self.pipe, self.inputs_offset, 0);
            // The loss, and the gradient it starts.
            self.pipe.params = .{
                .rows = rows,
                .out_dim = self.spec.outputs,
                .y_off = outputs_offset,
                .t_off = self.targets_offset,
            };
            self.pipe.run("mse_value", 1);
            self.pipe.params = .{
                .rows = rows,
                .out_dim = self.spec.outputs,
                .y_off = outputs_offset,
                .t_off = self.targets_offset,
                .dy_off = self.outputs_gradient_offset,
            };
            const output_value_count: u32 = rows * self.spec.outputs;
            self.pipe.run("mse_bwd", output_value_count);
            self.application.backward(self.pipe, rows, self.inputs_offset, 0, self.outputs_gradient_offset, .overwrite);
            self.recordOptimizerStep();
        }

        /// The optimiser's step over every parameter at once: they are one contiguous block from offset 0. Public for
        /// a caller that records its own step's pieces - zimrnum_flow's mean flow (its plan's 4.9): its own loss
        /// gradient, then the application's backward, then this.
        pub fn recordOptimizerStep(self: *Self) void {
            switch (self.spec.optimizer) {
                .adam => {
                    // Adam's bias corrections as zimrnum's Adam forms them (`zn.adamCorrectionMultipliers`): the host
                    // works out 1 / (1 - beta^t), since a kernel has no `pow`.
                    const corrections: zn.AdamCorrections(f32) = zn.adamCorrectionMultipliers(
                        f32,
                        self.spec.beta1,
                        self.spec.beta2,
                        self.adam_step,
                    );
                    self.pipe.params = .{
                        .count = self.param_count,
                        .w_off = 0,
                        .rate = self.spec.rate,
                        .beta1 = self.spec.beta1,
                        .beta2 = self.spec.beta2,
                        .epsilon = self.spec.epsilon,
                        .correction1 = corrections.first,
                        .correction2 = corrections.second,
                    };
                    self.pipe.run("adam", self.param_count);
                },
                .sgd => |sgd_settings| {
                    // The velocity lives in Adam's first moment and the momentum rides in `beta1` (`zn_mlp.sgd`).
                    self.pipe.params = .{
                        .count = self.param_count,
                        .w_off = 0,
                        .rate = self.spec.rate,
                        .beta1 = sgd_settings.momentum,
                    };
                    self.pipe.run("sgd", self.param_count);
                },
                .clipped => |clipped| {
                    // A bound of 0 is none: the largest float, so the clip's factor is exactly 1.
                    const largest: f32 = floatMax(f32);
                    const settings: ClippedAdam.Settings = .{
                        .learning_rate = self.spec.rate,
                        .gradient_clip = if (clipped.gradient_clip > 0) clipped.gradient_clip else largest,
                        .element_clip = clipped.element_clip,
                        .beta1 = self.spec.beta1,
                        .beta2 = self.spec.beta2,
                        .epsilon = self.spec.epsilon,
                    };
                    self.clipped_adam.?.step(M, self.pipe, settings, self.adam_step);
                },
            }
        }

        /// One step on `inputs` and `targets`: `setBatch`, then `trainSteps(1)`. Returns the loss BEFORE the step,
        /// which is what a training curve wants.
        pub fn trainStep(self: *Self, inputs: []const f32, targets: []const f32) !f32 {
            self.setBatch(inputs, targets);
            // Only the loss comes back - ONE number. The readback copies the first `element_count` elements of every
            // buffer, so asking for the weights here would copy a prefix of all seven of them on every step, to learn
            // a single float. Ask for the weights with `requestParameters` when you actually want them.
            self.pipe.element_count = @max(self.pipe.element_count, 1);
            self.trainSteps(1);
            const loss: []const f32 = self.pipe.readLatest(.loss) orelse return error.NoReadback;
            if (loss.len < 1) {
                return error.NoReadback;
            }
            // If someone asked for the weights, they are in this readback too.
            _ = self.syncParameters();
            return loss[0];
        }

        /// ASK FOR THE CURVE: the last forward's outputs, `rows` x `outputs`, as every step submitted so far left
        /// them - a range of the activations (`compute_host`'s `requestRange`), collected a frame later on a device and
        /// at once on the twin. A step's forward comes first, so they are the outputs of the weights BEFORE its update.
        pub fn requestOutputs(self: *Self, gpa: Allocator) Allocator.Error!Pipe.RangeRequest(.acts) {
            const outputs_offset: u32 = self.application.outputsOffset();
            const output_count: u32 = self.spec.rows * self.spec.outputs;
            return self.pipe.requestRange(gpa, .acts, outputs_offset, output_count);
        }

        /// The field's forward-only application - which a spec with no field rows does not have.
        fn fieldApplication(self: *const Self) Network.Application {
            const has_field: bool = self.field_application != null;
            assertf(has_field, @src(), "this network has no field rows: its spec's field_rows is 0", .{});
            return self.field_application.?;
        }

        /// THE FIELD's INPUTS, uploaded: `spec.field_rows` rows of inputs, packed, which `recordFieldForward` reads
        /// until the next call. Before a recording begins, as `setBatch`.
        pub fn setFieldInputs(self: *Self, inputs: []const f32) void {
            _ = self.fieldApplication();
            const input_count: u32 = self.spec.field_rows * self.spec.inputs;
            const shapes_fit: bool = inputs.len == input_count;
            assertf(shapes_fit, @src(), "the field is {d} inputs, got {d}", .{ input_count, inputs.len });
            self.pipe.uploadAt(.acts, self.field_inputs_offset, inputs);
        }

        /// THE FIELD's FORWARD, into the open recording: the network on the field's inputs, on the weights as the
        /// steps recorded before it leave them; the outputs wait for `requestFieldOutputs`. The batch is not touched,
        /// so training goes on around it.
        pub fn recordFieldForward(self: *Self) void {
            const field_application: Network.Application = self.fieldApplication();
            field_application.forward(self.pipe, self.field_inputs_offset, 0);
        }

        /// ASK FOR THE FIELD's OUTPUTS, [field_rows, outputs], as the last `recordFieldForward` left them: a range of
        /// the activations, collected at once on the twin and a frame later on a device. Not inside a recording.
        pub fn requestFieldOutputs(self: *Self, gpa: Allocator) Allocator.Error!Pipe.RangeRequest(.acts) {
            const field_application: Network.Application = self.fieldApplication();
            const output_count: u32 = self.spec.field_rows * self.spec.outputs;
            return self.pipe.requestRange(gpa, .acts, field_application.outputsOffset(), output_count);
        }

        /// THE TRAINING's STATE ON ITS WAY BACK (`requestState`): a range request for each buffer, and the step count,
        /// which the host holds already. Each buffer lands in the caller's state as it arrives.
        pub const StateRequest = struct {
            weights: Pipe.RangeRequest(.params),
            first_moments: Pipe.RangeRequest(.adam_m),
            second_moments: Pipe.RangeRequest(.adam_v),
            step_count: u32,
            has_weights: bool = false,
            has_first_moments: bool = false,
            has_second_moments: bool = false,

            /// The state into `out` once every buffer has landed - true - or false at once, the rest on its way.
            pub fn collect(request: *StateRequest, out: *TrainingState) bool {
                if (!request.has_weights) {
                    request.has_weights = request.weights.collect(out.weights);
                }
                if (!request.has_first_moments) {
                    request.has_first_moments = request.first_moments.collect(out.first_moments);
                }
                if (!request.has_second_moments) {
                    request.has_second_moments = request.second_moments.collect(out.second_moments);
                }
                const has_every_buffer: bool = request.has_weights and request.has_first_moments and
                    request.has_second_moments;
                if (has_every_buffer) {
                    out.step_count = request.step_count;
                }
                return has_every_buffer;
            }

            /// The request given up: every buffer not landed yet, released.
            pub fn discard(request: *StateRequest) void {
                if (!request.has_weights) {
                    request.weights.discard();
                }
                if (!request.has_first_moments) {
                    request.first_moments.discard();
                }
                if (!request.has_second_moments) {
                    request.second_moments.discard();
                }
            }
        };

        /// ASK FOR THE TRAINING's STATE (`TrainingState`) as every step submitted so far left it. Not inside a
        /// recording. It lands at once on the twin, a frame later on a device (`StateRequest.collect`).
        pub fn requestState(self: *Self, gpa: Allocator) Allocator.Error!StateRequest {
            var weights: Pipe.RangeRequest(.params) = try self.pipe.requestRange(gpa, .params, 0, self.param_count);
            errdefer weights.discard();
            var first_moments: Pipe.RangeRequest(.adam_m) = try self.pipe.requestRange(
                gpa,
                .adam_m,
                0,
                self.param_count,
            );
            errdefer first_moments.discard();
            const second_moments: Pipe.RangeRequest(.adam_v) = try self.pipe.requestRange(
                gpa,
                .adam_v,
                0,
                self.param_count,
            );
            const request: StateRequest = .{
                .weights = weights,
                .first_moments = first_moments,
                .second_moments = second_moments,
                .step_count = self.adam_step,
            };
            return request;
        }

        /// PUT A TRAINING's STATE IN PLACE - the weights, both moment buffers and the step count, from this network or
        /// another of the same shape, on any machine (`requestState`) - so that the next step goes on from it.
        pub fn putState(self: *Self, state: TrainingState) void {
            const lengths_fit: bool = state.weights.len == self.param_count and
                state.first_moments.len == self.param_count and state.second_moments.len == self.param_count;
            assertf(lengths_fit, @src(), "a state of {d}, {d} and {d} numbers for {d} parameters", .{
                state.weights.len,
                state.first_moments.len,
                state.second_moments.len,
                self.param_count,
            });
            self.setParameters(state.weights);
            self.pipe.upload(.adam_m, state.first_moments);
            self.pipe.upload(.adam_v, state.second_moments);
            self.adam_step = state.step_count;
        }
    };
}

// ============================================================================================================
// ADAMW WITH AMSGRAD, AND THE SKIP NETWORK
// ============================================================================================================

/// ADAMW WITH AMSGRAD ON THE KIT - PyTorch's `torch.optim.AdamW(parameters, lr, amsgrad=True)` at its other defaults,
/// the Control Operators reference's optimiser for both its networks (train.py:720-723 and 906-909). One kernel over a
/// range of parameters (`adamw_amsgrad`, whose comment has the step), the gradients unclipped as the reference leaves
/// them:
///
///     the decay     each weight first shrunk by rate x weight_decay, 0.01 the default - DECOUPLED from the gradient,
///                   so Adam's normalisation never rescales it (Loshchilov and Hutter's AdamW); every parameter takes
///                   it, biases and norm gains too, as the reference passes them all in one group
///     the moments   Adam's two running means, in adam_m and adam_v as every kit optimiser keeps them
///     AMSGrad       the step divided by the LARGEST second moment so far (Reddi, Kale and Kumar), kept in acts: one
///                   float a parameter, zero before the first step as PyTorch's `max_exp_avg_sq` starts
///
/// The rate is the caller's at each update: the reference's schedule is linear from the full rate toward zero.
pub const KitAdamW = struct {
    /// The step's settings: PyTorch's AdamW defaults but the rate, which the caller schedules.
    pub const Settings = struct {
        learning_rate: f32 = 1e-3,
        weight_decay: f32 = 0.01,
        beta1: f32 = 0.9,
        beta2: f32 = 0.999,
        epsilon: f32 = 1e-8,
    };

    params_start: u32,
    params_count: u32,
    /// In acts: AMSGrad's largest second moment of each parameter, `params_count` floats - zeroed by whoever uploads
    /// the start (`zeroLargestMoments` gives the floats to write).
    largest_second_moments_at: u32,

    /// The optimiser of the `params_count` parameters from `params_start`, its AMSGrad region reserved in `layout`.
    pub fn reserve(layout: *KitLayout, params_start: u32, params_count: u32) KitAdamW {
        const adam: KitAdamW = .{
            .params_start = params_start,
            .params_count = params_count,
            .largest_second_moments_at = layout.reserveActs(params_count),
        };
        return adam;
    }

    /// The largest second moments zeroed, in the host's copy of acts (`host_acts`, the layout's size): the start
    /// PyTorch's AMSGrad takes. The moments in adam_m and adam_v are zeroed with their buffers.
    pub fn zeroLargestMoments(adam: KitAdamW, host_acts: []f32) void {
        @memset(host_acts[adam.largest_second_moments_at..][0..adam.params_count], 0);
    }

    /// The step (this type's head), the `update_count`-th from 1, at `settings` - its rate the schedule's at this
    /// update.
    pub fn step(
        adam: KitAdamW,
        comptime M: type,
        pipe: *compute_host.Compute(M),
        settings: Settings,
        update_count: u32,
    ) void {
        const corrections: zn.AdamCorrections(f32) = zn.adamCorrectionMultipliers(
            f32,
            settings.beta1,
            settings.beta2,
            update_count,
        );
        const decay_factor: f32 = settings.learning_rate * settings.weight_decay;
        pipe.params = .{
            .count = adam.params_count,
            .w_off = adam.params_start,
            .z_off = adam.largest_second_moments_at,
            .rate = settings.learning_rate,
            .decoupled_decay = decay_factor,
            .beta1 = settings.beta1,
            .beta2 = settings.beta2,
            .epsilon = settings.epsilon,
            .correction1 = corrections.first,
            .correction2 = corrections.second,
        };
        pipe.run("adamw_amsgrad", adam.params_count);
    }
};

/// THE SKIP NETWORK ON THE KIT - the Control Operators flow network, `SkipCatMLP` (networks.py:56-89), each of whose
/// hidden layers reads the network's input again beside the hidden row before it:
///
///     h_1 = GELU(W_1 x + b_1)
///     h_k = GELU(W_k [LN_k(h_(k-1)) | x] + b_k)        k = 2 .. depth
///     out = W_out [h_depth | x] + b_out
///
/// GELU the exact form (`zm.geluExact`, PyTorch's `nn.GELU()`); LN_k a layer norm with its own gains and biases, its
/// epsilon PyTorch's 1e-5; [a | b] two rows side by side. With the input beside every layer, a deep network's last
/// layers see it as directly as its first: nothing has to carry it through ten layers, and no layer can lose it. The
/// paper's Table 1 measured the alternative - without these skips the flow's rollouts are "much more noisy and
/// unstable".
///
/// ON THE KIT, from its kernels: a layer's joined row [LN(h) | x] is built in a region of its own - the norm's output
/// copied in, then the input (`copyColumns`) - which the layer's product reads (`dense_fwd_tiled`) and its weights'
/// gradient reads again (`dense_bwd_w_tiled`). The GELU outputs and the norms' outputs are scratch, rewritten layer
/// after layer: the backward reads neither (GELU's from its input, a norm's from its normalised rows and inverse
/// spreads). Backward, only the hidden part of each joined row's gradient is computed: the network's input takes none,
/// as nothing before it learns - `dense_bwd_x_tiled` over the first `hidden_width` rows of the layer's weights, which
/// multiply the hidden part (a layer's weights are input-major: row i, input i).
///
/// ALONG A DIRECTION (`tangent`): how the outputs move when the input moves along a given direction - the network's
/// derivative along it, computed forward, layer by layer, from the values the forward kept, into regions of its own
/// (`reserveTangent`), each layer's kernel the derivative of the forward's (the blocked forward along a direction,
/// `gelu_tangent`, `norm_tangent`). On the host, in f64, `tangentHost`.
///
/// THE PARAMETERS, from `params_start`, layer after layer: the first layer's weights (`input_width` x `hidden_width`)
/// and bias; each later hidden layer's norm - its gains, then its biases, `hidden_width` each - then its weights
/// ((`hidden_width` + `input_width`) x `hidden_width`) and bias; the output layer's weights ((`hidden_width` +
/// `input_width`) x `output_width`) and bias. Their gradients are laid out alike in grads. Initialised as PyTorch
/// initialises them (`writeInitialParams`).
pub const KitSkipNetwork = struct {
    /// The network's shape: the reference's `SkipCatMLP(inp, out, hidden, depth)`, with its norms' epsilon.
    pub const Shape = struct {
        input_width: u32,
        hidden_width: u32,
        /// The hidden layers, the first included - the reference's `depth` (10 for its flow).
        depth: u32,
        output_width: u32,
        norm_epsilon: f32 = 1.0e-5,
    };

    shape: Shape,
    /// The most rows a pass takes: every region below holds this many.
    max_rows: u32,
    params_start: u32,
    parameter_count: u32,
    /// In acts: `depth` joined rows' regions, `max_rows` x (`hidden_width` + `input_width`) each - region k - 1 the
    /// input of hidden layer k + 1, the last the output layer's.
    joined_at: u32,
    /// In acts: each hidden layer's linear outputs, before its GELU - `depth` regions of `max_rows` x `hidden_width`.
    linear_at: u32,
    /// In acts: each later hidden layer's norm - its normalised rows (`depth - 1` regions of `max_rows` x
    /// `hidden_width`) and inverse spreads (`depth - 1` of `max_rows`).
    normalised_at: u32,
    inverse_spreads_at: u32,
    /// In acts, scratch: a hidden layer's GELU outputs, a norm's scaled values - one region each, `max_rows` x
    /// `hidden_width`, rewritten layer after layer.
    hidden_scratch_at: u32,
    scaled_scratch_at: u32,
    /// In acts: the network's outputs, `max_rows` x `output_width`.
    outputs_at: u32,
    /// In dacts: the gradient at the outputs - written by the caller's loss, read by `backward`.
    outputs_gradient_at: u32,
    /// In dacts, scratch of the backward: the gradients at a hidden row, at a layer's linear outputs, at a norm's
    /// scaled values - `max_rows` x `hidden_width` each.
    hidden_gradient_at: u32,
    linear_gradient_at: u32,
    scaled_gradient_at: u32,

    /// The parameters of a network of `shape`: its first layer's, every later layer's, its output layer's.
    pub fn parameterCountOf(shape: Shape) u32 {
        const later_layers: u32 = shape.depth - 1;
        return firstLayerSize(shape) + later_layers * laterLayerSize(shape) + outputLayerSize(shape);
    }

    /// THE SAME NETWORK OVER A WIDER INPUT: `old_params` - a network of `old_shape`'s parameters, laid out as `reserve`
    /// lays them, from its first - written into `out_params` for the network of the same shape whose input has
    /// `inserted_count` more columns, inserted before old input column `inserted_at`, their weights zero. Every layer
    /// reads the input - the first alone, each later one and the output beside the hidden row, [LN(h) | x] - so every
    /// layer's weights gain the inserted rows; the norms' gains and biases and the biases are copied as they are.
    ///
    ///     a layer's weights, input-major:   rows of the hidden row's columns (later layers and the output), then
    ///                                       the input's: x[0 .. at), the inserted (zero), x[at ..)
    ///
    /// With the inserted inputs' weights at zero, the network computes exactly what the old one computed, whatever the
    /// inserted inputs hold: each of their products adds zero to a sum. What fine-tuning then teaches it to read starts
    /// from the old network itself.
    pub fn widenInputs(
        old_shape: Shape,
        inserted_at: u32,
        inserted_count: u32,
        old_params: []const f32,
        out_params: []f32,
    ) void {
        var new_shape: Shape = old_shape;
        new_shape.input_width += inserted_count;
        assertf(inserted_at <= old_shape.input_width, @src(), "inserted before column {d} of {d}", .{
            inserted_at,
            old_shape.input_width,
        });
        assertf(old_params.len == parameterCountOf(old_shape), @src(), "{d} parameters for a network of {d}", .{
            old_params.len,
            parameterCountOf(old_shape),
        });
        assertf(out_params.len == parameterCountOf(new_shape), @src(), "{d} parameters for a network of {d}", .{
            out_params.len,
            parameterCountOf(new_shape),
        });
        const hidden: u32 = old_shape.hidden_width;
        const widening: InputWidening = .{
            .input_width = old_shape.input_width,
            .inserted_at = inserted_at,
            .inserted_count = inserted_count,
        };
        var cursor: WideningCursor = .{ .old = old_params, .new = out_params };
        // The first layer: its weights over the input alone, then its biases.
        cursor.widenRows(widening, 0, hidden);
        cursor.copy(hidden);
        // Each later layer: its norm's gains and biases, its weights over [LN(h) | x], its biases.
        var layer: u32 = 1;
        while (layer < old_shape.depth) : (layer += 1) {
            cursor.copy(2 * hidden);
            cursor.widenRows(widening, hidden, hidden);
            cursor.copy(hidden);
        }
        // The output layer: its weights over [h | x], then its biases.
        const output_width: u32 = old_shape.output_width;
        cursor.widenRows(widening, hidden, output_width);
        cursor.copy(output_width);
        assertf(cursor.old_at == old_params.len and cursor.new_at == out_params.len, @src(), "read {d} of {d}, " ++
            "wrote {d} of {d}", .{ cursor.old_at, old_params.len, cursor.new_at, out_params.len });
    }

    /// Where `widenInputs` inserts: the old input's width, and the columns inserted before old column `inserted_at`.
    const InputWidening = struct {
        input_width: u32,
        inserted_at: u32,
        inserted_count: u32,
    };

    /// `widenInputs`' place in the old parameters and in the new, each moved on by what is copied or written.
    const WideningCursor = struct {
        old: []const f32,
        new: []f32,
        old_at: usize = 0,
        new_at: usize = 0,

        /// `count` numbers copied as they are.
        fn copy(cursor: *WideningCursor, count: usize) void {
            @memcpy(cursor.new[cursor.new_at..][0..count], cursor.old[cursor.old_at..][0..count]);
            cursor.old_at += count;
            cursor.new_at += count;
        }

        /// One layer's weights, input-major, `row_width` a row: `hidden_rows` rows of the hidden row's columns copied,
        /// then the input's rows - those before the insertion copied, the inserted written zero, the rest copied.
        fn widenRows(
            cursor: *WideningCursor,
            widening: InputWidening,
            hidden_rows: u32,
            row_width: u32,
        ) void {
            cursor.copy(@as(usize, hidden_rows) * row_width);
            cursor.copy(@as(usize, widening.inserted_at) * row_width);
            const inserted_floats: usize = @as(usize, widening.inserted_count) * row_width;
            @memset(cursor.new[cursor.new_at..][0..inserted_floats], 0);
            cursor.new_at += inserted_floats;
            const rows_after: u32 = widening.input_width - widening.inserted_at;
            cursor.copy(@as(usize, rows_after) * row_width);
        }
    };

    /// The network of `shape` for passes of up to `max_rows` rows, its parameters and regions reserved in `layout`.
    pub fn reserve(layout: *KitLayout, shape: Shape, max_rows: u32) KitSkipNetwork {
        assertf(shape.depth >= 1, @src(), "a skip network has a hidden layer at least, not {d}", .{shape.depth});
        const hidden: u32 = shape.hidden_width;
        const joined_width: u32 = hidden + shape.input_width;
        const later_layers: u32 = shape.depth - 1;
        const parameter_count: u32 = parameterCountOf(shape);
        const network: KitSkipNetwork = .{
            .shape = shape,
            .max_rows = max_rows,
            .params_start = layout.reserveParams(parameter_count),
            .parameter_count = parameter_count,
            .joined_at = layout.reserveActs(shape.depth * max_rows * joined_width),
            .linear_at = layout.reserveActs(shape.depth * max_rows * hidden),
            .normalised_at = layout.reserveActs(later_layers * max_rows * hidden),
            .inverse_spreads_at = layout.reserveActs(later_layers * max_rows),
            .hidden_scratch_at = layout.reserveActs(max_rows * hidden),
            .scaled_scratch_at = layout.reserveActs(max_rows * hidden),
            .outputs_at = layout.reserveActs(max_rows * shape.output_width),
            .outputs_gradient_at = layout.reserveDacts(max_rows * shape.output_width),
            .hidden_gradient_at = layout.reserveDacts(max_rows * hidden),
            .linear_gradient_at = layout.reserveDacts(max_rows * hidden),
            .scaled_gradient_at = layout.reserveDacts(max_rows * hidden),
        };
        return network;
    }

    /// The first layer's parameters: its weights, then its bias.
    fn firstLayerSize(shape: Shape) u32 {
        return shape.input_width * shape.hidden_width + shape.hidden_width;
    }

    /// A later hidden layer's parameters: its norm's gains and biases, its weights over the joined row, its bias.
    fn laterLayerSize(shape: Shape) u32 {
        const hidden: u32 = shape.hidden_width;
        const joined_width: u32 = hidden + shape.input_width;
        return 2 * hidden + joined_width * hidden + hidden;
    }

    /// The output layer's parameters: its weights over the joined row, then its bias.
    fn outputLayerSize(shape: Shape) u32 {
        const joined_width: u32 = shape.hidden_width + shape.input_width;
        return joined_width * shape.output_width + shape.output_width;
    }

    /// Where hidden layer `layer` (from 0) starts in params: the first layer's weights, or a later layer's norm gains.
    pub fn layerAt(network: KitSkipNetwork, layer: u32) u32 {
        if (layer == 0) {
            return network.params_start;
        }
        const first_size: u32 = firstLayerSize(network.shape);
        return network.params_start + first_size + (layer - 1) * laterLayerSize(network.shape);
    }

    /// Where a later hidden layer's weights start: after its norm's gains and biases.
    fn laterWeightsAt(network: KitSkipNetwork, layer: u32) u32 {
        return network.layerAt(layer) + 2 * network.shape.hidden_width;
    }

    /// Where the output layer starts in params: its weights.
    pub fn outputLayerAt(network: KitSkipNetwork) u32 {
        return network.layerAt(network.shape.depth);
    }

    /// The joined row region `index`: the input of hidden layer `index` + 1, or for the last the output layer's.
    fn joinedRegion(network: KitSkipNetwork, index: u32) u32 {
        const joined_width: u32 = network.shape.hidden_width + network.shape.input_width;
        return network.joined_at + index * network.max_rows * joined_width;
    }

    fn linearRegion(network: KitSkipNetwork, layer: u32) u32 {
        return network.linear_at + layer * network.max_rows * network.shape.hidden_width;
    }

    /// A later hidden layer's normalised rows (`layer` from 1).
    fn normalisedRegion(network: KitSkipNetwork, layer: u32) u32 {
        return network.normalised_at + (layer - 1) * network.max_rows * network.shape.hidden_width;
    }

    /// A later hidden layer's inverse spreads (`layer` from 1).
    fn inverseSpreadsRegion(network: KitSkipNetwork, layer: u32) u32 {
        return network.inverse_spreads_at + (layer - 1) * network.max_rows;
    }

    /// A LINEAR LAYER of the network as its passes see it: `in_dim` inputs a row from acts `inputs_at`, the rows
    /// `inputs_row_stride` apart; its weights at params `weights_at` (input-major, the bias after); `out_dim` outputs
    /// a row into acts `outputs_at`, packed - a hidden layer's before its GELU.
    const LinearLayer = struct {
        in_dim: u32,
        out_dim: u32,
        inputs_at: u32,
        inputs_row_stride: u32,
        weights_at: u32,
        outputs_at: u32,
    };

    /// The first hidden layer: from the network's input itself.
    fn firstLayer(network: KitSkipNetwork, input: RowColumns) LinearLayer {
        const first: LinearLayer = .{
            .in_dim = network.shape.input_width,
            .out_dim = network.shape.hidden_width,
            .inputs_at = input.offset + input.first_column,
            .inputs_row_stride = input.row_stride,
            .weights_at = network.layerAt(0),
            .outputs_at = network.linearRegion(0),
        };
        return first;
    }

    /// Later hidden layer `layer` (from 1): from its joined row, [LN(h) | x].
    fn laterLayer(network: KitSkipNetwork, layer: u32) LinearLayer {
        const joined_width: u32 = network.shape.hidden_width + network.shape.input_width;
        const later: LinearLayer = .{
            .in_dim = joined_width,
            .out_dim = network.shape.hidden_width,
            .inputs_at = network.joinedRegion(layer - 1),
            .inputs_row_stride = joined_width,
            .weights_at = network.laterWeightsAt(layer),
            .outputs_at = network.linearRegion(layer),
        };
        return later;
    }

    /// The output layer: from the last joined row, [h | x], into the network's outputs.
    fn outputLayer(network: KitSkipNetwork) LinearLayer {
        const joined_width: u32 = network.shape.hidden_width + network.shape.input_width;
        const output: LinearLayer = .{
            .in_dim = joined_width,
            .out_dim = network.shape.output_width,
            .inputs_at = network.joinedRegion(network.shape.depth - 1),
            .inputs_row_stride = joined_width,
            .weights_at = network.outputLayerAt(),
            .outputs_at = network.outputs_at,
        };
        return output;
    }

    /// THE FORWARD PASS of `rows` rows of `input` (in acts, `input_width` columns from its first, rows its stride
    /// apart) into `outputs_at`: the first layer, each later layer from its joined row, the output layer from its.
    pub fn forward(
        network: KitSkipNetwork,
        comptime M: type,
        pipe: *compute_host.Compute(M),
        rows: u32,
        input: RowColumns,
    ) void {
        assertf(rows <= network.max_rows, @src(), "{d} rows for a network of {d}", .{ rows, network.max_rows });
        const shape: Shape = network.shape;
        const hidden: u32 = shape.hidden_width;
        const first: LinearLayer = network.firstLayer(input);
        linearForward(M, pipe, rows, first);
        geluForward(M, pipe, rows, hidden, first.outputs_at, network.hidden_scratch_at);
        var layer: u32 = 1;
        while (layer < shape.depth) : (layer += 1) {
            // The norm of the hidden row before, then the joined row [LN(h) | x].
            pipe.params = .{
                .rows = rows,
                .out_dim = hidden,
                .x_off = network.hidden_scratch_at,
                .w_off = network.layerAt(layer),
                .z_off = network.normalisedRegion(layer),
                .y_off = network.scaled_scratch_at,
                .l_off = network.inverseSpreadsRegion(layer),
                .norm_epsilon = shape.norm_epsilon,
            };
            pipe.run("norm_fwd", rows);
            const later: LinearLayer = network.laterLayer(layer);
            network.joinRows(M, pipe, rows, network.scaled_scratch_at, input, later.inputs_at);
            linearForward(M, pipe, rows, later);
            geluForward(M, pipe, rows, hidden, later.outputs_at, network.hidden_scratch_at);
        }
        // The output layer, from [h | x].
        const output: LinearLayer = network.outputLayer();
        network.joinRows(M, pipe, rows, network.hidden_scratch_at, input, output.inputs_at);
        linearForward(M, pipe, rows, output);
    }

    /// A joined row's region filled: the hidden rows at `hidden_rows_at` (packed) as its first columns, `input` after.
    fn joinRows(
        network: KitSkipNetwork,
        comptime M: type,
        pipe: *compute_host.Compute(M),
        rows: u32,
        hidden_rows_at: u32,
        input: RowColumns,
        joined_at: u32,
    ) void {
        const hidden: u32 = network.shape.hidden_width;
        const joined_width: u32 = hidden + network.shape.input_width;
        const hidden_rows: RowColumns = .packedRows(hidden_rows_at, hidden);
        const hidden_part: RowColumns = .packedRows(joined_at, joined_width);
        copyColumns(M, pipe, rows, hidden, hidden_rows, hidden_part);
        const input_part: RowColumns = .{ .offset = joined_at, .row_stride = joined_width, .first_column = hidden };
        copyColumns(M, pipe, rows, network.shape.input_width, input, input_part);
    }

    /// One linear layer, no activation: y = b + x W over `rows` rows (`dense_fwd_tiled`).
    fn linearForward(
        comptime M: type,
        pipe: *compute_host.Compute(M),
        rows: u32,
        layer: LinearLayer,
    ) void {
        pipe.params = .{
            .rows = rows,
            .in_dim = layer.in_dim,
            .out_dim = layer.out_dim,
            .act = @backingInt(M.Act.linear),
            .x_off = layer.inputs_at,
            .y_off = layer.outputs_at,
            .w_off = layer.weights_at,
            .stride = layer.inputs_row_stride,
        };
        const invocations: u32 = M.denseTiledInvocations(rows, layer.out_dim);
        pipe.run("dense_fwd_tiled", invocations);
    }

    /// The exact GELU over `rows` x `width` values (`gelu_fwd`).
    fn geluForward(
        comptime M: type,
        pipe: *compute_host.Compute(M),
        rows: u32,
        width: u32,
        inputs_at: u32,
        outputs_at: u32,
    ) void {
        pipe.params = .{ .rows = rows, .out_dim = width, .x_off = inputs_at, .y_off = outputs_at };
        pipe.run("gelu_fwd", rows * width);
    }

    /// THE BACKWARD PASS from the gradient at the outputs (`outputs_gradient_at`, the caller's loss's) of the forward
    /// pass of the same `rows` and `input`: every parameter's gradient, written or added as `parameter_gradients`
    /// says. The input takes none.
    pub fn backward(
        network: KitSkipNetwork,
        comptime M: type,
        pipe: *compute_host.Compute(M),
        rows: u32,
        input: RowColumns,
        parameter_gradients: ParameterGradients,
    ) void {
        const shape: Shape = network.shape;
        const hidden: u32 = shape.hidden_width;
        const accumulate: u32 = parameter_gradients.accumulateFlag();
        // The output layer: its weights' gradient over its joined row, the gradient at h_depth.
        const output: LinearLayer = network.outputLayer();
        weightsBackward(M, pipe, rows, output, network.outputs_gradient_at, accumulate);
        hiddenBackward(M, pipe, rows, output, hidden, network.outputs_gradient_at, network.hidden_gradient_at);
        // Each later hidden layer, last first: its GELU, its weights, the gradient at its norm's output, its norm.
        var layer: u32 = shape.depth - 1;
        while (layer >= 1) : (layer -= 1) {
            const later: LinearLayer = network.laterLayer(layer);
            const linear_gradient_at: u32 = network.linear_gradient_at;
            geluBackward(M, pipe, rows, hidden, later.outputs_at, network.hidden_gradient_at, linear_gradient_at);
            weightsBackward(M, pipe, rows, later, linear_gradient_at, accumulate);
            hiddenBackward(M, pipe, rows, later, hidden, linear_gradient_at, network.scaled_gradient_at);
            // The norm's gains' and biases' gradients first, as the kit's normed layers take them.
            pipe.params = .{
                .rows = rows,
                .out_dim = hidden,
                .dy_off = network.scaled_gradient_at,
                .z_off = network.normalisedRegion(layer),
                .w_off = network.layerAt(layer),
                .accumulate = accumulate,
            };
            pipe.run("norm_params_bwd", 2 * hidden);
            pipe.params = .{
                .rows = rows,
                .out_dim = hidden,
                .dy_off = network.scaled_gradient_at,
                .w_off = network.layerAt(layer),
                .z_off = network.normalisedRegion(layer),
                .l_off = network.inverseSpreadsRegion(layer),
                .dx_off = network.hidden_gradient_at,
            };
            pipe.run("norm_bwd", rows);
        }
        // The first layer: its GELU, then its weights' gradient over the input itself.
        const first: LinearLayer = network.firstLayer(input);
        geluBackward(M, pipe, rows, hidden, first.outputs_at, network.hidden_gradient_at, network.linear_gradient_at);
        weightsBackward(M, pipe, rows, first, network.linear_gradient_at, accumulate);
    }

    /// A linear layer's weights' and bias's gradients from the gradient at its outputs (`outputs_gradient_at`, packed)
    /// and its inputs (`dense_bwd_w_tiled`, the bias as one more row).
    fn weightsBackward(
        comptime M: type,
        pipe: *compute_host.Compute(M),
        rows: u32,
        layer: LinearLayer,
        outputs_gradient_at: u32,
        accumulate: u32,
    ) void {
        pipe.params = .{
            .rows = rows,
            .in_dim = layer.in_dim,
            .out_dim = layer.out_dim,
            .x_off = layer.inputs_at,
            .dy_off = outputs_gradient_at,
            .w_off = layer.weights_at,
            .stride = layer.inputs_row_stride,
            .accumulate = accumulate,
        };
        const invocations: u32 = M.denseTiledInvocations(layer.in_dim + 1, layer.out_dim);
        pipe.run("dense_bwd_w_tiled", invocations);
    }

    /// The gradient at the hidden part of a layer's input - its first `hidden` inputs, whose weights are the layer's
    /// first `hidden` rows - from the gradient at its outputs, packed, `rows` x `hidden` (`dense_bwd_x_tiled`).
    fn hiddenBackward(
        comptime M: type,
        pipe: *compute_host.Compute(M),
        rows: u32,
        layer: LinearLayer,
        hidden: u32,
        outputs_gradient_at: u32,
        hidden_gradient_at: u32,
    ) void {
        pipe.params = .{
            .rows = rows,
            .in_dim = hidden,
            .out_dim = layer.out_dim,
            .dy_off = outputs_gradient_at,
            .w_off = layer.weights_at,
            .dx_off = hidden_gradient_at,
        };
        const invocations: u32 = M.denseTiledInvocations(rows, hidden);
        pipe.run("dense_bwd_x_tiled", invocations);
    }

    /// The exact GELU's backward over `rows` x `width` values (`gelu_bwd`): from its inputs and the arriving gradient.
    fn geluBackward(
        comptime M: type,
        pipe: *compute_host.Compute(M),
        rows: u32,
        width: u32,
        inputs_at: u32,
        arriving_gradient_at: u32,
        leaving_gradient_at: u32,
    ) void {
        pipe.params = .{
            .rows = rows,
            .out_dim = width,
            .x_off = inputs_at,
            .dy_off = arriving_gradient_at,
            .dx_off = leaving_gradient_at,
        };
        pipe.run("gelu_bwd", rows * width);
    }

    /// THE TANGENT PASS's REGIONS (`tangent`), reserved only for a network whose derivative along a direction is asked
    /// for (`reserveTangent`), each holding `max_rows` rows: a joined row's tangent, [n' | x'] (`hidden_width` +
    /// `input_width` a row); a hidden row's tangent (`hidden_width`), rewritten in place layer after layer - a layer's
    /// sums' tangent, then GELU's, then the next norm's; and the outputs' tangent (`output_width`).
    pub const TangentRegions = struct {
        joined_at: u32,
        hidden_at: u32,
        outputs_at: u32,
    };

    /// The tangent pass's regions (`TangentRegions`) reserved in `layout`, for passes of up to `max_rows` rows.
    pub fn reserveTangent(network: KitSkipNetwork, layout: *KitLayout) TangentRegions {
        const hidden: u32 = network.shape.hidden_width;
        const joined_width: u32 = hidden + network.shape.input_width;
        const rows: u32 = network.max_rows;
        const regions: TangentRegions = .{
            .joined_at = layout.reserveActs(rows * joined_width),
            .hidden_at = layout.reserveActs(rows * hidden),
            .outputs_at = layout.reserveActs(rows * network.shape.output_width),
        };
        return regions;
    }

    /// THE TANGENT PASS - the network's derivative along a direction: how its outputs move when its input moves along
    /// `input_tangent`, out' = d/de f(x + e x') at e = 0, for `rows` rows (in acts, `input_width` columns from its
    /// first, rows its stride apart), into `regions.outputs_at`. Forward-mode differentiation: the layers in the
    /// forward's order, each layer's tangent from the tangent of what it reads and the values the forward kept -
    ///
    ///     a_1' = W_1 x'                          the first layer's sums move by the weights times the input's move:
    ///                                            no bias, which no direction moves (`linearTangent`)
    ///     h_k' = GELU'(a_k) a_k'                 GELU's slope at the forward's sums (`gelu_tangent`)
    ///     n_k' = gain_k LN'(h_(k-1)) h_(k-1)'    the norm's Jacobian at the forward's normalised row and inverse
    ///                                            spread (`norm_tangent`): each value of a row moves with every other
    ///     a_k' = W_k [n_k' | x']                 k = 2 .. depth: the joined row's tangent, the input's beside the
    ///                                            norm's
    ///     out' = W_out [h_depth' | x']
    ///
    /// - which is the chain rule taken from the input forward, one direction at a time, where the backward takes it
    /// from the outputs back, one output's weighting at a time: the cost of a forward pass for a whole directional
    /// derivative of every output, with no Jacobian ever formed.
    ///
    /// It reads the FORWARD's kept values - each layer's sums, each norm's normalised rows and inverse spreads - so it
    /// runs after `forward` of the same `rows` and input, before another pass of the network rewrites them; and it
    /// writes its own regions alone, so a `backward` after it reads the forward's values as they were. The tangent is
    /// data: nothing is differentiated through it, and it makes no parameter's gradient.
    pub fn tangent(
        network: KitSkipNetwork,
        comptime M: type,
        pipe: *compute_host.Compute(M),
        rows: u32,
        input_tangent: RowColumns,
        regions: TangentRegions,
    ) void {
        assertf(rows <= network.max_rows, @src(), "{d} rows for a network of {d}", .{ rows, network.max_rows });
        const in_activations: bool = input_tangent.buffer == .activations;
        assertf(in_activations, @src(), "tangent: the input's tangent is read from the activations", .{});
        const shape: Shape = network.shape;
        const hidden: u32 = shape.hidden_width;
        const joined_width: u32 = hidden + shape.input_width;
        // The first layer reads the input's tangent itself.
        var first: LinearLayer = network.firstLayer(input_tangent);
        first.outputs_at = regions.hidden_at;
        linearTangent(M, pipe, rows, first);
        geluTangent(M, pipe, rows, hidden, network.linearRegion(0), regions.hidden_at);
        var layer: u32 = 1;
        while (layer < shape.depth) : (layer += 1) {
            // The norm's tangent in place, then the joined row's tangent [n' | x'].
            pipe.params = .{
                .rows = rows,
                .out_dim = hidden,
                .x_off = regions.hidden_at,
                .z_off = network.normalisedRegion(layer),
                .l_off = network.inverseSpreadsRegion(layer),
                .w_off = network.layerAt(layer),
                .y_off = regions.hidden_at,
            };
            pipe.run("norm_tangent", rows);
            network.joinRows(M, pipe, rows, regions.hidden_at, input_tangent, regions.joined_at);
            var later: LinearLayer = network.laterLayer(layer);
            later.inputs_at = regions.joined_at;
            later.inputs_row_stride = joined_width;
            later.outputs_at = regions.hidden_at;
            linearTangent(M, pipe, rows, later);
            geluTangent(M, pipe, rows, hidden, network.linearRegion(layer), regions.hidden_at);
        }
        // The output layer, from [h' | x'].
        network.joinRows(M, pipe, rows, regions.hidden_at, input_tangent, regions.joined_at);
        var output: LinearLayer = network.outputLayer();
        output.inputs_at = regions.joined_at;
        output.inputs_row_stride = joined_width;
        output.outputs_at = regions.outputs_at;
        linearTangent(M, pipe, rows, output);
    }

    /// One linear layer along a direction: y' = x' W over `rows` rows, no bias - the blocked forward taken along a
    /// direction (`dense_fwd_tiled` with `dense_along_direction`), `layer`'s inputs and outputs the tangent's own
    /// regions, its weights the layer's.
    fn linearTangent(
        comptime M: type,
        pipe: *compute_host.Compute(M),
        rows: u32,
        layer: LinearLayer,
    ) void {
        pipe.params = .{
            .rows = rows,
            .in_dim = layer.in_dim,
            .out_dim = layer.out_dim,
            .act = @backingInt(M.Act.linear),
            .x_off = layer.inputs_at,
            .y_off = layer.outputs_at,
            .w_off = layer.weights_at,
            .stride = layer.inputs_row_stride,
            .dense_along_direction = 1,
        };
        const invocations: u32 = M.denseTiledInvocations(rows, layer.out_dim);
        pipe.run("dense_fwd_tiled", invocations);
    }

    /// The exact GELU along a direction over `rows` x `width` values (`gelu_tangent`): the tangents at `tangents_at`
    /// multiplied in place by GELU's slope at the forward's sums, `sums_at`.
    fn geluTangent(
        comptime M: type,
        pipe: *compute_host.Compute(M),
        rows: u32,
        width: u32,
        sums_at: u32,
        tangents_at: u32,
    ) void {
        pipe.params = .{ .rows = rows, .out_dim = width, .x_off = sums_at, .z_off = tangents_at, .y_off = tangents_at };
        pipe.run("gelu_tangent", rows * width);
    }

    /// THE FIRST PARAMETERS, into `host_params` (the layout's params) at the network's place - as PyTorch initialises
    /// `nn.Linear` and `nn.LayerNorm`: every weight and bias of a linear layer uniform in [-1/sqrt(fan in),
    /// 1/sqrt(fan in)] (`kaiming_uniform_` with a = sqrt 5, whose bound comes to exactly that), each norm's gains 1 and
    /// biases 0. Drawn from `random` layer after layer, weights then bias.
    pub fn writeInitialParams(
        network: KitSkipNetwork,
        random: Random,
        host_params: []f32,
    ) void {
        const shape: Shape = network.shape;
        const hidden: u32 = shape.hidden_width;
        const joined_width: u32 = hidden + shape.input_width;
        const first_parameters: []f32 = host_params[network.layerAt(0)..][0..firstLayerSize(shape)];
        drawPytorchLinear(random, first_parameters, shape.input_width);
        var layer: u32 = 1;
        while (layer < shape.depth) : (layer += 1) {
            const norm_at: u32 = network.layerAt(layer);
            @memset(host_params[norm_at..][0..hidden], 1);
            @memset(host_params[norm_at + hidden ..][0..hidden], 0);
            const linear_size: u32 = joined_width * hidden + hidden;
            const later_parameters: []f32 = host_params[network.laterWeightsAt(layer)..][0..linear_size];
            drawPytorchLinear(random, later_parameters, joined_width);
        }
        const output_parameters: []f32 = host_params[network.outputLayerAt()..][0..outputLayerSize(shape)];
        drawPytorchLinear(random, output_parameters, joined_width);
    }

    /// The host's scratch for one row's forward pass (`forwardHost`): a joined row, a layer's linear outputs, a
    /// hidden row. Memory: with `gpa`, freed by `deinit`.
    pub const HostScratch = struct {
        joined: []f64,
        linear: []f64,
        hidden: []f64,

        pub fn init(gpa: Allocator, shape: Shape) !HostScratch {
            const joined_width: u32 = shape.hidden_width + shape.input_width;
            const joined: []f64 = try gpa.alloc(f64, joined_width);
            errdefer gpa.free(joined);
            const linear: []f64 = try gpa.alloc(f64, @max(shape.hidden_width, shape.output_width));
            errdefer gpa.free(linear);
            const hidden: []f64 = try gpa.alloc(f64, shape.hidden_width);
            const scratch: HostScratch = .{ .joined = joined, .linear = linear, .hidden = hidden };
            return scratch;
        }

        pub fn deinit(scratch: *HostScratch, gpa: Allocator) void {
            gpa.free(scratch.hidden);
            gpa.free(scratch.linear);
            gpa.free(scratch.joined);
            scratch.* = undefined;
        }
    };

    /// THE FORWARD PASS ON THE HOST, one row: `input` (`input_width` numbers) through the network whose parameters are
    /// `host_params` (the layout's params) into `out_output` (`output_width`) - the kit's pass, in f64 sums.
    pub fn forwardHost(
        network: KitSkipNetwork,
        host_params: []const f32,
        input: []const f32,
        scratch: HostScratch,
        out_output: []f32,
    ) void {
        const shape: Shape = network.shape;
        const hidden: u32 = shape.hidden_width;
        const input_width: u32 = shape.input_width;
        const joined_width: u32 = hidden + input_width;
        // The first layer reads the input alone.
        for (input, 0..) |value, column| {
            scratch.joined[column] = value;
        }
        linearHost(host_params, network.layerAt(0), scratch.joined[0..input_width], hidden, scratch.linear[0..hidden]);
        for (scratch.hidden, scratch.linear[0..hidden]) |*value, linear| {
            value.* = zm.geluExact(linear);
        }
        var layer: u32 = 1;
        while (layer < shape.depth) : (layer += 1) {
            const norm_at: u32 = network.layerAt(layer);
            normHost(host_params, norm_at, scratch.hidden, shape.norm_epsilon, scratch.joined[0..hidden]);
            for (input, hidden..) |value, column| {
                scratch.joined[column] = value;
            }
            linearHost(host_params, network.laterWeightsAt(layer), scratch.joined, hidden, scratch.linear[0..hidden]);
            for (scratch.hidden, scratch.linear[0..hidden]) |*value, linear| {
                value.* = zm.geluExact(linear);
            }
        }
        // The output layer, from [h | x].
        @memcpy(scratch.joined[0..hidden], scratch.hidden);
        for (input, hidden..) |value, column| {
            scratch.joined[column] = value;
        }
        const outputs: []f64 = scratch.linear[0..shape.output_width];
        linearHost(host_params, network.outputLayerAt(), scratch.joined[0..joined_width], shape.output_width, outputs);
        for (out_output, outputs) |*output, value| {
            output.* = @floatCast(value);
        }
    }

    /// y = b + x W on the host, W input-major at `weights_at` in `host_params` and b after it.
    fn linearHost(
        host_params: []const f32,
        weights_at: u32,
        inputs: []const f64,
        out_dim: u32,
        out_y: []f64,
    ) void {
        const in_dim: usize = inputs.len;
        const bias_at: usize = weights_at + in_dim * out_dim;
        for (out_y, 0..) |*y, output| {
            var sum: f64 = host_params[bias_at + output];
            for (inputs, 0..) |input, input_index| {
                const weight: f64 = host_params[weights_at + input_index * out_dim + output];
                sum += input * weight;
            }
            y.* = sum;
        }
    }

    /// A layer norm on the host: `values` centred, over the root of their mean square plus `epsilon`
    /// (`normaliseHost`), times the gains and plus the biases at `norm_at` (gains, then biases) - into `out_scaled`.
    fn normHost(
        host_params: []const f32,
        norm_at: u32,
        values: []const f64,
        epsilon: f32,
        out_scaled: []f64,
    ) void {
        const width: usize = values.len;
        _ = normaliseHost(values, epsilon, out_scaled);
        for (out_scaled, 0..) |*scaled, column| {
            const gain: f64 = host_params[norm_at + column];
            const norm_bias: f64 = host_params[norm_at + width + column];
            scaled.* = scaled.* * gain + norm_bias;
        }
    }

    /// A row normalised on the host: `values` centred, over the root of their mean square plus `epsilon`, into
    /// `out_normalised`; the row's inverse spread, 1 / sqrt(variance + epsilon), returned.
    fn normaliseHost(values: []const f64, epsilon: f32, out_normalised: []f64) f64 {
        const width_value: f64 = _f32(values.len);
        var total: f64 = 0;
        for (values) |value| {
            total += value;
        }
        const mean: f64 = total / width_value;
        var squared_deviations: f64 = 0;
        for (values) |value| {
            squared_deviations += (value - mean) * (value - mean);
        }
        const variance: f64 = squared_deviations / width_value;
        const inverse_spread: f64 = 1 / @sqrt(variance + epsilon);
        for (out_normalised, values) |*normalised, value| {
            normalised.* = (value - mean) * inverse_spread;
        }
        return inverse_spread;
    }

    /// The host's scratch for one row's tangent pass (`tangentHost`): a joined row, a layer's sums, a hidden row and
    /// a normalised row, the first three each with its tangent. Memory: with `gpa`, freed by `deinit`.
    pub const TangentHostScratch = struct {
        joined: []f64,
        joined_tangent: []f64,
        sums: []f64,
        sums_tangent: []f64,
        hidden: []f64,
        hidden_tangent: []f64,
        normalised: []f64,

        pub fn init(gpa: Allocator, shape: Shape) !TangentHostScratch {
            const joined_width: u32 = shape.hidden_width + shape.input_width;
            const sums_width: u32 = @max(shape.hidden_width, shape.output_width);
            const joined: []f64 = try gpa.alloc(f64, joined_width);
            errdefer gpa.free(joined);
            const joined_tangent: []f64 = try gpa.alloc(f64, joined_width);
            errdefer gpa.free(joined_tangent);
            const sums: []f64 = try gpa.alloc(f64, sums_width);
            errdefer gpa.free(sums);
            const sums_tangent: []f64 = try gpa.alloc(f64, sums_width);
            errdefer gpa.free(sums_tangent);
            const hidden: []f64 = try gpa.alloc(f64, shape.hidden_width);
            errdefer gpa.free(hidden);
            const hidden_tangent: []f64 = try gpa.alloc(f64, shape.hidden_width);
            errdefer gpa.free(hidden_tangent);
            const normalised: []f64 = try gpa.alloc(f64, shape.hidden_width);
            const scratch: TangentHostScratch = .{
                .joined = joined,
                .joined_tangent = joined_tangent,
                .sums = sums,
                .sums_tangent = sums_tangent,
                .hidden = hidden,
                .hidden_tangent = hidden_tangent,
                .normalised = normalised,
            };
            return scratch;
        }

        pub fn deinit(scratch: *TangentHostScratch, gpa: Allocator) void {
            gpa.free(scratch.normalised);
            gpa.free(scratch.hidden_tangent);
            gpa.free(scratch.hidden);
            gpa.free(scratch.sums_tangent);
            gpa.free(scratch.sums);
            gpa.free(scratch.joined_tangent);
            gpa.free(scratch.joined);
            scratch.* = undefined;
        }
    };

    /// THE TANGENT PASS ON THE HOST, one row, in f64 throughout: `input` and its tangent `input_tangent` (`input_width`
    /// each) through the network whose parameters are `host_params` (the layout's params), into the outputs
    /// `out_output` and their tangent `out_tangent` (`output_width` each) - the forward's arithmetic (`forwardHost`'s)
    /// with every value carried beside its derivative along the input's direction, each layer's derivative as
    /// `tangent` computes it on the kit. The input is f64 so that two nearby inputs' outputs - whose difference is
    /// the derivative's plainest measure - lose nothing to rounding before the network sees them.
    pub fn tangentHost(
        network: KitSkipNetwork,
        host_params: []const f32,
        input: []const f64,
        input_tangent: []const f64,
        scratch: TangentHostScratch,
        out_output: []f64,
        out_tangent: []f64,
    ) void {
        const shape: Shape = network.shape;
        const hidden: u32 = shape.hidden_width;
        const input_width: u32 = shape.input_width;
        const joined_width: u32 = hidden + input_width;
        // The first layer reads the input alone.
        @memcpy(scratch.joined[0..input_width], input);
        @memcpy(scratch.joined_tangent[0..input_width], input_tangent);
        const first_inputs: []const f64 = scratch.joined[0..input_width];
        const first_tangents: []const f64 = scratch.joined_tangent[0..input_width];
        linearHost(host_params, network.layerAt(0), first_inputs, hidden, scratch.sums[0..hidden]);
        linearTangentHost(host_params, network.layerAt(0), first_tangents, hidden, scratch.sums_tangent[0..hidden]);
        const first_sums: []const f64 = scratch.sums[0..hidden];
        const first_sums_tangent: []const f64 = scratch.sums_tangent[0..hidden];
        geluTangentHost(first_sums, first_sums_tangent, scratch.hidden, scratch.hidden_tangent);
        var layer: u32 = 1;
        while (layer < shape.depth) : (layer += 1) {
            const norm_at: u32 = network.layerAt(layer);
            normTangentHost(host_params, norm_at, shape.norm_epsilon, scratch);
            @memcpy(scratch.joined[hidden..joined_width], input);
            @memcpy(scratch.joined_tangent[hidden..joined_width], input_tangent);
            const weights_at: u32 = network.laterWeightsAt(layer);
            linearHost(host_params, weights_at, scratch.joined, hidden, scratch.sums[0..hidden]);
            linearTangentHost(host_params, weights_at, scratch.joined_tangent, hidden, scratch.sums_tangent[0..hidden]);
            const sums: []const f64 = scratch.sums[0..hidden];
            const sums_tangent: []const f64 = scratch.sums_tangent[0..hidden];
            geluTangentHost(sums, sums_tangent, scratch.hidden, scratch.hidden_tangent);
        }
        // The output layer, from [h | x] and [h' | x'].
        @memcpy(scratch.joined[0..hidden], scratch.hidden);
        @memcpy(scratch.joined_tangent[0..hidden], scratch.hidden_tangent);
        @memcpy(scratch.joined[hidden..joined_width], input);
        @memcpy(scratch.joined_tangent[hidden..joined_width], input_tangent);
        const output_width: u32 = shape.output_width;
        linearHost(host_params, network.outputLayerAt(), scratch.joined, output_width, out_output);
        linearTangentHost(host_params, network.outputLayerAt(), scratch.joined_tangent, output_width, out_tangent);
    }

    /// y' = x' W on the host, W input-major at `weights_at` in `host_params`: `linearHost` along a direction, no bias.
    fn linearTangentHost(
        host_params: []const f32,
        weights_at: u32,
        input_tangents: []const f64,
        out_dim: u32,
        out_tangent: []f64,
    ) void {
        for (out_tangent, 0..) |*output_tangent, output| {
            var sum: f64 = 0;
            for (input_tangents, 0..) |input_tangent, input_index| {
                const weight: f64 = host_params[weights_at + input_index * out_dim + output];
                sum += input_tangent * weight;
            }
            output_tangent.* = sum;
        }
    }

    /// GELU on the host with its tangent: each of `sums` through the exact GELU into `out_hidden`, each of
    /// `sums_tangent` times GELU's slope at its sum into `out_hidden_tangent`.
    fn geluTangentHost(
        sums: []const f64,
        sums_tangent: []const f64,
        out_hidden: []f64,
        out_hidden_tangent: []f64,
    ) void {
        for (out_hidden, out_hidden_tangent, sums, sums_tangent) |*value, *value_tangent, sum, sum_tangent| {
            value.* = zm.geluExact(sum);
            value_tangent.* = sum_tangent * zm.geluExactSlope(sum);
        }
    }

    /// A later layer's norm on the host with its tangent: the hidden row and its tangent (`scratch.hidden`,
    /// `scratch.hidden_tangent`) through the layer norm at `norm_at` - the scaled row into the joined row's first
    /// `hidden_width` columns, its tangent into the joined tangent's, the norm's Jacobian applied to the hidden row's
    /// tangent as the kit's `norm_tangent` applies it (`zm.layerNormGradientCouplings`, `zm.layerNormInputGradient`).
    fn normTangentHost(
        host_params: []const f32,
        norm_at: u32,
        epsilon: f32,
        scratch: TangentHostScratch,
    ) void {
        const width: usize = scratch.hidden.len;
        const inverse_spread: f64 = normaliseHost(scratch.hidden, epsilon, scratch.normalised);
        const Row = zn.SliceRow(f64);
        const tangents: Row = .{ .values = scratch.hidden_tangent };
        const normalised_row: Row = .{ .values = scratch.normalised };
        const couplings: zm.LayerNormGradientCouplings(f64) =
            zm.layerNormGradientCouplings(f64, Row, Row, tangents, normalised_row, width);
        for (0..width) |column| {
            const gain: f64 = host_params[norm_at + column];
            const norm_bias: f64 = host_params[norm_at + width + column];
            const normalised: f64 = scratch.normalised[column];
            const hidden_tangent: f64 = scratch.hidden_tangent[column];
            const normalised_tangent: f64 =
                zm.layerNormInputGradient(f64, hidden_tangent, normalised, couplings, inverse_spread);
            scratch.joined[column] = normalised * gain + norm_bias;
            scratch.joined_tangent[column] = gain * normalised_tangent;
        }
    }
};

// ============================================================================================================
// THE FLOW POLICY ON THE KIT
/// SHARES OF ONE UPDATE BETWEEN SEVERAL TEACHERS: each teacher's gradient over a network's parameters measured alone,
/// scaled to the share it is given, and summed -
///
///     g = sum over teachers of  share_i x g_i / |g_i|            (a teacher whose gradient has no length adds nothing)
///
/// - so the update's direction is the teachers' in the proportions asked for, whatever the natural sizes of their
/// losses: a teacher whose loss is a thousand times smaller than another's still moves the network by its share, and
/// none drowns the others. Each teacher's backward writes its gradient over the parameters' gradient range
/// (`ParameterGradients.overwrite`); `absorb` measures it and adds it, scaled, into the sum; `finish` puts the sum
/// where the optimiser reads the gradient. The lengths are measured as `ClippedAdam` measures its own (partial sums of
/// squares by chunk, then their compensated sum), and the latest teacher's natural length stays readable at
/// `factor_offset`.
pub const TeacherShares = struct {
    params_start: u32,
    params_count: u32,
    chunk_floats: u32,
    partials_offset: u32,
    /// The latest teacher's length and factor (`share_factor`), and the sum, in acts.
    factor_offset: u32,
    sum_offset: u32,

    /// The regions for `params_count` parameters from `params_start`, reserved in `layout`.
    pub fn reserve(
        layout: *KitLayout,
        params_start: u32,
        params_count: u32,
    ) TeacherShares {
        const chunk_floats: u32 = 1024;
        const chunk_count: u32 = (params_count + chunk_floats - 1) / chunk_floats;
        const shares: TeacherShares = .{
            .params_start = params_start,
            .params_count = params_count,
            .chunk_floats = chunk_floats,
            .partials_offset = layout.reserveActs(chunk_count),
            .factor_offset = layout.reserveActs(2),
            .sum_offset = layout.reserveActs(params_count),
        };
        return shares;
    }

    /// The gradient a teacher's backward has just written over the range, at length `share`, into the sum - written
    /// over it for the first teacher of an update (`is_first`), added for the others. The teacher's own length is left
    /// at `factor_offset` for a statistic to copy.
    pub fn absorb(
        shares: TeacherShares,
        comptime M: type,
        pipe: *compute_host.Compute(M),
        share: f32,
        is_first: bool,
    ) void {
        const chunk_count: u32 = (shares.params_count + shares.chunk_floats - 1) / shares.chunk_floats;
        pipe.params = .{
            .count = shares.params_count,
            .stride = shares.chunk_floats,
            .w_off = shares.params_start,
            .y_off = shares.partials_offset,
        };
        pipe.run("grad_square_partials", chunk_count);
        pipe.params = .{
            .rows = chunk_count,
            .x_off = shares.partials_offset,
            .z_off = shares.factor_offset,
            .loss_weight = share,
        };
        pipe.run("share_factor", 1);
        pipe.params = .{
            .count = shares.params_count,
            .w_off = shares.params_start,
            .x_off = shares.factor_offset + 1,
            .y_off = shares.sum_offset,
            .col = if (is_first) 0 else 1,
        };
        pipe.run("add_scaled_gradients", shares.params_count);
    }

    /// The summed gradient over the range, where the optimiser reads it.
    pub fn finish(
        shares: TeacherShares,
        comptime M: type,
        pipe: *compute_host.Compute(M),
    ) void {
        pipe.params = .{
            .count = shares.params_count,
            .w_off = shares.params_start,
            .y_off = shares.sum_offset,
        };
        pipe.run("gradients_from_sum", shares.params_count);
    }
};

// ============================================================================================================

/// THE FLOW POLICY ON THE KIT - `zimrrl.FlowPolicy`'s sampler and training gradients in the kit's kernels, over the
/// same velocity network (a `KitNetwork` built from the flow's own `Mlp`, so the CPU reference's numbers carry over
/// unchanged).
///
/// ---- THE WIDE ROWS ----
///
/// The velocity network reads rows [condition | x | time features]: the condition what the policy observes, x the
/// point on the flow's path, the time as `time_frequencies` sine-cosine pairs (`zn_mlp.flow_time_features`). A row's
/// x columns start at `condition_width`, its time columns after them.
///
/// ---- SAMPLING (`Sampler`, `sample`) ----
///
///     block 0   [ c | x_0 = the noise | time 0 ]  --v-->  Euler step  -->  block 1's x columns
///     block 1   [ c | x_1             | time 1/K ] --v-->  Euler step  -->  block 2's x columns
///     ...
///     block K-1 [ c | x_(K-1)         | time (K-1)/K ] --v--> Euler step --> the action, wherever the caller reads it
///
/// One forward-only application of the network per step, each on its own block, so every step's activations stay
/// where they are for whoever looks at them. Nothing differentiates through the chain: FlowDPG does not need it.
///
/// ---- TRAINING (`Trainer`) ----
///
/// One application, forward and backward, on the training rows: each row's point on its straight path from its noise
/// to its action at its own time (`flow_path_points`), the velocity there, and either the flow matching gradient
/// (`mse_bwd` against the path's velocity) or FlowDPG's (`flow_dpg_bwd`, with the cost's gradient at each action);
/// then back through the network into its weights' gradients.
pub fn KitFlow(comptime M: type) type {
    return struct {
        const Self = @This();
        const Network = KitNetwork(M);
        pub const Pipe = Network.Pipe;

        pub const Options = struct {
            euler_steps: u32 = 4,
            time_frequencies: u32 = 3,
        };

        network: Network,
        condition_width: u32,
        action_width: u32,
        options: Options,

        /// A flow over the velocity network `velocity_mlp`, placed in `layout`. Memory: `arena`.
        pub fn init(
            arena: Allocator,
            layout: *KitLayout,
            velocity_mlp: zn.Mlp(f32),
            condition_width: u32,
            action_width: u32,
            options: Options,
        ) !Self {
            // At least one Euler step: with none, the sampler would never write its action.
            assertf(options.euler_steps >= 1, @src(), "a flow needs at least one Euler step", .{});
            const network: Network = try .init(arena, layout, velocity_mlp);
            const flow: Self = .{
                .network = network,
                .condition_width = condition_width,
                .action_width = action_width,
                .options = options,
            };
            const expected_input_width: u32 = flow.wideRowWidth();
            const matches_network: bool = network.inputWidth() == expected_input_width;
            assertf(matches_network, @src(), "the velocity network reads {d} inputs, the flow's rows are {d} wide", .{
                network.inputWidth(),
                expected_input_width,
            });
            return flow;
        }

        /// A wide row's width: the condition, the point, the time features.
        pub fn wideRowWidth(flow: Self) u32 {
            return flow.condition_width + flow.action_width + 2 * flow.options.time_frequencies;
        }

        /// Where a wide row's point and its time features begin.
        pub fn pointColumn(flow: Self) u32 {
            return flow.condition_width;
        }

        pub fn timeColumn(flow: Self) u32 {
            return flow.condition_width + flow.action_width;
        }

        /// A sampler over `rows` rows: one wide-row block and one forward-only application per Euler step.
        pub const Sampler = struct {
            rows: u32,
            blocks_at: []const u32,
            applications: []const Network.Application,
        };

        /// A sampler for `rows` rows (`Sampler`), its regions reserved in `layout`. Memory: `arena`.
        pub fn initSampler(
            flow: Self,
            arena: Allocator,
            layout: *KitLayout,
            rows: u32,
        ) !Sampler {
            const step_count: u32 = flow.options.euler_steps;
            const blocks_at: []u32 = try arena.alloc(u32, step_count);
            const applications: []Network.Application = try arena.alloc(Network.Application, step_count);
            for (blocks_at, applications) |*block_at, *step_application| {
                block_at.* = layout.reserveActs(rows * flow.wideRowWidth());
                step_application.* = try flow.network.forwardOnlyApplication(arena, layout, rows);
            }
            const sampler: Sampler = .{ .rows = rows, .blocks_at = blocks_at, .applications = applications };
            return sampler;
        }

        /// The sampler's conditions [rows, condition] written into every block's condition columns, and the noise
        /// [rows, action] - already at its scale - into the first block's point columns, in the host's copy of acts.
        pub fn writeSamplerInputs(
            flow: Self,
            host_acts: []f32,
            sampler: Sampler,
            conditions: []const f32,
            noise: []const f32,
        ) void {
            const width: u32 = flow.wideRowWidth();
            const condition_width: usize = flow.condition_width;
            const action_width: usize = flow.action_width;
            for (sampler.blocks_at, 0..) |block_at, block_index| {
                for (0..sampler.rows) |row| {
                    const row_start: usize = block_at + row * width;
                    const row_condition: []const f32 = conditions[row * condition_width ..][0..condition_width];
                    @memcpy(host_acts[row_start..][0..condition_width], row_condition);
                    if (block_index == 0) {
                        const point_start: usize = row_start + condition_width;
                        const row_noise: []const f32 = noise[row * action_width ..][0..action_width];
                        @memcpy(host_acts[point_start..][0..action_width], row_noise);
                    }
                }
            }
        }

        /// THE SAMPLER (this type's head): K Euler steps from the noise in the first block, the action written to
        /// `destination` - packed rows of its own (`RowColumns.packedRows`), or the action columns of whatever rows
        /// read it next (a world model's wide rows, say, which then need no copy).
        ///
        /// Worked, for K = 4: the first block holds each row's noise x_0; step 0 writes time 0's features, applies the
        /// velocity network to the block, and writes x_1 = x_0 + v / 4 into the second block's point columns; steps 1
        /// and 2 do the same from their blocks at times 1/4 and 1/2; step 3, at time 3/4, writes x_4 - the action -
        /// to the destination instead of a fifth block. Four applications, four blocks, one action per row.
        pub fn sample(
            flow: Self,
            pipe: *Pipe,
            sampler: Sampler,
            destination: RowColumns,
        ) void {
            // The Euler step writes into the activations; an action is never written into a gradient.
            const into_activations: bool = destination.buffer == .activations;
            assertf(into_activations, @src(), "sample: the action is written into the activations", .{});
            const width: u32 = flow.wideRowWidth();
            const step_count: u32 = flow.options.euler_steps;
            const step_size: f32 = 1.0 / _f32(step_count);
            for (sampler.blocks_at, sampler.applications, 0..) |block_at, step_application, step_index| {
                const step_number: u32 = @intCast(step_index);
                const step_time: f32 = _f32(step_number) * step_size;
                pipe.params = .{
                    .rows = sampler.rows,
                    .y_off = block_at,
                    .stride = width,
                    .col = flow.timeColumn(),
                    .flow_time = step_time,
                    .flow_time_per_row = 0,
                    .flow_frequencies = flow.options.time_frequencies,
                };
                pipe.run("flow_time_features", sampler.rows * flow.options.time_frequencies);
                step_application.forward(pipe, block_at, width);
                // The next point: the next block's point columns, or, after the last step, the action's place.
                const is_last_step: bool = step_number + 1 == step_count;
                const destination_at: u32 = if (is_last_step) destination.offset else sampler.blocks_at[step_index + 1];
                const destination_stride: u32 = if (is_last_step) destination.row_stride else width;
                const destination_column: u32 = if (is_last_step) destination.first_column else flow.pointColumn();
                pipe.params = .{
                    .rows = sampler.rows,
                    .count = flow.action_width,
                    .x_off = block_at,
                    .stride = width,
                    .col = flow.pointColumn(),
                    .z_off = step_application.outputsOffset(),
                    .y_off = destination_at,
                    .flow_step = step_size,
                    .destination_stride = destination_stride,
                    .destination_column = destination_column,
                };
                pipe.run("flow_euler_step", sampler.rows * flow.action_width);
            }
        }

        /// THE SAMPLER ON THE HOST, for one row: K Euler steps from `noise` (already at its scale) for `condition`, the
        /// action into `action` - from `params` laid out as the kit lays them (a mirror of the device's weights),
        /// every step as `sample` computes it on the kit. `input_scratch` holds one wide row (`wideRowWidth`),
        /// `layer_scratch` two of the network's widest outputs, `velocity_scratch` one velocity (the action's width).
        pub fn sampleHost(
            flow: Self,
            params: []const f32,
            condition: []const f32,
            noise: []const f32,
            input_scratch: []f32,
            layer_scratch: []f32,
            velocity_scratch: []f32,
            action: []f32,
        ) void {
            const condition_width: usize = flow.condition_width;
            const action_width: usize = flow.action_width;
            const step_count: u32 = flow.options.euler_steps;
            const step_size: f32 = 1.0 / _f32(step_count);
            @memcpy(input_scratch[0..condition_width], condition);
            const point: []f32 = input_scratch[condition_width..][0..action_width];
            @memcpy(point, noise);
            const time_feature_count: usize = 2 * flow.options.time_frequencies;
            const time_features: []f32 = input_scratch[condition_width + action_width ..][0..time_feature_count];
            for (0..step_count) |step_index| {
                const step_time: f32 = _f32(step_index) * step_size;
                // The time features as `flow_time_features` writes them: sin and cos of pi 2^p t.
                for (0..flow.options.time_frequencies) |pair| {
                    const frequency: f32 = @floatFromInt(@as(u32, 1) << @intCast(pair));
                    const angle_rad: f32 = pi * frequency * step_time;
                    time_features[2 * pair] = sinRad(angle_rad);
                    time_features[2 * pair + 1] = cosRad(angle_rad);
                }
                const wide_row: []const f32 = input_scratch[0..flow.wideRowWidth()];
                flow.network.forwardHost(params, wide_row, layer_scratch, velocity_scratch);
                // The Euler step, as `flow_euler_step`: the point moved by the step times the velocity.
                for (point, velocity_scratch[0..action_width]) |*point_value, velocity| {
                    point_value.* += step_size * velocity;
                }
            }
            @memcpy(action, point);
        }

        /// Training over `rows` rows: the wide rows, the network's application on them (forward and backward), and
        /// every row's action, noise, time, path velocity and cost gradient (packed), and the velocity's gradient.
        pub const Trainer = struct {
            rows: u32,
            wide_rows_at: u32,
            application: Network.Application,
            actions_at: u32,
            noise_at: u32,
            times_at: u32,
            path_velocities_at: u32,
            cost_gradients_at: u32,
            velocity_gradient_at: u32,
        };

        /// A trainer for `rows` rows (`Trainer`), its regions reserved in `layout`. Memory: `arena`.
        pub fn initTrainer(
            flow: Self,
            arena: Allocator,
            layout: *KitLayout,
            rows: u32,
        ) !Trainer {
            const packed_floats: u32 = rows * flow.action_width;
            const trainer: Trainer = .{
                .rows = rows,
                .wide_rows_at = layout.reserveActs(rows * flow.wideRowWidth()),
                .application = try flow.network.application(arena, layout, rows),
                .actions_at = layout.reserveActs(packed_floats),
                .noise_at = layout.reserveActs(packed_floats),
                .times_at = layout.reserveActs(rows),
                .path_velocities_at = layout.reserveActs(packed_floats),
                .cost_gradients_at = layout.reserveActs(packed_floats),
                .velocity_gradient_at = layout.reserveDacts(packed_floats),
            };
            return trainer;
        }

        /// The training rows' points and velocity: each row's point on its path at its own time, its time features,
        /// the network's velocity there - the forward both gradients start from.
        fn trainingForward(flow: Self, pipe: *Pipe, trainer: Trainer) void {
            const width: u32 = flow.wideRowWidth();
            pipe.params = .{
                .rows = trainer.rows,
                .count = flow.action_width,
                .x_off = trainer.actions_at,
                .z_off = trainer.noise_at,
                .t_off = trainer.times_at,
                .y_off = trainer.wide_rows_at,
                .stride = width,
                .col = flow.pointColumn(),
                .u_off = trainer.path_velocities_at,
            };
            pipe.run("flow_path_points", trainer.rows * flow.action_width);
            pipe.params = .{
                .rows = trainer.rows,
                .y_off = trainer.wide_rows_at,
                .stride = width,
                .col = flow.timeColumn(),
                .t_off = trainer.times_at,
                .flow_time_per_row = 1,
                .flow_frequencies = flow.options.time_frequencies,
            };
            pipe.run("flow_time_features", trainer.rows * flow.options.time_frequencies);
            trainer.application.forward(pipe, trainer.wide_rows_at, width);
        }

        /// THE FLOW MATCHING GRADIENT: `weight` x the mean |v - (a - x_0)|^2 over the training rows, into the
        /// network's weights' gradients - written over them, or added to what another teacher left there
        /// (`parameter_gradients`). The rows' conditions must be in the wide rows, and their actions, noise and
        /// times in place. With `row_weights_at`, each row's gradient is scaled by its weight there, a number a row
        /// (`zn_mlp.scale_gradient_rows`): a row of weight 0 is no example.
        ///
        /// It is how a flow DISTILLS a set of actions - a planner's answers, say: its minimum is the field whose flow
        /// carries the noise onto the actions' distribution, so actions that differ for the same condition - a step to
        /// the left and a step to the right - stay apart, each reached from its share of the noise, where a regression
        /// would learn their average, and between a step left and a step right is no step at all.
        pub fn flowMatchingGradient(
            flow: Self,
            pipe: *Pipe,
            trainer: Trainer,
            weight: f32,
            row_weights_at: ?u32,
            parameter_gradients: ParameterGradients,
        ) void {
            flow.trainingForward(pipe, trainer);
            pipe.params = .{
                .rows = trainer.rows,
                .out_dim = flow.action_width,
                .y_off = trainer.application.outputsOffset(),
                .t_off = trainer.path_velocities_at,
                .dy_off = trainer.velocity_gradient_at,
                .loss_weight = weight,
            };
            pipe.run("mse_bwd", trainer.rows * flow.action_width);
            if (row_weights_at) |weights_at| {
                pipe.params = .{
                    .rows = trainer.rows,
                    .count = flow.action_width,
                    .x_off = weights_at,
                    .dy_off = trainer.velocity_gradient_at,
                };
                pipe.run("scale_gradient_rows", trainer.rows * flow.action_width);
            }
            flow.trainingBackward(pipe, trainer, parameter_gradients);
        }

        /// EACH EXAMPLE'S FLOW MATCHING LOSS, AVERAGED OVER ITS DRAWS - FPO's stand-in for an action's negative
        /// log-likelihood (`zimrrl.FlowPolicy.drawLosses`, whose arithmetic this follows), into acts at `losses_at`,
        /// one per example. The trainer's rows hold `draws` consecutive rows per example - the example's condition in
        /// each wide row and its action in each action row, every row with a noise and a time of its own - so it has
        /// `trainer.rows / draws` examples. The training forward over every row (`trainingForward`), then each
        /// example's mean over its draws of the squared error summed over the action's numbers (`flow_draw_losses`).
        /// Computed at the weights an update starts from, these are FPO's OLD losses; on the same rows and draws after
        /// the weights move, its new ones - the same draws for both, so their ratio is exactly 1 while nothing has
        /// changed.
        pub fn drawLosses(
            flow: Self,
            pipe: *Pipe,
            trainer: Trainer,
            draws: u32,
            losses_at: u32,
        ) void {
            const whole_examples: bool = draws > 0 and trainer.rows % draws == 0;
            assertf(whole_examples, @src(), "{d} rows are not whole examples of {d} draws", .{ trainer.rows, draws });
            const examples: u32 = trainer.rows / draws;
            flow.trainingForward(pipe, trainer);
            pipe.params = .{
                .rows = examples,
                .count = draws,
                .out_dim = flow.action_width,
                .y_off = trainer.application.outputsOffset(),
                .t_off = trainer.path_velocities_at,
                .x_off = losses_at,
            };
            pipe.run("flow_draw_losses", examples);
        }

        /// FPO'S GRADIENT (`zimrrl.fpoLoss`): `weight` x PPO's clipped surrogate for a flow, into the network's
        /// weights' gradients - written over them, or added to what another teacher left (`parameter_gradients`). The
        /// trainer's rows hold `draws` consecutive draws per example, exactly as they held them when the OLD losses
        /// (`numbers.old_losses_at`) were taken (`drawLosses`); the NEW losses are taken here on the same rows at the
        /// current weights (into `numbers.new_losses_at`) - so their ratio is exactly 1 until the weights have moved.
        /// Then `fpo_velocity_gradient` (its comment derives it) with the advantages and the `clip`, and back through
        /// the network.
        pub fn fpoGradient(
            flow: Self,
            pipe: *Pipe,
            trainer: Trainer,
            draws: u32,
            numbers: FpoNumbers,
            clip: f32,
            weight: f32,
            parameter_gradients: ParameterGradients,
        ) void {
            flow.drawLosses(pipe, trainer, draws, numbers.new_losses_at);
            const examples: u32 = trainer.rows / draws;
            pipe.params = .{
                .rows = examples,
                .count = draws,
                .out_dim = flow.action_width,
                .y_off = trainer.application.outputsOffset(),
                .t_off = trainer.path_velocities_at,
                .x_off = numbers.old_losses_at,
                .u_off = numbers.new_losses_at,
                .v_off = numbers.advantages_at,
                .dy_off = trainer.velocity_gradient_at,
                .loss_weight = weight,
                .clip = clip,
            };
            pipe.run("fpo_velocity_gradient", trainer.rows * flow.action_width);
            flow.trainingBackward(pipe, trainer, parameter_gradients);
        }

        /// Where FPO's per-example numbers are, in acts, [examples] each: the old losses (taken at the round's
        /// start), the new (taken by `fpoGradient` itself), and the advantages.
        pub const FpoNumbers = struct {
            old_losses_at: u32,
            new_losses_at: u32,
            advantages_at: u32,
        };

        /// FLOWDPG'S GRADIENT (`zimrrl.FlowPolicy.flowDpgTargets`): the velocity regressed toward the target with the
        /// cost's gradient at each action (in the trainer's `cost_gradients_at`) - a step of `step_share` of the
        /// flow's own motion, or of `step_floor` when it moves less - plus `anchor` times the flow matching term,
        /// into the network's weights' gradients, written over them or added (`parameter_gradients`).
        pub fn flowDpgGradient(
            flow: Self,
            pipe: *Pipe,
            trainer: Trainer,
            step_share: f32,
            step_floor: f32,
            anchor: f32,
            parameter_gradients: ParameterGradients,
        ) void {
            flow.trainingForward(pipe, trainer);
            pipe.params = .{
                .rows = trainer.rows,
                .count = flow.action_width,
                .x_off = trainer.application.outputsOffset(),
                .u_off = trainer.path_velocities_at,
                .v_off = trainer.cost_gradients_at,
                .t_off = trainer.times_at,
                .dy_off = trainer.velocity_gradient_at,
                .flow_step_share = step_share,
                .flow_step_floor = step_floor,
                .flow_anchor = anchor,
            };
            pipe.run("flow_dpg_bwd", trainer.rows);
            flow.trainingBackward(pipe, trainer, parameter_gradients);
        }

        /// Back through the network from the velocity's gradient into its weights' gradients - over them, or added.
        fn trainingBackward(
            flow: Self,
            pipe: *Pipe,
            trainer: Trainer,
            parameter_gradients: ParameterGradients,
        ) void {
            trainer.application.backward(
                pipe,
                trainer.rows,
                trainer.wide_rows_at,
                flow.wideRowWidth(),
                trainer.velocity_gradient_at,
                parameter_gradients,
            );
        }
    };
}

// ============================================================================================================
// NETWORKS AS A FILE
// ============================================================================================================

/// NETWORKS AS A FILE: named BLOCKS of numbers - a network's parameters, a normaliser's means - each kept with its
/// SHAPE, the few counts its numbers were laid out for (a network's inputs, widths, depth and outputs; a table's
/// width). What a run learned then outlives the run: another run asks the file for a block by its name and by its own
/// shape, and takes the numbers only where both agree. A block that is missing, of another shape or of another count
/// of numbers is refused by its kind (`ReadError`) - numbers are never poured into a network laid out otherwise - and
/// no older layout of the file is read. A SHAPE GROWS AT ITS END: a count the file's block does not hold reads as
/// zero, so a block written before a feature had a count is read by the readers that have the feature off
/// (`isShapeAskedFor`).
///
///     the file    "ZNETS001" | the blocks' count | block after block
///     a block     its name's length, its name | its shape's count, its shape | its numbers' count, its numbers
///
/// Every count and every shape number is a u32, every number an f32, little-endian. A block's numbers are whatever its
/// writer lays out under its name - a kit network's parameters in the kit's own order (`KitNetwork.paramsStart` to
/// `paramsEnd`), say. The file knows names, shapes and counts, and nothing of networks.
///
/// THE SAME FILE IN BFLOAT16 ("ZNETB001", `NumberFormat.bfloat16`): every number the top half of its f32, rounded to
/// the nearest (`zm.floatToBfloat16`) - half the bytes, each number within 2^-8 of itself, for networks sent where
/// bytes cost (a page's flow, `robot_lab.PageFlowFile`). It is read as the f32 file is, each number widened back to
/// an f32 (`zm.bfloat16ToFloat`): every reader takes either.
pub const NetworkFile = struct {
    pub const magic: *const [8]u8 = "ZNETS001";
    pub const bfloat16_magic: *const [8]u8 = "ZNETB001";

    /// HOW A FILE's NUMBERS ARE WRITTEN: whole, as f32; or as bfloat16, the top half of each f32 rounded to the nearest
    /// - two bytes a number in place of four.
    pub const NumberFormat = enum {
        float32,
        bfloat16,

        /// The file's first bytes, which say its format.
        fn magicOf(format: NumberFormat) *const [8]u8 {
            return switch (format) {
                .float32 => magic,
                .bfloat16 => bfloat16_magic,
            };
        }

        /// The bytes of one number.
        fn numberBytes(format: NumberFormat) usize {
            return switch (format) {
                .float32 => @sizeOf(u32),
                .bfloat16 => @sizeOf(u16),
            };
        }

        /// Number `index` of a block's numbers' bytes, as an f32.
        fn readNumber(format: NumberFormat, number_bytes: []const u8, index: usize) f32 {
            switch (format) {
                .float32 => {
                    const bits: u32 = readInt(u32, number_bytes[index * @sizeOf(u32) ..][0..4], .little);
                    return @bitCast(bits);
                },
                .bfloat16 => {
                    const bits: u16 = readInt(u16, number_bytes[index * @sizeOf(u16) ..][0..2], .little);
                    return zm.bfloat16ToFloat(bits);
                },
            }
        }

        /// `number` written at `at`, in the format; where the next thing goes.
        fn writeNumber(format: NumberFormat, bytes: []u8, at: usize, number: f32) usize {
            switch (format) {
                .float32 => {
                    const bits: u32 = @bitCast(number);
                    writeInt(u32, bytes[at..][0..4], bits, .little);
                },
                .bfloat16 => {
                    const bits: u16 = zm.floatToBfloat16(number);
                    writeInt(u16, bytes[at..][0..2], bits, .little);
                },
            }
            return at + format.numberBytes();
        }
    };

    /// One block as a writer hands it over: its name, its shape and its numbers - slices of the caller's.
    pub const Block = struct {
        name: []const u8,
        shape: []const u32,
        numbers: []const f32,
    };

    /// A BLOCK's NUMBERS WHERE THEY LIE among the file's bytes (`numbersInPlace`), whatever their address, in the
    /// file's own format: for whoever would rather widen each as he reads it than all of them beforehand. Whoever
    /// keeps them keeps the file's bytes.
    pub const Numbers = union(NumberFormat) {
        float32: []align(1) const f32,
        bfloat16: []align(1) const u16,

        pub fn count(numbers: Numbers) usize {
            return switch (numbers) {
                inline else => |lying| lying.len,
            };
        }

        /// Whether none of them is infinite or no number: without its sign, the bits of each are below infinity's.
        pub fn areFinite(numbers: Numbers) bool {
            switch (numbers) {
                .float32 => |lying| {
                    var most: u32 = 0;
                    for (lying) |number| {
                        const bits: u32 = @bitCast(number);
                        most = @max(most, bits & 0x7FFF_FFFF);
                    }
                    return most < 0x7F80_0000;
                },
                .bfloat16 => |lying| {
                    var most: u16 = 0;
                    for (lying) |bits| {
                        most = @max(most, bits & 0x7FFF);
                    }
                    return most < 0x7F80;
                },
            }
        }
    };

    pub const ReadError = error{
        /// The bytes are not a network file of this layout, whole.
        NotANetworkFile,
        /// The file has no block of the name asked for.
        BlockMissing,
        /// The file's block of that name was laid out for another shape, or holds another count of numbers.
        BlockShapeDiffers,
    };

    /// A file's bytes read from their start, a count or a run of bytes at a time: null past the end.
    const Reader = struct {
        bytes: []const u8,
        at: usize = 0,

        fn takeCount(reader: *Reader) ?u32 {
            const run: []const u8 = reader.takeRun(@sizeOf(u32)) orelse return null;
            return readInt(u32, run[0..4], .little);
        }

        fn takeRun(reader: *Reader, byte_count: usize) ?[]const u8 {
            const bytes_left: usize = reader.bytes.len - reader.at;
            if (byte_count > bytes_left) {
                return null;
            }
            const run: []const u8 = reader.bytes[reader.at..][0..byte_count];
            reader.at += byte_count;
            return run;
        }
    };

    /// One block as it lies in a file's bytes: its name, its shape's bytes - four a number - and its numbers' bytes in
    /// the file's format, at whatever address the file's bytes put them.
    const StoredBlock = struct {
        name: []const u8,
        shape_bytes: []const u8,
        number_bytes: []const u8,
        format: NumberFormat,
    };

    /// THE BLOCKS OF A FILE's BYTES, one after another: `open` reads the head - the magic says the numbers' format -
    /// `next` each block - null after the last, which must end the bytes.
    const StoredBlocks = struct {
        reader: Reader,
        blocks_left: u32,
        format: NumberFormat,

        fn open(bytes: []const u8) ReadError!StoredBlocks {
            var reader: Reader = .{ .bytes = bytes };
            const head: []const u8 = reader.takeRun(magic.len) orelse return error.NotANetworkFile;
            const is_float32: bool = eql(u8, head, magic);
            const is_bfloat16: bool = eql(u8, head, bfloat16_magic);
            if (!is_float32 and !is_bfloat16) {
                return error.NotANetworkFile;
            }
            const format: NumberFormat = if (is_bfloat16) .bfloat16 else .float32;
            const block_count: u32 = reader.takeCount() orelse return error.NotANetworkFile;
            const blocks: StoredBlocks = .{ .reader = reader, .blocks_left = block_count, .format = format };
            return blocks;
        }

        fn next(blocks: *StoredBlocks) ReadError!?StoredBlock {
            const reader: *Reader = &blocks.reader;
            if (blocks.blocks_left == 0) {
                // Nothing may follow the last block: a longer file is another file.
                const ends_the_bytes: bool = reader.at == reader.bytes.len;
                return if (ends_the_bytes) null else error.NotANetworkFile;
            }
            blocks.blocks_left -= 1;
            const count_bytes: usize = @sizeOf(u32);
            const name_length: u32 = reader.takeCount() orelse return error.NotANetworkFile;
            const name: []const u8 = reader.takeRun(name_length) orelse return error.NotANetworkFile;
            const shape_count: u32 = reader.takeCount() orelse return error.NotANetworkFile;
            const shape_bytes: []const u8 =
                reader.takeRun(@as(usize, shape_count) * count_bytes) orelse return error.NotANetworkFile;
            const number_count: u32 = reader.takeCount() orelse return error.NotANetworkFile;
            const numbers_length: usize = @as(usize, number_count) * blocks.format.numberBytes();
            const numbers: []const u8 = reader.takeRun(numbers_length) orelse return error.NotANetworkFile;
            const stored: StoredBlock = .{
                .name = name,
                .shape_bytes = shape_bytes,
                .number_bytes = numbers,
                .format = blocks.format,
            };
            return stored;
        }

        /// The block of that name, or null where the file has none; the file read whole either way, so that a file
        /// cut short is told apart from a file without the block.
        fn find(bytes: []const u8, name: []const u8) ReadError!?StoredBlock {
            var blocks: StoredBlocks = try .open(bytes);
            var found: ?StoredBlock = null;
            while (try blocks.next()) |stored| {
                if (found == null and eql(u8, stored.name, name)) {
                    found = stored;
                }
            }
            return found;
        }
    };

    /// The bytes of a file holding `blocks`, in their order, every number an f32. Memory: with `gpa`, the caller's.
    pub fn encode(gpa: Allocator, blocks: []const Block) ![]u8 {
        return encodeAs(gpa, blocks, .float32);
    }

    /// The bytes of a file holding `blocks`, in their order, its numbers in `format` - in bfloat16, each the nearest
    /// to the block's own (`zm.floatToBfloat16`). Memory: with `gpa`, the caller's.
    pub fn encodeAs(gpa: Allocator, blocks: []const Block, format: NumberFormat) ![]u8 {
        const file_magic: *const [8]u8 = format.magicOf();
        var byte_count: usize = file_magic.len + @sizeOf(u32);
        for (blocks) |block| {
            byte_count += blockBytes(block, format);
        }
        const bytes: []u8 = try gpa.alloc(u8, byte_count);
        @memcpy(bytes[0..file_magic.len], file_magic);
        var at: usize = file_magic.len;
        at = writeCount(bytes, at, blocks.len);
        for (blocks) |block| {
            at = writeBlock(bytes, at, block, format);
        }
        assertf(at == bytes.len, @src(), "a network file of {d} bytes, {d} written", .{ bytes.len, at });
        return bytes;
    }

    /// How many bytes of a file `block` takes: three counts, its name, its shape and its numbers.
    fn blockBytes(block: Block, format: NumberFormat) usize {
        const count_bytes: usize = @sizeOf(u32);
        const number_bytes: usize = format.numberBytes() * block.numbers.len;
        return 3 * count_bytes + block.name.len + count_bytes * block.shape.len + number_bytes;
    }

    /// `block` written at `from`; where the next thing goes.
    fn writeBlock(bytes: []u8, from: usize, block: Block, format: NumberFormat) usize {
        var at: usize = writeCount(bytes, from, block.name.len);
        @memcpy(bytes[at..][0..block.name.len], block.name);
        at += block.name.len;
        at = writeCount(bytes, at, block.shape.len);
        for (block.shape) |shape_number| {
            at = writeCount(bytes, at, shape_number);
        }
        at = writeCount(bytes, at, block.numbers.len);
        for (block.numbers) |number| {
            at = format.writeNumber(bytes, at, number);
        }
        return at;
    }

    /// THE FILE `bytes` WITH `block` IN THE PLACE OF ITS OWN ONE OF THAT NAME, whatever the shape of either: its
    /// numbers in the file's format, and all else as it is. Memory: with `gpa`, the caller's.
    pub fn withBlock(gpa: Allocator, bytes: []const u8, block: Block) ![]u8 {
        const maybe_stored: ?StoredBlock = try StoredBlocks.find(bytes, block.name);
        const stored: StoredBlock = maybe_stored orelse return error.BlockMissing;
        const file_at: usize = @intFromPtr(bytes.ptr);
        const from: usize = @intFromPtr(stored.name.ptr) - file_at - @sizeOf(u32);
        const after: []const u8 = bytes[@intFromPtr(stored.number_bytes.ptr) - file_at + stored.number_bytes.len ..];
        const written: []u8 = try gpa.alloc(u8, from + blockBytes(block, stored.format) + after.len);
        @memcpy(written[0..from], bytes[0..from]);
        const after_at: usize = writeBlock(written, from, block, stored.format);
        @memcpy(written[after_at..], after);
        return written;
    }

    /// One u32 written at `at`, little-endian; where the next thing goes.
    fn writeCount(bytes: []u8, at: usize, value: usize) usize {
        const narrow: u32 = @intCast(value);
        writeInt(u32, bytes[at..][0..4], narrow, .little);
        return at + @sizeOf(u32);
    }

    /// Whether the file holds a block of that name, whatever its shape - for a part a writer may have had none of (a
    /// learner with no slow average writes no block for one).
    pub fn hasBlock(bytes: []const u8, name: []const u8) ReadError!bool {
        const found: ?StoredBlock = try StoredBlocks.find(bytes, name);
        return found != null;
    }

    /// WHETHER A STORED SHAPE IS THE SHAPE ASKED FOR: the same counts, number for number - and A COUNT THE STORED
    /// SHAPE DOES NOT HOLD READS AS ZERO. A shape grows at its end: a writer that gains a feature appends the
    /// feature's count, zero where it is off (a flow's shortcut levels, whether its path is scaled). A block written
    /// before the feature existed then is the block of a reader that has it off, and is read; a reader that has it on
    /// asks for a count above zero, and is refused as for any other shape.
    ///
    ///     stored  16 69 2 1024 10 0        asked  16 69 2 1024 10 0 0    the same: the count not held reads 0
    ///     stored  16 69 2 1024 10 0        asked  16 69 2 1024 10 0 3    another shape
    ///
    /// A stored shape with more counts than are asked for is another shape: its writer knew what this reader does not.
    fn isShapeAskedFor(stored_shape_bytes: []const u8, shape: []const u32) bool {
        const number_bytes: usize = @sizeOf(u32);
        const stored_count: usize = stored_shape_bytes.len / number_bytes;
        if (stored_count > shape.len) {
            return false;
        }
        for (shape, 0..) |shape_number, index| {
            const is_held: bool = index < stored_count;
            const stored_number: u32 = if (is_held)
                readInt(u32, stored_shape_bytes[index * number_bytes ..][0..4], .little)
            else
                0;
            if (stored_number != shape_number) {
                return false;
            }
        }
        return true;
    }

    /// Block `name` as it lies in the file, where the file holds a block of that name whose shape is `shape`
    /// (`isShapeAskedFor`); the error otherwise - none of the name, or another shape.
    fn storedOfShape(
        bytes: []const u8,
        name: []const u8,
        shape: []const u32,
    ) ReadError!StoredBlock {
        const maybe_stored: ?StoredBlock = try StoredBlocks.find(bytes, name);
        const stored: StoredBlock = maybe_stored orelse return error.BlockMissing;
        if (!isShapeAskedFor(stored.shape_bytes, shape)) {
            return error.BlockShapeDiffers;
        }
        return stored;
    }

    /// BLOCK `name`'s SHAPE AS THE FILE STORES IT, into `out_shape` - for a reader that takes its sizes from the file
    /// rather than asks for them (a page's player of a chunk policy, `robot_dynaflow_trainer.Player`). A count the
    /// stored shape does not hold reads as zero, as `isShapeAskedFor` reads it: a shape grows at its end. The error
    /// where the file holds no block of that name, or a shape of more counts than `out_shape` takes (`ReadError`).
    pub fn readShape(
        bytes: []const u8,
        name: []const u8,
        out_shape: []u32,
    ) ReadError!void {
        const maybe_stored: ?StoredBlock = try StoredBlocks.find(bytes, name);
        const stored: StoredBlock = maybe_stored orelse return error.BlockMissing;
        const number_bytes: usize = @sizeOf(u32);
        const stored_count: usize = stored.shape_bytes.len / number_bytes;
        if (stored_count > out_shape.len) {
            return error.BlockShapeDiffers;
        }
        @memset(out_shape, 0);
        for (out_shape[0..stored_count], 0..) |*shape_number, index| {
            shape_number.* = readInt(u32, stored.shape_bytes[index * number_bytes ..][0..4], .little);
        }
    }

    /// HOW MANY NUMBERS BLOCK `name` HOLDS, where the file holds a block of that name whose shape is `shape`, number
    /// for number - for a block whose length is its data's own, a recording's as long as what it recorded, read
    /// before its numbers (`readBlock`). Otherwise the error says which failed (`ReadError`).
    pub fn blockNumberCount(
        bytes: []const u8,
        name: []const u8,
        shape: []const u32,
    ) ReadError!usize {
        const stored: StoredBlock = try storedOfShape(bytes, name, shape);
        return stored.number_bytes.len / stored.format.numberBytes();
    }

    /// BLOCK `name`'s NUMBERS WHERE THEY LIE in `bytes`, not copied (`Numbers`) - where the file holds a block of that
    /// name whose shape is `shape`; the error otherwise.
    pub fn numbersInPlace(
        bytes: []const u8,
        name: []const u8,
        shape: []const u32,
    ) ReadError!Numbers {
        if (comptime builtin.cpu.arch.endian() != .little) {
            @compileError("a file's numbers are little-endian, and this machine's are not");
        }
        const stored: StoredBlock = try storedOfShape(bytes, name, shape);
        return switch (stored.format) {
            .float32 => .{ .float32 = bytesAsSlice(f32, stored.number_bytes) },
            .bfloat16 => .{ .bfloat16 = bytesAsSlice(u16, stored.number_bytes) },
        };
    }

    /// BLOCK `name`'s NUMBERS, copied into `out_numbers` - where the file holds a block of that name whose shape is
    /// `shape`, number for number, and whose numbers are as many as `out_numbers` - each an f32, a bfloat16 file's
    /// widened. Otherwise nothing is written, and the error says which of the three failed (`ReadError`).
    pub fn readBlock(
        bytes: []const u8,
        name: []const u8,
        shape: []const u32,
        out_numbers: []f32,
    ) ReadError!void {
        const stored: StoredBlock = try storedOfShape(bytes, name, shape);
        const format: NumberFormat = stored.format;
        if (stored.number_bytes.len != out_numbers.len * format.numberBytes()) {
            return error.BlockShapeDiffers;
        }
        for (out_numbers, 0..) |*number, index| {
            number.* = format.readNumber(stored.number_bytes, index);
        }
    }
};
