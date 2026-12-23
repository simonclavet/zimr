//! kit_host - THE KIT's NETWORKS ON THE PROCESSOR, MANY ROWS TOGETHER (`kit_mlp.KitSkipNetwork`, `KitNetwork`)
//!
//! `kit_mlp`'s own host passes (`forwardHost`) compute one row as the kernels do, an output after another in f64: what
//! the others are held against, and far too slow for a flow of 14 million weights asked for four looks at a time. Here
//! the same passes, for playing what has been trained:
//!
//!     LAID OUT AGAIN   once (`HostLinear.init`): the kit keeps a layer's weights an input after another, so that an
//!                      output's next weight is a thousand numbers further. Here they lie in PANELS of 16 outputs, a
//!                      panel's weights input after input: read in one run, straight into the processor's lanes
//!     TOGETHER         six rows at a time go through a panel, 256 inputs of it at a time - 16 KB, which stays beside
//!                      the arithmetic while every row uses it. One row alone waits for the memory: all the weights are
//!                      read for its sake. Sixteen cost hardly more reading than one
//!
//! `HostSkipNetwork` is a flow's network, `HostNetwork` a decoder's. Each is made from a network's weights as a file
//! keeps them and lays out its own; a pass allocates nothing, works in a room its caller brings (one a thread), and
//! several threads may run the same network at once.

const std = @import("std");
const builtin = @import("builtin");
const zm = @import("zm");
const kit_mlp = @import("kit_mlp.zig");

const Allocator = std.mem.Allocator;
const expectEqualSlices = std.testing.expectEqualSlices;
const KitSkipNetwork = kit_mlp.KitSkipNetwork;
const assertf = zm.assertf;
const _f32 = zm._f32;
const _f64 = zm._f64;

/// How many outputs lie side by side in a panel: what the arithmetic takes at once.
const panel_width: usize = 16;
const Lanes = @Vector(panel_width, f32);
const LaneBits = @Vector(panel_width, u32);
const LaneNumbers = @Vector(panel_width, i32);
/// How many rows go through a panel together: as many sums as the processor has registers for. A page has 16 registers
/// of four numbers, and four of them make a row's lanes.
// lint:off arch-check: how many registers there are is the processor's own
const rows_together: usize = if (builtin.cpu.arch.isWasm()) 2 else 6;
/// How many inputs of a panel are used before the next panel's.
const inputs_together: usize = 256;
/// Whole lanes begin at the start of a line of the cache.
const line_bytes: usize = 64;
const Numbers = []align(line_bytes) f32;

fn allocNumbers(gpa: Allocator, count: usize) Allocator.Error!Numbers {
    return gpa.alignedAlloc(f32, .fromByteUnits(line_bytes), count);
}

/// `width` numbers in whole panels.
fn padded(width: usize) usize {
    return (width + panel_width - 1) / panel_width * panel_width;
}

// ------------------------------------------------------------------------------------------------------------------
// ONE LAYER's PRODUCTS
// ------------------------------------------------------------------------------------------------------------------

/// y = b + x W, for many rows x: a linear layer's weights in panels (this file's head).
const HostLinear = struct {
    input_width: usize,
    /// In whole panels: past the layer's own outputs, weights and biases are zero.
    padded_width: usize,
    /// [panel][input][lane]
    weights: Numbers,
    biases: Numbers,

    /// The layer whose numbers `linear` holds as the kit lays them: its weights, [input][output], then its biases - its
    /// first `kept_outputs` outputs alone.
    fn init(
        gpa: Allocator,
        linear: []const f32,
        output_width: usize,
        kept_outputs: usize,
    ) Allocator.Error!HostLinear {
        const input_width: usize = linear.len / output_width - 1;
        const is_whole: bool = (input_width + 1) * output_width == linear.len and kept_outputs <= output_width;
        assertf(is_whole, @src(), "{d} numbers for {d} outputs, {d} kept", .{ linear.len, output_width, kept_outputs });
        const kit_weights: []const f32 = linear[0 .. input_width * output_width];
        const kit_biases: []const f32 = linear[kit_weights.len..];
        const padded_width: usize = padded(kept_outputs);
        const weights: Numbers = try allocNumbers(gpa, input_width * padded_width);
        errdefer gpa.free(weights);
        const biases: Numbers = try allocNumbers(gpa, padded_width);
        @memset(weights, 0);
        @memset(biases, 0);
        @memcpy(biases[0..kept_outputs], kit_biases[0..kept_outputs]);
        for (0..input_width) |input| {
            const from: []const f32 = kit_weights[input * output_width ..][0..kept_outputs];
            var first: usize = 0;
            while (first < kept_outputs) : (first += panel_width) {
                const count: usize = @min(panel_width, kept_outputs - first);
                @memcpy(weights[first * input_width + input * panel_width ..][0..count], from[first..][0..count]);
            }
        }
        return .{ .input_width = input_width, .padded_width = padded_width, .weights = weights, .biases = biases };
    }

    fn deinit(layer: *HostLinear, gpa: Allocator) void {
        gpa.free(layer.biases);
        gpa.free(layer.weights);
        layer.* = undefined;
    }

    /// `row_count` rows of `inputs`, `input_stride` apart, into `outputs`, `padded_width` apart.
    fn forward(
        layer: *const HostLinear,
        row_count: usize,
        inputs: []const f32,
        input_stride: usize,
        outputs: []f32,
    ) void {
        const padded_width: usize = layer.padded_width;
        for (0..row_count) |row| {
            @memcpy(outputs[row * padded_width ..][0..padded_width], layer.biases);
        }
        var first_input: usize = 0;
        while (first_input < layer.input_width) : (first_input += inputs_together) {
            const input_count: usize = @min(inputs_together, layer.input_width - first_input);
            var first_output: usize = 0;
            while (first_output < padded_width) : (first_output += panel_width) {
                const weights_from: usize = first_output * layer.input_width + first_input * panel_width;
                const weights: []const f32 = layer.weights[weights_from..][0 .. input_count * panel_width];
                var row: usize = 0;
                while (row < row_count) {
                    const together: usize = @min(rows_together, row_count - row);
                    const from: []const f32 = inputs[row * input_stride + first_input ..];
                    const to: []f32 = outputs[row * padded_width + first_output ..];
                    switch (together) {
                        inline 1...rows_together => |count| {
                            addProducts(count, weights, from, input_stride, to, padded_width);
                        },
                        else => unreachable,
                    }
                    row += together;
                }
            }
        }
    }

    /// `count` rows' products with one panel's weights, added to their sums.
    fn addProducts(
        comptime count: usize,
        weights: []const f32,
        inputs: []const f32,
        input_stride: usize,
        outputs: []f32,
        output_stride: usize,
    ) void {
        // Two roundings of a product and its sum may be one.
        @setFloatMode(.optimized);
        const input_count: usize = weights.len / panel_width;
        var sums: [count]Lanes = undefined;
        var rows: [count][]const f32 = undefined;
        inline for (0..count) |row| {
            sums[row] = outputs[row * output_stride ..][0..panel_width].*;
            rows[row] = inputs[row * input_stride ..][0..input_count];
        }
        for (0..input_count) |input| {
            const weight: Lanes = weights[input * panel_width ..][0..panel_width].*;
            inline for (0..count) |row| {
                const value: Lanes = @splat(rows[row][input]);
                sums[row] += value * weight;
            }
        }
        inline for (0..count) |row| {
            outputs[row * output_stride ..][0..panel_width].* = sums[row];
        }
    }
};

// ------------------------------------------------------------------------------------------------------------------
// WHAT STANDS BETWEEN THE LAYERS
// ------------------------------------------------------------------------------------------------------------------

/// e^x for x at or below zero, 16 at once, to 2e-7 of itself; zero below e^-87. x = n ln 2 + r with n whole, so that
/// e^x = 2^n e^r: 2^n is an exponent's bits, and e^r, r within 0.35 of zero, a polynomial of degree 7 (Cephes' `expf`).
/// n ln 2 is taken off in two parts, the first exact.
fn expBelowZero(x: Lanes) Lanes {
    const least: Lanes = @splat(-87);
    const held: Lanes = @max(x, least);
    const inverse_ln2: Lanes = @splat(1.44269504088896341);
    const whole: Lanes = @round(held * inverse_ln2);
    const ln2_high: Lanes = @splat(0.693359375);
    const ln2_low: Lanes = @splat(-2.12194440e-4);
    const rest: Lanes = held - whole * ln2_high - whole * ln2_low;
    const coefficients = [6]f32{
        1.9875691500e-4, 1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1,
    };
    var polynomial: Lanes = @splat(0);
    inline for (coefficients) |coefficient| {
        polynomial = polynomial * rest + @as(Lanes, @splat(coefficient));
    }
    const one: Lanes = @splat(1);
    const of_rest: Lanes = polynomial * rest * rest + rest + one;
    const exponent_bias: LaneNumbers = @splat(127);
    const whole_number: LaneNumbers = @trunc(whole);
    const exponent: LaneNumbers = whole_number + exponent_bias;
    const mantissa_bits: @Vector(panel_width, u5) = @splat(23);
    const power: Lanes = @bitCast(@as(LaneBits, @bitCast(exponent)) << mantissa_bits);
    return @select(f32, x < least, @as(Lanes, @splat(0)), of_rest * power);
}

/// `zm.geluExact` over whole lanes, in place: x Phi(x), Phi through the complementary error function's Chebyshev fit
/// (`zm.erfc`, whose coefficients these are).
fn geluInPlace(values: []f32) void {
    const coefficients = [10]f32{
        0.17087277,  -0.82215223, 1.48851587, -1.13520398, 0.27886807,
        -0.18628806, 0.09678418,  0.37409196, 1.00002368,  -1.26551223,
    };
    const one: Lanes = @splat(1);
    const half: Lanes = @splat(0.5);
    const zero: Lanes = @splat(0);
    const inverse_sqrt2: Lanes = @splat(0.7071067811865476);
    var first: usize = 0;
    while (first < values.len) : (first += panel_width) {
        const x: Lanes = values[first..][0..panel_width].*;
        const magnitude: Lanes = @abs(x) * inverse_sqrt2;
        const t: Lanes = one / (one + half * magnitude);
        var polynomial: Lanes = zero;
        inline for (coefficients) |coefficient| {
            polynomial = polynomial * t + @as(Lanes, @splat(coefficient));
        }
        // erfc(|x| / sqrt 2): of the normal distribution, what lies further out than x on both sides.
        const tail: Lanes = t * expBelowZero(polynomial - magnitude * magnitude);
        const below: Lanes = @select(f32, x > zero, half * (one + one - tail), half * tail);
        values[first..][0..panel_width].* = x * below;
    }
}

/// `zm.elu` at alpha 1 over whole lanes, in place.
fn eluInPlace(values: []f32) void {
    const zero: Lanes = @splat(0);
    const one: Lanes = @splat(1);
    var first: usize = 0;
    while (first < values.len) : (first += panel_width) {
        const x: Lanes = values[first..][0..panel_width].*;
        const below: Lanes = expBelowZero(@min(x, zero)) - one;
        values[first..][0..panel_width].* = @select(f32, x > zero, x, below);
    }
}

/// A LAYER NORM: `values` centred, over the root of their mean square plus `epsilon`, times the gains, plus the biases.
fn normalise(
    values: []const f32,
    epsilon: f32,
    gains: []const f32,
    biases: []const f32,
    out_scaled: []f32,
) void {
    @setFloatMode(.optimized);
    const inverse_count: f32 = 1 / _f32(values.len);
    var total: f32 = 0;
    for (values) |value| {
        total += value;
    }
    const mean: f32 = total * inverse_count;
    var square_sum: f32 = 0;
    for (values) |value| {
        square_sum += (value - mean) * (value - mean);
    }
    const inverse_spread: f32 = 1 / @sqrt(square_sum * inverse_count + epsilon);
    for (out_scaled, values, gains, biases) |*scaled, value, gain, bias| {
        scaled.* = (value - mean) * inverse_spread * gain + bias;
    }
}

// ------------------------------------------------------------------------------------------------------------------
// THE NETWORKS
// ------------------------------------------------------------------------------------------------------------------

/// A FLOW's NETWORK (`KitSkipNetwork`): every hidden layer after the first reads the one before, normalised, beside the
/// network's own input; exact GELUs; the last reads the hidden row as it is, beside the input.
pub const HostSkipNetwork = struct {
    shape: KitSkipNetwork.Shape,
    /// The hidden layers, then the output's.
    layers: []HostLinear,
    /// [layer from the second][gains, then biases]
    norms: []f32,

    /// The network of `shape` whose weights are `weights`: all of them, as the kit lays them from the network's start.
    pub fn init(
        gpa: Allocator,
        shape: KitSkipNetwork.Shape,
        weights: []const f32,
    ) Allocator.Error!HostSkipNetwork {
        var layout: kit_mlp.KitLayout = .{};
        const network: KitSkipNetwork = .reserve(&layout, shape, 1);
        assertf(weights.len == network.parameter_count, @src(), "{d} weights for a network of {d}", .{
            weights.len,
            network.parameter_count,
        });
        const hidden: usize = shape.hidden_width;
        const joined_width: usize = hidden + shape.input_width;
        const depth: usize = shape.depth;
        const norm_numbers: usize = 2 * hidden;
        const norms: []f32 = try gpa.alloc(f32, (depth - 1) * norm_numbers);
        errdefer gpa.free(norms);
        const layers: []HostLinear = try gpa.alloc(HostLinear, depth + 1);
        errdefer gpa.free(layers);
        for (layers, 0..) |*layer, index| {
            errdefer for (layers[0..index]) |*made| {
                made.deinit(gpa);
            };
            const is_first: bool = index == 0;
            const is_output: bool = index == depth;
            var from: usize = network.layerAt(@intCast(index));
            if (!is_first and !is_output) {
                @memcpy(norms[(index - 1) * norm_numbers ..][0..norm_numbers], weights[from..][0..norm_numbers]);
                from += norm_numbers;
            }
            const input_width: usize = if (is_first) shape.input_width else joined_width;
            const output_width: usize = if (is_output) shape.output_width else hidden;
            const linear: []const f32 = weights[from..][0 .. (input_width + 1) * output_width];
            layer.* = try HostLinear.init(gpa, linear, output_width, output_width);
        }
        return .{ .shape = shape, .layers = layers, .norms = norms };
    }

    pub fn deinit(network: *HostSkipNetwork, gpa: Allocator) void {
        for (network.layers) |*layer| {
            layer.deinit(gpa);
        }
        gpa.free(network.layers);
        gpa.free(network.norms);
        network.* = undefined;
    }

    /// WHAT A PASS WORKS IN, for as many rows as it is made for: one a thread.
    pub const Room = struct {
        most_rows: usize,
        /// [row][the hidden numbers, then the network's input]
        joined: Numbers,
        /// [row][a layer's outputs]
        sums: Numbers,

        pub fn init(
            gpa: Allocator,
            shape: KitSkipNetwork.Shape,
            most_rows: usize,
        ) Allocator.Error!Room {
            const joined: Numbers = try allocNumbers(gpa, most_rows * joinedStride(shape));
            errdefer gpa.free(joined);
            const widest: usize = padded(@max(shape.hidden_width, shape.output_width));
            return .{ .most_rows = most_rows, .joined = joined, .sums = try allocNumbers(gpa, most_rows * widest) };
        }

        pub fn deinit(room: *Room, gpa: Allocator) void {
            gpa.free(room.sums);
            gpa.free(room.joined);
            room.* = undefined;
        }

        fn joinedStride(shape: KitSkipNetwork.Shape) usize {
            return padded(shape.hidden_width + shape.input_width);
        }
    };

    /// `row_count` rows of `inputs` through the network, into `out_outputs`: both packed, a row after another.
    pub fn forward(
        network: *const HostSkipNetwork,
        row_count: usize,
        inputs: []const f32,
        room: Room,
        out_outputs: []f32,
    ) void {
        const shape: KitSkipNetwork.Shape = network.shape;
        const input_width: usize = shape.input_width;
        const output_width: usize = shape.output_width;
        const hidden: usize = shape.hidden_width;
        const depth: usize = shape.depth;
        const fits: bool = row_count <= room.most_rows and inputs.len >= row_count * input_width and
            out_outputs.len >= row_count * output_width;
        assertf(fits, @src(), "{d} rows in a room for {d}", .{ row_count, room.most_rows });
        const joined_stride: usize = Room.joinedStride(shape);
        const hidden_stride: usize = padded(hidden);
        const hidden_rows: []f32 = room.sums[0 .. row_count * hidden_stride];
        for (0..row_count) |row| {
            const input: []const f32 = inputs[row * input_width ..][0..input_width];
            @memcpy(room.joined[row * joined_stride + hidden ..][0..input_width], input);
        }
        network.layers[0].forward(row_count, inputs, input_width, hidden_rows);
        geluInPlace(hidden_rows);
        for (1..depth) |index| {
            const norm: []const f32 = network.norms[(index - 1) * 2 * hidden ..][0 .. 2 * hidden];
            for (0..row_count) |row| {
                const values: []const f32 = hidden_rows[row * hidden_stride ..][0..hidden];
                const scaled: []f32 = room.joined[row * joined_stride ..][0..hidden];
                normalise(values, shape.norm_epsilon, norm[0..hidden], norm[hidden..], scaled);
            }
            network.layers[index].forward(row_count, room.joined, joined_stride, hidden_rows);
            geluInPlace(hidden_rows);
        }
        for (0..row_count) |row| {
            const values: []const f32 = hidden_rows[row * hidden_stride ..][0..hidden];
            @memcpy(room.joined[row * joined_stride ..][0..hidden], values);
        }
        const last: *const HostLinear = &network.layers[depth];
        last.forward(row_count, room.joined, joined_stride, room.sums);
        for (0..row_count) |row| {
            const values: []const f32 = room.sums[row * last.padded_width ..][0..output_width];
            @memcpy(out_outputs[row * output_width ..][0..output_width], values);
        }
    }
};

/// A DECODER's NETWORK (`KitNetwork.initDense`, its hidden layers ELUs): of its outputs, the first ones alone where a
/// caller plays no more.
pub const HostNetwork = struct {
    input_width: usize,
    output_width: usize,
    layers: []HostLinear,

    /// The network whose layers are `widths` wide, its input first, its output last, and whose weights are `weights`: a
    /// layer after another, each its weights then its biases (`KitNetwork.initDense`). Its first `kept_outputs` outputs
    /// alone are computed.
    pub fn init(
        gpa: Allocator,
        widths: []const usize,
        weights: []const f32,
        kept_outputs: usize,
    ) Allocator.Error!HostNetwork {
        const layer_count: usize = widths.len - 1;
        const layers: []HostLinear = try gpa.alloc(HostLinear, layer_count);
        errdefer gpa.free(layers);
        var from: usize = 0;
        for (layers, widths[0..layer_count], widths[1..], 0..) |*layer, input_width, output_width, index| {
            errdefer for (layers[0..index]) |*made| {
                made.deinit(gpa);
            };
            const linear: []const f32 = weights[from..][0 .. (input_width + 1) * output_width];
            const is_last: bool = index + 1 == layer_count;
            layer.* = try HostLinear.init(gpa, linear, output_width, if (is_last) kept_outputs else output_width);
            from += linear.len;
        }
        assertf(from == weights.len, @src(), "{d} weights for a network of {d}", .{ weights.len, from });
        return .{ .input_width = widths[0], .output_width = kept_outputs, .layers = layers };
    }

    pub fn deinit(network: *HostNetwork, gpa: Allocator) void {
        for (network.layers) |*layer| {
            layer.deinit(gpa);
        }
        gpa.free(network.layers);
        network.* = undefined;
    }

    /// How many numbers a pass over `row_count` rows works in (`forward`'s `room`).
    pub fn roomNumbers(network: *const HostNetwork, row_count: usize) usize {
        return 2 * row_count * network.widest();
    }

    fn widest(network: *const HostNetwork) usize {
        var width: usize = 0;
        for (network.layers) |layer| {
            width = @max(width, layer.padded_width);
        }
        return width;
    }

    /// `row_count` rows of `inputs` through the network, into `out_outputs`: both packed, a row after another.
    pub fn forward(
        network: *const HostNetwork,
        row_count: usize,
        inputs: []const f32,
        room: []f32,
        out_outputs: []f32,
    ) void {
        const fits: bool = room.len >= network.roomNumbers(row_count);
        assertf(fits, @src(), "{d} rows in {d} numbers", .{ row_count, room.len });
        const half: usize = row_count * network.widest();
        var from: []const f32 = inputs;
        var stride: usize = network.input_width;
        for (network.layers, 0..) |*layer, index| {
            const to: []f32 = room[(index % 2) * half ..][0 .. row_count * layer.padded_width];
            layer.forward(row_count, from, stride, to);
            const is_last: bool = index + 1 == network.layers.len;
            if (!is_last) {
                eluInPlace(to);
            }
            from = to;
            stride = layer.padded_width;
        }
        for (0..row_count) |row| {
            const values: []const f32 = from[row * stride ..][0..network.output_width];
            @memcpy(out_outputs[row * network.output_width ..][0..network.output_width], values);
        }
    }
};

// ------------------------------------------------------------------------------------------------------------------
// TESTS
// ------------------------------------------------------------------------------------------------------------------

const Random = std.Random;
const testing_allocator = std.testing.allocator;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const report = @import("test_report.zig");
const native_os = @import("native_os.zig");

fn drawNormal(random: Random, spread: f32, out_numbers: []f32) void {
    for (out_numbers) |*number| {
        number.* = spread * random.floatNorm(f32);
    }
}

test "kit_host: the exponential, the GELU and the ELU are zimrmath's, 16 at once" {
    var values: [40 * panel_width]f32 = undefined;
    for (&values, 0..) |*value, index| {
        value.* = -16 + 0.05 * _f32(index);
    }
    var gelus: [values.len]f32 = values;
    geluInPlace(&gelus);
    var elus: [values.len]f32 = values;
    eluInPlace(&elus);
    for (values, gelus, elus) |value, gelu, elu| {
        try expectApproxEqAbs(zm.geluExact(value), gelu, 3e-6);
        try expectApproxEqAbs(zm.elu(value, 1), elu, 3e-7);
    }
    const far: Lanes = @splat(-1000);
    try expect(@reduce(.And, expBelowZero(far) == @as(Lanes, @splat(0))));
}

test "kit_host: a flow's network over many rows is the kit's own host pass, row by row" {
    // Widths that fill no panel, more inputs than go through one at a time, and every count of rows up to two blocks.
    const gpa: Allocator = testing_allocator;
    const shape: KitSkipNetwork.Shape = .{ .input_width = 301, .hidden_width = 40, .depth = 4, .output_width = 21 };
    var layout: kit_mlp.KitLayout = .{};
    const network: KitSkipNetwork = .reserve(&layout, shape, 1);
    const params: []f32 = try gpa.alloc(f32, network.parameter_count);
    defer gpa.free(params);
    var generator: Random.DefaultPrng = .init(5);
    const random: Random = generator.random();
    drawNormal(random, 0.2, params);
    var fast: HostSkipNetwork = try .init(gpa, shape, params);
    defer fast.deinit(gpa);
    const most_rows: usize = 2 * rows_together;
    var room: HostSkipNetwork.Room = try .init(gpa, shape, most_rows);
    defer room.deinit(gpa);
    var scratch: KitSkipNetwork.HostScratch = try .init(gpa, shape);
    defer scratch.deinit(gpa);
    const inputs: []f32 = try gpa.alloc(f32, most_rows * shape.input_width);
    defer gpa.free(inputs);
    drawNormal(random, 1, inputs);
    var outputs: [most_rows * shape.output_width]f32 = undefined;
    var most_apart: f32 = 0;
    var largest: f32 = 0;
    for (1..most_rows + 1) |row_count| {
        @memset(&outputs, 0);
        fast.forward(row_count, inputs, room, &outputs);
        for (0..row_count) |row| {
            var one: [shape.output_width]f32 = undefined;
            network.forwardHost(params, inputs[row * shape.input_width ..][0..shape.input_width], scratch, &one);
            for (one, outputs[row * shape.output_width ..][0..shape.output_width]) |kits, own| {
                most_apart = @max(most_apart, @abs(kits - own));
                largest = @max(largest, @abs(kits));
            }
        }
    }
    report.print("\n  a flow's network: {e:.2} apart at most, of numbers up to {d:.1}\n", .{ most_apart, largest });
    try expect(most_apart < 2e-5 and largest > 1);
}

test "kit_host: a decoder's network over many rows is its layers' arithmetic, its first outputs alone the same" {
    const gpa: Allocator = testing_allocator;
    const widths = [4]usize{ 23, 37, 33, 90 };
    var params: [24 * 37 + 38 * 33 + 34 * 90]f32 = undefined;
    var generator: Random.DefaultPrng = .init(6);
    const random: Random = generator.random();
    drawNormal(random, 0.25, &params);
    const row_count: usize = rows_together + 1;
    var inputs: [row_count * 23]f32 = undefined;
    drawNormal(random, 1, &inputs);
    var whole: HostNetwork = try .init(gpa, &widths, &params, 90);
    defer whole.deinit(gpa);
    var first_ones: HostNetwork = try .init(gpa, &widths, &params, 50);
    defer first_ones.deinit(gpa);
    const room: []f32 = try gpa.alloc(f32, whole.roomNumbers(row_count));
    defer gpa.free(room);
    var outputs: [row_count * 90]f32 = undefined;
    whole.forward(row_count, &inputs, room, &outputs);
    var first_outputs: [row_count * 50]f32 = undefined;
    first_ones.forward(row_count, &inputs, room, &first_outputs);
    for (0..row_count) |row| {
        // The layers one output at a time, in f64.
        var values: [90]f64 = undefined;
        for (inputs[row * 23 ..][0..23], values[0..23]) |input, *value| {
            value.* = input;
        }
        var weights: []const f32 = &params;
        for (widths[0..3], widths[1..]) |input_width, output_width| {
            const is_last: bool = output_width == 90;
            var next: [90]f64 = undefined;
            for (next[0..output_width], 0..) |*sum, output| {
                sum.* = weights[input_width * output_width + output];
                for (values[0..input_width], 0..) |value, input| {
                    sum.* += value * weights[input * output_width + output];
                }
                sum.* = if (is_last) sum.* else zm.elu(sum.*, 1);
            }
            values = next;
            weights = weights[(input_width + 1) * output_width ..];
        }
        for (values, outputs[row * 90 ..][0..90]) |value, own| {
            try expectApproxEqAbs(value, own, 2e-5);
        }
        try expectEqualSlices(f32, outputs[row * 90 ..][0..50], first_outputs[row * 50 ..][0..50]);
    }
}

test "kit_host: how long a look of the imaginer's flow takes, one row and many" {
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const shape: KitSkipNetwork.Shape = .{ .input_width = 472, .hidden_width = 1024, .depth = 10, .output_width = 128 };
    const params: []f32 = try gpa.alloc(f32, KitSkipNetwork.parameterCountOf(shape));
    defer gpa.free(params);
    var generator: Random.DefaultPrng = .init(5);
    const random: Random = generator.random();
    drawNormal(random, 0.03, params);
    var fast: HostSkipNetwork = try .init(gpa, shape, params);
    defer fast.deinit(gpa);
    const most_rows: usize = 32;
    var room: HostSkipNetwork.Room = try .init(gpa, shape, most_rows);
    defer room.deinit(gpa);
    const inputs: []f32 = try gpa.alloc(f32, most_rows * shape.input_width);
    defer gpa.free(inputs);
    drawNormal(random, 1, inputs);
    const outputs: []f32 = try gpa.alloc(f32, most_rows * shape.output_width);
    defer gpa.free(outputs);
    for ([_]usize{ 1, 6, 12, 32 }) |row_count| {
        const looks: usize = 8;
        const started_ms: f64 = native_os.monotonicMilliseconds();
        for (0..looks) |_| {
            fast.forward(row_count, inputs, room, outputs);
        }
        const look_ms: f64 = (native_os.monotonicMilliseconds() - started_ms) / _f64(looks);
        const row_ms: f64 = look_ms / _f64(row_count);
        report.print("  {d} rows: a look {d:.2} ms, {d:.3} a row\n", .{ row_count, look_ms, row_ms });
    }
}
