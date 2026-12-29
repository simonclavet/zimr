//! last_layer - LEARNING BY TRIAL WHERE ONLY A NETWORK's LAST LAYER LEARNS, on the processor
//!
//!     Tried       a round: what was felt, what chance did to each choice, and how much better that went
//!     LastLayer   the way to go, from what was tried lately, and one step of it
//!
//! A NETWORK THAT CAN DO A THING ALREADY makes of what it reads, layer by layer, what it feels: the numbers f before
//! its last layer, and a 1 after them. The last layer is a weighted sum of f for each number that it chooses. Whoever
//! acts by it does a little otherwise by chance: z, in parts of the chance's spread. Then somebody says how much better
//! that went than something else (`twin_critic.zig`), and the way to go is a mean over all that was tried:
//!
//!     slope  =  the mean of  f x z x (how much better it went)                     a weight for each f and each choice
//!
//! HOW FAR TO GO IS SAID IN WHAT HE DOES, and not in weights. A step moves what he chooses by d = f . step, in parts of
//! the spread too, and half the mean of d . d is how far he has changed: by how much less likely it has become, on
//! average, that he does what he would have done before (the Kullback-Leibler divergence). That is given
//! (`Settings.change`), and there is no learning rate.
//!
//! WHAT TO SPEND IT ON. Some of what he feels is loud, and a small weight on it moves him far. The slope alone says
//! nothing of that. The most is gained for the change along
//!
//!     (C + doubt) step  =  slope                                                   C the mean of f x f
//!
//! which is the natural gradient (Amari 1998; Kakade 2001). The doubt keeps the step off what he hardly ever feels,
//! where the slope is chance and nothing else.

const std = @import("std");
const zm = @import("zm");
const zn = @import("zn");
const twin_critic = @import("twin_critic.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const addProducts = twin_critic.addProducts;
const assertUnreachable = zm.assertUnreachable;
const assertf = zm.assertf;
const innerProduct = twin_critic.innerProduct;
const _f32 = zm._f32;
const _f64 = zm._f64;

const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqualSlices = std.testing.expectEqualSlices;
const testing_allocator = std.testing.allocator;
const testing_io = std.testing.io;

/// A ROUND, one row for each thing that was tried.
pub const Tried = struct {
    /// What was felt, the last number of each row always 1.
    feelings: []const f32,
    /// What chance did to each number that was chosen, in parts of its spread; 0 where it may do nothing.
    chances: []const f32,
    /// How much better it went than what it is compared with.
    better: []const f32,
};

pub const Settings = struct {
    /// How far one step changes him (this file's head).
    change: f32 = 1e-3,
    /// Over how many rounds the slope is a mean, about, the last ones counting the most; and C.
    slope_rounds: f32 = 10,
    feels_rounds: f32 = 100,
    /// C as if every number of f scattered by so much more: of `robot_walker`'s network the loudest direction scatters
    /// by 105, the tenth by 7, and most of them by less than 0.1.
    doubt: f32 = 15,
};

/// `times` of `from` added to `to`.
fn addTimes(to: []f32, from: []const f32, times: f32) void {
    for (to, from) |*number, more| {
        number.* += times * more;
    }
}

fn multiply(numbers: []f32, times: f32) void {
    for (numbers) |*number| {
        number.* *= times;
    }
}

/// THE WAY TO GO (this file's head), for a layer that makes `choices` numbers of `width`.
pub const LastLayer = struct {
    gpa: Allocator,
    settings: Settings,
    width: usize,
    choices: usize,
    /// WHAT WAS TRIED LATELY, sums in which the older counts less: the slope, `width` rows of `choices`; and C, with
    /// how many rows there are in it.
    slope: []f32,
    squares: []f32,
    squares_seen: f32 = 0,
    rounds: usize = 0,
    /// C and the doubt, as a triangle times itself turned over (Cholesky), when `settle` was called last.
    root: []f32,
    step: []f32,
    /// The round's chances, each times how much better it went.
    pushes: []f32,

    pub fn init(
        gpa: Allocator,
        width: usize,
        choices: usize,
        most_rows: usize,
        settings: Settings,
    ) !LastLayer {
        const slope: []f32 = try gpa.alloc(f32, width * choices);
        errdefer gpa.free(slope);
        const squares: []f32 = try gpa.alloc(f32, width * width);
        errdefer gpa.free(squares);
        const root: []f32 = try gpa.alloc(f32, width * width);
        errdefer gpa.free(root);
        const step: []f32 = try gpa.alloc(f32, width * choices);
        errdefer gpa.free(step);
        const pushes: []f32 = try gpa.alloc(f32, most_rows * choices);
        for ([_][]f32{ slope, squares, root, step }) |numbers| {
            @memset(numbers, 0);
        }
        return .{
            .gpa = gpa,
            .settings = settings,
            .width = width,
            .choices = choices,
            .slope = slope,
            .squares = squares,
            .root = root,
            .step = step,
            .pushes = pushes,
        };
    }

    pub fn deinit(layer: *LastLayer) void {
        for ([_][]f32{ layer.pushes, layer.step, layer.root, layer.squares, layer.slope }) |numbers| {
            layer.gpa.free(numbers);
        }
        layer.* = undefined;
    }

    /// HE IS SOMEBODY ELSE from here on: nothing of the way that he was going is true of him.
    pub fn forgetTheWay(layer: *LastLayer) void {
        @memset(layer.slope, 0);
    }

    /// A ROUND INTO WHAT WAS TRIED LATELY, in `parts` parts on `io`'s threads.
    pub fn learn(layer: *LastLayer, io: Io, tried: Tried, parts: usize) void {
        const rows: usize = tried.better.len;
        const fits: bool = tried.feelings.len == rows * layer.width and tried.chances.len == rows * layer.choices and
            rows * layer.choices <= layer.pushes.len;
        assertf(fits, @src(), "{d} rows of {d} felt and {d} chosen: {d} and {d} numbers, room for {d}", .{
            rows,
            layer.width,
            layer.choices,
            tried.feelings.len,
            tried.chances.len,
            layer.pushes.len,
        });
        for (tried.better, 0..) |better, row| {
            const chances: []const f32 = tried.chances[row * layer.choices ..][0..layer.choices];
            for (layer.pushes[row * layer.choices ..][0..layer.choices], chances) |*push, chance| {
                push.* = chance * better;
            }
        }
        var group: Io.Group = .init;
        for (0..parts) |part| {
            const from: usize = layer.width * part / parts;
            group.async(io, addRows, .{ layer, tried, from, layer.width * (part + 1) / parts });
        }
        group.await(io) catch |err| {
            assertUnreachable(@src(), "the learner's tasks were canceled: {s}", .{@errorName(err)});
        };
        layer.squares_seen = layer.squares_seen * keeps(layer.settings.feels_rounds) +
            _f32(layer.feltNow(tried).len / layer.width);
        layer.rounds += 1;
    }

    /// HOW MUCH BETTER HE GOES FOR THE LAST STEP, by a round's tries that it was not made from; it is asked before they
    /// are learned. Chance did with him what the step does, now more of it and now less, and d . z x (how much better
    /// that went) is on average what one more such step would bring him in each of the things that he does.
    pub fn worthOfStep(layer: *const LastLayer, io: Io, tried: Tried, parts: usize) f32 {
        const rows: usize = tried.better.len;
        var worths: [64]f64 = @splat(0);
        assertf(parts <= worths.len, @src(), "{d} parts, at most {d}", .{ parts, worths.len });
        var group: Io.Group = .init;
        for (worths[0..parts], 0..) |*worth, part| {
            group.async(io, addWorths, .{ layer, tried, rows * part / parts, rows * (part + 1) / parts, worth });
        }
        group.await(io) catch |err| {
            assertUnreachable(@src(), "the learner's tasks were canceled: {s}", .{@errorName(err)});
        };
        var sum: f64 = 0;
        for (worths) |worth| {
            sum += worth;
        }
        return _f32(sum / _f64(rows));
    }

    fn addWorths(
        layer: *const LastLayer,
        tried: Tried,
        from: usize,
        end: usize,
        worth: *f64,
    ) void {
        var sum: f64 = 0;
        for (from..end) |row| {
            const felt: []const f32 = tried.feelings[row * layer.width ..][0..layer.width];
            const chances: []const f32 = tried.chances[row * layer.choices ..][0..layer.choices];
            var along: f32 = 0;
            for (felt, 0..) |one, number| {
                along += one * innerProduct(layer.step[number * layer.choices ..][0..layer.choices], chances);
            }
            sum += _f64(along) * _f64(tried.better[row]);
        }
        worth.* = sum;
    }

    /// What a sum over the last `rounds` rounds, about, keeps of itself from one to the next.
    fn keeps(rounds: f32) f32 {
        return 1 - 1 / @max(rounds, 1);
    }

    /// THE ROWS OF A ROUND THAT C IS TOLD OF: an eighth of them, another one each time. What he feels changes slowly,
    /// and C is the longest of the sums.
    fn feltNow(layer: *const LastLayer, tried: Tried) []const f32 {
        const eighths: usize = 8;
        const rows: usize = tried.better.len;
        const eighth: usize = layer.rounds % eighths;
        const from: usize = rows * eighth / eighths;
        const end: usize = rows * (eighth + 1) / eighths;
        return tried.feelings[from * layer.width .. end * layer.width];
    }

    /// Rows `from` to `end` of the sums.
    fn addRows(layer: *LastLayer, tried: Tried, from: usize, end: usize) void {
        const width: usize = layer.width;
        const rows: usize = tried.better.len;
        const slope_kept: f32 = keeps(layer.settings.slope_rounds);
        for (layer.slope[from * layer.choices .. end * layer.choices]) |*sum| {
            sum.* *= slope_kept;
        }
        addProducts(layer.slope, tried.feelings, layer.pushes[0 .. rows * layer.choices], width, from, end);
        const squares_kept: f32 = keeps(layer.settings.feels_rounds);
        for (layer.squares[from * width .. end * width]) |*sum| {
            sum.* *= squares_kept;
        }
        const felt: []const f32 = layer.feltNow(tried);
        addProducts(layer.squares, felt, felt, width, from, end);
    }

    /// What he feels, as it is known by now, made ready for the steps (`root`).
    pub fn settle(layer: *LastLayer) void {
        const width: usize = layer.width;
        const each: f32 = 1 / @max(layer.squares_seen, 1);
        for (0..width) |row| {
            const own: []f32 = layer.root[row * width ..][0..width];
            const squares: []const f32 = layer.squares[row * width ..][0..width];
            for (0..row + 1) |column| {
                const other: []const f32 = layer.root[column * width ..][0..width];
                const left: f32 = each * squares[column] - innerProduct(own[0..column], other[0..column]);
                if (column < row) {
                    own[column] = left / other[column];
                } else {
                    own[row] = @sqrt(@max(left + layer.settings.doubt, 1.0e-6));
                }
            }
        }
    }

    /// ONE STEP along the way to go, into `step`. Returned: how far it changes him, `change` or, where there is no way
    /// to go, nothing.
    pub fn takeStep(layer: *LastLayer, change: f32) f32 {
        const width: usize = layer.width;
        const step: []f32 = layer.step;
        @memcpy(step, layer.slope);
        // (C + doubt) = root * root turned over: down through the one, and up through the other.
        for (0..width) |row| {
            const own: []f32 = layer.rowOf(row);
            const root: []const f32 = layer.root[row * width ..][0..width];
            for (0..row) |above| {
                addTimes(own, layer.rowOf(above), -root[above]);
            }
            multiply(own, 1 / root[row]);
        }
        var row: usize = width;
        while (row > 0) {
            row -= 1;
            const own: []f32 = layer.rowOf(row);
            const root: []const f32 = layer.root[row * width ..][0..width];
            multiply(own, 1 / root[row]);
            for (0..row) |above| {
                addTimes(layer.rowOf(above), own, -root[above]);
            }
        }
        // Half the mean of d . d is half of step . C step, and C step is the slope less the doubt times the step.
        var along: f64 = 0;
        var squares: f64 = 0;
        for (step, layer.slope) |number, slope| {
            along += _f64(number) * _f64(slope);
            squares += _f64(number) * _f64(number);
        }
        const changes: f64 = 0.5 * (along - _f64(layer.settings.doubt) * squares);
        const goes_somewhere: bool = changes > 1.0e-30;
        multiply(step, if (goes_somewhere) _f32(@sqrt(_f64(change) / changes)) else 0);
        return if (goes_somewhere) change else 0;
    }

    fn rowOf(layer: *LastLayer, row: usize) []f32 {
        return layer.step[row * layer.choices ..][0..layer.choices];
    }

    /// THE STEP TAKEN, on the weights of the layer: a row of them for each number that he feels, and in it the numbers
    /// that he chooses, for one decision after another. They all go the same way. `spreads`: the chance's, for each.
    pub fn addTo(layer: *const LastLayer, weights: []f32, spreads: []const f32) void {
        const outputs: usize = weights.len / layer.width;
        const fits: bool = weights.len == outputs * layer.width and outputs % layer.choices == 0 and
            spreads.len == layer.choices;
        assertf(fits, @src(), "{d} weights for {d} felt and {d} chosen, {d} spreads", .{
            weights.len,
            layer.width,
            layer.choices,
            spreads.len,
        });
        for (0..layer.width) |row| {
            const step: []const f32 = layer.step[row * layer.choices ..][0..layer.choices];
            const own: []f32 = weights[row * outputs ..][0..outputs];
            for (own, 0..) |*weight, output| {
                weight.* += spreads[output % layer.choices] * step[output % layer.choices];
            }
        }
    }
};

/// SOMEBODY TO TEST IT WITH: he feels two numbers and a 1, chooses two, in two decisions alike, and does best by what
/// `best` makes of what he feels.
const Beginner = struct {
    const rows: usize = 256;
    const best = [3][2]f32{ .{ 0.5, -0.2 }, .{ 0, 0.3 }, .{ -0.4, 0.1 } };
    const spreads = [2]f32{ 0.1, 0.2 };

    weights: [3][4]f32 = @splat(@splat(0)),
    feelings: [rows][3]f32 = undefined,
    chances: [rows][2]f32 = undefined,
    better: [rows]f32 = undefined,

    fn goodOf(does: [2]f32, felt: [3]f32) f32 {
        var good: f32 = 0;
        for (does, 0..) |choice, number| {
            var off: f32 = choice;
            for (felt, best) |one, weights| {
                off -= one * weights[number];
            }
            good -= off * off;
        }
        return good;
    }

    /// He tries something for each of `rows` things that he feels, and its opposite; what is better is half of what
    /// the two differ by.
    fn play(beginner: *Beginner, rng: zn.Rng) void {
        for (0..rows) |row| {
            const draw: u32 = @intCast(4 * row);
            const felt: [3]f32 = .{ 3 * rng.normal(f32, draw), 0.3 * rng.normal(f32, draw + 1), 1 };
            const chances = [2]f32{ rng.normal(f32, draw + 2), rng.normal(f32, draw + 3) };
            var does: [2][2]f32 = undefined;
            for ([2]f32{ 1, -1 }, &does) |side, *choices| {
                for (choices, 0..) |*choice, number| {
                    choice.* = side * spreads[number] * chances[number];
                    for (felt, beginner.weights) |one, weights| {
                        choice.* += one * weights[number];
                    }
                }
            }
            beginner.feelings[row] = felt;
            beginner.chances[row] = chances;
            beginner.better[row] = 0.5 * (goodOf(does[0], felt) - goodOf(does[1], felt));
        }
    }

    fn tried(beginner: *const Beginner) Tried {
        return .{
            .feelings = @ptrCast(&beginner.feelings),
            .chances = @ptrCast(&beginner.chances),
            .better = &beginner.better,
        };
    }
};

test "last_layer: whoever only hears how much better it went finds what is best, whoever adds it up" {
    var ends: [2][3][4]f32 = undefined;
    for ([2]usize{ 1, 3 }, &ends) |parts, *end| {
        var layer: LastLayer = try .init(testing_allocator, 3, 2, Beginner.rows, .{ .doubt = 0.01 });
        defer layer.deinit();
        var beginner: Beginner = .{};
        for (0..400) |round| {
            beginner.play(zn.Rng.init(5).split(@intCast(round)));
            layer.learn(testing_io, beginner.tried(), parts);
            layer.settle();
            const gone: f32 = _f32(round) / 400;
            _ = layer.takeStep(0.02 * (1 - gone) * (1 - gone));
            layer.addTo(@ptrCast(&beginner.weights), &Beginner.spreads);
        }
        end.* = beginner.weights;
        for (beginner.weights, Beginner.best) |weights, best| {
            for (weights, 0..) |weight, output| {
                try expectApproxEqAbs(best[output % 2], weight, 0.03);
            }
        }
    }
    try expectEqualSlices(f32, @ptrCast(&ends[0]), @ptrCast(&ends[1]));
}

test "last_layer: a step changes him by as much as it is told to, and goes where more is gained than along the slope" {
    var layer: LastLayer = try .init(testing_allocator, 3, 2, Beginner.rows, .{ .doubt = 0 });
    defer layer.deinit();
    // What is loud in what he feels he has nearly right already, and the slope speaks of little else.
    var beginner: Beginner = .{};
    beginner.weights[0] = .{ 0.4, -0.1, 0.4, -0.1 };
    beginner.play(zn.Rng.init(3));
    // C is told of an eighth of a round at a time: of all of it, in eight times.
    for (0..8) |_| {
        layer.settings.feels_rounds = 1.0e9;
        layer.settings.slope_rounds = 1.0e9;
        layer.learn(testing_io, beginner.tried(), 2);
    }
    layer.settle();
    try expectApproxEqAbs(0.05, layer.takeStep(0.05), 1.0e-6);
    var gains: [2]f32 = undefined;
    for (&gains, 0..) |*gain, along_the_slope| {
        var change: f32 = 0;
        gain.* = 0;
        for (beginner.feelings, beginner.chances, beginner.better) |felt, chances, better| {
            for (0..2) |number| {
                var moved: f32 = 0;
                for (felt, 0..) |one, row| {
                    const weights: []const f32 = if (along_the_slope == 1) layer.slope else layer.step;
                    moved += one * weights[2 * row + number];
                }
                change += 0.5 * moved * moved / Beginner.rows;
                gain.* += moved * chances[number] * better / Beginner.rows;
            }
        }
        if (along_the_slope == 0) {
            try expectApproxEqAbs(0.05, change, 1.0e-4);
            try expectApproxEqAbs(gain.*, layer.worthOfStep(testing_io, beginner.tried(), 3), 1.0e-5);
        }
        gain.* /= @sqrt(change);
    }
    try expect(gains[0] > 1.05 * gains[1]);
}
