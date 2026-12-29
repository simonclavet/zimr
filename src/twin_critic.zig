//! twin_critic - A CRITIC THAT LEARNS FROM THE DIFFERENCE BETWEEN TWO WHO BEGAN ALIKE
//!
//!     Played       a round of pairs: what each felt, what that was worth, and whether he fell
//!     TwinCritic   how much better off one of two is than the other, told from what the two feel
//!
//! WHOEVER LEARNS BY TRIAL has a critic, who says how well it will go from here on. How good one thing was that he did
//! is read off between its word before and its word after. A usual critic learns from all that ever happens, a run over
//! level ground and a stumble on a slope, and is right about those. What one deed changed is a small difference between
//! two of its words, and small differences are what it never learned (robotgpu_plan.md 4.37).
//!
//! HERE THE DIFFERENCE IS ALL THAT IS LEARNED. Two begin a stretch as one and the same, and from then on one does the
//! opposite of what chance has the other do (`robot_walker_practice`, "every moment twice"). Each feels something: the
//! numbers f that his network makes of what it reads, before its last layer. Then
//!
//!     x = (f of the first - f of the second) / 2  is how far apart the two are, and
//!     w . x                                       is the critic's word on how much better off the first is.
//!
//! And w is such that the word is borne out from one chunk to the next, x' being x one chunk later:
//!
//!     w . x  =  (what the first's chunk was worth - what the second's was) / 2  +  carries * w . x'
//!
//! in the least squares of all that was seen lately: "least squares temporal differences" (Bradtke and Barto 1996),
//! with a trace, so that what comes later speaks for what was felt before it (Boyan 2002). There is no rate to choose
//! and nothing to wait for: each round's pairs go into a few sums, and w is solved for.
//!
//! WHO FELL IS NOT THERE ANY MORE: f = 0. The last number of f is 1 for everybody who is there. So after a fall x is
//! half of what the other feels, and the word on it half of what his life is worth.

const std = @import("std");
const zm = @import("zm");
const zn = @import("zn");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const Tensor = zn.Tensor;
const assertUnreachable = zm.assertUnreachable;
const assertf = zm.assertf;
const _f32 = zm._f32;
const _f64 = zm._f64;

const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const testing_allocator = std.testing.allocator;

/// A ROUND OF PAIRS, chunk after chunk of every stretch: a table of `chunks` times `stretches` rows. Stretches 2i and
/// 2i + 1 began as one and the same.
pub const Played = struct {
    stretches: usize,
    chunks: usize,
    /// What each felt when he was asked: as many numbers a row as the critic knows of, the last of them always 1; and
    /// one chunk's rows more, for where the stretches ended.
    feelings: []const f32,
    /// What each chunk was worth, and how much of what comes after it counts; that is 0 where he fell.
    scores: []const f32,
    carries: []const f32,
};

pub const Settings = struct {
    /// How many rounds back it remembers, about. He changes, and so does what comes of what he does.
    remembers_rounds: f32 = 300,
    /// How much a surprise speaks for what was felt a chunk before it (the trace).
    fades: f32 = 0.7,
    /// ITS DOUBT: as if it had seen so many chunks more in which all that was felt came to nothing. Little seen says
    /// little, and what he never feels says nothing.
    doubts: f32 = 10_000,
};

/// That a life is worth something is no opinion: hardly any doubt about the number that says that he is there.
const doubts_of_life: f32 = 40;

/// TO NUMBER (i, j) OF `sums`, for each i from `from` to `end` and every j: the i-th number of a row of `left` times
/// the j-th of the same row of `right`, for all the rows. A row of `left` has `left_width` numbers. Threads that share
/// the work each take an i of their own.
pub fn addProducts(
    sums: []f32,
    left: []const f32,
    right: []const f32,
    left_width: usize,
    from: usize,
    end: usize,
) void {
    const right_width: usize = sums.len / left_width;
    const rows: usize = left.len / left_width;
    // Four rows at a time, which stay near the processor while all the sums go over them.
    var first: usize = 0;
    while (first < rows) : (first += 4) {
        const count: usize = @min(rows - first, 4);
        var others: [4][]const f32 = undefined;
        for (&others, 0..) |*other, index| {
            // Where there are fewer than four, the last one again, and nought of it.
            other.* = right[(first + @min(index, count - 1)) * right_width ..][0..right_width];
        }
        for (from..end) |number| {
            var four: [4]f32 = @splat(0);
            for (four[0..count], first..) |*own, row| {
                own.* = left[row * left_width + number];
            }
            const to: []f32 = sums[number * right_width ..][0..right_width];
            for (to, others[0], others[1], others[2], others[3]) |*sum, other_0, other_1, other_2, other_3| {
                const two: f32 = four[0] * other_0 + four[1] * other_1;
                sum.* += two + (four[2] * other_2 + four[3] * other_3);
            }
        }
    }
}

pub fn innerProduct(a: []const f32, b: []const f32) f32 {
    // Four of the processor's registers at once: one sum alone would wait for itself.
    const lanes: usize = 32;
    var sums: @Vector(lanes, f32) = @splat(0);
    var at: usize = 0;
    while (at + lanes <= a.len) : (at += lanes) {
        const own: @Vector(lanes, f32) = a[at..][0..lanes].*;
        const other: @Vector(lanes, f32) = b[at..][0..lanes].*;
        sums += own * other;
    }
    var sum: f32 = @reduce(.Add, sums);
    while (at < a.len) : (at += 1) {
        sum += a[at] * b[at];
    }
    return sum;
}

/// HOW MUCH BETTER OFF ONE OF TWO IS (this file's head).
pub const TwinCritic = struct {
    gpa: Allocator,
    settings: Settings,
    /// How many numbers one feels, the last of them that he is there.
    width: usize,
    pairs: usize,
    chunks: usize,
    /// w.
    weights: []f32,
    /// WHAT WAS SEEN LATELY, the older the less: `products` * w = `outcomes`, but for the doubts. And the squares of
    /// each number of x, and how many x there were.
    products: []f32,
    outcomes: []f32,
    squares: []f32,
    seen: f32 = 0,
    /// A ROUND's ROWS, for each pair and each chunk but the first: the trace of x, x less what counts of the next one,
    /// and what the chunk was worth to the one more than to the other, halved.
    traces: []f32,
    steps: []f32,
    gains: []f32,
    /// Its word on each of the round's rows: what he who feels so has before him, but for a number that is the same for
    /// all who are there.
    words: []f32,

    pub fn init(
        gpa: Allocator,
        width: usize,
        pairs: usize,
        chunks: usize,
        settings: Settings,
    ) !TwinCritic {
        // In a stretch's first chunk the two are alike, and nothing can be learned from that.
        const rows: usize = pairs * (chunks - 1);
        const words: usize = 2 * pairs * (chunks + 1);
        const sizes = [_]usize{ width, width * width, width, width, rows * width, rows * width, rows, words };
        var total: usize = 0;
        for (sizes) |size| {
            total += size;
        }
        const all: []f32 = try gpa.alloc(f32, total);
        @memset(all, 0);
        var parts: [sizes.len][]f32 = undefined;
        var at: usize = 0;
        for (&parts, sizes) |*part, size| {
            part.* = all[at..][0..size];
            at += size;
        }
        return .{
            .gpa = gpa,
            .settings = settings,
            .width = width,
            .pairs = pairs,
            .chunks = chunks,
            .weights = parts[0],
            .products = parts[1],
            .outcomes = parts[2],
            .squares = parts[3],
            .traces = parts[4],
            .steps = parts[5],
            .gains = parts[6],
            .words = parts[7],
        };
    }

    pub fn deinit(critic: *TwinCritic) void {
        // The first of the parts of one block (`init`).
        const total: usize = critic.weights.len + critic.products.len + critic.outcomes.len + critic.squares.len +
            critic.traces.len + critic.steps.len + critic.gains.len + critic.words.len;
        critic.gpa.free(critic.weights.ptr[0..total]);
        critic.* = undefined;
    }

    fn assertFits(critic: *const TwinCritic, played: Played) void {
        const rows: usize = played.stretches * played.chunks;
        const fits: bool = played.stretches == 2 * critic.pairs and played.chunks == critic.chunks and
            played.feelings.len == (rows + played.stretches) * critic.width and
            played.scores.len == rows and played.carries.len == rows;
        assertf(fits, @src(), "{d} stretches of {d} chunks, {d} felt: the critic is for {d} pairs of {d}, {d}", .{
            played.stretches,
            played.chunks,
            played.feelings.len,
            critic.pairs,
            critic.chunks,
            critic.width,
        });
    }

    fn feltIn(critic: *const TwinCritic, played: Played, row: usize) []const f32 {
        return played.feelings[row * critic.width ..][0..critic.width];
    }

    /// The chunk of `stretch` in which he fell for the first time; as many as there are, where he did not. What comes
    /// after it in the table is another life.
    fn fellIn(played: Played, stretch: usize) usize {
        for (0..played.chunks) |chunk| {
            if (played.carries[chunk * played.stretches + stretch] == 0) {
                return chunk;
            }
        }
        return played.chunks;
    }

    /// WHAT EACH DEED WAS WORTH, into `better`, a number for every row of the round: by how much what the one of a pair
    /// did went better than what the other did in the same chunk, half of it for the one and as much less for the
    /// other. What only shows a chunk later counts by `fades`, two chunks later by its square, and the critic's word on
    /// it by as much more (generalised advantage estimation, Schulman 2015). Once one of them has fallen they do
    /// nothing any more that could be compared: 0.
    ///
    /// Returned: how much of what became of the pairs the critic had foretold; 1 is all of it.
    pub fn judge(
        critic: *const TwinCritic,
        played: Played,
        fades: f32,
        better: []f32,
    ) f32 {
        critic.assertFits(played);
        const stretches: usize = played.stretches;
        for (critic.words, 0..) |*word, row| {
            word.* = innerProduct(critic.weights, critic.feltIn(played, row));
        }
        var came_squares: f64 = 0;
        var missed_squares: f64 = 0;
        for (0..critic.pairs) |pair| {
            const fell_in = [2]usize{ fellIn(played, 2 * pair), fellIn(played, 2 * pair + 1) };
            const last_together: usize = @min(fell_in[0], fell_in[1]);
            var later: f32 = 0;
            var came: f32 = 0;
            var chunk: usize = played.chunks;
            while (chunk > 0) {
                chunk -= 1;
                var gain: f32 = 0;
                var word: f32 = 0;
                var next_word: f32 = 0;
                var counts: f32 = 0;
                for (fell_in, 0..) |fell, side| {
                    if (chunk > fell) {
                        continue;
                    }
                    const row: usize = chunk * stretches + 2 * pair + side;
                    const share: f32 = if (side == 0) 0.5 else -0.5;
                    const carries: f32 = played.carries[row];
                    gain += share * played.scores[row];
                    word += share * critic.words[row];
                    next_word += share * carries * critic.words[row + stretches];
                    counts = @max(counts, carries);
                }
                if (chunk + 1 == played.chunks) {
                    came = next_word / @max(counts, 1.0e-6);
                }
                came = gain + counts * came;
                later = gain + next_word - word + counts * fades * later;
                const are_there: bool = chunk <= last_together;
                const first: usize = chunk * stretches + 2 * pair;
                better[first] = if (are_there) later else 0;
                better[first + 1] = -better[first];
                if (are_there and chunk > 0) {
                    came_squares += _f64(came * came);
                    missed_squares += _f64((came - word) * (came - word));
                }
            }
        }
        return _f32(1 - missed_squares / @max(came_squares, 1.0e-30));
    }

    /// A ROUND INTO WHAT WAS SEEN, in `parts` parts on `io`'s threads. What it teaches shows once `settle` was called.
    pub fn learn(critic: *TwinCritic, io: Io, played: Played, parts: usize) void {
        critic.assertFits(played);
        var laying: Io.Group = .init;
        for (0..parts) |part| {
            const from: usize = critic.pairs * part / parts;
            laying.async(io, layPairs, .{ critic, played, from, critic.pairs * (part + 1) / parts });
        }
        laying.await(io) catch |err| {
            assertUnreachable(@src(), "the critic's tasks were canceled: {s}", .{@errorName(err)});
        };
        var adding: Io.Group = .init;
        for (0..parts) |part| {
            adding.async(io, addRows, .{ critic, critic.width * part / parts, critic.width * (part + 1) / parts });
        }
        adding.await(io) catch |err| {
            assertUnreachable(@src(), "the critic's tasks were canceled: {s}", .{@errorName(err)});
        };
        critic.seen = critic.seen * critic.keeps() + _f32(critic.gains.len);
    }

    /// How much of what was seen it still knows a round later.
    fn keeps(critic: *const TwinCritic) f32 {
        return 1 - 1 / @max(critic.settings.remembers_rounds, 1);
    }

    /// Pairs `from` to `end` of a round into the critic's rows.
    fn layPairs(critic: *TwinCritic, played: Played, from: usize, end: usize) void {
        const stretches: usize = played.stretches;
        const width: usize = critic.width;
        for (from..end) |pair| {
            const fell_in = [2]usize{ fellIn(played, 2 * pair), fellIn(played, 2 * pair + 1) };
            const first_row: usize = pair * (played.chunks - 1);
            var counted: f32 = 0;
            for (1..played.chunks) |chunk| {
                const at: usize = first_row + chunk - 1;
                const trace: []f32 = critic.traces[at * width ..][0..width];
                const step: []f32 = critic.steps[at * width ..][0..width];
                if (chunk == 1) {
                    @memset(trace, 0);
                } else {
                    const former: []const f32 = critic.traces[(at - 1) * width ..][0..width];
                    for (trace, former) |*number, before| {
                        number.* = critic.settings.fades * counted * before;
                    }
                }
                @memset(step, 0);
                var gain: f32 = 0;
                counted = 0;
                for (fell_in, 0..) |fell, side| {
                    if (chunk > fell) {
                        continue;
                    }
                    const row: usize = chunk * stretches + 2 * pair + side;
                    const share: f32 = if (side == 0) 0.5 else -0.5;
                    const carries: f32 = played.carries[row];
                    const now: []const f32 = critic.feltIn(played, row);
                    const next: []const f32 = critic.feltIn(played, row + stretches);
                    for (trace, step, now, next) |*number, *left, felt, felt_next| {
                        number.* += share * felt;
                        left.* += share * (felt - carries * felt_next);
                    }
                    gain += share * played.scores[row];
                    counted = @max(counted, carries);
                }
                critic.gains[at] = gain;
            }
        }
    }

    /// The round's rows into rows `from` to `end` of what was seen.
    fn addRows(critic: *TwinCritic, from: usize, end: usize) void {
        const width: usize = critic.width;
        const kept: f32 = critic.keeps();
        for (critic.products[from * width .. end * width]) |*sum| {
            sum.* *= kept;
        }
        for (critic.outcomes[from..end], critic.squares[from..end], from..) |*outcome, *square, number| {
            var outcome_sum: f32 = 0;
            var square_sum: f32 = 0;
            for (critic.gains, 0..) |gain, row| {
                const felt: f32 = critic.traces[row * width + number];
                outcome_sum += felt * gain;
                square_sum += felt * felt;
            }
            outcome.* = outcome.* * kept + outcome_sum;
            square.* = square.* * kept + square_sum;
        }
        addProducts(critic.products, critic.traces, critic.steps, width, from, end);
    }

    /// ITS WORD, from all that was seen lately: w solved for. It stays as it was where that has no answer.
    pub fn settle(critic: *TwinCritic) !void {
        if (critic.seen == 0) {
            return;
        }
        const gpa: Allocator = critic.gpa;
        const width: usize = critic.width;
        const matrix: []f64 = try gpa.alloc(f64, width * width);
        defer gpa.free(matrix);
        const solution: []f64 = try gpa.alloc(f64, width);
        defer gpa.free(solution);
        const pivots: []usize = try gpa.alloc(usize, width);
        defer gpa.free(pivots);
        for (matrix, critic.products) |*number, product| {
            number.* = _f64(product);
        }
        var square_sum: f64 = 0;
        for (critic.squares) |square| {
            square_sum += _f64(square);
        }
        // For a number that nobody ever felt otherwise than the other: enough to say 0 of it.
        const least: f64 = 1.0e-6 * square_sum / _f64(width) + 1.0e-30;
        for (critic.squares, 0..) |square, number| {
            const doubts: f32 = if (number + 1 == width) doubts_of_life else critic.settings.doubts;
            matrix[number * width + number] += _f64(doubts * square / critic.seen) + least;
        }
        for (solution, critic.outcomes) |*number, outcome| {
            number.* = _f64(outcome);
        }
        const products: Tensor(f64) = try .fromSlice(matrix, &.{ width, width });
        const answer: Tensor(f64) = try .fromSlice(solution, &.{ width, 1 });
        zn.solve(f64, products, answer, pivots) catch |err| switch (err) {
            error.DomainError => return,
            else => return err,
        };
        for (critic.weights, solution) |*weight, number| {
            weight.* = _f32(number);
        }
    }
};

/// A SMALL WORLD to test it in. Whoever lives there feels two numbers, which shrink from chunk to chunk and which
/// chance pushes, and that he is there; a chunk is worth 1 and what `prices` makes of the two; and one in ten falls.
const LineWorld = struct {
    const pairs: usize = 64;
    const chunks: usize = 8;
    const stretches: usize = 2 * pairs;
    const shrinks = [2]f32{ 0.9, 0.5 };
    const prices = [2]f32{ 0.3, -1 };
    const carries_on: f32 = 0.9;
    const falls: f32 = 0.1;

    feelings: [(chunks + 1) * stretches][3]f32 = undefined,
    scores: [chunks * stretches]f32 = undefined,
    carries: [chunks * stretches]f32 = undefined,

    fn play(world: *LineWorld, rng: zn.Rng) void {
        var draw: u32 = 0;
        for (0..pairs) |pair| {
            const both: [3]f32 = .{ rng.normal(f32, draw), rng.normal(f32, draw + 1), 1 };
            draw += 2;
            world.feelings[2 * pair] = both;
            world.feelings[2 * pair + 1] = both;
            for (0..chunks) |chunk| {
                const push = [2]f32{ rng.normal(f32, draw), rng.normal(f32, draw + 1) };
                draw += 2;
                for ([2]f32{ 1, -1 }, 0..) |way, side| {
                    const row: usize = chunk * stretches + 2 * pair + side;
                    const felt: [3]f32 = world.feelings[row];
                    world.scores[row] = 1 + prices[0] * felt[0] + prices[1] * felt[1];
                    world.carries[row] = if (rng.unitFloat(f32, draw) < falls) 0 else carries_on;
                    draw += 1;
                    const later: *[3]f32 = &world.feelings[row + stretches];
                    for (later[0..2], felt[0..2], shrinks, push) |*then, now, shrink, pushed| {
                        then.* = shrink * now + 0.3 * way * pushed;
                    }
                    later[2] = 1;
                }
            }
        }
    }

    fn played(world: *const LineWorld) Played {
        return .{
            .stretches = stretches,
            .chunks = chunks,
            .feelings = @ptrCast(&world.feelings),
            .scores = &world.scores,
            .carries = &world.carries,
        };
    }
};

test "twin_critic: in a world of lines its word is what a feeling is worth there, and what a life is" {
    var critic: TwinCritic = try .init(testing_allocator, 3, LineWorld.pairs, LineWorld.chunks, .{ .doubts = 1 });
    defer critic.deinit();
    var world: LineWorld = .{};
    const rng: zn.Rng = .init(7);
    for (0..60) |round| {
        world.play(rng.split(@intCast(round)));
        critic.learn(std.testing.io, world.played(), 2);
    }
    try critic.settle();
    // What a chunk is worth, and all the chunks after it as far as they count and he is still there: a sum of powers.
    const goes_on: f32 = LineWorld.carries_on * (1 - LineWorld.falls);
    for (critic.weights[0..2], LineWorld.prices, LineWorld.shrinks) |weight, price, shrinks| {
        try expectApproxEqAbs(price / (1 - goes_on * shrinks), weight, 0.08);
    }
    try expectApproxEqAbs(1 / (1 - goes_on), critic.weights[2], 0.3);
    // It foretells a part of what becomes of a pair: the rest are pushes and falls to come.
    var better: [LineWorld.chunks * LineWorld.stretches]f32 = undefined;
    const foretold: f32 = critic.judge(world.played(), 0.5, &better);
    try expect(foretold > 0.02 and foretold < 0.9);
}

test "twin_critic: it knows the same whoever adds it up" {
    var alone: TwinCritic = try .init(testing_allocator, 3, LineWorld.pairs, LineWorld.chunks, .{});
    defer alone.deinit();
    var together: TwinCritic = try .init(testing_allocator, 3, LineWorld.pairs, LineWorld.chunks, .{});
    defer together.deinit();
    var world: LineWorld = .{};
    for (0..3) |round| {
        world.play(zn.Rng.init(11).split(@intCast(round)));
        alone.learn(std.testing.io, world.played(), 1);
        together.learn(std.testing.io, world.played(), 3);
    }
    try expectEqual(alone.seen, together.seen);
    try expectEqualSlices(f32, alone.products, together.products);
    try expectEqualSlices(f32, alone.outcomes, together.outcomes);
    try expectEqualSlices(f32, alone.squares, together.squares);
}

test "twin_critic: how much better one of a pair did - against sums done by hand" {
    var critic: TwinCritic = try .init(testing_allocator, 2, 1, 3, .{});
    defer critic.deinit();
    @memcpy(critic.weights, &[_]f32{ 2, 10 });
    const feelings = [_]f32{ 5, 1, 5, 1, 3, 1, 1, 1, 2, 1, -2, 1, 1, 1, 1, 1 };
    const scores = [_]f32{ 1, 0, 2, 1, 0, 4 };
    var carries: [6]f32 = @splat(0.9);
    const played: Played = .{
        .stretches = 2,
        .chunks = 3,
        .feelings = &feelings,
        .scores = &scores,
        .carries = &carries,
    };
    var better: [6]f32 = undefined;
    // Both stay. Halved, they feel 0, 1, 2 and then 0 apart, and the word on that is twice as much.
    _ = critic.judge(played, 0.5, &better);
    const third: f32 = -2 + 0.9 * 0 - 4;
    const second: f32 = 0.5 + 0.9 * 4 - 2 + 0.9 * 0.5 * third;
    const first: f32 = 0.5 + 0.9 * 2 - 0 + 0.9 * 0.5 * second;
    for ([_]f32{ first, -first, second, -second, third, -third }, better) |want, got| {
        try expectApproxEqAbs(want, got, 1.0e-5);
    }
    // The second falls in the middle chunk: what counts for the first from there on is half of his life. In the last
    // chunk there is nobody to compare him with.
    carries[3] = 0;
    _ = critic.judge(played, 0.5, &better);
    const alone: f32 = 0 + 0.9 * 0.5 * (10 + 2 * 1) - 0.5 * (10 + 2 * 2);
    const fell: f32 = 0.5 + 0.9 * 0.5 * (10 + 2 * 2) - 2 + 0.9 * 0.5 * alone;
    const before: f32 = 0.5 + 0.9 * 2 - 0 + 0.9 * 0.5 * fell;
    for ([_]f32{ before, -before, fell, -fell, 0, 0 }, better) |want, got| {
        try expectApproxEqAbs(want, got, 1.0e-5);
    }
}
