//! kit_ppo's checks, on the kernels' twin on the processor: the policy's gradient is the clipped loss's own slope, and
//! what it is for - to find by trial what goes better - works. Kept apart from `kit_ppo.zig` for the reason that
//! `kit_mlp_tests.zig` gives.

const std = @import("std");
const zm = @import("zm");
const compute_host = @import("compute_host.zig");
const kit_ppo = @import("kit_ppo.zig");
const report = @import("test_report.zig");
const zn_mlp = @import("gpu/zn_mlp.zig");

const Allocator = std.mem.Allocator;
const Host = compute_host.Compute(zn_mlp);
const Learner = kit_ppo.KitPpo(zn_mlp);
const Random = std.Random;
const _f32 = zm._f32;
const _f64 = zm._f64;
const clamp = zm.clamp;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectApproxEqRel = std.testing.expectApproxEqRel;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

/// A small learner's shape: a row of five numbers for the policy, two more before them for the critic alone.
fn smallShape(most_rows: u32, batch_rows: u32) kit_ppo.Shape {
    return .{
        .told_width = 2,
        .policy_width = 5,
        .policy_hidden = &.{ 16, 16 },
        .choice_width = 3,
        .critic_hidden = &.{ 16, 16 },
        .most_rows = most_rows,
        .most_answers = most_rows,
        .batch_rows = batch_rows,
    };
}

/// The same with a choice for two decisions of three numbers each, chance alike in both.
fn heldShape(most_rows: u32, batch_rows: u32) kit_ppo.Shape {
    var shape: kit_ppo.Shape = smallShape(most_rows, batch_rows);
    shape.choice_width = 6;
    shape.decisions = 2;
    return shape;
}

/// `means` changed by chance into `choices`: number for number, alike in every decision.
fn changeByChance(
    random: Random,
    means: []const f32,
    spreads: []const f32,
    choices: []f32,
) void {
    @memcpy(choices, means);
    for (spreads, 0..) |spread, number| {
        const drawn: f32 = spread * random.floatNorm(f32);
        var at: usize = number;
        while (at < choices.len) : (at += spreads.len) {
            choices[at] += drawn;
        }
    }
}

/// The policy's weights as they begin: small numbers, W then b for each layer.
fn drawWeights(random: Random, shape: kit_ppo.Shape, gpa: Allocator) ![]f32 {
    const widths = [_]u32{
        shape.policy_width,
        shape.policy_hidden[0],
        shape.policy_hidden[1],
        shape.choice_width,
    };
    var count: usize = 0;
    for (widths[0..3], widths[1..4]) |in_width, out_width| {
        count += in_width * out_width + out_width;
    }
    const weights: []f32 = try gpa.alloc(f32, count);
    for (weights) |*weight| {
        weight.* = 0.3 * random.floatNorm(f32);
    }
    return weights;
}

/// THE CLIPPED LOSS IN PLAIN ZIG (Schulman 2017, equation 7), less for a better policy: over the rows, minus the mean
/// of the smaller of ratio x advantage and the ratio held to its clip x advantage.
fn clippedLoss(
    learner: *const Learner,
    weights: []const f32,
    rows: []const f32,
    answers: kit_ppo.Answers,
    spreads: []const f32,
    clip: f32,
) f32 {
    const shape: kit_ppo.Shape = learner.shape;
    var scratch: [64]f32 = undefined;
    var all_means: [6]f32 = undefined;
    const means: []f32 = all_means[0..shape.choice_width];
    var sum: f64 = 0;
    for (answers.log_probabilities, answers.advantages, 0..) |log_probability, advantage, row| {
        const inputs: []const f32 = rows[row * shape.rowWidth() ..][shape.told_width..shape.rowWidth()];
        learner.policy.forwardHost(weights, inputs, &scratch, means);
        const choices: []const f32 = answers.choices[row * shape.choice_width ..][0..shape.choice_width];
        const ratio: f32 = @exp(kit_ppo.logProbability(means, spreads, choices) - log_probability);
        sum -= @min(ratio * advantage, clamp(ratio, 1 - clip, 1 + clip) * advantage);
    }
    return @floatCast(sum / _f64(answers.advantages.len));
}

/// The gradients of a learner of `shape`, on rows drawn by chance, against the slopes of `clippedLoss` and of the
/// critic's error.
fn checkSlopes(shape: kit_ppo.Shape, spreads: []const f32) !void {
    const gpa: Allocator = testing_allocator;
    var generator: Random.DefaultPrng = .init(7);
    const random: Random = generator.random();
    const row_count: u32 = 32;
    const width: usize = shape.choice_width;
    const weights: []f32 = try drawWeights(random, shape, gpa);
    defer gpa.free(weights);
    var host: Host = .initCpu();
    const learner: *Learner = try .init(gpa, &host, shape, weights, 1e-3, 3);
    defer learner.deinit();
    learner.setSpreads(spreads);

    var rows: [row_count * 7]f32 = undefined;
    for (&rows) |*number| {
        number.* = random.floatNorm(f32);
    }
    // What was done is what another policy would have done, so that some of it is past the clip and some is not.
    var all_choices: [row_count * 6]f32 = undefined;
    const choices: []f32 = all_choices[0 .. row_count * width];
    var log_probabilities: [row_count]f32 = undefined;
    var advantages: [row_count]f32 = undefined;
    var returns: [row_count]f32 = undefined;
    var scratch: [64]f32 = undefined;
    for (&log_probabilities, &advantages, &returns, 0..) |*log_probability, *advantage, *came, row| {
        var all_means: [6]f32 = undefined;
        const means: []f32 = all_means[0..width];
        learner.policy.forwardHost(weights, rows[row * 7 ..][2..7], &scratch, means);
        const chosen: []f32 = choices[row * width ..][0..width];
        changeByChance(random, means, spreads, chosen);
        for (means) |*mean| {
            mean.* += 0.1 * random.floatNorm(f32);
        }
        log_probability.* = kit_ppo.logProbability(means, spreads, chosen);
        advantage.* = random.floatNorm(f32);
        came.* = random.floatNorm(f32);
    }
    const answers: kit_ppo.Answers = .{
        .choices = choices,
        .log_probabilities = &log_probabilities,
        .advantages = &advantages,
        .returns = &returns,
    };
    const settings: kit_ppo.Settings = .{ .clip = 0.2 };
    learner.load(&rows);
    learner.loadAnswers(answers);
    host.beginRecording();
    learner.gatherBatch(0);
    learner.policyGradient(settings);
    learner.criticGradient();
    host.submitRecording();
    const gradients: []f32 = try gpa.alloc(f32, learner.layout.params_floats);
    defer gpa.free(gradients);
    var request: Host.RangeRequest(.grads) = try host.requestRange(gpa, .grads, 0, learner.layout.params_floats);
    request.wait(gradients);

    // Each weight a little up and a little down: the loss's own slope there. Where a row crosses the clip on the way
    // the slope has a corner, so a few may differ.
    const step: f32 = 2e-3;
    var largest: f32 = 0;
    var off: u32 = 0;
    for (weights, gradients[0..weights.len]) |*weight, gradient| {
        const was: f32 = weight.*;
        weight.* = was + step;
        const above: f32 = clippedLoss(learner, weights, &rows, answers, spreads, settings.clip);
        weight.* = was - step;
        const below: f32 = clippedLoss(learner, weights, &rows, answers, spreads, settings.clip);
        weight.* = was;
        const slope: f32 = (above - below) / (2 * step);
        largest = @max(largest, @abs(gradient));
        off += @intFromBool(@abs(slope - gradient) > 0.004 + 0.03 * @abs(gradient));
    }
    errdefer report.print("\n  {d} of {d} weights off, the largest slope {d}\n", .{ off, weights.len, largest });
    try expect(largest > 0.05);
    try expect(off * 50 < weights.len);

    // The critic's last bias moves every value alike: its slope is twice the mean error.
    var values: [row_count]f32 = undefined;
    try learner.valuesInto(&values);
    var error_sum: f32 = 0;
    for (values, returns) |value, came| {
        error_sum += value - came;
    }
    const last_bias: usize = learner.critic.paramsEnd() - 1;
    try expect(@abs(gradients[last_bias] - 2 * error_sum / _f32(values.len)) < 1e-4);
}

test "kit_ppo: the policy's gradient is the clipped loss's slope at every weight, the critic's its error's" {
    const row_count: u32 = 32;
    try checkSlopes(smallShape(row_count, row_count), &.{ 0.5, 0.3, 0.8 });
    // Chance alike in both of a choice's decisions, and none in the middle number.
    try checkSlopes(heldShape(row_count, row_count), &.{ 0.5, 0, 0.8 });
}

test "kit_ppo: a policy that only hears how well it went finds what is wanted, and the critic what to expect" {
    // What is wanted is a bent function of the row. Nobody tells the policy: it hears that a choice was worth 1, less
    // the squares of what it was off by.
    const gpa: Allocator = testing_allocator;
    var generator: Random.DefaultPrng = .init(11);
    const random: Random = generator.random();
    const row_count: u32 = 256;
    // Read as well, and not answered: there the learner measures how far it has gone.
    const unanswered_count: u32 = 64;
    const shape: kit_ppo.Shape = smallShape(row_count + unanswered_count, 64);
    const weights: []f32 = try drawWeights(random, shape, gpa);
    defer gpa.free(weights);
    var host: Host = .initCpu();
    const learner: *Learner = try .init(gpa, &host, shape, weights, 1e-3, 5);
    defer learner.deinit();
    const spreads = [3]f32{ 0.3, 0.3, 0.3 };
    learner.setSpreads(&spreads);
    var rows: [(row_count + unanswered_count) * 7]f32 = undefined;
    var choices: [row_count * 3]f32 = undefined;
    var log_probabilities: [row_count]f32 = undefined;
    var advantages: [row_count]f32 = undefined;
    var returns: [row_count]f32 = undefined;
    var values: [row_count]f32 = undefined;
    var scratch: [64]f32 = undefined;
    const settings: kit_ppo.Settings = .{ .epochs = 4, .most_change = 0.02, .most_rate = 3e-3, .critic_rate = 3e-3 };
    var first_off: f32 = 0;
    var last_off: f32 = 0;
    var last_studied: kit_ppo.Studied = .{};
    const rounds: usize = 60;
    for (0..rounds) |round| {
        try learner.policyInto(weights);
        var off_sum: f32 = 0;
        for (&rows) |*number| {
            number.* = random.floatNorm(f32);
        }
        for (&log_probabilities, &returns, 0..) |*log_probability, *came, row| {
            const inputs: []const f32 = rows[row * 7 ..][2..7];
            var means: [3]f32 = undefined;
            learner.policy.forwardHost(weights, inputs, &scratch, &means);
            const chosen: []f32 = choices[row * 3 ..][0..3];
            const wanted = [3]f32{ @sin(inputs[0]), inputs[1] * 0.5, 0.4 - 0.3 * inputs[2] };
            came.* = 1;
            for (chosen, means, spreads, wanted) |*choice, mean, spread, want| {
                choice.* = mean + spread * random.floatNorm(f32);
                came.* -= (choice.* - want) * (choice.* - want);
                off_sum += @abs(mean - want);
            }
            log_probability.* = kit_ppo.logProbability(&means, &spreads, chosen);
        }
        learner.load(&rows);
        try learner.valuesInto(&values);
        var square_sum: f32 = 0;
        for (&advantages, returns, values) |*advantage, came, value| {
            advantage.* = came - value;
            square_sum += advantage.* * advantage.*;
        }
        for (&advantages) |*advantage| {
            advantage.* /= @sqrt(square_sum / _f32(row_count));
        }
        const answers: kit_ppo.Answers = .{
            .choices = &choices,
            .log_probabilities = &log_probabilities,
            .advantages = &advantages,
            .returns = &returns,
        };
        last_studied = try learner.study(answers, settings);
        const off: f32 = off_sum / _f32(3 * row_count);
        first_off = if (round == 0) off else first_off;
        last_off = off;
    }
    errdefer report.print("\n  off by {d:.3} at first and {d:.3} at last, the last change {d:.4} in {d} epochs\n", .{
        first_off,
        last_off,
        last_studied.change,
        last_studied.epochs,
    });
    try expect(last_off < 0.35 * first_off);
    // No round went much further than it was allowed to.
    try expect(last_studied.change < 0.06);

    // How far the last one went, by the two policies' own words on the rows that nobody answered.
    const before: []f32 = try gpa.dupe(f32, weights);
    defer gpa.free(before);
    try learner.policyInto(before);
    var square_sum: f32 = 0;
    for (row_count..row_count + unanswered_count) |row| {
        var was: [3]f32 = undefined;
        var is: [3]f32 = undefined;
        learner.policy.forwardHost(weights, rows[row * 7 ..][2..7], &scratch, &was);
        learner.policy.forwardHost(before, rows[row * 7 ..][2..7], &scratch, &is);
        for (was, is, spreads) |mean_was, mean_is, spread| {
            const off: f32 = (mean_is - mean_was) / spread;
            square_sum += 0.5 * off * off;
        }
    }
    try expectApproxEqRel(square_sum / _f32(unanswered_count), last_studied.change, 1e-3);

    // A round in which the critic alone learns leaves the policy as it is.
    var alone: kit_ppo.Settings = settings;
    alone.critic_alone = true;
    _ = try learner.study(.{
        .choices = &choices,
        .log_probabilities = &log_probabilities,
        .advantages = &advantages,
        .returns = &returns,
    }, alone);
    try learner.policyInto(weights);
    for (before, weights) |was, is| {
        try expectEqual(was, is);
    }
}

test "kit_ppo: two batches agree on the way to go where it was better, and not where that was chance" {
    const gpa: Allocator = testing_allocator;
    var generator: Random.DefaultPrng = .init(23);
    const random: Random = generator.random();
    const row_count: u32 = 512;
    const shape: kit_ppo.Shape = smallShape(row_count, row_count / 2);
    const weights: []f32 = try drawWeights(random, shape, gpa);
    defer gpa.free(weights);
    var host: Host = .initCpu();
    const learner: *Learner = try .init(gpa, &host, shape, weights, 1e-3, 3);
    defer learner.deinit();
    const spreads = [3]f32{ 0.2, 0.2, 0.2 };
    learner.setSpreads(&spreads);
    // The round is one of pairs: two rows alike, and in the second everything the other way than in the first. It says
    // nothing new, and must not count as a second voice.
    var rows: [row_count * 7]f32 = undefined;
    for (0..row_count) |row| {
        const read: []f32 = rows[row * 7 ..][0..7];
        for (read, 0..) |*number, index| {
            number.* = if (row % 2 == 0) random.floatNorm(f32) else rows[(row - 1) * 7 + index];
        }
    }
    var choices: [row_count * 3]f32 = undefined;
    var log_probabilities: [row_count]f32 = undefined;
    var better: [row_count]f32 = undefined;
    var by_chance: [row_count]f32 = undefined;
    var scratch: [64]f32 = undefined;
    // What chance does to the three numbers, and what it says of how that went.
    var drawn: [4]f32 = undefined;
    for (&log_probabilities, &better, &by_chance, 0..) |*log_probability, *advantage, *chance, row| {
        var means: [3]f32 = undefined;
        learner.policy.forwardHost(weights, rows[row * 7 ..][2..7], &scratch, &means);
        const chosen: []f32 = choices[row * 3 ..][0..3];
        if (row % 2 == 0) {
            for (&drawn) |*one| {
                one.* = random.floatNorm(f32);
            }
        } else {
            for (&drawn) |*one| {
                one.* = -one.*;
            }
        }
        for (chosen, means, spreads, drawn[0..3]) |*choice, mean, spread, one| {
            choice.* = mean + spread * one;
        }
        log_probability.* = kit_ppo.logProbability(&means, &spreads, chosen);
        // More of the first number is better, whatever was read.
        advantage.* = (chosen[0] - means[0]) / spreads[0];
        chance.* = drawn[3];
    }
    learner.load(&rows);
    var agreements: [2]f32 = undefined;
    for ([2][]const f32{ &better, &by_chance }, &agreements) |advantages, *agreement| {
        agreement.* = try learner.agreement(.{
            .choices = &choices,
            .log_probabilities = &log_probabilities,
            .advantages = advantages,
            .returns = &by_chance,
        }, .{});
    }
    errdefer report.print("\n  agree by {d:.3} where it was better, by {d:.3} where chance\n", .{
        agreements[0],
        agreements[1],
    });
    try expect(agreements[0] > 0.7);
    try expect(@abs(agreements[1]) < 0.3);
}

test "kit_ppo: where the last layer learns alone, what chance leaves alone stays to the bit" {
    const gpa: Allocator = testing_allocator;
    var generator: Random.DefaultPrng = .init(31);
    const random: Random = generator.random();
    const row_count: u32 = 128;
    const unanswered_count: u32 = 64;
    var shape: kit_ppo.Shape = heldShape(row_count + unanswered_count, 64);
    shape.last_layer_learns_alone = true;
    const width: usize = shape.choice_width;
    const weights: []f32 = try drawWeights(random, shape, gpa);
    defer gpa.free(weights);
    var host: Host = .initCpu();
    const learner: *Learner = try .init(gpa, &host, shape, weights, 1e-2, 3);
    defer learner.deinit();
    const spreads = [3]f32{ 0.3, 0, 0.3 };
    learner.setSpreads(&spreads);
    var rows: [(row_count + unanswered_count) * 7]f32 = undefined;
    for (&rows) |*number| {
        number.* = random.floatNorm(f32);
    }
    var choices: [row_count * 6]f32 = undefined;
    var log_probabilities: [row_count]f32 = undefined;
    var advantages: [row_count]f32 = undefined;
    var scratch: [64]f32 = undefined;
    for (&log_probabilities, &advantages, 0..) |*log_probability, *advantage, row| {
        var means: [6]f32 = undefined;
        learner.policy.forwardHost(weights, rows[row * 7 ..][2..7], &scratch, &means);
        const chosen: []f32 = choices[row * width ..][0..width];
        changeByChance(random, &means, &spreads, chosen);
        log_probability.* = kit_ppo.logProbability(&means, &spreads, chosen);
        // More of the first number is better, and less of the last.
        advantage.* = (chosen[0] - means[0] - chosen[2] + means[2]) / spreads[0];
    }
    learner.load(&rows);
    const settings: kit_ppo.Settings = .{ .epochs = 8, .most_change = 1, .most_rate = 1e-2 };
    const studied: kit_ppo.Studied = try learner.study(.{
        .choices = &choices,
        .log_probabilities = &log_probabilities,
        .advantages = &advantages,
        .returns = &advantages,
    }, settings);
    try expect(studied.change > 0.01);
    const learned: []f32 = try gpa.alloc(f32, weights.len);
    defer gpa.free(learned);
    try learner.policyInto(learned);
    for (row_count..row_count + unanswered_count) |row| {
        var before: [6]f32 = undefined;
        var after: [6]f32 = undefined;
        learner.policy.forwardHost(weights, rows[row * 7 ..][2..7], &scratch, &before);
        learner.policy.forwardHost(learned, rows[row * 7 ..][2..7], &scratch, &after);
        try expect(after[0] > before[0] and after[2] < before[2]);
        try expectEqual(before[1], after[1]);
        try expectEqual(before[4], after[4]);
        // Both decisions went the same way by the same amount.
        try expectApproxEqAbs(after[0] - before[0], after[3] - before[3], 1e-6);
        try expectApproxEqAbs(after[2] - before[2], after[5] - before[5], 1e-6);
    }
}
