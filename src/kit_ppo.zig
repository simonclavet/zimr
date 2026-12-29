//! kit_ppo - LEARNING BY TRIAL ON THE GRAPHICS CARD: proximal policy optimisation (Schulman 2017), on the networks of
//! `kit_mlp`
//!
//!     Shape      how large the two networks are, and how many rows a round has
//!     Settings   how far and how fast a round may change them
//!     KitPpo     the two networks on the card, and what a round was
//!
//! THE POLICY says what to do; whoever acts by it does a little otherwise, by chance, and writes down how likely that
//! was. THE CRITIC says beforehand how well it will go from here on. What went better than it said is made likelier,
//! and what went worse less likely. No slope through the world is asked for: only what was read, what was done, and how
//! it went. So the world may be anything, a game with its own rules too (`robot_walker_practice.Crowd`).
//!
//! A ROUND goes to the card once and is gone over a few times:
//!
//!     load         the rows that were read                                    to the card
//!     valuesInto   what the critic expects of each                            to the host, which compares
//!                                                                             (`robot_walker_practice.Round.compare`)
//!     study        what was done, how likely it was, how much better than expected it went, and what the critic should
//!                  have said; then batch after batch, in a new order each time:
//!
//!                      rows ----> policy ----> means     each mean moved toward what was done, by how much better
//!                                                        it went - and no further once that is `clip` likelier than
//!                                                        it was when it was done (`zn_mlp.ppo_held_mean_grad`)
//!                      rows ----> critic ----> value     moved toward what came
//!
//!     policyInto   the policy's weights                                       to the host, for the next round
//!
//! HOW FAST THE POLICY MAY CHANGE is measured, not guessed. A round ends with rows that were read and not answered yet.
//! The policy is asked about those before it learns, and again after each time over the round. Where it has changed by
//! more than `Settings.most_change`, its learning rate falls and the round is over for it; where by much less, the rate
//! grows. (Asked about the rows that it learned from, it would seem to change much more: there it has learned each
//! row's own chance by heart, `Studied.change_learned`.)
//!
//! THE CHANCE's SPREAD IS GIVEN, and nobody learns it: it says how boldly he tries things out, and whoever trains him
//! chooses that (`setSpreads`). FEW CHANCES TEACH MORE THAN MANY. How a round went says a little about each number that
//! chance changed, and chance in one is noise to all the others. So a choice for several decisions has the same chance
//! in all of them (`Shape.decisions`), and a number with no spread is left out: nothing is learned about it.
//!
//! THE CRITIC's WORD IS ITS AVERAGE's. It learns from every batch, and a little of each batch stays in what it says;
//! what goes better than it said would then be better or worse by that. `valuesInto` asks a copy of it that follows it
//! slowly (`Settings.critic_follows`).

const std = @import("std");
const zm = @import("zm");
const compute_host = @import("compute_host.zig");
const kit_mlp = @import("kit_mlp.zig");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const Random = std.Random;
const ClippedAdam = kit_mlp.ClippedAdam;
const KitLayout = kit_mlp.KitLayout;
const assertf = zm.assertf;
const clamp = zm.clamp;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _u32 = zm._u32;
const tau = zm.tau;

/// THE TWO NETWORKS AND A ROUND, in numbers. Both networks are plain layers through tanh, their last one linear.
pub const Shape = struct {
    /// A row: `told_width` numbers for the critic alone, and after them the policy's `policy_width`, which the critic
    /// reads too.
    told_width: u32,
    policy_width: u32,
    policy_hidden: []const u32,
    /// How many numbers it chooses, and for how many decisions: one decision's numbers after another's. Chance changes
    /// a number by the same amount in all of them.
    choice_width: u32,
    decisions: u32 = 1,
    /// ONLY ITS LAST LAYER LEARNS: what the others make of a row stays, and so does each number that chance leaves
    /// alone, to the bit.
    last_layer_learns_alone: bool = false,
    critic_hidden: []const u32 = &.{ 512, 512 },
    /// The most rows of a round, and the most of them that were answered: the others only say where it went on from.
    most_rows: u32,
    most_answers: u32,
    /// How many answers are learned from at once.
    batch_rows: u32 = 1024,

    pub fn rowWidth(shape: Shape) u32 {
        return shape.told_width + shape.policy_width;
    }

    /// How many spreads there are: a number's own, the same in each decision.
    pub fn spreadCount(shape: Shape) u32 {
        return shape.choice_width / shape.decisions;
    }
};

/// HOW A ROUND IS LEARNED FROM.
pub const Settings = struct {
    /// Times over the round.
    epochs: u32 = 4,
    /// How much likelier or less likely a choice may become before nothing pushes it further.
    clip: f32 = 0.2,
    critic_rate: f32 = 5e-4,
    /// How much of the way to the critic its average goes after each batch.
    critic_follows: f32 = 0.01,
    /// The longest that a batch's gradient may be, for each network.
    gradient_clip: f32 = 1,
    /// HOW MUCH THE POLICY MAY CHANGE IN A ROUND, on rows that it did not learn from: how much less likely, on average,
    /// it has become to do what the old one would have done (the Kullback-Leibler divergence).
    most_change: f32 = 0.01,
    /// Its learning rate stays between these. Where they are the same, that is the rate.
    least_rate: f32 = 2e-7,
    most_rate: f32 = 2e-4,
    /// The policy stays as it is, and the critic alone learns.
    critic_alone: bool = false,
};

/// WHAT A ROUND DID TO THEM.
pub const Studied = struct {
    /// How far the policy went from where the round found it (`Settings.most_change`), how many times over that took,
    /// and its rate now.
    change: f32 = 0,
    epochs: u32 = 0,
    policy_rate: f32 = 0,
    /// The same on rows that it learned from, and the share of what was done there that is no longer pushed
    /// (`Settings.clip`).
    change_learned: f32 = 0,
    clipped_share: f32 = 0,
};

/// THE ANSWERS OF A ROUND, one of each for every answered row, in the rows' order.
pub const Answers = struct {
    choices: []const f32,
    log_probabilities: []const f32,
    /// How much better than expected it went, about 0 and with a spread of 1.
    advantages: []const f32,
    /// What the critic should have said. None: somebody else judges (`twin_critic.zig`), and this one learns nothing.
    returns: []const f32 = &.{},
};

const half_log_tau: f32 = 0.5 * @log(@as(f32, tau));
/// What the card is told for a number without a spread (`zn_mlp`'s `no_chance` is above it).
const log_of_no_spread: f32 = -60;

/// By how much number `number` of `count` is more in `b` than in `a`, on average over the decisions.
fn heldDifference(
    a: []const f32,
    b: []const f32,
    count: usize,
    number: usize,
) f32 {
    var sum: f32 = 0;
    var at: usize = number;
    while (at < a.len) : (at += count) {
        sum += b[at] - a[at];
    }
    return sum / _f32(a.len / count);
}

/// HOW LIKELY `choices` ARE, as a logarithm, where chance changes each number of `means` by its own of `spreads`, alike
/// in every decision (`Shape.decisions`): of what it did to a number, the mean over them. A number without a spread is
/// no question of chance.
pub fn logProbability(
    means: []const f32,
    spreads: []const f32,
    choices: []const f32,
) f32 {
    var log_probability: f32 = 0;
    for (spreads, 0..) |spread, number| {
        if (spread > 0) {
            const off: f32 = heldDifference(means, choices, spreads.len, number) / spread;
            log_probability -= 0.5 * off * off + @log(spread) + half_log_tau;
        }
    }
    return log_probability;
}

/// How far a policy that says `now` is from one that said `before`, for the same rows of `width` numbers each, where
/// chance changes each number by its own of `spreads`: `Settings.most_change`, exactly.
pub fn changeBetween(
    before: []const f32,
    now: []const f32,
    width: usize,
    spreads: []const f32,
) f32 {
    var squares: f64 = 0;
    const rows: usize = before.len / width;
    for (0..rows) |row| {
        const was: []const f32 = before[row * width ..][0..width];
        const is: []const f32 = now[row * width ..][0..width];
        for (spreads, 0..) |spread, number| {
            if (spread > 0) {
                const off: f32 = heldDifference(was, is, spreads.len, number) / spread;
                squares += _f64(off * off);
            }
        }
    }
    return _f32(0.5 * squares / _f64(rows));
}

pub fn KitPpo(comptime M: type) type {
    return struct {
        const Self = @This();
        const Pipe = compute_host.Compute(M);
        const Network = kit_mlp.KitNetwork(M);

        gpa: Allocator,
        arena: ArenaAllocator,
        pipe: *Pipe,
        shape: Shape,
        layout: KitLayout,
        policy: Network,
        critic: Network,
        /// The critic's average (this file's head).
        steady_critic: Network,
        policy_pass: Network.Application,
        /// The policy's last layer, where that alone learns (`Shape.last_layer_learns_alone`).
        last_layer: Network,
        last_layer_pass: Network.Application,
        critic_pass: Network.Application,
        steady_critic_pass: Network.Application,
        policy_adam: ClippedAdam,
        critic_adam: ClippedAdam,
        /// The logarithm of the chance's spread on each number, beside the parameters: no optimiser reaches it.
        log_spreads_at: u32,
        at: Regions,
        policy_updates: u32 = 0,
        critic_updates: u32 = 0,
        policy_rate: f32,
        random: Random.DefaultPrng,
        /// How many rows the round has, those included that nobody answered.
        loaded_rows: u32 = 0,
        /// The host's side: the spreads, the order of the rows, and a batch's means as they were read back, now and
        /// before the policy learned.
        spreads: []f32,
        order: []f32,
        means: []f32,
        means_before: []f32,

        /// Where a round and a batch lie in the activations.
        const Regions = struct {
            rows: u32,
            values: u32,
            choices: u32,
            likely: u32,
            better: u32,
            returns: u32,
            order: u32,
            batch_rows: u32,
            batch_choices: u32,
            /// How likely each was, then how much better it went (`zn_mlp.ppo_mean_grad`'s one region for the two).
            batch_likely: u32,
            batch_returns: u32,
            policy_gradient: u32,
            critic_gradient: u32,
        };

        /// The networks on `pipe`: the policy with `policy_weights`, each layer's weights and then its biases, and a
        /// new critic. `policy_rate` is the policy's first learning rate.
        pub fn init(
            gpa: Allocator,
            pipe: *Pipe,
            shape: Shape,
            policy_weights: []const f32,
            policy_rate: f32,
            seed: u64,
        ) !*Self {
            const self: *Self = try gpa.create(Self);
            errdefer gpa.destroy(self);
            var own_arena: ArenaAllocator = .init(gpa);
            errdefer own_arena.deinit();
            const arena: Allocator = own_arena.allocator();
            var own_shape: Shape = shape;
            own_shape.policy_hidden = try arena.dupe(u32, shape.policy_hidden);
            own_shape.critic_hidden = try arena.dupe(u32, shape.critic_hidden);
            var layout: KitLayout = .{};
            const policy: Network = try .initDense(
                arena,
                &layout,
                shape.policy_width,
                own_shape.policy_hidden,
                shape.choice_width,
                .tanh,
            );
            const critic: Network =
                try .initDense(arena, &layout, shape.rowWidth(), own_shape.critic_hidden, 1, .tanh);
            const steady_critic: Network =
                try .initDense(arena, &layout, shape.rowWidth(), own_shape.critic_hidden, 1, .tanh);
            const last_layer: Network = .{ .layers = policy.layers[policy.layers.len - 1 ..] };
            const log_spreads_at: u32 = layout.reserveParams(shape.spreadCount());
            const at: Regions = .{
                .rows = layout.reserveActs(shape.most_rows * shape.rowWidth()),
                .values = layout.reserveActs(shape.most_rows),
                .choices = layout.reserveActs(shape.most_answers * shape.choice_width),
                .likely = layout.reserveActs(shape.most_answers),
                .better = layout.reserveActs(shape.most_answers),
                .returns = layout.reserveActs(shape.most_answers),
                .order = layout.reserveActs(shape.most_answers),
                .batch_rows = layout.reserveActs(shape.batch_rows * shape.rowWidth()),
                .batch_choices = layout.reserveActs(shape.batch_rows * shape.choice_width),
                .batch_likely = layout.reserveActs(2 * shape.batch_rows),
                .batch_returns = layout.reserveActs(shape.batch_rows),
                .policy_gradient = layout.reserveDacts(shape.batch_rows * shape.choice_width),
                .critic_gradient = layout.reserveDacts(shape.batch_rows),
            };
            const policy_pass: Network.Application = try policy.fitApplication(arena, &layout, shape.batch_rows);
            const last_layer_pass: Network.Application =
                try last_layer.fitApplication(arena, &layout, shape.batch_rows);
            const critic_pass: Network.Application = try critic.fitApplication(arena, &layout, shape.batch_rows);
            const steady_critic_pass: Network.Application =
                try steady_critic.forwardOnlyApplication(arena, &layout, shape.batch_rows);
            const learns: Network = if (shape.last_layer_learns_alone) last_layer else policy;
            const policy_adam: ClippedAdam = .reserve(&layout, learns.paramsStart(), paramCount(learns));
            const critic_adam: ClippedAdam = .reserve(&layout, critic.paramsStart(), paramCount(critic));
            try layout.checkFitsKit(M);
            pipe.element_count = layout.largestBuffer();
            const spreads: []f32 = try arena.alloc(f32, shape.spreadCount());
            const order: []f32 = try arena.alloc(f32, shape.most_answers);
            const means: []f32 = try arena.alloc(f32, shape.batch_rows * shape.choice_width);
            const means_before: []f32 = try arena.alloc(f32, means.len);
            self.* = .{
                .gpa = gpa,
                .arena = own_arena,
                .pipe = pipe,
                .shape = own_shape,
                .layout = layout,
                .policy = policy,
                .critic = critic,
                .steady_critic = steady_critic,
                .policy_pass = policy_pass,
                .last_layer = last_layer,
                .last_layer_pass = last_layer_pass,
                .critic_pass = critic_pass,
                .steady_critic_pass = steady_critic_pass,
                .policy_adam = policy_adam,
                .critic_adam = critic_adam,
                .log_spreads_at = log_spreads_at,
                .at = at,
                .policy_rate = policy_rate,
                .random = Random.DefaultPrng.init(seed),
                .spreads = spreads,
                .order = order,
                .means = means,
                .means_before = means_before,
            };
            try self.putFirstParameters(policy_weights);
            return self;
        }

        fn paramCount(network: Network) u32 {
            return network.paramsEnd() - network.paramsStart();
        }

        pub fn deinit(self: *Self) void {
            const gpa: Allocator = self.gpa;
            self.arena.deinit();
            gpa.destroy(self);
        }

        fn putFirstParameters(self: *Self, policy_weights: []const f32) !void {
            const policy_count: usize = self.policyCount();
            assertf(policy_weights.len == policy_count, @src(), "{d} weights for a policy of {d}", .{
                policy_weights.len,
                policy_count,
            });
            const host_params: []f32 = try self.gpa.alloc(f32, self.layout.params_floats);
            defer self.gpa.free(host_params);
            @memset(host_params, 0);
            self.pipe.uploadAt(.adam_m, 0, host_params);
            self.pipe.uploadAt(.adam_v, 0, host_params);
            self.critic.writePytorchParams(self.random.random(), host_params);
            const critic_count: usize = paramCount(self.critic);
            @memcpy(
                host_params[self.steady_critic.paramsStart()..][0..critic_count],
                host_params[self.critic.paramsStart()..][0..critic_count],
            );
            @memcpy(host_params[self.policy.paramsStart()..][0..policy_count], policy_weights);
            self.pipe.uploadAt(.params, 0, host_params);
        }

        /// THE POLICY IS THIS ONE FROM NOW ON, and nothing is left of how fast each weight had been going; the critic
        /// stays as it is.
        pub fn beginPolicyAnew(
            self: *Self,
            policy_weights: []const f32,
            policy_rate: f32,
        ) void {
            const count: u32 = self.policyCount();
            const from: u32 = self.policy.paramsStart();
            assertf(policy_weights.len == count, @src(), "{d} weights for a policy of {d}", .{
                policy_weights.len,
                count,
            });
            self.pipe.uploadAt(.params, from, policy_weights);
            const zeros: [4096]f32 = @splat(0);
            var at: u32 = 0;
            while (at < count) : (at += zeros.len) {
                const some: []const f32 = zeros[0..@min(zeros.len, count - at)];
                self.pipe.uploadAt(.adam_m, from + at, some);
                self.pipe.uploadAt(.adam_v, from + at, some);
            }
            self.policy_updates = 0;
            self.policy_rate = policy_rate;
        }

        /// How many numbers the policy's weights are.
        pub fn policyCount(self: *const Self) u32 {
            return paramCount(self.policy);
        }

        /// How far chance changes each number of a decision, from now on: 0 leaves it alone.
        pub fn setSpreads(self: *Self, spreads: []const f32) void {
            @memcpy(self.spreads, spreads);
            const log_spreads: []f32 = self.means[0..spreads.len];
            for (log_spreads, spreads) |*log_spread, spread| {
                log_spread.* = if (spread > 0) @log(spread) else log_of_no_spread;
            }
            self.pipe.uploadAt(.params, self.log_spreads_at, log_spreads);
        }

        // ---- a round ----

        /// A round's rows, all of them: those that were answered, and after them those that were not.
        pub fn load(self: *Self, rows: []const f32) void {
            self.loaded_rows = _u32(rows.len / self.shape.rowWidth());
            const fits: bool = self.loaded_rows <= self.shape.most_rows;
            assertf(fits, @src(), "a round of {d} rows, at most {d}", .{ self.loaded_rows, self.shape.most_rows });
            self.pipe.uploadAt(.acts, self.at.rows, rows);
        }

        /// What the critic's average expects of each of the loaded rows, as many as `out` holds.
        pub fn valuesInto(self: *Self, out: []f32) !void {
            const batch: u32 = self.shape.batch_rows;
            const count: u32 = _u32(out.len);
            self.pipe.beginRecording();
            var first: u32 = 0;
            while (first < count) : (first += batch) {
                const rows: u32 = @min(batch, count - first);
                const rows_at: u32 = self.at.rows + first * self.shape.rowWidth();
                self.steady_critic_pass.forwardRows(self.pipe, rows, rows_at, 0);
                kit_mlp.copyColumns(
                    M,
                    self.pipe,
                    rows,
                    1,
                    .packedRows(self.steady_critic_pass.outputsOffset(), 1),
                    .packedRows(self.at.values + first, 1),
                );
            }
            self.pipe.submitRecording();
            var request: Pipe.RangeRequest(.acts) = try self.pipe.requestRange(self.gpa, .acts, self.at.values, count);
            request.wait(out);
        }

        /// What was done in the round, and how it went, in the order of its rows.
        pub fn loadAnswers(self: *Self, answers: Answers) void {
            self.pipe.uploadAt(.acts, self.at.choices, answers.choices);
            self.pipe.uploadAt(.acts, self.at.likely, answers.log_probabilities);
            self.pipe.uploadAt(.acts, self.at.better, answers.advantages);
            if (answers.returns.len > 0) {
                self.pipe.uploadAt(.acts, self.at.returns, answers.returns);
            }
            const order: []f32 = self.order[0..answers.log_probabilities.len];
            for (order, 0..) |*row, index| {
                row.* = _f32(index);
            }
            self.pipe.uploadAt(.acts, self.at.order, order);
        }

        /// THE ROUND GONE OVER (this file's head): `answers` to the first of the loaded rows, and there are more.
        pub fn study(self: *Self, answers: Answers, settings: Settings) !Studied {
            const count: u32 = _u32(answers.log_probabilities.len);
            const critic_learns: bool = answers.returns.len > 0;
            const batch: u32 = self.shape.batch_rows;
            const batches: u32 = count / batch;
            const fits: bool = batches > 0 and count <= self.shape.most_answers and count < self.loaded_rows;
            assertf(fits, @src(), "{d} answers to {d} rows: at least {d}, at most {d}", .{
                count,
                self.loaded_rows,
                batch,
                self.shape.most_answers,
            });
            self.loadAnswers(answers);
            const unanswered: u32 = @min(self.loaded_rows - count, batch);
            const unanswered_at: u32 = self.at.rows + count * self.shape.rowWidth();
            const said_before: []f32 = self.means_before[0 .. unanswered * self.shape.choice_width];
            const says_now: []f32 = self.means[0..said_before.len];
            var studied: Studied = .{ .policy_rate = self.policy_rate };
            var policy_learns: bool = !settings.critic_alone;
            if (policy_learns) {
                try self.meansInto(unanswered_at, said_before);
            }
            const order: []f32 = self.order[0..count];
            for (0..settings.epochs) |_| {
                const nobody_learns: bool = !policy_learns and !critic_learns;
                if (nobody_learns) {
                    break;
                }
                self.random.random().shuffle(f32, order);
                self.pipe.uploadAt(.acts, self.at.order, order);
                for (0..batches) |index| {
                    self.pipe.beginRecording();
                    self.gatherBatch(_u32(index));
                    if (policy_learns) {
                        self.policyGradient(settings);
                        self.policy_updates += 1;
                        self.policy_adam.step(M, self.pipe, .{
                            .learning_rate = self.policy_rate,
                            .gradient_clip = settings.gradient_clip,
                        }, self.policy_updates);
                    }
                    if (critic_learns) {
                        self.criticGradient();
                        self.critic_updates += 1;
                        self.critic_adam.step(M, self.pipe, .{
                            .learning_rate = settings.critic_rate,
                            .gradient_clip = settings.gradient_clip,
                        }, self.critic_updates);
                        self.averageCritic(settings.critic_follows);
                    }
                    self.pipe.submitRecording();
                }
                if (!policy_learns) {
                    continue;
                }
                studied.epochs += 1;
                try self.meansInto(unanswered_at, says_now);
                studied.change = changeBetween(said_before, says_now, self.shape.choice_width, self.spreads);
                policy_learns = self.steerRate(studied.change, settings);
                studied.policy_rate = self.policy_rate;
            }
            if (studied.epochs > 0) {
                // The last batch is as good as any other of those that it learned from.
                try self.measureLearned(answers, order[(batches - 1) * batch ..][0..batch], settings, &studied);
            }
            return studied;
        }

        /// The critic's average goes `follows` of the way to it.
        fn averageCritic(self: *Self, follows: f32) void {
            const count: u32 = paramCount(self.critic);
            self.pipe.params = .{
                .count = count,
                .w_off = self.steady_critic.paramsStart(),
                .v_off = self.critic.paramsStart(),
                .tau = follows,
            };
            self.pipe.run("polyak", count);
        }

        /// What the policy would do for the loaded rows from `rows_at` on, as many as `out` holds, at most a batch.
        fn meansInto(self: *Self, rows_at: u32, out: []f32) !void {
            const rows: u32 = _u32(out.len / self.shape.choice_width);
            self.pipe.beginRecording();
            self.policy_pass.forwardRows(self.pipe, rows, rows_at + self.shape.told_width, self.shape.rowWidth());
            self.pipe.submitRecording();
            const means_at: u32 = self.policy_pass.outputsOffset();
            var request: Pipe.RangeRequest(.acts) =
                try self.pipe.requestRange(self.gpa, .acts, means_at, _u32(out.len));
            request.wait(out);
        }

        /// The learning rate after a time over the round that has changed the policy by `change` in all, and whether it
        /// may go on.
        fn steerRate(self: *Self, change: f32, settings: Settings) bool {
            const goes_too_far: bool = change > 1.5 * settings.most_change;
            const hardly_goes: bool = change < 0.5 * settings.most_change;
            if (goes_too_far) {
                self.policy_rate /= 1.5;
            } else if (hardly_goes) {
                self.policy_rate *= 1.1;
            }
            self.policy_rate = clamp(self.policy_rate, settings.least_rate, settings.most_rate);
            return !goes_too_far;
        }

        /// Batch `index` of the order, made contiguous. One of a batch's steps, inside a recording (`study`).
        pub fn gatherBatch(self: *Self, index: u32) void {
            const batch: u32 = self.shape.batch_rows;
            const Column = struct { from: u32, to: u32, width: u32 };
            const columns = [_]Column{
                .{ .from = self.at.rows, .to = self.at.batch_rows, .width = self.shape.rowWidth() },
                .{ .from = self.at.choices, .to = self.at.batch_choices, .width = self.shape.choice_width },
                .{ .from = self.at.likely, .to = self.at.batch_likely, .width = 1 },
                .{ .from = self.at.better, .to = self.at.batch_likely + batch, .width = 1 },
                .{ .from = self.at.returns, .to = self.at.batch_returns, .width = 1 },
            };
            for (columns) |column| {
                self.pipe.params = .{
                    .rows = batch,
                    .in_dim = column.width,
                    .x_off = column.from,
                    .t_off = self.at.order + index * batch,
                    .y_off = column.to,
                };
                self.pipe.run("gather_rows", batch * column.width);
            }
        }

        /// The gathered batch's gradient at each of the policy's weights that learn (`study`).
        pub fn policyGradient(self: *Self, settings: Settings) void {
            const batch: u32 = self.shape.batch_rows;
            const inputs_at: u32 = self.at.batch_rows + self.shape.told_width;
            const stride: u32 = self.shape.rowWidth();
            self.policy_pass.forward(self.pipe, inputs_at, stride);
            self.pipe.params = .{
                .rows = batch,
                .out_dim = self.shape.choice_width,
                .count = self.shape.decisions,
                .x_off = self.at.batch_choices,
                .y_off = self.policy_pass.outputsOffset(),
                .t_off = self.at.batch_likely,
                .w_off = self.log_spreads_at,
                .dy_off = self.at.policy_gradient,
                .clip = settings.clip,
            };
            self.pipe.run("ppo_held_mean_grad", batch * self.shape.choice_width);
            const gradient_at: u32 = self.at.policy_gradient;
            if (self.shape.last_layer_learns_alone) {
                const below: usize = self.policy_pass.layer_regions.len - 2;
                const read_at: u32 = self.policy_pass.layer_regions[below].outputs;
                self.last_layer_pass.backward(self.pipe, batch, read_at, 0, gradient_at, .overwrite);
            } else {
                self.policy_pass.backward(self.pipe, batch, inputs_at, stride, gradient_at, .overwrite);
            }
        }

        /// The gathered batch's gradient at each of the critic's weights: of the mean squared error of what it expects.
        pub fn criticGradient(self: *Self) void {
            const batch: u32 = self.shape.batch_rows;
            self.critic_pass.forward(self.pipe, self.at.batch_rows, 0);
            self.pipe.params = .{
                .rows = batch,
                .out_dim = 1,
                .y_off = self.critic_pass.outputsOffset(),
                .t_off = self.at.batch_returns,
                .dy_off = self.at.critic_gradient,
            };
            self.pipe.run("mse_bwd", batch);
            self.critic_pass.backward(self.pipe, batch, self.at.batch_rows, 0, self.at.critic_gradient, .overwrite);
        }

        /// How far the policy is from the one that acted, by the batch still gathered, whose rows are `order`: into
        /// `studied`. For each thing done, how much likelier the old one was to do it is a number with a wide scatter;
        /// (ratio - 1) - log ratio has the same mean and hardly any (Schulman, "Approximating KL Divergence").
        fn measureLearned(
            self: *Self,
            answers: Answers,
            order: []const f32,
            settings: Settings,
            studied: *Studied,
        ) !void {
            try self.meansInto(self.at.batch_rows, self.means);
            const width: usize = self.shape.choice_width;
            var change_sum: f32 = 0;
            var clipped: u32 = 0;
            for (order, 0..) |row_number, index| {
                const row: usize = @trunc(row_number);
                const log_ratio: f32 = logProbability(
                    self.means[index * width ..][0..width],
                    self.spreads,
                    answers.choices[row * width ..][0..width],
                ) - answers.log_probabilities[row];
                const ratio: f32 = @exp(log_ratio);
                change_sum += ratio - 1 - log_ratio;
                clipped += @intFromBool(@abs(ratio - 1) > settings.clip);
            }
            studied.change_learned = change_sum / _f32(order.len);
            studied.clipped_share = _f32(clipped) / _f32(order.len);
        }

        /// HOW MUCH TWO BATCHES AGREE on which way the policy should go: the cosine between their gradients, of the
        /// loaded round with `answers`. Near 1 each of them knows it; near 0 each is mostly chance, and only very many
        /// together say something. Two neighbours in the round go into the same batch, for they may be the two sides of
        /// one try (`robot_walker_practice`, "every moment twice"): in two batches they would agree for nothing.
        pub fn agreement(self: *Self, answers: Answers, settings: Settings) !f32 {
            const count: u32 = _u32(answers.log_probabilities.len);
            const batch: u32 = self.shape.batch_rows;
            const is_enough: bool = count >= 2 * batch and count % 2 == 0 and batch % 2 == 0;
            assertf(is_enough, @src(), "two batches of {d} in a round of {d}, two by two", .{ batch, count });
            self.loadAnswers(answers);
            const order: []f32 = self.order[0..count];
            // The pairs' numbers in the first half, by chance; then each pair's two rows, from the last on.
            const pairs: usize = count / 2;
            self.random.random().shuffle(f32, order[0..pairs]);
            var pair: usize = pairs;
            while (pair > 0) {
                pair -= 1;
                const first: f32 = 2 * order[pair];
                order[2 * pair] = first;
                order[2 * pair + 1] = first + 1;
            }
            self.pipe.uploadAt(.acts, self.at.order, order);
            const weight_count: usize = self.policy_adam.params_count;
            const slopes: []f32 = try self.gpa.alloc(f32, 2 * weight_count);
            defer self.gpa.free(slopes);
            for ([2][]f32{ slopes[0..weight_count], slopes[weight_count..] }, 0..) |out, index| {
                self.pipe.beginRecording();
                self.gatherBatch(_u32(index));
                self.policyGradient(settings);
                self.pipe.submitRecording();
                var request: Pipe.RangeRequest(.grads) =
                    try self.pipe.requestRange(self.gpa, .grads, self.policy_adam.params_start, _u32(weight_count));
                request.wait(out);
            }
            var product: f64 = 0;
            var first_square: f64 = 0;
            var second_square: f64 = 0;
            for (slopes[0..weight_count], slopes[weight_count..]) |first, second| {
                product += _f64(first * second);
                first_square += _f64(first * first);
                second_square += _f64(second * second);
            }
            return _f32(product / @max(@sqrt(first_square * second_square), 1.0e-30));
        }

        /// The policy's weights as they are now.
        pub fn policyInto(self: *Self, out: []f32) !void {
            var request: Pipe.RangeRequest(.params) =
                try self.pipe.requestRange(self.gpa, .params, self.policy.paramsStart(), self.policyCount());
            request.wait(out);
        }
    };
}
