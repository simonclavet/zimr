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
//!                                                        it was when it was done (`zn_mlp.ppo_mean_grad`)
//!                      rows ----> critic ----> value     moved toward what came
//!
//!     policyInto   the policy's weights                                       to the host, for the next round
//!
//! HOW FAST THE POLICY MAY CHANGE is measured, not guessed. After each time over a round it is asked how likely it now
//! is to do what was done. Where it has changed by more than `Settings.most_change`, its learning rate falls and the
//! round is over for it; where by much less, the rate grows.
//!
//! THE CHANCE's SPREAD IS GIVEN, and nobody learns it: it says how boldly he tries things out, and whoever trains him
//! chooses that (`setSpreads`).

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
const _u32 = zm._u32;
const tau = zm.tau;

/// THE TWO NETWORKS AND A ROUND, in numbers. Both networks are plain layers through tanh, their last one linear.
pub const Shape = struct {
    /// A row: `told_width` numbers for the critic alone, and after them the policy's `policy_width`, which the critic
    /// reads too.
    told_width: u32,
    policy_width: u32,
    policy_hidden: []const u32,
    /// How many numbers it chooses.
    choice_width: u32,
    critic_hidden: []const u32 = &.{ 512, 512 },
    /// The most rows of a round, and the most of them that were answered: the others only say where it went on from.
    most_rows: u32,
    most_answers: u32,
    /// How many answers are learned from at once.
    batch_rows: u32 = 1024,

    pub fn rowWidth(shape: Shape) u32 {
        return shape.told_width + shape.policy_width;
    }
};

/// HOW A ROUND IS LEARNED FROM.
pub const Settings = struct {
    /// Times over the round.
    epochs: u32 = 4,
    /// How much likelier or less likely a choice may become before nothing pushes it further.
    clip: f32 = 0.2,
    critic_rate: f32 = 5e-4,
    /// The longest that a batch's gradient may be, for each network.
    gradient_clip: f32 = 1,
    /// HOW MUCH THE POLICY MAY CHANGE IN A ROUND: the mean over what was done of how much likelier the old policy was
    /// to do it (the Kullback-Leibler divergence).
    most_change: f32 = 0.01,
    /// Its learning rate stays between these. Where they are the same, that is the rate.
    least_rate: f32 = 1e-6,
    most_rate: f32 = 2e-4,
    /// The policy stays as it is, and the critic alone learns.
    critic_alone: bool = false,
};

/// WHAT A ROUND DID TO THEM.
pub const Studied = struct {
    /// How far the policy went from where the round found it, how many times over that took, and its rate now.
    change: f32 = 0,
    epochs: u32 = 0,
    policy_rate: f32 = 0,
    /// The share of what was done that is no longer pushed (`Settings.clip`), at the end.
    clipped_share: f32 = 0,
};

/// THE ANSWERS OF A ROUND, one of each for every answered row, in the rows' order.
pub const Answers = struct {
    choices: []const f32,
    log_probabilities: []const f32,
    /// How much better than expected it went, about 0 and with a spread of 1.
    advantages: []const f32,
    returns: []const f32,
};

const half_log_tau: f32 = 0.5 * @log(@as(f32, tau));

/// How likely `choices` are, as a logarithm, where chance changes each of `means` by its own of `spreads`.
pub fn logProbability(
    means: []const f32,
    spreads: []const f32,
    choices: []const f32,
) f32 {
    var log_probability: f32 = 0;
    for (means, spreads, choices) |mean, spread, choice| {
        const off: f32 = (choice - mean) / spread;
        log_probability -= 0.5 * off * off + @log(spread) + half_log_tau;
    }
    return log_probability;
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
        policy_pass: Network.Application,
        critic_pass: Network.Application,
        policy_adam: ClippedAdam,
        critic_adam: ClippedAdam,
        /// The logarithm of the chance's spread on each number, beside the parameters: no optimiser reaches it.
        log_spreads_at: u32,
        at: Regions,
        policy_updates: u32 = 0,
        critic_updates: u32 = 0,
        policy_rate: f32,
        random: Random.DefaultPrng,
        /// The host's side: the spreads, the order of the rows, and a batch's means as they were read back.
        spreads: []f32,
        order: []f32,
        means: []f32,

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
            const log_spreads_at: u32 = layout.reserveParams(shape.choice_width);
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
            const critic_pass: Network.Application = try critic.fitApplication(arena, &layout, shape.batch_rows);
            const policy_adam: ClippedAdam = .reserve(&layout, policy.paramsStart(), paramCount(policy));
            const critic_adam: ClippedAdam = .reserve(&layout, critic.paramsStart(), paramCount(critic));
            try layout.checkFitsKit(M);
            pipe.element_count = layout.largestBuffer();
            const spreads: []f32 = try arena.alloc(f32, shape.choice_width);
            const order: []f32 = try arena.alloc(f32, shape.most_answers);
            const means: []f32 = try arena.alloc(f32, shape.batch_rows * shape.choice_width);
            self.* = .{
                .gpa = gpa,
                .arena = own_arena,
                .pipe = pipe,
                .shape = own_shape,
                .layout = layout,
                .policy = policy,
                .critic = critic,
                .policy_pass = policy_pass,
                .critic_pass = critic_pass,
                .policy_adam = policy_adam,
                .critic_adam = critic_adam,
                .log_spreads_at = log_spreads_at,
                .at = at,
                .policy_rate = policy_rate,
                .random = Random.DefaultPrng.init(seed),
                .spreads = spreads,
                .order = order,
                .means = means,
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

        /// How far chance changes each number that is chosen, from now on.
        pub fn setSpreads(self: *Self, spreads: []const f32) void {
            @memcpy(self.spreads, spreads);
            const log_spreads: []f32 = self.means[0..spreads.len];
            for (log_spreads, spreads) |*log_spread, spread| {
                log_spread.* = @log(spread);
            }
            self.pipe.uploadAt(.params, self.log_spreads_at, log_spreads);
        }

        // ---- a round ----

        /// A round's rows, all of them.
        pub fn load(self: *Self, rows: []const f32) void {
            const fits: bool = rows.len <= self.shape.most_rows * self.shape.rowWidth();
            assertf(fits, @src(), "a round of {d} rows, at most {d}", .{
                rows.len / self.shape.rowWidth(),
                self.shape.most_rows,
            });
            self.pipe.uploadAt(.acts, self.at.rows, rows);
        }

        /// What the critic expects of each of the loaded rows, as many as `out` holds.
        pub fn valuesInto(self: *Self, out: []f32) !void {
            const batch: u32 = self.shape.batch_rows;
            const count: u32 = _u32(out.len);
            self.pipe.beginRecording();
            var first: u32 = 0;
            while (first < count) : (first += batch) {
                const rows: u32 = @min(batch, count - first);
                self.critic_pass.forwardRows(self.pipe, rows, self.at.rows + first * self.shape.rowWidth(), 0);
                kit_mlp.copyColumns(
                    M,
                    self.pipe,
                    rows,
                    1,
                    .packedRows(self.critic_pass.outputsOffset(), 1),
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
            self.pipe.uploadAt(.acts, self.at.returns, answers.returns);
            const order: []f32 = self.order[0..answers.returns.len];
            for (order, 0..) |*row, index| {
                row.* = _f32(index);
            }
            self.pipe.uploadAt(.acts, self.at.order, order);
        }

        /// THE ROUND GONE OVER (this file's head): `answers` to the first of the loaded rows.
        pub fn study(self: *Self, answers: Answers, settings: Settings) !Studied {
            const count: u32 = _u32(answers.returns.len);
            const batch: u32 = self.shape.batch_rows;
            const batches: u32 = count / batch;
            const fits: bool = batches > 0 and count <= self.shape.most_answers;
            assertf(fits, @src(), "{d} answers: at least {d}, at most {d}", .{ count, batch, self.shape.most_answers });
            self.loadAnswers(answers);
            const order: []f32 = self.order[0..count];
            var studied: Studied = .{ .policy_rate = self.policy_rate };
            var policy_learns: bool = !settings.critic_alone;
            for (0..settings.epochs) |_| {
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
                    self.criticGradient();
                    self.critic_updates += 1;
                    self.critic_adam.step(M, self.pipe, .{
                        .learning_rate = settings.critic_rate,
                        .gradient_clip = settings.gradient_clip,
                    }, self.critic_updates);
                    self.pipe.submitRecording();
                }
                if (!policy_learns) {
                    continue;
                }
                // The last batch is as good as any other to ask how far it has gone.
                try self.measureChange(answers, order[(batches - 1) * batch ..][0..batch], settings, &studied);
                studied.epochs += 1;
                policy_learns = self.steerRate(studied.change, settings);
                studied.policy_rate = self.policy_rate;
            }
            return studied;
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

        /// The policy's means for the gathered batch.
        fn policyForward(self: *Self) void {
            const inputs_at: u32 = self.at.batch_rows + self.shape.told_width;
            self.policy_pass.forward(self.pipe, inputs_at, self.shape.rowWidth());
        }

        /// The gathered batch's gradient at each of the policy's weights (`study`).
        pub fn policyGradient(self: *Self, settings: Settings) void {
            const batch: u32 = self.shape.batch_rows;
            self.policyForward();
            self.pipe.params = .{
                .rows = batch,
                .out_dim = self.shape.choice_width,
                .x_off = self.at.batch_choices,
                .y_off = self.policy_pass.outputsOffset(),
                .t_off = self.at.batch_likely,
                .w_off = self.log_spreads_at,
                .dy_off = self.at.policy_gradient,
                .clip = settings.clip,
            };
            self.pipe.run("ppo_mean_grad", batch * self.shape.choice_width);
            const inputs_at: u32 = self.at.batch_rows + self.shape.told_width;
            const stride: u32 = self.shape.rowWidth();
            self.policy_pass.backward(self.pipe, batch, inputs_at, stride, self.at.policy_gradient, .overwrite);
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
        fn measureChange(
            self: *Self,
            answers: Answers,
            order: []const f32,
            settings: Settings,
            studied: *Studied,
        ) !void {
            self.pipe.beginRecording();
            self.policyForward();
            self.pipe.submitRecording();
            const width: usize = self.shape.choice_width;
            var request: Pipe.RangeRequest(.acts) = try self.pipe.requestRange(
                self.gpa,
                .acts,
                self.policy_pass.outputsOffset(),
                _u32(self.means.len),
            );
            request.wait(self.means);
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
            studied.change = change_sum / _f32(order.len);
            studied.clipped_share = _f32(clipped) / _f32(order.len);
        }

        /// The policy's weights as they are now.
        pub fn policyInto(self: *Self, out: []f32) !void {
            var request: Pipe.RangeRequest(.params) =
                try self.pipe.requestRange(self.gpa, .params, self.policy.paramsStart(), self.policyCount());
            request.wait(out);
        }
    };
}
