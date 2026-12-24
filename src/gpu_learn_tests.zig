//! gpu_learn_tests - the GPU learning kit's proofs, on its CPU twin.
//!
//! These import the kernel module `src/gpu/zn_mlp.zig` BY PATH, so they cannot live in any file
//! of the `zimr` module: a page that registers the kit's kernels gets it as a NAMED module, and
//! Zig refuses one file in two modules of a compilation ("file exists in modules 'zn_mlp' and
//! 'zimr'"). `robot_gym` keeps only the generic `GpuPpoOn(M)`; this root instantiates it.

const std = @import("std");
const report = @import("test_report.zig");
const zm = @import("zm");
const gapInUnits = zm.gapInUnits;
const zn = @import("zn");
const zrl = @import("zrl");
const gym = @import("robot_gym.zig");
const zn_mlp = @import("gpu/zn_mlp.zig");
/// The XOR network's kernels - the phone's GPU confidence test runs them beside the robot.
const zn_train = @import("gpu/zn_train.zig");
const compute_host = @import("compute_host.zig");
const bmpc_kit = @import("robot_bmpc_kit.zig");
const latent_kit = @import("robot_latent_kit.zig");
const rbt = @import("robot");
const kit_mlp = @import("kit_mlp.zig");
const bmpc = @import("robot_bmpc.zig");
/// The walk's text and Geno's bind pose the flow tests read (`test_assets` in build.zig).
const assets = @import("assets");

const Allocator = std.mem.Allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectApproxEqRel = std.testing.expectApproxEqRel;
const expectError = std.testing.expectError;
const Io = std.Io;
const Random = std.Random;
const ArenaAllocator = std.heap.ArenaAllocator;
const testing_allocator = std.testing.allocator;
const _f32 = zm._f32;
const _f64 = zm._f64;
const clamp = zm.clamp;
const nan = zm.nan;
const inf = zm.inf;
const pi = zm.pi;
const Vec = zm.Vec;
const pow = zm.pow;
const _u32 = zm._u32;
const splat = zm.splat;
const Layer = gym.Layer;
const AdamSet = gym.AdamSet;

const lab = @import("robot_lab.zig");
const ppo_track = @import("robot_ppo_track.zig");
const track_env = @import("robot_track_env.zig");
const character_flow = @import("character_flow.zig");
const character_flow_kit = @import("character_flow_kit.zig");
const motion_code = @import("motion_code.zig");
const robot_imaginer = @import("robot_imaginer.zig");
const trainer_sizes = @import("gpu/zn_mlp_sizes_trainer.zig");
const codecs = @import("codecs.zig");
const expectEqualSlices = std.testing.expectEqualSlices;
const ArrayList = std.ArrayList;
const sortSlice = std.mem.sort;
const eql = std.mem.eql;
const sliceAsBytes = std.mem.sliceAsBytes;
const expectEqualDeep = std.testing.expectEqualDeep;

/// The learner on the kit as this file imports it.
const GpuPpo = gym.GpuPpoOn(zn_mlp);

test "gpu learn: G1 - zn_mlp's kernels train a two-layer net exactly as zimrnum's graph does" {
    // *** THE PROOF THE GPU TRAINER STANDS ON, as `zimrnum_train` proved its XOR net: the same
    // network (5 -> 16 tanh -> 1, batch 8, MSE) trained 20 Adam steps both ways from the same
    // weights - zimrnum's CPU graph with `zn.adamStep`, and `zn_mlp`'s kernels on their CPU
    // twin through `z.Compute(...).initCpu()`, dispatched in dependency order exactly as the
    // GPU will run them. Every loss and the final weights must agree to float precision.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const rows: usize = 8;
    const n_in: usize = 5;
    const hidden: usize = 16;
    var init_rng: Random.DefaultPrng = .init(11);
    const random: Random = init_rng.random();

    // -- The CPU reference: zimrnum's graph, Adam. --
    var l1: Layer = try .init(arena, random, n_in, hidden, 1.0);
    var l2: Layer = try .init(arena, random, hidden, 1, 1.0);
    const x: zn.Tensor(f32) = try .alloc(arena, &.{ rows, n_in });
    const t: zn.Tensor(f32) = try .alloc(arena, &.{ rows, 1 });
    for (x.data) |*v| {
        v.* = 2.0 * random.float(f32) - 1.0;
    }
    for (t.data) |*v| {
        v.* = 2.0 * random.float(f32) - 1.0;
    }
    const ones_t: zn.Tensor(f32) = try .alloc(arena, &.{ rows, 1 });
    @memset(ones_t.data, 1.0);
    var graph: zn.Graph(f32) = .init(arena);
    const xv: zn.Var = try graph.constant(x);
    const tv: zn.Var = try graph.constant(t);
    const ones: zn.Var = try graph.constant(ones_t);
    const h: zn.Var = try graph.tanh(try l1.apply(&graph, xv, ones));
    const y: zn.Var = try l2.apply(&graph, h, ones);
    const loss: zn.Var = try graph.mseLoss(y, tv);
    var adam_cpu: AdamSet = try .init(arena, &.{ l1.w, l1.b, l2.w, l2.b });

    // -- The kit, on its CPU twin: the same weights, the same data, at host offsets. --
    const M = zn_mlp;
    var pipe: compute_host.Compute(M) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = M.config.max;
    const w1_off: u32 = 0;
    const w2_off: u32 = @intCast(n_in * hidden + hidden);
    const param_count: u32 = w2_off + _u32(hidden + 1);
    const x_off: u32 = 0;
    const t_off: u32 = @intCast(rows * n_in);
    const h_off: u32 = t_off + _u32(rows);
    const y_off: u32 = h_off + _u32(rows * hidden);
    const dy_off: u32 = 0;
    const dh_off: u32 = @intCast(rows);
    const par: []f32 = try arena.alloc(f32, param_count);
    @memcpy(par[w1_off..][0 .. n_in * hidden], l1.w.data);
    @memcpy(par[n_in * hidden ..][0..hidden], l1.b.data);
    @memcpy(par[w2_off..][0..hidden], l2.w.data);
    par[w2_off + hidden] = l2.b.data[0];
    pipe.upload(.params, par);
    const acts: []f32 = try arena.alloc(f32, rows * n_in + rows);
    @memcpy(acts[0 .. rows * n_in], x.data);
    @memcpy(acts[rows * n_in ..], t.data);
    pipe.upload(.acts, acts);
    const zeros_buf: []f32 = try arena.alloc(f32, param_count);
    @memset(zeros_buf, 0.0);
    pipe.upload(.adam_m, zeros_buf);
    pipe.upload(.adam_v, zeros_buf);

    const Layer1 = M.Params{ .rows = @intCast(rows), .in_dim = @intCast(n_in), .out_dim = @intCast(hidden) };
    var worst_loss_gap: f32 = 0.0;
    for (1..21) |step| {
        // CPU reference step.
        try graph.recompute();
        try graph.backward(loss);
        const cpu_loss: f32 = graph.valueOf(loss).data[0];
        try adam_cpu.apply(&graph, &.{ l1.w, l1.b, l2.w, l2.b }, &.{ l1.w_var, l1.b_var, l2.w_var, l2.b_var }, 1.0e-2);

        // The kit's step, in the order the GPU will run it.
        var p1: M.Params = Layer1;
        p1.act = @backingInt(M.Act.tanh);
        p1.x_off = x_off;
        p1.y_off = h_off;
        p1.w_off = w1_off;
        p1.dy_off = dh_off;
        var p2: M.Params = .{ .rows = @intCast(rows), .in_dim = @intCast(hidden), .out_dim = 1 };
        p2.x_off = h_off;
        p2.y_off = y_off;
        p2.t_off = t_off;
        p2.w_off = w2_off;
        p2.dy_off = dy_off;
        p2.dx_off = dh_off;
        pipe.params = p1;
        pipe.run("dense_fwd", @intCast(rows * hidden));
        pipe.params = p2;
        pipe.run("dense_fwd", @intCast(rows));
        pipe.run("mse_value", 1);
        pipe.run("mse_bwd", @intCast(rows));
        pipe.run("dense_bwd_w", @intCast(hidden + 1));
        pipe.run("dense_bwd_x", @intCast(rows * hidden));
        pipe.params = p1;
        pipe.run("act_bwd", @intCast(rows * hidden));
        pipe.run("dense_bwd_w", @intCast(n_in * hidden + hidden));
        // Adam's bias corrections as zimrnum's Adam forms them, for the kernel's default betas.
        const kernel_defaults: zn_mlp.Params = .{};
        const corrections: zn.AdamCorrections(f32) = zn.adamCorrectionMultipliers(
            f32,
            kernel_defaults.beta1,
            kernel_defaults.beta2,
            step,
        );
        pipe.params = .{
            .w_off = 0,
            .count = param_count,
            .rate = 1.0e-2,
            .correction1 = corrections.first,
            .correction2 = corrections.second,
        };
        pipe.run("adam", param_count);
        const kit_loss: f32 = (pipe.readLatest(.loss) orelse return error.NoReadback)[0];
        worst_loss_gap = @max(worst_loss_gap, gapInUnits(kit_loss, cpu_loss, 1.0));
    }
    const kit_params: []const f32 = pipe.readLatest(.params) orelse return error.NoReadback;
    var worst_weight_gap: f32 = 0.0;
    for (l1.w.data, 0..) |w, i| {
        worst_weight_gap = @max(worst_weight_gap, gapInUnits(w, kit_params[w1_off + i], 1.0));
    }
    for (l2.w.data, 0..) |w, i| {
        worst_weight_gap = @max(worst_weight_gap, gapInUnits(w, kit_params[w2_off + i], 1.0));
    }
    report.print("\n  G1 parity, 20 Adam steps: worst loss gap {e:.2}, worst weight gap {e:.2}\n", .{
        worst_loss_gap,
        worst_weight_gap,
    });
    try expect(worst_loss_gap < 1.0e-5);
    try expect(worst_weight_gap < 1.0e-5);
}

test "gpu learn: D5 step 3a - cloning on the kit is the graph's, step for step; log-std and value untouched" {
    // The clone's proof, in G1's manner: GPU PPO's `cloneMinibatch` (the policy half of PPO's update, with
    // `mse_bwd` for the PPO head and Adam over the policy's layers only) against zimrnum's graph of the SAME
    // three-layer tanh policy, from the kit's own initial weights, on the same rows: 10 steps both ways, and
    // the weights must agree to float precision. And what cloning must NOT touch - the log-std row and the
    // value net - must come out bit for bit as they went in.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const n_obs: usize = 7;
    const n_act: usize = 3;
    const hidden: usize = 16;
    const rows: usize = 8;
    const rate: f32 = 1.0e-2;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    var ppo: GpuPpo = try .init(gpa, &pipe, n_obs, n_act, .{
        .hidden = hidden,
        .rows = rows,
        .learning_rate = rate,
        .seed = 3,
    });
    defer ppo.deinit(gpa);
    const start: []f32 = try arena.dupe(f32, ppo.cpu_params);

    // The graph: the same three layers, from the kit's weights.
    var init_rng: Random.DefaultPrng = .init(1);
    const random: Random = init_rng.random();
    var l1: Layer = try .init(arena, random, n_obs, hidden, 1.0);
    var l2: Layer = try .init(arena, random, hidden, hidden, 1.0);
    var l3: Layer = try .init(arena, random, hidden, n_act, 1.0);
    const layers = [_]*Layer{ &l1, &l2, &l3 };
    const ins = [_]usize{ n_obs, hidden, hidden };
    const outs = [_]usize{ hidden, hidden, n_act };
    for (layers, ins, outs, 0..) |layer, in_dim, out_dim, i| {
        const at: usize = ppo.p_off[i];
        @memcpy(layer.w.data, start[at..][0 .. in_dim * out_dim]);
        @memcpy(layer.b.data, start[at + in_dim * out_dim ..][0..out_dim]);
    }
    const x: zn.Tensor(f32) = try .alloc(arena, &.{ rows, n_obs });
    const t: zn.Tensor(f32) = try .alloc(arena, &.{ rows, n_act });
    for (x.data) |*v| {
        v.* = 2.0 * random.float(f32) - 1.0;
    }
    for (t.data) |*v| {
        v.* = 2.0 * random.float(f32) - 1.0;
    }
    const ones_t: zn.Tensor(f32) = try .alloc(arena, &.{ rows, 1 });
    @memset(ones_t.data, 1.0);
    var graph: zn.Graph(f32) = .init(arena);
    const xv: zn.Var = try graph.constant(x);
    const tv: zn.Var = try graph.constant(t);
    const ones: zn.Var = try graph.constant(ones_t);
    const h1: zn.Var = try graph.tanh(try l1.apply(&graph, xv, ones));
    const h2: zn.Var = try graph.tanh(try l2.apply(&graph, h1, ones));
    const y: zn.Var = try l3.apply(&graph, h2, ones);
    const loss: zn.Var = try graph.mseLoss(y, tv);
    const tensors = [_]zn.Tensor(f32){ l1.w, l1.b, l2.w, l2.b, l3.w, l3.b };
    var adam_cpu: AdamSet = try .init(arena, &tensors);
    var first_loss: f32 = 0.0;
    var last_loss: f32 = 0.0;
    for (0..10) |step| {
        try graph.recompute();
        try graph.backward(loss);
        last_loss = graph.valueOf(loss).data[0];
        if (step == 0) {
            first_loss = last_loss;
        }
        try adam_cpu.apply(&graph, &tensors, &.{ l1.w_var, l1.b_var, l2.w_var, l2.b_var, l3.w_var, l3.b_var }, rate);
        ppo.cloneMinibatch(x.data, t.data);
    }
    const kit: []const f32 = pipe.readLatest(.params) orelse return error.NoReadback;
    var worst: f32 = 0.0;
    for (layers, ins, outs, 0..) |layer, in_dim, out_dim, i| {
        const at: usize = ppo.p_off[i];
        for (layer.w.data, kit[at..][0 .. in_dim * out_dim]) |a, b| {
            worst = @max(worst, gapInUnits(a, b, 1.0));
        }
        for (layer.b.data, kit[at + in_dim * out_dim ..][0..out_dim]) |a, b| {
            worst = @max(worst, gapInUnits(a, b, 1.0));
        }
    }
    var untouched: bool = true;
    for (start[ppo.log_std_off..ppo.param_count], kit[ppo.log_std_off..ppo.param_count]) |a, b| {
        untouched = untouched and a == b;
    }
    report.print("\n  D5 3a: 10 clone steps - kit vs graph weights at most {e:.2} apart; loss {d:.4} -> {d:.4}; " ++
        "log-std and value untouched: {}\n", .{ worst, first_loss, last_loss, untouched });
    try expect(worst < 1.0e-5);
    try expect(untouched);
    try expect(last_loss < first_loss);
}

test "gpu learn: GPU PPO (on the kit's CPU twin) learns the cartpole hold" {
    // ** THE LEARNER THE CARTPOLE PAGE WILL RUN, proven before the page exists: PPO whose update
    // is the zn_mlp kit (here its CPU twin - the same kernels a GPU runs), acting on the CPU.
    // zimrnum's continuous cartpole, task `.hold`, +-10 N, episodes capped at 500. 16 envs x 64
    // steps an iteration, GAE(0.99, 0.95), advantages normalised, 4 epochs of 256-row minibatches.
    // ~20 s: a learning run, gated like its siblings (G1's parity is the fast proof of the kit).
    const options = @import("build_options");
    const slow: bool = comptime @hasDecl(options, "slow_tests") and options.slow_tests;
    if (!slow) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    var ppo: GpuPpo = try .init(gpa, &pipe, zrl.cartpole_state_dim, zrl.cartpole_action_dim, .{});
    defer ppo.deinit(gpa);
    const envs: usize = 16;
    const horizon: usize = 64;
    const samples: usize = envs * horizon;
    var states: [16]zrl.CartpoleState(f32) = undefined;
    var lengths: [16]u32 = @splat(0);
    var episode_counter: u32 = 0;
    for (&states) |*st| {
        st.* = zrl.cartpoleTaskReset(f32, zn.Rng.init(1), episode_counter, .hold);
        episode_counter += 1;
    }
    const obs_all: []f32 = try gpa.alloc(f32, samples * 4);
    defer gpa.free(obs_all);
    const act_all: []f32 = try gpa.alloc(f32, samples);
    defer gpa.free(act_all);
    const logp_all: []f32 = try gpa.alloc(f32, samples);
    defer gpa.free(logp_all);
    const advantages: []f64 = try gpa.alloc(f64, samples);
    defer gpa.free(advantages);
    const returns: []f64 = try gpa.alloc(f64, samples);
    defer gpa.free(returns);
    var rollout: zrl.RolloutBuffer = try .init(gpa, samples);
    defer rollout.deinit(gpa);
    var rng: Random.DefaultPrng = .init(5);
    const random: Random = rng.random();
    var order: [1024]u32 = undefined;
    for (&order, 0..) |*o, i| {
        o.* = @intCast(i);
    }
    report.print("\n  GPU PPO (CPU twin) on the cartpole hold (cap 500):\n", .{});
    for (0..40) |iteration| {
        rollout.len = 0;
        var finished: u32 = 0;
        var finished_steps: u64 = 0;
        // Env-major segments: each env's `horizon` steps together, cut with a bootstrap at the end.
        for (0..envs) |e| {
            for (0..horizon) |t| {
                const row: usize = e * horizon + t;
                var obs: [4]f32 = undefined;
                try zrl.cartpoleObserve(f32, states[e], &obs);
                @memcpy(obs_all[row * 4 ..][0..4], &obs);
                var action: [1]f32 = undefined;
                logp_all[row] = ppo.act(&obs, &action, random);
                act_all[row] = action[0];
                const v_now: f32 = ppo.value(&obs);
                const stepped = zrl.cartpoleTaskStep(f32, states[e], 10.0 * clamp(action[0], -1.0, 1.0), .hold);
                lengths[e] += 1;
                const capped: bool = !stepped.failed and lengths[e] >= 500;
                const segment_end: bool = t == horizon - 1;
                var v_next: f32 = 0.0;
                if (!stepped.failed) {
                    var next_obs: [4]f32 = undefined;
                    try zrl.cartpoleObserve(f32, stepped.state, &next_obs);
                    v_next = ppo.value(&next_obs);
                }
                const truncated: bool = capped or (segment_end and !stepped.failed);
                try rollout.record(stepped.reward, v_now, v_next, stepped.failed, truncated, logp_all[row]);
                states[e] = stepped.state;
                if (stepped.failed or capped) {
                    finished += 1;
                    finished_steps += lengths[e];
                    lengths[e] = 0;
                    states[e] = zrl.cartpoleTaskReset(f32, zn.Rng.init(1), episode_counter, .hold);
                    episode_counter += 1;
                }
            }
        }
        try zrl.gae(rollout.steps[0..rollout.len], 0.99, 0.95, advantages, returns);
        try zrl.normalizeAdvantages(f64, advantages, 1.0e-8);
        // 4 epochs of shuffled 256-row minibatches, each one kit step.
        for (0..4) |_| {
            random.shuffle(u32, order[0..samples]);
            var start: usize = 0;
            while (start < samples) : (start += ppo.options.rows) {
                const block: GpuPpo.Staged = ppo.stage();
                for (0..ppo.options.rows) |i| {
                    const src: usize = order[start + i];
                    @memcpy(block.obs[i * 4 ..][0..4], obs_all[src * 4 ..][0..4]);
                    block.act[i] = act_all[src];
                    block.old[i] = logp_all[src];
                    block.adv[i] = @floatCast(advantages[src]);
                    block.ret[i] = @floatCast(returns[src]);
                }
                ppo.trainMinibatch();
            }
        }
        _ = ppo.syncWeights();
        if (iteration % 5 == 4) {
            const mean_length: f32 = if (finished > 0) _f32(finished_steps) / _f32(finished) else 500.0;
            report.print("    iteration {d:>2} ({d:>5} samples): {d:>3} " ++
                "episodes finished, mean length {d:>6.1}\n", .{
                iteration + 1, (iteration + 1) * samples, finished, mean_length,
            });
        }
    }
}

/// SAC's update on the kit as this file imports it.
const GpuSac = gym.GpuSacOn(zn_mlp);

test "gpu learn: S2 - the kit's SAC update is SacAgent's, update for update" {
    // *** THE PROOF S2 STANDS ON, as G1's was for the layer kit: `SacAgent` (zimrnum's CPU
    // graphs) and the kit's SAC (on its CPU twin, dispatched exactly as a GPU runs it), from the
    // same weights, fed the same batches and the same noise for 5 updates. Two action dimensions,
    // so the per-dimension paths are exercised; a raised learning rate, so the updates move the
    // weights far enough to disagree if anything is wrong. Every parameter group must agree.
    const gpa: Allocator = testing_allocator;
    const n_obs: usize = 4;
    const n_act: usize = 2;
    const batch: usize = 8;
    const agent: *gym.SacAgent = try .init(gpa, n_obs, n_act, .{
        .hidden = 16,
        .batch = batch,
        .replay_capacity = 64,
        .warmup = 0,
        .learning_rate = 1.0e-2,
        .seed = 3,
    });
    defer agent.deinit();
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    var sac: GpuSac = try .initFrom(gpa, &pipe, agent);
    defer sac.deinit(gpa);
    // What the weights were, to prove below that the updates MOVED them - tiny gaps between
    // two learners that both did nothing would prove nothing.
    const start: []f32 = try gpa.dupe(f32, sac.readParams() orelse return error.NoReadback);
    defer gpa.free(start);
    var rng: Random.DefaultPrng = .init(9);
    const random: Random = rng.random();
    const width: usize = 2 * n_obs + n_act + 2;
    var rows: [batch * width]f32 = undefined;
    var next_noise: [batch * n_act]f32 = undefined;
    var actor_noise: [batch * n_act]f32 = undefined;
    for (0..5) |_| {
        for (0..batch) |i| {
            const row: []f32 = rows[i * width ..][0..width];
            for (row) |*v| {
                v.* = 2.0 * random.float(f32) - 1.0;
            }
            // The last column is the bootstrap discount: 0 for a termination, gamma otherwise.
            row[width - 1] = if (i % 4 == 0) 0.0 else 0.99;
        }
        for (&next_noise) |*v| {
            v.* = random.floatNorm(f32);
        }
        for (&actor_noise) |*v| {
            v.* = random.floatNorm(f32);
        }
        try agent.updateWith(&rows, &next_noise, &actor_noise);
        sac.updateWith(&rows, &next_noise, &actor_noise);
    }
    const gpu: []const f32 = sac.readParams() orelse return error.NoReadback;
    const gaps: GpuSac.Gaps = sac.gapsTo(agent, gpu);
    report.print("\n  S2 parity, 5 SAC updates: actor {e:.2}, log-std {e:.2}, log-alpha {e:.2}, " ++
        "critics {e:.2}, targets {e:.2}\n", .{
        gaps.actor, gaps.log_std, gaps.log_alpha, gaps.critics, gaps.targets,
    });
    try expect(gaps.actor < 1.0e-4 and gaps.log_std < 1.0e-4 and gaps.log_alpha < 1.0e-4);
    try expect(gaps.critics < 1.0e-4 and gaps.targets < 1.0e-4);
    var moved_actor: f32 = 0.0;
    for (start[sac.actor[0]..][0..sac.actor_count], gpu[sac.actor[0]..][0..sac.actor_count]) |a, b| {
        moved_actor = @max(moved_actor, gapInUnits(a, b, 1.0));
    }
    var moved_critics: f32 = 0.0;
    for (start[sac.q1[0]..][0..sac.critic_count], gpu[sac.q1[0]..][0..sac.critic_count]) |a, b| {
        moved_critics = @max(moved_critics, gapInUnits(a, b, 1.0));
    }
    report.print("  moved: actor {d:.4}, critics {d:.4}\n", .{ moved_actor, moved_critics });
    try expect(moved_actor > 1.0e-3 and moved_critics > 1.0e-3);
}

const st_mod = @import("robot_supertrack.zig");
/// SuperTrack's training steps on the kit as this file imports it.
const StKit = st_mod.SuperTrackKitOn(zn_mlp);

fn stParity(fused: bool) !void {
    // *** AS S2 WAS FOR SAC: `robot_supertrack.SuperTrack` (zimrnum's graph) and the kit's
    // SuperTrack (its CPU twin, dispatched exactly as a GPU runs it), from the same weights, fed
    // the same windows, start states and noise for 4 iterations of (world step, policy step), at
    // a raised learning rate. Both networks must agree - while their weights MOVE.
    const gpa: Allocator = testing_allocator;
    const options: st_mod.Options = .{
        .batch = 8,
        .hidden = 16,
        .wm_window = 4,
        .policy_window = 6,
        .wm_rate = 1.0e-2,
        .policy_rate = 1.0e-2,
    };
    const graph: *st_mod.SuperTrack = try .init(gpa, options);
    defer graph.deinit();
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    var kit: StKit = try .initFrom(gpa, &pipe, graph);
    defer kit.deinit();
    const start: []f32 = try gpa.dupe(f32, kit.readParams() orelse return error.NoReadback);
    defer gpa.free(start);
    var rng: Random.DefaultPrng = .init(21);
    const random: Random = rng.random();
    const b: usize = options.batch;
    const states: []f32 = try gpa.alloc(f32, b * (options.wm_window + 1) * 4);
    defer gpa.free(states);
    const forces: []f32 = try gpa.alloc(f32, b * options.wm_window);
    defer gpa.free(forces);
    const starts: []f32 = try gpa.alloc(f32, b * 4);
    defer gpa.free(starts);
    const noise: []f32 = try gpa.alloc(f32, options.policy_window * b);
    defer gpa.free(noise);
    for (0..4) |_| {
        for (states) |*v| {
            v.* = 0.3 * (2.0 * random.float(f32) - 1.0);
        }
        for (forces) |*v| {
            v.* = 2.0 * random.float(f32) - 1.0;
        }
        for (starts) |*v| {
            v.* = 0.2 * (2.0 * random.float(f32) - 1.0);
        }
        for (noise) |*v| {
            v.* = random.floatNorm(f32);
        }
        _ = try graph.trainWorldWith(states, forces);
        _ = try graph.trainPolicyWith(starts, noise);
        if (fused) {
            kit.trainWorldFused(states, forces);
            kit.trainPolicyFused(starts, noise);
        } else {
            kit.trainWorldWith(states, forces);
            kit.trainPolicyWith(starts, noise);
        }
    }
    const now: []const f32 = kit.readParams() orelse return error.NoReadback;
    const gaps: [2]f32 = kit.gapsTo(graph, now);
    var moved_policy: f32 = 0.0;
    for (start[0..kit.pol_count], now[0..kit.pol_count]) |a, c| {
        moved_policy = @max(moved_policy, gapInUnits(a, c, 1.0));
    }
    var moved_world: f32 = 0.0;
    for (start[kit.wm[0]..][0..kit.wm_count], now[kit.wm[0]..][0..kit.wm_count]) |a, c| {
        moved_world = @max(moved_world, gapInUnits(a, c, 1.0));
    }
    report.print("\n  SuperTrack kit parity ({s}), 4 iterations: policy {e:.2}, world {e:.2}; " ++
        "moved policy {d:.4}, world {d:.4}\n", .{
        if (fused) "fused" else "per-layer", gaps[0], gaps[1], moved_policy, moved_world,
    });
    try expect(gaps[0] < 1.0e-4 and gaps[1] < 1.0e-4);
    try expect(moved_policy > 1.0e-3 and moved_world > 1.0e-3);
}

test "gpu learn: SuperTrack on the kit is the graph's, step for step" {
    // *** AS S2 WAS FOR SAC: `robot_supertrack.SuperTrack` (zimrnum's graph) and the kit's
    // SuperTrack (its CPU twin, dispatched exactly as a GPU runs it), from the same weights, fed
    // the same windows, start states and noise for 4 iterations of (world step, policy step), at
    // a raised learning rate - both the per-layer path (~1,050 dispatches an iteration) and the
    // FUSED one (8). Both networks must agree - while their weights MOVE.
    try stParity(false);
    try stParity(true);
}

fn stCartpole(fused: bool) !void {
    // The kit training the real task end to end, at the full configuration (batch 32, windows
    // 8 / 32): the graph SuperTrack only gathers and samples (its buffer, its gym, its CPU
    // policy forward, fed the kit's policy after every step); the KIT does all the training.
    // The same gym, pushes and evaluation as robot_supertrack's own run - and the milliseconds
    // an iteration, which decide whether a page can afford it.
    const gpa: Allocator = testing_allocator;
    const options: st_mod.Options = .{};
    const host: *st_mod.SuperTrack = try .init(gpa, options);
    defer host.deinit();
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    var kit: StKit = try .initFrom(gpa, &pipe, host);
    defer kit.deinit();
    const io: Io = std.testing.io;
    var states: [8]zrl.CartpoleState(f32) = undefined;
    var steps: [8]u32 = @splat(0);
    var segments: [8]u32 = undefined;
    var next_segment: u32 = 0;
    var episode: u32 = 0;
    for (0..8) |e| {
        states[e] = zrl.cartpoleTaskReset(f32, zn.Rng.init(7), episode, .hold);
        episode += 1;
        segments[e] = next_segment;
        next_segment += 1;
    }
    const baseline: f32 = st_mod.evaluate(null, 10, 99);
    var train_ns: i96 = 0;
    var trained: u32 = 0;
    var final_eval: f32 = 0.0;
    report.print("\n  SuperTrack on the kit's CPU twin ({s}), real cartpole (baseline {d:.1}):\n", .{
        if (fused) "fused" else "per-layer",
        baseline,
    });
    for (1..2001) |iteration| {
        for (0..4) |_| {
            for (0..8) |e| {
                if (steps[e] > 0 and steps[e] % st_mod.push_every == 0) {
                    states[e].pole_rate_rad += st_mod.push_size * (2.0 * host.rng.random().float(f32) - 1.0);
                    segments[e] = next_segment;
                    next_segment += 1;
                }
                const force: f32 = host.act(st_mod.fromCartpole(states[e]), true);
                host.remember(e, st_mod.fromCartpole(states[e]), force, segments[e]);
                const stepped = zrl.cartpoleContinuousStep(f32, states[e], force);
                steps[e] += 1;
                if (stepped.failed or steps[e] >= st_mod.episode_cap) {
                    states[e] = zrl.cartpoleTaskReset(f32, zn.Rng.init(7), episode, .hold);
                    episode += 1;
                    steps[e] = 0;
                    segments[e] = next_segment;
                    next_segment += 1;
                } else {
                    states[e] = stepped.state;
                }
            }
        }
        if (host.sampleWorldBatch() and host.samplePolicyBatch()) {
            const started: Io.Timestamp = Io.Clock.now(.awake, io);
            if (fused) {
                kit.trainWorldFused(host.stage_states, host.stage_forces);
                kit.trainPolicyFused(host.stage_starts, host.stage_noise);
            } else {
                kit.trainWorldWith(host.stage_states, host.stage_forces);
                kit.trainPolicyWith(host.stage_starts, host.stage_noise);
            }
            const params_: []const f32 = kit.readParams() orelse return error.NoReadback;
            train_ns += Io.Clock.now(.awake, io).nanoseconds - started.nanoseconds;
            trained += 1;
            host.loadPolicy(params_, kit.pol);
        }
        if (iteration % 500 == 0) {
            final_eval = st_mod.evaluate(host, 10, 99);
            report.print("    iteration {d:>4}: REAL episodes {d:.1} steps\n", .{ iteration, final_eval });
            // The claim is "it gets past the bar within 2,000 iterations": stop once it has, unless the table is
            // asked for, which wants the whole curve.
            const cleared: bool = final_eval > baseline * 4.0;
            if (cleared and !report.requested()) {
                break;
            }
        }
    }
    const ms: f64 = _f64(train_ns) / 1.0e6 / _f64(@max(trained, 1));
    report.print("    the kit's CPU twin: {d:.2} ms an iteration " ++
        "(world step + policy step, batch 32, windows 8/32)\n", .{ms});
    try expect(final_eval > baseline * 4.0);
}

test "gpu learn: SuperTrack FUSED on the kit's CPU twin holds the real cartpole - and its cost" {
    // The kit training the real task end to end on the FUSED path (8 dispatches an iteration),
    // full configuration: the graph SuperTrack only gathers and samples; the kit trains. The
    // same gym, pushes and evaluation as robot_supertrack's own run, and the ms an iteration.
    // ~30 s: a learning run, gated like its siblings (the fused PARITY test is the fast proof).
    const options = @import("build_options");
    const slow: bool = comptime @hasDecl(options, "slow_tests") and options.slow_tests;
    if (!slow) {
        return error.SkipZigTest;
    }
    try stCartpole(true);
}

test "gpu learn: SuperTrack per-layer on the kit's CPU twin holds the real cartpole - and its cost" {
    // The same on the per-layer path (~1,050 dispatches an iteration): slow, and superseded by
    // the fused path for training - kept as the reference the fused path was measured against.
    const options = @import("build_options");
    const slow: bool = comptime @hasDecl(options, "slow_tests") and options.slow_tests;
    if (!slow) {
        return error.SkipZigTest;
    }
    // PARKED (Oct 12): superseded by the fused path, which still runs; this is the reference it was
    // measured against. `-Dslow-tests -Dparked-tests` runs it; see `report.parked`.
    if (report.parked()) {
        return error.SkipZigTest;
    }
    try stCartpole(false);
}

/// The rate `geno_track`'s XOR confidence test trains at - one that never diverges (checked above).
const xor_page_rate: f32 = 0.2;

test "gpu learn: XOR on zn_train's CPU twin over long runs - does the loss stay finite?" {
    // Observed on a phone: `geno_track`'s XOR confidence test drove the loss to 0 and then NaN inside 2,000-step runs.
    // The same kernels on their CPU twin, as the page drives them: eight seeds x 2,000 steps, the loss checked
    // at EVERY step. Finite throughout: the NaN is the GPU's (driver, precision), not the algorithm's. Not: the
    // algorithm's, and the first step it happens at says where to look.
    const samples: u32 = 4;
    const inputs: u32 = 2;
    const hidden: u32 = 4;
    const outputs: u32 = 1;
    const param_count: usize = inputs * hidden + hidden + hidden * outputs + outputs;
    const data = [_]f32{ 0, 0, 0, 1, 1, 0, 1, 1 } ++ [_]f32{ 0, 1, 1, 0 };
    // Rate 0.5 (zimrnum_train's) first - the phone's - then the candidates for a rate that never diverges.
    for ([_]f32{ 0.5, 0.2, 0.1 }) |rate| {
        var bad_runs: usize = 0;
        var converged: usize = 0;
        for (1..9) |seed| {
            var pipe: compute_host.Compute(zn_train) = .initCpu();
            defer pipe.deinit();
            pipe.element_count = samples * hidden;
            pipe.params = .{ .samples = samples, .inputs = inputs, .hidden = hidden, .outputs = outputs, .rate = rate };
            pipe.upload(.inputs, &data);
            var weights: [param_count]f32 = undefined;
            var rng: Random.DefaultPrng = .init(seed);
            for (&weights, 0..) |*w, i| {
                const bias: bool = (i >= inputs * hidden and i < inputs * hidden + hidden) or i == param_count - 1;
                w.* = if (bias) 0.0 else rng.random().floatNorm(f32);
            }
            pipe.upload(.params, &weights);
            var first_bad: ?usize = null;
            var last: f32 = 0.0;
            var best: f32 = 1.0e30;
            for (0..2000) |k| {
                pipe.params.step = @intCast(k);
                pipe.run("fwd_hidden", samples * hidden);
                pipe.run("fwd_out", samples * outputs);
                pipe.run("loss_value", 1);
                pipe.run("loss_grad", samples * outputs);
                pipe.run("bwd_w2", hidden * outputs);
                pipe.run("bwd_h", samples * hidden);
                pipe.run("bwd_w1", inputs * hidden);
                pipe.run("step", @intCast(param_count));
                const loss: []const f32 = pipe.readLatest(.loss) orelse continue;
                last = loss[0];
                if (!(last == last and @abs(last) < 1.0e30)) {
                    first_bad = k;
                    break;
                }
                best = @min(best, last);
            }
            if (first_bad != null) {
                bad_runs += 1;
            }
            if (best < 0.01) {
                converged += 1;
            }
        }
        report.print("{s}  XOR on the CPU twin, rate {d:.1}: {d} of 8 runs converged (< 0.01), " ++
            "{d} went non-finite\n", .{
            if (rate == 0.5) "\n" else "",
            rate,
            converged,
            bad_runs,
        });
        // The page's rate must never diverge; 0.5 is kept in the sweep as the phone's evidence.
        if (rate == xor_page_rate) {
            try expect(bad_runs == 0);
        }
    }
}

test "gpu learn: a PPO actor's policy file acts as PPO acts, bit for bit - normalised, through its layers, clamped" {
    const gpa: Allocator = testing_allocator;
    const n_obs: usize = 7;
    const n_act: usize = 3;
    const hidden: usize = 16;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    var ppo: GpuPpo = try .init(gpa, &pipe, n_obs, n_act, .{ .hidden = hidden, .rows = 8, .seed = 5 });
    defer ppo.deinit(gpa);
    // The normaliser's statistics, made up: a mean and a spread that differ from input to input.
    const observations_seen: u64 = 1000;
    var observation_means: [n_obs]f64 = undefined;
    var observation_squared_deviation_sums: [n_obs]f64 = undefined;
    for (&observation_means, &observation_squared_deviation_sums, 0..) |*mean, *m2, input_index| {
        const spread: f64 = 0.5 + 0.2 * _f64(input_index);
        mean.* = 0.3 * _f64(input_index) - 1.0;
        m2.* = spread * spread * _f64(observations_seen);
    }
    // PPO's own clamps: its normaliser's, and the controller's range.
    const observation_clamp: f64 = (ppo_track.Options{}).observation_clamp;
    const action_limit: f32 = (track_env.Options{}).action_limit;
    // PPO's normaliser (`zrl.ObsNormalizer`), holding the made-up statistics.
    const ppo_normalizer: zrl.ObsNormalizer = .{
        .mean = &observation_means,
        .m2 = &observation_squared_deviation_sums,
        .count = _f64(observations_seen),
        .clip = observation_clamp,
    };
    var policy: lab.GenoPolicy = try lab.policyOfPpo(gpa, .{
        .kit_parameters = ppo.cpu_params,
        .actor_layer_offsets = ppo.p_off,
        .observation_size = n_obs,
        .hidden_width = hidden,
        .action_size = n_act,
        .observation_normalizer = ppo_normalizer,
        .action_limit = action_limit,
        .action_scale = 0.3,
        .filter_beta = 0.2,
        .decimation = 2,
    });
    defer policy.deinit(gpa);
    // Through its file, as the lab reads it.
    const bytes: []u8 = try lab.PolicyFile.encode(gpa, &policy);
    defer gpa.free(bytes);
    var read_back: lab.GenoPolicy = try lab.PolicyFile.decode(gpa, bytes);
    defer read_back.deinit(gpa);
    var ping: [hidden]f32 = undefined;
    var pong: [hidden]f32 = undefined;
    const scratch: lab.PolicyScratch = .{ .ping = &ping, .pong = &pong };
    var generator: Random.DefaultPrng = .init(11);
    const random: Random = generator.random();
    for (0..20) |_| {
        var observation: [n_obs]f32 = undefined;
        for (&observation) |*value| {
            value.* = 4.0 * random.float(f32) - 2.0;
        }
        // PPO's way: its normaliser, its actor's mean, the watch's clamp.
        var normalized: [n_obs]f32 = observation;
        try ppo_normalizer.applyInPlaceF32(&normalized);
        var ppo_action: [n_act]f32 = undefined;
        ppo.actMean(&normalized, &ppo_action);
        for (&ppo_action) |*component| {
            component.* = clamp(component.*, -action_limit, action_limit);
        }
        var policy_action: [n_act]f32 = undefined;
        lab.policyMeanAction(&read_back, &observation, &.{}, scratch, &policy_action);
        try expectEqualSlices(f32, &ppo_action, &policy_action);
    }
}

/// A slice as a row accessor (`zm.requireRowAccess`), for the tests' own statistics.
const TestRow = struct {
    values: []const f32,

    pub fn at(row: TestRow, index: usize) f32 {
        return row.values[index];
    }
};

/// Where a normed layer's values live in the kit's buffers for the tests: acts and dacts regions, params offsets.
const NormedRegions = struct {
    rows: u32,
    input_width: u32,
    output_width: u32,
    simnorm_group: u32,
    epsilon: f32,
    // params (and grads, laid out alike)
    weights: u32,
    gains: u32,
    // acts
    input: u32,
    linear: u32,
    normalised: u32,
    scaled: u32,
    output: u32,
    inverse_spreads: u32,
    targets: u32,
    acts_end: u32,
    // dacts
    output_gradient: u32,
    scaled_gradient: u32,
    linear_gradient: u32,
    input_gradient: u32,

    fn of(
        rows: u32,
        input_width: u32,
        output_width: u32,
        simnorm_group: u32,
        epsilon: f32,
    ) NormedRegions {
        const block: u32 = rows * output_width;
        const input_block: u32 = rows * input_width;
        const regions: NormedRegions = .{
            .rows = rows,
            .input_width = input_width,
            .output_width = output_width,
            .simnorm_group = simnorm_group,
            .epsilon = epsilon,
            .weights = 0,
            .gains = input_width * output_width + output_width,
            .input = 0,
            .linear = input_block,
            .normalised = input_block + block,
            .scaled = input_block + 2 * block,
            .output = input_block + 3 * block,
            .inverse_spreads = input_block + 4 * block,
            .targets = input_block + 4 * block + rows,
            .acts_end = input_block + 5 * block + rows,
            .output_gradient = 0,
            .scaled_gradient = block,
            .linear_gradient = 2 * block,
            .input_gradient = 3 * block,
        };
        return regions;
    }
};

/// How a normed layer of these tests ends: an activation of each value on its own - Mish or SiLU - or SimNorm over
/// groups of values.
const NormedEnding = enum {
    mish,
    silu,
    simnorm,

    fn of(activation: zn.Activation) NormedEnding {
        return switch (activation) {
            .mish => .mish,
            .silu => .silu,
            else => .simnorm,
        };
    }
};

/// A normed layer's norm and activation on the kit's CPU twin, from the pre-activations already in acts.
fn normedLayerNormAndActivation(
    pipe: *compute_host.Compute(zn_mlp),
    regions: NormedRegions,
    ending: NormedEnding,
) void {
    const rows: u32 = regions.rows;
    const out_dim: u32 = regions.output_width;
    pipe.params = .{
        .rows = rows,
        .out_dim = out_dim,
        .x_off = regions.linear,
        .w_off = regions.gains,
        .z_off = regions.normalised,
        .y_off = regions.scaled,
        .l_off = regions.inverse_spreads,
        .norm_epsilon = regions.epsilon,
    };
    pipe.run("norm_fwd", rows);
    pipe.params = .{
        .rows = rows,
        .out_dim = out_dim,
        .x_off = regions.scaled,
        .y_off = regions.output,
        .simnorm_group = regions.simnorm_group,
    };
    switch (ending) {
        .mish => pipe.run("mish_fwd", rows * out_dim),
        .silu => pipe.run("silu_fwd", rows * out_dim),
        .simnorm => pipe.run("simnorm_fwd", rows * (out_dim / regions.simnorm_group)),
    }
}

/// One normed layer's forward on the kit's CPU twin, from the input already in acts (`NormedRegions`): the linear
/// part, then the norm and the activation.
fn normedLayerForward(
    pipe: *compute_host.Compute(zn_mlp),
    regions: NormedRegions,
    ending: NormedEnding,
) void {
    pipe.params = .{
        .rows = regions.rows,
        .in_dim = regions.input_width,
        .out_dim = regions.output_width,
        .act = @backingInt(zn_mlp.Act.linear),
        .x_off = regions.input,
        .y_off = regions.linear,
        .w_off = regions.weights,
    };
    pipe.run("dense_fwd", regions.rows * regions.output_width);
    normedLayerNormAndActivation(pipe, regions, ending);
}

/// One normed layer's backward on the kit's CPU twin, as the device runs it - the gradient at the output from the
/// MSE against `targets`, then each of the forward's steps in reverse - from a forward already in `acts`'s regions
/// (`NormedRegions`). The gradients land in grads (W, b, then gains and norm biases, at `regions.weights`) and in
/// dacts (the input's, at `regions.input_gradient`).
fn normedLayerBackward(
    pipe: *compute_host.Compute(zn_mlp),
    regions: NormedRegions,
    ending: NormedEnding,
) void {
    const rows: u32 = regions.rows;
    const out_dim: u32 = regions.output_width;
    const block: u32 = rows * out_dim;
    pipe.params = .{
        .rows = rows,
        .out_dim = out_dim,
        .y_off = regions.output,
        .t_off = regions.targets,
        .dy_off = regions.output_gradient,
    };
    pipe.run("mse_bwd", block);
    // Mish's and SiLU's backward read their slope from the scaled values s, SimNorm's from its outputs.
    const per_value_params: zn_mlp.Params = .{
        .rows = rows,
        .out_dim = out_dim,
        .x_off = regions.scaled,
        .dy_off = regions.output_gradient,
        .dx_off = regions.scaled_gradient,
    };
    const per_group_params: zn_mlp.Params = .{
        .rows = rows,
        .out_dim = out_dim,
        .y_off = regions.output,
        .dy_off = regions.output_gradient,
        .dx_off = regions.scaled_gradient,
        .simnorm_group = regions.simnorm_group,
    };
    switch (ending) {
        .mish => {
            pipe.params = per_value_params;
            pipe.run("mish_bwd", block);
        },
        .silu => {
            pipe.params = per_value_params;
            pipe.run("silu_bwd", block);
        },
        .simnorm => {
            pipe.params = per_group_params;
            pipe.run("simnorm_bwd", rows * (out_dim / regions.simnorm_group));
        },
    }
    pipe.params = .{
        .rows = rows,
        .out_dim = out_dim,
        .dy_off = regions.scaled_gradient,
        .z_off = regions.normalised,
        .w_off = regions.gains,
    };
    pipe.run("norm_params_bwd", 2 * out_dim);
    pipe.params = .{
        .rows = rows,
        .out_dim = out_dim,
        .dy_off = regions.scaled_gradient,
        .w_off = regions.gains,
        .z_off = regions.normalised,
        .l_off = regions.inverse_spreads,
        .dx_off = regions.linear_gradient,
    };
    pipe.run("norm_bwd", rows);
    pipe.params = .{
        .rows = rows,
        .in_dim = regions.input_width,
        .out_dim = out_dim,
        .x_off = regions.input,
        .dy_off = regions.linear_gradient,
        .w_off = regions.weights,
    };
    pipe.run("dense_bwd_w", regions.input_width * out_dim + out_dim);
    pipe.params = .{
        .rows = rows,
        .in_dim = regions.input_width,
        .out_dim = out_dim,
        .dy_off = regions.linear_gradient,
        .w_off = regions.weights,
        .dx_off = regions.input_gradient,
    };
    pipe.run("dense_bwd_x", rows * regions.input_width);
}

test "gpu learn: the kit's normed layer forward is zimrnum's - norm and activation to the bit, layer to rounding" {
    // A NormedDense as EfficientTDMPC builds them - 6 inputs to 16 outputs, through Mish, and through SimNorm in
    // groups of 8 - and as a world model in the normed form does, through SiLU - forward on the kit's CPU twin,
    // kernel by kernel as the device runs them (`dense_fwd` linear, `norm_fwd`, then `mish_fwd`, `silu_fwd` or
    // `simnorm_fwd`), against zimrnum's graph of the same layer. The norm and the
    // activation are zimrmath's functions on both sides, so on the graph's OWN pre-activations the kit writes the
    // graph's output to the bit, and its normalised row and inverse spreads are zimrmath's. The whole layer, from the
    // input, differs only by the linear part's order of summation: to rounding. Gains and norm biases are set away
    // from 1 and 0, so a kernel that skipped them would show.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const rows: usize = 3;
    const input_width: usize = 6;
    const output_width: usize = 16;
    const simnorm_group: usize = 8;
    const input_values = [_]f32{
        0.3,  -1.2, 0.8,  2.0,  -0.4, 0.05,
        -0.7, 0.9,  1.5,  -2.2, 0.1,  0.6,
        1.1,  0.0,  -0.3, 0.4,  -1.8, 2.5,
    };
    const activations = [_]zn.Activation{ .mish, .silu, .{ .sim_norm = simnorm_group } };
    for (activations, 0..) |activation, layer_seed| {
        const normed: zn.NormedDense(f32) = try .init(
            arena,
            zn.Rng.init(@intCast(41 + layer_seed)),
            input_width,
            output_width,
            .xavier,
            activation,
            0,
        );
        for (normed.norm.gain.data, normed.norm.bias.data, 0..) |*gain, *norm_bias, feature| {
            gain.* = 0.5 + 0.1 * _f32(feature);
            norm_bias.* = 0.2 - 0.03 * _f32(feature);
        }
        // -- zimrnum's graph: the layer, and its linear part alone (the pre-activations).
        var graph: zn.Graph(f32) = .init(arena);
        const input_shape = [_]usize{ rows, input_width };
        const input: zn.Tensor(f32) = try .fromSlice(try arena.dupe(f32, &input_values), &input_shape);
        const input_value: zn.Var = try graph.constant(input);
        const through_graph: zn.NormedDense(f32).Attached = try normed.attach(&graph, input_value);
        const linear: zn.Dense(f32).Attached = try normed.dense.attach(&graph, input_value);
        const graph_output: []const f32 = graph.valueOf(through_graph.out).data;
        const graph_linear: []const f32 = graph.valueOf(linear.out).data;

        // -- The kit: W and b, then the gains and the norm biases, in params; the activations' regions in acts.
        const regions: NormedRegions = .of(
            @intCast(rows),
            @intCast(input_width),
            @intCast(output_width),
            @intCast(simnorm_group),
            normed.norm.epsilon,
        );
        const block: usize = rows * output_width;
        const parameters: []f32 = try arena.alloc(f32, input_width * output_width + 3 * output_width);
        var filled: usize = 0;
        for (normed.tensors()) |tensor| {
            @memcpy(parameters[filled..][0..tensor.data.len], tensor.data);
            filled += tensor.data.len;
        }
        const acts: []f32 = try arena.alloc(f32, regions.acts_end);
        @memset(acts, 0);
        @memcpy(acts[regions.input..][0..input_values.len], &input_values);
        const ending: NormedEnding = .of(activation);
        var pipe: compute_host.Compute(zn_mlp) = .initCpu();
        defer pipe.deinit();
        // Readbacks hold this many values of each buffer: the whole of what the test wrote.
        pipe.element_count = @intCast(acts.len);
        pipe.upload(.params, parameters);
        // The norm and the activation, on the GRAPH's pre-activations.
        @memcpy(acts[regions.linear..][0..block], graph_linear);
        pipe.upload(.acts, acts);
        normedLayerNormAndActivation(&pipe, regions, ending);
        const on_graph_inputs: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
        try expectEqualSlices(f32, graph_output, on_graph_inputs[regions.output..][0..block]);
        // Its normalised rows and inverse spreads are zimrmath's statistics of the same rows.
        for (0..rows) |row| {
            const row_values: []const f32 = graph_linear[row * output_width ..][0..output_width];
            const statistics: zm.LayerNormStatistics(f32) = zm.layerNormRowStatistics(
                f32,
                TestRow,
                .{ .values = row_values },
                output_width,
                normed.norm.epsilon,
            );
            try expectEqual(statistics.inverse_spread, on_graph_inputs[regions.inverse_spreads + row]);
            for (row_values, 0..) |pre_activation, column| {
                const normalised: f32 = zm.layerNormValue(f32, pre_activation, statistics);
                try expectEqual(normalised, on_graph_inputs[regions.normalised + row * output_width + column]);
            }
        }
        // The whole layer, from the input: the kit's linear part, then the same norm and activation - to rounding.
        @memset(acts[regions.linear..], 0);
        pipe.upload(.acts, acts);
        normedLayerForward(&pipe, regions, ending);
        const from_input: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
        for (graph_output, from_input[regions.output..][0..block]) |expected, computed| {
            try expectApproxEqAbs(expected, computed, 1e-5);
        }
    }
}

test "gpu learn: the kit's normed layer backward is zimrnum's - every gradient, and a central difference" {
    // The three layers of the forward's test, now trained one MSE step's worth: the graph's gradients - at the input,
    // the weight, the bias, the gain and the norm bias - against the kit's, from `mse_bwd` back through the
    // activation's, `norm_params_bwd`, `norm_bwd` and the dense backward. To rounding: the dense parts sum in another
    // order. And one weight's gradient against the kit's OWN central difference of its loss, so the kit is right in
    // itself, not only alike to the graph.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const rows: usize = 3;
    const input_width: usize = 6;
    const output_width: usize = 16;
    const simnorm_group: usize = 8;
    const input_values = [_]f32{
        0.3,  -1.2, 0.8,  2.0,  -0.4, 0.05,
        -0.7, 0.9,  1.5,  -2.2, 0.1,  0.6,
        1.1,  0.0,  -0.3, 0.4,  -1.8, 2.5,
    };
    const activations = [_]zn.Activation{ .mish, .silu, .{ .sim_norm = simnorm_group } };
    for (activations, 0..) |activation, layer_seed| {
        const ending: NormedEnding = .of(activation);
        const normed: zn.NormedDense(f32) = try .init(
            arena,
            zn.Rng.init(@intCast(61 + layer_seed)),
            input_width,
            output_width,
            .xavier,
            activation,
            0,
        );
        for (normed.norm.gain.data, normed.norm.bias.data, 0..) |*gain, *norm_bias, feature| {
            gain.* = 0.5 + 0.1 * _f32(feature);
            norm_bias.* = 0.2 - 0.03 * _f32(feature);
        }
        const targets: []f32 = try arena.alloc(f32, rows * output_width);
        for (targets, 0..) |*target, index| {
            target.* = if (ending == .simnorm) 0.125 + 0.05 * @cos(_f32(index)) else 0.3 * @sin(_f32(index));
        }
        // -- zimrnum's graph: the input a parameter too, so it has a gradient.
        var graph: zn.Graph(f32) = .init(arena);
        const input_shape = [_]usize{ rows, input_width };
        const output_shape = [_]usize{ rows, output_width };
        const input: zn.Tensor(f32) = try .fromSlice(try arena.dupe(f32, &input_values), &input_shape);
        const target_tensor: zn.Tensor(f32) = try .fromSlice(targets, &output_shape);
        const input_value: zn.Var = try graph.parameter(input);
        const target_value: zn.Var = try graph.constant(target_tensor);
        const layer: zn.NormedDense(f32).Attached = try normed.attach(&graph, input_value);
        const loss: zn.Var = try graph.mseLoss(layer.out, target_value);
        try graph.backward(loss);
        const graph_gradients = [_][]const f32{
            (try graph.gradOf(layer.weight)).data,
            (try graph.gradOf(layer.bias)).data,
            (try graph.gradOf(layer.gain)).data,
            (try graph.gradOf(layer.norm_bias)).data,
        };
        const graph_input_gradient: []const f32 = (try graph.gradOf(input_value)).data;

        // -- The kit.
        const regions: NormedRegions = .of(
            @intCast(rows),
            @intCast(input_width),
            @intCast(output_width),
            @intCast(simnorm_group),
            normed.norm.epsilon,
        );
        const weight_count: usize = input_width * output_width;
        const parameters: []f32 = try arena.alloc(f32, weight_count + 3 * output_width);
        var filled: usize = 0;
        for (normed.tensors()) |tensor| {
            @memcpy(parameters[filled..][0..tensor.data.len], tensor.data);
            filled += tensor.data.len;
        }
        const acts: []f32 = try arena.alloc(f32, regions.acts_end);
        @memset(acts, 0);
        @memcpy(acts[regions.input..][0..input_values.len], &input_values);
        @memcpy(acts[regions.targets..][0..targets.len], targets);
        var pipe: compute_host.Compute(zn_mlp) = .initCpu();
        defer pipe.deinit();
        pipe.element_count = @intCast(acts.len);
        pipe.upload(.params, parameters);
        pipe.upload(.acts, acts);
        normedLayerForward(&pipe, regions, ending);
        normedLayerBackward(&pipe, regions, ending);
        const kit_gradients: []const f32 = pipe.readLatest(.grads) orelse return error.NoReadback;
        const kit_dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
        var gradient_start: usize = 0;
        for (graph_gradients) |graph_gradient| {
            for (graph_gradient, kit_gradients[gradient_start..][0..graph_gradient.len]) |expected, computed| {
                try expectApproxEqAbs(expected, computed, 1e-5);
            }
            gradient_start += graph_gradient.len;
        }
        const kit_input_gradient: []const f32 = kit_dacts[regions.input_gradient..][0 .. rows * input_width];
        for (graph_input_gradient, kit_input_gradient) |expected, computed| {
            try expectApproxEqAbs(expected, computed, 1e-5);
        }
        // -- A central difference of the kit's own loss in one weight, against the kit's gradient for it: the weight
        // with the LARGEST gradient, so the check cannot pass by both numbers being near zero.
        var moved_weight: usize = 0;
        for (kit_gradients[0..weight_count], 0..) |gradient, weight_index| {
            if (@abs(gradient) > @abs(kit_gradients[moved_weight])) {
                moved_weight = weight_index;
            }
        }
        const difference_step: f32 = 1e-2;
        var loss_at = [2]f64{ 0, 0 };
        for ([2]f32{ difference_step, -difference_step }, 0..) |offset, side| {
            const shifted: []f32 = try arena.dupe(f32, parameters);
            shifted[moved_weight] += offset;
            pipe.upload(.params, shifted);
            pipe.upload(.acts, acts);
            normedLayerForward(&pipe, regions, ending);
            const outputs: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
            var squared_error_sum: f64 = 0;
            for (outputs[regions.output..][0..targets.len], targets) |output, target| {
                const error_value: f64 = output - target;
                squared_error_sum += error_value * error_value;
            }
            loss_at[side] = squared_error_sum / _f64(targets.len);
        }
        const central_difference: f64 = (loss_at[0] - loss_at[1]) / (2.0 * difference_step);
        const kit_gradient: f64 = kit_gradients[moved_weight];
        // Within 1% of the gradient itself: f32 forwards and a step of 1e-2 leave a central difference that close.
        const tolerance: f64 = 0.01 * @abs(kit_gradient);
        try expect(@abs(kit_gradient) > 1e-3);
        try expectApproxEqAbs(central_difference, kit_gradient, tolerance);
    }
}

test "gpu learn: the kit's two-hot loss, gradient and decode are zimrnum's, bit for bit" {
    // Five rows of 101 logits, BMPC's bins (symlog, [-10, 10]), and targets that land inside a pair of bins, exactly
    // on one, and past both ends (clamped onto the end bins - the top one its own next). On the kit's CPU twin:
    // each row's loss against zimrnum's `softCrossEntropyRows` of that row and its `CategoricalScalar.encode` target;
    // the gradient against `softCrossEntropyRowsGrad` of the batch (its mean: the divisor the row count); the decode
    // against `CategoricalScalar.decode` of the softmax. Every piece is zimrmath's on both sides: to the bit.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const scalar: zn.CategoricalScalar(f32) = .{};
    const bins: usize = scalar.bin_count;
    const targets = [_]f32{ 0.5, -3.0, 0.0, 1.0e9, -1.0e9 };
    const rows: usize = targets.len;
    const logits_tensor: zn.Tensor(f32) = try .alloc(arena, &.{ rows, bins });
    for (logits_tensor.data, 0..) |*logit, index| {
        logit.* = 2.0 * @sin(0.37 * _f32(index)) + 0.5 * @cos(0.11 * _f32(index));
    }
    // -- zimrnum: the dense two-hot targets, each row's loss, the batch's gradient, the decoded values.
    const target_tensor: zn.Tensor(f32) = try .alloc(arena, &.{ rows, bins });
    try scalar.encodeRows(&targets, target_tensor);
    var expected_losses: [targets.len]f32 = undefined;
    for (0..rows) |row| {
        const row_logits: zn.Tensor(f32) = try .fromSlice(logits_tensor.data[row * bins ..][0..bins], &.{ 1, bins });
        const row_targets: zn.Tensor(f32) = try .fromSlice(target_tensor.data[row * bins ..][0..bins], &.{ 1, bins });
        expected_losses[row] = try zn.softCrossEntropyRows(f32, row_logits, row_targets);
    }
    const expected_gradient: zn.Tensor(f32) = try .alloc(arena, &.{ rows, bins });
    try zn.softCrossEntropyRowsGrad(f32, expected_gradient, logits_tensor, target_tensor);
    const probabilities: zn.Tensor(f32) = try .alloc(arena, &.{ rows, bins });
    try zn.softmaxRows(f32, probabilities, logits_tensor);
    var expected_values: [targets.len]f32 = undefined;
    try scalar.decodeRows(probabilities, &expected_values);

    // -- The kit: logits, then targets, then the losses and the values, in acts; the gradient in dacts.
    const logits_offset: u32 = 0;
    const targets_offset: u32 = @intCast(rows * bins);
    const losses_offset: u32 = targets_offset + _u32(rows);
    const values_offset: u32 = losses_offset + _u32(rows);
    const acts: []f32 = try arena.alloc(f32, values_offset + rows);
    @memset(acts, 0);
    @memcpy(acts[logits_offset..][0 .. rows * bins], logits_tensor.data);
    @memcpy(acts[targets_offset..][0..rows], &targets);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = @intCast(acts.len);
    pipe.upload(.acts, acts);
    const two_hot: zn_mlp.Params = .{
        .rows = @intCast(rows),
        .out_dim = @intCast(bins),
        .x_off = logits_offset,
        .t_off = targets_offset,
        .twohot_low = scalar.low,
        .twohot_high = scalar.high,
        .twohot_axis = @backingInt(zn_mlp.TwoHotAxis.symlog),
        .twohot_divisor = _f32(rows),
    };
    var loss_params: zn_mlp.Params = two_hot;
    loss_params.y_off = losses_offset;
    pipe.params = loss_params;
    pipe.run("twohot_fwd", @intCast(rows));
    var gradient_params: zn_mlp.Params = two_hot;
    gradient_params.dy_off = 0;
    pipe.params = gradient_params;
    pipe.run("twohot_bwd", @intCast(rows));
    var decode_params: zn_mlp.Params = two_hot;
    decode_params.y_off = values_offset;
    pipe.params = decode_params;
    pipe.run("twohot_decode", @intCast(rows));
    const kit_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const kit_dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    try expectEqualSlices(f32, &expected_losses, kit_acts[losses_offset..][0..rows]);
    try expectEqualSlices(f32, expected_gradient.data, kit_dacts[0 .. rows * bins]);
    try expectEqualSlices(f32, &expected_values, kit_acts[values_offset..][0..rows]);
    // The losses are real cross-entropies: above the two-hot's own entropy, so above zero. (The targets past the bins'
    // ends are clamped onto the end bins on both sides - the gradient's rows show it, matching zimrnum's to the bit.)
    for (kit_acts[losses_offset..][0..rows]) |loss| {
        try expect(loss > 0);
    }
}

test "gpu learn: a two-hot target that is not a number stays in its row - its results NaN, the other row whole" {
    // A value target from a diverged model can be NaN. The two-hot kernels place it at 0 rather than let it become a
    // bin index (on a device, where min and max of a NaN are undefined, it could index anywhere) and make that row's
    // results NaN, so the learner's check for non-finite losses still sees it. The other row is untouched: its loss
    // and gradient are zimrnum's for it alone, the gradient halved by the batch's divisor of 2.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const scalar: zn.CategoricalScalar(f32) = .{};
    const bins: usize = scalar.bin_count;
    const rows: usize = 2;
    const nan_value: f32 = nan(f32);
    const targets = [_]f32{ 0.5, nan_value };
    const acts: []f32 = try arena.alloc(f32, rows * bins + 2 * rows);
    @memset(acts, 0);
    for (acts[0 .. rows * bins], 0..) |*logit, index| {
        logit.* = @sin(0.21 * _f32(index));
    }
    const targets_offset: u32 = @intCast(rows * bins);
    const losses_offset: u32 = targets_offset + _u32(rows);
    @memcpy(acts[targets_offset..][0..rows], &targets);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = @intCast(acts.len);
    pipe.upload(.acts, acts);
    const two_hot: zn_mlp.Params = .{
        .rows = @intCast(rows),
        .out_dim = @intCast(bins),
        .x_off = 0,
        .t_off = targets_offset,
        .y_off = losses_offset,
        .dy_off = 0,
        .twohot_divisor = _f32(rows),
    };
    pipe.params = two_hot;
    pipe.run("twohot_fwd", @intCast(rows));
    pipe.run("twohot_bwd", @intCast(rows));
    const kit_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const kit_dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    // The NaN row: a NaN loss, every gradient NaN.
    try expect(zm.isNan(kit_acts[losses_offset + 1]));
    for (kit_dacts[bins..][0..bins]) |gradient| {
        try expect(zm.isNan(gradient));
    }
    // The whole row: zimrnum's, for it alone.
    const first_logits: zn.Tensor(f32) = try .fromSlice(acts[0..bins], &.{ 1, bins });
    const first_target: zn.Tensor(f32) = try .alloc(arena, &.{ 1, bins });
    try scalar.encodeRows(targets[0..1], first_target);
    const expected_loss: f32 = try zn.softCrossEntropyRows(f32, first_logits, first_target);
    try expectEqual(expected_loss, kit_acts[losses_offset]);
    const expected_gradient: zn.Tensor(f32) = try .alloc(arena, &.{ 1, bins });
    try zn.softCrossEntropyRowsGrad(f32, expected_gradient, first_logits, first_target);
    for (expected_gradient.data, kit_dacts[0..bins]) |expected, computed| {
        try expectEqual(expected / 2, computed);
    }
}

test "gpu learn: a whole Mlp on the kit is zimrnum's - its output, every parameter's gradient and the input's" {
    // EfficientTDMPC's two shapes of network, laid out by `robot_bmpc_kit.KitNetwork` and run on the CPU twin: an
    // encoder (a normed Mish layer, then a normed SimNorm layer) and a head (two normed Mish layers, then a plain
    // layer of 101 outputs) - and a world model in the normed form (two normed SiLU layers, then a plain layer).
    // Each forward over 5 rows, an MSE gradient at its output, and its backward - against zimrnum's graph of the same
    // `Mlp`: the output, the gradient of every tensor of every layer in zimrnum's order, and the input's. To rounding:
    // each dense layer sums in its own order. Then the same backward with the network held fixed
    // (`ParameterGradients.none`): the input's gradient exactly the same, and grads untouched.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const KitNetwork: type = kit_mlp.KitNetwork(zn_mlp);
    const rows: usize = 5;
    const encoder_spec: zn.Mlp(f32).Spec = .{
        .input = 12,
        .hidden = &.{16},
        .output = 16,
        .output_activation = .{ .sim_norm = 8 },
    };
    const head_spec: zn.Mlp(f32).Spec = .{ .input = 16, .hidden = &.{ 16, 16 }, .output = 101 };
    const world_spec: zn.Mlp(f32).Spec = .{
        .input = 12,
        .hidden = &.{ 16, 16 },
        .output = 6,
        .hidden_activation = .silu,
    };
    const specs = [_]zn.Mlp(f32).Spec{ encoder_spec, head_spec, world_spec };
    for (specs, 0..) |spec, network_seed| {
        const mlp: zn.Mlp(f32) = try .init(arena, zn.Rng.init(@intCast(71 + network_seed)), spec);
        const input_values: []f32 = try arena.alloc(f32, rows * spec.input);
        for (input_values, 0..) |*value, index| {
            value.* = 1.3 * @sin(0.61 * _f32(index) + _f32(network_seed));
        }
        const target_values: []f32 = try arena.alloc(f32, rows * spec.output);
        for (target_values, 0..) |*value, index| {
            value.* = 0.2 * @cos(0.43 * _f32(index));
        }
        // -- zimrnum's graph: the input a parameter, so it has a gradient.
        var graph: zn.Graph(f32) = .init(arena);
        const input_shape = [_]usize{ rows, spec.input };
        const output_shape = [_]usize{ rows, spec.output };
        const input_tensor: zn.Tensor(f32) = try .fromSlice(try arena.dupe(f32, input_values), &input_shape);
        const target_tensor: zn.Tensor(f32) = try .fromSlice(try arena.dupe(f32, target_values), &output_shape);
        const input_value: zn.Var = try graph.parameter(input_tensor);
        const target_value: zn.Var = try graph.constant(target_tensor);
        const through_graph: zn.Mlp(f32).Attached = try mlp.attach(&graph, input_value, arena);
        const loss: zn.Var = try graph.mseLoss(through_graph.out, target_value);
        try graph.backward(loss);
        const graph_output: []const f32 = graph.valueOf(through_graph.out).data;

        // -- The kit: the network's parameters, the input and targets, one application, the output's gradient.
        var layout: kit_mlp.KitLayout = .{};
        const network: KitNetwork = try .init(arena, &layout, mlp);
        const input_offset: u32 = layout.reserveActs(@intCast(input_values.len));
        const target_offset: u32 = layout.reserveActs(@intCast(target_values.len));
        const app: KitNetwork.Application = try network.application(arena, &layout, @intCast(rows));
        const output_gradient: u32 = layout.reserveDacts(@intCast(target_values.len));
        const params: []f32 = try arena.alloc(f32, layout.params_floats);
        network.writeParams(mlp, params);
        const acts: []f32 = try arena.alloc(f32, layout.acts_floats);
        @memset(acts, 0);
        @memcpy(acts[input_offset..][0..input_values.len], input_values);
        @memcpy(acts[target_offset..][0..target_values.len], target_values);
        var pipe: compute_host.Compute(zn_mlp) = .initCpu();
        defer pipe.deinit();
        pipe.element_count = layout.largestBuffer();
        pipe.upload(.params, params);
        pipe.upload(.acts, acts);
        app.forward(&pipe, input_offset, 0);
        const output_gradient_params: zn_mlp.Params = .{
            .rows = @intCast(rows),
            .out_dim = @intCast(spec.output),
            .y_off = app.outputsOffset(),
            .t_off = target_offset,
            .dy_off = output_gradient,
        };
        pipe.params = output_gradient_params;
        pipe.run("mse_bwd", @intCast(rows * spec.output));
        app.backward(&pipe, @intCast(rows), input_offset, 0, output_gradient, .overwrite);
        const kit_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
        const kit_grads: []const f32 = pipe.readLatest(.grads) orelse return error.NoReadback;
        const kit_dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
        for (graph_output, kit_acts[app.outputsOffset()..][0..graph_output.len]) |expected, computed| {
            try expectApproxEqAbs(expected, computed, 1e-5);
        }
        // Every tensor's gradient, in zimrnum's order - which is the network's params order on the kit.
        var gradient_start: usize = 0;
        for (through_graph.values) |parameter| {
            const graph_gradient: []const f32 = (try graph.gradOf(parameter)).data;
            for (graph_gradient, kit_grads[gradient_start..][0..graph_gradient.len]) |expected, computed| {
                try expectApproxEqAbs(expected, computed, 1e-5);
            }
            gradient_start += graph_gradient.len;
        }
        try expectEqual(@as(usize, layout.params_floats), gradient_start);
        const graph_input_gradient: []const f32 = (try graph.gradOf(input_value)).data;
        const kit_input_gradient: []const f32 = kit_dacts[app.inputsGradientOffset()..][0..graph_input_gradient.len];
        for (graph_input_gradient, kit_input_gradient) |expected, computed| {
            try expectApproxEqAbs(expected, computed, 1e-5);
        }
        // -- Held fixed: the same backward again from the start - grads and every gradient region filled with a mark
        // no kernel writes, the output's gradient written anew - so the input's gradient must come from this backward
        // alone, and grads keep their mark.
        const trained_input_gradient: []const f32 = try arena.dupe(f32, kit_input_gradient);
        const grads_mark: f32 = -12345.0;
        const marked_grads: []f32 = try arena.alloc(f32, layout.params_floats);
        @memset(marked_grads, grads_mark);
        pipe.upload(.grads, marked_grads);
        const marked_dacts: []f32 = try arena.alloc(f32, layout.dacts_floats);
        @memset(marked_dacts, grads_mark);
        pipe.upload(.dacts, marked_dacts);
        pipe.params = output_gradient_params;
        pipe.run("mse_bwd", @intCast(rows * spec.output));
        app.backward(&pipe, @intCast(rows), input_offset, 0, output_gradient, .none);
        const fixed_grads: []const f32 = pipe.readLatest(.grads) orelse return error.NoReadback;
        const fixed_dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
        const input_gradient_count: usize = graph_input_gradient.len;
        const fixed_input_gradient: []const f32 = fixed_dacts[app.inputsGradientOffset()..][0..input_gradient_count];
        try expectEqualSlices(f32, trained_input_gradient, fixed_input_gradient);
        for (fixed_grads[0..layout.params_floats]) |gradient| {
            try expectEqual(grads_mark, gradient);
        }
    }
}

test "gpu learn: the latent rollout on the kit is LatentRollout's - the consistency and every network's gradients" {
    // EfficientTDMPC's world model on one window - 4 windows of 3 steps, 2 dynamics heads, latent 16 in SimNorm groups
    // of 8, 4 actions - as zimrrl's `LatentRollout` builds it on zimrnum's graph and as `robot_bmpc_kit.KitRollout`
    // runs it on the CPU twin: the same encoder, heads, observations and actions. The consistency loss's value (from
    // the kit's predictions and targets, read back) and its gradient at every parameter of the encoder and of each
    // head, to rounding.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const KitNetwork: type = kit_mlp.KitNetwork(zn_mlp);
    const KitRollout: type = bmpc_kit.KitRollout(zn_mlp);
    const horizon: usize = 3;
    const batch: usize = 4;
    const observation_width: usize = 10;
    const action_width: usize = 4;
    const latent_width: usize = 16;
    const head_count: usize = 2;
    const rho: f32 = 0.5;
    const encoder: zn.Mlp(f32) = try .init(arena, zn.Rng.init(81), .{
        .input = observation_width,
        .hidden = &.{16},
        .output = latent_width,
        .output_activation = .{ .sim_norm = 8 },
    });
    var heads: [head_count]zn.Mlp(f32) = undefined;
    for (&heads, 0..) |*head, head_index| {
        head.* = try zn.Mlp(f32).init(arena, zn.Rng.init(@intCast(91 + head_index)), .{
            .input = latent_width + action_width,
            .hidden = &.{ 16, 16 },
            .output = latent_width,
            .output_activation = .{ .sim_norm = 8 },
        });
    }
    const observations: []f32 = try arena.alloc(f32, (horizon + 1) * batch * observation_width);
    for (observations, 0..) |*value, index| {
        value.* = 1.2 * @sin(0.37 * _f32(index));
    }
    const actions: []f32 = try arena.alloc(f32, horizon * batch * action_width);
    for (actions, 0..) |*value, index| {
        value.* = 0.8 * @cos(0.53 * _f32(index));
    }

    // -- zimrrl's LatentRollout on zimrnum's graph.
    var graph: zn.Graph(f32) = .init(arena);
    const encoder_bound: []zn.Var = try encoder.bind(&graph, .trained, arena);
    var head_bounds: [head_count][]const zn.Var = undefined;
    for (&head_bounds, heads) |*bound, head| {
        bound.* = try head.bind(&graph, .trained, arena);
    }
    const observation_shape = [_]usize{ (horizon + 1) * batch, observation_width };
    const observation_tensor: zn.Tensor(f32) = try .fromSlice(try arena.dupe(f32, observations), &observation_shape);
    var action_values: [horizon]zn.Var = undefined;
    for (&action_values, 0..) |*action_value, step| {
        const step_block: []const f32 = actions[step * batch * action_width ..][0 .. batch * action_width];
        const step_actions: []f32 = try arena.dupe(f32, step_block);
        const step_tensor: zn.Tensor(f32) = try .fromSlice(step_actions, &.{ batch, action_width });
        action_value.* = try graph.constant(step_tensor);
    }
    const rollout: zrl.LatentRollout(f32) = try .build(
        &graph,
        encoder,
        encoder_bound,
        &heads,
        &head_bounds,
        try graph.constant(observation_tensor),
        &action_values,
        .{ .horizon = horizon, .batch = batch, .rho = rho },
        arena,
    );
    try graph.backward(rollout.consistency);
    const graph_consistency: f32 = graph.valueOf(rollout.consistency).data[0];

    // -- The kit's rollout on the CPU twin.
    var layout: kit_mlp.KitLayout = .{};
    const kit_encoder: KitNetwork = try .init(arena, &layout, encoder);
    var kit_heads: [head_count]KitNetwork = undefined;
    for (&kit_heads, heads) |*kit_head, head| {
        kit_head.* = try KitNetwork.init(arena, &layout, head);
    }
    const kit_rollout: KitRollout = try .init(arena, &layout, kit_encoder, &kit_heads, .{
        .horizon = horizon,
        .window_count = batch,
        .observation_width = observation_width,
        .action_width = action_width,
        .rho = rho,
    });
    const params: []f32 = try arena.alloc(f32, layout.params_floats);
    kit_encoder.writeParams(encoder, params);
    for (kit_heads, heads) |kit_head, head| {
        kit_head.writeParams(head, params);
    }
    const acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(acts, 0);
    kit_rollout.writeWindow(acts, observations, actions);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    pipe.upload(.params, params);
    pipe.upload(.acts, acts);
    kit_rollout.forward(&pipe);
    kit_rollout.backward(&pipe, 1.0);
    const kit_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const kit_grads: []const f32 = pipe.readLatest(.grads) orelse return error.NoReadback;

    // The consistency, from the kit's predictions and targets: per head, sum over t of rho^t / H x the step's mean
    // squared error; averaged over the heads.
    var kit_consistency: f64 = 0;
    for (kit_rollout.dynamics_heads) |head| {
        var step_weight: f64 = 1;
        for (head.step_applications, 0..) |step, step_index| {
            const predicted: []const f32 = kit_acts[step.outputsOffset()..][0 .. batch * latent_width];
            const target_start: u32 = kit_rollout.encodedLatentsOffset(@intCast(step_index + 1));
            const target: []const f32 = kit_acts[target_start..][0 .. batch * latent_width];
            var squared_error_sum: f64 = 0;
            for (predicted, target) |prediction, encoded| {
                const difference: f64 = prediction - encoded;
                squared_error_sum += difference * difference;
            }
            const mean_squared_error: f64 = squared_error_sum / _f64(predicted.len);
            kit_consistency += step_weight / _f64(horizon) * mean_squared_error / _f64(head_count);
            step_weight *= rho;
        }
    }
    try expectApproxEqAbs(graph_consistency, _f32(kit_consistency), 1e-6);
    try expect(graph_consistency > 1e-4);
    // Every parameter's gradient: the encoder's tensors, then each head's, in the kit's params order.
    const bounds_in_order = [_][]const zn.Var{ encoder_bound, head_bounds[0], head_bounds[1] };
    var gradient_start: usize = 0;
    for (bounds_in_order) |bound| {
        for (bound) |parameter| {
            const graph_gradient: []const f32 = (try graph.gradOf(parameter)).data;
            for (graph_gradient, kit_grads[gradient_start..][0..graph_gradient.len]) |expected, computed| {
                try expectApproxEqAbs(expected, computed, 1e-6);
            }
            gradient_start += graph_gradient.len;
        }
    }
    try expectEqual(@as(usize, layout.params_floats), gradient_start);
}

/// EfficientTDMPC's world model built twice for its known answers, from the same networks, window and targets: on
/// zimrnum's graph - zimrrl's `LatentRollout` and `WorldModelLoss`, the CPU agent's own - and on the kit's CPU twin,
/// `robot_bmpc_kit.KitWorldModel`. One window of 4 windows by 3 steps; an encoder, 2 dynamics heads, a reward head, 2
/// value heads and their 2 slow copies; BMPC's weights (20, 0.1, 0.1) and bins (101 on [-10, 10] of symlog). Value
/// dropout is off: the kit has none yet. The reward and value heads start with random last layers - BMPC zeroes them
/// (`zero_last`), which would leave every earlier layer's first gradient zero and the comparisons empty.
const WorldModelFixture = struct {
    const KitNetwork: type = kit_mlp.KitNetwork(zn_mlp);
    const KitRollout: type = bmpc_kit.KitRollout(zn_mlp);
    const KitWorldModel: type = bmpc_kit.KitWorldModel(zn_mlp);
    const KitPolicyLearner: type = bmpc_kit.KitPolicyLearner(zn_mlp);
    const KitValueTargets: type = bmpc_kit.KitValueTargets(zn_mlp);
    const horizon: usize = 3;
    const window_count: usize = 4;
    const observation_width: usize = 10;
    const action_width: usize = 4;
    const latent_width: usize = 16;
    const dynamics_head_count: usize = 2;
    const value_head_count: usize = 2;
    const rho: f32 = 0.5;
    /// The value targets' discount, and the seed of the policy's noise in them.
    const discount: f32 = 0.95;
    const target_noise_seed: u64 = 151;
    /// The value heads' dropout on their first layer: 25%, where BMPC's is 1% - at 1%, a window this small could drop
    /// no unit at all and leave the dropout untested. Off unless a test hands in a generator.
    const value_dropout: f32 = 0.25;

    // The networks, as zimrnum holds them.
    encoder: zn.Mlp(f32),
    dynamics: [dynamics_head_count]zn.Mlp(f32),
    reward_head: zn.Mlp(f32),
    value_heads: [value_head_count]zn.Mlp(f32),
    target_value_heads: [value_head_count]zn.Mlp(f32),
    policy: zn.Mlp(f32),
    // The window: step-major observations and actions, and one reward and one value target per window and step.
    observations: []f32,
    actions: []f32,
    rewards: []f32,
    value_targets: []f32,
    // The planner's Gaussians at each stored step: its means and the logs of its spreads, [horizon x window_count,
    // action] each, step-major.
    planner_means: []f32,
    planner_log_stds: []f32,
    // The policy's standard normal noise in the value targets, [horizon x window_count, action]: the CPU agent's
    // counter-based draws (`LatentValueTargets.compute`'s), so both sides draw the same actions.
    target_noise: []f32,
    // zimrnum's graph of the loss.
    graph: *zn.Graph(f32),
    encoder_bound: []const zn.Var,
    dynamics_bounds: [dynamics_head_count][]const zn.Var,
    reward_bound: []const zn.Var,
    value_bounds: [value_head_count][]const zn.Var,
    rollout: zrl.LatentRollout(f32),
    /// Each step's actions as graph constants - what a second loss on the same rollout is built with.
    action_values: []zn.Var,
    loss: zrl.WorldModelLoss(f32),
    // The kit's world model and policy learner, uploaded and ready to run.
    layout: kit_mlp.KitLayout,
    kit_value_targets: [value_head_count]KitNetwork,
    world_model: KitWorldModel,
    policy_learner: KitPolicyLearner,
    target_builder: KitValueTargets,
    /// The host's copy of acts as uploaded - a test that writes into it (masks, flags) uploads it again.
    host_acts: []f32,
    pipe: compute_host.Compute(zn_mlp),

    /// Everything built in `arena`; the pipe's own buffers released by `deinit`.
    fn init(fixture: *WorldModelFixture, arena: Allocator) !void {
        // whole-init-first: every field named, each filled below.
        fixture.* = .{
            .encoder = undefined,
            .dynamics = undefined,
            .reward_head = undefined,
            .value_heads = undefined,
            .target_value_heads = undefined,
            .policy = undefined,
            .observations = undefined,
            .actions = undefined,
            .rewards = undefined,
            .value_targets = undefined,
            .planner_means = undefined,
            .planner_log_stds = undefined,
            .target_noise = undefined,
            .graph = undefined,
            .encoder_bound = undefined,
            .dynamics_bounds = undefined,
            .reward_bound = undefined,
            .value_bounds = undefined,
            .rollout = undefined,
            .action_values = undefined,
            .loss = undefined,
            .layout = .{},
            .kit_value_targets = undefined,
            .world_model = undefined,
            .policy_learner = undefined,
            .target_builder = undefined,
            .host_acts = undefined,
            .pipe = undefined,
        };
        const scalar: zn.CategoricalScalar(f32) = .{};
        const bins: usize = scalar.bin_count;
        fixture.encoder = try zn.Mlp(f32).init(arena, zn.Rng.init(81), .{
            .input = observation_width,
            .hidden = &.{16},
            .output = latent_width,
            .output_activation = .{ .sim_norm = 8 },
        });
        for (&fixture.dynamics, 0..) |*head, head_index| {
            head.* = try zn.Mlp(f32).init(arena, zn.Rng.init(@intCast(91 + head_index)), .{
                .input = latent_width + action_width,
                .hidden = &.{ 16, 16 },
                .output = latent_width,
                .output_activation = .{ .sim_norm = 8 },
            });
        }
        fixture.reward_head = try zn.Mlp(f32).init(arena, zn.Rng.init(101), .{
            .input = latent_width + action_width,
            .hidden = &.{ 16, 16 },
            .output = bins,
        });
        for (&fixture.value_heads, &fixture.target_value_heads, 0..) |*value_head, *target_head, value_index| {
            value_head.* = try zn.Mlp(f32).init(arena, zn.Rng.init(@intCast(111 + value_index)), .{
                .input = latent_width,
                .hidden = &.{ 16, 16 },
                .output = bins,
                .first_dropout = value_dropout,
            });
            // The slow copy starts as the online head's twin, as the CPU agent's `Networks.init` makes it.
            const copied: zn.Params(f32) = try (try value_head.params(arena)).clone(arena);
            target_head.* = try value_head.withParams(copied, arena);
        }
        fixture.policy = try zn.Mlp(f32).init(arena, zn.Rng.init(121), .{
            .input = latent_width,
            .hidden = &.{ 16, 16 },
            .output = 2 * action_width,
        });
        fixture.planner_means = try arena.alloc(f32, horizon * window_count * action_width);
        fixture.planner_log_stds = try arena.alloc(f32, horizon * window_count * action_width);
        for (fixture.planner_means, fixture.planner_log_stds, 0..) |*planner_mean, *planner_log_std, index| {
            planner_mean.* = 0.7 * @sin(0.9 * _f32(index));
            // A planner's spread, between its floor 0.05 and 1.
            const spread: f32 = 0.05 + 0.95 * (0.5 + 0.5 * @cos(1.3 * _f32(index)));
            planner_log_std.* = @log(spread);
        }
        // The value targets' noise, as `LatentValueTargets.compute` draws it: each stored row's own stream, indexed by
        // step x action width + dimension (one step: the dimension).
        fixture.target_noise = try arena.alloc(f32, horizon * window_count * action_width);
        const noise_rng: zn.Rng = .init(target_noise_seed);
        for (0..horizon * window_count) |stored_row| {
            const row_rng: zn.Rng = noise_rng.split(@intCast(stored_row));
            for (0..action_width) |dimension| {
                fixture.target_noise[stored_row * action_width + dimension] = row_rng.normal(f32, @intCast(dimension));
            }
        }
        fixture.observations = try arena.alloc(f32, (horizon + 1) * window_count * observation_width);
        for (fixture.observations, 0..) |*value, index| {
            value.* = 1.2 * @sin(0.37 * _f32(index));
        }
        fixture.actions = try arena.alloc(f32, horizon * window_count * action_width);
        for (fixture.actions, 0..) |*value, index| {
            value.* = 0.8 * @cos(0.53 * _f32(index));
        }
        fixture.rewards = try arena.alloc(f32, horizon * window_count);
        fixture.value_targets = try arena.alloc(f32, horizon * window_count);
        for (fixture.rewards, fixture.value_targets, 0..) |*reward, *value_target, index| {
            reward.* = 0.6 + 0.3 * @sin(_f32(index));
            value_target.* = 12.0 + 5.0 * @cos(0.7 * _f32(index));
        }
        try fixture.buildGraph(arena, scalar);
        try fixture.buildKit(arena);
    }

    fn deinit(fixture: *WorldModelFixture) void {
        fixture.pipe.deinit();
    }

    /// zimrnum's graph of the whole loss, its targets filled and its forward pass computed.
    fn buildGraph(
        fixture: *WorldModelFixture,
        arena: Allocator,
        scalar: zn.CategoricalScalar(f32),
    ) !void {
        const graph: *zn.Graph(f32) = try arena.create(zn.Graph(f32));
        graph.* = zn.Graph(f32).init(arena);
        fixture.graph = graph;
        fixture.encoder_bound = try fixture.encoder.bind(graph, .trained, arena);
        for (&fixture.dynamics_bounds, fixture.dynamics) |*bound, head| {
            bound.* = try head.bind(graph, .trained, arena);
        }
        fixture.reward_bound = try fixture.reward_head.bind(graph, .trained, arena);
        for (&fixture.value_bounds, fixture.value_heads) |*bound, value_head| {
            bound.* = try value_head.bind(graph, .trained, arena);
        }
        const observation_shape = [_]usize{ (horizon + 1) * window_count, observation_width };
        const observations_copy: []f32 = try arena.dupe(f32, fixture.observations);
        const observation_tensor: zn.Tensor(f32) = try .fromSlice(observations_copy, &observation_shape);
        const action_values: []zn.Var = try arena.alloc(zn.Var, horizon);
        fixture.action_values = action_values;
        for (action_values, 0..) |*action_value, step| {
            const step_floats: usize = window_count * action_width;
            const step_block: []const f32 = fixture.actions[step * step_floats ..][0..step_floats];
            const step_tensor: zn.Tensor(f32) = try .fromSlice(try arena.dupe(f32, step_block), &.{
                window_count,
                action_width,
            });
            action_value.* = try graph.constant(step_tensor);
        }
        fixture.rollout = try zrl.LatentRollout(f32).build(
            graph,
            fixture.encoder,
            fixture.encoder_bound,
            &fixture.dynamics,
            &fixture.dynamics_bounds,
            try graph.constant(observation_tensor),
            action_values,
            .{ .horizon = horizon, .batch = window_count, .rho = rho },
            arena,
        );
        fixture.loss = try zrl.WorldModelLoss(f32).build(
            graph,
            fixture.rollout,
            action_values,
            fixture.reward_head,
            fixture.reward_bound,
            &fixture.value_heads,
            &fixture.value_bounds,
            null,
            .{ .horizon = horizon, .batch = window_count, .bins = scalar.bin_count, .rho = rho },
            arena,
        );
        for (0..horizon) |step| {
            const step_rewards: []const f32 = fixture.rewards[step * window_count ..][0..window_count];
            const step_values: []const f32 = fixture.value_targets[step * window_count ..][0..window_count];
            try scalar.encodeRows(step_rewards, fixture.loss.reward_targets[step]);
            try scalar.encodeRows(step_values, fixture.loss.value_targets[step]);
        }
        try graph.recompute();
    }

    /// The kit's world model: every network placed in the world model's order - encoder, dynamics heads, reward head,
    /// value heads, then the targets - the window and its targets written, everything uploaded, Adam's moments zero.
    fn buildKit(fixture: *WorldModelFixture, arena: Allocator) !void {
        fixture.layout = .{};
        const layout: *kit_mlp.KitLayout = &fixture.layout;
        const kit_encoder: KitNetwork = try .init(arena, layout, fixture.encoder);
        const kit_dynamics: []KitNetwork = try arena.alloc(KitNetwork, dynamics_head_count);
        for (kit_dynamics, fixture.dynamics) |*kit_head, head| {
            kit_head.* = try KitNetwork.init(arena, layout, head);
        }
        const kit_reward: KitNetwork = try .init(arena, layout, fixture.reward_head);
        const kit_values: []KitNetwork = try arena.alloc(KitNetwork, value_head_count);
        for (kit_values, fixture.value_heads) |*kit_value, value_head| {
            kit_value.* = try KitNetwork.init(arena, layout, value_head);
        }
        for (&fixture.kit_value_targets, fixture.target_value_heads) |*kit_target, target_head| {
            kit_target.* = try KitNetwork.init(arena, layout, target_head);
        }
        // The policy after everything the world model trains and follows: outside its clip's region.
        const kit_policy: KitNetwork = try .init(arena, layout, fixture.policy);
        const kit_rollout: KitRollout = try .init(arena, layout, kit_encoder, kit_dynamics, .{
            .horizon = horizon,
            .window_count = window_count,
            .observation_width = observation_width,
            .action_width = action_width,
            .rho = rho,
        });
        const value_targets: []const KitNetwork = &fixture.kit_value_targets;
        // The value heads drop out on the kit as they can on the CPU - every unit kept until a test writes masks.
        fixture.world_model = try KitWorldModel.init(
            arena,
            layout,
            kit_rollout,
            kit_reward,
            kit_values,
            value_targets,
            .{ .value_dropout = .on },
        );
        fixture.policy_learner = try KitPolicyLearner.init(arena, layout, kit_policy, kit_rollout, .{});
        fixture.target_builder = try KitValueTargets.init(
            arena,
            layout,
            kit_rollout,
            kit_policy,
            kit_reward,
            &fixture.kit_value_targets,
            fixture.world_model.value_targets_offset,
            .{ .discount = discount },
        );
        const params: []f32 = try arena.alloc(f32, layout.params_floats);
        kit_encoder.writeParams(fixture.encoder, params);
        for (kit_dynamics, fixture.dynamics) |kit_head, head| {
            kit_head.writeParams(head, params);
        }
        kit_reward.writeParams(fixture.reward_head, params);
        for (kit_values, fixture.value_heads) |kit_value, value_head| {
            kit_value.writeParams(value_head, params);
        }
        for (fixture.kit_value_targets, fixture.target_value_heads) |kit_target, target_head| {
            kit_target.writeParams(target_head, params);
        }
        kit_policy.writeParams(fixture.policy, params);
        const acts: []f32 = try arena.alloc(f32, layout.acts_floats);
        @memset(acts, 0);
        kit_rollout.writeWindow(acts, fixture.observations, fixture.actions);
        fixture.world_model.writeTargets(acts, fixture.rewards, fixture.value_targets);
        fixture.policy_learner.writeTargets(acts, fixture.planner_means, fixture.planner_log_stds);
        fixture.policy_learner.writeInitialState(acts);
        fixture.target_builder.writeNoise(acts, fixture.target_noise);
        try fixture.world_model.writeValueDropoutMasks(acts, null);
        fixture.host_acts = acts;
        layout.requireFitsKit(zn_mlp);
        const zero_moments: []f32 = try arena.alloc(f32, layout.params_floats);
        @memset(zero_moments, 0);
        fixture.pipe = compute_host.Compute(zn_mlp).initCpu();
        fixture.pipe.element_count = layout.largestBuffer();
        fixture.pipe.upload(.params, params);
        fixture.pipe.upload(.adam_m, zero_moments);
        fixture.pipe.upload(.adam_v, zero_moments);
        fixture.pipe.upload(.acts, acts);
    }

    /// The trained parameters' handles in the kit's params order: the encoder's, each dynamics head's, the reward
    /// head's, each value head's.
    fn trainedBounds(fixture: *const WorldModelFixture, arena: Allocator) ![]const []const zn.Var {
        var bounds: ArrayList([]const zn.Var) = .empty;
        try bounds.append(arena, fixture.encoder_bound);
        try bounds.appendSlice(arena, &fixture.dynamics_bounds);
        try bounds.append(arena, fixture.reward_bound);
        try bounds.appendSlice(arena, &fixture.value_bounds);
        return bounds.items;
    }
};

test "gpu learn: the world model's whole loss on the kit is WorldModelLoss's - its value and every gradient" {
    // The fixture's two world models: the total loss - formed from the kit's predictions, targets and row losses,
    // read back, by the loss's own formula - and the gradient of every parameter of the five trained networks, to
    // rounding.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var fixture: WorldModelFixture = undefined;
    try fixture.init(arena);
    defer fixture.deinit();
    try fixture.graph.backward(fixture.loss.total);
    const graph_total: f32 = fixture.graph.valueOf(fixture.loss.total).data[0];
    const world_model: WorldModelFixture.KitWorldModel = fixture.world_model;
    world_model.forward(&fixture.pipe);
    world_model.rowLosses(&fixture.pipe);
    world_model.backward(&fixture.pipe);
    const kit_acts: []const f32 = fixture.pipe.readLatest(.acts) orelse return error.NoReadback;
    const kit_grads: []const f32 = fixture.pipe.readLatest(.grads) orelse return error.NoReadback;
    // The total, from the kit's numbers.
    const horizon: usize = WorldModelFixture.horizon;
    const window_count: usize = WorldModelFixture.window_count;
    const latent_width: usize = WorldModelFixture.latent_width;
    var consistency_sum: f64 = 0;
    var reward_sum: f64 = 0;
    var value_sum: f64 = 0;
    for (world_model.rollout.dynamics_heads, 0..) |head, head_index| {
        var step_weight: f64 = 1;
        for (head.step_applications, 0..) |step, step_index| {
            const predicted: []const f32 = kit_acts[step.outputsOffset()..][0 .. window_count * latent_width];
            const target_start: u32 = world_model.rollout.encodedLatentsOffset(@intCast(step_index + 1));
            const target: []const f32 = kit_acts[target_start..][0 .. window_count * latent_width];
            var squared_error_sum: f64 = 0;
            for (predicted, target) |prediction, encoded| {
                const difference: f64 = prediction - encoded;
                squared_error_sum += difference * difference;
            }
            consistency_sum += step_weight / _f64(horizon) * squared_error_sum / _f64(predicted.len);
            const HeadApplication: type = WorldModelFixture.KitWorldModel.HeadApplication;
            const head_rewards: []const HeadApplication = world_model.reward_applications[head_index];
            const reward_losses_offset: u32 = head_rewards[step_index].row_losses_offset;
            for (kit_acts[reward_losses_offset..][0..window_count]) |row_loss| {
                reward_sum += step_weight / _f64(horizon) * row_loss / _f64(window_count);
            }
            for (world_model.value_applications[head_index][step_index]) |value_at_step| {
                for (kit_acts[value_at_step.row_losses_offset..][0..window_count]) |row_loss| {
                    const value_heads: f64 = _f64(WorldModelFixture.value_head_count);
                    const value_share: f64 = step_weight / (_f64(horizon) * value_heads);
                    value_sum += value_share * row_loss / _f64(window_count);
                }
            }
            step_weight *= WorldModelFixture.rho;
        }
    }
    const heads_divisor: f64 = _f64(WorldModelFixture.dynamics_head_count);
    const kit_total: f64 = 20 * consistency_sum / heads_divisor + 0.1 * reward_sum / heads_divisor +
        0.1 * value_sum / heads_divisor;
    try expectApproxEqAbs(graph_total, _f32(kit_total), 1e-5);
    // Every trained parameter's gradient, in the kit's params order.
    var gradient_start: usize = 0;
    for (try fixture.trainedBounds(arena)) |bound| {
        for (bound) |parameter| {
            const graph_gradient: []const f32 = (try fixture.graph.gradOf(parameter)).data;
            for (graph_gradient, kit_grads[gradient_start..][0..graph_gradient.len]) |expected, computed| {
                try expectApproxEqAbs(expected, computed, 1e-6);
            }
            gradient_start += graph_gradient.len;
        }
    }
    try expectEqual(@as(usize, fixture.world_model.model_params_end), gradient_start);
}

test "gpu learn: the world model's update on the kit is the CPU agent's - clip, two Adams, the targets' follow" {
    // Two updates of the fixture's world model, on both sides, as the CPU agent's `WorldModelLearner.learn` takes
    // them: the backward, ONE clip of the global gradient norm (`zimrnum.clipGradNorm`), Adam with the encoder at 0.3 x
    // the rate (`zimrnum.Optimizer`, two of them), and the target value heads' 1% follow (`zimrnum.polyakUpdate`).
    // The clip's limit is set to 0.5 - BMPC's 20 would leave this small model's norm unclipped, its factor exactly 1,
    // and the clip untested. After each update, every parameter of every network, targets included, to rounding;
    // the second update checks that Adam's moments and step count carried over.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var fixture: WorldModelFixture = undefined;
    try fixture.init(arena);
    defer fixture.deinit();
    const update_options: WorldModelFixture.KitWorldModel.UpdateOptions = .{ .gradient_clip = 0.5 };
    // -- The CPU agent's optimiser, over the graph.
    const graph: *zn.Graph(f32) = fixture.graph;
    const encoder_rate: f32 = update_options.learning_rate * update_options.encoder_rate_scale;
    var encoder_optimizer: zn.Optimizer(f32) = try .init(arena, graph, fixture.encoder_bound, .{
        .adam = .{ .rate = encoder_rate },
    });
    var model_handles: ArrayList(zn.Var) = .empty;
    for (fixture.dynamics_bounds) |bound| {
        try model_handles.appendSlice(arena, bound);
    }
    try model_handles.appendSlice(arena, fixture.reward_bound);
    for (fixture.value_bounds) |bound| {
        try model_handles.appendSlice(arena, bound);
    }
    var model_optimizer: zn.Optimizer(f32) = try .init(arena, graph, model_handles.items, .{
        .adam = .{ .rate = update_options.learning_rate },
    });
    var clipped_handles: ArrayList(zn.Var) = .empty;
    try clipped_handles.appendSlice(arena, fixture.encoder_bound);
    try clipped_handles.appendSlice(arena, model_handles.items);
    const world_model: WorldModelFixture.KitWorldModel = fixture.world_model;
    for (1..3) |step| {
        // -- The CPU agent's update.
        if (step > 1) {
            try graph.recompute();
        }
        try graph.backward(fixture.loss.total);
        const cpu_norm: f32 = try zn.clipGradNorm(f32, graph, clipped_handles.items, update_options.gradient_clip);
        try encoder_optimizer.step(graph);
        try model_optimizer.step(graph);
        for (fixture.target_value_heads, fixture.value_bounds) |target_head, value_bound| {
            const target_tensors: []const zn.Tensor(f32) = (try target_head.params(arena)).tensors;
            for (target_tensors, value_bound) |target_tensor, online_handle| {
                try zn.polyakUpdate(f32, target_tensor, graph.valueOf(online_handle), update_options.target_follow);
            }
        }
        // -- The kit's.
        world_model.forward(&fixture.pipe);
        world_model.backward(&fixture.pipe);
        world_model.update(&fixture.pipe, update_options, @intCast(step));
        const kit_params: []const f32 = fixture.pipe.readLatest(.params) orelse return error.NoReadback;
        const kit_acts: []const f32 = fixture.pipe.readLatest(.acts) orelse return error.NoReadback;
        // The clip engaged, and both measured the same norm.
        const kit_norm: f32 = kit_acts[world_model.clip_norm_offset];
        try expect(cpu_norm > update_options.gradient_clip);
        try expectApproxEqRel(cpu_norm, kit_norm, 1e-5);
        // Every trained parameter, in the kit's params order.
        var params_start: usize = 0;
        for (try fixture.trainedBounds(arena)) |bound| {
            for (bound) |parameter| {
                const cpu_values: []const f32 = graph.valueOf(parameter).data;
                for (cpu_values, kit_params[params_start..][0..cpu_values.len]) |expected, computed| {
                    try expectApproxEqAbs(expected, computed, 2e-7);
                }
                params_start += cpu_values.len;
            }
        }
        // The targets, after the trained networks.
        for (fixture.target_value_heads) |target_head| {
            for ((try target_head.params(arena)).tensors) |target_tensor| {
                for (target_tensor.data, kit_params[params_start..][0..target_tensor.data.len]) |expected, computed| {
                    try expectApproxEqAbs(expected, computed, 2e-7);
                }
                params_start += target_tensor.data.len;
            }
        }
        // Everything up to the policy's parameters, which follow the targets.
        try expectEqual(@as(usize, fixture.policy_learner.network.paramsStart()), params_start);
    }
}

test "gpu learn: the policy's distillation on the kit is PolicyDistillationLoss's - its value and every gradient" {
    // BMPC's policy loss on 3 steps of 5 latents: the policy network (latent 16 -> 16 -> 16 -> 2 x 4 actions) through
    // `TanhMeanGaussian`'s head (log spread in [-3, 1]), toward the planner's Gaussians - KL(policy || planner)
    // averaged over the dimensions, over a scale of 1.7, less 1e-4 x dims x the entropy, each row weighted
    // rho^t / (H x batch). On zimrnum's graph as zimrrl's `PolicyDistillationLoss` builds it; on the kit's CPU twin
    // as one application of the policy per step and `policy_distill_bwd` at its outputs. The total, and the gradient
    // of every parameter of the policy network, to rounding.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const KitNetwork: type = kit_mlp.KitNetwork(zn_mlp);
    const horizon: usize = 3;
    const batch: usize = 5;
    const latent_width: usize = 16;
    const action_width: usize = 4;
    const rho: f32 = 0.5;
    const entropy_coefficient: f32 = 1e-4;
    const log_std_low: f32 = -3;
    const log_std_high: f32 = 1;
    const scale: f32 = 1.7;
    const policy: zn.Mlp(f32) = try .init(arena, zn.Rng.init(131), .{
        .input = latent_width,
        .hidden = &.{ 16, 16 },
        .output = 2 * action_width,
    });
    const row_count: usize = horizon * batch;
    const latents: []f32 = try arena.alloc(f32, row_count * latent_width);
    for (latents, 0..) |*value, index| {
        value.* = 0.25 + 0.2 * @sin(0.41 * _f32(index));
    }
    const target_means: []f32 = try arena.alloc(f32, row_count * action_width);
    const target_log_stds: []f32 = try arena.alloc(f32, row_count * action_width);
    for (target_means, target_log_stds, 0..) |*target_mean, *target_log_std, index| {
        target_mean.* = 0.7 * @sin(0.9 * _f32(index));
        // A planner's spread, between its floor 0.05 and 1.
        const spread: f32 = 0.05 + 0.95 * (0.5 + 0.5 * @cos(1.3 * _f32(index)));
        target_log_std.* = @log(spread);
    }

    // -- zimrrl's PolicyDistillationLoss on zimrnum's graph.
    var graph: zn.Graph(f32) = .init(arena);
    const policy_bound: []zn.Var = try policy.bind(&graph, .trained, arena);
    const latent_tensor: zn.Tensor(f32) = try .fromSlice(try arena.dupe(f32, latents), &.{ row_count, latent_width });
    const unfinished: []zn.Tensor(f32) = try arena.alloc(zn.Tensor(f32), horizon);
    for (unfinished) |*column| {
        column.* = try zn.ones(f32, arena, &.{ batch, 1 });
    }
    const loss: zrl.PolicyDistillationLoss(f32) = try .build(
        &graph,
        try graph.constant(latent_tensor),
        unfinished,
        policy,
        policy_bound,
        .{
            .horizon = horizon,
            .batch = batch,
            .rho = rho,
            .entropy_coefficient = entropy_coefficient,
            .log_std_low = log_std_low,
            .log_std_high = log_std_high,
        },
        arena,
    );
    @memcpy(loss.target_means.data, target_means);
    @memcpy(loss.target_log_stds.data, target_log_stds);
    loss.inverse_scale.data[0] = 1 / scale;
    try graph.recompute();
    try graph.backward(loss.total);
    const graph_total: f32 = graph.valueOf(loss.total).data[0];

    // -- The kit: the policy applied once per step, the distillation's gradient at each application's outputs.
    var layout: kit_mlp.KitLayout = .{};
    const kit_policy: KitNetwork = try .init(arena, &layout, policy);
    const latents_offset: u32 = layout.reserveActs(@intCast(latents.len));
    const target_means_offset: u32 = layout.reserveActs(@intCast(target_means.len));
    const target_log_stds_offset: u32 = layout.reserveActs(@intCast(target_log_stds.len));
    const weights_offset: u32 = layout.reserveActs(@intCast(row_count));
    const inverse_scale_offset: u32 = layout.reserveActs(1);
    const divergences_offset: u32 = layout.reserveActs(@intCast(row_count));
    const entropies_offset: u32 = layout.reserveActs(@intCast(row_count));
    const step_applications: []KitNetwork.Application = try arena.alloc(KitNetwork.Application, horizon);
    const step_gradients: []u32 = try arena.alloc(u32, horizon);
    for (step_applications, step_gradients) |*application, *gradient_offset| {
        application.* = try kit_policy.application(arena, &layout, @intCast(batch));
        gradient_offset.* = layout.reserveDacts(@intCast(batch * 2 * action_width));
    }
    layout.requireFitsKit(zn_mlp);
    const params: []f32 = try arena.alloc(f32, layout.params_floats);
    kit_policy.writeParams(policy, params);
    const acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(acts, 0);
    @memcpy(acts[latents_offset..][0..latents.len], latents);
    @memcpy(acts[target_means_offset..][0..target_means.len], target_means);
    @memcpy(acts[target_log_stds_offset..][0..target_log_stds.len], target_log_stds);
    // Each row's weight as the loss makes it: rho^t, a running product, times 1 / (H x batch).
    const row_share: f32 = 1.0 / _f32(row_count);
    var step_weight: f32 = 1;
    for (0..horizon) |step| {
        @memset(acts[weights_offset + step * batch ..][0..batch], step_weight * row_share);
        step_weight *= rho;
    }
    acts[inverse_scale_offset] = 1 / scale;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    pipe.upload(.params, params);
    pipe.upload(.acts, acts);
    for (step_applications, step_gradients, 0..) |application, gradient_offset, step| {
        const step_rows: u32 = @intCast(step * batch);
        const latent_columns: u32 = @intCast(latent_width);
        const action_columns: u32 = @intCast(action_width);
        const step_latents: u32 = latents_offset + step_rows * latent_columns;
        application.forward(&pipe, step_latents, 0);
        pipe.params = .{
            .rows = @intCast(batch),
            .out_dim = @intCast(action_width),
            .x_off = application.outputsOffset(),
            .t_off = target_means_offset + step_rows * action_columns,
            .u_off = target_log_stds_offset + step_rows * action_columns,
            .v_off = weights_offset + step_rows,
            .e_off = inverse_scale_offset,
            .y_off = divergences_offset + step_rows,
            .z_off = entropies_offset + step_rows,
            .dy_off = gradient_offset,
            .distill_log_std_low = log_std_low,
            .distill_log_std_high = log_std_high,
            .distill_entropy_coefficient = entropy_coefficient,
        };
        pipe.run("policy_distill_bwd", @intCast(batch));
        const parameter_gradients: kit_mlp.ParameterGradients = if (step == 0) .overwrite else .add;
        application.backward(&pipe, @intCast(batch), step_latents, 0, gradient_offset, parameter_gradients);
    }
    const kit_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const kit_grads: []const f32 = pipe.readLatest(.grads) orelse return error.NoReadback;
    // The total, from the kit's per-row divergences and entropies by the loss's own formula.
    var kit_total: f64 = 0;
    for (0..row_count) |row| {
        const weight: f64 = acts[weights_offset + row];
        const divergence: f64 = kit_acts[divergences_offset + row];
        const entropy: f64 = kit_acts[entropies_offset + row];
        kit_total += weight * (divergence / scale - entropy_coefficient * _f64(action_width) * entropy);
    }
    try expectApproxEqRel(graph_total, _f32(kit_total), 1e-5);
    var gradient_start: usize = 0;
    for (policy_bound) |parameter| {
        const graph_gradient: []const f32 = (try graph.gradOf(parameter)).data;
        for (graph_gradient, kit_grads[gradient_start..][0..graph_gradient.len]) |expected, computed| {
            // A gradient as large as 3.6 rounds in its own last digits: the tolerance grows with it.
            const tolerance: f32 = 1e-6 * @max(1.0, @abs(expected));
            try expectApproxEqAbs(expected, computed, tolerance);
        }
        gradient_start += graph_gradient.len;
    }
    try expectEqual(@as(usize, layout.params_floats), gradient_start);
}

test "gpu learn: the running scale on the kit is RunningScale's - three batches, the scale to the bit" {
    // BMPC's running scale moved by three batches of 10 divergences, on the kit's CPU twin (`running_scale_update`,
    // the scale persisting in acts from batch to batch) and by zimrnum's `RunningScale(f32)`: after each batch the
    // scale and its reciprocal, to the bit - the same order statistics (any correct sort), the same interpolation and
    // the same step (zimrmath's `quantileOfSorted` and `runningScaleStep`). The batches: one wide (its spread well
    // above 1), one narrow (its spread under 1, so the floor counts it as 1), one with repeated values.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const batch_size: usize = 10;
    const batches = [3][batch_size]f32{
        .{ 3.2, 0.1, 7.5, 1.9, 0.4, 5.6, 2.2, 0.8, 4.1, 6.3 },
        .{ 0.31, 0.29, 0.35, 0.3, 0.33, 0.28, 0.32, 0.34, 0.3, 0.31 },
        .{ 2.0, 2.0, 0.5, 2.0, 9.0, 0.5, 2.0, 2.0, 9.0, 2.0 },
    };
    const rate: f32 = 0.1;
    var layout: kit_mlp.KitLayout = .{};
    const values_offset: u32 = layout.reserveActs(@intCast(batch_size));
    const scratch_offset: u32 = layout.reserveActs(@intCast(batch_size));
    const scale_offset: u32 = layout.reserveActs(1);
    const inverse_scale_offset: u32 = layout.reserveActs(1);
    layout.requireFitsKit(zn_mlp);
    const acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(acts, 0);
    // The scale starts at 1, as `RunningScale`'s does.
    acts[scale_offset] = 1;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    pipe.upload(.acts, acts);
    var cpu_scale: zn.RunningScale(f32) = .{ .tau = rate };
    var cpu_scratch: [batch_size]f32 = undefined;
    for (batches) |batch| {
        pipe.uploadAt(.acts, values_offset, &batch);
        pipe.params = .{
            .count = @intCast(batch_size),
            .x_off = values_offset,
            .z_off = scratch_offset,
            .v_off = scale_offset,
            .e_off = inverse_scale_offset,
            .tau = rate,
        };
        pipe.run("running_scale_update", 1);
        try cpu_scale.update(&batch, &cpu_scratch);
        const kit_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
        try expectEqual(cpu_scale.value, kit_acts[scale_offset]);
        try expectEqual(1 / cpu_scale.value, kit_acts[inverse_scale_offset]);
        // The batch's copy is sorted, and the batch itself left as it was.
        try expectEqualSlices(f32, &cpu_scratch, kit_acts[scratch_offset..][0..batch_size]);
        try expectEqualSlices(f32, &batch, kit_acts[values_offset..][0..batch_size]);
    }
    // The three batches moved it: 1 -> toward 6.x, then toward the floor's 1, then toward 8.5.
    try expect(cpu_scale.value > 1.5);
}

test "gpu learn: the kit's SGD is zimrnum's sgdMomentum over five warm steps, and plain SGD at momentum 0" {
    // `sgd` over 12 parameters on the kit's CPU twin against zimrnum's `sgdMomentum` - and at momentum 0 against its
    // `sgdStep`, which momentum 0 must reduce to - over FIVE steps, each with gradients of its own, from a velocity
    // that is not zero: the warm path, which a first step from rest cannot test (claude.md: an operation that keeps
    // state is a different function on its first call). The weights and the velocity, to the bit, after every step.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const parameter_count: u32 = 12;
    const rate: f32 = 0.05;
    const momenta = [2]f32{ 0.9, 0 };
    for (momenta) |momentum| {
        var rng: Random.DefaultPrng = .init(41);
        const random: Random = rng.random();
        const weights: zn.Tensor(f32) = try .alloc(arena, &.{parameter_count});
        const velocity: zn.Tensor(f32) = try .alloc(arena, &.{parameter_count});
        const gradients: zn.Tensor(f32) = try .alloc(arena, &.{parameter_count});
        for (weights.data, velocity.data) |*weight, *starting_velocity| {
            weight.* = random.floatNorm(f32);
            starting_velocity.* = random.floatNorm(f32);
        }
        var pipe: compute_host.Compute(zn_mlp) = .initCpu();
        defer pipe.deinit();
        pipe.element_count = parameter_count;
        pipe.upload(.params, weights.data);
        pipe.upload(.adam_m, velocity.data);
        const is_plain_sgd: bool = momentum == 0;
        for (0..5) |_| {
            for (gradients.data) |*gradient| {
                gradient.* = random.floatNorm(f32);
            }
            pipe.upload(.grads, gradients.data);
            pipe.params = .{ .count = parameter_count, .w_off = 0, .rate = rate, .beta1 = momentum };
            pipe.run("sgd", parameter_count);
            if (is_plain_sgd) {
                try zn.sgdStep(f32, weights, weights, gradients, rate);
            } else {
                try zn.sgdMomentum(f32, weights, weights, gradients, velocity, rate, momentum);
            }
            const kit_weights: []const f32 = pipe.readLatest(.params) orelse return error.NoReadback;
            const kit_velocity: []const f32 = pipe.readLatest(.adam_m) orelse return error.NoReadback;
            try expectEqualSlices(f32, weights.data, kit_weights);
            // At momentum 0 the velocity is the step's gradient itself.
            const expected_velocity: []const f32 = if (is_plain_sgd) gradients.data else velocity.data;
            try expectEqualSlices(f32, expected_velocity, kit_velocity);
        }
    }
}

test "gpu learn: the policy's update on the kit is PolicyLearner's - the scale, the clip and Adam, over two updates" {
    // The fixture's policy learning on its world model's rolled latents, every dynamics head's stacked into one batch:
    // on zimrnum's graph as the CPU agent's `PolicyLearner.update` does it - the latents copied from the rollout's
    // values, the planner's targets for every head's copy of a stored step, the running scale moved by the first
    // step's divergences (`PolicyDistillationLoss.updateScale`), the backward, `clipGradNorm` and Adam with epsilon
    // 1e-5 - and on the kit's CPU twin by `robot_bmpc_kit.KitPolicyLearner.update`, the latents read in the rollout's
    // wide rows. The clip's limit is set low enough to engage. After each of two updates: the running scale, the
    // clip's norm, every gradient of the policy before the clip and every parameter after the step, to rounding (the
    // latents themselves differ in their last bits: the two world models computed them).
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var fixture: WorldModelFixture = undefined;
    try fixture.init(arena);
    defer fixture.deinit();
    const horizon: usize = WorldModelFixture.horizon;
    const window_count: usize = WorldModelFixture.window_count;
    const head_count: usize = WorldModelFixture.dynamics_head_count;
    const latent_width: usize = WorldModelFixture.latent_width;
    const action_width: usize = WorldModelFixture.action_width;
    const stacked_windows: usize = head_count * window_count;
    const options: WorldModelFixture.KitPolicyLearner.Options = .{ .gradient_clip = 0.05 };
    // -- The CPU agent's policy update, on a graph of its own.
    var graph: zn.Graph(f32) = .init(arena);
    const policy_bound: []zn.Var = try fixture.policy.bind(&graph, .trained, arena);
    // The latents, step-major, each step a block of window_count rows per head (`PolicyLearner.update`'s layout).
    const latents: zn.Tensor(f32) = try .alloc(arena, &.{ horizon * stacked_windows, latent_width });
    for (0..horizon) |step| {
        for (0..head_count) |head_index| {
            const rolled: []const f32 = fixture.graph.valueOf(fixture.rollout.rolled[head_index][step]).data;
            const block_index: usize = step * head_count + head_index;
            @memcpy(latents.data[block_index * window_count * latent_width ..][0..rolled.len], rolled);
        }
    }
    const unfinished: []zn.Tensor(f32) = try arena.alloc(zn.Tensor(f32), horizon);
    for (unfinished) |*column| {
        column.* = try zn.ones(f32, arena, &.{ stacked_windows, 1 });
    }
    const loss: zrl.PolicyDistillationLoss(f32) = try .build(
        &graph,
        try graph.constant(latents),
        unfinished,
        fixture.policy,
        policy_bound,
        .{
            .horizon = horizon,
            .batch = stacked_windows,
            .rho = options.rho,
            .entropy_coefficient = options.entropy_coefficient,
            .log_std_low = options.log_std_low,
            .log_std_high = options.log_std_high,
        },
        arena,
    );
    // The planner's targets, the same for every head's copy of a stored step.
    for (0..horizon) |step| {
        for (0..head_count) |head_index| {
            for (0..window_count) |window| {
                const stored_row: usize = step * window_count + window;
                const loss_row: usize = (step * head_count + head_index) * window_count + window;
                const stored_means: []const f32 = fixture.planner_means[stored_row * action_width ..][0..action_width];
                const stored_log_stds: []const f32 =
                    fixture.planner_log_stds[stored_row * action_width ..][0..action_width];
                @memcpy(loss.target_means.data[loss_row * action_width ..][0..action_width], stored_means);
                @memcpy(loss.target_log_stds.data[loss_row * action_width ..][0..action_width], stored_log_stds);
            }
        }
    }
    var kl_scale: zn.RunningScale(f32) = .{ .tau = options.scale_rate };
    const scale_scratch: []f32 = try arena.alloc(f32, stacked_windows);
    var optimizer: zn.Optimizer(f32) = try .init(arena, &graph, policy_bound, .{
        .adam = .{ .rate = options.learning_rate, .epsilon = options.epsilon },
    });
    // -- The kit's world model forward fills the wide rows the policy reads.
    fixture.world_model.forward(&fixture.pipe);
    // The kit's learner with the same options as the CPU side's - the fixture built it with BMPC's.
    var learner: WorldModelFixture.KitPolicyLearner = fixture.policy_learner;
    learner.options = options;
    for (1..3) |step| {
        try graph.recompute();
        try loss.updateScale(&graph, &kl_scale, scale_scratch);
        try graph.recompute();
        try graph.backward(loss.total);
        // The gradients before the clip scales them in place.
        var cpu_gradients: ArrayList(f32) = .empty;
        for (policy_bound) |parameter| {
            try cpu_gradients.appendSlice(arena, (try graph.gradOf(parameter)).data);
        }
        const cpu_norm: f32 = try zn.clipGradNorm(f32, &graph, policy_bound, options.gradient_clip);
        try optimizer.step(&graph);
        learner.update(&fixture.pipe, @intCast(step));
        const kit_acts: []const f32 = fixture.pipe.readLatest(.acts) orelse return error.NoReadback;
        const kit_params: []const f32 = fixture.pipe.readLatest(.params) orelse return error.NoReadback;
        const kit_grads: []const f32 = fixture.pipe.readLatest(.grads) orelse return error.NoReadback;
        try expectApproxEqRel(kl_scale.value, kit_acts[learner.scale_offset], 1e-5);
        // The gradients, before the clip (the kit applies its factor inside Adam, so its grads are unclipped).
        var largest_gradient: f32 = 0;
        for (cpu_gradients.items) |gradient| {
            largest_gradient = @max(largest_gradient, @abs(gradient));
        }
        const policy_start: usize = learner.network.paramsStart();
        const kit_policy_gradients: []const f32 = kit_grads[policy_start..][0..cpu_gradients.items.len];
        for (cpu_gradients.items, kit_policy_gradients) |expected, computed| {
            try expectApproxEqAbs(expected, computed, 1e-5 * largest_gradient);
        }
        const kit_norm: f32 = kit_acts[learner.clip_norm_offset];
        try expect(cpu_norm > options.gradient_clip);
        try expectApproxEqRel(cpu_norm, kit_norm, 1e-4);
        var params_start: usize = learner.network.paramsStart();
        for (policy_bound) |parameter| {
            const cpu_values: []const f32 = graph.valueOf(parameter).data;
            for (cpu_values, kit_params[params_start..][0..cpu_values.len]) |expected, computed| {
                try expectApproxEqAbs(expected, computed, 2e-7);
            }
            params_start += cpu_values.len;
        }
        try expectEqual(@as(usize, learner.network.paramsEnd()), params_start);
    }
}

test "gpu learn: the value targets on the kit are LatentValueTargets' - every stored step's, through every head" {
    // The fixture's world model, one step of lookahead: at every stored step's true latent the policy draws an action
    // (the same noise on both sides), the reward head says what it earns, each of the 2 dynamics heads where it
    // leads, and each of the 2 target value heads what that is worth - R + gamma / heads x sum over heads of the
    // target heads' mean. On zimrnum's graph as zimrrl's `LatentValueTargets` computes it, and on the kit's CPU twin
    // by `robot_bmpc_kit.KitValueTargets`, into the world model's value targets: every stored step's, to rounding.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var fixture: WorldModelFixture = undefined;
    try fixture.init(arena);
    defer fixture.deinit();
    const horizon: usize = WorldModelFixture.horizon;
    const window_count: usize = WorldModelFixture.window_count;
    const observation_width: usize = WorldModelFixture.observation_width;
    const stored_rows: usize = horizon * window_count;
    // -- zimrrl's LatentValueTargets, over frozen handles of the same networks.
    var graph: zn.Graph(f32) = .init(arena);
    const encoder_bound: []zn.Var = try fixture.encoder.bind(&graph, .frozen, arena);
    const policy_bound: []zn.Var = try fixture.policy.bind(&graph, .frozen, arena);
    var dynamics_bounds: [WorldModelFixture.dynamics_head_count][]const zn.Var = undefined;
    for (&dynamics_bounds, fixture.dynamics) |*bound, head| {
        bound.* = try head.bind(&graph, .frozen, arena);
    }
    const reward_bound: []zn.Var = try fixture.reward_head.bind(&graph, .frozen, arena);
    var target_bounds: [WorldModelFixture.value_head_count][]const zn.Var = undefined;
    for (&target_bounds, fixture.target_value_heads) |*bound, target_head| {
        bound.* = try target_head.bind(&graph, .frozen, arena);
    }
    const targets_builder: zrl.LatentValueTargets(f32) = try .build(
        &graph,
        fixture.encoder,
        encoder_bound,
        fixture.policy,
        policy_bound,
        &fixture.dynamics,
        &dynamics_bounds,
        fixture.reward_head,
        reward_bound,
        &fixture.target_value_heads,
        &target_bounds,
        .{ .rows = stored_rows, .discount = WorldModelFixture.discount },
        arena,
    );
    // The stored steps' observations: the window's o_0 .. o_(H-1), step-major - its first H blocks.
    const stored_observations: []const f32 = fixture.observations[0 .. stored_rows * observation_width];
    @memcpy(targets_builder.observations.data, stored_observations);
    const cpu_targets: []f32 = try arena.alloc(f32, stored_rows);
    const noise_rng: zn.Rng = .init(WorldModelFixture.target_noise_seed);
    try targets_builder.compute(&graph, noise_rng, cpu_targets);
    // -- The kit's: the rollout's forward encodes the window, then the targets.
    fixture.world_model.rollout.forward(&fixture.pipe);
    fixture.target_builder.compute(&fixture.pipe);
    const kit_acts: []const f32 = fixture.pipe.readLatest(.acts) orelse return error.NoReadback;
    const kit_targets: []const f32 = kit_acts[fixture.world_model.value_targets_offset..][0..stored_rows];
    // To rounding, and ABSOLUTE rounding: a decoded value is a sum over 101 bins of probability x bin position, the
    // positions reaching +-10 on the axis, so its rounding is the size of those terms - not of the result, which for
    // untrained heads sits near zero.
    for (cpu_targets, kit_targets) |expected, computed| {
        try expectApproxEqAbs(expected, computed, 2e-6);
    }
    // The region held the fixture's uploaded targets (12 + 5 cos, for the loss's tests); the kit wrote over it.
    try expect(@abs(kit_targets[0] - fixture.value_targets[0]) > 1);
}

test "gpu learn: the kit's descriptors stay small enough to pass by value" {
    // `kit_mlp`'s head: a network, an application and the learners built of them are passed and stored by value -
    // made once, never changed, every copy describing the same regions. That stays cheap only while they stay small:
    // a few hundred bytes, against a dispatch's microseconds. A descriptor that grew past this - by holding an array
    // of numbers instead of a slice into the arena, say - should be passed by pointer instead, or slimmed.
    const largest_descriptor_bytes: usize = 512;
    const descriptor_sizes = [_]usize{
        @sizeOf(kit_mlp.KitNetwork(zn_mlp)),
        @sizeOf(kit_mlp.KitNetwork(zn_mlp).Application),
        @sizeOf(bmpc_kit.KitRollout(zn_mlp)),
        @sizeOf(bmpc_kit.KitWorldModel(zn_mlp)),
        @sizeOf(bmpc_kit.KitValueTargets(zn_mlp)),
        @sizeOf(bmpc_kit.KitPolicyLearner(zn_mlp)),
    };
    for (descriptor_sizes) |descriptor_size| {
        try expect(descriptor_size <= largest_descriptor_bytes);
    }
}

test "gpu learn: the world model's loss with finished windows on the kit is WorldModelLoss's" {
    // The fixture's window, two of its four windows running past their episodes' ends: window 1 finished from step 1
    // on, window 3 from step 2. A finished window still rolls forward, but counts for nothing in the loss from then
    // on: its consistency rows drop out of the step's mean, which becomes the mean over the windows still counting;
    // its reward and value target rows are all zeros, costing nothing. On zimrnum's graph by
    // `LatentRollout.setFinished`, on the kit by `KitRollout.writeFinished`'s counting column and mean factors.
    // The total and every trained parameter's gradient, to rounding.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var fixture: WorldModelFixture = undefined;
    try fixture.init(arena);
    defer fixture.deinit();
    const horizon: usize = WorldModelFixture.horizon;
    const window_count: usize = WorldModelFixture.window_count;
    const latent_width: usize = WorldModelFixture.latent_width;
    // Step-major: step 0 none, step 1 window 1, step 2 windows 1 and 3.
    const finished = [_]f32{ 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1 };
    // -- zimrnum's graph.
    try fixture.rollout.setFinished(&finished);
    try fixture.graph.recompute();
    try fixture.graph.backward(fixture.loss.total);
    const graph_total: f32 = fixture.graph.valueOf(fixture.loss.total).data[0];
    // -- The kit: the flags written into a host copy of acts, their two regions uploaded.
    const world_model: WorldModelFixture.KitWorldModel = fixture.world_model;
    const rollout: WorldModelFixture.KitRollout = world_model.rollout;
    const host_acts: []f32 = try arena.alloc(f32, fixture.layout.acts_floats);
    rollout.writeFinished(host_acts, &finished);
    const counting_floats: usize = horizon * window_count;
    fixture.pipe.uploadAt(.acts, rollout.counting_offset, host_acts[rollout.counting_offset..][0..counting_floats]);
    fixture.pipe.uploadAt(.acts, rollout.mean_factors_offset, host_acts[rollout.mean_factors_offset..][0..horizon]);
    world_model.forward(&fixture.pipe);
    world_model.rowLosses(&fixture.pipe);
    world_model.backward(&fixture.pipe);
    const kit_acts: []const f32 = fixture.pipe.readLatest(.acts) orelse return error.NoReadback;
    const kit_grads: []const f32 = fixture.pipe.readLatest(.grads) orelse return error.NoReadback;
    // The total from the kit's numbers: each step's consistency the mean over its counting windows; the finished
    // rows' cross-entropies read back as 0, the means still over the whole batch.
    var consistency_sum: f64 = 0;
    var reward_sum: f64 = 0;
    var value_sum: f64 = 0;
    for (rollout.dynamics_heads, 0..) |head, head_index| {
        var step_weight: f64 = 1;
        for (head.step_applications, 0..) |step, step_index| {
            const predicted: []const f32 = kit_acts[step.outputsOffset()..][0 .. window_count * latent_width];
            const target_start: u32 = rollout.encodedLatentsOffset(@intCast(step_index + 1));
            const target: []const f32 = kit_acts[target_start..][0 .. window_count * latent_width];
            const counting: []const f32 = kit_acts[rollout.countingAt(step_index)..][0..window_count];
            var squared_error_sum: f64 = 0;
            for (0..window_count) |window| {
                for (0..latent_width) |column| {
                    const value_index: usize = window * latent_width + column;
                    const difference: f64 = predicted[value_index] - target[value_index];
                    squared_error_sum += counting[window] * difference * difference;
                }
            }
            const mean_factor: f64 = kit_acts[rollout.meanFactorAt(step_index)];
            const whole_batch_mean: f64 = squared_error_sum / _f64(predicted.len);
            consistency_sum += step_weight / _f64(horizon) * whole_batch_mean * mean_factor;
            const HeadApplication: type = WorldModelFixture.KitWorldModel.HeadApplication;
            const head_rewards: []const HeadApplication = world_model.reward_applications[head_index];
            const reward_losses_offset: u32 = head_rewards[step_index].row_losses_offset;
            for (kit_acts[reward_losses_offset..][0..window_count], counting) |row_loss, window_counting| {
                if (window_counting == 0) {
                    try expectEqual(@as(f32, 0), row_loss);
                }
                reward_sum += step_weight / _f64(horizon) * row_loss / _f64(window_count);
            }
            for (world_model.value_applications[head_index][step_index]) |value_at_step| {
                for (kit_acts[value_at_step.row_losses_offset..][0..window_count]) |row_loss| {
                    const value_heads: f64 = _f64(WorldModelFixture.value_head_count);
                    const value_share: f64 = step_weight / (_f64(horizon) * value_heads);
                    value_sum += value_share * row_loss / _f64(window_count);
                }
            }
            step_weight *= WorldModelFixture.rho;
        }
    }
    const heads_divisor: f64 = _f64(WorldModelFixture.dynamics_head_count);
    const kit_total: f64 = 20 * consistency_sum / heads_divisor + 0.1 * reward_sum / heads_divisor +
        0.1 * value_sum / heads_divisor;
    try expectApproxEqAbs(graph_total, _f32(kit_total), 1e-5);
    var gradient_start: usize = 0;
    for (try fixture.trainedBounds(arena)) |bound| {
        for (bound) |parameter| {
            const graph_gradient: []const f32 = (try fixture.graph.gradOf(parameter)).data;
            for (graph_gradient, kit_grads[gradient_start..][0..graph_gradient.len]) |expected, computed| {
                try expectApproxEqAbs(expected, computed, 1e-6);
            }
            gradient_start += graph_gradient.len;
        }
    }
    // The flags changed the loss: the step factors are 4/3 and 2, the finished rows' terms gone.
    try expectEqual(@as(f32, 2), kit_acts[rollout.meanFactorAt(2)]);
}

test "gpu learn: the value heads' dropout on the kit is WorldModelLoss's - the same masks, every gradient" {
    // The fixture's world model with its value heads dropping out (25% of their first layer's units, for the test):
    // on zimrnum's graph a second `WorldModelLoss` on the same rollout, handed a generator - each value head at each
    // step and dynamics head its own split of it, the mask drawn as the loss is built; on the kit the same masks,
    // drawn from the same generator split the same way (`KitWorldModel.writeValueDropoutMasks`). Every trained
    // parameter's gradient, to rounding - and the dropout changed the loss.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var fixture: WorldModelFixture = undefined;
    try fixture.init(arena);
    defer fixture.deinit();
    const scalar: zn.CategoricalScalar(f32) = .{};
    const dropout_rng: zn.Rng = .init(171);
    // -- zimrnum's graph: the loss again, with dropout.
    const dropout_loss: zrl.WorldModelLoss(f32) = try .build(
        fixture.graph,
        fixture.rollout,
        fixture.action_values,
        fixture.reward_head,
        fixture.reward_bound,
        &fixture.value_heads,
        &fixture.value_bounds,
        dropout_rng,
        .{
            .horizon = WorldModelFixture.horizon,
            .batch = WorldModelFixture.window_count,
            .bins = scalar.bin_count,
            .rho = WorldModelFixture.rho,
        },
        arena,
    );
    const window_count: usize = WorldModelFixture.window_count;
    for (0..WorldModelFixture.horizon) |step| {
        const step_rewards: []const f32 = fixture.rewards[step * window_count ..][0..window_count];
        const step_values: []const f32 = fixture.value_targets[step * window_count ..][0..window_count];
        try scalar.encodeRows(step_rewards, dropout_loss.reward_targets[step]);
        try scalar.encodeRows(step_values, dropout_loss.value_targets[step]);
    }
    try fixture.graph.recompute();
    try fixture.graph.backward(dropout_loss.total);
    const dropped_total: f32 = fixture.graph.valueOf(dropout_loss.total).data[0];
    const kept_total: f32 = fixture.graph.valueOf(fixture.loss.total).data[0];
    // -- The kit: the same masks, the whole of acts uploaded again with them.
    const world_model: WorldModelFixture.KitWorldModel = fixture.world_model;
    try world_model.writeValueDropoutMasks(fixture.host_acts, dropout_rng);
    fixture.pipe.upload(.acts, fixture.host_acts);
    world_model.forward(&fixture.pipe);
    world_model.backward(&fixture.pipe);
    const kit_grads: []const f32 = fixture.pipe.readLatest(.grads) orelse return error.NoReadback;
    var gradient_start: usize = 0;
    for (try fixture.trainedBounds(arena)) |bound| {
        for (bound) |parameter| {
            const graph_gradient: []const f32 = (try fixture.graph.gradOf(parameter)).data;
            for (graph_gradient, kit_grads[gradient_start..][0..graph_gradient.len]) |expected, computed| {
                try expectApproxEqAbs(expected, computed, 1e-6);
            }
            gradient_start += graph_gradient.len;
        }
    }
    // The masks dropped something: the loss with them is not the loss without.
    try expect(@abs(dropped_total - kept_total) > 1e-4);
}

test "gpu learn: one whole world-model update on the kit is the CPU agent's - sampled, finished, dropping out" {
    // The CPU agent's own `WorldModelLearner` (f32): a replay of two episodes, the first ending inside the sampled
    // windows; one `sample`, one `learn` - its value targets from the target heads at the policy's draw, the finished
    // windows masked, its value heads dropping out, the loss's backward, one clip, two Adams, the targets' follow.
    // The kit's `KitWorldModel` and `KitValueTargets` on the same batch - the windows as `loadWindows` lays them out,
    // the flags, the targets' noise and every dropout mask from the same generator as the CPU learner's. Every
    // parameter of every network after the update, target heads included, to rounding; and the value targets of
    // every row that counts.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const Tdmpc: type = bmpc.Bmpc(f32);
    const KitNetwork: type = kit_mlp.KitNetwork(zn_mlp);
    const observation_width: usize = 6;
    const action_width: usize = 3;
    const horizon: usize = 3;
    const window_count: usize = 4;
    var config: Tdmpc.Config = .{
        .latent_width = 16,
        .hidden_width = 16,
        .encoder_hidden_width = 16,
        .simnorm_group = 8,
        .horizon = horizon,
        .discount = 0.95,
        .windows = window_count,
        .dynamics_heads = 2,
        .value_heads = 2,
    };
    // A dropout this small window can see (BMPC's 1% might drop no unit at all here).
    config.value_dropout = 0.25;
    const networks: Tdmpc.Networks = try .init(arena, zn.Rng.init(201), observation_width, action_width, config);
    var learner: Tdmpc.WorldModelLearner = try .init(arena, networks, observation_width, action_width, config);
    // -- A replay: one character, four short episodes each cut at its last step - so a window of three steps
    //    nearly always runs past an episode's end.
    const row_layout: Tdmpc.Row = .{ .observation_width = observation_width, .action_width = action_width };
    var replay: zrl.SequenceReplay(f32) = try .init(arena, 1, 32, row_layout.width(), row_layout.doneColumn());
    const episode_lengths = [_]usize{ 2, 3, 2, 4 };
    var global_step: usize = 0;
    for (episode_lengths) |episode_length| {
        for (0..episode_length) |step| {
            var observation: [observation_width]f32 = undefined;
            var next_observation: [observation_width]f32 = undefined;
            for (&observation, &next_observation, 0..) |*value, *next_value, column| {
                value.* = 0.6 * @sin(0.37 * _f32(global_step) + _f32(column));
                next_value.* = 0.6 * @sin(0.37 * _f32(global_step + 1) + _f32(column));
            }
            var action: [action_width]f32 = undefined;
            for (&action, 0..) |*value, column| {
                value.* = 0.7 * @cos(0.53 * _f32(global_step) + _f32(column));
            }
            const is_last_step: bool = step + 1 == episode_length;
            const stored_step: Tdmpc.Step = .{
                .observation = &observation,
                .action = &action,
                .reward = 0.4 + 0.2 * @sin(_f32(global_step)),
                .next_observation = &next_observation,
                .terminated = false,
                .truncated = is_last_step,
                .target = null,
            };
            const row: []f32 = try arena.alloc(f32, row_layout.width());
            try row_layout.fill(row, stored_step);
            try replay.push(row, &.{true});
            global_step += 1;
        }
    }
    const update_rng: zn.Rng = .init(211);
    try learner.sample(&replay, update_rng, 0);
    const finished: []const f32 = try arena.dupe(f32, learner.finished);
    var finished_count: usize = 0;
    for (finished) |flag| {
        const is_finished: bool = flag == 1;
        finished_count += @intFromBool(is_finished);
    }
    // -- The kit: every network, placed in the world model's order, the policy after.
    var layout: kit_mlp.KitLayout = .{};
    const kit_encoder: KitNetwork = try .init(arena, &layout, networks.encoder);
    const kit_dynamics: []KitNetwork = try arena.alloc(KitNetwork, networks.dynamics.len);
    for (kit_dynamics, networks.dynamics) |*kit_head, head| {
        kit_head.* = try KitNetwork.init(arena, &layout, head);
    }
    const kit_reward: KitNetwork = try .init(arena, &layout, networks.reward);
    const kit_values: []KitNetwork = try arena.alloc(KitNetwork, networks.values.len);
    for (kit_values, networks.values) |*kit_value, value_head| {
        kit_value.* = try KitNetwork.init(arena, &layout, value_head);
    }
    const kit_targets: []KitNetwork = try arena.alloc(KitNetwork, networks.target_values.len);
    for (kit_targets, networks.target_values) |*kit_target, target_head| {
        kit_target.* = try KitNetwork.init(arena, &layout, target_head);
    }
    const kit_policy: KitNetwork = try .init(arena, &layout, networks.policy);
    const kit_rollout: bmpc_kit.KitRollout(zn_mlp) = try .init(arena, &layout, kit_encoder, kit_dynamics, .{
        .horizon = horizon,
        .window_count = window_count,
        .observation_width = observation_width,
        .action_width = action_width,
        .rho = config.rho,
    });
    const world_model: bmpc_kit.KitWorldModel(zn_mlp) = try .init(
        arena,
        &layout,
        kit_rollout,
        kit_reward,
        kit_values,
        kit_targets,
        .{ .value_dropout = .on },
    );
    const target_builder: bmpc_kit.KitValueTargets(zn_mlp) = try .init(
        arena,
        &layout,
        kit_rollout,
        kit_policy,
        kit_reward,
        kit_targets,
        world_model.value_targets_offset,
        .{
            .discount = config.discount,
            .log_std_low = config.spread.log_std_low,
            .log_std_high = config.spread.log_std_high,
        },
    );
    layout.requireFitsKit(zn_mlp);
    const params: []f32 = try arena.alloc(f32, layout.params_floats);
    const networks_in_order = [_]struct { kit: KitNetwork, mlp: zn.Mlp(f32) }{
        .{ .kit = kit_encoder, .mlp = networks.encoder },
        .{ .kit = kit_dynamics[0], .mlp = networks.dynamics[0] },
        .{ .kit = kit_dynamics[1], .mlp = networks.dynamics[1] },
        .{ .kit = kit_reward, .mlp = networks.reward },
        .{ .kit = kit_values[0], .mlp = networks.values[0] },
        .{ .kit = kit_values[1], .mlp = networks.values[1] },
        .{ .kit = kit_targets[0], .mlp = networks.target_values[0] },
        .{ .kit = kit_targets[1], .mlp = networks.target_values[1] },
        .{ .kit = kit_policy, .mlp = networks.policy },
    };
    for (networks_in_order) |pair| {
        pair.kit.writeParams(pair.mlp, params);
    }
    // The batch, as `loadWindows` lays it out: block 0 the windows' first observations, block t + 1 what followed
    // step t; each step's actions and rewards.
    const row_width: usize = row_layout.width();
    const observations: []f32 = try arena.alloc(f32, (horizon + 1) * window_count * observation_width);
    const actions: []f32 = try arena.alloc(f32, horizon * window_count * action_width);
    const rewards: []f32 = try arena.alloc(f32, horizon * window_count);
    for (0..horizon) |step| {
        for (0..window_count) |window| {
            const stored_index: usize = step * window_count + window;
            const stored: []const f32 = learner.window_rows[stored_index * row_width ..][0..row_width];
            if (step == 0) {
                const first_observation: []const f32 = stored[0..observation_width];
                @memcpy(observations[window * observation_width ..][0..observation_width], first_observation);
            }
            const successor_row: usize = (step + 1) * window_count + window;
            const next_start: usize = row_layout.nextObservationStart();
            const next_observation: []const f32 = stored[next_start..][0..observation_width];
            @memcpy(observations[successor_row * observation_width ..][0..observation_width], next_observation);
            const action: []const f32 = stored[row_layout.actionStart()..][0..action_width];
            @memcpy(actions[stored_index * action_width ..][0..action_width], action);
            rewards[stored_index] = stored[row_layout.rewardColumn()];
        }
    }
    // The targets' noise, as the CPU learner draws it: its `learn` generator split 1, each stored row's own stream.
    const target_rng: zn.Rng = update_rng.split(1);
    const target_noise: []f32 = try arena.alloc(f32, horizon * window_count * action_width);
    for (0..horizon * window_count) |stored_row| {
        const row_rng: zn.Rng = target_rng.split(@intCast(stored_row));
        for (0..action_width) |dimension| {
            target_noise[stored_row * action_width + dimension] = row_rng.normal(f32, @intCast(dimension));
        }
    }
    // The dropout masks, as the CPU learner draws them: split 2, then each dropout node's index in its graph - the
    // nodes in the order the loss built them, which is the kit's order of value applications.
    var dropout_rngs: ArrayList(zn.Rng) = .empty;
    for (learner.graph.nodes.items, 0..) |node, node_index| {
        if (node.op == .dropout_op) {
            try dropout_rngs.append(arena, update_rng.split(2).split(@intCast(node_index)));
        }
    }
    const acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(acts, 0);
    kit_rollout.writeWindow(acts, observations, actions);
    kit_rollout.writeFinished(acts, finished);
    world_model.writeTargets(acts, rewards, rewards);
    target_builder.writeNoise(acts, target_noise);
    try world_model.writeValueDropoutMasksFrom(acts, dropout_rngs.items);
    const zero_moments: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(zero_moments, 0);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    pipe.upload(.params, params);
    pipe.upload(.adam_m, zero_moments);
    pipe.upload(.adam_v, zero_moments);
    pipe.upload(.acts, acts);
    // -- Both updates.
    _ = try learner.learn(update_rng);
    world_model.forward(&pipe);
    target_builder.compute(&pipe);
    world_model.backward(&pipe);
    world_model.update(&pipe, .{
        .learning_rate = config.learning_rate,
        .encoder_rate_scale = config.encoder_rate_scale,
        .gradient_clip = config.gradient_clip,
        .target_follow = config.target_follow,
    }, 1);
    const kit_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const kit_params: []const f32 = pipe.readLatest(.params) orelse return error.NoReadback;
    // The value targets of every row that counts (a finished row's starts in another episode, and is masked).
    const kit_value_targets: []const f32 = kit_acts[world_model.value_targets_offset..][0 .. horizon * window_count];
    for (learner.value_target_values, kit_value_targets, finished) |expected, computed, flag| {
        if (flag == 0) {
            try expectApproxEqAbs(expected, computed, 2e-6);
        }
    }
    // Every parameter after the update, the policy's untouched.
    var params_start: usize = 0;
    for (networks_in_order) |pair| {
        for ((try pair.mlp.params(arena)).tensors) |tensor| {
            for (tensor.data, kit_params[params_start..][0..tensor.data.len]) |expected, computed| {
                try expectApproxEqAbs(expected, computed, 3e-7);
            }
            params_start += tensor.data.len;
        }
    }
    try expectEqual(@as(usize, layout.params_floats), params_start);
    // The batch did cross an episode's end, and the dropout did drop.
    try expect(finished_count > 0);
    try expect(dropout_rngs.items.len == horizon * networks.dynamics.len * networks.values.len);
}

test "gpu learn: the planner's scores on the kit are LatentPlanScorer's - both objectives, pessimistic" {
    // The fixture's world model scoring 6 candidate plans of 3 actions for each of 2 states, every candidate rolled
    // under both dynamics heads and read by both value heads: on zimrnum's graph by zimrrl's `LatentPlanScorer`, on
    // the kit's CPU twin by `robot_bmpc_kit.KitPlanScorer` - for the discounted sum and for the mean over the plan's
    // prefixes, each with a pessimism of 0.7 so the variance counts too. Every candidate's score and variance, to
    // rounding.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var fixture: WorldModelFixture = undefined;
    try fixture.init(arena);
    defer fixture.deinit();
    const KitNetwork: type = kit_mlp.KitNetwork(zn_mlp);
    const horizon: u32 = 3;
    const state_count: u32 = 2;
    const candidate_count: u32 = 6;
    const observation_width: u32 = WorldModelFixture.observation_width;
    const action_width: u32 = WorldModelFixture.action_width;
    const row_count: usize = state_count * candidate_count;
    const observations: []f32 = try arena.alloc(f32, state_count * observation_width);
    for (observations, 0..) |*value, index| {
        value.* = 0.8 * @sin(0.61 * _f32(index) + 0.2);
    }
    const actions: []f32 = try arena.alloc(f32, horizon * row_count * action_width);
    for (actions, 0..) |*value, index| {
        value.* = 0.9 * @sin(1.27 * _f32(index) + 0.5);
    }
    const objectives = [_]zrl.PlanObjective{ .final, .mean_over_depths };
    for (objectives) |objective| {
        // -- zimrrl's scorer, over frozen handles of the fixture's networks.
        var graph: zn.Graph(f32) = .init(arena);
        const encoder_bound: []zn.Var = try fixture.encoder.bind(&graph, .frozen, arena);
        var dynamics_bounds: [WorldModelFixture.dynamics_head_count][]const zn.Var = undefined;
        for (&dynamics_bounds, fixture.dynamics) |*bound, head| {
            bound.* = try head.bind(&graph, .frozen, arena);
        }
        const reward_bound: []zn.Var = try fixture.reward_head.bind(&graph, .frozen, arena);
        var value_bounds: [WorldModelFixture.value_head_count][]const zn.Var = undefined;
        for (&value_bounds, fixture.value_heads) |*bound, value_head| {
            bound.* = try value_head.bind(&graph, .frozen, arena);
        }
        const pessimism: f32 = 0.7;
        const scorer: zrl.LatentPlanScorer(f32) = try .build(
            &graph,
            fixture.encoder,
            encoder_bound,
            &fixture.dynamics,
            &dynamics_bounds,
            fixture.reward_head,
            reward_bound,
            &fixture.value_heads,
            &value_bounds,
            observation_width,
            action_width,
            .{
                .horizon = horizon,
                .states = state_count,
                .candidates = candidate_count,
                .discount = WorldModelFixture.discount,
                .objective = objective,
                .pessimism = pessimism,
            },
            arena,
        );
        @memcpy(scorer.observations.data, observations);
        for (scorer.actions, 0..) |step_actions, step| {
            @memcpy(step_actions.data, actions[step * row_count * action_width ..][0 .. row_count * action_width]);
        }
        const cpu_scores: []f32 = try arena.alloc(f32, row_count);
        try scorer.score(&graph, cpu_scores);
        // -- The kit's.
        var layout: kit_mlp.KitLayout = .{};
        const kit_encoder: KitNetwork = try .init(arena, &layout, fixture.encoder);
        var kit_dynamics: [WorldModelFixture.dynamics_head_count]KitNetwork = undefined;
        for (&kit_dynamics, fixture.dynamics) |*kit_head, head| {
            kit_head.* = try KitNetwork.init(arena, &layout, head);
        }
        const kit_reward: KitNetwork = try .init(arena, &layout, fixture.reward_head);
        var kit_values: [WorldModelFixture.value_head_count]KitNetwork = undefined;
        for (&kit_values, fixture.value_heads) |*kit_value, value_head| {
            kit_value.* = try KitNetwork.init(arena, &layout, value_head);
        }
        const kit_scorer: bmpc_kit.KitPlanScorer(zn_mlp) = try .init(
            arena,
            &layout,
            kit_encoder,
            &kit_dynamics,
            kit_reward,
            &kit_values,
            observation_width,
            action_width,
            .{
                .horizon = horizon,
                .states = state_count,
                .candidates = candidate_count,
                .discount = WorldModelFixture.discount,
                .objective = objective,
                .pessimism = pessimism,
            },
        );
        layout.requireFitsKit(zn_mlp);
        const params: []f32 = try arena.alloc(f32, layout.params_floats);
        kit_encoder.writeParams(fixture.encoder, params);
        for (kit_dynamics, fixture.dynamics) |kit_head, head| {
            kit_head.writeParams(head, params);
        }
        kit_reward.writeParams(fixture.reward_head, params);
        for (kit_values, fixture.value_heads) |kit_value, value_head| {
            kit_value.writeParams(value_head, params);
        }
        const acts: []f32 = try arena.alloc(f32, layout.acts_floats);
        @memset(acts, 0);
        @memcpy(acts[kit_scorer.observations_offset..][0..observations.len], observations);
        @memcpy(acts[kit_scorer.actions_offset..][0..actions.len], actions);
        kit_scorer.writeWeights(acts);
        var pipe: compute_host.Compute(zn_mlp) = .initCpu();
        defer pipe.deinit();
        pipe.element_count = layout.largestBuffer();
        pipe.upload(.params, params);
        pipe.upload(.acts, acts);
        kit_scorer.score(&pipe);
        const kit_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
        const kit_scores: []const f32 = kit_acts[kit_scorer.scores_offset..][0..row_count];
        const kit_variances: []const f32 = kit_acts[kit_scorer.variances_offset..][0..row_count];
        // To ABSOLUTE rounding: a decoded value is a sum over 101 bins of probability x position, positions to +-10.
        for (cpu_scores, kit_scores) |expected, computed| {
            try expectApproxEqAbs(expected, computed, 2e-6);
        }
        // A variance is a sum of squared deviations of estimates that each carry that rounding: its own rounding is
        // relative to it - a ten-thousandth, or 1e-8 for a variance near zero.
        for (scorer.score_variances, kit_variances) |expected, computed| {
            const variance_tolerance: f32 = @max(1e-8, 1e-4 * @abs(expected));
            try expectApproxEqAbs(expected, computed, variance_tolerance);
        }
        // The candidates differ, so the ranking means something.
        try expect(@abs(cpu_scores[0] - cpu_scores[1]) > 1e-4);
    }
}

test "gpu learn: the policy's plans on the kit are LatentPolicyPlans' - drawn, rolled, placed among the candidates" {
    // The fixture's policy proposing 3 plans of 3 actions for each of 2 states, rolled through the first dynamics
    // head, with reanalyze's wider spread (log s in [-2, 1]): on zimrnum's graph by zimrrl's `LatentPolicyPlans`, on
    // the kit's CPU twin by `robot_bmpc_kit.KitPolicyPlans` with the same noise (each (state, plan, step, dimension)'s
    // counter-based draw). Each state's plans are the first 3 of its 6 candidates; every action of every step, to
    // rounding - and every other candidate row left as it was.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var fixture: WorldModelFixture = undefined;
    try fixture.init(arena);
    defer fixture.deinit();
    const KitNetwork: type = kit_mlp.KitNetwork(zn_mlp);
    const horizon: u32 = 3;
    const state_count: u32 = 2;
    const candidate_count: u32 = 6;
    const plan_count: u32 = 3;
    const observation_width: u32 = WorldModelFixture.observation_width;
    const action_width: u32 = WorldModelFixture.action_width;
    const candidate_rows: usize = state_count * candidate_count;
    const plan_rows: usize = state_count * plan_count;
    const spread: zrl.TanhMeanGaussian(f32).Options = .{ .log_std_low = -2, .log_std_high = 1 };
    const observations: []f32 = try arena.alloc(f32, state_count * observation_width);
    for (observations, 0..) |*value, index| {
        value.* = 0.8 * @sin(0.61 * _f32(index) + 0.2);
    }
    const plans_rng: zn.Rng = .init(221);
    // -- zimrrl's plans, over frozen handles of the fixture's networks.
    var graph: zn.Graph(f32) = .init(arena);
    const plans: zrl.LatentPolicyPlans(f32) = try .build(
        &graph,
        fixture.encoder,
        try fixture.encoder.bind(&graph, .frozen, arena),
        fixture.dynamics[0],
        try fixture.dynamics[0].bind(&graph, .frozen, arena),
        fixture.policy,
        try fixture.policy.bind(&graph, .frozen, arena),
        .{
            .horizon = horizon,
            .states = state_count,
            .plans = plan_count,
            .candidates = candidate_count,
            .spread = spread,
        },
        arena,
    );
    @memcpy(plans.observations.data, observations);
    const cpu_actions: []zn.Tensor(f32) = try arena.alloc(zn.Tensor(f32), horizon);
    for (cpu_actions) |*step_actions| {
        step_actions.* = try zn.Tensor(f32).alloc(arena, &.{ candidate_rows, action_width });
        @memset(step_actions.data, 0);
    }
    try plans.fill(&graph, plans_rng, cpu_actions);
    // -- The kit's: a scorer for the candidates' layout, the plans beside it.
    var layout: kit_mlp.KitLayout = .{};
    const kit_encoder: KitNetwork = try .init(arena, &layout, fixture.encoder);
    const kit_dynamics: KitNetwork = try .init(arena, &layout, fixture.dynamics[0]);
    const kit_reward: KitNetwork = try .init(arena, &layout, fixture.reward_head);
    const kit_value: KitNetwork = try .init(arena, &layout, fixture.value_heads[0]);
    const kit_policy: KitNetwork = try .init(arena, &layout, fixture.policy);
    const kit_scorer: bmpc_kit.KitPlanScorer(zn_mlp) = try .init(
        arena,
        &layout,
        kit_encoder,
        &.{kit_dynamics},
        kit_reward,
        &.{kit_value},
        observation_width,
        action_width,
        .{ .horizon = horizon, .states = state_count, .candidates = candidate_count, .discount = 0.95 },
    );
    const plans_options: bmpc_kit.KitPolicyPlans(zn_mlp).Options = .{
        .plans = plan_count,
        .log_std_low = spread.log_std_low,
        .log_std_high = spread.log_std_high,
    };
    const kit_plans: bmpc_kit.KitPolicyPlans(zn_mlp) = try .init(
        arena,
        &layout,
        kit_scorer,
        kit_policy,
        kit_dynamics,
        plans_options,
    );
    layout.requireFitsKit(zn_mlp);
    const params: []f32 = try arena.alloc(f32, layout.params_floats);
    kit_encoder.writeParams(fixture.encoder, params);
    kit_dynamics.writeParams(fixture.dynamics[0], params);
    kit_reward.writeParams(fixture.reward_head, params);
    kit_value.writeParams(fixture.value_heads[0], params);
    kit_policy.writeParams(fixture.policy, params);
    // The noise as `fill` draws it: each state's own stream, indexed by (plan x horizon + step) x action width +
    // dimension; laid out [step][state x plan][dimension].
    const noise: []f32 = try arena.alloc(f32, horizon * plan_rows * action_width);
    for (0..state_count) |state| {
        const state_rng: zn.Rng = plans_rng.split(@intCast(state));
        for (0..plan_count) |plan| {
            for (0..horizon) |step| {
                for (0..action_width) |dimension| {
                    const noise_index: u32 = @intCast((plan * horizon + step) * action_width + dimension);
                    const plan_row: usize = state * plan_count + plan;
                    const at: usize = (step * plan_rows + plan_row) * action_width + dimension;
                    noise[at] = state_rng.normal(f32, noise_index);
                }
            }
        }
    }
    const acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(acts, 0);
    @memcpy(acts[kit_scorer.observations_offset..][0..observations.len], observations);
    kit_plans.writeNoise(acts, noise);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    pipe.upload(.params, params);
    pipe.upload(.acts, acts);
    kit_plans.fill(&pipe);
    const kit_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    var drawn_values: usize = 0;
    for (cpu_actions, 0..) |step_actions, step| {
        const step_floats: usize = candidate_rows * action_width;
        const kit_step: []const f32 = kit_acts[kit_scorer.actions_offset + step * step_floats ..][0..step_floats];
        for (step_actions.data, kit_step) |expected, computed| {
            try expectApproxEqAbs(expected, computed, 1e-6);
            if (expected != 0) {
                drawn_values += 1;
            }
        }
    }
    // Every policy row of every step was drawn (a draw of exactly 0 has probability 0); no other row was touched.
    try expectEqual(@as(usize, horizon * plan_rows * action_width), drawn_values);
}

test "gpu learn: one MPPI round on the kit is Mppi's - the sample, the elites (NaN, infinities, ties), the refit" {
    // zimrrl's `Mppi` and the kit's `robot_bmpc_kit.KitMppi` for 2 states of 8 candidates (the first 2 the policy's),
    // 3 elites, plans of 3 steps of 4 actions: one round's sample from a cold start with the same counter-based noise,
    // then one refit on the same scores. State 0's scores hold a NaN (ranked as 0), a +inf (the highest finite, so it
    // takes the whole weight), a -inf and a tie; state 1's best three tie, so their order (the higher candidate first,
    // as the host's stable sort read from the end gives it) and their equal weights are tested. The candidates, the
    // elites exactly, their weights, and the refitted means and spreads, to rounding.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var fixture: WorldModelFixture = undefined;
    try fixture.init(arena);
    defer fixture.deinit();
    const KitNetwork: type = kit_mlp.KitNetwork(zn_mlp);
    const horizon: u32 = 3;
    const state_count: u32 = 2;
    const candidate_count: u32 = 8;
    const action_width: u32 = WorldModelFixture.action_width;
    const candidate_rows: usize = state_count * candidate_count;
    const mppi_options: zrl.Mppi(f32).Options = .{
        .horizon = horizon,
        .action_width = action_width,
        .states = state_count,
        .candidates = candidate_count,
        .policy_candidates = 2,
        .elites = 3,
        .temperature = 0.5,
        .min_spread = 0.05,
        .max_spread = 2,
    };
    const sample_rng: zn.Rng = .init(231);
    const not_a_number: f32 = nan(f32);
    const infinity: f32 = inf(f32);
    const scores = [_]f32{
        0.3, not_a_number, 1.2,  1.2, -infinity, 0.7, infinity, -0.5,
        0.1, 0.2,          0.25, 0.9, 0.9,       0.9, -1,       0.05,
    };
    // -- zimrrl's.
    const cpu_mppi: zrl.Mppi(f32) = try .init(arena, mppi_options);
    try cpu_mppi.begin(&.{ false, false });
    const cpu_actions: []zn.Tensor(f32) = try arena.alloc(zn.Tensor(f32), horizon);
    for (cpu_actions) |*step_actions| {
        step_actions.* = try zn.Tensor(f32).alloc(arena, &.{ candidate_rows, action_width });
        @memset(step_actions.data, 0);
    }
    try cpu_mppi.sample(cpu_actions, sample_rng, 0);
    try cpu_mppi.refit(cpu_actions, &scores);
    // -- The kit's: a scorer for the candidates' layout, the search beside it.
    var layout: kit_mlp.KitLayout = .{};
    const kit_encoder: KitNetwork = try .init(arena, &layout, fixture.encoder);
    const kit_dynamics: KitNetwork = try .init(arena, &layout, fixture.dynamics[0]);
    const kit_reward: KitNetwork = try .init(arena, &layout, fixture.reward_head);
    const kit_value: KitNetwork = try .init(arena, &layout, fixture.value_heads[0]);
    const kit_scorer: bmpc_kit.KitPlanScorer(zn_mlp) = try .init(
        arena,
        &layout,
        kit_encoder,
        &.{kit_dynamics},
        kit_reward,
        &.{kit_value},
        WorldModelFixture.observation_width,
        action_width,
        .{ .horizon = horizon, .states = state_count, .candidates = candidate_count, .discount = 0.95 },
    );
    const kit_mppi: bmpc_kit.KitMppi(zn_mlp) = .init(&layout, kit_scorer.searchShape(), .{
        .policy_candidates = @intCast(mppi_options.policy_candidates),
        .elites = @intCast(mppi_options.elites),
        .temperature = mppi_options.temperature,
        .min_spread = mppi_options.min_spread,
        .max_spread = mppi_options.max_spread,
    });
    layout.requireFitsKit(zn_mlp);
    // The round's noise as `sample` draws it: the generator split by the round, then the state; indexed in the
    // state's stream by (candidate x horizon + step) x action width + dimension. The policy's rows draw none.
    const noise: []f32 = try arena.alloc(f32, candidate_rows * horizon * action_width);
    @memset(noise, 0);
    for (0..state_count) |state| {
        const state_rng: zn.Rng = sample_rng.split(0).split(@intCast(state));
        for (mppi_options.policy_candidates..candidate_count) |candidate| {
            for (0..horizon) |step| {
                for (0..action_width) |dimension| {
                    const noise_index: usize = (candidate * horizon + step) * action_width + dimension;
                    const candidate_row: usize = state * candidate_count + candidate;
                    const at: usize = (candidate_row * horizon + step) * action_width + dimension;
                    noise[at] = state_rng.normal(f32, @intCast(noise_index));
                }
            }
        }
    }
    const acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(acts, 0);
    kit_mppi.writeColdStart(acts);
    kit_mppi.writeNoise(acts, 0, noise);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    pipe.upload(.acts, acts);
    kit_mppi.sample(&pipe, 0);
    pipe.uploadAt(.acts, kit_scorer.scores_offset, &scores);
    kit_mppi.refit(&pipe);
    const kit_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    // The candidates, the policy's rows untouched.
    for (cpu_actions, 0..) |step_actions, step| {
        const step_floats: usize = candidate_rows * action_width;
        const kit_step: []const f32 = kit_acts[kit_scorer.actions_offset + step * step_floats ..][0..step_floats];
        for (step_actions.data, kit_step) |expected, computed| {
            try expectApproxEqAbs(expected, computed, 1e-6);
        }
    }
    // The elites exactly - state 0: the +inf, then the tie's higher candidate, then its lower; state 1: the three-way
    // tie from the highest candidate down - and their weights.
    const elite_count: usize = mppi_options.elites;
    for (cpu_mppi.elite_candidates, kit_acts[kit_mppi.elites_offset..][0 .. state_count * elite_count]) |cpu, kit| {
        try expectEqual(_f32(cpu), kit);
    }
    try expectEqualSlices(usize, &.{ 6, 3, 2, 13 - 8, 12 - 8, 11 - 8 }, cpu_mppi.elite_candidates);
    for (cpu_mppi.elite_weights, kit_acts[kit_mppi.weights_offset..][0 .. state_count * elite_count]) |cpu, kit| {
        try expectApproxEqAbs(cpu, kit, 1e-7);
    }
    // The refitted Gaussians.
    const gaussian_floats: usize = state_count * horizon * action_width;
    for (cpu_mppi.mean, kit_acts[kit_mppi.mean_offset..][0..gaussian_floats]) |expected, computed| {
        try expectApproxEqAbs(expected, computed, 1e-6);
    }
    for (cpu_mppi.spread, kit_acts[kit_mppi.spread_offset..][0..gaussian_floats]) |expected, computed| {
        try expectApproxEqAbs(expected, computed, 1e-6);
    }
}

/// The kit's search drawing plans of `horizon` steps at knots - `fine_steps` each a knot, then one every `knot_span`
/// steps - for 2 states of 8 candidates (the first 2 the flow's, untouched), actions of the fixture's width: with
/// planted means, spreads and noise, every candidate's every step is its knots' value (mean + spread x noise, clamped)
/// at a knot and the straight line between two; the refit fits each knot to the elites' values at the knot's step; a
/// warm start 2 steps on gives each knot the old plan 2 steps later - between knots where it falls between them, 0
/// past the plan's end. All against the host's own geometry and arithmetic.
fn expectKnotSearch(fine_steps: u32, knot_span: u32, horizon: u32) !void {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var fixture: WorldModelFixture = undefined;
    try fixture.init(arena);
    defer fixture.deinit();
    // The host's geometry, written apart from the kernels' (`zn_mlp.planKnots`).
    const HostKnots = struct {
        fine: u32,
        span: u32,
        steps: u32,

        fn count(geometry: @This()) u32 {
            return geometry.fine + (geometry.steps - geometry.fine) / geometry.span;
        }

        fn stepOf(geometry: @This(), knot: u32) u32 {
            if (knot < geometry.fine) {
                return knot;
            }
            return geometry.fine - 1 + (knot - (geometry.fine - 1)) * geometry.span;
        }

        fn atOrBefore(geometry: @This(), step: u32) u32 {
            if (step < geometry.fine) {
                return step;
            }
            return geometry.fine - 1 + (step - (geometry.fine - 1)) / geometry.span;
        }

        fn stepsPast(geometry: @This(), step: u32) u32 {
            if (step < geometry.fine) {
                return 0;
            }
            return (step - (geometry.fine - 1)) % geometry.span;
        }

        /// A curve given at the knots, read at `step`: the knot's value, or the straight line to the next.
        fn read(geometry: @This(), at_knots: []const f32, step: u32) f32 {
            const knot: u32 = geometry.atOrBefore(step);
            const past: u32 = geometry.stepsPast(step);
            if (past == 0) {
                return at_knots[knot];
            }
            const share: f32 = _f32(past) / _f32(geometry.span);
            return at_knots[knot] + share * (at_knots[knot + 1] - at_knots[knot]);
        }
    };
    const geometry: HostKnots = .{ .fine = fine_steps, .span = knot_span, .steps = horizon };
    const knots: u32 = geometry.count();
    const KitNetwork: type = kit_mlp.KitNetwork(zn_mlp);
    const state_count: u32 = 2;
    const candidate_count: u32 = 8;
    const proposals: u32 = 2;
    const elite_count: u32 = 3;
    const action_width: u32 = WorldModelFixture.action_width;
    const candidate_rows: u32 = state_count * candidate_count;
    var layout: kit_mlp.KitLayout = .{};
    const kit_encoder: KitNetwork = try .init(arena, &layout, fixture.encoder);
    const kit_dynamics: KitNetwork = try .init(arena, &layout, fixture.dynamics[0]);
    const kit_reward: KitNetwork = try .init(arena, &layout, fixture.reward_head);
    const kit_value: KitNetwork = try .init(arena, &layout, fixture.value_heads[0]);
    const kit_scorer: bmpc_kit.KitPlanScorer(zn_mlp) = try .init(
        arena,
        &layout,
        kit_encoder,
        &.{kit_dynamics},
        kit_reward,
        &.{kit_value},
        WorldModelFixture.observation_width,
        action_width,
        .{ .horizon = horizon, .states = state_count, .candidates = candidate_count, .discount = 0.95 },
    );
    const kit_mppi: bmpc_kit.KitMppi(zn_mlp) = .init(&layout, kit_scorer.searchShape(), .{
        .policy_candidates = proposals,
        .elites = elite_count,
        .temperature = 0.5,
        .min_spread = 0.05,
        .max_spread = 2,
        .fine_steps = fine_steps,
        .knot_span = knot_span,
    });
    layout.requireFitsKit(zn_mlp);
    try expectEqual(knots, kit_mppi.knotCount());
    // Planted: means and spreads per [state][knot][action], noise per [row][knot][action], scores per row.
    const gaussian_floats: u32 = state_count * knots * action_width;
    const means: []f32 = try arena.alloc(f32, gaussian_floats);
    const spreads: []f32 = try arena.alloc(f32, gaussian_floats);
    for (means, spreads, 0..) |*mean, *spread, index| {
        const at: f32 = _f32(index);
        mean.* = 0.6 * @sin(0.7 * at + 0.2);
        spread.* = 0.3 + 0.2 * @cos(1.3 * at);
    }
    const noise: []f32 = try arena.alloc(f32, candidate_rows * knots * action_width);
    for (noise, 0..) |*value, index| {
        const at: f32 = _f32(index);
        value.* = 1.8 * @sin(2.1 * at + 0.5);
    }
    var scores: [16]f32 = undefined;
    for (&scores, 0..) |*score, row| {
        const at: f32 = _f32(row);
        score.* = @cos(1.7 * at) + 0.01 * at;
    }
    const acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(acts, 0);
    @memcpy(acts[kit_mppi.mean_offset..][0..gaussian_floats], means);
    @memcpy(acts[kit_mppi.spread_offset..][0..gaussian_floats], spreads);
    kit_mppi.writeNoise(acts, 0, noise);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    pipe.upload(.acts, acts);
    kit_mppi.sample(&pipe, 0);
    pipe.uploadAt(.acts, kit_scorer.scores_offset, &scores);
    kit_mppi.refit(&pipe);
    const kit_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    // Each drawn row's knot values, and the curve through them, per dimension.
    const knot_values: []f32 = try arena.alloc(f32, knots);
    const KnotValues = struct {
        fn fill(
            into: []f32,
            row: u32,
            dimension: u32,
            planted_means: []const f32,
            planted_spreads: []const f32,
            planted_noise: []const f32,
            knot_count: u32,
        ) void {
            const state: u32 = row / candidate_count;
            for (into, 0..) |*value, knot_index| {
                const knot: u32 = @intCast(knot_index);
                const gaussian_index: u32 = (state * knot_count + knot) * action_width + dimension;
                const noise_index: u32 = (row * knot_count + knot) * action_width + dimension;
                const proposal: f32 = planted_means[gaussian_index] +
                    planted_spreads[gaussian_index] * planted_noise[noise_index];
                value.* = clamp(proposal, -1.0, 1.0);
            }
        }
    };
    // The sample: every drawn candidate's every step; the flow's rows untouched (0).
    for (0..candidate_rows) |row_index| {
        const row: u32 = @intCast(row_index);
        const is_proposal: bool = row % candidate_count < proposals;
        for (0..action_width) |dimension_index| {
            const dimension: u32 = @intCast(dimension_index);
            KnotValues.fill(knot_values, row, dimension, means, spreads, noise, knots);
            for (0..horizon) |step_index| {
                const step: u32 = @intCast(step_index);
                const at: usize = kit_scorer.actions_offset + (step * candidate_rows + row) * action_width + dimension;
                const expected: f32 = if (is_proposal) 0 else geometry.read(knot_values, step);
                try expectApproxEqAbs(expected, kit_acts[at], 1e-6);
            }
        }
    }
    // The refit: each state's 3 best rows by score, weighed exp(0.5 (score - best)), each knot fitted to their values
    // at the knot's step (the flow's rows' values there are 0).
    const refit_means: []f32 = try arena.alloc(f32, gaussian_floats);
    for (0..state_count) |state_index| {
        const state: u32 = @intCast(state_index);
        var order: [8]u32 = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
        const row_scores: []const f32 = scores[state * candidate_count ..][0..candidate_count];
        const ByScore = struct {
            fn higher(context: []const f32, a: u32, b: u32) bool {
                return context[a] > context[b];
            }
        };
        sortSlice(u32, &order, row_scores, ByScore.higher);
        var weights: [3]f32 = undefined;
        var weight_sum: f32 = 0;
        for (&weights, order[0..elite_count]) |*weight, candidate| {
            weight.* = @exp(0.5 * (row_scores[candidate] - row_scores[order[0]]));
            weight_sum += weight.*;
        }
        for (&weights) |*weight| {
            weight.* /= weight_sum;
        }
        for (0..action_width) |dimension_index| {
            const dimension: u32 = @intCast(dimension_index);
            for (0..knots) |knot_index| {
                const knot: u32 = @intCast(knot_index);
                const knot_step: u32 = geometry.stepOf(knot);
                var elite_values: [3]f32 = undefined;
                for (&elite_values, order[0..elite_count]) |*value, candidate| {
                    const row: u32 = state * candidate_count + candidate;
                    KnotValues.fill(knot_values, row, dimension, means, spreads, noise, knots);
                    value.* = if (candidate < proposals) 0 else geometry.read(knot_values, knot_step);
                }
                var mean: f32 = 0;
                for (weights, elite_values) |weight, value| {
                    mean += weight * value;
                }
                var variance: f32 = 0;
                for (weights, elite_values) |weight, value| {
                    variance += weight * (value - mean) * (value - mean);
                }
                const index: u32 = (state * knots + knot) * action_width + dimension;
                refit_means[index] = mean;
                try expectApproxEqAbs(mean, kit_acts[kit_mppi.mean_offset + index], 1e-5);
                const spread: f32 = clamp(@sqrt(variance), 0.05, 2);
                try expectApproxEqAbs(spread, kit_acts[kit_mppi.spread_offset + index], 1e-5);
            }
        }
    }
    // The warm start, 2 steps on: each knot the old plan 2 steps later, 0 past its end; every spread the ceiling.
    const flags = [_]f32{ 1, 1 };
    pipe.uploadAt(.acts, kit_mppi.warm_flags_offset, &flags);
    kit_mppi.begin(&pipe, 2);
    const warm_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const old_curve: []f32 = try arena.alloc(f32, knots);
    for (0..state_count) |state_index| {
        const state: u32 = @intCast(state_index);
        for (0..action_width) |dimension_index| {
            const dimension: u32 = @intCast(dimension_index);
            for (old_curve, 0..) |*value, knot_index| {
                value.* = refit_means[(state * knots + _u32(knot_index)) * action_width + dimension];
            }
            for (0..knots) |knot_index| {
                const knot: u32 = @intCast(knot_index);
                const source_step: u32 = geometry.stepOf(knot) + 2;
                const expected: f32 = if (source_step >= horizon) 0 else geometry.read(old_curve, source_step);
                const index: usize = (state * knots + knot) * action_width + dimension;
                try expectApproxEqAbs(expected, warm_acts[kit_mppi.mean_offset + index], 1e-5);
                try expectEqual(@as(f32, 2), warm_acts[kit_mppi.spread_offset + index]);
            }
        }
    }
}

test "gpu learn: MPPI in knots - drawn at the knots, straight between them, refitted at them, shifted along them" {
    // One scale - knots at steps 0, 3, 6 of 7 - and two: every step of the first 4 a knot, then every 4th to step 19
    // of 20 (knots at 0, 1, 2, 3, 7, 11, 15, 19), the far half's knots one per jump of a 4-step model.
    try expectKnotSearch(1, 3, 7);
    try expectKnotSearch(4, 4, 20);
}

test "gpu learn: two decisions on the kit are the CPU actor's - cold then warm, every target, spread and action" {
    // The CPU agent's own `Actor` (f32) and the kit's `robot_bmpc_kit.KitPlanner` deciding for 2 states: the policy's
    // 2 plans among 8 candidates, 2 rounds of sample, score and refit under both dynamics heads and both value heads,
    // 3 elites, the drawn elite's first action jittered for exploration. The first decision is cold (an episode's
    // start); the second warm - the kit's Gaussians carried over in acts from the first, shifted one step. Every
    // piece's noise is the actor's, drawn from the same generators split the same way. After each decision: every
    // target, first spread and explored action, to rounding, and every chosen elite exactly.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const Tdmpc: type = bmpc.Bmpc(f32);
    const KitNetwork: type = kit_mlp.KitNetwork(zn_mlp);
    const observation_width: u32 = 6;
    const action_width: u32 = 3;
    const state_count: u32 = 2;
    const config: Tdmpc.Config = .{
        .latent_width = 16,
        .hidden_width = 16,
        .encoder_hidden_width = 16,
        .simnorm_group = 8,
        .horizon = 3,
        .discount = 0.95,
        .dynamics_heads = 2,
        .value_heads = 2,
    };
    const planner_config: Tdmpc.PlannerConfig = .{
        .horizon = 3,
        .candidates = 8,
        .policy_candidates = 2,
        .elites = 3,
        .iterations = 2,
    };
    const horizon: u32 = @intCast(planner_config.horizon);
    const candidate_count: u32 = @intCast(planner_config.candidates);
    const plan_count: u32 = @intCast(planner_config.policy_candidates);
    const rounds: u32 = @intCast(planner_config.iterationsFor(action_width));
    const networks: Tdmpc.Networks = try .init(arena, zn.Rng.init(241), observation_width, action_width, config);
    const actor: Tdmpc.Actor = try .init(
        arena,
        networks,
        observation_width,
        action_width,
        state_count,
        config,
        planner_config,
    );
    // -- The kit's planner over the same networks.
    var layout: kit_mlp.KitLayout = .{};
    const kit_encoder: KitNetwork = try .init(arena, &layout, networks.encoder);
    const kit_dynamics: []KitNetwork = try arena.alloc(KitNetwork, networks.dynamics.len);
    for (kit_dynamics, networks.dynamics) |*kit_head, head| {
        kit_head.* = try KitNetwork.init(arena, &layout, head);
    }
    const kit_reward: KitNetwork = try .init(arena, &layout, networks.reward);
    const kit_values: []KitNetwork = try arena.alloc(KitNetwork, networks.values.len);
    for (kit_values, networks.values) |*kit_value, value_head| {
        kit_value.* = try KitNetwork.init(arena, &layout, value_head);
    }
    const kit_policy: KitNetwork = try .init(arena, &layout, networks.policy);
    const scorer: bmpc_kit.KitPlanScorer(zn_mlp) = try .init(
        arena,
        &layout,
        kit_encoder,
        kit_dynamics,
        kit_reward,
        kit_values,
        observation_width,
        action_width,
        .{
            .horizon = horizon,
            .states = state_count,
            .candidates = candidate_count,
            .discount = config.discount,
            .objective = planner_config.objective,
            .pessimism = planner_config.pessimism,
        },
    );
    const plans_options: bmpc_kit.KitPolicyPlans(zn_mlp).Options = .{
        .plans = plan_count,
        .log_std_low = config.spread.log_std_low,
        .log_std_high = config.spread.log_std_high,
    };
    const policy_plans: bmpc_kit.KitPolicyPlans(zn_mlp) = try .init(
        arena,
        &layout,
        scorer,
        kit_policy,
        kit_dynamics[0],
        plans_options,
    );
    const mppi: bmpc_kit.KitMppi(zn_mlp) = .init(&layout, scorer.searchShape(), .{
        .policy_candidates = plan_count,
        .elites = @intCast(planner_config.elites),
        .temperature = config.temperature,
        .min_spread = config.min_spread,
        .max_spread = config.max_spread,
        .rounds = rounds,
    });
    const planner: bmpc_kit.KitPlanner(zn_mlp) = .{ .scorer = scorer, .policy_plans = policy_plans, .mppi = mppi };
    layout.requireFitsKit(zn_mlp);
    const params: []f32 = try arena.alloc(f32, layout.params_floats);
    kit_encoder.writeParams(networks.encoder, params);
    for (kit_dynamics, networks.dynamics) |kit_head, head| {
        kit_head.writeParams(head, params);
    }
    kit_reward.writeParams(networks.reward, params);
    for (kit_values, networks.values) |kit_value, value_head| {
        kit_value.writeParams(value_head, params);
    }
    kit_policy.writeParams(networks.policy, params);
    const acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(acts, 0);
    scorer.writeWeights(acts);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    pipe.upload(.params, params);
    pipe.upload(.acts, acts);
    const action_floats: usize = state_count * action_width;
    const decision_seeds = [_]u32{ 251, 252 };
    for (decision_seeds, 0..) |seed, decision_index| {
        const decision_rng: zn.Rng = .init(seed);
        const is_first_decision: bool = decision_index == 0;
        const first_steps = [_]bool{ is_first_decision, is_first_decision };
        const observations: []f32 = try arena.alloc(f32, state_count * observation_width);
        for (observations, 0..) |*value, index| {
            value.* = 0.7 * @sin(0.53 * _f32(index) + _f32(decision_index));
        }
        // -- The CPU actor's decision.
        const decision: Tdmpc.Decision = .{
            .actions = try arena.alloc(f32, action_floats),
            .target_means = try arena.alloc(f32, action_floats),
            .target_spreads = try arena.alloc(f32, action_floats),
        };
        try actor.act(observations, &first_steps, .explore, decision_rng, decision);
        // -- The kit's inputs, drawn as the actor draws them (`KitPlanner.writeDecisionInputs`), uploaded region by
        //    region - the Gaussians the last decision left in acts stay where they are.
        planner.writeDecisionInputs(acts, observations, &first_steps, decision_rng, 0);
        planner.uploadDecisionInputs(&pipe, acts);
        // -- The kit's decision.
        planner.decide(&pipe, .explore);
        const kit_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
        const kit_targets: []const f32 = kit_acts[mppi.targets_offset..][0..action_floats];
        const kit_spreads: []const f32 = kit_acts[mppi.targets_offset + action_floats ..][0..action_floats];
        const kit_actions: []const f32 = kit_acts[mppi.actions_offset..][0..action_floats];
        for (decision.target_means, kit_targets) |expected, computed| {
            try expectApproxEqAbs(expected, computed, 1e-6);
        }
        for (decision.target_spreads, kit_spreads) |expected, computed| {
            try expectApproxEqAbs(expected, computed, 1e-6);
        }
        for (decision.actions, kit_actions) |expected, computed| {
            try expectApproxEqAbs(expected, computed, 1e-6);
        }
        for (0..state_count) |state| {
            const cpu_chosen: usize = actor.mppi.chosen_rows[state] - state * candidate_count;
            try expectEqual(_f32(cpu_chosen), kit_acts[mppi.chosen_offset + state]);
        }
    }
}

/// The kit learner's tests' setup: `networks` placed on a kit layout in the world model's order (the policy after),
/// a `KitLearner` over them, every network's numbers written, and each kit network paired with the CPU network it
/// copies - the pairs in the layout's order, for comparing every parameter after an update.
const KitLearnerSetup = struct {
    const KitNetwork = kit_mlp.KitNetwork(zn_mlp);
    const NetworkPair = struct { kit: KitNetwork, mlp: zn.Mlp(f32) };

    layout: kit_mlp.KitLayout,
    learner: bmpc_kit.KitLearner(zn_mlp),
    pairs: []const NetworkPair,
    kit_policy: KitNetwork,
    params: []f32,
    zero_moments: []f32,
    host_acts: []f32,

    fn init(
        arena: Allocator,
        networks: bmpc.Bmpc(f32).Networks,
        observation_width: u32,
        action_width: u32,
        config: bmpc.Bmpc(f32).Config,
        options: bmpc_kit.KitLearner(zn_mlp).Options,
    ) !KitLearnerSetup {
        var layout: kit_mlp.KitLayout = .{};
        var pairs: ArrayList(NetworkPair) = .empty;
        const kit_encoder: KitNetwork = try .init(arena, &layout, networks.encoder);
        try pairs.append(arena, .{ .kit = kit_encoder, .mlp = networks.encoder });
        const kit_dynamics: []KitNetwork = try arena.alloc(KitNetwork, networks.dynamics.len);
        for (kit_dynamics, networks.dynamics) |*kit_head, head| {
            kit_head.* = try KitNetwork.init(arena, &layout, head);
            try pairs.append(arena, .{ .kit = kit_head.*, .mlp = head });
        }
        const kit_reward: KitNetwork = try .init(arena, &layout, networks.reward);
        try pairs.append(arena, .{ .kit = kit_reward, .mlp = networks.reward });
        const kit_values: []KitNetwork = try arena.alloc(KitNetwork, networks.values.len);
        for (kit_values, networks.values) |*kit_value, value_head| {
            kit_value.* = try KitNetwork.init(arena, &layout, value_head);
            try pairs.append(arena, .{ .kit = kit_value.*, .mlp = value_head });
        }
        const kit_targets: []KitNetwork = try arena.alloc(KitNetwork, networks.target_values.len);
        for (kit_targets, networks.target_values) |*kit_target, target_head| {
            kit_target.* = try KitNetwork.init(arena, &layout, target_head);
            try pairs.append(arena, .{ .kit = kit_target.*, .mlp = target_head });
        }
        const kit_policy: KitNetwork = try .init(arena, &layout, networks.policy);
        try pairs.append(arena, .{ .kit = kit_policy, .mlp = networks.policy });
        var learner: bmpc_kit.KitLearner(zn_mlp) = try .init(arena, &layout, .{
            .encoder = kit_encoder,
            .dynamics = kit_dynamics,
            .reward = kit_reward,
            .values = kit_values,
            .target_values = kit_targets,
            .policy = kit_policy,
        }, observation_width, action_width, config, options);
        layout.requireFitsKit(zn_mlp);
        const params: []f32 = try arena.alloc(f32, layout.params_floats);
        for (pairs.items) |pair| {
            pair.kit.writeParams(pair.mlp, params);
        }
        const zero_moments: []f32 = try arena.alloc(f32, layout.params_floats);
        @memset(zero_moments, 0);
        const host_acts: []f32 = try learner.allocateHostActs(arena, layout.acts_floats);
        const setup: KitLearnerSetup = .{
            .layout = layout,
            .learner = learner,
            .pairs = pairs.items,
            .kit_policy = kit_policy,
            .params = params,
            .zero_moments = zero_moments,
            .host_acts = host_acts,
        };
        return setup;
    }

    /// Every buffer's starting contents uploaded: the parameters, Adam's zero moments, the host's copy of acts.
    fn uploadStart(setup: *const KitLearnerSetup, pipe: *compute_host.Compute(zn_mlp)) void {
        pipe.element_count = setup.layout.largestBuffer();
        pipe.upload(.params, setup.params);
        pipe.upload(.adam_m, setup.zero_moments);
        pipe.upload(.adam_v, setup.zero_moments);
        pipe.upload(.acts, setup.host_acts);
    }

    /// The largest gap between the kit's parameters and the CPU networks' - every network, in the layout's order.
    fn largestParameterGap(
        setup: *const KitLearnerSetup,
        arena: Allocator,
        kit_params: []const f32,
    ) !f32 {
        var largest_gap: f32 = 0;
        var params_start: usize = 0;
        for (setup.pairs) |pair| {
            for ((try pair.mlp.params(arena)).tensors) |tensor| {
                for (tensor.data, kit_params[params_start..][0..tensor.data.len]) |expected, computed| {
                    largest_gap = @max(largest_gap, gapInUnits(expected, computed, 1.0));
                }
                params_start += tensor.data.len;
            }
        }
        return largest_gap;
    }
};

/// The kit learner's tests' replay: one character, four short episodes each cut at its last step - so a window of
/// three steps nearly always runs past an episode's end - every step stored with a planner's target (its means and
/// spreads). Built afresh for each side of a test that writes targets back.
fn learnerTestReplay(arena: Allocator, row_layout: bmpc.Bmpc(f32).Row) !zrl.SequenceReplay(f32) {
    const Tdmpc: type = bmpc.Bmpc(f32);
    const observation_width: usize = row_layout.observation_width;
    const action_width: usize = row_layout.action_width;
    var replay: zrl.SequenceReplay(f32) = try .init(arena, 1, 32, row_layout.width(), row_layout.doneColumn());
    const episode_lengths = [_]usize{ 2, 3, 2, 4 };
    var global_step: usize = 0;
    for (episode_lengths) |episode_length| {
        for (0..episode_length) |step| {
            const observation: []f32 = try arena.alloc(f32, observation_width);
            const next_observation: []f32 = try arena.alloc(f32, observation_width);
            for (observation, next_observation, 0..) |*value, *next_value, column| {
                value.* = 0.6 * @sin(0.37 * _f32(global_step) + _f32(column));
                next_value.* = 0.6 * @sin(0.37 * _f32(global_step + 1) + _f32(column));
            }
            const action: []f32 = try arena.alloc(f32, action_width);
            const target_means: []f32 = try arena.alloc(f32, action_width);
            const target_spreads: []f32 = try arena.alloc(f32, action_width);
            for (action, target_means, target_spreads, 0..) |*value, *mean, *spread, column| {
                value.* = 0.7 * @cos(0.53 * _f32(global_step) + _f32(column));
                mean.* = 0.5 * @sin(0.71 * _f32(global_step) + _f32(column));
                spread.* = 0.05 + 0.6 * (0.5 + 0.5 * @cos(1.1 * _f32(global_step + column)));
            }
            const is_last_step: bool = step + 1 == episode_length;
            const stored_step: Tdmpc.Step = .{
                .observation = observation,
                .action = action,
                .reward = 0.4 + 0.2 * @sin(_f32(global_step)),
                .next_observation = next_observation,
                .terminated = false,
                .truncated = is_last_step,
                .target = .{ .means = target_means, .spreads = target_spreads },
            };
            const row: []f32 = try arena.alloc(f32, row_layout.width());
            try row_layout.fill(row, stored_step);
            try replay.push(row, &.{true});
            global_step += 1;
        }
    }
    return replay;
}

test "gpu learn: three updates of the kit's learner are the CPU agent's - pretraining, then world model and policy" {
    // The CPU agent's own `Learner` (f32, reanalyze off) and `robot_bmpc_kit.KitLearner` on the same replay - four
    // short episodes, every stored step with a planner's target - over three updates: the first pretraining (the world
    // model alone), the next two whole (the world model, then the policy on its rolled latents, its targets read from
    // the batch's rows). The kit's batch is sampled by the same call; the targets' noise is the same split of each
    // update's generator, the dropout masks the CPU learner's own generators. After every update: every parameter of
    // every network - the policy's and the target heads' included - to rounding.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const Tdmpc: type = bmpc.Bmpc(f32);
    const KitLearner: type = bmpc_kit.KitLearner(zn_mlp);
    const observation_width: u32 = 6;
    const action_width: u32 = 3;
    var config: Tdmpc.Config = .{
        .latent_width = 16,
        .hidden_width = 16,
        .encoder_hidden_width = 16,
        .simnorm_group = 8,
        .horizon = 3,
        .discount = 0.95,
        .windows = 4,
        .dynamics_heads = 2,
        .value_heads = 2,
    };
    config.value_dropout = 0.25;
    config.reanalyze_interval = 0;
    const networks: Tdmpc.Networks = try .init(arena, zn.Rng.init(261), observation_width, action_width, config);
    var cpu_learner: Tdmpc.Learner = try .init(arena, networks, observation_width, action_width, config);
    // -- A replay of four short episodes, each step stored with a planner's target.
    const row_layout: Tdmpc.Row = .{ .observation_width = observation_width, .action_width = action_width };
    var replay: zrl.SequenceReplay(f32) = try learnerTestReplay(arena, row_layout);
    // -- The kit's learner over the same networks, placed in the world model's order, the policy after.
    const setup: KitLearnerSetup = try .init(arena, networks, observation_width, action_width, config, .{});
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    setup.uploadStart(&pipe);
    const layout: kit_mlp.KitLayout = setup.layout;
    var kit_learner: KitLearner = setup.learner;
    const pairs: []const KitLearnerSetup.NetworkPair = setup.pairs;
    // -- Three updates on each side.
    for (0..3) |update_number| {
        const update_index: u32 = @intCast(update_number);
        const pretraining: bool = update_number == 0;
        const update_rng: zn.Rng = zn.Rng.init(271).split(update_index);
        _ = try cpu_learner.update(&replay, update_rng, update_index, pretraining);
        // The CPU learner's dropout generators: split 2, then each dropout node's index in its graph.
        var dropout_rngs: ArrayList(zn.Rng) = .empty;
        for (cpu_learner.world_model.graph.nodes.items, 0..) |node, node_index| {
            if (node.op == .dropout_op) {
                try dropout_rngs.append(arena, update_rng.split(2).split(@intCast(node_index)));
            }
        }
        try kit_learner.update(&pipe, &replay, update_rng, update_index, pretraining, dropout_rngs.items);
        const kit_params: []const f32 = pipe.readLatest(.params) orelse return error.NoReadback;
        var params_start: usize = 0;
        for (pairs) |pair| {
            for ((try pair.mlp.params(arena)).tensors) |tensor| {
                for (tensor.data, kit_params[params_start..][0..tensor.data.len]) |expected, computed| {
                    try expectApproxEqAbs(expected, computed, 1e-6);
                }
                params_start += tensor.data.len;
            }
        }
        try expectEqual(@as(usize, layout.params_floats), params_start);
    }
    try expectEqual(@as(usize, 2), kit_learner.updates);
}

test "gpu learn: the kit's learner reanalyzes as the CPU agent's - replanned targets, the replay written back" {
    // The CPU agent's own `Learner` and `robot_bmpc_kit.KitLearner` with reanalyze on every real update: the first 2
    // of the 4 windows' stored states, 6 of them, planned again from scratch by a small reanalyzing planner (8
    // candidates, 2 of them the policy's, 3 elites, 2 rounds, a pessimism of 0.5) before the world model learns. Each
    // side updates its own copy of the same replay, since reanalyze writes its targets back. Over three updates - the
    // first pretraining, so not reanalyzing - every parameter, the policy's included (it learns from the new
    // targets), and every stored row of the two replays (the written-back targets among them), to rounding.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const Tdmpc: type = bmpc.Bmpc(f32);
    const KitLearner: type = bmpc_kit.KitLearner(zn_mlp);
    const observation_width: u32 = 6;
    const action_width: u32 = 3;
    var config: Tdmpc.Config = .{
        .latent_width = 16,
        .hidden_width = 16,
        .encoder_hidden_width = 16,
        .simnorm_group = 8,
        .horizon = 3,
        .discount = 0.95,
        .windows = 4,
        .dynamics_heads = 2,
        .value_heads = 2,
    };
    config.value_dropout = 0.25;
    config.reanalyze_interval = 1;
    config.reanalyze_windows = 2;
    config.reanalyzing = .{
        .horizon = 3,
        .candidates = 8,
        .policy_candidates = 2,
        .elites = 3,
        .iterations = 2,
        .pessimism = 0.5,
    };
    const networks: Tdmpc.Networks = try .init(arena, zn.Rng.init(281), observation_width, action_width, config);
    var cpu_learner: Tdmpc.Learner = try .init(arena, networks, observation_width, action_width, config);
    const row_layout: Tdmpc.Row = .{ .observation_width = observation_width, .action_width = action_width };
    var cpu_replay: zrl.SequenceReplay(f32) = try learnerTestReplay(arena, row_layout);
    var kit_replay: zrl.SequenceReplay(f32) = try learnerTestReplay(arena, row_layout);
    // Chunks of 4: the six stored states in two chunks, the second padded - as one decision over all six would.
    const setup: KitLearnerSetup = try .init(arena, networks, observation_width, action_width, config, .{
        .reanalyze_chunk_states = 4,
    });
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    setup.uploadStart(&pipe);
    var kit_learner: KitLearner = setup.learner;
    var reanalyzed_updates: usize = 0;
    for (0..3) |update_number| {
        const update_index: u32 = @intCast(update_number);
        const pretraining: bool = update_number == 0;
        const update_rng: zn.Rng = zn.Rng.init(291).split(update_index);
        const cpu_report: Tdmpc.LearnerReport = try cpu_learner.update(
            &cpu_replay,
            update_rng,
            update_index,
            pretraining,
        );
        reanalyzed_updates += @intFromBool(cpu_report.reanalyzed);
        var dropout_rngs: ArrayList(zn.Rng) = .empty;
        for (cpu_learner.world_model.graph.nodes.items, 0..) |node, node_index| {
            if (node.op == .dropout_op) {
                try dropout_rngs.append(arena, update_rng.split(2).split(@intCast(node_index)));
            }
        }
        try kit_learner.update(&pipe, &kit_replay, update_rng, update_index, pretraining, dropout_rngs.items);
        const kit_params: []const f32 = pipe.readLatest(.params) orelse return error.NoReadback;
        const largest_gap: f32 = try setup.largestParameterGap(arena, kit_params);
        try expect(largest_gap < 1e-6);
        // The replays: every stored row, the written-back targets among them.
        const cpu_rows: []const f32 = cpu_replay.environment_rings[0].data;
        const kit_rows: []const f32 = kit_replay.environment_rings[0].data;
        for (cpu_rows, kit_rows) |expected, computed| {
            try expectApproxEqAbs(expected, computed, 1e-6);
        }
    }
    try expectEqual(@as(usize, 2), reanalyzed_updates);
    try expectEqual(@as(usize, 2), kit_learner.updates);
}

/// The failure barrier's value for one row of normalised features `z` against the goal `goal` - the host's sum of the
/// two smooth hinges `lat_barrier_bwd` takes the gradient of, before the weight and the share over rows.
fn failureBarrierValue(
    z: []const f64,
    goal: []const f64,
    means: []const f64,
    spreads: []const f64,
    head_column: usize,
    up_column: usize,
    barrier: latent_kit.FailureBarrier,
) f64 {
    const head_height: f64 = z[head_column] * spreads[head_column] + means[head_column];
    const reference_head_height: f64 = goal[head_column] * spreads[head_column] + means[head_column];
    const height_error: f64 = @abs(head_height - reference_head_height);
    const head_hinge: f64 = zm.smoothHinge(f64, height_error, barrier.head_margin, barrier.head_width);
    var up_dot: f64 = 0;
    var up_square: f64 = 0;
    var reference_up_square: f64 = 0;
    for (0..3) |axis| {
        const column: usize = up_column + axis;
        const up: f64 = z[column] * spreads[column] + means[column];
        const reference_up: f64 = goal[column] * spreads[column] + means[column];
        up_dot += up * reference_up;
        up_square += up * up;
        reference_up_square += reference_up * reference_up;
    }
    const cosine: f64 = up_dot / (@sqrt(up_square) * @sqrt(reference_up_square));
    const tilt_hinge: f64 = zm.smoothHinge(f64, 1 - cosine, barrier.tilt_margin, barrier.tilt_width);
    return head_hinge + tilt_hinge;
}

test "gpu learn: the failure barrier's gradient is its value's, by central differences" {
    // `lat_barrier_bwd` on three rows of eight features - the head's height in column 2, up in columns 5 to 7 -
    // placed about both margins: head height errors of 0.10, 0.24 and 0.31 m, tilts of 30, 85 and 100 degrees. A
    // normaliser with non-trivial means and spreads, so the un-normalising is checked too. Every column's gradient
    // against central differences of the host's value, weight and share included; the other columns untouched.
    const rows: usize = 3;
    const features: usize = 8;
    const head_column: usize = 2;
    const up_column: usize = 5;
    const barrier: latent_kit.FailureBarrier = .{ .weight = 1.7 };
    const means = [features]f64{ 0.1, -0.2, 0.9, 0.0, 0.3, 0.0, 0.1, 0.8 };
    const spreads = [features]f64{ 1.0, 0.5, 0.2, 2.0, 1.0, 0.4, 0.5, 0.3 };
    const head_errors = [rows]f64{ 0.10, 0.24, 0.31 };
    const tilts_deg = [rows]f64{ 30.0, 85.0, 100.0 };
    var z: [rows * features]f64 = undefined;
    var goal: [rows * features]f64 = undefined;
    for (0..rows) |row| {
        for (0..features) |column| {
            z[row * features + column] = 0.3 * @sin(_f64(row * features + column));
            goal[row * features + column] = 0.2 * @cos(_f64(row * features + column));
        }
        // The raw head heights: the reference at 1.5 m, the character the row's error below it.
        const reference_height: f64 = 1.5;
        const head_height: f64 = reference_height - head_errors[row];
        goal[row * features + head_column] = (reference_height - means[head_column]) / spreads[head_column];
        z[row * features + head_column] = (head_height - means[head_column]) / spreads[head_column];
        // The raw up directions: the reference's straight up, the character's tilted by the row's angle in x-z.
        const tilt_rad: f64 = tilts_deg[row] * pi / 180.0;
        const reference_up = [3]f64{ 0, 0, 1 };
        const up = [3]f64{ @sin(tilt_rad), 0, @cos(tilt_rad) };
        for (0..3) |axis| {
            const column: usize = up_column + axis;
            goal[row * features + column] = (reference_up[axis] - means[column]) / spreads[column];
            z[row * features + column] = (up[axis] - means[column]) / spreads[column];
        }
    }
    // The kit's kernel on the CPU twin.
    var host_acts: [1024]f32 = @splat(0);
    const z_at: u32 = 0;
    const goal_at: u32 = 64;
    const norm_at: u32 = 128;
    for (z, goal, 0..) |z_value, goal_value, index| {
        host_acts[z_at + index] = @floatCast(z_value);
        host_acts[goal_at + index] = @floatCast(goal_value);
    }
    for (means, spreads, 0..) |mean, spread, column| {
        host_acts[norm_at + column] = @floatCast(mean);
        host_acts[norm_at + features + column] = @floatCast(spread);
    }
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = 1024;
    pipe.upload(.acts, &host_acts);
    const zero_gradients: [1024]f32 = @splat(0);
    pipe.upload(.dacts, &zero_gradients);
    pipe.params = .{
        .rows = @intCast(rows),
        .out_dim = @intCast(features),
        .y_off = z_at,
        .t_off = goal_at,
        .u_off = norm_at,
        .dy_off = 0,
        .barrier_head_column = @intCast(head_column),
        .barrier_up_column = @intCast(up_column),
        .barrier_weight = barrier.weight,
        .barrier_head_margin = barrier.head_margin,
        .barrier_head_width = barrier.head_width,
        .barrier_tilt_margin = barrier.tilt_margin,
        .barrier_tilt_width = barrier.tilt_width,
    };
    pipe.run("lat_barrier_bwd", @intCast(rows));
    const gradients: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    // Central differences of the host's value, weighted and shared over the rows as the kernel's.
    const difference_step: f64 = 1e-6;
    const row_share: f64 = barrier.weight / _f64(rows);
    for (0..rows) |row| {
        const row_goal: []const f64 = goal[row * features ..][0..features];
        for (0..features) |column| {
            var ahead: [features]f64 = z[row * features ..][0..features].*;
            var behind: [features]f64 = ahead;
            ahead[column] += difference_step;
            behind[column] -= difference_step;
            const value_ahead: f64 =
                failureBarrierValue(&ahead, row_goal, &means, &spreads, head_column, up_column, barrier);
            const value_behind: f64 =
                failureBarrierValue(&behind, row_goal, &means, &spreads, head_column, up_column, barrier);
            const numeric: f64 = row_share * (value_ahead - value_behind) / (2 * difference_step);
            try expectApproxEqAbs(numeric, gradients[row * features + column], 2e-4);
        }
    }
}

test "gpu learn: the critic's TD targets are each transition's cost plus the discounted target heads, by hand" {
    // `LatentCritic.computeTargets` on a hand-made window batch: one row, three steps of eight features - two real
    // transitions, 1 -> 2 and 2 -> 3 - with a non-trivial normaliser and the failure barrier at weight 1.5 (head
    // height in column 2, up in 5 to 7). The two target heads are set to predict known values: all but a vanishing
    // share of their softmax on the bins at 1 and 2 of the symlog axis, so they decode to e - 1 and e^2 - 1. Each
    // target must be the transition's cost - the mean squared distance from the goal where it led, plus the barrier,
    // by hand - plus 0.9 times the two heads' mean; and each input row the goal beside the state.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const Critic: type = latent_kit.LatentCritic(zn_mlp);
    const features: u32 = 8;
    const steps: u32 = 3;
    const head_column: u32 = 2;
    const up_column: u32 = 5;
    const barrier: latent_kit.FailureBarrier = .{ .weight = 1.5 };
    const means = [features]f64{ 0.1, -0.2, 0.9, 0.0, 0.3, 0.0, 0.1, 0.8 };
    const spreads = [features]f64{ 1.0, 0.5, 0.2, 2.0, 1.0, 0.4, 0.5, 0.3 };
    const source: Critic.Source = .{
        .features = features,
        .rows = 1,
        .steps = steps,
        .states_at = 0,
        .goals_at = 32,
        .norm_at = 64,
        .barrier = barrier,
        .barrier_head_column = head_column,
        .barrier_up_column = up_column,
    };
    var layout: kit_mlp.KitLayout = .{ .acts_floats = 128 };
    const critic: Critic = try .init(arena, &layout, source, .{ .heads = 2, .hidden = 4, .discount = 0.9 });
    // The target heads: their last layer's weights are zero, so their logits are its bias - 30 on one bin, 0 on the
    // rest. Bins sit 0.2 apart on [-10, 10]: bin 55 at 1, bin 60 at 2.
    const chosen_bins = [2]usize{ 55, 60 };
    for (critic.target_mlps, chosen_bins) |target_mlp, chosen_bin| {
        const tensors: []const zn.Tensor(f32) = (try target_mlp.params(arena)).tensors;
        const output_bias: []f32 = tensors[tensors.len - 1].data;
        @memset(output_bias, 0);
        output_bias[chosen_bin] = 30;
    }
    const params: []f32 = try arena.alloc(f32, layout.params_floats);
    critic.writeParams(params);
    // The window batch: states and goals after steps 1 to 3, the normaliser.
    var host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    var states: [steps * features]f64 = undefined;
    var goals: [steps * features]f64 = undefined;
    for (0..steps * features) |index| {
        states[index] = 0.4 * @sin(0.7 * _f64(index) + 0.3);
        goals[index] = 0.3 * @cos(0.5 * _f64(index));
        host_acts[source.states_at + index] = @floatCast(states[index]);
        host_acts[source.goals_at + index] = @floatCast(goals[index]);
    }
    for (means, spreads, 0..) |mean, spread, column| {
        host_acts[source.norm_at + column] = @floatCast(mean);
        host_acts[source.norm_at + features + column] = @floatCast(spread);
    }
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    pipe.upload(.params, params);
    pipe.upload(.acts, host_acts);
    critic.computeTargets(&pipe);
    const device_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    // By hand.
    const first_head_value: f64 = @exp(@as(f64, 1.0)) - 1;
    const second_head_value: f64 = @exp(@as(f64, 2.0)) - 1;
    const head_values_mean: f64 = (first_head_value + second_head_value) / 2;
    for (0..steps - 1) |transition| {
        const next_state: []const f64 = states[(transition + 1) * features ..][0..features];
        const next_goal: []const f64 = goals[(transition + 1) * features ..][0..features];
        var square_sum: f64 = 0;
        for (next_state, next_goal) |state_value, goal_value| {
            square_sum += (state_value - goal_value) * (state_value - goal_value);
        }
        const hinges: f64 =
            failureBarrierValue(next_state, next_goal, &means, &spreads, head_column, up_column, barrier);
        const cost: f64 = square_sum / _f64(features) + barrier.weight * hinges;
        try expectApproxEqAbs(cost, device_acts[critic.costs_at + transition], 1e-5);
        const target: f64 = cost + 0.9 * head_values_mean;
        try expectApproxEqAbs(target, device_acts[critic.targets_at + transition], 1e-4);
        // The input row: this step's goal, then its state.
        const input_row: []const f32 = device_acts[critic.inputs_at + transition * 2 * features ..][0 .. 2 * features];
        for (0..features) |column| {
            try expectApproxEqAbs(goals[transition * features + column], input_row[column], 1e-6);
            try expectApproxEqAbs(states[transition * features + column], input_row[features + column], 1e-6);
        }
    }
}

/// Which fit's lambda-returns `expectLambdaTargetsByHand` checks: the real one over the recorded states
/// (`CriticOptions.real_lambda`), or the imagined one over the policy rollout's (`imagined_lambda`).
const LambdaFit = enum { real, imagined };

/// THE CRITIC's LAMBDA-RETURNS BY HAND, for either fit (`LambdaFit`).
fn expectLambdaTargetsByHand(fit: LambdaFit) !void {
    // The targets check's hand-made batch as an IMAGINED rollout: one row, four steps - three transitions, 1 -> 2,
    // 2 -> 3, 3 -> 4 - of eight features, the normaliser and the barrier as there, the two target heads predicting
    // known constants (e - 1 and e^2 - 1, so every state's value is their mean). The recorded states stay zero: the
    // imagined ones are elsewhere, where `reserveImagined` says. `computeImaginedTargets` must place each goal beside
    // its IMAGINED state, charge each transition the cost where it led, and give it zimrrl's GAE return over the path
    // after it at lambda 0.8 - the last transition its one-step target, each earlier one leaning on what follows.
    // THE REAL FIT the same on the RECORDED states: they hold the path then, and the imagined place stays zero.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const Critic: type = latent_kit.LatentCritic(zn_mlp);
    const features: u32 = 8;
    const steps: u32 = 4;
    const head_column: u32 = 2;
    const up_column: u32 = 5;
    const barrier: latent_kit.FailureBarrier = .{ .weight = 1.5 };
    const means = [features]f64{ 0.1, -0.2, 0.9, 0.0, 0.3, 0.0, 0.1, 0.8 };
    const spreads = [features]f64{ 1.0, 0.5, 0.2, 2.0, 1.0, 0.4, 0.5, 0.3 };
    const block_floats: u32 = steps * features;
    const source: Critic.Source = .{
        .features = features,
        .rows = 1,
        .steps = steps,
        .states_at = 0,
        .goals_at = block_floats,
        .norm_at = 2 * block_floats,
        .barrier = barrier,
        .barrier_head_column = head_column,
        .barrier_up_column = up_column,
    };
    const imagined_states_at: u32 = 2 * block_floats + 2 * features;
    var layout: kit_mlp.KitLayout = .{ .acts_floats = imagined_states_at + block_floats };
    const discount: f32 = 0.9;
    const lambda: f32 = 0.8;
    const is_real: bool = fit == .real;
    const options: latent_kit.CriticOptions = .{
        .heads = 2,
        .hidden = 4,
        .discount = discount,
        .imagined_share = if (is_real) 0 else 1.0,
        .imagined_lambda = if (is_real) 0.92 else lambda,
        .real_lambda = if (is_real) lambda else 0,
    };
    var critic: Critic = try .init(arena, &layout, source, options);
    if (!is_real) {
        critic.reserveImagined(imagined_states_at);
    }
    const path_states_at: u32 = if (is_real) source.states_at else imagined_states_at;
    // The target heads: their last layer's weights are zero, so their logits are its bias - 30 on one bin, 0 on the
    // rest. Bins sit 0.2 apart on [-10, 10]: bin 55 at 1, bin 60 at 2.
    const chosen_bins = [2]usize{ 55, 60 };
    for (critic.target_mlps, chosen_bins) |target_mlp, chosen_bin| {
        const tensors: []const zn.Tensor(f32) = (try target_mlp.params(arena)).tensors;
        const output_bias: []f32 = tensors[tensors.len - 1].data;
        @memset(output_bias, 0);
        output_bias[chosen_bin] = 30;
    }
    const params: []f32 = try arena.alloc(f32, layout.params_floats);
    critic.writeParams(params);
    // The path's states - recorded or imagined, as the fit reads them - the goals after steps 1 to 4, and the
    // normaliser.
    var host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    var states: [steps * features]f64 = undefined;
    var goals: [steps * features]f64 = undefined;
    for (0..steps * features) |index| {
        states[index] = 0.4 * @sin(0.7 * _f64(index) + 0.3);
        goals[index] = 0.3 * @cos(0.5 * _f64(index));
        host_acts[path_states_at + index] = @floatCast(states[index]);
        host_acts[source.goals_at + index] = @floatCast(goals[index]);
    }
    for (means, spreads, 0..) |mean, spread, column| {
        host_acts[source.norm_at + column] = @floatCast(mean);
        host_acts[source.norm_at + features + column] = @floatCast(spread);
    }
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    pipe.upload(.params, params);
    pipe.upload(.acts, host_acts);
    switch (fit) {
        .real => critic.computeTargets(&pipe),
        .imagined => critic.computeImaginedTargets(&pipe),
    }
    const device_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    // By hand: every value the heads' mean; each transition's cost where it led; the returns by zimrrl's GAE.
    const first_head_value: f64 = @exp(@as(f64, 1.0)) - 1;
    const second_head_value: f64 = @exp(@as(f64, 2.0)) - 1;
    const value: f64 = (first_head_value + second_head_value) / 2;
    const transitions: usize = steps - 1;
    var rollout: [transitions]zrl.RolloutStep = undefined;
    for (&rollout, 0..) |*rollout_step, transition| {
        const next_state: []const f64 = states[(transition + 1) * features ..][0..features];
        const next_goal: []const f64 = goals[(transition + 1) * features ..][0..features];
        var square_sum: f64 = 0;
        for (next_state, next_goal) |state_value, goal_value| {
            square_sum += (state_value - goal_value) * (state_value - goal_value);
        }
        const hinges: f64 =
            failureBarrierValue(next_state, next_goal, &means, &spreads, head_column, up_column, barrier);
        const cost: f64 = square_sum / _f64(features) + barrier.weight * hinges;
        try expectApproxEqAbs(cost, device_acts[critic.costs_at + transition], 1e-5);
        rollout_step.* = .{
            .reward = cost,
            .value = value,
            .next_value = value,
            .terminal = false,
            .episode_end = false,
        };
        // The input row: this step's goal, then its imagined state.
        const input_row: []const f32 = device_acts[critic.inputs_at + transition * 2 * features ..][0 .. 2 * features];
        for (0..features) |column| {
            try expectApproxEqAbs(goals[transition * features + column], input_row[column], 1e-6);
            try expectApproxEqAbs(states[transition * features + column], input_row[features + column], 1e-6);
        }
    }
    var advantages: [transitions]f64 = undefined;
    var returns: [transitions]f64 = undefined;
    try zrl.gae(&rollout, discount, lambda, &advantages, &returns);
    for (returns, 0..) |expected, transition| {
        try expectApproxEqAbs(expected, device_acts[critic.targets_at + transition], 1e-4);
    }
}

test "gpu learn: the critic's imagined targets are lambda-returns along the imagined states, by hand" {
    try expectLambdaTargetsByHand(.imagined);
}

test "gpu learn: the critic's real targets at a lambda are lambda-returns along the recorded states, by hand" {
    try expectLambdaTargetsByHand(.real);
}

test "gpu learn: one update of the critic moves every head's prediction toward its target" {
    // The targets check's hand-made batch - one row, three steps, two transitions, the target heads predicting known
    // values (e - 1 and e^2 - 1) - and the online heads as they start, predicting about nothing. One update, at a
    // learning rate large enough to see in one step: every online head's prediction at every transition, read again
    // afterwards, is closer to its target than before, and on the target's side.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const Critic: type = latent_kit.LatentCritic(zn_mlp);
    const features: u32 = 8;
    const steps: u32 = 3;
    const source: Critic.Source = .{
        .features = features,
        .rows = 1,
        .steps = steps,
        .states_at = 0,
        .goals_at = 32,
        .norm_at = 64,
        .barrier = .{},
        .barrier_head_column = 2,
        .barrier_up_column = 5,
    };
    var layout: kit_mlp.KitLayout = .{ .acts_floats = 128 };
    const critic: Critic = try .init(arena, &layout, source, .{
        .heads = 2,
        .hidden = 8,
        .discount = 0.9,
        .learning_rate = 0.05,
    });
    // Each online head's predictions, read again after the update.
    const first_head_predictions_at: u32 = layout.reserveActs(critic.transitions);
    const second_head_predictions_at: u32 = layout.reserveActs(critic.transitions);
    const prediction_offsets: [2]u32 = .{ first_head_predictions_at, second_head_predictions_at };
    const chosen_bins = [2]usize{ 55, 60 };
    for (critic.target_mlps, chosen_bins) |target_mlp, chosen_bin| {
        const tensors: []const zn.Tensor(f32) = (try target_mlp.params(arena)).tensors;
        const output_bias: []f32 = tensors[tensors.len - 1].data;
        @memset(output_bias, 0);
        output_bias[chosen_bin] = 30;
    }
    const params: []f32 = try arena.alloc(f32, layout.params_floats);
    critic.writeParams(params);
    const zero_moments: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(zero_moments, 0);
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    for (0..steps * features) |index| {
        host_acts[source.states_at + index] = 0.4 * @sin(0.7 * _f32(index) + 0.3);
        host_acts[source.goals_at + index] = 0.3 * @cos(0.5 * _f32(index));
    }
    for (0..features) |column| {
        host_acts[source.norm_at + column] = 0;
        host_acts[source.norm_at + features + column] = 1;
    }
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    pipe.upload(.params, params);
    pipe.upload(.adam_m, zero_moments);
    pipe.upload(.adam_v, zero_moments);
    pipe.upload(.acts, host_acts);
    // Before: each online head's predictions where the transitions start.
    const input_row_width: u32 = 2 * features;
    var before: [2][2]f32 = undefined;
    critic.computeTargets(&pipe);
    for (critic.head_passes, prediction_offsets, 0..) |head_pass, prediction_offset, head_index| {
        head_pass.forward(&pipe, critic.inputs_at, input_row_width);
        bmpc_kit.decodeTwoHotRows(zn_mlp, &pipe, head_pass, critic.bins, prediction_offset);
        const device_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
        before[head_index] = device_acts[prediction_offset..][0..2].*;
    }
    // One update, then the predictions again.
    critic.update(&pipe, 1);
    const targets_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const targets: [2]f32 = targets_acts[critic.targets_at..][0..2].*;
    for (critic.head_passes, prediction_offsets, 0..) |head_pass, prediction_offset, head_index| {
        head_pass.forward(&pipe, critic.inputs_at, input_row_width);
        bmpc_kit.decodeTwoHotRows(zn_mlp, &pipe, head_pass, critic.bins, prediction_offset);
        const device_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
        const after: [2]f32 = device_acts[prediction_offset..][0..2].*;
        for (before[head_index], after, targets) |old_prediction, new_prediction, target| {
            try expect(@abs(new_prediction - target) < @abs(old_prediction - target));
            try expect(new_prediction > old_prediction);
        }
    }
}

test "gpu learn: the value tail's gradient is its value's, by central differences; a zero critic adds exactly nothing" {
    // `LatentCritic.Tail` on two windows' last states of six features. First the critic as it starts - its heads'
    // last layers zero, so its value is the same everywhere: the tail must leave a state gradient filled with
    // arbitrary numbers bit for bit as it was. Then the heads' last layers given small weights: the gradient the tail
    // adds in every state feature, against central differences of the tail's value (weight / (rows x heads) x the
    // sum of every head's decoded value), the value taken by the kit's own forward at the perturbed states.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const Critic: type = latent_kit.LatentCritic(zn_mlp);
    const features: u32 = 6;
    const rows: u32 = 2;
    const source: Critic.Source = .{
        .features = features,
        .rows = rows,
        .steps = 2,
        .states_at = 0,
        .goals_at = 0,
        .norm_at = 0,
        .barrier = .{},
        .barrier_head_column = 0,
        .barrier_up_column = 0,
    };
    var layout: kit_mlp.KitLayout = .{ .acts_floats = 64, .dacts_floats = 64 };
    const critic: Critic = try .init(arena, &layout, source, .{ .heads = 2, .hidden = 8 });
    var tail: Critic.Tail = try critic.initTail(arena, &layout, rows);
    tail.weight = 1.3;
    // The batch: goals and states at the window's end in acts, the state gradient in dacts, the values' scratch.
    const goals_at: u32 = 0;
    const states_at: u32 = 16;
    const gradient_at: u32 = 0;
    const values_at: u32 = layout.reserveActs(2 * rows);
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    for (0..rows * features) |index| {
        host_acts[goals_at + index] = 0.3 * @cos(0.9 * _f32(index));
        host_acts[states_at + index] = 0.5 * @sin(0.6 * _f32(index) + 0.2);
    }
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    // 1. The critic as it starts: nothing added, to the bit.
    const params: []f32 = try arena.alloc(f32, layout.params_floats);
    critic.writeParams(params);
    pipe.upload(.params, params);
    pipe.upload(.acts, host_acts);
    var arbitrary_gradient: [rows * features]f32 = undefined;
    for (&arbitrary_gradient, 0..) |*value, index| {
        value.* = 0.01 * _f32(index) - 0.05;
    }
    const zero_dacts: []f32 = try arena.alloc(f32, layout.dacts_floats);
    @memset(zero_dacts, 0);
    @memcpy(zero_dacts[gradient_at..][0 .. rows * features], &arbitrary_gradient);
    pipe.upload(.dacts, zero_dacts);
    tail.addGradient(&pipe, goals_at, states_at, gradient_at, false);
    const dacts_after_zero_critic: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    const untouched: []const f32 = dacts_after_zero_critic[gradient_at..][0 .. rows * features];
    for (arbitrary_gradient, untouched) |before, after| {
        try expectEqual(@as(u32, @bitCast(before)), @as(u32, @bitCast(after)));
    }
    // 2. Small last-layer weights: a value that depends on the state, and its gradient.
    for (critic.mlps) |mlp| {
        const tensors: []const zn.Tensor(f32) = (try mlp.params(arena)).tensors;
        for (tensors[tensors.len - 2].data, 0..) |*weight, index| {
            weight.* = 0.4 * @sin(1.7 * _f32(index) + 0.5);
        }
    }
    critic.writeParams(params);
    pipe.upload(.params, params);
    @memset(zero_dacts, 0);
    pipe.upload(.dacts, zero_dacts);
    tail.addGradient(&pipe, goals_at, states_at, gradient_at, false);
    const dacts_after_tail: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    const tail_gradient: []const f32 = try arena.dupe(f32, dacts_after_tail[gradient_at..][0 .. rows * features]);
    // The tail's value at a set of states, by the kit's forward.
    const difference_step: f32 = 1e-2;
    const weight_per_value: f32 = tail.weight / _f32(rows * 2);
    var largest_gradient: f32 = 0;
    for (0..rows * features) |state_index| {
        var value_at_side: [2]f32 = undefined;
        for ([2]f32{ difference_step, -difference_step }, &value_at_side) |offset, *side_value| {
            host_acts[states_at + state_index] += offset;
            pipe.uploadAt(.acts, states_at, host_acts[states_at..][0 .. rows * features]);
            tail.forwardValues(&pipe, goals_at, states_at, values_at);
            const acts_now: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
            const decoded: []const f32 = acts_now[values_at..][0 .. 2 * rows];
            var value_sum: f32 = 0;
            for (decoded) |head_value| {
                value_sum += head_value;
            }
            side_value.* = weight_per_value * value_sum;
            host_acts[states_at + state_index] -= offset;
        }
        const numeric: f32 = (value_at_side[0] - value_at_side[1]) / (2 * difference_step);
        try expectApproxEqAbs(numeric, tail_gradient[state_index], 2e-3 + 1e-2 * @abs(numeric));
        largest_gradient = @max(largest_gradient, @abs(tail_gradient[state_index]));
    }
    try expect(largest_gradient > 1e-3);
    // 3. Pessimism: the same critic, the tail reading the heads' mean plus 0.7 of their spread - its gradient against
    // central differences of that value, per row mean + beta x spread over the two heads, averaged over the rows.
    tail.pessimism = 0.7;
    @memset(zero_dacts, 0);
    pipe.upload(.dacts, zero_dacts);
    pipe.uploadAt(.acts, states_at, host_acts[states_at..][0 .. rows * features]);
    tail.addGradient(&pipe, goals_at, states_at, gradient_at, false);
    const dacts_after_pessimism: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    const pessimistic_rows: []const f32 = dacts_after_pessimism[gradient_at..][0 .. rows * features];
    const pessimistic_gradient: []const f32 = try arena.dupe(f32, pessimistic_rows);
    const weight_per_row: f32 = tail.weight / _f32(rows);
    for (0..rows * features) |state_index| {
        var pessimistic_value_at_side: [2]f32 = undefined;
        for ([2]f32{ difference_step, -difference_step }, &pessimistic_value_at_side) |offset, *side_value| {
            host_acts[states_at + state_index] += offset;
            pipe.uploadAt(.acts, states_at, host_acts[states_at..][0 .. rows * features]);
            tail.forwardValues(&pipe, goals_at, states_at, values_at);
            const acts_now: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
            const decoded: []const f32 = acts_now[values_at..][0 .. 2 * rows];
            var row_sum: f32 = 0;
            for (0..rows) |row| {
                const first_head: f32 = decoded[row];
                const second_head: f32 = decoded[rows + row];
                const mean: f32 = (first_head + second_head) / 2;
                const spread: f32 = @abs(first_head - second_head) / 2;
                row_sum += mean + tail.pessimism * spread;
            }
            side_value.* = weight_per_row * row_sum;
            host_acts[states_at + state_index] -= offset;
        }
        const numeric: f32 = (pessimistic_value_at_side[0] - pessimistic_value_at_side[1]) / (2 * difference_step);
        try expectApproxEqAbs(numeric, pessimistic_gradient[state_index], 2e-3 + 1e-2 * @abs(numeric));
    }
}

test "gpu learn: the flow on the kit is zimrrl's - the sampler's actions, the flow matching and FlowDPG gradients" {
    // `kit_mlp.KitFlow` over the velocity network of a `zimrrl.FlowPolicy` (f32): three rows, four observed numbers,
    // two actions, two hidden layers of 8, four Euler steps, three sine-cosine pairs of time. The sampler's actions
    // against zimrrl's sampled on its graph from the same conditions and noise; the flow matching gradient and
    // FlowDPG's (alpha 0.3, anchor 0.5, a cost gradient per action) against the graph's autodiff of the same losses -
    // every weight's gradient, to rounding.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const Flow: type = zrl.FlowPolicy(f32);
    const KitFlow: type = kit_mlp.KitFlow(zn_mlp);
    const condition_width: u32 = 4;
    const action_width: u32 = 2;
    const rows: u32 = 3;
    const hidden: []const usize = &.{ 8, 8 };
    const flow_options: Flow.Options = .{ .euler_steps = 4, .time_frequencies = 3, .starts_at_zero_velocity = false };
    const flow: Flow = try .init(arena, zn.Rng.init(11), condition_width, action_width, hidden, flow_options);
    var layout: kit_mlp.KitLayout = .{};
    const kit_flow: KitFlow = try .init(arena, &layout, flow.velocity, condition_width, action_width, .{
        .euler_steps = 4,
        .time_frequencies = 3,
    });
    const sampler: KitFlow.Sampler = try kit_flow.initSampler(arena, &layout, rows);
    const trainer: KitFlow.Trainer = try kit_flow.initTrainer(arena, &layout, rows);
    const sampled_actions_at: u32 = layout.reserveActs(rows * action_width);
    layout.requireFitsKit(zn_mlp);
    const params: []f32 = try arena.alloc(f32, layout.params_floats);
    kit_flow.network.writeParams(flow.velocity, params);
    // The data: conditions, noise, actions, times and cost gradients.
    var conditions: [rows * condition_width]f32 = undefined;
    for (&conditions, 0..) |*value, index| {
        value.* = 0.7 * @sin(0.9 * _f32(index) + 0.1);
    }
    var noise: [rows * action_width]f32 = undefined;
    var actions: [rows * action_width]f32 = undefined;
    var cost_gradients: [rows * action_width]f32 = undefined;
    for (&noise, &actions, &cost_gradients, 0..) |*noise_value, *action_value, *gradient_value, index| {
        noise_value.* = 0.8 * @cos(1.3 * _f32(index));
        action_value.* = 0.5 * @sin(0.4 * _f32(index) + 1.0);
        gradient_value.* = 0.6 * @cos(0.7 * _f32(index) + 0.5);
    }
    const times = [rows]f32{ 0.15, 0.5, 0.85 };
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    kit_flow.writeSamplerInputs(host_acts, sampler, &conditions, &noise);
    const width: u32 = kit_flow.wideRowWidth();
    for (0..rows) |row| {
        const training_row_start: usize = trainer.wide_rows_at + row * width;
        const row_condition: []const f32 = conditions[row * condition_width ..][0..condition_width];
        @memcpy(host_acts[training_row_start..][0..condition_width], row_condition);
    }
    @memcpy(host_acts[trainer.actions_at..][0 .. rows * action_width], &actions);
    @memcpy(host_acts[trainer.noise_at..][0 .. rows * action_width], &noise);
    @memcpy(host_acts[trainer.times_at..][0..rows], &times);
    @memcpy(host_acts[trainer.cost_gradients_at..][0 .. rows * action_width], &cost_gradients);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    pipe.upload(.params, params);
    pipe.upload(.acts, host_acts);
    const params_start: u32 = kit_flow.network.paramsStart();
    const params_end: u32 = kit_flow.network.paramsEnd();
    // 1. The sampler.
    kit_flow.sample(&pipe, sampler, .packedRows(sampled_actions_at, action_width));
    const acts_after_sampling: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const kit_actions: []const f32 = acts_after_sampling[sampled_actions_at..][0 .. rows * action_width];
    var graph: zn.Graph(f32) = .init(arena);
    const frozen_parameters: []const zn.Var = try flow.velocity.bind(&graph, .frozen, arena);
    const condition_copy: []f32 = try arena.dupe(f32, &conditions);
    const condition_tensor: zn.Tensor(f32) = try .fromSlice(condition_copy, &.{ rows, condition_width });
    const noise_tensor: zn.Tensor(f32) = try .fromSlice(try arena.dupe(f32, &noise), &.{ rows, action_width });
    const graph_actions: zn.Var = try flow.sample(arena, &graph, frozen_parameters, condition_tensor, noise_tensor);
    for (graph.valueOf(graph_actions).data, kit_actions) |expected, computed| {
        try expectApproxEqAbs(expected, computed, 1e-5);
    }
    // And on the host, from the host's copy of the weights - the sampler a fleet acts with, from a mirror.
    const input_scratch: []f32 = try arena.alloc(f32, kit_flow.wideRowWidth());
    const layer_scratch: []f32 = try arena.alloc(f32, 2 * kit_flow.network.widestOutput());
    const velocity_scratch: []f32 = try arena.alloc(f32, action_width);
    var host_action: [action_width]f32 = undefined;
    var largest_host_gap: f32 = 0;
    for (0..rows) |row| {
        const row_condition: []const f32 = conditions[row * condition_width ..][0..condition_width];
        const row_noise: []const f32 = noise[row * action_width ..][0..action_width];
        kit_flow.sampleHost(
            params,
            row_condition,
            row_noise,
            input_scratch,
            layer_scratch,
            velocity_scratch,
            &host_action,
        );
        for (host_action, kit_actions[row * action_width ..][0..action_width]) |host_value, kit_value| {
            largest_host_gap = @max(largest_host_gap, gapInUnits(host_value, kit_value, 1.0));
        }
    }
    try expect(largest_host_gap <= 1e-6);
    // 2. The flow matching gradient.
    kit_flow.flowMatchingGradient(&pipe, trainer, 1, null, .overwrite);
    const grads_after_matching: []const f32 = pipe.readLatest(.grads) orelse return error.NoReadback;
    const matching_gradients: []const f32 = try arena.dupe(f32, grads_after_matching[params_start..params_end]);
    var matching_graph: zn.Graph(f32) = .init(arena);
    const trained_parameters: []const zn.Var = try flow.velocity.bind(&matching_graph, .trained, arena);
    const matching_loss: zn.Var =
        try flow.flowMatchingLoss(arena, &matching_graph, trained_parameters, &conditions, &actions, &noise, &times);
    try matching_graph.backward(matching_loss);
    var gradient_start: usize = 0;
    for (trained_parameters) |parameter| {
        const expected_gradient: zn.Tensor(f32) = try matching_graph.gradOf(parameter);
        const computed_gradient: []const f32 = matching_gradients[gradient_start..][0..expected_gradient.data.len];
        for (expected_gradient.data, computed_gradient) |expected, computed| {
            try expectApproxEqAbs(expected, computed, 1e-5);
        }
        gradient_start += expected_gradient.data.len;
    }
    // 3. FlowDPG's gradient: the loss mean |v - u*|^2 + 0.5 mean |v - u|^2, u* from zimrrl's targets at v^ = v.
    kit_flow.flowDpgGradient(&pipe, trainer, 0.3, 0, 0.5, .overwrite);
    const grads_after_dpg: []const f32 = pipe.readLatest(.grads) orelse return error.NoReadback;
    const dpg_gradients: []const f32 = try arena.dupe(f32, grads_after_dpg[params_start..params_end]);
    var dpg_graph: zn.Graph(f32) = .init(arena);
    const dpg_parameters: []const zn.Var = try flow.velocity.bind(&dpg_graph, .trained, arena);
    var points: [rows * action_width]f32 = undefined;
    const path_velocities: zn.Tensor(f32) = try .alloc(arena, &.{ rows, action_width });
    flow.pathPointsAndVelocities(&actions, &noise, &times, &points, path_velocities.data);
    const velocity_inputs: zn.Tensor(f32) = try flow.velocityInputs(arena, &conditions, &points, &times);
    const velocity_input_var: zn.Var = try dpg_graph.constant(velocity_inputs);
    const velocity_var: zn.Var = try flow.velocityAt(&dpg_graph, dpg_parameters, velocity_input_var);
    const dpg_targets: zn.Tensor(f32) = try .alloc(arena, &.{ rows, action_width });
    const velocities_there: []const f32 = dpg_graph.valueOf(velocity_var).data;
    flow.flowDpgTargets(&actions, &noise, &times, velocities_there, &cost_gradients, 0.3, 0, dpg_targets.data);
    const target_term: zn.Var = try dpg_graph.mseLoss(velocity_var, try dpg_graph.constant(dpg_targets));
    const anchor_term: zn.Var = try dpg_graph.mseLoss(velocity_var, try dpg_graph.constant(path_velocities));
    const dpg_loss: zn.Var = try dpg_graph.add(target_term, try dpg_graph.scale(anchor_term, 0.5));
    try dpg_graph.backward(dpg_loss);
    gradient_start = 0;
    for (dpg_parameters) |parameter| {
        const expected_gradient: zn.Tensor(f32) = try dpg_graph.gradOf(parameter);
        const computed_gradient: []const f32 = dpg_gradients[gradient_start..][0..expected_gradient.data.len];
        for (expected_gradient.data, computed_gradient) |expected, computed| {
            try expectApproxEqAbs(expected, computed, 1e-5);
        }
        gradient_start += expected_gradient.data.len;
    }
}

test "gpu learn: MPPI's relative temperature weighs the elites alike whatever the scores' scale" {
    // One state, eight candidates' scores, four elites, temperature 2. Relative to the elites' spread, the weights of
    // the scores and of the same scores x 100 agree to rounding, and the worst elite weighs exp(-2) of the best; with
    // the absolute rule, scaling the scores changes the weights - the control showing the mode does something.
    const candidate_count: u32 = 8;
    const elite_count: u32 = 4;
    const scores_at: u32 = 0;
    const elites_at: u32 = 16;
    const weights_at: u32 = 32;
    const scores = [candidate_count]f32{ -0.031, -0.052, -0.017, -0.044, -0.020, -0.090, -0.025, -0.060 };
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = 64;
    var weights_by_case: [3][elite_count]f32 = undefined;
    const cases = [3]struct { scale: f32, mode: zn_mlp.MppiTemperature }{
        .{ .scale = 1, .mode = .relative_to_elites },
        .{ .scale = 100, .mode = .relative_to_elites },
        .{ .scale = 100, .mode = .absolute },
    };
    for (cases, &weights_by_case) |case, *case_weights| {
        var acts: [64]f32 = @splat(0);
        for (scores, 0..) |score, index| {
            acts[scores_at + index] = case.scale * score;
        }
        pipe.upload(.acts, &acts);
        pipe.params = .{
            .rows = 1,
            .plan_candidates = candidate_count,
            .mppi_elites = elite_count,
            .mppi_temperature = 2,
            .mppi_temperature_mode = @backingInt(case.mode),
            .x_off = scores_at,
            .y_off = elites_at,
            .z_off = weights_at,
        };
        pipe.run("mppi_elites", 1);
        const read: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
        @memcpy(case_weights, read[weights_at..][0..elite_count]);
    }
    for (weights_by_case[0], weights_by_case[1]) |unscaled, scaled| {
        try expectApproxEqAbs(unscaled, scaled, 1e-6);
    }
    try expectApproxEqAbs(@exp(@as(f32, -2)), weights_by_case[0][elite_count - 1] / weights_by_case[0][0], 1e-5);
    var absolute_differs: bool = false;
    for (weights_by_case[0], weights_by_case[2]) |relative_weight, absolute_weight| {
        absolute_differs = absolute_differs or @abs(relative_weight - absolute_weight) > 1e-3;
    }
    try expect(absolute_differs);
}

test "gpu learn: MPPI's warm start moves a plan forward by the steps since it was decided" {
    // `mppi_begin`'s worked rows: a plan of four steps with one action, [0.2, 0.5, -0.1, 0.7] - shifted by 1, by 2,
    // and started cold - and every spread set to the ceiling.
    const horizon: u32 = 4;
    const flags_at: u32 = 0;
    const means_at: u32 = 4;
    const spreads_at: u32 = 8;
    const plan = [horizon]f32{ 0.2, 0.5, -0.1, 0.7 };
    const Case = struct { shift: u32, warm: bool, expected: [horizon]f32 };
    const cases = [3]Case{
        .{ .shift = 1, .warm = true, .expected = .{ 0.5, -0.1, 0.7, 0 } },
        .{ .shift = 2, .warm = true, .expected = .{ -0.1, 0.7, 0, 0 } },
        .{ .shift = 1, .warm = false, .expected = .{ 0, 0, 0, 0 } },
    };
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = 16;
    for (cases) |case| {
        var acts: [16]f32 = @splat(0);
        acts[flags_at] = if (case.warm) 1 else 0;
        @memcpy(acts[means_at..][0..horizon], &plan);
        pipe.upload(.acts, &acts);
        pipe.params = .{
            .rows = 1,
            .out_dim = 1,
            .plan_horizon = horizon,
            .mppi_max_spread = 2,
            .mppi_warm_shift = case.shift,
            .x_off = flags_at,
            .t_off = means_at,
            .u_off = spreads_at,
        };
        pipe.run("mppi_begin", 1);
        const read: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
        try expectEqualSlices(f32, &case.expected, read[means_at..][0..horizon]);
        for (read[spreads_at..][0..horizon]) |spread| {
            try expectEqual(@as(f32, 2), spread);
        }
    }
}

/// Trains a flow by flow matching alone on `rows` rows that share `condition`, row r's action `planned_actions` row r
/// (each row of `action_width`): every update a fresh noise and flow time per row, the gradient, a clipped Adam step.
/// Returns the trained parameters, read back. The distillation rule of teacher 2, on its own.
fn trainFlowOnPlans(
    arena: Allocator,
    flow: zrl.FlowPolicy(f32),
    kit_flow: kit_mlp.KitFlow(zn_mlp),
    layout: *kit_mlp.KitLayout,
    condition: []const f32,
    planned_actions: []const f32,
    rows: u32,
    updates: u32,
) ![]const f32 {
    const KitFlow: type = kit_mlp.KitFlow(zn_mlp);
    const trainer: KitFlow.Trainer = try kit_flow.initTrainer(arena, layout, rows);
    const params_start: u32 = kit_flow.network.paramsStart();
    const params_count: u32 = kit_flow.network.paramsEnd() - params_start;
    const optimizer: kit_mlp.ClippedAdam = .reserve(layout, params_start, params_count);
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const params: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(params, 0);
    kit_flow.network.writeParams(flow.velocity, params);
    pipe.upload(.params, params);
    const zeros: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(zeros, 0);
    pipe.upload(.adam_m, zeros);
    pipe.upload(.adam_v, zeros);
    // The rows' conditions and actions, the same every update.
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    const width: u32 = kit_flow.wideRowWidth();
    const action_width: u32 = kit_flow.action_width;
    for (0..rows) |row| {
        @memcpy(host_acts[trainer.wide_rows_at + row * width ..][0..condition.len], condition);
    }
    @memcpy(host_acts[trainer.actions_at..][0 .. rows * action_width], planned_actions);
    pipe.upload(.acts, host_acts);
    var generator: Random.DefaultPrng = .init(57);
    const random: Random = generator.random();
    const noise: []f32 = try arena.alloc(f32, rows * action_width);
    const times: []f32 = try arena.alloc(f32, rows);
    for (1..updates + 1) |update| {
        for (noise) |*value| {
            value.* = random.floatNorm(f32);
        }
        for (times) |*value| {
            value.* = random.float(f32);
        }
        pipe.uploadAt(.acts, trainer.noise_at, noise);
        pipe.uploadAt(.acts, trainer.times_at, times);
        kit_flow.flowMatchingGradient(&pipe, trainer, 1, null, .overwrite);
        optimizer.step(zn_mlp, &pipe, .{ .learning_rate = 3e-3 }, @intCast(update));
    }
    const trained: []const f32 = pipe.readLatest(.params) orelse return error.NoReadback;
    return arena.dupe(f32, trained[0..layout.params_floats]);
}

test "gpu learn: a flow distilled from one plan acts it out from any noise" {
    // Teacher 2's rule alone: 64 rows of one situation, each with the same planned action (0.4, -0.3); 1200 updates
    // of flow matching from a flow at rest. Its flow carries every noise onto that one action: eight samples from eight
    // different noises all land within 0.05 of it.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const Flow: type = zrl.FlowPolicy(f32);
    const KitFlow: type = kit_mlp.KitFlow(zn_mlp);
    const hidden: []const usize = &.{ 32, 32 };
    const flow: Flow = try .init(arena, zn.Rng.init(41), 3, 2, hidden, .{});
    var layout: kit_mlp.KitLayout = .{};
    const kit_flow: KitFlow = try .init(arena, &layout, flow.velocity, 3, 2, .{});
    const condition = [3]f32{ 0.2, -0.5, 0.9 };
    const plan = [2]f32{ 0.4, -0.3 };
    const rows: u32 = 64;
    const planned_actions: []f32 = try arena.alloc(f32, rows * 2);
    for (0..rows) |row| {
        @memcpy(planned_actions[row * 2 ..][0..2], &plan);
    }
    const params: []const f32 =
        try trainFlowOnPlans(arena, flow, kit_flow, &layout, &condition, planned_actions, rows, 1200);
    const input_scratch: []f32 = try arena.alloc(f32, kit_flow.wideRowWidth());
    const layer_scratch: []f32 = try arena.alloc(f32, 2 * kit_flow.network.widestOutput());
    var velocity_scratch: [2]f32 = undefined;
    var action: [2]f32 = undefined;
    var generator: Random.DefaultPrng = .init(91);
    const random: Random = generator.random();
    for (0..8) |_| {
        const noise = [2]f32{ random.floatNorm(f32), random.floatNorm(f32) };
        kit_flow.sampleHost(params, &condition, &noise, input_scratch, layer_scratch, &velocity_scratch, &action);
        for (action, plan) |acted, planned| {
            try expectApproxEqAbs(planned, acted, 0.05);
        }
    }
}

test "gpu learn: a flow distilled from two plans keeps both ways, and not their average" {
    // Two plans for the same situation - a step one way, 0.6, and the other, -0.6 - half the rows each; 1500 updates
    // of flow matching. A regression would learn their average, 0: no step at all. The flow carries part of the noise
    // to each: of 200 samples, at least 80% land within 0.2 of one plan or the other, each plan gets at least a
    // quarter, and few land in between. EIGHT Euler steps: the flow's paths from one noise distribution to two modes
    // bend - the noise is split at a sharp boundary midway - and four straight steps cut across the bends, leaving the
    // noises near the boundary between the modes (76% near a plan, 10% between); eight follow them (94%, 1.5%).
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const Flow: type = zrl.FlowPolicy(f32);
    const KitFlow: type = kit_mlp.KitFlow(zn_mlp);
    const hidden: []const usize = &.{ 32, 32 };
    const flow: Flow = try .init(arena, zn.Rng.init(43), 2, 1, hidden, .{ .euler_steps = 8 });
    var layout: kit_mlp.KitLayout = .{};
    const kit_flow: KitFlow = try .init(arena, &layout, flow.velocity, 2, 1, .{ .euler_steps = 8 });
    const condition = [2]f32{ 0.3, -0.7 };
    const rows: u32 = 64;
    const planned_actions: []f32 = try arena.alloc(f32, rows);
    for (planned_actions, 0..) |*planned, row| {
        planned.* = if (row % 2 == 0) 0.6 else -0.6;
    }
    const params: []const f32 =
        try trainFlowOnPlans(arena, flow, kit_flow, &layout, &condition, planned_actions, rows, 1500);
    const input_scratch: []f32 = try arena.alloc(f32, kit_flow.wideRowWidth());
    const layer_scratch: []f32 = try arena.alloc(f32, 2 * kit_flow.network.widestOutput());
    var velocity_scratch: [1]f32 = undefined;
    var action: [1]f32 = undefined;
    var generator: Random.DefaultPrng = .init(93);
    const random: Random = generator.random();
    const sample_count: u32 = 200;
    var near_first: u32 = 0;
    var near_second: u32 = 0;
    var in_between: u32 = 0;
    for (0..sample_count) |_| {
        const noise = [1]f32{random.floatNorm(f32)};
        kit_flow.sampleHost(params, &condition, &noise, input_scratch, layer_scratch, &velocity_scratch, &action);
        near_first += @intFromBool(@abs(action[0] - 0.6) < 0.2);
        near_second += @intFromBool(@abs(action[0] + 0.6) < 0.2);
        in_between += @intFromBool(@abs(action[0]) < 0.2);
    }
    report.print("\n  two plans distilled: {d} near 0.6, {d} near -0.6, {d} between, of {d}\n", .{
        near_first,
        near_second,
        in_between,
        sample_count,
    });
    try expect(near_first + near_second >= sample_count * 8 / 10);
    try expect(near_first >= sample_count / 4 and near_second >= sample_count / 4);
    try expect(in_between <= sample_count / 10);
}

test "gpu learn: the kit's draw losses are zimrrl's - each example's flow matching loss, averaged over its draws" {
    // FPO's stand-in for a negative log-likelihood, on the kit and on zimrrl's graph: a moving flow, three examples,
    // four draws each, the same conditions, actions, noises and times on both sides. The kit's trainer holds each
    // example's condition and action in its four consecutive rows, as the learner lays them out; its losses must be
    // the graph's to f32 rounding.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const Flow: type = zrl.FlowPolicy(f32);
    const KitFlow: type = kit_mlp.KitFlow(zn_mlp);
    const condition_width: usize = 3;
    const action_width: usize = 2;
    const examples: usize = 3;
    const draws: usize = 4;
    const hidden: []const usize = &.{8};
    const flow: Flow = try .init(arena, zn.Rng.init(71), condition_width, action_width, hidden, .{
        .starts_at_zero_velocity = false,
    });
    var layout: kit_mlp.KitLayout = .{};
    const kit_flow: KitFlow = try .init(arena, &layout, flow.velocity, condition_width, action_width, .{});
    const trainer: KitFlow.Trainer = try kit_flow.initTrainer(arena, &layout, examples * draws);
    const losses_at: u32 = layout.reserveActs(examples);
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const params: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(params, 0);
    kit_flow.network.writeParams(flow.velocity, params);
    pipe.upload(.params, params);
    // The examples and their draws.
    var generator: Random.DefaultPrng = .init(72);
    const random: Random = generator.random();
    var conditions: [examples * condition_width]f32 = undefined;
    var actions: [examples * action_width]f32 = undefined;
    var draw_noise: [examples * draws * action_width]f32 = undefined;
    var draw_times: [examples * draws]f32 = undefined;
    for (&conditions) |*value| {
        value.* = random.floatNorm(f32);
    }
    for (&actions) |*value| {
        value.* = random.floatNorm(f32);
    }
    for (&draw_noise) |*value| {
        value.* = random.floatNorm(f32);
    }
    for (&draw_times) |*value| {
        value.* = random.float(f32);
    }
    // The kit's rows: each example's condition and action in its draws' rows.
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    const wide_width: usize = kit_flow.wideRowWidth();
    for (0..examples) |example| {
        for (0..draws) |draw| {
            const row: usize = example * draws + draw;
            const condition: []const f32 = conditions[example * condition_width ..][0..condition_width];
            @memcpy(host_acts[trainer.wide_rows_at + row * wide_width ..][0..condition_width], condition);
            const action: []const f32 = actions[example * action_width ..][0..action_width];
            @memcpy(host_acts[trainer.actions_at + row * action_width ..][0..action_width], action);
        }
    }
    @memcpy(host_acts[trainer.noise_at..][0..draw_noise.len], &draw_noise);
    @memcpy(host_acts[trainer.times_at..][0..draw_times.len], &draw_times);
    pipe.upload(.acts, host_acts);
    kit_flow.drawLosses(&pipe, trainer, draws, losses_at);
    const acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const kit_losses: []const f32 = acts[losses_at..][0..examples];
    // zimrrl's, on the graph.
    var graph: zn.Graph(f32) = .init(arena);
    const frozen: []const zn.Var = try flow.velocity.bind(&graph, .frozen, arena);
    const reference: zn.Var =
        try flow.drawLosses(arena, &graph, frozen, &conditions, &actions, &draw_noise, &draw_times);
    const reference_losses: []const f32 = graph.valueOf(reference).data;
    for (kit_losses, reference_losses) |kit_loss, reference_loss| {
        try expect(reference_loss > 0);
        try expectApproxEqAbs(reference_loss, kit_loss, 1e-5 * @max(1, reference_loss));
    }
}

test "gpu learn: the kit's FPO gradient is zimrrl's - PPO's clipped surrogate on a flow, a clipped example included" {
    // A moving flow, three examples of four draws. Example 0 at its old weights (ratio exactly 1, advantage +1);
    // example 1 likewise with a negative advantage; example 2 with its old loss raised by 0.5, so its ratio e^0.5 is
    // past the clip in the improving direction - it must contribute nothing, its draws' velocity gradient zero. The
    // kit's gradient on the flow's weights must be autodiff's of zimrrl's `fpoLoss` on the same draws, old losses and
    // advantages - the graph's gradients laid out in the kit's order by `writeParams` itself - to f32 rounding.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const Flow: type = zrl.FlowPolicy(f32);
    const KitFlow: type = kit_mlp.KitFlow(zn_mlp);
    const condition_width: usize = 3;
    const action_width: usize = 2;
    const examples: usize = 3;
    const draws: usize = 4;
    const hidden: []const usize = &.{8};
    const flow: Flow = try .init(arena, zn.Rng.init(81), condition_width, action_width, hidden, .{
        .starts_at_zero_velocity = false,
    });
    var layout: kit_mlp.KitLayout = .{};
    const kit_flow: KitFlow = try .init(arena, &layout, flow.velocity, condition_width, action_width, .{});
    const trainer: KitFlow.Trainer = try kit_flow.initTrainer(arena, &layout, examples * draws);
    const fpo_numbers: KitFlow.FpoNumbers = .{
        .old_losses_at = layout.reserveActs(examples),
        .new_losses_at = layout.reserveActs(examples),
        .advantages_at = layout.reserveActs(examples),
    };
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const params: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(params, 0);
    kit_flow.network.writeParams(flow.velocity, params);
    pipe.upload(.params, params);
    // The examples, their draws, their old losses and advantages.
    var generator: Random.DefaultPrng = .init(82);
    const random: Random = generator.random();
    var conditions: [examples * condition_width]f32 = undefined;
    var actions: [examples * action_width]f32 = undefined;
    var draw_noise: [examples * draws * action_width]f32 = undefined;
    var draw_times: [examples * draws]f32 = undefined;
    for (&conditions) |*value| {
        value.* = random.floatNorm(f32);
    }
    for (&actions) |*value| {
        value.* = random.floatNorm(f32);
    }
    for (&draw_noise) |*value| {
        value.* = random.floatNorm(f32);
    }
    for (&draw_times) |*value| {
        value.* = random.float(f32);
    }
    var old_graph: zn.Graph(f32) = .init(arena);
    const frozen: []const zn.Var = try flow.velocity.bind(&old_graph, .frozen, arena);
    const old_var: zn.Var =
        try flow.drawLosses(arena, &old_graph, frozen, &conditions, &actions, &draw_noise, &draw_times);
    var old_losses: [examples]f32 = old_graph.valueOf(old_var).data[0..examples].*;
    old_losses[2] += 0.5;
    const advantages = [examples]f32{ 1.0, -0.7, 0.8 };
    // The kit: the trainer's rows, as the learner lays them out, and its gradient.
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    const wide_width: usize = kit_flow.wideRowWidth();
    for (0..examples) |example| {
        for (0..draws) |draw| {
            const row: usize = example * draws + draw;
            const condition: []const f32 = conditions[example * condition_width ..][0..condition_width];
            @memcpy(host_acts[trainer.wide_rows_at + row * wide_width ..][0..condition_width], condition);
            const action: []const f32 = actions[example * action_width ..][0..action_width];
            @memcpy(host_acts[trainer.actions_at + row * action_width ..][0..action_width], action);
        }
    }
    @memcpy(host_acts[trainer.noise_at..][0..draw_noise.len], &draw_noise);
    @memcpy(host_acts[trainer.times_at..][0..draw_times.len], &draw_times);
    @memcpy(host_acts[fpo_numbers.old_losses_at..][0..examples], &old_losses);
    @memcpy(host_acts[fpo_numbers.advantages_at..][0..examples], &advantages);
    pipe.upload(.acts, host_acts);
    kit_flow.fpoGradient(&pipe, trainer, draws, fpo_numbers, 0.2, 1.0, .overwrite);
    const grads: []const f32 = pipe.readLatest(.grads) orelse return error.NoReadback;
    const network = kit_flow.network;
    const kit_gradient: []const f32 = try arena.dupe(f32, grads[network.paramsStart()..network.paramsEnd()]);
    // The clipped example's draws: no gradient at all.
    const dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    const clipped_rows_at: usize = trainer.velocity_gradient_at + 2 * draws * action_width;
    const clipped_rows: []const f32 = dacts[clipped_rows_at..][0 .. draws * action_width];
    for (clipped_rows) |value| {
        try expectEqual(@as(f32, 0), value);
    }
    // zimrrl's, on the graph, laid out in the kit's order.
    var graph: zn.Graph(f32) = .init(arena);
    const parameters: []const zn.Var = try flow.velocity.bind(&graph, .trained, arena);
    const loss: zn.Var = try zrl.fpoLoss(
        f32,
        flow,
        arena,
        &graph,
        parameters,
        &conditions,
        &actions,
        &draw_noise,
        &draw_times,
        &old_losses,
        &advantages,
        0.2,
    );
    try graph.backward(loss);
    const tensors: []const zn.Tensor(f32) = (try flow.velocity.params(arena)).tensors;
    for (tensors, parameters) |tensor, parameter| {
        const parameter_gradient: zn.Tensor(f32) = try graph.gradOf(parameter);
        @memcpy(tensor.data, parameter_gradient.data);
    }
    const expected_buffer: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(expected_buffer, 0);
    network.writeParams(flow.velocity, expected_buffer);
    const expected: []const f32 = expected_buffer[network.paramsStart()..network.paramsEnd()];
    var largest: f32 = 0;
    for (expected, kit_gradient) |expected_value, kit_value| {
        largest = @max(largest, @abs(expected_value));
        try expectApproxEqAbs(expected_value, kit_value, 1e-5 * @max(1, @abs(expected_value)));
    }
    try expect(largest > 0);
}

test "gpu learn: the statistics for the log - each kernel's numbers are the host's arithmetic on planted values" {
    // Planted activations and gradients, each statistic run into a block of the parameter buffer, and each number
    // against the same arithmetic on the host: the root mean square of gradients; the mean squared difference of two
    // regions; the mean and sample deviation; and FPO's ratios - their mean, and the share the clip holds, for three
    // examples whose ratios are below, inside and above the clip with advantages chosen so exactly one is held.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var layout: kit_mlp.KitLayout = .{};
    const count: u32 = 7;
    const first_at: u32 = layout.reserveActs(count);
    const second_at: u32 = layout.reserveActs(count);
    const gradients_at: u32 = layout.reserveDacts(count);
    const old_at: u32 = layout.reserveActs(3);
    const new_at: u32 = layout.reserveActs(3);
    const advantages_at: u32 = layout.reserveActs(3);
    const stats_at: u32 = layout.reserveParams(6);
    // The chunked statistics' chunks' sums (`kit_mlp.runStatistic`): one chunk each, at these sizes.
    const partials: kit_mlp.StatisticPartials = .{ .at = layout.reserveParams(zn_mlp.stat_most_sums), .floats = 3 };
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const first = [7]f32{ 0.5, -1.25, 2.0, 0.0, 3.5, -0.75, 1.0 };
    const second = [7]f32{ 0.25, -1.0, 1.5, 0.5, 3.0, -1.25, 0.0 };
    const gradients = [7]f32{ 1.0, -2.0, 0.5, 0.0, -0.25, 3.0, -1.5 };
    // Ratios exp(old - new): about 0.61 (below the clip), 1.0 (inside), 1.65 (above), the clip 0.2.
    const old_losses = [3]f32{ 0.5, 1.0, 1.5 };
    const new_losses = [3]f32{ 1.0, 1.0, 1.0 };
    // Below the clip with a positive advantage: the unclipped term is the smaller, not held. Inside: never held.
    // Above with a positive advantage: the clipped term is the smaller, held.
    const advantages = [3]f32{ 1.0, -0.5, 2.0 };
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    @memcpy(host_acts[first_at..][0..count], &first);
    @memcpy(host_acts[second_at..][0..count], &second);
    @memcpy(host_acts[old_at..][0..3], &old_losses);
    @memcpy(host_acts[new_at..][0..3], &new_losses);
    @memcpy(host_acts[advantages_at..][0..3], &advantages);
    pipe.upload(.acts, host_acts);
    const host_dacts: []f32 = try arena.alloc(f32, layout.dacts_floats);
    @memset(host_dacts, 0);
    @memcpy(host_dacts[gradients_at..][0..count], &gradients);
    pipe.upload(.dacts, host_dacts);
    const root_mean_square: zn_mlp.Params = .{ .rows = count, .x_off = gradients_at, .stat_off = stats_at };
    kit_mlp.runStatistic(zn_mlp, &pipe, "stat_root_mean_square", root_mean_square, partials);
    const difference: zn_mlp.Params = .{
        .rows = count,
        .x_off = first_at,
        .t_off = second_at,
        .stat_off = stats_at + 1,
    };
    kit_mlp.runStatistic(zn_mlp, &pipe, "stat_mean_square_difference", difference, partials);
    pipe.params = .{ .rows = count, .x_off = first_at, .stat_off = stats_at + 2 };
    pipe.run("stat_mean_and_deviation", 1);
    pipe.params = .{
        .rows = 3,
        .x_off = old_at,
        .u_off = new_at,
        .v_off = advantages_at,
        .clip = 0.2,
        .stat_off = stats_at + 4,
    };
    pipe.run("fpo_ratio_stats", 1);
    const params: []const f32 = pipe.readLatest(.params) orelse return error.NoReadback;
    const stats: []const f32 = params[stats_at..][0..6];
    // The host's arithmetic, in the kernels' order.
    var gradient_squares: f32 = 0;
    for (gradients) |value| {
        gradient_squares += value * value;
    }
    try expectApproxEqAbs(@sqrt(gradient_squares / 7.0), stats[0], 1e-6);
    var difference_squares: f32 = 0;
    for (first, second) |a, b| {
        difference_squares += (a - b) * (a - b);
    }
    try expectApproxEqAbs(difference_squares / 7.0, stats[1], 1e-6);
    var sum: f32 = 0;
    for (first) |value| {
        sum += value;
    }
    const mean: f32 = sum / 7.0;
    var squares: f32 = 0;
    for (first) |value| {
        squares += (value - mean) * (value - mean);
    }
    try expectApproxEqAbs(mean, stats[2], 1e-6);
    try expectApproxEqAbs(@sqrt(squares / 6.0), stats[3], 1e-6);
    const ratio_mean: f32 = (@exp(@as(f32, -0.5)) + 1.0 + @exp(@as(f32, 0.5))) / 3.0;
    try expectApproxEqAbs(ratio_mean, stats[4], 1e-6);
    try expectEqual(@as(f32, 1.0 / 3.0), stats[5]);
}

test "gpu learn: the world model's loss in its own units - its eight numbers against f64 sums on the host" {
    // Predictions and recorded states for 7 rows over 3 steps of a character of three bodies - 51 features, so every
    // kind of feature holds numbers (9 positions, 18 rotation axes, 9 velocities, 9 angular velocities, 3 heights, the
    // up's 3) - with loss weights not all 1 and the kinds' table as a learner writes it. 1,071 terms: two chunks, of
    // 1,024 and 47. Each of the eight numbers against the same weighted squares summed in f64.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const bodies: u32 = 4;
    const count: u32 = @intCast(rbt.localSize(bodies));
    const rows: u32 = 7;
    const steps: u32 = 3;
    const numbers: u32 = steps * rows * count;
    try expectEqual(@as(u32, 1071), numbers);
    var layout: kit_mlp.KitLayout = .{};
    const predictions_at: u32 = layout.reserveActs(numbers);
    const recorded_at: u32 = layout.reserveActs(numbers);
    const weights_at: u32 = layout.reserveActs(count);
    const kinds_at: u32 = layout.reserveActs(count);
    const stats_at: u32 = layout.reserveParams(zn_mlp.stat_most_sums);
    const room_for_two_chunks: u32 = 2 * zn_mlp.stat_most_sums;
    const partials: kit_mlp.StatisticPartials = .{
        .at = layout.reserveParams(room_for_two_chunks),
        .floats = room_for_two_chunks,
    };
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    for (0..numbers) |index| {
        const position: f32 = _f32(index);
        host_acts[predictions_at + index] = 0.8 * @sin(0.37 * position + 0.2);
        host_acts[recorded_at + index] = 0.6 * @cos(0.23 * position);
    }
    const weights: []f32 = host_acts[weights_at..][0..count];
    for (weights, 0..) |*weight, feature| {
        weight.* = 0.5 + 0.25 * _f32(feature % 7);
    }
    const kinds: []f32 = host_acts[kinds_at..][0..count];
    latent_kit.writeFeatureKinds(.of(bodies), kinds);
    pipe.upload(.acts, host_acts);
    const inputs: zn_mlp.Params = .{
        .rows = rows,
        .count = count,
        .lat_steps = steps,
        .x_off = predictions_at,
        .t_off = recorded_at,
        .u_off = weights_at,
        .z_off = kinds_at,
        .stat_off = stats_at,
    };
    try expectEqual(@as(u32, 2), zn_mlp.statisticChunks(numbers, zn_mlp.statisticChunkLength(numbers, 2)));
    kit_mlp.runStatistic(zn_mlp, &pipe, "stat_world_loss_in_units", inputs, partials);
    const params: []const f32 = pipe.readLatest(.params) orelse return error.NoReadback;
    const found: []const f32 = params[stats_at..][0..zn_mlp.stat_most_sums];
    // THE HOST's SUMS, in f64: the window's, the last step's, and a kind's each, with each kind's count of numbers.
    var window_sum: f64 = 0;
    var last_step_sum: f64 = 0;
    var kind_sums: [zn_mlp.world_loss_kinds]f64 = @splat(0);
    var kind_features: [zn_mlp.world_loss_kinds]u32 = @splat(0);
    const local_layout: rbt.LocalLayout = .of(bodies);
    for (0..count) |feature| {
        kind_features[latent_kit.worldLossKind(local_layout.kindOf(@intCast(feature)))] += 1;
    }
    for (0..steps) |step| {
        for (0..rows) |row| {
            for (0..count) |feature| {
                const at: usize = (step * rows + row) * count + feature;
                const difference: f64 = host_acts[predictions_at + at] - host_acts[recorded_at + at];
                const weighted_square: f64 = @as(f64, weights[feature]) * difference * difference;
                window_sum += weighted_square;
                if (step == steps - 1) {
                    last_step_sum += weighted_square;
                }
                const kind: u32 = latent_kit.worldLossKind(local_layout.kindOf(@intCast(feature)));
                kind_sums[kind] += weighted_square;
            }
        }
    }
    const expected_kind_features = [zn_mlp.world_loss_kinds]u32{ 9, 18, 9, 9, 3, 3 };
    try expectEqualSlices(u32, &expected_kind_features, &kind_features);
    var expected: [zn_mlp.stat_most_sums]f64 = undefined;
    expected[0] = window_sum / _f64(numbers);
    expected[1] = last_step_sum / _f64(rows * count);
    for (0..zn_mlp.world_loss_kinds) |kind| {
        expected[2 + kind] = kind_sums[kind] / _f64(steps * rows * kind_features[kind]);
    }
    // f32 sums of a thousand terms against f64: a few parts in a million. And none trivial.
    for (expected, found) |want, got| {
        try expect(want > 0);
        try expectApproxEqRel(want, @as(f64, got), 1e-5);
    }
}

test "gpu learn: the world model's gradient tally - three updates about the bound, then a restart" {
    // Three updates' gradient lengths and clip factors as the clipped optimiser leaves them (`clip_factor`): 0.5
    // inside the bound of 1 (factor 1), 1.5 past it (factor 1 / 1.5), 1.0 exactly on it (factor 1, not clipped). The
    // tally restarted at the first and folded at the other two: 3 updates, a third clipped, a mean of 1.0 and a most of
    // 1.5. Then a fourth that restarts: one update, its own length.
    var layout: kit_mlp.KitLayout = .{};
    const norm_at: u32 = layout.reserveActs(2);
    const tally_at: u32 = layout.reserveParams(4);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const Update = struct { length: f32, factor: f32, continues: u32 };
    const updates = [4]Update{
        .{ .length = 0.5, .factor = 1.0, .continues = 0 },
        .{ .length = 1.5, .factor = 1.0 / 1.5, .continues = 1 },
        .{ .length = 1.0, .factor = 1.0, .continues = 1 },
        .{ .length = 0.75, .factor = 1.0, .continues = 0 },
    };
    var tallies: [4][4]f32 = undefined;
    for (updates, &tallies) |update, *tally| {
        const length_and_factor = [2]f32{ update.length, update.factor };
        pipe.uploadAt(.acts, norm_at, &length_and_factor);
        pipe.params = .{ .x_off = norm_at, .stat_off = tally_at, .accumulate = update.continues };
        pipe.run("stat_gradient_tally", 1);
        const params: []const f32 = pipe.readLatest(.params) orelse return error.NoReadback;
        tally.* = params[tally_at..][0..4].*;
    }
    const after_three = [4]f32{ 3, 1.0 / 3.0, 1.0, 1.5 };
    for (after_three, tallies[2]) |want, got| {
        try expectApproxEqAbs(want, got, 1e-6);
    }
    const after_restart = [4]f32{ 1, 0, 0.75, 0.75 };
    try expectEqualSlices(f32, &after_restart, &tallies[3]);
}

test "gpu learn: the world model's loss tallied by its batches' source - running means, then a restart" {
    // Three one-step updates of one source, their losses in the clips' units and in their own as the log's block holds
    // them after each: (0.4, 2.0), (0.1, 1.0), (0.7, 3.0). The tally restarted at the first and folded at the other
    // two: 3 updates, means 0.4 and 2.0. Then a fourth that restarts: one update, its own two losses. The losses are
    // read from the parameters - the block the statistics are written to - not from the activations.
    var layout: kit_mlp.KitLayout = .{};
    const losses_at: u32 = layout.reserveParams(2);
    const tally_at: u32 = layout.reserveParams(3);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const Update = struct { clip_units: f32, own_units: f32, continues: u32 };
    const updates = [4]Update{
        .{ .clip_units = 0.4, .own_units = 2.0, .continues = 0 },
        .{ .clip_units = 0.1, .own_units = 1.0, .continues = 1 },
        .{ .clip_units = 0.7, .own_units = 3.0, .continues = 1 },
        .{ .clip_units = 0.25, .own_units = 0.5, .continues = 0 },
    };
    var tallies: [4][3]f32 = undefined;
    for (updates, &tallies) |update, *tally| {
        const losses = [2]f32{ update.clip_units, update.own_units };
        pipe.uploadAt(.params, losses_at, &losses);
        pipe.params = .{
            .x_off = losses_at,
            .y_off = losses_at + 1,
            .stat_off = tally_at,
            .accumulate = update.continues,
        };
        pipe.run("stat_loss_tally", 1);
        const params: []const f32 = pipe.readLatest(.params) orelse return error.NoReadback;
        tally.* = params[tally_at..][0..3].*;
    }
    const after_three = [3]f32{ 3, 0.4, 2.0 };
    for (after_three, tallies[2]) |want, got| {
        try expectApproxEqAbs(want, got, 1e-6);
    }
    const after_restart = [3]f32{ 1, 0.25, 0.5 };
    try expectEqualSlices(f32, &after_restart, &tallies[3]);
}

test "gpu learn: the gate's errors weighed - by the loss weights, and with weights all 1 the plain ones to the bit" {
    // The world model's gate's two errors (`stat_mean_square_difference`, `stat_no_change_error`) on 2 steps of 3 rows
    // of 4 features, plain and weighed (`stat_weights_on`): weighed by weights all 1 they are the plain numbers to the
    // bit, and by weights not all 1 the host's weighted means.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const rows: u32 = 3;
    const count: u32 = 4;
    const steps: u32 = 2;
    const width: u32 = 6;
    const numbers: u32 = steps * rows * count;
    var layout: kit_mlp.KitLayout = .{};
    const predictions_at: u32 = layout.reserveActs(numbers);
    const recorded_at: u32 = layout.reserveActs(numbers);
    const first_rows_at: u32 = layout.reserveActs(rows * width);
    const ones_at: u32 = layout.reserveActs(count);
    const weights_at: u32 = layout.reserveActs(count);
    const stats_at: u32 = layout.reserveParams(6);
    const partials: kit_mlp.StatisticPartials = .{ .at = layout.reserveParams(3), .floats = 3 };
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    for (0..numbers) |index| {
        host_acts[predictions_at + index] = 0.7 * @cos(0.6 * _f32(index) + 0.2);
        host_acts[recorded_at + index] = 0.5 * @sin(1.1 * _f32(index) + 0.9);
    }
    for (0..rows * width) |index| {
        host_acts[first_rows_at + index] = 0.6 * @sin(0.8 * _f32(index) + 0.4);
    }
    const weights = [4]f32{ 0.5, 2.0, 1.25, 4.0 };
    @memset(host_acts[ones_at..][0..count], 1);
    @memcpy(host_acts[weights_at..][0..count], &weights);
    pipe.upload(.acts, host_acts);
    // Plain, then weighed by ones, then by the weights: the world error and the no-change error each.
    const weightings = [3]struct { on: u32, at: u32 }{
        .{ .on = 0, .at = 0 },
        .{ .on = 1, .at = ones_at },
        .{ .on = 1, .at = weights_at },
    };
    for (weightings, 0..) |weighting, index| {
        const world_error: zn_mlp.Params = .{
            .rows = numbers,
            .count = count,
            .x_off = predictions_at,
            .t_off = recorded_at,
            .u_off = weighting.at,
            .stat_weights_on = weighting.on,
            .stat_off = stats_at + 2 * _u32(index),
        };
        kit_mlp.runStatistic(zn_mlp, &pipe, "stat_mean_square_difference", world_error, partials);
        const no_change_error: zn_mlp.Params = .{
            .rows = rows,
            .count = count,
            .lat_steps = steps,
            .x_off = first_rows_at + 1,
            .stride = width,
            .t_off = recorded_at,
            .u_off = weighting.at,
            .stat_weights_on = weighting.on,
            .stat_off = stats_at + 2 * _u32(index) + 1,
        };
        kit_mlp.runStatistic(zn_mlp, &pipe, "stat_no_change_error", no_change_error, partials);
    }
    const params: []const f32 = pipe.readLatest(.params) orelse return error.NoReadback;
    const found: []const f32 = params[stats_at..][0..6];
    // TO THE BIT, weighed by ones.
    try expectEqual(found[0], found[2]);
    try expectEqual(found[1], found[3]);
    // The host's weighted means, in the kernels' order.
    var world_sum: f32 = 0;
    var no_change_sum: f32 = 0;
    for (0..steps) |step| {
        for (0..rows) |row| {
            for (0..count) |feature| {
                const at: usize = (step * rows + row) * count + feature;
                const difference: f32 = host_acts[predictions_at + at] - host_acts[recorded_at + at];
                world_sum += weights[feature] * difference * difference;
                const first: f32 = host_acts[first_rows_at + row * width + 1 + feature];
                const no_change: f32 = host_acts[recorded_at + at] - first;
                no_change_sum += weights[feature] * no_change * no_change;
            }
        }
    }
    try expectApproxEqRel(world_sum / _f32(numbers), found[4], 1e-6);
    try expectApproxEqRel(no_change_sum / _f32(numbers), found[5], 1e-6);
    // The weights move both: the weighed numbers are not the plain ones.
    try expect(found[4] != found[0] and found[5] != found[1]);
}

test "gpu learn: the clipped Adam bounds each gradient after the global factor - the first moment holds the bound" {
    // Three weights with planted gradients - far past the element-wise bound, inside it, far past it the other way -
    // the global bound out of the way. After one step Adam's first moment is exactly (1 - beta1) times each gradient
    // as clamped: the bound reached the optimiser, the middle one untouched.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var layout: kit_mlp.KitLayout = .{};
    const params_start: u32 = layout.reserveParams(3);
    const adam: kit_mlp.ClippedAdam = .reserve(&layout, params_start, 3);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const zeros: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(zeros, 0);
    pipe.upload(.params, zeros);
    pipe.upload(.adam_m, zeros);
    pipe.upload(.adam_v, zeros);
    const gradients: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(gradients, 0);
    gradients[params_start] = 5.0;
    gradients[params_start + 1] = -0.05;
    gradients[params_start + 2] = -3.0;
    pipe.upload(.grads, gradients);
    const settings: kit_mlp.ClippedAdam.Settings = .{ .gradient_clip = 1.0e30, .element_clip = 0.1, .beta1 = 0.9 };
    adam.step(zn_mlp, &pipe, settings, 1);
    const first_moments: []const f32 = pipe.readLatest(.adam_m) orelse return error.NoReadback;
    const expected = [3]f32{ 0.1 * 0.1, 0.1 * -0.05, 0.1 * -0.1 };
    for (expected, first_moments[params_start..][0..3]) |want, got| {
        try expectApproxEqAbs(want, got, 1e-7);
    }
}

test "gpu learn: a statistic in chunks - each chunk in order, then the chunks', longer chunks when room is short" {
    // A mean squared difference over 5,000 planted pairs, the kit's way (`kit_mlp.runStatistic`): with room for every
    // chunk's sum, chunks of the least length - 1,024, the last 904 - and with room for two sums only, two chunks of
    // 2,500. Each against the same grouping on the host, in f32, to the bit; and both against one running total in
    // f64 to rounding: the grouping changes the rounding, not the statistic.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var layout: kit_mlp.KitLayout = .{};
    const count: u32 = 5000;
    const first_at: u32 = layout.reserveActs(count);
    const second_at: u32 = layout.reserveActs(count);
    const stat_at: u32 = layout.reserveParams(1);
    const most_room: u32 = 8;
    const partials_at: u32 = layout.reserveParams(most_room);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    for (0..count) |index| {
        const position: f32 = _f32(index);
        host_acts[first_at + index] = @sin(0.37 * position) + 0.001 * position;
        host_acts[second_at + index] = @cos(0.23 * position);
    }
    pipe.upload(.acts, host_acts);
    const inputs: zn_mlp.Params = .{ .rows = count, .x_off = first_at, .t_off = second_at, .stat_off = stat_at };
    // The terms, and the statistic as one running total in f64.
    const squares: []f32 = try arena.alloc(f32, count);
    var exact_sum: f64 = 0;
    for (squares, 0..) |*square, index| {
        const difference: f32 = host_acts[first_at + index] - host_acts[second_at + index];
        square.* = difference * difference;
        exact_sum += @as(f64, square.*);
    }
    const exact_mean: f64 = exact_sum / _f64(count);
    const rooms = [2]u32{ most_room, 2 };
    const chunk_lengths = [2]u32{ zn_mlp.stat_least_chunk, 2500 };
    for (rooms, chunk_lengths) |room, chunk_length| {
        try expectEqual(chunk_length, zn_mlp.statisticChunkLength(count, room));
        const partials: kit_mlp.StatisticPartials = .{ .at = partials_at, .floats = room };
        kit_mlp.runStatistic(zn_mlp, &pipe, "stat_mean_square_difference", inputs, partials);
        const params: []const f32 = pipe.readLatest(.params) orelse return error.NoReadback;
        // The host's grouping: each chunk from 0 in order, then the chunks' sums in order.
        var total: f32 = 0;
        var chunk_start: usize = 0;
        while (chunk_start < count) : (chunk_start += chunk_length) {
            const chunk_end: usize = @min(chunk_start + chunk_length, count);
            var chunk_sum: f32 = 0;
            for (squares[chunk_start..chunk_end]) |square| {
                chunk_sum += square;
            }
            total += chunk_sum;
        }
        try expectEqual(total / _f32(count), params[stat_at]);
        // f32 sums of a few thousand terms: the rounding a few parts in a million.
        const found: f64 = params[stat_at];
        try expectApproxEqRel(exact_mean, found, 1e-5);
    }
}

test "gpu learn: the critic's and the barrier's statistics - the host's arithmetic on planted values" {
    // The critic's: three heads' values on four rows and the rows' targets - the heads' mean, each row's standard
    // deviation across the heads averaged, and the root mean square error against the targets. The barrier's: two
    // steps of three rows, four features - the head's height in column 0, the up direction in columns 1 to 3, equal
    // to the goal's so the tilt adds nothing - each head at a chosen distance from its goal's; the mean of the
    // head hinges (`zm.smoothHinge`, the tracking cost's own) over the six rows.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var layout: kit_mlp.KitLayout = .{};
    const values_at: u32 = layout.reserveActs(12);
    const targets_at: u32 = layout.reserveActs(4);
    const states_at: u32 = layout.reserveActs(24);
    const goals_at: u32 = layout.reserveActs(24);
    const normaliser_at: u32 = layout.reserveActs(8);
    const stats_at: u32 = layout.reserveParams(4);
    // Both statistics' chunks' sums (`kit_mlp.runStatistic`): one chunk each, at these sizes.
    const partials: kit_mlp.StatisticPartials = .{ .at = layout.reserveParams(zn_mlp.stat_most_sums), .floats = 3 };
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const values = [12]f32{ 1.0, 2.0, 0.5, -1.0, 1.5, 2.5, 0.0, -0.5, 1.25, 3.0, 1.0, -2.0 };
    const targets = [4]f32{ 1.0, 2.0, 1.0, -1.0 };
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    @memcpy(host_acts[values_at..][0..12], &values);
    @memcpy(host_acts[targets_at..][0..4], &targets);
    // The barrier's rows: up (0, 0, 1) for state and goal alike; the heads 0.05, 0.3 and 0.6 m above the goal's.
    const head_offsets = [6]f32{ 0.05, 0.3, 0.6, -0.1, -0.35, 0.0 };
    for (head_offsets, 0..) |offset, row| {
        const state_row: *[4]f32 = host_acts[states_at + row * 4 ..][0..4];
        const goal_row: *[4]f32 = host_acts[goals_at + row * 4 ..][0..4];
        state_row.* = .{ 1.0 + offset, 0, 0, 1 };
        goal_row.* = .{ 1.0, 0, 0, 1 };
    }
    // The normaliser: means 0, spreads 1 - the features are the raw numbers.
    @memset(host_acts[normaliser_at..][0..4], 0);
    @memset(host_acts[normaliser_at + 4 ..][0..4], 1);
    pipe.upload(.acts, host_acts);
    const critic_inputs: zn_mlp.Params = .{
        .rows = 4,
        .count = 3,
        .x_off = values_at,
        .t_off = targets_at,
        .stat_off = stats_at,
    };
    kit_mlp.runStatistic(zn_mlp, &pipe, "critic_value_stats", critic_inputs, partials);
    const barrier: latent_kit.FailureBarrier = .{};
    const barrier_inputs: zn_mlp.Params = .{
        .rows = 3,
        .out_dim = 4,
        .count = 2,
        .y_off = states_at,
        .t_off = goals_at,
        .u_off = normaliser_at,
        .stat_off = stats_at + 3,
        .barrier_head_column = 0,
        .barrier_up_column = 1,
        .barrier_head_margin = barrier.head_margin,
        .barrier_head_width = barrier.head_width,
        .barrier_tilt_margin = barrier.tilt_margin,
        .barrier_tilt_width = barrier.tilt_width,
    };
    kit_mlp.runStatistic(zn_mlp, &pipe, "stat_barrier", barrier_inputs, partials);
    const params: []const f32 = pipe.readLatest(.params) orelse return error.NoReadback;
    const stats: []const f32 = params[stats_at..][0..4];
    // The critic's, by hand: per row the heads are values[head * 4 + row].
    var value_sum: f32 = 0;
    var spread_sum: f32 = 0;
    var error_squares: f32 = 0;
    for (0..4) |row| {
        var row_sum: f32 = 0;
        for (0..3) |head| {
            row_sum += values[head * 4 + row];
        }
        const row_mean: f32 = row_sum / 3.0;
        var row_squares: f32 = 0;
        for (0..3) |head| {
            const value: f32 = values[head * 4 + row];
            row_squares += (value - row_mean) * (value - row_mean);
            error_squares += (value - targets[row]) * (value - targets[row]);
        }
        value_sum += row_sum;
        spread_sum += @sqrt(row_squares / 3.0);
    }
    try expectApproxEqAbs(value_sum / 12.0, stats[0], 1e-6);
    try expectApproxEqAbs(spread_sum / 4.0, stats[1], 1e-6);
    try expectApproxEqAbs(@sqrt(error_squares / 12.0), stats[2], 1e-6);
    // The barrier's: each row's hinges by the cost's own function (`barrierHinges`) on its measures - the head's
    // height error formed as the kernel forms it (the state's height less the goal's, in floats), the up directions
    // equal, so the tilt adds only its smooth hinge's small value at zero error.
    var hinge_sum: f32 = 0;
    for (head_offsets) |offset| {
        const head_height: f32 = 1.0 + offset;
        const measures: zn_mlp.BarrierMeasures = .{
            .height_error = head_height - 1.0,
            .up_dot = 1,
            .up_square = 1,
            .reference_up_square = 1,
        };
        const head_margin: f32 = barrier.head_margin;
        const tilt_margin: f32 = barrier.tilt_margin;
        hinge_sum += zn_mlp.barrierHinges(measures, head_margin, barrier.head_width, tilt_margin, barrier.tilt_width);
    }
    try expect(hinge_sum > 0);
    try expectApproxEqAbs(hinge_sum / 6.0, stats[3], 1e-6);
}

test "gpu learn: the time-to-return cost - SuperTrack's near the reference, the cap far from it" {
    // Two rows of four features, no barrier: one a quarter of a unit from its goal in every feature (a mean square of
    // 1/16), one 30 units (900). With no cap the costs are the mean squares; with a cap of 25 the near one is unchanged
    // to a part in ten thousand and the far one is the cap - `cap x tanh(cost / cap)` on both, as `boundedCost` says.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var layout: kit_mlp.KitLayout = .{};
    const states_at: u32 = layout.reserveActs(8);
    const goals_at: u32 = layout.reserveActs(8);
    const costs_at: u32 = layout.reserveActs(2);
    const capped_at: u32 = layout.reserveActs(2);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    @memset(host_acts[states_at..][0..4], 0.25);
    @memset(host_acts[states_at + 4 ..][0..4], 30);
    pipe.upload(.acts, host_acts);
    const uncapped: latent_kit.TrackingCost = .{
        .features = 4,
        .barrier = .{},
        .barrier_head_column = 0,
        .barrier_up_column = 1,
        .norm_at = 0,
    };
    latent_kit.runTrackingCost(zn_mlp, &pipe, uncapped, 2, states_at, goals_at, costs_at);
    var capped: latent_kit.TrackingCost = uncapped;
    capped.cap = 25;
    latent_kit.runTrackingCost(zn_mlp, &pipe, capped, 2, states_at, goals_at, capped_at);
    const acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    try expectApproxEqAbs(@as(f32, 1.0 / 16.0), acts[costs_at], 1e-6);
    try expectApproxEqAbs(@as(f32, 900), acts[costs_at + 1], 1e-3);
    try expectApproxEqAbs(zn_mlp.boundedCost(1.0 / 16.0, 25), acts[capped_at], 1e-6);
    try expectApproxEqAbs(@as(f32, 1.0 / 16.0), acts[capped_at], 1e-4 * (1.0 / 16.0) + 1e-7);
    try expectApproxEqAbs(@as(f32, 25), acts[capped_at + 1], 1e-4);
}

test "gpu learn: teacher shares - every teacher's gradient at its share, whatever its natural size" {
    // Five parameters and four teachers whose gradients are wildly different in size - lengths 1e-6, 3 and 400, and a
    // fourth that taught nothing (zeros) - given shares 1, 0.5, 0.25 and 1. Each teacher's gradient written over the
    // range, then absorbed; the sum must be  sum share_i x g_i / |g_i|  exactly as the host computes it, the silent
    // teacher adding nothing, and each teacher's natural length left where a statistic reads it.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var layout: kit_mlp.KitLayout = .{};
    const params_start: u32 = layout.reserveParams(5);
    const shares: kit_mlp.TeacherShares = .reserve(&layout, params_start, 5);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const directions = [4][5]f32{
        .{ 1, -2, 0, 2, 4 },
        .{ 3, 0, -4, 0, 0 },
        .{ -1, 1, 1, -1, 1 },
        .{ 0, 0, 0, 0, 0 },
    };
    const scales = [4]f32{ 1e-6 / 5.0, 3.0 / 5.0, 400.0 / 2.0, 1 };
    const share_values = [4]f32{ 1, 0.5, 0.25, 1 };
    var expected: [5]f64 = @splat(0);
    const grads_host: []f32 = try arena.alloc(f32, layout.params_floats);
    for (directions, scales, share_values, 0..) |direction, scale, share, teacher| {
        @memset(grads_host, 0);
        var squares: f64 = 0;
        for (direction, 0..) |value, index| {
            const gradient: f32 = value * scale;
            grads_host[params_start + index] = gradient;
            squares += @as(f64, gradient) * gradient;
        }
        pipe.upload(.grads, grads_host);
        shares.absorb(zn_mlp, &pipe, share, teacher == 0);
        const acts_now: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
        const gradient_length: f64 = @sqrt(squares);
        const measured_length: f32 = acts_now[shares.factor_offset];
        try expectApproxEqRel(_f32(gradient_length + 1e-30), measured_length + 1e-30, 1e-5);
        if (gradient_length > 0) {
            for (direction, 0..) |value, index| {
                expected[index] += share * (value * scale) / gradient_length;
            }
        }
    }
    shares.finish(zn_mlp, &pipe);
    const grads: []const f32 = pipe.readLatest(.grads) orelse return error.NoReadback;
    for (expected, 0..) |value, index| {
        try expectApproxEqAbs(_f32(value), grads[params_start + index], 1e-5);
    }
}

test "gpu learn: the skip head's inputs and targets gathered from the world model's rollout" {
    // 3 rows, a window of 8 steps in jumps of 4 (2 jumps), blocks of a 2-column lead, 3 state features and a reference
    // and an action per step, and the world model's second hidden layer 5 wide at every step; every planted value
    // distinct. Each jump's row must be the hidden layer at its first step, then the next 3 steps' reference and action
    // from their blocks; its target the recorded state after its last step less the state its block holds at its
    // start - block 0's for the first jump, block 4's (where a rollout writes its prediction) for the second. Exactly,
    // against the host's own assembly.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const rows: u32 = 3;
    const window: u32 = 8;
    const span: u32 = 4;
    const jumps: u32 = window / span;
    const lead: u32 = 2;
    const features: u32 = 3;
    const step_columns: u32 = 2;
    const hidden: u32 = 5;
    const stride: u32 = lead + features + step_columns;
    const input_width: u32 = hidden + (span - 1) * step_columns;
    const blocks_floats: u32 = (window + 1) * rows * stride;
    const hidden_at: u32 = blocks_floats;
    const hidden_floats: u32 = window * rows * hidden;
    const targets_at: u32 = hidden_at + hidden_floats;
    const targets_floats: u32 = window * rows * features;
    const inputs_at: u32 = targets_at + targets_floats;
    const inputs_floats: u32 = jumps * rows * input_width;
    const changes_at: u32 = inputs_at + inputs_floats;
    const changes_floats: u32 = jumps * rows * features;
    const total_floats: u32 = changes_at + changes_floats;
    const acts: []f32 = try arena.alloc(f32, total_floats);
    for (acts, 0..) |*value, index| {
        value.* = 1.0 + 0.001 * _f32(index);
    }
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = total_floats;
    pipe.upload(.acts, acts);
    pipe.params = .{
        .count = jumps,
        .rows = rows,
        .col = span,
        .in_dim = hidden,
        .out_dim = input_width,
        .stride = stride,
        .x_off = lead + features,
        .t_off = hidden_at,
        .y_off = inputs_at,
    };
    pipe.run("lat_skip_gather", inputs_floats);
    pipe.params = .{
        .count = jumps,
        .rows = rows,
        .col = span,
        .in_dim = features,
        .stride = stride,
        .x_off = lead,
        .t_off = targets_at,
        .y_off = changes_at,
    };
    pipe.run("lat_skip_targets", changes_floats);
    const gathered: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    for (0..jumps) |jump_index| {
        const jump: u32 = @intCast(jump_index);
        const start_step: u32 = jump * span;
        for (0..rows) |row_index| {
            const row: u32 = @intCast(row_index);
            const row_at: u32 = inputs_at + (jump * rows + row) * input_width;
            for (0..hidden) |unit_index| {
                const unit: u32 = @intCast(unit_index);
                const planted_at: u32 = hidden_at + (start_step * rows + row) * hidden + unit;
                try expectEqual(acts[planted_at], gathered[row_at + unit]);
            }
            for (1..span) |step_index| {
                const step_in_jump: u32 = @intCast(step_index);
                const block: u32 = start_step + step_in_jump;
                for (0..step_columns) |column_index| {
                    const within_step: u32 = @intCast(column_index);
                    const block_at: u32 = block * rows * stride + row * stride + lead + features + within_step;
                    const input_column: u32 = hidden + (step_in_jump - 1) * step_columns + within_step;
                    try expectEqual(acts[block_at], gathered[row_at + input_column]);
                }
            }
            for (0..features) |feature_index| {
                const feature: u32 = @intCast(feature_index);
                const start_at: u32 = start_step * rows * stride + row * stride + lead + feature;
                const end_at: u32 = targets_at + ((start_step + span - 1) * rows + row) * features + feature;
                const change_at: u32 = changes_at + (jump * rows + row) * features + feature;
                try expectEqual(acts[end_at] - acts[start_at], gathered[change_at]);
            }
        }
    }
}

test "gpu learn: the change in units of the typical change, and a gradient block's columns scaled" {
    // lat_advance with the statistics on: next = state + mean + spread x output, for 2 rows of 3 features; then
    // lat_scale_columns, once into another block and once in place - every value times its column's factor.
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = 64;
    const acts = [_]f32{
        // state, 2 rows of 3 (stride 3)              at 0
        1,   2,   3,   4,    5,   6,
        // the network's output, 2 x 3                at 6
        0.5, -1,  2,   0.25, 0,   -0.5,
        // the statistics: means, then spreads        at 12
        0.1, 0.2, 0.3, 2,    0.5, 4,
        // the factors for the scaling                at 18
        3,   -1,  0.5,
    };
    pipe.upload(.acts, &acts);
    pipe.params = .{
        .rows = 2,
        .count = 3,
        .stride = 3,
        .x_off = 0,
        .t_off = 6,
        .y_off = 32,
        .z_off = 40,
        .lat_increments_on = 1,
        .lat_increments_at = 12,
    };
    pipe.run("lat_advance", 6);
    const advanced: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    for (0..2) |row| {
        for (0..3) |feature| {
            const state: f32 = acts[row * 3 + feature];
            const output: f32 = acts[6 + row * 3 + feature];
            const expected: f32 = state + acts[12 + feature] + acts[15 + feature] * output;
            try expectEqual(expected, advanced[32 + row * 3 + feature]);
            try expectEqual(expected, advanced[40 + row * 3 + feature]);
        }
    }
    const gradients = [_]f32{ 1, 2, 3, 4, 5, 6 };
    pipe.upload(.dacts, &gradients);
    pipe.params = .{ .rows = 2, .count = 3, .x_off = 0, .y_off = 8, .u_off = 18 };
    pipe.run("lat_scale_columns", 6);
    pipe.params = .{ .rows = 2, .count = 3, .x_off = 0, .y_off = 0, .u_off = 18 };
    pipe.run("lat_scale_columns", 6);
    const scaled: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    for (gradients, 0..) |gradient, index| {
        const expected: f32 = gradient * acts[18 + index % 3];
        try expectEqual(expected, scaled[8 + index]);
        try expectEqual(expected, scaled[index]);
    }
}

test "gpu learn: a dense layer's input affine - the layer as if fed (input - shift) x scale, forward and back" {
    // Three rows of four inputs, strided 5 apart, into two outputs - and the same rows normalised on the host, packed:
    // each dense kernel, tiled and not, with the affine on the raw rows against without it on the normalised ones.
    // The forward and the weights' gradient agree to the bit; the inputs' gradient with the affine is the plain one
    // times each column's scale, to the bit.
    const rows: u32 = 3;
    const inputs: u32 = 4;
    const outputs: u32 = 2;
    const stride: u32 = 5;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = 64;
    const raw = [_]f32{
        0.3,  -1.2, 0.05,  2.0,  9, // the fifth column of each row is another reader's
        -0.7, 0.4,  -0.02, 1.5,  9,
        1.1,  0.9,  0.08,  -0.5, 9,
    };
    // Weights 4 x 2, then the bias; then the affine at 16: four shifts, four scales.
    const weights_and_affine = [_]f32{
        0.5, -0.25, 0.75, 0.1, -0.3, 0.2, 1.5, -1.0, 0.05, -0.05, 0, 0, 0, 0, 0, 0,
        0.1, 0.0,   0.02, 1.0, 2.0,  1.0, 25,  0.5,
    };
    const affine_at: u32 = 16;
    var normalised: [rows * inputs]f32 = undefined;
    for (0..rows) |row| {
        for (0..inputs) |column| {
            const shift: f32 = weights_and_affine[affine_at + column];
            const scale: f32 = weights_and_affine[affine_at + inputs + column];
            normalised[row * inputs + column] = (raw[row * stride + column] - shift) * scale;
        }
    }
    const raw_at: u32 = 0;
    const normalised_at: u32 = 16;
    const with_affine_at: u32 = 32;
    const without_affine_at: u32 = 40;
    pipe.uploadAt(.acts, raw_at, &raw);
    pipe.uploadAt(.acts, normalised_at, &normalised);
    pipe.upload(.params, &weights_and_affine);
    const gradient_at_outputs = [_]f32{ 0.5, -1, 0.25, 2, -0.75, 1.5 };
    pipe.upload(.dacts, &gradient_at_outputs);
    const forms = [_][3][:0]const u8{
        .{ "dense_fwd", "dense_bwd_w", "dense_bwd_x" },
        .{ "dense_fwd_tiled", "dense_bwd_w_tiled", "dense_bwd_x_tiled" },
    };
    inline for (forms) |form| {
        const tiled: bool = comptime form[0].len > "dense_fwd".len;
        const forward_count: u32 = if (tiled) zn_mlp.denseTiledInvocations(rows, outputs) else rows * outputs;
        const weight_values: u32 = inputs * outputs + outputs;
        const weights_count: u32 = if (tiled) zn_mlp.denseTiledInvocations(inputs + 1, outputs) else weight_values;
        const inputs_count: u32 = if (tiled) zn_mlp.denseTiledInvocations(rows, inputs) else rows * inputs;
        // Forward: the raw rows through the affine, the normalised ones as they are.
        pipe.params = .{ .rows = rows, .in_dim = inputs, .out_dim = outputs, .x_off = raw_at, .stride = stride };
        pipe.params.y_off = with_affine_at;
        pipe.params.in_affine_off = affine_at;
        pipe.run(form[0], forward_count);
        pipe.params = .{ .rows = rows, .in_dim = inputs, .out_dim = outputs, .x_off = normalised_at };
        pipe.params.y_off = without_affine_at;
        pipe.run(form[0], forward_count);
        const outputs_read: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
        for (0..rows * outputs) |value| {
            try expectEqual(outputs_read[without_affine_at + value], outputs_read[with_affine_at + value]);
        }
        // The weights' gradient: into the gradients at 0 with the affine, then at 0 again without, compared.
        pipe.params = .{ .rows = rows, .in_dim = inputs, .out_dim = outputs, .x_off = raw_at, .stride = stride };
        pipe.params.in_affine_off = affine_at;
        pipe.run(form[1], weights_count);
        const with_affine_gradients: []const f32 = pipe.readLatest(.grads) orelse return error.NoReadback;
        var weights_gradient: [inputs * outputs + outputs]f32 = undefined;
        @memcpy(&weights_gradient, with_affine_gradients[0..weights_gradient.len]);
        pipe.params = .{ .rows = rows, .in_dim = inputs, .out_dim = outputs, .x_off = normalised_at };
        pipe.run(form[1], weights_count);
        const plain_gradients: []const f32 = pipe.readLatest(.grads) orelse return error.NoReadback;
        try expectEqualSlices(f32, plain_gradients[0..weights_gradient.len], &weights_gradient);
        // The inputs' gradient: the plain one at 8, the affine's at 24 - its scale's multiple.
        pipe.params = .{ .rows = rows, .in_dim = inputs, .out_dim = outputs, .dx_off = 8 };
        pipe.run(form[2], inputs_count);
        pipe.params = .{ .rows = rows, .in_dim = inputs, .out_dim = outputs, .dx_off = 24 };
        pipe.params.in_affine_off = affine_at;
        pipe.run(form[2], inputs_count);
        const input_gradients: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
        for (0..rows) |row| {
            for (0..inputs) |column| {
                const scale: f32 = weights_and_affine[affine_at + inputs + column];
                const plain: f32 = input_gradients[8 + row * inputs + column];
                try expectEqual(plain * scale, input_gradients[24 + row * inputs + column]);
            }
        }
    }
}

test "gpu learn: the blocked products over several blocks - the untiled kernels' sums to the bit, and Muon's" {
    // A layer of 70 rows, 75 inputs and 130 outputs - two blocks of rows, two of inputs, three of outputs, every block
    // at an edge partial - its inputs strided 77 apart: each blocked kernel against the untiled one on the CPU twin,
    // every number of the output, to the bit (the same sums in the same order); then Muon's blocked product of the same
    // sizes, B straight and transposed, against the sums computed here.
    const rows: u32 = 70;
    const inputs: u32 = 75;
    const outputs: u32 = 130;
    const stride: u32 = 77;
    const gpa: Allocator = testing_allocator;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    const input_at: u32 = 0;
    const blocked_at: u32 = input_at + rows * stride;
    const untiled_at: u32 = blocked_at + rows * outputs;
    const acts_end: u32 = untiled_at + rows * outputs;
    pipe.element_count = acts_end;
    const acts: []f32 = try gpa.alloc(f32, acts_end);
    defer gpa.free(acts);
    for (acts, 0..) |*value, index| {
        value.* = 1.1 * @sin(0.29 * _f32(index) + 0.3);
    }
    pipe.upload(.acts, acts);
    const weight_count: u32 = inputs * outputs + outputs;
    const weights: []f32 = try gpa.alloc(f32, weight_count);
    defer gpa.free(weights);
    for (weights, 0..) |*value, index| {
        value.* = 0.2 * @cos(0.61 * _f32(index) + 0.1);
    }
    pipe.upload(.params, weights);
    const gradient_count: u32 = rows * outputs + 2 * rows * inputs;
    const output_gradients: []f32 = try gpa.alloc(f32, gradient_count);
    defer gpa.free(output_gradients);
    for (output_gradients, 0..) |*value, index| {
        value.* = 0.7 * @sin(0.43 * _f32(index) + 0.8);
    }
    pipe.upload(.dacts, output_gradients);
    // THE FORWARD, through tanh.
    const tanh: u32 = @backingInt(zn_mlp.Act.tanh);
    pipe.params = .{ .rows = rows, .in_dim = inputs, .out_dim = outputs, .act = tanh, .x_off = input_at };
    pipe.params.stride = stride;
    pipe.params.y_off = blocked_at;
    pipe.run("dense_fwd_tiled", zn_mlp.denseTiledInvocations(rows, outputs));
    pipe.params.y_off = untiled_at;
    pipe.run("dense_fwd", rows * outputs);
    const forward_read: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    try expectEqualSlices(f32, forward_read[untiled_at..acts_end], forward_read[blocked_at..untiled_at]);
    // THE INPUTS' GRADIENT, from the gradient at the outputs (dacts 0) to dacts after it, blocked then untiled.
    const blocked_dx_at: u32 = rows * outputs;
    const untiled_dx_at: u32 = blocked_dx_at + rows * inputs;
    pipe.params = .{ .rows = rows, .in_dim = inputs, .out_dim = outputs, .dx_off = blocked_dx_at };
    pipe.run("dense_bwd_x_tiled", zn_mlp.denseTiledInvocations(rows, inputs));
    pipe.params.dx_off = untiled_dx_at;
    pipe.run("dense_bwd_x", rows * inputs);
    const inputs_read: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    const blocked_dx: []const f32 = inputs_read[blocked_dx_at..untiled_dx_at];
    try expectEqualSlices(f32, inputs_read[untiled_dx_at..][0 .. rows * inputs], blocked_dx);
    // THE WEIGHTS' GRADIENT, the bias's row with it: blocked, kept, then untiled over it.
    pipe.params = .{ .rows = rows, .in_dim = inputs, .out_dim = outputs, .x_off = input_at, .stride = stride };
    pipe.run("dense_bwd_w_tiled", zn_mlp.denseTiledInvocations(inputs + 1, outputs));
    const blocked_gradients_read: []const f32 = pipe.readLatest(.grads) orelse return error.NoReadback;
    const blocked_gradients: []f32 = try gpa.dupe(f32, blocked_gradients_read[0..weight_count]);
    defer gpa.free(blocked_gradients);
    pipe.run("dense_bwd_w", weight_count);
    const untiled_gradients: []const f32 = pipe.readLatest(.grads) orelse return error.NoReadback;
    try expectEqualSlices(f32, untiled_gradients[0..weight_count], blocked_gradients);
    // MUON's PRODUCT: A the layer's inputs read packed (rows x inputs), B the weights (inputs x outputs, or their
    // transpose read from outputs x inputs), D the forward's output; alpha 1.5, beta -0.5 - against the sums here.
    const alpha: f32 = 1.5;
    const beta: f32 = -0.5;
    for ([_]u32{ 0, 1 }) |transposed| {
        const muon_out_at: u32 = untiled_at;
        pipe.upload(.acts, acts);
        pipe.uploadAt(.acts, acts_end, weights[0 .. inputs * outputs]);
        pipe.params = .{
            .rows = rows,
            .in_dim = inputs,
            .out_dim = outputs,
            .x_off = input_at,
            .v_off = acts_end,
            .u_off = blocked_at,
            .y_off = muon_out_at,
            .muon_alpha = alpha,
            .muon_beta = beta,
            .muon_b_transposed = transposed,
        };
        pipe.element_count = acts_end + inputs * outputs;
        pipe.run("muon_matmul_tiled", zn_mlp.denseTiledInvocations(rows, outputs));
        const muon_read: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
        for (0..rows) |row| {
            for (0..outputs) |column| {
                var sum: f32 = 0;
                for (0..inputs) |inner| {
                    const left: f32 = acts[input_at + row * inputs + inner];
                    const right_at: usize = if (transposed == 1) column * inputs + inner else inner * outputs + column;
                    sum += left * weights[right_at];
                }
                const product_part: f32 = alpha * sum;
                const expected: f32 = product_part + beta * acts[blocked_at + row * outputs + column];
                try expectEqual(expected, muon_read[muon_out_at + row * outputs + column]);
            }
        }
    }
}

/// How far an f32 sum of `term_count` products may lie from their exact sum, its magnitudes' sum `absolute_sum`: each
/// of the additions rounds by at most half a unit of its partial sum, which is at most the magnitudes' sum - and one
/// rounding more for the start added after them, one for the finish's multiply.
fn f32SumTolerance(term_count: u32, absolute_sum: f64) f64 {
    const unit_roundoff: f64 = 1.0 / 16_777_216.0;
    const roundings: f64 = _f64(term_count + 2);
    return roundings * unit_roundoff * absolute_sum;
}

test "gpu learn: the tensor-core products on the CPU twin - bfloat16 operands' exact products, summed in f32" {
    // The blocked products' layer - 70 rows, 75 inputs and 130 outputs, every block at an edge partial, its inputs
    // strided 77 apart and read through an input affine - through the tensor-core kernels on the CPU twin: the forward
    // through tanh, the weights' gradient (the bias's row with it) written and then added to, the inputs' gradient.
    // Each value against its sum computed here in f64 from the operands rounded to bfloat16 (`zm.roundToBfloat16`) -
    // the products a tensor core makes - within the rounding of an f32 sum of that many terms (`f32SumTolerance`).
    const rows: u32 = 70;
    const inputs: u32 = 75;
    const outputs: u32 = 130;
    const stride: u32 = 77;
    const gpa: Allocator = testing_allocator;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    // acts: the inputs, then the outputs; params: W, b, the affine's shifts and scales; dacts: the gradient at the
    // outputs, then at the inputs.
    const input_at: u32 = 0;
    const output_at: u32 = input_at + rows * stride;
    const acts_end: u32 = output_at + rows * outputs;
    const weights_at: u32 = 0;
    const bias_at: u32 = weights_at + inputs * outputs;
    const affine_at: u32 = bias_at + outputs;
    const params_end: u32 = affine_at + 2 * inputs;
    const output_gradient_at: u32 = 0;
    const input_gradient_at: u32 = output_gradient_at + rows * outputs;
    const dacts_end: u32 = input_gradient_at + rows * inputs;
    pipe.element_count = acts_end;
    const acts: []f32 = try gpa.alloc(f32, acts_end);
    defer gpa.free(acts);
    for (acts, 0..) |*value, index| {
        value.* = 1.1 * @sin(0.29 * _f32(index) + 0.3);
    }
    const parameters: []f32 = try gpa.alloc(f32, params_end);
    defer gpa.free(parameters);
    for (parameters[weights_at..affine_at], 0..) |*value, index| {
        value.* = 0.2 * @cos(0.61 * _f32(index) + 0.1);
    }
    for (0..inputs) |column| {
        parameters[affine_at + column] = 0.1 * @sin(_f32(column));
        parameters[affine_at + inputs + column] = 0.5 + 1.5 * (0.5 + 0.5 * @cos(1.3 * _f32(column)));
    }
    const gradients: []f32 = try gpa.alloc(f32, dacts_end);
    defer gpa.free(gradients);
    for (gradients, 0..) |*value, index| {
        // Gradients of a millionth, as a flow's: bfloat16 keeps their 8 bits where an IEEE half would lose them.
        value.* = 1.0e-6 * @sin(0.43 * _f32(index) + 0.8);
    }
    pipe.upload(.acts, acts);
    pipe.upload(.params, parameters);
    pipe.upload(.dacts, gradients);
    // Every operand as a tensor core multiplies it: an input through its affine, then rounded; a weight, a gradient.
    const roundToBfloat16 = zm.roundToBfloat16;
    const normalisedInput = struct {
        fn of(
            values: []const f32,
            parameters_read: []const f32,
            row: usize,
            column: usize,
        ) f64 {
            const shift: f32 = parameters_read[affine_at + column];
            const scale: f32 = parameters_read[affine_at + inputs + column];
            const shifted: f32 = values[input_at + row * stride + column] - shift;
            return roundToBfloat16(shifted * scale);
        }
    }.of;

    // THE FORWARD, through tanh: y = tanh(sum_i x'[r, i] W[i, o] + b[o]).
    const tanh_act: u32 = @backingInt(zn_mlp.Act.tanh);
    pipe.params = .{ .rows = rows, .in_dim = inputs, .out_dim = outputs, .act = tanh_act, .x_off = input_at };
    pipe.params.stride = stride;
    pipe.params.y_off = output_at;
    pipe.params.w_off = weights_at;
    pipe.params.in_affine_off = affine_at;
    pipe.run("dense_fwd_tensor", zn_mlp.denseTiledInvocations(rows, outputs));
    const forward_read: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    for (0..rows) |row| {
        for (0..outputs) |column| {
            var exact: f64 = 0;
            var magnitudes: f64 = 0;
            for (0..inputs) |inner| {
                const left: f64 = normalisedInput(acts, parameters, row, inner);
                const right: f64 = roundToBfloat16(parameters[weights_at + inner * outputs + column]);
                exact += left * right;
                magnitudes += @abs(left * right);
            }
            const bias: f64 = parameters[bias_at + column];
            const expected: f64 = zm.tanh(exact + bias);
            // tanh's slope is at most 1, so the sum's rounding passes through it no larger; then f32 tanh's own error.
            const activation_slack: f64 = 1.0e-6;
            const tolerance: f64 = f32SumTolerance(inputs, magnitudes + @abs(bias)) + activation_slack;
            const got: f64 = forward_read[output_at + row * outputs + column];
            try expect(@abs(got - expected) <= tolerance);
        }
    }
    // THE WEIGHTS' GRADIENT, the bias's row with it: gW[i, o] = sum_r x'[r, i] dz[r, o], gb[o] = sum_r dz[r, o] -
    // written, then added to: twice the first, exactly.
    pipe.params = .{ .rows = rows, .in_dim = inputs, .out_dim = outputs, .x_off = input_at, .stride = stride };
    pipe.params.dy_off = output_gradient_at;
    pipe.params.w_off = weights_at;
    pipe.params.in_affine_off = affine_at;
    const weight_invocations: u32 = zn_mlp.denseTiledInvocations(inputs + 1, outputs);
    pipe.run("dense_bwd_w_tensor", weight_invocations);
    const written_read: []const f32 = pipe.readLatest(.grads) orelse return error.NoReadback;
    const written: []f32 = try gpa.dupe(f32, written_read[weights_at..affine_at]);
    defer gpa.free(written);
    for (0..inputs + 1) |weight_row| {
        for (0..outputs) |column| {
            var exact: f64 = 0;
            var magnitudes: f64 = 0;
            for (0..rows) |row| {
                const is_bias_row: bool = weight_row == inputs;
                const left: f64 = if (is_bias_row) 1.0 else normalisedInput(acts, parameters, row, weight_row);
                const right: f64 = roundToBfloat16(gradients[output_gradient_at + row * outputs + column]);
                exact += left * right;
                magnitudes += @abs(left * right);
            }
            const got: f64 = written[weight_row * outputs + column];
            try expect(@abs(got - exact) <= f32SumTolerance(rows, magnitudes));
        }
    }
    pipe.params.accumulate = 1;
    pipe.run("dense_bwd_w_tensor", weight_invocations);
    const added_read: []const f32 = pipe.readLatest(.grads) orelse return error.NoReadback;
    for (written, added_read[weights_at..affine_at]) |once, twice| {
        try expectEqual(2 * once, twice);
    }
    // THE INPUTS' GRADIENT, back through the affine: dx[r, i] = (sum_o dz[r, o] W[i, o]) x scale[i].
    pipe.params = .{ .rows = rows, .in_dim = inputs, .out_dim = outputs, .dy_off = output_gradient_at };
    pipe.params.dx_off = input_gradient_at;
    pipe.params.w_off = weights_at;
    pipe.params.in_affine_off = affine_at;
    pipe.run("dense_bwd_x_tensor", zn_mlp.denseTiledInvocations(rows, inputs));
    const inputs_read: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    for (0..rows) |row| {
        for (0..inputs) |column| {
            var exact: f64 = 0;
            var magnitudes: f64 = 0;
            for (0..outputs) |inner| {
                const left: f64 = roundToBfloat16(gradients[output_gradient_at + row * outputs + inner]);
                const right: f64 = roundToBfloat16(parameters[weights_at + column * outputs + inner]);
                exact += left * right;
                magnitudes += @abs(left * right);
            }
            const scale: f64 = parameters[affine_at + inputs + column];
            const got: f64 = inputs_read[input_gradient_at + row * inputs + column];
            try expect(@abs(got - exact * scale) <= f32SumTolerance(outputs, magnitudes) * scale);
        }
    }
}

test "gpu learn: the tensor-core products' device path, a workgroup at a time on the CPU - the twin's sums to the bit" {
    // The same layer through each tensor-core kernel twice: on the CPU twin, lane by lane, and through the device
    // path's own functions a workgroup at a time (`zn_mlp.emulateTensorWorkgroup`: the slabs of pairs, the subgroups'
    // tiles on emulated cooperative matrices, the sums back half by half). Both add each sum's products in the inner
    // index's order, so every value agrees to the bit - every copy's place, every tile's first word and stride, every
    // half's rows right, or some value would not.
    const rows: u32 = 70;
    const inputs: u32 = 75;
    const outputs: u32 = 130;
    const stride: u32 = 77;
    const gpa: Allocator = testing_allocator;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    const input_at: u32 = 0;
    const twin_output_at: u32 = input_at + rows * stride;
    const emulated_output_at: u32 = twin_output_at + rows * outputs;
    const acts_end: u32 = emulated_output_at + rows * outputs;
    const weights_at: u32 = 0;
    const affine_at: u32 = weights_at + inputs * outputs + outputs;
    const params_end: u32 = affine_at + 2 * inputs;
    const output_gradient_at: u32 = 0;
    const twin_input_gradient_at: u32 = output_gradient_at + rows * outputs;
    const emulated_input_gradient_at: u32 = twin_input_gradient_at + rows * inputs;
    const dacts_end: u32 = emulated_input_gradient_at + rows * inputs;
    pipe.element_count = acts_end;
    const values: []f32 = try gpa.alloc(f32, @max(acts_end, @max(params_end, dacts_end)));
    defer gpa.free(values);
    for (values, 0..) |*value, index| {
        value.* = 1.1 * @sin(0.29 * _f32(index) + 0.3);
    }
    pipe.upload(.acts, values[0..acts_end]);
    for (values[0..params_end], 0..) |*value, index| {
        value.* = 0.2 * @cos(0.61 * _f32(index) + 0.1);
    }
    for (0..inputs) |column| {
        values[affine_at + column] = 0.1 * @sin(_f32(column));
        values[affine_at + inputs + column] = 0.5 + 1.5 * (0.5 + 0.5 * @cos(1.3 * _f32(column)));
    }
    pipe.upload(.params, values[0..params_end]);
    for (values[0..dacts_end], 0..) |*value, index| {
        value.* = 0.7 * @sin(0.43 * _f32(index) + 0.8);
    }
    pipe.upload(.dacts, values[0..dacts_end]);
    const workgroup_lanes: u32 = 64;

    // THE FORWARD, through tanh, its inputs through the affine: the twin's outputs, then the emulated workgroups'.
    const tanh_act: u32 = @backingInt(zn_mlp.Act.tanh);
    pipe.params = .{ .rows = rows, .in_dim = inputs, .out_dim = outputs, .act = tanh_act, .x_off = input_at };
    pipe.params.stride = stride;
    pipe.params.w_off = weights_at;
    pipe.params.in_affine_off = affine_at;
    pipe.params.y_off = twin_output_at;
    const forward_invocations: u32 = zn_mlp.denseTiledInvocations(rows, outputs);
    pipe.run("dense_fwd_tensor", forward_invocations);
    pipe.params.y_off = emulated_output_at;
    zn_mlp.g.P = pipe.params;
    for (0..forward_invocations / workgroup_lanes) |workgroup| {
        zn_mlp.emulateTensorWorkgroup(.dense_forward, @intCast(workgroup));
    }
    const forward_read: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const twin_outputs: []const f32 = forward_read[twin_output_at..emulated_output_at];
    try expectEqualSlices(f32, twin_outputs, forward_read[emulated_output_at..acts_end]);

    // THE WEIGHTS' GRADIENT, the bias's row with it, through the affine: the twin's, kept; the emulated over it.
    pipe.params = .{ .rows = rows, .in_dim = inputs, .out_dim = outputs, .x_off = input_at, .stride = stride };
    pipe.params.dy_off = output_gradient_at;
    pipe.params.w_off = weights_at;
    pipe.params.in_affine_off = affine_at;
    const weight_invocations: u32 = zn_mlp.denseTiledInvocations(inputs + 1, outputs);
    pipe.run("dense_bwd_w_tensor", weight_invocations);
    const twin_gradients_read: []const f32 = pipe.readLatest(.grads) orelse return error.NoReadback;
    const twin_gradients: []f32 = try gpa.dupe(f32, twin_gradients_read[weights_at..affine_at]);
    defer gpa.free(twin_gradients);
    zn_mlp.g.P = pipe.params;
    for (0..weight_invocations / workgroup_lanes) |workgroup| {
        zn_mlp.emulateTensorWorkgroup(.dense_weights_gradient, @intCast(workgroup));
    }
    const emulated_gradients: []const f32 = pipe.readLatest(.grads) orelse return error.NoReadback;
    try expectEqualSlices(f32, twin_gradients, emulated_gradients[weights_at..affine_at]);

    // THE INPUTS' GRADIENT, back through the affine.
    pipe.params = .{ .rows = rows, .in_dim = inputs, .out_dim = outputs, .dy_off = output_gradient_at };
    pipe.params.w_off = weights_at;
    pipe.params.in_affine_off = affine_at;
    pipe.params.dx_off = twin_input_gradient_at;
    const input_invocations: u32 = zn_mlp.denseTiledInvocations(rows, inputs);
    pipe.run("dense_bwd_x_tensor", input_invocations);
    pipe.params.dx_off = emulated_input_gradient_at;
    zn_mlp.g.P = pipe.params;
    for (0..input_invocations / workgroup_lanes) |workgroup| {
        zn_mlp.emulateTensorWorkgroup(.dense_inputs_gradient, @intCast(workgroup));
    }
    const inputs_read: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    const twin_input_gradients: []const f32 = inputs_read[twin_input_gradient_at..emulated_input_gradient_at];
    try expectEqualSlices(f32, twin_input_gradients, inputs_read[emulated_input_gradient_at..dacts_end]);
}

test "gpu learn: the lab's kit holds a kept flow's sampler at the recipe's widths, in both spaces" {
    // THE LAB's SIZES (`gpu/zn_mlp_sizes_lab.zig`) against what the lab lays (`lab.BodyGetUps`: one body at a time,
    // its batch the body's candidates): the recipe's flow at its own widths - the network's, the chunk code's, the
    // frame latent's autoencoder - on the takes' pose (the motion capture's 22 bones and the simulation bone), laid
    // from an empty layout. Every buffer within the lab's, and every one of the lab's within the 128 MB a storage
    // binding is guaranteed: a wider recipe fails here, before a lab refuses it.
    const lab_sizes = @import("gpu/zn_mlp_sizes_lab.zig");
    const guaranteed_binding_floats: u32 = (128 << 20) / @sizeOf(f32);
    const lab_lengths = [_]u32{ lab_sizes.acts_len, lab_sizes.ring_len, lab_sizes.dacts_len, lab_sizes.params_len };
    for (lab_lengths) |length| {
        try expect(length <= guaranteed_binding_floats);
    }
    const prepared_bones: usize = 23;
    const pose_layout: character_flow.PoseLayout = .{ .bone_count = prepared_bones };
    const pose_width: u32 = @intCast(pose_layout.width());
    const frame_seconds: f32 = 1.0 / 30.0;
    const spaces = [_]character_flow_kit.FlowSpace{ .chunk_code, .frame_latent };
    for (spaces) |space| {
        var arena_state: ArenaAllocator = .init(testing_allocator);
        defer arena_state.deinit();
        var flow: lab.FlowReference = .{ .space = space };
        flow.live_getups.batch = flow.live_getups.candidates;
        var layout: kit_mlp.KitLayout = .{};
        _ = try lab.LiveFlow(zn_mlp).Layout.lay(arena_state.allocator(), &layout, pose_width, frame_seconds, flow);
        try expect(layout.params_floats <= lab_sizes.params_len);
        try expect(layout.acts_floats <= lab_sizes.acts_len);
        try expect(layout.dacts_floats <= lab_sizes.dacts_len);
        try expect(layout.ring_floats <= lab_sizes.ring_len);
    }
}

test "gpu learn: the tensor-core products standing in for the register blocks, and their start check's sequence" {
    // THE STAND-IN (`Compute.standIn`): the start check's layer (`latent_kit.BlockedProductCheck`) through the
    // tensor-core steps by name, then through the register-blocked steps on a pipe where each tensor-core kernel stands
    // in for its register-blocked twin - every value the same to the bit, and the dispatches counted to the stand-ins.
    // Both pipes are the CPU twin's, which keeps one module's buffers for all its pipes: each run starts from the same
    // data uploaded again. THE START CHECK (`latent_kit.checkTensorProducts`) on two such pipes: its sequence run, read
    // back and judged - with one set of buffers under both, a gap of zero; a device's gaps are its own.
    const gpa: Allocator = testing_allocator;
    const Pipe: type = compute_host.Compute(zn_mlp);
    const Blocked: type = latent_kit.BlockedProductCheck(zn_mlp);
    const Check: type = latent_kit.KernelCheck(zn_mlp);
    const parameters: []f32 = try gpa.alloc(f32, Blocked.params_end);
    defer gpa.free(parameters);
    const acts: []f32 = try gpa.alloc(f32, Blocked.acts_end);
    defer gpa.free(acts);
    const gradients: []f32 = try gpa.alloc(f32, Blocked.dacts_end);
    defer gpa.free(gradients);
    Blocked.fillData(parameters, acts, gradients);
    const uploadCheckData = struct {
        fn into(
            pipe: *Pipe,
            parameters_kept: []const f32,
            acts_kept: []const f32,
            gradients_kept: []const f32,
        ) void {
            pipe.element_count = Blocked.acts_end;
            pipe.upload(.params, parameters_kept);
            pipe.upload(.acts, acts_kept);
            pipe.upload(.dacts, gradients_kept);
        }
    }.into;

    var by_name: Pipe = .initCpu();
    defer by_name.deinit();
    uploadCheckData(&by_name, parameters, acts, gradients);
    Check.runSteps(&by_name, &Blocked.tensor_steps);
    const named_acts: []f32 = try gpa.dupe(f32, by_name.readLatest(.acts) orelse return error.NoReadback);
    defer gpa.free(named_acts);
    const named_gradients: []f32 = try gpa.dupe(f32, by_name.readLatest(.dacts) orelse return error.NoReadback);
    defer gpa.free(named_gradients);
    const named_grads: []f32 = try gpa.dupe(f32, by_name.readLatest(.grads) orelse return error.NoReadback);
    defer gpa.free(named_grads);

    var standing_in: Pipe = .initCpu();
    defer standing_in.deinit();
    standing_in.standIn("dense_fwd_tiled", "dense_fwd_tensor");
    standing_in.standIn("dense_bwd_x_tiled", "dense_bwd_x_tensor");
    standing_in.standIn("dense_bwd_w_tiled", "dense_bwd_w_tensor");
    uploadCheckData(&standing_in, parameters, acts, gradients);
    const layer_steps: u32 = 4;
    Check.runSteps(&standing_in, Blocked.blocked_steps[0..layer_steps]);
    try expectEqualSlices(f32, named_acts, standing_in.readLatest(.acts) orelse return error.NoReadback);
    try expectEqualSlices(f32, named_gradients, standing_in.readLatest(.dacts) orelse return error.NoReadback);
    try expectEqualSlices(f32, named_grads, standing_in.readLatest(.grads) orelse return error.NoReadback);
    try expectEqual(@as(u32, 0), standing_in.dispatchesOf("dense_fwd_tiled"));
    try expectEqual(@as(u32, 0), standing_in.dispatchesOf("dense_bwd_w_tiled"));
    try expectEqual(@as(u32, 1), standing_in.dispatchesOf("dense_fwd_tensor"));
    try expectEqual(@as(u32, 2), standing_in.dispatchesOf("dense_bwd_w_tensor"));
    try expectEqual(@as(u32, 1), standing_in.dispatchesOf("dense_bwd_x_tensor"));

    var device_side: Pipe = .initCpu();
    defer device_side.deinit();
    var twin_side: Pipe = .initCpu();
    defer twin_side.deinit();
    const options: latent_kit.KernelCheckOptions = .{};
    const checked: ?latent_kit.KernelCheckReport.Sequence =
        try latent_kit.checkTensorProducts(zn_mlp, zn_mlp, gpa, &device_side, &twin_side, options);
    const sequence: latent_kit.KernelCheckReport.Sequence = checked orelse return error.NoReadback;
    try expect(sequence.worst == null);
    try expectEqual(@as(f32, 0), sequence.largest_gap);
}

test "gpu learn: the world model's running statistics - its inputs and its change pooled, frozen at the limit" {
    // A ring of 5 steps of 2 characters, records of 3 features and 2 actions, a reference table of 3 rows of 2 servo
    // targets. Two folds of two steps, the first wrapping the ring (slots 4 and 0), the second slots 1 and 2, each
    // record flagged where it ends a transition: six transitions in all. Every input column's moments are those of
    // what the world model reads for those six - the state and the action from each transition's first record, the
    // servo targets from the table row of its second - and every feature's change moments those of its six changes,
    // all pooled from XMimic's start (count 0, mean 0, variance 1). From them: the inputs' affine, the state's columns
    // composed with the clips' normaliser; the kit's change statistics over each feature's clip spread, the loss's
    // spread floored, the second feature's floor above its spread. A fold of no steps writes the same again; at the
    // limit, a fold of new transitions changes nothing.
    const features: u32 = 3;
    const references: u32 = 2;
    const actions: u32 = 2;
    const inputs: u32 = features + references + actions;
    const envs: u32 = 2;
    const capacity: u32 = 5;
    const table_rows: u32 = 3;
    const input_epsilon: f32 = 1.0e-2;
    const change_epsilon: f32 = 1.0e-4;
    const record_width: u32 = zn_mlp.latRecordWidth(features, actions);
    const table_width: u32 = zn_mlp.latTableWidth(features, references);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = 512;
    // The ring in the replay's own buffer; the acts after where it once lay: the table, the clips' normaliser, the
    // floors, the flags, the kit's change and its weights.
    const ring_at: u32 = 0;
    const table_at: u32 = capacity * envs * record_width;
    const norm_at: u32 = table_at + table_rows * table_width;
    const floors_at: u32 = norm_at + 2 * features;
    const flags_at: u32 = floors_at + features;
    const increments_at: u32 = flags_at + 2 * envs;
    const weights_at: u32 = increments_at + 2 * features;
    try expect(weights_at + features <= pipe.element_count);
    var ring: [capacity * envs * 32]f32 = @splat(0);
    try expect(record_width <= 32);
    for (0..capacity) |slot| {
        for (0..envs) |env| {
            const record_at: usize = (slot * envs + env) * record_width;
            for (0..features) |feature| {
                const step: f32 = _f32(slot);
                const step_part: f32 = 0.03 * step * step + 0.05 * _f32(feature) * step;
                ring[record_at + feature] = step_part - 0.2 * _f32(env) + _f32(feature);
            }
            for (0..actions) |number| {
                const action_at: usize = record_at + zn_mlp.latRecordAction(features) + number;
                ring[action_at] = 0.4 * @sin(_f32(3 * slot + env + number));
            }
            // The record's playhead: its row as the origin, no steps, the clips' own speed.
            const playhead_at: usize = record_at + zn_mlp.latRecordClock(features, actions);
            ring[playhead_at] = _f32((slot + env) % table_rows);
            ring[playhead_at + 1] = 0;
            ring[playhead_at + 2] = 1;
        }
    }
    pipe.uploadAt(.ring, ring_at, &ring);
    var table: [table_rows * 32]f32 = @splat(0);
    try expect(table_width <= 32);
    for (0..table_rows * table_width) |index| {
        table[index] = 0.7 * @cos(0.5 * _f32(index) + 0.1);
    }
    pipe.uploadAt(.acts, table_at, table[0 .. table_rows * table_width]);
    const clip_means = [features]f32{ 0.1, -0.4, 2.0 };
    const clip_spreads = [features]f32{ 0.5, 2.0, 0.25 };
    const floors = [features]f32{ 1.0e-3, 10.0, 1.0e-3 };
    pipe.uploadAt(.acts, norm_at, &clip_means);
    pipe.uploadAt(.acts, norm_at + features, &clip_spreads);
    pipe.uploadAt(.acts, floors_at, &floors);
    // The params: the inputs' moments, the affine, the change's moments - every moment XMimic's start.
    const input_moments_at: u32 = 0;
    const affine_at: u32 = 3 * inputs;
    const change_moments_at: u32 = affine_at + 2 * inputs;
    var starting: [3 * inputs + 2 * inputs + 3 * features]f32 = @splat(0);
    @memset(starting[2 * inputs ..][0..inputs], 1);
    @memset(starting[change_moments_at + 2 * features ..][0..features], 1);
    pipe.upload(.params, &starting);
    const Fold = struct { first_slot: u32, steps: u32, flags: [2 * envs]f32 };
    const folds = [_]Fold{
        .{ .first_slot = 4, .steps = 2, .flags = .{ 1, 0, 1, 1 } },
        .{ .first_slot = 1, .steps = 2, .flags = .{ 0, 1, 1, 1 } },
        .{ .first_slot = 0, .steps = 0, .flags = .{ 0, 0, 0, 0 } },
    };
    for (folds) |fold| {
        pipe.uploadAt(.acts, flags_at, &fold.flags);
        pipe.params = .{
            .x_off = input_moments_at,
            .w_off = change_moments_at,
            .y_off = affine_at,
            .z_off = increments_at,
            .l_off = weights_at,
            .u_off = floors_at,
            .t_off = flags_at,
            .norm_off = norm_at,
            .table_off = table_at,
            .lat_features = features,
            .lat_references = references,
            .lat_actions = actions,
            .lat_envs = envs,
            .lat_capacity = capacity,
            .ring_off = ring_at,
            .lat_first_slot = fold.first_slot,
            .lat_steps = fold.steps,
            .lat_norm_epsilon = input_epsilon,
            .lat_change_epsilon = change_epsilon,
            .lat_moments_limit = 1.0e9,
        };
        pipe.run("lat_world_moments", inputs + features);
    }
    // The six transitions, each a (slot before, slot, character).
    const transitions = [_][3]usize{
        .{ 3, 4, 0 },
        .{ 4, 0, 0 },
        .{ 4, 0, 1 },
        .{ 0, 1, 1 },
        .{ 1, 2, 0 },
        .{ 1, 2, 1 },
    };
    const params_read: []const f32 = pipe.readLatest(.params) orelse return error.NoReadback;
    const statistics: [starting.len]f32 = params_read[0..starting.len].*;
    const acts_read: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const count: f64 = _f64(transitions.len);
    // THE INPUTS: what the world model reads for each transition, and the affine from its moments.
    for (0..inputs) |column| {
        var sum: f64 = 0;
        var squares: f64 = 0;
        for (transitions) |transition| {
            const first_at: usize = (transition[0] * envs + transition[2]) * record_width;
            const second_at: usize = (transition[1] * envs + transition[2]) * record_width;
            const value: f64 = if (column < features)
                ring[first_at + column]
            else if (column < features + references) value: {
                // At the clips' own speed the playhead's row is its origin's plus its steps.
                const playhead_at: usize = second_at + zn_mlp.latRecordClock(features, actions);
                const origin_row: usize = @trunc(ring[playhead_at]);
                const steps_played: usize = @trunc(ring[playhead_at + 1]);
                const table_row: usize = origin_row + steps_played;
                break :value table[table_row * table_width + column];
            } else ring[first_at + zn_mlp.latRecordAction(features) + column - features - references];
            sum += value;
            squares += value * value;
        }
        const mean: f64 = sum / count;
        const variance: f64 = squares / count - mean * mean;
        try expectEqual(_f32(count), statistics[input_moments_at + column]);
        try expectApproxEqAbs(_f32(mean), statistics[input_moments_at + inputs + column], 1.0e-6);
        const read_variance: f32 = statistics[input_moments_at + 2 * inputs + column];
        try expectApproxEqAbs(_f32(variance), read_variance, 1.0e-6);
        const spread: f64 = @sqrt(variance + input_epsilon * input_epsilon);
        var shift: f64 = mean;
        var scale: f64 = 1.0 / spread;
        if (column < features) {
            shift = (mean - clip_means[column]) / clip_spreads[column];
            scale = clip_spreads[column] / spread;
        }
        try expectApproxEqAbs(_f32(shift), statistics[affine_at + column], 1.0e-5);
        try expectApproxEqRel(_f32(scale), statistics[affine_at + inputs + column], 1.0e-5);
    }
    // THE CHANGE: each feature's six changes, and the kit's statistics in the clips' units.
    for (0..features) |feature| {
        var sum: f64 = 0;
        var squares: f64 = 0;
        for (transitions) |transition| {
            const before: f64 = ring[(transition[0] * envs + transition[2]) * record_width + feature];
            const after: f64 = ring[(transition[1] * envs + transition[2]) * record_width + feature];
            const change: f64 = after - before;
            sum += change;
            squares += change * change;
        }
        const mean: f64 = sum / count;
        const variance: f64 = squares / count - mean * mean;
        try expectEqual(_f32(count), statistics[change_moments_at + feature]);
        try expectApproxEqAbs(_f32(mean), statistics[change_moments_at + features + feature], 1.0e-6);
        const read_variance: f32 = statistics[change_moments_at + 2 * features + feature];
        try expectApproxEqAbs(_f32(variance), read_variance, 1.0e-6);
        const spread: f64 = @sqrt(variance + change_epsilon * change_epsilon);
        const loss_spread: f64 = @max(spread, floors[feature]) / clip_spreads[feature];
        const kit_mean: f32 = @floatCast(mean / clip_spreads[feature]);
        const kit_spread: f32 = @floatCast(spread / clip_spreads[feature]);
        const kit_weight: f32 = @floatCast(1.0 / (loss_spread * loss_spread));
        try expectApproxEqAbs(kit_mean, acts_read[increments_at + feature], 1.0e-6);
        try expectApproxEqRel(kit_spread, acts_read[increments_at + features + feature], 1.0e-5);
        try expectApproxEqRel(kit_weight, acts_read[weights_at + feature], 1.0e-5);
    }
    // The second feature's loss weighs it at its floor: (2 / 10)^2.
    try expectApproxEqRel(@as(f32, 0.04), acts_read[weights_at + 1], 1.0e-6);
    // AT THE LIMIT: the six already held, a fold of new transitions leaves every moment as it was.
    pipe.uploadAt(.acts, flags_at, &[_]f32{ 1, 1, 1, 1 });
    pipe.params.lat_first_slot = 2;
    pipe.params.lat_steps = 2;
    pipe.params.lat_moments_limit = 6;
    pipe.run("lat_world_moments", inputs + features);
    const params_after: []const f32 = pipe.readLatest(.params) orelse return error.NoReadback;
    try expectEqualSlices(f32, &statistics, params_after[0..starting.len]);
}

/// The mean of `heads` values of state `state` for row `row`, from acts laid out [state][head][rows] at `offset` - the
/// values in f64 as gae takes them.
fn meanOfHeads(
    acts: []const f32,
    offset: usize,
    state: usize,
    heads: usize,
    rows: usize,
    row: usize,
) f64 {
    var sum: f64 = 0;
    for (0..heads) |head| {
        sum += acts[offset + (state * heads + head) * rows + row];
    }
    return sum / _f64(heads);
}

test "gpu learn: the critic's lambda-returns are zimrrl's GAE returns" {
    // Three rows, an imagined trajectory of four steps, two target heads: the kit's `value_lambda_combine`, walked from
    // the last step to the first on its CPU twin, against `zimrrl.gae` on each row's steps - its rewards the costs,
    // its values the heads' means. gae runs in f64 and the kit in f32, so they agree to f32's rounding.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const rows: usize = 3;
    const steps: usize = 4;
    const heads: usize = 2;
    const gamma: f32 = 0.97777778;
    const lambda: f32 = 0.92;
    // acts: the costs [step][rows] (c_1 .. c_H), the target values [state][head][rows] (V_0 .. V_H), the running
    // advantage [rows], the returns [step][rows] (G_0 .. G_(H-1)).
    const costs_offset: usize = 0;
    const values_offset: usize = costs_offset + steps * rows;
    const running_offset: usize = values_offset + (steps + 1) * heads * rows;
    const returns_offset: usize = running_offset + rows;
    const acts: []f32 = try arena.alloc(f32, returns_offset + steps * rows);
    @memset(acts, 0);
    for (0..steps * rows) |index| {
        acts[costs_offset + index] = 0.3 + 0.2 * @sin(0.7 * _f32(index));
    }
    for (0..(steps + 1) * heads * rows) |index| {
        acts[values_offset + index] = 4.0 + 1.5 * @cos(0.31 * _f32(index));
    }
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = @intCast(acts.len);
    pipe.upload(.acts, acts);
    var step: usize = steps;
    while (step > 0) {
        step -= 1;
        pipe.params = .{
            .rows = @intCast(rows),
            .x_off = @intCast(costs_offset + step * rows),
            .v_off = @intCast(values_offset + (step + 1) * heads * rows),
            .u_off = @intCast(values_offset + step * heads * rows),
            .t_off = @intCast(running_offset),
            .y_off = @intCast(returns_offset + step * rows),
            .gamma = gamma,
            .target_lambda = lambda,
            .target_value_heads = @intCast(heads),
        };
        pipe.run("value_lambda_combine", @intCast(rows));
    }
    const kit_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    for (0..rows) |row| {
        var rollout: [steps]zrl.RolloutStep = undefined;
        for (&rollout, 0..) |*rollout_step, k| {
            const value_now: f64 = meanOfHeads(acts, values_offset, k, heads, rows, row);
            const value_next: f64 = meanOfHeads(acts, values_offset, k + 1, heads, rows, row);
            rollout_step.* = .{
                .reward = acts[costs_offset + k * rows + row],
                .value = value_now,
                .next_value = value_next,
                .terminal = false,
                .episode_end = false,
            };
        }
        var advantages: [steps]f64 = undefined;
        var returns: [steps]f64 = undefined;
        try zrl.gae(&rollout, gamma, lambda, &advantages, &returns);
        for (returns, 0..) |expected, k| {
            const kit_return: f64 = kit_acts[returns_offset + k * rows + row];
            try expect(@abs(kit_return - expected) <= 1.0e-5 * @abs(expected));
        }
    }
}

// ---- THE KINEMATIC FLOW (`character_flow_kit.zig`) ----

test "gpu learn: the Control Operators flow's training rows and loss gradient - the reference's step, on the host" {
    // Four frames of three numbers, the middle one still (spread 0), each with its rise goal (two numbers); three
    // training rows naming the pairs (2, 3), (0, 1) and (1, 2) by their first frames - the next the row after, the
    // reference's form (a chunk of one frame, no projection, no scaling) - written into input rows nine wide - [path
    // point | condition | goal | time]. Each row's path point, noised condition, goal (the next frame's), time and
    // target against the reference's step computed here from the same hashed draws (`latGaussian`, `latUniform`); then
    // the loss's gradient for arbitrary velocities: the error spread V - target over the target, 2 spread e / 9 at the
    // outputs - nothing at the still number, whose noise, condition noise and gradient are all zero. Last, the same
    // rows with every goal dropped: the goal's numbers zero, the rest as before.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var layout: kit_mlp.KitLayout = .{};
    const width: u32 = 3;
    const rows: u32 = 3;
    const goal_width: u32 = zn_mlp.flow_goal_width;
    const frames_at: u32 = layout.reserveActs(4 * width);
    const spreads_at: u32 = layout.reserveActs(width);
    const previous_table_at: u32 = layout.reserveActs(rows);
    const goals_at: u32 = layout.reserveActs(4 * goal_width);
    const stride: u32 = 2 * width + goal_width + 1;
    const input_rows_at: u32 = layout.reserveActs(rows * stride);
    const velocities_at: u32 = layout.reserveActs(rows * width);
    const targets_at: u32 = layout.reserveDacts(rows * width);
    const gradient_at: u32 = layout.reserveDacts(rows * width);
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const frames = [12]f32{ 0.1, 0.0, -0.3, 1.1, 0.0, -1.3, 2.1, 0.0, -2.3, 3.1, 0.0, -3.3 };
    const spreads = [3]f32{ 0.5, 0, 2 };
    const previous_table = [3]f32{ 2, 0, 1 };
    // Each frame's goal: counting down to a rise, then up (0, 1); and a state each - normal, the ground, dance, none -
    // carried into the rows as the rise goal is (KL1).
    const goals = [4 * goal_width]f32{
        0.75, 1, 1, 0, 0,
        0.5,  1, 0, 1, 0,
        0.25, 1, 0, 0, 1,
        0,    1, 0, 0, 0,
    };
    const velocities = [9]f32{ 0.4, -1, 0.2, -0.7, 3, 0.1, 1.5, 2, -0.6 };
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    @memcpy(host_acts[frames_at..][0..frames.len], &frames);
    @memcpy(host_acts[spreads_at..][0..spreads.len], &spreads);
    @memcpy(host_acts[previous_table_at..][0..rows], &previous_table);
    @memcpy(host_acts[goals_at..][0..goals.len], &goals);
    @memcpy(host_acts[velocities_at..][0..velocities.len], &velocities);
    pipe.upload(.acts, host_acts);
    const seed: u32 = 77;
    const sigma: f32 = 0.5;
    const rows_params: zn_mlp.Params = .{
        .rows = rows,
        .in_dim = width,
        .x_off = frames_at,
        .t_off = previous_table_at,
        .l_off = spreads_at,
        .y_off = input_rows_at,
        .stride = stride,
        .dx_off = targets_at,
        .lat_sigma = sigma,
        .lat_seed = seed,
        .flow_goal_off = goals_at,
        .flow_goal_drop = 0,
    };
    pipe.params = rows_params;
    pipe.run("flow_reference_rows", rows * width);
    const dacts_rows: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    const targets: [9]f32 = dacts_rows[targets_at..][0..9].*;
    pipe.params = .{
        .rows = rows,
        .in_dim = width,
        .x_off = velocities_at,
        .l_off = spreads_at,
        .dy_off = targets_at,
        .dx_off = gradient_at,
    };
    pipe.run("flow_reference_gradient", rows * width);
    const acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    const source_seed: u32 = zn_mlp.latStepSeed(seed, 0);
    const time_seed: u32 = zn_mlp.latStepSeed(seed, 1);
    const share_seed: u32 = zn_mlp.latStepSeed(seed, 2);
    const condition_seed: u32 = zn_mlp.latStepSeed(seed, 3);
    for (0..rows) |row| {
        const row_index: u32 = @intCast(row);
        const previous_frame: usize = @trunc(previous_table[row]);
        const next_frame: usize = previous_frame + 1;
        const time: f32 = zn_mlp.latUniform(time_seed, row_index);
        const share: f32 = sigma * zn_mlp.latUniform(share_seed, row_index);
        const row_at: usize = input_rows_at + row * stride;
        try expectEqual(time, acts[row_at + 2 * width + goal_width]);
        // The next frame's goal: the frame this row teaches.
        for (0..goal_width) |goal_column| {
            try expectEqual(goals[next_frame * goal_width + goal_column], acts[row_at + 2 * width + goal_column]);
        }
        for (0..width) |column| {
            const column_index: u32 = @intCast(column);
            const spread: f32 = spreads[column];
            const source: f32 = spread * zn_mlp.latGaussian(source_seed, row_index, column_index);
            const next_value: f32 = frames[next_frame * width + column];
            const previous_value: f32 = frames[previous_frame * width + column];
            const condition_noise: f32 = spread * zn_mlp.latGaussian(condition_seed, row_index, column_index);
            const path_point: f32 = (1 - time) * source + time * next_value;
            const condition: f32 = previous_value + share * condition_noise;
            const target: f32 = next_value - source;
            const index: usize = row * width + column;
            try expectApproxEqAbs(path_point, acts[row_at + column], 1.0e-6);
            try expectApproxEqAbs(condition, acts[row_at + width + column], 1.0e-6);
            try expectApproxEqAbs(target, targets[index], 1.0e-6);
            const error_value: f32 = spread * velocities[index] - target;
            const gradient: f32 = 2 * spread * error_value / 9;
            try expectApproxEqAbs(error_value, dacts[targets_at + index], 1.0e-6);
            try expectApproxEqAbs(gradient, dacts[gradient_at + index], 1.0e-6);
        }
        // The still number: its condition the frame itself, its target the frame itself, no gradient.
        try expectEqual(frames[previous_frame * width + 1], acts[row_at + width + 1]);
        try expectEqual(frames[next_frame * width + 1], targets[row * width + 1]);
        try expectEqual(@as(f32, 0), dacts[gradient_at + row * width + 1]);
    }
    // Every goal dropped (a uniform draw is always below 1): the goal's numbers zero, the time where it was.
    var dropped_params: zn_mlp.Params = rows_params;
    dropped_params.flow_goal_drop = 1;
    pipe.params = dropped_params;
    pipe.run("flow_reference_rows", rows * width);
    const dropped_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    for (0..rows) |row| {
        const row_index: u32 = @intCast(row);
        const row_at: usize = input_rows_at + row * stride;
        for (0..goal_width) |goal_column| {
            try expectEqual(@as(f32, 0), dropped_acts[row_at + 2 * width + goal_column]);
        }
        try expectEqual(zn_mlp.latUniform(time_seed, row_index), dropped_acts[row_at + 2 * width + goal_width]);
    }
}

test "gpu learn: the flow in chunks - rows projected and scaled, the delta term's gradient, a chunk's frames stepped" {
    // Five frames of two numbers; two training rows from frames 0 and 2, each a chunk of two frames - (1, 2) and
    // (3, 4) - projected three frames (K = 3), the path's point scaled. Each row's path point, condition, goal and time
    // and each number's target against the host's reading of the same draws. Then the loss's gradient for arbitrary
    // velocities, the delta term's added: each frame's part, 2 spread e / 8, and the change's, 2 spread (e_1 - e_0) / 4
    // with its sign. Last, a chunk's frames made from its points: each a third of the way from the frame before to its
    // projection, clipped into the data's range before the next steps from it.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var layout: kit_mlp.KitLayout = .{};
    const width: u32 = 2;
    const rows: u32 = 2;
    const chunk_frames: u32 = 2;
    const chunk_width: u32 = chunk_frames * width;
    const goal_width: u32 = zn_mlp.flow_goal_width;
    const frames_at: u32 = layout.reserveActs(5 * width);
    const spreads_at: u32 = layout.reserveActs(width);
    const previous_table_at: u32 = layout.reserveActs(rows);
    const goals_at: u32 = layout.reserveActs(5 * goal_width);
    const stride: u32 = (chunk_frames + 1) * width + goal_width + 1;
    const input_rows_at: u32 = layout.reserveActs(rows * stride);
    const velocities_at: u32 = layout.reserveActs(rows * chunk_width);
    const points_at: u32 = layout.reserveActs(rows * chunk_width);
    const bounds_at: u32 = layout.reserveActs(2 * width);
    const targets_at: u32 = layout.reserveDacts(rows * chunk_width);
    const gradient_at: u32 = layout.reserveDacts(rows * chunk_width);
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const frames = [10]f32{ 0.1, -0.2, 0.4, -0.1, 0.9, 0.3, 1.5, 0.2, 2.2, -0.4 };
    const spreads = [2]f32{ 0.5, 1.5 };
    const previous_table = [2]f32{ 0, 2 };
    // Each frame's goal a rise goal and a state (KL1): normal, the ground, dance, none, normal.
    const goals = [5 * goal_width]f32{
        0.5, 1, 1, 0, 0,
        0.4, 1, 0, 1, 0,
        0.3, 1, 0, 0, 1,
        0.2, 1, 0, 0, 0,
        0.1, 1, 1, 0, 0,
    };
    const velocities = [8]f32{ 0.4, -1, 0.2, 0.7, -0.3, 0.9, 1.5, -0.6 };
    // The chunks' points after their Euler steps, [frame of the chunk][row][number]; each row's frame before; the clip.
    const points = [8]f32{ 0.6, -0.5, 2.0, 0.1, 0.9, 4.0, 2.4, -0.2 };
    const bounds = [4]f32{ -1, -1, 2, 1 };
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    @memcpy(host_acts[frames_at..][0..frames.len], &frames);
    @memcpy(host_acts[spreads_at..][0..spreads.len], &spreads);
    @memcpy(host_acts[previous_table_at..][0..rows], &previous_table);
    @memcpy(host_acts[goals_at..][0..goals.len], &goals);
    @memcpy(host_acts[velocities_at..][0..velocities.len], &velocities);
    @memcpy(host_acts[points_at..][0..points.len], &points);
    @memcpy(host_acts[bounds_at..][0..bounds.len], &bounds);
    pipe.upload(.acts, host_acts);
    const seed: u32 = 91;
    const sigma: f32 = 0.5;
    const projection: f32 = 3;
    pipe.params = .{
        .rows = rows,
        .in_dim = width,
        .x_off = frames_at,
        .t_off = previous_table_at,
        .l_off = spreads_at,
        .y_off = input_rows_at,
        .stride = stride,
        .dx_off = targets_at,
        .lat_sigma = sigma,
        .lat_seed = seed,
        .flow_goal_off = goals_at,
        .flow_chunk_frames = chunk_frames,
        .flow_frame_step = 1,
        .flow_projection = projection,
        .flow_path_scaling = 1,
    };
    pipe.run("flow_reference_rows", rows * chunk_width);
    const dacts_rows: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    const targets: [8]f32 = dacts_rows[targets_at..][0..8].*;
    pipe.params = .{
        .rows = rows,
        .in_dim = width,
        .x_off = velocities_at,
        .l_off = spreads_at,
        .dy_off = targets_at,
        .dx_off = gradient_at,
        .flow_chunk_frames = chunk_frames,
    };
    pipe.run("flow_reference_gradient", rows * chunk_width);
    pipe.run("flow_chunk_delta_gradient", rows * chunk_width);
    const acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    const source_seed: u32 = zn_mlp.latStepSeed(seed, 0);
    const time_seed: u32 = zn_mlp.latStepSeed(seed, 1);
    const share_seed: u32 = zn_mlp.latStepSeed(seed, 2);
    const condition_seed: u32 = zn_mlp.latStepSeed(seed, 3);
    for (0..rows) |row| {
        const row_index: u32 = @intCast(row);
        const previous_frame: usize = @trunc(previous_table[row]);
        const time: f32 = zn_mlp.latUniform(time_seed, row_index);
        const rest: f32 = 1 - time;
        const path_scale: f32 = 1 / @sqrt(time * time + rest * rest);
        const share: f32 = sigma * zn_mlp.latUniform(share_seed, row_index);
        const row_at: usize = input_rows_at + row * stride;
        try expectEqual(time, acts[row_at + chunk_width + width + goal_width]);
        // The chunk's first frame's goal.
        for (0..goal_width) |goal_column| {
            const goal: f32 = goals[(previous_frame + 1) * goal_width + goal_column];
            try expectEqual(goal, acts[row_at + chunk_width + width + goal_column]);
        }
        var errors: [4]f32 = undefined;
        for (0..chunk_frames) |chunk_frame| {
            for (0..width) |column| {
                const chunk_number: usize = chunk_frame * width + column;
                const number_index: u32 = @intCast(chunk_number);
                const spread: f32 = spreads[column];
                const before: f32 = frames[(previous_frame + chunk_frame) * width + column];
                const frame: f32 = frames[(previous_frame + chunk_frame + 1) * width + column];
                const projected: f32 = projection * frame - (projection - 1) * before;
                const source: f32 = spread * zn_mlp.latGaussian(source_seed, row_index, number_index);
                const path_point: f32 = (1 - time) * source + time * projected;
                const target: f32 = projected - source;
                const index: usize = row * chunk_width + chunk_number;
                try expectApproxEqAbs(path_scale * path_point, acts[row_at + chunk_number], 1.0e-5);
                try expectApproxEqAbs(target, targets[index], 1.0e-5);
                errors[chunk_number] = spread * velocities[index] - target;
                try expectApproxEqAbs(errors[chunk_number], dacts[targets_at + index], 1.0e-5);
            }
        }
        for (0..width) |column| {
            const column_index: u32 = @intCast(column);
            const condition_noise: f32 = spreads[column] * zn_mlp.latGaussian(condition_seed, row_index, column_index);
            const condition: f32 = frames[previous_frame * width + column] + share * condition_noise;
            try expectApproxEqAbs(condition, acts[row_at + chunk_width + column], 1.0e-5);
            // Each frame's part, then the change's: its sign + for the later frame, - for the earlier.
            const change: f32 = errors[width + column] - errors[column];
            const first_gradient: f32 = 2 * spreads[column] * errors[column] / 8 - 2 * spreads[column] * change / 4;
            const second_gradient: f32 = 2 * spreads[column] * errors[width + column] / 8 + 2 * spreads[column] *
                change / 4;
            try expectApproxEqAbs(first_gradient, dacts[gradient_at + row * chunk_width + column], 1.0e-5);
            const second_at: usize = gradient_at + row * chunk_width + width + column;
            try expectApproxEqAbs(second_gradient, dacts[second_at], 1.0e-5);
        }
    }
    // A chunk's frames from its points.
    pipe.params = .{
        .rows = rows,
        .in_dim = width,
        .z_off = frames_at,
        .u_off = points_at,
        .l_off = bounds_at,
        .flow_chunk_frames = chunk_frames,
        .flow_projection = projection,
    };
    // The frames before: rows 0 and 1 of a packed block - frames 0 and 1 of the table, here.
    pipe.run("flow_sample_end", rows * width);
    const ended: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    for (0..rows) |row| {
        for (0..width) |column| {
            var frame_value: f32 = frames[row * width + column];
            for (0..chunk_frames) |chunk_frame| {
                const at: usize = (chunk_frame * rows + row) * width + column;
                const stepped: f32 = points[at] / projection + (1 - 1 / projection) * frame_value;
                frame_value = clamp(stepped, bounds[column], bounds[width + column]);
                try expectApproxEqAbs(frame_value, ended[points_at + at], 1.0e-5);
            }
        }
    }
}

test "gpu learn: the exact GELU's kernels - zimrmath's geluExact forward, its slope backward" {
    // Seven pre-activations across both tails; the forward's values against `zm.geluExact`, the backward's against
    // the arriving gradient times `zm.geluExactSlope` - the kernels call those very functions, so to the last bit.
    var layout: kit_mlp.KitLayout = .{};
    const count: u32 = 7;
    const inputs_at: u32 = layout.reserveActs(count);
    const outputs_at: u32 = layout.reserveActs(count);
    const arriving_at: u32 = layout.reserveDacts(count);
    const leaving_at: u32 = layout.reserveDacts(count);
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const inputs = [7]f32{ -6, -2.5, -0.75, 0, 0.3, 1.4, 8 };
    const arriving = [7]f32{ 1, -2, 0.5, 3, -1, 0.25, 2 };
    pipe.uploadAt(.acts, inputs_at, &inputs);
    pipe.uploadAt(.dacts, arriving_at, &arriving);
    pipe.params = .{ .rows = 1, .out_dim = count, .x_off = inputs_at, .y_off = outputs_at };
    pipe.run("gelu_fwd", count);
    pipe.params = .{ .rows = 1, .out_dim = count, .x_off = inputs_at, .dy_off = arriving_at, .dx_off = leaving_at };
    pipe.run("gelu_bwd", count);
    const acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    for (inputs, arriving, 0..) |input, gradient, index| {
        try expectEqual(zm.geluExact(input), acts[outputs_at + index]);
        try expectEqual(gradient * zm.geluExactSlope(input), dacts[leaving_at + index]);
    }
}

test "gpu learn: hashed Gaussian noise - mean 0, spread 1, a normal's fourth moment" {
    // 16,384 draws of `hashed_gaussian` at sigma 1: their mean within 0.03 of 0, their variance within 0.04 of 1, and
    // their fourth moment over the variance squared within 0.2 of a normal's 3 - where `latNoise`'s sum of four
    // uniforms has 2.7, and its tails end at 3.46.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var layout: kit_mlp.KitLayout = .{};
    const rows: u32 = 256;
    const columns: u32 = 64;
    const noise_at: u32 = layout.reserveActs(rows * columns);
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const zeros: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(zeros, 0);
    pipe.upload(.acts, zeros);
    pipe.params = .{
        .rows = rows,
        .count = columns,
        .y_off = noise_at,
        .stride = columns,
        .col = 0,
        .lat_sigma = 1,
        .lat_seed = 2024,
    };
    pipe.run("hashed_gaussian", rows * columns);
    const acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const draws: []const f32 = acts[noise_at..][0 .. rows * columns];
    var sum: f64 = 0;
    for (draws) |draw| {
        sum += draw;
    }
    const draw_count: f64 = @floatFromInt(draws.len);
    const mean: f64 = sum / draw_count;
    var square_sum: f64 = 0;
    var fourth_sum: f64 = 0;
    var largest: f64 = 0;
    for (draws) |draw| {
        const deviation: f64 = draw - mean;
        square_sum += deviation * deviation;
        fourth_sum += deviation * deviation * deviation * deviation;
        largest = @max(largest, @abs(deviation));
    }
    const variance: f64 = square_sum / draw_count;
    const kurtosis: f64 = (fourth_sum / draw_count) / (variance * variance);
    try expect(@abs(mean) < 0.03);
    try expect(@abs(variance - 1) < 0.04);
    try expect(@abs(kurtosis - 3) < 0.2);
    // Past the four uniforms' bound, as a normal's 16,384 draws reach about 3.9 (and within Box-Muller's 5.77).
    try expect(largest > 3.46 and largest < 5.8);
}

test "gpu learn: AdamW with AMSGrad - PyTorch's step, its decoupled decay and its largest second moment" {
    // Three parameters through three updates, against PyTorch's AdamW(amsgrad=True) transcribed in f64: the first
    // parameter's gradient spikes at the second update and falls at the third, where AMSGrad keeps the spike's second
    // moment and Adam would not; the second's gradient is zero throughout - only the decay moves it; the third's
    // changes sign.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var layout: kit_mlp.KitLayout = .{};
    const count: u32 = 3;
    const params_start: u32 = layout.reserveParams(count);
    const adam: kit_mlp.KitAdamW = .reserve(&layout, params_start, count);
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const start = [3]f32{ 0.5, -2, 1 };
    const gradients = [3][3]f32{
        .{ 1, 0, 0.3 },
        .{ 10, 0, -0.2 },
        .{ 0.1, 0, 0.4 },
    };
    const params_zeros: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(params_zeros, 0);
    const host_params: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(host_params, 0);
    @memcpy(host_params[params_start..][0..count], &start);
    pipe.upload(.params, host_params);
    pipe.upload(.adam_m, params_zeros);
    pipe.upload(.adam_v, params_zeros);
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 1);
    adam.zeroLargestMoments(host_acts);
    pipe.upload(.acts, host_acts);
    const settings: kit_mlp.KitAdamW.Settings = .{ .learning_rate = 0.01, .weight_decay = 0.1 };
    var weights = [3]f64{ 0.5, -2, 1 };
    var first_moments = [3]f64{ 0, 0, 0 };
    var second_moments = [3]f64{ 0, 0, 0 };
    var largest_moments = [3]f64{ 0, 0, 0 };
    const rate: f64 = settings.learning_rate;
    const beta1: f64 = settings.beta1;
    const beta2: f64 = settings.beta2;
    for (gradients, 1..) |update_gradients, update| {
        const host_grads: []f32 = try arena.alloc(f32, layout.params_floats);
        @memset(host_grads, 0);
        @memcpy(host_grads[params_start..][0..count], &update_gradients);
        pipe.upload(.grads, host_grads);
        adam.step(zn_mlp, &pipe, settings, @intCast(update));
        const step_number: f64 = @floatFromInt(update);
        const correction1: f64 = 1 - pow(beta1, step_number);
        const correction2: f64 = 1 - pow(beta2, step_number);
        for (0..count) |index| {
            const gradient: f64 = update_gradients[index];
            weights[index] *= 1 - rate * settings.weight_decay;
            first_moments[index] = beta1 * first_moments[index] + (1 - beta1) * gradient;
            second_moments[index] = beta2 * second_moments[index] + (1 - beta2) * gradient * gradient;
            largest_moments[index] = @max(largest_moments[index], second_moments[index]);
            const denominator: f64 = @sqrt(largest_moments[index]) / @sqrt(correction2) + settings.epsilon;
            weights[index] -= (rate / correction1) * first_moments[index] / denominator;
        }
    }
    const kit_params: []const f32 = pipe.readLatest(.params) orelse return error.NoReadback;
    const kit_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    for (0..count) |index| {
        try expectApproxEqAbs(weights[index], kit_params[params_start + index], 2e-6);
        const kit_largest: f32 = kit_acts[adam.largest_second_moments_at + index];
        try expectApproxEqAbs(largest_moments[index], kit_largest, 1e-7);
    }
    // The spike's second moment kept: past the third update's running one.
    try expect(largest_moments[0] > second_moments[0]);
    // The decay alone on the second: -2 shrunk three times by 1 - rate x decay.
    const decay_per_update: f64 = 1 - rate * settings.weight_decay;
    const decayed_alone: f64 = start[1] * pow(decay_per_update, @as(f64, 3));
    try expectApproxEqAbs(decayed_alone, kit_params[params_start + 1], 1e-6);
}

/// The loss a skip network's gradient test differentiates: the sum over `rows` rows of `inputs` (each `stride` apart,
/// from column 1) of the arriving weights times the host's outputs - whose gradient the kit's backward computes from
/// those weights at its outputs.
fn skipNetworkLoss(
    network: kit_mlp.KitSkipNetwork,
    host_params: []const f32,
    inputs: []const f32,
    rows: usize,
    stride: usize,
    arriving: []const f32,
    scratch: kit_mlp.KitSkipNetwork.HostScratch,
    output: []f32,
) f64 {
    const width: usize = network.shape.input_width;
    var loss: f64 = 0;
    for (0..rows) |row| {
        const row_input: []const f32 = inputs[row * stride + 1 ..][0..width];
        network.forwardHost(host_params, row_input, scratch, output);
        for (output, 0..) |value, column| {
            const weight: f64 = arriving[row * output.len + column];
            loss += weight * value;
        }
    }
    return loss;
}

test "gpu learn: the skip network - the kit's pass against the host's, every gradient against central differences" {
    // A small SkipCatMLP - 5 inputs read from rows 7 apart at column 1, 8 hidden, depth 3, 4 outputs, 6 rows -
    // initialised as PyTorch initialises it, its norms' gains and biases then moved off 1 and 0 so that their
    // gradients show. The kit's outputs against the host's pass (within 1e-5); the kit's gradient of the loss
    // sum(G out), G drawn at the outputs, against central differences of the host's - every one of its 360 parameters.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const shape: kit_mlp.KitSkipNetwork.Shape = .{ .input_width = 5, .hidden_width = 8, .depth = 3, .output_width = 4 };
    const rows: u32 = 6;
    const input_stride: u32 = 7;
    var layout: kit_mlp.KitLayout = .{};
    const inputs_at: u32 = layout.reserveActs(rows * input_stride);
    const network: kit_mlp.KitSkipNetwork = .reserve(&layout, shape, rows);
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    var generator: Random.DefaultPrng = .init(77);
    const random: Random = generator.random();
    const host_params: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(host_params, 0);
    network.writeInitialParams(random, host_params);
    for (1..shape.depth) |layer| {
        const norm_at: u32 = network.layerAt(@intCast(layer));
        for (host_params[norm_at..][0 .. 2 * shape.hidden_width]) |*norm_parameter| {
            norm_parameter.* += 0.6 * (random.float(f32) - 0.5);
        }
    }
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    const inputs: []f32 = host_acts[inputs_at..][0 .. rows * input_stride];
    for (inputs) |*value| {
        value.* = 2 * random.float(f32) - 1;
    }
    const host_dacts: []f32 = try arena.alloc(f32, layout.dacts_floats);
    @memset(host_dacts, 0);
    const arriving: []f32 = host_dacts[network.outputs_gradient_at..][0 .. rows * shape.output_width];
    for (arriving) |*value| {
        value.* = 2 * random.float(f32) - 1;
    }
    pipe.upload(.params, host_params);
    pipe.upload(.acts, host_acts);
    pipe.upload(.dacts, host_dacts);
    const input: kit_mlp.RowColumns = .{ .offset = inputs_at, .row_stride = input_stride, .first_column = 1 };
    network.forward(zn_mlp, &pipe, rows, input);
    network.backward(zn_mlp, &pipe, rows, input, .overwrite);
    const kit_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const kit_grads: []const f32 = pipe.readLatest(.grads) orelse return error.NoReadback;
    var scratch: kit_mlp.KitSkipNetwork.HostScratch = try .init(arena, shape);
    var host_output: [4]f32 = undefined;
    for (0..rows) |row| {
        const row_input: []const f32 = inputs[row * input_stride + 1 ..][0..shape.input_width];
        network.forwardHost(host_params, row_input, scratch, &host_output);
        for (host_output, 0..) |value, column| {
            const kit_value: f32 = kit_acts[network.outputs_at + row * shape.output_width + column];
            try expectApproxEqAbs(value, kit_value, 1e-5);
        }
    }
    const step: f32 = 1e-2;
    for (0..network.parameter_count) |index| {
        const at: usize = network.params_start + index;
        const kept: f32 = host_params[at];
        host_params[at] = kept + step;
        const above: f32 = host_params[at];
        const loss_above: f64 =
            skipNetworkLoss(network, host_params, inputs, rows, input_stride, arriving, scratch, &host_output);
        host_params[at] = kept - step;
        const below: f32 = host_params[at];
        const loss_below: f64 =
            skipNetworkLoss(network, host_params, inputs, rows, input_stride, arriving, scratch, &host_output);
        host_params[at] = kept;
        const difference: f64 = (loss_above - loss_below) / (above - below);
        const kit_gradient: f64 = kit_grads[at];
        const tolerance: f64 = 2e-3 + 1e-2 * @abs(difference);
        try expect(@abs(difference - kit_gradient) <= tolerance);
    }
    scratch.deinit(arena);
}

test "gpu learn: the skip network along a direction - the host's tangent its differences', the kit's the host's" {
    // A SkipCatMLP of 9 inputs read from rows 12 apart at column 2, 70 hidden - past one 64-wide block - depth 3, 5
    // outputs, on 67 rows - past one block of rows - each row with a direction of its own, read from rows laid out as
    // the inputs'; its norms' gains and biases moved off 1 and 0, so that the gain in the norm's tangent shows. On the
    // host, in f64: each row's tangent against the central difference of its outputs at inputs 1e-5 along the
    // direction either side - the tangent's arithmetic against the forward's own. On the kit's twin: the forward, then
    // the tangent pass - its outputs' tangent against the host's to f32's rounding, and every value the forward kept
    // the same bits after it.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const shape: kit_mlp.KitSkipNetwork.Shape = .{
        .input_width = 9,
        .hidden_width = 70,
        .depth = 3,
        .output_width = 5,
    };
    const rows: u32 = 67;
    const input_stride: u32 = 12;
    const first_column: u32 = 2;
    var layout: kit_mlp.KitLayout = .{};
    const inputs_at: u32 = layout.reserveActs(rows * input_stride);
    const directions_at: u32 = layout.reserveActs(rows * input_stride);
    const network: kit_mlp.KitSkipNetwork = .reserve(&layout, shape, rows);
    const regions: kit_mlp.KitSkipNetwork.TangentRegions = network.reserveTangent(&layout);
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    var generator: Random.DefaultPrng = .init(91);
    const random: Random = generator.random();
    const host_params: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(host_params, 0);
    network.writeInitialParams(random, host_params);
    for (1..shape.depth) |layer| {
        const norm_at: u32 = network.layerAt(@intCast(layer));
        for (host_params[norm_at..][0 .. 2 * shape.hidden_width]) |*norm_parameter| {
            norm_parameter.* += 0.6 * (random.float(f32) - 0.5);
        }
    }
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    for (host_acts[inputs_at..][0 .. rows * input_stride]) |*value| {
        value.* = 2 * random.float(f32) - 1;
    }
    for (host_acts[directions_at..][0 .. rows * input_stride]) |*value| {
        value.* = 2 * random.float(f32) - 1;
    }
    pipe.upload(.params, host_params);
    pipe.upload(.acts, host_acts);
    const input: kit_mlp.RowColumns = .{
        .offset = inputs_at,
        .row_stride = input_stride,
        .first_column = first_column,
    };
    const direction: kit_mlp.RowColumns = .{
        .offset = directions_at,
        .row_stride = input_stride,
        .first_column = first_column,
    };
    network.forward(zn_mlp, &pipe, rows, input);
    // What the forward kept - its joined rows, sums, normalised rows, inverse spreads, scratch and outputs, one run of
    // acts - copied before the tangent pass: the twin hands over its live buffer.
    const kept_start: u32 = network.joined_at;
    const kept_end: u32 = network.outputs_at + rows * shape.output_width;
    const forward_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const kept_before: []f32 = try arena.dupe(f32, forward_acts[kept_start..kept_end]);
    network.tangent(zn_mlp, &pipe, rows, direction, regions);
    const kit_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    try expectEqualSlices(f32, kept_before, kit_acts[kept_start..kept_end]);
    var scratch: kit_mlp.KitSkipNetwork.TangentHostScratch = try .init(arena, shape);
    defer scratch.deinit(arena);
    const width: usize = shape.input_width;
    const outputs: usize = shape.output_width;
    const row_input: []f64 = try arena.alloc(f64, width);
    const row_direction: []f64 = try arena.alloc(f64, width);
    const nudged_input: []f64 = try arena.alloc(f64, width);
    const host_output: []f64 = try arena.alloc(f64, outputs);
    const host_tangent: []f64 = try arena.alloc(f64, outputs);
    const output_above: []f64 = try arena.alloc(f64, outputs);
    const output_below: []f64 = try arena.alloc(f64, outputs);
    const unread_tangent: []f64 = try arena.alloc(f64, outputs);
    const step: f64 = 1e-5;
    var largest_difference_gap: f64 = 0;
    var largest_kit_gap: f64 = 0;
    var largest_output_gap: f64 = 0;
    for (0..rows) |row| {
        const input_row_at: usize = inputs_at + row * input_stride + first_column;
        const direction_row_at: usize = directions_at + row * input_stride + first_column;
        for (row_input, row_direction, 0..) |*value, *direction_value, column| {
            value.* = host_acts[input_row_at + column];
            direction_value.* = host_acts[direction_row_at + column];
        }
        network.tangentHost(host_params, row_input, row_direction, scratch, host_output, host_tangent);
        for (nudged_input, row_input, row_direction) |*nudged, value, direction_value| {
            nudged.* = value + step * direction_value;
        }
        network.tangentHost(host_params, nudged_input, row_direction, scratch, output_above, unread_tangent);
        for (nudged_input, row_input, row_direction) |*nudged, value, direction_value| {
            nudged.* = value - step * direction_value;
        }
        network.tangentHost(host_params, nudged_input, row_direction, scratch, output_below, unread_tangent);
        // Each gap as a share of the row's largest tangent: the scale its outputs move on.
        var row_scale: f64 = 1e-3;
        for (host_tangent) |tangent_value| {
            row_scale = @max(row_scale, @abs(tangent_value));
        }
        for (0..outputs) |column| {
            const difference: f64 = (output_above[column] - output_below[column]) / (2 * step);
            const difference_gap: f64 = @abs(difference - host_tangent[column]) / row_scale;
            largest_difference_gap = @max(largest_difference_gap, difference_gap);
            const kit_tangent: f64 = kit_acts[regions.outputs_at + row * outputs + column];
            const kit_gap: f64 = @abs(kit_tangent - host_tangent[column]) / row_scale;
            largest_kit_gap = @max(largest_kit_gap, kit_gap);
            const kit_output: f64 = kit_acts[network.outputs_at + row * outputs + column];
            largest_output_gap = @max(largest_output_gap, @abs(kit_output - host_output[column]));
        }
    }
    report.print("\n  the skip network's tangent: central differences {e:.2}, the kit's {e:.2}, outputs {e:.2}\n", .{
        largest_difference_gap,
        largest_kit_gap,
        largest_output_gap,
    });
    try expect(largest_output_gap < 1e-5);
    try expect(largest_difference_gap < 1e-5);
    try expect(largest_kit_gap < 1e-4);
}

/// The slope of |value|, PyTorch's: the sign, 0 at 0 - the host's side of the autoencoder kernels' `absSlope`.
fn slopeOfAbs(value: f32) f32 {
    if (value > 0) {
        return 1;
    }
    if (value < 0) {
        return -1;
    }
    return 0;
}

test "gpu learn: the pose autoencoder's loss kernels - the reference's four losses and their gradients, on the host" {
    // Three pairs of frames of four numbers, the third number still (spread 0) and each weighed its own: the frames'
    // kernel's gradient at the decoder's outputs and its shares of the loss, against the reference's two frame losses
    // computed here - and the shares' sum against the losses themselves, taken as the reference takes them (a mean over
    // both frames, a mean over the pairs). Then the latents' kernel over three pairs of latents of three numbers, one
    // of them exactly 0 (|z|'s slope 0 there), its gradient ADDED to one already at the latents.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var layout: kit_mlp.KitLayout = .{};
    const pairs: u32 = 3;
    const width: u32 = 4;
    const latent_width: u32 = 3;
    const frames_at: u32 = layout.reserveActs(2 * pairs * width);
    const decoded_at: u32 = layout.reserveActs(2 * pairs * width);
    const spreads_at: u32 = layout.reserveActs(width);
    const weights_at: u32 = layout.reserveActs(width);
    const latents_at: u32 = layout.reserveActs(2 * pairs * latent_width);
    const gradient_at: u32 = layout.reserveDacts(2 * pairs * width);
    const terms_at: u32 = layout.reserveDacts(pairs * width);
    const latent_gradient_at: u32 = layout.reserveDacts(2 * pairs * latent_width);
    const latent_terms_at: u32 = layout.reserveDacts(pairs * latent_width);
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const frames = [24]f32{
        0.1, -0.4, 0.0, 1.2, 0.3,  0.2,  0.0, -0.9, -1.1, 0.5,  0.0, 0.4,
        0.2, -0.1, 0.0, 1.0, 0.25, 0.35, 0.0, -0.6, -0.8, 0.45, 0.0, 0.1,
    };
    const decoded = [24]f32{
        0.3,  -0.2, 0.7, 0.5, 0.5, 0.1,  -0.3, -0.4, -2.0, 0.3, 0.2,  0.3,
        0.45, -0.1, 0.9, 0.6, 0.6, 0.25, -0.1, -0.2, -1.5, 0.4, -0.4, 0.2,
    };
    const spreads = [4]f32{ 0.5, 1.5, 0, 2 };
    const weights = [4]f32{ 1, 2, 0.5, 0.25 };
    const latents = [18]f32{
        0.3,  -0.2,  0.0, 1.1, 0.4, -0.6, -0.5, 0.2, 0.9,
        0.35, -0.25, 0.1, 1.0, 0.7, -0.6, -0.2, 0.2, 1.2,
    };
    const arriving = [18]f32{
        0.01, -0.02, 0.03, 0.0,   0.05, -0.01, 0.02, 0.02,  -0.03,
        0.04, 0.0,   0.01, -0.05, 0.03, 0.02,  0.01, -0.01, 0.0,
    };
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    @memcpy(host_acts[frames_at..][0..frames.len], &frames);
    @memcpy(host_acts[decoded_at..][0..decoded.len], &decoded);
    @memcpy(host_acts[spreads_at..][0..spreads.len], &spreads);
    @memcpy(host_acts[weights_at..][0..weights.len], &weights);
    @memcpy(host_acts[latents_at..][0..latents.len], &latents);
    pipe.upload(.acts, host_acts);
    const host_dacts: []f32 = try arena.alloc(f32, layout.dacts_floats);
    @memset(host_dacts, 0);
    @memcpy(host_dacts[latent_gradient_at..][0..arriving.len], &arriving);
    pipe.upload(.dacts, host_dacts);
    pipe.params = .{
        .rows = pairs,
        .in_dim = width,
        .x_off = frames_at,
        .z_off = decoded_at,
        .l_off = spreads_at,
        .u_off = weights_at,
        .dx_off = gradient_at,
        .dy_off = terms_at,
        .autoencoder_value_weight = 3,
        .autoencoder_change_weight = 15,
    };
    pipe.run("autoencoder_reconstruction_gradient", pairs * width);
    pipe.params = .{
        .rows = pairs,
        .in_dim = latent_width,
        .x_off = latents_at,
        .dx_off = latent_gradient_at,
        .dy_off = latent_terms_at,
        .autoencoder_value_weight = 0.01,
        .autoencoder_change_weight = 0.1,
    };
    pipe.run("autoencoder_latent_gradient", pairs * latent_width);
    const dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    // The frames': d loss / d decoded, and each (pair, number)'s share.
    const value_count: f32 = _f32(pairs * width);
    var frame_absolute_sum: f64 = 0;
    var change_absolute_sum: f64 = 0;
    var frame_terms_sum: f64 = 0;
    for (0..pairs) |pair| {
        for (0..width) |column| {
            const first_at: usize = pair * width + column;
            const second_at: usize = (pairs + pair) * width + column;
            const spread: f32 = spreads[column];
            const weight: f32 = weights[column];
            const first_error: f32 = spread * decoded[first_at] - frames[first_at];
            const second_error: f32 = spread * decoded[second_at] - frames[second_at];
            const change_error: f32 = second_error - first_error;
            const value_slope: f32 = 3 / (2 * value_count);
            const change_slope: f32 = 15 / value_count * slopeOfAbs(change_error);
            const first_gradient: f32 = spread * weight * (value_slope * slopeOfAbs(first_error) - change_slope);
            const second_gradient: f32 = spread * weight * (value_slope * slopeOfAbs(second_error) + change_slope);
            try expectApproxEqAbs(first_gradient, dacts[gradient_at + first_at], 1.0e-6);
            try expectApproxEqAbs(second_gradient, dacts[gradient_at + second_at], 1.0e-6);
            frame_absolute_sum += weight * (@abs(first_error) + @abs(second_error));
            change_absolute_sum += weight * @abs(change_error);
            frame_terms_sum += dacts[terms_at + pair * width + column];
        }
    }
    // The reference's two frame losses: 3 x the mean over both frames, 15 x the mean over the pairs.
    const frame_loss: f64 = 3 * frame_absolute_sum / (2 * value_count) + 15 * change_absolute_sum / value_count;
    try expectApproxEqAbs(frame_loss, frame_terms_sum, 1.0e-5);
    // The latents': the arriving gradient, plus the two latent losses' slopes.
    const latent_count: f32 = _f32(pairs * latent_width);
    var latent_loss: f64 = 0;
    var latent_terms_sum: f64 = 0;
    for (0..pairs) |pair| {
        for (0..latent_width) |column| {
            const first_at: usize = pair * latent_width + column;
            const second_at: usize = (pairs + pair) * latent_width + column;
            const change: f32 = latents[second_at] - latents[first_at];
            const value_slope: f32 = 0.01 / (2 * latent_count);
            const change_slope: f32 = 0.1 / latent_count * slopeOfAbs(change);
            const first_gradient: f32 = arriving[first_at] + value_slope * slopeOfAbs(latents[first_at]) - change_slope;
            const second_gradient: f32 = arriving[second_at] + value_slope * slopeOfAbs(latents[second_at]) +
                change_slope;
            try expectApproxEqAbs(first_gradient, dacts[latent_gradient_at + first_at], 1.0e-6);
            try expectApproxEqAbs(second_gradient, dacts[latent_gradient_at + second_at], 1.0e-6);
            latent_loss += 0.01 * (@abs(latents[first_at]) + @abs(latents[second_at])) / (2 * latent_count);
            latent_loss += 0.1 * @abs(change) / latent_count;
            latent_terms_sum += dacts[latent_terms_at + pair * latent_width + column];
        }
    }
    try expectApproxEqAbs(latent_loss, latent_terms_sum, 1.0e-6);
    // The latent at exactly 0 (pair 0's third) takes no slope from |z|: its gradient is the arriving one less the
    // change's.
    const zero_change_slope: f32 = 0.1 / latent_count * slopeOfAbs(latents[pairs * latent_width + 2] - latents[2]);
    try expectApproxEqAbs(arriving[2] - zero_change_slope, dacts[latent_gradient_at + 2], 1.0e-6);
}

/// A ROW OF THE DATA AT ANOTHER SPEED ON THE HOST, as `timescale_rows` reads it: frame `frame` of the window, the
/// motion `frame` x speed frames' time after its first - between the lower row and the upper where that is not whole,
/// a contact the nearer's - a pushed window's push still held at that frame added to every number but a contact and
/// the travel (`zm.restSpringShare` at `push_rate` a frame), and every velocity and the travel times the speed, moved
/// by the speed's change times its offset over its scale.
fn timescaledRowHost(
    table: []const f32,
    width: usize,
    window: character_flow_kit.TimescaledWindow,
    frame: u32,
    readings: []const f32,
    velocity_offsets: []const f32,
    push_rate: f32,
    out_row: []f32,
) void {
    const time: f32 = _f32(frame) * window.speed;
    const whole: usize = @trunc(time);
    const share: f32 = time - _f32(whole);
    const first_row: usize = @trunc(window.first_row);
    const lower_row: usize = first_row + whole;
    const upper_row: usize = if (share > 0) lower_row + 1 else lower_row;
    const push_row: usize = @trunc(window.push_row);
    const push_left: f32 = zm.restSpringShare(f32, push_rate, _f32(frame)) * window.push_share;
    const velocity: f32 = _f32(@backingInt(zn_mlp.TimescaleColumn.velocity));
    const nearest: f32 = _f32(@backingInt(zn_mlp.TimescaleColumn.nearest));
    const travel: f32 = _f32(@backingInt(zn_mlp.TimescaleColumn.travel));
    for (out_row, readings, velocity_offsets, 0..) |*number, reading, offset_share, column| {
        const lower_value: f32 = table[lower_row * width + column];
        const upper_value: f32 = table[upper_row * width + column];
        const between: f32 = (1 - share) * lower_value + share * upper_value;
        const nearer: f32 = if (share < 0.5) lower_value else upper_value;
        const value: f32 = if (reading == nearest) nearer else between;
        const is_pushed: bool = window.push_share > 0 and reading != nearest and reading != travel;
        const push_way: f32 = table[push_row * width + column] - table[first_row * width + column];
        const pushed_value: f32 = if (is_pushed) value + push_left * push_way else value;
        const sped_value: f32 = window.speed * pushed_value + (window.speed - 1) * offset_share;
        const is_sped: bool = reading == velocity or reading == travel;
        number.* = if (is_sped) sped_value else pushed_value;
    }
}

test "gpu learn: the data at another speed - frames between frames, velocities and countdowns scaled" {
    // A table of four frames of four numbers - a velocity, a place, a contact, a velocity - on the twin, and three
    // windows of three frames (a chunk of two after the first): from frame 0 at the data's speed, from frame 1 half as
    // fast, from frame 0 one and a half times as fast. Each window's frame k at k x its speed's time, between its two
    // rows where that is not whole, its contact the nearer's, its velocities scaled; the rows laid frame by frame. Then
    // each window's frame 1's rise goal, its countdown divided by the speed and none past the cap.
    const gpa: Allocator = testing_allocator;
    const width: u32 = 4;
    const table = [16]f32{
        1, 10, 0, 2, // frame 0
        2, 20, 1, 4, // frame 1
        4, 30, 1, 6, // frame 2
        8, 40, 0, 8, // frame 3
    };
    const velocity: f32 = _f32(@backingInt(zn_mlp.TimescaleColumn.velocity));
    const interpolated: f32 = _f32(@backingInt(zn_mlp.TimescaleColumn.interpolated));
    const nearest: f32 = _f32(@backingInt(zn_mlp.TimescaleColumn.nearest));
    const readings = [4]f32{ velocity, interpolated, nearest, velocity };
    // The first velocity normalised with an offset of 0, the second with an offset of 3 times its scale.
    const velocity_offsets = [4]f32{ 0, 0, 0, 3 };
    const windows = [3]character_flow_kit.TimescaledWindow{
        .{ .first_row = 0, .speed = 1 },
        .{ .first_row = 1, .speed = 0.5 },
        .{ .first_row = 0, .speed = 1.5 },
    };
    // The goals: frame 2 a rise 0.6 caps away, frame 3 up and staying up; frames 0 and 1 a rise 0.95 away. And a
    // state each (KL1) - normal, the ground, dance, none - which a speed never changes.
    const goal_width: u32 = zn_mlp.flow_goal_width;
    const goals = [4 * goal_width]f32{
        0.95, 1, 1, 0, 0,
        0.95, 1, 0, 1, 0,
        0.6,  1, 0, 0, 1,
        0,    1, 0, 0, 0,
    };
    const table_at: u32 = 0;
    const readings_at: u32 = 16;
    const offsets_at: u32 = 20;
    const windows_at: u32 = 24;
    const goals_at: u32 = 40;
    const rows_at: u32 = 64;
    const sped_goals_at: u32 = 104;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = 128;
    pipe.uploadAt(.acts, table_at, &table);
    pipe.uploadAt(.acts, readings_at, &readings);
    pipe.uploadAt(.acts, offsets_at, &velocity_offsets);
    pipe.uploadAt(.acts, windows_at, character_flow_kit.TimescaledWindow.floatsOf(&windows));
    pipe.uploadAt(.acts, goals_at, &goals);
    // The nine rows, a call of five and a call of four: every window's first frame, then every window's frame 1, then
    // every window's frame 2.
    for ([2][2]u32{ .{ 0, 5 }, .{ 5, 4 } }) |call| {
        pipe.params = .{
            .rows = call[1],
            .in_dim = width,
            .x_off = table_at,
            .t_off = windows_at,
            .u_off = readings_at,
            .l_off = offsets_at,
            .y_off = rows_at + call[0] * width,
            .timescale_pairs = windows.len,
            .timescale_first_row = call[0],
        };
        pipe.run("timescale_rows", call[1] * width);
    }
    pipe.params = .{ .rows = windows.len, .x_off = goals_at, .t_off = windows_at, .y_off = sped_goals_at };
    pipe.run("timescale_goals", windows.len);
    var rows: [36]f32 = undefined;
    var rows_request: compute_host.Compute(zn_mlp).RangeRequest(.acts) =
        try pipe.requestRange(gpa, .acts, rows_at, rows.len);
    rows_request.wait(&rows);
    var sped_goals: [3 * goal_width]f32 = undefined;
    var goals_request: compute_host.Compute(zn_mlp).RangeRequest(.acts) =
        try pipe.requestRange(gpa, .acts, sped_goals_at, sped_goals.len);
    goals_request.wait(&sped_goals);
    // A velocity v at speed s is s v + (s - 1) offset; a frame halfway between two, where the share is a half, takes
    // the upper frame's contact.
    const expected = [36]f32{
        1, 10, 0, 2, // the data's speed, frame 0: table frame 0
        1, 20, 1, 0.5, // half as fast, frame 0: table frame 1, velocities halved - the second 2, moved by -0.5 x 3
        1.5, 10, 0, 4.5, // one and a half times as fast, frame 0: table frame 0, velocities x 1.5, moved by 0.5 x 3
        2, 20, 1, 4, // the data's speed, frame 1: table frame 1, exactly
        1.5, 25, 1, 1, // half as fast, frame 1: halfway from table frame 1 to 2, (3, 25, 1, 5), slowed
        4.5, 25, 1, 9, // one and a half, frame 1: halfway from table frame 1 to 2, (3, 25, 1, 5), sped
        4, 30, 1, 6, // the data's speed, frame 2: table frame 2
        2, 30, 1, 1.5, // half as fast, frame 2: a whole frame on, table frame 2, slowed
        12, 40, 0, 13.5, // one and a half, frame 2: three frames on, table frame 3, sped
    };
    for (expected, rows, 0..) |expected_number, number, index| {
        try expectApproxEqAbs(expected_number, number, 1.0e-6);
        // The host's reading of the same row, as the trainer's checks use it.
        const batch_row: u32 = @intCast(index / width);
        const window_count: u32 = windows.len;
        const window: character_flow_kit.TimescaledWindow = windows[batch_row % window_count];
        const window_frame: u32 = batch_row / window_count;
        var host_row: [4]f32 = undefined;
        timescaledRowHost(&table, width, window, window_frame, &readings, &velocity_offsets, 0, &host_row);
        try expectApproxEqAbs(host_row[index % width], number, 1.0e-6);
    }
    // The goals at frame 1: at the data's speed, table frame 1's own; half as fast, the nearer of frames 1 and 2 -
    // frame 2's 0.6 twice as far, past the cap, no rise goal, but its state, dance, kept; one and a half times as
    // fast, frame 2's 0.6 at 0.4, and its state.
    const expected_goals = [3 * goal_width]f32{
        0.95, 1, 0, 1, 0,
        0,    0, 0, 0, 1,
        0.4,  1, 0, 0, 1,
    };
    for (expected_goals, sped_goals) |expected_goal, goal| {
        try expectApproxEqAbs(expected_goal, goal, 1.0e-6);
    }
}

test "gpu learn: a pushed window - its first frame partway to its partner, then eased back, travel and contact kept" {
    // The four frames of the speed's test - a number of travel, a place, a contact, a velocity - and three windows of
    // three frames laid window by window, as the chunk autoencoder reads them, a push's spring at 0.5 a frame:
    //   A from frame 0 at the data's speed, pushed half of the way toward frame 3;
    //   B from frame 0 one and a half times as fast, pushed a quarter of the way toward frame 2;
    //   C from frame 1, unpushed - the table's rows themselves.
    // A pushed number at frame k moves by (1 + 0.5 k) e^(-0.5 k) of its push: all of it at the first frame, 0.910 at
    // the second, 0.736 at the third. The travel and the contact never move; a velocity is pushed, then sped.
    const gpa: Allocator = testing_allocator;
    const width: u32 = 4;
    const table = [16]f32{
        1, 10, 0, 2, // frame 0
        2, 20, 1, 4, // frame 1
        4, 30, 1, 6, // frame 2
        8, 40, 0, 8, // frame 3
    };
    const travel: f32 = _f32(@backingInt(zn_mlp.TimescaleColumn.travel));
    const velocity: f32 = _f32(@backingInt(zn_mlp.TimescaleColumn.velocity));
    const interpolated: f32 = _f32(@backingInt(zn_mlp.TimescaleColumn.interpolated));
    const nearest: f32 = _f32(@backingInt(zn_mlp.TimescaleColumn.nearest));
    const readings = [4]f32{ travel, interpolated, nearest, velocity };
    const velocity_offsets = [4]f32{ 0, 0, 0, 3 };
    const windows = [3]character_flow_kit.TimescaledWindow{
        .{ .first_row = 0, .speed = 1, .push_row = 3, .push_share = 0.5 },
        .{ .first_row = 0, .speed = 1.5, .push_row = 2, .push_share = 0.25 },
        .{ .first_row = 1, .speed = 1 },
    };
    const push_rate: f32 = 0.5;
    const window_frames: u32 = 3;
    const table_at: u32 = 0;
    const readings_at: u32 = 16;
    const offsets_at: u32 = 20;
    const windows_at: u32 = 24;
    const rows_at: u32 = 40;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = 128;
    pipe.uploadAt(.acts, table_at, &table);
    pipe.uploadAt(.acts, readings_at, &readings);
    pipe.uploadAt(.acts, offsets_at, &velocity_offsets);
    pipe.uploadAt(.acts, windows_at, character_flow_kit.TimescaledWindow.floatsOf(&windows));
    const frame_rows: u32 = windows.len * window_frames;
    pipe.params = .{
        .rows = frame_rows,
        .in_dim = width,
        .x_off = table_at,
        .t_off = windows_at,
        .u_off = readings_at,
        .l_off = offsets_at,
        .y_off = rows_at,
        .timescale_window_frames = window_frames,
        .timescale_push_rate = push_rate,
    };
    pipe.run("timescale_rows", frame_rows * width);
    var rows: [36]f32 = undefined;
    var rows_request: compute_host.Compute(zn_mlp).RangeRequest(.acts) =
        try pipe.requestRange(gpa, .acts, rows_at, rows.len);
    rows_request.wait(&rows);
    const expected = [36]f32{
        1, 25, 0, 5, // A, frame 0: frame 0 and half its way to frame 3, (7, 30, 0, 6), but for the travel and contact
        2, 33.64694, 1, 6.729388, // A, frame 1: frame 1, and 0.910 of the half way
        4, 41.036383, 1, 8.207277, // A, frame 2: frame 2, and 0.736 of it
        1.5, 15, 0, 6, // B, frame 0: frame 0 and a quarter of its way to frame 2, (3, 20, 1, 4), sped
        4.5, 29.54898, 1, 10.364694, // B, frame 1: halfway from frame 1 to 2, (3, 25, 1, 5), pushed, sped
        12, 43.678794, 0, 14.603638, // B, frame 2: frame 3, pushed, sped
        2, 20, 1, 4, // C: the table's frames 1 to 3, as they are
        4, 30, 1, 6,
        8, 40, 0, 8,
    };
    for (expected, rows, 0..) |expected_number, number, index| {
        try expectApproxEqAbs(expected_number, number, 1.0e-5);
        const frame_row: usize = index / width;
        const window: character_flow_kit.TimescaledWindow = windows[frame_row / window_frames];
        const window_frame: u32 = @intCast(frame_row % window_frames);
        var host_row: [4]f32 = undefined;
        timescaledRowHost(&table, width, window, window_frame, &readings, &velocity_offsets, push_rate, &host_row);
        try expectApproxEqAbs(host_row[index % width], number, 1.0e-5);
    }
}

/// A CHUNK's FRAME REBUILT ON THE HOST, as `chunk_autoencoder_gradient` rebuilds it: frame `frame` of a window's row
/// ([x_0 | x_1 .. x_C], `width` numbers a frame), number `column`, from the decoder's changes for the chunk (`changes`,
/// C frames of `width`) - x_0 itself at frame 0, x_0 + s d_k after it.
fn chunkFrameRebuiltHost(
    window_row: []const f32,
    changes: []const f32,
    spread: f32,
    width: usize,
    frame: usize,
    column: usize,
) f32 {
    const first_value: f32 = window_row[column];
    if (frame == 0) {
        return first_value;
    }
    return first_value + spread * changes[(frame - 1) * width + column];
}

test "gpu learn: a rollout's chunks and room - the start given, every chunk whole, none for a rollout of none" {
    // Twenty frames in chunks of six (`rolloutChunks`' worked example): nineteen after the start, four chunks, a room
    // of twenty-five. A start alone needs no chunk; one frame past it, a whole chunk; a flow only trained, no room.
    try expectEqual(@as(u32, 4), character_flow_kit.rolloutChunks(20, 6));
    try expectEqual(@as(u32, 25), character_flow_kit.rolloutRoomFrames(20, 6));
    try expectEqual(@as(u32, 0), character_flow_kit.rolloutChunks(1, 6));
    try expectEqual(@as(u32, 1), character_flow_kit.rolloutRoomFrames(1, 6));
    try expectEqual(@as(u32, 1), character_flow_kit.rolloutChunks(2, 6));
    try expectEqual(@as(u32, 7), character_flow_kit.rolloutRoomFrames(2, 6));
    try expectEqual(@as(u32, 0), character_flow_kit.rolloutChunks(0, 6));
    try expectEqual(@as(u32, 0), character_flow_kit.rolloutRoomFrames(0, 6));
    // A chunk of one frame - the reference's - rolls out frame by frame: the room is the frames asked.
    try expectEqual(@as(u32, 19), character_flow_kit.rolloutChunks(20, 1));
    try expectEqual(@as(u32, 20), character_flow_kit.rolloutRoomFrames(20, 1));
}

test "gpu learn: the chunk code's kernels - windows row by row, the chunk's losses, the code's flow, a chunk decoded" {
    // Each chunk-code kernel on the twin against the host's arithmetic, on hand-made numbers: five frames of three
    // numbers (a velocity, a place, a contact) and two windows of a frame and a chunk of two after it - from frame 0
    // at the data's speed, from frame 1 half as fast.
    //   1. The windows' rows, window by window (`timescale_rows`): each frame against the host's reading.
    //   2. The chunk autoencoder's losses for arbitrary decoder outputs (`chunk_autoencoder_gradient`): each frame
    //      rebuilt as x_0 + s d_k, the gradient and each number's share of the loss against the host's.
    //   3. The code's gradient (`chunk_code_gradient`): the decoder's input gradient's code columns, the L1 added.
    //   4. The flow's training rows for codes of two numbers after a frame of three (`code_flow_rows`): path, noised
    //      condition, goal, time and target against the host's reading of the same draws.
    //   5. A sample begun (`code_sample_begin`) and one Euler step (`flow_sample_step`), the time in its column past
    //      the frame.
    //   6. The decoder's inputs, the code clipped and un-normalised (`chunk_decoder_inputs`), and a chunk decoded into
    //      the rollouts' room, each frame clipped into the pose's own range (`chunk_decode_frames`, robotgpu_plan.md
    //      K3) - a range these numbers leave below and above, both, and keep others inside.
    //   7. The pipe cleared for a job after this one (`kit_mlp.clearBuffers`).
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const width: u32 = 3;
    const chunk_frames: u32 = 2;
    const window_count: u32 = 2;
    const window_frames: u32 = chunk_frames + 1;
    const window_width: u32 = window_frames * width;
    const chunk_width: u32 = chunk_frames * width;
    const code_width: u32 = 2;
    const goal_width: u32 = zn_mlp.flow_goal_width;
    const table = [15]f32{
        1.0, 0.5, 0, // frame 0
        2.0, 0.7, 1, // frame 1
        3.0, 0.4, 1, // frame 2
        5.0, 0.1, 0, // frame 3
        8.0, 0.3, 0, // frame 4
    };
    const velocity: f32 = _f32(@backingInt(zn_mlp.TimescaleColumn.velocity));
    const interpolated: f32 = _f32(@backingInt(zn_mlp.TimescaleColumn.interpolated));
    const nearest: f32 = _f32(@backingInt(zn_mlp.TimescaleColumn.nearest));
    const readings = [3]f32{ velocity, interpolated, nearest };
    const velocity_offsets = [3]f32{ 0.5, 0, 0 };
    const windows = [2]character_flow_kit.TimescaledWindow{
        .{ .first_row = 0, .speed = 1 },
        .{ .first_row = 1, .speed = 0.5 },
    };
    const spreads = [3]f32{ 0.5, 2, 1 };
    const weights = [3]f32{ 1, 0.25, 3 };
    // The decoder's outputs: each window's two frames' changes, in the spreads' units.
    const decoded = [12]f32{ 0.4, -0.2, 0.9, 1.6, 0.1, 0.3, -0.5, 0.05, 0.7, 0.2, -0.3, 1.1 };
    // The decoder's inputs' gradient, [x_0 | code] a row, and the codes the encoder wrote.
    const decoder_input_gradient = [10]f32{ 0.1, 0.2, 0.3, -0.04, 0.06, 0.5, 0.6, 0.7, 0.02, -0.08 };
    const codes = [4]f32{ 0.3, -0.7, 0, 1.2 };
    const code_spreads = [2]f32{ 0.8, 1.3 };
    // Each window's goal: a rise half the cap away and normal; none, and dance (KL1).
    const row_goals = [2 * zn_mlp.flow_goal_width]f32{ 0.5, 1, 1, 0, 0, 0, 0, 0, 0, 1 };
    const sample_noise = [4]f32{ 0.2, -1.1, 0.9, 0.4 };
    // The network's velocities for the Euler step, a code's two numbers a rollout.
    const sample_velocities = [4]f32{ 0.5, -0.25, 1, 2 };
    const code_bounds = [4]f32{ -1, -0.5, 1, 0.5 };
    const code_scales = [2]f32{ 2, 3 };
    const code_offsets = [2]f32{ 0.1, -0.2 };
    // The pose's own range, each number's lowest then its highest: the decoded frames leave it on both sides.
    const pose_bounds = [6]f32{ 0.6, 0.2, 0, 1.5, 0.75, 1 };
    var layout: kit_mlp.KitLayout = .{};
    const table_at: u32 = layout.reserveActs(table.len);
    const readings_at: u32 = layout.reserveActs(width);
    const offsets_at: u32 = layout.reserveActs(width);
    const windows_at: u32 = layout.reserveActs(window_count * zn_mlp.timescale_window_floats);
    const window_rows_at: u32 = layout.reserveActs(window_count * window_width);
    const spreads_at: u32 = layout.reserveActs(width);
    const weights_at: u32 = layout.reserveActs(width);
    const decoded_at: u32 = layout.reserveActs(window_count * chunk_width);
    const codes_at: u32 = layout.reserveActs(window_count * code_width);
    const code_spreads_at: u32 = layout.reserveActs(code_width);
    const goals_at: u32 = layout.reserveActs(window_count * goal_width);
    const stride: u32 = code_width + width + goal_width + 1;
    const input_rows_at: u32 = layout.reserveActs(window_count * stride);
    const noise_at: u32 = layout.reserveActs(window_count * code_width);
    const points_at: u32 = layout.reserveActs(window_count * code_width);
    const velocities_at: u32 = layout.reserveActs(window_count * code_width);
    const bounds_at: u32 = layout.reserveActs(2 * code_width);
    const code_scales_at: u32 = layout.reserveActs(code_width);
    const code_offsets_at: u32 = layout.reserveActs(code_width);
    const decoder_inputs_at: u32 = layout.reserveActs(window_count * (width + code_width));
    const room_at: u32 = layout.reserveActs(chunk_frames * window_count * width);
    const pose_bounds_at: u32 = layout.reserveActs(2 * width);
    // The rollouts' frames before, packed rows: here each window's first frame.
    const before_rows_at: u32 = layout.reserveActs(window_count * width);
    const chunk_gradient_at: u32 = layout.reserveDacts(window_count * chunk_width);
    const chunk_terms_at: u32 = layout.reserveDacts(window_count * chunk_width);
    const input_gradient_at: u32 = layout.reserveDacts(window_count * (width + code_width));
    const code_gradient_at: u32 = layout.reserveDacts(window_count * code_width);
    const code_terms_at: u32 = layout.reserveDacts(window_count * code_width);
    const targets_at: u32 = layout.reserveDacts(window_count * code_width);
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    @memcpy(host_acts[table_at..][0..table.len], &table);
    @memcpy(host_acts[readings_at..][0..width], &readings);
    @memcpy(host_acts[offsets_at..][0..width], &velocity_offsets);
    const window_floats: []const f32 = character_flow_kit.TimescaledWindow.floatsOf(&windows);
    @memcpy(host_acts[windows_at..][0..window_floats.len], window_floats);
    @memcpy(host_acts[spreads_at..][0..width], &spreads);
    @memcpy(host_acts[weights_at..][0..width], &weights);
    @memcpy(host_acts[decoded_at..][0..decoded.len], &decoded);
    @memcpy(host_acts[codes_at..][0..codes.len], &codes);
    @memcpy(host_acts[code_spreads_at..][0..code_width], &code_spreads);
    @memcpy(host_acts[goals_at..][0..row_goals.len], &row_goals);
    @memcpy(host_acts[noise_at..][0..sample_noise.len], &sample_noise);
    @memcpy(host_acts[bounds_at..][0..code_bounds.len], &code_bounds);
    @memcpy(host_acts[code_scales_at..][0..code_width], &code_scales);
    @memcpy(host_acts[code_offsets_at..][0..code_width], &code_offsets);
    @memcpy(host_acts[pose_bounds_at..][0..pose_bounds.len], &pose_bounds);
    @memcpy(host_acts[velocities_at..][0..sample_velocities.len], &sample_velocities);
    var before_rows: [6]f32 = undefined;
    for (windows, 0..) |window, window_index| {
        const before_row: []f32 = before_rows[window_index * width ..][0..width];
        timescaledRowHost(&table, width, window, 0, &readings, &velocity_offsets, 0, before_row);
    }
    @memcpy(host_acts[before_rows_at..][0..before_rows.len], &before_rows);
    pipe.upload(.acts, host_acts);
    const host_dacts: []f32 = try arena.alloc(f32, layout.dacts_floats);
    @memset(host_dacts, 0);
    @memcpy(host_dacts[input_gradient_at..][0..decoder_input_gradient.len], &decoder_input_gradient);
    pipe.upload(.dacts, host_dacts);
    // THE WINDOWS, ROW BY ROW: each window's three frames one wide row.
    pipe.params = .{
        .rows = window_count * window_frames,
        .in_dim = width,
        .x_off = table_at,
        .t_off = windows_at,
        .u_off = readings_at,
        .l_off = offsets_at,
        .y_off = window_rows_at,
        .timescale_pairs = window_count,
        .timescale_window_frames = window_frames,
    };
    pipe.run("timescale_rows", window_count * window_frames * width);
    // THE CHUNK's LOSSES, THE CODE's GRADIENT.
    const value_weight: f32 = 3;
    const change_weight: f32 = 15;
    pipe.params = .{
        .rows = window_count,
        .in_dim = width,
        .x_off = window_rows_at,
        .z_off = decoded_at,
        .l_off = spreads_at,
        .u_off = weights_at,
        .dx_off = chunk_gradient_at,
        .dy_off = chunk_terms_at,
        .autoencoder_value_weight = value_weight,
        .autoencoder_change_weight = change_weight,
        .flow_chunk_frames = chunk_frames,
    };
    pipe.run("chunk_autoencoder_gradient", window_count * chunk_width);
    const code_weight: f32 = 0.01;
    pipe.params = .{
        .rows = window_count,
        .in_dim = code_width,
        .x_off = codes_at,
        .dy_off = input_gradient_at,
        .dx_off = code_gradient_at,
        .stride = width + code_width,
        .col = width,
        .autoencoder_value_weight = code_weight,
        .code_terms_off = code_terms_at,
    };
    pipe.run("chunk_code_gradient", window_count * code_width);
    const acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    const window_rows: []const f32 = acts[window_rows_at..][0 .. window_count * window_width];
    var host_row: [3]f32 = undefined;
    for (windows, 0..) |window, window_index| {
        for (0..window_frames) |frame| {
            timescaledRowHost(&table, width, window, @intCast(frame), &readings, &velocity_offsets, 0, &host_row);
            const row: []const f32 = window_rows[window_index * window_width + frame * width ..][0..width];
            for (host_row, row) |host_number, number| {
                try expectApproxEqAbs(host_number, number, 1.0e-6);
            }
        }
    }
    const value_count: f32 = _f32(window_count * chunk_width);
    for (0..window_count) |window| {
        const window_row: []const f32 = window_rows[window * window_width ..][0..window_width];
        for (0..chunk_frames) |chunk_frame| {
            for (0..width) |column| {
                const changes: []const f32 = decoded[window * chunk_width ..][0..chunk_width];
                const spread: f32 = spreads[column];
                const frame: usize = chunk_frame + 1;
                const value: f32 = window_row[frame * width + column];
                const value_before: f32 = window_row[chunk_frame * width + column];
                const made: f32 = chunkFrameRebuiltHost(window_row, changes, spread, width, frame, column);
                const made_before: f32 = chunkFrameRebuiltHost(window_row, changes, spread, width, chunk_frame, column);
                const value_error: f32 = made - value;
                const change_error: f32 = (made - made_before) - (value - value_before);
                var change_slope: f32 = slopeOfAbs(change_error);
                if (frame < chunk_frames) {
                    const value_after: f32 = window_row[(frame + 1) * width + column];
                    const frame_after: usize = frame + 1;
                    const made_after: f32 =
                        chunkFrameRebuiltHost(window_row, changes, spread, width, frame_after, column);
                    change_slope -= slopeOfAbs((made_after - made) - (value_after - value));
                }
                const weight: f32 = weights[column];
                const slope: f32 = value_weight * weight * slopeOfAbs(value_error) / value_count +
                    change_weight * weight * change_slope / value_count;
                const term: f32 = value_weight * weight * @abs(value_error) / value_count +
                    change_weight * weight * @abs(change_error) / value_count;
                const index: usize = window * chunk_width + chunk_frame * width + column;
                try expectApproxEqAbs(spread * slope, dacts[chunk_gradient_at + index], 1.0e-5);
                try expectApproxEqAbs(term, dacts[chunk_terms_at + index], 1.0e-5);
            }
        }
        for (0..code_width) |column| {
            const code: f32 = codes[window * code_width + column];
            const code_count: f32 = _f32(window_count * code_width);
            const upstream: f32 = decoder_input_gradient[window * (width + code_width) + width + column];
            const expected: f32 = upstream + code_weight * slopeOfAbs(code) / code_count;
            const index: usize = window * code_width + column;
            try expectApproxEqAbs(expected, dacts[code_gradient_at + index], 1.0e-6);
            try expectApproxEqAbs(code_weight * @abs(code) / code_count, dacts[code_terms_at + index], 1.0e-6);
        }
    }
    // THE FLOW OVER CODES: its training rows, its targets.
    const seed: u32 = 23;
    const sigma: f32 = 0.5;
    pipe.params = .{
        .rows = window_count,
        .in_dim = code_width,
        .x_off = codes_at,
        .z_off = window_rows_at,
        .count = window_width,
        .l_off = code_spreads_at,
        .u_off = spreads_at,
        .y_off = input_rows_at,
        .stride = stride,
        .dx_off = targets_at,
        .lat_sigma = sigma,
        .lat_seed = seed,
        .flow_goal_off = goals_at,
        .flow_path_scaling = 1,
        .flow_condition_width = width,
    };
    pipe.run("code_flow_rows", window_count * (code_width + width));
    const row_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const row_dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    const source_seed: u32 = zn_mlp.latStepSeed(seed, 0);
    const time_seed: u32 = zn_mlp.latStepSeed(seed, 1);
    const share_seed: u32 = zn_mlp.latStepSeed(seed, 2);
    const condition_seed: u32 = zn_mlp.latStepSeed(seed, 3);
    for (0..window_count) |row| {
        const row_index: u32 = @intCast(row);
        const time: f32 = zn_mlp.latUniform(time_seed, row_index);
        const rest: f32 = 1 - time;
        const path_scale: f32 = 1 / @sqrt(time * time + rest * rest);
        const share: f32 = sigma * zn_mlp.latUniform(share_seed, row_index);
        const row_at: usize = input_rows_at + row * stride;
        for (0..code_width) |column| {
            const column_index: u32 = @intCast(column);
            const source: f32 = code_spreads[column] * zn_mlp.latGaussian(source_seed, row_index, column_index);
            const code: f32 = codes[row * code_width + column];
            const path_point: f32 = (1 - time) * source + time * code;
            try expectApproxEqAbs(path_scale * path_point, row_acts[row_at + column], 1.0e-5);
            try expectApproxEqAbs(code - source, row_dacts[targets_at + row * code_width + column], 1.0e-5);
        }
        for (0..width) |column| {
            const column_index: u32 = @intCast(column);
            const noise: f32 = spreads[column] * zn_mlp.latGaussian(condition_seed, row_index, column_index);
            const first_value: f32 = window_rows[row * window_width + column];
            const condition_at: usize = row_at + code_width + column;
            try expectApproxEqAbs(first_value + share * noise, row_acts[condition_at], 1.0e-5);
        }
        for (0..goal_width) |goal_column| {
            const goal: f32 = row_goals[row * goal_width + goal_column];
            try expectEqual(goal, row_acts[row_at + code_width + width + goal_column]);
        }
        try expectEqual(time, row_acts[row_at + code_width + width + goal_width]);
    }
    // ITS SAMPLE BEGUN from the windows' first frames as the rollouts' frames before, one Euler step, the decoder's
    // inputs, and the chunk decoded into the room.
    pipe.params = .{
        .rows = window_count,
        .in_dim = code_width,
        .x_off = noise_at,
        .z_off = before_rows_at,
        .u_off = points_at,
        .l_off = code_spreads_at,
        .y_off = input_rows_at,
        .stride = stride,
        .flow_time = 0,
        .flow_goal_off = goals_at,
        .flow_goal_elapsed = 0.1,
        .flow_path_scaling = 1,
        .flow_condition_width = width,
    };
    pipe.run("code_sample_begin", window_count * (code_width + width));
    const step_share: f32 = 0.25;
    pipe.params = .{
        .rows = window_count,
        .in_dim = code_width,
        .y_off = input_rows_at,
        .stride = stride,
        .z_off = velocities_at,
        .u_off = points_at,
        .l_off = code_spreads_at,
        .flow_step = step_share,
        .flow_time = step_share,
        .flow_path_scaling = 1,
        .flow_condition_width = width,
    };
    pipe.run("flow_sample_step", window_count * code_width);
    pipe.params = .{
        .rows = window_count,
        .in_dim = code_width,
        .z_off = before_rows_at,
        .u_off = points_at,
        .l_off = bounds_at,
        .x_off = code_scales_at,
        .t_off = code_offsets_at,
        .y_off = decoder_inputs_at,
        .flow_condition_width = width,
    };
    pipe.run("chunk_decoder_inputs", window_count * (width + code_width));
    pipe.params = .{
        .rows = window_count,
        .in_dim = width,
        .x_off = decoded_at,
        .z_off = before_rows_at,
        .l_off = spreads_at,
        .t_off = pose_bounds_at,
        .u_off = room_at,
        .flow_chunk_frames = chunk_frames,
    };
    pipe.run("chunk_decode_frames", window_count * chunk_width);
    const sampled: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const step_rest: f32 = 1 - step_share;
    const scale_after_step: f32 = 1 / @sqrt(step_share * step_share + step_rest * step_rest);
    var clipped_below: u32 = 0;
    var clipped_above: u32 = 0;
    for (0..window_count) |row| {
        const row_at: usize = input_rows_at + row * stride;
        for (0..code_width) |column| {
            const index: usize = row * code_width + column;
            const point: f32 = code_spreads[column] * sample_noise[index] +
                step_share * code_spreads[column] * sample_velocities[index];
            try expectApproxEqAbs(point, sampled[points_at + index], 1.0e-5);
            try expectApproxEqAbs(scale_after_step * point, sampled[row_at + column], 1.0e-5);
            const lowest: f32 = code_bounds[column];
            const highest: f32 = code_bounds[code_width + column];
            const code: f32 = clamp(point, lowest, highest) * code_scales[column] + code_offsets[column];
            const input_at: usize = decoder_inputs_at + row * (width + code_width) + width + column;
            try expectApproxEqAbs(code, sampled[input_at], 1.0e-5);
        }
        for (0..width) |column| {
            const before: f32 = before_rows[row * width + column];
            try expectEqual(before, sampled[row_at + code_width + column]);
            try expectEqual(before, sampled[decoder_inputs_at + row * (width + code_width) + column]);
            const pose_lowest: f32 = pose_bounds[column];
            const pose_highest: f32 = pose_bounds[width + column];
            for (0..chunk_frames) |chunk_frame| {
                const change: f32 = spreads[column] * decoded[row * chunk_width + chunk_frame * width + column];
                const decoded_value: f32 = before + change;
                const room_index: usize = room_at + (chunk_frame * window_count + row) * width + column;
                try expectApproxEqAbs(clamp(decoded_value, pose_lowest, pose_highest), sampled[room_index], 1.0e-5);
                clipped_below += @intFromBool(decoded_value < pose_lowest);
                clipped_above += @intFromBool(decoded_value > pose_highest);
            }
        }
        // The goal counted down a tenth of the cap, the mask kept; the time where a code's row has it, after the step.
        const countdown: f32 = @max(row_goals[row * goal_width] - 0.1, 0) * row_goals[row * goal_width + 1];
        try expectApproxEqAbs(countdown, sampled[row_at + code_width + width], 1.0e-6);
        try expectEqual(row_goals[row * goal_width + 1], sampled[row_at + code_width + width + 1]);
        // The state asked, carried as it is (KL1, `copyFlowGoalState`).
        for (zn_mlp.flow_goal_state_column..goal_width) |state_column| {
            const asked: f32 = row_goals[row * goal_width + state_column];
            try expectEqual(asked, sampled[row_at + code_width + width + state_column]);
        }
        try expectEqual(step_share, sampled[row_at + code_width + width + goal_width]);
    }
    // The clip met on both sides, and numbers it leaves as they were decoded.
    const both_sides_met: bool = clipped_below > 0 and clipped_above > 0;
    const some_left_inside: bool = clipped_below + clipped_above < window_count * chunk_width;
    try expect(both_sides_met and some_left_inside);
    // THE PIPE CLEARED for a job after this one: the activations, their gradients and a parameter's five buffers zero
    // again, as a fresh device hands them over.
    pipe.uploadAt(.params, 0, &[3]f32{ 1, 2, 3 });
    pipe.uploadAt(.adam_m, 0, &[3]f32{ 4, 5, 6 });
    kit_mlp.clearBuffers(zn_mlp, &pipe);
    const cleared_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const cleared_dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    const cleared_params: []const f32 = pipe.readLatest(.params) orelse return error.NoReadback;
    const cleared_moments: []const f32 = pipe.readLatest(.adam_m) orelse return error.NoReadback;
    for (cleared_acts[0..layout.acts_floats]) |number| {
        try expectEqual(0, number);
    }
    for (cleared_dacts[0..layout.dacts_floats]) |number| {
        try expectEqual(0, number);
    }
    for (cleared_params[0..3], cleared_moments[0..3]) |parameter, moment| {
        try expectEqual(0, parameter);
        try expectEqual(0, moment);
    }
}

/// The path scale at time `time` with the path scaled (`zn_mlp.flowPathScale`): 1 / sqrt(t^2 + (1 - t)^2).
fn pathScaleAt(time: f32) f32 {
    const rest: f32 = 1 - time;
    return 1 / @sqrt(time * time + rest * rest);
}

/// The path scale at `time` in f64 (`pathScaleAt`), for a difference taken across a small step of time.
fn pathScaleAt64(time: f64) f64 {
    const rest: f64 = 1 - time;
    return 1 / @sqrt(time * time + rest * rest);
}

/// A number clipped to four of its spreads either way (`zn_mlp.shortcutClip`).
fn shortcutClipHost(value: f32, spread: f32) f32 {
    return clamp(value, -4 * spread, 4 * spread);
}

test "gpu learn: a code written by hand - its sums and lengths as it writes them itself, a chunk of it given back" {
    // Sixty frames of numbers drawn at random, of a body of five bones, on the twin. The code holds the first twenty
    // of a frame's numbers, every other one by its changes, with as many cosines as a chunk has frames, eight: of those
    // numbers it loses nothing.
    //   1. The codes of ten windows are what the code writes of them on the host, its two lengths too.
    //   2. A chunk's fifth frame, given back by the layer that reads a code, is the table's own for those numbers; the
    //      others stay as they were at the chunk's first frame.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var generator: Random.DefaultPrng = .init(17);
    const random: Random = generator.random();
    const pose_layout: character_flow.PoseLayout = .{ .bone_count = 5 };
    const pose_width: usize = pose_layout.width();
    const frame_count: usize = 60;
    const frames: []f32 = try arena.alloc(f32, frame_count * pose_width);
    for (frames) |*number| {
        number.* = random.floatNorm(f32);
    }
    const made_up: []f32 = try arena.alloc(f32, 4 * pose_width);
    for (made_up) |*number| {
        number.* = 0.5 + random.float(f32);
    }
    const lowest: []f32 = try arena.alloc(f32, pose_width);
    @memset(lowest, -10);
    const highest: []f32 = try arena.alloc(f32, pose_width);
    @memset(highest, 10);
    const statistics: character_flow.PoseStatistics = .{
        .layout = pose_layout,
        .frame_seconds = robot_imaginer.frame_seconds,
        .offsets = made_up[0..pose_width],
        .scales = made_up[pose_width..][0..pose_width],
        .spreads = made_up[2 * pose_width ..][0..pose_width],
        .lowest = lowest,
        .highest = highest,
        .reference_positions = try arena.dupe(Vec, &@as([5]Vec, @splat(splat(0.5)))),
    };

    const chunk_frames: usize = 8;
    const column_count: usize = 20;
    var rows: [column_count * chunk_frames]motion_code.Row = undefined;
    for (&rows, 0..) |*row, index| {
        const column: u32 = @intCast(index / chunk_frames);
        row.* = .{
            .column = column,
            .cosine = @intCast(index % chunk_frames),
            .reading = if (column % 2 == 0) .change else .value,
            .metres = 0.5 + 0.1 * _f32(column),
            .size = motion_code.Row.no_size,
        };
    }
    const sizes = [2]motion_code.Size{ .{ .first = 0, .count = 12 }, .{ .first = 12, .count = 20 } };
    var code: motion_code.MotionCode = try .ofRows(gpa, chunk_frames, &rows, &sizes);
    defer code.deinit();
    const start_count: u32 = 10;
    const ChunkAutoencoder: type = character_flow_kit.ChunkAutoencoder(zn_mlp);
    const plain: character_flow_kit.ChunkCodeSettings = .{ .batch_windows = 4 };
    var layout: kit_mlp.KitLayout = .{};
    var autoencoder: ChunkAutoencoder = try .initWithSpareRows(
        arena,
        &layout,
        frame_count,
        start_count,
        @intCast(pose_width),
        plain.ofCode(code),
    );
    try layout.checkFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    try autoencoder.upload(gpa, &pipe, frames, statistics, made_up[3 * pose_width ..]);
    try autoencoder.uploadByHand(gpa, &pipe, code, statistics);
    // 1
    var first_rows: [start_count]u32 = undefined;
    for (&first_rows, 0..) |*first_row, start| {
        first_row.* = @intCast(1 + 5 * start);
    }
    const code_width: usize = code.width();
    const codes: []f32 = try arena.alloc(f32, start_count * code_width);
    try autoencoder.encodeWindows(gpa, &pipe, &first_rows, codes);
    const written: []f32 = try arena.alloc(f32, code_width);
    var codes_off: f32 = 0;
    for (first_rows, 0..) |first_row, start| {
        const window: []const f32 = frames[first_row * pose_width ..][0 .. (chunk_frames + 1) * pose_width];
        code.write(statistics, window, written);
        for (written, codes[start * code_width ..][0..code_width]) |on_the_host, on_the_device| {
            codes_off = @max(codes_off, @abs(on_the_host - on_the_device));
        }
    }
    // 2
    const frame: u32 = 5;
    try autoencoder.rebuildSpareRows(gpa, &pipe, frames, statistics, &first_rows, frame);
    const given_back: []f32 = try arena.alloc(f32, start_count * pose_width);
    const spare_rows_at: u32 = @intCast(autoencoder.frames_at + frames.len);
    var request: compute_host.Compute(zn_mlp).RangeRequest(.acts) =
        try pipe.requestRange(gpa, .acts, spare_rows_at, @intCast(given_back.len));
    request.wait(given_back);
    var frames_off: f32 = 0;
    for (first_rows, 0..) |first_row, start| {
        for (given_back[start * pose_width ..][0..pose_width], 0..) |number, column| {
            const was: f32 = frames[first_row * pose_width + column];
            const becomes: f32 = frames[(first_row + frame) * pose_width + column];
            const is_in_the_code: bool = column < column_count;
            frames_off = @max(frames_off, @abs(number - if (is_in_the_code) becomes else was));
        }
    }
    report.print("\n  a code's numbers {e:.1} apart, a frame's {e:.1}\n", .{ codes_off, frames_off });
    try expect(codes_off < 1.0e-5);
    try expect(frames_off < 1.0e-5);
}

/// The square of the error that a flow over codes learns from, of one number of a row: what the network answers times
/// the number's spread, `answer`, against what it should. A clean code answered sharply is judged by the velocity that
/// it stands for, from the point `point` on the line from the noise `source` to the code `code` at time `time`.
fn codeFlowErrorHost(
    answers: zn_mlp.FlowAnswer,
    answer: f64,
    point: f64,
    source: f64,
    code: f64,
    time: f64,
) f64 {
    const wrong: f64 = switch (answers) {
        .velocity => answer - (code - source),
        .clean => answer - code,
        .clean_sharp => (answer - point) / (1 - time) - (code - source),
    };
    return wrong * wrong;
}

test "gpu learn: what a flow over codes answers - a velocity or the code, plainly or sharply, read at one size or not" {
    // The kernels on the twin, for each answer and both ways to read, on hand-made numbers: four rows of a code of
    // three numbers, the last of which never changes, after a frame of two.
    //   1. What a row reads and is to answer (`code_flow_rows`): the point at its time on the line from a noise to the
    //      code, times the path's scale - and by its spread, where every number is read at one size; the code less the
    //      noise, or the code. A sharp answer's times are the logit-normal's.
    //   2. The gradient (`flow_reference_gradient`) against the loss's central differences, the sharp loss said as the
    //      velocity's; and nearer to the end than a twentieth, no sharper than there.
    //   3. A network that is always right goes by the line from its noise to the code, and ends on it
    //      (`code_sample_begin`, `flow_sample_step`).
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const row_count: u32 = 4;
    const code_width: u32 = 3;
    const width: u32 = 2;
    const goal_width: u32 = zn_mlp.flow_goal_width;
    const stride: u32 = code_width + width + goal_width + 1;
    const time_column: u32 = stride - 1;
    const codes = [row_count * code_width]f32{ 0.3, -0.07, 0, -1.2, 0.02, 0, 0.6, 0.05, 0, 0.1, -0.01, 0 };
    const spreads = [code_width]f32{ 0.8, 0.05, 0 };
    const noise = [row_count * code_width]f32{ 0.2, -1.1, 0.9, 0.4, -0.6, 1.4, -0.3, 0.7, 0.2, 1.9, 0.5, -0.8 };
    // What an untaught network answers.
    const outputs = [row_count * code_width]f32{ 0.5, -0.25, 0.4, 1, 2, -0.3, -0.7, 0.1, 0.6, 0.9, -1.3, 0.2 };
    var layout: kit_mlp.KitLayout = .{};
    const codes_at: u32 = layout.reserveActs(codes.len);
    const window_rows_at: u32 = layout.reserveActs(row_count * width);
    const frame_spreads_at: u32 = layout.reserveActs(width);
    const spreads_at: u32 = layout.reserveActs(code_width);
    const goals_at: u32 = layout.reserveActs(row_count * goal_width);
    const rows_at: u32 = layout.reserveActs(row_count * stride);
    const noise_at: u32 = layout.reserveActs(noise.len);
    const points_at: u32 = layout.reserveActs(noise.len);
    const outputs_at: u32 = layout.reserveActs(outputs.len);
    const targets_at: u32 = layout.reserveDacts(codes.len);
    const gradient_at: u32 = layout.reserveDacts(codes.len);
    try layout.checkFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    @memcpy(host_acts[codes_at..][0..codes.len], &codes);
    @memcpy(host_acts[spreads_at..][0..spreads.len], &spreads);
    @memcpy(host_acts[noise_at..][0..noise.len], &noise);
    pipe.upload(.acts, host_acts);
    const seed: u32 = 31;
    const source_seed: u32 = zn_mlp.latStepSeed(seed, 0);
    const time_seed: u32 = zn_mlp.latStepSeed(seed, 1);
    const location: f32 = -0.8;
    const scale: f32 = 0.7;
    for (std.enums.values(zn_mlp.FlowAnswer)) |answers| {
        for ([_]bool{ false, true }) |unit_inputs| {
            var form: zn_mlp.Params = .{
                .rows = row_count,
                .in_dim = code_width,
                .y_off = rows_at,
                .stride = stride,
                .l_off = spreads_at,
                .flow_condition_width = width,
                .flow_path_scaling = 1,
                .flow_answer = @backingInt(answers),
                .flow_unit_inputs = @intFromBool(unit_inputs),
                .flow_mean_time_location = location,
                .flow_mean_time_scale = scale,
            };
            const read_times = [code_width]f32{
                if (unit_inputs) 1 / spreads[0] else 1,
                if (unit_inputs) 1 / spreads[1] else 1,
                1,
            };
            // 1
            pipe.params = form;
            pipe.params.x_off = codes_at;
            pipe.params.z_off = window_rows_at;
            pipe.params.count = width;
            pipe.params.u_off = frame_spreads_at;
            pipe.params.dx_off = targets_at;
            pipe.params.lat_seed = seed;
            pipe.params.flow_goal_off = goals_at;
            pipe.run("code_flow_rows", row_count * (code_width + width));
            const row_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
            const row_dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
            var times: [row_count]f32 = undefined;
            var sources: [codes.len]f32 = undefined;
            for (&times, 0..) |*time, row| {
                const row_index: u32 = @intCast(row);
                const logit: f32 = location + scale * zn_mlp.latGaussian(time_seed, row_index, 0);
                const is_sharp: bool = answers == .clean_sharp;
                time.* = if (is_sharp) zm.sigmoid(logit) else zn_mlp.latUniform(time_seed, row_index);
                const row_at: usize = rows_at + row * stride;
                try expectApproxEqAbs(time.*, row_acts[row_at + time_column], 1.0e-6);
                for (0..code_width) |column| {
                    const at: usize = row * code_width + column;
                    const code: f32 = codes[at];
                    const source: f32 = spreads[column] * zn_mlp.latGaussian(source_seed, row_index, @intCast(column));
                    sources[at] = source;
                    const point: f32 = source + time.* * (code - source);
                    const reads: f32 = pathScaleAt(time.*) * point * read_times[column];
                    try expectApproxEqAbs(reads, row_acts[row_at + column], 1.0e-5);
                    const to_answer: f32 = if (answers == .velocity) code - source else code;
                    try expectApproxEqAbs(to_answer, row_dacts[targets_at + at], 1.0e-6);
                }
            }
            // 2
            pipe.uploadAt(.acts, outputs_at, &outputs);
            pipe.params = form;
            pipe.params.x_off = outputs_at;
            pipe.params.dy_off = targets_at;
            pipe.params.dx_off = gradient_at;
            pipe.run("flow_reference_gradient", row_count * code_width);
            const gradients: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
            for (outputs, 0..) |output, at| {
                const row: usize = at / code_width;
                const spread: f64 = spreads[at % code_width];
                const time: f64 = times[row];
                try expect(time < 0.95);
                const source: f64 = sources[at];
                const code: f64 = codes[at];
                const point: f64 = source + time * (code - source);
                const step: f64 = 1.0e-4;
                const above: f64 = spread * (output + step);
                const below: f64 = spread * (output - step);
                const error_above: f64 = codeFlowErrorHost(answers, above, point, source, code, time);
                const error_below: f64 = codeFlowErrorHost(answers, below, point, source, code, time);
                const slope: f64 = (error_above - error_below) / (2 * step * _f64(outputs.len));
                const expected: f32 = @floatCast(slope);
                try expectApproxEqAbs(expected, gradients[gradient_at + at], 1.0e-5 + 1.0e-4 * @abs(expected));
            }
            // The same with every row's time at 0.98: a sharp error counts 400 times a plain one, not 2,500.
            for (0..row_count) |row| {
                const time_at: usize = rows_at + row * stride + time_column;
                pipe.uploadAt(.acts, @intCast(time_at), &[1]f32{0.98});
            }
            pipe.uploadAt(.dacts, targets_at, &codes);
            pipe.run("flow_reference_gradient", row_count * code_width);
            const near_the_end: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
            const counts: f32 = if (answers == .clean_sharp) 400 else 1;
            for (outputs, codes, 0..) |output, code, at| {
                const spread: f32 = spreads[at % code_width];
                const expected: f32 = counts * 2 * spread * (spread * output - code) / _f32(outputs.len);
                const slack: f32 = 1.0e-6 + 1.0e-5 * @abs(expected);
                try expectApproxEqAbs(expected, near_the_end[gradient_at + at], slack);
            }
            // 3
            form.u_off = points_at;
            pipe.params = form;
            pipe.params.x_off = noise_at;
            pipe.params.z_off = window_rows_at;
            pipe.params.flow_goal_off = goals_at;
            pipe.run("code_sample_begin", row_count * (code_width + width));
            const look_count: usize = 4;
            for (0..look_count + 1) |look| {
                const time: f32 = _f32(look) / _f32(look_count);
                const sampled: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
                var right: [codes.len]f32 = undefined;
                for (&right, codes, noise, 0..) |*answer, code, drawn, at| {
                    const column: usize = at % code_width;
                    const spread: f32 = spreads[column];
                    const source: f32 = spread * drawn;
                    const point: f32 = source + time * (code - source);
                    try expectApproxEqAbs(point, sampled[points_at + at], 1.0e-6);
                    const reads: f32 = pathScaleAt(time) * point * read_times[column];
                    const row_at: usize = rows_at + at / code_width * stride;
                    try expectApproxEqAbs(reads, sampled[row_at + column], 1.0e-5);
                    try expectEqual(time, sampled[row_at + time_column]);
                    const to_answer: f32 = if (answers == .velocity) code - source else code;
                    answer.* = if (spread > 0) to_answer / spread else 0.7;
                }
                if (look == look_count) {
                    break;
                }
                pipe.uploadAt(.acts, outputs_at, &right);
                pipe.params = form;
                pipe.params.z_off = outputs_at;
                pipe.params.flow_step = 1 / _f32(look_count);
                pipe.params.flow_time = _f32(look + 1) / _f32(look_count);
                pipe.run("flow_sample_step", row_count * code_width);
            }
        }
    }
}

test "gpu learn: the chunk code's shortcut - the finest grid, consistency rows begun, half steps taken, targets made" {
    // The shortcut's kernels on the twin against the host's arithmetic, on hand-made numbers: a batch of eight rows
    // of codes of two numbers after frames of three, a shortcut of three levels - steps of 1, 1/2 and 1/4 taught from
    // their halves, the finest 1/8 - its last three rows consistency rows, a row of each level.
    //   1. The training rows (`code_flow_rows`): every row's time on the eighths' grid, its path and its target at
    //      that time, its step column the finest level's, 1.
    //   2. The consistency rows begun (`shortcut_rows`): each its level's time - a multiple of its step - its path's
    //      point there, its step column the half step's level; the flow-matching rows left as they were.
    //   3. The first half step (`shortcut_midpoint`) from made-up velocities of the averaged network: each velocity
    //      kept as the row's target in the code's units, the point moved half a step at the half step's time and
    //      clipped to four spreads - one velocity large enough to be clipped.
    //   4. The target (`shortcut_target`): the two half steps' mean, clipped; the row's own start given back, its
    //      step column its own level's.
    //   5. A sample begun (`code_sample_begin`) at four steps and at one: the step column 2/3, then 0.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const rows: u32 = 8;
    const code_width: u32 = 2;
    const width: u32 = 3;
    const goal_width: u32 = zn_mlp.flow_goal_width;
    const levels: u32 = 3;
    const first_row: u32 = 5;
    const consistency_rows: u32 = rows - first_row;
    const stride: u32 = code_width + width + goal_width + 2;
    const time_column: u32 = code_width + width + goal_width;
    const step_column: u32 = time_column + 1;
    const seed: u32 = 31;
    const finest_count: f32 = 8;
    const code_spreads = [2]f32{ 0.8, 1.3 };
    const spreads = [3]f32{ 0.5, 2, 1 };
    const codes = [16]f32{ 0.3, -0.7, 0, 1.2, -1.1, 0.4, 0.9, 0.2, -0.3, -0.8, 1.5, -0.1, 0.6, 0.7, -0.4, 1.0 };
    // The averaged network's velocities for the consistency rows' two half steps, in the spreads' units - the last
    // row's first large enough to throw its midpoint and its target past four spreads.
    const first_velocities = [6]f32{ 0.5, -0.25, 1.0, 0.75, 100.0, -0.5 };
    const second_velocities = [6]f32{ -0.5, 0.25, 0.2, -0.4, 1.0, 2.0 };
    var layout: kit_mlp.KitLayout = .{};
    const codes_at: u32 = layout.reserveActs(rows * code_width);
    const code_spreads_at: u32 = layout.reserveActs(code_width);
    const spreads_at: u32 = layout.reserveActs(width);
    // Each row's window a frame alone, its condition; each row's goal none.
    const frames_at: u32 = layout.reserveActs(rows * width);
    const goals_at: u32 = layout.reserveActs(rows * goal_width);
    const input_rows_at: u32 = layout.reserveActs(rows * stride);
    const velocities_at: u32 = layout.reserveActs(consistency_rows * code_width);
    const points_at: u32 = layout.reserveActs(rows * code_width);
    const targets_at: u32 = layout.reserveDacts(rows * code_width);
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    @memcpy(host_acts[codes_at..][0..codes.len], &codes);
    @memcpy(host_acts[code_spreads_at..][0..code_width], &code_spreads);
    @memcpy(host_acts[spreads_at..][0..width], &spreads);
    @memcpy(host_acts[velocities_at..][0..first_velocities.len], &first_velocities);
    pipe.upload(.acts, host_acts);
    const host_dacts: []f32 = try arena.alloc(f32, layout.dacts_floats);
    @memset(host_dacts, 0);
    pipe.upload(.dacts, host_dacts);
    // THE TRAINING ROWS, every one flow matching's on the finest grid.
    const shortcut_form: zn_mlp.Params = .{
        .rows = rows,
        .in_dim = code_width,
        .x_off = codes_at,
        .z_off = frames_at,
        .count = width,
        .l_off = code_spreads_at,
        .u_off = spreads_at,
        .y_off = input_rows_at,
        .stride = stride,
        .dx_off = targets_at,
        .lat_sigma = 0.5,
        .lat_seed = seed,
        .flow_goal_off = goals_at,
        .flow_path_scaling = 1,
        .flow_condition_width = width,
        .flow_shortcut_levels = levels,
        .flow_shortcut_first_row = first_row,
    };
    pipe.params = shortcut_form;
    pipe.run("code_flow_rows", rows * (code_width + width));
    const laid_acts: []f32 = try arena.dupe(f32, pipe.readLatest(.acts) orelse return error.NoReadback);
    const laid_dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    const source_seed: u32 = zn_mlp.latStepSeed(seed, 0);
    const time_seed: u32 = zn_mlp.latStepSeed(seed, 1);
    for (0..rows) |row| {
        const row_index: u32 = @intCast(row);
        const multiple: f32 = @min(@floor(zn_mlp.latUniform(time_seed, row_index) * finest_count), finest_count - 1);
        const time: f32 = multiple / finest_count;
        const row_at: usize = input_rows_at + row * stride;
        try expectEqual(time, laid_acts[row_at + time_column]);
        try expectEqual(@as(f32, 1), laid_acts[row_at + step_column]);
        for (0..code_width) |column| {
            const column_index: u32 = @intCast(column);
            const source: f32 = code_spreads[column] * zn_mlp.latGaussian(source_seed, row_index, column_index);
            const code: f32 = codes[row * code_width + column];
            const path_point: f32 = (1 - time) * source + time * code;
            try expectApproxEqAbs(pathScaleAt(time) * path_point, laid_acts[row_at + column], 1.0e-5);
            try expectApproxEqAbs(code - source, laid_dacts[targets_at + row * code_width + column], 1.0e-5);
        }
    }
    // THE CONSISTENCY ROWS: each one's level, step, time and path point as the host reads them.
    const level_time_seed: u32 = zn_mlp.latStepSeed(seed, 5);
    const ConsistencyRow = struct { level: u32, step: f32, time: f32, points: [2]f32 };
    var consistency: [3]ConsistencyRow = undefined;
    for (&consistency, 0..) |*row_draw, consistency_index| {
        const row: u32 = first_row + _u32(consistency_index);
        const level: u32 = _u32(consistency_index) * levels / consistency_rows;
        const step_count: f32 = _f32(@as(u32, 1) << @intCast(level));
        const multiple: f32 = @min(@floor(zn_mlp.latUniform(level_time_seed, row) * step_count), step_count - 1);
        const step: f32 = 1 / step_count;
        const time: f32 = multiple * step;
        var points: [2]f32 = undefined;
        for (&points, 0..) |*point, column| {
            const column_index: u32 = @intCast(column);
            const source: f32 = code_spreads[column] * zn_mlp.latGaussian(source_seed, row, column_index);
            point.* = (1 - time) * source + time * codes[row * code_width + column];
        }
        row_draw.* = .{ .level = level, .step = step, .time = time, .points = points };
    }
    try expectEqual(@as(u32, 0), consistency[0].level);
    try expectEqual(@as(u32, 2), consistency[2].level);
    pipe.params = shortcut_form;
    pipe.params.z_off = velocities_at;
    pipe.run("shortcut_rows", consistency_rows * code_width);
    const begun: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    for (0..first_row * stride) |index| {
        try expectEqual(laid_acts[input_rows_at + index], begun[input_rows_at + index]);
    }
    for (consistency, 0..) |row_draw, consistency_index| {
        const row_at: usize = input_rows_at + (first_row + consistency_index) * stride;
        try expectEqual(row_draw.time, begun[row_at + time_column]);
        const half_step_column: f32 = _f32(row_draw.level + 1) / _f32(levels);
        try expectEqual(half_step_column, begun[row_at + step_column]);
        for (0..code_width) |column| {
            const scaled: f32 = pathScaleAt(row_draw.time) * row_draw.points[column];
            try expectApproxEqAbs(scaled, begun[row_at + column], 1.0e-5);
        }
    }
    // THE FIRST HALF STEP, from the averaged network's made-up velocities.
    pipe.params = shortcut_form;
    pipe.params.z_off = velocities_at;
    pipe.run("shortcut_midpoint", consistency_rows * code_width);
    const halfway_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const halfway_dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    var was_clipped: bool = false;
    for (consistency, 0..) |row_draw, consistency_index| {
        const row: usize = first_row + consistency_index;
        const row_at: usize = input_rows_at + row * stride;
        const half_step: f32 = 0.5 * row_draw.step;
        const middle_time: f32 = row_draw.time + half_step;
        try expectEqual(middle_time, halfway_acts[row_at + time_column]);
        for (0..code_width) |column| {
            const spread: f32 = code_spreads[column];
            const first_velocity: f32 = spread * first_velocities[consistency_index * code_width + column];
            try expectEqual(first_velocity, halfway_dacts[targets_at + row * code_width + column]);
            const moved: f32 = row_draw.points[column] + half_step * first_velocity;
            const middle_point: f32 = shortcutClipHost(moved, spread);
            was_clipped = was_clipped or middle_point != moved;
            const scaled: f32 = pathScaleAt(middle_time) * middle_point;
            try expectApproxEqAbs(scaled, halfway_acts[row_at + column], 1.0e-5);
        }
    }
    try expect(was_clipped);
    // THE TARGET, from the second half step's velocities, and every row's start given back.
    pipe.uploadAt(.acts, velocities_at, &second_velocities);
    pipe.params = shortcut_form;
    pipe.params.z_off = velocities_at;
    pipe.run("shortcut_target", consistency_rows * code_width);
    const targeted_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const targeted_dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    for (consistency, 0..) |row_draw, consistency_index| {
        const row: usize = first_row + consistency_index;
        const row_at: usize = input_rows_at + row * stride;
        try expectEqual(row_draw.time, targeted_acts[row_at + time_column]);
        const own_step_column: f32 = _f32(row_draw.level) / _f32(levels);
        try expectEqual(own_step_column, targeted_acts[row_at + step_column]);
        for (0..code_width) |column| {
            const spread: f32 = code_spreads[column];
            const velocity_index: usize = consistency_index * code_width + column;
            const first_velocity: f32 = spread * first_velocities[velocity_index];
            const second_velocity: f32 = spread * second_velocities[velocity_index];
            const target: f32 = shortcutClipHost(0.5 * (first_velocity + second_velocity), spread);
            try expectApproxEqAbs(target, targeted_dacts[targets_at + row * code_width + column], 1.0e-5);
            const scaled: f32 = pathScaleAt(row_draw.time) * row_draw.points[column];
            try expectApproxEqAbs(scaled, targeted_acts[row_at + column], 1.0e-5);
        }
    }
    // A SAMPLE BEGUN at four steps - their level 2 of 3 - and at one, the whole way.
    for ([2]u32{ 4, 1 }, [2]u32{ 2, 0 }) |steps, level| {
        pipe.params = .{
            .rows = 2,
            .in_dim = code_width,
            .x_off = codes_at,
            .z_off = frames_at,
            .u_off = points_at,
            .l_off = code_spreads_at,
            .y_off = input_rows_at,
            .stride = stride,
            .flow_step = 1 / _f32(steps),
            .flow_time = 0,
            .flow_goal_off = goals_at,
            .flow_path_scaling = 1,
            .flow_condition_width = width,
            .flow_shortcut_levels = levels,
        };
        pipe.run("code_sample_begin", 2 * (code_width + width));
        const sampled: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
        const sample_column: f32 = _f32(level) / _f32(levels);
        for (0..2) |row| {
            try expectEqual(sample_column, sampled[input_rows_at + row * stride + step_column]);
        }
    }
}

test "gpu learn: the chunk code's mean flow - starts and jumps drawn, the boundary, the direction, the gradient" {
    // The mean flow's kernels on the twin against the host's arithmetic, on hand-made numbers: a batch of six rows of
    // codes of two numbers after frames of three, its first three rows jumping.
    //   1. The training rows (`code_flow_rows`): each row's two times from logit-normal(0.4, 1), the earlier its start;
    //      a jump row's jump the later less the earlier, the others' none; the path and the target at the start.
    //   2. The boundary (`mean_flow_boundary`): the jump rows' jumps 0, nothing else moved.
    //   3. The direction (`mean_flow_tangent_rows`) from made-up boundary velocities: each jump row's code moving as
    //      c(t) z_t moves along the velocity - against the formula and against the difference of the input a little
    //      earlier and a little later - its condition and goal still, its time 1, its jump -1; the jumps given back.
    //   4. The gradient (`mean_flow_gradient`) from made-up outputs and tangents: each row's error spread (u - h u')
    //      less its target, written over the target; each row's gradient its error weighted by 1 / (|e|^2 + c), so
    //      every row's weighted loss is near 1; the rows of flow matching never reading a tangent.
    //   5. A sample begun (`code_sample_begin`) at two jumps: the jump column 1/2.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const rows: u32 = 6;
    const jump_rows: u32 = 3;
    const code_width: u32 = 2;
    const width: u32 = 3;
    const goal_width: u32 = zn_mlp.flow_goal_width;
    const stride: u32 = code_width + width + goal_width + 2;
    const time_column: u32 = code_width + width + goal_width;
    const jump_column: u32 = time_column + 1;
    const seed: u32 = 47;
    const time_location: f32 = 0.4;
    const loss_floor: f32 = 0.001;
    const code_spreads = [2]f32{ 0.8, 1.3 };
    const spreads = [3]f32{ 0.5, 2, 1 };
    const codes = [12]f32{ 0.3, -0.7, 0, 1.2, -1.1, 0.4, 0.9, 0.2, -0.3, -0.8, 1.5, -0.1 };
    // The boundary pass's velocities for the jump rows, in the spreads' units; the full pass's outputs for every row;
    // the tangent pass's for the jump rows - the rows after them a number no row may read.
    const boundary_velocities = [6]f32{ 0.5, -0.25, 1.0, 0.75, -0.6, 0.3 };
    const outputs = [12]f32{ 0.2, -0.1, 0.4, 0.3, -0.5, 0.6, 0.1, 0.0, -0.2, 0.7, 0.3, -0.4 };
    const unread: f32 = 1.0e6;
    const tangents = [12]f32{ 0.3, -0.2, 0.1, 0.5, -0.4, 0.2, unread, unread, unread, unread, unread, unread };
    var layout: kit_mlp.KitLayout = .{};
    const codes_at: u32 = layout.reserveActs(rows * code_width);
    const code_spreads_at: u32 = layout.reserveActs(code_width);
    const spreads_at: u32 = layout.reserveActs(width);
    // Each row's window a frame alone, its condition; each row's goal none.
    const frames_at: u32 = layout.reserveActs(rows * width);
    const goals_at: u32 = layout.reserveActs(rows * goal_width);
    const input_rows_at: u32 = layout.reserveActs(rows * stride);
    const boundary_at: u32 = layout.reserveActs(jump_rows * code_width);
    const directions_at: u32 = layout.reserveActs(jump_rows * stride);
    const outputs_at: u32 = layout.reserveActs(rows * code_width);
    const tangents_at: u32 = layout.reserveActs(rows * code_width);
    const points_at: u32 = layout.reserveActs(rows * code_width);
    const targets_at: u32 = layout.reserveDacts(rows * code_width);
    const gradient_at: u32 = layout.reserveDacts(rows * code_width);
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    @memcpy(host_acts[codes_at..][0..codes.len], &codes);
    @memcpy(host_acts[code_spreads_at..][0..code_width], &code_spreads);
    @memcpy(host_acts[spreads_at..][0..width], &spreads);
    @memcpy(host_acts[boundary_at..][0..boundary_velocities.len], &boundary_velocities);
    @memcpy(host_acts[outputs_at..][0..outputs.len], &outputs);
    @memcpy(host_acts[tangents_at..][0..tangents.len], &tangents);
    pipe.upload(.acts, host_acts);
    const host_dacts: []f32 = try arena.alloc(f32, layout.dacts_floats);
    @memset(host_dacts, 0);
    pipe.upload(.dacts, host_dacts);
    // THE TRAINING ROWS, each at its start, the jump rows' jumps in the column after the time.
    const mean_form: zn_mlp.Params = .{
        .rows = rows,
        .in_dim = code_width,
        .x_off = codes_at,
        .z_off = frames_at,
        .count = width,
        .l_off = code_spreads_at,
        .u_off = spreads_at,
        .y_off = input_rows_at,
        .stride = stride,
        .dx_off = targets_at,
        .lat_sigma = 0.5,
        .lat_seed = seed,
        .flow_goal_off = goals_at,
        .flow_path_scaling = 1,
        .flow_condition_width = width,
        .flow_mean = 1,
        .flow_mean_jump_rows = jump_rows,
        .flow_mean_time_location = time_location,
        .flow_mean_time_scale = 1,
        .flow_mean_loss_floor = loss_floor,
    };
    pipe.params = mean_form;
    pipe.run("code_flow_rows", rows * (code_width + width));
    const laid_acts: []f32 = try arena.dupe(f32, pipe.readLatest(.acts) orelse return error.NoReadback);
    const laid_dacts: []f32 = try arena.dupe(f32, pipe.readLatest(.dacts) orelse return error.NoReadback);
    const source_seed: u32 = zn_mlp.latStepSeed(seed, 0);
    const time_seed: u32 = zn_mlp.latStepSeed(seed, 1);
    const RowDraw = struct { start: f32, jump: f32, points: [2]f32 };
    var draws: [6]RowDraw = undefined;
    for (&draws, 0..) |*row_draw, row| {
        const row_index: u32 = @intCast(row);
        var times: [2]f32 = undefined;
        for (&times, 0..) |*time, draw| {
            const logit: f32 = time_location + zn_mlp.latGaussian(time_seed, row_index, @intCast(draw));
            time.* = 1 / (1 + @exp(-logit));
        }
        const start: f32 = @min(times[0], times[1]);
        const jump: f32 = if (row < jump_rows) @max(times[0], times[1]) - start else 0;
        var points: [2]f32 = undefined;
        for (&points, 0..) |*point, column| {
            const column_index: u32 = @intCast(column);
            const source: f32 = code_spreads[column] * zn_mlp.latGaussian(source_seed, row_index, column_index);
            const code: f32 = codes[row * code_width + column];
            point.* = (1 - start) * source + start * code;
            const target_at: usize = targets_at + row * code_width + column;
            try expectApproxEqAbs(code - source, laid_dacts[target_at], 1.0e-5);
        }
        row_draw.* = .{ .start = start, .jump = jump, .points = points };
        const row_at: usize = input_rows_at + row * stride;
        try expectApproxEqAbs(start, laid_acts[row_at + time_column], 1.0e-6);
        try expectApproxEqAbs(jump, laid_acts[row_at + jump_column], 1.0e-6);
        for (points, 0..) |point, column| {
            try expectApproxEqAbs(pathScaleAt(start) * point, laid_acts[row_at + column], 1.0e-5);
        }
        if (row < jump_rows) {
            try expect(jump > 0 and start + jump < 1);
        } else {
            try expectEqual(@as(f32, 0), laid_acts[row_at + jump_column]);
        }
    }
    // THE BOUNDARY: the jump rows' jumps 0 - and nothing else moved.
    pipe.params = mean_form;
    pipe.run("mean_flow_boundary", jump_rows);
    const bounded: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    for (0..rows * stride) |index| {
        const row: usize = index / stride;
        const is_jump: bool = row < jump_rows and index % stride == jump_column;
        const expected: f32 = if (is_jump) 0 else laid_acts[input_rows_at + index];
        try expectEqual(expected, bounded[input_rows_at + index]);
    }
    // THE DIRECTION, from the boundary's made-up velocities: the code's columns as the formula says and as the input
    // moves between a little earlier and a little later, its point carried along the velocity.
    pipe.params = mean_form;
    pipe.params.z_off = boundary_at;
    pipe.params.u_off = directions_at;
    pipe.run("mean_flow_tangent_rows", jump_rows * stride);
    const directed: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const nudge: f64 = 1.0e-3;
    for (draws[0..jump_rows], 0..) |row_draw, row| {
        const direction_at: usize = directions_at + row * stride;
        const start: f32 = row_draw.start;
        const scale: f32 = pathScaleAt(start);
        const scale_slope: f32 = (1 - 2 * start) * scale * scale * scale;
        for (row_draw.points, 0..) |point, column| {
            const velocity: f32 = code_spreads[column] * boundary_velocities[row * code_width + column];
            const formula: f32 = scale_slope * point + scale * velocity;
            try expectApproxEqAbs(formula, directed[direction_at + column], 1.0e-5);
            const start_wide: f64 = start;
            const point_wide: f64 = point;
            const velocity_wide: f64 = velocity;
            const direction_wide: f64 = directed[direction_at + column];
            const later_read: f64 = pathScaleAt64(start_wide + nudge) * (point_wide + nudge * velocity_wide);
            const earlier_read: f64 = pathScaleAt64(start_wide - nudge) * (point_wide - nudge * velocity_wide);
            const difference: f64 = (later_read - earlier_read) / (2 * nudge);
            try expectApproxEqAbs(difference, direction_wide, 1.0e-4);
        }
        for (code_width..time_column) |column| {
            try expectEqual(@as(f32, 0), directed[direction_at + column]);
        }
        try expectEqual(@as(f32, 1), directed[direction_at + time_column]);
        try expectEqual(@as(f32, -1), directed[direction_at + jump_column]);
    }
    // Every input row as it was laid: the jumps given back.
    for (input_rows_at..input_rows_at + rows * stride) |index| {
        try expectEqual(laid_acts[index], directed[index]);
    }
    // THE GRADIENT, from the made-up outputs and tangents.
    pipe.params = mean_form;
    pipe.params.x_off = outputs_at;
    pipe.params.z_off = tangents_at;
    pipe.params.dy_off = targets_at;
    pipe.params.dx_off = gradient_at;
    pipe.run("mean_flow_gradient", rows);
    const graded: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    for (draws, 0..) |row_draw, row| {
        var errors: [2]f32 = undefined;
        var squared_error: f32 = 0;
        for (&errors, 0..) |*error_value, column| {
            const at: usize = row * code_width + column;
            const tangent: f32 = if (row < jump_rows) tangents[at] else 0;
            const compound_velocity: f32 = outputs[at] - row_draw.jump * tangent;
            error_value.* = code_spreads[column] * compound_velocity - laid_dacts[targets_at + at];
            squared_error += error_value.* * error_value.*;
            try expectApproxEqAbs(error_value.*, graded[targets_at + at], 1.0e-5);
        }
        const weight: f32 = 1 / (squared_error + loss_floor);
        try expect(weight * squared_error > 0.99 and weight * squared_error < 1);
        for (errors, 0..) |error_value, column| {
            const gradient: f32 = 2 * code_spreads[column] * error_value * weight / _f32(rows);
            try expectApproxEqAbs(gradient, graded[gradient_at + row * code_width + column], 1.0e-5);
        }
    }
    // A SAMPLE BEGUN at two jumps: each jump half the way.
    pipe.params = .{
        .rows = 2,
        .in_dim = code_width,
        .x_off = codes_at,
        .z_off = frames_at,
        .u_off = points_at,
        .l_off = code_spreads_at,
        .y_off = input_rows_at,
        .stride = stride,
        .flow_step = 0.5,
        .flow_time = 0,
        .flow_goal_off = goals_at,
        .flow_path_scaling = 1,
        .flow_condition_width = width,
        .flow_mean = 1,
    };
    pipe.run("code_sample_begin", 2 * (code_width + width));
    const sampled: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    for (0..2) |row| {
        try expectEqual(@as(f32, 0), sampled[input_rows_at + row * stride + time_column]);
        try expectEqual(@as(f32, 0.5), sampled[input_rows_at + row * stride + jump_column]);
    }
}

test "gpu learn: the chunk code's goal gain - gains drawn, free rows, the guided target and its fixed point" {
    // The goal's gain as a mean flow's column, on the twin against the host's arithmetic: a batch of six rows of codes
    // of two numbers after frames of three, its first three rows jumping, every row given a goal.
    //   1. The training rows (`code_flow_rows`): each row's gain column 1 - 1/w, w drawn from w^-1 on [1, 8] - and
    //      from w^-2 on the same range, the law's other branch.
    //   2. The free rows (`goal_gain_free_rows`): each input row with its goal, its jump and its gain's column 0.
    //   3. The free share (`goal_gain_free_target`): each target less its row's gain share of a made-up free velocity -
    //      and, every goal dropped, no target moved.
    //   4. The goal's share for the jump rows (`mean_flow_tangent_rows`): their targets plus their share of the
    //      boundary's velocities; the other rows' targets untouched.
    //   5. The goal's share for the rows of flow matching (`mean_flow_gradient`), from the batch's own outputs, set at
    //      the guided field's fixed point - v_free + w (code - z~ - v_free) - where their errors are zero.
    //   6. A sample begun (`code_sample_begin`) asked at a gain of 2.5: the column 1 - 1/2.5.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const rows: u32 = 6;
    const jump_rows: u32 = 3;
    const code_width: u32 = 2;
    const width: u32 = 3;
    const goal_width: u32 = zn_mlp.flow_goal_width;
    const stride: u32 = code_width + width + goal_width + 3;
    const goal_column: u32 = code_width + width;
    const time_column: u32 = goal_column + goal_width;
    const jump_column: u32 = time_column + 1;
    const gain_column: u32 = time_column + 2;
    const seed: u32 = 53;
    const most_gain: f32 = 8;
    const code_spreads = [2]f32{ 0.8, 1.3 };
    const spreads = [3]f32{ 0.5, 2, 1 };
    const codes = [12]f32{ 0.3, -0.7, 0, 1.2, -1.1, 0.4, 0.9, 0.2, -0.3, -0.8, 1.5, -0.1 };
    // Every row asked to rise in a second, with its mask.
    const goals = [12]f32{ 0.25, 1, 0.25, 1, 0.25, 1, 0.25, 1, 0.25, 1, 0.25, 1 };
    const free_velocities = [12]f32{ 0.1, -0.3, 0.2, 0.0, -0.4, 0.5, 0.3, -0.1, 0.6, 0.2, -0.2, 0.4 };
    const boundary_velocities = [6]f32{ 0.5, -0.25, 1.0, 0.75, -0.6, 0.3 };
    var layout: kit_mlp.KitLayout = .{};
    const codes_at: u32 = layout.reserveActs(rows * code_width);
    const code_spreads_at: u32 = layout.reserveActs(code_width);
    const spreads_at: u32 = layout.reserveActs(width);
    const frames_at: u32 = layout.reserveActs(rows * width);
    const goals_at: u32 = layout.reserveActs(rows * goal_width);
    const input_rows_at: u32 = layout.reserveActs(rows * stride);
    const free_rows_at: u32 = layout.reserveActs(rows * stride);
    const free_velocities_at: u32 = layout.reserveActs(rows * code_width);
    const boundary_at: u32 = layout.reserveActs(jump_rows * code_width);
    const directions_at: u32 = layout.reserveActs(jump_rows * stride);
    const outputs_at: u32 = layout.reserveActs(rows * code_width);
    const tangents_at: u32 = layout.reserveActs(rows * code_width);
    const points_at: u32 = layout.reserveActs(rows * code_width);
    const targets_at: u32 = layout.reserveDacts(rows * code_width);
    const gradient_at: u32 = layout.reserveDacts(rows * code_width);
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    @memcpy(host_acts[codes_at..][0..codes.len], &codes);
    @memcpy(host_acts[code_spreads_at..][0..code_width], &code_spreads);
    @memcpy(host_acts[spreads_at..][0..width], &spreads);
    @memcpy(host_acts[goals_at..][0..goals.len], &goals);
    @memcpy(host_acts[free_velocities_at..][0..free_velocities.len], &free_velocities);
    @memcpy(host_acts[boundary_at..][0..boundary_velocities.len], &boundary_velocities);
    pipe.upload(.acts, host_acts);
    const host_dacts: []f32 = try arena.alloc(f32, layout.dacts_floats);
    @memset(host_dacts, 0);
    pipe.upload(.dacts, host_dacts);
    const gain_form: zn_mlp.Params = .{
        .rows = rows,
        .in_dim = code_width,
        .x_off = codes_at,
        .z_off = frames_at,
        .count = width,
        .l_off = code_spreads_at,
        .u_off = spreads_at,
        .y_off = input_rows_at,
        .stride = stride,
        .dx_off = targets_at,
        .lat_sigma = 0.5,
        .lat_seed = seed,
        .flow_goal_off = goals_at,
        .flow_path_scaling = 1,
        .flow_condition_width = width,
        .flow_mean = 1,
        .flow_mean_jump_rows = jump_rows,
        .flow_mean_time_location = 0.4,
        .flow_mean_time_scale = 1,
        .flow_mean_loss_floor = 0.001,
        .flow_goal_gain = 1,
        .flow_goal_gain_most = most_gain,
        .flow_goal_gain_power = 1,
    };
    // THE TRAINING ROWS: first under the law w^-2, then w^-1 - the batch the rest of the test reads.
    const gain_seed: u32 = zn_mlp.latStepSeed(seed, 6);
    pipe.params = gain_form;
    pipe.params.flow_goal_gain_power = 2;
    pipe.run("code_flow_rows", rows * (code_width + width));
    const squared_law: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    for (0..rows) |row| {
        const uniform: f32 = zn_mlp.latUniform(gain_seed, @intCast(row));
        const gain: f32 = 1 / (1 + uniform * (1 / most_gain - 1));
        try expectApproxEqAbs(1 - 1 / gain, squared_law[input_rows_at + row * stride + gain_column], 1.0e-5);
    }
    pipe.params = gain_form;
    pipe.run("code_flow_rows", rows * (code_width + width));
    const laid_acts: []f32 = try arena.dupe(f32, pipe.readLatest(.acts) orelse return error.NoReadback);
    const laid_dacts: []f32 = try arena.dupe(f32, pipe.readLatest(.dacts) orelse return error.NoReadback);
    var gain_shares: [6]f32 = undefined;
    for (&gain_shares, 0..) |*gain_share, row| {
        const uniform: f32 = zn_mlp.latUniform(gain_seed, @intCast(row));
        const gain: f32 = pow(most_gain, uniform);
        gain_share.* = laid_acts[input_rows_at + row * stride + gain_column];
        try expectApproxEqAbs(1 - 1 / gain, gain_share.*, 1.0e-5);
        try expect(gain_share.* >= 0 and gain_share.* < 1 - 1 / most_gain);
    }
    // THE FREE ROWS: the goal, the jump and the gain's column 0 - a gain of 1 - and the rest as laid.
    pipe.params = gain_form;
    pipe.params.u_off = free_rows_at;
    pipe.run("goal_gain_free_rows", rows * stride);
    const freed: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    for (0..rows * stride) |index| {
        const column: usize = index % stride;
        const is_goal: bool = column >= goal_column and column < time_column;
        const is_dropped: bool = is_goal or column == jump_column or column == gain_column;
        const expected: f32 = if (is_dropped) 0 else laid_acts[input_rows_at + index];
        try expectEqual(expected, freed[free_rows_at + index]);
    }
    // EVERY GOAL DROPPED, no free share taken: each target the data's velocity alone.
    pipe.params = gain_form;
    pipe.params.z_off = free_velocities_at;
    pipe.params.flow_goal_drop = 1;
    pipe.run("goal_gain_free_target", rows * code_width);
    const all_dropped: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    for (0..rows * code_width) |at| {
        try expectEqual(laid_dacts[targets_at + at], all_dropped[targets_at + at]);
    }
    // THE FREE SHARE, from the made-up free velocities, no goal dropped.
    pipe.params = gain_form;
    pipe.params.z_off = free_velocities_at;
    pipe.run("goal_gain_free_target", rows * code_width);
    const free_shared: []f32 = try arena.dupe(f32, pipe.readLatest(.dacts) orelse return error.NoReadback);
    for (0..rows) |row| {
        for (0..code_width) |column| {
            const at: usize = row * code_width + column;
            const free_velocity: f32 = code_spreads[column] * free_velocities[at];
            const expected: f32 = laid_dacts[targets_at + at] - gain_shares[row] * free_velocity;
            try expectApproxEqAbs(expected, free_shared[targets_at + at], 1.0e-6);
        }
    }
    // THE GOAL's SHARE FOR THE JUMP ROWS, beside their directions; the rows of flow matching untouched.
    pipe.params = gain_form;
    pipe.params.z_off = boundary_at;
    pipe.params.u_off = directions_at;
    pipe.run("mean_flow_tangent_rows", jump_rows * stride);
    const boundary_shared: []f32 = try arena.dupe(f32, pipe.readLatest(.dacts) orelse return error.NoReadback);
    for (0..rows) |row| {
        for (0..code_width) |column| {
            const at: usize = row * code_width + column;
            const boundary_velocity: f32 = if (row < jump_rows) code_spreads[column] * boundary_velocities[at] else 0;
            const expected: f32 = free_shared[targets_at + at] + gain_shares[row] * boundary_velocity;
            try expectApproxEqAbs(expected, boundary_shared[targets_at + at], 1.0e-6);
        }
    }
    // THE ROWS OF FLOW MATCHING AT THE GUIDED FIELD's FIXED POINT: each output the free velocity plus w times the
    // data's velocity less it - in the spreads' units - where the guided target is the output itself. The jump rows'
    // outputs and tangents made up.
    var outputs: [12]f32 = .{ 0.2, -0.1, 0.4, 0.3, -0.5, 0.6, 0, 0, 0, 0, 0, 0 };
    const tangents = [12]f32{ 0.3, -0.2, 0.1, 0.5, -0.4, 0.2, 0, 0, 0, 0, 0, 0 };
    for (jump_rows..rows) |row| {
        const gain: f32 = 1 / (1 - gain_shares[row]);
        for (0..code_width) |column| {
            const at: usize = row * code_width + column;
            const data_velocity: f32 = laid_dacts[targets_at + at] / code_spreads[column];
            outputs[at] = free_velocities[at] + gain * (data_velocity - free_velocities[at]);
        }
    }
    pipe.uploadAt(.acts, outputs_at, &outputs);
    pipe.uploadAt(.acts, tangents_at, &tangents);
    pipe.params = gain_form;
    pipe.params.x_off = outputs_at;
    pipe.params.z_off = tangents_at;
    pipe.params.dy_off = targets_at;
    pipe.params.dx_off = gradient_at;
    pipe.run("mean_flow_gradient", rows);
    const graded: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    const time_seed: u32 = zn_mlp.latStepSeed(seed, 1);
    for (0..rows) |row| {
        for (0..code_width) |column| {
            const at: usize = row * code_width + column;
            const error_value: f32 = graded[targets_at + at];
            if (row >= jump_rows) {
                try expectApproxEqAbs(@as(f32, 0), error_value, 1.0e-5);
                continue;
            }
            // A jump row's error against the target its two shares made: no share added here.
            var times: [2]f32 = undefined;
            for (&times, 0..) |*time, draw| {
                const logit: f32 = 0.4 + zn_mlp.latGaussian(time_seed, @intCast(row), @intCast(draw));
                time.* = 1 / (1 + @exp(-logit));
            }
            const jump: f32 = @abs(times[1] - times[0]);
            const compound_velocity: f32 = outputs[at] - jump * tangents[at];
            const expected: f32 = code_spreads[column] * compound_velocity - boundary_shared[targets_at + at];
            try expectApproxEqAbs(expected, error_value, 1.0e-5);
        }
    }
    // A SAMPLE BEGUN asked at a gain of 2.5.
    pipe.params = .{
        .rows = 2,
        .in_dim = code_width,
        .x_off = codes_at,
        .z_off = frames_at,
        .u_off = points_at,
        .l_off = code_spreads_at,
        .y_off = input_rows_at,
        .stride = stride,
        .flow_step = 1,
        .flow_time = 0,
        .flow_goal_off = goals_at,
        .flow_goal_guidance = 2.5,
        .flow_path_scaling = 1,
        .flow_condition_width = width,
        .flow_mean = 1,
        .flow_goal_gain = 1,
    };
    pipe.run("code_sample_begin", 2 * (code_width + width));
    const sampled: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    for (0..2) |row| {
        try expectEqual(@as(f32, 1), sampled[input_rows_at + row * stride + jump_column]);
        try expectApproxEqAbs(@as(f32, 0.6), sampled[input_rows_at + row * stride + gain_column], 1.0e-6);
    }
}

/// HOW FAR THE WEIGHT THAT MOVED THE MOST DID, between two readings of a network's parameters.
fn farthestMove(before: []const f32, after: []const f32) f32 {
    var farthest: f32 = 0;
    for (before, after) |weight_before, weight_after| {
        farthest = @max(farthest, @abs(weight_after - weight_before));
    }
    return farthest;
}

test "gpu learn: a flow that a stick steers - what a player asks is in every goal, dropped with it, moves a sample" {
    // A flow over chunk codes whose goals hold nine numbers more (`KinematicFlowSettings.goal_input_numbers`), on two
    // seconds of the walk, on the twin - every frame's goal the state it holds, then nine numbers of its own:
    //   1. A batch's rows: each its window's frame 1's whole goal, or none of it where the row's is dropped (half of
    //      them), the time in the column after it.
    //   2. A mean flow's free rows, its gain a column: no goal, no jump, no gain; every other number the row's.
    //   3. Rollouts guided toward their goals: each first chunk the host's; and asked another input, another chunk.
    //   4. The flow going on where an earlier start ended, three of its four updates taken: the fourth's rate.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var take: character_flow.Take = try character_flow.readTake(gpa, assets.walk_bvh.bytes(), .{});
    defer take.deinit(gpa);
    var prepared: character_flow.PreparedTake = try character_flow.prepareTake(gpa, take, .{});
    defer prepared.deinit(gpa);
    const ranges = [1]character_flow.TakeRange{.{ .prepared = &prepared, .first = 300, .count = 120 }};
    var statistics: character_flow.PoseStatistics = try .ofRanges(gpa, &ranges);
    defer statistics.deinit(gpa);
    var examples: character_flow.FlowExamples = try .ofRanges(gpa, statistics, &ranges);
    defer examples.deinit(gpa);
    const pose_width: u32 = @intCast(examples.width);
    const frame_count: u32 = @intCast(examples.frame_count);
    const weights: []f32 = try arena.alloc(f32, pose_width);
    try character_flow.writePoseWeights(statistics.layout, prepared.skeleton.names, weights);
    const ChunkAutoencoder: type = character_flow_kit.ChunkAutoencoder(zn_mlp);
    const ChunkCodeFlow: type = character_flow_kit.ChunkCodeFlow(zn_mlp);
    const code_settings: character_flow_kit.ChunkCodeSettings = .{
        .code_width = 8,
        .chunk_frames = 3,
        .hidden_width = 16,
        .hidden_layers = 1,
        .batch_windows = 16,
        .training_steps = 4,
    };
    const flow_settings: character_flow_kit.KinematicFlowSettings = .{
        .hidden_width = 16,
        .depth = 2,
        .batch_rows = 24,
        .training_steps = 4,
        .goal_drop_share = 0.5,
        .goal_input_numbers = 9,
        .goal_guidance = 2,
    };
    var mean_settings: character_flow_kit.KinematicFlowSettings = flow_settings;
    mean_settings.mean_flow = true;
    mean_settings.goal_gain_column = true;
    const rollout_shape: character_flow_kit.RolloutShape = .{ .rollouts = 2, .frames = 4 };
    const code_width: u32 = code_settings.code_width;
    const chunk_frames: u32 = code_settings.chunk_frames;
    var layout: kit_mlp.KitLayout = .{};
    var autoencoder: ChunkAutoencoder = try .init(arena, &layout, frame_count, pose_width, code_settings);
    var code_flow: ChunkCodeFlow = .init(&layout, autoencoder, flow_settings, rollout_shape);
    var mean_flow: ChunkCodeFlow = .init(&layout, autoencoder, mean_settings, rollout_shape);
    try layout.checkFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    try autoencoder.upload(gpa, &pipe, examples.normalised, statistics, weights);
    const host_params: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(host_params, 0);
    try autoencoder.readWeights(gpa, &pipe, host_params);
    var windows: character_flow_kit.ExampleWindows =
        try .init(gpa, examples.previous_rows, examples.next_rows, chunk_frames);
    defer windows.deinit(gpa);
    const first_rows: []u32 = try arena.alloc(u32, windows.eligible.len);
    for (first_rows, windows.eligible) |*first_row, pair| {
        first_row.* = examples.previous_rows[pair];
    }
    const codes: []f32 = try arena.alloc(f32, first_rows.len * code_width);
    try autoencoder.encodeWindows(gpa, &pipe, first_rows, codes);
    var code_statistics: character_flow_kit.LatentStatistics = try .ofLatents(gpa, codes, code_width);
    defer code_statistics.deinit(gpa);
    try autoencoder.uploadCodeStatistics(gpa, &pipe, code_statistics.scales, code_statistics.offsets);
    // Every frame's goal: no rise, the state it holds, then nine numbers no other frame has.
    const goal_width: u32 = code_flow.goalWidth();
    try expectEqual(@as(u32, character_flow.FlowGoal.width + 9), goal_width);
    const goals: []f32 = try arena.alloc(f32, @as(usize, frame_count) * goal_width);
    for (0..frame_count) |frame| {
        const goal: []f32 = goals[frame * goal_width ..][0..goal_width];
        goal[0..character_flow.FlowGoal.width].* = character_flow.FlowGoal.ofState(.normal);
        for (goal[character_flow.FlowGoal.width..], 1..) |*number, place| {
            number.* = _f32(place) + 0.001 * _f32(frame);
        }
    }
    const spreads: []const f32 = code_statistics.spreads;
    const flow_windows: []character_flow_kit.TimescaledWindow =
        try arena.alloc(character_flow_kit.TimescaledWindow, flow_settings.batch_rows);
    var generator: Random.DefaultPrng = .init(11);
    windows.drawTimescaled(generator.random(), 0, flow_windows);
    // 1  A batch's rows.
    try code_flow.upload(gpa, &pipe, goals, spreads, code_statistics.lowest, code_statistics.highest);
    code_flow.trainStep(&pipe, &autoencoder, flow_windows);
    const row_width: u32 = code_flow.rowWidth();
    const goal_column: u32 = code_width + pose_width;
    const no_goal: [character_flow_kit.KinematicFlowSettings.most_goal_width]f32 = @splat(0);
    const acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    var dropped_rows: usize = 0;
    for (flow_windows, 0..) |window, row| {
        const first_row: usize = @trunc(window.first_row);
        const asked: []const f32 = goals[(first_row + 1) * goal_width ..][0..goal_width];
        const input_row: []const f32 = acts[code_flow.input_rows_at + row * row_width ..][0..row_width];
        const row_goal: []const f32 = input_row[goal_column..][0..goal_width];
        const is_dropped: bool = eql(f32, no_goal[0..goal_width], row_goal);
        dropped_rows += @intFromBool(is_dropped);
        if (!is_dropped) {
            try expectEqualSlices(f32, asked, row_goal);
        }
        const time: f32 = input_row[goal_column + goal_width];
        try expect(time > 0 and time < 1);
        try expectEqual(row_width, goal_column + goal_width + 1);
    }
    try expect(dropped_rows > 0 and dropped_rows < flow_windows.len);
    // 2  A mean flow's free rows.
    try mean_flow.upload(gpa, &pipe, goals, spreads, code_statistics.lowest, code_statistics.highest);
    mean_flow.trainStep(&pipe, &autoencoder, flow_windows);
    const mean_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const mean_width: u32 = mean_flow.rowWidth();
    const jump_column: u32 = goal_column + goal_width + 1;
    try expectEqual(jump_column + 2, mean_width);
    for (0..flow_windows.len) |row| {
        const input_row: []const f32 = mean_acts[mean_flow.input_rows_at + row * mean_width ..][0..mean_width];
        const free_row: []const f32 = mean_acts[mean_flow.free_rows_at + row * mean_width ..][0..mean_width];
        try expectEqualSlices(f32, input_row[0..goal_column], free_row[0..goal_column]);
        try expectEqualSlices(f32, no_goal[0..goal_width], free_row[goal_column..][0..goal_width]);
        try expectEqual(input_row[jump_column - 1], free_row[jump_column - 1]);
        try expectEqualSlices(f32, no_goal[0..2], free_row[jump_column..][0..2]);
    }
    // 3  Two rollouts of a chunk, each its own input.
    try code_flow.readWeights(gpa, &pipe, host_params);
    const starts: []f32 = try arena.alloc(f32, rollout_shape.rollouts * pose_width);
    @memcpy(starts[0..pose_width], examples.rowOf(0));
    @memcpy(starts[pose_width..][0..pose_width], examples.rowOf(60));
    const noise: []f32 = try arena.alloc(f32, code_flow.rolloutNoiseFloats());
    code_flow.drawRolloutNoise(.{}, generator.random(), noise);
    const asked_goals: []f32 = try arena.dupe(f32, goals[0 .. rollout_shape.rollouts * goal_width]);
    const poses: []f32 = try arena.alloc(f32, code_flow.rolloutFramesFloats());
    const other_poses: []f32 = try arena.alloc(f32, code_flow.rolloutFramesFloats());
    const rollout_goals: character_flow_kit.RolloutGoals = .{ .starts = asked_goals, .input_numbers = 9 };
    try code_flow.sampleRollouts(gpa, &pipe, &autoencoder, starts, rollout_goals, noise, poses);
    var sample_scratch: ChunkCodeFlow.SampleScratch = try .init(gpa, code_flow);
    defer sample_scratch.deinit(gpa);
    var decode_scratch: ChunkAutoencoder.DecodeScratch = try .init(gpa, autoencoder);
    defer decode_scratch.deinit(gpa);
    const host_chunk: []f32 = try arena.alloc(f32, code_settings.chunkWidth(pose_width));
    const pose_block_floats: usize = rollout_shape.rollouts * pose_width;
    for (0..rollout_shape.rollouts) |rollout| {
        code_flow.sampleChunkHost(
            autoencoder,
            host_params,
            starts[rollout * pose_width ..][0..pose_width],
            asked_goals[rollout * goal_width ..][0..goal_width],
            noise[rollout * code_width ..][0..code_width],
            code_statistics,
            statistics,
            sample_scratch,
            decode_scratch,
            host_chunk,
        );
        for (0..chunk_frames) |chunk_frame| {
            const device_at: usize = (1 + chunk_frame) * pose_block_floats + rollout * pose_width;
            const host_frame: []const f32 = host_chunk[chunk_frame * pose_width ..][0..pose_width];
            for (host_frame, poses[device_at..][0..pose_width]) |host_number, device_number| {
                try expectApproxEqAbs(host_number, device_number, 1.0e-4);
            }
        }
    }
    // The first rollout's last number of its input moved, and nothing else.
    asked_goals[goal_width - 1] += 5;
    try code_flow.sampleRollouts(gpa, &pipe, &autoencoder, starts, rollout_goals, noise, other_poses);
    var moved: f32 = 0;
    var second_moved: f32 = 0;
    for (poses[pose_block_floats..], other_poses[pose_block_floats..], 0..) |number, other, place| {
        const is_first: bool = place % pose_block_floats < pose_width;
        const change: f32 = @abs(number - other);
        moved = if (is_first) @max(moved, change) else moved;
        second_moved = if (is_first) second_moved else @max(second_moved, change);
    }
    try expect(moved > 1.0e-3);
    try expectEqual(@as(f32, 0), second_moved);
    // 4  The fourth of four updates, a quarter of the rate. Adam's first step moves a weight by the rate, whatever its
    //    gradient's size: from the first update the farthest is the whole rate, four times this; and had Adam counted
    //    the earlier start's three updates, whose moments are gone, 0.58 of this.
    try code_flow.upload(gpa, &pipe, goals, spreads, code_statistics.lowest, code_statistics.highest);
    code_flow.goOnFrom(3);
    try code_flow.readWeights(gpa, &pipe, host_params);
    const weights_before: []const f32 = try arena.dupe(f32, host_params);
    code_flow.trainStep(&pipe, &autoencoder, flow_windows);
    try code_flow.readWeights(gpa, &pipe, host_params);
    const fourth_rate: f32 = 0.25 * flow_settings.learning_rate;
    try expectApproxEqRel(fourth_rate, farthestMove(weights_before, host_params), 0.05);
}

test "gpu learn: a flow's windows begin on frames its code gave back, and go on as the takes do" {
    // Two seconds of the walk, on the twin, the code's networks as they are first drawn. A chunk is 3 frames, 2 of them
    // played; 10 starts are asked for, and the table has room for 12 frames more.
    //   1. A start is 2 frames after the frame its chunk came after, and a whole chunk follows it.
    //   2. A batch at a share of a half: some of its windows begin on one, the others are as they were drawn.
    //   3. Every window's frames on the device are the host's reading of a table whose last rows are the frames that
    //      the host's encoder and decoder give back: the first is that frame, and the others come back to the walk.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var take: character_flow.Take = try character_flow.readTake(gpa, assets.walk_bvh.bytes(), .{});
    defer take.deinit(gpa);
    var prepared: character_flow.PreparedTake = try character_flow.prepareTake(gpa, take, .{});
    defer prepared.deinit(gpa);
    const ranges = [1]character_flow.TakeRange{.{ .prepared = &prepared, .first = 300, .count = 120 }};
    var statistics: character_flow.PoseStatistics = try .ofRanges(gpa, &ranges);
    defer statistics.deinit(gpa);
    var examples: character_flow.FlowExamples = try .ofRanges(gpa, statistics, &ranges);
    defer examples.deinit(gpa);
    const pose_width: u32 = @intCast(examples.width);
    const frame_count: u32 = @intCast(examples.frame_count);
    const weights: []f32 = try arena.alloc(f32, pose_width);
    try character_flow.writePoseWeights(statistics.layout, prepared.skeleton.names, weights);
    const ChunkAutoencoder: type = character_flow_kit.ChunkAutoencoder(zn_mlp);
    const TimescaledWindow: type = character_flow_kit.TimescaledWindow;
    const settings: character_flow_kit.ChunkCodeSettings = .{
        .code_width = 8,
        .chunk_frames = 3,
        .hidden_width = 16,
        .hidden_layers = 1,
        .batch_windows = 4,
    };
    const played_frames: u32 = 2;
    const start_count: u32 = 10;
    const window_width: u32 = settings.windowWidth(pose_width);
    var layout: kit_mlp.KitLayout = .{};
    var autoencoder: ChunkAutoencoder =
        try .initWithSpareRows(arena, &layout, frame_count, start_count + 2, pose_width, settings);
    try layout.checkFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    try autoencoder.upload(gpa, &pipe, examples.normalised, statistics, weights);
    const host_params: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(host_params, 0);
    try autoencoder.readWeights(gpa, &pipe, host_params);
    // 1
    const frames: []const f32 = examples.normalised;
    var starts: character_flow_kit.RebuiltStarts =
        try .init(gpa, examples, settings.chunk_frames, played_frames, start_count, 0.5);
    defer starts.deinit(gpa);
    try expectEqual(@as(usize, start_count), starts.chunk_rows.len);
    try autoencoder.rebuildSpareRows(gpa, &pipe, frames, statistics, starts.chunk_rows, played_frames);
    const table: []f32 = try arena.alloc(f32, frames.len + start_count * pose_width);
    @memcpy(table[0..frames.len], frames);
    const layer_scratch: []f32 = try arena.alloc(f32, 2 * autoencoder.encoder.widestOutput());
    const code: []f32 = try arena.alloc(f32, settings.code_width);
    const chunk: []f32 = try arena.alloc(f32, settings.chunkWidth(pose_width));
    var decode_scratch: ChunkAutoencoder.DecodeScratch = try .init(gpa, autoencoder);
    defer decode_scratch.deinit(gpa);
    for (starts.chunk_rows, 0..) |chunk_row, start| {
        try expect(chunk_row + played_frames + settings.chunk_frames < frame_count);
        try expect(start == 0 or chunk_row > starts.chunk_rows[start - 1]);
        const window: []const f32 = frames[chunk_row * pose_width ..][0..window_width];
        const before: []const f32 = window[0..pose_width];
        autoencoder.encoder.forwardHost(host_params, window, layer_scratch, code);
        autoencoder.decodeChunkHost(host_params, before, code, statistics.spreads, decode_scratch, chunk);
        const given_back: []f32 = table[frames.len + start * pose_width ..][0..pose_width];
        @memcpy(given_back, chunk[(played_frames - 1) * pose_width ..][0..pose_width]);
        statistics.clipNormalised(given_back);
    }
    // 2
    var windows: character_flow_kit.ExampleWindows =
        try .init(gpa, examples.previous_rows, examples.next_rows, settings.chunk_frames);
    defer windows.deinit(gpa);
    var generator: Random.DefaultPrng = .init(5);
    var batch: [24]TimescaledWindow = undefined;
    windows.drawTimescaled(generator.random(), 0, &batch);
    const drawn: [24]TimescaledWindow = batch;
    starts.beginWindows(generator.random(), &batch);
    var begun: usize = 0;
    for (batch, drawn) |window, as_drawn| {
        const begins_on_one: bool = window.push_share > 0;
        if (!begins_on_one) {
            try expectEqual(as_drawn, window);
            continue;
        }
        begun += 1;
        const push_row: usize = @trunc(window.push_row);
        const chunk_row: u32 = starts.chunk_rows[push_row - frame_count];
        const expected: TimescaledWindow = .{
            .first_row = _f32(chunk_row + played_frames),
            .speed = 1,
            .push_row = window.push_row,
            .push_share = 1,
        };
        try expectEqual(expected, window);
    }
    try expect(begun >= 6 and begun <= 18);
    // 3
    const readings: []f32 = try arena.alloc(f32, pose_width);
    const velocity_offsets: []f32 = try arena.alloc(f32, pose_width);
    character_flow_kit.PoseAutoencoder(zn_mlp).writeTimescaleReadings(statistics, readings, velocity_offsets);
    const spring: character_flow_kit.FunnelSettings = .{};
    const push_rate: f32 = spring.frameRate(statistics.frame_seconds);
    autoencoder.push_rate = push_rate;
    const pass_windows: u32 = settings.batch_windows;
    const window_rows: []f32 = try arena.alloc(f32, pass_windows * window_width);
    const host_row: []f32 = try arena.alloc(f32, pose_width);
    var first_window: usize = 0;
    while (first_window < batch.len) : (first_window += pass_windows) {
        const of_pass: []const TimescaledWindow = batch[first_window..][0..pass_windows];
        pipe.uploadAt(.acts, autoencoder.windows_at, TimescaledWindow.floatsOf(of_pass));
        pipe.beginRecording();
        autoencoder.recordWindowRows(&pipe, autoencoder.windows_at, 0, pass_windows, autoencoder.window_rows_at);
        pipe.submitRecording();
        var request: compute_host.Compute(zn_mlp).RangeRequest(.acts) =
            try pipe.requestRange(gpa, .acts, autoencoder.window_rows_at, @intCast(window_rows.len));
        request.wait(window_rows);
        for (of_pass, 0..) |window, row| {
            for (0..settings.chunk_frames + 1) |frame| {
                const index: u32 = @intCast(frame);
                timescaledRowHost(table, pose_width, window, index, readings, velocity_offsets, push_rate, host_row);
                const row_at: usize = row * window_width + frame * pose_width;
                for (host_row, window_rows[row_at..][0..pose_width]) |host_number, device_number| {
                    try expectApproxEqAbs(host_number, device_number, 1.0e-4);
                }
            }
        }
    }
}

/// Networks as they are first drawn, statistics made up; seven rows at once, of a chunk of four frames two played.
fn expectImaginerDrawsAsTheKit(answers: character_flow_kit.FlowAnswers, unit_inputs: bool) !void {
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const ChunkAutoencoder: type = character_flow_kit.ChunkAutoencoder(zn_mlp);
    const ChunkCodeFlow: type = character_flow_kit.ChunkCodeFlow(zn_mlp);
    const pose_layout: character_flow.PoseLayout = .{ .bone_count = 5 };
    const pose_width: u32 = @intCast(pose_layout.width());
    const code_settings: character_flow_kit.ChunkCodeSettings = .{
        .code_width = 12,
        .chunk_frames = 4,
        .hidden_width = 24,
        .hidden_layers = 2,
        .batch_windows = 4,
    };
    const flow_settings: character_flow_kit.KinematicFlowSettings = .{
        .hidden_width = 32,
        .depth = 3,
        .batch_rows = 4,
        .goal_input_numbers = robot_imaginer.goal_input_numbers,
        .answers = answers,
        .unit_inputs = unit_inputs,
    };
    var layout: kit_mlp.KitLayout = .{};
    const autoencoder: ChunkAutoencoder = try .init(arena, &layout, 16, pose_width, code_settings);
    const code_flow: ChunkCodeFlow = .init(&layout, autoencoder, flow_settings, .{ .rollouts = 1, .frames = 5 });
    const goal_width: usize = code_flow.goalWidth();
    try expectEqual(robot_imaginer.goal_width, goal_width);
    const host_params: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(host_params, 0);
    var generator: Random.DefaultPrng = .init(3);
    const random: Random = generator.random();
    autoencoder.encoder.writePytorchParams(random, host_params);
    autoencoder.decoder.writePytorchParams(random, host_params);
    code_flow.network.writeInitialParams(random, host_params);
    // Spreads and scales near one; the bounds near enough that some numbers of a code and of a pose meet them.
    const code_width: usize = code_settings.code_width;
    const made_up: []f32 = try arena.alloc(f32, 2 * pose_width + 3 * code_width);
    for (made_up) |*number| {
        number.* = 0.5 + random.float(f32);
    }
    const lowest: []f32 = try arena.alloc(f32, pose_width);
    const highest: []f32 = try arena.alloc(f32, pose_width);
    @memset(lowest, -1.2);
    @memset(highest, 1.2);
    const statistics: character_flow.PoseStatistics = .{
        .layout = pose_layout,
        .frame_seconds = robot_imaginer.frame_seconds,
        .offsets = made_up[0..pose_width],
        .scales = made_up[0..pose_width],
        .spreads = made_up[pose_width..][0..pose_width],
        .lowest = lowest,
        .highest = highest,
        .reference_positions = try arena.dupe(Vec, &@as([5]Vec, @splat(splat(0.5)))),
    };
    const code_numbers: []f32 = made_up[2 * pose_width ..];
    const code_statistics: character_flow_kit.LatentStatistics = .{
        .width = code_width,
        .frame_count = 0,
        .normalised = &.{},
        .offsets = code_numbers[0..code_width],
        .scales = code_numbers[code_width..][0..code_width],
        .spreads = code_numbers[2 * code_width ..][0..code_width],
        .lowest = lowest[0..code_width],
        .highest = highest[0..code_width],
    };
    const flow_counts: [character_flow_kit.CodeFlowShape.count]u32 = code_flow.weightShape().counts();
    const network: kit_mlp.KitSkipNetwork = code_flow.network;
    const kept: robot_imaginer.Kept = .{
        .statistics = statistics,
        .pose_weights = made_up[0..pose_width],
        .codes = .{
            .offsets = code_statistics.offsets,
            .scales = code_statistics.scales,
            .spreads = code_statistics.spreads,
            .lowest = code_statistics.lowest,
            .highest = code_statistics.highest,
        },
        .code = .{ .learned = .{
            .shape = &autoencoder.weightShape(),
            .numbers = host_params[autoencoder.encoder.paramsStart()..autoencoder.decoder.paramsEnd()],
        } },
        .flow = .{ .shape = &flow_counts, .numbers = host_params[network.params_start..][0..network.parameter_count] },
    };
    const file_bytes: []const u8 = try kept.encode(arena);
    const played_frames: usize = 2;
    var imaginer: robot_imaginer.Imaginer = try .init(gpa, file_bytes, .{ .played_frames = played_frames });
    defer imaginer.deinit();
    const row_count: usize = 7;
    var room: robot_imaginer.Imaginer.Room = try .init(gpa, &imaginer, row_count);
    defer room.deinit();
    const drawn: []f32 = try arena.alloc(f32, row_count * (pose_width + goal_width + code_width));
    for (drawn) |*number| {
        number.* = random.floatNorm(f32);
    }
    const starts: []const f32 = drawn[0 .. row_count * pose_width];
    const goals: []const f32 = drawn[starts.len..][0 .. row_count * goal_width];
    const noise: []const f32 = drawn[starts.len + goals.len ..];
    const chunks: []const f32 = imaginer.drawChunks(&room, starts, goals, noise);
    var sample_scratch: ChunkCodeFlow.SampleScratch = try .init(gpa, code_flow);
    defer sample_scratch.deinit(gpa);
    var decode_scratch: ChunkAutoencoder.DecodeScratch = try .init(gpa, autoencoder);
    defer decode_scratch.deinit(gpa);
    const host_chunk: []f32 = try arena.alloc(f32, code_settings.chunkWidth(pose_width));
    const played_numbers: usize = played_frames * pose_width;
    var held: usize = 0;
    for (0..row_count) |row| {
        code_flow.sampleChunkHost(
            autoencoder,
            host_params,
            starts[row * pose_width ..][0..pose_width],
            goals[row * goal_width ..][0..goal_width],
            noise[row * code_width ..][0..code_width],
            code_statistics,
            statistics,
            sample_scratch,
            decode_scratch,
            host_chunk,
        );
        const chunk: []const f32 = chunks[row * played_numbers ..][0..played_numbers];
        for (host_chunk[0..played_numbers], chunk) |kits, own| {
            try expectApproxEqAbs(kits, own, 1.0e-5);
            held += @intFromBool(@abs(own) == 1.2);
        }
    }
    try expect(held > 20 and held < row_count * played_numbers / 2);
}

test "gpu learn: the imaginer on the processor draws the chunks the kit's host pass draws, from its file" {
    // Whatever the flow answers, and whether it reads every number of a code at one size.
    for (std.enums.values(character_flow_kit.FlowAnswers)) |answers| {
        for ([_]bool{ false, true }) |unit_inputs| {
            errdefer report.print("answers {t}, unit inputs {}\n", .{ answers, unit_inputs });
            try expectImaginerDrawsAsTheKit(answers, unit_inputs);
        }
    }
}

test "gpu learn: the chunk code's paired noise - a row's source the noise its window names, the others drawn afresh" {
    // A batch of four rows of codes of two numbers after frames of three, its windows naming noise rows -1, 1, -1 and
    // 0 of a table of two (`TimescaledWindow.noise_row`), on the twin:
    //   1. Not paired (`flow_noise_pairs` 0): every row's source its own draw, whatever its window names.
    //   2. Paired: rows 1 and 3 the table's rows 1 and 0 in the code's spreads, their targets code - source; rows 0
    //      and 2 their own draws, as unpaired.
    //   3. A shortcut of one level over the last two rows (`shortcut_rows`): row 3's point at its time read from the
    //      same paired source.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const rows: u32 = 4;
    const code_width: u32 = 2;
    const width: u32 = 3;
    const goal_width: u32 = zn_mlp.flow_goal_width;
    const window_floats: u32 = zn_mlp.timescale_window_floats;
    const stride: u32 = code_width + width + goal_width + 1;
    const seed: u32 = 41;
    const code_spreads = [2]f32{ 0.8, 1.3 };
    const spreads = [3]f32{ 0.5, 2, 1 };
    const codes = [8]f32{ 0.3, -0.7, 0, 1.2, -1.1, 0.4, 0.9, 0.2 };
    const noise_rows = [4]f32{ -1, 1, -1, 0 };
    const noise_table = [4]f32{ 0.25, -1.5, 2.0, 0.75 };
    var layout: kit_mlp.KitLayout = .{};
    const codes_at: u32 = layout.reserveActs(rows * code_width);
    const code_spreads_at: u32 = layout.reserveActs(code_width);
    const spreads_at: u32 = layout.reserveActs(width);
    const frames_at: u32 = layout.reserveActs(rows * width);
    const goals_at: u32 = layout.reserveActs(rows * goal_width);
    const input_rows_at: u32 = layout.reserveActs(rows * (stride + 1));
    const windows_at: u32 = layout.reserveActs(rows * window_floats);
    const noises_at: u32 = layout.reserveActs(noise_table.len);
    const targets_at: u32 = layout.reserveDacts(rows * code_width);
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    @memcpy(host_acts[codes_at..][0..codes.len], &codes);
    @memcpy(host_acts[code_spreads_at..][0..code_width], &code_spreads);
    @memcpy(host_acts[spreads_at..][0..width], &spreads);
    @memcpy(host_acts[noises_at..][0..noise_table.len], &noise_table);
    for (noise_rows, 0..) |noise_row, row| {
        host_acts[windows_at + row * window_floats + 4] = noise_row;
    }
    pipe.upload(.acts, host_acts);
    const host_dacts: []f32 = try arena.alloc(f32, layout.dacts_floats);
    @memset(host_dacts, 0);
    pipe.upload(.dacts, host_dacts);
    const form: zn_mlp.Params = .{
        .rows = rows,
        .in_dim = code_width,
        .x_off = codes_at,
        .z_off = frames_at,
        .count = width,
        .l_off = code_spreads_at,
        .u_off = spreads_at,
        .y_off = input_rows_at,
        .stride = stride,
        .dx_off = targets_at,
        .lat_sigma = 0.5,
        .lat_seed = seed,
        .flow_goal_off = goals_at,
        .flow_path_scaling = 1,
        .flow_condition_width = width,
        .flow_windows_off = windows_at,
        .flow_noises_off = noises_at,
    };
    const source_seed: u32 = zn_mlp.latStepSeed(seed, 0);
    // NOT PAIRED, then PAIRED: each row's target code - source, its source its own draw or its window's noise.
    for ([2]bool{ false, true }) |is_paired| {
        pipe.params = form;
        pipe.params.flow_noise_pairs = @intFromBool(is_paired);
        pipe.run("code_flow_rows", rows * (code_width + width));
        const targets: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
        for (0..rows) |row| {
            const row_index: u32 = @intCast(row);
            const noise_row: f32 = noise_rows[row];
            const reads_table: bool = is_paired and noise_row >= 0;
            for (0..code_width) |column| {
                const column_index: u32 = @intCast(column);
                const table_row: usize = if (reads_table) @trunc(noise_row) else 0;
                const own_draw: f32 = zn_mlp.latGaussian(source_seed, row_index, column_index);
                const draw: f32 = if (reads_table) noise_table[table_row * code_width + column] else own_draw;
                const source: f32 = code_spreads[column] * draw;
                const code: f32 = codes[row * code_width + column];
                try expectApproxEqAbs(code - source, targets[targets_at + row * code_width + column], 1.0e-6);
            }
        }
    }
    // A SHORTCUT of one level over the last two rows - steps of the whole way, from halves of 1/2 - stride one wider:
    // row 3's point at its level's time, t = 0, is its source alone, the paired noise.
    pipe.params = form;
    pipe.params.stride = stride + 1;
    pipe.params.flow_noise_pairs = 1;
    pipe.params.flow_shortcut_levels = 1;
    pipe.params.flow_shortcut_first_row = 2;
    pipe.run("shortcut_rows", 2 * code_width);
    const begun: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const row_at: usize = input_rows_at + 3 * (stride + 1);
    for (0..code_width) |column| {
        const source: f32 = code_spreads[column] * noise_table[column];
        try expectApproxEqAbs(source, begun[row_at + column], 1.0e-6);
    }
}

test "gpu learn: the pose autoencoder learns the walk, and a flow over its latents rolls out poses on the device" {
    // A small autoencoder - 329 -> 16 -> 8 -> 16 -> 329, batches of 32 pairs of the tracking set's walk at random
    // speeds - on four seconds of it, on the twin: 150 updates, the loss over the first ten against the last ten. Then
    // every frame encoded on the device, its latents against the host's encoder; their statistics - one scale, every
    // normalised number centred with its spread as its deviation; a small flow over the normalised latents in chunks of
    // three frames, each a third of the way to its projection, its path scaled, trained on the walk at random speeds -
    // a batch at the data's speed encoded as the table's rows, three windows of one at other speeds against the host's
    // reading, encoder and normalisation; two rollouts of two seconds sampled and decoded on the device, the decoded
    // poses against the host's decoder; one rollout made a motion, every bone's place and turn finite.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const source: []const u8 = assets.walk_bvh.bytes();
    var take: character_flow.Take = try character_flow.readTake(gpa, source, .{});
    defer take.deinit(gpa);
    var prepared: character_flow.PreparedTake = try character_flow.prepareTake(gpa, take, .{});
    defer prepared.deinit(gpa);
    const ranges = [1]character_flow.TakeRange{.{ .prepared = &prepared, .first = 300, .count = 240 }};
    var statistics: character_flow.PoseStatistics = try .ofRanges(gpa, &ranges);
    defer statistics.deinit(gpa);
    var examples: character_flow.FlowExamples = try .ofRanges(gpa, statistics, &ranges);
    defer examples.deinit(gpa);
    const pose_width: u32 = @intCast(examples.width);
    const frame_count: u32 = @intCast(examples.frame_count);
    const weights: []f32 = try arena.alloc(f32, pose_width);
    try character_flow.writePoseWeights(statistics.layout, prepared.skeleton.names, weights);
    const PoseAutoencoder: type = character_flow_kit.PoseAutoencoder(zn_mlp);
    const KinematicFlow: type = character_flow_kit.KinematicFlow(zn_mlp);
    const autoencoder_settings: character_flow_kit.AutoencoderSettings = .{
        .latent_width = 8,
        .hidden_width = 16,
        .batch_pairs = 32,
        .training_steps = 150,
        .learning_rate = 3.0e-3,
    };
    const flow_settings: character_flow_kit.KinematicFlowSettings = .{
        .hidden_width = 16,
        .depth = 2,
        .batch_rows = 48,
        .training_steps = 100,
        .learning_rate = 3.0e-3,
        .chunk_frames = 3,
        .projection_frames = 3,
        .path_scaling = true,
    };
    const TimescaledWindow: type = character_flow_kit.TimescaledWindow;
    const ExampleWindows: type = character_flow_kit.ExampleWindows;
    const rollout_shape: character_flow_kit.RolloutShape = .{ .rollouts = 2, .frames = 120 };
    const decoded_rows: u32 = rollout_shape.rollouts * rollout_shape.frames;
    const latent_width: u32 = autoencoder_settings.latent_width;
    var layout: kit_mlp.KitLayout = .{};
    var autoencoder: PoseAutoencoder =
        try .init(arena, &layout, frame_count, pose_width, autoencoder_settings, decoded_rows);
    var kinematic_flow: KinematicFlow = .init(&layout, frame_count, latent_width, flow_settings, rollout_shape);
    try layout.checkFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    try autoencoder.upload(gpa, &pipe, examples.normalised, statistics, weights);
    // The autoencoder's updates, on the walk at random speeds.
    var generator: Random.DefaultPrng = .init(7);
    const random: Random = generator.random();
    const pairs: usize = autoencoder_settings.batch_pairs;
    const timescale_spread: f32 = 0.1;
    const previous_rows: []const u32 = examples.previous_rows;
    const next_rows: []const u32 = examples.next_rows;
    var pair_windows: ExampleWindows = try .init(gpa, previous_rows, next_rows, 1);
    defer pair_windows.deinit(gpa);
    const batch_pairs: []TimescaledWindow = try arena.alloc(TimescaledWindow, pairs);
    var first_losses: f32 = 0;
    var last_losses: f32 = 0;
    const measured_updates: u32 = 10;
    for (0..autoencoder_settings.training_steps) |step| {
        pair_windows.drawTimescaled(random, timescale_spread, batch_pairs);
        autoencoder.trainStep(&pipe, batch_pairs);
        autoencoder.recordLoss(&pipe);
        const loss: f32 = try autoencoder.readLoss(gpa, &pipe);
        try expect(zm.isFinite(loss));
        if (step < measured_updates) {
            first_losses += loss;
        }
        if (step + measured_updates >= autoencoder_settings.training_steps) {
            last_losses += loss;
        }
    }
    // Measured: 3.43 over the first ten updates, 2.23 over the last.
    try expect(last_losses < 0.75 * first_losses);
    // Every frame encoded; three of them against the host's encoder.
    const host_params: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(host_params, 0);
    try autoencoder.readWeights(gpa, &pipe, host_params);
    const latents: []f32 = try arena.alloc(f32, frame_count * latent_width);
    try autoencoder.encodeFrames(gpa, &pipe, latents);
    const widest: u32 = @max(autoencoder.encoder.widestOutput(), autoencoder.decoder.widestOutput());
    const layer_scratch: []f32 = try arena.alloc(f32, 2 * widest);
    const host_latent: []f32 = try arena.alloc(f32, latent_width);
    for ([3]usize{ 0, 117, frame_count - 1 }) |frame| {
        autoencoder.encoder.forwardHost(host_params, examples.rowOf(frame), layer_scratch, host_latent);
        for (host_latent, latents[frame * latent_width ..][0..latent_width]) |host_number, device_number| {
            try expectApproxEqAbs(host_number, device_number, 1.0e-4);
        }
    }
    // The latents' statistics.
    var latent_statistics: character_flow_kit.LatentStatistics = try .ofLatents(gpa, latents, latent_width);
    defer latent_statistics.deinit(gpa);
    // Poses from elsewhere: the same three frames given as poses (`encodePoses`) and normalised, each its own row of
    // the table - the way a simulated body's pose becomes a start.
    const given_frames = [3]usize{ 0, 117, frame_count - 1 };
    const given_poses: []f32 = try arena.alloc(f32, given_frames.len * pose_width);
    for (given_frames, 0..) |frame, given| {
        @memcpy(given_poses[given * pose_width ..][0..pose_width], examples.rowOf(frame));
    }
    const given_latents: []f32 = try arena.alloc(f32, given_frames.len * latent_width);
    try autoencoder.encodePoses(gpa, &pipe, given_poses, given_latents);
    const given_starts: []f32 = try arena.alloc(f32, given_frames.len * latent_width);
    latent_statistics.normaliseLatents(given_latents, given_starts);
    for (given_frames, 0..) |frame, given| {
        const start: []const f32 = given_starts[given * latent_width ..][0..latent_width];
        for (start, latent_statistics.rowOf(frame)) |start_number, table_number| {
            try expectApproxEqAbs(table_number, start_number, 1.0e-4);
        }
    }
    for (0..latent_width) |number| {
        var sum: f64 = 0;
        var squares: f64 = 0;
        for (0..frame_count) |frame| {
            const value: f32 = latent_statistics.normalised[frame * latent_width + number];
            sum += value;
            squares += value * value;
        }
        const mean: f64 = sum / _f32(frame_count);
        const deviation: f64 = @sqrt(squares / _f32(frame_count) - mean * mean);
        try expectApproxEqAbs(0, mean, 1.0e-4);
        try expectApproxEqAbs(deviation, latent_statistics.spreads[number], 1.0e-4);
        try expectEqual(latent_statistics.scales[0], latent_statistics.scales[number]);
    }
    try autoencoder.uploadLatentStatistics(gpa, &pipe, latent_statistics);
    // A small flow over the normalised latents, trained on the walk at random speeds: each batch's frames encoded on
    // the device, a pass's rows at a time - its 192 rows, four frames of 48 windows, three passes of 64.
    const flow_spreads: []const f32 = latent_statistics.spreads;
    const flow_frames: []const f32 = latent_statistics.normalised;
    const lowest: []const f32 = latent_statistics.lowest;
    const highest: []const f32 = latent_statistics.highest;
    // No frame of a walk is asked to rise: every goal none, as a free flow's.
    const flow_goals: []f32 = try arena.alloc(f32, frame_count * character_flow.FlowGoal.width);
    @memset(flow_goals, 0);
    try kinematic_flow.upload(gpa, &pipe, flow_frames, flow_goals, flow_spreads, lowest, highest);
    const flow_rows: usize = flow_settings.batch_rows;
    const chunk_frames: u32 = flow_settings.chunk_frames;
    const window_frames: usize = chunk_frames + 1;
    var chunk_windows: ExampleWindows = try .init(gpa, previous_rows, next_rows, chunk_frames);
    defer chunk_windows.deinit(gpa);
    const flow_windows: []TimescaledWindow = try arena.alloc(TimescaledWindow, flow_rows);
    const batch_floats: usize = window_frames * flow_rows * latent_width;
    const batch_frames: []f32 = try arena.alloc(f32, batch_floats);
    const batch_frames_at: u32 = kinematic_flow.timescaled_frames_at;
    // A batch at the data's speed: its frames the table's rows - every window's first frame, then every window's
    // frame 1, and so on.
    chunk_windows.drawTimescaled(random, 0, flow_windows);
    kinematic_flow.trainStepTimescaled(&pipe, &autoencoder, flow_windows);
    var same_speed_request: compute_host.Compute(zn_mlp).RangeRequest(.acts) =
        try pipe.requestRange(gpa, .acts, batch_frames_at, @intCast(batch_floats));
    same_speed_request.wait(batch_frames);
    for (flow_windows, 0..) |window, row| {
        try expectEqual(@as(f32, 1), window.speed);
        const first_row: usize = @trunc(window.first_row);
        for (0..window_frames) |frame| {
            const batch_row: usize = frame * flow_rows + row;
            const batch_frame: []const f32 = batch_frames[batch_row * latent_width ..][0..latent_width];
            for (batch_frame, latent_statistics.rowOf(first_row + frame)) |batch_number, table_number| {
                try expectApproxEqAbs(table_number, batch_number, 1.0e-4);
            }
        }
    }
    // A batch at speeds from 0.8 to 1.2: three of its windows against the host's - each frame read between frames, its
    // velocities scaled, encoded and normalised.
    chunk_windows.drawTimescaled(random, 0.1, flow_windows);
    kinematic_flow.trainStepTimescaled(&pipe, &autoencoder, flow_windows);
    var sped_request: compute_host.Compute(zn_mlp).RangeRequest(.acts) =
        try pipe.requestRange(gpa, .acts, batch_frames_at, @intCast(batch_floats));
    sped_request.wait(batch_frames);
    const readings: []f32 = try arena.alloc(f32, pose_width);
    const velocity_offsets: []f32 = try arena.alloc(f32, pose_width);
    PoseAutoencoder.writeTimescaleReadings(statistics, readings, velocity_offsets);
    const host_pose_row: []f32 = try arena.alloc(f32, pose_width);
    const host_normalised: []f32 = try arena.alloc(f32, latent_width);
    for ([3]usize{ 0, 29, flow_rows - 1 }) |row| {
        const window: TimescaledWindow = flow_windows[row];
        try expect(window.speed >= 0.8 and window.speed <= 1.2);
        for (0..window_frames) |frame| {
            const table: []const f32 = examples.normalised;
            const frame_index: u32 = @intCast(frame);
            timescaledRowHost(table, pose_width, window, frame_index, readings, velocity_offsets, 0, host_pose_row);
            autoencoder.encoder.forwardHost(host_params, host_pose_row, layer_scratch, host_latent);
            latent_statistics.normaliseLatents(host_latent, host_normalised);
            const batch_row: usize = frame * flow_rows + row;
            const device_row: []const f32 = batch_frames[batch_row * latent_width ..][0..latent_width];
            for (host_normalised, device_row) |host_number, device_number| {
                try expectApproxEqAbs(host_number, device_number, 1.0e-4);
            }
        }
    }
    // The same windows pushed, every one of them (`Funnel` at a share of 1): three of them against the host's reading
    // with the push - each a step toward its partner of at most the funnel's most, the push eased away frame by frame.
    var funnel: character_flow_kit.Funnel = try .init(gpa, .{ .share = 1 }, examples, statistics.layout, weights);
    defer funnel.deinit(gpa);
    try expect(funnel.mean_step > 0);
    funnel.pushWindows(random, flow_windows);
    const push_rate: f32 = funnel.settings.frameRate(statistics.frame_seconds);
    autoencoder.push_rate = push_rate;
    kinematic_flow.trainStepTimescaled(&pipe, &autoencoder, flow_windows);
    var pushed_request: compute_host.Compute(zn_mlp).RangeRequest(.acts) =
        try pipe.requestRange(gpa, .acts, batch_frames_at, @intCast(batch_floats));
    pushed_request.wait(batch_frames);
    var pushed_count: usize = 0;
    for (flow_windows) |window| {
        const first_row: usize = @trunc(window.first_row);
        const push_row: usize = @trunc(window.push_row);
        const moved: f32 = window.push_share * funnel.distance(first_row, push_row);
        try expect(window.push_share >= 0 and window.push_share < 1);
        try expect(moved <= funnel.most_distance * (1 + 1.0e-5));
        pushed_count += if (window.push_share > 0) 1 else 0;
    }
    try expect(pushed_count > flow_rows / 2);
    for ([3]usize{ 0, 29, flow_rows - 1 }) |row| {
        const window: TimescaledWindow = flow_windows[row];
        for (0..window_frames) |frame| {
            const table: []const f32 = examples.normalised;
            const frame_index: u32 = @intCast(frame);
            timescaledRowHost(
                table,
                pose_width,
                window,
                frame_index,
                readings,
                velocity_offsets,
                push_rate,
                host_pose_row,
            );
            autoencoder.encoder.forwardHost(host_params, host_pose_row, layer_scratch, host_latent);
            latent_statistics.normaliseLatents(host_latent, host_normalised);
            const batch_row: usize = frame * flow_rows + row;
            const device_row: []const f32 = batch_frames[batch_row * latent_width ..][0..latent_width];
            for (host_normalised, device_row) |host_number, device_number| {
                try expectApproxEqAbs(host_number, device_number, 1.0e-4);
            }
        }
    }
    autoencoder.push_rate = 0;
    for (2..flow_settings.training_steps) |_| {
        chunk_windows.drawTimescaled(random, timescale_spread, flow_windows);
        kinematic_flow.trainStepTimescaled(&pipe, &autoencoder, flow_windows);
    }
    kinematic_flow.recordLoss(&pipe);
    try expect(zm.isFinite(try kinematic_flow.readLoss(gpa, &pipe)));
    // Two rollouts from two frames' latents, sampled and decoded on the device.
    const starts: []f32 = try arena.alloc(f32, rollout_shape.rollouts * latent_width);
    @memcpy(starts[0..latent_width], latent_statistics.rowOf(0));
    @memcpy(starts[latent_width..][0..latent_width], latent_statistics.rowOf(120));
    const noise: []f32 = try arena.alloc(f32, kinematic_flow.rolloutNoiseFloats());
    const rollout_noise: character_flow_kit.RolloutNoise = .{};
    kinematic_flow.drawRolloutNoise(rollout_noise, random, noise);
    const latent_frames: []f32 = try arena.alloc(f32, kinematic_flow.rolloutFramesFloats());
    const free_goals: []f32 = try arena.alloc(f32, rollout_shape.rollouts * character_flow.FlowGoal.width);
    @memset(free_goals, 0);
    const rollout_goals: character_flow_kit.RolloutGoals = .{ .starts = free_goals };
    try kinematic_flow.sampleRollouts(gpa, &pipe, starts, rollout_goals, noise, latent_frames);
    // Each rollout's first three chunks against the host's sampler: each chunk from the device's frame before it and
    // the chunk's noise, its frames a third of the way to their projections, one after another, clipped.
    try kinematic_flow.readWeights(gpa, &pipe, host_params);
    var sample_scratch: KinematicFlow.SampleScratch = try .init(gpa, kinematic_flow);
    defer sample_scratch.deinit(gpa);
    const chunk_width: usize = chunk_frames * latent_width;
    const chunk_noise: []f32 = try arena.alloc(f32, chunk_width);
    const host_chunk: []f32 = try arena.alloc(f32, chunk_width);
    const block_floats: usize = rollout_shape.rollouts * latent_width;
    const free_goal: [character_flow.FlowGoal.width]f32 = character_flow.FlowGoal.none;
    for (0..rollout_shape.rollouts) |rollout| {
        const rollout_at: usize = rollout * latent_width;
        for (0..3) |chunk| {
            const first_frame: usize = 1 + chunk * chunk_frames;
            const previous_at: usize = (first_frame - 1) * block_floats + rollout_at;
            const previous: []const f32 = latent_frames[previous_at..][0..latent_width];
            for (0..chunk_frames) |chunk_frame| {
                const noise_at: usize = (first_frame - 1 + chunk_frame) * block_floats + rollout_at;
                const frame_noise: []const f32 = noise[noise_at..][0..latent_width];
                @memcpy(chunk_noise[chunk_frame * latent_width ..][0..latent_width], frame_noise);
            }
            kinematic_flow.sampleHost(
                host_params,
                previous,
                &free_goal,
                chunk_noise,
                flow_spreads,
                lowest,
                highest,
                sample_scratch,
                host_chunk,
            );
            for (0..chunk_frames) |chunk_frame| {
                const device_at: usize = (first_frame + chunk_frame) * block_floats + rollout_at;
                const device_frame: []const f32 = latent_frames[device_at..][0..latent_width];
                const host_frame: []const f32 = host_chunk[chunk_frame * latent_width ..][0..latent_width];
                for (host_frame, device_frame) |host_number, device_number| {
                    try expectApproxEqAbs(host_number, device_number, 1.0e-4);
                }
            }
        }
    }
    const poses: []f32 = try arena.alloc(f32, decoded_rows * pose_width);
    try autoencoder.decodeRows(gpa, &pipe, kinematic_flow.rollout_frames_at, decoded_rows, poses);
    // Three decoded poses against the host's: the latent un-normalised, the decoder, the spreads.
    const raw_latent: []f32 = try arena.alloc(f32, latent_width);
    const host_pose: []f32 = try arena.alloc(f32, pose_width);
    for ([3]usize{ 0, 101, decoded_rows - 1 }) |row| {
        const latent_row: []const f32 = latent_frames[row * latent_width ..][0..latent_width];
        const latent_scales: []const f32 = latent_statistics.scales;
        const latent_offsets: []const f32 = latent_statistics.offsets;
        for (raw_latent, latent_row, latent_scales, latent_offsets) |*raw, normalised, scale, offset| {
            raw.* = normalised * scale + offset;
        }
        autoencoder.decoder.forwardHost(host_params, raw_latent, layer_scratch, host_pose);
        const device_pose: []const f32 = poses[row * pose_width ..][0..pose_width];
        for (host_pose, statistics.spreads, device_pose) |network_output, spread, device_number| {
            try expectApproxEqAbs(network_output * spread, device_number, 1.0e-4);
        }
    }
    // The first rollout made a motion: every bone's place and turn finite.
    const bone_count: usize = prepared.skeleton.jointCount();
    var motion: character_flow.Motion = try .init(gpa, bone_count, rollout_shape.frames, 1.0 / 60.0);
    defer motion.deinit(gpa);
    const rollouts: usize = rollout_shape.rollouts;
    const smoothed: character_flow_kit.PoseDisplay = .{ .smoothing = rollout_noise.smoothing };
    _ = try character_flow_kit.decodePoseRollout(gpa, statistics, poses, rollouts, 0, smoothed, &motion);
    for (motion.local_positions, motion.local_rotations) |position, rotation| {
        try expect(zm.isFinite(position[0]) and zm.isFinite(position[1]) and zm.isFinite(position[2]));
        try expect(zm.isFinite(rotation[0]) and zm.isFinite(rotation[3]));
    }
}

test "gpu learn: the chunk code learns the walk, and a flow over its codes rolls out poses on the device" {
    // The chunk code on four seconds of the tracking set's walk, on the twin, small: windows of a frame and the three
    // after it, 1,316 numbers -> 16 -> a code of 8, and [x_0 | code] 337 -> 16 -> the three frames' changes.
    //   1. The chunk autoencoder trained 150 updates at random speeds: the loss over the last ten updates under three
    //      quarters of the first ten's.
    //   2. Every window at the data's speed encoded on the device; three codes against the host's encoder.
    //   3. The codes' statistics, and a small flow over the normalised codes: a batch at the data's speed - each
    //      window's row the table's frames exactly, its code the encoded window's, normalised - then trained at
    //      random speeds.
    //   4. Two rollouts of two seconds sampled on the device from two frames of the walk: each rollout's first frame
    //      its start exactly - nothing of it encoded - and its first three chunks against the host's sampler and
    //      decoder.
    //   5. A mean flow started from the trained flow's weights, its jump's and gain's columns at zero: its host
    //      samples in four jumps the trained flow's in four Euler steps, number for number, whatever gain is asked.
    //   6. The same flow as a shortcut, trained 60 updates: its averaged network lagging behind it, and its rollouts
    //      sampled in a single step a chunk against the host's.
    //   7. The same flow as a mean flow with its goal's gain a column, trained 60 updates - half of every batch
    //      jumping, taught through the network's own derivative along its path, the guided velocity its target: its
    //      loss finite, its weights moved, its rollouts sampled in a single jump a chunk against the host's - and,
    //      asked to rise at a gain of 2.5 in one pass, against the host's and apart from a gain of 1.
    //   8. One rollout made a motion: every bone's place and turn finite.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const source: []const u8 = assets.walk_bvh.bytes();
    var take: character_flow.Take = try character_flow.readTake(gpa, source, .{});
    defer take.deinit(gpa);
    var prepared: character_flow.PreparedTake = try character_flow.prepareTake(gpa, take, .{});
    defer prepared.deinit(gpa);
    const ranges = [1]character_flow.TakeRange{.{ .prepared = &prepared, .first = 300, .count = 240 }};
    var statistics: character_flow.PoseStatistics = try .ofRanges(gpa, &ranges);
    defer statistics.deinit(gpa);
    var examples: character_flow.FlowExamples = try .ofRanges(gpa, statistics, &ranges);
    defer examples.deinit(gpa);
    const pose_width: u32 = @intCast(examples.width);
    const frame_count: u32 = @intCast(examples.frame_count);
    const weights: []f32 = try arena.alloc(f32, pose_width);
    try character_flow.writePoseWeights(statistics.layout, prepared.skeleton.names, weights);
    const ChunkAutoencoder: type = character_flow_kit.ChunkAutoencoder(zn_mlp);
    const ChunkCodeFlow: type = character_flow_kit.ChunkCodeFlow(zn_mlp);
    const TimescaledWindow: type = character_flow_kit.TimescaledWindow;
    const ExampleWindows: type = character_flow_kit.ExampleWindows;
    const code_settings: character_flow_kit.ChunkCodeSettings = .{
        .code_width = 8,
        .chunk_frames = 3,
        .hidden_width = 16,
        .hidden_layers = 1,
        .batch_windows = 16,
        .training_steps = 150,
        .learning_rate = 3.0e-3,
    };
    const flow_settings: character_flow_kit.KinematicFlowSettings = .{
        .hidden_width = 16,
        .depth = 2,
        .batch_rows = 24,
        .training_steps = 100,
        .learning_rate = 3.0e-3,
        .path_scaling = true,
    };
    const rollout_shape: character_flow_kit.RolloutShape = .{ .rollouts = 2, .frames = 120 };
    const code_width: u32 = code_settings.code_width;
    const chunk_frames: u32 = code_settings.chunk_frames;
    const window_frames: usize = chunk_frames + 1;
    const window_width: u32 = code_settings.windowWidth(pose_width);
    var layout: kit_mlp.KitLayout = .{};
    var autoencoder: ChunkAutoencoder = try .init(arena, &layout, frame_count, pose_width, code_settings);
    var code_flow: ChunkCodeFlow = .init(&layout, autoencoder, flow_settings, rollout_shape);
    // The same flow as a shortcut of two levels - steps of 1 and 1/2 taught from their halves, the finest 1/4 - its
    // samples one step each.
    var shortcut_settings: character_flow_kit.KinematicFlowSettings = flow_settings;
    shortcut_settings.shortcut_levels = 2;
    shortcut_settings.euler_steps = 1;
    var shortcut_flow: ChunkCodeFlow = .init(&layout, autoencoder, shortcut_settings, rollout_shape);
    // The same flow as a mean flow, half of every batch jumping, its goal's gain a column, its samples one jump each.
    var mean_settings: character_flow_kit.KinematicFlowSettings = flow_settings;
    mean_settings.mean_flow = true;
    mean_settings.euler_steps = 1;
    mean_settings.goal_gain_column = true;
    var mean_flow: ChunkCodeFlow = .init(&layout, autoencoder, mean_settings, rollout_shape);
    // The mean flow the trained flow starts: four jumps a sample, as the flow's four Euler steps.
    var warm_settings: character_flow_kit.KinematicFlowSettings = mean_settings;
    warm_settings.euler_steps = flow_settings.euler_steps;
    var warm_flow: ChunkCodeFlow = .init(&layout, autoencoder, warm_settings, rollout_shape);
    try layout.checkFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    try autoencoder.upload(gpa, &pipe, examples.normalised, statistics, weights);
    // The autoencoder's updates, on the walk at random speeds.
    var generator: Random.DefaultPrng = .init(7);
    const random: Random = generator.random();
    const timescale_spread: f32 = 0.1;
    var chunk_windows: ExampleWindows = try .init(gpa, examples.previous_rows, examples.next_rows, chunk_frames);
    defer chunk_windows.deinit(gpa);
    const batch_windows: []TimescaledWindow = try arena.alloc(TimescaledWindow, code_settings.batch_windows);
    var first_losses: f32 = 0;
    var last_losses: f32 = 0;
    const measured_updates: u32 = 10;
    for (0..code_settings.training_steps) |step| {
        chunk_windows.drawTimescaled(random, timescale_spread, batch_windows);
        autoencoder.trainStep(&pipe, batch_windows);
        autoencoder.recordLoss(&pipe);
        const loss: f32 = try autoencoder.readLoss(gpa, &pipe);
        try expect(zm.isFinite(loss));
        if (step < measured_updates) {
            first_losses += loss;
        }
        if (step + measured_updates >= code_settings.training_steps) {
            last_losses += loss;
        }
    }
    const measured_count: f32 = _f32(measured_updates);
    report.print("  the chunk autoencoder's loss: {d:.3} over the first ten updates, {d:.3} over the last\n", .{
        first_losses / measured_count,
        last_losses / measured_count,
    });
    // Measured: 5.32 over the first ten updates, 1.87 over the last.
    try expect(last_losses < 0.75 * first_losses);
    // Every window at the data's speed encoded; three of them against the host's encoder on the table's rows.
    const window_first_rows: []u32 = try arena.alloc(u32, chunk_windows.eligible.len);
    for (window_first_rows, chunk_windows.eligible) |*first_row, pair| {
        first_row.* = examples.previous_rows[pair];
    }
    const window_count: usize = window_first_rows.len;
    const codes: []f32 = try arena.alloc(f32, window_count * code_width);
    try autoencoder.encodeWindows(gpa, &pipe, window_first_rows, codes);
    const host_params: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(host_params, 0);
    try autoencoder.readWeights(gpa, &pipe, host_params);
    const widest: u32 = @max(autoencoder.encoder.widestOutput(), autoencoder.decoder.widestOutput());
    const layer_scratch: []f32 = try arena.alloc(f32, 2 * widest);
    const host_window: []f32 = try arena.alloc(f32, window_width);
    const host_code: []f32 = try arena.alloc(f32, code_width);
    for ([3]usize{ 0, 101, window_count - 1 }) |window| {
        const first_row: usize = window_first_rows[window];
        for (0..window_frames) |frame| {
            @memcpy(host_window[frame * pose_width ..][0..pose_width], examples.rowOf(first_row + frame));
        }
        autoencoder.encoder.forwardHost(host_params, host_window, layer_scratch, host_code);
        for (host_code, codes[window * code_width ..][0..code_width]) |host_number, device_number| {
            try expectApproxEqAbs(host_number, device_number, 1.0e-4);
        }
    }
    var code_statistics: character_flow_kit.LatentStatistics = try .ofLatents(gpa, codes, code_width);
    defer code_statistics.deinit(gpa);
    try autoencoder.uploadCodeStatistics(gpa, &pipe, code_statistics.scales, code_statistics.offsets);
    // A small flow over the normalised codes. No frame of a walk is asked to rise: every goal none, as a free flow's.
    const flow_goals: []f32 = try arena.alloc(f32, frame_count * character_flow.FlowGoal.width);
    @memset(flow_goals, 0);
    const code_spreads: []const f32 = code_statistics.spreads;
    try code_flow.upload(gpa, &pipe, flow_goals, code_spreads, code_statistics.lowest, code_statistics.highest);
    const flow_rows: usize = flow_settings.batch_rows;
    const flow_windows: []TimescaledWindow = try arena.alloc(TimescaledWindow, flow_rows);
    // A batch at the data's speed, its 24 windows two passes of the encoder's 16: each window's row the table's frames
    // side by side, exactly; its code the encoded window's, normalised.
    chunk_windows.drawTimescaled(random, 0, flow_windows);
    code_flow.trainStep(&pipe, &autoencoder, flow_windows);
    const batch_rows_floats: u32 = @intCast(flow_rows * window_width);
    const batch_window_rows: []f32 = try arena.alloc(f32, batch_rows_floats);
    var rows_request: compute_host.Compute(zn_mlp).RangeRequest(.acts) =
        try pipe.requestRange(gpa, .acts, code_flow.window_rows_at, batch_rows_floats);
    rows_request.wait(batch_window_rows);
    const batch_codes_floats: u32 = @intCast(flow_rows * code_width);
    const batch_codes: []f32 = try arena.alloc(f32, batch_codes_floats);
    var codes_request: compute_host.Compute(zn_mlp).RangeRequest(.acts) =
        try pipe.requestRange(gpa, .acts, code_flow.codes_at, batch_codes_floats);
    codes_request.wait(batch_codes);
    const host_normalised: []f32 = try arena.alloc(f32, code_width);
    for (flow_windows, 0..) |window, row| {
        try expectEqual(@as(f32, 1), window.speed);
        const first_row: u32 = @trunc(window.first_row);
        for (0..window_frames) |frame| {
            const frame_at: usize = row * window_width + frame * pose_width;
            const device_frame: []const f32 = batch_window_rows[frame_at..][0..pose_width];
            try expectEqualSlices(f32, examples.rowOf(first_row + frame), device_frame);
        }
        const window_index: usize = for (window_first_rows, 0..) |candidate, index| {
            if (candidate == first_row) {
                break index;
            }
        } else return error.NoSuchWindow;
        const encoded: []const f32 = codes[window_index * code_width ..][0..code_width];
        code_statistics.normaliseLatents(encoded, host_normalised);
        for (host_normalised, batch_codes[row * code_width ..][0..code_width]) |host_number, device_number| {
            try expectApproxEqAbs(host_number, device_number, 1.0e-4);
        }
    }
    for (1..flow_settings.training_steps) |_| {
        chunk_windows.drawTimescaled(random, timescale_spread, flow_windows);
        code_flow.trainStep(&pipe, &autoencoder, flow_windows);
    }
    code_flow.recordLoss(&pipe);
    try expect(zm.isFinite(try code_flow.readLoss(gpa, &pipe)));
    // Two rollouts from two frames of the walk, sampled and decoded on the device.
    const starts: []f32 = try arena.alloc(f32, rollout_shape.rollouts * pose_width);
    @memcpy(starts[0..pose_width], examples.rowOf(0));
    @memcpy(starts[pose_width..][0..pose_width], examples.rowOf(120));
    const noise: []f32 = try arena.alloc(f32, code_flow.rolloutNoiseFloats());
    const rollout_noise: character_flow_kit.RolloutNoise = .{};
    code_flow.drawRolloutNoise(rollout_noise, random, noise);
    const poses: []f32 = try arena.alloc(f32, code_flow.rolloutFramesFloats());
    const free_goals: []f32 = try arena.alloc(f32, rollout_shape.rollouts * character_flow.FlowGoal.width);
    @memset(free_goals, 0);
    const rollout_goals: character_flow_kit.RolloutGoals = .{ .starts = free_goals };
    try code_flow.sampleRollouts(gpa, &pipe, &autoencoder, starts, rollout_goals, noise, poses);
    // The starts are the rollouts' first frames, exactly: nothing of them was encoded.
    try expectEqualSlices(f32, starts, poses[0..starts.len]);
    // Each rollout's first three chunks against the host's: each from the device's frame before it and the chunk's
    // noise, the code's Euler steps, clipped, un-normalised and decoded with the frame before.
    try code_flow.readWeights(gpa, &pipe, host_params);
    var sample_scratch: ChunkCodeFlow.SampleScratch = try .init(gpa, code_flow);
    defer sample_scratch.deinit(gpa);
    var decode_scratch: ChunkAutoencoder.DecodeScratch = try .init(gpa, autoencoder);
    defer decode_scratch.deinit(gpa);
    const host_chunk: []f32 = try arena.alloc(f32, code_settings.chunkWidth(pose_width));
    const pose_block_floats: usize = rollout_shape.rollouts * pose_width;
    const code_block_floats: usize = rollout_shape.rollouts * code_width;
    const free_goal: [character_flow.FlowGoal.width]f32 = character_flow.FlowGoal.none;
    for (0..rollout_shape.rollouts) |rollout| {
        for (0..3) |chunk| {
            const first_frame: usize = 1 + chunk * chunk_frames;
            const before_at: usize = (first_frame - 1) * pose_block_floats + rollout * pose_width;
            const frame_before: []const f32 = poses[before_at..][0..pose_width];
            const noise_at: usize = chunk * code_block_floats + rollout * code_width;
            const chunk_noise: []const f32 = noise[noise_at..][0..code_width];
            code_flow.sampleChunkHost(
                autoencoder,
                host_params,
                frame_before,
                &free_goal,
                chunk_noise,
                code_statistics,
                statistics,
                sample_scratch,
                decode_scratch,
                host_chunk,
            );
            for (0..chunk_frames) |chunk_frame| {
                const device_at: usize = (first_frame + chunk_frame) * pose_block_floats + rollout * pose_width;
                const device_frame: []const f32 = poses[device_at..][0..pose_width];
                const host_frame: []const f32 = host_chunk[chunk_frame * pose_width ..][0..pose_width];
                for (host_frame, device_frame) |host_number, device_number| {
                    try expectApproxEqAbs(host_number, device_number, 1.0e-4);
                }
            }
        }
    }
    // A FRAME BEFORE FAR PAST THE TAKES (robotgpu_plan.md F13, K3): the second rollout started with its hips 1000 of
    // their units above every take's - a frame no decoder was taught from, as a diverging chain hands it the next.
    // The start stays the start, exactly; every frame sampled after it, of either rollout, lies inside the takes' own
    // range, number by number.
    const far_starts: []f32 = try arena.dupe(f32, starts);
    const hips_height: usize = statistics.layout.rangeOf(.hips_position).first + 1;
    const far_start: []f32 = far_starts[pose_width..][0..pose_width];
    far_start[hips_height] = statistics.highest[hips_height] + 1000;
    const far_poses: []f32 = try arena.alloc(f32, code_flow.rolloutFramesFloats());
    try code_flow.sampleRollouts(gpa, &pipe, &autoencoder, far_starts, rollout_goals, noise, far_poses);
    try expectEqualSlices(f32, far_starts, far_poses[0..far_starts.len]);
    const first_sampled_row: usize = rollout_shape.rollouts;
    const sampled_rows: usize = far_poses.len / pose_width;
    for (first_sampled_row..sampled_rows) |sampled_row| {
        const sampled_pose: []const f32 = far_poses[sampled_row * pose_width ..][0..pose_width];
        for (sampled_pose, statistics.lowest, statistics.highest) |number, lowest, highest| {
            const is_inside: bool = number >= lowest and number <= highest;
            try expect(is_inside);
        }
    }
    // The far rollout's first chunk against the host's sampler, from the same start and noise: clipped as the
    // device's is.
    const far_noise: []const f32 = noise[code_width..][0..code_width];
    code_flow.sampleChunkHost(
        autoencoder,
        host_params,
        far_start,
        &free_goal,
        far_noise,
        code_statistics,
        statistics,
        sample_scratch,
        decode_scratch,
        host_chunk,
    );
    for (0..chunk_frames) |chunk_frame| {
        const device_at: usize = (1 + chunk_frame) * pose_block_floats + pose_width;
        const device_frame: []const f32 = far_poses[device_at..][0..pose_width];
        const host_frame: []const f32 = host_chunk[chunk_frame * pose_width ..][0..pose_width];
        for (host_frame, device_frame) |host_number, device_number| {
            try expectApproxEqAbs(host_number, device_number, 1.0e-4);
        }
    }
    // The same two rollouts asked to rise within a second, sampled as trained and then guided toward the goal
    // (`goal_guidance` 2.5: two passes a step, the rows and their free twins side by side): each guided rollout's first
    // chunk against the host's guided steps from the same noise and goal, and apart from the unguided chunk.
    const rise_goal: character_flow.RiseGoal = .{};
    const rise_numbers: [character_flow.FlowGoal.width]f32 = character_flow.FlowGoal.ofRise(rise_goal.ofSeconds(1));
    const goal_numbers: usize = character_flow.FlowGoal.width;
    const rise_starts: []f32 = try arena.alloc(f32, rollout_shape.rollouts * goal_numbers);
    for (0..rollout_shape.rollouts) |rollout| {
        @memcpy(rise_starts[rollout * goal_numbers ..][0..goal_numbers], &rise_numbers);
    }
    const asked_goals: character_flow_kit.RolloutGoals = .{
        .starts = rise_starts,
        .countdown_step = rise_goal.countdownStep(statistics.frame_seconds),
    };
    const asked_poses: []f32 = try arena.alloc(f32, code_flow.rolloutFramesFloats());
    try code_flow.sampleRollouts(gpa, &pipe, &autoencoder, starts, asked_goals, noise, asked_poses);
    code_flow.settings.goal_guidance = 2.5;
    const guided_poses: []f32 = try arena.alloc(f32, code_flow.rolloutFramesFloats());
    try code_flow.sampleRollouts(gpa, &pipe, &autoencoder, starts, asked_goals, noise, guided_poses);
    var guided_apart: f32 = 0;
    for (0..rollout_shape.rollouts) |rollout| {
        const frame_before: []const f32 = starts[rollout * pose_width ..][0..pose_width];
        const chunk_noise: []const f32 = noise[rollout * code_width ..][0..code_width];
        const chunk_goal: [character_flow.FlowGoal.width]f32 = asked_goals.goalAt(rollout, 1);
        code_flow.sampleChunkHost(
            autoencoder,
            host_params,
            frame_before,
            &chunk_goal,
            chunk_noise,
            code_statistics,
            statistics,
            sample_scratch,
            decode_scratch,
            host_chunk,
        );
        for (0..chunk_frames) |chunk_frame| {
            const device_at: usize = (1 + chunk_frame) * pose_block_floats + rollout * pose_width;
            const guided_frame: []const f32 = guided_poses[device_at..][0..pose_width];
            const asked_frame: []const f32 = asked_poses[device_at..][0..pose_width];
            const host_frame: []const f32 = host_chunk[chunk_frame * pose_width ..][0..pose_width];
            for (host_frame, guided_frame, asked_frame) |host_number, guided_number, asked_number| {
                try expectApproxEqAbs(host_number, guided_number, 1.0e-4);
                guided_apart = @max(guided_apart, @abs(guided_number - asked_number));
            }
        }
    }
    try expect(guided_apart > 1.0e-3);
    code_flow.settings.goal_guidance = 1;
    // THE MEAN FLOW STARTED FROM THE TRAINED FLOW (`uploadPlainWeights`), its jump's and gain's columns at zero
    // weights: sampled on the host in four jumps of a quarter, asked at a gain of 2.5 - which it cannot read yet - each
    // chunk the trained flow's four Euler steps', number for number.
    const plain_count: u32 = code_flow.network.parameter_count;
    try expectEqual(plain_count, warm_flow.plainWeightCount());
    const plain_weights: []const f32 = host_params[code_flow.network.params_start..][0..plain_count];
    try warm_flow.uploadPlainWeights(gpa, &pipe, plain_weights);
    try warm_flow.readWeights(gpa, &pipe, host_params);
    var warm_scratch: ChunkCodeFlow.SampleScratch = try .init(gpa, warm_flow);
    defer warm_scratch.deinit(gpa);
    const warm_chunk: []f32 = try arena.alloc(f32, code_settings.chunkWidth(pose_width));
    warm_flow.settings.goal_guidance = 2.5;
    for (0..rollout_shape.rollouts) |rollout| {
        const frame_before: []const f32 = starts[rollout * pose_width ..][0..pose_width];
        const chunk_noise: []const f32 = noise[rollout * code_width ..][0..code_width];
        const chunk_goal: [character_flow.FlowGoal.width]f32 = asked_goals.goalAt(rollout, 1);
        code_flow.sampleChunkHost(
            autoencoder,
            host_params,
            frame_before,
            &chunk_goal,
            chunk_noise,
            code_statistics,
            statistics,
            sample_scratch,
            decode_scratch,
            host_chunk,
        );
        warm_flow.sampleChunkHost(
            autoencoder,
            host_params,
            frame_before,
            &chunk_goal,
            chunk_noise,
            code_statistics,
            statistics,
            warm_scratch,
            decode_scratch,
            warm_chunk,
        );
        try expectEqualSlices(f32, host_chunk, warm_chunk);
    }
    // THE SHORTCUT, trained as the flow was - a quarter of every batch taught by the averaged network's half steps -
    // its loss finite; the averaged network started as the network's start and lagging behind it, moved by its follow
    // and less far than the network.
    try shortcut_flow.upload(gpa, &pipe, flow_goals, code_spreads, code_statistics.lowest, code_statistics.highest);
    const averaged: kit_mlp.KitSkipNetwork = shortcut_flow.averaged orelse return error.NoAveragedNetwork;
    const shortcut_count: u32 = shortcut_flow.network.parameter_count;
    const start_weights: []f32 = try arena.alloc(f32, shortcut_count);
    var start_request: compute_host.Compute(zn_mlp).RangeRequest(.params) =
        try pipe.requestRange(gpa, .params, averaged.params_start, shortcut_count);
    start_request.wait(start_weights);
    const shortcut_updates: u32 = 60;
    for (0..shortcut_updates) |_| {
        chunk_windows.drawTimescaled(random, timescale_spread, flow_windows);
        shortcut_flow.trainStep(&pipe, &autoencoder, flow_windows);
    }
    shortcut_flow.recordLoss(&pipe);
    try expect(zm.isFinite(try shortcut_flow.readLoss(gpa, &pipe)));
    const averaged_weights: []f32 = try arena.alloc(f32, shortcut_count);
    var averaged_request: compute_host.Compute(zn_mlp).RangeRequest(.params) =
        try pipe.requestRange(gpa, .params, averaged.params_start, shortcut_count);
    averaged_request.wait(averaged_weights);
    try shortcut_flow.readWeights(gpa, &pipe, host_params);
    const trained_weights: []const f32 = host_params[shortcut_flow.network.params_start..][0..shortcut_count];
    var averaged_moved: f32 = 0;
    var network_moved: f32 = 0;
    for (start_weights, averaged_weights, trained_weights) |start, average, trained| {
        averaged_moved += @abs(average - start);
        network_moved += @abs(trained - start);
    }
    report.print("  the shortcut's weights moved: {d:.4} by the network, {d:.4} by its average\n", .{
        network_moved,
        averaged_moved,
    });
    try expect(averaged_moved > 0 and averaged_moved < network_moved);
    // Its rollouts sampled in one step a chunk on the device, from the same starts and noise: each rollout's first
    // three chunks against the host's single step - the step's column read as the whole way, level 0.
    const shortcut_poses: []f32 = try arena.alloc(f32, shortcut_flow.rolloutFramesFloats());
    try shortcut_flow.sampleRollouts(gpa, &pipe, &autoencoder, starts, rollout_goals, noise, shortcut_poses);
    try expectEqualSlices(f32, starts, shortcut_poses[0..starts.len]);
    var shortcut_scratch: ChunkCodeFlow.SampleScratch = try .init(gpa, shortcut_flow);
    defer shortcut_scratch.deinit(gpa);
    for (0..rollout_shape.rollouts) |rollout| {
        for (0..3) |chunk| {
            const first_frame: usize = 1 + chunk * chunk_frames;
            const before_at: usize = (first_frame - 1) * pose_block_floats + rollout * pose_width;
            const frame_before: []const f32 = shortcut_poses[before_at..][0..pose_width];
            const noise_at: usize = chunk * code_block_floats + rollout * code_width;
            const chunk_noise: []const f32 = noise[noise_at..][0..code_width];
            shortcut_flow.sampleChunkHost(
                autoencoder,
                host_params,
                frame_before,
                &free_goal,
                chunk_noise,
                code_statistics,
                statistics,
                shortcut_scratch,
                decode_scratch,
                host_chunk,
            );
            for (0..chunk_frames) |chunk_frame| {
                const device_at: usize = (first_frame + chunk_frame) * pose_block_floats + rollout * pose_width;
                const device_frame: []const f32 = shortcut_poses[device_at..][0..pose_width];
                const host_frame: []const f32 = host_chunk[chunk_frame * pose_width ..][0..pose_width];
                for (host_frame, device_frame) |host_number, device_number| {
                    try expectApproxEqAbs(host_number, device_number, 1.0e-4);
                }
            }
        }
    }
    // THE MEAN FLOW, trained as the flow was - its first half of every batch jumping, each jump row taught through the
    // network's derivative along its path - its loss finite and its weights moved.
    try mean_flow.upload(gpa, &pipe, flow_goals, code_spreads, code_statistics.lowest, code_statistics.highest);
    const mean_count: u32 = mean_flow.network.parameter_count;
    const mean_start_weights: []f32 = try arena.alloc(f32, mean_count);
    var mean_start_request: compute_host.Compute(zn_mlp).RangeRequest(.params) =
        try pipe.requestRange(gpa, .params, mean_flow.network.params_start, mean_count);
    mean_start_request.wait(mean_start_weights);
    const mean_updates: u32 = 60;
    for (0..mean_updates) |_| {
        chunk_windows.drawTimescaled(random, timescale_spread, flow_windows);
        mean_flow.trainStep(&pipe, &autoencoder, flow_windows);
    }
    mean_flow.recordLoss(&pipe);
    const mean_loss: f32 = try mean_flow.readLoss(gpa, &pipe);
    try expect(zm.isFinite(mean_loss));
    try mean_flow.readWeights(gpa, &pipe, host_params);
    const mean_weights: []const f32 = host_params[mean_flow.network.params_start..][0..mean_count];
    var mean_moved: f32 = 0;
    for (mean_start_weights, mean_weights) |start, trained| {
        mean_moved += @abs(trained - start);
    }
    report.print("  the mean flow's loss {d:.4}, its weights moved {d:.4}\n", .{ mean_loss, mean_moved });
    try expect(mean_moved > 0);
    // Its rollouts sampled in one jump a chunk on the device, from the same starts and noise: each rollout's first
    // three chunks against the host's single jump - the jump's column the whole way, 1.
    const mean_poses: []f32 = try arena.alloc(f32, mean_flow.rolloutFramesFloats());
    try mean_flow.sampleRollouts(gpa, &pipe, &autoencoder, starts, rollout_goals, noise, mean_poses);
    try expectEqualSlices(f32, starts, mean_poses[0..starts.len]);
    var mean_scratch: ChunkCodeFlow.SampleScratch = try .init(gpa, mean_flow);
    defer mean_scratch.deinit(gpa);
    for (0..rollout_shape.rollouts) |rollout| {
        for (0..3) |chunk| {
            const first_frame: usize = 1 + chunk * chunk_frames;
            const before_at: usize = (first_frame - 1) * pose_block_floats + rollout * pose_width;
            const frame_before: []const f32 = mean_poses[before_at..][0..pose_width];
            const noise_at: usize = chunk * code_block_floats + rollout * code_width;
            const chunk_noise: []const f32 = noise[noise_at..][0..code_width];
            mean_flow.sampleChunkHost(
                autoencoder,
                host_params,
                frame_before,
                &free_goal,
                chunk_noise,
                code_statistics,
                statistics,
                mean_scratch,
                decode_scratch,
                host_chunk,
            );
            for (0..chunk_frames) |chunk_frame| {
                const device_at: usize = (first_frame + chunk_frame) * pose_block_floats + rollout * pose_width;
                const device_frame: []const f32 = mean_poses[device_at..][0..pose_width];
                const host_frame: []const f32 = host_chunk[chunk_frame * pose_width ..][0..pose_width];
                for (host_frame, device_frame) |host_number, device_number| {
                    try expectApproxEqAbs(host_number, device_number, 1.0e-4);
                }
            }
        }
    }
    // Asked to rise, at a gain of 1 and of 2.5 - each one pass a jump, the gain read from its column: at 2.5, each
    // rollout's first chunk against the host's, and apart from the same asked at 1.
    const mean_asked: []f32 = try arena.alloc(f32, mean_flow.rolloutFramesFloats());
    try mean_flow.sampleRollouts(gpa, &pipe, &autoencoder, starts, asked_goals, noise, mean_asked);
    mean_flow.settings.goal_guidance = 2.5;
    const mean_gained: []f32 = try arena.alloc(f32, mean_flow.rolloutFramesFloats());
    try mean_flow.sampleRollouts(gpa, &pipe, &autoencoder, starts, asked_goals, noise, mean_gained);
    var gained_apart: f32 = 0;
    for (0..rollout_shape.rollouts) |rollout| {
        const frame_before: []const f32 = starts[rollout * pose_width ..][0..pose_width];
        const chunk_noise: []const f32 = noise[rollout * code_width ..][0..code_width];
        const chunk_goal: [character_flow.FlowGoal.width]f32 = asked_goals.goalAt(rollout, 1);
        mean_flow.sampleChunkHost(
            autoencoder,
            host_params,
            frame_before,
            &chunk_goal,
            chunk_noise,
            code_statistics,
            statistics,
            mean_scratch,
            decode_scratch,
            host_chunk,
        );
        for (0..chunk_frames) |chunk_frame| {
            const device_at: usize = (1 + chunk_frame) * pose_block_floats + rollout * pose_width;
            const gained_frame: []const f32 = mean_gained[device_at..][0..pose_width];
            const asked_frame: []const f32 = mean_asked[device_at..][0..pose_width];
            const host_frame: []const f32 = host_chunk[chunk_frame * pose_width ..][0..pose_width];
            for (host_frame, gained_frame, asked_frame) |host_number, gained_number, asked_number| {
                try expectApproxEqAbs(host_number, gained_number, 1.0e-4);
                gained_apart = @max(gained_apart, @abs(gained_number - asked_number));
            }
        }
    }
    report.print("  the mean flow asked at a gain of 2.5 against 1: {d:.4} apart at most\n", .{gained_apart});
    try expect(gained_apart > 1.0e-3);
    mean_flow.settings.goal_guidance = 1;
    // The first rollout made a motion: every bone's place and turn finite.
    const bone_count: usize = prepared.skeleton.jointCount();
    var motion: character_flow.Motion = try .init(gpa, bone_count, rollout_shape.frames, 1.0 / 60.0);
    defer motion.deinit(gpa);
    const smoothed: character_flow_kit.PoseDisplay = .{ .smoothing = rollout_noise.smoothing };
    _ = try character_flow_kit.decodePoseRollout(gpa, statistics, poses, rollout_shape.rollouts, 0, smoothed, &motion);
    for (motion.local_positions, motion.local_rotations) |position, rotation| {
        try expect(zm.isFinite(position[0]) and zm.isFinite(position[1]) and zm.isFinite(position[2]));
        try expect(zm.isFinite(rotation[0]) and zm.isFinite(rotation[3]));
    }
}

test "gpu learn: the weighted PCA latent - the walk's principal axes, its poses through them and back on the device" {
    // Ten seconds of the tracking set's walk. Its weighted principal axes at full rank, on the host: each axis unit
    // and square to every other, zero on every still number, the variances largest first, the whole weighted variance
    // kept - and one axis more than the numbers that move refused. Then a weighted PCA of 24 axes as the autoencoder,
    // on the twin: every frame encoded on the device, each latent the frame's weighted projection onto the axes; the
    // latents normalised and decoded back into poses on the device; and the frames' mean weighted error,
    // sum over numbers of w (x - x')^2, exactly the variance of the axes left out - what makes them the best linear
    // code of 24 numbers.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const source: []const u8 = assets.walk_bvh.bytes();
    var take: character_flow.Take = try character_flow.readTake(gpa, source, .{});
    defer take.deinit(gpa);
    var prepared: character_flow.PreparedTake = try character_flow.prepareTake(gpa, take, .{});
    defer prepared.deinit(gpa);
    const ranges = [1]character_flow.TakeRange{.{ .prepared = &prepared, .first = 300, .count = 600 }};
    var statistics: character_flow.PoseStatistics = try .ofRanges(gpa, &ranges);
    defer statistics.deinit(gpa);
    var examples: character_flow.FlowExamples = try .ofRanges(gpa, statistics, &ranges);
    defer examples.deinit(gpa);
    const pose_width: u32 = @intCast(examples.width);
    const frame_count: u32 = @intCast(examples.frame_count);
    const weights: []f32 = try arena.alloc(f32, pose_width);
    try character_flow.writePoseWeights(statistics.layout, prepared.skeleton.names, weights);
    const spreads: []const f32 = statistics.spreads;
    const frames: []const f32 = examples.normalised;
    // The axes at full rank: as many as the numbers that move.
    var moving_count: usize = 0;
    for (spreads) |spread| {
        const is_moving: bool = spread >= character_flow.PoseStatistics.stillest_spread;
        moving_count += @intFromBool(is_moving);
    }
    var full: character_flow_kit.PrincipalAxes = try .ofFrames(gpa, frames, pose_width, weights, spreads, moving_count);
    defer full.deinit(gpa);
    try expectApproxEqAbs(@as(f64, 1), full.keptShare(), 1.0e-9);
    for (0..moving_count) |first| {
        const first_axis: []const f64 = full.axes[first * pose_width ..][0..pose_width];
        if (first > 0) {
            try expect(full.variances[first] <= full.variances[first - 1]);
        }
        for (first_axis, spreads) |axis_number, spread| {
            const is_still: bool = spread < character_flow.PoseStatistics.stillest_spread;
            try expect(!is_still or axis_number == 0);
        }
        for (first..moving_count) |second| {
            const second_axis: []const f64 = full.axes[second * pose_width ..][0..pose_width];
            var alignment: f64 = 0;
            for (first_axis, second_axis) |first_number, second_number| {
                alignment += first_number * second_number;
            }
            const expected_alignment: f64 = if (first == second) 1 else 0;
            try expectApproxEqAbs(expected_alignment, alignment, 1.0e-9);
        }
    }
    const one_too_many: usize = moving_count + 1;
    const refused: anyerror!character_flow_kit.PrincipalAxes =
        character_flow_kit.PrincipalAxes.ofFrames(gpa, frames, pose_width, weights, spreads, one_too_many);
    try expectError(error.MoreAxesThanMovingNumbers, refused);
    // A weighted PCA of 24 axes as the autoencoder on the twin, with room to decode every frame.
    const PoseAutoencoder: type = character_flow_kit.PoseAutoencoder(zn_mlp);
    const latent_width: u32 = 24;
    const settings: character_flow_kit.AutoencoderSettings = .{
        .kind = .weighted_pca,
        .latent_width = latent_width,
        .batch_pairs = 32,
    };
    var layout: kit_mlp.KitLayout = .{};
    var autoencoder: PoseAutoencoder = try .init(arena, &layout, frame_count, pose_width, settings, frame_count);
    try expectEqual(@as(usize, 1), autoencoder.encoder.layers.len);
    try expectEqual(@as(usize, 1), autoencoder.decoder.layers.len);
    try layout.checkFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    try autoencoder.upload(gpa, &pipe, frames, statistics, weights);
    try expect(autoencoder.pca_variance_kept > 0.5 and autoencoder.pca_variance_kept < 1);
    // Every frame encoded on the device: each latent number the frame's weighted projection onto its axis.
    const latents: []f32 = try arena.alloc(f32, frame_count * latent_width);
    try autoencoder.encodeFrames(gpa, &pipe, latents);
    for ([3]usize{ 0, 299, frame_count - 1 }) |frame| {
        const row: []const f32 = examples.rowOf(frame);
        for (0..latent_width) |axis| {
            const axis_numbers: []const f64 = full.axes[axis * pose_width ..][0..pose_width];
            var projection: f64 = 0;
            for (axis_numbers, row, weights, full.means) |axis_number, value, weight, mean| {
                const wide_weight: f64 = weight;
                projection += axis_number * @sqrt(wide_weight) * (value - mean);
            }
            try expectApproxEqAbs(projection, latents[frame * latent_width + axis], 1.0e-3);
        }
    }
    // The latents normalised, then every frame decoded on the device from its normalised latent.
    var latent_statistics: character_flow_kit.LatentStatistics = try .ofLatents(gpa, latents, latent_width);
    defer latent_statistics.deinit(gpa);
    try autoencoder.uploadLatentStatistics(gpa, &pipe, latent_statistics);
    pipe.uploadAt(.acts, autoencoder.latents_at, latent_statistics.normalised);
    const poses: []f32 = try arena.alloc(f32, frame_count * pose_width);
    try autoencoder.decodeRows(gpa, &pipe, autoencoder.latents_at, frame_count, poses);
    // The frames' mean weighted error: the variance of the axes left out.
    var error_sum: f64 = 0;
    for (0..frame_count) |frame| {
        const row: []const f32 = examples.rowOf(frame);
        const rebuilt: []const f32 = poses[frame * pose_width ..][0..pose_width];
        for (row, rebuilt, weights) |value, rebuilt_value, weight| {
            const gap: f64 = value - rebuilt_value;
            const wide_weight: f64 = weight;
            error_sum += wide_weight * gap * gap;
        }
    }
    const mean_error: f64 = error_sum / _f64(frame_count);
    var left_out_variance: f64 = 0;
    for (full.variances[latent_width..]) |variance| {
        left_out_variance += variance;
    }
    try expectApproxEqRel(left_out_variance, mean_error, 1.0e-3);
}

test "gpu learn: the reference's autoencoder and flow fit the trainer's buffers, with eight minute rollouts" {
    // The reference's settings - its autoencoder 329 -> 512 -> 256 -> 512 -> 329 over batches of 2,048 pairs, its flow
    // a 10 x 1,024 skip network over [z_bar | z_prev | goal | t] in the latent of 256, batches of 2,048, a frame a
    // sample - on 28,800 frames (the minute's takes and their mirror images hold a quarter of that), with room for
    // eight rollouts of 3,600 frames and their poses decoded: every buffer inside the headless trainer's lengths. The
    // rise goal's two inputs are read by every layer of the skip network, the joined rows carrying the input: 2 x (10 x
    // 1,024 + 256) weights more than the reference's 15,112,704. Then the flow in the settings' own form, chunks of
    // six frames in batches of 1,024: its network reads [the chunk | z_prev | goal | t], 1,795 numbers, at each of its
    // ten hidden layers and its output, and writes the chunk's 1,536 - 1,795 x (10 x 1,024 + 1,536) weights from the
    // input, 9 x 1,024^2 between the hidden layers, 1,024 x 1,536 into the output, the biases (10 x 1,024 + 1,536)
    // and the nine later layers' norms' gains and biases (18,432): 32,178,176. Inside the trainer's lengths too.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const PoseAutoencoder: type = character_flow_kit.PoseAutoencoder(zn_mlp);
    const KinematicFlow: type = character_flow_kit.KinematicFlow(zn_mlp);
    const frame_count: u32 = 8 * 3600;
    const rollout_shape: character_flow_kit.RolloutShape = .{ .rollouts = 8, .frames = 3600 };
    const decoded_rows: u32 = rollout_shape.rollouts * rollout_shape.frames;
    const reference_form: character_flow_kit.KinematicFlowSettings = .{
        .batch_rows = 2048,
        .chunk_frames = 1,
        .projection_frames = 1,
        .path_scaling = false,
    };
    var layout: kit_mlp.KitLayout = .{};
    const autoencoder: PoseAutoencoder = try .init(arena, &layout, frame_count, 329, .{}, decoded_rows);
    const latent_width: u32 = autoencoder.settings.latent_width;
    const kinematic_flow: KinematicFlow = .init(&layout, frame_count, latent_width, reference_form, rollout_shape);
    const autoencoder_parameters: u32 = autoencoder.decoder.paramsEnd() - autoencoder.encoder.paramsStart();
    try expectEqual(@as(u32, 600_649), autoencoder_parameters);
    // The state's three inputs (KL1) feed each of the ten hidden layers of 1,024 and the output's one frame of 256.
    try expectEqual(@as(u32, 15_112_704 + 20_992 + 3 * (10 * 1_024 + 256)), kinematic_flow.network.parameter_count);
    try expect(layout.params_floats <= trainer_sizes.params_len);
    try expect(layout.acts_floats <= trainer_sizes.acts_len);
    try expect(layout.dacts_floats <= trainer_sizes.dacts_len);
    // The settings' own form.
    var chunked_layout: kit_mlp.KitLayout = .{};
    const chunked_autoencoder: PoseAutoencoder = try .init(arena, &chunked_layout, frame_count, 329, .{}, decoded_rows);
    try expectEqual(latent_width, chunked_autoencoder.settings.latent_width);
    const chunked_flow: KinematicFlow = .init(&chunked_layout, frame_count, latent_width, .{}, rollout_shape);
    try expectEqual(@as(u32, 6), chunked_flow.settings.chunk_frames);
    // The state's three inputs (KL1) feed each of the ten hidden layers of 1,024 and the output's six frames of 256.
    try expectEqual(@as(u32, 32_178_176 + 3 * (10 * 1_024 + 6 * 256)), chunked_flow.network.parameter_count);
    try expect(chunked_layout.params_floats <= trainer_sizes.params_len);
    try expect(chunked_layout.acts_floats <= trainer_sizes.acts_len);
    try expect(chunked_layout.dacts_floats <= trainer_sizes.dacts_len);
}

test "gpu learn: a pool of the table's last rows drawn at its share, each side uniformly within itself" {
    const gpa: Allocator = testing_allocator;
    const ExampleWindows: type = character_flow_kit.ExampleWindows;
    // Three ranges of 10, 10 and 80 rows, their pairs as a table lays them: 9 + 9 + 79. The third, from row 20, the
    // pool - takes laid after the others.
    const range_rows = [3]u32{ 10, 10, 80 };
    const pair_count: usize = 97;
    var previous_rows: [pair_count]u32 = undefined;
    var next_rows: [pair_count]u32 = undefined;
    var pair: usize = 0;
    var range_first: u32 = 0;
    for (range_rows) |rows| {
        for (1..rows) |offset| {
            const row: u32 = range_first + _u32(offset);
            previous_rows[pair] = row - 1;
            next_rows[pair] = row;
            pair += 1;
        }
        range_first += rows;
    }
    try expectEqual(pair_count, pair);
    var windows: ExampleWindows = try .init(gpa, &previous_rows, &next_rows, 1);
    defer windows.deinit(gpa);
    const pool_share: f32 = 0.3;
    windows.poolLastRows(20, pool_share);
    try expectEqual(@as(usize, 18), windows.pool_first);
    // Many windows drawn: the pool's share of them its share, whatever its 79 pairs against the others' 18.
    var generator: Random.DefaultPrng = .init(5);
    const draw_count: usize = 200_000;
    const first_rows: []u32 = try gpa.alloc(u32, draw_count);
    defer gpa.free(first_rows);
    windows.drawFirstRows(generator.random(), first_rows);
    var row_draws: [100]u32 = @splat(0);
    for (first_rows) |row| {
        row_draws[row] += 1;
    }
    var pool_draws: u32 = 0;
    for (row_draws[20..]) |draws| {
        pool_draws += draws;
    }
    const drawn_share: f32 = _f32(pool_draws) / _f32(draw_count);
    try expect(@abs(drawn_share - pool_share) < 0.01);
    // Each side uniform within itself: every pair's first row near its side's share over its side's pairs.
    for (previous_rows) |row| {
        const is_pool: bool = row >= 20;
        const side_pairs: f32 = if (is_pool) 79 else 18;
        const side_share: f32 = if (is_pool) pool_share else 1 - pool_share;
        const expected: f32 = side_share / side_pairs * _f32(draw_count);
        try expect(@abs(_f32(row_draws[row]) - expected) < 0.15 * expected);
    }
    // A pool with no window in it draws as no pool, number for number.
    var plain: ExampleWindows = try .init(gpa, &previous_rows, &next_rows, 1);
    defer plain.deinit(gpa);
    var empty_pool: ExampleWindows = try .init(gpa, &previous_rows, &next_rows, 1);
    defer empty_pool.deinit(gpa);
    empty_pool.poolLastRows(1000, pool_share);
    var plain_generator: Random.DefaultPrng = .init(9);
    var empty_generator: Random.DefaultPrng = .init(9);
    var plain_rows: [64]u32 = undefined;
    var empty_rows: [64]u32 = undefined;
    plain.drawFirstRows(plain_generator.random(), &plain_rows);
    empty_pool.drawFirstRows(empty_generator.random(), &empty_rows);
    try expectEqualSlices(u32, &plain_rows, &empty_rows);
}

test "gpu learn: a share of a pool's windows drawn where its ranges begin" {
    const gpa: Allocator = testing_allocator;
    const ExampleWindows: type = character_flow_kit.ExampleWindows;
    // A range of 30 rows, then the pool: ranges of 11, 5 and 21 rows. Read in chunks of four, the second pool range
    // holds one window, and the ranges begin at rows 30, 41 and 46.
    const range_rows = [4]u32{ 30, 11, 5, 21 };
    const pool_begins = [3]u32{ 30, 41, 46 };
    const pair_count: usize = 63;
    var previous_rows: [pair_count]u32 = undefined;
    var next_rows: [pair_count]u32 = undefined;
    var pair: usize = 0;
    var range_first: u32 = 0;
    for (range_rows) |rows| {
        for (1..rows) |offset| {
            const row: u32 = range_first + _u32(offset);
            previous_rows[pair] = row - 1;
            next_rows[pair] = row;
            pair += 1;
        }
        range_first += rows;
    }
    try expectEqual(pair_count, pair);
    var windows: ExampleWindows = try .init(gpa, &previous_rows, &next_rows, 4);
    defer windows.deinit(gpa);
    const pool_share: f32 = 0.5;
    const starts_share: f32 = 0.6;
    windows.poolLastRows(30, pool_share);
    try windows.drawPoolStarts(gpa, starts_share);
    try expectEqual(pool_begins.len, windows.pool_starts.len);
    var generator: Random.DefaultPrng = .init(11);
    const draw_count: usize = 200_000;
    const first_rows: []u32 = try gpa.alloc(u32, draw_count);
    defer gpa.free(first_rows);
    windows.drawFirstRows(generator.random(), first_rows);
    var row_draws: [67]u32 = @splat(0);
    for (first_rows) |row| {
        row_draws[row] += 1;
    }
    // The pool's windows: 7 of 11 rows, 1 of 5, 17 of 21. Each is drawn evenly for what is left of the pool's share,
    // and the three that begin a range share the rest between them.
    const pool_windows: f32 = 7 + 1 + 17;
    const evenly: f32 = pool_share * (1 - starts_share) / pool_windows;
    const at_a_start: f32 = evenly + pool_share * starts_share / _f32(pool_begins.len);
    for ([_]u32{ 31, 36, 47, 62 }) |row| {
        try expect(@abs(_f32(row_draws[row]) / _f32(draw_count) - evenly) < 0.1 * evenly);
    }
    for (pool_begins) |row| {
        try expect(@abs(_f32(row_draws[row]) / _f32(draw_count) - at_a_start) < 0.05 * at_a_start);
    }
    // A chunk of four never begins in the last four rows of a range.
    for ([_]u32{ 37, 40, 42, 45, 63, 66 }) |row| {
        try expectEqual(@as(u32, 0), row_draws[row]);
    }
}

test "gpu learn: the chunk code's paired pool - drawn among its paired windows alone, at speed 1, each its noise" {
    const gpa: Allocator = testing_allocator;
    const ExampleWindows: type = character_flow_kit.ExampleWindows;
    const PairedWindow: type = character_flow_kit.PairedWindow;
    const TimescaledWindow: type = character_flow_kit.TimescaledWindow;
    // Two ranges of 40 rows, the second the pool, read in chunks of four; three of its windows paired, the noise
    // table's rows 2, 0 and 1.
    const range_rows = [2]u32{ 40, 40 };
    const pair_count: usize = 78;
    var previous_rows: [pair_count]u32 = undefined;
    var next_rows: [pair_count]u32 = undefined;
    var pair: usize = 0;
    var range_first: u32 = 0;
    for (range_rows) |rows| {
        for (1..rows) |offset| {
            const row: u32 = range_first + _u32(offset);
            previous_rows[pair] = row - 1;
            next_rows[pair] = row;
            pair += 1;
        }
        range_first += rows;
    }
    const paired = [3]PairedWindow{
        .{ .first_row = 44, .noise_row = 2 },
        .{ .first_row = 48, .noise_row = 0 },
        .{ .first_row = 52, .noise_row = 1 },
    };
    var windows: ExampleWindows = try .init(gpa, &previous_rows, &next_rows, 4);
    defer windows.deinit(gpa);
    const pool_share: f32 = 0.25;
    windows.poolLastRows(40, pool_share);
    windows.pairPool(&paired);
    var generator: Random.DefaultPrng = .init(3);
    const draw_count: usize = 40_000;
    const drawn: []TimescaledWindow = try gpa.alloc(TimescaledWindow, draw_count);
    defer gpa.free(drawn);
    windows.drawTimescaled(generator.random(), 0.1, drawn);
    // The pool's share drawn among the paired windows, each its noise and at the data's speed; the rest from the
    // first range, at their drawn speeds, with no noise of their own; no other window of the pool ever drawn.
    var paired_draws: [3]u32 = @splat(0);
    var sped_windows: u32 = 0;
    for (drawn) |window| {
        const first_row: u32 = @trunc(window.first_row);
        if (window.noise_row < 0) {
            try expect(first_row < 40);
            sped_windows += @intFromBool(window.speed != 1);
            continue;
        }
        const pairing: usize = for (paired, 0..) |candidate, index| {
            if (candidate.first_row == first_row) {
                break index;
            }
        } else return error.NotAPairedWindow;
        try expectEqual(_f32(paired[pairing].noise_row), window.noise_row);
        try expectEqual(@as(f32, 1), window.speed);
        paired_draws[pairing] += 1;
    }
    var pool_draws: u32 = 0;
    for (paired_draws) |draws| {
        pool_draws += draws;
        const expected: f32 = pool_share / 3 * _f32(draw_count);
        try expect(@abs(_f32(draws) - expected) < 0.1 * expected);
    }
    const drawn_share: f32 = _f32(pool_draws) / _f32(draw_count);
    try expect(@abs(drawn_share - pool_share) < 0.01);
    try expect(sped_windows > draw_count / 2);
}

test "gpu learn: both spaces' flows fit the trainer's buffers on a night's takes, with its rollouts and probes" {
    // A night's flow phase as the trainer lays it (`FlowNetworks.init`), in each space at the settings' own sizes: the
    // minute's takes, the get-up database's five and 32 falls carried into rises, each with its mirror image - about
    // a hundred thousand frames, taken here as 140,000 - and room for 24 rollouts of 20 s (601 frames), which the
    // curve and the get-up probes sample in too. The chunk code: the chunk autoencoder's table of every frame, its two
    // networks of two layers of 1,024, the flow over its codes 10 x 1,024. The frame latent: the pose autoencoder's
    // table, its latents and the rollouts' decoded rows, the flow in chunks of six. Every buffer inside the headless
    // trainer's lengths.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const frame_count: u32 = 140_000;
    const pose_width: u32 = 329;
    const rollout_shape: character_flow_kit.RolloutShape = .{ .rollouts = 24, .frames = 601 };
    const ChunkAutoencoder: type = character_flow_kit.ChunkAutoencoder(zn_mlp);
    const ChunkCodeFlow: type = character_flow_kit.ChunkCodeFlow(zn_mlp);
    var chunk_layout: kit_mlp.KitLayout = .{};
    const chunk_autoencoder: ChunkAutoencoder = try .init(arena, &chunk_layout, frame_count, pose_width, .{});
    const code_flow: ChunkCodeFlow = .init(&chunk_layout, chunk_autoencoder, .{}, rollout_shape);
    try expect(code_flow.network.parameter_count > 10_000_000);
    try expect(chunk_layout.params_floats <= trainer_sizes.params_len);
    try expect(chunk_layout.acts_floats <= trainer_sizes.acts_len);
    try expect(chunk_layout.dacts_floats <= trainer_sizes.dacts_len);
    const PoseAutoencoder: type = character_flow_kit.PoseAutoencoder(zn_mlp);
    const KinematicFlow: type = character_flow_kit.KinematicFlow(zn_mlp);
    const decoded_rows: u32 = rollout_shape.rollouts * rollout_shape.frames;
    var latent_layout: kit_mlp.KitLayout = .{};
    const autoencoder: PoseAutoencoder = try .init(arena, &latent_layout, frame_count, pose_width, .{}, decoded_rows);
    const latent_width: u32 = autoencoder.settings.latent_width;
    const frame_flow: KinematicFlow = .init(&latent_layout, frame_count, latent_width, .{}, rollout_shape);
    // The state's three inputs (KL1) feed each of the ten hidden layers of 1,024 and the output's six frames of 256.
    try expectEqual(@as(u32, 32_178_176 + 3 * (10 * 1_024 + 6 * 256)), frame_flow.network.parameter_count);
    try expect(latent_layout.params_floats <= trainer_sizes.params_len);
    try expect(latent_layout.acts_floats <= trainer_sizes.acts_len);
    try expect(latent_layout.dacts_floats <= trainer_sizes.dacts_len);
}

test "gpu learn: the kinematic flow learns a walk's next frames - its loss falls, its device rollouts the host's" {
    // A small flow - two layers of 16, batches of 16, a frame a sample: the twin's parameters hold 2^18, and the output
    // layer alone, reading [h | x], is 677 x 329 - each frame a third of the way to its projection, the path's point
    // scaled, on four seconds of the tracking set's walk, on the twin: 60 updates, the loss over the first ten against
    // the last ten. The loss starts near twice the mean of the spreads' squares - the target P - z~ has a variance of
    // about 2 spread^2 a number, and the first velocities are small - and falls as the network learns where each frame
    // goes: never to zero, as the noised condition leaves the next frame uncertain. Each frame's rise goal is its own
    // (`character_flow.writeRiseGoals`): a walk is up throughout. Then three rollouts of half a second sampled side by
    // side on the device, the noise drifting, one free and two asked to rise: each of their first frames against the
    // host's sampler from the same noise, the device's frame before and the countdown at that frame (within 1e-4),
    // every frame inside the data's range; one decoded, written as a capture and read back as a take - every frame
    // finite, the skeleton the walk's, the hips above the floor and below two metres.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const source: []const u8 = assets.walk_bvh.bytes();
    var take: character_flow.Take = try character_flow.readTake(gpa, source, .{});
    defer take.deinit(gpa);
    var prepared: character_flow.PreparedTake = try character_flow.prepareTake(gpa, take, .{});
    defer prepared.deinit(gpa);
    const ranges = [1]character_flow.TakeRange{.{ .prepared = &prepared, .first = 300, .count = 240 }};
    var statistics: character_flow.PoseStatistics = try .ofRanges(gpa, &ranges);
    defer statistics.deinit(gpa);
    var examples: character_flow.FlowExamples = try .ofRanges(gpa, statistics, &ranges);
    defer examples.deinit(gpa);
    const KinematicFlow: type = character_flow_kit.KinematicFlow(zn_mlp);
    const settings: character_flow_kit.KinematicFlowSettings = .{
        .hidden_width = 16,
        .depth = 2,
        // T2b (Dec 6): 150 updates of 64 rows took 236 s on Zig's own backend in Debug - each update multiplies the
        // 677 x 329 output layer by every row, nine tenths of the test - where 60 of 16 do a tenth of that work.
        .batch_rows = 16,
        .training_steps = 60,
        .learning_rate = 3.0e-3,
        .chunk_frames = 1,
        .projection_frames = 3,
        .path_scaling = true,
    };
    // Half a second each: nothing is checked past the eighth frame but every frame's range, and the decode.
    const rollout_shape: character_flow_kit.RolloutShape = .{ .rollouts = 3, .frames = 30 };
    const pose_width: u32 = @intCast(examples.width);
    const frame_count: u32 = @intCast(examples.frame_count);
    var layout: kit_mlp.KitLayout = .{};
    var kinematic_flow: KinematicFlow = .init(&layout, frame_count, pose_width, settings, rollout_shape);
    try layout.checkFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const normalised: []const f32 = examples.normalised;
    // The walk's rise goals, from its own head: it stands throughout, so its frames are up and staying up - (0, 1) -
    // but its last second's, whose hold is past the range's end: none.
    const head: usize = prepared.skeleton.jointNamed("Head") orelse return error.NoHead;
    const heights: []f32 = try arena.alloc(f32, frame_count);
    try character_flow.rangesHeadHeights(gpa, &ranges, head, heights);
    const standing_head: f32 = try character_flow.standingHeadHeight(gpa, heights);
    const goals: []f32 = try arena.alloc(f32, frame_count * character_flow.FlowGoal.width);
    const range_counts = [1]usize{frame_count};
    const rise_goal: character_flow.RiseGoal = .{};
    const goal_counts: character_flow.RiseGoalCounts =
        character_flow.writeRiseGoals(heights, &range_counts, standing_head, .{}, rise_goal, 1.0 / 60.0, goals);
    try expectEqual(@as(usize, 0), goal_counts.rising);
    try expectEqual(@as(usize, 180), goal_counts.up);
    const statistics_spreads: []const f32 = statistics.spreads;
    const lowest: []const f32 = statistics.lowest;
    const highest: []const f32 = statistics.highest;
    try kinematic_flow.upload(gpa, &pipe, normalised, goals, statistics_spreads, lowest, highest);
    var generator: Random.DefaultPrng = .init(5);
    const random: Random = generator.random();
    const previous_rows: []const u32 = examples.previous_rows;
    const next_rows: []const u32 = examples.next_rows;
    var windows: character_flow_kit.ExampleWindows = try .init(gpa, previous_rows, next_rows, settings.chunk_frames);
    defer windows.deinit(gpa);
    const batch_first_rows: []u32 = try arena.alloc(u32, settings.batch_rows);
    const table_scratch: []f32 = try arena.alloc(f32, settings.batch_rows);
    var first_losses: f32 = 0;
    var last_losses: f32 = 0;
    const measured_updates: u32 = 10;
    for (0..settings.training_steps) |step| {
        windows.drawFirstRows(random, batch_first_rows);
        kinematic_flow.trainStep(&pipe, batch_first_rows, table_scratch);
        kinematic_flow.recordLoss(&pipe);
        const loss: f32 = try kinematic_flow.readLoss(gpa, &pipe);
        try expect(zm.isFinite(loss));
        if (step < measured_updates) {
            first_losses += loss;
        }
        if (step + measured_updates >= settings.training_steps) {
            last_losses += loss;
        }
    }
    var spreads_square_sum: f64 = 0;
    for (statistics.spreads) |spread| {
        spreads_square_sum += spread * spread;
    }
    const mean_spread_square: f64 = spreads_square_sum / _f32(pose_width);
    // Measured: the spreads' squares 2.64 on average; at 60 updates of 16 rows (T2b, Dec 6) the loss 6.04 a number
    // over the first ten updates, 3.21 over the last - nearly half gone (150 of 64 rows: 5.33, then 1.78). Printed by
    // `-Dtest-report`.
    const first_loss: f32 = first_losses / _f32(measured_updates);
    const last_loss: f32 = last_losses / _f32(measured_updates);
    report.print("\n  the kinematic flow, {d} updates of {d} rows: the loss {d:.2} a number over the first ten, " ++
        "{d:.2} over the last\n", .{ settings.training_steps, settings.batch_rows, first_loss, last_loss });
    try expect(first_losses > 1.5 * mean_spread_square * _f32(measured_updates));
    try expect(last_losses < 0.75 * first_losses);
    // Three rollouts side by side, from three frames of the walk.
    const rollouts: usize = rollout_shape.rollouts;
    const block_floats: usize = rollouts * pose_width;
    const start_rows = [3]usize{ 0, 100, 200 };
    const starts: []f32 = try arena.alloc(f32, block_floats);
    for (start_rows, 0..) |start_row, rollout| {
        @memcpy(starts[rollout * pose_width ..][0..pose_width], examples.rowOf(start_row));
    }
    const rollout_noise: character_flow_kit.RolloutNoise = .{ .persistence = 0.9, .smoothing = 0.75 };
    const noise: []f32 = try arena.alloc(f32, kinematic_flow.rolloutNoiseFloats());
    kinematic_flow.drawRolloutNoise(rollout_noise, random, noise);
    const frames: []f32 = try arena.alloc(f32, kinematic_flow.rolloutFramesFloats());
    // The first rollout free, then asked to dance from its fourth frame (`state_changes`: the goals written again
    // before that chunk); the second asked to rise in 2 s and to be on the ground (KL1); the third to rise in a
    // twentieth of a second - whose countdown reaches zero by its fourth frame and holds there.
    const rollout_goal_starts = [3][character_flow.FlowGoal.width]f32{
        character_flow.FlowGoal.none,
        character_flow.FlowGoal.of(rise_goal.ofSeconds(2), .ground),
        character_flow.FlowGoal.ofRise(rise_goal.ofSeconds(0.05)),
    };
    const dance_change = [_]character_flow_kit.RolloutGoals.StateChange{.{ .rollout = 0, .frame = 4, .state = .dance }};
    const rollout_goals: character_flow_kit.RolloutGoals = .{
        .starts = @ptrCast(&rollout_goal_starts),
        .countdown_step = rise_goal.countdownStep(1.0 / 60.0),
        .state_changes = &dance_change,
    };
    try expectEqual(character_flow.FlowGoal.none, rollout_goals.goalAt(0, 3));
    try expectEqual(character_flow.FlowGoal.ofState(.dance), rollout_goals.goalAt(0, 5));
    const asked_ground: [character_flow.FlowGoal.width]f32 = rollout_goals.goalAt(1, 5);
    try expectApproxEqAbs(@as(f32, 0.5 - 5.0 / 240.0), asked_ground[0], 1.0e-6);
    const ground_numbers: [character_flow.BodyState.count]f32 = character_flow.BodyState.ground.oneHot();
    try expectEqualSlices(f32, &ground_numbers, asked_ground[character_flow.FlowGoal.state_column..]);
    try expectEqual(character_flow.FlowGoal.ofRise(.{ 0, 1 }), rollout_goals.goalAt(2, 5));
    try kinematic_flow.sampleRollouts(gpa, &pipe, starts, rollout_goals, noise, frames);
    // Their first frames against the host's sampler, each from the device's frame before and its goal at that frame.
    const host_params: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(host_params, 0);
    try kinematic_flow.readWeights(gpa, &pipe, host_params);
    var scratch: KinematicFlow.SampleScratch = try .init(gpa, kinematic_flow);
    defer scratch.deinit(gpa);
    const next: []f32 = try arena.alloc(f32, pose_width);
    const compared_frames: usize = 8;
    for (0..rollouts) |rollout| {
        for (1..compared_frames) |frame| {
            const previous: []const f32 = frames[(frame - 1) * block_floats + rollout * pose_width ..][0..pose_width];
            const frame_noise: []const f32 = noise[(frame - 1) * block_floats + rollout * pose_width ..][0..pose_width];
            const frame_goal: [character_flow.FlowGoal.width]f32 = rollout_goals.goalAt(rollout, @intCast(frame));
            const spreads: []const f32 = statistics.spreads;
            kinematic_flow.sampleHost(
                host_params,
                previous,
                &frame_goal,
                frame_noise,
                spreads,
                lowest,
                highest,
                scratch,
                next,
            );
            const device_frame: []const f32 = frames[frame * block_floats + rollout * pose_width ..][0..pose_width];
            for (next, device_frame) |host_number, device_number| {
                try expectApproxEqAbs(host_number, device_number, 1.0e-4);
            }
        }
    }
    for (0..rollout_shape.frames) |frame| {
        const block: []const f32 = frames[frame * block_floats ..][0..block_floats];
        for (block, 0..) |number, index| {
            const column: usize = index % pose_width;
            try expect(zm.isFinite(number));
            try expect(number >= statistics.lowest[column] and number <= statistics.highest[column]);
        }
    }
    // THE SAME FLOW AS A SAMPLER ALONE (`initSampler`: no table, no optimiser, passes of the rollouts' rows), laid from
    // the pipe's start over the trained flow's own regions - the twin's parameters hold one network of this size -
    // given the trained weights and the statistics (`uploadSampling`): the same rollouts, frame for frame.
    var sampler_layout: kit_mlp.KitLayout = .{};
    const sampler: KinematicFlow = .initSampler(&sampler_layout, pose_width, settings, rollout_shape);
    try sampler_layout.checkFitsKit(zn_mlp);
    try expect(sampler.optimizer == null);
    try expectEqual(kinematic_flow.network.parameter_count, sampler.network.parameter_count);
    try expect(sampler_layout.acts_floats < layout.acts_floats);
    const trained_weights: []const f32 =
        host_params[kinematic_flow.network.params_start..][0..kinematic_flow.network.parameter_count];
    sampler.uploadSampling(&pipe, statistics_spreads, lowest, highest);
    sampler.uploadWeights(&pipe, trained_weights);
    const sampler_frames: []f32 = try arena.alloc(f32, sampler.rolloutFramesFloats());
    try sampler.sampleRollouts(gpa, &pipe, starts, rollout_goals, noise, sampler_frames);
    try expectEqualSlices(f32, frames, sampler_frames);
    // The first rollout decoded and shown as the reference's controller shows it - the pose smoothed, the feet locked
    // and the legs reaching them on Geno's bind pose's floor - written as a capture and read back as a take.
    const rollout_frames: usize = rollout_shape.frames;
    var motion: character_flow.Motion = try .init(gpa, prepared.skeleton.jointCount(), rollout_frames, 1.0 / 60.0);
    defer motion.deinit(gpa);
    const bind_source: []const u8 = assets.geno_bind.bytes();
    const feet: character_flow.FeetRig = try .ofSkeleton(gpa, prepared.skeleton, bind_source, .{});
    const shown: character_flow_kit.PoseDisplay = .{ .smoothing = rollout_noise.smoothing, .feet = feet };
    // Every number inside the takes (above): every frame holds a pose, and every frame is decoded.
    try expectEqual(rollout_frames, try character_flow_kit.decodePoseRollout(
        gpa,
        statistics,
        frames,
        rollouts,
        0,
        shown,
        &motion,
    ));
    var capture: codecs.bvh.Data = try character_flow.captureOfMotion(gpa, take.skeleton, motion);
    defer capture.deinit();
    const capture_text: []u8 = try codecs.bvh.encode(gpa, capture);
    defer gpa.free(capture_text);
    var read_back: character_flow.Take = try character_flow.readTake(gpa, capture_text, .{});
    defer read_back.deinit(gpa);
    try expectEqual(rollout_frames, read_back.frame_count);
    try expectEqual(take.skeleton.jointCount(), read_back.skeleton.jointCount());
    for (0..rollout_frames) |frame| {
        const hips: Vec = read_back.local_positions[read_back.at(frame, 0)];
        try expect(zm.isFinite(hips[0]) and zm.isFinite(hips[2]));
        try expect(hips[1] > 0 and hips[1] < 2);
    }
    // THE FLOW GOING ON WHERE AN EARLIER START ENDED, 45 of its 60 updates taken: the 46th's rate, a quarter of the
    // peak, which Adam's first step moves the farthest weight by (as the chunk code's flow, in the stick's test).
    try kinematic_flow.upload(gpa, &pipe, normalised, goals, statistics_spreads, lowest, highest);
    kinematic_flow.goOnFrom(45);
    try kinematic_flow.readWeights(gpa, &pipe, host_params);
    const weights_before: []const f32 = try arena.dupe(f32, host_params);
    kinematic_flow.trainStep(&pipe, batch_first_rows, table_scratch);
    try kinematic_flow.readWeights(gpa, &pipe, host_params);
    const quarter_rate: f32 = 0.25 * settings.learning_rate;
    try expectApproxEqRel(quarter_rate, farthestMove(weights_before, host_params), 0.05);
}

test "gpu learn: a flow file's shape - its counts in the file's order, each the setting it is named for (B694)" {
    // A flow's file keeps its shape as counts (`kit_mlp.NetworkFile`), and the shape's fields are their order: a
    // field moved would read every file written before as another shape. Each shape's counts, by place, against the
    // settings each field is named for - set here to numbers that differ.
    const flow_shape: character_flow_kit.KinematicFlowShape = .{
        .frame_width = 11,
        .goal_width = 5,
        .hidden_width = 64,
        .depth = 3,
        .chunk_frames = 6,
        .projection_frames = 2,
        .path_scaling = 1,
    };
    try expectEqual([7]u32{ 11, 5, 64, 3, 6, 2, 1 }, flow_shape.counts());
    const code_shape: character_flow_kit.CodeFlowShape = .{
        .code_width = 128,
        .pose_width = 329,
        .goal_width = 5,
        .hidden_width = 1024,
        .depth = 10,
        .path_scaling = 1,
        .shortcut_levels = 4,
        .mean_flow = 0,
        .goal_gain_column = 1,
        .answers = 2,
        .unit_inputs = 1,
    };
    try expectEqual([11]u32{ 128, 329, 5, 1024, 10, 1, 4, 0, 1, 2, 1 }, code_shape.counts());
}

test "gpu learn: a flow from before the states, widened, computes what it did whatever state it is asked (KL6)" {
    // A small flow - frames of six numbers, chunks of two, two layers of eight - and its network as a file from before
    // Dec 8 kept it: the goal the rise goal's two numbers alone (`statelessWeightShape`). Its drawn weights widened
    // (`widenStatelessWeights`): on the host, the wide network given the narrow one's input row with any state in the
    // three inserted columns, after the rise goal's, writes exactly the narrow one's output.
    const gpa: Allocator = testing_allocator;
    const SkipNetwork = kit_mlp.KitSkipNetwork;
    const KinematicFlow: type = character_flow_kit.KinematicFlow(zn_mlp);
    const frame_width: u32 = 6;
    const settings: character_flow_kit.KinematicFlowSettings = .{
        .hidden_width = 8,
        .depth = 2,
        .chunk_frames = 2,
        .projection_frames = 1,
    };
    const rollout_shape: character_flow_kit.RolloutShape = .{ .rollouts = 1, .frames = 5 };
    var flow_layout: kit_mlp.KitLayout = .{};
    const kinematic_flow: KinematicFlow = .init(&flow_layout, 10, frame_width, settings, rollout_shape);
    const wide_shape: SkipNetwork.Shape = kinematic_flow.network.shape;
    // The input row: the chunk's two frames, the frame before, the goal's five numbers, the time.
    try expectEqual(@as(u32, 3 * frame_width + 5 + 1), wide_shape.input_width);
    var narrow_shape: SkipNetwork.Shape = wide_shape;
    narrow_shape.input_width -= character_flow.BodyState.count;
    var narrow_layout: kit_mlp.KitLayout = .{};
    const narrow: SkipNetwork = .reserve(&narrow_layout, narrow_shape, 1);
    var wide_layout: kit_mlp.KitLayout = .{};
    const wide: SkipNetwork = .reserve(&wide_layout, wide_shape, 1);
    try expectEqual(narrow.parameter_count, kinematic_flow.statelessWeightCount());
    // The file's shape: the flow's own, the goal's width the rise goal's.
    var file_shape: character_flow_kit.KinematicFlowShape = kinematic_flow.weightShape();
    try expectEqual(@as(u32, 5), file_shape.goal_width);
    file_shape.goal_width = character_flow.RiseGoal.width;
    try expectEqual(file_shape, kinematic_flow.statelessWeightShape());
    const narrow_params: []f32 = try gpa.alloc(f32, narrow.parameter_count);
    defer gpa.free(narrow_params);
    var generator: Random.DefaultPrng = .init(41);
    const random: Random = generator.random();
    for (narrow_params) |*number| {
        number.* = random.floatNorm(f32) * 0.5;
    }
    const wide_params: []f32 = try gpa.alloc(f32, wide.parameter_count);
    defer gpa.free(wide_params);
    kinematic_flow.widenStatelessWeights(narrow_params, wide_params);
    var narrow_scratch: SkipNetwork.HostScratch = try .init(gpa, narrow_shape);
    defer narrow_scratch.deinit(gpa);
    var wide_scratch: SkipNetwork.HostScratch = try .init(gpa, wide_shape);
    defer wide_scratch.deinit(gpa);
    // The narrow row: 18 numbers of frames, the rise goal (a rise a quarter of the cap away), the time.
    var narrow_input: [3 * frame_width + 2 + 1]f32 = undefined;
    for (&narrow_input, 0..) |*number, column| {
        number.* = 0.1 * _f32(column) - 0.7;
    }
    narrow_input[3 * frame_width] = 0.25;
    narrow_input[3 * frame_width + 1] = 1;
    const narrow_output: []f32 = try gpa.alloc(f32, narrow_shape.output_width);
    defer gpa.free(narrow_output);
    narrow.forwardHost(narrow_params, &narrow_input, narrow_scratch, narrow_output);
    const wide_output: []f32 = try gpa.alloc(f32, wide_shape.output_width);
    defer gpa.free(wide_output);
    const asked_states = [4]?character_flow.BodyState{ null, .normal, .ground, .dance };
    for (asked_states) |asked| {
        // The wide row: the narrow one's frames and rise goal, the state asked, the time.
        var wide_input: [3 * frame_width + 5 + 1]f32 = undefined;
        @memcpy(wide_input[0 .. 3 * frame_width + 2], narrow_input[0 .. 3 * frame_width + 2]);
        const goal: [character_flow.FlowGoal.width]f32 = character_flow.FlowGoal.of(.{ 0.25, 1 }, asked);
        @memcpy(wide_input[3 * frame_width ..][0..character_flow.FlowGoal.width], &goal);
        wide_input[3 * frame_width + 5] = narrow_input[3 * frame_width + 2];
        wide.forwardHost(wide_params, &wide_input, wide_scratch, wide_output);
        try expectEqualSlices(f32, narrow_output, wide_output);
    }
}

test "gpu learn: a rollout sampled a chunk at a time, each from the last one's end, is the one sampled whole (KL5.1)" {
    // The page's live rollout (robotgpu_plan.md KL5.1): a small flow sampled whole - a start and two chunks of two
    // frames - and its twin laid for one chunk, sampled twice, the second from the first's last frame, both under the
    // same weights, the same noise in two halves, and asked the same state. On the CPU twin, frame for frame the same
    // numbers: a rollout goes on from where its last chunk ended as if it had never stopped.
    const gpa: Allocator = testing_allocator;
    const KinematicFlow: type = character_flow_kit.KinematicFlow(zn_mlp);
    const frame_width: u32 = 6;
    const settings: character_flow_kit.KinematicFlowSettings = .{
        .hidden_width = 8,
        .depth = 2,
        .chunk_frames = 2,
        .projection_frames = 1,
    };
    var layout: kit_mlp.KitLayout = .{};
    const whole: KinematicFlow = .initSampler(&layout, frame_width, settings, .{ .rollouts = 1, .frames = 5 });
    const chunked: KinematicFlow = .initSampler(&layout, frame_width, settings, .{ .rollouts = 1, .frames = 3 });
    try layout.checkFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    // One set of weights for both, drawn; every spread 1, the bounds far.
    const weights: []f32 = try gpa.alloc(f32, whole.network.parameter_count);
    defer gpa.free(weights);
    var generator: Random.DefaultPrng = .init(59);
    const random: Random = generator.random();
    for (weights) |*number| {
        number.* = random.floatNorm(f32) * 0.3;
    }
    const spreads: [frame_width]f32 = @splat(1);
    const lowest: [frame_width]f32 = @splat(-10);
    const highest: [frame_width]f32 = @splat(10);
    for ([2]KinematicFlow{ whole, chunked }) |flow| {
        flow.uploadWeights(&pipe, weights);
        flow.uploadSampling(&pipe, &spreads, &lowest, &highest);
    }
    const start = [frame_width]f32{ 0.1, -0.2, 0.3, 0, 0.5, -0.4 };
    const dance_goal: [character_flow.FlowGoal.width]f32 = character_flow.FlowGoal.ofState(.dance);
    const goals: character_flow_kit.RolloutGoals = .{ .starts = &dance_goal };
    // The whole rollout's noise, a frame's block after another: the first half the first chunk's, the second the
    // second's.
    var noise: [4 * frame_width]f32 = undefined;
    for (&noise) |*number| {
        number.* = random.floatNorm(f32);
    }
    var whole_frames: [5 * frame_width]f32 = undefined;
    try whole.sampleRollouts(gpa, &pipe, &start, goals, &noise, &whole_frames);
    var first_frames: [3 * frame_width]f32 = undefined;
    try chunked.sampleRollouts(gpa, &pipe, &start, goals, noise[0 .. 2 * frame_width], &first_frames);
    var second_frames: [3 * frame_width]f32 = undefined;
    const second_start: []const f32 = first_frames[2 * frame_width ..][0..frame_width];
    try chunked.sampleRollouts(gpa, &pipe, second_start, goals, noise[2 * frame_width ..], &second_frames);
    try expectEqualSlices(f32, whole_frames[frame_width .. 3 * frame_width], first_frames[frame_width..]);
    try expectEqualSlices(f32, whole_frames[3 * frame_width ..], second_frames[frame_width..]);
}

test "decodePoseRollout: a rollout that leaves the takes is decoded to its last pose and held there (E8)" {
    // THE EIGHTH NIGHT's CRASH ON THE CPU (robotgpu_plan.md, F14 and E8). Its chunk chain diverged until its hips stood
    // 1e7 to 4e11 m from the floor (its curve); at such a place a float's step is metres, every joint of a leg rounds
    // to one place, and locking the feet normalised the leg's hip-to-heel of no length (`reachHeel`) - an assert: the
    // night's flow run ended, and the tracker run after it never trained a round. Here: a rollout of the walk's own
    // frames, normalised as a flow writes them, its frame 40 as the night's - the hips 1e10 normalised units away.
    // Decoded raw, and as the tracker is shown it (smoothed, the feet locked): frames 0 to 39 exactly the whole walk's,
    // frame 39 held to the end, every place and turn finite. A NaN ends the decode the same way; a rollout with no
    // first pose is refused by name. (A NaN in a rotation's axes is no crash: `zm.fromTwoAxis` falls back to a fixed
    // axis - this test's first form, which passed on the unfixed decode, showed it; its second form, the hips far
    // away, crashed it with the night's own assert.)
    const gpa: Allocator = testing_allocator;
    const source: []const u8 = assets.walk_bvh.bytes();
    var take: character_flow.Take = try character_flow.readTake(gpa, source, .{});
    defer take.deinit(gpa);
    var prepared: character_flow.PreparedTake = try character_flow.prepareTake(gpa, take, .{});
    defer prepared.deinit(gpa);
    const ranges = [1]character_flow.TakeRange{.{ .prepared = &prepared, .first = 300, .count = 240 }};
    var statistics: character_flow.PoseStatistics = try .ofRanges(gpa, &ranges);
    defer statistics.deinit(gpa);
    var examples: character_flow.FlowExamples = try .ofRanges(gpa, statistics, &ranges);
    defer examples.deinit(gpa);
    const pose_width: usize = examples.width;
    // Every frame of the takes holds a pose (`PoseStatistics.holdsPose`): it is inside their range by construction.
    for (0..examples.frame_count) |row| {
        try expect(statistics.holdsPose(examples.rowOf(row)));
    }
    // One rollout of 60 frames - [frame][rollout][number], a rollout alone - the walk's first 60 normalised frames; and
    // the same with its frame 40 as the night's.
    const rollout_count: usize = 1;
    const frame_count: usize = 60;
    const diverging_frame: usize = 40;
    const walk: []f32 = try gpa.alloc(f32, frame_count * pose_width);
    defer gpa.free(walk);
    for (0..frame_count) |frame| {
        @memcpy(walk[frame * pose_width ..][0..pose_width], examples.rowOf(frame));
    }
    const diverged: []f32 = try gpa.dupe(f32, walk);
    defer gpa.free(diverged);
    const hips_first: usize = statistics.layout.rangeOf(.hips_position).first;
    const diverged_pose: []f32 = diverged[diverging_frame * pose_width ..][0..pose_width];
    diverged_pose[hips_first] = 1.0e10;
    diverged_pose[hips_first + 1] = -1.0e10;
    diverged_pose[hips_first + 2] = 1.0e10;
    // The two displays: raw, and the tracker's - the reference controller's smoothing, the feet locked on Geno's floor.
    const bind_source: []const u8 = assets.geno_bind.bytes();
    const feet: character_flow.FeetRig = try .ofSkeleton(gpa, prepared.skeleton, bind_source, .{});
    const rollout_noise: character_flow_kit.RolloutNoise = .{};
    const raw: character_flow_kit.PoseDisplay = .{};
    const shown: character_flow_kit.PoseDisplay = .{ .smoothing = rollout_noise.smoothing, .feet = feet };
    const bone_count: usize = prepared.skeleton.jointCount();
    const bones_before: usize = diverging_frame * bone_count;
    const last_held: usize = (diverging_frame - 1) * bone_count;
    for ([2]character_flow_kit.PoseDisplay{ raw, shown }) |display| {
        var whole: character_flow.Motion = try .init(gpa, bone_count, frame_count, statistics.frame_seconds);
        defer whole.deinit(gpa);
        var held: character_flow.Motion = try .init(gpa, bone_count, frame_count, statistics.frame_seconds);
        defer held.deinit(gpa);
        // The walk as it is: every frame holds a pose, every frame decoded.
        try expectEqual(frame_count, try character_flow_kit.decodePoseRollout(
            gpa,
            statistics,
            walk,
            rollout_count,
            0,
            display,
            &whole,
        ));
        // The night's frame 40: decoded to frame 39 and that frame held to the end - nothing before it moved.
        try expectEqual(diverging_frame, try character_flow_kit.decodePoseRollout(
            gpa,
            statistics,
            diverged,
            rollout_count,
            0,
            display,
            &held,
        ));
        const positions_before_agree: bool = eql(
            u8,
            sliceAsBytes(whole.local_positions[0..bones_before]),
            sliceAsBytes(held.local_positions[0..bones_before]),
        );
        const rotations_before_agree: bool = eql(
            u8,
            sliceAsBytes(whole.local_rotations[0..bones_before]),
            sliceAsBytes(held.local_rotations[0..bones_before]),
        );
        try expect(positions_before_agree and rotations_before_agree);
        for (diverging_frame..frame_count) |frame| {
            const first: usize = frame * bone_count;
            const positions_held: bool = eql(
                u8,
                sliceAsBytes(held.local_positions[last_held..][0..bone_count]),
                sliceAsBytes(held.local_positions[first..][0..bone_count]),
            );
            const rotations_held: bool = eql(
                u8,
                sliceAsBytes(held.local_rotations[last_held..][0..bone_count]),
                sliceAsBytes(held.local_rotations[first..][0..bone_count]),
            );
            try expect(positions_held and rotations_held);
        }
        for (held.local_positions, held.local_rotations) |position, rotation| {
            try expect(zm.isFinite(position[0]) and zm.isFinite(position[1]) and zm.isFinite(position[2]));
            const rotation_is_finite: bool = zm.isFinite(rotation[0]) and zm.isFinite(rotation[1]) and
                zm.isFinite(rotation[2]) and zm.isFinite(rotation[3]);
            try expect(rotation_is_finite);
        }
    }
    // A NaN leaves the takes too - in the root's velocity, as an overflowing chain's last frames hold one: decoded to
    // the frame before it.
    const with_nan: []f32 = try gpa.dupe(f32, walk);
    defer gpa.free(with_nan);
    const nan_frame: usize = 25;
    const root_velocity_first: usize = statistics.layout.rangeOf(.root_velocity).first;
    with_nan[nan_frame * pose_width + root_velocity_first] = nan(f32);
    var nan_motion: character_flow.Motion = try .init(gpa, bone_count, frame_count, statistics.frame_seconds);
    defer nan_motion.deinit(gpa);
    try expectEqual(nan_frame, try character_flow_kit.decodePoseRollout(
        gpa,
        statistics,
        with_nan,
        rollout_count,
        0,
        raw,
        &nan_motion,
    ));
    // A rollout whose very first frame holds no pose has nothing to hold: refused by name.
    const unsound_start: []f32 = try gpa.dupe(f32, walk);
    defer gpa.free(unsound_start);
    unsound_start[hips_first + 1] = -1.0e10;
    var never: character_flow.Motion = try .init(gpa, bone_count, frame_count, statistics.frame_seconds);
    defer never.deinit(gpa);
    try expectError(error.RolloutWithoutPose, character_flow_kit.decodePoseRollout(
        gpa,
        statistics,
        unsound_start,
        rollout_count,
        0,
        raw,
        &never,
    ));
}

/// `count` numbers from `first`, each a little past the one before: no two alike.
fn pageTestNumbers(arena: Allocator, count: usize, first: f32) ![]const f32 {
    const numbers: []f32 = try arena.alloc(f32, count);
    for (numbers, 0..) |*number, place| {
        number.* = first + 0.0103 * _f32(place);
    }
    return numbers;
}

/// A KEPT FLOW's RECORD MADE BY HAND for the page's file (`lab.KeptFlowFile`), its lists in `arena`: two joints read as
/// taken and three prepared, the simulation bone first - so a pose three bones wide - beside a bind capture of the two
/// (`page_test_bind`); a space of `space_width`; two trial lies; a projection onto two axes holding two risen lies.
fn pageTestRecord(arena: Allocator, space_width: usize) !lab.KeptFlowFile {
    const pose_layout: character_flow.PoseLayout = .{ .bone_count = 3 };
    const pose_width: usize = pose_layout.width();
    const axis_count: usize = 2;
    const record: lab.KeptFlowFile = .{
        .take_skeleton = .{
            .names = &.{ "Hips", "Head" },
            .parents = &.{ -1, 0 },
            .offsets = &.{ .{ 0, 1, 0 }, .{ 0, 0.6, 0 } },
        },
        .prepared_skeleton = .{
            .names = &.{ character_flow.simulation_bone_name, "Hips", "Head" },
            .parents = &.{ -1, 0, 1 },
            .offsets = &.{ .{ 0, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0.6, 0 } },
        },
        .pose = .{
            .frame_seconds = 1.0 / 60.0,
            .offsets = try pageTestNumbers(arena, pose_width, 0.25),
            .scales = try pageTestNumbers(arena, pose_width, 0.5),
            .spreads = try pageTestNumbers(arena, pose_width, 0.75),
            .lowest = try pageTestNumbers(arena, pose_width, -1.5),
            .highest = try pageTestNumbers(arena, pose_width, 1.25),
            .reference_positions = &.{ .{ 0, 0.9, -0.2 }, .{ 0.1, 0.9, -0.2 }, .{ 0.2, 0.9, -0.2 } },
        },
        .space = .{
            .width = space_width,
            .frame_count = 9,
            .offsets = try pageTestNumbers(arena, space_width, -1.5),
            .scales = try pageTestNumbers(arena, space_width, 0.5),
            .spreads = try pageTestNumbers(arena, space_width, 0.625),
            .lowest = try pageTestNumbers(arena, space_width, -3.25),
            .highest = try pageTestNumbers(arena, space_width, 3.5),
        },
        .standing_head = 1.62,
        .trial_poses = try pageTestNumbers(arena, 2 * pose_width, 0.5),
        .trial_rises = &.{ 3.5, 6 },
        .rise_lies = .{
            .axis_count = axis_count,
            .projection = try pageTestNumbers(arena, axis_count * pose_width, -0.1),
            .offsets = &.{ 0.3, -0.4 },
            .mean_step = 0.75,
            .points = &.{ 1, 2, -3, 1 },
            .readings = &.{
                .{ .start_share = 0.2, .has_risen = true, .rise_seconds = 2.5, .highest_share = 0.97 },
                .{ .start_share = 0.15, .has_risen = true, .rise_seconds = 4.25, .highest_share = 0.99 },
            },
        },
        .audit = .{ .slip_speed = 0.125, .jump = 0.5, .range_share = 0.0625 },
    };
    return record;
}

/// The bind capture of `pageTestRecord`'s two joints, a BVH file's text.
const page_test_bind: []const u8 =
    \\HIERARCHY
    \\ROOT Hips
    \\{
    \\  OFFSET 0 1 0
    \\  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
    \\  JOINT Head
    \\  {
    \\    OFFSET 0 0.6 0
    \\    CHANNELS 3 Zrotation Xrotation Yrotation
    \\    End Site
    \\    {
    \\      OFFSET 0 0.1 0
    \\    }
    \\  }
    \\}
    \\MOTION
    \\Frames: 1
    \\Frame Time: 0.0166667
    \\0 0.9 0 0 0 0 0 0 0
    \\
;

test "gpu learn: the page's file - the flow, the kept flow and its networks read back as a page reads them (KL5.2)" {
    // A kept flow made from a record by hand (`pageTestRecord`), its two networks at a dry run's widths in each space,
    // their weights drawn from a millionth to a million of each sign; written as the page's file
    // (`LiveFlow.encodeNetworks` in bfloat16, `PageFlowFile.encode`) and read back as the page reads it
    // (`PageFlowFile.decode`, `LiveFlow.readNetworks`): the flow as the recipe set it and the kept flow's record,
    // field for field; every weight within half a bfloat16 step of its own - 2^-8 of its size - and some moved; the
    // networks two bytes a weight where the run's flow file has four. Bytes of another file, or of the other space's
    // networks, refused by name.
    const gpa: Allocator = testing_allocator;
    const Sampler: type = lab.LiveFlow(zn_mlp);
    const spaces = [_]character_flow_kit.FlowSpace{ .frame_latent, .chunk_code };
    for (spaces) |space| {
        var arena_state: ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena: Allocator = arena_state.allocator();
        var asked: lab.FlowReference = .{ .space = space, .rollout_seed = 11 };
        asked.body_states.on = true;
        const flow: lab.FlowReference = asked.dryRun();
        const space_width: usize = switch (space) {
            .frame_latent => flow.autoencoder.latent_width,
            .chunk_code => flow.chunk_code.code_width,
        };
        const record: lab.KeptFlowFile = try pageTestRecord(arena, space_width);
        var kept: lab.KeptFlow = try .ofRecord(gpa, record, page_test_bind);
        defer kept.deinit(gpa);
        // The networks' weights as many as the layout's, of every size.
        var layout: kit_mlp.KitLayout = .{};
        const frame_seconds: f32 = kept.pose_statistics.frame_seconds;
        const pose_width: u32 = @intCast(kept.pose_statistics.layout.width());
        var shaped: lab.FlowReference = flow;
        shaped.live_getups.batch = 1;
        const laid: Sampler.Layout = try .lay(arena, &layout, pose_width, frame_seconds, shaped);
        const counts: [2]usize = laid.weightCounts();
        gpa.free(kept.networks.autoencoder_weights);
        kept.networks.autoencoder_weights = try gpa.alloc(f32, counts[0]);
        gpa.free(kept.networks.flow_weights);
        kept.networks.flow_weights = try gpa.alloc(f32, counts[1]);
        var prng: Random.DefaultPrng = .init(23);
        const random: Random = prng.random();
        const kept_weights = [2][]f32{ kept.networks.autoencoder_weights, kept.networks.flow_weights };
        for (kept_weights) |weights| {
            for (weights, 0..) |*weight, place| {
                const power: f32 = _f32(place % 13) - 6;
                const sign: f32 = if (place % 2 == 0) 1 else -1;
                weight.* = sign * (1 + 9 * random.float(f32)) * pow(@as(f32, 10), power);
            }
        }
        const network_bytes: []u8 = try Sampler.encodeNetworks(gpa, &kept, flow, .bfloat16);
        defer gpa.free(network_bytes);
        const page_bytes: []u8 = try lab.PageFlowFile.encode(gpa, flow, &kept, network_bytes);
        defer gpa.free(page_bytes);
        var failure: lab.KeptFlow.ParseFailure = .{ .description = "" };
        var read: lab.PageFlowFile.Read = try lab.PageFlowFile.decode(gpa, arena, page_bytes, &failure);
        defer read.kept.deinit(gpa);
        try Sampler.readNetworks(gpa, &read.kept, read.flow, read.network_bytes);
        // The flow as the recipe set it, and the kept flow's record: field for field.
        try expectEqualDeep(flow, read.flow);
        try expectEqualDeep(record, try read.kept.fileRecord(arena));
        // Every weight within half a bfloat16 step of its own; and some moved - bfloat16, not f32 under another name.
        const read_weights = [2][]const f32{ read.kept.networks.autoencoder_weights, read.kept.networks.flow_weights };
        var largest_share: f32 = 0;
        for (kept_weights, read_weights) |written, read_back| {
            try expectEqual(written.len, read_back.len);
            for (written, read_back) |written_weight, read_weight| {
                const share: f32 = @abs(read_weight - written_weight) / @abs(written_weight);
                largest_share = @max(largest_share, share);
            }
        }
        try expect(largest_share <= 1.0 / 256.0);
        try expect(largest_share > 0);
        // Two bytes a weight where the f32 file has four, the names, shapes and counts the same.
        const whole_bytes: []u8 = try Sampler.encodeNetworks(gpa, &kept, flow, .float32);
        defer gpa.free(whole_bytes);
        try expectEqual(whole_bytes.len - 2 * (counts[0] + counts[1]), network_bytes.len);
        // Refused by name: a network file is no page's; a page cut inside its head; the other space's networks.
        try expectError(error.NotAPageFlowFile, lab.PageFlowFile.decode(gpa, arena, network_bytes, &failure));
        try expectError(error.NotAPageFlowFile, lab.PageFlowFile.decode(gpa, arena, page_bytes[0..20], &failure));
        var other_space: lab.FlowReference = flow;
        other_space.space = if (space == .frame_latent) .chunk_code else .frame_latent;
        try expectError(error.BlockMissing, Sampler.readNetworks(gpa, &read.kept, other_space, read.network_bytes));
    }
}

// ------------------------------------------------------------------------------------------------------------------
// ZIMRNUM_FLOW's MEAN FLOW AND x-PREDICTION ON THE KIT (examples/zimrnum_flow's plan, U5): the dense layers' tangent,
// the line flow's mean flow rows, the mean flow's kernels on the line flow's rows, and a landing read as a velocity.

/// A twin pipe of the kit over `layout`'s buffers, every number of acts and dacts first set to `sentinel`.
fn sentinelTwin(
    arena: Allocator,
    layout: kit_mlp.KitLayout,
    sentinel: f32,
) !compute_host.Compute(zn_mlp) {
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    pipe.element_count = layout.largestBuffer();
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, sentinel);
    pipe.upload(.acts, host_acts);
    const host_dacts: []f32 = try arena.alloc(f32, @max(layout.dacts_floats, 1));
    @memset(host_dacts, sentinel);
    pipe.upload(.dacts, host_dacts);
    return pipe;
}

test "gpu learn: act_tangent is the activation's slope at its kept output times the move - by central differences" {
    // A dense layer's move along a direction is act'(a) times its sums' move a'. The kernel reads the slope from the
    // forward's kept output y = act(a); here the expectation is a central difference of the activation itself, in f64,
    // (act(a + h a') - act(a - h a')) / 2h - not the kernel's `derivative`. ReLU's sums are kept away from its kink.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const sums = [8]f32{ -1.7, -0.6, -0.2, 0.15, 0.4, 0.9, 1.3, 2.1 };
    const moves = [8]f32{ 0.5, -1.2, 0.8, 2.0, -0.3, 1.1, -0.7, 0.25 };
    var layout: kit_mlp.KitLayout = .{};
    const outputs_at: u32 = layout.reserveActs(sums.len);
    const moves_at: u32 = layout.reserveActs(moves.len);
    const tangents_at: u32 = layout.reserveActs(sums.len);
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = try sentinelTwin(arena, layout, 7.0);
    defer pipe.deinit();
    pipe.uploadAt(.acts, moves_at, &moves);
    for ([_]zn_mlp.Act{ .tanh, .relu, .linear }) |activation| {
        var outputs: [sums.len]f32 = undefined;
        for (&outputs, sums) |*output, sum| {
            output.* = switch (activation) {
                .tanh => zm.tanh(sum),
                .relu => @max(sum, 0.0),
                else => sum,
            };
        }
        pipe.uploadAt(.acts, outputs_at, &outputs);
        pipe.params = .{
            .rows = 2,
            .out_dim = 4,
            .act = @backingInt(activation),
            .x_off = outputs_at,
            .z_off = moves_at,
            .y_off = tangents_at,
        };
        pipe.run("act_tangent", sums.len);
        const acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
        const step: f64 = 1.0e-5;
        for (sums, moves, acts[tangents_at..][0..sums.len]) |sum, move, tangent| {
            const ahead: f64 = _f64(sum) + step * _f64(move);
            const behind: f64 = _f64(sum) - step * _f64(move);
            const difference: f64 = switch (activation) {
                .tanh => (zm.tanh(ahead) - zm.tanh(behind)) / (2.0 * step),
                .relu => (@max(ahead, 0.0) - @max(behind, 0.0)) / (2.0 * step),
                else => (ahead - behind) / (2.0 * step),
            };
            try expect(@abs(_f64(tangent) - difference) < 1.0e-5 * (1.0 + @abs(difference)));
        }
    }
}

test "gpu learn: the line flow's rows in a mean flow's batch - jumps as meanFlowRow draws, targets for its gradient" {
    // The rows kernel with `flow_mean` 1 over 8 rows, the first 4 jumping: a jump row's time and jump from two draws
    // of logit-normal(0.4, 1) under the step's draw 1 (`meanFlowRow`, made again here from its draws), the earlier its
    // start; a row of flow matching's its uniform time (draw 9) and no jump, as the plain flow's. Each row's velocity
    // x1 - x0 also in the gradients' buffer, its data x1 kept; with the landing as its target (`line_flow_target` 1)
    // the targets hold x1. The drawing a straight table over [-1, 1]: a share's partner is -1 + 2 share. Without the
    // mean flow the gradients' buffer is left as it was.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const row_count: u32 = 8;
    const jump_rows: u32 = 4;
    const knot_count: u32 = 1025;
    const row_width: u32 = zn_mlp.line_flow_row_width;
    const sentinel: f32 = 7.0;
    var layout: kit_mlp.KitLayout = .{};
    const table_at: u32 = layout.reserveActs(knot_count);
    const rows_at: u32 = layout.reserveActs(row_count * row_width);
    const targets_at: u32 = layout.reserveActs(row_count);
    const data_at: u32 = layout.reserveActs(row_count);
    const velocities_at: u32 = layout.reserveDacts(row_count);
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = try sentinelTwin(arena, layout, sentinel);
    defer pipe.deinit();
    var table: [knot_count]f32 = undefined;
    for (&table, 0..) |*knot, knot_index| {
        knot.* = -1.0 + 2.0 * _f32(knot_index) / _f32(knot_count - 1);
    }
    pipe.uploadAt(.acts, table_at, &table);
    const seed: u32 = 2027;
    const time_location: f32 = 0.4;
    for ([_]u32{ 0, 1 }) |mean_flow_flag| {
        for ([_]u32{ 0, 1 }) |landing_flag| {
            pipe.params = .{
                .rows = row_count,
                .lat_seed = seed,
                .x_off = table_at,
                .count = knot_count,
                .y_off = rows_at,
                .t_off = targets_at,
                .z_off = data_at,
                .dy_off = velocities_at,
                .line_flow_target = landing_flag,
                .flow_mean = mean_flow_flag,
                .flow_mean_jump_rows = jump_rows,
                .flow_mean_time_location = time_location,
                .flow_mean_time_scale = 1.0,
            };
            pipe.run("line_flow_rows", row_count);
            const acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
            const dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
            const is_a_mean_flow: bool = mean_flow_flag == 1;
            for (0..row_count) |row_index| {
                const row: u32 = @intCast(row_index);
                const noise: f32 = zn_mlp.latGaussian(zn_mlp.latStepSeed(seed, 7), row, 0);
                const partner: f32 = -1.0 + 2.0 * zn_mlp.latUniform(zn_mlp.latStepSeed(seed, 8), row);
                const is_a_jump_row: bool = is_a_mean_flow and row < jump_rows;
                var time: f32 = zn_mlp.latUniform(zn_mlp.latStepSeed(seed, 9), row);
                var jump: f32 = 0.0;
                if (is_a_jump_row) {
                    const time_seed: u32 = zn_mlp.latStepSeed(seed, 1);
                    const first: f32 = zm.sigmoid(time_location + zn_mlp.latGaussian(time_seed, row, 0));
                    const second: f32 = zm.sigmoid(time_location + zn_mlp.latGaussian(time_seed, row, 1));
                    time = @min(first, second);
                    jump = @max(first, second) - time;
                }
                const laid: []const f32 = acts[rows_at + row * row_width ..][0..row_width];
                try expect(@abs(laid[0] - ((1.0 - time) * noise + time * partner)) < 1.0e-6);
                try expectEqual(time, laid[1]);
                try expectEqual(jump, laid[2]);
                const velocity: f32 = partner - noise;
                const target: f32 = if (landing_flag == 1) partner else velocity;
                try expect(@abs(acts[targets_at + row] - target) < 1.0e-6);
                if (is_a_mean_flow) {
                    try expect(@abs(dacts[velocities_at + row] - velocity) < 1.0e-6);
                    try expect(@abs(acts[data_at + row] - partner) < 1.0e-6);
                } else {
                    try expectEqual(sentinel, dacts[velocities_at + row]);
                    try expectEqual(sentinel, acts[data_at + row]);
                }
            }
        }
    }
}

test "gpu learn: the mean flow's kernels on the line flow's rows - the boundary, both directions and the gradient" {
    // `flow_time_column` 1 puts the time where zimrnum_flow's rows [x | t | h] hold it, a code of one number. The rows
    // from `line_flow_rows` in a mean flow's batch, 6 rows, the first 3 jumping; then, against the host's arithmetic:
    //   the boundary (`mean_flow_boundary`) - the jump rows' jump 0, nothing else moved;
    //   the direction (`mean_flow_tangent_rows`) from made-up boundary velocities - (v^, 1, -1), the path's scaling
    //   off - and from each row's own target where `mean_flow_direction_source` is 1 - (x1 - x0, 1, -1), MeanFlow's;
    //   each jump given back to its row;
    //   the gradient (`mean_flow_gradient`) from made-up outputs and tangents: each row's error u - h u' less its
    //   target, weighted by 1 / (e^2 + c), its gradient 2 w e / rows - the rows of flow matching reading no tangent.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const row_count: u32 = 6;
    const jump_rows: u32 = 3;
    const knot_count: u32 = 65;
    const row_width: u32 = zn_mlp.line_flow_row_width;
    const time_column: u32 = 1;
    const jump_column: u32 = 2;
    const seed: u32 = 31;
    const loss_floor: f32 = 0.01;
    var layout: kit_mlp.KitLayout = .{};
    const table_at: u32 = layout.reserveActs(knot_count);
    const rows_at: u32 = layout.reserveActs(row_count * row_width);
    const targets_at: u32 = layout.reserveActs(row_count);
    const data_at: u32 = layout.reserveActs(row_count);
    const spreads_at: u32 = layout.reserveActs(1);
    const boundary_at: u32 = layout.reserveActs(jump_rows);
    const directions_at: u32 = layout.reserveActs(jump_rows * row_width);
    const outputs_at: u32 = layout.reserveActs(row_count);
    const tangents_at: u32 = layout.reserveActs(row_count);
    const velocities_at: u32 = layout.reserveDacts(row_count);
    const gradient_at: u32 = layout.reserveDacts(row_count);
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = try sentinelTwin(arena, layout, 7.0);
    defer pipe.deinit();
    var table: [knot_count]f32 = undefined;
    for (&table, 0..) |*knot, knot_index| {
        knot.* = -2.0 + 4.0 * _f32(knot_index) / _f32(knot_count - 1);
    }
    pipe.uploadAt(.acts, table_at, &table);
    pipe.uploadAt(.acts, spreads_at, &[1]f32{1.0});
    const boundary_velocities = [3]f32{ 0.5, -0.25, 1.0 };
    pipe.uploadAt(.acts, boundary_at, &boundary_velocities);
    const outputs = [6]f32{ 0.2, -0.1, 0.4, 0.3, -0.5, 0.6 };
    const unread: f32 = 1.0e6;
    const tangents = [6]f32{ 0.3, -0.2, 0.1, unread, unread, unread };
    pipe.uploadAt(.acts, outputs_at, &outputs);
    pipe.uploadAt(.acts, tangents_at, &tangents);
    const mean_flow_params: zn_mlp.Params = .{
        .rows = row_count,
        .lat_seed = seed,
        .in_dim = 1,
        .stride = row_width,
        .flow_time_column = time_column,
        .flow_mean = 1,
        .flow_mean_jump_rows = jump_rows,
        .flow_mean_time_location = 0.4,
        .flow_mean_time_scale = 1.0,
        .flow_mean_loss_floor = loss_floor,
    };
    var rows_params: zn_mlp.Params = mean_flow_params;
    rows_params.x_off = table_at;
    rows_params.count = knot_count;
    rows_params.y_off = rows_at;
    rows_params.t_off = targets_at;
    rows_params.z_off = data_at;
    rows_params.dy_off = velocities_at;
    pipe.params = rows_params;
    pipe.run("line_flow_rows", row_count);
    const laid_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const laid_rows: []f32 = try arena.dupe(f32, laid_acts[rows_at..][0 .. row_count * row_width]);
    const laid_dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    const row_velocities: []f32 = try arena.dupe(f32, laid_dacts[velocities_at..][0..row_count]);

    var boundary_params: zn_mlp.Params = mean_flow_params;
    boundary_params.y_off = rows_at;
    pipe.params = boundary_params;
    pipe.run("mean_flow_boundary", jump_rows);
    const bounded_acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const bounded: []const f32 = bounded_acts[rows_at..][0 .. row_count * row_width];
    for (0..row_count) |row| {
        for (0..row_width) |column| {
            const is_a_jump: bool = row < jump_rows and column == jump_column;
            const expected: f32 = if (is_a_jump) 0.0 else laid_rows[row * row_width + column];
            try expectEqual(expected, bounded[row * row_width + column]);
        }
    }

    for ([_]u32{ 0, 1 }) |source_flag| {
        var direction_params: zn_mlp.Params = mean_flow_params;
        direction_params.y_off = rows_at;
        direction_params.u_off = directions_at;
        direction_params.z_off = boundary_at;
        direction_params.l_off = spreads_at;
        direction_params.x_off = data_at;
        direction_params.dy_off = velocities_at;
        direction_params.mean_flow_direction_source = source_flag;
        // The boundary's zeros first, so that the kernel's giving back of the jumps is seen each time.
        pipe.params = boundary_params;
        pipe.run("mean_flow_boundary", jump_rows);
        pipe.params = direction_params;
        pipe.run("mean_flow_tangent_rows", jump_rows * row_width);
        const acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
        for (0..jump_rows) |row| {
            const direction: []const f32 = acts[directions_at + row * row_width ..][0..row_width];
            const expected_move: f32 = if (source_flag == 1) row_velocities[row] else boundary_velocities[row];
            try expect(@abs(direction[0] - expected_move) < 1.0e-6);
            try expectEqual(@as(f32, 1.0), direction[time_column]);
            try expectEqual(@as(f32, -1.0), direction[jump_column]);
            try expectEqual(laid_rows[row * row_width + jump_column], acts[rows_at + row * row_width + jump_column]);
        }
    }

    var gradient_params: zn_mlp.Params = mean_flow_params;
    gradient_params.x_off = outputs_at;
    gradient_params.z_off = tangents_at;
    gradient_params.dy_off = velocities_at;
    gradient_params.dx_off = gradient_at;
    gradient_params.l_off = spreads_at;
    pipe.params = gradient_params;
    pipe.run("mean_flow_gradient", row_count);
    const dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    for (0..row_count) |row| {
        const jump: f32 = laid_rows[row * row_width + jump_column];
        const has_tangent: bool = row < jump_rows;
        const compound: f32 = if (has_tangent) outputs[row] - jump * tangents[row] else outputs[row];
        const row_error: f32 = compound - row_velocities[row];
        const weight: f32 = 1.0 / (row_error * row_error + loss_floor);
        const expected_gradient: f32 = 2.0 * weight * row_error / _f32(row_count);
        try expect(@abs(dacts[velocities_at + row] - row_error) < 1.0e-6);
        try expect(@abs(dacts[gradient_at + row] - expected_gradient) < 1.0e-5 * (1.0 + @abs(expected_gradient)));
    }
}

/// zimrnum_flow's landing in closed form, for the conversions' checks: a smooth made-up network output on the rows
/// [z | s | h], X = 0.8 z + 0.5 s - 0.3 h + 0.2 z s, and its velocity as the conversions read it,
/// U = (X - z) / max(1 - s, floor) - written here in f64, apart from the kernels.
fn madeUpLanding(point: f64, time: f64, jump: f64) f64 {
    return 0.8 * point + 0.5 * time - 0.3 * jump + 0.2 * point * time;
}

fn madeUpLandingVelocity(point: f64, time: f64, jump: f64) f64 {
    const time_left: f64 = @max(1.0 - time, _f64(zn_mlp.landing_time_floor));
    return (madeUpLanding(point, time, jump) - point) / time_left;
}

test "gpu learn: a landing read as a velocity, its move and its gradient - the formula and central differences" {
    // Four rows [z | s | h], one with less time left than the floor (s = 0.99, 1 - s = 0.01 < 1/64). Against f64:
    //   `landing_to_velocity`: (X - z) / max(1 - s, floor);
    //   `landing_tangent_to_velocity`: the central difference of U along the direction (v^, 1, -1) - the point moving
    //   at v^, the time at 1, the landing held - given X's own move along it (its partial derivatives, by hand);
    //   `landing_gradient`: for L = (U - y)^2, dL/dU in, dL/dX out - against L's central difference in X.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const row_count: u32 = 4;
    const row_width: u32 = zn_mlp.line_flow_row_width;
    const rows = [4][3]f32{ .{ 0.7, 0.3, 0.2 }, .{ -1.1, 0.7, 0.1 }, .{ 0.4, 0.99, 0.0 }, .{ 1.6, 0.5, 0.25 } };
    const point_velocities = [4]f32{ 0.9, -0.4, 1.3, -1.0 };
    const targets = [4]f32{ 0.5, -0.3, 2.0, 0.1 };
    var layout: kit_mlp.KitLayout = .{};
    const rows_at: u32 = layout.reserveActs(row_count * row_width);
    const velocities_at: u32 = layout.reserveActs(row_count);
    const moves_at: u32 = layout.reserveActs(row_count);
    const point_velocities_at: u32 = layout.reserveActs(row_count);
    const gradient_at: u32 = layout.reserveDacts(row_count);
    layout.requireFitsKit(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = try sentinelTwin(arena, layout, 7.0);
    defer pipe.deinit();
    var flat_rows: [row_count * row_width]f32 = undefined;
    var landings: [row_count]f32 = undefined;
    var landing_moves: [row_count]f32 = undefined;
    for (rows, 0..) |row, row_index| {
        @memcpy(flat_rows[row_index * row_width ..][0..row_width], &row);
        const point: f64 = row[0];
        const time: f64 = row[1];
        landings[row_index] = @floatCast(madeUpLanding(point, time, row[2]));
        // X's move along (v^, 1, -1): dX/dz v^ + dX/ds - dX/dh, its partial derivatives by hand.
        const point_velocity: f64 = point_velocities[row_index];
        const landing_move: f64 = (0.8 + 0.2 * time) * point_velocity + (0.5 + 0.2 * point) + 0.3;
        landing_moves[row_index] = @floatCast(landing_move);
    }
    pipe.uploadAt(.acts, rows_at, &flat_rows);
    pipe.uploadAt(.acts, velocities_at, &landings);
    pipe.uploadAt(.acts, moves_at, &landing_moves);
    pipe.uploadAt(.acts, point_velocities_at, &point_velocities);
    const conversion_params: zn_mlp.Params = .{
        .rows = row_count,
        .in_dim = 1,
        .stride = row_width,
        .y_off = rows_at,
        .flow_time_column = 1,
    };
    var velocity_params: zn_mlp.Params = conversion_params;
    velocity_params.x_off = velocities_at;
    pipe.params = velocity_params;
    pipe.run("landing_to_velocity", row_count);
    var tangent_params: zn_mlp.Params = conversion_params;
    tangent_params.x_off = velocities_at;
    tangent_params.z_off = moves_at;
    tangent_params.t_off = point_velocities_at;
    pipe.params = tangent_params;
    pipe.run("landing_tangent_to_velocity", row_count);
    const acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const step: f64 = 1.0e-6;
    var loss_slopes: [row_count]f32 = undefined;
    for (rows, 0..) |row, row_index| {
        const point: f64 = row[0];
        const time: f64 = row[1];
        const jump: f64 = row[2];
        const velocity: f64 = madeUpLandingVelocity(point, time, jump);
        try expect(@abs(_f64(acts[velocities_at + row_index]) - velocity) < 1.0e-5 * (1.0 + @abs(velocity)));
        const point_velocity: f64 = point_velocities[row_index];
        const ahead: f64 = madeUpLandingVelocity(point + step * point_velocity, time + step, jump - step);
        const behind: f64 = madeUpLandingVelocity(point - step * point_velocity, time - step, jump + step);
        const move_by_difference: f64 = (ahead - behind) / (2.0 * step);
        const move: f64 = acts[moves_at + row_index];
        try expect(@abs(move - move_by_difference) < 1.0e-3 * (1.0 + @abs(move_by_difference)));
        loss_slopes[row_index] = @floatCast(2.0 * (velocity - targets[row_index]));
    }
    pipe.uploadAt(.dacts, gradient_at, &loss_slopes);
    var gradient_params: zn_mlp.Params = conversion_params;
    gradient_params.dx_off = gradient_at;
    pipe.params = gradient_params;
    pipe.run("landing_gradient", row_count);
    const dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    for (rows, 0..) |row, row_index| {
        const point: f64 = row[0];
        const time_left: f64 = @max(1.0 - _f64(row[1]), _f64(zn_mlp.landing_time_floor));
        const landing: f64 = landings[row_index];
        const target: f64 = targets[row_index];
        const loss_ahead: f64 = (landing + step - point) / time_left - target;
        const loss_behind: f64 = (landing - step - point) / time_left - target;
        const slope_by_difference: f64 = (loss_ahead * loss_ahead - loss_behind * loss_behind) / (2.0 * step);
        const slope: f64 = dacts[gradient_at + row_index];
        try expect(@abs(slope - slope_by_difference) < 1.0e-3 * (1.0 + @abs(slope_by_difference)));
    }
}
