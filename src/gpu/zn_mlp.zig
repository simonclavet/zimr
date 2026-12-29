//! zn_mlp - dense layers on the GPU, and on the CPU twin from the same source.
//!
//! `zn_train` proves the pipeline with ONE hidden layer in buffers of 4,096 floats; this is the
//! kit that trains any stack of dense layers: forward, backward to the weights AND to the inputs,
//! activation gradients, an MSE gradient and Adam - each a kernel over flat buffers, addressed by
//! offsets the host writes into the params before each dispatch. One dispatch per layer
//! operation, one thread per output element (the tiled matmul, `zn_matmul.matmul_tiled`, is the
//! later speed step; correctness first). `z.Compute` uploads the params anew before every
//! unbatched dispatch, which is what lets one pipeline serve every layer of every network.
//!
//! -- LAYOUT --
//!   params   per layer: W row-major [in, out], then b [out]
//!   grads    laid out exactly like params
//!   adam_m, adam_v   laid out exactly like params
//!   acts     inputs, each layer's outputs, targets - [rows, width] row-major, at host offsets
//!   dacts    the gradients of those, at host offsets
//!
//! BACKWARD TO THE INPUTS (`dense_bwd_x`) is not optional here: SAC's actor learns through the
//! critic, so the critic's gradient must reach its action input.

const k = @import("kompute");
const zm = @import("zm");
const robot = @import("robot");
const _f32 = zm._f32;
const sqrt = zm.sqrt;
const tanh = zm.tanh;
const exp = zm.exp;
const ln = zm.ln;
const clamp = zm.clamp;
const erfc = zm.erfc;
const sqrt1_2 = zm.sqrt1_2;
const cosRad = zm.cosRad;
const pi = zm.pi;
const sinRad = zm.sinRad;
const Pose = zm.Pose;
const poseSeenFrom = zm.poseSeenFrom;
const pose_seen_numbers = zm.pose_seen_numbers;
const integratePose = zm.integratePose;
const PoseGradient = zm.PoseGradient;
const PoseIntegrationGradients = zm.PoseIntegrationGradients;
const poseSeenFromBackward = zm.poseSeenFromBackward;
const integratePoseBackward = zm.integratePoseBackward;
const angleBetween = zm.angleBetween;
const poseFromSeen = zm.poseFromSeen;
const Vec = zm.Vec;
const vec = zm.vec;
const Quat = zm.Quat;
const rotate = zm.rotate;
const conjugate = zm.conjugate;
const length3 = zm.length3;
const cross = zm.cross;
const fromTwoAxisBackward = zm.fromTwoAxisBackward;
const vec_zero = zm.vec_zero;
const qmul = zm.qmul;
const fromTwoAxis = zm.fromTwoAxis;
const pow = zm.pow;
const _u32 = zm._u32;

/// Floats per buffer: 256k (1 MiB). A SAC critic for the humanoid - 97 inputs, two layers of
/// 256, batch 256 - needs ~150k floats of activations; its weights ~92k.
/// The buffers' lengths, from the sizes file beside this one: the pages' (`zn_mlp_sizes.zig`), or a program's own,
/// copied in under that name by its build (the trainer's).
const sizes = @import("zn_mlp_sizes.zig");

/// A LARGE DISPATCH allowed (`kompute.Config.large_dispatch`): at the reference implementations' batches a kernel over
/// every number of a batch's windows passes 65,535 workgroups of 64. Every kernel here takes its block and its lane
/// from its index alone (`blockLane`), so rows of workgroups change nothing it computes. And a dispatch may range over
/// the activations (`dispatch_max`), not only over the parameters' length (`max`): the windows' gather at 1,024
/// windows is 1,024 x 11 steps x a wide row of over a thousand numbers - 12 million invocations, past the parameters'
/// 8.
pub const config = k.Config{
    .max = sizes.params_len,
    .workgroup = 64,
    .large_dispatch = true,
    .dispatch_max = sizes.acts_len,
};
/// Whether this build keeps the kernels' CPU twin (the sizes file says, `compute_host.Compute`'s `has_cpu_twin`): a
/// program that runs them on a device alone leaves it out, and with it every buffer's static array.
pub const cpu_twin: bool = sizes.cpu_twin;

/// What a layer's output goes through: nothing, tanh, relu, or ELU at alpha 1 (`zm.elu`: the hidden layers of
/// XMimic's critic).
pub const Act = enum(u32) { linear = 0, tanh = 1, relu = 2, elu = 3 };

/// How MPPI's elites are weighed (`mppi_elites`): exp(`mppi_temperature` x (score - best)) ABSOLUTE - TD-MPC2's
/// rule, for scores of a value's scale (tens), where a difference of 1 is small; or RELATIVE to the elites' own
/// spread, exp(`mppi_temperature` x (score - best) / (best - worst elite)) - so the worst elite weighs
/// exp(-`mppi_temperature`) of the best whatever the scores' units, and a cost of hundredths sharpens the search as
/// one of tens does.
pub const MppiTemperature = enum(u32) {
    absolute = 0,
    relative_to_elites = 1,
};

/// Whether a loss kernel counts every row, or only the rows a mask marks (`row_mask`): a replay window that has run
/// past its episode's end still rolls forward, but its rows count for nothing in the loss from then on.
pub const RowMask = enum(u32) {
    /// Every row counts.
    every_row = 0,
    /// Row r counts by acts[`mask_off` + r]: 1 while its window is still counting, 0 once finished.
    counting_column = 1,
    /// Row r is weighted by acts[`mask_off` + r]: any number - the row's own share of a loss (the value tail's
    /// pessimism gives each head a weight per row).
    weight_column = 2,
};

/// How the two-hot kernels place a value on their bins' axis (`zimrnum.CategoricalScalar.Axis`): its symlog
/// (DreamerV3, TD-MPC2, BMPC), or the value itself.
pub const TwoHotAxis = enum(u32) { symlog = 0, identity = 1 };

/// Everything a dispatch needs, written by the host before it.
pub const Params = extern struct {
    rows: u32 = 0,
    in_dim: u32 = 0,
    out_dim: u32 = 0,
    act: u32 = 0,
    /// acts offsets: the layer's input, its output, and (for MSE) the targets.
    x_off: u32 = 0,
    y_off: u32 = 0,
    t_off: u32 = 0,
    /// params / grads / adam offset of the layer's W (b follows it).
    w_off: u32 = 0,
    /// dacts offsets: the gradient at the layer's output, and at its input.
    dy_off: u32 = 0,
    dx_off: u32 = 0,
    /// A count, SHARED by kernels that need one - read the kernel's own doc: the elements `adam`,
    /// `polyak`, `add_block` and `st_reduce` process (from their offsets); the WINDOW LENGTH for
    /// the fused st_ kernels.
    count: u32 = 0,
    /// A layer norm's epsilon, added to the variance inside the root (`norm_fwd`): TD-MPC2's 1e-5.
    norm_epsilon: f32 = 1.0e-5,
    rate: f32 = 0,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    epsilon: f32 = 1.0e-8,
    /// Adam's bias corrections, 1 / (1 - beta^t), computed on the host: no pow in a kernel.
    correction1: f32 = 1,
    correction2: f32 = 1,
    /// PPO's clip range epsilon (`ppo_mean_grad`, `ppo_logstd_grad`, and FPO's `fpo_velocity_gradient`).
    clip: f32 = 0.2,
    /// SimNorm's group: a row's values are softmaxed in consecutive groups of this many (`simnorm_fwd`,
    /// `simnorm_bwd`). TD-MPC2's 8 by default - the kernels divide by it, so a dispatch that never set it must not
    /// find zero here.
    simnorm_group: u32 = 8,
    // -- SAC (the squash / target / temperature kernels below) --
    /// A third acts offset (the second critic's output, an action's destination block).
    z_off: u32 = 0,
    /// acts offset of the pre-squash u (written forward, read backward).
    u_off: u32 = 0,
    /// acts offset of the per-row log-probability.
    l_off: u32 = 0,
    /// Row stride of an interleaved [state | action] block; 0 means rows of `in_dim`. Dense
    /// layers read their input rows with it, so the actor reads states straight out of the
    /// critic's input rows.
    stride: u32 = 0,
    /// The column an action starts at inside a strided row.
    col: u32 = 0,
    /// A second params offset: log alpha for the SAC kernels, the online copy for `polyak`.
    v_off: u32 = 0,
    /// A second dacts offset (the second critic's input gradient).
    e_off: u32 = 0,
    gamma: f32 = 0.99,
    tau: f32 = 0.005,
    target_entropy: f32 = -1.0,
    /// The bounds the actor's raw log-std is squashed into: min + half (1 + tanh(raw)).
    log_std_min: f32 = -5.0,
    log_std_max: f32 = 2.0,
    // -- SuperTrack on the cartpole (the cp_ kernels) --
    /// 1: `dense_bwd_w` and `cp_track_bwd` ADD into their destination (gradients summed over
    /// unrolled steps); 0: they overwrite it.
    accumulate: u32 = 0,
    /// The simulator's step (s), the world model's output scale (its outputs are accelerations
    /// divided by this), and the exploration noise on the policy's pre-squash output.
    dt: f32 = 0.02,
    acc_scale: f32 = 10.0,
    sigma: f32 = 0.1,
    /// The tracking weights on (cart, cart rate, pole angle, pole rate), and the action penalty.
    w_cart: f32 = 1.0,
    w_cart_rate: f32 = 0.1,
    w_pole: f32 = 10.0,
    w_pole_rate: f32 = 0.1,
    w_action: f32 = 0.01,
    // -- The latent model's gather (`lat_gather`): sizes, and where each resident region starts - in the activation
    // buffer, but `ring_off`, which is in the replay's own (`Buffers.ring`). Named for what they are rather than
    // borrowing other kernels' fields - twelve words, 48 bytes, so the struct keeps its 16-byte multiple.
    lat_features: u32 = 0,
    lat_references: u32 = 0,
    lat_actions: u32 = 0,
    lat_steps: u32 = 0,
    lat_envs: u32 = 0,
    lat_capacity: u32 = 0,
    ring_off: u32 = 0,
    table_off: u32 = 0,
    norm_off: u32 = 0,
    starts_off: u32 = 0,
    blocks_off: u32 = 0,
    targets_off: u32 = 0,
    /// Goal columns in front of each wide row (0, or the feature count when a policy trains through
    /// the rollout), and where the contiguous goal block starts. Then the world model's running statistics' fold
    /// (`lat_world_moments`): the ring slot of the first record it folds, and the epsilon its inputs' spreads take.
    /// 16 bytes.
    lat_lead: u32 = 0,
    goals_off: u32 = 0,
    lat_first_slot: u32 = 0,
    lat_norm_epsilon: f32 = 0.01,
    /// The policy's action, as `lat_act` writes it: `lat_scale * (raw + lat_sigma * noise)`, the
    /// noise a hash of (`lat_seed`, row, column) - declared together so the noise needs no second
    /// change to this block - and THE ACTION FILTER's share of it in the action written (`lat_filter`; 1 is no
    /// filter). 16 bytes.
    lat_scale: f32 = 1.0,
    lat_sigma: f32 = 0.0,
    lat_seed: u32 = 0,
    lat_filter: f32 = 1.0,
    /// The action price's gradient coefficient for `lat_act_bwd` (2 w_action / (rows x actions)), and
    /// the SMOOTHNESS term's (CAPS: 2 w_smooth / (rows x actions)) with where the previous and next window
    /// steps' raw actions start. A step with no such neighbour points at ITSELF (its own `x_off`), so
    /// `raw - raw` is exactly zero: no sentinel to compare, no branch - nothing a shader translation can get
    /// subtly wrong. Once padding: the block is still 16 bytes.
    lat_penalty: f32 = 0.0,
    lat_smooth: f32 = 0.0,
    lat_prev: u32 = 0,
    lat_next: u32 = 0,
    /// The action filter's other two places (`lat_act`, `lat_act_bwd`): where the action the row held at the previous
    /// step starts, and its rows' stride - the previous step's action columns in its wide row, or the window's
    /// starting actions - and where the backward's CARRY lives, the action columns' whole gradient so far, one per
    /// (row, action).
    lat_prev_action: u32 = 0,
    lat_prev_action_stride: u32 = 0,
    lat_carry: u32 = 0,
    // -- The two-hot loss (the twohot_ kernels): the bins' range on their axis, the axis (`TwoHotAxis`), and what
    // each logit's gradient is divided by - the rows, for a mean over them. 16 bytes.
    twohot_low: f32 = -10.0,
    twohot_high: f32 = 10.0,
    twohot_axis: u32 = @backingInt(TwoHotAxis.symlog),
    twohot_divisor: f32 = 1.0,
    // -- A loss term's weight (`mse_bwd`, `twohot_bwd`): a learner whose loss is a weighted sum of terms -
    // EfficientTDMPC's consistency, rho^t / H per step and 20 overall, its reward and value terms 0.1 - scales each
    // term's gradient where it is made. 1 leaves the gradient as it always was, bit for bit. 16 bytes.
    loss_weight: f32 = 1.0,
    // -- the action filter for the limbs' stiffness (`latFilterShare`): an action's last `lat_stiffness_count` numbers
    // - each limb's stiffness, after the joints' offsets - take this share instead of `lat_filter`. 0 numbers (every
    // one an offset) and 1 (no filter) leave the action as it always was. In this row's padding, 16 bytes still.
    lat_stiffness_filter: f32 = 1.0,
    lat_stiffness_count: u32 = 0,
    /// Where the gradient a policy's reading of an action sends back to it is held (`lat_act_bwd`): the next
    /// decision's policy read this action as the one applied before it. 0: none - the region is never at the start of
    /// the gradients.
    lat_applied_gradient: u32 = 0,
    // -- The policy's distillation (`policy_distill_bwd`): the bounds its log spread is held between
    // (`zimrrl.TanhMeanGaussian`: BMPC's [-3, 1]) and the entropy bonus's coefficient (BMPC's 1e-4). 16 bytes.
    distill_log_std_low: f32 = -3.0,
    distill_log_std_high: f32 = 1.0,
    distill_entropy_coefficient: f32 = 1.0e-4,
    _p13: u32 = 0,
    // -- A value target's shape (`value_target_combine`): how many dynamics heads it looks ahead through, and how
    // many target value heads it averages at each - and a lambda-return's lambda and its values' head stride
    // (`value_lambda_combine`; 0: the rows). The discount is `gamma`. 16 bytes.
    target_dynamics_heads: u32 = 1,
    target_value_heads: u32 = 1,
    target_lambda: f32 = 0.95,
    target_head_stride: u32 = 0,
    // -- Which rows a loss counts (`RowMask`; `mse_bwd`, `twohot_fwd`, `twohot_bwd`): the mask's kind, where its
    // column is in acts, and - for `mse_bwd` - where the step's mean factor is (acts): batch / rows still counting, so
    // the whole batch's mean becomes the mean over the rows that count. 16 bytes.
    row_mask: u32 = @backingInt(RowMask.every_row),
    mask_off: u32 = 0,
    mean_factor_off: u32 = 0,
    _p16: u32 = 0,
    // -- A plan's shape (`broadcast_rows`, `plan_score_combine`): the candidates per state, the plan's length in
    // decisions, the dynamics heads every candidate is rolled under, and the value heads at each depth. 16 bytes.
    plan_candidates: u32 = 1,
    plan_horizon: u32 = 1,
    plan_dynamics_heads: u32 = 1,
    plan_value_heads: u32 = 1,
    // -- The plan's pessimism (`plan_score_combine`): beta, the score's price per standard deviation of the heads'
    // disagreement (EfficientTDMPC's eq. 10). 16 bytes.
    plan_pessimism: f32 = 0,
    // The policy's plans per state (`copy_row_blocks`): the first rows of each state's block of candidates.
    plan_policy_plans: u32 = 0,
    // The copies `broadcast_rows` makes of each source row: a state's candidates, or its policy plans.
    row_copies: u32 = 1,
    _p19: u32 = 0,
    // -- MPPI's refit (`mppi_elites`, `mppi_refit`): the elites each state keeps, the weights' temperature, and the
    // spread's floor and ceiling (BMPC: 64, 0.5, 0.05, 2). 16 bytes.
    mppi_elites: u32 = 1,
    mppi_temperature: f32 = 0.5,
    mppi_min_spread: f32 = 0.05,
    mppi_max_spread: f32 = 2.0,
    // -- SuperTrack's failure barrier (`lat_barrier_bwd`): the feature columns it reads - the head's height, the
    // first of the up direction's three - its weight, and the head height's margin, in metres. 16 bytes.
    barrier_head_column: u32 = 0,
    barrier_up_column: u32 = 0,
    barrier_weight: f32 = 0,
    barrier_head_margin: f32 = 0.25,
    // -- The head height's width, and the tilt's margin and width (in 1 - cos of the up directions' angle). 16 bytes.
    barrier_head_width: f32 = 0.05,
    barrier_tilt_margin: f32 = 1.0,
    barrier_tilt_width: f32 = 0.1,
    _p20: u32 = 0,
    // -- The flow policy (the `flow_` kernels): the time every row is at (`flow_time`) - or, with `flow_time_per_row`
    // 1, each row's own at acts `t_off` - the time's sine-cosine pairs, and the Euler step's size. 16 bytes.
    flow_time: f32 = 0,
    flow_time_per_row: u32 = 0,
    flow_frequencies: u32 = 3,
    flow_step: f32 = 0.25,
    // -- Where a copy or an Euler step writes (its destination rows' stride, and their first column: `copy_columns`,
    // `copy_columns_from_gradients`, `flow_euler_step`), FlowDPG's step share (alpha) and its anchor's weight
    // (lambda). 16 bytes.
    destination_stride: u32 = 0,
    destination_column: u32 = 0,
    flow_step_share: f32 = 0,
    flow_anchor: f32 = 1,
    // -- FlowDPG's step floor: the length its step is scaled by when the flow moves less (a flow at rest learns
    // too); how MPPI weighs its elites (`MppiTemperature`); how many steps its warm start shifts a plan by (the
    // steps since the last decision, `mppi_begin`); and the step a tracking planner's decision was made at
    // (`plan_mailbox`). 16 bytes.
    flow_step_floor: f32 = 0,
    mppi_temperature_mode: u32 = 0,
    mppi_warm_shift: u32 = 1,
    plan_decision_step: u32 = 0,
    // -- Teacher 3: advantage normalisation's epsilon, added to the deviation (`fpo_normalize_advantages`, as
    // `zimrrl.normalizeAdvantages`); the clipped Adam's ELEMENT-WISE bound on each gradient after the global factor,
    // 0 for none (`adam_clipped`); the rest padding. 16 bytes.
    advantage_epsilon: f32 = 1.0e-8,
    gradient_element_clip: f32 = 0,
    /// Where a statistic writes its numbers, in params (`stat_` kernels, `critic_value_stats`, `fpo_ratio_stats`): one
    /// place for all of them, so no statistic's output can collide with the inputs it reads.
    stat_off: u32 = 0,
    /// The per-step cost's cap far from the reference (`boundedCost`, `lat_tracking_cost`); 0 for none.
    cost_cap: f32 = 0,
    // -- A plan's knots (`planKnots`): its first `plan_fine_steps` steps each a knot, then a knot every
    // `plan_knot_span` steps to the horizon's last; 0 fine steps for every step a knot. Then a statistic summed in
    // chunks (`ChunkedStatistic`): the terms a chunk holds, and where in params the chunks' sums go. 16 bytes.
    plan_fine_steps: u32 = 0,
    plan_knot_span: u32 = 1,
    stat_chunk: u32 = 0,
    stat_partials_off: u32 = 0,
    // -- The world model's change in units of each feature's typical change (`lat_advance`): whether it is, and
    // where the statistics are in acts - `count` means, then `count` spreads. 16 bytes.
    lat_increments_on: u32 = 0,
    lat_increments_at: u32 = 0,
    /// Row stride of a dense layer's output (`dense_fwd`); 0 means rows of `out_dim`. A stride wider than the layer
    /// writes into rows laid out for someone else - a simulator's padded action rows - leaving the gaps untouched.
    y_stride: u32 = 0,
    /// A dense layer's INPUT AFFINE (`inputAffine`): where in params each input column's shift and scale are -
    /// `in_dim` shifts, then `in_dim` scales - the layer reading each input as (input - shift) x scale. 0: none, the
    /// inputs as they are (no such region starts the parameters).
    in_affine_off: u32 = 0,
    // -- THE WORLD MODEL's HEADS (`LatentKit.heads`): the share of its head's output a step adds to the state
    // (`lat_advance`; 1 for SuperTrack's single head), and whether a gather reads its steps' record offsets from a
    // SCHEDULE at acts `lat_schedule_at` (`lat_gather`). Then THE PROJECTED STATE (`LatentKit.anchor_at`): whether
    // the world model's output is where the state is heading rather than its change, a step keeping a share of the
    // state (`lat_advance`) - the statistics at `lat_increments_at` are then the projection's, with each feature's
    // kept share after the means and the spreads. 16 bytes.
    lat_step_scale: f32 = 1.0,
    lat_schedule_on: u32 = 0,
    lat_schedule_at: u32 = 0,
    lat_anchor_on: u32 = 0,
    // -- THE ROOT IN IMAGINATION (`lat_gather`, `lat_root_step`, `lat_root_bwd`, `LatentKit.imagined_root`): whether
    // the policy's goal carries the root target, and where the root's two blocks are in acts, each [step][row][pose]
    // (`lat_root_pose_numbers` a pose): the root at each decision, and the reference's root at each decision's goal.
    // Then a step's decision, the root's velocity's and angular velocity's first columns in the features, the step's
    // seconds, and where the root's carried gradient is in dacts. 32 bytes.
    lat_root_target: u32 = 0,
    lat_roots_off: u32 = 0,
    lat_goal_roots_off: u32 = 0,
    lat_root_decision: u32 = 0,
    lat_root_velocity_column: u32 = 0,
    lat_root_angular_column: u32 = 0,
    lat_root_seconds: f32 = 0,
    lat_root_gradient_off: u32 = 0,
    // -- THE ROOT's COST (`lat_root_bwd`, `lat_root_drift`): the weights of the drift's position and rotation in the
    // policy's loss, the scale a decision's cost takes there (its decisions over the rows), and whether the decision's
    // root target is read by a policy step (none at the rollout's last state). 16 bytes.
    lat_root_position_weight: f32 = 0,
    lat_root_rotation_weight: f32 = 0,
    lat_root_cost_scale: f32 = 0,
    lat_root_read_by_policy: u32 = 0,
    // -- MUON (`kit_mlp.Muon`): a product's scales - out = alpha (A B) + beta D, B read transposed or not - the
    // momentum, the DECOUPLED weight decay's factor (rate x decay: Muon's, and AdamW's in `adamw_amsgrad`) and the
    // step's length (the adjusted rate). Then A FLOW's
    // DRIFTING NOISE (`ou_noise_step`): how much of itself it keeps from one decision to the next, and the scale its
    // starting point takes. 32 bytes.
    muon_alpha: f32 = 1.0,
    muon_beta: f32 = 0,
    muon_b_transposed: u32 = 0,
    muon_momentum: f32 = 0,
    decoupled_decay: f32 = 0,
    muon_step: f32 = 0,
    flow_noise_correlation: f32 = 0,
    flow_noise_scale: f32 = 0,
    // -- THE WORLD MODEL's RUNNING STATISTICS (`lat_world_moments`): how many transitions its running moments take
    // before they stay as they are - 0, none - and the epsilon its change's spreads take. Then whether a statistic
    // weighs each feature's terms by its loss weight at acts `u_off` (`stat_no_change_error`,
    // `stat_mean_square_difference`: the world model's gate in the loss's own units); 0, every term weighs 1. And the
    // clip's frames a decision advances (`lat_gather_policy_starts`: robot_track's `decide_every`). 16 bytes.
    lat_moments_limit: f32 = 0,
    lat_change_epsilon: f32 = 0,
    stat_weights_on: u32 = 0,
    lat_decision_frames: u32 = 1,
    // -- THE REWARD IN IMAGINATION (`lat_super_mimic_reward`): how many bodies the model has, the world among them, and
    // which is the character's root; then SuperMimic's six scales and its two weights (`robot.SuperMimicScales`), set
    // from the task's so that the reward in imagination is the judge's own (`latRewardScales` reads them back); and
    // whether a gather fills the root's blocks (`lat_gather`) - the root imagined, for the policy's root target
    // (`lat_root_target`) or for the reward alone, whose bodies hang from it - and the first of the world's up's three
    // columns among the features (`lat_world_tilt`). 48 bytes.
    lat_bodies: u32 = 0,
    lat_reward_root: u32 = 0,
    reward_body_position_scale: f32 = 0,
    reward_body_rotation_scale: f32 = 0,
    reward_body_velocity_scale: f32 = 0,
    reward_body_angular_scale: f32 = 0,
    reward_root_position_scale: f32 = 0,
    reward_root_rotation_scale: f32 = 0,
    reward_body_weight: f32 = 0,
    reward_root_weight: f32 = 0,
    lat_root_blocks: u32 = 0,
    lat_up_column: u32 = 0,
    // -- THE REWARD AS THE POLICY's LOSS (`lat_super_mimic_reward_bwd`, `lat_root_bwd`, `lat_act_bwd`): where each
    // rolled state's gradient with respect to its root's pose is in dacts, [state - 1][row]
    // [`lat_root_gradient_numbers`] - 0, none: the region is never at the start of the gradients; then the ACTION RATE
    // at a decision: the pull toward the action before and toward the action after, and at the window's first decision
    // where the action given before the window is in acts - 0, none, the action before then the previous step's raw one
    // (`lat_prev`). The reward's discount a decision is `gamma`. 16 bytes.
    lat_reward_pose_gradient_off: u32 = 0,
    lat_rate_previous: f32 = 0,
    lat_rate_next: f32 = 0,
    lat_rate_start_off: u32 = 0,
    // -- THE CONTACT TERM IN IMAGINATION (`lat_super_mimic_reward`, `lat_super_mimic_reward_bwd`): where the goals'
    // reference feet are in acts, [state - 1][row][`lat_table_contacts`] - each foot's contact and its height in the
    // goal's clip; 0, none: the term is not charged - and the two feet's bodies (`robot.ContactFeet`), a word; then
    // SuperMimic's contact weight, the sigmoid's width and the slip's scale (`robot.SuperMimicScales`), and a word. 32
    // bytes.
    lat_contacts_off: u32 = 0,
    lat_left_foot: u32 = 0,
    lat_right_foot: u32 = 0,
    _p30: u32 = 0,
    reward_contact_weight: f32 = 0,
    reward_contact_width: f32 = 0,
    reward_contact_slip_scale: f32 = 0,
    _p31: u32 = 0,
    // -- THE JOINT LIMITS IN IMAGINATION (`lat_super_mimic_reward`, `lat_super_mimic_reward_bwd`): where the bodies'
    // ball limits are in acts, [body][`lat_limit_numbers`] - 0, none: the term is not charged; then SuperMimic's
    // joint-limit weight (`robot.SuperMimicScales`), and two words. 16 bytes.
    lat_limits_off: u32 = 0,
    reward_joint_limit_weight: f32 = 0,
    _p32: u32 = 0,
    _p33: u32 = 0,
    // -- THE FALL IN IMAGINATION (`lat_super_mimic_reward`): SuperMimic's soft termination in the robot's units
    // (`robot.SoftFall`) - the fall's height and its sigmoid's width in metres, the tilt and its width - and the root's
    // up axis in the root's own frame (`robot.rootUpAxis`), its three numbers; then where the policy's raw actions
    // are, from decision 0, [decision][row][`count`] - 0, none: no action rate is written. 32 bytes.
    reward_fall_height: f32 = 0,
    reward_fall_height_width: f32 = 0,
    reward_fall_tilt: f32 = 0,
    reward_fall_tilt_width: f32 = 0,
    lat_root_up_x: f32 = 0,
    lat_root_up_y: f32 = 0,
    lat_root_up_z: f32 = 0,
    lat_rate_raw_off: u32 = 0,
    // -- THE SURVIVAL ALONG A ROLLOUT (`lat_survival`, `lat_super_mimic_reward_bwd`, `lat_act_bwd`): where each rolled
    // state's survival is in acts, [state - 1][row], then the survival past the horizon, [row] - 0 for the gradients'
    // kernels: none, every state at 1; where each state's soft termination's gradient is in dacts, [state - 1][row] -
    // 0 for the reward's gradient: none charged; SuperMimic's action-rate weight (`robot.SuperMimicScales`); and, for
    // the action rate's gradient at one decision, where the survival of the state its action leads to is (0, none).
    // 16 bytes.
    lat_survival_off: u32 = 0,
    lat_termination_gradient_off: u32 = 0,
    reward_action_rate_weight: f32 = 0,
    lat_rate_survival_off: u32 = 0,
    // -- THE CRITIC's INPUTS ALONG A POLICY's ROLLOUT (`lat_critic_inputs`): its two ends, which the rollout's own
    // blocks do not hold (`latGatherCriticEnds`) - where the reference at the start's own frame is, its features
    // [row][`lat_features`] and its root [row][pose], and where the reference a decision past the horizon is, its
    // features [row][`lat_features`]; and a lambda-return's soft dones (`value_lambda_combine`): each row's done of
    // the state its step reached, [rows] - 0 for none, no trace cut. 16 bytes.
    lat_critic_start_reference_off: u32 = 0,
    lat_critic_start_root_off: u32 = 0,
    lat_critic_last_goal_off: u32 = 0,
    value_dones_off: u32 = 0,
    // -- THE RETURN PAST THE HORIZON (`lat_survival`, `lat_critic_bootstrap_bwd`): where the reward critic's value of
    // each row's last rolled state is in acts, [row] - 0, none: no critic bootstraps the return past the horizon - and
    // where the loss's gradient with respect to it goes, in dacts [row]; then where the gradient of the critic's input
    // at that state is, in dacts [row][`latCriticWidth`]; and, without a critic, the return past the horizon as one
    // number for every row, in the survival walk's units (`lat_survival`) - 0, none. 16 bytes.
    lat_bootstrap_off: u32 = 0,
    lat_bootstrap_gradient_off: u32 = 0,
    lat_critic_input_gradient_off: u32 = 0,
    lat_horizon_value: f32 = 0,
    // -- THE WAY BACK UNDER THE DISTANCE (`lat_super_mimic_reward_bwd`): where each row's flag is in acts, [row] - 1
    // for a row of the policy's batch inside a return, learned under SuperTrack's distance bounded far from the
    // reference in place of the reward, 0 for a row under the reward; 0, none: every row under the reward - then the
    // distance's weight, the distance at which its pull stops growing (`latBoundedDistanceBackward`), and a word. 16
    // bytes.
    lat_distance_rows_off: u32 = 0,
    lat_distance_weight: f32 = 0,
    lat_distance_scale: f32 = 0,
    _p36: u32 = 0,
    // -- THE REFERENCE's CLOCKS AND BLENDS IN THE GATHERS (`lat_window_clocks`, `lat_start_clocks`,
    // `lat_reference_bodies`, and the gathers that read what they keep): where each gathered step's clock is in
    // acts, [row][step][`lat_record_clock_numbers`] over `latClockSteps` steps a row; where a blending step's bodies
    // are kept, [row][step][body][`lat_kept_body_numbers`]; where the model's bodies' parents are, [body], each a
    // float holding an integer; the root body; a physics step's seconds; and a word. 24 bytes.
    lat_clocks_off: u32 = 0,
    lat_kept_bodies_off: u32 = 0,
    lat_parents_off: u32 = 0,
    lat_root_body: u32 = 0,
    lat_step_seconds: f32 = 0,
    _p37: u32 = 0,
    // -- THE POSE AUTOENCODER's LOSSES (`autoencoder_reconstruction_gradient`, `autoencoder_latent_gradient`): the
    // weight of a value's error and of its change's - the frames' 3 and 15, the latents' 0.01 and 0.1. 8 bytes, the
    // row's last.
    autoencoder_value_weight: f32 = 0,
    autoencoder_change_weight: f32 = 0,
    // -- THE RISE GOAL IN THE KINEMATIC FLOW's INPUT ROWS (`flow_reference_rows`, `flow_sample_begin`,
    // `flow_goal_guidance`): where the goals are in acts - each frame's in training, [frame][`flow_goal_width`]; each
    // rollout's start in sampling, [rollout][`flow_goal_width`] - the share of the training rows whose goal is dropped,
    // how far a sampled frame's countdown has run, in the cap's units, and the guidance's weight w, the goal's velocity
    // weighed against the free flow's. 16 bytes.
    flow_goal_off: u32 = 0,
    flow_goal_drop: f32 = 0,
    flow_goal_elapsed: f32 = 0,
    flow_goal_guidance: f32 = 0,
    // -- THE DATA AT ANOTHER SPEED (`timescale_rows`): how many windows of frames a batch holds and the first of its
    // rows a call writes; the frames a window holds where its rows lie window by window (every frame of the first
    // window, then the second's - the chunk autoencoder's), 0 where they lie frame by frame (every window's first
    // frame, then every window's frame 1 - the pose autoencoder's and the flow's); and a pushed window's spring, its
    // damping times a frame's seconds (`zm.restSpringShare`'s y dt, the funnel's). 16 bytes.
    timescale_pairs: u32 = 0,
    timescale_first_row: u32 = 0,
    timescale_window_frames: u32 = 0,
    timescale_push_rate: f32 = 0,
    // -- THE KINEMATIC FLOW's FORM (`flow_reference_rows`, `flow_sample_begin`, `timescale_rows`): the frames a sample
    // makes (`flowChunkFrames`: 0 reads as 1); the table rows from one of a training row's frames to the next
    // (`flowFrameStep`: 0 reads as 1); the frames a sample's projection reaches (`flowProjection`: below 1 reads as 1,
    // the next frame itself); and 1 where the path's point is given to the network at one size (`flowPathScale`).
    // 16 bytes.
    flow_chunk_frames: u32 = 0,
    flow_frame_step: u32 = 0,
    flow_projection: f32 = 0,
    flow_path_scaling: u32 = 0,
    // -- THE CHUNK CODE (`chunk_autoencoder_gradient`, `chunk_code_gradient`, `code_flow_rows`, `code_sample_begin`,
    // `chunk_decoder_inputs`, `chunk_decode_frames`, the shortcut's `shortcut_rows`, `shortcut_midpoint`,
    // `shortcut_target`): the width of the flow's condition where it is not the path's own frame
    // (`flowConditionWidth`: 0 reads as the path's width) - the pose a chunk's code is drawn after; where in dacts the
    // code's own loss terms go, for the log (`chunk_code_gradient`); the shortcut's levels L, its steps 1 to 2^-L (0: a
    // flow with no step in its rows, `flowShortcutLevels`); and the first consistency row of a training batch, the rows
    // from it to `rows` taught by the network's own two half steps. 16 bytes.
    flow_condition_width: u32 = 0,
    code_terms_off: u32 = 0,
    flow_shortcut_levels: u32 = 0,
    flow_shortcut_first_row: u32 = 0,
    // -- THE PAIRED NOISE (`code_flow_rows` and the shortcut's kernels, through `flowSourceDraw`): 1 where a training
    // row's source may be the noise its window's chunk was sampled under - the window's noise row, its fifth float,
    // naming a row of the noise table - and 0 where every row's source is drawn afresh; where the batch's windows are
    // in acts, `timescale_window_floats` a window, a training row's window its own; where the noise table is, `in_dim`
    // numbers a row. Then THE TIME's COLUMN where it is not the kinematic flow's (`flowTimeColumn`): 0 reads as the
    // chunk code's row [z | condition | goal | t | h]; above 0 the column itself - zimrnum_flow's rows [x | t | h] put
    // it at 1, and the mean flow's kernels then read that page's rows (its plan's 4.9, D9). 16 bytes.
    flow_noise_pairs: u32 = 0,
    flow_windows_off: u32 = 0,
    flow_noises_off: u32 = 0,
    flow_time_column: u32 = 0,
    // -- THE FORWARD ALONG A DIRECTION (`dense_fwd_tiled`, `dense_fwd_tensor`; `forwardInput`, `blockedStart`): 1
    // where the blocked forward computes its linear part's move along its inputs' move - no bias, each input's move
    // times the input affine's scale alone - its activation then linear (`act`, the caller's); 0, the forward itself.
    // The simple `dense_fwd` does not read it. Then THE LINE FLOW's PAIRING (`line_flow_rows`): 1 where a noise is
    // paired with its own landing, 0 where with a draw of its own - and from 2 up, B: noises and draws paired by rank
    // within groups of B rows, minibatch OT (`lineFlowGroupSize`). Then THE LINE FLOW's TARGET (`line_flow_rows`): 0
    // the pair's velocity, x1 - x0; 1 its data x1 - the landing an x-predicting network is taught (DynaFlow+'s
    // X1-hat; zimrnum_flow's plan, 1.12). Then THE MEAN FLOW's DIRECTION's SOURCE (`mean_flow_tangent_rows`): 0 the
    // network's own velocity, the boundary pass's - iMF's; 1 each jump row's own straight velocity, its target - the
    // original MeanFlow's (zimrnum_flow's plan, 1.11 and U8). 16 bytes.
    dense_along_direction: u32 = 0,
    line_flow_sorted: u32 = 0,
    line_flow_target: u32 = 0,
    mean_flow_direction_source: u32 = 0,
    // -- THE MEAN FLOW (`code_flow_rows`, `mean_flow_boundary`, `mean_flow_tangent_rows`, `mean_flow_gradient`,
    // `code_sample_begin`): `flow_mean` 1 for a mean flow's rows and samples - a jump column after the time; a
    // training batch's first `flow_mean_jump_rows` rows jump, the rest jump nothing (flow matching); the logit-normal
    // the rows' times are drawn from, its location and scale (`meanFlowRow`); the floor under a row's loss in its
    // weight (`mean_flow_gradient`). Then THE GOAL's GAIN AS A COLUMN (`goalGainColumn`, `goal_gain_free_rows`,
    // `goal_gain_free_target`): `flow_goal_gain` 1 for a column after the jump, 1 - 1/w; the largest gain a training
    // row draws, and the power of the law it draws from - a sample's own gain is `flow_goal_guidance`'s. 32 bytes.
    flow_mean: u32 = 0,
    flow_mean_jump_rows: u32 = 0,
    flow_mean_time_location: f32 = 0,
    flow_mean_time_scale: f32 = 0,
    flow_mean_loss_floor: f32 = 0,
    flow_goal_gain: u32 = 0,
    flow_goal_gain_most: f32 = 0,
    flow_goal_gain_power: f32 = 0,
    // -- WHAT A PLAYER ASKS, IN THE GOAL (`flowGoalWidth`): how many numbers every goal holds after the state asked -
    // a player's input (`character_input.numbersInto`), for a flow that a stick steers. 0, none: the goal of the
    // kinematic flow, every caller's as it was. Then WHAT A FLOW OVER CODES ANSWERS (`FlowAnswer`): 0 its velocity.
    // Then whether its network reads every number of a code at one size (`flowInputScale`): 0, as large as it is. Then
    // a word. 16 bytes.
    flow_goal_input_numbers: u32 = 0,
    flow_answer: u32 = 0,
    flow_unit_inputs: u32 = 0,
    _p40: u32 = 0,
};

/// The activation buffer is the one that grows: eight times the others. Everything the latent
/// world model's training keeps RESIDENT on the GPU lives in it - the rollout's blocks, and past them
/// the reference tables and the window starts. Every buffer is sized by its own field here, on the GPU and in the
/// CPU twin alike; the twin's arrays are static, so for the pages this is 8 MB of wasm memory on every page using the
/// kit (`zn_mlp_sizes.zig`; the trainer's sizes are its own).
pub const acts_len: u32 = sizes.acts_len;

/// THE REPLAY OF RECORDS (`robot_latent_kit.RecordRing`), a buffer of its own: the characters' records and a
/// planner's candidates', read by every gather (`lat_gather`, `lat_gather_start_actions`) and the running statistics'
/// fold (`lat_world_moments`), written by uploads and by copies from a simulator. Apart from the activations so that
/// a long replay does not take the batches' room. It is the EIGHTH storage buffer, WebGPU's guaranteed floor for a
/// shader stage: a binding past it is not an error anywhere, its writes silently dropped (compute_host.zig tells
/// that story), so this module has no room for a ninth.
pub const ring_len: u32 = sizes.ring_len;

/// The activation gradients' buffer, sized on its own: a learner's backward keeps a gradient for every activation of
/// every application it learns from - EfficientTDMPC's rollout over a whole batch of windows, every head at every step
/// - so it grows with the batch, where the parameters and their gradients and moments grow only with the networks
/// (`config.max` each). 4 MB for the pages (`zn_mlp_sizes.zig`).
pub const dacts_len: u32 = sizes.dacts_len;

pub const Buffers = extern struct {
    acts: [acts_len]f32,
    dacts: [dacts_len]f32,
    params: [config.max]f32,
    grads: [config.max]f32,
    adam_m: [config.max]f32,
    adam_v: [config.max]f32,
    loss: [config.max]f32,
    /// Last, so every other buffer keeps its binding number and its place in a loan (`compute_host`'s borrowed).
    ring: [ring_len]f32,
};

pub const g = k.Globals(@This());
const b_acts = g.bind(.acts);
const b_ring = g.bind(.ring);
const b_dacts = g.bind(.dacts);
const b_params = g.bind(.params);
const b_grads = g.bind(.grads);
const b_m = g.bind(.adam_m);
const b_v = g.bind(.adam_v);
const b_loss = g.bind(.loss);
const params = g.uniform();

pub inline fn activate(x: f32, act: u32) f32 {
    if (act == @backingInt(Act.tanh)) {
        return tanh(x);
    }
    if (act == @backingInt(Act.relu)) {
        return @max(x, 0.0);
    }
    if (act == @backingInt(Act.elu)) {
        // PyTorch's default alpha, XMimic's.
        const elu_alpha: f32 = 1.0;
        return zm.elu(x, elu_alpha);
    }
    return x;
}

/// The activation's derivative, from its OUTPUT: tanh' = 1 - y^2, relu' = [y > 0], and ELU's 1 above zero and y + 1
/// at and below it (`zm.eluSlopeOfOutput`).
inline fn derivative(y: f32, act: u32) f32 {
    if (act == @backingInt(Act.tanh)) {
        return 1.0 - y * y;
    }
    if (act == @backingInt(Act.relu)) {
        return if (y > 0.0) 1.0 else 0.0;
    }
    if (act == @backingInt(Act.elu)) {
        const elu_alpha: f32 = 1.0;
        return zm.eluSlopeOfOutput(y, elu_alpha);
    }
    return 1.0;
}

/// Input rows are `in_dim` apart unless a stride is given (an interleaved block).
inline fn inputStride() u32 {
    return if (params.stride != 0) params.stride else params.in_dim;
}

inline fn outputStride() u32 {
    return if (params.y_stride != 0) params.y_stride else params.out_dim;
}

/// AN INPUT AS A DENSE LAYER READS IT, column `column` of its inputs: as it is, or - with an input affine
/// (`in_affine_off`) - shifted and scaled, (value - shift) x scale, that column's shift and scale read from the
/// parameters. A NORMALISER OF A NETWORK's INPUTS, applied where its first layer reads them - the world model's
/// (`LatentKit.inputs_affine_at`), as SuperMimic's model normalises its state and action and XMimic's its whole input
/// - so the rows it reads keep their own units for every other reader of them. With the affine the forward, the
/// weights' gradient and the inputs' gradient all read through it: the layer is trained in the normalised inputs.
inline fn inputAffine(value: f32, column: u32) f32 {
    if (params.in_affine_off == 0) {
        return value;
    }
    const shift: f32 = b_params[params.in_affine_off + column];
    const scale: f32 = b_params[params.in_affine_off + params.in_dim + column];
    const shifted: f32 = value - shift;
    return shifted * scale;
}

/// THE INPUT AFFINE WITHOUT A BRANCH, for the blocked products' loads (`blockedLeft`): `inputAffine`'s number, bit for
/// bit, chosen by masks where `inputAffine` returns early. A blocked product unrolls its slab load eight times, and a
/// branch in each copy becomes, once the kernel is translated to WGSL, a conditional with the rest of the kernel nested
/// inside it: the step's two barriers end up ten conditionals deep. The conditions are uniform, so the WGSL is valid,
/// but a GPU driver compiling those barriers is then left to prove ten levels of uniformity, and at least one phone's
/// driver computed the blocked sums wrongly there. With masks the load is free of branches, as every other operand's
/// load already is (`ok` collapsing an index to 0), and the barriers sit one conditional deep, like zn_matmul's tiles.
///
/// Without an affine both indices collapse to 0 - a read always inside the parameters - and the affine's number made
/// from it is discarded: the masks keep every bit of the input. With one, they keep every bit of (value - shift) x
/// scale, the same operations in the same order as `inputAffine`'s.
inline fn inputAffineMasked(value: f32, column: u32) f32 {
    const has_affine: u32 = @intFromBool(params.in_affine_off != 0);
    const shift_at: u32 = (params.in_affine_off + column) * has_affine;
    const scale_at: u32 = (params.in_affine_off + params.in_dim + column) * has_affine;
    const shifted: f32 = value - b_params[shift_at];
    const affine_value: f32 = shifted * b_params[scale_at];
    // Every bit set where there is an affine, none where there is not.
    const affine_mask: u32 = 0 -% has_affine;
    const input_bits: u32 = @bitCast(value);
    const affine_bits: u32 = @bitCast(affine_value);
    const chosen_bits: u32 = (affine_bits & affine_mask) | (input_bits & ~affine_mask);
    return @bitCast(chosen_bits);
}

/// The factor an input's gradient takes back through the input affine (`inputAffine`): d input = scale x d (the
/// layer's normalised input) - and 1 without an affine, which leaves a gradient's bits as they are.
inline fn inputAffineScale(column: u32) f32 {
    if (params.in_affine_off == 0) {
        return 1.0;
    }
    return b_params[params.in_affine_off + params.in_dim + column];
}

/// A FORWARD's INPUT AS ITS SUMS READ IT, at `column`: through the input affine (`inputAffineMasked`) - or, along a
/// direction (`dense_along_direction`), the input's move through the affine's scale alone: (x - shift) x scale moves
/// by x' x scale when x moves by x', its shift a constant.
inline fn forwardInput(value: f32, column: u32) f32 {
    if (params.dense_along_direction != 0) {
        return value * inputAffineScale(column);
    }
    return inputAffineMasked(value, column);
}

/// y[r, o] = act(b[o] + sum_i x[r, i] W[i, o]), each input through the layer's affine (`inputAffine`); one thread per
/// (r, o).
pub fn dense_fwd(id: u32) void {
    if (id >= params.rows * params.out_dim) {
        return;
    }
    const r: u32 = id / params.out_dim;
    const o: u32 = id % params.out_dim;
    var acc: f32 = b_params[params.w_off + params.in_dim * params.out_dim + o];
    var i: u32 = 0;
    while (i < params.in_dim) : (i += 1) {
        const input: f32 = inputAffine(b_acts[params.x_off + r * inputStride() + i], i);
        acc += input * b_params[params.w_off + i * params.out_dim + o];
    }
    b_acts[params.y_off + r * outputStride() + o] = activate(acc, params.act);
}

/// THE APPLIED ACTION's TERMS, ADDED TO A FIRST LAYER's SUM, THEN ITS ACTIVATION - one thread per (row, output). The
/// policy that sees the action applied before its decision reads it through a block of its own, its terms summed after
/// the goal's and the state's (the CPU learner's `policyWith` with `applied`): `y_off` holds the layer's linear sum
/// (bias, goal and state terms, from `dense_fwd`), and each applied number - `in_dim` of them, at `x_off`, rows
/// `stride` apart - adds itself times its weight, in order, before `act` is applied in place.
pub fn applied_add_activate(id: u32) void {
    if (id >= params.rows * params.out_dim) {
        return;
    }
    const r: u32 = id / params.out_dim;
    const o: u32 = id % params.out_dim;
    const y_at: u32 = params.y_off + r * params.out_dim + o;
    var sum: f32 = b_acts[y_at];
    var i: u32 = 0;
    while (i < params.in_dim) : (i += 1) {
        const applied_number: f32 = b_acts[params.x_off + r * inputStride() + i];
        const weight: f32 = b_params[params.w_off + i * params.out_dim + o];
        sum += applied_number * weight;
    }
    b_acts[y_at] = activate(sum, params.act);
}

/// dy[r, o] *= act'(y[r, o]), in place: the gradient at the pre-activation.
pub fn act_bwd(id: u32) void {
    if (id >= params.rows * params.out_dim) {
        return;
    }
    const y: f32 = b_acts[params.y_off + id];
    b_dacts[params.dy_off + id] = b_dacts[params.dy_off + id] * derivative(y, params.act);
}

/// dx[r, i] = sum_o dz[r, o] W[i, o], back through the input affine (`inputAffineScale`); one thread per (r, i).
pub fn dense_bwd_x(id: u32) void {
    if (id >= params.rows * params.in_dim) {
        return;
    }
    const r: u32 = id / params.in_dim;
    const i: u32 = id % params.in_dim;
    var acc: f32 = 0.0;
    var o: u32 = 0;
    while (o < params.out_dim) : (o += 1) {
        acc += b_dacts[params.dy_off + r * params.out_dim + o] * b_params[params.w_off + i * params.out_dim + o];
    }
    b_dacts[params.dx_off + id] = acc * inputAffineScale(i);
}

/// gW[i, o] = sum_r x[r, i] dz[r, o], then gb[o] = sum_r dz[r, o] - each x through the input affine
/// (`inputAffine`): one thread per weight.
pub fn dense_bwd_w(id: u32) void {
    const weights: u32 = params.in_dim * params.out_dim;
    if (id >= weights + params.out_dim) {
        return;
    }
    var acc: f32 = 0.0;
    var r: u32 = 0;
    if (id < weights) {
        const i: u32 = id / params.out_dim;
        const o: u32 = id % params.out_dim;
        while (r < params.rows) : (r += 1) {
            const input: f32 = inputAffine(b_acts[params.x_off + r * inputStride() + i], i);
            acc += input * b_dacts[params.dy_off + r * params.out_dim + o];
        }
    } else {
        const o: u32 = id - weights;
        while (r < params.rows) : (r += 1) {
            acc += b_dacts[params.dy_off + r * params.out_dim + o];
        }
    }
    if (params.accumulate != 0) {
        b_grads[params.w_off + id] += acc;
    } else {
        b_grads[params.w_off + id] = acc;
    }
}

// -- THE DENSE LAYERS IN BLOCKS --
//
// The three dense kernels above - and Muon's products - as one REGISTER-BLOCKED PRODUCT, the standard form of a matrix
// product on a GPU. A product C = A B, A `rows` x `inner` and B `inner` x `columns`, is cut into blocks of 64 x 64 of
// C, one workgroup each, and each of the workgroup's 64 lanes keeps 8 x 8 of the block's sums in its own registers:
// two RUNS of four neighbouring rows by two runs of four neighbouring columns, each pair of runs half a block apart.
//
//     a lane's rows      block_row + 32 r + 4 lane_row + i            r = 0, 1    i = 0..3    lane_row    = lane / 8
//     a lane's columns   block_column + 32 r + 4 lane_column + j      r = 0, 1    j = 0..3    lane_column = lane % 8
//
// The inner index runs in STEPS of 16. At each step the workgroup copies the step's SLABS into workgroup memory - A's
// 64 rows of the block at the step's 16 inner indices, and B's 16 inner indices at the block's 64 columns, 16 numbers
// of each a lane - then each lane takes, for each of the step's inner indices, its 8 rows' numbers of A and its 8
// columns' of B, and adds their 64 products to its 64 sums:
//
//     slab of A, inner-major                         slab of B, inner-major
//       inner 0    [ row 0 ... row 63 | 4 unused ]     inner 0    [ column 0 ... column 63 | 4 unused ]
//       ...                                            ...
//       inner 15   [ row 0 ... row 63 | 4 unused ]     inner 15   [ column 0 ... column 63 | 4 unused ]
//
//     a step, for each lane:   32 global reads, 256 reads of workgroup memory, 1,024 multiply-adds
//
// A dense layer's sums are few beside the numbers they read - each number of A takes part in `columns` products, each
// of B in `rows` - so what bounds such a kernel is how it reads its numbers, not how many products it makes. Three
// things decide that, each settled below: which numbers a group of lanes reads at once from global memory, how the
// lanes meet in workgroup memory, and whether a read is waited for.
//
// READ ALONG THE OPERAND's OWN ROWS. A GPU fetches global memory in pieces of 32 neighbouring bytes, and one
// instruction of a group of 32 lanes costs a fetch for each piece its lanes touch. An operand whose numbers run along
// the block's side - the weights W[inner][column] of a forward, the gradient dz[batch][output] and the inputs
// x[batch][input] of the weights' gradient - is read with each lane on its own row or column of the block: 32
// neighbours, four pieces. An operand whose numbers run along the inner index - the inputs x[row][inner] of a forward,
// the gradient dz[row][inner] and the weights W[column][inner] of the inputs' gradient - would cost a piece for every
// lane read that way, each lane on its own row. It is read with EIGHT LANES ALONG THE INNER INDEX instead: eight
// neighbours of one row, four rows at once - four pieces again - and written into its slab transposed (`OperandLay`,
// `slabPlace`):
//
//     lay along the block       lane t's copy c at side t,                inner c          (16 copies of 1 number)
//     lay along the inner       lane t's copy c at side t / 8 + 8 (c % 8), inner t % 8 + 8 (c / 8)
//
// Read the other way, an instruction of the inputs' gradient touched 32 pieces for each of its two operands.
//
// MEETING IN WORKGROUP MEMORY. Workgroup memory is 32 banks of 4 bytes, and lanes of one group that reach different
// addresses in one bank wait for each other; lanes that read one address share it at once (a broadcast). A slab's row
// is 68 numbers, not 64: the eight lanes that write one row's neighbouring inner indices write numbers 68 apart -
// banks 4 apart, the four rows of an instruction between them, every lane its own bank - where rows of 64 would put
// all eight in one bank. Reading, a lane takes its four rows of a run at four neighbouring addresses, and of a group of
// 32 lanes those of one `lane_row` read the same four: A's numbers of an instruction are 4 addresses 4 banks apart,
// each for 8 lanes, and B's 8 addresses 4 banks apart, each for 4 lanes. Four neighbours a lane is what a driver may
// fetch as one read of 16 bytes.
//
// THE NEXT STEP's NUMBERS READ WHILE THIS STEP's ARE MULTIPLIED. A read from global memory takes hundreds of cycles to
// arrive. Each lane reads the next step's 32 numbers into registers right after the step's slabs are written,
// multiplies the step's slabs, and writes the next step's slabs from those registers at the next turn: the reads
// travel while the products are made, and the steps of 16 make a pair of barriers for every 1,024 multiply-adds of a
// lane.
//
// EACH SUM IN THE UNTILED KERNEL's ORDER: the bias or zero first, then the inner index ascending, step after step - so
// on the CPU twin, which reads a lane's numbers straight from global memory - each row's of A and each column's of B
// once an inner index - the results are the untiled kernels' bits; on a device they differ only where a driver
// contracts a multiply-add differently. Where a sum's numbers are read from, and when, changes no bit of it.
//
// THE RULES OF A BARRIER (`zn_matmul`'s): no early return - every lane walks every step and reaches every barrier, only
// the final writes are guarded; the block's coordinates from the global id; loads masked by multiplication, not
// selection - an out-of-range index collapses to 0 and its value to 0.
//
// A DISPATCH of a blocked kernel is 64 lanes for each 64 x 64 block of its output (`denseTiledInvocations`).

/// A block's side: 64 x 64 sums, one workgroup's.
const dense_block: u32 = 64;
/// The lanes along a block's side - the module's 64 lanes as an 8 x 8 grid - and each lane's sums along it: 8 x 8.
const dense_lane_grid: u32 = 8;
const dense_lane_sums: u32 = dense_block / dense_lane_grid;
/// A lane's sums along a side come in RUNS of four neighbours, held and added as one vector (`LaneVector`): two runs,
/// half a block apart.
const LaneVector = Vec;
const lane_vector_numbers: u32 = 4;
const dense_lane_runs: u32 = dense_lane_sums / lane_vector_numbers;
const dense_run_gap: u32 = dense_block / dense_lane_runs;
/// The inner indices a step copies into workgroup memory.
const dense_step: u32 = 16;
/// A slab's row in workgroup memory: the block's 64 numbers and 4 more, which nothing reads (the section's head says
/// why they are there).
const dense_slab_row: u32 = dense_block + 4;
/// The numbers each lane copies into each slab at each step: a slab's numbers over the workgroup's lanes.
const dense_lane_copies: u32 = dense_step * dense_block / (dense_lane_grid * dense_lane_grid);
/// The lanes that read neighbouring inner indices of one row, for an operand that lies along the inner index.
const dense_inner_lanes: u32 = 8;
const dense_slab_left = k.shared(f32, dense_step * dense_slab_row, "dense_slab_left");
const dense_slab_right = k.shared(f32, dense_step * dense_slab_row, "dense_slab_right");

/// THE FOUR BLOCKED PRODUCTS (`blockedProduct`): what each multiplies, where it reads A's and B's numbers, what its
/// sums start from and where they go.
pub const BlockedProduct = enum {
    /// A layer's forward, y = act(b + x W): A the inputs (acts `x_off`, rows `inputStride()` apart, each through the
    /// input affine), B the weights (params `w_off`, `out_dim` wide), each sum started at its column's bias. Or, with
    /// `dense_along_direction`, the forward's linear part ALONG A DIRECTION, y' = x' W - how its sums move when its
    /// inputs move along x': each input's move times the affine's scale alone (`forwardInput`), each sum started at
    /// zero, a bias not moving with the input; the activation then linear (the caller's `act`), an activation's slope
    /// being a kernel of its own, read at the forward's sums (`gelu_tangent`).
    dense_forward,
    /// The inputs' gradient, dx = dz W^T, back through the input affine's scales: A the gradient at the outputs (dacts
    /// `dy_off`), B the weights read transposed.
    dense_inputs_gradient,
    /// The weights' gradient, gW = x^T dz, and the bias's as one more row of A whose x is 1: A the inputs read
    /// transposed, B the gradient at the outputs - written, or added (`accumulate`).
    dense_weights_gradient,
    /// Muon's product, out = alpha (A B) + beta D, all in acts (`muon_matmul_tiled`).
    muon,
};

/// A blocked product's sizes: C is `rows` x `columns`, each sum over `inner` indices.
const BlockedShape = struct {
    rows: u32,
    columns: u32,
    inner: u32,
};

fn blockedShape(comptime product: BlockedProduct) BlockedShape {
    return switch (product) {
        .dense_forward => .{ .rows = params.rows, .columns = params.out_dim, .inner = params.in_dim },
        .dense_inputs_gradient => .{ .rows = params.rows, .columns = params.in_dim, .inner = params.out_dim },
        .dense_weights_gradient => .{ .rows = params.in_dim + 1, .columns = params.out_dim, .inner = params.rows },
        .muon => .{ .rows = params.rows, .columns = params.out_dim, .inner = params.in_dim },
    };
}

/// 0 or 1 as a float, for a masked load's value.
inline fn maskFloat(mask: u32) f32 {
    return _f32(mask);
}

/// A's number at row `row` and inner index `inner` - 0 where `ok` is 0, its index collapsed so that no read leaves the
/// operand's buffer.
inline fn blockedLeft(
    comptime product: BlockedProduct,
    row: u32,
    inner: u32,
    ok: u32,
) f32 {
    switch (product) {
        .dense_forward => {
            const at: u32 = (params.x_off + row * inputStride() + inner) * ok;
            return forwardInput(b_acts[at], inner * ok) * maskFloat(ok);
        },
        .dense_inputs_gradient => {
            const at: u32 = (params.dy_off + row * params.out_dim + inner) * ok;
            return b_dacts[at] * maskFloat(ok);
        },
        .dense_weights_gradient => {
            // Row `row` of A is input `row` across the batch - x transposed - or, for the row past the inputs, the
            // bias's 1.
            const is_input: u32 = @intFromBool(row < params.in_dim);
            const x_ok: u32 = ok & is_input;
            const one_ok: u32 = ok & (1 - is_input);
            const at: u32 = (params.x_off + inner * inputStride() + row) * x_ok;
            const x_value: f32 = inputAffineMasked(b_acts[at], row * x_ok);
            return x_value * maskFloat(x_ok) + maskFloat(one_ok);
        },
        .muon => {
            const at: u32 = (params.x_off + row * params.in_dim + inner) * ok;
            return b_acts[at] * maskFloat(ok);
        },
    }
}

/// B's number at inner index `inner` and column `column` - 0 where `ok` is 0, as A's.
inline fn blockedRight(
    comptime product: BlockedProduct,
    inner: u32,
    column: u32,
    ok: u32,
) f32 {
    switch (product) {
        .dense_forward => {
            const at: u32 = (params.w_off + inner * params.out_dim + column) * ok;
            return b_params[at] * maskFloat(ok);
        },
        .dense_inputs_gradient => {
            // The weights read transposed: the weight from input `column` to output `inner`.
            const at: u32 = (params.w_off + column * params.out_dim + inner) * ok;
            return b_params[at] * maskFloat(ok);
        },
        .dense_weights_gradient => {
            const at: u32 = (params.dy_off + inner * params.out_dim + column) * ok;
            return b_dacts[at] * maskFloat(ok);
        },
        .muon => {
            const straight: u32 = params.v_off + inner * params.out_dim + column;
            const transposed: u32 = params.v_off + column * params.in_dim + inner;
            const index: u32 = if (params.muon_b_transposed != 0) transposed else straight;
            return b_acts[index * ok] * maskFloat(ok);
        },
    }
}

/// Where column `column`'s sums start: its bias for a layer's forward, zero for every other product - and zero for the
/// forward along a direction (`dense_along_direction`), a bias not moving with the input. A column outside the output
/// (`ok` 0) reads the parameters' first number, a sum never written.
inline fn blockedStart(comptime product: BlockedProduct, column: u32, ok: u32) f32 {
    if (product != .dense_forward) {
        return 0.0;
    }
    if (params.dense_along_direction != 0) {
        return 0.0;
    }
    const at: u32 = (params.w_off + params.in_dim * params.out_dim + column) * ok;
    return b_params[at];
}

/// A finished sum, of row `row` and column `column` of the output, written where its product puts it. A function of
/// its own, called for each of a lane's 64 sums: inlined, its activation - a tanh, a few dozen instructions - would be
/// copied 64 times into the kernel.
fn blockedFinish(comptime product: BlockedProduct, row: u32, column: u32, sum: f32) void {
    switch (product) {
        .dense_forward => {
            b_acts[params.y_off + row * outputStride() + column] = activate(sum, params.act);
        },
        .dense_inputs_gradient => {
            b_dacts[params.dx_off + row * params.in_dim + column] = sum * inputAffineScale(column);
        },
        .dense_weights_gradient => {
            const gradient_at: u32 = params.w_off + row * params.out_dim + column;
            if (params.accumulate != 0) {
                b_grads[gradient_at] += sum;
            } else {
                b_grads[gradient_at] = sum;
            }
        },
        .muon => {
            const out_at: u32 = row * params.out_dim + column;
            const product_part: f32 = params.muon_alpha * sum;
            const added: f32 = if (params.muon_beta != 0) params.muon_beta * b_acts[params.u_off + out_at] else 0.0;
            b_acts[params.y_off + out_at] = product_part + added;
        },
    }
}

/// FOUR FINISHED SUMS of row `row` - a run of a lane's: its columns `first_column` and the 3 after it - each inside the
/// output written (`blockedFinish`). A function of its own, called 16 times a lane: inlined, each call's guards and its
/// writes would be copied as many times into the kernel.
fn blockedFinishFour(
    comptime product: BlockedProduct,
    shape: BlockedShape,
    row: u32,
    first_column: u32,
    four_sums: LaneVector,
) void {
    if (row >= shape.rows) {
        return;
    }
    inline for (0..lane_vector_numbers) |component| {
        const component_number: u32 = @intCast(component);
        const column: u32 = first_column + component_number;
        if (column < shape.columns) {
            blockedFinish(product, row, column, four_sums[component]);
        }
    }
}

/// A lane's place in a blocked output of `columns` columns: its block's first row and first column, its lane, and the
/// lane's row and column in the block's grid of lanes (`dense_lane_grid`).
const BlockLane = struct {
    block_row: u32,
    block_column: u32,
    lane: u32,
    lane_row: u32,
    lane_column: u32,
};

fn blockLane(id: u32, columns: u32) BlockLane {
    const lanes: u32 = dense_lane_grid * dense_lane_grid;
    const cell: u32 = id / lanes;
    const lane: u32 = id % lanes;
    const blocks_per_row: u32 = (columns + dense_block - 1) / dense_block;
    return .{
        .block_row = (cell / blocks_per_row) * dense_block,
        .block_column = (cell % blocks_per_row) * dense_block,
        .lane = lane,
        .lane_row = lane / dense_lane_grid,
        .lane_column = lane % dense_lane_grid,
    };
}

/// The invocations a blocked kernel's output of `rows` x `columns` takes: 64 for each of its 64 x 64 blocks.
pub fn denseTiledInvocations(rows: u32, columns: u32) u32 {
    const block_rows: u32 = (rows + dense_block - 1) / dense_block;
    const block_columns: u32 = (columns + dense_block - 1) / dense_block;
    return block_rows * block_columns * dense_lane_grid * dense_lane_grid;
}

/// The output row of a lane's sums' row `sum_row` (0..7, `BlockLane`): its run - the first four or the last four - and
/// its place in the run (the section's head).
fn laneSumRow(place: BlockLane, sum_row: u32) u32 {
    const run: u32 = sum_row / lane_vector_numbers;
    const in_run: u32 = sum_row % lane_vector_numbers;
    return place.block_row + dense_run_gap * run + lane_vector_numbers * place.lane_row + in_run;
}

/// The output column of a lane's column run `run` (0 or 1) - its first: the run's four columns follow it.
fn laneRunColumn(place: BlockLane, run: u32) u32 {
    return place.block_column + dense_run_gap * run + lane_vector_numbers * place.lane_column;
}

/// HOW AN OPERAND's NUMBERS LIE IN ITS BUFFER, which decides how a step's slab of it is read (the section's head):
/// neighbours along the block's side - a row of the operand running along the block's rows or columns - or neighbours
/// along the inner index.
const OperandLay = enum { along_block, along_inner };

/// A's lay in each product: the inputs of a forward, x[row][inner], the gradient of the inputs' gradient,
/// dz[row][inner], and Muon's left factor run along the inner index; the inputs of the weights' gradient, read
/// transposed - x[inner][row], the batch the inner index - along the block.
fn leftLay(comptime product: BlockedProduct) OperandLay {
    return switch (product) {
        .dense_forward, .dense_inputs_gradient, .muon => .along_inner,
        .dense_weights_gradient => .along_block,
    };
}

/// Whether B lies along the inner index in this dispatch: the weights read transposed by the inputs' gradient,
/// W[column][inner], and Muon's right factor when the dispatch reads it transposed (`muon_b_transposed`) - the one lay
/// a dispatch decides rather than its product.
inline fn rightLiesAlongInner(comptime product: BlockedProduct) bool {
    return switch (product) {
        .dense_forward, .dense_weights_gradient => false,
        .dense_inputs_gradient => true,
        .muon => params.muon_b_transposed != 0,
    };
}

/// WHERE A LANE's COPY GOES IN ITS SLAB: copy `copy` (0..15) of lane `lane` at place `side` along the block's side
/// (0..63) and at inner index `inner` of the step (0..15). For an operand that lies along the block, neighbouring lanes
/// at neighbouring places and a lane's copies at the step's inner indices one after another; for one that lies along
/// the inner index, eight lanes at one row's neighbouring inner indices, a lane's copies over the rows and the step's
/// two halves. Both fill the slab exactly once.
const SlabPlace = struct { side: u32, inner: u32 };

inline fn slabPlace(along_inner: bool, lane: u32, copy: u32) SlabPlace {
    const block_place: SlabPlace = .{ .side = lane, .inner = copy };
    const inner_place: SlabPlace = .{
        .side = lane / dense_inner_lanes + dense_inner_lanes * (copy % dense_inner_lanes),
        .inner = lane % dense_inner_lanes + dense_inner_lanes * (copy / dense_inner_lanes),
    };
    return if (along_inner) inner_place else block_place;
}

/// WHERE A LANE's COPY GOES IN A SLAB OF PAIRS - the tensor-core products', whose slabs hold two neighbouring inner
/// indices of a side in one word (`writeStepPairs`): a lane's copies 2p and 2p + 1 are such a pair, so the lane writes
/// the whole word. For an operand that lies along the block, lane t's copies are its side t at every inner index, in
/// order; for one that lies along the inner index, eight lanes read sixteen neighbouring numbers of one row - a pair
/// each - four rows at once, and a lane's eight pairs are rows eight apart:
///
///     lay along the block       lane t's copy c at side t,                inner c
///     lay along the inner       lane t's copy c at side t / 8 + 8 (c / 2), inner 2 (t % 8) + c % 2
///
/// Both fill the slab exactly once.
inline fn pairSlabPlace(along_inner: bool, lane: u32, copy: u32) SlabPlace {
    const pair: u32 = copy / 2;
    const half: u32 = copy % 2;
    const block_place: SlabPlace = .{ .side = lane, .inner = copy };
    const inner_place: SlabPlace = .{
        .side = lane / dense_inner_lanes + dense_inner_lanes * pair,
        .inner = 2 * (lane % dense_inner_lanes) + half,
    };
    return if (along_inner) inner_place else block_place;
}

/// HOW A STEP's COPIES ARE PLACED in their slabs: one number to a place (`slabPlace`), the f32 blocked products'; or
/// neighbouring inner indices in pairs (`pairSlabPlace`), the tensor-core products'.
const SlabPlacement = enum { singles, pairs };

inline fn copyPlace(
    comptime placement: SlabPlacement,
    along_inner: bool,
    lane: u32,
    copy: u32,
) SlabPlace {
    return switch (placement) {
        .singles => slabPlace(along_inner, lane, copy),
        .pairs => pairSlabPlace(along_inner, lane, copy),
    };
}

/// A STEP's COPIES OF A, for lane `place.lane`: its 16 numbers of A's slab at step `step`, read where `placement`
/// puts them (`copyPlace`) - 0 outside A (`blockedLeft`'s mask).
inline fn readLeftCopies(
    comptime product: BlockedProduct,
    comptime placement: SlabPlacement,
    shape: BlockedShape,
    place: BlockLane,
    step: u32,
) [dense_lane_copies]f32 {
    const along_inner: bool = leftLay(product) == .along_inner;
    const first_inner: u32 = step * dense_step;
    var copies: [dense_lane_copies]f32 = undefined;
    inline for (0..dense_lane_copies) |copy| {
        const copy_number: u32 = @intCast(copy);
        const slab_place: SlabPlace = copyPlace(placement, along_inner, place.lane, copy_number);
        const row: u32 = place.block_row + slab_place.side;
        const inner: u32 = first_inner + slab_place.inner;
        const in_left: u32 = @intFromBool(row < shape.rows) & @intFromBool(inner < shape.inner);
        copies[copy] = blockedLeft(product, row, inner, in_left);
    }
    return copies;
}

/// A STEP's COPIES OF B, for lane `place.lane`: its 16 numbers of B's slab at step `step`, as A's (`readLeftCopies`).
inline fn readRightCopies(
    comptime product: BlockedProduct,
    comptime placement: SlabPlacement,
    shape: BlockedShape,
    place: BlockLane,
    step: u32,
) [dense_lane_copies]f32 {
    const along_inner: bool = rightLiesAlongInner(product);
    const first_inner: u32 = step * dense_step;
    var copies: [dense_lane_copies]f32 = undefined;
    inline for (0..dense_lane_copies) |copy| {
        const copy_number: u32 = @intCast(copy);
        const slab_place: SlabPlace = copyPlace(placement, along_inner, place.lane, copy_number);
        const column: u32 = place.block_column + slab_place.side;
        const inner: u32 = first_inner + slab_place.inner;
        const in_right: u32 = @intFromBool(column < shape.columns) & @intFromBool(inner < shape.inner);
        copies[copy] = blockedRight(product, inner, column, in_right);
    }
    return copies;
}

/// A STEP's COPIES WRITTEN INTO THE SLABS, each at its place (`slabPlace`): row `inner` of a slab, number `side` of it.
inline fn writeStepCopies(
    comptime product: BlockedProduct,
    lane: u32,
    left_copies: [dense_lane_copies]f32,
    right_copies: [dense_lane_copies]f32,
) void {
    const left_along_inner: bool = leftLay(product) == .along_inner;
    const right_along_inner: bool = rightLiesAlongInner(product);
    inline for (0..dense_lane_copies) |copy| {
        const copy_number: u32 = @intCast(copy);
        const left_place: SlabPlace = slabPlace(left_along_inner, lane, copy_number);
        const right_place: SlabPlace = slabPlace(right_along_inner, lane, copy_number);
        dense_slab_left[left_place.inner * dense_slab_row + left_place.side] = left_copies[copy];
        dense_slab_right[right_place.inner * dense_slab_row + right_place.side] = right_copies[copy];
    }
}

/// THE BLOCKED PRODUCT, ONE LANE's PART (the section's head): its 8 x 8 sums started, carried through every step of the
/// inner index - on the device through the slabs in workgroup memory, on the CPU twin straight from the operands, in
/// the same order - and each one inside the output finished.
inline fn blockedProduct(comptime product: BlockedProduct, id: u32) void {
    const shape: BlockedShape = blockedShape(product);
    const place: BlockLane = blockLane(id, shape.columns);
    // Each row's sums as two vectors - its two runs of four columns: the sums held, read and added a vector at a time -
    // four multiply-adds an instruction - which keeps the kernel a quarter of the length of one written sum by sum.
    var sums: [dense_lane_sums * dense_lane_runs]LaneVector = undefined;
    var starts: [dense_lane_runs]LaneVector = undefined;
    inline for (0..dense_lane_runs) |run| {
        const first_column: u32 = laneRunColumn(place, @intCast(run));
        inline for (0..lane_vector_numbers) |component| {
            const column: u32 = first_column + _u32(component);
            const column_ok: u32 = @intFromBool(column < shape.columns);
            starts[run][component] = blockedStart(product, column, column_ok);
        }
    }
    inline for (0..dense_lane_sums) |sum_row| {
        inline for (0..dense_lane_runs) |run| {
            sums[sum_row * dense_lane_runs + run] = starts[run];
        }
    }
    if (k.is_gpu) {
        const steps: u32 = (shape.inner + dense_step - 1) / dense_step;
        // The first step's numbers, read before the loop: each turn writes the numbers the turn before it read.
        var left_copies: [dense_lane_copies]f32 = readLeftCopies(product, .singles, shape, place, 0);
        var right_copies: [dense_lane_copies]f32 = readRightCopies(product, .singles, shape, place, 0);
        var step: u32 = 0;
        while (step < steps) : (step += 1) {
            writeStepCopies(product, place.lane, left_copies, right_copies);
            k.workgroupBarrier();
            // The next step's numbers on their way while this step's are multiplied.
            const next_step: u32 = step + 1;
            if (next_step < steps) {
                left_copies = readLeftCopies(product, .singles, shape, place, next_step);
                right_copies = readRightCopies(product, .singles, shape, place, next_step);
            }
            // The step's inner indices one after another - a loop, not unrolled: each turn's 64 multiply-adds are
            // work enough beside its counting, and sixteen copies of them would make the kernel sixteen times longer
            // for every driver to compile.
            var in_step: u32 = 0;
            while (in_step < dense_step) : (in_step += 1) {
                const slab_row_at: u32 = in_step * dense_slab_row;
                // The lane's rows of A, run by run: four neighbouring numbers each.
                var left_values: [dense_lane_sums]f32 = undefined;
                inline for (0..dense_lane_runs) |run| {
                    const run_number: u32 = @intCast(run);
                    const run_at: u32 = slab_row_at + dense_run_gap * run_number + lane_vector_numbers * place.lane_row;
                    inline for (0..lane_vector_numbers) |in_run| {
                        const in_run_number: u32 = @intCast(in_run);
                        left_values[run * lane_vector_numbers + in_run] = dense_slab_left[run_at + in_run_number];
                    }
                }
                // The lane's columns of B, run by run.
                var right_vectors: [dense_lane_runs]LaneVector = undefined;
                inline for (0..dense_lane_runs) |run| {
                    const run_number: u32 = @intCast(run);
                    const run_offset: u32 = dense_run_gap * run_number + lane_vector_numbers * place.lane_column;
                    const run_at: u32 = slab_row_at + run_offset;
                    inline for (0..lane_vector_numbers) |component| {
                        const component_number: u32 = @intCast(component);
                        right_vectors[run][component] = dense_slab_right[run_at + component_number];
                    }
                }
                inline for (0..dense_lane_sums) |sum_row| {
                    const left_splat: LaneVector = @splat(left_values[sum_row]);
                    inline for (0..dense_lane_runs) |run| {
                        const products: LaneVector = left_splat * right_vectors[run];
                        sums[sum_row * dense_lane_runs + run] += products;
                    }
                }
            }
            k.workgroupBarrier();
        }
    } else {
        // THE CPU TWIN's PATH, from global memory and with no barrier: the inner indices one after another, at each the
        // lane's numbers of A read once a row and of B once a column, and every sum of the lane added to - a row's
        // number times a run of four columns at once - in the inner indices' order, as on a device. A row past the
        // output is skipped, and a run all past it; a column past it in a run reads 0 (its `ok`), and no sum past the
        // output is written (`blockedFinishFour`). A lane with no sum in the output reads nothing. T2b (Dec 9): read
        // twice for every sum, a row's and a column's number, four of the twin's training tests took 68 s alone in
        // Debug - the chunk code, the kinematic flow, the pose autoencoder, the resident's projected statistics - and
        // 23 s so.
        var rows: [dense_lane_sums]u32 = undefined;
        inline for (0..dense_lane_sums) |sum_row| {
            rows[sum_row] = laneSumRow(place, @intCast(sum_row));
        }
        var first_columns: [dense_lane_runs]u32 = undefined;
        inline for (0..dense_lane_runs) |run| {
            first_columns[run] = laneRunColumn(place, @intCast(run));
        }
        // A lane's first row and first column are its least.
        const has_output: bool = rows[0] < shape.rows and first_columns[0] < shape.columns;
        const inner_count: u32 = if (has_output) shape.inner else 0;
        var inner: u32 = 0;
        while (inner < inner_count) : (inner += 1) {
            var left_values: [dense_lane_sums]f32 = undefined;
            inline for (rows, 0..) |row, sum_row| {
                if (row < shape.rows) {
                    left_values[sum_row] = blockedLeft(product, row, inner, 1);
                }
            }
            inline for (first_columns, 0..) |first_column, run| {
                if (first_column < shape.columns) {
                    var right_vector: LaneVector = undefined;
                    inline for (0..lane_vector_numbers) |component| {
                        const column: u32 = first_column + _u32(component);
                        const column_ok: u32 = @intFromBool(column < shape.columns);
                        right_vector[component] = blockedRight(product, inner, column, column_ok);
                    }
                    inline for (rows, 0..) |row, sum_row| {
                        if (row < shape.rows) {
                            const left_splat: LaneVector = @splat(left_values[sum_row]);
                            sums[sum_row * dense_lane_runs + run] += left_splat * right_vector;
                        }
                    }
                }
            }
        }
    }
    // The finished sums, a run of four columns of a row at a time.
    inline for (0..dense_lane_sums) |sum_row| {
        const row: u32 = laneSumRow(place, @intCast(sum_row));
        inline for (0..dense_lane_runs) |run| {
            const first_column: u32 = laneRunColumn(place, @intCast(run));
            blockedFinishFour(product, shape, row, first_column, sums[sum_row * dense_lane_runs + run]);
        }
    }
}

/// `dense_fwd` in blocks: y[r, o] = act(b[o] + sum_i x[r, i] W[i, o]), the sum over i ascending, each input through the
/// layer's affine (`inputAffine`) - read at column 0's for a masked load, so a lane outside the inputs reads nothing
/// past them.
pub fn dense_fwd_tiled(id: u32) void {
    blockedProduct(.dense_forward, id);
}

/// `dense_bwd_x` in blocks: dx[r, i] = sum_o dz[r, o] W[i, o], the sum over o ascending - W read transposed - then back
/// through the input affine (`inputAffineScale`).
pub fn dense_bwd_x_tiled(id: u32) void {
    blockedProduct(.dense_inputs_gradient, id);
}

/// `dense_bwd_w` in blocks: gW[i, o] = sum_r x[r, i] dz[r, o] for the `in_dim` weight rows, and the bias's gradient
/// gb[o] = sum_r dz[r, o] as one more row whose x is 1 - each sum over r ascending, x read transposed, each x through
/// the input affine (`inputAffine`; column 0's for a masked load). Written, or added to what the gradients hold
/// (`accumulate`).
pub fn dense_bwd_w_tiled(id: u32) void {
    blockedProduct(.dense_weights_gradient, id);
}

// ---- The products on tensor cores ----
//
// The same three products, the same 64 x 64 block to a workgroup of 64 lanes, the same steps of 16 inner indices, the
// same copies read the same way (`readLeftCopies`, `readRightCopies`) - multiplied by the TENSOR CORES (`kompute`'s
// cooperative matrices) instead of the shader cores, with every operand ROUNDED TO BFLOAT16 (`zm.floatToBfloat16`) and
// every sum kept in f32.
//
// WHY. A dense layer's product is nearly all of a network's update: nine tenths of a flow update, most of the world
// model's and the policy's. A GPU's shader cores make about 31 TFLOPS of f32 multiply-adds on a desktop card; its
// tensor cores several times that on 16-bit operands, summed in f32. The price is the operands' precision: 8
// significant bits, a relative 2^-8 at most - the standard trade of mixed-precision training (Micikevicius et al.,
// "Mixed Precision Training", ICLR 2018: the parameters, their updates and every sum in f32; only the products'
// operands in 16 bits). BFLOAT16, not IEEE's half: its exponent is f32's, so a flow's gradients of a millionth keep
// their 8 bits where a half would keep none, and no loss scaling is needed.
//
// THE SLABS HOLD PAIRS. A step's slabs are A's 64 rows and B's 64 columns, each at the step's 16 inner indices, now as
// bfloat16 two to a word, a side's 16 numbers in 8 words and 4 more that nothing reads:
//
//     slab of A, side-major                          slab of B, side-major
//       row 0      [ inner 0,1 | ... | inner 14,15 | 4 unused ]    column 0    [ inner 0,1 | ... | 14,15 | 4 unused ]
//       ...                                                          ...
//       row 63     [ ... ]                                           column 63   [ ... ]
//
// Each lane writes whole words - two neighbouring inner indices of one side, which its copies hold together
// (`pairSlabPlace`) - so no two lanes write halves of one word. The 12-word side is 48 bytes: a multiple of the 16
// Vulkan asks a cooperative matrix's rows to start on, and 12 banks apart, so the eight sides a tensor core reads at
// once fall in eight different groups of four banks.
//
// A 16 x 16 tile of A is 16 rows of its slab, read row by row; a tile of B is 16 columns of its slab, read COLUMN BY
// COLUMN - B's slab holds a column's inner indices together, which is B's tile column-major (`MatrixLayout`).
//
// TWO SUBGROUPS SHARE A BLOCK. A device with tensor cores runs subgroups of 32 (`tensor_subgroups`, which the host
// checks before it dispatches these kernels): a workgroup of 64 lanes is two subgroups, and subgroup s takes the
// block's rows 32 s to 32 s + 31 against all its 64 columns - two tiles of rows by four of columns, eight 16 x 16 sums,
// each step's eight products of a tile of A and a tile of B added into them.
//
// THE SUMS COME BACK THROUGH WORKGROUP MEMORY. Which lane holds which of a cooperative matrix's numbers is the device's
// own business, so the finished sums are stored into workgroup memory - in place of the slabs, once the last step is
// read - and each lane reads its own 8 x 8 there, as the f32 product's lanes hold them (`laneSumRow`, `laneRunColumn`),
// and finishes them as that product does (`blockedFinishFour`): its activation, its affine's scale, its adding. A
// lane's sums are rows of two halves of the block (`dense_run_gap`), so the halves come one after the other: subgroup
// 0 stores its rows, every lane reads its first half's sums; then subgroup 1 its rows, every lane its second half's -
// half the workgroup memory a whole block would take, 8.7 KB in all.
//
// THE SUMS' ORDER. A column's start (its bias in a forward, else zero) is added to the products' sum at the end, not
// first. The tensor cores add their products in an order of their own; on the CPU twin each sum is the bfloat16
// operands' products added in the inner index's order - each product exact in f32 (8 bits by 8), so the twin is the
// operands' exact products summed in f32 - and a device's sums differ from it only by the order of f32 additions.
//
// The kernels are NATIVE: the web has no cooperative matrices, and spv2wgsl never sees them - they are compiled into a
// SPIR-V module of their own (`native_kernels`, `zn_mlp_kernels.zig`). The rules of a barrier are the blocked
// products', and every cooperative matrix operation is reached by its whole subgroup.
//
// HOW A NETWORK USES THEM. No network names them: every network runs the register-blocked kernels, and a program that
// has checked the tensor-core ones on its device (`robot_latent_kit.checkTensorProducts`, the trainer at its start)
// makes each stand in for its register-blocked twin on its pipe (`compute_host.Compute.standIn`) - from then on every
// product any network runs on that pipe is made by the tensor cores, with no change to the networks.

/// The subgroups of a workgroup the tensor-core products are written for: 64 lanes in subgroups of 32 - NVIDIA's, and
/// AMD's and Intel's where a device runs them at 32. Each takes half the block's rows.
const tensor_subgroups: u32 = 2;
/// A subgroup's rows of the block, and its tiles of 16 along them and along the block's columns.
const tensor_subgroup_rows: u32 = dense_block / tensor_subgroups;
const tensor_row_tiles: u32 = tensor_subgroup_rows / k.matrix_side;
const tensor_column_tiles: u32 = dense_block / k.matrix_side;
/// A side of a slab of pairs: a step's 16 inner indices as 8 words, and 4 more nothing reads (the section's head).
const tensor_slab_side_words: u32 = dense_step / 2 + 4;
/// Where the two slabs start in the products' workgroup memory: A's 64 rows, then B's 64 columns.
const tensor_left_slab_at: u32 = 0;
const tensor_right_slab_at: u32 = tensor_left_slab_at + dense_block * tensor_slab_side_words;
/// A row of a half block's sums in workgroup memory: its 64 sums and 4 more nothing reads - 272 bytes, 16-byte
/// aligned, and four banks on from the row before.
const tensor_sums_row_words: u32 = dense_block + 4;
/// The products' workgroup memory: the two slabs, and in their place once the steps are done, half a block's sums.
const tensor_slab_words: u32 = 2 * dense_block * tensor_slab_side_words;
const tensor_sums_words: u32 = tensor_subgroup_rows * tensor_sums_row_words;
const tensor_shared_words: u32 = @max(tensor_slab_words, tensor_sums_words);
const tensor_shared = k.shared(u32, tensor_shared_words, "tensor_shared");

/// Two numbers as bfloat16 in one word (`zm.floatToBfloat16`): `even`, at an even inner index, in the low half - the
/// first in memory on every device, all of them little-endian - and `odd` in the high half.
inline fn bfloat16Pair(even: f32, odd: f32) u32 {
    const low_half: u32 = zm.floatToBfloat16(even);
    const high_half: u32 = zm.floatToBfloat16(odd);
    return low_half | (high_half << 16);
}

/// A STEP's COPIES WRITTEN INTO THE SLABS OF PAIRS: each of a lane's pairs of copies - neighbouring inner indices of
/// one side (`pairSlabPlace`) - rounded to bfloat16 and written as one word.
inline fn writeStepPairs(
    comptime product: BlockedProduct,
    lane: u32,
    left_copies: [dense_lane_copies]f32,
    right_copies: [dense_lane_copies]f32,
) void {
    const left_along_inner: bool = leftLay(product) == .along_inner;
    const right_along_inner: bool = rightLiesAlongInner(product);
    const pairs: u32 = dense_lane_copies / 2;
    inline for (0..pairs) |pair| {
        const even_copy: u32 = 2 * _u32(pair);
        const left_place: SlabPlace = pairSlabPlace(left_along_inner, lane, even_copy);
        const right_place: SlabPlace = pairSlabPlace(right_along_inner, lane, even_copy);
        const left_word_at: u32 = tensor_left_slab_at + left_place.side * tensor_slab_side_words + left_place.inner / 2;
        const right_word_at: u32 =
            tensor_right_slab_at + right_place.side * tensor_slab_side_words + right_place.inner / 2;
        tensor_shared[left_word_at] = bfloat16Pair(left_copies[2 * pair], left_copies[2 * pair + 1]);
        tensor_shared[right_word_at] = bfloat16Pair(right_copies[2 * pair], right_copies[2 * pair + 1]);
    }
}

/// A SUBGROUP's STEP ON THE TENSOR CORES: its two tiles of A's rows and the four tiles of B's columns read from the
/// step's slabs, and their eight products added into its sums - subgroup `subgroup`'s rows of the block.
inline fn multiplyStepTiles(
    subgroup: u32,
    sums: *[tensor_row_tiles][tensor_column_tiles]k.SumsMatrix,
) void {
    var right_tiles: [tensor_column_tiles]k.RightMatrix = undefined;
    inline for (0..tensor_column_tiles) |column_tile| {
        const first_column: u32 = _u32(column_tile) * k.matrix_side;
        const right_at: u32 = tensor_right_slab_at + first_column * tensor_slab_side_words;
        const right_first: k.SharedWordPointer = &tensor_shared[right_at];
        k.matrixLoad(k.RightMatrix, &right_tiles[column_tile], right_first, tensor_slab_side_words, .column_major);
    }
    var left_tile: k.LeftMatrix = undefined;
    inline for (0..tensor_row_tiles) |row_tile| {
        const first_row: u32 = subgroup * tensor_subgroup_rows + _u32(row_tile) * k.matrix_side;
        const left_at: u32 = tensor_left_slab_at + first_row * tensor_slab_side_words;
        const left_first: k.SharedWordPointer = &tensor_shared[left_at];
        k.matrixLoad(k.LeftMatrix, &left_tile, left_first, tensor_slab_side_words, .row_major);
        inline for (0..tensor_column_tiles) |column_tile| {
            k.matrixMultiplyAdd(&sums[row_tile][column_tile], &left_tile, &right_tiles[column_tile]);
        }
    }
}

/// A SUBGROUP's SUMS STORED for the lanes to read: its eight tiles, row after row, `tensor_sums_row_words` apart, in
/// place of the slabs - the block's rows of the storing subgroup at the memory's first row.
inline fn storeSubgroupSums(sums: *[tensor_row_tiles][tensor_column_tiles]k.SumsMatrix) void {
    inline for (0..tensor_row_tiles) |row_tile| {
        inline for (0..tensor_column_tiles) |column_tile| {
            const first_row: u32 = _u32(row_tile) * k.matrix_side;
            const first_column: u32 = _u32(column_tile) * k.matrix_side;
            const sums_at: u32 = first_row * tensor_sums_row_words + first_column;
            const sums_first: k.SharedWordPointer = &tensor_shared[sums_at];
            k.matrixStore(sums_first, &sums[row_tile][column_tile], tensor_sums_row_words);
        }
    }
}

/// A LANE's SUMS OF ONE HALF OF THE BLOCK, read from workgroup memory where the half's subgroup stored them
/// (`storeSubgroupSums`): its sums' rows of run `half` (the first four rows or the last four, `laneSumRow`), each with
/// its two runs of four columns - into `lane_sums`, laid out as the f32 product's.
inline fn readHalfSums(
    place: BlockLane,
    comptime half: u32,
    lane_sums: *[dense_lane_sums * dense_lane_runs]LaneVector,
) void {
    inline for (0..lane_vector_numbers) |in_run| {
        const in_run_number: u32 = @intCast(in_run);
        const sum_row: u32 = half * lane_vector_numbers + in_run_number;
        const row_in_half: u32 = lane_vector_numbers * place.lane_row + in_run_number;
        inline for (0..dense_lane_runs) |run| {
            const run_number: u32 = @intCast(run);
            const column_in_block: u32 = dense_run_gap * run_number + lane_vector_numbers * place.lane_column;
            const run_at: u32 = row_in_half * tensor_sums_row_words + column_in_block;
            var four_sums: LaneVector = undefined;
            inline for (0..lane_vector_numbers) |component| {
                const component_number: u32 = @intCast(component);
                four_sums[component] = @bitCast(tensor_shared[run_at + component_number]);
            }
            lane_sums[sum_row * dense_lane_runs + run_number] = four_sums;
        }
    }
}

/// A LANE's TENSOR-CORE SUMS FINISHED, the product's last part on every path: each sum's start added (`blockedStart`:
/// its bias in a forward, else zero), then every sum inside the output finished, a run of four columns of a row at a
/// time, as the f32 product finishes its own (`blockedFinishFour`).
inline fn finishTensorSums(
    comptime product: BlockedProduct,
    shape: BlockedShape,
    place: BlockLane,
    lane_sums: *const [dense_lane_sums * dense_lane_runs]LaneVector,
) void {
    var starts: [dense_lane_runs]LaneVector = undefined;
    inline for (0..dense_lane_runs) |run| {
        const first_column: u32 = laneRunColumn(place, @intCast(run));
        inline for (0..lane_vector_numbers) |component| {
            const column: u32 = first_column + _u32(component);
            const column_ok: u32 = @intFromBool(column < shape.columns);
            starts[run][component] = blockedStart(product, column, column_ok);
        }
    }
    inline for (0..dense_lane_sums) |sum_row| {
        const row: u32 = laneSumRow(place, @intCast(sum_row));
        inline for (0..dense_lane_runs) |run| {
            const first_column: u32 = laneRunColumn(place, @intCast(run));
            const started_sums: LaneVector = lane_sums[sum_row * dense_lane_runs + run] + starts[run];
            blockedFinishFour(product, shape, row, first_column, started_sums);
        }
    }
}

/// THE TENSOR-CORE PRODUCT, ONE LANE's PART (the section's head): on the device, the steps through the slabs of pairs
/// and the subgroup's tiles, then the lane's sums read back half by half; on the CPU twin, each of the lane's sums from
/// the operands rounded to bfloat16, in the inner index's order. Then, on both, the sums finished
/// (`finishTensorSums`).
inline fn tensorProduct(comptime product: BlockedProduct, id: u32) void {
    const shape: BlockedShape = blockedShape(product);
    const place: BlockLane = blockLane(id, shape.columns);
    const zero_sums: LaneVector = @splat(0.0);
    var lane_sums: [dense_lane_sums * dense_lane_runs]LaneVector = @splat(zero_sums);
    if (k.is_gpu) {
        const steps: u32 = (shape.inner + dense_step - 1) / dense_step;
        const subgroup: u32 = k.subgroupId();
        var subgroup_sums: [tensor_row_tiles][tensor_column_tiles]k.SumsMatrix = undefined;
        inline for (0..tensor_row_tiles) |row_tile| {
            inline for (0..tensor_column_tiles) |column_tile| {
                k.matrixZero(&subgroup_sums[row_tile][column_tile]);
            }
        }
        // The first step's numbers, read before the loop: each turn writes the numbers the turn before it read.
        var left_copies: [dense_lane_copies]f32 = readLeftCopies(product, .pairs, shape, place, 0);
        var right_copies: [dense_lane_copies]f32 = readRightCopies(product, .pairs, shape, place, 0);
        var step: u32 = 0;
        while (step < steps) : (step += 1) {
            writeStepPairs(product, place.lane, left_copies, right_copies);
            k.workgroupBarrier();
            // The next step's numbers on their way while this step's are multiplied.
            const next_step: u32 = step + 1;
            if (next_step < steps) {
                left_copies = readLeftCopies(product, .pairs, shape, place, next_step);
                right_copies = readRightCopies(product, .pairs, shape, place, next_step);
            }
            multiplyStepTiles(subgroup, &subgroup_sums);
            k.workgroupBarrier();
        }
        // The sums back to the lanes, half the block's rows at a time: the half's subgroup stores them, and every lane
        // reads its own sums of that half. The condition is the same in every invocation of a subgroup - its own
        // index - so each subgroup reaches its stores whole; every lane reaches every barrier.
        inline for (0..tensor_subgroups) |half| {
            const half_number: u32 = @intCast(half);
            if (subgroup == half_number) {
                storeSubgroupSums(&subgroup_sums);
            }
            k.workgroupBarrier();
            readHalfSums(place, half_number, &lane_sums);
            k.workgroupBarrier();
        }
    } else {
        inline for (0..dense_lane_sums) |sum_row| {
            const row: u32 = laneSumRow(place, @intCast(sum_row));
            inline for (0..dense_lane_runs) |run| {
                const first_column: u32 = laneRunColumn(place, @intCast(run));
                inline for (0..lane_vector_numbers) |component| {
                    const column: u32 = first_column + _u32(component);
                    const in_output: bool = row < shape.rows and column < shape.columns;
                    if (in_output) {
                        var inner: u32 = 0;
                        while (inner < shape.inner) : (inner += 1) {
                            const left: f32 = zm.roundToBfloat16(blockedLeft(product, row, inner, 1));
                            const right: f32 = zm.roundToBfloat16(blockedRight(product, inner, column, 1));
                            lane_sums[sum_row * dense_lane_runs + run][component] += left * right;
                        }
                    }
                }
            }
        }
    }
    finishTensorSums(product, shape, place, &lane_sums);
}

/// THE TENSOR-CORE PRODUCT's DEVICE PATH, ONE WORKGROUP EMULATED ON THE CPU (kompute's cooperative matrices' head):
/// workgroup `workgroup` of a dispatch of `product`, its 64 lanes run phase by phase where a device runs them side by
/// side - at each step every lane's copies written into the slabs, then each subgroup's tiles multiplied; then each
/// half's sums stored and every lane's read back; then every lane's sums finished. The device path's own functions -
/// its copies' places, the slabs' words, the tiles' first words and strides, the halves' rows - with a barrier's worth
/// of order between the phases; only the cooperative matrices are the CPU's emulation of them. Its sums are added in
/// the twin's order, so the two agree to the bit: what a test compares (`gpu_learn_tests.zig`), so that no device is
/// needed to know the device path puts every number where its product reads it. The kernels' uniform is read as a
/// dispatch would read it (`g.P`, which the caller sets).
// lint:off dead-code: CPU tensor-core workgroup oracle for GPU parity tests
pub fn emulateTensorWorkgroup(comptime product: BlockedProduct, workgroup: u32) void {
    const lanes: u32 = dense_lane_grid * dense_lane_grid;
    const shape: BlockedShape = blockedShape(product);
    var places: [lanes]BlockLane = undefined;
    for (&places, 0..) |*place, lane| {
        const lane_number: u32 = @intCast(lane);
        place.* = blockLane(workgroup * lanes + lane_number, shape.columns);
    }
    var subgroup_sums: [tensor_subgroups][tensor_row_tiles][tensor_column_tiles]k.SumsMatrix = undefined;
    for (&subgroup_sums) |*sums| {
        for (sums) |*row_tile_sums| {
            for (row_tile_sums) |*tile_sums| {
                k.matrixZero(tile_sums);
            }
        }
    }
    const steps: u32 = (shape.inner + dense_step - 1) / dense_step;
    var step: u32 = 0;
    while (step < steps) : (step += 1) {
        for (places) |place| {
            const left_copies: [dense_lane_copies]f32 = readLeftCopies(product, .pairs, shape, place, step);
            const right_copies: [dense_lane_copies]f32 = readRightCopies(product, .pairs, shape, place, step);
            writeStepPairs(product, place.lane, left_copies, right_copies);
        }
        for (&subgroup_sums, 0..) |*sums, subgroup| {
            multiplyStepTiles(@intCast(subgroup), sums);
        }
    }
    const zero_sums: LaneVector = @splat(0.0);
    const zero_lane_sums: [dense_lane_sums * dense_lane_runs]LaneVector = @splat(zero_sums);
    var lane_sums: [lanes][dense_lane_sums * dense_lane_runs]LaneVector = @splat(zero_lane_sums);
    inline for (0..tensor_subgroups) |half| {
        storeSubgroupSums(&subgroup_sums[half]);
        for (places, 0..) |place, lane| {
            readHalfSums(place, half, &lane_sums[lane]);
        }
    }
    for (places, 0..) |place, lane| {
        finishTensorSums(product, shape, place, &lane_sums[lane]);
    }
}

/// `dense_fwd_tiled` on tensor cores (the section's head): y[r, o] = act(sum_i x[r, i] W[i, o] + b[o]), x and W rounded
/// to bfloat16, each input through the layer's affine first (`inputAffine`), the sum in f32.
pub fn dense_fwd_tensor(id: u32) void {
    tensorProduct(.dense_forward, id);
}

/// `dense_bwd_x_tiled` on tensor cores: dx[r, i] = sum_o dz[r, o] W[i, o], dz and W rounded to bfloat16, then back
/// through the input affine (`inputAffineScale`).
pub fn dense_bwd_x_tensor(id: u32) void {
    tensorProduct(.dense_inputs_gradient, id);
}

/// `dense_bwd_w_tiled` on tensor cores: gW[i, o] = sum_r x[r, i] dz[r, o] and the bias's gradient gb[o] = sum_r dz[r,
/// o], x (through the input affine) and dz rounded to bfloat16 - written, or added to what the gradients hold
/// (`accumulate`).
pub fn dense_bwd_w_tensor(id: u32) void {
    tensorProduct(.dense_weights_gradient, id);
}

/// The gradient of a mean squared error, one thread per value: for the loss mean over n values of (y - t)^2, each
/// value's gradient is 2 (y - t) / n - then times `loss_weight`, its term's weight in a weighted loss (1 for the error
/// alone). The predictions y from acts at `y_off`, the targets t from acts at `t_off`, `rows` x `out_dim` of each; the
/// gradients into dacts at `dy_off`.
///
/// With `row_mask` `.counting_column`, a row counts by its flag at acts `mask_off` + row and the error is the mean
/// over the rows that count: each gradient also times the row's flag (0 for a finished row: exactly no gradient) and
/// the mean factor at acts `mean_factor_off` - batch / rows still counting, 0 when none is (`zimrrl.LatentRollout`'s
/// masks, as `setFinished` makes them). With every flag 1 and the factor 1 the gradient is unchanged, bit for bit.
pub fn mse_bwd(id: u32) void {
    const value_count: u32 = params.rows * params.out_dim;
    if (id >= value_count) {
        return;
    }
    const prediction: f32 = b_acts[params.y_off + id];
    const target: f32 = b_acts[params.t_off + id];
    const difference: f32 = prediction - target;
    const unweighted_gradient: f32 = 2.0 * difference / _f32(value_count);
    const weighted_gradient: f32 = unweighted_gradient * params.loss_weight;
    if (params.row_mask == @backingInt(RowMask.counting_column)) {
        const row: u32 = id / params.out_dim;
        const counting: f32 = b_acts[params.mask_off + row];
        const mean_factor: f32 = b_acts[params.mean_factor_off];
        b_dacts[params.dy_off + id] = weighted_gradient * mean_factor * counting;
    } else {
        b_dacts[params.dy_off + id] = weighted_gradient;
    }
}

// -- ARITHMETIC SHARED BY KERNELS --
//
// One definition each, called by every kernel that needs it - so that the page's loss and the log's, or FPO's update
// and its statistics, cannot drift apart.

/// The mean squared difference of `count` activations at acts `first_at` and at acts `second_at`, summed in order; 0
/// for none.
fn meanSquaredDifference(first_at: u32, second_at: u32, count: u32) f32 {
    if (count == 0) {
        return 0;
    }
    var sum: f32 = 0;
    var index: u32 = 0;
    while (index < count) : (index += 1) {
        const difference: f32 = b_acts[first_at + index] - b_acts[second_at + index];
        sum += difference * difference;
    }
    return sum / _f32(count);
}

/// The mean of `count` activations at acts `at`, summed in order; 0 for none.
fn meanOf(at: u32, count: u32) f32 {
    if (count == 0) {
        return 0;
    }
    var sum: f32 = 0;
    var index: u32 = 0;
    while (index < count) : (index += 1) {
        sum += b_acts[at + index];
    }
    return sum / _f32(count);
}

/// Whether block `block` (from 0) of row `row`'s window counts, a block being `steps_per_block` of the window's steps:
/// whether the block's last step is inside the row's count of steps at acts `counted_at` + row - its window's
/// transitions in its first record's segment, a whole number (`LatentKit.world_counted_at`). Blocks of one step are the
/// world model's steps - step s, the state after transition s, counts while s < the count - and blocks of a skip's
/// span its jumps (`SkipModel`): a jump counts when its last step does.
fn isCountedBlock(counted_at: u32, row: u32, block: u32, steps_per_block: u32) bool {
    const counted_steps: f32 = b_acts[counted_at + row];
    const steps_through_block: u32 = (block + 1) * steps_per_block;
    return _f32(steps_through_block) <= counted_steps;
}

/// Whether step `step` (from 0) of row `row`'s window counts (`isCountedBlock`, a block a step).
fn isCountedStep(counted_at: u32, row: u32, step: u32) bool {
    return isCountedBlock(counted_at, row, step, 1);
}

/// The sample deviation of `count` activations at acts `at` about their `mean` - the squared deviations' sum over
/// count - 1, as `zimrrl.normalizeAdvantages` takes it; 0 for fewer than two.
fn sampleDeviationOf(at: u32, count: u32, mean: f32) f32 {
    if (count < 2) {
        return 0;
    }
    var squares: f32 = 0;
    var index: u32 = 0;
    while (index < count) : (index += 1) {
        const deviation: f32 = b_acts[at + index] - mean;
        squares += deviation * deviation;
    }
    return @sqrt(squares / _f32(count - 1));
}

/// Whether PPO's clip HOLDS an example: its clipped term, clamp(ratio, 1 - clip, 1 + clip) x advantage, is the smaller
/// of the two, so the example earns no gradient - the choice the minimum in `zimrrl.ppoClipSample` makes. An update
/// that would move the ratio past the clip in the improving direction is held; one moving the wrong way never is.
fn isClipHolding(ratio: f32, advantage: f32, clip: f32) bool {
    const unclipped: f32 = ratio * advantage;
    const clipped: f32 = clamp(ratio, 1 - clip, 1 + clip) * advantage;
    return !(unclipped <= clipped);
}

/// loss[0] = mean (y - t)^2, one thread: for the readback, not for training.
pub fn mse_value(id: u32) void {
    if (id != 0) {
        return;
    }
    b_loss[0] = meanSquaredDifference(params.y_off, params.t_off, params.rows * params.out_dim);
}

// -- THE GAUSSIAN PPO HEAD --
//
// For a diagonal Gaussian policy (mean from the policy MLP at acts[y_off], one log-std per action
// dimension at params[w_off]), PPO's clipped surrogate, averaged over the rows:
//     ratio = exp(logp_new - logp_old),  loss = -mean(min(ratio A, clip(ratio, 1-e, 1+e) A))
// Its gradient flows only where the unclipped term is the minimum: dloss/dlogp = -ratio A / rows,
// else 0; then dlogp/dmean_k = (a_k - mean_k) / std_k^2 and dlogp/dlog_std_k = z_k^2 - 1. The rows
// hold, at x_off, the actions [rows, out_dim]; at t_off, the old log-probs [rows] then the
// (normalised) advantages [rows].

/// d loss / d logp for row `r`, whose action is now `logp` likely.
inline fn ppoSlope(r: u32, logp: f32) f32 {
    const ratio: f32 = exp(logp - b_acts[params.t_off + r]);
    const advantage: f32 = b_acts[params.t_off + params.rows + r];
    const unclipped: f32 = ratio * advantage;
    const clipped: f32 = clamp(ratio, 1.0 - params.clip, 1.0 + params.clip) * advantage;
    if (unclipped > clipped) {
        return 0.0; // the clipped term is the minimum: no gradient through the ratio
    }
    return -unclipped / _f32(params.rows);
}

inline fn ppoLogpGrad(r: u32) f32 {
    const dims: u32 = params.out_dim;
    var logp: f32 = 0.0;
    var j: u32 = 0;
    while (j < dims) : (j += 1) {
        const log_std: f32 = b_params[params.w_off + j];
        const at: u32 = r * dims + j;
        const z: f32 = (b_acts[params.x_off + at] - b_acts[params.y_off + at]) / exp(log_std);
        logp += -0.5 * z * z - log_std - 0.9189385;
    }
    return ppoSlope(r, logp);
}

/// d loss / d mean[r, k]: one thread per (row, action dimension), into dacts[dy_off].
pub fn ppo_mean_grad(id: u32) void {
    if (id >= params.rows * params.out_dim) {
        return;
    }
    const r: u32 = id / params.out_dim;
    const dim: u32 = id % params.out_dim;
    const log_std: f32 = b_params[params.w_off + dim];
    const variance: f32 = exp(2.0 * log_std);
    const deviation: f32 = b_acts[params.x_off + id] - b_acts[params.y_off + id];
    b_dacts[params.dy_off + id] = ppoLogpGrad(r) * deviation / variance;
}

/// d loss / d log_std[k]: one thread per action dimension, summed over the rows, into grads.
pub fn ppo_logstd_grad(id: u32) void {
    if (id >= params.out_dim) {
        return;
    }
    const log_std: f32 = b_params[params.w_off + id];
    var acc: f32 = 0.0;
    var r: u32 = 0;
    while (r < params.rows) : (r += 1) {
        const row: u32 = r * params.out_dim + id;
        const z: f32 = (b_acts[params.x_off + row] - b_acts[params.y_off + row]) / exp(log_std);
        acc += ppoLogpGrad(r) * (z * z - 1.0);
    }
    b_grads[params.w_off + id] = acc;
}

// THE SAME WHERE ONE CHANCE HOLDS FOR SEVERAL DECISIONS. A row's choice is `count` decisions of out_dim / count
// numbers, one decision after another. Chance changed a number by the same amount in each of them, spread by the
// number's own log-std (at params[w_off], a value a number), or not at all where that is `no_chance` or less. So what
// chance did to a number is its mean over the decisions of action - mean, and that alone is likely or unlikely: a
// policy that chooses otherwise about anything else is as likely as before, and hears nothing about it.

/// A log-std so small, a spread under 1e-13, stands for a number that chance leaves alone.
const no_chance: f32 = -30.0;

/// What chance did to number `number` of row `r`'s choice, as the policy stands now.
inline fn heldDeviation(r: u32, number: u32) f32 {
    const numbers: u32 = params.out_dim / params.count;
    var sum: f32 = 0.0;
    var decision: u32 = 0;
    while (decision < params.count) : (decision += 1) {
        const at: u32 = r * params.out_dim + decision * numbers + number;
        sum += b_acts[params.x_off + at] - b_acts[params.y_off + at];
    }
    return sum / _f32(params.count);
}

/// d loss / d mean[r, k], as `ppo_mean_grad` writes it, where one chance holds for `count` decisions.
pub fn ppo_held_mean_grad(id: u32) void {
    if (id >= params.rows * params.out_dim) {
        return;
    }
    const r: u32 = id / params.out_dim;
    const numbers: u32 = params.out_dim / params.count;
    const number: u32 = (id % params.out_dim) % numbers;
    const log_std: f32 = b_params[params.w_off + number];
    if (log_std <= no_chance) {
        b_dacts[params.dy_off + id] = 0.0;
        return;
    }
    var logp: f32 = 0.0;
    var other: u32 = 0;
    while (other < numbers) : (other += 1) {
        const other_log_std: f32 = b_params[params.w_off + other];
        if (other_log_std > no_chance) {
            const z: f32 = heldDeviation(r, other) / exp(other_log_std);
            logp += -0.5 * z * z - other_log_std - 0.9189385;
        }
    }
    const share: f32 = heldDeviation(r, number) / (exp(2.0 * log_std) * _f32(params.count));
    b_dacts[params.dy_off + id] = ppoSlope(r, logp) * share;
}

/// One parameter's Adam step from its (possibly clipped) gradient: the two running moments, their bias corrections
/// (the host's reciprocals of 1 - beta^t, in `correction1` and `correction2`), and the step. The one copy of Adam's
/// arithmetic on the kit: `adam` and `adam_clipped` both call it.
inline fn adamStep(parameter_index: u32, gradient: f32) void {
    const first_moment: f32 = params.beta1 * b_m[parameter_index] + (1.0 - params.beta1) * gradient;
    const second_moment: f32 = params.beta2 * b_v[parameter_index] + (1.0 - params.beta2) * gradient * gradient;
    b_m[parameter_index] = first_moment;
    b_v[parameter_index] = second_moment;
    const corrected_first: f32 = first_moment * params.correction1;
    const corrected_second: f32 = second_moment * params.correction2;
    b_params[parameter_index] -= params.rate * corrected_first / (sqrt(corrected_second) + params.epsilon);
}

/// Adam over `count` elements from `w_off`, with the host's bias corrections.
pub fn adam(id: u32) void {
    if (id >= params.count) {
        return;
    }
    const parameter_index: u32 = params.w_off + id;
    const gradient: f32 = b_grads[parameter_index];
    adamStep(parameter_index, gradient);
}

/// SGD WITH MOMENTUM over `count` parameters from `w_off`, ONE THREAD PER PARAMETER, in zimrnum's form
/// (`zimrnum.sgdMomentum`): velocity = momentum x velocity + gradient, then w -= rate x velocity. The velocity lives
/// in `adam_m`, laid out like the parameters, and the momentum rides in `beta1`: no field of its own, so `Params` and
/// every kernel's uniform stay as they are. A momentum of 0 is plain SGD exactly - the velocity is the gradient.
pub fn sgd(id: u32) void {
    if (id >= params.count) {
        return;
    }
    const parameter_index: u32 = params.w_off + id;
    const gradient: f32 = b_grads[parameter_index];
    const momentum: f32 = params.beta1;
    const velocity: f32 = momentum * b_m[parameter_index] + gradient;
    b_m[parameter_index] = velocity;
    b_params[parameter_index] -= params.rate * velocity;
}

// -- ONE CLIP OF THE GLOBAL GRADIENT NORM, THEN ADAM --
//
// A learner that clips its gradient by its GLOBAL norm (BMPC: 20 over the whole world model) scales every gradient
// by the same factor, min(1, limit / norm), which keeps the update's direction and only shortens it - clipping
// tensor by tensor would turn it. On the kit it is three dispatches:
//
//     grad_square_partials   one thread per CHUNK of the gradients: its sum of squares    -> acts[y_off + chunk]
//     clip_factor            one thread: the norm from the partials, and the factor       -> acts[z_off], [z_off + 1]
//     adam_clipped           one thread per parameter: Adam on gradient x factor
//
// zimrnum's `clipGradNorm` sums every square in one compensated running total; the kit sums each chunk with
// compensation, then the chunks' totals with compensation - the same terms, in another grouping, so the norm agrees
// to rounding. When the norm is within the limit the factor is exactly 1, and the gradient is used unchanged.

/// The sum of squares of one chunk of the gradients, ONE THREAD PER CHUNK: `count` gradients from grads at `w_off`,
/// in chunks of `stride` - chunk `id` covers [id x stride, (id + 1) x stride), the last one what is left - each
/// chunk's compensated sum into acts at `y_off + id`.
pub fn grad_square_partials(id: u32) void {
    const chunk_length: u32 = params.stride;
    const chunk_start: u32 = id * chunk_length;
    if (chunk_start >= params.count) {
        return;
    }
    const chunk_end: u32 = @min(chunk_start + chunk_length, params.count);
    var squares: zm.CompensatedSum(f32) = .{};
    var index: u32 = chunk_start;
    while (index < chunk_end) : (index += 1) {
        const gradient: f32 = b_grads[params.w_off + index];
        squares.add(gradient * gradient);
    }
    b_acts[params.y_off + id] = squares.value();
}

// -- MUON --
//
// MUON (Jordan et al. 2024; `torch.optim.Muon`, which SuperMimic's official code and BlinkMimic use on every hidden
// matrix): a hidden matrix's update is its gradient's Nesterov momentum ORTHOGONALISED - every singular value of the
// update brought near 1, its singular vectors kept - so no direction the gradient happens to favour takes the whole
// step. The orthogonalisation is five rounds of a Newton-Schulz iteration on the momentum normalised to unit
// Frobenius length:
//
//     X  <-  a X + (b G + c G G) X        G = X X^T        (a, b, c) = (3.4445, -4.7750, 2.0315)
//
// a quintic whose coefficients pull every singular value in (0, 1] toward 1 fast, trading exactness for speed. The
// kernels below are its pieces; `kit_mlp.Muon` orders them.

/// MUON's MOMENTUM, one thread per weight of a matrix of `count` from params `w_off`: the gradient - times the clip
/// factor at acts `x_off` - folded into the momentum buffer, which Adam's first-moment buffer holds for the matrix,
/// and the Nesterov input into acts `y_off`, as `torch.optim.Muon` writes them:
///
///     buffer  <-  buffer + (1 - momentum)(g - buffer)        (buf.lerp_(grad, 1 - momentum))
///     input    =  g + momentum (buffer - g)                  (grad.lerp(buf, momentum))
pub fn muon_momentum(id: u32) void {
    if (id >= params.count) {
        return;
    }
    const weight_at: u32 = params.w_off + id;
    const clip: f32 = b_acts[params.x_off];
    const gradient: f32 = b_grads[weight_at] * clip;
    const kept: f32 = b_m[weight_at];
    const momentum: f32 = params.muon_momentum;
    const buffer: f32 = kept + (1.0 - momentum) * (gradient - kept);
    b_m[weight_at] = buffer;
    b_acts[params.y_off + id] = gradient + momentum * (buffer - gradient);
}

/// Muon's partial sums of squares, one thread per chunk of `stride` numbers of acts from `x_off` (`count` in all), each
/// summed with compensation into acts `y_off` + chunk - the Frobenius length's pieces (`muon_inverse_length`).
pub fn muon_square_partials(id: u32) void {
    const chunk_length: u32 = params.stride;
    const chunk_start: u32 = id * chunk_length;
    if (chunk_start >= params.count) {
        return;
    }
    const chunk_end: u32 = @min(chunk_start + chunk_length, params.count);
    var squares: zm.CompensatedSum(f32) = .{};
    var index: u32 = chunk_start;
    while (index < chunk_end) : (index += 1) {
        const value: f32 = b_acts[params.x_off + index];
        squares.add(value * value);
    }
    b_acts[params.y_off + id] = squares.value();
}

/// ONE THREAD: the inverse of the Frobenius length - the square root of the `rows` partial sums at acts `x_off`, summed
/// with compensation - held at least `epsilon` (torch's `norm().clamp(min=eps)`), into acts `z_off`.
pub fn muon_inverse_length(id: u32) void {
    if (id != 0) {
        return;
    }
    var squares: zm.CompensatedSum(f32) = .{};
    var chunk: u32 = 0;
    while (chunk < params.rows) : (chunk += 1) {
        squares.add(b_acts[params.x_off + chunk]);
    }
    const frobenius_length: f32 = sqrt(squares.value());
    b_acts[params.z_off] = 1.0 / @max(frobenius_length, params.epsilon);
}

/// `count` numbers of acts from `x_off` times the factor at acts `z_off`, into acts `y_off` - in place when they are
/// the same.
pub fn muon_scale(id: u32) void {
    if (id >= params.count) {
        return;
    }
    b_acts[params.y_off + id] = b_acts[params.x_off + id] * b_acts[params.z_off];
}

/// A PRODUCT IN BLOCKS, all in acts: out = alpha (A B) + beta D, A `rows` x `in_dim` at `x_off`, B `in_dim` x
/// `out_dim` at `v_off` - or, with `muon_b_transposed`, B's transpose read from an `out_dim` x `in_dim` matrix there -
/// D and out `rows` x `out_dim` at `u_off` and `y_off` (`blockedProduct`). The sum over the inner index ascending, as
/// the dense blocks' (and on the CPU twin straight from memory, in the same order); a dispatch of
/// `denseTiledInvocations(rows, out_dim)`. The Newton-Schulz round's three products: G = X X^T, U = b G + c G G,
/// X' = a X + U X.
pub fn muon_matmul_tiled(id: u32) void {
    blockedProduct(.muon, id);
}

/// MUON's STEP, one thread per weight of a matrix of `count` from params `w_off`: the decoupled weight decay, then
/// the orthogonalised update at acts `x_off` at the step's length - torch's `param.mul_(1 - lr wd)` then
/// `param.add_(update, alpha=-adjusted_lr)`:
///
///     w  <-  w (1 - decoupled_decay) - muon_step x
///
/// with decoupled_decay = rate x decay and muon_step = rate x 0.2 sqrt(the larger side).
pub fn muon_apply(id: u32) void {
    if (id >= params.count) {
        return;
    }
    const weight_at: u32 = params.w_off + id;
    const decayed: f32 = b_params[weight_at] * (1.0 - params.decoupled_decay);
    b_params[weight_at] = decayed - params.muon_step * b_acts[params.x_off + id];
}

/// The global norm and the clip factor, ONE THREAD: the square root of the `rows` partial sums at acts `x_off`
/// (`grad_square_partials`), summed with compensation, into acts `z_off`; the factor - `clip` / norm past the limit,
/// exactly 1 within it - into acts `z_off + 1`.
pub fn clip_factor(id: u32) void {
    if (id != 0) {
        return;
    }
    var squares: zm.CompensatedSum(f32) = .{};
    var chunk: u32 = 0;
    while (chunk < params.rows) : (chunk += 1) {
        squares.add(b_acts[params.x_off + chunk]);
    }
    const norm: f32 = sqrt(squares.value());
    const limit: f32 = params.clip;
    const factor: f32 = if (norm > limit) limit / norm else 1.0;
    b_acts[params.z_off] = norm;
    b_acts[params.z_off + 1] = factor;
}

/// A TEACHER'S SHARE, ONE THREAD: the length of its gradient - the square root of the `rows` partial sums at acts
/// `x_off` (`grad_square_partials`), summed with compensation - into acts `z_off`, and the factor that scales it to
/// length `loss_weight`, its share, into acts `z_off + 1`: share / length, or 0 for a gradient of no length (a teacher
/// that taught nothing adds nothing) - `kit_mlp.TeacherShares`.
pub fn share_factor(id: u32) void {
    if (id != 0) {
        return;
    }
    var squares: zm.CompensatedSum(f32) = .{};
    var chunk: u32 = 0;
    while (chunk < params.rows) : (chunk += 1) {
        squares.add(b_acts[params.x_off + chunk]);
    }
    const gradient_length: f32 = sqrt(squares.value());
    const factor: f32 = if (gradient_length > 0) params.loss_weight / gradient_length else 0.0;
    b_acts[params.z_off] = gradient_length;
    b_acts[params.z_off + 1] = factor;
}

/// A TEACHER'S GRADIENT, SCALED, INTO THE SUM - ONE THREAD PER PARAMETER: `count` gradients from grads `w_off` times
/// the factor at acts `x_off` (`share_factor`), into acts `y_off` - added to what is there (`col` 1), or written over
/// it for the first teacher (`col` 0).
pub fn add_scaled_gradients(id: u32) void {
    if (id >= params.count) {
        return;
    }
    const factor: f32 = b_acts[params.x_off];
    const scaled: f32 = factor * b_grads[params.w_off + id];
    const so_far: f32 = if (params.col == 0) 0.0 else b_acts[params.y_off + id];
    b_acts[params.y_off + id] = so_far + scaled;
}

/// THE SUMMED GRADIENTS BACK WHERE THE OPTIMISER READS THEM - ONE THREAD PER PARAMETER: `count` numbers from acts
/// `y_off` into grads `w_off`.
pub fn gradients_from_sum(id: u32) void {
    if (id >= params.count) {
        return;
    }
    b_grads[params.w_off + id] = b_acts[params.y_off + id];
}

/// Adam on clipped gradients, ONE THREAD PER PARAMETER: `count` parameters from `w_off`, each gradient times the clip
/// factor at acts `x_off` (`clip_factor`) - one multiplication, as zimrnum's clip scales each gradient in place before
/// its Adam reads it - then `adam`'s step.
pub fn adam_clipped(id: u32) void {
    if (id >= params.count) {
        return;
    }
    const parameter_index: u32 = params.w_off + id;
    const factor: f32 = b_acts[params.x_off];
    const scaled_gradient: f32 = b_grads[parameter_index] * factor;
    // Then each number on its own, when a bound is given: a gradient concentrated in a few weights - a spike the
    // global length barely notices - cannot throw those weights far.
    const element_bound: f32 = params.gradient_element_clip;
    const clipped_gradient: f32 = if (element_bound > 0)
        clamp(scaled_gradient, -element_bound, element_bound)
    else
        scaled_gradient;
    adamStep(parameter_index, clipped_gradient);
}

/// ADAMW WITH AMSGRAD, ONE THREAD PER PARAMETER - PyTorch's `torch.optim.AdamW(amsgrad=True)` step (Loshchilov and
/// Hutter, 2019; Reddi, Kale and Kumar, 2018), the Control Operators reference's optimiser - over `count` parameters
/// from `w_off`, the gradient unclipped:
///
///     w  <- w (1 - decoupled_decay)                         decoupled_decay = rate x decay, before the step
///     m  <- beta1 m + (1 - beta1) g                         in adam_m, laid out as params
///     v  <- beta2 v + (1 - beta2) g^2                       in adam_v
///     v* <- max(v*, v)                                      AMSGrad's largest v so far, in acts at `z_off` + id
///     w  <- w - rate (m / (1 - beta1^t)) / (sqrt(v* / (1 - beta2^t)) + epsilon)
///
/// The decay is DECOUPLED: it shrinks the weight itself, not through the gradient, so Adam's normalisation never
/// rescales it. AMSGrad divides by the largest second moment seen rather than the running one, so a weight's step can
/// only shrink as its gradients' size falls back from a spike. The corrections are the host's reciprocals of
/// 1 - beta^t (`correction1`, `correction2`), applied to v* as PyTorch applies them.
pub fn adamw_amsgrad(id: u32) void {
    if (id >= params.count) {
        return;
    }
    const parameter_index: u32 = params.w_off + id;
    const gradient: f32 = b_grads[parameter_index];
    const decayed: f32 = b_params[parameter_index] * (1.0 - params.decoupled_decay);
    const first_moment: f32 = params.beta1 * b_m[parameter_index] + (1.0 - params.beta1) * gradient;
    const second_moment: f32 = params.beta2 * b_v[parameter_index] + (1.0 - params.beta2) * gradient * gradient;
    const largest_second_moment: f32 = @max(b_acts[params.z_off + id], second_moment);
    b_m[parameter_index] = first_moment;
    b_v[parameter_index] = second_moment;
    b_acts[params.z_off + id] = largest_second_moment;
    const corrected_first: f32 = first_moment * params.correction1;
    const corrected_second: f32 = largest_second_moment * params.correction2;
    b_params[parameter_index] = decayed - params.rate * corrected_first / (sqrt(corrected_second) + params.epsilon);
}

// -- THE NORMED LAYER (TD-MPC2's NormedDense: zimrnum's `NormedDense`) --
//
// EfficientTDMPC's networks are built of one layer: linear, then a LAYER NORM over the row's outputs together, then
// a gain and a bias per output, then Mish - or, at the end of the encoder, SimNorm. A world model in SuperMimic's
// form is built of the same layer ending in SiLU. On the kit it is three steps, because each needs a different shape
// of thread:
//
//     dense_fwd (linear)   p = b + x W               one thread per output value, as every dense layer here
//     norm_fwd             n = (p - mean) * inv      one thread per ROW: a row's mean and spread need all of it
//                          s = n * gain + bias
//     mish_fwd             y = Mish(s)               one thread per value
//  or silu_fwd             y = SiLU(s)               one thread per value
//  or simnorm_fwd          y = softmax per group     one thread per GROUP of `simnorm_group` values
//
// The row statistics and the group softmax are zimrmath's own (`zm.layerNormRowStatistics`,
// `zm.softmaxGroupStatistics`) - the functions zimrnum's `layerNormRows` and `simNormRows` call, and through them
// the agent's graph and the policy player. Given the same pre-activations, the kit therefore writes the same bits
// they do (on a device that does not fuse a multiply into an add). `norm_fwd` also keeps what the backward needs:
// the normalised row n, and each row's inverse spread.

/// A run of the activation buffer read as a row (`zm.requireRowAccess`): the values from `start` on.
const ActsRow = struct {
    start: u32,

    pub fn at(row: ActsRow, index: usize) f32 {
        const offset: u32 = row.start + _u32(index);
        return b_acts[offset];
    }
};

/// A normed layer's norm, ONE THREAD PER ROW: `rows` rows of `out_dim` pre-activations p at `x_off`, normalised by
/// the row's own statistics (`zm.layerNormRowStatistics`, epsilon `norm_epsilon`), each then times its gain plus its
/// norm bias - from params at `w_off`, the gains [out_dim] then the norm biases [out_dim]. Writes the normalised row
/// n to `z_off`, s = n * gain + norm bias to `y_off`, and the row's inverse spread to `l_off` (one value a row): n
/// and the inverse spread are what `norm_bwd` takes back through the norm.
pub fn norm_fwd(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const width: u32 = params.out_dim;
    const row_offset: u32 = id * width;
    const pre_activations: ActsRow = .{ .start = params.x_off + row_offset };
    const statistics: zm.LayerNormStatistics(f32) = zm.layerNormRowStatistics(
        f32,
        ActsRow,
        pre_activations,
        width,
        params.norm_epsilon,
    );
    var column: u32 = 0;
    while (column < width) : (column += 1) {
        const pre_activation: f32 = b_acts[params.x_off + row_offset + column];
        const normalised: f32 = zm.layerNormValue(f32, pre_activation, statistics);
        const gain: f32 = b_params[params.w_off + column];
        const norm_bias: f32 = b_params[params.w_off + width + column];
        const scaled: f32 = normalised * gain;
        b_acts[params.z_off + row_offset + column] = normalised;
        b_acts[params.y_off + row_offset + column] = scaled + norm_bias;
    }
    b_acts[params.l_off + id] = statistics.inverse_spread;
}

/// Mish on `rows` x `out_dim` values, ONE THREAD PER VALUE: y = Mish(s) from `x_off` into `y_off` (`zm.mish`). Its
/// input is kept: Mish's slope cannot be recovered from its output, as tanh's and relu's are (`act_bwd`), so the
/// backward reads s.
pub fn mish_fwd(id: u32) void {
    const value_count: u32 = params.rows * params.out_dim;
    if (id >= value_count) {
        return;
    }
    const value: f32 = b_acts[params.x_off + id];
    b_acts[params.y_off + id] = zm.mish(value);
}

/// SiLU on `rows` x `out_dim` values, ONE THREAD PER VALUE: y = SiLU(s) = s sigmoid(s) from `x_off` into `y_off`
/// (`zm.silu`) - a world model in the normed form. Its input is kept, as Mish's is: the backward reads its slope from
/// s.
pub fn silu_fwd(id: u32) void {
    const value_count: u32 = params.rows * params.out_dim;
    if (id >= value_count) {
        return;
    }
    const value: f32 = b_acts[params.x_off + id];
    b_acts[params.y_off + id] = zm.silu(value);
}

/// THE EXACT GELU on `rows` x `out_dim` values, ONE THREAD PER VALUE: y = s Phi(s) (`zm.geluExact`, PyTorch's
/// `nn.GELU()`), from acts at `x_off` into acts at `y_off` - the Control Operators flow network's activation. Its input
/// is kept, as Mish's is: GELU is not monotonic below zero, so its slope cannot be read back from y, and the backward
/// reads it from s (`gelu_bwd`).
pub fn gelu_fwd(id: u32) void {
    const value_count: u32 = params.rows * params.out_dim;
    if (id >= value_count) {
        return;
    }
    const value: f32 = b_acts[params.x_off + id];
    b_acts[params.y_off + id] = zm.geluExact(value);
}

/// The exact GELU's backward, ONE THREAD PER VALUE: ds = dy (Phi(s) + s phi(s)) (`zm.geluExactSlope`), s from acts at
/// `x_off` (`gelu_fwd`'s input), dy from dacts at `dy_off`, ds into dacts at `dx_off` (which may be `dy_off`: each
/// value reads its own).
pub fn gelu_bwd(id: u32) void {
    const value_count: u32 = params.rows * params.out_dim;
    if (id >= value_count) {
        return;
    }
    const input: f32 = b_acts[params.x_off + id];
    const arriving: f32 = b_dacts[params.dy_off + id];
    b_dacts[params.dx_off + id] = arriving * zm.geluExactSlope(input);
}

/// THE EXACT GELU ALONG A DIRECTION, ONE THREAD PER VALUE: y' = s' (Phi(s) + s phi(s)) (`zm.geluExactSlope`) - how
/// GELU's output moves when its input s moves by s'. s from acts at `x_off` (the forward's pre-activation, `gelu_fwd`'s
/// input, kept), s' from acts at `z_off`, y' into acts at `y_off` (which may be `z_off`: each value reads its own). The
/// same slope the backward multiplies by: an elementwise function's Jacobian is diagonal, so forward and backward
/// differ only in what the slope multiplies.
pub fn gelu_tangent(id: u32) void {
    const value_count: u32 = params.rows * params.out_dim;
    if (id >= value_count) {
        return;
    }
    const input: f32 = b_acts[params.x_off + id];
    const arriving_tangent: f32 = b_acts[params.z_off + id];
    b_acts[params.y_off + id] = arriving_tangent * zm.geluExactSlope(input);
}

/// SimNorm on `rows` x `out_dim` values, ONE THREAD PER GROUP: each row's values in consecutive groups of
/// `simnorm_group`, each group softmaxed (`zm.softmaxGroupStatistics`, `zm.softmaxGroupValue`) - from `x_off` into
/// `y_off`. `out_dim` is a whole number of groups (the host's layer is built so).
pub fn simnorm_fwd(id: u32) void {
    const group_size: u32 = params.simnorm_group;
    const groups_per_row: u32 = params.out_dim / group_size;
    const group_count: u32 = params.rows * groups_per_row;
    if (id >= group_count) {
        return;
    }
    const row: u32 = id / groups_per_row;
    const group_in_row: u32 = id % groups_per_row;
    const row_offset: u32 = row * params.out_dim;
    const group_start: u32 = group_in_row * group_size;
    const row_values: ActsRow = .{ .start = params.x_off + row_offset };
    const statistics: zm.SoftmaxGroupStatistics(f32) = zm.softmaxGroupStatistics(
        f32,
        ActsRow,
        row_values,
        group_start,
        group_size,
    );
    var member: u32 = 0;
    while (member < group_size) : (member += 1) {
        const column: u32 = group_start + member;
        const value: f32 = b_acts[params.x_off + row_offset + column];
        b_acts[params.y_off + row_offset + column] = zm.softmaxGroupValue(f32, value, statistics);
    }
}

// The backward runs the forward's steps in reverse, each the same shape of thread as its forward:
//
//     mish_bwd             ds = dy * Mish'(s)                        per value, from the stored s
//  or silu_bwd             ds = dy * SiLU'(s)                        per value, from the stored s
//  or simnorm_bwd          ds = y * (dy - sum(dy * y))               per group, from the stored output y
//     norm_params_bwd      d gain = sum over rows of ds * n          per column: the gain's and the norm bias's
//                          d norm_bias = sum over rows of ds            gradients, into grads
//     norm_bwd             dp = inv * (dn - mean(dn) - n mean(dn n)) per row, dn = ds * gain
//     dense_bwd_x / _w     the linear part's, as every dense layer's
//
// `norm_params_bwd` reads ds, which `norm_bwd` may overwrite (when its output is its input's region), so it runs
// first. The row couplings and the group's weighted sum are zimrmath's (`zm.layerNormGradientCouplings`,
// `zm.softmaxGroupGradientDot`), the functions zimrnum's backward calls.

/// A run of the gradient buffer read as a row (`zm.requireRowAccess`): the values from `start` on.
const DactsRow = struct {
    start: u32,

    pub fn at(row: DactsRow, index: usize) f32 {
        const offset: u32 = row.start + _u32(index);
        return b_dacts[offset];
    }
};

/// The gradient arriving at a row's NORMALISED values, read as a row: the gradient at s = n * gain + norm_bias,
/// times its gain - what the multiplication's backward passes on. Computed where it is read, so no buffer holds it.
const GainScaledGradientRow = struct {
    gradient_start: u32,
    gain_start: u32,

    pub fn at(row: GainScaledGradientRow, index: usize) f32 {
        const column: u32 = @intCast(index);
        const arriving: f32 = b_dacts[row.gradient_start + column];
        const gain: f32 = b_params[row.gain_start + column];
        return arriving * gain;
    }
};

/// Mish's backward, ONE THREAD PER VALUE: ds = dy * Mish'(s) (`zm.mishSlope`), s from acts at `x_off` (`mish_fwd`'s
/// input), dy from dacts at `dy_off`, ds into dacts at `dx_off` (which may be `dy_off`: each value reads its own).
pub fn mish_bwd(id: u32) void {
    const value_count: u32 = params.rows * params.out_dim;
    if (id >= value_count) {
        return;
    }
    const input: f32 = b_acts[params.x_off + id];
    const arriving: f32 = b_dacts[params.dy_off + id];
    b_dacts[params.dx_off + id] = arriving * zm.mishSlope(input);
}

/// SiLU's backward, ONE THREAD PER VALUE: ds = dy * SiLU'(s) (`zm.siluSlope`), s from acts at `x_off` (`silu_fwd`'s
/// input), dy from dacts at `dy_off`, ds into dacts at `dx_off` (which may be `dy_off`: each value reads its own).
pub fn silu_bwd(id: u32) void {
    const value_count: u32 = params.rows * params.out_dim;
    if (id >= value_count) {
        return;
    }
    const input: f32 = b_acts[params.x_off + id];
    const arriving: f32 = b_dacts[params.dy_off + id];
    b_dacts[params.dx_off + id] = arriving * zm.siluSlope(input);
}

/// SimNorm's backward, ONE THREAD PER GROUP: each input's gradient its probability times how far its arriving
/// gradient is from the group's probability-weighted sum (`zm.softmaxGroupGradientDot`,
/// `zm.softmaxGroupInputGradient`). The probabilities are the forward's output, from acts at `y_off`; dy from dacts
/// at `dy_off`; the input gradients into dacts at `dx_off` (which may be `dy_off`: a group reads all of its values
/// before it writes any).
pub fn simnorm_bwd(id: u32) void {
    const group_size: u32 = params.simnorm_group;
    const groups_per_row: u32 = params.out_dim / group_size;
    const group_count: u32 = params.rows * groups_per_row;
    if (id >= group_count) {
        return;
    }
    const row: u32 = id / groups_per_row;
    const group_in_row: u32 = id % groups_per_row;
    const row_offset: u32 = row * params.out_dim;
    const group_start: u32 = group_in_row * group_size;
    const gradients: DactsRow = .{ .start = params.dy_off + row_offset };
    const probabilities: ActsRow = .{ .start = params.y_off + row_offset };
    const weighted_sum: f32 = zm.softmaxGroupGradientDot(
        f32,
        DactsRow,
        ActsRow,
        gradients,
        probabilities,
        group_start,
        group_size,
    );
    var member: u32 = 0;
    while (member < group_size) : (member += 1) {
        const column: u32 = group_start + member;
        const probability: f32 = b_acts[params.y_off + row_offset + column];
        const arriving: f32 = b_dacts[params.dy_off + row_offset + column];
        const input_gradient: f32 = zm.softmaxGroupInputGradient(f32, arriving, probability, weighted_sum);
        b_dacts[params.dx_off + row_offset + column] = input_gradient;
    }
}

/// A normed layer's gain and norm bias gradients, ONE THREAD PER PARAMETER: thread c < `out_dim` sums ds * n down
/// column c (the gain's gradient), thread `out_dim` + c sums ds down it (the norm bias's) - compensated, as zimrnum's
/// reductions are. ds from dacts at `dy_off`, n from acts at `z_off` (`norm_fwd`'s normalised rows), into grads at
/// `w_off` (the gains, then the norm biases - the layer's params order). With `accumulate` set they ADD to what is
/// there, as `dense_bwd_w` does: a layer used at several steps of an unrolled window sums its gradients.
pub fn norm_params_bwd(id: u32) void {
    const width: u32 = params.out_dim;
    if (id >= 2 * width) {
        return;
    }
    const is_gain: bool = id < width;
    const column: u32 = if (is_gain) id else id - width;
    var total: zm.CompensatedSum(f32) = .{};
    var row: u32 = 0;
    while (row < params.rows) : (row += 1) {
        const value_index: u32 = row * width + column;
        const arriving: f32 = b_dacts[params.dy_off + value_index];
        const normalised: f32 = b_acts[params.z_off + value_index];
        const contribution: f32 = if (is_gain) arriving * normalised else arriving;
        total.add(contribution);
    }
    const gradient: f32 = total.value();
    if (params.accumulate != 0) {
        b_grads[params.w_off + id] += gradient;
    } else {
        b_grads[params.w_off + id] = gradient;
    }
}

/// A normed layer's norm, backward, ONE THREAD PER ROW: the gradient at the pre-activations p from the gradient ds
/// at s (dacts at `dy_off`), through the gain (params at `w_off`) and the norm - the row's couplings
/// (`zm.layerNormGradientCouplings`) over dn = ds * gain and the forward's normalised row n (acts at `z_off`), each
/// input's gradient by `zm.layerNormInputGradient` with the row's inverse spread (acts at `l_off`). Into dacts at
/// `dx_off`; it may be `dy_off` - a row reads all its ds before it writes - but then `norm_params_bwd` must have run.
pub fn norm_bwd(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const width: u32 = params.out_dim;
    const row_offset: u32 = id * width;
    const scaled_gradients: GainScaledGradientRow = .{
        .gradient_start = params.dy_off + row_offset,
        .gain_start = params.w_off,
    };
    const normalised_row: ActsRow = .{ .start = params.z_off + row_offset };
    const couplings: zm.LayerNormGradientCouplings(f32) = zm.layerNormGradientCouplings(
        f32,
        GainScaledGradientRow,
        ActsRow,
        scaled_gradients,
        normalised_row,
        width,
    );
    const inverse_spread: f32 = b_acts[params.l_off + id];
    var column: u32 = 0;
    while (column < width) : (column += 1) {
        const scaled_gradient: f32 = scaled_gradients.at(column);
        const normalised: f32 = normalised_row.at(column);
        const input_gradient: f32 = zm.layerNormInputGradient(
            f32,
            scaled_gradient,
            normalised,
            couplings,
            inverse_spread,
        );
        b_dacts[params.dx_off + row_offset + column] = input_gradient;
    }
}

/// A normed layer's norm ALONG A DIRECTION, ONE THREAD PER ROW: how s = n * gain + norm bias moves when the row's
/// pre-activations p move by p' - acts at `x_off`, `out_dim` a row. The norm's Jacobian is symmetric,
///
///     dn_i / dp_j = inverse_spread * (delta_ij - 1/width - n_i n_j / width)
///
/// so the derivative along p' is the backward's own formula applied to p' (`zm.layerNormGradientCouplings` over p'
/// and the forward's normalised row n, acts at `z_off`; `zm.layerNormInputGradient` with the row's inverse spread,
/// acts at `l_off`), then times each value's gain (params at `w_off`): s' = gain * n'. The norm bias does not move.
/// Into acts at `y_off`, which may be `x_off` - a row reads all its p' before it writes.
pub fn norm_tangent(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const width: u32 = params.out_dim;
    const row_offset: u32 = id * width;
    const arriving_tangents: ActsRow = .{ .start = params.x_off + row_offset };
    const normalised_row: ActsRow = .{ .start = params.z_off + row_offset };
    const couplings: zm.LayerNormGradientCouplings(f32) = zm.layerNormGradientCouplings(
        f32,
        ActsRow,
        ActsRow,
        arriving_tangents,
        normalised_row,
        width,
    );
    const inverse_spread: f32 = b_acts[params.l_off + id];
    var column: u32 = 0;
    while (column < width) : (column += 1) {
        const arriving_tangent: f32 = arriving_tangents.at(column);
        const normalised: f32 = normalised_row.at(column);
        const normalised_tangent: f32 = zm.layerNormInputGradient(
            f32,
            arriving_tangent,
            normalised,
            couplings,
            inverse_spread,
        );
        const gain: f32 = b_params[params.w_off + column];
        b_acts[params.y_off + row_offset + column] = gain * normalised_tangent;
    }
}

// -- THE TWO-HOT LOSS (regression as classification: a head predicts a value as a distribution over bins) --
//
// A reward or value head outputs `out_dim` logits per row - one per bin, the bins spread evenly from `twohot_low` to
// `twohot_high` on the axis (`TwoHotAxis`, by default the symlog of the value). Its prediction is the softmax's mean
// position, taken back from the axis; it is trained toward a TWO-HOT target, the true value placed on the axis and
// shared between the two bins around it, by the soft-label cross-entropy:
//
//     loss(row)        = - sum over j of target_j * (logit_j - logsumexp(logits))
//     d loss / d logit = (sum of target * softmax_j - target_j) / divisor
//
// Every piece is zimrmath's, the functions zimrnum's `CategoricalScalar` and `softCrossEntropyRows` use: the place on
// the axis (`zm.symlog`), the place among the bins (`zm.gridPosition`), the two shares (`zm.gridShares`), the
// softmax's statistics and log-denominator (`zm.softmaxGroupStatistics`, `zm.softmaxLogDenominator`). The target is
// never written out: its two nonzero bins are found where they are needed. One thread per row in all three kernels -
// a row's softmax needs all of its logits.

/// A value on the two-hot bins' axis (`TwoHotAxis`).
fn twoHotAxisPosition(value: f32) f32 {
    if (params.twohot_axis == @backingInt(TwoHotAxis.identity)) {
        return value;
    }
    return zm.symlog(f32, value);
}

/// A position on the two-hot bins' axis, taken back to a value.
fn twoHotValueOf(axis_position: f32) f32 {
    if (params.twohot_axis == @backingInt(TwoHotAxis.identity)) {
        return axis_position;
    }
    return zm.symexp(f32, axis_position);
}

/// A row's weight (`RowMask`): 1 when every row counts, else the row's number at acts `mask_off` + row - a counting
/// flag or a weight, the kernels multiply by it alike. The two-hot kernels multiply a row's two shares by a counting
/// flag, as the host multiplies its two-hot target row by the window's flag - a finished row's target is all zeros,
/// and costs exactly nothing, in value and in gradient; the policy's distillation multiplies a row's weight by it, as
/// the host builds its weights from the same flags; the decoded value's slope multiplies by a weight.
fn rowWeight(row: u32) f32 {
    if (params.row_mask == @backingInt(RowMask.every_row)) {
        return 1.0;
    }
    return b_acts[params.mask_off + row];
}

/// Where a row's target lands among the bins (`zm.gridShares`): its two bins, and each one's share of the target. A
/// target that is not a number - a value target from a diverged model - must not become a bin index outside the
/// row, so it is placed at 0, and the kernels make that row's results NaN themselves: the learner's check for
/// non-finite losses still sees it. On the CPU the clamp inside `zm.gridPosition` would already keep a NaN on a
/// bound (`@min` and `@max` return their other operand); on a device the minimum and maximum of a NaN are undefined
/// (GLSL's FMin and FMax), and an index from one could fall anywhere - the explicit placement is for the device.
fn twoHotShares(target: f32) zm.GridShares(f32) {
    const placed_target: f32 = if (zm.isNan(target)) 0.0 else target;
    const axis_position: f32 = twoHotAxisPosition(placed_target);
    const bin_count: u32 = params.out_dim;
    const grid_position: f32 = zm.gridPosition(f32, axis_position, params.twohot_low, params.twohot_high, bin_count);
    return zm.gridShares(f32, grid_position, bin_count, 1.0);
}

/// The two-hot target's value at the row's two nonzero bins, as zimrnum's dense target holds them: the lower bin its
/// share, the upper its own - or, at the top bin, which is its own next, the one bin both shares.
fn twoHotTargetAt(shares: zm.GridShares(f32), bin: u32) f32 {
    const lower_bin: u32 = @intCast(shares.lower_index);
    const upper_bin: u32 = @intCast(shares.upper_index);
    var target_value: f32 = 0.0;
    if (bin == lower_bin) {
        target_value += shares.lower_share;
    }
    if (bin == upper_bin) {
        target_value += shares.upper_share;
    }
    return target_value;
}

/// The two-hot cross-entropy of each row, ONE THREAD PER ROW: `out_dim` logits from acts at `x_off`, the row's target
/// value from acts at `t_off` (one a row), the row's loss into acts at `y_off` (one a row). The loss is zimrnum's
/// `softCrossEntropyRows` of the row against its two-hot target, term for term: only the two nonzero bins contribute,
/// in bin order, exactly as the dense sum's other terms add nothing.
pub fn twohot_fwd(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const bin_count: u32 = params.out_dim;
    const logits_start: u32 = params.x_off + id * bin_count;
    const logits: ActsRow = .{ .start = logits_start };
    const statistics: zm.SoftmaxGroupStatistics(f32) = zm.softmaxGroupStatistics(f32, ActsRow, logits, 0, bin_count);
    const log_denominator: f32 = zm.softmaxLogDenominator(f32, statistics);
    var shares: zm.GridShares(f32) = twoHotShares(b_acts[params.t_off + id]);
    const counting: f32 = rowWeight(id);
    shares.lower_share *= counting;
    shares.upper_share *= counting;
    const lower_bin: u32 = @intCast(shares.lower_index);
    const upper_bin: u32 = @intCast(shares.upper_index);
    var row_loss: f32 = 0.0;
    const lower_log_probability: f32 = b_acts[logits_start + lower_bin] - log_denominator;
    row_loss -= twoHotTargetAt(shares, lower_bin) * lower_log_probability;
    if (upper_bin != lower_bin) {
        const upper_log_probability: f32 = b_acts[logits_start + upper_bin] - log_denominator;
        row_loss -= twoHotTargetAt(shares, upper_bin) * upper_log_probability;
    }
    // A target that is not a number gives a loss that is not one (`twoHotShares`).
    const target: f32 = b_acts[params.t_off + id];
    b_acts[params.y_off + id] = if (zm.isNan(target)) target else row_loss;
}

/// The two-hot cross-entropy's gradient at the logits, ONE THREAD PER ROW: (target mass x softmax_j - target_j) /
/// `twohot_divisor` x `loss_weight` for each of the row's `out_dim` logits (acts at `x_off`), the targets from acts
/// at `t_off`, into dacts at `dy_off`. The target mass is the two shares' sum, as zimrnum's sum of the dense target
/// row comes out. The divisor makes the mean over rows (zimrnum's `softCrossEntropyRowsGrad` divides by the row
/// count); the weight is the term's share of a weighted loss (1 for the term alone, as `mse_bwd` takes it).
pub fn twohot_bwd(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const bin_count: u32 = params.out_dim;
    const logits_start: u32 = params.x_off + id * bin_count;
    const logits: ActsRow = .{ .start = logits_start };
    const statistics: zm.SoftmaxGroupStatistics(f32) = zm.softmaxGroupStatistics(f32, ActsRow, logits, 0, bin_count);
    var shares: zm.GridShares(f32) = twoHotShares(b_acts[params.t_off + id]);
    const counting: f32 = rowWeight(id);
    shares.lower_share *= counting;
    shares.upper_share *= counting;
    const lower_bin: u32 = @intCast(shares.lower_index);
    const upper_bin: u32 = @intCast(shares.upper_index);
    var target_mass: f32 = twoHotTargetAt(shares, lower_bin);
    if (upper_bin != lower_bin) {
        target_mass += twoHotTargetAt(shares, upper_bin);
    }
    // A target that is not a number gives gradients that are not either (`twoHotShares`).
    const target: f32 = b_acts[params.t_off + id];
    const is_target_nan: bool = zm.isNan(target);
    var bin: u32 = 0;
    while (bin < bin_count) : (bin += 1) {
        const probability: f32 = zm.softmaxGroupValue(f32, b_acts[logits_start + bin], statistics);
        const target_value: f32 = twoHotTargetAt(shares, bin);
        const unscaled: f32 = target_mass * probability - target_value;
        const mean_gradient: f32 = unscaled / params.twohot_divisor;
        const gradient: f32 = mean_gradient * params.loss_weight;
        b_dacts[params.dy_off + id * bin_count + bin] = if (is_target_nan) target else gradient;
    }
}

/// A two-hot head's prediction, ONE THREAD PER ROW: the softmax's probability-weighted mean bin position
/// (`zm.binPosition`), taken back from the axis - zimrnum's `CategoricalScalar.decode`, term for term. Logits from acts
/// at `x_off`, the value into acts at `y_off` (one a row).
pub fn twohot_decode(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const bin_count: u32 = params.out_dim;
    const logits_start: u32 = params.x_off + id * bin_count;
    const logits: ActsRow = .{ .start = logits_start };
    const statistics: zm.SoftmaxGroupStatistics(f32) = zm.softmaxGroupStatistics(f32, ActsRow, logits, 0, bin_count);
    var mean_axis_position: f32 = 0.0;
    var bin: u32 = 0;
    while (bin < bin_count) : (bin += 1) {
        const probability: f32 = zm.softmaxGroupValue(f32, b_acts[logits_start + bin], statistics);
        const position: f32 = zm.binPosition(f32, params.twohot_low, params.twohot_high, bin_count, bin);
        mean_axis_position += probability * position;
    }
    b_acts[params.y_off + id] = twoHotValueOf(mean_axis_position);
}

/// The SLOPE of a two-hot head's decoded value in its logits, ONE THREAD PER ROW - `twohot_decode` run backward, for
/// a loss that uses the decoded value itself (SuperTrack's value tail). With p the softmax of the row's logits, x_j the
/// bins' positions and m = sum p_j x_j the decoded axis position, the value is v = symexp(m) (or m itself on the
/// identity axis), and
///
///     d m / d logit_j = p_j (x_j - m)          (the softmax's own derivative, summed against the positions)
///     d v / d logit_j = v'(m) x p_j (x_j - m)  v'(m) = `zm.symexpSlope`(m) = e^|m|, or 1 on the identity axis
///
/// A logit pulls the decoded value toward its own bin's position, in proportion to its probability. Worked, with two
/// bins at positions 0 and 1 holding probabilities 0.25 and 0.75: m = 0.75, and the slopes of m in the two logits are
/// 0.25 x (0 - 0.75) = -0.1875 and 0.75 x (1 - 0.75) = 0.1875 - equal and opposite, since raising every logit by the
/// same amount leaves the softmax, and so the value, where it was. On the symlog axis the value is symexp(0.75), and
/// both slopes are multiplied by e^0.75, about 2.117. The slope times
/// `loss_weight` - the value's weight in the loss - and the row's own weight (`rowWeight`) is written fresh into dacts
/// at `dy_off` [rows][bins]; the logits are read from acts at `x_off`, `out_dim` per row, the bins and axis from the
/// `twohot_` fields.
pub fn twohot_value_bwd(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const bin_count: u32 = params.out_dim;
    const logits_start: u32 = params.x_off + id * bin_count;
    const logits: ActsRow = .{ .start = logits_start };
    const statistics: zm.SoftmaxGroupStatistics(f32) = zm.softmaxGroupStatistics(f32, ActsRow, logits, 0, bin_count);
    // The decoded axis position m, as `twohot_decode` computes it.
    var mean_axis_position: f32 = 0.0;
    var bin: u32 = 0;
    while (bin < bin_count) : (bin += 1) {
        const probability: f32 = zm.softmaxGroupValue(f32, b_acts[logits_start + bin], statistics);
        const position: f32 = zm.binPosition(f32, params.twohot_low, params.twohot_high, bin_count, bin);
        mean_axis_position += probability * position;
    }
    const on_identity_axis: bool = params.twohot_axis == @backingInt(TwoHotAxis.identity);
    const value_slope: f32 = if (on_identity_axis) 1.0 else zm.symexpSlope(f32, mean_axis_position);
    const weighted_slope: f32 = params.loss_weight * rowWeight(id) * value_slope;
    bin = 0;
    while (bin < bin_count) : (bin += 1) {
        const probability: f32 = zm.softmaxGroupValue(f32, b_acts[logits_start + bin], statistics);
        const position: f32 = zm.binPosition(f32, params.twohot_low, params.twohot_high, bin_count, bin);
        const position_offset: f32 = position - mean_axis_position;
        b_dacts[params.dy_off + id * bin_count + bin] = weighted_slope * probability * position_offset;
    }
}

/// Each head's weight per row in a PESSIMISTIC ensemble cost, ONE THREAD PER ROW: the cost an ensemble of H heads
/// reports is their mean plus `plan_pessimism` (beta) of their spread -
///
///     P = m + beta s,      m = (1/H) sum_h C_h,      s = sqrt( (1/H) sum_h (C_h - m)^2 )
///
/// so that where the heads dispute a state's cost, the state is taken to cost more: a policy pushed by P avoids what
/// the critic is unsure of. The weight of head h is P's slope in C_h -
///
///     d P / d C_h = 1/H + beta (C_h - m) / (H s)  =  (1/H) (1 + beta (C_h - m) / s)
///
/// - each head pulls with the mean's equal share, and a head above the mean pulls harder, one below it less. With the
/// heads in agreement (s near 0) every weight is 1/H.
///
/// Worked: two heads with costs 3 and 5 at a row, beta 0.7. Then m = 4 and s = 1, so P = 4.7, and the weights are
/// (1/2)(1 - 0.7) = 0.15 for the head at 3 and (1/2)(1 + 0.7) = 0.85 for the head at 5: moving the more pessimistic
/// head's cost by 1 moves P by 0.85. The weights still add up to 1 - the slope of P along "both heads up by 1" is 1,
/// as for any mean - pessimism only redistributes the pull toward the head that says the state is worse.
///   reads  acts `v_off` each head's decoded cost [head][row], `target_value_heads` heads
///   writes acts `y_off` each head's weight [head][row]
pub fn ensemble_tail_weights(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const row_count: u32 = params.rows;
    const head_count: u32 = params.target_value_heads;
    const head_count_value: f32 = _f32(head_count);
    var cost_sum: f32 = 0;
    var head: u32 = 0;
    while (head < head_count) : (head += 1) {
        cost_sum += b_acts[params.v_off + head * row_count + id];
    }
    const mean_cost: f32 = cost_sum / head_count_value;
    var squared_deviation_sum: f32 = 0;
    head = 0;
    while (head < head_count) : (head += 1) {
        const deviation: f32 = b_acts[params.v_off + head * row_count + id] - mean_cost;
        squared_deviation_sum += deviation * deviation;
    }
    const cost_spread: f32 = sqrt(squared_deviation_sum / head_count_value);
    const heads_agree: bool = cost_spread < 1.0e-6;
    head = 0;
    while (head < head_count) : (head += 1) {
        const deviation: f32 = b_acts[params.v_off + head * row_count + id] - mean_cost;
        const pessimism_share: f32 = if (heads_agree) 0.0 else params.plan_pessimism * deviation / cost_spread;
        b_acts[params.y_off + head * row_count + id] = (1.0 + pessimism_share) / head_count_value;
    }
}

// -- THE POLICY'S DISTILLATION (BMPC: the planner distilled into the policy) --
//
// BMPC's policy is a Gaussian over actions whose CENTRE is squashed into the action range by tanh and whose SPREAD is
// held between two bounds (`zimrrl.TanhMeanGaussian`). The policy network outputs two numbers per action dimension -
// raw centres m, then raw spreads x - and the head bends them into place:
//
//     mean    = tanh(m)
//     log_std = tanh(x) x half_width + (low + half_width)          half_width = (high - low) / 2
//
// It is trained to say in one pass what the planner worked out slowly: at every stored step, toward the Gaussian the
// planner settled on there (its mean, and the log of its spread), by the divergence KL(policy || planner) -
// mode-seeking, so the policy settles where the planner was confident - averaged over the action's dimensions and
// divided by a running scale, less a faint entropy bonus (`zimrrl.PolicyDistillationLoss`):
//
//     loss = sum over rows r of  w_r x [ KL_r / dims / scale  -  c x dims x entropy_r ]
//
//     KL_r      = sum over d of  log s_q - log s_p  +  (s_p^2 + (m_p - m_q)^2) / (2 s_q^2)  -  1/2
//     entropy_r = sum over d of  log s_p + (log(2 pi) + 1) / 2
//
// with w_r the row's weight - rho^t / (H x rows per step) for a row of step t, 0 for a finished one. Its gradient,
// per dimension, in closed form:
//
//     d loss / d mean     = w_r / scale x (m_p - m_q) / s_q^2 / dims
//     d loss / d log_std  = w_r x [ (s_p^2 / s_q^2 - 1) / dims / scale  -  c x dims ]
//
// then through the head's two tanh to the raw outputs: x (1 - mean^2) for the centre, x half_width x (1 - tanh(x)^2)
// for the spread. One thread per row writes the row's gradients, its divergence KL_r / dims (which the running
// scale reads) and its entropy.

/// The policy head's two outputs at one action dimension (`zimrrl.TanhMeanGaussian`): its mean - the raw centre
/// squashed into the action range - and its log spread, the raw spread held between `distill_log_std_low` and
/// `_high`; with the squashed spread itself, which the spread's gradient needs.
const PolicyHeadOutputs = struct {
    mean: f32,
    log_std: f32,
    squashed_spread: f32,
};

/// The policy head (this section's head) at one action dimension: `PolicyHeadOutputs` from the network's raw centre
/// and raw spread, in the order the host's head computes them.
inline fn policyHead(raw_centre: f32, raw_spread: f32) PolicyHeadOutputs {
    const half_width: f32 = 0.5 * (params.distill_log_std_high - params.distill_log_std_low);
    const midpoint: f32 = params.distill_log_std_low + half_width;
    const squashed_spread: f32 = tanh(raw_spread);
    const outputs: PolicyHeadOutputs = .{
        .mean = tanh(raw_centre),
        .log_std = squashed_spread * half_width + midpoint,
        .squashed_spread = squashed_spread,
    };
    return outputs;
}

/// What a distillation row computes (`distillRow`): its divergence and entropy alone, or its gradients as well.
const DistillOutputs = enum { divergence_only, divergence_and_gradients };

/// One row of the distillation (this section's head), for both kernels: the head's mean and log spread, the
/// divergence's and entropy's terms, and - when `outputs` asks - the gradients at the raw outputs.
inline fn distillRow(id: u32, comptime outputs: DistillOutputs) void {
    const dimension_count: u32 = params.out_dim;
    const dimensions: f32 = _f32(dimension_count);
    const raw_row: u32 = params.x_off + id * 2 * dimension_count;
    const target_row: u32 = id * dimension_count;
    const half_width: f32 = 0.5 * (params.distill_log_std_high - params.distill_log_std_low);
    // ln(2 pi) / 2: the entropy's constant part, per dimension, with the + 1/2 beside it.
    const half_log_tau: f32 = 0.918938533204672741780329736406;
    var divergence_sum: f32 = 0;
    var log_std_sum: f32 = 0;
    var dimension: u32 = 0;
    while (dimension < dimension_count) : (dimension += 1) {
        // The head: the centre squashed into the action range, the log spread held inside its bounds.
        const raw_centre: f32 = b_acts[raw_row + dimension];
        const raw_spread: f32 = b_acts[raw_row + dimension_count + dimension];
        const head: PolicyHeadOutputs = policyHead(raw_centre, raw_spread);
        const mean: f32 = head.mean;
        const squashed_spread: f32 = head.squashed_spread;
        const log_std: f32 = head.log_std;
        // The planner's Gaussian at this row.
        const target_mean: f32 = b_acts[params.t_off + target_row + dimension];
        const target_log_std: f32 = b_acts[params.u_off + target_row + dimension];
        // The divergence's terms.
        const mean_gap: f32 = mean - target_mean;
        const policy_variance: f32 = @exp(2.0 * log_std);
        const inverse_target_variance: f32 = @exp(-2.0 * target_log_std);
        const spread_and_gap: f32 = policy_variance + mean_gap * mean_gap;
        divergence_sum += (target_log_std - log_std) + spread_and_gap * 0.5 * inverse_target_variance;
        log_std_sum += log_std;
        if (comptime outputs == .divergence_and_gradients) {
            // The gradients at the head's outputs, then through its two tanh.
            // The row's weight, 0 for a finished row (`rowWeight`).
            const row_weight: f32 = b_acts[params.v_off + id] * rowWeight(id);
            const inverse_scale: f32 = b_acts[params.e_off];
            const entropy_push: f32 = params.distill_entropy_coefficient * dimensions;
            const divergence_by_mean: f32 = mean_gap * inverse_target_variance / dimensions;
            const divergence_by_log_std: f32 = (policy_variance * inverse_target_variance - 1.0) / dimensions;
            const gradient_at_mean: f32 = row_weight * inverse_scale * divergence_by_mean;
            const gradient_at_log_std: f32 = row_weight * (inverse_scale * divergence_by_log_std - entropy_push);
            const centre_slope: f32 = 1.0 - mean * mean;
            const spread_slope: f32 = half_width * (1.0 - squashed_spread * squashed_spread);
            const gradient_row: u32 = params.dy_off + id * 2 * dimension_count;
            b_dacts[gradient_row + dimension] = gradient_at_mean * centre_slope;
            b_dacts[gradient_row + dimension_count + dimension] = gradient_at_log_std * spread_slope;
        }
    }
    const divergence: f32 = divergence_sum - 0.5 * dimensions;
    b_acts[params.y_off + id] = divergence / dimensions;
    b_acts[params.z_off + id] = log_std_sum + dimensions * (half_log_tau + 0.5);
}

/// The policy's divergence from the planner at each row, ONE THREAD PER ROW: `policy_distill_bwd`'s first half, for the
/// running scale - which must move with this batch's divergences before the gradients divide by it (torch BMPC's
/// order), and divergences do not depend on the scale. Reads and writes as `policy_distill_bwd` does, except dacts.
pub fn policy_divergence(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    distillRow(id, .divergence_only);
}

/// The policy's distillation loss, backward, ONE THREAD PER ROW (this section's head): for `rows` rows of `out_dim`
/// action dimensions -
///   reads  acts  `x_off`  the policy network's raw outputs [rows, 2 x dims]: raw centres, then raw spreads
///               `t_off`  the planner's means [rows, dims];  `u_off`  the logs of its spreads [rows, dims]
///               `v_off`  each row's weight [rows];  `e_off`  the scale's reciprocal (one value)
///   writes dacts `dy_off` the gradient at the raw outputs [rows, 2 x dims]
///          acts  `y_off`  each row's divergence, KL / dims [rows];  `z_off`  each row's entropy [rows]
/// The spread's bounds and the entropy's coefficient are `distill_log_std_low`, `_high`, `distill_entropy_coefficient`.
pub fn policy_distill_bwd(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    distillRow(id, .divergence_and_gradients);
}

/// BMPC's running scale, moved by one batch, ONE THREAD (`zimrnum.RunningScale.update`): the `count` values at acts
/// `x_off` - the first step's divergences, from `policy_divergence` - copied into acts `z_off` and sorted there, their
/// 5th and 95th percentiles (`zm.quantileOfSorted`, the host's own interpolation), and the scale at acts `v_off` -
/// which persists from update to update, 1 to start - moved a fraction `tau` toward their spread
/// (`zm.runningScaleStep`). Its reciprocal, what `policy_distill_bwd` multiplies by, goes to acts `e_off`.
///
/// The sort is an insertion sort in one thread: a batch is a few hundred values, and any correct sort puts finite
/// values in the same order, so the percentiles are the host's exactly.
pub fn running_scale_update(id: u32) void {
    if (id != 0) {
        return;
    }
    const count: u32 = params.count;
    var copy_index: u32 = 0;
    while (copy_index < count) : (copy_index += 1) {
        b_acts[params.z_off + copy_index] = b_acts[params.x_off + copy_index];
    }
    // Insertion sort: each value in turn slides left past every larger one.
    var sorted_end: u32 = 1;
    while (sorted_end < count) : (sorted_end += 1) {
        const inserted: f32 = b_acts[params.z_off + sorted_end];
        var position: u32 = sorted_end;
        while (position > 0 and b_acts[params.z_off + position - 1] > inserted) : (position -= 1) {
            b_acts[params.z_off + position] = b_acts[params.z_off + position - 1];
        }
        b_acts[params.z_off + position] = inserted;
    }
    const sorted: ActsRow = .{ .start = params.z_off };
    const fifth_percentile: f32 = zm.quantileOfSorted(f32, ActsRow, sorted, count, 0.05);
    const ninety_fifth_percentile: f32 = zm.quantileOfSorted(f32, ActsRow, sorted, count, 0.95);
    const spread: f32 = ninety_fifth_percentile - fifth_percentile;
    const scale: f32 = zm.runningScaleStep(f32, b_acts[params.v_off], params.tau, spread);
    b_acts[params.v_off] = scale;
    b_acts[params.e_off] = 1.0 / scale;
}

// -- THE VALUE TARGETS (`zimrrl.LatentValueTargets`: what a stored step is worth, by one step of the model) --
//
// A value head is trained toward what its state is worth under the agent's CURRENT behaviour, estimated by the model
// itself - one step of it (BMPC's lookahead), through every dynamics head (EfficientTDMPC's eq. 14):
//
//     a       = the policy's draw at the stored step's true latent z      (`policy_draw`)
//     target  = R(z, a)  +  gamma x (1 / heads) x sum over dynamics heads i of  V_target(f_i(z, a))
//
// with V_target the TARGET value heads' decoded prediction, averaged over them. On the kit the true latents are the
// rollout's encoder pass; the drawn action is written beside its latent in a wide row, which the reward head and every
// dynamics head read; each head's next latent goes through every target value head; and `value_target_combine` adds
// it up per stored step in the host's order of arithmetic.

/// The policy's draw at each row, ONE THREAD PER ROW (`zm.tanhMeanGaussianDraw`, the host's own): from the policy
/// network's raw outputs at acts `x_off` [rows, 2 x dims] through the head (`policyHead`, its bounds
/// `distill_log_std_low` and `_high`) and the standard normal noise at acts `u_off` [rows, dims], each action written
/// into the action columns of the wide rows at acts `y_off` - rows `stride` apart, from column `col` - where the
/// reward head and the dynamics heads read it beside its latent.
pub fn policy_draw(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const dimension_count: u32 = params.out_dim;
    const raw_row: u32 = params.x_off + id * 2 * dimension_count;
    const noise_row: u32 = params.u_off + id * dimension_count;
    const action_columns: u32 = params.y_off + id * params.stride + params.col;
    var dimension: u32 = 0;
    while (dimension < dimension_count) : (dimension += 1) {
        const raw_centre: f32 = b_acts[raw_row + dimension];
        const raw_spread: f32 = b_acts[raw_row + dimension_count + dimension];
        const head: PolicyHeadOutputs = policyHead(raw_centre, raw_spread);
        const noise: f32 = b_acts[noise_row + dimension];
        b_acts[action_columns + dimension] = zm.tanhMeanGaussianDraw(f32, head.mean, head.log_std, noise);
    }
}

/// Each stored step's value target, ONE THREAD PER ROW, in `zimrrl.LatentValueTargets.compute`'s order of
/// arithmetic: for each of `target_dynamics_heads` heads in turn, its own target - the reward, then gamma over the
/// value-head count times each of `target_value_heads` target values, added in order - and the heads' targets summed
/// in order and scaled once by 1 / heads (a single head's target taken as it is).
///   reads  acts `x_off`  each row's decoded reward [rows]
///          acts `v_off`  the decoded target values, [dynamics head][target value head][rows]
///   writes acts `y_off`  each row's value target [rows] - the value heads' targets in the world model's loss
pub fn value_target_combine(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const row_count: u32 = params.rows;
    const dynamics_heads: u32 = params.target_dynamics_heads;
    const value_heads: u32 = params.target_value_heads;
    const reward: f32 = b_acts[params.x_off + id];
    const share_per_value_head: f32 = params.gamma / _f32(value_heads);
    var sum_over_heads: f32 = 0;
    var dynamics_head: u32 = 0;
    while (dynamics_head < dynamics_heads) : (dynamics_head += 1) {
        // This head's own target: the reward its step earns, then the discounted value where it leads.
        var head_target: f32 = 0;
        head_target += 1.0 * reward;
        var value_head: u32 = 0;
        while (value_head < value_heads) : (value_head += 1) {
            const block: u32 = dynamics_head * value_heads + value_head;
            const target_value: f32 = b_acts[params.v_off + block * row_count + id];
            head_target += share_per_value_head * target_value;
        }
        sum_over_heads = if (dynamics_head == 0) head_target else sum_over_heads + head_target;
    }
    const share_per_dynamics_head: f32 = 1.0 / _f32(dynamics_heads);
    const target: f32 = if (dynamics_heads == 1) sum_over_heads else sum_over_heads * share_per_dynamics_head;
    b_acts[params.y_off + id] = target;
}

/// The mean of `target_value_heads` target values for row `row`, each head's block `target_head_stride` apart from
/// `offset` (0: the rows, [value head][rows]): summed in head order, then divided once.
fn meanTargetValue(offset: u32, row: u32) f32 {
    const head_stride: u32 = if (params.target_head_stride == 0) params.rows else params.target_head_stride;
    const value_heads: u32 = params.target_value_heads;
    var value_sum: f32 = 0;
    var value_head: u32 = 0;
    while (value_head < value_heads) : (value_head += 1) {
        value_sum += b_acts[offset + value_head * head_stride + row];
    }
    return value_sum / _f32(value_heads);
}

/// One step of the critic's LAMBDA-RETURNS along an imagined trajectory, walked BACKWARD from its last step - the
/// recurrence of `zimrrl.gae`, generalised advantage estimation, in f32, ONE THREAD PER ROW:
///
///     delta_k   = c_(k+1) + gamma (1 - d_(k+1)) V_(k+1) - V_k              the step's temporal difference
///     running_k = delta_k + gamma lambda (1 - d_(k+1)) running_(k+1)       the advantage, 0 after the last step
///     G_k       = running_k + V_k                                          the return the critic is fitted to
///
/// with c what the step that leaves state k earns or costs - SuperTrack's critic's cost, the reward critic's reward -
/// d the soft done of the state it reaches (`value_dones_off`; none, every d 0, for a critic whose falls are no
/// terminals: SuperTrack's), V the target heads' mean value (`meanTargetValue` - one head, a plain value), gamma
/// `gamma` and lambda `target_lambda`. Unrolled, G_k = c_(k+1) + gamma (1 - d_(k+1)) ((1 - lambda) V_(k+1) + lambda
/// G_(k+1)): XMimic's `gae`, its targets in the form it writes them, a done cutting both the next value and the trace
/// after it. At lambda 0 the return is the one-step target, c + gamma (1 - d) V_(k+1); at 1 the whole discounted path,
/// its last state's value after it. Called once per step, the steps last to first, so `running_(k+1)` is the previous
/// call's; without dones every number is the one the recurrence gave before them, bit for bit.
///   reads   acts `x_off`  each row's c_(k+1) [rows]
///           acts `v_off`  the target values at state k+1, [value head][rows]
///           acts `u_off`  the target values at state k, [value head][rows]
///           acts `t_off`  each row's running advantage running_(k+1) [rows] - zero before the last step
///           acts `value_dones_off`  each row's d_(k+1) [rows], where given
///   writes  acts `t_off`  running_k, for the step before
///           acts `y_off`  G_k [rows]
pub fn value_lambda_combine(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const cost: f32 = b_acts[params.x_off + id];
    const next_value: f32 = meanTargetValue(params.v_off, id);
    const value: f32 = meanTargetValue(params.u_off, id);
    const following_advantage: f32 = b_acts[params.t_off + id];
    const has_dones: bool = params.value_dones_off != 0;
    const continues: f32 = if (has_dones) 1.0 - b_acts[params.value_dones_off + id] else 1.0;
    const delta: f32 = cost + params.gamma * continues * next_value - value;
    const trace: f32 = params.gamma * params.target_lambda * continues;
    const advantage: f32 = delta + trace * following_advantage;
    b_acts[params.t_off + id] = advantage;
    b_acts[params.y_off + id] = advantage + value;
}

/// ROWS NAMED BY A TABLE, ONE THREAD PER (row, column): row r of the `rows` rows written at acts `y_off` is row
/// table[r] of the rows at acts `x_off`, `in_dim` numbers each, the table at acts `t_off` - one float a row, an exact
/// integer below 2^24. A minibatch drawn in a shuffled order, made contiguous for a network's application
/// (`LatentKit.fitCritic`).
pub fn gather_rows(id: u32) void {
    const width: u32 = params.in_dim;
    if (id >= params.rows * width) {
        return;
    }
    const row: u32 = id / width;
    const column: u32 = id % width;
    const source_row: u32 = @trunc(b_acts[params.t_off + row]);
    b_acts[params.y_off + row * width + column] = b_acts[params.x_off + source_row * width + column];
}

/// Zeros `rows` numbers of acts from `y_off`: a region a recurrence starts from, such as `value_lambda_combine`'s
/// running advantage. A product with zero would not do - 0 x NaN is NaN, and a region holds anything before its first
/// use.
pub fn zero_rows(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    b_acts[params.y_off + id] = 0;
}

/// Zeros `count` weight gradients from `w_off`: the regions a backward may meet none, some or all of its steps in -
/// a world model's two heads (`LatentKit.zeroHeadGradients`) - so what it adds into them starts from nothing.
pub fn zero_weight_gradients(id: u32) void {
    if (id >= params.count) {
        return;
    }
    b_grads[params.w_off + id] = 0;
}

/// Zeros `rows` numbers of dacts from `y_off`: a gradient a recurrence carries back from its start, such as the action
/// filter's carry (`lat_act_bwd`), zero before the window's last step.
pub fn zero_gradient_rows(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    b_dacts[params.y_off + id] = 0;
}

/// Zeros `count` numbers from `w_off` in each of the five buffers a parameter lives in - its value, its gradient,
/// Adam's two moments and the loss - at once: a pipe handed from one job to the next (a trainer's flow phase, then its
/// learner) cleared, so that the next job starts as it would on a fresh device, whatever it reserves and never writes
/// (`kit_mlp.clearBuffers`).
pub fn zero_parameter_buffers(id: u32) void {
    if (id >= params.count) {
        return;
    }
    const index: u32 = params.w_off + id;
    b_params[index] = 0;
    b_grads[index] = 0;
    b_m[index] = 0;
    b_v[index] = 0;
    b_loss[index] = 0;
}

// -- SCORING A PLAN (`zimrrl.LatentPlanScorer`: the world model's imagination, for the planner) --
//
// The planner proposes many candidate plans per state - `plan_candidates` of them, `plan_horizon` actions each - and
// the model scores them all. Every candidate starts from its state's latent (`broadcast_rows` copies it to every
// candidate's row), is rolled under EVERY dynamics head, and is read at each step by the reward head and, at the
// depths its objective weighs, by every value head. Each (dynamics head i, value head j) gives an estimate of the
// plan's worth:
//
//     Q(i, j)  =  sum over steps t of  w_t x r_(i,t)   +   sum over depths d of  v_d x V_(i,d,j)
//
// with w and v the objective's weights (`zimrrl.planObjectiveWeights`: the discounted sum, or the mean over the plan's
// prefixes). The score is their mean, and the variance of that mean their disagreement; a pessimistic planner pays
// beta standard deviations of it (`plan_score_combine`, the host's order of arithmetic throughout).

/// Each of `rows` packed source rows of `count` values (acts at `x_off`) copied to `row_copies` consecutive destination
/// rows, into columns `col` .. `col` + `count` of rows `stride` floats apart (acts at `y_off`), ONE THREAD PER VALUE
/// COPIED: a state's latent written into the latent columns of the wide row of each of its candidates (the scorer) or
/// each of its policy plans (the policy's plans).
///
///     source rows (one per state)        destination rows (row_copies per state)
///     state 0's latent        -->        copy 0, copy 1, ..., copy row_copies - 1      (state 0's block)
///     state 1's latent        -->        copy 0, copy 1, ..., copy row_copies - 1      (state 1's block)
pub fn broadcast_rows(id: u32) void {
    const destination_rows: u32 = params.rows * params.row_copies;
    const value_count: u32 = destination_rows * params.count;
    if (id >= value_count) {
        return;
    }
    const destination_row: u32 = id / params.count;
    const column: u32 = id % params.count;
    const source_row: u32 = destination_row / params.row_copies;
    const source_index: u32 = params.x_off + source_row * params.count + column;
    const destination_index: u32 = params.y_off + destination_row * params.stride + params.col + column;
    b_acts[destination_index] = b_acts[source_index];
}

/// Rows carried from a packed layout of `plan_policy_plans` rows per state into each state's block of
/// `plan_candidates` candidate rows, ONE THREAD PER VALUE: source row r = state x plans + plan, read at acts `x_off` +
/// r x `stride` + `col` (`count` values - the action columns of the policy plans' wide rows), written packed at acts
/// `y_off` + (state x candidates + plan) x `count` - the step's block of the scorer's candidate actions, where the
/// policy's plans are the first rows of each state's block. `rows` is states x plans.
pub fn copy_row_blocks(id: u32) void {
    const value_count: u32 = params.rows * params.count;
    if (id >= value_count) {
        return;
    }
    const source_row: u32 = id / params.count;
    const column: u32 = id % params.count;
    const state: u32 = source_row / params.plan_policy_plans;
    const plan: u32 = source_row % params.plan_policy_plans;
    const destination_row: u32 = state * params.plan_candidates + plan;
    const source_index: u32 = params.x_off + source_row * params.stride + params.col + column;
    const destination_index: u32 = params.y_off + destination_row * params.count + column;
    b_acts[destination_index] = b_acts[source_index];
}

/// One estimate's two parts, for candidate row `row` (`plan_score_combine`): the dynamics head's weighted rewards,
/// summed in step order. The combine asks for it again for every value head rather than keeping it: a plan is a few
/// steps long, so the repeat costs a few multiplications, and each estimate is then formed exactly as the host forms
/// it - the reward part, then the value part added - with no array a GPU thread would have to hold.
fn planRewardPart(row: u32, dynamics_head: u32) f32 {
    const row_count: u32 = params.rows;
    const horizon: u32 = params.plan_horizon;
    var reward_part: f32 = 0;
    var step: u32 = 0;
    while (step < horizon) : (step += 1) {
        const reward_weight: f32 = b_acts[params.u_off + step];
        const reward: f32 = b_acts[params.x_off + (dynamics_head * horizon + step) * row_count + row];
        reward_part += reward_weight * reward;
    }
    return reward_part;
}

/// The value part of estimate (dynamics head, value head) for candidate row `row`: the value weights times that value
/// head's decoded values at the depths they weigh, summed in depth order.
fn planValuePart(row: u32, dynamics_head: u32, value_head: u32) f32 {
    const row_count: u32 = params.rows;
    const horizon: u32 = params.plan_horizon;
    const value_heads: u32 = params.plan_value_heads;
    var value_part: f32 = 0;
    var depth: u32 = 0;
    while (depth < horizon) : (depth += 1) {
        const value_weight: f32 = b_acts[params.u_off + horizon + depth];
        if (value_weight != 0) {
            const block: u32 = (dynamics_head * horizon + depth) * value_heads + value_head;
            const value: f32 = b_acts[params.v_off + block * row_count + row];
            value_part += value_weight * value;
        }
    }
    return value_part;
}

/// A dynamics head's score for candidate row `row`: its weighted rewards, then each depth's value averaged over the
/// value heads - in the host's order, depth by depth, value head by value head.
fn planHeadScore(row: u32, dynamics_head: u32) f32 {
    const row_count: u32 = params.rows;
    const horizon: u32 = params.plan_horizon;
    const value_heads: u32 = params.plan_value_heads;
    var head_score: f32 = planRewardPart(row, dynamics_head);
    var depth: u32 = 0;
    while (depth < horizon) : (depth += 1) {
        const value_weight: f32 = b_acts[params.u_off + horizon + depth];
        if (value_weight != 0) {
            const share_per_value_head: f32 = value_weight / _f32(value_heads);
            var value_head: u32 = 0;
            while (value_head < value_heads) : (value_head += 1) {
                const block: u32 = (dynamics_head * horizon + depth) * value_heads + value_head;
                const value: f32 = b_acts[params.v_off + block * row_count + row];
                head_score += share_per_value_head * value;
            }
        }
    }
    return head_score;
}

/// Every candidate's score and variance, ONE THREAD PER CANDIDATE ROW (this section's head): `rows` candidate rows,
///   reads  acts `x_off`  the decoded rewards, [dynamics head][step][rows]
///          acts `v_off`  the decoded values, [dynamics head][depth][value head][rows] (the depths with weight)
///          acts `u_off`  the objective's weights: `plan_horizon` reward weights, then as many value weights
///   writes acts `y_off`  each candidate's score: the dynamics heads' mean, less `plan_pessimism` standard deviations
///          acts `z_off`  each candidate's variance of that mean: the estimates' variance over their count
pub fn plan_score_combine(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const dynamics_heads: u32 = params.plan_dynamics_heads;
    const value_heads: u32 = params.plan_value_heads;
    // The score: the dynamics heads' mean - summed in order, scaled once; one head's score as it is.
    var sum_over_heads: f32 = planHeadScore(id, 0);
    var dynamics_head: u32 = 1;
    while (dynamics_head < dynamics_heads) : (dynamics_head += 1) {
        sum_over_heads += planHeadScore(id, dynamics_head);
    }
    const share_per_dynamics_head: f32 = 1.0 / _f32(dynamics_heads);
    var score: f32 = if (dynamics_heads == 1) sum_over_heads else sum_over_heads * share_per_dynamics_head;
    // The variance of the mean: the Nf x Nv estimates' variance, over their count.
    const estimate_count: f32 = _f32(dynamics_heads * value_heads);
    var estimate_sum: f32 = 0;
    dynamics_head = 0;
    while (dynamics_head < dynamics_heads) : (dynamics_head += 1) {
        const reward_part: f32 = planRewardPart(id, dynamics_head);
        var value_head: u32 = 0;
        while (value_head < value_heads) : (value_head += 1) {
            const estimate: f32 = reward_part + planValuePart(id, dynamics_head, value_head);
            estimate_sum += estimate;
        }
    }
    const estimate_mean: f32 = estimate_sum / estimate_count;
    var squared_deviation_sum: f32 = 0;
    dynamics_head = 0;
    while (dynamics_head < dynamics_heads) : (dynamics_head += 1) {
        const reward_part: f32 = planRewardPart(id, dynamics_head);
        var value_head: u32 = 0;
        while (value_head < value_heads) : (value_head += 1) {
            const estimate: f32 = reward_part + planValuePart(id, dynamics_head, value_head);
            const deviation: f32 = estimate - estimate_mean;
            squared_deviation_sum += deviation * deviation;
        }
    }
    const estimates_variance: f32 = squared_deviation_sum / estimate_count;
    const score_variance: f32 = estimates_variance / estimate_count;
    if (params.plan_pessimism != 0) {
        const standard_deviation_of_mean: f32 = sqrt(score_variance);
        score -= params.plan_pessimism * standard_deviation_of_mean;
    }
    b_acts[params.y_off + id] = score;
    b_acts[params.z_off + id] = score_variance;
}

// -- ONE ROUND OF MPPI (`zimrrl.Mppi`: a population search over plans) --
//
// Each state keeps a Gaussian over plans - a MEAN plan and a SPREAD, one standard deviation per step and action
// dimension, [states][horizon][action]. One round: every candidate past the policy's own (`mppi_sample`) is drawn
// from its state's Gaussian, mean + spread x noise, clamped to [-1, 1]; the model scores them all
// (`plan_score_combine`); each state keeps its best `mppi_elites` (`mppi_elites`), weighed by
// exp(temperature x (score - best)) - the best weighs 1, one a point worse e^(-temperature) - and the Gaussian moves
// to the elites' weighted mean and their weighted standard deviation, clamped to [floor, ceiling] (`mppi_refit`): the
// floor keeps the search from collapsing onto one plan.

/// THE PLAN'S KNOTS (`PlanningSettings.fine_steps`, `knot_span`): the points of a plan the search draws, at two
/// scales. The first `plan_fine_steps` steps are each a knot - near the state, where a correction's every step
/// matters - and from the last of them a knot follows every `plan_knot_span` steps to the horizon's last step; a plan's
/// value at the steps between two knots is the straight line from one to the next. (horizon - fine steps) divides by
/// the span, which the planner's settings guarantee. 0 fine steps: every step a knot, the search drawing each step on
/// its own.
///
///     horizon 16, fine 16:         every step a knot                    16 knots
///     horizon 16, fine 1, span 5:  knots at steps 0, 5, 10, 15           4 knots
///     horizon 20, fine 4, span 4:  knots at steps 0, 1, 2, 3, 7, 11, 15, 19     8 knots - the far half's knots one
///                                  per jump of a model that predicts 4 steps at once
inline fn planFineSteps() u32 {
    return if (params.plan_fine_steps == 0) params.plan_horizon else params.plan_fine_steps;
}

/// The plan's knots (`planFineSteps` then one every span steps).
inline fn planKnots() u32 {
    const fine_steps: u32 = planFineSteps();
    return fine_steps + (params.plan_horizon - fine_steps) / params.plan_knot_span;
}

/// The step knot `knot` sits at.
inline fn planKnotStep(knot: u32) u32 {
    const fine_steps: u32 = planFineSteps();
    if (knot < fine_steps) {
        return knot;
    }
    const last_fine_step: u32 = fine_steps - 1;
    return last_fine_step + (knot - last_fine_step) * params.plan_knot_span;
}

/// The knot at step `step`, or the last before it.
inline fn planKnotAtOrBefore(step: u32) u32 {
    const fine_steps: u32 = planFineSteps();
    if (step < fine_steps) {
        return step;
    }
    const last_fine_step: u32 = fine_steps - 1;
    return last_fine_step + (step - last_fine_step) / params.plan_knot_span;
}

/// How many steps `step` lies past its knot (`planKnotAtOrBefore`): 0 at a knot.
inline fn planStepsPastKnot(step: u32) u32 {
    const fine_steps: u32 = planFineSteps();
    if (step < fine_steps) {
        return 0;
    }
    const last_fine_step: u32 = fine_steps - 1;
    return (step - last_fine_step) % params.plan_knot_span;
}

/// One knot of one candidate drawn from its state's Gaussian: mean + spread x noise, clamped to [-1, 1] - the means at
/// acts `t_off` and the spreads at `u_off`, [states][knots][action] each, the noise at `v_off`,
/// [states][candidates][knots][action].
inline fn knotProposal(
    state: u32,
    candidate: u32,
    knot: u32,
    dimension: u32,
    knots: u32,
) f32 {
    const action_width: u32 = params.out_dim;
    const candidates: u32 = params.plan_candidates;
    const gaussian_index: u32 = (state * knots + knot) * action_width + dimension;
    const noise_index: u32 = ((state * candidates + candidate) * knots + knot) * action_width + dimension;
    const noise: f32 = b_acts[params.v_off + noise_index];
    const proposal: f32 = b_acts[params.t_off + gaussian_index] + b_acts[params.u_off + gaussian_index] * noise;
    return clamp(proposal, -1.0, 1.0);
}

/// The round's candidates drawn from each state's Gaussian, ONE THREAD PER (state, candidate, step, dimension): for
/// `rows` states of `plan_candidates` candidates, each candidate from `plan_policy_plans` on (the policy's own rows
/// are left alone) gets mean + spread x noise, clamped to [-1, 1] -
///   reads  acts `t_off` the means, `u_off` the spreads, [states][horizon][action] each;
///          acts `v_off` the noise, [states][candidates][horizon][action]
///   writes acts `y_off` the candidates' actions, [horizon][states x candidates][action] (the scorer's layout)
pub fn mppi_sample(id: u32) void {
    const action_width: u32 = params.out_dim;
    const horizon: u32 = params.plan_horizon;
    const candidates: u32 = params.plan_candidates;
    const value_count: u32 = params.rows * candidates * horizon * action_width;
    if (id >= value_count) {
        return;
    }
    // The thread's value, read off its index in the NOISE's layout - [state][candidate][step][dimension], the order
    // the host draws it in - so each thread reads its own noise at `v_off` + id. It writes into the candidates' layout,
    // [step][state x candidate][dimension], which the scorer reads step by step.
    const dimension: u32 = id % action_width;
    const step: u32 = (id / action_width) % horizon;
    const candidate: u32 = (id / (action_width * horizon)) % candidates;
    const state: u32 = id / (action_width * horizon * candidates);
    if (candidate < params.plan_policy_plans) {
        return;
    }
    // The knot at or before this step, drawn; between two knots, the straight line to the next one (`planKnots`).
    const knots: u32 = planKnots();
    const knot: u32 = planKnotAtOrBefore(step);
    const steps_past_knot: u32 = planStepsPastKnot(step);
    const at_knot: f32 = knotProposal(state, candidate, knot, dimension, knots);
    var value: f32 = at_knot;
    const is_between_knots: bool = steps_past_knot != 0 and knot + 1 < knots;
    if (is_between_knots) {
        const at_next_knot: f32 = knotProposal(state, candidate, knot + 1, dimension, knots);
        const share_of_span: f32 = _f32(steps_past_knot) / _f32(params.plan_knot_span);
        value = at_knot + share_of_span * (at_next_knot - at_knot);
    }
    const row_count: u32 = params.rows * candidates;
    const candidate_row: u32 = state * candidates + candidate;
    const candidate_index: u32 = params.y_off + (step * row_count + candidate_row) * action_width + dimension;
    b_acts[candidate_index] = value;
}

/// Each state's elites and their weights, ONE THREAD PER STATE: of its `plan_candidates` scores at acts `x_off`
/// (made rankable, `zm.rankableScore`), the best `mppi_elites`, best first, in the host's order - the host sorts
/// ascending and stably and reads from the end, so among equal scores the higher candidate comes first. Each round
/// takes the largest (score, candidate) pair strictly below the last one taken, so nothing is sorted and nothing is
/// marked. Then each elite's weight, exp(`mppi_temperature` x (score - best)) - or, relative to the elites' spread
/// (`mppi_temperature_mode`, `MppiTemperature`), exp(`mppi_temperature` x (score - best) / (best - worst elite)) -
/// summed in rank order and each divided by the sum. Writes the elites' candidate numbers at acts `y_off` and their
/// weights at acts `z_off`, [states][elites].
pub fn mppi_elites(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    // A candidate's number is stored as a float in the f32 buffer: exact, since every whole number below 2^24 is a
    // float, and a state has hundreds of candidates. `mppi_refit` reads it back with `@trunc`.
    //
    // Why rank by (score, candidate) PAIRS: the host sorts the scores ascending and stably - equal scores keep their
    // candidates' order - and reads the elites from the end, so among equal scores the HIGHER candidate is taken first.
    // Comparing pairs reproduces exactly that, and picking each time the largest pair below the last one taken needs
    // no sort and no record of which candidates were taken: a state's few hundred scores are read once per elite.
    const candidates: u32 = params.plan_candidates;
    const elite_count: u32 = params.mppi_elites;
    const scores_start: u32 = params.x_off + id * candidates;
    const elites_start: u32 = id * elite_count;
    var previous_score: f32 = 0;
    var previous_candidate: u32 = 0;
    var rank: u32 = 0;
    while (rank < elite_count) : (rank += 1) {
        var found: bool = false;
        var best_score: f32 = 0;
        var best_candidate: u32 = 0;
        var candidate: u32 = 0;
        while (candidate < candidates) : (candidate += 1) {
            const rankable: f32 = zm.rankableScore(f32, b_acts[scores_start + candidate]);
            const below_previous: bool = rank == 0 or rankable < previous_score or
                (rankable == previous_score and candidate < previous_candidate);
            const above_best: bool = !found or rankable > best_score or
                (rankable == best_score and candidate > best_candidate);
            if (below_previous and above_best) {
                found = true;
                best_score = rankable;
                best_candidate = candidate;
            }
        }
        b_acts[params.y_off + elites_start + rank] = _f32(best_candidate);
        previous_score = best_score;
        previous_candidate = best_candidate;
    }
    // The weights: the best weighs exactly 1 before normalising, so the sum is never zero.
    const best_elite: u32 = @trunc(b_acts[params.y_off + elites_start]);
    const best_rankable: f32 = zm.rankableScore(f32, b_acts[scores_start + best_elite]);
    // The scale a score difference is read in: 1 (absolute), or the elites' own spread - the best minus the worst
    // elite, the last one taken (relative). Elites all equal in score weigh alike.
    const worst_elite: u32 = @trunc(b_acts[params.y_off + elites_start + elite_count - 1]);
    const worst_rankable: f32 = zm.rankableScore(f32, b_acts[scores_start + worst_elite]);
    const elite_spread: f32 = best_rankable - worst_rankable;
    const is_relative: bool = params.mppi_temperature_mode == @backingInt(MppiTemperature.relative_to_elites);
    const per_score_unit: f32 = if (!is_relative) 1.0 else if (elite_spread > 0) 1.0 / elite_spread else 0.0;
    var weight_sum: f32 = 0;
    rank = 0;
    while (rank < elite_count) : (rank += 1) {
        const elite: u32 = @trunc(b_acts[params.y_off + elites_start + rank]);
        const rankable: f32 = zm.rankableScore(f32, b_acts[scores_start + elite]);
        const weight: f32 = @exp(params.mppi_temperature * (rankable - best_rankable) * per_score_unit);
        b_acts[params.z_off + elites_start + rank] = weight;
        weight_sum += weight;
    }
    rank = 0;
    while (rank < elite_count) : (rank += 1) {
        b_acts[params.z_off + elites_start + rank] /= weight_sum;
    }
}

/// Each state's Gaussian refitted to its elites, ONE THREAD PER (state, step, dimension): the elites' weighted mean,
/// then - in a second pass, as the host - their weighted variance about it, and its square root clamped to
/// [`mppi_min_spread`, `mppi_max_spread`] -
///   reads  acts `x_off` the candidates' actions, [horizon][states x candidates][action];
///          acts `y_off` the elites' candidate numbers, `z_off` their weights, [states][elites] each
///   writes acts `t_off` the means, `u_off` the spreads, [states][horizon][action] each
pub fn mppi_refit(id: u32) void {
    const action_width: u32 = params.out_dim;
    const knots: u32 = planKnots();
    const value_count: u32 = params.rows * knots * action_width;
    if (id >= value_count) {
        return;
    }
    const dimension: u32 = id % action_width;
    const knot: u32 = (id / action_width) % knots;
    const state: u32 = id / (action_width * knots);
    // A knot's Gaussian is fitted to the elites' values at the knot's own step - exactly their knot values for the
    // candidates the search drew, the value at that step for the flow's.
    const step: u32 = planKnotStep(knot);
    const candidates: u32 = params.plan_candidates;
    const elite_count: u32 = params.mppi_elites;
    const row_count: u32 = params.rows * candidates;
    const elites_start: u32 = state * elite_count;
    const step_start: u32 = params.x_off + step * row_count * action_width;
    var weighted_mean: f32 = 0;
    var rank: u32 = 0;
    while (rank < elite_count) : (rank += 1) {
        const elite: u32 = @trunc(b_acts[params.y_off + elites_start + rank]);
        const weight: f32 = b_acts[params.z_off + elites_start + rank];
        const elite_value: f32 = b_acts[step_start + (state * candidates + elite) * action_width + dimension];
        weighted_mean += weight * elite_value;
    }
    var weighted_variance: f32 = 0;
    rank = 0;
    while (rank < elite_count) : (rank += 1) {
        const elite: u32 = @trunc(b_acts[params.y_off + elites_start + rank]);
        const weight: f32 = b_acts[params.z_off + elites_start + rank];
        const elite_value: f32 = b_acts[step_start + (state * candidates + elite) * action_width + dimension];
        const deviation: f32 = elite_value - weighted_mean;
        weighted_variance += weight * deviation * deviation;
    }
    const weighted_deviation: f32 = sqrt(weighted_variance);
    b_acts[params.t_off + id] = weighted_mean;
    b_acts[params.u_off + id] = clamp(weighted_deviation, params.mppi_min_spread, params.mppi_max_spread);
}

// -- A WHOLE DECISION (`zimrrl.Mppi.plan`, `choose`, `explore`) --
//
// Around the rounds: the warm start before them (`mppi_begin` - each state's mean is its last plan shifted one step,
// since the first step has been taken, or zero at an episode's start; every spread restarts at its ceiling), and after
// them the choice (`mppi_choose` - one elite drawn by the refit's weights, its first action the decision's target,
// the first step's spread beside it) and, while training, the jitter (`mppi_explore`).

/// The warm start, ONE THREAD PER (state, action dimension) walking the plan's steps in order: for `rows` states,
/// where the state's flag at acts `x_off` is 1 the plan moves forward by `mppi_warm_shift` steps - the steps since it
/// was decided, 1 for a planner that decides every step - each step's mean becoming that of the step S later, the
/// last S steps' 0; where the flag is 0 every step's mean is 0. Every spread is set to `mppi_max_spread`. The means at
/// acts `t_off`, the spreads at `u_off`, [states][horizon][action]. One thread per column walking up the steps reads
/// every step it needs (ahead of the one it writes) before writing it, so the shift needs no second buffer.
///
///     warm, horizon 4, shift 1:   means [0.2, 0.5, -0.1, 0.7]   -->   [0.5, -0.1, 0.7, 0]
///     warm, horizon 4, shift 2:   means [0.2, 0.5, -0.1, 0.7]   -->   [-0.1, 0.7, 0, 0]
///     cold:                       any means                    -->   [0, 0, 0, 0]
pub fn mppi_begin(id: u32) void {
    const action_width: u32 = params.out_dim;
    const horizon: u32 = params.plan_horizon;
    if (id >= params.rows * action_width) {
        return;
    }
    const state: u32 = id / action_width;
    const dimension: u32 = id % action_width;
    const warm_start: bool = b_acts[params.x_off + state] == 1.0;
    const shift: u32 = params.mppi_warm_shift;
    const knots: u32 = planKnots();
    var knot: u32 = 0;
    while (knot < knots) : (knot += 1) {
        const gaussian_index: u32 = (state * knots + knot) * action_width + dimension;
        // The old plan `shift` steps later - between its knots where it falls between them - or 0 past its end.
        // Every knot read lies at or after the one written, so the walk reads before it overwrites.
        const source_step: u32 = planKnotStep(knot) + shift;
        const is_past_plan: bool = source_step >= horizon;
        var shifted_mean: f32 = 0.0;
        if (!is_past_plan) {
            const source_knot: u32 = planKnotAtOrBefore(source_step);
            const steps_past_knot: u32 = planStepsPastKnot(source_step);
            const source_index: u32 = (state * knots + source_knot) * action_width + dimension;
            shifted_mean = b_acts[params.t_off + source_index];
            const is_between_knots: bool = steps_past_knot != 0 and source_knot + 1 < knots;
            if (is_between_knots) {
                const next_mean: f32 = b_acts[params.t_off + source_index + action_width];
                const share_of_span: f32 = _f32(steps_past_knot) / _f32(params.plan_knot_span);
                shifted_mean += share_of_span * (next_mean - shifted_mean);
            }
        }
        b_acts[params.t_off + gaussian_index] = if (warm_start) shifted_mean else 0.0;
        b_acts[params.u_off + gaussian_index] = params.mppi_max_spread;
    }
}

/// The choice, ONE THREAD PER STATE (`Mppi.choose` with `draw_elite`, BMPC's): one elite drawn by the refit's weights -
/// the uniform draw at acts `v_off` + state against the weights' running sum, in rank order, the first rank whose sum
/// exceeds it (the last rank if rounding leaves none) - and its FIRST action, the decision's target, with the first
/// step's spread beside it -
///   reads  acts `x_off` the candidates' actions, [horizon][states x candidates][action] (step 0's block);
///          acts `y_off` the elites' candidate numbers, `z_off` their weights, [states][elites] each;
///          acts `u_off` the spreads, [states][horizon][action]
///   writes acts `t_off` the targets and `t_off` + states x action the first spreads, [states][action] each;
///          acts `e_off` + state: the chosen candidate's number
pub fn mppi_choose(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const action_width: u32 = params.out_dim;
    const candidates: u32 = params.plan_candidates;
    const elite_count: u32 = params.mppi_elites;
    const elites_start: u32 = id * elite_count;
    const draw: f32 = b_acts[params.v_off + id];
    // The first rank whose running sum exceeds the draw. A flag rather than a `break`: the loop runs to its end on
    // every thread, and once a rank is chosen nothing after it can change the choice.
    var chosen_rank: u32 = elite_count - 1;
    var has_chosen: bool = false;
    var running_total: f32 = 0;
    var rank: u32 = 0;
    while (rank < elite_count) : (rank += 1) {
        running_total += b_acts[params.z_off + elites_start + rank];
        const exceeds_draw: bool = draw < running_total;
        if (exceeds_draw and !has_chosen) {
            chosen_rank = rank;
            has_chosen = true;
        }
    }
    const chosen_candidate: u32 = @trunc(b_acts[params.y_off + elites_start + chosen_rank]);
    const chosen_row: u32 = id * candidates + chosen_candidate;
    b_acts[params.e_off + id] = _f32(chosen_candidate);
    const first_spreads_offset: u32 = params.t_off + params.rows * action_width;
    var dimension: u32 = 0;
    while (dimension < action_width) : (dimension += 1) {
        const first_action: f32 = b_acts[params.x_off + chosen_row * action_width + dimension];
        const first_spread: f32 = b_acts[params.u_off + (id * planKnots()) * action_width + dimension];
        b_acts[params.t_off + id * action_width + dimension] = first_action;
        b_acts[first_spreads_offset + id * action_width + dimension] = first_spread;
    }
}

/// The jitter while training, ONE THREAD PER (state, action dimension) (`Mppi.explore`): the target plus its spread
/// times a standard normal draw, clamped to [-1, 1] - the targets at acts `t_off` and the first spreads after them
/// (`mppi_choose`'s layout), the noise at acts `v_off`, [states][action]; the actions acted on to acts `y_off`.
///
///     target 0.6, spread 0.3, noise 1.5  -->  0.6 + 0.45 = 1.05  -->  1.0
pub fn mppi_explore(id: u32) void {
    const action_width: u32 = params.out_dim;
    if (id >= params.rows * action_width) {
        return;
    }
    const target: f32 = b_acts[params.t_off + id];
    const first_spread: f32 = b_acts[params.t_off + params.rows * action_width + id];
    const jitter: f32 = first_spread * b_acts[params.v_off + id];
    b_acts[params.y_off + id] = clamp(target + jitter, -1.0, 1.0);
}

// -- SAC --
//
// The actor is a tanh-squashed Gaussian with ONE learned log-std per action dimension, bounded as
// `log_std_min + half (1 + tanh(raw))` - exactly `robot_gym.SacAgent`'s parameterisation, so the
// two can be checked against each other on the same numbers. Alpha lives in params at `v_off`, as
// log alpha, and is read (never written) by every kernel but its own Adam step.

inline fn boundedLogStd(raw: f32) f32 {
    const half: f32 = 0.5 * (params.log_std_max - params.log_std_min);
    return params.log_std_min + half * (1.0 + tanh(raw));
}

inline fn softplus(x: f32) f32 {
    if (x > 20.0) {
        return x;
    }
    return ln(1.0 + exp(x));
}

/// log(1 - tanh(u)^2), in the form that stays finite where tanh(u) rounds to 1.
inline fn squashCorrection(u: f32) f32 {
    return 2.0 * (0.6931472 - u - softplus(-2.0 * u));
}

inline fn alpha() f32 {
    return exp(b_params[params.v_off]);
}

/// u = mean + std eps, a = tanh(u): u kept at acts[u_off], the action written into a strided
/// block (acts[z_off + r stride + col + k]). Means at acts[y_off], noise at acts[x_off], the raw
/// log-std at params[w_off]. One thread per (row, dimension).
pub fn squash_fwd(id: u32) void {
    if (id >= params.rows * params.out_dim) {
        return;
    }
    const r: u32 = id / params.out_dim;
    const dim: u32 = id % params.out_dim;
    const std_dev: f32 = exp(boundedLogStd(b_params[params.w_off + dim]));
    const u: f32 = b_acts[params.y_off + id] + std_dev * b_acts[params.x_off + id];
    b_acts[params.u_off + id] = u;
    b_acts[params.z_off + r * params.stride + params.col + dim] = tanh(u);
}

/// log pi per row: sum over dimensions of -eps^2/2 - log std - log(2 pi)/2 - log(1 - tanh(u)^2).
pub fn squash_logp(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    var logp: f32 = 0.0;
    var dim: u32 = 0;
    while (dim < params.out_dim) : (dim += 1) {
        const at: u32 = id * params.out_dim + dim;
        const eps: f32 = b_acts[params.x_off + at];
        const ls: f32 = boundedLogStd(b_params[params.w_off + dim]);
        logp += -0.5 * eps * eps - ls - 0.9189385 - squashCorrection(b_acts[params.u_off + at]);
    }
    b_acts[params.l_off + id] = logp;
}

/// y = r + discount (min(q1', q2') - alpha log pi'): q1' at acts[y_off], q2' at acts[z_off], log pi'
/// at acts[l_off], rewards then DISCOUNTS at acts[x_off] - the replay row's last column, gamma (1 - done)
/// for a one-step row, gamma^k for an n-step one; y to acts[t_off].
pub fn sac_target(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const q_next: f32 = @min(b_acts[params.y_off + id], b_acts[params.z_off + id]);
    const reward: f32 = b_acts[params.x_off + id];
    const discount: f32 = b_acts[params.x_off + params.rows + id];
    const soft: f32 = q_next - alpha() * b_acts[params.l_off + id];
    b_acts[params.t_off + id] = reward + discount * soft;
}

/// The actor loss's -mean(min(q1, q2)) gradient, routed WHOLE to the smaller critic (ties go to
/// the first, as zimrnum's graph `min`): into dacts[dy_off] for q1 and dacts[dx_off] for q2.
pub fn min_route(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const share: f32 = -1.0 / _f32(params.rows);
    const first: bool = b_acts[params.y_off + id] <= b_acts[params.z_off + id];
    b_dacts[params.dy_off + id] = if (first) share else 0.0;
    b_dacts[params.dx_off + id] = if (first) 0.0 else share;
}

/// dL/du for the actor loss mean(alpha log pi - min q): the critics' gradient at their action
/// input (both blocks, dacts[dx_off] and dacts[e_off], strided; one of each row's is zero)
/// through tanh, plus alpha's pull through the squash correction (d/du of -log(1 - tanh^2) is
/// 2 tanh). Into dacts[dy_off] - it IS the gradient at the mean, since du/dmean = 1.
pub fn squash_bwd(id: u32) void {
    if (id >= params.rows * params.out_dim) {
        return;
    }
    const r: u32 = id / params.out_dim;
    const dim: u32 = id % params.out_dim;
    const a: f32 = tanh(b_acts[params.u_off + id]);
    const at: u32 = r * params.stride + params.col + dim;
    const dq: f32 = b_dacts[params.dx_off + at] + b_dacts[params.e_off + at];
    b_dacts[params.dy_off + id] = dq * (1.0 - a * a) + alpha() * 2.0 * a / _f32(params.rows);
}

/// The raw log-std's gradient: sum over rows of dL/du std eps, less alpha (the -log std in log
/// pi, averaged), through the tanh bound. du at dacts[dy_off], noise at acts[x_off].
pub fn squash_logstd_grad(id: u32) void {
    if (id >= params.out_dim) {
        return;
    }
    const raw: f32 = b_params[params.w_off + id];
    const std_dev: f32 = exp(boundedLogStd(raw));
    var acc: f32 = 0.0;
    var r: u32 = 0;
    while (r < params.rows) : (r += 1) {
        const at: u32 = r * params.out_dim + id;
        acc += b_dacts[params.dy_off + at] * std_dev * b_acts[params.x_off + at];
    }
    const t: f32 = tanh(raw);
    const bound_slope: f32 = 0.5 * (params.log_std_max - params.log_std_min) * (1.0 - t * t);
    b_grads[params.w_off + id] = (acc - alpha()) * bound_slope;
}

/// Log alpha's gradient, -alpha (mean log pi + target entropy): `zrl.Temperature.gradient`.
pub fn alpha_grad(id: u32) void {
    if (id != 0) {
        return;
    }
    var sum: f32 = 0.0;
    var r: u32 = 0;
    while (r < params.rows) : (r += 1) {
        sum += b_acts[params.l_off + r];
    }
    b_grads[params.v_off] = -alpha() * (sum / _f32(params.rows) + params.target_entropy);
}

/// A target network's slow follow over `count` params - each target value moved `tau` of the way to its online twin
/// (`zm.polyakFollow`: the increment form, the endpoints exact - zimrnum's own, so the host and the kit follow to the
/// same bits). The targets at params `w_off`, the online values at params `v_off`.
pub fn polyak(id: u32) void {
    if (id >= params.count) {
        return;
    }
    const target_index: u32 = params.w_off + id;
    const online_index: u32 = params.v_off + id;
    const held: f32 = b_params[target_index];
    const online: f32 = b_params[online_index];
    b_params[target_index] = zm.polyakFollow(f32, held, online, params.tau);
}

// -- SUPERTRACK ON THE CARTPOLE --
//
// A state is four floats per row: cart, cart rate, pole angle, pole rate. The world model takes
// [cart rate, pole angle, pole rate, force / max_force] and returns the two accelerations divided
// by `acc_scale`; `cp_step` integrates them exactly as zimrnum's cartpole does (semi-implicit:
// velocities first, positions from the NEW velocities). Every kernel's backward is its exact
// adjoint, so the policy's gradient flows back through the whole unrolled window - the
// `robot_supertrack` graph, as kernels.

/// [cart rate, pole angle, pole rate] of the state at acts[x_off] and the force at acts[u_off]
/// into the world model's input rows at acts[z_off].
pub fn cp_wm_input(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const s: u32 = params.x_off + id * 4;
    const d: u32 = params.z_off + id * 4;
    b_acts[d] = b_acts[s + 1];
    b_acts[d + 1] = b_acts[s + 2];
    b_acts[d + 2] = b_acts[s + 3];
    b_acts[d + 3] = b_acts[params.u_off + id];
}

/// The world-model input's gradient (dacts[dx_off], rows x 4) back to the state: ADDED into the
/// state gradient at dacts[dy_off] (columns 1-3); the force's share to dacts[e_off].
pub fn cp_wm_input_bwd(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const src: u32 = params.dx_off + id * 4;
    const d: u32 = params.dy_off + id * 4;
    b_dacts[d + 1] += b_dacts[src];
    b_dacts[d + 2] += b_dacts[src + 1];
    b_dacts[d + 3] += b_dacts[src + 2];
    b_dacts[params.e_off + id] = b_dacts[src + 3];
}

/// The policy's force: tanh(o + sigma eps), o at acts[y_off], eps at acts[x_off], into acts[u_off].
pub fn cp_force(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const pre: f32 = b_acts[params.y_off + id] + params.sigma * b_acts[params.x_off + id];
    b_acts[params.u_off + id] = tanh(pre);
}

/// d loss / d o: the force's gradient (dacts[e_off]) through tanh, plus the action penalty's
/// 2 w_action o / rows. Into dacts[dy_off].
pub fn cp_force_bwd(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const f: f32 = b_acts[params.u_off + id];
    const o: f32 = b_acts[params.y_off + id];
    const penalty: f32 = 2.0 * params.w_action * o / _f32(params.rows);
    b_dacts[params.dy_off + id] = b_dacts[params.e_off + id] * (1.0 - f * f) + penalty;
}

/// One integration step: the state at acts[x_off], the world model's output at acts[y_off]
/// (rows x 2), the next state to acts[z_off].
pub fn cp_step(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const s: u32 = params.x_off + id * 4;
    const a: u32 = params.y_off + id * 2;
    const n: u32 = params.z_off + id * 4;
    const cart_rate: f32 = b_acts[s + 1] + params.dt * params.acc_scale * b_acts[a];
    const pole_rate: f32 = b_acts[s + 3] + params.dt * params.acc_scale * b_acts[a + 1];
    b_acts[n] = b_acts[s] + params.dt * cart_rate;
    b_acts[n + 1] = cart_rate;
    b_acts[n + 2] = b_acts[s + 2] + params.dt * pole_rate;
    b_acts[n + 3] = pole_rate;
}

/// `cp_step`'s adjoint: the next state's gradient (dacts[dy_off]) to the state's (dacts[e_off],
/// OVERWRITTEN - this starts the step's state gradient) and the world model output's
/// (dacts[dx_off], rows x 2).
pub fn cp_step_bwd(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const n: u32 = params.dy_off + id * 4;
    const cart_rate_total: f32 = b_dacts[n + 1] + params.dt * b_dacts[n];
    const pole_rate_total: f32 = b_dacts[n + 3] + params.dt * b_dacts[n + 2];
    const s: u32 = params.e_off + id * 4;
    b_dacts[s] = b_dacts[n];
    b_dacts[s + 1] = cart_rate_total;
    b_dacts[s + 2] = b_dacts[n + 2];
    b_dacts[s + 3] = pole_rate_total;
    const a: u32 = params.dx_off + id * 2;
    b_dacts[a] = cart_rate_total * params.dt * params.acc_scale;
    b_dacts[a + 1] = pole_rate_total * params.dt * params.acc_scale;
}

/// The tracking loss's gradient at a state (acts[x_off], rows x 4) against a target
/// (acts[t_off]): 2 w_c (s - t) / rows, into dacts[dy_off] - ADDED when `accumulate`.
pub fn cp_track_bwd(id: u32) void {
    if (id >= params.rows * 4) {
        return;
    }
    const c: u32 = id % 4;
    var w: f32 = params.w_cart;
    if (c == 1) {
        w = params.w_cart_rate;
    } else if (c == 2) {
        w = params.w_pole;
    } else if (c == 3) {
        w = params.w_pole_rate;
    }
    const grad: f32 = 2.0 * w * (b_acts[params.x_off + id] - b_acts[params.t_off + id]) / _f32(params.rows);
    if (params.accumulate != 0) {
        b_dacts[params.dy_off + id] += grad;
    } else {
        b_dacts[params.dy_off + id] = grad;
    }
}

// -- THE ROLLOUT'S TWO JOINS: a packed block into columns of a wider one, and back --
//
// A rollout feeds each step's predicted latent to the next step beside that step's action, in one WIDE row
// [ z | a ] that the next layer reads through its input stride. The joins are the two directions of one copy:
//
//     place_columns (acts)             packed  [ z z z z ]            wide  [ z z z z | a a ]
//                                       x_off   count columns   ->    y_off  rows `stride` apart, from column `col`
//
//     take_columns  (dacts)            wide    [ dz dz dz dz | da da ]      packed  [ dz dz dz dz ]
//                                       dx_off  rows `stride` apart   ->    dy_off  count columns, written over
//
// `lat_take` is `take_columns` that ADDS - the later arrivals of a gradient summed over several paths. One thread per
// value copied, (row, column).

/// A packed block written into columns of a wider, strided one (this section's head): `rows` x `count` values from
/// acts at `x_off` into acts at `y_off`, rows `stride` apart, columns `col` .. `col` + `count`. The forward join of a
/// rollout whose dynamics predicts the next latent outright (EfficientTDMPC), where `lat_advance` adds a change.
pub fn place_columns(id: u32) void {
    const value_count: u32 = params.rows * params.count;
    if (id >= value_count) {
        return;
    }
    const row: u32 = id / params.count;
    const column: u32 = id % params.count;
    const packed_index: u32 = params.x_off + row * params.count + column;
    const wide_index: u32 = params.y_off + row * params.stride + params.col + column;
    b_acts[wide_index] = b_acts[packed_index];
}

/// Columns of a wide gradient block copied out into a packed one (the joins' head): `rows` x `count` values from dacts
/// at `dx_off` (rows `stride` apart, columns `col` .. `col` + `count`) into dacts at `dy_off`, WRITTEN OVER what is
/// there. The first arrival of a gradient summed over several paths - `lat_take` adds the later ones - so the sum
/// needs no zeroed block to start from.
pub fn take_columns(id: u32) void {
    const value_count: u32 = params.rows * params.count;
    if (id >= value_count) {
        return;
    }
    const row: u32 = id / params.count;
    const column: u32 = id % params.count;
    const wide_index: u32 = params.dx_off + row * params.stride + params.col + column;
    const packed_index: u32 = params.dy_off + row * params.count + column;
    b_dacts[packed_index] = b_dacts[wide_index];
}

/// Dropout in a layer, forward, ONE THREAD PER VALUE: `count` values in acts at `x_off` multiplied in place by the
/// mask at acts `z_off` - each mask value 1 / keep for a kept unit, 0 for a dropped one (inverted dropout, the mask
/// drawn once per update: `zimrnum.fillDropoutMask`).
pub fn mask_values(id: u32) void {
    if (id >= params.count) {
        return;
    }
    const mask_value: f32 = b_acts[params.z_off + id];
    b_acts[params.x_off + id] *= mask_value;
}

/// Dropout in a layer, backward, ONE THREAD PER VALUE: `count` gradients in dacts at `dy_off` multiplied in place by
/// the forward's mask at acts `z_off` - a dropped unit passes no gradient back, a kept one passes it scaled as its
/// value was.
pub fn mask_gradients(id: u32) void {
    if (id >= params.count) {
        return;
    }
    const mask_value: f32 = b_acts[params.z_off + id];
    b_dacts[params.dy_off + id] *= mask_value;
}

/// EACH ROW's GRADIENT SCALED BY ITS WEIGHT, ONE THREAD PER VALUE: `rows` rows of `count` gradients packed in dacts at
/// `dy_off`, row r's multiplied in place by the weight at acts `x_off` + r - a row of weight 0 passes no gradient
/// back. A loss over rows that are not all examples weighs them so (a pose student's lane, `lat_gather_pose_student`).
pub fn scale_gradient_rows(id: u32) void {
    if (id >= params.rows * params.count) {
        return;
    }
    const row: u32 = id / params.count;
    const weight: f32 = b_acts[params.x_off + row];
    b_dacts[params.dy_off + id] *= weight;
}

/// dacts[dy_off + i] += dacts[dx_off + i] over `count`: a gradient arriving by a second path.
pub fn add_block(id: u32) void {
    if (id >= params.count) {
        return;
    }
    b_dacts[params.dy_off + id] += b_dacts[params.dx_off + id];
}

// -- THE LATENT WORLD MODEL'S TWO JOINS --
//
// The latent model (robot_latent.zig) steps as z' = z + Net([z | reference | action]). On the kit
// the three inputs are one wide row - a block X_k of `rows` rows, `stride` floats apart, with z in
// its first `count` columns - read by the dense layers through their input stride, so the concat is
// only a buffer layout. What the layers cannot do is JOIN the steps: put this step's z plus its
// predicted change into the next step's block, and carry the gradient back out of it. These two
// kernels are that join, forward and backward. Everything else the rollout needs already exists.

/// The next state, in two places at once: z_{k+1} = z_k + change, written into the next block's z
/// columns (strided, so the next step's first layer reads it) AND into a contiguous block (the
/// loss kernels read contiguous rows). z_k is read strided from X_k at `x_off`; the change is
/// contiguous at `t_off`; the next block at `y_off`, the contiguous copy at `z_off`. One thread per
/// (row, feature); the next block's other columns - its reference and action - are not touched.
///
/// WITH TWO HEADS (`LatentKit.heads`) the output is the offset of a projection, and a step adds the share
/// `lat_step_scale` of it: z_{k+1} = z_k + scale x change - the lerp toward the projection. At the scale of 1 - every
/// step of a world model with one head - the product is the change itself, exactly.
///
/// WITH THE OUTPUT A PROJECTED STATE (`lat_anchor_on`, `LatentKit.anchor_at`) the network says where the state is
/// heading, P, in the units it reads its state in, and a step goes a share of the way there:
///
///     z_{k+1}  =  z_k + share (P - z_k)  =  keep x z_k + share x P            keep = 1 - share
///
/// The statistics at `lat_increments_at` are then three blocks of `count`, written feature by feature
/// (`lat_anchor_statistics`): share x P's mean, share x P's spread, and keep - so the step is keep x z_k plus the
/// same mean + spread x output the change's statistics give.
pub fn lat_advance(id: u32) void {
    if (id >= params.rows * params.count) {
        return;
    }
    const r: u32 = id / params.count;
    const c: u32 = id % params.count;
    // The network's output is the change itself - or, with the increments' statistics on, the change in units of
    // the feature's typical change: mean + spread x output (`LatentKit.increments_at`).
    var change: f32 = b_acts[params.t_off + r * params.count + c];
    if (params.lat_increments_on != 0) {
        const change_mean: f32 = b_acts[params.lat_increments_at + c];
        const change_spread: f32 = b_acts[params.lat_increments_at + params.count + c];
        change = change_mean + change_spread * change;
    }
    const state: f32 = b_acts[params.x_off + r * params.stride + c];
    var next: f32 = state + params.lat_step_scale * change;
    if (params.lat_anchor_on != 0) {
        // A projected state: `change` is the share of the projection, and the state keeps the rest of itself.
        const kept_share: f32 = b_acts[params.lat_increments_at + 2 * params.count + c];
        next = kept_share * state + change;
    }
    b_acts[params.y_off + r * params.stride + c] = next;
    b_acts[params.z_off + r * params.count + c] = next;
}

/// THE PROJECTED STATE's STATISTICS, one thread per feature (`LatentKit.anchor_at`; after `lat_world_moments`, from
/// what it wrote). A world model whose output is a projected state says where each feature is heading in the units
/// its first layer reads that feature in - the inputs' affine at params `y_off`, `lat_features + lat_references +
/// lat_actions` shifts then as many scales: read = (z - shift) x scale, so P = shift + output / scale - and a step
/// goes a SHARE of the way there (`lat_advance`). The share:
///
///     `lat_step_scale` above 0    that share for every feature: 1 / K, the projection K decisions on
///     `lat_step_scale` 0          EACH FEATURE's OWN PACE: its typical change in a decision over its spread - the
///                                 change's spread at acts `z_off` + `lat_features` + feature, times its scale - so
///                                 its projection lies as many decisions on as it takes to change by its own
///                                 spread. At most 1: a feature that changes by more than its spread in a decision
///                                 is projected one decision on, the next state itself. No least share is needed: a
///                                 feature that hardly changes keeps nearly all of itself, and what the network
///                                 says of it hardly counts.
///
/// Written at acts `l_off`, three blocks of `lat_features`: share x shift, share / scale, and 1 - share - the mean,
/// the spread and the kept share `lat_advance` reads.
pub fn lat_anchor_statistics(id: u32) void {
    const f: u32 = params.lat_features;
    if (id >= f) {
        return;
    }
    const feature: u32 = id;
    const inputs: u32 = f + params.lat_references + params.lat_actions;
    const shift: f32 = b_params[params.y_off + feature];
    const scale: f32 = b_params[params.y_off + inputs + feature];
    var share: f32 = params.lat_step_scale;
    if (share <= 0.0) {
        const change_spread: f32 = b_acts[params.z_off + f + feature];
        const own_pace: f32 = change_spread * scale;
        share = @min(own_pace, 1.0);
    }
    b_acts[params.l_off + feature] = share * shift;
    b_acts[params.l_off + f + feature] = share / scale;
    b_acts[params.l_off + 2 * f + feature] = 1.0 - share;
}

/// A GRADIENT BLOCK'S COLUMNS SCALED, ONE THREAD PER VALUE: `rows` rows of `count` columns from dacts `x_off` into
/// dacts `y_off` (the same place for in place), each column times its own factor from acts `u_off` + column. The
/// world model's change in units of each feature's typical change passes its gradient on times the feature's spread
/// (`LatentKit.changeGradient`); its loss weighs each feature's error by its own weight (`LatentKit.loss_weights_at`).
pub fn lat_scale_columns(id: u32) void {
    if (id >= params.rows * params.count) {
        return;
    }
    const column: u32 = id % params.count;
    const factor: f32 = b_acts[params.u_off + column];
    b_dacts[params.y_off + id] = b_dacts[params.x_off + id] * factor;
}

/// AN ACTION HELD OVER A SKIP, ONE THREAD PER (row, action number): the action columns of the first `lat_steps` wide
/// blocks - `rows` rows each, `stride` floats apart, the blocks `rows` x `stride` apart from acts `x_off`, the action
/// at column `col` - replaced in every one of them by their mean, summed block by block in order. The recorded
/// actions of a skip's decisions made one held action, which the one-step head chained under and the skip head read
/// (`Resident.trainSkipConsistency`).
pub fn lat_hold_mean_action(id: u32) void {
    if (id >= params.rows * params.count) {
        return;
    }
    const row: u32 = id / params.count;
    const number: u32 = id % params.count;
    const block_floats: u32 = params.rows * params.stride;
    const first_at: u32 = params.x_off + row * params.stride + params.col + number;
    var action_sum: f32 = 0;
    var block: u32 = 0;
    while (block < params.lat_steps) : (block += 1) {
        action_sum += b_acts[first_at + block * block_floats];
    }
    const mean_action: f32 = action_sum / _f32(params.lat_steps);
    block = 0;
    while (block < params.lat_steps) : (block += 1) {
        b_acts[first_at + block * block_floats] = mean_action;
    }
}

/// THE GRADIENT OF A STEP's OUTPUT AT A SHARE, ONE THREAD PER VALUE: `rows` rows of `count` from dacts `x_off` - the
/// gradient of the state the step reached - into dacts `y_off`, times the step's share of its head's output
/// (`lat_step_scale`), and times each feature's spread when the change is predicted in units of the typical change
/// (the statistics at acts `lat_increments_at`, spreads after the `count` means): z' = z + scale x (mean + spread x
/// output), so d output = scale x spread x dz'.
pub fn lat_step_gradient(id: u32) void {
    if (id >= params.rows * params.count) {
        return;
    }
    const column: u32 = id % params.count;
    var factor: f32 = params.lat_step_scale;
    if (params.lat_increments_on != 0) {
        factor *= b_acts[params.lat_increments_at + params.count + column];
    }
    b_dacts[params.y_off + id] = b_dacts[params.x_off + id] * factor;
}

/// The backward join: the gradient that reached a block's z columns (strided, at `dx_off`) added
/// into the state's contiguous gradient (at `dy_off`) - the path by which the loss at later steps
/// reaches earlier states THROUGH the network, beside the residual path `add_block` carries. One
/// thread per (row, feature).
pub fn lat_take(id: u32) void {
    if (id >= params.rows * params.count) {
        return;
    }
    const r: u32 = id / params.count;
    const c: u32 = id % params.count;
    b_dacts[params.dy_off + r * params.count + c] += b_dacts[params.dx_off + r * params.stride + c];
}

// -------- The resident data's layouts --------
//
// Three parties agree on the shapes below: the host packing a record from a CPU fleet's replay
// (robot_latent_kit's `buildStepRecords`), the simulator's kernel packing one on the device (robotgpu's
// `record_rows`), and `lat_gather` reading one. Spelled out once here, in the module the kit and its host
// both import, so a change of layout is one edit here; the device's kernel writes the same arithmetic in its
// own module, and the two sides' records are compared bit for bit.

/// How many numbers a ROOT's WORLD POSE takes in a record and in a table row (`zm.pose_numbers`, as `Pose.numbers`
/// writes them): its position's three, then its rotation's four, the scalar last. The features say how a character
/// stands in its root's own frame and nothing of where that root is; the root target (robot.zig's
/// `root_target_size`, `zm.poseSeenFrom`) needs both the character's root and the reference's, in the world.
pub const lat_root_pose_numbers: u32 = zm.pose_numbers;

/// How many numbers a record's REFERENCE CLOCK takes (robot.zig's `ReferenceClock`): its playhead - its origin's row
/// among every clip's tables, the physics steps played since it, its speed - its placement in the world, and its
/// blend - where the record's reference stood and what it played (`latReferenceOf`).
pub const lat_record_clock_numbers: u32 = robot.ReferenceClock.number_count;

/// Floats in one record of the feature ring: a character's raw (unnormalised) features, the action it
/// took on that step, its reference's clock (`lat_record_clock_numbers`), and its root's world pose
/// (`lat_root_pose_numbers`) - its live floats - then padding up to a multiple of four. A simulator on the
/// device keeps each world's numbers in a block of that length (robotgpu's four-number alignment,
/// `padToVector`), so the rows its kernel writes are copied into the ring whole, one copy for every world.
/// Nothing reads the padding.
///
///     [ features | action | playhead, placement, blend | root position, root rotation | padding ]
pub fn latRecordWidth(features: u32, actions: u32) u32 {
    const live_floats: u32 = features + actions + lat_record_clock_numbers + lat_root_pose_numbers;
    return (live_floats + 3) / 4 * 4;
}

/// Floats in one record of the POSE RING, beside the feature ring where a pose student learns from it - a record for
/// each of the newest records of the feature ring, on a span of its own: a decision's aim as it was taken, its aim
/// without its exploration's noise - `joint_numbers` each - and its limbs' stiffnesses as asked, `stiffness_count` of
/// them (`robot.PoseRecordLayout`; robotgpu's `aimed_pose_commands`, `clean_pose_commands`, `clean_chosen_actions`,
/// packed by its `record_rows`), then padding up to a multiple of four, as the simulator's block is padded.
///
///     [ acted aim | clean aim | clean stiffnesses asked | padding ]
pub fn latPoseRecordWidth(joint_numbers: u32, stiffness_count: u32) u32 {
    const layout: robot.PoseRecordLayout = .{ .joint_numbers = joint_numbers, .limb_count = stiffness_count };
    return (layout.liveFloats() + 3) / 4 * 4;
}

/// Where a record's clock begins - its playhead first: its origin's row, then its steps, then its speed - kept as
/// floats like everything else in the buffer, the integers rounded back when read (exact below 2^24).
pub fn latRecordClock(features: u32, actions: u32) u32 {
    return features + actions;
}

/// Where a record's root pose begins: right after its clock (`lat_root_pose_numbers` of them).
pub fn latRecordRootPose(features: u32, actions: u32) u32 {
    return features + actions + lat_record_clock_numbers;
}

/// THE REFERENCE's FEET in a table row: each foot's contact at the frame - 1 where it is down, 0 where it is not
/// (`robot.referenceFootContacts`), the left's then the right's - then each foot's CONTACT HEIGHT in the row's clip,
/// the height under which an imagined foot counts as down: the foot's floor in its clip plus the rule's margin, the
/// height its own contacts were read against (`robot.ContactFeet`). Zeros for a robot whose task names no feet.
pub const lat_table_contacts: u32 = 4;

/// THE REFERENCE ROOT's MOTION in a table row: its velocity, then its angular velocity, in the world - what a
/// blend's walk moves each motion's root by (`robot.blendedBodyMotion`), the numbers the fleet's and the simulator's
/// reference states hold, so a learner's blend is theirs to the bit.
pub const lat_root_motion_numbers: u32 = 6;

/// Floats in one row of the reference tables: a frame's features, then the servo targets the fleet
/// would aim at for it, then the reference root's world pose (`lat_root_pose_numbers`) and its motion
/// (`lat_root_motion_numbers`), then its two feet's contacts and contact heights (`lat_table_contacts`) -
/// everything a rollout needs about a reference frame, so a window can be built without the clips being on the
/// device at all.
///
///     [ features | servo targets | root position, root rotation | root velocity, root angular velocity |
///       feet down: left, right | heights: left, right ]
pub fn latTableWidth(features: u32, references: u32) u32 {
    return features + references + lat_root_pose_numbers + lat_root_motion_numbers + lat_table_contacts;
}

/// Where a table row's root pose begins: right after its servo targets.
pub fn latTableRootPose(features: u32, references: u32) u32 {
    return features + references;
}

/// Where a table row's root motion - its velocity, then its angular velocity - begins: right after its root pose.
pub fn latTableRootMotion(features: u32, references: u32) u32 {
    return features + references + lat_root_pose_numbers;
}

/// Where a table row's feet - two contacts, then two contact heights - begin: right after its root's motion.
pub fn latTableContacts(features: u32, references: u32) u32 {
    return features + references + lat_root_pose_numbers + lat_root_motion_numbers;
}

/// A RECORD's REFERENCE BETWEEN TWO OF THE TABLES' ROWS: the row of its time among every clip's and the next - the
/// same at no phase - the phase between them and the reference's speed (`latReferenceOf`, robot.zig's `ClipTime`),
/// and where its motion is placed in the world (robot.zig's `ReferencePlacement`): the root's world pose turned and
/// moved, the features, the servo's targets and the feet as the tables hold them - nothing seen from the root moves.
const LatReferenceRows = struct {
    row: u32,
    next_row: u32,
    phase: f32,
    speed: f32,
    placement: robot.ReferencePlacement,

    /// Whether the reference is its row as the tables hold it: no phase, the clips' own speed.
    fn isRow(rows: LatReferenceRows) bool {
        return rows.phase == 0 and rows.speed == 1;
    }
};

/// THE CLOCK OF RECORD `record` (at `b_ring`): its numbers from `latRecordClock` (robot.zig's
/// `ReferenceClock.ofNumbers`).
fn latClockOf(record: u32) robot.ReferenceClock {
    const clock_at: u32 = record + latRecordClock(params.lat_features, params.lat_actions);
    var written: [lat_record_clock_numbers]f32 = undefined;
    var number: u32 = 0;
    while (number < lat_record_clock_numbers) : (number += 1) {
        written[number] = b_ring[clock_at + number];
    }
    const clock: robot.ReferenceClock = .ofNumbers(written);
    return clock;
}

/// The two rows around the time of playhead `head`, whose origin is a row of the tables (robot.zig's
/// `ReferencePlayhead.unheldTime`, on the same integers as the simulator's), its motion placed by `placement`. No
/// clip's end holds it: a record's own time, and a start's horizon, lie inside their clip (`robot_track`'s
/// `Replay.Books.sampleStart`), and a blend's leaving motion inside its own (the fleet's `tryBlend`).
fn latRowsOf(head: robot.ReferencePlayhead, placement: robot.ReferencePlacement) LatReferenceRows {
    const time: robot.ClipTime = head.unheldTime();
    const rows: LatReferenceRows = .{
        .row = time.frame,
        .next_row = time.nextFrame(),
        .phase = time.phase,
        .speed = head.speed,
        .placement = placement,
    };
    return rows;
}

/// Number `index` of a quaternion, by a branch a lane at a time - a vector's lane by a runtime index is no number the
/// device's compiler takes.
fn latQuatNumber(quaternion: Quat, index: u32) f32 {
    if (index == 0) {
        return quaternion[0];
    }
    if (index == 1) {
        return quaternion[1];
    }
    if (index == 2) {
        return quaternion[2];
    }
    return quaternion[3];
}

/// THE NUMBERS OF THE TABLES' ROW BETWEEN TWO (`latTableWidth`'s layout, `rows`), one reader a kind of number - at
/// no phase and the clips' own speed each the row's own number, to the bit; otherwise by its kind's rule: a feature
/// by its kind's (`latTableFeature`), an encoded servo target on the line (`latTableOnTheLine`), a foot's contact the
/// nearer row's and its contact height the row's own (`latTableFoot`); the root's pose whole (`latTableRootAt`). The
/// rules the device's reference keeps (robotgpu's `ReferenceRows`), on the learner's own tables. A reader a kind,
/// where one reader of every kind would carry every kind's arithmetic into each of its readers - a shader inlines
/// every function where it is called.
///
/// Number `column` of the row's FEATURES (`column < f`), by its kind's rule (`robot.interpolateReferenceFeature`: on
/// the line, a velocity's times the speed).
fn latTableFeature(rows: LatReferenceRows, column: u32) f32 {
    const width: u32 = latTableWidth(params.lat_features, params.lat_references);
    const from: f32 = b_acts[params.table_off + rows.row * width + column];
    if (rows.isRow()) {
        return from;
    }
    const to: f32 = b_acts[params.table_off + rows.next_row * width + column];
    const layout: robot.LocalLayout = .of(robot.bodiesOfLocalSize(params.lat_features));
    return robot.interpolateReferenceFeature(layout.kindOf(column), from, to, rows.phase, rows.speed);
}

/// Number `column` of the row, on the line between its two rows - the rule of an encoded servo target.
fn latTableOnTheLine(rows: LatReferenceRows, column: u32) f32 {
    const width: u32 = latTableWidth(params.lat_features, params.lat_references);
    const from: f32 = b_acts[params.table_off + rows.row * width + column];
    if (rows.isRow()) {
        return from;
    }
    const to: f32 = b_acts[params.table_off + rows.next_row * width + column];
    return from + rows.phase * (to - from);
}

/// Foot number `foot_number` of the row (`latTableContacts`'s four): a contact the nearer row's - the first's below
/// half the phase - and a contact height the first row's, a clip's own.
fn latTableFoot(rows: LatReferenceRows, foot_number: u32) f32 {
    const width: u32 = latTableWidth(params.lat_features, params.lat_references);
    const column: u32 = latTableContacts(params.lat_features, params.lat_references) + foot_number;
    const is_contact: bool = foot_number < 2;
    const nearer_row: u32 = if (is_contact and rows.phase >= 0.5) rows.next_row else rows.row;
    return b_acts[params.table_off + nearer_row * width + column];
}

/// Where a record's action begins. (Its features begin at nothing, so they need no name.)
pub fn latRecordAction(features: u32) u32 {
    return features;
}

/// A raw feature normalised as every state and goal a rollout reads is: (raw - mean) / spread, column `column` of
/// the normaliser at acts `norm_off` (`f` means, then `f` spreads). The one definition both gathers use - SuperTrack's
/// training windows (`lat_gather`) and the tracking planner's rows (`plan_gather`) - so a planned rollout sees exactly
/// the numbers a trained one would.
inline fn normalisedFeature(raw: f32, column: u32, f: u32) f32 {
    const mean: f32 = b_acts[params.norm_off + column];
    const spread: f32 = b_acts[params.norm_off + f + column];
    return (raw - mean) / spread;
}

/// THE WINDOWS' STARTING ACTIONS, gathered from the ring beside `lat_gather`: for each window's row, the action given
/// at the decision before its first record - what the action filter blends the window's first decision into and the
/// policy reads as applied before it - or rest, zero, when the window opens its episode, whose first step starts from
/// rest. A push ends a segment, never an episode, so a window starting just after one still reads the record before.
/// One thread per (row, action number) over `rows x lat_actions`. The rows' flags at `x_off` (1: the window continues
/// its episode, the record before it held by the ring), written to `y_off` packed `lat_actions` wide; the starts and
/// the ring as `lat_gather` reads them.
pub fn lat_gather_start_actions(id: u32) void {
    const f: u32 = params.lat_features;
    const a: u32 = params.lat_actions;
    if (id >= params.rows * a) {
        return;
    }
    const row: u32 = id / a;
    const number: u32 = id % a;
    const written_at: u32 = params.y_off + row * a + number;
    const continues: bool = b_acts[params.x_off + row] != 0.0;
    if (!continues) {
        b_acts[written_at] = 0.0;
        return;
    }
    // The row's start: its world and the ring slot of its window's first record, two numbers per start.
    const start_at: u32 = params.starts_off + row * 2;
    const env: u32 = @trunc(b_acts[start_at]);
    const first_slot: u32 = @trunc(b_acts[start_at + 1]);
    // The record before the window's first, a ring step back (the ring wraps); records are slot-major, a world's
    // record after another's within a slot.
    const steps_back: u32 = params.lat_capacity - 1;
    const previous_slot: u32 = (first_slot + steps_back) % params.lat_capacity;
    const record_index: u32 = previous_slot * params.lat_envs + env;
    const record: u32 = params.ring_off + record_index * latRecordWidth(f, a);
    const action_at: u32 = record + latRecordAction(f) + number;
    b_acts[written_at] = b_ring[action_at];
}

/// A POSE STUDENT's EXAMPLES AT ITS OWN STARTS, gathered from the pose ring beside the feature ring, ONE THREAD PER
/// (row, action number) over `rows x lat_actions` (robot_latent_kit's `FlowActor.PoseExamples`). A row's start is a
/// record that continues its episode - its world and its slot in the feature ring at `starts_off`, as
/// `lat_gather_policy_starts` reads them - and at `t_off` two slots of the pose ring (at `u_off`, records of
/// `latPoseRecordWidth`, `robot.PoseRecordLayout`): the record's own, and the record before's. A first slot below
/// zero: the host could draw no record for the row.
///
///     A JOINT's number    the CONDITION is the command applied before the decision: the record before's ACTED aim,
///                         what the decision filter really held. The LABEL is what the student must ASK for the
///                         filter to give, from that command, the decision's CLEAN aim - the teacher's choice
///                         without its exploration's noise: the filter undone at `lat_filter`
///                         (`robot.askedActionNumber`).
///     A LIMB's stiffness  the condition is the stiffness given before - the feature ring's record before's action;
///                         the label the stiffness the teacher asked before its noise, as the pose record holds it.
///
/// The state under the label is the one the exploration reached; the label carries none of the exploration. The
/// conditions are written to `y_off`, the labels to `z_off`, both packed `lat_actions` wide; and by each row's first
/// thread, its weight to `v_off`: 0 for a row no record was drawn for - its condition and label zeros - else 1.
///
/// A RECORD OF THE STUDENT's OWN LANE IS READ BY THE SAME RULE. Its acted aim is the student's decision - the command
/// the filter held, and so the condition of the record after - and its clean aim and clean stiffnesses are its
/// teacher's decision at that state (robotgpu's `studentActsIn`): the label asks for what the filter, from the
/// student's own command before, needs to give the teacher's aim. The state is one the student's errors reached, the
/// label what the teacher does there.
pub fn lat_gather_pose_student(id: u32) void {
    const f: u32 = params.lat_features;
    const a: u32 = params.lat_actions;
    if (id >= params.rows * a) {
        return;
    }
    const row: u32 = id / a;
    const number: u32 = id % a;
    const stiffness_count: u32 = params.lat_stiffness_count;
    const layout: robot.PoseRecordLayout = .{ .joint_numbers = a - stiffness_count, .limb_count = stiffness_count };
    const start_at: u32 = params.starts_off + row * 2;
    const env: u32 = @trunc(b_acts[start_at]);
    const pose_slots_at: u32 = params.t_off + row * 2;
    const pose_slot_number: f32 = b_acts[pose_slots_at];
    const is_drawn: bool = pose_slot_number >= 0;
    const condition_at: u32 = params.y_off + row * a + number;
    const label_at: u32 = params.z_off + row * a + number;
    if (number == 0) {
        b_acts[params.v_off + row] = if (is_drawn) 1.0 else 0.0;
    }
    if (!is_drawn) {
        b_acts[condition_at] = 0;
        b_acts[label_at] = 0;
        return;
    }
    const pose_width: u32 = latPoseRecordWidth(layout.joint_numbers, stiffness_count);
    const pose_slot: u32 = @trunc(pose_slot_number);
    const pose_record: u32 = params.u_off + (pose_slot * params.lat_envs + env) * pose_width;
    if (number < layout.joint_numbers) {
        const pose_slot_before: u32 = @trunc(b_acts[pose_slots_at + 1]);
        const pose_record_before: u32 = params.u_off + (pose_slot_before * params.lat_envs + env) * pose_width;
        const before: f32 = b_ring[pose_record_before + layout.actedAimAt() + number];
        const clean_aim: f32 = b_ring[pose_record + layout.cleanAimAt() + number];
        b_acts[condition_at] = before;
        b_acts[label_at] = robot.askedActionNumber(params.lat_filter, clean_aim, before);
        return;
    }
    // A limb's stiffness: given before, from the feature ring's record before; asked clean, from the pose record.
    const limb: u32 = number - layout.joint_numbers;
    const slot: u32 = @trunc(b_acts[start_at + 1]);
    const slot_before: u32 = (slot + params.lat_capacity - 1) % params.lat_capacity;
    const record_before: u32 = params.ring_off + (slot_before * params.lat_envs + env) * latRecordWidth(f, a);
    b_acts[condition_at] = b_ring[record_before + latRecordAction(f) + number];
    b_acts[label_at] = b_ring[pose_record + layout.cleanStiffnessesAt() + limb];
}

/// A GOAL's COLUMN PAST ITS FEATURES, at acts `at`, in a wide row a gather fills (`lat_gather`, `plan_gather`):
/// the goal is the reference's features, then - a lead past them - the root target's slots (robot.zig's
/// `root_target_size`): where the reference's root is, seen from the character's. A gather knows the reference's
/// root but not the character's, which a rollout moves; it writes zeros, the slots' value when the root target is
/// off, and a rollout that integrates the root fills them.
fn latGoalPastFeatures(at: u32) void {
    b_acts[at] = 0;
}

/// THE WINDOW's RECORD WHERE A GATHER's STEP `step` BEGINS: the step itself, or its schedule's offset
/// (`lat_gather`).
fn latScheduleOffset(step: u32) u32 {
    if (params.lat_schedule_on == 0) {
        return step;
    }
    return @trunc(b_acts[params.lat_schedule_at + step]);
}

/// A pose read from the activations at `at`, its numbers as `Pose.numbers` writes them (`lat_root_pose_numbers`).
fn latPoseAt(at: u32) Pose {
    var written: [lat_root_pose_numbers]f32 = undefined;
    var number: u32 = 0;
    while (number < lat_root_pose_numbers) : (number += 1) {
        written[number] = b_acts[at + number];
    }
    const pose: Pose = .fromNumbers(written);
    return pose;
}

/// A pose read from the replay's records at `at` (`b_ring`), as `latPoseAt` reads one from the activations.
fn latRecordPoseAt(at: u32) Pose {
    var written: [lat_root_pose_numbers]f32 = undefined;
    var number: u32 = 0;
    while (number < lat_root_pose_numbers) : (number += 1) {
        written[number] = b_ring[at + number];
    }
    const pose: Pose = .fromNumbers(written);
    return pose;
}

/// THE ROOT's POSE OF A MOTION between two rows, as its clip holds it, not placed - the two rows' poses read whole
/// (`latPoseAt`), the pose a phase of the way between them by robot.zig's rule (`robot.poseBetween`: the position on
/// the line, the rotation along the arc; the fleet's `clipRootAt` on the same numbers).
fn latTableRootAt(rows: LatReferenceRows) Pose {
    const width: u32 = latTableWidth(params.lat_features, params.lat_references);
    const root_at: u32 = latTableRootPose(params.lat_features, params.lat_references);
    const from: Pose = latPoseAt(params.table_off + rows.row * width + root_at);
    const to: Pose = latPoseAt(params.table_off + rows.next_row * width + root_at);
    const between: Pose = robot.poseBetween(from, to, rows.phase);
    return between;
}

/// THE REFERENCE ROOT's WORLD POSE between two rows (`latTableRootAt`), placed where its motion is
/// (`LatReferenceRows.placement`).
fn latTablePose(rows: LatReferenceRows) Pose {
    const placed: Pose = rows.placement.placePose(latTableRootAt(rows));
    return placed;
}

/// HOW MANY STEPS A GATHERED ROW's CLOCKS COVER (`lat_clocks_off`): the gather's `lat_steps + 1` - its first state's
/// and each later step's - and one more, a decision past a policy's horizon, which its critic reads
/// (`latGatherCriticEnds`).
fn latClockSteps() u32 {
    return params.lat_steps + 2;
}

/// How many numbers a blending step keeps of each body (`lat_reference_bodies`): its position, its rotation, its
/// velocity and its angular velocity in the world - the blended reference's state, from which its features and its
/// root are read.
pub const lat_kept_body_numbers: u32 = 13;

/// Where gathered row `row`'s clock at step `step` is in acts (`lat_clocks_off`).
fn latClockSlotAt(row: u32, step: u32) u32 {
    return params.lat_clocks_off + (row * latClockSteps() + step) * lat_record_clock_numbers;
}

/// THE CLOCK OF GATHERED ROW `row` AT STEP `step`, as the clocks' kernels kept it (`lat_window_clocks`,
/// `lat_start_clocks`).
fn latClockAt(row: u32, step: u32) robot.ReferenceClock {
    const at: u32 = latClockSlotAt(row, step);
    var written: [lat_record_clock_numbers]f32 = undefined;
    var number: u32 = 0;
    while (number < lat_record_clock_numbers) : (number += 1) {
        written[number] = b_acts[at + number];
    }
    const clock: robot.ReferenceClock = .ofNumbers(written);
    return clock;
}

/// A clock into gathered row `row`'s step `step` (`latClockAt`).
fn latStoreClock(row: u32, step: u32, clock: robot.ReferenceClock) void {
    const at: u32 = latClockSlotAt(row, step);
    const written: [lat_record_clock_numbers]f32 = clock.numbers();
    var number: u32 = 0;
    while (number < lat_record_clock_numbers) : (number += 1) {
        b_acts[at + number] = written[number];
    }
}

/// The roots a blend's physics step reads (`robot.BlendStepRoots`) for clock `clock`: each motion's root at its
/// playhead and a step on, between the tables' rows, not placed (`latTableRootAt`).
fn latBlendStepRoots(clock: robot.ReferenceClock) robot.BlendStepRoots {
    const none: robot.ReferencePlacement = .{};
    const leaving_now: LatReferenceRows = latRowsOf(clock.blend.leaving, none);
    const leaving_on: LatReferenceRows = latRowsOf(clock.blend.leaving.ahead(1), none);
    const arriving_now: LatReferenceRows = latRowsOf(clock.head, none);
    const arriving_on: LatReferenceRows = latRowsOf(clock.head.ahead(1), none);
    const roots: robot.BlendStepRoots = .{
        .leaving_from = latTableRootAt(leaving_now),
        .leaving_to = latTableRootAt(leaving_on),
        .arriving_from = latTableRootAt(arriving_now),
        .arriving_to = latTableRootAt(arriving_on),
    };
    return roots;
}

/// A CLOCK `steps` PHYSICS STEPS ON - the reference carried as the fleet would carry it with no new event: through a
/// blend step by step (`robot.ReferenceClock.blendStepped`, on the tables' roots), its trajectory frame stepped and,
/// where it ends, the arriving motion placed; past it - or outside one - its playhead alone, at once.
fn latClockCarried(clock: robot.ReferenceClock, steps: u32) robot.ReferenceClock {
    var carried: robot.ReferenceClock = clock;
    var step: u32 = 0;
    while (step < steps) : (step += 1) {
        if (!carried.blend.isBlending()) {
            carried.head = carried.head.ahead(steps - step);
            return carried;
        }
        const roots: robot.BlendStepRoots = latBlendStepRoots(carried);
        carried = carried.blendStepped(roots, params.lat_step_seconds);
    }
    return carried;
}

/// Where a window's record at `step_offset` records past its first is in the ring: the window's character and first
/// slot from acts `starts_off` (two floats a row, holding integers), the ring step-major and wrapping.
fn latWindowRecord(row: u32, step_offset: u32) u32 {
    const env: u32 = @trunc(b_acts[params.starts_off + row * 2]);
    const first_slot: u32 = @trunc(b_acts[params.starts_off + row * 2 + 1]);
    const slot: u32 = (first_slot + step_offset) % params.lat_capacity;
    const record_width: u32 = latRecordWidth(params.lat_features, params.lat_actions);
    return params.ring_off + (slot * params.lat_envs + env) * record_width;
}

/// THE WINDOWS' CLOCKS, before their gather (`lat_gather`): window `row`'s step k the clock of its record at step k
/// - on a schedule of skips its record `offset(k)` (`latScheduleOffset`) - into the clocks' block (`latClockAt`): what
/// the fleet's reference stood at there, read as it was. One thread per (row, step) over `rows x latClockSteps()`; the
/// step past the last is a policy's alone, here no clock.
pub fn lat_window_clocks(id: u32) void {
    const clock_steps: u32 = latClockSteps();
    if (id >= params.rows * clock_steps) {
        return;
    }
    const step: u32 = id % clock_steps;
    const row: u32 = id / clock_steps;
    if (step > params.lat_steps) {
        latStoreClock(row, step, .{});
        return;
    }
    const record: u32 = latWindowRecord(row, latScheduleOffset(step));
    latStoreClock(row, step, latClockOf(record));
}

/// THE POLICY's STARTS' CLOCKS, before their gather (`lat_gather_policy_starts`): start `row`'s clock carried to each
/// step - step k `offset(k)` decisions of physics steps on (`lat_decision_frames`, `latScheduleOffset`), and under the
/// reward's critic the step past the last a decision past the horizon (`latGatherCriticEnds`) - as the fleet would
/// carry it with no new event (`latClockCarried`): a blend under way at the start goes on through the horizon, its
/// trajectory frame stepped on the tables' roots, the arriving motion placed where it ends. Where the start's records
/// run on unbroken, each step's clock is the record's there, to the bit. One thread per (row, step) over
/// `rows x latClockSteps()`, the start's record from acts `starts_off` as the gather reads it.
pub fn lat_start_clocks(id: u32) void {
    const clock_steps: u32 = latClockSteps();
    if (id >= params.rows * clock_steps) {
        return;
    }
    const step: u32 = id % clock_steps;
    const row: u32 = id / clock_steps;
    const steps: u32 = params.lat_steps;
    const past_horizon: bool = step > steps;
    if (past_horizon and params.lat_critic_last_goal_off == 0) {
        latStoreClock(row, step, .{});
        return;
    }
    const decisions: u32 = if (past_horizon) latScheduleOffset(steps) + 1 else latScheduleOffset(step);
    const start_record: u32 = latWindowRecord(row, 0);
    const steps_ahead: u32 = decisions * params.lat_decision_frames;
    const carried: robot.ReferenceClock = latClockCarried(latClockOf(start_record), steps_ahead);
    latStoreClock(row, step, carried);
}

/// Three numbers of a motion's features from `first`, between its two rows (`latTableFeature`), as a vector.
fn latTableFeatureVector(rows: LatReferenceRows, first: u32) Vec {
    const x: f32 = latTableFeature(rows, first);
    const y: f32 = latTableFeature(rows, first + 1);
    const z: f32 = latTableFeature(rows, first + 2);
    return vec(x, y, z);
}

/// A BLEND's TWO MOTIONS AS THE TABLES HOLD THEM (`robot.blendedBodyMotion`'s `Motions`): each motion's features
/// between the two rows around its time (`latTableFeature`), the model's parents from acts (`lat_parents_off`) - the
/// fleet's `FeatureMotions` and the simulator's `DeviceMotions` on the same numbers.
const LatTableMotions = struct {
    root: u32,
    leaving: LatReferenceRows,
    arriving: LatReferenceRows,

    /// The body in its motion's root frame, as its features hold it (`robot.featureMotion`).
    pub fn localMotion(
        motions: LatTableMotions,
        side: robot.BlendSide,
        body: u32,
    ) robot.MovingPose {
        const rows: LatReferenceRows = if (side == .leaving) motions.leaving else motions.arriving;
        const layout: robot.LocalLayout = .of(robot.bodiesOfLocalSize(params.lat_features));
        const index: u32 = body - 1;
        const position: Vec = latTableFeatureVector(rows, 3 * index);
        var axes: [6]f32 = undefined;
        var axis_number: u32 = 0;
        while (axis_number < 6) : (axis_number += 1) {
            axes[axis_number] = latTableFeature(rows, layout.rotations_at + 6 * index + axis_number);
        }
        const velocity: Vec = latTableFeatureVector(rows, layout.velocities_at + 3 * index);
        const angular: Vec = latTableFeatureVector(rows, layout.angular_at + 3 * index);
        return robot.featureMotion(position, axes, velocity, angular);
    }

    /// The body's parent in the tree, a float holding an integer.
    pub fn parentOf(motions: LatTableMotions, body: u32) u32 {
        _ = motions;
        const parent: u32 = @trunc(b_acts[params.lat_parents_off + body]);
        return parent;
    }
};

/// Three numbers of a table row from acts `at`, as a vector.
fn latVectorAt(at: u32) Vec {
    return vec(b_acts[at], b_acts[at + 1], b_acts[at + 2]);
}

/// THE ROOT OF A MOTION between two rows as a blend moves it (`robot.blendedBodyMotion`), not placed: its pose
/// (`latTableRootAt`), and its velocity and angular velocity in the world (`latTableRootMotion`) by their rule
/// (`robot.interpolateReferenceVector`: on the line, times the speed) - the simulator's `motionRoot` on the same
/// numbers.
fn latTableMovingRoot(rows: LatReferenceRows) robot.MovingPose {
    const width: u32 = latTableWidth(params.lat_features, params.lat_references);
    const motion_at: u32 = latTableRootMotion(params.lat_features, params.lat_references);
    const from_at: u32 = params.table_off + rows.row * width + motion_at;
    const to_at: u32 = params.table_off + rows.next_row * width + motion_at;
    const from_velocity: Vec = latVectorAt(from_at);
    const to_velocity: Vec = latVectorAt(to_at);
    const from_angular: Vec = latVectorAt(from_at + 3);
    const to_angular: Vec = latVectorAt(to_at + 3);
    const phase: f32 = rows.phase;
    const velocity: Vec = robot.interpolateReferenceVector(.velocity, from_velocity, to_velocity, phase, rows.speed);
    const angular: Vec = robot.interpolateReferenceVector(.angular, from_angular, to_angular, phase, rows.speed);
    const root: robot.MovingPose = .{ .pose = latTableRootAt(rows), .velocity = velocity, .angular = angular };
    return root;
}

/// Where gathered row `row`'s step `step` keeps body `body` (`lat_reference_bodies`, `lat_kept_bodies_off`).
fn latKeptAt(row: u32, step: u32, body: u32) u32 {
    const bodies: u32 = robot.bodiesOfLocalSize(params.lat_features);
    const in_block: u32 = (row * latClockSteps() + step) * bodies + body;
    return params.lat_kept_bodies_off + in_block * lat_kept_body_numbers;
}

/// A body kept at acts `at` (`lat_kept_body_numbers`): its position, its rotation, its velocity, its angular velocity.
fn latKeepBody(at: u32, body: robot.MovingPose) void {
    const numbers: [lat_kept_body_numbers]f32 = .{
        body.pose.pos[0],
        body.pose.pos[1],
        body.pose.pos[2],
        body.pose.rot[0],
        body.pose.rot[1],
        body.pose.rot[2],
        body.pose.rot[3],
        body.velocity[0],
        body.velocity[1],
        body.velocity[2],
        body.angular[0],
        body.angular[1],
        body.angular[2],
    };
    var number: u32 = 0;
    while (number < lat_kept_body_numbers) : (number += 1) {
        b_acts[at + number] = numbers[number];
    }
}

/// A body back from acts `at` (`latKeepBody`).
fn latKeptBody(at: u32) robot.MovingPose {
    const position: Vec = latVectorAt(at);
    const rotation: Quat = .{ b_acts[at + 3], b_acts[at + 4], b_acts[at + 5], b_acts[at + 6] };
    const body: robot.MovingPose = .{
        .pose = .{ .pos = position, .rot = rotation },
        .velocity = latVectorAt(at + 7),
        .angular = latVectorAt(at + 10),
    };
    return body;
}

/// THE REFERENCE A GATHER READS AT ONE (row, step), from its clock: outside a blend the motion its playhead plays,
/// between two rows and placed (`rows`); where a blend begins - none of it done - the motion it leaves, as plainly;
/// through one, both motions' rows, the blend's weight where it stands, and the (row, step) its bodies were kept at
/// (`lat_reference_bodies`). Every reader below takes its numbers from it - the simulator's `DeviceReference`, read
/// from the tables.
const LatReference = struct {
    rows: LatReferenceRows,
    is_blending: bool = false,
    leaving: LatReferenceRows,
    weight: f32 = 1,
    row: u32 = 0,
    step: u32 = 0,
};

/// The reference of clock `clock` (`LatReference`), kept - through a blend - at gathered row `row`'s step `step`.
fn latReferenceOfClock(clock: robot.ReferenceClock, row: u32, step: u32) LatReference {
    const arriving: LatReferenceRows = latRowsOf(clock.head, clock.placement);
    var reference: LatReference = .{ .rows = arriving, .leaving = arriving, .row = row, .step = step };
    if (!clock.blend.isBlending()) {
        return reference;
    }
    const leaving: LatReferenceRows = latRowsOf(clock.blend.leaving, clock.placement);
    const progress: robot.BlendProgress = clock.blend.progressAt(clock.head.steps, params.lat_step_seconds);
    if (progress.done == 0) {
        reference.rows = leaving;
        return reference;
    }
    reference.is_blending = true;
    reference.leaving = leaving;
    reference.weight = progress.weightIn(0);
    return reference;
}

/// The reference gathered row `row` reads at step `step` (`latClockAt`, `latReferenceOfClock`).
fn latReferenceAt(row: u32, step: u32) LatReference {
    return latReferenceOfClock(latClockAt(row, step), row, step);
}

/// THE BLENDED REFERENCE's BODIES OF A GATHER, one thread per (row, step, body) over `rows x latClockSteps() x
/// bodies`, after the clocks' kernel and before the gather: where the step's clock blends (`latReferenceAt`), the body
/// walked joint by joint from the two motions' features (`robot.blendedBodyMotion` over `LatTableMotions`, each
/// motion's root from the tables, `latTableMovingRoot`), on the blend's trajectory frame, and kept (`latKeepBody`) -
/// the gather reads every feature and the root from them (`latReferenceFeature`, `latReferencePose`). A walk over the
/// tree is this kernel's, once an invocation, rather than every reader's. A step outside a blend, or where one begins,
/// is left alone: its readers read its rows.
pub fn lat_reference_bodies(id: u32) void {
    const bodies: u32 = robot.bodiesOfLocalSize(params.lat_features);
    const clock_steps: u32 = latClockSteps();
    if (id >= params.rows * clock_steps * bodies) {
        return;
    }
    const body: u32 = id % bodies;
    const step: u32 = (id / bodies) % clock_steps;
    const row: u32 = id / (bodies * clock_steps);
    if (body == 0) {
        return;
    }
    const clock: robot.ReferenceClock = latClockAt(row, step);
    const reference: LatReference = latReferenceOfClock(clock, row, step);
    if (!reference.is_blending) {
        return;
    }
    const motions: LatTableMotions = .{
        .root = params.lat_root_body,
        .leaving = reference.leaving,
        .arriving = reference.rows,
    };
    const leaving_root: robot.MovingPose = latTableMovingRoot(reference.leaving);
    const arriving_root: robot.MovingPose = latTableMovingRoot(reference.rows);
    const progress: robot.BlendProgress = clock.blend.progressAt(clock.head.steps, params.lat_step_seconds);
    const trajectory: Pose = clock.blend.trajectory.floorPose();
    const blended: robot.MovingPose = robot.blendedBodyMotion(
        LatTableMotions,
        motions,
        trajectory,
        leaving_root,
        arriving_root,
        body,
        progress,
    );
    latKeepBody(latKeptAt(row, step, body), blended);
}

/// FEATURE `column` OF THE REFERENCE (`LatReference`): outside a blend between its rows (`latTableFeature`); through
/// one, its kept bodies seen from its kept root as `local` sees any state's (`robot.localBody`, the simulator's
/// `writeReferenceFeatures`), the world's up turned into the root's frame.
fn latReferenceFeature(reference: LatReference, column: u32) f32 {
    if (!reference.is_blending) {
        return latTableFeature(reference.rows, column);
    }
    const layout: robot.LocalLayout = .of(robot.bodiesOfLocalSize(params.lat_features));
    const place: robot.LocalFeaturePlace = layout.placeOf(column);
    const root_at: u32 = latKeptAt(reference.row, reference.step, params.lat_root_body);
    const root: robot.MovingPose = latKeptBody(root_at);
    const to_local: Quat = conjugate(root.pose.rot);
    if (place.kind == .up) {
        const up: Vec = rotate(to_local, vec(0, 0, 1));
        return latQuatNumber(up, place.lane);
    }
    const body: robot.MovingPose = latKeptBody(latKeptAt(reference.row, reference.step, place.body));
    const seen: robot.LocalBody = robot.localBody(
        to_local,
        root.pose.pos,
        body.pose.pos,
        body.pose.rot,
        body.velocity,
        body.angular,
    );
    return seen.number(place.kind, place.lane);
}

/// SERVO TARGET `column` OF THE REFERENCE (`f` to `f + r`): outside a blend between its rows (`latTableOnTheLine`);
/// through one, a weight of the way from the leaving motion's to the arriving motion's, on the line - the rule
/// between two rows, at the blend's weight. The simulator's servo blends the joints' coordinates themselves
/// (`robot.interpolatePose`, a ball along its arc); the encoded targets on the line are the world model's input as
/// the tables give it, read alike for every window and every start.
fn latReferenceTarget(reference: LatReference, column: u32) f32 {
    const arriving: f32 = latTableOnTheLine(reference.rows, column);
    if (!reference.is_blending) {
        return arriving;
    }
    const leaving: f32 = latTableOnTheLine(reference.leaving, column);
    return leaving + reference.weight * (arriving - leaving);
}

/// FOOT NUMBER `foot_number` OF THE REFERENCE (`latTableContacts`'s four): outside a blend between its rows; through
/// one, the nearer motion's - the leaving one's below half the weight, the arriving one's from it - as between two
/// rows the nearer row's contact.
fn latReferenceFoot(reference: LatReference, foot_number: u32) f32 {
    const leaving_is_nearer: bool = reference.is_blending and reference.weight < 0.5;
    const nearer: LatReferenceRows = if (leaving_is_nearer) reference.leaving else reference.rows;
    return latTableFoot(nearer, foot_number);
}

/// THE REFERENCE ROOT's WORLD POSE: outside a blend between its rows, placed (`latTablePose`); through one, its kept
/// root - on the blend's trajectory frame, which carries its placement.
fn latReferencePose(reference: LatReference) Pose {
    if (!reference.is_blending) {
        return latTablePose(reference.rows);
    }
    const root_at: u32 = latKeptAt(reference.row, reference.step, params.lat_root_body);
    return latKeptBody(root_at).pose;
}

/// Number `number` of the reference root's world pose (`latReferencePose`).
fn latReferencePoseNumber(reference: LatReference, number: u32) f32 {
    const pose_numbers: [lat_root_pose_numbers]f32 = latReferencePose(reference).numbers();
    return pose_numbers[number];
}

/// THE ROOT's BLOCKS (`lat_root_blocks`), number `number` of a pose, by one of a goal column's threads: at step 0 the
/// window's first root, from its first record (`latRecordRootPose`) - where the imagined root starts; at step k >= 1
/// the second block's root, [k - 1]: for a policy's window the reference's root at wide row k - 1's goal
/// (`goal`, `latReferencePose`) - where that row's root target aims, what the policy's rollout is judged
/// against; for a window of records (`recorded`) the root at step k's record - where the character went, what the
/// world model's rollout over the window's recorded actions is judged against (`LatentKit.recordWorldModelInReward`).
/// Each block [step][row][pose].
fn latGatherRootPose(
    step: u32,
    row: u32,
    number: u32,
    record: u32,
    goal: LatReference,
    recorded: bool,
) void {
    const f: u32 = params.lat_features;
    const a: u32 = params.lat_actions;
    const in_block: u32 = row * lat_root_pose_numbers + number;
    if (step == 0) {
        b_acts[params.lat_roots_off + in_block] = b_ring[record + latRecordRootPose(f, a) + number];
        return;
    }
    const block_floats: u32 = params.rows * lat_root_pose_numbers;
    const goal_root_at: u32 = params.lat_goal_roots_off + (step - 1) * block_floats + in_block;
    if (recorded) {
        b_acts[goal_root_at] = b_ring[record + latRecordRootPose(f, a) + number];
        return;
    }
    b_acts[goal_root_at] = latReferencePoseNumber(goal, number);
}

/// THE FIRST ROW's ROOT TARGET, its number `number`: where the reference's root at the first row's goal is, seen from
/// the window's first root (`zm.poseSeenFrom`) - the root as its first record holds it, the goal's at the record
/// after (`goal`, `latReferencePose`): both recorded, so exact, where every later row's target is imagined. Each
/// slot's thread computes the whole target and keeps its own number.
fn latFirstRootTarget(number: u32, first_record: u32, goal: LatReference) f32 {
    const a: u32 = params.lat_actions;
    const root: Pose = latRecordPoseAt(first_record + latRecordRootPose(params.lat_features, a));
    const goal_root: Pose = latReferencePose(goal);
    const target: [pose_seen_numbers]f32 = poseSeenFrom(root, goal_root);
    return target[number];
}

/// THE GOAL's REFERENCE FEET, where the reward charges its contact term (`lat_contacts_off`): each foot's contact - 1
/// where the reference has it down at the goal's frame, 0 where it has it up - and its contact height in the goal's
/// clip, from the goal's reference (`latReferenceFoot`) into [step - 1][row][`lat_table_contacts`] - written by the
/// threads of the goal's four columns after the root pose's, so the goal must be that wide (the host checks). Both
/// gathers' (`lat_gather`, `lat_gather_policy_starts`): they read the same reference, so a window and a policy's
/// start over the same records charge the same contacts against the same heights.
fn latGatherReferenceContact(
    step: u32,
    row: u32,
    column: u32,
    goal: LatReference,
) void {
    const charges_contact: bool = params.lat_contacts_off != 0;
    const last_contact_column: u32 = lat_root_pose_numbers + lat_table_contacts;
    const is_contact_column: bool = column >= lat_root_pose_numbers and column < last_contact_column;
    if (!charges_contact or step == 0 or !is_contact_column) {
        return;
    }
    const foot_number: u32 = column - lat_root_pose_numbers;
    const state_in_block: u32 = (step - 1) * params.rows + row;
    const contact_at: u32 = params.lat_contacts_off + state_in_block * lat_table_contacts + foot_number;
    b_acts[contact_at] = latReferenceFoot(goal, foot_number);
}

/// A batch of training windows, assembled on the GPU from what is resident there: the feature ring
/// (a record per character per step: raw features, action, the reference's clock), the reference tables (a row
/// per clip frame: raw goal features, encoded targets) and the normaliser (means, then spreads). Wherever a rule
/// below reads "the table row" of a record, it reads the reference at the record's clock, as the clocks' kernels kept
/// it before this one (`lat_window_clocks`, `lat_reference_bodies`; `latReferenceAt`): between the two rows around
/// the record's time - the row itself at the clips' own speed - or, through a blend, the blended reference.
/// Per window, the host uploads only where it starts: the character, and its first record's slot -
/// two floats, holding integers (exact below 2^24).
///
/// One thread per number written, over `rows x (steps + 1) x width`, a thread (row, k, column):
///   * state columns - step 0 writes the window's first state into the first wide row; step k >= 1
///     writes the state the simulator reached after k steps, into target block k. Both normalised
///     as `(x - mean) / spread`: the CPU normaliser's operations, in its order, so the two agree
///     bit for bit.
///   * reference columns (k < steps) - copied from the table row of step k's frame. A table row is
///     [goal | encoded targets] and a wide row [state | reference | action], so the reference sits
///     at the SAME offset in both and one index serves.
///   * action columns (k < steps) - copied from step k's record.
///   * goal columns (k >= 1, the first `lat_lead`) - the reference's features at step k's record's frame, into
///     wide row k - 1 and goal block k - 1; past the features, the root target's slots: zeros, or with the root
///     target on (`lat_root_target`) the first row's exact target (`latFirstRootTarget`).
///   * THE ROOT's BLOCKS, with the root imagined (`lat_root_blocks`) - the first `lat_root_pose_numbers` goal columns'
///     threads of every step (`latGatherRootPose`): step 0 the window's first root, step k >= 1 the root at step k's
///     record - a window of records is judged against where the character went.
///   * THE GOALS' REFERENCE CONTACTS, with the reward's contact term charged (`lat_contacts_off`) - the next two goal
///     columns' threads of each step k >= 1 (`latGatherReferenceContact`): each foot's, from step k's table row.
/// The wide rows' state columns for k >= 1 are left alone: the rollout fills them - and with the root target on, the
/// slots of rows 1 and on, from the root it imagines.
///
/// A SCHEDULE OF SKIPS (`lat_schedule_on`): step k then begins at the window's record `offset(k)` - read at acts
/// `lat_schedule_at` + k, a float holding an integer, `offset(0)` 0 and one entry past the last step - rather than at
/// record k. Every rule above holds with `offset` in place of the step: a target is the state at the record its jump
/// ends on, a reference the frame the servo aimed at during the jump's last decision, a goal that frame's features;
/// and an ACTION column holds the MEAN of the actions given over the jump's records - the action a skip head reads.
pub fn lat_gather(id: u32) void {
    const f: u32 = params.lat_features;
    const r: u32 = params.lat_references;
    const a: u32 = params.lat_actions;
    const lead: u32 = params.lat_lead;
    // The wide row's stride: the goal columns (if any), then the world model's slice.
    const width: u32 = lead + f + r + a;
    const steps: u32 = params.lat_steps;
    if (id >= params.rows * (steps + 1) * width) {
        return;
    }
    // Unpack the thread: `column` of a wide row, `step` 0..steps (one more than the rollout's steps
    // - step `steps` exists only to write the last target and goal), `row` the window.
    const column: u32 = id % width;
    const step: u32 = (id / width) % (steps + 1);
    const row: u32 = id / (width * (steps + 1));
    // The two integers each window travels as, and the table row a record holds, are stored as
    // floats (the buffer holds nothing else) - exact below 2^24 - and `@trunc` makes them integers.
    const env: u32 = @trunc(b_acts[params.starts_off + row * 2]);
    const first_slot: u32 = @trunc(b_acts[params.starts_off + row * 2 + 1]);
    // The ring is step-major: slot s holds every character's record for one replay index, side by
    // side, so a character's consecutive records are `envs` records apart - and the ring wraps.
    const step_offset: u32 = latScheduleOffset(step);
    const slot: u32 = (first_slot + step_offset) % params.lat_capacity;
    const record_width: u32 = latRecordWidth(f, a);
    const record: u32 = params.ring_off + (slot * params.lat_envs + env) * record_width;
    // The reference where this record's clock stood: the goal step - 1 was going to, this step's servo targets.
    const reference: LatReference = latReferenceAt(row, step);
    if (column < lead) {
        // The root's blocks, with the root imagined: a pose's numbers, by the goal's first threads.
        const writes_root: bool = params.lat_root_blocks != 0 and column < lat_root_pose_numbers;
        if (writes_root) {
            const recorded: bool = true;
            latGatherRootPose(step, row, column, record, reference, recorded);
        }
        latGatherReferenceContact(step, row, column, reference);
        // GOAL columns: the reference where step `step - 1` was GOING - this record's frame - normalised
        // like every state. It is the policy's input at step - 1 (SuperTrack's Local(K_{i+1})), and the
        // tracking target for the state that step produced. Past the features, up to the lead, the
        // root target's slots (robot.zig's `root_target_size`).
        if (step == 0) {
            return;
        }
        const goal_at: u32 = params.blocks_off + ((step - 1) * params.rows + row) * width + column;
        if (column >= f) {
            // The first row's slots hold its exact root target, with the root target on - from the window's first
            // record, read where it is, not from the root block step 0's threads write in the same dispatch. Every
            // other row's are zeros here (`latGoalPastFeatures`): the rollout's to fill.
            const first_row_target: bool = params.lat_root_target != 0 and step == 1;
            if (!first_row_target) {
                latGoalPastFeatures(goal_at);
                return;
            }
            const first_slot_in_ring: u32 = first_slot % params.lat_capacity;
            const first_record: u32 = params.ring_off + (first_slot_in_ring * params.lat_envs + env) * record_width;
            b_acts[goal_at] = latFirstRootTarget(column - f, first_record, reference);
            return;
        }
        const raw_goal: f32 = latReferenceFeature(reference, column);
        const goal: f32 = normalisedFeature(raw_goal, column, f);
        b_acts[goal_at] = goal;
        b_acts[params.goals_off + ((step - 1) * params.rows + row) * f + column] = goal;
        return;
    }
    // The world model's slice: `c` counts from its first column.
    const c: u32 = column - lead;
    if (c < f) {
        // STATE columns: step 0's state is the rollout's starting point (the first wide row); every
        // later step's state is a TARGET - what the simulator reached, which the rollout's prediction
        // is scored against. The later rows' state columns are the rollout's to fill, with its own
        // predictions: the whole point of training through rollouts.
        const value: f32 = normalisedFeature(b_ring[record + c], c, f);
        if (step == 0) {
            b_acts[params.blocks_off + row * width + lead + c] = value;
        } else {
            b_acts[params.targets_off + ((step - 1) * params.rows + row) * f + c] = value;
        }
    } else if (c < f + r) {
        // REFERENCE columns: the encoded targets the servo aimed at during step `step - 1` - this
        // record's frame, the one that step was driving toward. A table row is [goal | encoded
        // targets] and the slice [state | reference | action], so they sit at the same offset `c`.
        if (step > 0) {
            const block: u32 = params.blocks_off + ((step - 1) * params.rows + row) * width + lead;
            b_acts[block + c] = latReferenceTarget(reference, c);
        }
    } else if (step < steps) {
        // ACTION columns: the action this record's step took - or, over a jump of a schedule, the mean of the
        // actions its records took, in the records' order.
        const block: u32 = params.blocks_off + (step * params.rows + row) * width + lead;
        const number: u32 = c - f - r;
        const skip: u32 = latScheduleOffset(step + 1) - step_offset;
        if (skip == 1) {
            b_acts[block + c] = b_ring[record + latRecordAction(f) + number];
            return;
        }
        var action_sum: f32 = 0;
        var taken: u32 = 0;
        while (taken < skip) : (taken += 1) {
            const taken_slot: u32 = (first_slot + step_offset + taken) % params.lat_capacity;
            const taken_record: u32 = params.ring_off + (taken_slot * params.lat_envs + env) * record_width;
            action_sum += b_ring[taken_record + latRecordAction(f) + number];
        }
        b_acts[block + c] = action_sum / _f32(skip);
    }
}

/// THE CRITIC's TWO ENDS OF A POLICY's ROLLOUT (`lat_critic_inputs`): the two references the critic reads that the
/// rollout's own blocks do not hold, written by the goal columns' threads of the policy's starts' gather from the
/// start's clocks (`lat_start_clocks`) - step 0's, and the one past the last step, a decision past the horizon.
///
///     step 0      the reference at the start's own frame - the frame the start's tracking is read against: its
///                 features, normalised, into `lat_critic_start_reference_off` [row][f], and its root pose into
///                 `lat_critic_start_root_off` [row][pose]
///     step H      the reference a decision past the last state's frame - the last state's goal, as every earlier
///                 state's is the reference a decision on: its features, normalised, into `lat_critic_last_goal_off`
///                 [row][f]
///
/// The row a decision past the horizon must lie in the start's clip: the starts' drawer leaves the decision
/// (robot_track_resident's `Resident.policyStartDecisions`). Every step is one decision under the reward, so a
/// decision past the last state's frame is `lat_decision_frames` physics steps past its own. An offset of 0: not
/// written.
fn latGatherCriticEnds(step: u32, row: u32, column: u32) void {
    const is_an_end: bool = step == 0 or step == params.lat_steps;
    if (!is_an_end) {
        return;
    }
    const f: u32 = params.lat_features;
    if (step == 0) {
        const start: LatReference = latReferenceAt(row, 0);
        const writes_start_feature: bool = params.lat_critic_start_reference_off != 0 and column < f;
        if (writes_start_feature) {
            const raw: f32 = latReferenceFeature(start, column);
            b_acts[params.lat_critic_start_reference_off + row * f + column] = normalisedFeature(raw, column, f);
        }
        const writes_start_root: bool = params.lat_critic_start_root_off != 0 and column < lat_root_pose_numbers;
        if (writes_start_root) {
            const root_number: f32 = latReferencePoseNumber(start, column);
            b_acts[params.lat_critic_start_root_off + row * lat_root_pose_numbers + column] = root_number;
        }
        return;
    }
    const writes_last_goal: bool = params.lat_critic_last_goal_off != 0 and column < f;
    if (!writes_last_goal) {
        return;
    }
    const past_horizon: LatReference = latReferenceAt(row, params.lat_steps + 1);
    const raw_goal: f32 = latReferenceFeature(past_horizon, column);
    b_acts[params.lat_critic_last_goal_off + row * f + column] = normalisedFeature(raw_goal, column, f);
}

/// THE POLICY's STARTS, assembled on the GPU (`Resident.drawPolicyStarts`): one record a start - its state the
/// rollout's first - and every later step's goal, reference and goal root from the clip's tables, not from records:
/// the rollout's states are imagined, so nothing recorded after the start is read, and a start a decision before a
/// fall is a start. Step k's reference is the start record's clock k decisions of physics steps on
/// (`lat_decision_frames`, the fleet's `decide_every`) - on a schedule of skips, `offset(k)` decisions
/// (`latScheduleOffset`) - as the clocks' kernels carried and kept it before this one (`lat_start_clocks`,
/// `lat_reference_bodies`; `latReferenceAt`): a blend under way at the start goes on through the horizon. Its rows stay
/// inside the start's clip: the host draws only starts a horizon of their clip follows at the fastest speed, and a
/// decision more under
/// the reward's critic (`robot_track.Replay.Books.sampleStart`, `Resident.policyStartDecisions`,
/// `robot.framesReadAhead`). Over `rows x (steps + 1) x width` threads as `lat_gather`, the same columns written the
/// same way:
///   * state columns - step 0 only: the start's state into the first wide row. No targets: nothing to score the
///     imagined states against but the goals.
///   * reference columns (k >= 1) - from table row k into wide row k - 1.
///   * goal columns (k >= 1) - the features of table row k into wide row k - 1 and goal block k - 1; past them the root
///     target's slots, the first row's exact target with the root target on (`latFirstRootTarget`).
///   * the root's blocks, with the root target on (`latGatherRootPose`): step 0 the start record's root, step k the
///     root of table row k.
///   * the goals' reference contacts, with the contact term charged (`latGatherReferenceContact`): table row k's.
///   * the critic's two ends, under the reward's critic (`latGatherCriticEnds`): step 0's goal columns the start's own
///     reference and its root, the last step's the reference a decision past the horizon.
///   * action columns - none: the policy writes each decision's action as it acts.
/// On a start whose horizon of records continues unbroken, every column written is the window gather's to the bit -
/// the same table rows, read by the same arithmetic. The action given before decision 0 is
/// `lat_gather_start_actions`'s, from the record before the start.
pub fn lat_gather_policy_starts(id: u32) void {
    const f: u32 = params.lat_features;
    const r: u32 = params.lat_references;
    const a: u32 = params.lat_actions;
    const lead: u32 = params.lat_lead;
    const width: u32 = lead + f + r + a;
    const steps: u32 = params.lat_steps;
    if (id >= params.rows * (steps + 1) * width) {
        return;
    }
    const column: u32 = id % width;
    const step: u32 = (id / width) % (steps + 1);
    const row: u32 = id / (width * (steps + 1));
    const env: u32 = @trunc(b_acts[params.starts_off + row * 2]);
    const start_slot: u32 = @trunc(b_acts[params.starts_off + row * 2 + 1]);
    const record_width: u32 = latRecordWidth(f, a);
    const slot_in_ring: u32 = start_slot % params.lat_capacity;
    const start_record: u32 = params.ring_off + (slot_in_ring * params.lat_envs + env) * record_width;
    // Step k's reference: the start's clock k decisions on (on a schedule, offset(k)) - the same clock as the record k
    // decisions after it, where its horizon of records runs unbroken.
    const reference: LatReference = latReferenceAt(row, step);
    if (column < lead) {
        const writes_root: bool = params.lat_root_blocks != 0 and column < lat_root_pose_numbers;
        if (writes_root) {
            const recorded: bool = false;
            latGatherRootPose(step, row, column, start_record, reference, recorded);
        }
        latGatherReferenceContact(step, row, column, reference);
        latGatherCriticEnds(step, row, column);
        if (step == 0) {
            return;
        }
        const goal_at: u32 = params.blocks_off + ((step - 1) * params.rows + row) * width + column;
        if (column >= f) {
            const first_row_target: bool = params.lat_root_target != 0 and step == 1;
            if (!first_row_target) {
                latGoalPastFeatures(goal_at);
                return;
            }
            b_acts[goal_at] = latFirstRootTarget(column - f, start_record, reference);
            return;
        }
        const raw_goal: f32 = latReferenceFeature(reference, column);
        const goal: f32 = normalisedFeature(raw_goal, column, f);
        b_acts[goal_at] = goal;
        b_acts[params.goals_off + ((step - 1) * params.rows + row) * f + column] = goal;
        return;
    }
    const c: u32 = column - lead;
    if (c < f) {
        if (step == 0) {
            const value: f32 = normalisedFeature(b_ring[start_record + c], c, f);
            b_acts[params.blocks_off + row * width + lead + c] = value;
        }
        return;
    }
    if (c < f + r and step > 0) {
        const block: u32 = params.blocks_off + ((step - 1) * params.rows + row) * width + lead;
        b_acts[block + c] = latReferenceTarget(reference, c);
    }
}

/// RUNNING MOMENTS of one number: how many values they hold, their mean and their variance (the population's, over the
/// count).
const LatMoments = struct {
    count: f32,
    mean: f32,
    variance: f32,
};

/// One number's running moments from params `at`: its count there, its mean `stride` on, its variance `2 x stride` on
/// - the layout of a block of counts, then as many means, then as many variances, one of each a number, so each
/// thread keeps its own.
fn latLoadMoments(at: u32, stride: u32) LatMoments {
    return .{
        .count = b_params[at],
        .mean = b_params[at + stride],
        .variance = b_params[at + 2 * stride],
    };
}

/// `moments` written back where `latLoadMoments` read them.
fn latStoreMoments(at: u32, stride: u32, moments: LatMoments) void {
    b_params[at] = moments.count;
    b_params[at + stride] = moments.mean;
    b_params[at + 2 * stride] = moments.variance;
}

/// THE POOLED UPDATE: `running`, the moments of everything folded so far (count c), and `batch`, a batch's own (n
/// values, n above 0), as the moments of the two together - the statistics rsl_rl's `EmpiricalNormalization` and
/// BlinkMimic's `RunningNorm` both keep, in the form BlinkMimic computes them (XMimic's `rn_update`):
///
///     c'     = c + n                     d = batch mean - mean
///     mean'  = mean + d n / c'
///     var'   = (var c + batch var n + d^2 c n / c') / c'
///
/// - each batch weighed by its size: exact, whatever the batches' sizes, as the pooled variance of two groups is.
/// The variance is a weighed sum of positive terms, so nothing cancels: from the starting count of 0 and variance of
/// 1, the first batch's variance comes back whole however small it is - written as var + (n / c') (batch var - var +
/// ...), a variance of 1e-6 would keep only the digits left after taking it from 1.
fn latPooledMoments(running: LatMoments, batch: LatMoments) LatMoments {
    const count: f32 = running.count + batch.count;
    const mean_difference: f32 = batch.mean - running.mean;
    const mean: f32 = running.mean + mean_difference * batch.count / count;
    const between_means: f32 = mean_difference * mean_difference * running.count * batch.count / count;
    const weighed_variances: f32 = running.variance * running.count + batch.variance * batch.count;
    const variance: f32 = (weighed_variances + between_means) / count;
    return .{ .count = count, .mean = mean, .variance = variance };
}

/// WHETHER THE FOLD's RECORD AT `step` OF CHARACTER `env` ENDS A TRANSITION (`lat_world_moments`): the flag the host
/// wrote at acts `t_off`, [step][character] - 1 where the record continues the one before it in one stretch of
/// unbroken motion, no restart and no push between the two.
fn latTransitionFlagged(step: u32, env: u32) bool {
    const flag: f32 = b_acts[params.t_off + step * params.lat_envs + env];
    return flag != 0;
}

/// Where a record of the fold's transition at `step` of character `env` begins in the ring: the transition's end, the
/// record in slot `lat_first_slot` + `step` (`records_back` 0), or its start, the slot before it (`records_back` 1) -
/// the ring wrapping.
fn latFoldRecord(step: u32, env: u32, records_back: u32) u32 {
    const record_width: u32 = latRecordWidth(params.lat_features, params.lat_actions);
    const capacity: u32 = params.lat_capacity;
    const slot: u32 = (params.lat_first_slot + step + capacity - records_back) % capacity;
    return params.ring_off + (slot * params.lat_envs + env) * record_width;
}

/// WHAT `lat_world_moments` FOLDS, one number of a transition: a column of the world model's input as its first
/// layer reads it for that transition, or a feature's change over it.
const LatFolded = enum { input_column, feature_change };

/// Number `index` of the transition ending at the fold's record `step` of character `env`, in raw units, as
/// `folded` says. AN INPUT COLUMN, as the window's gather lays the world model's input out (`lat_gather`): the
/// state's features from the transition's first record, the servo's encoded targets the step drove toward from the
/// reference at its second's clock (the record whose frame it reached; `latReferenceTarget`), the action from its
/// first. A FEATURE's CHANGE: the
/// second record's feature less the first's.
fn latTransitionValue(folded: LatFolded, index: u32, step: u32, env: u32) f32 {
    const f: u32 = params.lat_features;
    const r: u32 = params.lat_references;
    const first_record: u32 = latFoldRecord(step, env, 1);
    const second_record: u32 = latFoldRecord(step, env, 0);
    if (folded == .feature_change) {
        return b_ring[second_record + index] - b_ring[first_record + index];
    }
    if (index < f) {
        return b_ring[first_record + index];
    }
    if (index < f + r) {
        const reached: LatReference = latReferenceOfClock(latClockOf(second_record), 0, 0);
        return latReferenceTarget(reached, index);
    }
    return b_ring[first_record + latRecordAction(f) + index - f - r];
}

/// Checks at compile time that `Batch` is what a fold of running moments reads (`latFoldBatch`): `count(batch)`, how
/// many values it may hold; `includes(batch, index)`, whether value `index` is one of them; and `value(batch, index)`,
/// value `index` - so that one fold serves every source of values (`FoldedTransitions`, `CriticInputColumn`).
fn requireFoldBatch(comptime Batch: type) void {
    const needed = [3][]const u8{ "count", "includes", "value" };
    inline for (needed) |name| {
        if (!@hasDecl(Batch, name)) {
            @compileError(@typeName(Batch) ++ " lacks `" ++ name ++ "`, which a fold of running moments reads");
        }
    }
}

/// ONE NUMBER's RUNNING MOMENTS, A BATCH FOLDED IN: loaded from params `moments_at` (`latLoadMoments`, its block
/// `stride` wide), and - until they hold `lat_moments_limit` values - the batch's mean and variance about it, two
/// passes over the same values (`requireFoldBatch`), pooled in (`latPooledMoments`) and stored back. The moments as
/// they then stand are returned; a batch of no values leaves them as they were. XMimic's `rn_update`, for the world
/// model's statistics and the reward critic's inputs alike.
fn latFoldBatch(
    comptime Batch: type,
    batch: Batch,
    moments_at: u32,
    stride: u32,
) LatMoments {
    comptime requireFoldBatch(Batch);
    const running: LatMoments = latLoadMoments(moments_at, stride);
    const still_folding: bool = running.count < params.lat_moments_limit;
    if (!still_folding) {
        return running;
    }
    const value_slots: u32 = batch.count();
    var value_count: f32 = 0;
    var value_sum: f32 = 0;
    var index: u32 = 0;
    while (index < value_slots) : (index += 1) {
        if (batch.includes(index)) {
            value_sum += batch.value(index);
            value_count += 1;
        }
    }
    if (value_count == 0) {
        return running;
    }
    const batch_mean: f32 = value_sum / value_count;
    var square_sum: f32 = 0;
    index = 0;
    while (index < value_slots) : (index += 1) {
        if (batch.includes(index)) {
            const deviation: f32 = batch.value(index) - batch_mean;
            square_sum += deviation * deviation;
        }
    }
    const batch_variance: f32 = square_sum / value_count;
    const batch_moments: LatMoments = .{ .count = value_count, .mean = batch_mean, .variance = batch_variance };
    const pooled: LatMoments = latPooledMoments(running, batch_moments);
    latStoreMoments(moments_at, stride, pooled);
    return pooled;
}

/// THE FOLD's TRANSITIONS AS A BATCH (`latFoldBatch`): number `index` of each transition the fold's records end, as
/// `folded` says (`latTransitionValue`) - `lat_steps` replay steps of `lat_envs` characters, step after step, each
/// record counted where the host flagged it as ending a transition (`latTransitionFlagged`).
const FoldedTransitions = struct {
    folded: LatFolded,
    index: u32,

    pub fn count(batch: FoldedTransitions) u32 {
        _ = batch;
        return params.lat_steps * params.lat_envs;
    }

    pub fn includes(batch: FoldedTransitions, at: u32) bool {
        _ = batch;
        const step: u32 = at / params.lat_envs;
        const env: u32 = at % params.lat_envs;
        return latTransitionFlagged(step, env);
    }

    pub fn value(batch: FoldedTransitions, at: u32) f32 {
        const step: u32 = at / params.lat_envs;
        const env: u32 = at % params.lat_envs;
        return latTransitionValue(batch.folded, batch.index, step, env);
    }
};

/// THE WORLD MODEL's RUNNING STATISTICS, THE NEWEST TRANSITIONS FOLDED IN, one thread per input column and one per
/// feature: XMimic's three running normalisers of its world model, which it folds every transition it collects into
/// (`rn_update` in its `collect_step`) - `in_norm` over the whole input its first layer reads, `out_norm` by whose
/// moments its output is standardised, and `inc_norm` by whose spread its loss divides each error. The network's
/// output here is the change of the state's features itself, so its targets ARE the changes, and one set of moments
/// serves the last two.
///
/// THE BATCH: `lat_steps` replay steps of the ring from slot `lat_first_slot`, the `lat_envs` characters' records at
/// each - and of those, the records the host flagged as ending a transition (`latTransitionFlagged`), each with the
/// record before it (`latTransitionValue`), in raw units: metres, the numbers of unit axes, metres and radians a
/// second, the servo's encoded targets and the actions as they are. Every number's moments are a count, a mean and a
/// variance, pooled batch by batch from a count of 0, a mean of 0 and a variance of 1 until they hold
/// `lat_moments_limit` transitions (XMimic's stop at 2e8) - the input columns' at params `x_off`, `inputs` wide (the
/// features, the `lat_references` servo targets, the `lat_actions` action numbers), the changes' at params `w_off`,
/// `lat_features` wide.
///
/// WHAT THE STATISTICS WRITE, from the moments as they then stand - whatever the batch held, so a fold of no steps
/// writes them from the moments alone (at a start, and on a resume):
///
///     params y_off   the inputs' affine, shifts then scales (`LatentKit.inputs_affine_at`), the first layer reading
///                    (x - shift) x scale = (raw - mean) / sqrt(var + eps_in^2), XMimic's `rn_apply`. The state's
///                    columns arrive in the clips' units, z = (raw - m) / s by the normaliser at acts `norm_off`, so
///                    theirs are composed with it: shift (mean - m) / s, scale s / sqrt(var + eps_in^2).
///     acts z_off     the change's means, then spreads, in the clips' units: mean / s, sqrt(var + eps^2) / s
///                    (`LatentKit.increments_at`: change = mean + spread x output - XMimic's `out_norm`)
///     acts l_off     the loss's weights (s / max(sqrt(var + eps^2), floor))^2 (`LatentKit.loss_weights_at` - XMimic's
///                    error over `inc_norm`'s spread, floored, squared)
///
/// with eps_in `lat_norm_epsilon` (XMimic's 1e-2), eps `lat_change_epsilon` (its 1e-4), and each feature's floor in raw
/// units at acts `u_off` (XMimic's `err_floor`). The floor keeps a feature that hardly moves from being judged without
/// bound, while its output is still scaled by its own spread.
pub fn lat_world_moments(id: u32) void {
    const f: u32 = params.lat_features;
    const inputs: u32 = f + params.lat_references + params.lat_actions;
    if (id >= inputs + f) {
        return;
    }
    if (id < inputs) {
        const column: u32 = id;
        const input_column: FoldedTransitions = .{ .folded = .input_column, .index = column };
        const moments: LatMoments = latFoldBatch(FoldedTransitions, input_column, params.x_off + column, inputs);
        const input_epsilon: f32 = params.lat_norm_epsilon;
        const input_spread: f32 = @sqrt(@max(moments.variance, 0.0) + input_epsilon * input_epsilon);
        var shift: f32 = moments.mean;
        var scale: f32 = 1.0 / input_spread;
        if (column < f) {
            const clip_mean: f32 = b_acts[params.norm_off + column];
            const clip_spread: f32 = b_acts[params.norm_off + f + column];
            shift = (moments.mean - clip_mean) / clip_spread;
            scale = clip_spread / input_spread;
        }
        b_params[params.y_off + column] = shift;
        b_params[params.y_off + inputs + column] = scale;
        return;
    }
    const feature: u32 = id - inputs;
    const feature_change: FoldedTransitions = .{ .folded = .feature_change, .index = feature };
    const moments: LatMoments = latFoldBatch(FoldedTransitions, feature_change, params.w_off + feature, f);
    const clip_spread: f32 = b_acts[params.norm_off + f + feature];
    const epsilon: f32 = params.lat_change_epsilon;
    const spread: f32 = @sqrt(@max(moments.variance, 0.0) + epsilon * epsilon);
    const loss_floor: f32 = b_acts[params.u_off + feature];
    const loss_spread: f32 = @max(spread, loss_floor);
    const loss_spread_in_features: f32 = loss_spread / clip_spread;
    b_acts[params.z_off + feature] = moments.mean / clip_spread;
    b_acts[params.z_off + f + feature] = spread / clip_spread;
    b_acts[params.l_off + feature] = 1.0 / (loss_spread_in_features * loss_spread_in_features);
}

/// A pose's numbers written to the activations at `at`, as `Pose.numbers` writes them (`latPoseAt` reads them back).
fn latWritePose(at: u32, pose: Pose) void {
    const written: [lat_root_pose_numbers]f32 = pose.numbers();
    var number: u32 = 0;
    while (number < lat_root_pose_numbers) : (number += 1) {
        b_acts[at + number] = written[number];
    }
}

/// THREE OF A STATE's FEATURES IN THE WORLD's UNITS, from `column`: each feature taken out of the normaliser's units
/// (mean + spread x feature: `normalisedFeature` undone), the normaliser at `norm_off` (means, then spreads).
fn latRawFeatureVec(state_at: u32, column: u32) Vec {
    const f: u32 = params.lat_features;
    var raw: [3]f32 = undefined;
    var number: u32 = 0;
    while (number < 3) : (number += 1) {
        const feature: u32 = column + number;
        const mean: f32 = b_acts[params.norm_off + feature];
        const spread: f32 = b_acts[params.norm_off + f + feature];
        raw[number] = b_acts[state_at + feature] * spread + mean;
    }
    return vec(raw[0], raw[1], raw[2]);
}

/// THE ROOT IN IMAGINATION, ONE STEP (`LatentKit.imagined_root`), one thread per row, for decision
/// `lat_root_decision` = k >= 1: the root at decision k, moved from decision k - 1's by the velocities the world model
/// predicted for state k - the root's velocity and angular velocity, in its own frame, read from the state's features
/// (`lat_root_velocity_column`, `lat_root_angular_column`) and taken out of the normaliser's units - over the step's
/// `lat_root_seconds` (`zm.integratePose`: turned, then moved along the turned frame - semi-implicit, as SuperTrack's
/// world model integrates); then, with the root target on (`lat_root_target`) and for k below the rollout's
/// `lat_steps`, wide row k's root target from it and the reference's root at the row's goal (`zm.poseSeenFrom`) - what
/// the policy reads at decision k. At k = `lat_steps`, the rollout's last state, no policy step follows and no goal is
/// gathered: the root is moved, for its cost and the log alone; and a root imagined for the reward alone leaves the
/// slots as the gather left them, zeros.
///
///     reads    roots[k - 1], goal roots[k]          the root's blocks (`lat_roots_off`, `lat_goal_roots_off`)
///              state k                               acts `x_off`, rows `stride` apart; the normaliser `norm_off`
///     writes   roots[k]
///              the root target's slots               acts `y_off`, rows `stride` apart
pub fn lat_root_step(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const row: u32 = id;
    const decision: u32 = params.lat_root_decision;
    const block_floats: u32 = params.rows * lat_root_pose_numbers;
    const in_block: u32 = row * lat_root_pose_numbers;
    const before: Pose = latPoseAt(params.lat_roots_off + (decision - 1) * block_floats + in_block);
    const state_at: u32 = params.x_off + row * params.stride;
    const local_velocity: Vec = latRawFeatureVec(state_at, params.lat_root_velocity_column);
    const local_angular: Vec = latRawFeatureVec(state_at, params.lat_root_angular_column);
    const moved: Pose = integratePose(before, local_velocity, local_angular, params.lat_root_seconds);
    latWritePose(params.lat_roots_off + decision * block_floats + in_block, moved);
    if (decision >= params.lat_steps or params.lat_root_target == 0) {
        return;
    }
    const goal_root: Pose = latPoseAt(params.lat_goal_roots_off + decision * block_floats + in_block);
    const target: [pose_seen_numbers]f32 = poseSeenFrom(moved, goal_root);
    const slots_at: u32 = params.y_off + row * params.stride;
    var slot: u32 = 0;
    while (slot < pose_seen_numbers) : (slot += 1) {
        b_acts[slots_at + slot] = target[slot];
    }
}

/// How many numbers the root's gradient takes, a row's, carried from decision to decision (`lat_root_bwd`): its
/// position's three, in world axes, then its turn's three, in the root's own frame (`zm.PoseGradient`).
pub const lat_root_gradient_numbers: u32 = 6;

/// A GRADIENT AT THREE FEATURES IN THE WORLD's UNITS, added to a state's gradient at `state_gradient_at` from
/// `column`, in the normaliser's units: a feature x = mean + spread z moves by spread for each unit of z, so its
/// gradient is the world's times the spread (`latRawFeatureVec` undone).
fn latAddFeatureGradient(state_gradient_at: u32, column: u32, gradient: Vec) void {
    const f: u32 = params.lat_features;
    // At indices known when compiling: a vector's lane is chosen by one.
    inline for (0..3) |number| {
        const feature: u32 = column + @as(u32, number);
        const spread: f32 = b_acts[params.norm_off + f + feature];
        b_dacts[state_gradient_at + feature] += gradient[number] * spread;
    }
}

/// THE REFERENCE's ROOT AT STATE k's OWN FRAME (`lat_root_bwd`, `lat_root_drift`): the one at row k - 1's goal, goal
/// roots[k - 1] - a row's goal is the frame its decision aims at. The root imagined at state k is judged from it: their
/// difference seen from that root (`zm.poseSeenFrom`) is the root's DRIFT - its tracking error, as the judgement
/// measures it, in the root target's numbers (the position, then the two axes less the identity's).
fn latStateReferenceRoot(decision: u32, in_block: u32) Pose {
    const block_floats: u32 = params.rows * lat_root_pose_numbers;
    return latPoseAt(params.lat_goal_roots_off + (decision - 1) * block_floats + in_block);
}

/// THE ROOT's COST AT ITS DRIFT d, for one row (`lat_tracking_cost`): w_position |d_position|^2 + w_rotation
/// |d_axes|^2, the weights `lat_root_position_weight` and `lat_root_rotation_weight` - `latRootCostGradient`'s cost,
/// unscaled.
fn latRootCost(drift: [pose_seen_numbers]f32) f32 {
    var cost: f32 = 0;
    var slot: u32 = 0;
    while (slot < pose_seen_numbers) : (slot += 1) {
        const is_position: bool = slot < 3;
        const weight: f32 = if (is_position) params.lat_root_position_weight else params.lat_root_rotation_weight;
        cost += weight * drift[slot] * drift[slot];
    }
    return cost;
}

/// THE ROOT's COST's GRADIENT AT ITS DRIFT (`lat_root_bwd`): the policy's loss charges a decision's drift d as
///
///     cost = scale x (w_position |d_position|^2 + w_rotation |d_rotation|^2)
///
/// - the squared-distance form of the tracking terms - so its gradient at each number is 2 scale w d. `scale` is the
/// decision's weight over the rows (`lat_root_cost_scale`), the tracking terms' own.
fn latRootCostGradient(drift: [pose_seen_numbers]f32) [pose_seen_numbers]f32 {
    var gradient: [pose_seen_numbers]f32 = undefined;
    var slot: u32 = 0;
    while (slot < pose_seen_numbers) : (slot += 1) {
        const is_position: bool = slot < 3;
        const weight: f32 = if (is_position) params.lat_root_position_weight else params.lat_root_rotation_weight;
        gradient[slot] = 2.0 * params.lat_root_cost_scale * weight * drift[slot];
    }
    return gradient;
}

/// THE ROOT IN IMAGINATION, BACKWARD, ONE STEP (`lat_root_step` undone), one thread per row, for decision
/// `lat_root_decision` = k >= 1, the decisions taken from the last down. The gradient at root k is the one carried
/// from the decisions after it - at `lat_root_gradient_off`, a row's `lat_root_gradient_numbers` - plus:
///
///   * the one row k's root target sends it, where a policy step read the target (`lat_root_read_by_policy`;
///     `zm.poseSeenFromBackward`: the policy's input gradient at `dx_off`, rows `lat_lead + lat_features` apart, its
///     slots after the goal's features) - none at the rollout's last state, which no policy step reads;
///   * THE ROOT's COST at state k, where it has weight (`latRootCostGradient` at the drift from the reference's root at
///     state k's frame, `latStateReferenceRoot`): the policy's loss charging the imagined root's distance from the
///     reference's;
///   * THE REWARD's, where the policy's loss is SuperMimic's reward (`lat_reward_pose_gradient_off`): what the bodies
///     hung from root k send it - every body's place and turn, and the root's own two terms - as
///     `lat_super_mimic_reward_bwd` wrote it for state k.
///
/// Through the step that moved it there (`zm.integratePoseBackward`, everything recomputed from the forward's own
/// numbers), it reaches state k's root velocity and angular velocity - added, times their spreads
/// (`latAddFeatureGradient`), to the state's gradient at `dy_off`, [row][feature] - and root k - 1, whose gradient is
/// carried, written over the one read, for the decision before. The window's first root is recorded: what reaches it
/// is dropped.
///
///     reads    roots[k - 1], roots[k], goal roots[k - 1], goal roots[k]    the root's blocks
///              state k                               acts `x_off`, rows `stride` apart; the normaliser `norm_off`
///              the slots' gradient, the carried one      dacts `dx_off`, `lat_root_gradient_off`
///              the reward's at state k                   dacts `lat_reward_pose_gradient_off`, [state - 1][row]
///     adds     state k's gradient                        dacts `dy_off`
///     writes   the carried gradient, now root k - 1's
pub fn lat_root_bwd(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const row: u32 = id;
    const f: u32 = params.lat_features;
    const decision: u32 = params.lat_root_decision;
    const block_floats: u32 = params.rows * lat_root_pose_numbers;
    const in_block: u32 = row * lat_root_pose_numbers;
    const root: Pose = latPoseAt(params.lat_roots_off + decision * block_floats + in_block);
    const carried_at: u32 = params.lat_root_gradient_off + row * lat_root_gradient_numbers;
    var root_gradient: PoseGradient = .{
        .pos = vec(b_dacts[carried_at], b_dacts[carried_at + 1], b_dacts[carried_at + 2]),
        .rot = vec(b_dacts[carried_at + 3], b_dacts[carried_at + 4], b_dacts[carried_at + 5]),
    };
    // Row k's root target's gradient, where a policy step read it: the policy's input gradient at its slots.
    if (params.lat_root_read_by_policy != 0) {
        const goal_root: Pose = latPoseAt(params.lat_goal_roots_off + decision * block_floats + in_block);
        const policy_inputs: u32 = params.lat_lead + f;
        const slots_gradient_at: u32 = params.dx_off + row * policy_inputs + f;
        var slots_gradient: [pose_seen_numbers]f32 = undefined;
        var slot: u32 = 0;
        while (slot < pose_seen_numbers) : (slot += 1) {
            slots_gradient[slot] = b_dacts[slots_gradient_at + slot];
        }
        const from_target: PoseGradient = poseSeenFromBackward(root, goal_root, slots_gradient);
        root_gradient.pos += from_target.pos;
        root_gradient.rot += from_target.rot;
    }
    // The root's cost at state k, where it has weight: the drift's gradient, back to the root.
    const has_cost: bool = params.lat_root_position_weight != 0 or params.lat_root_rotation_weight != 0;
    if (has_cost) {
        const reference_root: Pose = latStateReferenceRoot(decision, in_block);
        const drift: [pose_seen_numbers]f32 = poseSeenFrom(root, reference_root);
        const from_cost: PoseGradient = poseSeenFromBackward(root, reference_root, latRootCostGradient(drift));
        root_gradient.pos += from_cost.pos;
        root_gradient.rot += from_cost.rot;
    }
    // The reward's at state k, where the policy's loss is the reward: its position's three in the world's axes, then
    // its turn's three in the root's own frame, as the root's carried gradient holds them.
    if (params.lat_reward_pose_gradient_off != 0) {
        const state_in_block: u32 = (decision - 1) * params.rows + row;
        const reward_at: u32 = params.lat_reward_pose_gradient_off + state_in_block * lat_root_gradient_numbers;
        root_gradient.pos += vec(b_dacts[reward_at], b_dacts[reward_at + 1], b_dacts[reward_at + 2]);
        root_gradient.rot += vec(b_dacts[reward_at + 3], b_dacts[reward_at + 4], b_dacts[reward_at + 5]);
    }
    // The step that moved the root to decision k, from decision k - 1's, by state k's velocities.
    const before: Pose = latPoseAt(params.lat_roots_off + (decision - 1) * block_floats + in_block);
    const state_at: u32 = params.x_off + row * params.stride;
    const local_velocity: Vec = latRawFeatureVec(state_at, params.lat_root_velocity_column);
    const local_angular: Vec = latRawFeatureVec(state_at, params.lat_root_angular_column);
    const gradients: PoseIntegrationGradients =
        integratePoseBackward(before, local_velocity, local_angular, params.lat_root_seconds, root_gradient);
    const state_gradient_at: u32 = params.dy_off + row * f;
    latAddFeatureGradient(state_gradient_at, params.lat_root_velocity_column, gradients.local_velocity);
    latAddFeatureGradient(state_gradient_at, params.lat_root_angular_column, gradients.local_angular);
    // Root k - 1's gradient, carried to the decision before.
    const carried_before: PoseGradient = gradients.pose;
    inline for (0..3) |number| {
        b_dacts[carried_at + number] = carried_before.pos[number];
        b_dacts[carried_at + 3 + number] = carried_before.rot[number];
    }
}

/// THE ROOT's DRIFT FOR THE LOG (`LatentKit.recordRootDrift`), one thread per row and decision of the rollout: how
/// far the root imagined at state k is from the reference's root at state k's frame (`latStateReferenceRoot`) - the
/// distance in metres, and the angle between the two rotations in radians (`zm.angleBetween`): the judgement's two
/// root measures (robot.zig's `TrackingError.root_position`, `root_rotation`). Decisions k = 1 .. `lat_steps`, into
/// acts `y_off`, [decision - 1][row] - the distances, then as many angles.
pub fn lat_root_drift(id: u32) void {
    const drift_count: u32 = params.lat_steps * params.rows;
    if (id >= drift_count) {
        return;
    }
    const row: u32 = id % params.rows;
    const decision: u32 = id / params.rows + 1;
    const in_block: u32 = row * lat_root_pose_numbers;
    const block_floats: u32 = params.rows * lat_root_pose_numbers;
    const root: Pose = latPoseAt(params.lat_roots_off + decision * block_floats + in_block);
    const reference_root: Pose = latStateReferenceRoot(decision, in_block);
    const gap: Vec = reference_root.pos - root.pos;
    const distance: f32 = @sqrt(gap[0] * gap[0] + gap[1] * gap[1] + gap[2] * gap[2]);
    const turn: f32 = angleBetween(root.rot, reference_root.rot);
    b_acts[params.y_off + id] = distance;
    b_acts[params.y_off + drift_count + id] = turn;
}

/// ONE FEATURE IN THE WORLD's UNITS, at `column` of a state at `state_at`: the feature taken out of the normaliser's
/// units, as `latRawFeatureVec` takes three.
fn latRawFeature(state_at: u32, column: u32) f32 {
    const f: u32 = params.lat_features;
    const mean: f32 = b_acts[params.norm_off + column];
    const spread: f32 = b_acts[params.norm_off + f + column];
    return b_acts[state_at + column] * spread + mean;
}

/// A CHARACTER's BODIES IN IMAGINATION, as robot.zig's judgement reads a character (the functions of
/// `robot.BodySlices`), from a state's features and its root's pose. The features at acts `features_at` - robot.zig's
/// local features (`robot.LocalLayout`), in the normaliser's units at `norm_off` - say how each body stands seen from
/// the root, in the root's frame; the pose says where the root is in the world. So each body in the world is
///
///     position   P + R p            rotation   R fromTwoAxis(axes)
///     velocity   R v                angular    R w
///
/// with (P, R) the root's pose, and p, axes, v and w the body's features taken out of the normaliser's units. The root
/// body is the pose itself - its rotation R, its position P - but for P's height, which is the root's HEIGHT FEATURE: a
/// root moved by integrating its velocities drifts in height (10 cm/s over 20 decisions of 1/30 s is 7 cm, of the
/// 0.25 m at which SuperMimic ends an episode), while the world model predicts the height afresh at every step. Every
/// other body hangs from that root, so a wrong height lifts or sinks the whole character together.
///
/// A reference's bodies are read the same way, from its goal's features and its recorded root, whose height and height
/// feature agree. Imagination knows no shapes: a body's lowest point is unknown (`robot.no_shape_height`), and
/// SuperMimic's terms never read it.
const ImaginedBodies = struct {
    /// Where the state's features start in the activations.
    features_at: u32,
    /// The root's pose in the world.
    root_pose: Pose,
    /// The model's root body.
    root: u32,
    /// Where each kind of feature starts (`robot.LocalLayout`).
    layout: robot.LocalLayout,

    pub fn count(bodies: ImaginedBodies) usize {
        _ = bodies;
        return params.lat_bodies;
    }

    /// The root's position: the pose's across the floor, its height the root's height feature.
    fn rootPosition(bodies: ImaginedBodies) Vec {
        const root_feature_body: u32 = bodies.root - 1;
        const height_column: u32 = bodies.layout.heights_at + root_feature_body;
        const height: f32 = latRawFeature(bodies.features_at, height_column);
        const pose_position: Vec = bodies.root_pose.pos;
        return vec(pose_position[0], pose_position[1], height);
    }

    pub fn position(bodies: ImaginedBodies, body: usize) Vec {
        const root_position: Vec = bodies.rootPosition();
        if (body == bodies.root) {
            return root_position;
        }
        const feature_body: u32 = @intCast(body - 1);
        const from_root: Vec = latRawFeatureVec(bodies.features_at, 3 * feature_body);
        return root_position + rotate(bodies.root_pose.rot, from_root);
    }

    pub fn rotation(bodies: ImaginedBodies, body: usize) Quat {
        if (body == bodies.root) {
            return bodies.root_pose.rot;
        }
        const feature_body: u32 = @intCast(body - 1);
        const axes_at: u32 = bodies.layout.rotations_at + 6 * feature_body;
        var axes: [6]f32 = undefined;
        var number: u32 = 0;
        while (number < 6) : (number += 1) {
            axes[number] = latRawFeature(bodies.features_at, axes_at + number);
        }
        const seen_from_root: Quat = fromTwoAxis(axes);
        return qmul(bodies.root_pose.rot, seen_from_root);
    }

    pub fn velocity(bodies: ImaginedBodies, body: usize) Vec {
        const feature_body: u32 = @intCast(body - 1);
        const in_root_frame: Vec = latRawFeatureVec(bodies.features_at, bodies.layout.velocities_at + 3 * feature_body);
        return rotate(bodies.root_pose.rot, in_root_frame);
    }

    pub fn angular(bodies: ImaginedBodies, body: usize) Vec {
        const feature_body: u32 = @intCast(body - 1);
        const in_root_frame: Vec = latRawFeatureVec(bodies.features_at, bodies.layout.angular_at + 3 * feature_body);
        return rotate(bodies.root_pose.rot, in_root_frame);
    }

    pub fn lowest(bodies: ImaginedBodies, body: usize) f32 {
        _ = bodies;
        _ = body;
        return robot.no_shape_height;
    }
};

/// SUPERMIMIC's SCALES AND WEIGHTS as the reward's kernel is given them (`Params`' `reward_` fields), back in
/// robot.zig's form.
fn latRewardScales() robot.SuperMimicScales {
    const scales: robot.SuperMimicScales = .{
        .body_position = params.reward_body_position_scale,
        .body_rotation = params.reward_body_rotation_scale,
        .body_velocity = params.reward_body_velocity_scale,
        .body_angular = params.reward_body_angular_scale,
        .root_position = params.reward_root_position_scale,
        .root_rotation = params.reward_root_rotation_scale,
        .body_weight = params.reward_body_weight,
        .root_weight = params.reward_root_weight,
        .contact_weight = params.reward_contact_weight,
        .contact_width = params.reward_contact_width,
        .contact_slip_scale = params.reward_contact_slip_scale,
        .joint_limit_weight = params.reward_joint_limit_weight,
        .action_rate_weight = params.reward_action_rate_weight,
    };
    return scales;
}

/// SUPERMIMIC's FALL as the reward's kernel is given it (`Params`' `reward_fall_` fields and the root's up axis), in
/// the robot's units (`robot.SoftFall`): the scales' own fall numbers are the G1's, and the kernels never read them.
fn latSoftFall() robot.SoftFall {
    const fall: robot.SoftFall = .{
        .height = params.reward_fall_height,
        .height_width = params.reward_fall_height_width,
        .tilt = params.reward_fall_tilt,
        .tilt_width = params.reward_fall_tilt_width,
        .root_up = vec(params.lat_root_up_x, params.lat_root_up_y, params.lat_root_up_z),
    };
    return fall;
}

/// THE REWARD's PARAMETERS (`lat_super_mimic_reward`), set in `base` for the host: the model's bodies, the world among
/// them, its root body, SuperMimic's scales and weights - the task's (`latRewardScales` reads them back) - and its fall
/// in the robot's units (`latSoftFall` reads it back).
pub fn withSuperMimicReward(
    base: Params,
    bodies: u32,
    root: u32,
    scales: robot.SuperMimicScales,
    fall: robot.SoftFall,
) Params {
    var with_reward: Params = base;
    with_reward.lat_bodies = bodies;
    with_reward.lat_reward_root = root;
    with_reward.reward_body_position_scale = scales.body_position;
    with_reward.reward_body_rotation_scale = scales.body_rotation;
    with_reward.reward_body_velocity_scale = scales.body_velocity;
    with_reward.reward_body_angular_scale = scales.body_angular;
    with_reward.reward_root_position_scale = scales.root_position;
    with_reward.reward_root_rotation_scale = scales.root_rotation;
    with_reward.reward_body_weight = scales.body_weight;
    with_reward.reward_root_weight = scales.root_weight;
    with_reward.reward_contact_weight = scales.contact_weight;
    with_reward.reward_contact_width = scales.contact_width;
    with_reward.reward_contact_slip_scale = scales.contact_slip_scale;
    with_reward.reward_joint_limit_weight = scales.joint_limit_weight;
    with_reward.reward_action_rate_weight = scales.action_rate_weight;
    with_reward.reward_fall_height = fall.height;
    with_reward.reward_fall_height_width = fall.height_width;
    with_reward.reward_fall_tilt = fall.tilt;
    with_reward.reward_fall_tilt_width = fall.tilt_width;
    with_reward.lat_root_up_x = fall.root_up[0];
    with_reward.lat_root_up_y = fall.root_up[1];
    with_reward.lat_root_up_z = fall.root_up[2];
    return with_reward;
}

/// THE CONTACT TERM's PARAMETERS (`lat_super_mimic_reward`), set in `base` after the reward's own
/// (`withSuperMimicReward`): where the goals' reference feet are in acts, [state - 1][row][`lat_table_contacts`], and
/// the two feet's bodies, the left's then the right's.
pub fn withSuperMimicContacts(
    base: Params,
    contacts_at: u32,
    feet: [2]usize,
) Params {
    var with_contacts: Params = base;
    with_contacts.lat_contacts_off = contacts_at;
    with_contacts.lat_left_foot = @intCast(feet[0]);
    with_contacts.lat_right_foot = @intCast(feet[1]);
    return with_contacts;
}

/// The contact term's feet for (row, state) `id` = (state - 1) rows + row: the bodies the reward's kernels are given
/// (`withSuperMimicContacts`), each read against its own contact height in the goal's clip.
fn latContactFeet(id: u32) robot.ContactFeet {
    const heights_at: u32 = params.lat_contacts_off + lat_table_contacts * id + 2;
    const feet: robot.ContactFeet = .{
        .bodies = .{ params.lat_left_foot, params.lat_right_foot },
        .heights = .{ b_acts[heights_at], b_acts[heights_at + 1] },
    };
    return feet;
}

/// The reference's contacts for (row, state) `id` = (state - 1) rows + row - each foot's 0 or 1 at the goal's frame.
fn latReferenceContacts(id: u32) [2]f32 {
    const contacts_at: u32 = params.lat_contacts_off + lat_table_contacts * id;
    const contacts: [2]f32 = .{ b_acts[contacts_at], b_acts[contacts_at + 1] };
    return contacts;
}

/// Floats a body's ball limit takes in the limits table (`lat_limits_off`, `ImaginedLimits`): whether the body is
/// limited, 1 or 0; its parent's index; its rest rotation in its parent's frame; and its ball's box
/// (`robot.RotationBox`) - the center, then each component's least and greatest:
///
///     [ limited | parent | rest x, y, z, w | center x, y, z, w | low x, y, z | high x, y, z ]
pub const lat_limit_numbers: u32 = 16;

/// ONE BODY's ROW OF THE LIMITS TABLE, as the host writes it and `ImaginedLimits` reads it: limited, below its parent
/// `parent` at the rest rotation `rest`, by the box `box`.
pub fn latLimitRow(
    parent: u32,
    rest: Quat,
    box: robot.RotationBox,
) [lat_limit_numbers]f32 {
    const numbers: [lat_limit_numbers]f32 = .{
        1,
        @floatFromInt(parent),
        rest[0],
        rest[1],
        rest[2],
        rest[3],
        box.center[0],
        box.center[1],
        box.center[2],
        box.center[3],
        box.low[0],
        box.low[1],
        box.low[2],
        box.high[0],
        box.high[1],
        box.high[2],
    };
    return numbers;
}

/// THE BODIES' BALL LIMITS AS THE REWARD's KERNELS READ THEM (`robot.superMimicBodiesLimitExcess`'s limits): each
/// body's row of the limits table, `lat_limit_numbers` floats from `at + body x lat_limit_numbers` (`latLimitRow`).
/// A row of zeros is a body that is not limited: the world, the root, a body not hung by one ball.
const ImaginedLimits = struct {
    at: u32,

    fn rowAt(limits: ImaginedLimits, body: usize) u32 {
        const body_index: u32 = @intCast(body);
        return limits.at + body_index * lat_limit_numbers;
    }

    fn quatAt(at: u32) Quat {
        const rotation: Quat = .{ b_acts[at], b_acts[at + 1], b_acts[at + 2], b_acts[at + 3] };
        return rotation;
    }

    fn vecAt(at: u32) Vec {
        return vec(b_acts[at], b_acts[at + 1], b_acts[at + 2]);
    }

    pub fn boxed(limits: ImaginedLimits, body: usize) bool {
        return b_acts[limits.rowAt(body)] != 0;
    }

    pub fn parent(limits: ImaginedLimits, body: usize) usize {
        const parent_body: u32 = @trunc(b_acts[limits.rowAt(body) + 1]);
        return parent_body;
    }

    pub fn rest(limits: ImaginedLimits, body: usize) Quat {
        return quatAt(limits.rowAt(body) + 2);
    }

    pub fn box(limits: ImaginedLimits, body: usize) robot.RotationBox {
        const row_at: u32 = limits.rowAt(body);
        const ball_box: robot.RotationBox = .{
            .center = quatAt(row_at + 6),
            .low = vecAt(row_at + 10),
            .high = vecAt(row_at + 13),
        };
        return ball_box;
    }
};

/// THE JOINT LIMITS' PARAMETERS (`lat_super_mimic_reward`), set in `base` after the reward's own
/// (`withSuperMimicReward`, which carries the weight): where the limits table is in acts, a row a body.
pub fn withSuperMimicLimits(base: Params, limits_at: u32) Params {
    var with_limits: Params = base;
    with_limits.lat_limits_off = limits_at;
    return with_limits;
}

/// THE REWARD's NUMBERS IN IMAGINATION (`lat_super_mimic_reward`), each a block of [state - 1][row] in this order:
/// SuperMimic's six terms, each in [0, 1], then their weighted sum (`robot.SuperMimicTracking`) - the judge's
/// tracking - then InstantTrack's contact term, from 0 to 2 (`robot.superMimicContactOver`; 0 where it is not
/// charged), the joints' excess past their boxes, 0 or more (`robot.superMimicBodiesLimitExcess`; 0 where it is not
/// charged), and the action rate of the raw action that led to the state, its squared change summed over its numbers
/// (`latActionRate`; 0 where no raw actions are given) - which the policy's loss adds at their weights - and last the
/// state's soft termination, from 0 to 1 (`robot.superMimicSoftTermination`), which the survival multiplies
/// (`lat_survival`).
pub const LatRewardNumber = enum(u32) {
    body_position,
    body_rotation,
    body_velocity,
    body_angular,
    root_position,
    root_rotation,
    total,
    contact,
    joint_limit,
    action_rate,
    termination,
};

/// How many numbers the reward writes for each (row, state): `LatRewardNumber`'s.
pub const lat_reward_numbers: u32 = @typeInfo(LatRewardNumber).@"enum".field_names.len;

/// A step's reward as its numbers, in `LatRewardNumber`'s order.
fn latRewardNumbers(
    tracking: robot.SuperMimicTracking,
    contact: f32,
    joint_limit: f32,
    action_rate: f32,
    termination: f32,
) [lat_reward_numbers]f32 {
    var numbers: [lat_reward_numbers]f32 = undefined;
    numbers[@backingInt(LatRewardNumber.body_position)] = tracking.body_position;
    numbers[@backingInt(LatRewardNumber.body_rotation)] = tracking.body_rotation;
    numbers[@backingInt(LatRewardNumber.body_velocity)] = tracking.body_velocity;
    numbers[@backingInt(LatRewardNumber.body_angular)] = tracking.body_angular;
    numbers[@backingInt(LatRewardNumber.root_position)] = tracking.root_position;
    numbers[@backingInt(LatRewardNumber.root_rotation)] = tracking.root_rotation;
    numbers[@backingInt(LatRewardNumber.total)] = tracking.total;
    numbers[@backingInt(LatRewardNumber.contact)] = contact;
    numbers[@backingInt(LatRewardNumber.joint_limit)] = joint_limit;
    numbers[@backingInt(LatRewardNumber.action_rate)] = action_rate;
    numbers[@backingInt(LatRewardNumber.termination)] = termination;
    return numbers;
}

/// SUPERMIMIC's ACTION RATE OF THE ACTION THAT LED TO ROLLED STATE `state`, for row `row`: the squared change of the
/// raw action decision k = state - 1 chose since the decision before, summed over its `count` numbers - the first
/// decision's against the action given before the window (`lat_rate_start_off`), in the given action's units, so over
/// `lat_scale`, the raw action's. 0 where no raw actions are given (`lat_rate_raw_off`): a rollout over recorded
/// actions charges none. The raw actions are [decision][row][`count`], decision after decision.
fn latActionRate(row: u32, state: u32) f32 {
    if (params.lat_rate_raw_off == 0) {
        return 0;
    }
    const decision: u32 = state - 1;
    const step_actions: u32 = params.rows * params.count;
    const raw_at: u32 = params.lat_rate_raw_off + decision * step_actions + row * params.count;
    const given_before_at: u32 = params.lat_rate_start_off + row * params.count;
    const is_first_decision: bool = decision == 0;
    var change_sum: f32 = 0;
    var number: u32 = 0;
    while (number < params.count) : (number += 1) {
        const raw: f32 = b_acts[raw_at + number];
        const before: f32 = if (is_first_decision)
            b_acts[given_before_at + number] / params.lat_scale
        else
            b_acts[raw_at - step_actions + number];
        const change: f32 = raw - before;
        change_sum += change * change;
    }
    return change_sum;
}

/// THE REWARD IN IMAGINATION (SuperMimic's: `robot.superMimicTrackingOver`), ONE THREAD PER (row, state) of a rollout:
/// the state the world model imagined at decision k = 1 .. `lat_steps` against the reference at that decision's frame,
/// both as bodies in the world (`ImaginedBodies`). The imagined state's features hang from the root imagined at
/// decision k (roots[k]); the reference's are its goal's features, hung from its own root at that frame (goal roots[k -
/// 1], `latStateReferenceRoot`). One definition of the reward serves the fleet, the device's judge and imagination:
/// the same function, on bodies read three ways. Where the contact term is charged (`lat_contacts_off`), the imagined
/// feet are read against the reference's contacts at the goal's frame as well (`robot.superMimicContactOver`); where
/// the joint limits are (`lat_limits_off`), each limited ball's rotation is read off the imagined bodies and measured
/// against its box (`robot.superMimicBodiesLimitExcess`). Where the policy's raw actions are given
/// (`lat_rate_raw_off`), the action rate of the action that led to the state (`latActionRate`). And always the state's
/// soft termination, the imagined root against the reference's at SuperMimic's fall in the robot's units
/// (`latSoftFall`, `robot.superMimicSoftTermination`).
///
///   reads   acts `x_off` the imagined states and `t_off` their goals, both [state - 1][row][feature] in the
///           normaliser's units at `norm_off`; the root's blocks (`lat_roots_off`, `lat_goal_roots_off`); the model's
///           bodies and root, and the scales (`lat_bodies`, `lat_reward_root`, the `reward_` fields); the reference's
///           contacts (`lat_contacts_off`) and the feet (`lat_left_foot`, `lat_right_foot`); the limits table
///           (`lat_limits_off`); the raw actions and the actions given before the window (`lat_rate_raw_off`,
///           `lat_rate_start_off`, `count`, `lat_scale`); the fall (`reward_fall_` fields, `lat_root_up_` fields)
///   writes  acts `y_off`: `lat_reward_numbers` blocks of [state - 1][row], in `LatRewardNumber`'s order
pub fn lat_super_mimic_reward(id: u32) void {
    const reward_count: u32 = params.lat_steps * params.rows;
    if (id >= reward_count) {
        return;
    }
    const f: u32 = params.lat_features;
    const row: u32 = id % params.rows;
    const state: u32 = id / params.rows + 1;
    // The thread's state and goal: id = (state - 1) rows + row, so both are `id` rows of features into their blocks.
    const features_in_block: u32 = id * f;
    const block_floats: u32 = params.rows * lat_root_pose_numbers;
    const in_block: u32 = row * lat_root_pose_numbers;
    const layout: robot.LocalLayout = .of(params.lat_bodies);
    const root: u32 = params.lat_reward_root;
    const imagined: ImaginedBodies = .{
        .features_at = params.x_off + features_in_block,
        .root_pose = latPoseAt(params.lat_roots_off + state * block_floats + in_block),
        .root = root,
        .layout = layout,
    };
    const reference: ImaginedBodies = .{
        .features_at = params.t_off + features_in_block,
        .root_pose = latStateReferenceRoot(state, in_block),
        .root = root,
        .layout = layout,
    };
    const scales: robot.SuperMimicScales = latRewardScales();
    const tracking: robot.SuperMimicTracking =
        robot.superMimicTrackingOver(ImaginedBodies, imagined, reference, root, scales);
    // The contact term, where it is charged: the imagined feet against the reference's contacts at the goal's frame.
    const charges_contact: bool = params.lat_contacts_off != 0;
    var contact: f32 = 0;
    if (charges_contact) {
        const reference_contacts: [2]f32 = latReferenceContacts(id);
        contact = robot.superMimicContactOver(ImaginedBodies, imagined, latContactFeet(id), reference_contacts, scales);
    }
    // The joint limits, where they are charged: each limited ball's excess past its box, read off the imagined bodies.
    const charges_limits: bool = params.lat_limits_off != 0;
    var joint_limit: f32 = 0;
    if (charges_limits) {
        const limits: ImaginedLimits = .{ .at = params.lat_limits_off };
        joint_limit = robot.superMimicBodiesLimitExcess(ImaginedBodies, ImaginedLimits, imagined, limits);
    }
    const action_rate: f32 = latActionRate(row, state);
    const termination: f32 = robot.superMimicSoftTermination(ImaginedBodies, imagined, reference, root, latSoftFall());
    const numbers: [lat_reward_numbers]f32 = latRewardNumbers(tracking, contact, joint_limit, action_rate, termination);
    var number: u32 = 0;
    while (number < lat_reward_numbers) : (number += 1) {
        b_acts[params.y_off + number * reward_count + id] = numbers[number];
    }
}

/// How many numbers the critic's input has for each state (`lat_critic_inputs`): the state's features, its goal's, and
/// the critic's view of the state's tracking (`robot.superMimicCriticErrors`) for a model of `bodies` bodies.
pub fn latCriticWidth(features: u32, bodies: u32) u32 {
    const view_numbers: u32 = @intCast(robot.superMimicCriticErrorCount(bodies));
    return 2 * features + view_numbers;
}

/// Where the critic's view of a state writes its numbers (`robot.superMimicCriticErrors`'s sink): one state's row of
/// the critic's input, from acts `at`.
const CriticViewSink = struct {
    at: u32,

    pub fn put(sink: CriticViewSink, index: usize, value: f32) void {
        const offset: u32 = @intCast(index);
        b_acts[sink.at + offset] = value;
    }
};

/// THE CRITIC's INPUTS ALONG THE POLICY's ROLLOUT (XMimic's `critic_features` beside the goal), ONE THREAD PER (state,
/// row), for the states k = 0 .. `lat_steps` - the start, then every imagined state: [features | goal | the critic's
/// view of the state's tracking] into [state][row][`latCriticWidth`] at acts `y_off`.
///
///   features  the state as the rollout holds it, in the normaliser's units: the start's from the first wide row (acts
///             `x_off`, a row every `stride`), an imagined state k's from its block (acts `z_off`, [k - 1][row][f])
///   goal      the reference a decision on, as the policy is given it at that state: goal block k (`goals_off`,
///             [k][row][f]) - for the horizon's last state, the reference past it (`lat_critic_last_goal_off`)
///   view      the root's and the bodies' errors and the reference's turn (`robot.superMimicCriticErrors`): the
///             state's bodies (`ImaginedBodies`) posed from its features and hung from its root (`lat_roots_off`,
///             block k - the start's recorded, an imagined state's imagined), against the reference at the state's own
///             frame - goal block k - 1 hung from its own root (goal roots [k - 1]) as the reward reads it, or for the
///             start the reference at the start's frame (`lat_critic_start_reference_off`, `lat_critic_start_root_off`)
///
/// Every number the reward's kernel reads (`lat_super_mimic_reward`) is read the same way: the same bodies, the same
/// roots, the same reference at each state's frame - so the errors' lengths are the ones its position terms square.
pub fn lat_critic_inputs(id: u32) void {
    const steps: u32 = params.lat_steps;
    const thread_count: u32 = (steps + 1) * params.rows;
    if (id >= thread_count) {
        return;
    }
    const f: u32 = params.lat_features;
    const row: u32 = id % params.rows;
    const state: u32 = id / params.rows;
    const width: u32 = latCriticWidth(f, params.lat_bodies);
    const input_at: u32 = params.y_off + id * width;
    const is_start: bool = state == 0;
    const is_last: bool = state == steps;
    // The state: the start in the first wide row, an imagined state in its block.
    const features_at: u32 = if (is_start)
        params.x_off + row * params.stride
    else
        params.z_off + ((state - 1) * params.rows + row) * f;
    // Its goal: the reference a decision on - the policy's goal there, or past the horizon the end gathered for it.
    const goal_at: u32 = if (is_last)
        params.lat_critic_last_goal_off + row * f
    else
        params.goals_off + (state * params.rows + row) * f;
    var column: u32 = 0;
    while (column < f) : (column += 1) {
        b_acts[input_at + column] = b_acts[features_at + column];
        b_acts[input_at + f + column] = b_acts[goal_at + column];
    }
    // The reference at the state's own frame, which its view is read against: the goal the decision before aimed at,
    // as the reward reads it - or for the start, the end gathered for it.
    const block_floats: u32 = params.rows * lat_root_pose_numbers;
    const in_block: u32 = row * lat_root_pose_numbers;
    const reference_features_at: u32 = if (is_start)
        params.lat_critic_start_reference_off + row * f
    else
        params.goals_off + ((state - 1) * params.rows + row) * f;
    const reference_root: Pose = if (is_start)
        latPoseAt(params.lat_critic_start_root_off + in_block)
    else
        latStateReferenceRoot(state, in_block);
    const layout: robot.LocalLayout = .of(params.lat_bodies);
    const root: u32 = params.lat_reward_root;
    const state_bodies: ImaginedBodies = .{
        .features_at = features_at,
        .root_pose = latPoseAt(params.lat_roots_off + state * block_floats + in_block),
        .root = root,
        .layout = layout,
    };
    const reference_bodies: ImaginedBodies = .{
        .features_at = reference_features_at,
        .root_pose = reference_root,
        .root = root,
        .layout = layout,
    };
    const sink: CriticViewSink = .{ .at = input_at + 2 * f };
    robot.superMimicCriticErrors(ImaginedBodies, CriticViewSink, state_bodies, reference_bodies, root, sink);
}

/// THE REWARD CRITIC's INPUTS AS A BATCH OF ONE COLUMN (`latFoldBatch`): column `column` of every row of the inputs
/// at acts `x_off` - `rows` rows, `in_dim` numbers each (`lat_critic_inputs`' block) - every row counted.
const CriticInputColumn = struct {
    column: u32,

    pub fn count(batch: CriticInputColumn) u32 {
        _ = batch;
        return params.rows;
    }

    pub fn includes(batch: CriticInputColumn, at: u32) bool {
        _ = batch;
        _ = at;
        return true;
    }

    pub fn value(batch: CriticInputColumn, at: u32) f32 {
        return b_acts[params.x_off + at * params.in_dim + batch.column];
    }
};

/// THE REWARD CRITIC's RUNNING NORMALISER, ONE THREAD PER INPUT COLUMN (XMimic's `rn_update`, then `rn_apply`): the
/// `rows` input rows at acts `x_off`, `in_dim` numbers each - every state of a rollout (`lat_critic_inputs`) - folded
/// into each column's running moments at params `y_off`, [count | mean | variance] `in_dim` each, pooled from a count
/// of 0, a mean of 0 and a variance of 1 until they hold `lat_moments_limit` rows (XMimic's stop at 2e8:
/// `latFoldBatch`). Then, from the moments as they stand, the affine the critic's first layer reads its inputs through
/// (`inputAffine`), at params `z_off`, [shift | scale] `in_dim` each:
///
///     shift = mean,   scale = 1 / sqrt(var + eps^2),   eps `lat_norm_epsilon` (XMimic's 1e-2)
///
/// so that the layer reads (x - mean) / sqrt(var + eps^2), XMimic's `rn_apply`: every number of the critic's input -
/// features already in the clips' units, errors in metres, the turn's axes - at its own spread, the epsilon keeping a
/// column that never moves from being read at a spread of nothing. A fold of no rows writes the affine from the
/// moments alone, as a start does.
pub fn lat_critic_moments(id: u32) void {
    const width: u32 = params.in_dim;
    if (id >= width) {
        return;
    }
    const column: u32 = id;
    const batch: CriticInputColumn = .{ .column = column };
    const moments: LatMoments = latFoldBatch(CriticInputColumn, batch, params.y_off + column, width);
    const epsilon: f32 = params.lat_norm_epsilon;
    const spread: f32 = @sqrt(@max(moments.variance, 0.0) + epsilon * epsilon);
    b_params[params.z_off + column] = moments.mean;
    b_params[params.z_off + width + column] = 1.0 / spread;
}

/// The reward's number `number` at step t of row `row` - rolled state t + 1's - from the reward's blocks at acts
/// `numbers_at` (`lat_super_mimic_reward`'s, `lat_steps` x `rows` each, [t][row]).
fn latRewardNumberAt(
    numbers_at: u32,
    number: LatRewardNumber,
    t: u32,
    row: u32,
) f32 {
    const reward_count: u32 = params.lat_steps * params.rows;
    const block_at: u32 = numbers_at + @backingInt(number) * reward_count;
    return b_acts[block_at + t * params.rows + row];
}

/// STEP t's REWARD AS THE POLICY's LOSS CHARGES IT, row `row` - rolled state t + 1's, from the reward's blocks at acts
/// `numbers_at`: the tracking total, the contact term, the joints' excess and the action rate at their weights
/// (`reward_contact_weight`, `reward_joint_limit_weight`, `reward_action_rate_weight`). The one sum the survival's
/// walk (`ImaginedSurvival`) and the reward critic's targets (`lat_critic_rewards`) both read.
fn latStepReward(numbers_at: u32, t: u32, row: u32) f32 {
    const tracking: f32 = latRewardNumberAt(numbers_at, .total, t, row);
    const contact: f32 = params.reward_contact_weight * latRewardNumberAt(numbers_at, .contact, t, row);
    const joint_limit: f32 = params.reward_joint_limit_weight * latRewardNumberAt(numbers_at, .joint_limit, t, row);
    const action_rate: f32 = params.reward_action_rate_weight * latRewardNumberAt(numbers_at, .action_rate, t, row);
    return tracking + contact + joint_limit + action_rate;
}

/// THE REWARD CRITIC's REWARDS ALONG A ROLLOUT, ONE THREAD PER (step, row): step t's reward as the policy's loss
/// counts it (`latStepReward`) times a decision's seconds (`lat_root_seconds`, the root's step over one decision) -
/// XMimic's `reward(...) * CONTROL_DT` - into acts `y_off`, [t][row], for the lambda-returns the critic is fitted to
/// (`value_lambda_combine`). The reward's blocks at acts `x_off`, `lat_steps` x `rows` each; the weights as the
/// survival reads them. Each step's soft done needs no copy: it is the reward's own termination block.
pub fn lat_critic_rewards(id: u32) void {
    const step_count: u32 = params.lat_steps * params.rows;
    if (id >= step_count) {
        return;
    }
    const t: u32 = id / params.rows;
    const row: u32 = id % params.rows;
    b_acts[params.y_off + id] = params.lat_root_seconds * latStepReward(params.x_off, t, row);
}

/// ONE ROW's ROLLOUT AS THE SURVIVAL WALKS IT (`robot.survivalOver`'s steps, `robot.requireSurvivalSteps`): its
/// rolled states' rewards and soft terminations read from the reward's numbers (`lat_super_mimic_reward`'s blocks, from
/// acts `x_off`), each state's survival written to `lat_survival_off` and read back, each termination's gradient
/// written to `lat_termination_gradient_off` in the loss's units. Step t is rolled state t + 1, its numbers at
/// [t][row] of each block.
const ImaginedSurvival = struct {
    row: u32,

    pub fn count(steps: ImaginedSurvival) u32 {
        _ = steps;
        return params.lat_steps;
    }

    /// Step t's reward as the policy's loss charges it, discounted to the rollout's start: its reward
    /// (`latStepReward`) times gamma^t - by products alone, as the reward's gradient takes it
    /// (`lat_super_mimic_reward_bwd`).
    pub fn discountedReward(steps: ImaginedSurvival, t: u32) f32 {
        var discount: f32 = 1;
        var earlier: u32 = 0;
        while (earlier < t) : (earlier += 1) {
            discount *= params.gamma;
        }
        return discount * latStepReward(params.x_off, t, steps.row);
    }

    pub fn softTermination(steps: ImaginedSurvival, t: u32) f32 {
        return latRewardNumberAt(params.x_off, .termination, t, steps.row);
    }

    pub fn survival(steps: ImaginedSurvival, t: u32) f32 {
        return b_acts[params.lat_survival_off + t * params.rows + steps.row];
    }

    pub fn setSurvival(steps: ImaginedSurvival, t: u32, value: f32) void {
        b_acts[params.lat_survival_off + t * params.rows + steps.row] = value;
    }

    /// The return's gradient with respect to step t's termination, times `loss_weight`: the loss's.
    pub fn setTerminationGradient(
        steps: ImaginedSurvival,
        t: u32,
        value: f32,
    ) void {
        b_dacts[params.lat_termination_gradient_off + t * params.rows + steps.row] = params.loss_weight * value;
    }
};

/// THE SURVIVAL ALONG THE POLICY's ROLLOUT, ONE THREAD PER ROW - SuperMimic's equation (1) walked by
/// `robot.survivalOver` over the row's rolled states (`ImaginedSurvival`): each state's survival, the running product
/// of 1 - d over the states before it, and the survival past the horizon after them; then, walking back from the
/// horizon, each termination's gradient - minus its state's survival times the return still to come after it - times
/// `loss_weight`, the loss's weight on the first state's reward (minus a decision's seconds over the rows).
///
/// THE RETURN PAST THE HORIZON, where the reward's critic gives one (`lat_bootstrap_off`; 0 without): its value of the
/// row's last state V(s_H), XMimic's bootstrap. The critic counts each reward times a decision's seconds
/// (`lat_critic_rewards`) and the walk the rewards as they are, so the walk starts from B = gamma^H V(s_H) / dt, dt
/// `lat_root_seconds`; the objective gains alive x B, and every termination's gradient its share of it. The value
/// itself takes the loss's gradient d loss / d V = `loss_weight` x alive x gamma^H / dt - minus alive gamma^H over the
/// rows, XMimic's - written for the critic's backward to carry into the state (`lat_critic_bootstrap_bwd`).
///
/// WITHOUT A CRITIC, the return past the horizon is one number for every row, `lat_horizon_value` in the walk's own
/// units, so the walk starts from B = gamma^H x that - 0 by default, no return past the horizon at all. A constant
/// takes no gradient of its own: it reaches the policy through the terminations alone, each charged its share of it -
/// so a fall anywhere in the rollout costs the return past the horizon besides the rewards it ends.
///
///   reads   acts `x_off` the reward's numbers (`lat_super_mimic_reward`'s blocks, `lat_steps` x `rows` each); the
///           weights (`reward_contact_weight`, `reward_joint_limit_weight`, `reward_action_rate_weight`), `gamma`;
///           acts `lat_bootstrap_off` each row's V(s_H), where given; else `lat_horizon_value`
///   writes  acts `lat_survival_off`: each state's survival [state - 1][row], then the survival past the horizon [row];
///           dacts `lat_termination_gradient_off`: each state's termination's gradient [state - 1][row];
///           dacts `lat_bootstrap_gradient_off`: each row's d loss / d V(s_H), where bootstrapped
pub fn lat_survival(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const steps: ImaginedSurvival = .{ .row = id };
    const bootstrapped: bool = params.lat_bootstrap_off != 0;
    // gamma^H by products alone, the same bits on every device; then the value in the walk's units.
    var horizon_discount: f32 = 1;
    var step: u32 = 0;
    while (step < params.lat_steps) : (step += 1) {
        horizon_discount *= params.gamma;
    }
    const per_value: f32 = if (bootstrapped) horizon_discount / params.lat_root_seconds else 0;
    const value: f32 = if (bootstrapped) b_acts[params.lat_bootstrap_off + id] else 0;
    // Without a critic, the one return past the horizon every row shares, discounted to the rollout's start.
    const constant_bootstrap: f32 = horizon_discount * params.lat_horizon_value;
    const bootstrap: f32 = if (bootstrapped) per_value * value else constant_bootstrap;
    const alive: f32 = robot.survivalOver(ImaginedSurvival, steps, bootstrap);
    b_acts[params.lat_survival_off + params.lat_steps * params.rows + id] = alive;
    if (bootstrapped) {
        b_dacts[params.lat_bootstrap_gradient_off + id] = params.loss_weight * alive * per_value;
    }
}

/// THE REWARD's GRADIENT INTO AN IMAGINED STATE AND ITS ROOT (`lat_super_mimic_reward_bwd`): the sink
/// `robot.superMimicTrackingBackward` writes each body's world gradients to, for a character read as `ImaginedBodies`
/// reads one - each body's gradient taken back through how it hangs in the world, P + R p, R fromTwoAxis(axes), R v
/// and R w (with P's height the root's height feature):
///
///     to a body's features     R^T g of its position's, velocity's and angular velocity's gradients; its two axes
///                              through `zm.fromTwoAxisBackward`, from R^T its rotation's gradient - each feature's
///                              gradient times its spread, so in the normaliser's units, added into the state's
///     to the root's place      every body's position gradient, the root's own included: every body hangs from it -
///                              across the floor to the pose, the height to the root's height feature
///     to the root's turn       every body's rotation gradient, the root's own included, and (R u) x g for each R u
///                              that turns with the root - a position from it, a velocity, an angular velocity
///
/// The root's two are gathered over the bodies and written once, by `finish`.
const ImaginedBodiesGradient = struct {
    bodies: ImaginedBodies,
    /// Where the state's features' gradient starts in the gradients, the normaliser's units.
    gradient_at: u32,
    /// The root's place's gradient in the world's axes, its height included; its turn's, a rotation vector in the
    /// world's axes.
    root_place: Vec = vec_zero,
    root_turn: Vec = vec_zero,

    /// A raw feature's gradient, into the state's - times the feature's spread, into the normaliser's units.
    fn addFeature(sink: *ImaginedBodiesGradient, column: u32, raw_gradient: f32) void {
        const f: u32 = params.lat_features;
        const spread: f32 = b_acts[params.norm_off + f + column];
        b_dacts[sink.gradient_at + column] += raw_gradient * spread;
    }

    /// Three raw features' gradients from `column`, into the state's.
    fn addFeatures(sink: *ImaginedBodiesGradient, column: u32, raw_gradient: Vec) void {
        // At indices known when compiling: a vector's lane is chosen by one.
        inline for (0..3) |number| {
            sink.addFeature(column + @as(u32, number), raw_gradient[number]);
        }
    }

    /// A gradient of something R turns - `in_root_frame` as the features hold it - to the root's turn, and through
    /// R^T into the features from `column`.
    fn addTurned(
        sink: *ImaginedBodiesGradient,
        column: u32,
        gradient: Vec,
    ) void {
        const rotation: Quat = sink.bodies.root_pose.rot;
        const in_root_frame: Vec = latRawFeatureVec(sink.bodies.features_at, column);
        sink.root_turn += cross(rotate(rotation, in_root_frame), gradient);
        sink.addFeatures(column, rotate(conjugate(rotation), gradient));
    }

    pub fn addPosition(
        sink: *ImaginedBodiesGradient,
        body: usize,
        gradient: Vec,
    ) void {
        sink.root_place += gradient;
        if (body == sink.bodies.root) {
            return;
        }
        const feature_body: u32 = @intCast(body - 1);
        sink.addTurned(3 * feature_body, gradient);
    }

    pub fn addRotation(
        sink: *ImaginedBodiesGradient,
        body: usize,
        gradient: Vec,
    ) void {
        sink.root_turn += gradient;
        if (body == sink.bodies.root) {
            return;
        }
        const feature_body: u32 = @intCast(body - 1);
        const axes_at: u32 = sink.bodies.layout.rotations_at + 6 * feature_body;
        var axes: [6]f32 = undefined;
        var number: u32 = 0;
        while (number < 6) : (number += 1) {
            axes[number] = latRawFeature(sink.bodies.features_at, axes_at + number);
        }
        const in_root_frame: Vec = rotate(conjugate(sink.bodies.root_pose.rot), gradient);
        const axes_gradient: [6]f32 = fromTwoAxisBackward(axes, in_root_frame);
        number = 0;
        while (number < 6) : (number += 1) {
            sink.addFeature(axes_at + number, axes_gradient[number]);
        }
    }

    pub fn addVelocity(
        sink: *ImaginedBodiesGradient,
        body: usize,
        gradient: Vec,
    ) void {
        const feature_body: u32 = @intCast(body - 1);
        sink.addTurned(sink.bodies.layout.velocities_at + 3 * feature_body, gradient);
    }

    pub fn addAngular(
        sink: *ImaginedBodiesGradient,
        body: usize,
        gradient: Vec,
    ) void {
        const feature_body: u32 = @intCast(body - 1);
        sink.addTurned(sink.bodies.layout.angular_at + 3 * feature_body, gradient);
    }

    /// The root's gathered gradient: its height into the root's height feature, and its pose's - `zm.PoseGradient`'s
    /// order, as the root's chain carries one (`lat_root_gradient_numbers`): the position's three in the world's axes -
    /// its height 0, being the height feature's - then the turn's three in the root's own frame.
    fn rootPoseGradient(sink: *ImaginedBodiesGradient) [lat_root_gradient_numbers]f32 {
        const root_feature_body: u32 = sink.bodies.root - 1;
        sink.addFeature(sink.bodies.layout.heights_at + root_feature_body, sink.root_place[2]);
        const turn_in_root_frame: Vec = rotate(conjugate(sink.bodies.root_pose.rot), sink.root_turn);
        return .{
            sink.root_place[0],
            sink.root_place[1],
            0,
            turn_in_root_frame[0],
            turn_in_root_frame[1],
            turn_in_root_frame[2],
        };
    }

    /// The root's gathered gradient (`rootPoseGradient`), its pose's written at `pose_gradient_at`.
    fn finish(sink: *ImaginedBodiesGradient, pose_gradient_at: u32) void {
        const pose_gradient: [lat_root_gradient_numbers]f32 = sink.rootPoseGradient();
        var number: u32 = 0;
        while (number < lat_root_gradient_numbers) : (number += 1) {
            b_dacts[pose_gradient_at + number] = pose_gradient[number];
        }
    }

    /// The root's gathered gradient (`rootPoseGradient`), its pose's added to what is at `pose_gradient_at`: a second
    /// gradient of a state whose own the reward's backward wrote there (`lat_critic_bootstrap_bwd`).
    fn finishAdding(sink: *ImaginedBodiesGradient, pose_gradient_at: u32) void {
        const pose_gradient: [lat_root_gradient_numbers]f32 = sink.rootPoseGradient();
        var number: u32 = 0;
        while (number < lat_root_gradient_numbers) : (number += 1) {
            b_dacts[pose_gradient_at + number] += pose_gradient[number];
        }
    }
};

/// THE BOUNDED DISTANCE's GRADIENT AT ONE STATE OF ONE ROW, for a row of the policy's batch inside a return
/// (`lat_super_mimic_reward_bwd`): the state's features at acts `x_off` + `features_at` against its goal's at acts
/// `t_off` + `features_at`, `feature_count` of each, their difference d = z - g, its gradient added at dacts `dx_off` +
/// `features_at`. Near the reference the cost is SuperTrack's squared distance, a mean over the batch's rows and
/// features; far from it, it grows only linearly - a pseudo-Huber cost of the state's whole distance |d|, at the scale
/// s (`lat_distance_scale`), times the weight w (`lat_distance_weight`):
///
///     cost        w 2 s^2 (sqrt(1 + |d|^2 / s^2) - 1) / (rows f)     about w |d|^2 / (rows f) where |d| << s
///     gradient    w 2 d / ((rows f) sqrt(1 + |d|^2 / s^2))            its length about w 2 s / (rows f) where |d| >> s
///
/// So a state far from its reference pulls back toward it at a bounded strength, however far it is - a character
/// lying on the floor no more than one stumbling - while near the reference the pull is SuperTrack's. Each sum runs
/// over the features in their order.
fn latBoundedDistanceBackward(features_at: u32, feature_count: u32) void {
    const states_at: u32 = params.x_off + features_at;
    const goals_at: u32 = params.t_off + features_at;
    var square_sum: f32 = 0;
    var feature: u32 = 0;
    while (feature < feature_count) : (feature += 1) {
        const difference: f32 = b_acts[states_at + feature] - b_acts[goals_at + feature];
        square_sum += difference * difference;
    }
    const scale: f32 = params.lat_distance_scale;
    const value_count: f32 = _f32(params.rows * feature_count);
    const growth: f32 = sqrt(1.0 + square_sum / (scale * scale));
    const coefficient: f32 = 2.0 * params.lat_distance_weight / (value_count * growth);
    const gradient_at: u32 = params.dx_off + features_at;
    feature = 0;
    while (feature < feature_count) : (feature += 1) {
        const difference: f32 = b_acts[states_at + feature] - b_acts[goals_at + feature];
        b_dacts[gradient_at + feature] += coefficient * difference;
    }
}

/// THE REWARD's GRADIENT IN IMAGINATION, ONE THREAD PER (row, state) of a rollout - `lat_super_mimic_reward`'s
/// backward: the gradient of SuperMimic's total at state k, times `loss_weight`, the discount gamma^(k - 1) (`gamma`,
/// a decision's) and the state's survival c_k (`lat_survival_off`, as `lat_survival` wrote it), through the bodies
/// posed from the state's features and the root imagined at decision k (`ImaginedBodiesGradient`), the reference held
/// still - and where they are charged, the contact term's and the joint limits' at their weights
/// (`robot.superMimicContactBackward`, `robot.superMimicBodiesLimitBackward`). `loss_weight` is what the loss's
/// gradient is per unit of the first state's reward: for a policy whose loss is minus the discounted reward, a mean
/// over the rows, minus the decision's seconds over the rows - SuperMimic charges each step's reward times its seconds.
///
/// SuperMimic's equation (1) counts a state's reward as far as the character lived to reach it, so the reward's
/// gradient weighs c_k; and the state's own soft termination takes the gradient the survival's walk gave it
/// (`lat_termination_gradient_off`, in the loss's units already), onto the root's height and turn
/// (`robot.superMimicSoftTerminationBackward`) - how much return a fall there would cost, pulling the root away from
/// it. Without the survival's blocks (offsets of 0) every state weighs 1 and no termination is charged.
///
/// A ROW INSIDE A RETURN, where the batch flags them (`lat_distance_rows_off`), takes the bounded distance's gradient
/// in place of all of this (`latBoundedDistanceBackward`): far from its reference the reward is flat and its survival
/// near 0, and the distance points back from anywhere. Its root's pose takes no gradient, so the root's chain carries
/// nothing of it.
///
///   reads   as `lat_super_mimic_reward` does, the survival's blocks (`lat_survival_off`,
///           `lat_termination_gradient_off`), and the rows' flags (`lat_distance_rows_off`)
///   adds    to dacts `dx_off`: the states' features' gradient, [state - 1][row][feature] in the normaliser's units
///   writes  dacts `dy_off`: the root's pose's gradient at each state, [state - 1][row][`lat_root_gradient_numbers`],
///           for the root's chain to carry (`lat_root_bwd`)
pub fn lat_super_mimic_reward_bwd(id: u32) void {
    const reward_count: u32 = params.lat_steps * params.rows;
    if (id >= reward_count) {
        return;
    }
    const f: u32 = params.lat_features;
    const row: u32 = id % params.rows;
    const state: u32 = id / params.rows + 1;
    const features_in_block: u32 = id * f;
    const pose_gradient_at: u32 = params.dy_off + id * lat_root_gradient_numbers;
    // A row inside a return: the bounded distance's gradient, and none for the root's pose.
    const has_distance_rows: bool = params.lat_distance_rows_off != 0;
    const is_distance_row: bool = has_distance_rows and b_acts[params.lat_distance_rows_off + row] != 0;
    if (is_distance_row) {
        latBoundedDistanceBackward(features_in_block, f);
        var number: u32 = 0;
        while (number < lat_root_gradient_numbers) : (number += 1) {
            b_dacts[pose_gradient_at + number] = 0;
        }
        return;
    }
    // The state's discount, gamma^(k - 1) - the first rolled state's reward charged whole - by products alone, the same
    // bits on every device.
    var discount: f32 = 1;
    var earlier_state: u32 = 1;
    while (earlier_state < state) : (earlier_state += 1) {
        discount *= params.gamma;
    }
    // The state's survival: the share of its reward the loss counts (`lat_survival`).
    const weighs_survival: bool = params.lat_survival_off != 0;
    const survival: f32 = if (weighs_survival) b_acts[params.lat_survival_off + id] else 1;
    const discounted_weight: f32 = params.loss_weight * discount;
    const total_gradient: f32 = discounted_weight * survival;
    const block_floats: u32 = params.rows * lat_root_pose_numbers;
    const in_block: u32 = row * lat_root_pose_numbers;
    const layout: robot.LocalLayout = .of(params.lat_bodies);
    const root: u32 = params.lat_reward_root;
    const imagined: ImaginedBodies = .{
        .features_at = params.x_off + features_in_block,
        .root_pose = latPoseAt(params.lat_roots_off + state * block_floats + in_block),
        .root = root,
        .layout = layout,
    };
    const reference: ImaginedBodies = .{
        .features_at = params.t_off + features_in_block,
        .root_pose = latStateReferenceRoot(state, in_block),
        .root = root,
        .layout = layout,
    };
    const scales: robot.SuperMimicScales = latRewardScales();
    var sink: ImaginedBodiesGradient = .{ .bodies = imagined, .gradient_at = params.dx_off + features_in_block };
    robot.superMimicTrackingBackward(
        ImaginedBodies,
        *ImaginedBodiesGradient,
        imagined,
        reference,
        root,
        scales,
        total_gradient,
        &sink,
    );
    // The contact term's, where it is charged, at its weight in the reward.
    const charges_contact: bool = params.lat_contacts_off != 0;
    if (charges_contact) {
        const reference_contacts: [2]f32 = latReferenceContacts(id);
        const contact_gradient: f32 = total_gradient * scales.contact_weight;
        robot.superMimicContactBackward(
            ImaginedBodies,
            *ImaginedBodiesGradient,
            imagined,
            latContactFeet(id),
            reference_contacts,
            scales,
            contact_gradient,
            &sink,
        );
    }
    // The joint limits', where they are charged, at their weight: each limited body's rotation and its parent's.
    const charges_limits: bool = params.lat_limits_off != 0;
    if (charges_limits) {
        const limits: ImaginedLimits = .{ .at = params.lat_limits_off };
        const limit_gradient: f32 = total_gradient * scales.joint_limit_weight;
        robot.superMimicBodiesLimitBackward(
            ImaginedBodies,
            ImaginedLimits,
            *ImaginedBodiesGradient,
            imagined,
            limits,
            limit_gradient,
            &sink,
        );
    }
    // The soft termination's, where the survival's walk charged it: the return a fall here would cost, onto the root.
    const charges_termination: bool = params.lat_termination_gradient_off != 0;
    if (charges_termination) {
        const termination_gradient: f32 = b_dacts[params.lat_termination_gradient_off + id];
        robot.superMimicSoftTerminationBackward(
            ImaginedBodies,
            *ImaginedBodiesGradient,
            imagined,
            reference,
            root,
            latSoftFall(),
            termination_gradient,
            &sink,
        );
    }
    sink.finish(pose_gradient_at);
}

/// The gradient of the critic's input's view (`robot.superMimicCriticErrorsBackward`'s source): the view's numbers'
/// gradients in dacts from `at`, the first of them.
const CriticViewGradient = struct {
    at: u32,

    pub fn get(gradients: CriticViewGradient, index: usize) f32 {
        const number: u32 = @intCast(index);
        return b_dacts[gradients.at + number];
    }
};

/// THE BOOTSTRAP's GRADIENT INTO THE ROLLOUT's LAST STATE, ONE THREAD PER ROW (`LatentKit.bootstrapGrad`): the
/// gradient of the reward critic's input at state H - its backward from the value's gradient (`lat_survival`), its
/// weights held - at dacts `lat_critic_input_gradient_off`, [row][`latCriticWidth`], taken into what the input was
/// made of at that state (`lat_critic_inputs`):
///
///     features   the state's own, in the normaliser's units: added to the state's gradient, [row][f] at dacts
///                `dx_off`
///     goal       the reference past the horizon: held - nothing
///     view       back through the view (`robot.superMimicCriticErrorsBackward`) into the state's bodies, posed from
///                its features and hung from the root imagined at decision H (`ImaginedBodiesGradient`), the reference
///                at the state's own frame held: their features' gradient added to the state's, and the root's pose's
///                added to the reward's at that state ([row][`lat_root_gradient_numbers`] at dacts `dy_off`), which
///                the root's chain reads next (`lat_root_bwd`)
///
///   reads   acts `z_off` the imagined states [state - 1][row][f], `goals_off` the goals, the roots' and the goal
///           roots' blocks (`lat_roots_off`, `lat_goal_roots_off`), the normaliser (`norm_off`); the model's bodies and
///           root (`lat_bodies`, `lat_reward_root`)
pub fn lat_critic_bootstrap_bwd(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const f: u32 = params.lat_features;
    const row: u32 = id;
    const state: u32 = params.lat_steps;
    const width: u32 = latCriticWidth(f, params.lat_bodies);
    const input_gradient_at: u32 = params.lat_critic_input_gradient_off + row * width;
    const features_gradient_at: u32 = params.dx_off + row * f;
    // The state's own features, as the input holds them: their gradient as it is.
    var column: u32 = 0;
    while (column < f) : (column += 1) {
        b_dacts[features_gradient_at + column] += b_dacts[input_gradient_at + column];
    }
    // The view: back through the state's bodies, against the reference at its frame - the goal the decision before
    // aimed at, hung from its own root, as the input read it.
    const block_floats: u32 = params.rows * lat_root_pose_numbers;
    const in_block: u32 = row * lat_root_pose_numbers;
    const state_in_block: u32 = (state - 1) * params.rows + row;
    const layout: robot.LocalLayout = .of(params.lat_bodies);
    const root: u32 = params.lat_reward_root;
    const state_bodies: ImaginedBodies = .{
        .features_at = params.z_off + state_in_block * f,
        .root_pose = latPoseAt(params.lat_roots_off + state * block_floats + in_block),
        .root = root,
        .layout = layout,
    };
    const reference_bodies: ImaginedBodies = .{
        .features_at = params.goals_off + state_in_block * f,
        .root_pose = latStateReferenceRoot(state, in_block),
        .root = root,
        .layout = layout,
    };
    const view_gradients: CriticViewGradient = .{ .at = input_gradient_at + 2 * f };
    var sink: ImaginedBodiesGradient = .{ .bodies = state_bodies, .gradient_at = features_gradient_at };
    robot.superMimicCriticErrorsBackward(
        ImaginedBodies,
        CriticViewGradient,
        *ImaginedBodiesGradient,
        state_bodies,
        reference_bodies,
        root,
        view_gradients,
        &sink,
    );
    sink.finishAdding(params.dy_off + row * lat_root_gradient_numbers);
}

/// THE TILT's TWO SOURCES AGAINST WHAT HAPPENED (`LatentKit.recordWorldModelInReward`), ONE THREAD PER (row, state) of
/// the world model's rollout over a window's recorded actions, k = 1 .. `lat_steps`: the world's up as the root at
/// state k sees it, two ways - the state's `up` feature as the world model predicted it (from `lat_up_column`, out of
/// the normaliser's units), and the world's up turned into the frame of the root integrated through the rollout from
/// the predicted velocities (roots[k]) - each against the recorded state's `up` feature. Each error is the distance
/// between the two directions: about the angle between them, in radians, for a small one, and 2 for opposite ones.
/// The world's up is the features' own: z, as robot_track writes the `up` feature (`robot_track.local`).
///
///   reads   acts `x_off` the predicted states and `t_off` the recorded ones, both [state - 1][row][feature] in the
///           normaliser's units at `norm_off`; the roots' block (`lat_roots_off`)
///   writes  acts `y_off`: two blocks of [state - 1][row] - the predicted feature's error, then the integrated root's
pub fn lat_world_tilt(id: u32) void {
    const tilt_count: u32 = params.lat_steps * params.rows;
    if (id >= tilt_count) {
        return;
    }
    const f: u32 = params.lat_features;
    const row: u32 = id % params.rows;
    const state: u32 = id / params.rows + 1;
    // The thread's states: id = (state - 1) rows + row, so both are `id` rows of features into their blocks.
    const features_in_block: u32 = id * f;
    const predicted_up: Vec = latRawFeatureVec(params.x_off + features_in_block, params.lat_up_column);
    const recorded_up: Vec = latRawFeatureVec(params.t_off + features_in_block, params.lat_up_column);
    const block_floats: u32 = params.rows * lat_root_pose_numbers;
    const root: Pose = latPoseAt(params.lat_roots_off + state * block_floats + row * lat_root_pose_numbers);
    const world_up: Vec = vec(0, 0, 1);
    const integrated_up: Vec = rotate(conjugate(root.rot), world_up);
    b_acts[params.y_off + id] = length3(predicted_up - recorded_up);
    b_acts[params.y_off + tilt_count + id] = length3(integrated_up - recorded_up);
}

/// THE WORLD MODEL's WINDOWS CUT WHERE THEY LEAVE THEIR FIRST RECORD's SEGMENT, ONE THREAD PER VALUE
/// (`LatentKit.cutWindows`): predictions over a window's recorded actions, [block][row][number] at acts `x_off` -
/// `lat_steps` blocks of `rows` rows of `count` numbers, a block `col` of the window's steps (1 for the world model's
/// steps, a skip's span for the skip model's jumps) - each made its target, laid out alike at acts `t_off`, where its
/// block is past its row's count (`isCountedBlock`, the counts at acts `mask_off`). Its error is then exactly 0 in
/// every loss, gradient and log that reads the two; the counted blocks are left as they were predicted.
pub fn lat_world_cut(id: u32) void {
    const value_count: u32 = params.lat_steps * params.rows * params.count;
    if (id >= value_count) {
        return;
    }
    const row: u32 = (id / params.count) % params.rows;
    const block: u32 = id / (params.count * params.rows);
    if (isCountedBlock(params.mask_off, row, block, params.col)) {
        return;
    }
    b_acts[params.x_off + id] = b_acts[params.t_off + id];
}

/// Chris Wellons' lowbias32: a well-mixed 32-bit integer hash.
fn latHash(input: u32) u32 {
    var x: u32 = input;
    x ^= x >> 16;
    x *%= 0x7feb352d;
    x ^= x >> 15;
    x *%= 0x846ca68b;
    x ^= x >> 16;
    return x;
}

/// Exploration noise, identical on every device: an integer hash of (seed, row, column) - shifts,
/// xors and wrapping multiplies, the same bits on any GPU - turned into four uniforms from its top 24
/// bits (exact as floats), summed, centred and scaled by sqrt(3): mean 0, variance 1, bounded at
/// +-3.46 (Irwin-Hall, rather than Box-Muller, whose log and cos GPUs may round differently). Plain
/// Zig, so the CPU reference calls THIS function too - no copy to drift.
pub fn latNoise(seed: u32, row: u32, column: u32) f32 {
    const key: u32 = latHash(seed ^ latHash(row *% 0x9e3779b9 +% column));
    var sum: f32 = 0.0;
    var i: u32 = 0;
    while (i < 4) : (i += 1) {
        const bits: u32 = latHash(key +% i *% 0x85ebca6b) >> 8;
        sum += _f32(bits) * (1.0 / 16777216.0);
    }
    return (sum - 2.0) * 1.7320508;
}

/// A hashed STANDARD NORMAL number for (`row`, `column`) under `seed`, by the Box-Muller transform (Box and Muller,
/// 1958): from two hashed uniforms, u1 in (0, 1] and u2 in [0, 1), each its hash's top 24 bits as a fraction,
///
///     n = sqrt(-2 ln u1) cos(2 pi u2)
///
/// is exactly N(0, 1) for exact uniforms - its square's half an exponential variable, its angle uniform - where
/// `latNoise`'s sum of four uniforms only matches a normal's mean and variance. With 24-bit uniforms its tails end at
/// sqrt(2 ln 2^24) = 5.77 standard deviations. The Control Operators flow's noise is the reference's `torch.randn`:
/// the source of every sample and the noise on the previous pose. A logarithm and a cosine round differently on
/// different devices - the last bits of a draw, not its distribution.
pub fn latGaussian(seed: u32, row: u32, column: u32) f32 {
    const key: u32 = latHash(seed ^ latHash(row *% 0x9e3779b9 +% column));
    const radius_bits: u32 = latHash(key) >> 8;
    const angle_bits: u32 = latHash(key +% 0x85ebca6b) >> 8;
    const radius_uniform: f32 = (_f32(radius_bits) + 1.0) * (1.0 / 16777216.0);
    const angle_uniform: f32 = _f32(angle_bits) * (1.0 / 16777216.0);
    const radius: f32 = sqrt(-2.0 * ln(radius_uniform));
    const angle_rad: f32 = 2.0 * pi * angle_uniform;
    return radius * cosRad(angle_rad);
}

/// A hashed UNIFORM number in [0, 1) for `row` under `seed`: the hash's top 24 bits, as a fraction - every value a
/// multiple of 2^-24, each equally likely. (The flow's training times.)
pub fn latUniform(seed: u32, row: u32) f32 {
    const bits: u32 = latHash(seed ^ latHash(row *% 0x9e3779b9)) >> 8;
    return _f32(bits) * (1.0 / 16777216.0);
}

/// A different seed for every step of the rollout, from one seed per training step.
pub fn latStepSeed(seed: u32, step: u32) u32 {
    return latHash(seed +% step *% 0x27d4eb2f);
}

/// A NUMBER's SHARE OF THE ACTION FILTER (`lat_act`, `lat_act_bwd`): an action holds the joints' offsets first, then
/// each limb's stiffness - its last `lat_stiffness_count` numbers - and each kind is smoothed at its own share,
/// `lat_filter` for the offsets, `lat_stiffness_filter` for the stiffnesses (as the device's `filter_actions` chooses).
fn latFilterShare(number: u32) f32 {
    const offset_count: u32 = params.count - params.lat_stiffness_count;
    return if (number < offset_count) params.lat_filter else params.lat_stiffness_filter;
}

/// THE ACTION GIVEN from what a policy chose, for row `row`'s action number `number` - THE ACTION FILTER: the physics
/// is given a blend of the choice and of the action it was given at the decision before,
///
///     given = share x chosen  +  (1 - share) x the previous action
///
/// the number's share its kind's (`latFilterShare`), the previous action read at `lat_prev_action`, rows
/// `lat_prev_action_stride` apart. At a share of 1 the choice itself, exactly. The one definition of the blend: what
/// imagination writes (`lat_act`), and what a label is compared with (`latLabelDifference`).
fn latGivenAction(chosen: f32, row: u32, number: u32) f32 {
    const share: f32 = latFilterShare(number);
    if (share == 1.0) {
        return chosen;
    }
    // The action filter: this number's share of the new action, the rest of the action applied before it.
    const previous_at: u32 = params.lat_prev_action + row * params.lat_prev_action_stride + number;
    const previous: f32 = b_acts[previous_at];
    const kept_share: f32 = 1.0 - share;
    const new_part: f32 = share * chosen;
    const kept_part: f32 = kept_share * previous;
    return new_part + kept_part;
}

/// The policy's action into its row: `lat_scale * raw` into the wide row's action columns, so the
/// world model's next step reads the action the policy just chose. `raw` is the policy's output,
/// contiguous at `x_off` (`count` per row); the action columns start at `y_off`, rows `stride` apart.
/// One thread per (row, action). With `lat_sigma` > 0 the action carries exploration noise,
/// `lat_scale * (raw + lat_sigma * latNoise(lat_seed, row, action))` - the policy learns corrections
/// that still work when it cannot act exactly as it meant to.
///
/// THE ACTION FILTER, with `lat_filter` below 1: the physics is given a blend of what the policy chose and what it was
/// given at the previous decision, so imagination writes the same blend (`latGivenAction`) -
///
///     action = lat_filter x lat_scale x (raw + noise)  +  (1 - lat_filter) x the previous action
///
/// the previous action read at `lat_prev_action`, rows `lat_prev_action_stride` apart: the previous step's action
/// columns in its wide row, or, at a window's first step, the action given before the window began. The world model
/// then reads the action the physics would be given. At 1 the action is written as it always was, exactly.
pub fn lat_act(id: u32) void {
    if (id >= params.rows * params.count) {
        return;
    }
    const r: u32 = id / params.count;
    const j: u32 = id % params.count;
    const raw_at: u32 = params.x_off + r * params.count + j;
    const raw: f32 = b_acts[raw_at];
    const noise: f32 = latNoise(params.lat_seed, r, j);
    const scaled_noise: f32 = params.lat_sigma * noise;
    const noisy: f32 = raw + scaled_noise;
    const chosen: f32 = params.lat_scale * noisy;
    const written_at: u32 = params.y_off + r * params.stride + j;
    b_acts[written_at] = latGivenAction(chosen, r, j);
}

/// The action's gradient back to the policy's raw output: `d raw = lat_scale * d action +
/// lat_penalty * raw` (with the action filter, the action's carried gradient - below). The first term undoes
/// `lat_act`'s scale; the second is the action price's gradient (mean raw^2, times its weight). The noise was ADDED,
/// so it contributes nothing here. Beside them, the smoothness's pull toward the neighbours (`lat_smooth`) and, where
/// the policy's loss is SuperMimic's reward, its action rate's (`lat_rate_previous`, `lat_rate_next`), each pair
/// weighed by the survival of the state it is charged in (`lat_rate_survival_off`) - but for a row inside a return,
/// learned under the distance (`lat_distance_rows_off`), whose pairs are charged whole: the survival is near 0 there,
/// and a way back learned without the action rate would be learned without its smoothness.
/// `d action` is the world model's input gradient in its action columns (from `dx_off`, rows `stride`
/// apart - the input-gradient block's width, not the wide row's); `raw` the policy's output
/// (contiguous at `x_off`); `d raw` written contiguous at `dy_off`. One thread per (row, action).
pub fn lat_act_bwd(id: u32) void {
    if (id >= params.rows * params.count) {
        return;
    }
    const r: u32 = id / params.count;
    const j: u32 = id % params.count;
    const action_gradient_at: u32 = params.dx_off + r * params.stride + j;
    const d_action: f32 = b_dacts[action_gradient_at];
    const raw_at: u32 = params.x_off + r * params.count + j;
    const raw: f32 = b_acts[raw_at];
    // Smoothness: this step's action is pulled toward its neighbours in the window - the gradient of
    // w |a_k - a_(k-1)|^2 summed over the window, from the pair before and the pair after. A missing
    // neighbour's offset is this step's own, contributing exactly zero.
    const before_at: u32 = params.lat_prev + r * params.count + j;
    const after_at: u32 = params.lat_next + r * params.count + j;
    const before: f32 = b_acts[before_at];
    const after: f32 = b_acts[after_at];
    const pull_from_before: f32 = raw - before;
    const pull_from_after: f32 = raw - after;
    const smooth: f32 = params.lat_smooth * (pull_from_before + pull_from_after);
    // SuperMimic's ACTION RATE, where the policy's loss is the reward: the squared change of the raw action since the
    // decision before, each pair charged as part of the reward of the state its later action leads to - so this action
    // is pulled toward the one before at `lat_rate_previous`, toward the one after at `lat_rate_next` (0 at the
    // window's last decision). At the window's first decision the action before is the one given before the window,
    // in the given action's units: over `lat_scale`, the raw action's.
    const starts_window: bool = params.lat_rate_start_off != 0;
    const given_before: f32 = if (starts_window) b_acts[params.lat_rate_start_off + r * params.count + j] else 0;
    const rate_before: f32 = if (starts_window) given_before / params.lat_scale else before;
    const pull_from_rate_before: f32 = raw - rate_before;
    // Each pair counts as far as the character lived to reach the state it is charged in (`lat_survival`): the pull
    // toward the action before weighs the survival of the state this decision leads to - [state - 1][row] at
    // `lat_rate_survival_off` - and the pull toward the action after that of the state after it, a block of rows on.
    // 0, none: both at 1 - and both at 1 for a row inside a return, learned under the distance, which no survival
    // weighs.
    const has_distance_rows: bool = params.lat_distance_rows_off != 0;
    const is_distance_row: bool = has_distance_rows and b_acts[params.lat_distance_rows_off + r] != 0;
    const weighs_survival: bool = params.lat_rate_survival_off != 0 and !is_distance_row;
    const has_pair_after: bool = params.lat_rate_next != 0;
    const survival_at: u32 = params.lat_rate_survival_off + r;
    const survival_before: f32 = if (weighs_survival) b_acts[survival_at] else 1;
    const survival_after: f32 = if (weighs_survival and has_pair_after) b_acts[survival_at + params.rows] else 1;
    const pair_before: f32 = params.lat_rate_previous * survival_before * pull_from_rate_before;
    const pair_after: f32 = params.lat_rate_next * survival_after * pull_from_after;
    const rate: f32 = pair_before + pair_after;
    // The action price's gradient: the raw output's own size, priced.
    const price_gradient: f32 = params.lat_penalty * raw;
    // What the next decision's policy, reading this action as the one applied before it, sends back to it.
    const reads_applied: bool = params.lat_applied_gradient != 0;
    const from_policy_at: u32 = params.lat_applied_gradient + r * params.count + j;
    const from_policy: f32 = if (reads_applied) b_dacts[from_policy_at] else 0.0;
    const raw_gradient_at: u32 = params.dy_off + r * params.count + j;
    // This number's share, the same at every step: a number at 1 never reads or leaves a carry.
    const share: f32 = latFilterShare(j);
    if (share == 1.0) {
        const action_gradient: f32 = d_action + from_policy;
        const through_action: f32 = params.lat_scale * action_gradient;
        b_dacts[raw_gradient_at] = through_action + price_gradient + smooth + rate;
        return;
    }
    // THE ACTION FILTER (`lat_act`): a step's action feeds the next step's by (1 - lat_filter), so the action's whole
    // gradient is its own plus (1 - lat_filter) x the next step's whole gradient. The backward runs the steps last to
    // first, so the CARRY at `lat_carry` holds the next step's whole gradient when this step reads it (zero before the
    // window's last step), and leaves this step's for the one before. The raw output's share of the action is
    // lat_filter x lat_scale.
    const carry_at: u32 = params.lat_carry + r * params.count + j;
    const kept_share: f32 = 1.0 - share;
    const later_whole_gradient: f32 = b_dacts[carry_at];
    const carried: f32 = kept_share * later_whole_gradient;
    const own_and_carried: f32 = d_action + carried;
    const whole_gradient: f32 = own_and_carried + from_policy;
    b_dacts[carry_at] = whole_gradient;
    const raw_share: f32 = share * params.lat_scale;
    const through_action: f32 = raw_share * whole_gradient;
    b_dacts[raw_gradient_at] = through_action + price_gradient + smooth + rate;
}

// -- THE POLICY LEARNING FROM LABELS --
//
// A LABEL is an action recorded where a teacher acted - a planner following its plan - kept with the state it was
// taken from. The policy learns it by behaviour cloning: at that state, the action the policy would give is pulled
// toward the label. Nothing is rolled and no world model is read: one decision, one squared distance.

/// HOW FAR THE POLICY IS FROM A LABEL, for row `row`'s action number `number`: the action the policy would give - its
/// raw output at acts `x_off` (packed, `count` a row) scaled by `lat_scale`, through the action filter
/// (`latGivenAction`), with no exploration - less the label: the row's recorded action, at acts `t_off`, rows `stride`
/// apart.
fn latLabelDifference(row: u32, number: u32) f32 {
    const raw: f32 = b_acts[params.x_off + row * params.count + number];
    const chosen: f32 = params.lat_scale * raw;
    const given: f32 = latGivenAction(chosen, row, number);
    const label: f32 = b_acts[params.t_off + row * params.stride + number];
    return given - label;
}

/// THE LABELS' GRADIENT AT THE POLICY's RAW OUTPUT, one thread per (row, action number). The loss is the mean, over
/// `rows` x `count` numbers, of the squared distance between the action the policy would give and the label
/// (`latLabelDifference`), times `loss_weight`:
///
///     d loss / d given  =  loss_weight x 2 (given - label) / (rows x count)        (a mean squared error's: `mse_bwd`)
///     d loss / d raw    =  share x lat_scale x d loss / d given                    (`latGivenAction`, backward)
///
/// The raw output's part of the given action is its number's share of the filter times the scale. The action given
/// before is the blend's other part and takes no gradient: one decision is learned, so nothing is carried from a
/// later one (`lat_act_bwd` carries a window's). Into dacts `dy_off`, packed `count` a row.
pub fn lat_label_bwd(id: u32) void {
    if (id >= params.rows * params.count) {
        return;
    }
    const row: u32 = id / params.count;
    const number: u32 = id % params.count;
    const difference: f32 = latLabelDifference(row, number);
    const number_count: f32 = _f32(params.rows * params.count);
    const unweighted_gradient: f32 = 2.0 * difference / number_count;
    const given_gradient: f32 = unweighted_gradient * params.loss_weight;
    const raw_share: f32 = latFilterShare(number) * params.lat_scale;
    b_dacts[params.dy_off + row * params.count + number] = raw_share * given_gradient;
}

// -- SUPERTRACK'S FAILURE BARRIER --
//
// The task's failure rule is a cliff: one step the character is tracking, the next its episode is lost - and a
// pathwise gradient through the world model cannot see a cliff coming. The barrier puts a slope in front of it, in the
// loss the policy learns from: at every step of the rolled window, a SMOOTH HINGE (`zm.smoothHinge`) on two of the
// rule's own measures, read from the rolled features -
//
//     the head's height error   |h - h_ref|             margin 0.25 m     (the rule's head-height limit)
//     the tilt error            1 - cos(up, up_ref)     margin 1          (the up directions 90 degrees apart)
//
// with h the head body's world height and up the world's up seen from the root - both features of the state
// (`robot_track.local`), here un-normalised (feature x spread + mean). About nothing well inside a margin, it rises a
// few widths before the edge, and past it costs the distance - so the policy is pushed away from a fall before the
// rule fires. (The rule's third measure, the root's distance from the reference's, is no feature: the features are
// each root's own frame, so the drift between the two is not in the state the world model rolls.)

/// The failure barrier's two measures for one row: the head's height error (the character's height minus the
/// reference's, in metres), and the dot product and squared lengths of the character's and the reference's up
/// directions, from which their cosine - and so the tilt - and its gradient follow.
pub const BarrierMeasures = struct {
    height_error: f32,
    up_dot: f32,
    up_square: f32,
    reference_up_square: f32,
};

/// The barrier's measures for one row of normalised features - the state and its goal, the normaliser's means and
/// spreads - each read through a row accessor (`zm.requireRowAccess`): the kernels read the buffers (`ActsRow`), the
/// host reads slices. One definition of what the barrier measures, so the policy's loss and a planner's hazard (which
/// the host computes for a character it is acting for) cannot disagree about it. The head's height is in column
/// `head_column`, the up direction's three numbers from `up_column`.
pub fn barrierMeasuresOf(
    comptime Row: type,
    state: Row,
    goal: Row,
    means: Row,
    spreads: Row,
    head_column: u32,
    up_column: u32,
) BarrierMeasures {
    zm.requireRowAccess(f32, Row);
    const head_spread: f32 = spreads.at(head_column);
    const head_mean: f32 = means.at(head_column);
    const head_height: f32 = state.at(head_column) * head_spread + head_mean;
    const reference_head_height: f32 = goal.at(head_column) * head_spread + head_mean;
    var up_dot: f32 = 0;
    var up_square: f32 = 0;
    var reference_up_square: f32 = 0;
    var axis: u32 = 0;
    while (axis < 3) : (axis += 1) {
        const column: u32 = up_column + axis;
        const spread: f32 = spreads.at(column);
        const mean: f32 = means.at(column);
        const up: f32 = state.at(column) * spread + mean;
        const reference_up: f32 = goal.at(column) * spread + mean;
        up_dot += up * reference_up;
        up_square += up * up;
        reference_up_square += reference_up * reference_up;
    }
    const measures: BarrierMeasures = .{
        .height_error = head_height - reference_head_height,
        .up_dot = up_dot,
        .up_square = up_square,
        .reference_up_square = reference_up_square,
    };
    return measures;
}

/// The barrier's VALUE before its weight: the head's hinge on |height error| plus the tilt's hinge on 1 - cos(up,
/// up_ref) (`zm.smoothHinge`, each with its margin and width). Two up directions of no length count as aligned: no
/// tilt, no cost. Used by the tracking cost (times the barrier's weight) and by a planner's hazard (alone).
pub fn barrierHinges(
    measures: BarrierMeasures,
    head_margin: f32,
    head_width: f32,
    tilt_margin: f32,
    tilt_width: f32,
) f32 {
    const height_error_size: f32 = @abs(measures.height_error);
    const head_hinge: f32 = zm.smoothHinge(f32, height_error_size, head_margin, head_width);
    const lengths_product: f32 = sqrt(measures.up_square) * sqrt(measures.reference_up_square);
    const cosine: f32 = if (lengths_product < 1.0e-6) 1.0 else measures.up_dot / lengths_product;
    const tilt_hinge: f32 = zm.smoothHinge(f32, 1.0 - cosine, tilt_margin, tilt_width);
    return head_hinge + tilt_hinge;
}

/// `barrierMeasuresOf` for row `row_start` of the buffers: states at acts `states_at`, goals at `goals_at`, the
/// normaliser's means at `means` and spreads at `spreads`, the columns the uniform's.
inline fn barrierMeasures(
    row_start: u32,
    states_at: u32,
    goals_at: u32,
    means: u32,
    spreads: u32,
) BarrierMeasures {
    const state_row: ActsRow = .{ .start = states_at + row_start };
    const goal_row: ActsRow = .{ .start = goals_at + row_start };
    const means_row: ActsRow = .{ .start = means };
    const spreads_row: ActsRow = .{ .start = spreads };
    const head_column: u32 = params.barrier_head_column;
    const up_column: u32 = params.barrier_up_column;
    return barrierMeasuresOf(ActsRow, state_row, goal_row, means_row, spreads_row, head_column, up_column);
}

/// The failure barrier's gradient, ONE THREAD PER ROW, ADDED to a rolled step's state gradient (this section's head):
/// for `rows` rows of `out_dim` features -
///   reads  acts `y_off` the rolled features Z, `t_off` the goal G (the reference's features), both normalised,
///          [rows, features]; acts `u_off` the normaliser's means, then its spreads, `out_dim` each
///   adds   into dacts `dy_off` the gradient of  barrier_weight / rows x (the head's hinge + the tilt's hinge)
/// The columns, the weight, the margins and the widths are the `barrier_` fields.
pub fn lat_barrier_bwd(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const features: u32 = params.out_dim;
    const row_start: u32 = id * features;
    // The loss is the barrier's mean over the rows, times its weight: each row's share of the gradient.
    const weight_per_row: f32 = params.barrier_weight / _f32(params.rows);
    const means_at: u32 = params.u_off;
    const spreads_at: u32 = params.u_off + features;
    const measures: BarrierMeasures = barrierMeasures(row_start, params.y_off, params.t_off, means_at, spreads_at);
    // THE HEAD. The hinge is on the error's size |e|, e = h - h_ref, and h = z_head x spread + mean, so by the chain
    // rule
    //     d hinge / d z_head = hinge'(|e|) x sign(e) x spread
    // - the hinge's slope (`zm.smoothHingeSlope`), the sign of the error (a head too low and a head too high are both
    // pushed back toward the reference's height), and the normaliser's spread (a normalised feature moves the raw
    // height by `spread` metres per unit).
    const head_column: u32 = params.barrier_head_column;
    const head_spread: f32 = b_acts[spreads_at + head_column];
    const height_error: f32 = measures.height_error;
    const height_error_size: f32 = @abs(height_error);
    const height_error_sign: f32 = if (height_error < 0) -1.0 else 1.0;
    const head_margin: f32 = params.barrier_head_margin;
    const head_width: f32 = params.barrier_head_width;
    const head_hinge_slope: f32 = zm.smoothHingeSlope(f32, height_error_size, head_margin, head_width);
    const head_gradient: f32 = weight_per_row * head_hinge_slope * height_error_sign * head_spread;
    b_dacts[params.dy_off + row_start + head_column] += head_gradient;
    // THE TILT. The hinge is on 1 - cos, with cos = (u . r) / (|u| |r|) for the character's up u and the reference's
    // r. Differentiating the quotient in u (r is the goal, a constant here):
    //     d cos / d u_i = r_i / (|u| |r|) - (u . r) u_i / (|u|^3 |r|)  =  r_i / (|u| |r|) - cos x u_i / |u|^2
    // The first term turns u toward r; the second removes the part of that turn that would only lengthen u - the
    // cosine does not care how long u is. Then the minus sign of 1 - cos, the hinge's slope, and each axis's spread.
    const up_column: u32 = params.barrier_up_column;
    const up_square: f32 = measures.up_square;
    const up_length: f32 = sqrt(up_square);
    const reference_up_length: f32 = sqrt(measures.reference_up_square);
    const lengths_product: f32 = up_length * reference_up_length;
    // Two directions of no length have no angle between them, and nothing to turn.
    if (lengths_product < 1.0e-6) {
        return;
    }
    const cosine: f32 = measures.up_dot / lengths_product;
    const tilt_error: f32 = 1.0 - cosine;
    const tilt_margin: f32 = params.barrier_tilt_margin;
    const tilt_width: f32 = params.barrier_tilt_width;
    const tilt_hinge_slope: f32 = zm.smoothHingeSlope(f32, tilt_error, tilt_margin, tilt_width);
    var axis: u32 = 0;
    while (axis < 3) : (axis += 1) {
        const column: u32 = up_column + axis;
        const spread: f32 = b_acts[spreads_at + column];
        const mean: f32 = b_acts[means_at + column];
        const up_component: f32 = b_acts[params.y_off + row_start + column] * spread + mean;
        const reference_up_component: f32 = b_acts[params.t_off + row_start + column] * spread + mean;
        const cosine_slope: f32 = reference_up_component / lengths_product - cosine * up_component / up_square;
        const tilt_error_slope: f32 = -cosine_slope;
        const tilt_gradient: f32 = weight_per_row * tilt_hinge_slope * tilt_error_slope * spread;
        b_dacts[params.dy_off + row_start + column] += tilt_gradient;
    }
}

/// A per-step cost BOUNDED far from the reference: cap x tanh(cost / cap). Near the reference it is the cost itself -
/// tanh of a small number is that number, under 4% off below a third of the cap - and far from it, the cap: every step
/// of a fall costs the same, so a critic summing it into the future values a fallen state by how long it will take to
/// be near the reference again - its TIME TO RETURN - rather than by how far its bodies are from a pose they cannot
/// reach. And the critic's values stay inside its bins: at most the cap over (1 - discount). A cap of 0 leaves the
/// cost as it is.
pub fn boundedCost(cost: f32, cap: f32) f32 {
    if (cap <= 0) {
        return cost;
    }
    return cap * zm.tanh(cost / cap);
}

/// SuperTrack's per-step TRACKING COST of a state, ONE THREAD PER ROW - what its policy's loss charges a rolled step
/// (`mse_bwd` and `lat_barrier_bwd` are this cost's gradient, averaged over the rows), and what its critic sums into
/// the future:
///
///     cost = (1 / features) x sum over features of (z - g)^2
///          + barrier_weight x (the head's hinge + the tilt's hinge)
///          + w_position |d_position|^2 + w_rotation |d_axes|^2       the root's drift, with a root imagined
///
/// The root's term where its weights are not 0 (`lat_root_position_weight`, `lat_root_rotation_weight`): the drift d of
/// the row's root at acts `lat_roots_off` + row x 7 from the reference's at `lat_goal_roots_off` + row x 7
/// (`zm.poseSeenFrom`) - what the policy's loss charges a rolled state (`lat_root_bwd`), so a planner scores the root
/// as the policy learns it.
///
///   reads  acts `y_off` the states Z, `t_off` the goals G, both normalised, [rows, out_dim]; acts `u_off` the
///          normaliser's means, then its spreads
///   writes acts `x_off` each row's cost [rows]
/// The barrier's columns, weight, margins and widths are the `barrier_` fields; a weight of 0 leaves the distance.
pub fn lat_tracking_cost(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const features: u32 = params.out_dim;
    const row_start: u32 = id * features;
    // The distance from the goal: the mean, over the features, of the squared difference - in normalised units, as
    // the policy's loss measures it (`mse_bwd` is its gradient, averaged over the rows too).
    var squared_difference_sum: f32 = 0;
    var column: u32 = 0;
    while (column < features) : (column += 1) {
        const state_value: f32 = b_acts[params.y_off + row_start + column];
        const goal_value: f32 = b_acts[params.t_off + row_start + column];
        const difference: f32 = state_value - goal_value;
        squared_difference_sum += difference * difference;
    }
    const mean_square: f32 = squared_difference_sum / _f32(features);
    // The barrier's two hinges, on the measures `lat_barrier_bwd` takes the gradient of - none at weight 0.
    var barrier_cost: f32 = 0;
    if (params.barrier_weight != 0) {
        const means_at: u32 = params.u_off;
        const spreads_at: u32 = params.u_off + features;
        const measures: BarrierMeasures = barrierMeasures(row_start, params.y_off, params.t_off, means_at, spreads_at);
        const hinges: f32 = barrierHinges(
            measures,
            params.barrier_head_margin,
            params.barrier_head_width,
            params.barrier_tilt_margin,
            params.barrier_tilt_width,
        );
        barrier_cost = params.barrier_weight * hinges;
    }
    // The root's drift, with a root imagined and its cost weighed.
    var root_cost: f32 = 0;
    const has_root_cost: bool = params.lat_root_position_weight != 0 or params.lat_root_rotation_weight != 0;
    if (has_root_cost) {
        const root: Pose = latPoseAt(params.lat_roots_off + id * lat_root_pose_numbers);
        const reference_root: Pose = latPoseAt(params.lat_goal_roots_off + id * lat_root_pose_numbers);
        root_cost = latRootCost(poseSeenFrom(root, reference_root));
    }
    // Bounded far from the reference when the cost has a cap (`boundedCost`): the critic, the planner and FPO all read
    // this; the policy's pathwise loss has its own gradient and keeps SuperTrack's cost.
    const step_cost: f32 = mean_square + barrier_cost + root_cost;
    b_acts[params.x_off + id] = boundedCost(step_cost, params.cost_cap);
}

// -- THE FLOW POLICY (`zimrrl.FlowPolicy`, `kit_mlp.KitFlow`) --
//
// An action made from noise by following a learned velocity v(c, x, t) along flow time t from 0 to 1. The velocity is
// an ordinary network on wide rows [condition | x | time features]; these kernels are what surrounds it: the time
// features, the Euler step from one point to the next, the straight path's points and velocities for training, and
// FlowDPG's gradient at the velocity.

/// The flow time as the velocity network reads it, ONE THREAD PER (row, sine-cosine pair): for pair p the frequency
/// f = 2^p and the pair [sin(pi f t), cos(pi f t)] - half a cycle over [0, 1] at the lowest frequency, so no two times
/// look alike. The time is `flow_time` for every row, or each row's own at acts `t_off` (`flow_time_per_row` 1). Into
/// acts at `y_off` + row x `stride` + `col` + 2p: the time columns of each wide row.
pub fn flow_time_features(id: u32) void {
    const pair_count: u32 = params.flow_frequencies;
    if (id >= params.rows * pair_count) {
        return;
    }
    const row: u32 = id / pair_count;
    const pair: u32 = id % pair_count;
    const row_time: f32 = if (params.flow_time_per_row == 1) b_acts[params.t_off + row] else params.flow_time;
    const frequency: f32 = _f32(@as(u32, 1) << @intCast(pair));
    const angle_rad: f32 = pi * frequency * row_time;
    const at: u32 = params.y_off + row * params.stride + params.col + 2 * pair;
    b_acts[at] = sinRad(angle_rad);
    b_acts[at + 1] = cosRad(angle_rad);
}

/// One EULER STEP of the flow, ONE THREAD PER (row, action dimension): x_(k+1) = x_k + `flow_step` x v(x_k). The point
/// x_k from acts at `x_off` + row x `stride` + `col` (a wide row's x columns), the velocity from acts at `z_off` +
/// row x `count` (the network's packed output, `count` the action's width); the next point into acts at `y_off` +
/// row x `destination_stride` + `destination_column` - the next wide row's x columns, or, at the last step,
/// wherever the action is read next.
pub fn flow_euler_step(id: u32) void {
    const action_width: u32 = params.count;
    if (id >= params.rows * action_width) {
        return;
    }
    const row: u32 = id / action_width;
    const dimension: u32 = id % action_width;
    const point: f32 = b_acts[params.x_off + row * params.stride + params.col + dimension];
    const velocity: f32 = b_acts[params.z_off + row * action_width + dimension];
    const destination: u32 = params.y_off + row * params.destination_stride + params.destination_column;
    b_acts[destination + dimension] = point + params.flow_step * velocity;
}

/// The STRAIGHT PATH for training, ONE THREAD PER (row, action dimension): each row's point x_t = (1 - t) x_0 + t a and
/// the path's velocity there, a - x_0. The action a from acts at `x_off`, the noise x_0 at `z_off` (both packed [rows,
/// `count`]), the row's time at acts `t_off` + row; the point into acts at `y_off` + row x `stride` + `col` (the wide
/// row's x columns), the path's velocity into acts at `u_off` (packed).
pub fn flow_path_points(id: u32) void {
    const action_width: u32 = params.count;
    if (id >= params.rows * action_width) {
        return;
    }
    const row: u32 = id / action_width;
    const packed_at: u32 = row * action_width + id % action_width;
    const action_value: f32 = b_acts[params.x_off + packed_at];
    const noise_value: f32 = b_acts[params.z_off + packed_at];
    const row_time: f32 = b_acts[params.t_off + row];
    const point: f32 = (1.0 - row_time) * noise_value + row_time * action_value;
    b_acts[params.y_off + row * params.stride + params.col + id % action_width] = point;
    b_acts[params.u_off + packed_at] = action_value - noise_value;
}

/// HASHED NORMAL NOISE into columns of strided rows, ONE THREAD PER (row, column): `lat_sigma` times the hashed
/// standard normal of (row, column) under the seed `lat_seed` (`latNoise`), into acts at `y_off` + row x `stride` +
/// `col` + column, `count` columns. Its uses:
///   - a flow's BASE NOISE at a rollout's step (`count` the action's width, the step's seed): the very numbers
///     `lat_act` adds to a Gaussian policy's raw action as its exploration - so a flow whose velocity is still zero,
///     its action its noise unchanged, acts exactly as a zero policy with that exploration does;
///   - an MPPI round's sampling noise (`count` the plan's horizon x action width, sigma 1, the round's seed).
pub fn hashed_noise(id: u32) void {
    const action_width: u32 = params.count;
    if (id >= params.rows * action_width) {
        return;
    }
    const row: u32 = id / action_width;
    const dimension: u32 = id % action_width;
    const noise_value: f32 = params.lat_sigma * latNoise(params.lat_seed, row, dimension);
    b_acts[params.y_off + row * params.stride + params.col + dimension] = noise_value;
}

/// HASHED GAUSSIAN NOISE into columns of strided rows, ONE THREAD PER (row, column): `hashed_noise` with exact normal
/// draws (`latGaussian`) - `lat_sigma` times the hashed standard normal of (row, column) under `lat_seed`, into acts at
/// `y_off` + row x `stride` + `col` + column, `count` columns. The Control Operators flow's source noise, the
/// reference's `torch.randn`.
pub fn hashed_gaussian(id: u32) void {
    const column_count: u32 = params.count;
    if (id >= params.rows * column_count) {
        return;
    }
    const row: u32 = id / column_count;
    const column: u32 = id % column_count;
    const noise_value: f32 = params.lat_sigma * latGaussian(params.lat_seed, row, column);
    b_acts[params.y_off + row * params.stride + params.col + column] = noise_value;
}

/// A run of columns copied from one strided row layout to another, ONE THREAD PER VALUE: `count` columns of each of
/// `rows` rows, read at acts `x_off` + row x `stride` + `col` + column, written at acts `y_off` + row x
/// `destination_stride` + `destination_column` + column. (A flow block's condition columns, filled from a
/// rollout's wide row: the policy's [goal | state].)
pub fn copy_columns(id: u32) void {
    const column_count: u32 = params.count;
    if (id >= params.rows * column_count) {
        return;
    }
    const row: u32 = id / column_count;
    const column: u32 = id % column_count;
    const source: f32 = b_acts[params.x_off + row * params.stride + params.col + column];
    const destination_row_start: u32 = params.y_off + row * params.destination_stride;
    b_acts[destination_row_start + params.destination_column + column] = source;
}

/// `copy_columns` from the GRADIENT buffer: the same run of columns read from dacts, written into acts - a gradient
/// a backward left (an action's, for one) handed on as data to a step that reads it from acts (FlowDPG's cost
/// gradient). Source at dacts `x_off` + row x `stride` + `col`, destination at acts `y_off` + row x
/// `destination_stride` + `destination_column`.
pub fn copy_columns_from_gradients(id: u32) void {
    const column_count: u32 = params.count;
    if (id >= params.rows * column_count) {
        return;
    }
    const row: u32 = id / column_count;
    const column: u32 = id % column_count;
    const source: f32 = b_dacts[params.x_off + row * params.stride + params.col + column];
    const destination_row_start: u32 = params.y_off + row * params.destination_stride;
    b_acts[destination_row_start + params.destination_column + column] = source;
}

/// HASHED UNIFORM NUMBERS, ONE THREAD PER ROW: each row's number drawn uniformly from [0, 1) (`latUniform` under
/// `lat_seed`), into acts at `y_off` + row. Its uses: a flow's training times (where on its path, between its noise
/// and its action, each training row's velocity is asked for), and an MPPI search's draws for choosing an elite.
pub fn hashed_uniforms(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    b_acts[params.y_off + id] = latUniform(params.lat_seed, id);
}

/// THE GOAL's NUMBERS in the kinematic flow's input row (`character_flow.FlowGoal`): the rise goal's two
/// (`character_flow.RiseGoal`) - the countdown, the seconds left until the head is up and stays up, in the goal's cap,
/// then its mask, 1 where the frame has that goal and 0 where it has none - then the state asked, one-hot
/// (`character_flow.BodyState`: normal, ground, dance; robotgpu_plan.md KL1). A frame with no goal has every number
/// at 0, and so does a training row whose goal was dropped: the same network samples with a goal and without.
pub const flow_goal_width: u32 = 5;

/// Where the state asked begins in the goal (`flow_goal_width`): after the rise goal's countdown and mask.
pub const flow_goal_state_column: u32 = 2;

/// THE WHOLE GOAL's NUMBERS: the kinematic flow's (`flow_goal_width`), then what a player asks
/// (`flow_goal_input_numbers`: none for a flow that no stick steers).
inline fn flowGoalWidth() u32 {
    return flow_goal_width + params.flow_goal_input_numbers;
}

/// A TRAINING ROW's GOAL (`flowGoalWidth` numbers) from a goal at acts `goal_at` to the row's at `row_goal_at` -
/// every number zero where the row's goal is dropped (`is_dropped`). Written by the row's first thread alone, whatever
/// the width of a frame: a goal of five numbers is wider than some test's frame.
inline fn writeTrainingGoal(goal_at: u32, row_goal_at: u32, is_dropped: bool) void {
    var column: u32 = 0;
    while (column < flowGoalWidth()) : (column += 1) {
        const goal: f32 = b_acts[goal_at + column];
        b_acts[row_goal_at + column] = if (is_dropped) 0.0 else goal;
    }
}

/// THE STATE ASKED CARRIED AS IT IS, AND A PLAYER's INPUT AFTER IT (`flowGoalWidth`'s numbers from
/// `flow_goal_state_column` on), from a goal at acts `goal_at` to a row's goal at acts `row_goal_at`: neither, unlike
/// the countdown, runs on with anything, and each is the same at every speed.
inline fn copyFlowGoalState(goal_at: u32, row_goal_at: u32) void {
    var column: u32 = flow_goal_state_column;
    while (column < flowGoalWidth()) : (column += 1) {
        b_acts[row_goal_at + column] = b_acts[goal_at + column];
    }
}

/// THE WIDTH OF THE FLOW's CONDITION in its input row (`flow_condition_width`): the frame before, `width` numbers as
/// the path's own frames are - or, for a flow whose path is a chunk's code (`code_flow_rows`), the pose the chunk
/// follows, of its own width. The default, 0, reads as `width`.
inline fn flowConditionWidth(width: u32) u32 {
    if (params.flow_condition_width == 0) {
        return width;
    }
    return params.flow_condition_width;
}

/// Where the time is in the kinematic flow's input row [z_bar | condition | goal | t]: after the chunk's
/// `chunk_frames` frames of `width` numbers, the condition (`flowConditionWidth`) and the goal. A shortcut flow's step
/// column is the one after it (`shortcutStepColumn`). Where `flow_time_column` is set, that column instead - a row of
/// another layout, zimrnum_flow's [x | t | h]; its default, 0, leaves every caller as it was, bit for bit.
inline fn flowTimeColumn(width: u32, chunk_frames: u32) u32 {
    if (params.flow_time_column != 0) {
        return params.flow_time_column;
    }
    return chunk_frames * width + flowConditionWidth(width) + flowGoalWidth();
}

/// THE FRAMES A KINEMATIC FLOW's SAMPLE MAKES (`flow_chunk_frames`): a chunk of them from the one frame before - 1, a
/// frame at a time, the reference's; the parameters' default, 0, reads as 1.
inline fn flowChunkFrames() u32 {
    return @max(params.flow_chunk_frames, 1);
}

/// THE TABLE ROWS FROM ONE OF A TRAINING ROW's FRAMES TO THE NEXT (`flow_frame_step`): 1 in a table of the takes' own
/// frames, where a range's frames lie row after row; a batch's count of pairs in a batch laid frame by frame
/// (`timescale_rows`). The default, 0, reads as 1.
inline fn flowFrameStep() u32 {
    return @max(params.flow_frame_step, 1);
}

/// THE FRAMES A SAMPLE's PROJECTION REACHES (`flow_projection`, K): what the flow says for a frame is the frame before
/// it moved K times as far as the data moves in a frame, P = z + K (z_next - z) = K z_next - (K - 1) z, and a sampled
/// frame is a K-th of the way from the frame before to it, z' = P / K + (1 - 1 / K) z. On the data the step is the
/// next frame exactly; what the flow gets wrong in P is a K-th of it in the frame, and an error the frame before held
/// fades by 1 - 1 / K a frame. Below 1 - the default, 0 - reads as 1: the next frame itself, the reference's.
inline fn flowProjection() f32 {
    return @max(params.flow_projection, 1.0);
}

/// THE PATH's POINT AT ONE SIZE (`flow_path_scaling`, the Karras preconditioning's c_in): noise and data both of the
/// spreads' size, the point z_bar = (1 - t) z~ + t P has a deviation of the spreads' times sqrt(t^2 + (1 - t)^2) - 71%
/// of it halfway - so the network is given it times 1 / sqrt(t^2 + (1 - t)^2), at one size at every time. Only what
/// the network reads is scaled: the path, its velocity and the target are as they were. 1 where it is off.
inline fn flowPathScale(time: f32) f32 {
    if (params.flow_path_scaling == 0) {
        return 1.0;
    }
    const rest: f32 = 1.0 - time;
    return 1.0 / @sqrt(time * time + rest * rest);
}

/// WHAT A NETWORK OVER CODES ANSWERS (`flow_answer`), its output times the code's spreads:
///
///     velocity       the way from the noise to the code, code - z~
///     clean          the code itself. The way there from a point z_t of the path is (code - z_t) / (1 - t). Codes lie
///                    on few of their dimensions and noise on all of them: to answer a velocity a network must carry
///                    the noise through, and one no wider than the code cannot (Li and He, "Back to Basics: Let
///                    Denoising Generative Models Denoise", 2025). Its error is the code's
///     clean_sharp    the same, its error weighed as the velocity's would be (`flowErrorWeight`), its times from the
///                    logit-normal at `flow_mean_time_location` and `flow_mean_time_scale`: more of them near the noise
pub const FlowAnswer = enum(u32) { velocity, clean, clean_sharp };

inline fn flowAnswersClean() bool {
    return params.flow_answer != @backingInt(FlowAnswer.velocity);
}

inline fn flowIsSharp() bool {
    return params.flow_answer == @backingInt(FlowAnswer.clean_sharp);
}

/// WHAT A NUMBER OF A CODE IS READ TIMES (`flow_unit_inputs`), its spread `spread`: 1; or 1 / spread, every number of
/// the code at one size in the network's first layer, however small it is beside the others. The path, the answer and
/// the target are as they were.
inline fn flowInputScale(spread: f32) f32 {
    if (params.flow_unit_inputs == 0 or spread <= 0.0) {
        return 1.0;
    }
    return 1.0 / spread;
}

/// HOW MUCH THE ERROR OF ROW `row` COUNTS: 1; or, of a clean code answered as sharply as a velocity
/// (`FlowAnswer.clean_sharp`), 1 / (1 - t)^2, t the time in the input row at acts `y_off` (`stride` a row), no nearer
/// to the end than a twentieth.
inline fn flowErrorWeight(row: u32) f32 {
    if (!flowIsSharp()) {
        return 1.0;
    }
    const time: f32 = b_acts[params.y_off + row * params.stride + flowTimeColumn(params.in_dim, 1)];
    const time_left: f32 = @max(1.0 - time, 0.05);
    return 1.0 / (time_left * time_left);
}

/// THE SHORTCUT's LEVELS (`flow_shortcut_levels`, L): 0, a flow whose rows hold no step - the reference's; above 0, a
/// network that reads after the time the step it is asked to take, a step of 2^-level for a level from 0 - the whole
/// way - to L, the finest (`shortcut_rows`).
inline fn flowShortcutLevels() u32 {
    return params.flow_shortcut_levels;
}

/// THE STEP COLUMN for a step of 2^-`level`: the level over L, 0 for the whole way and 1 for the finest step. The
/// paper's network is given the step's level, log2(1 / d), not d (its `dt_base`): the steps 1/32, 1/64 and 1/128 are
/// near one another as numbers and far apart as levels, and a level a share of L reads at the size of the time beside
/// it.
inline fn shortcutStepColumn(level: u32) f32 {
    return _f32(level) / _f32(flowShortcutLevels());
}

/// THE FINEST STEPS' GRID: the time `uniform` (a draw in [0, 1)) moved down onto a multiple of 2^-L - where the paper
/// draws its flow-matching rows' times, and where every sampler of 2^level steps stands.
inline fn shortcutGridTime(uniform: f32) f32 {
    const finest_count: u32 = @as(u32, 1) << @intCast(flowShortcutLevels());
    const multiple_draw: u32 = @trunc(uniform * _f32(finest_count));
    const multiple: u32 = @min(multiple_draw, finest_count - 1);
    return _f32(multiple) / _f32(finest_count);
}

/// THE LEVEL OF A SAMPLER's STEP `step`, 2^-level: the halvings from the whole way down to it - a sampler's steps are a
/// power of two (`code_sample_begin`).
inline fn shortcutLevelOf(step: f32) u32 {
    const step_count: u32 = @round(1.0 / step);
    var level: u32 = 0;
    while ((@as(u32, 1) << @intCast(level)) < step_count) {
        level += 1;
    }
    return level;
}

/// The bound on a consistency row's numbers, in the code's spreads: its midpoint and its target are clipped to four
/// spreads either way, as the paper's are to [-4, 4] in its data's units - a guard against the network's own early
/// steps throwing a target far off.
inline fn shortcutClip(value: f32, spread: f32) f32 {
    const bound: f32 = 4.0 * spread;
    return clamp(value, -bound, bound);
}

/// A CONSISTENCY ROW's LEVEL, STEP AND TIME (`shortcut_rows`).
const ShortcutRow = struct {
    level: u32,
    step: f32,
    time: f32,
};

/// Consistency row `row`'s level, step and time. The consistency rows - `flow_shortcut_first_row` to `rows` - are split
/// evenly among the levels 0 to L - 1, as the paper splits its rows (its `dt_base` repeated): a row of level k learns
/// a step D = 2^-k, from the whole way down to 2^-(L-1), each from two steps of half its size - the finest half step
/// the flow-matching rows' own. Its time t is a multiple of D, drawn uniformly from 0, D, .., 1 - D, where a sampler
/// taking steps of D stands: the row's own uniform under the update's seed (`latStepSeed`'s draw 5), so that every
/// kernel of an update reads it alike.
inline fn shortcutRow(row: u32) ShortcutRow {
    const levels: u32 = flowShortcutLevels();
    const first_row: u32 = params.flow_shortcut_first_row;
    const consistency_count: u32 = params.rows - first_row;
    const level: u32 = ((row - first_row) * levels) / consistency_count;
    const step_count: u32 = @as(u32, 1) << @intCast(level);
    const time_seed: u32 = latStepSeed(params.lat_seed, 5);
    const multiple_draw: u32 = @trunc(latUniform(time_seed, row) * _f32(step_count));
    const multiple: u32 = @min(multiple_draw, step_count - 1);
    const step: f32 = 1.0 / _f32(step_count);
    const shortcut_row: ShortcutRow = .{ .level = level, .step = step, .time = _f32(multiple) * step };
    return shortcut_row;
}

/// Whether training row `row`'s goal is dropped this update: its uniform under the update's seed (`latStepSeed`'s draw
/// 4) below the drop share `flow_goal_drop`. A dropped row is given no goal - (0, 0), the goal of none - and teaches
/// the free field; every kernel of an update reads a row's drop alike.
inline fn flowGoalDropped(row: u32) bool {
    const goal_seed: u32 = latStepSeed(params.lat_seed, 4);
    return latUniform(goal_seed, row) < params.flow_goal_drop;
}

/// THE CONTROL OPERATORS FLOW's TRAINING ROWS, ONE THREAD PER (row, number of the chunk) - the reference's step before
/// its network (train.py:917-940), for `rows` training rows, each a frame and the chunk of C frames after it
/// (`flowChunkFrames`), frames of `in_dim` numbers. Row r's frames are rows of the frames table at acts `x_off`: its
/// previous frame's at acts `t_off` + r (one float, an exact integer below 2^24), and each later frame's
/// `flowFrameStep` rows after the one before. Every number of a frame has its spread at acts `l_off` + number (the
/// reference's Zdist: 0 for a number that never moves). Under five seeds from `lat_seed` (`latStepSeed`), for frame k
/// of the chunk (k = 1 .. C, z_0 the previous frame) and its number n:
///
///     the source       z~ = spread e,  e a standard normal of (row, chunk number)     the reference's Ztil
///     the time         t, the row's uniform in [0, 1)
///     the projection   P_k = K z_k - (K - 1) z_(k-1)                                   `flowProjection`: z_k at K = 1
///     the path         z_bar = (1 - t) z~ + t P_k, given the network times c(t)       `flowPathScale`: c = 1 off
///     the condition    z_0 + lat_sigma u spread e',  u the row's uniform, e' a normal of (row, number)
///     the goal         the chunk's first frame's rise goal (the goals' table at acts `flow_goal_off`, [frame][goal]) -
///                      or none, (0, 0), where the row's uniform falls under `flow_goal_drop`
///     the target       P_k - z~, the straight path's velocity
///
/// written as the network's input row - [z_bar, the chunk's frames one after another | the condition | the goal | t],
/// `stride` apart from acts `y_off` - and the target, packed, into dacts `dx_off` (where `flow_reference_gradient`
/// reads it). The condition's noise is the reference's stand-in for scheduled sampling, sigma_max U(0, 1) a row: a
/// row noised hardly at all beside one noised by the whole of sigma_max, every share between. The projection is
/// built on the clean frames: a sample stepped a K-th of the way from a noised frame toward it closes a K-th of the
/// noise. The goal is the chunk's first frame's own: the frame the row first teaches the network to make is the frame
/// whose countdown the goal holds, as a sampled chunk's is (`flow_sample_begin`). A share of rows with their goals
/// dropped keeps the flow free where it is given none - the minute's branching - beside the rows that teach it what a
/// countdown asks (`flowGoalDropped`). A chunk of one frame, K of 1 and no scaling: the reference's rows, number for
/// number.
pub fn flow_reference_rows(id: u32) void {
    const width: u32 = params.in_dim;
    const chunk_frames: u32 = flowChunkFrames();
    const chunk_width: u32 = chunk_frames * width;
    if (id >= params.rows * chunk_width) {
        return;
    }
    const row: u32 = id / chunk_width;
    const chunk_number: u32 = id % chunk_width;
    const chunk_frame: u32 = chunk_number / width;
    const column: u32 = chunk_number % width;
    const frame_step: u32 = flowFrameStep();
    const previous_row: u32 = @trunc(b_acts[params.t_off + row]);
    const before_row: u32 = previous_row + chunk_frame * frame_step;
    const frame_row: u32 = before_row + frame_step;
    const spread: f32 = b_acts[params.l_off + column];
    const source_seed: u32 = latStepSeed(params.lat_seed, 0);
    const time_seed: u32 = latStepSeed(params.lat_seed, 1);
    const share_seed: u32 = latStepSeed(params.lat_seed, 2);
    const condition_seed: u32 = latStepSeed(params.lat_seed, 3);
    const source: f32 = spread * latGaussian(source_seed, row, chunk_number);
    const time: f32 = latUniform(time_seed, row);
    const frame_value: f32 = b_acts[params.x_off + frame_row * width + column];
    const before_value: f32 = b_acts[params.x_off + before_row * width + column];
    const projection: f32 = flowProjection();
    const projected: f32 = projection * frame_value - (projection - 1.0) * before_value;
    const path_point: f32 = (1.0 - time) * source + time * projected;
    const row_at: u32 = params.y_off + row * params.stride;
    b_acts[row_at + chunk_number] = flowPathScale(time) * path_point;
    b_dacts[params.dx_off + id] = projected - source;
    // The condition, the goal and the time, by the threads of the chunk's first frame.
    if (chunk_frame != 0) {
        return;
    }
    const condition_share: f32 = params.lat_sigma * latUniform(share_seed, row);
    const condition_noise: f32 = spread * latGaussian(condition_seed, row, column);
    const condition: f32 = before_value + condition_share * condition_noise;
    b_acts[row_at + chunk_width + column] = condition;
    if (column == 0) {
        const table_goal_at: u32 = params.flow_goal_off + frame_row * flowGoalWidth();
        writeTrainingGoal(table_goal_at, row_at + chunk_width + width, flowGoalDropped(row));
        b_acts[row_at + flowTimeColumn(width, chunk_frames)] = time;
    }
}

/// HOW THE DATA AT ANOTHER SPEED READS A NUMBER OF A POSE (`timescale_rows`), held in acts as a float of its value:
///
///     interpolated    a place or a turn: read between the two frames either side of the time; pushed
///     velocity        read so, then made as fast as the motion - a motion played twice as fast moves twice as fast;
///                     pushed
///     nearest         a contact, 1 or 0: the nearer frame's - a foot is down or it is not; never pushed
///     travel          the simulation bone's velocity and turn: read and made as fast as a velocity, and never pushed
///                     - where the body goes and which way it turns are the motion's own
pub const TimescaleColumn = enum(u32) { interpolated, velocity, nearest, travel };

/// A WINDOW OF FRAMES AT ANOTHER SPEED, as the host lays it (`character_flow_kit.TimescaledWindow`): its first frame's
/// row of the table, the speed, its push - the row of the frame it is pushed toward, and the share of the way (0: not
/// pushed) - and the row of the noise table its chunk was sampled under (-1: none, `flowSourceDraw`). Five floats, the
/// rows exact integers.
pub const timescale_window_floats: u32 = 5;

/// WHERE FRAME k OF A WINDOW AT SPEED s LIES IN THE TABLE: the motion k s frames' time after the window's first frame
/// - between the table's frame `whole` rows after the first and the frame after it, `share` of the way; on a frame
/// exactly, the upper is that frame too, so that no row past the window's last is read.
const WindowFrame = struct {
    lower_row: u32,
    upper_row: u32,
    share: f32,

    inline fn at(first_row: u32, speed: f32, frame: u32) WindowFrame {
        const time: f32 = _f32(frame) * speed;
        const whole: u32 = @trunc(time);
        const share: f32 = time - _f32(whole);
        const lower_row: u32 = first_row + whole;
        const reaches_next: u32 = if (share > 0.0) 1 else 0;
        const upper_row: u32 = lower_row + reaches_next;
        const window_frame: WindowFrame = .{ .lower_row = lower_row, .upper_row = upper_row, .share = share };
        return window_frame;
    }

    /// The nearer of its two rows.
    inline fn nearerRow(window_frame: WindowFrame) u32 {
        return if (window_frame.share < 0.5) window_frame.lower_row else window_frame.upper_row;
    }
};

/// A PUSHED WINDOW's OFFSET AT ITS FRAME `frame`, for the number in `column` (`timescale_rows`): the window's push
/// (its floats at acts `window_at`: the push row B, the share of the way lambda), what of it a spring released from
/// rest still holds at that frame (`zm.restSpringShare` at `timescale_push_rate` a frame), times the way from the
/// window's first row A to B, both as the table at acts `x_off` holds them:
///
///     offset_k = share(k) lambda (x_B - x_A)        share(0) = 1, flat there, then eased away
inline fn timescalePush(window_at: u32, first_row: u32, column: u32, frame: u32) f32 {
    const width: u32 = params.in_dim;
    const push_row: u32 = @trunc(b_acts[window_at + 2]);
    const push_share: f32 = b_acts[window_at + 3];
    const first_value: f32 = b_acts[params.x_off + first_row * width + column];
    const push_value: f32 = b_acts[params.x_off + push_row * width + column];
    const left: f32 = zm.restSpringShare(f32, params.timescale_push_rate, _f32(frame));
    return left * push_share * (push_value - first_value);
}

/// THE DATA AT ANOTHER SPEED, ONE THREAD PER (row, number): a batch's windows of frames as they would be were the
/// motion played `s` times as fast. A window of the data is a frame and the C frames after it (`flowChunkFrames` - 1
/// for a pair), a frame's time apart; at speed s frame k is the motion k s frames' time after the first - between two
/// frames of the table, where k s is not whole (`WindowFrame`) - and every velocity of every frame is s times the
/// data's. Each window's numbers at acts `t_off`, `timescale_window_floats` a window: [first row, s, push row, push
/// share]. The table at acts `x_off`, its frames normalised (`character_flow.PoseStatistics.normalise`), `in_dim`
/// numbers a row; each number's reading at acts `u_off` + number (`TimescaleColumn`), and a velocity's offset over
/// its scale at acts `l_off` + number.
///
///     the first frame      the table's row, as it is
///     frame k              between the lower row and the upper: (1 - share) lower + share upper - a contact the
///                          nearer row's
///     every velocity       times s, in the units it is normalised in: from v' = s v,
///
///         x' = (s v - offset) / scale = s x + (s - 1) offset / scale
///
/// A WINDOW PUSHED (the funnel, `character_flow_kit.Funnel`; its push share above 0): every number but a contact and
/// the simulation bone's travel moved at each frame by the push that frame still holds (`timescalePush`) - the whole
/// of it at the first frame, eased away after it by a spring released from rest. The window then begins at a pose
/// a share of the way toward another frame of the table and goes back to its own motion with no jump in velocity, as
/// inertialisation lets a motion settle after a cut: the decoders and the flows learn the way back from poses the
/// takes never held, and a rollout's own errors are pulled back rather than carried. The push is read before the
/// speed: a velocity pushed is then made as fast as the motion.
///
/// The batch's rows are frame by frame - every window's first frame, then every window's frame 1, and so on, the
/// `timescale_pairs` windows' each time, as the pose autoencoder's batch lays its pairs - or, where
/// `timescale_window_frames` is a window's frame count, window by window - every frame of the first window, then every
/// frame of the second, a window one wide row as the chunk autoencoder reads it. A call writes `rows` of them, from row
/// `timescale_first_row`, packed at acts `y_off`: a batch encoded a pass's rows at a time is written a pass's rows at a
/// time. At s = 1, unpushed, every share is 0 and every frame the table's own: the rows are the table's, exactly.
pub fn timescale_rows(id: u32) void {
    const width: u32 = params.in_dim;
    if (id >= params.rows * width) {
        return;
    }
    const call_row: u32 = id / width;
    const column: u32 = id % width;
    const window_count: u32 = params.timescale_pairs;
    const batch_row: u32 = params.timescale_first_row + call_row;
    const window_frames: u32 = params.timescale_window_frames;
    const is_window_major: bool = window_frames > 0;
    const window_frame: u32 = if (is_window_major) batch_row % window_frames else batch_row / window_count;
    const window: u32 = if (is_window_major) batch_row / window_frames else batch_row % window_count;
    const window_at: u32 = params.t_off + window * timescale_window_floats;
    const first_row: u32 = @trunc(b_acts[window_at]);
    const speed: f32 = b_acts[window_at + 1];
    const place: WindowFrame = .at(first_row, speed, window_frame);
    const lower_value: f32 = b_acts[params.x_off + place.lower_row * width + column];
    const upper_value: f32 = b_acts[params.x_off + place.upper_row * width + column];
    const reading: f32 = b_acts[params.u_off + column];
    const is_velocity: bool = reading == _f32(@backingInt(TimescaleColumn.velocity));
    const is_nearest: bool = reading == _f32(@backingInt(TimescaleColumn.nearest));
    const is_travel: bool = reading == _f32(@backingInt(TimescaleColumn.travel));
    const between: f32 = (1.0 - place.share) * lower_value + place.share * upper_value;
    const nearer: f32 = if (place.share < 0.5) lower_value else upper_value;
    const value: f32 = if (is_nearest) nearer else between;
    const push_share: f32 = b_acts[window_at + 3];
    const is_pushed: bool = push_share > 0.0 and !is_nearest and !is_travel;
    const push: f32 = if (is_pushed) timescalePush(window_at, first_row, column, window_frame) else 0.0;
    const pushed_value: f32 = if (is_pushed) value + push else value;
    const offset_share: f32 = b_acts[params.l_off + column];
    const sped_value: f32 = speed * pushed_value + (speed - 1.0) * offset_share;
    const is_sped: bool = is_velocity or is_travel;
    b_acts[params.y_off + id] = if (is_sped) sped_value else pushed_value;
}

/// THE RISE GOALS AT ANOTHER SPEED, ONE THREAD PER WINDOW (`timescale_rows`'s, `rows` of them): each window's frame
/// 1's goal (`flowGoalWidth`) - the nearer of its two rows', from the frames' goals at acts `x_off` ([frame][goal]) -
/// its countdown divided by the speed: a rise c caps away at the data's speed is c / s of them away at s times as fast,
/// and past the cap, above 1, no goal at all. A frame up, its countdown 0, stays up; a frame with no goal stays
/// without - one whose rise lies just past the cap is not given the countdown a faster motion would bring within it, a
/// row as a dropped goal's. The state asked is carried as it is, past the cap too (`copyFlowGoalState`). Written
/// packed at acts `y_off`, a window's goal after another.
pub fn timescale_goals(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const window_at: u32 = params.t_off + id * timescale_window_floats;
    const first_row: u32 = @trunc(b_acts[window_at]);
    const speed: f32 = b_acts[window_at + 1];
    const place: WindowFrame = .at(first_row, speed, 1);
    const nearer_row: u32 = place.nearerRow();
    const goal_at: u32 = params.x_off + nearer_row * flowGoalWidth();
    const countdown: f32 = b_acts[goal_at];
    const mask: f32 = b_acts[goal_at + 1];
    const sped_countdown: f32 = countdown / speed;
    const is_past_cap: bool = sped_countdown > 1.0;
    const written_at: u32 = params.y_off + id * flowGoalWidth();
    b_acts[written_at] = if (is_past_cap) 0.0 else sped_countdown;
    b_acts[written_at + 1] = if (is_past_cap) 0.0 else mask;
    copyFlowGoalState(goal_at, written_at);
}

/// THE CONTROL OPERATORS FLOW's LOSS GRADIENT, ONE THREAD PER (row, number of the chunk) - the reference's loss
/// (train.py:942-947), mean((spread V - (P - z~))^2) over `rows` x the chunk's numbers (`flowChunkFrames` frames of
/// `in_dim`): V the network's output at acts `x_off` (packed), a number's spread at acts `l_off` + its number in its
/// frame, the target at dacts `dy_off` (`flow_reference_rows`'s). The error e = spread V - target is written over the
/// target - each thread reads its own first - for the loss's statistic (`stat_root_mean_square`) and the chunk's
/// delta term (`flow_chunk_delta_gradient`), and the output's gradient, 2 spread e / n, n the batch's numbers, into
/// dacts `dx_off`. A still number - spread 0 - takes no gradient: whatever the network outputs there, its velocity is
/// nothing. Its error is its target alone, 0 in the data, where a still number's normalised value is 0. A flow over
/// codes may answer the code in place of the velocity (`FlowAnswer`): its target is then the code, and the gradient of
/// a row times the row's weight (`flowErrorWeight`).
pub fn flow_reference_gradient(id: u32) void {
    const width: u32 = params.in_dim;
    const value_count: u32 = params.rows * flowChunkFrames() * width;
    if (id >= value_count) {
        return;
    }
    const column: u32 = id % width;
    const spread: f32 = b_acts[params.l_off + column];
    const velocity: f32 = b_acts[params.x_off + id];
    const target: f32 = b_dacts[params.dy_off + id];
    const error_value: f32 = spread * velocity - target;
    b_dacts[params.dy_off + id] = error_value;
    const mean_share: f32 = 2.0 / _f32(value_count);
    const row: u32 = id / (flowChunkFrames() * width);
    b_dacts[params.dx_off + id] = mean_share * spread * error_value * flowErrorWeight(row);
}

/// THE CHUNK's DELTA TERM ADDED TO THE GRADIENT, ONE THREAD PER (row, number of the chunk) - for a chunk of C >= 2
/// frames (`flowChunkFrames`), after `flow_reference_gradient` left each number's error e in dacts `dy_off`: the mean
/// square of each error's change from a frame of the chunk to the next, mean((e_k - e_(k-1))^2) over the rows, the
/// C - 1 changes and the frame's numbers (Holden's frame-delta loss, an L2 on the velocity's error and so a loss flow
/// matching keeps). "Make the same error, if any, in frames side by side": a chunk's frames err together, not one
/// against the next - jitter the loss now sees. Its gradient at frame k's error, m the changes' count,
///
///     d / d e_k = 2 / m ((e_k - e_(k-1)) [k > 0] - (e_(k+1) - e_k) [k < C - 1])
///
/// times the number's spread (acts `l_off` + its number in its frame), added to the output's gradient in dacts
/// `dx_off`. Each thread reads its neighbours' errors and writes only its own gradient.
pub fn flow_chunk_delta_gradient(id: u32) void {
    const width: u32 = params.in_dim;
    const chunk_frames: u32 = flowChunkFrames();
    const value_count: u32 = params.rows * chunk_frames * width;
    if (id >= value_count) {
        return;
    }
    const chunk_frame: u32 = (id % (chunk_frames * width)) / width;
    const column: u32 = id % width;
    const spread: f32 = b_acts[params.l_off + column];
    const error_value: f32 = b_dacts[params.dy_off + id];
    const change_count: u32 = params.rows * (chunk_frames - 1) * width;
    const change_share: f32 = 2.0 / _f32(change_count);
    var slope: f32 = 0.0;
    if (chunk_frame > 0) {
        slope += error_value - b_dacts[params.dy_off + id - width];
    }
    if (chunk_frame + 1 < chunk_frames) {
        slope -= b_dacts[params.dy_off + id + width] - error_value;
    }
    b_dacts[params.dx_off + id] += change_share * spread * slope;
}

/// THE CONTROL OPERATORS FLOW's SAMPLE BEGUN, ONE THREAD PER (row, number of the chunk) - one chunk of frames
/// (`flowChunkFrames`, frames of `in_dim` numbers) for each of `rows` rollouts sampled side by side
/// (controller.py:997-1000). THE POINTS: each frame's point z = spread e, e the frame's standard normal from the noise
/// at acts `x_off` and the spread at acts `l_off` + its number in its frame - written where the rollout's frames go, at
/// acts `u_off`, where the Euler steps move them and the sample's end leaves the frames. Both regions lie frame by
/// frame, a block of `rows` x `in_dim` a frame ([frame][rollout][number], as the rollouts' room lies). THE INPUT ROWS
/// for the first Euler step, `stride` apart from acts `y_off`: [the chunk's points | z_prev | goal | t] - the points as
/// the network reads them at time `flow_time` (`flowPathScale`: at time 0, as they are); the condition z_prev, the
/// rollout's frame before, at acts `z_off` (packed rows); the goal, the rollout's countdown at the chunk's first frame;
/// the time `flow_time`, the first step's - 0.
///
/// THE COUNTDOWN: each rollout's goal at its start sits at acts `flow_goal_off`, [rollout][goal] - the seconds to its
/// rise in the cap's units, and its mask - and a frame `flow_goal_elapsed` of those units after the start asks for the
/// rise that much sooner, never sooner than now: max(start - elapsed, 0). Once it reaches 0 the goal holds there - be
/// up, and stay up. A rollout with no goal (mask 0) is given none at every frame, (0, 0): the free flow. THE STATE
/// asked follows, as the rollout's goal holds it now (`copyFlowGoalState`): the host writes the goals again between
/// chunks where a rollout's state changes; none asked, all zero.
pub fn flow_sample_begin(id: u32) void {
    const width: u32 = params.in_dim;
    const chunk_frames: u32 = flowChunkFrames();
    const chunk_width: u32 = chunk_frames * width;
    if (id >= params.rows * chunk_width) {
        return;
    }
    const row: u32 = id / chunk_width;
    const chunk_number: u32 = id % chunk_width;
    const chunk_frame: u32 = chunk_number / width;
    const column: u32 = chunk_number % width;
    const frame_number: u32 = (chunk_frame * params.rows + row) * width + column;
    const spread: f32 = b_acts[params.l_off + column];
    const noise: f32 = b_acts[params.x_off + frame_number];
    const point: f32 = spread * noise;
    b_acts[params.u_off + frame_number] = point;
    const row_at: u32 = params.y_off + row * params.stride;
    b_acts[row_at + chunk_number] = flowPathScale(params.flow_time) * point;
    if (chunk_frame != 0) {
        return;
    }
    const previous_value: f32 = b_acts[params.z_off + row * width + column];
    b_acts[row_at + chunk_width + column] = previous_value;
    if (column == 0) {
        const goal_at: u32 = params.flow_goal_off + row * flowGoalWidth();
        const start_countdown: f32 = b_acts[goal_at];
        const mask: f32 = b_acts[goal_at + 1];
        const countdown: f32 = @max(start_countdown - params.flow_goal_elapsed, 0.0) * mask;
        b_acts[row_at + chunk_width + width] = countdown;
        b_acts[row_at + chunk_width + width + 1] = mask;
        copyFlowGoalState(goal_at, row_at + chunk_width + width);
        b_acts[row_at + flowTimeColumn(width, chunk_frames)] = params.flow_time;
    }
}

/// CLASSIFIER-FREE GUIDANCE ON THE RISE GOAL, ONE THREAD PER (row, output number) of `rows` sample rows: the network's
/// outputs at acts `x_off`, `in_dim` numbers a row - first the sample rows' own, each under its goal, then as many
/// rows again, the same rows with their goals dropped - and the guided velocity written over the first:
///
///     v = v_free + w (v_goal - v_free)             w the guidance's weight (`flow_goal_guidance`)
///
/// The flow learned both velocities, its goal dropped from a share of its training rows (`flow_goal_drop`): at w = 1
/// the goal's velocity as trained; above 1 the goal is asked for harder, by as much again of what the goal adds to the
/// free flow's pull (Ho and Salimans, "Classifier-Free Diffusion Guidance", 2022).
pub fn flow_goal_guidance(id: u32) void {
    const width: u32 = params.in_dim;
    if (id >= params.rows * width) {
        return;
    }
    const goal_at: u32 = params.x_off + id;
    const free_at: u32 = params.x_off + params.rows * width + id;
    const goal_velocity: f32 = b_acts[goal_at];
    const free_velocity: f32 = b_acts[free_at];
    b_acts[goal_at] = free_velocity + params.flow_goal_guidance * (goal_velocity - free_velocity);
}

/// THE CONTROL OPERATORS FLOW's EULER STEP, ONE THREAD PER (row, number of the chunk) (controller.py:1001-1004): each
/// point z of the chunk - at acts `u_off`, laid frame by frame as `flow_sample_begin` laid it - moved along the
/// network's velocity V (acts `z_off`, packed rows of the chunk's numbers) in the spreads' units, z += `flow_step`
/// spread V (the spread at acts `l_off` + its number in its frame); the point written again into the input rows at
/// acts `y_off`, `stride` apart, as the network reads it at `flow_time` (`flowPathScale`, `flowInputScale`), and the
/// row's time set to `flow_time` - the next step's. After the last step the points are the chunk's projections
/// (`flow_sample_end`). Where the network answers the clean code (`FlowAnswer`), the way there over the time that is
/// left is the velocity, and the last step lands on what it answered.
pub fn flow_sample_step(id: u32) void {
    const width: u32 = params.in_dim;
    const chunk_frames: u32 = flowChunkFrames();
    const chunk_width: u32 = chunk_frames * width;
    if (id >= params.rows * chunk_width) {
        return;
    }
    const row: u32 = id / chunk_width;
    const chunk_number: u32 = id % chunk_width;
    const chunk_frame: u32 = chunk_number / width;
    const column: u32 = chunk_number % width;
    const frame_number: u32 = (chunk_frame * params.rows + row) * width + column;
    const spread: f32 = b_acts[params.l_off + column];
    const answer: f32 = b_acts[params.z_off + id];
    const was: f32 = b_acts[params.u_off + frame_number];
    var point: f32 = was + params.flow_step * spread * answer;
    if (flowAnswersClean()) {
        const time_left: f32 = 1.0 - (params.flow_time - params.flow_step);
        point = was + params.flow_step * (spread * answer - was) / time_left;
    }
    b_acts[params.u_off + frame_number] = point;
    const row_at: u32 = params.y_off + row * params.stride;
    b_acts[row_at + chunk_number] = flowPathScale(params.flow_time) * point * flowInputScale(spread);
    if (id % chunk_width == 0) {
        b_acts[row_at + flowTimeColumn(width, chunk_frames)] = params.flow_time;
    }
}

/// THE CONTROL OPERATORS FLOW's SAMPLE ENDED, ONE THREAD PER (row, number of a frame) (controller.py:1006): the chunk's
/// frames made from its points - each point P_k, after the last Euler step, the projection of its frame
/// (`flowProjection`) - in order, from the rollout's frame before (acts `z_off`, packed rows): frame k a K-th of the
/// way from frame k - 1 to its projection,
///
///     z_k = P_k / K + (1 - 1 / K) z_(k-1)        (z_k = P_k at K = 1, the reference's)
///
/// clipped into the data's own range - its lowest at acts `l_off` + number, its highest `in_dim` after - before the
/// next frame steps from it, and written over its point at acts `u_off`: the rollout's frames, the last the condition
/// the next chunk is sampled from.
pub fn flow_sample_end(id: u32) void {
    const width: u32 = params.in_dim;
    if (id >= params.rows * width) {
        return;
    }
    const row: u32 = id / width;
    const column: u32 = id % width;
    const chunk_frames: u32 = flowChunkFrames();
    const lowest: f32 = b_acts[params.l_off + column];
    const highest: f32 = b_acts[params.l_off + width + column];
    const projection: f32 = flowProjection();
    const projection_share: f32 = 1.0 / projection;
    const kept_share: f32 = 1.0 - projection_share;
    var frame_value: f32 = b_acts[params.z_off + id];
    var chunk_frame: u32 = 0;
    while (chunk_frame < chunk_frames) : (chunk_frame += 1) {
        const frame_number: u32 = (chunk_frame * params.rows + row) * width + column;
        const projected: f32 = b_acts[params.u_off + frame_number];
        const stepped: f32 = projection_share * projected + kept_share * frame_value;
        frame_value = clamp(stepped, lowest, highest);
        b_acts[params.u_off + frame_number] = frame_value;
    }
}

/// The sign of `value` as the slope of |value|: 1 above zero, -1 below, and 0 at zero itself - PyTorch's gradient of
/// `torch.abs` there, which the Control Operators autoencoder's L1 losses take.
inline fn absSlope(value: f32) f32 {
    if (value > 0) {
        return 1.0;
    }
    if (value < 0) {
        return -1.0;
    }
    return 0.0;
}

/// THE POSE AUTOENCODER's RECONSTRUCTION LOSSES AND THEIR GRADIENT, ONE THREAD PER (pair, number) - the reference's
/// first two losses (train.py:740-741) for `rows` pairs of frames of `in_dim` numbers. The batch's frames are packed
/// rows at acts `x_off` - the pairs' first frames, rows 0 to rows - 1, then their second frames - and the decoder's
/// outputs are packed alike at acts `z_off`. A frame is rebuilt as the decoder's output times the number's spread
/// (acts `l_off` + column), each error weighed by the number's weight (acts `u_off` + column,
/// `character_flow.writePoseWeights`):
///
///     e0 = s d0 - x0,  e1 = s d1 - x1     the two frames' errors
///     ec = e1 - e0                        the change's: (x1' - x0') - (x1 - x0)
///     loss = a mean(w |e|) over both frames + b mean(w |ec|) over the pairs
///            a `autoencoder_value_weight` (3), b `autoencoder_change_weight` (15), n = rows x `in_dim`
///
///     d loss / d d0 = s w (a sign(e0) / 2n - b sign(ec) / n)
///     d loss / d d1 = s w (a sign(e1) / 2n + b sign(ec) / n)
///
/// The gradient at the decoder's outputs goes into dacts `dx_off`, packed as the outputs are; the (pair, number)'s
/// share of the loss into dacts `dy_off` + id, for the log's sum (`stat_sum`).
pub fn autoencoder_reconstruction_gradient(id: u32) void {
    const width: u32 = params.in_dim;
    const pairs: u32 = params.rows;
    if (id >= pairs * width) {
        return;
    }
    const pair: u32 = id / width;
    const column: u32 = id % width;
    const first_at: u32 = pair * width + column;
    const second_at: u32 = (pairs + pair) * width + column;
    const spread: f32 = b_acts[params.l_off + column];
    const weight: f32 = b_acts[params.u_off + column];
    const first_error: f32 = spread * b_acts[params.z_off + first_at] - b_acts[params.x_off + first_at];
    const second_error: f32 = spread * b_acts[params.z_off + second_at] - b_acts[params.x_off + second_at];
    const change_error: f32 = second_error - first_error;
    const value_count: f32 = _f32(pairs * width);
    const value_share: f32 = params.autoencoder_value_weight / (2.0 * value_count);
    const change_share: f32 = params.autoencoder_change_weight / value_count;
    const change_slope: f32 = change_share * absSlope(change_error);
    const first_slope: f32 = value_share * absSlope(first_error) - change_slope;
    const second_slope: f32 = value_share * absSlope(second_error) + change_slope;
    b_dacts[params.dx_off + first_at] = spread * weight * first_slope;
    b_dacts[params.dx_off + second_at] = spread * weight * second_slope;
    const value_loss: f32 = value_share * (@abs(first_error) + @abs(second_error));
    const change_loss: f32 = change_share * @abs(change_error);
    b_dacts[params.dy_off + id] = weight * (value_loss + change_loss);
}

/// THE POSE AUTOENCODER's LATENT LOSSES AND THEIR GRADIENT, ONE THREAD PER (pair, latent number) - the reference's
/// last two losses (train.py:742-743) for `rows` pairs of latents of `in_dim` numbers, the encoder's outputs packed at
/// acts `x_off` as the frames are (the pairs' first latents, then their second):
///
///     loss = a mean|z| over both latents + b mean|z1 - z0| over the pairs
///            a `autoencoder_value_weight` (0.01), b `autoencoder_change_weight` (0.1)
///
/// Its gradient is ADDED to the gradient already at the latents - the decoder's backward's, at its inputs, in dacts
/// `dx_off`, packed as the latents are - so the encoder's backward starts from both; the (pair, number)'s share of the
/// loss goes into dacts `dy_off` + id, for the log's sum (`stat_sum`).
pub fn autoencoder_latent_gradient(id: u32) void {
    const width: u32 = params.in_dim;
    const pairs: u32 = params.rows;
    if (id >= pairs * width) {
        return;
    }
    const pair: u32 = id / width;
    const column: u32 = id % width;
    const first_at: u32 = pair * width + column;
    const second_at: u32 = (pairs + pair) * width + column;
    const first_latent: f32 = b_acts[params.x_off + first_at];
    const second_latent: f32 = b_acts[params.x_off + second_at];
    const change: f32 = second_latent - first_latent;
    const value_count: f32 = _f32(pairs * width);
    const value_share: f32 = params.autoencoder_value_weight / (2.0 * value_count);
    const change_share: f32 = params.autoencoder_change_weight / value_count;
    const change_slope: f32 = change_share * absSlope(change);
    const first_slope: f32 = value_share * absSlope(first_latent) - change_slope;
    const second_slope: f32 = value_share * absSlope(second_latent) + change_slope;
    b_dacts[params.dx_off + first_at] += first_slope;
    b_dacts[params.dx_off + second_at] += second_slope;
    const value_loss: f32 = value_share * (@abs(first_latent) + @abs(second_latent));
    b_dacts[params.dy_off + id] = value_loss + change_share * @abs(change);
}

/// EACH COLUMN's OWN SCALE AND OFFSET, ONE THREAD PER (row, column): y = x scale + offset over `rows` packed rows of
/// `in_dim` numbers, from acts `x_off` into acts `y_off`, the column's scale at acts `u_off` + column and its offset
/// at acts `l_off` + column. The reference's two steps around its decoder when a flow's sample is decoded
/// (controller.py:1012): the latent un-normalised, z x Zscale + Zoffset, before it; its output times the pose's
/// spreads (offsets 0), after it.
pub fn column_affine(id: u32) void {
    const width: u32 = params.in_dim;
    if (id >= params.rows * width) {
        return;
    }
    const column: u32 = id % width;
    const scale: f32 = b_acts[params.u_off + column];
    const offset: f32 = b_acts[params.l_off + column];
    b_acts[params.y_off + id] = b_acts[params.x_off + id] * scale + offset;
}

// -- THE CHUNK CODE: A CHUNK OF FRAMES IN ONE SMALL CODE, AND A FLOW OVER THE CODES --
//
// A chunk of C frames after a frame x_0 compressed into one code of a few numbers (DART's motion primitive, Zhao, Li
// and Tang 2024): an encoder reads the window [x_0 | x_1 .. x_C], a decoder rebuilds the chunk from [x_0 | code] -
// both given the frame before, so the code holds only what x_0 does not already say. The decoder writes each frame
// as a CHANGE from x_0 in the spreads' units, x'_k = x_0 + s d_k: the frame before is carried exactly, whatever pose
// it is, and the chunk starts where it is - no frame of it is ever encoded on its own. A flow then draws a chunk's
// code given the frame before and the goal; the chunk's frames are decoded, and its last is the next chunk's frame
// before. DART measured its latent model against the same model on the raw motion: the peak jerk 0.06 against 0.20.

/// THE CHUNK AUTOENCODER's RECONSTRUCTION LOSSES AND THEIR GRADIENT, ONE THREAD PER (window, number of the chunk),
/// for `rows` windows of a frame and the C frames after it (`flowChunkFrames`), `in_dim` numbers a frame. A window is
/// one row at acts `x_off` (`timescale_rows`, window by window); the decoder's outputs, one row a window at acts
/// `z_off`:
///
///     window row          [ x_0 | x_1 | x_2 | ... | x_C ]     the frame before, then the chunk
///     decoder's row             [ d_1 | d_2 | ... | d_C ]     each frame's change from x_0, in the spreads' units
///
/// Frame k is rebuilt as x'_k = x_0 + s d_k, s the number's spread (acts `l_off` + number); x'_0 is x_0 itself - the
/// frame before is given to the decoder, never rebuilt. Each error is weighed by the number's weight (acts `u_off` +
/// number, `character_flow.writePoseWeights`):
///
///     e_k  = x'_k - x_k                                  each frame's error, k = 1 .. C
///     ec_k = (x'_k - x'_(k-1)) - (x_k - x_(k-1))         each change's error; ec_1, from x_0, is the seam's
///     loss = a mean(w |e|) + b mean(w |ec|)              a `autoencoder_value_weight` (3), b
///                                                        `autoencoder_change_weight` (15); each mean over the
///                                                        n = rows x C x `in_dim` numbers
///
/// The pose autoencoder's two losses (the reference's 3 and 15), over a chunk. d_k enters three terms: e_k; ec_k, as
/// the later frame of its change; and ec_(k+1), as the earlier frame of the next change - there with its sign turned.
/// So, with sign(0) = 0 as PyTorch takes |x|'s slope (`absSlope`),
///
///     d loss / d d_k = s w (a sign(e_k) + b sign(ec_k) - b sign(ec_(k+1))) / n       the last term only for k < C
///
/// written into dacts `dx_off`, packed as the decoder's outputs; each (window, number)'s share of the loss into dacts
/// `dy_off`, for the log's sum.
pub fn chunk_autoencoder_gradient(id: u32) void {
    const width: u32 = params.in_dim;
    const chunk_frames: u32 = flowChunkFrames();
    const chunk_width: u32 = chunk_frames * width;
    const value_count: u32 = params.rows * chunk_width;
    if (id >= value_count) {
        return;
    }
    // This thread's number: number `column` of frame k = `chunk_frame` + 1 of window `window`.
    const window: u32 = id / chunk_width;
    const chunk_number: u32 = id % chunk_width;
    const chunk_frame: u32 = chunk_number / width;
    const column: u32 = chunk_number % width;
    const is_last_frame: bool = chunk_frame + 1 == chunk_frames;
    const window_at: u32 = params.x_off + window * (chunk_width + width);
    const changes_at: u32 = params.z_off + window * chunk_width;
    const spread: f32 = b_acts[params.l_off + column];
    const weight: f32 = b_acts[params.u_off + column];
    // The data's frames k - 1 and k, and the rebuilt ones: x_0 plus the spread times the change - none at k = 0.
    const first_value: f32 = b_acts[window_at + column];
    const value_before: f32 = b_acts[window_at + chunk_frame * width + column];
    const value: f32 = b_acts[window_at + (chunk_frame + 1) * width + column];
    const change: f32 = b_acts[changes_at + chunk_number];
    var change_before: f32 = 0.0;
    if (chunk_frame > 0) {
        change_before = b_acts[changes_at + chunk_number - width];
    }
    const rebuilt: f32 = first_value + spread * change;
    const rebuilt_before: f32 = first_value + spread * change_before;
    const value_error: f32 = rebuilt - value;
    const change_error: f32 = (rebuilt - rebuilt_before) - (value - value_before);
    // The next change, from frame k to frame k + 1, where frame k is the earlier frame: its slope with its sign turned.
    var change_slope: f32 = absSlope(change_error);
    if (!is_last_frame) {
        const value_after: f32 = b_acts[window_at + (chunk_frame + 2) * width + column];
        const rebuilt_after: f32 = first_value + spread * b_acts[changes_at + chunk_number + width];
        const change_error_after: f32 = (rebuilt_after - rebuilt) - (value_after - value);
        change_slope -= absSlope(change_error_after);
    }
    const count: f32 = _f32(value_count);
    const value_share: f32 = params.autoencoder_value_weight * weight / count;
    const change_share: f32 = params.autoencoder_change_weight * weight / count;
    const slope: f32 = value_share * absSlope(value_error) + change_share * change_slope;
    b_dacts[params.dx_off + id] = spread * slope;
    b_dacts[params.dy_off + id] = value_share * @abs(value_error) + change_share * @abs(change_error);
}

/// THE CHUNK CODE's GRADIENT AT THE ENCODER's OUTPUTS, ONE THREAD PER (window, number of the code). The code reaches
/// the loss two ways: through the decoder, which reads it beside x_0, and through its own small L1, the reference's
/// on its latent (c mean|z| over `rows` x `in_dim`, c `autoencoder_value_weight`, 0.01). The decoder's backward has
/// left the gradient at its whole input row in dacts `dy_off`, `stride` numbers a row:
///
///     decoder's input gradient    [ d/d x_0 (unused: x_0 is data) | d/d code ]      the code's from column `col`
///
/// Each thread takes its number of the code's part and adds the L1's slope, c sign(z) / n, the code at acts `x_off`
/// (the encoder's outputs, packed): the gradient at the encoder's outputs, written packed into dacts `dx_off`, where
/// the encoder's backward starts. Each number's share of the L1 goes into dacts `code_terms_off`, for the log's sum.
pub fn chunk_code_gradient(id: u32) void {
    const width: u32 = params.in_dim;
    if (id >= params.rows * width) {
        return;
    }
    const window: u32 = id / width;
    const column: u32 = id % width;
    const code: f32 = b_acts[params.x_off + id];
    const from_decoder: f32 = b_dacts[params.dy_off + window * params.stride + params.col + column];
    const share: f32 = params.autoencoder_value_weight / _f32(params.rows * width);
    b_dacts[params.dx_off + id] = from_decoder + share * absSlope(code);
    b_dacts[params.code_terms_off + id] = share * @abs(code);
}

/// THE SOURCE's DRAW FOR NUMBER `number` OF TRAINING ROW `row`, in the spreads' units: N(0, 1), the row's own under
/// the update's seed (`latStepSeed`'s draw 0) - or, where the batch's noise is paired (`flow_noise_pairs`) and the
/// row's window names a row of the noise table (its fifth float, `timescale_window_floats` a window from acts
/// `flow_windows_off`), that row's number (`flow_noises_off`, `in_dim` a row): the noise the window's chunk was sampled
/// under. A refit paired so learns what that noise made: the chosen get-up's chunk as the body lived it, drawn from the
/// noise that drew the chunk the body was given - reflow, with the physics between the noise and its pair.
inline fn flowSourceDraw(row: u32, number: u32) f32 {
    if (params.flow_noise_pairs != 0) {
        const window_at: u32 = params.flow_windows_off + row * timescale_window_floats;
        const noise_row: f32 = b_acts[window_at + 4];
        if (noise_row >= 0.0) {
            const table_row: u32 = @trunc(noise_row);
            return b_acts[params.flow_noises_off + table_row * params.in_dim + number];
        }
    }
    return latGaussian(latStepSeed(params.lat_seed, 0), row, number);
}

/// A training row's path point for the code's number `number` at time `time`, drawn as `code_flow_rows` draws the
/// row's - for the kernels that lay a row again after it (a shortcut's consistency rows, a mean flow's directions):
/// its source (`flowSourceDraw`) in the number's spread (acts `l_off`), and its code (acts `x_off`, `in_dim` a row),
/// (1 - t) z~ + t code.
inline fn codePathPoint(row: u32, number: u32, time: f32) f32 {
    const width: u32 = params.in_dim;
    const spread: f32 = b_acts[params.l_off + number];
    const source: f32 = spread * flowSourceDraw(row, number);
    const code: f32 = b_acts[params.x_off + row * width + number];
    return (1.0 - time) * source + time * code;
}

/// THE PATH SCALE's SLOPE, dc/dt at `time` (`flowPathScale`): c = 1 / sqrt(t^2 + (1 - t)^2), so
/// dc/dt = -(1/2) (t^2 + (1 - t)^2)^(-3/2) (2t - 2(1 - t)) = (1 - 2t) c^3 - and 0 where the scaling is off, c being 1.
/// What the network reads of a point moving along the path, c(t) z_t, moves by c'(t) z_t + c(t) dz_t/dt.
inline fn flowPathScaleSlope(time: f32) f32 {
    if (params.flow_path_scaling == 0) {
        return 0.0;
    }
    const scale: f32 = flowPathScale(time);
    return (1.0 - 2.0 * time) * scale * scale * scale;
}

/// A MEAN FLOW's TRAINING ROW (`meanFlowRow`): where on the path it starts, and the jump it learns from there - 0 for
/// a row of flow matching.
const MeanFlowRow = struct {
    time: f32,
    jump: f32,
};

/// A draw `standard` of N(0, 1) moved onto the logit-normal the mean flow's times come from: sigmoid(location + scale
/// x standard), with the location and scale of `flow_mean_time_location` and `flow_mean_time_scale`.
inline fn meanFlowTime(standard: f32) f32 {
    const logit: f32 = params.flow_mean_time_location + params.flow_mean_time_scale * standard;
    return zm.sigmoid(logit);
}

/// TRAINING ROW `row`'s START AND JUMP, for a mean flow (Geng, Deng, Bai, Kolter and He, "Mean Flows for One-step
/// Generative Modeling", 2025; its times as "Improved Mean Flows", 2025, draws them): two times from the logit-normal
/// (`meanFlowTime`), each from its own standard normal under the update's seed (`latStepSeed`'s draw 1, numbers 0 and
/// 1 of the row) - the earlier the start t, the later the landing, the jump h their difference. A row past the batch's
/// first `flow_mean_jump_rows` jumps nothing - flow matching's row, the instant's velocity at the same start. The
/// papers draw from logit-normal(-0.4, 1) with the data at time 0 and the noise at 1; here the noise is at 0 and the
/// data at 1, so the same draw is logit-normal(+0.4, 1) - more rows nearer the data, as theirs are - and the start is
/// the earlier time where theirs is the later. Every kernel of an update reads a row's alike.
inline fn meanFlowRow(row: u32) MeanFlowRow {
    const time_seed: u32 = latStepSeed(params.lat_seed, 1);
    const first_time: f32 = meanFlowTime(latGaussian(time_seed, row, 0));
    const second_time: f32 = meanFlowTime(latGaussian(time_seed, row, 1));
    const start: f32 = @min(first_time, second_time);
    if (row >= params.flow_mean_jump_rows) {
        const flow_row: MeanFlowRow = .{ .time = start, .jump = 0.0 };
        return flow_row;
    }
    const landing: f32 = @max(first_time, second_time);
    const jump_row: MeanFlowRow = .{ .time = start, .jump = landing - start };
    return jump_row;
}

/// TRAINING ROW `row`'s GOAL GAIN, as its column holds it ("Improved Mean Flows", 2025, draws the gain so): w from
/// the power law p(w) ~ w^-beta on [1, W] - W `flow_goal_gain_most`, beta `flow_goal_gain_power`, the papers' 8 and 1
/// for their smallest model, 2 for the larger - more rows at gains near 1, where samples are mostly taken. Drawn by its
/// distribution's inverse from a uniform u (`latStepSeed`'s draw 6, under the update's seed):
///
///     beta = 1        F(w) = ln w / ln W                              w = W^u
///     beta other      F(w) = (w^(1-beta) - 1) / (W^(1-beta) - 1)      w = (1 + u (W^(1-beta) - 1))^(1 / (1-beta))
///
/// The column holds 1 - 1/w - from 0 (no guidance) to 1 - 1/W - the share the guided target gives the network's own
/// difference of the goal's velocity and the free one (`goal_gain_free_target`), and a number the network reads at
/// the size of the time's.
inline fn goalGainColumn(row: u32) f32 {
    const gain_seed: u32 = latStepSeed(params.lat_seed, 6);
    const uniform: f32 = latUniform(gain_seed, row);
    const most: f32 = params.flow_goal_gain_most;
    const rest_power: f32 = 1.0 - params.flow_goal_gain_power;
    var gain: f32 = pow(most, uniform);
    if (@abs(rest_power) > 1.0e-6) {
        const most_rest: f32 = pow(most, rest_power);
        gain = pow(1.0 + uniform * (most_rest - 1.0), 1.0 / rest_power);
    }
    return 1.0 - 1.0 / gain;
}

/// CODES WRITTEN BY HAND, ONE THREAD PER (window, number that is a sum) (`motion_code.MotionCode.write`): of each of
/// `rows` windows at acts `x_off` - `stride` apart, the frame before a chunk and the chunk's `flow_chunk_frames`,
/// `in_dim` numbers each - the first `count` numbers of its code, `out_dim` wide, packed at acts `y_off`. What each is
/// lies at acts `t_off`, five numbers a row (`character_flow_kit.CodeRow`): one of a frame's numbers, times one cosine
/// (acts `u_off`, [cosine][frame]) and summed over the chunk - the number itself, or how much it changed since the
/// frame before - then times a factor, and a bias more.
///
/// Summed as it is said and not by a network's layer: on tensor cores a layer's numbers are rounded to eight bits, and
/// of what changes from frame to frame that leaves little (Dec 24: 7 mm off, where half of the numbers vary by 9).
pub fn code_cosines(id: u32) void {
    if (id >= params.rows * params.count) {
        return;
    }
    const number: u32 = id % params.count;
    const window: u32 = id / params.count;
    const row_at: u32 = params.t_off + 5 * number;
    const column: u32 = @trunc(b_acts[row_at]);
    const cosine: u32 = @trunc(b_acts[row_at + 1]);
    const changes: f32 = b_acts[row_at + 2];
    const frames: u32 = flowChunkFrames();
    const column_at: u32 = params.x_off + window * params.stride + column;
    var before: f32 = b_acts[column_at];
    var sum: f32 = 0.0;
    var frame: u32 = 0;
    while (frame < frames) : (frame += 1) {
        const now: f32 = b_acts[column_at + (frame + 1) * params.in_dim];
        sum += b_acts[params.u_off + cosine * frames + frame] * (now - changes * before);
        before = now;
    }
    b_acts[params.y_off + window * params.out_dim + number] = b_acts[row_at + 3] * sum + b_acts[row_at + 4];
}

/// AND THEIR SIZES, ONE THREAD PER (code, size): of each of `rows` codes, `in_dim` numbers packed at acts `x_off`, the
/// last `count` are each the length of some of the others - of the so many numbers from a first one on, all together,
/// times a weight, the three of them a row at acts `t_off` (`character_flow_kit.CodeSize`).
pub fn code_sizes(id: u32) void {
    if (id >= params.rows * params.count) {
        return;
    }
    const size: u32 = id % params.count;
    const code_at: u32 = params.x_off + (id / params.count) * params.in_dim;
    const size_at: u32 = params.t_off + 3 * size;
    const first: u32 = @trunc(b_acts[size_at]);
    const numbers: u32 = @trunc(b_acts[size_at + 1]);
    var squares: f32 = 0.0;
    var number: u32 = 0;
    while (number < numbers) : (number += 1) {
        const value: f32 = b_acts[code_at + first + number];
        squares += value * value;
    }
    b_acts[code_at + params.in_dim - params.count + size] = b_acts[size_at + 2] * @sqrt(squares);
}

/// THE FLOW OVER CHUNK CODES' TRAINING ROWS, ONE THREAD PER (row, number of the code or of its condition): the
/// reference's step (`flow_reference_rows`) for a path whose point is a chunk's code - `in_dim` numbers, normalised,
/// packed at acts `x_off` a row - drawn after a frame of another width, `flow_condition_width` numbers: the window's
/// x_0, the first frame of each row's window at acts `z_off` (rows `count` apart, as `timescale_rows` lays windows one
/// row each). The code's spreads at acts `l_off`, the frame's at acts `u_off`. Under the seeds `flow_reference_rows`
/// draws from (`latStepSeed`), for row r:
///
///     the source       z~ = spread e, a code's number at a time - e the row's own draw, or the noise its window's
///                      chunk was sampled under where the batch is paired (`flowSourceDraw`)
///     the time         t, the row's uniform
///     the path         z_bar = (1 - t) z~ + t code, given the network times c(t) (`flowPathScale`), and each number
///                      at one size where the flow reads them so (`flowInputScale`)
///     the condition    x_0 + lat_sigma u spread' e', each of the frame's numbers its own spread's
///     the goal         the row's own (acts `flow_goal_off`, [row][goal]: `timescale_goals`' frame 1), or none
///     the target       code - z~, or the code (`FlowAnswer`)
///
/// Each row is `stride` numbers apart from acts `y_off`, and a row's threads split it so:
///
///     input row    [ z_bar (in_dim) | x_0 noised (condition width) | goal (2) | t | d ]
///     threads        one a number     one a number - the first two     ^         ^   ^
///                    of the code      also write the goal's two -------+         |   |
///                                     numbers, the first the time and the step --+---+
///
/// The step d is a shortcut flow's (`flowShortcutLevels` above 0): every row is first laid as flow matching's, its
/// time on the finest steps' grid (`shortcutGridTime`) and its step the finest (`shortcutStepColumn` of L) - the
/// velocity at an instant - and the consistency rows are laid again after (`shortcut_rows`). Or it is a mean flow's
/// jump h (`flow_mean`): each row's time and jump its own (`meanFlowRow`) - the target the same straight velocity,
/// which a jump row learns through its derivative along the path (`mean_flow_gradient`) - and, where the goal's gain
/// is a column (`flow_goal_gain`), the row's gain after the jump (`goalGainColumn`). The targets are packed into dacts
/// `dx_off`, where the loss's gradient reads them as a chunk of one frame.
pub fn code_flow_rows(id: u32) void {
    const width: u32 = params.in_dim;
    const condition_width: u32 = flowConditionWidth(width);
    const row_numbers: u32 = width + condition_width;
    if (id >= params.rows * row_numbers) {
        return;
    }
    const row: u32 = id / row_numbers;
    const number: u32 = id % row_numbers;
    const time_seed: u32 = latStepSeed(params.lat_seed, 1);
    const share_seed: u32 = latStepSeed(params.lat_seed, 2);
    const condition_seed: u32 = latStepSeed(params.lat_seed, 3);
    const is_shortcut: bool = flowShortcutLevels() > 0;
    const is_mean_flow: bool = params.flow_mean != 0;
    const drawn_time: f32 = latUniform(time_seed, row);
    var time: f32 = if (is_shortcut) shortcutGridTime(drawn_time) else drawn_time;
    var jump: f32 = 0.0;
    if (is_mean_flow) {
        const mean_row: MeanFlowRow = meanFlowRow(row);
        time = mean_row.time;
        jump = mean_row.jump;
    }
    if (flowIsSharp()) {
        time = meanFlowTime(latGaussian(time_seed, row, 0));
    }
    const row_at: u32 = params.y_off + row * params.stride;
    if (number < width) {
        const spread: f32 = b_acts[params.l_off + number];
        const source: f32 = spread * flowSourceDraw(row, number);
        const code: f32 = b_acts[params.x_off + row * width + number];
        const path_point: f32 = (1.0 - time) * source + time * code;
        b_acts[row_at + number] = flowPathScale(time) * path_point * flowInputScale(spread);
        b_dacts[params.dx_off + row * width + number] = if (flowAnswersClean()) code else code - source;
        return;
    }
    const column: u32 = number - width;
    const frame_spread: f32 = b_acts[params.u_off + column];
    const condition_share: f32 = params.lat_sigma * latUniform(share_seed, row);
    const condition_noise: f32 = frame_spread * latGaussian(condition_seed, row, column);
    const first_value: f32 = b_acts[params.z_off + row * params.count + column];
    b_acts[row_at + width + column] = first_value + condition_share * condition_noise;
    if (column != 0) {
        return;
    }
    const row_goal_at: u32 = params.flow_goal_off + row * flowGoalWidth();
    writeTrainingGoal(row_goal_at, row_at + width + condition_width, flowGoalDropped(row));
    const time_column: u32 = flowTimeColumn(width, 1);
    b_acts[row_at + time_column] = time;
    if (is_shortcut) {
        b_acts[row_at + time_column + 1] = shortcutStepColumn(flowShortcutLevels());
    }
    if (is_mean_flow) {
        b_acts[row_at + time_column + 1] = jump;
    }
    if (params.flow_goal_gain != 0) {
        b_acts[row_at + time_column + 2] = goalGainColumn(row);
    }
}

/// THE FLOW OVER CHUNK CODES' SAMPLE BEGUN, ONE THREAD PER (row, number of the code or of its condition): for `rows`
/// rollouts side by side, each code's point z = spread e (the noise at acts `x_off`, [rollout][number]; the code's
/// spreads at acts `l_off`), written at acts `u_off` for the Euler steps (`flow_sample_step`, a chunk of one frame) and
/// into the input rows - [z_bar | x_0 | goal | t | d], `stride` apart from acts `y_off` - as the network reads it at
/// `flow_time`; the condition, each rollout's frame before (packed rows of `flow_condition_width` at acts `z_off`);
/// the goal, its countdown at the chunk's first frame as `flow_sample_begin` writes it; the time; and a shortcut
/// flow's step column, the level of the sample's own Euler step (`flow_step`, `shortcutLevelOf`) - or a mean flow's
/// jump column, the step itself, each step one jump of `flow_step` (`flow_mean`), and where the goal's gain is a
/// column, the sample's gain w as the column holds it, 1 - 1/w (`flow_goal_guidance`) - the same at every step of the
/// sample, which `flow_sample_step` leaves as it is.
pub fn code_sample_begin(id: u32) void {
    const width: u32 = params.in_dim;
    const condition_width: u32 = flowConditionWidth(width);
    const row_numbers: u32 = width + condition_width;
    if (id >= params.rows * row_numbers) {
        return;
    }
    const row: u32 = id / row_numbers;
    const number: u32 = id % row_numbers;
    const row_at: u32 = params.y_off + row * params.stride;
    if (number < width) {
        const spread: f32 = b_acts[params.l_off + number];
        const point: f32 = spread * b_acts[params.x_off + row * width + number];
        b_acts[params.u_off + row * width + number] = point;
        b_acts[row_at + number] = flowPathScale(params.flow_time) * point * flowInputScale(spread);
        return;
    }
    const column: u32 = number - width;
    b_acts[row_at + width + column] = b_acts[params.z_off + row * condition_width + column];
    if (column != 0) {
        return;
    }
    const goal_at: u32 = params.flow_goal_off + row * flowGoalWidth();
    const start_countdown: f32 = b_acts[goal_at];
    const mask: f32 = b_acts[goal_at + 1];
    const countdown: f32 = @max(start_countdown - params.flow_goal_elapsed, 0.0) * mask;
    b_acts[row_at + width + condition_width] = countdown;
    b_acts[row_at + width + condition_width + 1] = mask;
    copyFlowGoalState(goal_at, row_at + width + condition_width);
    const time_column: u32 = flowTimeColumn(width, 1);
    b_acts[row_at + time_column] = params.flow_time;
    if (flowShortcutLevels() > 0) {
        b_acts[row_at + time_column + 1] = shortcutStepColumn(shortcutLevelOf(params.flow_step));
    }
    if (params.flow_mean != 0) {
        b_acts[row_at + time_column + 1] = params.flow_step;
    }
    if (params.flow_goal_gain != 0) {
        b_acts[row_at + time_column + 2] = 1.0 - 1.0 / params.flow_goal_guidance;
    }
}

/// THE SHORTCUT's CONSISTENCY ROWS BEGUN, ONE THREAD PER (consistency row, number of the code). The shortcut model
/// (Frans, Hafner, Levine and Abbeel, "One Step Diffusion via Shortcut Models", 2025): a network told the step d it is
/// asked to take says where that step lands, as a velocity u(z_t, t, d) with z_t + d u the landing. At the finest d it
/// is flow matching's velocity, learned from the data; every larger step is learned from two steps of half its size,
///
///     u(z_t, t, D)  <-  (u1 + u2) / 2        u1 = u(z_t, t, D/2),   u2 = u(z_t + (D/2) u1, t + D/2, D/2)
///
/// the one step that lands where the two half steps land. Level by level the whole way is learned from the finest
/// steps up, and one step of the whole way then lands where many small ones would. After `code_flow_rows` laid every
/// row of the batch as flow matching's, the rows from `flow_shortcut_first_row` to `rows` become consistency rows: each
/// its level, step and time (`shortcutRow`), its path point at that time (`codePathPoint`) given the network at
/// c(t), its time column t and its step column the half step's level, one finer than its own - the first of the two
/// half steps taken from it next. Its condition and goal stay as `code_flow_rows` wrote them. The input rows `stride`
/// apart from acts `y_off`; the codes at acts `x_off`, their spreads at acts `l_off`.
pub fn shortcut_rows(id: u32) void {
    const width: u32 = params.in_dim;
    const first_row: u32 = params.flow_shortcut_first_row;
    if (id >= (params.rows - first_row) * width) {
        return;
    }
    const row: u32 = first_row + id / width;
    const number: u32 = id % width;
    const shortcut_row: ShortcutRow = shortcutRow(row);
    const point: f32 = codePathPoint(row, number, shortcut_row.time);
    const row_at: u32 = params.y_off + row * params.stride;
    b_acts[row_at + number] = flowPathScale(shortcut_row.time) * point;
    if (number != 0) {
        return;
    }
    const time_column: u32 = flowTimeColumn(width, 1);
    b_acts[row_at + time_column] = shortcut_row.time;
    b_acts[row_at + time_column + 1] = shortcutStepColumn(shortcut_row.level + 1);
}

/// THE SHORTCUT's FIRST HALF STEP TAKEN, ONE THREAD PER (consistency row, number of the code): the half step's velocity
/// - the averaged network's output at acts `z_off`, the consistency rows' packed from the first - in the code's own
/// units, u1 = spread V, kept in the row's target (dacts `dx_off`, `in_dim` a row) for `shortcut_target`; and the path
/// point moved by it, z + (D / 2) u1, clipped (`shortcutClip`), written into the row at c(t + D / 2) with the time
/// t + D / 2: the second half step's start.
pub fn shortcut_midpoint(id: u32) void {
    const width: u32 = params.in_dim;
    const first_row: u32 = params.flow_shortcut_first_row;
    if (id >= (params.rows - first_row) * width) {
        return;
    }
    const consistency_row: u32 = id / width;
    const row: u32 = first_row + consistency_row;
    const number: u32 = id % width;
    const shortcut_row: ShortcutRow = shortcutRow(row);
    const half_step: f32 = 0.5 * shortcut_row.step;
    const spread: f32 = b_acts[params.l_off + number];
    const first_velocity: f32 = spread * b_acts[params.z_off + consistency_row * width + number];
    b_dacts[params.dx_off + row * width + number] = first_velocity;
    const point: f32 = codePathPoint(row, number, shortcut_row.time);
    const middle_time: f32 = shortcut_row.time + half_step;
    const middle_point: f32 = shortcutClip(point + half_step * first_velocity, spread);
    const row_at: u32 = params.y_off + row * params.stride;
    b_acts[row_at + number] = flowPathScale(middle_time) * middle_point;
    if (number == 0) {
        b_acts[row_at + flowTimeColumn(width, 1)] = middle_time;
    }
}

/// THE SHORTCUT's TARGET, ONE THREAD PER (consistency row, number of the code): the second half step's velocity
/// u2 = spread V (the averaged network's output at acts `z_off`, read as `shortcut_midpoint` read the first's) and the
/// first's u1 (dacts `dx_off`) made into the row's target, their mean (u1 + u2) / 2, clipped (`shortcutClip`); and the
/// row given back its own start - the path point at c(t), the time t, the step column its own level's - which the
/// batch's training pass reads (`flow_reference_gradient`). The target is the averaged network's, held fixed: no
/// gradient flows through the half steps.
pub fn shortcut_target(id: u32) void {
    const width: u32 = params.in_dim;
    const first_row: u32 = params.flow_shortcut_first_row;
    if (id >= (params.rows - first_row) * width) {
        return;
    }
    const consistency_row: u32 = id / width;
    const row: u32 = first_row + consistency_row;
    const number: u32 = id % width;
    const shortcut_row: ShortcutRow = shortcutRow(row);
    const spread: f32 = b_acts[params.l_off + number];
    const second_velocity: f32 = spread * b_acts[params.z_off + consistency_row * width + number];
    const target_at: u32 = params.dx_off + row * width + number;
    const first_velocity: f32 = b_dacts[target_at];
    const mean_velocity: f32 = 0.5 * (first_velocity + second_velocity);
    b_dacts[target_at] = shortcutClip(mean_velocity, spread);
    const point: f32 = codePathPoint(row, number, shortcut_row.time);
    const row_at: u32 = params.y_off + row * params.stride;
    b_acts[row_at + number] = flowPathScale(shortcut_row.time) * point;
    if (number != 0) {
        return;
    }
    const time_column: u32 = flowTimeColumn(width, 1);
    b_acts[row_at + time_column] = shortcut_row.time;
    b_acts[row_at + time_column + 1] = shortcutStepColumn(shortcut_row.level);
}

/// THE MEAN FLOW's BOUNDARY ROWS, ONE THREAD PER JUMP ROW: the jump column of each of a training batch's first
/// `flow_mean_jump_rows` input rows set to 0 - so that the network's next pass over those rows alone gives each row's
/// velocity at its start, an instant's, v^ = u(z_t, t, 0): the direction the row's derivative along its path is taken
/// in (`mean_flow_tangent_rows`), which gives the row its jump back. The rows `stride` apart from acts `y_off`, the
/// code `in_dim` wide.
pub fn mean_flow_boundary(id: u32) void {
    if (id >= params.flow_mean_jump_rows) {
        return;
    }
    const jump_column: u32 = flowTimeColumn(params.in_dim, 1) + 1;
    b_acts[params.y_off + id * params.stride + jump_column] = 0.0;
}

/// THE GOAL's GAIN, ITS FREE ROWS, ONE THREAD PER (row, number of the input row): each of a training batch's `rows`
/// input rows (acts `y_off`, `stride` apart) copied to acts `u_off` (as far apart) with its goal dropped - the goal's
/// numbers 0, as `code_flow_rows` drops a goal - its jump 0 and its gain's column 0, a gain of 1: the network's pass
/// over them gives each row's FREE velocity at its start, v_free = u(z_t, t, 0 | no goal, 1), which the guided target
/// weighs the goal's velocity against (`goal_gain_free_target`). The free velocity at a gain of 1 as iMF's code asks
/// for it (its `v_fn`, the unconditional half at omega 1): without a goal the network is taught one field at every
/// gain - a dropped row's target is the data's velocity alone - so its gain changes nothing there. The code `in_dim`
/// wide.
pub fn goal_gain_free_rows(id: u32) void {
    const row_width: u32 = params.stride;
    if (id >= params.rows * row_width) {
        return;
    }
    const column: u32 = id % row_width;
    const width: u32 = params.in_dim;
    const goal_column: u32 = width + flowConditionWidth(width);
    const jump_column: u32 = flowTimeColumn(width, 1) + 1;
    const gain_column: u32 = jump_column + 1;
    const is_goal: bool = column >= goal_column and column < goal_column + flowGoalWidth();
    const is_dropped: bool = is_goal or column == jump_column or column == gain_column;
    const value: f32 = b_acts[params.y_off + id];
    b_acts[params.u_off + id] = if (is_dropped) 0.0 else value;
}

/// THE GOAL's GAIN, THE FREE VELOCITY's SHARE OF THE TARGET, ONE THREAD PER (row, number of the code): the guided
/// target ("Improved Mean Flows", 2025) of a row of gain w is
///
///     v_g = (code - z~) + (1 - 1/w) (v_goal - v_free)
///
/// v_goal the network's own velocity at the row's start and its gain, with the goal, and v_free its velocity there
/// without the goal (at a gain of 1, `goal_gain_free_rows`) - held as data. Its expectation over the data's noise,
/// E[code - z~] = v_c (the goal's true velocity), makes the network's fixed point the guided field:
/// v = v_c + (1 - 1/w)(v - v_free) gives v = v_free + w (v_c - v_free), classifier-free guidance at gain w, learned -
/// so a sample asks for any gain in one pass. Here the free share: each target at dacts `dx_off` (packed rows,
/// `in_dim`) less (1 - 1/w) spread V_free - V_free the network's pass over the free rows at acts `z_off`, packed; the
/// spreads at acts `l_off`; the row's 1 - 1/w its input row's gain column (acts `y_off`, `stride` apart). The goal's
/// share is added where the goal's velocity is known: a jump row's after its boundary pass (`mean_flow_tangent_rows`),
/// a row of flow matching's from the batch's own pass (`mean_flow_gradient`). A row whose goal was dropped
/// (`flowGoalDropped`) takes neither share - its target the data's velocity alone, as iMF's code drops a class.
pub fn goal_gain_free_target(id: u32) void {
    const width: u32 = params.in_dim;
    if (id >= params.rows * width) {
        return;
    }
    const row: u32 = id / width;
    if (flowGoalDropped(row)) {
        return;
    }
    const number: u32 = id % width;
    const gain_column: u32 = flowTimeColumn(width, 1) + 2;
    const gain_share: f32 = b_acts[params.y_off + row * params.stride + gain_column];
    const spread: f32 = b_acts[params.l_off + number];
    const free_velocity: f32 = spread * b_acts[params.z_off + id];
    b_dacts[params.dx_off + id] -= gain_share * free_velocity;
}

/// THE MEAN FLOW's DIRECTION, ONE THREAD PER (jump row, number of its input row): how each jump row's input moves as
/// its start moves along the path with its landing held - the direction the network's derivative is taken in
/// (`kit_mlp.KitSkipNetwork.tangent`), d/dt of [c(t) z_t | condition | goal | t | h] with t + h fixed:
///
///     the path's point   c'(t) z_t + c(t) v^       c' the path scale's slope (`flowPathScaleSlope`), v^ the point's
///                                                  velocity
///     the condition      0                         the frame before and the goal do not move along a path
///     the time           1
///     the jump           -1                        the landing held, a later start jumps less
///
/// v^ is the network's own velocity at the start, spread V^ - the boundary pass's output at acts `z_off` (packed jump
/// rows, `in_dim` a row), the code's spreads at acts `l_off` - rather than the data's straight velocity: the
/// derivative is then the network's along its own path, which a sample follows, and the loss's target the data's
/// alone ("Improved Mean Flows", 2025: the target no longer moves with the network). Where
/// `mean_flow_direction_source` is 1, v^ is instead each row's own straight velocity, its target at dacts `dy_off`
/// (packed, `in_dim`) - the original MeanFlow's direction, which iMF's first finding replaced; no boundary pass is
/// then needed (zimrnum_flow's plan, 1.11 and U8). The point z_t is the row's again
/// (`codePathPoint`, at the row's start, `meanFlowRow`). The direction's rows go to acts `u_off`, `stride` apart -
/// the input rows' width - and each input row at acts `y_off` is given back its jump, which `mean_flow_boundary` set
/// to 0. Where the goal's gain is a column (`flow_goal_gain`), v^ is also the row's goal velocity at its gain, and its
/// share of the guided target, (1 - 1/w) v^, is added to the row's target at dacts `dx_off` (`goal_gain_free_target`)
/// - but for a row whose goal was dropped (`flowGoalDropped`, the drop share `flow_goal_drop`).
pub fn mean_flow_tangent_rows(id: u32) void {
    const width: u32 = params.in_dim;
    const row_width: u32 = params.stride;
    if (id >= params.flow_mean_jump_rows * row_width) {
        return;
    }
    const row: u32 = id / row_width;
    const column: u32 = id % row_width;
    const mean_row: MeanFlowRow = meanFlowRow(row);
    const direction_at: u32 = params.u_off + row * row_width + column;
    const time_column: u32 = flowTimeColumn(width, 1);
    if (column < width) {
        const spread: f32 = b_acts[params.l_off + column];
        const direction_is_the_target: bool = params.mean_flow_direction_source != 0;
        const start_velocity: f32 = if (direction_is_the_target)
            b_dacts[params.dy_off + row * width + column]
        else
            spread * b_acts[params.z_off + row * width + column];
        const point: f32 = codePathPoint(row, column, mean_row.time);
        const scale: f32 = flowPathScale(mean_row.time);
        const scale_slope: f32 = flowPathScaleSlope(mean_row.time);
        b_acts[direction_at] = scale_slope * point + scale * start_velocity;
        const takes_goal_share: bool = params.flow_goal_gain != 0 and !flowGoalDropped(row);
        if (takes_goal_share) {
            const gain_share: f32 = b_acts[params.y_off + row * row_width + time_column + 2];
            b_dacts[params.dx_off + row * width + column] += gain_share * start_velocity;
        }
        return;
    }
    if (column == time_column) {
        b_acts[direction_at] = 1.0;
        return;
    }
    if (column == time_column + 1) {
        b_acts[direction_at] = -1.0;
        b_acts[params.y_off + row * row_width + column] = mean_row.jump;
        return;
    }
    b_acts[direction_at] = 0.0;
}

/// THE MEAN FLOW's LOSS GRADIENT, ONE THREAD PER ROW ("Improved Mean Flows", Geng, Lu, Wu, Shechtman, Kolter and He,
/// 2025). A mean flow's network says u(z_t, t, h), the AVERAGE velocity over a jump of h from t - a sample's whole way
/// in one jump, z_1 = z_0 + 1 u(z_0, 0, 1). Over the jump to the landing r = t + h, h u = the path's integral of the
/// velocity v from t to r; its derivative in t with r held is -u + h du/dt = -v, so
///
///     v = u - h u'         u' = du/dt along the path, the landing held (`mean_flow_tangent_rows`' direction)
///
/// and the network is taught through that identity: its COMPOUND velocity V = u - h sg[u'] regressed onto the data's
/// straight velocity, code - z~ (`code_flow_rows`' target) - the derivative held as data (sg), so the gradient goes
/// through u alone and the target does not move with the network. A row of flow matching (h = 0) regresses u itself,
/// as the plain flow does. u from acts `x_off` (packed rows, `in_dim`), u' from acts `z_off` (the jump rows' packed:
/// the tangent pass's outputs, read for a row of the batch's first `flow_mean_jump_rows`), h the row's
/// (`meanFlowRow`); in the code's units each number's error e = spread V - target, the spread at acts `l_off`, the
/// target at dacts `dy_off` - written over by the error, for the loss's statistic. THE ROW's WEIGHT, the papers'
/// adaptive weight at power 1: the row's squared error |e|^2 summed over its numbers divided by sg(|e|^2 + c), c the
/// floor (`flow_mean_loss_floor`, the 0.01 of iMF's code - MeanFlow's paper names 10^-3) - every row's loss near 1, so
/// a row far off moves the network as much as one nearly right, and a jump row's error, larger than an instant's,
/// drowns none. The gradient at u, the batch's mean: 2 spread e / (rows (|e|^2 + c)), into dacts `dx_off`. Where the
/// goal's gain is a column (`flow_goal_gain`), a row
/// of flow matching's goal velocity is its own u - its jump none, the batch's pass is its boundary pass - and its share
/// of the guided target, (1 - 1/w) spread u held as data, is added here (`goal_gain_free_target`) - but for a row
/// whose goal was dropped (`flowGoalDropped`): the row's gain share from its input row's column (acts `y_off`,
/// `stride` apart).
pub fn mean_flow_gradient(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const width: u32 = params.in_dim;
    const mean_row: MeanFlowRow = meanFlowRow(id);
    const has_tangent: bool = id < params.flow_mean_jump_rows;
    const takes_goal_share: bool = params.flow_goal_gain != 0 and !has_tangent and !flowGoalDropped(id);
    const gain_column: u32 = flowTimeColumn(width, 1) + 2;
    const gain_share: f32 = if (takes_goal_share) b_acts[params.y_off + id * params.stride + gain_column] else 0.0;
    var squared_error: f32 = 0.0;
    var number: u32 = 0;
    while (number < width) : (number += 1) {
        const at: u32 = id * width + number;
        const spread: f32 = b_acts[params.l_off + number];
        const velocity: f32 = b_acts[params.x_off + at];
        const tangent: f32 = if (has_tangent) b_acts[params.z_off + at] else 0.0;
        const compound_velocity: f32 = velocity - mean_row.jump * tangent;
        const target: f32 = b_dacts[params.dy_off + at] + gain_share * spread * velocity;
        const error_value: f32 = spread * compound_velocity - target;
        b_dacts[params.dy_off + at] = error_value;
        squared_error += error_value * error_value;
    }
    const row_weight: f32 = 1.0 / (squared_error + params.flow_mean_loss_floor);
    const batch_share: f32 = 2.0 / _f32(params.rows);
    number = 0;
    while (number < width) : (number += 1) {
        const at: u32 = id * width + number;
        const spread: f32 = b_acts[params.l_off + number];
        const error_value: f32 = b_dacts[params.dy_off + at];
        b_dacts[params.dx_off + at] = batch_share * row_weight * spread * error_value;
    }
}

/// The line flow's rows are the network's inputs [x_t | t | h]: three numbers a row (`line_flow_rows`).
pub const line_flow_row_width: u32 = 3;

/// THE NOISE's SHARE BELOW x, Phi(x): the standard normal's cumulative, through zimrmath's erfc.
fn normalShare(x: f32) f32 {
    return 0.5 * erfc(-x * sqrt1_2);
}

/// THE LINE FLOW's QUANTILE TABLE READ at `share` (`line_flow_rows`): `count` knots at acts `x_off`, the drawing's x
/// at the shares 0, 1 / (count - 1) .. 1 of its mass, read straight between the two around it - as the page's own
/// table reads it (examples/zimrnum_flow's `QuantileTable.draw`).
fn lineFlowQuantile(share: f32) f32 {
    const last_knot: u32 = params.count - 1;
    const position: f32 = clamp(share, 0.0, 1.0) * _f32(last_knot);
    const knot_at_or_below: u32 = @trunc(position);
    const lower_knot: u32 = @min(knot_at_or_below, last_knot - 1);
    const along: f32 = position - _f32(lower_knot);
    const lower_x: f32 = b_acts[params.x_off + lower_knot];
    const upper_x: f32 = b_acts[params.x_off + lower_knot + 1];
    return lower_x + (upper_x - lower_x) * along;
}

/// THE LINE FLOW's ROW `row`'s TIME AND JUMP (`line_flow_rows`): flow matching's row a time uniform in [0, 1) under the
/// time's sub-seed, 9, and no jump - and, in a mean flow's batch (`flow_mean` 1), each of the first
/// `flow_mean_jump_rows` rows the mean flow's own start and jump (`meanFlowRow`), which its other kernels draw again.
/// So a mean flow's rows of flow matching keep the plain flow's uniform times, and a jump share of 0 lays the plain
/// flow's rows bit for bit (zimrnum_flow's plan, D18).
inline fn lineFlowRow(row: u32) MeanFlowRow {
    const is_a_jump_row: bool = params.flow_mean != 0 and row < params.flow_mean_jump_rows;
    if (is_a_jump_row) {
        return meanFlowRow(row);
    }
    const flow_row: MeanFlowRow = .{ .time = latUniform(latStepSeed(params.lat_seed, 9), row), .jump = 0.0 };
    return flow_row;
}

/// THE LINE FLOW's GROUP SIZE, B (zimrnum_flow's plan, 10.4.5 and 10.7, D37): `line_flow_sorted` read past its first
/// two values - from 2 up, the size of the groups of rows whose noises and draws `line_flow_rows` pairs by rank; 0, a
/// draw of a row's own, and 1, the sorted pairing, are groups of one.
fn lineFlowGroupSize() u32 {
    return @max(params.line_flow_sorted, 1);
}

/// WHERE ROW `row` KEEPS ITS NOISE while its group is paired (`line_flow_rows`): the place of its inputs' h, laid last.
fn lineFlowNoisePlace(row: u32) u32 {
    return params.y_off + row * line_flow_row_width + 2;
}

/// WHERE ROW `row` KEEPS ITS PARTNER x1 once found (`line_flow_rows`): the place of its inputs' x_t, laid last.
fn lineFlowPartnerPlace(row: u32) u32 {
    return params.y_off + row * line_flow_row_width;
}

/// ROW `row` OF THE LINE FLOW LAID from its noise x0 and its partner x1 (`line_flow_rows`): its inputs at acts `y_off`
/// - x_t = (1 - t) x0 + t x1, then t, then h (`lineFlowRow`) - its target at acts `t_off`, and in a mean flow's batch
/// its velocity at dacts `dy_off` and its data at acts `z_off`.
fn layLineFlowRow(row: u32, noise: f32, data: f32) void {
    const line_row: MeanFlowRow = lineFlowRow(row);
    const row_start: u32 = params.y_off + row * line_flow_row_width;
    b_acts[row_start] = (1.0 - line_row.time) * noise + line_row.time * data;
    b_acts[row_start + 1] = line_row.time;
    b_acts[row_start + 2] = line_row.jump;
    const velocity: f32 = data - noise;
    const is_landing_target: bool = params.line_flow_target != 0;
    b_acts[params.t_off + row] = if (is_landing_target) data else velocity;
    const is_a_mean_flow: bool = params.flow_mean != 0;
    if (is_a_mean_flow) {
        b_dacts[params.dy_off + row] = velocity;
        b_acts[params.z_off + row] = data;
    }
}

/// THE LINE FLOW's ROWS (examples/zimrnum_flow, its plan's 4.8, 4.9 and 10.7), ONE THREAD PER GROUP OF ROWS: flow
/// matching's pairs of the noise and a one-dimensional drawing, laid on the device so that a step needs no upload. The
/// noise x0 ~ N(0, 1), a row's own draw; its partner x1 the drawing's quantile table (`lineFlowQuantile`) at a share -
/// where `line_flow_sorted` is 1, Phi(x0), the noise's own landing, a row a thread; otherwise drawn uniformly, one a
/// row, in groups of B rows (`lineFlowGroupSize`), each row taking the group's share of its noise's rank among the
/// group's noises: pairs sorted within the group, minibatch optimal transport - which in one dimension is a sort - and
/// with B = 1, a row's own share, the independent pairing, its numbers the same bit for bit. The time t and the jump h
/// the row's (`lineFlowRow`): uniform and none, or a mean flow's. Laid by `layLineFlowRow`: the row's inputs at acts
/// `y_off`, `line_flow_row_width` a row - x_t = (1 - t) x0 + t x1, on the pair's straight path, then t, then h; its
/// target at acts `t_off` - the pair's velocity x1 - x0, or where `line_flow_target` is 1 its data x1, the landing
/// (x-prediction). In a mean flow's batch (`flow_mean` 1) also each row's velocity x1 - x0 at dacts `dy_off`, where
/// `mean_flow_gradient` reads its target, and its data x1 at acts `z_off`, finite where `mean_flow_tangent_rows` reads
/// a row's code (`codePathPoint`, times the path scale's slope - 0 for these rows, and 0 times a NaN is a NaN). While a
/// group is paired, its draws wait in its own rows' places - each noise at h, each share at the target - which no other
/// thread touches; the shares are put in order there by insertion, as `running_scale_update` sorts, B being at most
/// 64. Each draw has a sub-seed of `lat_seed` of its own, clear of the robot flow's 0 to 6: 7 the noise, 8 the share, 9
/// the time.
pub fn line_flow_rows(id: u32) void {
    const noise_seed: u32 = latStepSeed(params.lat_seed, 7);
    const is_sorted: bool = params.line_flow_sorted == 1;
    if (is_sorted) {
        if (id >= params.rows) {
            return;
        }
        const own_noise: f32 = latGaussian(noise_seed, id, 0);
        layLineFlowRow(id, own_noise, lineFlowQuantile(normalShare(own_noise)));
        return;
    }
    const group_size: u32 = lineFlowGroupSize();
    const first_row: u32 = id * group_size;
    if (first_row >= params.rows) {
        return;
    }
    const end_row: u32 = @min(first_row + group_size, params.rows);
    const share_seed: u32 = latStepSeed(params.lat_seed, 8);
    var row: u32 = first_row;
    while (row < end_row) : (row += 1) {
        b_acts[lineFlowNoisePlace(row)] = latGaussian(noise_seed, row, 0);
        b_acts[params.t_off + row] = latUniform(share_seed, row);
    }
    var sorted_end: u32 = first_row + 1;
    while (sorted_end < end_row) : (sorted_end += 1) {
        const inserted: f32 = b_acts[params.t_off + sorted_end];
        var position: u32 = sorted_end;
        while (position > first_row and b_acts[params.t_off + position - 1] > inserted) : (position -= 1) {
            b_acts[params.t_off + position] = b_acts[params.t_off + position - 1];
        }
        b_acts[params.t_off + position] = inserted;
    }
    // Each row's partner: the drawing at the share of its noise's rank - two equal noises ranked by their rows.
    row = first_row;
    while (row < end_row) : (row += 1) {
        const noise: f32 = b_acts[lineFlowNoisePlace(row)];
        var rank: u32 = 0;
        var other_row: u32 = first_row;
        while (other_row < end_row) : (other_row += 1) {
            const other_noise: f32 = b_acts[lineFlowNoisePlace(other_row)];
            const is_below: bool = other_noise < noise or (other_noise == noise and other_row < row);
            rank += @intFromBool(is_below);
        }
        b_acts[lineFlowPartnerPlace(row)] = lineFlowQuantile(b_acts[params.t_off + first_row + rank]);
    }
    row = first_row;
    while (row < end_row) : (row += 1) {
        layLineFlowRow(row, b_acts[lineFlowNoisePlace(row)], b_acts[lineFlowPartnerPlace(row)]);
    }
}

/// THE ACTIVATION ALONG A DIRECTION, ONE THREAD PER VALUE (`rows` x `out_dim`): a dense layer's move along its input's
/// move is its activation's slope at the forward's sums times its linear part's move, y' = act'(a) a'. The slope is
/// read from the forward's KEPT OUTPUTS y at acts `x_off`, as `act_bwd` reads it (`derivative`: tanh 1 - y^2, relu
/// [y > 0], ELU's, linear 1), the linear part's move at acts `z_off` (`dense_fwd_tiled` with `dense_along_direction`),
/// the layer's move into acts `y_off`. The dense networks' twin of `gelu_tangent` (`kit_mlp.KitNetwork`; zimrnum_flow's
/// plan, 4.9 and U5).
pub fn act_tangent(id: u32) void {
    if (id >= params.rows * params.out_dim) {
        return;
    }
    const kept_output: f32 = b_acts[params.x_off + id];
    const linear_move: f32 = b_acts[params.z_off + id];
    b_acts[params.y_off + id] = linear_move * derivative(kept_output, params.act);
}

/// THE FLOOR UNDER THE TIME LEFT, 1 - s, where a landing is read as a velocity (x-prediction; zimrnum_flow's plan,
/// 1.12): (x_hat - z) / (1 - s) has no limit at the data, s = 1; below 1/64 of time left - the finest step
/// zimrnum_flow's sampler takes - the time left is read as 1/64, alike in training and in use.
pub const landing_time_floor: f32 = 1.0 / 64.0;

/// THE TIME LEFT FOR INPUT ROW `row`, 1 - s - s its time column (`flowTimeColumn`) in the rows at acts `y_off`,
/// `stride` apart - floored (`landing_time_floor`), and whether it lies above the floor.
const TimeLeft = struct {
    value: f32,
    is_above_floor: bool,
};

inline fn rowTimeLeft(row: u32) TimeLeft {
    const time: f32 = b_acts[params.y_off + row * params.stride + flowTimeColumn(params.in_dim, 1)];
    const left: f32 = 1.0 - time;
    const is_above_floor: bool = left > landing_time_floor;
    const time_left: TimeLeft = .{
        .value = if (is_above_floor) left else landing_time_floor,
        .is_above_floor = is_above_floor,
    };
    return time_left;
}

/// A LANDING READ AS A VELOCITY, ONE THREAD PER (row, number): x-prediction - DynaFlow+'s X1-hat, pMF's denoised
/// field - the network's output a point on the data's side, x_hat, and the flow's velocity from it,
/// u = (x_hat - z) / (1 - s), the time left floored (`rowTimeLeft`); in place at acts `x_off` (packed rows, `in_dim`
/// numbers a row), the point z and the time s from the row's inputs at acts `y_off`, `stride` apart - z its first
/// `in_dim` numbers. The point is read as the network reads it, so the path's scaling must be off
/// (`flow_path_scaling` 0). zimrnum_flow's plan, 1.12.
pub fn landing_to_velocity(id: u32) void {
    const width: u32 = params.in_dim;
    if (id >= params.rows * width) {
        return;
    }
    const row: u32 = id / width;
    const number: u32 = id % width;
    const point: f32 = b_acts[params.y_off + row * params.stride + number];
    const landing: f32 = b_acts[params.x_off + id];
    b_acts[params.x_off + id] = (landing - point) / rowTimeLeft(row).value;
}

/// A LANDING's MOVE READ AS THE VELOCITY's, ONE THREAD PER (jump row, number): along a mean flow's direction - the
/// point moving at v^, its time at 1, its landing held (`mean_flow_tangent_rows`) - u = (x_hat - z) / (1 - s) moves by
///
///     u' = (x_hat' - v^ + u) / (1 - s)        above the floor
///     u' = (x_hat' - v^) / floor              below it, where the time left is held at the floor
///
/// x_hat' the network's own move (its tangent pass's outputs) in place at acts `z_off`; u, already read as a velocity
/// (`landing_to_velocity`), at acts `x_off`; v^, the boundary velocities read the same way, at acts `t_off` - each
/// packed, `in_dim` a row, over the batch's first `rows` rows; the time from the inputs at acts `y_off`, `stride`
/// apart. zimrnum_flow's plan, 1.12.
pub fn landing_tangent_to_velocity(id: u32) void {
    const width: u32 = params.in_dim;
    if (id >= params.rows * width) {
        return;
    }
    const row: u32 = id / width;
    const time_left: TimeLeft = rowTimeLeft(row);
    const landing_move: f32 = b_acts[params.z_off + id];
    const point_velocity: f32 = b_acts[params.t_off + id];
    const velocity: f32 = b_acts[params.x_off + id];
    const time_left_moves: f32 = if (time_left.is_above_floor) velocity else 0.0;
    b_acts[params.z_off + id] = (landing_move - point_velocity + time_left_moves) / time_left.value;
}

/// THE VELOCITY's GRADIENT READ AS THE LANDING's, ONE THREAD PER (row, number): u = (x_hat - z) / (1 - s) moves with
/// x_hat at 1 / (1 - s), floored, so dL/dx_hat = dL/du / (1 - s) - in place at dacts `dx_off` (packed rows, `in_dim`),
/// the time from the inputs at acts `y_off`, `stride` apart. A mean flow's tangent is held as data (sg), so nothing
/// more goes back through it. zimrnum_flow's plan, 1.12.
pub fn landing_gradient(id: u32) void {
    const width: u32 = params.in_dim;
    if (id >= params.rows * width) {
        return;
    }
    const row: u32 = id / width;
    b_dacts[params.dx_off + id] = b_dacts[params.dx_off + id] / rowTimeLeft(row).value;
}

/// THE CHUNK DECODER's INPUTS FOR SAMPLED CODES, ONE THREAD PER (row, number of the input): for `rows` rollouts, the
/// decoder's input rows [x_0 | code] at acts `y_off`, packed - x_0 each rollout's frame before (packed rows of
/// `flow_condition_width` at acts `z_off`), the code its point after the last Euler step (acts `u_off`, `in_dim` a
/// row) clipped into the codes' own range (the lowest at acts `l_off` + number, the highest `in_dim` after) and
/// un-normalised, z scale + offset (the scales at acts `x_off`, the offsets at acts `t_off`): the code as the encoder
/// wrote it, which the decoder learned from.
pub fn chunk_decoder_inputs(id: u32) void {
    const width: u32 = params.in_dim;
    const condition_width: u32 = flowConditionWidth(width);
    const row_numbers: u32 = condition_width + width;
    if (id >= params.rows * row_numbers) {
        return;
    }
    const row: u32 = id / row_numbers;
    const number: u32 = id % row_numbers;
    if (number < condition_width) {
        b_acts[params.y_off + id] = b_acts[params.z_off + row * condition_width + number];
        return;
    }
    const column: u32 = number - condition_width;
    const point: f32 = b_acts[params.u_off + row * width + column];
    const lowest: f32 = b_acts[params.l_off + column];
    const highest: f32 = b_acts[params.l_off + width + column];
    const clipped: f32 = clamp(point, lowest, highest);
    b_acts[params.y_off + id] = clipped * b_acts[params.x_off + column] + b_acts[params.t_off + column];
}

/// A DECODED CHUNK's FRAMES INTO THE ROLLOUTS' ROOM, ONE THREAD PER (row, number of the chunk): frame k of each of
/// `rows` rollouts' chunks, x'_k = x_0 + s d_k - the frame before at acts `z_off` (packed rows of `in_dim`), the
/// decoder's outputs at acts `x_off` (C frames a row, `flowChunkFrames`), the spreads at acts `l_off` - clipped into
/// the pose's own range (its lowest at acts `t_off` + number, its highest `in_dim` after), as the frame flow's frames
/// are (`flow_sample_end`), and written into the room at acts `u_off`, a block of `rows` x `in_dim` a frame from the
/// chunk's first ([frame][rollout][number], as the rollouts' room lies). The chunk's last frame is the next chunk's
/// frame before: clipped, the chain never hands its decoder a frame past every one it learned from (robotgpu_plan.md
/// F13, K3).
pub fn chunk_decode_frames(id: u32) void {
    const width: u32 = params.in_dim;
    const chunk_width: u32 = flowChunkFrames() * width;
    if (id >= params.rows * chunk_width) {
        return;
    }
    const row: u32 = id / chunk_width;
    const chunk_number: u32 = id % chunk_width;
    const chunk_frame: u32 = chunk_number / width;
    const column: u32 = chunk_number % width;
    const first_value: f32 = b_acts[params.z_off + row * width + column];
    const change: f32 = b_acts[params.l_off + column] * b_acts[params.x_off + id];
    const lowest: f32 = b_acts[params.t_off + column];
    const highest: f32 = b_acts[params.t_off + width + column];
    const frame_value: f32 = clamp(first_value + change, lowest, highest);
    b_acts[params.u_off + (chunk_frame * params.rows + row) * width + column] = frame_value;
}

/// FLOWDPG'S GRADIENT at the velocity, ONE THREAD PER ROW. The target velocity (`zimrrl.FlowPolicy.flowDpgTargets`)
///
///     u* = t u + (1 - t) v^ - alpha (max(|v^|, floor) / |g|) g          u = a - x_0, the straight path's velocity
///
/// with v^ the velocity itself, held fixed - so the loss mean |v - u*|^2 + lambda mean |v - u|^2 has the gradient
///
///     d L / d v = (2 / n) [ (v - u*) + lambda (v - u) ]       n = rows x the action's width
///
/// The velocity from acts at `x_off`, the path's velocity at `u_off`, the cost's gradient g at `v_off` (all packed
/// [rows, `count`]), the time at `t_off` + row; alpha `flow_step_share`, lambda `flow_anchor`, the floor
/// `flow_step_floor` (`zimrrl.FlowPolicy`'s: a flow at rest has no motion of its own to scale its step by); the
/// gradient written fresh into dacts at `dy_off` (packed). A row whose cost gradient is zero takes no step.
pub fn flow_dpg_bwd(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const action_width: u32 = params.count;
    const row_start: u32 = id * action_width;
    var velocity_square_sum: f32 = 0;
    var gradient_square_sum: f32 = 0;
    var dimension: u32 = 0;
    while (dimension < action_width) : (dimension += 1) {
        const velocity: f32 = b_acts[params.x_off + row_start + dimension];
        const cost_gradient: f32 = b_acts[params.v_off + row_start + dimension];
        velocity_square_sum += velocity * velocity;
        gradient_square_sum += cost_gradient * cost_gradient;
    }
    const gradient_length: f32 = sqrt(gradient_square_sum);
    const velocity_length: f32 = sqrt(velocity_square_sum);
    const has_gradient: bool = gradient_length > 0;
    const step_length: f32 = @max(velocity_length, params.flow_step_floor);
    const step_per_gradient: f32 = if (has_gradient) params.flow_step_share * step_length / gradient_length else 0;
    const row_time: f32 = b_acts[params.t_off + id];
    const value_count: f32 = _f32(params.rows * action_width);
    const gradient_scale: f32 = 2.0 / value_count;
    dimension = 0;
    while (dimension < action_width) : (dimension += 1) {
        const at: u32 = row_start + dimension;
        const velocity: f32 = b_acts[params.x_off + at];
        const path_velocity: f32 = b_acts[params.u_off + at];
        const cost_gradient: f32 = b_acts[params.v_off + at];
        const toward_estimate: f32 = row_time * path_velocity + (1.0 - row_time) * velocity;
        const target_velocity: f32 = toward_estimate - step_per_gradient * cost_gradient;
        const toward_target: f32 = velocity - target_velocity;
        const toward_path: f32 = velocity - path_velocity;
        b_dacts[params.dy_off + at] = gradient_scale * (toward_target + params.flow_anchor * toward_path);
    }
}

/// HOW MANY FLOATS A MODEL PLANNER's STATE INPUTS TAKE (`gather_plan_states`, `plan_gather`): its `features`
/// normalised features, its start row and its clip's last row - and with the root target on, its nine slots.
fn planStateInputFloats(features: u32) u32 {
    const root_slots: u32 = if (params.lat_root_target != 0) pose_seen_numbers else 0;
    return features + 2 + root_slots;
}

/// THE PLANNER's ROOT BLOCKS (`plan_gather`, with the root target on), number `number` of a pose, by one of a goal
/// column's threads. A planner knows its state's root only as the acting row saw it - its root target at the first
/// goal, the reference's root seen from the character's (`gather_plan_states` copies the nine slots) - so it imagines
/// the root in the frame of the character's own root at the state: step 0's root is the identity, and the reference's
/// root at row k - 1's goal is the first goal's, as the slots place it (`zm.poseFromSeen`), moved as the reference
/// moved from the first goal's frame to that one's (both from the table, `latTableRootPose`):
///
///     goal root(k - 1)  =  S o ref(first goal)^-1 o ref(goal k - 1)        S the slots' pose
///
/// Everything the root target and the root's cost read is one pose seen from another, which a placement of both in
/// another frame leaves as it is - and the root's step moves a root in its own frame - so the planner's numbers are the
/// training's, in a frame of their own.
fn planGatherRootPose(
    step: u32,
    row: u32,
    number: u32,
    inputs_at: u32,
    start_row: u32,
    last_row: u32,
) void {
    const f: u32 = params.lat_features;
    const r: u32 = params.lat_references;
    const in_block: u32 = row * lat_root_pose_numbers + number;
    if (step == 0) {
        const character_root: [lat_root_pose_numbers]f32 = Pose.identity.numbers();
        b_acts[params.lat_roots_off + in_block] = character_root[number];
        return;
    }
    var slots_seen: [pose_seen_numbers]f32 = undefined;
    var slot: u32 = 0;
    while (slot < pose_seen_numbers) : (slot += 1) {
        slots_seen[slot] = b_acts[inputs_at + f + 2 + slot];
    }
    const first_goal_relative: Pose = poseFromSeen(slots_seen);
    const table_width: u32 = latTableWidth(f, r);
    const first_goal_row: u32 = @min(start_row + latScheduleOffset(1), last_row);
    const goal_row: u32 = @min(start_row + latScheduleOffset(step), last_row);
    const first_goal_root: Pose = latPoseAt(params.table_off + first_goal_row * table_width + latTableRootPose(f, r));
    const goal_root: Pose = latPoseAt(params.table_off + goal_row * table_width + latTableRootPose(f, r));
    const reference_moved: Pose = first_goal_root.inverse().compose(goal_root);
    const goal_relative: Pose = first_goal_relative.compose(reference_moved);
    const written: [lat_root_pose_numbers]f32 = goal_relative.numbers();
    const block_floats: u32 = params.rows * lat_root_pose_numbers;
    b_acts[params.lat_goal_roots_off + (step - 1) * block_floats + in_block] = written[number];
}

/// THE TRACKING PLANNER'S GATHER, ONE THREAD PER NUMBER WRITTEN over `rows x (lat_steps + 1) x width`: a planner
/// kit's rows - [state][candidate], `plan_candidates` rows per state - filled from each state's start and the
/// reference table, in `lat_gather`'s conventions, so a planned rollout sees what a training window would:
///   * GOAL columns (the first `lat_lead`), step k >= 1: the reference where step k - 1 is going - table row
///     (start + k), normalised - into wide row k - 1's goal columns and goal block G_k: the flow's condition at step
///     k - 1, and the cost's goal for the state that step produces; past the features, the root target's slots:
///     zeros (`latGoalPastFeatures`), or with the root target on (`lat_root_target`) the first row's the state's own
///   * THE ROOT's BLOCKS, with the root target on - the first `lat_root_pose_numbers` goal columns' threads of every
///     step (`planGatherRootPose`): step 0 the character's root, step k >= 1 the reference's root at row k - 1's goal,
///     both in the frame of the character's root
///   * STATE columns, step 0: the state's start, already normalised
///   * REFERENCE columns, step k < `lat_steps`: table row (start + k)'s encoded targets - a table row is [goal |
///     encoded targets] and the world model's slice [state | reference | action], so the reference sits at the same
///     offset in both
///   * ACTION columns: left alone - the search's and the flow's to write
/// The table rows run on from the state's start row and hold at its clip's last row, as the training records do.
/// Each state's inputs at acts `starts_off` + state x `planStateInputFloats`: its normalised start features, then its
/// start row and its clip's last row (floats holding integers, exact below 2^24), then with the root target on its
/// root target's nine numbers. The table at `table_off`, the normaliser
/// at `norm_off` (means, then spreads), the wide rows at `blocks_off`, the goal blocks at `goals_off`.
///
/// ON A SCHEDULE (`lat_schedule_on`, a plan whose last steps are the skip head's): step k starts `off(k)` decisions
/// in - the schedule's table at `lat_schedule_at`, `lat_steps` + 1 offsets (`latScheduleOffset`) - so the goal after
/// step k - 1 is row (start + off(k)), and step k's reference the one the servo aims at during its last decision, row
/// (start + off(k + 1) - 1): the skip head's input, as its training gathers it. Off a schedule off(k) = k, and both
/// are the rows above.
pub fn plan_gather(id: u32) void {
    const f: u32 = params.lat_features;
    const r: u32 = params.lat_references;
    const lead: u32 = params.lat_lead;
    const steps: u32 = params.lat_steps;
    const width: u32 = lead + f + r + params.lat_actions;
    if (id >= params.rows * (steps + 1) * width) {
        return;
    }
    const column: u32 = id % width;
    const step: u32 = (id / width) % (steps + 1);
    const row: u32 = id / (width * (steps + 1));
    const state: u32 = row / params.plan_candidates;
    const inputs_at: u32 = params.starts_off + state * planStateInputFloats(f);
    const start_row: u32 = @trunc(b_acts[inputs_at + f]);
    const last_row: u32 = @trunc(b_acts[inputs_at + f + 1]);
    const table_width: u32 = latTableWidth(f, r);
    if (column < lead) {
        // The root's blocks, with the root target on: a pose's numbers, by the goal's first threads.
        const writes_root: bool = params.lat_root_target != 0 and column < lat_root_pose_numbers;
        if (writes_root) {
            planGatherRootPose(step, row, column, inputs_at, start_row, last_row);
        }
        if (step == 0) {
            return;
        }
        if (column >= f) {
            // The first row's slots hold the state's own root target, with the root target on - as the acting row
            // read it; every other row's are zeros here, the rollout's to fill.
            const goal_at: u32 = params.blocks_off + ((step - 1) * params.rows + row) * width + column;
            const first_row_target: bool = params.lat_root_target != 0 and step == 1;
            if (!first_row_target) {
                latGoalPastFeatures(goal_at);
                return;
            }
            b_acts[goal_at] = b_acts[inputs_at + f + 2 + column - f];
            return;
        }
        const goal_row: u32 = @min(start_row + latScheduleOffset(step), last_row);
        const table_row_at: u32 = params.table_off + goal_row * table_width;
        const raw_goal: f32 = b_acts[table_row_at + column];
        const goal: f32 = normalisedFeature(raw_goal, column, f);
        b_acts[params.blocks_off + ((step - 1) * params.rows + row) * width + column] = goal;
        b_acts[params.goals_off + ((step - 1) * params.rows + row) * f + column] = goal;
        return;
    }
    // The world model's slice: `c` counts from its first column.
    const c: u32 = column - lead;
    const wide_row_at: u32 = params.blocks_off + (step * params.rows + row) * width;
    if (c < f) {
        if (step == 0) {
            b_acts[wide_row_at + column] = b_acts[inputs_at + c];
        }
        return;
    }
    const is_reference: bool = c < f + r;
    if (is_reference and step < steps) {
        const reference_row: u32 = @min(start_row + latScheduleOffset(step + 1) - 1, last_row);
        const table_row_at: u32 = params.table_off + reference_row * table_width;
        b_acts[wide_row_at + column] = b_acts[table_row_at + c];
    }
}

/// EACH EXAMPLE'S FLOW MATCHING LOSS, AVERAGED OVER ITS DRAWS, ONE THREAD PER EXAMPLE - FPO's stand-in for an action's
/// negative log-likelihood (`zimrrl.FlowPolicy.drawLosses`, whose arithmetic this is). A flow trainer's rows hold
/// `count` consecutive draws per example - example b's rows b x count .. b x count + count - 1, each with the example's
/// condition and action and a time and noise of its own - and after the training forward each row's velocity sits
/// beside the path's velocity it should match. Example b's loss is
///
///     L(b) = (1/count) sum over its draws of | v - (a - x_0) |^2          summed over the `out_dim` action numbers
///
///   reads  acts `y_off` the velocities [rows x count][out_dim], acts `t_off` the path's velocities, alike
///   writes acts `x_off` the losses [rows] (`rows` the examples)
pub fn flow_draw_losses(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const draws: u32 = params.count;
    const action_width: u32 = params.out_dim;
    var total: f32 = 0;
    var draw: u32 = 0;
    while (draw < draws) : (draw += 1) {
        const row_start: u32 = (id * draws + draw) * action_width;
        var action: u32 = 0;
        while (action < action_width) : (action += 1) {
            const velocity: f32 = b_acts[params.y_off + row_start + action];
            const path_velocity: f32 = b_acts[params.t_off + row_start + action];
            const difference: f32 = velocity - path_velocity;
            total += difference * difference;
        }
    }
    b_acts[params.x_off + id] = total / _f32(draws);
}

/// TEACHER 3'S ADVANTAGE, ONE THREAD PER EXAMPLE: how a real step turned out against what the critic expected,
///
///     A = -c - gamma C(next) + C(this)          C the mean of the critic's `count` heads
///
/// positive when the step did better than expected - its cost and the cost-to-go it left cheaper than the cost-to-go
/// the critic gave the state it started from - and negative when it did worse (`robot_latent_kit.FlowActor.Fpo`).
///   reads  acts `x_off` the steps' costs [rows]; acts `v_off` the heads' values [head][2 rows]: in each head's block
///          the first `rows` at each step's start (C(this)), the next `rows` where it led (C(next))
///   writes acts `y_off` the advantages [rows]
pub fn fpo_advantages(id: u32) void {
    const rows: u32 = params.rows;
    if (id >= rows) {
        return;
    }
    const heads: u32 = params.count;
    var this_sum: f32 = 0;
    var next_sum: f32 = 0;
    var head: u32 = 0;
    while (head < heads) : (head += 1) {
        const head_block_at: u32 = params.v_off + head * 2 * rows;
        this_sum += b_acts[head_block_at + id];
        next_sum += b_acts[head_block_at + rows + id];
    }
    const head_count: f32 = @floatFromInt(heads);
    const this_value: f32 = this_sum / head_count;
    const next_value: f32 = next_sum / head_count;
    const cost: f32 = b_acts[params.x_off + id];
    b_acts[params.y_off + id] = -cost - params.gamma * next_value + this_value;
}

// -- STATISTICS FOR THE LOG (`robot_latent_kit.DeviceStats`) --
//
// Each writes one to three numbers into the parameter buffer at `stat_off`: the learner's stats block, inside the
// range it reads back every round, so the numbers reach the host with the weights at no transfer of their own.
//
// Most are sums over a whole batch: a loss is the mean of a term over every number of a rollout - 1,024 windows of
// 8 decisions of 387 features make 3.2 million terms. One thread adding them one after another runs at the pace of
// one of the device's threads, among thousands: tens of milliseconds a statistic, several a round. So a statistic
// over many terms is summed in TWO PASSES, as the gradient's global length is (`grad_square_partials`,
// `clip_factor`):
//
//     <name>_partials   one thread per CHUNK of `stat_chunk` terms: the chunk's sums, its terms added in order,
//                       into params `stat_partials_off` + chunk x the statistic's sum count
//     <name>            one thread: the chunks' sums added in the chunks' order, and the statistic from them,
//                       into params `stat_off`
//
//     terms     t0 t1 ... t1023 | t1024 ... t2047 | t2048 ...          the chunks run side by side
//     partials  s0              | s1              | s2 ...
//     total     ((s0 + s1) + s2) + ...                                 one thread, the chunks in order
//
// The same terms in another grouping: the statistic agrees with one running total to rounding. The CPU twin runs
// the same chunks in the same order, so its numbers are the device's arithmetic exactly; and a statistic of no more
// terms than one chunk holds is one running total, as before. `ChunkedStatistic` names the statistics summed so, by
// their second pass's kernel; `kit_mlp.runStatistic` dispatches both passes, and any other statistic - an FPO
// batch's few dozen examples - in one thread.

/// THE KINDS OF FEATURE the world model's loss is logged by (`stat_world_loss_in_units`), each feature's kind a small
/// integer in a table the learner writes once - robot.zig's `LocalFeatureKind` in its order (positions, the rotations'
/// axes, velocities, angular velocities, heights, the up direction), numbered by `robot_latent_kit.worldLossKind`.
pub const world_loss_kinds: u32 = 6;

/// THE STATISTICS SUMMED IN CHUNKS, each by the name of its second pass's kernel; its first pass's is that name with
/// `_partials` after it (`statisticPartials`, `statisticTotal`).
pub const ChunkedStatistic = enum {
    stat_root_mean_square,
    stat_sum,
    stat_no_change_error,
    stat_pair_response,
    stat_mean_square_difference,
    stat_label_loss,
    critic_value_stats,
    stat_barrier,
    stat_world_loss_in_units,

    /// How many sums a chunk of it keeps: one; three - a response's product and its two squared lengths, the critic's
    /// values, spreads and squared errors; or eight - the world model's weighted error over every term, over its last
    /// step's, and over each kind of feature's (`world_loss_kinds`).
    pub fn sumCount(statistic: ChunkedStatistic) u32 {
        return switch (statistic) {
            .stat_pair_response, .critic_value_stats => 3,
            .stat_world_loss_in_units => 2 + world_loss_kinds,
            .stat_root_mean_square,
            .stat_sum,
            .stat_no_change_error,
            .stat_mean_square_difference,
            .stat_label_loss,
            .stat_barrier,
            => 1,
        };
    }
};

/// The most sums a chunk keeps (`ChunkedStatistic.sumCount`): the world model's loss in its own units.
pub const stat_most_sums: u32 = 2 + world_loss_kinds;

/// The fewest terms a chunk holds, as the gradient's chunks hold (`kit_mlp.ClippedAdam`): a thread's share long
/// enough that the chunks' sums stay few, short enough that a thread finishes in microseconds.
pub const stat_least_chunk: u32 = 1024;

/// A chunk's sums, the unused ones 0.
const StatisticSums = [stat_most_sums]f32;

/// HOW MANY TERMS `statistic` SUMS with its params' `rows`, `count` and `lat_steps` (`steps`) - a term each number
/// of a batch, or each row (the critic's, over its heads), or each row of each step (the barrier's, `count` steps).
/// The numbers themselves are its arguments, not the params, so that the host and the kernels share it.
pub fn statisticTerms(
    comptime statistic: ChunkedStatistic,
    rows: u32,
    count: u32,
    steps: u32,
) u32 {
    return switch (statistic) {
        .stat_root_mean_square, .stat_sum, .stat_mean_square_difference, .critic_value_stats => rows,
        .stat_no_change_error => steps * rows * count,
        .stat_pair_response => rows / 2 * count,
        .stat_label_loss => rows * count,
        .stat_barrier => count * rows,
        .stat_world_loss_in_units => steps * rows * count,
    };
}

/// THE CHUNKS' LENGTH for `terms` terms with room for the sums of `most_chunks` chunks: the least chunk
/// (`stat_least_chunk`), or longer, so that the chunks fit.
pub fn statisticChunkLength(terms: u32, most_chunks: u32) u32 {
    const shortest_that_fits: u32 = (terms + most_chunks - 1) / most_chunks;
    return @max(stat_least_chunk, shortest_that_fits);
}

/// How many chunks of `chunk_length` terms hold `terms`, the last one what is left.
pub fn statisticChunks(terms: u32, chunk_length: u32) u32 {
    return (terms + chunk_length - 1) / chunk_length;
}

/// THE WEIGHT a statistic gives feature `number`'s terms: its loss weight at acts `u_off` when the statistic weighs
/// them (`stat_weights_on` - the world model's gate, in the loss's own units), 1 otherwise.
inline fn statisticWeightOf(number: u32) f32 {
    if (params.stat_weights_on == 0) {
        return 1.0;
    }
    return b_acts[params.u_off + number];
}

/// TERM `term` OF `statistic` ADDED INTO `sums`. The terms are numbered in the order one thread over the whole
/// statistic adds them - steps, then rows, then numbers - so that one chunk is that thread's running total.
inline fn addStatisticTerm(
    comptime statistic: ChunkedStatistic,
    sums: *StatisticSums,
    term: u32,
) void {
    switch (statistic) {
        .stat_root_mean_square => {
            const value: f32 = b_dacts[params.x_off + term];
            sums[0] += value * value;
        },
        .stat_sum => {
            sums[0] += b_dacts[params.x_off + term];
        },
        .stat_no_change_error => {
            // [step][row][number] of the targets, against the window's first state, its rows `stride` apart.
            const rows: u32 = params.rows;
            const count: u32 = params.count;
            const number: u32 = term % count;
            const row: u32 = (term / count) % rows;
            const step: u32 = term / (count * rows);
            const target: f32 = b_acts[params.t_off + (step * rows + row) * count + number];
            const first: f32 = b_acts[params.x_off + row * params.stride + number];
            const difference: f32 = target - first;
            sums[0] += statisticWeightOf(number) * difference * difference;
        },
        .stat_pair_response => {
            // Pair p is rows 2p and 2p + 1; the term is its number `number`.
            const count: u32 = params.count;
            const pair: u32 = term / count;
            const number: u32 = term % count;
            const first_at: u32 = 2 * pair * count + number;
            const second_at: u32 = first_at + count;
            const physics_change: f32 = b_acts[params.t_off + first_at] - b_acts[params.t_off + second_at];
            const model_change: f32 = b_acts[params.x_off + first_at] - b_acts[params.x_off + second_at];
            sums[0] += physics_change * model_change;
            sums[1] += physics_change * physics_change;
            sums[2] += model_change * model_change;
        },
        .stat_mean_square_difference => {
            // Weighed, the terms are rows of `count` features; unweighed, `count` is unset and never divided by.
            const difference: f32 = b_acts[params.x_off + term] - b_acts[params.t_off + term];
            const weighs: bool = params.stat_weights_on != 0;
            const weight: f32 = if (weighs) b_acts[params.u_off + term % params.count] else 1.0;
            sums[0] += weight * difference * difference;
        },
        .stat_label_loss => {
            const difference: f32 = latLabelDifference(term / params.count, term % params.count);
            sums[0] += difference * difference;
        },
        .critic_value_stats => {
            // Row `term`: its heads' values, [head][row], their mean, their spread about it, their errors.
            const rows: u32 = params.rows;
            const heads: u32 = params.count;
            const head_count: f32 = _f32(@max(heads, 1));
            var row_sum: f32 = 0;
            var head: u32 = 0;
            while (head < heads) : (head += 1) {
                row_sum += b_acts[params.x_off + head * rows + term];
            }
            const row_mean: f32 = row_sum / head_count;
            const target: f32 = b_acts[params.t_off + term];
            var row_squares: f32 = 0;
            head = 0;
            while (head < heads) : (head += 1) {
                const value: f32 = b_acts[params.x_off + head * rows + term];
                row_squares += (value - row_mean) * (value - row_mean);
                sums[2] += (value - target) * (value - target);
            }
            sums[0] += row_sum;
            sums[1] += @sqrt(row_squares / head_count);
        },
        .stat_barrier => {
            // Row `row` of step `step`: its rolled state and its goal, each step's block `rows` x `out_dim` on.
            const rows: u32 = params.rows;
            const features: u32 = params.out_dim;
            const step: u32 = term / rows;
            const row: u32 = term % rows;
            const block_floats: u32 = rows * features;
            const states_at: u32 = params.y_off + step * block_floats;
            const goals_at: u32 = params.t_off + step * block_floats;
            const means_at: u32 = params.u_off;
            const spreads_at: u32 = params.u_off + features;
            const row_start: u32 = row * features;
            const measures: BarrierMeasures = barrierMeasures(row_start, states_at, goals_at, means_at, spreads_at);
            sums[0] += barrierHinges(
                measures,
                params.barrier_head_margin,
                params.barrier_head_width,
                params.barrier_tilt_margin,
                params.barrier_tilt_width,
            );
        },
        .stat_world_loss_in_units => {
            // [step][row][number] of the predictions and the recorded states, packed alike; the term weighed by its
            // feature's loss weight, into the window's sum, its last step's, and its feature's kind's.
            const rows: u32 = params.rows;
            const count: u32 = params.count;
            const number: u32 = term % count;
            const step: u32 = term / (count * rows);
            const difference: f32 = b_acts[params.x_off + term] - b_acts[params.t_off + term];
            const weighted_square: f32 = b_acts[params.u_off + number] * difference * difference;
            sums[0] += weighted_square;
            const at_last_step: bool = step + 1 == params.lat_steps;
            if (at_last_step) {
                sums[1] += weighted_square;
            }
            const kind: u32 = @trunc(b_acts[params.z_off + number]);
            // Each kind's sum by a comptime index: a sum chosen at run time would index a shader's private array.
            inline for (0..world_loss_kinds) |kind_index| {
                if (kind == kind_index) {
                    sums[2 + kind_index] += weighted_square;
                }
            }
        },
    }
}

/// THE STATISTIC FROM ITS TOTALS - each sum over all `terms` terms - into params `stat_off`, and the slots after it
/// for a statistic of several numbers.
inline fn writeStatistic(
    comptime statistic: ChunkedStatistic,
    totals: StatisticSums,
    terms: u32,
) void {
    const term_count: f32 = _f32(@max(terms, 1));
    switch (statistic) {
        .stat_root_mean_square => {
            b_params[params.stat_off] = @sqrt(totals[0] / term_count);
        },
        .stat_sum => {
            b_params[params.stat_off] = totals[0];
        },
        .stat_no_change_error, .stat_mean_square_difference, .stat_label_loss, .stat_barrier => {
            b_params[params.stat_off] = totals[0] / term_count;
        },
        .stat_world_loss_in_units => {
            // The window's mean step - with steps of equal size, the mean over every term - then the last step's mean,
            // then each kind's mean step over its own numbers (0 for a kind the features do not have). A batch drawn
            // across cuts (`row_mask` `.counting_column`, the counts at acts `mask_off`) has its cut steps at 0
            // (`lat_world_cut`): its means over every step count them so, as XMimic's `wm`; its last step's mean is
            // over the rows whose count reaches it, as XMimic's `wm8`.
            const rows: u32 = params.rows;
            const count: u32 = params.count;
            var last_step_rows: u32 = rows;
            if (params.row_mask == @backingInt(RowMask.counting_column)) {
                last_step_rows = 0;
                var row: u32 = 0;
                while (row < rows) : (row += 1) {
                    if (isCountedStep(params.mask_off, row, params.lat_steps - 1)) {
                        last_step_rows += 1;
                    }
                }
            }
            const step_numbers: f32 = _f32(@max(last_step_rows * count, 1));
            b_params[params.stat_off] = totals[0] / term_count;
            b_params[params.stat_off + 1] = totals[1] / step_numbers;
            inline for (0..world_loss_kinds) |kind_index| {
                var kind_features: u32 = 0;
                var feature: u32 = 0;
                while (feature < count) : (feature += 1) {
                    const kind: u32 = @trunc(b_acts[params.z_off + feature]);
                    if (kind == kind_index) {
                        kind_features += 1;
                    }
                }
                const kind_terms: u32 = params.lat_steps * rows * kind_features;
                const kind_mean: f32 = if (kind_terms > 0) totals[2 + kind_index] / _f32(kind_terms) else 0.0;
                b_params[params.stat_off + 2 + kind_index] = kind_mean;
            }
        },
        .stat_pair_response => {
            const physics_dot_model: f32 = totals[0];
            const physics_squares: f32 = totals[1];
            const model_squares: f32 = totals[2];
            const lengths_product: f32 = @sqrt(physics_squares * model_squares);
            const cosine: f32 = if (lengths_product > 0) physics_dot_model / lengths_product else 0;
            const length_ratio: f32 = if (physics_squares > 0) @sqrt(model_squares / physics_squares) else 0;
            b_params[params.stat_off] = cosine;
            b_params[params.stat_off + 1] = length_ratio;
        },
        .critic_value_stats => {
            // The terms are the rows; the values number rows x heads.
            const value_count: f32 = _f32(@max(terms * params.count, 1));
            b_params[params.stat_off] = totals[0] / value_count;
            b_params[params.stat_off + 1] = totals[1] / term_count;
            b_params[params.stat_off + 2] = @sqrt(totals[2] / value_count);
        },
    }
}

/// A CHUNKED STATISTIC's FIRST PASS, ONE THREAD PER CHUNK: chunk `id`'s sums - its `stat_chunk` terms from
/// id x stat_chunk, the last chunk what is left, added in order - into params `stat_partials_off` + id x the
/// statistic's sum count.
inline fn statisticPartials(comptime statistic: ChunkedStatistic, id: u32) void {
    const terms: u32 = statisticTerms(statistic, params.rows, params.count, params.lat_steps);
    const chunk_length: u32 = params.stat_chunk;
    const chunk_start: u32 = id * chunk_length;
    if (chunk_start >= terms) {
        return;
    }
    const chunk_end: u32 = @min(chunk_start + chunk_length, terms);
    var sums: StatisticSums = @splat(0);
    var term: u32 = chunk_start;
    while (term < chunk_end) : (term += 1) {
        addStatisticTerm(statistic, &sums, term);
    }
    const sum_count: u32 = comptime statistic.sumCount();
    const partials_at: u32 = params.stat_partials_off + id * sum_count;
    inline for (0..sum_count) |sum_index| {
        b_params[partials_at + sum_index] = sums[sum_index];
    }
}

/// A CHUNKED STATISTIC's SECOND PASS, ONE THREAD: every chunk's sums (`statisticPartials`) added in the chunks'
/// order, then the statistic from the totals (`writeStatistic`).
inline fn statisticTotal(comptime statistic: ChunkedStatistic, id: u32) void {
    if (id != 0) {
        return;
    }
    const terms: u32 = statisticTerms(statistic, params.rows, params.count, params.lat_steps);
    const chunk_count: u32 = statisticChunks(terms, params.stat_chunk);
    const sum_count: u32 = comptime statistic.sumCount();
    var totals: StatisticSums = @splat(0);
    var chunk: u32 = 0;
    while (chunk < chunk_count) : (chunk += 1) {
        const partials_at: u32 = params.stat_partials_off + chunk * sum_count;
        inline for (0..sum_count) |sum_index| {
            totals[sum_index] += b_params[partials_at + sum_index];
        }
    }
    writeStatistic(statistic, totals, terms);
}

/// ONE NUMBER COPIED: the activation at acts `x_off` into params `stat_off` - a value another kernel already worked
/// out, such as a clipped optimiser's gradient length, kept for the log.
pub fn stat_copy(id: u32) void {
    if (id != 0) {
        return;
    }
    b_params[params.stat_off] = b_acts[params.x_off];
}

/// The root mean square's first pass (`stat_root_mean_square`): a chunk's squares.
pub fn stat_root_mean_square_partials(id: u32) void {
    statisticPartials(.stat_root_mean_square, id);
}

/// THE ROOT MEAN SQUARE of `rows` gradients at dacts `x_off` - how large a gradient is, whatever its sign - into
/// params `stat_off`, from its chunks' squares.
pub fn stat_root_mean_square(id: u32) void {
    statisticTotal(.stat_root_mean_square, id);
}

/// The sum's first pass (`stat_sum`): a chunk's numbers added in order.
pub fn stat_sum_partials(id: u32) void {
    statisticPartials(.stat_sum, id);
}

/// THE SUM of `rows` numbers at dacts `x_off` into params `stat_off`, from its chunks' sums: a loss whose kernels
/// left each term's share of it there (`autoencoder_reconstruction_gradient`, `autoencoder_latent_gradient`).
pub fn stat_sum(id: u32) void {
    statisticTotal(.stat_sum, id);
}

/// THE NO-CHANGE MODEL's ERROR over gathered windows, per number: the mean squared difference between every target
/// state - `lat_steps` blocks of `rows` packed rows of `count` numbers at acts `t_off`, the states the simulator
/// reached - and its window's FIRST state, read at acts `x_off`, rows `stride` apart (the first wide row's state
/// columns). What a model that predicts no change at all would score on the windows a world model is scored on - the
/// baseline that model's error is set against (`LatentKit.recordWorldModelGate`), into params `stat_off`:
///
///     no-change error = mean over steps k, rows r, numbers c of w_c (target_k[r][c] - first[r][c])^2
///
/// with w_c number c's loss weight at acts `u_off` when the statistic weighs (`stat_weights_on`), 1 otherwise. From
/// its chunks' squares (`stat_no_change_error_partials`).
pub fn stat_no_change_error(id: u32) void {
    statisticTotal(.stat_no_change_error, id);
}

/// The no-change error's first pass (`stat_no_change_error`): a chunk's squares.
pub fn stat_no_change_error_partials(id: u32) void {
    statisticPartials(.stat_no_change_error, id);
}

/// THE WORLD MODEL's LOSS IN ITS OWN UNITS - XMimic's - over `lat_steps` blocks of `rows` packed rows of `count`
/// predictions at acts `x_off` against the recorded states at acts `t_off`, each term weighed by its feature's loss
/// weight at acts `u_off` (`LatentKit.loss_weights_at`: 1 / the change's spread squared, floored), so that a feature's
/// error counts in units of how much it changes in a step:
///
///     term(k, r, c) = w_c (x_k[r][c] - t_k[r][c])^2
///
/// Eight numbers into params `stat_off` on (`DeviceStats.world_loss` and the seven after it): the window's mean step -
/// each step's mean over its rows and features, averaged over the steps; the last step's mean, where an open-loop
/// rollout has drifted furthest; and the mean step over each kind of feature's own numbers, each feature's kind read
/// from the table of `count` small integers at acts `z_off` (`world_loss_kinds`). A model that predicts no change
/// scores about 1 at a window's first step: its error there is the change itself, in the change's own units. From its
/// chunks' sums (`stat_world_loss_in_units_partials`).
pub fn stat_world_loss_in_units(id: u32) void {
    statisticTotal(.stat_world_loss_in_units, id);
}

/// The world model's loss in its own units, first pass (`stat_world_loss_in_units`): a chunk's eight sums.
pub fn stat_world_loss_in_units_partials(id: u32) void {
    statisticPartials(.stat_world_loss_in_units, id);
}

/// THE WORLD MODEL's GRADIENT OVER A ROUND, ONE THREAD, after each of its optimiser's steps (`kit_mlp.ClippedAdam`):
/// the step's gradient length before its clip at acts `x_off`, the clip's factor at acts `x_off + 1` - below 1 when
/// the bound clipped it - folded into four numbers at params `stat_off` on (`DeviceStats.world_updates_in_round` and
/// the three after it): the round's updates so far, the share of them clipped, the length's mean and its most. The
/// share and the mean are kept as running means, so the four are all there is - no hidden sums. `accumulate` 0
/// restarts them, at a round's first update; 1 folds this update into what they hold.
pub fn stat_gradient_tally(id: u32) void {
    if (id != 0) {
        return;
    }
    const gradient_length: f32 = b_acts[params.x_off];
    const clip_factor_of_step: f32 = b_acts[params.x_off + 1];
    const was_clipped: f32 = if (clip_factor_of_step < 1.0) 1.0 else 0.0;
    const restarts: bool = params.accumulate == 0;
    const updates_before: f32 = if (restarts) 0.0 else b_params[params.stat_off];
    const clipped_share_before: f32 = if (restarts) 0.0 else b_params[params.stat_off + 1];
    const length_mean_before: f32 = if (restarts) 0.0 else b_params[params.stat_off + 2];
    const length_most_before: f32 = if (restarts) 0.0 else b_params[params.stat_off + 3];
    const updates: f32 = updates_before + 1.0;
    b_params[params.stat_off] = updates;
    b_params[params.stat_off + 1] = clipped_share_before + (was_clipped - clipped_share_before) / updates;
    b_params[params.stat_off + 2] = length_mean_before + (gradient_length - length_mean_before) / updates;
    b_params[params.stat_off + 3] = @max(length_most_before, gradient_length);
}

/// THE WORLD MODEL's LOSS OVER A ROUND, BY ITS BATCHES' SOURCE, ONE THREAD, after each one-step update's loss is
/// recorded (robot_latent_kit's `LatentKit.recordLossTally`): the update's loss in the clips' units at params `x_off`
/// and in its own at params `y_off` - both already in the log's block - folded into three numbers at params `stat_off`
/// on (`DeviceStats.world_updates_on_characters` and the two after it, or the lookaheads' three): the round's updates
/// of that source so far, and the two losses' running means over them. `accumulate` 0 restarts them, at the source's
/// first update of the round; 1 folds this update into what they hold. A source's batches are of one kind, so its
/// means are its own - the latest update's loss alone is whichever source the round's last update drew.
pub fn stat_loss_tally(id: u32) void {
    if (id != 0) {
        return;
    }
    const clip_units_loss: f32 = b_params[params.x_off];
    const own_units_loss: f32 = b_params[params.y_off];
    const restarts: bool = params.accumulate == 0;
    const updates_before: f32 = if (restarts) 0.0 else b_params[params.stat_off];
    const clip_units_mean_before: f32 = if (restarts) 0.0 else b_params[params.stat_off + 1];
    const own_units_mean_before: f32 = if (restarts) 0.0 else b_params[params.stat_off + 2];
    const updates: f32 = updates_before + 1.0;
    b_params[params.stat_off] = updates;
    b_params[params.stat_off + 1] = clip_units_mean_before + (clip_units_loss - clip_units_mean_before) / updates;
    b_params[params.stat_off + 2] = own_units_mean_before + (own_units_loss - own_units_mean_before) / updates;
}

/// A MODEL's ANSWER TO AN ACTION, AGAINST THE PHYSICS', over pairs of windows that set out from ONE state with
/// different actions - rows 2p and 2p + 1, `rows / 2` pairs (two candidates of one planner's replan). At one step's
/// packed block, `count` numbers a row: the physics' change between the pair's two states - the targets at acts
/// `t_off` - and the model's between its two predictions - at acts `x_off`. Pooled over the pairs, into params
/// `stat_off` and the slot after it:
///
///     cosine         sum_p <physics_p, model_p> / sqrt( sum_p |physics_p|^2  x  sum_p |model_p|^2 )
///     length ratio   sqrt( sum_p |model_p|^2 / sum_p |physics_p|^2 )
///
/// 1 and 1 for a model that answers an action exactly as the physics does: the direction it gives an action's
/// effect, and the size. A gradient through the model rides on this answer, not on its state error. Pooled, a pair
/// whose actions barely differ weighs as little as its difference, rather than adding a cosine of noise. With no
/// difference at all on either side, both are 0. From its chunks' three sums (`stat_pair_response_partials`).
pub fn stat_pair_response(id: u32) void {
    statisticTotal(.stat_pair_response, id);
}

/// The response's first pass (`stat_pair_response`): a chunk's products and squared lengths, pair by pair, number
/// by number.
pub fn stat_pair_response_partials(id: u32) void {
    statisticPartials(.stat_pair_response, id);
}

/// THE MEAN SQUARED DIFFERENCE of `rows` activations at acts `x_off` and at acts `t_off` - a regression's loss per
/// number, as flow matching's is between the velocity given and the path's - into params `stat_off`, from its chunks'
/// squares (`stat_mean_square_difference_partials`). With `stat_weights_on` the activations are rows of `count`
/// features and each square is weighed by its feature's loss weight at acts `u_off` (the world model's gate).
pub fn stat_mean_square_difference(id: u32) void {
    statisticTotal(.stat_mean_square_difference, id);
}

/// The mean squared difference's first pass (`stat_mean_square_difference`): a chunk's squared differences.
pub fn stat_mean_square_difference_partials(id: u32) void {
    statisticPartials(.stat_mean_square_difference, id);
}

/// THE LABELS' LOSS (`lat_label_bwd`), unweighted: the mean, over `rows` x `count` numbers, of the squared distance
/// between the action the policy would give and the label - the gradient's own difference (`latLabelDifference`),
/// read from the same places - into params `stat_off`, from its chunks' squares (`stat_label_loss_partials`).
pub fn stat_label_loss(id: u32) void {
    statisticTotal(.stat_label_loss, id);
}

/// The labels' loss's first pass (`stat_label_loss`): a chunk's squared distances.
pub fn stat_label_loss_partials(id: u32) void {
    statisticPartials(.stat_label_loss, id);
}

/// THE MEAN AND THE SAMPLE DEVIATION of `rows` activations at acts `x_off` - the deviation divided by rows - 1, as
/// `zimrrl.normalizeAdvantages` takes it; 0 for fewer than two - into params `stat_off` and `stat_off + 1`. One
/// thread and one pass: its rows are a batch's examples, a few dozen.
pub fn stat_mean_and_deviation(id: u32) void {
    if (id != 0) {
        return;
    }
    const mean: f32 = meanOf(params.x_off, params.rows);
    b_params[params.stat_off] = mean;
    b_params[params.stat_off + 1] = sampleDeviationOf(params.x_off, params.rows, mean);
}

/// THE MEAN AND SAMPLE DEVIATION OF A BATCH OF WINDOWS' COUNTED NUMBERS, ONE THREAD: a number a step of every window,
/// [step][row] at acts `x_off` - `lat_steps` steps of `rows` rows - over the steps each row's count reaches
/// (`isCountedStep`, the counts at acts `mask_off`) and none after, into params `stat_off` and `stat_off + 1`: the
/// statistic `stat_mean_and_deviation` makes of every number, for a batch drawn across cuts. 0 with nothing counted;
/// the deviation 0 with fewer than two.
pub fn stat_counted_mean_and_deviation(id: u32) void {
    if (id != 0) {
        return;
    }
    const rows: u32 = params.rows;
    const steps: u32 = params.lat_steps;
    var counted: u32 = 0;
    var sum: f32 = 0;
    var step: u32 = 0;
    while (step < steps) : (step += 1) {
        var row: u32 = 0;
        while (row < rows) : (row += 1) {
            if (!isCountedStep(params.mask_off, row, step)) {
                continue;
            }
            sum += b_acts[params.x_off + step * rows + row];
            counted += 1;
        }
    }
    const mean: f32 = if (counted > 0) sum / _f32(counted) else 0;
    var squares: f32 = 0;
    step = 0;
    while (step < steps) : (step += 1) {
        var row: u32 = 0;
        while (row < rows) : (row += 1) {
            if (!isCountedStep(params.mask_off, row, step)) {
                continue;
            }
            const deviation: f32 = b_acts[params.x_off + step * rows + row] - mean;
            squares += deviation * deviation;
        }
    }
    const deviation: f32 = if (counted >= 2) @sqrt(squares / _f32(counted - 1)) else 0;
    b_params[params.stat_off] = mean;
    b_params[params.stat_off + 1] = deviation;
}

/// THE SKIP HEAD'S INPUTS (`SkipModel`), ONE THREAD PER VALUE: for each of `count` jumps of `col` steps through a
/// window of the latent kit's rollout, and each of its `rows` rows, the row the head reads -
///
///     [ the world model's second hidden layer at the jump's first step | the next col - 1 steps' references and
///       actions ]                                                                                   `out_dim` wide
///
/// The hidden layer (`in_dim` wide) is the world model's own encoding of the jump's start state, its reference and its
/// first action, from acts `t_off`, [step][row][hidden] - the start state block 0's recorded one for the first jump,
/// the rollout's own prediction for a later jump. Each further step's reference and action are its block's, read from
/// acts `x_off`: block 0's reference columns (each block's action after its reference), `rows` rows `stride` apart, a
/// block `rows` x `stride` after the one before. Into acts `y_off`, [jump][row][column].
pub fn lat_skip_gather(id: u32) void {
    const input_width: u32 = params.out_dim;
    const value_count: u32 = params.count * params.rows * input_width;
    if (id >= value_count) {
        return;
    }
    const hidden: u32 = params.in_dim;
    const span: u32 = params.col;
    const column: u32 = id % input_width;
    const row: u32 = (id / input_width) % params.rows;
    const jump: u32 = id / (input_width * params.rows);
    const start_step: u32 = jump * span;
    var value: f32 = 0;
    if (column < hidden) {
        // The world model's encoding of the jump's first step.
        value = b_acts[params.t_off + (start_step * params.rows + row) * hidden + column];
    } else {
        // Step `start_step + 1 + step_after_first`'s reference and action, from its block.
        const step_columns: u32 = (input_width - hidden) / (span - 1);
        const step_column: u32 = column - hidden;
        const step_after_first: u32 = step_column / step_columns;
        const within_step: u32 = step_column % step_columns;
        const block: u32 = start_step + 1 + step_after_first;
        const block_floats: u32 = params.rows * params.stride;
        value = b_acts[params.x_off + block * block_floats + row * params.stride + within_step];
    }
    b_acts[params.y_off + id] = value;
}

/// THE SKIP HEAD'S TARGETS (`SkipModel`), ONE THREAD PER VALUE: each jump's change over its `col` steps, from the state
/// it starts at to the RECORDED state after its last step - for `count` jumps of `rows` rows of `in_dim` features. The
/// start state is its block's state columns (acts `x_off`, block 0's, rows `stride` apart, a block `rows` x `stride`
/// after the one before): the recorded state for the first jump, the rollout's own prediction for a later one - so a
/// later jump learns to land on what was recorded from where the world model had drifted to. The recorded states after
/// steps 1 .. window at acts `t_off`, [step][row][feature]. Into acts `y_off`, [jump][row][feature].
pub fn lat_skip_targets(id: u32) void {
    const features: u32 = params.in_dim;
    const value_count: u32 = params.count * params.rows * features;
    if (id >= value_count) {
        return;
    }
    const span: u32 = params.col;
    const feature: u32 = id % features;
    const row: u32 = (id / features) % params.rows;
    const jump: u32 = id / (features * params.rows);
    const start_step: u32 = jump * span;
    const end_step: u32 = start_step + span;
    const end_index: u32 = ((end_step - 1) * params.rows + row) * features + feature;
    const end_state: f32 = b_acts[params.t_off + end_index];
    const block_floats: u32 = params.rows * params.stride;
    const start_state: f32 = b_acts[params.x_off + start_step * block_floats + row * params.stride + feature];
    b_acts[params.y_off + id] = end_state - start_state;
}

/// THE PLANNER'S GAIN over its proposals, ONE THREAD: for `rows` states of `plan_candidates` candidates, the first
/// `plan_policy_plans` of each the actor's own proposals (the flow's plans) and the rest drawn by the search - the
/// scores at acts `x_off` [states x candidates], each state's chosen candidate at acts `e_off` + state (a number held
/// in a float) - into params `stat_off` the chosen plan's score less the best proposal's, averaged over the states,
/// and into `stat_off + 1` the share of states whose chosen plan is one the search drew. With no proposals the gain is
/// 0 and every choice the search's. Near zero gain and share: the search finds nothing the actor does not already
/// propose.
pub fn plan_gain_stats(id: u32) void {
    if (id != 0) {
        return;
    }
    const states: u32 = params.rows;
    const candidates: u32 = params.plan_candidates;
    const proposals: u32 = params.plan_policy_plans;
    var gain_sum: f32 = 0;
    var searched_choices: f32 = 0;
    var state: u32 = 0;
    while (state < states) : (state += 1) {
        const scores_at: u32 = params.x_off + state * candidates;
        const chosen: u32 = @trunc(b_acts[params.e_off + state]);
        if (chosen >= proposals) {
            searched_choices += 1;
        }
        if (proposals == 0) {
            continue;
        }
        var best_proposal: f32 = b_acts[scores_at];
        var candidate: u32 = 1;
        while (candidate < proposals) : (candidate += 1) {
            best_proposal = @max(best_proposal, b_acts[scores_at + candidate]);
        }
        gain_sum += b_acts[scores_at + chosen] - best_proposal;
    }
    const state_count: f32 = _f32(@max(states, 1));
    b_params[params.stat_off] = gain_sum / state_count;
    b_params[params.stat_off + 1] = searched_choices / state_count;
}

/// THE CRITIC'S HEADS on a batch: `count` heads' decoded values at acts `x_off`, [head][row] for `rows` rows, and the
/// rows' targets at acts `t_off` - into params `stat_off` the heads' mean value, `stat_off + 1` their mean SPREAD (each
/// row's standard deviation across the heads, averaged over the rows: the disagreement a pessimistic critic adds to its
/// value), and `stat_off + 2` the heads' error against the targets as a root mean square, in the cost's own units.
/// From its chunks' three sums over rows (`critic_value_stats_partials`).
pub fn critic_value_stats(id: u32) void {
    statisticTotal(.critic_value_stats, id);
}

/// The critic's statistics' first pass (`critic_value_stats`): a chunk of rows' values, spreads and squared errors.
pub fn critic_value_stats_partials(id: u32) void {
    statisticPartials(.critic_value_stats, id);
}

/// THE FAILURE BARRIER'S HINGES over a rollout: `count` steps of `rows` rows, each step's rolled states at acts `y_off`
/// and goals at `t_off` advancing one block (`rows` x `out_dim`) a step, the normaliser at `u_off` - each row's head
/// and tilt hinges as the tracking cost charges them (`barrierMeasures`, `barrierHinges`, the `barrier_` fields), their
/// mean into params `stat_off`, unweighted: 0 while every imagined state keeps well inside the failure rule, larger the
/// more and the deeper the rollouts press against it. From its chunks' hinges (`stat_barrier_partials`).
pub fn stat_barrier(id: u32) void {
    statisticTotal(.stat_barrier, id);
}

/// The barrier's first pass (`stat_barrier`): a chunk of rolled rows' hinges, step by step, row by row.
pub fn stat_barrier_partials(id: u32) void {
    statisticPartials(.stat_barrier, id);
}

/// FPO'S RATIOS over `rows` examples - each exp(L_old - L_new), from the old losses at acts `x_off` and the new at
/// `u_off` - their mean into params `stat_off`, and into `stat_off + 1` the share of examples the clip holds: those
/// whose clipped term is the smaller, decided with the advantages at `v_off` and the `clip` exactly as
/// `fpo_velocity_gradient` decides it. A mean far from 1, or a large share held, says the round's updates have moved
/// the flow far from where its examples were taken.
pub fn fpo_ratio_stats(id: u32) void {
    if (id != 0) {
        return;
    }
    const rows: u32 = params.rows;
    var ratio_sum: f32 = 0;
    var held: f32 = 0;
    var example: u32 = 0;
    while (example < rows) : (example += 1) {
        const advantage: f32 = b_acts[params.v_off + example];
        const ratio: f32 = @exp(b_acts[params.x_off + example] - b_acts[params.u_off + example]);
        ratio_sum += ratio;
        held += if (isClipHolding(ratio, advantage, params.clip)) 1 else 0;
    }
    const count: f32 = _f32(@max(rows, 1));
    b_params[params.stat_off] = ratio_sum / count;
    b_params[params.stat_off + 1] = held / count;
}

/// A BATCH'S ADVANTAGES NORMALISED, ONE THREAD FOR THE WHOLE BATCH - zero mean, unit deviation, in
/// `zimrrl.normalizeAdvantages`' arithmetic and order: the mean, the SAMPLE deviation (divided by rows - 1), and each
/// advantage minus the mean over the deviation plus `advantage_epsilon` - so a batch of equal advantages, legitimate if
/// uninformative, gives zeros rather than a division by zero. A batch is tens of numbers: one thread keeps the sums in
/// zimrrl's order.
///   reads  acts `x_off` the advantages [rows], `rows` at least 2
///   writes acts `y_off` the normalised advantages [rows]
pub fn fpo_normalize_advantages(id: u32) void {
    if (id != 0) {
        return;
    }
    const rows: u32 = params.rows;
    const mean: f32 = meanOf(params.x_off, rows);
    const divisor: f32 = sampleDeviationOf(params.x_off, rows, mean) + params.advantage_epsilon;
    var row: u32 = 0;
    while (row < rows) : (row += 1) {
        b_acts[params.y_off + row] = (b_acts[params.x_off + row] - mean) / divisor;
    }
}

/// FPO'S GRADIENT ON EACH DRAW'S VELOCITY, ONE THREAD PER (row, action number). FPO's loss over a batch of `rows`
/// examples, each with `count` draws (`zimrrl.fpoLoss`, which this differentiates):
///
///     loss = -(1/B) sum over examples of min(r A, clamp(r, 1 - clip, 1 + clip) A)      r = exp(L_old - L_new)
///     L_new(b) = (1/N) sum over its draws of | v - u |^2        (`flow_draw_losses`)
///
/// so, by the chain rule through r and L_new, on draw row i of example b:
///
///     d loss / d v = weight x A x r x 2 / (B N) x (v - u)       where the unclipped term is the smaller
///                  = 0                                          where the clipped one is
///
/// The term the minimum picks is decided exactly as `zimrrl.ppoClipSample` decides it - the unclipped term, ratio x A,
/// against the clipped one - so an update that would move the ratio past the clip in the improving direction earns
/// nothing more, while one moving the wrong way still pays in full. A positive advantage pulls v toward u: the new
/// loss falls, and the flow makes that correction more likely.
///   reads  acts `y_off` the velocities and acts `t_off` the path's velocities, [rows x count][`out_dim`]; acts
///          `x_off` the old losses, `u_off` the new losses, `v_off` the advantages, [rows] each
///   writes dacts `dy_off` the velocities' gradient, [rows x count][`out_dim`] (`loss_weight` the teacher's weight,
///          `clip` PPO's clip range, as for PPO's own heads)
pub fn fpo_velocity_gradient(id: u32) void {
    const examples: u32 = params.rows;
    const draws: u32 = params.count;
    const action_width: u32 = params.out_dim;
    if (id >= examples * draws * action_width) {
        return;
    }
    const draw_row: u32 = id / action_width;
    const example: u32 = draw_row / draws;
    const advantage: f32 = b_acts[params.v_off + example];
    const ratio: f32 = @exp(b_acts[params.x_off + example] - b_acts[params.u_off + example]);
    if (isClipHolding(ratio, advantage, params.clip)) {
        b_dacts[params.dy_off + id] = 0;
        return;
    }
    const scale_rows: f32 = @floatFromInt(examples * draws);
    const coefficient: f32 = params.loss_weight * advantage * ratio * 2 / scale_rows;
    const difference: f32 = b_acts[params.y_off + id] - b_acts[params.t_off + id];
    b_dacts[params.dy_off + id] = coefficient * difference;
}

// -- A FLOW'S CORRECTION IN SYNERGIES (`robot_latent_kit.FlowActor`) --
//
// The flow does not replace the policy; it corrects it, in a few synergies (`zimrrl.ActionSynergies`): the policy's
// raw action plus B^T c, with c the flow's k coefficients and B the synergies, [synergy][action], in the parameter
// buffer. Forward, the correction is decoded and added; backward, the raw action's gradient is projected onto the
// synergies - the chain rule through raw + B^T c, which gives d/dc = B d/draw.

/// One number of a row's correction, sum over j of c[row][j] B[j][action]: the coefficients at acts `x_off`
/// [rows][`count`], the synergies at params `w_off` [`count`][`out_dim`].
fn synergyCorrection(row: u32, action: u32) f32 {
    const action_width: u32 = params.out_dim;
    const synergy_count: u32 = params.count;
    var correction: f32 = 0;
    var synergy: u32 = 0;
    while (synergy < synergy_count) : (synergy += 1) {
        const coefficient: f32 = b_acts[params.x_off + row * synergy_count + synergy];
        correction += coefficient * b_params[params.w_off + synergy * action_width + action];
    }
    return correction;
}

/// A flow's correction DECODED AND ADDED, ONE THREAD PER (row, action): raw[row][a] += sum over j of c[row][j] B[j][a].
///   reads  acts `x_off` the coefficients [rows][`count`], params `w_off` the synergies [`count`][`out_dim`]
///   adds into acts `y_off` the raw actions [rows][`out_dim`]
pub fn synergy_decode_add(id: u32) void {
    const action_width: u32 = params.out_dim;
    if (id >= params.rows * action_width) {
        return;
    }
    const row: u32 = id / action_width;
    const action: u32 = id % action_width;
    b_acts[params.y_off + id] += synergyCorrection(row, action);
}

/// A flow's correction DECODED INTO STRIDED ROWS, ONE THREAD PER (row, action): y[row][a] = sum over j of c[row][j]
/// B[j][a], written at acts `y_off` + row x `stride` + a - the first `out_dim` numbers of each row; what follows them
/// in a row is not written. (A simulator's rows of corrections, as wide as its actions: `LatentKit.correctOnRows`.)
///   reads  acts `x_off` the coefficients [rows][`count`], params `w_off` the synergies [`count`][`out_dim`]
pub fn synergy_decode_strided(id: u32) void {
    const action_width: u32 = params.out_dim;
    if (id >= params.rows * action_width) {
        return;
    }
    const row: u32 = id / action_width;
    const action: u32 = id % action_width;
    b_acts[params.y_off + row * params.stride + action] = synergyCorrection(row, action);
}

/// THE STUDENT's WHOLE ACTION AS A CORRECTION (`robot_latent_kit.LatentKit.studentLaneOnRows`), ONE THREAD PER
/// (lane row, action): the student's action at acts `x_off` [rows][`count`] - its coefficients, which are the actions
/// themselves (a student's synergies are the identity) - less the policy's raw action at acts `z_off` + row x
/// `stride`, written at acts `y_off` + row x `stride`. What the giving adds to the policy's choice
/// (`robotgpu.add_flow_corrections`), so that a lane's character is given the student's action in the policy's place.
pub fn lat_student_lane_correction(id: u32) void {
    const action_width: u32 = params.count;
    if (id >= params.rows * action_width) {
        return;
    }
    const row: u32 = id / action_width;
    const action: u32 = id % action_width;
    const student_action: f32 = b_acts[params.x_off + row * action_width + action];
    const policy_action: f32 = b_acts[params.z_off + row * params.stride + action];
    b_acts[params.y_off + row * params.stride + action] = student_action - policy_action;
}

/// A MODEL PLANNER's STATES FROM ACTING ROWS, ONE THREAD PER (state, column): each of `rows` states named by the
/// table at acts `t_off` - [state][3], an acting row, the reference table's start row and its clip's last row, as
/// floats - its inputs at acts `y_off` + state x `planStateInputFloats` (`TrackingPlanner.stateInputsAt`): the
/// `count` normalised state features from the acting row, at acts `x_off` + row x `stride` + `col` (the row's state,
/// after its goal), then the two rows of the table - and with the root target on (`lat_root_target`), the row's root
/// target, the slots just before its state: where the reference's root at the first goal is, seen from the
/// character's. The planner's gather reads them (`plan_gather`).
pub fn gather_plan_states(id: u32) void {
    const feature_count: u32 = params.count;
    const input_width: u32 = planStateInputFloats(feature_count);
    if (id >= params.rows * input_width) {
        return;
    }
    const state: u32 = id / input_width;
    const column: u32 = id % input_width;
    const table_row_at: u32 = params.t_off + 3 * state;
    const destination: u32 = params.y_off + state * input_width + column;
    if (column < feature_count) {
        const row: u32 = @trunc(b_acts[table_row_at]);
        b_acts[destination] = b_acts[params.x_off + row * params.stride + params.col + column];
        return;
    }
    const is_table_row: bool = column < feature_count + 2;
    if (is_table_row) {
        const table_column: u32 = 1 + column - feature_count;
        b_acts[destination] = b_acts[table_row_at + table_column];
        return;
    }
    const row: u32 = @trunc(b_acts[table_row_at]);
    const slot: u32 = column - feature_count - 2;
    const slot_count: u32 = pose_seen_numbers;
    const slots_at: u32 = params.x_off + row * params.stride + params.col - slot_count;
    b_acts[destination] = b_acts[slots_at + slot];
}

/// A MODEL PLANNER's FIRST CORRECTIONS SCATTERED TO THEIR ROWS, ONE THREAD PER (state, action): each state's chosen
/// first coefficients, [rows][`count`] at acts `x_off`, decoded through the synergies at params `w_off`
/// [`count`][`out_dim`] into the row the table at acts `t_off` names ([state][3], its first number) - acts `y_off` +
/// row x `stride` + action: the acting rows' corrections, the planned characters' replaced by their plans'.
pub fn scatter_plan_corrections(id: u32) void {
    const action_width: u32 = params.out_dim;
    if (id >= params.rows * action_width) {
        return;
    }
    const state: u32 = id / action_width;
    const action: u32 = id % action_width;
    const row: u32 = @trunc(b_acts[params.t_off + 3 * state]);
    b_acts[params.y_off + row * params.stride + action] = synergyCorrection(state, action);
}

/// An example's choice, action number `action` of the acting row whose actions start `action_row_at` into each
/// block: around the policy its raw action plus the plan's offset; for a whole action, the filter undone.
fn flowExampleChoice(action_row_at: u32, action: u32, plan_numbers_are_given: bool) f32 {
    const plan_number: f32 = b_acts[params.z_off + action_row_at + action];
    if (!plan_numbers_are_given) {
        const policy_action: f32 = b_acts[params.u_off + action_row_at + action];
        return policy_action + plan_number;
    }
    const applied: f32 = b_acts[params.v_off + action_row_at + action];
    const share: f32 = latFilterShare(action);
    const kept_of_applied: f32 = (1.0 - share) * applied;
    return (plan_number - kept_of_applied) / (share * params.lat_scale);
}

/// One (example, column) of `gather_flow_examples` and its whole-action form.
fn gatherFlowExample(id: u32, plan_numbers_are_given: bool) void {
    const condition_width: u32 = params.in_dim;
    const action_width: u32 = params.count;
    const example_width: u32 = condition_width + 2 * action_width;
    if (id >= params.rows * example_width) {
        return;
    }
    const example: u32 = id / example_width;
    const column: u32 = id % example_width;
    const row: u32 = @trunc(b_acts[params.t_off + 2 * example]);
    const slot: u32 = @trunc(b_acts[params.t_off + 2 * example + 1]);
    const destination: u32 = params.y_off + slot * example_width + column;
    if (column < condition_width) {
        b_acts[destination] = b_acts[params.x_off + row * params.stride + column];
        return;
    }
    const action_row_at: u32 = row * params.destination_stride;
    const is_applied: bool = column < condition_width + action_width;
    if (is_applied) {
        const action: u32 = column - condition_width;
        b_acts[destination] = b_acts[params.v_off + action_row_at + action];
        return;
    }
    const action: u32 = column - condition_width - action_width;
    b_acts[destination] = flowExampleChoice(action_row_at, action, plan_numbers_are_given);
}

/// A FLOW's EXAMPLES KEPT FROM PLANS, ONE THREAD PER (example, column): each of `rows` examples named by the table at
/// acts `t_off` - [example][2], an acting row and a slot of the ring, as floats - written into the ring at acts
/// `y_off`, a slot `in_dim` + 2 `count` numbers, all read from the acting row:
///
///     condition   `in_dim`   the [goal | state] the policy acted from, at acts `x_off` + row x `stride`
///     applied     `count`    the action applied before the decision, which the policy also read, at acts `v_off`
///     choice      `count`    the planner's choice as a raw action - what the policy would have had to answer -
///                            from the plan's numbers at acts `z_off` (`flowExampleChoice`)
///
/// the last two's rows `destination_stride` apart. The choice is kept whole, not as an offset: the offset it means is
/// taken against the policy as it is when the example is learned (`synergy_project_difference`), so an offset the
/// policy has since learned is not counted twice. Teacher 2's ring on the device (`robot_track_resident.FlowExamples`).
/// Around the policy: the plan's numbers are its offset, the choice the policy's raw action at acts `u_off` plus it.
pub fn gather_flow_examples(id: u32) void {
    const plan_numbers_are_given: bool = false;
    gatherFlowExample(id, plan_numbers_are_given);
}

/// `gather_flow_examples` for plans of whole actions: the plan's numbers are the action GIVEN - written over the
/// filtered one - and the choice is the raw action whose filtered value it is, the action filter undone with the
/// filter's shares (`latFilterShare`) and the scale `lat_scale`,
///
///     given = share x scale x raw + (1 - share) x applied
///     raw   = (given - (1 - share) x applied) / (share x scale)
///
/// - the raw answer that, given by the policy, the filter would have made the plan's action.
pub fn gather_flow_examples_given(id: u32) void {
    const plan_numbers_are_given: bool = true;
    gatherFlowExample(id, plan_numbers_are_given);
}

/// A BATCH FROM A FLOW's EXAMPLES, ONE THREAD PER (batch row, column): each of `rows` batch rows takes the ring's slot
/// the table at acts `t_off` names (one float a row) - its condition, `in_dim` numbers, to acts `y_off` + row x
/// `stride` (packed rows at a stride of 0; a kit's wide rows otherwise); its applied action, `out_dim` numbers, to acts
/// `v_off` [rows][`out_dim`]; its choice, `out_dim` numbers, to acts `z_off` [rows][`out_dim`]. The ring at acts
/// `x_off`, a slot `in_dim` + 2 `out_dim` numbers (`gather_flow_examples`). Teacher 2's batch on the device: the
/// policy reads the first two again before every update, and the flow learns what separates its answer from the
/// third; or the rows a policy learns the flow's main mode on, its conditions in the kit's first wide rows.
pub fn gather_flow_batch(id: u32) void {
    const condition_width: u32 = params.in_dim;
    const action_width: u32 = params.out_dim;
    const example_width: u32 = condition_width + 2 * action_width;
    if (id >= params.rows * example_width) {
        return;
    }
    const row: u32 = id / example_width;
    const column: u32 = id % example_width;
    const slot: u32 = @trunc(b_acts[params.t_off + row]);
    const value: f32 = b_acts[params.x_off + slot * example_width + column];
    if (column < condition_width) {
        const condition_stride: u32 = if (params.stride == 0) condition_width else params.stride;
        b_acts[params.y_off + row * condition_stride + column] = value;
        return;
    }
    const is_applied: bool = column < condition_width + action_width;
    if (is_applied) {
        b_acts[params.v_off + row * action_width + column - condition_width] = value;
        return;
    }
    b_acts[params.z_off + row * action_width + column - condition_width - action_width] = value;
}

/// THE DIFFERENCE OF TWO ACTIONS IN THE FLOW's COEFFICIENTS, ONE THREAD PER (row, synergy): for each of `rows` rows,
///
///     c[j] = sum over a of B[j][a] (x[a] - z[a])
///
/// x at acts `x_off`, z at acts `z_off`, both [rows][`out_dim`]; the synergies at params `w_off`, [`count`][`out_dim`]
/// with orthonormal rows, so c decodes to the difference's closest correction; c to acts `y_off` [rows][`count`].
/// Teacher 2's targets, taken just before an update: a planner's whole choice x less what the policy would answer
/// now, z - the offset still to learn.
pub fn synergy_project_difference(id: u32) void {
    const synergy_count: u32 = params.count;
    if (id >= params.rows * synergy_count) {
        return;
    }
    const row: u32 = id / synergy_count;
    const synergy: u32 = id % synergy_count;
    const action_width: u32 = params.out_dim;
    var coefficient: f32 = 0;
    var action: u32 = 0;
    while (action < action_width) : (action += 1) {
        const target: f32 = b_acts[params.x_off + row * action_width + action];
        const answer: f32 = b_acts[params.z_off + row * action_width + action];
        coefficient += b_params[params.w_off + synergy * action_width + action] * (target - answer);
    }
    b_acts[params.y_off + row * synergy_count + synergy] = coefficient;
}

/// A FLOW's DRIFTING NOISE ONE DECISION ON (Ornstein-Uhlenbeck, as `zimrrl.ouStep`), ONE THREAD PER (row, synergy):
/// each row's noise kept at acts `x_off` [rows][`count`] moves to
///
///     noise <- rho noise + sqrt(1 - rho^2) fresh            rho = `flow_noise_correlation`
///
/// from the fresh standard normal already at acts `y_off` + row x `stride` + `col` + synergy - a sampler's first
/// block's point columns, where `hashed_noise` drew it - and the kept noise times `flow_noise_scale` then replaces the
/// fresh there: the flow's starting point. The noise keeps its spread (1) whatever rho, and drifts with a memory of
/// about 1 / (1 - rho) decisions, so a character's correction wanders smoothly rather than jumping each decision.
pub fn ou_noise_step(id: u32) void {
    const synergy_count: u32 = params.count;
    if (id >= params.rows * synergy_count) {
        return;
    }
    const row: u32 = id / synergy_count;
    const synergy: u32 = id % synergy_count;
    const fresh_at: u32 = params.y_off + row * params.stride + params.col + synergy;
    const kept_at: u32 = params.x_off + row * synergy_count + synergy;
    const correlation: f32 = params.flow_noise_correlation;
    const fresh_share: f32 = @sqrt(1.0 - correlation * correlation);
    const kept: f32 = correlation * b_acts[kept_at] + fresh_share * b_acts[fresh_at];
    b_acts[kept_at] = kept;
    b_acts[fresh_at] = params.flow_noise_scale * kept;
}

/// A raw action's gradient PROJECTED ONTO THE SYNERGIES, ONE THREAD PER (row, synergy):
/// g_c[row][j] = sum over a of B[j][a] g[row][a] - the gradient with respect to the flow's coefficients.
///   reads  dacts `x_off` the raw actions' gradient [rows][`out_dim`];
///          params `w_off` the synergies [`count`][`out_dim`]
///   writes acts `y_off` [rows][`count`] - in acts, where the flow's training reads its cost gradients
pub fn synergy_project_gradient(id: u32) void {
    const synergy_count: u32 = params.count;
    if (id >= params.rows * synergy_count) {
        return;
    }
    const row: u32 = id / synergy_count;
    const synergy: u32 = id % synergy_count;
    const action_width: u32 = params.out_dim;
    var projected: f32 = 0;
    var action: u32 = 0;
    while (action < action_width) : (action += 1) {
        const action_gradient: f32 = b_dacts[params.x_off + row * action_width + action];
        projected += b_params[params.w_off + synergy * action_width + action] * action_gradient;
    }
    b_acts[params.y_off + id] = projected;
}

/// THE TRACKING PLANNER'S MAILBOX, ONE THREAD PER (state, step, action dimension): each state's chosen plan - the
/// whole plan of the candidate its decision chose (`mppi_choose`'s choice at acts `e_off`), not the search's mean,
/// which averages elites and so, between two ways back, would take neither - copied out of the candidates' actions
/// (acts `x_off`, [step][states x `plan_candidates`][action]) into the PARAMETER buffer at `y_off` + 1, [state][step]
/// [action]. The parameter buffer is the one the host reads back every frame, so a plan reaches the acting loop with
/// it, a few frames late on a GPU. The first float at `y_off` holds the decision's step, `plan_decision_step`, as its
/// exact bits - so the host knows which decision a readback holds, and from which of its steps to act.
pub fn plan_mailbox(id: u32) void {
    const action_width: u32 = params.out_dim;
    const horizon: u32 = params.plan_horizon;
    if (id >= params.rows * horizon * action_width) {
        return;
    }
    const state: u32 = id / (horizon * action_width);
    const step: u32 = (id / action_width) % horizon;
    const dimension: u32 = id % action_width;
    const candidate_rows: u32 = params.rows * params.plan_candidates;
    const chosen_candidate: u32 = @trunc(b_acts[params.e_off + state]);
    const chosen_row: u32 = state * params.plan_candidates + chosen_candidate;
    const action_at: u32 = params.x_off + (step * candidate_rows + chosen_row) * action_width + dimension;
    b_params[params.y_off + 1 + id] = b_acts[action_at];
    if (id == 0) {
        b_params[params.y_off] = @bitCast(params.plan_decision_step);
    }
}

// -- SUPERTRACK, FUSED: ONE THREAD PER BATCH ROW RUNS THE WHOLE WINDOW --
//
// The cp_ kernels above are one dispatch per layer operation: ~27 a window step, ~1,050 a
// training iteration. These do the same arithmetic with ONE thread per batch row walking the
// whole unrolled window - forward, then backward with each row's OWN copy of the weight
// gradients, summed across rows by `st_reduce` - 4 dispatches a step (forward, backward, reduce,
// Adam). Scalars and global memory only (no pointers, no function-local arrays), for the SPIR-V
// compile. For hidden sizes like the cartpole's (32) a thread per row is right; a humanoid wants
// a workgroup per row.
//
// Shared layout. Networks (input 4, hidden h = `in_dim`): W0 [4, h], b0 [h], W1 [h, h], b1 [h],
// W2 [h, out], b2 [out], contiguous - the policy (out 1) at `w_off`, the world model (out 2) at
// `v_off`. A RECORD per (step step, row r) at x_off + (step rows + r)(12 + 4h):
//     S [4] | h1 [h] | h2 [h] | o | f | win [4] | g1 [h] | g2 [h] | acc [2]
// (the policy's layers h1, h2, o; the force f; the world model's input, layers and output); the
// record after the last step holds only the final state. `count` is the window length. Per-row
// weight gradients at dacts[dx_off + r n] (n the net's parameter count); per-row scratch (four
// vectors of h) at dacts[e_off + r 4h].

inline fn stRecord(h: u32) u32 {
    return 12 + 4 * h;
}

/// A dense tanh layer for one row, in -> h, reading its input from acts and writing its output
/// to acts: out[j] = tanh(b[j] + sum_i in[i] W[i, j]).
inline fn stLayerTanh(w: u32, in_at: u32, in_n: u32, h: u32, out_at: u32) void {
    var j: u32 = 0;
    while (j < h) : (j += 1) {
        var a: f32 = b_params[w + in_n * h + j];
        var i: u32 = 0;
        while (i < in_n) : (i += 1) {
            a += b_acts[in_at + i] * b_params[w + i * h + j];
        }
        b_acts[out_at + j] = tanh(a);
    }
}

/// One linear output of a layer, h -> out: b[c] + sum_i in[i] W[i, c].
inline fn stLinear(w: u32, in_at: u32, h: u32, out: u32, c: u32) f32 {
    var a: f32 = b_params[w + h * out + c];
    var i: u32 = 0;
    while (i < h) : (i += 1) {
        a += b_acts[in_at + i] * b_params[w + i * out + c];
    }
    return a;
}

/// The world model and the integration for one row from its record's `win`; returns nothing,
/// writes g1, g2, acc and the next state into the next record.
inline fn stWorldStep(base: u32, next: u32, h: u32, wm: u32) void {
    const wm1: u32 = wm + 5 * h;
    const wm2: u32 = wm1 + h * h + h;
    stLayerTanh(wm, base + 6 + 2 * h, 4, h, base + 10 + 2 * h);
    stLayerTanh(wm1, base + 10 + 2 * h, h, h, base + 10 + 3 * h);
    const a0: f32 = stLinear(wm2, base + 10 + 3 * h, h, 2, 0);
    const a1: f32 = stLinear(wm2, base + 10 + 3 * h, h, 2, 1);
    b_acts[base + 10 + 4 * h] = a0;
    b_acts[base + 11 + 4 * h] = a1;
    const cart_rate: f32 = b_acts[base + 1] + params.dt * params.acc_scale * a0;
    const pole_rate: f32 = b_acts[base + 3] + params.dt * params.acc_scale * a1;
    b_acts[next] = b_acts[base] + params.dt * cart_rate;
    b_acts[next + 1] = cart_rate;
    b_acts[next + 2] = b_acts[base + 2] + params.dt * pole_rate;
    b_acts[next + 3] = pole_rate;
}

/// The policy's window forward, one thread per row: starts at acts[z_off], noise per step at
/// acts[y_off + step rows + r].
pub fn st_policy_fwd(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const h: u32 = params.in_dim;
    const rec: u32 = stRecord(h);
    const pol1: u32 = params.w_off + 5 * h;
    const pol2: u32 = pol1 + h * h + h;
    const first: u32 = params.x_off + id * rec;
    var c: u32 = 0;
    while (c < 4) : (c += 1) {
        b_acts[first + c] = b_acts[params.z_off + id * 4 + c];
    }
    var step: u32 = 0;
    while (step < params.count) : (step += 1) {
        const base: u32 = params.x_off + (step * params.rows + id) * rec;
        const next: u32 = params.x_off + ((step + 1) * params.rows + id) * rec;
        stLayerTanh(params.w_off, base, 4, h, base + 4);
        stLayerTanh(pol1, base + 4, h, h, base + 4 + h);
        const o: f32 = stLinear(pol2, base + 4 + h, h, 1, 0);
        const f: f32 = tanh(o + params.sigma * b_acts[params.y_off + step * params.rows + id]);
        b_acts[base + 4 + 2 * h] = o;
        b_acts[base + 5 + 2 * h] = f;
        b_acts[base + 6 + 2 * h] = b_acts[base + 1];
        b_acts[base + 7 + 2 * h] = b_acts[base + 2];
        b_acts[base + 8 + 2 * h] = b_acts[base + 3];
        b_acts[base + 9 + 2 * h] = f;
        stWorldStep(base, next, h, params.v_off);
    }
}

/// The world model's window forward, one thread per row: the real start at acts[z_off], the real
/// forces per step at acts[y_off + step rows + r].
pub fn st_world_fwd(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const h: u32 = params.in_dim;
    const rec: u32 = stRecord(h);
    const first: u32 = params.x_off + id * rec;
    var c: u32 = 0;
    while (c < 4) : (c += 1) {
        b_acts[first + c] = b_acts[params.z_off + id * 4 + c];
    }
    var step: u32 = 0;
    while (step < params.count) : (step += 1) {
        const base: u32 = params.x_off + (step * params.rows + id) * rec;
        const next: u32 = params.x_off + ((step + 1) * params.rows + id) * rec;
        b_acts[base + 6 + 2 * h] = b_acts[base + 1];
        b_acts[base + 7 + 2 * h] = b_acts[base + 2];
        b_acts[base + 8 + 2 * h] = b_acts[base + 3];
        b_acts[base + 9 + 2 * h] = b_acts[params.y_off + step * params.rows + id];
        stWorldStep(base, next, h, params.w_off);
    }
}

/// The world model's backward for one row and step, from the gradient at its output (da0, da1):
/// its weight gradients ADDED into the row's slice at `grads_at` when that is not the sentinel
/// 0xffffffff; its scratch (dg1 at `scr`, dg2 at scr + h). Returns nothing; leaves the input's
/// gradient in scr + 2h .. + 4.
inline fn stWorldBack(
    base: u32,
    h: u32,
    wm: u32,
    da0: f32,
    da1: f32,
    grads_at: u32,
    scr: u32,
) void {
    const wm1: u32 = wm + 5 * h;
    const wm2: u32 = wm1 + h * h + h;
    const with_grads: bool = grads_at != 0xffffffff;
    var i: u32 = 0;
    while (i < h) : (i += 1) {
        const g2: f32 = b_acts[base + 10 + 3 * h + i];
        b_dacts[scr + h + i] = (da0 * b_params[wm2 + i * 2] + da1 * b_params[wm2 + i * 2 + 1]) * (1.0 - g2 * g2);
        if (with_grads) {
            b_dacts[grads_at + 6 * h + h * h + i * 2] += g2 * da0;
            b_dacts[grads_at + 6 * h + h * h + i * 2 + 1] += g2 * da1;
        }
    }
    if (with_grads) {
        b_dacts[grads_at + 8 * h + h * h] += da0;
        b_dacts[grads_at + 8 * h + h * h + 1] += da1;
    }
    i = 0;
    while (i < h) : (i += 1) {
        const g1: f32 = b_acts[base + 10 + 2 * h + i];
        var a: f32 = 0.0;
        var j: u32 = 0;
        while (j < h) : (j += 1) {
            const dg2: f32 = b_dacts[scr + h + j];
            a += dg2 * b_params[wm1 + i * h + j];
            if (with_grads) {
                b_dacts[grads_at + 5 * h + i * h + j] += g1 * dg2;
            }
        }
        b_dacts[scr + i] = a * (1.0 - g1 * g1);
    }
    if (with_grads) {
        var j: u32 = 0;
        while (j < h) : (j += 1) {
            b_dacts[grads_at + 5 * h + h * h + j] += b_dacts[scr + h + j];
        }
    }
    var in_i: u32 = 0;
    while (in_i < 4) : (in_i += 1) {
        const x: f32 = b_acts[base + 6 + 2 * h + in_i];
        var a: f32 = 0.0;
        var j: u32 = 0;
        while (j < h) : (j += 1) {
            const dg1: f32 = b_dacts[scr + j];
            a += dg1 * b_params[wm + in_i * h + j];
            if (with_grads) {
                b_dacts[grads_at + in_i * h + j] += x * dg1;
            }
        }
        b_dacts[scr + 2 * h + in_i] = a;
    }
    if (with_grads) {
        var j: u32 = 0;
        while (j < h) : (j += 1) {
            b_dacts[grads_at + 4 * h + j] += b_dacts[scr + j];
        }
    }
}

/// The tracking weight of state component c.
inline fn stWeight(c: u32) f32 {
    if (c == 0) {
        return params.w_cart;
    }
    if (c == 1) {
        return params.w_cart_rate;
    }
    if (c == 2) {
        return params.w_pole;
    }
    return params.w_pole_rate;
}

/// The policy's window backward, one thread per row, in reverse: the tracking gradient (target
/// upright, zeros), the step's adjoint, back through the world model to its input (no world-model
/// gradients), the force, the policy - its weight gradients into this row's slice.
pub fn st_policy_bwd(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const h: u32 = params.in_dim;
    const rec: u32 = stRecord(h);
    const n_pol: u32 = h * h + 7 * h + 1;
    const pol1: u32 = params.w_off + 5 * h;
    const pol2: u32 = pol1 + h * h + h;
    const g_at: u32 = params.dx_off + id * n_pol;
    const scr: u32 = params.e_off + id * 4 * h;
    const rows_f: f32 = _f32(params.rows);
    var z: u32 = 0;
    while (z < n_pol) : (z += 1) {
        b_dacts[g_at + z] = 0.0;
    }
    var d0: f32 = 0.0;
    var d1: f32 = 0.0;
    var d2: f32 = 0.0;
    var d3: f32 = 0.0;
    var step: u32 = params.count;
    while (step > 0) {
        step -= 1;
        const base: u32 = params.x_off + (step * params.rows + id) * rec;
        const next: u32 = params.x_off + ((step + 1) * params.rows + id) * rec;
        d0 += 2.0 * stWeight(0) * b_acts[next] / rows_f;
        d1 += 2.0 * stWeight(1) * b_acts[next + 1] / rows_f;
        d2 += 2.0 * stWeight(2) * b_acts[next + 2] / rows_f;
        d3 += 2.0 * stWeight(3) * b_acts[next + 3] / rows_f;
        const gv: f32 = d1 + params.dt * d0;
        const gw: f32 = d3 + params.dt * d2;
        var e0: f32 = d0;
        var e1: f32 = gv;
        var e2: f32 = d2;
        var e3: f32 = gw;
        const da0: f32 = gv * params.dt * params.acc_scale;
        const da1: f32 = gw * params.dt * params.acc_scale;
        stWorldBack(base, h, params.v_off, da0, da1, 0xffffffff, scr);
        e1 += b_dacts[scr + 2 * h];
        e2 += b_dacts[scr + 2 * h + 1];
        e3 += b_dacts[scr + 2 * h + 2];
        const df: f32 = b_dacts[scr + 2 * h + 3];
        const f: f32 = b_acts[base + 5 + 2 * h];
        const o: f32 = b_acts[base + 4 + 2 * h];
        const dout: f32 = df * (1.0 - f * f) + 2.0 * params.w_action * o / rows_f;
        // Policy layer 2 (linear, h -> 1), then layer 1, then layer 0 - dh2 at scr + h, dh1 at scr.
        var i: u32 = 0;
        while (i < h) : (i += 1) {
            const h2: f32 = b_acts[base + 4 + h + i];
            b_dacts[g_at + 6 * h + h * h + i] += h2 * dout;
            b_dacts[scr + h + i] = dout * b_params[pol2 + i] * (1.0 - h2 * h2);
        }
        b_dacts[g_at + 7 * h + h * h] += dout;
        i = 0;
        while (i < h) : (i += 1) {
            const h1: f32 = b_acts[base + 4 + i];
            var a: f32 = 0.0;
            var j: u32 = 0;
            while (j < h) : (j += 1) {
                const dh2: f32 = b_dacts[scr + h + j];
                a += dh2 * b_params[pol1 + i * h + j];
                b_dacts[g_at + 5 * h + i * h + j] += h1 * dh2;
            }
            b_dacts[scr + i] = a * (1.0 - h1 * h1);
        }
        var j: u32 = 0;
        while (j < h) : (j += 1) {
            b_dacts[g_at + 5 * h + h * h + j] += b_dacts[scr + h + j];
            b_dacts[g_at + 4 * h + j] += b_dacts[scr + j];
        }
        var in_i: u32 = 0;
        while (in_i < 4) : (in_i += 1) {
            const x: f32 = b_acts[base + in_i];
            var a: f32 = 0.0;
            j = 0;
            while (j < h) : (j += 1) {
                const dh1: f32 = b_dacts[scr + j];
                a += dh1 * b_params[params.w_off + in_i * h + j];
                b_dacts[g_at + in_i * h + j] += x * dh1;
            }
            if (in_i == 0) {
                e0 += a;
            } else if (in_i == 1) {
                e1 += a;
            } else if (in_i == 2) {
                e2 += a;
            } else {
                e3 += a;
            }
        }
        d0 = e0;
        d1 = e1;
        d2 = e2;
        d3 = e3;
    }
}

/// The world model's window backward, one thread per row, in reverse: the gradient against the
/// real next states (acts[t_off + (step rows + r) 4]), the step's adjoint, the world model's
/// backward WITH its weight gradients into this row's slice.
pub fn st_world_bwd(id: u32) void {
    if (id >= params.rows) {
        return;
    }
    const h: u32 = params.in_dim;
    const rec: u32 = stRecord(h);
    const n_wm: u32 = h * h + 8 * h + 2;
    const g_at: u32 = params.dx_off + id * n_wm;
    const scr: u32 = params.e_off + id * 4 * h;
    const rows_f: f32 = _f32(params.rows);
    var z: u32 = 0;
    while (z < n_wm) : (z += 1) {
        b_dacts[g_at + z] = 0.0;
    }
    var d0: f32 = 0.0;
    var d1: f32 = 0.0;
    var d2: f32 = 0.0;
    var d3: f32 = 0.0;
    var step: u32 = params.count;
    while (step > 0) {
        step -= 1;
        const base: u32 = params.x_off + (step * params.rows + id) * rec;
        const next: u32 = params.x_off + ((step + 1) * params.rows + id) * rec;
        const target: u32 = params.t_off + (step * params.rows + id) * 4;
        d0 += 2.0 * stWeight(0) * (b_acts[next] - b_acts[target]) / rows_f;
        d1 += 2.0 * stWeight(1) * (b_acts[next + 1] - b_acts[target + 1]) / rows_f;
        d2 += 2.0 * stWeight(2) * (b_acts[next + 2] - b_acts[target + 2]) / rows_f;
        d3 += 2.0 * stWeight(3) * (b_acts[next + 3] - b_acts[target + 3]) / rows_f;
        const gv: f32 = d1 + params.dt * d0;
        const gw: f32 = d3 + params.dt * d2;
        const da0: f32 = gv * params.dt * params.acc_scale;
        const da1: f32 = gw * params.dt * params.acc_scale;
        stWorldBack(base, h, params.w_off, da0, da1, g_at, scr);
        const e1: f32 = gv + b_dacts[scr + 2 * h];
        const e2: f32 = d2 + b_dacts[scr + 2 * h + 1];
        const e3: f32 = gw + b_dacts[scr + 2 * h + 2];
        d1 = e1;
        d2 = e2;
        d3 = e3;
    }
}

/// grads[w_off + j] = sum over rows of the per-row gradients (dacts[dx_off + r count + j]).
pub fn st_reduce(id: u32) void {
    if (id >= params.count) {
        return;
    }
    var a: f32 = 0.0;
    var r: u32 = 0;
    while (r < params.rows) : (r += 1) {
        a += b_dacts[params.dx_off + r * params.count + id];
    }
    b_grads[params.w_off + id] = a;
}

/// The kit's kernel lists, in `zn_mlp_kernels.zig` - a file of its own so the build script can read it too.
const kernel_lists = @import("zn_mlp_kernels.zig");

/// The kit's kernels by their entry names, in order: every device's, in the kit's one SPIR-V module.
pub const kernels = kernel_lists.kernels;

/// The kit's native kernels - the tensor-core products - in a SPIR-V module of their own (`zn_mlp_kernels.zig`'s
/// head): a pipe runs them by name as it runs `kernels` (`compute_host.Compute`'s `native_kernels`).
pub const native_kernels = kernel_lists.native_kernels;

// *** THE EXPORT HOOK. Without it the SPIR-V compile of this file exports NOTHING: a 68-byte
// module, an empty compute.wgsl for every entry, and `initGpu` failing on
// `UniformBindingNotFound` - while the CPU twin, which calls the functions directly, passes every
// test. zn_train has the same block; the kit was written without it. A build exports one list
// (`zn_mlp_kernels.zig`'s `exported`): the kit's kernels, or - for the native module - the native ones.
comptime {
    for (kernel_lists.exported) |name| {
        k.installKernelLean(@This(), name);
    }
}
