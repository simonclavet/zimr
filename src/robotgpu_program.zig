//! robotgpu's PROGRAMS, as data: every dispatch of one step, in order - a kernel of robotgpu's by its entry name, and
//! how many invocations it runs, as a rule the model's counts turn into a number. A step is three parts: the smooth
//! dynamics up to the free acceleration, the CONSTRAINT PROGRAM (the rows each world's limits make, their projection,
//! and the accelerations Newton finds for them), and the integration.
//!
//! THE PROGRAMS, in the order a decision runs them: `before_step_program` (the action filtered, the servo's targets
//! from the clip), `step_program`, `after_step_program` (each world's clip frame advanced) - those three once per
//! physics step, the decision program (`robotgpu_host`'s `submitDecision`) - then `observe_program` once the
//! decision's steps are done, and `judge_program` after it - both through `submitDecisionEnd`. A RECORDED decision
//! (`submitRecordedDecision`) runs the same, with each physics step's record kept around it
//! (`keep_step_start_program` before the step, `keep_step_taken_program` before `after_step_program`).
//!
//! A file of its own, depending on nothing, for one reason: the build script reads it, to compile and translate
//! exactly robotgpu's kernels (`kernel_names`), and a build script cannot import robotgpu.zig itself, which needs
//! robot.zig and the engine's modules. robotgpu.zig re-exports what is here, takes its entry points from it
//! (`robotgpu.kernels`), and turns a dispatch's rule into a number (`robotgpu.invocationCount`).

/// HOW MANY INVOCATIONS A DISPATCH RUNS, as a rule the counts turn into a number.
pub const Invocations = enum {
    /// One per world.
    per_world,
    /// One per world and body.
    per_world_and_body,
    /// One per world and branch of the kinematic tree (MuJoCo Warp's kinematics shape).
    per_world_and_branch,
    /// One per world and geom.
    per_world_and_geom,
    /// One per world and site.
    per_world_and_site,
    /// One per world and degree of freedom.
    per_world_and_dof,
    /// One per world and actuator.
    per_world_and_actuator,
    /// One per world and activation.
    per_world_and_activation,
    /// One per world and joint.
    per_world_and_joint,
    /// One per world and number of the tracking task's action.
    per_world_and_action,
    /// One per world and limit candidate - both ends of every limited joint.
    per_world_and_limit_candidate,
    /// One per world and constraint row the world can hold.
    per_world_and_constraint_row,
    /// A whole WORKGROUP per world - robotgpu's workgroup size of invocations each - for a kernel whose invocations
    /// solve one world's problem together.
    per_world_workgroup,
    /// ONE invocation: a kernel that walks the worlds itself, in their order - what the worlds share is folded as a
    /// sequence (the start curriculum's bins).
    once,
};

/// One dispatch of the step program: a kernel of robotgpu's, by its entry name, and how many invocations it runs.
pub const Dispatch = struct {
    kernel: [:0]const u8,
    invocations: Invocations,
};

/// THE SMOOTH DYNAMICS, the first part of a step: each world's overflow word cleared; kinematics; the centre-of-mass
/// frame; the mass matrix and its factor; the velocities; the bias, passive and actuator forces; the servo's torques,
/// when it is on; the smooth forces and the free acceleration they give.
const smooth_program = [_]Dispatch{
    .{ .kernel = "clear_overflow", .invocations = .per_world },
    .{ .kernel = "kinematics_branch", .invocations = .per_world_and_branch },
    .{ .kernel = "geom_poses", .invocations = .per_world_and_geom },
    .{ .kernel = "site_poses", .invocations = .per_world_and_site },
    .{ .kernel = "subtree_centres_of_mass", .invocations = .per_world },
    .{ .kernel = "body_inertias", .invocations = .per_world_and_body },
    .{ .kernel = "dof_axes", .invocations = .per_world_and_dof },
    .{ .kernel = "composite_inertias", .invocations = .per_world },
    .{ .kernel = "mass_matrix_rows", .invocations = .per_world_and_dof },
    .{ .kernel = "factor_mass_matrix", .invocations = .per_world },
    .{ .kernel = "body_velocities_branch", .invocations = .per_world_and_branch },
    .{ .kernel = "bias_accelerations_branch", .invocations = .per_world_and_branch },
    .{ .kernel = "body_bias_forces", .invocations = .per_world_and_body },
    .{ .kernel = "subtree_bias_forces", .invocations = .per_world },
    .{ .kernel = "bias_joint_forces", .invocations = .per_world_and_dof },
    .{ .kernel = "passive_joint_forces", .invocations = .per_world_and_dof },
    .{ .kernel = "actuator_forces", .invocations = .per_world_and_actuator },
    .{ .kernel = "actuator_joint_forces", .invocations = .per_world_and_dof },
    .{ .kernel = "servo_errors", .invocations = .per_world_and_joint },
    .{ .kernel = "servo_accelerations", .invocations = .per_world_and_dof },
    .{ .kernel = "servo_torques", .invocations = .per_world },
    .{ .kernel = "accumulate_effort", .invocations = .per_world },
    .{ .kernel = "smooth_joint_forces", .invocations = .per_world_and_dof },
    .{ .kernel = "solve_smooth_acceleration", .invocations = .per_world },
};

/// THE CONSTRAINT PROGRAM's ROWS ALONE - the program but Newton's solve: the floor's contacts, the limits, the rows
/// packed and projected. Also the walk's, where it puts Newton's answer back instead (`forward_again_kept_program`).
const constraint_rows_dispatches = [_]Dispatch{
    .{ .kernel = "floor_contacts", .invocations = .per_world_and_geom },
    .{ .kernel = "limit_candidates", .invocations = .per_world_and_limit_candidate },
    .{ .kernel = "constraint_rows", .invocations = .per_world },
    .{ .kernel = "project_constraints", .invocations = .per_world_and_constraint_row },
};

/// THE CONSTRAINT PROGRAM, the second part of a step: the rows each world's constraints make, in order - the floor's
/// contacts, each geom's slots filled or left empty; every limit candidate's distance and whether it is active; the
/// active candidates packed into rows in candidate order, then the floor contacts' four rows each, as robot.zig's
/// `makeConstraints` emits them; each row's
/// projection, as robot.zig's `projectConstraints` computes it; and the accelerations Newton finds for the rows, a
/// workgroup to a world - the step's acceleration, a world with no rows keeping its free one. A model whose options
/// disable its constraints makes no row.
pub const constraint_program = constraint_rows_dispatches ++ [_]Dispatch{
    .{ .kernel = "newton_solve", .invocations = .per_world_workgroup },
};

/// THE INTEGRATION, the last part: the velocity update - a model's damping taken implicitly, from M times the step's
/// acceleration, which holds the constraint forces too - and the advance (activations, bounded velocities, positions).
const integration_program = [_]Dispatch{
    .{ .kernel = "damped_velocity_changes", .invocations = .per_world },
    .{ .kernel = "next_velocities", .invocations = .per_world_and_dof },
    .{ .kernel = "next_activations", .invocations = .per_world_and_activation },
    .{ .kernel = "bound_velocities", .invocations = .per_world_and_dof },
    .{ .kernel = "next_positions", .invocations = .per_world_and_joint },
};

/// THE STEP PROGRAM: every dispatch of one step, in order - the smooth dynamics, the constraint program, the
/// integration. The host runs it on a device (`robotgpu_host.Sim`), and the twin's tests run the same list, so neither
/// can drift from the other.
pub const step_program = smooth_program ++ constraint_program ++ integration_program;

/// THE TRACKING TASK's DISPATCHES around each physics step of a decision: before it, each world's applied action
/// filtered toward its policy's (`filter_actions`) and the servo's targets from the reference and the applied action
/// (`reference_targets`); after it, each world's frame advanced (`advance_frames`).
pub const before_step_program = [_]Dispatch{
    .{ .kernel = "filter_actions", .invocations = .per_world_and_action },
    .{ .kernel = "reference_targets", .invocations = .per_world_and_joint },
};
pub const after_step_program = [_]Dispatch{
    .{ .kernel = "advance_frames", .invocations = .per_world },
};

/// THE STEP RECORD (nablamimic's N3b), around each physics step of a RECORDED decision - robot_track's
/// `DecisionRecord.StepRecord`, kept by the device for the step's backward: before the step's first dispatch
/// (`before_step_program`), where it begins - each world's state, Newton's warm start and the filter's state
/// (`keep_step_start`); after the step program and before `after_step_program` moves the reference on, what it aimed
/// at and met - the action applied, the reference a step ahead, the rows and which of them pushed (`keep_step_taken`).
/// The forward's dispatches between them are the unrecorded decision's own.
pub const keep_step_start_program = [_]Dispatch{
    .{ .kernel = "keep_step_start", .invocations = .per_world },
};
pub const keep_step_taken_program = [_]Dispatch{
    .{ .kernel = "keep_step_taken", .invocations = .per_world },
};

/// THE STEP's BACKWARD (nablamimic's N3b), as far as it is built, a program a section - each run and checked on its own
/// against robot.zig's function of one element: the positions' step, the velocity's bound, the passive forces' own
/// reach, in `stepBackward`'s order. The damped solve, Newton's optimum and the tree passes come between the bound and
/// the passive forces (robotgpu_plan.md v8, C2); with them the sections become one program.
pub const position_step_backward_program = [_]Dispatch{
    .{ .kernel = "position_step_backward", .invocations = .per_world_and_joint },
};
pub const velocity_bound_backward_program = [_]Dispatch{
    .{ .kernel = "velocity_bound_backward", .invocations = .per_world_and_dof },
};
pub const passive_forces_backward_program = [_]Dispatch{
    .{ .kernel = "passive_forces_backward", .invocations = .per_world_and_joint },
};
/// The floor's rows into the tree (robot.zig's `contactRowsIntoTree`): every active row of a world, and its contacts'
/// geometry, in one invocation a world - what they share is added in the rows' order.
pub const contact_rows_backward_program = [_]Dispatch{
    .{ .kernel = "contact_rows_backward", .invocations = .per_world },
};
/// The tree's geometry backwards (robot.zig's `treeGeometryBackward`): each body's axes and inertia as a wrench, the
/// wrenches summed up the tree, each dof's position reading its body's - one invocation a world.
pub const tree_geometry_backward_program = [_]Dispatch{
    .{ .kernel = "tree_geometry_backward", .invocations = .per_world },
};
/// The inverse dynamics' tree backwards (robot.zig's `inverseDynamicsBackward`, lambda' ID's channel): its passes down
/// and up the tree, one invocation a world.
pub const inverse_dynamics_backward_program = [_]Dispatch{
    .{ .kernel = "inverse_dynamics_backward", .invocations = .per_world },
};

/// THE FORWARD AGAIN, TO NEWTON's ANSWER AND THE STEP's DAMPED CHANGE (nablamimic's N3b): the step program but its
/// advance - the smooth dynamics, the constraint program and the damped velocity change - so each world stands where
/// its step's backward reads it: its bodies posed, its rows made and solved, its accelerations Newton's answer, the
/// damped matrix factored, its positions and velocities still the step's start's (robot.zig's `forward`, at which
/// `stepBackward` takes `d`, and the change `stepBackward` makes again).
pub const forward_again_program = smooth_program ++ constraint_program ++ [_]Dispatch{
    .{ .kernel = "damped_velocity_changes", .invocations = .per_world },
};
/// The step's own end made again (`step_velocities_again`): its velocity change and its new velocities, bounded.
pub const step_velocities_again_program = [_]Dispatch{
    .{ .kernel = "step_velocities_again", .invocations = .per_world_and_dof },
};
/// The damped solve backwards (`damped_solve_backward`): y, a*-bar, and M(q)'s channel into the positions.
pub const damped_solve_backward_program = [_]Dispatch{
    .{ .kernel = "damped_solve_backward", .invocations = .per_world },
};
/// Newton's optimum backwards (`newton_backward`): lambda = H^-1 a*-bar.
pub const newton_backward_program = [_]Dispatch{
    .{ .kernel = "newton_backward", .invocations = .per_world },
};
/// The servo backwards (`servo_backward`): from the torques' cotangent, the servo's reach to the state, the target's
/// and the limbs' stiffnesses' cotangents.
pub const servo_backward_program = [_]Dispatch{
    .{ .kernel = "servo_backward", .invocations = .per_world },
};

/// THE STEP BACKWARD's SECTIONS (`step_backward_program` but the forward again): from a world standing where the
/// forward again leaves it - so a check can give a device and its twin the same forward state and run these alone.
pub const step_backward_sections_program = step_velocities_again_program ++ position_step_backward_program ++
    velocity_bound_backward_program ++ damped_solve_backward_program ++ newton_backward_program ++
    inverse_dynamics_backward_program ++ [_]Dispatch{
    .{ .kernel = "take_channels_off", .invocations = .per_world_and_dof },
} ++ passive_forces_backward_program ++ contact_rows_backward_program ++ tree_geometry_backward_program ++ [_]Dispatch{
    .{ .kernel = "add_rows_channels", .invocations = .per_world_and_dof },
};

/// THE STEP BACKWARDS (nablamimic's N3b; robot.zig's `stepBackward`, its sections in its order): the forward again; the
/// step's own end made again; the positions' step; the velocity's bound; the damped solve; Newton's optimum; lambda'
/// ID's gradient, its channels taken off; the passive forces' own reach; the floor's rows into the tree and the tree's
/// geometry, their channels added where the world has rows. Given each world's new positions' and new velocities'
/// cotangents (`adjoint_next_position_cotangents`, `adjoint_next_velocity_cotangents`), it leaves the old positions'
/// and velocities' (`adjoint_position_cotangents`, `adjoint_velocity_cotangents`) and the applied forces' - lambda
/// (`adjoint_multipliers`).
pub const step_backward_program = forward_again_program ++ step_backward_sections_program;

/// THE FORWARD AGAIN WITH NEWTON's ANSWER KEPT (robotgpu_plan.md v9's A5, C5's first lever): `forward_again_program`
/// with the step's own answer put back from its record (`restore_newton_answer`) where the solve would run - the
/// smooth dynamics, the rows made and projected as the step made them, the answer and the rows' state Newton left,
/// the damped velocity change. Where the simulator's step record keeps the answers (`Counts.keeps_newton_answers`).
pub const forward_again_kept_program = smooth_program ++ constraint_rows_dispatches ++ [_]Dispatch{
    .{ .kernel = "restore_newton_answer", .invocations = .per_world },
    .{ .kernel = "damped_velocity_changes", .invocations = .per_world },
};

/// A decision step's backward after the step's own: the servo's, its reach added, the targets', the physics-rate
/// filter's, the cotangents carried to the step before.
const decision_step_backward_after = servo_backward_program ++ [_]Dispatch{
    .{ .kernel = "add_servo_channels", .invocations = .per_world_and_dof },
    .{ .kernel = "targets_backward", .invocations = .per_world_and_joint },
    .{ .kernel = "filter_backward", .invocations = .per_world_and_action },
    .{ .kernel = "carry_cotangents_back", .invocations = .per_world_and_dof },
};

/// A DECISION's PHYSICS STEP BACKWARDS (robot_track's `decisionBackward`, one step of it): its start made again from
/// its record at `backward_place` (`remake_step_start`), the step backwards (`step_backward_program`), the servo's
/// (`servo_backward`) and its reach added (`add_servo_channels`), the targets' (`targets_backward`), the physics-rate
/// filter's (`filter_backward`), the cotangents carried to the step before (`carry_cotangents_back`). A decision's
/// steps are taken back last first, this program at each one's place; then the decision's blend.
pub const decision_step_backward_program = [_]Dispatch{
    .{ .kernel = "remake_step_start", .invocations = .per_world },
} ++ step_backward_program ++ decision_step_backward_after;
/// THE SAME WITH NEWTON's ANSWER KEPT (A5): the step's forward again puts its answer back from the record
/// (`forward_again_kept_program`) where `decision_step_backward_program` solves again - every other dispatch the same.
pub const decision_step_backward_kept_program = [_]Dispatch{
    .{ .kernel = "remake_step_start", .invocations = .per_world },
} ++ forward_again_kept_program ++ step_backward_sections_program ++ decision_step_backward_after;
/// The decision's blend backwards (`decision_blend_backward`): the choice's and the given before's cotangents.
pub const decision_blend_backward_program = [_]Dispatch{
    .{ .kernel = "decision_blend_backward", .invocations = .per_world_and_action },
};

/// A RECORDED DECISION's END MEASURED (nablamimic's N3b; robot_track's `keepDecisionEnd`), after the decision's end
/// (`observe_program`, `judge_program`) and before its resets: SuperMimic's tracking and soft termination of each world
/// against its reference, and their gradients in its state - each in the bodies (`tracking_backward`,
/// `soft_termination_backward`), then read back through the tree (`body_states_backward`) - kept at the window's
/// decision `recorded_decision` (`keep_tracking_gradient`, `keep_termination_gradient`).
pub const keep_decision_end_program = [_]Dispatch{
    .{ .kernel = "tracking_backward", .invocations = .per_world },
    .{ .kernel = "body_states_backward", .invocations = .per_world },
    .{ .kernel = "keep_tracking_gradient", .invocations = .per_world_and_dof },
    .{ .kernel = "soft_termination_backward", .invocations = .per_world },
    .{ .kernel = "body_states_backward", .invocations = .per_world },
    .{ .kernel = "keep_termination_gradient", .invocations = .per_world_and_dof },
    .{ .kernel = "keep_episode_end", .invocations = .per_world },
};

/// THE ACTING's ROWS KEPT for the simulator's gradient (nablamimic's N4 on the device; the CPU window's `keepChoice`),
/// at the window's decision `recorded_decision`: the action given before, ahead of the decision's giving
/// (`keep_given_before`); then, after it, the decision's choice and its condition (`keep_decision_choice`,
/// `keep_decision_condition`).
pub const keep_given_before_program = [_]Dispatch{
    .{ .kernel = "keep_given_before", .invocations = .per_world_and_action },
};
pub const keep_decision_choice_program = [_]Dispatch{
    .{ .kernel = "keep_decision_choice", .invocations = .per_world_and_action },
    .{ .kernel = "keep_decision_condition", .invocations = .per_world },
};

/// THE WINDOW WALKED BACK (nablamimic's N4 on the device; robot_track_gradient's `Window.backward`), its programs
/// around each decision's backward (`decision_step_backward_program`, `decision_blend_backward_program`): first where
/// each world stands kept (`keep_window_stood`) and each decision's weights over its piece (`window_survival`); then,
/// decision by decision from the last, its end - the cotangents it ends with (`window_decision_end`,
/// `window_action_end`) - and after its backward its choice's gradient kept (`keep_choice_gradient`); last, each world
/// put back where it stood (`restore_window_stood`) and its bodies brought forward (`observe_program`'s kinematics).
pub const window_survival_program = [_]Dispatch{
    .{ .kernel = "keep_window_stood", .invocations = .per_world },
    .{ .kernel = "window_survival", .invocations = .per_world },
};
pub const window_decision_end_program = [_]Dispatch{
    .{ .kernel = "window_decision_end", .invocations = .per_world_and_dof },
    .{ .kernel = "window_action_end", .invocations = .per_world_and_action },
};
pub const keep_choice_gradient_program = [_]Dispatch{
    .{ .kernel = "keep_choice_gradient", .invocations = .per_world_and_action },
};
pub const restore_window_stood_program = [_]Dispatch{
    .{ .kernel = "restore_window_stood", .invocations = .per_world },
    .{ .kernel = "kinematics_branch", .invocations = .per_world_and_branch },
    .{ .kernel = "subtree_centres_of_mass", .invocations = .per_world },
    .{ .kernel = "dof_axes", .invocations = .per_world_and_dof },
    .{ .kernel = "body_velocities_branch", .invocations = .per_world_and_branch },
};

/// THE OBSERVATION, once a decision, after its last physics step: the derived quantities it reads brought forward to
/// the state the step left - the bodies' poses, the subtrees' centres of mass, the dofs' axes, the bodies' spatial
/// velocities, the step program's own kernels for them (the static form of Isaac Lab's lazy buffers) - then the
/// character's half of each world's observation (`observe_character`) and the reference's (`observe_reference`),
/// a blending world's reference walked joint by joint beforehand (`blend_reference_now`) and kept for it to read.
pub const observe_program = [_]Dispatch{
    .{ .kernel = "kinematics_branch", .invocations = .per_world_and_branch },
    .{ .kernel = "subtree_centres_of_mass", .invocations = .per_world },
    .{ .kernel = "dof_axes", .invocations = .per_world_and_dof },
    .{ .kernel = "body_velocities_branch", .invocations = .per_world_and_branch },
    .{ .kernel = "observe_character", .invocations = .per_world },
    .{ .kernel = "blend_reference_now", .invocations = .per_world_and_body },
    .{ .kernel = "observe_reference", .invocations = .per_world },
};

/// A DECISION's START, before its first physics step: each world's effort zeroed for the decision's sums, and its count
/// of the decision's physics steps begun at none (`begin_decision`).
pub const decision_start_program = [_]Dispatch{
    .{ .kernel = "begin_decision", .invocations = .per_world },
};

/// THE POLICY's INPUTS: every world observed as it is now (`observe_program` - a reset or a step since the last
/// observation has moved its bodies), then its row of normalised goal and state features (`policy_inputs`) for the
/// learning kit's policy to read, and the action given before its decision as the policy reads one - a tracker's
/// offsets, whatever commands the world (`tracker_actions`). The observation is part of the program, so inputs can
/// never come from a stale one. A blending world's goal, a decision ahead, is walked first (`blend_reference_ahead`).
pub const policy_inputs_program = observe_program ++ [_]Dispatch{
    .{ .kernel = "blend_reference_ahead", .invocations = .per_world_and_body },
    .{ .kernel = "policy_inputs", .invocations = .per_world },
    .{ .kernel = "tracker_actions", .invocations = .per_world },
};

/// THE COPIES: every world the copy table names a source for takes that world's whole state (`copy_world_state`).
pub const copy_program = [_]Dispatch{
    .{ .kernel = "copy_world_state", .invocations = .per_world },
};

/// THE WAYS: every world the host gave an order (`way_command`) begins its way or goes home, between two decisions
/// (`begin_ways`).
pub const ways_program = [_]Dispatch{
    .{ .kernel = "begin_ways", .invocations = .per_world },
};

/// THE RECORDS: each world's row for the learner's ring (`record_rows`), packed after the decision's action is given
/// and before its physics - where a CPU fleet's `step` records. It reads the observation the inputs program wrote for
/// this decision's acting, so it runs after acting and observes nothing itself.
pub const record_program = [_]Dispatch{
    .{ .kernel = "record_rows", .invocations = .per_world },
};

/// A LOOKAHEAD's SCORES BEGUN: every candidate's score zero, before its first decision (`begin_candidate_scores`).
pub const begin_candidate_scores_program = [_]Dispatch{
    .{ .kernel = "begin_candidate_scores", .invocations = .per_world },
};

/// A LOOKAHEAD DECISION SCORED: every candidate's reward and loss of it, after the decision (`score_candidates`).
pub const score_candidates_program = [_]Dispatch{
    .{ .kernel = "score_candidates", .invocations = .per_world },
};

/// THE WORLDS THAT FOLLOW THEIR PLANS (`follow_plans`), before the physics - every candidate in a lookahead, a planner
/// by its following: with whole-action plans, after the policy's action is given, each one's action replaced by its
/// plan's; with plans around the policy, after the policy has chosen and before the action is given
/// (`give_program`), each one's plan's offset added to its choice.
pub const follow_plans_program = [_]Dispatch{
    .{ .kernel = "follow_plans", .invocations = .per_world },
};

/// THE DECISION's ACTION GIVEN, once the policy's raw output is in each world's choices (`chosen_actions`): the
/// flow's correction added where the decision has one (`add_flow_corrections`); the exploration added to the numbers
/// that are the action (`explore_actions`), at the clock of the decision about to be stepped; then the choices
/// blended into `actions` through the action filter at each decision (`filter_decision`) - at a share of 1, the
/// explored choice exactly. Where the records teach a pose student, the choice is kept as it was before its noise and
/// filtered beside the explored one (`clean_chosen_actions`, `clean_actions`): the decision the policy meant.
pub const give_program = [_]Dispatch{
    .{ .kernel = "add_flow_corrections", .invocations = .per_world },
    .{ .kernel = "explore_actions", .invocations = .per_world },
    .{ .kernel = "filter_decision", .invocations = .per_world },
};

/// THE DECISION RE-EXPRESSED AS A POSE COMMAND (`aim_pose_commands`), run where a caller reads it: once every world's
/// action for the decision is final - given, and replaced by a plan's where a world follows one - and before its
/// physics, each world's decision as the pose command that aims where its servo will aim on the decision's last step -
/// and beside it, where the records teach a pose student, the same decision without its exploration's noise.
pub const pose_aims_program = [_]Dispatch{
    .{ .kernel = "aim_pose_commands", .invocations = .per_world_and_joint },
};

/// THE NEW EPISODES: every world whose episode is marked finished begins another (`begin_reset`) at its start frame's
/// pose (`reset_pose`), rested on the floor, with its start's noise and, for a start in trouble, its push; a world
/// commanded by pose then holding that pose (`start_pose_commands`). A run's
/// first episodes begin by this program alone (`Sim.startEveryWorld`): no episode has ended yet, so there is nothing
/// for the curriculum to fold.
pub const new_episodes_program = [_]Dispatch{
    .{ .kernel = "begin_reset", .invocations = .per_world },
    .{ .kernel = "reset_pose", .invocations = .per_world_and_joint },
    // The new pose's kinematics and lowest points, then the rest on the floor (`rest_on_floor`); the observation
    // program that follows (`runResets`) runs the kinematics again for the rested pose.
    .{ .kernel = "kinematics_branch", .invocations = .per_world_and_branch },
    .{ .kernel = "body_lowest_points", .invocations = .per_world_and_body },
    .{ .kernel = "rest_on_floor", .invocations = .per_world },
    // The start noise (`perturb_start`), then the rest again after it (`rest_after_noise`), on the turned pose.
    .{ .kernel = "perturb_start", .invocations = .per_world_and_joint },
    .{ .kernel = "kinematics_branch", .invocations = .per_world_and_branch },
    .{ .kernel = "body_lowest_points", .invocations = .per_world_and_body },
    .{ .kernel = "rest_after_noise", .invocations = .per_world },
    // A fallen start's reference made the drawn moment and placed on the character (`start_fallen`), from the
    // settled pose's kinematics.
    .{ .kernel = "kinematics_branch", .invocations = .per_world_and_branch },
    .{ .kernel = "start_fallen", .invocations = .per_world },
    // A start in trouble's push (`start_in_trouble`): a velocity only, after the pose is settled.
    .{ .kernel = "start_in_trouble", .invocations = .per_world },
    // A drifted start (`start_drifted`): the reference's placement only.
    .{ .kernel = "start_drifted", .invocations = .per_world },
    // A world commanded by pose begins holding its start pose (`start_pose_commands`), once the pose is final.
    .{ .kernel = "start_pose_commands", .invocations = .per_world_and_joint },
};

/// THE RESETS, once a decision after its judgement: the decision's pushes, for the worlds still in their episode
/// (`push_worlds`), and the reference's skips, for those of them not pushed (`skip_references`); the curriculum's
/// round - the episodes that ended folded into their start bins, the bins refreshed (`curriculum_round`); then the new
/// episodes (`new_episodes_program`), their starts drawn from the bins as the round left them.
pub const reset_program = [_]Dispatch{
    .{ .kernel = "push_worlds", .invocations = .per_world },
    .{ .kernel = "skip_references", .invocations = .per_world },
    .{ .kernel = "curriculum_round", .invocations = .once },
} ++ new_episodes_program;

/// THE JUDGEMENT, once a decision, after the observation (which has brought the bodies' poses and velocities forward):
/// each body's lowest point, then each world's tracking error against its reference and its rewards - what the CPU
/// fleet's `step` measures and earns after its physics. A blending world's reference is the one the observation walked
/// and kept (`blend_reference_now`).
pub const judge_program = [_]Dispatch{
    .{ .kernel = "body_lowest_points", .invocations = .per_world_and_body },
    .{ .kernel = "judge_tracking", .invocations = .per_world },
    .{ .kernel = "judge_rewards", .invocations = .per_world },
    .{ .kernel = "judge_episode", .invocations = .per_world },
};

/// Whether two kernel names are the same name. This file imports nothing - the build script reads it too - so the
/// comparison is its own.
fn sameName(first: []const u8, second: []const u8) bool {
    if (first.len != second.len) {
        return false;
    }
    for (first, second) |first_byte, second_byte| {
        if (first_byte != second_byte) {
            return false;
        }
    }
    return true;
}

/// Whether a declaration's name marks it as a program: the name ends in `_program` ("reset_program" does,
/// "kernel_names" does not). A name no longer than the suffix itself cannot be one.
fn isProgramName(declaration_name: []const u8) bool {
    const program_suffix: []const u8 = "_program";
    if (declaration_name.len <= program_suffix.len) {
        return false;
    }
    const suffix_start: usize = declaration_name.len - program_suffix.len;
    const name_ending: []const u8 = declaration_name[suffix_start..];
    return sameName(name_ending, program_suffix);
}

/// EVERY DISPATCH OF EVERY PROGRAM - the step program's first, then those of every other public declaration of this
/// file named `..._program`, in the order they are declared. Found by reflection rather than listed by hand, so a
/// program is compiled for the device the moment it is declared: a list kept by hand once left three programs out, and
/// their kernels ran on the CPU twin alone. A program inside another (the constraint program inside the step's) adds
/// no kernel the list does not already hold.
const every_dispatch: []const Dispatch = collect: {
    // Comparing names letter by letter for every declaration takes more steps than Zig's default comptime budget.
    @setEvalBranchQuota(100_000);
    // This file seen as a type: its public declarations are what `@typeInfo` lists, by name, in the order they are
    // written - the programs among them, and everything else (`kernel_names`, `Dispatch`, ...).
    const this_file: type = @This();
    const this_file_as_struct = @typeInfo(this_file).@"struct";
    const declaration_names: []const [:0]const u8 = this_file_as_struct.decl_names;
    var dispatches_so_far: []const Dispatch = &step_program;
    for (declaration_names) |declaration_name| {
        const names_a_program: bool = isProgramName(declaration_name);
        const is_the_step_program: bool = sameName(declaration_name, "step_program");
        if (!names_a_program or is_the_step_program) {
            continue;
        }
        // The program's value, looked up by its name; `&` makes the array a slice to append.
        const program_dispatches: []const Dispatch = &@field(this_file, declaration_name);
        dispatches_so_far = dispatches_so_far ++ program_dispatches;
    }
    break :collect dispatches_so_far;
};

/// How many different kernels `every_dispatch` names - each once, as programs share kernels.
const kernel_count: usize = count: {
    // Every dispatch's name against every earlier one's, letter by letter: more than Zig's default budget.
    @setEvalBranchQuota(1_000_000);
    var distinct: usize = 0;
    for (every_dispatch, 0..) |dispatch, index| {
        const named_before: bool = for (every_dispatch[0..index]) |earlier| {
            if (sameName(earlier.kernel, dispatch.kernel)) {
                break true;
            }
        } else false;
        if (!named_before) {
            distinct += 1;
        }
    }
    break :count distinct;
};

/// EVERY KERNEL OF ROBOTGPU'S, by its entry name, each once: every program's, the step program's first in its order -
/// the one list the device's entry points and the build's compilation are both taken from.
pub const kernel_names: [kernel_count][:0]const u8 = names: {
    @setEvalBranchQuota(1_000_000);
    var names: [kernel_count][:0]const u8 = undefined;
    var named: usize = 0;
    for (every_dispatch, 0..) |dispatch, index| {
        const named_before: bool = for (every_dispatch[0..index]) |earlier| {
            if (sameName(earlier.kernel, dispatch.kernel)) {
                break true;
            }
        } else false;
        if (!named_before) {
            names[named] = dispatch.kernel;
            named += 1;
        }
    }
    break :names names;
};
