//! robotgpu.zig - THE ROBOT SIMULATOR ON THE GPU: many worlds of one robot.zig model, stepped together by compute
//! kernels in MuJoCo Warp's shapes, each kernel with a CPU twin that runs the same Zig.
//!
//! -- THE FILE --
//!
//! What happens, in order, and where in this file - each name in capitals is a section's banner, to search for:
//!
//!     on the host, once per model:
//!       count the model and its clips      Counts, countsOf, countsWithClips    COUNTS AND ITEMS
//!       place every array                  Layout, layoutFor                    WHERE AN ARRAY LIVES, THE LAYOUT
//!       pack the model and its clips       pack, packClips                      PACKING A MODEL
//!       upload the images, set Params      (robotgpu_host's Sim)
//!     on the GPU, once a decision - the DECISION PROGRAM (robotgpu_program.zig, `Sim.submitDecision`):
//!       before each physics step           filter_actions, reference_targets    THE TRACKING TASK
//!       each physics step - the STEP PROGRAM, its kernels in the order they run:
//!         the step's start                 clear_overflow                       THE STEP's START
//!         kinematics                       kinematics_branch, geom_poses ...    KINEMATICS
//!         the centre-of-mass frame         subtree_centres_of_mass ...          THE CENTRE-OF-MASS FRAME
//!         the mass matrix                  mass_matrix_rows, factor_mass_matrix THE MASS MATRIX
//!         velocities and bias forces       body_velocities_branch ...           VELOCITIES AND BIAS FORCES
//!         passive and actuator forces      passive_joint_forces ...             PASSIVE AND ACTUATOR FORCES
//!         the servo                        servo_errors, servo_accelerations,   THE SERVO
//!                                          servo_torques
//!         the smooth acceleration          smooth_joint_forces ...              THE SMOOTH ACCELERATION
//!         the floor's contacts             floor_contacts                       CONTACTS
//!         the constraint rows              limit_candidates, constraint_rows,   THE CONSTRAINT ROWS
//!                                          project_constraints
//!         Newton                           newton_solve                         NEWTON
//!         integration                      next_velocities ... next_positions   INTEGRATION
//!       after each physics step            advance_frames                       THE TRACKING TASK
//!     on the GPU, once a decision, after it - the OBSERVATION PROGRAM (`Sim.submitDecisionEnd`): the step's own
//!       kinematics and velocity kernels, then observe_character, blend_reference_now (a blending world's reference
//!       walked joint by joint, kept for its readers) and observe_reference, into `observations`
//!     then the JUDGEMENT PROGRAM (in `Sim.submitDecisionEnd`): body_lowest_points, judge_tracking, judge_rewards -
//!       each world's tracking error and rewards                  THE TRACKING TASK, THE OBSERVATION AND THE JUDGEMENT
//!     then the RESET PROGRAM (`Sim.runResets`): the pushes, the references' skips and blends begun
//!       (skip_references), the curriculum's round (curriculum_round: the ended episodes folded into their start bins,
//!       the bins refreshed) and the new episodes (begin_reset ...)
//!     the POLICY's INPUTS (`policy_inputs_program`): the observation's kernels, then blend_reference_ahead (the
//!       blended goal, a decision ahead), policy_inputs and tracker_actions (the action before, as a tracker's)
//!     - the three one submission, a decision recorded whole (`Sim.stepDecision`)
//!     on the CPU, the same kernels as loops - CpuTwin                       DISPATCHING AND THE CPU TWIN
//!
//! Every kernel reads and writes through params.layout.<arena>.<array>.load / .store / .loadVec ..., and calls
//! robot.zig's own functions for the physics, so the twin's numbers are robot.zig's to the bit. The sections run from
//! the vocabulary up - THE ARENAS, COUNTS AND ITEMS, WHERE AN ARRAY LIVES, THE LAYOUT, PACKING A MODEL - to the
//! kernels last.
//!
//! -- THE ARENAS --
//!
//! Every number the simulator keeps lives in one of eight storage buffers, the ARENAS - kompute's limit of eight
//! fields a module, and few enough that every kernel binds the same set:
//!
//!     model_f   model_u      the model, shared by every world: real constants, and topology and index tables
//!     batch_f                per-world model parameters, for worlds that differ (domain randomisation)
//!     world_f   world_u      each world's state and everything derived from it; its integers
//!     efc_f                  each world's constraint rows
//!     scratch                each world's solver workspace
//!     io                     the host's window: the little the worlds share and the host gives or reads - the
//!                            start curriculum's bins
//!
//! An arena holds many ARRAYS - `joint_positions`, `body_positions`, `body_inertias`... - one after another. Where each
//! begins, and how far apart its worlds lie, is the LAYOUT, computed on the host once per model (`layoutFor`) and
//! handed to every kernel inside `Params`. The layout is one struct per arena, and each array's TYPE says which arena
//! it lives in and what one item of it is - `WorldArray(.world_f, .body_vectors)` is a vector per body, in every world:
//!
//!     params.layout.world_f.body_positions.loadVec(world, body)     a body's position, read from world_f
//!     params.layout.model_u.body_parent.load(body)        its parent, read from model_u
//!
//! So an array is read and written in its own arena alone, and an item's width - four floats for a vector, sixteen
//! for an inertia - is known at compile time.
//!
//! -- WORLD-MAJOR ARRAYS --
//!
//! A per-world array keeps each world's items together, the worlds one after another, every world's block padded to a
//! multiple of four floats so a vector never straddles two worlds:
//!
//!     body_positions (25 bodies, a vector of four floats each: 100 floats a world)
//!
//!     offset ->  [ world 0: body 0, body 1, ... body 24 ][ world 1: body 0 ... ][ world 2 ... ] ...
//!                 <---------- stride = 100 ----------->
//!
//!     body b of world w   at   offset + w * stride + 4 * b                         (`WorldArray.at`)
//!
//! Invocations that handle consecutive items of one world read consecutive addresses, and a kernel that runs one
//! invocation per world and item - MuJoCo Warp's commonest shape - reads each world's block as a run.

const std = @import("std");
const eql = std.mem.eql;
const k = @import("kompute");
const zm = @import("zm");
const pi = zm.pi;
const Vec = zm.Vec;
const qmul = zm.qmul;
const rotate = zm.rotate;
const conjugate = zm.conjugate;
const splat = zm.splat;
const dot3 = zm.dot3;
const cross = zm.cross;
const clamp = zm.clamp;
const _f32 = zm._f32;
const pow = zm.pow;
const assertf = zm.assertf;
const isFinite = zm.isFinite;
const nan = zm.nan;
const maxInt = zm.maxInt;
const vec = zm.vec;
const poseSeenFrom = zm.poseSeenFrom;
const pose_numbers = zm.pose_numbers;
const _u32 = zm._u32;
const robot = @import("robot");
const record_clock_numbers = robot.ReferenceClock.number_count;
/// The five vectors of a reference's body (`robot.ReferenceVectorKind`).
const reference_vector_kinds: u32 = @typeInfo(robot.ReferenceVectorKind).@"enum".field_names.len;
const program = @import("robotgpu_program.zig");
const sizes = @import("robotgpu_sizes");
/// Whether this build keeps the simulator's CPU twin (the sizes file says; `compute_host.Compute`'s `has_cpu_twin`):
/// the trainer, which simulates on a device alone, leaves it out, and with it every arena's static array.
pub const cpu_twin: bool = sizes.cpu_twin;

// ==================================================================================================================
// THE ARENAS
// ==================================================================================================================
//
// The eight storage buffers, and the four ways a kernel reaches a number in one: a number or a vector, loaded or
// stored, the arena a compile-time choice.

/// A workgroup of 64, a large dispatch (worlds times elements run past one row of workgroups), and readback by ranges
/// (the arenas run to hundreds of megabytes).
pub const config = k.Config{
    .max = 1 << 24,
    .workgroup = 64,
    .large_dispatch = true,
    .readback = .ranges,
    .staging_bytes = 1 << 20,
};

/// The eight arenas (this file's head), each as long as `robotgpu_sizes` says.
pub const Buffers = extern struct {
    model_f: [sizes.model_f]f32,
    model_u: [sizes.model_u]u32,
    batch_f: [sizes.batch_f]f32,
    world_f: [sizes.world_f]f32,
    world_u: [sizes.world_u]u32,
    efc_f: [sizes.efc_f]f32,
    scratch: [sizes.scratch]f32,
    io: [sizes.io]f32,
};

/// THE MODULE'S BINDINGS (`k.Globals`): every arena a storage buffer of its own on the GPU, and on the CPU twin a
/// static array the same kernels index. The arrays' accessors below read and write through them.
pub const g = k.Globals(@This());

/// The arenas, by name: where every array's type says it lives (`WorldArray`, `ModelTable`).
pub const Arena = std.meta.FieldEnum(Buffers);

/// The kind of number `arena` holds: `f32` or `u32`.
pub fn ArenaElement(comptime arena: Arena) type {
    return std.meta.Elem(@FieldType(Buffers, @tagName(arena)));
}

/// Arena `arena` of `buffers`, whole, as a slice made at run time: what the CPU twin hands `pack` and its kin, and what
/// a test reads the twin's arenas through. Written `&g.B.model_u` where a `[]u32` is wanted, the slice is known at
/// compile time, and Zig's own x86-64 backend (0.18 dev.1452) stores it as a constant with its pointer and a length of
/// 0 - every whole-arena slice in robotgpu_tests' Debug binary, Dec 6, and the 52 crashes of the twin's tests on that
/// backend (`index out of bounds: index 9, len 0`). `buffers` is a run-time parameter, so the slice is made in
/// registers instead; LLVM makes either form right. Zig is fixed when the own backend's run of robotgpu_tests passes
/// with `&g.B.model_u` back in `CpuTwin.initTrackingShaped`'s `pack`.
pub fn wholeArena(comptime arena: Arena, buffers: *Buffers) []ArenaElement(arena) {
    return &@field(buffers.*, @tagName(arena));
}

/// One number of `arena`, at `index`. The arena's binding, `comptime g.bind(arena)`, is a COMPILE-TIME constant, as a
/// binding bound at module scope is - never a pointer passed at run time: a SPIR-V function parameter pointing into a
/// storage buffer needs a capability (VariablePointers) the Vulkan host does not enable. Each arena gets its own copy
/// of the function, and `bind` itself only ever runs at compile time.
fn loadNumber(comptime arena: Arena, index: u32) ArenaElement(arena) {
    return (comptime g.bind(arena))[index];
}

/// One number of `arena` set to `value`, at `index` (the binding a compile-time constant, as in `loadNumber`).
fn storeNumber(comptime arena: Arena, index: u32, value: ArenaElement(arena)) void {
    (comptime g.bind(arena))[index] = value;
}

/// Four floats of `arena` from index `first`, as a vector.
fn loadVector(comptime arena: Arena, first: u32) Vec {
    const loaded: Vec = .{
        loadNumber(arena, first),
        loadNumber(arena, first + 1),
        loadNumber(arena, first + 2),
        loadNumber(arena, first + 3),
    };
    return loaded;
}

/// `vector`'s four floats into `arena` from index `first`.
fn storeVector(comptime arena: Arena, first: u32, vector: Vec) void {
    storeNumber(arena, first, vector[0]);
    storeNumber(arena, first + 1, vector[1]);
    storeNumber(arena, first + 2, vector[2]);
    storeNumber(arena, first + 3, vector[3]);
}

// ==================================================================================================================
// COUNTS AND ITEMS
// ==================================================================================================================
//
// How big a model is, and what one item of an array is - a body's vector, a dof's motion - from which every array's
// length follows.

/// THE MODEL'S SIZES AND THE NUMBER OF WORLDS - what every layout is computed from (`countsOf` reads them from a
/// model). The names are MuJoCo's.
pub const Counts = extern struct {
    /// Worlds simulated together, each a copy of the model with a state of its own. A batch may lower it at run time to
    /// step its first worlds alone - a planner's lookahead, its candidates: every dispatch is sized to it and every
    /// kernel keeps to it, while the layouts stay those of every world.
    world_count: u32,
    /// Bodies, the world body 0 among them.
    body_count: u32,
    /// Joints.
    joint_count: u32,
    /// Position coordinates (`joint_positions`): seven for a free joint, four for a ball, one for a hinge or a slide.
    coordinate_count: u32,
    /// Degrees of freedom (`joint_velocities`): six for a free joint, three for a ball, one for a hinge or a slide.
    dof_count: u32,
    /// Collision geometries.
    geom_count: u32,
    /// Actuators, and the activation states some of them carry.
    actuator_count: u32,
    activation_count: u32,
    /// The mass matrix's stored entries: its lower triangle along each dof's chain of ancestors.
    mass_entry_count: u32,
    /// The dofs of every body's chain, all chains together (`pack`).
    chain_dof_count: u32,
    /// Sites: frames attached to bodies, read by sensors and the tracker.
    site_count: u32,
    /// The kinematic tree's BRANCHES - one per leaf body - and the bodies of all their chains together (`pack`).
    branch_count: u32,
    branch_body_count: u32,
    /// The joints with a range - hinges and slides; a ball or a free joint has none - and their CANDIDATE ENDS, two
    /// each: every limit row a world can have, lower end then upper, in joint order (`limited_joints`).
    limited_joint_count: u32,
    limit_candidate_count: u32,
    /// The floor's contact SLOTS one world has: each moving geom's most contacts with the floor (`robot.floorSlotsOf`),
    /// in geom order - a sphere 1, a capsule 2, a box 4 - each filled or left empty by every step (`floor_contacts`).
    floor_slot_count: u32,
    /// The constraint rows one world can hold: both ends of every limited joint, so a step never needs more. The
    /// device's own budget, not robot.zig's `constraint_capacity`, which also holds four rows for every contact a CPU
    /// world may make - 256 contacts for Geno, some 157,000 floats of dense rows a world, more than a GPU should give
    /// thousands of worlds. Contacts join with a budget of their own (and their Jacobians' few nonzeros stored
    /// sparse); a step that would need more rows than the slots sets the world's overflow bit instead.
    constraint_capacity: u32,
    /// The nonzeros one row's Jacobian can have (`constraint_jacobian_values`): one for a limit, whose row moves only
    /// its own joint.
    row_nonzero_capacity: u32,
    /// THE TRACKING TASK's CLIPS (`packClips`): how many, and their frames together - each frame a run of
    /// `coordinate_count` coordinates; none for a simulator without a task.
    clip_count: u32 = 0,
    clip_frame_total: u32 = 0,
    /// Every clip's curriculum bins together (`ClipPoses.curriculum_bins`), 0 for a run without a curriculum.
    curriculum_bin_total: u32 = 0,
    /// THE FIRST WORLD A PROGRAM RUNS OVER: every dispatch is sized to the worlds from it to `world_count`, and
    /// every kernel's first invocation is this world (`worldOf`). 0 - every world - but where a trainer's decisions
    /// leave the planners' candidates out: they are the batch's first worlds, and between replans nothing reads their
    /// state - the next replan copies its planner over it (`Sim.actTrainerOnDevice`). The layouts stay every world's.
    first_world: u32 = 0,
    /// The entries of the table of lying frames a fallen start draws from (`lying_frame_clip`,
    /// `ClipPoses.lying_frames`), every clip's together; 0, no fallen start.
    lying_frame_total: u32 = 0,
    /// The rest of the bin total's row: the counts stay whole 16-byte rows of the uniform.
    _padding_curriculum_2: u32 = 0,
    /// The policy's action: a number per dof but the free root's six (`robot.actionSize`), then one per limb - its
    /// stiffness, read where the task's `limb_stiffness` is on.
    action_count: u32 = 0,
    /// The model's limbs (`robot.Model.limb_count`).
    limb_count: u32 = 0,
    /// The character's root body (`robot.rootBody`): the frame its observation is taken in.
    root_body: u32 = 0,
    /// How many clip frames carry the reference's half of the observation (`ClipPoses.reference_features`): every
    /// clip's frames, or none - for a simulator whose worlds are never observed, which then keeps no such table.
    reference_feature_frames: u32 = 0,
    /// THE PLAN's SHAPE (`plan_knots`, `follow_plans`): the action at `plan_knot_count` knots spread evenly over
    /// `plan_horizon` decisions, straight lines between - 3 knots over 8 decisions by default, the horizon's start,
    /// middle and end. At least two knots: a plan is a line. A run's option (`robot.PlanShape`), set when the simulator
    /// is made (`countsWithShape`) - the knot count sizes every world's knots. A row with its padding.
    plan_knot_count: u32 = 3,
    plan_horizon: u32 = 8,
    _padding_plan_0: u32 = 0,
    _padding_plan_1: u32 = 0,
    /// THE POSE COMMANDS EACH POSE RECORD CARRIES (`record_rows`, `pose_records`, `robot.PoseRecordLayout`): the
    /// joints' numbers of each of its two - the decision as it was taken (`aimed_pose_commands`) and the decision
    /// without its exploration's noise (`clean_pose_commands`) - where the run teaches a pose student
    /// (`SimShape.records_pose_commands`): `action_count - limb_count`, else 0, and no pose record. Set when the
    /// simulator is made (`countsWithShape`).
    record_pose_command_numbers: u32 = 0,
    /// THE PHYSICS STEPS EACH WORLD's STEP RECORD HOLDS (nablamimic's N3b; `keep_step_start`, `keep_step_taken`): a
    /// window's decisions times a decision's physics steps, each step's start and aim kept for its backward
    /// (`SimShape.recorded_steps`) - 0, and no world keeps one. Set when the simulator is made (`countsWithShape`).
    /// With the pose records' count, the decision record's and whether Newton's answers are kept, a row.
    recorded_step_count: u32 = 0,
    /// THE DECISIONS EACH WORLD's DECISION RECORD HOLDS (nablamimic's N3b; `keep_decision_end_program`): a window's
    /// decisions, each one's end measured - SuperMimic's tracking and soft termination, and their gradients in the
    /// state (`SimShape.recorded_decisions`) - 0, and no world keeps one. Set when the simulator is made
    /// (`countsWithShape`).
    recorded_decision_count: u32 = 0,
    /// WHETHER EACH WORLD's STEP RECORD KEEPS NEWTON's ANSWER (robotgpu_plan.md v9's A5, C5's first lever;
    /// `SimShape.keeps_newton_answers`): 1 - each recorded step's accelerations and joint forces, and each of its rows'
    /// force, residual and weight, kept beside its active flags (`keep_step_taken`), and the walk's forward again puts
    /// them back in place of solving again (`decision_step_backward_kept_program`, `restore_newton_answer`); 0 - the
    /// walk solves each step again. Set when the simulator is made (`countsWithShape`).
    keeps_newton_answers: u32 = 0,
};

/// A dof's place in a body's chain when the dof does not move the body (`ModelTablesLayout.body_chain_place`).
pub const no_chain_place: u32 = 0xFFFF_FFFF;

/// The 32-bit words of one body's dof mask: a bit per dof.
pub fn maskWords(dof_count: u32) u32 {
    return (dof_count + 31) / 32;
}

/// THE KIND OF ITEM AN ARRAY HOLDS. Every array is a run of ITEMS - one per body, per dof, per joint - and every item
/// is a few NUMBERS. The kind names both, so an array's length follows from a model's counts. One COPY of an array is a
/// world's block of a per-world array, or the whole of a model table:
///
///     kind               one item per            numbers per item                  for example
///     coordinates        position coordinate     1                                 joint_positions
///     dofs               degree of freedom       1                                 joint_velocities, bias_joint_forces
///     dof_motions        degree of freedom       8   angular, then linear           dof_axes
///     body_vectors       body                    4   x, y, z and padding (or a      body_positions, body_orientations
///                                                    quaternion's four)
///     body_motions       body                    8   angular, then linear           body_velocities
///     body_forces        body                    8   torque, then force             subtree_bias_forces
///     body_inertias      body                    16  diag, off, h, mass, padding    body_inertias, composite_inertias
///     joint_pairs        joint                   2   a range, or a softness         joint_range
///     limited_joints     joint with a range      1                                 limited_joints
///     limit_candidates   end of a limited joint  1                                 limit_candidate_distance
///     constraint_rows    constraint row          1                                 constraint_violation
///     constraint_row_dofs  row and dof           1   row-major: a row's dofs        constraint_inverse_inertia_
///                                                    together                       jacobian
///     constraint_row_nonzeros  row and nonzero   1   row-major: a row's nonzeros    constraint_jacobian_values
///                                                    together
///     actuator_vectors   actuator                4   three numbers, padded          actuator_bias
///     actuator_pairs     actuator                2   a range                        actuator_control_range
///     joint_impedances   joint                   5   min, max, width, midpoint,     joint_limit_impedance
///                                                    power
///     mass_entries       stored entry of M       1                                  mass_matrix, mass_factor
///     clips              clip of the task        1                                  clip_first_frame
///     clip_coordinates   coordinate of a clip    1   frame-major: a frame's         clip_coordinates
///                        frame                       coordinates together
///     actions            number of the action    1                                  actions
///     observations       number of the           1   the character's half, then     observations
///                        observation                 the reference's
///     clip_reference     number of a clip        1   frame-major: a frame's         clip_reference_features
///     _numbers           frame's reference half      half together
///     step_record_       recorded physics step   1   step-major: a step's           step_record_positions
///     coordinates        and coordinate              coordinates together
///
/// and so on for actuators, activations, geoms, sites, the dof chains, the dof masks, the branches, and the step
/// record's dofs, actions, steps and rows.
/// One half of an observation's numbers for a model of `counts` - robot_track's `local` (`robot.localSize`).
fn localSizeOf(counts: Counts) u32 {
    return @intCast(robot.localSize(counts.body_count));
}

/// The policy's inputs of one world for a model of `counts` (`policy_inputs`): the goal's features, the root target's
/// slots, the state's features. A function of its own, not an item kind's size asked of another: a kernel's call graph
/// may hold no cycle (`decision_record_inputs`, `keep_decision_condition`).
fn policyInputCountOf(counts: Counts) u32 {
    return 2 * localSizeOf(counts) + @as(u32, robot.root_target_size);
}

/// A pose record's layout for a model of `counts` (`robot.PoseRecordLayout`): its joints' numbers and its limbs.
/// Read only where the records carry pose commands (`Counts.record_pose_command_numbers` above 0).
fn poseRecordLayoutOf(counts: Counts) robot.PoseRecordLayout {
    const layout: robot.PoseRecordLayout = .{
        .joint_numbers = counts.record_pose_command_numbers,
        .limb_count = counts.limb_count,
    };
    return layout;
}

/// The numbers of a world's pose record for a model of `counts`: the layout's, or none where the records carry no
/// pose commands.
fn poseRecordFloats(counts: Counts) u32 {
    if (counts.record_pose_command_numbers == 0) {
        return 0;
    }
    return poseRecordLayoutOf(counts).liveFloats();
}

/// How many f32 fields a struct of the judgement's has (`robot.RewardWeights`, `robot.SuperMimicScales`: all of
/// theirs; `robot.Termination`: its limits, not its `grace_steps`) - the numbers it takes in `judgement_weights`.
fn f32FieldCount(comptime Weights: type) u32 {
    const info = @typeInfo(Weights).@"struct";
    var count: u32 = 0;
    inline for (info.field_types) |field_type| {
        if (field_type == f32) {
            count += 1;
        }
    }
    return count;
}

/// How many numbers the judgement's weights take (`judgement_weights`).
pub const judgement_number_count: u32 = f32FieldCount(robot.RewardWeights) + f32FieldCount(robot.SuperMimicScales) +
    f32FieldCount(robot.Termination);

pub const ItemKind = enum {
    single,
    coordinates,
    dofs,
    dof_motions,
    actuators,
    actuator_vectors,
    actuator_pairs,
    activations,
    bodies,
    body_vectors,
    body_motions,
    body_forces,
    body_inertias,
    joints,
    joint_vectors,
    joint_pairs,
    joint_impedances,
    geoms,
    geom_vectors,
    sites,
    site_vectors,
    mass_entries,
    chain_entries,
    ancestor_words,
    branch_bodies,
    branches_and_end,
    limited_joints,
    body_dofs,
    limit_candidates,
    floor_slots,
    floor_slot_vectors,
    constraint_rows,
    constraint_row_dofs,
    constraint_row_nonzeros,
    clips,
    clip_coordinates,
    /// The table of lying frames a fallen start draws from (`Counts.lying_frame_total`), an entry each.
    lying_frames,
    actions,
    /// The joints' numbers of an action - a number per actuated dof, the limbs' stiffnesses after them left out: a
    /// pose command's joints (`aimed_pose_commands`).
    action_joint_numbers,
    observations,
    policy_input_numbers,
    clip_reference_numbers,
    clip_reference_body_numbers,
    tracking_error_terms,
    return_gap_terms,
    judgement_numbers,
    model_single,
    joint_box_numbers,
    curriculum_bins,
    state_features,
    record_floats,
    /// A pose ring's record (`pose_records`, `robot.PoseRecordLayout`): a decision's aim as taken, its aim without
    /// its noise, and its limbs' stiffnesses as asked, where a pose student learns from them
    /// (`Counts.record_pose_command_numbers`), or nothing.
    pose_record_floats,
    plan_knot_numbers,
    /// A reference's placement or a blend's trajectory frame (`robot.ReferencePlacement`): its turn's z and w, then
    /// its offset along the floor.
    placement,
    /// A blended reference's bodies (`blend_reference_now`): each body's five vectors - position, rotation, velocity,
    /// angular velocity, lowest point - four numbers each.
    reference_body_vectors,
    /// THE STEP RECORD's (nablamimic's N3b, `Counts.recorded_step_count`): for each recorded physics step, step after
    /// step, its coordinates, its dofs, its action's numbers, the step itself (its rows' count), and its constraint
    /// rows (their flags).
    step_record_coordinates,
    step_record_dofs,
    step_record_actions,
    step_record_steps,
    step_record_rows,
    /// THE STEP RECORD's NEWTON ANSWERS (A5; `Counts.keeps_newton_answers`): for each recorded physics step, a number
    /// a dof, and a number a constraint row - none where the record keeps no answer.
    step_record_answer_dofs,
    step_record_answer_rows,
    /// THE STEP's BACKWARD (nablamimic's N3b; `position_step_backward` and its kin), where the simulator keeps a step
    /// record to take backwards (`Counts.recorded_step_count` above 0), else none: a number a dof; a floor slot's
    /// number and vector; a wrench a dof and a body (torque, then force: `robot.Force`).
    adjoint_dofs,
    adjoint_floor_slots,
    adjoint_floor_slot_vectors,
    adjoint_dof_forces,
    adjoint_body_forces,
    /// A body's placed inertia's cotangent (`robot.Inertia`'s sixteen numbers), where a record is kept.
    adjoint_body_inertias,
    /// A body's motion (`robot.Motion`: angular, then linear), where a record is kept.
    adjoint_body_motions,
    /// A dense square of dofs, row-major (Newton's Hessian), where a record is kept.
    adjoint_dof_squares,
    /// A number a limb (`Counts.limb_count`), where a record is kept.
    adjoint_limbs,
    /// A number of an action (`Counts.action_count`), where a record is kept.
    adjoint_actions,
    /// THE DECISION RECORD's (nablamimic's N3b, `Counts.recorded_decision_count`): for each recorded decision, decision
    /// after decision, a number a dof, a number, a number of the action, and the policy's inputs.
    decision_record_dofs,
    decision_record_numbers,
    decision_record_actions,
    decision_record_inputs,
    /// WHERE A WORLD STOOD before its window was walked back (`keep_window_stood`), where a decision record is kept:
    /// its coordinates, a number a dof, a number of the action.
    stood_coordinates,
    stood_dofs,
    stood_actions,

    /// How many items one copy holds, for a model of `counts`.
    fn itemsPerCopy(item_kind: ItemKind, counts: Counts) u32 {
        return switch (item_kind) {
            .single, .placement => 1,
            .reference_body_vectors => counts.body_count * reference_vector_kinds,
            .coordinates => counts.coordinate_count,
            .dofs, .dof_motions => counts.dof_count,
            .actuators, .actuator_vectors, .actuator_pairs => counts.actuator_count,
            .activations => counts.activation_count,
            .bodies, .body_vectors, .body_motions, .body_forces, .body_inertias => counts.body_count,
            .joints, .joint_vectors, .joint_pairs, .joint_impedances => counts.joint_count,
            .geoms, .geom_vectors => counts.geom_count,
            .sites, .site_vectors => counts.site_count,
            .mass_entries => counts.mass_entry_count,
            .chain_entries => counts.chain_dof_count,
            .ancestor_words => counts.body_count * maskWords(counts.dof_count),
            .branch_bodies => counts.branch_body_count,
            .branches_and_end => counts.branch_count + 1,
            .limited_joints => counts.limited_joint_count,
            .body_dofs => counts.body_count * counts.dof_count,
            .limit_candidates => counts.limit_candidate_count,
            .floor_slots, .floor_slot_vectors => counts.floor_slot_count,
            .constraint_rows => counts.constraint_capacity,
            .constraint_row_dofs => counts.constraint_capacity * counts.dof_count,
            .constraint_row_nonzeros => counts.constraint_capacity * counts.row_nonzero_capacity,
            .clips => counts.clip_count,
            .clip_coordinates => counts.clip_frame_total * counts.coordinate_count,
            .lying_frames => counts.lying_frame_total,
            .actions => counts.action_count,
            .action_joint_numbers => counts.action_count - counts.limb_count,
            // Two halves of robot_track's `local` each: the character's, and the reference's.
            .observations => 2 * localSizeOf(counts),
            // The policy's inputs (`policy_inputs`): the goal's features, the root target's slots, the state's.
            .policy_input_numbers => policyInputCountOf(counts),
            // One record of the learner's ring (`record_rows`): the character's half of an observation, the action,
            // the reference's clock - its playhead, its placement, its blend - and the root's world pose.
            .record_floats => localSizeOf(counts) + counts.action_count + record_clock_numbers +
                @as(u32, pose_numbers),
            // One record of the learner's pose ring, where a pose student learns from it (`record_rows`): the two
            // aims and the limbs' stiffnesses (`robot.PoseRecordLayout`), or nothing.
            .pose_record_floats => poseRecordFloats(counts),
            // A plan: the whole action at each knot, knot after knot.
            .plan_knot_numbers => counts.plan_knot_count * counts.action_count,
            .clip_reference_numbers => counts.reference_feature_frames * localSizeOf(counts),
            .clip_reference_body_numbers => counts.reference_feature_frames * counts.body_count *
                _u32(robot.reference_body_numbers),
            // The judgement's weights: the tracker's reward's, then SuperMimic's (`writeJudgementWeights`).
            .judgement_numbers => judgement_number_count,
            .model_single => 1,
            // Each joint's rotation box: low, then high, four numbers each (`rotationBoxNumbers`).
            .joint_box_numbers => 12 * counts.joint_count,
            // Every clip's curriculum bins (`curriculum_bin_total`): the mixture's running sums, one each.
            .curriculum_bins => counts.curriculum_bin_total,
            // One feature vector of a body state in its root's frame (`robot.localSize`): the policy's normaliser.
            .state_features => @intCast(robot.localSize(counts.body_count)),
            // The tracking error's terms, one number each (`robot.TrackingError`'s fields, in their order).
            .tracking_error_terms => @intCast(@typeInfo(robot.TrackingError).@"struct".field_names.len),
            // A character's gap from home, one number each (`robot.ReturnGap`'s fields, in their order).
            .return_gap_terms => robot.ReturnGap.number_count,
            // The step record's: each recorded physics step's block, step after step.
            .step_record_coordinates => counts.recorded_step_count * counts.coordinate_count,
            .step_record_dofs => counts.recorded_step_count * counts.dof_count,
            .step_record_actions => counts.recorded_step_count * counts.action_count,
            .step_record_steps => counts.recorded_step_count,
            .step_record_rows => counts.recorded_step_count * counts.constraint_capacity,
            // Newton's answers, where the record keeps them (A5).
            .step_record_answer_dofs => if (counts.keeps_newton_answers != 0)
                counts.recorded_step_count * counts.dof_count
            else
                0,
            .step_record_answer_rows => if (counts.keeps_newton_answers != 0)
                counts.recorded_step_count * counts.constraint_capacity
            else
                0,
            // The step's backward: a dof's, a floor slot's and a body's, where there is a record to take backwards.
            .adjoint_dofs, .adjoint_dof_forces => if (counts.recorded_step_count > 0) counts.dof_count else 0,
            .adjoint_dof_squares => if (counts.recorded_step_count > 0) counts.dof_count * counts.dof_count else 0,
            .adjoint_limbs => if (counts.recorded_step_count > 0) counts.limb_count else 0,
            .adjoint_actions => if (counts.recorded_step_count > 0) counts.action_count else 0,
            // The decision record's: each recorded decision's block, decision after decision.
            .decision_record_dofs => counts.recorded_decision_count * counts.dof_count,
            .decision_record_numbers => counts.recorded_decision_count,
            .decision_record_actions => counts.recorded_decision_count * counts.action_count,
            .decision_record_inputs => counts.recorded_decision_count * policyInputCountOf(counts),
            // Where a world stood: one copy of each, where a decision record is kept.
            .stood_coordinates => if (counts.recorded_decision_count > 0) counts.coordinate_count else 0,
            .stood_dofs => if (counts.recorded_decision_count > 0) counts.dof_count else 0,
            .stood_actions => if (counts.recorded_decision_count > 0) counts.action_count else 0,
            .adjoint_floor_slots, .adjoint_floor_slot_vectors => if (counts.recorded_step_count > 0)
                counts.floor_slot_count
            else
                0,
            .adjoint_body_forces, .adjoint_body_inertias, .adjoint_body_motions => if (counts.recorded_step_count > 0)
                counts.body_count
            else
                0,
        };
    }

    /// The numbers in one item.
    fn numbersPerItem(item_kind: ItemKind) u32 {
        return switch (item_kind) {
            .single,
            .coordinates,
            .dofs,
            .actuators,
            .activations,
            .bodies,
            .joints,
            .geoms,
            .sites,
            .mass_entries,
            .chain_entries,
            .ancestor_words,
            .branch_bodies,
            .branches_and_end,
            .body_dofs,
            .limited_joints,
            .limit_candidates,
            .floor_slots,
            .constraint_rows,
            .constraint_row_dofs,
            .constraint_row_nonzeros,
            .clips,
            .clip_coordinates,
            .lying_frames,
            .actions,
            .action_joint_numbers,
            .observations,
            .policy_input_numbers,
            .clip_reference_numbers,
            .clip_reference_body_numbers,
            .tracking_error_terms,
            .return_gap_terms,
            .judgement_numbers,
            .model_single,
            .joint_box_numbers,
            .curriculum_bins,
            .state_features,
            .record_floats,
            .pose_record_floats,
            .plan_knot_numbers,
            .step_record_coordinates,
            .step_record_dofs,
            .step_record_actions,
            .step_record_steps,
            .step_record_rows,
            .step_record_answer_dofs,
            .step_record_answer_rows,
            .adjoint_dofs,
            .adjoint_floor_slots,
            .adjoint_dof_squares,
            .adjoint_limbs,
            .adjoint_actions,
            .decision_record_dofs,
            .decision_record_numbers,
            .decision_record_actions,
            .decision_record_inputs,
            .stood_coordinates,
            .stood_dofs,
            .stood_actions,
            => 1,
            .joint_pairs, .actuator_pairs => 2,
            .body_vectors, .joint_vectors, .geom_vectors, .site_vectors, .actuator_vectors, .floor_slot_vectors => 4,
            .adjoint_floor_slot_vectors => 4,
            .adjoint_dof_forces, .adjoint_body_forces, .adjoint_body_motions => 8,
            .placement => robot.ReferencePlacement.numbers,
            .reference_body_vectors => 4,
            .joint_impedances => 5,
            .dof_motions, .body_motions, .body_forces => 8,
            .body_inertias, .adjoint_body_inertias => 16,
        };
    }

    /// The numbers one copy holds: its items times their width.
    fn numbersPerCopy(item_kind: ItemKind, counts: Counts) u32 {
        return item_kind.itemsPerCopy(counts) * item_kind.numbersPerItem();
    }
};

// ==================================================================================================================
// WHERE AN ARRAY LIVES
// ==================================================================================================================
//
// One array's place in its arena - per world, or one model table - with the accessors the kernels read and write it
// through.

/// Refuse, at compile time, an accessor named `accessor` that moves items of `numbers_per_item` numbers on an array
/// whose items are another width - a vector read of a table of scalars, a scalar read of a table of vectors.
fn requireItemWidth(
    comptime item_kind: ItemKind,
    comptime numbers_per_item: u32,
    comptime accessor: []const u8,
) void {
    const widths_match: bool = item_kind.numbersPerItem() == numbers_per_item;
    if (!widths_match) {
        @compileError(std.fmt.comptimePrint("{s}: an item of `{s}` is {d} numbers, not {d}", .{
            accessor,
            @tagName(item_kind),
            item_kind.numbersPerItem(),
            numbers_per_item,
        }));
    }
}

/// Refuse, at compile time, an accessor named `accessor` that reads floats from an arena of words.
fn requireFloats(comptime arena: Arena, comptime accessor: []const u8) void {
    const holds_floats: bool = ArenaElement(arena) == f32;
    if (!holds_floats) {
        @compileError(accessor ++ ": the `" ++ @tagName(arena) ++ "` arena holds words, not floats");
    }
}

/// WHERE ONE PER-WORLD ARRAY LIVES: in arena `arena`, one copy per world, each copy made of `elements`. Its OFFSET is
/// where world 0's copy begins, its STRIDE the distance from one world's copy to the next (a multiple of four), its
/// COUNT how many of each copy's numbers are live - the rest of the stride is padding. The arena and the kind of item
/// are part of the TYPE: the accessors reach this array's own arena alone, and know an item's width at compile time.
/// Sixteen bytes, so a layout of them sits in a uniform as written.
pub fn WorldArray(comptime arena: Arena, comptime kind_of_item: ItemKind) type {
    return extern struct {
        offset: u32 = 0,
        stride: u32 = 0,
        count: u32 = 0,
        _padding: u32 = 0,

        const Array = @This();
        const Element: type = ArenaElement(arena);

        /// The arena the array lives in, and what one item of it is.
        pub const home: Arena = arena;
        pub const item_kind: ItemKind = kind_of_item;
        /// One copy per world (`placeArrays`).
        pub const per_world: bool = true;

        /// The arena index of item `item` of world `world` - the item's first number, world-major (this file's head).
        pub fn at(array: Array, world: u32, item: u32) u32 {
            const numbers_per_item: u32 = comptime item_kind.numbersPerItem();
            return array.offset + world * array.stride + item * numbers_per_item;
        }

        /// Item `item` of world `world`, one number.
        pub fn load(array: Array, world: u32, item: u32) Element {
            comptime requireItemWidth(item_kind, 1, "load");
            return loadNumber(arena, array.at(world, item));
        }

        /// Item `item` of world `world` set to `value`, one number.
        pub fn store(array: Array, world: u32, item: u32, value: Element) void {
            comptime requireItemWidth(item_kind, 1, "store");
            storeNumber(arena, array.at(world, item), value);
        }

        /// Every item of world `world`, from `values` - one world's block, as a host or a test holds it.
        pub fn storeAll(array: Array, world: u32, values: []const Element) void {
            for (values, 0..) |value, item| {
                array.store(world, @intCast(item), value);
            }
        }

        /// Every item of world `world`, into `out` - one world's block, as a host or a test holds it.
        pub fn loadAll(array: Array, world: u32, out: []Element) void {
            for (out, 0..) |*value, item| {
                value.* = array.load(world, @intCast(item));
            }
        }

        /// Items `first` to `first + 2` of world `world` - three consecutive numbers of an array of single numbers,
        /// such as a free joint's three position coordinates or a ball joint's three rates - as a vector, its fourth
        /// lane zero (as `zm.vec` makes one).
        pub fn loadVector3(array: Array, world: u32, first: u32) Vec {
            comptime requireFloats(arena, "loadVector3");
            comptime requireItemWidth(item_kind, 1, "loadVector3");
            const x: f32 = array.load(world, first);
            const y: f32 = array.load(world, first + 1);
            const z: f32 = array.load(world, first + 2);
            return vec(x, y, z);
        }

        /// Items `first` to `first + 2` of world `world` set to `vector`'s first three lanes.
        pub fn storeVector3(array: Array, world: u32, first: u32, vector: Vec) void {
            comptime requireFloats(arena, "storeVector3");
            comptime requireItemWidth(item_kind, 1, "storeVector3");
            array.store(world, first, vector[0]);
            array.store(world, first + 1, vector[1]);
            array.store(world, first + 2, vector[2]);
        }

        /// Items `first` to `first + 3` of world `world` - four consecutive numbers of an array of single numbers, a
        /// free or a ball joint's quaternion among its coordinates - as a quaternion.
        pub fn loadQuaternion(array: Array, world: u32, first: u32) robot.Quat {
            comptime requireFloats(arena, "loadQuaternion");
            comptime requireItemWidth(item_kind, 1, "loadQuaternion");
            const quaternion: robot.Quat = .{
                array.load(world, first),
                array.load(world, first + 1),
                array.load(world, first + 2),
                array.load(world, first + 3),
            };
            return quaternion;
        }

        /// Items `first` to `first + 3` of world `world` set to `quaternion`.
        pub fn storeQuaternion(
            array: Array,
            world: u32,
            first: u32,
            quaternion: robot.Quat,
        ) void {
            comptime requireFloats(arena, "storeQuaternion");
            comptime requireItemWidth(item_kind, 1, "storeQuaternion");
            inline for (0..4) |component| {
                array.store(world, first + @as(u32, component), quaternion[component]);
            }
        }

        /// Item `item` of world `world`, a vector of four floats - a position, a quaternion.
        pub fn loadVec(array: Array, world: u32, item: u32) Vec {
            comptime requireFloats(arena, "loadVec");
            comptime requireItemWidth(item_kind, 4, "loadVec");
            return loadVector(arena, array.at(world, item));
        }

        /// Item `item` of world `world` set to `vector`, four floats.
        pub fn storeVec(array: Array, world: u32, item: u32, vector: Vec) void {
            comptime requireFloats(arena, "storeVec");
            comptime requireItemWidth(item_kind, 4, "storeVec");
            storeVector(arena, array.at(world, item), vector);
        }

        /// Item `item` of world `world` as robot.zig's spatial inertia: `diag`, `off`, `h`, a vector each, then the
        /// mass.
        pub fn loadInertia(array: Array, world: u32, item: u32) robot.Inertia {
            comptime requireFloats(arena, "loadInertia");
            comptime requireItemWidth(item_kind, 16, "loadInertia");
            const first: u32 = array.at(world, item);
            const inertia: robot.Inertia = .{
                .diag = loadVector(arena, first),
                .off = loadVector(arena, first + 4),
                .h = loadVector(arena, first + 8),
                .mass = loadNumber(arena, first + 12),
            };
            return inertia;
        }

        /// Item `item` of world `world` set to `inertia`: sixteen floats, the mass's row padded with zeros, so the item
        /// holds nothing stale for a reader of whole items.
        pub fn storeInertia(
            array: Array,
            world: u32,
            item: u32,
            inertia: robot.Inertia,
        ) void {
            comptime requireFloats(arena, "storeInertia");
            comptime requireItemWidth(item_kind, 16, "storeInertia");
            const first: u32 = array.at(world, item);
            const mass_row: Vec = .{ inertia.mass, 0, 0, 0 };
            storeVector(arena, first, inertia.diag);
            storeVector(arena, first + 4, inertia.off);
            storeVector(arena, first + 8, inertia.h);
            storeVector(arena, first + 12, mass_row);
        }

        /// Item `item` of world `world` as a spatial motion (or force): angular, then linear, four floats each.
        pub fn loadMotion(array: Array, world: u32, item: u32) robot.Motion {
            comptime requireFloats(arena, "loadMotion");
            comptime requireItemWidth(item_kind, 8, "loadMotion");
            const first: u32 = array.at(world, item);
            const motion: robot.Motion = .{ .ang = loadVector(arena, first), .lin = loadVector(arena, first + 4) };
            return motion;
        }

        /// Item `item` of world `world` set to `motion`, angular then linear.
        pub fn storeMotion(
            array: Array,
            world: u32,
            item: u32,
            motion: robot.Motion,
        ) void {
            comptime requireFloats(arena, "storeMotion");
            comptime requireItemWidth(item_kind, 8, "storeMotion");
            const first: u32 = array.at(world, item);
            storeVector(arena, first, motion.ang);
            storeVector(arena, first + 4, motion.lin);
        }

        /// Item `item` of world `world` as a spatial force: its torque from the first four floats, its force from the
        /// next four.
        pub fn loadForce(array: Array, world: u32, item: u32) robot.Force {
            comptime requireFloats(arena, "loadForce");
            comptime requireItemWidth(item_kind, 8, "loadForce");
            const first: u32 = array.at(world, item);
            const force: robot.Force = .{ .ang = loadVector(arena, first), .lin = loadVector(arena, first + 4) };
            return force;
        }

        /// Item `item` of world `world` set to the spatial force `force`, eight floats.
        pub fn storeForce(array: Array, world: u32, item: u32, force: robot.Force) void {
            comptime requireFloats(arena, "storeForce");
            comptime requireItemWidth(item_kind, 8, "storeForce");
            const first: u32 = array.at(world, item);
            storeVector(arena, first, force.ang);
            storeVector(arena, first + 4, force.lin);
        }
    };
}

/// WHERE ONE MODEL TABLE LIVES: in arena `arena`, a single copy shared by every world, made of `elements` - the same
/// sixteen bytes as a per-world array (`WorldArray`), its stride the copy's padded length. Besides the kernels'
/// accessors, three for the host, which packs the model into an IMAGE of the arena - a host array laid out as the
/// arena is (`pack`) - and reads one back (the tests).
pub fn ModelTable(comptime arena: Arena, comptime kind_of_item: ItemKind) type {
    return extern struct {
        offset: u32 = 0,
        stride: u32 = 0,
        count: u32 = 0,
        _padding: u32 = 0,

        const Table = @This();
        const Element: type = ArenaElement(arena);

        /// The arena the table lives in, and what one item of it is.
        pub const home: Arena = arena;
        pub const item_kind: ItemKind = kind_of_item;
        /// One copy, shared by every world (`placeArrays`).
        pub const per_world: bool = false;

        /// The arena index of item `item` - its first number.
        pub fn at(table: Table, item: u32) u32 {
            const numbers_per_item: u32 = comptime item_kind.numbersPerItem();
            return table.offset + item * numbers_per_item;
        }

        /// Item `item`, one number.
        pub fn load(table: Table, item: u32) Element {
            comptime requireItemWidth(item_kind, 1, "load");
            return loadNumber(arena, table.at(item));
        }

        /// Item `item` as a pair - a range: its two numbers.
        pub fn loadPair(table: Table, item: u32) [2]Element {
            comptime requireItemWidth(item_kind, 2, "loadPair");
            const first: u32 = table.at(item);
            const pair: [2]Element = .{ loadNumber(arena, first), loadNumber(arena, first + 1) };
            return pair;
        }

        /// Item `item`, a vector of four floats.
        pub fn loadVec(table: Table, item: u32) Vec {
            comptime requireFloats(arena, "loadVec");
            comptime requireItemWidth(item_kind, 4, "loadVec");
            return loadVector(arena, table.at(item));
        }

        /// Item `item` as robot.zig's spatial inertia: `diag`, `off` and `h`, a vector each, then the mass.
        pub fn loadInertia(table: Table, item: u32) robot.Inertia {
            comptime requireFloats(arena, "loadInertia");
            comptime requireItemWidth(item_kind, 16, "loadInertia");
            const first: u32 = table.at(item);
            const inertia: robot.Inertia = .{
                .diag = loadVector(arena, first),
                .off = loadVector(arena, first + 4),
                .h = loadVector(arena, first + 8),
                .mass = loadNumber(arena, first + 12),
            };
            return inertia;
        }

        /// HOST SIDE: the table's live numbers within `image`, an image of its arena.
        pub fn within(table: Table, image: []const Element) []const Element {
            return image[table.offset..][0..table.count];
        }

        /// HOST SIDE: a table of one number per item, `values`, written into its place in `image` - as many values as
        /// the table has items, or `@memcpy` refuses.
        pub fn fill(table: Table, image: []Element, values: []const Element) void {
            comptime requireItemWidth(item_kind, 1, "fill");
            @memcpy(image[table.offset..][0..table.count], values);
        }

        /// HOST SIDE: a table of vectors written into its place in `image`, four floats each.
        pub fn fillVectors(table: Table, image: []f32, vectors: []const Vec) void {
            comptime requireFloats(arena, "fillVectors");
            comptime requireItemWidth(item_kind, 4, "fillVectors");
            for (vectors, 0..) |vector, item| {
                const first: u32 = table.at(@intCast(item));
                image[first..][0..4].* = vector;
            }
        }
    };
}

/// WHERE ONE SHARED ARRAY LIVES: in arena `arena`, a single copy for every world, made of `elements` - a model table's
/// sixteen bytes and shape (`ModelTable`), but STATE: the kernels write it as well as read it. What the worlds keep
/// together rather than each for itself - the start curriculum's bins (`HostWindowLayout`).
pub fn SharedArray(comptime arena: Arena, comptime kind_of_item: ItemKind) type {
    return extern struct {
        offset: u32 = 0,
        stride: u32 = 0,
        count: u32 = 0,
        _padding: u32 = 0,

        const Shared = @This();
        const Element: type = ArenaElement(arena);

        /// The arena the array lives in, and what one item of it is.
        pub const home: Arena = arena;
        pub const item_kind: ItemKind = kind_of_item;
        /// One copy, shared by every world (`placeArrays`).
        pub const per_world: bool = false;

        /// The arena index of item `item` - its first number.
        pub fn at(shared: Shared, item: u32) u32 {
            const numbers_per_item: u32 = comptime item_kind.numbersPerItem();
            return shared.offset + item * numbers_per_item;
        }

        /// Item `item`, one number.
        pub fn load(shared: Shared, item: u32) Element {
            comptime requireItemWidth(item_kind, 1, "load");
            return loadNumber(arena, shared.at(item));
        }

        /// Item `item` set to `value`, one number.
        pub fn store(shared: Shared, item: u32, value: Element) void {
            comptime requireItemWidth(item_kind, 1, "store");
            storeNumber(arena, shared.at(item), value);
        }
    };
}

// ==================================================================================================================
// THE LAYOUT
// ==================================================================================================================
//
// Every array of every arena, by name - one struct per arena - and `layoutFor`, which places them for a model's
// counts, on the host, once per model.

pub const WorldStateLayout = extern struct {
    /// MuJoCo's name: `qpos`.
    joint_positions: WorldArray(.world_f, .coordinates) = .{},
    /// MuJoCo's name: `qvel`.
    joint_velocities: WorldArray(.world_f, .dofs) = .{},
    /// MuJoCo's name: `qacc`.
    joint_accelerations: WorldArray(.world_f, .dofs) = .{},
    /// The last step's answer, the warm start Newton may begin from - saved by every step (`newtonStore`), zero at a
    /// world's start, as a new `robot.Data` holds it. MuJoCo's name: `qacc_warmstart`.
    warmstart_accelerations: WorldArray(.world_f, .dofs) = .{},
    /// Each dof's velocity change over the step, for a model with damping: first the right-hand side `dt (M a)`, then -
    /// solved with the damped factor `M + dt D` - the change itself. robot.zig's `implicit_rhs`.
    velocity_changes: WorldArray(.world_f, .dofs) = .{},
    /// The damped matrix `M + dt D`, factored - kept apart from `mass_factor`, so M's own factor stays as it is.
    /// robot.zig refactors M after its damped solve to restore it (`dampedVelocityStep`); separate arrays make that
    /// unnecessary. MJW keeps its integration matrix apart likewise.
    damped_mass_factor: WorldArray(.world_f, .mass_entries) = .{},
    /// The damped factor's inverse pivots.
    damped_mass_factor_inverse_diagonal: WorldArray(.world_f, .dofs) = .{},
    /// MuJoCo's name: `qacc_smooth`.
    smooth_joint_accelerations: WorldArray(.world_f, .dofs) = .{},
    /// MuJoCo's name: `qfrc_applied`.
    applied_joint_forces: WorldArray(.world_f, .dofs) = .{},
    /// THE SERVO's TARGET (`StepOptions.servo`), set by the host each decision: the pose it pulls toward, a coordinate
    /// each, and - toward motion - each dof's velocity at it.
    servo_targets: WorldArray(.world_f, .coordinates) = .{},
    servo_target_velocities: WorldArray(.world_f, .dofs) = .{},
    /// What the servo computes on its way to its torques: each dof's position error toward the target
    /// (`robot.differentiatePos`), then each dof's wanted acceleration - the root's own six, for a free root, solved
    /// last (`servo_torques`).
    servo_errors: WorldArray(.world_f, .dofs) = .{},
    servo_accelerations: WorldArray(.world_f, .dofs) = .{},
    /// MuJoCo's name: `qfrc_bias`.
    bias_joint_forces: WorldArray(.world_f, .dofs) = .{},
    /// MuJoCo's name: `qfrc_passive`.
    passive_joint_forces: WorldArray(.world_f, .dofs) = .{},
    /// MuJoCo's name: `qfrc_actuator`.
    actuator_joint_forces: WorldArray(.world_f, .dofs) = .{},
    /// MuJoCo's name: `qfrc_smooth`.
    smooth_joint_forces: WorldArray(.world_f, .dofs) = .{},
    /// MuJoCo's name: `ctrl`.
    controls: WorldArray(.world_f, .actuators) = .{},
    /// MuJoCo's name: `act`.
    activations: WorldArray(.world_f, .activations) = .{},
    /// Each activation's rate of change, written by actuation and integrated by the advance.
    /// MuJoCo's name: `act_dot`.
    activation_rates: WorldArray(.world_f, .activations) = .{},
    /// Each actuator's force, in the actuator's own terms, before it reaches the joints.
    /// MuJoCo's name: `actuator_force`.
    actuator_forces: WorldArray(.world_f, .actuators) = .{},
    /// Each actuator's length - for a joint actuator, its joint's coordinate. MuJoCo's name: `actuator_length`.
    actuator_lengths: WorldArray(.world_f, .actuators) = .{},
    /// Each actuator's velocity - for a joint actuator, its joint's rate. MuJoCo's name: `actuator_velocity`.
    actuator_velocities: WorldArray(.world_f, .actuators) = .{},
    /// MuJoCo's name: `xpos`.
    body_positions: WorldArray(.world_f, .body_vectors) = .{},
    /// MuJoCo's name: `xquat`.
    body_orientations: WorldArray(.world_f, .body_vectors) = .{},

    /// MuJoCo's name: `xipos`.
    body_centres_of_mass: WorldArray(.world_f, .body_vectors) = .{},

    /// MJW: `joint_anchors` - each joint's anchor in the world, where kinematics found it.
    /// MuJoCo's name: `xanchor`.
    joint_anchors: WorldArray(.world_f, .joint_vectors) = .{},
    /// MJW: `joint_axes` - each joint's axis in the world.
    /// MuJoCo's name: `xaxis`.
    joint_axes: WorldArray(.world_f, .joint_vectors) = .{},
    /// MuJoCo's name: `subtree_com`.
    subtree_centres_of_mass: WorldArray(.world_f, .body_vectors) = .{},
    /// MuJoCo's name: `cinert`.
    body_inertias: WorldArray(.world_f, .body_inertias) = .{},
    /// MuJoCo's name: `crb`.
    composite_inertias: WorldArray(.world_f, .body_inertias) = .{},
    /// MuJoCo's name: `cvel`.
    body_velocities: WorldArray(.world_f, .body_motions) = .{},
    /// MuJoCo's name: `cacc`.
    body_bias_accelerations: WorldArray(.world_f, .body_motions) = .{},
    /// MuJoCo's name: `cfrc_int`.
    subtree_bias_forces: WorldArray(.world_f, .body_forces) = .{},
    /// MuJoCo's name: `cdof`.
    dof_axes: WorldArray(.world_f, .dof_motions) = .{},
    /// MuJoCo's name: `cdof_dot`.
    dof_axis_rates: WorldArray(.world_f, .dof_motions) = .{},
    /// MuJoCo's name: `geom_xpos`.
    geom_positions: WorldArray(.world_f, .geom_vectors) = .{},
    /// Each geom's orientation in the world, a quaternion as robot.zig keeps orientations (MJW: `geom_xmat`).
    /// MuJoCo's name: `geom_xquat`.
    geom_orientations: WorldArray(.world_f, .geom_vectors) = .{},
    /// THE FLOOR'S CONTACTS, one slot each (`Counts.floor_slot_count`): a filled slot's contact - where it is (halfway
    /// between the surfaces), how far apart the surfaces are, and its frame's two tangents (`robot.contactFrame`).
    floor_slot_positions: WorldArray(.world_f, .floor_slot_vectors) = .{},
    floor_slot_distances: WorldArray(.world_f, .floor_slots) = .{},
    floor_slot_first_tangents: WorldArray(.world_f, .floor_slot_vectors) = .{},
    floor_slot_second_tangents: WorldArray(.world_f, .floor_slot_vectors) = .{},
    /// MJW: `site_positions` - each site's position in the world.
    /// MuJoCo's name: `site_xpos`.
    site_positions: WorldArray(.world_f, .site_vectors) = .{},
    /// Each site's orientation in the world, a quaternion (robot.zig's `site_xrot`; MJW: `site_xmat`).
    /// MuJoCo's name: `site_xquat`.
    site_orientations: WorldArray(.world_f, .site_vectors) = .{},

    /// MuJoCo's name: `qM`.
    mass_matrix: WorldArray(.world_f, .mass_entries) = .{},
    /// MuJoCo's name: `qLD`.
    mass_factor: WorldArray(.world_f, .mass_entries) = .{},
    /// MuJoCo's name: `qLDiagInv`.
    mass_factor_inverse_diagonal: WorldArray(.world_f, .dofs) = .{},
    /// The joint forces the constraint rows exert, J^T f - what the solver's forces do to the mechanism. MuJoCo's name:
    /// `qfrc_constraint`.
    constraint_joint_forces: WorldArray(.world_f, .dofs) = .{},
    /// THE TRACKING TASK's ACTION each world was given: a number per dof but the free root's, in [-1, 1] as a squashed
    /// policy gives it.
    actions: WorldArray(.world_f, .actions) = .{},
    /// The action each world's servo is driven by: the filter's state, moved toward `actions` before each physics step
    /// (`filter_actions`), zero at a reset - `reference_targets` scales it and adds it to the reference.
    applied_actions: WorldArray(.world_f, .actions) = .{},
    /// EACH WORLD's DECISION AS A POSE COMMAND, its joints' numbers (`aim_pose_commands`): what a world commanded by
    /// pose is given to aim where this world's servo aims through the decision - each joint's pose command of its
    /// target on the decision's last physics step (`robot.poseCommandOf`), where a pose world's ramp arrives. A
    /// tracker's action re-expressed; a world commanded by pose, its own command as its ranges hold it. The limbs'
    /// stiffnesses need no re-expression: every world's pass through the same filter, so a decision's are its given
    /// action's own (`actions`).
    aimed_pose_commands: WorldArray(.world_f, .action_joint_numbers) = .{},
    /// EACH WORLD's DECISION WITHOUT ITS EXPLORATION's NOISE, AS A POSE COMMAND, its joints' numbers
    /// (`aim_pose_commands`, from `clean_actions`): where the decision would have aimed had its choice been given as
    /// the policy made it - the label a pose student learns (`robot.PoseRecordLayout`). `aimed_pose_commands` to the
    /// bit for a world that explored nothing. Written where the records carry pose commands.
    clean_pose_commands: WorldArray(.world_f, .action_joint_numbers) = .{},
    /// EACH BODY's LOWEST POINT (world z) of its collision shapes (`robot.bodyLowestPoints`), `robot.no_shape_height`
    /// for a body without one and for the world - which body touches the floor, for the judgement's unexpected
    /// contact. Written at a decision's end (`body_lowest_points`).
    body_lowest_points: WorldArray(.world_f, .bodies) = .{},
    /// WHAT EACH WORLD's POLICY SEES (robot_track's `observe`): the character, then the reference it is chasing, each
    /// in the root's frame as robot_track's `local` lays it out - written once a decision by `observe_program`.
    observations: WorldArray(.world_f, .observations) = .{},
    /// THE POLICY's ROW for each world (`policy_inputs`), in the order the policy's first layer reads it: the goal -
    /// the reference a decision ahead, then the root target's slots - then the state, the features in their root's
    /// frame and normalised. One block, world after world, so a single copy hands every world's row to the learning
    /// kit.
    policy_inputs: WorldArray(.world_f, .policy_input_numbers) = .{},
    /// EACH WORLD's RECORD for the learner's ring (`record_rows`), as the learning kit lays a record out: the
    /// character's raw features, the action it took, its reference's clock, its root's world pose. A world's block
    /// is the record's length in the ring (zn_mlp's `latRecordWidth`: the live floats padded to four), so a single
    /// copy hands every world's record to the ring.
    records: WorldArray(.world_f, .record_floats) = .{},
    /// EACH WORLD's RECORD for the learner's POSE RING, where a pose student learns from it (`record_rows`,
    /// `Counts.record_pose_command_numbers`): the decision's aim as it was taken, its aim without its noise, and its
    /// limbs' stiffnesses as asked (`robot.PoseRecordLayout`) - a block of zn_mlp's `latPoseRecordWidth`, copied into
    /// the pose ring at the record's index.
    pose_records: WorldArray(.world_f, .pose_record_floats) = .{},
    /// A CANDIDATE's SCORE over its lookahead (`score_candidates`): its SuperMimic rewards discounted from the
    /// lookahead's first decision, less the cost of losing its reference if it did - and the discount its next
    /// decision's reward will take.
    candidate_scores: WorldArray(.world_f, .single) = .{},
    /// A WORLD's PLAN (`follow_plans`): its whole action at each knot, knot after knot - the host's to write: a
    /// candidate's drawn plan, a planner's winning one.
    plan_knots: WorldArray(.world_f, .plan_knot_numbers) = .{},
    /// THE OFFSET A WORLD's PLAN ADDED to its choice at this decision, around the policy (`addPlanOffset`): what a
    /// following planner's flow would have had to add - teacher 2's example (`robot_track_resident.FlowExamples`).
    plan_offsets: WorldArray(.world_f, .actions) = .{},
    candidate_discount_powers: WorldArray(.world_f, .single) = .{},
    /// A CANDIDATE's RETURN POTENTIAL at its last scored decision (`score_candidates`, `robot.ReturnPotential`): the
    /// potential the next decision's shaping is taken from.
    candidate_potentials: WorldArray(.world_f, .single) = .{},
    /// EACH WORLD's TRACKING ERROR at a decision's end (`judge_tracking`): `robot.TrackingError`'s terms, in order.
    tracking_errors: WorldArray(.world_f, .tracking_error_terms) = .{},
    /// EACH WORLD's GAP FROM HOME at a decision's end (`judge_tracking`): `robot.ReturnGap`'s numbers, in order - the
    /// floor left to walk, the bearing and the heading left to turn, the head height left to rise. What the return's
    /// potential is taken from (`score_candidates`), and what the planners' characters are ranked by (the host's
    /// `choosePlanners`).
    return_gaps: WorldArray(.world_f, .return_gap_terms) = .{},
    /// EACH WORLD's TRACKING ERROR FROM HOME at a decision's end (`judge_tracking`): for a world that follows a way,
    /// its error against the reference it left (`home_clip`, `home_origin`, ...); for every other world, a copy of
    /// `tracking_errors`. What the episode's rule is judged on (`judge_rewards`, `judge_episode`): a world on a way
    /// has its reference back only when it is back within the limits of home, however well it follows the way.
    home_tracking_errors: WorldArray(.world_f, .tracking_error_terms) = .{},
    /// HOME's PLAYHEAD SPEED AND PLACEMENT, beside `home_origin` and `home_steps`: the rest of a world's home clock
    /// while it follows a way (`begin_ways`). Home never blends: a way begins only outside a blend.
    home_speed: WorldArray(.world_f, .single) = .{},
    home_placement: WorldArray(.world_f, .placement) = .{},
    /// THE HOST's WAY ORDER's NUMBERS for a world (`WayOrder`, `begin_ways`), beside `way_command`, `way_clip` and
    /// `way_frame`: the speed the way plays at, and the frame of the floor it is placed on, as a placement's four
    /// numbers (`robot.ReferencePlacement.ofFloorPose`).
    way_speed: WorldArray(.world_f, .single) = .{},
    way_trajectory: WorldArray(.world_f, .placement) = .{},
    /// Each world's tracker reward at a decision's end (`judge_rewards`: `robot.reward` of its tracking error).
    rewards: WorldArray(.world_f, .single) = .{},
    /// Each world's SuperMimic tracking reward at a decision's end (`judge_rewards`: `robot.superMimicTrackingOver`'s
    /// total) - its action rate and joint-limit terms not yet in it.
    super_mimic_tracking: WorldArray(.world_f, .single) = .{},
    /// The speed each world's reference plays at (`robot.ReferencePlayhead.speed`, drawn at each reset), and the phase
    /// of its clip time, the share of the way from `world_frame` to the next frame (`robot.ClipTime`).
    reference_speed: WorldArray(.world_f, .single) = .{},
    reference_phase: WorldArray(.world_f, .single) = .{},
    /// EACH WORLD's REFERENCE PLACEMENT (`robot.ReferencePlacement`, its four numbers): where its motion's clip is
    /// placed in the world - none from a start, the trajectory frame a blend ended on after one. And through a blend
    /// (`robot.ReferenceBlend`, `blend_steps`), the blend's trajectory frame in the world and the speed of the motion
    /// it leaves.
    reference_placement: WorldArray(.world_f, .placement) = .{},
    blend_trajectory: WorldArray(.world_f, .placement) = .{},
    blend_leaving_speed: WorldArray(.world_f, .single) = .{},
    /// THE BLENDED REFERENCE's BODIES of a world through a blend, where it stands and a decision ahead - the policy's
    /// goal (`blend_reference_now`, `blend_reference_ahead`): each body's five vectors, which every reader through a
    /// blend takes (`DeviceReference`) - the blend's walk computed once, in a kernel of its own.
    blended_reference_now: WorldArray(.world_f, .reference_body_vectors) = .{},
    blended_reference_ahead: WorldArray(.world_f, .reference_body_vectors) = .{},
    /// EACH WORLD's TROUBLE at a decision's end: its bodies' mean squared distance from the re-anchored reference
    /// (`judge_rewards`: `robot.SuperMimicTracking.body_position_error`, m^2), which the next decision's exploration
    /// grows with (`explore_actions`, `robot.troubleShare`). Zero at a start (`begin_reset`).
    trouble_errors: WorldArray(.world_f, .single) = .{},
    /// Whether the termination rule fires on each world's tracking error at a decision's end (`robot.terminated`, 1 or
    /// 0) - before the episode's grace and aftermath weigh it.
    termination_rule: WorldArray(.world_f, .single) = .{},
    /// HOW FAR TOWARD LOSING ITS REFERENCE each world is at a decision's end (`robot.lossFraction`: 1 where the
    /// termination rule fires), and at the decision's before - its rise, which the teacher's choice of planners
    /// projects (`robot.projectedHazard`).
    loss_fraction: WorldArray(.world_f, .single) = .{},
    previous_loss_fraction: WorldArray(.world_f, .single) = .{},
    /// Each world's previous decision's action, for SuperMimic's action rate - zero at an episode's start.
    previous_actions: WorldArray(.world_f, .actions) = .{},
    /// EACH WORLD's ACTION BEFORE ITS DECISION, IN A TRACKER's FORM (the `tracker_actions` kernel, with the policy's
    /// inputs): the action given at the decision before as the policy reads it - offsets on the reference. A
    /// tracker's world, its `actions`; a world commanded by pose, the offsets that aim where its command aims.
    tracker_actions: WorldArray(.world_f, .actions) = .{},
    /// THAT ACTION BEFORE AS THE POLICY READS IT (the `tracker_actions` kernel): `tracker_actions`, a world commanded
    /// by pose's joints' numbers each held inside the bound of the trackers' own actions
    /// (`StepOptions.lane_action_hold`, `robot.heldActionBefore`). The kit's rows take these; the decision filter
    /// and the records keep the true ones.
    policy_actions_before: WorldArray(.world_f, .actions) = .{},
    /// THE POLICY's CHOICE AT THIS DECISION, explored (`explore_actions`): what the action filter blends into the
    /// action given at the previous decision (`filter_decision`), the blend becoming `actions`.
    chosen_actions: WorldArray(.world_f, .actions) = .{},
    /// THE CHOICE BEFORE ITS EXPLORATION's NOISE (`explore_actions`), and THE ACTION IT WOULD HAVE BEEN GIVEN AS
    /// (`filter_decision`: the same filter, from the same action before) - the decision the policy meant, beside the
    /// one it took. Equal to `chosen_actions` and `actions`, to the bit, for a world that explored nothing; a world
    /// following a whole-action plan holds its plan's action in both (`storePlanAction`). Kept where the records
    /// carry pose commands (`Counts.record_pose_command_numbers`), for the pose record's clean aim and its limbs'
    /// stiffnesses (`robot.PoseRecordLayout`).
    clean_chosen_actions: WorldArray(.world_f, .actions) = .{},
    clean_actions: WorldArray(.world_f, .actions) = .{},
    /// THE FLOW's CORRECTION AT THIS DECISION, from the learner's flow actor (`LatentKit.correctOnRows`): added to the
    /// policy's choice before it is given (`add_flow_corrections`), where `StepOptions.flow_corrections` says this
    /// decision has one.
    flow_corrections: WorldArray(.world_f, .actions) = .{},
    /// EACH WORLD's SUPERMIMIC REWARD at a decision's end, whole: its tracking total and its penalties - the action
    /// rate,
    /// the joints past their limits, the effort's cost - as the CPU fleet's `superMimicReward` sums them.
    super_mimic_rewards: WorldArray(.world_f, .single) = .{},
    /// Each episode's discounted SuperMimic return so far, the discount's power at its next decision, and its rewards'
    /// sum - the fleet's `episode_discounted_returns`, `episode_discount_powers`, `episode_reward_sums`.
    episode_discounted_returns: WorldArray(.world_f, .single) = .{},
    episode_discount_powers: WorldArray(.world_f, .single) = .{},
    episode_reward_sums: WorldArray(.world_f, .single) = .{},
    /// THE SERVO's EFFORT through each world's decision (`robot.EffortSums`, `accumulate_effort`): the energy, and the
    /// torques' squares against the character's weight - zeroed at each decision's start (`begin_decision`).
    effort_energy: WorldArray(.world_f, .single) = .{},
    effort_torque_squares: WorldArray(.world_f, .single) = .{},
    /// THE STEP RECORD (nablamimic's N3b): each recorded physics step of a window, kept for its backward as
    /// robot_track's `DecisionRecord.StepRecord` keeps a CPU fleet's - where the step began (`keep_step_start`): the
    /// world's coordinates and velocities, Newton's warm start, the physics-rate filter's state before it; and what it
    /// aimed at (`keep_step_taken`): the action it applied, the reference a physics step ahead its targets were made on
    /// - and, in `world_u`, its rows' count and which of them pushed. Not the velocity a servo feeds forward, which the
    /// CPU record keeps for a task whose gains feed one: no task on the device does. `Counts.recorded_step_count` steps
    /// a world, step-major; none where the simulator keeps no record. Copied with the rest of a world's state
    /// (`copy_world_state`), as every array is.
    step_record_positions: WorldArray(.world_f, .step_record_coordinates) = .{},
    step_record_velocities: WorldArray(.world_f, .step_record_dofs) = .{},
    step_record_warm_accelerations: WorldArray(.world_f, .step_record_dofs) = .{},
    step_record_applied_before: WorldArray(.world_f, .step_record_actions) = .{},
    step_record_applied: WorldArray(.world_f, .step_record_actions) = .{},
    step_record_reference_poses: WorldArray(.world_f, .step_record_coordinates) = .{},
    /// NEWTON's ANSWER AT EACH RECORDED STEP (robotgpu_plan.md v9's A5; `Counts.keeps_newton_answers`), kept beside the
    /// step's active flags (`keep_step_taken`) and put back by the walk in place of solving again
    /// (`restore_newton_answer`): the accelerations - the answer, and the next step's warm start - and the joint
    /// forces, a number a dof; each row's force, residual and weight, a number a row - all `newtonStore`'s, the last
    /// round's. None where the record keeps no answer.
    step_record_accelerations: WorldArray(.world_f, .step_record_answer_dofs) = .{},
    step_record_joint_forces: WorldArray(.world_f, .step_record_answer_dofs) = .{},
    step_record_row_forces: WorldArray(.world_f, .step_record_answer_rows) = .{},
    step_record_row_residuals: WorldArray(.world_f, .step_record_answer_rows) = .{},
    step_record_row_weights: WorldArray(.world_f, .step_record_answer_rows) = .{},
    /// THE STEP's BACKWARD (nablamimic's N3b), a number a dof each where the simulator keeps a step record
    /// (`adjoint_dofs`): robot.zig's `stepBackward`, section by section (`position_step_backward` and its kin). What it
    /// remakes of the step's end - the step's velocity change and its new velocities, bounded
    /// (`adjoint_velocity_changes`, `adjoint_next_velocities`); the cotangents it is given - the new positions' along
    /// their tangents, and the new velocities', which the positions' step adds into and the bound stops
    /// (`adjoint_next_position_cotangents`, `adjoint_next_velocity_cotangents`); those it gives - the old positions'
    /// and velocities' (`adjoint_position_cotangents`, `adjoint_velocity_cotangents`); and lambda, H^-1 a*-bar, which
    /// the passive forces' reach reads (`adjoint_multipliers`).
    adjoint_velocity_changes: WorldArray(.world_f, .adjoint_dofs) = .{},
    adjoint_next_velocities: WorldArray(.world_f, .adjoint_dofs) = .{},
    adjoint_next_position_cotangents: WorldArray(.world_f, .adjoint_dofs) = .{},
    adjoint_next_velocity_cotangents: WorldArray(.world_f, .adjoint_dofs) = .{},
    adjoint_position_cotangents: WorldArray(.world_f, .adjoint_dofs) = .{},
    adjoint_velocity_cotangents: WorldArray(.world_f, .adjoint_dofs) = .{},
    adjoint_multipliers: WorldArray(.world_f, .adjoint_dofs) = .{},
    /// THE FLOOR's ROWS INTO THE TREE (`contact_rows_backward`, robot.zig's `contactRowsIntoTree`), where the simulator
    /// keeps a step record: what each floor slot's contact was given by its rows - its distance's, its point's and its
    /// frame's two tangents' cotangents; the rows' channel of the velocities' cotangent, a number a dof; each dof
    /// axis's cotangent, a wrench; and the wrench each contact leaves on its body about the frame's origin - what the
    /// tree's geometry backwards carries on to the positions.
    adjoint_contact_distance_bars: WorldArray(.world_f, .adjoint_floor_slots) = .{},
    adjoint_contact_point_bars: WorldArray(.world_f, .adjoint_floor_slot_vectors) = .{},
    adjoint_contact_first_tangent_bars: WorldArray(.world_f, .adjoint_floor_slot_vectors) = .{},
    adjoint_contact_second_tangent_bars: WorldArray(.world_f, .adjoint_floor_slot_vectors) = .{},
    adjoint_channel_velocities: WorldArray(.world_f, .adjoint_dofs) = .{},
    adjoint_axis_cotangents: WorldArray(.world_f, .adjoint_dof_forces) = .{},
    adjoint_body_wrenches: WorldArray(.world_f, .adjoint_body_forces) = .{},
    /// THE TREE's GEOMETRY BACKWARDS (`tree_geometry_backward`, robot.zig's `treeGeometryBackward`), where a record is
    /// kept: each body's placed inertia's cotangent, which it leaves on its body beside its joint's axes'
    /// (`adjoint_axis_cotangents`) and the wrench it holds already (`adjoint_body_wrenches`); and what the tree's
    /// geometry gives the positions, a number a dof - the positions' channel.
    adjoint_inertia_cotangents: WorldArray(.world_f, .adjoint_body_inertias) = .{},
    adjoint_channel_positions: WorldArray(.world_f, .adjoint_dofs) = .{},
    /// THE INVERSE DYNAMICS' TREE BACKWARDS (`inverse_dynamics_backward`, robot.zig's `inverseDynamicsBackward`), where
    /// a record is kept - robot.zig's `TreeAdjointScratch`, a world's: each body's acceleration and Newton-Euler force
    /// in the channel, summed up the tree; the cotangents its sweeps carry - of each body's summed force, its
    /// acceleration and its velocity - and of each dof's axis rate.
    adjoint_tree_accelerations: WorldArray(.world_f, .adjoint_body_motions) = .{},
    adjoint_tree_forces: WorldArray(.world_f, .adjoint_body_forces) = .{},
    adjoint_force_cotangents: WorldArray(.world_f, .adjoint_body_motions) = .{},
    adjoint_acceleration_cotangents: WorldArray(.world_f, .adjoint_body_forces) = .{},
    adjoint_body_velocity_cotangents: WorldArray(.world_f, .adjoint_body_forces) = .{},
    adjoint_axis_rate_cotangents: WorldArray(.world_f, .adjoint_dof_forces) = .{},
    /// THE TWO SOLVES BACKWARDS (`damped_solve_backward`, `newton_backward`), where a record is kept: y, the damped
    /// matrix's solve of h dv-bar; a*-bar, Newton's answer's cotangent; the mass channel's acceleration, a* - dv / h;
    /// and Newton's Hessian at the answer, assembled and factored in place (dense, row-major).
    adjoint_damped_solutions: WorldArray(.world_f, .adjoint_dofs) = .{},
    adjoint_answer_cotangents: WorldArray(.world_f, .adjoint_dofs) = .{},
    adjoint_mass_accelerations: WorldArray(.world_f, .adjoint_dofs) = .{},
    adjoint_hessian: WorldArray(.world_f, .adjoint_dof_squares) = .{},
    /// THE SERVO BACKWARDS (`servo_backward`, robot.zig's `servoTorquesBackward`), where a record is kept: nu = [mu;
    /// tau-bar_j], the root's multipliers solved; M nu; each dof's error's cotangent; and what the servo gives back
    /// besides its reach to the state (the channels): the target pose's cotangent along its tangents, the targets'
    /// velocities', each limb's stiffness's.
    adjoint_servo_multipliers: WorldArray(.world_f, .adjoint_dofs) = .{},
    adjoint_servo_mass_multipliers: WorldArray(.world_f, .adjoint_dofs) = .{},
    adjoint_error_cotangents: WorldArray(.world_f, .adjoint_dofs) = .{},
    adjoint_target_cotangents: WorldArray(.world_f, .adjoint_dofs) = .{},
    adjoint_target_velocity_cotangents: WorldArray(.world_f, .adjoint_dofs) = .{},
    adjoint_stiffness_cotangents: WorldArray(.world_f, .adjoint_limbs) = .{},
    /// THE DECISION BACKWARDS (`decision_step_backward_program`, robot_track's `Fleet.decisionBackward`), where a
    /// record is kept, a number of the action each: the applied action's cotangent - the physics-rate filter's
    /// state - and the given action's, carried through the decision's steps; then what the decision's blend gives
    /// back: the policy's choice's and the action given before's.
    adjoint_applied_cotangents: WorldArray(.world_f, .adjoint_actions) = .{},
    adjoint_given_cotangents: WorldArray(.world_f, .adjoint_actions) = .{},
    adjoint_chosen_cotangents: WorldArray(.world_f, .adjoint_actions) = .{},
    adjoint_given_before_cotangents: WorldArray(.world_f, .adjoint_actions) = .{},
    /// A DECISION END's BODY-STATE COTANGENTS (`tracking_backward`, `soft_termination_backward`; robot.zig's
    /// `BodyStateCotangents`), where a record is kept, each in the world's axes: a body's pose's - its position's
    /// (linear) and its rotation's as a rotation vector (angular) - and its motion's - its frame origin's point
    /// velocity's (linear) and its angular velocity's (angular). `body_states_backward` reads them back through the
    /// tree.
    adjoint_body_state_poses: WorldArray(.world_f, .adjoint_body_forces) = .{},
    adjoint_body_state_motions: WorldArray(.world_f, .adjoint_body_forces) = .{},
    /// THE DECISION RECORD (nablamimic's N3b; `keep_decision_end_program`, robot_track's `keepDecisionEnd`): each
    /// recorded decision's end measured against its reference - SuperMimic's tracking total and its gradient in the
    /// positions, along their tangents, and in the velocities; the soft termination and its gradient alike - at the
    /// window's decision `StepOptions.recorded_decision`.
    decision_record_tracking: WorldArray(.world_f, .decision_record_numbers) = .{},
    decision_record_tracking_positions: WorldArray(.world_f, .decision_record_dofs) = .{},
    decision_record_tracking_velocities: WorldArray(.world_f, .decision_record_dofs) = .{},
    decision_record_termination: WorldArray(.world_f, .decision_record_numbers) = .{},
    decision_record_termination_positions: WorldArray(.world_f, .decision_record_dofs) = .{},
    decision_record_termination_velocities: WorldArray(.world_f, .decision_record_dofs) = .{},
    /// Whether the recorded decision ended its world's episode (`EpisodeFlag.finished`), 1 or 0 - the window's
    /// `ended`: a piece of the window ends there (`keep_episode_end`).
    decision_record_ended: WorldArray(.world_f, .decision_record_numbers) = .{},
    /// THE WINDOW's WEIGHTS (`window_survival`; robot_track_gradient's `Window.backwardPiece`): each decision's
    /// survival in its piece (SuperMimic's equation 1, `robot.survivalOver`), the weight its tracking's gradient takes
    /// - the survival times the discount from the piece's first decision - and its soft termination's, the objective's
    /// gradient in it.
    decision_record_survivals: WorldArray(.world_f, .decision_record_numbers) = .{},
    decision_record_tracking_weights: WorldArray(.world_f, .decision_record_numbers) = .{},
    decision_record_termination_weights: WorldArray(.world_f, .decision_record_numbers) = .{},
    /// THE WINDOW's GRADIENT IN EACH CHOICE (`keep_choice_gradient`; the CPU window's `gradients`): the objective's
    /// gradient in the policy's choice at each recorded decision, the action's numbers each.
    window_choice_gradients: WorldArray(.world_f, .decision_record_actions) = .{},
    /// THE ACTING's ROWS (nablamimic's N4 on the device; the CPU window's `keepChoice`): each recorded decision's
    /// condition - the policy's inputs it acted from (`policy_inputs`) - its policy alone, the choice before its
    /// exploration's noise (`clean_chosen_actions`), its choice (`chosen_actions`), and the action given before it and
    /// at it (`actions`, kept around the decision's giving): what the host's targets and label step read
    /// (`keep_given_before`, `keep_decision_choice`, `keep_decision_condition`).
    decision_record_conditions: WorldArray(.world_f, .decision_record_inputs) = .{},
    decision_record_policy_alone: WorldArray(.world_f, .decision_record_actions) = .{},
    decision_record_chosen: WorldArray(.world_f, .decision_record_actions) = .{},
    decision_record_given_before: WorldArray(.world_f, .decision_record_actions) = .{},
    decision_record_given: WorldArray(.world_f, .decision_record_actions) = .{},
    /// WHERE THE WORLD STOOD before its window was walked back (`keep_window_stood`, `restore_window_stood`; the CPU
    /// window's `stood`): its coordinates, velocities, Newton's warm start and applied action - the walk remakes each
    /// recorded step's start over them.
    stood_positions: WorldArray(.world_f, .stood_coordinates) = .{},
    stood_velocities: WorldArray(.world_f, .stood_dofs) = .{},
    stood_warm_accelerations: WorldArray(.world_f, .stood_dofs) = .{},
    stood_applied_actions: WorldArray(.world_f, .stood_actions) = .{},
};

/// HOW A PLANNING WORLD FOLLOWS ITS PLAN until its next replan (`follow_plans`): set for each planner at each
/// replan, by a draw at the run's following share (O2's beta); cleared by a new episode (`begin_reset`), whose start
/// the plan was not made for, and by a push (`push_worlds`), after which the plan answers states that never come.
/// Every planner takes its plan's action at the replan's own decision - the planner's
/// choice for exactly the state it planned from, so every replan yields a label - and only one that drew to follow
/// keeps taking it after. A decision that takes the plan's action is a LABELLED one: the action is the planner's.
///
///     replan            0      1      2      3      replan
///     first_decision    plan   pi     pi     pi
///     every_decision    plan   plan   plan   plan
pub const PlanFollowing = enum(u32) {
    /// The policy acts at every decision: a world that is no planner, or a planner whose episode began since its
    /// last replan. Zero, as a fresh arena holds it.
    none = 0,
    /// The plan's action at the replan's own decision, the policy's after it.
    first_decision = 1,
    /// The plan's action at every decision until the next replan.
    every_decision = 2,
};

/// WHAT A HOST ASKS OF A WORLD's REFERENCE between two decisions (`begin_ways`, as its `way_command` holds it).
pub const WayCommand = enum(u32) {
    /// Nothing: zero, as a fresh arena holds it, and as `begin_ways` leaves it once it has carried out an order.
    none = 0,
    /// A way begun (`robot.Way`): the world's reference cut to it, the reference it leaves kept as its home.
    begin_way = 1,
    /// The way left: the world's reference cut back to its home, where home has got to.
    return_home = 2,
};

/// A HOST's ORDER FOR ONE WORLD's REFERENCE (`Sim.giveWays`, `CpuTwin.giveWays`): a way to begin, or home.
pub const WayOrder = union(enum) {
    begin_way: robot.Way,
    return_home,
};

/// A WAY ORDER AND THE WORLD IT IS FOR.
pub const WorldWayOrder = struct {
    world: u32,
    order: WayOrder,
};

/// A WAY ORDER AS A WORLD's ARRAYS HOLD IT (`way_command`, `way_clip`, `way_frame`, `way_speed`, `way_trajectory`): the
/// one encoding the host's uploads and the twin's stores both write. A return home carries its command alone.
pub const WayOrderNumbers = struct {
    command: u32,
    clip: u32 = 0,
    frame: u32 = 0,
    speed: f32 = 0,
    trajectory: [robot.ReferencePlacement.numbers]f32 = @splat(0),

    pub fn ofOrder(order: WayOrder) WayOrderNumbers {
        switch (order) {
            .return_home => {
                const numbers: WayOrderNumbers = .{ .command = @backingInt(WayCommand.return_home) };
                return numbers;
            },
            .begin_way => |way| {
                const numbers: WayOrderNumbers = .{
                    .command = @backingInt(WayCommand.begin_way),
                    .clip = way.clip,
                    .frame = way.frame,
                    .speed = way.speed,
                    .trajectory = way.trajectory.writtenNumbers(),
                };
                return numbers;
            },
        }
    }
};

/// WHETHER A WORLD WHOSE FOLLOWING IS `following` (`PlanFollowing`, as its `plan_following` holds it) TAKES ITS PLAN's
/// ACTION at a decision of its plan - the replan's own (`is_replan_decision`), or a later one. The one rule, read by
/// the kernel that gives the actions (`follow_plans`) and by the host that labels the records
/// (`Sim.actTrainerOnDevice`): a record is labelled exactly when its action was its plan's.
pub fn followsPlanAt(following: u32, is_replan_decision: bool) bool {
    const at_every_decision: bool = following == @backingInt(PlanFollowing.every_decision);
    const at_first_decision: bool = following == @backingInt(PlanFollowing.first_decision);
    return at_every_decision or (at_first_decision and is_replan_decision);
}

/// THE PER-WORLD INTEGERS OF `world_u`: first the collision's and the constraint rows' - most of the arena, a world's
/// rows each with its Jacobian's dofs - then, from `world_clip` to the end, the tracking task's counters
/// (`countersFirst`).
pub const WorldIntegersLayout = extern struct {
    /// Each world's OVERFLOW word: a bit for each fixed capacity the world ran past in a step (more contacts or
    /// constraint rows than its slots), so the host learns of it instead of the results going quietly wrong; cleared
    /// at the start of every step (`clear_overflow`).
    overflow: WorldArray(.world_u, .single) = .{},
    /// Whether each limit candidate is active this step - 1 while its distance is below its joint's margin.
    limit_candidate_active: WorldArray(.world_u, .limit_candidates) = .{},
    /// Whether each floor slot holds a contact this step (1) or is empty (0).
    floor_slot_filled: WorldArray(.world_u, .floor_slots) = .{},
    /// What each row is (`robot.ConstraintKind`, as robot.zig's `constraint_kind`): a joint limit's end, or one edge
    /// of a floor contact's friction pyramid.
    constraint_row_kind: WorldArray(.world_u, .constraint_rows) = .{},
    /// Where each row came from - a limit's candidate, or a contact's floor slot; which of the two, the row's kind
    /// says (`constraint_row_kind`). MuJoCo's `efc_id`.
    constraint_row_source: WorldArray(.world_u, .constraint_rows) = .{},
    /// How many rows the world has this step, never more than the capacity.
    constraint_row_count: WorldArray(.world_u, .single) = .{},
    /// The dof of each of a row's Jacobian slots (`constraint_jacobian_values`), and how many of the row's slots are in
    /// use.
    constraint_jacobian_dofs: WorldArray(.world_u, .constraint_row_nonzeros) = .{},
    constraint_jacobian_nonzero_count: WorldArray(.world_u, .constraint_rows) = .{},
    /// The rounds Newton ran this step (`newton_solve`). robot.zig's name: `solver_iterations`.
    newton_iterations: WorldArray(.world_u, .single) = .{},
    /// The points Newton's line searches evaluated this step, each a pass over the rows. robot.zig's name:
    /// `solver_line_evaluations` (MuJoCo's `neval`, summed).
    newton_line_evaluations: WorldArray(.world_u, .single) = .{},
    /// Each row active at Newton's answer (1) or not (0) - one that may pull always, one that may only push while it
    /// pushes - the last round's, as its force is (`newtonStore`, `constraint_force`). Rows past the count hold
    /// whatever an earlier step left. robot.zig's name: `newton_active`; MuJoCo's `efc_state`, QUADRATIC where 1.
    constraint_row_active: WorldArray(.world_u, .constraint_rows) = .{},
    /// THE STEP RECORD's ROWS (nablamimic's N3b; `keep_step_taken`, with `world_f`'s `step_record_positions` and the
    /// rest): each recorded step's rows' count, and which of them pushed - `constraint_row_active` at the step's end,
    /// as many as the count - as robot_track's `StepRecord.row_count` and `active_rows` keep them. Before the counters
    /// (`countersFirst`), so no decision's books read them back.
    step_record_row_counts: WorldArray(.world_u, .step_record_steps) = .{},
    step_record_active_rows: WorldArray(.world_u, .step_record_rows) = .{},
    /// The physics steps each world has taken in its current decision: zero at the decision's start
    /// (`begin_decision`), one more after each step (`advance_frames`) - where a world commanded by pose is on its
    /// ramp (`filter_actions`).
    decision_steps: WorldArray(.world_u, .single) = .{},
    /// The tracking task's clip each world follows, and the frame of it the world is at (`Sim.setWorldClip`) - kept
    /// from the world's playhead at every change (`placeWorldPlayhead`), with the phase toward the next frame
    /// (`reference_phase`).
    world_clip: WorldArray(.world_u, .single) = .{},
    world_frame: WorldArray(.world_u, .single) = .{},
    /// EACH WORLD's REFERENCE PLAYHEAD (`robot.ReferencePlayhead`): its origin frame and the physics steps played since
    /// it - with its speed (`reference_speed`), where the world's reference stands; a reset, a physics step and a skip
    /// move it (`placeWorldPlayhead`).
    reference_origin: WorldArray(.world_u, .single) = .{},
    reference_steps: WorldArray(.world_u, .single) = .{},
    /// EACH WORLD's BLEND (`robot.ReferenceBlend`): its length in physics steps - 0, none - and the motion it leaves,
    /// its clip and its playhead's origin and steps (its speed in `blend_leaving_speed`).
    blend_steps: WorldArray(.world_u, .single) = .{},
    blend_leaving_clip: WorldArray(.world_u, .single) = .{},
    blend_leaving_origin: WorldArray(.world_u, .single) = .{},
    blend_leaving_steps: WorldArray(.world_u, .single) = .{},
    /// HOME AND THE WAY (robot_track's `Fleet.beginWay`). A world given a way back (`begin_ways`) plays the way as its
    /// reference - what its servo, its observation, its rewards and its records read - and keeps the reference it
    /// left as its HOME: `follows_way` set (1), home's clip and its playhead's origin and steps here, its speed and
    /// placement in `home_speed` and `home_placement`. Home plays on at its own time (`advance_frames`); the episode's
    /// rule, the gap from home and the clip's end are read against it (`judge_tracking`, `judge_episode`). A world
    /// whose `follows_way` is 0 is at home on its reference, and these hold nothing it reads.
    follows_way: WorldArray(.world_u, .single) = .{},
    home_clip: WorldArray(.world_u, .single) = .{},
    home_origin: WorldArray(.world_u, .single) = .{},
    home_steps: WorldArray(.world_u, .single) = .{},
    /// THE HOST's WAY ORDER for a world (`WayOrder`, `Sim.giveWays`): its command (`WayCommand`) and, for a way begun,
    /// the clip and frame it begins at - the rest in `way_speed` and `way_trajectory`. Carried out and cleared by
    /// `begin_ways`.
    way_command: WorldArray(.world_u, .single) = .{},
    way_clip: WorldArray(.world_u, .single) = .{},
    way_frame: WorldArray(.world_u, .single) = .{},
    /// THE EPISODE's COUNTERS, per world (`robot.EpisodeCounters`, `judge_episode`): decisions since its start,
    /// decisions left in an aftermath, the return streak, decisions since the loss.
    episode_steps: WorldArray(.world_u, .single) = .{},
    aftermath_steps_left: WorldArray(.world_u, .single) = .{},
    return_streaks: WorldArray(.world_u, .single) = .{},
    steps_since_loss: WorldArray(.world_u, .single) = .{},
    /// The decisions left of each world's watched push (`robot.PushBrake`), 0 for none: set by `push_worlds`, counted
    /// down and ended by `judge_episode` (`robot.settleWatchedPush`). While it lasts the world takes no other push.
    watched_push_left: WorldArray(.world_u, .single) = .{},
    /// The last decision's verdict on each world's episode, a bit per `EpisodeFlag`.
    episode_flags: WorldArray(.world_u, .single) = .{},
    /// THE WORLD THIS ONE IS A COPY OF (`copy_world_state`), as an entry of the host's copy table: the source world's
    /// index plus one, or `no_copy_source` - zero - for a world that is no copy (`copySourceOf`). Zero meaning none,
    /// a fresh arena holds no copies. Never copied itself; a world whose entry names another is a candidate
    /// (`isCandidate`) until the host clears it.
    copy_source: WorldArray(.world_u, .single) = .{},
    /// Whether a candidate has lost its reference in its lookahead (`score_candidates`): 1 from its first loss on,
    /// after which its score takes nothing more.
    candidate_lost: WorldArray(.world_u, .single) = .{},
    /// HOW EACH WORLD FOLLOWS ITS PLAN until its next replan (`PlanFollowing`, `follow_plans`): set by the host at
    /// each replan, cleared by a new episode; `none` in a fresh arena, so no world follows a plan until the host says.
    plan_following: WorldArray(.world_u, .single) = .{},
    /// EACH WORLD's EPISODE NUMBER, advanced at every start (`begin_reset`): the counter of every draw its start makes
    /// (`robot.drawWord`), as the CPU fleet's `episode_numbers`.
    episode_numbers: WorldArray(.world_u, .single) = .{},
    /// THE CURRICULUM's VIEW OF EACH EPISODE (`judge_rewards`, `begin_reset`): its decisions so far, and the bin it
    /// started in - as the CPU fleet's `episode_decisions` and `start_bins`.
    episode_decisions: WorldArray(.world_u, .single) = .{},
    start_bins: WorldArray(.world_u, .single) = .{},
    /// The last decision's return length (`robot.EpisodeVerdict.return_length`), 0 unless it returned.
    return_lengths: WorldArray(.world_u, .single) = .{},

    /// WHERE THE TRACKING TASK's COUNTERS BEGIN: the arrays from `world_clip` to the arena's end - each world's clip
    /// and frame, its playheads' clocks, its blend, home and way, its episode's counters and flags, its plan's
    /// following - placed after the collision's and the constraint rows' integers (the arrays are placed in their
    /// declared order, `placeArrays`). Those come first and are nearly all of the arena: at a night's sizes, 1,152
    /// worlds, ten million integers come before `world_clip` and 129,024 from it on - 28 counters a world, each block
    /// padded to four. What the host reads back at every decision and at every replan begins here
    /// (`robotgpu_host.Sim.requestCounters`), so every counter the host reads is declared from `world_clip` on.
    pub fn countersFirst(layout: WorldIntegersLayout) u32 {
        return layout.world_clip.offset;
    }
};

/// THE CONSTRAINT ROWS OF `efc_f`, every world's (MuJoCo's `efc_` arrays): each limit candidate's distance to its end
/// of the range, then the rows the active candidates become - packed from row 0 in candidate order,
/// `constraint_row_count` of them (in `world_u`, with the rows' candidates) - and each row's quantities as robot.zig's
/// `makeConstraints` and `projectConstraints` compute them. Rows past the count hold whatever an earlier step left:
/// nothing reads them.
pub const ConstraintRowsLayout = extern struct {
    /// Each candidate's distance to its end of the joint's range: q - lo for a lower end, hi - q for an upper. The
    /// end becomes a row while the distance is below the joint's margin.
    limit_candidate_distance: WorldArray(.efc_f, .limit_candidates) = .{},
    /// How far each row is inside its margin: the distance minus the margin, negative once the joint has gone past
    /// where the constraint starts to push. MuJoCo's name: `efc_pos` minus `efc_margin`.
    constraint_violation: WorldArray(.efc_f, .constraint_rows) = .{},
    /// Each row's Jacobian J - how the row's distance changes with each dof's velocity - kept SPARSE, as the GPU's
    /// ELLPACK form: every row has `Counts.row_nonzero_capacity` slots, row-major, each a value here and its dof in
    /// `world_u`'s `constraint_jacobian_dofs`, the row's first `constraint_jacobian_nonzero_count` slots in use, in dof
    /// order. Every slot sits at a place the model fixes, so no thread has to reserve room for another's. A limit's row
    /// has one nonzero, at its joint's dof: +1 for a lower end, -1 for an upper. MuJoCo's name: `efc_J`, which it keeps
    /// sparse too for models of more than 60 dofs.
    constraint_jacobian_values: WorldArray(.efc_f, .constraint_row_nonzeros) = .{},
    /// M^-1 J^T for each row, solved with the world's mass-matrix factor: the joint accelerations a unit force along
    /// the row would cause.
    constraint_inverse_inertia_jacobian: WorldArray(.efc_f, .constraint_row_dofs) = .{},
    /// The row's inertia as the constraint sees it (`StepOptions.constraint_inertia`): MuJoCo's default, from the
    /// reference pose's inverse weights, set by the rows kernel; or J M^-1 J^T exactly, MuJoCo's DIAGEXACT, set by the
    /// projection. MuJoCo's name: `efc_diagApprox`.
    constraint_inertia: WorldArray(.efc_f, .constraint_rows) = .{},
    /// How fast each row's distance is changing, J qdot. MuJoCo's name: `efc_vel`.
    constraint_velocity: WorldArray(.efc_f, .constraint_rows) = .{},
    /// The row's softness as the solver uses it, R = (1 - impedance) / impedance x the inertia: the larger R, the
    /// more the row gives. MuJoCo stores its inverse, `efc_D`.
    constraint_regularizer: WorldArray(.efc_f, .constraint_rows) = .{},
    /// The acceleration the row asks for, the spring-damper of its softness: -b x the velocity - k x the impedance x
    /// the violation. MuJoCo's name: `efc_aref`.
    constraint_target_acceleration: WorldArray(.efc_f, .constraint_rows) = .{},
    /// The force the solver found along each row: -r / R for the row's residual r at the answer, held at zero or
    /// above for a row that may only push. MuJoCo's name: `efc_force`.
    constraint_force: WorldArray(.efc_f, .constraint_rows) = .{},
    /// EACH ROW's RESIDUAL AND WEIGHT AT NEWTON's ANSWER, the last round's as its force is (`newtonStore`): r = J a -
    /// aref, kept between rounds as robot.zig's Newton keeps it, and D = 1 / R - what the step's backward reads of each
    /// row (`contact_rows_backward`; robot.zig's `newton_residual`, `newton_row_weight`).
    constraint_residual: WorldArray(.efc_f, .constraint_rows) = .{},
    constraint_weight: WorldArray(.efc_f, .constraint_rows) = .{},
};

/// THE TOPOLOGY AND INDEX TABLES OF `model_u` (`pack` writes them): robot.zig's own tables, then what the GPU derives
/// from them once per model - each body's DOF CHAIN (every dof from the root down to the body, in order: the dofs a
/// body's motion depends on) with its start and length, and the same chain as a mask, one bit per dof; each joint's
/// limited flag, each geom's type (MuJoCo's numbering, `GeomType`) and body, each site's body; and the tree's
/// BRANCHES, as MuJoCo Warp walks the tree for kinematics - one per leaf body, its chain of bodies from the root
/// down, the world excluded, all chains together with where each begins:
///
///     a pelvis (1) with two legs: thigh (2) and shin (3), other thigh (4) and other shin (5)
///     leaves 3 and 5:   body_branches [1 2 3 | 1 4 5]    body_branch_start [0 3 6]
///
/// One invocation per world and branch walks its chain root first, so every body is computed after its parent
/// (MJW's `_kinematics_branch`); a body on several branches is computed by each, to the same value. Each table's doc
/// names its counterpart in MuJoCo Warp's `Model`, so MJW's kernels can be read beside ours.
pub const ModelTablesLayout = extern struct {
    /// MJW: `body_parentid`.
    body_parent: ModelTable(.model_u, .bodies) = .{},
    /// MJW: `body_subtreenum`.
    body_subtree_count: ModelTable(.model_u, .bodies) = .{},
    /// MJW: `body_rootid`.
    body_root: ModelTable(.model_u, .bodies) = .{},
    /// MJW: `body_jntadr`.
    body_first_joint: ModelTable(.model_u, .bodies) = .{},
    /// MJW: `body_jntnum`.
    body_joint_count: ModelTable(.model_u, .bodies) = .{},
    /// MJW: `body_dofadr`.
    body_first_dof: ModelTable(.model_u, .bodies) = .{},
    /// MJW: `body_dofnum`.
    body_dof_count: ModelTable(.model_u, .bodies) = .{},
    /// MJW: `jnt_type`.
    joint_type: ModelTable(.model_u, .joints) = .{},
    /// MJW: `jnt_bodyid`.
    joint_body: ModelTable(.model_u, .joints) = .{},
    /// MJW: `jnt_qposadr`.
    joint_first_coordinate: ModelTable(.model_u, .joints) = .{},
    /// MJW: `jnt_dofadr`.
    joint_first_dof: ModelTable(.model_u, .joints) = .{},
    /// MJW: `dof_parentid`.
    dof_parent: ModelTable(.model_u, .dofs) = .{},
    /// MJW: `dof_bodyid`.
    dof_body: ModelTable(.model_u, .dofs) = .{},
    /// Whether any joint has damping: 1 or 0 - which of the velocity update's two paths a step takes. robot.zig's
    /// `has_dof_damping`.
    has_dof_damping: ModelTable(.model_u, .single) = .{},
    /// Each actuator's joint - a joint transmission's target. MJW: `actuator_trnid`.
    actuator_target: ModelTable(.model_u, .actuators) = .{},
    /// Each actuator's activation, `robot.no_dof` for an actuator without one. MJW: `actuator_actadr`.
    actuator_activation_index: ModelTable(.model_u, .actuators) = .{},
    /// Each actuator's activation dynamics, as `ActivationDynamics` numbers them. MJW: `actuator_dyntype`.
    actuator_dynamics: ModelTable(.model_u, .actuators) = .{},
    /// Whether each actuator's control is clamped to its range: 1 or 0. MJW: `actuator_ctrllimited`.
    actuator_control_limited: ModelTable(.model_u, .actuators) = .{},
    /// Whether each actuator's force is clamped to its range: 1 or 0. MJW: `actuator_forcelimited`.
    actuator_force_limited: ModelTable(.model_u, .actuators) = .{},
    /// THE ACTUATORS DOF BY DOF, the transpose of `actuator_target`: for each dof, the joint actuators acting on it, in
    /// actuator order - so a dof GATHERS their forces, in the order robot.zig adds them, where MJW scatters each force
    /// onto its dof with an atomic add. Each dof's first entry in `dof_actuators`, and how many follow.
    dof_first_actuator: ModelTable(.model_u, .dofs) = .{},
    dof_actuator_count: ModelTable(.model_u, .dofs) = .{},
    /// The actuators, listed dof by dof (`dof_first_actuator`).
    dof_actuators: ModelTable(.model_u, .actuators) = .{},
    /// MJW: `dof_jntid`.
    dof_joint: ModelTable(.model_u, .dofs) = .{},
    /// MJW: `M_rownnz`.
    mass_row_entry_count: ModelTable(.model_u, .dofs) = .{},
    /// MJW: `M_rowadr`.
    mass_row_start: ModelTable(.model_u, .dofs) = .{},
    /// MJW: `M_colind`.
    mass_entry_column: ModelTable(.model_u, .mass_entries) = .{},
    /// Where each body's dof chain begins in `chain_dofs` (robotgpu's own).
    body_chain_start: ModelTable(.model_u, .bodies) = .{},
    /// How many dofs each body's chain holds (robotgpu's own).
    body_chain_length: ModelTable(.model_u, .bodies) = .{},
    /// Every body's chain of dofs, root first, all chains together (robotgpu's own).
    chain_dofs: ModelTable(.model_u, .chain_entries) = .{},
    /// Each body's chain as bits, `maskWords(nv)` words a body. MJW keeps the same as `body_isdofancestor`, a number
    /// per body and dof.
    body_ancestor_mask: ModelTable(.model_u, .ancestor_words) = .{},
    /// Each body's chain as each dof's PLACE in it, a number per body and dof (`no_chain_place` for a dof that does not
    /// move the body) - MJW's `body_isdofancestor` with the place in it. A contact row's nonzeros are its body's chain
    /// in that order, so the row's entry for a dof is read at once (`newtonRowEntry`).
    body_chain_place: ModelTable(.model_u, .body_dofs) = .{},
    /// MJW: `jnt_limited`.
    jnt_limited: ModelTable(.model_u, .joints) = .{},
    /// The joints with a range, in joint order: limit candidate c is the lower end (c even) or the upper end (c odd)
    /// of joint `limited_joints[c / 2]` - the order robot.zig's `makeConstraints` emits its limit rows in.
    limited_joints: ModelTable(.model_u, .limited_joints) = .{},
    /// MJW: `geom_type`.
    geom_type: ModelTable(.model_u, .geoms) = .{},
    /// MJW: `geom_bodyid`.
    geom_body: ModelTable(.model_u, .geoms) = .{},
    /// Each geom's first floor-contact slot (`Counts.floor_slot_count`), and how many it has - none for a geom fixed to
    /// the world, or of a shape the plane functions do not take.
    geom_first_floor_slot: ModelTable(.model_u, .geoms) = .{},
    geom_floor_slot_count: ModelTable(.model_u, .geoms) = .{},
    /// Each floor slot's geom - its body and its friction, for the slot's rows.
    floor_slot_geom: ModelTable(.model_u, .floor_slots) = .{},
    /// MJW: `site_bodyid`.
    site_body: ModelTable(.model_u, .sites) = .{},
    /// MJW: `body_branches`.
    body_branches: ModelTable(.model_u, .branch_bodies) = .{},
    /// MJW: `body_branch_start`.
    body_branch_start: ModelTable(.model_u, .branches_and_end) = .{},
    /// Each dof's limb (`robot.Model.dof_limb`), `robot.no_limb` for the free root's.
    dof_limb: ModelTable(.model_u, .dofs) = .{},
    /// THE TRACKING TASK's CLIPS (`packClips`): each clip's first frame among all the clips' frames, and its frames.
    clip_first_frame: ModelTable(.model_u, .clips) = .{},
    clip_frame_count: ModelTable(.model_u, .clips) = .{},
    /// Each clip's first curriculum bin among all the clips', its bins and each bin's frames (`begin_reset`).
    clip_first_bin: ModelTable(.model_u, .clips) = .{},
    clip_bin_count: ModelTable(.model_u, .clips) = .{},
    clip_bin_frames: ModelTable(.model_u, .clips) = .{},
    /// THE LYING FRAMES a fallen start draws from (`robot.LyingFrame`, the fleet's `lying_frames`), entry by entry in
    /// clip order then frame order: each entry's clip, and its frame in that clip (`begin_reset`).
    lying_frame_clip: ModelTable(.model_u, .lying_frames) = .{},
    lying_frame_number: ModelTable(.model_u, .lying_frames) = .{},
};

/// THE REAL-VALUED CONSTANTS OF `model_f` (`pack` writes them): every body's, joint's, dof's, geom's and site's own
/// numbers, as robot.zig's `Model` holds them - a vector as four floats, an inertia as sixteen (`diag`, `off`, `h`,
/// then the mass and three of padding), a joint's range as two (zero for an unlimited joint, which `jnt_limited`
/// marks), a limit's softness as two (time constant, damping ratio) and its impedance as five (min, max, width,
/// midpoint, power), a geom's size as four in MuJoCo's convention (a sphere [r], a box [hx hy hz], a capsule and a
/// cylinder [r, half-height]; a convex hull's vertices join with convex collision, its size zero until then).
///
/// Where this differs from MuJoCo Warp, on purpose: a body's INERTIA is robot.zig's ten-number spatial form about the
/// body's frame (`robot.Inertia`), which robot.zig's own functions rotate and translate - MJW keeps the principal
/// moments with their frame (`body_local_inertia`, `body_iquat`, `body_centre_of_mass_offset`) and forms the spatial
/// inertia in `com_pos`; DAMPING is per joint (`joint_damping`), MuJoCo's per dof (`dof_damping`), the same numbers for
/// the hinges and slides a tracked robot has; FRICTION is one coefficient, MuJoCo's three (slide, spin, roll) arriving
/// with the collision fields.
pub const ModelConstantsLayout = extern struct {
    /// MJW: `qpos0` - each position coordinate's value in the reference pose, which a hinge's angle and a slide's
    /// distance are measured from (`robot.moveByJoint`'s `rest_coordinate`).
    reference_joint_positions: ModelTable(.model_f, .coordinates) = .{},
    /// MJW: `body_pos`.
    body_rest_position: ModelTable(.model_f, .body_vectors) = .{},
    /// MJW: `body_quat`.
    body_rest_rotation: ModelTable(.model_f, .body_vectors) = .{},
    /// MJW: `body_ipos`.
    body_centre_of_mass_offset: ModelTable(.model_f, .body_vectors) = .{},
    /// robot.zig's spatial inertia about the body's frame (this struct's doc says why MJW differs).
    body_local_inertia: ModelTable(.model_f, .body_inertias) = .{},
    /// MJW: `body_mass`.
    body_mass: ModelTable(.model_f, .bodies) = .{},
    /// MJW: `body_subtreemass`.
    body_subtree_mass: ModelTable(.model_f, .bodies) = .{},
    /// MJW: `jnt_axis`.
    joint_local_axis: ModelTable(.model_f, .joint_vectors) = .{},
    /// MJW: `jnt_pos`.
    joint_local_anchor: ModelTable(.model_f, .joint_vectors) = .{},
    /// MJW: `jnt_range`.
    joint_range: ModelTable(.model_f, .joint_pairs) = .{},
    /// MJW: `jnt_solref`.
    joint_limit_softness: ModelTable(.model_f, .joint_pairs) = .{},
    /// MJW: `jnt_solimp`.
    joint_limit_impedance: ModelTable(.model_f, .joint_impedances) = .{},
    /// MJW: `jnt_margin`.
    joint_limit_margin: ModelTable(.model_f, .joints) = .{},
    /// MJW: `dof_damping` (per dof there, per joint here).
    joint_damping: ModelTable(.model_f, .joints) = .{},
    /// MJW: `jnt_stiffness`.
    joint_stiffness: ModelTable(.model_f, .joints) = .{},
    /// MJW: `qpos_spring`.
    joint_reference_position: ModelTable(.model_f, .joints) = .{},
    /// MJW: `dof_armature`.
    dof_armature: ModelTable(.model_f, .dofs) = .{},
    /// MJW: `dof_invweight0` - each dof's inverse weight at the reference pose (`robot.Model.dof_inverse_weight`): the
    /// inertia a joint limit's softness is measured against under MuJoCo's default (`robot.ConstraintInertia`).
    dof_inverse_weight: ModelTable(.model_f, .dofs) = .{},
    /// MJW: `body_invweight0`'s first number - each body's inverse weight against a push at the reference pose
    /// (`robot.Model.body_translation_inverse_weight`): a contact's two bodies' weights are its rows' inertia there.
    body_translation_inverse_weight: ModelTable(.model_f, .bodies) = .{},
    /// Each actuator's gain, its gear folded in. MJW: `actuator_gainprm` (its first number).
    actuator_gain: ModelTable(.model_f, .actuators) = .{},
    /// Each actuator's bias - its constant, length and velocity terms, the gear folded in - padded to four.
    /// MJW: `actuator_biasprm` (its first three numbers).
    actuator_bias: ModelTable(.model_f, .actuator_vectors) = .{},
    /// Each actuator's control range, (0, 0) where the control is not clamped. MJW: `actuator_ctrlrange`.
    actuator_control_range: ModelTable(.model_f, .actuator_pairs) = .{},
    /// Each actuator's force range, (0, 0) where the force is not clamped. MJW: `actuator_forcerange`.
    actuator_force_range: ModelTable(.model_f, .actuator_pairs) = .{},
    /// Each actuator's filter time constant, zero for dynamics without one. MJW: `actuator_dynprm` (its first number).
    actuator_time_constant: ModelTable(.model_f, .actuators) = .{},
    /// MJW: `geom_pos`.
    geom_local_position: ModelTable(.model_f, .geom_vectors) = .{},
    /// MJW: `geom_quat`.
    geom_local_rotation: ModelTable(.model_f, .geom_vectors) = .{},
    /// MJW: `geom_size`.
    geom_size: ModelTable(.model_f, .geom_vectors) = .{},
    /// MJW: `geom_friction` (one coefficient here, three there).
    geom_friction: ModelTable(.model_f, .geoms) = .{},
    /// MJW: `site_pos`.
    site_local_position: ModelTable(.model_f, .site_vectors) = .{},
    /// MJW: `site_quat`.
    site_local_rotation: ModelTable(.model_f, .site_vectors) = .{},
    /// Every clip frame's coordinates, frame after frame and clip after clip (`packClips`): the pose
    /// `robot.applyAction` reads.
    clip_coordinates: ModelTable(.model_f, .clip_coordinates) = .{},
    /// Every clip frame's reference half of the observation, frame after frame and clip after clip (`packClips`, from
    /// `ClipPoses.reference_features`): what `observe_reference` copies.
    clip_reference_features: ModelTable(.model_f, .clip_reference_numbers) = .{},
    /// Every clip frame's reference bodies, frame after frame and clip after clip (`packClips`, from
    /// `ClipPoses.reference_bodies`): what the judgement reads as the reference (`ReferenceBodies`).
    clip_reference_bodies: ModelTable(.model_f, .clip_reference_body_numbers) = .{},
    /// THE JUDGEMENT's WEIGHTS: the tracker's reward weights (`robot.RewardWeights`), then SuperMimic's scales
    /// (`robot.SuperMimicScales`), each struct's numbers in its fields' order (`writeJudgementWeights`) - set once,
    /// read every decision, so a model table rather than the uniform.
    judgement_weights: ModelTable(.model_f, .judgement_numbers) = .{},
    /// The character's weight, its mass times gravity's magnitude (`robot.characterWeight`): the effort's torque scale.
    character_weight: ModelTable(.model_f, .model_single) = .{},
    /// EACH BALL's ROTATION BOX (`robot.RotationBox`, the fleet's `rotation_boxes`): low then high, four numbers each,
    /// low's fourth 1 for a boxed ball and 0 for any other joint (`rotationBoxNumbers`, `loadBallBox`).
    ball_boxes: ModelTable(.model_f, .joint_box_numbers) = .{},
    /// The character's mass (`robot.characterMass`): the effort's energy per unit of it.
    character_mass: ModelTable(.model_f, .model_single) = .{},
    /// Each clip's seconds between frames (`ClipPoses.frame_time`), for a reset world's velocities (`reset_pose`).
    clip_frame_time: ModelTable(.model_f, .clips) = .{},
    /// THE POLICY's NORMALISER (`policy_inputs`): each feature's mean and spread, a feature read by the policy as
    /// `(x - mean) / spread` - the learner's `Normalizer`, uploaded by the host whenever it changes.
    feature_means: ModelTable(.model_f, .state_features) = .{},
    feature_spreads: ModelTable(.model_f, .state_features) = .{},
};

/// THE CURRICULUM's BINS AS A FLEET HOLDS THEM, one number per bin of every clip each (robot_track's `Fleet`): what a
/// device is given before a run's first decision (the twin's `setStartBins`, the host's `Sim.uploadStartBins`).
pub const StartBins = struct {
    returns: []const f32,
    softmax: []const f32,
    long_run_weights: []const f32,
    failure_rates: []const f32,
    running_sums: []const f32,
};

/// THE HOST's WINDOW, the arrays of `io`: the little state the worlds share and the host gives or reads - none of it
/// per world, none of it the model's.
///
/// SUPERMIMIC's START CURRICULUM lives here, one number per bin of every clip, bin after bin and clip after clip
/// (`ModelTablesLayout.clip_first_bin`): each bin's return estimate G, its softmax share, its long-run weight, its
/// failure rate with the decision's counts of the episodes that ended in it and failed (BlinkMimic's starts before
/// recent failures), and the mixture as running sums within its clip. The device keeps them itself: each decision one
/// kernel folds the episodes that ended into their start bins and, if any did, refreshes the shares and the sums
/// (`curriculum_round`), and the resets that follow draw their starts against the sums (`begin_reset`) - the CPU
/// fleet's own order (robot_track's `Fleet.step`, `restartEnded`), with nothing read back and nothing uploaded. The
/// host gives the bins once, before a run's first decision (`Sim.uploadStartBins`).
pub const HostWindowLayout = extern struct {
    bin_returns: SharedArray(.io, .curriculum_bins) = .{},
    bin_softmax: SharedArray(.io, .curriculum_bins) = .{},
    bin_history_weights: SharedArray(.io, .curriculum_bins) = .{},
    /// Each bin's failure rate (`robot.startBinFailureAfter`), and through a decision the episodes that ended in it and
    /// those of them that failed - counted in `curriculum_round`'s walk, folded into the rates after it, cleared.
    bin_failure_rates: SharedArray(.io, .curriculum_bins) = .{},
    bin_failed_counts: SharedArray(.io, .curriculum_bins) = .{},
    bin_ended_counts: SharedArray(.io, .curriculum_bins) = .{},
    /// The mixture as running sums, bin after bin within each clip (`robot.startBinProbability`, summed in order): a
    /// start draws a uniform number and takes the first bin whose sum exceeds it.
    bin_running_sums: SharedArray(.io, .curriculum_bins) = .{},
};

/// THE LAYOUT: where every array the kernels read and write lives, one struct per arena, each field named after its
/// arena - `placeArrays` finds an arena's layout by that name.
pub const Layout = extern struct {
    world_f: WorldStateLayout = .{},
    world_u: WorldIntegersLayout = .{},
    efc_f: ConstraintRowsLayout = .{},
    model_u: ModelTablesLayout = .{},
    model_f: ModelConstantsLayout = .{},
    io: HostWindowLayout = .{},
};

/// A model option the device reads as on or off (`StepOptions`): robot.zig's, as the tracking settings carry it.
pub const Switch = robot.Switch;

/// THE SERVO's MODE (`StepOptions.servo`), robot.zig's: off, toward rest, or toward motion.
pub const ServoMode = robot.ServoMode;

/// A DECISION's VERDICT ON AN EPISODE, a bit each in `episode_flags` (`robot.EpisodeVerdict`'s booleans).
pub const EpisodeFlag = enum(u5) {
    lost,
    returned,
    in_aftermath,
    aftermath_begins,
    finished,
    ends_at_loss,
    capped,
    /// The world was pushed this decision (`push_worlds`), its episode going on. Set after the judgement, which
    /// writes the word afresh, so it lasts one decision as the others do. A learner's books start a new stretch of
    /// unbroken motion at it, as at an episode's end: no window crosses a push.
    pushed,
    /// A watched push ended with this decision in a way the brake counts - kept, returned or failed - and whether the
    /// world came back from it: kept or returned (`robot.WatchedPushEnd`). The host counts both for the pushes' top.
    watched_push_settled,
    watched_push_came_back,
    /// The world's reference skipped this decision (`skip_references`): its frame moved, its state untouched - no new
    /// stretch of motion. The host counts it, and the skip's length made again from its draw.
    reference_skipped,
    /// The world's reference began a blend this decision (`skip_references`, `robot.drawBlend`): its state untouched,
    /// no new stretch of motion. The host counts it.
    reference_blended,
};

/// The bit of `flag` in a world's `episode_flags`.
pub fn episodeFlagBit(flag: EpisodeFlag) u32 {
    return @as(u32, 1) << @backingInt(flag);
}

/// A WORLD's NEXT RECORD IN A LEARNER's BOOKS (`robot.RecordMoment`), from the world's flags and counters as a
/// decision's resets leave them - what the host reads back once a decision. A new stretch of unbroken motion when the
/// decision ended the world's episode (`finished`) or pushed it (`pushed`): its next record follows a jump no model
/// could predict. The step in the episode is the world's count, which a restart sets to 0 (`begin_reset`). After the
/// loss while an aftermath has steps left - the CPU fleet records `aftermath_steps_left > 0` the same way. The
/// decision before FAILED when it lost the reference (`lost`) or ended its episode at a loss (`ends_at_loss`): a break,
/// or an aftermath run out. Whether the record is a label is the host's to say, from the world's plan
/// (`robotgpu_host.recordMomentsFrom`).
pub fn recordMomentOf(
    flags: u32,
    episode_steps: u32,
    aftermath_steps_left: u32,
) robot.RecordMoment {
    const episode_ended: bool = flags & episodeFlagBit(.finished) != 0;
    const world_was_pushed: bool = flags & episodeFlagBit(.pushed) != 0;
    const motion_was_broken: bool = episode_ended or world_was_pushed;
    const still_in_aftermath: bool = aftermath_steps_left > 0;
    const lost_the_reference: bool = flags & episodeFlagBit(.lost) != 0;
    const ended_at_a_loss: bool = flags & episodeFlagBit(.ends_at_loss) != 0;
    const decision_failed: bool = lost_the_reference or ended_at_a_loss;
    return .{
        .starts_segment = motion_was_broken,
        .episode_step = episode_steps,
        .after_loss = still_in_aftermath,
        .previous_decision_failed = decision_failed,
    };
}

/// THE EPISODE's RULES as the device takes them (`StepOptions.setEpisodeRules`), robot.zig's: every length in
/// decisions.
pub const EpisodeOptions = robot.EpisodeOptions;

/// No head body: a robot judged without its head's height (`StepOptions.head_body`).
pub const no_head_body: u32 = 0xffff_ffff;

/// HOW A WORLD's CLIP IS CHOSEN at a start (`begin_reset`), robot.zig's: drawn, or the world's own by its index.
pub const ClipAssignment = robot.ClipAssignment;

/// What every kernel reads: the counts and the layout, in the uniform.
/// THE STEP'S OPTIONS, as the model holds them (`robot.Options`): gravity, which the accelerations start from - MJW's
/// `opt.gravity`, read by `_cacc_world` - the timestep the integrator advances by, and the bound on every joint
/// velocity (robot.zig's `max_velocity`) - the constraint solver's iteration limit and tolerance (robot.zig's
/// `opt.solver`), and which inertia each row's softness is measured against (`opt.constraint_inertia`). Gravity is
/// three scalars, not a vector, as an extern struct cannot hold a vector - the floor the worlds stand on, and the servo
/// that drives them. The options fill five 16-byte rows of the uniform.
pub const StepOptions = extern struct {
    gravity_x: f32 = 0,
    gravity_y: f32 = 0,
    gravity_z: f32 = 0,
    timestep: f32 = 0,
    max_velocity: f32 = 0,
    /// The most rounds Newton runs (`newton_solve`), and its tolerance - read in MuJoCo's scaled sense by its stops.
    newton_max_iterations: u32 = 0,
    newton_tolerance: f32 = 0,
    /// Under the reference pose's inertia (MuJoCo's default) the rows kernel sets each row's inertia and the
    /// projection solves nothing; under the exact one the projection solves J M^-1 J^T.
    constraint_inertia: robot.ConstraintInertia = .exact,
    /// Newton's line search: its iterations at most and its tolerance, a fraction of `newton_tolerance`
    /// (`robot.searchLineOver`); the third row of the uniform, padded.
    newton_line_search_iterations: u32 = 0,
    newton_line_search_tolerance: f32 = 0,
    /// Whether the model's constraints are simulated: off when its options disable them (`opt.disable_constraints`,
    /// MuJoCo's `mjDSBL_CONSTRAINT`), and then no world makes a row.
    constraints: Switch = .enabled,
    /// Whether Newton may begin from the last step's answer (`opt.warm_start`, MuJoCo's warm start) - taken unless it
    /// costs more than the free acceleration.
    warm_start: Switch = .enabled,
    /// THE FLOOR, a plane at height `floor_height` facing up: whether the worlds have one (`floor_contacts`), its
    /// friction and the margin within which a geom already has contacts against it (`robot.Floor`). Off unless set:
    /// a model's options hold no floor - whoever steps the worlds gives them one.
    floor_contacts: Switch = .disabled,
    floor_height: f32 = 0,
    floor_friction: f32 = 0,
    floor_margin: f32 = 0,
    /// THE SERVO (`robot.servoTorques`, the tracking task's law), its torques the worlds' applied forces: its mode, its
    /// spring's frequency in Hz and damping ratio, and the bound on the acceleration it asks of a joint
    /// (`robot.ServoLaw`). Off unless set (`Sim.setServo`).
    servo: ServoMode = .off,
    servo_frequency: f32 = 0,
    servo_damping: f32 = 0,
    servo_max_acceleration: f32 = 0,
    /// THE TRACKING TASK, the sixth row of the uniform: how far one unit of a world's action reaches, in radians
    /// (robot_track's `action_scale`, `Sim.setActionScale`), and the filter's share - how far a world's applied action
    /// moves toward its policy's before each physics step (`action_filter`, `Sim.setActionFilter`; 1 is none).
    action_scale: f32 = 0,
    action_filter: f32 = 1,
    /// Whether each limb's servo is at the stiffness its world's action gives it (`robot.limbSpringFrequency`); off,
    /// every dof's spring is at `servo_frequency`.
    limb_stiffness: Switch = .disabled,
    /// The character's head body, whose height the judgement measures (`robot.trackingErrorOver`'s `head`), or
    /// `no_head_body` for a robot judged without one.
    head_body: u32 = no_head_body,
    // ---- the episode's rules (`setEpisodeRules`): lengths in decisions ----
    grace_steps: u32 = 0,
    aftermath_steps: u32 = 0,
    return_steps: u32 = 0,
    max_steps: u32 = 0xffff_ffff,
    aftermath_world_count: u32 = 0,
    decision_physics_steps: u32 = 1,
    /// The run's draw seed (`robot.drawSeed` of the CPU fleet's), for every draw a world's start makes.
    draw_seed: u32 = 0,
    /// How a world's clip is chosen at a start (`ClipAssignment`).
    clip_assignment: ClipAssignment = .random,
    /// HOW A START IS PLACED, a row of the uniform: whether it rests the character on the floor, and how far above it
    /// (`rest_on_floor`, the fleet's task's `rest_on_floor` and `rest_clearance`); then its noise (`perturb_start`,
    /// the fleet's `start_noise`) - each actuated dof turned by this many radians times a normal draw, and the root's
    /// horizontal velocity kicked by this many metres per second times two more.
    rest_on_floor: Switch = .disabled,
    rest_clearance: f32 = 0.001,
    start_noise_pose: f32 = 0,
    start_noise_velocity: f32 = 0,
    /// THE CLIPS A START MAY BE ON, and a blend arrive at, a row: the TRAINED CLIPS, from `first_trained_clip` up to
    /// `trained_clip_end`, the fleet's (`trainedClipEnd`) - the clips before them are judged and never trained on,
    /// those after them are a way's alone (a flow's get-ups, given by the rule); an end past the last clip is the last
    /// clip's. Then the share of the starts held for the judged clips, those before `judged_clip_end`
    /// (`robot.JudgedStarts`, the fleet's `judged_start_share`).
    first_trained_clip: u32 = 0,
    trained_clip_end: u32 = maxInt(u32),
    judged_start_share: f32 = 0,
    judged_clip_end: u32 = 0,
    /// THE PUSHES (`push_worlds`, `start_in_trouble`, the fleet's `Pushes`), three rows: a scheduled push every this
    /// many decisions of an episode (0: none), random pushes at this rate per second, their speeds' range, the share of
    /// starts in trouble; then, set each decision by the host, how far the range has opened (`robot.PushTop`), the
    /// decision's number (the counter of its pushes' draws) and its seconds; then the brake's watch
    /// (`robot.PushBrake`) - the top share of the open range whose pushes are watched, 0 for none, and the decisions
    /// a watch lasts - and, set each decision by the host, whether the pushes have begun (`robot.PushTop.began_hours`:
    /// disabled while the trainer's fleet waits for its training's take-off).
    push_every: u32 = 0,
    push_rate_per_second: f32 = 0,
    push_speed_min: f32 = 0,
    push_speed_max: f32 = 0,
    push_start_share: f32 = 0,
    push_top_share: f32 = 0,
    decision_number: u32 = 0,
    decision_seconds: f32 = 0,
    push_watched_share: f32 = 0,
    push_watch_decisions: u32 = 0,
    push_begun: Switch = .enabled,
    _padding_push_1: u32 = 0,
    /// THE DRIFTED STARTS (`start_drifted`, the fleet's `robot.DriftStarts`), a row: the share of the episodes whose
    /// reference begins moved along the floor, the least and the most distance, and a padding word. They begin with
    /// the pushes (`push_begun`).
    drift_share: f32 = 0,
    drift_metres_min: f32 = 1,
    drift_metres_max: f32 = 3,
    _padding_drift_0: u32 = 0,
    /// THE FALLEN STARTS (`begin_reset`, `start_fallen`, the fleet's `robot.FallenStarts`), a row: the share of the
    /// episodes that begin lying - on a frame of the table of lying frames (`ModelTablesLayout.lying_frame_clip`) - and
    /// three padding words. They begin with the pushes (`push_begun`).
    fallen_share: f32 = 0,
    _padding_fallen_0: u32 = 0,
    _padding_fallen_1: u32 = 0,
    _padding_fallen_2: u32 = 0,
    /// THE REFERENCE's SKIPS (`skip_references`, `robot.SkipSettings`), two rows: random skips at this rate per second,
    /// their lengths' range in frames and the share that go back; then the most a skip may lift or lower the
    /// reference's root, the frames a skip forward keeps before its clip's last, and two padding words. They begin with
    /// the pushes (`push_begun`).
    skip_rate_per_second: f32 = 0,
    skip_frames_min: u32 = 0,
    skip_frames_max: u32 = 0,
    skip_backward_share: f32 = 0,
    skip_root_height_most: f32 = 0,
    skip_frames_kept_after: u32 = 0,
    /// The reference's speeds, beside its skips (`begin_reset`, `robot.drawReferenceSpeed`): each episode's drawn
    /// uniform in [1 - this, 1 + this]; 0, the clips' own speed.
    reference_speed_range: f32 = 0,
    _padding_skip_1: u32 = 0,
    /// THE REFERENCE's BLENDS (`skip_references`, `robot.BlendSettings`), two rows: random blends at this rate per
    /// second, a blend's physics steps, the most a blend may lift or lower the reference's root, the frames its
    /// arriving moment must leave after it; then whether the arriving moment is drawn among every clip, and three
    /// padding words. They begin with the pushes (`push_begun`).
    blend_rate_per_second: f32 = 0,
    blend_steps: u32 = 0,
    blend_root_height_most: f32 = 0,
    blend_frames_kept_after: u32 = 0,
    blend_across_clips: Switch = .disabled,
    _padding_blend_0: u32 = 0,
    _padding_blend_1: u32 = 0,
    _padding_blend_2: u32 = 0,
    /// SUPERMIMIC's CURRICULUM, three rows: whether starts follow it (`begin_reset`, the accumulators of
    /// `judge_rewards`, `curriculum_round`), the discount of its episode returns, the largest return - the scale its
    /// softmax compares returns at - and a bin's memory of its return; then its mixture's two shares, its softmax's
    /// sharpness and its long-run average's memory; then BlinkMimic's starts before recent failures - their share of
    /// the starts, a bin's memory of its failure rate, and every rate's keep at a decision that ended episodes - with
    /// a padding word (`robot.StartCurriculumRule`, `curriculumRule`).
    curriculum: Switch = .disabled,
    curriculum_discount: f32 = 0.99,
    curriculum_return_scale: f32 = 1,
    curriculum_return_memory: f32 = 0,
    curriculum_uniform_share: f32 = 1,
    curriculum_hard_share: f32 = 0,
    curriculum_sharpness: f32 = 0,
    curriculum_history_memory: f32 = 0,
    curriculum_failure_share: f32 = 0,
    curriculum_failure_memory: f32 = 0,
    curriculum_failure_keep: f32 = 1,
    _padding_curriculum_0: u32 = 0,
    /// The exploration's spread this decision (`explore_actions`, the decision's clock): the noise scale times sigma;
    /// then its filter, a tracking setting (`robot.NoiseFilter`): the share of a new draw in each action's noise and
    /// the draws a decision's sum takes - 1 and 1, white noise. A row with its padding.
    exploration_spread: f32 = 0,
    exploration_noise_share: f32 = 1,
    exploration_noise_terms: u32 = 1,
    _padding_exploration_0: u32 = 0,
    /// The exploration's growth with trouble, a tracking setting (`robot.ExplorationTrouble`, `explore_actions`): the
    /// spread's gain at full trouble and the trouble's scale in metres - 0, none; a row with its padding.
    exploration_trouble_gain: f32 = 0,
    exploration_trouble_scale: f32 = 0.1,
    _padding_trouble_0: u32 = 0,
    _padding_trouble_1: u32 = 0,
    /// The limbs' stiffness share of the physics-rate filter (`filter_actions`), as `action_filter` is the joints'
    /// offsets' (`setActionFilter`); a row with its padding.
    stiffness_filter: f32 = 1,
    _padding_stiffness_filter_0: u32 = 0,
    _padding_stiffness_filter_1: u32 = 0,
    _padding_stiffness_filter_2: u32 = 0,
    /// THE ACTION FILTER AT EACH DECISION (`filter_decision`, the trainer's `filter` and `stiffness_filter`): the
    /// joints' offsets' share and the limbs' stiffnesses' share of the new choice; a row with its padding.
    decision_filter: f32 = 1,
    decision_stiffness_filter: f32 = 1,
    _padding_decision_filter_0: u32 = 0,
    _padding_decision_filter_1: u32 = 0,
    /// A CANDIDATE's SCORE (`score_candidates`): the discount of its rewards from one lookahead decision to the next,
    /// and the cost of losing its reference, in the reward's units, so that a candidate that loses ranks below every
    /// one that does not. A trainer sets both (robotgpu_host's `Sim.setPlanScore`): its policy's own discount -
    /// SuperMimic's 0.983 a decision, the default - and its planners' cost (`robot.PlanningOptions.loss_cost`, the
    /// default's source). Then the decision of a plan whose action the plans give next (`follow_plans`), counted from
    /// the plan's first - its replan's own decision - and what the plans' numbers are (`robot.PlanForm`): whole
    /// actions, or offsets added to the policy's choice. A row.
    plan_discount: f32 = 0.983,
    plan_loss_cost: f32 = (robot.PlanningOptions{}).loss_cost,
    plan_decision: f32 = 0,
    plan_form: robot.PlanForm = .whole_actions,
    /// THE RETURN's POTENTIAL a candidate's score is shaped by (`score_candidates`, `robot.ReturnPotential`): the
    /// reward a decision of the way back forgoes, the rise's seconds and height, the walk's speed, the turn's rate,
    /// and the two distances the turn left is blended between - `Sim.setPlanScore` sets them from the planners'. Two
    /// rows with their padding.
    potential_reward_per_decision: f32 = (robot.ReturnPotential{}).reward_per_decision,
    potential_rise_seconds: f32 = (robot.ReturnPotential{}).rise_seconds,
    potential_rise_height: f32 = (robot.ReturnPotential{}).rise_height,
    potential_walk_speed: f32 = (robot.ReturnPotential{}).walk_speed,
    potential_turn_rate: f32 = (robot.ReturnPotential{}).turn_rate,
    potential_near_distance: f32 = (robot.ReturnPotential{}).near_distance,
    potential_far_distance: f32 = (robot.ReturnPotential{}).far_distance,
    _padding_potential_0: u32 = 0,
    /// THE WAY THE ROOT FACES IN ITS OWN FRAME (robot_track's `Fleet.root_facing`, `setRootFacing`): what a world's
    /// heading along the floor is read along for its gap from home (`judge_tracking`, `robot.returnGapOf`). Three
    /// scalars, as gravity is; a row with its padding.
    root_facing_x: f32 = 1,
    root_facing_y: f32 = 0,
    root_facing_z: f32 = 0,
    _padding_root_facing_0: u32 = 0,
    /// WHETHER THIS DECISION's CHOICES HAVE A FLOW's CORRECTION to take (`add_flow_corrections`): the learner's flow
    /// actor wrote one for every acting world into `flow_corrections`. Then whether the policy's inputs hold the ROOT
    /// TARGET in their slots (`policy_inputs`, `robot.root_target_size`) - where the goal's reference root is, seen
    /// from the character's - or zeros (`Sim.setRootTarget`). A row with its padding.
    flow_corrections: Switch = .disabled,
    root_target: Switch = .disabled,
    _padding_flow_corrections_1: u32 = 0,
    _padding_flow_corrections_2: u32 = 0,
    /// THE WORLDS COMMANDED BY POSE, a row with its padding (`setPoseCommandWorlds`): `pose_command_worlds` worlds from
    /// `first_pose_world` - a student's lane, the learner's first characters, which a planner's candidates may sit
    /// before - each joint's target its command placed in its range (`robot.PoseCommandRange`), with no reference under
    /// it (`reference_targets`), reached along a ramp through each decision (`filter_actions`).
    ///
    /// And WHETHER A STUDENT ACTS IN THEM AT THIS DECISION (`lane_student_acts`, the host's `Sim.correctWithFlow`):
    /// the policy has chosen for each of them, in a tracker's form and from the world's own state, and the decision's
    /// correction replaces its choice with the student's action (`add_flow_corrections`). The policy's choice there
    /// is then the teacher's decision at a state the student reached: kept, and recorded as what the student is
    /// taught there (`studentActsIn`).
    ///
    /// And THE BOUND THE POLICY's READING OF THEIR ACTION BEFORE IS HELD IN (`lane_action_hold`,
    /// `setLaneActionHold`): a world commanded by pose can stand far from its reference, its action before in a
    /// tracker's form several times a tracker's own. The policy reads each joint's number held inside this bound
    /// (`robot.heldActionBefore`, `policy_actions_before`), the size of the trackers' own actions, which a trainer's
    /// host measures and sets each round. Zero reads them all as zero.
    first_pose_world: u32 = 0,
    pose_command_worlds: u32 = 0,
    lane_student_acts: Switch = .disabled,
    lane_action_hold: f32 = 0,
    /// THE WINDOW's DECISION A RECORDED DECISION IS KEPT AT (nablamimic's N3b; `keep_step_start`, `keep_step_taken`),
    /// and THE RECORD's STEP A STEP's BACKWARD READS (`backward_place`; `remake_step_start` and the decision's
    /// backward), a row with its padding: each recorded physics step kept at the record's step `recorded_decision`
    /// times `decision_physics_steps`, plus the steps its decision has taken (`decision_steps`) - robot_track's
    /// `DecisionRecord.steps` of the window's decision - and each step taken back from the place its host names. Set by
    /// whoever records or takes back (`CpuTwin.runRecordedDecision`, `robotgpu_host.Sim.submitRecordedDecision`).
    recorded_decision: u32 = 0,
    backward_place: u32 = 0,
    _padding_recorded_decision_1: u32 = 0,
    _padding_recorded_decision_2: u32 = 0,
    /// THE MOST A FLOOR CONTACT's STIFFNESS TERM MAY ASK, in m/s^2 (robot.zig's `contactRecoveryCap`:
    /// `max_recovery_velocity` of separation per step), a row with its padding: geometry arriving late can bury a
    /// contact deep, and its stiffness alone would fire it apart in one step, so the projection holds the term within
    /// it (`project_constraints`) as robot.zig's `projectConstraints` does - a joint limit's row is not held. Set from
    /// the model (`of`); the largest float, no hold, where nothing set it.
    contact_recovery_cap: f32 = zm.floatMax(f32),
    _padding_recovery_cap_0: u32 = 0,
    _padding_recovery_cap_1: u32 = 0,
    _padding_recovery_cap_2: u32 = 0,
    /// THE ROBOT's METRES AGAINST THE G1's (robot_track's `Fleet.metres_scale`, `robot.metresScale`), a row with its
    /// padding: SuperMimic's soft fall in the robot's units (`robot.SoftFall.of`), as a decision end's termination
    /// reads it (`soft_termination_backward`). Set from the fleet's settings (`applyTrackingSettings`).
    metres_scale: f32 = 1,
    _padding_metres_scale_0: u32 = 0,
    _padding_metres_scale_1: u32 = 0,
    _padding_metres_scale_2: u32 = 0,
    /// THE WINDOW's WALK BACK (nablamimic's N4 on the device; robot_track_gradient's `Window.backward`), a row: its
    /// decisions, the decision record's first ones; the objective's discount a decision; whether a fall counts
    /// (SuperMimic's survival); and the value of being alive at a piece's end (the window's `aliveValue`, which the
    /// host takes from the record's trackings). Set by whoever walks a window back (`WindowWalk.applyTo`).
    window_decisions: u32 = 0,
    window_discount: f32 = 0,
    window_counts_survival: Switch = .disabled,
    window_alive_value: f32 = 0,

    /// The options of `model`, as a step reads them.
    pub fn of(model: *const robot.Model) StepOptions {
        const gravity: Vec = model.opt.gravity;
        const options: StepOptions = .{
            .gravity_x = gravity[0],
            .gravity_y = gravity[1],
            .gravity_z = gravity[2],
            .timestep = model.opt.timestep,
            .max_velocity = model.opt.max_velocity,
            .newton_max_iterations = model.opt.solver.max_iterations,
            .newton_tolerance = model.opt.solver.tolerance,
            .constraint_inertia = model.opt.constraint_inertia,
            .newton_line_search_iterations = model.opt.solver.line_search_iterations,
            .newton_line_search_tolerance = model.opt.solver.line_search_tolerance,
            .constraints = if (model.opt.disable_constraints) .disabled else .enabled,
            .warm_start = if (model.opt.warm_start) .enabled else .disabled,
            .contact_recovery_cap = robot.contactRecoveryCap(model),
        };
        return options;
    }

    /// Gravity as a vector, the fourth lane zero.
    pub fn gravityVector(options: StepOptions) Vec {
        const gravity: Vec = .{ options.gravity_x, options.gravity_y, options.gravity_z, 0 };
        return gravity;
    }

    /// THE FLOOR every world stands on, for the steps after: a plane facing up at the height of `ground.plane.point`,
    /// with its friction and margin (`robot.Floor`) - the floor of robot.zig's `pushFloorContacts`, its contacts made
    /// by `floor_contacts`. The device's floor is horizontal: a plane facing any other way is refused.
    pub fn setFloor(options: *StepOptions, ground: robot.Floor) error{FloorNotHorizontal}!void {
        const normal: robot.Vec = ground.plane.normal;
        const faces_up: bool = normal[0] == 0 and normal[1] == 0 and normal[2] == 1;
        if (!faces_up) {
            return error.FloorNotHorizontal;
        }
        options.floor_contacts = .enabled;
        options.floor_height = ground.plane.point[2];
        options.floor_friction = ground.friction;
        options.floor_margin = ground.margin;
    }

    /// THE SERVO every world is driven by, for the steps after: robot.zig's law (`robot.servoTorques`) with `law`'s
    /// spring and bound, toward rest or toward motion (`mode`).
    pub fn setServo(options: *StepOptions, law: robot.ServoLaw, mode: ServoMode) void {
        options.servo = mode;
        options.servo_frequency = law.frequency;
        options.servo_damping = law.damping;
        options.servo_max_acceleration = law.max_acceleration;
    }

    /// How far one unit of a world's action reaches, in radians (robot_track's `action_scale`).
    pub fn setActionScale(options: *StepOptions, scale: f32) void {
        options.action_scale = scale;
    }

    /// The filter's shares (robot_track's `action_filter` and `stiffnessFilter`): how far each world's applied action
    /// moves toward its policy's before each physics step - the joints' offsets by the first, the limbs' stiffnesses
    /// by the second; 1 is no filter.
    pub fn setActionFilter(
        options: *StepOptions,
        offsets_factor: f32,
        stiffness_factor: f32,
    ) void {
        options.action_filter = offsets_factor;
        options.stiffness_filter = stiffness_factor;
    }

    /// Whether each limb's servo is at the stiffness its world's action gives it, for the steps after.
    pub fn setLimbStiffness(options: *StepOptions, limb_stiffness: Switch) void {
        options.limb_stiffness = limb_stiffness;
    }

    /// THE WORLDS COMMANDED BY POSE, for the decisions after (`robot.PoseCommandWorlds`): `worlds.count` worlds from
    /// `worlds.first` (`first_pose_world`, `pose_command_worlds`).
    pub fn setPoseCommandWorlds(options: *StepOptions, worlds: robot.PoseCommandWorlds) void {
        options.first_pose_world = worlds.first;
        options.pose_command_worlds = worlds.count;
    }

    /// THE BOUND A POLICY's READING OF A POSE WORLD's ACTION BEFORE IS HELD IN, for the decisions after
    /// (`lane_action_hold`, `robot.heldActionBefore`): the size of the trackers' own actions, as its caller measured
    /// it - never below zero.
    pub fn setLaneActionHold(options: *StepOptions, bound: f32) void {
        options.lane_action_hold = @max(bound, 0);
    }

    /// The worlds commanded by pose, as `setPoseCommandWorlds` was last given them: what the kernels and the host
    /// ask which worlds they are (`robot.PoseCommandWorlds.holds`).
    pub fn poseCommandWorlds(options: StepOptions) robot.PoseCommandWorlds {
        const worlds: robot.PoseCommandWorlds = .{
            .first = options.first_pose_world,
            .count = options.pose_command_worlds,
        };
        return worlds;
    }

    /// Whether the policy's inputs hold the root target in their slots or zeros (`policy_inputs`), from the next
    /// inputs on.
    pub fn setRootTarget(options: *StepOptions, root_target: bool) void {
        options.root_target = if (root_target) .enabled else .disabled;
    }

    /// The head body the judgement measures, or none (robot_track's `Fleet.head`).
    pub fn setHeadBody(options: *StepOptions, head: ?usize) void {
        options.head_body = if (head) |body| @intCast(body) else no_head_body;
    }

    /// The way the root faces in its own frame (robot_track's `Fleet.root_facing`), for every gap from home judged
    /// after (`judge_tracking`).
    pub fn setRootFacing(options: *StepOptions, root_facing: Vec) void {
        options.root_facing_x = root_facing[0];
        options.root_facing_y = root_facing[1];
        options.root_facing_z = root_facing[2];
    }

    /// The way the root faces in its own frame, as `setRootFacing` set it.
    pub fn rootFacing(options: StepOptions) Vec {
        return vec(options.root_facing_x, options.root_facing_y, options.root_facing_z);
    }

    /// The episode's rules (`EpisodeOptions`), for the decisions after.
    pub fn setEpisodeRules(options: *StepOptions, rules: EpisodeOptions) void {
        options.grace_steps = rules.grace_steps;
        options.aftermath_steps = rules.aftermath_steps;
        options.return_steps = rules.return_steps;
        options.max_steps = rules.max_steps;
        options.aftermath_world_count = rules.aftermath_world_count;
        options.decision_physics_steps = rules.decision_physics_steps;
    }

    /// SuperMimic's curriculum, for the decisions after: whether starts follow it, its returns' discount, the largest
    /// return and its rule (`robot.StartCurriculumRule`), a number each in the uniform.
    pub fn setCurriculum(
        options: *StepOptions,
        curriculum: Switch,
        discount: f32,
        return_scale: f32,
        rule: robot.StartCurriculumRule,
    ) void {
        options.curriculum = curriculum;
        options.curriculum_discount = discount;
        options.curriculum_return_scale = return_scale;
        options.curriculum_return_memory = rule.return_memory;
        options.curriculum_uniform_share = rule.uniform_share;
        options.curriculum_hard_share = rule.hard_share;
        options.curriculum_sharpness = rule.sharpness;
        options.curriculum_history_memory = rule.history_memory;
        options.curriculum_failure_share = rule.failure_share;
        options.curriculum_failure_memory = rule.failure_memory;
        options.curriculum_failure_keep = rule.failure_keep;
    }

    /// The curriculum's rule as the uniform holds it (`setCurriculum`), robot.zig's value again.
    pub fn curriculumRule(options: StepOptions) robot.StartCurriculumRule {
        const rule: robot.StartCurriculumRule = .{
            .uniform_share = options.curriculum_uniform_share,
            .hard_share = options.curriculum_hard_share,
            .sharpness = options.curriculum_sharpness,
            .history_memory = options.curriculum_history_memory,
            .return_memory = options.curriculum_return_memory,
            .failure_share = options.curriculum_failure_share,
            .failure_memory = options.curriculum_failure_memory,
            .failure_keep = options.curriculum_failure_keep,
        };
        return rule;
    }
};

pub const Params = extern struct {
    counts: Counts,
    layout: Layout,
    options: StepOptions = .{},
};

/// Refuse, at compile time, an ARRAY anywhere inside a uniform's struct: a uniform buffer's layout rules align every
/// array element to 16 bytes, so `[3]u32` at offset 52 is invalid there even though Zig lays it out packed - the
/// SPIR-V validator rejects the module. Scalars and nested structs of whole 16-byte rows are what a uniform holds.
fn requireNoArraysInUniform(comptime Struct: type) void {
    // Every field of the layout's every array visited: more than Zig's default budget.
    @setEvalBranchQuota(100_000);
    for (@typeInfo(Struct).@"struct".field_names) |field_name| {
        const FieldType: type = @FieldType(Struct, field_name);
        switch (@typeInfo(FieldType)) {
            .array => @compileError("uniform field `" ++ field_name ++ "` is an array: use scalar fields"),
            .@"struct" => requireNoArraysInUniform(FieldType),
            else => {},
        }
    }
}

comptime {
    requireNoArraysInUniform(Params);
    // Every array's place is one 16-byte row, so a layout of them is packed as a uniform expects; `Params` is a whole
    // number of rows.
    const arrays_are_rows: bool = @sizeOf(WorldArray(.world_f, .single)) == 16 and
        @sizeOf(ModelTable(.model_u, .single)) == 16 and
        @sizeOf(SharedArray(.io, .single)) == 16;
    if (!arrays_are_rows) {
        @compileError("WorldArray, ModelTable and SharedArray must be 16 bytes");
    }
    if (@sizeOf(Params) % 16 != 0) {
        @compileError("Params must be a whole number of 16-byte rows");
    }
}

/// How many elements each arena may hold: `robotgpu_sizes`' lengths unless a caller - a test - says less.
pub const Capacities = struct {
    world_f: u32 = sizes.world_f,
    world_u: u32 = sizes.world_u,
    efc_f: u32 = sizes.efc_f,
    model_u: u32 = sizes.model_u,
    model_f: u32 = sizes.model_f,
    io: u32 = sizes.io,
};

/// A layout that does not fit its arena, by the arena's name.
pub const LayoutError = error{
    /// `world_f`: the per-world state of this many worlds of this model needs more floats than the arena holds.
    WorldStateTooSmall,
    /// `world_u`: the per-world integers of this many worlds need more words than the arena holds.
    WorldIntegersTooSmall,
    /// `efc_f`: the constraint rows of this many worlds of this model need more floats than the arena holds.
    ConstraintRowsTooSmall,
    /// `model_u`: this model's topology and index tables need more words than the arena holds.
    ModelTablesTooSmall,
    /// `model_f`: this model's real-valued constants need more floats than the arena holds.
    ModelConstantsTooSmall,
    /// `io`: the shared state - the curriculum's bins - needs more floats than the arena holds.
    HostWindowTooSmall,
};

/// Four-number alignment: every array's start and every world's block.
fn padToVector(numbers: u32) u32 {
    return (numbers + 3) / 4 * 4;
}

/// Place the arrays of `arena`'s layout one after another from the arena's start, each block padded to four numbers -
/// a per-world array once per world, a model table once - and say whether they fit the arena's `capacity`. The check
/// comes before any offset is narrowed to 32 bits, so nothing is clamped; and each array's type must name `arena` as
/// its home, so an array declared in another arena's layout does not compile.
fn placeArrays(
    comptime arena: Arena,
    out_layout: *Layout,
    counts: Counts,
    capacity: u32,
) bool {
    const ArenaLayout: type = @FieldType(Layout, @tagName(arena));
    const arena_layout: *ArenaLayout = &@field(out_layout, @tagName(arena));
    var next_free: u64 = 0;
    inline for (@typeInfo(ArenaLayout).@"struct".field_names) |array_name| {
        const ArrayType: type = @FieldType(ArenaLayout, array_name);
        const in_its_own_arena: bool = ArrayType.home == arena;
        if (!in_its_own_arena) {
            @compileError("`" ++ array_name ++ "` sits in the layout of " ++ @tagName(arena) ++
                ", but its type lives in " ++ @tagName(ArrayType.home));
        }
        const numbers: u32 = ArrayType.item_kind.numbersPerCopy(counts);
        const stride: u32 = padToVector(numbers);
        const copies: u32 = if (ArrayType.per_world) counts.world_count else 1;
        const end: u64 = next_free + @as(u64, stride) * copies;
        const fits_arena: bool = end <= capacity;
        if (!fits_arena) {
            return false;
        }
        // `next_free` <= `end` <= `capacity`, a u32: the offset fits.
        const placed: ArrayType = .{ .offset = @intCast(next_free), .stride = stride, .count = numbers };
        @field(arena_layout, array_name) = placed;
        next_free = end;
    }
    return true;
}

/// HOW FAR ARENA `arena` REACHES in `layout` for `counts`: the end of its last array - every world's block counted for
/// a per-world array, the one copy for a shared one. Everything a simulation holds in that arena lies below it: what a
/// caller reads or uploads to take every world's state at once, and what the arena must hold at least.
pub fn arenaEnd(layout: Layout, counts: Counts, comptime arena: Arena) u32 {
    const ArenaLayout: type = @FieldType(Layout, @tagName(arena));
    const arena_layout: ArenaLayout = @field(layout, @tagName(arena));
    var used_end: u32 = 0;
    inline for (@typeInfo(ArenaLayout).@"struct".field_names) |array_name| {
        const ArrayType: type = @FieldType(ArenaLayout, array_name);
        const array: ArrayType = @field(arena_layout, array_name);
        const copies: u32 = if (ArrayType.per_world) counts.world_count else 1;
        const array_end: u32 = array.offset + array.stride * copies;
        used_end = @max(used_end, array_end);
    }
    return used_end;
}

/// THE LAYOUT FOR A MODEL'S COUNTS: each arena's arrays placed in their declared order (`placeArrays`) - the
/// per-world ones once per world, the model's tables and the shared arrays once - every block padded to four numbers,
/// and an arena too small for its arrays refused by name.
pub fn layoutFor(counts: Counts, capacities: Capacities) LayoutError!Layout {
    var layout: Layout = .{};
    const world_state_fits: bool = placeArrays(.world_f, &layout, counts, capacities.world_f);
    if (!world_state_fits) {
        return LayoutError.WorldStateTooSmall;
    }
    const world_integers_fit: bool = placeArrays(.world_u, &layout, counts, capacities.world_u);
    if (!world_integers_fit) {
        return LayoutError.WorldIntegersTooSmall;
    }
    const constraint_rows_fit: bool = placeArrays(.efc_f, &layout, counts, capacities.efc_f);
    if (!constraint_rows_fit) {
        return LayoutError.ConstraintRowsTooSmall;
    }
    const model_tables_fit: bool = placeArrays(.model_u, &layout, counts, capacities.model_u);
    if (!model_tables_fit) {
        return LayoutError.ModelTablesTooSmall;
    }
    const model_constants_fit: bool = placeArrays(.model_f, &layout, counts, capacities.model_f);
    if (!model_constants_fit) {
        return LayoutError.ModelConstantsTooSmall;
    }
    const host_window_fits: bool = placeArrays(.io, &layout, counts, capacities.io);
    if (!host_window_fits) {
        return LayoutError.HostWindowTooSmall;
    }
    return layout;
}

// ==================================================================================================================
// PACKING A MODEL
// ==================================================================================================================
//
// A robot.zig model turned into the arenas' model images, on the host, once per model: its counts (`countsOf`), its
// topology into `model_u` and its constants into `model_f` (`pack`).

/// A geom's type, MUJOCO'S NUMBERING (`mjtGeom`) - the numbers MuJoCo Warp's collision dispatch reads - packed in
/// `geom_type`. robot.zig's shapes map onto it (`geomType`); a convex hull is MuJoCo's convex mesh.
pub const GeomType = enum(u32) {
    plane = 0,
    height_field = 1,
    sphere = 2,
    capsule = 3,
    ellipsoid = 4,
    cylinder = 5,
    box = 6,
    mesh = 7,
};

/// A robot.zig shape's MuJoCo geom type.
fn geomType(shape: robot.GeomShape) GeomType {
    return switch (shape) {
        .sphere => .sphere,
        .box => .box,
        .capsule => .capsule,
        .cylinder => .cylinder,
        .hull => .mesh,
    };
}

comptime {
    // A joint's type is packed as robot.zig's own tag, which must be MuJoCo's numbering (`mjtJoint`) - the numbers
    // MuJoCo Warp's kernels switch on: free 0, ball 1, slide 2, hinge 3.
    const in_mujoco_order: bool = @backingInt(robot.JointType.free) == 0 and @backingInt(robot.JointType.ball) == 1 and
        @backingInt(robot.JointType.slide) == 2 and @backingInt(robot.JointType.hinge) == 3;
    if (!in_mujoco_order) {
        @compileError("robot.JointType must stay in MuJoCo's order: free, ball, slide, hinge");
    }
}

/// THE PER-WORLD STATE OF `world_f`, in the order `layoutFor` places it: the generalized vectors, then what each body,
/// dof and geom derives (smooth dynamics' arrays - the constraint and contact arrays join with their stages). The
/// arrays carry MuJoCo Warp's `Data` names as their own. Where the form differs: the spatial inertias (`body_inertias`,
/// `composite_inertias`) are robot.zig's - `diag`, `off`, `h` and the mass, as the model's `body_local_inertia` is -
/// where MuJoCo keeps ten numbers. The dofs of `body`'s chain - its own and every ancestor's - by walking up its
/// parents.
fn chainLength(model: *const robot.Model, body: u32) u32 {
    var dofs_on_chain: u32 = 0;
    var ancestor: u32 = body;
    while (ancestor != 0) {
        dofs_on_chain += model.body_dof_count[ancestor];
        ancestor = model.body_parent[ancestor];
    }
    return dofs_on_chain;
}

/// The bodies from the root down to `body`, the world excluded - a branch's length when `body` is a leaf.
fn bodyDepth(model: *const robot.Model, body: u32) u32 {
    var depth: u32 = 0;
    var ancestor: u32 = body;
    while (ancestor != 0) {
        depth += 1;
        ancestor = model.body_parent[ancestor];
    }
    return depth;
}

/// Whether `body` is a LEAF of the tree - no body below it. Bodies are depth-first (robot.zig's `countSubtrees`), so a
/// leaf is a body whose subtree is itself alone.
fn isLeaf(model: *const robot.Model, body: u32) bool {
    return body != 0 and model.body_subtree_count[body] == 1;
}

/// A model's counts at `world_count` worlds, read from the model itself - `chain_dof_count` summed over its bodies'
/// chains, and the branches over its leaves.
pub fn countsOf(model: *const robot.Model, nworld: u32) Counts {
    var chain_entries: u32 = 0;
    var branch_count: u32 = 0;
    var branch_bodies: u32 = 0;
    var limited_joints: u32 = 0;
    for (model.joint_range) |range| {
        limited_joints += @intFromBool(range != null);
    }
    var floor_slots: u32 = 0;
    for (model.geom_shape, model.geom_body) |shape, geom_body| {
        if (geom_body != robot.world_body) {
            floor_slots += robot.floorSlotsOf(shape);
        }
    }
    var longest_chain: u32 = 0;
    var body: u32 = 0;
    while (body < model.body_count) : (body += 1) {
        chain_entries += chainLength(model, body);
        longest_chain = @max(longest_chain, chainLength(model, body));
        if (isLeaf(model, body)) {
            branch_count += 1;
            branch_bodies += bodyDepth(model, body);
        }
    }
    const counts: Counts = .{
        .world_count = nworld,
        .body_count = model.body_count,
        .joint_count = model.joint_count,
        .coordinate_count = model.coordinate_count,
        .dof_count = model.dof_count,
        .geom_count = model.geom_count,
        .actuator_count = model.actuator_count,
        .activation_count = model.activation_count,
        .mass_entry_count = model.mass_entry_count,
        .chain_dof_count = chain_entries,
        .site_count = model.site_count,
        .branch_count = branch_count,
        .branch_body_count = branch_bodies,
        .limited_joint_count = limited_joints,
        .limit_candidate_count = 2 * limited_joints,
        .floor_slot_count = floor_slots,
        // Every limit candidate a row, and four a floor slot - a contact's friction pyramid, MuJoCo's for `condim` 3.
        .constraint_capacity = 2 * limited_joints + 4 * floor_slots,
        // A limit's row has one nonzero, its joint's dof; a contact's, every dof of its body's chain.
        .row_nonzero_capacity = @max(@intFromBool(limited_joints > 0), if (floor_slots > 0) longest_chain else 0),
        // A policy's action reaches every dof but the free root's - a policy cannot push on the world - and then each
        // limb's stiffness.
        .action_count = _u32(robot.actionSize(model)) + model.limb_count,
        .limb_count = model.limb_count,
        .root_body = robot.rootBody(model),
    };
    return counts;
}

/// AN ACTUATOR'S ACTIVATION DYNAMICS, as `actuator_dynamics` numbers them: robot.zig's `Activation` without its
/// parameters - the time constant has a table of its own (`actuator_time_constant`). `activationDynamicsOf` gives
/// a robot.zig dynamics its number, through a switch the compiler checks is exhaustive.
pub const ActivationDynamics = enum(u32) {
    none = 0,
    integrator = 1,
    filter = 2,
    filter_exact = 3,
};

/// An actuator's dynamics as the device numbers them. The switch is exhaustive, so a kind of dynamics robot.zig gains
/// fails the build here instead of reaching the device unnumbered.
pub fn activationDynamicsOf(activation: robot.Activation) ActivationDynamics {
    return switch (activation) {
        .none => .none,
        .integrator => .integrator,
        .filter => .filter,
        .filter_exact => .filter_exact,
    };
}

/// THE MODEL'S TOPOLOGY, PACKED into `model_u` - an image of the arena - at `tables`' places: robot.zig's own index
/// tables copied, and each body's dof chain derived - the root's dofs first, the body's own last, as the motion of a
/// body is built from its ancestors' outward:
///
///     body 3 (shin), its ancestors 1 (pelvis, a free joint: dofs 0-5) and 2 (thigh, a ball: dofs 6-8):
///     chain [0 1 2 3 4 5 | 6 7 8 | 9]        mask: bits 0 to 9 set
fn packTopology(
    model: *const robot.Model,
    tables: ModelTablesLayout,
    model_u: []u32,
) void {
    tables.body_parent.fill(model_u, model.body_parent);
    tables.body_subtree_count.fill(model_u, model.body_subtree_count);
    tables.body_root.fill(model_u, model.body_root);
    tables.body_first_joint.fill(model_u, model.body_first_joint);
    tables.body_joint_count.fill(model_u, model.body_joint_count);
    tables.body_first_dof.fill(model_u, model.body_first_dof);
    tables.body_dof_count.fill(model_u, model.body_dof_count);
    for (model.joint_type, 0..) |joint_type, joint| {
        model_u[tables.joint_type.at(@intCast(joint))] = @backingInt(joint_type);
    }
    tables.joint_body.fill(model_u, model.joint_body);
    tables.joint_first_coordinate.fill(model_u, model.joint_first_coordinate);
    tables.joint_first_dof.fill(model_u, model.joint_first_dof);
    tables.dof_parent.fill(model_u, model.dof_parent);
    tables.dof_body.fill(model_u, model.dof_body);
    tables.dof_limb.fill(model_u, model.dof_limb);
    model_u[tables.has_dof_damping.at(0)] = @intFromBool(model.has_dof_damping);
    // The actuators: their joints, their activations, their dynamics, and whether they clamp.
    tables.actuator_target.fill(model_u, model.actuator_target);
    tables.actuator_activation_index.fill(model_u, model.actuator_activation_index);
    for (model.actuator_activation_dynamics, model.actuator_control_range, model.actuator_force_range, 0..) |
        dynamics,
        control_range,
        force_range,
        actuator,
    | {
        const actuator_index: u32 = @intCast(actuator);
        const dynamics_number: u32 = @backingInt(activationDynamicsOf(dynamics));
        model_u[tables.actuator_dynamics.at(actuator_index)] = dynamics_number;
        model_u[tables.actuator_control_limited.at(actuator_index)] = @intFromBool(control_range != null);
        model_u[tables.actuator_force_limited.at(actuator_index)] = @intFromBool(force_range != null);
    }
    // The transpose: dof by dof, the joint actuators acting on each, in actuator order.
    var listed: u32 = 0;
    var transposed_dof: u32 = 0;
    while (transposed_dof < model.dof_count) : (transposed_dof += 1) {
        const first_listed: u32 = listed;
        for (model.actuator_kind, model.actuator_dof, 0..) |kind, actuator_dof, actuator| {
            if (kind == .joint and actuator_dof == transposed_dof) {
                model_u[tables.dof_actuators.at(listed)] = @intCast(actuator);
                listed += 1;
            }
        }
        model_u[tables.dof_first_actuator.at(transposed_dof)] = first_listed;
        model_u[tables.dof_actuator_count.at(transposed_dof)] = listed - first_listed;
    }
    tables.dof_joint.fill(model_u, model.dof_joint);
    tables.mass_row_entry_count.fill(model_u, model.mass_row_entry_count);
    tables.mass_row_start.fill(model_u, model.mass_row_start);
    tables.mass_entry_column.fill(model_u, model.mass_entry_column);
    // The chains: each body's ancestors from the root down, then the body, each contributing its dofs in order. The
    // masks start as zeros (`pack` zeroes the image) and gain a bit per chain dof.
    const words_per_mask: u32 = maskWords(model.dof_count);
    var next_chain_entry: u32 = 0;
    var body: u32 = 0;
    while (body < model.body_count) : (body += 1) {
        const chain_entries: u32 = chainLength(model, body);
        model_u[tables.body_chain_start.at(body)] = next_chain_entry;
        model_u[tables.body_chain_length.at(body)] = chain_entries;
        // No dof has a place in the chain until the walk below gives it one.
        var unplaced_dof: u32 = 0;
        while (unplaced_dof < model.dof_count) : (unplaced_dof += 1) {
            model_u[tables.body_chain_place.at(body * model.dof_count + unplaced_dof)] = no_chain_place;
        }
        // Walk up from the body, filling the chain from its end, so the root's dofs land first.
        var chain_fill_end: u32 = next_chain_entry + chain_entries;
        var ancestor: u32 = body;
        while (ancestor != 0) {
            const dof_count: u32 = model.body_dof_count[ancestor];
            const first_dof: u32 = model.body_first_dof[ancestor];
            chain_fill_end -= dof_count;
            var dof_offset: u32 = 0;
            while (dof_offset < dof_count) : (dof_offset += 1) {
                const dof: u32 = first_dof + dof_offset;
                model_u[tables.chain_dofs.at(chain_fill_end + dof_offset)] = dof;
                const place_in_chain: u32 = chain_fill_end - next_chain_entry + dof_offset;
                model_u[tables.body_chain_place.at(body * model.dof_count + dof)] = place_in_chain;
                const mask_word_at: u32 = tables.body_ancestor_mask.at(body * words_per_mask + dof / 32);
                const dof_bit: u32 = @as(u32, 1) << @intCast(dof % 32);
                model_u[mask_word_at] |= dof_bit;
            }
            ancestor = model.body_parent[ancestor];
        }
        next_chain_entry += chain_entries;
    }
    // The branches: each leaf's bodies from the root down, filled from the leaf up, leaves in body order (MJW's).
    var next_branch_entry: u32 = 0;
    var branch_index: u32 = 0;
    var leaf: u32 = 0;
    while (leaf < model.body_count) : (leaf += 1) {
        if (!isLeaf(model, leaf)) {
            continue;
        }
        model_u[tables.body_branch_start.at(branch_index)] = next_branch_entry;
        const depth: u32 = bodyDepth(model, leaf);
        var branch_fill_at: u32 = next_branch_entry + depth;
        var ancestor: u32 = leaf;
        while (ancestor != 0) {
            branch_fill_at -= 1;
            model_u[tables.body_branches.at(branch_fill_at)] = ancestor;
            ancestor = model.body_parent[ancestor];
        }
        next_branch_entry += depth;
        branch_index += 1;
    }
    model_u[tables.body_branch_start.at(branch_index)] = next_branch_entry;
}

/// A geom's size in MuJoCo's convention, four floats: a sphere [r], a box its half-extents, a capsule and a cylinder
/// [r, half-height]; a convex hull none yet (its vertices join with convex collision).
fn geomSize(shape: robot.GeomShape) Vec {
    return switch (shape) {
        .sphere => |sphere| .{ sphere.radius, 0, 0, 0 },
        .box => |box| .{ box.half_extent[0], box.half_extent[1], box.half_extent[2], 0 },
        .capsule => |capsule| .{ capsule.radius, capsule.half_height, 0, 0 },
        .cylinder => |cylinder| .{ cylinder.radius, cylinder.half_height, 0, 0 },
        .hull => .{ 0, 0, 0, 0 },
    };
}

/// THE FLOOR SLOTS, laid out in robot.zig's contact order: `makeConstraints` sorts contacts before making their rows
/// (`contactBefore`: the first body, the second, then the contact's key, geom << 3 | slot) - for the floor, by the
/// geom's body, then the geom, then the slot. Laid out so, the device's rows come in robot.zig's order for any model,
/// whether or not its geoms are numbered in body order. Each moving geom gets its first slot and its count
/// (`robot.floorSlotsOf`), each slot its geom; a geom fixed to the world keeps none - the zeros `pack` starts from -
/// as robot.zig's floor skips it.
fn packFloorSlots(
    model: *const robot.Model,
    tables: ModelTablesLayout,
    model_u: []u32,
) void {
    var next_floor_slot: u32 = 0;
    var body: u32 = 0;
    while (body < model.body_count) : (body += 1) {
        if (body == robot.world_body) {
            continue;
        }
        for (model.geom_shape, model.geom_body, 0..) |shape, geom_body, geom| {
            if (geom_body != body) {
                continue;
            }
            const geom_index: u32 = @intCast(geom);
            const floor_slots: u32 = robot.floorSlotsOf(shape);
            model_u[tables.geom_first_floor_slot.at(geom_index)] = next_floor_slot;
            model_u[tables.geom_floor_slot_count.at(geom_index)] = floor_slots;
            var slot_of_geom: u32 = 0;
            while (slot_of_geom < floor_slots) : (slot_of_geom += 1) {
                model_u[tables.floor_slot_geom.at(next_floor_slot + slot_of_geom)] = geom_index;
            }
            next_floor_slot += floor_slots;
        }
    }
}

/// THE CONSTANTS half of `pack`: every real-valued table of `model_f` (`ModelConstantsLayout` says how each is laid
/// out), and the flags and kinds `model_u` keeps beside them - each joint's limited flag, each geom's type and body,
/// each site's body.
fn packConstants(
    model: *const robot.Model,
    layout: Layout,
    model_u: []u32,
    model_f: []f32,
) void {
    const constants: ModelConstantsLayout = layout.model_f;
    const tables: ModelTablesLayout = layout.model_u;
    constants.reference_joint_positions.fill(model_f, model.reference_joint_positions);
    constants.body_rest_position.fillVectors(model_f, model.body_rest_position);
    constants.body_rest_rotation.fillVectors(model_f, model.body_rest_rotation);
    constants.body_centre_of_mass_offset.fillVectors(model_f, model.body_centre_of_mass_offset);
    for (model.body_local_inertia, 0..) |inertia, body| {
        const first: u32 = constants.body_local_inertia.at(@intCast(body));
        model_f[first..][0..4].* = inertia.diag;
        model_f[first + 4 ..][0..4].* = inertia.off;
        model_f[first + 8 ..][0..4].* = inertia.h;
        model_f[first + 12 ..][0..4].* = .{ inertia.mass, 0, 0, 0 };
    }
    constants.body_mass.fill(model_f, model.body_mass);
    constants.body_subtree_mass.fill(model_f, model.body_subtree_mass);
    constants.joint_local_axis.fillVectors(model_f, model.joint_local_axis);
    constants.joint_local_anchor.fillVectors(model_f, model.joint_local_anchor);
    var limited_joints_packed: u32 = 0;
    for (model.joint_range, 0..) |range, joint| {
        const joint_index: u32 = @intCast(joint);
        const limited: bool = range != null;
        const bounds: [2]f32 = range orelse .{ 0, 0 };
        model_f[constants.joint_range.at(joint_index)..][0..2].* = bounds;
        model_u[tables.jnt_limited.at(joint_index)] = @intFromBool(limited);
        if (limited) {
            model_u[tables.limited_joints.at(limited_joints_packed)] = joint_index;
            limited_joints_packed += 1;
        }
    }
    for (model.joint_limit_softness, model.joint_limit_impedance, 0..) |softness, impedance, joint| {
        const joint_index: u32 = @intCast(joint);
        const softness_at: u32 = constants.joint_limit_softness.at(joint_index);
        model_f[softness_at..][0..2].* = .{ softness.time_const_s, softness.damp_ratio };
        const impedance_at: u32 = constants.joint_limit_impedance.at(joint_index);
        model_f[impedance_at..][0..5].* = .{
            impedance.min,
            impedance.max,
            impedance.width,
            impedance.midpoint,
            impedance.power,
        };
    }
    constants.joint_limit_margin.fill(model_f, model.joint_limit_margin);
    constants.joint_damping.fill(model_f, model.joint_damping);
    constants.joint_stiffness.fill(model_f, model.joint_stiffness);
    constants.joint_reference_position.fill(model_f, model.joint_reference_position);
    constants.actuator_gain.fill(model_f, model.actuator_gain);
    for (model.actuator_bias, model.actuator_activation_dynamics, 0..) |bias, dynamics, actuator| {
        const actuator_index: u32 = @intCast(actuator);
        model_f[constants.actuator_bias.at(actuator_index)..][0..4].* = .{ bias[0], bias[1], bias[2], 0 };
        const time_constant: f32 = switch (dynamics) {
            .none, .integrator => 0,
            .filter, .filter_exact => |filter| filter.time_const_s,
        };
        model_f[constants.actuator_time_constant.at(actuator_index)] = time_constant;
    }
    for (model.actuator_control_range, model.actuator_force_range, 0..) |control_range, force_range, actuator| {
        const actuator_index: u32 = @intCast(actuator);
        const no_range: [2]f32 = .{ 0, 0 };
        model_f[constants.actuator_control_range.at(actuator_index)..][0..2].* = control_range orelse no_range;
        model_f[constants.actuator_force_range.at(actuator_index)..][0..2].* = force_range orelse no_range;
    }
    constants.dof_armature.fill(model_f, model.dof_armature);
    constants.dof_inverse_weight.fill(model_f, model.dof_inverse_weight);
    constants.body_translation_inverse_weight.fill(model_f, model.body_translation_inverse_weight);
    constants.geom_local_position.fillVectors(model_f, model.geom_local_position);
    constants.geom_local_rotation.fillVectors(model_f, model.geom_local_rotation);
    for (model.geom_shape, 0..) |shape, geom| {
        const geom_index: u32 = @intCast(geom);
        model_f[constants.geom_size.at(geom_index)..][0..4].* = geomSize(shape);
        model_u[tables.geom_type.at(geom_index)] = @backingInt(geomType(shape));
    }
    packFloorSlots(model, tables, model_u);
    constants.geom_friction.fill(model_f, model.geom_friction);
    tables.geom_body.fill(model_u, model.geom_body);
    constants.site_local_position.fillVectors(model_f, model.site_local_position);
    constants.site_local_rotation.fillVectors(model_f, model.site_local_rotation);
    tables.site_body.fill(model_u, model.site_body);
}

/// The largest model `newton_solve` holds in workgroup memory (`newton_workgroup_bytes`): the order of its Hessian -
/// Geno has 75 dofs - and its constraint rows. A model beyond either is refused (`ModelError`).
pub const max_newton_dofs: u32 = 76;
pub const max_newton_rows: u32 = 256;

/// What a model may have that the device does not simulate yet - refused by name before anything is packed, so a
/// model never runs on the device with part of its physics silently missing.
pub const ModelError = error{
    /// Tendons: a tendon's length and velocity, its spring and damper, and the actuators that pull on it need kernels
    /// of their own (MJW's `_tendon_velocity`, its tendon passive forces and tendon actuators), which the device does
    /// not have yet. A model with tendons runs on robot.zig.
    TendonsNotSimulated,
    /// Equality constraints need rows the device does not make yet - its joint limits' rows and its floor's contacts'
    /// it does, and solves them in the step. The device's only contacts are its floor's (`Sim.setFloor`), robot.zig's
    /// `pushFloorContacts`: no body touches another. A model whose options disable its constraints
    /// (`opt.disable_constraints`, MuJoCo's `mjDSBL_CONSTRAINT`) steps without any, on robot.zig as on the device.
    ConstraintsNotSimulated,
    /// More dofs than Newton's working set is wide (`max_newton_dofs`): its Hessian and its vectors, in workgroup
    /// memory.
    TooManyDofs,
    /// More rows than Newton's working set holds (`max_newton_rows`), counting the most a world can have
    /// (`Counts.constraint_capacity`: two a limit candidate, four a floor slot) - so no row is ever left out of a
    /// solve.
    TooManyRows,
};

/// The model refused, by name, if it has anything the device does not simulate (`ModelError`) - the first thing a
/// `Sim` does with a model, before a pipe, an arena or an image is made for it.
pub fn refuseUnsimulatedFeatures(model: *const robot.Model) ModelError!void {
    // Each condition returns as soon as it is met, the cheap first: counts and flags, then the rows' capacity, which
    // takes a pass over the model. Joint limits and a floor's contacts the device simulates.
    if (model.tendon_count > 0) {
        return ModelError.TendonsNotSimulated;
    }
    if (model.dof_count > max_newton_dofs) {
        return ModelError.TooManyDofs;
    }
    if (model.opt.disable_constraints) {
        return;
    }
    if (model.equality_count > 0) {
        return ModelError.ConstraintsNotSimulated;
    }
    const one_world: Counts = countsOf(model, 1);
    if (one_world.constraint_capacity > max_newton_rows) {
        return ModelError.TooManyRows;
    }
}

/// THE JUDGEMENT's WEIGHTS, robot.zig's: the tracker's reward weights, SuperMimic's scales and the termination's
/// limits.
pub const JudgementWeights = robot.JudgementWeights;

/// THE JUDGEMENT's WEIGHTS AS NUMBERS, in the table's order: the tracker's reward weights' fields, then SuperMimic's
/// scales', each in its declared order - the one mapping the image (`writeJudgementWeights`), the host's upload
/// (`Sim.setJudgementWeights`) and the device's read (`loadJudgementWeights`) all follow.
pub fn judgementNumbers(weights: JudgementWeights, out: *[judgement_number_count]f32) void {
    inline for (@typeInfo(robot.RewardWeights).@"struct".field_names, 0..) |field_name, index| {
        out[index] = @field(weights.reward_weights, field_name);
    }
    const scales_at: usize = f32FieldCount(robot.RewardWeights);
    inline for (@typeInfo(robot.SuperMimicScales).@"struct".field_names, 0..) |field_name, index| {
        out[scales_at + index] = @field(weights.scales, field_name);
    }
    const termination_at: usize = scales_at + f32FieldCount(robot.SuperMimicScales);
    const termination_info = @typeInfo(robot.Termination).@"struct";
    comptime var limit: usize = 0;
    inline for (termination_info.field_names, termination_info.field_types) |field_name, field_type| {
        if (field_type == f32) {
            out[termination_at + limit] = @field(weights.termination, field_name);
            limit += 1;
        }
    }
}

/// THE JUDGEMENT's WEIGHTS WRITTEN into a model image: the tracker's reward weights, then SuperMimic's scales, each
/// struct's fields in their declared order - the one mapping `loadJudgementWeights` reads back. `pack` writes the
/// defaults; a tracker writes its task's (`CpuTwin.setJudgementWeights`, the host's `Sim`).
pub fn writeJudgementWeights(
    constants: ModelConstantsLayout,
    model_f: []f32,
    weights: JudgementWeights,
) void {
    var numbers: [judgement_number_count]f32 = undefined;
    judgementNumbers(weights, &numbers);
    for (numbers, 0..) |number, index| {
        model_f[constants.judgement_weights.at(@intCast(index))] = number;
    }
}

/// THE MODEL, PACKED for the GPU into images of its two arenas at `layout`'s places - both images zeroed first, so
/// every padding number is zero and a packed model is the same bytes every time - its topology into `model_u`
/// (`packTopology`) and its constants into `model_f` (`packConstants`). Once per model, on the host.
pub fn pack(
    model: *const robot.Model,
    layout: Layout,
    model_u: []u32,
    model_f: []f32,
) void {
    @memset(model_u, 0);
    @memset(model_f, 0);
    packTopology(model, layout.model_u, model_u);
    packConstants(model, layout, model_u, model_f);
    writeJudgementWeights(layout.model_f, model_f, .{});
    model_f[layout.model_f.character_weight.at(0)] = robot.characterWeight(model);
    model_f[layout.model_f.character_mass.at(0)] = robot.characterMass(model);
}

/// ONE CLIP AS THE DEVICE TAKES IT: `frame_count` frames, each the model's `coordinate_count` coordinates in a row -
/// the pose `robot.applyAction` reads (`clip.pose(frame)[root_len..]`), the caller making the rows from its clip.
pub const ClipPoses = struct {
    poses: []const f32,
    frame_count: u32,
    /// The seconds between two frames: a reset world's velocities are its start frame's difference over it.
    /// Required: a forgotten frame time would give every reset world infinite velocities.
    frame_time: f32,
    /// The clip's curriculum bins and each bin's frames (the fleet's `bins_start` and `binFrames`); 0 and 0 for a run
    /// without a curriculum.
    curriculum_bins: u32 = 0,
    bin_frames: u32 = 0,
    /// The reference's half of the observation at each frame (robot_track's `Fleet.clipReferenceFeatures`):
    /// `localSize` numbers a frame, frame after frame - or none, for a simulator whose worlds are never observed,
    /// which leaves that half zero.
    reference_features: []const f32 = &.{},
    /// The reference's bodies at each frame, for the judgement (robot_track's `Fleet.clipReferenceBodies`):
    /// `robot.reference_body_numbers` numbers a body, every body, frame after frame - given with the features, or
    /// neither.
    reference_bodies: []const f32 = &.{},
    /// The clip's frames a fallen start may lie at (the fleet's `lying_frames` that are this clip's, in their order):
    /// the clips' together, in clip order, are the device's table of lying frames (`lying_frame_clip`). None for a
    /// clip that does not lie, or a run without fallen starts.
    lying_frames: []const u32 = &.{},
};

/// `counts` with the clips' sizes: how many, their frames together, and their lying frames together.
pub fn countsWithClips(counts: Counts, clips: []const ClipPoses) Counts {
    var frame_total: u32 = 0;
    var lying_frame_total: u32 = 0;
    var clips_with_features: usize = 0;
    for (clips) |clip| {
        frame_total += clip.frame_count;
        lying_frame_total += @intCast(clip.lying_frames.len);
        if (clip.reference_features.len > 0) {
            clips_with_features += 1;
        }
    }
    assertf(lying_frame_total <= robot.LyingFrame.table_most, @src(), "countsWithClips: {d} lying frames", .{
        lying_frame_total,
    });
    // The reference's tables for every clip or for none: one table each, its rows the clips' frames; a clip observed is
    // a clip judged, so its features and its bodies come together.
    for (clips, 0..) |clip, clip_index| {
        const together: bool = (clip.reference_features.len > 0) == (clip.reference_bodies.len > 0);
        assertf(together, @src(), "countsWithClips: clip {d} has its reference's features or bodies, not both", .{
            clip_index,
        });
    }
    const every_or_none: bool = clips_with_features == 0 or clips_with_features == clips.len;
    assertf(every_or_none, @src(), "countsWithClips: {d} of {d} clips carry reference features", .{
        clips_with_features,
        clips.len,
    });
    var with_clips: Counts = counts;
    with_clips.clip_count = @intCast(clips.len);
    with_clips.clip_frame_total = frame_total;
    with_clips.lying_frame_total = lying_frame_total;
    var bin_total: u32 = 0;
    for (clips) |clip| {
        bin_total += clip.curriculum_bins;
    }
    with_clips.curriculum_bin_total = bin_total;
    with_clips.reference_feature_frames = if (clips_with_features > 0) frame_total else 0;
    return with_clips;
}

/// THE SHAPES A SIMULATOR IS MADE WITH, beside its model and its clips (`countsWithShape`): its planners' plans
/// (`robot.PlanShape`), whether each world keeps a pose record beside its record, the two pose commands a pose student
/// learns from (`pose_records`, `Counts.record_pose_command_numbers`), and the physics steps of each world's step
/// record (nablamimic's N3b, `Counts.recorded_step_count`): a window's decisions times a decision's physics steps, 0
/// for none. All three size its worlds' arrays, so all three are fixed when it is made.
pub const SimShape = struct {
    plan: robot.PlanShape = .{},
    records_pose_commands: bool = false,
    recorded_steps: u32 = 0,
    /// The decisions of each world's decision record (`Counts.recorded_decision_count`): a window's decisions, 0 for
    /// none.
    recorded_decisions: u32 = 0,
    /// Whether each recorded step keeps Newton's answer, the walk putting it back in place of solving again
    /// (`Counts.keeps_newton_answers`; robotgpu_plan.md v9's A5). A step record's, so `recorded_steps` above 0.
    keeps_newton_answers: bool = false,
};

/// THE COUNTS WITH A RUN's SHAPE (`SimShape`), before the layout is made from them: the plan's knots and horizon in
/// place of the counts' own - the knots size every world's plan (`plan_knot_numbers`), two knots at least and a
/// horizon of a decision at least, a plan being a line over some time - the pose records' commands, the joints'
/// numbers of each or none (`pose_record_floats`), and the step record's physics steps (`step_record_coordinates`
/// and its kin).
pub fn countsWithShape(counts: Counts, shape: SimShape) Counts {
    const plan: robot.PlanShape = shape.plan;
    const is_line: bool = plan.knot_count >= 2 and plan.horizon >= 1;
    assertf(is_line, @src(), "a plan of {d} knots over {d} decisions: a plan is a line, over some time", .{
        plan.knot_count,
        plan.horizon,
    });
    var with_shape: Counts = counts;
    with_shape.plan_knot_count = plan.knot_count;
    with_shape.plan_horizon = plan.horizon;
    const joint_numbers: u32 = counts.action_count - counts.limb_count;
    with_shape.record_pose_command_numbers = if (shape.records_pose_commands) joint_numbers else 0;
    with_shape.recorded_step_count = shape.recorded_steps;
    // A decision record's ends are read back through the tree in the step backward's arrays, which a step record sizes.
    const decisions_have_steps: bool = shape.recorded_decisions == 0 or shape.recorded_steps > 0;
    assertf(decisions_have_steps, @src(), "a decision record of {d} decisions without a step record", .{
        shape.recorded_decisions,
    });
    with_shape.recorded_decision_count = shape.recorded_decisions;
    // Newton's answers are kept in a step record's steps, so there must be steps to keep them in.
    const answers_have_steps: bool = !shape.keeps_newton_answers or shape.recorded_steps > 0;
    assertf(answers_have_steps, @src(), "Newton's answers kept without a step record", .{});
    with_shape.keeps_newton_answers = @intFromBool(shape.keeps_newton_answers);
    return with_shape;
}

/// THE CLIPS PACKED into the model's images: each clip's first frame among all the clips' frames and its frame count
/// (`model_u`), and every frame's coordinates, frame after frame and clip after clip (`model_f`), then the table of
/// lying frames (`model_u`) - at the places `layout` gives them, its counts holding the clips' (`countsWithClips`).
/// Every clip has a frame at least.
pub fn packClips(
    clips: []const ClipPoses,
    counts: Counts,
    layout: Layout,
    model_u: []u32,
    model_f: []f32,
) void {
    const tables: ModelTablesLayout = layout.model_u;
    const constants: ModelConstantsLayout = layout.model_f;
    const coordinate_count: u32 = counts.coordinate_count;
    var first_frame: u32 = 0;
    var first_bin: u32 = 0;
    for (clips, 0..) |clip, clip_index| {
        assertf(clip.frame_count > 0, @src(), "packClips: clip {d} has no frame", .{clip_index});
        const number_count: u32 = clip.frame_count * coordinate_count;
        assertf(clip.poses.len == number_count, @src(), "packClips: clip {d} holds {d} numbers, its frames {d}", .{
            clip_index,
            clip.poses.len,
            number_count,
        });
        const index: u32 = @intCast(clip_index);
        model_u[tables.clip_first_frame.at(index)] = first_frame;
        model_f[layout.model_f.clip_frame_time.at(index)] = clip.frame_time;
        model_u[tables.clip_first_bin.at(index)] = first_bin;
        model_u[tables.clip_bin_count.at(index)] = clip.curriculum_bins;
        model_u[tables.clip_bin_frames.at(index)] = clip.bin_frames;
        first_bin += clip.curriculum_bins;
        model_u[tables.clip_frame_count.at(index)] = clip.frame_count;
        const first_number: u32 = first_frame * coordinate_count;
        for (clip.poses, 0..) |value, number| {
            model_f[constants.clip_coordinates.at(first_number + _u32(number))] = value;
        }
        // The reference's half of the observation, where the caller gave it; otherwise it stays zero.
        const row_size: u32 = @intCast(robot.localSize(counts.body_count));
        const feature_count: u32 = clip.frame_count * row_size;
        const has_features: bool = clip.reference_features.len > 0;
        const features_fit: bool = !has_features or clip.reference_features.len == feature_count;
        assertf(features_fit, @src(), "packClips: clip {d}'s {d} features, its frames {d}", .{
            clip_index,
            clip.reference_features.len,
            feature_count,
        });
        const first_feature: u32 = first_frame * row_size;
        for (clip.reference_features, 0..) |value, number| {
            model_f[constants.clip_reference_features.at(first_feature + _u32(number))] = value;
        }
        // The reference's bodies beside them, the judgement's reference.
        const body_numbers: u32 = counts.body_count * _u32(robot.reference_body_numbers);
        const clip_body_numbers: u32 = clip.frame_count * body_numbers;
        const bodies_fit: bool = clip.reference_bodies.len == 0 or clip.reference_bodies.len == clip_body_numbers;
        assertf(bodies_fit, @src(), "packClips: clip {d}'s {d} reference body numbers, its frames {d}", .{
            clip_index,
            clip.reference_bodies.len,
            clip.frame_count * body_numbers,
        });
        const first_body_number: u32 = first_frame * body_numbers;
        for (clip.reference_bodies, 0..) |value, number| {
            model_f[constants.clip_reference_bodies.at(first_body_number + _u32(number))] = value;
        }
        first_frame += clip.frame_count;
    }
    // THE TABLE OF LYING FRAMES: each clip's in clip order, as the fleet's table holds them.
    var lying_entry: u32 = 0;
    for (clips, 0..) |clip, clip_index| {
        for (clip.lying_frames) |frame| {
            assertf(frame < clip.frame_count, @src(), "packClips: clip {d} lies at frame {d} of {d}", .{
                clip_index,
                frame,
                clip.frame_count,
            });
            model_u[tables.lying_frame_clip.at(lying_entry)] = @intCast(clip_index);
            model_u[tables.lying_frame_number.at(lying_entry)] = frame;
            lying_entry += 1;
        }
    }
}

// ==================================================================================================================
// THE KERNELS
// ==================================================================================================================
//
// A step of the simulator is a sequence of KERNELS. A kernel is a function of one integer, its invocation index, and
// the GPU runs it for every index at once. The host dispatches the kernels one after another, in the order of the
// step program (`robotgpu_host.step_program`), each waiting for the one before: what one kernel writes, the next
// reads.
//
// Every kernel serves many worlds at once. The worlds share the model - the tree, the masses, the joint axes, in
// `model_u` and `model_f` - and each keeps its own state in `world_f` and `world_u`, item `i` of world `w` at
// `offset + w * stride + i` (THE LAYOUT above). A kernel is written for ONE world and one piece of it, and the
// invocation index says which. Three shapes cover every kernel so far:
//
//     per world                 one invocation for each world - a pass whose order matters: a sum taken in the
//                               CPU engine's order, a factorisation, whose every step depends on the one before
//     per world and element     one invocation for each body, geom, site or dof of each world - a pass whose
//                               pieces are independent of one another (`worldElementOf`)
//     per world and branch      one invocation for each path from a tree's root to one of its leaves, in each
//                               world - a pass that flows down the tree, every body after its parent
//
// The physics is MuJoCo's smooth dynamics, stage by stage, in the order of the sections below:
//
//     kinematics                  where every body, joint, geom and site is
//     the centre-of-mass frame    each tree's centre of mass; each body's inertia and each dof's axis about it
//     the mass matrix             M, which relates the joints' accelerations to the forces that cause them
//     the factorisation           M = L^T D L, so that every M x = b is solved cheaply
//     velocities                  every body's velocity, and how fast each dof's axis is being dragged
//     the bias forces             the joint forces that hold the robot's motion against gravity and its own motion
//     the passive forces          the joints' own springs and dampers
//     actuation                   each actuator's force from its control, and the joint forces it adds up to
//     the smooth acceleration     M^-1 applied to the forces: how the robot moves when nothing constrains it
//     the velocity update         the joints' velocities carried over the step, a joint's damping taken implicitly
//     the advance                 the activations, the velocities bounded, the positions carried over the step
//
// EVERY KERNEL HAS A CPU TWIN. Compiled for the CPU, the same function runs in a loop over the invocation indices, on
// the same arenas in memory - the reference the device is compared with. And where the CPU engine (robot.zig) has a
// function for a piece of the physics, the kernel calls that very function, so the twin matches robot.zig to the bit.

const params = g.uniform();

/// WHICH WORLD, AND WHICH OF ITS ELEMENTS, an invocation handles - for a kernel run as one invocation per world and
/// element (a body, a geom, a dof, a branch): the invocations count world 0's elements, then world 1's, and so on.
///
///     invocation    0  1  2 | 3  4  5 | 6  7  8 | 9 ...        three elements a world
///     world         0  0  0 | 1  1  1 | 2  2  2 | 3
///     element       0  1  2 | 0  1  2 | 0  1  2 | 0
///
/// `in_range` is false for an invocation past the last world - a dispatch runs whole workgroups, so the last one can
/// overshoot - and for a model with none of the elements. A struct rather than an optional, so it lowers plainly in a
/// shader.
const WorldElement = struct {
    world: u32,
    element: u32,
    in_range: bool,
};

/// The world of a per-world kernel's invocation: the program's first world (`Counts.first_world`) and on.
fn worldOf(invocation: u32) u32 {
    return params.counts.first_world + invocation;
}

fn worldElementOf(invocation: u32, elements_per_world: u32) WorldElement {
    if (elements_per_world == 0) {
        const nothing: WorldElement = .{ .world = 0, .element = 0, .in_range = false };
        return nothing;
    }
    const world: u32 = params.counts.first_world + invocation / elements_per_world;
    const element: u32 = invocation % elements_per_world;
    const handled: WorldElement = .{
        .world = world,
        .element = element,
        .in_range = world < params.counts.world_count,
    };
    return handled;
}

// -- THE STEP'S FIRST KERNEL --
//
// Each world has an OVERFLOW WORD, a set of bits in which a kernel records that its world needed more room than an
// array offers - more contacts, say, than the contact arrays hold - and that what did not fit was dropped. The host
// reads the words after a step, so it can report which capacity a model outgrows rather than simulate it wrongly in
// silence. The step begins by clearing them.

// ------------------------------------------------------------------------------------------------------------------
// THE STEP's START: each world's overflow word cleared
// ------------------------------------------------------------------------------------------------------------------

/// CLEAR EVERY WORLD'S OVERFLOW WORD, one invocation per world - the first kernel of every step, so the bits the host
/// reads afterwards are that step's alone, not left over from an earlier one.
pub fn clear_overflow(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const no_capacity_exceeded: u32 = 0;
    params.layout.world_u.overflow.store(world, 0, no_capacity_exceeded);
}

// -- KINEMATICS: WHERE EVERYTHING IS --
//
// Kinematics turns the joint coordinates `joint_positions` into poses. Each body sits on its parent: its pose is its
// parent's, moved by the body's fixed offset from its parent (its rest pose), then by each of its joints in turn - a
// hinge turns about its axis, a slide shifts along it, a ball turns by a quaternion, and a free joint places the body
// outright. So poses are found from the root outward, every body after its parent.
//
// On the GPU that order is kept one BRANCH at a time. A branch is a path from a tree's root to one of its leaves; a
// humanoid has one for each limb and one for the head:
//
//     pelvis -> torso -> head
//     pelvis -> torso -> upper arm -> forearm -> hand           and the same for the other arm
//     pelvis -> thigh -> shin -> foot                           and the same for the other leg
//
// One invocation for each world and branch walks its path from the root down, posing each body after its parent. The
// pelvis lies on every branch, so every invocation poses it - the same arithmetic on the same numbers, giving the same
// bits. That repeats a little work near the root, and in exchange no invocation ever waits for another. Then each
// geom and each site, fixed to its body, is placed by composing its body's pose with its own offset, one invocation
// for each.
//
// Read: joint_positions, and the model's tree, offsets and joint axes. Written: body_positions and body_orientations
// (each body's frame), body_centres_of_mass (its centre of mass), joint_anchors and joint_axes (each joint's anchor and
// axis in the world), geom_positions and geom_orientations, site_positions and site_orientations.

/// Whether joint `joint`, of type `joint_type`, is a ball with a rotation box in the table (`rotationBoxNumbers`' flag:
/// its low's fourth number 1).
fn isBoxedBall(
    boxes: ModelTable(.model_f, .joint_box_numbers),
    joint: u32,
    joint_type: robot.JointType,
) bool {
    return joint_type == .ball and boxes.load(12 * joint + 3) == 1.0;
}

/// Joint `joint`'s rotation box from the table (`rotationBoxNumbers`' layout): its low, its high, its center.
fn loadBallBox(boxes: ModelTable(.model_f, .joint_box_numbers), joint: u32) robot.RotationBox {
    const at: u32 = 12 * joint;
    const low: Vec = vec(boxes.load(at), boxes.load(at + 1), boxes.load(at + 2));
    const high: Vec = vec(boxes.load(at + 4), boxes.load(at + 5), boxes.load(at + 6));
    const center: robot.Quat = .{ boxes.load(at + 8), boxes.load(at + 9), boxes.load(at + 10), boxes.load(at + 11) };
    return .{ .center = center, .low = low, .high = high };
}

/// JOINT `joint`'s TYPE - the only way to it: its packed word loaded from `joint_type` and decoded here by the enum's
/// own conversion, so a joint's index can never be decoded as if it were its word, and the numbering lives once, in
/// `robot.JointType` (backed by u32, MuJoCo's order - pinned at compile time above).
fn typeOfJoint(joint: u32) robot.JointType {
    return @fromBackingInt(params.layout.model_u.joint_type.load(joint));
}

/// GEOM `geom`'s TYPE - the only way to it, its packed word loaded from `geom_type` and decoded here, as
/// `typeOfJoint` does for a joint.
fn typeOfGeom(geom: u32) GeomType {
    return @fromBackingInt(@intCast(params.layout.model_u.geom_type.load(geom)));
}

/// A world's joint's coordinates (`robot.JointCoordinates`) from `array` - `joint_positions`, or the servo's targets,
/// laid out alike: as many as the joint's type has, from its first, each type's loads written out.
fn loadJointCoordinates(
    array: WorldArray(.world_f, .coordinates),
    world: u32,
    joint_type: robot.JointType,
    first: u32,
) robot.JointCoordinates {
    return switch (joint_type) {
        .slide, .hinge => .ofSingle(array.load(world, first)),
        .ball => .ofBall(array.loadQuaternion(world, first)),
        .free => .ofFree(array.loadVector3(world, first), array.loadQuaternion(world, first + 3)),
    };
}

/// `coordinates` stored into a world's joint's place in `array` - `joint_positions`, or the servo's targets: as many as
/// the joint's type has, from its first.
fn storeJointCoordinates(
    array: WorldArray(.world_f, .coordinates),
    world: u32,
    joint_type: robot.JointType,
    first: u32,
    coordinates: robot.JointCoordinates,
) void {
    var offset: u32 = 0;
    while (offset < joint_type.posCount()) : (offset += 1) {
        array.store(world, first + offset, coordinates.numbers[offset]);
    }
}

/// A joint's coordinates in row `row` of the clips' frames - every clip's frames in one run, a row each
/// (`clip_coordinates`): as many as the joint's type has, from its first.
fn loadClipCoordinates(
    row: u32,
    joint_type: robot.JointType,
    first: u32,
) robot.JointCoordinates {
    const constants: ModelConstantsLayout = params.layout.model_f;
    const joint_start: u32 = row * params.counts.coordinate_count + first;
    var coordinates: robot.JointCoordinates = .{};
    var offset: u32 = 0;
    while (offset < joint_type.posCount()) : (offset += 1) {
        coordinates.numbers[offset] = constants.clip_coordinates.load(joint_start + offset);
    }
    return coordinates;
}

/// ONE BODY'S POSE in world `world`, as robot.zig's `kinematics` computes it - the same functions on the same values in
/// the same order, so the twin matches robot.zig to the bit. A FREE body's pose is its seven coordinates
/// (`freeJointPose`). Any other body starts at its rest pose relative to its parent, and each of its joints moves it
/// in turn (`moveByJoint`), recording the joint's anchor and axis in the world. Then the orientation is normalised and
/// the centre of mass placed:
///
///     free body       pose = (its position coordinates, its quaternion)
///     jointed body    pose = parent pose . rest pose;   then each joint:  pose = moveByJoint(pose, joint)
///     both            body_orientations[body]     = normalise(pose.rot)
///                     body_positions[body]        = pose.pos
///                     body_centres_of_mass[body]  = pose.pos
///                                     + rotate(body_orientations[body], body_centre_of_mass_offset[body])
///
/// A body whose parent is the world composes with the identity directly - the very values robot.zig reads for body 0 -
/// so no branch reads the world body's pose while another writes it.
fn poseBody(world: u32, body: u32) void {
    const tables: ModelTablesLayout = params.layout.model_u;
    const constants: ModelConstantsLayout = params.layout.model_f;
    const state: WorldStateLayout = params.layout.world_f;
    const parent: u32 = tables.body_parent.load(body);
    const first_joint: u32 = tables.body_first_joint.load(body);
    const joint_count: u32 = tables.body_joint_count.load(body);
    const is_free_body: bool = joint_count == 1 and typeOfJoint(first_joint) == .free;
    var body_pose: robot.Pose = undefined;
    if (is_free_body) {
        const first_coordinate: u32 = tables.joint_first_coordinate.load(first_joint);
        // A free joint's seven coordinates: its position, then its quaternion.
        const position: Vec = state.joint_positions.loadVector3(world, first_coordinate);
        const orientation: robot.Quat = state.joint_positions.loadQuaternion(world, first_coordinate + 3);
        body_pose = robot.freeJointPose(position, orientation);
        state.joint_anchors.storeVec(world, first_joint, body_pose.pos);
        state.joint_axes.storeVec(world, first_joint, constants.joint_local_axis.loadVec(first_joint));
    } else {
        const world_pose: robot.Pose = .{ .pos = zm.vec_zero, .rot = zm.quat_identity };
        const parent_pose: robot.Pose = if (parent == 0) world_pose else .{
            .pos = state.body_positions.loadVec(world, parent),
            .rot = state.body_orientations.loadVec(world, parent),
        };
        const rest_offset: robot.Pose = .{
            .pos = constants.body_rest_position.loadVec(body),
            .rot = constants.body_rest_rotation.loadVec(body),
        };
        var pose: robot.Pose = parent_pose.compose(rest_offset);
        var joint: u32 = first_joint;
        while (joint < first_joint + joint_count) : (joint += 1) {
            const first_coordinate: u32 = tables.joint_first_coordinate.load(joint);
            const joint_type: robot.JointType = typeOfJoint(joint);
            // As many coordinates as the joint has - never reading past them.
            const coordinates: robot.JointCoordinates =
                loadJointCoordinates(state.joint_positions, world, joint_type, first_coordinate);
            const local_axis: Vec = constants.joint_local_axis.loadVec(joint);
            const local_anchor: Vec = constants.joint_local_anchor.loadVec(joint);
            const rest_coordinate: f32 = constants.reference_joint_positions.load(first_coordinate);
            const motion: robot.JointMotion =
                robot.moveByJoint(pose, joint_type, local_axis, local_anchor, coordinates, rest_coordinate);
            pose = motion.pose;
            state.joint_anchors.storeVec(world, joint, motion.anchor);
            state.joint_axes.storeVec(world, joint, motion.axis);
        }
        body_pose = pose;
    }
    const orientation: Vec = robot.normalizeQuat(body_pose.rot);
    state.body_orientations.storeVec(world, body, orientation);
    state.body_positions.storeVec(world, body, body_pose.pos);
    const centre_of_mass: Vec = body_pose.pos + rotate(orientation, constants.body_centre_of_mass_offset.loadVec(body));
    state.body_centres_of_mass.storeVec(world, body, centre_of_mass);
}

// ------------------------------------------------------------------------------------------------------------------
// KINEMATICS: every body posed down its branch, then every geom and site placed on its body
// ------------------------------------------------------------------------------------------------------------------

/// KINEMATICS: every body's pose in the world, one invocation per world and BRANCH of the tree - MuJoCo Warp's
/// `_kinematics_branch`. An invocation walks its branch from the root down to its leaf, so every body is posed after
/// its parent (`poseBody`); a body on several branches - the pelvis, on both legs - is posed by each, to the same bits.
/// Each world's first branch also writes the world body's pose, the identity, for the stages that read it.
pub fn kinematics_branch(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.branch_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const branch: u32 = handled.element;
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    if (branch == 0) {
        state.body_positions.storeVec(world, 0, zm.vec_zero);
        state.body_orientations.storeVec(world, 0, zm.quat_identity);
        state.body_centres_of_mass.storeVec(world, 0, zm.vec_zero);
    }
    const first_entry: u32 = tables.body_branch_start.load(branch);
    const end_entry: u32 = tables.body_branch_start.load(branch + 1);
    var entry: u32 = first_entry;
    while (entry < end_entry) : (entry += 1) {
        const body: u32 = tables.body_branches.load(entry);
        poseBody(world, body);
    }
}

/// GEOM POSES: each geom's pose in the world, one invocation per world and geom - its body's pose, which kinematics
/// has just found, composed with the geom's own offset from its body (`Pose.compose`, as robot.zig places a geom).
pub fn geom_poses(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.geom_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const geom: u32 = handled.element;
    const tables: ModelTablesLayout = params.layout.model_u;
    const constants: ModelConstantsLayout = params.layout.model_f;
    const state: WorldStateLayout = params.layout.world_f;
    const body: u32 = tables.geom_body.load(geom);
    const body_position: Vec = state.body_positions.loadVec(world, body);
    const body_orientation: Vec = state.body_orientations.loadVec(world, body);
    const body_pose: robot.Pose = .{ .pos = body_position, .rot = body_orientation };
    const offset_from_body: robot.Pose = .{
        .pos = constants.geom_local_position.loadVec(geom),
        .rot = constants.geom_local_rotation.loadVec(geom),
    };
    const placed: robot.Pose = body_pose.compose(offset_from_body);
    state.geom_positions.storeVec(world, geom, placed.pos);
    state.geom_orientations.storeVec(world, geom, placed.rot);
}

/// SITE POSES: each site's pose in the world, one invocation per world and site - its body's pose composed with the
/// site's own offset, as robot.zig's `kinematics` places its sites.
pub fn site_poses(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.site_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const site: u32 = handled.element;
    const tables: ModelTablesLayout = params.layout.model_u;
    const constants: ModelConstantsLayout = params.layout.model_f;
    const state: WorldStateLayout = params.layout.world_f;
    const body: u32 = tables.site_body.load(site);
    const body_position: Vec = state.body_positions.loadVec(world, body);
    const body_orientation: Vec = state.body_orientations.loadVec(world, body);
    const body_pose: robot.Pose = .{ .pos = body_position, .rot = body_orientation };
    const offset_from_body: robot.Pose = .{
        .pos = constants.site_local_position.loadVec(site),
        .rot = constants.site_local_rotation.loadVec(site),
    };
    const placed: robot.Pose = body_pose.compose(offset_from_body);
    state.site_positions.storeVec(world, site, placed.pos);
    state.site_orientations.storeVec(world, site, placed.rot);
}

// -- THE CENTRE-OF-MASS FRAME --
//
// The dynamics works with SPATIAL vectors: a velocity is an angular and a linear part together, a force a torque and
// a force together. A spatial vector is expressed about a point, and the choice matters for precision. MuJoCo - and
// robot.zig after it - expresses everything about each tree's centre of mass. The numbers then stay small and evenly
// balanced wherever the robot is; about the world's origin, the linear parts would grow with the robot's distance
// from it, and take precision from everything computed with them. Three quantities are built in this frame:
//
//     subtree_centres_of_mass    each body's subtree's centre of mass; the root's is the frame's origin
//     body_inertias         each body's inertia, turned into the world's axes and moved to the frame's origin
//     dof_axes           each dof's motion axis: how the body would move for a unit rate of that dof alone
//
// The centre of mass is a sum over each subtree, gathered from the leaves inward in robot.zig's order, one invocation
// for each world; the inertias and the axes are independent of one another, one invocation for each body and for each
// dof.

// ------------------------------------------------------------------------------------------------------------------
// THE CENTRE-OF-MASS FRAME: each tree's centre of mass, each body's inertia and each dof's axis in it, the
// composite inertias
// ------------------------------------------------------------------------------------------------------------------

/// EACH SUBTREE'S CENTRE OF MASS, one invocation per world, in robot.zig's own order (its `comPos`): every body's mass
/// times its centre, each body's sum added into its parent's, last body first, then each sum divided by its subtree's
/// mass. MuJoCo Warp sums each subtree over its depth-first range instead - the same total in another association, so
/// different last bits; this order keeps the twin equal to robot.zig to the bit, and a tree of a few dozen bodies is
/// little work for one invocation.
///
///     own:      S[b] = mass[b] * body_centres_of_mass[b]
///     gather:   for b from the last body down to 1:   S[parent[b]] += S[b]
///     divide:   subtree_centres_of_mass[b] = S[b] / subtree_mass[b]
///               (body_centres_of_mass[b] for a massless subtree)
pub fn subtree_centres_of_mass(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const tables: ModelTablesLayout = params.layout.model_u;
    const constants: ModelConstantsLayout = params.layout.model_f;
    const state: WorldStateLayout = params.layout.world_f;
    const body_count: u32 = params.counts.body_count;
    var body: u32 = 0;
    while (body < body_count) : (body += 1) {
        const centre_of_mass: Vec = state.body_centres_of_mass.loadVec(world, body);
        const weighted_centre: Vec = centre_of_mass * splat(constants.body_mass.load(body));
        state.subtree_centres_of_mass.storeVec(world, body, weighted_centre);
    }
    var reverse_body: u32 = body_count;
    while (reverse_body > 1) {
        reverse_body -= 1;
        const parent: u32 = tables.body_parent.load(reverse_body);
        const parent_sum: Vec = state.subtree_centres_of_mass.loadVec(world, parent);
        const child_sum: Vec = state.subtree_centres_of_mass.loadVec(world, reverse_body);
        const gathered: Vec = parent_sum + child_sum;
        state.subtree_centres_of_mass.storeVec(world, parent, gathered);
    }
    body = 0;
    while (body < body_count) : (body += 1) {
        const subtree_mass: f32 = constants.body_subtree_mass.load(body);
        const centre: Vec = if (subtree_mass > robot.min_mass)
            state.subtree_centres_of_mass.loadVec(world, body) / splat(subtree_mass)
        else
            state.body_centres_of_mass.loadVec(world, body);
        state.subtree_centres_of_mass.storeVec(world, body, centre);
    }
}

/// EACH BODY'S INERTIA IN ITS TREE'S CENTRE-OF-MASS FRAME (`body_inertias`), one invocation per world and body:
/// robot.zig's spatial inertia turned by the body's orientation, then moved from the body's centre to the frame's
/// origin - the centre of mass of the body's whole tree, which makes the composite inertias of the next stage plain
/// sums.
pub fn body_inertias(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.body_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const body: u32 = handled.element;
    const tables: ModelTablesLayout = params.layout.model_u;
    const constants: ModelConstantsLayout = params.layout.model_f;
    const state: WorldStateLayout = params.layout.world_f;
    if (body == 0) {
        state.body_inertias.storeInertia(world, 0, robot.Inertia.zero);
        return;
    }
    const frame_origin: Vec = state.subtree_centres_of_mass.loadVec(world, tables.body_root.load(body));
    const body_centre: Vec = state.body_centres_of_mass.loadVec(world, body);
    const inertia: robot.Inertia = constants.body_local_inertia.loadInertia(body)
        .rotated(state.body_orientations.loadVec(world, body))
        .translate(body_centre - frame_origin);
    state.body_inertias.storeInertia(world, body, inertia);
}

/// EACH DOF'S MOTION AXIS IN THE CENTRE-OF-MASS FRAME (`dof_axes`), one invocation per world and dof: robot.zig's
/// `dofMotionAxis` for the dof's joint and its index within that joint, the frame's origin taken from the joint's
/// anchor.
pub fn dof_axes(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.dof_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const dof: u32 = handled.element;
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    const joint: u32 = tables.dof_joint.load(dof);
    const body: u32 = tables.joint_body.load(joint);
    const frame_origin: Vec = state.subtree_centres_of_mass.loadVec(world, tables.body_root.load(body));
    const offset: Vec = frame_origin - state.joint_anchors.loadVec(world, joint);
    const index_in_joint: u32 = dof - tables.joint_first_dof.load(joint);
    const joint_type: robot.JointType = typeOfJoint(joint);
    const joint_axis: Vec = state.joint_axes.loadVec(world, joint);
    const body_rotation: Vec = state.body_orientations.loadVec(world, body);
    const motion: robot.Motion = robot.dofMotionAxis(joint_type, index_in_joint, joint_axis, body_rotation, offset);
    state.dof_axes.storeMotion(world, dof, motion);
}

// -- THE MASS MATRIX --
//
// The mass matrix M relates the joints' accelerations to the forces that cause them, `M joint_accelerations = forces`:
// entry M[i][j] is the force dof i must exert when dof j alone accelerates at a unit rate. It is symmetric, and for a
// tree it is sparse - two dofs interact only when one lies on the other's path to the root, so a dof in the left leg
// feels nothing of the right leg's.
//
// The composite rigid body algorithm builds it in two passes. First each body's COMPOSITE inertia, the inertia of its
// whole subtree moving as one rigid body: a sum from the leaves inward, one invocation for each world. Then the
// entries. Dof i accelerating at a unit rate carries its whole subtree with it, which takes the force "composite
// inertia times axis" (`robot.dofUnitForce`); that force, measured along an ancestor j's axis, is M[i][j]
// (`robot.forceAlongDof`). One invocation for each world and dof fills one row:
//
//     row i stores only i's chain:    [ M[i][root] ... M[i][parent of i] | M[i][i] ]        the diagonal last
//
// Read: body_inertias, dof_axes, and the model's armature. Written: composite_inertias (each body's composite inertia),
// mass_matrix (the rows).

/// EACH BODY'S COMPOSITE INERTIA (`composite_inertias`), one invocation per world, in robot.zig's own order (its
/// `crb`): every body's inertia in the frame, each added into its parent's, last body first - so a body's composite
/// inertia is the inertia of its whole subtree, moving as one rigid body. The world body takes none: a tree's root is
/// not attached to it rigidly. In the frame of the tree's centre of mass, these sums are plain additions
/// (`Inertia.add`).
pub fn composite_inertias(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    const body_count: u32 = params.counts.body_count;
    var body: u32 = 0;
    while (body < body_count) : (body += 1) {
        state.composite_inertias.storeInertia(world, body, state.body_inertias.loadInertia(world, body));
    }
    var reverse_body: u32 = body_count;
    while (reverse_body > 1) {
        reverse_body -= 1;
        const parent: u32 = tables.body_parent.load(reverse_body);
        if (parent != 0) {
            const parent_composite: robot.Inertia = state.composite_inertias.loadInertia(world, parent);
            const child_composite: robot.Inertia = state.composite_inertias.loadInertia(world, reverse_body);
            const gathered: robot.Inertia = parent_composite.add(child_composite);
            state.composite_inertias.storeInertia(world, parent, gathered);
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// THE MASS MATRIX: its rows from the composite inertias, then each world's factorisation
// ------------------------------------------------------------------------------------------------------------------

/// ONE ROW OF THE MASS MATRIX, one invocation per world and dof, as robot.zig's `crb` fills it. Dof i's unit
/// acceleration demands a force of its body's composite inertia (`dofUnitForce`); the entry M[i][j], for each dof j on
/// i's chain of ancestors, is that force along j's axis (`forceAlongDof`). The row is stored sparse - only the chain's
/// entries, the root's first and the diagonal last - and the dof's armature, the rotor inertia a gearbox adds, joins
/// the diagonal:
///
///     slots of row i      [ root's dof ... parent's dof | i ]     walked from i up `dof_parent`, filled from the end
///     diagonal            M[i][i] += armature[i]
pub fn mass_matrix_rows(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.dof_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const dof: u32 = handled.element;
    const tables: ModelTablesLayout = params.layout.model_u;
    const constants: ModelConstantsLayout = params.layout.model_f;
    const state: WorldStateLayout = params.layout.world_f;
    const row_start: u32 = tables.mass_row_start.load(dof);
    const row_entries: u32 = tables.mass_row_entry_count.load(dof);
    const body: u32 = tables.dof_body.load(dof);
    const composite: robot.Inertia = state.composite_inertias.loadInertia(world, body);
    const unit_force: robot.Force = robot.dofUnitForce(composite, state.dof_axes.loadMotion(world, dof));
    var slot: u32 = row_entries;
    var ancestor_dof: u32 = dof;
    while (ancestor_dof != robot.no_dof) : (ancestor_dof = tables.dof_parent.load(ancestor_dof)) {
        slot -= 1;
        const entry: f32 = robot.forceAlongDof(state.dof_axes.loadMotion(world, ancestor_dof), unit_force);
        state.mass_matrix.store(world, row_start + slot, entry);
    }
    const diagonal_slot: u32 = row_start + row_entries - 1;
    const diagonal: f32 = state.mass_matrix.load(world, diagonal_slot) + constants.dof_armature.load(dof);
    state.mass_matrix.store(world, diagonal_slot, diagonal);
}

// -- THE FACTORISATION --
//
// A step needs `M^-1 f`, the accelerations a set of forces causes, and so will anything that asks how the robot
// responds to a force. M is never inverted. It is factored once per step, `M = L^T D L` - L lower triangular with
// ones on its diagonal, D diagonal - after which every `M^-1 f` is two triangular sweeps and a division (the smooth
// acceleration, below).
//
// For a tree the factor needs no entries beyond M's own: eliminating a dof updates only its ancestors' rows, whose
// chains are prefixes of its own (`robot.factorLdlInPlace` explains why). So L lives in exactly M's storage,
// `mass_factor`, with the inverse of D in `mass_factor_inverse_diagonal`. Each elimination depends on the ones before
// it, so one invocation factors a whole world, running robot.zig's own function over that world's arrays.
//
// Read: mass_matrix. Written: mass_factor, mass_factor_inverse_diagonal.

/// ONE WORLD'S MASS MATRIX as robot.zig's factorisation and solve read it (`robot.factorLdlInPlace`,
/// `robot.solveLdl`): the model's sparsity from `model_u`, and three per-world arrays named at compile time - the
/// factor (`factor_array`) and its inverse pivots (`inverse_diagonal_array`), both in `world_f`, and the vector solved
/// in place (`solution_array`, in the arena `solution_arena`) - so each use names what it factors and what it solves
/// into (`SmoothAccelerationSolve`, `VelocityChangeSolve`, `ConstraintRowSolve`). Global memory - the first form; a
/// storage in workgroup memory would replace it, the arithmetic untouched, should a profile ask.
fn WorldMassMatrix(
    comptime factor_array: [:0]const u8,
    comptime inverse_diagonal_array: [:0]const u8,
    comptime solution_arena: Arena,
    comptime solution_array: [:0]const u8,
) type {
    return struct {
        const Storage = @This();
        /// The layout of the solution's arena: `WorldStateLayout` for `world_f`, `ConstraintRowsLayout` for `efc_f`.
        const SolutionLayout: type = @FieldType(Layout, @tagName(solution_arena));

        world: u32,
        /// The item of the solution's dof 0 in the world's block of `solution_array`: 0 for an array with one number
        /// per dof, `row x dof_count` for one row of a row-major [row][dof] array (`constraint_row_dofs`).
        solution_first: u32 = 0,

        pub fn rowStart(storage: Storage, dof: u32) u32 {
            _ = storage;
            return params.layout.model_u.mass_row_start.load(dof);
        }
        pub fn rowEntries(storage: Storage, dof: u32) u32 {
            _ = storage;
            return params.layout.model_u.mass_row_entry_count.load(dof);
        }
        pub fn column(storage: Storage, entry: u32) u32 {
            _ = storage;
            return params.layout.model_u.mass_entry_column.load(entry);
        }
        pub fn factor(storage: Storage, entry: u32) f32 {
            return @field(params.layout.world_f, factor_array).load(storage.world, entry);
        }
        pub fn setFactor(storage: Storage, entry: u32, value: f32) void {
            @field(params.layout.world_f, factor_array).store(storage.world, entry, value);
        }
        pub fn inversePivot(storage: Storage, dof: u32) f32 {
            return @field(params.layout.world_f, inverse_diagonal_array).load(storage.world, dof);
        }
        pub fn setInversePivot(storage: Storage, dof: u32, value: f32) void {
            @field(params.layout.world_f, inverse_diagonal_array).store(storage.world, dof, value);
        }
        pub fn solution(storage: Storage, dof: u32) f32 {
            const item: u32 = storage.solution_first + dof;
            const solution_layout: SolutionLayout = @field(params.layout, @tagName(solution_arena));
            return @field(solution_layout, solution_array).load(storage.world, item);
        }
        pub fn setSolution(storage: Storage, dof: u32, value: f32) void {
            const item: u32 = storage.solution_first + dof;
            const solution_layout: SolutionLayout = @field(params.layout, @tagName(solution_arena));
            @field(solution_layout, solution_array).store(storage.world, item, value);
        }
    };
}

/// A world's mass matrix solving into its smooth acceleration (`solve_smooth_acceleration`).
const SmoothAccelerationSolve = WorldMassMatrix(
    "mass_factor",
    "mass_factor_inverse_diagonal",
    .world_f,
    "smooth_joint_accelerations",
);

/// A world's DAMPED matrix, factored apart from M's, solving into its velocity changes (`damped_velocity_changes`).
const VelocityChangeSolve = WorldMassMatrix(
    "damped_mass_factor",
    "damped_mass_factor_inverse_diagonal",
    .world_f,
    "velocity_changes",
);

/// A world's DAMPED matrix solving into the step backward's y (`damped_solve_backward`): the factor the forward's
/// damped velocity change made (`damped_velocity_changes`), h dv-bar solved in place.
const DampedSolutionSolve = WorldMassMatrix(
    "damped_mass_factor",
    "damped_mass_factor_inverse_diagonal",
    .world_f,
    "adjoint_damped_solutions",
);

/// A world's mass matrix solving into lambda (`newton_backward`, a world with no row): M^-1 a*-bar in place.
const MultiplierSolve = WorldMassMatrix(
    "mass_factor",
    "mass_factor_inverse_diagonal",
    .world_f,
    "adjoint_multipliers",
);

/// ONE WORLD's NEWTON HESSIAN AS THE DENSE CHOLESKY READS IT (`robot.choleskyFactorOver`, `robot.choleskySolveOver`):
/// the world's `adjoint_hessian`, n x n row-major, and lambda solved in place (`adjoint_multipliers`).
const HessianSolve = struct {
    world: u32,

    pub fn entry(storage: HessianSolve, row: u32, column: u32) f32 {
        const item: u32 = row * params.counts.dof_count + column;
        return params.layout.world_f.adjoint_hessian.load(storage.world, item);
    }
    pub fn setEntry(storage: HessianSolve, row: u32, column: u32, value: f32) void {
        const item: u32 = row * params.counts.dof_count + column;
        params.layout.world_f.adjoint_hessian.store(storage.world, item, value);
    }
    pub fn solution(storage: HessianSolve, index: u32) f32 {
        return params.layout.world_f.adjoint_multipliers.load(storage.world, index);
    }
    pub fn setSolution(storage: HessianSolve, index: u32, value: f32) void {
        params.layout.world_f.adjoint_multipliers.store(storage.world, index, value);
    }
};

/// A world's mass matrix solving into one constraint row's M^-1 J^T (`project_constraints`): the row's vector is its
/// run of `constraint_inverse_inertia_jacobian`, so the storage's `solution_first` is `row x dof_count`.
const ConstraintRowSolve = WorldMassMatrix(
    "mass_factor",
    "mass_factor_inverse_diagonal",
    .efc_f,
    "constraint_inverse_inertia_jacobian",
);

/// ONE WORLD'S MASS-MATRIX PRODUCT as robot.zig computes it (`robot.multiplyByMassMatrix`): the sparsity from
/// `model_u`, the stored entries of the world's `mass_matrix`, the acceleration multiplied (`joint_accelerations`) and
/// the product built in the world's `velocity_changes`.
const WorldMassProduct = struct {
    world: u32,

    pub fn rowStart(storage: WorldMassProduct, dof: u32) u32 {
        _ = storage;
        return params.layout.model_u.mass_row_start.load(dof);
    }
    pub fn rowEntries(storage: WorldMassProduct, dof: u32) u32 {
        _ = storage;
        return params.layout.model_u.mass_row_entry_count.load(dof);
    }
    pub fn column(storage: WorldMassProduct, entry: u32) u32 {
        _ = storage;
        return params.layout.model_u.mass_entry_column.load(entry);
    }
    pub fn massEntry(storage: WorldMassProduct, entry: u32) f32 {
        return params.layout.world_f.mass_matrix.load(storage.world, entry);
    }
    pub fn input(storage: WorldMassProduct, dof: u32) f32 {
        return params.layout.world_f.joint_accelerations.load(storage.world, dof);
    }
    pub fn output(storage: WorldMassProduct, dof: u32) f32 {
        return params.layout.world_f.velocity_changes.load(storage.world, dof);
    }
    pub fn setOutput(storage: WorldMassProduct, dof: u32, value: f32) void {
        params.layout.world_f.velocity_changes.store(storage.world, dof, value);
    }
};

/// The mass matrix's stored entry for dofs (`higher`, `lower`), `lower` an ancestor-or-self of `higher` - or zero where
/// the two dofs share no chain.
inline fn massMatrixEntry(world: u32, higher: u32, lower: u32) f32 {
    const tables: ModelTablesLayout = params.layout.model_u;
    const row_start: u32 = tables.mass_row_start.load(higher);
    const row_entries: u32 = tables.mass_row_entry_count.load(higher);
    var entry: u32 = 0;
    while (entry < row_entries) : (entry += 1) {
        if (tables.mass_entry_column.load(row_start + entry) == lower) {
            return params.layout.world_f.mass_matrix.load(world, row_start + entry);
        }
    }
    return 0.0;
}

/// THE MASS MATRIX FACTORED, one invocation per world: the world's M copied into its factor, then factored in place by
/// robot.zig's own `factorLdlInPlace` - the CPU engine's arithmetic in its order, so the twin matches it to the bit.
/// One invocation per world is the first form, the exact one; the storage decides where the factor lives.
pub fn factor_mass_matrix(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const state: WorldStateLayout = params.layout.world_f;
    var entry: u32 = 0;
    while (entry < params.counts.mass_entry_count) : (entry += 1) {
        state.mass_factor.store(world, entry, state.mass_matrix.load(world, entry));
    }
    const storage: SmoothAccelerationSolve = .{ .world = world };
    robot.factorLdlInPlace(storage, params.counts.dof_count);
}

// -- VELOCITIES --
//
// With every dof's axis known, velocities follow from the joint rates `joint_velocities`: a body moves as its parent
// does, plus whatever its own joints add - each dof's axis times its rate. Velocities flow down the tree exactly as
// poses do, so they are found branch by branch, as kinematics finds poses.
//
// The same pass measures how fast each dof's axis is itself moving. An axis is carried along by everything above it:
// a hinge on a spinning body turns with the body, and an axis that turns accelerates whatever it drives even at a
// constant joint rate. That drag of the axes is where the centrifugal and Coriolis forces of a moving robot come from.
//
// Read: dof_axes, joint_velocities. Written: body_velocities (each body's spatial velocity), dof_axis_rates (each dof's
// axis rate).

/// ONE WORLD'S VELOCITY ARRAYS as robot.zig's velocity pass reads them (`robot.velocityThroughJoint`): each dof's
/// motion axis from the world's `dof_axes`, its rate from `joint_velocities`, and the rate of change of its axis into
/// `dof_axis_rates`.
const WorldVelocities = struct {
    world: u32,

    pub fn dofAxis(storage: WorldVelocities, dof: u32) robot.Motion {
        return params.layout.world_f.dof_axes.loadMotion(storage.world, dof);
    }
    pub fn dofRate(storage: WorldVelocities, dof: u32) f32 {
        return params.layout.world_f.joint_velocities.load(storage.world, dof);
    }
    pub fn setDofAxisRate(
        storage: WorldVelocities,
        dof: u32,
        axis_rate: robot.Motion,
    ) void {
        params.layout.world_f.dof_axis_rates.storeMotion(storage.world, dof, axis_rate);
    }
};

// ------------------------------------------------------------------------------------------------------------------
// VELOCITIES AND BIAS FORCES: the bodies' spatial velocities, the bias accelerations, the bias forces gathered
// up the tree into joint forces
// ------------------------------------------------------------------------------------------------------------------

/// EVERY BODY'S VELOCITY, and the rate each dof's motion axis is dragged at, one invocation per world and branch -
/// MuJoCo Warp's `_comvel_branch`, in robot.zig's arithmetic (`comVel`). Velocities accumulate down the tree as poses
/// do, so an invocation walks its branch from the root down to its leaf: a body's velocity is its parent's, carried
/// through each of its joints in turn (`robot.velocityThroughJoint`), and a body on several branches gets the same bits
/// from each. A body whose parent is the world starts from rest directly - the very value robot.zig reads for body 0 -
/// so no branch reads the world body's velocity while another writes it; each world's first branch writes it, zero.
pub fn body_velocities_branch(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.branch_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const branch: u32 = handled.element;
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    const at_rest: robot.Motion = .zero;
    if (branch == 0) {
        state.body_velocities.storeMotion(world, 0, at_rest);
    }
    const storage: WorldVelocities = .{ .world = world };
    const first_entry: u32 = tables.body_branch_start.load(branch);
    const end_entry: u32 = tables.body_branch_start.load(branch + 1);
    var entry: u32 = first_entry;
    while (entry < end_entry) : (entry += 1) {
        const body: u32 = tables.body_branches.load(entry);
        const parent: u32 = tables.body_parent.load(body);
        var velocity: robot.Motion = if (parent == 0) at_rest else state.body_velocities.loadMotion(world, parent);
        const first_joint: u32 = tables.body_first_joint.load(body);
        const end_joint: u32 = first_joint + tables.body_joint_count.load(body);
        var joint: u32 = first_joint;
        while (joint < end_joint) : (joint += 1) {
            const joint_type: robot.JointType = typeOfJoint(joint);
            const first_dof: u32 = tables.joint_first_dof.load(joint);
            velocity = robot.velocityThroughJoint(storage, joint_type, first_dof, velocity);
        }
        state.body_velocities.storeMotion(world, body, velocity);
    }
}

// -- THE BIAS FORCES --
//
// The bias forces `c(q, v)` are the joint forces a robot needs just to keep its current motion against gravity and
// against that motion itself: weight, and the centrifugal and Coriolis forces of moving bodies. They are found with
// the recursive Newton-Euler algorithm, run with every joint's acceleration set to zero, in four passes:
//
//     forward     each body's acceleration: its parent's, plus each of its dofs' axis rate times the dof's rate - the
//                 drag of the moving axes. Gravity enters here, as an UPWARD acceleration g of the world rather than a
//                 weight on every body: in a frame accelerating upward at g, weight appears by itself, with no body
//                 treated specially.
//     per body    the force the body needs to move so: f = I a + v x* (I v) - its inertia times its acceleration,
//                 plus the gyroscopic force of its own spin.
//     backward    each body's force added into its parent's, from the leaves inward: a joint carries everything below
//                 it.
//     per dof     the force of the dof's subtree, along the dof's axis: the joint force the dof must supply.
//
// The forward pass flows down the tree, branch by branch, as velocities do; each body's force is independent of the
// others'; the backward sum is taken in robot.zig's order, one invocation per world; the projection is one invocation
// per dof.
//
// Read: body_velocities, dof_axis_rates, body_inertias, dof_axes, joint_velocities, and gravity. Written:
// body_bias_accelerations (each body's acceleration), subtree_bias_forces (each body's force, then each subtree's),
// bias_joint_forces.

/// EVERY BODY'S ACCELERATION WITH NO JOINT ACCELERATING, one invocation per world and branch - MuJoCo Warp's
/// `_cacc_branch`, in robot.zig's arithmetic (`rne`). An invocation walks its branch from the root down: a body's
/// acceleration is its parent's, plus each of its dofs' axis rate times the dof's rate, in dof order - even at a
/// constant joint rate, an axis that turns accelerates whatever it drives. A body whose parent is the world starts
/// from the world's acceleration, upward at g, directly - the value robot.zig reads for body 0 - so no branch reads
/// the world body's acceleration while another writes it; each world's first branch writes it.
pub fn bias_accelerations_branch(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.branch_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const branch: u32 = handled.element;
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    const gravity: Vec = params.options.gravityVector();
    const world_acceleration: robot.Motion = .{ .ang = zm.vec_zero, .lin = -gravity };
    if (branch == 0) {
        state.body_bias_accelerations.storeMotion(world, 0, world_acceleration);
    }
    const first_entry: u32 = tables.body_branch_start.load(branch);
    const end_entry: u32 = tables.body_branch_start.load(branch + 1);
    var entry: u32 = first_entry;
    while (entry < end_entry) : (entry += 1) {
        const body: u32 = tables.body_branches.load(entry);
        const parent: u32 = tables.body_parent.load(body);
        var acceleration: robot.Motion = if (parent == 0)
            world_acceleration
        else
            state.body_bias_accelerations.loadMotion(world, parent);
        const first_dof: u32 = tables.body_first_dof.load(body);
        const end_dof: u32 = first_dof + tables.body_dof_count.load(body);
        var dof: u32 = first_dof;
        while (dof < end_dof) : (dof += 1) {
            const axis_rate: robot.Motion = state.dof_axis_rates.loadMotion(world, dof);
            const joint_rate: f32 = state.joint_velocities.load(world, dof);
            acceleration = acceleration.add(axis_rate.scale(joint_rate));
        }
        state.body_bias_accelerations.storeMotion(world, body, acceleration);
    }
}

/// EACH BODY'S OWN FORCE, one invocation per world and body: Newton-Euler for a rigid body in spatial form,
/// `f = I a + v x* (I v)` (`robot.bodyNewtonEulerForce`) - the force that gives the body its acceleration, plus the
/// gyroscopic and centrifugal force its own motion carries. The world body needs none; its force is zero.
pub fn body_bias_forces(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.body_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const body: u32 = handled.element;
    const state: WorldStateLayout = params.layout.world_f;
    if (body == 0) {
        state.subtree_bias_forces.storeForce(world, 0, .zero);
        return;
    }
    const inertia: robot.Inertia = state.body_inertias.loadInertia(world, body);
    const acceleration: robot.Motion = state.body_bias_accelerations.loadMotion(world, body);
    const velocity: robot.Motion = state.body_velocities.loadMotion(world, body);
    const force: robot.Force = robot.bodyNewtonEulerForce(inertia, acceleration, velocity);
    state.subtree_bias_forces.storeForce(world, body, force);
}

/// EACH SUBTREE'S FORCE, one invocation per world, in robot.zig's order (its `rne`): each body's force added into its
/// parent's, last body first, so a body's force becomes the force its whole subtree needs - the force its joint must
/// transmit. A tree's root adds nothing into the world body, which holds it by no joint.
pub fn subtree_bias_forces(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    var reverse_body: u32 = params.counts.body_count;
    while (reverse_body > 1) {
        reverse_body -= 1;
        const parent: u32 = tables.body_parent.load(reverse_body);
        if (parent != 0) {
            const parent_force: robot.Force = state.subtree_bias_forces.loadForce(world, parent);
            const child_force: robot.Force = state.subtree_bias_forces.loadForce(world, reverse_body);
            state.subtree_bias_forces.storeForce(world, parent, parent_force.add(child_force));
        }
    }
}

/// EACH DOF'S BIAS FORCE, one invocation per world and dof: the force of the subtree the dof carries, measured along
/// the dof's axis (`robot.forceAlongDof`) - the joint force the dof must supply to keep the motion as it is.
pub fn bias_joint_forces(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.dof_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const dof: u32 = handled.element;
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    const body: u32 = tables.dof_body.load(dof);
    const axis: robot.Motion = state.dof_axes.loadMotion(world, dof);
    const subtree_force: robot.Force = state.subtree_bias_forces.loadForce(world, body);
    state.bias_joint_forces.store(world, dof, robot.forceAlongDof(axis, subtree_force));
}

// -- THE PASSIVE FORCES --
//
// A joint can carry its own spring and damper, forces that come from the mechanism rather than from any motor. A
// damper opposes motion: on each of a joint's dofs it pushes back with `damping * rate`. A spring pulls a hinge or a
// slide back toward its reference position, `stiffness * (position - reference)` (the reference pose's value, from the
// model). A ball or a free joint carries no spring in robot.zig. Each dof's passive force is therefore its own: no
// sum crosses dofs, and one invocation per world and dof computes it, in robot.zig's order - the damper's term, then
// the spring's - each only when its coefficient is not zero, as robot.zig does.
//
// Read: joint_velocities, joint_positions, and the model's damping, stiffness and reference positions. Written:
// passive_joint_forces.

// ------------------------------------------------------------------------------------------------------------------
// PASSIVE AND ACTUATOR FORCES: springs, damping, the actuators' forces and their joint forces
// ------------------------------------------------------------------------------------------------------------------

/// EACH DOF'S PASSIVE FORCE, one invocation per world and dof - robot.zig's `passive` for a dof (tendons are refused
/// before packing, `refuseUnsimulatedFeatures`): zero, less its joint's damping times the dof's rate, less - for a
/// hinge or a slide, whose one dof this is - its stiffness times the coordinate's distance from its reference. MJW
/// computes it per joint (`_spring_damper_dof_passive`); per dof keeps robot.zig's order without any dof waiting for
/// another.
pub fn passive_joint_forces(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.dof_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const dof: u32 = handled.element;
    const tables: ModelTablesLayout = params.layout.model_u;
    const constants: ModelConstantsLayout = params.layout.model_f;
    const state: WorldStateLayout = params.layout.world_f;
    const joint: u32 = tables.dof_joint.load(dof);
    var passive_force: f32 = 0.0;
    // The damper: on every dof of its joint, against the dof's rate.
    const damping: f32 = constants.joint_damping.load(joint);
    if (damping != 0.0) {
        const rate: f32 = state.joint_velocities.load(world, dof);
        passive_force -= damping * rate;
    }
    // The spring: on a hinge's or a slide's one dof, toward the reference position. The type is read only for a joint
    // that has a spring at all, as robot.zig reads it.
    const stiffness: f32 = constants.joint_stiffness.load(joint);
    if (stiffness != 0.0) {
        const joint_type: robot.JointType = typeOfJoint(joint);
        if (joint_type == .hinge or joint_type == .slide) {
            const first_coordinate: u32 = tables.joint_first_coordinate.load(joint);
            const joint_position: f32 = state.joint_positions.load(world, first_coordinate);
            const spring_reference: f32 = constants.joint_reference_position.load(joint);
            passive_force -= stiffness * (joint_position - spring_reference);
        }
    }
    state.passive_joint_forces.store(world, dof, passive_force);
}

// -- ACTUATION --
//
// An actuator turns a CONTROL - the number a policy or a controller sets each step - into a force on a joint, in
// robot.zig's three steps:
//
//     the control       clamped to the actuator's range, when it has one
//     the activation    an internal state some actuators carry: none (the control drives the force directly), an
//                       integrator (the control sets its rate), or a filter (it chases the control with a time
//                       constant, by Euler or exactly) - its RATE is written here and integrated by the advance, and
//                       the force reads its current value
//     the force         affine in that input and in the actuator's length and velocity, then clamped to its range
//                       when it has one:   gain x input + bias0 + bias1 x length + bias2 x velocity
//
// A joint actuator's length and velocity are its joint's coordinate and rate (the gear is folded into the gain and the
// bias), and its force acts on its joint's one dof. Every actuator is independent of the others - one invocation per
// world and actuator. Then each dof GATHERS the forces of the actuators acting on it, in actuator order
// (`dof_actuators`), where MuJoCo Warp scatters each force onto its dof with an atomic add: the gather's sum is
// robot.zig's, to the bit, and the same on every run.
//
// Read: controls, activations, joint_positions, joint_velocities, and the model's actuator tables. Written:
// actuator_lengths, actuator_velocities, activation_rates, actuator_forces, actuator_joint_forces.

/// EACH ACTUATOR'S FORCE, one invocation per world and actuator - robot.zig's `actuation` for one actuator, after its
/// `transmission` (MJW: `transmission`, `_actuator_velocity`, `_actuator_force`). The length and velocity, the clamped
/// control, the activation's rate and the force are each written for the stages after.
pub fn actuator_forces(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.actuator_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const actuator: u32 = handled.element;
    const tables: ModelTablesLayout = params.layout.model_u;
    const constants: ModelConstantsLayout = params.layout.model_f;
    const state: WorldStateLayout = params.layout.world_f;
    // The transmission: a joint actuator's actuator_length and actuator_velocity are its joint's coordinate and rate.
    const joint: u32 = tables.actuator_target.load(actuator);
    const first_coordinate: u32 = tables.joint_first_coordinate.load(joint);
    const first_dof: u32 = tables.joint_first_dof.load(joint);
    const actuator_length: f32 = state.joint_positions.load(world, first_coordinate);
    const actuator_velocity: f32 = state.joint_velocities.load(world, first_dof);
    state.actuator_lengths.store(world, actuator, actuator_length);
    state.actuator_velocities.store(world, actuator, actuator_velocity);
    // The control, clamped to its range when it has one.
    const commanded: f32 = state.controls.load(world, actuator);
    const control_limited: bool = tables.actuator_control_limited.load(actuator) != 0;
    const control: f32 = if (control_limited) clamped: {
        const control_range: [2]f32 = constants.actuator_control_range.loadPair(actuator);
        break :clamped clamp(commanded, control_range[0], control_range[1]);
    } else commanded;
    // The activation: its rate written, its current value the force's input - or the control itself, for none.
    const activation_index: u32 = tables.actuator_activation_index.load(actuator);
    const dynamics: ActivationDynamics = @fromBackingInt(@intCast(tables.actuator_dynamics.load(actuator)));
    const input: f32 = switch (dynamics) {
        .none => control,
        .integrator => integrated: {
            state.activation_rates.store(world, activation_index, control);
            break :integrated state.activations.load(world, activation_index);
        },
        .filter => filtered: {
            const activation: f32 = state.activations.load(world, activation_index);
            const time_constant: f32 = constants.actuator_time_constant.load(actuator);
            const rate: f32 = (control - activation) / time_constant;
            state.activation_rates.store(world, activation_index, rate);
            break :filtered activation;
        },
        .filter_exact => filtered_exactly: {
            // The exact update `w += (u - w)(1 - e^(-dt/tau))`, stable for any time constant, reported as the
            // equivalent rate so the advance integrates every activation alike.
            const activation: f32 = state.activations.load(world, activation_index);
            const time_constant: f32 = constants.actuator_time_constant.load(actuator);
            const timestep: f32 = params.options.timestep;
            const alpha: f32 = 1.0 - @exp(-timestep / time_constant);
            const rate: f32 = (control - activation) * alpha / timestep;
            state.activation_rates.store(world, activation_index, rate);
            break :filtered_exactly activation;
        },
    };
    // The force: affine in the input, the length and the velocity, then clamped to its range when it has one.
    const gain: f32 = constants.actuator_gain.load(actuator);
    const bias: Vec = constants.actuator_bias.loadVec(actuator);
    const affine_force: f32 = gain * input + bias[0] + bias[1] * actuator_length + bias[2] * actuator_velocity;
    const force_limited: bool = tables.actuator_force_limited.load(actuator) != 0;
    const force: f32 = if (force_limited) clamped: {
        const force_range: [2]f32 = constants.actuator_force_range.loadPair(actuator);
        break :clamped clamp(affine_force, force_range[0], force_range[1]);
    } else affine_force;
    state.actuator_forces.store(world, actuator, force);
}

/// EACH DOF'S ACTUATOR FORCE, one invocation per world and dof: the forces of the joint actuators acting on the dof,
/// added in actuator order (`dof_actuators`) from zero - robot.zig's `+=` into a cleared array, to the bit, where
/// MJW's `_qfrc_actuator` scatters with an atomic add.
pub fn actuator_joint_forces(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.dof_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const dof: u32 = handled.element;
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    const first_entry: u32 = tables.dof_first_actuator.load(dof);
    const end_entry: u32 = first_entry + tables.dof_actuator_count.load(dof);
    var joint_force: f32 = 0.0;
    var entry: u32 = first_entry;
    while (entry < end_entry) : (entry += 1) {
        const actuator: u32 = tables.dof_actuators.load(entry);
        joint_force += state.actuator_forces.load(world, actuator);
    }
    state.actuator_joint_forces.store(world, dof, joint_force);
}

// -- THE SERVO --
//
// The tracking task's servo (`robot.servoTorques`) pulls each world toward a target pose with an implicit spring at
// every joint, then asks the model for the torques that give those accelerations - inverse dynamics through the mass
// matrix and the bias forces the step has just computed, the free root's own six dofs left to respond. Its torques are
// the world's applied forces, which the smooth forces read next. Three kernels, robot.zig's functions in each:
//
//     servo_errors          per world and joint   each joint's position error toward its target
//                                                 (`robot.jointPositionDifference`, `differentiatePos`'s per joint)
//     servo_accelerations   per world and dof     each dof's wanted acceleration, the spring at the step's end
//                                                 (`robot.stableSpringAccelToward`), bounded - the root's six zero
//     servo_torques         per world             for a free root, its 6 x 6 block solved for its own acceleration
//                                                 (`robot.rootBlockAcceleration`); then M a + the bias forces
//                                                 (`robot.inverseDynamics`), the root's six torques zero
//
// Read: joint_positions, joint_velocities, servo_targets, servo_target_velocities, mass_matrix, bias_joint_forces.
// Written: servo_errors, servo_accelerations, applied_joint_forces.

/// Dof `dof`'s spring frequency in world `world` - `robot.LimbStiffness.dofFrequency` on the device: with the task's
/// limb stiffness on, its limb's at the stiffness the world's applied action gives it (the numbers after the joints',
/// one per limb); otherwise, and for the free root's dofs, the law's own.
fn dofSpringFrequency(world: u32, dof: u32) f32 {
    const options: StepOptions = params.options;
    if (options.limb_stiffness != .enabled) {
        return options.servo_frequency;
    }
    const limb: u32 = params.layout.model_u.dof_limb.load(dof);
    if (limb == robot.no_limb) {
        return options.servo_frequency;
    }
    const joint_numbers: u32 = params.counts.action_count - params.counts.limb_count;
    const stiffness: f32 = params.layout.world_f.applied_actions.load(world, joint_numbers + limb);
    return robot.limbSpringFrequency(.{ .frequency = options.servo_frequency }, stiffness);
}

/// The dofs a free root owns - six, if joint 0 is a free joint - which the servo does not drive (`robot.rootDofCount`).
fn servoRootDofCount() u32 {
    if (params.counts.joint_count == 0) {
        return 0;
    }
    const first_joint_type: robot.JointType = typeOfJoint(0);
    return if (first_joint_type == .free) 6 else 0;
}

/// ONE WORLD'S MASS-MATRIX PRODUCT for the servo's torques (`robot.multiplyByMassMatrix`): the world's `mass_matrix`
/// times its `servo_accelerations`, the product built in its `applied_joint_forces` - robot.zig's `mulM` in its order.
const ServoMassProduct = struct {
    world: u32,

    pub fn rowStart(storage: ServoMassProduct, dof: u32) u32 {
        _ = storage;
        return params.layout.model_u.mass_row_start.load(dof);
    }
    pub fn rowEntries(storage: ServoMassProduct, dof: u32) u32 {
        _ = storage;
        return params.layout.model_u.mass_row_entry_count.load(dof);
    }
    pub fn column(storage: ServoMassProduct, entry: u32) u32 {
        _ = storage;
        return params.layout.model_u.mass_entry_column.load(entry);
    }
    pub fn massEntry(storage: ServoMassProduct, entry: u32) f32 {
        return params.layout.world_f.mass_matrix.load(storage.world, entry);
    }
    pub fn input(storage: ServoMassProduct, dof: u32) f32 {
        return params.layout.world_f.servo_accelerations.load(storage.world, dof);
    }
    pub fn output(storage: ServoMassProduct, dof: u32) f32 {
        return params.layout.world_f.applied_joint_forces.load(storage.world, dof);
    }
    pub fn setOutput(storage: ServoMassProduct, dof: u32, value: f32) void {
        params.layout.world_f.applied_joint_forces.store(storage.world, dof, value);
    }
};

/// ONE WORLD'S MASS-MATRIX PRODUCT for the servo's backward (`robot.multiplyByMassMatrix`): the world's `mass_matrix`
/// times nu (`adjoint_servo_multipliers`), the product built in `adjoint_servo_mass_multipliers` - robot.zig's `mulM`
/// in its order.
const ServoMultiplierMassProduct = struct {
    world: u32,

    pub fn rowStart(storage: ServoMultiplierMassProduct, dof: u32) u32 {
        _ = storage;
        return params.layout.model_u.mass_row_start.load(dof);
    }
    pub fn rowEntries(storage: ServoMultiplierMassProduct, dof: u32) u32 {
        _ = storage;
        return params.layout.model_u.mass_row_entry_count.load(dof);
    }
    pub fn column(storage: ServoMultiplierMassProduct, entry: u32) u32 {
        _ = storage;
        return params.layout.model_u.mass_entry_column.load(entry);
    }
    pub fn massEntry(storage: ServoMultiplierMassProduct, entry: u32) f32 {
        return params.layout.world_f.mass_matrix.load(storage.world, entry);
    }
    pub fn input(storage: ServoMultiplierMassProduct, dof: u32) f32 {
        return params.layout.world_f.adjoint_servo_multipliers.load(storage.world, dof);
    }
    pub fn output(storage: ServoMultiplierMassProduct, dof: u32) f32 {
        return params.layout.world_f.adjoint_servo_mass_multipliers.load(storage.world, dof);
    }
    pub fn setOutput(storage: ServoMultiplierMassProduct, dof: u32, value: f32) void {
        params.layout.world_f.adjoint_servo_mass_multipliers.store(storage.world, dof, value);
    }
};

/// A FREE ROOT's 6 x 6 BLOCK SYSTEM FOR ITS MULTIPLIERS in world `world`, as robot.zig's `servoTorquesBackward` builds
/// it: each row r the mass matrix's root entries M[r][c], then its right-hand side -M_rj tau-bar_j, the joints' torque
/// cotangents (`adjoint_multipliers`) through their coupling to the root, taken over the joint dofs in order - the
/// forward's block (`rootBlockSystem`) with tau-bar in the joints' accelerations' place and no bias.
fn rootBlockMultiplierSystem(world: u32) [6][7]f32 {
    const state: WorldStateLayout = params.layout.world_f;
    const dof_count: u32 = params.counts.dof_count;
    var system: [6][7]f32 = undefined;
    var row: u32 = 0;
    while (row < 6) : (row += 1) {
        var right_hand_side: f32 = 0;
        var joint_dof: u32 = 6;
        while (joint_dof < dof_count) : (joint_dof += 1) {
            const coupling: f32 = massMatrixEntry(world, joint_dof, row);
            right_hand_side -= coupling * state.adjoint_multipliers.load(world, joint_dof);
        }
        var column: u32 = 0;
        while (column < 6) : (column += 1) {
            const higher: u32 = @max(row, column);
            const lower: u32 = @min(row, column);
            system[row][column] = massMatrixEntry(world, higher, lower);
        }
        system[row][6] = right_hand_side;
    }
    return system;
}

// ------------------------------------------------------------------------------------------------------------------
// THE SERVO: each dof's error toward its target, its spring's acceleration (a stiffness per limb where on), and
// the torques inverse dynamics gives for them
// ------------------------------------------------------------------------------------------------------------------

/// EACH JOINT'S POSITION ERROR TOWARD THE SERVO'S TARGET, one invocation per world and joint - robot.zig's
/// `differentiatePos` for one joint over a step of one (`robot.jointPositionDifference`): the joint's coordinates and
/// its target's, a value per dof - a ball's and a free root's turn a rotation vector.
pub fn servo_errors(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.joint_count);
    if (!handled.in_range) {
        return;
    }
    if (params.options.servo == .off) {
        return;
    }
    const world: u32 = handled.world;
    const joint: u32 = handled.element;
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    const joint_type: robot.JointType = typeOfJoint(joint);
    const first_coordinate: u32 = tables.joint_first_coordinate.load(joint);
    const first_dof: u32 = tables.joint_first_dof.load(joint);
    const coordinates: robot.JointCoordinates =
        loadJointCoordinates(state.joint_positions, world, joint_type, first_coordinate);
    const target_coordinates: robot.JointCoordinates =
        loadJointCoordinates(state.servo_targets, world, joint_type, first_coordinate);
    // `differentiatePos` over a step of one: its inverse step, 1 / 1, is one.
    const errors: robot.JointVelocity = robot.jointPositionDifference(joint_type, coordinates, target_coordinates, 1.0);
    var dof_offset: u32 = 0;
    while (dof_offset < joint_type.dofCount()) : (dof_offset += 1) {
        state.servo_errors.store(world, first_dof + dof_offset, errors.numbers[dof_offset]);
    }
}

/// EACH DOF'S WANTED ACCELERATION, one invocation per world and dof - the servo's spring at the end of the step
/// (`robot.stableSpringAccelToward`), toward the dof's target velocity when the servo is toward motion and toward rest
/// otherwise, bounded by the servo's largest acceleration; a free root's six dofs zero here, their own acceleration
/// solved by `servo_torques`.
pub fn servo_accelerations(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.dof_count);
    if (!handled.in_range) {
        return;
    }
    if (params.options.servo == .off) {
        return;
    }
    const world: u32 = handled.world;
    const dof: u32 = handled.element;
    const state: WorldStateLayout = params.layout.world_f;
    if (dof < servoRootDofCount()) {
        state.servo_accelerations.store(world, dof, 0.0);
        return;
    }
    const options: StepOptions = params.options;
    const moving_target: f32 = if (options.servo == .toward_motion)
        state.servo_target_velocities.load(world, dof)
    else
        0.0;
    const want: f32 = robot.stableSpringAccelToward(
        state.servo_errors.load(world, dof),
        state.joint_velocities.load(world, dof),
        moving_target,
        dofSpringFrequency(world, dof),
        options.servo_damping,
        options.timestep,
    );
    const bound: f32 = options.servo_max_acceleration;
    state.servo_accelerations.store(world, dof, clamp(want, -bound, bound));
}

/// A FREE ROOT's 6 x 6 BLOCK SYSTEM in world `world`, as robot.zig's `floatingBaseTorques` builds it: each row r the
/// mass matrix's root entries M[r][c], then its right-hand side -(c_r + M_rj a_j), the bias force less the joints'
/// wanted accelerations through their coupling to the root, taken over the joint dofs in order.
fn rootBlockSystem(world: u32) [6][7]f32 {
    const state: WorldStateLayout = params.layout.world_f;
    const dof_count: u32 = params.counts.dof_count;
    var system: [6][7]f32 = undefined;
    var row: u32 = 0;
    while (row < 6) : (row += 1) {
        var right_hand_side: f32 = -state.bias_joint_forces.load(world, row);
        var joint_dof: u32 = 6;
        while (joint_dof < dof_count) : (joint_dof += 1) {
            // M[r][j] for a joint dof j below the root: its entry in j's row, at the root's column r.
            const coupling: f32 = massMatrixEntry(world, joint_dof, row);
            right_hand_side -= coupling * state.servo_accelerations.load(world, joint_dof);
        }
        var column: u32 = 0;
        while (column < 6) : (column += 1) {
            const higher: u32 = @max(row, column);
            const lower: u32 = @min(row, column);
            system[row][column] = massMatrixEntry(world, higher, lower);
        }
        system[row][6] = right_hand_side;
    }
    return system;
}

/// THE SERVO's TORQUES, one invocation per world - robot.zig's `servoTorques` after its accelerations. For a free root,
/// `floatingBaseTorques`: its 6 x 6 block from the mass matrix's root rows, its right-hand side -(c_r + M_rj a_j) taken
/// over the joints in dof order, solved for the root's own acceleration (`robot.rootBlockAcceleration`). Then
/// `inverseDynamics` on the whole: M a by robot.zig's product into the applied forces, the bias forces added, and a
/// free root's six torques zero - nothing actuates the root.
pub fn servo_torques(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    if (params.options.servo == .off) {
        return;
    }
    const state: WorldStateLayout = params.layout.world_f;
    const dof_count: u32 = params.counts.dof_count;
    const root_dofs: u32 = servoRootDofCount();
    if (root_dofs == 6) {
        const root_acceleration: [6]f32 = robot.rootBlockAcceleration(rootBlockSystem(world));
        var root_dof: u32 = 0;
        while (root_dof < 6) : (root_dof += 1) {
            state.servo_accelerations.store(world, root_dof, root_acceleration[root_dof]);
        }
    }
    const product: ServoMassProduct = .{ .world = world };
    robot.multiplyByMassMatrix(product, dof_count);
    var dof: u32 = 0;
    while (dof < dof_count) : (dof += 1) {
        const torque: f32 = state.applied_joint_forces.load(world, dof) + state.bias_joint_forces.load(world, dof);
        state.applied_joint_forces.store(world, dof, torque);
    }
    dof = 0;
    while (dof < root_dofs) : (dof += 1) {
        state.applied_joint_forces.store(world, dof, 0.0);
    }
}

/// THE SERVO's EFFORT, one invocation per world, each physics step right after its torques - the CPU fleet's
/// `driveOnce` adding its own: every actuated dof's torque at the velocity it acts through (`robot.addDofEffort`, dof
/// after dof), added into the world's sums for its decision.
pub fn accumulate_effort(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const state: WorldStateLayout = params.layout.world_f;
    const weight: f32 = params.layout.model_f.character_weight.load(0);
    const timestep: f32 = params.options.timestep;
    var sums: robot.EffortSums = .{
        .energy = state.effort_energy.load(world, 0),
        .torque_squares = state.effort_torque_squares.load(world, 0),
    };
    var dof: u32 = servoRootDofCount();
    while (dof < params.counts.dof_count) : (dof += 1) {
        const torque: f32 = state.applied_joint_forces.load(world, dof);
        const velocity: f32 = state.joint_velocities.load(world, dof);
        robot.addDofEffort(&sums, torque, velocity, timestep, weight);
    }
    state.effort_energy.store(world, 0, sums.energy);
    state.effort_torque_squares.store(world, 0, sums.torque_squares);
}

/// EACH WORLD's DECISION BEGUN, one invocation per world, at a decision's start (`decision_start_program`): its effort
/// zeroed for the decision's sums, as the CPU fleet's `step` zeroes its characters', and no physics step of it taken
/// yet (`decision_steps`), where a world commanded by pose begins its ramp (`filter_actions`).
pub fn begin_decision(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    params.layout.world_f.effort_energy.store(world, 0, 0.0);
    params.layout.world_f.effort_torque_squares.store(world, 0, 0.0);
    params.layout.world_u.decision_steps.store(world, 0, 0);
}

// -- THE SMOOTH ACCELERATION --
//
// The smooth acceleration is how the robot accelerates under every force except the constraints': gravity, the
// centrifugal and Coriolis forces of its own motion, the springs and damping in its joints, its actuators, and any
// force applied from outside, all summed in `smooth_joint_forces`. Then `smooth_joint_accelerations = M^-1
// smooth_joint_forces`. Contacts and joint limits are what this leaves out; in MuJoCo's formulation the constraint
// forces are found starting from this acceleration.
//
// Two kernels: one invocation per world and dof adds each dof's forces up, in robot.zig's order; one per world then
// solves with the factor.
//
// Read: applied_joint_forces, actuator_joint_forces, passive_joint_forces, bias_joint_forces, mass_factor,
// mass_factor_inverse_diagonal. Written: smooth_joint_forces, smooth_joint_accelerations.

// ------------------------------------------------------------------------------------------------------------------
// THE SMOOTH ACCELERATION: every force but the constraints', and the acceleration it gives through the factored
// mass matrix
// ------------------------------------------------------------------------------------------------------------------

/// EACH DOF'S SMOOTH FORCE, one invocation per world and dof: the applied, actuator and passive forces, less the bias
/// force - summed in robot.zig's order, `((applied + actuator) + passive) - bias` (its `forwardDynamics`). MJW's
/// `_qfrc_smooth` sums `((passive - bias) + actuator) + applied`, which rounds differently in the last bit.
pub fn smooth_joint_forces(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.dof_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const dof: u32 = handled.element;
    const state: WorldStateLayout = params.layout.world_f;
    const applied_force: f32 = state.applied_joint_forces.load(world, dof);
    const actuator_force: f32 = state.actuator_joint_forces.load(world, dof);
    const passive_force: f32 = state.passive_joint_forces.load(world, dof);
    const bias_force: f32 = state.bias_joint_forces.load(world, dof);
    const smooth_force: f32 = applied_force + actuator_force + passive_force - bias_force;
    state.smooth_joint_forces.store(world, dof, smooth_force);
}

/// THE SMOOTH ACCELERATION, one invocation per world: smooth_joint_accelerations = M^-1 smooth_joint_forces - the
/// acceleration the forces other than the constraints' would cause - the forces copied into the acceleration and solved
/// in place with the factor (`robot.solveLdl`), as robot.zig's `forwardDynamics` solves.
pub fn solve_smooth_acceleration(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const state: WorldStateLayout = params.layout.world_f;
    var dof: u32 = 0;
    while (dof < params.counts.dof_count) : (dof += 1) {
        state.smooth_joint_accelerations.store(world, dof, state.smooth_joint_forces.load(world, dof));
    }
    const storage: SmoothAccelerationSolve = .{ .world = world };
    robot.solveLdl(storage, params.counts.dof_count);
}

// -- CONSTRAINTS: THE ROWS EACH WORLD'S LIMITS MAKE --
//
// A joint with a range has two ENDS, and each end can push back: a constraint ROW, in MuJoCo's language, is one such
// push - one scalar condition the solver will hold, here that the joint stay on the right side of its end. Which rows
// exist changes every step, as joints come near their ends and leave them again, so the rows are found each step in
// two passes, and always in the same order:
//
//     limit_candidates     per world and CANDIDATE - both ends of every limited joint, in joint order, the lower
//                          end first: the distance to the end, and whether it is inside the joint's MARGIN, the
//                          distance at which the end starts to push
//     constraint_rows      per world: the active candidates, packed into rows from row 0 in candidate order
//     project_constraints  per world and row: what the solver needs of each row - its inertia, its velocity, its
//                          softness, the acceleration it asks for
//
// The order is robot.zig's own (`makeConstraints`, lower end then upper, joint by joint) and MuJoCo's, and it never
// depends on which invocation finishes first: every candidate has its fixed slot, and one invocation per world packs
// them. (MuJoCo Warp hands out rows with an atomic counter instead, so its rows come in whatever order its threads
// reach them.) The packing walks a world's candidates one by one, but there are only two per limited joint.
//
// Read: joint_positions, joint_velocities, the mass matrix's factor, the limited joints' range, margin, softness and
// impedance. Written: limit_candidate_distance, limit_candidate_active, constraint_row_kind, constraint_row_source,
// constraint_violation,
// the rows' Jacobians (constraint_jacobian_values, constraint_jacobian_dofs, constraint_jacobian_nonzero_count),
// constraint_row_count, and each row's projection (constraint_inverse_inertia_jacobian, constraint_inertia,
// constraint_velocity, constraint_regularizer, constraint_target_acceleration).

/// One floor slot of `world` written: its contact if there is one - position, distance and frame, the frame from the
/// floor's normal and the contact's tangent hint (`robot.contactFrame`) - or empty, every number zero.
fn storeFloorSlot(
    world: u32,
    slot: u32,
    normal: Vec,
    contact_or_none: ?robot.PlaneContact,
) void {
    const filled: WorldArray(.world_u, .floor_slots) = params.layout.world_u.floor_slot_filled;
    const state: WorldStateLayout = params.layout.world_f;
    // An empty slot is all zeros, so two engines that agree on which slots hold contacts agree on every number.
    const contact: robot.PlaneContact = contact_or_none orelse {
        filled.store(world, slot, 0);
        state.floor_slot_positions.storeVec(world, slot, vec(0, 0, 0));
        state.floor_slot_distances.store(world, slot, 0);
        state.floor_slot_first_tangents.storeVec(world, slot, vec(0, 0, 0));
        state.floor_slot_second_tangents.storeVec(world, slot, vec(0, 0, 0));
        return;
    };
    const tangents: [2]Vec = robot.contactFrame(normal, contact.tangent_hint);
    filled.store(world, slot, 1);
    state.floor_slot_positions.storeVec(world, slot, contact.position);
    state.floor_slot_distances.store(world, slot, contact.distance);
    state.floor_slot_first_tangents.storeVec(world, slot, tangents[0]);
    state.floor_slot_second_tangents.storeVec(world, slot, tangents[1]);
}

// ------------------------------------------------------------------------------------------------------------------
// CONTACTS: each world's geoms against the floor, robot.zig's own collision functions
// ------------------------------------------------------------------------------------------------------------------

/// THE FLOOR'S CONTACTS, one invocation per world and geom - robot.zig's `pushFloorContacts` for one geom: MuJoCo's
/// plane functions, robot.zig's own (`robot.planeSphere`, `planeCapsule`, `planeBox`), on the geom's pose in the
/// world, each of its slots filled with a contact or left empty, in the order robot.zig pushes them. A capsule's axis
/// is its local y, zimr's convention. With no floor nothing is written: what reads the slots reads the switch first.
pub fn floor_contacts(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.geom_count);
    if (!handled.in_range) {
        return;
    }
    if (params.options.floor_contacts == .disabled) {
        return;
    }
    const world: u32 = handled.world;
    const geom: u32 = handled.element;
    const tables: ModelTablesLayout = params.layout.model_u;
    const slot_count: u32 = tables.geom_floor_slot_count.load(geom);
    if (slot_count == 0) {
        return;
    }
    const first_slot: u32 = tables.geom_first_floor_slot.load(geom);
    const constants: ModelConstantsLayout = params.layout.model_f;
    const state: WorldStateLayout = params.layout.world_f;
    const up: Vec = vec(0, 0, 1);
    const plane: robot.Plane = .{ .point = vec(0, 0, params.options.floor_height), .normal = up };
    const margin: f32 = params.options.floor_margin;
    const center: Vec = state.geom_positions.loadVec(world, geom);
    const rotation: Vec = state.geom_orientations.loadVec(world, geom);
    const size: Vec = constants.geom_size.loadVec(geom);
    const geom_type: GeomType = typeOfGeom(geom);
    switch (geom_type) {
        .sphere => {
            const slot: ?robot.PlaneContact = robot.planeSphere(plane, center, size[0], margin);
            storeFloorSlot(world, first_slot, up, slot);
        },
        .capsule => {
            const axis: Vec = rotate(rotation, vec(0, 1, 0));
            const slots: [2]?robot.PlaneContact = robot.planeCapsule(plane, center, axis, size[1], size[0], margin);
            for (slots, 0..) |slot, index| {
                storeFloorSlot(world, first_slot + _u32(index), up, slot);
            }
        },
        .box => {
            const half_extent: Vec = vec(size[0], size[1], size[2]);
            const slots: [4]?robot.PlaneContact = robot.planeBox(plane, center, rotation, half_extent, margin);
            for (slots, 0..) |slot, index| {
                storeFloorSlot(world, first_slot + _u32(index), up, slot);
            }
        },
        .cylinder => {
            // zimr's cylinder lies along its local y; its local x is taken when its cap lies flat.
            const axis: Vec = rotate(rotation, vec(0, 1, 0));
            const side: Vec = rotate(rotation, vec(1, 0, 0));
            const slots: [4]?robot.PlaneContact =
                robot.planeCylinder(plane, center, axis, side, size[1], size[0], margin);
            for (slots, 0..) |slot, index| {
                storeFloorSlot(world, first_slot + _u32(index), up, slot);
            }
        },
        else => {},
    }
}

// ------------------------------------------------------------------------------------------------------------------
// THE CONSTRAINT ROWS: the joint limits and contacts that bind, their rows, and their projection
// ------------------------------------------------------------------------------------------------------------------

/// EACH LIMIT CANDIDATE'S DISTANCE TO ITS END, one invocation per world and candidate. Candidate c is an end of joint
/// `limited_joints[c / 2]` - the lower end when c is even, the upper when it is odd - and its distance is how far the
/// joint is from that end, measured toward the inside of the range:
///
///     lower end    distance = q - lo        positive inside the range, negative once q has passed below lo
///     upper end    distance = hi - q        positive inside the range, negative once q has passed above hi
///
/// The candidate is ACTIVE - it will become a row - while its distance is below the joint's margin: the end begins to
/// push before the joint reaches it when the margin is positive, and only once the joint is past it when the margin
/// is zero. robot.zig computes both in exactly this arithmetic.
pub fn limit_candidates(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.limit_candidate_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const candidate: u32 = handled.element;
    const tables: ModelTablesLayout = params.layout.model_u;
    const constants: ModelConstantsLayout = params.layout.model_f;
    const state: WorldStateLayout = params.layout.world_f;
    const joint: u32 = tables.limited_joints.load(candidate / 2);
    const is_upper_end: bool = candidate % 2 == 1;
    const coordinate: u32 = tables.joint_first_coordinate.load(joint);
    const joint_position: f32 = state.joint_positions.load(world, coordinate);
    const range: [2]f32 = constants.joint_range.loadPair(joint);
    const lower_end: f32 = range[0];
    const upper_end: f32 = range[1];
    const distance_to_end: f32 = if (is_upper_end) upper_end - joint_position else joint_position - lower_end;
    const margin: f32 = constants.joint_limit_margin.load(joint);
    // robot.zig's own test, word for word - an end is skipped when its distance is at or beyond the margin - rather
    // than `distance < margin`: the two agree for every number, but not for NaN, where only this form keeps the row.
    // A joint gone NaN then keeps a NaN row, as on the CPU, instead of silently losing its limit.
    const is_beyond_margin: bool = distance_to_end >= margin;
    // A model whose options disable its constraints makes no row (robot.zig makes none: `makeConstraints` is skipped).
    const constraints_enabled: bool = params.options.constraints == .enabled;
    const is_active: bool = constraints_enabled and !is_beyond_margin;
    params.layout.efc_f.limit_candidate_distance.store(world, candidate, distance_to_end);
    params.layout.world_u.limit_candidate_active.store(world, candidate, @intFromBool(is_active));
}

/// ONE FLOOR CONTACT, as its rows need it: the slot it fills, its body (the geom's - the world is the other, which
/// moves nowhere), its friction (the larger of the geom's and the floor's, MuJoCo's rule), its frame's two tangents,
/// the contact point from the frame origin the dof axes are about (the root's subtree centre of mass, MuJoCo's
/// `cdof` convention), its body's chain of dofs, its violation (the distance less the margin) and, for the reference
/// pose's inertia, the two bodies' translation weights summed.
const FloorContact = struct {
    slot: u32,
    body: u32,
    friction: f32,
    tangents: [2]Vec,
    point_from_origin: Vec,
    chain_start: u32,
    chain_length: u32,
    violation: f32,
    translation_weight: f32,
};

/// THE FLOOR's NORMAL: the device's floor faces up (`StepOptions.setFloor` refuses another), and every floor contact's
/// frame, its rows' edges and their backward stand on it.
const floor_contact_normal: Vec = vec(0, 0, 1);

/// World `world`'s contact in floor slot `slot`, read as the slot stands (`FloorContact`): a slot `floorContactAt`
/// finds a contact in - as a floor row's source slot is, the rows kernel having packed the row from it this step.
fn floorContactIn(world: u32, slot: u32) FloorContact {
    const tables: ModelTablesLayout = params.layout.model_u;
    const constants: ModelConstantsLayout = params.layout.model_f;
    const state: WorldStateLayout = params.layout.world_f;
    const margin: f32 = params.options.floor_margin;
    const distance: f32 = state.floor_slot_distances.load(world, slot);
    const geom: u32 = tables.floor_slot_geom.load(slot);
    const body: u32 = tables.geom_body.load(geom);
    const root: u32 = tables.body_root.load(body);
    const position: Vec = state.floor_slot_positions.loadVec(world, slot);
    const world_weight: f32 = constants.body_translation_inverse_weight.load(robot.world_body);
    const body_weight: f32 = constants.body_translation_inverse_weight.load(body);
    const contact: FloorContact = .{
        .slot = slot,
        .body = body,
        .friction = @max(constants.geom_friction.load(geom), params.options.floor_friction),
        .tangents = .{
            state.floor_slot_first_tangents.loadVec(world, slot),
            state.floor_slot_second_tangents.loadVec(world, slot),
        },
        .point_from_origin = position - state.subtree_centres_of_mass.loadVec(world, root),
        .chain_start = tables.body_chain_start.load(body),
        .chain_length = tables.body_chain_length.load(body),
        .violation = distance - margin,
        .translation_weight = world_weight + body_weight,
    };
    return contact;
}

/// World `world`'s contact in floor slot `slot` (`FloorContact`) - none when the slot is empty, or when its contact is
/// at its margin or beyond: not touching, and not close enough to matter (robot.zig's `addContactRows`).
fn floorContactAt(world: u32, slot: u32) ?FloorContact {
    const state: WorldStateLayout = params.layout.world_f;
    if (params.layout.world_u.floor_slot_filled.load(world, slot) == 0) {
        return null;
    }
    const margin: f32 = params.options.floor_margin;
    const distance: f32 = state.floor_slot_distances.load(world, slot);
    if (distance >= margin) {
        return null;
    }
    return floorContactIn(world, slot);
}

/// ONE EDGE OF A CONTACT's FRICTION PYRAMID, as row `row` of `world` (robot.zig's `addContactRows`): pushing along the
/// edge is pushing along the normal while sliding along `tangent` in the direction of `sign`, so its Jacobian is the
/// normal's plus sign x mu x the tangent's. Each is the contact point's motion along that direction per unit of each
/// chain dof's velocity (robot.zig's `jacPoint`: lin + ang x the point from the origin), stored over the chain's dofs
/// in dof order. Under the reference pose's inertia, the row's is the contact's translation weight x (1 + mu^2).
fn storeContactEdgeRow(
    world: u32,
    row: u32,
    contact: FloorContact,
    tangent: Vec,
    sign: f32,
) void {
    const tables: ModelTablesLayout = params.layout.model_u;
    const integers: WorldIntegersLayout = params.layout.world_u;
    const state: WorldStateLayout = params.layout.world_f;
    const rows: ConstraintRowsLayout = params.layout.efc_f;
    const normal: Vec = floor_contact_normal;
    const first_nonzero: u32 = row * params.counts.row_nonzero_capacity;
    integers.constraint_row_kind.store(world, row, @backingInt(robot.ConstraintKind.contact));
    integers.constraint_row_source.store(world, row, contact.slot);
    rows.constraint_violation.store(world, row, contact.violation);
    integers.constraint_jacobian_nonzero_count.store(world, row, contact.chain_length);
    var link: u32 = 0;
    while (link < contact.chain_length) : (link += 1) {
        const dof: u32 = tables.chain_dofs.load(contact.chain_start + link);
        const motion: robot.Motion = state.dof_axes.loadMotion(world, dof);
        const point_motion: Vec = motion.lin + cross(motion.ang, contact.point_from_origin);
        const along_normal: f32 = dot3(normal, point_motion);
        const along_tangent: f32 = dot3(tangent, point_motion);
        // robot.zig's expression, in its order: the normal's part, then sign x mu x the tangent's.
        const edge_value: f32 = along_normal + sign * contact.friction * along_tangent;
        integers.constraint_jacobian_dofs.store(world, first_nonzero + link, dof);
        rows.constraint_jacobian_values.store(world, first_nonzero + link, edge_value);
    }
    if (params.options.constraint_inertia == .reference_pose) {
        const cone_factor: f32 = 1.0 + contact.friction * contact.friction;
        rows.constraint_inertia.store(world, row, contact.translation_weight * cone_factor);
    }
}

/// THE FLOOR CONTACTS' ROWS of `world`, packed from row `first_row`: for each contact in slot order (robot.zig's
/// contact order, `packFloorSlots`), four rows - one per edge of its friction pyramid, for each tangent and then each
/// sign. Returns the rows packed so far.
fn packContactRows(world: u32, first_row: u32) u32 {
    var rows_packed: u32 = first_row;
    var slot: u32 = 0;
    while (slot < params.counts.floor_slot_count) : (slot += 1) {
        const contact: FloorContact = floorContactAt(world, slot) orelse continue;
        for (contact.tangents) |tangent| {
            for ([_]f32{ 1.0, -1.0 }) |sign| {
                storeContactEdgeRow(world, rows_packed, contact, tangent, sign);
                rows_packed += 1;
            }
        }
    }
    return rows_packed;
}

/// EACH WORLD'S ROWS, one invocation per world: its active candidates, in candidate order, packed into rows from
/// row 0 - each row recording the candidate it came from, its VIOLATION (the candidate's distance minus its joint's
/// margin: zero where the end starts to push, negative the further inside the margin the joint has gone), its
/// Jacobian's one nonzero and - under the reference pose's inertia, MuJoCo's default - its inertia, the joint's
/// inverse weight at the reference pose (MuJoCo's `efc_diagApprox` for a limit). Then the floor's contacts' rows
/// (`packContactRows`), when the worlds have a floor. The world's row count follows. The device's rows hold every
/// candidate and four rows a floor slot (`Counts.constraint_capacity`), so a world never runs out of them.
pub fn constraint_rows(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const tables: ModelTablesLayout = params.layout.model_u;
    const constants: ModelConstantsLayout = params.layout.model_f;
    const integers: WorldIntegersLayout = params.layout.world_u;
    const rows: ConstraintRowsLayout = params.layout.efc_f;
    var rows_packed: u32 = 0;
    var candidate: u32 = 0;
    while (candidate < params.counts.limit_candidate_count) : (candidate += 1) {
        const is_active: bool = integers.limit_candidate_active.load(world, candidate) != 0;
        if (!is_active) {
            continue;
        }
        const joint: u32 = tables.limited_joints.load(candidate / 2);
        const margin: f32 = constants.joint_limit_margin.load(joint);
        const distance_to_end: f32 = rows.limit_candidate_distance.load(world, candidate);
        const violation: f32 = distance_to_end - margin;
        integers.constraint_row_kind.store(world, rows_packed, @backingInt(robot.ConstraintKind.limit));
        integers.constraint_row_source.store(world, rows_packed, candidate);
        rows.constraint_violation.store(world, rows_packed, violation);
        // The row's Jacobian, one nonzero: the distance grows with the joint's velocity at a lower end and shrinks
        // with it at an upper end.
        const is_upper_end: bool = candidate % 2 == 1;
        const jacobian_entry: f32 = if (is_upper_end) -1.0 else 1.0;
        const first_slot: u32 = rows_packed * params.counts.row_nonzero_capacity;
        const joint_dof: u32 = tables.joint_first_dof.load(joint);
        integers.constraint_jacobian_nonzero_count.store(world, rows_packed, 1);
        integers.constraint_jacobian_dofs.store(world, first_slot, joint_dof);
        rows.constraint_jacobian_values.store(world, first_slot, jacobian_entry);
        if (params.options.constraint_inertia == .reference_pose) {
            rows.constraint_inertia.store(world, rows_packed, constants.dof_inverse_weight.load(joint_dof));
        }
        rows_packed += 1;
    }
    // The floor's rows, when the worlds have a floor and the model's constraints are simulated - robot.zig makes no row
    // of any kind for a model whose options disable its constraints, its floor's contacts included.
    const floor_makes_rows: bool = params.options.floor_contacts == .enabled and params.options.constraints == .enabled;
    if (floor_makes_rows) {
        rows_packed = packContactRows(world, rows_packed);
    }
    integers.constraint_row_count.store(world, 0, rows_packed);
}

/// EACH ROW'S PROJECTION, one invocation per world and row slot - robot.zig's `projectConstraints`, row by row, in its
/// arithmetic: everything the solver needs to know of a row, from the row, the mechanism's inertia and its velocity.
///
///     inertia             how hard the row is to accelerate: under MuJoCo's default, the reference pose's, which
///                         the rows kernel has set - no solve; under the exact inertia (MuJoCo's DIAGEXACT),
///                         J M^-1 J^T at the pose the mechanism has now, J's row solved with the world's mass-matrix
///                         factor into M^-1 J^T, the joint accelerations a unit push along the row would cause
///     velocity            J qdot - how fast the row's distance is changing
///     impedance           the row's impedance curve at its violation (`robot.Impedance.at`): how strongly the row
///                         holds, between the curve's minimum and maximum, kept just inside (0, 1)
///     regulariser         R = (1 - impedance) / impedance x inertia - the row's softness as the solver uses it
///     target              the acceleration a damped spring would give the row: -b x velocity - k x impedance x
///                         violation, its stiffness k and damping b from the softness's time constant (never shorter
///                         than two steps) and damping ratio - a floor contact's stiffness term held within the
///                         recovery cap (`StepOptions.contact_recovery_cap`), as robot.zig holds it
///
/// A limit's softness and impedance are its joint's, a floor contact's robot.zig's defaults. A row's Jacobian is
/// sparse, and its sums run over its nonzeros alone, in dof order: robot.zig's dense sums add only products of zero
/// besides, which change no sum, so the two agree to the bit.
pub fn project_constraints(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.constraint_capacity);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const row: u32 = handled.element;
    const integers: WorldIntegersLayout = params.layout.world_u;
    const row_count: u32 = integers.constraint_row_count.load(world, 0);
    // A slot past the world's rows this step: nothing to project.
    if (row >= row_count) {
        return;
    }
    const tables: ModelTablesLayout = params.layout.model_u;
    const constants: ModelConstantsLayout = params.layout.model_f;
    const state: WorldStateLayout = params.layout.world_f;
    const rows: ConstraintRowsLayout = params.layout.efc_f;
    const dof_count: u32 = params.counts.dof_count;
    const first_slot: u32 = row * params.counts.row_nonzero_capacity;
    const nonzero_count: u32 = integers.constraint_jacobian_nonzero_count.load(world, row);
    const uses_reference_inertia: bool = params.options.constraint_inertia == .reference_pose;
    var row_inertia: f32 = 0.0;
    var slot: u32 = 0;
    if (uses_reference_inertia) {
        // MuJoCo's default: the row's inertia from the reference pose, set by the rows kernel - nothing to solve.
        row_inertia = rows.constraint_inertia.load(world, row);
    } else {
        // M^-1 J^T: the row's Jacobian spread out over every dof - zeros, then its nonzeros - and solved in place.
        const solution_first: u32 = row * dof_count;
        var dof: u32 = 0;
        while (dof < dof_count) : (dof += 1) {
            rows.constraint_inverse_inertia_jacobian.store(world, solution_first + dof, 0.0);
        }
        slot = 0;
        while (slot < nonzero_count) : (slot += 1) {
            const nonzero_dof: u32 = integers.constraint_jacobian_dofs.load(world, first_slot + slot);
            const nonzero_value: f32 = rows.constraint_jacobian_values.load(world, first_slot + slot);
            rows.constraint_inverse_inertia_jacobian.store(world, solution_first + nonzero_dof, nonzero_value);
        }
        const solve_storage: ConstraintRowSolve = .{ .world = world, .solution_first = solution_first };
        robot.solveLdl(solve_storage, dof_count);
        // The row's inertia J M^-1 J^T, over the row's nonzeros in dof order.
        slot = 0;
        while (slot < nonzero_count) : (slot += 1) {
            const nonzero_dof: u32 = integers.constraint_jacobian_dofs.load(world, first_slot + slot);
            const nonzero_value: f32 = rows.constraint_jacobian_values.load(world, first_slot + slot);
            const solution_item: u32 = solution_first + nonzero_dof;
            const inverse_inertia_entry: f32 = rows.constraint_inverse_inertia_jacobian.load(world, solution_item);
            row_inertia += nonzero_value * inverse_inertia_entry;
        }
    }
    // The row's velocity J qdot, over its nonzeros in dof order.
    var row_velocity: f32 = 0.0;
    slot = 0;
    while (slot < nonzero_count) : (slot += 1) {
        const nonzero_dof: u32 = integers.constraint_jacobian_dofs.load(world, first_slot + slot);
        const nonzero_value: f32 = rows.constraint_jacobian_values.load(world, first_slot + slot);
        const joint_velocity: f32 = state.joint_velocities.load(world, nonzero_dof);
        row_velocity += nonzero_value * joint_velocity;
    }
    // The row's softness and impedance: a limit's, its joint's; a floor contact's, robot.zig's contact defaults (as
    // `pushFloorContacts` leaves them).
    const kind: robot.ConstraintKind = @fromBackingInt(@intCast(integers.constraint_row_kind.load(world, row)));
    var softness: robot.Softness = .{};
    var impedance_curve: robot.Impedance = .{};
    if (kind == .limit) {
        const candidate: u32 = integers.constraint_row_source.load(world, row);
        const joint: u32 = tables.limited_joints.load(candidate / 2);
        const softness_pair: [2]f32 = constants.joint_limit_softness.loadPair(joint);
        softness = .{ .time_const_s = softness_pair[0], .damp_ratio = softness_pair[1] };
        const impedance_first_number: u32 = constants.joint_limit_impedance.at(joint);
        impedance_curve = .{
            .min = loadNumber(.model_f, impedance_first_number),
            .max = loadNumber(.model_f, impedance_first_number + 1),
            .width = loadNumber(.model_f, impedance_first_number + 2),
            .midpoint = loadNumber(.model_f, impedance_first_number + 3),
            .power = loadNumber(.model_f, impedance_first_number + 4),
        };
    }
    const violation: f32 = rows.constraint_violation.load(world, row);
    // robot.zig's expressions, in its order.
    const impedance: f32 = clamp(impedance_curve.at(violation), robot.min_impedance, robot.max_impedance);
    const softness_ratio: f32 = (1.0 - impedance) / impedance;
    const regularizer: f32 = @max(robot.min_regularizer, softness_ratio * row_inertia);
    const largest_impedance: f32 = @max(impedance_curve.max, robot.min_impedance);
    const timestep: f32 = params.options.timestep;
    const time_constant: f32 = @max(softness.time_const_s, 2.0 * timestep);
    const stiffness_denominator: f32 = largest_impedance * largest_impedance * time_constant * time_constant *
        softness.damp_ratio * softness.damp_ratio;
    const stiffness: f32 = 1.0 / @max(robot.min_impedance, stiffness_denominator);
    const damping: f32 = 2.0 / @max(robot.min_impedance, largest_impedance * time_constant);
    const damping_term: f32 = -damping * row_velocity;
    // A floor contact's stiffness term held within the recovery cap, as robot.zig's `projectConstraints` holds it
    // (`StepOptions.contact_recovery_cap`); a joint limit's violation is an angle or a length, and is not held.
    const raw_stiffness_term: f32 = -stiffness * impedance * violation;
    const cap: f32 = params.options.contact_recovery_cap;
    const is_contact: bool = kind == .contact;
    const stiffness_term: f32 = if (is_contact) clamp(raw_stiffness_term, -cap, cap) else raw_stiffness_term;
    const target_acceleration: f32 = damping_term + stiffness_term;
    if (!uses_reference_inertia) {
        rows.constraint_inertia.store(world, row, row_inertia);
    }
    rows.constraint_velocity.store(world, row, row_velocity);
    rows.constraint_regularizer.store(world, row, regularizer);
    rows.constraint_target_acceleration.store(world, row, target_acceleration);
}

// -- CONSTRAINTS: THE FORCES THAT SATISFY THE ROWS --
//
// With each row projected, the solver finds the joint accelerations a: those that best satisfy every row as the row's
// softness allows, the mechanism's inertia set against the rows' pushes. robot.zig's Newton - MuJoCo's, as MuJoCo
// Warp runs it - minimises
//
//     L(a) = 1/2 (a - a_free)^T M (a - a_free)  +  sum over the active rows of  1/2 D_i r_i^2,    r = J a - aref
//
// a convex, piecewise quadratic cost (D = 1/R, each row's weight): the first term the price of moving away from the
// free acceleration, the second each row's price for missing what it asks for, a row that may only push counted only
// while it would push (r < 0). From the free acceleration, each round:
//
//     forces       each active row's f = -D r; J^T f, the joint forces the rows apply
//     gradient     g = M (a - a_free) - J^T f
//     Hessian      H = M + J^T D J over the active rows, factored; the step s = -H^-1 g
//     line         along a + alpha s the cost is quadratic piece by piece: its coefficients gathered once (M s, J s),
//                  the lowest point found by MuJoCo's exact line search (`robot.searchLineOver`)
//     advance      a += alpha s, and the two products kept between rounds with it - M (a - a_free) += alpha M s and
//                  r += alpha J s - neither multiplied out again (MuJoCo Warp's `Ma` and `Jaref`)
//
// and the rounds stop on MuJoCo's rules, each scaled by 1 / trace(M): no step, a small improvement, a short gradient,
// a small Newton decrement - or at `newton_max_iterations`, a start already converged taking none.
//
// A WORKGROUP SOLVES ONE WORLD, every round in one dispatch (`newton_solve`). Its invocations work in PHASES
// (`runPhase`), each split among the lanes and closed by a barrier: per row, per dof, per entry of the Hessian, per
// column of its factor - and by the first lane alone where robot.zig's arithmetic is a sum in a fixed order (the mass
// products, the substitutions, the line's coefficients, the measures) or a chain of scalar decisions (the line
// search: robot.zig's own `searchLineOver`, run over the workgroup's rows). Every value keeps robot.zig's operations
// in robot.zig's order, so the twin - which runs the same phases, lane after lane - equals robot.zig to the bit:
//
//     the factor          right-looking, column by column: each entry's subtractions in column order, the running
//                         subtraction of robot.zig's `choleskyFactor`
//     sparse rows         every sum over a row's nonzeros in dof order equals robot.zig's dense sum, which adds only
//                         products of zero besides
//
// Every decision the workgroup takes together - go on or stop - is made by the first lane and read by all through a
// UNIFORM workgroup value (`k.workgroupUniformLoad`), so every loop with barriers inside is in uniform control flow,
// for Vulkan and for WGSL's validators alike. The working set lives in workgroup memory, sized for the largest model it
// is meant for (`max_newton_dofs`, `max_newton_rows`): 31,420 bytes, within the 32 KB a WebGPU adapter commonly grants
// and the 48 KB of a desktop GPU - the Hessian 23 KB of it, the 256 rows 6 KB.
//
// Read: the world's smooth acceleration, mass matrix and rows (Jacobians, regularisers, target accelerations).
// Written: joint_accelerations, warmstart_accelerations, constraint_force, constraint_row_active,
// constraint_residual, constraint_weight, constraint_joint_forces, newton_iterations, newton_line_evaluations.

/// Newton's working set, in workgroup memory: the Hessian (factored in place, row-major at the model's own order); the
/// round's dof vectors - the accelerations a, the inertia's gradient M (a - a_free) kept between rounds, the gradient,
/// the step, the mass product M s, the joint forces J^T f, and the start's scratch a - a_free; and each row's residual
/// r = J a - aref (kept between rounds), weight D = 1/R, rate J s along the step, force, and whether it is active and
/// whether it may only push.
const newton_hessian = k.shared(f32, max_newton_dofs * max_newton_dofs, "robotgpu_newton_hessian");
const newton_acceleration = k.shared(f32, max_newton_dofs, "robotgpu_newton_acceleration");
const newton_inertia_gradient = k.shared(f32, max_newton_dofs, "robotgpu_newton_inertia_gradient");
const newton_gradient = k.shared(f32, max_newton_dofs, "robotgpu_newton_gradient");
const newton_step = k.shared(f32, max_newton_dofs, "robotgpu_newton_step");
const newton_mass_product = k.shared(f32, max_newton_dofs, "robotgpu_newton_mass_product");
const newton_joint_forces = k.shared(f32, max_newton_dofs, "robotgpu_newton_joint_forces");
const newton_scratch = k.shared(f32, max_newton_dofs, "robotgpu_newton_scratch");
const newton_residual = k.shared(f32, max_newton_rows, "robotgpu_newton_residual");
const newton_row_weight = k.shared(f32, max_newton_rows, "robotgpu_newton_row_weight");
const newton_row_rate = k.shared(f32, max_newton_rows, "robotgpu_newton_row_rate");
const newton_row_force = k.shared(f32, max_newton_rows, "robotgpu_newton_row_force");
const newton_row_active = k.shared(u32, max_newton_rows, "robotgpu_newton_row_active");
/// WHAT EACH ROW STANDS ON, a word a row: its kind (`robot.ConstraintKind`) in the top three bits, and below them a
/// limit row's one dof or a contact row's body - so the row's entry for any dof is read at once (`newtonRowEntry`), and
/// whether it may only push follows from its kind, as in robot.zig.
const newton_row_subject = k.shared(u32, max_newton_rows, "robotgpu_newton_row_subject");
/// The first lane's scalars, read by the lanes after the phase that wrote them: whether this round's Hessian
/// factored; the stopping rules' scale 1 / trace(M); the derivatives' measures (the gradient's length, the Newton
/// decrement g^T H^-1 g); the line's coefficients (s^T M (a - a_free), 1/2 s^T M s, |s|^2); the line search's step
/// length and improvement; and the points the line searches have evaluated so far.
const newton_factored = k.shared(u32, 1, "robotgpu_newton_factored");
const newton_scale = k.shared(f32, 1, "robotgpu_newton_scale");
const newton_gradient_length = k.shared(f32, 1, "robotgpu_newton_gradient_length");
const newton_decrement = k.shared(f32, 1, "robotgpu_newton_decrement");
const newton_inertia_slope = k.shared(f32, 1, "robotgpu_newton_inertia_slope");
const newton_inertia_half_curvature = k.shared(f32, 1, "robotgpu_newton_inertia_half_curvature");
const newton_step_squared = k.shared(f32, 1, "robotgpu_newton_step_squared");
const newton_alpha = k.shared(f32, 1, "robotgpu_newton_alpha");
const newton_improvement = k.shared(f32, 1, "robotgpu_newton_improvement");
const newton_line_evaluations = k.shared(u32, 1, "robotgpu_newton_line_evaluations");
/// Every decision the workgroup takes together, made by the first lane and read by all (`k.workgroupUniformLoad`).
const newton_decision = k.sharedUniform(u32, 1, "robotgpu_newton_decision");

/// The workgroup memory `newton_solve` declares, in bytes - every array of its working set, summed from the arrays'
/// own types so it cannot fall behind them - which a device must grant before the kernel's pipeline is made
/// (`robotgpu_host.Sim.initGpu`): about 28 KB, within WebGPU's common 32 KB and above its guaranteed 16 KB.
pub const newton_workgroup_bytes: u32 = blk: {
    var total: u32 = 0;
    total += @sizeOf(@TypeOf(newton_hessian.*));
    total += @sizeOf(@TypeOf(newton_acceleration.*));
    total += @sizeOf(@TypeOf(newton_inertia_gradient.*));
    total += @sizeOf(@TypeOf(newton_gradient.*));
    total += @sizeOf(@TypeOf(newton_step.*));
    total += @sizeOf(@TypeOf(newton_mass_product.*));
    total += @sizeOf(@TypeOf(newton_joint_forces.*));
    total += @sizeOf(@TypeOf(newton_scratch.*));
    total += @sizeOf(@TypeOf(newton_residual.*));
    total += @sizeOf(@TypeOf(newton_row_weight.*));
    total += @sizeOf(@TypeOf(newton_row_rate.*));
    total += @sizeOf(@TypeOf(newton_row_force.*));
    total += @sizeOf(@TypeOf(newton_row_active.*));
    total += @sizeOf(@TypeOf(newton_row_subject.*));
    total += @sizeOf(@TypeOf(newton_factored.*));
    total += @sizeOf(@TypeOf(newton_scale.*));
    total += @sizeOf(@TypeOf(newton_gradient_length.*));
    total += @sizeOf(@TypeOf(newton_decrement.*));
    total += @sizeOf(@TypeOf(newton_inertia_slope.*));
    total += @sizeOf(@TypeOf(newton_inertia_half_curvature.*));
    total += @sizeOf(@TypeOf(newton_step_squared.*));
    total += @sizeOf(@TypeOf(newton_alpha.*));
    total += @sizeOf(@TypeOf(newton_improvement.*));
    total += @sizeOf(@TypeOf(newton_line_evaluations.*));
    total += @sizeOf(@TypeOf(newton_decision.*));
    break :blk total;
};

/// The dof vectors of a Newton round, each a workgroup array of `max_newton_dofs`.
const NewtonVector = enum { acceleration, inertia_gradient, gradient, step, mass_product, joint_forces, scratch };

/// Dof `dof` of the Newton vector `vector`.
inline fn loadNewtonVector(comptime vector: NewtonVector, dof: u32) f32 {
    return switch (vector) {
        .acceleration => newton_acceleration[dof],
        .inertia_gradient => newton_inertia_gradient[dof],
        .gradient => newton_gradient[dof],
        .step => newton_step[dof],
        .mass_product => newton_mass_product[dof],
        .joint_forces => newton_joint_forces[dof],
        .scratch => newton_scratch[dof],
    };
}

/// Write dof `dof` of the Newton vector `vector`.
inline fn storeNewtonVector(comptime vector: NewtonVector, dof: u32, value: f32) void {
    switch (vector) {
        .acceleration => newton_acceleration[dof] = value,
        .inertia_gradient => newton_inertia_gradient[dof] = value,
        .gradient => newton_gradient[dof] = value,
        .step => newton_step[dof] = value,
        .mass_product => newton_mass_product[dof] = value,
        .joint_forces => newton_joint_forces[dof] = value,
        .scratch => newton_scratch[dof] = value,
    }
}

/// ONE WORLD'S MASS-MATRIX PRODUCT over Newton's vectors (`robot.multiplyByMassMatrix`): the sparsity from `model_u`,
/// the world's `mass_matrix`, the vector `input_vector` multiplied, the product built in `output_vector` - robot.zig's
/// `mulM` in its order.
fn NewtonMassProduct(comptime input_vector: NewtonVector, comptime output_vector: NewtonVector) type {
    return struct {
        const Storage = @This();

        world: u32,

        pub fn rowStart(storage: Storage, dof: u32) u32 {
            _ = storage;
            return params.layout.model_u.mass_row_start.load(dof);
        }
        pub fn rowEntries(storage: Storage, dof: u32) u32 {
            _ = storage;
            return params.layout.model_u.mass_row_entry_count.load(dof);
        }
        pub fn column(storage: Storage, entry: u32) u32 {
            _ = storage;
            return params.layout.model_u.mass_entry_column.load(entry);
        }
        pub fn massEntry(storage: Storage, entry: u32) f32 {
            return params.layout.world_f.mass_matrix.load(storage.world, entry);
        }
        pub fn input(storage: Storage, dof: u32) f32 {
            _ = storage;
            return loadNewtonVector(input_vector, dof);
        }
        pub fn output(storage: Storage, dof: u32) f32 {
            _ = storage;
            return loadNewtonVector(output_vector, dof);
        }
        pub fn setOutput(storage: Storage, dof: u32, value: f32) void {
            _ = storage;
            storeNewtonVector(output_vector, dof, value);
        }
    };
}

/// Row `row`'s Jacobian entry at dof `dof` in world `world`: the value in the row's slot for that dof, or zero.
inline fn rowJacobianEntry(world: u32, row: u32, dof: u32) f32 {
    const integers: WorldIntegersLayout = params.layout.world_u;
    const first_slot: u32 = row * params.counts.row_nonzero_capacity;
    const nonzero_count: u32 = integers.constraint_jacobian_nonzero_count.load(world, row);
    var slot: u32 = 0;
    while (slot < nonzero_count) : (slot += 1) {
        const slot_dof: u32 = integers.constraint_jacobian_dofs.load(world, first_slot + slot);
        if (slot_dof == dof) {
            return params.layout.efc_f.constraint_jacobian_values.load(world, first_slot + slot);
        }
    }
    return 0.0;
}
/// WHAT A ROW STANDS ON, in one word of workgroup memory (`newton_row_subject`) - so knowing it costs Newton no more
/// memory than the push-only flag it replaced: the row's kind (`robot.ConstraintKind`) in the top bits, and below
/// them a limit row's one dof or a contact row's body.
const RowSubject = struct {
    /// Where the kind begins; the bits below it hold the dof or the body.
    const kind_shift: u32 = 29;

    inline fn pack(kind: robot.ConstraintKind, dof_or_body: u32) u32 {
        const kind_bits: u32 = @as(u32, @backingInt(kind)) << kind_shift;
        return kind_bits | dof_or_body;
    }

    inline fn kindOf(word: u32) robot.ConstraintKind {
        return @fromBackingInt(@intCast(word >> kind_shift));
    }

    /// A limit row's dof, or a contact row's body.
    inline fn dofOrBodyOf(word: u32) u32 {
        const below_kind: u32 = (@as(u32, 1) << kind_shift) - 1;
        return word & below_kind;
    }
};
/// Whether a row may only push - from its kind, as robot.zig decides it (`ConstraintKind.isUnilateral`).
inline fn newtonRowMayOnlyPush(row: u32) bool {
    return RowSubject.kindOf(newton_row_subject[row]).isUnilateral();
}
/// A ROW'S ENTRY FOR A DOF, read at once from what the row stands on (`newton_row_subject`): a limit row's one nonzero
/// at its joint's dof; a contact row's at the dof's place in its body's chain (`body_chain_place`), where its nonzeros
/// lie in that order - zero for a dof the row does not touch. Any other kind, which the device does not make, by the
/// search over its nonzeros (`rowJacobianEntry`).
inline fn newtonRowEntry(world: u32, row: u32, dof: u32) f32 {
    const subject: u32 = newton_row_subject[row];
    const first_slot: u32 = row * params.counts.row_nonzero_capacity;
    const values: WorldArray(.efc_f, .constraint_row_nonzeros) = params.layout.efc_f.constraint_jacobian_values;
    switch (RowSubject.kindOf(subject)) {
        .limit => {
            const limit_dof: u32 = RowSubject.dofOrBodyOf(subject);
            if (dof != limit_dof) {
                return 0.0;
            }
            return values.load(world, first_slot);
        },
        .contact => {
            const body: u32 = RowSubject.dofOrBodyOf(subject);
            const place: u32 = params.layout.model_u.body_chain_place.load(body * params.counts.dof_count + dof);
            if (place == no_chain_place) {
                return 0.0;
            }
            return values.load(world, first_slot + place);
        },
        else => return rowJacobianEntry(world, row, dof),
    }
}

/// THE WORKGROUP'S ROWS as Newton's line search reads them (`robot.requireLineRows`): each row's residual at the step's
/// start, its rate along the step, its weight and whether it may only push - so the first lane runs robot.zig's own
/// `searchLineOver` over them.
const NewtonLineRows = struct {
    pub fn residual(rows: NewtonLineRows, row: u32) f32 {
        _ = rows;
        return newton_residual[row];
    }
    pub fn rate(rows: NewtonLineRows, row: u32) f32 {
        _ = rows;
        return newton_row_rate[row];
    }
    pub fn weight(rows: NewtonLineRows, row: u32) f32 {
        _ = rows;
        return newton_row_weight[row];
    }
    pub fn isUnilateral(rows: NewtonLineRows, row: u32) bool {
        _ = rows;
        return newtonRowMayOnlyPush(row);
    }
};

/// What every phase of `newton_solve` is given: the world, and the round's uniform values - the factor's column, the
/// rounds run.
const NewtonContext = struct {
    world: u32,
    column: u32 = 0,
    iterations: u32 = 0,
};

/// ONE PHASE of a kernel whose workgroup's invocations work together, run for every lane. On the GPU each invocation
/// runs it for its own lane and waits at a barrier for the rest; on the CPU twin the workgroup's first invocation runs
/// it for every lane in turn (the kernel sends its other invocations away) - a barrier's meaning exactly, every lane
/// done before any starts the next phase. So a phase keeps nothing of a lane's from one phase to the next outside
/// workgroup arrays: on the twin, one invocation is every lane.
inline fn runPhase(
    lane: u32,
    comptime phase: fn (NewtonContext, u32) void,
    context: NewtonContext,
) void {
    if (k.is_gpu) {
        phase(context, lane);
        k.workgroupBarrier();
    } else {
        var each_lane: u32 = 0;
        while (each_lane < config.workgroup) : (each_lane += 1) {
            phase(context, each_lane);
        }
    }
}
/// J_row . `vector` in world `world`, over the row's nonzeros in dof order - robot.zig's dense sum, whose other terms
/// are products of zero.
inline fn rowTimesNewtonVector(comptime vector: NewtonVector, world: u32, row: u32) f32 {
    const integers: WorldIntegersLayout = params.layout.world_u;
    const first_slot: u32 = row * params.counts.row_nonzero_capacity;
    const nonzero_count: u32 = integers.constraint_jacobian_nonzero_count.load(world, row);
    var sum: f32 = 0.0;
    var slot: u32 = 0;
    while (slot < nonzero_count) : (slot += 1) {
        const slot_dof: u32 = integers.constraint_jacobian_dofs.load(world, first_slot + slot);
        const slot_value: f32 = params.layout.efc_f.constraint_jacobian_values.load(world, first_slot + slot);
        sum += slot_value * loadNewtonVector(vector, slot_dof);
    }
    return sum;
}
/// The world's rows this step, as Newton holds them. A model whose worlds could hold more rows than Newton's working
/// set is refused (`ModelError.TooManyRows`), so the bound only keeps a wrong count inside the arrays.
inline fn newtonRowCount(world: u32) u32 {
    const row_count: u32 = params.layout.world_u.constraint_row_count.load(world, 0);
    return @min(row_count, max_newton_rows);
}

/// THE START, per row: its weight D = 1/R and what it stands on (`RowSubject`) - from which Newton reads its entries
/// and whether it may only push. Per dof: the accelerations from the free one, which the start's choice keeps or
/// replaces (`newtonChooseStart`).
fn newtonStartRows(context: NewtonContext, lane: u32) void {
    const integers: WorldIntegersLayout = params.layout.world_u;
    const tables: ModelTablesLayout = params.layout.model_u;
    const row_count: u32 = newtonRowCount(context.world);
    var row: u32 = lane;
    while (row < row_count) : (row += config.workgroup) {
        const regularizer: f32 = params.layout.efc_f.constraint_regularizer.load(context.world, row);
        newton_row_weight[row] = 1.0 / regularizer;
        const kind_number: u32 = integers.constraint_row_kind.load(context.world, row);
        const kind: robot.ConstraintKind = @fromBackingInt(@intCast(kind_number));
        const source: u32 = integers.constraint_row_source.load(context.world, row);
        // A limit's row stands on its joint's dof; a contact's on its geom's body.
        const dof_or_body: u32 = switch (kind) {
            .limit => tables.joint_first_dof.load(tables.limited_joints.load(source / 2)),
            .contact => tables.geom_body.load(tables.floor_slot_geom.load(source)),
            else => 0,
        };
        newton_row_subject[row] = RowSubject.pack(kind, dof_or_body);
    }
    var dof: u32 = lane;
    while (dof < params.counts.dof_count) : (dof += config.workgroup) {
        newton_acceleration[dof] = params.layout.world_f.smooth_joint_accelerations.load(context.world, dof);
    }
}
/// The objective at the accelerations in `candidate` - robot.zig's `newtonCostAt`, its arithmetic in its order: the
/// inertia's term, 1/2 (a - a_free)^T M (a - a_free), then 1/2 r^2 / R for each row active at those accelerations, the
/// active set decided there. The first lane's, for choosing Newton's start; it works in the scratch and the mass
/// product, which the start forms again after.
inline fn newtonCostAt(world: u32, comptime candidate: NewtonVector) f32 {
    const dof_count: u32 = params.counts.dof_count;
    var dof: u32 = 0;
    while (dof < dof_count) : (dof += 1) {
        const free_acceleration: f32 = params.layout.world_f.smooth_joint_accelerations.load(world, dof);
        newton_scratch[dof] = loadNewtonVector(candidate, dof) - free_acceleration;
    }
    const product: NewtonMassProduct(.scratch, .mass_product) = .{ .world = world };
    robot.multiplyByMassMatrix(product, dof_count);
    var cost: f32 = 0;
    dof = 0;
    while (dof < dof_count) : (dof += 1) {
        cost += 0.5 * newton_scratch[dof] * newton_mass_product[dof];
    }
    const row_count: u32 = newtonRowCount(world);
    var row: u32 = 0;
    while (row < row_count) : (row += 1) {
        const row_acceleration: f32 = rowTimesNewtonVector(candidate, world, row);
        const target: f32 = params.layout.efc_f.constraint_target_acceleration.load(world, row);
        const residual: f32 = row_acceleration - target;
        const may_only_push: bool = newtonRowMayOnlyPush(row);
        if (may_only_push and residual >= 0) {
            continue;
        }
        const regularizer: f32 = params.layout.efc_f.constraint_regularizer.load(world, row);
        cost += 0.5 * residual * residual / regularizer;
    }
    return cost;
}
/// The first lane: NEWTON's START - the free acceleration, or the last step's answer when the warm start is on and it
/// costs no more (robot.zig's `solveNewton`: the free acceleration's cost first, then the warm start's; MuJoCo's
/// tie-break, the warm start kept unless it costs MORE) - then the start's a - a_free, which the inertia's gradient
/// multiplies. The warm start is held in the step's vector until the derivatives make the step.
fn newtonChooseStart(context: NewtonContext, lane: u32) void {
    if (lane != 0) {
        return;
    }
    const dof_count: u32 = params.counts.dof_count;
    var dof: u32 = 0;
    if (params.options.warm_start == .enabled) {
        while (dof < dof_count) : (dof += 1) {
            newton_step[dof] = params.layout.world_f.warmstart_accelerations.load(context.world, dof);
        }
        const free_cost: f32 = newtonCostAt(context.world, .acceleration);
        const warm_cost: f32 = newtonCostAt(context.world, .step);
        if (warm_cost <= free_cost) {
            dof = 0;
            while (dof < dof_count) : (dof += 1) {
                newton_acceleration[dof] = newton_step[dof];
            }
        }
    }
    dof = 0;
    while (dof < dof_count) : (dof += 1) {
        const free_acceleration: f32 = params.layout.world_f.smooth_joint_accelerations.load(context.world, dof);
        newton_scratch[dof] = newton_acceleration[dof] - free_acceleration;
    }
}
/// The start's kept residuals, r = J a - aref per row.
fn newtonStartResiduals(context: NewtonContext, lane: u32) void {
    const row_count: u32 = newtonRowCount(context.world);
    var row: u32 = lane;
    while (row < row_count) : (row += config.workgroup) {
        const row_acceleration: f32 = rowTimesNewtonVector(.acceleration, context.world, row);
        const target: f32 = params.layout.efc_f.constraint_target_acceleration.load(context.world, row);
        newton_residual[row] = row_acceleration - target;
    }
}
/// The first lane: the start's kept inertia gradient M (a - a_free), by robot.zig's own product; the stopping rules'
/// scale 1 / trace(M), M's diagonal the last stored entry of each row, its armature included; nothing evaluated yet.
fn newtonStartInertia(context: NewtonContext, lane: u32) void {
    if (lane != 0) {
        return;
    }
    const product: NewtonMassProduct(.scratch, .inertia_gradient) = .{ .world = context.world };
    robot.multiplyByMassMatrix(product, params.counts.dof_count);
    const tables: ModelTablesLayout = params.layout.model_u;
    var trace: f32 = 0;
    var dof: u32 = 0;
    while (dof < params.counts.dof_count) : (dof += 1) {
        const diagonal_slot: u32 = tables.mass_row_start.load(dof) + tables.mass_row_entry_count.load(dof) - 1;
        trace += params.layout.world_f.mass_matrix.load(context.world, diagonal_slot);
    }
    newton_scale[0] = 1.0 / @max(1.0e-15, trace);
    newton_line_evaluations[0] = 0;
}
/// Each row active or not - one that may pull always, one that may only push while it would (r < 0) - and its force,
/// -D r when active.
fn newtonRowForces(context: NewtonContext, lane: u32) void {
    const row_count: u32 = newtonRowCount(context.world);
    var row: u32 = lane;
    while (row < row_count) : (row += config.workgroup) {
        const residual: f32 = newton_residual[row];
        const is_active: bool = !newtonRowMayOnlyPush(row) or residual < 0;
        newton_row_active[row] = @intFromBool(is_active);
        const force: f32 = if (is_active) -newton_row_weight[row] * residual else 0;
        newton_row_force[row] = force;
    }
}
/// Per dof: the joint forces J^T f, the rows in row order, and the gradient g = M (a - a_free) - J^T f.
fn newtonGradient(context: NewtonContext, lane: u32) void {
    const row_count: u32 = newtonRowCount(context.world);
    var dof: u32 = lane;
    while (dof < params.counts.dof_count) : (dof += config.workgroup) {
        var joint_force: f32 = 0;
        var row: u32 = 0;
        while (row < row_count) : (row += 1) {
            const force: f32 = newton_row_force[row];
            if (force == 0) {
                continue;
            }
            const jacobian_entry: f32 = newtonRowEntry(context.world, row, dof);
            if (jacobian_entry != 0.0) {
                joint_force += jacobian_entry * force;
            }
        }
        newton_joint_forces[dof] = joint_force;
        newton_gradient[dof] = newton_inertia_gradient[dof] - joint_force;
    }
}
/// The Hessian H = M + J^T D J, dense, every entry its own: M's entry, then each active row's term in row order -
/// robot.zig's `(J_ri D_r) J_rj`, its products of zero left out.
fn newtonHessian(context: NewtonContext, lane: u32) void {
    const dof_count: u32 = params.counts.dof_count;
    const row_count: u32 = newtonRowCount(context.world);
    const entry_count: u32 = dof_count * dof_count;
    var entry: u32 = lane;
    while (entry < entry_count) : (entry += config.workgroup) {
        const row_dof: u32 = entry / dof_count;
        const column_dof: u32 = entry % dof_count;
        // The lower triangle only: the factorisation and the solves read no other.
        if (column_dof > row_dof) {
            continue;
        }
        const higher: u32 = @max(row_dof, column_dof);
        const lower: u32 = @min(row_dof, column_dof);
        var value: f32 = 0.0 + massMatrixEntry(context.world, higher, lower);
        var row: u32 = 0;
        while (row < row_count) : (row += 1) {
            if (newton_row_active[row] == 0) {
                continue;
            }
            const row_entry: f32 = newtonRowEntry(context.world, row, row_dof);
            if (row_entry == 0.0) {
                continue;
            }
            const column_entry: f32 = newtonRowEntry(context.world, row, column_dof);
            if (column_entry == 0.0) {
                continue;
            }
            const weighted: f32 = row_entry * newton_row_weight[row];
            value += weighted * column_entry;
        }
        newton_hessian[entry] = value;
    }
}
/// The first lane: the factorisation has not failed yet.
fn newtonFactorStart(context: NewtonContext, lane: u32) void {
    _ = context;
    if (lane != 0) {
        return;
    }
    newton_factored[0] = 1;
}
/// The first lane: the factor's pivot at `context.column`, its entry's subtractions all made by the columns before -
/// its square root, or the factorisation's failure where it is not positive (robot.zig gives up there, keeping
/// nothing of the factor; going on changes nothing that is read).
fn newtonPivot(context: NewtonContext, lane: u32) void {
    if (lane != 0) {
        return;
    }
    const dof_count: u32 = params.counts.dof_count;
    const pivot_at: u32 = context.column * dof_count + context.column;
    const pivot_sum: f32 = newton_hessian[pivot_at];
    if (pivot_sum <= 0) {
        newton_factored[0] = 0;
    }
    newton_hessian[pivot_at] = @sqrt(pivot_sum);
}
/// The factor's column below the pivot, divided by it.
fn newtonScaleColumn(context: NewtonContext, lane: u32) void {
    const dof_count: u32 = params.counts.dof_count;
    const column: u32 = context.column;
    const pivot: f32 = newton_hessian[column * dof_count + column];
    var row_dof: u32 = column + 1 + lane;
    while (row_dof < dof_count) : (row_dof += config.workgroup) {
        const below_pivot_at: u32 = row_dof * dof_count + column;
        newton_hessian[below_pivot_at] = newton_hessian[below_pivot_at] / pivot;
    }
}
/// The trailing update: every entry (i, j), column < j <= i, less L_i,column x L_j,column - the column's subtraction
/// from each entry still to be finished, in column order.
fn newtonUpdateTrailing(context: NewtonContext, lane: u32) void {
    const dof_count: u32 = params.counts.dof_count;
    const column: u32 = context.column;
    const remaining: u32 = dof_count - column - 1;
    const pair_count: u32 = remaining * remaining;
    var pair: u32 = lane;
    while (pair < pair_count) : (pair += config.workgroup) {
        const row_dof: u32 = column + 1 + pair / remaining;
        const column_dof: u32 = column + 1 + pair % remaining;
        if (column_dof > row_dof) {
            continue;
        }
        const row_factor: f32 = newton_hessian[row_dof * dof_count + column];
        const column_factor: f32 = newton_hessian[column_dof * dof_count + column];
        const update_at: u32 = row_dof * dof_count + column_dof;
        newton_hessian[update_at] -= row_factor * column_factor;
    }
}

/// The first lane: the step, s = -g, solved through the factor - robot.zig's `choleskySolve`, forward then backward,
/// in its order - or left as the gradient's descent direction where the factorisation failed; then the measures the
/// stopping rules read, in dof order: the gradient's length, and the Newton decrement -g^T s = g^T H^-1 g.
fn newtonSolve(context: NewtonContext, lane: u32) void {
    _ = context;
    if (lane != 0) {
        return;
    }
    const dof_count: u32 = params.counts.dof_count;
    var dof: u32 = 0;
    while (dof < dof_count) : (dof += 1) {
        newton_step[dof] = -newton_gradient[dof];
    }
    if (newton_factored[0] != 0) {
        var forward: u32 = 0;
        while (forward < dof_count) : (forward += 1) {
            var sum: f32 = newton_step[forward];
            var earlier: u32 = 0;
            while (earlier < forward) : (earlier += 1) {
                sum -= newton_hessian[forward * dof_count + earlier] * newton_step[earlier];
            }
            newton_step[forward] = sum / newton_hessian[forward * dof_count + forward];
        }
        var backward: u32 = dof_count;
        while (backward > 0) {
            backward -= 1;
            var sum: f32 = newton_step[backward];
            var later: u32 = backward + 1;
            while (later < dof_count) : (later += 1) {
                sum -= newton_hessian[later * dof_count + backward] * newton_step[later];
            }
            newton_step[backward] = sum / newton_hessian[backward * dof_count + backward];
        }
    }
    var gradient_squared: f32 = 0;
    var decrement: f32 = 0;
    dof = 0;
    while (dof < dof_count) : (dof += 1) {
        gradient_squared += newton_gradient[dof] * newton_gradient[dof];
        decrement -= newton_gradient[dof] * newton_step[dof];
    }
    newton_gradient_length[0] = @sqrt(gradient_squared);
    newton_decrement[0] = decrement;
}
/// The first lane, at the start: go on unless the start already meets the gradient's rule.
fn newtonDecideStart(context: NewtonContext, lane: u32) void {
    _ = context;
    if (lane != 0) {
        return;
    }
    const tolerance: f32 = params.options.newton_tolerance;
    const is_done: bool = newton_gradient_length[0] * newton_scale[0] < tolerance;
    newton_decision[0] = @intFromBool(!is_done);
}
/// The first lane: the line along the step - M s by robot.zig's product, then in dof order the inertia's slope
/// s^T M (a - a_free) from the kept product, its half curvature 1/2 s^T M s, and |s|^2.
fn newtonLineInertia(context: NewtonContext, lane: u32) void {
    if (lane != 0) {
        return;
    }
    const product: NewtonMassProduct(.step, .mass_product) = .{ .world = context.world };
    robot.multiplyByMassMatrix(product, params.counts.dof_count);
    var inertia_slope: f32 = 0;
    var inertia_half_curvature: f32 = 0;
    var step_squared: f32 = 0;
    var dof: u32 = 0;
    while (dof < params.counts.dof_count) : (dof += 1) {
        inertia_slope += newton_step[dof] * newton_inertia_gradient[dof];
        inertia_half_curvature += 0.5 * newton_step[dof] * newton_mass_product[dof];
        step_squared += newton_step[dof] * newton_step[dof];
    }
    newton_inertia_slope[0] = inertia_slope;
    newton_inertia_half_curvature[0] = inertia_half_curvature;
    newton_step_squared[0] = step_squared;
}
/// Each row's rate along the step, J s.
fn newtonLineRates(context: NewtonContext, lane: u32) void {
    const row_count: u32 = newtonRowCount(context.world);
    var row: u32 = lane;
    while (row < row_count) : (row += config.workgroup) {
        newton_row_rate[row] = rowTimesNewtonVector(.step, context.world, row);
    }
}
/// The first lane: MuJoCo's exact line search, robot.zig's own (`robot.searchLineOver`) over the workgroup's rows - its
/// slope tolerance a fraction of the solve's, scaled by the step's length and by the inertia, never below 1e-6.
fn newtonLineSearch(context: NewtonContext, lane: u32) void {
    if (lane != 0) {
        return;
    }
    const tolerance: f32 = params.options.newton_tolerance;
    const line_tolerance: f32 = tolerance * params.options.newton_line_search_tolerance;
    const slope_tolerance_scaled: f32 = line_tolerance * @sqrt(newton_step_squared[0]) / newton_scale[0];
    const slope_tolerance: f32 = @max(slope_tolerance_scaled, 1.0e-6);
    const rows: NewtonLineRows = .{};
    const found: robot.LineSearchResult = robot.searchLineOver(
        rows,
        newtonRowCount(context.world),
        newton_inertia_slope[0],
        newton_inertia_half_curvature[0],
        slope_tolerance,
        params.options.newton_line_search_iterations,
    );
    newton_alpha[0] = found.alpha;
    newton_improvement[0] = found.improvement;
    newton_line_evaluations[0] += found.points_evaluated;
}
/// The step taken, and the kept products with it: a += alpha s, M (a - a_free) += alpha M s per dof, r += alpha J s per
/// row.
fn newtonAdvance(context: NewtonContext, lane: u32) void {
    const alpha: f32 = newton_alpha[0];
    var dof: u32 = lane;
    while (dof < params.counts.dof_count) : (dof += config.workgroup) {
        newton_acceleration[dof] += alpha * newton_step[dof];
        newton_inertia_gradient[dof] += alpha * newton_mass_product[dof];
    }
    const row_count: u32 = newtonRowCount(context.world);
    var row: u32 = lane;
    while (row < row_count) : (row += config.workgroup) {
        newton_residual[row] += alpha * newton_row_rate[row];
    }
}
/// The first lane, after a round: MuJoCo's stops, each scaled - no step; a small improvement; a short gradient; a
/// small Newton decrement.
fn newtonDecideRound(context: NewtonContext, lane: u32) void {
    _ = context;
    if (lane != 0) {
        return;
    }
    const tolerance: f32 = params.options.newton_tolerance;
    const scale: f32 = newton_scale[0];
    const improvement: f32 = newton_improvement[0];
    const has_no_step: bool = newton_alpha[0] == 0;
    const improved_little: bool = improvement > 0 and improvement * scale < tolerance;
    const gradient_is_small: bool = newton_gradient_length[0] * scale < tolerance;
    const decrement_is_small: bool = 0.5 * newton_decrement[0] * scale < tolerance;
    const is_done: bool = has_no_step or improved_little or gradient_is_small or decrement_is_small;
    newton_decision[0] = @intFromBool(!is_done);
}
/// The answer stored for the world: the accelerations - also the next step's warm start, as robot.zig's `step` saves
/// them - and the joint forces per dof, each row's force, whether it is active, its residual and its weight, all the
/// last round's; the rounds and line evaluations.
fn newtonStore(context: NewtonContext, lane: u32) void {
    var dof: u32 = lane;
    while (dof < params.counts.dof_count) : (dof += config.workgroup) {
        params.layout.world_f.joint_accelerations.store(context.world, dof, newton_acceleration[dof]);
        params.layout.world_f.warmstart_accelerations.store(context.world, dof, newton_acceleration[dof]);
        params.layout.world_f.constraint_joint_forces.store(context.world, dof, newton_joint_forces[dof]);
    }
    const row_count: u32 = newtonRowCount(context.world);
    var row: u32 = lane;
    while (row < row_count) : (row += config.workgroup) {
        params.layout.efc_f.constraint_force.store(context.world, row, newton_row_force[row]);
        params.layout.world_u.constraint_row_active.store(context.world, row, newton_row_active[row]);
        params.layout.efc_f.constraint_residual.store(context.world, row, newton_residual[row]);
        params.layout.efc_f.constraint_weight.store(context.world, row, newton_row_weight[row]);
    }
    if (lane == 0) {
        params.layout.world_u.newton_iterations.store(context.world, 0, context.iterations);
        params.layout.world_u.newton_line_evaluations.store(context.world, 0, newton_line_evaluations[0]);
    }
}

/// WHAT A WORKGROUP's WORLD NEEDS - its first decision, made by the first lane and read by all (`newton_decision`).
const NewtonStart = enum(u32) {
    /// The workgroup's world is past the batch's world count: nothing to solve, and nothing written. A lookahead lowers
    /// the count to step its candidates alone (`Sim.stepCandidatesAhead`) while the dispatch stays sized for every
    /// world, so the workgroups of the worlds after the candidates must leave them exactly as they are - a solve
    /// would rewrite their accelerations and their warm start, and their next step would begin elsewhere.
    no_world = 0,
    /// A world with no constraint row: the free acceleration at once (`newtonStoreFree`).
    no_rows = 1,
    /// A world with rows: Newton's rounds.
    rows = 2,
};

/// The first lane: what the workgroup's world needs (`NewtonStart`) - its first decision, read by all. The world's
/// rows are counted only for a world in the batch.
fn newtonDecideRows(context: NewtonContext, lane: u32) void {
    if (lane != 0) {
        return;
    }
    const in_batch: bool = context.world < params.counts.world_count;
    const start: NewtonStart = if (!in_batch)
        .no_world
    else if (newtonRowCount(context.world) > 0)
        .rows
    else
        .no_rows;
    newton_decision[0] = @backingInt(start);
}
/// A WORLD WITH NO ROWS: robot.zig's answer at once (`solveConstraints` with no rows) - the free acceleration, saved as
/// the next step's warm start too, no joint force, no round, no line evaluated - without the Hessian of a problem that
/// has no constraint in it.
fn newtonStoreFree(context: NewtonContext, lane: u32) void {
    var dof: u32 = lane;
    while (dof < params.counts.dof_count) : (dof += config.workgroup) {
        const free_acceleration: f32 = params.layout.world_f.smooth_joint_accelerations.load(context.world, dof);
        params.layout.world_f.joint_accelerations.store(context.world, dof, free_acceleration);
        params.layout.world_f.warmstart_accelerations.store(context.world, dof, free_acceleration);
        params.layout.world_f.constraint_joint_forces.store(context.world, dof, 0);
    }
    if (lane == 0) {
        params.layout.world_u.newton_iterations.store(context.world, 0, 0);
        params.layout.world_u.newton_line_evaluations.store(context.world, 0, 0);
    }
}

/// One round's derivatives at the current accelerations (robot.zig's `newtonDerivatives`): the rows' forces, the
/// gradient, the Hessian and its factor, the step and its measures.
inline fn newtonDerivatives(lane: u32, context: NewtonContext) void {
    runPhase(lane, newtonRowForces, context);
    runPhase(lane, newtonGradient, context);
    runPhase(lane, newtonHessian, context);
    runPhase(lane, newtonFactorStart, context);
    var column_context: NewtonContext = context;
    var column: u32 = 0;
    while (column < params.counts.dof_count) : (column += 1) {
        column_context.column = column;
        runPhase(lane, newtonPivot, column_context);
        runPhase(lane, newtonScaleColumn, column_context);
        runPhase(lane, newtonUpdateTrailing, column_context);
    }
    runPhase(lane, newtonSolve, context);
}

// ------------------------------------------------------------------------------------------------------------------
// NEWTON: each world's constrained acceleration, MuJoCo's Newton solver with its line search
// ------------------------------------------------------------------------------------------------------------------

/// NEWTON, ONE WORKGROUP PER WORLD, every round in this one dispatch - robot.zig's `solveNewton` from a cold start,
/// phase by phase (the section's comment above).
pub fn newton_solve(invocation: u32) void {
    const workgroup_size: u32 = config.workgroup;
    const world: u32 = params.counts.first_world + invocation / workgroup_size;
    const lane: u32 = invocation % workgroup_size;
    if (!k.is_gpu and lane != 0) {
        return;
    }
    var context: NewtonContext = .{ .world = world };
    runPhase(lane, newtonDecideRows, context);
    // BRANCHES, NOT AN EARLY RETURN: the decision is uniform - every lane reads it through `workgroupUniformLoad` -
    // but a barrier after a `return` is refused by the WGSL translator (`spv2wgsl`), which cannot see that. A world
    // past the batch (`NewtonStart.no_world`) takes neither branch.
    const start_decision: u32 = k.workgroupUniformLoad(u32, 1, newton_decision, 0);
    const has_rows: bool = start_decision == @backingInt(NewtonStart.rows);
    const has_no_rows: bool = start_decision == @backingInt(NewtonStart.no_rows);
    if (has_rows) {
        runPhase(lane, newtonStartRows, context);
        runPhase(lane, newtonChooseStart, context);
        runPhase(lane, newtonStartResiduals, context);
        runPhase(lane, newtonStartInertia, context);
        newtonDerivatives(lane, context);
        runPhase(lane, newtonDecideStart, context);
        var iteration: u32 = 0;
        while (iteration < params.options.newton_max_iterations) {
            if (k.workgroupUniformLoad(u32, 1, newton_decision, 0) == 0) {
                break;
            }
            runPhase(lane, newtonLineInertia, context);
            runPhase(lane, newtonLineRates, context);
            runPhase(lane, newtonLineSearch, context);
            runPhase(lane, newtonAdvance, context);
            iteration += 1;
            newtonDerivatives(lane, context);
            runPhase(lane, newtonDecideRound, context);
        }
        context.iterations = iteration;
        runPhase(lane, newtonStore, context);
    } else if (has_no_rows) {
        runPhase(lane, newtonStoreFree, context);
    }
}

// -- THE VELOCITY UPDATE --
//
// A step carries each joint's velocity over the timestep, by the acceleration: `velocity += dt * acceleration` (Euler,
// as robot.zig's `dampedVelocityStep`). With no constraint forces, the acceleration is the smooth one, copied into
// `joint_accelerations` first.
//
// A joint's DAMPING makes that explicit update fragile: a damper stiff enough, against a light body, makes `dt *
// acceleration` overshoot and the velocity grow instead of decay. So a model with damping takes the damper implicitly,
// at the END of the step: the velocity change `dv` solves `(M + dt D) dv = dt (M a)`, with D the dampers on the
// diagonal - unconditionally stable, however stiff. In robot.zig's four steps, one invocation per world:
//
//     the right-hand side    dt (M a)          the product (`robot.multiplyByMassMatrix`), then scaled by dt
//     the damped matrix      M + dt D          M copied into a factor of its own, dt x damping added to each damped
//                                              dof's diagonal, joint by joint
//     the factor             L^T D L           `robot.factorLdlInPlace`, the same factorisation as M's
//     the solve              dv                `robot.solveLdl`, in place over the right-hand side
//
// Then each dof adds its change - or `dt * acceleration`, for a model without damping - one invocation per world and
// dof.
//
// The damped factor has arrays of its own, so M's factor stays as it is for anything that solves with M afterwards.
//
// Read: smooth_joint_accelerations, mass_matrix, and the model's damping. Written: joint_accelerations,
// velocity_changes, damped_mass_factor and its inverse diagonal, joint_velocities.

// ------------------------------------------------------------------------------------------------------------------
// INTEGRATION: the velocities, the activations and the positions of the next step
// ------------------------------------------------------------------------------------------------------------------

/// EACH WORLD'S DAMPED VELOCITY CHANGE, one invocation per world - robot.zig's `dampedVelocityStep` for a model with
/// damping, in its four steps (the section's introduction); a model without damping has nothing to do here.
pub fn damped_velocity_changes(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const tables: ModelTablesLayout = params.layout.model_u;
    const constants: ModelConstantsLayout = params.layout.model_f;
    const state: WorldStateLayout = params.layout.world_f;
    if (tables.has_dof_damping.load(0) == 0) {
        return;
    }
    const timestep: f32 = params.options.timestep;
    const dof_count: u32 = params.counts.dof_count;
    // The right-hand side: dt (M a).
    const product: WorldMassProduct = .{ .world = world };
    robot.multiplyByMassMatrix(product, dof_count);
    var scaled_dof: u32 = 0;
    while (scaled_dof < dof_count) : (scaled_dof += 1) {
        const scaled: f32 = state.velocity_changes.load(world, scaled_dof) * timestep;
        state.velocity_changes.store(world, scaled_dof, scaled);
    }
    // The damped matrix: M, with dt x damping on each damped joint's dofs' diagonals.
    var entry: u32 = 0;
    while (entry < params.counts.mass_entry_count) : (entry += 1) {
        state.damped_mass_factor.store(world, entry, state.mass_matrix.load(world, entry));
    }
    var joint: u32 = 0;
    while (joint < params.counts.joint_count) : (joint += 1) {
        const damping: f32 = constants.joint_damping.load(joint);
        if (damping == 0) {
            continue;
        }
        const first_dof: u32 = tables.joint_first_dof.load(joint);
        const joint_type: robot.JointType = typeOfJoint(joint);
        const joint_dof_count: u32 = joint_type.dofCount();
        var offset: u32 = 0;
        while (offset < joint_dof_count) : (offset += 1) {
            const damped_dof: u32 = first_dof + offset;
            const row_start: u32 = tables.mass_row_start.load(damped_dof);
            const diagonal: u32 = row_start + tables.mass_row_entry_count.load(damped_dof) - 1;
            const damped: f32 = state.damped_mass_factor.load(world, diagonal) + timestep * damping;
            state.damped_mass_factor.store(world, diagonal, damped);
        }
    }
    // The factor, and the solve in place over the right-hand side.
    const storage: VelocityChangeSolve = .{ .world = world };
    robot.factorLdlInPlace(storage, dof_count);
    robot.solveLdl(storage, dof_count);
}

/// EACH DOF'S NEXT VELOCITY, one invocation per world and dof: its velocity plus the damped change, or - a model
/// without damping - plus `dt * acceleration`, as robot.zig adds them.
pub fn next_velocities(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.dof_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const dof: u32 = handled.element;
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    const velocity: f32 = state.joint_velocities.load(world, dof);
    const has_damping: bool = tables.has_dof_damping.load(0) != 0;
    if (has_damping) {
        // The change solved for the whole world, the damper taken implicitly (`damped_velocity_changes`).
        const change: f32 = state.velocity_changes.load(world, dof);
        state.joint_velocities.store(world, dof, velocity + change);
        return;
    }
    // Without damping, the explicit update.
    const timestep: f32 = params.options.timestep;
    const acceleration: f32 = state.joint_accelerations.load(world, dof);
    state.joint_velocities.store(world, dof, velocity + timestep * acceleration);
}

// -- THE ADVANCE --
//
// The rest of robot.zig's Euler step (`advanceEuler`), each piece independent of the others' elements:
//
//     the activations     each actuator's internal state: activation += dt x its rate (written by actuation)
//     the bound           every joint velocity kept finite and within the model's bound - a velocity that is not a
//                         number becomes zero, any other is clamped - before it can carry a bad value into the
//                         positions
//     the positions       each joint's coordinates carried over the step by its new velocity: a slide or a hinge adds
//                         dt x its rate; a free joint adds to its position, then turns its quaternion by its angular
//                         velocity (`robot.rotateQuatByAngularVel`); a ball joint turns its quaternion; and every
//                         quaternion is normalised again, so rounding never lets it drift from unit length
//
// robot.zig integrates the activations before the velocity update; neither reads the other, so the order changes no
// bit. One invocation per world and activation, per world and dof, and per world and joint.
//
// Read: activation_rates, joint_velocities, and the model's velocity bound. Written: activations, joint_velocities,
// joint_positions.

/// EACH ACTIVATION, one invocation per world and activation: carried over the step by its rate, as robot.zig's
/// `advanceEuler` does (MJW: `_next_activation`).
pub fn next_activations(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.activation_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const activation: u32 = handled.element;
    const state: WorldStateLayout = params.layout.world_f;
    const timestep: f32 = params.options.timestep;
    const value: f32 = state.activations.load(world, activation);
    const rate: f32 = state.activation_rates.load(world, activation);
    state.activations.store(world, activation, value + timestep * rate);
}

/// EACH DOF'S VELOCITY, BOUNDED, one invocation per world and dof - robot.zig's `boundVelocity`: a velocity that is not
/// a finite number becomes zero, any other is clamped to the model's bound.
pub fn bound_velocities(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.dof_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const dof: u32 = handled.element;
    const state: WorldStateLayout = params.layout.world_f;
    const velocity: f32 = state.joint_velocities.load(world, dof);
    if (!isFinite(velocity)) {
        state.joint_velocities.store(world, dof, 0);
        return;
    }
    const bound: f32 = params.options.max_velocity;
    state.joint_velocities.store(world, dof, clamp(velocity, -bound, bound));
}

/// The quaternion at coordinates `first_coordinate`..+4 of world `world` turned by the angular velocity at dofs
/// `first_dof`..+3 over `timestep` (`robot.rotateQuatByAngularVel`), then normalised (`robot.normalizeQuat`) - a free
/// or a ball joint's orientation, carried over the step.
fn turnQuaternion(world: u32, first_coordinate: u32, first_dof: u32, timestep: f32) void {
    const state: WorldStateLayout = params.layout.world_f;
    const angular_velocity: Vec = state.joint_velocities.loadVector3(world, first_dof);
    const quaternion: robot.Quat = state.joint_positions.loadQuaternion(world, first_coordinate);
    const turned: robot.Quat = robot.rotateQuatByAngularVel(quaternion, angular_velocity, timestep);
    const normalised: robot.Quat = robot.normalizeQuat(turned);
    state.joint_positions.storeQuaternion(world, first_coordinate, normalised);
}

/// EACH JOINT'S COORDINATES, one invocation per world and joint - robot.zig's `integratePos` for the joint, then its
/// `normalizeQuats` for the joint's quaternion, which depends on nothing but that quaternion (MJW: `_next_position`).
pub fn next_positions(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.joint_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const joint: u32 = handled.element;
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    const timestep: f32 = params.options.timestep;
    const first_coordinate: u32 = tables.joint_first_coordinate.load(joint);
    const first_dof: u32 = tables.joint_first_dof.load(joint);
    const joint_type: robot.JointType = typeOfJoint(joint);
    switch (joint_type) {
        .slide, .hinge => {
            const position: f32 = state.joint_positions.load(world, first_coordinate);
            const rate: f32 = state.joint_velocities.load(world, first_dof);
            state.joint_positions.store(world, first_coordinate, position + timestep * rate);
        },
        .free => {
            // The position, carried by the linear velocity - each lane rounded as robot.zig rounds each coordinate.
            const position: Vec = state.joint_positions.loadVector3(world, first_coordinate);
            const linear_velocity: Vec = state.joint_velocities.loadVector3(world, first_dof);
            const moved: Vec = position + splat(timestep) * linear_velocity;
            state.joint_positions.storeVector3(world, first_coordinate, moved);
            turnQuaternion(world, first_coordinate + 3, first_dof + 3, timestep);
        },
        .ball => {
            turnQuaternion(world, first_coordinate, first_dof, timestep);
        },
    }
}

/// THE STEP PROGRAM and its vocabulary, from `robotgpu_program.zig` - a file of its own so the build script can read
/// it too (that file says why).
pub const Invocations = program.Invocations;
pub const Dispatch = program.Dispatch;
pub const step_program = program.step_program;
pub const constraint_program = program.constraint_program;
pub const before_step_program = program.before_step_program;
pub const after_step_program = program.after_step_program;
pub const keep_step_start_program = program.keep_step_start_program;
pub const keep_step_taken_program = program.keep_step_taken_program;
pub const position_step_backward_program = program.position_step_backward_program;
pub const velocity_bound_backward_program = program.velocity_bound_backward_program;
pub const passive_forces_backward_program = program.passive_forces_backward_program;
pub const contact_rows_backward_program = program.contact_rows_backward_program;
pub const tree_geometry_backward_program = program.tree_geometry_backward_program;
pub const inverse_dynamics_backward_program = program.inverse_dynamics_backward_program;
pub const forward_again_program = program.forward_again_program;
pub const step_velocities_again_program = program.step_velocities_again_program;
pub const damped_solve_backward_program = program.damped_solve_backward_program;
pub const newton_backward_program = program.newton_backward_program;
pub const step_backward_program = program.step_backward_program;
pub const step_backward_sections_program = program.step_backward_sections_program;
pub const servo_backward_program = program.servo_backward_program;
pub const decision_step_backward_program = program.decision_step_backward_program;
pub const forward_again_kept_program = program.forward_again_kept_program;
pub const decision_step_backward_kept_program = program.decision_step_backward_kept_program;
pub const decision_blend_backward_program = program.decision_blend_backward_program;
pub const keep_decision_end_program = program.keep_decision_end_program;
pub const keep_given_before_program = program.keep_given_before_program;
pub const keep_decision_choice_program = program.keep_decision_choice_program;
pub const window_survival_program = program.window_survival_program;
pub const window_decision_end_program = program.window_decision_end_program;
pub const keep_choice_gradient_program = program.keep_choice_gradient_program;
pub const restore_window_stood_program = program.restore_window_stood_program;
pub const observe_program = program.observe_program;
pub const decision_start_program = program.decision_start_program;
pub const judge_program = program.judge_program;
pub const reset_program = program.reset_program;
pub const new_episodes_program = program.new_episodes_program;
pub const policy_inputs_program = program.policy_inputs_program;
pub const record_program = program.record_program;
pub const begin_candidate_scores_program = program.begin_candidate_scores_program;
pub const score_candidates_program = program.score_candidates_program;
pub const follow_plans_program = program.follow_plans_program;
pub const copy_program = program.copy_program;
pub const ways_program = program.ways_program;
pub const give_program = program.give_program;
pub const pose_aims_program = program.pose_aims_program;

// ------------------------------------------------------------------------------------------------------------------
// THE TRACKING TASK, THE OBSERVATION AND THE JUDGEMENT - the decision program's kernels around the step, and after it
// filter_actions, reference_targets    before each physics step (before_step_program): the applied action moved
//                                      toward the policy's, and the servo's targets from the clip and the action
// advance_frames                       after each physics step (after_step_program): each world's clip frame
// observe_character, observe_reference once a decision (observe_program, after the step's derived quantities
//                                      are brought forward): each world's observation, the character's half
//                                      and the reference's
// blend_reference_now,                 before the reference's observation and the policy's inputs: a blending
// blend_reference_ahead                world's reference walked joint by joint, kept for every reader
// body_lowest_points, judge_tracking,  once a decision, after the observation (judge_program): each body's lowest
// judge_rewards                        point, each world's tracking error and its rewards, by robot.zig's judgement
// ------------------------------------------------------------------------------------------------------------------

/// A vector's three numbers into world `world`'s observation from number `at`.
fn storeObservationVector(world: u32, at: u32, v: Vec) void {
    const observations: WorldArray(.world_f, .observations) = params.layout.world_f.observations;
    observations.store(world, at, v[0]);
    observations.store(world, at + 1, v[1]);
    observations.store(world, at + 2, v[2]);
}

/// THE CHARACTER's HALF OF EACH WORLD's OBSERVATION, one invocation per world, once a decision - robot_track's
/// `local` of `stateOf`, the first half of what `observe` writes. Every body but the world, its features by
/// `robot.localBody` - its position less the root's, its rotation as two axes, its frame origin's velocity
/// (`robot.motionPointVelocity`) and its angular velocity, all turned into the root's frame, and its height - laid
/// out by kind as `local` lays them, then the world's up seen from the root. Reads the derived quantities the
/// observation program brings forward first: the bodies' poses, the subtrees' centres of mass, the bodies' spatial
/// velocities.
pub fn observe_character(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const state: WorldStateLayout = params.layout.world_f;
    const tables: ModelTablesLayout = params.layout.model_u;
    const root: u32 = params.counts.root_body;
    const to_local: robot.Quat = conjugate(state.body_orientations.loadVec(world, root));
    const origin: Vec = state.body_positions.loadVec(world, root);
    // `local`'s layout: every body's position, then every body's rotation, velocity, angular velocity, height; the up.
    const layout: robot.LocalLayout = .of(params.counts.body_count);
    const rotations_at: u32 = layout.rotations_at;
    const velocities_at: u32 = layout.velocities_at;
    const angular_at: u32 = layout.angular_at;
    const heights_at: u32 = layout.heights_at;
    const up_at: u32 = layout.up_at;
    var body: u32 = 1;
    while (body < params.counts.body_count) : (body += 1) {
        const position: Vec = state.body_positions.loadVec(world, body);
        const motion: robot.Motion = state.body_velocities.loadMotion(world, body);
        const subtree_origin: Vec = state.subtree_centres_of_mass.loadVec(world, tables.body_root.load(body));
        const features: robot.LocalBody = robot.localBody(
            to_local,
            origin,
            position,
            state.body_orientations.loadVec(world, body),
            robot.motionPointVelocity(motion, subtree_origin, position),
            motion.ang,
        );
        const index: u32 = body - 1;
        storeObservationVector(world, 3 * index, features.position);
        var axis_number: u32 = 0;
        while (axis_number < 6) : (axis_number += 1) {
            state.observations.store(world, rotations_at + 6 * index + axis_number, features.rotation[axis_number]);
        }
        storeObservationVector(world, velocities_at + 3 * index, features.velocity);
        storeObservationVector(world, angular_at + 3 * index, features.angular);
        state.observations.store(world, heights_at + index, features.height);
    }
    // The world's up, in the root's frame: what tells the policy how the character is tilted.
    storeObservationVector(world, up_at, rotate(to_local, vec(0, 0, 1)));
}

/// The last frame of clip `clip`.
fn clipLastFrame(clip: u32) u32 {
    return params.layout.model_u.clip_frame_count.load(clip) - 1;
}

/// The last frame of the clip world `world` follows.
fn worldLastFrame(world: u32) u32 {
    const clip: u32 = params.layout.world_u.world_clip.load(world, 0);
    return clipLastFrame(clip);
}

/// WORLD `world`'s PLAYHEAD (`robot.ReferencePlayhead`), as its arrays hold it.
fn worldPlayhead(world: u32) robot.ReferencePlayhead {
    const integers: WorldIntegersLayout = params.layout.world_u;
    const head: robot.ReferencePlayhead = .{
        .origin = integers.reference_origin.load(world, 0),
        .steps = integers.reference_steps.load(world, 0),
        .speed = params.layout.world_f.reference_speed.load(world, 0),
    };
    return head;
}

/// WORLD `world`'s PLAYHEAD SET, and the clip time it reads with it - `world_frame` and `reference_phase` - the one way
/// a world's reference moves, as the fleet's `placePlayhead` is the fleet's: a reset, a physics step, a skip. The
/// world's clip set first: its end holds the playhead.
fn placeWorldPlayhead(world: u32, head: robot.ReferencePlayhead) void {
    const time: robot.ClipTime = head.clipTime(worldLastFrame(world));
    const integers: WorldIntegersLayout = params.layout.world_u;
    const state: WorldStateLayout = params.layout.world_f;
    integers.reference_origin.store(world, 0, head.origin);
    integers.reference_steps.store(world, 0, head.steps);
    state.reference_speed.store(world, 0, head.speed);
    integers.world_frame.store(world, 0, time.frame);
    state.reference_phase.store(world, 0, time.phase);
}

/// A REFERENCE BETWEEN TWO OF THE TABLES' ROWS (`robot.ClipTime` in a clip): its frame's row and the next's - the same
/// row at no phase - the phase between them and the reference's speed. At no phase and a speed of 1, the frame's row
/// itself (`isRow`), read as the tables hold it; otherwise every reader interpolates the two rows by robot.zig's rules
/// (`robot.interpolateReferenceVector`, `interpolateReferenceFeature`, `interpolateJointCoordinates`), as the fleet
/// interpolates its two frames' states.
const ReferenceRows = struct {
    row: u32,
    next_row: u32,
    phase: f32 = 0,
    speed: f32 = 1,

    /// Clip `clip`'s rows around `time`, at `speed`.
    fn atTime(clip: u32, time: robot.ClipTime, speed: f32) ReferenceRows {
        const first: u32 = params.layout.model_u.clip_first_frame.load(clip);
        const rows: ReferenceRows = .{
            .row = first + time.frame,
            .next_row = first + time.nextFrame(),
            .phase = time.phase,
            .speed = speed,
        };
        return rows;
    }

    /// Whether the reference is its frame's row as the tables hold it: no phase, the clip's own speed.
    fn isRow(rows: ReferenceRows) bool {
        return rows.phase == 0 and rows.speed == 1;
    }
};

/// Clip `clip`'s rows around the playhead `head` (`ReferenceRows`), held at its last frame.
fn clipRows(clip: u32, head: robot.ReferencePlayhead) ReferenceRows {
    const time: robot.ClipTime = head.clipTime(clipLastFrame(clip));
    return .atTime(clip, time, head.speed);
}

/// ONE NUMBER OF THE REFERENCE's FEATURES between two rows of `clip_reference_features` (`ReferenceRows`), number
/// `feature` of `local`'s layout: the row's own, or the two rows' a phase of the way between and the velocities' times
/// the speed (`robot.interpolateReferenceFeature`).
fn referenceFeatureBetween(rows: ReferenceRows, feature: u32) f32 {
    const table: ModelTable(.model_f, .clip_reference_numbers) = params.layout.model_f.clip_reference_features;
    const row_size: u32 = @intCast(robot.localSize(params.counts.body_count));
    const from: f32 = table.load(rows.row * row_size + feature);
    if (rows.isRow()) {
        return from;
    }
    const to: f32 = table.load(rows.next_row * row_size + feature);
    const kind: robot.LocalFeatureKind = robot.LocalLayout.of(params.counts.body_count).kindOf(feature);
    return robot.interpolateReferenceFeature(kind, from, to, rows.phase, rows.speed);
}

/// One of a row's five vectors for `body` (`robot.ReferenceVectorKind`), as `clip_reference_bodies` holds it.
fn rowVector(row: u32, body: u32, kind: robot.ReferenceVectorKind) Vec {
    const per_body: u32 = @intCast(robot.reference_body_numbers);
    const frame_numbers: u32 = params.counts.body_count * per_body;
    const at: u32 = row * frame_numbers + body * per_body + 4 * @backingInt(kind);
    const table: ModelTable(.model_f, .clip_reference_body_numbers) = params.layout.model_f.clip_reference_bodies;
    // All four numbers: a rotation's w is the fourth (`vec` would set it to zero).
    const numbers: Vec = .{ table.load(at), table.load(at + 1), table.load(at + 2), table.load(at + 3) };
    return numbers;
}

/// One of the reference's five vectors for `body`, between its two rows (`rows`) by its kind's rule
/// (`robot.interpolateReferenceVector`) - the frame's own at no phase and the clips' own speed: the fleet's
/// `interpolateState`.
fn rowsVector(rows: ReferenceRows, body: u32, kind: robot.ReferenceVectorKind) Vec {
    const from: Vec = rowVector(rows.row, body, kind);
    if (rows.isRow()) {
        return from;
    }
    const to: Vec = rowVector(rows.next_row, body, kind);
    return robot.interpolateReferenceVector(kind, from, to, rows.phase, rows.speed);
}

/// The root's pose of clip `clip` at the playhead `head`, as the clip holds it: between the two rows around its time,
/// its position on the line and its rotation along the arc - the fleet's `clipRootAt`.
fn clipRootAt(clip: u32, head: robot.ReferencePlayhead) robot.Pose {
    const rows: ReferenceRows = clipRows(clip, head);
    const root: u32 = params.counts.root_body;
    const position: Vec = rowsVector(rows, root, .position);
    const rotation: robot.Quat = rowsVector(rows, root, .rotation);
    const root_pose: robot.Pose = .{ .pos = position, .rot = rotation };
    return root_pose;
}

/// A placement as its four numbers, as `reference_placement` and `blend_trajectory` hold them.
fn placementNumbers(placement: robot.ReferencePlacement) Vec {
    return .{ placement.turn_z, placement.turn_w, placement.offset_x, placement.offset_y };
}

/// A placement back from its four numbers (`placementNumbers`). A turn of zeros - a fresh arena's - is no turn
/// (`robot.ReferencePlacement.ofNumbers`).
fn placementOfNumbers(numbers: Vec) robot.ReferencePlacement {
    const written: [robot.ReferencePlacement.numbers]f32 = .{ numbers[0], numbers[1], numbers[2], numbers[3] };
    const placement: robot.ReferencePlacement = .ofNumbers(written);
    return placement;
}

/// World `world`'s placement (`reference_placement`).
fn worldPlacement(world: u32) robot.ReferencePlacement {
    return placementOfNumbers(params.layout.world_f.reference_placement.loadVec(world, 0));
}

/// World `world`'s placement set.
fn storeWorldPlacement(world: u32, placement: robot.ReferencePlacement) void {
    params.layout.world_f.reference_placement.storeVec(world, 0, placementNumbers(placement));
}

/// WORLD `world`'s BLEND (`robot.ReferenceBlend`), as its arrays hold it.
fn worldBlend(world: u32) robot.ReferenceBlend {
    const integers: WorldIntegersLayout = params.layout.world_u;
    const state: WorldStateLayout = params.layout.world_f;
    const blend: robot.ReferenceBlend = .{
        .leaving_clip = integers.blend_leaving_clip.load(world, 0),
        .leaving = .{
            .origin = integers.blend_leaving_origin.load(world, 0),
            .steps = integers.blend_leaving_steps.load(world, 0),
            .speed = state.blend_leaving_speed.load(world, 0),
        },
        .steps = integers.blend_steps.load(world, 0),
        .trajectory = placementOfNumbers(state.blend_trajectory.loadVec(world, 0)),
    };
    return blend;
}

/// World `world`'s blend set.
fn storeWorldBlend(world: u32, blend: robot.ReferenceBlend) void {
    const integers: WorldIntegersLayout = params.layout.world_u;
    const state: WorldStateLayout = params.layout.world_f;
    integers.blend_leaving_clip.store(world, 0, blend.leaving_clip);
    integers.blend_leaving_origin.store(world, 0, blend.leaving.origin);
    integers.blend_leaving_steps.store(world, 0, blend.leaving.steps);
    state.blend_leaving_speed.store(world, 0, blend.leaving.speed);
    integers.blend_steps.store(world, 0, blend.steps);
    state.blend_trajectory.storeVec(world, 0, placementNumbers(blend.trajectory));
}

/// The roots a blend's physics step reads (`robot.BlendStepRoots`): the leaving motion's, clip `leaving_clip` at
/// `leaving`, and the arriving motion's, clip `arriving_clip` at `arriving`, each at its playhead and a step on
/// (`clipRootAt`) - the fleet's `blendStepRoots`.
fn blendStepRoots(
    leaving_clip: u32,
    leaving: robot.ReferencePlayhead,
    arriving_clip: u32,
    arriving: robot.ReferencePlayhead,
) robot.BlendStepRoots {
    const roots: robot.BlendStepRoots = .{
        .leaving_from = clipRootAt(leaving_clip, leaving),
        .leaving_to = clipRootAt(leaving_clip, leaving.ahead(1)),
        .arriving_from = clipRootAt(arriving_clip, arriving),
        .arriving_to = clipRootAt(arriving_clip, arriving.ahead(1)),
    };
    return roots;
}

/// A BLEND's TRAJECTORY FRAME ONE PHYSICS STEP ON, from `trajectory`, where the blend's arriving motion - clip
/// `arriving_clip` - stands at `arriving` and its leaving motion at `leaving` (`robot.blendFrameStepped`): the frame
/// a reference read a step ahead stands on.
fn blendTrajectoryStepped(
    blend: robot.ReferenceBlend,
    leaving: robot.ReferencePlayhead,
    arriving_clip: u32,
    arriving: robot.ReferencePlayhead,
    trajectory: robot.Pose,
) robot.Pose {
    const roots: robot.BlendStepRoots = blendStepRoots(blend.leaving_clip, leaving, arriving_clip, arriving);
    return robot.blendFrameStepped(blend, trajectory, arriving.steps, roots, params.options.timestep);
}

/// Three numbers of the reference's features from `first`, between two rows (`referenceFeatureBetween`), as a vector.
fn featureVectorBetween(rows: ReferenceRows, first: u32) Vec {
    const x: f32 = referenceFeatureBetween(rows, first);
    const y: f32 = referenceFeatureBetween(rows, first + 1);
    const z: f32 = referenceFeatureBetween(rows, first + 2);
    return vec(x, y, z);
}

/// A BLEND's TWO MOTIONS AS THE DEVICE READS THEM (`robot.blendedBodyMotion`'s `Motions`): each motion's features
/// between the two rows around its time (`referenceFeatureBetween`), the model's parents - the fleet's
/// `FeatureMotions`, from the same numbers.
const DeviceMotions = struct {
    root: u32,
    leaving: ReferenceRows,
    arriving: ReferenceRows,

    /// The body in its motion's root frame, as its features hold it (`robot.featureMotion`).
    pub fn localMotion(
        motions: DeviceMotions,
        side: robot.BlendSide,
        body: u32,
    ) robot.MovingPose {
        const rows: ReferenceRows = if (side == .leaving) motions.leaving else motions.arriving;
        const layout: robot.LocalLayout = .of(params.counts.body_count);
        const index: u32 = body - 1;
        const position: Vec = featureVectorBetween(rows, 3 * index);
        var axes: [6]f32 = undefined;
        inline for (0..6) |axis_number| {
            const feature: u32 = layout.rotations_at + 6 * index + @as(u32, axis_number);
            axes[axis_number] = referenceFeatureBetween(rows, feature);
        }
        const velocity: Vec = featureVectorBetween(rows, layout.velocities_at + 3 * index);
        const angular: Vec = featureVectorBetween(rows, layout.angular_at + 3 * index);
        return robot.featureMotion(position, axes, velocity, angular);
    }

    /// The body's parent in the tree.
    pub fn parentOf(motions: DeviceMotions, body: u32) u32 {
        _ = motions;
        return params.layout.model_u.body_parent.load(body);
    }
};

/// One motion's root as the blend moves it (`robot.blendedBodyMotion`): its pose and velocities between its rows, as
/// its clip holds them.
fn motionRoot(rows: ReferenceRows) robot.MovingPose {
    const root: u32 = params.counts.root_body;
    const motion: robot.MovingPose = .{
        .pose = .{ .pos = rowsVector(rows, root, .position), .rot = rowsVector(rows, root, .rotation) },
        .velocity = rowsVector(rows, root, .velocity),
        .angular = rowsVector(rows, root, .angular),
    };
    return motion;
}

/// WHERE A BLENDED REFERENCE IS KEPT: where it stands (`blended_reference_now`), or a decision ahead - where the
/// decision's physics steps will have brought it, the policy's goal (`blended_reference_ahead`) - the two times the
/// readers take a blended reference's bodies at. The servo's aim, a physics step ahead, reads the two motions'
/// coordinates and the blend's weight alone, never kept bodies.
const BlendedMoment = enum {
    now,
    ahead,

    /// The physics steps ahead of the playhead the moment is.
    fn steps(moment: BlendedMoment) u32 {
        return switch (moment) {
            .now => 0,
            .ahead => params.options.decision_physics_steps,
        };
    }
};

/// The array a blended reference at `moment` is kept in.
fn blendedArray(moment: BlendedMoment) WorldArray(.world_f, .reference_body_vectors) {
    return switch (moment) {
        .now => params.layout.world_f.blended_reference_now,
        .ahead => params.layout.world_f.blended_reference_ahead,
    };
}

/// WHERE A WORLD's REFERENCE IS, some physics steps on (`worldReference`): the rows of the motion it plays and the
/// motion's placement - and through a blend, the rows of the motion it leaves, the blend's progress and its
/// trajectory frame in the world. Outside a blend, and where one begins - the motion it leaves - the rows read
/// placed (`robot.ReferencePlacement`); through it, every body blended joint by joint (`robot.blendedBodyMotion`) -
/// the fleet's `referenceAt`, `referenceFeaturesAt` and `blendedReferenceInto`.
const DeviceReference = struct {
    world: u32 = 0,
    rows: ReferenceRows,
    placement: robot.ReferencePlacement = .{},
    is_blending: bool = false,
    /// Where the blended bodies are kept (`blend_reference_now`, `blend_reference_ahead`).
    blended_at: BlendedMoment = .now,
    leaving_rows: ReferenceRows = .{ .row = 0, .next_row = 0 },
    progress: robot.BlendProgress = .{ .done = 0, .seconds = 1 },
    trajectory: robot.Pose = .identity,

    /// Body `body` of the blended reference in the world, walked (`robot.blendedBodyMotion`): the blend kernels' alone
    /// (`blendReferenceBodies`) - every other reader takes what they kept (`vector`).
    fn blendedBody(reference: DeviceReference, body: u32) robot.MovingPose {
        const motions: DeviceMotions = .{
            .root = params.counts.root_body,
            .leaving = reference.leaving_rows,
            .arriving = reference.rows,
        };
        const leaving_root: robot.MovingPose = motionRoot(reference.leaving_rows);
        const arriving_root: robot.MovingPose = motionRoot(reference.rows);
        const progress: robot.BlendProgress = reference.progress;
        const trajectory: robot.Pose = reference.trajectory;
        return robot.blendedBodyMotion(DeviceMotions, motions, trajectory, leaving_root, arriving_root, body, progress);
    }

    /// The blended body's five vectors for `body` from ONE walk up the tree (`blendedBody`): its pose's position and
    /// rotation, its velocity and angular velocity, and its lowest point from the two motions' depths
    /// (`robot.blendedLowestPoint`), in `robot.ReferenceVectorKind`'s order. The walk is the costly part - a shader
    /// compiler inlines it whole wherever it is called - so it is called once here, not once a vector. The world's
    /// body is the arriving motion's own, as the fleet keeps it.
    fn blendedVectors(reference: DeviceReference, body: u32) [reference_vector_kinds]Vec {
        if (body == 0) {
            const own: [reference_vector_kinds]Vec = .{
                rowsVector(reference.rows, body, .position),
                rowsVector(reference.rows, body, .rotation),
                rowsVector(reference.rows, body, .velocity),
                rowsVector(reference.rows, body, .angular),
                rowsVector(reference.rows, body, .lowest),
            };
            return own;
        }
        const blended: robot.MovingPose = reference.blendedBody(body);
        const weight: f32 = reference.progress.weightIn(0);
        const leaving_lowest: f32 = rowsVector(reference.leaving_rows, body, .lowest)[0];
        const leaving_height: f32 = rowsVector(reference.leaving_rows, body, .position)[2];
        const arriving_lowest: f32 = rowsVector(reference.rows, body, .lowest)[0];
        const arriving_height: f32 = rowsVector(reference.rows, body, .position)[2];
        const height: f32 = blended.pose.pos[2];
        const lowest: f32 = robot.blendedLowestPoint(
            height,
            leaving_lowest,
            leaving_height,
            arriving_lowest,
            arriving_height,
            weight,
        );
        const vectors: [reference_vector_kinds]Vec = .{
            blended.pose.pos,
            blended.pose.rot,
            blended.velocity,
            blended.angular,
            vec(lowest, 0, 0),
        };
        return vectors;
    }

    /// The reference's vector of kind `kind` for `body`: its rows' placed - a position as a point, a rotation turned, a
    /// velocity or an angular velocity as a direction, a lowest point as it is - or through a blend the blended body's,
    /// as the blend kernels kept it (`blend_reference_now`, `blend_reference_ahead`). The world's body is the motion's
    /// own, unplaced, as the fleet keeps it.
    fn vector(
        reference: DeviceReference,
        body: u32,
        kind: robot.ReferenceVectorKind,
    ) Vec {
        if (reference.is_blending) {
            const array: WorldArray(.world_f, .reference_body_vectors) = blendedArray(reference.blended_at);
            return array.loadVec(reference.world, body * reference_vector_kinds + @backingInt(kind));
        }
        const placement: robot.ReferencePlacement = if (body > 0) reference.placement else .{};
        const own: Vec = rowsVector(reference.rows, body, kind);
        return switch (kind) {
            .position => placement.placePoint(own),
            .rotation => placement.placeRotation(own),
            .velocity, .angular => placement.placeDirection(own),
            .lowest => own,
        };
    }
};

/// WORLD `world`'s REFERENCE `steps` physics steps ahead of its playhead (`DeviceReference`) - 0, where it stands; 1,
/// the servo's aim, a step ahead; a decision's steps, the policy's goal (`BlendedMoment.ahead`). Through a blend, the
/// blend's progress there, the leaving motion moved on alike and the trajectory frame stepped as the physics steps
/// between will step it (`blendTrajectoryStepped`); where the blend has not begun to move - its first reading - the
/// motion it leaves, placed as it was. Its blended bodies are kept for the two moments alone (`BlendedMoment`): a
/// reference read at another step count - the servo's aim, with two physics steps a decision - reads rows only.
fn worldReference(world: u32, steps: u32) DeviceReference {
    const clip: u32 = params.layout.world_u.world_clip.load(world, 0);
    const playing: robot.ReferencePlayhead = worldPlayhead(world);
    const head: robot.ReferencePlayhead = playing.ahead(steps);
    var reference: DeviceReference = .{
        .world = world,
        .rows = clipRows(clip, head),
        .placement = worldPlacement(world),
    };
    const blend: robot.ReferenceBlend = worldBlend(world);
    if (!blend.isBlending()) {
        return reference;
    }
    const progress: robot.BlendProgress = blend.progressAt(head.steps, params.options.timestep);
    const leaving_rows: ReferenceRows = clipRows(blend.leaving_clip, blend.leaving.ahead(steps));
    if (progress.done == 0) {
        reference.rows = leaving_rows;
        return reference;
    }
    var trajectory: robot.Pose = blend.trajectory.floorPose();
    var step: u32 = 0;
    while (step < steps) : (step += 1) {
        const leaving: robot.ReferencePlayhead = blend.leaving.ahead(step);
        trajectory = blendTrajectoryStepped(blend, leaving, clip, playing.ahead(step), trajectory);
    }
    reference.is_blending = true;
    reference.blended_at = if (steps == 0) .now else .ahead;
    reference.leaving_rows = leaving_rows;
    reference.progress = progress;
    reference.trajectory = trajectory;
    return reference;
}

// ------------------------------------------------------------------------------------------------------------------
// HOME AND THE WAY (robot_track's `Fleet.beginWay`, `returnHome`, `homeClockOf`): a world given a way back plays the
// way as its reference and keeps the reference it left as its home - a clip, a playhead and a placement, never a
// blend - stepped beside it (`advance_frames`) and judged against (`judge_tracking`, `judge_episode`).
// ------------------------------------------------------------------------------------------------------------------

/// Whether world `world` follows a way (`follows_way`).
fn worldFollowsWay(world: u32) bool {
    return params.layout.world_u.follows_way.load(world, 0) != 0;
}

/// WORLD `world`'s HOME PLAYHEAD while it follows a way (`home_origin`, `home_steps`, `home_speed`).
fn homePlayhead(world: u32) robot.ReferencePlayhead {
    const integers: WorldIntegersLayout = params.layout.world_u;
    const head: robot.ReferencePlayhead = .{
        .origin = integers.home_origin.load(world, 0),
        .steps = integers.home_steps.load(world, 0),
        .speed = params.layout.world_f.home_speed.load(world, 0),
    };
    return head;
}

/// WHERE A HOME STANDS: its clip and its playhead.
const HomeMoment = struct {
    clip: u32,
    head: robot.ReferencePlayhead,

    /// The frame of its clip the moment is at (`robot.ReferencePlayhead.clipTime`).
    fn frame(moment: HomeMoment) u32 {
        return moment.head.clipTime(clipLastFrame(moment.clip)).frame;
    }
};

/// WORLD `world`'s HOME's CLIP AND PLAYHEAD: home's while it follows a way, its reference's own otherwise - where the
/// reference it has to come back to stands (the fleet's `homeClipOf`, `homeClockOf`).
fn homeMomentOf(world: u32) HomeMoment {
    const integers: WorldIntegersLayout = params.layout.world_u;
    if (!worldFollowsWay(world)) {
        const moment_on_reference: HomeMoment = .{
            .clip = integers.world_clip.load(world, 0),
            .head = worldPlayhead(world),
        };
        return moment_on_reference;
    }
    const moment_at_home: HomeMoment = .{
        .clip = integers.home_clip.load(world, 0),
        .head = homePlayhead(world),
    };
    return moment_at_home;
}

/// WORLD `world`'s HOME WHERE ITS CLOCK STANDS (`DeviceReference`), for a world that follows a way: home's clip at its
/// playhead, placed by its placement - never blending. For a world that follows none, its reference itself
/// (`worldReference` where it stands).
fn homeReference(world: u32) DeviceReference {
    if (!worldFollowsWay(world)) {
        return worldReference(world, 0);
    }
    const moment: HomeMoment = homeMomentOf(world);
    const home_placement: robot.ReferencePlacement =
        placementOfNumbers(params.layout.world_f.home_placement.loadVec(world, 0));
    const reference: DeviceReference = .{
        .world = world,
        .rows = clipRows(moment.clip, moment.head),
        .placement = home_placement,
    };
    return reference;
}

/// A WAY BEGUN FOR WORLD `world`, from its order's numbers (`way_clip`, `way_frame`, `way_speed`, `way_trajectory`) -
/// the fleet's `beginWay`. Refused for a world in a blend (the fleet's `canBeginWay`). If the world follows no way yet,
/// the reference it plays becomes its home: its clip, its playhead and its placement. Then its reference is cut to
/// the way: the way's clip - stored first, as the playhead's clip time reads the clip's end - the way's frame at its
/// speed from no steps, no blend, and placed with the trajectory frame of the way's first frame on the way's frame of
/// the floor (`robot.placementOnto`).
fn beginWorldWay(world: u32) void {
    if (worldBlend(world).isBlending()) {
        return;
    }
    const integers: WorldIntegersLayout = params.layout.world_u;
    const state: WorldStateLayout = params.layout.world_f;
    if (!worldFollowsWay(world)) {
        const leaving_head: robot.ReferencePlayhead = worldPlayhead(world);
        integers.home_clip.store(world, 0, integers.world_clip.load(world, 0));
        integers.home_origin.store(world, 0, leaving_head.origin);
        integers.home_steps.store(world, 0, leaving_head.steps);
        state.home_speed.store(world, 0, leaving_head.speed);
        state.home_placement.storeVec(world, 0, state.reference_placement.loadVec(world, 0));
        integers.follows_way.store(world, 0, 1);
    }
    const way_clip: u32 = integers.way_clip.load(world, 0);
    const way_head: robot.ReferencePlayhead = .{
        .origin = integers.way_frame.load(world, 0),
        .speed = state.way_speed.load(world, 0),
    };
    integers.world_clip.store(world, 0, way_clip);
    placeWorldPlayhead(world, way_head);
    storeWorldBlend(world, .{});
    const way_trajectory: robot.Pose = placementOfNumbers(state.way_trajectory.loadVec(world, 0)).floorPose();
    const way_root_in_its_clip: robot.Pose = clipRootAt(way_clip, way_head);
    storeWorldPlacement(world, robot.placementOnto(way_trajectory, way_root_in_its_clip));
}

/// WORLD `world`'s REFERENCE CUT BACK TO ITS HOME, where home has got to - the fleet's `returnHome`: home's clip
/// (stored first), its playhead, its placement, no blend, and the world on no way. Nothing for a world on none.
fn returnWorldHome(world: u32) void {
    if (!worldFollowsWay(world)) {
        return;
    }
    const integers: WorldIntegersLayout = params.layout.world_u;
    const state: WorldStateLayout = params.layout.world_f;
    const moment: HomeMoment = homeMomentOf(world);
    integers.world_clip.store(world, 0, moment.clip);
    placeWorldPlayhead(world, moment.head);
    storeWorldPlacement(world, placementOfNumbers(state.home_placement.loadVec(world, 0)));
    storeWorldBlend(world, .{});
    integers.follows_way.store(world, 0, 0);
}

/// EACH WORLD's WAY ORDER CARRIED OUT, one invocation per world, between two decisions (`ways_program`): the host's
/// order in `way_command` (`WayOrder`, `Sim.giveWays`) - a way begun (`beginWorldWay`) or home again
/// (`returnWorldHome`) - then cleared, so that an order is carried out once. Worlds with no order are left alone.
pub fn begin_ways(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const integers: WorldIntegersLayout = params.layout.world_u;
    const command_number: u32 = integers.way_command.load(world, 0);
    if (command_number == @backingInt(WayCommand.none)) {
        return;
    }
    integers.way_command.store(world, 0, @backingInt(WayCommand.none));
    if (command_number == @backingInt(WayCommand.begin_way)) {
        beginWorldWay(world);
        return;
    }
    if (command_number == @backingInt(WayCommand.return_home)) {
        returnWorldHome(world);
    }
}

/// A blended reference's body as the blend kernels kept it (`DeviceReference.vector`): its pose and velocities.
fn keptBody(reference: DeviceReference, body: u32) robot.MovingPose {
    const kept: robot.MovingPose = .{
        .pose = .{ .pos = reference.vector(body, .position), .rot = reference.vector(body, .rotation) },
        .velocity = reference.vector(body, .velocity),
        .angular = reference.vector(body, .angular),
    };
    return kept;
}

/// WHERE A REFERENCE's FEATURES GO (`writeReferenceFeatures`): a world's observation, its second half; or its policy's
/// inputs, the goal at their start, normalised.
const FeatureDestination = enum { observation, policy_goal };

/// One number of the reference's features into `destination`.
fn storeReferenceFeature(
    world: u32,
    comptime destination: FeatureDestination,
    feature: u32,
    value: f32,
) void {
    const state: WorldStateLayout = params.layout.world_f;
    switch (destination) {
        .observation => {
            const half_at: u32 = @intCast(robot.localSize(params.counts.body_count));
            state.observations.store(world, half_at + feature, value);
        },
        .policy_goal => {
            const mean: f32 = params.layout.model_f.feature_means.load(feature);
            const spread: f32 = params.layout.model_f.feature_spreads.load(feature);
            state.policy_inputs.store(world, feature, (value - mean) / spread);
        },
    }
}

/// THE REFERENCE's FEATURES of world `world` where `reference` stands (`local`'s layout), into `destination`: outside a
/// blend its rows' (`referenceFeatureBetween`) - a placement changes none of them; through one, each body of the
/// blended reference seen from the blended root (`robot.localBody`), and the world's up in its frame - as the fleet's
/// `local` sees the blended state.
fn writeReferenceFeatures(
    world: u32,
    reference: DeviceReference,
    comptime destination: FeatureDestination,
) void {
    const body_count: u32 = params.counts.body_count;
    const row_size: u32 = @intCast(robot.localSize(body_count));
    if (!reference.is_blending) {
        var number: u32 = 0;
        while (number < row_size) : (number += 1) {
            storeReferenceFeature(world, destination, number, referenceFeatureBetween(reference.rows, number));
        }
        return;
    }
    const root: robot.MovingPose = keptBody(reference, params.counts.root_body);
    const to_local: robot.Quat = conjugate(root.pose.rot);
    const layout: robot.LocalLayout = .of(body_count);
    var body: u32 = 1;
    while (body < body_count) : (body += 1) {
        const blended: robot.MovingPose = keptBody(reference, body);
        const seen: robot.LocalBody = robot.localBody(
            to_local,
            root.pose.pos,
            blended.pose.pos,
            blended.pose.rot,
            blended.velocity,
            blended.angular,
        );
        const index: u32 = body - 1;
        inline for (0..3) |lane| {
            const offset: u32 = lane;
            storeReferenceFeature(world, destination, 3 * index + offset, seen.position[lane]);
            storeReferenceFeature(world, destination, layout.velocities_at + 3 * index + offset, seen.velocity[lane]);
            storeReferenceFeature(world, destination, layout.angular_at + 3 * index + offset, seen.angular[lane]);
        }
        inline for (0..6) |lane| {
            const offset: u32 = lane;
            storeReferenceFeature(world, destination, layout.rotations_at + 6 * index + offset, seen.rotation[lane]);
        }
        storeReferenceFeature(world, destination, layout.heights_at + index, seen.height);
    }
    const up: Vec = rotate(to_local, vec(0, 0, 1));
    inline for (0..3) |lane| {
        const offset: u32 = lane;
        storeReferenceFeature(world, destination, layout.up_at + offset, up[lane]);
    }
}

/// THE REFERENCE's HALF OF EACH WORLD's OBSERVATION, one invocation per world, once a decision - what robot_track's
/// `observe` writes second: the reference's state in the root's frame where the world's playhead stands, its rows
/// computed once per clip on the host (`ClipPoses.reference_features`) - the frame's row, or the two rows around the
/// clip time interpolated at the reference's speed (`referenceFeatureBetween`), as the fleet's `referenceFeaturesAt`
/// interpolates - copied after the character's half.
pub fn observe_reference(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    // A simulator given no reference features keeps no table: its worlds' second half stays as it is, zero.
    if (params.counts.reference_feature_frames == 0) {
        return;
    }
    // The character's half comes first; the reference's follows it.
    writeReferenceFeatures(world, worldReference(world, 0), .observation);
}

/// THE BODIES THE JUDGEMENT READS on the device (`robot.trackingErrorOver`'s storage; robot.zig's `BodySlices` on
/// the CPU) - one type for both of its sides, as the judgement takes one, and a field saying which. The policy's root
/// target reads its two roots through it too (`rootTargetOfWorld`):
///
///     a world's        each body's pose, the velocity of its frame origin (`robot.motionPointVelocity`, as
///                      `stateOf` takes it), its angular velocity and its lowest point - the derived quantities
///                      the decision's end brings forward
///     a reference's    where it stands (`DeviceReference`): its rows of `clip_reference_bodies`, each body
///                      `robot.reference_body_numbers` numbers (position, rotation, velocity, angular velocity,
///                      lowest point), the frame's row or each vector between the two rows by its kind's rule
///                      (`robot.interpolateReferenceVector`) - the fleet's `interpolateState` - placed; or through
///                      a blend, the blended body (`robot.blendedBodyMotion`)
const DeviceBodies = struct {
    source: Source,
    /// The world, for a world's bodies.
    world: u32 = 0,
    /// The reference, for a reference's.
    reference: DeviceReference = .{ .rows = .{ .row = 0, .next_row = 0 } },

    const Source = enum { world, reference };

    /// One of the reference's five vectors for `body` (`DeviceReference.vector`).
    fn referenceVector(
        bodies: DeviceBodies,
        body: usize,
        kind: robot.ReferenceVectorKind,
    ) Vec {
        return bodies.reference.vector(@intCast(body), kind);
    }

    pub fn count(bodies: DeviceBodies) usize {
        _ = bodies;
        return params.counts.body_count;
    }

    pub fn position(bodies: DeviceBodies, body: usize) Vec {
        if (bodies.source == .reference) {
            return bodies.referenceVector(body, .position);
        }
        return params.layout.world_f.body_positions.loadVec(bodies.world, @intCast(body));
    }

    pub fn rotation(bodies: DeviceBodies, body: usize) robot.Quat {
        if (bodies.source == .reference) {
            return bodies.referenceVector(body, .rotation);
        }
        return params.layout.world_f.body_orientations.loadVec(bodies.world, @intCast(body));
    }

    pub fn velocity(bodies: DeviceBodies, body: usize) Vec {
        if (bodies.source == .reference) {
            return bodies.referenceVector(body, .velocity);
        }
        const state: WorldStateLayout = params.layout.world_f;
        const index: u32 = @intCast(body);
        const motion: robot.Motion = state.body_velocities.loadMotion(bodies.world, index);
        const root_of_body: u32 = params.layout.model_u.body_root.load(index);
        const origin: Vec = state.subtree_centres_of_mass.loadVec(bodies.world, root_of_body);
        return robot.motionPointVelocity(motion, origin, bodies.position(body));
    }

    pub fn angular(bodies: DeviceBodies, body: usize) Vec {
        if (bodies.source == .reference) {
            return bodies.referenceVector(body, .angular);
        }
        return params.layout.world_f.body_velocities.loadMotion(bodies.world, @intCast(body)).ang;
    }

    pub fn lowest(bodies: DeviceBodies, body: usize) f32 {
        if (bodies.source == .reference) {
            return bodies.referenceVector(body, .lowest)[0];
        }
        return params.layout.world_f.body_lowest_points.load(bodies.world, @intCast(body));
    }
};

/// THE ROOT TARGET of world `world` toward the reference at its goal (`goal`, `robot.root_target_size`): the
/// reference's root as the judgement reads it (`DeviceReference`) - placed, or blended - seen from the world's root
/// (`poseSeenFrom`).
fn rootTargetOfWorld(world: u32, goal: DeviceReference) [robot.root_target_size]f32 {
    const sim: DeviceBodies = .{ .source = .world, .world = world };
    const reference: DeviceBodies = .{ .source = .reference, .reference = goal };
    const root: usize = params.counts.root_body;
    const character_root: robot.Pose = .{ .pos = sim.position(root), .rot = sim.rotation(root) };
    const reference_root: robot.Pose = .{
        .pos = reference.position(root),
        .rot = reference.rotation(root),
    };
    return poseSeenFrom(character_root, reference_root);
}

/// THE POLICY's INPUTS for one world - SuperTrack's two feature vectors as the learner reads them
/// (`robot_track_resident.supertrackFeaturesInto`), the root target's slots between them:
///
///     [ goal | root target | state ]
///
/// the GOAL, the reference a decision ahead of the world's playhead (`Fleet.clockAhead`'s clock: held at the clip's
/// last frame, a blend stepped through), read from the clips' precomputed reference features; the ROOT TARGET, where
/// the goal's root is seen from the world's root (`rootTargetOfWorld`) - or zeros, with the root target off
/// (`StepOptions.root_target`);
/// then the STATE, the observation's first half - the simulated bodies in the root's frame. Each feature becomes
/// `(x - mean) / spread` with the normaliser's tables; the root target's numbers, metres and unit axes already, are
/// read as they are. Run after the observation program.
pub fn policy_inputs(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    if (params.counts.reference_feature_frames == 0) {
        return;
    }
    const constants: ModelConstantsLayout = params.layout.model_f;
    const state: WorldStateLayout = params.layout.world_f;
    const feature_count: u32 = @intCast(robot.localSize(params.counts.body_count));
    // The goal: the reference a decision ahead of the playhead, where the decision's physics will have brought it -
    // the clock of the record the decision's end writes, which the learner reads the goal back from.
    const goal: DeviceReference = worldReference(world, BlendedMoment.ahead.steps());
    writeReferenceFeatures(world, goal, .policy_goal);
    const root_target_size: u32 = @intCast(robot.root_target_size);
    const state_at: u32 = feature_count + root_target_size;
    var feature: u32 = 0;
    while (feature < feature_count) : (feature += 1) {
        const mean: f32 = constants.feature_means.load(feature);
        const spread: f32 = constants.feature_spreads.load(feature);
        const state_raw: f32 = state.observations.load(world, feature);
        state.policy_inputs.store(world, state_at + feature, (state_raw - mean) / spread);
    }
    const root_target_on: bool = params.options.root_target == .enabled;
    const no_target: [robot.root_target_size]f32 = @splat(0);
    const target: [robot.root_target_size]f32 = if (root_target_on) rootTargetOfWorld(world, goal) else no_target;
    var slot: u32 = 0;
    while (slot < root_target_size) : (slot += 1) {
        state.policy_inputs.store(world, feature_count + slot, target[slot]);
    }
}

/// The copy table's entry for a world copied from no other (`copy_source`): zero, what a fresh arena holds.
pub const no_copy_source: u32 = 0;

/// The copy table's entry for a world made a copy of `source`: its index plus one, so that zero stays "none".
pub fn copySourceEntry(source: u32) u32 {
    return source + 1;
}

/// Whether world `world` is a copy of another, by its entry in the copy table (`copy_source`).
fn isCopy(world: u32) bool {
    const entry: u32 = params.layout.world_u.copy_source.load(world, 0);
    return entry != no_copy_source;
}

/// The world `world` is a copy of, for a world that is one (`isCopy`): its entry in the copy table, less one.
fn copySourceOf(world: u32) u32 {
    const entry: u32 = params.layout.world_u.copy_source.load(world, 0);
    const source: u32 = entry - 1;
    return source;
}

/// One world's block of one array copied over another world's, number by number - the whole block, its padding
/// with it, so nothing of the source is left out however the array's items are shaped.
fn copyWorldBlock(
    comptime arena: Arena,
    array_offset: u32,
    array_stride: u32,
    source: u32,
    destination: u32,
) void {
    const source_first: u32 = array_offset + source * array_stride;
    const destination_first: u32 = array_offset + destination * array_stride;
    var number: u32 = 0;
    while (number < array_stride) : (number += 1) {
        const value: ArenaElement(arena) = loadNumber(arena, source_first + number);
        storeNumber(arena, destination_first + number, value);
    }
}

/// WHETHER A WORLD IS A CANDIDATE: a copy of a planning world (`copy_world_state`), run ahead of it to see where an
/// action would lead, its copy table still naming that world. A candidate lives by the same physics and is judged
/// as any world is - its losses and rewards are what its planner scores - but it is no episode of its own: no reset
/// restarts it when it loses its reference, and no push reaches it. Its records are packed as any world's; a
/// trainer keeps them only from its lookaheads, in a ring of their own. It stays a candidate until the host clears
/// its entry in the copy table (`Sim.copyWorlds`). Candidates are the FIRST worlds of the batch, the planning
/// characters after them: a lookahead then steps the candidates alone by lowering the batch's world count to theirs
/// (`Sim.stepCandidatesAhead`).
fn isCandidate(world: u32) bool {
    return isCopy(world);
}

/// A WORLD MADE A COPY OF ANOTHER, one invocation per world: every world whose `copy_source` names a world takes
/// that world's whole state - every array of the world's numbers and of its integers, as the layouts list them:
/// coordinates, velocities, the applied and chosen actions, the warm start, the clip and frame, the episode's
/// counters and flags. The arrays are walked at compile time from the layouts' fields, so an array added to a
/// layout is copied without being named here. Only the copy table itself is not copied. From then on the copy
/// steps exactly as its source would: the physics reads nothing but this state. Its random draws are its own,
/// keyed by its world's index. A world copied from must not be a copy in the same run - the table is checked by
/// the host (`Sim.copyWorlds`).
pub fn copy_world_state(invocation: u32) void {
    const destination: u32 = worldOf(invocation);
    if (destination >= params.counts.world_count) {
        return;
    }
    const integers: WorldIntegersLayout = params.layout.world_u;
    if (!isCopy(destination)) {
        return;
    }
    const source: u32 = copySourceOf(destination);
    const numbers: WorldStateLayout = params.layout.world_f;
    inline for (@typeInfo(WorldStateLayout).@"struct".field_names) |field_name| {
        const array: @FieldType(WorldStateLayout, field_name) = @field(numbers, field_name);
        copyWorldBlock(.world_f, array.offset, array.stride, source, destination);
    }
    inline for (@typeInfo(WorldIntegersLayout).@"struct".field_names) |field_name| {
        const is_copy_table: bool = comptime eql(u8, field_name, "copy_source");
        if (!is_copy_table) {
            const array: @FieldType(WorldIntegersLayout, field_name) = @field(integers, field_name);
            copyWorldBlock(.world_u, array.offset, array.stride, source, destination);
        }
    }
}

/// The return's potential as the step's options hold it (`robot.ReturnPotential`).
fn returnPotentialOf(options: StepOptions) robot.ReturnPotential {
    const potential: robot.ReturnPotential = .{
        .reward_per_decision = options.potential_reward_per_decision,
        .rise_seconds = options.potential_rise_seconds,
        .rise_height = options.potential_rise_height,
        .walk_speed = options.potential_walk_speed,
        .turn_rate = options.potential_turn_rate,
        .near_distance = options.potential_near_distance,
        .far_distance = options.potential_far_distance,
    };
    return potential;
}

/// World `world`'s gap from home at its last decision's end (`judge_tracking`), number by number.
fn loadReturnGap(world: u32) robot.ReturnGap {
    const state: WorldStateLayout = params.layout.world_f;
    var gap: robot.ReturnGap = undefined;
    inline for (@typeInfo(robot.ReturnGap).@"struct".field_names, 0..) |field_name, number| {
        @field(gap, field_name) = state.return_gaps.load(world, number);
    }
    return gap;
}

/// WORLD `world`'s RETURN POTENTIAL NOW (`robot.ReturnPotential.of`): of its gap from home at its last decision's end,
/// at the plans' discount - the policy's own - and the decision's length.
fn worldReturnPotential(world: u32) f32 {
    const potential: robot.ReturnPotential = returnPotentialOf(params.options);
    const gap_from_home: robot.ReturnGap = loadReturnGap(world);
    const discount: f32 = params.options.plan_discount;
    const decision_seconds: f32 = params.options.decision_seconds;
    return potential.of(gap_from_home, discount, decision_seconds);
}

/// A CANDIDATE's SCORE BEGUN, one invocation per world, before a lookahead: its score zero, its next reward's
/// discount one, not yet lost, and its potential the one it starts the lookahead at - its character's, copied with
/// the rest of its world, from the gap its character's last decision left. Worlds that are no candidates are left
/// alone.
pub fn begin_candidate_scores(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    if (!isCandidate(world)) {
        return;
    }
    const start_potential: f32 = worldReturnPotential(world);
    params.layout.world_f.candidate_scores.store(world, 0, 0);
    params.layout.world_f.candidate_discount_powers.store(world, 0, 1);
    params.layout.world_f.candidate_potentials.store(world, 0, start_potential);
    params.layout.world_u.candidate_lost.store(world, 0, 0);
}

/// A CANDIDATE's DECISION SCORED, one invocation per world, after each decision of a lookahead: the decision's
/// SuperMimic reward - what the policy itself is trained on (`judge_rewards`) - added at its discount, the discount
/// carried on to the next decision. If the decision lost the candidate its reference, the loss's cost is taken at the
/// same discount (a loss later in the lookahead costs less), and from then on the candidate scores nothing: a body
/// that has fallen keeps being judged, but what it earns after the fall is no part of the plan.
///
/// SHAPED BY THE RETURN's POTENTIAL (`robot.ReturnPotential`, Ng, Harada and Russell 1999): each decision adds the
/// potential it ends at, discounted once more, less the potential it began at - F = gamma Phi(s') - Phi(s) - so that
/// over the lookahead the shaping telescopes to its two ends:
///
///     score  =  sum over d before the loss of  gamma^d (r_d + gamma Phi(s_{d+1}) - Phi(s_d))   -   gamma^loss cost
///            =  sum of gamma^d r_d  +  gamma^H Phi(s_H)  -  Phi(s_0)                           (no loss)
///
/// Far from the reference every reward term is saturated, and two candidates that both lie on the floor score
/// alike whatever they did; the potential - the reward forgone over the time the way back still takes - tells the
/// one that rose, turned toward where home is or got nearer from the one that did not. Phi(s_0) is the same for every
/// candidate of a planner, so it changes no ranking; and near the reference, where the reward says everything, the
/// potential is near zero. On the reference's terms the best policy is unchanged: shaping of this form adds the same
/// amount to every path between two states.
pub fn score_candidates(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    if (!isCandidate(world)) {
        return;
    }
    const state: WorldStateLayout = params.layout.world_f;
    const counters: WorldIntegersLayout = params.layout.world_u;
    const lost_before: bool = counters.candidate_lost.load(world, 0) != 0;
    if (lost_before) {
        return;
    }
    const discount_power: f32 = state.candidate_discount_powers.load(world, 0);
    const reward: f32 = state.super_mimic_rewards.load(world, 0);
    const score_before: f32 = state.candidate_scores.load(world, 0);
    const flags: u32 = counters.episode_flags.load(world, 0);
    const lost_now: bool = flags & episodeFlagBit(.lost) != 0;
    const loss_cost: f32 = if (lost_now) params.options.plan_loss_cost else 0;
    const discount: f32 = params.options.plan_discount;
    const potential_before: f32 = state.candidate_potentials.load(world, 0);
    const potential_now: f32 = worldReturnPotential(world);
    const shaping: f32 = discount * potential_now - potential_before;
    const score_after: f32 = score_before + discount_power * (reward + shaping - loss_cost);
    state.candidate_scores.store(world, 0, score_after);
    state.candidate_discount_powers.store(world, 0, discount_power * discount);
    state.candidate_potentials.store(world, 0, potential_now);
    if (lost_now) {
        counters.candidate_lost.store(world, 0, 1);
    }
}

/// WHERE A PLAN's DECISION FALLS AMONG ITS KNOTS. A plan is `plan_knot_count` knots of the whole action's numbers (the
/// joints', then the limbs' stiffnesses), in the world's `plan_knots`, spread evenly over the plan's horizon H; the
/// plan at decision d lies on the straight line between the two knots around knot position d (K - 1) / H:
///
///     knots      k0 ---------------- k1 ---------------- k2           K = 3, H = 8
///     decision   0    1    2    3    4    5    6    7    8
///     d = 6      position 6 x 2 / 8 = 1.5   ->   halfway from k1 to k2: lower knot 1, share of the upper 0.5
///
/// Past the horizon the last knot is held. A plan has two knots at least (`Counts.plan_knot_count`), so the last
/// segment's start is the lower knot at the very end.
const PlanPoint = struct {
    lower_knot: u32,
    share_of_upper: f32,
};

fn planPointAt(plan_decision: f32) PlanPoint {
    const knot_count: u32 = params.counts.plan_knot_count;
    const last_knot: f32 = @floatFromInt(knot_count - 1);
    const horizon: f32 = @floatFromInt(params.counts.plan_horizon);
    const knot_position: f32 = plan_decision * last_knot / horizon;
    const clamped_position: f32 = clamp(knot_position, 0, last_knot);
    const knot_at_or_before: u32 = @trunc(clamped_position);
    const lower_knot: u32 = @min(knot_at_or_before, knot_count - 2);
    const share_of_upper: f32 = clamped_position - _f32(lower_knot);
    return .{ .lower_knot = lower_knot, .share_of_upper = share_of_upper };
}

/// A world's plan at `point`, its number `number`: the straight line between the two knots around it.
fn planNumberAt(world: u32, point: PlanPoint, number: u32) f32 {
    const state: WorldStateLayout = params.layout.world_f;
    const action_count: u32 = params.counts.action_count;
    const at_lower: f32 = state.plan_knots.load(world, point.lower_knot * action_count + number);
    const at_upper: f32 = state.plan_knots.load(world, (point.lower_knot + 1) * action_count + number);
    return at_lower + point.share_of_upper * (at_upper - at_lower);
}

/// Whether each decision is kept without its exploration's noise beside what was taken (`clean_chosen_actions`,
/// `clean_actions`, `clean_pose_commands`): where the records carry pose commands, for a pose student's labels
/// (`Counts.record_pose_command_numbers`). A run without a student keeps none, and does none of the work.
fn recordsCleanDecisions() bool {
    return params.counts.record_pose_command_numbers > 0;
}

/// Whether each decision's choice is kept before its exploration's noise (`clean_chosen_actions`): where the records
/// keep clean decisions (`recordsCleanDecisions`), and where a decision record is kept - the simulator's gradient takes
/// its targets from the policy alone (`keep_decision_choice`). The rest of a clean decision - its clean action, its
/// clean aim - is the pose records' alone.
fn keepsCleanChoice() bool {
    return recordsCleanDecisions() or params.counts.recorded_decision_count > 0;
}

/// A WHOLE-ACTION PLAN's ACTION at decision `plan_decision` (`robot.PlanForm.whole_actions`), written into `actions` -
/// where the physics' servo reads its target - over what the decision gave. A plan's action carries no exploration:
/// where the records keep the decision without its noise (`recordsCleanDecisions`), the plan's action is that too -
/// the choice and the action it was given as (`clean_chosen_actions`, `clean_actions`), the plan having passed no
/// filter.
fn storePlanAction(world: u32, plan_decision: f32) void {
    const state: WorldStateLayout = params.layout.world_f;
    const point: PlanPoint = planPointAt(plan_decision);
    const keeps_clean: bool = recordsCleanDecisions();
    var number: u32 = 0;
    while (number < params.counts.action_count) : (number += 1) {
        const action: f32 = planNumberAt(world, point, number);
        state.actions.store(world, number, action);
        if (keeps_clean) {
            state.clean_chosen_actions.store(world, number, action);
            state.clean_actions.store(world, number, action);
        }
    }
}

/// A PLAN AROUND THE POLICY at decision `plan_decision` (`robot.PlanForm.offsets_around_policy`): its offset added to
/// the policy's choice (`chosen_actions`), before the action is given - so the action filter blends the choice and
/// its offset together, as it blends any choice. The offset is kept too (`plan_offsets`), for the flow to learn.
fn addPlanOffset(world: u32, plan_decision: f32) void {
    const state: WorldStateLayout = params.layout.world_f;
    const point: PlanPoint = planPointAt(plan_decision);
    var number: u32 = 0;
    while (number < params.counts.action_count) : (number += 1) {
        const offset: f32 = planNumberAt(world, point, number);
        state.plan_offsets.store(world, number, offset);
        const chosen: f32 = state.chosen_actions.load(world, number);
        const chosen_with_offset: f32 = chosen + offset;
        state.chosen_actions.store(world, number, chosen_with_offset);
    }
}

/// Whether a world follows its plan at the plan's decision `params.options.plan_decision`, by its `plan_following`
/// (`PlanFollowing`): at every decision, or at its replan's own alone (decision 0), or never.
fn followsByItsFollowing(world: u32) bool {
    const following: u32 = params.layout.world_u.plan_following.load(world, 0);
    const is_replan_decision: bool = params.options.plan_decision == 0;
    return followsPlanAt(following, is_replan_decision);
}

/// Whether a world follows its plan now: a candidate always (a lookahead follows its whole plan; the following it
/// copied from its planner does not decide for it), any other world by its following.
fn followsPlanNow(world: u32) bool {
    return isCandidate(world) or followsByItsFollowing(world);
}

/// Whether a world acts on a plan around the policy at this decision: the plans are offsets around it
/// (`robot.PlanForm.offsets_around_policy`) and the world follows its plan now.
fn followsPlanAroundPolicyNow(world: u32) bool {
    const around_policy: bool = params.options.plan_form == .offsets_around_policy;
    if (!around_policy) {
        return false;
    }
    return followsPlanNow(world);
}

/// A WORLD's PLAN AT THIS DECISION, one invocation per world, before the physics: its plan at
/// `params.options.plan_decision` - the decisions since its plan began - in the plans' form (`robot.PlanForm`).
/// Which worlds follow:
///
///     a candidate         always: its plan is what its lookahead runs, to be scored (`Sim.stepCandidatesAhead`)
///     a planner           by its following (`PlanFollowing`): at every decision, at its replan's own alone, or never
///     any other world     never: its following is `none`
///
/// WHOLE ACTIONS: run after the decision's action is given; the plan's action replaces `actions` whole - the decision
/// filter's blend of the policy's choice is not applied to it (`storePlanAction`). AROUND THE POLICY: run after the
/// policy has chosen and before the action is given; the plan's offset is added to the choice (`addPlanOffset`), and
/// the giving that follows filters it, without exploration (`explore_actions`). Either way a planner that follows its
/// plan takes, decision by decision, the actions its winning candidate was scored with, from the same state.
pub fn follow_plans(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    if (!followsPlanNow(world)) {
        return;
    }
    const plan_decision: f32 = params.options.plan_decision;
    const around_policy: bool = params.options.plan_form == .offsets_around_policy;
    if (around_policy) {
        addPlanOffset(world, plan_decision);
        return;
    }
    storePlanAction(world, plan_decision);
}

/// EACH BODY's LOWEST POINT, one invocation per world and body, at a decision's end - `robot.bodyLowestPoints`: the
/// lowest of its geoms' lowest points, each geom placed on its body as robot.zig places it (`geomLowestPoint`) and
/// measured by robot.zig's own functions for its shape. The world, and a body with no geom, keep
/// `robot.no_shape_height`. (The device takes no hulls, as its floor contacts take none.)
pub fn body_lowest_points(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.body_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const body: u32 = handled.element;
    const state: WorldStateLayout = params.layout.world_f;
    const tables: ModelTablesLayout = params.layout.model_u;
    const constants: ModelConstantsLayout = params.layout.model_f;
    var lowest: f32 = robot.no_shape_height;
    if (body != 0) {
        const body_position: Vec = state.body_positions.loadVec(world, body);
        const body_orientation: Vec = state.body_orientations.loadVec(world, body);
        var geom: u32 = 0;
        while (geom < params.counts.geom_count) : (geom += 1) {
            if (tables.geom_body.load(geom) != body) {
                continue;
            }
            const rotation: Vec = qmul(body_orientation, constants.geom_local_rotation.loadVec(geom));
            const center: Vec = body_position + rotate(body_orientation, constants.geom_local_position.loadVec(geom));
            const size: Vec = constants.geom_size.loadVec(geom);
            const geom_type: GeomType = typeOfGeom(geom);
            const geom_lowest: f32 = switch (geom_type) {
                .sphere => robot.sphereLowestPoint(center, size[0]),
                .capsule, .cylinder => robot.segmentLowestPoint(center, rotation, size[0], size[1]),
                .box => robot.boxLowestPoint(center, rotation, size),
                // robot.zig makes no plane, height field or ellipsoid; a hull - MuJoCo's mesh - has no points packed
                // on the device, which leaves it out, as its floor contacts leave it out.
                .plane, .height_field, .ellipsoid, .mesh => robot.no_shape_height,
            };
            lowest = @min(lowest, geom_lowest);
        }
    }
    state.body_lowest_points.store(world, body, lowest);
}

/// EACH WORLD's TRACKING ERROR, one invocation per world, at a decision's end - what the CPU fleet's `step` measures
/// after its physics (`trackingErrorWithHead`): the world against the reference at its clip frame (held at the
/// clip's last), by robot.zig's own `trackingErrorOver` over the device's storages. Its terms into `tracking_errors`.
///
/// AND ITS ERROR FROM HOME, into `home_tracking_errors` - the error the episode's rule is judged on: for a world on a
/// way, against the reference it left (`homeReference`); for any other, the same error again. AND ITS GAP FROM HOME
/// (`robot.returnGapOf`), into `return_gaps`: the floor between its root and home's, the bearing and the heading it
/// has left to turn, the height its head has left to gain - what the return's potential is made of
/// (`robot.ReturnPotential`). The head's height is the root's for a robot judged without a head.
pub fn judge_tracking(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    // A simulator given no reference tables judges nothing.
    if (params.counts.reference_feature_frames == 0) {
        return;
    }
    const sim: DeviceBodies = .{ .source = .world, .world = world };
    const reference: DeviceBodies = .{ .source = .reference, .reference = worldReference(world, 0) };
    const head_body: u32 = params.options.head_body;
    const head: ?usize = if (head_body == no_head_body) null else head_body;
    const root: usize = params.counts.root_body;
    // SuperMimic's tilt along the root's up axis, from its rest rotation, as the fleet reads it (`robot.rootUpAxis`).
    const root_rest: robot.Quat = params.layout.model_f.body_rest_rotation.loadVec(params.counts.root_body);
    const root_up: Vec = robot.rootUpAxis(root_rest);
    const err: robot.TrackingError = robot.trackingErrorOver(DeviceBodies, sim, reference, root, head, root_up);
    const errors: WorldArray(.world_f, .tracking_error_terms) = params.layout.world_f.tracking_errors;
    inline for (@typeInfo(robot.TrackingError).@"struct".field_names, 0..) |field_name, term| {
        errors.store(world, term, @field(err, field_name));
    }
    // HOME: the reference itself for a world on no way; for one on a way, the reference it left, where home stands -
    // the error the episode's rule is judged on, and the bodies the gap is measured to.
    const follows_way: bool = worldFollowsWay(world);
    const home: DeviceBodies = if (follows_way)
        .{ .source = .reference, .reference = homeReference(world) }
    else
        reference;
    const err_from_home: robot.TrackingError = if (follows_way)
        robot.trackingErrorOver(DeviceBodies, sim, home, root, head, root_up)
    else
        err;
    const home_errors: WorldArray(.world_f, .tracking_error_terms) = params.layout.world_f.home_tracking_errors;
    inline for (@typeInfo(robot.TrackingError).@"struct".field_names, 0..) |field_name, term| {
        home_errors.store(world, term, @field(err_from_home, field_name));
    }
    const head_or_root: usize = head orelse root;
    const character_root: robot.Pose = .{ .pos = sim.position(root), .rot = sim.rotation(root) };
    const home_root: robot.Pose = .{ .pos = home.position(root), .rot = home.rotation(root) };
    const character_head_height: f32 = sim.position(head_or_root)[2];
    const home_head_height: f32 = home.position(head_or_root)[2];
    const root_facing: Vec = params.options.rootFacing();
    const gap_from_home: robot.ReturnGap = robot.returnGapOf(
        character_root,
        character_head_height,
        home_root,
        home_head_height,
        root_facing,
    );
    const gaps: WorldArray(.world_f, .return_gap_terms) = params.layout.world_f.return_gaps;
    inline for (@typeInfo(robot.ReturnGap).@"struct".field_names, 0..) |field_name, number| {
        gaps.store(world, number, @field(gap_from_home, field_name));
    }
}

/// The judgement's weights as `writeJudgementWeights` wrote them, read on the device.
fn loadJudgementWeights() JudgementWeights {
    const table: ModelTable(.model_f, .judgement_numbers) = params.layout.model_f.judgement_weights;
    var reward_weights: robot.RewardWeights = .{};
    inline for (@typeInfo(robot.RewardWeights).@"struct".field_names, 0..) |field_name, index| {
        @field(reward_weights, field_name) = table.load(@intCast(index));
    }
    const scales_at: u32 = f32FieldCount(robot.RewardWeights);
    var scales: robot.SuperMimicScales = .{};
    inline for (@typeInfo(robot.SuperMimicScales).@"struct".field_names, 0..) |field_name, index| {
        @field(scales, field_name) = table.load(scales_at + _u32(index));
    }
    const termination_at: u32 = scales_at + f32FieldCount(robot.SuperMimicScales);
    var termination: robot.Termination = .{};
    const termination_info = @typeInfo(robot.Termination).@"struct";
    comptime var limit: u32 = 0;
    inline for (termination_info.field_names, termination_info.field_types) |field_name, field_type| {
        if (field_type == f32) {
            @field(termination, field_name) = table.load(termination_at + limit);
            limit += 1;
        }
    }
    const weights: JudgementWeights = .{
        .reward_weights = reward_weights,
        .scales = scales,
        .termination = termination,
    };
    return weights;
}

/// THE NUMBERS THAT ARE THE ACTION (the fleet's `actionWidth`): the joints' offsets, then each limb's stiffness only
/// with the task's limb stiffness on. Every world keeps room for the limbs' numbers either way (`counts.action_count`);
/// what acts on the action or judges it - the exploration, the action rate - reads only these, so a number that is not
/// part of the action can neither be explored nor priced.
fn actionWidth() u32 {
    const offset_count: u32 = params.counts.action_count - params.counts.limb_count;
    const limbs_act: bool = params.options.limb_stiffness == .enabled;
    return if (limbs_act) params.counts.action_count else offset_count;
}

/// EACH WORLD's REWARDS, one invocation per world, after its tracking error - what the CPU fleet's `step` earns after
/// its physics: the tracker's reward (`robot.reward` of the tracking error `judge_tracking` stored) and SuperMimic's
/// tracking reward (`robot.superMimicTrackingOver` over the same storages) - their weights from `judgement_weights`.
/// With them, the termination rule's verdict on the error and how far toward it the world is (`robot.lossFraction`),
/// the decision before's kept beside it.
pub fn judge_rewards(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    if (params.counts.reference_feature_frames == 0) {
        return;
    }
    const state: WorldStateLayout = params.layout.world_f;
    var err: robot.TrackingError = undefined;
    inline for (@typeInfo(robot.TrackingError).@"struct".field_names, 0..) |field_name, term| {
        @field(err, field_name) = state.tracking_errors.load(world, term);
    }
    const judgement_weights: JudgementWeights = loadJudgementWeights();
    state.rewards.store(world, 0, robot.reward(err, judgement_weights.reward_weights));
    // The termination rule's verdict and how far toward it the world is are HOME's (`home_tracking_errors`): a world
    // on a way has its reference back only within the limits of home, whatever its rewards for following the way.
    var err_from_home: robot.TrackingError = undefined;
    inline for (@typeInfo(robot.TrackingError).@"struct".field_names, 0..) |field_name, term| {
        @field(err_from_home, field_name) = state.home_tracking_errors.load(world, term);
    }
    // The termination rule's verdict on this error, before the episode's grace and aftermath weigh it.
    const rule_fires: bool = robot.terminated(err_from_home, judgement_weights.termination);
    state.termination_rule.store(world, 0, if (rule_fires) 1.0 else 0.0);
    // How far toward the rule firing, now and at the decision before.
    const fraction_before: f32 = state.loss_fraction.load(world, 0);
    state.previous_loss_fraction.store(world, 0, fraction_before);
    state.loss_fraction.store(world, 0, robot.lossFraction(err_from_home, judgement_weights.termination));
    // SuperMimic's, the world against the same reference the tracking error read.
    const sim: DeviceBodies = .{ .source = .world, .world = world };
    const reference: DeviceBodies = .{ .source = .reference, .reference = worldReference(world, 0) };
    const scales: robot.SuperMimicScales = judgement_weights.scales;
    const root: usize = params.counts.root_body;
    const tracking: robot.SuperMimicTracking = robot.superMimicTrackingOver(DeviceBodies, sim, reference, root, scales);
    state.super_mimic_tracking.store(world, 0, tracking.total);
    state.trouble_errors.store(world, 0, tracking.body_position_error);
    // SuperMimic's penalties, as the fleet's `superMimicReward` adds them. The action rate: each number's change since
    // the previous decision, squared and summed in order; this decision's action then the previous - over the numbers
    // that are the action (`actionWidth`), as the fleet's action holds them.
    var action_rate: f32 = 0;
    const width: u32 = actionWidth();
    var number: u32 = 0;
    while (number < width) : (number += 1) {
        const now: f32 = state.actions.load(world, number);
        const before: f32 = state.previous_actions.load(world, number);
        action_rate += robot.actionChangeSquared(now, before);
        state.previous_actions.store(world, number, now);
    }
    // The joints past their limits, in joint order: a boxed ball by its box, a ranged hinge or slide by its soft band.
    const joint_tables: ModelTablesLayout = params.layout.model_u;
    const model_constants: ModelConstantsLayout = params.layout.model_f;
    const boxes: ModelTable(.model_f, .joint_box_numbers) = model_constants.ball_boxes;
    var joint_excess: f32 = 0;
    var joint: u32 = 0;
    while (joint < params.counts.joint_count) : (joint += 1) {
        // The joint's type from its packed word (`jointTypeOf` reads the word, not the joint's index).
        const joint_type: robot.JointType = typeOfJoint(joint);
        const first: u32 = joint_tables.joint_first_coordinate.load(joint);
        const positions: WorldArray(.world_f, .coordinates) = state.joint_positions;
        const coordinates: robot.JointCoordinates = loadJointCoordinates(positions, world, joint_type, first);
        if (isBoxedBall(boxes, joint, joint_type)) {
            const box: robot.RotationBox = loadBallBox(boxes, joint);
            joint_excess += robot.ballBoxExcess(coordinates.ballOrientation(), box);
            continue;
        }
        if (joint_tables.jnt_limited.load(joint) == 0) {
            continue;
        }
        const range: [2]f32 = model_constants.joint_range.loadPair(joint);
        joint_excess += robot.jointLimitExcess(coordinates, joint_type, range, scales.soft_limit_share);
    }
    // The effort's cost through the decision (`robot.effortCost`).
    const sums: robot.EffortSums = .{
        .energy = state.effort_energy.load(world, 0),
        .torque_squares = state.effort_torque_squares.load(world, 0),
    };
    const actuated: f32 = @floatFromInt(params.counts.dof_count - servoRootDofCount());
    const physics_steps: f32 = @floatFromInt(params.options.decision_physics_steps);
    const mass: f32 = model_constants.character_mass.load(0);
    const effort_cost: f32 = robot.effortCost(sums, scales, actuated, physics_steps, mass);
    const action_cost: f32 = scales.action_rate_weight * action_rate;
    const penalties: f32 = action_cost + scales.joint_limit_weight * joint_excess + effort_cost;
    const super_mimic_reward: f32 = tracking.total + penalties;
    state.super_mimic_rewards.store(world, 0, super_mimic_reward);
    // The curriculum's episode return: this decision's reward, discounted from the episode's start (the fleet's step).
    if (params.options.curriculum == .enabled) {
        const power: f32 = state.episode_discount_powers.load(world, 0);
        const discounted: f32 = state.episode_discounted_returns.load(world, 0);
        state.episode_discounted_returns.store(world, 0, discounted + power * super_mimic_reward);
        state.episode_discount_powers.store(world, 0, power * params.options.curriculum_discount);
        const reward_sum: f32 = state.episode_reward_sums.load(world, 0);
        state.episode_reward_sums.store(world, 0, reward_sum + super_mimic_reward);
        const decisions: u32 = params.layout.world_u.episode_decisions.load(world, 0);
        params.layout.world_u.episode_decisions.store(world, 0, decisions + 1);
    }
}

/// THE CURRICULUM's ROUND ON THE DEVICE, one invocation a decision, after its judgement and before its resets - what
/// the CPU fleet does between an episode's end and the starts that follow (robot_track's `Fleet.step` and
/// `restartEnded`), in the fleet's own order:
///
///     1  every episode the decision ended, folded into its start bin's return (`robot.startBinReturnAfter`) - the
///        worlds walked in their order, because two episodes that end in one bin are folded one after the other, and
///        the bin's average depends on which comes first - and counted in the bin it ended in (`robot.binOfFrame`)
///     2  if any ended: every bin's failure rate kept and moved toward its share of the decision's failures
///        (`robot.startBinFailureAfter`), the counts cleared; each clip's softmax over its bins' returns, folded into
///        the bins' long-run weights (`robot.startBinExponent`, `robot.startBinHistoryAfter`)
///     3  and each clip's mixture as running sums (`robot.startBinProbability`, the failures' weights by
///        `robot.failureWeightOf`), which the resets that follow draw their starts against (`begin_reset`)
///
/// A decision that ended no episode changes nothing: the fleet refreshes its bins only for a round with a start, and
/// the long-run weights are folded once a round. ONE INVOCATION (`Invocations.once`), not one a world: the folds are
/// a sequence, and the worlds' flags and the bins are a few thousand numbers. A candidate is no episode of its own
/// (`isCandidate`). The bins live on the device (`HostWindowLayout`): nothing is read back and nothing uploaded.
pub fn curriculum_round(invocation: u32) void {
    if (invocation != 0) {
        return;
    }
    const options: StepOptions = params.options;
    const bin_total: u32 = params.counts.curriculum_bin_total;
    const has_curriculum: bool = options.curriculum == .enabled and bin_total > 0;
    if (!has_curriculum) {
        return;
    }
    const counters: WorldIntegersLayout = params.layout.world_u;
    const episode_sums: WorldStateLayout = params.layout.world_f;
    const bins: HostWindowLayout = params.layout.io;
    const tables: ModelTablesLayout = params.layout.model_u;
    const rule: robot.StartCurriculumRule = options.curriculumRule();
    // 1  The ended episodes into their start bins, in world order, each counted where it ended.
    var ended_count: u32 = 0;
    var world: u32 = params.counts.first_world;
    while (world < params.counts.world_count) : (world += 1) {
        if (isCandidate(world)) {
            continue;
        }
        const flags: u32 = counters.episode_flags.load(world, 0);
        const finished: bool = flags & episodeFlagBit(.finished) != 0;
        if (!finished) {
            continue;
        }
        const capped: bool = flags & episodeFlagBit(.capped) != 0;
        const ended_at_a_loss: bool = flags & episodeFlagBit(.ends_at_loss) != 0;
        const in_aftermath: bool = flags & episodeFlagBit(.in_aftermath) != 0;
        const ended: robot.EndedEpisode = .{
            .start_bin = counters.start_bins.load(world, 0),
            .discounted_return = episode_sums.episode_discounted_returns.load(world, 0),
            .reward_sum = episode_sums.episode_reward_sums.load(world, 0),
            .decisions = counters.episode_decisions.load(world, 0),
            .ended_by_failure = robot.episodeEndedByFailure(capped, ended_at_a_loss, in_aftermath),
        };
        const bin_return: f32 = bins.bin_returns.load(ended.start_bin);
        const folded_return: f32 = robot.startBinReturnAfter(rule, options.curriculum_discount, bin_return, ended);
        bins.bin_returns.store(ended.start_bin, folded_return);
        // The bin it ended in: its home's clip's, at home's last frame - the moment it was judged against, not a
        // way's (the fleet's `countEndingInBin`).
        const ended_home: HomeMoment = homeMomentOf(world);
        const ended_clip: u32 = ended_home.clip;
        const ended_frame: u32 = if (worldFollowsWay(world))
            ended_home.frame()
        else
            counters.world_frame.load(world, 0);
        const clip_bin_frames: u32 = tables.clip_bin_frames.load(ended_clip);
        const clip_bin_count: u32 = tables.clip_bin_count.load(ended_clip);
        const bin_in_clip: u32 = robot.binOfFrame(ended_frame, clip_bin_frames, clip_bin_count);
        const ended_bin: u32 = tables.clip_first_bin.load(ended_clip) + bin_in_clip;
        bins.bin_ended_counts.store(ended_bin, bins.bin_ended_counts.load(ended_bin) + 1);
        if (ended.ended_by_failure) {
            bins.bin_failed_counts.store(ended_bin, bins.bin_failed_counts.load(ended_bin) + 1);
        }
        ended_count += 1;
    }
    if (ended_count == 0) {
        return;
    }
    // 2  Every bin's failure rate kept, then moved toward its share of this decision's failures; the counts cleared.
    var rate_bin: u32 = 0;
    while (rate_bin < bin_total) : (rate_bin += 1) {
        const kept_rate: f32 = bins.bin_failure_rates.load(rate_bin) * rule.failure_keep;
        const failed: f32 = bins.bin_failed_counts.load(rate_bin);
        const ended_here: f32 = bins.bin_ended_counts.load(rate_bin);
        bins.bin_failure_rates.store(rate_bin, robot.startBinFailureAfter(rule, kept_rate, failed, ended_here));
        bins.bin_failed_counts.store(rate_bin, 0);
        bins.bin_ended_counts.store(rate_bin, 0);
    }
    // 2 and 3  Each clip's bins refreshed, in robot.zig's order of operations (`startBinSoftmax`,
    // `foldStartBinHistory`, `startBinMixture`): a pass over the clip's bins for each.
    const return_scale: f32 = options.curriculum_return_scale;
    var clip: u32 = 0;
    while (clip < params.counts.clip_count) : (clip += 1) {
        const first_bin: u32 = tables.clip_first_bin.load(clip);
        const bin_count: u32 = tables.clip_bin_count.load(clip);
        // The largest exponent, searched from below any a return gives (`startBinSoftmax`'s own start).
        var largest: f32 = -1.0e30;
        var bin: u32 = 0;
        while (bin < bin_count) : (bin += 1) {
            const bin_return: f32 = bins.bin_returns.load(first_bin + bin);
            largest = @max(largest, robot.startBinExponent(rule, bin_return, return_scale));
        }
        // Each bin's exponential, the largest exponent subtracted so none overflows, and their sum.
        var exponent_sum: f32 = 0;
        bin = 0;
        while (bin < bin_count) : (bin += 1) {
            const bin_return: f32 = bins.bin_returns.load(first_bin + bin);
            const exponential: f32 = @exp(robot.startBinExponent(rule, bin_return, return_scale) - largest);
            bins.bin_softmax.store(first_bin + bin, exponential);
            exponent_sum += exponential;
        }
        // The softmax's shares, each folded into its bin's long-run weight, and the weights' sum.
        var long_run_sum: f32 = 0;
        bin = 0;
        while (bin < bin_count) : (bin += 1) {
            const share: f32 = bins.bin_softmax.load(first_bin + bin) / exponent_sum;
            bins.bin_softmax.store(first_bin + bin, share);
            const weight_before: f32 = bins.bin_history_weights.load(first_bin + bin);
            const weight: f32 = robot.startBinHistoryAfter(rule, weight_before, share);
            bins.bin_history_weights.store(first_bin + bin, weight);
            long_run_sum += weight;
        }
        // The clip's failure rates' sum, in order.
        var failure_sum: f32 = 0;
        bin = 0;
        while (bin < bin_count) : (bin += 1) {
            failure_sum += bins.bin_failure_rates.load(first_bin + bin);
        }
        // The mixture, summed in order: the sums a start's draw is read against.
        const bins_in_clip: f32 = _f32(bin_count);
        var running_sum: f32 = 0;
        bin = 0;
        while (bin < bin_count) : (bin += 1) {
            const share: f32 = bins.bin_softmax.load(first_bin + bin);
            const weight: f32 = bins.bin_history_weights.load(first_bin + bin);
            // The bin's weight by failures: the next bin's rate within the clip, the first bin's own too.
            const has_next_bin: bool = bin + 1 < bin_count;
            const next_bin_rate: f32 = if (has_next_bin) bins.bin_failure_rates.load(first_bin + bin + 1) else 0;
            const own_rate: f32 = bins.bin_failure_rates.load(first_bin + bin);
            const failure_weight: f32 = robot.failureWeightOf(next_bin_rate, own_rate, bin == 0);
            running_sum += robot.startBinProbability(
                rule,
                bins_in_clip,
                share,
                weight,
                long_run_sum,
                failure_weight,
                failure_sum,
            );
            bins.bin_running_sums.store(first_bin + bin, running_sum);
        }
    }
}

/// A START FRAME BY SUPERMIMIC's CURRICULUM - the fleet's `drawStartFrame`, line for line: a bin by one uniform draw
/// against the clip's running sums (the first bin whose sum exceeds it, else the last), then a frame uniform within the
/// bin by another, held inside the frames that leave a decision before the clip's end.
fn curriculumStartFrame(world: u32, episode: u32, clip: u32, last_start: u32) u32 {
    const options: StepOptions = params.options;
    const tables: ModelTablesLayout = params.layout.model_u;
    const first_bin: u32 = tables.clip_first_bin.load(clip);
    const bin_count: u32 = tables.clip_bin_count.load(clip);
    const bin_draw: f32 = robot.drawUniform(options.draw_seed, world, episode, .start_frame, 1);
    const sums: SharedArray(.io, .curriculum_bins) = params.layout.io.bin_running_sums;
    var bin: u32 = 0;
    const chosen: u32 = while (bin < bin_count) : (bin += 1) {
        if (bin_draw < sums.load(first_bin + bin)) {
            break bin;
        }
    } else bin_count - 1;
    const bin_frames: u32 = tables.clip_bin_frames.load(clip);
    const frame_count: u32 = tables.clip_frame_count.load(clip);
    const bin_first: u32 = chosen * bin_frames;
    const bin_end: u32 = @min(bin_first + bin_frames, frame_count);
    // The bin's frames within the clip, at least one - written out: SPIR-V has no saturating subtraction (`-|`).
    const frames_in_bin: u32 = if (bin_end > bin_first) bin_end - bin_first else 0;
    const bin_width: u32 = @max(frames_in_bin, 1);
    const within: u32 = robot.drawBelow(options.draw_seed, world, episode, .start_frame, 2, bin_width);
    return clamp(bin_first + within, 1, last_start);
}

/// A START's MOMENT: the clip and the frame its reference begins at.
const StartMoment = struct {
    clip: u32,
    frame: u32,
};

/// A NEW EPISODE's MOMENT, as the fleet's `restart` draws it at the episode's number: its clip by the run's assignment,
/// its frame uniform over the frames that leave a whole decision before the clip's end (the fleet's `lastStartFrame`)
/// or from the curriculum's mixture (`curriculumStartFrame`). The same draw wherever it is made within one reset - the
/// bins change only at the round before it - so `start_fallen` finds the moment `begin_reset` drew.
fn drawnStartMoment(world: u32, episode: u32) StartMoment {
    const options: StepOptions = params.options;
    const trained_end: u32 = @min(options.trained_clip_end, params.counts.clip_count);
    // A start is on the trained clips alone: those from `first_trained_clip` up to the trained clips' end - or, held
    // for the judged clips, on one of those.
    const judged: robot.JudgedStarts = .{ .share = options.judged_start_share, .clip_end = options.judged_clip_end };
    const clip: u32 = robot.drawStartClip(
        options.clip_assignment,
        options.draw_seed,
        world,
        episode,
        options.first_trained_clip,
        trained_end,
        judged,
    );
    const tables: ModelTablesLayout = params.layout.model_u;
    const frame_count: u32 = tables.clip_frame_count.load(clip);
    const last_start: u32 = frame_count - 1 - options.decision_physics_steps;
    const bin_count: u32 = tables.clip_bin_count.load(clip);
    const by_curriculum: bool = options.curriculum == .enabled and bin_count > 0;
    const frame: u32 = if (by_curriculum)
        curriculumStartFrame(world, episode, clip, last_start)
    else
        1 + robot.drawBelow(options.draw_seed, world, episode, .start_frame, 0, last_start);
    return .{ .clip = clip, .frame = frame };
}

/// The return lane's settings as the step's options and the counts hold them (`robot.ReturnLaneStarts`): the kinds
/// drawn only once the pushes have begun, a fallen start only where the table of lying frames has an entry.
pub fn returnLaneStartsOf(options: StepOptions, counts: Counts) robot.ReturnLaneStarts {
    const starts: robot.ReturnLaneStarts = .{
        .pushes_begun = options.push_begun == .enabled,
        .drift_share = options.drift_share,
        .fallen_share = options.fallen_share,
        .lying_frame_count = counts.lying_frame_total,
    };
    return starts;
}

/// HOW WORLD `world`'s EPISODE `episode` BEGINS (`robot.drawStartKind`) - the fleet's `restart`'s draw, made again by
/// every kernel of the reset that must know, and by the host that counts the kinds.
fn startKindOf(world: u32, episode: u32) robot.StartKind {
    const options: StepOptions = params.options;
    const starts: robot.ReturnLaneStarts = returnLaneStartsOf(options, params.counts);
    return robot.drawStartKind(options.draw_seed, world, episode, starts);
}

/// Whether world `world`'s episode `episode` begins fallen (`startKindOf`).
fn startsFallen(world: u32, episode: u32) bool {
    return startKindOf(world, episode) == .fallen;
}

/// A WORLD WHOSE EPISODE ENDED BEGINS ANOTHER - the CPU fleet's `restart` and its `startEpisodeAt`, up to the pose: its
/// episode number advanced (the counter of every draw its start makes), its clip chosen and its start frame drawn as
/// the fleet draws them, and what a start clears, cleared - the episode's sums among them, which the curriculum's
/// round has folded into its start bin just before (`curriculum_round`, the dispatch before this one). The start
/// frame is uniform over the frames that leave a whole decision before the clip's end (the fleet's
/// `lastStartFrame`), or drawn from the curriculum's mixture (`curriculumStartFrame`). Not cleared, as the fleet does
/// not: the steps since a loss. A world still in its episode is left alone.
pub fn begin_reset(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    // A candidate is no episode of its own (`isCandidate`).
    if (isCandidate(world)) {
        return;
    }
    const counters: WorldIntegersLayout = params.layout.world_u;
    const ended: bool = counters.episode_flags.load(world, 0) & episodeFlagBit(.finished) != 0;
    if (!ended) {
        return;
    }
    const options: StepOptions = params.options;
    const episode: u32 = counters.episode_numbers.load(world, 0) +% 1;
    counters.episode_numbers.store(world, 0, episode);
    const drawn: StartMoment = drawnStartMoment(world, episode);
    // A fallen start begins on its lying frame, an entry of the table (`start_fallen` then places the drawn moment on
    // it); every other at the drawn moment.
    const tables: ModelTablesLayout = params.layout.model_u;
    const is_fallen: bool = startsFallen(world, episode);
    const lying_entry: u32 = if (is_fallen)
        robot.drawLyingFrame(options.draw_seed, world, episode, params.counts.lying_frame_total)
    else
        0;
    const clip: u32 = if (is_fallen) tables.lying_frame_clip.load(lying_entry) else drawn.clip;
    const frame: u32 = if (is_fallen) tables.lying_frame_number.load(lying_entry) else drawn.frame;
    counters.world_clip.store(world, 0, clip);
    // The episode's reference at its own speed, from the start's frame (`robot.drawReferenceSpeed`).
    const speed: f32 = robot.drawReferenceSpeed(options.draw_seed, world, episode, options.reference_speed_range);
    placeWorldPlayhead(world, .{ .origin = frame, .speed = speed });
    // The clip where it was captured, no blend, and no way: the new episode's reference is its home
    // (`startEpisodeAt`).
    storeWorldPlacement(world, .{});
    storeWorldBlend(world, .{});
    counters.follows_way.store(world, 0, 0);
    // The curriculum's view of the new episode (`startEpisodeAt`): the bin it starts in, nothing earned yet - the bin
    // of the drawn moment, which a fallen start is judged against (the fleet's `placeReferenceOnCharacter`), not of
    // the lying frame it begins on.
    const bin_count: u32 = tables.clip_bin_count.load(drawn.clip);
    if (options.curriculum == .enabled and bin_count > 0) {
        const bin_frames: u32 = tables.clip_bin_frames.load(drawn.clip);
        const bin_in_clip: u32 = @min(drawn.frame / bin_frames, bin_count - 1);
        counters.start_bins.store(world, 0, tables.clip_first_bin.load(drawn.clip) + bin_in_clip);
        counters.episode_decisions.store(world, 0, 0);
        const sums: WorldStateLayout = params.layout.world_f;
        sums.episode_discounted_returns.store(world, 0, 0);
        sums.episode_discount_powers.store(world, 0, 1);
        sums.episode_reward_sums.store(world, 0, 0);
    }
    // What a start clears (`startEpisodeAt`): the episode's steps, its aftermath, its return streak, its actions.
    counters.episode_steps.store(world, 0, 0);
    counters.aftermath_steps_left.store(world, 0, 0);
    counters.return_streaks.store(world, 0, 0);
    counters.watched_push_left.store(world, 0, 0);
    const arrays: WorldStateLayout = params.layout.world_f;
    var number: u32 = 0;
    while (number < params.counts.action_count) : (number += 1) {
        arrays.previous_actions.store(world, number, 0);
        arrays.applied_actions.store(world, number, 0);
        // The action given at the previous decision, which the action filter blends into: at rest in a new
        // episode, as the trainer forgets an ended episode's action (`forgetEndedEpisodes`).
        arrays.actions.store(world, number, 0);
    }
    // A plan it was following (`follow_plans`): drawn from the ended episode's state, it means nothing from the new
    // start - the world's policy acts until its next replan.
    counters.plan_following.store(world, 0, @backingInt(PlanFollowing.none));
    // No trouble judged yet: the new episode's first decision explores at the run's spread.
    arrays.trouble_errors.store(world, 0, 0);
}

/// A RESET WORLD's POSE - the CPU fleet's `resetToFrame`, one joint per invocation: the joint's coordinates at the
/// world's start frame from its clip, and its velocity the difference from the frame before over the clip's frame time
/// (`robot.jointPositionDifference`, the very function the fleet's `differentiatePos` calls). Its warm start zeroed, as
/// a fresh `Data` has none: Newton's next solve starts from nothing. A world still in its episode is left alone.
pub fn reset_pose(invocation: u32) void {
    const joint_count: u32 = params.counts.joint_count;
    const world: u32 = params.counts.first_world + invocation / joint_count;
    const joint: u32 = invocation % joint_count;
    if (world >= params.counts.world_count) {
        return;
    }
    const counters: WorldIntegersLayout = params.layout.world_u;
    const ended: bool = counters.episode_flags.load(world, 0) & episodeFlagBit(.finished) != 0;
    if (!ended) {
        return;
    }
    const tables: ModelTablesLayout = params.layout.model_u;
    const constants: ModelConstantsLayout = params.layout.model_f;
    const arrays: WorldStateLayout = params.layout.world_f;
    const clip: u32 = counters.world_clip.load(world, 0);
    const frame: u32 = @max(counters.world_frame.load(world, 0), 1);
    const row: u32 = tables.clip_first_frame.load(clip) + frame;
    const joint_type: robot.JointType = typeOfJoint(joint);
    const first: u32 = tables.joint_first_coordinate.load(joint);
    const at_frame: robot.JointCoordinates = loadClipCoordinates(row, joint_type, first);
    const before: robot.JointCoordinates = loadClipCoordinates(row - 1, joint_type, first);
    storeJointCoordinates(arrays.joint_positions, world, joint_type, first, at_frame);
    const inverse_time: f32 = 1.0 / constants.clip_frame_time.load(clip);
    const velocity: robot.JointVelocity = robot.jointPositionDifference(joint_type, before, at_frame, inverse_time);
    const first_dof: u32 = tables.joint_first_dof.load(joint);
    var offset: u32 = 0;
    while (offset < joint_type.dofCount()) : (offset += 1) {
        arrays.joint_velocities.store(world, first_dof + offset, velocity.numbers[offset]);
        arrays.warmstart_accelerations.store(world, first_dof + offset, 0);
    }
}

/// One world's rest on the floor (`rest_on_floor`, `rest_after_noise`): the least of its bodies' lowest points, lifted
/// to the clearance by raising the free root (`robot.restLift`: never down).
fn restWorldOnFloor(world: u32) void {
    const arrays: WorldStateLayout = params.layout.world_f;
    var lowest: f32 = robot.no_shape_height;
    var body: u32 = 1;
    while (body < params.counts.body_count) : (body += 1) {
        lowest = @min(lowest, arrays.body_lowest_points.load(world, body));
    }
    const lift: f32 = robot.restLift(params.options.rest_clearance, lowest);
    if (lift == 0.0) {
        return;
    }
    var joint: u32 = 0;
    const root: u32 = while (joint < params.counts.joint_count) : (joint += 1) {
        if (typeOfJoint(joint) == .free) {
            break joint;
        }
    } else return;
    const height_at: u32 = params.layout.model_u.joint_first_coordinate.load(root) + 2;
    const height: f32 = arrays.joint_positions.load(world, height_at);
    arrays.joint_positions.store(world, height_at, height + lift);
}

/// A RESET WORLD RESTS ON THE FLOOR - the fleet's `restOnFloor`: its lowest point, the least of its bodies' (each the
/// least of its geoms', `body_lowest_points`, so the same minimum as `robot.lowestPoint`, exact in any order), lifted
/// to the clearance by raising the free root (`robot.restLift`: never down). Only when the run rests its starts.
pub fn rest_on_floor(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    if (params.options.rest_on_floor != .enabled) {
        return;
    }
    const counters: WorldIntegersLayout = params.layout.world_u;
    const ended: bool = counters.episode_flags.load(world, 0) & episodeFlagBit(.finished) != 0;
    if (!ended) {
        return;
    }
    restWorldOnFloor(world);
}

/// A RESET WORLD's START NOISE - the fleet's `perturbStart`, one joint per invocation: each actuated dof turned by the
/// noise's pose scale times its normal draw (`robot.drawNormal`, its index the dof's own), applied by
/// `robot.integrateJointPosition` as `integratePos` applies it - the root too, with a turn of nothing, as the fleet's
/// does - and the root's two horizontal velocities kicked at the next two indices. Nothing without noise.
pub fn perturb_start(invocation: u32) void {
    const joint_count: u32 = params.counts.joint_count;
    const world: u32 = params.counts.first_world + invocation / joint_count;
    const joint: u32 = invocation % joint_count;
    if (world >= params.counts.world_count) {
        return;
    }
    const options: StepOptions = params.options;
    const noisy: bool = options.start_noise_pose != 0 or options.start_noise_velocity != 0;
    if (!noisy) {
        return;
    }
    const counters: WorldIntegersLayout = params.layout.world_u;
    const ended: bool = counters.episode_flags.load(world, 0) & episodeFlagBit(.finished) != 0;
    if (!ended) {
        return;
    }
    const tables: ModelTablesLayout = params.layout.model_u;
    const arrays: WorldStateLayout = params.layout.world_f;
    const episode: u32 = counters.episode_numbers.load(world, 0);
    const joint_type: robot.JointType = typeOfJoint(joint);
    const first: u32 = tables.joint_first_coordinate.load(joint);
    const first_dof: u32 = tables.joint_first_dof.load(joint);
    var turn: robot.JointVelocity = .{};
    if (joint_type != .free and options.start_noise_pose > 0) {
        var offset: u32 = 0;
        while (offset < joint_type.dofCount()) : (offset += 1) {
            const normal: f32 = robot.drawNormal(options.draw_seed, world, episode, .start_noise, first_dof + offset);
            turn.numbers[offset] = options.start_noise_pose * normal;
        }
    }
    if (options.start_noise_pose > 0) {
        const positions: WorldArray(.world_f, .coordinates) = arrays.joint_positions;
        const coordinates: robot.JointCoordinates = loadJointCoordinates(positions, world, joint_type, first);
        const moved: robot.JointCoordinates = robot.integrateJointPosition(joint_type, coordinates, turn, 1.0);
        storeJointCoordinates(arrays.joint_positions, world, joint_type, first, moved);
    }
    if (joint_type == .free and options.start_noise_velocity > 0) {
        const kicks_at: u32 = params.counts.dof_count;
        var kick: u32 = 0;
        while (kick < 2) : (kick += 1) {
            const normal: f32 = robot.drawNormal(options.draw_seed, world, episode, .start_noise, kicks_at + kick);
            const velocity: f32 = arrays.joint_velocities.load(world, first_dof + kick);
            arrays.joint_velocities.store(world, first_dof + kick, velocity + options.start_noise_velocity * normal);
        }
    }
}

/// A RESET WORLD RESTS AGAIN AFTER ITS NOISE - `perturbStart`'s own rest, whatever the task says about resting starts:
/// a turned pose can put a foot into the floor. Only when there was noise.
pub fn rest_after_noise(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const options: StepOptions = params.options;
    const noisy: bool = options.start_noise_pose != 0 or options.start_noise_velocity != 0;
    if (!noisy) {
        return;
    }
    const counters: WorldIntegersLayout = params.layout.world_u;
    const ended: bool = counters.episode_flags.load(world, 0) & episodeFlagBit(.finished) != 0;
    if (!ended) {
        return;
    }
    restWorldOnFloor(world);
}

/// A PUSH: the root's horizontal velocity changed by `speed` along `direction_rad` - the fleet's `push`.
fn pushRoot(world: u32, speed: f32, direction_rad: f32) void {
    const velocities: WorldArray(.world_f, .dofs) = params.layout.world_f.joint_velocities;
    const velocity_change_x: f32 = speed * @cos(direction_rad);
    const velocity_change_y: f32 = speed * @sin(direction_rad);
    velocities.store(world, 0, velocities.load(world, 0) + velocity_change_x);
    velocities.store(world, 1, velocities.load(world, 1) + velocity_change_y);
}

/// A DECISION's PUSHES, for every world still in its episode once the pushes have begun (`push_begun`) - the fleet's
/// step's, by robot.zig's one rule (`robot.drawPush`): on the schedule (every `push_every` decisions of the episode),
/// or at a random moment, a Poisson process of `push_rate_per_second` made one decision at a time; the speed uniform in
/// the range as far as it has opened (`push_top_share`), the direction uniform round the vertical - each draw at the
/// decision's number. A world with a watched push takes none, and a push near the top of the range begins a watch
/// (`watched_push_left`). A pushed world is flagged for the learner's books, and stops following any plan
/// (`PlanFollowing`) until its next replan.
pub fn push_worlds(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    // A candidate is no episode of its own (`isCandidate`).
    if (isCandidate(world)) {
        return;
    }
    const counters: WorldIntegersLayout = params.layout.world_u;
    const ended: bool = counters.episode_flags.load(world, 0) & episodeFlagBit(.finished) != 0;
    if (ended) {
        return;
    }
    const options: StepOptions = params.options;
    const rule: robot.PushRule = .{
        .has_begun = options.push_begun == .enabled,
        .every = options.push_every,
        .rate_per_second = options.push_rate_per_second,
        .speed_min = options.push_speed_min,
        .speed_max = options.push_speed_max,
        .top_share = options.push_top_share,
        .watched_share = options.push_watched_share,
        .watch_decisions = options.push_watch_decisions,
        .decision_seconds = options.decision_seconds,
        .grace_steps = options.grace_steps,
    };
    const steps: u32 = counters.episode_steps.load(world, 0);
    const watched_left: u32 = counters.watched_push_left.load(world, 0);
    const in_aftermath: bool = counters.aftermath_steps_left.load(world, 0) > 0;
    const drawn: robot.DrawnPush = robot.drawPush(
        rule,
        options.draw_seed,
        world,
        options.decision_number,
        steps,
        watched_left,
        in_aftermath,
    );
    if (!drawn.is_pushed) {
        return;
    }
    pushRoot(world, drawn.speed, drawn.direction_rad);
    counters.watched_push_left.store(world, 0, drawn.watch_decisions);
    // Said in the world's flags, beside the judgement's - for the host, which keeps the learner's books.
    const flags_with_push: u32 = counters.episode_flags.load(world, 0) | episodeFlagBit(.pushed);
    counters.episode_flags.store(world, 0, flags_with_push);
    // A plan it was following (`follow_plans`) answered the states before the push, which will never come: the
    // world's policy acts until its next replan, as after a new episode's start (`begin_reset`).
    counters.plan_following.store(world, 0, @backingInt(PlanFollowing.none));
}

/// The reference's root height at clip row `row` (`clip_coordinates`): its free root's height - the model's first
/// joint, as the servo reads it (`servoRootDofCount`) - or 0 for a model whose root is fixed, whose height no skip can
/// move. The fleet's `clipRootHeight`.
fn clipRootHeight(row: u32) f32 {
    if (servoRootDofCount() == 0) {
        return 0;
    }
    const tables: ModelTablesLayout = params.layout.model_u;
    const first_coordinate: u32 = tables.joint_first_coordinate.load(0);
    const root: robot.JointCoordinates = loadClipCoordinates(row, .free, first_coordinate);
    return root.numbers[2];
}

/// A BLEND FOR WORLD `world` AT THIS DECISION, if one is drawn (`robot.drawBlend`) and kept - the fleet's `tryBlend`:
/// its frame in its clip (`robot.drawBlendFrame`), the motion it leaves lasting the blend, its root within reach
/// (`robot.blendKeepsTheRoot`), its speed its own (`robot.drawBlendSpeed`). The motion the world plays becomes the one
/// it leaves, its trajectory frame the blend's first, and the arriving motion its clip and playhead; its flags, `flags`
/// as they stood, say it began a blend.
fn blendWorld(world: u32, flags: u32) void {
    // A world on a way draws no blend: its reference is the way, and its home never blends (the fleet's `tryBlend`).
    if (worldFollowsWay(world)) {
        return;
    }
    const options: StepOptions = params.options;
    const rule: robot.BlendRule = .{
        .has_begun = options.push_begun == .enabled,
        .blends = .{
            .rate_per_second = options.blend_rate_per_second,
            .steps = options.blend_steps,
            .root_height_most = options.blend_root_height_most,
            .frames_kept_after = options.blend_frames_kept_after,
            .across_clips = options.blend_across_clips == .enabled,
        },
        .decision_seconds = options.decision_seconds,
        .grace_steps = options.grace_steps,
        .first_trained_clip = options.first_trained_clip,
    };
    const counters: WorldIntegersLayout = params.layout.world_u;
    const clip: u32 = counters.world_clip.load(world, 0);
    const steps: u32 = counters.episode_steps.load(world, 0);
    const watched_left: u32 = counters.watched_push_left.load(world, 0);
    const in_aftermath: bool = counters.aftermath_steps_left.load(world, 0) > 0;
    const seed: u32 = options.draw_seed;
    const decision: u32 = options.decision_number;
    // A blend arrives among the trained clips alone.
    const trained_end: u32 = @min(options.trained_clip_end, params.counts.clip_count);
    const drawn: robot.DrawnBlend =
        robot.drawBlend(rule, seed, world, decision, steps, clip, trained_end, watched_left, in_aftermath, false);
    if (!drawn.is_blended) {
        return;
    }
    const arriving_frames: u32 = params.layout.model_u.clip_frame_count.load(drawn.clip);
    const placed: robot.DrawnBlend =
        robot.drawBlendFrame(drawn, seed, world, decision, arriving_frames, rule.blends.frames_kept_after);
    if (!placed.is_blended) {
        return;
    }
    const head: robot.ReferencePlayhead = worldPlayhead(world);
    if (head.reachesPast(rule.blends.steps, clipLastFrame(clip))) {
        return;
    }
    const root_now: robot.Pose = clipRootAt(clip, head);
    const root_then: robot.Pose = clipRootAt(placed.clip, .{ .origin = placed.frame });
    if (!robot.blendKeepsTheRoot(rule.blends, root_now.pos[2], root_then.pos[2])) {
        return;
    }
    const speed: f32 = robot.drawBlendSpeed(seed, world, decision, options.reference_speed_range);
    const placed_root: robot.Pose = worldPlacement(world).placePose(root_now);
    const blend: robot.ReferenceBlend = .{
        .leaving_clip = clip,
        .leaving = head,
        .steps = rule.blends.steps,
        .trajectory = .ofFloorPose(robot.trajectoryOf(placed_root)),
    };
    storeWorldBlend(world, blend);
    counters.world_clip.store(world, 0, placed.clip);
    placeWorldPlayhead(world, .{ .origin = placed.frame, .speed = speed });
    counters.episode_flags.store(world, 0, flags | episodeFlagBit(.reference_blended));
}

/// A DECISION's REFERENCE SKIPS AND BLENDS, for every world still in its episode, not pushed at this decision and not
/// in a blend - the fleet's step's, by robot.zig's one rule (`robot.drawSkip`): at a random moment, a Poisson process
/// of `skip_rate_per_second` made one decision at a time, the world's frame moved forward or back in its clip by a
/// length drawn in its range - kept only where the reference's root stays within reach (`robot.skipKeepsTheRoot`); and
/// where no skip is given, a blend (`blendWorld`). The world's state is untouched; its flags say it skipped or began a
/// blend, for the host's counts.
pub fn skip_references(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const options: StepOptions = params.options;
    if (options.skip_rate_per_second <= 0 and options.blend_rate_per_second <= 0) {
        return;
    }
    // A candidate is no episode of its own (`isCandidate`).
    if (isCandidate(world)) {
        return;
    }
    const counters: WorldIntegersLayout = params.layout.world_u;
    const flags: u32 = counters.episode_flags.load(world, 0);
    const ended: bool = flags & episodeFlagBit(.finished) != 0;
    const pushed: bool = flags & episodeFlagBit(.pushed) != 0;
    if (ended or pushed) {
        return;
    }
    // A world blending takes no skip, nor another blend.
    if (worldBlend(world).isBlending()) {
        return;
    }
    const rule: robot.SkipRule = .{
        .has_begun = options.push_begun == .enabled,
        .skips = .{
            .rate_per_second = options.skip_rate_per_second,
            .frames_min = options.skip_frames_min,
            .frames_max = options.skip_frames_max,
            .backward_share = options.skip_backward_share,
            .root_height_most = options.skip_root_height_most,
            .frames_kept_after = options.skip_frames_kept_after,
        },
        .decision_seconds = options.decision_seconds,
        .grace_steps = options.grace_steps,
    };
    const tables: ModelTablesLayout = params.layout.model_u;
    const clip: u32 = counters.world_clip.load(world, 0);
    const frame: u32 = counters.world_frame.load(world, 0);
    const frame_count: u32 = tables.clip_frame_count.load(clip);
    const steps: u32 = counters.episode_steps.load(world, 0);
    const watched_left: u32 = counters.watched_push_left.load(world, 0);
    const in_aftermath: bool = counters.aftermath_steps_left.load(world, 0) > 0;
    const drawn: robot.DrawnSkip = robot.drawSkip(
        rule,
        options.draw_seed,
        world,
        options.decision_number,
        steps,
        frame,
        frame_count,
        watched_left,
        in_aftermath,
    );
    if (!drawn.is_skipped) {
        blendWorld(world, flags);
        return;
    }
    const first_row: u32 = tables.clip_first_frame.load(clip);
    const root_height_now: f32 = clipRootHeight(first_row + frame);
    const root_height_then: f32 = clipRootHeight(first_row + drawn.to_frame);
    if (!robot.skipKeepsTheRoot(rule.skips, root_height_now, root_height_then)) {
        blendWorld(world, flags);
        return;
    }
    // The playhead begun again at the skip's frame, at its speed: a skip lands on a frame, its phase 0.
    const speed: f32 = params.layout.world_f.reference_speed.load(world, 0);
    placeWorldPlayhead(world, .{ .origin = drawn.to_frame, .speed = speed });
    counters.episode_flags.store(world, 0, flags | episodeFlagBit(.reference_skipped));
}

/// A RESET WORLD's START IN TROUBLE - the fleet's `restart`'s: drawn at the episode against the start share times the
/// top's share (`robot.PushTop`); a push at the top of the range open, the direction uniform round the vertical.
pub fn start_in_trouble(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    // A candidate is no episode of its own (`isCandidate`).
    if (isCandidate(world)) {
        return;
    }
    const options: StepOptions = params.options;
    if (options.push_start_share <= 0) {
        return;
    }
    const counters: WorldIntegersLayout = params.layout.world_u;
    const ended: bool = counters.episode_flags.load(world, 0) & episodeFlagBit(.finished) != 0;
    if (!ended) {
        return;
    }
    const episode: u32 = counters.episode_numbers.load(world, 0);
    // A fallen start is neither pushed nor drifted (the fleet's `restart`).
    if (startsFallen(world, episode)) {
        return;
    }
    const share: f32 = options.push_top_share;
    const trouble_draw: f32 = robot.drawUniform(options.draw_seed, world, episode, .start_in_trouble, 0);
    if (!(trouble_draw < options.push_start_share * share)) {
        return;
    }
    const top_speed: f32 = robot.pushSpeed(options.push_speed_min, options.push_speed_max, share, 1.0);
    const direction_draw: f32 = robot.drawUniform(options.draw_seed, world, episode, .start_push_direction, 0);
    pushRoot(world, top_speed, 2.0 * pi * direction_draw);
}

/// A RESET WORLD's FALLEN START, SECOND HALF - the fleet's `placeReferenceOnCharacter`: the world began on its lying
/// frame (`begin_reset`), its pose settled and its kinematics run again; now its reference is made the episode's drawn
/// moment (`drawnStartMoment`), at the speed drawn for the episode, and placed on the character - the moment's
/// trajectory frame on the character's root's (`robot.placementOnto`), its root over the character's root, its
/// heading the character's. Nothing for a start that is not fallen.
pub fn start_fallen(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    if (isCandidate(world)) {
        return;
    }
    const counters: WorldIntegersLayout = params.layout.world_u;
    const ended: bool = counters.episode_flags.load(world, 0) & episodeFlagBit(.finished) != 0;
    if (!ended) {
        return;
    }
    const episode: u32 = counters.episode_numbers.load(world, 0);
    if (!startsFallen(world, episode)) {
        return;
    }
    const drawn: StartMoment = drawnStartMoment(world, episode);
    const state: WorldStateLayout = params.layout.world_f;
    const root: u32 = params.counts.root_body;
    const character_root: robot.Pose = .{
        .pos = state.body_positions.loadVec(world, root),
        .rot = state.body_orientations.loadVec(world, root),
    };
    const speed: f32 = params.layout.world_f.reference_speed.load(world, 0);
    counters.world_clip.store(world, 0, drawn.clip);
    const head: robot.ReferencePlayhead = .{ .origin = drawn.frame, .speed = speed };
    placeWorldPlayhead(world, head);
    const reference_root: robot.Pose = clipRootAt(drawn.clip, head);
    storeWorldPlacement(world, robot.placementOnto(robot.trajectoryOf(character_root), reference_root));
}

/// A RESET WORLD's DRIFTED START - the fleet's `restart`'s, after its start in trouble: drawn at the episode
/// (`robot.drawStartDrift`) once the pushes have begun, the reference's placement moved along the floor; the
/// character's pose untouched.
pub fn start_drifted(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    if (isCandidate(world)) {
        return;
    }
    const options: StepOptions = params.options;
    if (options.drift_share <= 0 or options.push_begun != .enabled) {
        return;
    }
    const counters: WorldIntegersLayout = params.layout.world_u;
    const ended: bool = counters.episode_flags.load(world, 0) & episodeFlagBit(.finished) != 0;
    if (!ended) {
        return;
    }
    const episode: u32 = counters.episode_numbers.load(world, 0);
    if (startKindOf(world, episode) != .drifted) {
        return;
    }
    const drifts: robot.DriftStarts = .{
        .share = options.drift_share,
        .metres_min = options.drift_metres_min,
        .metres_max = options.drift_metres_max,
    };
    storeWorldPlacement(world, robot.drawStartDrift(options.draw_seed, world, episode, drifts));
}

// ------------------------------------------------------------------------------------------------------------------
// A WORLD COMMANDED BY POSE: which worlds are (`isPoseWorld`), and the range each joint's command spans
// (`poseCommandRangeOfJoint`, `robot.PoseCommandRange`). The exploration reads both - its noise is sized by the
// range (`explore_actions`) - and so do the servo's targets and the pose command's kernels further down.
// ------------------------------------------------------------------------------------------------------------------

/// Whether world `world` is commanded by pose (`robot.PoseCommandWorlds.holds`): one of the worlds from the first
/// pose world on, as many as there are. The span is read from its two numbers of the step's options
/// (`StepOptions.first_pose_world`, `pose_command_worlds`), not through a copy of the options whole.
fn isPoseWorld(world: u32) bool {
    const pose_worlds: robot.PoseCommandWorlds = .{
        .first = params.options.first_pose_world,
        .count = params.options.pose_command_worlds,
    };
    return pose_worlds.holds(world);
}

/// Whether world `world` is a STUDENT's LANE's at this decision (`StepOptions.lane_student_acts`): commanded by pose,
/// its policy's choice replaced by a student's action when the decision's corrections are added
/// (`add_flow_corrections`).
///
/// THE POLICY's CHOICE THERE IS THE TEACHER's DECISION AT THE STUDENT's STATE. A student taught only where its
/// teacher went learns nothing about the states its own errors lead to, and its errors compound. Letting the
/// student act and labelling the states it reaches with the teacher's decision there is DAgger (Ross, Gordon and
/// Bagnell, 2011). The policy reads a lane's world as it reads any other - its state, and its action before as a
/// tracker's offsets (`tracker_actions`) - so its choice is that label, made at no cost: kept as the world's clean
/// choice before the student's action replaces it, given through the decision filter from the action before in a
/// tracker's form (`filter_decision`), and aimed on the world's own reference (`aim_pose_commands`).
fn studentActsIn(world: u32) bool {
    return params.options.lane_student_acts == .enabled and isPoseWorld(world);
}

/// A joint's rest coordinates, the model's (`reference_joint_positions`): as many as its type has, from its first.
fn restCoordinatesOf(joint_type: robot.JointType, first: u32) robot.JointCoordinates {
    const rest: ModelTable(.model_f, .coordinates) = params.layout.model_f.reference_joint_positions;
    return switch (joint_type) {
        .slide, .hinge => .ofSingle(rest.load(first)),
        .ball => .ofBall(.{ rest.load(first), rest.load(first + 1), rest.load(first + 2), rest.load(first + 3) }),
        .free => .ofFree(
            vec(rest.load(first), rest.load(first + 1), rest.load(first + 2)),
            .{ rest.load(first + 3), rest.load(first + 4), rest.load(first + 5), rest.load(first + 6) },
        ),
    };
}

/// JOINT `joint`'s POSE COMMAND RANGE from the device's tables (`robot.PoseCommandRange`), the rule robot.zig's
/// `poseCommandRange` follows from a model: a boxed ball's box (`ball_boxes`), a limited hinge's or slide's limits
/// (`jnt_limited`, `joint_range`), else the tracker's reach (`action_scale`) about its rest coordinates.
fn poseCommandRangeOfJoint(joint: u32, joint_type: robot.JointType) robot.PoseCommandRange {
    const tables: ModelTablesLayout = params.layout.model_u;
    const constants: ModelConstantsLayout = params.layout.model_f;
    const boxes: ModelTable(.model_f, .joint_box_numbers) = constants.ball_boxes;
    if (isBoxedBall(boxes, joint, joint_type)) {
        return .ofBox(loadBallBox(boxes, joint));
    }
    const may_have_limits: bool = joint_type == .hinge or joint_type == .slide;
    const limited: bool = may_have_limits and tables.jnt_limited.load(joint) != 0;
    if (limited) {
        return .ofLimits(constants.joint_range.loadPair(joint));
    }
    const first_coordinate: u32 = tables.joint_first_coordinate.load(joint);
    const rest: robot.JointCoordinates = restCoordinatesOf(joint_type, first_coordinate);
    return .ofReach(joint_type, rest, params.options.action_scale);
}

/// A WORLD's FLOW CORRECTION, after the policy has written its choice and before its exploration: the correction the
/// learner's flow actor wrote for it added to the choice (`flow_corrections`) - the policy's choice plus the flow's
/// residual is the actor's. Nothing where the decision has none (`StepOptions.flow_corrections`), and nothing for a
/// world that follows a plan around the policy now (`followsPlanAroundPolicyNow`): its plan's offset takes the
/// flow's place, so it acts as its winning candidate - which no flow corrected - was scored.
///
/// A WORLD A STUDENT ACTS IN (`studentActsIn`): its correction is the student's action less the policy's choice, so
/// the sum is the student's action and the policy's choice is gone from `chosen_actions`. That choice is the
/// teacher's decision at the student's state; where the records keep clean decisions it is kept first, as the
/// world's clean choice (`clean_chosen_actions`).
pub fn add_flow_corrections(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    if (params.options.flow_corrections != .enabled) {
        return;
    }
    if (followsPlanAroundPolicyNow(world)) {
        return;
    }
    const arrays: WorldStateLayout = params.layout.world_f;
    const keeps_teachers_choice: bool = recordsCleanDecisions() and studentActsIn(world);
    var number: u32 = 0;
    while (number < params.counts.action_count) : (number += 1) {
        const chosen: f32 = arrays.chosen_actions.load(world, number);
        if (keeps_teachers_choice) {
            arrays.clean_chosen_actions.store(world, number, chosen);
        }
        const correction: f32 = arrays.flow_corrections.load(world, number);
        arrays.chosen_actions.store(world, number, chosen + correction);
    }
}

/// ONE NUMBER OF A WORLD's CHOICE EXPLORED (`explore_actions`): its noise at `spread` (`robot.explorationNoise`, drawn
/// at the world, the decision's number and the number's own place in the action) added to the choice, in place.
fn exploreNumber(
    world: u32,
    number: u32,
    spread: f32,
    noise_filter: robot.NoiseFilter,
) void {
    const options: StepOptions = params.options;
    const chosen_actions: WorldArray(.world_f, .actions) = params.layout.world_f.chosen_actions;
    const decision: u32 = options.decision_number;
    const noise: f32 = robot.explorationNoise(options.draw_seed, world, decision, number, spread, noise_filter);
    const chosen: f32 = chosen_actions.load(world, number);
    chosen_actions.store(world, number, chosen + noise);
}

/// A WORLD COMMANDED BY POSE EXPLORED IN A TRACKER's RADIANS (`explore_actions`): each joint's numbers of its choice
/// at the spread that moves the servo's target as far as `spread` moves a tracker's - `spread` times the tracker's
/// reach over the half width of the joint's range, lane by lane (`robot.poseCommandSpread`, `poseCommandRangeOfJoint`).
/// A command's number is a place in its joint's range, so one spread for every number would shake a wide joint far
/// and a narrow one hardly; scaled, the characters commanded by pose are explored with the torques of the trackers
/// beside them. The draws are the tracker's own - the same counters - at another size.
fn explorePoseCommand(world: u32, spread: f32, noise_filter: robot.NoiseFilter) void {
    const first_dofs: ModelTable(.model_u, .joints) = params.layout.model_u.joint_first_dof;
    const root_dofs: u32 = servoRootDofCount();
    const reach: f32 = params.options.action_scale;
    var joint: u32 = 0;
    while (joint < params.counts.joint_count) : (joint += 1) {
        const joint_type: robot.JointType = typeOfJoint(joint);
        // No servo drives a free root, and no number of the action is its own.
        if (joint_type == .free) {
            continue;
        }
        const range: robot.PoseCommandRange = poseCommandRangeOfJoint(joint, joint_type);
        const lane_spreads: [4]f32 = robot.poseCommandSpread(range, reach, spread);
        const first_number: u32 = first_dofs.load(joint) - root_dofs;
        var dof_offset: u32 = 0;
        while (dof_offset < joint_type.dofCount()) : (dof_offset += 1) {
            exploreNumber(world, first_number + dof_offset, lane_spreads[dof_offset], noise_filter);
        }
    }
}

/// A WORLD's EXPLORATION, after the policy has written its actions: every action plus its noise
/// (`robot.explorationNoise`, at the decision's number), white or through the trainer's noise filter
/// (`robot.NoiseFilter`), its spread grown with the world's trouble at the decision before (`trouble_errors`,
/// `robot.troubledSpread`) once the pushes have begun (`push_begun`): before the training's take-off nearly every
/// character is in trouble, and a spread grown everywhere at once would be a larger exploration for all, under which
/// a policy may never take off. Nothing at a spread of zero - acting without exploring - and nothing for a world that
/// follows a plan around the policy now (`followsPlanAroundPolicyNow`): its plan's offset is its exploration, and the
/// action it takes is the one its plan was scored with.
///
/// THE SPREAD IS A TRACKER's: the size of the noise in a tracker's offsets. A world commanded by pose takes its
/// joints' numbers at the spread that moves its targets the same radians (`explorePoseCommand`); the limbs'
/// stiffnesses read alike in both forms, and are explored alike.
///
/// THE CHOICE IS KEPT AS IT WAS BEFORE THE NOISE, where the records keep clean decisions (`recordsCleanDecisions`,
/// `clean_chosen_actions`): every world's, whether it explores or not - the flow's correction and a plan's offset in
/// it, which are the decision, and none of the noise, which is not. A world a student acts in (`studentActsIn`)
/// already holds its teacher's choice there (`add_flow_corrections`), and keeps it: its clean decision is the one
/// it is taught, not the student's own.
pub fn explore_actions(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const keeps_own_choice: bool = keepsCleanChoice() and !studentActsIn(world);
    if (keeps_own_choice) {
        const chosen_actions: WorldArray(.world_f, .actions) = params.layout.world_f.chosen_actions;
        const clean_chosen_actions: WorldArray(.world_f, .actions) = params.layout.world_f.clean_chosen_actions;
        var number: u32 = 0;
        while (number < params.counts.action_count) : (number += 1) {
            const chosen_before_noise: f32 = chosen_actions.load(world, number);
            clean_chosen_actions.store(world, number, chosen_before_noise);
        }
    }
    const options: StepOptions = params.options;
    if (options.exploration_spread == 0) {
        return;
    }
    if (followsPlanAroundPolicyNow(world)) {
        return;
    }
    const noise_filter: robot.NoiseFilter = .{
        .share = options.exploration_noise_share,
        .terms = options.exploration_noise_terms,
    };
    const pushes_have_begun: bool = options.push_begun == .enabled;
    const trouble: robot.ExplorationTrouble = .{
        .gain = if (pushes_have_begun) options.exploration_trouble_gain else 0,
        .scale = options.exploration_trouble_scale,
    };
    const trouble_error: f32 = params.layout.world_f.trouble_errors.load(world, 0);
    const trouble_share: f32 = robot.troubleShare(trouble_error, trouble.scale);
    const spread: f32 = robot.troubledSpread(options.exploration_spread, trouble, trouble_share);
    // The numbers explored in the action's own units: a tracker's every number; a world commanded by pose's limbs'
    // stiffnesses, after its joints' numbers, which take their own spreads.
    const explores_as_pose: bool = isPoseWorld(world);
    const offset_count: u32 = params.counts.action_count - params.counts.limb_count;
    if (explores_as_pose) {
        explorePoseCommand(world, spread, noise_filter);
    }
    var number: u32 = if (explores_as_pose) offset_count else 0;
    while (number < actionWidth()) : (number += 1) {
        exploreNumber(world, number, spread, noise_filter);
    }
}

/// ONE NUMBER OF A DECISION's ACTION AS IT IS GIVEN (`filter_decision`): robot.zig's rule (`robot.givenAtDecision`),
/// the one the CPU fleet's recorded decision gives by - the choice made zero where it is not finite, blended into
/// the number given before at `share`, copied at a share of 1.
fn givenAtDecision(chosen_raw: f32, previous: f32, share: f32) f32 {
    return robot.givenAtDecision(chosen_raw, previous, share);
}

/// THE ACTION FILTER AT EACH DECISION (the trainer's `giveAction`), one world per invocation: the policy's explored
/// choice (`chosen_actions`) - each non-finite number made zero first, never into the physics - blended into the
/// action given at the previous decision (`actions`, at rest after a reset): the joints' offsets at `decision_filter`,
/// the limbs' stiffnesses after them at `decision_stiffness_filter`, each by the CPU's own
/// `robot.filteredActionNumber`. A number at a share of 1 is copied exactly - a blend would turn a negative zero
/// positive. The result is the decision's action, which the physics-rate filter then ramps in (`filter_actions`).
///
/// AND THE DECISION WITHOUT ITS NOISE, where the records keep it (`recordsCleanDecisions`): the choice as it was
/// before the exploration (`clean_chosen_actions`) through the same rule from the same action before, into
/// `clean_actions` - so a world that explored nothing holds its action there to the bit.
///
/// A WORLD A STUDENT ACTS IN (`studentActsIn`) holds two forms: its action is the student's pose command, and its
/// clean choice its teacher's, a tracker's offsets. The teacher's is given from the action before IN A TRACKER's FORM
/// (`tracker_actions`, what the policy read as it chose): the offsets a tracker in the world's place would be given
/// at this decision, the filter's state the student's own.
pub fn filter_decision(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const options: StepOptions = params.options;
    const arrays: WorldStateLayout = params.layout.world_f;
    const offset_count: u32 = params.counts.action_count - params.counts.limb_count;
    const keeps_clean: bool = recordsCleanDecisions();
    const clean_is_teachers: bool = keeps_clean and studentActsIn(world);
    var number: u32 = 0;
    while (number < params.counts.action_count) : (number += 1) {
        const is_offset: bool = number < offset_count;
        const share: f32 = if (is_offset) options.decision_filter else options.decision_stiffness_filter;
        const previous: f32 = arrays.actions.load(world, number);
        const chosen_raw: f32 = arrays.chosen_actions.load(world, number);
        arrays.actions.store(world, number, givenAtDecision(chosen_raw, previous, share));
        if (keeps_clean) {
            const clean_raw: f32 = arrays.clean_chosen_actions.load(world, number);
            const tracker_previous: f32 = arrays.tracker_actions.load(world, number);
            const clean_previous: f32 = if (clean_is_teachers) tracker_previous else previous;
            arrays.clean_actions.store(world, number, givenAtDecision(clean_raw, clean_previous, share));
        }
    }
}

/// EACH WORLD's EPISODE JUDGED, one invocation per world, after its rewards - robot.zig's `judgeEpisode`, the CPU
/// fleet's own rule: its counters advanced (a decision more), grace, failure, aftermath, return and end decided from
/// the error from home `judge_tracking` stored and the termination's limits, the verdict into `episode_flags`. For a
/// world on a way the error and the clip's end are home's; for any other, its reference's.
pub fn judge_episode(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    if (params.counts.reference_feature_frames == 0) {
        return;
    }
    const state: WorldStateLayout = params.layout.world_f;
    const integers: WorldIntegersLayout = params.layout.world_u;
    const options: StepOptions = params.options;
    // The error from home (`home_tracking_errors`): the reference's own for a world on no way.
    var err_from_home: robot.TrackingError = undefined;
    inline for (@typeInfo(robot.TrackingError).@"struct".field_names, 0..) |field_name, term| {
        @field(err_from_home, field_name) = state.home_tracking_errors.load(world, term);
    }
    const judgement_weights: JudgementWeights = loadJudgementWeights();
    // The step counter advanced before the judgement reads it, as the fleet's `step` advances it.
    var counters: robot.EpisodeCounters = .{
        .steps = integers.episode_steps.load(world, 0) + 1,
        .aftermath_steps_left = integers.aftermath_steps_left.load(world, 0),
        .return_streak = integers.return_streaks.load(world, 0),
        .steps_since_loss = integers.steps_since_loss.load(world, 0),
    };
    const rules: robot.EpisodeRules = .{
        .grace_steps = options.grace_steps,
        .aftermath_steps = options.aftermath_steps,
        .return_steps = options.return_steps,
        .max_steps = options.max_steps,
        .keeps_aftermath = world < options.aftermath_world_count,
    };
    // Over when another decision would run home past its clip's last frame (`robot.ReferencePlayhead.reachesPast`): a
    // way's own clip running out ends nothing.
    const steps_ahead: u32 = options.decision_physics_steps;
    const home_moment: HomeMoment = homeMomentOf(world);
    const clip_over: bool = home_moment.head.reachesPast(steps_ahead, clipLastFrame(home_moment.clip));
    const limits: robot.Termination = judgement_weights.termination;
    const verdict: robot.EpisodeVerdict = robot.judgeEpisode(&counters, rules, err_from_home, limits, clip_over);
    integers.episode_steps.store(world, 0, counters.steps);
    integers.aftermath_steps_left.store(world, 0, counters.aftermath_steps_left);
    integers.return_streaks.store(world, 0, counters.return_streak);
    integers.steps_since_loss.store(world, 0, counters.steps_since_loss);
    // A watched push, after the judgement - the fleet's step's (`robot.settleWatchedPush`).
    var watched_left: u32 = integers.watched_push_left.load(world, 0);
    const watched_end: robot.WatchedPushEnd = robot.settleWatchedPush(&watched_left, verdict);
    integers.watched_push_left.store(world, 0, watched_left);
    var flags: u32 = 0;
    if (watched_end.isCounted()) {
        flags |= episodeFlagBit(.watched_push_settled);
    }
    if (watched_end.cameBack()) {
        flags |= episodeFlagBit(.watched_push_came_back);
    }
    if (verdict.lost) {
        flags |= episodeFlagBit(.lost);
    }
    if (verdict.returned) {
        flags |= episodeFlagBit(.returned);
    }
    if (verdict.in_aftermath) {
        flags |= episodeFlagBit(.in_aftermath);
    }
    if (verdict.aftermath_begins) {
        flags |= episodeFlagBit(.aftermath_begins);
    }
    if (verdict.finished) {
        flags |= episodeFlagBit(.finished);
    }
    if (verdict.ends_at_loss) {
        flags |= episodeFlagBit(.ends_at_loss);
    }
    if (verdict.capped) {
        flags |= episodeFlagBit(.capped);
    }
    integers.episode_flags.store(world, 0, flags);
    integers.return_lengths.store(world, 0, verdict.return_length);
}

/// THE SHARE OF ITS RAMP world `world`, commanded by pose, takes at this physics step (`robot.poseRampShare`): from the
/// steps of its decision taken (`decision_steps`) and the decision's steps.
fn worldRampShare(world: u32) f32 {
    const steps_taken: u32 = params.layout.world_u.decision_steps.load(world, 0);
    return robot.poseRampShare(steps_taken, params.options.decision_physics_steps);
}

/// THE ACTION FILTER, one invocation per world and number of the action, before each physics step: the world's applied
/// action moved toward its policy's by the task's share (`robot.filteredActionNumber`, as robot_track's `driveOnce`
/// filters it) - so a new decision ramps in over its physics steps rather than jumping at its start; 1 is none.
///
/// A WORLD COMMANDED BY POSE moves its joints' numbers along a straight RAMP instead (`worldRampShare`,
/// `robot.poseRampShare`): from where they stood at the decision's start to its command, a share of the way at each
/// physics step, arriving at the decision's last. A tracker's target moves at every physics step - its reference goes
/// on beneath its action - and a pose held for a whole decision stops while the tracker's goes on: its joints leave the
/// decision moving at another speed. On the ramp a world aims where a tracker aims at every step, but for the
/// reference's curve between them and the tracker's change of action at the decision's start. Measured on Geno
/// following a tracker's filtered decisions with its joints at up to five radians a second (robotgpu_tests' check of
/// the pose command): the ramp left the joints' velocities 0.32 rad/s from the tracker's after a decision, holding the
/// mean of its two aims 1.4; on the floor the bodies 8.1 mm from the tracker's on the ramp, 8.7 held. Its limbs'
/// stiffnesses keep the task's share, as a tracker's do: no reference moves beneath a stiffness.
pub fn filter_actions(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.action_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const number: u32 = handled.element;
    const state: WorldStateLayout = params.layout.world_f;
    const asked: f32 = state.actions.load(world, number);
    const applied: f32 = state.applied_actions.load(world, number);
    // The joints' offsets first, then one stiffness per limb (`actionWidth`): each part at its own share.
    const offset_count: u32 = params.counts.action_count - params.counts.limb_count;
    const is_offset: bool = number < offset_count;
    const on_ramp: bool = is_offset and isPoseWorld(world);
    const offsets_share: f32 = if (on_ramp) worldRampShare(world) else params.options.action_filter;
    const share: f32 = if (is_offset) offsets_share else params.options.stiffness_filter;
    const filtered: f32 = robot.filteredActionNumber(share, asked, applied);
    state.applied_actions.store(world, number, filtered);
}

/// A joint's coordinates between the two rows `rows`: the row's own, or the two rows' a phase of the way between
/// (`robot.interpolateJointCoordinates`).
fn coordinatesBetween(
    rows: ReferenceRows,
    joint_type: robot.JointType,
    first_coordinate: u32,
) robot.JointCoordinates {
    const from: robot.JointCoordinates = loadClipCoordinates(rows.row, joint_type, first_coordinate);
    const to: robot.JointCoordinates = loadClipCoordinates(rows.next_row, joint_type, first_coordinate);
    return robot.interpolateJointCoordinates(joint_type, from, to, rows.phase);
}

// ------------------------------------------------------------------------------------------------------------------
// THE SERVO's TARGETS: a tracker's - its reference a step ahead, displaced by its action - or, for a world commanded by
// pose, its command placed in each joint's range with nothing under it (`robot.PoseCommandRange`). One joint's pieces
// first (`jointActionNumbers`, `trackerTargetOf`, `poseTargetOf`), then the kernels: the targets before each physics
// step (`reference_targets`), any world's decision re-expressed as a pose command (`aim_pose_commands`), and a pose
// world's start (`start_pose_commands`).
// ------------------------------------------------------------------------------------------------------------------

/// A JOINT's NUMBERS OF A WORLD's ACTION - one array of `actions`, `applied_actions` - a number per dof from the
/// joint's first, none for the free root's six (`servoRootDofCount`), which no action reaches. Held as a joint's
/// velocity is (`robot.JointVelocity`): a tracker's numbers are a displacement in velocity space.
fn jointActionNumbers(
    array: WorldArray(.world_f, .actions),
    world: u32,
    joint_type: robot.JointType,
    first_dof: u32,
) robot.JointVelocity {
    const root_dofs: u32 = servoRootDofCount();
    var numbers: robot.JointVelocity = .{};
    var dof_offset: u32 = 0;
    while (dof_offset < joint_type.dofCount()) : (dof_offset += 1) {
        const dof: u32 = first_dof + dof_offset;
        if (dof >= root_dofs) {
            numbers.numbers[dof_offset] = array.load(world, dof - root_dofs);
        }
    }
    return numbers;
}

/// A JOINT's NUMBERS AS THE PHYSICS-RATE FILTER WILL HAVE APPLIED THEM after `steps` of a decision's physics steps:
/// `applied` moved toward `given` by `share` once a step (`robot.filteredActionNumber`, as `filter_actions` moves it) -
/// `given` itself at a share of 1.
fn appliedAfterSteps(
    joint_type: robot.JointType,
    given: robot.JointVelocity,
    applied: robot.JointVelocity,
    steps: u32,
    share: f32,
) robot.JointVelocity {
    var filtered: robot.JointVelocity = applied;
    var step: u32 = 0;
    while (step < steps) : (step += 1) {
        var dof_offset: u32 = 0;
        while (dof_offset < joint_type.dofCount()) : (dof_offset += 1) {
            const now: f32 = filtered.numbers[dof_offset];
            filtered.numbers[dof_offset] = robot.filteredActionNumber(share, given.numbers[dof_offset], now);
        }
    }
    return filtered;
}

/// A JOINT's POSE COMMAND stored in a world's array of commands, a number per dof from the joint's first - an
/// action's array (`actions`, `applied_actions`, `previous_actions`) or the joints' alone (`aimed_pose_commands`),
/// whose numbers both run in dof order past the free root's six.
fn storeJointCommand(
    comptime kind_of_item: ItemKind,
    array: WorldArray(.world_f, kind_of_item),
    world: u32,
    joint_type: robot.JointType,
    first_dof: u32,
    command: Vec,
) void {
    const numbers: [4]f32 = command;
    const first_number: u32 = first_dof - servoRootDofCount();
    var dof_offset: u32 = 0;
    while (dof_offset < joint_type.dofCount()) : (dof_offset += 1) {
        array.store(world, first_number + dof_offset, numbers[dof_offset]);
    }
}

/// A JOINT's REFERENCE `steps` PHYSICS STEPS AHEAD of world `world`'s playhead, held at the clip's last frame: its
/// coordinates between the two rows around that time (`robot.interpolateJointCoordinates`); through a blend, the two
/// motions' so, taken between at the blend's weight there. What a tracker's action displaces (`trackerTargetOf`), and
/// what a pose command is read against in a tracker's form (`recordCommandAsTracker`).
fn referenceCoordinatesAhead(
    world: u32,
    joint: u32,
    joint_type: robot.JointType,
    steps: u32,
) robot.JointCoordinates {
    const first_coordinate: u32 = params.layout.model_u.joint_first_coordinate.load(joint);
    const aimed: DeviceReference = worldReference(world, steps);
    const arriving: robot.JointCoordinates = coordinatesBetween(aimed.rows, joint_type, first_coordinate);
    const weight: f32 = aimed.progress.weightIn(0);
    const blends_the_joint: bool = aimed.is_blending and weight < 1;
    if (!blends_the_joint) {
        return arriving;
    }
    const leaving: robot.JointCoordinates = coordinatesBetween(aimed.leaving_rows, joint_type, first_coordinate);
    return robot.interpolateJointCoordinates(joint_type, leaving, arriving, weight);
}

/// JOINT `joint`'s HOLD (`robot.TargetHold`): a hinge's or a slide's range where it has one, a boxed ball's rotation
/// box, else none - what `robot.clampHinges` and `robot.clampBalls` hold a tracker's target in.
fn targetHoldOf(joint: u32, joint_type: robot.JointType) robot.TargetHold {
    const constants: ModelConstantsLayout = params.layout.model_f;
    const has_range: bool = params.layout.model_u.jnt_limited.load(joint) != 0;
    const held_in_range: bool = (joint_type == .hinge or joint_type == .slide) and has_range;
    if (held_in_range) {
        return .ofRange(constants.joint_range.loadPair(joint));
    }
    const boxes: ModelTable(.model_f, .joint_box_numbers) = constants.ball_boxes;
    if (isBoxedBall(boxes, joint, joint_type)) {
        return .ofBox(loadBallBox(boxes, joint));
    }
    return .{};
}

/// A JOINT's TARGET UNDER A TRACKER's ACTION FROM A REFERENCE IN HAND (`trackerTargetOf`'s, and the backward's from a
/// step's record, `remake_step_start`): `reference` displaced by `applied`, scaled and integrated over a step of one
/// (`robot.integrateJointPosition`), then held (`targetHoldOf`): a hinge's or a slide's inside its range, a boxed
/// ball's inside its box (`robot.ballTargetInBox`).
fn trackerTargetFrom(
    joint: u32,
    joint_type: robot.JointType,
    reference: robot.JointCoordinates,
    applied: robot.JointVelocity,
) robot.JointCoordinates {
    // The action as a displacement in velocity space, scaled (the free root's numbers are none: `jointActionNumbers`).
    const scale: f32 = params.options.action_scale;
    var displacement: robot.JointVelocity = .{};
    var dof_offset: u32 = 0;
    while (dof_offset < joint_type.dofCount()) : (dof_offset += 1) {
        displacement.numbers[dof_offset] = scale * applied.numbers[dof_offset];
    }
    const displaced: robot.JointCoordinates = robot.integrateJointPosition(joint_type, reference, displacement, 1.0);
    const hold: robot.TargetHold = targetHoldOf(joint, joint_type);
    const target: robot.JointCoordinates = switch (hold.kind) {
        .none => displaced,
        .range => .ofSingle(clamp(displaced.single(), hold.range[0], hold.range[1])),
        .box => .ofBall(robot.ballTargetInBox(displaced.ballOrientation(), hold.box)),
    };
    return target;
}

/// A JOINT's TARGET UNDER A TRACKER's ACTION: the reference `steps` physics steps ahead of world `world`'s playhead,
/// displaced by `applied` - the joint's numbers of the applied action - as robot_track's `Fleet.driveOnce` forms a
/// target each physics step (`robot.applyAction`, then `robot.clampBalls` and `robot.clampHinges`):
///
///   * the reference ahead of the playhead, held at the clip's last frame - the coordinates between the two rows
///     around that time (`robot.interpolateJointCoordinates`); through a blend, the two motions' so, taken between at
///     the blend's weight there;
///   * the action added as a DISPLACEMENT IN VELOCITY SPACE: scaled by `action_scale` and integrated over a step of
///     one (`robot.integrateJointPosition`, which knows a hinge's offset is an angle added and a ball's is exp(a/2)
///     composed on its right, in the child's frame where its dofs live);
///   * a hinge's or a slide's target then held inside its range, and a boxed ball's inside its box
///     (`robot.ballTargetInBox`): a reference is in range, a reference plus an offset need not be, and a target past
///     a limit is a servo pushing against a wall.
///
/// At one step ahead, the servo's target (`reference_targets`); at a decision's last step, the decision's last aim
/// (`aim_pose_commands`).
fn trackerTargetOf(
    world: u32,
    joint: u32,
    joint_type: robot.JointType,
    steps: u32,
    applied: robot.JointVelocity,
) robot.JointCoordinates {
    const reference: robot.JointCoordinates = referenceCoordinatesAhead(world, joint, joint_type, steps);
    return trackerTargetFrom(joint, joint_type, reference, applied);
}

/// A JOINT's TARGET UNDER A POSE COMMAND (`robot.poseCommandTarget`): `applied`, the joint's numbers of the applied
/// command, placed in its range (`poseCommandRangeOfJoint`) - with no reference under it.
fn poseTargetOf(
    joint: u32,
    joint_type: robot.JointType,
    applied: robot.JointVelocity,
) robot.JointCoordinates {
    const range: robot.PoseCommandRange = poseCommandRangeOfJoint(joint, joint_type);
    const command: Vec = vec(applied.numbers[0], applied.numbers[1], applied.numbers[2]);
    return robot.poseCommandTarget(joint_type, range, command);
}

/// Whether world `world`'s joint of type `joint_type` is commanded by pose (`isPoseWorld`): every joint of those worlds
/// but a free root, which no servo drives - its target stays the reference's.
fn commandsPose(world: u32, joint_type: robot.JointType) bool {
    return isPoseWorld(world) and joint_type != .free;
}

/// THE SERVO's TARGETS, one invocation per world and joint, before each physics step: a tracker's joint aims at its
/// reference a physics step AFTER the playhead - where the reference is going, as SuperTrack's PD targets do -
/// displaced by its applied action (`trackerTargetOf`); a world commanded by pose aims at its applied command placed
/// in each joint's range (`poseTargetOf`, `StepOptions.pose_command_worlds`). Either way the action is the filter's
/// state (`filter_actions`).
pub fn reference_targets(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.joint_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const joint: u32 = handled.element;
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    const joint_type: robot.JointType = typeOfJoint(joint);
    const first_coordinate: u32 = tables.joint_first_coordinate.load(joint);
    const first_dof: u32 = tables.joint_first_dof.load(joint);
    const applied: robot.JointVelocity = jointActionNumbers(state.applied_actions, world, joint_type, first_dof);
    const target: robot.JointCoordinates = if (commandsPose(world, joint_type))
        poseTargetOf(joint, joint_type, applied)
    else
        trackerTargetOf(world, joint, joint_type, 1, applied);
    storeJointCoordinates(state.servo_targets, world, joint_type, first_coordinate, target);
}

/// A TRACKER's LAST AIM, AS A POSE COMMAND: where a tracker in world `world`'s place aims at the joint on the
/// decision's last physics step with `applied_last` - the joint's offsets as applied on that step - its reference
/// that many steps ahead displaced by them, held in the joint's box or limits (`trackerTargetOf`), read as a pose
/// command (`robot.poseCommandOf`). The world's own reference, whatever commands the world: for a tracker its own
/// last aim, and for a world a student acts in the aim of the teacher's offsets there.
fn trackerAimAsPoseCommand(
    world: u32,
    joint: u32,
    joint_type: robot.JointType,
    applied_last: robot.JointVelocity,
) Vec {
    const steps: u32 = params.options.decision_physics_steps;
    const last_target: robot.JointCoordinates = trackerTargetOf(world, joint, joint_type, steps, applied_last);
    const range: robot.PoseCommandRange = poseCommandRangeOfJoint(joint, joint_type);
    return robot.poseCommandOf(joint_type, range, last_target);
}

/// A JOINT's LAST AIM UNDER AN ACTION, AS A POSE COMMAND: where world `world`'s servo aims at the joint on the
/// decision's last physics step were `given` - the joint's numbers of an action - the action it was given, read as
/// a pose command (`robot.poseCommandOf`). A world commanded by pose: its command's own target (`poseTargetOf`). A
/// tracker: its reference that many steps ahead, displaced by the action as the physics-rate filter will have
/// applied it by then (`appliedAfterSteps` from `applied_actions`, `trackerAimAsPoseCommand`). The rule of
/// `aim_pose_commands` for an action in the world's own form: the one it took, and the one it would have taken
/// without its noise.
fn lastAimAsPoseCommand(
    world: u32,
    joint: u32,
    joint_type: robot.JointType,
    first_dof: u32,
    given: robot.JointVelocity,
) Vec {
    if (commandsPose(world, joint_type)) {
        const own_target: robot.JointCoordinates = poseTargetOf(joint, joint_type, given);
        const range: robot.PoseCommandRange = poseCommandRangeOfJoint(joint, joint_type);
        return robot.poseCommandOf(joint_type, range, own_target);
    }
    const state: WorldStateLayout = params.layout.world_f;
    const steps: u32 = params.options.decision_physics_steps;
    const applied: robot.JointVelocity = jointActionNumbers(state.applied_actions, world, joint_type, first_dof);
    const share: f32 = params.options.action_filter;
    const applied_last: robot.JointVelocity = appliedAfterSteps(joint_type, given, applied, steps, share);
    return trackerAimAsPoseCommand(world, joint, joint_type, applied_last);
}

/// EACH WORLD's DECISION RE-EXPRESSED AS A POSE COMMAND (`aimed_pose_commands`), one invocation per world and joint,
/// once the decision's actions are final and before its physics steps (`pose_aims_program`).
///
/// Through a decision a tracker's servo aims at a new target each physics step: the reference moves on beneath its
/// action, a step at a time. A world commanded by pose moves along a straight ramp from the command before to the one
/// it is given, arriving at the decision's last step (`filter_actions`). So the decision is given to it as its LAST
/// AIM: the target the tracker's servo aims at on the decision's last physics step - the reference that many steps
/// ahead, the action as the physics-rate filter will have applied it by then (`appliedAfterSteps`,
/// `trackerTargetOf`) - read as a pose command (`robot.poseCommandOf`). The ramp from the decision before's last aim
/// passes, at each step between, within the reference's curve of the tracker's own aim:
///
///     a decision of two physics steps, a tracker's joint, the decision before ending at c0
///         step 1   tracker aims at reference 1 ahead (+) action      pose world at (c0 + c2) / 2
///         step 2   tracker aims at reference 2 ahead (+) action      pose world at c2 = poseCommandOf(that aim)
///
/// A world commanded by pose is re-expressed by the same rule - its last aim is its own command's target, so its own
/// command as its ranges hold it - and a world's decision has one form whoever acts in it. The limbs' stiffnesses need
/// none: every world's pass through the same physics-rate filter, so a decision's are its given action's own.
///
/// TWO AIMS, where the records keep clean decisions (`recordsCleanDecisions`): the decision as it was taken
/// (`actions`, into `aimed_pose_commands`) and the decision without its exploration's noise (`clean_actions`, into
/// `clean_pose_commands`) - the same reference, the same filter's state, the same rule (`lastAimAsPoseCommand`), so
/// the two are one number where no noise was added. A pose record carries both (`record_rows`,
/// `robot.PoseRecordLayout`): the first is what the next decision starts from, the second what a student is taught.
///
/// A WORLD A STUDENT ACTS IN (`studentActsIn`): its clean action is its teacher's, a tracker's offsets
/// (`filter_decision`), so its second aim is where a tracker in its place would aim with them on the decision's last
/// step (`trackerAimAsPoseCommand`) - the offsets applied whole, a lane's physics-rate filter being at 1. Its two
/// aims then differ by more than noise: the first is the student's decision, the second the teacher's at the same
/// state.
pub fn aim_pose_commands(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.joint_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const joint: u32 = handled.element;
    const joint_type: robot.JointType = typeOfJoint(joint);
    if (joint_type == .free) {
        return;
    }
    const state: WorldStateLayout = params.layout.world_f;
    const first_dof: u32 = params.layout.model_u.joint_first_dof.load(joint);
    const given: robot.JointVelocity = jointActionNumbers(state.actions, world, joint_type, first_dof);
    const acted_aim: Vec = lastAimAsPoseCommand(world, joint, joint_type, first_dof, given);
    storeJointCommand(.action_joint_numbers, state.aimed_pose_commands, world, joint_type, first_dof, acted_aim);
    if (!recordsCleanDecisions()) {
        return;
    }
    const given_clean: robot.JointVelocity = jointActionNumbers(state.clean_actions, world, joint_type, first_dof);
    const clean_aim: Vec = if (studentActsIn(world))
        trackerAimAsPoseCommand(world, joint, joint_type, given_clean)
    else
        lastAimAsPoseCommand(world, joint, joint_type, first_dof, given_clean);
    storeJointCommand(.action_joint_numbers, state.clean_pose_commands, world, joint_type, first_dof, clean_aim);
}

/// A WORLD COMMANDED BY POSE BEGINS ITS EPISODE HOLDING ITS START POSE, one invocation per world and joint, last of
/// the new episodes' kernels: for such a world whose episode has just begun (`begin_reset`), the joint's numbers of
/// the pose command of its start pose (`robot.poseCommandOf`) become its command given and applied (`actions`,
/// `applied_actions`) and its action before (`previous_actions`, the action rate's) - its servo holding the body where
/// it was placed. A start clears a tracker's to zero, its reference with no offset; a pose command of zero is the
/// middle of every joint's range, a pose no start is in. The limbs' stiffnesses stay at the start's zero. A
/// tracker's world is left as its start left it.
pub fn start_pose_commands(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.joint_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const joint: u32 = handled.element;
    const joint_type: robot.JointType = typeOfJoint(joint);
    if (!commandsPose(world, joint_type)) {
        return;
    }
    const began: bool = params.layout.world_u.episode_flags.load(world, 0) & episodeFlagBit(.finished) != 0;
    if (!began) {
        return;
    }
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    const first_coordinate: u32 = tables.joint_first_coordinate.load(joint);
    const first_dof: u32 = tables.joint_first_dof.load(joint);
    const coordinates: robot.JointCoordinates =
        loadJointCoordinates(state.joint_positions, world, joint_type, first_coordinate);
    const range: robot.PoseCommandRange = poseCommandRangeOfJoint(joint, joint_type);
    const command: Vec = robot.poseCommandOf(joint_type, range, coordinates);
    storeJointCommand(.actions, state.actions, world, joint_type, first_dof, command);
    storeJointCommand(.actions, state.applied_actions, world, joint_type, first_dof, command);
    storeJointCommand(.actions, state.previous_actions, world, joint_type, first_dof, command);
}

/// A JOINT's POSE COMMAND AS A TRACKER's OFFSETS: the offsets that, on world `world`'s reference `steps` physics steps
/// ahead of its playhead (`referenceCoordinatesAhead`), aim where the world's command given aims (`poseTargetOf` of
/// its `actions`) - the two's difference in velocity space (`robot.jointPositionDifference`, the inverse of the
/// integration a tracker's target is made by: a hinge's angle between, a ball's turn composed on the reference's
/// right, the shorter way round) over the action's scale. A tracker given these numbers aims, on that step, where the
/// command aims, to rounding - its physics-rate filter at 1, the one share at which what it is given is what it
/// applies (robot_track's `Fleet.trackingSettings` refuses a lane below it). robot.zig's
/// `trackerOffsetsOfPoseCommands` is the same rule over a whole pose.
fn commandAsTrackerOffsets(
    world: u32,
    joint: u32,
    joint_type: robot.JointType,
    first_dof: u32,
    steps: u32,
) robot.JointVelocity {
    const state: WorldStateLayout = params.layout.world_f;
    const scale: f32 = params.options.action_scale;
    const given: robot.JointVelocity = jointActionNumbers(state.actions, world, joint_type, first_dof);
    const target: robot.JointCoordinates = poseTargetOf(joint, joint_type, given);
    const reference: robot.JointCoordinates = referenceCoordinatesAhead(world, joint, joint_type, steps);
    const displacement: robot.JointVelocity = robot.jointPositionDifference(joint_type, reference, target, 1.0);
    var offsets: robot.JointVelocity = .{};
    var dof_offset: u32 = 0;
    while (dof_offset < joint_type.dofCount()) : (dof_offset += 1) {
        offsets.numbers[dof_offset] = displacement.numbers[dof_offset] / scale;
    }
    return offsets;
}

/// A WORLD COMMANDED BY POSE's DECISION IN A TRACKER's FORM, its joints' numbers into world `world`'s record from
/// `action_at` (`record_rows`): each joint's offsets on its reference that aim, on the decision's last physics step,
/// where the world's command aims (`commandAsTrackerOffsets`, the decision's steps ahead) - so the world model and
/// the policy, which read a record's action as a tracker's, read the decision that was taken. The limbs' stiffnesses
/// are the given ones, as for any world.
fn recordCommandAsTracker(world: u32, action_at: u32) void {
    const first_dofs: ModelTable(.model_u, .joints) = params.layout.model_u.joint_first_dof;
    const state: WorldStateLayout = params.layout.world_f;
    const steps: u32 = params.options.decision_physics_steps;
    const root_dofs: u32 = servoRootDofCount();
    var joint: u32 = 0;
    while (joint < params.counts.joint_count) : (joint += 1) {
        const joint_type: robot.JointType = typeOfJoint(joint);
        if (joint_type == .free) {
            continue;
        }
        const first_dof: u32 = first_dofs.load(joint);
        const offsets: robot.JointVelocity = commandAsTrackerOffsets(world, joint, joint_type, first_dof, steps);
        var dof_offset: u32 = 0;
        while (dof_offset < joint_type.dofCount()) : (dof_offset += 1) {
            const number: u32 = first_dof + dof_offset - root_dofs;
            state.records.store(world, action_at + number, offsets.numbers[dof_offset]);
        }
    }
}

/// EACH WORLD's ACTION BEFORE ITS DECISION, IN A TRACKER's FORM (`tracker_actions`), one invocation per world, with
/// the policy's inputs: what the policy reads as the action applied before the decision it is about to make. A policy
/// reads every action as a tracker's - offsets on the reference - so:
///
///     a tracker's world            the action it was given at the decision before (`actions`), number for number
///     a world commanded by pose    its joints' numbers the offsets that, on its reference where the playhead
///                                  stands, aim where its command aims (`commandAsTrackerOffsets`, no step ahead) -
///                                  the aim its servo holds as the decision begins; its limbs' stiffnesses its own
///
/// The reference where the playhead stands is where a tracker's decision before aimed on its last physics step: a
/// tracker in the pose world's place, holding the same aim, would read these offsets as its action before. So the
/// policy's choice in a student's lane is the decision the policy itself would take there - what a lane taught by its
/// teacher is labelled with. robot_track's `Fleet.trackerOffsetsOfCommands` is the same rule on the host, where the
/// judge reads a student's teacher's label. Nothing is kept from one decision to the next: the offsets are made again
/// from `actions` and the reference each time, so a new episode, a skip of the reference and a way begun between two
/// decisions are each read as they stand.
///
/// AND THE POLICY's READING OF IT (`policy_actions_before`), which the kit's rows take: the same numbers, but a world
/// commanded by pose's joints each held inside the bound of the trackers' own actions (`robot.heldActionBefore`,
/// `StepOptions.lane_action_hold`). A student's command can stand far from the reference, its offsets several times
/// any the policy has read; held, the policy is asked at the nearest action before it knows. The true offsets stay
/// in `tracker_actions`: the decision filter gives the policy's answer from them (`filter_decision`), and a trainer
/// measures how far out they are.
pub fn tracker_actions(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const state: WorldStateLayout = params.layout.world_f;
    var number: u32 = 0;
    while (number < params.counts.action_count) : (number += 1) {
        const given: f32 = state.actions.load(world, number);
        state.tracker_actions.store(world, number, given);
        state.policy_actions_before.store(world, number, given);
    }
    if (!isPoseWorld(world)) {
        return;
    }
    const first_dofs: ModelTable(.model_u, .joints) = params.layout.model_u.joint_first_dof;
    const root_dofs: u32 = servoRootDofCount();
    const no_steps_ahead: u32 = 0;
    const hold: f32 = params.options.lane_action_hold;
    var joint: u32 = 0;
    while (joint < params.counts.joint_count) : (joint += 1) {
        const joint_type: robot.JointType = typeOfJoint(joint);
        if (joint_type == .free) {
            continue;
        }
        const first_dof: u32 = first_dofs.load(joint);
        const offsets: robot.JointVelocity =
            commandAsTrackerOffsets(world, joint, joint_type, first_dof, no_steps_ahead);
        var dof_offset: u32 = 0;
        while (dof_offset < joint_type.dofCount()) : (dof_offset += 1) {
            const joint_number: u32 = first_dof + dof_offset - root_dofs;
            const offset: f32 = offsets.numbers[dof_offset];
            state.tracker_actions.store(world, joint_number, offset);
            state.policy_actions_before.store(world, joint_number, robot.heldActionBefore(offset, hold));
        }
    }
}

/// EACH WORLD's RECORD for the learner's ring, one invocation per world - the row robot_latent_kit's
/// `buildStepRecords` packs on the host from a CPU fleet's replay, in the kit's layout (zn_mlp's `latRecordAction`,
/// `latRecordClock`, `latRecordRootPose`): the character's raw features, the action it took, its reference's clock
/// (`robot.ReferenceClock`: its playhead - its origin's row among every clip's tables, the physics steps played since
/// it, its speed - its placement, and its blend, the leaving playhead's origin a row too) and the root's world pose
/// (`Pose.numbers`) - where the character stood, which its features, all in the root's own frame, do not say. The
/// learner reads the reference from the clock (zn_mlp's `latReferenceOf`).
/// Run WHERE THE FLEET's `step` RECORDS: after the decision's action is given and before its physics, so the row is
/// the state the action was taken from. The features are the observation's first half - the character in its
/// root's frame, robot_track's `local` - as the observation program has just written it; the action is `actions`.
/// The clock's integers are kept as floats, like everything else in the ring (exact below 2^24). What is
/// left of the block after the root pose is padding: nothing writes it - the arena's zero stays, the zero a host's
/// record holds there - and nothing reads it.
/// Every world of the batch packs its record - a candidate too, in its lookahead (`Sim.stepCandidatesAhead`); which
/// worlds' records a ring keeps is the ring's to choose: a trainer's characters' ring takes its characters' blocks,
/// its candidates' ring their blocks during a lookahead.
/// A WORLD COMMANDED BY POSE records its decision in a tracker's form (`recordCommandAsTracker`): the world model and
/// the policy read a record's action as a tracker's. And where a pose student learns from them, each world packs its
/// POSE RECORD too (`pose_records`, `robot.PoseRecordLayout`): the decision's aim as it was taken and its aim without
/// its exploration's noise, both pose commands (`aimed_pose_commands`, `clean_pose_commands`, which
/// `pose_aims_program` writes before this kernel runs), and its limbs' stiffnesses as asked before the noise. The
/// command applied before the decision is not in it: it is the record before's aim.
pub fn record_rows(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    if (params.counts.reference_feature_frames == 0) {
        return;
    }
    const state: WorldStateLayout = params.layout.world_f;
    const counters: WorldIntegersLayout = params.layout.world_u;
    const tables: ModelTablesLayout = params.layout.model_u;
    const feature_count: u32 = @intCast(robot.localSize(params.counts.body_count));
    const action_count: u32 = params.counts.action_count;
    var feature: u32 = 0;
    while (feature < feature_count) : (feature += 1) {
        const raw_feature: f32 = state.observations.load(world, feature);
        state.records.store(world, feature, raw_feature);
    }
    var number: u32 = 0;
    while (number < action_count) : (number += 1) {
        const action: f32 = state.actions.load(world, number);
        state.records.store(world, feature_count + number, action);
    }
    // A world commanded by pose: its joints' numbers re-expressed in a tracker's form, the decision that was taken.
    if (isPoseWorld(world)) {
        recordCommandAsTracker(world, feature_count);
    }
    const clip: u32 = counters.world_clip.load(world, 0);
    const head: robot.ReferencePlayhead = worldPlayhead(world);
    const blend: robot.ReferenceBlend = worldBlend(world);
    const head_first_row: u32 = tables.clip_first_frame.load(clip);
    const leaving_first_row: u32 = tables.clip_first_frame.load(blend.leaving_clip);
    const placement: robot.ReferencePlacement = worldPlacement(world);
    const clock: robot.ReferenceClock = .ofRows(head, head_first_row, placement, blend, leaving_first_row);
    const clock_at: u32 = feature_count + action_count;
    const clock_numbers: [record_clock_numbers]f32 = clock.numbers();
    var clock_number: u32 = 0;
    while (clock_number < record_clock_numbers) : (clock_number += 1) {
        state.records.store(world, clock_at + clock_number, clock_numbers[clock_number]);
    }
    const root: u32 = params.counts.root_body;
    const root_pose: robot.Pose = .{
        .pos = state.body_positions.loadVec(world, root),
        .rot = state.body_orientations.loadVec(world, root),
    };
    const pose_at: u32 = clock_at + record_clock_numbers;
    const root_pose_numbers: [pose_numbers]f32 = root_pose.numbers();
    var pose_number: u32 = 0;
    while (pose_number < pose_numbers) : (pose_number += 1) {
        state.records.store(world, pose_at + pose_number, root_pose_numbers[pose_number]);
    }
    // Where a pose student learns from the records, the pose ring's record (`robot.PoseRecordLayout`): the decision's
    // aim as it was taken, its aim without its noise (`pose_aims_program` has run), and each limb's stiffness as it
    // was asked before the noise - a number that is not finite made zero, as the giving makes it.
    if (!recordsCleanDecisions()) {
        return;
    }
    const pose_layout: robot.PoseRecordLayout = poseRecordLayoutOf(params.counts);
    var command_number: u32 = 0;
    while (command_number < pose_layout.joint_numbers) : (command_number += 1) {
        const acted_aim: f32 = state.aimed_pose_commands.load(world, command_number);
        const clean_aim: f32 = state.clean_pose_commands.load(world, command_number);
        state.pose_records.store(world, pose_layout.actedAimAt() + command_number, acted_aim);
        state.pose_records.store(world, pose_layout.cleanAimAt() + command_number, clean_aim);
    }
    var limb: u32 = 0;
    while (limb < pose_layout.limb_count) : (limb += 1) {
        const asked_raw: f32 = state.clean_chosen_actions.load(world, pose_layout.joint_numbers + limb);
        const asked: f32 = if (isFinite(asked_raw)) asked_raw else 0.0;
        state.pose_records.store(world, pose_layout.cleanStiffnessesAt() + limb, asked);
    }
}

// ------------------------------------------------------------------------------------------------------------------
// THE STEP RECORD (nablamimic's N3b): each physics step of a recorded decision kept for its backward, as robot_track's
// `DecisionRecord.StepRecord` keeps a CPU fleet's (`Fleet.driveOnce`'s `keepStart` before the step, `keepTaken` after
// it) - the recompute form of dynaflow_plan.md 3.3: what the step began from and aimed at, from which the backward runs
// the forward again. Two kernels around the step (`keep_step_start_program`, `keep_step_taken_program`), the forward's
// own dispatches between them as they are - its one addition, Newton's active flags stored beside its forces
// (`constraint_row_active`, `newtonStore`); a world a step's block of each array (`step_record_positions` and its kin),
// at its place in the window (`stepRecordPlace`).
// ------------------------------------------------------------------------------------------------------------------

/// WHERE WORLD `world`'s PHYSICS STEP NOW IS KEPT in its step record: the recorded decision's place in the window
/// (`recorded_decision`), a decision's physics steps each, then the steps its decision has taken (`decision_steps`) -
/// robot_track's `DecisionRecord.steps[decision_steps_taken]` of the window's decision. At or past
/// `Counts.recorded_step_count`, the step is kept nowhere.
fn stepRecordPlace(world: u32) u32 {
    const steps_taken: u32 = params.layout.world_u.decision_steps.load(world, 0);
    return params.options.recorded_decision * params.options.decision_physics_steps + steps_taken;
}

/// `count` numbers of world `world`'s `source` kept in its step record `record` at step `place`, `count` numbers a
/// step.
fn keepWorldNumbers(
    comptime source_kind: ItemKind,
    comptime record_kind: ItemKind,
    source: WorldArray(.world_f, source_kind),
    record: WorldArray(.world_f, record_kind),
    world: u32,
    place: u32,
    count: u32,
) void {
    const first_kept: u32 = place * count;
    var number: u32 = 0;
    while (number < count) : (number += 1) {
        record.store(world, first_kept + number, source.load(world, number));
    }
}

/// WHERE A PHYSICS STEP BEGINS, KEPT - one invocation per world, before the step's first dispatch (robot_track's
/// `StepRecord.keepStart`): the world's coordinates and velocities, Newton's warm start - the last step's answer
/// (`newtonStore`) - and the physics-rate filter's state before the step filters it (`applied_actions`, before
/// `filter_actions`). A world whose step has no place in its record (`stepRecordPlace`) keeps nothing.
pub fn keep_step_start(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const place: u32 = stepRecordPlace(world);
    const has_a_place: bool = place < params.counts.recorded_step_count;
    if (!has_a_place) {
        return;
    }
    const counts: Counts = params.counts;
    const state: WorldStateLayout = params.layout.world_f;
    keepWorldNumbers(
        .coordinates,
        .step_record_coordinates,
        state.joint_positions,
        state.step_record_positions,
        world,
        place,
        counts.coordinate_count,
    );
    keepWorldNumbers(
        .dofs,
        .step_record_dofs,
        state.joint_velocities,
        state.step_record_velocities,
        world,
        place,
        counts.dof_count,
    );
    keepWorldNumbers(
        .dofs,
        .step_record_dofs,
        state.warmstart_accelerations,
        state.step_record_warm_accelerations,
        world,
        place,
        counts.dof_count,
    );
    keepWorldNumbers(
        .actions,
        .step_record_actions,
        state.applied_actions,
        state.step_record_applied_before,
        world,
        place,
        counts.action_count,
    );
}

/// WHAT A PHYSICS STEP AIMED AT AND MET, KEPT - one invocation per world, after the step program and before
/// `advance_frames` moves the reference on (robot_track's `StepRecord.keepTaken`): the action the step applied
/// (`applied_actions`, as `filter_actions` left it); the reference a physics step ahead of the playhead, joint by joint
/// (`referenceCoordinatesAhead`) - the pose a tracker's targets were made on (`reference_targets`), the free root's
/// among it, and kept for a world commanded by pose too, as the CPU fleet keeps it; and how many rows the step had and
/// which of them pushed at Newton's answer (`constraint_row_count`, `constraint_row_active`), as many flags as rows.
/// Where the record keeps Newton's answers (`Counts.keeps_newton_answers`, robotgpu_plan.md v9's A5): the answer and
/// the joint forces, and each row's force, residual and weight - what `newtonStore` left, for the walk's
/// `restore_newton_answer`.
pub fn keep_step_taken(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const place: u32 = stepRecordPlace(world);
    const has_a_place: bool = place < params.counts.recorded_step_count;
    if (!has_a_place) {
        return;
    }
    const counts: Counts = params.counts;
    const state: WorldStateLayout = params.layout.world_f;
    const integers: WorldIntegersLayout = params.layout.world_u;
    keepWorldNumbers(
        .actions,
        .step_record_actions,
        state.applied_actions,
        state.step_record_applied,
        world,
        place,
        counts.action_count,
    );
    const first_kept_coordinate: u32 = place * counts.coordinate_count;
    var joint: u32 = 0;
    while (joint < counts.joint_count) : (joint += 1) {
        const joint_type: robot.JointType = typeOfJoint(joint);
        const first_coordinate: u32 = params.layout.model_u.joint_first_coordinate.load(joint);
        const reference: robot.JointCoordinates = referenceCoordinatesAhead(world, joint, joint_type, 1);
        var offset: u32 = 0;
        while (offset < joint_type.posCount()) : (offset += 1) {
            const kept_at: u32 = first_kept_coordinate + first_coordinate + offset;
            state.step_record_reference_poses.store(world, kept_at, reference.numbers[offset]);
        }
    }
    const row_count: u32 = integers.constraint_row_count.load(world, 0);
    integers.step_record_row_counts.store(world, place, row_count);
    const first_kept_row: u32 = place * counts.constraint_capacity;
    var row: u32 = 0;
    while (row < row_count) : (row += 1) {
        const pushed: u32 = integers.constraint_row_active.load(world, row);
        integers.step_record_active_rows.store(world, first_kept_row + row, pushed);
    }
    // NEWTON's ANSWER (A5), where the record keeps it: what `newtonStore` left, for the walk to put back.
    if (counts.keeps_newton_answers == 0) {
        return;
    }
    keepWorldNumbers(
        .dofs,
        .step_record_answer_dofs,
        state.joint_accelerations,
        state.step_record_accelerations,
        world,
        place,
        counts.dof_count,
    );
    keepWorldNumbers(
        .dofs,
        .step_record_answer_dofs,
        state.constraint_joint_forces,
        state.step_record_joint_forces,
        world,
        place,
        counts.dof_count,
    );
    const rows: ConstraintRowsLayout = params.layout.efc_f;
    row = 0;
    while (row < row_count) : (row += 1) {
        const kept_at: u32 = first_kept_row + row;
        state.step_record_row_forces.store(world, kept_at, rows.constraint_force.load(world, row));
        state.step_record_row_residuals.store(world, kept_at, rows.constraint_residual.load(world, row));
        state.step_record_row_weights.store(world, kept_at, rows.constraint_weight.load(world, row));
    }
}

// ------------------------------------------------------------------------------------------------------------------
// THE STEP's BACKWARD (nablamimic's N3b): robot.zig's `stepBackward`, section by section, each a kernel in the shape of
// the forward kernel it reverses (dynaflow_plan.md 12.5's map), each element's arithmetic robot.zig's own function of
// one element - so the twin's numbers are the CPU's to the bit:
//
//     the positions' step      `position_step_backward`    world x joint   reverses `next_positions`
//     the velocity's bound     `velocity_bound_backward`   world x dof     reverses `next_velocities` and the bound
//     the passive forces       `passive_forces_backward`   world x joint   reverses `passive_joint_forces`
//     the floor's rows         `contact_rows_backward`     a world         reverses `constraint_rows`, the projection
//     the tree's geometry      `tree_geometry_backward`    a world         reverses the kinematics' placing
//     the inverse dynamics     `inverse_dynamics_backward` a world         reverses the forward's RNE
//     the servo                `servo_backward`            a world         reverses `servo_torques` and its kin
//
// Their numbers in the `adjoint_` arrays, a number a dof each. Between the bound and the passive forces, `stepBackward`
// takes the damped solve, Newton's optimum and the tree passes backwards: the next kernels (robotgpu_plan.md v8, C2).
// ------------------------------------------------------------------------------------------------------------------

/// World `world`'s joint's lanes of the dof array `array` (`robot.JointVelocity`): a number a dof, from the joint's
/// first dof `first_dof`, as many as a joint of type `joint_type` has.
fn loadJointLanes(
    comptime kind_of_item: ItemKind,
    array: WorldArray(.world_f, kind_of_item),
    world: u32,
    joint_type: robot.JointType,
    first_dof: u32,
) robot.JointVelocity {
    var lanes: robot.JointVelocity = .{};
    var lane: u32 = 0;
    while (lane < joint_type.dofCount()) : (lane += 1) {
        lanes.numbers[lane] = array.load(world, first_dof + lane);
    }
    return lanes;
}

/// `lanes` stored into world `world`'s joint's lanes of the dof array `array`, from the joint's first dof `first_dof`
/// (`loadJointLanes`'s inverse).
fn storeJointLanes(
    comptime kind_of_item: ItemKind,
    array: WorldArray(.world_f, kind_of_item),
    world: u32,
    joint_type: robot.JointType,
    first_dof: u32,
    lanes: robot.JointVelocity,
) void {
    var lane: u32 = 0;
    while (lane < joint_type.dofCount()) : (lane += 1) {
        array.store(world, first_dof + lane, lanes.numbers[lane]);
    }
}

/// THE POSITIONS' STEP BACKWARDS, one invocation per world and joint (robot.zig's `positionStepBackwardJoint`, by its
/// arithmetic `robot.positionStepBackwardLanes`): from the step's new velocities (`adjoint_next_velocities`) and the
/// new positions' cotangent along their tangents (`adjoint_next_position_cotangents`), the old positions' cotangent
/// (`adjoint_position_cotangents`, the joint's lanes written) and the step's reach added into the new velocities'
/// (`adjoint_next_velocity_cotangents`). Each joint reads and writes its own lanes alone, so no joint waits for
/// another.
pub fn position_step_backward(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.joint_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const joint: u32 = handled.element;
    const state: WorldStateLayout = params.layout.world_f;
    const joint_type: robot.JointType = typeOfJoint(joint);
    const first_dof: u32 = params.layout.model_u.joint_first_dof.load(joint);
    const velocities: robot.JointVelocity =
        loadJointLanes(.adjoint_dofs, state.adjoint_next_velocities, world, joint_type, first_dof);
    const next_tangent: robot.JointVelocity =
        loadJointLanes(.adjoint_dofs, state.adjoint_next_position_cotangents, world, joint_type, first_dof);
    const velocity_cotangent: robot.JointVelocity =
        loadJointLanes(.adjoint_dofs, state.adjoint_next_velocity_cotangents, world, joint_type, first_dof);
    const timestep: f32 = params.options.timestep;
    const lanes: robot.PositionStepLanes =
        robot.positionStepBackwardLanes(joint_type, velocities, timestep, next_tangent, velocity_cotangent);
    storeJointLanes(.adjoint_dofs, state.adjoint_position_cotangents, world, joint_type, first_dof, lanes.positions);
    const next_velocity_cotangents: WorldArray(.world_f, .adjoint_dofs) = state.adjoint_next_velocity_cotangents;
    storeJointLanes(.adjoint_dofs, next_velocity_cotangents, world, joint_type, first_dof, lanes.velocities);
}

/// THE VELOCITY's BOUND BACKWARDS, one invocation per world and dof (robot.zig's `velocityBoundBackwardDof`): the new
/// velocity's cotangent passed to v + dv where the step left that sum as it was, stopped where it bounded it - from
/// the step's starting velocity (`joint_velocities`: the backward's forward runs to Newton's answer, never on to the
/// integration that would move it) and its change (`adjoint_velocity_changes`). Into the new velocity's cotangent, in
/// place (`adjoint_next_velocity_cotangents`, the damped solve's input), and the old velocity's
/// (`adjoint_velocity_cotangents`): v' = v + dv hands it on whole.
pub fn velocity_bound_backward(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.dof_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const dof: u32 = handled.element;
    const state: WorldStateLayout = params.layout.world_f;
    const velocity: f32 = state.joint_velocities.load(world, dof);
    const change: f32 = state.adjoint_velocity_changes.load(world, dof);
    const next_velocity_bar: f32 = state.adjoint_next_velocity_cotangents.load(world, dof);
    const bound: f32 = params.options.max_velocity;
    const passed: f32 = robot.velocityBoundBackwardDof(velocity, change, bound, next_velocity_bar);
    state.adjoint_next_velocity_cotangents.store(world, dof, passed);
    state.adjoint_velocity_cotangents.store(world, dof, passed);
}

/// THE PASSIVE FORCES' OWN REACH BACKWARDS, one invocation per world and joint (robot.zig's
/// `passiveForcesBackwardJoint`, by its arithmetic `robot.passiveForcesBackwardLanes`): lambda (`adjoint_multipliers`)
/// times the joint's damping taken from its velocities' cotangent, and - a hinge's or a slide's spring - times its
/// stiffness from its position's (`adjoint_velocity_cotangents`, `adjoint_position_cotangents`, the joint's lanes in
/// place).
pub fn passive_forces_backward(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.joint_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const joint: u32 = handled.element;
    const state: WorldStateLayout = params.layout.world_f;
    const constants: ModelConstantsLayout = params.layout.model_f;
    const joint_type: robot.JointType = typeOfJoint(joint);
    const first_dof: u32 = params.layout.model_u.joint_first_dof.load(joint);
    const multipliers: robot.JointVelocity =
        loadJointLanes(.adjoint_dofs, state.adjoint_multipliers, world, joint_type, first_dof);
    const position_cotangent: robot.JointVelocity =
        loadJointLanes(.adjoint_dofs, state.adjoint_position_cotangents, world, joint_type, first_dof);
    const velocity_cotangent: robot.JointVelocity =
        loadJointLanes(.adjoint_dofs, state.adjoint_velocity_cotangents, world, joint_type, first_dof);
    const damping: f32 = constants.joint_damping.load(joint);
    const stiffness: f32 = constants.joint_stiffness.load(joint);
    const lanes: robot.PassiveForceLanes = robot.passiveForcesBackwardLanes(
        joint_type,
        damping,
        stiffness,
        multipliers,
        position_cotangent,
        velocity_cotangent,
    );
    storeJointLanes(.adjoint_dofs, state.adjoint_position_cotangents, world, joint_type, first_dof, lanes.positions);
    storeJointLanes(.adjoint_dofs, state.adjoint_velocity_cotangents, world, joint_type, first_dof, lanes.velocities);
}

/// FLOOR ROW `row`'s EDGE OF ITS CONTACT's PYRAMID - robot.zig's edge key: n + mu t_k, then n - mu t_k, k the edge
/// over two: the row's place among its contact's four rows, which the rows kernel packs together, tangent by tangent
/// and sign by sign (`packContactRows`) - the rows just before it from the same floor slot.
fn contactEdgeOf(world: u32, row: u32) u32 {
    const integers: WorldIntegersLayout = params.layout.world_u;
    const slot: u32 = integers.constraint_row_source.load(world, row);
    var edge: u32 = 0;
    while (edge < row) {
        const earlier: u32 = row - 1 - edge;
        const earlier_kind: u32 = integers.constraint_row_kind.load(world, earlier);
        const earlier_is_contact: bool = earlier_kind == @backingInt(robot.ConstraintKind.contact);
        const same_contact: bool = earlier_is_contact and integers.constraint_row_source.load(world, earlier) == slot;
        if (!same_contact) {
            break;
        }
        edge += 1;
    }
    return edge;
}

/// FLOOR ROW `row`'s OWN NUMBERS ON THE DEVICE (`robot.ContactRowNumbers`), as robot.zig reads a CPU's from its `Data`
/// (`contactRowNumbers`): its contact - the floor slot it came from (`floorContactIn`) - and its edge of the pyramid
/// (`contactEdgeOf`); u = J lambda over its nonzeros, in dof order (lambda: `adjoint_multipliers`); Newton's weight,
/// force and residual (`newtonStore`); robot.zig's contact defaults for its softness and impedance, as the projection
/// reads them; its violation and inertia; the contact's point and its body's root's subtree centre.
fn contactRowNumbersOf(world: u32, row: u32) robot.ContactRowNumbers {
    const integers: WorldIntegersLayout = params.layout.world_u;
    const rows: ConstraintRowsLayout = params.layout.efc_f;
    const state: WorldStateLayout = params.layout.world_f;
    const slot: u32 = integers.constraint_row_source.load(world, row);
    const contact: FloorContact = floorContactIn(world, slot);
    const edge: u32 = contactEdgeOf(world, row);
    const tangent_index: u32 = edge / 2;
    const edge_sign: f32 = if (edge % 2 == 0) 1.0 else -1.0;
    const edge_friction: f32 = edge_sign * contact.friction;
    const first_nonzero: u32 = row * params.counts.row_nonzero_capacity;
    const nonzero_count: u32 = integers.constraint_jacobian_nonzero_count.load(world, row);
    var multiplier_along: f32 = 0;
    var nonzero: u32 = 0;
    while (nonzero < nonzero_count) : (nonzero += 1) {
        const dof: u32 = integers.constraint_jacobian_dofs.load(world, first_nonzero + nonzero);
        const entry: f32 = rows.constraint_jacobian_values.load(world, first_nonzero + nonzero);
        multiplier_along += entry * state.adjoint_multipliers.load(world, dof);
    }
    const root: u32 = params.layout.model_u.body_root.load(contact.body);
    const numbers: robot.ContactRowNumbers = .{
        .contact_index = slot,
        .body = contact.body,
        .tangent_index = tangent_index,
        .edge_friction = edge_friction,
        .edge_direction = floor_contact_normal + splat(edge_friction) * contact.tangents[tangent_index],
        .multiplier_along = multiplier_along,
        .weight = rows.constraint_weight.load(world, row),
        .force = rows.constraint_force.load(world, row),
        .residual = rows.constraint_residual.load(world, row),
        .softness = .{},
        .impedance_curve = .{},
        .violation = rows.constraint_violation.load(world, row),
        .inertia = rows.constraint_inertia.load(world, row),
        .point = state.floor_slot_positions.loadVec(world, slot),
        .origin = state.subtree_centres_of_mass.loadVec(world, root),
    };
    return numbers;
}

/// w on dof `dof` of world `world` for a row (`robot.RowAdjoint.reachOn`): from the dof's lambda, its acceleration -
/// Newton's answer - and its velocity at the step's start.
fn rowReachOn(adjoint: robot.RowAdjoint, world: u32, dof: u32) f32 {
    const state: WorldStateLayout = params.layout.world_f;
    const multiplier: f32 = state.adjoint_multipliers.load(world, dof);
    const acceleration: f32 = state.joint_accelerations.load(world, dof);
    const velocity: f32 = state.joint_velocities.load(world, dof);
    return adjoint.reachOn(multiplier, acceleration, velocity);
}

/// The rows' backward of world `world` begun at nothing: its contacts' cotangents, its rows' velocity channel, its
/// axes' and its bodies' wrenches and inertias' cotangents zero - as robot.zig's `contactRowsIntoTree` clears its
/// scratch first.
fn clearRowsBackward(world: u32) void {
    const counts: Counts = params.counts;
    const state: WorldStateLayout = params.layout.world_f;
    const zero_vector: Vec = vec(0, 0, 0);
    var slot: u32 = 0;
    while (slot < counts.floor_slot_count) : (slot += 1) {
        state.adjoint_contact_distance_bars.store(world, slot, 0);
        state.adjoint_contact_point_bars.storeVec(world, slot, zero_vector);
        state.adjoint_contact_first_tangent_bars.storeVec(world, slot, zero_vector);
        state.adjoint_contact_second_tangent_bars.storeVec(world, slot, zero_vector);
    }
    var dof: u32 = 0;
    while (dof < counts.dof_count) : (dof += 1) {
        state.adjoint_channel_velocities.store(world, dof, 0);
        state.adjoint_axis_cotangents.storeForce(world, dof, .zero);
    }
    var body: u32 = 0;
    while (body < counts.body_count) : (body += 1) {
        state.adjoint_body_wrenches.storeForce(world, body, .zero);
        state.adjoint_inertia_cotangents.storeInertia(world, body, .zero);
    }
}

/// A body's chain of dofs - itself and every ancestor's - as the model's tables pack it, in dof order
/// (`body_chain_start`, `body_chain_length`, `chain_dofs`).
const BodyChain = struct {
    start: u32,
    length: u32,

    fn of(body: u32) BodyChain {
        const tables: ModelTablesLayout = params.layout.model_u;
        const chain: BodyChain = .{
            .start = tables.body_chain_start.load(body),
            .length = tables.body_chain_length.load(body),
        };
        return chain;
    }
};

/// One active floor row's share added to what the rows share, as robot.zig's `contactRowsIntoTree` adds it in the rows'
/// order: its contact's distance, point and tangent cotangents; the rows' velocity channel, over the row's nonzeros in
/// dof order (robot.zig's dense sum adds only products of zero besides, which change none of these); each axis's
/// cotangent up its body's chain, at w on that dof.
fn addRowShare(world: u32, row: u32, adjoint: robot.RowAdjoint, chain: BodyChain) void {
    const integers: WorldIntegersLayout = params.layout.world_u;
    const rows: ConstraintRowsLayout = params.layout.efc_f;
    const state: WorldStateLayout = params.layout.world_f;
    const slot: u32 = adjoint.contact_index;
    const distance_bar: f32 = state.adjoint_contact_distance_bars.load(world, slot);
    state.adjoint_contact_distance_bars.store(world, slot, distance_bar - adjoint.distance_share);
    // aref's damping, -b J v: v-bar -= D u b J.
    const first_nonzero: u32 = row * params.counts.row_nonzero_capacity;
    const nonzero_count: u32 = integers.constraint_jacobian_nonzero_count.load(world, row);
    var nonzero: u32 = 0;
    while (nonzero < nonzero_count) : (nonzero += 1) {
        const dof: u32 = integers.constraint_jacobian_dofs.load(world, first_nonzero + nonzero);
        const entry: f32 = rows.constraint_jacobian_values.load(world, first_nonzero + nonzero);
        const velocity_bar: f32 = state.adjoint_channel_velocities.load(world, dof);
        state.adjoint_channel_velocities.store(world, dof, velocity_bar - adjoint.velocity_reach * entry);
    }
    // J's own dependence on q: each dof above the body takes the edge's wrench times w - from its last dof up.
    var link: u32 = chain.length;
    while (link > 0) {
        link -= 1;
        const dof: u32 = params.layout.model_u.chain_dofs.load(chain.start + link);
        const reached: f32 = rowReachOn(adjoint, world, dof);
        const axis_bar: robot.Force = state.adjoint_axis_cotangents.loadForce(world, dof);
        state.adjoint_axis_cotangents.storeForce(world, dof, axis_bar.add(adjoint.edge_wrench.scale(reached)));
    }
    const point_bar: Vec = state.adjoint_contact_point_bars.loadVec(world, slot);
    state.adjoint_contact_point_bars.storeVec(world, slot, point_bar + adjoint.point_bar);
    const tangent_bars: WorldArray(.world_f, .adjoint_floor_slot_vectors) = if (adjoint.tangent_index == 0)
        state.adjoint_contact_first_tangent_bars
    else
        state.adjoint_contact_second_tangent_bars;
    const tangent_bar: Vec = tangent_bars.loadVec(world, slot);
    tangent_bars.storeVec(world, slot, tangent_bar + adjoint.tangent_bar);
}

/// THE FLOOR's ROWS BACKWARDS INTO THE TREE, one invocation per world (robot.zig's `contactRowsIntoTree`, to the bit):
/// every active floor row, in the rows' order - its own share by robot.zig's arithmetic (`robot.contactRowAdjointOf`,
/// then the motion its body's chain reaches at w, from its last dof up, and `robot.contactRowBars`), added to what the
/// rows share as robot.zig adds it (`addRowShare`) - then each contact's geometry, slot by slot in robot.zig's contact
/// order, taken back to its body (`robot.contactGeometryBackward`, into `adjoint_body_wrenches`). A world's rows share
/// its dofs and bodies, so one invocation adds them all, in order. lambda is the world's `adjoint_multipliers`; the
/// world stands where the step's forward left it at Newton's answer, its velocities the step's starting ones. A
/// limit's row has no backward here: robot.zig's refuses one.
pub fn contact_rows_backward(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const integers: WorldIntegersLayout = params.layout.world_u;
    const state: WorldStateLayout = params.layout.world_f;
    clearRowsBackward(world);
    const timestep: f32 = params.options.timestep;
    const recovery_cap: f32 = params.options.contact_recovery_cap;
    const row_count: u32 = integers.constraint_row_count.load(world, 0);
    var row: u32 = 0;
    while (row < row_count) : (row += 1) {
        const kind: u32 = integers.constraint_row_kind.load(world, row);
        const is_contact: bool = kind == @backingInt(robot.ConstraintKind.contact);
        const is_active: bool = integers.constraint_row_active.load(world, row) != 0;
        if (!is_contact or !is_active) {
            continue;
        }
        const numbers: robot.ContactRowNumbers = contactRowNumbersOf(world, row);
        var adjoint: robot.RowAdjoint = robot.contactRowAdjointOf(numbers, timestep, recovery_cap);
        const chain: BodyChain = .of(numbers.body);
        var reached_motion: robot.Motion = .zero;
        var link: u32 = chain.length;
        while (link > 0) {
            link -= 1;
            const dof: u32 = params.layout.model_u.chain_dofs.load(chain.start + link);
            const reached: f32 = rowReachOn(adjoint, world, dof);
            reached_motion = reached_motion.add(state.dof_axes.loadMotion(world, dof).scale(reached));
        }
        robot.contactRowBars(&adjoint, numbers, reached_motion);
        addRowShare(world, row, adjoint, chain);
    }
    // Each contact's geometry, slot by slot; a slot with no contact this step has none on robot.zig either.
    var slot: u32 = 0;
    while (slot < params.counts.floor_slot_count) : (slot += 1) {
        const contact: FloorContact = floorContactAt(world, slot) orelse continue;
        const geom: u32 = params.layout.model_u.floor_slot_geom.load(slot);
        const geom_type: GeomType = typeOfGeom(geom);
        const size: Vec = params.layout.model_f.geom_size.loadVec(geom);
        const has_radius: bool = geom_type == .sphere or geom_type == .capsule;
        const is_capsule: bool = geom_type == .capsule;
        // A capsule's frame turned to its axis, its local y in the world (`floor_contacts`).
        const geom_orientation: Vec = state.geom_orientations.loadVec(world, geom);
        const axis: Vec = if (is_capsule) rotate(geom_orientation, vec(0, 1, 0)) else vec(0, 0, 0);
        const root: u32 = params.layout.model_u.body_root.load(contact.body);
        const geometry: robot.ContactGeometry = .{
            .position = state.floor_slot_positions.loadVec(world, slot),
            .distance = state.floor_slot_distances.load(world, slot),
            .radius = if (has_radius) size[0] else 0,
            .normal = floor_contact_normal,
            .origin = state.subtree_centres_of_mass.loadVec(world, root),
            .is_capsule = is_capsule,
            .axis = axis,
        };
        const bars: robot.ContactBars = .{
            .point = state.adjoint_contact_point_bars.loadVec(world, slot),
            .tangents = .{
                state.adjoint_contact_first_tangent_bars.loadVec(world, slot),
                state.adjoint_contact_second_tangent_bars.loadVec(world, slot),
            },
            .distance = state.adjoint_contact_distance_bars.load(world, slot),
        };
        const wrench: robot.Force = state.adjoint_body_wrenches.loadForce(world, contact.body);
        const left_on_body: robot.Force = robot.contactGeometryBackward(geometry, bars);
        state.adjoint_body_wrenches.storeForce(world, contact.body, wrench.add(left_on_body));
    }
}

/// ONE BODY's OWN NUMBERS ON THE DEVICE, for its geometry's backward (`robot.BodyGeometryNumbers`), as robot.zig reads
/// a CPU's from its `Data` and its tree scratch (`bodyGeometryBackward`): its root's subtree centre and its
/// orientation; its one joint, where it has exactly one - its type, its anchor and axis in the world, its dofs' axis
/// cotangents (`adjoint_axis_cotangents`); its centre of mass, its own inertia and its placed inertia's cotangent
/// (`adjoint_inertia_cotangents`).
fn bodyGeometryNumbersOf(world: u32, body: u32) robot.BodyGeometryNumbers {
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    const has_one_joint: bool = tables.body_joint_count.load(body) == 1;
    const joint: u32 = tables.body_first_joint.load(body);
    var joint_type: robot.JointType = .free;
    var anchor: Vec = vec(0, 0, 0);
    var joint_axis: Vec = vec(0, 0, 0);
    var axis_cotangents: robot.JointAxisCotangents = .{};
    if (has_one_joint) {
        joint_type = typeOfJoint(joint);
        anchor = state.joint_anchors.loadVec(world, joint);
        joint_axis = state.joint_axes.loadVec(world, joint);
        const first_dof: u32 = tables.joint_first_dof.load(joint);
        axis_cotangents.count = joint_type.dofCount();
        var index: u32 = 0;
        while (index < axis_cotangents.count) : (index += 1) {
            axis_cotangents.forces[index] = state.adjoint_axis_cotangents.loadForce(world, first_dof + index);
        }
    }
    const root: u32 = tables.body_root.load(body);
    const numbers: robot.BodyGeometryNumbers = .{
        .origin = state.subtree_centres_of_mass.loadVec(world, root),
        .orientation = state.body_orientations.loadVec(world, body),
        .has_one_joint = has_one_joint,
        .joint_type = joint_type,
        .anchor = anchor,
        .joint_axis = joint_axis,
        .axis_cotangents = axis_cotangents,
        .centre = state.body_centres_of_mass.loadVec(world, body),
        .local_inertia = params.layout.model_f.body_local_inertia.loadInertia(body),
        .inertia_cotangent = state.adjoint_inertia_cotangents.loadInertia(world, body),
    };
    return numbers;
}

/// THE TREE's GEOMETRY BACKWARDS IN WORLD `world` (`tree_geometry_backward`'s, and the inverse dynamics' last pass).
fn treeGeometryBackwardInWorld(world: u32) void {
    const counts: Counts = params.counts;
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    var body: u32 = 1;
    while (body < counts.body_count) : (body += 1) {
        const placed: robot.Force = robot.bodyGeometryBackwardOf(bodyGeometryNumbersOf(world, body));
        const wrench: robot.Force = state.adjoint_body_wrenches.loadForce(world, body);
        state.adjoint_body_wrenches.storeForce(world, body, wrench.add(placed));
    }
    var leaf: u32 = counts.body_count;
    while (leaf > 1) {
        leaf -= 1;
        const parent: u32 = tables.body_parent.load(leaf);
        if (parent != robot.world_body) {
            const parent_wrench: robot.Force = state.adjoint_body_wrenches.loadForce(world, parent);
            const leaf_wrench: robot.Force = state.adjoint_body_wrenches.loadForce(world, leaf);
            state.adjoint_body_wrenches.storeForce(world, parent, parent_wrench.add(leaf_wrench));
        }
    }
    var dof: u32 = 0;
    while (dof < counts.dof_count) : (dof += 1) {
        const axis: robot.Motion = state.dof_axes.loadMotion(world, dof);
        const wrench: robot.Force = state.adjoint_body_wrenches.loadForce(world, tables.dof_body.load(dof));
        state.adjoint_channel_positions.store(world, dof, robot.dot6(axis, wrench));
    }
}

/// THE TREE's GEOMETRY BACKWARDS, one invocation per world (robot.zig's `treeGeometryBackward`, to the bit): each
/// body's joint axes' and placed inertia's cotangents left on it as a wrench about the frame's origin
/// (`robot.bodyGeometryBackwardOf`), added to the wrench it holds already (`adjoint_body_wrenches`: the contacts'); the
/// wrenches summed up the tree, leaf to root; then each dof reading its body's, q-bar_i = S_i . W_subtree(i), into the
/// positions' channel (`adjoint_channel_positions`). One invocation a world: the sum up the tree is a world's, in
/// robot.zig's order, as the forward's `subtree_bias_forces` sums its forces.
pub fn tree_geometry_backward(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    treeGeometryBackwardInWorld(world);
}

/// World `world`'s body `body`'s dofs as the velocity pass reads them (robot.zig's `bodyDofNumbers` with no
/// acceleration): each one's motion axis and axis rate in the tree's frame and its velocity, its acceleration none.
fn bodyDofMotionsOf(world: u32, body: u32) robot.BodyDofNumbers {
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    const first_dof: u32 = tables.body_first_dof.load(body);
    var dofs: robot.BodyDofNumbers = .{ .count = tables.body_dof_count.load(body) };
    var index: u32 = 0;
    while (index < dofs.count) : (index += 1) {
        const dof: u32 = first_dof + index;
        dofs.axes[index] = state.dof_axes.loadMotion(world, dof);
        dofs.axis_rates[index] = state.dof_axis_rates.loadMotion(world, dof);
        dofs.velocities[index] = state.joint_velocities.load(world, dof);
    }
    return dofs;
}

/// World `world`'s body `body`'s dofs (`robot.BodyDofNumbers`), as robot.zig reads a CPU's (`bodyDofNumbers`): each
/// one's motion axis and axis rate in the tree's frame, its velocity, and the channel's acceleration on it, from
/// `acceleration`.
fn bodyDofNumbersOf(
    world: u32,
    body: u32,
    comptime acceleration_kind: ItemKind,
    acceleration: WorldArray(.world_f, acceleration_kind),
) robot.BodyDofNumbers {
    const first_dof: u32 = params.layout.model_u.body_first_dof.load(body);
    var dofs: robot.BodyDofNumbers = bodyDofMotionsOf(world, body);
    var index: u32 = 0;
    while (index < dofs.count) : (index += 1) {
        dofs.accelerations[index] = acceleration.load(world, first_dof + index);
    }
    return dofs;
}

/// World `world`'s body `body`'s dofs' lanes of the tree's cotangents (`robot.BodyDofCotangents`): each dof's axis's,
/// its axis rate's, and the velocities' channel's.
fn bodyDofCotangentsOf(world: u32, body: u32) robot.BodyDofCotangents {
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    const first_dof: u32 = tables.body_first_dof.load(body);
    const count: u32 = tables.body_dof_count.load(body);
    var lanes: robot.BodyDofCotangents = .{};
    var index: u32 = 0;
    while (index < count) : (index += 1) {
        lanes.axis_cotangents[index] = state.adjoint_axis_cotangents.loadForce(world, first_dof + index);
        lanes.axis_rate_cotangents[index] = state.adjoint_axis_rate_cotangents.loadForce(world, first_dof + index);
        lanes.velocity_cotangents[index] = state.adjoint_channel_velocities.load(world, first_dof + index);
    }
    return lanes;
}

/// `lanes` stored back into world `world`'s body `body`'s dofs (`bodyDofCotangentsOf`'s inverse).
fn storeBodyDofCotangents(world: u32, body: u32, lanes: robot.BodyDofCotangents) void {
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    const first_dof: u32 = tables.body_first_dof.load(body);
    const count: u32 = tables.body_dof_count.load(body);
    var index: u32 = 0;
    while (index < count) : (index += 1) {
        state.adjoint_axis_cotangents.storeForce(world, first_dof + index, lanes.axis_cotangents[index]);
        state.adjoint_axis_rate_cotangents.storeForce(world, first_dof + index, lanes.axis_rate_cotangents[index]);
        state.adjoint_channel_velocities.store(world, first_dof + index, lanes.velocity_cotangents[index]);
    }
}

/// The inverse dynamics' backward of world `world` begun at nothing, as robot.zig's `inverseDynamicsBackward` clears
/// its outputs and its sweeps' cotangents: the channels, the forces', accelerations' and bodies' velocities'
/// cotangents, the wrenches and the axis rates' cotangents zero.
fn clearInverseDynamicsBackward(world: u32) void {
    const counts: Counts = params.counts;
    const state: WorldStateLayout = params.layout.world_f;
    var dof: u32 = 0;
    while (dof < counts.dof_count) : (dof += 1) {
        state.adjoint_channel_positions.store(world, dof, 0);
        state.adjoint_channel_velocities.store(world, dof, 0);
        state.adjoint_axis_rate_cotangents.storeForce(world, dof, .zero);
    }
    var body: u32 = 0;
    while (body < counts.body_count) : (body += 1) {
        state.adjoint_force_cotangents.storeMotion(world, body, .zero);
        state.adjoint_acceleration_cotangents.storeForce(world, body, .zero);
        state.adjoint_body_velocity_cotangents.storeForce(world, body, .zero);
        state.adjoint_body_wrenches.storeForce(world, body, .zero);
    }
}

/// A body's velocity in the channel: the world's (`body_velocities`) where the channel reads the velocities, none at
/// rest.
fn channelBodyVelocity(
    world: u32,
    body: u32,
    comptime channel: robot.DynamicsChannel,
) robot.Motion {
    if (!channel.velocities) {
        return .zero;
    }
    return params.layout.world_f.body_velocities.loadMotion(world, body);
}

/// THE VELOCITY PASS BACKWARDS IN WORLD `world` (robot.zig's `velocityPassBackward`, to the bit): each body's twist's
/// cotangent (`adjoint_body_velocity_cotangents`) read back through its joint (`robot.velocityThroughJointBackwardOf`:
/// its dofs' velocity cotangents into the velocities' channel, `adjoint_channel_velocities`, its axes' and axis rates'
/// into theirs) and what is left carried to its parent, last body first. The inverse dynamics' backward and the
/// bodies' states' (`body_states_backward`) both end with it, then the tree's geometry.
fn velocityPassBackwardInWorld(world: u32) void {
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    var leaf: u32 = params.counts.body_count;
    while (leaf > 1) {
        leaf -= 1;
        const parent: u32 = tables.body_parent.load(leaf);
        const velocity_cotangent: robot.Force = state.adjoint_body_velocity_cotangents.loadForce(world, leaf);
        var before_cotangent: robot.Force = velocity_cotangent;
        const has_one_joint: bool = tables.body_joint_count.load(leaf) == 1;
        if (has_one_joint) {
            const joint: u32 = tables.body_first_joint.load(leaf);
            const velocity_before: robot.Motion = state.body_velocities.loadMotion(world, parent);
            const reversed: robot.JointVelocityBackward = robot.velocityThroughJointBackwardOf(
                typeOfJoint(joint),
                bodyDofMotionsOf(world, leaf),
                velocity_before,
                velocity_cotangent,
                bodyDofCotangentsOf(world, leaf),
            );
            storeBodyDofCotangents(world, leaf, reversed.lanes);
            before_cotangent = reversed.before_cotangent;
        }
        if (parent != robot.world_body) {
            const parents: robot.Force = state.adjoint_body_velocity_cotangents.loadForce(world, parent);
            state.adjoint_body_velocity_cotangents.storeForce(world, parent, parents.add(before_cotangent));
        }
    }
}

/// THE INVERSE DYNAMICS' TREE BACKWARDS IN WORLD `world` (robot.zig's `inverseDynamicsBackward`, to the bit), in the
/// channel `channel` - lambda' ID(q, v, a), with the bodies' velocities and gravity, or y' M(q) a, at rest and
/// weightless - the channel's acceleration `acceleration` read against the cotangent `cotangent`, robot.zig's passes in
/// its order: the channel forward - each body's acceleration down the tree and its Newton-Euler force, the forces
/// summed up the tree; the projection backwards, a body's dofs at a time; the forces' cotangents down the tree; each
/// body's force backwards; the accelerations backwards, leaf to root, each carried to its parent; the velocity pass
/// backwards, leaf to root (the channel's velocities); then the tree's geometry (`treeGeometryBackwardInWorld`). Into
/// the channels: the positions' and the velocities' (`adjoint_channel_positions`, `adjoint_channel_velocities`), each
/// begun at zero. Every body holds one joint at most, as robot.zig's asserts.
fn inverseDynamicsBackwardInWorld(
    world: u32,
    comptime channel: robot.DynamicsChannel,
    comptime acceleration_kind: ItemKind,
    acceleration: WorldArray(.world_f, acceleration_kind),
    comptime cotangent_kind: ItemKind,
    cotangent: WorldArray(.world_f, cotangent_kind),
) void {
    const body_count: u32 = params.counts.body_count;
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    // ---- the channel forward: each body's acceleration and force, then the forces summed up the tree ----
    const world_acceleration: Vec = if (channel.gravity) -params.options.gravityVector() else vec(0, 0, 0);
    const world_motion: robot.Motion = .{ .ang = vec(0, 0, 0), .lin = world_acceleration };
    state.adjoint_tree_accelerations.storeMotion(world, robot.world_body, world_motion);
    state.adjoint_tree_forces.storeForce(world, robot.world_body, .zero);
    var body: u32 = 1;
    while (body < body_count) : (body += 1) {
        const parent: u32 = tables.body_parent.load(body);
        const parent_acceleration: robot.Motion = state.adjoint_tree_accelerations.loadMotion(world, parent);
        const dofs: robot.BodyDofNumbers = bodyDofNumbersOf(world, body, acceleration_kind, acceleration);
        const body_acceleration: robot.Motion =
            robot.channelBodyAccelerationOf(dofs, channel.velocities, parent_acceleration);
        state.adjoint_tree_accelerations.storeMotion(world, body, body_acceleration);
        const inertia: robot.Inertia = state.body_inertias.loadInertia(world, body);
        const body_velocity: robot.Motion = channelBodyVelocity(world, body, channel);
        const force: robot.Force = robot.bodyNewtonEulerForce(inertia, body_acceleration, body_velocity);
        state.adjoint_tree_forces.storeForce(world, body, force);
    }
    var leaf: u32 = body_count;
    while (leaf > 1) {
        leaf -= 1;
        const parent: u32 = tables.body_parent.load(leaf);
        if (parent != robot.world_body) {
            const parent_force: robot.Force = state.adjoint_tree_forces.loadForce(world, parent);
            const leaf_force: robot.Force = state.adjoint_tree_forces.loadForce(world, leaf);
            state.adjoint_tree_forces.storeForce(world, parent, parent_force.add(leaf_force));
        }
    }
    // ---- the projection backwards: each dof's axis and its body's summed force, a body at a time ----
    clearInverseDynamicsBackward(world);
    body = 1;
    while (body < body_count) : (body += 1) {
        const dofs: robot.BodyDofNumbers = bodyDofNumbersOf(world, body, acceleration_kind, acceleration);
        const first_dof: u32 = tables.body_first_dof.load(body);
        var dof_cotangents: [robot.JointVelocity.room]f32 = @splat(0);
        var index: u32 = 0;
        while (index < dofs.count) : (index += 1) {
            dof_cotangents[index] = cotangent.load(world, first_dof + index);
        }
        const body_force: robot.Force = state.adjoint_tree_forces.loadForce(world, body);
        const force_cotangent: robot.Motion = state.adjoint_force_cotangents.loadMotion(world, body);
        const lanes: robot.ProjectionLanes =
            robot.projectionBackwardOf(dofs, body_force, dof_cotangents, force_cotangent);
        index = 0;
        while (index < dofs.count) : (index += 1) {
            state.adjoint_axis_cotangents.storeForce(world, first_dof + index, lanes.axis_cotangents[index]);
        }
        state.adjoint_force_cotangents.storeMotion(world, body, lanes.force_cotangent);
    }
    // ---- the sum up the tree backwards: a child's summed force reads its parent's cotangent ----
    body = 1;
    while (body < body_count) : (body += 1) {
        const parent: u32 = tables.body_parent.load(body);
        if (parent != robot.world_body) {
            const own: robot.Motion = state.adjoint_force_cotangents.loadMotion(world, body);
            const parents: robot.Motion = state.adjoint_force_cotangents.loadMotion(world, parent);
            state.adjoint_force_cotangents.storeMotion(world, body, own.add(parents));
        }
    }
    // ---- each body's force backwards ----
    body = 1;
    while (body < body_count) : (body += 1) {
        const reversed: robot.BodyForceCotangents = robot.bodyForceBackward(
            state.body_inertias.loadInertia(world, body),
            state.adjoint_tree_accelerations.loadMotion(world, body),
            channelBodyVelocity(world, body, channel),
            state.adjoint_force_cotangents.loadMotion(world, body),
        );
        state.adjoint_acceleration_cotangents.storeForce(world, body, reversed.acceleration);
        state.adjoint_body_velocity_cotangents.storeForce(world, body, reversed.velocity);
        state.adjoint_inertia_cotangents.storeInertia(world, body, reversed.inertia);
    }
    // ---- the accelerations backwards, leaf to root: into each dof's rate, axis and velocity, and the parent ----
    leaf = body_count;
    while (leaf > 1) {
        leaf -= 1;
        const body_cotangent: robot.Force = state.adjoint_acceleration_cotangents.loadForce(world, leaf);
        const dofs: robot.BodyDofNumbers = bodyDofNumbersOf(world, leaf, acceleration_kind, acceleration);
        const lanes_before: robot.BodyDofCotangents = bodyDofCotangentsOf(world, leaf);
        const lanes: robot.BodyDofCotangents =
            robot.accelerationBackwardOf(dofs, channel.velocities, body_cotangent, lanes_before);
        storeBodyDofCotangents(world, leaf, lanes);
        const parent: u32 = tables.body_parent.load(leaf);
        if (parent != robot.world_body) {
            const parents: robot.Force = state.adjoint_acceleration_cotangents.loadForce(world, parent);
            state.adjoint_acceleration_cotangents.storeForce(world, parent, parents.add(body_cotangent));
        }
    }
    // ---- the velocity pass backwards, leaf to root: none at rest ----
    if (channel.velocities) {
        velocityPassBackwardInWorld(world);
    }
    treeGeometryBackwardInWorld(world);
}

/// THE INVERSE DYNAMICS' TREE BACKWARDS, one invocation per world (`inverseDynamicsBackwardInWorld`): lambda' ID(q, v,
/// a*) - the constraint solve's channel, with the bodies' velocities and gravity - at Newton's answer
/// (`joint_accelerations`) against lambda (`adjoint_multipliers`), into the channels.
pub fn inverse_dynamics_backward(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const state: WorldStateLayout = params.layout.world_f;
    const channel: robot.DynamicsChannel = robot.DynamicsChannel.inverse_dynamics;
    const lambda: WorldArray(.world_f, .adjoint_dofs) = state.adjoint_multipliers;
    inverseDynamicsBackwardInWorld(world, channel, .dofs, state.joint_accelerations, .adjoint_dofs, lambda);
}

/// THE STEP's OWN END MADE AGAIN, one invocation per world and dof (robot.zig's `stepBackward`, its first lines): the
/// step's velocity change - the damped one the forward again made (`velocity_changes`), or dt times Newton's answer -
/// and its new velocity, v + dv bounded as the advance bounds it: not finite, zero; else held within the model's bound
/// (`adjoint_velocity_changes`, `adjoint_next_velocities`).
pub fn step_velocities_again(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.dof_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const dof: u32 = handled.element;
    const state: WorldStateLayout = params.layout.world_f;
    const timestep: f32 = params.options.timestep;
    const has_damping: bool = params.layout.model_u.has_dof_damping.load(0) != 0;
    const change: f32 = if (has_damping)
        state.velocity_changes.load(world, dof)
    else
        timestep * state.joint_accelerations.load(world, dof);
    const unbounded: f32 = state.joint_velocities.load(world, dof) + change;
    const bound: f32 = params.options.max_velocity;
    const next_velocity: f32 = if (isFinite(unbounded)) clamp(unbounded, -bound, bound) else 0;
    state.adjoint_velocity_changes.store(world, dof, change);
    state.adjoint_next_velocities.store(world, dof, next_velocity);
}

/// THE DAMPED SOLVE BACKWARDS, one invocation per world (robot.zig's `stepBackward`, its damped solve): for a model
/// with damping, y = (M + h B)^-1 h dv-bar, the forward's damped factor solving (`DampedSolutionSolve`); a*-bar = h
/// dv-bar - h B y; the mass channel's acceleration a* - dv / h; and M(q)'s own dependence, y' M(q) (a* - dv / h)'s
/// gradient (`inverseDynamicsBackwardInWorld`, the mass channel), added into the old positions' cotangent. Without
/// damping, a*-bar = h dv-bar alone. dv-bar is the new velocities' cotangent as the bound left it.
pub fn damped_solve_backward(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const dof_count: u32 = params.counts.dof_count;
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    const timestep: f32 = params.options.timestep;
    const has_damping: bool = tables.has_dof_damping.load(0) != 0;
    var dof: u32 = 0;
    if (!has_damping) {
        while (dof < dof_count) : (dof += 1) {
            const velocity_bar: f32 = state.adjoint_next_velocity_cotangents.load(world, dof);
            state.adjoint_answer_cotangents.store(world, dof, timestep * velocity_bar);
        }
        return;
    }
    while (dof < dof_count) : (dof += 1) {
        const velocity_bar: f32 = state.adjoint_next_velocity_cotangents.load(world, dof);
        state.adjoint_damped_solutions.store(world, dof, timestep * velocity_bar);
    }
    const storage: DampedSolutionSolve = .{ .world = world };
    robot.solveLdl(storage, dof_count);
    dof = 0;
    while (dof < dof_count) : (dof += 1) {
        const damping: f32 = params.layout.model_f.joint_damping.load(tables.dof_joint.load(dof));
        const velocity_bar: f32 = state.adjoint_next_velocity_cotangents.load(world, dof);
        const damped: f32 = state.adjoint_damped_solutions.load(world, dof);
        state.adjoint_answer_cotangents.store(world, dof, timestep * velocity_bar - timestep * damping * damped);
        const acceleration: f32 = state.joint_accelerations.load(world, dof);
        const change: f32 = state.adjoint_velocity_changes.load(world, dof);
        state.adjoint_mass_accelerations.store(world, dof, acceleration - change / timestep);
    }
    const channel: robot.DynamicsChannel = robot.DynamicsChannel.mass_product;
    const mass_accelerations: WorldArray(.world_f, .adjoint_dofs) = state.adjoint_mass_accelerations;
    const damped_solutions: WorldArray(.world_f, .adjoint_dofs) = state.adjoint_damped_solutions;
    inverseDynamicsBackwardInWorld(world, channel, .adjoint_dofs, mass_accelerations, .adjoint_dofs, damped_solutions);
    dof = 0;
    while (dof < dof_count) : (dof += 1) {
        const position_bar: f32 = state.adjoint_position_cotangents.load(world, dof);
        const reach: f32 = state.adjoint_channel_positions.load(world, dof);
        state.adjoint_position_cotangents.store(world, dof, position_bar + reach);
    }
}

/// NEWTON's HESSIAN AT ITS ANSWER, H = M + J_A' D_A J_A, dense into world `world`'s `adjoint_hessian` (robot.zig's
/// `assembleNewtonHessian`, to the bit): the mass matrix's stored half mirrored, then each active row's weight times
/// its Jacobian's outer product, over its nonzeros in dof order - robot.zig's dense loop adds only products of zero
/// besides, which change no entry (an entry starts at +0, and none ever becomes -0).
fn assembleNewtonHessianInWorld(world: u32) void {
    const dof_count: u32 = params.counts.dof_count;
    const tables: ModelTablesLayout = params.layout.model_u;
    const integers: WorldIntegersLayout = params.layout.world_u;
    const rows: ConstraintRowsLayout = params.layout.efc_f;
    const state: WorldStateLayout = params.layout.world_f;
    const storage: HessianSolve = .{ .world = world };
    var row_index: u32 = 0;
    while (row_index < dof_count * dof_count) : (row_index += 1) {
        state.adjoint_hessian.store(world, row_index, 0);
    }
    var i: u32 = 0;
    while (i < dof_count) : (i += 1) {
        const row_start: u32 = tables.mass_row_start.load(i);
        var entry: u32 = 0;
        while (entry < tables.mass_row_entry_count.load(i)) : (entry += 1) {
            const j: u32 = tables.mass_entry_column.load(row_start + entry);
            const value: f32 = state.mass_matrix.load(world, row_start + entry);
            storage.setEntry(i, j, storage.entry(i, j) + value);
            if (j != i) {
                storage.setEntry(j, i, storage.entry(j, i) + value);
            }
        }
    }
    const row_count: u32 = integers.constraint_row_count.load(world, 0);
    var row: u32 = 0;
    while (row < row_count) : (row += 1) {
        if (integers.constraint_row_active.load(world, row) == 0) {
            continue;
        }
        const weight: f32 = rows.constraint_weight.load(world, row);
        const first_nonzero: u32 = row * params.counts.row_nonzero_capacity;
        const nonzero_count: u32 = integers.constraint_jacobian_nonzero_count.load(world, row);
        var first: u32 = 0;
        while (first < nonzero_count) : (first += 1) {
            const jacobian_i: f32 = rows.constraint_jacobian_values.load(world, first_nonzero + first);
            if (jacobian_i == 0) {
                continue;
            }
            const dof_i: u32 = integers.constraint_jacobian_dofs.load(world, first_nonzero + first);
            const weighted: f32 = jacobian_i * weight;
            var second: u32 = 0;
            while (second < nonzero_count) : (second += 1) {
                const jacobian_j: f32 = rows.constraint_jacobian_values.load(world, first_nonzero + second);
                const dof_j: u32 = integers.constraint_jacobian_dofs.load(world, first_nonzero + second);
                storage.setEntry(dof_i, dof_j, storage.entry(dof_i, dof_j) + weighted * jacobian_j);
            }
        }
    }
}

/// NEWTON's OPTIMUM BACKWARDS, one invocation per world (robot.zig's `stepBackward`, by the implicit function theorem
/// at Newton's answer): lambda = H^-1 a*-bar, H Newton's Hessian at the answer, its active rows held
/// (`assembleNewtonHessianInWorld`), factored and solved by robot.zig's own dense Cholesky (`robot.choleskyFactorOver`,
/// `robot.choleskySolveOver`); a world with no row, M^-1 a*-bar through the mass matrix's factor (`MultiplierSolve`).
/// lambda is also the applied forces' cotangent. A Hessian that will not factor - robot.zig asserts one never does at
/// Newton's own answer, whose rounds factored it - leaves lambda not a number, which no learner takes for a gradient.
pub fn newton_backward(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const dof_count: u32 = params.counts.dof_count;
    const state: WorldStateLayout = params.layout.world_f;
    var dof: u32 = 0;
    while (dof < dof_count) : (dof += 1) {
        state.adjoint_multipliers.store(world, dof, state.adjoint_answer_cotangents.load(world, dof));
    }
    const has_rows: bool = params.layout.world_u.constraint_row_count.load(world, 0) > 0;
    if (!has_rows) {
        const storage: MultiplierSolve = .{ .world = world };
        robot.solveLdl(storage, dof_count);
        return;
    }
    assembleNewtonHessianInWorld(world);
    const storage: HessianSolve = .{ .world = world };
    const factored: bool = robot.choleskyFactorOver(storage, dof_count);
    if (!factored) {
        dof = 0;
        while (dof < dof_count) : (dof += 1) {
            state.adjoint_multipliers.store(world, dof, nan(f32));
        }
        return;
    }
    robot.choleskySolveOver(storage, dof_count);
}

/// THE CONSTRAINT SOLVE's CHANNELS TAKEN OFF, one invocation per world and dof (robot.zig's `stepBackward`, after
/// lambda' ID's gradient): the old positions' and velocities' cotangents less the channels'.
pub fn take_channels_off(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.dof_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const dof: u32 = handled.element;
    const state: WorldStateLayout = params.layout.world_f;
    const position_bar: f32 = state.adjoint_position_cotangents.load(world, dof);
    const velocity_bar: f32 = state.adjoint_velocity_cotangents.load(world, dof);
    const position_reach: f32 = state.adjoint_channel_positions.load(world, dof);
    const velocity_reach: f32 = state.adjoint_channel_velocities.load(world, dof);
    state.adjoint_position_cotangents.store(world, dof, position_bar - position_reach);
    state.adjoint_velocity_cotangents.store(world, dof, velocity_bar - velocity_reach);
}

/// THE FLOOR's ROWS' CHANNELS ADDED, one invocation per world and dof (robot.zig's `stepBackward`, after the rows'
/// backward, where the world has rows): the old positions' and velocities' cotangents plus the channels'.
pub fn add_rows_channels(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.dof_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const dof: u32 = handled.element;
    const has_rows: bool = params.layout.world_u.constraint_row_count.load(world, 0) > 0;
    if (!has_rows) {
        return;
    }
    const state: WorldStateLayout = params.layout.world_f;
    const position_bar: f32 = state.adjoint_position_cotangents.load(world, dof);
    const velocity_bar: f32 = state.adjoint_velocity_cotangents.load(world, dof);
    const position_reach: f32 = state.adjoint_channel_positions.load(world, dof);
    const velocity_reach: f32 = state.adjoint_channel_velocities.load(world, dof);
    state.adjoint_position_cotangents.store(world, dof, position_bar + position_reach);
    state.adjoint_velocity_cotangents.store(world, dof, velocity_bar + velocity_reach);
}

/// World `world`'s servo law, as its options hold it (`robot.ServoLaw`).
fn servoLawOf() robot.ServoLaw {
    const options: StepOptions = params.options;
    const law: robot.ServoLaw = .{
        .frequency = options.servo_frequency,
        .damping = options.servo_damping,
        .max_acceleration = options.servo_max_acceleration,
    };
    return law;
}

/// The servo's backward of world `world` begun at nothing, as robot.zig's `servoTorquesBackward` clears its outputs:
/// the target's, its velocities' and the limbs' stiffnesses' cotangents, and the errors'.
fn clearServoBackward(world: u32) void {
    const state: WorldStateLayout = params.layout.world_f;
    var dof: u32 = 0;
    while (dof < params.counts.dof_count) : (dof += 1) {
        state.adjoint_target_cotangents.store(world, dof, 0);
        state.adjoint_target_velocity_cotangents.store(world, dof, 0);
        state.adjoint_error_cotangents.store(world, dof, 0);
    }
    var limb: u32 = 0;
    while (limb < params.counts.limb_count) : (limb += 1) {
        state.adjoint_stiffness_cotangents.store(world, limb, 0);
    }
}

/// THE SERVO BACKWARDS, one invocation per world (robot.zig's `servoTorquesBackward`, to the bit), from the torques'
/// cotangent - the applied forces', lambda (`adjoint_multipliers`) - at the servo's own forward, which the forward
/// again made (`servo_errors`; `servo_accelerations`, the root's solved). robot.zig's passes in its order: nu = [mu;
/// tau-bar_j], the root's multipliers solved from its 6 x 6 block (`rootBlockMultiplierSystem`,
/// `robot.rootBlockAcceleration`); nu' ID(q, v, a)'s gradient at the servo's accelerations
/// (`inverseDynamicsBackwardInWorld`) - the servo's reach to the state, in the channels; M nu; the law backwards, each
/// dof its clamp left free (`robot.servoLawBackwardOf`) - its error's cotangent, its velocity's added to the
/// velocities' channel, its moving target's, its limb's stiffness's summed over the limb in dof order; then the errors
/// backwards a joint at a time (`robot.servoErrorBackwardOf`), the pose's added to the positions' channel and the
/// target's written. With the servo off, no torque came from it, and its outputs stay zero.
pub fn servo_backward(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    clearServoBackward(world);
    if (params.options.servo == .off) {
        return;
    }
    const dof_count: u32 = params.counts.dof_count;
    const root_dofs: u32 = servoRootDofCount();
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    const options: StepOptions = params.options;
    // ---- the floating base backwards: nu = [mu; tau-bar_j], M_rr mu = -M_rj tau-bar_j ----
    var dof: u32 = 0;
    while (dof < dof_count) : (dof += 1) {
        state.adjoint_servo_multipliers.store(world, dof, state.adjoint_multipliers.load(world, dof));
    }
    if (root_dofs == 6) {
        const root_multipliers: [6]f32 = robot.rootBlockAcceleration(rootBlockMultiplierSystem(world));
        var root_dof: u32 = 0;
        while (root_dof < 6) : (root_dof += 1) {
            state.adjoint_servo_multipliers.store(world, root_dof, root_multipliers[root_dof]);
        }
    }
    const channel: robot.DynamicsChannel = robot.DynamicsChannel.inverse_dynamics;
    const nu: WorldArray(.world_f, .adjoint_dofs) = state.adjoint_servo_multipliers;
    inverseDynamicsBackwardInWorld(world, channel, .dofs, state.servo_accelerations, .adjoint_dofs, nu);
    const product: ServoMultiplierMassProduct = .{ .world = world };
    robot.multiplyByMassMatrix(product, dof_count);
    // ---- the law backwards, dof by dof ----
    const law: robot.ServoLaw = servoLawOf();
    const timestep: f32 = options.timestep;
    dof = root_dofs;
    while (dof < dof_count) : (dof += 1) {
        const moving_target: f32 = if (options.servo == .toward_motion)
            state.servo_target_velocities.load(world, dof)
        else
            0.0;
        const frequency: f32 = dofSpringFrequency(world, dof);
        const error_now: f32 = state.servo_errors.load(world, dof);
        const velocity: f32 = state.joint_velocities.load(world, dof);
        const request: f32 =
            robot.stableSpringAccelToward(error_now, velocity, moving_target, frequency, law.damping, timestep);
        const is_clamped: bool = @abs(request) > law.max_acceleration;
        if (is_clamped) {
            continue;
        }
        const limb: u32 = if (options.limb_stiffness == .enabled) tables.dof_limb.load(dof) else robot.no_limb;
        const acceleration_bar: f32 = state.adjoint_servo_mass_multipliers.load(world, dof);
        const share: robot.ServoLawCotangents = robot.servoLawBackwardOf(
            law,
            frequency,
            limb,
            timestep,
            error_now,
            velocity,
            moving_target,
            acceleration_bar,
        );
        state.adjoint_error_cotangents.store(world, dof, share.error_bar);
        const velocity_bar: f32 = state.adjoint_channel_velocities.load(world, dof);
        state.adjoint_channel_velocities.store(world, dof, velocity_bar + share.velocity_bar);
        state.adjoint_target_velocity_cotangents.store(world, dof, share.target_velocity_bar);
        if (share.limb != robot.no_limb) {
            const stiffness_bar: f32 = state.adjoint_stiffness_cotangents.load(world, share.limb);
            state.adjoint_stiffness_cotangents.store(world, share.limb, stiffness_bar + share.stiffness_bar);
        }
    }
    // ---- the errors backwards, a joint at a time: to the pose's tangent and the target's ----
    var joint: u32 = 0;
    while (joint < params.counts.joint_count) : (joint += 1) {
        const first_dof: u32 = tables.joint_first_dof.load(joint);
        const is_root: bool = first_dof < root_dofs;
        if (is_root) {
            continue;
        }
        const joint_type: robot.JointType = typeOfJoint(joint);
        const errors: robot.JointVelocity = loadJointLanes(.dofs, state.servo_errors, world, joint_type, first_dof);
        const error_bars: robot.JointVelocity =
            loadJointLanes(.adjoint_dofs, state.adjoint_error_cotangents, world, joint_type, first_dof);
        const positions: robot.JointVelocity =
            loadJointLanes(.adjoint_dofs, state.adjoint_channel_positions, world, joint_type, first_dof);
        const lanes: robot.ServoErrorLanes = robot.servoErrorBackwardOf(joint_type, errors, error_bars, positions);
        storeJointLanes(.adjoint_dofs, state.adjoint_channel_positions, world, joint_type, first_dof, lanes.positions);
        storeJointLanes(.adjoint_dofs, state.adjoint_target_cotangents, world, joint_type, first_dof, lanes.target);
    }
}

// ------------------------------------------------------------------------------------------------------------------
// THE DECISION BACKWARDS (nablamimic's N3b; robot_track's `Fleet.decisionBackward`): each physics step of a recorded
// decision taken back, last first, from its record at `backward_place` - its start made again, the step, the servo,
// the targets, the physics-rate filter, the cotangents carried to the step before (`decision_step_backward_program`) -
// then the decision's blend (`decision_blend_backward_program`).
// ------------------------------------------------------------------------------------------------------------------

/// World `world`'s joint `joint`'s reference coordinates as step `place` of its record keeps them
/// (`step_record_reference_poses`): the reference a step ahead its targets were made on.
fn recordedReferenceOf(
    world: u32,
    place: u32,
    joint: u32,
    joint_type: robot.JointType,
) robot.JointCoordinates {
    const first_coordinate: u32 = params.layout.model_u.joint_first_coordinate.load(joint);
    const first_kept: u32 = place * params.counts.coordinate_count + first_coordinate;
    const record: WorldArray(.world_f, .step_record_coordinates) = params.layout.world_f.step_record_reference_poses;
    var coordinates: robot.JointCoordinates = .{};
    var offset: u32 = 0;
    while (offset < joint_type.posCount()) : (offset += 1) {
        coordinates.numbers[offset] = record.load(world, first_kept + offset);
    }
    return coordinates;
}

/// `count` numbers of world `world`'s step record `record` at step `place` put back into `destination`
/// (`keepWorldNumbers`' inverse).
fn restoreWorldNumbers(
    comptime record_kind: ItemKind,
    comptime destination_kind: ItemKind,
    record: WorldArray(.world_f, record_kind),
    destination: WorldArray(.world_f, destination_kind),
    world: u32,
    place: u32,
    count: u32,
) void {
    const first_kept: u32 = place * count;
    var number: u32 = 0;
    while (number < count) : (number += 1) {
        destination.store(world, number, record.load(world, first_kept + number));
    }
}

/// NEWTON's ANSWER PUT BACK FROM THE STEP's RECORD, one invocation per world (robotgpu_plan.md v9's A5, C5's first
/// lever): in the walk's forward again (`forward_again_kept_program`), where the solve would run - the rows made and
/// projected before it as the step made them - the record's step `backward_place` puts back what `newtonStore` left
/// there: the accelerations, as the answer and as the next step's warm start; the joint forces; and each of the
/// step's rows' force, active flag, residual and weight. Everything the step's backward reads of Newton is then the
/// solve's own bits, without its rounds. A world with no rows kept its free acceleration and no force
/// (`newtonStoreFree`), and gets them back. TWO GUARDS: nothing where the simulator keeps no answers (its records are
/// sized to nothing); and where the forward again made other rows than the step kept - the step not made again
/// exactly - the accelerations NOT A NUMBER, so the walk's gradients say it (a trainer counts them not finite), never
/// one step's answer on another's rows.
pub fn restore_newton_answer(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const counts: Counts = params.counts;
    if (counts.keeps_newton_answers == 0) {
        return;
    }
    const place: u32 = params.options.backward_place;
    const state: WorldStateLayout = params.layout.world_f;
    const integers: WorldIntegersLayout = params.layout.world_u;
    const rows: ConstraintRowsLayout = params.layout.efc_f;
    const row_count: u32 = integers.step_record_row_counts.load(world, place);
    const rows_made_again: u32 = integers.constraint_row_count.load(world, 0);
    if (rows_made_again != row_count) {
        var dof: u32 = 0;
        while (dof < counts.dof_count) : (dof += 1) {
            state.joint_accelerations.store(world, dof, nan(f32));
        }
        return;
    }
    restoreWorldNumbers(
        .step_record_answer_dofs,
        .dofs,
        state.step_record_accelerations,
        state.joint_accelerations,
        world,
        place,
        counts.dof_count,
    );
    restoreWorldNumbers(
        .step_record_answer_dofs,
        .dofs,
        state.step_record_accelerations,
        state.warmstart_accelerations,
        world,
        place,
        counts.dof_count,
    );
    restoreWorldNumbers(
        .step_record_answer_dofs,
        .dofs,
        state.step_record_joint_forces,
        state.constraint_joint_forces,
        world,
        place,
        counts.dof_count,
    );
    const first_kept_row: u32 = place * counts.constraint_capacity;
    var row: u32 = 0;
    while (row < row_count) : (row += 1) {
        const kept_at: u32 = first_kept_row + row;
        rows.constraint_force.store(world, row, state.step_record_row_forces.load(world, kept_at));
        integers.constraint_row_active.store(world, row, integers.step_record_active_rows.load(world, kept_at));
        rows.constraint_residual.store(world, row, state.step_record_row_residuals.load(world, kept_at));
        rows.constraint_weight.store(world, row, state.step_record_row_weights.load(world, kept_at));
    }
}

/// A STEP's START MADE AGAIN FROM ITS RECORD, one invocation per world (robot_track's `Fleet.stepStartRemade`): the
/// record's step `backward_place` - the world's coordinates, velocities, Newton's warm start and the action the step
/// applied - put back into the world's state, and each joint's servo target made again as the step made it: a world
/// commanded by pose, its applied command placed in the joint's range (`poseTargetOf`); a tracker's joint, the
/// record's reference displaced by its applied offsets and held (`trackerTargetFrom`). The forward again
/// (`forward_again_program`) then stands the world where the step began, its servo's torques among it.
pub fn remake_step_start(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const place: u32 = params.options.backward_place;
    const counts: Counts = params.counts;
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    restoreWorldNumbers(
        .step_record_coordinates,
        .coordinates,
        state.step_record_positions,
        state.joint_positions,
        world,
        place,
        counts.coordinate_count,
    );
    restoreWorldNumbers(
        .step_record_dofs,
        .dofs,
        state.step_record_velocities,
        state.joint_velocities,
        world,
        place,
        counts.dof_count,
    );
    restoreWorldNumbers(
        .step_record_dofs,
        .dofs,
        state.step_record_warm_accelerations,
        state.warmstart_accelerations,
        world,
        place,
        counts.dof_count,
    );
    restoreWorldNumbers(
        .step_record_actions,
        .actions,
        state.step_record_applied,
        state.applied_actions,
        world,
        place,
        counts.action_count,
    );
    var joint: u32 = 0;
    while (joint < counts.joint_count) : (joint += 1) {
        const joint_type: robot.JointType = typeOfJoint(joint);
        const first_dof: u32 = tables.joint_first_dof.load(joint);
        const applied: robot.JointVelocity = jointActionNumbers(state.applied_actions, world, joint_type, first_dof);
        const target: robot.JointCoordinates = if (commandsPose(world, joint_type))
            poseTargetOf(joint, joint_type, applied)
        else
            trackerTargetFrom(joint, joint_type, recordedReferenceOf(world, place, joint, joint_type), applied);
        const first_coordinate: u32 = tables.joint_first_coordinate.load(joint);
        storeJointCoordinates(state.servo_targets, world, joint_type, first_coordinate, target);
    }
}

/// THE SERVO's REACH ADDED, one invocation per world and dof (robot_track's `decisionBackward`, after the servo's
/// backward): the old positions' and velocities' cotangents plus the servo's channels.
pub fn add_servo_channels(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.dof_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const dof: u32 = handled.element;
    const state: WorldStateLayout = params.layout.world_f;
    const position_bar: f32 = state.adjoint_position_cotangents.load(world, dof);
    const velocity_bar: f32 = state.adjoint_velocity_cotangents.load(world, dof);
    const position_reach: f32 = state.adjoint_channel_positions.load(world, dof);
    const velocity_reach: f32 = state.adjoint_channel_velocities.load(world, dof);
    state.adjoint_position_cotangents.store(world, dof, position_bar + position_reach);
    state.adjoint_velocity_cotangents.store(world, dof, velocity_bar + velocity_reach);
}

/// THE TARGETS BACKWARDS, one invocation per world and joint (robot_track's `commandTargetsBackward`, by robot.zig's
/// arithmetic): from the joint's target's cotangent along its tangent (`adjoint_target_cotangents`, the servo's), its
/// applied numbers' - a world commanded by pose through the joint's range (`robot.poseCommandTargetBackwardOf`), a
/// tracker's through its hold and its offsets' map from the record's reference (`robot.trackerTargetBackwardOf`) -
/// added into the applied action's cotangent (`adjoint_applied_cotangents`). The root, which no number reaches, is
/// skipped.
pub fn targets_backward(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.joint_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const joint: u32 = handled.element;
    const root_dofs: u32 = servoRootDofCount();
    const first_dof: u32 = params.layout.model_u.joint_first_dof.load(joint);
    const is_root: bool = first_dof < root_dofs;
    if (is_root) {
        return;
    }
    const state: WorldStateLayout = params.layout.world_f;
    const joint_type: robot.JointType = typeOfJoint(joint);
    const applied: robot.JointVelocity = jointActionNumbers(state.applied_actions, world, joint_type, first_dof);
    const target_bar: robot.JointVelocity =
        loadJointLanes(.adjoint_dofs, state.adjoint_target_cotangents, world, joint_type, first_dof);
    var offsets: robot.JointVelocity = .{};
    if (commandsPose(world, joint_type)) {
        const range: robot.PoseCommandRange = poseCommandRangeOfJoint(joint, joint_type);
        const command: Vec = vec(applied.numbers[0], applied.numbers[1], applied.numbers[2]);
        const bar: Vec = vec(target_bar.numbers[0], target_bar.numbers[1], target_bar.numbers[2]);
        const command_bar: [4]f32 = robot.poseCommandTargetBackwardOf(joint_type, range, command, bar);
        var lane: u32 = 0;
        while (lane < joint_type.dofCount()) : (lane += 1) {
            offsets.numbers[lane] = command_bar[lane];
        }
    } else {
        const place: u32 = params.options.backward_place;
        const reference: robot.JointCoordinates = recordedReferenceOf(world, place, joint, joint_type);
        const scale: f32 = params.options.action_scale;
        const hold: robot.TargetHold = targetHoldOf(joint, joint_type);
        offsets = robot.trackerTargetBackwardOf(joint_type, reference, applied, scale, hold, target_bar);
    }
    const first_number: u32 = first_dof - root_dofs;
    var lane: u32 = 0;
    while (lane < joint_type.dofCount()) : (lane += 1) {
        const applied_bar: f32 = state.adjoint_applied_cotangents.load(world, first_number + lane);
        state.adjoint_applied_cotangents.store(world, first_number + lane, applied_bar + offsets.numbers[lane]);
    }
}

/// THE PHYSICS-RATE FILTER BACKWARDS, one invocation per world and number of the action (robot_track's
/// `decisionBackward`, after the targets): a limb's stiffness's cotangent added to its number first, where the task's
/// limb stiffness is on; then what reached the applied action splits - the given action's gains the share the step
/// filtered at, the applied action before it keeps the rest. The joints' numbers' share: a world commanded by pose
/// along its ramp at the step taken back (`robot.poseRampShare`), a tracker's the task's filter; a limb's stiffness at
/// its own.
pub fn filter_backward(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.action_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const number: u32 = handled.element;
    const options: StepOptions = params.options;
    const state: WorldStateLayout = params.layout.world_f;
    const joint_numbers: u32 = params.counts.action_count - params.counts.limb_count;
    const is_offset: bool = number < joint_numbers;
    var applied_bar: f32 = state.adjoint_applied_cotangents.load(world, number);
    const takes_stiffness: bool = !is_offset and options.limb_stiffness == .enabled;
    if (takes_stiffness) {
        applied_bar += state.adjoint_stiffness_cotangents.load(world, number - joint_numbers);
    }
    const steps_taken: u32 = options.backward_place % options.decision_physics_steps;
    const joints_share: f32 = if (isPoseWorld(world))
        robot.poseRampShare(steps_taken, options.decision_physics_steps)
    else
        options.action_filter;
    const share: f32 = if (is_offset) joints_share else options.stiffness_filter;
    const given_bar: f32 = state.adjoint_given_cotangents.load(world, number);
    state.adjoint_given_cotangents.store(world, number, given_bar + share * applied_bar);
    state.adjoint_applied_cotangents.store(world, number, applied_bar * (1.0 - share));
}

/// THE COTANGENTS CARRIED TO THE STEP BEFORE, one invocation per world and dof (robot_track's `decisionBackward`:
/// after = before): what the step taken back gave its start - the old positions' and velocities' cotangents - becomes
/// the end's of the step before it.
pub fn carry_cotangents_back(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.dof_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const dof: u32 = handled.element;
    const state: WorldStateLayout = params.layout.world_f;
    state.adjoint_next_position_cotangents.store(world, dof, state.adjoint_position_cotangents.load(world, dof));
    state.adjoint_next_velocity_cotangents.store(world, dof, state.adjoint_velocity_cotangents.load(world, dof));
}

/// THE DECISION's BLEND BACKWARDS, one invocation per world and number of the action (robot_track's
/// `decisionBackward`, its last lines): given = f chosen + (1 - f) given before, at the decision's shares
/// (`decision_filter` for the joints' numbers, `decision_stiffness_filter` for a limb's): the choice's cotangent f of
/// the given's, the given before's 1 - f.
pub fn decision_blend_backward(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.action_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const number: u32 = handled.element;
    const options: StepOptions = params.options;
    const state: WorldStateLayout = params.layout.world_f;
    const joint_numbers: u32 = params.counts.action_count - params.counts.limb_count;
    const is_offset: bool = number < joint_numbers;
    const share: f32 = if (is_offset) options.decision_filter else options.decision_stiffness_filter;
    const given_bar: f32 = state.adjoint_given_cotangents.load(world, number);
    state.adjoint_chosen_cotangents.store(world, number, share * given_bar);
    state.adjoint_given_before_cotangents.store(world, number, (1.0 - share) * given_bar);
}

// ------------------------------------------------------------------------------------------------------------------
// A RECORDED DECISION's END MEASURED (nablamimic's N3b; robot_track's `keepDecisionEnd`): SuperMimic's tracking and
// soft termination of each world against its reference, each with its gradient in the world's state - first in its
// bodies (`tracking_backward`, `soft_termination_backward`), then read back through the tree (`body_states_backward`)
// - kept in the decision record (`keep_decision_end_program`).
// ------------------------------------------------------------------------------------------------------------------

/// A DECISION END's GRADIENT IN ONE WORLD's BODIES, as robot.zig's tracking and termination gradients write it
/// (`robot.requireTrackingGradientSink`; robot.zig's `BodyStateCotangents` on the CPU): each kind added into its
/// body's place - a pose's in `adjoint_body_state_poses` (the position's linear, the rotation's angular), a motion's
/// in `adjoint_body_state_motions` (the point velocity's linear, the angular velocity's angular).
const DeviceBodyStateSink = struct {
    world: u32,

    pub fn addPosition(sink: DeviceBodyStateSink, body: usize, gradient: Vec) void {
        const poses: WorldArray(.world_f, .adjoint_body_forces) = params.layout.world_f.adjoint_body_state_poses;
        const index: u32 = @intCast(body);
        const pose: robot.Force = poses.loadForce(sink.world, index);
        poses.storeForce(sink.world, index, .{ .ang = pose.ang, .lin = pose.lin + gradient });
    }

    pub fn addRotation(sink: DeviceBodyStateSink, body: usize, gradient: Vec) void {
        const poses: WorldArray(.world_f, .adjoint_body_forces) = params.layout.world_f.adjoint_body_state_poses;
        const index: u32 = @intCast(body);
        const pose: robot.Force = poses.loadForce(sink.world, index);
        poses.storeForce(sink.world, index, .{ .ang = pose.ang + gradient, .lin = pose.lin });
    }

    pub fn addVelocity(sink: DeviceBodyStateSink, body: usize, gradient: Vec) void {
        const motions: WorldArray(.world_f, .adjoint_body_forces) = params.layout.world_f.adjoint_body_state_motions;
        const index: u32 = @intCast(body);
        const motion: robot.Force = motions.loadForce(sink.world, index);
        motions.storeForce(sink.world, index, .{ .ang = motion.ang, .lin = motion.lin + gradient });
    }

    pub fn addAngular(sink: DeviceBodyStateSink, body: usize, gradient: Vec) void {
        const motions: WorldArray(.world_f, .adjoint_body_forces) = params.layout.world_f.adjoint_body_state_motions;
        const index: u32 = @intCast(body);
        const motion: robot.Force = motions.loadForce(sink.world, index);
        motions.storeForce(sink.world, index, .{ .ang = motion.ang + gradient, .lin = motion.lin });
    }
};

/// World `world`'s body-state cotangents at nothing, as robot.zig's `BodyStateCotangents.clear` leaves them.
fn clearBodyStateBars(world: u32) void {
    const state: WorldStateLayout = params.layout.world_f;
    var body: u32 = 0;
    while (body < params.counts.body_count) : (body += 1) {
        state.adjoint_body_state_poses.storeForce(world, body, .zero);
        state.adjoint_body_state_motions.storeForce(world, body, .zero);
    }
}

/// THE DECISION END's TRACKING IN THE BODIES, one invocation per world (robot_track's `trackingGradientOfState`, its
/// first half): SuperMimic's tracking total of the world against its reference where its playhead stands
/// (`robot.superMimicTrackingOver`, as the judge reads it) kept at the record's decision (`decision_record_tracking`),
/// and the total's gradient in each body's state (`robot.superMimicTrackingBackward`, the total's own gradient 1) into
/// the body-state cotangents, begun at nothing.
pub fn tracking_backward(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const sim: DeviceBodies = .{ .source = .world, .world = world };
    const reference: DeviceBodies = .{ .source = .reference, .reference = worldReference(world, 0) };
    const root: usize = params.counts.root_body;
    const scales: robot.SuperMimicScales = loadJudgementWeights().scales;
    const tracking: robot.SuperMimicTracking = robot.superMimicTrackingOver(DeviceBodies, sim, reference, root, scales);
    const place: u32 = params.options.recorded_decision;
    params.layout.world_f.decision_record_tracking.store(world, place, tracking.total);
    clearBodyStateBars(world);
    const sink: DeviceBodyStateSink = .{ .world = world };
    const total_gradient: f32 = 1.0;
    robot.superMimicTrackingBackward(
        DeviceBodies,
        DeviceBodyStateSink,
        sim,
        reference,
        root,
        scales,
        total_gradient,
        sink,
    );
}

/// THE DECISION END's SOFT TERMINATION IN THE BODIES, one invocation per world (robot_track's
/// `softTerminationGradientOfState`, its first half): how far the world's character has fallen against its reference
/// (`robot.superMimicSoftTermination`, the fall in the robot's metres, `StepOptions.metres_scale`, along the root's
/// up axis) kept at the record's decision (`decision_record_termination`), and its gradient in the root's state
/// (`robot.superMimicSoftTerminationBackward`, its own gradient 1) into the body-state cotangents, begun at nothing.
pub fn soft_termination_backward(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const sim: DeviceBodies = .{ .source = .world, .world = world };
    const reference: DeviceBodies = .{ .source = .reference, .reference = worldReference(world, 0) };
    const root: usize = params.counts.root_body;
    const scales: robot.SuperMimicScales = loadJudgementWeights().scales;
    const root_rest: robot.Quat = params.layout.model_f.body_rest_rotation.loadVec(params.counts.root_body);
    const fall: robot.SoftFall = .of(scales, params.options.metres_scale, robot.rootUpAxis(root_rest));
    const termination: f32 = robot.superMimicSoftTermination(DeviceBodies, sim, reference, root, fall);
    const place: u32 = params.options.recorded_decision;
    params.layout.world_f.decision_record_termination.store(world, place, termination);
    clearBodyStateBars(world);
    const sink: DeviceBodyStateSink = .{ .world = world };
    const termination_gradient: f32 = 1.0;
    robot.superMimicSoftTerminationBackward(
        DeviceBodies,
        DeviceBodyStateSink,
        sim,
        reference,
        root,
        fall,
        termination_gradient,
        sink,
    );
}

/// THE BODIES' STATES BACKWARDS, one invocation per world (robot.zig's `bodyStatesBackward`, to the bit): from each
/// body's state's cotangents (`adjoint_body_state_poses`, `adjoint_body_state_motions`), those of the positions along
/// their tangents (`adjoint_channel_positions`) and of the velocities (`adjoint_channel_velocities`). Begun at nothing;
/// each body's pose as a wrench about the frame's origin and its twist's cotangent (`robot.bodyStateBackwardOf`), the
/// velocity pass backwards (`velocityPassBackwardInWorld`), then the tree's geometry (`treeGeometryBackwardInWorld`).
/// The world stands forward-current at its state, as a decision's end leaves it (`observe_program`).
pub fn body_states_backward(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const counts: Counts = params.counts;
    const tables: ModelTablesLayout = params.layout.model_u;
    const state: WorldStateLayout = params.layout.world_f;
    var dof: u32 = 0;
    while (dof < counts.dof_count) : (dof += 1) {
        state.adjoint_channel_positions.store(world, dof, 0);
        state.adjoint_channel_velocities.store(world, dof, 0);
        state.adjoint_axis_cotangents.storeForce(world, dof, .zero);
        state.adjoint_axis_rate_cotangents.storeForce(world, dof, .zero);
    }
    state.adjoint_body_wrenches.storeForce(world, 0, .zero);
    state.adjoint_body_velocity_cotangents.storeForce(world, 0, .zero);
    state.adjoint_inertia_cotangents.storeInertia(world, 0, .zero);
    var body: u32 = 1;
    while (body < counts.body_count) : (body += 1) {
        const origin: Vec = state.subtree_centres_of_mass.loadVec(world, tables.body_root.load(body));
        const arm: Vec = state.body_positions.loadVec(world, body) - origin;
        const angular_velocity: Vec = state.body_velocities.loadMotion(world, body).ang;
        const pose_bars: robot.Force = state.adjoint_body_state_poses.loadForce(world, body);
        const motion_bars: robot.Force = state.adjoint_body_state_motions.loadForce(world, body);
        const bars: robot.BodyStateBars = .{
            .position = pose_bars.lin,
            .rotation = pose_bars.ang,
            .velocity = motion_bars.lin,
            .angular = motion_bars.ang,
        };
        const adjoint: robot.BodyStateAdjoint = robot.bodyStateBackwardOf(arm, angular_velocity, bars);
        state.adjoint_body_wrenches.storeForce(world, body, adjoint.wrench);
        state.adjoint_body_velocity_cotangents.storeForce(world, body, adjoint.twist);
        state.adjoint_inertia_cotangents.storeInertia(world, body, .zero);
    }
    velocityPassBackwardInWorld(world);
    treeGeometryBackwardInWorld(world);
}

/// A DECISION END's GRADIENT KEPT, world `world`'s dof `dof`: the positions' and velocities' channels
/// (`body_states_backward`'s) into the decision record's `positions` and `velocities` at the record's decision.
fn keepDecisionEndGradient(
    world: u32,
    dof: u32,
    positions: WorldArray(.world_f, .decision_record_dofs),
    velocities: WorldArray(.world_f, .decision_record_dofs),
) void {
    const state: WorldStateLayout = params.layout.world_f;
    const kept: u32 = params.options.recorded_decision * params.counts.dof_count + dof;
    positions.store(world, kept, state.adjoint_channel_positions.load(world, dof));
    velocities.store(world, kept, state.adjoint_channel_velocities.load(world, dof));
}

/// THE TRACKING's GRADIENT KEPT, one invocation per world and dof (`keepDecisionEndGradient`): into
/// `decision_record_tracking_positions` and `decision_record_tracking_velocities`.
pub fn keep_tracking_gradient(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.dof_count);
    if (!handled.in_range) {
        return;
    }
    const state: WorldStateLayout = params.layout.world_f;
    const positions: WorldArray(.world_f, .decision_record_dofs) = state.decision_record_tracking_positions;
    const velocities: WorldArray(.world_f, .decision_record_dofs) = state.decision_record_tracking_velocities;
    keepDecisionEndGradient(handled.world, handled.element, positions, velocities);
}

/// THE SOFT TERMINATION's GRADIENT KEPT, one invocation per world and dof (`keepDecisionEndGradient`): into
/// `decision_record_termination_positions` and `decision_record_termination_velocities`.
pub fn keep_termination_gradient(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.dof_count);
    if (!handled.in_range) {
        return;
    }
    const state: WorldStateLayout = params.layout.world_f;
    const positions: WorldArray(.world_f, .decision_record_dofs) = state.decision_record_termination_positions;
    const velocities: WorldArray(.world_f, .decision_record_dofs) = state.decision_record_termination_velocities;
    keepDecisionEndGradient(handled.world, handled.element, positions, velocities);
}

/// WHETHER THE RECORDED DECISION ENDED ITS EPISODE, one invocation per world: the judge's verdict (`finished` in
/// `episode_flags`), 1 or 0, kept at the record's decision (`decision_record_ended`) - where a piece of the window
/// ends.
pub fn keep_episode_end(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const flags: u32 = params.layout.world_u.episode_flags.load(world, 0);
    const episode_ended: bool = flags & episodeFlagBit(.finished) != 0;
    const place: u32 = params.options.recorded_decision;
    params.layout.world_f.decision_record_ended.store(world, place, if (episode_ended) 1.0 else 0.0);
}

/// THE ACTION GIVEN BEFORE THE RECORDED DECISION, KEPT, one invocation per world and number of the action, before the
/// decision's giving moves it (`give_program`): `actions` into `decision_record_given_before` at the record's decision
/// (the CPU window's `Choice.given_before`).
pub fn keep_given_before(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.action_count);
    if (!handled.in_range) {
        return;
    }
    const state: WorldStateLayout = params.layout.world_f;
    const kept: u32 = params.options.recorded_decision * params.counts.action_count + handled.element;
    state.decision_record_given_before.store(handled.world, kept, state.actions.load(handled.world, handled.element));
}

/// A number kept in a window's row as the CPU window keeps it (`Window.keepChoice`): one not finite as zero.
fn finiteOrZero(number: f32) f32 {
    return if (isFinite(number)) number else 0;
}

/// THE RECORDED DECISION's CHOICE KEPT, one invocation per world and number of the action, after its giving: the
/// policy alone - the choice before its exploration's noise (`clean_chosen_actions`, `keepsCleanChoice`) - and the
/// choice (`chosen_actions`), each a number not finite kept as zero, as the CPU window keeps them; and the action it
/// was given as (`actions`).
pub fn keep_decision_choice(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.action_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const number: u32 = handled.element;
    const state: WorldStateLayout = params.layout.world_f;
    const kept: u32 = params.options.recorded_decision * params.counts.action_count + number;
    state.decision_record_policy_alone.store(world, kept, finiteOrZero(state.clean_chosen_actions.load(world, number)));
    state.decision_record_chosen.store(world, kept, finiteOrZero(state.chosen_actions.load(world, number)));
    state.decision_record_given.store(world, kept, state.actions.load(world, number));
}

/// THE RECORDED DECISION's CONDITION KEPT, one invocation per world: the policy's inputs it acted from
/// (`policy_inputs`, the goal then the state) into `decision_record_conditions` at the record's decision.
pub fn keep_decision_condition(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const state: WorldStateLayout = params.layout.world_f;
    const input_count: u32 = policyInputCountOf(params.counts);
    const first_kept: u32 = params.options.recorded_decision * input_count;
    var input: u32 = 0;
    while (input < input_count) : (input += 1) {
        state.decision_record_conditions.store(world, first_kept + input, state.policy_inputs.load(world, input));
    }
}

// ------------------------------------------------------------------------------------------------------------------
// THE WINDOW WALKED BACK (nablamimic's N4 on the device; robot_track_gradient's `Window.backward`): each world's window
// of recorded decisions cut into pieces where its episodes ended, each decision's weights over its piece
// (`window_survival`); then decision after decision, last first, the end's weighted gradients added - a piece's end
// starting afresh (`window_decision_end`, `window_action_end`) - the decision taken back
// (`decision_step_backward_program`, `decision_blend_backward_program`), and its choice's gradient kept
// (`keep_choice_gradient`). Where each world stood is kept first and put back last (`keep_window_stood`,
// `restore_window_stood`).
// ------------------------------------------------------------------------------------------------------------------

/// ONE PIECE OF A WORLD's WINDOW AS SUPERMIMIC's SURVIVAL READS IT (`robot.requireSurvivalSteps`; the CPU window's
/// `PieceSteps`): `decisions` decisions from the window's `first`, all of one episode. A decision's discounted reward
/// is its tracking (`decision_record_tracking`) at the discount from the piece's first; its soft termination the
/// record's where a fall counts (`StepOptions.window_counts_survival`), else none; its survival and its termination's
/// gradient written into the window's weights (`decision_record_survivals`, `decision_record_termination_weights`).
const DeviceWindowPiece = struct {
    world: u32,
    first: u32,
    decisions: u32,

    pub fn count(piece: DeviceWindowPiece) u32 {
        return piece.decisions;
    }

    pub fn discountedReward(piece: DeviceWindowPiece, state: u32) f32 {
        const tracking: f32 = params.layout.world_f.decision_record_tracking.load(piece.world, piece.first + state);
        return pow(params.options.window_discount, _f32(state)) * tracking;
    }

    pub fn softTermination(piece: DeviceWindowPiece, state: u32) f32 {
        if (params.options.window_counts_survival != .enabled) {
            return 0;
        }
        return params.layout.world_f.decision_record_termination.load(piece.world, piece.first + state);
    }

    pub fn survival(piece: DeviceWindowPiece, state: u32) f32 {
        return params.layout.world_f.decision_record_survivals.load(piece.world, piece.first + state);
    }

    pub fn setSurvival(piece: DeviceWindowPiece, state: u32, alive: f32) void {
        params.layout.world_f.decision_record_survivals.store(piece.world, piece.first + state, alive);
    }

    pub fn setTerminationGradient(
        piece: DeviceWindowPiece,
        state: u32,
        gradient: f32,
    ) void {
        params.layout.world_f.decision_record_termination_weights.store(piece.world, piece.first + state, gradient);
    }

    pub fn setTrackingWeight(piece: DeviceWindowPiece, state: u32, weight: f32) void {
        params.layout.world_f.decision_record_tracking_weights.store(piece.world, piece.first + state, weight);
    }
};

/// Whether world `world`'s window has a piece end at its decision `decision`: its episode ended there, or the window
/// does (the CPU window's `pieceLast`).
fn windowPieceEndsAt(world: u32, decision: u32) bool {
    const is_windows_last: bool = decision + 1 == params.options.window_decisions;
    const episode_ended: bool = params.layout.world_f.decision_record_ended.load(world, decision) != 0;
    return is_windows_last or episode_ended;
}

/// THE WINDOW's WEIGHTS, one invocation per world (the CPU window's `backwardPiece`, its first half): the window cut
/// into pieces where the world's episodes ended (`windowPieceEndsAt`), each piece's weights by robot.zig's own rule
/// (`robot.pieceWeightsOver`, over `DeviceWindowPiece`) - SuperMimic's survival bootstrapped by the value of being
/// alive at the piece's end, the window's constant (`StepOptions.window_alive_value`), then each decision's tracking
/// and termination weights.
pub fn window_survival(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const options: StepOptions = params.options;
    const counts_survival: bool = options.window_counts_survival == .enabled;
    var first: u32 = 0;
    while (first < options.window_decisions) {
        var last: u32 = first;
        while (!windowPieceEndsAt(world, last)) {
            last += 1;
        }
        const piece: DeviceWindowPiece = .{ .world = world, .first = first, .decisions = last + 1 - first };
        const discount: f32 = options.window_discount;
        _ = robot.pieceWeightsOver(DeviceWindowPiece, piece, discount, options.window_alive_value, counts_survival);
        first = last + 1;
    }
}

/// THE END OF THE WALK's DECISION, one invocation per world and dof (the CPU window's `backwardPiece`'s ends and
/// `Fleet.windowBackward`'s sum): the window's decision `StepOptions.recorded_decision` ends with the cotangents its
/// successor began from (`adjoint_next_position_cotangents`, `adjoint_next_velocity_cotangents`, as the decision
/// backward after it left them) - or with none, where a piece ends there - plus its own tracking's and termination's
/// gradients at their weights.
pub fn window_decision_end(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.dof_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const dof: u32 = handled.element;
    const decision: u32 = params.options.recorded_decision;
    const state: WorldStateLayout = params.layout.world_f;
    const piece_ends_here: bool = windowPieceEndsAt(world, decision);
    const tracking_weight: f32 = state.decision_record_tracking_weights.load(world, decision);
    const termination_weight: f32 = state.decision_record_termination_weights.load(world, decision);
    const kept: u32 = decision * params.counts.dof_count + dof;
    const tracked_position: f32 = state.decision_record_tracking_positions.load(world, kept);
    const terminated_position: f32 = state.decision_record_termination_positions.load(world, kept);
    const tracked_velocity: f32 = state.decision_record_tracking_velocities.load(world, kept);
    const terminated_velocity: f32 = state.decision_record_termination_velocities.load(world, kept);
    const end_position: f32 = tracking_weight * tracked_position + termination_weight * terminated_position;
    const end_velocity: f32 = tracking_weight * tracked_velocity + termination_weight * terminated_velocity;
    const carried_position: f32 = if (piece_ends_here) 0 else state.adjoint_next_position_cotangents.load(world, dof);
    const carried_velocity: f32 = if (piece_ends_here) 0 else state.adjoint_next_velocity_cotangents.load(world, dof);
    // The ends carry their weights already: the walk adds them at no further discount, as the CPU's does.
    const no_further_discount: f32 = 1.0;
    state.adjoint_next_position_cotangents.store(world, dof, carried_position + no_further_discount * end_position);
    state.adjoint_next_velocity_cotangents.store(world, dof, carried_velocity + no_further_discount * end_velocity);
}

/// THE END OF THE WALK's DECISION, ITS ACTION's NUMBERS, one invocation per world and number of the action
/// (`Fleet.windowBackward`'s hand-over): the window's decision `StepOptions.recorded_decision` ends with the action
/// cotangents its successor began from - the applied action's (`adjoint_applied_cotangents`, left in place) and the
/// given one's before it (`adjoint_given_before_cotangents`, into `adjoint_given_cotangents`) - or with none, where a
/// piece ends there.
pub fn window_action_end(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.action_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const number: u32 = handled.element;
    const state: WorldStateLayout = params.layout.world_f;
    if (windowPieceEndsAt(world, params.options.recorded_decision)) {
        state.adjoint_applied_cotangents.store(world, number, 0);
        state.adjoint_given_cotangents.store(world, number, 0);
        return;
    }
    state.adjoint_given_cotangents.store(world, number, state.adjoint_given_before_cotangents.load(world, number));
}

/// THE CHOICE's GRADIENT KEPT, one invocation per world and number of the action: the walk's decision's choice
/// cotangent (`adjoint_chosen_cotangents`, the blend's) into the window's gradients at the decision
/// (`window_choice_gradients`).
pub fn keep_choice_gradient(invocation: u32) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.action_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    const number: u32 = handled.element;
    const state: WorldStateLayout = params.layout.world_f;
    const kept: u32 = params.options.recorded_decision * params.counts.action_count + number;
    state.window_choice_gradients.store(world, kept, state.adjoint_chosen_cotangents.load(world, number));
}

/// `count` numbers of world `world`'s array `from` into its array `to` (`keep_window_stood`, `restore_window_stood`).
fn copyWorldNumbers(
    comptime from_kind: ItemKind,
    comptime to_kind: ItemKind,
    from: WorldArray(.world_f, from_kind),
    to: WorldArray(.world_f, to_kind),
    world: u32,
    count: u32,
) void {
    var number: u32 = 0;
    while (number < count) : (number += 1) {
        to.store(world, number, from.load(world, number));
    }
}

/// WHERE THE WORLD STANDS, KEPT before its window is walked back, one invocation per world: its coordinates,
/// velocities, Newton's warm start and applied action (`stood_positions` and its kin).
pub fn keep_window_stood(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const counts: Counts = params.counts;
    const state: WorldStateLayout = params.layout.world_f;
    const positions: u32 = counts.coordinate_count;
    const dofs: u32 = counts.dof_count;
    const actions: u32 = counts.action_count;
    copyWorldNumbers(.coordinates, .stood_coordinates, state.joint_positions, state.stood_positions, world, positions);
    copyWorldNumbers(.dofs, .stood_dofs, state.joint_velocities, state.stood_velocities, world, dofs);
    const warm_start: WorldArray(.world_f, .dofs) = state.warmstart_accelerations;
    copyWorldNumbers(.dofs, .stood_dofs, warm_start, state.stood_warm_accelerations, world, dofs);
    copyWorldNumbers(.actions, .stood_actions, state.applied_actions, state.stood_applied_actions, world, actions);
}

/// WHERE THE WORLD STOOD, PUT BACK after its window was walked back, one invocation per world
/// (`keep_window_stood`'s inverse); `restore_window_stood_program` then brings its bodies forward.
pub fn restore_window_stood(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    const counts: Counts = params.counts;
    const state: WorldStateLayout = params.layout.world_f;
    const positions: u32 = counts.coordinate_count;
    const dofs: u32 = counts.dof_count;
    const actions: u32 = counts.action_count;
    copyWorldNumbers(.stood_coordinates, .coordinates, state.stood_positions, state.joint_positions, world, positions);
    copyWorldNumbers(.stood_dofs, .dofs, state.stood_velocities, state.joint_velocities, world, dofs);
    const warm_start: WorldArray(.world_f, .dofs) = state.warmstart_accelerations;
    copyWorldNumbers(.stood_dofs, .dofs, state.stood_warm_accelerations, warm_start, world, dofs);
    copyWorldNumbers(.stood_actions, .actions, state.stood_applied_actions, state.applied_actions, world, actions);
}

/// EACH WORLD's REFERENCE A PHYSICS STEP ON, one invocation per world, after each physics step: the clock of
/// robot_track's `Fleet.step`, which moves every character's playhead a step after each of a decision's physics steps -
/// a frame at the clips' own speed, `reference_speed` of one at another. Through a blend, its trajectory frame stepped
/// by the two motions' steps (`blendTrajectoryStepped`), both motions a step on - and, the blend done, the arriving
/// motion placed on the frame it carried to (`robot.placementOnto`): the fleet's `advanceReferenceFrame`. And a world
/// on a way has its home's playhead a step on beside it: home plays on at its own time, never in a blend. Every world's
/// count of its decision's physics steps goes one more (`decision_steps`).
pub fn advance_frames(invocation: u32) void {
    const world: u32 = worldOf(invocation);
    if (world >= params.counts.world_count) {
        return;
    }
    // A step more of the world's decision (`decision_steps`).
    const decision_steps: WorldArray(.world_u, .single) = params.layout.world_u.decision_steps;
    decision_steps.store(world, 0, decision_steps.load(world, 0) + 1);
    if (worldFollowsWay(world)) {
        const home_head_stepped: robot.ReferencePlayhead = homePlayhead(world).ahead(1);
        params.layout.world_u.home_steps.store(world, 0, home_head_stepped.steps);
    }
    const head: robot.ReferencePlayhead = worldPlayhead(world);
    const blend: robot.ReferenceBlend = worldBlend(world);
    if (!blend.isBlending()) {
        placeWorldPlayhead(world, head.ahead(1));
        return;
    }
    // Through a blend, the clock's step (`robot.ReferenceClock.blendStepped`) on the roots as the rows hold them.
    const clip: u32 = params.layout.world_u.world_clip.load(world, 0);
    const clock: robot.ReferenceClock = .{ .head = head, .placement = worldPlacement(world), .blend = blend };
    const roots: robot.BlendStepRoots = blendStepRoots(blend.leaving_clip, blend.leaving, clip, head);
    const stepped: robot.ReferenceClock = clock.blendStepped(roots, params.options.timestep);
    placeWorldPlayhead(world, stepped.head);
    storeWorldBlend(world, stepped.blend);
    if (!stepped.blend.isBlending()) {
        storeWorldPlacement(world, stepped.placement);
    }
}

/// THE BLENDED REFERENCE's BODIES, one invocation per (world, body), for a world through a blend: each body of the
/// reference at `moment` (`BlendedMoment`) walked joint by joint (`DeviceReference.blendedVectors`), its five vectors
/// into the moment's array, which every reader through a blend takes (`DeviceReference.vector`). The blend's walk is
/// a kernel of its own, run once where the readers need it, rather than inlined at every reader's every read. A world
/// outside a blend, or where one begins, is left alone: its readers read its rows.
fn blendReferenceBodies(invocation: u32, comptime moment: BlendedMoment) void {
    const handled: WorldElement = worldElementOf(invocation, params.counts.body_count);
    if (!handled.in_range) {
        return;
    }
    const world: u32 = handled.world;
    // Most worlds are not in a blend: they are left before their reference is read at all.
    const blend: robot.ReferenceBlend = worldBlend(world);
    if (!blend.isBlending()) {
        return;
    }
    const body: u32 = handled.element;
    const reference: DeviceReference = worldReference(world, moment.steps());
    if (!reference.is_blending) {
        return;
    }
    const array: WorldArray(.world_f, .reference_body_vectors) = blendedArray(moment);
    const vectors: [reference_vector_kinds]Vec = reference.blendedVectors(body);
    inline for (0..reference_vector_kinds) |kind_index| {
        const kind: u32 = kind_index;
        const item: u32 = body * reference_vector_kinds + kind;
        array.storeVec(world, item, vectors[kind_index]);
    }
}

/// The blended reference where it stands (`blendReferenceBodies`), before the observation and the judgement.
pub fn blend_reference_now(invocation: u32) void {
    blendReferenceBodies(invocation, .now);
}

/// The blended reference a decision ahead (`blendReferenceBodies`), before the policy's inputs: its goal.
pub fn blend_reference_ahead(invocation: u32) void {
    blendReferenceBodies(invocation, .ahead);
}

// ------------------------------------------------------------------------------------------------------------------
// DISPATCHING AND THE CPU TWIN
// invocationCount: a dispatch's rule turned into a number; CpuTwin: every kernel run as a loop on the CPU, the
// same Zig, for the bit-for-bit checks; kernels: the entry points, every program's, each once
// ------------------------------------------------------------------------------------------------------------------

/// The number of invocations a dispatch of shape `invocations` runs, for a model of `counts`.
pub fn invocationCount(invocations: Invocations, counts: Counts) u32 {
    assertf(counts.first_world <= counts.world_count, @src(), "worlds from {d} of {d}", .{
        counts.first_world,
        counts.world_count,
    });
    // The worlds a program runs over: from its first to the batch's count (`Counts.first_world`).
    const worlds: u32 = counts.world_count - counts.first_world;
    return switch (invocations) {
        .per_world => worlds,
        .per_world_and_body => worlds * counts.body_count,
        .per_world_and_branch => worlds * counts.branch_count,
        .per_world_and_geom => worlds * counts.geom_count,
        .per_world_and_site => worlds * counts.site_count,
        .per_world_and_dof => worlds * counts.dof_count,
        .per_world_and_actuator => worlds * counts.actuator_count,
        .per_world_and_activation => worlds * counts.activation_count,
        .per_world_and_joint => worlds * counts.joint_count,
        .per_world_and_action => worlds * counts.action_count,
        .per_world_and_limit_candidate => worlds * counts.limit_candidate_count,
        .per_world_and_constraint_row => worlds * counts.constraint_capacity,
        .per_world_workgroup => worlds * config.workgroup,
        .once => 1,
    };
}

/// This file's declarations, where the twin finds a kernel by its name (`CpuTwin.run`).
const kernel_namespace = @This();

/// THE ROTATION BOXES AS NUMBERS, the table's layout (`ball_boxes`): per joint its box's low, its high and its center,
/// four numbers each; low's fourth 1 for a boxed ball, 0 (and the rest zero) for any other joint. Into `out`, 12 per
/// joint (`loadBallBox` reads them back).
pub fn rotationBoxNumbers(boxes: []const ?robot.RotationBox, out: []f32) void {
    @memset(out, 0);
    for (boxes, 0..) |maybe_box, joint| {
        const box: robot.RotationBox = maybe_box orelse continue;
        out[12 * joint ..][0..4].* = .{ box.low[0], box.low[1], box.low[2], 1.0 };
        out[12 * joint + 4 ..][0..4].* = .{ box.high[0], box.high[1], box.high[2], 0.0 };
        out[12 * joint + 8 ..][0..4].* = box.center;
    }
}

/// A RECORDED DECISION's PLACE, CHECKED before it is run (`CpuTwin.runRecordedDecision`,
/// `robotgpu_host.Sim.submitRecordedDecision`): its physics steps the ones the episode's rules count
/// (`StepOptions.decision_physics_steps`), which the kernels place each step by (`stepRecordPlace`), and every one of
/// them inside the record (`Counts.recorded_step_count`) - a step past it would be kept nowhere, silently.
pub fn requireRecordPlace(
    counts: Counts,
    options: StepOptions,
    physics_steps: u32,
    recorded_decision: u32,
) void {
    const steps_are_the_rules: bool = physics_steps == options.decision_physics_steps;
    assertf(steps_are_the_rules, @src(), "a recorded decision of {d} physics steps where the rules count {d}", .{
        physics_steps,
        options.decision_physics_steps,
    });
    const steps_end: u32 = (recorded_decision + 1) * physics_steps;
    const record_holds_them: bool = steps_end <= counts.recorded_step_count;
    assertf(record_holds_them, @src(), "the window's decision {d} of {d} physics steps, past a record of {d}", .{
        recorded_decision,
        physics_steps,
        counts.recorded_step_count,
    });
}

/// THE WINDOW's WALK BACK, as its host sets it (`CpuTwin.runWindowBackward`, `robotgpu_host.Sim.submitWindowBackward`;
/// robot_track_gradient's `Options`): the window's decisions, the decision record's first ones; the objective's
/// discount a decision; whether a fall counts (SuperMimic's survival); and the value of being alive at a piece's end,
/// the window's `aliveValue` - the mean of every world's trackings over the window, which only the host sees whole.
pub const WindowWalk = struct {
    decisions: u32,
    discount: f32,
    counts_survival: bool,
    alive_value: f32,

    /// The walk written into the uniform (`StepOptions.window_decisions` and its row).
    pub fn applyTo(walk: WindowWalk, options: *StepOptions) void {
        options.window_decisions = walk.decisions;
        options.window_discount = walk.discount;
        options.window_counts_survival = if (walk.counts_survival) .enabled else .disabled;
        options.window_alive_value = walk.alive_value;
    }
};

/// A decision record's array of a number a dof (`WorldStateLayout.decision_record_tracking_positions` and its kin).
pub const DecisionRecordDofs = WorldArray(.world_f, .decision_record_dofs);

/// Asserts a window walk's decisions (`WindowWalk.decisions`) are recorded in a decision record of `counts`: one at
/// least, and no more than the record holds.
pub fn requireWindowRecorded(counts: Counts, walk: WindowWalk) void {
    const recorded: bool = walk.decisions > 0 and walk.decisions <= counts.recorded_decision_count;
    assertf(recorded, @src(), "a window of {d} decisions walked back, in a decision record of {d}", .{
        walk.decisions,
        counts.recorded_decision_count,
    });
}

/// Asserts the window's decision `recorded_decision` has a place in a decision record of `counts`
/// (`Counts.recorded_decision_count`).
pub fn requireDecisionRecordPlace(counts: Counts, recorded_decision: u32) void {
    const record_holds_it: bool = recorded_decision < counts.recorded_decision_count;
    assertf(record_holds_it, @src(), "the window's decision {d}, past a decision record of {d}", .{
        recorded_decision,
        counts.recorded_decision_count,
    });
}

/// A DECISION's CLOCK, what changes from one decision to the next: its number (the counter of its draws - its pushes'
/// and its exploration's), how far the pushes' range of speeds has opened by then (`robot.PushTop`: 1 for the full
/// range) and whether they have begun at all, and the exploration's spread, which training anneals. Every program
/// that draws takes it as an argument (`runResets`, `giveActions`), so no draw is made at a stale number.
pub const DecisionClock = struct {
    number: u32,
    push_top_share: f32,
    /// Whether the pushes have begun (`robot.PushTop.began_hours`): from the start, unless a trainer's fleet waits for
    /// its training's take-off. The exploration's growth with trouble (`explore_actions`) and the reference's skips
    /// (`skip_references`) wait for the same beginning.
    pushes_have_begun: bool = true,
    /// The exploration's spread (`explore_actions`): the noise scale times sigma, which training anneals.
    exploration_spread: f32 = 0,

    /// The clock written into the uniform.
    pub fn applyTo(clock: DecisionClock, options: *StepOptions) void {
        options.decision_number = clock.number;
        options.push_top_share = clock.push_top_share;
        options.push_begun = if (clock.pushes_have_begun) .enabled else .disabled;
        options.exploration_spread = clock.exploration_spread;
    }
};

/// THE TRACKING TASK's SETTINGS, robot.zig's (`robot.TrackingSettings`): what a CPU fleet's options and task say, as
/// one value (robot_track's `Fleet.trackingSettings`) - mirrored onto the device in ONE call (`CpuTwin.setTracking`,
/// the host's `Sim.setTracking`), so no setting is left at a default nobody chose.
pub const TrackingSettings = robot.TrackingSettings;

/// THE TRACKING SETTINGS THAT LIVE IN THE UNIFORM, written into `options`. The judgement's weights and the rotation
/// boxes are tables of the model: the setters upload them beside this (`setTracking`).
pub fn applyTrackingSettings(settings: TrackingSettings, options: *StepOptions) !void {
    try options.setFloor(settings.floor);
    options.setServo(settings.law, settings.servo_mode);
    options.setActionScale(settings.action_scale);
    options.setActionFilter(settings.action_filter, settings.stiffness_filter);
    options.decision_filter = settings.decision_filter;
    options.decision_stiffness_filter = settings.decision_stiffness_filter;
    options.metres_scale = settings.metres_scale;
    const noise_filter: robot.NoiseFilter = .ofShare(settings.decision_noise_filter);
    options.exploration_noise_share = noise_filter.share;
    options.exploration_noise_terms = noise_filter.terms;
    options.exploration_trouble_gain = settings.decision_trouble.gain;
    options.exploration_trouble_scale = settings.decision_trouble.scale;
    options.setLimbStiffness(settings.limb_stiffness);
    options.setHeadBody(settings.head);
    options.setRootFacing(settings.root_facing);
    options.setEpisodeRules(settings.episode);
    options.draw_seed = settings.draw_seed;
    options.clip_assignment = settings.clip_assignment;
    options.first_trained_clip = settings.first_trained_clip;
    options.trained_clip_end = settings.trained_clip_end;
    options.judged_start_share = settings.judged_starts.share;
    options.judged_clip_end = settings.judged_starts.clip_end;
    options.rest_on_floor = settings.rest_on_floor;
    options.rest_clearance = settings.rest_clearance;
    options.start_noise_pose = settings.start_noise_pose;
    options.start_noise_velocity = settings.start_noise_velocity;
    options.push_every = settings.push_every;
    options.push_rate_per_second = settings.push_rate_per_second;
    options.push_speed_min = settings.push_speed_min;
    options.push_speed_max = settings.push_speed_max;
    options.push_start_share = settings.push_start_share;
    options.push_watched_share = settings.push_watched_share;
    options.push_watch_decisions = settings.push_watch_decisions;
    options.drift_share = settings.drift_starts.share;
    options.drift_metres_min = settings.drift_starts.metres_min;
    options.drift_metres_max = settings.drift_starts.metres_max;
    options.fallen_share = settings.fallen_share;
    options.decision_seconds = settings.decision_seconds;
    options.skip_rate_per_second = settings.skips.rate_per_second;
    options.skip_frames_min = settings.skips.frames_min;
    options.skip_frames_max = settings.skips.frames_max;
    options.skip_backward_share = settings.skips.backward_share;
    options.skip_root_height_most = settings.skips.root_height_most;
    options.skip_frames_kept_after = settings.skips.frames_kept_after;
    options.reference_speed_range = settings.reference_speed_range;
    options.blend_rate_per_second = settings.blends.rate_per_second;
    options.blend_steps = settings.blends.steps;
    options.blend_root_height_most = settings.blends.root_height_most;
    options.blend_frames_kept_after = settings.blends.frames_kept_after;
    options.blend_across_clips = if (settings.blends.across_clips) .enabled else .disabled;
    options.setCurriculum(
        settings.curriculum,
        settings.curriculum_discount,
        settings.curriculum_return_scale,
        settings.curriculum_rule,
    );
    options.setPoseCommandWorlds(settings.pose_command_worlds);
}

/// THE WORLDS COMMANDED BY POSE FIT IN A SIMULATOR's `world_count` worlds (`robot.PoseCommandWorlds`): refused, the
/// numbers named, where they would run past its last.
pub fn requirePoseWorldsFit(worlds: robot.PoseCommandWorlds, world_count: u32) void {
    const fits: bool = worlds.first + worlds.count <= world_count;
    assertf(fits, @src(), "{d} worlds commanded by pose from world {d}, of {d} worlds", .{
        worlds.count,
        worlds.first,
        world_count,
    });
}

/// A JUDGED SIMULATOR TAKES NO HULLS: the device packs no hull's points, so a hull would have no floor contact and no
/// lowest point there - a silent difference from robot.zig's judgement. Refused, the geom named, wherever the clips
/// carry the reference's tables.
pub fn requireNoHullsWhenJudged(model: *const robot.Model, clips: []const ClipPoses) void {
    // Judged only where the clips carry the reference's tables; a simulator that only steps may hold hulls.
    const judged: bool = for (clips) |clip| {
        if (clip.reference_features.len > 0) {
            break true;
        }
    } else false;
    if (!judged) {
        return;
    }
    for (model.geom_shape, 0..) |shape, geom| {
        assertf(shape != .hull, @src(), "robotgpu: geom {d} is a hull, which the device does not take", .{geom});
    }
}

/// The entries, each its own compute entry point in the SPIR-V: every kernel of robotgpu's, the step program's then
/// the constraint program's (`program.kernel_names`).
pub const kernels = program.kernel_names;

/// Whether `kernel_name` is one of the device's kernels - one of `kernels`, the names every program dispatches, which
/// are exactly the entry points a device's module is compiled with.
fn isDeviceKernel(comptime kernel_name: []const u8) bool {
    // Every device kernel's name against `kernel_name`, letter by letter: more than Zig's default comptime budget.
    @setEvalBranchQuota(100_000);
    for (kernels) |device_kernel_name| {
        if (eql(u8, device_kernel_name, kernel_name)) {
            return true;
        }
    }
    return false;
}

/// THE TWIN RUNS ONLY WHAT THE DEVICE HAS: a kernel the twin is asked to dispatch must be one the device compiles -
/// otherwise every check on the twin would pass while a device had no such entry point.
fn requireDeviceKernel(comptime kernel_name: []const u8) void {
    if (!isDeviceKernel(kernel_name)) {
        @compileError("kernel '" ++ kernel_name ++ "' is in no program of robotgpu_program.zig: no device compiles it");
    }
}

// EVERY KERNEL IN A PROGRAM: every public function of this file with a kernel's signature - one invocation index in,
// nothing out, `fn (u32) void` - must be named by some program. A kernel written but dispatched nowhere would never be
// compiled for a device, while the CPU twin, which calls kernels by name, would run it and every check would pass.
comptime {
    // Every declaration, and for each kernel every device kernel's name: far more than the default comptime budget.
    @setEvalBranchQuota(1_000_000);
    // This file seen as a type: `@typeInfo` lists its public declarations by name - kernels, types, constants alike.
    const this_file: type = @This();
    const this_file_as_struct = @typeInfo(this_file).@"struct";
    const declaration_names: []const [:0]const u8 = this_file_as_struct.decl_names;
    const kernel_signature: type = fn (u32) void;
    for (declaration_names) |declaration_name| {
        // The declaration's type, looked up by its name: a kernel's is exactly `kernel_signature`.
        const declaration_type: type = @TypeOf(@field(this_file, declaration_name));
        const is_a_kernel: bool = declaration_type == kernel_signature;
        if (!is_a_kernel) {
            continue;
        }
        if (!isDeviceKernel(declaration_name)) {
            @compileError("kernel '" ++ declaration_name ++ "' is in no program of robotgpu_program.zig: " ++
                "no device compiles it");
        }
    }
}

/// THE TWIN, RUN DIRECTLY: a model's worlds in the CPU twin's own arenas (`g.B`) with their uniform (`g.P`) - packed
/// and set as a `Sim` sets them on a device - and each kernel called once per invocation, in order, as the twin's loop
/// calls it. No device and no engine, so a kernel's parity with robot.zig, or a decision's with the CPU fleet's, checks
/// in seconds; the device then checks against the twin. A tool for tests: it works in the module's own arrays, so one
/// twin at a time.
pub const CpuTwin = struct {
    counts: Counts,
    layout: Layout,

    /// `world_count` worlds of `model` in the twin's arenas, with no task - `initTracking` without clips.
    pub fn init(model: *const robot.Model, world_count: u32) LayoutError!CpuTwin {
        return initTracking(model, world_count, &.{});
    }

    /// The judgement's weights for the twin's worlds (`writeJudgementWeights`): the tracker's reward weights and
    /// SuperMimic's scales, as robot_track's `Task` holds them.
    pub fn setJudgementWeights(twin: CpuTwin, weights: JudgementWeights) void {
        writeJudgementWeights(twin.layout.model_f, wholeArena(.model_f, &g.B), weights);
    }

    /// `world_count` worlds of `model` in the twin's arenas with a tracking task's `clips`: the worlds' arenas and
    /// the host's window cleared, then counted, laid out, packed - the clips beside the model - and the uniform set.
    /// CLEARED, because the twin's arenas are the module's own arrays: a twin would otherwise start from whatever the
    /// last one left, its warm start and its curriculum's bins among it, where robot.zig's new `Data` holds zeros.
    pub fn initTracking(
        model: *const robot.Model,
        world_count: u32,
        clips: []const ClipPoses,
    ) LayoutError!CpuTwin {
        const default_shape: SimShape = .{};
        return initTrackingShaped(model, world_count, clips, default_shape);
    }

    /// `initTracking`, made with `shape` (`SimShape`): its planners' plans, and whether its worlds keep the pose
    /// records a pose student learns from.
    pub fn initTrackingShaped(
        model: *const robot.Model,
        world_count: u32,
        clips: []const ClipPoses,
        shape: SimShape,
    ) LayoutError!CpuTwin {
        requireNoHullsWhenJudged(model, clips);
        @memset(&g.B.world_f, 0);
        @memset(&g.B.world_u, 0);
        @memset(&g.B.efc_f, 0);
        @memset(&g.B.io, 0);
        const counts: Counts = countsWithShape(countsWithClips(countsOf(model, world_count), clips), shape);
        const layout: Layout = try layoutFor(counts, .{});
        pack(model, layout, wholeArena(.model_u, &g.B), wholeArena(.model_f, &g.B));
        packClips(clips, counts, layout, wholeArena(.model_u, &g.B), wholeArena(.model_f, &g.B));
        // Every world's first episode begins with nothing discounted yet: its discount's power is one, as a start
        // sets it (`begin_reset`); the arrays' zero would leave every return at zero.
        var world: u32 = 0;
        while (world < world_count) : (world += 1) {
            g.B.world_f[layout.world_f.episode_discount_powers.at(world, 0)] = 1;
        }
        const options: StepOptions = .of(model);
        g.P = .{ .counts = counts, .layout = layout, .options = options };
        const twin: CpuTwin = .{ .counts = counts, .layout = layout };
        return twin;
    }

    /// The tracking task's clip `clip` world `world` follows, and the frame of it the world is at: its playhead begun
    /// at the frame, at the clip's own speed (`robot.ReferencePlayhead`), the clip where it was captured and no blend -
    /// the host's `Sim.setWorldClip`, on the twin.
    // lint:off dead-code: CpuTwin reference oracle for GPU parity tests
    pub fn setWorldClip(twin: CpuTwin, world: u32, clip: u32, frame: u32) void {
        assertf(clip < twin.counts.clip_count, @src(), "setWorldClip: clip {d} of {d}", .{
            clip,
            twin.counts.clip_count,
        });
        assertf(world < twin.counts.world_count, @src(), "setWorldClip: world {d} of {d}", .{
            world,
            twin.counts.world_count,
        });
        twin.layout.world_u.world_clip.store(world, 0, clip);
        const head: robot.ReferencePlayhead = .{ .origin = frame };
        placeWorldPlayhead(world, head);
        const no_placement: robot.ReferencePlacement = .{};
        storeWorldPlacement(world, no_placement);
        twin.layout.world_u.blend_steps.store(world, 0, 0);
    }

    /// Kernel `kernel_name`, called for invocations 0 to `invocation_count - 1`, in order.
    pub fn run(comptime kernel_name: []const u8, invocation_count: u32) void {
        // Every kernel has this shape: one invocation's index in, nothing out.
        const kernel: fn (u32) void = @field(kernel_namespace, kernel_name);
        var invocation: u32 = 0;
        while (invocation < invocation_count) : (invocation += 1) {
            kernel(invocation);
        }
    }

    /// Every dispatch of `dispatches`, in order, each over its invocations for the twin's counts.
    pub fn runProgram(twin: CpuTwin, comptime dispatches: []const Dispatch) void {
        inline for (dispatches) |dispatch| {
            comptime requireDeviceKernel(dispatch.kernel);
            run(dispatch.kernel, invocationCount(dispatch.invocations, twin.counts));
        }
    }

    /// THE TRACKING TASK's SETTINGS for the twin's worlds, all of them (`TrackingSettings`): the uniform's, then the
    /// judgement's weights in the model's table.
    // lint:off dead-code: CpuTwin reference oracle for GPU parity tests
    pub fn setTracking(twin: CpuTwin, settings: TrackingSettings) !void {
        // A curriculum needs bins: without them the starts would fall back to uniform while the fleet's follow it.
        if (settings.curriculum == .enabled and twin.counts.curriculum_bin_total == 0) {
            return error.CurriculumWithoutBins;
        }
        requirePoseWorldsFit(settings.pose_command_worlds, twin.counts.world_count);
        try applyTrackingSettings(settings, &g.P.options);
        twin.setJudgementWeights(settings.judgement);
        const boxes_at: u32 = twin.layout.model_f.ball_boxes.at(0);
        const box_numbers: []f32 = g.B.model_f[boxes_at..][0 .. 12 * twin.counts.joint_count];
        rotationBoxNumbers(settings.rotation_boxes, box_numbers);
    }

    /// THE HOST's WAY ORDERS CARRIED OUT ON THE TWIN, between two decisions - the host's `Sim.giveWays`: each order's
    /// numbers stored in its world's arrays (`WayOrderNumbers`), then every world's order carried out and cleared
    /// (`ways_program`, `begin_ways`).
    // lint:off dead-code: CpuTwin reference oracle for GPU parity tests
    pub fn giveWays(twin: CpuTwin, orders: []const WorldWayOrder) void {
        const integers: WorldIntegersLayout = twin.layout.world_u;
        const state: WorldStateLayout = twin.layout.world_f;
        for (orders) |world_order| {
            const world: u32 = world_order.world;
            assertf(world < twin.counts.world_count, @src(), "giveWays: world {d} of {d}", .{
                world,
                twin.counts.world_count,
            });
            const numbers: WayOrderNumbers = .ofOrder(world_order.order);
            integers.way_command.store(world, 0, numbers.command);
            integers.way_clip.store(world, 0, numbers.clip);
            integers.way_frame.store(world, 0, numbers.frame);
            state.way_speed.store(world, 0, numbers.speed);
            const trajectory: Vec = numbers.trajectory;
            state.way_trajectory.storeVec(world, 0, trajectory);
        }
        twin.runProgram(&ways_program);
    }

    /// THE CURRICULUM's BINS GIVEN TO THE TWIN, as a fleet holds them (the host's `Sim.uploadStartBins`): every bin's
    /// return, softmax share, long-run weight and failure rate, and each clip's mixture as running sums (robot_track's
    /// `Fleet.startBinRunningSums`), no ending counted - once, before the first decision. From then on the twin keeps
    /// them itself (`curriculum_round`).
    // lint:off dead-code: CpuTwin reference oracle for GPU parity tests
    pub fn setStartBins(twin: CpuTwin, given: StartBins) void {
        const bins: HostWindowLayout = twin.layout.io;
        for (given.returns, 0..) |bin_return, index| {
            const bin: u32 = @intCast(index);
            bins.bin_returns.store(bin, bin_return);
            bins.bin_softmax.store(bin, given.softmax[index]);
            bins.bin_history_weights.store(bin, given.long_run_weights[index]);
            bins.bin_failure_rates.store(bin, given.failure_rates[index]);
            bins.bin_failed_counts.store(bin, 0);
            bins.bin_ended_counts.store(bin, 0);
            bins.bin_running_sums.store(bin, given.running_sums[index]);
        }
    }

    /// A DECISION's END on the twin, as the host's `submitDecisionEnd`: the observation, then the judgement - the
    /// reference tables asserted.
    pub fn runDecisionEnd(twin: CpuTwin) void {
        const tables_given: bool = twin.counts.reference_feature_frames > 0;
        assertf(tables_given, @src(), "runDecisionEnd: the clips were given no reference tables", .{});
        twin.runProgram(&observe_program);
        twin.runProgram(&judge_program);
    }

    /// The policy's normaliser (`feature_means`, `feature_spreads`): one mean and one spread per feature.
    // lint:off dead-code: CpuTwin reference oracle for GPU parity tests
    pub fn setFeatureNormalizer(
        twin: CpuTwin,
        means: []const f32,
        spreads: []const f32,
    ) void {
        const feature_count: usize = robot.localSize(twin.counts.body_count);
        const one_per_feature: bool = means.len == feature_count and spreads.len == feature_count;
        assertf(one_per_feature, @src(), "{d} means and {d} spreads for {d} features", .{
            means.len,
            spreads.len,
            feature_count,
        });
        for (means, spreads, 0..) |mean, spread, feature| {
            const index: u32 = @intCast(feature);
            g.B.model_f[twin.layout.model_f.feature_means.at(index)] = mean;
            g.B.model_f[twin.layout.model_f.feature_spreads.at(index)] = spread;
        }
    }

    /// THE DECISION's ACTION on the twin (`give_program`), after the policy's choice: the exploration, at the
    /// decision's clock - the decision about to be stepped, taken here so its draws cannot be made at a stale number
    /// - then the action filter into `actions`.
    // lint:off dead-code: CpuTwin reference oracle for GPU parity tests
    pub fn giveActions(twin: CpuTwin, clock: DecisionClock) void {
        clock.applyTo(&g.P.options);
        twin.runProgram(&give_program);
    }

    /// ONE WHOLE DECISION on the twin, as the fleet's `step` is one: the physics steps (`runDecision`), the judgement
    /// (`runDecisionEnd`), then the restarts and the pushes (`runResets`, at `clock`). A world is compared with the
    /// fleet's only between whole decisions - in between, one side may have restarted or pushed and the other not yet.
    // lint:off dead-code: CpuTwin reference oracle for GPU parity tests
    pub fn stepDecision(twin: CpuTwin, physics_steps: u32, clock: DecisionClock) void {
        twin.runDecision(physics_steps);
        twin.runDecisionEnd();
        twin.runResets(clock);
    }

    /// THE RESETS on the twin (`reset_program`), after a decision's end: the decision's pushes, the curriculum's
    /// round, then every world whose episode ended begins another - at the decision's clock (`DecisionClock`), taken
    /// here so it cannot be forgotten.
    /// Then the observation program again - its kinematics and its observation - so a reset world's next action reads
    /// its new episode's state, not its old one's last (worlds that did not reset recompute the same).
    pub fn runResets(twin: CpuTwin, clock: DecisionClock) void {
        clock.applyTo(&g.P.options);
        twin.runProgram(&reset_program);
        twin.runProgram(&observe_program);
    }

    /// ONE DECISION of `physics_steps` steps: for each, the tracking task's dispatches before the step, the step
    /// program, and those after it - as `Sim.submitDecision` submits them to a device, and as robot_track's
    /// `Fleet.step` takes a decision of `decide_every` physics steps.
    pub fn runDecision(twin: CpuTwin, physics_steps: u32) void {
        twin.runProgram(&decision_start_program);
        var physics_step: u32 = 0;
        while (physics_step < physics_steps) : (physics_step += 1) {
            twin.runProgram(&before_step_program);
            twin.runProgram(&step_program);
            twin.runProgram(&after_step_program);
        }
    }

    /// ONE RECORDED DECISION of `physics_steps` steps (nablamimic's N3b): `runDecision`'s dispatches, each physics
    /// step's record kept around them - where it begins, before its first dispatch (`keep_step_start_program`); what it
    /// aimed at and met, after the step program and before the reference moves on (`keep_step_taken_program`) - at the
    /// window's decision `recorded_decision`, as `Sim.submitRecordedDecision` submits them.
    pub fn runRecordedDecision(
        twin: CpuTwin,
        physics_steps: u32,
        recorded_decision: u32,
    ) void {
        requireRecordPlace(twin.counts, g.P.options, physics_steps, recorded_decision);
        g.P.options.recorded_decision = recorded_decision;
        twin.runProgram(&decision_start_program);
        var physics_step: u32 = 0;
        while (physics_step < physics_steps) : (physics_step += 1) {
            twin.runProgram(&keep_step_start_program);
            twin.runProgram(&before_step_program);
            twin.runProgram(&step_program);
            twin.runProgram(&keep_step_taken_program);
            twin.runProgram(&after_step_program);
        }
    }

    /// ONE WHOLE RECORDED DECISION on the twin: `stepDecision`'s, its physics steps recorded at the window's decision
    /// `recorded_decision` (`runRecordedDecision`).
    // lint:off dead-code: CpuTwin reference oracle for GPU parity tests
    pub fn stepRecordedDecision(
        twin: CpuTwin,
        physics_steps: u32,
        clock: DecisionClock,
        recorded_decision: u32,
    ) void {
        twin.runRecordedDecision(physics_steps, recorded_decision);
        twin.runRecordedDecisionEnd(recorded_decision);
        twin.runResets(clock);
    }

    /// A RECORDED DECISION's END on the twin: the decision's end (`runDecisionEnd`), then - where the twin keeps a
    /// decision record (`Counts.recorded_decision_count`) - its measures kept at the window's decision
    /// `recorded_decision` (`keep_decision_end_program`), before any reset, as `Sim.submitRecordedDecisionEnd` submits
    /// them.
    pub fn runRecordedDecisionEnd(twin: CpuTwin, recorded_decision: u32) void {
        twin.runDecisionEnd();
        if (twin.counts.recorded_decision_count == 0) {
            return;
        }
        requireDecisionRecordPlace(twin.counts, recorded_decision);
        g.P.options.recorded_decision = recorded_decision;
        twin.runProgram(&keep_decision_end_program);
    }

    /// THE WINDOW WALKED BACK on the twin (nablamimic's N4; robot_track_gradient's `Window.backward`): where each
    /// world stands kept and each decision's weights over its piece (`window_survival_program`); then the window's
    /// decisions, last first - each one's end (`window_decision_end_program`), its backward (`runDecisionBackward`) and
    /// its choice's gradient kept (`keep_choice_gradient_program`) - and each world put back where it stood
    /// (`restore_window_stood_program`). Every decision of `walk` recorded, its end measured, in a record of
    /// `physics_steps` steps a decision. The choices' gradients are left in `window_choice_gradients`.
    // lint:off dead-code: CpuTwin reference oracle for GPU parity tests
    pub fn runWindowBackward(twin: CpuTwin, physics_steps: u32, walk: WindowWalk) void {
        requireWindowRecorded(twin.counts, walk);
        walk.applyTo(&g.P.options);
        twin.runProgram(&window_survival_program);
        var decision: u32 = walk.decisions;
        while (decision > 0) {
            decision -= 1;
            g.P.options.recorded_decision = decision;
            twin.runProgram(&window_decision_end_program);
            twin.runDecisionBackward(physics_steps, decision);
            twin.runProgram(&keep_choice_gradient_program);
        }
        twin.runProgram(&restore_window_stood_program);
    }

    /// ONE RECORDED DECISION BACKWARDS on the twin (nablamimic's N3b; robot_track's `Fleet.decisionBackward`): the
    /// window's decision `recorded_decision`, its `physics_steps` steps taken back last first from their record
    /// (`decision_step_backward_program` at each step's place, `StepOptions.backward_place`), then its blend. The
    /// cotangents at the decision's end are the caller's to give first: the new positions' and velocities' (each
    /// world's `adjoint_next_position_cotangents`, `adjoint_next_velocity_cotangents`), the applied action's and the
    /// given one's (`adjoint_applied_cotangents`, `adjoint_given_cotangents`).
    pub fn runDecisionBackward(
        twin: CpuTwin,
        physics_steps: u32,
        recorded_decision: u32,
    ) void {
        requireRecordPlace(twin.counts, g.P.options, physics_steps, recorded_decision);
        var step: u32 = physics_steps;
        while (step > 0) {
            step -= 1;
            g.P.options.backward_place = recorded_decision * physics_steps + step;
            // Newton's answer put back where the record keeps it (A5), else each step solved again.
            if (twin.counts.keeps_newton_answers != 0) {
                twin.runProgram(&decision_step_backward_kept_program);
            } else {
                twin.runProgram(&decision_step_backward_program);
            }
        }
        twin.runProgram(&decision_blend_backward_program);
    }
};

comptime {
    for (kernels) |name| {
        k.installKernelLean(@This(), name);
    }
}
