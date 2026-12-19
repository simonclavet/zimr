//! robotgpu_host.zig - THE SIMULATOR'S HOST SIDE: one robot.zig model's worlds, on a GPU or on the CPU twin - packed
//! and uploaded once, stepped by the step program, and read back without ever waiting for the GPU.
//!
//! -- A SIM AND ITS STEPS --
//!
//! A `Sim` owns a pipe - robotgpu's kernels on a device, or the same kernels run as a loop on the CPU - and what a step
//! needs to know about the model: its counts and the layout of every array. Creating one packs the model into images
//! of the two model arenas and uploads them; after that a step is a single batch of dispatches:
//!
//!     host:   submitStep ... other work ... requestOverflow ... other work ... collect? -> each world's overflow word
//!     GPU:            [ the step program's dispatches ]   [ the copy back ]
//!
//! Nothing here waits for the GPU: a step is submitted and returns, and what the host wants back is REQUESTED and
//! COLLECTED later (`RangeRequest`) - at once natively if the caller likes, a frame later in a browser, where a copy
//! finishes only once control returns to the page. So the same `Sim` serves the native host and the web.
//!
//! -- THE STEP PROGRAM --
//!
//! A step is a fixed list of dispatches (`robotgpu.step_program`), each a kernel and HOW MANY INVOCATIONS it runs as a
//! rule the counts turn into a number - one per world, one per world and body, one per world and branch - so the same
//! program serves every model and any number of worlds.
//!
//! -- THE TRACKING TASK: A DECISION, THEN ITS OBSERVATION --
//!
//! A tracking simulator is made with its clips (`initGpuTracking`, `initTwinTracking`), each clip's poses and - where
//! its worlds are observed - the reference's half of the observation at every frame. Each world follows a clip from a
//! frame (`setWorldClip`); the servo's law, the floor, the action's scale and filter and the limbs' stiffness are set
//! for every world (`setServo`, `setFloor`, `setActionScale`, `setActionFilter`, `setLimbStiffness`). Then, once a
//! decision:
//!
//!     host:   each world's action uploaded           `uploadWorldArray("actions", world, action)`
//!             the decision submitted                 `submitDecision(physics_steps)`: for each physics step the
//!                                                    filter and the servo's targets, the step, the clip's frame
//!             the decision's end submitted           `submitDecisionEnd`: each world's observation, then its
//!                                                    tracking error, rewards and episode
//!     GPU:    [ the decision's dispatches ][ the observation's ]      read back later, never waited on
//!
//! -- EACH WORLD ITS OWN STATE --
//!
//! Every world starts as the model's rest state. A caller gives a world its own - its joint coordinates, its joint
//! velocities, any other array of its state - by uploading that world's numbers of the array (`Sim.uploadWorldArray`)
//! before the steps that should see them. That is how a test poses each world differently, and how a page shows many
//! worlds doing many things.
//!
//! -- THE DEVICE AGAINST THE TWIN --
//!
//! The twin runs the kernels on the CPU, and where robot.zig has a function for a piece of the physics the kernels call
//! that very function, so the twin matches the CPU engine to the bit. The device cannot: a GPU's division and square
//! root are allowed to round a few units in the last place differently, and mobile GPUs use that freedom. So the device
//! is COMPARED with the twin (`StepComparison`), and the difference is measured against the size of the quantity it
//! belongs to - an inertia as a whole, a velocity as a whole, the mass matrix world by world - in units of float
//! precision, epsilons (`largestGapEpsilons`):
//!
//!     an inertia     [ 52.1   0.0004   -0.0002   12.3 ... ]          its scale: 52.1, its largest entry
//!     the gap        |device - twin| / (epsilon * scale)             the largest over every quantity
//!
//! Each array has a bar (`step_array_bars`). Most of the step comes within a few epsilons; the factor of the mass
//! matrix and what is solved with it come less close, because a factorisation carries the matrix's conditioning - a
//! small error in M can grow by up to its condition number. A kernel that computed the wrong thing misses by thousands
//! of epsilons, far beyond any bar.

const std = @import("std");
const z = @import("zimr");
const robot = @import("robot");
const eql = std.mem.eql;
const robotgpu = @import("robotgpu");
const zm = @import("zm");
const assertf = zm.assertf;
const _f32 = zm._f32;
const _f64 = zm._f64;
const Random = std.Random;
const clamp = zm.clamp;
const inf = zm.inf;
const isFinite = zm.isFinite;
const isNan = zm.isNan;
const nan = zm.nan;
const indexOfScalar = std.mem.indexOfScalar;
const maxInt = zm.maxInt;

const Allocator = std.mem.Allocator;
const sortSlice = std.mem.sort;
const wgpu = z.wgpu;
const track = z.robot_track;
const Vec = zm.Vec;
const Quat = zm.Quat;
const _u32 = zm._u32;

/// The pipe that runs robotgpu's kernels: on a device, or as the CPU twin.
pub const Pipe = z.Compute(robotgpu);

/// One array the step writes, how many of its numbers share one scale when its gap is measured
/// (`largestGapEpsilons`) - one for a scalar, an item's width for a vector, a motion or an inertia, zero for a world's
/// whole block (the mass matrix) - and how close the device must come to the twin in it, in epsilons at that scale.
pub const StepArrayBar = struct {
    name: [:0]const u8,
    numbers_sharing_scale: u32,
    bar_epsilons: f32,
    /// When the step writes the array: always, or only for a model with damping - the damped velocity update's arrays.
    /// An array the step leaves unwritten holds whatever its buffer held, and is not compared.
    written: Written = .always,

    pub const Written = enum { always, when_damped };
};

/// THE GAP BETWEEN ONE NUMBER OF THE DEVICE'S AND THE TWIN'S, as a multiple of `unit` (`zm.gapInUnits`, the one rule
/// every check measures its gaps by): the device's number measured, the twin's its reference - a number that is not
/// finite infinitely far from every number but itself, so a NaN cannot hide under `@max`.
pub const gapInUnits = zm.gapInUnits;

/// THE GAP BETWEEN THE DEVICE'S NUMBERS AND THE TWIN'S, in epsilons - each difference measured against the size of the
/// quantity it belongs to, not of the number alone. A vector, a motion or an inertia is judged as a whole: an error
/// that is small beside the inertia's large diagonal is small, even where it falls on a component close to zero. So
/// the numbers go in groups of `numbers_sharing_scale` (zero: the whole of `numbers`, one world's block), and each
/// group's scale is its largest finite magnitude on the twin, at least 1:
///
///     group            [ 52.1   0.0004   -0.0002   12.3 ]           scale 52.1
///     gap of a number  |device - twin| / (epsilon * scale)          the largest over every group returned
///
/// A number that is not finite sets no scale, and is as far as can be from every number but itself (`gapInUnits`):
/// the gap returned is then infinite.
pub fn largestGapEpsilons(
    device_numbers: []const f32,
    twin_numbers: []const f32,
    numbers_sharing_scale: u32,
) f32 {
    // f32's epsilon, 2^-23: the gap between 1 and the next float.
    const epsilon: f32 = 0x1p-23;
    const group_length: usize = if (numbers_sharing_scale == 0) twin_numbers.len else numbers_sharing_scale;
    var largest_gap: f32 = 0;
    var group_start: usize = 0;
    while (group_start < twin_numbers.len) : (group_start += group_length) {
        const group_end: usize = @min(group_start + group_length, twin_numbers.len);
        const device_group: []const f32 = device_numbers[group_start..group_end];
        const twin_group: []const f32 = twin_numbers[group_start..group_end];
        // The group's scale. An infinity sets none: against an infinite scale every difference in its group would
        // measure nothing.
        var scale: f32 = 1.0;
        for (twin_group) |twin_number| {
            if (isFinite(twin_number)) {
                scale = @max(scale, @abs(twin_number));
            }
        }
        const epsilon_at_scale: f32 = epsilon * scale;
        for (device_group, twin_group) |device_number, twin_number| {
            const gap: f32 = gapInUnits(device_number, twin_number, epsilon_at_scale);
            largest_gap = @max(largest_gap, gap);
        }
    }
    return largest_gap;
}

/// THE STEP'S ARRAYS - every array the step program writes - and the bar each is held to when the device is compared
/// with the twin. The twin matches robot.zig to the bit; the device differs where its arithmetic rounds differently in
/// the last bit - a GPU's division and square root are allowed a few units in the last place, and a GPU may fuse a
/// multiply and an add into a single rounding - and the difference is measured against the size of each quantity
/// (`largestGapEpsilons`): a vector, a motion or an inertia as a whole, the mass matrix, its factor and the
/// acceleration world by world. The largest gaps over Geno's 64 worlds after one step, in epsilons:
///
///                                              lavapipe   RTX 5070   bar
///     poses, the floor's contacts, the frame,  8.3        16.0       256    a few roundings each; the bar is about
///     the mass matrix
///                                                                           3e-5 of a quantity's size - room for a
///                                                                           phone's GPU, while a wrong kernel misses
///                                                                           by thousands
///     the velocities and the forces            22.7       25.1       256    the same, a few roundings deeper
///     the factor, its pivots, the solve        239        230        1024   a factorisation carries the matrix's
///                                                                           conditioning: an input error of a few
///                                                                           epsilons can grow by up to its condition
///                                                                           number
///     the velocity update                      67.4       115        1024   a second factorisation, of M + dt D
///     the advance                              0.5        1.0        1024   each coordinate moves by dt x its rate,
///                                                                           and carries dt x the rate's error
pub const step_array_bars = [_]StepArrayBar{
    .{ .name = "body_positions", .numbers_sharing_scale = 4, .bar_epsilons = 256 },
    .{ .name = "body_orientations", .numbers_sharing_scale = 4, .bar_epsilons = 256 },
    .{ .name = "body_centres_of_mass", .numbers_sharing_scale = 4, .bar_epsilons = 256 },
    .{ .name = "joint_anchors", .numbers_sharing_scale = 4, .bar_epsilons = 256 },
    .{ .name = "joint_axes", .numbers_sharing_scale = 4, .bar_epsilons = 256 },
    .{ .name = "geom_positions", .numbers_sharing_scale = 4, .bar_epsilons = 256 },
    .{ .name = "geom_orientations", .numbers_sharing_scale = 4, .bar_epsilons = 256 },
    .{ .name = "floor_slot_positions", .numbers_sharing_scale = 4, .bar_epsilons = 256 },
    .{ .name = "floor_slot_distances", .numbers_sharing_scale = 0, .bar_epsilons = 256 },
    .{ .name = "floor_slot_first_tangents", .numbers_sharing_scale = 4, .bar_epsilons = 256 },
    .{ .name = "floor_slot_second_tangents", .numbers_sharing_scale = 4, .bar_epsilons = 256 },
    .{ .name = "site_positions", .numbers_sharing_scale = 4, .bar_epsilons = 256 },
    .{ .name = "site_orientations", .numbers_sharing_scale = 4, .bar_epsilons = 256 },
    .{ .name = "subtree_centres_of_mass", .numbers_sharing_scale = 4, .bar_epsilons = 256 },
    .{ .name = "dof_axes", .numbers_sharing_scale = 8, .bar_epsilons = 256 },
    .{ .name = "body_inertias", .numbers_sharing_scale = 16, .bar_epsilons = 256 },
    .{ .name = "mass_matrix", .numbers_sharing_scale = 0, .bar_epsilons = 256 },
    .{ .name = "composite_inertias", .numbers_sharing_scale = 16, .bar_epsilons = 256 },
    .{ .name = "body_velocities", .numbers_sharing_scale = 8, .bar_epsilons = 256 },
    .{ .name = "dof_axis_rates", .numbers_sharing_scale = 8, .bar_epsilons = 256 },
    .{ .name = "body_bias_accelerations", .numbers_sharing_scale = 8, .bar_epsilons = 256 },
    .{ .name = "subtree_bias_forces", .numbers_sharing_scale = 8, .bar_epsilons = 256 },
    .{ .name = "bias_joint_forces", .numbers_sharing_scale = 0, .bar_epsilons = 256 },
    .{ .name = "passive_joint_forces", .numbers_sharing_scale = 0, .bar_epsilons = 256 },
    .{ .name = "actuator_lengths", .numbers_sharing_scale = 0, .bar_epsilons = 256 },
    .{ .name = "actuator_velocities", .numbers_sharing_scale = 0, .bar_epsilons = 256 },
    .{ .name = "activation_rates", .numbers_sharing_scale = 0, .bar_epsilons = 256 },
    .{ .name = "actuator_forces", .numbers_sharing_scale = 0, .bar_epsilons = 256 },
    .{ .name = "actuator_joint_forces", .numbers_sharing_scale = 0, .bar_epsilons = 256 },
    .{ .name = "smooth_joint_forces", .numbers_sharing_scale = 0, .bar_epsilons = 256 },
    .{ .name = "mass_factor", .numbers_sharing_scale = 0, .bar_epsilons = 1024 },
    .{ .name = "mass_factor_inverse_diagonal", .numbers_sharing_scale = 0, .bar_epsilons = 1024 },
    .{ .name = "smooth_joint_accelerations", .numbers_sharing_scale = 0, .bar_epsilons = 1024 },
    .{ .name = "joint_accelerations", .numbers_sharing_scale = 0, .bar_epsilons = 1024 },
    .{
        .name = "velocity_changes",
        .numbers_sharing_scale = 0,
        .bar_epsilons = 1024,
        .written = .when_damped,
    },
    .{
        .name = "damped_mass_factor",
        .numbers_sharing_scale = 0,
        .bar_epsilons = 1024,
        .written = .when_damped,
    },
    .{
        .name = "damped_mass_factor_inverse_diagonal",
        .numbers_sharing_scale = 0,
        .bar_epsilons = 1024,
        .written = .when_damped,
    },
    .{ .name = "joint_velocities", .numbers_sharing_scale = 0, .bar_epsilons = 1024 },
    .{ .name = "activations", .numbers_sharing_scale = 0, .bar_epsilons = 1024 },
    .{ .name = "joint_positions", .numbers_sharing_scale = 0, .bar_epsilons = 1024 },
};

/// The numbers an arena holds, from its declaration in `robotgpu.Buffers`.
fn arenaLength(comptime arena: robotgpu.Arena) usize {
    return @typeInfo(@FieldType(robotgpu.Buffers, @tagName(arena))).array.len;
}

/// A device whose workgroup memory cannot hold Newton's working set (`robotgpu.newton_workgroup_bytes`), refused
/// before any pipeline is made, when `kernels` holds `newton_solve` - rather than a pipeline failing later, which on
/// the web is reported only asynchronously.
fn refuseSmallWorkgroupMemory(
    device: wgpu.DeviceHandle,
    kernels: []const Pipe.KernelWgsl,
) error{WorkgroupMemoryTooSmall}!void {
    const holds_newton: bool = for (kernels) |kernel| {
        if (eql(u8, kernel.name, "newton_solve")) {
            break true;
        }
    } else false;
    if (!holds_newton) {
        return;
    }
    const granted: u32 = wgpu.workgroupStorageLimit(device);
    if (granted < robotgpu.newton_workgroup_bytes) {
        std.log.err("robotgpu: the device grants {d} bytes of workgroup memory; Newton needs {d}", .{
            granted,
            robotgpu.newton_workgroup_bytes,
        });
        return error.WorkgroupMemoryTooSmall;
    }
}

/// Each world's moment as a learner's books take it (`robotgpu.recordMomentOf`): whether its next record starts a
/// stretch, its step in its episode, whether it is after the loss and whether the decision before it failed, and the
/// reference frame and clip it tracks - from a simulator's counters as its last decision left them (`integers`, the
/// integer arena as `Sim.requestCounters` reads it back, each counter where the layout says). The worlds from
/// `first_world` on, one a
/// moment. With planners, `plan_decision` is the decision of the plans the worlds are at - the decisions since the
/// replan - and a world's record is LABELLED where it follows its plan there (`robotgpu.followsPlanAt`), by its
/// `plan_following`, and BEGINS ITS PLAN where that is the replan's own decision; without planners (null), no record
/// is either.
pub fn recordMomentsFrom(
    counters: robotgpu.WorldIntegersLayout,
    first_world: u32,
    integers: []const u32,
    plan_decision: ?u32,
    out_moments: []robot.RecordMoment,
) void {
    for (out_moments, 0..) |*moment, moment_index| {
        const world: u32 = first_world + _u32(moment_index);
        const flags_at: u32 = counters.episode_flags.at(world, 0);
        const episode_steps_at: u32 = counters.episode_steps.at(world, 0);
        const aftermath_steps_left_at: u32 = counters.aftermath_steps_left.at(world, 0);
        const flags: u32 = integers[flags_at];
        const episode_steps: u32 = integers[episode_steps_at];
        const aftermath_steps_left: u32 = integers[aftermath_steps_left_at];
        const is_replan_decision: bool = plan_decision == 0;
        const labelled: bool = if (plan_decision != null) labelled: {
            const following: u32 = integers[counters.plan_following.at(world, 0)];
            break :labelled robotgpu.followsPlanAt(following, is_replan_decision);
        } else false;
        moment.* = robotgpu.recordMomentOf(flags, episode_steps, aftermath_steps_left);
        moment.labelled = labelled;
        moment.begins_plan = labelled and is_replan_decision;
        // The frame and clip the next record tracks, as the decision's resets left them: a policy's start is drawn
        // only where a horizon of its clip follows (`robot_track.Replay.Books.sampleStart`).
        moment.frame = integers[counters.world_frame.at(world, 0)];
        moment.clip = @intCast(integers[counters.world_clip.at(world, 0)]);
    }
}

/// WHAT A TRAINER's DECISIONS ON A DEVICE REPORT BESIDE ITS COUNTS, summed over the decisions counted
/// (`countTrainerDecisions`): the pushes given and their speeds' sum, the returns to the reference and their lengths
/// in decisions, and the watched pushes ended - kept, returned or failed - with those the worlds came back from
/// (`robot.PushBrake`).
pub const DeviceEvents = struct {
    pushes: u64 = 0,
    push_speed_sum: f64 = 0,
    returns: u64 = 0,
    return_decisions: u64 = 0,
    watched_pushes_settled: u64 = 0,
    watched_pushes_came_back: u64 = 0,
    /// The reference's skips (`robotgpu.skip_references`), and their lengths' sum in frames.
    skips: u64 = 0,
    skip_frames_sum: u64 = 0,
};

/// THE DECISION A READ OF THE WORLDS' FLAGS REPORTS, as its pushes were drawn: the number its draws were made at, the
/// run's draw seed, the speeds' range - its two ends and how far it was open - and the share of it whose pushes are
/// watched. The host makes each pushed world's speed draw again (`robot.drawUniform`, `robot.pushSpeed`): what the
/// world was pushed with, without reading it back.
pub const CountedDecision = struct {
    number: u32,
    draw_seed: u32,
    push_speed_min: f32,
    push_speed_max: f32,
    push_top_share: f32,
    push_watched_share: f32,
    /// The reference skips' lengths' range, in frames: a skip's length made again from its draw.
    skip_frames_min: u32,
    skip_frames_max: u32,
    /// The return lane's settings the decision's resets drew their kinds of start under (`robot.drawStartKind`).
    return_lane: robot.ReturnLaneStarts,

    /// The decision numbered `number`, with the pushes' settings as the simulator's uniform holds them, and its counts
    /// (the table of lying frames' entries among them).
    pub fn of(
        number: u32,
        options: robotgpu.StepOptions,
        counts: robotgpu.Counts,
        push_top_share: f32,
    ) CountedDecision {
        const counted: CountedDecision = .{
            .number = number,
            .draw_seed = options.draw_seed,
            .push_speed_min = options.push_speed_min,
            .push_speed_max = options.push_speed_max,
            .push_top_share = push_top_share,
            .push_watched_share = options.push_watched_share,
            .skip_frames_min = options.skip_frames_min,
            .skip_frames_max = options.skip_frames_max,
            .return_lane = robotgpu.returnLaneStartsOf(options, counts),
        };
        return counted;
    }
};

/// EACH WORLD's DECISION IN A TRAINER's COUNTS (`Resident.countDecision`), from the world's flags as the decision
/// left them - `lost`, `in_aftermath` - and the clip it was on DURING the decision, `clips_during`: a restart at
/// the decision's end has already put the world on its next clip, so the clip is read before the decision runs.
/// Acted without exploration, the decisions are the policy being judged, and counted apart. The decision's pushes
/// and returns join `events` (`DeviceEvents`), from the same flags, and each watched push that ended is told to the
/// trainer's fleet, whose top the brake holds (`Fleet.noteWatchedPush`). `counted` is the decision the flags are
/// of: a pushed world's speed is drawn again at its number, and a watched push whose draw falls outside the watched
/// share stops the program - the flags were then counted under another decision's number. A world whose record of
/// the decision was labelled in `counted_moments` - a planner whose action was its plan's (`recordMomentsFrom`) - is
/// counted again in the teacher's own counts (`Resident.countPlannerDecision`).
pub fn countTrainerDecisions(
    comptime M: type,
    trainer: *z.robot_track_resident.Resident(M),
    counters: robotgpu.WorldIntegersLayout,
    first_world: u32,
    integers: []const u32,
    clips_during: []const u32,
    counted_moments: []const robot.RecordMoment,
    judged: bool,
    counted: CountedDecision,
    events: *DeviceEvents,
) void {
    for (clips_during, counted_moments, 0..) |clip, moment, character_index| {
        const world: u32 = first_world + _u32(character_index);
        const flags_at: u32 = counters.episode_flags.at(world, 0);
        const flags: u32 = integers[flags_at];
        const lost: bool = flags & robotgpu.episodeFlagBit(.lost) != 0;
        const in_aftermath: bool = flags & robotgpu.episodeFlagBit(.in_aftermath) != 0;
        trainer.countDecision(clip, lost, in_aftermath, judged);
        // The teacher's own: a decision whose action was its plan's - its record labelled. A planner acting from
        // the policy, between its replans or after a plan that did not teach, counts among everyone alone.
        if (moment.labelled) {
            trainer.countPlannerDecision(lost, in_aftermath, judged);
        }
        // The student's lane's own: a decision whose action was the student's.
        if (trainer.inStudentLane(character_index)) {
            trainer.countLaneDecision(lost, in_aftermath, judged);
        }
        const pushed: bool = flags & robotgpu.episodeFlagBit(.pushed) != 0;
        if (pushed) {
            const speed_draw: f32 = robot.drawUniform(counted.draw_seed, world, counted.number, .push_speed, 0);
            // THE HOST's DRAW IS THE DEVICE's. A world just pushed that is now watched was given a push in the
            // watched share of the range (`robot.drawPush`), so the draw made again here - at the number this read
            // is counted under - falls there too. Both sides compute it exactly: the hash is integer arithmetic,
            // its 24 bits are exact in a float, and the share's bound is one correctly rounded subtraction. A draw
            // below the bound was therefore made at another decision's number.
            const now_watched: bool = integers[counters.watched_push_left.at(world, 0)] > 0;
            const watched_from: f32 = 1.0 - counted.push_watched_share;
            const draw_is_the_pushs: bool = !now_watched or speed_draw >= watched_from;
            assertf(draw_is_the_pushs, @src(), "world {d}'s watched push, counted at decision {d}: a draw of {d}", .{
                world,
                counted.number,
                speed_draw,
            });
            const speed: f32 = robot.pushSpeed(
                counted.push_speed_min,
                counted.push_speed_max,
                counted.push_top_share,
                speed_draw,
            );
            events.pushes += 1;
            events.push_speed_sum += speed;
        }
        // A skip of the reference: its length made again from its draw, at the number this read is counted under.
        const skipped: bool = flags & robotgpu.episodeFlagBit(.reference_skipped) != 0;
        if (skipped) {
            const length_choices: u32 = counted.skip_frames_max - counted.skip_frames_min + 1;
            const length_draw: u32 =
                robot.drawBelow(counted.draw_seed, world, counted.number, .skip_length, 0, length_choices);
            events.skips += 1;
            events.skip_frames_sum += counted.skip_frames_min + length_draw;
        }
        const returned: bool = flags & robotgpu.episodeFlagBit(.returned) != 0;
        if (returned) {
            events.returns += 1;
            events.return_decisions += integers[counters.return_lengths.at(world, 0)];
            trainer.fleet.noteReturnOf(character_index);
        }
        // THE RETURN LANE's KIND OF START, after the return - which was the ended episode's: a world whose episode
        // ended began another in the decision's resets, at the number it now holds, under the decision's settings;
        // the host makes the device's draw again (`robot.drawStartKind`), as it makes a push's - and its returns'
        // half (`robot.drawReturnGroup`), as the ways' host draws it. The fleet keeps the half as the episode's
        // group, or names the episode the student's for a lane's character (`Fleet.setStudentCharacters`).
        const finished: bool = flags & robotgpu.episodeFlagBit(.finished) != 0;
        if (finished) {
            const episode: u32 = integers[counters.episode_numbers.at(world, 0)];
            const kind: robot.StartKind = robot.drawStartKind(counted.draw_seed, world, episode, counted.return_lane);
            const drawn_half: robot.ReturnGroup = robot.drawReturnGroup(counted.draw_seed, world, episode);
            trainer.fleet.noteDeviceStart(character_index, kind, drawn_half);
        }
        const watched_push_settled: bool = flags & robotgpu.episodeFlagBit(.watched_push_settled) != 0;
        if (watched_push_settled) {
            const came_back: bool = flags & robotgpu.episodeFlagBit(.watched_push_came_back) != 0;
            events.watched_pushes_settled += 1;
            events.watched_pushes_came_back += @intFromBool(came_back);
            trainer.fleet.noteWatchedPush(came_back);
        }
    }
}

/// A PLAN's ACTION AT DECISION `decision`, on the host - the line `robotgpu.follow_plans` draws on the device: the
/// knots spread evenly over `horizon` decisions, the action at d on the straight line between the two knots around
/// position d (K - 1) / H, held at the last knot past the horizon. `knots` is the plan, knot after knot, each the whole
/// action (`action_count` numbers).
pub fn planActionAt(
    knots: []const f32,
    knot_count: u32,
    action_count: u32,
    horizon: f32,
    decision: f32,
    out_action: []f32,
) void {
    assertf(knot_count >= 2, @src(), "planActionAt: a plan of {d} knots - a plan is a line", .{knot_count});
    const last_knot: f32 = _f32(knot_count - 1);
    const knot_position: f32 = decision * last_knot / horizon;
    const clamped_position: f32 = clamp(knot_position, 0, last_knot);
    const knot_at_or_before: u32 = @trunc(clamped_position);
    const lower_knot: u32 = @min(knot_at_or_before, knot_count - 2);
    const share_of_upper: f32 = clamped_position - _f32(lower_knot);
    for (out_action, 0..) |*action, number| {
        const at_lower: f32 = knots[lower_knot * action_count + number];
        const at_upper: f32 = knots[(lower_knot + 1) * action_count + number];
        action.* = at_lower + share_of_upper * (at_upper - at_lower);
    }
}

/// THE WARM START: the previous plan moved `shift` decisions on - a replan comes `shift` decisions after the plan it
/// replaces, so what that plan meant for then is where the new one starts. Each new knot takes the previous plan's
/// action at its own time plus the shift, the last knot's held past the previous horizon.
///
///     previous    k0 -------- k1 -------- k2                       K = 3, H = 8, shift 4
///     decision    0     2     4     6     8    10    12
///     warm start              k0 -------- k1 -------- k2 (held at the previous k2)
pub fn shiftedPlan(
    previous: []const f32,
    knot_count: u32,
    action_count: u32,
    horizon: f32,
    shift: f32,
    out_knots: []f32,
) void {
    const knot_spacing: f32 = horizon / _f32(knot_count - 1);
    var knot: u32 = 0;
    while (knot < knot_count) : (knot += 1) {
        const knot_time: f32 = _f32(knot) * knot_spacing;
        const time_in_previous: f32 = knot_time + shift;
        const knot_action: []f32 = out_knots[knot * action_count ..][0..action_count];
        planActionAt(previous, knot_count, action_count, horizon, time_in_previous, knot_action);
    }
}

/// How a replan draws its candidates: a run's setting, defined with the task's others (`robot.PlanDrawing`).
pub const PlanDrawing = robot.PlanDrawing;

/// A CANDIDATE DRAWN (`robot.PlanDrawing`): `out_plan` (a plan: knot after knot, each the whole action of
/// `action_count` numbers) a normal draw at every knot and number about `center` - about zero when there is none, the
/// policy itself around the policy and the servo as whole actions, as a replan's first round draws; about the last
/// round's mean in the rounds that refine it (`Sim.beginRound`). The knots are joined by straight lines, so noise drawn
/// independently at each knot is already a smooth path between them. The noise is in units of the characters'
/// exploration, `exploration_spread` in the action's own units, as their acting adds it to every choice, times
/// `spread_share` - 1 in a replan's first round, less in the rounds after it. The reach is in radians, divided by the
/// servo's scale (an action's numbers are in units of `action_scale` radians). The offsets are the first
/// `offset_count` numbers of an action, each drawn number kept within the reach of what the plan is added to - the
/// servo's target, or the policy's choice - wherever its centre is; the limbs' stiffnesses follow them, unbounded.
///
///     about zero, a share of 1      number = clamp(noise, -reach, reach)              a first round's candidate
///     about a mean m, a share s     number = clamp(m + s x noise, -reach, reach)      a later round's
pub fn drawPlan(
    random: Random,
    action_count: u32,
    offset_count: u32,
    action_scale: f32,
    exploration_spread: f32,
    drawing: PlanDrawing,
    spread_share: f32,
    center: ?[]const f32,
    out_plan: []f32,
) void {
    if (center) |plan_center| {
        assertf(plan_center.len == out_plan.len, @src(), "a plan of {d} numbers drawn about one of {d}", .{
            out_plan.len,
            plan_center.len,
        });
    }
    const offset_noise: f32 = spread_share * drawing.offset_noise_spreads * exploration_spread;
    const stiffness_noise: f32 = spread_share * drawing.stiffness_noise_spreads * exploration_spread;
    const offset_reach: f32 = drawing.offset_reach_radians / action_scale;
    for (out_plan, 0..) |*number, at| {
        const number_in_action: usize = at % action_count;
        const is_offset: bool = number_in_action < offset_count;
        const noise_scale: f32 = if (is_offset) offset_noise else stiffness_noise;
        const drawn: f32 = noise_scale * random.floatNorm(f32);
        const about: f32 = if (center) |plan_center| plan_center[at] else 0;
        const number_drawn: f32 = about + drawn;
        number.* = if (is_offset) clamp(number_drawn, -offset_reach, offset_reach) else number_drawn;
    }
}

/// A MODEL PLAN AS A PHYSICS PLAN's KNOTS (the funnel, `Planning.seeds`): the model planner's chosen plan for a
/// character - `model_plan`, its corrections step by step [step][action], each step `spans[step]` decisions long - as
/// the knots of a physics plan around the policy, `knot_count` knots over `horizon` decisions from the replan. The
/// model plan was decided one decision before the replan, so the physics plan's decision t is the model plan's t + 1;
/// a knot takes the correction of the model step that covers its decision, the last step's past the model plan's end:
///
///     model plan     steps of 1, 1, 4, 4 decisions: c0 c1 c2 c2 c2 c2 c3 c3 c3 c3        (decisions 0 .. 9)
///     replan         one decision later; knots at decisions 0, 4, 8 of 8  ->  model decisions 1, 5, 9  ->  c1 c2 c3
pub fn modelPlanAsKnots(
    model_plan: []const f32,
    spans: []const u32,
    action_count: u32,
    knot_count: u32,
    horizon: u32,
    out_knots: []f32,
) void {
    const step_count: usize = spans.len;
    assertf(model_plan.len == step_count * action_count, @src(), "a model plan of {d} numbers for {d} steps", .{
        model_plan.len,
        step_count,
    });
    const knot_spacing: f32 = _f32(horizon) / _f32(knot_count - 1);
    var knot: u32 = 0;
    while (knot < knot_count) : (knot += 1) {
        // The knot's decision, one decision on in the model plan's time.
        const knot_decision: u32 = @trunc(_f32(knot) * knot_spacing + 0.5);
        const model_decision: u32 = knot_decision + 1;
        // The model step covering it: the last whose start is at or before it.
        var covering_step: usize = 0;
        var step_start: u32 = 0;
        for (spans, 0..) |span, step| {
            if (step_start > model_decision) {
                break;
            }
            covering_step = step;
            step_start += span;
        }
        const correction: []const f32 = model_plan[covering_step * action_count ..][0..action_count];
        @memcpy(out_knots[knot * action_count ..][0..action_count], correction);
    }
}

/// `mostInTrouble` from the `first_choice`-th of `out_chosen` on, the ones before it chosen already and passed over:
/// a choice made in two rankings (`choosePlannerCharacters`).
fn chooseMostInTrouble(
    troubles: []const f32,
    out_chosen: []u32,
    first_choice: usize,
) void {
    assertf(out_chosen.len <= troubles.len, @src(), "{d} chosen of {d}", .{ out_chosen.len, troubles.len });
    for (out_chosen[first_choice..], first_choice..) |*chosen, choice| {
        var best_index: ?u32 = null;
        var best_trouble: f32 = -inf(f32);
        for (troubles, 0..) |trouble, index_usize| {
            const index: u32 = @intCast(index_usize);
            const already_chosen: bool = indexOfScalar(u32, out_chosen[0..choice], index) != null;
            if (already_chosen) {
                continue;
            }
            // Not a number ranks behind -inf: taken only when nothing else is left.
            const usable: f32 = if (isNan(trouble)) -inf(f32) else trouble;
            const beats: bool = best_index == null or usable > best_trouble;
            if (beats) {
                best_index = index;
                best_trouble = usable;
            }
        }
        chosen.* = best_index.?;
    }
    sortSlice(u32, out_chosen, {}, std.sort.asc(u32));
}

/// THE CHARACTERS IN MOST TROUBLE: the indices of the `out_chosen.len` largest of `troubles`, in increasing order - of
/// equal troubles the earlier first, and a trouble that is not a number (a world whose physics failed) behind every
/// other. One pass a choice over every trouble: a few planners among a thousand characters is a few thousand
/// comparisons, once a replan.
///
///     troubles   0.1  0.9  0.4  0.9  0.2        two chosen
///     chosen     1, 3                            the two at 0.9
pub fn mostInTrouble(troubles: []const f32, out_chosen: []u32) void {
    chooseMostInTrouble(troubles, out_chosen, 0);
}

/// A CHARACTER's TROUBLE AS THE PLANNERS CHOSEN BY TROUBLE RANK IT (`choosePlannerCharacters`): its projected
/// trouble while it holds its reference (`robot.projectedHazard`, 0 or more); minus infinity - behind every character
/// holding its own - in its aftermath, its reference lost (`aftermath_steps_left` above 0). The slots the returns'
/// first moments leave go to the characters a plan can still keep on their reference, the pushed ones first, and to
/// the returns further on only when fewer than the planners still hold theirs.
///
///     trouble            0.4   1.3   0.9        two chosen (`mostInTrouble`)
///     aftermath left       0    25     0        ranked as 0.4, -inf, 0.9: the first and the third
pub fn troubleHoldingTheReference(trouble: f32, aftermath_steps_left: u32) f32 {
    const reference_lost: bool = aftermath_steps_left > 0;
    if (reference_lost) {
        return -inf(f32);
    }
    return trouble;
}

/// WHAT THE PLANNERS ARE CHOSEN BY, one character's (`choosePlannerCharacters`), read back before a replan: its
/// projected trouble (`robot.projectedHazard` of its loss fraction), whether it is in an aftermath - its reference
/// lost, its return under way - the decisions since the loss, and its return's potential (`robot.ReturnPotential`).
pub const PlannerReading = struct {
    trouble: f32,
    in_aftermath: bool,
    decisions_since_loss: u32,
    potential: f32,
    /// Whether its return is still coming nearer home (`PlannerWays.noteProgress`): its potential has risen within
    /// the ways' stuck window. Such a return is planned first past its first moments too; one that has stopped
    /// rising - stuck - gives its planner up to the others. False where no ways ride.
    is_progressing: bool = false,
    /// Whether it may be given a planner: false for a return of the ruled half (`robot.ReturnGroup`), whose way is
    /// the rule's alone, and for a character on a live get-up (`PlannerWays.isOnLiveRise`) - it is chosen neither
    /// among the returns nor by its trouble.
    may_plan: bool = true,
};

/// THE PLANNERS' CHARACTERS AT A REPLAN (`Sim.choosePlanners`), `out_chosen.len` of `readings`, sorted. First the
/// characters in a RETURN's FIRST MOMENTS - in an aftermath, fewer than `early_return_decisions` decisions since the
/// loss - or in a return still coming nearer home (`PlannerReading.is_progressing`), the farthest from their
/// reference first (the lowest potential): the decisions that choose a way back, where the physics' search is worth
/// most. Then, for the slots left, the others as the planners chosen by trouble rank them
/// (`troubleHoldingTheReference`): the most in trouble of those still holding their reference, and the returns past
/// their first moments - and stuck - last. `scratch` holds one number a character.
///
///     character               0      1      2      3      4
///     in aftermath            no     yes    yes    yes    no
///     decisions since loss    -      10     70     30     -        early returns: under 45 decisions
///     potential               -      -120   -285   -260   -
///     trouble                 0.9    -      -      -      0.3
///     three chosen                                                  3 (-260), then 1 (-120), then 0 (0.9): 0, 1, 3
///
/// Character 2 is the farthest away, but 70 decisions into its return: what it will do is mostly decided.
pub fn choosePlannerCharacters(
    readings: []const PlannerReading,
    early_return_decisions: u32,
    scratch: []f32,
    out_chosen: []u32,
) void {
    assertf(scratch.len == readings.len and out_chosen.len <= readings.len, @src(), "{d} chosen of {d}", .{
        out_chosen.len,
        readings.len,
    });
    // The returns' first moments and the returns still coming nearer, by how far each is from its reference.
    var planned_returns: usize = 0;
    for (readings, scratch) |reading, *score| {
        const is_early: bool = reading.decisions_since_loss < early_return_decisions;
        const is_coming_back: bool = reading.in_aftermath and (is_early or reading.is_progressing);
        const is_planned_return: bool = reading.may_plan and is_coming_back;
        score.* = if (is_planned_return) -reading.potential else -inf(f32);
        planned_returns += @intFromBool(is_planned_return);
    }
    const returns_chosen: usize = @min(planned_returns, out_chosen.len);
    mostInTrouble(scratch, out_chosen[0..returns_chosen]);
    if (returns_chosen == out_chosen.len) {
        return;
    }
    // The slots left: by trouble, the characters already chosen passed over - and those that may not plan last of
    // all.
    for (readings, scratch) |reading, *score| {
        const steps_left: u32 = @intFromBool(reading.in_aftermath);
        score.* = if (reading.may_plan) troubleHoldingTheReference(reading.trouble, steps_left) else -inf(f32);
    }
    chooseMostInTrouble(scratch, out_chosen, returns_chosen);
    sortSlice(u32, out_chosen, {}, std.sort.asc(u32));
}

/// THE CHARACTERS THAT MAY FOLLOW A PLAN, of `readings.len` characters from world `first_character`: every one but
/// the worlds commanded by pose (`robot.PoseCommandWorlds`, a student's lane). A plan's knots are a tracker's
/// actions - offsets on the reference - and a world commanded by pose would take them for places in its joints'
/// ranges, so no planner is ever chosen there, however few the others are (`PlannerReading.may_plan` only ranks a
/// character last). Their readings are packed to the front of `readings`, in order, and each one's character written
/// beside it in `out_characters`; returns how many there are. The planners are then chosen among the packed readings
/// (`choosePlannerCharacters`), and a chosen index read back through `out_characters`.
///
///     character         0    1    2    3    4        worlds 8 .. 12; worlds 8 and 9 commanded by pose
///     packed readings   2    3    4                  out_characters 2, 3, 4 - three may follow a plan
pub fn packPlannableReadings(
    readings: []PlannerReading,
    first_character: u32,
    pose_worlds: robot.PoseCommandWorlds,
    out_characters: []u32,
) u32 {
    assertf(out_characters.len == readings.len, @src(), "{d} characters' places for {d} readings", .{
        out_characters.len,
        readings.len,
    });
    var plannable_count: u32 = 0;
    for (readings, 0..) |reading, character_index| {
        const character: u32 = @intCast(character_index);
        const world: u32 = first_character + character;
        if (pose_worlds.holds(world)) {
            continue;
        }
        readings[plannable_count] = reading;
        out_characters[plannable_count] = character;
        plannable_count += 1;
    }
    return plannable_count;
}

/// WHERE THE TOP SHARE BEGINS in `held` numbers sorted from the lowest up: the index of the lowest of the top `share`
/// of them - at least one of them, all of them at a share of 1. Ten at 0.4: the top four, from index 6.
pub fn topShareStart(held: usize, share: f32) usize {
    assertf(held > 0 and share > 0 and share <= 1, @src(), "the top {d} of {d}", .{ share, held });
    const below_share: f32 = (1.0 - share) * _f32(held);
    const start: usize = @trunc(below_share);
    return @min(start, held - 1);
}

/// THE BEST OF A PLANNER's CANDIDATES: the index, in its block of scores, of the highest - the first of them on a
/// tie, so the warm start (the block's first) is kept when no drawn candidate beats it. A score that is not a number
/// - a candidate whose physics failed - is never the best.
pub fn bestInBlock(block_scores: []const f32) usize {
    var best_index: usize = 0;
    var best_score: f32 = -inf(f32);
    for (block_scores, 0..) |score, index| {
        const is_number: bool = !isNan(score);
        const beats_the_best: bool = is_number and score > best_score;
        if (beats_the_best) {
            best_index = index;
            best_score = score;
        }
    }
    return best_index;
}

/// THE CANDIDATE A PLANNER THAT TAKES ITS BEST WHOLE CHOOSES (`Planning.takes_best`): the best of its block's scores,
/// each raised by its bonus (`Planning.choice_bonuses`) - the first of them on a tie; a score that is not a number,
/// never. A bonus is how a way under way is kept: its candidates are chosen as if they scored that much more, so a
/// candidate that leaves it must beat them by the bonus (`track.WayReplans.switch_margin_decisions`).
///
///     scores    4.0   3.1   5.2   nan
///     bonuses   2     2     0     0         chosen: the first, 6.0 - the third beat it, but not by 2
pub fn bestWithBonuses(block_scores: []const f32, block_bonuses: []const f32) usize {
    assertf(block_bonuses.len == block_scores.len, @src(), "{d} bonuses for {d} scores", .{
        block_bonuses.len,
        block_scores.len,
    });
    var best_index: usize = 0;
    var best_chosen_score: f32 = -inf(f32);
    for (block_scores, block_bonuses, 0..) |score, bonus, index| {
        const chosen_score: f32 = score + bonus;
        const beats_the_best: bool = !isNan(score) and chosen_score > best_chosen_score;
        if (beats_the_best) {
            best_index = index;
            best_chosen_score = chosen_score;
        }
    }
    return best_index;
}

/// THE BEST CANDIDATE's WEIGHT ALONE: `out_weights` all 0 but the chosen one's (`bestWithBonuses`), which is 1 - the
/// weighted mean is then that candidate itself, its knots and its score (`Planning.takes_best`). False, every weight
/// 0, when the chosen score is not finite: no score is.
///
///     scores   1.5   -0.2   2.4   nan        bonuses all 0        weights   0   0   1   0
pub fn bestAlone(
    block_scores: []const f32,
    block_bonuses: []const f32,
    out_weights: []f32,
) bool {
    assertf(out_weights.len == block_scores.len, @src(), "{d} weights for {d} scores", .{
        out_weights.len,
        block_scores.len,
    });
    @memset(out_weights, 0);
    const best: usize = bestWithBonuses(block_scores, block_bonuses);
    if (!isFinite(block_scores[best])) {
        return false;
    }
    out_weights[best] = 1;
    return true;
}

/// THE CANDIDATES' WEIGHTS, MPPI's (`robot.PlanningOptions.temperature`): each candidate of a planner's block weighed
/// by
///
///     w_i = exp((s_i - s_best) / (T x spread)) / sum_j exp((s_j - s_best) / (T x spread))
///
/// over the block's finite scores - spread their standard deviation - into `out_weights`, which then sum to 1; a score
/// that is not finite, a candidate whose physics failed, weighs nothing. The best weighs most, and the temperature T,
/// read against the scores' own spread, sets how far the rest share in the plan: near 0 the best alone, high every
/// candidate alike; scores all equal, no spread, weigh alike. Read against the spread, the weights do not change when
/// every score is scaled - the same plan from a score in other units. False, every weight 0, when no score is finite.
///
/// Worked, at T = 1: scores 1, 0 and 2 - best 2, spread 0.816 - weigh exp(-1.22), exp(-2.45) and exp(0), that is
/// 0.29, 0.09 and 1, normalised 0.21, 0.06 and 0.72.
pub fn candidateWeights(
    block_scores: []const f32,
    temperature: f32,
    out_weights: []f32,
) bool {
    assertf(block_scores.len == out_weights.len, @src(), "{d} scores, {d} weights", .{
        block_scores.len,
        out_weights.len,
    });
    var finite_count: u32 = 0;
    var best: f32 = -inf(f32);
    var score_sum: f64 = 0;
    for (block_scores) |score| {
        if (!isFinite(score)) {
            continue;
        }
        finite_count += 1;
        best = @max(best, score);
        score_sum += score;
    }
    if (finite_count == 0) {
        @memset(out_weights, 0);
        return false;
    }
    const score_mean: f64 = score_sum / _f64(finite_count);
    var squares_sum: f64 = 0;
    for (block_scores) |score| {
        if (!isFinite(score)) {
            continue;
        }
        const deviation: f64 = score - score_mean;
        squares_sum += deviation * deviation;
    }
    const spread: f32 = @floatCast(@sqrt(squares_sum / _f64(finite_count)));
    const scale: f32 = temperature * spread;
    var weight_sum: f32 = 0;
    for (block_scores, out_weights) |score, *weight| {
        if (!isFinite(score)) {
            weight.* = 0;
            continue;
        }
        // No spread: every finite score the best's, each weighing alike.
        const exponent: f32 = if (scale > 0) (score - best) / scale else 0;
        weight.* = @exp(exponent);
        weight_sum += weight.*;
    }
    // The best weighs exp(0) = 1 before the division: the sum is at least 1.
    for (out_weights) |*weight| {
        weight.* /= weight_sum;
    }
    return true;
}

/// How a trainer's planners plan - their candidates, their replan interval, how often a plan is followed whole, the
/// drawing: a run's settings, defined with the task's others (`robot.PlanningOptions`).
pub const PlanningOptions = robot.PlanningOptions;

/// THE PLANNERS AND THEIR PLANS, kept on the host between replans (`Sim.replan`). Each planner is a character's world;
/// its candidates are a block of the batch's first worlds, `candidates_per_planner` of them, planner after planner -
/// every planner after them all:
///
///     world     0  1  2  3 | 4  5  6  7 | 8  9  10 11 12 13 14 15        2 planners of 4 candidates
///               candidates of planner 9 | of planner 11 | characters (planners 9 and 11 among them)
///
/// A plan is the simulator's plan shape (`robotgpu.Counts.plan_knot_count` knots over `plan_horizon` decisions) of
/// the action's numbers - the whole action, or an offset around the policy's (`form`). The buffers are the struct's
/// own, allocated by `init` from the `gpa` it is given and freed by `deinit`.
///
/// THE PLANNERS MAY CHANGE (`replacePlanners`): the candidates' worlds are a block for each of the planners `init` is
/// given, and fewer may plan - the first `planner_count` of `planner_worlds`, each with the block of its place. A
/// replan runs their blocks alone; the blocks after them wait (`candidateCount`, `candidateCapacity`).
pub const Planning = struct {
    /// The planners, in their blocks' order: the first `planner_count` plan (`planners`); the room is one a block.
    planner_worlds: []u32,
    planner_count: u32,
    /// Each planner's plan, planner after planner.
    plans: []f32,
    /// What the plans' numbers are (`robot.PlanForm`): whole actions from `init`, offsets around the policy once
    /// `planAroundPolicy` has made them so. The simulator is told at each replan (`Sim.setPlanForm`).
    form: robot.PlanForm,
    /// THE FUNNEL's SEEDS, for the next replan around the policy: a plan a planner, in the planners' order, and
    /// whether each has one - the model planner's chosen plan for that character (`modelPlanAsKnots`). A seeded
    /// planner's candidates are its warm start, the policy itself (a plan of zeros, every planner's around the
    /// policy), its seed, then the drawn: the physics refines what the model screened. Set by the caller before
    /// `Sim.beginReplan`, which consumes them.
    seeds: []f32,
    seeded: []bool,
    /// WHICH PLANS TEACH (`judgePlans`): each planner's, from the last replan on; and the window of the last plans'
    /// advantages over their baseline - its numbers, how many it holds, where the next goes - with room to sort them
    /// for the threshold.
    teaches: []bool,
    /// WHICH PLANNERS TAKE THEIR BEST CANDIDATE WHOLE, a planner each, set at every replan: a planner that chooses a
    /// way back (`PlannerWays`). A way is chosen whole - a mean of a walk and a rise is neither - so its plan is its
    /// best candidate's knots rather than the candidates' weighted mean (`weighBlock`), and it follows that plan at
    /// every decision until the next replan: the best candidate as it was lived, its way with it.
    takes_best: []bool,
    /// THE BONUS EACH CANDIDATE's SCORE IS CHOSEN WITH by a planner that takes its best whole (`bestWithBonuses`), a
    /// candidate each: zero, but where a planner keeps a way under way (`PlannerWays`) - its candidates that keep it
    /// are chosen as if they scored this much more. Set at every replan with ways.
    choice_bonuses: []f32,
    plan_advantages: []f32,
    advantages: []f32,
    advantage_count: u32,
    advantage_next: u32,
    advantages_sorted: []f32,
    /// THE TEACHER's RUNNING TOTALS, for the log (a trainer's `RoundTotals`): the plans judged against their baseline,
    /// those that taught, and their advantages' sum - since the planning began.
    judged_plans: u64 = 0,
    teaching_plans: u64 = 0,
    advantage_sum: f64 = 0,
    /// A REPLAN's WORK: every candidate's knots, laid out as the device holds a world's (a block of `knot_stride`
    /// numbers, the plan padded to four), candidate after candidate - so one write gives them to the first worlds;
    /// every candidate's score, read back; and the copy table, each world's source or null.
    candidate_knots: []f32,
    candidate_scores: []f32,
    copy_sources: []?u32,
    /// A planner's block of weights (`candidateWeights`): one planner's at a time, the replan's and the judgement's
    /// scratch.
    candidate_weights: []f32,
    /// The plan's shape: `knot_count` knots of `action_count` numbers - `plan_numbers` in all - over `horizon`
    /// decisions; and a world's block of knots on the device.
    knot_count: u32,
    action_count: u32,
    plan_numbers: u32,
    horizon: u32,
    knot_stride: u32,
    /// The task's action: its first `offset_count` numbers the joints' offsets, in units of `action_scale` radians.
    offset_count: u32,
    action_scale: f32,
    /// The spread of the characters' exploration, in the action's units: what the candidates' noise is measured in
    /// (`robot.PlanDrawing`).
    exploration_spread: f32,
    options: PlanningOptions,

    /// The planning of a simulator of `counts` and `layout` - its worlds, its action, its plans' shape (two knots at
    /// least) - for the planners `planner_worlds`, whose action's first `offset_count` numbers are offsets in units of
    /// `action_scale` radians, and whose characters explore at `exploration_spread`.
    pub fn init(
        gpa: Allocator,
        counts: robotgpu.Counts,
        layout: robotgpu.Layout,
        planner_worlds: []const u32,
        offset_count: u32,
        action_scale: f32,
        exploration_spread: f32,
        options: PlanningOptions,
    ) !Planning {
        const planner_count: usize = planner_worlds.len;
        const candidates_per_planner: u32 = options.candidates_per_planner;
        const candidate_count: u32 = @intCast(planner_count * candidates_per_planner);
        const world_count: u32 = counts.world_count;
        const knot_count: u32 = counts.plan_knot_count;
        const horizon: u32 = counts.plan_horizon;
        assertf(knot_count >= 2 and horizon >= 1, @src(), "a plan of {d} knots over {d} decisions: a plan is a line", .{
            knot_count,
            horizon,
        });
        const action_count: u32 = counts.action_count;
        const plan_numbers: u32 = knot_count * action_count;
        const knot_stride: u32 = layout.world_f.plan_knots.stride;
        // The candidates are the batch's first worlds: every planner after them.
        for (planner_worlds) |planner_world| {
            const after_the_candidates: bool = planner_world >= candidate_count and planner_world < world_count;
            assertf(after_the_candidates, @src(), "planner {d}: candidates take the first {d} of {d} worlds", .{
                planner_world,
                candidate_count,
                world_count,
            });
        }
        const owned_worlds: []u32 = try gpa.dupe(u32, planner_worlds);
        errdefer gpa.free(owned_worlds);
        const plans: []f32 = try gpa.alloc(f32, planner_count * plan_numbers);
        errdefer gpa.free(plans);
        @memset(plans, 0);
        const seeds: []f32 = try gpa.alloc(f32, planner_count * plan_numbers);
        errdefer gpa.free(seeds);
        @memset(seeds, 0);
        const seeded: []bool = try gpa.alloc(bool, planner_count);
        errdefer gpa.free(seeded);
        @memset(seeded, false);
        const teaches: []bool = try gpa.alloc(bool, planner_count);
        errdefer gpa.free(teaches);
        @memset(teaches, false);
        const takes_best: []bool = try gpa.alloc(bool, planner_count);
        errdefer gpa.free(takes_best);
        @memset(takes_best, false);
        const plan_advantages: []f32 = try gpa.alloc(f32, planner_count);
        errdefer gpa.free(plan_advantages);
        @memset(plan_advantages, 0);
        assertf(options.teach_window > 0, @src(), "a teaching window of no plans", .{});
        const advantages: []f32 = try gpa.alloc(f32, options.teach_window);
        errdefer gpa.free(advantages);
        const advantages_sorted: []f32 = try gpa.alloc(f32, options.teach_window);
        errdefer gpa.free(advantages_sorted);
        // The padding of every candidate's block stays zero, as the device's arena holds it.
        const candidate_knots: []f32 = try gpa.alloc(f32, candidate_count * knot_stride);
        errdefer gpa.free(candidate_knots);
        @memset(candidate_knots, 0);
        const candidate_scores: []f32 = try gpa.alloc(f32, candidate_count);
        errdefer gpa.free(candidate_scores);
        const choice_bonuses: []f32 = try gpa.alloc(f32, candidate_count);
        errdefer gpa.free(choice_bonuses);
        @memset(choice_bonuses, 0);
        const copy_sources: []?u32 = try gpa.alloc(?u32, world_count);
        errdefer gpa.free(copy_sources);
        const candidate_weights: []f32 = try gpa.alloc(f32, candidates_per_planner);
        errdefer gpa.free(candidate_weights);
        @memset(candidate_weights, 0);
        // The copy table: each planner's block of candidates its copies, planner after planner.
        @memset(copy_sources, null);
        for (planner_worlds, 0..) |planner_world, planner_index| {
            const first_candidate: usize = planner_index * candidates_per_planner;
            @memset(copy_sources[first_candidate..][0..candidates_per_planner], planner_world);
        }
        return .{
            .planner_worlds = owned_worlds,
            .plans = plans,
            .candidate_knots = candidate_knots,
            .candidate_scores = candidate_scores,
            .copy_sources = copy_sources,
            .candidate_weights = candidate_weights,
            .knot_count = knot_count,
            .action_count = action_count,
            .plan_numbers = plan_numbers,
            .horizon = horizon,
            .knot_stride = knot_stride,
            .offset_count = offset_count,
            .action_scale = action_scale,
            .exploration_spread = exploration_spread,
            .options = options,
            .form = .whole_actions,
            .planner_count = @intCast(planner_count),
            .seeds = seeds,
            .seeded = seeded,
            .teaches = teaches,
            .takes_best = takes_best,
            .choice_bonuses = choice_bonuses,
            .plan_advantages = plan_advantages,
            .advantages = advantages,
            .advantage_count = 0,
            .advantage_next = 0,
            .advantages_sorted = advantages_sorted,
        };
    }

    /// THE PLANS MADE OFFSETS AROUND THE POLICY, from the next replan on (`robot.PlanForm.offsets_around_policy`):
    /// every plan zero - the policy itself - for a whole action's numbers read as an offset would be a plan no search
    /// chose. The first replan around the policy then warm-starts from the policy and draws its candidates about it.
    /// Once: the plans do not go back to whole actions.
    pub fn planAroundPolicy(planning: *Planning) void {
        assertf(planning.form == .whole_actions, @src(), "the plans are offsets around the policy already", .{});
        @memset(planning.plans, 0);
        planning.form = .offsets_around_policy;
        // The window's advantages were over the servo: those over the policy are another measure, begun afresh.
        planning.advantage_count = 0;
        planning.advantage_next = 0;
    }

    pub fn deinit(planning: Planning, gpa: Allocator) void {
        gpa.free(planning.planner_worlds);
        gpa.free(planning.plans);
        gpa.free(planning.seeds);
        gpa.free(planning.seeded);
        gpa.free(planning.teaches);
        gpa.free(planning.takes_best);
        gpa.free(planning.choice_bonuses);
        gpa.free(planning.plan_advantages);
        gpa.free(planning.advantages);
        gpa.free(planning.advantages_sorted);
        gpa.free(planning.candidate_knots);
        gpa.free(planning.candidate_scores);
        gpa.free(planning.copy_sources);
        gpa.free(planning.candidate_weights);
    }

    /// Where in its block a planner's BASELINE is (`robot.PlanningOptions.baseline_candidate`): right after its warm
    /// start, a plan of zeros - the policy itself around the policy, the servo as whole actions. Every lookahead runs
    /// it, so a plan's advantage over it is measured in the same physics (`judgePlans`).
    pub const baseline_candidate: usize = 1;

    /// Whether a lookahead has its baseline among its candidates: asked for (`robot.PlanningOptions`), in a block
    /// of two at least.
    pub fn runsBaselineCandidate(planning: Planning) bool {
        const has_room: bool = planning.options.candidates_per_planner > baseline_candidate;
        return has_room and planning.options.baseline_candidate;
    }

    /// THE SPREAD OF ROUND `round_number`'s DRAWS, as a share of the first round's (`robot.PlanningOptions.rounds`):
    /// the round spread share to the power of the round's number - 1 for the first round (0), s for the second, s^2
    /// for the third.
    pub fn roundSpreadShare(planning: Planning, round_number: u32) f32 {
        var share: f32 = 1;
        var rounds_before: u32 = 0;
        while (rounds_before < round_number) : (rounds_before += 1) {
            share *= planning.options.round_spread_share;
        }
        return share;
    }

    /// PLANNER `planner_index`'s CANDIDATES WEIGHED (`candidateWeights`) at the planning's temperature: its block of
    /// scores into `candidate_weights` - or, for a planner that takes its best candidate whole (`takes_best`), all of
    /// the weight on that one (`bestAlone`). False when none of its scores is finite.
    fn weighBlock(planning: *Planning, planner_index: usize) bool {
        const first_candidate: usize = planning.firstCandidateOf(planner_index);
        const candidates_per_planner: u32 = planning.options.candidates_per_planner;
        const block_scores: []const f32 = planning.candidate_scores[first_candidate..][0..candidates_per_planner];
        if (planning.takes_best[planner_index]) {
            const block_bonuses: []const f32 = planning.choice_bonuses[first_candidate..][0..candidates_per_planner];
            return bestAlone(block_scores, block_bonuses, planning.candidate_weights);
        }
        return candidateWeights(block_scores, planning.options.temperature, planning.candidate_weights);
    }

    /// PLANNER `planner_index`'s NEW PLAN, ITS CANDIDATES' WEIGHTED MEAN (`candidateWeights`): each number of the plan
    /// the sum over its block of the candidates' numbers, each times its weight. A block with no finite score keeps
    /// its warm start, the block's first: its lookahead said nothing of the others.
    pub fn meanPlan(planning: *Planning, planner_index: usize) void {
        const first_candidate: usize = planning.firstCandidateOf(planner_index);
        const plan: []f32 = planning.planOf(planner_index);
        if (!planning.weighBlock(planner_index)) {
            @memcpy(plan, planning.candidateKnots(first_candidate));
            return;
        }
        @memset(plan, 0);
        for (planning.candidate_weights, 0..) |weight, in_block| {
            const knots: []const f32 = planning.candidateKnots(first_candidate + in_block);
            for (plan, knots) |*number, knot_number| {
                number.* += weight * knot_number;
            }
        }
    }

    /// PLANNER `planner_index`'s CANDIDATES' WEIGHTED MEAN SCORE (`candidateWeights`): the sum of the finite scores of
    /// its block, each times its weight - what its mean plan (`meanPlan`) is read to earn, to first order in the
    /// draws. Null when none of its scores is finite.
    pub fn meanScore(planning: *Planning, planner_index: usize) ?f32 {
        if (!planning.weighBlock(planner_index)) {
            return null;
        }
        const first_candidate: usize = planning.firstCandidateOf(planner_index);
        const candidates_per_planner: u32 = planning.options.candidates_per_planner;
        const block_scores: []const f32 = planning.candidate_scores[first_candidate..][0..candidates_per_planner];
        var mean_score: f32 = 0;
        for (block_scores, planning.candidate_weights) |score, weight| {
            if (!isFinite(score)) {
                continue;
            }
            mean_score += weight * score;
        }
        return mean_score;
    }

    /// WHICH NEW PLANS TEACH (`robot.PlanningOptions.teach_share`), after a replan's choice - `teaches`, a planner
    /// each. Each plan's ADVANTAGE - its candidates' weighted mean score (`meanScore`), the score the mean plan is
    /// read to earn, less its baseline's (`baseline_candidate`): the policy's own candidate around the policy, the
    /// servo's as whole actions, the same physics from the same state - goes into the window of the last
    /// `teach_window`; then a plan teaches when it beats its baseline (an advantage above 0) and its advantage is at
    /// least the threshold, the lowest of the window's top share. Where the baseline is its block's best the mean
    /// falls below it: the plan does not teach. A score that is not a number teaches nothing and is not kept. Around
    /// the policy a plan that teaches teaches the flow (teacher 2); as whole actions it is followed, and its records
    /// labelled (`Sim.endReplan`) - every plan that beats the servo, the share 1. Without a baseline every plan
    /// teaches, its stretch judged by how it ended alone (robot_track_resident's `FlowExamples`).
    ///
    ///     window (sorted)  -0.2  0.0  0.1  0.3  0.4  0.6  0.9  1.2  1.5  2.0        teach_share 0.4
    ///     threshold        the lowest of the top 4: 0.9 - a plan teaches at 0.9 or more
    pub fn judgePlans(planning: *Planning) void {
        const planner_count: usize = planning.planner_count;
        const teaches: []bool = planning.teaches[0..planner_count];
        if (!planning.runsBaselineCandidate()) {
            @memset(teaches, true);
            return;
        }
        // 1  Each plan's advantage, and the finite ones into the window.
        const plan_advantages: []f32 = planning.plan_advantages[0..planner_count];
        const window_size: u32 = @intCast(planning.advantages.len);
        for (plan_advantages, 0..) |*plan_advantage, planner_index| {
            const first_candidate: usize = planning.firstCandidateOf(planner_index);
            const baseline_score: f32 = planning.candidate_scores[first_candidate + baseline_candidate];
            const mean_score: f32 = planning.meanScore(planner_index) orelse nan(f32);
            plan_advantage.* = mean_score - baseline_score;
            if (!isFinite(plan_advantage.*)) {
                continue;
            }
            planning.judged_plans += 1;
            planning.advantage_sum += plan_advantage.*;
            planning.advantages[planning.advantage_next] = plan_advantage.*;
            planning.advantage_next = (planning.advantage_next + 1) % window_size;
            planning.advantage_count = @min(planning.advantage_count + 1, window_size);
        }
        // 2  The threshold: the window sorted, the lowest of its top share.
        const held: usize = planning.advantage_count;
        if (held == 0) {
            @memset(teaches, false);
            return;
        }
        const sorted: []f32 = planning.advantages_sorted[0..held];
        @memcpy(sorted, planning.advantages[0..held]);
        sortSlice(f32, sorted, {}, std.sort.asc(f32));
        // As whole actions every plan that beats the servo teaches: a label needs no ranking, only to be no worse
        // than the servo. The share ranks the flow's examples, around the policy.
        const share: f32 = if (planning.form == .whole_actions) 1.0 else planning.options.teach_share;
        const threshold: f32 = sorted[topShareStart(held, share)];
        // 3  A plan teaches when it beats its baseline and is in the top share.
        for (teaches, plan_advantages) |*plan_teaches, plan_advantage| {
            const beats_baseline: bool = isFinite(plan_advantage) and plan_advantage > 0;
            plan_teaches.* = beats_baseline and plan_advantage >= threshold;
            planning.teaching_plans += @intFromBool(plan_teaches.*);
        }
    }

    /// Whether the planner in world `world` has a plan that teaches the flow now (`judgePlans`): false for a world
    /// that is no planner.
    pub fn planTeaches(planning: Planning, world: u32) bool {
        for (planning.planners(), planning.teaches[0..planning.planner_count]) |planner_world, plan_teaches| {
            if (planner_world == world) {
                return plan_teaches;
            }
        }
        return false;
    }

    /// The planners now: the first `planner_count` of `planner_worlds`, each with the block of its place.
    pub fn planners(planning: Planning) []u32 {
        return planning.planner_worlds[0..planning.planner_count];
    }

    /// How many candidates a replan runs: the planners' blocks, the batch's first worlds.
    pub fn candidateCount(planning: Planning) u32 {
        return planning.planner_count * planning.options.candidates_per_planner;
    }

    /// How many worlds are the candidates', a block for each planner `init` was given: the batch's first, whether a
    /// replan runs them or not - the characters come after them all.
    pub fn candidateCapacity(planning: Planning) u32 {
        const blocks: u32 = @intCast(planning.planner_worlds.len);
        return blocks * planning.options.candidates_per_planner;
    }

    /// THE PLANNERS REPLACED by `new_planners` (characters' worlds, at most a block each), from the next replan on.
    /// A planner that stays keeps its plan, moved to its new place; a new one starts from the policy itself - a plan
    /// of zero offsets, so the plans must be around the policy (`planAroundPolicy`). The copy table follows: each
    /// planner's block of candidates its copies, the blocks after them none. The worlds that planned and no longer do
    /// are written to `out_dropped`, their count returned: their following is the caller's to end
    /// (`Sim.setPlanFollowing`, `.none`). `scratch` is the room of every plan (`plans.len` numbers).
    pub fn replacePlanners(
        planning: *Planning,
        new_planners: []const u32,
        scratch: []f32,
        out_dropped: []u32,
    ) u32 {
        const around_policy: bool = planning.form == .offsets_around_policy;
        assertf(around_policy, @src(), "a new planner starts from the policy: plans around it", .{});
        const room: usize = planning.planner_worlds.len;
        assertf(new_planners.len >= 1 and new_planners.len <= room, @src(), "{d} planners in {d} blocks", .{
            new_planners.len,
            room,
        });
        const scratch_is_every_plan: bool = scratch.len == planning.plans.len;
        assertf(scratch_is_every_plan, @src(), "scratch of {d} for {d}", .{ scratch.len, planning.plans.len });
        const first_character: u32 = planning.candidateCapacity();
        for (new_planners) |planner_world| {
            assertf(planner_world >= first_character, @src(), "planner {d}: candidates take the first {d}", .{
                planner_world,
                first_character,
            });
        }
        const plan_numbers: usize = planning.plan_numbers;
        const old_planners: []const u32 = planning.planners();
        // The new plans, place by place: a staying planner's own, moved; zero for a new one.
        @memset(scratch, 0);
        for (new_planners, 0..) |planner_world, new_place| {
            const old_place: ?usize = indexOfScalar(u32, old_planners, planner_world);
            if (old_place) |place| {
                @memcpy(scratch[new_place * plan_numbers ..][0..plan_numbers], planning.planOf(place));
            }
        }
        // The worlds that planned and are not among the new.
        var dropped_count: u32 = 0;
        for (old_planners) |planner_world| {
            const stays: bool = indexOfScalar(u32, new_planners, planner_world) != null;
            if (stays) {
                continue;
            }
            out_dropped[dropped_count] = planner_world;
            dropped_count += 1;
        }
        @memcpy(planning.plans, scratch);
        @memcpy(planning.planner_worlds[0..new_planners.len], new_planners);
        planning.planner_count = @intCast(new_planners.len);
        // The copy table: each planner's block its copies, the rest none.
        @memset(planning.copy_sources, null);
        const candidates_per_planner: u32 = planning.options.candidates_per_planner;
        for (new_planners, 0..) |planner_world, place| {
            const first_candidate: usize = place * candidates_per_planner;
            @memset(planning.copy_sources[first_candidate..][0..candidates_per_planner], planner_world);
        }
        return dropped_count;
    }

    /// The first of planner `planner_index`'s candidates: its warm start.
    pub fn firstCandidateOf(planning: Planning, planner_index: usize) usize {
        return planner_index * planning.options.candidates_per_planner;
    }

    /// Planner `planner_index`'s plan, its knots.
    pub fn planOf(planning: Planning, planner_index: usize) []f32 {
        return planning.plans[planner_index * planning.plan_numbers ..][0..planning.plan_numbers];
    }

    /// Planner `planner_index`'s seed for the next replan (`seeds`).
    pub fn seedOf(planning: Planning, planner_index: usize) []f32 {
        return planning.seeds[planner_index * planning.plan_numbers ..][0..planning.plan_numbers];
    }

    /// Candidate `candidate`'s plan, its knots - the front of its block (`candidate_knots`).
    pub fn candidateKnots(planning: Planning, candidate: usize) []f32 {
        return planning.candidate_knots[candidate * planning.knot_stride ..][0..planning.plan_numbers];
    }
};

/// HOW A TRAINER's DECISIONS ON THE DEVICE EXPLORE (`Sim.actTrainerOnDevice`): SuperTrack's exploration - the spread of
/// the noise added to every choice - and, for a learner with a flow actor, the scale of the flow's drifting noise
/// (`Resident.flowNoiseAt`). Both come from the acting's one noise scale as the CPU's `act` takes it (`ofScale`); 0 is
/// the policy alone, judged.
pub const ActingNoise = struct {
    exploration_spread: f32,
    flow_scale: f32,

    /// The noise of an acting at `noise_scale` (1 while training) for a learner of exploration `sigma`.
    pub fn ofScale(noise_scale: f32, sigma: f32) ActingNoise {
        const noise: ActingNoise = .{ .exploration_spread = noise_scale * sigma, .flow_scale = noise_scale };
        return noise;
    }
};

/// A placement from the four numbers a world's placement arrays hold - turn z, turn w, offset x, offset y
/// (`robotgpu.placementNumbers`) - read back.
fn placementOfVector(numbers: Vec) robot.ReferencePlacement {
    const written: [robot.ReferencePlacement.numbers]f32 = .{ numbers[0], numbers[1], numbers[2], numbers[3] };
    const placement: robot.ReferencePlacement = .ofNumbers(written);
    return placement;
}

/// WHERE A PLANNER's WORLD STANDS AS ITS WAYS ARE CHOSEN, read back at a replan (`Sim.readWayStands`): its body as the
/// choice reads one (`track.WayBody`); its home's clip and clock, and - while it follows a way - the way's; whether
/// its reference is in a blend, where no way can begin (`robotgpu.beginWorldWay` refuses one, as the fleet's
/// `canBeginWay` does); whether it is in an aftermath, its reference lost and its return under way; and which return
/// that is - its episode's number and its decisions since the loss: a world in another episode, or whose decisions
/// since its loss went back, has begun another return (`PlannerWays.Commitment`).
pub const WayStand = struct {
    body: track.WayBody,
    home: track.ClipClock,
    way_under_way: ?track.ClipClock,
    is_blending: bool,
    in_aftermath: bool,
    episode: u32 = 0,
    decisions_since_loss: u32 = 0,
    /// The decisions its episode has run (`episode_steps`): how far back the body's own past goes - a pose recorded
    /// further back was another episode's.
    episode_decisions: u32 = 0,

    /// Whether the planner chooses a way at this replan: it is coming back - in an aftermath, or already on a way -
    /// and its reference can take one.
    pub fn choosesWay(stand: WayStand) bool {
        const is_coming_back: bool = stand.in_aftermath or stand.way_under_way != null;
        return is_coming_back and !stand.is_blending;
    }
};

/// THE WAYS BACK A RETURN's PLANNERS CHOOSE AMONG: each candidate of such a planner a noise, and each noise a
/// way - its code read along four fixed directions (`track.WayCode`, `track.WayCodeDirections`) chooses the way's
/// side, kind, first frame and speed from the run's own clips (`track.codedWaysFor`). A replan with ways, beside the
/// planning's own steps (`Sim.actTrainerOnDevice`):
///
///     before the copy     where every character stands, read back at once; which planners choose ways - those
///                         coming back (`WayStand.choosesWay`) - and which characters are committed to a way chosen
///                         before, in the same return (`Commitment`) (`Sim.prepareWays`)
///     after the draws     each candidate of a planner that chooses a way given one, in the order of the planner's
///                         replans (`track.WayReplans`): at its first choice the rule's way, then codes drawn wide;
///                         once committed the way under way kept, the rule's way where the rule would leave it, the
///                         way varied, codes drawn wide. Each code is held in every knot of its candidate's plan, so
///                         the whole plan reads it; the candidates' ways begun in their worlds, which are observed
///                         again, so their first decision reads the way (`Sim.orderCandidateWays`)
///     the lookahead       as every lookahead: each candidate's score its reward along its way, the cost of a loss,
///                         and the return's potential from its gap to home at its start and its end
///     after the choice    each such planner's plan its chosen candidate's whole (`Planning.takes_best`) - its best,
///                         the candidates that keep a way under way chosen with the switch's margin as a bonus
///                         (`bestWithBonuses`) - followed at every decision, its way begun in the planner's own
///                         world, which is observed again: the planner lives the very candidate that was scored; the
///                         chosen way its commitment; every candidate's record scored (`Sim.orderChosenWays`)
///     the rest            every other character coming back - the ruled half's returns, and the planned half's
///                         that found no planner (`robot.ReturnGroup`) - given the rule's way (`Sim.orderRuledWays`)
///
/// The baseline and the seed keep the reference as it plays and hold no code: the baseline measures the policy itself
/// on the way under way. A way is chosen in a replan's one round: its candidates are not refined about a mean.
///
/// THE STUCK RETURN. Where the planners are chosen again at every replan (`Sim.choosePlanners`), each return's progress
/// is followed (`noteProgress`): one whose potential still rises keeps a planner past its first moments, and one whose
/// potential has not risen for `track.WayReplans.stuck_seconds` gives it up to the others.
///
/// Memory: every slice and the menu, the directions and the scratches from the `gpa` given to `init`, freed by
/// `deinit`.
pub const PlannerWays = struct {
    /// The fleet whose clips the device's worlds play - the run's - read for its clips, its task and its bodies, and
    /// told each rise a character is given (`track.Fleet.noteRiseOf`).
    fleet: *track.Fleet,
    /// The first character's world: the characters' worlds come after every candidate's
    /// (`Planning.candidateCapacity`), and the fleet's books are a character's.
    first_character_world: u32,
    /// The first of the run's clips that is a live get-up's slot (`lab.LiveGetUps`): a rise on one is a live one
    /// (`riseOriginOf`). Past every clip where the run keeps none; the trainer sets it once its slots are placed.
    first_slot_clip: usize = maxInt(usize),
    /// The ways offered, and how a code is read as one.
    menu: track.WayMenu,
    coded: track.CodedWays,
    directions: track.WayCodeDirections,
    /// Per planner slot - the planning's room: where its world stands at this replan, whether it chooses a way, and
    /// its block's first candidate that a code is drawn for.
    stands: []WayStand,
    chooses_way: []bool,
    first_coded: []u32,
    /// Per candidate - the planning's capacity: its code, what its reference was asked, and its record
    /// (`track.WayRecord`) - kept beside its lookahead's records in the candidates' ring, where a run keeps one.
    codes: []track.WayCode,
    ways: []track.RuledWay,
    records: []track.WayRecord,
    /// Per world: where it stands at the replan - every character's, read at once (`Sim.prepareWays`); the way it is
    /// committed to - its planner's or the rule's - in the return it was chosen in; how far its return has come. And a
    /// list of worlds, the scratch its stands are read for.
    character_stands: []WayStand,
    commitments: []?Commitment,
    progress: []ReturnProgress,
    character_worlds: []u32,
    /// The orders of one step of a replan, at most one a world.
    orders: []robotgpu.WorldWayOrder,
    /// How the planners replan (`track.WayReplans`), and its margins in the scores' own units: the bonus of the
    /// candidates that keep a way under way, and the rise of a return's potential that counts as progress - both
    /// so many decisions of the best reward (`robot.ReturnPotential.reward_per_decision`).
    replans: track.WayReplans,
    switch_margin: f32,
    stuck_rise: f32,
    /// Home's reference where its clock stands, for the choice; and the two references a way's promise is read with
    /// (`track.wayPromiseFor`), apart from the choice's home.
    home_scratch: track.ReferenceScratch,
    promise_way_scratch: track.ReferenceScratch,
    promise_home_scratch: track.ReferenceScratch,
    /// THE WAYS THE PLANNERS TOOK since the run's start, and THE WAYS THE RULE GAVE the returns no planner had
    /// (`Sim.orderRuledWays`) - each counted when it asked something: a way begun, or home.
    taken: Taken = .{},
    ruled_taken: Taken = .{},

    /// THE WAYS THE PLANNERS TOOK: by what their chosen candidate's reference was asked; by where that candidate's
    /// way came from (`track.WayOrigin`); and, of the replans of planners committed to a way, how many there were
    /// and how many left the way for another.
    pub const Taken = struct {
        rise: u64 = 0,
        walk: u64 = 0,
        run: u64 = 0,
        home: u64 = 0,
        kept: u64 = 0,
        /// THE RISES BY THEIR EPISODE's KIND OF START (`robot.StartKind`), and of each kind's those by one of the
        /// flow's get-ups (`track.isFlowRise`). A fallen start lies as the actor lay in the take; an ordinary or a
        /// drifted one lies as the physics left it after a push. Where the rule rises by the better of the motion's
        /// get-up and the flow's (`track.RiseSource.both`), the flow's share of one kind's rises says how often a lie
        /// of that kind is nearer a get-up the flow made than the motion's own: the gap between the actor's lies and
        /// the physics', read by the rule itself.
        rises_by_start: [robot.StartKind.count]StartRises = @splat(.{}),
        origins: [track.WayOrigin.count]u64 = @splat(0),
        committed_replans: u64 = 0,
        switches: u64 = 0,

        /// The rises of one kind of start, and of them those by one of the flow's get-ups.
        pub const StartRises = struct {
            all: u64 = 0,
            by_flow: u64 = 0,
        };

        /// One more of what `asked` asked, from `origin`, in an episode begun as `start_kind`: a rise counted by its
        /// kind of start, and as the flow's where it rises by one of `menu`'s flow get-ups.
        fn count(
            taken: *Taken,
            menu: *const track.WayMenu,
            asked: track.RuledWay,
            origin: track.WayOrigin,
            start_kind: robot.StartKind,
        ) void {
            taken.origins[@backingInt(origin)] += 1;
            switch (asked) {
                .keep => taken.kept += 1,
                .home => taken.home += 1,
                .begin => |begun| switch (begun.kind) {
                    .rise => {
                        const start_rises: *StartRises = &taken.rises_by_start[@backingInt(start_kind)];
                        taken.rise += 1;
                        start_rises.all += 1;
                        start_rises.by_flow += @intFromBool(track.isFlowRise(menu, asked));
                    },
                    .walk => taken.walk += 1,
                    .run => taken.run += 1,
                    .home => taken.home += 1,
                },
            }
        }

        /// The rises begun as `start_kind`, and of them those by the flow's get-ups.
        pub fn risesOf(taken: Taken, start_kind: robot.StartKind) StartRises {
            return taken.rises_by_start[@backingInt(start_kind)];
        }

        /// The ways taken from `origin`.
        pub fn from(taken: Taken, origin: track.WayOrigin) u64 {
            return taken.origins[@backingInt(origin)];
        }
    };

    /// THE WAY A PLANNER's WORLD IS COMMITTED TO, as a replan chose it (`Sim.orderChosenWays`): the kind its chosen
    /// candidate's reference was asked - home among them - and the side of the clip it plays, the code that chose it,
    /// and the return it was chosen in, the world's episode and its decisions since the loss then. A commitment
    /// outlives neither its return nor its way: a world in another episode, or whose decisions since its loss went
    /// back, has begun another return, and a world committed to a way that is on none has lost it - each chooses
    /// afresh (`commitmentOf`).
    pub const Commitment = struct {
        kind: track.WayKind,
        side: usize,
        code: track.WayCode,
        episode: u32,
        decisions_since_loss: u32,
        /// Whether the way is a live get-up's rise (`track.RiseOrigin.live`): its world is then no planner's
        /// (`isOnLiveRise`).
        is_live_rise: bool = false,

        /// The kind of way the world follows, as the rule reads one (`track.ruledWayFor`): null at home.
        fn wayUnderWay(commitment: Commitment) ?track.WayKind {
            return if (commitment.kind == .home) null else commitment.kind;
        }

        /// Whether `asked` keeps the commitment: the reference left as it plays, home again for a world committed to
        /// home, or a way begun of the same kind and on the same side - the way under way varied, not left.
        fn isKeptBy(
            commitment: Commitment,
            menu: *const track.WayMenu,
            asked: track.RuledWay,
        ) bool {
            return switch (asked) {
                .keep => true,
                .home => commitment.kind == .home,
                .begin => |begun| begun.kind == commitment.kind and
                    menu.sideOf(begun.kind, begun.way.clip) == commitment.side,
            };
        }
    };

    /// HOW FAR A WORLD's RETURN HAS COME (`PlannerWays.noteProgress`): the return it follows - its episode and its
    /// decisions since the loss when last noted - the highest potential it has reached, and the decision since the
    /// loss at which the potential last rose by the rise that counts.
    pub const ReturnProgress = struct {
        is_noted: bool = false,
        episode: u32 = 0,
        decisions_since_loss: u32 = 0,
        best_potential: f32 = 0,
        rose_at: u32 = 0,

        /// THE RETURN NOTED AGAIN - in episode `episode`, `decisions_since_loss` decisions after its loss, at
        /// `potential` - and the decisions since its potential last rose by `rise` above its best: none for a return
        /// noted for the first time, or another return than the one followed (another episode, or fewer decisions
        /// since the loss than at the last note).
        ///
        ///     decisions since the loss   0      10     20     30     40      rise 3
        ///     potential                  -60    -50    -48    -49    -40
        ///     best, risen at             -60,0  -50,10 -50,10 -50,10 -40,40
        ///     decisions without a rise   0      0      10     20     0
        pub fn note(
            progress: *ReturnProgress,
            episode: u32,
            decisions_since_loss: u32,
            potential: f32,
            rise: f32,
        ) u32 {
            const is_another_return: bool = !progress.is_noted or episode != progress.episode or
                decisions_since_loss < progress.decisions_since_loss;
            if (is_another_return) {
                progress.* = .{
                    .is_noted = true,
                    .episode = episode,
                    .decisions_since_loss = decisions_since_loss,
                    .best_potential = potential,
                    .rose_at = decisions_since_loss,
                };
                return 0;
            }
            progress.decisions_since_loss = decisions_since_loss;
            if (potential >= progress.best_potential + rise) {
                progress.best_potential = potential;
                progress.rose_at = decisions_since_loss;
            }
            return decisions_since_loss - progress.rose_at;
        }
    };

    /// The ways of `planning`'s planners, over `world_count` worlds, offered from `fleet`'s clips that `way_clips`
    /// names (`track.wayMenu`, at `rule` - the ways' rule, which also rises the returns no planner takes - and the
    /// returns' probe's lying share), each code read along `directions` - which the ways take and free - and
    /// replanned as `replans` says. The directions must be as wide as the simulator's action.
    pub fn init(
        gpa: Allocator,
        fleet: *track.Fleet,
        way_clips: track.WayClips,
        directions: track.WayCodeDirections,
        planning: *const Planning,
        world_count: u32,
        replans: track.WayReplans,
        rule: track.WayRule,
    ) !PlannerWays {
        assertf(directions.width == planning.action_count, @src(), "a code of {d} numbers for an action of {d}", .{
            directions.width,
            planning.action_count,
        });
        const probe: track.ReturnProbe = .{};
        var menu: track.WayMenu = try track.wayMenu(gpa, fleet, way_clips, rule, probe.lying_share);
        errdefer menu.deinit(gpa);
        const room: usize = planning.planner_worlds.len;
        const capacity: usize = planning.candidateCapacity();
        const stands: []WayStand = try gpa.alloc(WayStand, room);
        errdefer gpa.free(stands);
        const chooses_way: []bool = try gpa.alloc(bool, room);
        errdefer gpa.free(chooses_way);
        @memset(chooses_way, false);
        const first_coded: []u32 = try gpa.alloc(u32, room);
        errdefer gpa.free(first_coded);
        const codes: []track.WayCode = try gpa.alloc(track.WayCode, capacity);
        errdefer gpa.free(codes);
        @memset(codes, .{});
        const ways: []track.RuledWay = try gpa.alloc(track.RuledWay, capacity);
        errdefer gpa.free(ways);
        @memset(ways, .keep);
        const records: []track.WayRecord = try gpa.alloc(track.WayRecord, capacity);
        errdefer gpa.free(records);
        @memset(records, .{});
        const character_stands: []WayStand = try gpa.alloc(WayStand, world_count);
        errdefer gpa.free(character_stands);
        const commitments: []?Commitment = try gpa.alloc(?Commitment, world_count);
        errdefer gpa.free(commitments);
        @memset(commitments, null);
        const progress: []ReturnProgress = try gpa.alloc(ReturnProgress, world_count);
        errdefer gpa.free(progress);
        @memset(progress, .{});
        const character_worlds: []u32 = try gpa.alloc(u32, world_count);
        errdefer gpa.free(character_worlds);
        const orders: []robotgpu.WorldWayOrder = try gpa.alloc(robotgpu.WorldWayOrder, world_count);
        errdefer gpa.free(orders);
        var home_scratch: track.ReferenceScratch = try .init(gpa, fleet.m);
        errdefer home_scratch.deinit(gpa);
        var promise_way_scratch: track.ReferenceScratch = try .init(gpa, fleet.m);
        errdefer promise_way_scratch.deinit(gpa);
        var promise_home_scratch: track.ReferenceScratch = try .init(gpa, fleet.m);
        errdefer promise_home_scratch.deinit(gpa);
        // The margins in the scores' units: decisions of the best reward, as the plans' potential counts it.
        const reward_per_decision: f32 = planning.options.return_potential.reward_per_decision;
        const planner_ways: PlannerWays = .{
            .fleet = fleet,
            .first_character_world = planning.candidateCapacity(),
            .menu = menu,
            .coded = .{},
            .directions = directions,
            .stands = stands,
            .chooses_way = chooses_way,
            .first_coded = first_coded,
            .codes = codes,
            .ways = ways,
            .records = records,
            .character_stands = character_stands,
            .commitments = commitments,
            .progress = progress,
            .character_worlds = character_worlds,
            .orders = orders,
            .replans = replans,
            .switch_margin = replans.switch_margin_decisions * reward_per_decision,
            .stuck_rise = replans.stuck_rise_decisions * reward_per_decision,
            .home_scratch = home_scratch,
            .promise_way_scratch = promise_way_scratch,
            .promise_home_scratch = promise_home_scratch,
        };
        return planner_ways;
    }

    pub fn deinit(ways: *PlannerWays, gpa: Allocator) void {
        ways.menu.deinit(gpa);
        ways.directions.deinit(gpa);
        gpa.free(ways.stands);
        gpa.free(ways.chooses_way);
        gpa.free(ways.first_coded);
        gpa.free(ways.codes);
        gpa.free(ways.ways);
        gpa.free(ways.records);
        gpa.free(ways.character_stands);
        gpa.free(ways.commitments);
        gpa.free(ways.progress);
        gpa.free(ways.character_worlds);
        gpa.free(ways.orders);
        ways.home_scratch.deinit(gpa);
        ways.promise_way_scratch.deinit(gpa);
        ways.promise_home_scratch.deinit(gpa);
        ways.* = undefined;
    }

    /// WORLD `world`'s COMMITMENT, if it still holds where the world stands as `stand` - in the return it was chosen
    /// in, on a way where it is committed to one; else none (`Commitment`).
    fn commitmentOf(ways: *const PlannerWays, world: u32, stand: WayStand) ?Commitment {
        const commitment: Commitment = ways.commitments[world] orelse return null;
        const same_return: bool = stand.episode == commitment.episode and
            stand.decisions_since_loss >= commitment.decisions_since_loss;
        const on_its_way: bool = commitment.kind == .home or stand.way_under_way != null;
        return if (same_return and on_its_way) commitment else null;
    }

    /// WORLD `world`'s RETURN NOTED AGAIN at a choice of the planners (`Sim.choosePlanners`), in episode `episode` as
    /// `reading` reads it (`ReturnProgress.note`): whether it is still coming nearer home - its potential risen by the
    /// rise that counts within the stuck window. A world in no aftermath is in no return: its progress is forgotten.
    pub fn noteProgress(
        ways: *PlannerWays,
        world: u32,
        episode: u32,
        reading: PlannerReading,
        decision_seconds: f32,
    ) bool {
        const progress: *ReturnProgress = &ways.progress[world];
        if (!reading.in_aftermath) {
            progress.* = .{};
            return false;
        }
        const decisions_without_rise: u32 =
            progress.note(episode, reading.decisions_since_loss, reading.potential, ways.stuck_rise);
        const seconds_without_rise: f32 = _f32(decisions_without_rise) * decision_seconds;
        return seconds_without_rise < ways.replans.stuck_seconds;
    }

    /// The state of the home `stand` comes back to, where its clock stands (`track.Fleet.referenceOfClock`), in the
    /// ways' scratch: valid until the next call.
    fn homeStateOf(ways: *PlannerWays, stand: WayStand) track.State {
        const fleet: *const track.Fleet = ways.fleet;
        const clock: robot.ReferenceClock = stand.home.clock;
        fleet.referenceOfClock(fleet.clips[stand.home.clip], clock, &ways.home_scratch);
        return ways.home_scratch.state;
    }

    /// THE ORDER THAT CARRIES OUT `asked` in world `world`, which stands as `stand`: a way begun; home, where the world
    /// is on a way; nothing, to keep what it plays - or home where it is no way's.
    fn orderOf(
        world: u32,
        stand: WayStand,
        asked: track.RuledWay,
    ) ?robotgpu.WorldWayOrder {
        switch (asked) {
            .keep => return null,
            .home => {
                if (stand.way_under_way == null) {
                    return null;
                }
                return .{ .world = world, .order = .return_home };
            },
            .begin => |begun| return .{ .world = world, .order = .{ .begin_way = begun.way } },
        }
    }

    /// CANDIDATE `candidate`'s PLAN MADE TO READ `code` (`track.WayCodeDirections.hold`), every knot of it: the code
    /// held at the scale a first round's noise on the joints' offsets is drawn at - a code is a standard normal of that
    /// noise - and each offset then kept within its reach, as a drawn plan's are (`drawPlan`).
    fn holdInKnots(
        ways: *const PlannerWays,
        planning: *Planning,
        candidate: usize,
        code: track.WayCode,
    ) void {
        const drawing: PlanDrawing = planning.options.drawing;
        const offset_noise: f32 = drawing.offset_noise_spreads * planning.exploration_spread;
        const offset_reach: f32 = drawing.offset_reach_radians / planning.action_scale;
        var scaled_numbers: [track.WayCode.number_count]f32 = code.numbers();
        for (&scaled_numbers) |*number| {
            number.* *= offset_noise;
        }
        const scaled_code: track.WayCode = .ofNumbers(scaled_numbers);
        const action_count: u32 = planning.action_count;
        const knots: []f32 = planning.candidateKnots(candidate);
        for (0..planning.knot_count) |knot| {
            const knot_numbers: []f32 = knots[knot * action_count ..][0..action_count];
            ways.directions.hold(scaled_code, knot_numbers);
            for (knot_numbers[0..planning.offset_count]) |*offset| {
                offset.* = clamp(offset.*, -offset_reach, offset_reach);
            }
        }
    }

    /// WHERE THE CLIP OF `asked`, A RISE BEGUN, CAME FROM (`track.RiseOrigin`): a slot of the live get-ups, one of the
    /// flow's get-ups baked as ways (`track.isFlowRise`), a kept rise made a way (`track.isKeptRise`), or motion
    /// capture - the motion's get-up, the database's takes.
    fn riseOriginOf(ways: *const PlannerWays, asked: track.RuledWay) track.RiseOrigin {
        const rise_clip: usize = asked.begin.way.clip;
        if (rise_clip >= ways.first_slot_clip) {
            return .live;
        }
        if (track.isFlowRise(&ways.menu, asked)) {
            return .flow;
        }
        if (track.isKeptRise(&ways.menu, asked)) {
            return .kept;
        }
        return .mocap;
    }

    /// WORLD `world`'s COMMITMENT once its replan chose `asked`, read with `code`, where it stands as `stand`
    /// (`Commitment`): a way begun, or home, committed to from here - in this return; a reference kept leaves the
    /// commitment, if there is one, as it was. A rise begun is told to the fleet's books of the character, by where
    /// its clip came from (`track.Fleet.noteRiseOf`, `riseOriginOf`): what each kind of rise brings back is read from
    /// them.
    fn commit(
        ways: *PlannerWays,
        world: u32,
        stand: WayStand,
        asked: track.RuledWay,
        code: track.WayCode,
    ) void {
        const kind: track.WayKind = switch (asked) {
            .keep => return,
            .home => .home,
            .begin => |begun| begun.kind,
        };
        const side: usize = switch (asked) {
            .begin => |begun| ways.menu.sideOf(begun.kind, begun.way.clip) orelse 0,
            .keep, .home => 0,
        };
        const rise_origin: ?track.RiseOrigin = if (kind == .rise) ways.riseOriginOf(asked) else null;
        ways.commitments[world] = .{
            .kind = kind,
            .side = side,
            .code = code,
            .episode = stand.episode,
            .decisions_since_loss = stand.decisions_since_loss,
            .is_live_rise = rise_origin == .live,
        };
        if (rise_origin) |origin| {
            const character: usize = world - ways.first_character_world;
            ways.fleet.noteRiseOf(character, origin);
        }
    }

    /// Whether world `world`, in episode `episode`, is committed to a live get-up's rise (`Commitment.is_live_rise`):
    /// such a world is no planner's (`Sim.choosePlanners`) - its reference was made for where it lay, and what each
    /// kind of rise brings back (`track.RiseCounts`) is the rule's and the live get-ups' to tell apart, not a
    /// planner's choice between them.
    pub fn isOnLiveRise(ways: *const PlannerWays, world: u32, episode: u32) bool {
        const commitment: Commitment = ways.commitments[world] orelse return false;
        return commitment.is_live_rise and commitment.episode == episode;
    }

    /// Whether the body of `stand` is DOWN as the ways' rule reads one (`track.WayRule.down_share`): its head under
    /// that share of its home's head's height, home read where its clock stands - where the rule would rise it.
    pub fn isDown(ways: *PlannerWays, stand: WayStand) bool {
        const fleet: *const track.Fleet = ways.fleet;
        const home_state: track.State = ways.homeStateOf(stand);
        const head: usize = fleet.head orelse fleet.root;
        const home_head_height: f32 = home_state.positions[head][2];
        return stand.body.head_height < ways.menu.rule.down_share * home_head_height;
    }

    /// A LIVE GET-UP's WAY (`lab.LiveGetUps`): world `world`, standing as `stand`, given `way` - a rise from the first
    /// frame of a slot the host has just written, placed on the body - as the rule gives a rise: committed to in this
    /// return, with the code that reads a rise (`track.wayCodeOfAsked`). The rule then keeps it as it plays while the
    /// body is down, and leaves it for a walk or home once the body is up (`Sim.orderRuledWays`), as it does its own
    /// rises. The order that begins it, for `Sim.giveWays`.
    pub fn commitLiveRise(
        ways: *PlannerWays,
        world: u32,
        stand: WayStand,
        way: robot.Way,
    ) robotgpu.WorldWayOrder {
        const asked: track.RuledWay = .{ .begin = .{ .kind = .rise, .way = way } };
        const home_state: track.State = ways.homeStateOf(stand);
        const fleet: *const track.Fleet = ways.fleet;
        const code: track.WayCode = track.wayCodeOfAsked(fleet, stand.body, home_state, &ways.menu, ways.coded, asked);
        ways.commit(world, stand, asked, code);
        const order: robotgpu.WorldWayOrder = .{ .world = world, .order = .{ .begin_way = way } };
        return order;
    }
};

/// A TRAINER's PLANNERS, as its acting takes them (`Sim.actTrainerOnDevice`): their planning, the stream their replans
/// draw from, and the ways back they choose among.
pub const TrainerPlanners = struct {
    planning: *Planning,
    random: Random,
    /// The ways back the returns' planners choose among (`PlannerWays`): null for a run whose planners choose none.
    ways: ?*PlannerWays = null,
};

/// THE POSES OF A FEW WORLDS, RECORDED AS A TRAINER ACTS (`Sim.actTrainerOnDevice`). At each of a call's decisions the
/// coordinates of every world in `worlds` - the first `coordinate_count` numbers of its block of `joint_positions`, the
/// pose the decision's action is taken from - are read back beside the decision's counters, at the same wait: one
/// request a decision, for the worlds from the lowest recorded to the highest (`Span`), each world's pose then copied
/// out of it. They are kept decision after decision in `poses` - [decision][world recorded][coordinate] - and
/// `decisions_recorded` says how many decisions the last call kept: each body's motion through the call, a pose a
/// decision.
///
/// The caller names the worlds before a call - trainer's characters, the same through the call - and reads the poses
/// after it; `poses` must hold the call's decisions for every world named. A body's motion over many calls is the
/// calls' poses one after another: a call's first pose is the state the call before it left. The worlds and the
/// poses are the caller's.
pub const PoseRecording = struct {
    worlds: []const u32 = &.{},
    coordinate_count: u32,
    poses: []f32,
    decisions_recorded: u32 = 0,

    /// The worlds read whole at each decision - from the lowest recorded to the highest - as their first and how many
    /// they are; none where no world is named.
    pub const Span = struct {
        first: u32 = 0,
        count: u32 = 0,
    };

    /// The span of the worlds named.
    pub fn span(recording: *const PoseRecording) Span {
        if (recording.worlds.len == 0) {
            return .{};
        }
        var lowest: u32 = recording.worlds[0];
        var highest: u32 = recording.worlds[0];
        for (recording.worlds[1..]) |world| {
            lowest = @min(lowest, world);
            highest = @max(highest, world);
        }
        const recorded_span: Span = .{ .first = lowest, .count = highest - lowest + 1 };
        return recorded_span;
    }

    /// The pose recorded at decision `decision` of the last call for the `recorded`-th of the worlds named.
    pub fn poseAt(
        recording: *const PoseRecording,
        decision: usize,
        recorded: usize,
    ) []const f32 {
        const coordinate_count: usize = recording.coordinate_count;
        const pose_index: usize = decision * recording.worlds.len + recorded;
        const pose: []const f32 = recording.poses[pose_index * coordinate_count ..][0..coordinate_count];
        return pose;
    }

    /// Decision `decision`'s poses kept from `span_numbers`: the span's blocks of `joint_positions` as read back,
    /// `stride` numbers a world from world `span_first` on.
    fn keep(
        recording: *PoseRecording,
        span_numbers: []const f32,
        span_first: u32,
        stride: u32,
        decision: u32,
    ) void {
        const coordinate_count: usize = recording.coordinate_count;
        const recorded_count: usize = recording.worlds.len;
        for (recording.worlds, 0..) |world, recorded| {
            const block_first: usize = @as(usize, world - span_first) * stride;
            const block_pose: []const f32 = span_numbers[block_first..][0..coordinate_count];
            const pose_index: usize = @as(usize, decision) * recorded_count + recorded;
            @memcpy(recording.poses[pose_index * coordinate_count ..][0..coordinate_count], block_pose);
        }
        recording.decisions_recorded = decision + 1;
    }
};

/// A RUN's CLIPS AS A DEVICE TAKES THEM: for every clip of a fleet, in the fleet's order, the three tables a tracking
/// simulator is made with (`robotgpu.ClipPoses`) and its curriculum's bins as the fleet cuts them. One row a frame:
///
///     poses               the model's coordinates - the clip's pose after its root's leading numbers
///     reference_features  the reference's half of the observation (`Fleet.clipReferenceFeatures`)
///     reference_bodies    the reference's bodies, for the judgement (`Fleet.clipReferenceBodies`)
///
/// Each table holds every clip's rows, clip after clip; `clips` views each clip's part of the three. Made by the
/// fleet's own functions, so a device's references are the CPU fleet's to the bit. A clip's bins are the fleet's
/// (`bins_start`, `binFrames`): a device draws a new episode's start within its clip's bins (`robotgpu.begin_reset`),
/// as the fleet does. Its lying frames are the fleet's too (`Fleet.lying_frames`), a clip's run of them in its view, so
/// a fallen start's draw finds the same lying frame on both. Memory: the tables and the views are allocated from `gpa`
/// by `init` and freed by `deinit`; the views are valid while the tables are.
pub const RunTables = struct {
    poses: []f32,
    reference_features: []f32,
    reference_bodies: []f32,
    /// The fleet's table of lying frames as frames alone, each clip's run of them its `ClipPoses.lying_frames`.
    lying_frames: []u32,
    clips: []robotgpu.ClipPoses,

    pub fn init(gpa: Allocator, fleet: *track.Fleet) !RunTables {
        const model: *const robot.Model = fleet.m;
        const coordinate_count: usize = model.coordinate_count;
        const feature_row: usize = track.localSize(model.body_count);
        const body_row: usize = model.body_count * robot.reference_body_numbers;
        var frame_total: usize = 0;
        for (fleet.clips) |clip| {
            frame_total += clip.frame_count;
        }
        const poses: []f32 = try gpa.alloc(f32, frame_total * coordinate_count);
        errdefer gpa.free(poses);
        const reference_features: []f32 = try gpa.alloc(f32, frame_total * feature_row);
        errdefer gpa.free(reference_features);
        const reference_bodies: []f32 = try gpa.alloc(f32, frame_total * body_row);
        errdefer gpa.free(reference_bodies);
        // The lying frames in the fleet's order, which is clip order: each clip's are a run of the table.
        const lying_frames: []u32 = try gpa.alloc(u32, fleet.lying_frames.len);
        errdefer gpa.free(lying_frames);
        for (fleet.lying_frames, lying_frames) |lying, *frame| {
            frame.* = lying.frame;
        }
        const clips: []robotgpu.ClipPoses = try gpa.alloc(robotgpu.ClipPoses, fleet.clips.len);
        errdefer gpa.free(clips);
        var lying_first: usize = 0;
        // The fleet's functions fill the reference tables on scratch that lives for this call alone.
        var scratch_data: robot.Data = try .init(gpa, model);
        defer scratch_data.deinit();
        var scratch_state: track.State = try .init(gpa, model.body_count);
        defer scratch_state.deinit(gpa);
        const has_curriculum: bool = fleet.bins_start.len > 0;
        var first_frame: usize = 0;
        for (fleet.clips, clips, 0..) |clip, *clip_poses, clip_index| {
            const frame_count: usize = clip.frame_count;
            // The model's coordinates follow the clip's root numbers, which the model does not hold.
            const root_numbers: usize = clip.nq - coordinate_count;
            const poses_first: usize = first_frame * coordinate_count;
            const clip_poses_rows: []f32 = poses[poses_first..][0 .. frame_count * coordinate_count];
            for (0..frame_count) |frame| {
                const pose_row: []f32 = clip_poses_rows[frame * coordinate_count ..][0..coordinate_count];
                @memcpy(pose_row, clip.pose(frame)[root_numbers..]);
            }
            const features_first: usize = first_frame * feature_row;
            const clip_features: []f32 = reference_features[features_first..][0 .. frame_count * feature_row];
            fleet.clipReferenceFeatures(clip, &scratch_data, &scratch_state, clip_features);
            const bodies_first: usize = first_frame * body_row;
            const clip_bodies: []f32 = reference_bodies[bodies_first..][0 .. frame_count * body_row];
            fleet.clipReferenceBodies(clip, &scratch_data, &scratch_state, clip_bodies);
            const bin_count: usize = if (has_curriculum)
                fleet.bins_start[clip_index + 1] - fleet.bins_start[clip_index]
            else
                0;
            const bin_frames: usize = if (has_curriculum) track.binFrames(clip, fleet.options.curriculum) else 0;
            // This clip's run of the lying frames: the entries from `lying_first` whose clip is this one.
            var lying_end: usize = lying_first;
            while (lying_end < fleet.lying_frames.len and fleet.lying_frames[lying_end].clip == clip_index) {
                lying_end += 1;
            }
            clip_poses.* = .{
                .poses = clip_poses_rows,
                .frame_count = @intCast(frame_count),
                .frame_time = clip.frame_time,
                .curriculum_bins = @intCast(bin_count),
                .bin_frames = @intCast(bin_frames),
                .reference_features = clip_features,
                .reference_bodies = clip_bodies,
                .lying_frames = lying_frames[lying_first..lying_end],
            };
            lying_first = lying_end;
            first_frame += frame_count;
        }
        assertf(lying_first == lying_frames.len, @src(), "RunTables: {d} of {d} lying frames in clip order", .{
            lying_first,
            lying_frames.len,
        });
        return .{
            .poses = poses,
            .reference_features = reference_features,
            .reference_bodies = reference_bodies,
            .lying_frames = lying_frames,
            .clips = clips,
        };
    }

    pub fn deinit(tables: RunTables, gpa: Allocator) void {
        gpa.free(tables.poses);
        gpa.free(tables.reference_features);
        gpa.free(tables.reference_bodies);
        gpa.free(tables.lying_frames);
        gpa.free(tables.clips);
    }
};

/// ONE MODEL'S WORLDS ON A PIPE: the pipe, the model's counts and the layout of every array (this file's head).
pub const Sim = struct {
    pipe: Pipe,
    counts: robotgpu.Counts,
    layout: robotgpu.Layout,
    /// Whether the model has damping, so the step writes the damped velocity update's arrays.
    has_dof_damping: bool,
    /// The host's clock over a training round's phases (`robot.PhaseClock`), where a trainer accounts for its time:
    /// the simulator tells it each phase it enters and each wait for the device (`enterPhase`, `noteWait`). Null:
    /// nobody is counting. The trainer's, which outlives the simulator.
    phase_clock: ?*robot.PhaseClock = null,

    /// The worlds on a device: `kernels` as the app embeds them - SPIR-V natively, WGSL in a browser - `world_count`
    /// copies of `model`, every one in the model's reference pose until a caller sets their states.
    pub fn initGpu(
        gpa: Allocator,
        device: wgpu.DeviceHandle,
        queue: wgpu.QueueHandle,
        kernels: []const Pipe.KernelWgsl,
        model: *const robot.Model,
        nworld: u32,
    ) !Sim {
        try robotgpu.refuseUnsimulatedFeatures(model);
        try refuseSmallWorkgroupMemory(device, kernels);
        var pipe: Pipe = try .initGpu(gpa, device, queue, kernels);
        errdefer pipe.deinit();
        const default_shape: robotgpu.SimShape = .{};
        return initOnPipe(gpa, pipe, model, nworld, &.{}, default_shape);
    }

    /// `initGpu`, ITS PIPELINES MADE IN THE BACKGROUND (`Pipe.initGpuInBackground`): a browser compiles the kernels
    /// off the page's thread while the page draws. The Sim is returned at once; nothing may be submitted until
    /// `sim.pipe.pipelineProgress()` is complete, which a page asks once a frame. Natively the pipelines are compiled
    /// in the call, and the first ask finds them ready.
    pub fn initGpuInBackground(
        gpa: Allocator,
        device: wgpu.DeviceHandle,
        queue: wgpu.QueueHandle,
        kernels: []const Pipe.KernelWgsl,
        model: *const robot.Model,
        nworld: u32,
    ) !Sim {
        try robotgpu.refuseUnsimulatedFeatures(model);
        try refuseSmallWorkgroupMemory(device, kernels);
        var pipe: Pipe = try .initGpuInBackground(gpa, device, queue, kernels);
        errdefer pipe.deinit();
        const default_shape: robotgpu.SimShape = .{};
        return initOnPipe(gpa, pipe, model, nworld, &.{}, default_shape);
    }

    /// The worlds on a device, with a TRACKING TASK's clips (`robotgpu.ClipPoses`): each world follows one of them,
    /// the clip and its frame set by `setWorldClip`, and the decision's kernels (`reference_targets`) form the servo's
    /// targets from it and the world's action. Made with `shape` (`robotgpu.SimShape`): its planners' plans, whose
    /// knots size every world's plan, whether its records carry the pose commands a pose student learns from, and the
    /// physics steps of each world's step record (`submitRecordedDecision`) - all the simulator's from its start.
    pub fn initGpuTracking(
        gpa: Allocator,
        device: wgpu.DeviceHandle,
        queue: wgpu.QueueHandle,
        kernels: []const Pipe.KernelWgsl,
        model: *const robot.Model,
        nworld: u32,
        clips: []const robotgpu.ClipPoses,
        shape: robotgpu.SimShape,
    ) !Sim {
        robotgpu.requireNoHullsWhenJudged(model, clips);
        try robotgpu.refuseUnsimulatedFeatures(model);
        try refuseSmallWorkgroupMemory(device, kernels);
        var pipe: Pipe = try .initGpu(gpa, device, queue, kernels);
        errdefer pipe.deinit();
        return initOnPipe(gpa, pipe, model, nworld, clips, shape);
    }

    /// The worlds on the CPU twin: the same kernels, run as a loop over their invocations. ONE TWIN AT A TIME: every
    /// twin works in the module's own arrays (a CPU module's globals stand where a GPU's buffers would), so a second
    /// twin overwrites the first - which is also why each new twin clears what the last one left.
    pub fn initTwin(gpa: Allocator, model: *const robot.Model, nworld: u32) !Sim {
        const default_shape: robotgpu.SimShape = .{};
        return initTwinTracking(gpa, model, nworld, &.{}, default_shape);
    }

    /// The worlds on the CPU twin, with a tracking task's clips and its shape - `initGpuTracking`'s twin.
    pub fn initTwinTracking(
        gpa: Allocator,
        model: *const robot.Model,
        nworld: u32,
        clips: []const robotgpu.ClipPoses,
        shape: robotgpu.SimShape,
    ) !Sim {
        try robotgpu.refuseUnsimulatedFeatures(model);
        const pipe: Pipe = .initCpu();
        const sim: Sim = try initOnPipe(gpa, pipe, model, nworld, clips, shape);
        // A new GPU buffer is zeros - WebGPU promises it, and the Vulkan backend fills it so - but the twin's arenas
        // are the module's static arrays, which hold whatever the last twin left: another model's state, at offsets
        // that mean nothing to this one. Cleared, the twin starts where the device does, so a world nobody gave a
        // value - its controls, its applied forces - holds zero on both.
        clearTwinWorldArena(.world_f, sim);
        clearTwinWorldArena(.world_u, sim);
        clearTwinWorldArena(.efc_f, sim);
        // And the host's window: the last twin's curriculum bins.
        clearTwinWorldArena(.io, sim);
        // The clearing took every world's first discount power with it: set again, as on a device.
        var twin: Sim = sim;
        twin.setFirstEpisodeDiscounts();
        return twin;
    }

    /// The twin's arena `arena` zeroed as far as this simulation's layout reaches - the end of its last array, every
    /// world's block - rather than the whole static array, which a desktop build sizes for thousands of worlds.
    fn clearTwinWorldArena(comptime arena: robotgpu.Arena, sim: Sim) void {
        const used_end: u32 = sim.worldArenaEnd(arena);
        const twin_arena: []robotgpu.ArenaElement(arena) = &@field(robotgpu.g.B, @tagName(arena));
        @memset(twin_arena[0..used_end], 0);
    }

    /// HOW FAR THIS SIMULATION's ARENA `arena` REACHES: the end of its last array - every world's block counted for a
    /// per-world array, the one copy for a shared one. Everything the simulation holds in that arena lies below it -
    /// what a caller reads or uploads to take, or to give, every world's state at once.
    pub fn worldArenaEnd(sim: *const Sim, comptime arena: robotgpu.Arena) u32 {
        return robotgpu.arenaEnd(sim.layout, sim.counts, arena);
    }

    /// THE WORLDS' COUNTERS, REQUESTED: every world's integers from the first counter to the arena's end
    /// (`robotgpu.WorldIntegersLayout.countersFirst`) - what every decision's books and every replan's stands are read
    /// from - to collect into the same range of a buffer the arena's length (`collectCounters`), each counter where the
    /// layout says. The arena's head - the collision's and the constraint rows' integers, nearly all of it, which none
    /// of them reads - is not read back: at a night's sizes it is 40 MB, a decision's whole transfer otherwise.
    pub fn requestCounters(sim: *Sim, gpa: Allocator) Allocator.Error!Pipe.RangeRequest(.world_u) {
        const counters_first: u32 = sim.layout.world_u.countersFirst();
        const arena_end: u32 = sim.worldArenaEnd(.world_u);
        return sim.pipe.requestRange(gpa, .world_u, counters_first, arena_end - counters_first);
    }

    /// The counters `requestCounters` requested, into their range of `integers` - a buffer the arena's length - if the
    /// GPU has copied them (true), or false at once; the rest of `integers` left as it was.
    pub fn collectCounters(
        sim: *const Sim,
        request: *Pipe.RangeRequest(.world_u),
        integers: []u32,
    ) bool {
        const counters_first: u32 = sim.layout.world_u.countersFirst();
        return request.collect(integers[counters_first..]);
    }

    /// The model and the task's clips (none, for a simulator without a task) counted, laid out, packed and uploaded
    /// onto `pipe`. The images are the host's only for the upload: allocated from `gpa` and freed before this returns,
    /// the arenas holding the model from then on.
    fn initOnPipe(
        gpa: Allocator,
        pipe: Pipe,
        model: *const robot.Model,
        nworld: u32,
        clips: []const robotgpu.ClipPoses,
        shape: robotgpu.SimShape,
    ) !Sim {
        const model_counts: robotgpu.Counts = robotgpu.countsOf(model, nworld);
        const clip_counts: robotgpu.Counts = robotgpu.countsWithClips(model_counts, clips);
        const counts: robotgpu.Counts = robotgpu.countsWithShape(clip_counts, shape);
        const layout: robotgpu.Layout = try robotgpu.layoutFor(counts, .{});
        const model_u_image: []u32 = try gpa.alloc(u32, arenaLength(.model_u));
        defer gpa.free(model_u_image);
        const model_f_image: []f32 = try gpa.alloc(f32, arenaLength(.model_f));
        defer gpa.free(model_f_image);
        robotgpu.pack(model, layout, model_u_image, model_f_image);
        robotgpu.packClips(clips, counts, layout, model_u_image, model_f_image);
        var sim: Sim = .{
            .pipe = pipe,
            .counts = counts,
            .layout = layout,
            .has_dof_damping = model.has_dof_damping,
        };
        sim.pipe.upload(.model_u, model_u_image);
        sim.pipe.upload(.model_f, model_f_image);
        const options: robotgpu.StepOptions = .of(model);
        sim.pipe.params = .{ .counts = counts, .layout = layout, .options = options };
        sim.setFirstEpisodeDiscounts();
        return sim;
    }

    /// Every world's first episode begins with nothing discounted yet: its discount's power is one, as a start sets
    /// it (`begin_reset`). A world a caller places by hand, never started by a reset, then earns its curriculum's
    /// return as a started one does - a power left at the arena's zero would leave every such return at zero.
    fn setFirstEpisodeDiscounts(sim: *Sim) void {
        const powers: @FieldType(robotgpu.WorldStateLayout, "episode_discount_powers") =
            sim.layout.world_f.episode_discount_powers;
        const one = [1]f32{1};
        var world: u32 = 0;
        while (world < sim.counts.world_count) : (world += 1) {
            sim.pipe.uploadAt(.world_f, powers.at(world, 0), &one);
        }
    }

    pub fn deinit(sim: *Sim) void {
        sim.pipe.deinit();
    }

    /// ONE STEP SUBMITTED: the step program as one batch (`submitDispatches`). Returns at once; the GPU works on.
    pub fn submitStep(sim: *Sim) void {
        sim.submitDispatches(&robotgpu.step_program);
    }

    /// DISPATCHES SUBMITTED as one batch, each after the one before - the step program, a part of it, the constraint
    /// program - a dispatch with no invocations for this model left out. Returns at once; the GPU works on.
    pub fn submitDispatches(sim: *Sim, comptime dispatches: []const robotgpu.Dispatch) void {
        sim.pipe.beginBatch(sim.pipe.params);
        sim.runDispatches(dispatches);
        sim.pipe.endBatch();
    }

    /// ONE DECISION SUBMITTED as one batch: for each of its `physics_steps` steps, the tracking task's dispatches
    /// before the step (the filter, the servo's targets), the step program, and those after it (each world's frame
    /// advanced) - the order robot_track's `Fleet.step` takes a decision of `decide_every` physics steps. The actions
    /// are the world's, uploaded before. Returns at once; the GPU works on.
    pub fn submitDecision(sim: *Sim, physics_steps: u32) void {
        sim.pipe.beginBatch(sim.pipe.params);
        sim.runDispatches(&robotgpu.decision_start_program);
        var physics_step: u32 = 0;
        while (physics_step < physics_steps) : (physics_step += 1) {
            sim.runDispatches(&robotgpu.before_step_program);
            sim.runDispatches(&robotgpu.step_program);
            sim.runDispatches(&robotgpu.after_step_program);
        }
        sim.pipe.endBatch();
    }

    /// ONE RECORDED DECISION SUBMITTED as one batch (nablamimic's N3b): `submitDecision`'s dispatches, each physics
    /// step's record kept around them (`robotgpu.keep_step_start_program` before the step's first dispatch,
    /// `robotgpu.keep_step_taken_program` after the step program and before the reference moves on) at the window's
    /// decision `recorded_decision` (`robotgpu.StepOptions.recorded_decision`) - as the twin's `runRecordedDecision`
    /// runs them. The simulator is made with a record (`robotgpu.SimShape.recorded_steps`). Returns at once.
    pub fn submitRecordedDecision(
        sim: *Sim,
        physics_steps: u32,
        recorded_decision: u32,
    ) void {
        robotgpu.requireRecordPlace(sim.counts, sim.pipe.params.options, physics_steps, recorded_decision);
        sim.pipe.params.options.recorded_decision = recorded_decision;
        sim.pipe.beginBatch(sim.pipe.params);
        sim.runDispatches(&robotgpu.decision_start_program);
        var physics_step: u32 = 0;
        while (physics_step < physics_steps) : (physics_step += 1) {
            sim.runDispatches(&robotgpu.keep_step_start_program);
            sim.runDispatches(&robotgpu.before_step_program);
            sim.runDispatches(&robotgpu.step_program);
            sim.runDispatches(&robotgpu.keep_step_taken_program);
            sim.runDispatches(&robotgpu.after_step_program);
        }
        sim.pipe.endBatch();
    }

    /// THE ACTION GIVEN BEFORE KEPT, SUBMITTED (nablamimic's N4 on the device; robotgpu_plan.md v8, C3c): the action
    /// given before the window's decision `recorded_decision` (`robotgpu.keep_given_before_program`), ahead of the
    /// decision's giving. Returns at once.
    pub fn keepGivenBefore(sim: *Sim, recorded_decision: u32) void {
        robotgpu.requireDecisionRecordPlace(sim.counts, recorded_decision);
        sim.pipe.params.options.recorded_decision = recorded_decision;
        sim.submitDispatches(&robotgpu.keep_given_before_program);
    }

    /// THE DECISION's CHOICE KEPT, SUBMITTED (C3c), after the decision's giving: its policy alone, its choice, the
    /// action it was given as and its condition (`robotgpu.keep_decision_choice_program`) at the window's decision
    /// `recorded_decision`. Returns at once.
    pub fn keepDecisionChoice(sim: *Sim, recorded_decision: u32) void {
        robotgpu.requireDecisionRecordPlace(sim.counts, recorded_decision);
        sim.pipe.params.options.recorded_decision = recorded_decision;
        sim.submitDispatches(&robotgpu.keep_decision_choice_program);
    }

    /// WHERE A WINDOW's ROWS ARE READ FROM (`readDecisionRows`): the trainer's characters - `characters` worlds from
    /// `first_world` - and the window's decisions, the decision record's first ones.
    const WindowRowsSource = struct {
        first_world: u32,
        characters: u32,
        decisions: u32,
    };

    /// THE DECISION RECORD's ROWS, READ INTO A WINDOW's (`walkTrainerWindow`): the decision record's array
    /// `array_name`, `numbers` a decision, of `source`'s worlds, read back and written into `out_rows` a row at a time
    /// in the CPU window's order - decision after decision, a row a character - each row the first `row_width` of its
    /// decision's numbers. Memory: the array's blocks with `gpa`, freed before the return.
    fn readDecisionRows(
        sim: *Sim,
        gpa: Allocator,
        comptime array_name: [:0]const u8,
        source: WindowRowsSource,
        numbers: u32,
        row_width: usize,
        out_rows: []f32,
    ) !void {
        const stride: u32 = @field(sim.layout.world_f, array_name).stride;
        const characters: u32 = source.characters;
        const rows_fit: bool = row_width <= numbers and out_rows.len == source.decisions * characters * row_width and
            source.decisions * numbers <= stride;
        assertf(rows_fit, @src(), "{s}: {d} decisions of {d} numbers in a block of {d}, rows of {d} into {d}", .{
            array_name,
            source.decisions,
            numbers,
            stride,
            row_width,
            out_rows.len,
        });
        const blocks: []f32 = try gpa.alloc(f32, stride * characters);
        defer gpa.free(blocks);
        try sim.readWorldBlocks(gpa, array_name, source.first_world, characters, blocks);
        for (0..source.decisions) |decision| {
            for (0..characters) |character| {
                const row: usize = decision * characters + character;
                const kept: []const f32 = blocks[character * stride + decision * numbers ..][0..row_width];
                @memcpy(out_rows[row * row_width ..][0..row_width], kept);
            }
        }
    }

    /// THE SIMULATOR's GRADIENT's WINDOW WALKED BACK ON THE DEVICE (nablamimic's N4; robotgpu_plan.md v8, C3d), after
    /// the round's acting rolled it (`actTrainerOnDevice`: each decision's rows and record kept on the device): the
    /// trackings read into the teacher's window first, and the value of being alive taken from them as the CPU window
    /// takes it (`Window.aliveValue`); the window walked back on the device (`submitWindowBackward`); then every other
    /// row the round's training reads - the episodes' ends, the terminations and the tracking weights, the conditions,
    /// the policy alone, the choices, the actions given before and at each decision, each choice's gradient - read into
    /// the window in the CPU window's row order, the window counted whole and marked walked
    /// (`SimulatorTeacher.walked_on_device`). The round's training then clips, makes its targets and fits them as N4a's
    /// does (`Resident.trainOnSimulatorGradient`). The trainer's characters are the worlds from its first
    /// (`DeviceActing.first_world`). The walk and its readback are the round's physics phase, as the CPU fleet's walk
    /// is. Memory: one array's blocks and rows at a time with `gpa`, freed before the return.
    pub fn walkTrainerWindow(
        sim: *Sim,
        comptime M: type,
        gpa: Allocator,
        trainer: *z.robot_track_resident.Resident(M),
        physics_steps: u32,
    ) !void {
        const teaches_on_device: bool = trainer.device_acting != null and trainer.simulator_teacher != null;
        assertf(teaches_on_device, @src(), "walkTrainerWindow: a trainer acting on the device, its teacher made", .{});
        const teacher: *z.robot_track_resident.SimulatorTeacher = trainer.simulator_teacher.?;
        const window: *z.robot_track_gradient.Window = &teacher.window;
        const decisions: u32 = window.options.decisions;
        const source: WindowRowsSource = .{
            .first_world = trainer.device_acting.?.first_world,
            .characters = @intCast(window.sizes.characters),
            .decisions = decisions,
        };
        const width: usize = window.sizes.action_width;
        const action_count: u32 = sim.counts.action_count;
        const feature_count: u32 = @intCast(robot.localSize(sim.counts.body_count));
        const input_count: u32 = 2 * feature_count + @as(u32, robot.root_target_size);
        const shapes_match: bool = window.sizes.condition_width == input_count and width <= action_count;
        assertf(shapes_match, @src(), "walkTrainerWindow: a window's conditions of {d} for inputs of {d}, actions " ++
            "of {d} for the device's {d}", .{ window.sizes.condition_width, input_count, width, action_count });
        sim.enterTrainerPhase(M, trainer, .physics);
        defer sim.enterTrainerPhase(M, trainer, .other);
        // The trackings first: the value of being alive is their mean.
        try sim.readDecisionRows(gpa, "decision_record_tracking", source, 1, 1, window.tracking);
        try sim.readDecisionRows(gpa, "decision_record_termination", source, 1, 1, window.termination);
        const ended: []f32 = try gpa.alloc(f32, window.ended.len);
        defer gpa.free(ended);
        try sim.readDecisionRows(gpa, "decision_record_ended", source, 1, 1, ended);
        for (window.ended, ended) |*row_ended, kept| {
            row_ended.* = kept != 0;
        }
        const walk: robotgpu.WindowWalk = .{
            .decisions = decisions,
            .discount = window.options.discount,
            .counts_survival = window.options.counts_survival,
            .alive_value = window.aliveValue(),
        };
        sim.submitWindowBackward(physics_steps, walk);
        // Every other row, as the CPU window keeps it.
        try sim.readDecisionRows(gpa, "decision_record_tracking_weights", source, 1, 1, window.tracking_weights);
        try sim.readDecisionRows(gpa, "window_choice_gradients", source, action_count, width, window.gradients);
        try sim.readDecisionRows(gpa, "decision_record_policy_alone", source, action_count, width, window.policy_alone);
        const conditions: []f32 = window.conditions;
        try sim.readDecisionRows(gpa, "decision_record_conditions", source, input_count, input_count, conditions);
        const action_rows: []f32 = try gpa.alloc(f32, window.records.len * width);
        defer gpa.free(action_rows);
        try sim.readDecisionRows(gpa, "decision_record_chosen", source, action_count, width, action_rows);
        for (window.records, 0..) |*record, row| {
            @memcpy(record.chosen, action_rows[row * width ..][0..width]);
        }
        try sim.readDecisionRows(gpa, "decision_record_given_before", source, action_count, width, action_rows);
        for (window.records, 0..) |*record, row| {
            @memcpy(record.given_before, action_rows[row * width ..][0..width]);
        }
        try sim.readDecisionRows(gpa, "decision_record_given", source, action_count, width, action_rows);
        for (window.records, 0..) |*record, row| {
            @memcpy(record.given, action_rows[row * width ..][0..width]);
        }
        window.kept = decisions;
        teacher.walked_on_device = true;
    }

    /// A RECORDED DECISION's END SUBMITTED (nablamimic's N3b): `submitDecisionEnd`'s dispatches, then - where the
    /// simulator keeps a decision record (`robotgpu.Counts.recorded_decision_count`) - the decision's end measured and
    /// kept at the window's decision `recorded_decision` (`robotgpu.keep_decision_end_program`), as the twin's
    /// `runRecordedDecisionEnd` runs them. Returns at once.
    pub fn submitRecordedDecisionEnd(sim: *Sim, recorded_decision: u32) void {
        sim.submitDecisionEnd();
        if (sim.counts.recorded_decision_count == 0) {
            return;
        }
        robotgpu.requireDecisionRecordPlace(sim.counts, recorded_decision);
        sim.pipe.params.options.recorded_decision = recorded_decision;
        sim.pipe.beginBatch(sim.pipe.params);
        sim.runDispatches(&robotgpu.keep_decision_end_program);
        sim.pipe.endBatch();
    }

    /// THE WINDOW WALKED BACK, SUBMITTED (nablamimic's N4; robot_track_gradient's `Window.backward`): the twin's
    /// `runWindowBackward`, a batch a program where the uniform changes - each decision's end and choice at its own
    /// `recorded_decision`, each step of its backward at its own `backward_place` (`submitDecisionBackward`). The
    /// choices' gradients are left in `window_choice_gradients`. Returns at once.
    pub fn submitWindowBackward(
        sim: *Sim,
        physics_steps: u32,
        walk: robotgpu.WindowWalk,
    ) void {
        robotgpu.requireWindowRecorded(sim.counts, walk);
        walk.applyTo(&sim.pipe.params.options);
        sim.submitDispatches(&robotgpu.window_survival_program);
        var decision: u32 = walk.decisions;
        while (decision > 0) {
            decision -= 1;
            sim.pipe.params.options.recorded_decision = decision;
            sim.submitDispatches(&robotgpu.window_decision_end_program);
            sim.submitDecisionBackward(physics_steps, decision);
            sim.submitDispatches(&robotgpu.keep_choice_gradient_program);
        }
        sim.submitDispatches(&robotgpu.restore_window_stood_program);
    }

    /// A RECORDED DECISION BACKWARDS SUBMITTED (nablamimic's N3b): the window's decision `recorded_decision` taken back
    /// from its record, its `physics_steps` steps last first - `robotgpu.decision_step_backward_program` at each step's
    /// place (`robotgpu.StepOptions.backward_place`), a batch a step, since a batch holds one uniform - then its blend
    /// (`robotgpu.decision_blend_backward_program`), as the twin's `runDecisionBackward` runs them. The cotangents at
    /// the decision's end are the caller's to give first (`robotgpu.CpuTwin.runDecisionBackward` names them). Returns
    /// at once.
    pub fn submitDecisionBackward(
        sim: *Sim,
        physics_steps: u32,
        recorded_decision: u32,
    ) void {
        robotgpu.requireRecordPlace(sim.counts, sim.pipe.params.options, physics_steps, recorded_decision);
        var physics_step: u32 = physics_steps;
        while (physics_step > 0) {
            physics_step -= 1;
            sim.pipe.params.options.backward_place = recorded_decision * physics_steps + physics_step;
            sim.pipe.beginBatch(sim.pipe.params);
            // Newton's answer put back where the record keeps it (robotgpu_plan.md v9's A5), else each step solved
            // again.
            if (sim.counts.keeps_newton_answers != 0) {
                sim.runDispatches(&robotgpu.decision_step_backward_kept_program);
            } else {
                sim.runDispatches(&robotgpu.decision_step_backward_program);
            }
            sim.pipe.endBatch();
        }
        sim.pipe.beginBatch(sim.pipe.params);
        sim.runDispatches(&robotgpu.decision_blend_backward_program);
        sim.pipe.endBatch();
    }

    /// A DECISION's END SUBMITTED, once a decision, after its last physics step - the only way to it, so the order
    /// holds: each world's observation (`robotgpu.observe_program`), which brings the bodies' poses and velocities
    /// forward, then its judgement (`robotgpu.judge_program`), which reads them. Asserts the clips' reference tables
    /// exist: without them the judgement's kernels judge nothing, and no episode would ever end. Returns at once.
    pub fn submitDecisionEnd(sim: *Sim) void {
        const tables_given: bool = sim.counts.reference_feature_frames > 0;
        assertf(tables_given, @src(), "submitDecisionEnd: the clips were given no reference tables", .{});
        sim.pipe.beginBatch(sim.pipe.params);
        sim.runDispatches(&robotgpu.observe_program);
        sim.runDispatches(&robotgpu.judge_program);
        sim.pipe.endBatch();
    }

    /// The policy's normaliser (`feature_means`, `feature_spreads`): one mean and one spread per feature, uploaded
    /// whenever the learner's normaliser changes.
    pub fn setFeatureNormalizer(
        sim: *Sim,
        means: []const f32,
        spreads: []const f32,
    ) void {
        const feature_count: usize = robot.localSize(sim.counts.body_count);
        const one_per_feature: bool = means.len == feature_count and spreads.len == feature_count;
        assertf(one_per_feature, @src(), "{d} means and {d} spreads for {d} features", .{
            means.len,
            spreads.len,
            feature_count,
        });
        sim.pipe.uploadAt(.model_f, sim.layout.model_f.feature_means.at(0), means);
        sim.pipe.uploadAt(.model_f, sim.layout.model_f.feature_spreads.at(0), spreads);
    }

    /// A PHASE OF A TRAINING ROUND ENTERED (`robot.RoundPhase`), for the round's time: the simulator's dispatches
    /// from here on are timed under it, where its pipe is timed (`Compute.setPhase`), and the host's clock, where a
    /// trainer attached one (`phase_clock`), counts the host's time under it.
    pub fn enterPhase(sim: *Sim, phase: robot.RoundPhase) void {
        sim.pipe.setPhase(@backingInt(phase));
        if (sim.phase_clock) |clock| {
            clock.enter(wgpu.nowMs(), phase);
        }
    }

    /// A WAIT FOR THE DEVICE, begun at `wait_began_ms` on the host's clock and over now, counted in the phase the
    /// host is in (`robot.PhaseClock.addWait`) - the spins on readbacks, which are where a round's host waits.
    pub fn noteWait(sim: *Sim, wait_began_ms: f64) void {
        if (sim.phase_clock) |clock| {
            clock.addWait(wgpu.nowMs() - wait_began_ms);
        }
    }

    /// A PHASE OF THE TRAINER's ROUND ENTERED BY BOTH ITS PIPES: the simulator's (`enterPhase`, with the host's
    /// clock) and the trainer's kit's - the policy acts on the kit's pipe within the simulator's decision, and its
    /// dispatches are that phase's too.
    fn enterTrainerPhase(
        sim: *Sim,
        comptime M: type,
        trainer: *z.robot_track_resident.Resident(M),
        phase: robot.RoundPhase,
    ) void {
        sim.enterPhase(phase);
        trainer.kit.pipe.setPhase(@backingInt(phase));
    }

    /// ACTING ON THE DEVICE, AS ONE CALL - one decision for every world without leaving the GPU: the simulator writes
    /// each world's policy inputs (`robotgpu.policy_inputs_program`); the learning kit beside it on the same device
    /// runs the policy on them (`LatentKit.actWithSimulator`: the inputs and each world's previous action copied in,
    /// the raw actions copied out into the choices); then the simulator makes the choices the decision's actions
    /// (`giveActions`: the exploration at `clock`, the action filter). Nothing is read back. It lives with the
    /// simulator's host because here the simulator and the kit's engine are both named modules; the twin's own
    /// version is the kit's tests' `actOnTwin`. `M` is the kit's network module (zn_mlp).
    pub fn actWithKit(
        sim: *Sim,
        comptime M: type,
        kit: z.robot_latent_kit.LatentKit(M),
        acting: z.robot_latent_kit.LatentKit(M).PolicyRows,
        first_world: u32,
        clock: robotgpu.DecisionClock,
    ) void {
        sim.chooseWithKit(M, kit, acting, first_world);
        sim.pipe.params.options.flow_corrections = .disabled;
        sim.pipe.params.options.lane_student_acts = .disabled;
        sim.giveActions(clock);
    }

    /// THE FLOW's CORRECTIONS OF THE CHOICES, after the policy has chosen (`chooseWithKit`), for a learner whose flow
    /// acts (`flow`; null: none, and the decision takes none): the kit's correction over the acting rows
    /// (`LatentKit.actFlowOnRows`) - a correcting flow's on every row, or on the student's lane its whole action less
    /// the policy's choice; the model planner's characters', where it plans (`model`), its plans' first corrections
    /// instead (`TrackingPlanner.decideForRows`) - copied whole into the simulator's `flow_corrections` from
    /// `first_world` on, and the decision told it has them - the giving adds each to its world's choice
    /// (`robotgpu.add_flow_corrections`).
    ///
    /// A STUDENT's LANE READS ITS ACTION BEFORE AS A POSE COMMAND (`StudentLane.applied_at`): the lane's worlds'
    /// `actions` - the commands they were given at the decision before - copied into the lane's own rows first. The
    /// policy's rows hold the same action as a tracker's offsets (`chooseWithKit`); each reads its own form.
    ///
    /// AND THE DECISION IS TOLD A STUDENT ACTS IN ITS LANE (`StepOptions.lane_student_acts`): the policy's choice at
    /// a lane's world, which the correction replaces, is the teacher's decision at the student's state - the giving
    /// keeps it, and the record carries it as what the student is taught there (`robotgpu.add_flow_corrections`).
    pub fn correctWithFlow(
        sim: *Sim,
        comptime M: type,
        kit: z.robot_latent_kit.LatentKit(M),
        acting: z.robot_latent_kit.LatentKit(M).PolicyRows,
        first_world: u32,
        flow: ?z.robot_latent_kit.LatentKit(M).FlowActing,
        model: ?z.robot_latent_kit.TrackingPlanner(M).RowsDecision,
    ) void {
        const flow_now: z.robot_latent_kit.LatentKit(M).FlowActing = flow orelse {
            sim.pipe.params.options.flow_corrections = .disabled;
            sim.pipe.params.options.lane_student_acts = .disabled;
            return;
        };
        const float_bytes: u32 = @sizeOf(f32);
        const kit_acts: z.DeviceField = kit.pipe.deviceField(.acts);
        const simulator_numbers: z.DeviceField = sim.pipe.deviceField(.world_f);
        const student_acts: bool = flow_now.part == .student_lane;
        sim.pipe.params.options.lane_student_acts = if (student_acts) .enabled else .disabled;
        switch (flow_now.part) {
            .corrects => {},
            .student_lane => |lane| {
                // The lane is the acting rows' first: the worlds from `first_world` on, as many as its rows - and
                // those are the worlds the simulator commands by pose, which its kernels read a student's world by.
                const pose_worlds: robot.PoseCommandWorlds = sim.pipe.params.options.poseCommandWorlds();
                const lane_is_the_pose_worlds: bool =
                    pose_worlds.first == first_world and pose_worlds.count == lane.lane_rows;
                assertf(lane_is_the_pose_worlds, @src(), "a lane of {d} rows from world {d}, and {d} worlds " ++
                    "commanded by pose from {d}", .{
                    lane.lane_rows,
                    first_world,
                    pose_worlds.count,
                    pose_worlds.first,
                });
                const given_array: @FieldType(robotgpu.WorldStateLayout, "actions") = sim.layout.world_f.actions;
                const lane_bytes: u32 = lane.lane_rows * acting.raw_stride * float_bytes;
                const given_from: u32 = given_array.at(first_world, 0) * float_bytes;
                const applied_to: u32 = lane.applied_at * float_bytes;
                z.copyFieldBetween(simulator_numbers, given_from, kit_acts, applied_to, lane_bytes);
            },
        }
        // The flow's correction and the model planner's decision as ONE recording, one submission: hundreds of
        // dispatches a decision, each with its own parameters, the copy out after them.
        kit.pipe.beginRecording();
        kit.actFlowOnRows(acting, flow_now);
        // The model planner's characters: its plans' first corrections in the flow's place - a correcting flow's
        // rows, which a student's lane is not.
        if (model) |decision| {
            const corrects: bool = flow_now.part == .corrects;
            assertf(corrects, @src(), "the model planner's corrections take a correcting flow's rows, not a lane", .{});
            decision.decideForRows(kit, acting, flow_now.part.corrects);
        }
        kit.pipe.submitRecording();
        const corrections_array: @FieldType(robotgpu.WorldStateLayout, "flow_corrections") =
            sim.layout.world_f.flow_corrections;
        assertf(corrections_array.stride == acting.raw_stride, @src(), "corrections {d} apart, the rows {d}", .{
            corrections_array.stride,
            acting.raw_stride,
        });
        const correction_bytes: u32 = acting.rows * acting.raw_stride * float_bytes;
        const from: u32 = flow_now.part.correctionsAt() * float_bytes;
        const to: u32 = corrections_array.at(first_world, 0) * float_bytes;
        z.copyFieldBetween(kit_acts, from, simulator_numbers, to, correction_bytes);
        sim.pipe.params.options.flow_corrections = .enabled;
    }

    /// THE POLICY's CHOICE, ON THE DEVICE - `actWithKit` before the action is given: each world's policy inputs and
    /// its action before as a tracker's (`robotgpu.policy_inputs_program`), the kit's policy on the rows of the
    /// worlds from `first_world` on, and its raw actions in each world's choices (`chosen_actions`). The batch's
    /// world count says how many worlds: as many as the acting rows hold.
    ///
    /// THE ACTION BEFORE IS READ IN A TRACKER's FORM AT EVERY WORLD (`policy_actions_before`): a policy reads every
    /// action as offsets on the reference. At a tracker's world that is the action it was given, to the bit; at a
    /// world commanded by pose - a student's lane - the offsets that aim where its command aims, each held inside
    /// the size of the trackers' own (`setLaneActionHold`), so the policy's choice there is the decision the policy
    /// itself would take from that state at the nearest action before it knows.
    pub fn chooseWithKit(
        sim: *Sim,
        comptime M: type,
        kit: z.robot_latent_kit.LatentKit(M),
        acting: z.robot_latent_kit.LatentKit(M).PolicyRows,
        first_world: u32,
    ) void {
        // The policy's inputs from the state as it is now (the program observes first): one submission.
        sim.submitDispatches(&robotgpu.policy_inputs_program);
        const arrays: robotgpu.WorldStateLayout = sim.layout.world_f;
        // The kit's rows are the worlds from `first_world` on: a block of them, copied whole each way.
        const inputs_at: u32 = arrays.policy_inputs.at(first_world, 0);
        // The action before as the policy reads it: a tracker's form, a lane world's held inside the trackers' own
        // range (`policy_actions_before`).
        const given_at: u32 = arrays.policy_actions_before.at(first_world, 0);
        const chosen_at: u32 = arrays.chosen_actions.at(first_world, 0);
        kit.actWithSimulator(acting, sim.pipe.deviceField(.world_f), inputs_at, given_at, chosen_at);
    }

    /// THE BOUND THE POLICY's READING OF A LANE's ACTION BEFORE IS HELD IN, for the decisions after
    /// (`robotgpu.StepOptions.setLaneActionHold`): the size of the trackers' own actions as the last round's snapshot
    /// measured it (`StudentLaneSnapshot.others_action_peak`).
    pub fn setLaneActionHold(sim: *Sim, bound: f32) void {
        sim.pipe.params.options.setLaneActionHold(bound);
    }

    /// A DECISION's ACTING WITH THE PLANNERS' PLANS, at the plans' decision `plan_decision` (the decisions since the
    /// replan; null without planners) and in their form (`robot.PlanForm`, as `setPlanForm` told the simulator) - the
    /// policy choosing first (`chooseWithKit`), its flow's corrections beside its choices with a flow actor
    /// (`correctWithFlow`):
    ///
    ///     no plans                the action given (`giveActions`): the flow's correction, the exploration, the
    ///                             action filter
    ///     whole actions           the action given, then the planners that follow their plans take their plans'
    ///                             actions over it (`followPlans`)
    ///     around the policy       the planners that follow their plans add their plans' offsets to the policy's
    ///                             choice, then the action is given - the flow's correction and the exploration for
    ///                             every other world, the action filter for all
    pub fn actFollowingPlans(
        sim: *Sim,
        comptime M: type,
        kit: z.robot_latent_kit.LatentKit(M),
        acting: z.robot_latent_kit.LatentKit(M).PolicyRows,
        first_world: u32,
        clock: robotgpu.DecisionClock,
        plan_decision: ?u32,
        flow: ?z.robot_latent_kit.LatentKit(M).FlowActing,
        model: ?z.robot_latent_kit.TrackingPlanner(M).RowsDecision,
    ) void {
        sim.chooseWithKit(M, kit, acting, first_world);
        sim.correctWithFlow(M, kit, acting, first_world, flow, model);
        const plan_decision_now: u32 = plan_decision orelse {
            sim.giveActions(clock);
            return;
        };
        const around_policy: bool = sim.pipe.params.options.plan_form == .offsets_around_policy;
        if (!around_policy) {
            sim.giveActions(clock);
            sim.followPlans(plan_decision_now);
            return;
        }
        // The plans' decision stands through the giving: the flow's correction and the exploration read it to leave
        // the followers alone.
        sim.pipe.params.options.plan_decision = @floatFromInt(plan_decision_now);
        sim.runDispatches(&robotgpu.follow_plans_program);
        sim.giveActions(clock);
    }

    /// WHAT THE PLANS' NUMBERS ARE, for the dispatches after (`robot.PlanForm`): whole actions, or offsets around the
    /// policy's choice - the planning's own form (`Planning.form`), told at each replan.
    pub fn setPlanForm(sim: *Sim, form: robot.PlanForm) void {
        sim.pipe.params.options.plan_form = form;
    }

    /// THE CHARACTERS' TRACKING AT THE LAST DECISION's END (`readTracking`): their mean SuperMimic reward
    /// (`robotgpu.WorldStateLayout.super_mimic_rewards`, its tracking total less its penalties), and the root mean
    /// square of their bodies' gaps to the re-anchored reference, in metres (`trouble_errors`, each world's mean
    /// squared gap). A world that has just begun a new episode reads a gap of zero: its judgement is to come.
    pub const TrackingSnapshot = struct {
        reward_mean: f32,
        body_error_rms: f32,
    };

    /// THE TRACKING of the `world_count` worlds from `first_world` as the last decision's judgement left it
    /// (`TrackingSnapshot`): two readbacks, the host waiting for the device - a round's line, not a decision's.
    pub fn readTracking(
        sim: *Sim,
        gpa: Allocator,
        first_world: u32,
        world_count: u32,
    ) !TrackingSnapshot {
        const rewards: []f32 = try gpa.alloc(f32, world_count);
        defer gpa.free(rewards);
        const squared_gaps: []f32 = try gpa.alloc(f32, world_count);
        defer gpa.free(squared_gaps);
        try sim.readSingles(gpa, sim.layout.world_f.super_mimic_rewards, first_world, rewards);
        try sim.readSingles(gpa, sim.layout.world_f.trouble_errors, first_world, squared_gaps);
        var reward_sum: f64 = 0;
        var squared_gap_sum: f64 = 0;
        for (rewards, squared_gaps) |reward, squared_gap| {
            reward_sum += reward;
            squared_gap_sum += squared_gap;
        }
        const count: f64 = _f64(@max(world_count, 1));
        const snapshot: TrackingSnapshot = .{
            .reward_mean = @floatCast(reward_sum / count),
            .body_error_rms = @floatCast(@sqrt(squared_gap_sum / count)),
        };
        return snapshot;
    }

    /// A STUDENT's LANE AS THE ROUND's LAST DECISION LEFT IT (`readStudentLane`): two measures of the lane as a place
    /// where the student is taught by its teacher.
    ///
    ///     asked_gap_rms         THE STUDENT's GAP TO ITS TEACHER AT ITS OWN STATES: over the lane's characters and
    ///                           the joints' numbers, the root mean square of the command the student asked - before
    ///                           its exploration - less the command its label asks: the filter undone from the
    ///                           command before toward the teacher's aim (`robot.askedActionNumber`), as the
    ///                           student's examples make it. In a command's units, a share of each joint's half
    ///                           range. DAgger's own curve, with no judge's rollout.
    ///     lane_action_peak      WHAT THE POLICY READ AS THE ACTION BEFORE (`tracker_actions`): each character's
    ///     others_action_peak    largest joint number in size, averaged over the lane's characters and over the
    ///                           others. The others' are a tracker's own actions - what the policy was trained on.
    ///                           A lane's far above them is a teacher asked from an action before it never saw, and
    ///                           its label there an extrapolation.
    ///     lane_command_peak     THE LANE's COMMAND BEFORE IN ITS OWN UNITS: each lane character's largest joint
    ///                           number of the pose command it was given, in size, averaged over the lane. Past 1 a
    ///                           command lies outside its joint's range, where the servo's target is held at the
    ///                           range's end and the decision filter's state is not.
    pub const StudentLaneSnapshot = struct {
        asked_gap_rms: f32 = 0,
        lane_action_peak: f32 = 0,
        others_action_peak: f32 = 0,
        lane_command_peak: f32 = 0,
    };

    /// THE STUDENT's LANE of `trainer` as the last decision left it (`StudentLaneSnapshot`), or all zeros for a
    /// trainer without a lane: four readbacks, the host waiting for the device - a round's line, not a decision's.
    /// The student's asked commands and the commands before them are the lane's own rows on the trainer's kit
    /// (`StudentLane`), which the round's training does not write; the teacher's aims and the actions before in a
    /// tracker's form are the simulator's, as the decision's acting left them (`clean_pose_commands`,
    /// `tracker_actions`). The scratch is `gpa`'s, for this call alone.
    pub fn readStudentLane(
        sim: *Sim,
        comptime M: type,
        gpa: Allocator,
        trainer: *const z.robot_track_resident.Resident(M),
    ) !StudentLaneSnapshot {
        const device_acting: z.robot_track_resident.Resident(M).DeviceActing = trainer.device_acting orelse return .{};
        const flow_part: z.robot_latent_kit.LatentKit(M).FlowActingPart = device_acting.flow orelse return .{};
        if (flow_part != .student_lane) {
            return .{};
        }
        const lane: z.robot_latent_kit.LatentKit(M).StudentLane = flow_part.student_lane;
        const first_world: u32 = device_acting.first_world;
        const character_count: u32 = @intCast(device_acting.books.envs);
        const lane_rows: u32 = lane.lane_rows;
        const action_count: u32 = trainer.kit.actions;
        const joint_numbers: u32 = action_count - trainer.kit.stiffness_count;
        const raw_stride: u32 = device_acting.rows.raw_stride;
        const arrays: robotgpu.WorldStateLayout = sim.layout.world_f;
        const aim_stride: u32 = arrays.clean_pose_commands.stride;
        const before_stride: u32 = arrays.tracker_actions.stride;
        // The lane's rows on the kit: what the student asked, a packed row a character, and the command before.
        const asked: []f32 = try gpa.alloc(f32, lane_rows * action_count);
        defer gpa.free(asked);
        const commands_before: []f32 = try gpa.alloc(f32, lane_rows * raw_stride);
        defer gpa.free(commands_before);
        // The simulator's: the lane's teacher's aims, and every character's action before as the policy read it.
        const teachers_aims: []f32 = try gpa.alloc(f32, lane_rows * aim_stride);
        defer gpa.free(teachers_aims);
        const actions_before: []f32 = try gpa.alloc(f32, character_count * before_stride);
        defer gpa.free(actions_before);
        const KitPipe: type = z.Compute(M);
        const asked_at: u32 = lane.actor.coefficients_at;
        var asked_read: KitPipe.RangeRequest(.acts) =
            try trainer.kit.pipe.requestRange(gpa, .acts, asked_at, @intCast(asked.len));
        var before_read: KitPipe.RangeRequest(.acts) =
            try trainer.kit.pipe.requestRange(gpa, .acts, lane.applied_at, @intCast(commands_before.len));
        const aims_at: u32 = arrays.clean_pose_commands.at(first_world, 0);
        var aims_read: Pipe.RangeRequest(.world_f) =
            try sim.pipe.requestRange(gpa, .world_f, aims_at, @intCast(teachers_aims.len));
        const actions_at: u32 = arrays.tracker_actions.at(first_world, 0);
        var actions_read: Pipe.RangeRequest(.world_f) =
            try sim.pipe.requestRange(gpa, .world_f, actions_at, @intCast(actions_before.len));
        const wait_began_ms: f64 = wgpu.nowMs();
        while (!asked_read.collect(asked)) {
            std.atomic.spinLoopHint();
        }
        while (!before_read.collect(commands_before)) {
            std.atomic.spinLoopHint();
        }
        while (!aims_read.collect(teachers_aims)) {
            std.atomic.spinLoopHint();
        }
        while (!actions_read.collect(actions_before)) {
            std.atomic.spinLoopHint();
        }
        sim.noteWait(wait_began_ms);
        // The student's asked command less its label, over the lane's joints.
        const filter_share: f32 = trainer.kit.filter;
        var squared_gap_sum: f64 = 0;
        var command_peak_sum: f64 = 0;
        for (0..lane_rows) |row| {
            var command_peak: f32 = 0;
            for (0..joint_numbers) |number| {
                const before: f32 = commands_before[row * raw_stride + number];
                const teachers_aim: f32 = teachers_aims[row * aim_stride + number];
                const label: f32 = robot.askedActionNumber(filter_share, teachers_aim, before);
                const gap: f32 = asked[row * action_count + number] - label;
                squared_gap_sum += gap * gap;
                command_peak = @max(command_peak, @abs(before));
            }
            command_peak_sum += command_peak;
        }
        const gap_numbers: f64 = _f64(@max(lane_rows * joint_numbers, 1));
        // Each character's largest joint number of the action before, the lane's apart from the others'.
        var lane_peak_sum: f64 = 0;
        var others_peak_sum: f64 = 0;
        for (0..character_count) |character| {
            const row: []const f32 = actions_before[character * before_stride ..][0..joint_numbers];
            var peak: f32 = 0;
            for (row) |number| {
                peak = @max(peak, @abs(number));
            }
            if (character < lane_rows) {
                lane_peak_sum += peak;
            } else {
                others_peak_sum += peak;
            }
        }
        const other_characters: u32 = character_count - lane_rows;
        const snapshot: StudentLaneSnapshot = .{
            .asked_gap_rms = @floatCast(@sqrt(squared_gap_sum / gap_numbers)),
            .lane_action_peak = @floatCast(lane_peak_sum / _f64(@max(lane_rows, 1))),
            .others_action_peak = @floatCast(others_peak_sum / _f64(@max(other_characters, 1))),
            .lane_command_peak = @floatCast(command_peak_sum / _f64(@max(lane_rows, 1))),
        };
        return snapshot;
    }

    /// HOW A LOOKAHEAD IS SCORED, for the lookaheads after (`robotgpu.score_candidates`): its rewards discounted by
    /// `discount` a decision - a trainer's policy's own (`robot_track_resident.Options.policy_discount`) - a loss of
    /// the reference costing `loss_cost` at its decision's discount (`robot.PlanningOptions.loss_cost`), and the score
    /// shaped by the return's `potential` (`robot.PlanningOptions.return_potential`).
    pub fn setPlanScore(
        sim: *Sim,
        discount: f32,
        loss_cost: f32,
        potential: robot.ReturnPotential,
    ) void {
        const options: *robotgpu.StepOptions = &sim.pipe.params.options;
        options.plan_discount = discount;
        options.plan_loss_cost = loss_cost;
        options.potential_reward_per_decision = potential.reward_per_decision;
        options.potential_rise_seconds = potential.rise_seconds;
        options.potential_rise_height = potential.rise_height;
        options.potential_walk_speed = potential.walk_speed;
        options.potential_turn_rate = potential.turn_rate;
        options.potential_near_distance = potential.near_distance;
        options.potential_far_distance = potential.far_distance;
    }

    /// Whether the policy's inputs hold the root target in their slots (`robotgpu.policy_inputs`), or zeros: a
    /// learner's `Options.root_target`.
    pub fn setRootTarget(sim: *Sim, root_target: bool) void {
        sim.pipe.params.options.setRootTarget(root_target);
    }

    /// A TRAINER's DECISIONS ON THE DEVICE - `decisions` of them for every world, the trainer's policy acting and
    /// its learner's data kept, without the CPU simulating anything. The trainer must have accepted device acting
    /// for this simulator's worlds (`Resident.acceptDeviceActing`). Each decision:
    ///
    ///     1  each world's moment into the trainer's books, from the counters the last decision left (read back)
    ///     2  acting as one call (`actWithKit`) on the trainer's rows, at the decision's clock
    ///     3  each world's record (`robotgpu.record_program`): the state the action was taken from, the action - and
    ///        where the records carry them, the decision's two aims as pose commands (`runRecordDispatches`)
    ///     4  the records into the trainer's ring, by one copy on the GPU, at the index the books give them
    ///     5  the decision's physics, its judgement, its pushes and new episodes (`stepDecision`)
    ///
    /// The moments are read first because a record's place in a stretch is decided by the decision before it: a
    /// world pushed or restarted there begins a new stretch here. The trainer's normaliser is given to the simulator
    /// once, at the start: the policy reads its inputs normalised as the trainer trains on them. The decisions are
    /// numbered from `first_decision_number`, the clock of every draw - exploration, pushes, starts - and the pushes'
    /// range of speeds is as far open as the trainer's fleet says (`Fleet.pushTopShare`). The pushes, the returns and
    /// the watched pushes' ends the decisions' flags report are counted into `events`, the last told to the fleet.
    ///
    /// WITH PLANNERS (`planners` not null), two steps join the decision - the teacher's loop:
    ///
    ///     0   first, at every decision whose number is a multiple of the replan interval: a replan (`replan`), from
    ///         the state the planners are about to act from - their new plans, and how each follows its own. By the
    ///         number, not by the call: decisions split over calls replan on the same cadence, and a run begun
    ///         between two replans follows no plan until its first (a world's `plan_following` starts at `none`,
    ///         and a new episode clears it)
    ///     2b  with acting, the planners that follow their plans at this decision given their plans at the
    ///         decisions since the replan (`actFollowingPlans`) - the plan's offset added to the policy's choice, or,
    ///         in the training's first phase, the plan's action over the policy's - so the physics takes it and the
    ///         record keeps it: every planner at the replan's own decision, those that drew to at every one
    ///
    /// A trainer that records its candidates (`acceptCandidateRecording`) keeps every replan's lookahead, decision by
    /// decision, in its candidates' ring (`stepCandidatesAheadRecorded`), and marks each lookahead's favoured once
    /// the replan has read its scores (`CandidateRecording.complete`).
    ///
    /// THE CANDIDATES ARE LEFT OUT OF EVERY DECISION's OWN PROGRAMS: those run over the trainer's characters alone,
    /// the worlds from its first on (`Counts.first_world`), every dispatch sized to them. Between two replans a
    /// candidate's state is read by nothing - the next replan copies its planner over it - so stepping it would be
    /// work thrown away: 512 candidates beside 1,024 characters are a third of the worlds. A replan runs over every
    /// world.
    ///
    /// And step 1 LABELS the records: a planner's record is labelled where it follows its plan at this decision
    /// (`robotgpu.followsPlanAt`), by the following its counters hold - read after the replan, so it is the very
    /// following step 2b acts on. The books keep the label beside the record (`robot.RecordMoment.labelled`).
    ///
    /// The candidates are the worlds before the trainer's first: the lookahead steps them alone, and the trainer's
    /// characters see only the planners' new actions - a world that is no planner, its record and its books, are
    /// those of the loop without planners.
    ///
    /// WITH A RECORDING (`recording` not null), step 1 also reads back the poses of the characters it names, beside
    /// the counters and at the same wait, and keeps them a decision at a time (`PoseRecording`): each body's motion
    /// through the call, the pose every decision's action is taken from.
    pub fn actTrainerOnDevice(
        sim: *Sim,
        comptime M: type,
        gpa: Allocator,
        trainer: *z.robot_track_resident.Resident(M),
        decisions: u32,
        first_decision_number: u32,
        physics_steps: u32,
        noise: ActingNoise,
        planners: ?TrainerPlanners,
        events: *DeviceEvents,
        recording: ?*PoseRecording,
    ) !void {
        assertf(trainer.device_acting != null, @src(), "the trainer has not accepted device acting", .{});
        const exploration_spread: f32 = noise.exploration_spread;
        const device_acting: *z.robot_track_resident.Resident(M).DeviceActing = &trainer.device_acting.?;
        // The trainer's characters: the worlds from its first on, after any candidates.
        const first_world: u32 = device_acting.first_world;
        const world_count: u32 = @intCast(device_acting.books.envs);
        const worlds_reached: u32 = first_world + world_count;
        assertf(worlds_reached <= sim.counts.world_count, @src(), "characters to world {d} of {d}", .{
            worlds_reached,
            sim.counts.world_count,
        });
        sim.setFeatureNormalizer(trainer.norm.mean, trainer.norm.spread);
        // The policy's inputs hold the root target in their slots, or zeros, as the learner's option says.
        sim.setRootTarget(trainer.options.root_target);
        // Every world's integers as read back - its counters (`requestCounters`), the arena's head zeros, read by
        // nothing here - and the moments made of them: scratch for this call alone.
        const world_integer_count: u32 = sim.worldArenaEnd(.world_u);
        const world_integers: []u32 = try gpa.alloc(u32, world_integer_count);
        defer gpa.free(world_integers);
        @memset(world_integers, 0);
        const moments: []robot.RecordMoment = try gpa.alloc(robot.RecordMoment, world_count);
        defer gpa.free(moments);
        // The characters that followed a plan around the policy at a decision: teacher 2's examples.
        const followers: []u32 = try gpa.alloc(u32, world_count);
        defer gpa.free(followers);
        // The model planner's characters, chosen at a replan, and their clips and frames at a decision.
        const model_states: usize = trainer.slot_owners.len;
        const model_characters: []u32 = try gpa.alloc(u32, model_states);
        defer gpa.free(model_characters);
        const model_clips: []u32 = try gpa.alloc(u32, model_states);
        defer gpa.free(model_clips);
        const model_frames: []u32 = try gpa.alloc(u32, model_states);
        defer gpa.free(model_frames);
        // The model planner's last plans, read at a replan for the funnel: every state's, [state][step][action].
        const model_plan_floats: usize = if (trainer.planner) |planner| planner.mailboxPlanFloats() else 0;
        const model_plan_numbers: []f32 = try gpa.alloc(f32, model_plan_floats);
        defer gpa.free(model_plan_numbers);
        const records_array: @FieldType(robotgpu.WorldStateLayout, "records") = sim.layout.world_f.records;
        const simulator_numbers: z.DeviceField = sim.pipe.deviceField(.world_f);
        // The clip each world is on during a decision, read before it runs, for the trainer's counts.
        const clips_during: []u32 = try gpa.alloc(u32, world_count);
        defer gpa.free(clips_during);
        const counters: robotgpu.WorldIntegersLayout = sim.layout.world_u;
        const judged: bool = exploration_spread == 0;
        // THE SIMULATOR's GRADIENT's WINDOW (`robot_track_resident.SimulatorTeacher`; nablamimic's N4 on the device):
        // an exploring call's decisions are its window's, each one's rows and record kept on the device as it is taken
        // (`keepGivenBefore`, `keepDecisionChoice`, `stepRecordedDecision`), the window walked back after the call
        // (`walkTrainerWindow`). A judged call keeps nothing.
        const rolls_window: bool = trainer.simulator_teacher != null and !judged;
        if (rolls_window) {
            const window_decisions: u32 = trainer.simulator_teacher.?.window.options.decisions;
            assertf(decisions == window_decisions, @src(), "a window of {d} decisions, {d} decisions acted", .{
                window_decisions,
                decisions,
            });
        }
        // How far the pushes' range of speeds has opened, at the training hours the trainer's fleet was told
        // (`robot.PushTop`): 1 throughout for a fleet whose pushes have no line - and whether they have begun, for a
        // fleet whose pushes wait for its training's take-off.
        const push_top_share: f32 = trainer.fleet.pushTopShare();
        const pushes_have_begun: bool = trainer.fleet.pushesHaveBegun();
        const uniform_options: robotgpu.StepOptions = sim.pipe.params.options;
        // THE POSES RECORDED (`PoseRecording`): the span of the characters it names, read whole at each decision beside
        // the counters - its room here, and the recording's room for the call's decisions checked.
        const coordinates_array: @FieldType(robotgpu.WorldStateLayout, "joint_positions") =
            sim.layout.world_f.joint_positions;
        const recorded_span: PoseRecording.Span = if (recording) |recorded| recorded.span() else .{};
        if (recording) |recorded| {
            recorded.decisions_recorded = 0;
            const recorded_count: usize = recorded.worlds.len;
            const room_needed: usize = @as(usize, decisions) * recorded_count * recorded.coordinate_count;
            const span_end: u32 = recorded_span.first + recorded_span.count;
            const among_characters: bool = recorded_count == 0 or
                (recorded_span.first >= first_world and span_end <= worlds_reached);
            const recording_fits: bool = among_characters and recorded.poses.len >= room_needed and
                recorded.coordinate_count <= coordinates_array.stride;
            assertf(recording_fits, @src(), "a recording of worlds {d} to {d} among the characters' {d} to {d}, " ++
                "{d} coordinates a world, {d} numbers of room for {d}", .{
                recorded_span.first,
                span_end,
                first_world,
                worlds_reached,
                recorded.coordinate_count,
                recorded.poses.len,
                room_needed,
            });
        }
        const span_floats: u32 = recorded_span.count * coordinates_array.stride;
        const span_numbers: []f32 = try gpa.alloc(f32, span_floats);
        defer gpa.free(span_numbers);
        // THE DECISIONS' WORLDS: the trainer's characters, from its first on (`Counts.first_world`). The candidates in
        // front of them are stepped by the replans' lookaheads alone: between two replans their state is read by
        // nothing - the next replan copies its planner over it - so a decision leaves them out. Every world again
        // after the call, and for each replan within it.
        defer sim.pipe.params.counts.first_world = 0;
        var decision: u32 = 0;
        while (decision < decisions) : (decision += 1) {
            const decision_number: u32 = first_decision_number + decision;
            // The plans' clock: the decisions since the last replan, 0 at a replan's own decision - none without
            // planners.
            const decisions_since_replan: ?u32 = if (planners) |planners_now|
                decision_number % planners_now.planning.options.replan_interval
            else
                null;
            // 0  The replan, when one is due: from the state the planners are about to act from - before the
            //    counters are read, so the read sees each planner's following as step 2b will act on it. A trainer
            //    that records its candidates runs the lookahead itself, between the replan's halves.
            if (decisions_since_replan == 0) {
                sim.enterTrainerPhase(M, trainer, .replans);
                sim.pipe.params.counts.first_world = 0;
                const planners_now: TrainerPlanners = planners.?;
                const planning: *Planning = planners_now.planning;
                // The plans' form: around the policy outside the first phase - every plan zero at the switch, the
                // policy itself - and the simulator told at every replan.
                const form_now: robot.PlanForm = planFormNow(M, trainer, planning.options);
                if (form_now != planning.form) {
                    planning.planAroundPolicy();
                }
                sim.setPlanForm(planning.form);
                // Around the policy, the planners chosen again when the run asks it: the returns' first moments first.
                const chooses_again: bool = planning.form == .offsets_around_policy and
                    planning.options.trouble_planners > 0;
                if (chooses_again) {
                    const decision_seconds: f32 = trainer.fleet.decisionSeconds();
                    const ways_now: ?*PlannerWays = planners_now.ways;
                    try sim.choosePlanners(gpa, planning, ways_now, first_world, world_count, decision_seconds);
                }
                // Around the policy, when the learner plans through its world model: the funnel's seeds from the model
                // planner's last plans, then its characters for the decisions to come - the physics' planners, and
                // the characters in most trouble after them.
                const model_plans: bool = planning.form == .offsets_around_policy and trainer.planner != null;
                if (model_plans) {
                    if (device_acting.model_characters_chosen) {
                        try trainer.readModelPlans(gpa, model_plan_numbers);
                        const spans: []const u32 = trainer.planner.?.scorer.spans;
                        seedFromModelPlans(planning, first_world, trainer.slot_owners, model_plan_numbers, spans);
                    }
                    try sim.chooseModelCharacters(gpa, planning, first_world, world_count, model_characters);
                    trainer.chooseModelCharacters(model_characters);
                }
                // THE WAYS BACK (`PlannerWays`), where the run's planners choose them: before the copy, where every
                // character stands and which planners choose a way.
                if (planners_now.ways) |ways| {
                    try sim.prepareWays(gpa, planning, ways, first_world, world_count);
                }
                // Its rounds (`PlanningOptions.rounds`): each its lookahead, each recorded as a lookahead of its own
                // and completed once its scores are read. With ways, one round: after its draws, each candidate of
                // a planner that chooses a way is given its code and its way.
                try sim.beginReplan(gpa, planning, planners_now.random);
                if (planners_now.ways) |ways| {
                    const lookahead_steps: u32 = planning.horizon * physics_steps;
                    sim.orderCandidateWays(planning, ways, planners_now.random, lookahead_steps);
                }
                sim.stepTrainerLookahead(M, trainer, planning, physics_steps);
                var round_number: u32 = 1;
                while (round_number < planning.options.rounds) : (round_number += 1) {
                    try sim.chooseRound(gpa, planning);
                    completeTrainerLookahead(M, trainer, planning, null);
                    try sim.beginRound(gpa, planning, planners_now.random, round_number);
                    sim.stepTrainerLookahead(M, trainer, planning, physics_steps);
                }
                try sim.endReplan(gpa, planning, planners_now.random);
                // Each planner that chose a way lives its chosen candidate: that candidate's way begun in its world;
                // the replan's way records scored, then kept with its lookahead's. Every other character coming back
                // is given the rule's way - the ruled half's returns, and the planned half's without a planner.
                if (planners_now.ways) |ways| {
                    try sim.orderChosenWays(gpa, planning, ways);
                    sim.orderRuledWays(planning, ways, first_world, world_count);
                }
                completeTrainerLookahead(M, trainer, planning, planners_now.ways);
            }
            sim.pipe.params.counts.first_world = first_world;
            // 1  The moments, from the counters the last decision left, each planner's record labelled by its
            //    following. Every world records once a decision, so every world's next record has the same index:
            //    the first world's count of records so far. The host waits here for the decision before - and, with a
            //    recording, for the recorded characters' poses beside the counters, both requested before either is
            //    collected.
            sim.enterTrainerPhase(M, trainer, .books);
            var counters_read: Pipe.RangeRequest(.world_u) = try sim.requestCounters(gpa);
            const span_first_number: u32 = coordinates_array.at(recorded_span.first, 0);
            var poses_read: ?Pipe.RangeRequest(.world_f) = if (recorded_span.count > 0)
                try sim.pipe.requestRange(gpa, .world_f, span_first_number, span_floats)
            else
                null;
            const counters_wait_began_ms: f64 = wgpu.nowMs();
            while (!sim.collectCounters(&counters_read, world_integers)) {
                std.atomic.spinLoopHint();
            }
            if (poses_read) |*request| {
                while (!request.collect(span_numbers)) {
                    std.atomic.spinLoopHint();
                }
                recording.?.keep(span_numbers, recorded_span.first, coordinates_array.stride, decision);
            }
            sim.noteWait(counters_wait_began_ms);
            // The last decision of THIS call in the trainer's counts - not one of an earlier call, which counted it.
            if (decision > 0) {
                const counted: CountedDecision = .of(decision_number - 1, uniform_options, sim.counts, push_top_share);
                // `moments` still holds that decision's, labelled where a planner acted from its plan.
                countTrainerDecisions(
                    M,
                    trainer,
                    counters,
                    first_world,
                    world_integers,
                    clips_during,
                    moments,
                    judged,
                    counted,
                    events,
                );
            }
            for (clips_during, 0..) |*clip, world_index| {
                const world: u32 = first_world + _u32(world_index);
                clip.* = world_integers[counters.world_clip.at(world, 0)];
            }
            recordMomentsFrom(sim.layout.world_u, first_world, world_integers, decisions_since_replan, moments);
            const record_index: u64 = device_acting.books.written[0];
            trainer.appendBooksStep(moments);
            // 2  Acting, at the decision's clock - the action given before it kept first, where a window rolls.
            sim.enterTrainerPhase(M, trainer, .acting);
            if (rolls_window) {
                sim.keepGivenBefore(decision);
            }
            const clock: robotgpu.DecisionClock = .{
                .number = decision_number,
                .push_top_share = push_top_share,
                .pushes_have_begun = pushes_have_begun,
                .exploration_spread = exploration_spread,
            };
            // 2b  With it: the flow's correction of the choices, for a learner with a flow actor; the model planner's
            //     decision for its characters, where it plans - their clips and frames as the counters just read hold
            //     them; and the planners that follow their plans: the plan's action over the policy's, or its offset
            //     added to the policy's choice in the flow's place (`actFollowingPlans`).
            var model: ?z.robot_latent_kit.TrackingPlanner(M).RowsDecision = null;
            if (device_acting.model_characters_chosen) {
                for (trainer.slot_owners, model_clips, model_frames) |owner, *clip, *frame| {
                    const world: u32 = first_world + _u32(owner.?);
                    clip.* = world_integers[counters.world_clip.at(world, 0)];
                    frame.* = world_integers[counters.world_frame.at(world, 0)];
                }
                model = trainer.modelPlanningAt(decision_number, model_clips, model_frames);
            }
            const flow: ?z.robot_latent_kit.LatentKit(M).FlowActing = if (device_acting.flow) |flow_part| .{
                .part = flow_part,
                .noise = trainer.flowNoiseAt(decision_number, noise.flow_scale),
            } else null;
            // The characters act through the flow's base (`Resident.baseKit`): the policy the flow corrects and the
            // plans offset, its live weights or their slow average.
            sim.actFollowingPlans(
                M,
                trainer.baseKit(),
                device_acting.rows,
                first_world,
                clock,
                decisions_since_replan,
                flow,
                model,
            );
            // 2c  Teacher 2's examples: every planner that followed its plan at this decision - the records labelled -
            //     its condition and its whole choice into the flow's ring, from the plans' numbers in their form: the
            //     offsets around the policy, or the actions given where the plans are whole actions.
            //     Only the followers whose plans teach (`Planning.judgePlans`): around the policy, those that beat it
            //     by the most.
            if (device_acting.flow_examples != null) {
                var follower_count: usize = 0;
                for (moments, 0..) |moment, env| {
                    if (!moment.labelled) {
                        continue;
                    }
                    const world: u32 = first_world + _u32(env);
                    const plan_teaches: bool = if (planners) |planners_now|
                        planners_now.planning.planTeaches(world)
                    else
                        true;
                    if (!plan_teaches) {
                        continue;
                    }
                    followers[follower_count] = @intCast(env);
                    follower_count += 1;
                }
                const form: robot.PlanForm = sim.pipe.params.options.plan_form;
                const plan_numbers_from: u32 = switch (form) {
                    .offsets_around_policy => sim.layout.world_f.plan_offsets.at(first_world, 0),
                    .whole_actions => sim.layout.world_f.actions.at(first_world, 0),
                };
                const following: []const u32 = followers[0..follower_count];
                trainer.keepFlowExamples(simulator_numbers, plan_numbers_from, form, record_index, following);
            }
            // 3  Each world's record: the state its action was taken from, the action, the frame, the root's pose -
            //    and where its records carry them, the decision's aim as taken and its aim without its noise, its
            //    actions final (`robotgpu.pose_aims_program`).
            sim.runRecordDispatches();
            // 4  The records into the trainer's ring, by one copy on the GPU - and where the trainer keeps a pose ring,
            //    the pose records into it at the same index, by another.
            const records_at: u32 = records_array.at(first_world, 0);
            const record_stride: u32 = records_array.stride;
            const ring_field: z.DeviceField = trainer.data.pipe.deviceField(.ring);
            const ring: *z.robot_latent_kit.RecordRing = &trainer.data.ring;
            ring.appendFromSimulator(ring_field, record_index, simulator_numbers, records_at, record_stride);
            if (trainer.data.pose_ring) |*pose_ring| {
                const pose_records: @FieldType(robotgpu.WorldStateLayout, "pose_records") =
                    sim.layout.world_f.pose_records;
                const poses_at: u32 = pose_records.at(first_world, 0);
                const pose_stride: u32 = pose_records.stride;
                pose_ring.appendFromSimulator(ring_field, record_index, simulator_numbers, poses_at, pose_stride);
            }
            // 5  The decision's physics and what follows it - where a window rolls, the decision's choice and condition
            //    kept, and its physics recorded and its end measured.
            if (rolls_window) {
                sim.keepDecisionChoice(decision);
                sim.stepRecordedDecision(physics_steps, clock, decision);
            } else {
                sim.stepDecision(physics_steps, clock);
            }
        }
        // The call's last decision in the trainer's counts, from the counters it left.
        if (decisions > 0) {
            sim.enterTrainerPhase(M, trainer, .books);
            var last_counters_read: Pipe.RangeRequest(.world_u) = try sim.requestCounters(gpa);
            const last_wait_began_ms: f64 = wgpu.nowMs();
            while (!sim.collectCounters(&last_counters_read, world_integers)) {
                std.atomic.spinLoopHint();
            }
            sim.noteWait(last_wait_began_ms);
            const last_decision_number: u32 = first_decision_number + decisions - 1;
            const last_counted: CountedDecision =
                .of(last_decision_number, uniform_options, sim.counts, push_top_share);
            countTrainerDecisions(
                M,
                trainer,
                counters,
                first_world,
                world_integers,
                clips_during,
                moments,
                judged,
                last_counted,
                events,
            );
        }
        sim.enterTrainerPhase(M, trainer, .other);
    }

    /// THE DECISION's ACTION (`robotgpu.give_program`), after the policy's choice: the exploration, at the clock of
    /// the decision about to be stepped (`robotgpu.DecisionClock`), then the action filter into the actions.
    pub fn giveActions(sim: *Sim, clock: robotgpu.DecisionClock) void {
        clock.applyTo(&sim.pipe.params.options);
        sim.submitDispatches(&robotgpu.give_program);
    }

    /// THE RESETS (`robotgpu.reset_program`), after a decision's end, at the decision's clock
    /// (`robotgpu.DecisionClock`): the decision's pushes, the curriculum's round, then every world whose episode
    /// ended begins another.
    /// Then the observation program again, so a reset world's next action reads its new episode's state.
    pub fn runResets(sim: *Sim, clock: robotgpu.DecisionClock) void {
        clock.applyTo(&sim.pipe.params.options);
        sim.pipe.beginBatch(sim.pipe.params);
        sim.runDispatches(&robotgpu.reset_program);
        sim.runDispatches(&robotgpu.observe_program);
        sim.pipe.endBatch();
    }

    /// A PROGRAM RUN OVER THE CANDIDATES ALONE - the batch's first `candidate_count` worlds - the batch's world count
    /// lowered to theirs for it and restored after, as `stepCandidatesAhead` lowers it for a lookahead.
    fn runOverCandidates(
        sim: *Sim,
        candidate_count: u32,
        comptime dispatches: []const robotgpu.Dispatch,
    ) void {
        const all_worlds_params: @TypeOf(sim.pipe.params) = sim.pipe.params;
        defer sim.pipe.params = all_worlds_params;
        sim.pipe.params.counts.world_count = candidate_count;
        sim.pipe.params.counts.first_world = 0;
        sim.runDispatches(dispatches);
    }

    /// CANDIDATES RUN AHEAD OF THEIR PLANNERS: `decisions` decisions of the batch's first `candidate_count` worlds
    /// alone - the candidates (`robotgpu.isCandidate`) - each following its plan from the plan's decision
    /// `first_plan_decision` on, while every world after them holds exactly as it is. The batch's world count is
    /// lowered to the candidates' for the lookahead and restored after it: every dispatch is sized to it and every
    /// kernel keeps to it, so no other world is touched. A world's step reads its own state alone, so a candidate run
    /// ahead this way ends exactly where it would in the same decisions of every world. Each decision is one
    /// submission (`submitLookaheadDecision`).
    pub fn stepCandidatesAhead(
        sim: *Sim,
        candidate_count: u32,
        first_plan_decision: u32,
        decisions: u32,
        physics_steps: u32,
    ) void {
        const plans_are_whole: bool = sim.pipe.params.options.plan_form == .whole_actions;
        assertf(plans_are_whole, @src(), "a lookahead around the policy acts: stepCandidatesAroundPolicy", .{});
        const all_worlds_params: @TypeOf(sim.pipe.params) = sim.pipe.params;
        const world_count: u32 = all_worlds_params.counts.world_count;
        assertf(candidate_count <= world_count, @src(), "{d} candidates of {d} worlds", .{
            candidate_count,
            world_count,
        });
        defer sim.pipe.params = all_worlds_params;
        sim.pipe.params.counts.world_count = candidate_count;
        sim.pipe.params.counts.first_world = 0;
        var decision: u32 = 0;
        while (decision < decisions) : (decision += 1) {
            const plan_decision: u32 = first_plan_decision + decision;
            sim.pipe.params.options.plan_decision = @floatFromInt(plan_decision);
            sim.submitLookaheadDecision(physics_steps);
        }
    }

    /// CANDIDATES RUN AHEAD AROUND THE POLICY (`robot.PlanForm.offsets_around_policy`): as `stepCandidatesAhead`,
    /// but at each decision the policy chooses for every candidate first - on the kit's rows for them,
    /// `candidate_rows`, one a candidate (`chooseWithKit`) - and the decision then adds each candidate's plan's offset
    /// to its choice and gives it through the action filter, unexplored (`submitLookaheadDecision`). A candidate's
    /// plan of zeros is the policy's own lookahead from its planner's state.
    pub fn stepCandidatesAroundPolicy(
        sim: *Sim,
        comptime M: type,
        kit: z.robot_latent_kit.LatentKit(M),
        candidate_rows: z.robot_latent_kit.LatentKit(M).PolicyRows,
        candidate_count: u32,
        first_plan_decision: u32,
        decisions: u32,
        physics_steps: u32,
    ) void {
        const around_policy: bool = sim.pipe.params.options.plan_form == .offsets_around_policy;
        assertf(around_policy, @src(), "a lookahead of whole-action plans: stepCandidatesAhead", .{});
        assertf(candidate_rows.rows == candidate_count, @src(), "rows for {d} candidates, {d} run ahead", .{
            candidate_rows.rows,
            candidate_count,
        });
        const all_worlds_params: @TypeOf(sim.pipe.params) = sim.pipe.params;
        defer sim.pipe.params = all_worlds_params;
        sim.pipe.params.counts.world_count = candidate_count;
        sim.pipe.params.counts.first_world = 0;
        // A candidate explores by its plan alone, which takes the flow's place.
        sim.pipe.params.options.exploration_spread = 0;
        sim.pipe.params.options.flow_corrections = .disabled;
        const candidates_first: u32 = 0;
        var decision: u32 = 0;
        while (decision < decisions) : (decision += 1) {
            const plan_decision: u32 = first_plan_decision + decision;
            sim.pipe.params.options.plan_decision = @floatFromInt(plan_decision);
            sim.chooseWithKit(M, kit, candidate_rows, candidates_first);
            sim.submitLookaheadDecision(physics_steps);
        }
    }

    /// ONE LOOKAHEAD DECISION SUBMITTED as one batch, over the batch's worlds as the parameters stand: the worlds that
    /// follow their plans given their plans at the plan's decision (`robotgpu.follow_plans`) - whole actions over
    /// what they had, or offsets added to the policy's choice and then given (`robotgpu.give_program`: the action
    /// filter; no exploration for a follower); each world's record - the state the action is taken from, and the
    /// action (`robotgpu.record_rows`); the decision's physics, as `submitDecision` steps it; its end - the
    /// observation, then the judgement - as `submitDecisionEnd`; and each candidate's score
    /// (`robotgpu.score_candidates`). None of an episode's programs: a candidate is no episode of its own - nothing
    /// restarts or pushes it - so a lookahead takes no clock. Returns at once; the GPU works on.
    fn submitLookaheadDecision(sim: *Sim, physics_steps: u32) void {
        const tables_given: bool = sim.counts.reference_feature_frames > 0;
        assertf(tables_given, @src(), "a lookahead's judgement needs the clips' reference tables", .{});
        const around_policy: bool = sim.pipe.params.options.plan_form == .offsets_around_policy;
        sim.pipe.beginBatch(sim.pipe.params);
        sim.runDispatches(&robotgpu.follow_plans_program);
        if (around_policy) {
            sim.runDispatches(&robotgpu.give_program);
        }
        sim.runRecordDispatches();
        sim.runDispatches(&robotgpu.decision_start_program);
        var physics_step: u32 = 0;
        while (physics_step < physics_steps) : (physics_step += 1) {
            sim.runDispatches(&robotgpu.before_step_program);
            sim.runDispatches(&robotgpu.step_program);
            sim.runDispatches(&robotgpu.after_step_program);
        }
        sim.runDispatches(&robotgpu.observe_program);
        sim.runDispatches(&robotgpu.judge_program);
        sim.runDispatches(&robotgpu.score_candidates_program);
        sim.pipe.endBatch();
    }

    /// THE WORLDS THAT FOLLOW THEIR PLANS AT A DECISION (`robotgpu.follow_plans`), over the batch: each given its
    /// plan's action at the plan's decision `plan_decision` - for a planner, the decisions since its replan, its
    /// `robotgpu.PlanFollowing` deciding whether it follows. Called by a trainer after the policy's action is given
    /// (`actWithKit`) and before the decision's record, so the plan's action is the one the physics takes and the
    /// learner keeps; the worlds that do not follow keep the policy's action. The candidates take their plans' actions
    /// too - what they reach before the next replan's copy is discarded.
    pub fn followPlans(sim: *Sim, plan_decision: u32) void {
        const options_before: robotgpu.StepOptions = sim.pipe.params.options;
        defer sim.pipe.params.options = options_before;
        sim.pipe.params.options.plan_decision = @floatFromInt(plan_decision);
        sim.runDispatches(&robotgpu.follow_plans_program);
    }

    /// EVERY PLANNER's PLAN SET TO ITS CURRENT ACTION, held at every knot: a plan to start from where a planner has
    /// none. The actions are read back from the simulator.
    pub fn startPlansFromActions(sim: *Sim, gpa: Allocator, planning: *Planning) !void {
        const actions_array: @FieldType(robotgpu.WorldStateLayout, "actions") = sim.layout.world_f.actions;
        const action: []f32 = try gpa.alloc(f32, planning.action_count);
        defer gpa.free(action);
        // A plan's knots are a tracker's actions: no planner is a world commanded by pose, whose action is a pose
        // command (`robot.PoseCommandWorlds`). The tracking's settings are set before the planners are made.
        const pose_worlds: robot.PoseCommandWorlds = sim.pipe.params.options.poseCommandWorlds();
        for (planning.planners(), 0..) |planner_world, planner_index| {
            const follows_plans: bool = !pose_worlds.holds(planner_world);
            assertf(follows_plans, @src(), "planner {d} is world {d}, commanded by pose: it can follow no plan", .{
                planner_index,
                planner_world,
            });
            var action_read: Pipe.RangeRequest(.world_f) =
                try sim.pipe.requestRange(gpa, .world_f, actions_array.at(planner_world, 0), planning.action_count);
            while (!action_read.collect(action)) {
                std.atomic.spinLoopHint();
            }
            const plan: []f32 = planning.planOf(planner_index);
            var knot: u32 = 0;
            while (knot < planning.knot_count) : (knot += 1) {
                @memcpy(plan[knot * planning.action_count ..][0..planning.action_count], action);
            }
        }
    }

    /// THE PLANNERS CHOSEN AGAIN AT A REPLAN (`robot.PlanningOptions.trouble_planners`): of the characters -
    /// `character_count` worlds from `first_character` - `trouble_planners` become the planners
    /// (`Planning.replacePlanners`), as `choosePlannerCharacters` ranks them: the characters in a return's first
    /// `return_planning_seconds` (decisions of `decision_seconds`), the farthest from their reference first, then the
    /// most in trouble of those holding their reference. Every reading - each character's loss fraction now and a
    /// decision before, its aftermath, its decisions since a loss, its gap from home - is read back here, so the host
    /// waits for the decision before. A character's potential is taken as the device's score kernel takes it: of its
    /// gap, at the plans' discount (`setPlanScore`'s). With ways (`ways`), a return still coming nearer home keeps its
    /// place among the returns planned first past its first moments, and a stuck one gives it up
    /// (`PlannerWays.isProgressing`). The worlds that planned and no longer do follow no plan from here on. A
    /// character commanded by pose - a student's lane (`StepOptions.poseCommandWorlds`) - is never chosen: a plan's
    /// knots are a tracker's actions, so the planners are chosen among the other characters, of which there must be
    /// as many as planners. Memory: scratch from `gpa`, freed before the return.
    pub fn choosePlanners(
        sim: *Sim,
        gpa: Allocator,
        planning: *Planning,
        ways: ?*PlannerWays,
        first_character: u32,
        character_count: u32,
        decision_seconds: f32,
    ) !void {
        const options: PlanningOptions = planning.options;
        const chosen_count: u32 = options.trouble_planners;
        assertf(chosen_count >= 1 and chosen_count <= character_count, @src(), "{d} planners of {d} characters", .{
            chosen_count,
            character_count,
        });
        const troubles: []f32 = try gpa.alloc(f32, character_count);
        defer gpa.free(troubles);
        try sim.readTroubles(gpa, first_character, options.trouble_lookahead_decisions, troubles);
        const integers: robotgpu.WorldIntegersLayout = sim.layout.world_u;
        const aftermath_steps_left: []u32 = try gpa.alloc(u32, character_count);
        defer gpa.free(aftermath_steps_left);
        try sim.readIntegerSingles(gpa, integers.aftermath_steps_left, first_character, aftermath_steps_left);
        const decisions_since_loss: []u32 = try gpa.alloc(u32, character_count);
        defer gpa.free(decisions_since_loss);
        try sim.readIntegerSingles(gpa, integers.steps_since_loss, first_character, decisions_since_loss);
        const gaps_from_home: []robot.ReturnGap = try gpa.alloc(robot.ReturnGap, character_count);
        defer gpa.free(gaps_from_home);
        try sim.readReturnGaps(gpa, first_character, gaps_from_home);
        const readings: []PlannerReading = try gpa.alloc(PlannerReading, character_count);
        defer gpa.free(readings);
        // With ways, which return each character is in - its episode - and whether it plans now: a return's progress
        // is followed for every character, and keeps a planner only for one that has it.
        const episodes: []u32 = try gpa.alloc(u32, character_count);
        defer gpa.free(episodes);
        const plans_now: []bool = try gpa.alloc(bool, character_count);
        defer gpa.free(plans_now);
        @memset(plans_now, false);
        if (ways != null) {
            try sim.readIntegerSingles(gpa, integers.episode_numbers, first_character, episodes);
            for (planning.planners()) |planner_world| {
                const is_a_character: bool = planner_world >= first_character and
                    planner_world - first_character < character_count;
                if (is_a_character) {
                    plans_now[planner_world - first_character] = true;
                }
            }
        }
        const potential: robot.ReturnPotential = options.return_potential;
        const plan_discount: f32 = sim.pipe.params.options.plan_discount;
        for (readings, 0..) |*reading, character| {
            const gap_from_home: robot.ReturnGap = gaps_from_home[character];
            reading.* = .{
                .trouble = troubles[character],
                .in_aftermath = aftermath_steps_left[character] > 0,
                .decisions_since_loss = decisions_since_loss[character],
                .potential = potential.of(gap_from_home, plan_discount, decision_seconds),
            };
            if (ways) |planner_ways| {
                const world: u32 = first_character + _u32(character);
                const progressing: bool =
                    planner_ways.noteProgress(world, episodes[character], reading.*, decision_seconds);
                reading.is_progressing = progressing and plans_now[character];
                // A return of the ruled half is the rule's alone (`robot.ReturnGroup`), as the books count it; and a
                // character on a live get-up is no planner's (`PlannerWays.isOnLiveRise`).
                const is_ruled: bool = planner_ways.fleet.start_groups[character] == .ruled;
                const is_on_live_rise: bool = planner_ways.isOnLiveRise(world, episodes[character]);
                reading.may_plan = !(reading.in_aftermath and is_ruled) and !is_on_live_rise;
            }
        }
        // The planners are chosen among the characters that follow plans: every one but a student's lane, commanded
        // by pose. Every reading above was still made - a lane character's return is followed like any other's.
        const pose_worlds: robot.PoseCommandWorlds = sim.pipe.params.options.poseCommandWorlds();
        const plannable_characters: []u32 = try gpa.alloc(u32, character_count);
        defer gpa.free(plannable_characters);
        const plannable_count: u32 =
            packPlannableReadings(readings, first_character, pose_worlds, plannable_characters);
        assertf(chosen_count <= plannable_count, @src(), "{d} planners of {d} characters that may follow a plan", .{
            chosen_count,
            plannable_count,
        });
        const plannable_readings: []const PlannerReading = readings[0..plannable_count];
        const early_return_decisions: u32 = @round(options.return_planning_seconds / decision_seconds);
        const scores: []f32 = try gpa.alloc(f32, plannable_count);
        defer gpa.free(scores);
        const chosen: []u32 = try gpa.alloc(u32, chosen_count);
        defer gpa.free(chosen);
        choosePlannerCharacters(plannable_readings, early_return_decisions, scores, chosen);
        // Each chosen reading's character, then its world - in increasing order still, as the readings were packed.
        for (chosen) |*chosen_world| {
            const character: u32 = plannable_characters[chosen_world.*];
            chosen_world.* = first_character + character;
        }
        const scratch: []f32 = try gpa.alloc(f32, planning.plans.len);
        defer gpa.free(scratch);
        const dropped: []u32 = try gpa.alloc(u32, planning.planner_worlds.len);
        defer gpa.free(dropped);
        const dropped_count: u32 = planning.replacePlanners(chosen, scratch, dropped);
        for (dropped[0..dropped_count]) |dropped_world| {
            sim.setPlanFollowing(dropped_world, .none);
        }
    }

    /// THE CHARACTERS' GAPS FROM HOME NOW (`robot.ReturnGap`), one a character of `out_gaps.len` from
    /// `first_character`, as the judgement left them at the last decision's end (`robotgpu.judge_tracking`), read
    /// back - the host waits for the decision before. Each world's numbers in `ReturnGap`'s field order, as the device
    /// stores them. Memory: scratch from `gpa`, freed before the return.
    fn readReturnGaps(
        sim: *Sim,
        gpa: Allocator,
        first_character: u32,
        out_gaps: []robot.ReturnGap,
    ) !void {
        const array: @FieldType(robotgpu.WorldStateLayout, "return_gaps") = sim.layout.world_f.return_gaps;
        const count: u32 = @intCast(out_gaps.len);
        const block_floats: u32 = array.stride * count;
        const blocks: []f32 = try gpa.alloc(f32, block_floats);
        defer gpa.free(blocks);
        var gaps_read: Pipe.RangeRequest(.world_f) =
            try sim.pipe.requestRange(gpa, .world_f, array.at(first_character, 0), block_floats);
        const wait_began_ms: f64 = wgpu.nowMs();
        while (!gaps_read.collect(blocks)) {
            std.atomic.spinLoopHint();
        }
        sim.noteWait(wait_began_ms);
        for (out_gaps, 0..) |*gap, world| {
            const world_block: []const f32 = blocks[world * array.stride ..][0..array.stride];
            inline for (@typeInfo(robot.ReturnGap).@"struct".field_names, 0..) |field_name, number| {
                @field(gap, field_name) = world_block[number];
            }
        }
    }

    /// THE CHARACTERS' TROUBLE NOW, one a character of `out_troubles.len` from `first_character`: each one's loss
    /// fraction at the last decision's end projected along its rise from the decision before over
    /// `lookahead_decisions` (`robot.lossFraction`, `robot.projectedHazard`), read back - the host waits for the
    /// decision before. Memory: scratch from `gpa`, freed before the return.
    fn readTroubles(
        sim: *Sim,
        gpa: Allocator,
        first_character: u32,
        lookahead_decisions: f32,
        out_troubles: []f32,
    ) !void {
        const arrays: robotgpu.WorldStateLayout = sim.layout.world_f;
        const now: []f32 = try gpa.alloc(f32, out_troubles.len);
        defer gpa.free(now);
        const before: []f32 = try gpa.alloc(f32, out_troubles.len);
        defer gpa.free(before);
        try sim.readSingles(gpa, arrays.loss_fraction, first_character, now);
        try sim.readSingles(gpa, arrays.previous_loss_fraction, first_character, before);
        for (out_troubles, now, before) |*trouble, fraction, previous_fraction| {
            trouble.* = robot.projectedHazard(fraction, previous_fraction, lookahead_decisions);
        }
    }

    /// THE MODEL PLANNER's CHARACTERS AT A REPLAN, as acting rows (`Resident.chooseModelCharacters`): the physics'
    /// planners first - the model plans for them too, and its plans seed their next replan (the funnel) - then, of the
    /// other characters - `character_count` worlds from `first_character` - those in most trouble, `out_characters`
    /// filled. Memory: scratch from `gpa`, freed before the return.
    pub fn chooseModelCharacters(
        sim: *Sim,
        gpa: Allocator,
        planning: *const Planning,
        first_character: u32,
        character_count: u32,
        out_characters: []u32,
    ) !void {
        const physics_planners: []const u32 = planning.planners();
        assertf(physics_planners.len <= out_characters.len, @src(), "{d} planner states for {d} physics' planners", .{
            out_characters.len,
            physics_planners.len,
        });
        for (out_characters[0..physics_planners.len], physics_planners) |*character, planner_world| {
            character.* = planner_world - first_character;
        }
        const others: []u32 = out_characters[physics_planners.len..];
        if (others.len == 0) {
            return;
        }
        const troubles: []f32 = try gpa.alloc(f32, character_count);
        defer gpa.free(troubles);
        try sim.readTroubles(gpa, first_character, planning.options.trouble_lookahead_decisions, troubles);
        // The physics' planners are taken already: below every other character.
        for (physics_planners) |planner_world| {
            troubles[planner_world - first_character] = -inf(f32);
        }
        mostInTrouble(troubles, others);
    }

    /// THE FUNNEL's SEEDS FOR A REPLAN (`Planning.seeds`): for every physics' planner that was one of the model
    /// planner's states at its last decision (`model_owners`, as acting rows), that state's chosen plan
    /// (`model_plans`, [state][step][action]) as the planner's knots (`modelPlanAsKnots`, the model plan's steps
    /// `spans`); a planner the model did not plan for keeps no seed.
    pub fn seedFromModelPlans(
        planning: *Planning,
        first_character: u32,
        model_owners: []const ?usize,
        model_plans: []const f32,
        spans: []const u32,
    ) void {
        const plan_floats: usize = spans.len * planning.action_count;
        for (planning.planners(), 0..) |planner_world, planner_index| {
            const character: usize = planner_world - first_character;
            const state: ?usize = for (model_owners, 0..) |owner, state_index| {
                const owns_it: bool = if (owner) |held| held == character else false;
                if (owns_it) {
                    break state_index;
                }
            } else null;
            const model_state: usize = state orelse {
                planning.seeded[planner_index] = false;
                continue;
            };
            const model_plan: []const f32 = model_plans[model_state * plan_floats ..][0..plan_floats];
            const seed: []f32 = planning.seedOf(planner_index);
            modelPlanAsKnots(model_plan, spans, planning.action_count, planning.knot_count, planning.horizon, seed);
            planning.seeded[planner_index] = true;
        }
    }

    /// One number a world of `count` worlds from `first_world` - a single-number array's (`array`) - read back into
    /// `out_numbers`. The host waits for the device.
    fn readSingles(
        sim: *Sim,
        gpa: Allocator,
        array: robotgpu.WorldArray(.world_f, .single),
        first_world: u32,
        out_numbers: []f32,
    ) !void {
        const count: u32 = @intCast(out_numbers.len);
        const block_floats: u32 = array.stride * count;
        const blocks: []f32 = try gpa.alloc(f32, block_floats);
        defer gpa.free(blocks);
        var numbers_read: Pipe.RangeRequest(.world_f) =
            try sim.pipe.requestRange(gpa, .world_f, array.at(first_world, 0), block_floats);
        const wait_began_ms: f64 = wgpu.nowMs();
        while (!numbers_read.collect(blocks)) {
            std.atomic.spinLoopHint();
        }
        sim.noteWait(wait_began_ms);
        for (out_numbers, 0..) |*number, world| {
            number.* = blocks[world * array.stride];
        }
    }

    /// The integers of `array`, one a world, for `out_numbers.len` worlds from `first_world`, read back - the host
    /// waits for every dispatch before. `readSingles`, for the world integers. Memory: scratch from `gpa`, freed
    /// before the return.
    fn readIntegerSingles(
        sim: *Sim,
        gpa: Allocator,
        array: robotgpu.WorldArray(.world_u, .single),
        first_world: u32,
        out_numbers: []u32,
    ) !void {
        const count: u32 = @intCast(out_numbers.len);
        const block_integers: u32 = array.stride * count;
        const blocks: []u32 = try gpa.alloc(u32, block_integers);
        defer gpa.free(blocks);
        var integers_read: Pipe.RangeRequest(.world_u) =
            try sim.pipe.requestRange(gpa, .world_u, array.at(first_world, 0), block_integers);
        const wait_began_ms: f64 = wgpu.nowMs();
        while (!integers_read.collect(blocks)) {
            std.atomic.spinLoopHint();
        }
        sim.noteWait(wait_began_ms);
        for (out_numbers, 0..) |*number, world| {
            number.* = blocks[world * array.stride];
        }
    }

    /// A REPLAN's FIRST HALF (`replan`): the candidates copied, their knots given, their scores begun - ready for the
    /// lookahead.
    pub fn beginReplan(
        sim: *Sim,
        gpa: Allocator,
        planning: *Planning,
        random: Random,
    ) !void {
        const candidates_per_planner: u32 = planning.options.candidates_per_planner;
        const horizon: f32 = _f32(planning.horizon);
        const shift: f32 = _f32(planning.options.replan_interval);
        // 1  The candidates.
        try sim.copyWorlds(gpa, planning.copy_sources);
        // 2  Their knots, planner by planner, then every candidate's in one write: the warm start; around the policy,
        //    the policy itself (a plan of zeros); a seeded planner's seed - the model planner's plan, the funnel -
        //    and the rest drawn about the policy (`drawPlan`), never about the warm start, which competes as itself.
        for (planning.planners(), 0..) |_, planner_index| {
            const first_candidate: usize = planning.firstCandidateOf(planner_index);
            const warm_start: []f32 = planning.candidateKnots(first_candidate);
            const plan: []const f32 = planning.planOf(planner_index);
            shiftedPlan(plan, planning.knot_count, planning.action_count, horizon, shift, warm_start);
            const end_candidate: usize = first_candidate + candidates_per_planner;
            var candidate: usize = first_candidate + 1;
            // The baseline - a plan of zeros: the policy itself around the policy, the servo as whole actions -
            // beside the warm start, always: the lookahead measures what it alone does, in the same physics
            // (`judgePlans`); then a seeded planner's seed.
            if (planning.runsBaselineCandidate()) {
                const at_baseline_place: bool = candidate == first_candidate + Planning.baseline_candidate;
                assertf(at_baseline_place, @src(), "the baseline's candidate after the warm start", .{});
                @memset(planning.candidateKnots(candidate), 0);
                candidate += 1;
            }
            const takes_seed: bool = planning.seeded[planner_index] and planning.form == .offsets_around_policy;
            if (takes_seed and candidate < end_candidate) {
                @memcpy(planning.candidateKnots(candidate), planning.seedOf(planner_index));
                candidate += 1;
            }
            planning.seeded[planner_index] = false;
            const first_round_share: f32 = planning.roundSpreadShare(0);
            const about_zero: ?[]const f32 = null;
            while (candidate < end_candidate) : (candidate += 1) {
                drawPlan(
                    random,
                    planning.action_count,
                    planning.offset_count,
                    planning.action_scale,
                    planning.exploration_spread,
                    planning.options.drawing,
                    first_round_share,
                    about_zero,
                    planning.candidateKnots(candidate),
                );
            }
        }
        const first_world: u32 = 0;
        sim.uploadWorldBlocks("plan_knots", first_world, planning.candidate_knots);
        // 3  The lookahead's scores begun.
        sim.beginCandidateScores(planning.candidateCount());
    }

    /// A LATER ROUND's FIRST HALF (`robot.PlanningOptions.rounds`), once the round before has chosen (`chooseRound`):
    /// the candidates copied again from their planners - which have not moved, for a lookahead steps its candidates
    /// alone - and given the round's knots, then their scores begun. Each planner's block:
    ///
    ///     candidate 0        the last round's mean, as the first round's candidate 0 was the warm start
    ///     candidate 1        the baseline, a plan of zeros, as in every round - so the last round's block holds it
    ///                        for the plans' judgement (`Planning.judgePlans`)
    ///     candidates 2 ..    drawn about the last round's mean (`drawPlan`), at the round's share of the first
    ///                        round's spread (`Planning.roundSpreadShare`)
    ///
    /// The last mean competes as a candidate of its own: where a round finds nothing better it weighs the most, and
    /// the plan stays near where it was. With the noise shrinking each round, the plan's numbers settle about the
    /// direction the first round found.
    pub fn beginRound(
        sim: *Sim,
        gpa: Allocator,
        planning: *Planning,
        random: Random,
        round_number: u32,
    ) !void {
        const is_later_round: bool = round_number > 0 and round_number < planning.options.rounds;
        assertf(is_later_round, @src(), "round {d} of {d}: a later round follows the first", .{
            round_number,
            planning.options.rounds,
        });
        const candidates_per_planner: u32 = planning.options.candidates_per_planner;
        const spread_share: f32 = planning.roundSpreadShare(round_number);
        // 1  The candidates, copies of their planners again.
        try sim.copyWorlds(gpa, planning.copy_sources);
        // 2  Their knots: the last mean, the baseline, then the draws about the mean.
        for (planning.planners(), 0..) |_, planner_index| {
            const first_candidate: usize = planning.firstCandidateOf(planner_index);
            const last_mean: []const f32 = planning.planOf(planner_index);
            @memcpy(planning.candidateKnots(first_candidate), last_mean);
            const end_candidate: usize = first_candidate + candidates_per_planner;
            var candidate: usize = first_candidate + 1;
            if (planning.runsBaselineCandidate()) {
                @memset(planning.candidateKnots(candidate), 0);
                candidate += 1;
            }
            while (candidate < end_candidate) : (candidate += 1) {
                drawPlan(
                    random,
                    planning.action_count,
                    planning.offset_count,
                    planning.action_scale,
                    planning.exploration_spread,
                    planning.options.drawing,
                    spread_share,
                    last_mean,
                    planning.candidateKnots(candidate),
                );
            }
        }
        const first_world: u32 = 0;
        sim.uploadWorldBlocks("plan_knots", first_world, planning.candidate_knots);
        // 3  The round's scores begun.
        sim.beginCandidateScores(planning.candidateCount());
    }

    /// A ROUND's CHOICE, after its lookahead: the scores read back, and each planner's plan its candidates' weighted
    /// mean (`Planning.meanPlan`, `candidateWeights`) - the next round's centre, or after the last round the replan's
    /// new plan. The host waits here for the lookahead.
    pub fn chooseRound(sim: *Sim, gpa: Allocator, planning: *Planning) !void {
        try sim.readCandidateScores(gpa, planning.candidate_scores);
        for (planning.planners(), 0..) |_, planner_index| {
            planning.meanPlan(planner_index);
        }
    }

    /// A REPLAN's SECOND HALF (`replan`), after its last round's lookahead: each planner's new plan its candidates'
    /// weighted mean, judged, and given to the planner with how it will follow it.
    pub fn endReplan(
        sim: *Sim,
        gpa: Allocator,
        planning: *Planning,
        random: Random,
    ) !void {
        // 4  The choice: each planner's new plan its last round's weighted mean (`chooseRound`).
        try sim.chooseRound(gpa, planning);
        // 4b Which of the new plans teach: those that beat their baseline by the most.
        planning.judgePlans();
        // 5  The new plans on the device, each in its planner's own knots, and how each planner follows its plan
        //    until the next replan: at every decision at the following share, else at this decision alone
        //    (`robotgpu.PlanFollowing`) - and as whole actions, a plan that does not teach not at all: its records
        //    would label actions no better than the servo's. Planners that act alone follow every plan at every
        //    decision: the plans are their only action. Drawn for every planner after every candidate's knots, so for
        //    a given seed the share changes nothing in the lookahead.
        const acts_alone: bool = planning.options.alone;
        const follows_teaching_plans_alone: bool = planning.form == .whole_actions and !acts_alone;
        for (planning.planners(), planning.teaches[0..planning.planner_count], 0..) |planner_world, teaches, index| {
            const new_plan: []const f32 = planning.planOf(index);
            sim.uploadWorldArray("plan_knots", planner_world, new_plan);
            const uniform_draw: f32 = random.float(f32);
            // A planner that took its best candidate whole lives it whole: every decision of it (`takes_best`).
            const lives_its_best: bool = planning.takes_best[index];
            const follows_every_decision: bool = acts_alone or lives_its_best or
                uniform_draw < planning.options.plan_following_share;
            const follows_at_all: bool = teaches or !follows_teaching_plans_alone;
            const following: robotgpu.PlanFollowing = if (!follows_at_all)
                .none
            else if (follows_every_decision)
                .every_decision
            else
                .first_decision;
            sim.setPlanFollowing(planner_world, following);
        }
    }

    /// A REPLAN's LOOKAHEAD, RECORDED (`replan`'s step 3, between `beginReplan` and `endReplan`):
    ///
    ///     the start      the candidates observed where their copies stand, so the first record is of the state the
    ///                    lookahead starts from - not whatever observation the planner held when it was copied
    ///     each decision  the candidates following their plans as `stepTrainerCandidates` steps them - whole
    ///                    actions, or offsets around the trainer's policy - every candidate's record packed before
    ///                    the decision's physics; then the records copied into the trainer's candidates' ring, at the
    ///                    lookahead's step for the decision (`appendCandidateStep`)
    ///     the end        the candidates' states after the lookahead, packed where they stand: the lookahead's last
    ///                    records, whose state and frame a window reads and whose action none does
    ///
    /// A copy into the ring is queued after the decision that packed its records, and before the next packs over them.
    pub fn stepCandidatesAheadRecorded(
        sim: *Sim,
        comptime M: type,
        trainer: *z.robot_track_resident.Resident(M),
        planning: *const Planning,
        physics_steps: u32,
    ) void {
        const candidate_count: u32 = planning.candidateCount();
        const recording: z.robot_track_resident.CandidateRecording = trainer.candidate_recording.?;
        // The ring holds a block for every planner the planning has room for; the lookahead runs its planners'.
        const candidate_capacity: u32 = planning.candidateCapacity();
        assertf(recording.ring.envs == candidate_capacity, @src(), "a ring of {d} candidates for {d}", .{
            recording.ring.envs,
            candidate_capacity,
        });
        const block_size: u32 = planning.options.candidates_per_planner;
        assertf(recording.candidates_per_planner == block_size, @src(), "blocks of {d} candidates, recorded as {d}", .{
            block_size,
            recording.candidates_per_planner,
        });
        assertf(recording.lookahead_records == planning.horizon + 1, @src(), "a lookahead of {d} decisions in {d}", .{
            planning.horizon,
            recording.lookahead_records,
        });
        // The candidates' record blocks: the batch's first worlds', side by side from the first.
        const records: @FieldType(robotgpu.WorldStateLayout, "records") = sim.layout.world_f.records;
        const simulator_numbers: z.DeviceField = sim.pipe.deviceField(.world_f);
        const records_at: u32 = records.at(0, 0);
        // The start.
        sim.runOverCandidates(candidate_count, &robotgpu.observe_program);
        // Each decision, then its records.
        const one_decision: u32 = 1;
        var plan_decision: u32 = 0;
        while (plan_decision < planning.horizon) : (plan_decision += 1) {
            sim.stepTrainerCandidates(M, trainer, planning, plan_decision, one_decision, physics_steps);
            trainer.appendCandidateStep(simulator_numbers, records_at, records.stride, plan_decision);
        }
        // The end.
        sim.runOverCandidates(candidate_count, &robotgpu.record_program);
        trainer.appendCandidateStep(simulator_numbers, records_at, records.stride, planning.horizon);
    }

    /// A TRAINER's CANDIDATES RUN AHEAD, `decisions` decisions from the plans' decision `first_plan_decision`, in the
    /// plans' form: whole actions (`stepCandidatesAhead`), or offsets around the trainer's policy, which chooses for
    /// every candidate on the rows the trainer keeps for them (`stepCandidatesAroundPolicy`,
    /// `Resident.acceptCandidateActing`).
    pub fn stepTrainerCandidates(
        sim: *Sim,
        comptime M: type,
        trainer: *z.robot_track_resident.Resident(M),
        planning: *const Planning,
        first_plan_decision: u32,
        decisions: u32,
        physics_steps: u32,
    ) void {
        const candidate_count: u32 = planning.candidateCount();
        switch (planning.form) {
            .whole_actions => sim.stepCandidatesAhead(candidate_count, first_plan_decision, decisions, physics_steps),
            .offsets_around_policy => {
                const candidate_rows: ?z.robot_latent_kit.LatentKit(M).PolicyRows =
                    trainer.device_acting.?.candidate_rows;
                assertf(candidate_rows != null, @src(), "plans around the policy need its candidates' rows", .{});
                // The rows of the candidates the lookahead runs: the first of the rows kept for every block.
                var rows_run: z.robot_latent_kit.LatentKit(M).PolicyRows = candidate_rows.?;
                assertf(candidate_count <= rows_run.rows, @src(), "{d} candidates, rows for {d}", .{
                    candidate_count,
                    rows_run.rows,
                });
                rows_run.rows = candidate_count;
                // The candidates' policy is the flow's base, the one their plans are offsets around.
                sim.stepCandidatesAroundPolicy(
                    M,
                    trainer.baseKit(),
                    rows_run,
                    candidate_count,
                    first_plan_decision,
                    decisions,
                    physics_steps,
                );
            },
        }
    }

    /// THE FORM A TRAINER's PLANS TAKE NOW (`robot.PlanForm`): around the policy, but for the training's first phase -
    /// a policy learning from the teacher alone is no anchor, and there the plans are whole actions - and but for
    /// planners that act alone (`robot.PlanningOptions.alone`), whose plans are whole actions throughout: no policy
    /// acts for them to plan around. A run without phases plans around the policy from its first replan.
    fn planFormNow(
        comptime M: type,
        trainer: *const z.robot_track_resident.Resident(M),
        options: PlanningOptions,
    ) robot.PlanForm {
        const whole_actions_now: bool = options.alone or trainer.inPhaseOne();
        return if (whole_actions_now) .whole_actions else .offsets_around_policy;
    }

    /// A TRAINER's ROUND's LOOKAHEAD, between a round's halves (`beginReplan` or `beginRound`, then `chooseRound` or
    /// `endReplan`): its candidates run ahead in the plans' form (`stepTrainerCandidates`), recorded decision by
    /// decision when the trainer keeps its candidates' lookaheads (`stepCandidatesAheadRecorded`).
    fn stepTrainerLookahead(
        sim: *Sim,
        comptime M: type,
        trainer: *z.robot_track_resident.Resident(M),
        planning: *const Planning,
        physics_steps: u32,
    ) void {
        if (trainer.candidate_recording == null) {
            const plans_begin: u32 = 0;
            sim.stepTrainerCandidates(M, trainer, planning, plans_begin, planning.horizon, physics_steps);
            return;
        }
        sim.stepCandidatesAheadRecorded(M, trainer, planning, physics_steps);
    }

    /// A RECORDED LOOKAHEAD COMPLETED, once its round's scores are read (`chooseRound`, `endReplan`): its candidates
    /// ranked and its favoured marked (`CandidateRecording.complete`), the next lookahead's records after it. Nothing
    /// for a trainer that keeps no lookahead.
    fn completeTrainerLookahead(
        comptime M: type,
        trainer: *z.robot_track_resident.Resident(M),
        planning: *const Planning,
        ways: ?*const PlannerWays,
    ) void {
        const recording: *z.robot_track_resident.CandidateRecording =
            if (trainer.candidate_recording) |*recording| recording else return;
        // The replan's way records beside its lookahead's - the row the lookahead completed now takes.
        if (ways) |planner_ways| {
            const row: []track.WayRecord = recording.waysOf(recording.lookaheads_complete);
            assertf(row.len == planner_ways.records.len, @src(), "{d} way records for a row of {d}", .{
                planner_ways.records.len,
                row.len,
            });
            @memcpy(row, planner_ways.records);
        }
        recording.complete(planning.candidate_scores, planning.planner_count);
    }

    /// A REPLAN, for every planner at once - the teacher's round:
    ///
    ///     1  the candidates: each planner's block of the batch's first worlds made copies of it (`copyWorlds`)
    ///     2  their knots: each planner's warm start - its plan moved on by the replan interval (`shiftedPlan`) - its
    ///        first candidate; its baseline, a plan of zeros - the policy itself around the policy, the servo as
    ///        whole actions - its second (`Planning.baseline_candidate`); a seeded planner's seed - the model
    ///        planner's plan, the funnel - after them; the others drawn about the policy, at the characters'
    ///        exploration (`drawPlan`); every candidate's given in one write
    ///     3  the lookahead: the scores begun, then the horizon's decisions, the candidates alone, each following
    ///        its plan, scored as each decision ends (`stepCandidatesAhead`; a trainer's, around its policy too,
    ///        `stepTrainerCandidates`)
    ///     4  the choice: the scores read back, each planner's new plan its candidates' weighted mean
    ///        (`Planning.meanPlan`, `candidateWeights`)
    ///     R  THE LATER ROUNDS (`PlanningOptions.rounds`): for each, the candidates copied again, drawn about the
    ///        last round's mean at a shrinking spread (`beginRound`), run ahead, and their weighted mean the new plan
    ///        (`chooseRound`)
    ///     4b which of the new plans teach (`Planning.judgePlans`), from the last round's block
    ///     5  the new plans given to the planners' own knots, and each planner's draw: whether it follows its plan
    ///        at every decision until the next replan, or at this one alone (`PlanningOptions.plan_following_share`);
    ///        as whole actions, a plan that does not teach followed by no one - unless the planners act alone
    ///        (`PlanningOptions.alone`), who follow every plan at every decision
    ///
    ///     round        0                         1                          2
    ///     drawn about  zeros, spread 1           the mean of round 0, s     the mean of round 1, s^2
    ///     the plan     the mean of round 0  ->   the mean of round 1   ->   the mean of round 2: the replan's
    ///
    /// The planners themselves are not stepped: the lookahead steps the candidates alone, and step 5 writes only the
    /// planners' knots and following. Steps 1 to 3's start are `beginReplan`, a later round's `beginRound` and
    /// `chooseRound`, steps 4b and 5 `endReplan` (with the last round's choice): a trainer that records its candidates'
    /// lookaheads runs each round's lookahead between them itself.
    pub fn replan(
        sim: *Sim,
        gpa: Allocator,
        planning: *Planning,
        random: Random,
        physics_steps: u32,
    ) !void {
        const plans_begin: u32 = 0;
        const candidate_count: u32 = planning.candidateCount();
        try sim.beginReplan(gpa, planning, random);
        sim.stepCandidatesAhead(candidate_count, plans_begin, planning.horizon, physics_steps);
        var round_number: u32 = 1;
        while (round_number < planning.options.rounds) : (round_number += 1) {
            try sim.chooseRound(gpa, planning);
            try sim.beginRound(gpa, planning, random, round_number);
            sim.stepCandidatesAhead(candidate_count, plans_begin, planning.horizon, physics_steps);
        }
        try sim.endReplan(gpa, planning, random);
    }

    /// How world `world` follows its plan from now on (`robotgpu.PlanFollowing`, `robotgpu.follow_plans`): its
    /// `plan_following`. A world commanded by pose follows none (`robot.PoseCommandWorlds`): a plan's knots are a
    /// tracker's actions, which its servo would take for places in its joints' ranges - refused here, the one place
    /// every plan's following is set, whoever chose the planners.
    pub fn setPlanFollowing(
        sim: *Sim,
        world: u32,
        following: robotgpu.PlanFollowing,
    ) void {
        assertf(world < sim.counts.world_count, @src(), "setPlanFollowing: world {d} of {d}", .{
            world,
            sim.counts.world_count,
        });
        const pose_worlds: robot.PoseCommandWorlds = sim.pipe.params.options.poseCommandWorlds();
        const plan_given_to_a_pose_world: bool = following != .none and pose_worlds.holds(world);
        assertf(!plan_given_to_a_pose_world, @src(), "world {d} is commanded by pose: it can follow no plan", .{world});
        const following_array: @FieldType(robotgpu.WorldIntegersLayout, "plan_following") =
            sim.layout.world_u.plan_following;
        const following_value: u32 = @backingInt(following);
        const following_at: usize = following_array.at(world, 0);
        sim.pipe.uploadAt(.world_u, following_at, &.{following_value});
    }

    /// A LOOKAHEAD's SCORES BEGUN (`robotgpu.begin_candidate_scores`), before its first decision: every candidate
    /// of the first `candidate_count` worlds at a score of zero, not yet lost. Apart from `stepCandidatesAhead`, so a
    /// lookahead may be stepped in parts and scored as one.
    pub fn beginCandidateScores(sim: *Sim, candidate_count: u32) void {
        sim.runOverCandidates(candidate_count, &robotgpu.begin_candidate_scores_program);
    }

    /// The first `out_scores.len` worlds' scores (`robotgpu.candidate_scores`), read back: one number a candidate.
    pub fn readCandidateScores(sim: *Sim, gpa: Allocator, out_scores: []f32) !void {
        const first_world: u32 = 0;
        try sim.readSingles(gpa, sim.layout.world_f.candidate_scores, first_world, out_scores);
    }

    /// ONE WHOLE DECISION, as the CPU fleet's `step` is one and the twin's `CpuTwin.stepDecision`: its physics steps
    /// (`submitDecision`), its end - the observation, then the judgement (`submitDecisionEnd`) - then its pushes, the
    /// curriculum's round and its new episodes at the decision's clock, and the observation once more (`runResets`).
    /// The actions are the worlds', given before (`uploadWorldArray`, or `actWithKit`). ONE SUBMISSION: the three
    /// parts are one recording (`Compute.beginRecording`), every dispatch with its own copy of the parameters - the
    /// clock's among them, which the resets change - so the device runs the decision from its first physics step to
    /// its last reset without the host between. Returns at once; the GPU works on. The three parts are three phases
    /// of a round's time (`enterPhase`): the physics, the judgement, the resets.
    pub fn stepDecision(
        sim: *Sim,
        physics_steps: u32,
        clock: robotgpu.DecisionClock,
    ) void {
        sim.pipe.beginRecording();
        sim.enterPhase(.physics);
        sim.submitDecision(physics_steps);
        sim.enterPhase(.judgement);
        sim.submitDecisionEnd();
        sim.enterPhase(.resets);
        sim.runResets(clock);
        sim.pipe.submitRecording();
    }

    /// ONE WHOLE RECORDED DECISION (nablamimic's N3b), as `stepDecision` is one and the twin's
    /// `CpuTwin.stepRecordedDecision`: its physics steps recorded at the window's decision `recorded_decision`
    /// (`submitRecordedDecision`), its end measured where a decision record is kept (`submitRecordedDecisionEnd`),
    /// then its resets at the decision's clock - one submission, as `stepDecision`'s. Returns at once.
    pub fn stepRecordedDecision(
        sim: *Sim,
        physics_steps: u32,
        clock: robotgpu.DecisionClock,
        recorded_decision: u32,
    ) void {
        sim.pipe.beginRecording();
        sim.enterPhase(.physics);
        sim.submitRecordedDecision(physics_steps, recorded_decision);
        sim.enterPhase(.judgement);
        sim.submitRecordedDecisionEnd(recorded_decision);
        sim.enterPhase(.resets);
        sim.runResets(clock);
        sim.pipe.submitRecording();
    }

    /// The head body the judgement measures, or none (robot_track's `Fleet.head`), for the decisions after.
    pub fn setHeadBody(sim: *Sim, head: ?usize) void {
        sim.pipe.params.options.setHeadBody(head);
    }

    /// THE TRACKING TASK's SETTINGS for every world, all of them (`robotgpu.TrackingSettings`), for the decisions
    /// after: the uniform's - the worlds commanded by pose among them, a learner's student's lane - then the
    /// judgement's weights uploaded into the model's table.
    pub fn setTracking(
        sim: *Sim,
        gpa: Allocator,
        settings: robotgpu.TrackingSettings,
    ) !void {
        // A curriculum needs bins: without them the starts would fall back to uniform while the fleet's follow it.
        if (settings.curriculum == .enabled and sim.counts.curriculum_bin_total == 0) {
            return error.CurriculumWithoutBins;
        }
        robotgpu.requirePoseWorldsFit(settings.pose_command_worlds, sim.counts.world_count);
        try robotgpu.applyTrackingSettings(settings, &sim.pipe.params.options);
        sim.setJudgementWeights(settings.judgement);
        // The boxes' numbers, a scratch of this call's own (`gpa`), uploaded and freed.
        const box_numbers: []f32 = try gpa.alloc(f32, 12 * sim.counts.joint_count);
        defer gpa.free(box_numbers);
        robotgpu.rotationBoxNumbers(settings.rotation_boxes, box_numbers);
        sim.pipe.uploadAt(.model_f, sim.layout.model_f.ball_boxes.at(0), box_numbers);
    }

    /// The episode's rules (`robotgpu.EpisodeOptions`), for the decisions after.
    pub fn setEpisodeRules(sim: *Sim, rules: robotgpu.EpisodeOptions) void {
        sim.pipe.params.options.setEpisodeRules(rules);
    }

    /// The judgement's weights - the tracker's reward weights and SuperMimic's scales - uploaded into the model's
    /// table (`robotgpu.judgementNumbers`), for the decisions after.
    pub fn setJudgementWeights(sim: *Sim, weights: robotgpu.JudgementWeights) void {
        var numbers: [robotgpu.judgement_number_count]f32 = undefined;
        robotgpu.judgementNumbers(weights, &numbers);
        sim.pipe.uploadAt(.model_f, sim.layout.model_f.judgement_weights.at(0), &numbers);
    }

    /// Each of `dispatches` added to the batch begun, in order - a dispatch with no invocations for this model left
    /// out.
    fn runDispatches(sim: *Sim, comptime dispatches: []const robotgpu.Dispatch) void {
        // Sized to the batch's worlds, which a lookahead lowers to its candidates' (`stepCandidatesAhead`): the
        // candidates are the batch's first worlds, so their dispatches launch no invocation for any other world.
        const batch_counts: robotgpu.Counts = sim.pipe.params.counts;
        inline for (dispatches) |dispatch| {
            const invocation_count: u32 = robotgpu.invocationCount(dispatch.invocations, batch_counts);
            // A model with none of the elements a dispatch runs over - no sites, say - has no work for it.
            if (invocation_count > 0) {
                sim.pipe.run(dispatch.kernel, invocation_count);
            }
        }
    }

    /// EACH WORLD's RECORD of a decision whose actions are final (`robotgpu.record_program`), into the batch begun -
    /// first, where the records carry them (`robotgpu.Counts.record_pose_command_numbers`), each world's decision
    /// re-expressed as a pose command, the one before kept (`robotgpu.pose_aims_program`): the record reads both.
    fn runRecordDispatches(sim: *Sim) void {
        const records_pose_commands: bool = sim.counts.record_pose_command_numbers > 0;
        if (records_pose_commands) {
            sim.runDispatches(&robotgpu.pose_aims_program);
        }
        sim.runDispatches(&robotgpu.record_program);
    }

    /// World `world`'s numbers of the per-world array `array_name` (a float array of `world_f`) set to `values`, from
    /// its first item, for the steps submitted after - what a test or a page gives each world its own way.
    pub fn uploadWorldArray(
        sim: *Sim,
        comptime array_name: [:0]const u8,
        world: u32,
        values: []const f32,
    ) void {
        const array: @FieldType(robotgpu.WorldStateLayout, array_name) = @field(sim.layout.world_f, array_name);
        // A world's block from its first number - fewer numbers fill its front - never past it into the next world's.
        assertf(values.len <= array.stride, @src(), "uploadWorldArray: {d} numbers into {s}'s block of {d}", .{
            values.len,
            array_name,
            array.stride,
        });
        const first_element: usize = array.offset + world * array.stride;
        sim.pipe.uploadAt(.world_f, first_element, values);
    }

    /// WORLDS MADE COPIES OF OTHERS (`robotgpu.copy_program`): world `w` takes world `sources[w]`'s whole state, and a
    /// world whose entry is null keeps its own. One entry a world. A source must not itself be a copy in the same
    /// call - every copy reads its source while others are written - and a world is never its own source. The table
    /// goes to the device in one write (an image of `copy_source`, allocated from `gpa` for this call alone).
    pub fn copyWorlds(sim: *Sim, gpa: Allocator, sources: []const ?u32) !void {
        const world_count: u32 = sim.counts.world_count;
        assertf(sources.len == world_count, @src(), "copyWorlds: {d} entries for {d} worlds", .{
            sources.len,
            world_count,
        });
        const table: @FieldType(robotgpu.WorldIntegersLayout, "copy_source") = sim.layout.world_u.copy_source;
        const table_image: []u32 = try gpa.alloc(u32, world_count * table.stride);
        defer gpa.free(table_image);
        @memset(table_image, robotgpu.no_copy_source);
        for (sources, 0..) |maybe_source, world_index| {
            const world: u32 = @intCast(world_index);
            const source: u32 = maybe_source orelse continue;
            assertf(source < world_count and source != world, @src(), "copyWorlds: world {d} from {d}", .{
                world,
                source,
            });
            assertf(sources[source] == null, @src(), "copyWorlds: world {d} is both a source and a copy", .{source});
            table_image[world * table.stride] = robotgpu.copySourceEntry(source);
        }
        sim.pipe.uploadAt(.world_u, table.offset, table_image);
        // Every world's entry is read: a copy may land anywhere in the batch.
        const params_before: @TypeOf(sim.pipe.params) = sim.pipe.params;
        defer sim.pipe.params = params_before;
        sim.pipe.params.counts.first_world = 0;
        sim.runDispatches(&robotgpu.copy_program);
    }

    /// THE HOST's WAY ORDERS, between two decisions (`robotgpu.WorldWayOrder`): for each, a way begun in its world -
    /// its reference cut to the way, the reference it leaves kept as its home - or the world sent home again
    /// (robot_track's `Fleet.beginWay`, `returnHome`). Each order's numbers are written into its world's arrays
    /// (`robotgpu.WayOrderNumbers`), then every world's order is carried out and cleared on the device
    /// (`robotgpu.begin_ways`). A way is refused there for a world in a blend, as the fleet refuses it
    /// (`canBeginWay`). At most one order a world.
    pub fn giveWays(sim: *Sim, orders: []const robotgpu.WorldWayOrder) void {
        const integers: robotgpu.WorldIntegersLayout = sim.layout.world_u;
        const state: robotgpu.WorldStateLayout = sim.layout.world_f;
        for (orders) |world_order| {
            const world: u32 = world_order.world;
            assertf(world < sim.counts.world_count, @src(), "giveWays: world {d} of {d}", .{
                world,
                sim.counts.world_count,
            });
            const numbers: robotgpu.WayOrderNumbers = .ofOrder(world_order.order);
            sim.pipe.uploadAt(.world_u, integers.way_command.at(world, 0), &.{numbers.command});
            sim.pipe.uploadAt(.world_u, integers.way_clip.at(world, 0), &.{numbers.clip});
            sim.pipe.uploadAt(.world_u, integers.way_frame.at(world, 0), &.{numbers.frame});
            sim.pipe.uploadAt(.world_f, state.way_speed.at(world, 0), &.{numbers.speed});
            sim.pipe.uploadAt(.world_f, state.way_trajectory.at(world, 0), &numbers.trajectory);
        }
        // Every world's order is read: the orders may be for any worlds of the batch.
        const params_before: @TypeOf(sim.pipe.params) = sim.pipe.params;
        defer sim.pipe.params = params_before;
        sim.pipe.params.counts.first_world = 0;
        sim.runDispatches(&robotgpu.ways_program);
    }

    /// World `world` OBSERVED AGAIN where it stands (`robotgpu.observe_program`), alone: what its policy reads at its
    /// next decision, after its reference was cut to a way between two decisions.
    pub fn observeWorld(sim: *Sim, world: u32) void {
        sim.observeWorlds(world, world + 1);
    }

    /// The worlds from `first_world` up to `end_world` OBSERVED AGAIN where they stand (`robotgpu.observe_program`):
    /// a world whose reference was not cut reads what it read already.
    pub fn observeWorlds(sim: *Sim, first_world: u32, end_world: u32) void {
        const params_before: @TypeOf(sim.pipe.params) = sim.pipe.params;
        defer sim.pipe.params = params_before;
        sim.pipe.params.counts.first_world = first_world;
        sim.pipe.params.counts.world_count = end_world;
        sim.runDispatches(&robotgpu.observe_program);
    }

    /// THE WORLDS' BLOCKS OF ONE ARRAY, read back: the per-world float array `array_name` of `world_f` - each world's
    /// whole block, the array's `stride` numbers, from its first - for the worlds `first_world` up to `first_world +
    /// world_count`, world after world, into `out_blocks`; one request, the host waiting for the decision before.
    /// World w's numbers are then `out_blocks[(w - first_world) * stride ..]`. For what is read now and then - the
    /// coordinates and the velocities of the bodies a live get-up begins from - not at every decision. Memory: the
    /// request's staging with `gpa`, freed before the return.
    pub fn readWorldBlocks(
        sim: *Sim,
        gpa: Allocator,
        comptime array_name: [:0]const u8,
        first_world: u32,
        world_count: u32,
        out_blocks: []f32,
    ) !void {
        const array: @FieldType(robotgpu.WorldStateLayout, array_name) = @field(sim.layout.world_f, array_name);
        const block_floats: u32 = array.stride * world_count;
        const worlds_fit: bool = first_world + world_count <= sim.counts.world_count and
            out_blocks.len == block_floats;
        assertf(worlds_fit, @src(), "{s}: worlds {d} to {d} of {d} into {d} numbers, {d} a world", .{
            array_name,
            first_world,
            first_world + world_count,
            sim.counts.world_count,
            out_blocks.len,
            array.stride,
        });
        var blocks_read: Pipe.RangeRequest(.world_f) =
            try sim.pipe.requestRange(gpa, .world_f, array.at(first_world, 0), block_floats);
        const wait_began_ms: f64 = wgpu.nowMs();
        while (!blocks_read.collect(out_blocks)) {
            std.atomic.spinLoopHint();
        }
        sim.noteWait(wait_began_ms);
    }

    /// The stride of the per-world float array `array_name` of `world_f`: the numbers each world's block holds, what
    /// `readWorldBlocks` reads a world.
    pub fn worldBlockFloats(sim: *const Sim, comptime array_name: [:0]const u8) u32 {
        const array: @FieldType(robotgpu.WorldStateLayout, array_name) = @field(sim.layout.world_f, array_name);
        return array.stride;
    }

    /// WHERE EACH OF `worlds` STANDS AS ITS WAYS ARE CHOSEN (`WayStand`), read back - the host waits for the decision
    /// before. Its root, its head's height and its two contact feet are the bodies the last decision left - `fleet`'s
    /// root, head and feet, the model the device's worlds are; its home's and its way's clips and clocks, its blend and
    /// its aftermath come from its counters and its playheads' numbers. Every request is made before the first is
    /// collected - every world's counters (`requestCounters`), then each array of numbers for every world at once, a
    /// few hundred kilobytes - so the host waits for one round trip. Memory: scratch from `gpa`, freed before the
    /// return.
    pub fn readWayStands(
        sim: *Sim,
        gpa: Allocator,
        fleet: *const track.Fleet,
        worlds: []const u32,
        out_stands: []WayStand,
    ) !void {
        assertf(out_stands.len == worlds.len, @src(), "{d} stands for {d} worlds", .{ out_stands.len, worlds.len });
        const world_count: u32 = sim.counts.world_count;
        const integers_layout: robotgpu.WorldIntegersLayout = sim.layout.world_u;
        const numbers_layout: robotgpu.WorldStateLayout = sim.layout.world_f;
        // Every world's counters (`requestCounters`), where the layout places them; the arena's head zeros, read by
        // nothing here.
        const integer_count: u32 = sim.worldArenaEnd(.world_u);
        const integers: []u32 = try gpa.alloc(u32, integer_count);
        defer gpa.free(integers);
        @memset(integers, 0);
        var integers_read: Pipe.RangeRequest(.world_u) = try sim.requestCounters(gpa);
        // The arrays of numbers it reads, each for every world: their blocks side by side in one allocation.
        const read_names = [_][:0]const u8{
            "body_positions",
            "body_orientations",
            "reference_speed",
            "home_speed",
            "reference_placement",
            "home_placement",
        };
        var block_starts: [read_names.len]usize = undefined;
        var float_count: usize = 0;
        inline for (read_names, &block_starts) |array_name, *block_start| {
            const array: @FieldType(robotgpu.WorldStateLayout, array_name) = @field(numbers_layout, array_name);
            block_start.* = float_count;
            float_count += array.stride * world_count;
        }
        const floats: []f32 = try gpa.alloc(f32, float_count);
        defer gpa.free(floats);
        var floats_read: [read_names.len]Pipe.RangeRequest(.world_f) = undefined;
        inline for (read_names, &floats_read) |array_name, *request| {
            const array: @FieldType(robotgpu.WorldStateLayout, array_name) = @field(numbers_layout, array_name);
            request.* = try sim.pipe.requestRange(gpa, .world_f, array.at(0, 0), array.stride * world_count);
        }
        const wait_began_ms: f64 = wgpu.nowMs();
        while (!sim.collectCounters(&integers_read, integers)) {
            std.atomic.spinLoopHint();
        }
        inline for (read_names, &floats_read, block_starts) |array_name, *request, block_start| {
            const array: @FieldType(robotgpu.WorldStateLayout, array_name) = @field(numbers_layout, array_name);
            const block: []f32 = floats[block_start..][0 .. array.stride * world_count];
            while (!request.collect(block)) {
                std.atomic.spinLoopHint();
            }
        }
        sim.noteWait(wait_began_ms);
        // A world's number of a read array: its index in the array's block, which starts at world 0's first number.
        const Read = struct {
            floats: []const f32,
            fn number(read: @This(), block_start: usize, array_offset: u32, at: u32) f32 {
                return read.floats[block_start + at - array_offset];
            }
            fn vector(read: @This(), block_start: usize, array_offset: u32, at: u32) Vec {
                const first: usize = block_start + at - array_offset;
                return .{ read.floats[first], read.floats[first + 1], read.floats[first + 2], read.floats[first + 3] };
            }
        };
        const read: Read = .{ .floats = floats };
        const positions = numbers_layout.body_positions;
        const orientations = numbers_layout.body_orientations;
        const reference_speeds = numbers_layout.reference_speed;
        const home_speeds = numbers_layout.home_speed;
        const reference_placements = numbers_layout.reference_placement;
        const home_placements = numbers_layout.home_placement;
        const root: u32 = @intCast(fleet.root);
        const head: u32 = @intCast(fleet.head orelse fleet.root);
        for (worlds, out_stands) |world, *stand| {
            // THE BODY: its root's pose, its head's height, its two feet where the task has them.
            const root_position: Vec = read.vector(block_starts[0], positions.offset, positions.at(world, root));
            const root_turn: Quat = read.vector(block_starts[1], orientations.offset, orientations.at(world, root));
            const head_position: Vec = read.vector(block_starts[0], positions.offset, positions.at(world, head));
            var body: track.WayBody = .{
                .root = .{ .pos = root_position, .rot = root_turn },
                .head_height = head_position[2],
            };
            if (fleet.contact_feet) |feet| {
                for (&body.feet, feet) |*foot_place, foot| {
                    const foot_body: u32 = @intCast(foot);
                    foot_place.* = read.vector(block_starts[0], positions.offset, positions.at(world, foot_body));
                }
            }
            // ITS REFERENCE NOW: its clip, playhead and placement - its way's while it follows one, else its home's.
            const reference: track.ClipClock = .{
                .clip = integers[integers_layout.world_clip.at(world, 0)],
                .clock = .{
                    .head = .{
                        .origin = integers[integers_layout.reference_origin.at(world, 0)],
                        .steps = integers[integers_layout.reference_steps.at(world, 0)],
                        .speed = read.number(block_starts[2], reference_speeds.offset, reference_speeds.at(world, 0)),
                    },
                    .placement = placementOfVector(
                        read.vector(block_starts[4], reference_placements.offset, reference_placements.at(world, 0)),
                    ),
                },
            };
            const follows_way: bool = integers[integers_layout.follows_way.at(world, 0)] != 0;
            // HOME, kept apart while the world follows a way: its clip, playhead and placement - never a blend.
            const home: track.ClipClock = if (!follows_way) reference else .{
                .clip = integers[integers_layout.home_clip.at(world, 0)],
                .clock = .{
                    .head = .{
                        .origin = integers[integers_layout.home_origin.at(world, 0)],
                        .steps = integers[integers_layout.home_steps.at(world, 0)],
                        .speed = read.number(block_starts[3], home_speeds.offset, home_speeds.at(world, 0)),
                    },
                    .placement = placementOfVector(
                        read.vector(block_starts[5], home_placements.offset, home_placements.at(world, 0)),
                    ),
                },
            };
            const blend_steps: u32 = integers[integers_layout.blend_steps.at(world, 0)];
            const aftermath_steps_left: u32 = integers[integers_layout.aftermath_steps_left.at(world, 0)];
            stand.* = .{
                .body = body,
                .home = home,
                .way_under_way = if (follows_way) reference else null,
                .is_blending = blend_steps > 0,
                .in_aftermath = aftermath_steps_left > 0,
                .episode = integers[integers_layout.episode_numbers.at(world, 0)],
                .decisions_since_loss = integers[integers_layout.steps_since_loss.at(world, 0)],
                .episode_decisions = integers[integers_layout.episode_steps.at(world, 0)],
            };
        }
    }

    /// A REPLAN's WAYS, BEFORE ITS COPY (`PlannerWays`): where every character stands, read at once
    /// (`readWayStands`, the characters `first_character` on, `character_count` of them) - the planners' stands among
    /// them; which planners choose ways - and so take their chosen candidate whole (`Planning.takes_best`) - and each
    /// one's first candidate a code is drawn for, after its warm start, its baseline and, around the policy, its seed
    /// (`beginReplan`'s order). Every character's commitment is kept while it holds (`commitmentOf`), and dropped
    /// where the character comes back no more: a planner's way and the rule's alike end where the rule ends them
    /// (`orderRuledWays`), so a world that plans no more is not sent home - the rule takes its way on.
    pub fn prepareWays(
        sim: *Sim,
        gpa: Allocator,
        planning: *Planning,
        ways: *PlannerWays,
        first_character: u32,
        character_count: u32,
    ) !void {
        assertf(planning.options.rounds == 1, @src(), "ways in {d} rounds: a way is chosen whole, in one", .{
            planning.options.rounds,
        });
        // Every character's stand, read in one round trip.
        const worlds: []u32 = ways.character_worlds[0..character_count];
        for (worlds, first_character..) |*world, character_world| {
            world.* = @intCast(character_world);
        }
        const stands: []WayStand = ways.character_stands[first_character..][0..character_count];
        try sim.readWayStands(gpa, ways.fleet, worlds, stands);
        for (stands, worlds) |stand, world| {
            const commitment: ?PlannerWays.Commitment =
                if (stand.choosesWay()) ways.commitmentOf(world, stand) else null;
            ways.commitments[world] = commitment;
        }
        // No candidate keeps a way until a commitment says so (`orderCandidateWays`).
        @memset(planning.choice_bonuses, 0);
        for (planning.planners(), 0..) |planner_world, planner_index| {
            const stand: WayStand = ways.character_stands[planner_world];
            ways.stands[planner_index] = stand;
            const chooses_way: bool = stand.choosesWay();
            ways.chooses_way[planner_index] = chooses_way;
            planning.takes_best[planner_index] = chooses_way;
            // The candidates beginReplan gives no draw: the warm start, the baseline, a seed.
            var first_coded: u32 = 1;
            first_coded += @intFromBool(planning.runsBaselineCandidate());
            const takes_seed: bool = planning.seeded[planner_index] and planning.form == .offsets_around_policy;
            first_coded += @intFromBool(takes_seed);
            ways.first_coded[planner_index] = first_coded;
        }
    }

    /// THE RULE's WAYS, after a replan's planners have chosen theirs (`PlannerWays`): every character that comes back
    /// and has no planner - the ruled half's returns, and the planned half's that found no planner free
    /// (`robot.ReturnGroup`) - is given the rule's way (`track.ruledWayFor`), read where it stood at the replan
    /// (`prepareWays`) as the rule reads the kind of way it is committed to: a way of that kind is kept as it plays,
    /// another kind begun, a near character sent home. Each way the rule asks is its commitment, with the code that
    /// reads it (`track.wayCodeOfAsked`), and counted (`PlannerWays.ruled_taken`). The characters given a way are
    /// observed again - all of them at once, observing being the same where nothing changed - so their next decision
    /// reads it.
    pub fn orderRuledWays(
        sim: *Sim,
        planning: *const Planning,
        ways: *PlannerWays,
        first_character: u32,
        character_count: u32,
    ) void {
        const fleet: *const track.Fleet = ways.fleet;
        const planner_worlds: []const u32 = planning.planners();
        var order_count: usize = 0;
        for (first_character..first_character + character_count) |character_world| {
            const world: u32 = @intCast(character_world);
            const stand: WayStand = ways.character_stands[world];
            if (!stand.choosesWay()) {
                continue;
            }
            const has_a_planner: bool = indexOfScalar(u32, planner_worlds, world) != null;
            if (has_a_planner) {
                continue;
            }
            const commitment: ?PlannerWays.Commitment = ways.commitments[world];
            const current: ?track.WayKind = if (commitment) |committed| committed.wayUnderWay() else null;
            const home_state: track.State = ways.homeStateOf(stand);
            const asked: track.RuledWay = track.ruledWayFor(fleet, stand.body, home_state, &ways.menu, current);
            if (asked == .keep) {
                continue;
            }
            const code: track.WayCode =
                track.wayCodeOfAsked(fleet, stand.body, home_state, &ways.menu, ways.coded, asked);
            // The fleet's books are a character's, the worlds' the simulator's: the characters' come after the
            // candidates'.
            const character: usize = world - first_character;
            const start_kind: robot.StartKind = fleet.start_kinds[character];
            ways.ruled_taken.count(&ways.menu, asked, .ruled, start_kind);
            ways.commit(world, stand, asked, code);
            const order: robotgpu.WorldWayOrder = PlannerWays.orderOf(world, stand, asked) orelse continue;
            ways.orders[order_count] = order;
            order_count += 1;
        }
        if (order_count == 0) {
            return;
        }
        sim.giveWays(ways.orders[0..order_count]);
        sim.observeWorlds(first_character, first_character + character_count);
    }

    /// A REPLAN's CANDIDATES GIVEN THEIR WAYS, after `beginReplan` has copied them and drawn their knots: for each
    /// planner that chooses a way, its candidates in the order of its replans (`track.WayReplans`):
    ///
    ///     candidate          at its first choice                  once committed (`PlannerWays.Commitment`)
    ///     0, its warm start  THE RULE's WAY, the code that reads   THE WAY UNDER WAY, KEPT, its code
    ///                        it (`track.wayCodeOfAsked`)
    ///     baseline, seed     as they are: no code, nothing asked  as they are
    ///     the drawn          codes DRAWN WIDE                      the rule's way, where the rule would leave the
    ///                        (`track.drawWideCodes`)               way under way; a share VARYING it - its side
    ///                                                              and kind held; the rest drawn wide
    ///
    /// Each code is held in every knot of its candidate's plan (`holdInKnots`), so the whole plan reads it; the ways
    /// of the drawn and the varied read from their codes (`track.codedWaysFor`). The candidates that keep the way under
    /// way are given the switch's margin as their bonus (`Planning.choice_bonuses`). Each candidate's record is begun
    /// (`track.WayRecord`): where its way came from, what it asks and the code that asks it, the planner's gap from
    /// home, and the gap its way's clock promises `lookahead_steps` physics steps on (`track.wayPromiseFor`). The
    /// knots given again with their codes, the ways begun, and every candidate observed again: its first decision
    /// reads its way.
    pub fn orderCandidateWays(
        sim: *Sim,
        planning: *Planning,
        ways: *PlannerWays,
        random: Random,
        lookahead_steps: u32,
    ) void {
        const candidates_per_planner: u32 = planning.options.candidates_per_planner;
        const fleet: *const track.Fleet = ways.fleet;
        @memset(ways.records, .{});
        var order_count: usize = 0;
        for (planning.planners(), 0..) |planner_world, planner_index| {
            const first_candidate: usize = planning.firstCandidateOf(planner_index);
            const block_ways: []track.RuledWay = ways.ways[first_candidate..][0..candidates_per_planner];
            const block_codes: []track.WayCode = ways.codes[first_candidate..][0..candidates_per_planner];
            const block_records: []track.WayRecord = ways.records[first_candidate..][0..candidates_per_planner];
            @memset(block_ways, .keep);
            @memset(block_codes, .{});
            if (!ways.chooses_way[planner_index]) {
                continue;
            }
            const stand: WayStand = ways.stands[planner_index];
            const first_coded: usize = ways.first_coded[planner_index];
            const commitment: ?PlannerWays.Commitment = ways.commitments[planner_world];
            // THE RULE's WAY, as the rule reads the kind of way the planner is committed to, and the code that reads
            // it.
            const home_state: track.State = ways.homeStateOf(stand);
            const current: ?track.WayKind = if (commitment) |committed| committed.wayUnderWay() else null;
            const ruled: track.RuledWay = track.ruledWayFor(fleet, stand.body, home_state, &ways.menu, current);
            const ruled_code: track.WayCode =
                track.wayCodeOfAsked(fleet, stand.body, home_state, &ways.menu, ways.coded, ruled);
            for (block_records[1..first_coded]) |*record| {
                record.origin = .as_is;
            }
            // THE CANDIDATES' ORIGINS AND CODES, the first choice's or the committed replan's.
            var first_drawn: usize = first_coded;
            if (commitment) |committed| {
                block_codes[0] = committed.code;
                block_records[0].origin = .kept;
                const rule_leaves_the_way: bool = ruled != .keep;
                if (rule_leaves_the_way and first_drawn < candidates_per_planner) {
                    block_ways[first_drawn] = ruled;
                    block_codes[first_drawn] = ruled_code;
                    block_records[first_drawn].origin = .ruled;
                    first_drawn += 1;
                }
                const drawn_count: usize = candidates_per_planner - first_drawn;
                const varied_count: usize = @round(ways.replans.varied_share * _f32(drawn_count));
                const varied_codes: []track.WayCode = block_codes[first_drawn..][0..varied_count];
                for (varied_codes, block_records[first_drawn..][0..varied_count]) |*code, *record| {
                    code.* = .{
                        .side = committed.code.side,
                        .kind = committed.code.kind,
                        .frame = random.floatNorm(f32),
                        .speed = random.floatNorm(f32),
                    };
                    record.origin = .varied;
                }
                const first_wide: usize = first_drawn + varied_count;
                track.drawWideCodes(random, block_codes[first_wide..]);
                for (block_records[first_wide..]) |*record| {
                    record.origin = .drawn;
                }
            } else {
                block_ways[0] = ruled;
                block_codes[0] = ruled_code;
                block_records[0].origin = .ruled;
                track.drawWideCodes(random, block_codes[first_drawn..]);
                for (block_records[first_drawn..]) |*record| {
                    record.origin = .drawn;
                }
            }
            // The ways the drawn and the varied codes choose, from where the planner stands.
            track.codedWaysFor(
                fleet,
                stand.body,
                home_state,
                &ways.menu,
                ways.coded,
                block_codes[first_drawn..],
                block_ways[first_drawn..],
            );
            // Each code held in its candidate's knots; the bonus of the candidates that keep the way under way; the
            // records begun.
            const block_bonuses: []f32 = planning.choice_bonuses[first_candidate..][0..candidates_per_planner];
            const start_gap: robot.ReturnGap = track.bodyGapFrom(fleet, stand.body, home_state);
            for (block_ways, block_codes, block_records, block_bonuses, 0..) |asked, code, *record, *bonus, in_block| {
                if (record.origin != .as_is) {
                    ways.holdInKnots(planning, first_candidate + in_block, code);
                }
                const keeps_the_way: bool =
                    if (commitment) |committed| committed.isKeptBy(&ways.menu, asked) else false;
                bonus.* = if (keeps_the_way) ways.switch_margin else 0;
                record.asked = asked;
                record.code = code;
                record.start_gap = start_gap;
                record.promise = track.wayPromiseFor(
                    fleet,
                    &ways.promise_way_scratch,
                    &ways.promise_home_scratch,
                    stand.body,
                    stand.home,
                    stand.way_under_way,
                    asked,
                    lookahead_steps,
                );
            }
            for (block_ways, 0..) |asked, in_block| {
                const candidate_world: u32 = @intCast(first_candidate + in_block);
                const order: robotgpu.WorldWayOrder = PlannerWays.orderOf(candidate_world, stand, asked) orelse
                    continue;
                ways.orders[order_count] = order;
                order_count += 1;
            }
        }
        // The knots as the codes left them, every candidate's in one write; the ways begun; the candidates observed.
        const first_world: u32 = 0;
        sim.uploadWorldBlocks("plan_knots", first_world, planning.candidate_knots);
        if (order_count > 0) {
            sim.giveWays(ways.orders[0..order_count]);
        }
        sim.runOverCandidates(planning.candidateCount(), &robotgpu.observe_program);
    }

    /// A REPLAN's CHOSEN WAYS, after `endReplan`: each planner that chose a way given its chosen candidate's - the
    /// candidate its plan is (`Planning.takes_best`): its best, those that keep a way under way chosen with their bonus
    /// (`bestWithBonuses`) - in its own world, which is observed again. The chosen way its commitment
    /// (`PlannerWays.commit`); every candidate's record finished - where its lookahead ended, its gap from home and
    /// whether it lost its reference, read back in two requests; its score; the chosen one's marked lived - and the
    /// ways taken counted, and the switches of the committed (`PlannerWays.taken`). From this decision the planner
    /// lives that candidate: the same way from the same state, the same plan at every decision. Memory: the read-backs'
    /// scratch from `gpa`, freed before the return.
    pub fn orderChosenWays(
        sim: *Sim,
        gpa: Allocator,
        planning: *const Planning,
        ways: *PlannerWays,
    ) !void {
        const candidates_per_planner: u32 = planning.options.candidates_per_planner;
        const choosing: []const bool = ways.chooses_way[0..planning.planner_count];
        if (indexOfScalar(bool, choosing, true) == null) {
            return;
        }
        // Where each candidate's lookahead ended: its gap from home, and whether it lost its reference on the way.
        const candidate_count: u32 = planning.candidateCount();
        const end_gaps: []robot.ReturnGap = try gpa.alloc(robot.ReturnGap, candidate_count);
        defer gpa.free(end_gaps);
        try sim.readReturnGaps(gpa, 0, end_gaps);
        const lost_flags: []u32 = try gpa.alloc(u32, candidate_count);
        defer gpa.free(lost_flags);
        try sim.readIntegerSingles(gpa, sim.layout.world_u.candidate_lost, 0, lost_flags);
        var order_count: usize = 0;
        for (planning.planners(), 0..) |planner_world, planner_index| {
            if (!ways.chooses_way[planner_index]) {
                continue;
            }
            const first_candidate: usize = planning.firstCandidateOf(planner_index);
            const block_scores: []const f32 = planning.candidate_scores[first_candidate..][0..candidates_per_planner];
            const block_bonuses: []const f32 = planning.choice_bonuses[first_candidate..][0..candidates_per_planner];
            const block_records: []track.WayRecord = ways.records[first_candidate..][0..candidates_per_planner];
            const chosen: usize = bestWithBonuses(block_scores, block_bonuses);
            for (block_records, first_candidate.., 0..) |*record, candidate, in_block| {
                record.end_gap = end_gaps[candidate];
                record.lost = lost_flags[candidate] != 0;
                record.score = planning.candidate_scores[candidate];
                record.lived = in_block == chosen;
            }
            const asked: track.RuledWay = ways.ways[first_candidate + chosen];
            const code: track.WayCode = ways.codes[first_candidate + chosen];
            const stand: WayStand = ways.stands[planner_index];
            if (ways.commitments[planner_world]) |committed| {
                ways.taken.committed_replans += 1;
                ways.taken.switches += @intFromBool(!committed.isKeptBy(&ways.menu, asked));
            }
            // The fleet's books are a character's: the characters' worlds come after every candidate's.
            const character: usize = planner_world - planning.candidateCapacity();
            const start_kind: robot.StartKind = ways.fleet.start_kinds[character];
            ways.taken.count(&ways.menu, asked, block_records[chosen].origin, start_kind);
            ways.commit(planner_world, stand, asked, code);
            const order: robotgpu.WorldWayOrder = PlannerWays.orderOf(planner_world, stand, asked) orelse continue;
            ways.orders[order_count] = order;
            order_count += 1;
        }
        if (order_count == 0) {
            return;
        }
        sim.giveWays(ways.orders[0..order_count]);
        for (ways.orders[0..order_count]) |given| {
            sim.observeWorld(given.world);
        }
    }

    /// Consecutive worlds' blocks of the per-world array `array_name` (a float array of `world_f`) set to `blocks`,
    /// from world `first_world`'s on, in one write: `blocks` is whole blocks of the array's stride, world after world,
    /// as the arena holds them - padding and all.
    pub fn uploadWorldBlocks(
        sim: *Sim,
        comptime array_name: [:0]const u8,
        first_world: u32,
        blocks: []const f32,
    ) void {
        const array: @FieldType(robotgpu.WorldStateLayout, array_name) = @field(sim.layout.world_f, array_name);
        const whole_blocks: bool = blocks.len % array.stride == 0;
        const block_count: usize = blocks.len / array.stride;
        const within_the_worlds: bool = first_world + block_count <= sim.counts.world_count;
        assertf(whole_blocks and within_the_worlds, @src(), "uploadWorldBlocks: {d} numbers of {s} from world {d}", .{
            blocks.len,
            array_name,
            first_world,
        });
        sim.pipe.uploadAt(.world_f, array.at(first_world, 0), blocks);
    }

    /// THE CURRICULUM's BINS GIVEN TO THE DEVICE, as `fleet` holds them: every bin's return, softmax share, long-run
    /// weight and failure rate, the decision's counts at zero, and each clip's mixture as running sums
    /// (`Fleet.startBinRunningSums`) - seven uploads into the host's window (`robotgpu.HostWindowLayout`). ONCE,
    /// before a run's first decision, or after a caller changes the fleet's bins by hand: from then on the device
    /// folds its own episodes into the bins and refreshes them itself, a kernel each decision
    /// (`robotgpu.curriculum_round`), and the host neither reads nor writes them.
    /// The running sums and the zero counts are this call's scratch, from `gpa`, freed before it returns.
    pub fn uploadStartBins(sim: *Sim, gpa: Allocator, fleet: *const track.Fleet) !void {
        // A fleet without a curriculum has no bins: nothing to give.
        if (fleet.bins_start.len == 0) {
            return;
        }
        const clip_count: usize = fleet.clips.len;
        const same_clips: bool = clip_count == sim.counts.clip_count;
        assertf(same_clips, @src(), "uploadStartBins: a fleet of {d} clips for a simulator of {d}", .{
            clip_count,
            sim.counts.clip_count,
        });
        const bin_total: usize = fleet.bins_start[clip_count];
        const same_bins: bool = bin_total == sim.counts.curriculum_bin_total;
        assertf(same_bins, @src(), "uploadStartBins: a fleet of {d} bins for a simulator of {d}", .{
            bin_total,
            sim.counts.curriculum_bin_total,
        });
        const running_sums: []f32 = try gpa.alloc(f32, bin_total);
        defer gpa.free(running_sums);
        fleet.startBinRunningSums(running_sums);
        // No ending counted yet: the decision's counts start at zero.
        const no_endings: []f32 = try gpa.alloc(f32, bin_total);
        defer gpa.free(no_endings);
        @memset(no_endings, 0);
        const bins: robotgpu.HostWindowLayout = sim.layout.io;
        sim.pipe.uploadAt(.io, bins.bin_returns.at(0), fleet.bin_returns);
        sim.pipe.uploadAt(.io, bins.bin_softmax.at(0), fleet.bin_softmax);
        sim.pipe.uploadAt(.io, bins.bin_history_weights.at(0), fleet.bin_history_weights);
        sim.pipe.uploadAt(.io, bins.bin_failure_rates.at(0), fleet.bin_failure_rates);
        sim.pipe.uploadAt(.io, bins.bin_failed_counts.at(0), no_endings);
        sim.pipe.uploadAt(.io, bins.bin_ended_counts.at(0), no_endings);
        sim.pipe.uploadAt(.io, bins.bin_running_sums.at(0), running_sums);
    }

    /// CLIP `clip_index` OF `fleet` WRITTEN AGAIN into the simulator's tables - a SLOT: a clip whose place among the
    /// clips' frames is fixed at the simulator's making (`robotgpu.packClips`) and whose frames the host rewrites in
    /// place while the run goes on, generated motion in it (the live get-up). The clip keeps its frame count
    /// (`Fleet.madeFrameCount`, asserted) and its frame time; only its frames change, and with them the three tables a
    /// frame has on the device - its coordinates, the reference's half of the observation
    /// (`Fleet.clipReferenceFeatures`) and the reference's bodies for the judgement (`Fleet.clipReferenceBodies`) -
    /// each made as `RunTables` made it and uploaded over the clip's own rows. Its first frame is the frames of every
    /// clip before it at the making, as the packing laid them. A world that plays the clip reads the new frames from
    /// its next step; the fleet's own roots of it are the caller's to refresh (`Fleet.refreshClipRoots`). Scratch from
    /// `gpa`, freed before the return.
    pub fn writeClipFrames(
        sim: *Sim,
        gpa: Allocator,
        fleet: *track.Fleet,
        clip_index: usize,
    ) !void {
        const model: *const robot.Model = fleet.m;
        const clip: *const z.robot_dance.Clip = fleet.clips[clip_index];
        const frame_count: usize = clip.frame_count;
        const made_frames: usize = fleet.madeFrameCount(clip_index);
        assertf(frame_count == made_frames, @src(), "clip {d} rewritten with {d} frames, its tables made for {d}", .{
            clip_index,
            frame_count,
            made_frames,
        });
        const coordinate_count: usize = model.coordinate_count;
        const feature_row: usize = track.localSize(model.body_count);
        const body_row: usize = model.body_count * robot.reference_body_numbers;
        // Its first frame among every clip's: the frames of the clips before it at the making, which is where the
        // fleet's roots of it begin too.
        const first_frame: usize = fleet.clip_root_starts[clip_index];
        const poses: []f32 = try gpa.alloc(f32, frame_count * coordinate_count);
        defer gpa.free(poses);
        const root_numbers: usize = clip.nq - coordinate_count;
        for (0..frame_count) |frame| {
            @memcpy(poses[frame * coordinate_count ..][0..coordinate_count], clip.pose(frame)[root_numbers..]);
        }
        const features: []f32 = try gpa.alloc(f32, frame_count * feature_row);
        defer gpa.free(features);
        const bodies: []f32 = try gpa.alloc(f32, frame_count * body_row);
        defer gpa.free(bodies);
        var scratch_data: robot.Data = try .init(gpa, model);
        defer scratch_data.deinit();
        var scratch_state: track.State = try .init(gpa, model.body_count);
        defer scratch_state.deinit(gpa);
        fleet.clipReferenceFeatures(clip, &scratch_data, &scratch_state, features);
        fleet.clipReferenceBodies(clip, &scratch_data, &scratch_state, bodies);
        const tables: robotgpu.ModelConstantsLayout = sim.layout.model_f;
        const first_number: u32 = @intCast(first_frame * coordinate_count);
        const first_feature: u32 = @intCast(first_frame * feature_row);
        const first_body_number: u32 = @intCast(first_frame * body_row);
        sim.pipe.uploadAt(.model_f, tables.clip_coordinates.at(first_number), poses);
        sim.pipe.uploadAt(.model_f, tables.clip_reference_features.at(first_feature), features);
        sim.pipe.uploadAt(.model_f, tables.clip_reference_bodies.at(first_body_number), bodies);
    }

    /// A RUN's FIRST EPISODES: every world from `first_world` on marked as having finished an episode, then started by
    /// the device's own resets (`robotgpu.new_episodes_program`) at `clock` - its clip and start frame drawn as any
    /// reset draws them, from the curriculum's bins as they were given (`uploadStartBins`) - and observed, so the
    /// first action reads the start's state. The worlds before `first_world` are a planner's candidates, which are
    /// no episodes of their own. Nothing is folded into the curriculum: no episode has ended. The flags are this
    /// call's scratch, from `gpa`.
    pub fn startEveryWorld(
        sim: *Sim,
        gpa: Allocator,
        first_world: u32,
        clock: robotgpu.DecisionClock,
    ) !void {
        const world_count: u32 = sim.counts.world_count;
        assertf(first_world < world_count, @src(), "startEveryWorld: from world {d} of {d}", .{
            first_world,
            world_count,
        });
        // Each started world's flags word, the finished bit alone - one block, the padding of each world's stride
        // zero, as the arena holds it.
        const flags_array: @FieldType(robotgpu.WorldIntegersLayout, "episode_flags") = sim.layout.world_u.episode_flags;
        const started_worlds: u32 = world_count - first_world;
        const flag_words: []u32 = try gpa.alloc(u32, started_worlds * flags_array.stride);
        defer gpa.free(flag_words);
        @memset(flag_words, 0);
        const finished_bit: u32 = robotgpu.episodeFlagBit(.finished);
        var started: u32 = 0;
        while (started < started_worlds) : (started += 1) {
            flag_words[started * flags_array.stride] = finished_bit;
        }
        sim.pipe.uploadAt(.world_u, flags_array.at(first_world, 0), flag_words);
        clock.applyTo(&sim.pipe.params.options);
        sim.pipe.beginBatch(sim.pipe.params);
        sim.runDispatches(&robotgpu.new_episodes_program);
        sim.runDispatches(&robotgpu.observe_program);
        sim.pipe.endBatch();
    }

    /// The tracking task's clip `clip` world `world` follows from now on, and the frame of it the world is at - the
    /// frame its servo aims past (`reference_targets`), which each physics step then advances (`advance_frames`): its
    /// playhead begun at the frame, at the clip's own speed (`robot.ReferencePlayhead`).
    pub fn setWorldClip(sim: *Sim, world: u32, clip: u32, frame: u32) void {
        assertf(clip < sim.counts.clip_count, @src(), "setWorldClip: clip {d} of {d}", .{
            clip,
            sim.counts.clip_count,
        });
        assertf(world < sim.counts.world_count, @src(), "setWorldClip: world {d} of {d}", .{
            world,
            sim.counts.world_count,
        });
        const integers: robotgpu.WorldIntegersLayout = sim.layout.world_u;
        const state: robotgpu.WorldStateLayout = sim.layout.world_f;
        sim.pipe.uploadAt(.world_u, integers.world_clip.at(world, 0), &.{clip});
        sim.pipe.uploadAt(.world_u, integers.world_frame.at(world, 0), &.{frame});
        sim.pipe.uploadAt(.world_u, integers.reference_origin.at(world, 0), &.{frame});
        sim.pipe.uploadAt(.world_u, integers.reference_steps.at(world, 0), &.{0});
        sim.pipe.uploadAt(.world_f, state.reference_speed.at(world, 0), &.{1});
        sim.pipe.uploadAt(.world_f, state.reference_phase.at(world, 0), &.{0});
        // The clip where it was captured, and no blend.
        const no_placement: robot.ReferencePlacement = .{};
        const placement_numbers = [4]f32{
            no_placement.turn_z,
            no_placement.turn_w,
            no_placement.offset_x,
            no_placement.offset_y,
        };
        sim.pipe.uploadAt(.world_f, state.reference_placement.at(world, 0), &placement_numbers);
        sim.pipe.uploadAt(.world_u, integers.blend_steps.at(world, 0), &.{0});
    }

    /// Whether each limb's servo is at the stiffness its world's action gives it, for the steps submitted after.
    pub fn setLimbStiffness(sim: *Sim, limb_stiffness: robotgpu.Switch) void {
        sim.pipe.params.options.setLimbStiffness(limb_stiffness);
    }

    /// THE FILTER's SHARES (robot_track's `action_filter` and `stiffnessFilter`): how far each world's applied action
    /// moves toward its policy's before each physics step, for the decisions submitted after - the joints' offsets by
    /// the first, the limbs' stiffnesses by the second; 1 is no filter.
    pub fn setActionFilter(sim: *Sim, offsets_factor: f32, stiffness_factor: f32) void {
        sim.pipe.params.options.setActionFilter(offsets_factor, stiffness_factor);
    }

    /// How far one unit of a world's action reaches, in radians (robot_track's `action_scale`), for the decisions
    /// submitted after.
    pub fn setActionScale(sim: *Sim, scale: f32) void {
        sim.pipe.params.options.setActionScale(scale);
    }

    /// THE FLOOR every world stands on, for the steps submitted after: a plane facing up at the height of
    /// `ground.plane.point`, with its friction and margin (`robot.Floor`) - the floor of robot.zig's
    /// `pushFloorContacts`, its contacts made on the device by `floor_contacts`. The device's floor is horizontal: a
    /// plane facing any other way is refused.
    pub fn setFloor(sim: *Sim, ground: robot.Floor) error{FloorNotHorizontal}!void {
        try sim.pipe.params.options.setFloor(ground);
    }

    /// THE SERVO every world is driven by, for the steps submitted after: robot.zig's law (`robot.servoTorques`) with
    /// `law`'s spring and bound, toward rest or toward motion (`mode`) - its targets each world's `servo_targets` and,
    /// toward motion, `servo_target_velocities` (`uploadWorldArray`); its torques the worlds' applied forces. The
    /// tracking task's root assist is the CPU tracker's alone: the device has none.
    pub fn setServo(sim: *Sim, law: robot.ServoLaw, mode: robotgpu.ServoMode) void {
        sim.pipe.params.options.setServo(law, mode);
    }

    /// World `world`'s position coordinates set to `coordinates` (`coordinate_count` of them) - its joints' angles and
    /// distances, a free body's position and quaternion - for the steps submitted after. A world posed anew, rather
    /// than stepped there, should also forget its warm start (`forgetWarmStart`), as robot.zig's `Data` does.
    pub fn uploadWorldPositions(sim: *Sim, world: u32, coordinates: []const f32) void {
        sim.uploadWorldArray("joint_positions", world, coordinates);
    }

    /// World `world`'s warm start forgotten, for the steps submitted after - its next solve starting from its free
    /// acceleration, as a new world's does (robot.zig's `Data.forgetWarmStart`). For a world posed anew: the last
    /// pose's answer is no candidate for a different one.
    pub fn forgetWarmStart(sim: *Sim, world: u32) void {
        const zeros: [robotgpu.max_newton_dofs]f32 = @splat(0);
        sim.uploadWorldArray("warmstart_accelerations", world, zeros[0..sim.counts.dof_count]);
    }

    /// How many words `requestOverflow` brings back - the length its destination must have.
    pub fn overflowWordCount(sim: *const Sim) u32 {
        return sim.layout.world_u.overflow.stride * sim.counts.world_count;
    }

    /// EVERY WORLD'S OVERFLOW WORD, requested after the steps submitted so far: collected later into
    /// `overflowWordCount` words (`RangeRequest`), then read world by world (`overflowOf`). A word's bits name the
    /// capacities that world ran past in the step; zero is a step that fitted.
    pub fn requestOverflow(sim: *Sim, gpa: Allocator) Allocator.Error!Pipe.RangeRequest(.world_u) {
        const first_word: u32 = sim.layout.world_u.overflow.offset;
        const word_count: u32 = sim.overflowWordCount();
        return sim.pipe.requestRange(gpa, .world_u, first_word, word_count);
    }

    /// World `world`'s overflow word, from the words a collected `requestOverflow` brought back.
    pub fn overflowOf(sim: *const Sim, collected: []const u32, world: u32) u32 {
        const stride: u32 = sim.layout.world_u.overflow.stride;
        return collected[world * stride];
    }
};

/// A FLOOR `depth` above the lowest point of `model` posed at `coordinates`, so its lowest geoms stand that far into
/// it - found with robot.zig, under a floor high above everything, where each contact's distance is how far its geom's
/// lowest point lies below that floor. For the checks that compare a step on the floor, device against twin.
pub fn floorUnderLowestPoint(
    gpa: Allocator,
    model: *const robot.Model,
    coordinates: []const f32,
    depth: f32,
) !robot.Floor {
    var data: robot.Data = try .init(gpa, model);
    defer data.deinit();
    @memcpy(data.joint_positions, coordinates);
    robot.kinematics(model, &data);
    const probe_height: f32 = 10.0;
    const up: robot.Vec = .{ 0, 0, 1, 0 };
    const probe: robot.Floor = .{ .plane = .{ .point = .{ 0, 0, probe_height, 0 }, .normal = up } };
    try robot.pushFloorContacts(model, &data, probe);
    var lowest_distance: f32 = 0;
    for (data.contacts[0..data.contact_count]) |contact| {
        lowest_distance = @min(lowest_distance, contact.distance);
    }
    const floor_height: f32 = probe_height + lowest_distance + depth;
    const ground: robot.Floor = .{ .plane = .{ .point = .{ 0, 0, floor_height, 0 }, .normal = up } };
    return ground;
}

/// How many of `twin`'s rows, over every world, are of `kind` - read from the twin's own arrays, this process's memory
/// - so a check can say how many of the rows it compared were, say, the floor's contacts'.
pub fn countRowsOfKind(twin: *const Sim, kind: robot.ConstraintKind) u32 {
    const kinds: robotgpu.WorldArray(.world_u, .constraint_rows) = twin.layout.world_u.constraint_row_kind;
    const kind_number: u32 = @backingInt(kind);
    var rows_of_kind: u32 = 0;
    var world: u32 = 0;
    while (world < twin.counts.world_count) : (world += 1) {
        const row_count: u32 = twin.layout.world_u.constraint_row_count.load(world, 0);
        var row: u32 = 0;
        while (row < row_count) : (row += 1) {
            rows_of_kind += @intFromBool(kinds.load(world, row) == kind_number);
        }
    }
    return rows_of_kind;
}

/// THE CONSTRAINT CHECK'S SCENE, one world of it: every limited joint at one of five places along its range - past
/// the lower end, inside its margin, free, inside the upper margin, past the upper end - chosen by world and joint, so
/// that the worlds between them meet every case, and every dof moving at a rate set by world and dof. `coordinates`
/// holds the model's coordinates, `rates` its dofs.
pub fn poseAroundLimits(
    model: *const robot.Model,
    world: u32,
    coordinates: []f32,
    rates: []f32,
) void {
    @memcpy(coordinates, model.reference_joint_positions);
    for (model.joint_range, 0..) |range_or_none, joint| {
        const range: [2]f32 = range_or_none orelse continue;
        const margin: f32 = model.joint_limit_margin[joint];
        const places: [5]f32 = .{
            range[0] - 0.02,
            range[0] + 0.5 * margin,
            0.5 * (range[0] + range[1]),
            range[1] - 0.5 * margin,
            range[1] + 0.03,
        };
        const place_index: usize = (world + joint) % places.len;
        coordinates[model.joint_first_coordinate[joint]] = places[place_index];
    }
    for (rates, 0..) |*rate, index| {
        const dof_factor: f32 = @floatFromInt(index % 7 + 1);
        const world_factor: f32 = @floatFromInt(world % 4 + 1);
        rate.* = 0.05 * dof_factor * world_factor;
    }
}

/// One array of the constraint program's, and how far the device may be from the twin in it (`largestGapEpsilons`).
pub const ConstraintArrayBar = struct {
    arena: robotgpu.Arena,
    name: [:0]const u8,
    layout: Shape,
    bar_epsilons: f32,

    /// How the array's numbers sit in a world's block: one a row, a row of dofs, a row of Jacobian slots - each
    /// compared only for the world's rows - or one a dof, compared whole.
    pub const Shape = enum { a_number_a_row, a_row_of_dofs, a_row_of_slots, a_number_a_dof };
};

/// The constraint program's arrays and their bars, from the gaps measured on lavapipe - the humanoid on its limits and
/// its floor - with room for other GPUs' rounding: the rows' violations and velocities a few epsilons; their Jacobians
/// a limit's +1 or -1 exactly and a contact's from its geometry (each dof's motion carried to the point: 2 measured),
/// so 16; what passes through a solve with the mass matrix's factor - M^-1 J^T, the rows' inertias, their
/// regularisers - the step's solve's bar. A ROW's TARGET ACCELERATION is built from none of those: it is
/// `-damping * velocity - stiffness * impedance * violation`, so the rounding of its two inputs arrives multiplied -
/// by about 105 and 2,600 with the default softness - and its bar is what the velocity's and the violation's bars
/// become through it: 105 x 16 + 2,600 x 4, about 12,200 (336 measured on lavapipe, 1,300 on an RTX 5070; a test of
/// vk-host-test holds the bar to that sum). Newton's answer on top. Of
/// that answer, the joint forces and accelerations (J^T f: 44 and 84 measured) keep the solve's bar, while each row's
/// own force is held to a wider one (11,399 measured): a contact's four pyramid edges can trade force among themselves
/// for nearly the same push on the robot, so how a contact's force splits across them is only weakly determined -
/// unique by the rows' softness, but barely - and two engines agreeing on the push can differ more on the split.
pub const constraint_array_bars = [_]ConstraintArrayBar{
    .{ .arena = .efc_f, .name = "constraint_violation", .layout = .a_number_a_row, .bar_epsilons = 4 },
    .{ .arena = .efc_f, .name = "constraint_jacobian_values", .layout = .a_row_of_slots, .bar_epsilons = 16 },
    .{
        .arena = .efc_f,
        .name = "constraint_inverse_inertia_jacobian",
        .layout = .a_row_of_dofs,
        .bar_epsilons = 1024,
    },
    .{ .arena = .efc_f, .name = "constraint_inertia", .layout = .a_number_a_row, .bar_epsilons = 1024 },
    .{ .arena = .efc_f, .name = "constraint_velocity", .layout = .a_number_a_row, .bar_epsilons = 16 },
    .{ .arena = .efc_f, .name = "constraint_regularizer", .layout = .a_number_a_row, .bar_epsilons = 1024 },
    .{ .arena = .efc_f, .name = "constraint_target_acceleration", .layout = .a_number_a_row, .bar_epsilons = 16384 },
    .{ .arena = .efc_f, .name = "constraint_force", .layout = .a_number_a_row, .bar_epsilons = 32768 },
    .{ .arena = .world_f, .name = "joint_accelerations", .layout = .a_number_a_dof, .bar_epsilons = 4096 },
    .{ .arena = .world_f, .name = "constraint_joint_forces", .layout = .a_number_a_dof, .bar_epsilons = 4096 },
};

/// What a comparison of the constraint program found (`ConstraintComparison`): each array's largest gap, whether the
/// rows' integers agree, how much was solved, and in how many worlds Newton's rounds differ - its stops are thresholds,
/// which rounding could cross a round sooner or later on some device, so the rounds are reported, not required equal.
pub const ConstraintVerdict = struct {
    gaps_epsilons: [constraint_array_bars.len]f32 = @splat(0),
    integers_agree: bool = true,
    rows_compared: u32 = 0,
    device_rounds: u32 = 0,
    twin_rounds: u32 = 0,
    worlds_rounds_differ: u32 = 0,
    largest_rounds_difference: u32 = 0,

    /// The array whose gap is the largest share of its own bar - an index into `constraint_array_bars`.
    pub fn worstArray(verdict: ConstraintVerdict) usize {
        var worst: usize = 0;
        var worst_share: f32 = 0;
        for (constraint_array_bars, verdict.gaps_epsilons, 0..) |array_bar, gap, index| {
            const share: f32 = gap / array_bar.bar_epsilons;
            if (share > worst_share) {
                worst_share = share;
                worst = index;
            }
        }
        return worst;
    }

    /// Whether the integers agree and every array came within its bar.
    pub fn agrees(verdict: ConstraintVerdict) bool {
        if (!verdict.integers_agree) {
            return false;
        }
        for (constraint_array_bars, verdict.gaps_epsilons) |array_bar, gap| {
            if (gap > array_bar.bar_epsilons) {
                return false;
            }
        }
        return true;
    }
};

/// THE CONSTRAINT PROGRAM, DEVICE AGAINST TWIN: its arrays requested from two Sims - one on a device, one on the CPU
/// twin - after a step submitted on both (`Sim.submitStep`, the constraint program inside it), collected as each copy
/// arrives, and compared. It never waits, so a page collects once a frame and a test collects in a loop - as
/// `StepComparison`:
///
///     the integers    each world's row count, each row's candidate, its Jacobian's dofs and their count - exactly;
///                     Newton's rounds, counted
///     the numbers     each row's quantities for the world's rows only, the dof arrays whole - each against its bar
pub const ConstraintComparison = struct {
    const IntegerWidth = enum { one_a_row, slots_a_row, one_a_world };
    const IntegerArray = struct { name: [:0]const u8, width: IntegerWidth };
    const integer_arrays = [_]IntegerArray{
        .{ .name = "constraint_row_source", .width = .one_a_row },
        .{ .name = "constraint_jacobian_nonzero_count", .width = .one_a_row },
        .{ .name = "constraint_jacobian_dofs", .width = .slots_a_row },
        .{ .name = "newton_iterations", .width = .one_a_world },
    };
    const float_count: usize = constraint_array_bars.len;

    /// A request for floats from either arena the constraint program writes them to.
    const FloatRequest = union(enum) {
        efc_f: Pipe.RangeRequest(.efc_f),
        world_f: Pipe.RangeRequest(.world_f),

        fn collect(float_request: *FloatRequest, numbers: []f32) bool {
            return switch (float_request.*) {
                .efc_f => |*pending| pending.collect(numbers),
                .world_f => |*pending| pending.collect(numbers),
            };
        }
        fn discard(float_request: *FloatRequest) void {
            switch (float_request.*) {
                .efc_f => |*pending| pending.discard(),
                .world_f => |*pending| pending.discard(),
            }
        }
    };

    world_count: u32,
    dof_count: u32,
    row_nonzero_capacity: u32,
    count_stride: u32 = 0,
    device_counts_request: ?Pipe.RangeRequest(.world_u) = null,
    twin_counts_request: ?Pipe.RangeRequest(.world_u) = null,
    device_counts: []u32 = &.{},
    twin_counts: []u32 = &.{},
    integer_strides: [integer_arrays.len]u32 = @splat(0),
    device_integer_requests: [integer_arrays.len]?Pipe.RangeRequest(.world_u) = @splat(null),
    twin_integer_requests: [integer_arrays.len]?Pipe.RangeRequest(.world_u) = @splat(null),
    device_integers: [integer_arrays.len][]u32 = @splat(&.{}),
    twin_integers: [integer_arrays.len][]u32 = @splat(&.{}),
    float_strides: [float_count]u32 = @splat(0),
    device_float_requests: [float_count]?FloatRequest = @splat(null),
    twin_float_requests: [float_count]?FloatRequest = @splat(null),
    device_floats: [float_count][]f32 = @splat(&.{}),
    twin_floats: [float_count][]f32 = @splat(&.{}),
    compared: bool = false,
    verdict: ConstraintVerdict = .{},

    /// Floats of `arena`, `count` of them from `offset`, requested from `sim`.
    fn requestFloats(
        gpa: Allocator,
        sim: *Sim,
        comptime arena: robotgpu.Arena,
        offset: u32,
        count: u32,
    ) Allocator.Error!FloatRequest {
        return switch (arena) {
            .efc_f => .{ .efc_f = try sim.pipe.requestRange(gpa, .efc_f, offset, count) },
            .world_f => .{ .world_f = try sim.pipe.requestRange(gpa, .world_f, offset, count) },
            else => @compileError("the constraint check compares the floats of efc_f and world_f"),
        };
    }

    /// Every array requested from `device_sim` and `twin_sim`, its buffers allocated from `gpa` and owned by the
    /// comparison until `deinit`.
    pub fn request(
        gpa: Allocator,
        device_sim: *Sim,
        twin_sim: *Sim,
    ) Allocator.Error!ConstraintComparison {
        const world_count: u32 = device_sim.counts.world_count;
        var comparison: ConstraintComparison = .{
            .world_count = world_count,
            .dof_count = device_sim.counts.dof_count,
            .row_nonzero_capacity = device_sim.counts.row_nonzero_capacity,
        };
        errdefer comparison.deinit(gpa);
        const counts_array: @FieldType(robotgpu.WorldIntegersLayout, "constraint_row_count") =
            device_sim.layout.world_u.constraint_row_count;
        const counts_length: u32 = counts_array.stride * world_count;
        comparison.count_stride = counts_array.stride;
        comparison.device_counts = try gpa.alloc(u32, counts_length);
        comparison.twin_counts = try gpa.alloc(u32, counts_length);
        comparison.device_counts_request =
            try device_sim.pipe.requestRange(gpa, .world_u, counts_array.offset, counts_length);
        comparison.twin_counts_request =
            try twin_sim.pipe.requestRange(gpa, .world_u, counts_array.offset, counts_length);
        inline for (integer_arrays, 0..) |integer_array, index| {
            const array: @FieldType(robotgpu.WorldIntegersLayout, integer_array.name) =
                @field(device_sim.layout.world_u, integer_array.name);
            const number_count: u32 = array.stride * world_count;
            comparison.integer_strides[index] = array.stride;
            comparison.device_integers[index] = try gpa.alloc(u32, number_count);
            comparison.twin_integers[index] = try gpa.alloc(u32, number_count);
            comparison.device_integer_requests[index] =
                try device_sim.pipe.requestRange(gpa, .world_u, array.offset, number_count);
            comparison.twin_integer_requests[index] =
                try twin_sim.pipe.requestRange(gpa, .world_u, array.offset, number_count);
        }
        inline for (constraint_array_bars, 0..) |array_bar, index| {
            const ArenaLayout: type = @FieldType(robotgpu.Layout, @tagName(array_bar.arena));
            const arena_layout: ArenaLayout = @field(device_sim.layout, @tagName(array_bar.arena));
            const array: @FieldType(ArenaLayout, array_bar.name) = @field(arena_layout, array_bar.name);
            const number_count: u32 = array.stride * world_count;
            comparison.float_strides[index] = array.stride;
            comparison.device_floats[index] = try gpa.alloc(f32, number_count);
            comparison.twin_floats[index] = try gpa.alloc(f32, number_count);
            comparison.device_float_requests[index] =
                try requestFloats(gpa, device_sim, array_bar.arena, array.offset, number_count);
            comparison.twin_float_requests[index] =
                try requestFloats(gpa, twin_sim, array_bar.arena, array.offset, number_count);
        }
        return comparison;
    }

    /// Requests still pending given up; the buffers freed.
    pub fn deinit(comparison: *ConstraintComparison, gpa: Allocator) void {
        if (comparison.device_counts_request) |*pending| {
            pending.discard();
        }
        if (comparison.twin_counts_request) |*pending| {
            pending.discard();
        }
        for (&comparison.device_integer_requests, &comparison.twin_integer_requests) |*device_request, *twin_request| {
            if (device_request.*) |*pending| {
                pending.discard();
            }
            if (twin_request.*) |*pending| {
                pending.discard();
            }
        }
        for (&comparison.device_float_requests, &comparison.twin_float_requests) |*device_request, *twin_request| {
            if (device_request.*) |*pending| {
                pending.discard();
            }
            if (twin_request.*) |*pending| {
                pending.discard();
            }
        }
        gpa.free(comparison.device_counts);
        gpa.free(comparison.twin_counts);
        for (comparison.device_integers, comparison.twin_integers) |device_integers, twin_integers| {
            gpa.free(device_integers);
            gpa.free(twin_integers);
        }
        for (comparison.device_floats, comparison.twin_floats) |device_floats, twin_floats| {
            gpa.free(device_floats);
            gpa.free(twin_floats);
        }
    }

    /// Whatever has arrived, collected; true once everything has and the arrays have been compared (`verdict`). Every
    /// request is collected on every call, so one still on its way keeps none of the others waiting.
    pub fn collect(comparison: *ConstraintComparison) bool {
        if (comparison.compared) {
            return true;
        }
        var all_arrived: bool = true;
        if (comparison.device_counts_request) |*pending| {
            if (pending.collect(comparison.device_counts)) {
                comparison.device_counts_request = null;
            }
        }
        if (comparison.twin_counts_request) |*pending| {
            if (pending.collect(comparison.twin_counts)) {
                comparison.twin_counts_request = null;
            }
        }
        all_arrived = comparison.device_counts_request == null and comparison.twin_counts_request == null;
        for (
            &comparison.device_integer_requests,
            &comparison.twin_integer_requests,
            comparison.device_integers,
            comparison.twin_integers,
        ) |*device_request, *twin_request, device_integers, twin_integers| {
            if (device_request.*) |*pending| {
                if (pending.collect(device_integers)) {
                    device_request.* = null;
                }
            }
            if (twin_request.*) |*pending| {
                if (pending.collect(twin_integers)) {
                    twin_request.* = null;
                }
            }
            all_arrived = all_arrived and device_request.* == null and twin_request.* == null;
        }
        for (
            &comparison.device_float_requests,
            &comparison.twin_float_requests,
            comparison.device_floats,
            comparison.twin_floats,
        ) |*device_request, *twin_request, device_floats, twin_floats| {
            if (device_request.*) |*pending| {
                if (pending.collect(device_floats)) {
                    device_request.* = null;
                }
            }
            if (twin_request.*) |*pending| {
                if (pending.collect(twin_floats)) {
                    twin_request.* = null;
                }
            }
            all_arrived = all_arrived and device_request.* == null and twin_request.* == null;
        }
        if (!all_arrived) {
            return false;
        }
        comparison.compare();
        comparison.compared = true;
        return true;
    }

    /// The integers exactly, world by world, for the twin's rows; then each array's numbers against its bar.
    fn compare(comparison: *ConstraintComparison) void {
        const verdict: *ConstraintVerdict = &comparison.verdict;
        var world: u32 = 0;
        while (world < comparison.world_count) : (world += 1) {
            const count_at: usize = world * comparison.count_stride;
            const device_rows: u32 = comparison.device_counts[count_at];
            const twin_rows: u32 = comparison.twin_counts[count_at];
            verdict.integers_agree = verdict.integers_agree and device_rows == twin_rows;
            verdict.rows_compared += twin_rows;
            for (integer_arrays, 0..) |integer_array, index| {
                const numbers_per_row: u32 = switch (integer_array.width) {
                    .one_a_row => 1,
                    .slots_a_row => comparison.row_nonzero_capacity,
                    .one_a_world => 0,
                };
                const block_start: usize = world * comparison.integer_strides[index];
                const device_block: []const u32 = comparison.device_integers[index][block_start..];
                const twin_block: []const u32 = comparison.twin_integers[index][block_start..];
                if (integer_array.width == .one_a_world) {
                    const device_rounds: u32 = device_block[0];
                    const twin_rounds: u32 = twin_block[0];
                    verdict.device_rounds += device_rounds;
                    verdict.twin_rounds += twin_rounds;
                    verdict.worlds_rounds_differ += @intFromBool(device_rounds != twin_rounds);
                    const rounds_difference: u32 = @max(device_rounds, twin_rounds) - @min(device_rounds, twin_rounds);
                    verdict.largest_rounds_difference = @max(verdict.largest_rounds_difference, rounds_difference);
                    continue;
                }
                const compared: u32 = twin_rows * numbers_per_row;
                const integers_equal: bool = eql(u32, device_block[0..compared], twin_block[0..compared]);
                verdict.integers_agree = verdict.integers_agree and integers_equal;
            }
            for (constraint_array_bars, 0..) |array_bar, index| {
                const numbers_per_row: u32 = switch (array_bar.layout) {
                    .a_number_a_row => 1,
                    .a_row_of_dofs, .a_number_a_dof => comparison.dof_count,
                    .a_row_of_slots => comparison.row_nonzero_capacity,
                };
                const block_start: usize = world * comparison.float_strides[index];
                const device_block: []const f32 = comparison.device_floats[index][block_start..];
                const twin_block: []const f32 = comparison.twin_floats[index][block_start..];
                if (array_bar.layout == .a_number_a_dof) {
                    const gap: f32 =
                        largestGapEpsilons(device_block[0..numbers_per_row], twin_block[0..numbers_per_row], 0);
                    verdict.gaps_epsilons[index] = @max(verdict.gaps_epsilons[index], gap);
                    continue;
                }
                var row: u32 = 0;
                while (row < twin_rows) : (row += 1) {
                    const row_start: usize = row * numbers_per_row;
                    const device_row: []const f32 = device_block[row_start..][0..numbers_per_row];
                    const twin_row: []const f32 = twin_block[row_start..][0..numbers_per_row];
                    const gap: f32 = largestGapEpsilons(device_row, twin_row, 0);
                    verdict.gaps_epsilons[index] = @max(verdict.gaps_epsilons[index], gap);
                }
            }
        }
    }
};

/// What a comparison of the step found (`StepComparison`): every array's largest gap, in
/// `step_array_bars`' order (zero for an array the model has none of), and the array whose gap is the largest
/// share of its own bar - that gap, and that bar.
pub const StepVerdict = struct {
    gaps_epsilons: [step_array_bars.len]f32 = @splat(0),
    worst_array: []const u8 = "",
    worst_gap_epsilons: f32 = 0,
    worst_bar_epsilons: f32 = 1,

    /// Whether every array came within its bar.
    pub fn agrees(verdict: StepVerdict) bool {
        return verdict.worst_gap_epsilons <= verdict.worst_bar_epsilons;
    }
};

/// THE STEP, DEVICE AGAINST TWIN: every array of `step_array_bars` requested from two Sims - one on a
/// device, one on the CPU twin - after the steps submitted so far, collected as each copy arrives, and compared. It
/// never waits, so a page collects once a frame and a test collects in a loop:
///
///     request    both Sims: every array the model has (Geno has no sites), each into buffers of its own
///     collect    whatever has arrived; once everything has, the arrays compared world by world - each quantity
///                against its own size (`largestGapEpsilons`), each array against its own bar - and true from then on
///     verdict    what the comparison found, kept by value once collected
pub const StepComparison = struct {
    const array_count: usize = step_array_bars.len;

    world_count: u32,
    /// Each array's block length a world, from the layout - zero for an array the model has none of.
    strides: [array_count]u32 = @splat(0),
    device_requests: [array_count]?Pipe.RangeRequest(.world_f) = @splat(null),
    twin_requests: [array_count]?Pipe.RangeRequest(.world_f) = @splat(null),
    device_numbers: [array_count][]f32 = @splat(&.{}),
    twin_numbers: [array_count][]f32 = @splat(&.{}),
    compared: bool = false,
    verdict: StepVerdict = .{},

    /// Every array requested from `device_sim` and `twin_sim`, its buffers allocated from `gpa` and owned by the
    /// comparison until `deinit`.
    pub fn request(
        gpa: Allocator,
        device_sim: *Sim,
        twin_sim: *Sim,
    ) Allocator.Error!StepComparison {
        var comparison: StepComparison = .{ .world_count = device_sim.counts.world_count };
        errdefer comparison.deinit(gpa);
        const state: robotgpu.WorldStateLayout = device_sim.layout.world_f;
        inline for (step_array_bars, 0..) |array_bar, index| {
            // An array the step leaves unwritten for this model is not compared: no request, its stride left zero.
            const written: bool = switch (array_bar.written) {
                .always => true,
                .when_damped => device_sim.has_dof_damping,
            };
            if (written) {
                const array: @FieldType(robotgpu.WorldStateLayout, array_bar.name) = @field(state, array_bar.name);
                const number_count: u32 = array.stride * comparison.world_count;
                comparison.strides[index] = array.stride;
                if (number_count > 0) {
                    comparison.device_numbers[index] = try gpa.alloc(f32, number_count);
                    comparison.twin_numbers[index] = try gpa.alloc(f32, number_count);
                    comparison.device_requests[index] =
                        try device_sim.pipe.requestRange(gpa, .world_f, array.offset, number_count);
                    comparison.twin_requests[index] =
                        try twin_sim.pipe.requestRange(gpa, .world_f, array.offset, number_count);
                }
            }
        }
        return comparison;
    }

    /// Requests still pending given up; the buffers freed.
    pub fn deinit(comparison: *StepComparison, gpa: Allocator) void {
        for (&comparison.device_requests, &comparison.twin_requests) |*device_request, *twin_request| {
            if (device_request.*) |*pending| {
                pending.discard();
            }
            if (twin_request.*) |*pending| {
                pending.discard();
            }
        }
        for (comparison.device_numbers, comparison.twin_numbers) |device_numbers, twin_numbers| {
            gpa.free(device_numbers);
            gpa.free(twin_numbers);
        }
    }

    /// Whatever has arrived, collected; true once everything has and the arrays have been compared (`verdict`).
    pub fn collect(comparison: *StepComparison) bool {
        if (comparison.compared) {
            return true;
        }
        // Every request is collected on every call - one still on its way does not keep the others waiting - so this
        // visits them all rather than stopping at the first that has not arrived.
        var all_arrived: bool = true;
        for (
            &comparison.device_requests,
            &comparison.twin_requests,
            comparison.device_numbers,
            comparison.twin_numbers,
        ) |*device_request, *twin_request, device_numbers, twin_numbers| {
            if (device_request.*) |*pending| {
                if (pending.collect(device_numbers)) {
                    device_request.* = null;
                }
            }
            if (twin_request.*) |*pending| {
                if (pending.collect(twin_numbers)) {
                    twin_request.* = null;
                }
            }
            all_arrived = all_arrived and device_request.* == null and twin_request.* == null;
        }
        if (!all_arrived) {
            return false;
        }
        comparison.compare();
        comparison.compared = true;
        return true;
    }

    /// Every array, a world's block at a time - so a scale a whole block shares (the mass matrix) is that world's.
    fn compare(comparison: *StepComparison) void {
        for (step_array_bars, 0..) |array_bar, index| {
            const stride: u32 = comparison.strides[index];
            var world: u32 = 0;
            while (stride > 0 and world < comparison.world_count) : (world += 1) {
                const block_start: usize = world * stride;
                const device_block: []const f32 = comparison.device_numbers[index][block_start..][0..stride];
                const twin_block: []const f32 = comparison.twin_numbers[index][block_start..][0..stride];
                const sharing: u32 = array_bar.numbers_sharing_scale;
                const gap: f32 = largestGapEpsilons(device_block, twin_block, sharing);
                const verdict: *StepVerdict = &comparison.verdict;
                verdict.gaps_epsilons[index] = @max(verdict.gaps_epsilons[index], gap);
                const share_of_bar: f32 = gap / array_bar.bar_epsilons;
                const worst_share: f32 = verdict.worst_gap_epsilons / verdict.worst_bar_epsilons;
                if (share_of_bar > worst_share) {
                    verdict.worst_array = array_bar.name;
                    verdict.worst_gap_epsilons = gap;
                    verdict.worst_bar_epsilons = array_bar.bar_epsilons;
                }
            }
        }
    }
};
