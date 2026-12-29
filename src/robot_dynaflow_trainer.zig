//! robot_dynaflow_trainer - DynaFlow+'s RUN IN THE TRAINER (src/notes/dynaflow_plan.md: DF8): what `tools/geno_trainer`
//! trains in the place of SuperTrack's learner when a recipe turns DynaFlow+ on (`learner.supertrack.dynaflow`). It
//! holds:
//!
//!     THE SWITCH (`Recipe`)          what only DynaFlow+ has, in a SuperTrack recipe: the chunk's length H, the
//!                                    window's chunks, beta and the objective's weights, the window's draws, the
//!                                    condition's times ahead, the judge's sampler
//!     THE SHARED NUMBERS (`Shared`)  N4a's own, read from the same recipe (`learnerOptions`): the window's length, the
//!                                    policy's width, rate and slow average, the exploration, the decision's filter,
//!                                    the discount, the clip, PODS's step, the regression's steps, the root target and
//!                                    the seed - so that between DF8's rungs only the learner changes
//!     THE RUN (`Run`)                the chunk learner on the trainer's fleet, a round at a time (`learnRound`), and
//!                                    its judgement (`judgeClip`): a judged clip from a start every second and whole
//!                                    from its first frame - N4a's starts, N4a's task, N4a's measures - the chunk
//!                                    policy's slow average acting through `ChunkActor`; and where the recipe asks,
//!                                    its generation's (`judgeGeneration`, `GenerationJudgement`): from noise, free
//!                                    and with every site given
//!     THE RUN's FILE                 the policy with what its rows mean (`Meaning`) and where the run stands
//!                                    (`Progress`): what a run started again in its folder carries on from
//!                                    (`Run.carryOn`), and another run starts from (`Run.readPolicy`)
//!
//! The trainer writes what a run says - its lines, its judge.csv (`robot_lab.JudgeLog`) - and reads SuperMimic's
//! success from that file as it reads N4a's (`robot_lab.JudgeLog.superMimicSuccess`): the two runs' successes are one
//! rule's.
//!
//! WHY A FILE OF ITS OWN (dynaflow_plan.md 5.13). The trainer and the lab are shared with another plan's session: this
//! file holds DynaFlow+'s run, so the trainer only names it (one branch in `runSuperTrack`, and the lines it says) and
//! the lab only holds its switch (one field of `SuperTrackLearner`).
//!
//! ONE DIFFERENCE FROM N4a's JUDGE, KNOWN. N4a's policy is judged on a fleet that steps one physics step at a time, its
//! actor holding each decision for the policy's decimation (`robot_lab.judgePolicy`). A chunk is H decisions of the
//! fleet's own (`ChunkActor`), so DynaFlow+ is judged on a fleet that decides as it trained - `decide_every` physics
//! steps a step. The starts, the task, the fall and the measures are N4a's.

const std = @import("std");
const zm = @import("zm");
const zn = @import("zn");
const rbt = @import("robot");
const kit_mlp = @import("kit_mlp.zig");
const compute_host = @import("compute_host.zig");
const latent = @import("robot_latent.zig");
const track = @import("robot_track.zig");
const dance = @import("robot_dance.zig");
const dynaflow = @import("robot_dynaflow.zig");
const character_input = @import("character_input.zig");
const learner = @import("robot_dynaflow_learner.zig");
const robot_critic = @import("robot_critic.zig");
const geno = @import("robot_geno.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const eql = std.mem.eql;
const bufPrint = std.fmt.bufPrint;
const Random = std.Random;
const NetworkFile = kit_mlp.NetworkFile;
const CharacterInput = character_input.CharacterInput;
const _f32 = zm._f32;
const vec = zm.vec;
const assertf = zm.assertf;
const _f64 = zm._f64;
const Vec = zm.Vec;
const pi = zm.pi;
const Quat = zm.Quat;
const dot3 = zm.dot3;
const inf = zm.inf;
const isFinite = zm.isFinite;

/// GENERATION's SAMPLER (12.6's 3a; 5.8, the paper's): from pure noise, t0 = 0, in five Euler steps - four
/// look-aheads a chunk.
pub const generation_sampler_steps: u32 = 5;

/// DYNAFLOW+ IN A SUPERTRACK RECIPE (DF8): off by default. On, the trainer trains the chunk learner
/// (`robot_dynaflow_learner.Learner`) on the recipe's fleet in the place of SuperTrack's, every number the two share
/// read from the recipe as N4a reads it (`Shared`). Its own numbers: H; the window's chunks - 0, as many as make the
/// recipe's `collect` decisions, rounded up: N4a's window, so that a rung changes the learner and not the window's
/// length (D4's 4 is the paper's, an ablation here); beta, the space's weights and the aux terms' (5.1, 5.5); the
/// window's draws (5.4); the condition's times ahead (F5); and the judge's sampler: tracking's t0 and its Euler steps
/// (5.8), and whether the judge replans every decision. The defaults are the learner's own.
pub const Recipe = struct {
    enabled: bool = false,
    /// THE ACTION's FORM (dynaflow_plan.md 5.3a; `track.CommandForm`): the tracker's offsets on the reference - G1's
    /// rungs 2 and 3, beside N4a's control - or the pose command, the student's form, which the generative regime
    /// needs: its servo's targets stand on no reference. The run's fleet and the judge's are commanded so.
    command: track.CommandForm = .tracker,
    chunk_decisions: u32 = (learner.Options{}).chunk_decisions,
    window_chunks: u32 = 0,
    beta: f32 = (learner.Options{}).beta,
    /// WHAT A DECISION EARNS (`learner.Objective`): the chunk's terms, DynaFlow+'s; `.kernels`, N4a's SuperMimic
    /// tracking - the ladder's diagnostic (dynaflow_plan.md 12.6).
    objective: learner.Objective = (learner.Options{}).objective,
    /// T's FLOOR (`learner.Options.floor_terms`): on. Off is the objective DF8's first runs trained on.
    floor_terms: bool = (learner.Options{}).floor_terms,
    /// HOW A CHUNK's CHOICES ARE EXPLORED (`learner.ChunkExploration`): each at the full sigma, as the learner first
    /// explored; or a chunk's own - its first choice alone, one draw held, the spread over root H (12.6, 21's rule).
    chunk_exploration: learner.ChunkExploration = (learner.Options{}).chunk_exploration,
    weights: dynaflow.SpaceWeights = (learner.Options{}).weights,
    aux: dynaflow.AuxWeights = (learner.Options{}).aux,
    /// What a window draws for each character, and with it WHAT THE POLICY IS TOLD AFTER ITS SITES
    /// (`dynaflow.AfterSites`): nothing; orders (`order_draw.enabled`), v9's; or the input (`input_draw.enabled`),
    /// v10's. The run's fleet is made for it (`draws.afterSites().fleetOptions`).
    draws: dynaflow.WindowDraw = (learner.Options{}).draws,
    times_ahead: []const u32 = (learner.Options{}).times_ahead,
    judge_start_time: f32 = (learner.SamplerSettings{}).start_time,
    judge_steps: u32 = (learner.SamplerSettings{}).steps,
    /// THE JUDGE REPLANS EVERY DECISION (`learner.ActorSettings.replan`): each chunk's first choice played alone, a
    /// fresh chunk at every decision - what the policy tracks with its loop closed every decision. Off: H choices a
    /// chunk, as it trains. The recovery probe's actor plays as the judge's.
    judge_replan: bool = false,
    /// How much of the noise the judge's chunks begin from (`learner.ActorSettings.noise_share`): 1, as trained.
    judge_noise_share: f32 = 1,
    /// GENERATION JUDGED (dynaflow_plan.md 12.6's 3a; `Run.judgeGeneration`): at each judgement of the policy, after
    /// tracking's, the policy plays FROM NOISE - t0 = 0, `generation_sampler_steps` Euler steps - from each judged
    /// clip's first frame, twice: every site masked (free) and every site given. Commanded by pose only: a tracker's
    /// choices are offsets on its reference, so even free it would follow the clip.
    judge_generation: bool = false,
    /// THE DEVIATION END (dynaflow_plan.md 5.4's 4a; robotgpu_plan.md v9's B3): the training fleet's episodes also end
    /// with the root this far from its reference's, in metres (`track.Task.drift_end`) - so a low flow time's window,
    /// playing the motions' mean, ends where its reference is lost and the critic's targets keep no tail of recoveries
    /// from far off. No rule of the paper's: its judge's 0.35 m is the base's HEIGHT off the reference's (or 60 degrees
    /// of tilt), not this distance (`dynaflow_vs_paper.md` B15). Half a metre, tracking RL's usual, measured Dec 20 on
    /// the own pose: +0.22 on the starts at round 432 against the same recipe without it. 0: off.
    /// OUT OF REACH, 100 m, ONCE HE FOLLOWS (robotgpu_plan.md v10's 4.10): on a stream, whose motion begins again on
    /// his body every round. An episode ended here is paid as if it went on tracking (below), so that half a metre off
    /// he was forgiven, and alone he ran at one and a half times the speed asked and fell. Held against his motion to
    /// the round's end, he goes at the speed asked and stays up (Dec 22, measured: `learner.GoingOn`).
    deviation_end: f32 = 0,
    /// THE DEVIATION END AS A TERMINATION (robotgpu_plan.md v9's F1): a piece whose episode ended at the deviation end
    /// is valued 0 past it - in the walk's weights and the critic's targets alike - as the paper's failure rule ends an
    /// episode. Off: valued as an episode cut short, the window's constant of being alive (B3 as built: a drift that
    /// ends its episode is paid as if it went on tracking). With `deviation_end` alone.
    deviation_terminates: bool = false,
    /// THE REFERENCE TAKES A CHARACTER's PUSHES TOO (robotgpu_plan.md v9's 4.11;
    /// `learner.Options.push_absorb_seconds`): how long a body takes to absorb a push, in seconds - a third of a second
    /// lets it be carried a third of a metre by 1 m/s, a metre by 3. A player's character has no spot on the floor to
    /// run back to, and the deviation end then measures a stumble against a stumble. 0: off, the reference stays where
    /// it was.
    push_absorb_seconds: f32 = 0,
    /// THE WALK BACK CUT WHERE HE IS TOLD SOMETHING NEW (robotgpu_plan.md v10's 4.21;
    /// `learner.Options.cuts_at_new_input`): no choice answers for what is asked after it, which it cannot know. With
    /// the input told (`draws.input_draw`) alone.
    cuts_at_new_input: bool = false,
    /// THE ROUND's LAST CHUNKS LEFT OUT OF THE LESSON (robotgpu_plan.md v10's D31; `learner.Options.untaught_chunks`):
    /// how many, fewer than a round holds. They have seen too little of what they caused. 0: every chunk is taught.
    untaught_chunks: u32 = 0,
    /// HIS LEADER's OWN POSE UNDER HIS CHOICE WHILE HE FOLLOWS (robotgpu_plan.md v10's 4.26; `learner.Options.lean`,
    /// `dynaflow.Lean.while_following`): he adds to it, as a tracker does, and has no pose to learn to make. Where he
    /// makes the motion up himself nothing changes. Commanded by pose (`command = .pose`).
    leans_on_leader: bool = false,
    /// HOW MUCH SAY HIS STIFFNESSES HAVE (robotgpu_plan.md, 4.34; `track.Gains.stiffness_octaves`), where his action
    /// has them: by how many octaves a stiffness of 1 raises the frequency of a limb's springs, and one of -1 lowers
    /// it. The law's own by default, 0.4, is hardly a choice: 15 to 26 Hz. With 3 a limb goes from soft to rigid. A
    /// policy started from a file that was trained with another reach takes its stiffnesses along in the new measure,
    /// and moves as it did (`Run.readPolicy`).
    stiffness_octaves: f32 = (track.Gains{}).stiffness_octaves,
    /// HOW HIS JOINTS ARE DRIVEN (robotgpu_plan.md, 4.36; `robot_geno.Drive`): how heavy the flywheels in them are, and
    /// how fast their springs swing. The flywheel of 2 kg m^2 that every joint has by default makes his leg a pole when
    /// it comes down, and the floor stops him with 5 to 6 times his weight; with 0.5 it gives way. A policy started
    /// from a file that learned with another drive has a new body to get used to.
    drive: geno.Drive = .{},
    /// THE POLICY's OBJECTIVE A LAMBDA-RETURN (robotgpu_plan.md v9's D30, decided Dec 20: "a"; D30a;
    /// `learner.Options.policy_lambda`): below 1, the critic's value and its gradient at every decision of a piece,
    /// the far tracking weighted down by (discount lambda)^k - the paper's form - each decision's gradient its own
    /// return's. With the critic (`simulator_gradient.critic`). 1: the critic's value at the window's end alone.
    policy_lambda: f32 = 1,
    /// GENERATION's ROLLOUTS (robotgpu_plan.md v9's B4, made G2's by B4b, in the paper's protocol by P1): at each
    /// judgement, beside `judge_generation`'s one start a clip, this many characters played FROM NOISE at once from
    /// one standing pose, free (no site given), each its own noise, the reference held there
    /// (`Run.judgeGenerationRollouts`, `G2Probe`) - in five Euler steps, in one, each pushed, and in the shortcut's
    /// jumps where `generation_jumps` asks: how many never fell in 20 s, how many stayed up under the push, and every
    /// rollout's poses against the judged clips' pooled (coverage, density) - G2's three numbers (`G2Reading`). G2
    /// asks 200. 0: none. Commanded by pose only, as `judge_generation`.
    generation_rollouts: u32 = 0,
    /// GET-UPS FROM NOISE (robotgpu_plan.md v9's 4.8, GU1; `Run.judgeGetUps`, `GetUpProbe`): at each judgement, this
    /// many characters played FROM NOISE at once from one LYING pose of the judged clips - free, in `rise_steps` -
    /// each watched whole, nothing ending its episode: how many stand, how soon, how far apart, and their poses
    /// against the judged clips'. 0: none.
    getup_rollouts: u32 = 0,
    /// GET-UPS FROM LIMP FALLS (robotgpu_plan.md v9's 4.8, GU3's first item; `Run.judgeGetUpsFromFalls`): at each
    /// judgement, this many characters played from noise, each from its own LIMP FALL - shoved and tumbled off a
    /// standing frame of the first judged clip and left limp (`geno.limpFall`), a lie no take holds - free, five Euler
    /// steps, watched whole as `getup_rollouts`' are. `--judge-saved` plays them always. 0: none.
    getup_fall_rollouts: u32 = 0,
    /// STEERED FROM NOISE (robotgpu_plan.md v9's 4.11; `Run.judgeSteering`, `SteeringProbe`): at each judgement, this
    /// many characters played from noise, no site given, each led by a stick of its own round four turns and a stop -
    /// once at a walk, once at a run: how many fell, how fast and how straight they went where they were sent. For a
    /// policy that reads orders or the input (`draws`). 0: none.
    steering_rollouts: u32 = 0,
    /// THE FALLEN STARTS FROM PHYSICS (robotgpu_plan.md v9's 4.11; `fallenPoses`): this many limp falls made as the run
    /// starts, each paired with the get-up of the clips' whose pose is nearest where it lies - what the fleet's fallen
    /// starts (`fallen_starts`) then begin on. For a policy that reads orders: the styles say which frames rise. 0:
    /// the takes' own lying frames under the episode's drawn moment, as before.
    fallen_poses: u32 = 0,
    /// THE EPISODES CARRIED ON (robotgpu_plan.md v9's 4.11; `track.CarryOn`): the share of the training fleet's
    /// ordinary starts begun not on their clip but on a body another episode left, the nearest moment of the clip
    /// placed on it - the way back from where the policy really goes, and from one motion to another. The judge's
    /// fleets have none. Off by default.
    carry_on: track.CarryOn = .{},
    /// THE PUSHES' BRAKE COUNTS FALLS ALONE (`track.Fleet.Options.brake_counts_falls`): a character given no site
    /// drifts off its reference on its feet - nearly every episode ends so - and with those ends counted as pushes it
    /// did not come back from, the top never left its lowest in Dec 21's day test. With a deviation end. Off by
    /// default.
    brake_counts_falls: bool = false,
    /// THE RETURNS' PROBE GENERATING, BEST OF N (robotgpu_plan.md v9's D2): at the run's last judgement (F4: best of
    /// 1, 8 and 32 is some twelve minutes, too long for every judgement) and in `--judge-saved`, the returns' probe
    /// (`track.probeReturns`: fallen and blended starts beside their twins, no drifted ones - `returns_probe`) on each
    /// judged clip, played by the policy from noise with every site given - the keypoints home's, the reference
    /// standing over a fallen start - once for each count of candidates listed (`learner.ActorSettings.candidates`;
    /// `Run.probeReturnsGenerating`): bet D's reading, at N = 1, 8 and 32. Empty: none. Commanded by pose only, as
    /// `judge_generation`.
    return_candidates: []const u32 = &.{},
    /// THE SHORTCUT (robotgpu_plan.md v9's C(a), DF13; `learner.Shortcut`): the share of each window's characters
    /// whose chunks are taught to jump, the ladder's levels, and a jumping row's weight in the regression - written
    /// `.shortcut = .{ .share = 0.25 }`. Off by default.
    shortcut: learner.Shortcut = .{},
    /// SELF-TEACHING (robotgpu_plan.md v9's D3; `learner.SelfTeaching`): the share of each window's characters whose
    /// chunks' X_1 is the policy's own best generation of `candidates`, each in `steps` Euler steps - written
    /// `.self_teaching = .{ .share = 0.125 }`. Off by default.
    self_teaching: learner.SelfTeaching = .{},
    /// REHEARSAL (robotgpu_plan.md v9's 4.11; `learner.Rehearsal`): the share of each window's characters that act
    /// exactly as a player's do - from noise, on their own guesses, told what a player tells - some in one step, the
    /// others in several: written `.rehearsal = .{ .share = 0.4 }`. Off by default.
    rehearsal: learner.Rehearsal = .{},
    /// GOING ON (robotgpu_plan.md v10's 4.10; `learner.GoingOn`): a share of the characters are not put back on their
    /// reference when they stray from it, half a metre off or however far `deviation_end` says: they go on from where
    /// they are, and their motion begins again there. Nobody before `from_hours`: he learns to follow first. For a run
    /// on a stream, which plays a motion from anywhere (`robot_lab.GenoRun.problem`). MEASURED, AND NOT WHAT TO TRAIN
    /// WITH: a `deviation_end` out of reach is.
    going_on: learner.GoingOn = .{},
    /// HOW THE LEARNING RATE FALLS over the run's hours (`learner.RateFall`): written
    /// `.policy_rate_fall = .{ .to_hours = 10 }`, a night's, to a tenth of `policy_rate`. It does not by default.
    policy_rate_fall: learner.RateFall = .{},
    /// THE EULER STEPS HE IS JUDGED IN AS HIS USER PLAYS HIM: five, the paper's - or one, the noise looked at once,
    /// where a motion's middle is what is asked for. `play_steps` on his feet - steered (`steering_rollouts`), and
    /// shoved while he dances (`generation_rollouts`' pushed ones); `rise_steps` getting up (`getup_rollouts`,
    /// `getup_fall_rollouts`), whose middle is to lie there: what each rise needs is one way up, chosen. The unpushed
    /// free rollouts are read in both anyway.
    play_steps: u32 = generation_sampler_steps,
    rise_steps: u32 = generation_sampler_steps,
    /// GENERATION IN JUMPS (DF13's measure): beside the five Euler steps, the generation rollouts
    /// (`generation_rollouts`) judged again in this many steps, each told its own size (`learner.SamplerSettings.
    /// tells_jump`) - 1: one jump from the noise, the shortcut's sampler. 0: not judged so.
    generation_jumps: u32 = 0,
    /// A CHUNK POLICY FROM ANOTHER RUN's FILE (`policy_file_name`; `Run.readPolicy`): its path from this run's folder
    /// ("../03_dynaflow_h3/chunk_policy.znet"), read at the run's start - its trained weights trained on, its average
    /// judged - and refused where it was laid out for another policy or commands otherwise. Empty, the policy starts
    /// from its seed. A dry run reads that run's own dry run's file, or starts from its seed where there is none
    /// (geno_trainer's `resolveStartFile`).
    start_from: []const u8 = "",

    /// What makes the switch impossible to train, by its field's name in a recipe - or null.
    pub fn problem(recipe: Recipe) ?[]const u8 {
        if (recipe.chunk_decisions == 0) {
            return "learner.supertrack.dynaflow.chunk_decisions: 1 or more";
        }
        const deviation_end_usable: bool = recipe.deviation_end >= 0 and recipe.deviation_end < 1.0e3;
        if (!deviation_end_usable) {
            return "learner.supertrack.dynaflow.deviation_end: 0 (off) or a distance in metres";
        }
        if (recipe.deviation_terminates and recipe.deviation_end == 0) {
            return "learner.supertrack.dynaflow.deviation_terminates: with a deviation end (deviation_end above 0)";
        }
        const absorb_usable: bool = recipe.push_absorb_seconds >= 0 and recipe.push_absorb_seconds < 1.0e3;
        if (!absorb_usable) {
            return "learner.supertrack.dynaflow.push_absorb_seconds: 0 (off) or the seconds a push is absorbed in";
        }
        if (recipe.cuts_at_new_input and !recipe.draws.input_draw.enabled) {
            return "learner.supertrack.dynaflow.cuts_at_new_input: with the input told (draws.input_draw)";
        }
        if (recipe.leans_on_leader and recipe.command != .pose) {
            return "learner.supertrack.dynaflow.leans_on_leader: commanded by pose (command = .pose) - a tracker's " ++
                "offsets have their leader's pose under them already";
        }
        const some_aim_elsewhere: bool = recipe.shortcut.share > 0 or recipe.self_teaching.share > 0;
        if (recipe.leans_on_leader and some_aim_elsewhere) {
            return "learner.supertrack.dynaflow.leans_on_leader: with no chunk aimed at a target of its own " ++
                "(shortcut.share and self_teaching.share 0)";
        }
        const saves_himself_apart: f32 = recipe.draws.saves_himself_apart_metres;
        if (!(saves_himself_apart > 0)) {
            return "learner.supertrack.dynaflow.draws.saves_himself_apart_metres: a distance in metres, above 0";
        }
        if (saves_himself_apart < inf(f32) and !recipe.draws.time_per_chunk) {
            return "learner.supertrack.dynaflow.draws.saves_himself_apart_metres: with a flow time for every chunk " ++
                "(draws.time_per_chunk)";
        }
        if (recipe.brake_counts_falls and recipe.deviation_end == 0) {
            return "learner.supertrack.dynaflow.brake_counts_falls: with a deviation end (deviation_end above 0)";
        }
        const carry_on: track.CarryOn = recipe.carry_on;
        if (carry_on.share < 0 or carry_on.share > 1) {
            return "learner.supertrack.dynaflow.carry_on.share: a share, from 0 (off) to 1";
        }
        const carry_on_usable: bool = carry_on.farthest > 0 and carry_on.tries > 0 and carry_on.kept_bodies > 0;
        if (!carry_on_usable) {
            return "learner.supertrack.dynaflow.carry_on: farthest above 0; one try and one kept body at least";
        }
        const lambda_in_range: bool = recipe.policy_lambda > 0 and recipe.policy_lambda <= 1;
        if (!lambda_in_range) {
            return "learner.supertrack.dynaflow.policy_lambda: above 0, at most 1 (1: the objective as it was)";
        }
        const octaves_usable: bool = recipe.stiffness_octaves > 0 and recipe.stiffness_octaves <= 8;
        if (!octaves_usable) {
            return "learner.supertrack.dynaflow.stiffness_octaves: above 0, at most 8";
        }
        if (!recipe.drive.isUsable()) {
            return "learner.supertrack.dynaflow.drive: flywheels and hertz above 0";
        }
        for ([_]f32{ recipe.aux.torque, recipe.aux.power, recipe.aux.acceleration, recipe.aux.pull }) |weight| {
            const is_usable: bool = weight >= 0 and weight < 1.0e3;
            if (!is_usable) {
                return "learner.supertrack.dynaflow.aux: torque, power, acceleration and pull are weights, 0 (off) " ++
                    "or above";
            }
        }
        const asked_share: f32 = recipe.aux.root_velocity_asked;
        const is_a_share: bool = asked_share >= 0 and asked_share <= 1;
        if (!is_a_share) {
            return "learner.supertrack.dynaflow.aux.root_velocity_asked: from 0 (his reference's velocity) to 1 " ++
                "(the one his player asks for)";
        }
        if (asked_share > 0 and !recipe.draws.input_draw.enabled) {
            return "learner.supertrack.dynaflow.aux.root_velocity_asked: with the input told (draws.input_draw)";
        }
        const free: f32 = recipe.aux.root_velocity_free;
        const is_free_usable: bool = free == 0 or (free > 0 and free < 100 and asked_share > 0);
        if (!is_free_usable) {
            return "learner.supertrack.dynaflow.aux.root_velocity_free: 0 or above, in m/s, and only where " ++
                "root_velocity_asked pulls him toward what is asked";
        }
        if (recipe.aux.countsEffort() and recipe.objective == .kernels) {
            return "learner.supertrack.dynaflow.aux: torque, power, acceleration and pull are the chunk's terms - " ++
                "not under objective = .kernels, which counts none of them";
        }
        if (recipe.times_ahead.len == 0) {
            return "learner.supertrack.dynaflow.times_ahead: one time ahead at least";
        }
        const start_usable: bool = recipe.judge_start_time >= 0 and recipe.judge_start_time < 1;
        if (!start_usable) {
            return "learner.supertrack.dynaflow.judge_start_time: from 0 to below 1";
        }
        const noise_usable: bool = recipe.judge_noise_share >= 0 and recipe.judge_noise_share <= 2;
        if (!noise_usable) {
            return "learner.supertrack.dynaflow.judge_noise_share: from 0 to 2 (1: as trained)";
        }
        if (recipe.judge_steps == 0) {
            return "learner.supertrack.dynaflow.judge_steps: 1 or more";
        }
        const shortcut: learner.Shortcut = recipe.shortcut;
        if (shortcut.share < 0 or shortcut.share > 1) {
            return "learner.supertrack.dynaflow.shortcut.share: a share, from 0 (off) to 1";
        }
        if (shortcut.levels < 1 or shortcut.levels > learner.Shortcut.most_levels) {
            return "learner.supertrack.dynaflow.shortcut.levels: from 1 to 8";
        }
        if (shortcut.weight < 1) {
            return "learner.supertrack.dynaflow.shortcut.weight: 1 or more";
        }
        const teaching: learner.SelfTeaching = recipe.self_teaching;
        if (teaching.share < 0 or teaching.share > 1) {
            return "learner.supertrack.dynaflow.self_teaching.share: a share, from 0 (off) to 1";
        }
        if (teaching.candidates < 1 or teaching.steps < 1) {
            return "learner.supertrack.dynaflow.self_teaching: one candidate and one Euler step at least";
        }
        const rehearsal: learner.Rehearsal = recipe.rehearsal;
        const rehearsal_share_usable: bool = rehearsal.share >= 0 and rehearsal.share <= 1;
        const one_step_share_usable: bool = rehearsal.one_step_share >= 0 and rehearsal.one_step_share <= 1;
        const following_share_usable: bool = rehearsal.following_share >= 0 and rehearsal.following_share <= 1;
        if (!following_share_usable) {
            return "learner.supertrack.dynaflow.rehearsal.following_share: the share of those who rehearse that " ++
                "follow, from 0 to 1";
        }
        if (!rehearsal_share_usable or !one_step_share_usable) {
            return "learner.supertrack.dynaflow.rehearsal: share and one_step_share are shares, from 0 to 1 (share " ++
                "0: off)";
        }
        const going_on: learner.GoingOn = recipe.going_on;
        const opens_at_once: bool = going_on.full_hours == 0;
        const opens_in_order: bool = opens_at_once or going_on.full_hours >= going_on.from_hours;
        const going_on_usable: bool = going_on.share >= 0 and going_on.share <= 1 and going_on.from_hours >= 0 and
            opens_in_order;
        if (!going_on_usable) {
            return "learner.supertrack.dynaflow.going_on: a share from 0 (off) to 1; from_hours, 0 or more; and " ++
                "full_hours, not before from_hours (0: at once)";
        }
        if (going_on.share > 0 and recipe.deviation_end == 0) {
            return "learner.supertrack.dynaflow.going_on: with a deviation end (deviation_end above 0), which the " ++
                "others are put back at";
        }
        if (rehearsal.steps < 1 or recipe.play_steps < 1 or recipe.rise_steps < 1) {
            return "learner.supertrack.dynaflow: rehearsal.steps, play_steps and rise_steps, 1 or more";
        }
        if (rehearsal.following_steps < 1) {
            return "learner.supertrack.dynaflow.rehearsal.following_steps: 1 or more";
        }
        if (rehearsal.saving_steps > 0 and saves_himself_apart == inf(f32)) {
            return "learner.supertrack.dynaflow.rehearsal.saving_steps: with a distance from which he saves himself " ++
                "(draws.saves_himself_apart_metres)";
        }
        const rate_fall: learner.RateFall = recipe.policy_rate_fall;
        const falls_in_order: bool = rate_fall.to_hours == 0 or rate_fall.to_hours > rate_fall.from_hours;
        const rate_fall_usable: bool = rate_fall.from_hours >= 0 and rate_fall.to_hours >= 0 and falls_in_order and
            rate_fall.to_share > 0 and rate_fall.to_share <= 1;
        if (!rate_fall_usable) {
            return "learner.supertrack.dynaflow.policy_rate_fall: from_hours, 0 or more; to_hours after it (0: the " ++
                "rate does not fall); and to_share, above 0 and at most 1";
        }
        if (rehearsal.one_step_noise < 0 or rehearsal.one_step_noise > 2) {
            return "learner.supertrack.dynaflow.rehearsal.one_step_noise: from 0 to 2 (1: the whole noise)";
        }
        // A chunk with a target of its own is measured by the chunk's terms alone: N4a's kernels would score it
        // against the reference and throw its target away.
        const has_own_targets: bool = shortcut.share > 0 or teaching.share > 0;
        if (has_own_targets and recipe.objective == .kernels) {
            return "learner.supertrack.dynaflow.objective: .kernels scores every chunk against the reference - the " ++
                "shortcut's and self-teaching's targets would be thrown away; .chunk_terms or .by_regime";
        }
        if (recipe.generation_jumps > 0 and recipe.generation_rollouts == 0) {
            return "learner.supertrack.dynaflow.generation_jumps: judges the generation rollouts again - " ++
                "generation_rollouts must be 1 or more";
        }
        // Each step of the jumps judged one of the ladder's jumps: 1 / steps, a power of two at most 2^(levels - 1).
        if (recipe.generation_jumps > 0) {
            const jumps: u32 = recipe.generation_jumps;
            const is_power_of_two: bool = jumps & (jumps - 1) == 0;
            const most_jumps: u32 = @as(u32, 1) << @intCast(shortcut.levels - 1);
            if (!is_power_of_two or jumps > most_jumps) {
                return "learner.supertrack.dynaflow.generation_jumps: a power of two, at most 2^(shortcut.levels - " ++
                    "1) - each step's size one of the jumps the shortcut teaches";
            }
        }
        for (recipe.return_candidates) |candidates| {
            if (candidates == 0) {
                return "learner.supertrack.dynaflow.return_candidates: each count 1 or more";
            }
        }
        if (recipe.return_candidates.len > 0 and !recipe.command.byPose()) {
            return "learner.supertrack.dynaflow.return_candidates: commanded by pose only (command = .pose or " ++
                ".own_pose) - a tracker's choices are offsets on its reference";
        }
        if (recipe.generation_rollouts > 0 and !recipe.command.byPose()) {
            return "learner.supertrack.dynaflow.generation_rollouts: commanded by pose only (command = .pose or " ++
                ".own_pose) - a tracker's choices are offsets on its reference";
        }
        const reads_orders: bool = recipe.draws.order_draw.enabled;
        const reads_input: bool = recipe.draws.input_draw.enabled;
        if (reads_orders and reads_input) {
            return "learner.supertrack.dynaflow.draws: order_draw or input_draw, not both - a condition tells one " ++
                "thing after its sites";
        }
        const path_behind: f32 = recipe.draws.input_draw.path_behind;
        const path_share_usable: bool = path_behind >= 0 and path_behind <= 1;
        if (!path_share_usable) {
            return "learner.supertrack.dynaflow.draws.input_draw.path_behind: a share, from 0 to 1";
        }
        const can_be_steered: bool = (reads_orders or reads_input) and recipe.command.byPose();
        if (recipe.steering_rollouts > 0 and !can_be_steered) {
            return "learner.supertrack.dynaflow.steering_rollouts: a policy that reads orders or the input " ++
                "(draws.order_draw.enabled, draws.input_draw.enabled), commanded by pose";
        }
        if (recipe.fallen_poses > 0 and !reads_orders) {
            return "learner.supertrack.dynaflow.fallen_poses: with orders (draws.order_draw.enabled), whose styles " ++
                "say which frames rise";
        }
        if (recipe.judge_generation and !recipe.command.byPose()) {
            return "learner.supertrack.dynaflow.judge_generation: commanded by pose only (command = .pose or " ++
                ".own_pose) - a tracker's choices are offsets on its reference";
        }
        if (recipe.getup_rollouts > 0 and !recipe.command.byPose()) {
            return "learner.supertrack.dynaflow.getup_rollouts: commanded by pose only (command = .pose or " ++
                ".own_pose) - a tracker's choices are offsets on its reference";
        }
        if (recipe.getup_fall_rollouts > 0 and !recipe.command.byPose()) {
            return "learner.supertrack.dynaflow.getup_fall_rollouts: commanded by pose only (command = .pose or " ++
                ".own_pose) - a tracker's choices are offsets on its reference";
        }
        return null;
    }
};

/// WHAT A DYNAFLOW+ RUN's FLEET MAY NOT HAVE YET, by its field's name in a recipe - or null. The chunk learner reads
/// a chunk's X_1 once, at the chunk's first decision (`dynaflow.ChunkTerms.startChunk`), so a reference that skips or
/// blends inside a chunk leaves the chunk's later blocks behind it: skips and blends are refused. Pushes are not: they
/// move no reference, and since Dec 19 the trainer tells the fleet its training hours and recent failures before each
/// round (geno_trainer's `runDynaFlow`, robotgpu_plan.md v9's B5), so pushes that wait for a take-off or open along a
/// line begin and open as N4a's do.
pub fn fleetProblem(
    skips: track.ReferenceSkips,
    blends: track.ReferenceBlends,
) ?[]const u8 {
    if (skips.rate_per_second > 0) {
        return "learner.supertrack.skips: a chunk's target is read at its first decision, and a skip inside it " ++
            "leaves it behind - rate_per_second 0 with dynaflow";
    }
    if (blends.rate_per_second > 0) {
        return "learner.supertrack.blends: a chunk's target is read at its first decision, and a blend inside it " ++
            "leaves it behind - rate_per_second 0 with dynaflow";
    }
    return null;
}

/// THE NUMBERS N4a's LEARNER AND DYNAFLOW+'s SHARE, as a SuperTrack recipe names them (`robot_lab.SuperTrackLearner`):
/// the window's decisions (`collect`); the policy's hidden width, the regression's rows, the policy's rate and its slow
/// average's decay an update; the exploration's sigma; the decision's filter; the discount; the simulator's gradient's
/// clip, PODS's step, whether survival counts and the regression's steps; whether the features carry the root target;
/// the seed; and the simulator's gradient's critic - whether the window's end is valued by one, and its settings.
pub const Shared = struct {
    collect: u32,
    policy_hidden: u32,
    rows: u32,
    policy_rate: f32,
    policy_average_decay: f32,
    /// N4a's policy's optimiser (`robot_track_resident.Options.policy_gradient_clip` and the three after it): the
    /// chunk policy steps as N4a's does (`learner.PolicyStep`).
    policy_gradient_clip: f32,
    policy_element_clip: f32,
    policy_beta2: f32,
    policy_muon: bool,
    sigma: f32,
    filter: f32,
    stiffness_filter: f32,
    policy_discount: f32,
    clip_ratio: f32,
    target_step: f32,
    counts_survival: bool,
    regression_steps: u32,
    root_target: bool,
    seed: u64,
    critic: bool,
    critic_options: robot_critic.Options,
    /// The reward's penalties in N4a's objective (`robot_track_resident.SimulatorGradient.differentiates_penalties`):
    /// counted where the chunk learner is scored by N4a's kernels (`learner.Options.differentiates_penalties`).
    differentiates_penalties: bool = false,
    /// The clips' styles (`dynaflow.OrderBook`), where the run's policy reads orders: made from the clips by whoever
    /// loaded them.
    order_book: dynaflow.OrderBook = .{},
    /// The inputs that played the clips (`dynaflow.InputBook`), where the run's policy reads the input: every clip of
    /// the fleet's, and every clip it is judged on by its reference (`dynaflow.inputsOfClip` makes a plain take's).
    input_book: dynaflow.InputBook = .{},
};

/// How many chunks a round's window holds: the recipe's, or as many as cover `collect` decisions.
pub fn windowChunks(recipe: Recipe, collect: u32) u32 {
    const chunk_decisions: u32 = @max(recipe.chunk_decisions, 1);
    const chunks_for_collect: u32 = (collect + chunk_decisions - 1) / chunk_decisions;
    const window_chunks: u32 = if (recipe.window_chunks > 0) recipe.window_chunks else chunks_for_collect;
    return @max(window_chunks, 1);
}

/// How many decisions each character makes in a round, for `collect` of the recipe's learner: what a slot of a stream
/// has to hold (`robot_stream.SlotShape.round_frames`).
pub fn windowDecisions(recipe: Recipe, collect: u32) u32 {
    return windowChunks(recipe, collect) * @max(recipe.chunk_decisions, 1);
}

/// THE CHUNK LEARNER's OPTIONS for `recipe` beside N4a's numbers `shared` (this file's head). The window: the recipe's
/// chunks, or as many of H decisions as cover `collect`. The slow average follows once a round, after the regression's
/// steps, warmed up as N4a's is (`learner.PolicySettings.average_warm_decay`): its keep a round the product of its
/// updates' warmed decays - once warm, the decay an update to the power of those steps (`average_keep`), the average
/// of the same last few hundred updates N4a's follows after each of its own.
pub fn learnerOptions(recipe: Recipe, shared: Shared) learner.Options {
    const chunk_decisions: u32 = @max(recipe.chunk_decisions, 1);
    var average_keep: f32 = 1;
    for (0..shared.regression_steps) |_| {
        average_keep *= shared.policy_average_decay;
    }
    const options: learner.Options = .{
        .chunk_decisions = chunk_decisions,
        .window_chunks = windowChunks(recipe, shared.collect),
        .beta = recipe.beta,
        .objective = recipe.objective,
        .floor_terms = recipe.floor_terms,
        .weights = recipe.weights,
        .aux = recipe.aux,
        .draws = recipe.draws,
        .shortcut = recipe.shortcut,
        .self_teaching = recipe.self_teaching,
        .rehearsal = recipe.rehearsal,
        .going_on = recipe.going_on,
        .rate_fall = recipe.policy_rate_fall,
        .deviation_terminates = recipe.deviation_terminates,
        .policy_lambda = recipe.policy_lambda,
        .times_ahead = recipe.times_ahead,
        .order_book = shared.order_book,
        .input_book = shared.input_book,
        .push_absorb_seconds = recipe.push_absorb_seconds,
        .cuts_at_new_input = recipe.cuts_at_new_input,
        .untaught_chunks = recipe.untaught_chunks,
        .lean = if (recipe.leans_on_leader) .while_following else .{},
        .exploration = shared.sigma,
        .chunk_exploration = recipe.chunk_exploration,
        .filter = shared.filter,
        .stiffness_filter = shared.stiffness_filter,
        .discount = shared.policy_discount,
        .counts_survival = shared.counts_survival,
        .differentiates_penalties = shared.differentiates_penalties,
        .clip_ratio = shared.clip_ratio,
        .target_step = shared.target_step,
        .regression_steps = shared.regression_steps,
        .critic = shared.critic,
        .critic_options = shared.critic_options,
        .policy = .{
            .hidden = shared.policy_hidden,
            .rows = shared.rows,
            .rate = shared.policy_rate,
            .average_keep = average_keep,
            .average_warm_decay = shared.policy_average_decay,
            .seed = shared.seed,
            .step = .{
                .beta2 = shared.policy_beta2,
                .clipped = .{
                    .gradient_clip = shared.policy_gradient_clip,
                    .element_clip = shared.policy_element_clip,
                    .muon_hidden = shared.policy_muon,
                },
            },
        },
        .seed = @truncate(shared.seed),
    };
    return options;
}

/// HOW THE JUDGE's ACTOR PLAYS (`learner.ChunkActor`) for `recipe` and the learner's `options`: the recipe's t0 and
/// Euler steps, the learner's decision filter, its condition's times ahead, its seed.
pub fn actorSettings(recipe: Recipe, options: learner.Options) learner.ActorSettings {
    const told: dynaflow.AfterSites = options.draws.afterSites();
    const settings: learner.ActorSettings = .{
        .sampler = .{
            .start_time = recipe.judge_start_time,
            .steps = recipe.judge_steps,
            .shares = .{ .offsets = options.filter, .stiffnesses = options.stiffness_filter },
        },
        .times_ahead = options.times_ahead,
        // A policy that reads orders is judged under its reference's own, as it trains, and one that reads the input
        // under what its reference answers.
        .orders = if (told == .order) .{ .reference = options.order_book } else .none,
        .inputs = if (told.readsInput()) .{ .reference = options.input_book } else .none,
        .noise_share = recipe.judge_noise_share,
        .seed = options.seed,
        .replan = recipe.judge_replan,
    };
    return settings;
}

/// ONE JUDGED CLIP's JUDGEMENT (`Run.judgeClip`), as N4a's are taken: from its starts, and whole from its first frame.
pub const ClipJudgement = struct {
    starts: track.Judgement,
    whole: track.Judgement,

    /// Whether the clip was completed whole: its one start ran to the clip's end without falling.
    pub fn isCompleted(judged: ClipJudgement) bool {
        const whole: track.Judgement = judged.whole;
        return whole.failures == 0 and whole.reached_end == whole.starts and whole.starts > 0;
    }
};

/// HOW THE JUDGE's ACTOR GENERATES (G2's protocol, the paper's sampling): `tracking`'s settings (`actorSettings`)
/// from noise - t0 = 0, `generation_sampler_steps` Euler steps, each chunk played whole - under the sites of
/// `site_mask` (`dynaflow.every_site`, `dynaflow.no_site`). What every judgement from noise starts from, and a page's
/// player generating (`Player.generationSettings`).
pub fn generationSettingsOf(tracking: learner.ActorSettings, site_mask: dynaflow.SiteMask) learner.ActorSettings {
    var settings: learner.ActorSettings = tracking;
    settings.sampler.start_time = 0;
    settings.sampler.steps = generation_sampler_steps;
    settings.replan = false;
    settings.site_mask = site_mask;
    return settings;
}

/// HOW A RUN OF `recipe` JUDGES ITS POLICY AS A PLAYER's (`Run.playedSettings`), `tracking` how it tracks: from noise
/// in `steps` Euler steps, no site given - in one step from as much of the noise as it rehearsed one from
/// (`learner.Rehearsal.one_step_noise`), where it rehearsed.
pub fn playedSettingsOf(
    recipe: Recipe,
    tracking: learner.ActorSettings,
    steps: u32,
) learner.ActorSettings {
    var settings: learner.ActorSettings = generationSettingsOf(tracking, dynaflow.no_site);
    settings.sampler.steps = steps;
    settings.sampler.tells_jump = false;
    const rehearsal: learner.Rehearsal = recipe.rehearsal;
    const rehearsed_one: bool = rehearsal.share > 0 and rehearsal.one_step_share > 0;
    if (steps == 1 and rehearsed_one) {
        settings.noise_share = rehearsal.one_step_noise;
    }
    return settings;
}

/// How long generation is watched from a clip's first frame, at most.
pub const generation_seconds: f32 = 10;

/// Coverage's and density's neighbours (5.9: k = 5, Naeem et al.'s).
pub const coverage_neighbours: usize = 5;

/// THE RETURNS' PROBE GENERATING (`Recipe.return_candidates`, v9's D2): the probe's own settings but for the drifted
/// starts - none: what bet D asks is the fallen starts' return, and each variant costs a character a start.
pub const returns_probe: track.ReturnProbe = .{ .drift_metres = &.{} };

/// GENERATION's FILE in a run's folder: a row a judged clip and a mode, each judgement (`GenerationJudgement.row`).
pub const generation_file_name: []const u8 = "generation.csv";

/// ONE ROLLOUT KEPT TO BE WATCHED (`GenerationRollouts.kept`, `G2Probe.kept_rollouts`): `frame_count` frames of the
/// model's positions one after another - its start, then after every decision it was watched.
pub const KeptRollout = struct {
    positions: []f32,
    frame_count: usize,

    /// The positions `positions` kept as the next frame: the room for them made when the rollout was.
    pub fn keep(kept: *KeptRollout, positions: []const f32) void {
        const width: usize = positions.len;
        const fits: bool = (kept.frame_count + 1) * width <= kept.positions.len;
        assertf(fits, @src(), "a kept rollout's frame {d} of {d} numbers past its room", .{ kept.frame_count, width });
        @memcpy(kept.positions[kept.frame_count * width ..][0..width], positions);
        kept.frame_count += 1;
    }
};

/// HOW A POLICY GENERATES FROM MANY NOISES (`Run.judgeGenerationRollouts`; v9's B4, made G2's by B4b, in the paper's
/// protocol by P1): `rollouts` characters from one standing pose - frame `start_frame` of the first judged clip -
/// each from its own noise, free, the reference held, watched `watched_seconds` at most: how many of their first
/// episodes ended in a fall within it (the judge's count, `track.Judgement.failures`), the decisions watched in all,
/// and every watched pose against the judged clips' poses pooled (null where too few were watched to tell).
pub const GenerationRollouts = struct {
    rollouts: u32,
    fell: u32,
    start_frame: usize,
    watched_seconds: f32,
    watched_decisions: u64,
    coverage: ?zn.CoverageDensity,
    /// THE ROLLOUTS KEPT TO BE WATCHED (`G2Probe.kept_rollouts`): the first ones' positions, a decision
    /// (`frame_seconds`) apart, `coordinate_count` numbers a frame, from the start to the fall or the watch's end.
    kept: []KeptRollout,
    frame_seconds: f32,
    coordinate_count: usize,

    /// The share of the rollouts that never fell while watched: G2's "at least 90% never fall".
    pub fn neverFellShare(judged: GenerationRollouts) f32 {
        const rollouts: f32 = _f32(@max(judged.rollouts, 1));
        return _f32(judged.rollouts - judged.fell) / rollouts;
    }

    /// How long a rollout was watched, on average: to its fall, or the watch's end - what still tells two policies
    /// apart while neither has a rollout that never falls.
    pub fn meanSecondsUp(judged: GenerationRollouts) f64 {
        return _f64(judged.watched_decisions) * judged.frame_seconds / _f64(@max(judged.rollouts, 1));
    }
};

/// G2's PROBE AS v8 WROTE IT (`archive/robotgpu_plan_v8.md` section 1; v9's B4b): from standing - frames where the
/// reference's head stands at `standing_share` of its highest, the returns' probe's rule
/// (`track.ReturnProbe.standing_share`) - each rollout watched `watch_seconds`; the pushed ones given `push_speed` m/s
/// `push_at_seconds` in, and watched as long again after it. `rollouts`: G2's 200, all from one standing pose (the
/// paper's 1,000) - what `--judge-saved` plays (a run plays its recipe's `generation_rollouts`). `kept_rollouts`: how
/// many of each play's rollouts keep their positions to be watched (`GenerationRollouts.kept`).
pub const G2Probe = struct {
    rollouts: u32 = 200,
    kept_rollouts: u32 = 4,
    standing_share: f32 = (track.ReturnProbe{}).standing_share,
    watch_seconds: f32 = 20,
    push_speed: f32 = 3,
    push_at_seconds: f32 = 4,
};

/// G2's probe as written.
pub const g2_probe: G2Probe = .{};

/// THE GET-UP PROBE (robotgpu_plan.md v9's 4.8, GU1; `Run.judgeGetUps`): from one LYING pose - the median frame of the
/// first judged clip that has frames where the reference's head is under `lying_share` of its highest - noises played
/// free (`Recipe.rise_steps`, no site given), each watched `watch_seconds` WHOLE: nothing ends an episode, neither a
/// fall nor the deviation end, since a body that gets up leaves every reference it began from. A rollout STANDS where
/// its head holds `stand_share` of the clip's highest head for `stand_hold_seconds`, on the floor (`floor_reach`).
/// `rollouts`: what `--judge-saved` plays (a run plays its recipe's `getup_rollouts`); `kept_rollouts` of them kept to
/// be watched.
pub const GetUpProbe = struct {
    rollouts: u32 = 32,
    kept_rollouts: u32 = 4,
    lying_share: f32 = 1.0 / 3.0,
    stand_share: f32 = (track.ReturnProbe{}).standing_share,
    stand_hold_seconds: f32 = 1,
    /// A STAND IS HELD ON THE FLOOR: some body's lowest point (`track.State.lowest`) within this of it, in metres,
    /// through the hold - a body thrown into the air with its head high is not standing (Dec 20: an untrained policy
    /// flung limp-fallen bodies 2 m up, and their heads counted).
    floor_reach: f32 = 0.05,
    /// Watched 20 s, as G2's rollouts and the paper's: the get-up clip's own rise from its median lying frame holds its
    /// stand 6.6 s in, and a lying pose does not say how long the takes lay there - a free generation may lie a while
    /// before it rises (10 s as first written; N14-2's last policy lay still through all of them, Dec 20).
    watch_seconds: f32 = 20,
    /// The limp falls' seed (`Run.judgeGetUpsFromFalls`): the same falls at every judgement and for every policy, so
    /// that two readings differ by their policies alone.
    fall_seed: u64 = 20261220,
    /// How each limp fall is made (`geno.LimpFall`: a shove of 0.5 to 3 m/s all round, a tumble, 4 s limp), its last
    /// two frames kept - the lie, and the velocity it ends with.
    limp_fall: geno.LimpFall = .{ .window_frames = 2 },
};

/// The get-up probe as written.
pub const getup_probe: GetUpProbe = .{};

/// WHERE A GET-UP STARTS (`lyingStart`): the judged clip, its frame, and its reference's highest head.
const LyingStart = struct {
    clip: usize,
    frame: usize,
    highest_head: f32,
};

/// WHAT THE SEARCH FOR A LYING START FOUND (`lyingStart`): the start where a clip lies, and in every case the lowest
/// head the clips' references reach, as a share of each clip's own highest - what a probe that finds none says.
const LyingSearch = struct {
    start: ?LyingStart,
    lowest_share: f32,
    /// The first clip's reference, as it was read: its frames, its root's lowest and highest place in the model's
    /// positions (the third number, a free root's height), and its head's lowest and highest.
    first_frames: usize = 0,
    first_root_low: f32 = 0,
    first_root_high: f32 = 0,
    first_head_low: f32 = 0,
    first_head_high: f32 = 0,
};

/// WHERE A GET-UP PROBE's BODIES START (`Run.playGetUps`): the clip they start on, each body's frame of it, the stand's
/// measure (the reference's highest head), and how the reading names the start - a judged clip and its frame, or the
/// limp falls (`from_falls`) made off the judged clip named.
const GetUpStarts = struct {
    clip: *const dance.Clip,
    frames: []usize,
    highest_head: f32,
    named_clip: usize,
    named_frame: usize,
    from_falls: bool,
};

/// HOW A POLICY GETS UP FROM NOISE (`Run.judgeGetUps`, `Run.judgeGetUpsFromFalls`, `GetUpProbe`): `rollouts`
/// characters from one lying pose - frame `start_frame` of the judged clip `start_clip` - or each from its own limp
/// fall off that clip (`from_falls`), each its own noise, watched `watched_seconds` whole; how many
/// STOOD, and of those how soon (the mean and the spread of the seconds to the hold's start); THE VARIETY - the mean
/// distance between the stood ones' places, each measured from where its own rollout began (from the limp falls, every
/// rollout begins somewhere else: their roots apart would measure the falls), in metres, on the floor; every watched
/// pose against the judged clips' poses pooled (null where too few were watched to tell); and the first rollouts kept
/// to be watched.
pub const GetUpRollouts = struct {
    /// Whether a judged clip lies at all; where none does, nothing was played and `lowest_share` says how low the
    /// clips' heads go, as a share of their highest.
    found_lying: bool,
    lowest_share: f32,
    search: LyingSearch,
    /// Whether each rollout began from its own limp fall (`Run.judgeGetUpsFromFalls`) rather than a clip's lying frame.
    from_falls: bool = false,
    rollouts: u32,
    stood: u32,
    start_clip: usize,
    start_frame: usize,
    watched_seconds: f32,
    mean_seconds_to_stand: f32,
    spread_seconds_to_stand: f32,
    stood_places_apart: f32,
    /// The rollouts whose episodes ended before the watch did, by why (`track.End`: a body whose numbers broke ends
    /// as lost; the clip's end), and the soonest of those ends, in seconds - a watch meant whole, reported where it
    /// was not.
    ended_early: u32 = 0,
    ended_lost: u32 = 0,
    ended_at_clip_end: u32 = 0,
    first_end_seconds: f32 = 0,
    coverage: ?zn.CoverageDensity,
    kept: []KeptRollout,
    frame_seconds: f32,
    coordinate_count: usize,
};

/// A GET-UP PROBE's FLEET OPTIONS (`Run.getUpOptions`; a page's get-up, `robot_lab.ChunkShow`): `judge_options` with
/// the reference held where each body starts (`track.Fleet.Options.reference_held`) and no drift end.
pub fn getUpOptionsOf(judge_options: track.Fleet.Options) track.Fleet.Options {
    var options: track.Fleet.Options = judge_options;
    options.reference_held = true;
    options.task.drift_end = (track.Task{}).drift_end;
    return options;
}

/// LIMITS THAT NEVER END AN EPISODE (`Run.judgeGetUps`; a page's get-up, `robot_lab.ChunkShow`): `base` with every
/// distance and angle of `rbt.Termination` past reach - a body getting up from the floor is far off any reference it
/// began from, and its watch is whole. A body whose numbers break still ends (`rbt.trackingBroken`).
pub fn neverEnding(base: rbt.Termination) rbt.Termination {
    var never: rbt.Termination = base;
    const info = @typeInfo(rbt.Termination).@"struct";
    inline for (info.field_names, info.field_types) |name, field_type| {
        if (field_type == f32) {
            @field(never, name) = 1.0e30;
        }
    }
    return never;
}

/// THE FIRST JUDGED CLIP WITH A LYING REFERENCE, AND ITS MEDIAN LYING FRAME (`GetUpProbe`): of `clips` in order, the
/// first whose reference's head is under `lying_share` of its highest at a frame an episode may start at (after the
/// first, a decision before the end) - the median of those frames, the body well down; no start where none lies or the
/// task names no head, and in every case the lowest head the clips reach (`LyingSearch`). Memory: scratch from `gpa`,
/// freed.
fn lyingStart(
    gpa: Allocator,
    m: *rbt.Model,
    clips: []const *const dance.Clip,
    options: track.Fleet.Options,
    lying_share: f32,
) !LyingSearch {
    var lowest_share: f32 = 1;
    var first: LyingSearch = .{ .start = null, .lowest_share = 1 };
    for (clips, 0..) |clip, clip_index| {
        const no_head: LyingSearch = .{ .start = null, .lowest_share = lowest_share };
        const heights: []f32 = try track.referenceHeadHeights(gpa, m, clip, options) orelse return no_head;
        defer gpa.free(heights);
        var highest_head: f32 = 0;
        var lowest_head: f32 = zm.floatMax(f32);
        for (heights) |height| {
            highest_head = @max(highest_head, height);
            lowest_head = @min(lowest_head, height);
        }
        lowest_share = @min(lowest_share, lowest_head / @max(highest_head, 1.0e-6));
        if (clip_index == 0) {
            first.first_frames = clip.frame_count;
            first.first_head_low = lowest_head;
            first.first_head_high = highest_head;
            first.first_root_low = zm.floatMax(f32);
            first.first_root_high = -zm.floatMax(f32);
            for (0..clip.frame_count) |frame| {
                const root_height: f32 = clip.pose(frame)[2];
                first.first_root_low = @min(first.first_root_low, root_height);
                first.first_root_high = @max(first.first_root_high, root_height);
            }
        }
        var lying_count: usize = 0;
        for (heights[1..], 1..) |height, frame| {
            const is_lying: bool = height < lying_share * highest_head;
            const leaves_a_decision: bool = frame + options.decide_every < clip.frame_count;
            if (is_lying and leaves_a_decision) {
                lying_count += 1;
            }
        }
        if (lying_count == 0) {
            continue;
        }
        // The median lying frame: the (lying_count / 2)-th in order.
        var seen: usize = 0;
        for (heights[1..], 1..) |height, frame| {
            const is_lying: bool = height < lying_share * highest_head;
            const leaves_a_decision: bool = frame + options.decide_every < clip.frame_count;
            if (is_lying and leaves_a_decision) {
                if (seen == lying_count / 2) {
                    const start: LyingStart = .{ .clip = clip_index, .frame = frame, .highest_head = highest_head };
                    first.start = start;
                    first.lowest_share = lowest_share;
                    return first;
                }
                seen += 1;
            }
        }
    }
    first.lowest_share = lowest_share;
    return first;
}

/// LIMP FALLS AS ONE CLIP (`limpFallsClip`, `Run.judgeGetUpsFromFalls`): 2 + d frames a fall, d the decision's frames
/// (four at Geno's two), one fall after the other - its last two, then its last d times more; fall k starts at frame
/// k(2 + d) + 1.
/// `highest_head`: the fallen-from clip's reference's highest head, the stand's measure.
pub const LimpFalls = struct {
    clip: dance.Clip,
    starts: []usize,
    highest_head: f32,
};

/// `count` LIMP FALLS AS ONE CLIP (GU3's first item; `Run.judgeGetUpsFromFalls`): each from its own standing frame of
/// `clip` - spread over the frames where its reference stands (`track.standingStarts`, `probe.stand_share` of its
/// highest head) - with the clip's own velocity there, shoved and tumbled by draws seeded `probe.fall_seed` and left
/// limp (`geno.limpFall`: no servo, the joints' ranges and damping alone): lies no take holds. Each fall's last two
/// frames, a clip frame apart, are its start - the pose and the velocity it ends with, the backward difference a start
/// reads (`track.resetToFrame`) - fall k's at frame k(2 + d) + 1; then its last frame d times more, d the decision's
/// frames (`options.decide_every`), so that the reference held there stands still (no difference into the next fall)
/// and every start leaves a decision (`Fleet.startAt`: frame + d before the clip's end). KEPT IN
/// THE RANGES where `boxes` are given: every step of each fall puts its hinges back in their ranges and its balls in
/// their boxes (`geno.LimpFall.boxes`), so the body settles as it can lie - limp and free, Geno's balls turn as they
/// please: a fall left 20 to 23 of them out of their boxes, the worst by 3.5 rad, a pose no body holds, which any pose
/// command (a place inside the boxes) snapped back, throwing the body 2 m up (Dec 20). Null where the task names no
/// head or the clip never stands. Memory: the clip and its starts in `arena`, never freed alone (no `deinit`); the
/// falls' scratch from `gpa`, freed.
pub fn limpFallsClip(
    gpa: Allocator,
    arena: Allocator,
    m: *rbt.Model,
    clip: *const dance.Clip,
    options: track.Fleet.Options,
    probe: GetUpProbe,
    boxes: ?[]const ?rbt.RotationBox,
    count: usize,
) !?LimpFalls {
    assertf(count >= 1, @src(), "{d} limp falls", .{count});
    const heights: []f32 = try track.referenceHeadHeights(arena, m, clip, options) orelse return null;
    var highest_head: f32 = 0;
    for (heights) |height| {
        highest_head = @max(highest_head, height);
    }
    const standing_frames: []usize =
        try track.standingStarts(arena, m, clip, options, probe.stand_share, count) orelse return null;
    const coordinate_count: usize = m.coordinate_count;
    const fall_frames: usize = 2;
    const frames_a_fall: usize = fall_frames + options.decide_every;
    const frame_count: usize = frames_a_fall * count;
    const targets: []f32 = try arena.alloc(f32, frame_count * coordinate_count);
    const residual: []f32 = try arena.alloc(f32, frame_count);
    const residual_body: []u32 = try arena.alloc(u32, frame_count);
    @memset(residual, 0);
    @memset(residual_body, 0);
    const starts: []usize = try arena.alloc(usize, count);
    var data: rbt.Data = try .init(gpa, m);
    defer data.deinit();
    var generator: Random.DefaultPrng = .init(probe.fall_seed);
    const random: Random = generator.random();
    var fall: geno.LimpFall = probe.limp_fall;
    fall.window_frames = fall_frames;
    fall.boxes = boxes;
    for (standing_frames, 0..) |standing_frame, index| {
        const first: usize = frames_a_fall * index;
        const window: []f32 = targets[first * coordinate_count ..][0 .. fall_frames * coordinate_count];
        try geno.limpFall(m, &data, clip, standing_frame, fall, random, clip.frame_time, window);
        // Its last frame twice more: the reference held at its start stands still, and the start leaves a decision.
        const last_frame: []const f32 = targets[(first + 1) * coordinate_count ..][0..coordinate_count];
        for (first + fall_frames..first + frames_a_fall) |copy| {
            @memcpy(targets[copy * coordinate_count ..][0..coordinate_count], last_frame);
        }
        starts[index] = first + 1;
    }
    const falls: LimpFalls = .{
        .clip = .{
            .gpa = arena,
            .frame_count = frame_count,
            .frame_time = clip.frame_time,
            .nq = coordinate_count,
            .targets = targets,
            .residual = residual,
            .residual_body = residual_body,
        },
        .starts = starts,
        .highest_head = highest_head,
    };
    return falls;
}

/// HOW STEERING IS JUDGED (`Run.judgeSteering`): legs of `leg_seconds` one after another, each read past its first
/// `settle_seconds` - a body takes a second to turn about at a walk.
pub const SteeringProbe = struct {
    leg_seconds: f32 = 3,
    settle_seconds: f32 = 1.25,

    /// A LEG: the way sent, turned from the character's first, or a stop.
    pub const Leg = struct { way_rad: f32 = 0, stops: bool = false };

    /// Straight on; a quarter left; a quarter right of the first, half a turn from there; about; and stop.
    pub const legs = [_]Leg{
        .{},
        .{ .way_rad = 0.5 * pi },
        .{ .way_rad = -0.5 * pi },
        .{ .way_rad = pi },
        .{ .way_rad = pi, .stops = true },
    };
};

/// WHAT STEERING READ (`Run.judgeSteering`): how many of the rollouts fell, and each leg's means.
pub const SteeringReading = struct {
    rollouts: u32,
    /// The speed asked, in m/s, but for the stop.
    speed: f32,
    fell: u32 = 0,
    /// How long a rollout stayed up, on average: to its fall, or the last leg's end.
    seconds_up: f32 = 0,
    legs: [SteeringProbe.legs.len]LegReading = @splat(.{}),

    /// A LEG's SUMS over the decisions read: the velocity along the way asked, across it, and how far from it the
    /// character faced.
    pub const LegReading = struct {
        along_sum: f64 = 0,
        across_sum: f64 = 0,
        turned_away_sum: f64 = 0,
        count: u32 = 0,

        fn add(
            read: *LegReading,
            velocity_along: f32,
            velocity_across: f32,
            turned_away_rad: f32,
        ) void {
            read.along_sum += velocity_along;
            read.across_sum += @abs(velocity_across);
            read.turned_away_sum += turned_away_rad;
            read.count += 1;
        }

        /// The mean velocity along the way asked, in m/s; 0 with nothing read.
        pub fn along(read: LegReading) f64 {
            return read.along_sum / _f64(@max(read.count, 1));
        }

        /// The mean speed across it, in m/s.
        pub fn across(read: LegReading) f64 {
            return read.across_sum / _f64(@max(read.count, 1));
        }

        /// The mean angle from it the character faced, in degrees.
        pub fn turnedAwayDeg(read: LegReading) f64 {
            const degrees_a_radian: f64 = 180.0 / @as(f64, pi);
            return degrees_a_radian * read.turned_away_sum / _f64(@max(read.count, 1));
        }
    };
};

/// `state`'s bodies' places seen from its root's trajectory frame (`rbt.trajectoryOf`: its point on the floor, its turn
/// about the vertical), appended to `places`, a body each.
fn appendPlaces(
    arena: Allocator,
    places: *ArrayList(Vec),
    state: track.State,
    root: usize,
) !void {
    const frame: rbt.Pose = rbt.trajectoryOf(dynaflow.bodyPose(state, root));
    const into_frame: Quat = zm.conjugate(frame.rot);
    try places.append(arena, zm.vec_zero);
    for (state.positions[1..]) |position| {
        try places.append(arena, zm.rotate(into_frame, position - frame.pos));
    }
}

/// `falls`' BODIES AS FALLEN STARTS (`track.FallenPose`; `Recipe.fallen_poses`): each limp fall as it lies, with the
/// velocity it ends with, and the frame to rise by - of every frame `book` labels a rise, a tenth of a second apart,
/// the one whose bodies lie nearest the fall's own once the clip is placed on it
/// (`Fleet.placeReferenceOnCharacter`): each body's place less its root's point on the floor, turned with the root's
/// turn about the vertical. Null where no frame rises. `fleet` holds the book's clips. Memory: `arena`'s, for as long
/// as the fleet begins episodes on them.
pub fn fallenPoses(
    arena: Allocator,
    fleet: *const track.Fleet,
    falls: LimpFalls,
    book: dynaflow.OrderBook,
) !?[]track.FallenPose {
    const m: *const rbt.Model = fleet.m;
    const body_count: usize = m.body_count;
    var data: rbt.Data = try .init(arena, m);
    var state: track.State = try .init(arena, body_count);
    // The rises' frames and their bodies' places.
    var rises: ArrayList(rbt.LyingFrame) = .empty;
    var places: ArrayList(Vec) = .empty;
    for (fleet.clips, 0..) |clip, clip_index| {
        const frames_apart: usize = @round(0.1 / clip.frame_time);
        const first_frame: usize = 1;
        const last_start: usize = clip.frame_count -| (fleet.options.decide_every + 1);
        var frame: usize = first_frame;
        while (frame < last_start) : (frame += frames_apart) {
            const is_rise: bool = book.styleOf(clip, frame) == .rise;
            if (!is_rise) {
                continue;
            }
            fleet.referenceStateInto(clip, @intCast(frame), &data, &state);
            try rises.append(arena, .{ .clip = @intCast(clip_index), .frame = @intCast(frame) });
            try appendPlaces(arena, &places, state, fleet.root);
        }
    }
    if (rises.items.len == 0) {
        return null;
    }
    const poses: []track.FallenPose = try arena.alloc(track.FallenPose, falls.starts.len);
    var own_places: ArrayList(Vec) = .empty;
    for (poses, falls.starts) |*pose, start| {
        fleet.referenceStateInto(&falls.clip, @intCast(start), &data, &state);
        own_places.clearRetainingCapacity();
        try appendPlaces(arena, &own_places, state, fleet.root);
        var nearest: usize = 0;
        var nearest_distance: f32 = inf(f32);
        for (0..rises.items.len) |rise| {
            var distance: f32 = 0;
            for (places.items[rise * body_count ..][0..body_count], own_places.items) |place, own_place| {
                const apart: Vec = place - own_place;
                distance += dot3(apart, apart);
            }
            if (distance < nearest_distance) {
                nearest_distance = distance;
                nearest = rise;
            }
        }
        pose.* = .{
            .positions = try arena.dupe(f32, data.joint_positions),
            .velocities = try arena.dupe(f32, data.joint_velocities),
            .clip = rises.items[nearest].clip,
            .frame = rises.items[nearest].frame,
        };
    }
    return poses;
}

/// HOW G2's ROLLOUTS PLAY (`Run.judgeGenerationRollouts`): `steps` Euler steps from the noise - each told its size
/// where `tells_jump` (the shortcut's sampler, `Recipe.generation_jumps`) - and whether each rollout is pushed
/// (`G2Probe`).
pub const RolloutPlay = struct {
    steps: u32,
    tells_jump: bool = false,
    pushed: bool = false,

    /// G2's own: the paper's five Euler steps, unpushed.
    pub const five_steps: RolloutPlay = .{ .steps = generation_sampler_steps };
    /// What G2's coverage is read against: one Euler step from the noise, untold.
    pub const one_step: RolloutPlay = .{ .steps = 1 };
    /// G2's push: each rollout pushed, played in as many steps as a user plays him in (`Recipe.play_steps`) - G2's
    /// five Euler steps by default.
    pub fn pushedIn(steps: u32) RolloutPlay {
        return .{ .steps = steps, .pushed = true };
    }
};

/// G2's THREE NUMBERS (`archive/robotgpu_plan_v8.md` section 1; v9's B4b): of the rollouts played in five Euler steps
/// (`RolloutPlay.five_steps`), the share that never fell (G2: 0.9 or more); their poses' coverage of the clips' over
/// the one-step sampler's (`RolloutPlay.one_step`), each the mean over the plays read (G2: 2 or more); and of the
/// pushed ones (`RolloutPlay.pushedIn`), the share that stayed up (G2: 0.8 or more). Any other play - the
/// shortcut's sampler - counts in none.
pub const G2Reading = struct {
    rollouts: u32 = 0,
    never_fell: u32 = 0,
    coverage_sum: f64 = 0,
    coverage_clips: u32 = 0,
    one_step_coverage_sum: f64 = 0,
    one_step_clips: u32 = 0,
    pushed: u32 = 0,
    stayed_up: u32 = 0,

    /// One clip's rollouts, played as `play`.
    pub fn add(reading: *G2Reading, play: RolloutPlay, judged: GenerationRollouts) void {
        const is_g2_own: bool = std.meta.eql(play, RolloutPlay.five_steps);
        const is_one_step: bool = std.meta.eql(play, RolloutPlay.one_step);
        const is_pushed: bool = std.meta.eql(play, RolloutPlay.pushedIn(play.steps));
        if (is_g2_own) {
            reading.rollouts += judged.rollouts;
            reading.never_fell += judged.rollouts - judged.fell;
            if (judged.coverage) |reached| {
                reading.coverage_sum += reached.coverage;
                reading.coverage_clips += 1;
            }
        } else if (is_one_step) {
            if (judged.coverage) |reached| {
                reading.one_step_coverage_sum += reached.coverage;
                reading.one_step_clips += 1;
            }
        } else if (is_pushed) {
            reading.pushed += judged.rollouts;
            reading.stayed_up += judged.rollouts - judged.fell;
        }
    }

    /// The share of G2's own rollouts that never fell; null with none.
    pub fn neverFellShare(reading: G2Reading) ?f32 {
        if (reading.rollouts == 0) {
            return null;
        }
        return _f32(reading.never_fell) / _f32(reading.rollouts);
    }

    /// The five steps' mean coverage over the one step's; null where either has no clip, or the one step none.
    pub fn coverageRatio(reading: G2Reading) ?f32 {
        const both_read: bool = reading.coverage_clips > 0 and reading.one_step_clips > 0;
        if (!both_read) {
            return null;
        }
        const five_steps_mean: f64 = reading.coverage_sum / _f64(reading.coverage_clips);
        const one_step_mean: f64 = reading.one_step_coverage_sum / _f64(reading.one_step_clips);
        if (one_step_mean == 0) {
            return null;
        }
        return @floatCast(five_steps_mean / one_step_mean);
    }

    /// The share of the pushed rollouts that stayed up; null with none.
    pub fn stayedUpShare(reading: G2Reading) ?f32 {
        if (reading.pushed == 0) {
            return null;
        }
        return _f32(reading.stayed_up) / _f32(reading.pushed);
    }
};

/// HOW A POLICY GENERATES ON ONE CLIP (`Run.judgeGeneration`): one start at the clip's first frame, watched
/// `generation_seconds` at most - or to a fall, or the clip's end - under one mask: every site masked (free) or every
/// site given.
pub const GenerationJudgement = struct {
    /// Whether every site was given, or none.
    sites_given: bool,
    /// The seconds watched - the fall's decision among them - and whether the start fell.
    seconds: f32,
    fell: bool,
    /// The condition's sites' pose errors, averaged over the decisions the character lived through
    /// (`dynaflow.poseErrorsOver`): MPKPE, from the root, and G-MPKPE, in the world - what giving the sites asks to be
    /// met; free, how far from the clip generation goes.
    keypoints: dynaflow.PoseErrors,
    /// Those decisions' poses against the clip's own (`zn.coverageDensity`, `dynaflow.posePointInto`): how much of
    /// the clip's poses it reaches, and whether it stays where they are. Null where too few were watched to tell.
    coverage: ?zn.CoverageDensity,
    /// The chunks whose sampling failed, played as zeros (`learner.ChunkActor.failed_chunks`).
    failed_chunks: u32,

    /// `generation_file_name`'s first line. Coverage and density are -1 where they are null.
    pub const header: []const u8 =
        "iteration,minutes,clip,mode,seconds,fell,mpkpe_mm,g_mpkpe_mm,coverage,density,failed_chunks\n";

    /// The mode as a row names it.
    pub fn modeName(judged: GenerationJudgement) []const u8 {
        return if (judged.sites_given) "sites_given" else "free";
    }

    /// Coverage as a row and a line say it: -1 where it could not be measured.
    pub fn coverageSaid(judged: GenerationJudgement) f64 {
        return if (judged.coverage) |reached| reached.coverage else -1;
    }

    /// Density as a row and a line say it: -1 where it could not be measured.
    pub fn densitySaid(judged: GenerationJudgement) f64 {
        return if (judged.coverage) |reached| reached.density else -1;
    }

    /// The judgement's row of `generation_file_name` - judged at `iteration` after `training_minutes`, on the clip
    /// `clip_label` - appended to `rows`. Memory: `gpa`'s, the list's.
    pub fn appendRow(
        judged: GenerationJudgement,
        gpa: Allocator,
        rows: *ArrayList(u8),
        iteration: u64,
        training_minutes: f32,
        clip_label: []const u8,
    ) !void {
        var row_buffer: [320]u8 = undefined;
        const row: []const u8 = try bufPrint(&row_buffer, "{d},{d:.2},{s},{s},{d:.2},{d},{d:.1},{d:.1},{d:.4}," ++
            "{d:.4},{d}\n", .{
            iteration,
            training_minutes,
            clip_label,
            judged.modeName(),
            judged.seconds,
            @intFromBool(judged.fell),
            judged.keypoints.relative_mm,
            judged.keypoints.world_mm,
            judged.coverageSaid(),
            judged.densitySaid(),
            judged.failed_chunks,
        });
        try rows.appendSlice(gpa, row);
    }
};

/// THE CHUNK POLICY's FILE in a run's folder (`Run.encodePolicy`), written at each judgement of the policy: the
/// trained weights and their slow average, of the round just judged - what another run starts from - with what its
/// rows mean (`Meaning`), and where the run stood then (`Progress`): what the run itself, started again in its
/// folder, carries on from (`Run.carryOn`).
pub const policy_file_name: []const u8 = "chunk_policy.znet";

/// WHAT A POLICY's ROWS MEAN, kept in its file beside the weights: weights read by a run that makes its rows otherwise
/// would act wrong without a word - their widths are the same. Four blocks, and a fifth where the policy reads the
/// input:
///
///     `mean_block`, `spread_block`   the features' normaliser the rows were made with - ADOPTED by a reader
///                                    (`Run.readPolicy`): a policy read under other clips reads its rows as it was
///                                    trained to, N4a's rule for a resumed run
///     `rule_block`                   the numbers the rows and the choices were made under (`Rule`) - COMPARED: a
///                                    reader is refused by the first that differs (`Run.meaningProblem`), but for how
///                                    far a limb's stiffness reaches, in whose measure a reader takes the policy's
///                                    numbers over (`Run.readPolicy`)
///     `boxes_block`                  every joint's rotation box (`track.Fleet.rotation_boxes`) - COMPARED where the
///                                    fleet is commanded by pose, a command being a place in them; a tracker's only
///                                    clamp its targets. A reader whose clips are a stream's makes its fleet in the
///                                    file's (`readBoxes`): a stream is changed from one day to the next
///     `input_block`                  how the input is read (`input_numbers`) - COMPARED. A policy told an order, or
///                                    nothing, has no such block: its file means what it meant before there was one
///
/// A file without `rule_block` was written before a file said this: it is read as the reader's own rows.
pub const Meaning = struct {
    pub const mean_block: []const u8 = "dynaflow_normalizer_mean";
    pub const spread_block: []const u8 = "dynaflow_normalizer_spread";
    pub const rule_block: []const u8 = "dynaflow_rule";
    pub const boxes_block: []const u8 = "dynaflow_boxes";
    pub const input_block: []const u8 = "dynaflow_input";
    /// The rule's first numbers, in the block's order (`Rule`).
    const rule_names: [5][]const u8 = .{
        "whether the root is a target",
        "the physics steps a decision holds",
        "the decision filter's share for the joints",
        "the decision filter's share for the stiffnesses",
        "the action's scale",
    };
    /// The lean's numbers, after those, in the file of a policy that leans.
    const lean_names: [2][]const u8 = .{
        "the flow time up to which nothing of his leader's pose is under his choice",
        "the flow time from which all of his leader's pose is under his choice",
    };
    /// The drive's numbers, in the file of a policy whose joints are driven otherwise than by default.
    const drive_names: [2][]const u8 = .{
        "how heavy the flywheels in his joints are",
        "how fast his joints' springs swing",
    };

    /// WHICH NUMBERS A FILE's RULE HAS BESIDE THE NAMED ONES, as the first number of its block's shape says it: 1, and
    /// 1 more for a policy that leans on its leader's pose (`dynaflow.Lean`), 2 more for one whose limbs' stiffness has
    /// another reach than the servo's law by default (`rbt.ServoLaw.stiffness_octaves`), and 4 more for one that has
    /// learned in a body driven otherwise than by default (`geno.Drive`). A build from before there was one of them
    /// refuses such a file, where it would have played it otherwise than it was trained.
    const RuleLayout = struct {
        leans: bool = false,
        has_own_reach: bool = false,
        has_own_drive: bool = false,

        fn version(layout: RuleLayout) u32 {
            const for_lean: u32 = if (layout.leans) 1 else 0;
            const for_reach: u32 = if (layout.has_own_reach) 2 else 0;
            const for_drive: u32 = if (layout.has_own_drive) 4 else 0;
            return 1 + for_lean + for_reach + for_drive;
        }

        /// The layout that a block's version says; null for one no build has written.
        fn of(version_said: u32) ?RuleLayout {
            for ([_]bool{ false, true }) |leans| {
                for ([_]bool{ false, true }) |has_own_reach| {
                    for ([_]bool{ false, true }) |has_own_drive| {
                        const layout: RuleLayout = .{
                            .leans = leans,
                            .has_own_reach = has_own_reach,
                            .has_own_drive = has_own_drive,
                        };
                        if (layout.version() == version_said) {
                            return layout;
                        }
                    }
                }
            }
            return null;
        }

        /// Where the reach stands, if it is there: after the lean's two.
        fn reachAt(layout: RuleLayout) usize {
            return if (layout.leans) rule_names.len + lean_names.len else rule_names.len;
        }

        /// Where the drive's two stand, if they are there: after the reach.
        fn driveAt(layout: RuleLayout) usize {
            return if (layout.has_own_reach) layout.reachAt() + 1 else layout.reachAt();
        }

        /// Where the times ahead begin: after everything else.
        fn timesAt(layout: RuleLayout) usize {
            return if (layout.has_own_drive) layout.driveAt() + drive_names.len else layout.driveAt();
        }

        /// What the number `index` is.
        fn nameOf(layout: RuleLayout, index: usize) []const u8 {
            if (index < rule_names.len) {
                return rule_names[index];
            }
            if (index < layout.reachAt()) {
                return lean_names[index - rule_names.len];
            }
            if (index < layout.driveAt()) {
                return "how far a limb's stiffness reaches";
            }
            if (index < layout.timesAt()) {
                return drive_names[index - layout.driveAt()];
            }
            return "the condition's times ahead";
        }
    };

    /// THE RULE's NUMBERS, as a file keeps them: the named ones (`rule_names`), the lean's two where the policy leans,
    /// how many octaves a limb's stiffness reaches where that is not the law's own, how the body it learned in is
    /// driven where that is not the default, and the condition's times ahead.
    /// Memory: the `gpa` of whoever made it, the caller's.
    const Rule = struct {
        numbers: []f32,
        layout: RuleLayout,

        /// The block's shape: its layout, and how many times ahead it holds.
        fn shape(rule: Rule) [2]u32 {
            return .{ rule.layout.version(), @intCast(rule.timesAhead().len) };
        }

        fn lean(rule: Rule) dynaflow.Lean {
            if (!rule.layout.leans) {
                return .{};
            }
            return .{ .from = rule.numbers[rule_names.len], .whole_from = rule.numbers[rule_names.len + 1] };
        }

        fn stiffnessOctaves(rule: Rule) f32 {
            return if (rule.layout.has_own_reach) rule.numbers[rule.layout.reachAt()] else law_octaves;
        }

        fn drive(rule: Rule) geno.Drive {
            if (!rule.layout.has_own_drive) {
                return .{};
            }
            const at: usize = rule.layout.driveAt();
            return .{ .flywheels = rule.numbers[at], .hertz = rule.numbers[at + 1] };
        }

        fn timesAhead(rule: Rule) []f32 {
            return rule.numbers[rule.layout.timesAt()..];
        }

        /// This rule for a body driven as `driven` says, and all else as it is. Memory: `gpa`'s, the caller's.
        fn drivenAs(rule: Rule, gpa: Allocator, driven: geno.Drive) !Rule {
            var layout: RuleLayout = rule.layout;
            layout.has_own_drive = !std.meta.eql(driven, geno.Drive{});
            const times: []const f32 = rule.timesAhead();
            const numbers: []f32 = try gpa.alloc(f32, layout.timesAt() + times.len);
            const drive_at: usize = layout.driveAt();
            @memcpy(numbers[0..drive_at], rule.numbers[0..drive_at]);
            if (layout.has_own_drive) {
                numbers[drive_at..][0..drive_names.len].* = .{ driven.flywheels, driven.hertz };
            }
            @memcpy(numbers[layout.timesAt()..], times);
            return .{ .numbers = numbers, .layout = layout };
        }

        /// The rule in a file's bytes: `error.BlockShapeDiffers` for a layout this build does not know.
        fn read(gpa: Allocator, bytes: []const u8) !Rule {
            var block_shape: [2]u32 = undefined;
            try NetworkFile.readShape(bytes, rule_block, &block_shape);
            const layout: RuleLayout = RuleLayout.of(block_shape[0]) orelse return error.BlockShapeDiffers;
            const numbers: []f32 = try gpa.alloc(f32, layout.timesAt() + block_shape[1]);
            errdefer gpa.free(numbers);
            try NetworkFile.readBlock(bytes, rule_block, &block_shape, numbers);
            return .{ .numbers = numbers, .layout = layout };
        }
    };

    /// How many octaves a limb's stiffness reaches by the servo's law itself: what a file that says nothing of it
    /// means.
    const law_octaves: f32 = (rbt.ServoLaw{}).stiffness_octaves;

    /// Whether a limb's stiffness can reach so many octaves.
    fn isUsableReach(octaves: f32) bool {
        return isFinite(octaves) and octaves > 0;
    }

    /// A box's numbers: whether the joint has one (1 or 0), then its center, its low corner and its high one - zeros
    /// for a joint without.
    const box_numbers: usize = 1 + 4 + 3 + 3;
    /// HOW THIS BUILD READS THE INPUT (`dynaflow.inputInto`): how many numbers say what is asked, how long ago the path
    /// behind is told, in decisions, and 1 for a heading read untilted.
    const input_numbers: [1 + dynaflow.path_times.len + 1]f32 = numbers: {
        var numbers: [1 + dynaflow.path_times.len + 1]f32 = undefined;
        numbers[0] = _f32(character_input.number_count);
        for (numbers[1..][0..dynaflow.path_times.len], dynaflow.path_times) |*number, decisions_ago| {
            number.* = _f32(decisions_ago);
        }
        numbers[numbers.len - 1] = 1;
        break :numbers numbers;
    };
    /// The input block's shape: its layout's version, and how many numbers it holds.
    const input_shape: [2]u32 = .{ 1, input_numbers.len };

    /// Whether a file's bytes say what its rows mean.
    pub fn isSaidBy(bytes: []const u8) !bool {
        return NetworkFile.hasBlock(bytes, rule_block);
    }

    /// How many octaves the policy's limbs' stiffnesses reach (`rbt.ServoLaw.stiffness_octaves`), by a file that says
    /// what its rows mean. Memory: `gpa` holds the rule while it is read.
    pub fn reachIn(gpa: Allocator, bytes: []const u8) !f32 {
        const rule: Rule = try .read(gpa, bytes);
        defer gpa.free(rule.numbers);
        return rule.stiffnessOctaves();
    }

    /// How the joints of the body that the policy learned with are driven (`geno.Drive`), by a file that says what its
    /// rows mean. Memory: `gpa` holds the rule while it is read.
    pub fn driveIn(gpa: Allocator, bytes: []const u8) !geno.Drive {
        const rule: Rule = try .read(gpa, bytes);
        defer gpa.free(rule.numbers);
        return rule.drive();
    }

    /// EVERY JOINT's ROTATION BOX, as a file keeps them: null for a joint without. Memory: `gpa`'s, the caller's.
    pub fn readBoxes(gpa: Allocator, bytes: []const u8) ![]?rbt.RotationBox {
        var shape: [1]u32 = undefined;
        try NetworkFile.readShape(bytes, boxes_block, &shape);
        const joint_count: usize = shape[0];
        const numbers: []f32 = try gpa.alloc(f32, joint_count * box_numbers);
        defer gpa.free(numbers);
        try NetworkFile.readBlock(bytes, boxes_block, &shape, numbers);
        const are_finite: bool = robot_critic.allFinite(numbers);
        if (!are_finite) {
            return error.PolicyMeaningNotFinite;
        }
        const boxes: []?rbt.RotationBox = try gpa.alloc(?rbt.RotationBox, joint_count);
        for (boxes, 0..) |*box, joint| {
            const of_joint: []const f32 = numbers[joint * box_numbers ..][0..box_numbers];
            const has_box: bool = of_joint[0] == 1;
            box.* = if (has_box) .{
                .center = of_joint[1..5].*,
                .low = vec(of_joint[5], of_joint[6], of_joint[7]),
                .high = vec(of_joint[8], of_joint[9], of_joint[10]),
            } else null;
        }
        return boxes;
    }

    /// WHETHER A FILE's POLICY READS THE INPUT AS THIS BUILD WRITES IT. False for one that was told something else.
    fn readsThisInput(bytes: []const u8) !bool {
        var stored: [input_numbers.len]f32 = undefined;
        NetworkFile.readBlock(bytes, input_block, &input_shape, &stored) catch |err| switch (err) {
            error.BlockMissing, error.BlockShapeDiffers => return false,
            else => return err,
        };
        return eql(f32, &stored, &input_numbers);
    }
};

/// WHERE A RUN STANDS, kept in its policy's file beside the weights (the block `block_name`): the rounds it has
/// learned, the minutes it has trained - the judgements' left out, as its lines count them - the updates its policy's
/// average has followed, and whether that average was warm from its start (a run started from another's file). A run
/// started again in its folder carries on from these (`Run.carryOn`): its next window draws what an uninterrupted
/// run's would. Each number is kept an f32, whole numbers exactly up to 2^24 (`most_whole`).
pub const Progress = struct {
    rounds: u64,
    training_minutes: f32,
    updates: u32,
    average_is_warm: bool,

    const number_count: u32 = 4;
    /// The largest whole number an f32 holds with every whole number below it.
    const most_whole: u32 = 1 << 24;
    pub const block_name: []const u8 = "dynaflow_progress";
    /// The block's shape: its layout's version, and how many numbers it holds.
    pub const shape: [2]u32 = .{ 1, number_count };

    /// The block's numbers: rounds, minutes, updates, warm (1) or not (0). Null where a count is past what an f32
    /// holds exactly.
    fn numbers(progress: Progress) ?[number_count]f32 {
        if (progress.rounds > most_whole or progress.updates > most_whole) {
            return null;
        }
        const warm: f32 = if (progress.average_is_warm) 1 else 0;
        const made: [number_count]f32 = .{
            _f32(progress.rounds),
            progress.training_minutes,
            _f32(progress.updates),
            warm,
        };
        return made;
    }

    /// THE PROGRESS A FILE KEEPS (`encodePolicy`'s bytes): null where it keeps none - another run's start file, or
    /// one written before a run could be carried on; `error.ProgressNotWhole` where its numbers are not a progress.
    pub fn read(bytes: []const u8) !?Progress {
        const has_progress: bool = try NetworkFile.hasBlock(bytes, block_name);
        if (!has_progress) {
            return null;
        }
        var block: [number_count]f32 = undefined;
        try NetworkFile.readBlock(bytes, block_name, &shape, &block);
        return fromNumbers(block) orelse error.ProgressNotWhole;
    }

    /// The progress a block's numbers say; null where one is not finite, below zero, or not whole where it counts.
    fn fromNumbers(block: [number_count]f32) ?Progress {
        if (!robot_critic.allFinite(&block)) {
            return null;
        }
        const rounds: f32 = block[0];
        const minutes: f32 = block[1];
        const updates: f32 = block[2];
        const warm: f32 = block[3];
        const most: f32 = _f32(most_whole);
        const counts_whole: bool = rounds == @floor(rounds) and updates == @floor(updates);
        const counts_in_range: bool = rounds >= 0 and rounds <= most and updates >= 0 and updates <= most;
        const rest_in_range: bool = minutes >= 0 and (warm == 0 or warm == 1);
        if (!counts_whole or !counts_in_range or !rest_in_range) {
            return null;
        }
        const progress: Progress = .{
            .rounds = @trunc(rounds),
            .training_minutes = minutes,
            .updates = @trunc(updates),
            .average_is_warm = warm == 1,
        };
        return progress;
    }
};

/// HOW FAR A RUN's PUSHES HAVE OPENED (`robot.PushTop`), kept beside its progress (`Progress`) in a block of its own -
/// a file written before it was kept (Dec 24) still reads: the share of their range that is open, and the training
/// hours they began at, below zero while they wait for their take-off.
pub const KeptPushes = struct {
    share: f32,
    began_hours: ?f32,

    pub const block_name: []const u8 = "dynaflow_pushes";
    /// The block's shape: its layout's version, and how many numbers it holds.
    pub const shape: [2]u32 = .{ 1, 2 };

    fn of(top: rbt.PushTop) KeptPushes {
        return .{ .share = top.share, .began_hours = top.began_hours };
    }

    fn numbers(kept: KeptPushes) [2]f32 {
        return .{ kept.share, kept.began_hours orelse -1 };
    }

    /// What a file keeps of them (`encodePolicy`'s bytes): null where it keeps nothing; `error.ProgressNotWhole` where
    /// its numbers are not a share and an hour.
    fn read(bytes: []const u8) !?KeptPushes {
        const has_pushes: bool = try NetworkFile.hasBlock(bytes, block_name);
        if (!has_pushes) {
            return null;
        }
        var block: [2]f32 = undefined;
        try NetworkFile.readBlock(bytes, block_name, &shape, &block);
        const share: f32 = block[0];
        const began_hours: f32 = block[1];
        const are_theirs: bool = robot_critic.allFinite(&block) and share >= 0 and share <= 1;
        if (!are_theirs) {
            return error.ProgressNotWhole;
        }
        const waits_for_take_off: bool = began_hours < 0;
        return .{ .share = share, .began_hours = if (waits_for_take_off) null else began_hours };
    }
};

/// THE POLICY AS A PLAYER's FILE (robotgpu_plan.md 4.9, PH1): what a page plays a night's policy from, with no kit
/// and no run - written by the trainer from a run's policy (`Run.encodePlayer`; `geno_trainer --judge-saved
/// --player=<file>`), read by `Player.read`. Its blocks are the policy's file's own, under their names and shapes:
/// the slow average alone - the judge's weights, f32 as trained (P3) - laid out for `ChunkPolicy.fileShape` (the
/// network's widths, the layout, the command form); the features' normaliser, the rule, the boxes and how the input is
/// read, where it is (`Meaning`); and how the judge plays it (`play_block`). Half the policy's file: no trained
/// weights, no progress, no critic.
pub const player_file_name: []const u8 = "chunk_player.znet";

/// A POLICY TO PLAY (`player_file_name`): the slow average and its forward, with everything the judge's actor and its
/// fleet read - the actor's `Played` (`played`), its settings, tracking and generating (`trackingSettings`,
/// `generationSettings`), and the fleet's options (`fleetOptions`) - so that a page plays the policy as its run's
/// judge did, to the bit (robotgpu_plan.md 4.9's check). Memory: `gpa`'s, freed by `deinit`.
pub const Player = struct {
    /// HOW THE JUDGE PLAYS THE POLICY, a block of its own (its shape: `playShape`): tracking's t0 and its sampler's
    /// Euler steps (`Recipe.judge_start_time`, `judge_steps`), whether every decision replans its chunk
    /// (`Recipe.judge_replan`), and whether the action commands the limbs' stiffness
    /// (`track.Fleet.Options.limb_stiffness`) - 1 or 0 for a yes or a no.
    pub const play_block: []const u8 = "dynaflow_play";
    const play_names: [4][]const u8 = .{
        "tracking's t0",
        "tracking's sampler steps",
        "whether every decision replans its chunk",
        "whether the action commands the limbs' stiffness",
    };

    /// The play block's shape, its version then how many numbers it holds, for a policy told `told` after its sites:
    /// VERSION 2 WHERE THAT IS THE INPUT, which a page built before there was one refuses - it takes any condition
    /// wider than the sites' for an order's. VERSION 3 where it was handed its motion too (`is_handed_its_motion`),
    /// which a page built before would play from noise. Every other file is version 1's, as it always was.
    fn playShape(told: dynaflow.AfterSites, is_handed_its_motion: bool) [2]u32 {
        const input_version: u32 = if (is_handed_its_motion) handed_version else 2;
        const version: u32 = if (told.readsInput()) input_version else 1;
        return .{ version, play_names.len };
    }

    const handed_version: u32 = 3;

    /// The forward the weights run through (`learner.HostForward`), and the weights: the slow average, laid out as
    /// the kit lays them. None for one who plays from his file (`readInPlace`): his forward has them there.
    forward: learner.HostForward,
    weights: []f32,
    /// The rule the rows are made under - its normaliser's numbers the player's own - the rows' layout, and what a
    /// choice commands.
    rule: dynaflow.BlockRule,
    layout: dynaflow.ChunkLayout,
    command: track.CommandForm,
    /// The decision's filter (its shares, the joints' and the stiffnesses'), the action's scale and the condition's
    /// times ahead, as trained.
    shares: track.DecisionShares,
    action_scale: f32,
    /// How far each limb's stiffness reaches (`track.Gains.stiffness_octaves`), as trained.
    stiffness_octaves: f32,
    /// How the joints of the body that he learned with are driven. Whoever plays him builds that body
    /// (`geno.Drive.putInto`).
    drive: geno.Drive,
    times_ahead: []u32,
    /// What it is told after its sites, by its condition's width: nothing, an order, or the input.
    told: dynaflow.AfterSites,
    /// Every joint's rotation box, the training fleet's; null for a joint without.
    boxes: []?rbt.RotationBox,
    /// How the judge plays it (`play_block`).
    tracking_start_time: f32,
    tracking_steps: u32,
    replans: bool,
    limb_stiffness: bool,
    /// It reads the input, and training handed it most of its motion (`dynaflow.WindowDraw.isHandedItsMotion`).
    is_handed_its_motion: bool = false,

    /// The play block's numbers (`play_names`): the judge's, from its recipe, and whether the fleet's action commands
    /// the limbs' stiffness.
    fn playNumbers(recipe: Recipe, limb_stiffness: bool) [play_names.len]f32 {
        const replans: f32 = if (recipe.judge_replan) 1 else 0;
        const commands_stiffness: f32 = if (limb_stiffness) 1 else 0;
        const numbers: [play_names.len]f32 = .{
            recipe.judge_start_time,
            _f32(recipe.judge_steps),
            replans,
            commands_stiffness,
        };
        return numbers;
    }

    /// THE PLAYER IN `bytes` (`Run.encodePlayer`'s): its sizes from the blocks' shapes, each block read and checked -
    /// the layout's widths the network's, every number finite, every count whole - with no kit and no run. Refused
    /// otherwise (`error.PlayerRefused`, or the file's own `kit_mlp.NetworkFile.ReadError`), nothing kept. Memory:
    /// `gpa`'s, freed by `deinit`.
    pub fn read(gpa: Allocator, bytes: []const u8) !Player {
        return readWith(gpa, bytes, .widened);
    }

    /// `read`, FOR ONE WHO PLAYS FROM HIS FILE: his weights stay where they lie in `bytes`, which the caller keeps as
    /// long as he plays (`learner.HostForward.in_file`). Nothing to wait for, and in bfloat16 a third of the memory:
    /// 6 MB for the file alone, where with its weights widened there are 12 more. He says the same, to the bit.
    pub fn readInPlace(gpa: Allocator, bytes: []const u8) !Player {
        return readWith(gpa, bytes, .in_place);
    }

    /// Where a player's weights are: his own, each an f32, or his file's where they lie.
    const WeightsKept = enum { widened, in_place };

    fn readWith(gpa: Allocator, bytes: []const u8, kept: WeightsKept) !Player {
        var play_shape: [2]u32 = undefined;
        try NetworkFile.readShape(bytes, play_block, &play_shape);
        var play_numbers: [play_names.len]f32 = undefined;
        try NetworkFile.readBlock(bytes, play_block, &play_shape, &play_numbers);
        var player: Player = try readPlayedAs(gpa, bytes, play_numbers, kept);
        player.is_handed_its_motion = play_shape[0] == handed_version;
        // A play block of another version than its policy's is refused (`playShape`).
        const own_shape: [2]u32 = playShape(player.told, player.is_handed_its_motion);
        const version_usable: bool = eql(u32, &play_shape, &own_shape);
        if (!version_usable) {
            player.deinit(gpa);
            return error.PlayerRefused;
        }
        return player;
    }

    /// THE PLAYER A RUN's OWN POLICY MAKES (`Run.encodePolicy`'s `bytes`, `policy_file_name`), with no player's file
    /// written first: what a run has saved so far, to be watched while it trains. Its slow average; and its
    /// normaliser, rule and boxes THE FILE's, as trained - a pose command is a place in those boxes, so that boxes
    /// measured again, on other takes, would make other poses of the same numbers. How the judge plays it is not in
    /// that file: it is the run's `recipe`'s, with whether its fleet's action commands the limbs' stiffness; and so is
    /// whether it was handed its motion. Refused, and its memory, as `read`'s.
    pub fn readPolicy(
        gpa: Allocator,
        bytes: []const u8,
        recipe: Recipe,
        limb_stiffness: bool,
    ) !Player {
        var player: Player = try readPlayedAs(gpa, bytes, playNumbers(recipe, limb_stiffness), .widened);
        player.is_handed_its_motion = player.readsInput() and recipe.draws.isHandedItsMotion();
        return player;
    }

    /// THE PLAYER's FILE `bytes` FOR WHO HAS LEARNED ON FROM IT, by whatever teacher: `weights` in the place of its
    /// own, for a body driven as `drive` says, and all else as it was - so that it is read, and played, as that one is.
    /// Memory: `gpa`'s, the caller's.
    pub fn encodeLearned(
        gpa: Allocator,
        bytes: []const u8,
        weights: []const f32,
        drive: geno.Drive,
    ) ![]u8 {
        var policy_shape: [8]u32 = undefined;
        try NetworkFile.readShape(bytes, learner.average_block, &policy_shape);
        const with_weights: []u8 = try NetworkFile.withBlock(gpa, bytes, .{
            .name = learner.average_block,
            .shape = &policy_shape,
            .numbers = weights,
        });
        defer gpa.free(with_weights);
        const rule: Meaning.Rule = try .read(gpa, bytes);
        defer gpa.free(rule.numbers);
        const own_rule: Meaning.Rule = try rule.drivenAs(gpa, drive);
        defer gpa.free(own_rule.numbers);
        const rule_shape: [2]u32 = own_rule.shape();
        return NetworkFile.withBlock(gpa, with_weights, .{
            .name = Meaning.rule_block,
            .shape = &rule_shape,
            .numbers = own_rule.numbers,
        });
    }

    /// WHAT SOMEBODY HAS LEARNED WHOSE LAST LAYER ALONE LEARNS (`last_layer.zig`): that layer of his `weights`, for a
    /// network of `widths`, in a file of its own and in bfloat16. Memory: `gpa`'s, the caller's.
    pub fn encodeHead(gpa: Allocator, widths: [4]u32, weights: []const f32) ![]u8 {
        const shape = [2]u32{ widths[2], widths[3] };
        const count: usize = @as(usize, shape[0] + 1) * shape[1];
        assertf(weights.len > count, @src(), "encodeHead: {d} weights, {d} in the last layer", .{ weights.len, count });
        const head: NetworkFile.Block = .{
            .name = learner.head_block,
            .shape = &shape,
            .numbers = weights[weights.len - count ..],
        };
        return NetworkFile.encodeAs(gpa, &.{head}, .bfloat16);
    }

    /// FROM NOW ON HE PLAYS WITH THE LAST LAYER IN `file` (`encodeHead`'s), which the caller keeps as long as he does;
    /// or with his own again. Refused is one of other widths or with a number that is none: then he stays as he was.
    pub fn wearHead(player: *Player, file: ?[]const u8) !void {
        const bytes: []const u8 = file orelse {
            player.forward.head_in_file = null;
            return;
        };
        const shape = [2]u32{ player.forward.widths[2], player.forward.widths[3] };
        const numbers: NetworkFile.Numbers = try NetworkFile.numbersInPlace(bytes, learner.head_block, &shape);
        const usable: bool = numbers.count() == player.forward.headCount() and numbers.areFinite();
        if (!usable) {
            return error.PlayerRefused;
        }
        player.forward.head_in_file = numbers;
    }

    /// The player that the policy in `bytes` makes, played as `play_numbers` say (`play_names`); all else is read from
    /// the file and checked (`read`).
    fn readPlayedAs(
        gpa: Allocator,
        bytes: []const u8,
        play_numbers: [play_names.len]f32,
        kept: WeightsKept,
    ) !Player {
        // The network's widths, the rows' layout and the command, from the average's shape (`fileShape`).
        var policy_shape: [8]u32 = undefined;
        try NetworkFile.readShape(bytes, learner.average_block, &policy_shape);
        const layout: dynaflow.ChunkLayout = .{
            .decisions = policy_shape[3],
            .feature_count = policy_shape[4],
            .condition_width = policy_shape[5],
            .action_width = policy_shape[6],
        };
        const command_number: u32 = policy_shape[7];
        const command_count: usize = @typeInfo(track.CommandForm).@"enum".field_names.len;
        const widths_agree: bool = layout.inputWidth() == policy_shape[0] and layout.outputWidth() == policy_shape[2];
        if (!widths_agree or command_number >= command_count) {
            return error.PlayerRefused;
        }
        var forward: learner.HostForward = try .init(gpa, policy_shape[0], policy_shape[1], policy_shape[2]);
        errdefer forward.deinit(gpa);
        const in_file: NetworkFile.Numbers =
            try NetworkFile.numbersInPlace(bytes, learner.average_block, &policy_shape);
        if (in_file.count() != forward.weightCount()) {
            return error.BlockShapeDiffers;
        }
        const own_count: usize = if (kept == .widened) in_file.count() else 0;
        const weights: []f32 = try gpa.alloc(f32, own_count);
        errdefer gpa.free(weights);
        switch (kept) {
            .widened => try NetworkFile.readBlock(bytes, learner.average_block, &policy_shape, weights),
            .in_place => forward.in_file = in_file,
        }
        // The features' normaliser, mean then spread, in one allocation.
        var normalizer_shape: [1]u32 = undefined;
        try NetworkFile.readShape(bytes, Meaning.mean_block, &normalizer_shape);
        const feature_numbers: usize = normalizer_shape[0];
        const normalizer_numbers: []f32 = try gpa.alloc(f32, 2 * feature_numbers);
        errdefer gpa.free(normalizer_numbers);
        const mean: []f32 = normalizer_numbers[0..feature_numbers];
        const spread: []f32 = normalizer_numbers[feature_numbers..];
        try NetworkFile.readBlock(bytes, Meaning.mean_block, &normalizer_shape, mean);
        try NetworkFile.readBlock(bytes, Meaning.spread_block, &normalizer_shape, spread);
        // The rule: its named numbers, then the condition's times ahead.
        const rule: Meaning.Rule = Meaning.Rule.read(gpa, bytes) catch |err| {
            return if (err == error.BlockShapeDiffers) error.PlayerRefused else err;
        };
        defer gpa.free(rule.numbers);
        const rule_numbers: []const f32 = rule.numbers;
        const stiffness_octaves: f32 = rule.stiffnessOctaves();
        const drive: geno.Drive = rule.drive();
        const usable: bool = in_file.areFinite() and robot_critic.allFinite(normalizer_numbers) and
            robot_critic.allFinite(rule_numbers) and robot_critic.allFinite(&play_numbers) and
            Meaning.isUsableReach(stiffness_octaves) and drive.isUsable();
        if (!usable) {
            return error.PlayerRefused;
        }
        const times_ahead_numbers: []const f32 = rule.timesAhead();
        const counts_whole: bool = isFlag(rule_numbers[0]) and isCount(rule_numbers[1]) and
            isCount(play_numbers[1]) and isFlag(play_numbers[2]) and isFlag(play_numbers[3]) and
            allCounts(times_ahead_numbers);
        if (!counts_whole) {
            return error.PlayerRefused;
        }
        const times_ahead: []u32 = try gpa.alloc(u32, times_ahead_numbers.len);
        errdefer gpa.free(times_ahead);
        for (times_ahead, times_ahead_numbers) |*ahead, number| {
            ahead.* = @trunc(number);
        }
        // His leader's pose under his choices, where the file's rule has the lean's two numbers.
        var played_layout: dynaflow.ChunkLayout = layout;
        played_layout.lean = rule.lean();
        if (!played_layout.lean.isUsable()) {
            return error.PlayerRefused;
        }
        // What it is told after its sites: a width no condition has is refused, and so is an input read otherwise.
        const told: dynaflow.AfterSites = dynaflow.afterSitesOf(layout.condition_width, times_ahead) orelse {
            return error.PlayerRefused;
        };
        const input_usable: bool = !told.readsInput() or try Meaning.readsThisInput(bytes);
        if (!input_usable) {
            return error.PlayerRefused;
        }
        const boxes: []?rbt.RotationBox = Meaning.readBoxes(gpa, bytes) catch |err| {
            return if (err == error.PolicyMeaningNotFinite) error.PlayerRefused else err;
        };
        const player: Player = .{
            .forward = forward,
            .weights = weights,
            .rule = .{
                .normalizer = .{ .mean = mean, .spread = spread },
                .root_target = rule_numbers[0] == 1,
                .decision_steps = @trunc(rule_numbers[1]),
            },
            .layout = played_layout,
            .command = @fromBackingInt(@intCast(command_number)),
            .shares = .{ .offsets = rule_numbers[2], .stiffnesses = rule_numbers[3] },
            .action_scale = rule_numbers[4],
            .stiffness_octaves = stiffness_octaves,
            .drive = drive,
            .times_ahead = times_ahead,
            .told = told,
            .boxes = boxes,
            .tracking_start_time = play_numbers[0],
            .tracking_steps = @trunc(play_numbers[1]),
            .replans = play_numbers[2] == 1,
            .limb_stiffness = play_numbers[3] == 1,
        };
        return player;
    }

    pub fn deinit(player: *Player, gpa: Allocator) void {
        gpa.free(player.boxes);
        gpa.free(player.times_ahead);
        // The normaliser's mean and spread are one allocation, the mean first.
        const normalizer_numbers: []f32 = player.rule.normalizer.mean.ptr[0 .. 2 * player.rule.normalizer.mean.len];
        gpa.free(normalizer_numbers);
        gpa.free(player.weights);
        player.forward.deinit(gpa);
        player.* = undefined;
    }

    /// Whether a number is a flag: 0 or 1.
    fn isFlag(number: f32) bool {
        return number == 0 or number == 1;
    }

    /// Whether a number is a count: whole, from 0 to 2^24 (`Progress.most_whole`).
    fn isCount(number: f32) bool {
        const most: f32 = _f32(Progress.most_whole);
        return number == @floor(number) and number >= 0 and number <= most;
    }

    fn allCounts(numbers: []const f32) bool {
        for (numbers) |number| {
            if (!isCount(number)) {
                return false;
            }
        }
        return true;
    }

    /// Whether the policy reads orders (`dynaflow.Order`; `learner.ActorSettings.orders`).
    pub fn readsOrders(player: *const Player) bool {
        return player.told == .order;
    }

    /// Whether the policy reads the input (`character_input.CharacterInput`; `learner.ActorSettings.inputs`).
    pub fn readsInput(player: *const Player) bool {
        return player.told.readsInput();
    }

    /// WHAT THE ACTOR PLAYS (`learner.ChunkActor.Played`): the slow average through the player's forward, its rows
    /// made under its rule and layout, with `sites` - the fleet's (`dynaflow.ConditionSites.find`).
    pub fn played(player: *const Player, sites: dynaflow.ConditionSites) learner.ChunkActor.Played {
        const what: learner.ChunkActor.Played = .{
            .forward = &player.forward,
            .weights = player.weights,
            .rule = player.rule,
            .layout = player.layout,
            .sites = sites,
        };
        return what;
    }

    /// HOW THE JUDGE TRACKS (`actorSettings`): its t0 and steps, the learner's filter and times ahead, its replanning -
    /// every site given. The seed is the actor's default: a page draws its own noise.
    pub fn trackingSettings(player: *const Player) learner.ActorSettings {
        const settings: learner.ActorSettings = .{
            .sampler = .{
                .start_time = player.tracking_start_time,
                .steps = player.tracking_steps,
                .shares = player.shares,
            },
            .times_ahead = player.times_ahead,
            .replan = player.replans,
        };
        return settings;
    }

    /// HOW ITS OWN RUN's JUDGE TRACKS, to the bit (`actorSettings`): the run's `recipe` and `seed` say what the file
    /// does not, how much of the noise it starts from and which noise. What it is told is its caller's to give.
    pub fn judgeSettings(
        player: *const Player,
        recipe: Recipe,
        seed: u32,
    ) learner.ActorSettings {
        var settings: learner.ActorSettings = player.trackingSettings();
        settings.noise_share = recipe.judge_noise_share;
        settings.seed = seed;
        return settings;
    }

    /// HOW THE JUDGE GENERATES (`generationSettingsOf`): from noise, under the sites of `site_mask`.
    pub fn generationSettings(player: *const Player, site_mask: dynaflow.SiteMask) learner.ActorSettings {
        return generationSettingsOf(player.trackingSettings(), site_mask);
    }

    /// THE FLEET's OPTIONS AS THE JUDGE's (`Run.judge_options`): `base`'s - its characters, its task, its bodies -
    /// with the player's action scale, decision length, command form, limbs' stiffness and its reach, springs, and
    /// rotation boxes, and the heading and the path behind of what it is told (`dynaflow.AfterSites.fleetOptions`). The
    /// flywheels are the body's, not the fleet's: `drive`.
    pub fn fleetOptions(player: *const Player, base: track.Fleet.Options) track.Fleet.Options {
        var options: track.Fleet.Options = player.told.fleetOptions(base);
        options.action_scale = player.action_scale;
        options.decide_every = player.rule.decision_steps;
        options.command = player.command;
        options.limb_stiffness = player.limb_stiffness;
        options.task.gains.stiffness_octaves = player.stiffness_octaves;
        options.task.gains.frequency = player.drive.hertz;
        options.rotation_boxes = player.boxes;
        return options;
    }
};

/// THE CHUNK LEARNER's CRITIC KEPT IN ITS RUN's FILE (robotgpu_plan.md v9's B2), where the run has one
/// (`learner.Options.critic`): one block - the fits it has taken, then its network's numbers
/// (`robot_critic.ConditionCritic.copyNumbers`) - laid out for the network's shape. A run carried on reads it back
/// (`Run.carryOn`); the critic's optimiser and its shuffles start again, as the policy's optimiser does.
pub const KeptCritic = struct {
    /// The block's shape: its layout's version, the condition's width, the two hidden widths, and how many numbers it
    /// holds - the fits, then the network's.
    shape: [5]u32,
    /// The block's numbers. Memory: the `gpa` of whoever made it (`of`, `read`), the caller's.
    numbers: []f32,

    pub const block_name: []const u8 = "dynaflow_critic";
    const version: u32 = 1;

    /// The block's shape for `critic`.
    fn shapeFor(critic: *const robot_critic.ConditionCritic) [5]u32 {
        const shape: [5]u32 = .{
            version,
            @intCast(critic.sizes.condition_width),
            @intCast(critic.hidden_widths[0]),
            @intCast(critic.hidden_widths[1]),
            @intCast(1 + critic.numberCount()),
        };
        return shape;
    }

    /// THE BLOCK `critic` MAKES: refused where its fits are past what an f32 holds exactly
    /// (`error.CriticFitsPastAnF32`). Memory: `numbers` with `gpa`, the caller's.
    pub fn of(gpa: Allocator, critic: *const robot_critic.ConditionCritic) !KeptCritic {
        if (critic.fit_count > Progress.most_whole) {
            return error.CriticFitsPastAnF32;
        }
        const numbers: []f32 = try gpa.alloc(f32, 1 + critic.numberCount());
        numbers[0] = _f32(critic.fit_count);
        critic.copyNumbers(numbers[1..]);
        const kept: KeptCritic = .{ .shape = shapeFor(critic), .numbers = numbers };
        return kept;
    }

    /// THE BLOCK FOR `critic` READ FROM A FILE's `bytes`, refused where the file holds none (`error.CriticNotCarried`:
    /// written by a run with the critic off, or before the critic was kept), where it was laid out for another network
    /// (`error.CriticShapeDiffers`), or where a number is not finite or the fits not a whole count
    /// (`error.CriticNotWhole`). Nothing is written to the critic (`setInto` does). Memory: `numbers` with `gpa`, the
    /// caller's.
    pub fn read(
        gpa: Allocator,
        bytes: []const u8,
        critic: *const robot_critic.ConditionCritic,
    ) !KeptCritic {
        const has_block: bool = try NetworkFile.hasBlock(bytes, block_name);
        if (!has_block) {
            return error.CriticNotCarried;
        }
        const shape: [5]u32 = shapeFor(critic);
        const numbers: []f32 = try gpa.alloc(f32, 1 + critic.numberCount());
        errdefer gpa.free(numbers);
        NetworkFile.readBlock(bytes, block_name, &shape, numbers) catch |err| switch (err) {
            error.BlockShapeDiffers => return error.CriticShapeDiffers,
            else => return err,
        };
        const fits: f32 = numbers[0];
        const fits_whole: bool = fits == @floor(fits) and fits >= 0 and fits <= _f32(Progress.most_whole);
        const usable: bool = robot_critic.allFinite(numbers) and fits_whole;
        if (!usable) {
            return error.CriticNotWhole;
        }
        const kept: KeptCritic = .{ .shape = shape, .numbers = numbers };
        return kept;
    }

    /// The block as the file's writer takes it: slices of `kept`'s.
    pub fn block(kept: *const KeptCritic) NetworkFile.Block {
        const made: NetworkFile.Block = .{ .name = block_name, .shape = &kept.shape, .numbers = kept.numbers };
        return made;
    }

    /// The critic carried on from the block: its network's numbers and its fits (`ConditionCritic.setNumbers`).
    pub fn setInto(kept: *const KeptCritic, critic: *robot_critic.ConditionCritic) void {
        const fit_count: u64 = @trunc(kept.numbers[0]);
        critic.setNumbers(kept.numbers[1..], fit_count);
    }
};

/// DYNAFLOW+'s RUN (this file's head). Borrowed: the trainer's fleet, its model and the kit's pipe. Owned: the learner.
/// Generic over the kit's kernel module.
pub fn Run(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const Learner = learner.Learner(M);
        const Actor = learner.ChunkActor;

        chunk_learner: *Learner,
        model: *rbt.Model,
        recipe: Recipe,
        /// The judge's fleets' options: N4a's judge's - the task, the action's scale, the body names and the limbs'
        /// stiffness - at the training fleet's decision rate (this file's head).
        judge_options: track.Fleet.Options,
        /// The rounds learned, and the decisions acted in them.
        rounds: u64 = 0,
        decisions: u64 = 0,

        /// A run on the trainer's `fleet` - its characters, clips, task and threads as the recipe made them, its
        /// heading and its path kept as the policy reads them (`dynaflow.AfterSites.fleetOptions`) - its policy on
        /// `pipe`; `normalizer` the features' (the clips', as N4a's); `model` the fleet's, which the judge's fleets
        /// share; `judge_task` the task N4a's judge reads (`robot_geno.tracking_task`), in which his springs are as
        /// fast and his stiffnesses reach as far as in his training. Null where the model lacks a site the condition
        /// reads. Memory: `gpa`'s, freed by `deinit`.
        pub fn init(
            gpa: Allocator,
            pipe: *compute_host.Compute(M),
            model: *rbt.Model,
            fleet: *track.Fleet,
            normalizer: latent.Normalizer,
            judge_task: track.Task,
            recipe: Recipe,
            shared: Shared,
        ) !?Self {
            const sites: dynaflow.ConditionSites = dynaflow.ConditionSites.find(fleet.options.body_names) orelse {
                return null;
            };
            const rule: dynaflow.BlockRule = .{
                .normalizer = normalizer,
                .root_target = shared.root_target,
                .decision_steps = fleet.options.decide_every,
            };
            const options: learner.Options = learnerOptions(recipe, shared);
            const chunk_learner: *Learner = try Learner.init(gpa, pipe, fleet, rule, sites, options);
            // The judge's fleets in the training fleet's rotation boxes, not each in its one clip's: commanded by
            // pose, a command is a place in them (dynaflow_plan.md 12.6, 2a); a tracker's targets are clamped into
            // them as its training clamped them (robotgpu_plan.md v9's D22, Dec 19 - before it, a tracker's judge
            // measured each clip's own).
            var judged_task: track.Task = judge_task;
            judged_task.gains.stiffness_octaves = fleet.options.task.gains.stiffness_octaves;
            judged_task.gains.frequency = fleet.options.task.gains.frequency;
            const judge_options: track.Fleet.Options = options.draws.afterSites().fleetOptions(.{
                .action_scale = fleet.options.action_scale,
                .task = judged_task,
                .body_names = fleet.options.body_names,
                .limb_stiffness = fleet.options.limb_stiffness,
                .decide_every = fleet.options.decide_every,
                .command = fleet.options.command,
                .rotation_boxes = fleet.rotation_boxes,
            });
            const run: Self = .{
                .chunk_learner = chunk_learner,
                .model = model,
                .recipe = recipe,
                .judge_options = judge_options,
            };
            return run;
        }

        pub fn deinit(self: *Self) void {
            self.chunk_learner.deinit();
        }

        /// The decisions a round acts: its window's, every character's.
        pub fn decisionsARound(self: *const Self) u64 {
            const chunk_learner: *const Learner = self.chunk_learner;
            return chunk_learner.window.options.decisions * chunk_learner.fleet.options.envs;
        }

        /// THE CHUNK POLICY AS A FILE's BYTES, commanding as the run's fleet does, with where the run stands
        /// (`Progress`; `training_minutes` the trainer's clock) - what the trainer writes at each judgement
        /// (`policy_file_name`): the policy's two blocks (`robot_dynaflow_learner.ChunkPolicy.fileBlocks`), which
        /// another run starts from (`readPolicy`), and the progress, which this run carries on from (`carryOn`).
        /// Memory: with `gpa`, the caller's.
        pub fn encodePolicy(
            self: *const Self,
            gpa: Allocator,
            training_minutes: f32,
        ) ![]u8 {
            const chunk_learner: *const Learner = self.chunk_learner;
            const policy_shape: [8]u32 = chunk_learner.policy.fileShape(chunk_learner.fleet.options.command);
            const policy_blocks: [2]NetworkFile.Block = chunk_learner.policy.fileBlocks(&policy_shape);
            const progress: Progress = .{
                .rounds = self.rounds,
                .training_minutes = training_minutes,
                .updates = chunk_learner.policy.updatesFollowed(),
                .average_is_warm = chunk_learner.policy.average_is_warm,
            };
            const progress_numbers: [Progress.number_count]f32 = progress.numbers() orelse {
                return error.ProgressPastAnF32;
            };
            const kept_pushes: KeptPushes = .of(chunk_learner.fleet.push_top);
            const push_numbers: [2]f32 = kept_pushes.numbers();
            const normalizer: latent.Normalizer = chunk_learner.rule.normalizer;
            const normalizer_shape: [1]u32 = .{@intCast(normalizer.mean.len)};
            const rule: Meaning.Rule = try self.ownRule(gpa);
            defer gpa.free(rule.numbers);
            const rule_shape: [2]u32 = rule.shape();
            const box_numbers: []f32 = try self.boxNumbers(gpa);
            defer gpa.free(box_numbers);
            const boxes_shape: [1]u32 = .{@intCast(chunk_learner.fleet.rotation_boxes.len)};
            // How the input is read, where the policy reads one; the critic's block last, where the run has one
            // (`KeptCritic`, B2).
            const kept_critic: ?KeptCritic = if (chunk_learner.critic) |window_critic|
                try KeptCritic.of(gpa, window_critic.critic)
            else
                null;
            defer if (kept_critic) |kept| gpa.free(kept.numbers);
            var blocks: [10]NetworkFile.Block = undefined;
            var written: ArrayList(NetworkFile.Block) = .initBuffer(&blocks);
            written.appendSliceAssumeCapacity(&.{
                policy_blocks[0],
                policy_blocks[1],
                .{ .name = Progress.block_name, .shape = &Progress.shape, .numbers = &progress_numbers },
                .{ .name = KeptPushes.block_name, .shape = &KeptPushes.shape, .numbers = &push_numbers },
                .{ .name = Meaning.mean_block, .shape = &normalizer_shape, .numbers = normalizer.mean },
                .{ .name = Meaning.spread_block, .shape = &normalizer_shape, .numbers = normalizer.spread },
                .{ .name = Meaning.rule_block, .shape = &rule_shape, .numbers = rule.numbers },
                .{ .name = Meaning.boxes_block, .shape = &boxes_shape, .numbers = box_numbers },
            });
            if (self.readsInput()) {
                written.appendAssumeCapacity(input_meaning);
            }
            if (kept_critic) |*kept| {
                written.appendAssumeCapacity(kept.block());
            }
            return NetworkFile.encode(gpa, written.items);
        }

        /// How the input is read, as a file keeps it (`Meaning.input_block`).
        const input_meaning: NetworkFile.Block = .{
            .name = Meaning.input_block,
            .shape = &Meaning.input_shape,
            .numbers = &Meaning.input_numbers,
        };

        /// Whether the run's policy reads the input.
        fn readsInput(self: *const Self) bool {
            return self.chunk_learner.options.draws.afterSites().readsInput();
        }

        /// THE POLICY AS A PLAYER's FILE's BYTES (`Player`; `player_file_name`): its slow average in its own block and
        /// shape (`ChunkPolicy.fileBlocks`), the run's normaliser, rule and boxes as `encodePolicy` writes them, and
        /// how the judge plays it (`Player.play_block`). Memory: with `gpa`, the caller's.
        pub fn encodePlayer(self: *const Self, gpa: Allocator) ![]u8 {
            const chunk_learner: *const Learner = self.chunk_learner;
            const fleet_options: track.Fleet.Options = chunk_learner.fleet.options;
            const policy_shape: [8]u32 = chunk_learner.policy.fileShape(fleet_options.command);
            const policy_blocks: [2]NetworkFile.Block = chunk_learner.policy.fileBlocks(&policy_shape);
            const average_place: usize = 1;
            const normalizer: latent.Normalizer = chunk_learner.rule.normalizer;
            const normalizer_shape: [1]u32 = .{@intCast(normalizer.mean.len)};
            const rule: Meaning.Rule = try self.ownRule(gpa);
            defer gpa.free(rule.numbers);
            const rule_shape: [2]u32 = rule.shape();
            const box_numbers: []f32 = try self.boxNumbers(gpa);
            defer gpa.free(box_numbers);
            const boxes_shape: [1]u32 = .{@intCast(chunk_learner.fleet.rotation_boxes.len)};
            const limb_stiffness: bool = fleet_options.limb_stiffness;
            const play_numbers: [Player.play_names.len]f32 = Player.playNumbers(self.recipe, limb_stiffness);
            const draws: dynaflow.WindowDraw = chunk_learner.options.draws;
            const play_shape: [2]u32 = Player.playShape(draws.afterSites(), draws.isHandedItsMotion());
            const blocks: [7]NetworkFile.Block = .{
                policy_blocks[average_place],
                .{ .name = Meaning.mean_block, .shape = &normalizer_shape, .numbers = normalizer.mean },
                .{ .name = Meaning.spread_block, .shape = &normalizer_shape, .numbers = normalizer.spread },
                .{ .name = Meaning.rule_block, .shape = &rule_shape, .numbers = rule.numbers },
                .{ .name = Meaning.boxes_block, .shape = &boxes_shape, .numbers = box_numbers },
                .{ .name = Player.play_block, .shape = &play_shape, .numbers = &play_numbers },
                input_meaning,
            };
            // How the input is read last, where the policy reads one.
            const written: []const NetworkFile.Block = if (self.readsInput()) &blocks else blocks[0 .. blocks.len - 1];
            return NetworkFile.encode(gpa, written);
        }

        /// THE RULE THIS RUN MAKES ITS ROWS AND PLAYS ITS CHOICES UNDER, as its file keeps it (`Meaning.Rule`). Memory:
        /// `gpa`'s, the caller's.
        fn ownRule(self: *const Self, gpa: Allocator) !Meaning.Rule {
            const chunk_learner: *const Learner = self.chunk_learner;
            const options: *const learner.Options = &chunk_learner.options;
            const layout: Meaning.RuleLayout = .{
                .leans = options.lean.isOn(),
                .has_own_reach = self.stiffnessOctaves() != Meaning.law_octaves,
                .has_own_drive = !std.meta.eql(self.recipe.drive, geno.Drive{}),
            };
            const root_target: f32 = if (chunk_learner.rule.root_target) 1 else 0;
            const named: [Meaning.rule_names.len]f32 = .{
                root_target,
                _f32(chunk_learner.rule.decision_steps),
                options.filter,
                options.stiffness_filter,
                chunk_learner.fleet.options.action_scale,
            };
            const lean_numbers: [Meaning.lean_names.len]f32 = .{ options.lean.from, options.lean.whole_from };
            const numbers: []f32 = try gpa.alloc(f32, layout.timesAt() + options.times_ahead.len);
            @memcpy(numbers[0..named.len], &named);
            if (layout.leans) {
                @memcpy(numbers[named.len..][0..lean_numbers.len], &lean_numbers);
            }
            if (layout.has_own_reach) {
                numbers[layout.reachAt()] = self.stiffnessOctaves();
            }
            if (layout.has_own_drive) {
                const drive: geno.Drive = self.recipe.drive;
                const drive_numbers: [Meaning.drive_names.len]f32 = .{ drive.flywheels, drive.hertz };
                @memcpy(numbers[layout.driveAt()..][0..drive_numbers.len], &drive_numbers);
            }
            const rule: Meaning.Rule = .{ .numbers = numbers, .layout = layout };
            for (rule.timesAhead(), options.times_ahead) |*number, ahead| {
                number.* = _f32(ahead);
            }
            return rule;
        }

        /// How far each limb's stiffness reaches in this run (`track.Gains.stiffness_octaves`).
        fn stiffnessOctaves(self: *const Self) f32 {
            return self.chunk_learner.fleet.options.task.gains.stiffness_octaves;
        }

        /// EVERY JOINT's ROTATION BOX AS NUMBERS (`Meaning.box_numbers` a joint), the fleet's. Memory: `gpa`'s, the
        /// caller's.
        fn boxNumbers(self: *const Self, gpa: Allocator) ![]f32 {
            const boxes: []const ?rbt.RotationBox = self.chunk_learner.fleet.rotation_boxes;
            const numbers: []f32 = try gpa.alloc(f32, boxes.len * Meaning.box_numbers);
            @memset(numbers, 0);
            for (boxes, 0..) |maybe_box, joint| {
                const box: rbt.RotationBox = maybe_box orelse continue;
                const center: [4]f32 = box.center;
                const low: [4]f32 = box.low;
                const high: [4]f32 = box.high;
                const joint_numbers: []f32 = numbers[joint * Meaning.box_numbers ..][0..Meaning.box_numbers];
                joint_numbers[0] = 1;
                @memcpy(joint_numbers[1..5], &center);
                @memcpy(joint_numbers[5..8], low[0..3]);
                @memcpy(joint_numbers[8..11], high[0..3]);
            }
            return numbers;
        }

        /// WHY A FILE's POLICY IS NOT THIS RUN's TO READ, where its rows were made otherwise (`Meaning`): the first
        /// of the rule's numbers that differs, by its name; where this run's reads the input, one that does not read it
        /// so; a normaliser of another count of features; commanded by pose, rotation boxes that are not the fleet's.
        /// Null where nothing differs - and for a file that does not say what its rows mean (`Meaning.isSaidBy`), which
        /// is read as this run's own. Stiffnesses of another reach are none: `readPolicy` takes them over. Nor is a
        /// body driven otherwise (`Recipe.drive`): the same policy learns to move it. Memory: `gpa` holds the numbers
        /// compared, freed before the return.
        pub fn meaningProblem(
            self: *const Self,
            gpa: Allocator,
            bytes: []const u8,
        ) !?[]const u8 {
            const chunk_learner: *const Learner = self.chunk_learner;
            if (!try Meaning.isSaidBy(bytes)) {
                return null;
            }
            const other_layout: []const u8 = "the rule's layout: whether he leans on his leader's pose " ++
                "(leans_on_leader), or how many times ahead his condition looks";
            const own_rule: Meaning.Rule = try self.ownRule(gpa);
            defer gpa.free(own_rule.numbers);
            const file_rule: Meaning.Rule = Meaning.Rule.read(gpa, bytes) catch |err| {
                return if (err == error.BlockShapeDiffers) other_layout else err;
            };
            defer gpa.free(file_rule.numbers);
            const own_times: []const f32 = own_rule.timesAhead();
            const file_times: []const f32 = file_rule.timesAhead();
            if (own_rule.layout.leans != file_rule.layout.leans or own_times.len != file_times.len) {
                return other_layout;
            }
            // The named numbers and the lean's stand at the same places in both; then the times ahead.
            const reach_at: usize = own_rule.layout.reachAt();
            for (own_rule.numbers[0..reach_at], file_rule.numbers[0..reach_at], 0..) |own, stored, index| {
                if (own != stored) {
                    return own_rule.layout.nameOf(index);
                }
            }
            if (!eql(f32, own_times, file_times)) {
                return own_rule.layout.nameOf(own_rule.layout.timesAt());
            }
            if (!Meaning.isUsableReach(file_rule.stiffnessOctaves())) {
                return file_rule.layout.nameOf(reach_at);
            }
            const input_agrees: bool = !self.readsInput() or try Meaning.readsThisInput(bytes);
            if (!input_agrees) {
                return "what it is told after its sites: the input, as this build reads it";
            }
            const feature_count: usize = chunk_learner.rule.normalizer.mean.len;
            const normalizer_shape: [1]u32 = .{@intCast(feature_count)};
            const mean_count: usize =
                NetworkFile.blockNumberCount(bytes, Meaning.mean_block, &normalizer_shape) catch |err| switch (err) {
                    error.BlockShapeDiffers, error.BlockMissing => return "its features' normaliser",
                    else => return err,
                };
            if (mean_count != feature_count) {
                return "its features' normaliser";
            }
            if (!chunk_learner.fleet.options.command.byPose()) {
                return null;
            }
            const own_boxes: []f32 = try self.boxNumbers(gpa);
            defer gpa.free(own_boxes);
            const file_boxes: []f32 = try gpa.alloc(f32, own_boxes.len);
            defer gpa.free(file_boxes);
            const boxes_shape: [1]u32 = .{@intCast(chunk_learner.fleet.rotation_boxes.len)};
            NetworkFile.readBlock(bytes, Meaning.boxes_block, &boxes_shape, file_boxes) catch |err| switch (err) {
                error.BlockShapeDiffers, error.BlockMissing => return "the joints' rotation boxes",
                else => return err,
            };
            for (own_boxes, file_boxes) |own, stored| {
                if (own != stored) {
                    return "the joints' rotation boxes - a pose command is a place in them, and the file's were " ++
                        "measured on other clips";
                }
            }
            return null;
        }

        /// THE RUN CARRIED ON FROM ITS OWN FILE (`encodePolicy`'s bytes, as the run's folder holds them): the policy -
        /// trained weights and average - the file's (`readPolicy`), the rounds and decisions counted on from the
        /// file's, the average's warm-up from its updates, and the learner's window counter put at the rounds - the
        /// counter of every draw, so the next window draws what an uninterrupted run's would - and the fleet's pushes
        /// opened as far as they were, where the file says it (`KeptPushes`). Returns where the run stood;
        /// NULL FOR A FILE WITHOUT PROGRESS - another run's start file, or one written before a run could be
        /// carried on - the run left as it was. Everything is read and checked before anything is written: a refused
        /// file leaves the run as it was too.
        ///
        /// WITH THE CRITIC, where the run has one (B2): its network's numbers and its fits, the file's (`KeptCritic`)
        /// - a file without them, written with the critic off or before it was kept, is refused
        /// (`error.CriticNotCarried`). A file's critic is left unread by a run without one.
        ///
        /// NOT CARRIED: the optimisers' moments (the kit's step count starts at zero: Adam's bias correction begins
        /// again, Muon's momentum empty; the critic's Adam starts again too, and its shuffles' stream); the fleet's
        /// episodes (every character where the caller's fleet has it - on its reference, in a fresh process); what a
        /// stream has counted as fallen in (`robot_stream.RowBook`, which forgets half of it in three minutes).
        /// Memory: `gpa` holds the file's numbers while they are checked.
        pub fn carryOn(self: *Self, gpa: Allocator, bytes: []const u8) !?Progress {
            const chunk_learner: *Learner = self.chunk_learner;
            const progress: Progress = try Progress.read(bytes) orelse return null;
            const kept_pushes: ?KeptPushes = try KeptPushes.read(bytes);
            const kept_critic: ?KeptCritic = if (chunk_learner.critic) |window_critic|
                try KeptCritic.read(gpa, bytes, window_critic.critic)
            else
                null;
            defer if (kept_critic) |kept| gpa.free(kept.numbers);
            try self.readPolicy(gpa, bytes);
            if (chunk_learner.critic) |window_critic| {
                if (kept_critic) |*kept| {
                    kept.setInto(window_critic.critic);
                }
            }
            if (kept_pushes) |pushes| {
                chunk_learner.fleet.push_top = .resumedAt(pushes.share, pushes.began_hours);
            }
            chunk_learner.policy.average_is_warm = progress.average_is_warm;
            chunk_learner.policy.carried_updates = progress.updates;
            chunk_learner.window_number = @intCast(progress.rounds);
            self.rounds = progress.rounds;
            self.decisions = progress.rounds * self.decisionsARound();
            return progress;
        }

        /// HOW MANY NUMBERS ABOUT THE GROUND THIS RUN's POLICY IS TOLD THAT THE FILE's WAS NOT: all of them, where the
        /// file's was told what is asked and no more (`dynaflow.AfterSites.input`), and this one sees the ground too
        /// (`InputDraw.sees_ground`). So a walker who learned on a floor can go on to the land.
        pub fn groundUnseenBy(self: *const Self, bytes: []const u8) !usize {
            const options: *const learner.Options = &self.chunk_learner.options;
            const sees_ground: bool = options.draws.afterSites() == .input_on_ground;
            if (!sees_ground) {
                return 0;
            }
            var shape: [8]u32 = undefined;
            try NetworkFile.readShape(bytes, learner.trained_block, &shape);
            const told: ?dynaflow.AfterSites = dynaflow.afterSitesOf(shape[5], options.times_ahead);
            const told_all: usize = dynaflow.AfterSites.input_on_ground.width();
            return if (told == .input) told_all - dynaflow.AfterSites.input.width() else 0;
        }

        /// START FROM A CHUNK POLICY's FILE (`encodePolicy`'s bytes, of this run or another;
        /// `robot_dynaflow_learner.ChunkPolicy.readFile`), commanding as the run's fleet does. Where the file says
        /// what its rows mean (`Meaning`): a file whose rows were made otherwise is refused
        /// (`error.PolicyMeaningDiffers`; `meaningProblem` says by what), and THE FILE's NORMALISER IS ADOPTED - copied
        /// into the run's own, which the learner, its terms and the judge's actors all read - so the policy reads its
        /// rows as it was trained to. TRAINED WITH ANOTHER REACH OF ITS LIMBS' STIFFNESS (`Recipe.stiffness_octaves`),
        /// it is taken into this run's (`ChunkPolicy.measureStiffnessesAnew`): each of its springs stays as fast as it
        /// was, and what a step of the training does to one changes. Everything is read and checked before anything is
        /// written: a refused file leaves the run as it was. Memory: `gpa` holds the file's numbers while they are
        /// checked.
        ///
        /// ONE WHO KNEW NO GROUND BEGINS TO SEE IT (`groundUnseenBy`): his network gets the inputs for it.
        pub fn readPolicy(self: *Self, gpa: Allocator, bytes: []const u8) !void {
            const chunk_learner: *Learner = self.chunk_learner;
            const difference: ?[]const u8 = try self.meaningProblem(gpa, bytes);
            if (difference != null) {
                return error.PolicyMeaningDiffers;
            }
            const normalizer: latent.Normalizer = chunk_learner.rule.normalizer;
            const adopts: bool = try Meaning.isSaidBy(bytes);
            const file_mean: []f32 = try gpa.alloc(f32, normalizer.mean.len);
            defer gpa.free(file_mean);
            const file_spread: []f32 = try gpa.alloc(f32, normalizer.spread.len);
            defer gpa.free(file_spread);
            const own_octaves: f32 = self.stiffnessOctaves();
            const file_octaves: f32 = if (adopts) try Meaning.reachIn(gpa, bytes) else own_octaves;
            if (adopts) {
                const normalizer_shape: [1]u32 = .{@intCast(normalizer.mean.len)};
                try NetworkFile.readBlock(bytes, Meaning.mean_block, &normalizer_shape, file_mean);
                try NetworkFile.readBlock(bytes, Meaning.spread_block, &normalizer_shape, file_spread);
                const usable: bool = robot_critic.allFinite(file_mean) and robot_critic.allFinite(file_spread);
                if (!usable) {
                    return error.PolicyMeaningNotFinite;
                }
            }
            const unseen_ground: usize = try self.groundUnseenBy(bytes);
            const command: track.CommandForm = chunk_learner.fleet.options.command;
            try chunk_learner.policy.readFileToldMore(gpa, bytes, command, unseen_ground);
            if (file_octaves != own_octaves) {
                const joint_numbers: usize = rbt.actionSize(self.model);
                chunk_learner.policy.measureStiffnessesAnew(joint_numbers, file_octaves / own_octaves);
            }
            if (adopts) {
                @memcpy(normalizer.mean, file_mean);
                @memcpy(normalizer.spread, file_spread);
            }
        }

        /// ONE ROUND (`robot_dynaflow_learner.Learner.learnRound`), counted.
        pub fn learnRound(self: *Self) !learner.RoundMeasures {
            const measures: learner.RoundMeasures = try self.chunk_learner.learnRound();
            self.rounds += 1;
            self.decisions += self.decisionsARound();
            return measures;
        }

        /// THE CHUNK POLICY JUDGED ON `clip` (this file's head): from a start every `start_spacing` of its frames
        /// (`track.evenStarts`) and whole, from frame 1 - the first a start is defined at, where N4a's judge starts
        /// it - the policy's slow average acting through `ChunkActor`, with the recipe's sampler. Memory: the judge's
        /// fleets in `gpa`, freed; the actors and the starts in `arena`.
        pub fn judgeClip(
            self: *Self,
            gpa: Allocator,
            arena: Allocator,
            clip: *const dance.Clip,
            start_spacing: usize,
        ) !ClipJudgement {
            const played: Actor.Played = self.playedPolicy();
            const settings: learner.ActorSettings = actorSettings(self.recipe, self.chunk_learner.options);
            const starts: []usize = try track.evenStarts(arena, clip, start_spacing);
            const options: track.Fleet.Options = self.judge_options;
            const from_starts: track.Judgement =
                try Actor.judge(gpa, arena, self.model, clip, options, starts, played, settings);
            const whole_start = [_]usize{1};
            const whole: track.Judgement =
                try Actor.judge(gpa, arena, self.model, clip, options, &whole_start, played, settings);
            const judged: ClipJudgement = .{ .starts = from_starts, .whole = whole };
            return judged;
        }

        /// GENERATION ON `clip` (`Recipe.judge_generation`; `GenerationJudgement`): the policy's slow average from
        /// noise - t0 = 0, `generation_sampler_steps` Euler steps, its chunks played whole, as the paper samples -
        /// from one start at the clip's frame 1, under every site given or none, watched `generation_seconds` at
        /// most. Each decision the character lives through: its sites' errors against its reference, and its pose
        /// (`dynaflow.posePointInto`); its poses then against the clip's own, a decision's frames apart. The judge's
        /// fleet, task and fall are `judgeClip`'s. Memory: the judge's fleet in `gpa`, freed; the rest in `arena`.
        pub fn judgeGeneration(
            self: *Self,
            gpa: Allocator,
            arena: Allocator,
            clip: *const dance.Clip,
            sites_given: bool,
        ) !GenerationJudgement {
            const pose_bodies: dynaflow.PoseBodies = dynaflow.PoseBodies.find(self.judge_options.body_names) orelse {
                return error.PoseBodiesMissing;
            };
            const tracking: learner.ActorSettings = actorSettings(self.recipe, self.chunk_learner.options);
            const site_mask: dynaflow.SiteMask = if (sites_given) dynaflow.every_site else dynaflow.no_site;
            const settings: learner.ActorSettings = generationSettingsOf(tracking, site_mask);
            const whole_start = [_]usize{1};
            var judging: track.Judging = try .init(gpa, self.model, clip, self.judge_options, &whole_start);
            defer judging.deinit();
            const fleet: *track.Fleet = judging.fleet;
            var chunk_actor: Actor = try .init(arena, fleet, self.playedPolicy(), settings);
            const m: *const rbt.Model = fleet.m;
            const simulated: *track.State = try arena.create(track.State);
            simulated.* = try track.State.init(arena, m.body_count);
            const reference: *track.ReferenceScratch = try arena.create(track.ReferenceScratch);
            reference.* = try track.ReferenceScratch.init(arena, m);
            var sites: [dynaflow.site_count]usize = undefined;
            for (&sites, self.chunk_learner.sites.bodies) |*site, body| {
                site.* = body;
            }
            const seconds_a_decision: f32 = judging.result.frame_time;
            const watch_decisions: usize = @round(generation_seconds / seconds_a_decision);
            const width: usize = dynaflow.pose_point_width;
            const generated: []f32 = try arena.alloc(f32, watch_decisions * width);
            var lived: usize = 0;
            var relative_sum: f64 = 0;
            var world_sum: f64 = 0;
            for (0..watch_decisions) |_| {
                // Its one start's episode over - a fall, or the clip's end - the fleet has begun another: not watched.
                if (judging.advance(chunk_actor.actor(), 1)) {
                    break;
                }
                track.stateOf(m, &fleet.data[0], simulated);
                fleet.referenceOfClock(clip, fleet.clockOf(0), reference);
                const errors: dynaflow.PoseErrors =
                    dynaflow.poseErrorsOver(simulated.*, reference.state, fleet.root, &sites);
                relative_sum += errors.relative_mm;
                world_sum += errors.world_mm;
                const point: []f32 = generated[lived * width ..][0..width];
                dynaflow.posePointInto(fleet, simulated.*, pose_bodies, point);
                lived += 1;
            }
            // The clip's own poses, a decision's frames apart from its first frame: where the data is.
            const frames_apart: usize = fleet.options.decide_every;
            const real_count: usize = (clip.frame_count - 1) / frames_apart;
            const real: []f32 = try arena.alloc(f32, real_count * width);
            for (0..real_count) |index| {
                const frame: u32 = @intCast(1 + index * frames_apart);
                const clock: rbt.ReferenceClock = .{ .head = .{ .origin = frame } };
                fleet.referenceOfClock(clip, clock, reference);
                const point: []f32 = real[index * width ..][0..width];
                dynaflow.posePointInto(fleet, reference.state, pose_bodies, point);
            }
            const radii: []f32 = try arena.alloc(f32, real_count);
            const flags: []f32 = try arena.alloc(f32, real_count);
            const watched_points: []const f32 = generated[0 .. lived * width];
            const neighbours: usize = coverage_neighbours;
            const coverage: ?zn.CoverageDensity =
                zn.coverageDensity(f32, real, watched_points, width, neighbours, radii, flags) catch null;
            const lived_count: f64 = _f64(@max(lived, 1));
            const judged: GenerationJudgement = .{
                .sites_given = sites_given,
                .seconds = _f32(judging.result.watched_steps) * seconds_a_decision,
                .fell = judging.result.failures > 0,
                .keypoints = .{
                    .relative_mm = @floatCast(relative_sum / lived_count),
                    .world_mm = @floatCast(world_sum / lived_count),
                },
                .coverage = coverage,
                .failed_chunks = chunk_actor.failed_chunks,
            };
            return judged;
        }

        /// THE RETURNS' PROBE OF THE POLICY GENERATING, BEST OF `candidates` (`Recipe.return_candidates`, v9's D2):
        /// the policy's slow average from noise - t0 = 0, `generation_sampler_steps` Euler steps - every site given,
        /// `candidates` chunks drawn at each chunk start and the best by the copy played
        /// (`learner.ActorSettings.candidates`), in `track.probeReturns`' fleet on `clips[judged_clip]` from `starts`
        /// - the fallen starts lying as `clips[lying_clip]` lies - under `probe`, the judge's fleet options. Its lines
        /// are appended to `lines` (`gpa`). Memory: the probe's fleet and the actor's sizing fleet in `gpa`, freed;
        /// the actor in `arena`.
        pub fn probeReturnsGenerating(
            self: *const Self,
            gpa: Allocator,
            arena: Allocator,
            clips: []const *const dance.Clip,
            judged_clip: usize,
            lying_clip: ?usize,
            starts: []const usize,
            probe: track.ReturnProbe,
            candidates: u32,
            lines: *ArrayList(track.ReturnLine),
        ) !void {
            const tracking: learner.ActorSettings = actorSettings(self.recipe, self.chunk_learner.options);
            var settings: learner.ActorSettings = generationSettingsOf(tracking, dynaflow.every_site);
            settings.candidates = candidates;
            // Sized for every variant of every start: the probe's fleet keeps no more.
            const characters: usize = @max(starts.len * probe.variantCount(true), 1);
            const chunk_actor: *Actor = try arena.create(Actor);
            chunk_actor.* = try Actor.initSized(
                gpa,
                arena,
                self.model,
                clips[judged_clip],
                self.judge_options,
                characters,
                self.playedPolicy(),
                settings,
            );
            try track.probeReturns(
                gpa,
                self.model,
                clips,
                judged_clip,
                lying_clip,
                self.judge_options,
                starts,
                chunk_actor.actor(),
                probe,
                lines,
            );
        }

        /// G2's ROLLOUTS IN THE PAPER's PROTOCOL (`Recipe.generation_rollouts`; robotgpu_plan.md v9's B4b and 4.4's
        /// P1, `G2Probe`): the policy's slow average from noise - t0 = 0, `play.steps` Euler steps, each told its size
        /// where `play.tells_jump` (`Recipe.generation_jumps`, the shortcut's sampler) and otherwise 0, every site
        /// masked - played by `rollouts` characters at once from ONE STANDING POSE, the first frame where the first of
        /// `clips` stands (`track.standingStarts`), each drawing its own noise: the paper's "rollouts of 20 s from the
        /// same standing pose". THE REFERENCE HELD there (`track.Fleet.Options.reference_held`): a free generation
        /// follows no clip, so its fall is SuperMimic's against the standing frame it began from, and no clip's end
        /// comes; no deviation end. Each character watched `G2Probe.watch_seconds` at most, until its first episode
        /// ends - a fall - the judge counting the falls. Pushed (`play.pushed`): each still watched given
        /// `G2Probe.push_speed` m/s `push_at_seconds` in, every rollout its own direction round the circle, and watched
        /// as long again after it. THE COVERAGE reads every watched pose against the poses of every clip of `clips`
        /// POOLED, each a decision's frames apart - the paper pools its dataset. The judge's fleet and task are
        /// `judgeClip`'s otherwise. Null where the first clip never stands. Memory: the judge's fleet in `gpa`, freed;
        /// the rest in `arena`.
        pub fn judgeGenerationRollouts(
            self: *Self,
            gpa: Allocator,
            arena: Allocator,
            clips: []const *const dance.Clip,
            rollouts: u32,
            play: RolloutPlay,
        ) !?GenerationRollouts {
            const pose_bodies: dynaflow.PoseBodies = dynaflow.PoseBodies.find(self.judge_options.body_names) orelse {
                return error.PoseBodiesMissing;
            };
            var settings: learner.ActorSettings = self.playedSettings(play.steps);
            settings.sampler.tells_jump = play.tells_jump;
            settings.orders = try self.ordersOf(arena, rollouts, .dance);
            settings.inputs = try self.inputsOf(arena, rollouts, .{ .action = .dance });
            const probe: G2Probe = g2_probe;
            const start_clip: *const dance.Clip = clips[0];
            var options: track.Fleet.Options = self.judge_options;
            options.reference_held = true;
            options.task.drift_end = (track.Task{}).drift_end;
            const seconds_a_decision: f32 = track.secondsPerDecision(start_clip.frame_time, options.decide_every);
            const watched_seconds: f32 = if (play.pushed) 2 * probe.push_at_seconds else probe.watch_seconds;
            const watch_decisions: usize = @round(watched_seconds / seconds_a_decision);
            const push_decision: usize = @round(probe.push_at_seconds / seconds_a_decision);
            // The judge caps no rollout inside its watch: a held reference's episode ends at a fall or the cap alone.
            options.max_steps = @intCast(watch_decisions + 1);
            const first_standing: []usize =
                try track.standingStarts(arena, self.model, start_clip, options, probe.standing_share, 1) orelse
                return null;
            const start_frame: usize = first_standing[0];
            const starts: []usize = try arena.alloc(usize, rollouts);
            @memset(starts, start_frame);
            var judging: track.Judging = try .init(gpa, self.model, start_clip, options, starts);
            defer judging.deinit();
            const fleet: *track.Fleet = judging.fleet;
            var chunk_actor: Actor = try .init(arena, fleet, self.playedPolicy(), settings);
            const m: *const rbt.Model = fleet.m;
            const simulated: *track.State = try arena.create(track.State);
            simulated.* = try track.State.init(arena, m.body_count);
            const reference: *track.ReferenceScratch = try arena.create(track.ReferenceScratch);
            reference.* = try track.ReferenceScratch.init(arena, m);
            const width: usize = dynaflow.pose_point_width;
            const generated: []f32 = try arena.alloc(f32, rollouts * watch_decisions * width);
            const watching: []bool = try arena.alloc(bool, rollouts);
            @memset(watching, true);
            // The first rollouts kept to be watched (`G2Probe.kept_rollouts`): each from where it starts, standing,
            // then after every decision it is watched.
            const coordinate_count: usize = m.coordinate_count;
            const kept_count: usize = @min(probe.kept_rollouts, rollouts);
            const most_frames: usize = watch_decisions + 1;
            const kept: []KeptRollout = try arena.alloc(KeptRollout, kept_count);
            for (kept, 0..) |*one, character| {
                one.* = .{ .positions = try arena.alloc(f32, most_frames * coordinate_count), .frame_count = 0 };
                one.keep(fleet.data[character].joint_positions[0..coordinate_count]);
            }
            var points: usize = 0;
            for (0..watch_decisions) |decision| {
                const pushes_now: bool = play.pushed and decision == push_decision;
                if (pushes_now) {
                    for (watching, 0..) |is_watched, character| {
                        if (!is_watched) {
                            continue;
                        }
                        const direction_rad: f32 = 2 * pi * _f32(character) / _f32(rollouts);
                        fleet.push(character, probe.push_speed, direction_rad);
                    }
                }
                const every_episode_over: bool = judging.advance(chunk_actor.actor(), 1);
                for (watching, 0..) |*is_watched, character| {
                    if (!is_watched.*) {
                        continue;
                    }
                    // Its first episode over - a fall - the fleet has begun another: not watched.
                    if (fleet.dones[character]) {
                        is_watched.* = false;
                        continue;
                    }
                    track.stateOf(m, &fleet.data[character], simulated);
                    const point: []f32 = generated[points * width ..][0..width];
                    dynaflow.posePointInto(fleet, simulated.*, pose_bodies, point);
                    points += 1;
                    const is_kept: bool = character < kept_count;
                    if (is_kept) {
                        kept[character].keep(fleet.data[character].joint_positions[0..coordinate_count]);
                    }
                }
                if (every_episode_over) {
                    break;
                }
            }
            // The data: every clip's own poses, a decision's frames apart from its first frame, pooled.
            const frames_apart: usize = fleet.options.decide_every;
            var real_count: usize = 0;
            for (clips) |clip| {
                real_count += (clip.frame_count - 1) / frames_apart;
            }
            const real: []f32 = try arena.alloc(f32, real_count * width);
            var real_points: usize = 0;
            for (clips) |clip| {
                const clip_points: usize = (clip.frame_count - 1) / frames_apart;
                for (0..clip_points) |index| {
                    const frame: u32 = @intCast(1 + index * frames_apart);
                    const clock: rbt.ReferenceClock = .{ .head = .{ .origin = frame } };
                    fleet.referenceOfClock(clip, clock, reference);
                    const point: []f32 = real[real_points * width ..][0..width];
                    dynaflow.posePointInto(fleet, reference.state, pose_bodies, point);
                    real_points += 1;
                }
            }
            const radii: []f32 = try arena.alloc(f32, real_count);
            const flags: []f32 = try arena.alloc(f32, real_count);
            const watched_points: []const f32 = generated[0 .. points * width];
            const neighbours: usize = coverage_neighbours;
            const coverage: ?zn.CoverageDensity =
                zn.coverageDensity(f32, real, watched_points, width, neighbours, radii, flags) catch null;
            // The falls the judge counted over the starts' first episodes - G2's "never fall".
            const judged: GenerationRollouts = .{
                .rollouts = rollouts,
                .fell = @intCast(judging.result.failures),
                .start_frame = start_frame,
                .watched_seconds = watched_seconds,
                .watched_decisions = points,
                .coverage = coverage,
                .kept = kept,
                .frame_seconds = seconds_a_decision,
                .coordinate_count = coordinate_count,
            };
            return judged;
        }

        /// HOW THE POLICY IS JUDGED AS A PLAYER's (`judgeGenerationRollouts`, `playGetUps`, `judgeSteering`;
        /// `playedSettingsOf`).
        pub fn playedSettings(self: *const Self, steps: u32) learner.ActorSettings {
            const tracking: learner.ActorSettings = actorSettings(self.recipe, self.chunk_learner.options);
            return playedSettingsOf(self.recipe, tracking, steps);
        }

        /// `count` CHARACTERS ORDERED `style` and no path - a button's order - where the run's policy reads orders;
        /// none where it does not. Memory: `arena`'s.
        fn ordersOf(
            self: *const Self,
            arena: Allocator,
            count: usize,
            style: dynaflow.Style,
        ) !learner.Orders {
            if (!self.chunk_learner.options.draws.order_draw.enabled) {
                return .none;
            }
            const orders: []dynaflow.Order = try arena.alloc(dynaflow.Order, count);
            @memset(orders, .{ .style = style });
            return .{ .given = orders };
        }

        /// `count` CHARACTERS ASKED `input` throughout, where the run's policy reads the input; none where it does not.
        /// Memory: `arena`'s.
        fn inputsOf(
            self: *const Self,
            arena: Allocator,
            count: usize,
            input: CharacterInput,
        ) !learner.Inputs {
            if (!self.readsInput()) {
                return .none;
            }
            const inputs: []CharacterInput = try arena.alloc(CharacterInput, count);
            @memset(inputs, input);
            return .{ .given = inputs };
        }

        /// STEERED FROM NOISE (`Recipe.steering_rollouts`; `SteeringProbe`): the policy's slow average from noise in
        /// `Recipe.play_steps`, no site given, steered by a stick of each character's own - told so as its policy reads
        /// it: an order to travel along the path the stick leads (`dynaflow.Steering`), or the input's velocity - the
        /// first straight out, the characters' ways all round the circle, at `speed` - then turned a quarter left, a
        /// quarter right and about, and stopped, a leg each. From the standing pose G2 starts at, the reference held
        /// there: a fall is judged against standing. Each leg read once the turn is taken up: the velocity along the
        /// way asked and across it, and how far from it the character faces. Null where the first clip never stands.
        /// Memory: the judge's fleet in `gpa`, freed; the rest in `arena`.
        pub fn judgeSteering(
            self: *Self,
            gpa: Allocator,
            arena: Allocator,
            clips: []const *const dance.Clip,
            rollouts: u32,
            speed: f32,
        ) !?SteeringReading {
            const probe: SteeringProbe = .{};
            const orders: []dynaflow.Order = try arena.alloc(dynaflow.Order, rollouts);
            @memset(orders, .{ .style = .travel });
            const inputs: []CharacterInput = try arena.alloc(CharacterInput, rollouts);
            @memset(inputs, .{});
            // The policy reads the one it was trained with.
            var settings: learner.ActorSettings = self.playedSettings(self.recipe.play_steps);
            settings.orders = .{ .given = orders };
            settings.inputs = .{ .given = inputs };
            const start_clip: *const dance.Clip = clips[0];
            var options: track.Fleet.Options = self.judge_options;
            options.reference_held = true;
            options.task.drift_end = (track.Task{}).drift_end;
            const seconds_a_decision: f32 = track.secondsPerDecision(start_clip.frame_time, options.decide_every);
            const leg_decisions: usize = @round(probe.leg_seconds / seconds_a_decision);
            const settle_decisions: usize = @round(probe.settle_seconds / seconds_a_decision);
            const watch_decisions: usize = leg_decisions * SteeringProbe.legs.len;
            options.max_steps = @intCast(watch_decisions + 1);
            const standing_share: f32 = g2_probe.standing_share;
            const first_standing: []usize =
                try track.standingStarts(arena, self.model, start_clip, options, standing_share, 1) orelse return null;
            const starts: []usize = try arena.alloc(usize, rollouts);
            @memset(starts, first_standing[0]);
            var judging: track.Judging = try .init(gpa, self.model, start_clip, options, starts);
            defer judging.deinit();
            const fleet: *track.Fleet = judging.fleet;
            var chunk_actor: Actor = try .init(arena, fleet, self.playedPolicy(), settings);
            const watching: []bool = try arena.alloc(bool, rollouts);
            @memset(watching, true);
            const sticks: []dynaflow.Steering = try arena.alloc(dynaflow.Steering, rollouts);
            @memset(sticks, .{});
            var reading: SteeringReading = .{ .rollouts = rollouts, .speed = speed };
            for (0..watch_decisions) |decision| {
                const leg_index: usize = decision / leg_decisions;
                const leg: SteeringProbe.Leg = SteeringProbe.legs[leg_index];
                const is_read: bool = decision % leg_decisions >= settle_decisions;
                for (sticks, orders, inputs, 0..) |*stick, *order, *input, character| {
                    const way_rad: f32 = 2 * pi * _f32(character) / _f32(rollouts) + leg.way_rad;
                    const asked_speed: f32 = if (leg.stops) 0 else speed;
                    const asked: Vec = vec(asked_speed * @cos(way_rad), asked_speed * @sin(way_rad), 0);
                    const data: *const rbt.Data = &fleet.data[character];
                    const place: Vec = data.body_positions[fleet.root];
                    const root_rotation: Quat = data.body_orientations[fleet.root];
                    const heading_rad: f32 = fleet.headingRad(root_rotation);
                    if (is_read and watching[character]) {
                        const velocity: Vec = vec(data.joint_velocities[0], data.joint_velocities[1], 0);
                        const ahead: Vec = vec(@cos(way_rad), @sin(way_rad), 0);
                        const along: f32 = velocity[0] * ahead[0] + velocity[1] * ahead[1];
                        const across: f32 = velocity[1] * ahead[0] - velocity[0] * ahead[1];
                        const turned_away_rad: f32 = @abs(zm.wrapAngleRad(heading_rad - way_rad));
                        reading.legs[leg_index].add(along, across, turned_away_rad);
                    }
                    stick.advance(asked, seconds_a_decision);
                    order.path = stick.path(place, heading_rad, asked, seconds_a_decision);
                    input.velocity = dynaflow.toGameWorld(asked);
                }
                const every_episode_over: bool = judging.advance(chunk_actor.actor(), 1);
                for (watching, fleet.dones[0..rollouts]) |*is_watched, done| {
                    if (is_watched.*) {
                        reading.seconds_up += seconds_a_decision / _f32(rollouts);
                    }
                    is_watched.* = is_watched.* and !done;
                }
                if (every_episode_over) {
                    break;
                }
            }
            reading.fell = @intCast(judging.result.failures);
            return reading;
        }

        /// THE FLEET's OPTIONS FOR A GET-UP PROBE (`judgeGetUps`, `judgeGetUpsFromFalls`): the judge's, the reference
        /// held where each body starts, no drift end. What ends its episodes is set on the judged fleet itself
        /// (`playGetUps`): `track.Judging` gives every judged fleet the judge's task (`track.judgeTask`), whatever
        /// these options say.
        fn getUpOptions(self: *const Self) track.Fleet.Options {
            return getUpOptionsOf(self.judge_options);
        }

        /// A GET-UP PROBE PLAYED (`judgeGetUps`, `judgeGetUpsFromFalls`): the policy's slow average from noise - t0 =
        /// 0, `Recipe.rise_steps` Euler steps, every site masked - played by `rollouts` characters at once from
        /// `starts`, each drawing its own noise, the reference held where it began and NOTHING ENDING AN EPISODE but a
        /// body whose numbers break (`neverEnding`, put on the judged fleet once it is made): each watched
        /// `GetUpProbe.watch_seconds` whole. A rollout STANDS where its head holds the stand height - the probe's
        /// share of `starts.highest_head` -
        /// for the hold, on the floor (`GetUpProbe.floor_reach`); read: how many, how soon, how far apart they stood,
        /// which ended early and why, and every watched pose against `clips`' poses pooled; `search` said with them.
        /// Null where the task names no head. Memory: the judge's fleet in `gpa`, freed; the rest in `arena`.
        fn playGetUps(
            self: *Self,
            gpa: Allocator,
            arena: Allocator,
            clips: []const *const dance.Clip,
            rollouts: u32,
            starts: GetUpStarts,
            search: LyingSearch,
        ) !?GetUpRollouts {
            const pose_bodies: dynaflow.PoseBodies = dynaflow.PoseBodies.find(self.judge_options.body_names) orelse {
                return error.PoseBodiesMissing;
            };
            var settings: learner.ActorSettings = self.playedSettings(self.recipe.rise_steps);
            settings.orders = try self.ordersOf(arena, rollouts, .rise);
            // Asked to move and to go nowhere: a character that lies down gets up.
            settings.inputs = try self.inputsOf(arena, rollouts, .{});
            const probe: GetUpProbe = getup_probe;
            var options: track.Fleet.Options = self.getUpOptions();
            const start_clip: *const dance.Clip = starts.clip;
            const seconds_a_decision: f32 = track.secondsPerDecision(start_clip.frame_time, options.decide_every);
            const watch_decisions: usize = @round(probe.watch_seconds / seconds_a_decision);
            const hold_rounded: usize = @round(probe.stand_hold_seconds / seconds_a_decision);
            const hold_decisions: usize = @max(hold_rounded, 1);
            options.max_steps = @intCast(watch_decisions + 1);
            const start_count: usize = starts.frames.len;
            assertf(start_count == rollouts, @src(), "{d} starts, {d} rollouts", .{ start_count, rollouts });
            var judging: track.Judging = try .init(gpa, self.model, start_clip, options, starts.frames);
            defer judging.deinit();
            const fleet: *track.Fleet = judging.fleet;
            // NOTHING ENDS AN EPISODE BUT A BROKEN BODY. The judged fleet was given the judge's task
            // (`track.judgeTask`): its episodes end at SuperMimic's fall - the root's height off the held reference's,
            // or its lean - in metres measured from the judged clip. A body that gets up leaves the lying reference by
            // far more than a fall's height, and a clip that only lies makes that height a few centimetres: every
            // limit is put past reach here (`neverEnding`), after the fleet made them, so that only numbers that break
            // end a watch (Dec 20: before this, a rising body was ended as fallen, and every limp fall at its first
            // decision).
            fleet.options.task.termination = neverEnding(fleet.options.task.termination);
            var chunk_actor: Actor = try .init(arena, fleet, self.playedPolicy(), settings);
            const m: *const rbt.Model = fleet.m;
            const head: usize = try track.headBody(options.task.head_body, options.body_names) orelse return null;
            const stand_height: f32 = probe.stand_share * starts.highest_head;
            const simulated: *track.State = try arena.create(track.State);
            simulated.* = try track.State.init(arena, m.body_count);
            const reference: *track.ReferenceScratch = try arena.create(track.ReferenceScratch);
            reference.* = try track.ReferenceScratch.init(arena, m);
            const width: usize = dynaflow.pose_point_width;
            const generated: []f32 = try arena.alloc(f32, rollouts * watch_decisions * width);
            const watching: []bool = try arena.alloc(bool, rollouts);
            @memset(watching, true);
            // Each rollout's run of decisions with its head up, the decision its hold began where it stood, and its
            // root's place there.
            const up_run: []usize = try arena.alloc(usize, rollouts);
            @memset(up_run, 0);
            const stood_at: []?usize = try arena.alloc(?usize, rollouts);
            @memset(stood_at, null);
            const stood_places: []Vec = try arena.alloc(Vec, rollouts);
            // Each rollout's root where it began: a stand's place is measured from it.
            const start_places: []Vec = try arena.alloc(Vec, rollouts);
            for (start_places, 0..) |*place, character| {
                place.* = fleet.data[character].body_positions[fleet.root];
            }
            // Each rollout's early end, where it had one: the decision and why.
            const ended_at: []?usize = try arena.alloc(?usize, rollouts);
            @memset(ended_at, null);
            const end_reasons: []track.End = try arena.alloc(track.End, rollouts);
            // The first rollouts kept to be watched, each from its start.
            const coordinate_count: usize = m.coordinate_count;
            const kept_count: usize = @min(probe.kept_rollouts, rollouts);
            const kept: []KeptRollout = try arena.alloc(KeptRollout, kept_count);
            for (kept, 0..) |*one, character| {
                const room: []f32 = try arena.alloc(f32, (watch_decisions + 1) * coordinate_count);
                one.* = .{ .positions = room, .frame_count = 0 };
                one.keep(fleet.data[character].joint_positions[0..coordinate_count]);
            }
            var points: usize = 0;
            for (0..watch_decisions) |decision| {
                const every_episode_over: bool = judging.advance(chunk_actor.actor(), 1);
                for (watching, 0..) |*is_watched, character| {
                    if (!is_watched.*) {
                        continue;
                    }
                    // An episode that ended - its body's numbers broken, or its clip's end - is watched no more, and
                    // why is kept.
                    if (fleet.dones[character]) {
                        is_watched.* = false;
                        ended_at[character] = decision;
                        end_reasons[character] = fleet.ends[character];
                        continue;
                    }
                    track.stateOf(m, &fleet.data[character], simulated);
                    const point: []f32 = generated[points * width ..][0..width];
                    dynaflow.posePointInto(fleet, simulated.*, pose_bodies, point);
                    points += 1;
                    const is_kept: bool = character < kept_count;
                    if (is_kept) {
                        kept[character].keep(fleet.data[character].joint_positions[0..coordinate_count]);
                    }
                    const head_up: bool = simulated.positions[head][2] >= stand_height;
                    // On the floor: some body's lowest point within reach of it - a body thrown into the air with its
                    // head high is not standing.
                    var lowest_point: f32 = zm.floatMax(f32);
                    for (simulated.lowest) |height| {
                        lowest_point = @min(lowest_point, height);
                    }
                    const on_floor: bool = lowest_point <= probe.floor_reach;
                    const stands_now: bool = head_up and on_floor;
                    up_run[character] = if (stands_now) up_run[character] + 1 else 0;
                    const holds_now: bool = up_run[character] >= hold_decisions and stood_at[character] == null;
                    if (holds_now) {
                        stood_at[character] = decision + 1 - hold_decisions;
                        stood_places[character] = simulated.positions[fleet.root] - start_places[character];
                    }
                }
                if (every_episode_over) {
                    break;
                }
            }
            // How many stood, how soon, and how far apart on the floor.
            var stood: u32 = 0;
            var seconds_sum: f64 = 0;
            var seconds_squares: f64 = 0;
            for (stood_at) |maybe_decision| {
                if (maybe_decision) |decision| {
                    const seconds: f64 = _f64(decision + 1) * seconds_a_decision;
                    stood += 1;
                    seconds_sum += seconds;
                    seconds_squares += seconds * seconds;
                }
            }
            const stood_count: f64 = _f64(@max(stood, 1));
            const mean_seconds: f64 = seconds_sum / stood_count;
            const spread_squared: f64 = @max(seconds_squares / stood_count - mean_seconds * mean_seconds, 0);
            var distance_sum: f64 = 0;
            var pairs: usize = 0;
            for (stood_at, 0..) |first_at, first| {
                if (first_at == null) {
                    continue;
                }
                for (stood_at[first + 1 ..], first + 1..) |second_at, second| {
                    if (second_at == null) {
                        continue;
                    }
                    const apart: Vec = stood_places[first] - stood_places[second];
                    distance_sum += @sqrt(apart[0] * apart[0] + apart[1] * apart[1]);
                    pairs += 1;
                }
            }
            const places_apart: f64 = if (pairs > 0) distance_sum / _f64(pairs) else 0;
            // The early ends, by why, and the soonest.
            var ended_early: u32 = 0;
            var ended_lost: u32 = 0;
            var ended_at_clip_end: u32 = 0;
            var first_end: usize = watch_decisions;
            for (ended_at, end_reasons) |maybe_decision, reason| {
                const decision: usize = maybe_decision orelse continue;
                ended_early += 1;
                ended_lost += @intFromBool(reason == .lost);
                ended_at_clip_end += @intFromBool(reason == .clip_end);
                first_end = @min(first_end, decision);
            }
            const first_end_seconds: f32 = if (ended_early > 0) _f32(first_end + 1) * seconds_a_decision else 0;
            // The data: every judged clip's own poses, a decision's frames apart, pooled.
            const frames_apart: usize = fleet.options.decide_every;
            var real_count: usize = 0;
            for (clips) |clip| {
                real_count += (clip.frame_count - 1) / frames_apart;
            }
            const real: []f32 = try arena.alloc(f32, real_count * width);
            var real_points: usize = 0;
            for (clips) |clip| {
                const clip_points: usize = (clip.frame_count - 1) / frames_apart;
                for (0..clip_points) |index| {
                    const frame: u32 = @intCast(1 + index * frames_apart);
                    const clock: rbt.ReferenceClock = .{ .head = .{ .origin = frame } };
                    fleet.referenceOfClock(clip, clock, reference);
                    const point: []f32 = real[real_points * width ..][0..width];
                    dynaflow.posePointInto(fleet, reference.state, pose_bodies, point);
                    real_points += 1;
                }
            }
            const radii: []f32 = try arena.alloc(f32, real_count);
            const flags: []f32 = try arena.alloc(f32, real_count);
            const watched_points: []const f32 = generated[0 .. points * width];
            const neighbours: usize = coverage_neighbours;
            const coverage: ?zn.CoverageDensity =
                zn.coverageDensity(f32, real, watched_points, width, neighbours, radii, flags) catch null;
            const judged: GetUpRollouts = .{
                .found_lying = true,
                .lowest_share = search.lowest_share,
                .search = search,
                .from_falls = starts.from_falls,
                .rollouts = rollouts,
                .stood = stood,
                .start_clip = starts.named_clip,
                .start_frame = starts.named_frame,
                .watched_seconds = probe.watch_seconds,
                .mean_seconds_to_stand = @floatCast(mean_seconds),
                .spread_seconds_to_stand = @floatCast(@sqrt(spread_squared)),
                .stood_places_apart = @floatCast(places_apart),
                .ended_early = ended_early,
                .ended_lost = ended_lost,
                .ended_at_clip_end = ended_at_clip_end,
                .first_end_seconds = first_end_seconds,
                .coverage = coverage,
                .kept = kept,
                .frame_seconds = seconds_a_decision,
                .coordinate_count = coordinate_count,
            };
            return judged;
        }

        /// GET-UPS FROM NOISE (robotgpu_plan.md v9's 4.8, GU1; `Recipe.getup_rollouts`, `GetUpProbe`): `rollouts`
        /// characters from ONE LYING POSE of `clips` (`lyingStart`), played as `playGetUps` plays them. Where no clip
        /// lies, nothing is played and the reading says how low the clips' heads go. Null where the task names no
        /// head. Memory: the judge's fleet in `gpa`, freed; the rest in `arena`.
        pub fn judgeGetUps(
            self: *Self,
            gpa: Allocator,
            arena: Allocator,
            clips: []const *const dance.Clip,
            rollouts: u32,
        ) !?GetUpRollouts {
            const probe: GetUpProbe = getup_probe;
            const options: track.Fleet.Options = self.getUpOptions();
            // A task that names no head has no stand to read: null, as documented.
            _ = try track.headBody(options.task.head_body, options.body_names) orelse return null;
            const search: LyingSearch = try lyingStart(arena, self.model, clips, options, probe.lying_share);
            const lying: LyingStart = search.start orelse {
                const none_lies: GetUpRollouts = .{
                    .found_lying = false,
                    .lowest_share = search.lowest_share,
                    .search = search,
                    .rollouts = 0,
                    .stood = 0,
                    .start_clip = 0,
                    .start_frame = 0,
                    .watched_seconds = 0,
                    .mean_seconds_to_stand = 0,
                    .spread_seconds_to_stand = 0,
                    .stood_places_apart = 0,
                    .coverage = null,
                    .kept = &.{},
                    .frame_seconds = 0,
                    .coordinate_count = 0,
                };
                return none_lies;
            };
            const frames: []usize = try arena.alloc(usize, rollouts);
            @memset(frames, lying.frame);
            const starts: GetUpStarts = .{
                .clip = clips[lying.clip],
                .frames = frames,
                .highest_head = lying.highest_head,
                .named_clip = lying.clip,
                .named_frame = lying.frame,
                .from_falls = false,
            };
            return self.playGetUps(gpa, arena, clips, rollouts, starts, search);
        }

        /// GET-UPS FROM LIMP FALLS (robotgpu_plan.md v9's 4.8, GU3's first item; `Recipe.getup_fall_rollouts`):
        /// `rollouts` characters, each from ITS OWN LIMP FALL off the standing frames of the first of `clips`
        /// (`limpFallsClip`: lies no take holds, the same falls at every judgement, kept in the judge's rotation boxes
        /// - the training fleet's - as they fall), played as `playGetUps` plays them, the stand measured against that
        /// clip's highest head. Null where the task names no head or the clip never stands. Memory: the judge's fleet
        /// and the falls' scratch in `gpa`, freed; the rest in `arena`.
        pub fn judgeGetUpsFromFalls(
            self: *Self,
            gpa: Allocator,
            arena: Allocator,
            clips: []const *const dance.Clip,
            rollouts: u32,
        ) !?GetUpRollouts {
            const probe: GetUpProbe = getup_probe;
            const options: track.Fleet.Options = self.getUpOptions();
            const falls: *LimpFalls = try arena.create(LimpFalls);
            const boxes: ?[]const ?rbt.RotationBox = options.rotation_boxes;
            falls.* = try limpFallsClip(gpa, arena, self.model, clips[0], options, probe, boxes, rollouts) orelse
                return null;
            const no_search: LyingSearch = .{ .start = null, .lowest_share = 1 };
            const starts: GetUpStarts = .{
                .clip = &falls.clip,
                .frames = falls.starts,
                .highest_head = falls.highest_head,
                .named_clip = 0,
                .named_frame = 0,
                .from_falls = true,
            };
            return self.playGetUps(gpa, arena, clips, rollouts, starts, no_search);
        }

        /// THE TRAINING FLEET's FALLEN STARTS FROM PHYSICS (`Recipe.fallen_poses`): `count` limp falls off the first
        /// clip's standing frames, kept in the fleet's boxes, their draws apart from the judge's falls' - each paired
        /// with its nearest get-up (`fallenPoses`) - given to the fleet. Returns how many; 0 where the first clip never
        /// stands or no clip rises. Memory: `arena`'s, which must outlive the fleet's last episode.
        pub fn giveFallenPoses(
            self: *Self,
            gpa: Allocator,
            arena: Allocator,
            count: u32,
        ) !usize {
            const fleet: *track.Fleet = self.chunk_learner.fleet;
            const falls: LimpFalls = try self.limpFallsForStarts(gpa, arena, count) orelse return 0;
            const book: dynaflow.OrderBook = self.chunk_learner.options.order_book;
            fleet.fallen_poses = try fallenPoses(arena, fleet, falls, book) orelse return 0;
            return fleet.fallen_poses.len;
        }

        /// `count` limp falls off the first clip's standing frames, kept in the training fleet's boxes, their draws
        /// apart from the judge's falls'; null where that clip never stands.
        fn limpFallsForStarts(
            self: *const Self,
            gpa: Allocator,
            arena: Allocator,
            count: u32,
        ) !?LimpFalls {
            var probe: GetUpProbe = getup_probe;
            probe.fall_seed +%= 7919;
            const options: track.Fleet.Options = self.getUpOptions();
            const boxes: ?[]const ?rbt.RotationBox = options.rotation_boxes;
            const clip: *const dance.Clip = self.chunk_learner.fleet.clips[0];
            return limpFallsClip(gpa, arena, self.model, clip, options, probe, boxes, count);
        }

        /// BODIES FALLEN LIMP, for a stream to begin episodes on (`robot_stream.Stream.turnOver`): `count` of them,
        /// each as it lies and as it moves there, with no frame of any clip beside it - the stream finds its own way
        /// up. None where the first clip never stands. Memory: `arena`'s.
        pub fn limpFallPoses(
            self: *const Self,
            gpa: Allocator,
            arena: Allocator,
            count: u32,
        ) ![]track.FallenPose {
            if (count == 0) {
                return &.{};
            }
            const falls: LimpFalls = try self.limpFallsForStarts(gpa, arena, count) orelse return &.{};
            const fleet: *const track.Fleet = self.chunk_learner.fleet;
            var data: rbt.Data = try .init(arena, self.model);
            var state: track.State = try .init(arena, self.model.body_count);
            const poses: []track.FallenPose = try arena.alloc(track.FallenPose, falls.starts.len);
            for (poses, falls.starts) |*pose, start| {
                fleet.referenceStateInto(&falls.clip, @intCast(start), &data, &state);
                pose.* = .{
                    .positions = try arena.dupe(f32, data.joint_positions),
                    .velocities = try arena.dupe(f32, data.joint_velocities),
                    .clip = 0,
                    .frame = 0,
                };
            }
            return poses;
        }

        /// WHAT THE JUDGE PLAYS: the chunk policy's slow average (5.6), read with the learner's rule, layout and
        /// sites - what a page's player plays from its file (`Player.played`), to the bit.
        pub fn playedPolicy(self: *const Self) Actor.Played {
            const chunk_learner: *const Learner = self.chunk_learner;
            const played: Actor.Played = .{
                .forward = &chunk_learner.policy.host,
                .weights = chunk_learner.policy.average,
                .rule = chunk_learner.rule,
                .layout = chunk_learner.layout,
                .sites = chunk_learner.sites,
            };
            return played;
        }

        /// THE CHUNK POLICY's ACTOR FOR THE RECOVERY PROBE on `clip` from `start_count` starts (`track.probeRecovery`,
        /// which makes its own fleets on the judge's options): its slow average playing as it is judged, the actor
        /// made for four characters a start (`ChunkActor.initSized`). Memory: the actor in `arena`; its sizing fleet
        /// in `gpa`, freed.
        pub fn probeActor(
            self: *const Self,
            gpa: Allocator,
            arena: Allocator,
            clip: *const dance.Clip,
            start_count: usize,
        ) !track.Actor {
            const settings: learner.ActorSettings = actorSettings(self.recipe, self.chunk_learner.options);
            const characters: usize = track.RecoveryProbe.charactersFor(start_count);
            const chunk_actor: *Actor = try arena.create(Actor);
            chunk_actor.* = try Actor.initSized(
                gpa,
                arena,
                self.model,
                clip,
                self.judge_options,
                characters,
                self.playedPolicy(),
                settings,
            );
            return chunk_actor.actor();
        }

        /// THE SERVO ALONE on `clip`, as `judgeClip` judges the policy: the baseline its judgements are read against.
        pub fn judgeServo(
            self: *const Self,
            gpa: Allocator,
            arena: Allocator,
            clip: *const dance.Clip,
            start_spacing: usize,
        ) !ClipJudgement {
            const starts: []usize = try track.evenStarts(arena, clip, start_spacing);
            const options: track.Fleet.Options = self.judge_options;
            const from_starts: track.Judgement = try track.judge(gpa, self.model, clip, options, starts, null);
            const whole_start = [_]usize{1};
            const whole: track.Judgement = try track.judge(gpa, self.model, clip, options, &whole_start, null);
            const judged: ClipJudgement = .{ .starts = from_starts, .whole = whole };
            return judged;
        }
    };
}
