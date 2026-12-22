# robotgpu plan v9 - one policy through Geno's own physics: reproduce DynaFlow+ and ∇Mimic, then pass them

STATUS (Dec 19 2026, evening): FINAL, UNDER WAY - every decision (D22 to D26, section 6) listed back and agreed (Simon,
Dec 19: "Agree, final, go"). T1 to T10 built (section 4.1); tonight at 22:00 the fourteenth night; then 4.3's reading,
4.4's build and 4.5's night, D27 and D28 asked after the reading. D23 DECIDED: bet B,
DynaFlow+'s generation, leads. D22 DECIDED: a tracker judged in its training fleet's boxes. D24 DECIDED: tonight's three
runs (section 4). D25 DECIDED: the shortcut first, the mean flow beside it on the toy. D26 DECIDED: LAFAN1 whole,
fetched by Simon. Written on Simon's ask: "We want to reproduce dynaflow+ and nablamimic as well as possible, and try to
improve them as much as possible with some of the other ideas we have: improvedmeanflow, skipworldmodels, planners,
multitimeresolution, etc. Look at our current plan and improve it and make it more complete. Focus it on the ideas you
think are the most important, and have real chance of moving the state of the art". The same message: no more big tests
today; the next run tonight at 22:00; today goes through as much of the plan as can be built. claude.md's "MAKE A PLAN"
procedure: v8 read whole, with `dynaflow_plan.md`, `nablamimic_plan.md`, `nablamimic_study.md` and every note on the
four ideas (sections 2 and 3 hold what they say).
v8 (Dec 18 to 19) is `archive/robotgpu_plan_v8.md`, whole; v1 to v7 beside it. Its decisions D14 to D21 stay in force
(section 6.1) and its journal goes on here (section 10). The annexes keep their designs - `dynaflow_plan.md`
(DynaFlow+'s D1 to D13) and `nablamimic_plan.md` (∇Mimic's D1 to D6): on ORDER this file wins, on DESIGN they do.

HOW TO READ THIS FILE
  1  the goal; the two papers and what reproducing each means; the five bets past them    why, and what would be new
  2  where we stand on Dec 19: the gates read, the ideas' notes                           what we know
  3  the bets: each one's claim, its evidence, its build, its bar, its risk                the work
  4  the order: today, tonight, this week, after                                           what to do next
  5  v8's tracks placed under the bets                                                     nothing lost
  6  decisions in force; open (D22 to D26)                                                  what Simon decides
  7  the rules of the work                                                                  how we work
  8  where the ids went                                                                     the ledger
  9  the annexes and the references
  10 the journal

NAMES. Gates G0 to G5 are DynaFlow+'s, G6 is v8's, A1 is new here (section 1); ∇Mimic's own gates are written
"∇Mimic's G1" so they never read as DynaFlow+'s. The bets are A to E (section 3), their pieces A1, B1 ... - bet A's
A1 to A7 are not v8's phase-A steps, which are done or placed (section 5). Stages DF0 to DF14 are DynaFlow+'s, N0 to N6
∇Mimic's. New decisions continue the numbers: D22 onward.

## 1. The goal, the two papers, and the bets past them

THE GOAL (v8's, unchanged). One network on Geno - THE POLICY - trained in one stage through the exact gradient of
Geno's own simulator. It reads the body's state, a noisy reference chunk, the flow time t and a masked keypoint
condition, and writes a chunk of pose commands and limb stiffnesses through the action filter. Two dials choose what it
does: t0 near 1 with every keypoint on, it TRACKS a clip; t0 = 0, it GENERATES - free, or meeting the keypoints given.
GOAL I, THE RETURN: beat SuperMimic from a few minutes of mocap - in tracking, in robustness, and in the fluid return
from very large pushes: get up, walk back. GOAL II, THE NAVIGATOR: the same policy told where to go by a sparse query.

THE TWO PAPERS, AND WHAT REPRODUCING EACH MEANS HERE.
  ∇MIMIC (arXiv 2610.41654; `nablamimic_study.md`). Exact contact gradients, each sample's action cotangent clipped at
    three times its batch's median, PODS targets and eight regression steps, on NablaEngine (MuJoCo with a fused
    adjoint). All 40 LAFAN1 clips on a Unitree G1, one policy, one GPU: SuperMimic's 0.82 in 20 minutes (SuperMimic:
    1.2 h on an H100), 0.874 at 1.8 h; its v2 recipe 0.866 in 4.4 to 6 minutes and 0.93 at 1.7 h; PPO on the same
    engine 0.64 at 3 h; SHAC on exact gradients diverges within 0.06 h. Its ablations: no clip -0.293, one Adam step in
    place of the targets -0.049, H = 32 in place of 64 -0.036.
    REPRODUCED HERE WHEN Geno's exact gradient (N4a, or its device twin) reaches SuperMimic's success - every whole
    clip completed, their mean normalised return 0.82 or more - over EVERY clip it trains on, the takes included, in
    hours on the laptop; and its ablations say the same here.
  DYNAFLOW+ (arXiv 2612.22298; `dynaflow_plan.md` section 2). A flow-matching chunk policy whose loss is taken through
    differentiable physics; one stage, two regimes; a value tail and window continuation. On BONES-SEED (264 h):
    tracking 99.85% success, LAFAN1 unseen 67.5% (17.5% without the value tail, 0% without continuation); generation
    from noise surviving a 3 m/s push 99.8% of the time; 5, 3 and 1 keypoints met 99.85, 99.85 and 99.78% - ahead of a
    planner over a tracker and of a distilled student, which lose "on the seams".
    REPRODUCED HERE WHEN its gates pass on Geno (G1 to G5, below): G1 PASSED Dec 19 in the tracker's form; G2
    (generation), G3 (sparse keypoints) and G4 (the value tail and continuation matter, on a held take too) have never
    been measured.

THE BETS - the ideas with a real chance to move the state of the art, each where the two papers stop (section 3 has
each in full; D23 asks their order):
  A  EXACT GRADIENTS AT SCALE, ON ONE MACHINE. The exact gradient already tracks a 96-minute database to the minute's
     success in 45 minutes on 16 CPU threads, at about a hundredth of NablaEngine's throughput. Shown over every take,
     on a held take, then on the device: a whole database's tracker trained in hours on a laptop.
  B  ONE POLICY THAT TRACKS AND GENERATES, THROUGH THE EXACT ADJOINT. DynaFlow+ with ∇Mimic's machinery - the exact
     adjoint, the per-sample clip, PODS targets, the critic - in place of autodiff and plain backpropagation: its G2 to
     G4 on Geno, from minutes of data where the paper had 264 hours.
  C  ONE PASS. Generation in one network call at the coverage of five Euler steps - the shortcut, or an improved mean
     flow trained through the physics - so the generator costs what the tracker does, with no forward model at play.
  D  THE TRUE PHYSICS AT PLAY TIME, AND LEARNING FROM IT. The generator proposes many chunks, each rolled on an exact
     copy of the character, the critic chooses; the chosen become the flow's own targets. Test-time search neither
     paper does - their robots have no simulator at hand; a character has one - aimed at the return from large pushes
     and lies (Goal I).
  E  MANY TIME SCALES. Keypoints asked at several times ahead, from 0.13 s to a second and more; the chunk and the
     window at the lengths each regime wants; a rolling sampler: the navigator's query seconds ahead, which DynaFlow+'s
     keypoints at 0.14 s do not reach (Goal II).
  NOT A BET NOW - THE SKIP WORLD MODEL (Track J). Two built, neither ever run; a learned model's gradient measured
  against the exact one at a cosine of 0.59 at one decision and 0.15 at twenty (N2), and the critic now carries the
  horizon that was its case (71% of the return past 20 decisions). The true physics on a copy serves the planner. It
  wakes as bet D's screen if the device's copies cost too much, or as a model fitted to the exact gradient's products
  (DynaFlow+'s 11.2b') if a horizon past the window is ever wanted beside the critic.

THE GATES (DynaFlow+'s G0 to G5 and v8's G6, as `archive/robotgpu_plan_v8.md` section 1 wrote them; Dec 19's readings):
  G0 THE GROUND HOLDS. Under pushes: passed with a warning (C02 jittery after 9 hours; D16's rate gradient is built,
     its long run to come). Its scale: PASSED Dec 19, read in the boxes the policy trained in - N4a on the 14 takes at
     the minute's success from round 1,000, 45 minutes (D22 asks how a tracker is judged).
  G1 THE TRACKING REGIME COSTS NOTHING. PASSED Dec 19 (the thirteenth night's run 2, round 432) - in the tracker's
     offset form, which cannot generate; read again in the form that can (B1).
  G2 IT GENERATES AND STAYS UP; G3 SPARSE KEYPOINTS ARE MET; G4 THE VALUE TAIL AND CONTINUATION MATTER; G5 ON THE
     DEVICE, ON THE TAKES; G6 THE RETURN: as v8 wrote them; none read.
  A1 NEW - EVERY TRAINED CLIP: SuperMimic's success over every clip a run trains on (the minute and the 14 takes with
     their mirrors), judged on starts drawn across every take beside the minute's four; then on a held take. ∇Mimic's
     paper's own measure, at our scale.

## 2. Where we stand on Dec 19

THE GATES READ (the journal has each number):
  * N4a, THE EXACT GRADIENT (∇Mimic's learner on the CPU fleet, 16 threads, about 3,000 decisions a second): the
    minute's four clips to SuperMimic's success at round 288 (17 minutes); the 14 takes with their mirrors (95.7
    minutes) to the minute's success at round 1,000 (45 minutes) and 0.975 at 5 hours, read in the training fleet's
    boxes; under pushes the best recovery measured here (48% back from 2 m/s, C02), jittery after 9 hours.
  * DYNAFLOW+ ON GENO: G1 at round 432 in the tracker's offset form - the starts 0.904, every whole clip completed
    (0.951). Its tracking flat from round 3,400 (the starts near 0.97); its training objective still rising slowly (T a
    decision 4.50 to 4.59 from round 2,000 to 7,000), the loss of the windows below the tracking regime halved - the
    generating half learning where no judge looked. The pose command from its ranges' middle trained away from its
    reference (DF8's 24); D21's command from the body's own pose is built, its ablations unrun.
  * THE JUDGE: a tracker judged in each clip's own rotation boxes lost the get-up its training had learned (9 of 18
    starts falling, 0 in its training fleet's boxes): every tracker's judgement on many clips waits on D22.
  * THE DEVICE: the exact gradient on the 5060 bit for bit with the CPU's (C1 to C3d), at the CPU's own pace - about
    2,950 character-decisions a second at 1,024 worlds; Newton's solve is 90% of a decision.
  * NEVER RUN ON GENO: the critic - the value tail DynaFlow+'s paper finds to be nearly the whole difference on unseen
    motion; generation; the rate's gradient over hours (D16); the device teacher (C3d); the twelfth night's noise bar
    (C10), so Dec 18's six day ablations (C07, C08, C09, C11, C12, C13) are unread.

WHAT THE IDEAS' NOTES SAY (the survey of Dec 19, from v4 to v8 and the annexes):
  * IMPROVED MEAN FLOW (Geng et al., arXiv 2512.02012): built for the kinematic flow - the network's tangent pass
    (KM1), the objective (KM2), the gain column (KM3), aligned with iMF's own code Dec 6 - and measured Dec 9 at equal
    updates: one jump samples 24 rollouts in 3.7 s against four Euler steps' 13.4 s and moves as well (toe slip 0.77
    against 0.98 cm a frame, jitter 0.13 against 0.22 cm; the gain column gives back the asked get-ups the jump lost,
    22 of 24). On DynaFlow+'s policy its identity needs the chunk's derivative along t, which runs forward through
    the physics - a tangent we do not have - so DynaFlow+'s one pass was written as the shortcut (DF13); on the toy,
    one jump of the shortcut at weight 3 makes 85% of five Euler steps' motions.
  * THE SKIP WORLD MODEL: `SkipModel` and `WorldHeads` built (v5), neither run in any night, both refused under the
    normed world model; Simon, Nov 24: "the skip model quality is the key". Its case: 71% of the return lies past a
    window of 20 decisions at discount 0.983 - which the critic now carries.
  * PLANNERS: twelve nights of physics planners never taught a Gaussian policy (narrow draws of 0.09 rad, a reward
    saturated a metre from the reference, labels dropped "after a loss"); DynaFlow+'s sampler on the true physics is
    built (DF7: `CharacterApart`, K = 5) and has never sampled a trained generator.
  * MANY TIME SCALES: scattered. The keypoints' times ahead a list ([4] decisions now; F5); the chunk's length measured
    (H = 1, 2, 3 - the chunk's cost is its exploration carried open loop); windows of 16 and 64 unread; the rolling
    sampler on the toy (seams switched 1 to 4 times against fresh noise's 16 to 32, at a cost in precision).

## 3. The bets

Each piece: its code, one check that can come out red, one mutation; its bar written before its run.

3.1 BET A - EXACT GRADIENTS AT SCALE, ON ONE MACHINE
  CLAIM: a laptop trains a whole mocap database's tracker to SuperMimic's success in hours.
  EVIDENCE: G0's scale half (section 2); ∇Mimic's own ablations; N4a's gradient at the bit with the device's.
  BUILD:
    A1 THE JUDGE OVER EVERY TRAINED CLIP. Starts drawn across every take and its mirror (a start every 10 s: about 290
       on the 14 takes), each start's episode to its fall or 10 s, its normalised return; per take, the share of
       starts that hold and their mean return - the paper's measure - beside the minute's four whole clips, the gate's
       continuity. In the boxes D22 names. CHECK: on the minute's four clips it reads what the judge reads today.
       MUTATION: a take's reference shifted a second - its starts fall.
    A2 A HELD TAKE: recipes that train on 13 takes and judge the 14th (G4 asks it too).
    A3 THE CRITIC's HOUR ON N4a (built Dec 17, off; ∇Mimic's D6): against the constant end value, at equal rounds -
       the value tail ∇Mimic's paper prices at 0.02 and DynaFlow+'s at most of its unseen motion.
    A4 D16's LONG RUN under pushes (the rate's gradient, built Dec 18): against C02's turn after 9 hours.
    A5 THE DEVICE AT SPEED (C5): each step's Newton answer, joint forces and the rows' residual, force and flag kept
       (about 42,000 floats a world at 32 decisions; a world arena of 2^26), the forward again skipping the re-solve;
       then a workgroup a world in the backward kernels. BAR: the window walked back at twice the CPU's
       character-decisions a second or more, at 1,024 worlds, bit for bit with the twin.
    A6 THE DEVICE TEACHER's FIRST RUN (C3d, built, its recipe dry-run), against N4a at equal rounds.
    A7 MORE DATA (D26): LAFAN1 whole - 77 sequences, the paper's 40 clips; v7's Q7 folder of 39 takes first.
  BAR: SuperMimic's success over every trained clip (A1) on the 14 takes within 3 hours of the CPU fleet - ∇Mimic's
  claim, at our scale; on the held take, a reading.
  RISK: whole takes judged whole cost hours - A1 judges starts; the device's memory (8 GB) for 1,024 worlds with the
  kept answers.

3.2 BET B - DYNAFLOW+ THROUGH THE EXACT ADJOINT: G2 TO G4
  CLAIM: one policy tracks and generates on Geno from minutes of data, trained in one stage through the exact adjoint.
  EVIDENCE: G1 (section 2); DF8's ladder (the flow time's spread its largest cost, the chunk's its open-loop
  exploration, the objective by regime); the toy's critic, which needed the deviation end.
  BUILD (`dynaflow_plan.md`'s DF9 and what it waits on):
    B1 THE POSE PATH: D21's three ablations (`recipes/dynaflow_d21`: the own pose, the ranges' middle, the control at
       seed 2) - the form G2 stands on, chosen by G1's bar in that form.
    B2 THE CRITIC IN THE CHUNK LEARNER (DF5, built, off) - and its state saved, so a run with it on can be carried on.
    B3 THE DEVIATION END (5.4's 4a): a window ended 15 cm off its reference - the toy's fix for the critic.
    B4 GENERATION JUDGED (12.6's 3a, built, never run): 200 rollouts of 20 s from standing, falls a second, coverage
       and density against the takes' (5.9), the 3 m/s push at 4 s.
    B5 THE FLEET's FEATURES THROUGH THE CHUNK LEARNER (4b): pushes, fallen starts, the aftermath - refused today.
    B6 DF9's NIGHT: G2, G3 and G4 on the data ladder (the minute, the 8 takes, the 14 with one held out) and its
       ablations (no value tail, no continuation, the first chunk alone, the straight gradient, H = 5).
  BAR: G2 and G3 as written; G4 - each of the value tail and continuation costs success on the held take.
  RISK: the regimes compete in one network - the tracking share, then the widened network (D9) are the remedies, the
  student (Track S) if neither holds.

3.3 BET C - ONE PASS: THE SHORTCUT, OR AN IMPROVED MEAN FLOW THROUGH THE PHYSICS
  CLAIM: generation in one call, at the coverage and survival of K = 5 - no forward model at play time, the generator
  as cheap as the tracker.
  TWO FORMS (D25):
    (a) THE SHORTCUT (DF13, designed): the step size an input; rows at each chunk's start asked to jump at once where
        two half jumps land, their X1 rolled on the physics, at weight 3. On the toy: 85% of K = 5's motions.
    (b) AN IMPROVED MEAN FLOW: the policy's average velocity over a jump regressed on V = u - (t - r) sg[du/dt], du/dt
        along its own velocity - forward through the physics: the chunk's derivative along t taken by central
        differences of two rollouts (the tangent we lack, bought with physics), the network's own by KM1's tangent
        pass. Never tried through a simulator - new if it holds.
    Both on the toy first (DF0b), then on Geno beside K = 5.
  BAR: coverage at one call 0.8 of K = 5's or more, the 3 m/s push test passed again, a fifth of the physics.
  RISK: the shortcut's jump is the conditional mean where the data is multimodal; the mean flow's differences are
  noisy where contacts switch.

3.4 BET D - THE TRUE PHYSICS AT PLAY TIME, AND LEARNING FROM IT
  CLAIM: with an exact copy of the character at hand, a search over the generator's noise returns from pushes and lies
  that no single call does - and what it finds teaches the policy through its own loss.
  BUILD:
    D1 BEST OF N: N noises a chunk, each chunk rolled on `CharacterApart` (DF7), chosen by the critic's value at the
       chunk's end plus the chunk's own terms (DynaFlow+'s 11.7, "a planner of one step"); N = 1 is today's sampler.
    D2 THE RETURN's PROBE (G6's, v8's B2): the fallen probe's lies and pushed falls at t0 = 0 with home's keypoints,
       at N = 1, 8 and 32.
    D3 SELF-TEACHING: the chosen chunks' rolled states kept as X_1 for the flow's squared term - flow matching on the
       policy's own successes, where v7's planners' labels taught a Gaussian nothing.
  BAR: the return probe at N = 32 at least 15 points above N = 1, and D3's policy keeping half that gain at N = 1.
  RISK: the copies' cost on the device (K x N worlds) - where the skip model would screen (Track J wakes).

3.5 BET E - MANY TIME SCALES
  CLAIM: one policy reaches poses and places seconds ahead from a sparse query - the navigator.
  BUILD:
    E1 THE CONDITION's TIMES AHEAD A LIST (F5, built at [4]): [4, 8, 16, 32] decisions (0.13 to 1.07 s), each time its
       own mask, the far ones dropped more often.
    E2 THE WINDOW's LENGTHS READ: Dec 18's C07 (64 decisions) and C12 (16) against the noise bar; D4's n revised.
    E3 THE ROLLING SAMPLER (DF14): E decisions of a chunk played, the next warm-started - read at the toy's seams.
  BAR: G3 with the far points - a pelvis a second ahead met within twice the dense tracker's G-MPKPE; then Track N.

## 4. The order of the work

4.1 DONE DEC 19 - each piece built with a check that can come out red and a mutation red on its own line; the journal
holds every number. Nothing from T6 on has run past a dry run.
  T1  D22: a tracker's judge in its training fleet's boxes.
  T2  B3, the deviation end (`Recipe.deviation_end`); B2, the chunk learner's critic kept in its run's file and carried
      on (`KeptCritic`); B4, generation judged from many noises (`generation_rollouts`).
  T3  The fourteenth night's recipes and batch, dry-run on its trainer (built from 558ba071).
  T4  A1, every trained clip judged whole (`JudgeSchedule.every_trained_clip`).
  T5  E1, the condition's times ahead a list - each time a mask slot of its own, but the learner fills every slot from
      the window's one draw (a far keypoint is never given alone: E1b below).
  T6  D1, best of N at play (`ActorSettings.candidates`, scored by the fall's loss fraction on the copy); D2, the
      returns' probe generating at best of N (`return_candidates`; `--judge-saved` on a DynaFlow+ run).
  T7  C(a), the shortcut on Geno (`Recipe.shortcut`, `generation_jumps`); C(b), the improved mean flow through the
      physics on the toy - RED in both forms (journal, 12:25).
  T8  B5, the fleet told the training through the chunk learner.
  T9  A5's first lever, Newton's answers kept for the device's walk (`keeps_newton_answers`): on the 5060 the policy
      the same to the bit after 8 rounds, the physics phase 26% shorter. Not pushed (Simon: "No need to push just
      yet").
  T10 D3, self-teaching (`Recipe.self_teaching`).

4.2 TONIGHT, DEC 19 AT 22:00 (D24, DECIDED): as decided - N14-1, D21's four ablations to round 432; N14-2, generation
from the own pose, 3 hours; N14-3, the same with the critic, 3 hours. `zig-out/windows/ninth/run_fourteenth.bat`, its
trainer built from 558ba071 and untouched since; launched by Simon through Explorer on his "go", the lid open; Windows
Update NOT paused, the GPU's power cap unexplained (v8's section 7 checklist).

4.3 DEC 20 MORNING - THE NIGHT READ, IN THIS ORDER (each a few minutes; nothing read past a run that ended early
without saying so):
  R1 THE NIGHT WHOLE: each queue's console for its end - exit, round, minutes - the system log for a sleep or a restart,
     the GPU log. A run cut short is read at the rounds it reached, and said so.
  R2 B1 (N14-1, D21): each run's judgement at round 432 (scripts/geno_judge_table.py; D22's boxes): G1's bar per form -
     every whole clip completed, their normalised return 0.82 or more. The own pose against the tracker at seed 1 (04)
     and seed 2 (03): its distance read against the two seeds' spread. DECIDES D27 (asked then): the form G2 stands on.
  R3 B4 (N14-2): G1 again in the own pose's form at 432 (as R2); generation at every 144th round - the share of the 32
     rollouts that never fell in 10 s, coverage and density per clip, free and with every site; whether the curve still
     rises at 3 hours. A direction for G2, not G2: the probe is not yet G2's (B4b). READ PER CLIP (the review, Dec 19):
     a rollout's fall is SuperMimic's against its clip's reference, from the clip's first frame - a free generation
     that stays up while a clip's reference lies or falls (the get-up's) counts fallen; the get-up's share read apart.
  R4 B2 (N14-3 against N14-2 at equal rounds): tracking (the starts, the wholes) and generation (the rollouts' share) -
     the value tail's first reading; the critic's line (its ends' values against the window's constant) says whether it
     learned anything at all.
  R5 D2 ON THE NIGHT's POLICIES - with a trainer built from the review's fixes (Dec 19 evening; the night's has no
     such mode, and the one of 5cfab4ea refused the critic's run - its file keeps no critic):
         geno_trainer --run=night14_gen/01_generation_own_pose --judge-saved
         geno_trainer --run=night14_critic/02_generation_own_pose_critic --judge-saved
     each the policy alone read (never carried on, never its critic) and its returns' probe played generating at best
     of 1, 8 and 32, nothing written, its round said from the file: the fallen starts' "got up" and "back" shares. Bet
     D's bar: N = 32 fifteen points above N = 1 - and the gap to G6's (back in place within 6 s). About 12 minutes a
     run at {1, 8, 32} (one thread; the review's estimate). CHECKED Dec 19 on a copy of the critic run's dry run -
     its file the night's own binary's, no critic block - best of 1 alone: the policy read, its round (8) said, the
     probe's lines for each clip, every file of the folder the same to the byte.
  Then the day's order and the night's runs are set from R2 to R5 (4.5).

4.4 DEC 20 BY DAY - BUILT AND CHECKED, NO BIG TEST. REVISED Dec 20 after the paper read again whole (Simon: "Study
again dynaflow+ and find all differences between our setup and theirs. Are they all justified? Improve the plan for
today") - every difference and its verdict in `dynaflow_vs_paper.md`. FIRST, IN THIS ORDER:
  P1 G2's PROBE IN THE PAPER's PROTOCOL (its C2 and C3, both WRONG as built): every rollout from ONE standing pose -
     the paper's "1,000 rollouts of 20 s from the same standing pose" - and the coverage against the clips' poses
     POOLED, as the paper pools BONES-SEED; the reference held at that pose (B4b's fall against standing kept). Today's
     starts spread across each clip put its own frames into the generated poses (coverage 0.25 to 0.83 with every
     rollout fallen). The night's G2 line then reads as the paper's numbers do. CHECK: a dry run's G2 line; the
     coverage of rollouts that all fall within a second near zero. DONE Dec 20 (0931a0af): `judgeGenerationRollouts`
     takes the judged clips, starts every rollout at the first's first standing frame, pools the clips' poses;
     `--judge-saved` plays G2's 200. CHECKED: the suite (157, 2 skipped); a dry run's G2 line - 32 rollouts from the
     dance's frame 1, all fallen, coverage 0.000 (B4b's spread starts read 0.25 to 0.83).
  P2 THE DEVIATION END's DOC (its B15, WRONG): the paper's 0.35 m is its judge's base HEIGHT off the reference's, not a
     distance from it - the deviation end stays (measured +0.22 on the own pose at 432), its doc says what it is.
     DONE Dec 20 (0931a0af).
  P3 THE NIGHT's RECIPES (4.5, D28), each dry-run on the trainer built for the night. DONE Dec 20:
     `examples/geno_lab/recipes/fifteenth_night` (README), dry-run on `geno_trainer_n15.exe` - main at b6c5245f, built
     09:28 - each recipe's one change seen in the trainer's list of settings away from the foundation.
  D30a THE POLICY's OBJECTIVE A LAMBDA-RETURN (D30 decided Dec 20: "a"), built after the day's publish, each piece
     with its check:
     1 THE WEIGHTS (`gradient.lambdaPieceWeights`, beside `pieceValueTargets` - the CPU's window alone for now; the
       device's `window_survival` keeps `rbt.pieceWeightsOver` until it walks it too): with a_k = prod_(i<k) gamma
       lambda (1 - d_i), decision k's tracking weight a_k; the value after it, V_(k+1), a_k gamma (1 - d_k) (1 -
       lambda), and the piece's end value a_(N-1) gamma (1 - d_(N-1)); its termination weight -a_k gamma ((1 - lambda)
       V_(k+1) + lambda G_(k+1)), -a_(N-1) gamma V_N at the last. CHECK, worked by hand on the critic targets' piece
       (tracking 1, 2, 3; terminations 0.1, 0.5, 0.2; gamma 0.9; lambda 0.5; values after 20, 30; end 40): tracking
       weights 1, 0.405, 0.091125; value weights 0.405, 0.091125, end 0.06561; termination weights -16.15725, -11.26305,
       -3.2805; sum T w + sum V w = G_0 = 15.541525, `pieceValueTargets`' own.
     2 THE VALUES ON THE WAY (the learner's acting): at each decision's start, the characters forward-current, the
       critic's value and input gradient taken to the joints - the end's pass (`criticEndValues`) made a function of
       where it writes, run at every decision where `policy_lambda` < 1; kept a row a decision in the window.
     3 THE WALK (`Window.backwardPiece`): at `policy_lambda` < 1, the lambda weights, and at each decision's end the
       value after it at its weight, its gradient joining the end cotangents; at 1, today's code, untouched.
     4 EACH DECISION ITS OWN RETURN: a row's choice gradient divided by (gamma lambda)^j, j its place in its piece - the
       horizon's decay taken out, its survival kept (divided by survival too, a decision just before a likely fall
       would be blown up). Undivided at lambda 1, as today.
     5 THE CRITIC's EXPLAINED VARIANCE in its line each round: 1 less its fit's first loss over its targets' variance.
     6 THE SWITCH: `Recipe.policy_lambda` (1, today's), to the learner and `gradient.Options`; refused below 1 without
       the critic.
     CHECKS: 1's numbers; at lambda 1 the night's control dry-run equal to its `dry_run_day` in every column but the
     minutes (the switch's off path to the bit, end to end); a small window's choice gradient against a finite
     difference of G_0 with V re-read at the moved states; each mutation red on its own test; a dry run at 0.95.
     DONE Dec 20 (Simon: "go ahead with D30a"). CHECKED: 1's numbers by hand, and `pieceWeightsOver`'s at lambda 1;
     the walk against central differences of G_0 on DF4's chunk with a known value standing in for the critic
     (V = sum_i w_i qvel_i^2 / 2, another gradient at every state): 0.010025 against 0.010035, 0.005056 against
     0.005047; the division to the bit; six mutations red on their own tests - one at first green (a linear V, the same
     gradient at every state, cannot tell whose start the walk reads: the test's V made quadratic); the full suites of
     every file touched, 608 of 634 (26 report-only skips); the night's control dry-run on the new build equal to its
     `dry_run_day` in every column but the minutes; a dry run at 0.95 with the critic: 7 of its 8 rounds walked the
     lambda-return (the first's critic fresh), the critic's explained variance -0.65 (a fresh constant), then 0.04,
     0.40, 0.65, 0.71, 0.73, 0.61, 0.71; the recipe without the critic refused by name. ITS COST at full scale (Simon:
     "Yes, run the D30a cost measurement"; tonight's control recipe, the critic on, 3 training minutes each): 8.3
     rounds a minute at lambda 1, 6.5 at 0.95 - a round 1.29 times as long, 2.1 s more than the critic's 7.2; without
     the critic 2.5 s (N14-2's 23.6 a minute). The extra is the road from V's gradient to the joints, 33 x 256
     characters a round on one thread; the critic's own fit, 5 passes of 4 minibatches on the host, is most of the 4.7
     s the critic costs. Its explained variance at full scale 0.75 to 0.80 from round 5 on, at either lambda. THE
     ROAD THREADED (Simon: "Yes, thread the per-character work"): the critic's road to the joints split among the
     fleet's physics tasks (`Learner.valuesToJoints`, a `CriticRoadTask` each), the lambda dry run on 14 threads equal
     to the one loop's in every column but the minutes and in every critic line - and NO MEASURABLE GAIN: 20 rounds in
     3.1 training minutes again. The guess that the road was the cost was wrong: it is at most ~0.4 s a round (the
     reading's resolution), so most of the 2.1 s is the critic's own network passes, 33 a round on the host, about
     50 ms each. The levers left, measured first when they matter: values at each chunk's start only (11 passes a
     round, the weights already take a lambda a step), the passes batched, or the critic on the device.
  G2V GENERATION WATCHED (Simon, Dec 20: "Yes, start with the G2 rollouts as clips and BVH"). DONE Dec 20: G2's
     probe keeps each play's first rollouts (`G2Probe.kept_rollouts`, 4: `GenerationRollouts.kept`, the model's
     positions from the standing start to the fall), and the trainer writes each as a clip of Geno's robot
     (`g2_<play>_NN.zclip`, which the pages play) and as a capture on the takes' skeleton, the copy turned around
     (`g2_<play>_NN.bvh`; `G2Captures`, `writeG2Captures`) - into the run's folder at every judgement, and for
     `--judge-saved` into the folder `--g2-captures` names (else it still writes nothing). CHECKED: a dry run writes
     its 24 files, each clip's frames, frame time and coordinates its BVH's (35 of Geno's joints), the root standing at
     0.848 m before the untrained policy's fall; the DynaFlow+ suite. FIRST LOOK (N14-2's last policy, the own pose,
     `zig-out/windows/ninth/g2_view/n14_2_own_pose`): every kept rollout stands and moves for 1.8 to 8.2 s - the root
     at 0.79 to 0.86 m, 0.6 to 1.7 m travelled - before it falls; it does not topple from the start.
  THEN, AS BEFORE (D2b and D1b after the rest - best of N gave nothing on policies that do not stand, R5):
  F   THE REVIEW's FIXES (the deep review of Dec 19, journal). DONE Dec 19, each checked (journal): D22 whole (the
      learner's own actor and its student judged in the training boxes); `--judge-saved` writes nothing (SuperTrack:
      its lists on the console alone, no stop file cleared) and reads a DynaFlow+ policy alone (no carry-on, no
      critic; its file's round said; trackers refused); B5's pushes fed by the episodes that lost the reference, not
      every end (the round line: ended, lost, fell); the lab's returns table keeps the generating lines (best of N)
      out of the tracker's rows; refusals - own targets under `.kernels`, `generation_jumps` off the ladder, more
      than 8 levels, `every_trained_clip` outside SuperTrack, `keeps_newton_answers` outside the device's walk; the
      critic's own error for another shape; the noise counters wrap; best of N on common random numbers (candidate 0
      a single candidate's: N against 1 read on the same draws); the round's terms without the chunks aimed at their
      own targets; the restore's two guards; the device's kept walk against its solving walk, to the bit; five docs.
      LEFT, IN THIS ORDER, each with its check:
      F1 DONE Dec 19: B3 AS A TERMINATION, behind a recipe switch (`Recipe.deviation_terminates`, with
         `deviation_end` alone): the learner flags each end lost with the character up (`Window.keepDeviationEnds`),
         and one function values every piece's end (`Window.pieceEndValue`) for the walk and the critic alike - 0 at a
         flagged end, the constant at a cut. CHECKED: the N4a window's targets, survival counted, the flagged piece's
         last target lower by the constant at its discount and survival, no other row moved; a learner's round with a
         millimetre's deviation end - 12 ends lost, none fell, 12 rows flagged, none without the switch; the B3 test
         asserting the end lost and not fallen; the recipe refused without a deviation end. Tonight's runs keep
         today's rule (the switch is off): their A/B stands.
      F2 DONE Dec 19: THE CRITIC LEAVES OUT THE OWN TARGETS' ROWS (`Learner.ownTargetRowsLeftOut`: their targets
         not a number, which the fit passes over). CHECKED: every character jumping, the fit takes no row of the
         window. F2b DONE Dec 19 (evening) - AIMED, NOT LEFT OUT: X1* is exactly a A + b B of the two halves' X1-hats
         (X_t's part cancels; a + b = 1, `learner.ShortcutWeights`), so a jump's world positions term aims at a posA +
         b posB of the halves' rolled bodies, a self-taught chunk's at its best's roll (`ChunkTerms.aimAtOwnTarget`;
         the samplers keep each roll's bodies, `ChunkSampler.rolled_positions`): l's form is the reference chunks',
         its target the own. The round reads the own targets' l in its parts (`RoundMeasures.jump_parts`,
         `.self_taught_parts`; the shortcut's and self-teaching's lines say them). CHECKED: X1* against a A + b B within
         2.6e-7, the positions to the bit by hand; the aim against a hand-made gap (|delta|^2 = 0.0169 at a decision,
         4 |delta|^2 at the next; a chunk begun again aims at the reference); the learner's X1* root in the world on
         the aimed root; the best's positions to the bit; the parts by hand. FIRST READING (an untrained policy, one
         window): world positions 0.1% of the own targets' l, the squared term 83%, the rate 17% - N15's lines say it
         trained.
      F3 DONE Dec 19: `from_window` FOR THE SHORTCUT AND SELF-TEACHING - no jump or self-taught chunk before that
         window: N15's runs start from scratch (Dec 6's rule) and teach them once the policy tracks. CHECKED:
         `isJumping` and `isTeaching` false before it, the same draws after it.
      F4 DONE Dec 19: D2 AT THE RUN's LAST JUDGEMENT ONLY, and in `--judge-saved` - one function for both
         (`probeGeneratingReturns`); the actor's characters over threads later.
      F5 DONE Dec 19: A JUDGEMENT's FILES IN ORDER - the policy's file saved last (`saveChunkPolicyFile`), and every
         log read back through the carried round (`lab.appendRowsThrough`: recovery.csv, returns.csv,
         generation.csv; judge.csv's own filter as before): a stop inside a judgement makes it again, nothing lost or
         twice. CHECKED: a log of four rounds carried on from the third.
      F6 SMALL, DONE Dec 19 but the first: the lab's best-of table, a row for each N (LEFT: today the generating
         lines are kept out of the tracker's rows and read by their label). DONE: `--judge-saved --policy` says the
         file is judged, no fingerprint of the learner's weights it does not judge; the restore's row-count guard
         fired on the twin by a hand-made mismatch; `--policy`'s refusals named for `--policy`; four docs an insertion
         of Dec 6 (7f0fd8dfa) had swallowed into their neighbours' put back - `Task`'s, `DriveScratch`'s,
         `GenoRunTask`'s, `WholeReturn`'s. READ, NOTHING TO DO: a pose command's range of zero half width - every
         box is widened by `rotation_box_margin` (10 degrees a side), which no recipe sets; a guard where one does.
  B4b G2's PROBE MADE G2's: from standing frames only (the reference's head above `ReturnProbe.standing_share` of its
      highest - not the get-up's first frame, which lies), watched 20 s, 200 rollouts over the clips, the one-step
      sampler's coverage beside K = 5's (G2: at least twice it), and the 3 m/s push at 4 s (G2: 80% stay up). THE FALL
      ABSOLUTE: a free generation follows no clip, so its fall is judged against standing (the root's height and lean
      against a standing frame's), never against the clip's reference as today's rollouts are. CHECK: a dry run says
      each of G2's three numbers in G2's words. BUILT Dec 19 (evening): THE REFERENCE HELD (`Fleet.Options.
      reference_held`: each episode's playhead at speed 0 at its start frame - no clip's end comes, and SuperMimic's
      fall is judged against the standing frame it began from, the fall absolute; refused beside the servo's
      feedforward, a drawn speed, skips or blends; a held judge keeps its caller's cap); starts where the reference
      stands (`track.standingStarts`: 0.8 of the highest head, a decision before the clip's end); G2's plays
      (`Run.judgeGenerationRollouts`, `RolloutPlay`): five Euler steps watched 20 s, one step (coverage's measure),
      five steps each pushed 3 m/s at 4 s in a direction of its own and watched 8 s - no deviation end; a line a play
      and G2's three numbers over the clips (`G2Reading`). 200 rollouts: `generation_rollouts = 50` over four clips.
  D2b THE PUSHED FALLS AT BEST OF N (G6's second half): the recovery probe played generating at best of N beside the
      returns' probe; `--judge-saved` says both.
  D1b THE CRITIC IN THE SCORE (D1's design whole): where the run's file keeps a critic (B2), the actor's score adds its
      value at the chunk's end on the copy. CHECK: the score against one made by hand.
  E1b A MASK A TIME AHEAD: each time ahead its own draw, the far ones dropped more often (G3's sparse queries need a far
      point given alone). CHECK: the masks' shares per time over many windows.
  A5b THE ANSWERS KEPT SMALLER (the device review, Dec 19). FIRST THE EXACT SHRINK: no joint forces kept (no kernel
      of the walk reads `constraint_joint_forces`); no row forces kept - the restore makes each row's force as
      `newtonRowForces` does (active: minus its weight times its residual; else 0), the same bits on both sides; the
      warm start's step record sized to nothing when kept (the kept walk overwrites it at once); the weights kept (1/R
      in another shader need not round the same). 22,144 floats a world less; whether 256 worlds fit 2^25 again,
      measured. THEN, ONLY IF STILL NEEDED, COMPACTION with a budget and a fallback: each step's own rows at a running
      offset a world (not the capacity's: most of the 47,232 floats are empty rows); a step that does not fit marked
      not kept and solved again (`newton_solve` left in the kept program, a fourth start case). CHECK: the twin's
      window to the bit (tracker, pose); the device's kept walk against its solving walk to the bit; the 5060's 8
      rounds, the same fingerprint.
  A5c THE WALK's COSTLIEST KERNELS A WORKGROUP A WORLD, measured first (the device's timestamps per kernel of the walk;
      by reading, `newton_backward`'s Hessian and Cholesky, `inverse_dynamics_backward`, `contact_rows_backward`).
      CHECK as A5b. BAR: the walk at half a forward or less.
  E8  THE LAYOUT's CHECK COUNTS THE RECORD: `--layout` sizes the simulator with its window's record and kept answers
      (today it sizes one without them - 3.47 million of 33.5 where the kept run needed more): a run refused by day,
      not at its start.

4.5 THE NIGHT OF DEC 20 - DECIDED (D28, Dec 20: "Yes, run the ladder tonight"), after R1 to R5 and the paper:
  EVERY RUN FROM SCRATCH (Simon, Dec 6: "we will always try to start the night from scratch"), in D27's form - the pose
  from the ranges' middle with the deviation end - each judged as tonight's, with G2's probe in the paper's protocol
  (P1). GENERATION DID NOT STAND (R3, R5), so the night asks why, the cheapest suspects of `dynaflow_vs_paper.md` one
  at a time, each against the one before at equal rounds:
  N15-0 D27's SIDE CHECK: D21's own pose with the deviation end (0.5) and the decision filter off (`filter = 1`), 432
        rounds, about 20 minutes - against N14-2's 0.525 at 432 (the filter's cost on the own pose). READ Dec 21:
        mixed - the dance closer (bodies 10 cm against 20), the get-up and the run worse; not the filter's cost.
  N15-1 THE FORM's CONTROL: N14-2's recipe commanded from the ranges' middle (`command = .pose`), 3 hours - the form's
        first reading with the deviation end, against N14-2 (the own pose) at equal rounds. READ Dec 21: THE BEST
        GENERATION YET - G2's line (32 from standing, free, 5 steps) 5 to 13 never fell in 20 s from round 1584, 11 of
        32 at the last (4245), coverage to 0.156 (N14-2: 0 of 200); every clip tracked whole (0.960, 0.907, 0.992,
        0.988).
  N15-2 THE FILTER OFF (B2, SUSPECT): N15-1 with `filter = 1`, 3 hours. BAR: N15-1's tracking on the starts at equal
        rounds or better; the rollouts' share that stands in 20 s above N15-1's. READ Dec 21 (stopped at 07:00, round
        1935): BAR MISSED - 0 to 1 of 32 where N15-1 had 4 to 7 at the same rounds, half its coverage. B2 ANSWERED:
        the decision filter stays.
  N15-3 THE PAPER's FLOW TIMES (B8, SUSPECT): N15-2 with t ~ U(0, 1) (no tracking share), 3 hours. BAR: the G2 line's
        share that stands above N15-2's, G1's tracking no more than N15-1's spread below it. SWAPPED Dec 20 (Simon: "(a)
        Swap it in") for 4.8's GU2 - the control's form on the get-ups alone (the get-up clip and the get-up database,
        mirrored), judged by GU1 (`recipes/fifteenth_night/getup/03_getup_database.zon`); the flow times move to Dec
        21's night, their recipe dry-run and kept. READ Dec 21: GET-UPS FROM NOISE - from the lying frame 1 to 5 of
        32 stood from round 2736 (16% at best, 2 at the last), 1.5 to 4.7 m apart; the final policy from the limp falls
        7 of 32 (22%); they rise and sink back; the get-up tracked whole (0.905); from standing 0 of 200.
  About 9.5 hours with the judging; launched on Simon's word, when every branch is in sync and pushed (Dec 19).
  POSTPONED until generation stands (they build on it): the shortcut (was N15-1, its bar a jump's coverage beside K =
  5's), self-teaching (was N15-2, its bar set against R5's best of N, which gained nothing), the device teacher (was
  N15-3; independent of generation - a night of its own, or beside on the portable build).

4.6 THIS WEEK, IN ORDER: THE PAPER's TWO LARGER SUSPECTS, each behind a switch and asked first (D30, D31): which chunks
learn - the paper trains a rollout's first chunk alone, the later ones detached, so every trained chunk sees four chunks
and the value ahead (`dynaflow_vs_paper.md` B4, B5) - and the policy's objective, the paper's lambda-return with the
value at every step where ours values the window's end alone (B6, B7; D30 studied Dec 20: the survival form and the cost
form are one objective, our critic learned, the value's place is what differs); then B6 (DF9's night: G2 to G4 on the
data ladder, its ablations) once generation stands; A7 (D26, LAFAN1 whole - Q7's 39 takes first) with A1 judging every
trained clip; A2 (a held take); A3 (N4a's critic hour); A4 (D16's long run under pushes); E2 (the windows' lengths, C07
and C12, against the noise bar); G3 with E1's far keypoints (E1b); G6 - D2 and D2b - against N4a's tracker shown the
rule's rise.

4.8 THE FOCUS - GET-UPS FROM NOISE, IN PHYSICS (Simon, Dec 20, relayed by the PM: "A first, then B" and "Maybe we
could also focus one run on only the getup and getdown take? We really need to get a dynaflow+ setup proving that we
can generate a variety of getups from noise, in physics. I think we should really focus the efforts."). THE AIM: from a
lying body, a DynaFlow+ policy given only noise gets up - each noise its own way - in Geno's own physics.
  WHAT STANDS (Dec 20): DynaFlow+ trains on the get-up clip alone (`task.motion = .getup`: LAFAN1's fallandgetup2, 18 s,
  and its mirror - until Dec 20's fix the trainer gave that motion the dance) and on the get-up database beside it
  (`task.getup_database`, tracked: four fallAndGetUp takes and their mirrors, 20.8 min) - both dry-run on the day's
  trainer; G2V writes rollouts to watch. G2's probe starts from standing - it reads no get-up.
  GU1 THE GET-UP PROBE - BUILT Dec 20 (`Run.judgeGetUps`, `GetUpProbe`, `Recipe.getup_rollouts`; the trainer's
     `sayGetUps`, first in `--judge-saved`): starts from the clips' LYING frames (the head under a third of its standing
     height), N noises at once, free (no site), t0 = 0 in five Euler steps; no episode ended by a fall or the deviation
     end - each watched whole, 20 s (the paper's, as G2's; 10 s as first written); read: how many STAND (the head at 0.8
     of its standing height for a second), how soon, and THE VARIETY - the stood rollouts' root paths and poses apart,
     their poses' coverage of the takes' get-up poses; the kept rollouts written to be watched (G2V). As built: the
     median lying frame of the first judged clip that lies (the get-up's frame 411); the variety the mean distance
     between the stood ones' roots where each stood; its captures `g2_getup_NN`. CHECKED: the dry runs (32 rollouts from
     frame 411; the untrained policy 0 of 32 stood); the night's gate (4.5). FOUND ON THE WAY: `task.motion = .getup`
     trained on the dance, labelled the get-up - fixed (`GenoMotion.clipPlaces`, its test). FIXED Dec 20, 16:30:
     `track.Judging` gives every judged fleet the judge's task, whose episodes end at SuperMimic's fall against the held
     reference - a rising body was ended as fallen, so no stand could be counted; the probe now puts the judged fleet's
     own limits past reach. And a stand is held on the floor (some body's lowest point within 5 cm): an untrained policy
     flung limp-fallen bodies 2 m up, and their heads counted.
  GU2 THE RUN: DynaFlow+ in the ladder's control form on the get-ups - the clip alone, or the database beside it -
     judged by GU1 at every judgement.
  GU3 THEN: the get-ups from physics falls (limp falls, `geno.limpFall`: lies the takes never hold) - BUILT Dec 20
     (`Run.judgeGetUpsFromFalls`, `limpFallsClip`, `Recipe.getup_fall_rollouts`; in `--judge-saved` always, and in
     tonight's get-up run): 32 falls off the first judged clip's standing frames, seeded, four frames a fall (its last
     two, its last twice more - the held reference still); its test reads every start lying, by forward kinematics,
     and goes red where the falls are taken away. Then D30a's lambda-return on it; best of N's return (bet D) on a
     policy that already gets up.

4.9 THE POLICY IN A PAGE, ON THE PHONE (Simon, Dec 21: "On phone how can i test push reactions", then "Yes, write the
plan for that page. Integrate it in the current plan at the best place") - DF10 (dynaflow_plan.md 5.10, THE LAB AND
THE PAGE) made concrete for the phone. THE AIM: on Simon's phone, a night's DynaFlow+ policy on Geno - tracking a clip,
generating free from noise, getting up from lying or from a limp fall - and PUSHED: by hand (the lab's spring, as now)
and by a button (the trainer's push: a speed in a direction).
  WHAT STANDS (Dec 21): geno_lab runs Geno's physics in a page, on one `track.Fleet`, with a hand that pulls a body
  (`rbt.Pull`); it plays tracker policies only (`robot_lab.PolicyShow`), and in the browser it has no run to load (no
  files by path). The chunk policy ACTS ON THE HOST, from its slow average (`ChunkPolicy`, 5.6): two tanh layers of 512
  and a head, 1.26 M multiply-adds a pass (1,257,185 weights); a chunk every three decisions at 30 decisions a second,
  tracking in one pass, generating in five with four look-aheads through the physics between them. A night's
  `chunk_policy.znet` (10 MB) holds its training state besides; acting reads the slow average, the block rule's
  normaliser, the layout, the boxes and the command form - 5.0 MB in f32 (measured Dec 21: 5,033,186 bytes; the
  3 MB first written here was a miscount). The kit's CPU twin already runs in pages (zimrnum_fit, zimrnum_flow,
  motion_matching: `job_kernels`), but acting needs no kit.
  OPTIONS WEIGHED, the ones set aside too: the native lab alone (DynaFlow+ in geno_lab on the laptop - no phone); the
  pushed rollouts' captures watched in a page (the trainer writes `g2_5_steps_pushed_NN.bvh` - watched, not pushed);
  the policy run on the phone's GPU (WebGPU - a readback a chunk, for a network the CPU carries); a smaller policy
  trained for the page (only if PH0 says the CPU cannot).
  PH0 THE SPEED FIRST: the actor's chunk on the host - natively, in Node on the laptop, then in a page on Simon's phone
      (a line in the panel: milliseconds a chunk, a physics second) - before anything else is built. BAR: a chunk and
      its decisions' physics under 8 ms on the phone, or P4 moves the chunk to a worker or the policy shrinks.
  PH1 A POLICY TO PLAY: a player's file - the slow average alone, with the rule, the layout, the boxes, the command
      form and the few recipe numbers the actor reads (decide_every, the filter) - written from a run's
      `chunk_policy.znet` by the trainer (`--judge-saved` beside the judging, or a flag of its own), read with no pipe.
      CHECK: the same chunk from the player's file as from the trainer's actor, for the same state and noise - to the
      bit in f32 (DF10's check).
  PH2 THE ACTOR IN THE PAGE: `ChunkActor` on the page's one-character fleet, its policy the player's file - acting
      apart from training (a small split of `ChunkPolicy`: the weights' host forward without the training pipe). CHECK:
      natively, the page's actor and the judge's play the same first second from one start.
  PH3 THE MODES (DF10's, phone first): TRACK a clip (sites given, the reference shown beside); FREE (no site; "new
      noise"); GET UP (from the clip's lying frame or a limp fall, the probe's starts); PUSH by hand (the lab's pull)
      and
      by a button - a shove of 1 to 3 m/s (a slider), toward the camera's view or at random (the trainer's push); RESET.
      Two policies to choose: the control (N15-1, the best generation) and the get-up (N15-3).
  PH4 ON THE PHONE: the panel sized to the viewport (`ui.Ui.scaleToViewport`), touch for the camera and the hand, the
      frame's budget (a chunk is one unit of work, never more in a frame; physics stepped through an accumulator).
  PH5 PUBLISHED: in the gallery with its policies (P2), and Simon's look on his phone - pushing.
  LATER, DF10's rest: handles on the six sites (drag a hand, the pelvis - the teleoperation's analogue); K and t0 as
  sliders; the native lab playing any run's policy from its list.
  AGREED Dec 21 (Simon: "Proceed", P1 to P3 decided and P4 left to PH0's numbers): built from PH0 on.
  THE DECISIONS:
  P1 WHERE - DECIDED Dec 21 (Simon: "Put it in the training lab page"): (a) geno_lab gains the modes - DF10 as
     written, one page, its hand, camera and Geno already there; not (b), a new small page for the phone.
  P2 HOW A POLICY REACHES THE PAGE - DECIDED Dec 21 (Simon: "A"): (a) inside the page, through the asset table (a kind
     for policies, its files kept in the tree as the baked clips are; 5.0 MB each in f32 - measured Dec 21, the
     3 MB first written was a miscount: the page grows by that, 2.4 MB to about 12.5 MB with two) - offline and in the
     single-file page too; not (b), fetched from beside the page, nor (c), picked on the phone from a file.
  P3 F32 OR F16 - DECIDED Dec 21 (Simon: "f32 as trained"): (a) f32 as trained, bit for bit the judge's; not (b),
     f16 at half the size (2.5 MB a policy; the file's bfloat16 is one flag away, `NetworkFile.encodeAs`).
  P4 THE CHUNK's THREAD, by PH0's numbers: (a) the main thread when a chunk fits the frame - no lag (PREFERRED); (b) a
     worker (`jobs.zig`), the chunk a frame late. NATIVE NUMBERS (Dec 21): tracking's chunk 0.19 ms, generating's
     4.3 ms - its four look-aheads step the physics 24 times. Tracking fits (a) on any phone three to fifteen times
     slower; generating (FREE, GET UP) does not, below about two times: the phone's own number decides, from the
     panel's line - (a) if it fits, else (b), or the generating chunk's steps spread over frames.

4.10 THE SIXTEENTH NIGHT - PROPOSED Dec 21 (Simon: "Continue with the plan. Find ways to improve the result").
  THE TWO LEVERS DEC 21 FOUND, each a change of the fifteenth night's control (N15-1), read beside it at equal rounds:
  PUSHES - N15-1 never trained with one: tracking, the page's shove probe keeps it standing 1 time of 8 at 1 m/s and
  never above (the morning's "it takes them" was the browser tool's click, which never fired the push); generating
  free, G2's pushed line is 0 to 1 of 32 (G2 asks 80%). The twelfth night's gradient tracker learned them from these
  very pushes (fell 5 of 132 at 1 m/s by its third hour, 79 unpushed - the journal, Dec 21).
  GET-UPS - N15-1, judged Dec 21, rises from 22 of 32 limp falls (69%) and 29 of 32 from lying,
  with the minute's one get-up take; the dedicated get-up run (N15-3) rose from 7, on a fall's leash under half the
  control's (its clips' median root a lying one; `track.MetresFrom` built to measure it from the standing frames).
  N16-1 THE PUSHED CONTROL: N15-1 with the foundation's pushes (B5: 0.5 a second, 0.5 to 5 m/s, open over 1.5 h).
  N16-2 PUSH, FALL AND RISE (Simon, Dec 21, the goal: "get up smoothly and reliably after getting shoved on the
      ground, and have him stumble realistically and keep standing when pushed just a bit"): N15-1 with the pushes, the
      trackers' RETURN LANE on DynaFlow+ for the first time (6 s lived on after a loss, a return after half a second
      tracking again, a quarter of the episodes begun lying under a standing reference - nothing in it moves the
      reference inside a chunk: a return only counts, a fallen or drifted start places it at the start), and the
      get-up database beside the minute with the standing leash.
  N16-3 THE MINUTE AND THE GET-UPS: N15-1 with the database and the standing leash alone.
  ORDER: 1, 2, 3, until 07:00 (3 hours of training each; the third cut by the deadline). Recipes, launcher and README:
  examples/geno_lab/recipes/sixteenth_night; queues zig-out/windows/ninth/night16_*; trainer geno_trainer_n16.exe (the
  tree at 4ee9c4e1); every recipe dry-run on it Dec 21 (exit 0; pushes at the foundation's in 1 and 2, off in 3; the
  standing leash in 2 and 3). Every run with THE RECOVERY PROBE on (while tracking: 0.5, 1, 1.5 and 2 m/s, four
  directions each - how many recover their tracking): the "pushed just a bit" read run beside run. THE BARS (the
  recipes' heads): readings - the recovery probe, G2's pushed line, the get-ups from limp falls and from lying, G2's
  5-step line and the tracking, each beside N15-1's.
  N1 ANSWERED Dec 21, 16:25, by another goal: ONE run for one policy (4.11). These three never ran; their recipes stay.

4.11 THE SIXTEENTH NIGHT, AS SIMON SET IT (Dec 21: "The goal now is to train tonight one very powerfull dynaflow+ model
  that can both get up from falls, resist perturbations, dance randomly when we toggle a checkbox, and walk in a desired
  direction when we use wasd or left stick on a controler. Look at the plan. What is missing to achieve that? Do we have
  all on gpu with nablaengine? Do we have all the pieces ready? We still have 5 hours before we launch this run. Make it
  count").
  WHAT WAS MISSING:
    TO BE TOLD ANYTHING. The condition was six sites 0.13 s ahead: no way to say "go there" or "dance". BUILT: THE ORDER
      (`dynaflow.Order`, 17 numbers after the sites) - a STYLE (dance, travel, rise, floor) and the PATH of the next
      second (where the root is and which way it faces a third, two thirds and one second on, motion matching's three
      times). In training each frame's own, read off its clip's future (`referenceOrder`: hindsight, no reward), the
      style given 80% of the time, the path half of it, no site at all in half the windows. At play a user's: a
      checkbox's style, a stick's path from where he stands (`dynaflow.Steering`). Down, his order is to rise, whatever
      the user asks. Track N's navigator, a second ahead instead of several.
    THE DATA. The minute holds 11 s of walking: BUILT nothing, listed: walk1, run1, run2 (LAFAN1; turns, 0.2 to
      4 m/s), walk2's stops and starts, ten seconds of standing still, dance2 subjects 3 and 5 (never on the floor),
      three fall-and-get-up takes - thirteen takes, 35 minutes with their mirrors (the day's test had 63, each visited
      too seldom), each frame's style from its take's name or its head's height (`floorStylesInto`).
    GET-UPS FROM REAL FALLS. BUILT: a fifth of the episodes begun on one of 256 bodies fallen limp in Geno's own
      physics, its reference the takes' get-up nearest its pose, placed on it (`fallenPoses`, `track.FallenPose`).
    PUSHES THAT OPEN. Their top never left 0.6 m/s in the day's runs: the brake counted every reference lost against
      them, and he loses his every 2 s on his feet. BUILT: it counts falls alone (`Recipe.brake_counts_falls`).
    SHOVES THAT TEACH. Episodes end half a metre off the reference, so a push past 1.5 m/s ended the lesson. BUILT: THE
      REFERENCE TAKES THE PUSH TOO (`Fleet.slideWithPush`): it slides as far as a body absorbing it over 0.35 s would.
      TRIED FIRST, AND WORSE, 160 rounds each: the reference brought under him wherever he went (T a decision DOWN from
      2.3 to 1.8 - he stood anyhow), or for a second after each push (flat at 2.5); the control's rule 2.98, the slide
      3.00.
    TO BE LEFT TO HIMSELF. In training every episode began on a clip's frame. BUILT: EPISODES CARRIED ON
      (`track.CarryOn`): begun on the body another episode was left with, under the clip's moment nearest to it.
    TO ACT AS AT PLAY. A window's row looks once at the reference's own chunk under the noise; a player's character
      starts from noise alone and looks again and again at his OWN guess - a loop no window closed. BUILT: REHEARSAL
      (`learner.Rehearsal`): a share of the characters act through the player's own sampler, told what a player tells -
      no site, `rise` down, a path only to travel - some in one look from a quarter of the noise, some in five; scored
      against the reference and walked back as every other. The get-ups and the steering are judged, and the page
      plays, in one look (`Recipe.play_steps`).
    A JUDGE FOR EACH. G2's rollouts ordered to dance; the get-ups ordered to rise; and STEERING (`Run.judgeSteering`):
      from noise, round four turns and a stop at a walk and at a run - falls, the speed along the way sent and across
      it, how far from it he faces.
  ON THE GPU? NO - said plainly. The exact gradient runs on the 5060 for N4a's tracker alone (C1 to C3d, to the bit),
    at the CPU's own pace; DynaFlow+'s learner walks back only the CPU's fleet (the recipe refuses `.device`), and the
    GPU trains its network. What was gained instead, on the CPU, every number the same (the fifteenth night's control's
    dry run equal to the last digit):
        a round of N15-1's recipe     rows     policy    physics    walk back    regression    in all
        this morning                  399 ms   222 ms    764 ms     970 ms       ~200 ms       2.5 s
        a reference evaluated without its dynamics, rows and forward on the fleet's threads, characters shared out as
        threads finish them, a trainer in ReleaseFast (`-Dtrainer-fast`)
                                      18 ms    47 ms     416 ms     568 ms       214 ms        1.26 s
    G5 (DynaFlow+ on the device) stays the plan's, after A5's workgroup a world.
  THE RECIPE: `recipes/sixteenth_night/one_policy/01_one_policy.zon`, its bars in its head; launcher
    `run_sixteenth.bat`, queue `night16_one`, about 9.5 hours to 07:00.
    STARTED Dec 21, 23:15, for 7.75 hours, after a 45-minute trial, with three more stretches of walks and runs (the
    journal, 23:05 to 23:15).
  THE PAGE (geno_lab, `ChunkMode.steer`): W A S D or a left stick or a thumb, a "dance" box, a push, and how he plays on
    his feet - how much of the noise (`ActorSettings.noise_share`: less is steadier) and how many looks; down, five
    looks from all of it (`lab.ChunkShow.Wish`) - the morning's, with the night's policy.

4.7 PARKED: C(b), the improved mean flow through the physics (RED on the toy, Dec 19; its untried fixes in the journal:
MeanFlow's adaptive weight, weight 1, the small jumps first, rows with no derivative); the skip world model (section
1's wake conditions).

## 5. v8's tracks, placed under the bets

  TRACK DF (DynaFlow+)    the spine of bets B, C (DF13), D (DF7's sampler) and E (F5, DF14).
  TRACK ∇ (the gradient)  bet A: N3 to N5 are A5 and A6; D16 is A4; the critic is A3.
  TRACK S (the student)   behind G2, as v8 placed it: wakes if one network cannot hold both regimes.
  TRACKS K AND H          behind G6 (D18); K's improved mean flow lends bet C(b) its tangent pass and objective.
  TRACK W (the helper)    PARKED: its planners stay the foundation's control; bet D is planning's citizen now.
  TRACK J (the skip model) PARKED, its wake conditions in section 1.
  TRACK A (the tracker's own levers)  the control and DynaFlow+'s D2 fallback, as v8 placed it.
  TRACK N (the navigator) behind G3, on bet E.
  TRACK E (the machinery) on the path: A1, E7's judge alone (`--judge-saved`, built Dec 19), E6.
  TRACK C (the code's health)  small steps between pieces, as v8 listed them.
  OTHER PLANS (`zimrnum_flow_plan.md`, the test plan): as v8 placed them, each resumes when Simon names it.

## 6. Decisions

6.1 IN FORCE. v8's D14 to D21 (`archive/robotgpu_plan_v8.md` section 6.2) - D21 built Dec 19 as
`track.CommandForm.own_pose`; DynaFlow+'s D1 to D13; ∇Mimic's D1 to D6; v7's, as v8 kept them.

6.2 OPEN - ASKED ONE AT A TIME, RECOMMENDATION FIRST.
  D22 HOW A TRACKER IS JUDGED - DECIDED (Simon, Dec 19: "A"): (a), IN THE TRAINING FLEET's BOXES, as DynaFlow+'s pose
    commands already are (12.6's 2a) - the policy judged with the servo it trained with; the old judgements read again
    (`--judge-saved`) only where a comparison needs them. A judge fleet is built on its one clip, so a tracker's
    targets were clamped into that clip's own boxes, where training clamps into its fleet's, measured over every clip
    it trains on: on the minute alone the two differ little; on the takes the get-up's 9 of 18 falls became 0. Not
    chosen: trained in each clip's own boxes (a generator plays no clip; the device holds one set a world); both read.
  D23 THE BETS' ORDER - DECIDED (Simon, Dec 19: "DynaFlow+ generation leads, as you recommend"): (a). B leads - the
    pose path, then generation and the critic: the proof of the plan and the largest unknown; A's measure (A1) and
    speed (A5) beside it by day; C after G2's first reading; D with G6's probe; E with G3. Not chosen: A first (∇Mimic
    at scale - all of LAFAN1, the device - then B); the new ideas first (C and D on the toy and on today's tracker).
  D24 TONIGHT's RUNS - DECIDED (Simon, Dec 19: "Maybe A. But also, be ambitious today"): (a) - D21's ablations;
    generation from the own pose, the critic off; the same with the chunk learner's critic and the deviation end
    (built today), N4a's critic on the takes in its place if those are not ready by the evening. Not chosen: N4a's
    critic in the third slot regardless; generation in both pose forms without a critic; D16's long run.
  D25 THE ONE PASS's FORM - DECIDED (Simon, Dec 19: "shortcut first, mean flow beside it on the toy"): (a) - the
    shortcut first (DF13, designed, green on the toy), the improved mean flow's tangent by central differences through
    the physics as the toy's second line, the better one taken to Geno. Not chosen: the mean flow first; the shortcut
    alone.
  D26 THE DATA FOR BET A - DECIDED (Simon, Dec 19: "A"): (a) - LAFAN1 whole, 77 sequences, ∇Mimic's 40 clips among
    them; v7's Q7 folder of 39 takes first; fetched by Simon into zig-out/windows/ninth/lafan, beside the 14 takes the
    recipes read there. Not chosen: the 14 takes until G5.
  D27 DECIDED (Simon, Dec 20: "Ranges middle seems like the best choice, right?", then "Yes, record ranges middle
    with the filter side run") - THE FORM G2 STANDS ON: THE POSE FROM THE RANGES' MIDDLE (`command = .pose`), WITH
    THE DEVIATION END (B3, 0.5 m). R2 at round 432, on the starts, both without the deviation end: the ranges' middle
    0.497 and still rising steeply (0.395 at 384), the own pose 0.300 and flat (0.301 at 384) - a gap above the
    tracker's two seeds' spread at any round (0.01 at 432, 0.14 at most); the tracker 0.914 and 0.906. A pose a
    decision is what a generative model of motion makes; a move from the body's own pose carries its errors on. The
    deviation end was worth +0.22 to the own pose at 432 (N14-2's 0.525 against D21's 0.300, the one difference); the
    ranges' middle has not run with it. SIDE CHECK, the night of Dec 20: the own pose with the decision filter off
    (`filter = 1`) and the deviation end, 432 rounds (~20 minutes) - the review's suspicion that its filter, which
    blends MOVES each from its own decision's pose, is what slows it; D27 is asked again only if it passes the ranges'
    middle at equal rounds. Was: the own pose (a) where its G1 reading at 432 lay within the tracker's two seeds'
    spread; else the tracker's form beside the own pose for generation - a split the one-policy goal does not want -
    or the pose from the ranges' middle.
  D28 DECIDED (Simon, Dec 20: "Yes, run the ladder tonight") - THE NIGHT OF DEC 20: 4.5's ladder - D27's side check,
    then the form's control, the filter off, and the filter off with the paper's flow times, each against the one
    before at equal rounds: generation did not stand (R3, R5), so the night asks why, one suspect at a time. Not
    chosen: one run of nine hours with every switch at once (more training, nothing attributed); the shortcut,
    self-teaching and the device teacher (postponed until generation stands, 4.5).
  D30 DECIDED (Simon, Dec 20: "a") - THE POLICY's OBJECTIVE OVER ITS WINDOW, A LAMBDA-RETURN behind a switch, today's
    objective its lambda = 1 case (`dynaflow_vs_paper.md` B6, B7; dynaflow D5 and D8 revisited), studied Dec 20
    (Simon: "Continue with D30's design"). WHAT THE STUDY FOUND:
    * THE TWO FORMS ARE ONE OBJECTIVE, SPELLED TWO WAYS. N4a's survival objective, J = sum_k gamma^k s_k (beta - l_k)
      (s_k the survival to decision k, l capped where T is floored), is the paper's cost with a fall priced at beta a
      decision ever after: J = beta / (1 - gamma) - G, G = sum_k gamma^k (s_k l_k + (1 - s_k) beta). And the critic
      already predicts the paper's cost-to-go: its shortfall, softplus(net) = 1 - V / ceiling, IS G's value in units
      of the ceiling (`robot_critic.zig`'s head). Taking beta out changes a fall's price and nothing else - a price
      the paper never needs, its rollouts running on through a fall, resets only between them.
    * THE CRITIC DID LEARN - the earlier "it learned the constant" read one late mean. Over N14-3's 1,605 rounds its
      window ends sat below the window's constant in 90% of rounds, by 18.8 on average in the first 50 and by 1.7 in
      the last 400; its fit's loss halved within each round and fell from 4.5e-3 to 8.9e-4 across the night
      (shortfall units, each round's first step). N14-3 still lost at every equal round: its value enters the
      policy's objective at the window's END alone, through the walk's longest chain - 33 decisions of contact.
    * WHAT DOES DIFFER: WHERE V ENTERS THE POLICY's OWN LOSS. The paper's policy minimises the lambda-return itself -
      G_k = l_k + gamma ((1 - lambda) V_(k+1) + lambda G_(k+1)), G_N = V_N - so V and its gradient enter at EVERY
      state, the far costs weighted (gamma lambda)^k: its credit comes through short chains, where the walk is
      exact. Ours is the lambda = 1 case - every decision's tracking to the window's end at full weight, V (or the
      constant) at the end alone. The critic's own targets are lambda-returns already (`pieceValueTargets`, lambda
      0.95); only the policy's objective is not.
    * A COROLLARY FOR D31. In the lambda-return a choice at decision j moves G_0 by c_j times its own G_j's gradient,
      c_j = prod_(i < j) gamma lambda (1 - d_i), known from the recorded terminations - so one walk back gives EVERY
      decision its own lambda-return's gradient, divided by c_j: each chunk learns with V ahead (D31's middle way),
      at no cost. Undivided, the window's last chunks would learn (0.95 x 0.983)^30 = 0.13 of its first's. BUILT AS
      (gamma lambda)^j alone (D30a's piece 4): the survival kept, lest a decision before a likely fall be blown up.
    * THE PAPER NAMES gamma AND lambda WITHOUT VALUES (v1). Its V reads the state and the chunk's reference segment
      S_ref (X1: H states, 0.1 s); ours reads the policy's condition (the reference a decision ahead, 0.033 s).
    THE CHOICES:
    (a) THE POLICY's OBJECTIVE A LAMBDA-RETURN, behind a switch (`policy_lambda`, 1 = today's): V and its input
        gradient at every decision of a piece, the walk taking a gradient at each decision's end; each decision's
        gradient its own lambda-return's (the division by c_j); lambda the critic's 0.95, gamma ours (0.983); the
        critic required; the survival form kept (by the identity, the paper's cost with a fall priced at beta). THE
        CRITIC's EXPLAINED VARIANCE said every round - 1 less its fit's loss over its targets' variance - so the A/B
        reads whether V carries the signal it is now trusted with everywhere. BUILD, about a day, on the CPU's fleet
        (the device's `window_survival` after): `rbt.lambdaPieceWeightsOver` beside `pieceWeightsOver`, worked by
        hand; the critic's values and input gradients on every row of the window, its recorded end pass widened to
        the window's rows; the walk's gradient at each decision's end; the division. CHECKS: the weights by hand; at
        lambda 1 every target the same to the bit as today's; a small window's choice gradient against a finite
        difference of G_0; each mutation red on its own test. ITS NIGHT: the ladder's best form, the critic on,
        with the switch and without, at equal rounds. FOR: the paper's form, behind its strongest ablation (without
        the value, LAFAN1's success 67.5% to 17.5%); V's gradient through short chains; every chunk sees past the
        window. AGAINST: it leans on the critic harder than N14-3 did, whose critic did not help at equal rounds;
        the critic's cost on the host (N14-3: 1,605 rounds where N14-2 made 4,255) grows with a gradient on every row.
    (b) THE CRITIC FIRST: its explained variance, its gradient against the window's own finite differences, its view
        widened to the chunk's reference segment (the paper's S_ref) - then (a). FOR: (a) built on a critic shown to
        carry signal. AGAINST: a day later to the paper's form, and (b)'s measures are (a)'s own first checks.
    (c) THE PAPER's ROLLOUT WHOLE, with D31: rollouts of 4 chunks carried on, resets only between them, the first
        chunk alone learning, the lambda-return. FOR: its recipe exactly. AGAINST: four changes in one; N4a's
        window, episodes and targets all reworked.
    (d) NOTHING YET: tonight's ladder read first. AGAINST: a night with nothing new if the ladder leaves generation
        down.
    RECOMMENDED: (a), the critic's explained variance its first reading - the one substantive difference the study
    left standing, built so that today's objective is its lambda = 1 case.
  D31 OPEN - WHICH CHUNKS LEARN, AND THE WINDOW (`dynaflow_vs_paper.md` B4, B5; dynaflow D4 and D6 revisited), asked
    this week: the paper's - a rollout of n = 4 chunks, its first alone learning, every trained chunk four chunks and
    the value ahead - or a middle way, every chunk with n chunks ahead learning and the last ones only looking ahead.
  D29 OPEN - THE METRES A JUDGE FALLS IN (found Dec 19, measured): a fleet measures its metres from the median root
    height of its own clips (`rbt.metresScale`) and puts SuperMimic's fall in them; the judge's fleet holds the one
    clip it judges. MEASURED on Geno: the whole dance alone 1.0189 (the fall at a root 0.255 m off its reference's),
    the whole get-up alone 0.4711 (0.118 m), the two together 0.9732 (0.243 m) - so the get-up clip is judged about
    TWICE AS STRICTLY as training ends its episodes, and every other clip within a few per cent. (a) Judge in the
    training fleet's metres, as D22 judges in its boxes: a fleet option given the training fleet's (`metres_scale`),
    `--judge-saved` reading the old way once - get-up judgements become comparable to training's and to the other
    clips', earlier nights' get-up lines not. (b) Keep each clip's own, said in the judge's line. RECOMMENDED: (a),
    asked after R2 - G1's and G0's get-up readings so far stood on the stricter rule, so nothing passed would fail.

## 7. The rules of the work

v8's rules stand (`archive/robotgpu_plan_v8.md` section 7: equal rounds, bars before runs, the night's checklist, every
piece with a check and a mutation, shared files by addition, the toolchain). Added:
  * A CLAIM AGAINST A PAPER IS READ IN THE PAPER's OWN MEASURE: ∇Mimic's over every trained clip (A1), DynaFlow+'s
    success, MPJPE, G-MPJPE, coverage and density (its 5.9).
  * A TRACKER IS JUDGED IN THE BOXES D22 NAMES; a judgement in other boxes says so in its line.
  * BY DAY, NO BIG TESTS unless Simon asks (Dec 19): checks of a couple of minutes; runs go to the night.

## 8. Where the ids went

  v7's batches 1 to 6           DONE (Dec 5 to Dec 6); batch 4's C4b is Track C's.
  v7's batch 7, part 2          E7 and E6 to Track E; A3 parked (Track A); B565 with E5.
  v7's N8 FIXES                 DONE but LT3 (the lab on N8's folders) - parked with Track H.
  v7's batch 8 (N8's question)  behind G6, with Track H.
  v7's batches 9 and 10         behind G2, with Track S.
  v7's ninth night's package    CLOSED: another ninth night ran Dec 6; v7's V64 retired its 02.
  v7's N10 to N12               CLOSED: the real tenth to twelfth nights were other runs; their questions live on
                                in Tracks H, S and the gates.
  v7's B706 to B709             B706 (the native lab in the gate: a check step that analyses the Windows lab without
                                making it) to Track C; B707 (every log read by its header) to Track E; B708 (the
                                fallen probe too small to see a lever: 9 starts) to G6's probe (B2); B709 (the
                                chain's drift as a view) parked with Track K.
  v7's B710 to B719             ABSORBED by DynaFlow+: B711 (chunks of targets), B712 (a masked goal), B716 (the
                                gradient as the teacher at the student's own states) are its design; the ladder of
                                Dec 9 (B710 with B713 first) is DF8's; the others are in its section 11 or 10.
  ∇Mimic's N0 to N2, N4a        DONE.  N3, N4's device learner, N5: phase C.  N6: parked.
  ∇Mimic's D6 step 1            ANSWERED by DynaFlow+'s D8 (Dec 17).
  The day plan of Dec 9         CLOSED (section 5).
  DynaFlow+'s 12.6 turns        phase A (A2) and phase C (C1, C2).

## 9. The annexes, and the references

`dynaflow_vs_paper.md` (Dec 20): the paper read again whole, every difference between its setup and ours with a
verdict - justified, decided, suspect or wrong - and what the fourteenth night says of the suspects.

  `dynaflow_plan.md`              DynaFlow+'s design (sections 2 to 11), its decisions D1 to D13, its journal to Dec
                                  18 - and DF8's every number.
  `nablamimic_plan.md`            ∇Mimic's design and decisions D1 to D6; `nablamimic_study.md`, the study.
  `flowmatching_kinematic_character_plan.md`   Track K's design.
  `archive/robotgpu_plan_v7.md`   v7 whole; v1 to v6 beside it.
  `examples/geno_lab/recipes/twelfth_night/README.md`   the twelfth night's runs and their reading.
  `examples/geno_lab/recipes/dynaflow_df8/README.md`    DF8's recipes and their table.
  Papers: DynaFlow+ (arXiv 2612.22298); DynaFlow (arXiv 2509.19804); ∇Mimic (arXiv 2610.41654); SuperMimic;
  BlinkMimic's logs (the bar's rows in every report).
  `archive/robotgpu_plan_v8.md`   v8 whole (Dec 18 to 19), its decisions D14 to D21.
  `nablamimic_study.md`           ∇Mimic's paper's numbers (sections 1 and 2).
  `examples/geno_lab/recipes/dynaflow_d21/`   D21's ablations (B1), dry-run Dec 19.
  Papers added: Improved Mean Flows (Geng et al., arXiv 2512.02012); DIRECT (arXiv 2612.22772) and SHADOW
  (arXiv 2612.18505), checked by DynaFlow+'s section 11.

## 10. Journal

- Dec 18: v8 WRITTEN, A DRAFT (Simon, back from vacation: "learn as much as possible from the runs that happened ...
  make a new version of the plan ... includes the new dynaflow+ plan and all the remaining items from your current
  plan"). The twelfth night read from its folders (section 2.1; the README's table): the machine ended it at 34
  hours (the lid, an update's restart, the GPU's power cap); D5 a split; G0's pushes half passed with a warning whose
  cause is in N4a's objective (the rate never differentiated); its scale half never ran; the mean flow saturates
  within an hour; the foundation with everything on is an order slower than its easy recipe. DF8's ladder read from
  `dynaflow_plan.md` (2.2). v7 archived whole; every remaining item of v7, ∇Mimic and the day plan placed (sections
  5 and 8). The compiler: dev.1829 on Windows - synced, PATH switched, line endings stated, the gate under way (A0).
  Six decisions open (D14 to D19); D14 asked first.
- Dec 18: A0 - THE GATE GREEN ON dev.1829 (320 s, from a cold cache). Three runs to get there: the first failed on
  CRLF (882 lint findings - zig fmt and 121-column lines on the 112 files the pull rewrote) and on stale old-compiler
  cache entries the SPIR-V corpus check walks; the second on the tutorials' folds the cloud's N3a pieces left stale
  (regenerated by `lint-fix`); two transient "unable to load <std file>: Unexpected" errors in between (6.3). The
  WGSL corpus re-pinned (`corpus-refresh`: 80 shaders, no new interface, no new WGSL). The jobs test "jobs in lent
  globals run on a thread, one at a time" failed once under load and passed since - its control waits 20,000 yields
  for a second thread, a timing a loaded machine can miss.
- Dec 18: D14 DECIDED (Simon: "DynaFlow+ leads"): DynaFlow+ is the critical path, G6 the return's gate; v7's Tracks
  S, K, H, W, N and J leave the path as section 5 places them. D15 asked next.
- Dec 18: D15 TO D19 DECIDED, one at a time. D15 (Simon: "Tonight at 10pm we will launch 3 3h runs to test what you
  think will be the most useful things to test ... I guess the answer is 1? But i also want to progress along the
  plan quickly"): 4.1 rewritten - three runs of 3 hours one after another on the whole CPU: G0's scale half, G1's
  attempt, the noise bar; the rate's run moved to a long night, since C02 turned only after 9 hours. D16 ("Switch,
  off by default"): the rate's and the joint limit's gradients in the fleet's SuperMimic objective, which N4a and
  DynaFlow+'s `.kernels` share. D17 ("I will make sure nobody closes the lid this time. Lets not do weird things about
  this for now"): nothing changed, E16 not built; the update pause and the GPU cap said before each night. D18 ("Off
  the path, page kept"). D19 ("One journal in v8"): `dynaflow_plan.md`'s and `nablamimic_plan.md`'s journals end
  with a pointer here; claude.md says so. ALL SIX LISTED BACK for Simon's agreement; the plan is final only then, and
  nothing is built before his go.
- Dec 18: A0 - THE TRAINERS BUILT WITH dev.1829: `geno_trainer_1829.exe` (full, 143 s) and
  `geno_trainer_1829_portable.exe` (161 s) in `zig-out/windows/ninth`. Their dry runs come with tonight's recipes.
- Dec 18: v8 FINAL (Simon: "Agree, final, go", and "Commit and push"). Phase A begins: the dry runs and vk-host-test
  with the new trainers; DF8's 23 and 25 on the laptop; D16's switch built beside them; 24's pose path read; tonight's
  three recipes written and dry-run by 20:00.
- Dec 18, 11:45: DF8 ON THE LAPTOP (A2.1, A2.2) - 23 AND 25 READ, BOTH PAST THEIR RULES. Each run again from its
  recipe (`zig-out/windows/ninth/df8_laptop`), 7 threads each, side by side: about 3 s a round against the
  container's 34, and round 48 within the noise of the container's (23: 0.499, 29 falls against 0.484, 33; 25: 0.410,
  37 against 0.403, 39) - the laptop's runs stand in for the container's. The starts' return, then the falls of 60:
                                          round 48     96           144          192
    23  H = 1, every t tracking, N4a's    0.499  29    0.613  20    0.841   6    0.874   5   (whole 0.944 at 192)
        kernels
    25  H = 3, every t tracking, a        0.410  37    0.497  27    0.597  21
        chunk's first choice alone
        explored
  23's RULE (the mean of 144 and 192 against HALFWAY 0.735): 0.858 - PAST, far: scored by N4a's kernels the H = 1
  tracker passes N4a's control at round 144 (0.751) and nears it at 192 (0.898). DynaFlow+'s chunk terms are what it
  lacked; by the rule, each term a run beside 23. 25's RULE (the mean of 96 and 144 against 0.532): 0.547 - PAST: G1's
  attempt explores a chunk's first choice alone, at N4a's sigma. Said beside it: 21 (sigma halved at every decision)
  read higher, 0.582 - the two not yet tried together.
  THE AUX TERMS FIRST (they are the cheapest to read apart, and N4a's kernels carry none of them): 27 - 20 with the
  choice's rate off; 28 - 20 with every aux term off; each to round 192, read on the mean of 144 and 192 against
  HALFWAY 0.751 (20's 0.645, 23's 0.858), the rule in each recipe's head. A link to D16: under `.kernels` no rate term
  acts at all, and N4a's late jitter is the rate never differentiated - if the rate is what slows the first hundreds
  of rounds, it is also what the long runs need, and G1's attempt weighs the two.
- Dec 18, 11:52: 27 AND 28 READ - BOTH SHORT: THE AUX TERMS ARE NOT THE COST; THE SQUARED TERM IS.
                                          round 48     96           144          192
    27  20, the choice's rate off         0.390  44    0.532  24    0.599  20    0.680  12
    28  20, every aux term off            0.332  46    0.572  22    0.612  22    0.686  12
  Their rules (the mean of 144 and 192 against HALFWAY 0.751): 27 at 0.640, 28 at 0.649 - both short, both level with
  20 (0.645) and far below 23 (0.858). So what separates DynaFlow+'s H = 1 tracker from N4a's is the squared term in
  X's normalised space itself - beta, the space's weights, or its form - and the get-up shows it most: 0.36 to 0.41 at
  round 192 here, 0.87 under the kernels. dynaflow_plan.md 2.4 says why the squared term cannot simply go: only a
  squared error makes the policy's X1-hat the posterior mean the sampler's velocity needs at small t; an exponential
  (SuperMimic's) seeks one mode there. At t near 1 the posterior is concentrated on X_1 and that argument has no
  force - the question this raises (the objective by regime) goes to Simon as D20 (section 6.2).
- Dec 18, 11:55: D16 BUILT (A3), checked and mutated - its broad tests running. THE FLEET (robot_track.zig, by
  addition): `StepRecording.counts_joint_limit`, read by `trackingGradientOfState` (its new parameter): the reward's
  joint-limit penalty in the total at `joint_limit_weight`, its slope into the same bodies' cotangents
  (`rbt.superMimicBodiesLimitBackward`) before the walk through the tree; `trackingGradientCounting`, public, with
  `trackingGradient` its call without. THE WINDOW (robot_track_gradient.zig): `Options.action_rate_weight` and
  `counts_joint_limit`; `keepEnds` adds the rate's value to each row (`rbt.superMimicActionRate` of the given actions,
  as the reward measures it); `addActionRateGradients` after the walk back - the rate is of the GIVEN actions, a given
  action the choice blended into the one before, so its slope reaches the choices through the blend
  (`actionRateStepBackward`: s of the given action's cotangent to the choice, 1 - s on back, less the rate's own pull),
  within each episode the window holds. THE SWITCH: `simulator_gradient.differentiates_penalties` (off), read by the
  resident (N4a) and by DynaFlow+'s learner under `.kernels` only (its chunk terms have a rate of their own).
  CHECKS: robot_track_gradient's "the reward's action rate through the blend" - one decision by hand, then five
  decisions with an episode's restart inside, against central differences of the rate taken again through the blend
  in f64 (1/1); RED under two mutations on its own line (the blend's carry dropped: -0.0079 against -0.0017; the share
  dropped). robot_geno's "the reward's joint-limit penalty in the tracking" - every boxed ball turned 1.6 rad: the
  counted tracking less the plain one is the reward's own penalty read from the joints' coordinates, the velocities'
  slopes the same to the bit, the positions' against central differences along random tangents (1/1); RED with the
  slope's call removed (0 against -9.55). The unfiltered suites after it: 69 of 69 steps, 401 of 425 tests (24
  skipped).
- Dec 18, 12:05: D20 DECIDED AND BUILT (Simon: "Kernels when tracking"). `robot_dynaflow_learner.Objective.by_regime`:
  as each chunk begins (`beginChunk`), a character whose chunk's flow time is the tracking regime's
  (`dynaflow.tracking_regime_from`, 0.95) is marked `ChunkTerms.scored_by_kernels`, and the chunk terms' measure gives
  it SuperMimic's tracking total and slope in beta - l's place (`track.Fleet.trackingAtDecisionEnd`, new, public: the
  fleet's reference already where the step left it) - the choice's rate counted in every row as before, so
  `addRateGradients` stays every row's; the terms' read skips the kernels' chunks; the trainer's round line says so;
  D16's joint limit reaches the kernels' rows where `differentiates_penalties` asks. CHECK: robot_dynaflow_tests'
  "the objective by regime" - three learners, one round each on fixtures of their own (kernels, chunk terms, by
  regime; twelve flow times, half drawn tracking; the rate off): every row by regime is the kernels' row where its
  chunk is the tracking regime's and the terms' row below, TO THE BIT (15 rows and 21); RED with the flag never set.
  The unfiltered suites: 69 of 69 steps, 402 of 426 tests. Then 29 and 30, side by side - G1's attempt as tonight's
  run 2 has it, on the chunk terms and by regime - to round 192; the rule in their heads: 30 ahead on the mean of
  rounds 144 and 192, and tonight's run 2 is scored by regime.
- Dec 18, 12:35: 29 AND 30 READ - BY REGIME AHEAD BY A HAIR; TONIGHT's RUN 2 SCORED BY REGIME, BY THE RULE.
                                          round 48     96           144          192
    29  G1's attempt, chunk terms         0.364  49    0.480  31    0.522  25    0.570  24   (whole 0.516)
    30  G1's attempt, by regime           0.403  39    0.484  32    0.517  26    0.598  24   (whole 0.647)
  The mean of 144 and 192: 30 at 0.558, 29 at 0.546 - ahead by 0.011, which the noise covers: the rule's verdict, not
  the data's. What it does say: at H = 3 with half the windows tracking, the kernels in the tracking regime do not
  carry G1's attempt the way they carried the H = 1 tracker (23: 0.841 and 0.874) - the chunk's cost (the exploration
  carried open loop, 21) and the half of the windows that generate weigh as much. Both stand far from N4a's control
  (its mean 0.825): G1 by round 432 is unlikely on this form; tonight's 3 hours say how far the curve goes.
- Dec 18, 13:10: A0 - vk-host-test ON THE 5060 with dev.1829: 30 of 30 steps, 100 of 102 tests (2 skipped). THE GATE
  on today's code: green but for one step, c2js-diff, red on every run at zbuild's 16 jobs and green at 2 - one of its
  104 parallel compiles each time fails "unable to load <a std file>: Unexpected", a different file each run (Pcg,
  log, sinh, valgrind; WriteFile, sparc, pbkdf2 earlier). The new compiler on this machine, under many processes
  loading its library at once - an unmapped Windows error, perhaps the antivirus holding the files (6.3). Nothing
  of today's code is in that step. Committed and pushed on Simon's "Gate, commit, push", this said with it.
- Dec 18, 13:35: A2.3, 24's POSE PATH - ITS FIRST READING: DF2's ADJOINT IS RIGHT OVER A WHOLE WINDOW. robot_geno's
  new check "a window commanded by pose": N4a's survival test - Geno lifted 0.29 m, three decisions in flight, the
  soft termination at work - with the fleet commanded by pose, the action given before the window the start pose's own
  command and every choice drawn round it: the backward's slope along two random directions -0.2489 and -0.8367, the
  central differences -0.2482 and -0.8353 - inside N4a's bar (1/1). RED with the joints' command cotangent doubled
  (-0.4958 against -0.2482); a first mutation - the reach doubled - moved not a digit, and rightly: every Geno joint is
  a boxed ball, whose half-width is its box's, never the reach, so that mutation was off the path. So 24 trains away
  from its reference with a right gradient: what is left of 12.6's order is the command's zero (a zero command is
  each range's middle, the tracker's zero the reference's pose - the policy starts far, every joint at once), the
  ramp, the ranges' margin. The next reading is a run, not a check.
- Dec 18, 13:45: D21 ASKED, ANSWERED, THEN REOPENED BY SIMON before any code: "Actually i am not sure? Actions being
  relative to current pose seems like a bad idea ... We still want target poses to be a bit independent of weird
  details of the current pose, right? Else we will mostly learn to counteranimate?" - rightly: a target relative to
  the body's pose carries every perturbation into the command (the policy must cancel the body's own state), takes the
  servo's restoring pull away (a push re-anchors the target where it bent the joint), drifts with the noise, and
  loops the state into every decision's target. And a correction to the question's framing: a boxed ball's zero is
  its box's middle about the captures' mean rotation, so a zero command is a joint-by-joint average pose, not a pose
  far out. D21 is open again, its options in 6.2.
- Dec 18, 14:00: 31 AND 32 READ - HALF THE SIGMA CARRIES G1's ATTEMPT; TONIGHT's RUN 2 EXPLORES SO.
                                          round 48     96           144          192
    31  30, a chunk's first choice        0.424  40    0.555  26    0.605  25    0.687  21   (whole 0.804)
        alone at half sigma
    32  30, every choice at half sigma    0.484  36    0.517  32    0.616  22    0.662  20   (whole 0.738)
  The mean of 144 and 192: 31 at 0.646, 32 at 0.639, against 30's 0.558 - the rule's "best of the three": 31, and
  tonight's run 2 is 30 explored at 0.05 (its recipe and the night's folder; dry-run again, green). The two forms of
  half the exploration agree with each other within 0.007 and with 21's finding on the all-tracking rung: at H = 3 the
  exploration's size is the chunk's cost, the form of it hardly. Still short of N4a's control (0.825 on those rounds).
- Dec 18, 14:15: TONIGHT ON THREE TRAINERS, AND THE TWELFTH NIGHT's ABLATIONS BY DAY ON ITS OWN BUILD. Found while
  setting up the ablations: run 3 - the noise bar, seed 2 against the twelfth night's seed 1 - was to run on Dec 18's
  trainer, while seed 1 and every ablation it is the bar for ran on Dec 9's (commit ee705e02, Zig dev.1452): the two
  seeds would have differed in their compiler and nine days of code too. So runs 1 and 3, both read against the
  twelfth night, run on that night's own builds (`geno_trainer_night11.exe`, `geno_trainer_night11_portable.exe`) and
  run 2 on Dec 18's (D20 needs it): three queues - `night13_full`, `night13_portable`, `night13_noise` - in
  `run_thirteenth.bat`; runs 1 and 3 dry-run on the old builds, green. And the six ablations the twelfth night never
  began run today on that same build, two at a time on 7 threads, to 2,000 rounds or 2.5 hours each
  (`zig-out/windows/ninth/day18_ablations`): C08 (half the exploration) and C12 (windows of 16) first, then C07
  (windows of 64) and C11 (half the PODS step), then C09 (labels in the choice's space) and C13 (no stiffness) - all
  done before 22:00, and read tomorrow against tonight's noise bar.
- Dec 18, 14:40: C1 BUILT - N3b's STEP RECORD, THE TWIN's TO THE BIT. Simon: "Continue. We still have 8 hours before the
  test." robotgpu.zig, a section of its own: two kernels around each physics step of a RECORDED decision -
  `keep_step_start` before `filter_actions`, `keep_step_taken` after the step program and before `advance_frames` -
  writing robot_track's `DecisionRecord.StepRecord` world-major, step-major: where the step began (the coordinates,
  the velocities, Newton's warm start, the filter's state before it) and what it aimed at and met (the action applied;
  the reference a step ahead, recomputed by the same `referenceCoordinatesAhead` `reference_targets` aims with, before
  the playhead moves; the rows' count and which of them pushed). Six arrays in `world_f`, two in `world_u` - before
  the counters, so no decision's books read them back - sized by `SimShape.recorded_steps` (0, none: no run's memory
  or work changes); the window's decision in the uniform (`StepOptions.recorded_decision`), checked before a recorded
  decision runs (`requireRecordPlace`: its steps the rules' `decision_physics_steps`, all inside the record);
  `CpuTwin.runRecordedDecision`, `Sim.submitRecordedDecision`. ONE CHANGE TO THE FORWARD: Newton's active flags, its
  workgroup's own memory until now, stored beside its forces (`constraint_row_active`, MuJoCo's `efc_state`) - a flag
  read from a stored force would differ where a GPU flushes a tiny force to zero. NOT KEPT: the velocity a servo feeds
  forward, which the CPU record keeps for a task whose gains feed one; no task on the device does. A record of 1,024
  worlds and windows of 64 steps is about 33 million floats (Geno: 99 coordinates, 75 dofs, about 500 floats a step)
  beside the state in `world_f`'s 32 million: C4 grows the desktop sizes; an arena of its own would be a ninth storage
  buffer, past WebGPU's eight.
  THE CHECK (robot_latent_kit_tests, "the twin's step record is the CPU fleet's"): the matched fleet and twin, three
  decisions recorded on both - the fleet into the CPU learner's window (`Window.recordingOf`) - every step's eight
  fields alike to the bit, for a tracker, a tracker with the limbs' stiffness, and commanded by pose; rows kept, some
  pushing, the filter moving numbers, or it compared nothing: 1/1 passed. MUTATIONS, each red on the test's own line:
  the reference kept 0 steps ahead ("step_record_reference_poses[0] fleet 0.025576353 twin 0.027361948"); the flags
  not stored ("row 0 pushes, fleet true twin false"). The first run found the test's own slip - the twin keeps room for
  the limbs' stiffnesses in every action, the fleet's narrower without them, so the record's step is the twin's width.
  THE HUMANOID's BODIES HOLD SEVERAL JOINTS, where the decision end's measures do not go (`rbt.bodyStatesBackward`), so
  the CPU recording has a switch, on by default: `StepRecording.measures_decision_end`, off in this check alone.
  Suites: robotgpu_tests, robot_track and robot_latent_kit_tests unfiltered, 404/421 passed (17 skipped).
  ON THE 5060 (vk_host_test, "robotgpu step record"): the decision check's Geno worlds, shared now
  (`GenoDecisionWorlds`), 32 of them - 64 with a record are past the tests' `world_f` - three decisions recorded on
  both: every float array within its carried array's bar (positions 83 epsilons of 256, velocities 1,060 of 4,096,
  warm starts 1,255 of 16,384, the filter's states 0.5 of 4, the references 0); the last step's 484 rows, 307 of
  them pushing, the device's own live rows exactly; every kept step's rows' count the twin's (192 of 192). The rows
  are held to the device itself because a contact at its margin may part device and twin. 1/1, 28 s; the decision
  check after the setup was shared, 1/1. C1 is done; C2 next - the backward kernels, the positions' step first.
  C12 ENDED at round 2,000 (14:58); C07 (windows of 64) took its place at 15:06.
- Dec 18, 15:15: C2's FIRST THREE SECTIONS - THE POSITIONS' STEP, THE VELOCITY's BOUND, THE PASSIVE FORCES - ON THE
  TWIN TO THE BIT. Simon, mid-turn: "Dont spend too much time testing. Each test you do to make sure the code works
  should only take a couple minutes. Make progress on the plan. Make the code robust and understandable." - each piece
  now one filtered check and one mutation; the suites wait for the commit. robot.zig, by addition: each section's
  arithmetic for one joint BY VALUE (`positionStepBackwardLanes`, `passiveForcesBackwardLanes`: a joint's lanes in, a
  number a dof each, `JointVelocity`; its lanes out), which N3a's joint functions now call - so the CPU and the device
  run one arithmetic, down to a zero's sign; the bound's (`velocityBoundBackwardDof`) was one already. robot.zig's
  backward tests, N1a's differences among them: 17/17. robotgpu.zig: the backward's arrays, a number a dof each and only
  where a step record is kept (`adjoint_dofs`: the step's change and new velocities, the cotangents given and given
  back, lambda); three kernels in the forward's shapes - `position_step_backward` (world x joint),
  `velocity_bound_backward` (world x dof), `passive_forces_backward` (world x joint) - a program each until the solves
  between the bound and the passive forces join them. THE CHECK (robotgpu_tests): Geno and a sprung chain (a slide and
  a hinge with springs and dampers, a damped ball), three worlds each with inputs of their own, every section against
  robot.zig's whole function on the same inputs, each reading what the one before left: 1/1, 0.2 s; the bound stopped
  dofs in both models. MUTATION, red on the test's own line: the bound handing on the unstopped cotangent ("the bound:
  old velocities' cotangent differs in world 0 at 0"). On the 5060 with the rest of C2's sections. Next: the rows.
- Dec 18, 15:22: A FORWARD DISCREPANCY FOUND AND FIXED - THE DEVICE NEVER HELD A CONTACT's STIFFNESS AT THE RECOVERY
  CAP. Found reading the rows' backward: robot.zig's `projectConstraints` holds a floor contact's stiffness term within
  `max_recovery_velocity` of separation per step (`contactRecoveryCap`, 2 m/s), the device's `project_constraints`
  never did - written when every device row was a limit's, the floor's contacts joined later without it. Where a
  contact is buried deep the two parted at once; at a settled contact's millimetre the cap is orders of magnitude away,
  which is why no twin check saw it (at the trainer's 60 Hz it binds past some 13 cm of depth: a hard landing, a start
  in the floor). Now a row of the uniform (`StepOptions.contact_recovery_cap`, set from the model by robot.zig's own
  function, the largest float where nothing set it) and the projection's hold, contacts only, as robot.zig's.
  CHECK (robotgpu_tests): Geno with a floor half a metre above his lowest point, three steps on the twin and on
  robot.zig, every coordinate and velocity to the bit: 1/1; the floor checks take the floor's depth as a parameter
  now. MUTATION, the hold removed: red ("expected 0.052661903, found 0.052515626"). Tonight's runs step their
  characters on the CPU fleet (N4a, DynaFlow+) and are built already: untouched by it.
- Dec 18, 15:32: C2's FOURTH SECTION - THE FLOOR's ROWS BACKWARDS INTO THE TREE - ON THE TWIN TO THE BIT. robot.zig, by
  addition and a split that keeps every bit: a row's own numbers as a value (`ContactRowNumbers`, read from `Data` by
  `contactRowNumbers`), its share by value (`contactRowAdjointOf`), its contact's bars by value once its chain's motion
  is known (`contactRowBars`), a contact's geometry by value (`ContactGeometry`, `ContactBars`,
  `contactGeometryBackward`); `contactRowsBackward` is now its first pass (`contactRowsIntoTree`: the rows and the
  contacts' geometry into the tree) then `treeGeometryBackward`, so the device's rows are checked before the tree
  passes exist. robot.zig's 17 backward tests, unchanged. robotgpu.zig: Newton's last residual and weight stored per
  row beside its force (`constraint_residual`, `constraint_weight` - robot.zig's backward reads Newton's own, kept
  between rounds, not J a - aref made again); the floor's normal named once (`floor_contact_normal`); the slot reader
  split (`floorContactIn`, the unconditional read a row's source slot takes); `contact_rows_backward`, ONE INVOCATION
  A WORLD, robot.zig's loop as it is: each active floor row's numbers (its edge its place among its contact's rows,
  u = J lambda over its nonzeros in dof order), its share, the motion its chain reaches from its last dof up, its
  bars, what the rows share in the rows' order (`addRowShare`), then each contact's geometry slot by slot - one
  invocation a world is how the sums keep robot.zig's order; C4 measures what it costs. And the backward's own
  forward: `forward_to_acceleration_program` - the step program but its integration, robot.zig's `forward`.
  THE CHECK (robotgpu_tests): Geno standing a centimetre in the floor, three worlds of their own lambda: the rows'
  velocity channel, every axis's cotangent and every body's wrench to the bit; active rows taken back: 1/1, 0.2 s.
  Geno alone: the humanoid's hinges make limit rows, which robot.zig's rows' backward refuses. MUTATION, the row's
  tangent read from its edge's sign: red ("an axis's cotangent differs in world 0 at 0"). Next: the tree passes -
  `treeGeometryBackward`, the inverse dynamics' tree, the bodies' states.
- Dec 18, 15:38: C2's FIFTH SECTION - THE TREE's GEOMETRY BACKWARDS - ON THE TWIN TO THE BIT. robot.zig, a split that
  keeps every bit: one body's numbers as a value (`BodyGeometryNumbers`, its joint's axis cotangents a small array,
  `JointAxisCotangents`, where `jointAxesBackward` took a slice no kernel can hold) and its arithmetic by value
  (`bodyGeometryBackwardOf`), which `bodyGeometryBackward` now calls: 17/17 of robot.zig's backward tests.
  robotgpu.zig: the placed inertias' cotangents and the positions' channel as arrays (the rows' pass clears the
  inertias', as robot.zig's does); `tree_geometry_backward`, one invocation a world - each body's wrench by
  robot.zig's arithmetic, the sum up the tree leaf to root, each dof reading its body's - as the forward's
  `subtree_bias_forces` sums. THE CHECK: Geno's worlds forward on both, each side given the same nonzero axis, inertia
  and held-wrench cotangents (the rows leave the inertias' at zero, which would test that branch with nothing), both
  tree passes run: the positions' channel and every summed wrench to the bit, 1/1, 0.3 s. MUTATION, the wrenches
  summed into the root instead of the parent: red ("the positions' channel differs in world 0 at 0: robot.zig
  -35.546204, twin -71.0924"). With it the floor's rows go all the way to the positions (`contactRowsBackward`'s two
  passes). Next: the inverse dynamics' tree passes (`inverseDynamicsBackward`), then the two solves.
- Dec 18, 15:46: C2's SIXTH SECTION - THE INVERSE DYNAMICS' TREE BACKWARDS - ON THE TWIN TO THE BIT. robot.zig, four
  more cores by value, the CPU's per-body functions now calling them (17/17 of robot.zig's backward tests): a body's
  dofs as a value (`BodyDofNumbers`; read from `Data` by `bodyDofNumbers`, the channel's acceleration optional), the
  channel's acceleration (`channelBodyAccelerationOf`), the projection (`projectionBackwardOf`), the accelerations'
  reverse (`accelerationBackwardOf`), the velocity pass through a joint (`velocityThroughJointBackwardOf`), each body's
  dofs' lanes in and out (`BodyDofCotangents`); `bodyForceBackward` public. robotgpu.zig: the tree's scratch as a
  world's arrays (each body's acceleration and force in the channel, the cotangents of its summed force, its
  acceleration and its velocity, each dof's axis rate's); `inverseDynamicsBackwardInWorld`, robot.zig's passes in its
  order for either channel (comptime: lambda' ID with velocities and gravity, or y' M(q) a at rest), the tree's
  geometry its last pass (`treeGeometryBackwardInWorld`, shared with `tree_geometry_backward`);
  `inverse_dynamics_backward`, the constraint solve's channel at Newton's answer against lambda. robotgpu_tests: the
  three checks that read a world at Newton's answer now share its setup (`WorldsAtNewton`: Geno a centimetre in the
  floor, three worlds, both sides taken forward). THE CHECK: both channels' outputs, positions and velocities, to the
  bit: 1/1 beside the rows' and the tree's, 3/3 in 0.5 s. MUTATION, the velocity before a joint read from the body
  instead of its parent: red ("the positions' channel differs in world 0 at 0: robot.zig -0.00018310547, twin
  -1.8787384"). Next: the two solves - the damped one (and its mass channel), and Newton's Hessian.
- Dec 18, 15:52: C2's SECTIONS DONE - THE WHOLE STEP BACKWARDS ON THE TWIN IS robot.zig's `stepBackward`, TO THE BIT.
  The two solves, and what joins the sections. robot.zig: the dense Cholesky over a storage, as the LDL already was
  (`choleskyFactorOver`, `choleskySolveOver`, `requireDenseSquareStorage`; `choleskyFactor`/`choleskySolve` now call
  them on robot.zig's slices: robot.zig's 17 backward and 6 Newton tests unchanged). robotgpu.zig: the backward's
  forward now includes the damped change (`forward_again_program`: the step program but its advance); four kernels -
  `step_velocities_again` (dv and the bounded v', `stepBackward`'s first lines), `damped_solve_backward` (y through the
  forward's own damped factor, a*-bar, the mass channel through `inverseDynamicsBackwardInWorld` at rest, its positions
  added), `newton_backward` (Newton's Hessian at its answer assembled over the rows' nonzeros - robot.zig's dense loop
  adds only zero products, which change no entry - factored and solved by robot.zig's own Cholesky; a world with no row
  through M's factor; a Hessian that will not factor leaves lambda NaN, where robot.zig asserts), `take_channels_off`
  and `add_rows_channels`; and `step_backward_program`, every section in `stepBackward`'s order, from each world's new
  positions' and velocities' cotangents to its old ones and the applied forces' (lambda). THE CHECK (robotgpu_tests,
  "the step backwards on the twin"): Geno a centimetre in the floor, damped, three worlds of their own cotangents, warm
  starts forgotten on both: the three outputs to the bit, 1/1; the four backward checks together 4/4 in 0.6 s. MUTATION,
  Newton's solve skipped: red ("the old positions' cotangent differs in world 0 at 0: robot.zig 0.14112175, twin
  0.14112036"); a first attempt (`_ = storage;`) did not compile - Zig refuses a pointless discard - and counted for
  nothing. THE BACKWARD's WARM START: the forward again must begin Newton where the step began it, or its answer is
  another; C3's flow restores each step's recorded warm start (`step_record_warm_accelerations`) before the forward
  again, as the CPU window's `decisionBackward` sets `d`'s. Next: the step backward on the 5060 (device against twin,
  with bars), then C3 - the window's flow: each step's start restored from its record, its backward, the servo's and the
  action's backward (`decisionBackward`'s), decision after decision.
- Dec 18, 16:20: THE STEP BACKWARD ON THE 5060. vk_host_test, "robotgpu step backward": Geno's decision worlds, 32 made
  with a record, each its own action and cotangents. A first run, each side taking its own forward: the positions
  22,267 epsilons from the twin, the velocities 8,094, lambda 1,512 - mostly the forwards' own parting (Newton's
  answers differ in their last bits) amplified through Newton's Hessian. So the check now gives both one forward state:
  the device taken forward again, its world arenas copied into the twin (`copyDeviceWorldsToTwin`), then the
  sections alone on both (`step_backward_sections_program`; `step_backward_program` is the forward again and the
  sections): 9,928, 5,960 and 1,160 - the backward's own rounding, a 75 x 75 Cholesky's conditioning on a GPU's fused
  multiply-adds. Bars about four times those (40,960, 24,576, 4,608); a section missed or a number misplaced misses by
  millions. 1/1, 39 s. No validation error. C08 ENDED at round 2,000 (16:12); C11 (half the PODS step) took its slot.
- Dec 18, 16:27: THE SERVO BACKWARDS ON THE TWIN, TO THE BIT - the decision's own backward begins. robot.zig, two
  cores by value, the CPU's per-element functions calling them (robot.zig's 5 servo tests unchanged): the law
  (`servoLawBackwardOf`: the spring's frequency and limb as numbers, where `servoLawBackwardDof` took the limbs'
  struct of slices) and a joint's error (`servoErrorBackwardOf`, `ServoErrorLanes`). robotgpu.zig: `servo_backward`,
  one invocation a world, `servoTorquesBackward`'s passes in its order - nu, the root's multipliers solved from the
  forward's own reading of M's root block (`rootBlockMultiplierSystem`, `robot.rootBlockAcceleration`); nu' ID's
  gradient at the servo's accelerations (the inverse dynamics' backward, a third channel); M nu (robot.zig's product);
  the law where the clamp left each dof free (the request made again by robot.zig's own spring); the errors joint by
  joint. THE CHECK: Geno's worlds, the servo on toward each world's own pose turned a tenth of a radian, its bound
  low enough that some dofs clamp: the servo's reach to the positions and velocities and the target's cotangent to
  the bit, both branches met: 1/1; every twin check together 12/12. MUTATION, the clamp's skip removed: red ("its
  reach to the positions differs in world 0 at 6: robot.zig 95.99159, twin 14828.216"). Next: the targets' backward
  (the holds, then the offsets - or a pose command's ranges), the physics-rate filter's, and each step's start made
  again from its record - `decisionBackward`'s every piece.
- Dec 18, 16:45: THE DECISION BACKWARDS ON THE TWIN, TO THE BIT. robot.zig: the targets' cores by value -
  `applyActionBackwardOf`, `trackerTargetBackwardOf` (the target made again before its hold, the hold reversed, the
  offsets' map) with its hold as a plain struct (`TargetHold`: none, a range, a box - a struct, not a union, so a
  kernel holds one), `poseCommandTargetBackwardOf`; robot.zig's backward and pose command tests unchanged (17/17,
  8/8). robot_track: `Fleet.trackerTargetsBackward` now goes joint by joint through `trackerTargetBackwardOf`, as
  the device does; `DecisionAdjointScratch` lost its displacement and unheld targets (robot_geno "backward" 2/2,
  "window" 4/4; robot_track "backward" 1/1). robotgpu.zig: `StepOptions.backward_place` (the record's step a
  backward reads); four action-wide cotangents (`adjoint_applied_cotangents`, `adjoint_given_cotangents`,
  `adjoint_chosen_cotangents`, `adjoint_given_before_cotangents`, a new item kind, `adjoint_actions`); the
  tracker's target from a reference in hand (`trackerTargetFrom`, `targetHoldOf` - the forward's `trackerTargetOf`
  now calls them); six kernels - `remake_step_start` (the record's state, warm start and applied action put back,
  each joint's target made again from the record's reference), `add_servo_channels`, `targets_backward`,
  `filter_backward` (a pose world's ramp share at the step's place), `carry_cotangents_back`,
  `decision_blend_backward` - and two programs: `decision_step_backward_program` (the start remade, the step
  backward, the servo's, the targets', the filter's, the cotangents carried) and `decision_blend_backward_program`;
  `CpuTwin.runDecisionBackward` takes a recorded decision back, last step first. THE CHECK (robot_track_resident_tests,
  "the twin's decision backward is the CPU fleet's"): Geno on the dance's first two seconds (the whole ten would not
  fit the tests' model arena), two worlds matched to a fleet (`MatchedFleetAndTwin.initOn`, the helper now taking a
  caller's model), one recorded decision, the second character's targets held; the same end cotangents on both; the
  start's positions', velocities', applied-before's, choice's and given-before's cotangents to the bit, a tracker and
  a pose: 1/1. MUTATION, the tracker's hold dropped: red ("world 1: applied before's cotangents[0] fleet -1.0546887
  twin -0.9857696"). Next: the decision backward on the 5060 (device against twin, from the device's own record),
  then C3's window flow.
- Dec 18, 17:10: THE DECISION BACKWARD ON THE 5060, AND EACH DECISION's END MEASURED ON THE DEVICE - C3 begins.
  (1) `robotgpu_host.Sim.submitDecisionBackward`: a recorded decision taken back, a batch a step (a batch holds one
  uniform, and each step reads its own `backward_place`), then the blend. vk_host_test, "robotgpu decision backward":
  Geno's decision worlds, 32 with a record of one decision of two steps, the decision recorded on the device, the
  same end cotangents given, the device's worlds copied into the twin, then the backward on both (each taking its own
  forward again): the start's positions 10,230 epsilons, velocities 5,771, the applied action's 8,995, the choice's
  4,424 - the step backward's own scale; bars about four times (40,960, 24,576, 36,864, 18,432). 1/1, no validation
  error. (2) EACH DECISION's END, as robot_track's `keepDecisionEnd` measures it: `SimShape.recorded_decisions`
  (`Counts.recorded_decision_count`; a decision record needs a step record, whose backward arrays its tree pass
  uses), a uniform row for the fleet's `metres_scale` (`robot.TrackingSettings.metres_scale`, set by
  `Fleet.trackingSettings`), and five kernels in `keep_decision_end_program`: `tracking_backward` and
  `soft_termination_backward` (robot.zig's backwards over the judge's own `DeviceBodies`, written through a device
  sink, `DeviceBodyStateSink`, into two body arrays), `body_states_backward` (robot.zig's `bodyStatesBackward`: a
  new by-value core per body, `robot.bodyStateBackwardOf`, the CPU's function now calling it; the velocity pass
  factored out of the inverse dynamics' backward, `velocityPassBackwardInWorld`, reading the dofs with no
  acceleration as robot.zig does, `bodyDofMotionsOf`; then the tree's geometry), `keep_tracking_gradient`,
  `keep_termination_gradient`. `CpuTwin.runRecordedDecisionEnd` and `Sim.submitRecordedDecisionEnd` run it after the
  judge and before the resets, where a decision record is kept. THE CHECK (robot_track_resident_tests, "the twin's
  decision end and backward are the CPU fleet's", the Geno check above extended): tracking, soft termination and
  their four gradients to the bit, tracker and pose: 1/1. MUTATION, the velocity pass skipped: red ("tracking's
  position gradient[0] fleet 0.17984001 twin 0.44527856"). The refactors rechecked: every twin section 12/12,
  robot.zig's backwards 17/17, the kit's record 1/1. ON THE 5060 (vk_host_test, "robotgpu decision end": the tracking
  checks' scene, eight worlds, two knocked): the tracking 0.99 epsilons, its position gradient 27.88, its velocity
  gradient 2.00, the termination's three to the bit; bars 8, 128, 8, 8, 8, 8. The three device checks share one
  helper now (`worldArrayGaps`, onto the file's `MeasuredGap`, `gapsHold`, `reportGaps`). Next, C3's walk: each
  piece's survival weights (robot.zig's `survivalOver`, written for "a device's buffers"), then the window walked
  back decision by decision, last first - the ends' weighted gradients added, a piece's end starting afresh - into
  each choice's gradient, against the CPU window's `backward` to the bit.
- Dec 18, 17:20: THE WINDOW WALKED BACK ON THE DEVICE - C3's adjoint whole. robotgpu.zig: each decision's episode end
  kept in its record (`keep_episode_end`, the judge's `finished`, in `keep_decision_end_program`); the window's
  settings in a uniform row and one value (`WindowWalk`: decisions, discount, whether a fall counts, the value of
  being alive, which only the host sees whole - the mean of every world's trackings); `window_survival` (each world's
  window cut into pieces where its episodes ended, robot.zig's `survivalOver` over each through a device storage,
  `DeviceWindowPiece`, as the CPU window's `backwardPiece` weighs them); `window_decision_end` and
  `window_action_end` (the walk's decision ends with what its successor began from - or with nothing, where a piece
  ends - plus its tracking's and termination's gradients at their weights); `keep_choice_gradient`
  (`window_choice_gradients`); `keep_window_stood` and `restore_window_stood` (each world put back where it stood, as
  the CPU window does, and its bodies brought forward). `CpuTwin.runWindowBackward` and
  `robotgpu_host.Sim.submitWindowBackward`: the survival, then each decision last first - its end, its backward, its
  choice's gradient - then the worlds put back. THE CHECK (robot_track_resident_tests, "the twin's window walked back
  is the CPU window's"): Geno's matched pair, a window of three decisions recorded on both, the CPU window's
  `backward` against the twin's walk at the blend's own shares, the value of being alive taken from the twin's own
  record: each row's tracking weight and each choice's gradient to the bit, tracker and pose; every world back where
  it stood, to the bit. 1/1. MUTATION, the tracking weight's discount dropped: red ("choice's gradient[0] fleet
  -0.2167563 twin -0.21751407"). Not yet met by the check: an episode ending inside the window (a piece's end before
  the window's). ON THE 5060 (vk_host_test, "robotgpu window backward": the tracking scene, three recorded decisions,
  copied into the twin): the weights to the bit, the choices' gradients 550 epsilons, the worlds put back to the bit;
  bars 8, 2,304, 0, 0. What the device does not do yet: the joint-limit penalty and the action rate in the window's
  objective (both off by default on the CPU too), a critic's value at a piece's end, and the clip and the targets -
  which stay on the host, as robot_track_gradient's head says. Next: the device learner - the resident learner's
  simulator teacher fed by the device's window in place of the CPU fleet's.
- Dec 18, 17:50: G2's COST, MEASURED ON THE 5060 (C4), AND AN EPISODE's END INSIDE A WINDOW CHECKED. (1) The window
  check now caps every episode at two decisions (`Fleet.options.max_steps`, mirrored on the twin), so both worlds'
  episodes end at the window's second decision and begin again for its third: two pieces, the second walked back
  from nothing. Asserted met; to the bit, tracker and pose, 1/1. MUTATION, a piece's end never starting afresh: red
  ("choice's gradient[0] fleet -0.19013081 twin -0.27262315"). (2) `robotgpu_host.Sim.stepRecordedDecision` (one
  recorded decision whole - its steps recorded, its end measured, its resets - one submission, as `stepDecision`).
  (3) vk_host_test, "robotgpu window cost" - a long check in its own build (`src/robotgpu_sizes_window.zig`: the
  tests' twin kept, since the program builds one, world arenas of 512 MB and 128 MB): the tracking scene at 1,024
  worlds, the window's decisions unrecorded, then recorded, then walked back, each ended by a read that waits. A
  first measure warmed by one decision alone put the walk at 43 s and 48 s - the backward's pipelines made inside
  the clock; warmed by one decision walked back, ReleaseSafe: 32 decisions unrecorded 4.93 s (154 ms a decision),
  recorded 4.85 s (x0.98), walked back 6.28 s (196 ms, x1.27); 64 decisions 10.05 s, 9.84 s and 13.06 s (x1.30).
  A world holds 69,020 floats and 19,456 integers with a window of 32 recorded, 113,084 and 32,064 with 64. Read:
  the record costs nothing; the walk back is 1.3 forwards (against NablaEngine's 1.5); but the forward is 154 ms a
  decision of 1,024 worlds, so a window forward and back runs about 2,950 character-decisions a second - N4a's CPU
  fleet's own rate (about 3,000, its rounds of 256 characters and 32 decisions at about 2.8 s). The forward's speed is
  the one already known: about 6,650 world-decisions a second, against the RTX 5070's 8,010 on Nov 12 (v3's journal),
  when Newton's solve took 113 of a decision's 125 ms - C5's lever, for the walk too. The world model's update on the
  5060 is about 1.0 to 1.4 s a round. Two ablations shared the CPU (load 15 of 16) and the GPU
  (lightly) through every measure. C07 ENDED at its 2.5 hours (17:44, exit 0); C09 (labels in the choice's space)
  took its slot at 17:45.
- Dec 18, 18:50: A REVIEW OF THE SYSTEM AS IT STANDS (Simon: "Try to spend less time testing. Review and improve our
  system. What are the next steps?"). Long test runs stop here: a change gets the one check that can see it, a couple
  of minutes - the full device suite outlasted 50 minutes in Debug and was cut. WHAT THE SYSTEM IS: robot.zig the
  oracle; robotgpu its device form, every kernel calling robot.zig's by-value cores, the twin robot.zig to the bit; the
  CPU fleet's learners (N4a's simulator gradient on 16 threads at about 3,000 decisions a second; DF8's chunk) and the
  device's (the world-model tracker); and since today the device's adjoint whole - record, decision ends, window walked
  back - the CPU window's gradient to the bit, its cost 1.3 forwards. WHAT IT FOUND:
  (1) NEWTON IS THE COST OF EVERYTHING ON THE DEVICE: about 90% of a decision (113 of 125 ms on the RTX 5070), and the
      walk solves again at every step it takes back. Keeping each step's answer would skip that solve - but the
      backward reads the rows' state at the answer too (force, active, residual, weight: `newtonStore`), so either the
      record keeps them (about 2 x 75 + 3 x rows floats a step) or one evaluation at the recorded answer remakes them
      with the solve's own arithmetic. The forward's solve itself is the larger lever: every device run pays it.
  (2) THE BACKWARD's KERNELS RUN A THREAD A WORLD (`per_world`): 1,024 worlds are 32 warps a kernel. A workgroup a
      world, as the forward's Newton has, is the second lever.
  (3) THE DEVICE's ADJOINT TEACHES NOTHING YET: C3c (the acting's rows kept) and C3d (the device teacher in the
      resident learner) connect it. Until then its worth is a CPU left free, at the CPU fleet's own rate.
  (4) ONE RULE, TWO SPELLINGS - FIXED: a piece's weights were the CPU window's (`backwardPiece`) and the device's
      (`window_survival`), written twice. Now one core in robot.zig, `pieceWeightsOver` (SuperMimic's survival over
      the piece, its tracking and termination weights), through each side's storage (`PieceSteps`,
      `DeviceWindowPiece`); its worked example checked by hand in robot_track_gradient's test ("a piece's weights":
      a discount of 0.5, a fall counting and not), the window check to the bit again. 1/1, 1/1.
  (5) SILENT MISMATCHES TO REFUSE BY NAME, at C3d where the learner's options meet the device: the window's action
      rate (D16) and its joint-limit penalty are not on the device; a learner asking for either must be refused, not
      half-mirrored. A world whose walk breaks needs no guard of its own: its gradients are not finite, and the host's
      clip already zeroes such a row (`clipRowsToMedian`).
  (6) THE TRAINER's ARENAS: a window of 32 decisions at 1,024 worlds is 69,000 floats a world - the desktop sizes
      (world_f 2^25) hold no such record; the device teacher's trainer needs 2^27 (512 MB, beside the 4.1 GB a trainer
      holds today).
  (7) THE ABLATIONS BY DAY SHARED THE CPU with the day's builds: read them at equal rounds, not equal hours.
  NEXT, IN ORDER: the thirteenth night (22:00, on Simon's go); C3c and C3d (the device teacher, its check a round on
  the twin against N4a's on the CPU fleet); C5's two levers (Newton's answer kept for the walk; then the forward's
  solve, a workgroup a world for the backward's kernels); C3e (the critic's value at the window's end) and C3f (the
  chunk); D21 waits on Simon.
- Dec 18, 18:57: C11 ENDED (round 1,978 judged, exit 0, 18:56); C13 (no limb stiffness) took its slot at 18:57, its
  2.5 hours ending about 21:30 - before the night. C09 runs to about 20:15. The day's ablations then are C07, C08,
  C09, C11, C12 and C13, read tomorrow against the thirteenth night's noise bar, at equal rounds.
- Dec 18, 20:00: C3c AND C3d - THE SIMULATOR's GRADIENT TAUGHT THROUGH THE DEVICE, A FIRST ROUND (Simon: "Push
  everything even things done by the other agent. And continue working on the next steps": pushed c23eced2, the other
  session's zimrnum_fit layout fix, and 56e829d4, the day's). C3c, robotgpu.zig: the decision record keeps the
  acting's rows - each decision's condition (`decision_record_conditions`, the policy's inputs, a new item kind), its
  policy alone, its choice, and the action given before and at it - by three kernels (`keep_given_before` ahead of
  the giving; `keep_decision_choice`, `keep_decision_condition` after it); the choice before its noise kept wherever a
  decision record is (`keepsCleanChoice`; the rest of a clean decision stays the pose records'). C3d: robotgpu_host's
  `actTrainerOnDevice` rolls the teacher's window on an exploring call - each decision's rows kept and its physics
  recorded (`stepRecordedDecision`) - and `walkTrainerWindow` walks it back on the device and reads every row the
  training reads into the teacher's own `Window` (the trackings first, so the value of being alive is the CPU
  window's own `aliveValue`), marking it walked; `Resident.trainOnSimulatorGradient` then skips the CPU fleet's walk
  and clips, makes targets and fits as N4a. The lab and `acceptDeviceActing` take the simulator's gradient on the
  device now, refusing by name what its window does not hold yet - the reward's penalties in its objective and a
  critic - and DynaFlow+ stays the CPU fleet's. geno_trainer gives its simulator the window's record and walks the
  window after each exploring round's acting. FOUND ON THE 5060, NOT ON THE TWIN: the condition's size asked through
  `itemsPerCopy` made that function recursive, and a SPIR-V entry point may hold no cycle in its call graph
  (vkCreateShaderModule refused it); a plain `policyInputCountOf` now. THE CHECK (vk_host_test, "robotgpu device
  teacher": the tracking scene, the rows' inertia at the reference pose, eight worlds, N4a's teacher on a window of
  three): one round rolled, walked back and trained - the window whole, 1,800 gradient numbers reached and finite, an
  episode ended inside it, the targets' rate 0.29, 15,255 weights moved and finite. 1/1. Not yet: a round compared
  with N4a's on the CPU fleet (their explorations are drawn apart), a trainer's dry run with a recipe of its own.
- Dec 18, 20:12: THE DEVICE TEACHER IN THE TRAINER, DRY-RUN. A recipe of its own
  (recipes/device_teacher/01_gradient_on_the_device.zon: the second gradient hour's with `physics = .device`) and a
  trainer built from today's tree beside the night's (zig-out/windows/ninth/geno_trainer_c3d.exe; the night's three
  binaries untouched): the dry run took the recipe at 64 characters - the simulator made with the window's record
  (105 kernels' pipelines in 29.6 s), the run's buffers 5,059 MB of the 5060's 7,899 - and trained 8 rounds in 2.0
  minutes, exit 0, every round's window walked back on the device and logged in N4a's own words: round 1, tracking
  4.022 a decision, 10 episodes ended in the window, the gradients' median norm 5.532, 16.3% of the choices clipped,
  none not finite, the targets' rate 6.95e-3; round 5, 38 episodes ended, 22.1% clipped; the tripwires holding at
  round 7. Its first run waits on Simon's word. The thirteenth night's batch checked: every binary, take and recipe
  it names is beside it, its run folders clean.
- Dec 18, 20:18: THE DEVICE TEACHER's READBACK CHECKED ROW BY ROW, AND ITS WALK TIMED. The device teacher's check now
  also reads one row of the trainer's window - world 2's second decision, by the window's own `rowOf`, before the
  training's clip changes any gradient - against the device's record read straight from that world's block at that
  decision's place: the policy alone, the choice's gradient, the condition and the action given before, to the bit
  (`windowRowIsTheRecords`). 1/1. And `walkTrainerWindow` runs in the round's physics phase, as the CPU fleet's walk
  does, so a run's round times show it there. NEXT (tomorrow, in order): C5's first lever - each step's Newton answer
  and its rows' state kept for the walk, behind a shape option (about 42,000 floats a world for a window of 32, which
  the trainer's 256 characters fit only in a world arena of 2^26), the forward again skipping the solve, the twin's
  window check to the bit again and the cost measured again; then the device teacher's first run (its recipe ready,
  dry-run); then D16's penalties and the critic on the device.
- Dec 18, 20:19: C5's FIRST LEVER, ITS SHAPE SETTLED BY READING (not built): the device's Newton keeps each row's
  residual incrementally (`newtonAdvance`: r += alpha J s), so a fresh evaluation of the rows at a recorded answer
  would not give the solve's own bits. The walk can skip the solve only by keeping, each step, the answer (and so the
  warm start after it), the joint forces, and each row's residual, force and flag, and remaking the rest - each row's
  weight, 1 / its regulariser - by the solve's own setup. Then the forward again is the smooth program, the rows and
  their projection, the setup and the kept state put back; the twin's window check, the CPU fleet's re-solve, says
  whether the bits are the solve's.
- Dec 18, 20:24: C09 ENDED (round 1,960, 156.3 minutes trained, exit 0). C13 runs to about 21:30; then the day's six
  ablations are all in. The device teacher's check prints only where it misses or on a long run (a passing binary
  prints nothing).
- Dec 18, 20:37: THE THIRTEENTH NIGHT REHEARSED (Simon: "Yes. And then you can do a 1 hour dry run of what will run
  in the night"; the evening's work pushed first, 9869d43f). The night's three recipes copied into
  rehearsal13_full, rehearsal13_portable and rehearsal13_noise (zig-out/windows/ninth, each run folder at the night's
  own depth, so `../../lafan` reads the same takes), their only change a stop at 0.25 hours in place of 3.0; run one
  after another on the night's own three binaries, validation off, each queue capped at 0.4 hours - the night's batch
  in small. The night's own folders untouched. C13, the last ablation, runs beside it until about 21:30, so the
  rehearsal's rounds are slower than the night's will be.
- Dec 18, 21:38: THE REHEARSAL PASSED - every run of the night started, trained and ended clean, exit 0, the queues each
  "finished, 1 start". RUN 1 (geno_trainer_night11.exe, the gradient on the takes' database): the 14 takes and their
  mirror images tracked, 28 clips, 344,622 frames (95.7 minutes); 270 rounds, about 17 a minute with C13 sharing the
  CPU; tracking about 3.0 a decision, 60 to 175 episodes ended in a window (93 on average), 15 to 24% of the choices
  clipped (19), none not finite; its mid-run judgement (iteration 100) took 11.4 minutes on its own thread, its closing
  one 6.1. RUN 2 (geno_trainer_n13_portable.exe, DynaFlow+'s G1 attempt): 358 rounds in 15.0 minutes, 3,024,384
  decisions, the objective scored by regime (D20) - T about 4.1 a decision - about 2,850 chunks a round, falls every 5.1
  s over its last half (3.9 to 7.2). RUN 3 (geno_trainer_night11_portable.exe, the noise bar at seed 2): 111 rounds in
  its 9 minutes (its copy trimmed from 15 at 21:01, to end before the night - run 2's copy, read 8 s before the trim,
  kept 15), tracking 3.885, its closing judgement 4.6 minutes. The GPU after it: no power cap active, 2.97 s of software
  power capping counted since the driver began, 42 C. The night's own folders untouched (their dry_run folders from the
  morning's preparation, and nothing else). C13 ENDED at round 2,000 (151.8 minutes, 21:29): the day's six ablations are
  in.
- Dec 18, 22:28: THE THIRTEENTH NIGHT LAUNCHED - TWO RUNS OF 5 HOURS (Simon, 22:26: "Ok lets just run 2 longer
  experiments. 5 hour each. Try to learn as much as possible and resolve the most important question... make the
  decision and start the run"). THE DECISION: the two gates still standing between the plan and DF9, the one that
  needs hours first - RUN 1, G0's SCALE HALF (night13_full/01_gradient_database on geno_trainer_night11.exe: N4a on
  the minute and the 14 takes with their mirrors, 256 characters; does the exact gradient track a database a
  hundred times the minute and still reach the minute's success?), then RUN 2, G1's ATTEMPT
  (night13_portable/02_dynaflow_g1_attempt on geno_trainer_n13_portable.exe: does DynaFlow+'s chunk policy reach
  N4a's success by round 432?). G1's bar is read within its first hour, so a night cut short during run 2 still
  answers both; G0's needs hours. THE NOISE BAR (night13_noise) waits for a day. Each recipe's stop 5.0 hours, each
  bar read where it was written before the run (G0's at 3 hours, G1's at round 432), the hours past it a reading;
  each queue capped at 5.5 hours (run_thirteenth_5h.bat, beside run_thirteenth.bat), the GPU logged every five
  minutes. Launched at 22:28:31 through Explorer, as a double-click is - its process tree hangs from explorer.exe,
  not from the Claude app, whose update cut the tenth night. Not to be touched until it is read with Simon.
  THE NIGHT's COPIES (zig-out/windows/ninth) differ from the committed recipes and batch only in their first
  note's times - written 21:45 and 21:50 at first, where Simon's message came at 22:26 and the recipes changed
  at 22:28 - corrected here after the launch.
- Dec 19, 06:10: THE THIRTEENTH NIGHT READ. RUN 1 (G0's scale half; 5.11 hours, ended 03:35, exit 0): 6,617 rounds,
  about 22 a minute; tracking near 2.9, no gradient not finite all night. Judged on the minute's four clips: walk and
  run completed whole from round 302 on (0.99), the dance from 2,000 (0.967 at the end); THE GET-UP FELL at 11 of 12
  judgements (completed at 6,000 alone), its 18 starts losing 11 to 14 to round 2,000, then 2, 5, 8, 1 and 9 -
  where the twelfth night's minute alone held 1 or 2 of 18 and completed it whole. G0's scale half NOT YET PASSED by
  its bar. RUN 2 (G1's attempt), at round 4,044 then: G1 PASSED AT ROUND 432 EXACTLY - every whole clip completed,
  0.951, the starts 0.904 (2 of 60 falling); 70 of 85 judgements complete since; slower than N4a's control early
  (0.42 against 0.52 at round 48, 0.69 against 0.90 at 192), level by 432.
- Dec 19, 07:10: THE GET-UP's FAILURE IS NOT TRAINING's, AND NOT THE AVERAGE's. Training's own count says the minute's
  get-up almost never falls - every 546 to 1,092 s of its play from round 1,500, as on the minute alone - while the
  judge loses half its starts. `--judge-saved` (geno_trainer, new): a run folder's saved policy judged by the run's
  own judge, nothing trained - its slow average, then its live policy. Today's build refuses Dec 9's state file (its
  layout's magic), so run 1's final tracker file was judged (`start_from`): the average reproduced the night's
  judgement to the fingerprint (6b6f07f8f6808da0) and the number - the get-up 9 of 18 fell, whole 0.530 - and the
  LIVE policy fails the same: 10 of 18, whole 0.555. Next suspect: THE JUDGE's BOXES. A judge fleet is built on its
  one clip (`track.Judging`), so a tracker's targets are clamped into that clip's own rotation boxes; training clamps
  into boxes measured over all 36 clips - a policy trained on the database may lean on targets the get-up's own box
  cuts. `--judge-saved` judges the average a third way, in the training fleet's boxes
  (`lab.PolicyJudgeSettings.rotation_boxes`, null in every run's judgement): read next. A curriculum by training's
  returns would not see a failure training does not have - so the cross-clip curriculum waits for this answer.
- Dec 19, 07:30: D21 BUILT - THE POSE COMMAND FROM THE BODY's OWN POSE (`track.CommandForm.own_pose`; the pose forms
  now ask `CommandForm.byPose`). Each joint's numbers a move from where it stands at the decision's start, in its
  range's units: added to that pose's own command (`rbt.poseCommandsOf`) before the decision's ramp
  (`Fleet.askedAction` - in `step`, `decideRecorded` and `CharacterApart.decide`), so a command of zero holds the
  body; the decision's blend in the policy's own numbers; an episode's action before zero (`Fleet.actionBefore`,
  `actionsBeforeInto`, renamed from `appliedActionsInto`: the learner's first window, the judge, the probes); the
  device refuses the form (`trackingSettings`); the policy file's command code 2. The backward: the start pose's
  reach through its command (`rbt.poseCommandsOfBackward`, J_r(value)^-T on a ball) in `decisionBackward`, from the
  steps' share of the given's cotangent alone. CHECKS: `poseCommandsOfBackward` against central differences on a
  boxed ball off its center and a hinge (MUTATION: the left Jacobian for the right - red); DF2's decision test made
  a helper over both pose forms with the start's positions among its differenced inputs (step 3e-4: at 1e-4 the
  solve's f32 rounding left them 0.8% off in both forms), and a command of nothing arriving at every range's middle
  or at the start pose's own command - 3 of 3 with N1d's (MUTATION: the start pose's reach dropped - red, the
  positions' gradient changes sign: 12.65 against -18.38); DynaFlow+'s episodes begin as their form says, both
  forms, 2 of 2; its pose and look-ahead tests 4 of 4; lint clean; the robot tutorials re-synced (`doc-folds`;
  robots.html's `turnedFrameBackward` block named `pub fn`, a drift since Dec 18). ABLATIONS
  (examples/geno_lab/recipes/dynaflow_d21, the thirteenth night's run 2 - G1 passed - changed in one thing each, to
  round 432): 01 commanded from the own pose (its bar G1's), 02 from the ranges' middle (a reading), 03 the control
  at seed 2 (the noise bar). Dry runs: all three, 8 rounds, exit 0. They run after run 2 ends (about 08:40).
- Dec 19, 07:40: THE GET-UP's FAILURE WAS THE JUDGE's BOXES. `--judge-saved`, run 1's final tracker, its slow average
  judged in the training fleet's rotation boxes (measured over its 36 clips) where every judgement of the run clamps a
  tracker's targets into each judged clip's own: THE GET-UP 0 OF 18 STARTS FALLING, WHOLE COMPLETED AT 0.952 (in its
  own boxes 9 of 18, fell, 0.530) - and every whole clip completed: the dance 0.967, the walk 0.993, the run 0.989.
  The same weights, the same judge to the bit (the live policy in the clip's boxes again 10 of 18, 0.555, as before).
  So THE DATABASE DID NOT COST THE MINUTE's GET-UP: the run's judge cut targets the policy had trained to use - its
  training clamps in boxes wide enough for the takes' falls and rises, the get-up's own box is the minute's capture
  alone. By SuperMimic's success - every whole clip completed, 0.82 or more - G0's scale half PASSES at round 6,617
  read in the boxes the policy trained in; its bar's "within the 3 hours" waits for the checkpoints (`--policy`, the
  policy files of rounds 1,000 to 5,000 judged in the training boxes, next). Two consequences: (1) THE JUDGE's BOXES
  ARE A DECISION FOR SIMON (D22, to ask): a tracker judged in its training fleet's boxes - as DynaFlow+'s pose
  commands are since 12.6's 2a - or trained in each clip's own; on the minute alone the two differ little, on a
  database a great deal. (2) THE CURRICULUM's MOTIVE IS GONE: the failure it was to fix was the judge's; nothing
  here asks for hard-data focus before DF9.
- Dec 19, 08:12: G0's SCALE HALF PASSES BY ITS BAR, read in the boxes the policy trained in (`--judge-saved
  --policy`, run 1's policy files, the push probe off). The whole clips (dance, get-up, walk, run) and the get-up's
  18 starts falling: round 1,000 all completed - 0.905, 0.608, 0.977, 0.973, mean 0.866 - 3 falling; 2,000 all
  completed, mean 0.924, 0 falling; 3,000 THE GET-UP WHOLE FELL (0.134; the others 0.934, 0.982, 0.983), 2 falling;
  4,000 all completed, mean 0.957, 0; 5,000 all completed, mean 0.973, 0; 6,617 all completed, mean 0.975, 0. THE
  MINUTE's SUCCESS FIRST AT ROUND 1,000 - about 45 minutes, within the bar's 3 hours (round 3,960 there: 4,000 holds
  it) - against round 500 on the minute alone: the database costs about twice the rounds, and the minute keeps its
  success while a twelfth of what is trained, in five checkpoints of six. Read beside D22 (the judge's boxes, to ask).
- Dec 19, 08:27: v9 WRITTEN, A DRAFT (Simon: "Look at our current plan and improve it and make it more complete. Focus
  it on the ideas you think are the most important, and have real chance of moving the state of the art"). Run 2 ended
  first on Simon's word ("I think we can end the run early"): its stop file at 08:14, finished at round 7,152, 245
  minutes, exit 0. v8 archived whole (`archive/robotgpu_plan_v8.md`). Read for it: v8, `dynaflow_plan.md`,
  `nablamimic_plan.md` with `nablamimic_study.md`, and every note on the four ideas Simon named (v4 to v8, the
  annexes). v9 restates both papers' claims and what reproducing each means here, adds A1 (every trained clip judged,
  ∇Mimic's own measure), and places the work under five bets - A exact gradients at scale, B DynaFlow+ through the
  exact adjoint (G2 to G4), C one pass (the shortcut or an improved mean flow through the physics), D the true physics
  at play time and learning from it, E many time scales - the skip world model parked with its wake conditions. Five
  decisions open, D22 to D26, asked one at a time; tonight's runs proposed (D24). Nothing built before Simon's go.
- Dec 19, 08:46: D23 DECIDED (Simon: "DynaFlow+ generation leads, as you recommend"): (a) - bet B leads; A's measure
  and speed beside it by day; C after G2's first reading; D with G6's probe; E with G3. D22 asked next.
- Dec 19, 09:08: D22 DECIDED (Simon: "A"): (a) - a tracker judged in its training fleet's boxes (T1 today). D24
  asked next.
- Dec 19, 09:27: D24 DECIDED (Simon: "Maybe A. But also, be ambitious today"): (a) - tonight D21's ablations,
  generation's first reading from the own pose, and the value tail's in the chunk learner (N4a's critic in its place
  if not ready). Today's list made ambitious, tonight's needs first (section 4, T1 to T10). D25 asked next.
- Dec 19, 09:32: D25 DECIDED (Simon: "shortcut first, mean flow beside it on the toy"): (a). D26 asked next.
- Dec 19, 09:37: D26 DECIDED (Simon: "A"): (a) - LAFAN1 whole, fetched by Simon into zig-out/windows/ninth/lafan.
  Every decision answered; the five listed back for Simon's agreement.
- Dec 19, 09:40: v9 FINAL (Simon: "Agree, final, go"). Building from T1 (section 4), tonight's needs first.
- Dec 19, 10:05: T1 to T3 DONE (the push first, on Simon's word: 6c3dad60, both sessions' work). T1 - D22 in the
  judge: a tracker's judge fleets clamp into the training fleet's boxes, the SuperTrack judge's and DynaFlow+'s alike;
  `--judge-saved` keeps a judgement in each clip's own boxes (`judges_in_clip_boxes`), for reading old runs as their
  judge did. T2 - B3, THE DEVIATION END: `track.Task.drift_end` (off by default), the root that far from its
  reference's ending an episode under SuperMimic's fall - in the episodes' rule (`taskTermination`), not in a fall
  (`fallTermination`, what `Fleet.fallen` counts); DynaFlow+'s recipe `deviation_end`. CHECK: two fleets under the fall
  rule, a root moved 0.7 m sideways - the episode ends at a deviation end of 0.5, not without one (1 of 1). MUTATION:
  the end ignored - red. B2's carry-on (the critic's weights a block of the run's file) left for after tonight's
  needs: tonight's runs start fresh; a queue's restart of a critic run would be refused. T3 - TONIGHT's RUNS written
  and dry-run on geno_trainer_n14.exe (this morning's tree): D21's four ablations (04, the control at seed 1 again,
  added - D22 changed the control's judge, so the noise bar needs both seeds judged alike), generation from the own
  pose (`judge_generation`, the deviation end at 0.5), and the same with the critic; `run_fourteenth.bat` with its GPU
  logger. Every dry run 8 rounds, exit 0; the critic valued and fit, each clip generated free and with its sites.
- Dec 19, 10:20: T4 AND T5 DONE. T4 - A1, EVERY TRAINED CLIP JUDGED WHOLE (`lab.JudgeSchedule.every_trained_clip`,
  off by default; `judgeEveryTrainedClip` in geno_trainer): past the judged clips, each trained clip - their mirror
  images, a database's takes and theirs - played whole from its first frame by the judged policy in the training
  fleet's boxes, each a "<label>/whole" row of judge.csv (no starts row of its own, so the minute's readers - the
  success, the collapse alarm, scripts/geno_judge_table.py - pass over it), then one line: how many of every trained
  clip completed whole, their mean normalised return, SuperMimic's bar met or not. A dry run takes its path too (its
  schedule kept the switch). CHECK: N4a on the minute with mirrors, dry-run - the four mirror images judged whole and
  the line over all eight clips (0 of 8 completed, 0.154: eight rounds' policy). T5 - E1, MANY TIMES AHEAD: the
  recipe's `times_ahead = .{ 4, 8, 16, 32 }` (0.13 to 1.07 s), each time its own mask (F5, built) - the generation
  recipe dry-run with it, trained and judged from noise with every site given, exit 0; the far times dropped more
  often is left for G3's work.
- Dec 19, 10:30: T8 - B5, THE FLEET's FEATURES THROUGH THE CHUNK LEARNER. DynaFlow+'s trainer now tells its fleet the
  training before each round (`track.Fleet.tellTraining`, as N4a's trainer does): its hours and the recent rounds'
  ended episodes (N4a's `RecentRounds`), so pushes that wait for the take-off or open along the clock's line begin
  and open here too, the round they begin said. `fleetProblem` refuses only skips and blends now (a chunk's X_1 is
  read at its first decision); its test changed with it (1 of 1). CHECK: the generation recipe dry-run with the
  foundation's pushes (0.5 a second, 0.5 to 5 m/s opening over 1.5 hours), its fallen starts and its aftermath - 8
  rounds, judged, exit 0. Left: a check that the fallen starts and the aftermath walk back right in the chunk's window
  (G6's work).
- Dec 19, 10:46: PUSHED 5698e328 on Simon's word ("yes, commit and push both"): this session's files and the flow page
  session's, at its green point, each staged by path (the sharing rule since this morning: never the whole tree).
  TONIGHT's TRAINER rebuilt from that commit, the tree clean (`geno_trainer_n14.exe`), and all six runs dry-run again
  on it: 8 rounds each, exit 0. run_fourteenth.bat waits for Simon's "go" at 22:00.
- Dec 19, 11:02: B4 COMPLETED FOR G2's MEASURE - GENERATION FROM MANY NOISES (`Recipe.generation_rollouts`, off by
  default; `Run.judgeGenerationRollouts`): at each judgement, beside the one start a clip `judge_generation` plays, that
  many characters a judged clip from noise at once, free, each its own noise, watched 10 s - how many never fell (the
  judge's count over their first episodes) and every rollout's poses against the clip's (coverage, density). CHECK:
  dry-run at 8 a clip - "dance generated from 8 noises (free): 0 of 8 never fell" (eight rounds' policy), coverage and
  density said. TONIGHT's GENERATION RUNS take it: 8 rollouts a clip (32 a judgement), judged every 144th round (G1's
  432 among them), their queues 4.5 hours so the judging cannot cut the three hours of training. Tonight's trainer
  rebuilt with it before the flow page session's kit edits (it waited, on this session's word), every run dry-run
  again, exit 0.
- Dec 19, 11:16: B2 COMPLETED - THE CHUNK LEARNER's CRITIC CARRIED ON. A run with the critic on keeps it in its file:
  one block, `dynaflow_critic` (`robot_dynaflow_trainer.KeptCritic`) - its fits, then its network's numbers
  (`robot_critic.ConditionCritic.copyNumbers` / `setNumbers`: the ten tensors end to end, no allocation; every pass
  reads the network's own tensors, so setting them sets all three) - laid out for the network's shape. `Run.carryOn`
  reads it with the rest, before anything is written; a file without it is refused (`error.CriticNotCarried`, said by
  the trainer as "written with the critic off, or before the critic was kept"); a run without a critic leaves a file's
  unread. Not carried: the critic's Adam moments and its shuffles' stream (as the policy's optimiser). CHECKS:
  robot_critic's "a critic carried on" (a shaped critic's numbers set into a fresh one of another seed: every value
  and gradient to the bit, the two apart before); robot_dynaflow_tests' "a run with the critic on carried on" (two
  rounds, the file; a second run refused by the same run's file without the block and left fresh, then carried on:
  the critic the first's to the bit, fits 2); the run carried on without a critic still passes - 3/3. MUTATION: the
  carry-on's `setInto` dropped - the run-level check red on its own line (0/1). Lint clean tree-wide (two of these
  files' findings had blocked the flow page session's builds for a few minutes; fixed on its word).
- Dec 19, 11:33: T6 BUILT - D1, BEST OF N, AND D2, THE RETURNS' PROBE GENERATING. D1: `learner.ActorSettings.candidates`
  (1 by default - today's actor, unscored): at each of a character's chunk starts, N chunks from N noises of its own
  (the noise counter advancing a candidate), each rolled on the sampler's copy and scored by `ChunkSampler.chunkScore`
  - minus the mean over the chunk's decisions of the copy's loss fraction of SuperMimic's fall
  (`rbt.lossFraction(err, fleet.fall_limits)`: 0 at the reference's root height and lean, 1 where the fall fires),
  against the reference the copy's drive aims at; minus infinity where its physics broke - and the best played. It
  reads the reference only as the judge's fall does (the height and the lean), never a site the condition did not
  give; the critic's value at the chunk's end is NOT in the score yet (the judge's actor has no critic - D1b, once a
  run's file carries one to the judge). D2: `Recipe.return_candidates` (a list, empty by default) - at each judgement,
  the returns' probe (`track.probeReturns`, no drifted starts: `returns_probe`) on each judged clip, played by the
  policy generating (t0 = 0, five Euler steps, every site given - the keypoints home's) once per count
  (`Run.probeReturnsGenerating`), said a kind a line ("the policy generating, best of N") and kept in returns.csv as
  "<clip>/best of N" (read back on a carry-on). The tracker's summary lines now come from one function
  (`sayReturnSummaries`). CHECKS: the DF8 actor check passes unchanged (one candidate: the sampler's chunks to the bit);
  new "the chunk actor, best of N" - four candidates made apart by the sampler and scored on the copy, the actor's
  first actions the best's to the bit, four noises a character, the scores apart (0.0009 and 0.0012), the fleet's
  character untouched - 2/2. MUTATION: the worst kept - red on its own line (0/1). DRY RUN (the generation recipe with
  `return_candidates = .{ 1, 2 }`, a scratch trainer, tonight's untouched): exit 0, every clip's fallen, blended and
  twin lines at best of 1 and 2, 84 s for the queue. COST, ESTIMATED: at N = 32 a few minutes a clip - too much at
  every judgement; the reading belongs to a saved policy (D2's judge-saved, next) or a run's end.
- Dec 19, 11:45: D2's READING OF A SAVED POLICY - `--judge-saved` ON A DYNAFLOW+ RUN (refused until now): the policy
  the folder's own file carries the run on to - or its recipe's start_from, or `--policy=<chunk_policy.znet>` read in
  their place - played generating in the returns' probe on each judged clip at best of the recipe's
  `return_candidates`, or 1, 8 and 32 where it lists none (`judgeSavedDynaFlow`); each kind said, nothing written.
  CHECK: the D2 dry run's folder read so - "carried on from round 8 ... at best of { 1, 2 }", every clip's lines, the
  folder untouched; its walk lines the dry run's own final judgement's to the digit (the same policy and seeds read
  again). TOMORROW's USE: tonight's N14-2 and N14-3 policies read at N = 1, 8, 32 - bet D's bar (N = 32 fifteen points
  above N = 1 on the fallen starts' return) - minutes a policy, by day.
- Dec 19, 12:05: T7's C(a) BUILT - THE SHORTCUT ON THE CHUNK LEARNER (DF13; D25's first form). `learner.Shortcut`
  (`Options.shortcut`, the recipe's `.shortcut = .{ .share, .levels = 3, .weight = 3 }`, off by default): each window,
  a share of the characters JUMP - each of their chunks drawn on the toy's ladder (a jump D = 2^-level, t on its grid,
  t + D at most 1), its row X_t told D (F2's slot), and its squared term's target X1* in X_1's place (F3): where the
  slow average's two half jumps land, each its chunk at the point - told D/2, or 0 at the ladder's smallest jump -
  rolled on the copy (`ChunkSampler.shortcutTarget`: X1* = X_t + (1 - t)(X'' - X_t)/D). A jumping chunk is played and
  walked back as every other - the jump's loss is the squared term through the physics - never scored by N4a's
  kernels, and drawn `weight` times in the regression (`makeDrawOrder`; without one, every draw as before). A target
  whose roll broke leaves its chunk an ordinary one, counted. The sampler tells each step its size where asked
  (`SamplerSettings.tells_jump`: one jump of 1 from the noise); the recipe's `generation_jumps` judges the generation
  rollouts again so (DF13's measure: one jump's coverage against the five steps'). The sampler's section moved above
  the learner's (the learner holds one: declarations before use). CHECKS: "the shortcut's target" - against the same
  made by hand from public calls (each half rolled on a fresh copy), to the bit, X1* 4.8 from X_t; "the shortcut in
  the learner" - share 1, one chunk a window: every chunk jumped, on the ladder and its grid, its row's times and jump
  to the bit, three draws a chunk, the target no longer the reference's chunk (4.4 from it); the 16 other learner
  checks unchanged - 18/18. MUTATION: the target never put in X_1's place - red on its own line. DRY RUN (the
  generation recipe, share 0.25, `generation_jumps = 1`): exit 0; "149 of the 738 chunks jumped, 0 played as
  ordinary"; generation said at 5 steps and at 1 step told its size; 8 rounds in 0.2 min against 0.1 (the teacher's
  rolls). NEXT FOR IT (THIS WEEK, a night): fine-tune N14-2's policy with the shortcut (DF13: from a trained policy),
  read one jump's coverage against K = 5's - the bar 0.8.
- Dec 19, 12:25: T7's C(b) - THE IMPROVED MEAN FLOW THROUGH THE PHYSICS, ON THE TOY: RED, in both forms.
  `zimrrl.ShortcutTarget.mean_flow`: the toy's jumping rows (the shortcut's 16 a step, its ladder 1, 1/2, 1/4, weight
  3) each pulled to the clean point one jump of D must aim at to land at X_t + D V, V = v + D du/dt (the mean flow's
  identity in our forward time, u(z_t, t, t + D) = v + D d/dt u along the flow), du/dt differenced from the slow
  average's rollouts along (v, 1), the jump's end held - ahead by eps = 1e-3, behind by min(eps, t): central where t
  allows, forward at t = 0 - three teacher steps a row (`meanFlowTargets`). The quick checks pass (the policy's
  gradient through it against differences). THE READING, seed 2612, beside the shortcut (two halves: one jump follows
  61 and 70 at 20,000 steps, DF0's checks passing - green as Dec 17): v THE SLOW AVERAGE's OWN (the improved mean
  flow's) diverges at once - tracking 3.7 m at 5,000 steps (the shortcut's 0.035), 1e20 m after; v THE DATA's (the
  first mean flow's, `mean_flow_data_velocity`) holds to 5,000 steps (tracking 0.08 m, the one d = 0 step through the
  disc 196 of 200, five steps following 15 and 33) and diverges after (2.7 m at 10,000, thousands of metres on). READ:
  the target is unbounded where the shortcut's is not - D du/dt at D = 1 multiplies a derivative of a moving,
  untrained teacher, and the student can only chase it through the physics, the tracking windows' shared network
  breaking with it. The shortcut's target is two of the teacher's own rollouts, bounded by construction. NOT TRIED
  (the next if C(b) is taken up again): MeanFlow's adaptive weight (1 / (|error|^2 + c)), weight 1, the small jumps
  first, a share of rows with no derivative. The slow check is now a MEASUREMENT (-Dslow-tests -Dtest-report, both
  forms); the shortcut's stays a check. D25's form stands: THE SHORTCUT is the one pass (C(a), built on Geno).
- Dec 19, 12:25: T10 BUILT - D3, SELF-TEACHING. `learner.SelfTeaching` (`Options.self_teaching`, the recipe's
  `.self_teaching = .{ .share, .candidates = 8, .steps = 5 }`, off by default): each window a share of the characters
  (never a jumping one) take as X_1 the policy's own best generation where they stand - `candidates` chunks generated
  from noises of their own (`Learner.selfTeachingNoise`) by the slow average under the chunk's condition (t0 = 0,
  `steps` Euler steps), each rolled on the copy and scored by best of N's score (`ChunkSampler.rollScored`: the roll,
  its blocks read from the character's root, and the fall's loss fraction in one pass; `chunkScore` is its score
  alone now), the best's rolled states in the reference's chunk's place before the row reads it - and are never
  scored by N4a's kernels (`chunk_own_target`). CHECK: "self-teaching" - every character self-teaching, three
  candidates of two steps, every site given (`MaskDraw{ keep = 1, none_given = 0 }`): made apart before the round -
  each candidate's noise, a sampler of the test's own, a hand roll on a fresh copy, `chunkScore` - the target each
  character played after the round is the best's to the bit, 4.4 from its reference's; the other 18 learner checks
  unchanged (DF4's numbers the same to the digit) - 19/19. MUTATION: the best never put in X_1's place - red on its
  own line. DRY RUN (the generation recipe, share 0.125): exit 0, "80 of the 731 chunks taught by the policy's own
  best of 8, 0 kept the reference's"; 8 rounds in 0.8 min against 0.1 - forty rolls a self-taught chunk: its share
  must stay small, or the candidates few.
- Dec 19, 13:45: T9 BUILT - A5, NEWTON's ANSWERS KEPT ON THE DEVICE (C5's first lever, its shape settled Dec 18). A
  simulator made with `SimShape.keeps_newton_answers` (`Counts.keeps_newton_answers`, the counts' padding word)
  keeps, at each recorded physics step, what `newtonStore` left - the accelerations (the answer and the next warm
  start) and the joint forces, and each row's force, residual and weight, beside the flags the record already kept
  (`keep_step_taken`; five arrays of two new kinds, sized only when kept) - and its walk's forward again puts them
  back where the solve would run (`restore_newton_answer` in `forward_again_kept_program`, the rows still made and
  projected): `decision_step_backward_kept_program`, chosen by the host and the twin alike. The trainer takes it
  from the recipe (`lab.SuperTrackLearner.keeps_newton_answers`, a trainer's setting: the resident's options are a
  state file's, and stay as they are). CHECKS: the twin's window walked back against the CPU fleet's window, to the
  bit, for the tracker and the pose command, each solving again and with the answers kept - 1/1; the layout's
  classifier (the arrays with the step record's); the kernels' WGSL. MUTATION: the accelerations not put back - red
  on its own line (a choice's gradient -0.1901 against -0.1689). ON THE RTX 5060 (the device teacher's recipe, 256
  characters, 32 decisions a round, 8 rounds, no probe): the policy after 8 rounds the same to the bit, solving again
  or kept (its weights' fingerprint 591a8ae0e579347b both, and the earlier build's); each round's physics phase - the
  window acted and walked back - 3.24 s solving again, 2.38 s kept (-26%), the round 3.52 s against 2.67 s: with the
  forward about 1.41 s (Dec 18: the walk 1.3 forwards), the walk from about 1.8 s to about 1.0 s - 0.7 forwards.
  MEMORY: 47,232 floats a world more at 32 decisions - the desktop trainer's world arena raised to 1 << 26
  (256 MB; at 1 << 25 the kept run was refused, `WorldStateTooSmall`). NEXT LEVERS: the rows kept compactly (a step's
  own rows, not the capacity's - most of the 47,232 is empty rows); a workgroup a world in the backward's kernels
  (`per_world` today); the forward's own solve.

- Dec 19, 16:37: THE DEEP REVIEW (Simon: "Review deeply. Find bugs, ways to improve"). Four read-only reviewers -
  the A5 device change, the learner's additions, the trainer and its judges, the own pose with B3 and D22 - each
  finding read again in the code before a fix. FIXED: D22's other half (the learner's own actor and its student were
  judged in each clip's boxes: `learner_fleet` takes the snapshot's boxes); SuperTrack's `--judge-saved` wrote its
  judgements into the run's judge.csv, recovery.csv and returns.csv and cleared its stop file (the judgement's folder
  is null now: nothing written); DynaFlow+'s `--judge-saved` carried the run on first and so refused tonight's critic
  run, whose file keeps no critic (it reads the policy alone now, says the file's own round, refuses trackers); B5's
  pushes counted every ended episode a failure - a clip's end, the cap - so seconds to failure never passed 10 s
  (`RoundMeasures.lost` feeds them; the round line says ended, lost, fell); the lab's returns table pooled the best of
  N lines with the plain probe (`ProbeWay.generating`, in no tracker's row); the shortcut and self-teaching under
  `.kernels` threw their targets away unrefused, and the round's l counted their chunks (refused; left out); best of
  N's candidates moved the noise counter N a chunk (now one; candidate 0 a single candidate's draws, the others on
  split streams - N against 1 on common random numbers); the counter could overflow (wraps); `generation_jumps` off
  the ladder and more than 8 levels (refused); the critic's shape reported as the policy's (`CriticShapeDiffers`);
  `every_trained_clip` and `keeps_newton_answers` ignored where nothing reads them (refused); the restore's two
  guards (nothing without the flag; the accelerations not a number where the step's rows were made otherwise); five
  docs. ADDED: F3's `from_window`. CHECKS: lint clean over the tree; the trainer and the kernels' WGSL built; the
  learner's file 149 of 150 (1 skipped), among them - the recipe's refusals (own targets under `.kernels`;
  `generation_jumps` 3 and 8 refused at three levels, 1, 2 and 4 taken), the round's terms empty where every chunk
  jumps, F3's windows (none before 144 at a share of 1, the same draws after it at a half), best of N's test on the
  candidates' streams; the twin's window against the CPU fleet's to the bit, tracker and pose, solving and kept, the
  guards in place - 1/1; the lab's report with a best-of-8 line beside the plain probe (the standing row still two
  starts, one back) - 6/6. ON THE RTX 5060, A NEW DEVICE CHECK ("robotgpu kept walk", the device suite's coverage
  needed it: `restore_newton_answer` had no device dispatch): one window of three decisions taken and walked back on
  two simulators, one keeping the answers and one solving again, each array read at its own layout's place -
  every output to the bit, the kept one's restore dispatched and the solving one's not - 1/1 (116.6 s, pipelines
  included). NOT DONE: no mutation of these checks yet (the push came first) - each a follow-up; the device suite
  unfiltered (its coverage line) not run. READ, NOT FIXED (4.4's F1, F2, F4 to F6): a deviation end is valued as a
  truncation; own targets in the critic and the world positions' term; D2's cost a judgement; the order of a
  judgement's files. FOR TONIGHT: none of it touches the night's binary (558ba071); B3's rule is the same in both
  generation runs, so their A/B stands. AND THE A5 ENTRY's MEMORY corrected: 47,232 floats a world kept (64 steps of
  2 x 75 + 3 x 196), not 57,000; a device teacher has no candidates; its record about 100,000 floats a world by its
  arrays (not measured). 4.5's N15-1 and N15-2 start from scratch (Simon's Dec 6 rule), the switches from window 144.

- Dec 19, 17:25: THE REVIEW's FIXES CONTINUED (Simon: "Lets work on making our code perfect"). THE MORNING's CHECKS
  MUTATED, each red on its own line: from_window always begun; the round's terms with the own targets' chunks;
  candidate 0 on a split stream (red on DF8's actor test - the best-of-N test passed it, its best was candidate 1:
  DF8's pins candidate 0 to a single candidate's draw); the `.kernels` refusal removed; the generating lines pooled
  with the plain probe; on the RTX 5060, the accelerations not put back (the kept walk 589,989 epsilons off). BUILT,
  EACH CHECKED AND MUTATED: F1 (`Recipe.deviation_terminates`: the flagged rows, `Window.pieceEndValue` - 12 ends lost,
  none fell, 12 rows flagged; the N4a window's flagged piece's last target lower by the constant at its discount and
  survival, no other row moved); F2's first half (the critic leaves out the own targets' rows - every one jumping, no
  row taken); F4 (best of N at the run's last judgement, one function with `--judge-saved`'s); F5 (the policy's file
  saved last; `lab.appendRowsThrough` - a log carried on from its third round); F6 (the guard fired by a corrupted
  record - on the second decision's step: the window's first step feeds the window's start alone, which no choice
  reads; without the guard the walk gave finite, wrong gradients); `--judge-saved --policy`'s line; four swallowed
  docs back. R5 END TO END: the review's trainer on a copy of the critic run's dry run, written by the night's own
  binary without a critic block - the policy read, its round 8 said, best of 1 probed, every file the same to the
  byte. MEASURED (D29, open): the get-up clip's judge falls at a root 0.118 m off its reference's where training's
  rule says 0.243 m. THE ZIG CACHE CLEARED on Simon's word (85 GB; nothing built in this checkout then - Bob's build
  ran in its own folder): 178 GB free. Charlie fast-forwarded main to 47c172dc meanwhile; none of these files.

- Dec 19, 18:55: F2b BUILT (Simon: "Whats next"; the night's launch waits for his word). A chunk aimed at a target of
  its own aims ALL of l there: the world positions term too, which still pulled toward the clip's reference. THE
  ALGEBRA: two half jumps of D from X_t, each moving its point toward its half's X1-hat, then X1* = X_t + (1 - t)
  (X'' - X_t) / D - X_t's part cancels: X1* = a A + b B, a = (1 - t - D) / (2 (1 - t - D/2)), b = (1 - t) / (2 (1 - t
  - D/2)), a + b = 1 (`learner.ShortcutWeights`; all of B where the jump ends at t = 1). So where X1* puts the bodies
  is a posA + b posB of the halves' rolls, which the samplers now keep (`ChunkSampler.rolled_positions`, from the
  look-ahead's and the scored roll's states); self-teaching's is its best's roll. `ChunkTerms.aimAtOwnTarget` takes the
  blocks and the positions together; `startChunk` aims at the reference again. l now comes in its parts
  (`dynaflow.TermParts`: `squaredTermOfState` and `auxTermsOfState` return them, summed in the old order - the
  reference chunks' T the same to the bit), and the round reads the own targets' (`RoundMeasures.jump_parts`,
  `.self_taught_parts`, on the shortcut's and self-teaching's lines). CHECKED: X1* against a A + b B within 2.6e-7 (a
  quarter and three quarters), the positions to the bit by hand; a hand-made gap - |delta|^2 0.0169 at a decision,
  four times it at the next, 0 against the reference he stood on; the learner's X1* root in the world on the aimed
  root; the best's positions to the bit; the parts by hand; the DynaFlow+ suite whole (153 of 155, the two
  report-only skips). MUTATED, each red on its own test: the measure aiming at the reference; a begun chunk keeping
  the aim; the weights swapped; the halves' positions swapped; the look-ahead keeping no positions; the best's
  positions not kept; the two kinds read as each other. FIRST READING (an untrained policy, one window): the world
  positions 0.1% of the own targets' l, the squared term 83%, the rate 17%.

- Dec 19, 19:20: B4b BUILT - G2's PROBE MADE G2's. A free generation follows no clip, so each rollout's reference is
  HELD at its start frame (`Fleet.Options.reference_held`: the playhead at speed 0 - the fleet's clock had a speed
  already): no clip's end comes, and the fall is SuperMimic's against the standing frame the rollout began from - the
  fall absolute. Refused beside the servo's feedforward, a drawn speed, skips or blends; a held judge keeps its
  caller's cap (`track.judgeOptions`). Starts where the reference stands (`track.standingStarts`: 0.8 of the highest
  head, the returns' probe's share, a decision before the clip's end - the get-up stands at 262 of its 1,080 frames).
  G2's plays (`RolloutPlay`): five Euler steps watched 20 s; one step, coverage's measure; five steps each pushed 3 m/s
  at 4 s - every rollout its own direction, given by the probe (`Fleet.push`), not the fleet's schedule - watched 8 s;
  no deviation end. A line a play, then G2's three numbers in G2's words (`G2Reading`). CHECKED: the held reference at
  its start frame after three decisions, its bodies the frame's to the bit and at rest, no clip's end where the
  playing reference reached it; a held judge capped at two decisions ends every episode at the cap; the standing
  starts by heights read apart, the dance's last start the last that leaves a decision; G2's numbers by hand. MUTATED,
  each red on its own test: the drawn speed played; the clip's cap kept; every frame a start; the clip's last frames
  given (green on the get-up, whose last frames lie - caught on the dance, which stands to its end); the push counted
  as G2's own. DRY RUN on tonight's generation recipe, copied (`zig-out/windows/ninth/b4b_check`; the release trainer
  from the tree; 55 s): each play's line and G2's - 0 of 32 never fell in 20 s, coverage 1.04 then 0.98 times the
  one-step's, 0 of 32 stayed up - an untrained policy's, every rollout down before its push. For B6: G2's 200 is
  `generation_rollouts = 50` over the four clips.

- Dec 20, 08:50: THE FOURTEENTH NIGHT READ, R1 TO R4 (Simon: "Yes, start the morning read"), and D27 DECIDED.
  R1 WHOLE: launched 23:02 (every branch at 3bd0c8db, on Simon's word), every queue ended by itself, exit 0 - D21's
  four at 00:23 (about 20 minutes a run), N14-2 at 03:38, N14-3 at 06:42. No sleep, wake, restart or shutdown in the
  system log; Windows Update installed the app runtime's packages (02:44) and Defender's definitions (04:04), no
  restart wanted. The GPU at 58 C at most, the runs CPU-bound. R2 (D21, round 432, on the starts): the tracker at seed
  1 0.914 (2 of 60 starts fell; the wholes 0.951 - G1 again), at seed 2 0.906 (3 fell; 0.948) - the two seeds 0.01
  apart at 432, 0.14 at most along the way; the ranges' middle 0.497 (17 fell), still rising steeply (0.395 at 384);
  the own pose 0.300 (23 fell), flat (0.301 at 384). R3 (N14-2, the own pose with the deviation end): its one
  difference from D21's own pose is the deviation end (0.5 m) - 0.525 at 432 against 0.300; then 0.719 at 1,584,
  0.846 at 2,592, 0.827 at the end (4,255 rounds); tracking learned in the form, about six times slower than the
  tracker. GENERATION DID NOT LEARN TO STAY UP: 0 to 3 of the 32 rollouts never fell in 10 s, 0 at the end; coverage
  0.011 to 0.030 - the probe the old one, from each clip's first frame and against its moving reference. R4 (N14-3,
  the critic on): 2.6 times fewer rounds in the three hours (1,605); behind at every equal round (0.424 against
  0.525 at 432, 0.575 against 0.719 at 1,584); its ends valued 222.47 against the window's constant 221.54 - it
  learned the constant. D27 DECIDED: the ranges' middle, with the deviation end (section 6); D27's side check and the
  form's first reading with the deviation end in tonight's queue (4.5). R5 running: `--judge-saved` now plays G2's
  probe first (`sayG2Rollouts`, one function with the run's judgement; 50 rollouts a clip, G2's 200), then best of 1,
  8 and 32, on copies of the two runs' policies (`zig-out/windows/ninth/r5_read`, their files hashed before).

- Dec 20, 09:30: R5 READ, AND THE PAPER STUDIED AGAIN (Simon: "Study again dynaflow+ and find all differences between
  our setup and theirs. Are they all justified? Improve the plan for today"). R5 (`--judge-saved` on copies of the two
  generation runs' last policies, every file the same to the byte after): G2's probe first - 0 of 200 rollouts stood
  20 s on either policy, the fall against the standing frame each began from, so the night's falls were real; best of
  1, 8 and 32 on the fallen starts - none got up on the dance, the walk or the run, the get-up's single start got up
  in about 5 s at some counts: bet D's bar (N = 32 fifteen points above N = 1) far off. AND A FLAW OF B4b's FOUND:
  coverage 0.25 to 0.83 with every rollout fallen - the starts spread across each clip put the clip's own frames into
  the generated poses (the paper starts every rollout from one standing pose and pools the dataset). THE PAPER: its
  text extracted locally (no PDF tool on the machine: the streams inflated by zlib, the text operators read), every
  difference written down with a verdict in `dynaflow_vs_paper.md` - two WRONG (B4b's starts and pooling; the
  deviation end's doc), the suspects the decision filter (0.25: on the pose path the whole motion lags), the flow
  times (half in [0.95, 1) against U(0, 1)), the window (11 chunks against the paper's 4, which D4 had chosen), which
  chunks learn (the paper's first chunk alone, the later ones lookahead), and the objective's form (the paper's value
  predicts the cost at every step; ours the survival sum with beta, its critic the constant). The plan revised: 4.4's
  P1 to P3 first, 4.5's ladder of the cheap suspects for tonight (D28), D30 and D31 this week. An uncommitted change
  of this morning is replaced by P1: a second's wait before the coverage reads a rollout - the paper's protocol makes
  it needless.

- Dec 20, 09:40: D28 DECIDED (Simon: "Yes, run the ladder tonight"); P1 TO P3 DONE; THIS SESSION THE AGENTS' LEADER.
  Simon, mid-morning: "Note that you are the leader. 3 other agents are working on this machine ... Your work is the
  priority. Inform them, make sure the coordination between you is smooth" - the rules in `claude.md`'s section "THE
  LEADER" (its work first, its files after asking, long or GPU jobs posted and OKed, every branch synced by 21:30),
  told to Charlie and the two Bobs and agreed by each. Found the same hour: the agents' folders are worktrees of one
  repository, and a merge run in main's checkout (09:22, the asset session's sync script) changed
  `src/character_flow.zig` under the trainer's release build as it compiled - so a new rule: only this session runs
  git in `C:\dev\zimr`; the others send "ready: <branch> <sha>" and it fast-forwards main when nothing of its own
  builds. The trainer built again on the still tree (b6c5245f, 09:28). Charlie's `readTake` split (fd3a9476) proved
  harmless to tonight: the four minute takes' MD5 digests measured with `readTake` as it was at c2790470 are its
  test's expected values (b842849d). P1 to P3 (4.4): G2's probe from one standing pose with the clips pooled (dry
  run: 32 rollouts from the dance's frame 1, every one fallen, coverage 0.000); the deviation end's doc; the four
  recipes. THE DRY RUN IS DETERMINISTIC: the control's twice on one binary differed only in the minutes columns.
  Tonight's trainer is that 09:28 build (`geno_trainer_n15.exe`, sha256 8186b5e41b3e342d...), as the fourteenth
  night's was its morning's: nothing tonight needs lands after it, and the day's other work stays out of the night.
  NEXT: D30's design worked out in our window - the paper's rollouts run on through a fall, ours end an episode at
  one, so a cost objective there must value a fall's end or falling turns cheap - then D30 asked; D29 waits beside.

- Dec 20, 10:28: D30 STUDIED (Simon: "Continue with D30's design"), written in section 6.2. Found: N4a's survival
  objective and the paper's cost are one objective - J = beta / (1 - gamma) - G, a fall priced at beta a decision ever
  after - and the critic's shortfall is the paper's cost-to-go in units of its ceiling; the critic LEARNED (below the
  window's constant in 90% of N14-3's 1,605 rounds, by 18.8 early and 1.7 late; its fit's loss halving within each
  round), so this plan's "it learned the constant" was wrong - corrected here, in 4.6 and in `dynaflow_vs_paper.md` B6
  and B7. The one substantive difference left: where V enters the POLICY's loss - the paper's lambda-return at every
  state, ours the lambda = 1 case, V at the window's end alone through 33 decisions of contact. A corollary for D31:
  one walk back gives every decision its own lambda-return's gradient, divided by c_j = prod gamma lambda (1 - d_i).
  The paper (v1) names gamma and lambda without values. D30 asked, (a) recommended: the lambda-return behind a switch,
  today's objective its lambda = 1 case, the critic's explained variance said every round.


- Dec 20, 12:22: D30a BUILT (Simon: "Publish is done, go ahead with D30a", then "Land Bob's branch and continue with
  D30a") - the policy's objective a lambda-return behind `policy_lambda` (4.4's D30a: the weights, the values at every
  decision's start, the walk, each decision's own return, the critic's explained variance, the switch), every piece
  checked (4.4). FOUND ON THE WAY: the critic of a dry run explains about 70% of its own targets' spread within a few
  rounds - it carries signal, so the lambda-return has something to read; and a linear value is too weak a stand-in to
  test where the walk reads V (a mutation went green until it was quadratic). Tonight's trainer stays this morning's
  build; the switch's night is tomorrow's, against the ladder's best form, the critic on, with and without it.

- Dec 20, 13:40: G2V BUILT (4.4) - generation can be watched. On the fourteenth night's own-pose policy (N14-2, its
  last), G2's probe in the paper's protocol: 0 of 200 never fell in 20 s; coverage 0.084 at five steps, 0.054 at one
  (a ratio of 1.56; G2 asks 2); its kept rollouts stand and move for 1.8 to 8.2 s before they fall - balance lost in
  motion, not a body that cannot hold a pose. The captures in `zig-out/windows/ninth/g2_view/n14_2_own_pose`.

- Dec 20, 14:30: GU1 BUILT; THE NIGHT's LAST RUNG SWAPPED (Simon: "(a) Swap it in", relayed by the PM). The get-up
  probe plays 32 noises from one lying pose (the get-up's frame 411), each watched 10 s whole, and reads how many stand,
  how soon, how far apart, writing its captures. ON THE WAY a bug as old as the motion's switch: `task.motion = .getup`
  trained on the DANCE, labelled the get-up - the trainer took a motion's clips as the first of Geno's four
  (`GenoMotion.clipPlaces` now; no recipe had asked for the get-up alone before tonight's). Tonight's trainer is that
  build: the three unchanged rungs' dry runs equal to the morning's but the minutes, the get-up run's dry run whole.

- Dec 20, 15:02: GU1's WATCH 20 s (was 10), as G2's and the paper's: the get-up clip's own rise from frame 411 holds
  its stand 6.6 s in (its root measured), and a lying pose does not say how long the takes lay there - a free
  generation may lie first. THE BASELINE: N14-2's last policy (the minute, own pose) judged from frame 411 over 10 s -
  0 of 32 stood, its root never above 0.17 m: it lies still. The get-up's weights tag its own (6; it shared the dance's
  3 while the trainer gave it the dance), and a test that no two motions share one. Tonight's trainer rebuilt so
  (sha256 1fa1c672...), its gate held again (14:48-14:53): the three unchanged rungs equal to the morning's but the
  minutes, the get-up run's dry run whole with 20 s rollouts. The fallbacks (the G2V and morning builds) serve the
  first three rungs only. The robot course's four quotes of robot.zig brought to the cast helpers (6c3dad60 had left
  them behind; doc-sync 0 drifted).

- Dec 20, 15:12: TONIGHT's ORDER - THE GET-UP RUN FIRST (Simon: "(a) Get-up first", relayed by the PM): the focus run
  ahead of the side check, the control and the filter, so that a night cut short (the twelfth's lid, an update's
  restart, the GPU's cap) still holds it. Each run starts from scratch: nothing else changes. `run_fifteenth.bat`
  reordered in the recipes and beside the trainer (CRLF kept), the night's end written in the filter's console.

- Dec 20, 16:48: GU1 FIXED TWICE, GU3's FIRST ITEM BUILT, TONIGHT's TRAINER FINAL. (1) The probe's episodes did not run
  whole: `track.Judging` gives every judged fleet the judge's task, whose episodes end at SuperMimic's fall against the
  held reference - a body rising off the lying reference was ended as fallen, so no stand could ever be counted. Found
  by the probe's new count of early ends: last night's policy had 18 of 32 ended, the first at 7.3 s, and every limp
  fall ended at its first decision (the falls clip's metres measured from lying). The probe now puts the judged
  fleet's own limits past reach once it is made. (2) A stand is held on the floor (some body's lowest point within
  5 cm): bodies flung 2 m up had counted. GET-UPS FROM LIMP FALLS (`judgeGetUpsFromFalls`, `limpFallsClip`): 32 seeded
  limp falls off the first judged clip's standing frames, on in tonight's get-up run and in every `--judge-saved`.
  THE BASELINE, last night's N14-2 policy on the fixed probes: 0 of 32 stood from lying (its roots never above
  0.33 m), 0 of 32 from the falls - where two of the four kept bodies were THROWN 2 m UP. OPEN: why - the servo on a
  limp pose, joints left past their ranges snapped back? To look at with the captures (g2_view/n14_2_final). Tonight's
  trainer (sha256 8a09f997...) gated again 16:35-16:41: the three unchanged runs equal to the morning's, the get-up
  run whole; the get-up run first in the queue (Simon: "(a) Get-up first").

- Dec 20, 17:24: THE LIMP FALLS' 2 m LAUNCHES, EXPLAINED: a limp fall twists 20 to 23 of Geno's balls out of the
  rotation boxes the get-up clip makes, the worst by 3.2 to 3.5 rad (the falls test's report, `-Dtest-report`) - poses
  no body holds; a pose command is always a place inside its box, so any command snaps those balls back, and the body
  is thrown. The falls probe is OFF in tonight's get-up run (`getup_fall_rollouts = 0`; its dry run on tonight's
  trainer whole). NEXT (GU3's first item, finished): each limp fall's balls eased into the training boxes before its
  start (`rbt.ballTargetInBox`), its test asserting no ball outside; then the night's saved policy judged from them.

- Dec 20, 19:42: GU3's FIRST ITEM FINISHED - the limp falls KEPT IN THE BOXES AS THEY FALL (`geno.LimpFall.boxes`:
  after every step each hinge back in its range, each ball in its box), so a fall settles as a body can lie: the four
  test falls' heads 0.02 to 0.14 m, none through the floor, no ball outside (turned in after the fall instead, one head
  ended 0.24 m under the floor). The falls test asserts both. For tomorrow's `--judge-saved` of the night's policy;
  tonight's trainer and recipes unchanged.

- Dec 21, morning: THE FIFTEENTH NIGHT READ with Simon (21:47 to 07:01; the README's Read). GET-UPS FROM NOISE, the
  first:
  the get-up run's policy stood 1 to 5 of 32 from the lying frame (16% at best), 7 of 32 from the limp falls (22%),
  places apart - it rises and sinks back. THE BEST GENERATION YET: the control (N15-1), 11 of 32 never fell in 20 s
  at the last judgement, coverage 0.156. B2 ANSWERED: the filter stays (N15-2 lost: 0 to 1 of 32). THE SIDE CHECK
  mixed. NEXT, proposed: the get-up policy kept up once risen - the get-ups trained beside the minute's standing clips,
  or a stand asked for (a site); the training fall's leash from standing frames (the get-up run's median root was a
  lying one, its fall at about half the others'); the paper's flow times (B8) on the control's form. And 4.9, THE PAGE
  ON THE PHONE (Simon: "On phone how can i test push reactions"): written, P1 to P4 asked one at a time.

- Dec 21, 08:36: DEC 20's PROBE CODE REVIEWED by a fresh reader (Simon: "Review recent code and plan"); its core held -
  only broken numbers end a probe's episode, the hold's counting, the falls' layout, the stand's test, the clips'
  places, the memory. FIXED: (1) PPO still took the dance whatever the motion - now the motion's own clip
  (`clipPlaces`), so a PPO get-up run trains on the get-up under its own tag; (2) the stands' places apart, from the
  limp falls, measured where the falls lay - now each from its rollout's own start (the lying probe's numbers
  unchanged: one start); (3) the limp fall's clamp left a held joint's outward speed - now `geno.keepInRanges` stops
  the joint it moves: the test's falls rest on the floor (lowest points within 7 mm) and still (roots at 5 to 7 mm/s),
  asserted; (4) the falls' frames follow the decision's length (2 + d), where four were assumed; (5) a task with no
  head gives no reading, as written; (6) the test reads every body's lowest point, not the head's origin. The get-up
  policy re-judged so: from the limp falls 7 of 32 stood (22%), in 11.9 s, 5.0 m apart from their starts - none
  thrown up any more; from lying unchanged, 2 of 32. And main's doc gate green again (readme.html links the ray tracer
  v2 tutorial, Simon's d1e85dbc).

- Dec 21, 09:36: 4.9 UNDER WAY (Simon: "Proceed"). PH0 MEASURED, natively (ReleaseFast, one Geno, the chunk actor at
  the trained size - 1,257,185 weights - on the host): a decision that begins a chunk 0.57 ms, any other 0.34 ms -
  the chunk's own sampling 0.23 ms; a second of motion 12.4 ms. A phone's wasm three to fifteen times slower still
  puts a chunk's decision under PH0's 8 ms: P4 leans to the main thread, the phone's own number to come from the
  lab's panel (`robot_dynaflow_tests.zig`, "the chunk actor's speed on the host", `-Dtest-report`). PH2's SPLIT
  DONE FIRST - the kit's training buffers refused a policy of that size, and a page has no kit: `HostForward` (the
  layers' widths, the forward on the host through `zm.tanh`, the kit's own tanh) is what `ChunkPolicy.act` runs and
  what a page will; `ChunkSampler` and `ChunkActor` take it and are no longer generic over the kit. CHECKED: the
  tests whole (343 of 347, 4 skipped) and the control's dry run equal to the morning's in every column but the
  minutes - the split moved no number.

- Dec 21, 10:00: 4.9's PH1 DONE - A POLICY TO PLAY. `robot_dynaflow_trainer.Player` (`player_file_name`,
  chunk_player.znet): the slow average alone in the policy file's own block and shape, with the normaliser, the rule,
  the boxes (`Meaning`'s blocks) and how the judge plays it (`Player.play_block`: tracking's t0 and steps, replanning,
  the limbs' stiffness); read with no kit and no run (`Player.read`: its sizes from the blocks' shapes -
  `kit_mlp.NetworkFile.readShape`, new - every number finite, every count whole), giving the actor's `Played`, its
  settings tracking and generating, and the fleet's options as the judge's. Written by the trainer:
  `geno_trainer --run=<folder> --judge-saved --player=<file>` (the policy `--judge-saved` reads; nothing judged).
  The judge's four settings from noise now start from one function (`generationSettingsOf`), the page's FREE among
  them. CHECKED: "a player's file plays the judge's chunks, to the bit" - the judge's actor and the player's, each on
  a judge's fleet of its own options, nine decisions, every action and joint the same to the bit; seen to fail on its
  own line with the trained weights written in place of the average; the tests whole (159 of 162, 3 skipped) and the
  control's dry run equal to the morning's but for the minutes. THE NIGHT's TWO PLAYERS WRITTEN, 5,033,186 bytes
  each: zig-out/windows/ninth/players/geno_policy_control.znet (N15-1, round 4245) and geno_policy_getup.znet (N15-3,
  round 4346). PH0 SPLIT IN TWO: tracking's chunk 0.19 ms natively, generating's 4.3 ms (five passes and four
  look-aheads, 24 physics steps) - a second of motion 11.8 ms against 52.5 ms; P4 rewritten with it. The plan's sizes
  corrected: 5.0 MB a policy in f32, not 3 (the page about 12.5 MB with two), 1.26 M multiply-adds a pass, not 0.8.

- Dec 21, 10:06: 4.9's PH2 DONE - THE ACTOR IN THE PAGE. `robot_lab.ChunkShow`: the player's characters on the
  judge's own fleet (the run's options made a judge's, `track.judgeOptions` and `judgeTask`; each started as `Judging`
  starts one, its action the action before), the chunk actor deciding, the fleet stepping each decision whole, on its
  own clock - real time, one decision a frame at most. geno_lab plays it: the control's player in the page's asset
  table (`geno_policy_control`, assets/policies/, 5.0 MB), shown whenever no run is - always on a page - Geno tracking
  the dance with the hand as ever, and PH0's line in the panel (`ChunkTiming`: a chunk's decision and any other, the
  last and the mean). CHECKED: the same test now also plays the page's show from the first start against a judge's
  actor from it alone - a second of decisions, every action and joint to the bit - seen to fail on its own line with
  the show started a frame late. SEEN in the laptop's browser (the page built release, wasm): Geno dancing under the
  night's control, no console error; a chunk's decision 1.3 to 1.8 ms, any other 0.6 to 0.8 ms - two to three and a
  half times the native numbers. The page's wasm 2.4 MB to 7.5 MB (the single-file page 11.6 MB). The phone's
  numbers wait for a publish. Next: PH3's modes - the push button first, then FREE and GET UP (generating: 4.3 ms
  natively, so the phone's number decides P4 there), and the policy's choice.

- Dec 21, 10:16: 4.9's PH3, FIRST PART - THE PUSH AND FREE. geno_lab's panel (on a page sized to the viewport,
  `ui.Ui.scaleToViewport`, about 30 characters across): "track" and "free" (`ChunkMode`: the judge's tracking, or
  its generation from noise with no site - `Player.generationSettings`, G2's own) and "new noise" (the show's seed);
  the PUSH - a speed of 1 to 3 m/s (2 at first) along the floor, away from the camera or in a direction drawn at
  random ("random way"), the trainer's own push (`robot_track.Fleet.push`) - and reset, auto reset, the hand as
  ever. SEEN in the laptop's browser: pushed at 2 m/s away from the camera while tracking, Geno carried back behind
  his reference and still up; FREE generating. THE COST, the laptop's browser: tracking's chunk 1.2 to 1.3 ms;
  generating's 8 to 10 ms (mean 8.2) - at PH0's bar already on the laptop, so on a phone two to five times slower a
  hitch every tenth of a second while free: P4 waits for the phone's numbers, a worker (or the steps over frames) the
  likely answer for FREE and GET UP. Still to come in PH3: GET UP (a lying start, a limp fall) and the choice of the
  get-up policy (N15-3, a second 5 MB file).

- Dec 21, 11:15: 4.9's PH3, SECOND PART - GET UP AND THE POLICY's CHOICE. geno_lab carries both night policies'
  players (the asset table's `geno_policy_control` and `geno_policy_getup`, 5.0 MB each: the page's wasm 12.6 MB,
  its single-file page 18.3 MB) and plays either in any mode: "track", "free", and "get up" - one limp fall from a
  standing frame of the dance (`limpFallsClip`, the probe's own, kept in the policy's boxes, its draws moved by the
  show's seed), then the policy from its rest as the get-up probe plays it (`lab.ChunkShow.Episodes.get_up`: the
  reference held where the body lies, nothing ending the watch but broken numbers, 20 s a watch - the fleet's cap -
  and again; "get up" takes the get-up policy, "N15-1" and "N15-3" choose). The probe's two rules now one function
  each, shared by the probe and the page (`getUpOptionsOf`, `neverEnding` public) - a move of three lines, read, not
  dry-run (no reference dry run for the get-up queue). The reference is drawn only while he tracks. SEEN in the
  laptop's browser: a limp fall, N15-3 working from the floor (arms and legs moving; no rise in the 12 s watched -
  the judge saw 22% stand, in 12 s on average); its chunk 4 to 9 ms. Native: the lab builds, 60 frames headless, 0
  validation errors. Left for PH4 and P4: the phone's numbers (a publish), then the generating chunk off the frame
  where they ask for it.

- Dec 21, 11:19: 4.9's PH4, FIRST PART - A POSE EVERY FRAME. The show decides every other frame (30 decisions a
  second at 60 frames), so the character moved in steps of a thirtieth while the camera eased every frame: the page
  now draws him between his last two decisions (`lab.ChunkShow.drawnPoseInto`: the joints before the last decision,
  kept by `decide`, the clock's share of a decision of the way toward the joints now, `rbt.interpolatePose` - each
  joint along its own path), a decision behind, the simulation untouched; nothing drawn between a fall and a new
  start (an episode begun again, or a reset, keeps its joints afresh). CHECKED in the show's test: nothing owed, the
  joints before the decision to the bit; a whole decision owed, the joints now to 1e-4. Seen tracking and pushed in
  the laptop's browser. The panel was sized for a phone before (PH3); what is left of PH4 is the phone itself.

- Dec 21, 11:50: 4.9's PH5 - PUBLISHED (Simon: "Yes, publish it so I can test on my phone"): origin/pages
  97cb6a27, from a clean checkout of main 8403f829 - David's uncommitted readmev2 section kept out (the live readmev2
  the committed one) - the checkout sharing main's cache and removed after. geno_lab is live at
  https://simonclavet.github.io/zimr/geno_lab/ (its wasm 12,567,607 bytes; GitHub's cache holds a page ten minutes):
  seen loading and dancing there, no console error. What it waits for: Simon's look on his phone - pushing - and
  the panel's two lines there, which decide P4 for generating (FREE, GET UP).

- Dec 21, 12:33: THE CONTROL GETS UP - AND WHY THE GET-UP RUN DID NOT. The night's control (N15-1, trained on the
  minute, which holds the 18 s fall-and-get-up take), judged for get-ups by `--judge-saved` (stopped after them):
  FROM LYING (the get-up's frame 411) 29 of 32 STOOD (91%), in 7.4 s; FROM LIMP FALLS 22 of 32 (69%), in 8.6 s, 1.12
  m apart - against the get-up run's (N15-3, the get-up take and the database alone) 2 and 7 of 32. THE LEASH: a
  fleet's metres are the median root height of its clips, and the get-up take's is a lying one - 0.47 of the G1's
  metres against the dance's 1.02 (the existing measurement), its fall's leash 0.118 m against 0.255; the get-up run
  trained on a leash under half the control's, its episodes ended two to two and a half times as often. BUILT:
  `track.MetresFrom` (`Fleet.Options.metres_from`, the learner's `supertrack.metres_from`, default every frame - the
  control unchanged): measured from its STANDING FRAMES alone (the root at half its highest or more,
  `standingRootHeights`), the get-up take's metres are 0.998 - the dance's within 2%. CHECKED: "a fleet's metres from
  its standing frames" - the dance's the same either way to the bit, the get-up's under 0.6 of the dance's from every
  frame and within 5% from its standing ones; seen to fail on its own line with every frame counted standing; the
  three roots green (457 of 475, 18 report-only); the control's dry run equal to the morning's but for the minutes.
  THE PAGE: "get up" keeps the chosen policy - the control by default, the better at it.

- Dec 21, 12:45: 4.10 PROPOSED - THE SIXTEENTH NIGHT, prepared by day: three recipes from N15-1, one change each (the
  pushes; the get-up database with the standing leash; both), its launcher until 07:00, every recipe dry-run on
  tonight's trainer (geno_trainer_n16.exe, the tree at 4ee9c4e1) - 46 s, 227 s and 227 s, exit 0, the settings away
  from the foundation as written. Waits for Simon's "go" (N1).

- Dec 21, 13:22: 4.10 REVISED for Simon's goal ("get up smoothly and reliably after getting shoved on the ground, and
  have him stumble realistically and keep standing when pushed just a bit"): run 2 is now PUSH, FALL AND RISE - the
  pushes, the trackers' return lane (aftermath 180 decisions, returns after 15, a quarter fallen starts under a
  standing reference: read, no reference moved inside a chunk) and the get-up database with the standing leash; every
  run with the recovery probe on. All three dry-run again on geno_trainer_n16.exe: 53 s, 240 s, 235 s, exit 0; the
  probe on the learner's actor in each; the return lane at the foundation's in run 2 alone.

- Dec 21, 13:41: THE PAGE GETS UP AFTER A SHOVE (Simon: "get up smoothly and reliably after getting shoved on the
  ground, and have him stumble realistically and keep standing when pushed just a bit"). `lab.ChunkShow.Episodes.rises`:
  tracking, but a fall ends nothing - DOWN (the head under the get-up probe's lying share of the clip's highest head)
  he plays free (no site, from noise, five steps: `generationSettingsOf`, the probe's own play) until he has STOOD
  (the head at the probe's stand share) for the probe's second; then his reference is placed on him where the clip has
  got to (`Fleet.placeReferenceOnCharacter`) and he tracks on; down the probe's whole watch (20 s) without standing,
  his episode begins again, counted on the panel. Heights, not SuperMimic's fall: measured against the reference, that
  fall fires on a shoved character a step away and upright whenever the dance crouches (seen). The actor switches
  between its two plays from its next decision (`ChunkActor.useSettings`: settings, the sampler's, the masks, a fresh
  chunk each). geno_lab: "get up when down" (on by default), the push slider 0.5 to 6 m/s (tracking, the control
  stood through six shoves of 3 m/s and four of 6). CHECKED: the player's test now also knocks a rising show down -
  free, no episode ended - puts it back to tracking with its reference's root over its own to the millimetre, and
  gives up after a whole watch, the episode begun again; seen to fail on its own line with the fall's switch made to
  tracking. SEEN in the laptop's browser: shoved down at 6 m/s, he went down and played free; that fall stuck him on his
  back, legs up, past 35 s - the probe's 31% the control does not rise from; the give-up added for it. The roots green;
  tonight's trainer rebuilt from this tree and its control's dry run equal to the morning's but for the minutes.

- Dec 21, 14:28: THE SHOVE PROBE - THE CONTROL CANNOT TAKE A PUSH, AND GETS UP EVERY TIME. "the page's shove probe"
  (robot_dynaflow_tests, `-Dtest-report -Dtest-optimize=ReleaseFast`, a minute): the page's own show (`.rises`) on the
  night's control's player, Geno built as the page builds him, 5 s tracking, then shoved in eight directions, watched
  25 s. Unshoved 8 of 8 stand; shoved at 1 m/s 1 of 8 KEPT STANDING, at 2, 4 and 6 m/s NONE - down 0.4 to 1.6 s after,
  1.3 to 1.9 m off its reference: it does not brake, and its reference placed on it at once changes nothing (tried).
  But all 39 that went down ROSE AND TRACKED ON, in 8 to 11 s, none stuck. The native lab agrees (a scripted press of
  the panel's push at 2 m/s: down in 1.5 s). THE BROWSER MISLED: its tool's click presses and releases in one frame,
  so the page's push button mostly never fired - the "six shoves of 3 m/s" earlier were no shoves. FOUND ON THE WAY:
  a probe built on `robot_geno.GenoTask` measured another Geno - its own solver options, not `physicsOptions()` (the
  capped Newton, the reference pose's inertia: what the policy trained in) - and every shove went down; the probe now
  builds Geno as the page does. THE LEVER IS TONIGHT's: the pushes (N16-1, N16-2) and the recovery probe on in every
  run; tomorrow the shove probe on the night's players beside this reading.

- Dec 21, 14:44: THE PHONE's ASSERT FOUND - THE PAGE's GRAB. Simon's photo ("stateOf needs the velocity stage, but
  this Data is only at .position", repeated): a press on Geno measures the point's mass (`rbt.pointMass`), which
  factors his mass matrix afresh on the fleet's own Data and leaves it at the position stage (`rbt.factorM`); when the
  next decision draws a chunk before a physics step has brought him whole again, the sampler's `stateOf` fails. Fixed:
  `lab.grabbedPointMass` measures, then brings him forward again; the page's hand calls it. Checked in the player's
  test (a grab on the rising show leaves every stage current, then a chunk is drawn) - RED without the forward, on the
  test's own line. The published page still has it: it goes with the next publish. ALSO MEASURED: free play from the
  shove on is worse than tracking (unshoved, it falls within 7 s, 8 of 8) - no "stumble mode" on the page from it.

- Dec 21, 15:05: TONIGHT's PUSHES HAVE TAUGHT THE GRADIENT BEFORE - the twelfth night's evidence for N16-1 and N16-2.
  The page's control cannot take a push wherever its reference is (re-placed on it every decision for 2 s after the
  shove, within 8 cm of it: 2 of 8 stood at 1 m/s, none above - it does not absorb the momentum); only training can
  teach it. The twelfth night trained the same teacher (the simulator's gradient, from nothing, the same 256
  characters) twice, without and WITH THE FOUNDATION's PUSHES - exactly N16-1's (0.5 a second, 0.5 to 5 m/s open over
  1.5 h, the brake at 0.6). Its recovery probe (night12_cpu's recovery.csv, the four clips pooled, falls among ~130
  pushes a speed):
      minutes   pushes   fell at 1 m/s   2 m/s    3 m/s    4 m/s    5 m/s
      180       none     79              103      110      119      121
      194       on        5                7       10       29       45
      387       on        2                4        5       11       31
  - by its third hour, 96% stayed up at 1 m/s, 95% at 2 and 92% at 3, where the unpushed run kept 40%, 20% and 15%.
  DynaFlow+ in N16 learns from the same gradient over its window (32 decisions there, 33 here - 11 chunks of 3):
  tonight asks whether its flow policy learns what the plain policy did, at equal hours.

- Dec 21, 16:14: PUBLISHED (Simon: "Publish as soon as possible. Make sure all agents have pushed and are synched.
  Make sure the thumbnails for the gallery are generated"). Main 90bdbab2 with everything finished: 85bcc79c (the
  raytracer, pushed from elsewhere), zimr_charlie b75f732b (S6 and the claude.md/AGENTS.md rule), Bob's MM3; MM4, Bob
  viz's line and David's readmev2 wait for Simon in their sessions. From a clean checkout: pages 2f11a690 - 339 pages,
  336 thumbnails made today by `gallery-shots` (the morning's publish, from a fresh worktree, had none: `dist` mirrors
  zig-out/web/, shots/ included). geno_lab there: rises when down, the nearest resume, the give-up, the grab fixed -
  checked live (the new panel; three drags, no assert). Two examples failed their shots: composer_drum (a native-only
  compile error, fixed in 24b1ca24) and robot_3d, BROKEN IN EVERY RELEASE BUILD since 7f0fd8df at the latest (natively
  "switch on corrupt value" at model build, on the web a black page with "factorM: pivot 26 is -nan"; Debug clean) -
  not fixed, its bisect a task of its own; its thumbnail Nov 22's.


- Dec 21, 18:39: 4.11's DAY TEST - THE ONE POLICY, 37 MINUTES FROM NOTHING (n17_check/11_day: 16 takes, 63 minutes with
  their mirrors; the policy 1,024 wide, 1,533 rounds at 1.45 s each), read at rounds 600, 1200 and 1533:
      tracked, a fall every   dance 3.7, 5.9, 6.1 s; get-up 6.9, 19, 25 s; walk no fall, none, 65 s; run 30 s, none,
                              none
      from noise, dancing     5 steps: 0, 0, 0 of 32 never fell in 20 s; 1 step: 4, 8, 4
      shoved at 3 m/s         0, 0, 1 of 32 stayed up
      get-ups                 from lying 0, 0, 5 of 32; from limp falls 0, 2, 5
      steered at a walk       1.2 m/s asked: 0.33, 0.53, 0.95 the way he is sent, 20 degrees off; 16 of 16 fell each
      steered at a run        2.5 m/s asked: 0.46, 0.72, 1.18
  Orders are understood within the half hour, and the get-ups, the steering and the tracked dance were still rising
  when it stopped; dancing free was not (4, 8, 4), and no steered rollout stayed up: staying up is what is short. The
  night has about fifteen times these rounds.
  THE DATA CUT from it: sixteen takes visited each too seldom. Now 13, 35 minutes with their mirrors - each clip has
  as many characters as another, so a skill's share is its number of entries: travel 6, dance 4, the floor 3, beside
  the minute's four. STANDING STILL ADDED, which no take held: at play nobody sends him anywhere most of the time
  (walk2's stops and starts; ten seconds upright of sprint1). A "stand of 20.7 s" found in walk3 by speed alone was a
  man sitting, then lying: drawn before it was believed.
- Dec 21, 18:44: EPISODES CARRIED ON, BUILT (`track.CarryOn`; the recipe's `dynaflow.carry_on`, off by default). Why: in
  training every episode begins ON a clip's frame, and ends half a metre off it; at play nobody puts him back. He falls
  dancing free from bodies he was never trained from (N15-1: 7 to 12 of 32 from round 1584 to 4245, a plateau - more
  hours alone may not end it). Now a share of the ordinary starts begin on the body an episode was LEFT with - where it
  stands, at its speed, its filters' memory kept - under the moment of the next clip nearest to it
  (`track.MatchingTable`: each body's place about the root and its velocity counted for 0.15 s, as motion matching
  looks), that moment placed on the body. Past 0.3 m on average it is not used: a body toppling has no walk to go on
  with. Its test: the turn, the place and the memory kept, and a moment 0.6 m off refused; six mutations, each red on
  the test's own line. ITS COMPARISON is the next entry.
- Dec 21, 19:12: EPISODES CARRIED ON, COMPARED - A WASH ALONE (n17_check/12b_carry: the day test's recipe with half the
  ordinary starts carried on, 1,381 rounds in 36 minutes, beside 11_day's 1,533):
      tracked, a fall every     dance 10.1 s (6.1 without); get-up 17 (25); walk 27 (65); run none (none)
      from noise, dancing       5 steps 0 of 32 (0), 3.8 s on their feet; 1 step 1 of 32 (4), 7.6 s (8.7)
      get-ups                   from lying 0 of 32 (5); from limp falls 5 (5) - at round 1200, 7 (2)
      steered at a walk         16 of 16 fell (16), 3.3 s on their feet, 0.63 m/s straight ahead (0.95)
  59,000 episodes were carried on, of 193,000 bodies left, 21 cm on average from the moment each went on by.
- Dec 21, 19:12: WHAT FALLS IS THE FIVE-STEP PLAYER, AND IN ONE STEP THE NOISE IS WHAT DISTURBS. The day test's last
  policy (round 1533) judged again (`--judge-saved`) with less noise, and in one step:
      dancing free, never fell in 20 s     whole noise            a quarter of it
        five Euler steps                   0 of 32, 3.6 s up      0 of 32, 2.5 s
        one                                4 of 32, 8.7 s         28 OF 32, 18.2 s - hardly moving (coverage 0.005)
      in one step from a quarter           steered at a walk: 3 of 16 fell, but 0.3 m/s of the 1.2 asked, then none:
                                           he stands. Get-ups 0 of 32 from lying, 1 from limp falls: he lies there
  Why: a window's row looks ONCE, at the reference's own chunk under the noise. A player looks five times, each time at
  his OWN guess rolled through the physics - a loop no window ever closed. And one step from little noise is an input
  no window ever gave: he keeps his feet on it and does nothing he is told.
- Dec 21, 19:17: REHEARSAL, BUILT (`learner.Rehearsal`; the recipe's `dynaflow.rehearsal`, off by default): a share of
  each window's characters act through the player's own sampler (`ChunkSampler.chunkFor`) with the acting weights -
  from noise, no site given, told what a player tells (`Order.asPlayed`: a style always, a path to travel alone) - some
  in one step from a quarter of the noise, the others in five from all of it; scored against the reference and walked
  back as every other row. It costs the five-step ones' physics: about 0.3 s a round. Six mutations, each red on its
  test's own line.
- Dec 21, 19:31: THE PUSHES' TOP NEVER OPENED IN EITHER DAY RUN - 0.6 m/s from first to last - and would not have
  tonight. The brake counts every reference lost against the pushes, and an episode here ends that way every 1.9 s,
  pushed or not: a character given no site drifts off its reference on its feet (round 1200: 142 episodes ended, 137
  lost, 2 fell); a rehearsing one never sees it at all. BUILT: the brake counts FALLS ALONE (`Recipe.
  brake_counts_falls`; a watched push whose character is lost on its feet says nothing); the trainer's push line now
  says how many watched pushes were come back from. ALSO: a policy kept at every judgement
  (`chunk_policy_round_<n>.znet`), the shoved rollouts judged in the steps he is played in, and the get-ups in their
  own (`Recipe.rise_steps`): the middle of every way up is to lie there. Five mutations, red.
- Dec 21, 20:05: REHEARSAL, COMPARED AT ROUND 600 - WHAT KEEPS HIM ON HIS FEET (n17_check/50_rehearse: 12b's recipe with
  `.rehearsal = .{ .share = 0.45, .one_step_share = 0.67 }`; 27 minutes from nothing), beside 12b_carry and 11_day at
  the same round:
      from noise, never fell                 11_day       12b_carry        50_rehearse
        dancing 20 s, 5 steps                0 of 32      0, 2.2 s up      4, 8.9 s up
        dancing 20 s, 1 step                 4 (all of    3, 7.9 s (all)   25, 18.8 s (from a quarter)
                                             the noise)
        shoved at 3 m/s, 8 s, 5 steps        0            0, 2.2 s         11, 5.8 s
        steered at a walk, 15 s              0 of 16      0, 2.3 s         4, 7.9 s
          straight ahead, of 1.2 m/s         0.33         0.23             0.56
      get-ups                                0            0                0
      tracked, a fall every  dance           3.7 s        8.2              3.5
                             walk, run       66, 30       66, 30           8.5, 16
  Tracking pays for it at this age. He does not obey yet: sent straight ahead he starts, then stands whatever the
  stick says - in five looks from all of the noise as in one (54_judge_five: 0.53 m/s, then 0), so it is not the one
  look averaging his first steps away. Without rehearsal the first leg went 0.33, 0.53, 0.95 m/s at rounds 600, 1200
  and 1533: it comes with the rounds. ONE LOOK FROM A QUARTER OF THE NOISE IS NO GIFT OF THE INPUT: 12b's last policy,
  which never rehearsed it, stays up 4.7 s on it, where 11_day's happened to stay 18.
- Dec 21, 20:05: THE PUSHES' TOP OPENS, AND HOLDS (n17_check/53_night_on: 12b's policy gone on with under the night's
  settings, the pushes' line in 9 minutes): 3.0 m/s after 48 rounds, 4.1 after 100, held there since - he comes back
  from about four in ten of the pushes near the top, and the bar is six. 11 falls among 183 episodes ended a round, as
  many as without such pushes. The night's line: 2 hours.
- Dec 21, 20:14: THE NIGHT's OWN SETTINGS HOLD (53_night_on at its round 450, 24.5 minutes; 12b's policy gone on with,
  about 1,830 rounds in all; stopped there, on Simon's "Dont spend too much time testing"):
      dancing 20 s, 1 step from a quarter     31 of 32 never fell, 19.6 s up (coverage 0.009: he mostly stands)
        the same, shoved at 3 m/s, 8 s        22 of 32, 7.2 s up
      dancing 20 s, 5 steps from all          1 of 32, 8.0 s up
      get-ups in 5 steps, lying / limp        13 of 32 in 8.6 s / 11 of 32 in 7.8 s (12b's last policy: 0 / 5)
      steered at a walk, 15 s                 5 of 16 never fell, 7.0 s up; straight 0.71 m/s of 1.2, 38 degrees off;
                                              the later legs near 0 m/s, read on those still up
      steered at a run                        2 of 16, 4.0 s up; straight 0.65 m/s of 2.5
      tracked, a fall every                   dance 6.5 s, get-up 5.9, walk 11.8, run 65.6
  Up, shoved and getting up come within half an hour of these settings; obeying is what the night has to bring. The
  later legs do not say that he will not turn: they are read on the characters still up, and those who walked may be
  the ones who fell. TO WATCH in the morning: how many are up in the later legs, before their speed is read; and the
  dance's coverage - a stander passes "never fell".
  The page plays this policy until the night's takes its place.
- Dec 21, 23:05: THE 45-MINUTE TRIAL OF THE NIGHT (Simon: "Start a 45 minutes dryrun now, to be able to guess how the
  night will go"; n18_trial45: 4.11's recipe and trainer, from nothing, 1,201 rounds in 36.6 minutes of training):
      judged at round                          400      800      1200     1201     the bar
      dancing 20 s, 1 look from a quarter      18       7        28       24       28 of 32
      dancing 20 s, 5 looks from all           3        10       13       13       16, coverage 0.05 (it reads 0.014)
      shoved at 3 m/s, up 8 s                  10       16       13       12       16
      got up, from lying / limp falls          0 / 0    0 / 0    0 / 2    0 / 3    28
      steered at a walk, up 15 s, of 16        6        6        7        4        12
        straight, of 1.2 m/s; degrees off      0.51 69  0.72 64  0.86 56  0.77 59  0.8, within 30
      steered at a run, up 15 s, of 16         2        4        3        5
  Rounds 1200 and 1201 are one policy but for a round: 28 and 24, 7 and 4 are HOW FAR ONE JUDGEMENT SCATTERS - no two
  nights are told apart by less. In training a fall every 0.8 s at first, 31 to 40 s at the end. 33 rounds a minute:
  the night makes eleven times the trial's rounds. Memory flat (9.9 GB); the GPU at 9 W, 15% busy, 60 degrees.
- Dec 21, 23:05: THE DANCE IS TIMID (the trial's captures, speeds in degrees a second beside the clips'):
                    arms         legs       hips, m/s
      the clips     145 to 154   89 to 96   0.35 to 0.55
      in 1 look     37 to 41     27 to 29   0.19, the four samples nearly the same motion
      in 5 looks    44 to 65
  "Never fell in 20 s" is mostly swaying: a quarter of the clips' speed. N15-1, never rehearsed, danced at 96 to 175 in
  five looks and fell after 2 to 20 s. WHY, by inference, nothing tried yet: one look gives the mean of every dance
  that could follow; and a rehearsed chunk is scored against a reference its character never saw, which pulls the five
  looks to the mean too. If so, more hours do not bring it back. TWO WAYS, neither tried: a dance never rehearses; or
  the box has him follow stretches of the dance clips at random, their sites given - what he tracks already.
- Dec 21, 23:08: STEERED, HE SETS OFF ONCE. The trial's last policy, 32 characters read one by one: the judge's means
  are taken over those still up, and hid it. While the first way lasts, those sent ahead (within 45 degrees) go at
  1.11 m/s, 15 degrees off; to a side 0.82, 60 off; behind 0.66, 116 off, most of them down in 2 to 4 s. From the
  first change of way on, EVERY ONE STILL UP STANDS, at 0 m/s, whatever the stick - those too who had walked at 1.0 to
  1.6.
  THE STICK ASKS FOR WHAT NO CLIP SHOWS: from standing 0.18, 0.52 and 0.91 m after 1/3, 2/3 and 1 s, where the clips'
  median start is 0.04, 0.16, 0.44 and their quickest tenth 0.09, 0.35, 0.77; a quarter turn 60, 80, 87 degrees (the
  quickest tenth of the walking turns 53, 101, 140). A gentler one, tried on the same policy - from the body's own
  velocity, a second to get going, the way faced turning at a bounded rate:
      still up after 15 s, of 32      at a walk   at a run   sent to a side, at a walk
      the stick as it is              10          7          0.82 m/s
      turning at most 120 deg/s       17          9          0.16
      turning at most 75 deg/s        20          13         0.27
  IT KEEPS HIM UP AND DOES NOT MAKE HIM GO: not taken. A likely cause of the standing, by inference: the six walks and
  runs hold 8 starts from standing in 339 s. ADDED to the night, its gain NOT TRIED (from nothing, 40 minutes):
  run2_subject1 from 8130 and 9740, sprint1_subject4 from 15340 - 11 starts in 59 s, every way round. 16 takes, the most
  the recipe allows; 37 minutes with their mirrors.
- Dec 21, 23:15: THE SIXTEENTH NIGHT STARTED, on Simon's word ("You can start the run"): night16_one, from nothing, 7.75
  hours, geno_trainer_n16_one.exe - the trial's own trainer; the recipe with the three stretches dry-run on it (8
  rounds, judged, exit 0), never trained for longer. Rounds 1 to 4 read, no refusal. Windows Update is not paused; no
  restart was waiting. NOT IN IT: the queue's fix (a trainer gone silent holds the queue for good on Windows:
  `MultiReader.deinit` waits for its streams with no deadline) - written, not tested.
  TO READ in the morning, before the README's list: how much he moves, beside the clips (how_much.py: a stander passes
  "never fell"); and each of 32 steered, under the three sticks (steer_policy.sh) - both in zig-out/windows/ninth/
  n18_steer, with the diagnostic trainer's patch.
- Dec 22, 08:40: THE SIXTEENTH NIGHT, READ (14,514 rounds in 7.79 h, ended 07:02, one start; bars in the recipe's head):
      judged at round             1440  2880  4320  5760  7200  8640  10080 11520 12960 14400 14514   the bar
      dancing 20 s, 1 look        31    31    26    31    31    30    24    30    12    32    32      28
      dancing 20 s, 5 looks       11    24    4     21    25    15    1     18    18    19    25      16, cov. 0.05
      shoved at 3 m/s, up 8 s     15    21    19    24    17    18    15    20    9     19    24      16
      got up from lying           0     0     0     0     0     7     0     0     0     0     0       28
      got up from limp falls      1     4     2     1     2     4     0     2     2     3     1       28
      at a walk, up 15 s, of 16   10    4     7     11    10    3     8     3     6     9     7       12
        straight, m/s; deg off    .79 44      1.19 39     1.51 17     1.40 16     1.57 12     1.55 11 0.8, within 30
  HE DOES NOT DANCE: in one look his arms move at 19 degrees a second and his legs at 15 (the clips' 150 and 92; the
  trial's 40 and 28), four samples alike: a stander passes "never fell". Coverage 0.018 at the last judgement.
  STEERED (32 apart, today's stick, at a walk): THE FIRST WAY IS OBEYED FROM ANY HEADING now - 1.57 m/s, 10 degrees off,
  behind him too (the trial: 60 to 116 off) - which the three stretches of starts, or the hours, may have brought. After
  the first change of way: -0.18 to 0.03 m/s, 43 to 107 off. He does not turn. The gentler stick is no better.
  AS A TRACKER HE IS THE BEST SO FAR: walk and run 0 falls in 22 starts of up to a minute, 3.0 and 3.7 cm off, the
  reference seen 4 decisions (0.13 s) ahead; get-up a fall every 23 s, dance 6.8 s.
  READ TOGETHER: told by an order alone he plays the mean; given sites he does what they say. So the choosing goes to a
  controller that can choose, and he does the physics: motion matching ahead, this tracker behind (MM10).
