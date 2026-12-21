# The tutorials' catch-up - plan v1 (DRAFT, Dec 20, for Simon's review)

Simon, Dec 20: "I am also thinking that the tutorials will need some work to catch up." This plan says where each
tutorial stands, what it lacks, in what order to catch up, and who writes what. Nothing is written yet: the open
decisions (section 5) come first, one at a time.

## 1. Where each tutorial stands (measured Dec 20)

"Last real edit": the tutorial's last commit of 40 lines or more (a quote refreshed by `doc-sync` is smaller). "Its
subject since": the commits and changed lines, since that edit, of the sources the tutorial teaches (by name - the
two robot tutorials' quoted sources are also held line by line by `zbuild doc-sync`, which keeps the QUOTES true but
cannot see a chapter that was never written).

| tutorial | last real edit | its subject since | the gap |
|---|---|---|---|
| `robot-mocap-tutorial.html` (the robot course, 41,657 lines, 17 chapters) | Dec 17 | robot_dynaflow*, robot_critic, robot_track*, geno_trainer, robot_lab: 31 commits, ~11,900 lines | LARGE - its chapters end at "13. Learners on the GPU": nothing on DynaFlow+, the simulator's gradient, the critic and the lambda-return, the generation probes, the nights |
| `wgpu-ports-tutorial.html` | Sep 26 | src/wgpu*.zig: 17 commits, ~8,700 lines | LARGE, if it describes the code as it is (to read) |
| `mujoco-tutorial.html` | Sep 26 | robot_mjcf, mjcf: 10 commits, ~6,700 lines | LARGE, same question |
| `zimrrl-tutorial.html` | Dec 6 | src/zimrrl*.zig: 4 commits, ~3,100 lines | LARGE (DynaFlow's toy, `ShortcutTarget` - one table row added Dec 19 - and more) |
| `shader_authoring_tutorial.html` | Sep 26 | src/shaders, shader_codegen: 11 commits, ~1,200 lines | MEDIUM |
| `gpu-compute-tutorial.html` | Dec 6 | compute_host, kompute, src/gpu, spv2wgsl: 8 commits, ~740 lines | MEDIUM |
| `native-bootstrap-tutorial.html` | Nov 22 | native, win32, x11: 2 commits, ~370 lines | SMALL |
| `sound_tutorial.html` | Oct 18 | sound, audio, mixer, page_audio: 5 commits, ~340 lines | SMALL (kept in sync by its rule, in edits under 40 lines?) |
| `backends-tutorial.html` | Dec 6 | platform, native, vulkan, x11, android, bridge, win32: 2 commits, 75 lines | SMALL |
| `robots.html` (the physics course) | Dec 19 | robot, robot_physics, robot_mpc: none | current |
| `zimrnum-tutorial.html`, `goban_tutorial.html` | Dec 20, Dec 19 | - | current |
| `four-papers.html` | Nov 11 | a study of four papers | as written (no code to follow) |
| `rtt-tutorial.html` | Sep 26 | its sources not found by name | to read |

And areas with NO tutorial yet: the asset pipeline (Charlie's plans), motion matching (Bob motion matching's plan),
the flow-matching page (`zimrnum_flow`, partly in zimrnum's).

## 2. What the robot course lacks - proposed chapters

After "13. Learners on the GPU", before "14. Running it in a page" (numbers shift):

- **DYNAFLOW+: ONE FLOW POLICY TRAINED THROUGH GENO's PHYSICS** (dynaflow_plan.md D1-D13, robotgpu_plan.md v9): the
  chunk policy - a flow over action chunks; the flow times and the two regimes it learns (tracking near t = 1,
  generation from noise); the sites and their masks (classifier-free guidance: half kept, a tenth given none); the
  command forms (tracker, pose from the ranges' middle, own pose) and the rotation boxes; the window and its
  deviation end; scored by regime; the paper beside it (`dynaflow_vs_paper.md`).
- **THE SIMULATOR's GRADIENT** (nablamimic_plan.md N0-N4a): the loss taken backwards through Geno's own step - a
  piece's weights, the backward walk, the critic's shortfall as the cost-to-go.
- **THE CRITIC AND THE LAMBDA-RETURN** (D30, D30a): survival as a cost; where V enters the policy's loss; the
  lambda-return's weights by hand; what it costs (the measurements of Dec 20).
- **JUDGING GENERATION**: G2 (rollouts from standing, coverage and density), its captures to watch (G2V: zclip and
  BVH), the get-up probes - from lying (GU1) and from limp falls (GU3) - and the day they were found wrong: a judge's
  task that ended every rising body as fallen; a stand that must touch the floor; limp bodies twisted out of their
  boxes. The lesson for any probe: count its early ends and look at its captures before reading its number.
- **THE NIGHTS**: recipes, the ladder (one change a rung), dry runs as gates (equal to the morning's but the minutes),
  the queue's batch, the morning's read.

Each chapter as the course already writes them: the idea, the code quoted (held by `doc-sync`), the numbers from the
plan's journal.

## 3. Options weighed

- WHO WRITES: (a) the leader (this session) all of it - knows the robot code best, slows the robot work; (b) one
  docs agent for all (David Readme writes readmev2 today) - a fresh reader of code it did not write; (c) each area's
  owner its own tutorial - the robot course by the leader, the engine's by a docs agent, the new areas by their
  agents as a stage of their own plans.
- HOW DEEP: (a) whole chapters with quotes held by `doc-sync` (the house standard); (b) a "what changed since" note
  per tutorial, chapters later.
- THE ROBOT COURSE's SIZE: 41,657 lines in one page - (a) keep one page; (b) a second page for generation
  (DynaFlow+ onward), linked both ways.
- THE OLD ONES (wgpu ports, MuJoCo, shader authoring, rtt, Sep 26): (a) bring each up to the code; (b) read each
  first and mark what is history (a port's log stays true as a log) before rewriting anything.

## 4. Preferred

- WHO: (c) - the robot course's new chapters by the leader, a chapter between nights (its code is the leader's, and
  its quotes break when the code moves); the engine's tutorials by a docs agent (David Readme, once readmev2 is
  done, or another Simon names); the asset pipeline and motion matching tutorials as stages of their agents' plans.
- DEPTH: (a), chapters with quotes - a note goes stale the same way a chapter does.
- SIZE: (b), a second robot page for generation - one page of 41,657 lines is past what a reader scrolls.
- THE OLD ONES: (b), read and mark before rewriting.
- ORDER: the robot course (the project's focus) - the DynaFlow+ chapter first; then zimrrl's; then the old four read
  and marked; then gpu-compute and shader authoring; then the small ones.

## 5. Open decisions (asked one at a time)

- T1 WHO WRITES - (c) preferred.
- T2 DEPTH - (a) preferred.
- T3 THE ROBOT COURSE's SIZE - (b) preferred.
- T4 THE OLD ONES - (b) preferred.
- T5 THE ORDER - as in section 4.

## 6. Journal

- Dec 20: v1 drafted from the measurements above, for Simon's review on Dec 21.
