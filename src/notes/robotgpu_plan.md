# robotgpu plan v10 - DynaFlow+ trained on a live motion matching character

STATUS (Dec 22 2026, 09:10): DRAFT. It waits for Simon's answers to D32 to D35 (section 9), asked one at a time, and
for the go. Nothing of it is built. THE RUN STARTS TONIGHT AT 23:00, on Simon's go, from scratch, to about 07:00.

ASKED (Simon, Dec 22, 08:30): "Ok we will train dynaflow+ on a motion matching character that can run around and
volontarily go lie down on the floor with randomly chosen lying down segment from lafan, and then choosing one of the
getups including the "getupandrun" combined transitions. The condition for the generational/tracking flow will be
infered from what motion matching did: past and future traj, down state, dance state, etc. We can have the motion
matching character focus on hard motions during training. So now we train the state of the art dynaflow+ on a stream of
curriculum weighted motion matching. We do foot ik for sliding prevention on the motion matching stream. Make a new
version of the plan with what you had previously planned, and brainstorm more ideas such as what i just discussed, and
make the best plan ever for the day. We start the run at 23h"

And the goal it serves (Simon, the same morning): "a character we can control with different techniques: in physics or
not, with all different code we have."

v9 (Dec 19 to 22) is `archive/robotgpu_plan_v9.md`, whole, its journal with it. What stays in force from it: section 11.

HOW TO READ THIS FILE
  1  the goal                                    5  the day, hour by hour        9   what Simon decides (D32 to D35)
  2  what we know this morning, measured         6  tonight's recipe             10  who does what
  3  the brainstorm: every idea, kept or not     7  the bars, set before         11  what stays from v9
  4  the design                                  8  the risks                    12  the journal

NAMES. THE MOTION MATCHING CHARACTER is a kinematic Geno played by Bob's `motion_matching.zig`. THE SIMULATED CHARACTER
is Geno in physics, driven by the policy. A ROUND is one step of training: 33 decisions, 1.1 s of motion, of 256
characters, about 1.8 s of clock. THE SITES are six points of the body, 0.13 s ahead. THE ORDER is what a player says:
the state he is to be in, and where to go. TRACKING is being told the sites; GENERATING is being told the order alone.

## 1. The goal

One character, steered. The stick makes him walk, run, turn, stop. A button lies him down, in one of many ways; another
gets him up, and with the stick pushed he gets up running. A checkbox makes him dance. A shove makes him stumble, or
fall and get up again. In physics or not, by any of our techniques, chosen from a menu in the lab.

Tonight's part: ONE POLICY, from scratch, that does all of it in physics, trained on what a motion matching character
does while somebody plays with it.

## 2. What we know this morning

2.1 LAST NIGHT (v9's journal, Dec 22 08:40; 14,514 rounds):
  * GIVEN THE SITES, he is the best tracker we have had: walk and run 0 falls in 22 starts of up to a minute, 3.0 and
    3.7 cm off. A get-up falls every 23 s, a dance every 6.8 s.
  * GIVEN THE ORDER ALONE, he stands. He obeys the first way he is sent (1.57 m/s, 10 degrees off), then stops and never
    turns. Told to dance, his arms move at 19 degrees a second where the clips' move at 150. He got up 0 and 1 of 32.
  * THE STICK ASKED FOR WHAT NO CLIP SHOWS (Dec 21): from standing, 0.18 m after a third of a second, where the clips'
    median start is 0.04 m.

2.2 WHY HE STOOD, as I understand it - an explanation to test, not a finding:
  * He was scored against a clip he could not see. Told only "dance", he drifts from the clip within a second; the clip
    goes on without him, and from where he now is the best answer to every possible clip at once is their mean.
  * The clips held few examples of what a stick does: 19 starts from standing counted in its 18 minutes, few turns.
  * "Get up" was said up to a second before anybody rose, so half of what it taught was to lie still.
  Motion matching removes all three: its answer to a pose and an order is one motion, not a mean; it is played by a
  stick, so it starts, turns and stops all day; and it knows the frame at which it decided to get up.

2.3 MOTION MATCHING, measured by Bob this morning (ReleaseFast, one thread, leg IK on):
  * a step 4.8 us without a search, 16.5 us with one over 5,292 rows, 29.8 us over 24,066. Over 121,698 rows a search
    was 145 us (Dec 21). One search every 14 steps: about 15 us a step over all of LAFAN1's running. Not measured: how
    it scales over threads.
  * a toe that stands slides 0.026 m/s with the leg IK, 0.177 without, 0.018 in the takes themselves.
  * a toe left 18 cm behind catches up by SLIDING at about 0.9 m/s for 0.35 s, 18 times a minute on hard courses.
  * a take played through as one forced stretch: joints 0.7 to 1.0 cm from the take's.
  * floor takes simply added to the database spoil the steering: 260 of 520 plain searches landed in them.
  * three limits: a start from a body far from any frame closes the gap at about 12 rad/s a radian, faster than a body
    can; a lying body has no reliable facing; and the search cannot tell face up from face down.

2.4 THE FLOOR IN LAFAN1, measured today and DRAWN (`zig-out/windows/ninth/n20_plan/`: 99 visits to the floor in the six
fall takes, the body looked at every 0.1 s):
  * 56 VISITS TRULY LIE DOWN (trunk within 30 degrees of level, head under 0.5 m, half a second or more); 43 only sit or
    kneel. The first scan, by hips height alone, had counted those too.
  * AFTER 16 OF THE 56 HE GETS UP RUNNING, at 2.0 to 4.2 m/s: Simon's "getupandrun". 18 walk on, 22 stay where they are.
  * he rises from his back 13 times, from his front 27, from his side 16; lies 2.9 s on average.
  * 51 of the 56 go down from 1.5 m/s or less, three from a run (3.0, 3.4 and 4.0 m/s).
  * mirrored, that is 112 lie-downs and 32 get-up-and-runs.
  LEFT OUT: ground1 and ground2 - minutes on the floor, few ways down or up.

2.5 THE RUNNING IN LAFAN1 (18 walks, runs and sprints, 73 minutes at 60 frames a second): 323 starts from standing, 509
turns of over 60 degrees in 0.8 s, sprints to 5.3 m/s. Last night trained on 18 minutes in all.
REAL REACTIONS TO SHOVES: pushAndStumble1, three subjects, 11 minutes; pushAndFall1, two subjects, 5.5 minutes.

## 3. The brainstorm

HOW THE STREAM REACHES THE TRAINER
  1  AN HOUR OF IT PLAYED BEFOREHAND, trained on as clips are. Almost no change to the trainer, but frozen: no focus on
     what fails, no answer to the body. KEPT as the first rung and the night's fallback.
  2  A SHARED POOL of slots, rewritten as the run goes. More variety, but several characters share a slot, so it cannot
     be rewritten under them, and the fleet's tables of hard moments go stale with it. NOT KEPT.
  3  ONE LIVE MOTION MATCHING CHARACTER BESIDE EACH SIMULATED ONE, 256 of them, as in DReCon. Nothing shared, nothing
     stale; about 2 % of a round by the numbers of 2.3. KEPT: it is the design.

WHO FOLLOWS WHOM
  4  He always follows, the motion matching character never looks back (DReCon). KEPT where he is told the sites.
  5  THE MOTION MATCHING CHARACTER STARTS AGAIN FROM THE SIMULATED BODY at every round, where he is told the order
     alone: he is scored against what motion matching would do from where he IS. KEPT, my first choice (D32). Close to
     it in print: Heracles (arXiv 2603.27756) rebuilds its reference from the robot's state; without training on
     disturbed states it loses the most of its whole ablation, 90.6 % to 78.6 %. Three searches this morning, not a
     review, found nobody who trains a generating policy on motion matching's answers.
  6  The same at every decision. NOT KEPT: a reference that forgives everything lets him sink slowly and be right.

THE FLOOR
  7  Lie-downs drawn at random from the 56, entered at the frame that fits his pose and speed. KEPT (Simon's).
  8  Get-ups drawn among those that fit the way he lies, the 16 that run on included. KEPT (Simon's; D33).
  9  A body fallen limp ANSWERED BY THE NEAREST MOMENT OF THE 56 VISITS, the gap closed at a speed a body can follow.
     KEPT: last night the reference began at the actor's pose, not at his.
  10 Lying held for a drawn time, so that "stay down" is a state too. KEPT.
  11 A hand under him: an upward force on the hips, taken away over the first hours (arXiv 2601.23080). HELD BACK: for
     tonight only if the first day test shows no rise at all.

WHAT HE IS TOLD
  12 The state from the director's own decision, not from the pose's height. KEPT (Simon's "down state, dance state").
  13 The path ahead, as now, and THE PATH BEHIND, his own, new. KEPT (Simon's "past and future traj"). Half the windows
     do without the path behind, so that we can tell whether it helps: a policy that reads its own past can learn to go
     on doing what it was doing.
  14 Motion matching's own query (toes, head, path) as the condition. LATER: elegant, and one more unknown tonight.

HARD MOTIONS
  15 A table of every kind of motion with how often he fails it; hard ones drawn more. KEPT (Simon's).
  16 After a fall, the same thing again at once, half the time. KEPT.
  17 A stick that gets nastier as he gets better: reversals, short holds, stops. KEPT, as rows of the table.

MORE VARIETY
  18 Half the characters mirrored. KEPT: it doubles everything for nothing.
  19 REAL STUMBLES: LAFAN1's pushAndStumble takes as the answer to a shove, found by the body's own speed. It is what
     "stumble realistically" asked for on Dec 21. KEPT as the last rung (D35).
  20 Falling on purpose, protected, under a shove too big to hold (pushAndFall). LATER.

THE FEET
  21 Leg IK on. KEPT (Simon's).
  22 A foot left behind STEPS instead of sliding: a small arc on the way. KEPT: 18 slides a minute is 6 s of a minute
     that no foot in physics can copy.

THE WHOLE
  23 PURE DReCon TONIGHT: a tracker alone, motion matching the brain. NOT KEPT as the whole night - Simon asked for the
     generating flow - but it is inside: the same policy tracks, and it is what the lab's second technique plays.

## 4. The design

4.1 A ROUND, for each of the 256 characters:

    the draw: is he told the SITES, or the ORDER ALONE?        (as last night: 27 windows in 100, and 73)
         |                                  |
    told the sites                     told the order alone
    his motion matching                his motion matching character starts again
    character plays on;                from the simulated body, as it is now;
    he must keep up                    same stick, same state
         |                                  |
         +--> about 2.2 s of it written into this character's own slot, copied onto Geno
         +--> the state, the path ahead, the path behind read from it
    then the round as it is today: 33 decisions of physics, its gradient, the network's steps
    then the table of hard motions counts who fell, doing what

  The slot holds the round's 66 frames and the second after it, which the path ahead reads. About 29,000 steps of motion
  matching a round at 15 us: 0.03 s over 14 threads, if it scales, of a round's 1.8.

4.2 THE DIRECTOR, one per motion matching character: who plays with it. Its states and what it does in each:
    TRAVEL    a stick drawn at random: a speed from standing to a sprint, a way, held 0.5 to 3 s, then changed: turned,
              reversed, let go. Searches the 73 minutes of running, and nothing else.
    LIE DOWN  a segment drawn from the 56. He slows to its entry speed, enters at the frame that fits best, and it is
              played through as one stretch. Then he lies: as long as the take does, or held 0 to 3 s more.
    GET UP    drawn among the get-ups whose lying pose is near his (4.3), blended in over 0.3 to 0.5 s while he lies,
              played through. A get-up that runs on hands its own way and speed to the stick, so the run goes on.
    DANCE     a stretch of 5 to 15 s of a dance take, entered at the frame that fits best.
  Time shares to begin with: travel 45 %, the floor 35 %, dance 20 %; the table (4.6) moves them within each kind.

4.3 A BODY THAT IS DOWN - fallen, limp, or halfway to the floor - is answered by its own search, over the frames of the
  56 visits: the nearest by the joints' places and speeds, turned about the vertical to fit best. That one distance
  gives what Bob's three limits lack: the facing, face up from face down, the height. THE GAP between the body and the
  frame found is then closed by a critically damped spring that starts with the body's own speeds and takes as long as
  the gap needs: 0.1 s for a small one, about a second for a limp heap. It is mine, laid over the controller's pose.

4.4 WHO FOLLOWS WHOM (D32).
  TOLD THE SITES he follows, and an episode ends as last night's: a fall, or half a metre off. He is put back on his
  motion matching character, where it is at that moment. The stream never waits.
  TOLD THE ORDER ALONE he leads: 4.1's right branch. A round is long enough (1.1 s) for a drift to cost him, and short
  enough that he is never scored against somebody far away. The same two ends hold inside the round.
  A FIFTH OF THE EPISODES BEGIN ON A BODY THAT FELL: the 256 limp falls of last night, and the bodies his own failures
  left, both answered by 4.3. Never more than a quarter of the characters fallen at once: early on everybody falls.

4.5 THE CONDITION, all of it read from what motion matching did (Simon's words):

    what                  numbers   in training                                 at play
    the state             4         the director's, from the moment it decides  the buttons, the checkbox
    the path ahead        12 + 1    where he was to be, and facing, at 0.33,    D34
                                    0.67 and 1 s
    the path behind       12 + 1    the simulated body's own, as long ago       the same
    the six sites         42        motion matching's pose, 0.13 s ahead        tracking: the same; generating: none

  The state's four: travel; going down or lying; getting up; dancing. One function fills it for training, for the judge
  and for the lab, so that what he is told at play is what he was told at school.

4.6 THE TABLE OF HARD MOTIONS. Its rows: running by speed (4) and by what the stick does (straight, turn, turn back,
  start, stop); each of the 56 lie-downs; each of the 56 get-ups; the dances in pieces of 10 s. Each row keeps its
  failures for the time spent in it, over the last minutes. THE DRAW: half evenly over the rows, half by their failures,
  no row over 4 times its even share. After a fall, half the time the same row again at once, begun a second before it.
  Written into the log at every judgement: it says what he cannot do, by name.

4.7 THE FEET. The leg IK is on in the stream. A foot that is left behind steps (idea 22). MEASURED ON GENO, after the
  copy, before any training: toe slip while standing, how much a frame is lifted out of the floor, joints out of range,
  the fastest joint against the takes' own.

4.8 WHAT IS WRITTEN, AND WHERE

    file                          whose     what
    src/motion_matching.zig       Bob       a heap per controller, so that threads can share one database; a search
                                            table per kind (running, dance); forced stretches; a start searched from a
                                            body's toes, head and speeds; the foot that steps
    src/motion_director.zig  NEW  Alex      the states, the draws, the stick, the 56 segments, the table of hard
                                            motions. No physics, no GPU: testable alone
    src/robot_stream.zig     NEW  Alex      one motion matching character on Geno: the copy, the lift out of the floor,
                                            the search for a body that is down, the spring that closes the gap; then 256
                                            of them and their slots, on the physics' threads
    src/robot_track.zig           Alex      a restart on one's own slot, at the present frame; the slots' roots
                                            read by thread
    src/robot_dynaflow.zig,       Alex      the order with the path behind; the window's draws asked before the round
      robot_dynaflow_learner.zig
    robot_dynaflow_trainer.zig,   Alex      the recipe's `.stream`; the stream before each round; the judge's course
      tools/geno_trainer.zig
    the lab (robot_lab.zig,       Charlie2  the menu "driven by" (4.9)
      examples/geno_lab)

  The curriculum's bins, `carry_on` and the pairing of limp falls with a clip are not used on slots: the director, the
  answers and 4.3 take their place. The joints' boxes and the features' normaliser are measured on ten minutes of stream
  played before the start, since a slot is empty then.

4.9 THE LAB (this morning's proposal, unchanged in aim). One Geno, one stick, one menu, "driven by":
    1  MOTION MATCHING, no physics
    2  MOTION MATCHING IN PHYSICS: it moves first, the policy follows its sites, and it is pulled back to the body when
       he is late or shoved. Playable today with last night's policy
    3  THE POLICY ON ITS ORDER: he generates; the state from the buttons, the path from D34
    4  later: the flow's own motion, and planning
  All of them through `robot_stream.zig`, the code that trained him.

## 5. The day

THE LADDER. Each rung is a night that could be started as it stands. AT 20:00 THE TRIAL RUNS THE HIGHEST RUNG THAT HAS
PASSED ITS CHECKS, and the night runs the trial's own files. Nothing new enters after that.

    rung 1   the stream played beforehand, an hour of it, as clips                             the fallback
    rung 2   256 live motion matching characters, followed; the table of hard motions          DReCon, and more
    rung 3   starting again from the body where told the order alone; the whole condition,     the design
             the path behind with it
    rung 4   the foot that steps; real stumbles as the answer to a shove                       if there is time

THE HOURS - my own estimates, builds of 6 minutes counted; Bob gives 45 to 55 minutes for his four pieces.

    09:15   the decisions, one at a time; the go
    09:45   Bob: the heap, the tables, the stretches; then the start from a body, the foot that steps
            Alex: the director, one character on Geno: rung 1
    11:00   LOOKED AT AND MEASURED: ten minutes of stream drawn for Simon; 4.7's numbers; last night's policy following
            a stream it has never seen (two minutes): how often he falls says whether it can be followed at all
    11:30   rung 2: the slots, the restarts, the table; ten minutes of training from nothing
            Charlie2: the lab's techniques 1 and 2, on rung 1's code
    13:00   rung 3: the answers, the body that is down, the condition
    14:30   the judge's course; the recipe
    15:00   FIRST DAY TEST, an hour from nothing: read at round 1,440 beside last night's policy of round 1,440,
            which is kept and runs the same course
    16:00   what it shows, repaired; rung 4
    17:30   SECOND DAY TEST, an hour
    18:30   repairs
    20:00   THE TRIAL, 45 minutes, on the night's own files
    20:45   the README with its bars; branches merged and pushed by 21:30; then nothing else runs here
    22:00   the night's folder, its launcher, the dry run; the lid, the power cap and Windows Update looked at
    23:00   THE NIGHT, on Simon's go

  If the day runs late, what goes first: rung 4, then the dance. Never: the checks, the trial.
  THE CHECKS, a couple of minutes each: the same seed gives the same stream to the bit on 1 thread and on 14; an
  answered slot begins on the body within a millimetre, at its speeds; the condition at play equals the condition in
  training for the same state; a fallen body's get-up starts the right way up. Each with a mutation that turns it red.

## 6. Tonight's recipe

Last night's (`recipes/sixteenth_night/one_policy/01_one_policy.zon`), which gave the best tracker so far, with only
this changed: the 16 takes become the stream; `carry_on` off; limp falls answered by 4.3; the condition 4.5; the judge's
course beside the old judgements, which stay so that the two nights can be read at equal rounds. Kept as they were: the
policy's width (1,024), the flow times (35 % tracking), the rehearsal (45 %), the pushes to 5 m/s over two hours, the
judgement every 1,440 rounds. The network and its learning are last night's: if tonight is better, it is the stream.

## 7. The bars, set before the run

THE COURSE, a minute on orders, 32 characters, seeds never trained on: stand, walk, turn left, run, turn back, stop, lie
down, stay 2 s, get up running, run a circle, stop, dance 10 s, stop.

    what                                                       last night            the bar
    following motion matching through the course, no fall      not measured          28 of 32, 5 cm off (median)
    the course on the order alone, no fall                     he stands             16 of 32
      and he moves: limbs' speed against the stream's          about an eighth       60 % or more
      and he goes: speed asked, way asked                      the first way only    70 %, within 30 degrees
    up again from a limp fall in 6 s, following                -                     28 of 32
    up again from a limp fall in 6 s, order alone              1 of 32               16 of 32
    shoved at 3 m/s while running: up, or up again in 6 s      -                     24 of 32
    told to dance 20 s, order alone                            32 of 32, standing    24 of 32, limbs at 60 %

  A STANDER MUST FAIL: every line that counts falls is read with the limbs' speed beside it. One judgement scatters by
  about 4 of 32, so the last three are read together.
  THE FIRST DAY TEST passes if, at round 1,440, he moves (30 % of the stream's limb speed on the order alone) and turns
  after the first change of way. If he stands there too, 2.2 is wrong, and the night takes rung 2 while I look for why.

## 8. The risks

  * THE ANSWERS DO NOT CURE THE STANDING. Then 2.2 is wrong or not the whole of it. The first day test says so by 16:00,
    and the night still trains the best tracker yet, on far more motion: technique 2 gains whatever happens.
  * THE ANSWER ITSELF IS UNPHYSICAL: a body tipping over, asked to stand. 4.3 sends it to the way down, not up.
  * EVERYBODY LIES ON THE FLOOR in the first hours. The quarter of 4.4 holds it.
  * TOO MANY MOTIONS FOR EIGHT HOURS. The table shows which rows never improve; tomorrow's night drops or splits them.
  * THE STREAM IS JERKY WHERE IT BLENDS. Measured at 11:00, before anything trains on it.
  * THE MACHINE: 15 GB of memory, one large build at a time. The database is about 250 MB for 73 minutes (by its row's
    width). Windows Update is not paused, and the GPU's power cap is still unexplained.
  * THE DAY IS SHORT. The ladder is the answer: at any hour there is a rung to start from.

## 9. What Simon decides

Asked one at a time, the recommendation first. Decided: none yet.

  D32 WHO FOLLOWS WHOM, WHEN HE IS TOLD THE ORDER ALONE.
    (a) RECOMMENDED - THE MOTION MATCHING CHARACTER STARTS AGAIN FROM THE SIMULATED BODY, EVERY ROUND (1.1 s). He is
        scored against what motion matching would do from where he is. FOR: aims at the cause of last night's standing;
        falls and shoves are answered by real motion; the lab plays him with the same code. AGAINST: never tried here;
        one and a half to two hours of today.
    (b) HE ALWAYS FOLLOWS, as in DReCon. FOR: simplest, safest, a better tracker for certain. AGAINST: told the order
        alone, he is again scored against somebody he cannot see.
    (c) IT STARTS AGAIN AT EVERY DECISION. FOR: the tightest. AGAINST: the reference forgives every drift; and 11 to 33
        times the work.
  D33 WHICH GET-UP.
    (a) RECOMMENDED - ANY THAT FITS THE WAY HE LIES, the hard ones more often; at play the stick chooses: pushed, one
        that runs on; at rest, a calm one. AGAINST: a short blend on the floor.
    (b) THE LIE-DOWN's OWN, as captured. FOR: seamless. AGAINST: 56 fixed pairs; the same rise after the same fall.
    (c) ANY AT RANDOM. FOR: the most variety. AGAINST: from his back into a rise from his front, he would spin on the
        floor as no body can.
  D34 AT PLAY, WHERE THE PATH AHEAD COMES FROM, when he generates.
    (a) RECOMMENDED - MOTION MATCHING RUN A SECOND AHEAD OF THE BODY, at every decision (60 steps, about a millisecond).
        He is then never told a path he was not trained on. AGAINST: the takes must be in memory at play: Bob's small
        set on the web, all of it on Windows.
    (b) THE STICK's SPRING, as today. FOR: no takes at play. AGAINST: 2.1's last line.
  D35 WHAT IS IN TONIGHT's STREAM.
    (a) RECOMMENDED - RUNNING, THE FLOOR, THE DANCE; and the real stumbles if the first day test is good.
    (b) RUNNING AND THE FLOOR. FOR: less to learn in eight hours. AGAINST: no dance tomorrow morning.
    (c) ALL OF IT FROM THE START. FOR: the most ambitious. AGAINST: if he fails, we do not know at what.

  NEEDED BESIDES: Simon's word to Bob, in Bob's own session, to commit its work and merge main; claude.md's line 4902 on
  file-structs (Charlie2's text is ready in `file_struct_plan.md`, section 5).

## 10. Who does what

  ALEX (leader)       this plan, the director, the stream, the trainer, the judge, the night; alone runs git in main.
  BOB                 `motion_matching.zig`, 4.8's first row, in this order: the heap, the tables, the stretches, the
                      start from a body, the foot that steps. Its own page's builds after Firstpersonphysics.
  CHARLIE2            free since 08:47: the lab's menu, from rung 1's code on.
  FIRSTPERSONPHYSICS  its contact fix, compared with 1fd51fea; nothing of it enters tonight's trainer.
  CHARLIE ASSETS      flow_player's recording, builds outside the day tests.
  THE MACHINE: the day tests (15:00, 17:30) and the trial (20:00) hold the GPU; no large build beside them.

## 11. What stays from v9

  THE BETS A to E, the gates, the two papers (v9's sections 1 and 3): the reason for all of this, untouched. Tonight is
  bet B's, generation, with a new teacher.
  DECISIONS IN FORCE: D14 to D28, D30. STILL OPEN: D29 (a judge's metres), D31 (which chunks learn), after tonight.
  THE RULES (v9's section 7, v8's before it): equal rounds; bars before runs; every piece with a check and a mutation; a
  tracker judged in the boxes D22 names; no long test by day but the two of section 5, which Dec 9's word allows.
  PARKED WHERE THEY WERE: the shortcut, self-teaching, the device teacher; tracks J, W, K, N; get-ups from noise (4.8).
  THE ANNEXES: `dynaflow_plan.md`, `dynaflow_vs_paper.md`, `nablamimic_plan.md`, `nablamimic_study.md`.
  NOT DONE FROM v9, and still wanted: the queue's fix tested (tonight's trainer should have it); robot_3d's bisect;
  tools/physics_audit.zig, which no longer compiles.

## 12. The journal

- Dec 22, 08:30 to 09:10: v10 WRITTEN on Simon's ask, by claude.md's "MAKE A PLAN". Studied for it: v9 whole; the
  fleet's clips, slots, starts and bins; the learner's window and its draws; the trainer's round; Bob's controller,
  database and feet; the copy onto Geno; LAFAN1's floor and running, measured and drawn. Bob measured a step's cost and
  tried the forced stretch on a temporary copy of its file.
  CORRECTED ON THE WAY: "25 get-ups that run on" (a scan by hips height) became 16 once the bodies were drawn and looked
  at every 0.1 s: the nine others sat or knelt.
  LANDED MEANWHILE: zimr_charlie be28fe90 in main (the six file-structs; lint starts again on Windows, green on main;
  the robot tests 1,463 passed on zimrphysics as of 1fd51fea).
