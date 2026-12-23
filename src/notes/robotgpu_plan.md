# robotgpu plan v10 - DynaFlow+ trained on a live motion matching character

STATUS (Dec 22 2026, 12:10): FINAL, AND BEING BUILT since 12:04 on Simon's go ("Yes build"); D32 to D35 are decided
(section 9), the hours are section 5's. THE RUN STARTS TONIGHT AT 23:00, on a second go of his, from scratch, to about
07:00.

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

And how he is steered (Simon, 09:06): "https://arxiv.org/html/2610.38027v1 is metatron but we dont want to use text to
control characters. We want a more traditional little input struct that is passed from higher level gameplay."

v9 (Dec 19 to 22) is `archive/robotgpu_plan_v9.md`, whole, its journal with it. What stays in force from it: section 11.

HOW TO READ THIS FILE
  1  the goal                                    5  the day, hour by hour        9   what Simon decides (D32 to D35)
  2  what we know this morning, measured         6  tonight's recipe             10  who does what
  3  the brainstorm: every idea, kept or not     7  the bars, set before         11  what stays from v9
  4  the design                                  8  the risks                    12  the journal

NAMES. THE MOTION MATCHING CHARACTER is a kinematic Geno played by Bob's `motion_matching.zig`. THE SIMULATED CHARACTER
is Geno in physics, driven by the policy. A ROUND is one step of training: 33 decisions, 1.1 s of motion, of 256
characters, about 1.8 s of clock. THE SITES are six points of the body, 0.13 s ahead. THE INPUT is the small
struct that gameplay fills, or in training a random player: where to go, where to face, what to do (4.5). TRACKING is
being told the sites; GENERATING is being told the input alone. Last night's word for it was THE ORDER.

## 1. The goal

One character, steered. The stick makes him walk, run, turn, stop. A button lies him down, in one of many ways; another
gets him up, and with the stick pushed he gets up running. A checkbox makes him dance. A shove makes him stumble, or
fall and get up again. In physics or not, by any of our techniques, chosen from a menu in the lab.
ONE SMALL STRUCT STEERS HIM, filled by gameplay every frame, the same whatever drives him (4.5).

Tonight's part: ONE POLICY, from scratch, that does all of it in physics, trained on what a motion matching character
does while somebody plays with it.

## 2. What we know this morning

2.1 LAST NIGHT (v9's journal, Dec 22 08:40; 14,514 rounds):
  * GIVEN THE SITES, he follows his judge's walk and run without a fall (22 starts, each to the end of a clip of 11 s),
    3.0 and 3.7 cm off; on its get-up he falls every 23 s, on its dance every 6.8 s. I had called him the best tracker
    so far on those four short clips. ON ANYTHING LONGER HE FALLS: 2.8.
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
  * a toe left 18 cm behind catches up by SLIDING at about 0.9 m/s for 0.35 s. On a random stick to 3 m/s that is 28
    times a minute on the starter takes, 43 on four whole ones: 10 to 15 s of every minute.
  * a take simply played through comes out 6 to 12 mm a joint from itself on average, 15 to 19 cm at worst: the drag
    smooths fast motion. Two small changes of Bob's make it 1.0 to 1.5 mm, 2.4 cm at worst.
  * floor takes simply added to the database spoil the steering: 260 of 520 plain searches landed in them.
  * two limits: a start from a body far from any frame closes the gap at about 12 rad/s a radian, faster than a body
    can; and the search cannot tell face up from face down.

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

2.6 METATRON, READ WHOLE (NVIDIA, arXiv 2610.38027). Trackers learn whole references with PPO; one policy is then
distilled from them that reads PARTIAL goals - its "prompt" is numbers, not text: timed targets for body parts, a
velocity, a few example poses for a style, each of which may be left out. Small programs turn a joystick into those
goals; the language models only help to write the programs. What it tells us:
  * A PARTIAL ORDER HAS MANY RIGHT ANSWERS, AND LEARNING THEIR AVERAGE IS THE TRAP. They say so of their own problem,
    and answer it with a latent learned from the whole reference. It is 2.2, found by others. Our answer is D32: motion
    matching started again from his body gives ONE answer to one body and one input.
  * AN ORDER NEVER MET IN TRAINING DOES STRANGE THINGS: 2 m/s asked at once from rest often makes their robot roll
    forward, so they ramp the order up. They read the velocity off captured motion, where nobody held a stick. Our
    stream IS played with a stick: sudden orders are in the training, exactly as gameplay gives them.
  * DOWN AND UP AGAIN need two thresholds, or the state flickers: down under 65 % of his standing height, up over 90 %.
  * They keep ONE NOISE for a whole episode, so that he does not change his mind at every step. We draw one a chunk.
  * Theirs holds harder shoves than a generator with a tracker behind it (75 % against none at 800 and 1,000 N); they
    add that the comparison does not say which choice makes the difference. It speaks for technique 3 over 2 (4.9).
  * THE SCALE: 20 GPUs for that last policy alone. We have a laptop, the gradient through the physics, and fewer
    motions.

2.7 ON THE FLOOR, THE DIRECTION HE SEES EVERYTHING FROM WAS WRONG (found by Bob; measured again by me with other code,
`n20_plan/heading.py`). Sites, paths and orders are all seen from his heading: the hips' forward axis flattened on the
ground (`track.rootHeadingRad`). When he lies, that axis points at the sky or at the floor, and its flattened rest
means little.
  * LAFAN1's six fall takes, head under 0.6 m: over a quarter turn wrong in 24 % of the frames (18 % by Bob's axes),
    and turning at up to 104 rad/s while the body hardly moves.
  * last night's policy, the four falls on file: over a quarter turn wrong for 27 % of the time he lay.
  * UNTILTED, it holds: the hips' lean undone first, by the shortest turn (h = f_xy - f_z / (1 + u_z) * u_xy, f and u
    the hips' forward and up axes). It fails only upside down, 29 frames of 15,243.
  Every policy so far was trained with the wrong one. It may be part of why he got up so badly: not tested.

2.8 HE FOLLOWS WORSE THAN I HAD SAID, AND TOO LITTLE PRACTICE IS THE LIKELY REASON (measured 10:45 to 11:45 with a probe
kept outside the repository; `n20_plan/follow/`). Last night's final policy, judged as its run judged it, a start every
5 s. PRACTISED: how many times the night went through each second of that motion.

    what he follows                                               a fall every     practised
    the judge's walk and run, 11 s each                           none in 131 s    9,289 times
    the first minute of walk1_subject1                            40 s             1,703
    the same of run1_subject5, and of run2_subject1               5 s, 5 s         1,135
    the same of dance2_subject3, and of dance2_subject5           14 s, 13 s       915
    the same of fallAndGetUp1_subject5, and of 3_subject1         6 s, 6 s         1,135, 1,055
    six takes he never saw                                        17 s             never
    motion matching over those six, a gentle stick, a wild one    15 s, 5 s        never

  * THE NIGHT GAVE EACH OF ITS 40 CLIPS THE SAME TIME, whatever its length: 11 s of walk as much as 112 s of dance. The
    judge's two clips fell every 23 s when practised 922 times (round 1,440), and no more at 2,765 (round 4,320).
    Nothing else reached that. A PATTERN, NOT A PROOF: running is also harder than walking.
  * HE WAS STILL GETTING BETTER at the end. Behind the gentle stick, at rounds 1,440, 4,320, 7,200, 10,080, 12,960 and
    14,514: a fall every 6, 11, 7, 11, 12 and 15 s.
  * THE STREAM IS NO HARDER THAN THE CAPTURES. The sharpest acceleration of any body in a frame: 99 frames in 100 under
    118 m/s2 behind the gentle stick, 146 behind the wild one, up to 154 in the takes.
  * MOTION MATCHING PLAYS LITTLE OF WHAT IT IS GIVEN. In 40 minutes of stick over the 73 minutes of running, half of
    what it played came from 78 s of them, 80 % from 326 s, 95 % from 767 s.
  * AND IT NEEDS LITTLE. Given only the 47 pieces it plays most, 274 s in all, it answers the same stick as well as over
    all 73 minutes: speed within a quarter and way within 20 degrees 88 % of the time against 80 (gentle), 55 against 46
    (wild). Two whole takes, 8 minutes, are not as good a choice: the way is right, the speed is not (48 % and 43 %).
  * ALL 73 MINUTES TONIGHT WOULD HAVE BEEN MY MISTAKE: each second would get 460 of the practice above, on average.
  SO: FEW MOTIONS, EACH PRACTISED THOUSANDS OF TIMES. Eight hours are 4.46 million simulated seconds. Ten minutes of
  motion get about 7,400 passes each; last night's 36 (18, and their mirrors) got 1,900 on average.

## 3. The brainstorm

HOW THE STREAM REACHES THE TRAINER
  1  AN HOUR OF IT PLAYED BEFOREHAND, trained on as clips are. Almost no change to the trainer, but frozen: no focus on
     what fails, no answer to the body. KEPT as the first rung and the night's fallback.
  2  A SHARED POOL of slots, rewritten as the run goes. More variety, but several characters share a slot, so it cannot
     be rewritten under them, and the fleet's tables of hard moments go stale with it. NOT KEPT.
  3  ONE LIVE MOTION MATCHING CHARACTER BESIDE EACH SIMULATED ONE, 256 of them, as in DReCon. Nothing shared, nothing
     stale; 1 to 2 % of a round by the numbers of 2.3. KEPT: it is the design.

WHO FOLLOWS WHOM
  4  He always follows, the motion matching character never looks back (DReCon). KEPT where he is told the sites.
  5  THE MOTION MATCHING CHARACTER STARTS AGAIN FROM THE SIMULATED BODY at every round, where he is told the input
     alone: he is scored against what motion matching would do from where he IS. KEPT (D32, Simon's choice). Close to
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
  12 ONE INPUT STRUCT for everybody: the player fills it, motion matching plays it, the policy reads it. KEPT (Simon's).
     Motion matching is the one teacher that comes with its own input: what he is told at play is what he was told in
     training, to the bit.
  13 WHAT IS DRAWN AT RANDOM IS TOLD, or there is one answer. A lie-down drawn from 56 and told only as "lie down" would
     teach the average of 56 ways to begin. So the input says on his back, front or side, and among those the one that
     fits his body best is played. KEPT.
  14 THE PATH BEHIND, the body's own, which motion matching's search reads too. KEPT (Simon's "past traj"). Half the
     windows do without it, so that we can tell whether it helps.
  15 THE PATH AHEAD, as last night: where gameplay wants him in a third, two thirds and one second. D34.
  16 ONE NOISE FOR A WHOLE EPISODE (METATRON's). A LEVER for after the first day test, if he hesitates.
  17 A lying pose, or any pose, as the goal. LATER.

HARD MOTIONS
  18 A table of every kind of motion with how often he fails it; hard ones drawn more. KEPT (Simon's).
  19 After a fall, the same thing again at once, half the time. KEPT.
  20 A stick that gets nastier as he gets better: reversals, short holds, stops. KEPT, as rows of the table.

MORE VARIETY
  21 Half the characters mirrored. NOT TONIGHT (2.8): it doubles what he has to learn as well.
  22 REAL STUMBLES: LAFAN1's pushAndStumble takes as the answer to a shove, found by the body's own speed. It is what
     "stumble realistically" asked for on Dec 21. KEPT as the last rung (D35).
  23 Falling on purpose, protected, under a shove too big to hold (pushAndFall). LATER.

THE FEET
  24 Leg IK on. KEPT (Simon's).
  25 A foot left behind STEPS instead of sliding: a small arc on the way. KEPT, and early (rung 2): the slides are 10 to
     15 s of every minute that no foot in physics can copy.

THE WHOLE
  26 PURE DReCon TONIGHT: a tracker alone, motion matching the brain. NOT KEPT as the whole night - Simon asked for the
     generating flow - but it is inside: the same policy tracks, and it is what the lab's second technique plays.

## 4. The design

4.1 A ROUND, for each of the 256 characters:

    the draw: is he told the SITES, or the INPUT ALONE?        (as last night: 27 windows in 100, and 73)
         |                                  |
    told the sites                     told the input alone
    his motion matching                his motion matching character starts again
    character plays on;                from the simulated body, as it is now;
    he must keep up                    the same player goes on playing
         |                                  |
         +--> the round's 1.1 s of it, and a little after, written into this character's own slot, copied onto Geno
         +--> beside each decision, the input the player gave at that moment
    then the round as it is today: 33 decisions of physics, its gradient, the network's steps
    then the table of hard motions counts who fell, doing what

  The slot holds 76 frames: the round's, the 8 after it that the sites look ahead to (a whole second, if D34 gives him a
  path to read), and THE ONE BEFORE IT, because a frame's speeds are read from the frame before and are zero at a clip's
  first. About 19,000 steps of motion matching a round, at 15 us: 0.02 s over 14 threads, if it scales, of a round's
  1.8.

4.2 THE MOTION MATCHING CHARACTER takes a `CharacterInput` (4.5) and plays it. It is the lab's technique 1 as it stands.
    TRAVEL       `move`, on his feet: Bob's controller, the velocity and the facing asked, over the 47 pieces of
                 LAFAN1's running that it plays most, 274 s (2.8), and nothing else.
    GOING DOWN   a lie asked, on his feet: he slows to the segment's entry speed, enters at the frame that fits best,
                 and it is played through as one stretch.
    LYING        as long as the lie is asked: the take's own, then held.
    GETTING UP   `move` or `dance`, lying: among the get-ups whose lying pose is near his (4.3), one that RUNS ON if a
                 speed is asked, a calm one if not; blended in over 0.3 to 0.5 s while he lies, played through. The run
                 it ends in is handed to the stick.
    DANCING      `dance`, on his feet: the dance frame that fits his body best, and the take goes on from there.
  THE FLOOR IS SHORT, measured on Geno at 11:54 (`n20_plan/follow/visits.txt`, `ways.txt`): all 56 ways down are 109 s,
  all 56 ways up 107 s. TWENTY-FOUR WAYS UP, 41 s, are chosen, eight from his back, eight from his front, eight from his
  side, seven of them running on; as many ways down, about 45 s; and 30 s of lying. ONE DANCE, a minute and a half that
  never touches the floor (dance2, subject 3 or 5). With the travel's 274 s that is eight minutes in all.
  LIFTED OUT OF THE FLOOR: Geno's capsules are thicker than the capture's joints, so 93 to 100 frames in 100 of a visit
  are raised, by 5 to 20 cm at the most. Raised frame by frame, he would jump when a hand dips: the lift is smoothed
  over a quarter of a second, never under what the frame needs.
  WHICH SEGMENT: for who is told the sites, any of the kind asked, drawn from the table (4.6), so that all twenty are
  met; for who is told the input alone, the one that fits his body best (idea 13).
  THE PLAYER, in training only: somebody must hold the stick. He asks for a speed from standing to a sprint, a way, held
  0.5 to 3 s, then changed: turned, reversed, let go; a lie, for 1 to 5 s; up again, half the time with a speed asked at
  once; a dance, 5 to 15 s. Shares of the time to begin with: travel 60 %, the floor 28 %, dance 12 %, which practises
  each second of all three 6,000 to 10,000 times in a night.

4.3 A BODY THAT IS DOWN - fallen, limp, or halfway to the floor - is answered by its own search, over the frames of the
  56 visits, all of them: the nearest by the joints' places and speeds, turned about the vertical to fit best, that
  leads to one of the twenty ways up. That one distance
  tells face up from face down, and the height, which Bob's search does not. THE GAP between the body and the frame
  found is then closed by a critically damped spring that starts with the body's own speeds and takes as long as the
  gap needs: 0.1 s for a small one, about a second for a limp heap. It acts INSIDE Bob's start, before the leg IK: laid
  over the finished pose it would drag the planted feet along. The anchor is the found frame's, laid over the body: a
  take's is smoothed over a quarter of a second each way, and a live body has only its raw one.
  HE IS DOWN with his chest, above his lowest point, under 65 % of its standing height, and UP AGAIN over 90 %
  (METATRON's two thresholds); in between he stays what he was. Down and not asked to lie, he gets up.

4.4 WHO FOLLOWS WHOM (D32: decided, Simon: "A is my answer").
  TOLD THE SITES he follows, and an episode ends as last night's: a fall, or half a metre off. He is put back on his
  motion matching character, where it is at that moment. The stream never waits.
  TOLD THE INPUT ALONE he leads: 4.1's right branch. A round is long enough (1.1 s) for a drift to cost him, and short
  enough that he is never scored against somebody far away. The same two ends hold inside the round - until he goes on
  (4.10), which the day test showed to be the missing half of this.
  A FIFTH OF THE EPISODES BEGIN ON A BODY THAT FELL: the 256 limp falls of last night, and the bodies his own failures
  left, both answered by 4.3. Never more than a quarter of the characters fallen at once: early on everybody falls.

4.5 THE INPUT, AND WHAT THE POLICY READS (D34).

    /// What gameplay asks of the character, every frame. In the game's world: metres, y up.
    pub const CharacterInput = struct {
        /// Where to go and how fast, in m/s along the ground. Zero: stand still.
        velocity: Vec = splat(0),
        /// The way to face, along the ground. Null: the way he goes.
        aim_direction: ?Vec = null,
        /// What to do. Asking a character that lies down to move gets him up, running if a speed is asked.
        action: enum { move, lie_on_back, lie_on_front, lie_on_side, dance } = .move,
    };

  Y UP, as Bob's controller and the games are; the robot's world is z up, and `robot_stream.zig` turns it in one place.
  Bob's `ControlInput` is its first two fields. In the network it is 9 numbers: the velocity 2, the facing 2, the
  action 5. It is always given: no window goes without it.
  ALL OF THE CONDITION IS SEEN FROM HIS HEADING, UNTILTED (2.7): a new `track.untiltedHeadingRad`, read by a policy
  whose file says so. The older ones keep the heading they were trained with, and stay playable.

    what                 numbers   in training                                       at play
    the input            9         the player's, as motion matching was given it     gameplay's
                                   at that very decision
    the path behind      12 + 1    his own body's, 0.33, 0.67 and 1 s ago            the same
    the six sites        42        motion matching's pose, 0.13 s ahead              tracking: the same; else none

  One function fills it for training, for the judge and for the lab. THE PLAYER CHANGES HIS MIND ONLY WHERE A CHUNK
  BEGINS, every 0.1 s: so he always reads the input that motion matching is answering, never a later one. Beside the
  sites he reads the input that played the frame they show, as at play, where motion matching runs 8 frames ahead.
  Last night's order (a style, a path) stays in the code for the policies that read it.

4.6 THE TABLE OF HARD MOTIONS, which the player draws from. Its rows: running by speed (4) and by what the stick does
  (straight, turn, turn back, start, stop); each of the twenty ways down; each of the twenty ways up; the dance in
  pieces of 10 s. Each row keeps its failures for the time spent in it, over the last minutes. A row is A LENGTH OF
  TIME, never a clip: last night's equal share for unequal clips is 2.8's mistake. THE DRAW: half evenly over the rows,
  half by their failures, no row over 4 times its even share. After a fall, half the time the same row again at once,
  begun a second before it. Written into the log at every judgement: it says what he cannot do, by name.

4.7 THE FEET. The leg IK is on in the stream. A foot that is left behind steps (idea 25). MEASURED ON GENO, after the
  copy, before any training: toe slip while standing, how much a frame is lifted out of the floor, joints out of range,
  the fastest joint and the sharpest acceleration against the takes' own. TODAY, before the foot that steps: a standing
  foot slides 0.28 to 0.35 m/s behind the gentle stick, 0.35 to 0.41 behind the wild one, 0.26 to 0.29 in the takes,
  0.14 on the judge's clips; a toe slides to catch up 18 and 46 times a minute.
  THE FOOT THAT STEPS is in the stream since 16:25 (2f052996, Bob): a toe left 0.18 m behind is lifted, a fifth of the
  distance and 4 cm at the least, and comes down on its place within the same 0.35 s; it waits for the other foot to
  be down as long as its own leg reaches. Bob's count, five random courses: a low toe goes faster than 0.4 m/s for
  6.6 s a minute (10.6 when it slid, 7.7 in the takes); no foot is down for 3.9 % of the time (2.5, and 0.9).

4.8 WHAT IS WRITTEN, AND WHERE

    file                          whose     what
    src/motion_matching.zig       Bob       its own plan, `motion_matching_better_plan.md`, 4.1 to 4.8: an exact drag,
                                            and a facing that holds when he lies; the search's heap lent by the caller,
                                            one a thread (0.5 MB over 73 minutes: one a controller would be 128 MB); a
                                            search table per kind (running, dance), with ranges of a take that no search
                                            may enter; forced stretches, one replaced by another at any moment, the
                                            virtual control riding on the motion meanwhile; the foot that steps, never
                                            during a stretch; A START FROM A BODY in two calls: the nearest frame and
                                            the size of the gap, then the start, the gap closed in the time I give
    src/character_input.zig  NEW  Charlie2  the struct, and its 9 numbers for a policy: imports the math, nothing else
    src/matched_character.zig NEW Alex      the motion matching character of 4.2 on Bob's controller: its states, the 56
                                            segments, the search for a body that is down. No physics, no GPU: testable
                                            alone
    src/robot_stream.zig     NEW  Alex      its copy onto Geno, the lift out of the floor; the random player and the
                                            table of hard motions; then 256 of them and their slots, on the physics'
                                            threads
    src/robot_track.zig           Alex      a restart on one's own slot, at the present frame; the slots' roots
                                            read by thread
    src/robot_dynaflow.zig,       Alex      the condition of 4.5; the window's draws asked before the round
      robot_dynaflow_learner.zig
    robot_dynaflow_trainer.zig,   Alex      the recipe's `.stream`; the stream before each round; the judge's course
      tools/geno_trainer.zig
    the lab (robot_lab.zig,       Charlie2  the menu "driven by" (4.9)
      examples/geno_lab)

  THE JUDGE's COURSE has a cap of its own: a judged episode stops at its clip's frame count, counted in decisions
  (`judgeOptions`), which on a slot is 2.5 s of a minute's course.
  The curriculum's bins, `carry_on` and the pairing of limp falls with a clip are not used on slots: the table, the
  answers and 4.3 take their place. The joints' boxes and the features' normaliser are measured on ten minutes of stream
  played before the start, since a slot is empty then.

4.9 THE LAB (this morning's proposal, unchanged in aim). One Geno, one `CharacterInput` filled from the keys, the stick
  and the buttons, one menu, "driven by":
    1  MOTION MATCHING, no physics
    2  MOTION MATCHING IN PHYSICS: it moves first, the policy follows its sites, and it is pulled back to the body when
       he is late or shoved. Playable today with last night's policy. The pull compares the two at THE BODY's own
       moment, not with motion matching's newest frame, 8 ahead: at 2.8 m/s that is 0.37 m, and he would be held back
       all along
    3  THE POLICY ON THE INPUT: he generates, and motion matching is not there at all: no takes in memory, on the web
       too
    4  later: the flow's own motion, and planning
  All of them read the one struct, and 1 and 2 are `matched_character.zig`, the code that trained him. For the lab,
  `robot_stream.zig` offers ONE such character by itself, without a fleet: a step on an input, his pose in Geno's joint
  coordinates, the pull towards a body.
  WHERE (Charlie2, from the code): on `ChunkShow`, which is what the stick steers today, not on `LiveFlow`. Technique 3
  plays last night's policy until tonight's exists. ON THE WEB, 1 and 2 walk and run only at first: the page's takes
  hold no floor and no dance; a few segments of both come later.

4.10 GOING ON (found by the day test, Dec 22, afternoon). An episode that ended half a metre off was begun again on a
  perfect pose. That happened to two characters in three every round, from round 100 on and all of last night: he was
  put back every 1.6 to 1.9 s, and never trained on what comes after two seconds of his own choices. Alone, he fell
  after two to three.
  NOW he is not put back. However far he strays, he is HELD against the motion he was given to the round's end, and
  motion matching begins again from his body before the next (`deviation_end` out of reach). Only a fall, or ten
  seconds, puts him back.
  NOT BEFORE HE CAN FOLLOW: one who can hardly walk learns little from the second before he falls. So the night is two
  runs: the first puts him back, for 1,440 rounds; the second begins on its policy and puts back nobody.
  NOR ANSWERED ON THE SPOT. From 16:17 to 19:10 motion matching began again from his body the moment he was half a metre
  off, in the middle of the round (`GoingOn`, `Stream.answerStrayed`). It looked like the same thing, gentler. The
  evening's test from nothing said no. Two runs from its policy of round 1,440, this alone between them:

    told the input alone                round 1,440     answered on the     held to the round's end
                                                        spot, + 625         + 360                + 720
    the course, a fall every            3.2 s           3.6 s               20.8 s               38.6 s
      the speed asked, the way asked    147 %, 5 deg    159 %, 6            84 %, 23             79 %, 12
    a gentle stick, a fall every        2.2 s           2.5 s, at 153 %     61.5 s, at 113 %     2 of 32 in a minute,
                                                                                                 at 104 %
    shoved at 3 m/s as he runs, up      0 of 32         0                   24                   31
    told to dance 20 s, up              0 of 32         9                   28                   30
    up from a limp fall in 20 s         15 of 32        12                  30                   26
    behind motion matching
      gentle, in the tracking regime    5.7 s           4.0 s               11.9 s               21.3 s
      gentle, from noise (4.11)         -               -                   43.0 s, at 101 %     1 of 32 in a minute
      wild, from noise                  -               -                   12.0 s               38.3 s
      the course, from noise            -               -                   20.3 s               53.5 s

  WHY: an episode that ends for straying is paid as if he had gone on tracking (`deviation_terminates` is off), and the
  next begins at no distance at all: being half a metre off, every second or so, cost him nothing, and he ran at one
  and a half times the speed asked until he fell. Put back or answered, it is the same forgiveness. Held, a second at
  the wrong speed costs him the square of a metre and more.
  MEASURED FIRST, from the day test's policy of round 1,440, 360 rounds more (twelve minutes), then 720; 32 characters:

    told the input alone                 put back (1,440)   going on, + 360   + 720
    the course, a fall every             2.9 s              22 s              24 s
      the speed asked, the way asked     146 %, 6 degrees   88 %, 14          82 %, 21
    a gentle stick, a fall every         2.2 s              34 s              86 s, 16 of 32 never down
    shoved at 3 m/s as he runs, up       0 of 32            25                28
    told to dance 20 s, up               0 of 32            22                29
    following, a leader who does not wait
    behind a gentle stick                5.4 s              12.7 s            13.7 s
    behind a wild one                    4.1 s              6.1 s             9.2 s

  Following, most of those counted as fallen stay bent over on their feet (27 of 32 behind the gentle stick): they
  reach after a leader half a metre or more ahead. TWO MORE LEADERS ARE JUDGED SINCE: `led`, who waits for him, pulled
  as the lab's is; and `answered` (215e455b), who begins again from his body whenever he is half a metre off - the only
  one he is trained behind. Whichever he falls least behind is the one technique 2 should use in the lab.
  In that test nobody was answered in the middle of a round: one who strayed was held against his old motion, metres
  off, to the round's end. FROM THE FIRST ROUND ON it was worse than being put back, at everything, after 360 rounds.
  ONE CAUTION: its pushes had begun again at their lightest, 1 m/s at the most where the day test had come to 2.2.

  FROM NOTHING, TONIGHT'S RECIPE at round 720, about half of them going on by then, beside the day test's at 720:

    told the input alone                     put back     going on     and the foot steps (4.7)
    the course, a fall every                 2.2 s        3.9 s        3.1 s
    a gentle stick, a fall every             2.1 s        2.9 s        2.5 s
    shoved at 3 m/s as he runs, every        2.2 s        3.1 s        2.9 s
    told to dance 20 s, a fall every         2.3 s        7.1 s        3.4 s
    following
    behind a gentle stick                    4.7 s        3.8 s        3.7 s
    through the course                       8.7 s        5.2 s        4.6 s
    up again from a limp fall                23 of 32     6            13

  Ahead where he is alone, behind where he follows and gets up: he trains on harder moments, and is less far for it at
  the same round.
  AND IT IS NOT MADE UP FOR (17:41). At round 1,440, a fall every, 32 characters:

                                             put back     going on over the first 45 minutes, the foot steps
    following, a gentle stick                5.4 s        3.4 s
    following, a wild one                    4.1 s        2.7 s
    following, through the course            12.3 s       5.1 s
    the course on the input alone            2.9 s        3.1 s, at 12 % of the speed asked
    a gentle stick on the input alone        2.2 s        3.1 s, at 15 % of it
    up again from a limp fall                26 of 32     17
    T a decision, the last 120 rounds        3.2          2.8, and falling since round 600

  He was no better at round 1,440 than at 720, and on the input alone he now stood where he was asked to walk. SO THE
  ORDER IS THE ONE THAT WORKED: put back until he can follow, then nobody. Those were two runs, one begun on the other's
  policy, with older feet and pushes begun again at 1 m/s; whether one run from nothing does as well is the test from
  17:55, and by then the pushes are as light (1.2 m/s at 48 minutes: section 6).
  THE FOOT THAT STEPS STAYS: trained as far, T is within 0.03 of the sliding one's and he falls as often in training;
  the judged rows differ by what one judgement scatters, and his feet do not slide.

  THE THREE LEADERS, one policy (the stepping foot's at round 720), 32 characters each, a fall every:

    behind motion matching               a gentle stick     a wild one     the course
    that goes on without him             3.7 s              2.8 s          4.6 s
    that waits, pulled                   3.8 s              3.1 s          -
    that begins again from him           8.3 s              7.4 s          10.2 s     (every 1.0 to 1.2 s)

  Half as many falls behind the leader he is trained behind; the pull gains nothing. Read again on a policy that has
  learned more, before the lab is told to change. READ AGAIN AT 18:40: 4.11.

4.11 BEHIND MOTION MATCHING HE PLAYS FROM NOISE (measured by Charlie2 in the lab itself, Dec 22, 18:03 to 18:39). This
  afternoon's best policy, 2,160 rounds old, 16 characters of 40 s, every fall read by one rule - a low head he was not
  asked for - and watched through his falls to the end. The speed is read once the same has been asked for 1.5 s:

    behind motion matching, every site given     a gentle stick                  the course
                                                 a fall every   his speed        a fall every   his speed
    tracking's flow time, begun again from him
      half a metre off                           12.0 s         59 %             14.5 s         45 %
      the same, or after 33 decisions            23.4 s         67 %             11.3 s         50 %
      or after 9 decisions (counted otherwise)   27.5 s         -                21.0 s         -
    FROM NOISE, half a metre off or 33           52.5 s         104 %            14.9 s         70 %
    nobody to follow, the input alone            212 s          101 %            23.7 s         73 %

  12 to 43 falls a row; 3 for the 212 s.
  SO THE LAG IS A PART, AND HOW HE PLAYS IS THE LARGER ONE. A leader three centimetres away does not cure it; playing
  from noise, in one step from a quarter of it as he does alone, gives him his whole speed back and halves the falls.
  Why, from the draws of tonight's recipe: 72 % of the windows are told no site, and each of those begins on his own
  body; 45 % are rehearsals, all of them alone. Every site at tracking's flow times, which is how he was judged and
  shown behind a leader, is 3 % of them; every site from noise, as at play, none.
  THE LAB'S TECHNIQUE 2 IS THIS ONE NOW: from noise, begun again half a metre off or after 33 decisions, and from the
  floor he gets up on the input alone. The judge reads it too (`robot_course.Way.from_noise`, 2b62b10c), in place of the
  pulled leader. ITS BLIND SPOT, found by Charlie2 in its own count first: a leader begun again from a falling body
  falls with him, and a fall read against the leader is then excused. Behind a leader who begins again he is now watched
  as one alone is, by what he was asked. The rows of `answered` written before 18:36 can hide falls.
  A SHARE OF THE REHEARSALS MAY FOLLOW (`Rehearsal.following_share`): given every site, in one step, exactly as the lab
  plays him. Whether it closes the gap between 52 s and 212 s, and what it costs him alone, is compared from 19:15 on:
  tonight's recipe beside the same with a tenth of the characters following, 720 rounds each from one policy.
  COMPARED (20:16), AND LEFT OUT. A fall every, from one policy, 32 characters:

    after 720 rounds more                        nobody rehearses to follow     a tenth of the characters
    behind motion matching, from noise
      a gentle stick, a wild one, the course     1,880 s, 38 s, 54 s            256 s, 27 s, 46 s
    alone: a gentle stick, the course            922 s, 39 s                    458 s, 65 s

  It does not help what it was made for, and most of the gap it was to close has closed by itself.

4.12 LYING AND ASKED TO GO, HE IS SHOWN HIS WAY UP AT ONCE (Dec 22, 20:15). What 4.10's policy still did badly: of 8
  characters watched through the course, 3 sat still for 14 s and more once asked to go (head at 50 cm, limbs at 5 to
  10 cm/s) and a fourth took 12 s; and in training getting up is where he is lost most, 11.5 times a minute against
  1.9 while he travels, no better with the rounds.
  MEASURED: what motion matching answers to the trainer's own limp falls, 48 bodies lying with their hips at 6 to
  18 cm, asked to go. 16 were put on a frame of a way DOWN, there for the body that still falls: 12 of these were shown
  to lie on for 45 to 61 frames before they rose, and 4 did not rise within the round's 66. Told the input alone he is
  answered anew from his body every round: in those poses he was shown to lie there, round after round.
  NOW only a body whose chest comes down faster than 0.5 m/s may go down first (`Settings.falling_speed`, d5a323fb).
  WHETHER THIS IS WHY HE SITS is what a third run from the same policy says, this alone changed (section 5, 20:26). Set
  before it: of those who lay down in the judged course and were asked to go, 6 of 24 were up in 4 s alone and 13 of 21
  behind motion matching from noise, at round 720 without the repair. Twice as many alone, and nothing else worse by
  more than one judgement scatters, and the night takes it; if not, the night's trainer stays the one that was measured.
  IT PASSES (20:57). The three runs from the one policy, held, at round 720; the second had a tenth of the characters
  rehearse to follow, the third has the repair:

    of those who lay down, up again in 4 s        4.10's     4.11's     the repair
      alone                                       6 of 24    12 of 23   21 of 25
      from noise                                  13 of 21   13 of 14   9 of 12
    alone through the course, never fell          4 of 32    12 of 32   20 of 32
    - a fall every                                39 s       65 s       128 s
    alone, gentle stick, never fell               30 of 32   28 of 32   29 of 32
    alone, shoved while running, up in 6 s        31 of 32   29 of 32   31 of 32
    alone, dancing 20 s                           30 of 32   32 of 32   30 of 32
    from noise, a fall every: gentle stick        1,880 s    256 s      353 s     (1, 7 and 5 fell)
    - wild stick                                  38 s       27 s       24 s      (27, 28 and 30 fell)
    - course                                      54 s       46 s       41 s      (23, 23 and 24 fell)
    up from a limp fall, alone                    26 of 32   27 of 32   30 of 32

  At round 360 it was the worst of the three alone (2 of 32 through the gentle stick's minute, against 12 and 17): a
  judgement so early says little of the next. In training getting up is still where he is lost most, 13 times a minute
  against 11.5: he is shown to rise from more bodies, and sooner.

4.13 ALONE HE TAKES UP HALF OF THE SPEED ASKED (Dec 22, 20:50), read in the judged minutes, once a speed has been asked
  for 1.5 s, on every stick:

    asked, m/s                    0      0.9    1.5    2.5    3.1     he goes at
    motion matching               0.02   0.98   1.40   2.13   2.39    0.14 + 0.80 x asked
    he, alone, round 360          0.55   1.28   1.53   1.81   1.81    0.76 + 0.43 x asked
    he, alone, round 720          0.63   1.14   1.47   1.82   1.92    0.72 + 0.44 x asked
    he, from noise, round 360     0.77   1.27   1.39   1.63   1.75    0.92 + 0.27 x asked
    he, from noise, round 720     0.32   1.11   1.43   1.95   2.05    0.57 + 0.48 x asked

  Told where to be he learned it with the rounds; told the input alone he did not. It is also why he does not stand
  still: asked to stand he brakes from 1.6 m/s to 0.6 in a second and walks on straight ahead, 1.51 m along a path of
  1.53. Three explanations looked for and not found: the noise in his choices (without it 0.69 m/s on the gentle stick
  and 0.44 in the course, with it 0.67 and 0.55); motion matching's 14 repeated frames (his hips sway at half a time
  to once a second, not at 4); motion matching begun again from his moving body, which might have walked on with him
  (it stands within 0.2 s, 4 cm in a round in the median, while he goes 35).
  AT THE TOP IT IS THE LEADER, NOT HE (21:05; n20_plan's `lead_alone_speeds.py`, `after_a_start_speeds.py`). Asked
  2.8 m/s after a walk, motion matching itself is at 2.15 within a second and stays between 2.1 and 2.4. Begun again
  from his body, which comes at 1.94, asked 3.3, it shows him 2.15 over the round, and he goes 2.08: there he does what
  he is shown. AT THE BOTTOM IT IS HE: a stand asked, it shows him 0.04, and he goes 0.24 behind it, 0.6 alone. For
  tomorrow, with Bob motion matching: a run asked at 3 m/s that is run at 3.
  HE CAN NEITHER STOP NOR STAY (21:22, `stand_or_stop.py`). Asked to stand from rest he is at 0.11 m/s in the first
  half second and at 0.40 in the fourth; asked while he goes, he brakes to 0.36 in two seconds and is back at 0.6 in
  three. HIS TEACHER HARDLY MINDS: walking on at 0.5 m/s through a whole round costs him 0.10 a decision for his place,
  of the 1.5 that a decision costs in all. If four times that is not enough, the term to write tomorrow is one that a
  slow drift feels and a metre does not drown in: his place's error, bounded, or the speed of his hips against the
  motion's.
  TRIED NEXT, one number of the recipe: his place weighs four times as much in the chunk's term
  (`aux.world_positions`, 1 since Dec 17: 0.09 a decision at 0.3 m off). Held to the round's end (4.10) taught him not
  to go at one and a half times the speed asked, and what holds him there is his place. From the policy 4.10's run began
  on, 720 rounds, this alone changed. THE BAR, set before it: alone he takes up 0.55 of the speed asked or more, and
  walks at 0.4 m/s or less where a stand is asked, and falls no more often than one judgement scatters. Then the
  night's second run takes it; its first, where whoever strays half a metre is put back, stays as it was measured.
  THE RESULT (21:44): UNDER THE BAR, not taken. After 720 rounds, a fall every so many seconds, his place weighing once
  and four times as much:

                        alone                       from noise             following
                        gentle   course   running   gentle  wild  course   gentle  wild  course
    once (n26)          620      128      374       353     24    41       19      11    23
    four times (n28)    72       43       57        62      12    24       16      7     19

  Behind motion matching he is nearer his place (45 to 65 cm where he was 68 to 124), a little farther off its poses,
  and he falls more, in all nine; how he stands was not read. The term is a distance squared: a metre off weighs a
  hundred times what 10 cm does, so four times as much is mostly four times as much for whoever is far, and he runs
  after his place at the cost of his feet. And a window is 0.2 s: what his place costs him there answers for a change
  of speed at a tenth of a second times twice the distance, 0.06 a m/s at 30 cm; his hips' speed, off by 0.5 m/s and
  squared, would answer at 1. That term is tomorrow's to write, not a heavier place.

4.14 THE NIGHT'S FIRST RUN, AS IT WILL RUN (Dec 22, 22:15 to 22:42; `n30_from_nothing`). Its trainer has changed since
  17:55, where that run was measured: the repair of 4.12, and what 4.11 left switched off. From nothing again, the
  same recipe, to round 720. THE BAR, set at 21:26, before it began: at round 720 he follows the three sticks with a
  fall every 3.5 s or more (4.2 at 17:55: 96 falls, so a judgement scatters by 10 %), and in training there are 30
  falls a round or less, all 256 characters together, over rounds 601 to 720 (26.0 then; "a minute" as first written
  was a wrong name for the same column). `answered` is not compared: a fall is read by another rule since.
  Under the bar, the cause is found before anything is launched.
  THE RESULT (22:42): THE BAR IS MET. The three sticks together, a fall every 4.6 s at round 720 (gentle 4.8, wild 3.4,
  the course 5.6); in training, 23.6 falls a round over rounds 601 to 720. In the first 240 rounds he lost his motion
  more often than this afternoon's, and only in getting up: 46 times a minute at round 104 where it was 34, the three
  other kinds the same. Whoever lies still and is asked to go is shown his way up at once now, and is given that way
  up more often than he can follow it. From round 240 on he falls less. (`n27` was this run, stopped at its start to
  let 4.15's trial go first.)

4.15 LONG STANDS (Dec 22, 21:32). In training a stand is asked for 0.5 to 3 s, a stop's one time in five; whoever lets
  go of the stick in the lab asks it for as long as he likes, and there he walks on (4.13). So of the stands asked for -
  a stop's, and the one after a lie - a share is long, 3 to 10 s, to the length of an episode
  (`task.stream.player.long_stand_share`, 0 by default: the stream as it was, to the bit). What is measured on the
  stream, the normaliser and the joints' boxes, is measured before any stand is long, so that a run can begin on the
  policy of one whose player asked for none.
  THE TRIAL (`n29_stands`): n26 again, from the same policy, 720 rounds, half of the stands long, that alone changed.
  THE BAR, set at 21:35, before it runs: asked to stand alone he goes at 0.35 m/s or less (n26: 0.54; median of the
  judged minutes, `obeys.py`), and falls no more often than one judgement scatters. Then the night's second run takes
  it. Its first is not changed, and what is not measured by 22:35 does not go in.
  THE RESULT (22:15): UNDER THE BAR, not taken: he falls more often alone, in all four. A fall every so many seconds,
  after 720 rounds:

                             alone                              from noise             following
                             gentle   course  running  dancing  gentle  wild  course   gentle  wild  course
    stands of 3 s (n26)      620      128     374      326      353     24    41       19      11    23
    half of them long (n29)  82       37      71       74       56      21    52       18      8     20

  In training he fell as often as before (19 falls a round, 20 before), and after 360 rounds he was the better one
  alone in all four: it is the last 360 that brought n26 on and not him. Why is not known. Whether he stands still is
  read tomorrow, with the judged long stand (8086f146): n26 goes at 0.58 m/s through its twenty seconds, alone, and 31
  of 32 never fall; from noise at 0.25, and none falls.
  SO THE NIGHT TRAINS WHAT WAS MEASURED BEST: n26's recipe, `02_steered.zon` as it has stood since 19:31.

4.16 THE NIGHT, READ (Dec 23, 07:33 to 07:55). `01_follow` ran 23:00 to 23:46, `02_steered` to 06:28, round 13,136,
  ended on Simon's word for 4.17's hour. Nothing broke: one start each.

    what (section 7)                                      the bar      round 12,960   13,136         11,520
    following a gentle stick, a fall every                120 s        132            99             29
    following a wild stick, a fall every                  30 s         49             45             22
    following the course, never fell                      28 of 32     4              2              1
      off its poses                                       5 cm         6.2            6.2            6.2
    the course on the input alone, never fell             16 of 32     20             16             4
      limbs' speed, and speed asked                       60 %, 70 %   68 %, 79 %     75 %, 89 %     82 %, 95 %
    shoved at 3 m/s while running, alone                  24 of 32     29             29             23
    told to dance 20 s, alone                             24 of 32     27             24             20
    asked to stand 20 s, alone: he moves at               0.15 m/s     0.52           0.67           not judged
    from noise, how the lab plays him: gentle, wild,
      the course, a fall every                            -            284, 67, 251   282, 49, 98    24, 16, 19

  ALONE, WHAT WE SET OUT FOR IS MET by the last two: he goes where he is asked, dances, lies down and comes up again
  (40 of the 45 who lay), and is shoved at 3 m/s. UNDER ITS BAR: the course behind a leader who goes on without him,
  and the stand.
  IT WAS STILL RISING: the share of characters that never fell, over the thirteen rows of a judgement, is 0.17, 0.35,
  0.31, 0.31 for the first four, then 0.24, 0.42, 0.36, 0.18, 0.57, 0.52.
  THE POLICY SWINGS, not the judging: from one judgement to the next all the rows rise or fall together, and the gentle
  sticks scatter by 6 to 11 of 32 over the last six where chance gives 3. Round 11,520 is bad at everything and 12,960,
  45 minutes later, good at everything: a night stopped at a clock's hour gives whatever it is then. The policy judged
  and played is the slow average, and it is not slow: it keeps 0.995 an update, 8 updates a round, so half is forgotten
  in 17 rounds, half a minute of a night of seven hours. TO TRY FIRST, by day: 0.9995 (`policy_average_decay`: five
  minutes), from round 12,960, judged every 360 rounds; its bar is set before it runs.
  WHAT HE LOSES HIS MOTION IN is getting up: 11 times in a minute of it at the night's end, 13 at midnight. Going down
  4.5, dancing 1.2, travelling 0.9. THREE WAYS UP OF THE 24 are lost most, in nearly every line of the console: up
  floor_2_3_2110 (40 times a minute of it), floor_2_2_8197 (31) and floor_2_3_1173 (22). After 4.17's hour, with three
  times as many episodes begun on the floor: 39, 29 and 22. Practice does not teach them. TO LOOK AT: whether Geno can
  do them at all; if not, 21 ways up are enough.
  HE STILL TAKES UP HALF OF THE SPEED ASKED (4.13): alone 0.62 + 0.52 x asked, motion matching 0.12 + 0.81 x asked.
  Asked 3.3 m/s he goes at 2.1, asked nothing at 0.5. The term on his hips' speed is the second thing to try.

4.17 AN HOUR ON GET-UPS (Dec 23, 06:29 to 07:32; `night17_hard/01_getups`). Simon, 05:39: "Is it possible to focus the
  remaining of the night on moves that are harder? Like getup to run transitions?" From round 12,960, the recipe of
  `02_steered` with three things changed: episodes begun on a fallen body 0.6 where it was 0.2 (at most half of the
  characters at once, a quarter before), `again_share` 0.8 where it was 0.5, the pushes back at 4 m/s in six minutes.
  A get-up to a run cannot be asked for by itself yet: a lie is asked for, and half of the ways up then run off. Asking
  for more lies changes what the joints' boxes are measured on, and the policy is refused: that needs a build.

                                                  round 12,960        13,136             after the hour (1,950 rounds)
    up from a limp fall, of 32                    26, in 2.9 s        31, in 4.5 s       32, in 2.9 s
    up from lying still, of 32                    8, in 6.3 s         31, in 7.5 s       32, in 3.4 s
    of those who lay down in the course, alone    22 of 26 up again   18 of 19           14 of 14
    from the floor to 70 % of the speed asked     3.6 s (5 of 6)      3.8 s (5 of 5)     3.4 s (4 of 4)
    the course alone, a gentle stick alone        20, 27 of 32        16, 26             8, 9
    asked to stand, alone                         0.52 m/s            0.67               0.67

  HE GETS UP FASTER AND EVERY TIME, AND HAS LOST GROUND WHERE HE WALKS. How much of that is the hour and how much is
  4.16's swing cannot be told from two judgements (round 1,440: 1 and 8 of 32; 1,950: 8 and 9). In training he lost
  each kind of motion a little more often than at the night's end, getting up 12.3 times in a minute of it. The rows on
  the course count too few to compare. NOT TAKEN for the page: round 12,960 is.

4.18 WHICH POLICY THE LAB PLAYS (Dec 23, 08:01 to 08:18; Charlie2, in the lab itself). Round 12,960 is bad at one thing
  the course does not show, since a lie there lasts two seconds: after 8 s on his back. So the night's last policy was
  counted beside it, the same starts and scripts, by a rule set before: it takes the page if it is up in 7 of 8 both
  ways and falls at most once in the other 31.

                                                                   round 12,960     round 13,136
    8 s on his back, asked to stand, up 12 s later:
      behind motion matching                                       6 of 8           8 of 8
      alone                                                        2 of 8           6 of 8
    behind motion matching, never fell: 20 s stands                8 of 8           8 of 8
      walks, curves, two pushes at 2 m/s, 12 s of dance            23 of 23         20 of 23
    asked to stand he drifts at: in the 20 s stands, behind it     0.10 m/s         0.14
      between the walks                                            0.30             0.43

  ROUND 12,960 STAYS. WHAT MAY CURE IT WITHOUT TRAINING: down, the lab plays him from the whole noise in 5 looks;
  played as on his feet, from a quarter of it in 1, he was up alone in 6 of 8 instead of 2. Eight starts are too few:
  32 each way are next (`rise_noise_share`, `rise_steps`, in `robot_lab`). FOR THE COURSE: a lie of 8 s beside the one
  of 2 s, so that the judge sees it.

4.19 A MEAN OF SAVED POLICIES: the slower average, tried without training (Dec 23; the bar written before the judging).
  WHY. What is judged and played is a slow average of the policy, half-life 17 rounds. Measured on the night's files:
  between rounds 12,960 and 13,136 it moves by 0.0075 a weight (rms, of weights of 0.066), nearly as much as the trained
  weights themselves (0.0081). Over that distance it smooths nothing, so a judgement reads a policy that swings, and
  which round is kept is partly luck.
  THE TEST (`zig-out/windows/ninth/n33_means/`). The mean, weight by weight, of the night's last two saved averages
  (12,960 and 13,136), of its last three (11,520 too) and of its last five (8,640 and 10,080 too). Each is judged as the
  night's own were, from the same starts.
  THE COUNT: ten counts of 32 starts, added. Alone: the course, a gentle stick, shoved while running, a dance. Getting
  up: from lying still, from a limp fall. Behind the leader, from noise: a gentle stick, a wild one, the course, a long
  stand. Round 12,960 has 233 of 320, round 13,136 has 241, the round after the hour on get-ups 212.
  THE BAR: 257 or more of 320, and no count more than 4 under the lower of rounds 12,960's and 13,136's. 257 is 16 above
  the better of the two: two standard deviations of such a sum if every start were drawn anew (sqrt(320 x 0.75 x 0.25)
  = 7.7). What passes is judged once more from another seed, beside both parents, before anything is built on it.
  THEN. A mean that passes goes to the lab's count, by Charlie2's starts; and the next training keeps a slower average
  (`policy_average_decay` 0.9995) with no run spent on the question. If none passes, the two runs prepared in
  `n32_average/` can tell: 1,440 rounds each from round 12,960, 0.995 against 0.9995, judged every 360.

4.20 HIS HIPS' VELOCITY AGAINST THE MOTION'S: the term 4.13 left to be written (Dec 23; the bar written before the run).
  WHY. Alone he is drawn to one speed. Asked to stand he goes at 0.47 m/s, asked 0.9 at 1.22, asked 2.5 at 1.88, where
  motion matching goes at 0.02, 0.98 and 2.13 (round 12,960; `obeys.py`). The rounds do not cure it: four policies
  judged this morning stand at 0.46 to 0.54. And his teacher hardly minds: a drift of 0.5 m/s costs him 0.10 a decision,
  by his place, of the 1.2 to 1.5 a decision costs in all.
  THE TERM (`robot_dynaflow.AuxWeights.root_velocity`, 0 by default). The squared distance of his hips' velocity over
  the floor from the motion's, where each decision ends. At weight 1 the same drift costs 0.25 more a decision, and
  pulls sixteen times as hard on his speed as 30 cm off his place does. Up and down is left out: it is the gait's, its
  steps at other times than his. The chunks N4a's kernels score, about a third, go without it. The console gives the
  term's share beside the others', every round.
  THE TEST (`n34_hips/01_hips_velocity`). The night's recipe from its round 12,960, 720 rounds (about 25 minutes),
  weight 1, nothing else changed. A policy is kept every minute, so means of them can be judged as in 4.19: the average
  never reaches the training in this recipe, and one run answers for every average.
  THE BAR. Alone, asked to stand, 0.30 m/s or less. Alone, asked 0.9 m/s, 1.10 or less. And the ten counts of 4.19 at
  218 of 320 or more: round 12,960's 233 less two standard deviations of chance. Met, the term enters the next recipe
  and the policy goes to the lab's count. Stands at 0.40 or more would say that the teacher is not what is missing, and
  what he is told is looked at next.

## 5. The day

THE LADDER. Each rung is a night that could be started as it stands. AT 20:00 THE TRIAL RUNS THE HIGHEST RUNG THAT HAS
PASSED ITS CHECKS, and the night runs the trial's own files. Nothing new enters after that.

    rung 1   the stream played beforehand: the 256 slots 15 s long, an hour in all, filled     the fallback
             before the start and never written again
    rung 2   256 live motion matching characters, followed; the table of hard motions;         DReCon, and more
             the foot that steps; the heading untilted
    rung 3   starting again from the body where told the input alone; the condition of 4.5     the design
    rung 4   real stumbles as the answer to a shove                                            if there is time

THE HOURS - my own estimates, builds of 6 minutes counted. BOB'S, from Simon's go in its session: the drag, the heap,
the tables and the stretches in 75 minutes, the foot that steps 40 later, the start from a body 45 after that.

    09:15   the decisions, one at a time; the go
    09:45   Bob: the drag, the heap, the tables, the stretches; then the foot that steps, the start from a body
            Alex: the input, the motion matching character, its copy on Geno, the player: rung 1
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

  THESE HOURS ARE FOR A GO AT 09:15. The evening does not move - the trial at 20:00, everything pushed by 21:30, the
  night at 23:00 - so a later go takes from the middle:

    the go by   what is left out
    12:00       the real stumbles and the second day test. The first runs from 17:15 to 18:15, and leaves an hour and
                three quarters to repair what it shows
    13:30       the dance too, and that time to repair: the day test ends as the trial begins
    15:00       the day test itself: the trial is the first look at the design
    later       rung 3: tonight he follows motion matching, and nothing starts again from his body

  THE GO CAME AT 12:04. The hours, then:

    12:05   Bob: the heap, the tables, the facing, the stretches; then the foot that steps, the start from a body
            Charlie2: the input's file; 4.7's measures; the course; then the lab's menu
            Alex: the motion matching character, its copy on Geno, the player
    12:30   the site's cut, published beside the rest (Simon, 11:24)
    13:45   LOOKED AT AND MEASURED: ten minutes of stream, 4.7's numbers, last night's policy following it. Rung 1
    14:00   rung 2: the slots, the restarts, the condition of 4.5, the table of hard motions
    15:30   rung 3: the answers, the body that is down
    16:45   the judge's course, the recipe, ten minutes from nothing
    17:15   THE DAY TEST, an hour from nothing: read at round 1,440
    18:15   what it shows, repaired
    20:00   THE TRIAL, and the evening as above

  AS IT WENT: rung 3 whole by 14:30, the day test from 14:36.

    14:36   THE DAY TEST, from nothing: stopped at 15:30, round 1,449
    15:31   nobody put back, from nothing: stopped at 15:47, worse at everything at round 360
    15:47   nobody put back, from the day test's policy: 4.10's table; stopped at 16:19
    16:22   TONIGHT'S RECIPE from nothing, going on over the first 45 minutes, its feet sliding: stopped at 16:49,
            judged at round 720
    16:49   the same with feet that step, from nothing: stopped at 17:44, round 1,491, worse than the day test at 1,440
    17:46   nobody goes on before 48 minutes, the pushes lighter, Bob's knee repair in: the trainer built
    17:55   THE TRIAL, brought forward: the night's own trainer and recipe from nothing. Round 1,440 as good as the day
            test's; round 2,160, at 19:07, no better alone than 1,440, where the afternoon's was: stopped at 19:10
    19:11   HELD TO THE ROUND'S END, from the trial's policy of round 1,440: 4.10's second table; stopped at 19:44
    19:44   the same with a tenth of the characters rehearsing to follow: 4.11's end, at 20:16
    20:15   what was ready merged, tested, pushed
    20:25   the repair of 4.12, from the same policy: it passes, at 20:57
    20:58   the gates, then THE SITE BUILT AND PUBLISHED (Simon, 17:47: "Take the time to merge and push and publish
            when stabilised")
    21:11   4.13's trial, his place weighing four times as much, to its round 720: under its bar, at 21:44
    21:32   long stands (4.15) written, tested, built; 21:44: their trial, to its round 720 at about 22:12
    22:07   Simon: "We start the run at 23h. In the meantime. Merge and push", and "And publish": Bob's paragraph merged
            and pushed (b4aff098), the site built from it. Twice, at 22:16 and 22:17, the build stopped on a file of
            Zig's library that could not be read, another each time: many compilers beside a run. Built with half as
            many, THE SITE IS OUT at 22:37 (pages 493b1093)
    22:15   the night's first run with the night's trainer, from nothing (4.14), to its round 720: it passes, at 22:42
    22:43   the night's folder, the dry run, the report; 23:00, the night

  THE CHECKS, a couple of minutes each: the same seed gives the same stream to the bit on 1 thread and on 14; an
  answered slot begins on the body within a millimetre, at its speeds; the condition at play equals the condition in
  training for the same state; a fallen body's get-up starts the right way up. Each with a mutation that turns it red.

## 6. Tonight's recipe

`recipes/seventeenth_night/`: one recipe in two runs, `01_follow.zon` for 1,440 rounds, then `02_steered.zon` on its
policy to the morning. Last night's (`recipes/sixteenth_night/one_policy/01_one_policy.zon`), with only this changed:

    the motion       the stream (4.2, 4.6), 256 characters steered live, in place of 16 takes and their mirrors
    begun fallen     on the bodies he is left on and on 256 limp falls, a fifth of the episodes, answered by 4.3
    what he reads    the input and the path behind the body (4.5) in place of last night's orders
    once he strays   put back in the first run, as last night; in the second held to the round's end, and answered from
                     where he is before the next (4.10)
    the pushes       one every five seconds, to 4 m/s over four hours; it was one every three, to 5 over two. He must
                     now live with what each push does to him, and is judged at 3
    dropped          `carry_on` and the clips' curriculum, which slots have no use for
    judged           by the course and the other players' minutes too, on seeds never trained on (7)

Kept as they were: the policy's width (1,024), the flow times (35 % tracking), the rehearsal (45 %), the end of an
episode half a metre off, the judgement every 1,440 rounds. The network and its learning are last night's: if tonight is
better, it is the stream, the going on, the lighter pushes, or on the floor the untilted heading.

## 7. The bars, set before the run

THE COURSE, a minute of inputs, 32 characters, seeds never trained on: stand, walk, turn left, run, turn back, stop, lie
down, stay 2 s, get up running, run a circle, stop, dance 10 s, stop.

    what                                                       last night            the bar
    following motion matching behind a gentle stick            a fall every 15 s     every 120 s or more
    following it behind a wild stick                           a fall every 5 s      every 30 s or more
    following it through the course, no fall                   not measured          28 of 32, 5 cm off (median)
    the course on the input alone, no fall                     he stands             16 of 32
      and he moves: limbs' speed against the stream's          about an eighth       60 % or more
      and he goes: speed asked, way asked                      the first way only    70 %, within 30 degrees
    up again from a limp fall in 6 s, following                -                     28 of 32
    up again from a limp fall in 6 s, input alone              1 of 32               16 of 32
    shoved at 3 m/s while running: up, or up again in 6 s      -                     24 of 32
    told to dance 20 s, input alone                            32 of 32, standing    24 of 32, limbs at 60 %
    asked to stand, input alone: he moves at                   not measured          0.15 m/s or less

  THE LAST ROW WAS SET AT 20:40, before the run: no row of the judge's says it. Round 720 of 4.10's went at 0.67 m/s
  where he was asked to stand on the gentle stick (0.83 at round 360), 0.55 in the course; with no noise in his choices
  as much, so it is what he has learned. Motion matching itself moves at 0.02. Read from the judged minutes
  (`--course-motions`): the hips over half seconds, once the stand has been asked for 1.5 s.
  A STANDER MUST FAIL: every line that counts falls is read with the limbs' speed beside it. One judgement scatters by
  about 4 of 32, so the last three are read together.
  THE BARS STAND ON `following`, the leader who goes on without him and the tracking's flow time, as they were set
  before anything was measured. Nobody plays him so any more: the row to read beside them is `from_noise`, the way the
  lab plays him behind motion matching (4.11), whose falls are counted as those of one alone are.
  THE FIRST DAY TEST passes if, at round 1,440, he moves (30 % of the stream's limb speed on the input alone) and turns
  after the first change of way. If he stands there too, 2.2 is wrong, and the night takes rung 2 while I look for why.
  IT ALSO TESTS 2.8: at round 1,440 each second of his motion has been practised about 700 times. He should follow the
  gentle stick better than last night's policy of round 1,440 did (a fall every 6 s); if not, practice is not the
  reason.

## 8. The risks

  * THE ANSWERS DO NOT CURE THE STANDING. Then 2.2 is wrong or not the whole of it. The first day test says so by 16:00,
    and the night still trains a better tracker (2.8): technique 2 gains whatever happens.
  * THE ANSWER ITSELF IS UNPHYSICAL: a body tipping over, asked to stand. 4.3 sends it to the way down, not up.
  * EVERYBODY LIES ON THE FLOOR in the first hours. The quarter of 4.4 holds it.
  * TOO MANY MOTIONS FOR EIGHT HOURS. Answered by 2.8: ten minutes of it. The table shows which rows never improve.
  * TOO FEW: he follows what he practised and nothing else. The bars are read on seeds never trained on, and the lab's
    stick is one more; tomorrow's night can add what is missed.
  * THE STREAM IS JERKY WHERE IT BLENDS. Measured at 11:00: no sharper than the takes (2.8).
  * THE MACHINE: 15 GB of memory, one large build at a time. The database is small now: about 40 MB for the running
    (1,330 bytes a frame, by Bob's count), where the 73 minutes would have been 350. Windows Update is not paused, and
    the GPU's power cap is still unexplained.
  * THE DAY IS SHORT. The ladder is the answer: at any hour there is a rung to start from.

## 9. What Simon decides

Asked one at a time, the recommendation first. ALL FOUR ARE DECIDED since 12:04, Dec 22: asked at 11:54 "Shall I start
building it now, with a character you control by speed, direction and an action (move, lie down or dance)?", with fewer
motions, each practised more, Simon answered "Yes build". So D34 is (a) and D35 is (a).

  D32 WHO FOLLOWS WHOM, WHEN HE IS TOLD THE INPUT ALONE. DECIDED (Simon, 09:08: "A is my answer"): THE MOTION MATCHING
    CHARACTER STARTS AGAIN FROM THE SIMULATED BODY, EVERY ROUND (1.1 s). Not taken: that he always follows, as in DReCon
    (told the input alone, he would again be scored against somebody he cannot see); a new start at every decision (it
    forgives every drift, at 11 to 33 times the work).
  D33 WHICH GET-UP. SETTLED BY THE STRUCT, unless Simon says otherwise: one that fits the way he lies; one that runs on
    when a speed is asked. Not taken: the lie-down's own, as captured (56 fixed pairs); any at random (from his back
    into a rise from his front, he would spin on the floor as no body can).
  D34 WHAT IS IN THE INPUT STRUCT. No text: decided (Simon, 09:06). Its fields: DECIDED (Simon, 12:04), (a).
    (a) TAKEN - WHAT A PLAYER WANTS: velocity, facing, action (4.5). FOR: the smallest; motion matching is played
        by the same one, so training hands him exactly what gameplay will; no takes needed at play. AGAINST: gameplay
        cannot say "be there in half a second".
    (b) THE PATH: where he is to be, and facing, in 0.33, 0.67 and 1 s, and the action. FOR: exact, for an AI on a path
        or a scene. AGAINST: gameplay must make paths that a body would take, and last night's stick did not (2.1).
    (c) BOTH: (a) always, the path beside it when gameplay has one, in half the training. FOR: serves both. AGAINST:
        part of the night goes to a second way of saying the same.
  D35 WHAT IS IN TONIGHT's STREAM. Asked anew at 11:37, after 2.8. DECIDED (Simon, 12:04), (a).
    (a) TAKEN - RUNNING, THE FLOOR, ONE DANCE, AND FEW MOTIONS OF EACH: the 274 s of running that motion matching
        plays most, twenty ways down and twenty up, a minute and a half of dance: ten minutes in all, where last night
        had 36. The real stumbles if the first day test is good. FOR: each second practised thousands of times, which is
        what 2.8 says was missing; the stick is answered as well as over everything. AGAINST: fewer ways to do each
        thing.
    (b) RUNNING AND THE FLOOR. FOR: still less to learn. AGAINST: no dance tomorrow morning.
    (c) ALL OF LAFAN1's RUNNING, ALL 56 VISITS, THE DANCES. FOR: the most various. AGAINST: 2.8.

  NEEDED BESIDES: Simon's word to Bob, in Bob's own session, to commit its work and merge main; claude.md's line 4902 on
  file-structs (Charlie2's text is ready in `file_struct_plan.md`, section 5).

## 10. Who does what

  ALEX (leader)       this plan, the input, the motion matching character, the stream, the trainer, the judge, the
                      night; alone runs git in main.
  BOB                 `motion_matching.zig`, 4.8's first row, in its order. Its own page's builds after
                      Firstpersonphysics.
  CHARLIE2            at the go: `character_input.zig`, 4.7's measures over poses, the judge's course as data, then the
                      lab's menu against the single character of `robot_stream.zig`.
  FIRSTPERSONPHYSICS  its two commits are in main since 11:27 (6d00bb57, 9861db08): the excluded pairs of a robot built
                      into a scene, the contacts. The night needs neither: he trains on robot.zig's own floor
                      (`.robot_floor`), and no training step calls zimrphysics.
  CHARLIE ASSETS      in main since 11:10 (9394035e). The robot family's fixtures move to the asset table once the night
                      has been read, not today: they are in files that this plan changes.
  THE MACHINE: the day tests (15:00, 17:30) and the trial (20:00) hold the GPU; no large build beside them.

## 11. What stays from v9

  THE BETS A to E, the gates, the two papers (v9's sections 1 and 3): the reason for all of this, untouched. Tonight is
  bet B's, generation, with a new teacher.
  DECISIONS IN FORCE: D14 to D28, D30. STILL OPEN: D29 (a judge's metres), D31 (which chunks learn), after tonight.
  THE RULES (v9's section 7, v8's before it): equal rounds; bars before runs; every piece with a check and a mutation; a
  tracker judged in the boxes D22 names; no long test by day but the two of section 5, which Dec 9's word allows.
  PARKED WHERE THEY WERE: the shortcut, self-teaching, the device teacher; tracks J, W, K, N; get-ups from noise (4.8).
  THE ANNEXES: `dynaflow_plan.md`, `dynaflow_vs_paper.md`, `nablamimic_plan.md`, `nablamimic_study.md`.
  NOT DONE FROM v9, and still wanted: robot_3d's bisect; tools/physics_audit.zig, which no longer compiles.

## 12. The journal

- Dec 22, 08:30 to 09:10: v10 WRITTEN on Simon's ask, by claude.md's "MAKE A PLAN". Studied for it: v9 whole; the
  fleet's clips, slots, starts and bins; the learner's window and its draws; the trainer's round; Bob's controller,
  database and feet; the copy onto Geno; LAFAN1's floor and running, measured and drawn. Bob measured a step's cost and
  tried the forced stretch on a temporary copy of its file.
  CORRECTED ON THE WAY: "25 get-ups that run on" (a scan by hips height) became 16 once the bodies were drawn and looked
  at every 0.1 s: the nine others sat or knelt.
- Dec 22, 09:04 to 09:20: SIMON ANSWERED D32 ("A is my answer") and gave METATRON's page: no text, a small input struct
  from gameplay. Read whole (2.6). The condition is now that struct (4.5): the state one-hot and the path ahead are gone
  from it, the player's own input is there instead. "What is drawn is told" (idea 13) came of it, and two thresholds for
  being down. D33 is settled by it, D34 asked anew. Last night's trainer was built before 1fd51fea: its engine misplaced
  contacts of a sphere against a capsule, a pair Geno never has, so its readings stand.
  CHARLIE2 READ 4.9 AGAINST THE CODE: which way is up, the frame before a slot's first, the judge's cap, the pull's
  moment. The first three checked in the code by me, the last by its arithmetic; all are in 4.1, 4.5, 4.8 and 4.9.
  BOB READ v10 for how it uses its file: seven corrections, two of them to its own numbers of the morning. The heading
  on the floor (2.7), the drag (2.3), the spring and the anchor inside its start (4.3), the foot that steps moved from
  rung 4 to rung 2, the stick held between two chunks (4.5). Its point on not starting again at every decision at play
  no longer applies: at play the policy reads the input itself.
  LANDED MEANWHILE: zbuild's fix (9085d2f5): on Windows a stopped build is stopped whole.
  BEFORE THAT: zimr_charlie be28fe90 in main (the six file-structs; lint starts again on Windows, green on main;
  the robot tests 1,463 passed on zimrphysics as of 1fd51fea).
- Dec 22, 09:36 to 09:45: BOB'S PLAN READ, its 4.1 to 4.8 agreed, six requests sent (now in 4.8's first row).
  MEASURED FOR IT: are our 60 frames a second 30 with one put in between? Not the plain middle: on four takes the worst
  joint of a frame is 0.3 to 1.0 degree from the middle of its neighbours in the median, on the half that is nearer.
  The stream keeps the 60.
- Dec 22, 09:45 to 10:05: TWO FIXES, neither the plan's own work. THE NIGHT'S QUEUE (94004800): on Windows it let go
  of a trainer's streams before ending it, so a trainer that never spoke again held it for good. The trainer is ended
  first now. Its test (`test-geno_trainer`, in the gate) watches a quiet shell, and fails on the old order. Tonight's
  trainer must be built from a main that holds it. A PAGE'S RUNTIME (33b9dd13): a web app built alone installs
  `web/zimr.js` too, in zimr and in a project that depends on it. Found by Bob.
- Dec 22, 10:10: CORRECTED, and nothing of the plan moves: TRAINING NEVER CALLS ZIMRPHYSICS. The floor is made by
  robot.zig's own plane functions (`Task.contacts`, `.robot_floor` since Nov 11; the DynaFlow+ trainer refuses the
  other source, and the device uses the same functions). I had taken the box of `Fleet.floorWorld` for his floor: each
  character has one, and it is never stepped. Found when Firstpersonphysics asked what depends on zimrphysics' box
  against box: no training does; the older robot pages and the robots' tests step it.
- Dec 22, 11:11: WAITING FOR D34, and nothing built. The hours are redone for a later go (section 5). LANDED MEANWHILE:
  zimr_charlie (9394035e), read whole before; lint, the trainer's check and the asset corpus green on main. READ for
  Firstpersonphysics: its change to `robot_mjcf.zig`, which builds Geno's model too - the same excluded pairs as before;
  one guard asked for (an empty name finds no body), put back and tested.
- Dec 22, 10:45 to 11:50: "CAN HE FOLLOW A STREAM AT ALL?", asked before building anything on it, and the answer changed
  the plan (2.8). Measured with a throwaway program that calls the engine's own judge, checked first on the judge's own
  clips (1,969 steps and no fall on each, as judge.csv has it). CORRECTED BY IT: "the best tracker so far" (2.1), which
  rested on four short clips; all 73 minutes of running in the stream; the mirror. Two of the nine takes measured one by
  one were only partly in what he trained on, and are left out of 2.8's table.
  SIMON, 11:24: "As soon as ready, sync, push, publish when all stable." IN MAIN SINCE: the cloud's cubyz (cb1fd5f7),
  Firstpersonphysics' two commits (9861db08), Charlie2's button in the lab (f23811b2). The cut for the site is at 12:30.
- Dec 22, 11:51 to 12:10: THE FLOOR ON GENO, measured (4.2): short enough that all of it could be practised, and raised
  out of the floor in nearly every frame. THE GO: Simon, 12:04, "Yes build". Bob has its own go for its six pieces since
  11:12 ("yes, build all six and push each to main"). Charlie2 has its four pieces in order. RUNG 1 CHANGED SHAPE: no
  file of its own, but rung 2's slots, longer and filled once, so that what the fallback needs is a part of the design.
- Dec 22, 12:10 to 15:23: BUILT, rungs 2 and 3 at once: `matched_character.zig`, `robot_stream.zig`, `robot_course.zig`,
  the slots and the answers in the fleet, the condition of 4.5 (4933834c), the recipe and its launcher. Charlie2: the
  input's file, the stream's measures, the lab's follower. Bob: the tables, the stretches, the start from a body. THE
  SITE published at 13:24. All three branches in main at 15:15 (83c5bab1), 805 tests passed on that tree.
- Dec 22, 14:36 to 15:30: THE DAY TEST, 1,449 rounds from nothing, and what it said. He moved and turned as asked, so
  2.2 was right; and alone he fell every 2 to 3.5 s, no less at round 1,440 than at 720. He was being put back on a
  perfect pose every 1.6 s.
- Dec 22, 15:31 to 16:20: TWO TESTS OF THAT ALONE. Nobody put back from the first round on: worse at everything after
  360 rounds. Nobody put back from round 1,440 on: 4.10's table. So the share opens with the hours. THEN, not yet
  measured beside the other: one who strays is answered from where he is at once (34ee8910).
- Dec 22, 16:20 to 16:30: THE DAY TEST'S POLICY CANNOT BE TRAINED ON by a trainer built since: the joints' boxes, which
  a pose command is a place in, are measured on the takes AND on 14 minutes of stream, so every change of the motion
  matching moves them, and the trainer refuses. Tonight's trainer has to be kept beside its policies: without it no
  policy of the night can be judged again or trained on. BOB'S FLOOR FIX on Geno, 4,096 answers to bodies that fall or
  lie: no leap left, no spin; those who lie are shown 5 mm over the floor in the median, the highest tenth 11 cm over
  it after a tenth of a second and 1 cm after half a second.
- Dec 22, 16:30 to 16:55: ROUND 720 OF TONIGHT'S RECIPE FROM NOTHING (4.10's second table), its feet sliding; the same
  with feet that step since 16:49. THE JUDGED MINUTES CAN BE WATCHED (3afaa5dd): `--judge-saved --course-motions=<file>`
  writes the first 8 characters of each of the course's trials, body by body, his own beside motion matching's, with
  what was asked of him and where he fell. A fall every so many seconds says that he falls; this is to see how.
- Dec 22, 17:00 to 17:25: THE FOOT THAT STEPS at round 720 trains as well as the one that slid: it stays (4.10). A
  THIRD LEADER in the judge (215e455b), who begins again from his body as training's does: at round 720 he falls half
  as often behind it as behind the two others. THE JUDGED MINUTES, READ FOR THE FIRST TIME, by a portable trainer
  beside the run (4 min, 19 MB): on the input alone at round 720 he does not walk yet when told to; he stands, bows
  until he counts as fallen, and of 24 so counted on the course, the gentle stick and the shoved run 16 were up again,
  10 of them within a second. THE STREAM's HARDEST PIECES are three ways up from the floor, lost about 100 times a
  minute practised early on and 32 to 48 after 2,160 rounds: they come with practice, so nothing is taken out.
- Dec 22, 17:40 to 17:55: ROUND 1,440 OF TONIGHT'S RECIPE FROM NOTHING was worse than the day test's at everything he
  follows (4.10): going on, opened over the first 45 minutes, kept him from learning to follow. The run stopped at
  round 1,491. `GoingOn.from_hours` (b24f7bcb): nobody for 48 minutes, then everybody at once. The pushes lighter
  (section 6). BOB'S KNEE REPAIR IS IN (056e7967): after a start from a body a knee could turn at 67 rad/s in one frame;
  25 at most now on 6,000 bodies. Tests: 370 passed on that merge (7 skipped), 361 with `from_hours` (5 skipped).
- Dec 22, 18:20 to 18:40: BEHIND MOTION MATCHING HE PLAYS FROM NOISE (4.11), measured by Charlie2 in the lab; the judge
  reads it so (2b62b10c), its falls by what he was asked. Tests: 361 passed (5 skipped), ten mutations caught.
- Dec 22, 19:07 to 19:30: THE EVENING'S TEST SAID THE NIGHT'S RECIPE WAS WRONG, AND WHY (4.10). Alone he was no better
  after 625 rounds of going on. One suspect, tried alone: the answer on the spot, written after the afternoon's run that
  learned, and never compared with it. Held to the round's end instead, 360 rounds do what the afternoon's did. The
  night is two runs now, the path measured. THE LESSON: a repair that "looks like the same thing, gentler" is another
  method, and is compared with the one that worked before anything is built on it.
- Dec 22, 19:30 to 20:16: HELD, 720 ROUNDS: the best policy yet, alone and behind motion matching from noise (4.10).
  WHAT HIS FALLS ARE, read in the judged minutes: at round 360 mostly dives - he speeds up to 3 or 4 m/s where 1.4 is
  asked, his hands reach the floor, and he is up again within half a second; at round 720 none is left on the gentle
  stick, 18 on the wild one. NOBODY REHEARSES TO FOLLOW (4.11's end). WHAT IS LEFT: standing up again after he has lain
  down on purpose. Motion matching showed one lying body in three a way down first: repaired (4.12, d5a323fb), its test
  catches both mutations; 371 tests passed (7 skipped).
- Dec 22, 20:03 to 20:16: Charlie2 put the policy of round 720 on the page and saw him tip over behind motion matching
  1.2 s after the start, standing. The page computes what the native lab does, to every printed digit; the fall is his,
  with the default seed (2612). The judge hardly sees it: 15 % of the gentle stick's pieces are stands of 2 to 4 s, and
  1 of 32 fell in the whole minute. So it is rare, or it is the lab's start, which is not the judge's (his characters
  begin on motion matching's pose after it has settled for a second). Charlie2 counts it over many seeds. FOR TOMORROW,
  with Bob motion matching: asked to stand, motion matching repeats the same 14 frames of a take, from one search to
  the next, 4 times a second - the hips up and down by 2 mm or less in eight stands of fifteen of the trainer's own
  stream, by 5 to 21 in seven. HE DOES NOT STAND STILL EITHER, and not for that: his hips sway slowly, half a time to
  once a second, with nothing at 4, while he steps about at 0.5 to 0.7 m/s (section 7's last row).
- Dec 22, 20:25 to 21:05: THE REPAIR OF 4.12 PASSES (its table), and the night's trainer has it. HE WALKS ON WHERE A
  STAND IS ASKED because alone he takes up half of any speed asked (4.13): three explanations looked for and not found,
  one number of the recipe left to try. CHARLIE2, at 20:43: the fall 1.2 s after the lab's start is the lab's, whose
  leader began unsettled: 2 of 24 fell so within 3 s, none of 24 where he had stood a second first. And at 20:58: last
  night's policy, asked only to stand behind a leader that it pulls, falls 8 times in 8 between 7.3 and 7.6 s, none of
  12 having fallen within 5. FOR TOMORROW: the training's player asks for no stand longer than 3 s and the judge for
  none longer than 4, so neither would have shown it. Longer stands in the stream, which train only from nothing (a
  policy is refused once the stream's errands change), and a judged stand of 20 s.
- Dec 23, 05:28 to 07:55: THE NIGHT READ (4.16) AND ITS LAST HOUR GIVEN TO THE GET-UPS (4.17). The policy for a player
  is round 12,960, its file written by the night's own trainer. Alone he does what was asked for; the policy swings
  from one judgement to the next, and three ways up are never learned. NEXT, in this order: a slower average of the
  policy, the term on his hips' speed, the three ways up looked at, a get-up to a run asked for by itself.
