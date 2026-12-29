# robotgpu plan v10 - DynaFlow+ trained on a live motion matching character

STATUS (Dec 27 2026, 12:50): HANDED OVER to Simon's project in the cloud. READ 4.32 FIRST: which network does what, what
helped, what comes next, how a night is made and judged, where everything lies, what waits for Simon.
ONE NETWORK CARRIES HIM IN PHYSICS, DynaFlow+, THE FOLLOWER (4.25), behind motion matching; THE IMAGINER, which makes up
motion by itself (4.24), has led nobody in training since Dec 25. The twenty-first night (4.31) gave him big steps and
speed; the first second after a new wish did not come.
THE TWENTY-SECOND NIGHT (4.35; a target that a body can do, 4.33; limbs from soft to rigid and a price on trembling,
4.34) gave a walker who does not fall, takes longer steps and spends 40 % less. WHAT IS NEXT: he goes into the game's
first try. All else that is open: 4.26 i, the one list.
THE TWENTY-THIRD (4.36; its README under `examples/geno_lab/recipes/twenty_third_night`): the quickest walker and the
steadiest, two networks and not yet one; a light body that lands half as hard; and what makes the game's force strong,
which is how it holds him (w, x). The game keeps the network of the twentieth night and gets another hold.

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
  1  the goal                                    7   the bars set before that night
  2  what we knew on the morning of Dec 22       8   the risks seen then
  3  the brainstorm: every idea, kept or not     9   what Simon decides (D32 to D36)
  4  the design, then each day's work, in order  10  who does what
  5  Dec 22, hour by hour                        11  what stays from v9
  6  the recipe of its night, the seventeenth    12  the journal
  4.32 is the handover of Dec 27: read it before all others. 4.33 to 4.37, the last parts of 4: what came of its c.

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
  (CORRECTED Dec 24: a round is 1.1 s, not 0.2. His place answers at about 0.33 there: a third of the speed's, not a
  sixteenth. The table above stands, and so does its conclusion: a heavier place cost him his feet.)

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
  JUDGED ON THE LONG STAND (Dec 23, 10:14): half of the stands long did not teach him to stand. Alone, asked to stand,
  he walks on at 0.65 m/s, from noise at 0.38, where n26 went at 0.58 and 0.25.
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
  THE RESULT (09:30): NONE PASSES. The best is 3 under the bar, and by that rule no mean is taken.

    of 32                                        round 12,960  round 13,136   the last two   three   five
    alone: the course                                 20            16             22          18      16
    alone: a gentle stick                             27            26             25          25      24
    alone: shoved at 3 m/s, running                   29            29             29          25      29
    alone: a dance                                    27            24             29          32      32
    getting up: from lying still                       8            31             21          32      32
    getting up: from a limp fall                      26            31             27          32      32
    behind the leader: a gentle stick                 26            26             29          26      28
    behind the leader: a wild stick                   13             9             14           9       6
    behind the leader: the course                     25            17             19          17      23
    behind the leader: a long stand                   32            32             32          32      32
    TOGETHER, of 320                                 233           241            247         248     254

  The sum rises with each policy averaged, which is worth more than any one of these numbers. With three or five he gets
  up every time, both ways, in 4.8 s where it took 6.3 to 7.5, and dances through. A wild stick behind the leader gets
  worse, 13 to 6. How fast he goes is the same in all: averaging does nothing for the drift, which is the next
  section's.
  ONE MORE LOOK, by other eyes. Charlie2 counts rounds 12,960 and 13,136 in the lab, on starts and sticks of the lab's
  own, and the mean of five beside them. Its rule was written before it began (the board, 09:35): getting up at least 8
  more of 64 than 12,960; standing, walking and curving at most 2 more falls of 96; pushed or dancing at most 4 fewer of
  64 on their feet; no more than 0.05 m/s of drift added.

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
  weight 1, nothing else changed. I first wrote here that a policy is kept every minute, for means to be judged: it is
  not. A DynaFlow+ run wrote its policy only when it was judged, and its recipe's `save_minutes` and
  `checkpoint_every_iterations` did nothing. Mended for the next build (09:43): a night cut short loses two minutes
  where it lost up to 45, and every 500th round is kept.
  THE BAR. Alone, asked to stand, 0.30 m/s or less. Alone, asked 0.9 m/s, 1.10 or less. And the ten counts of 4.19 at
  218 of 320 or more: round 12,960's 233 less two standard deviations of chance. Met, the term enters the next recipe
  and the policy goes to the lab's count. Stands at 0.40 or more would say that the teacher is not what is missing, and
  what he is told is looked at next.
  THE RESULT (10:10): THE DRIFT IS GONE, AND A TURN ABOUT AT A RUN THROWS HIM DOWN. Alone, asked to stand, he goes at
  0.12 m/s where round 12,960 goes at 0.47; asked 0.9, at 1.00 where it goes at 1.22; asked 3.1, at 2.14 where it goes
  at 2.02. He gets up from lying still and from a limp fall 32 times of 32, and dances 32 of 32. But the ten counts are
  210 of 320, 8 under the bar: the course 5 of 32 alone (20) and 7 behind the leader (25), the wild stick 3 (13), shoved
  22 (29). The policy goes nowhere.
  WHERE HE FALLS (`what_before_falls.py`, the watched trials). Asked to turn about at a run, 10 falls of 18, a third of
  a second to a second and a half after he is told; round 12,960 falls there once in 46. Asked to start at a run, 4 of
  21 against 1 of 29. Nothing else is worse. WHY: the term is a square. Three quarters of it come from gaps over 1 m/s,
  which are a quarter of the time (`velocity_gaps.py`, the course alone), and a turn about from 3 m/s begins with a gap
  of 6: it pulls twelve times as hard as the drift, and he learns to brake harder than his feet can.
  NEXT (4.22): the same pull on a small gap, and one that grows no more past half a metre a second.

4.21 NOBODY ANSWERS FOR WHAT IS ASKED NEXT (Dec 23, 09:50 to 10:10; the bar written before the run).
  WHAT IS SEEN (`drift_way.py`, the judged long stand). Asked to stand, alone, he stands a second or two, his neck 4 to
  6 cm ahead of his hips, then walks straight ahead at 0.4 to 0.8 m/s for as long as he is watched: 15 stands of 16,
  round 12,960's and the mean of five's, and never to a side or turning. Behind motion matching the same policy stands
  upright, and still, 16 times of 16. And a stand is only the end of it: alone he goes at 0.62 m/s and 0.52 of what is
  asked, faster than asked below 1.3 m/s, slower above.
  WHY, AS I READ IT. A choice's gradient comes from the whole round after it, up to 1.1 s, and the player changes his
  mind every 0.5 to 3 s. So what a choice is taught while a stand is asked holds what would have served whatever was
  asked next. It cannot know what: the best it can do is to be ready for the mean of it. And after a stand he is nearly
  always asked to go ahead (`Player.travelErrand`: straight on within 10 degrees, a start within 120, a turn within 90;
  one kind in five turns him back). To lean ahead costs little while he stands and saves much when he is asked to go; to
  hold back at a run is the same bet. Behind motion matching the sites tell him what comes, so he has nothing to guess.
  THE CHANGE (`learner.supertrack.dynaflow.cuts_at_new_input`, off by default). Where what a character is told changes,
  his walk back is cut (`gradient.Window.beginPieceAt`): what comes from there on is answered for by the choices made
  from there on. The piece before it ends as one alive. Tested: what the earlier choices are taught is the same to the
  bit whether 1 m/s or 3 is asked after them, and without the cut it is not.
  WHAT ALREADY SPEAKS AGAINST IT (10:14). The policy that trained with half of its stands long, 3 to 10 s, had nothing
  new asked of it in most of its standing, and walks on as the others do (4.15). So the drift is more likely the
  teacher's (4.20) than a bet; the cut is tried for what it may do at a run, and after 4.22.
  THE TESTS, each 720 rounds from round 12,960, about 25 minutes. `n36_control`: the night's recipe with nothing
  changed, which every test of today is held against. `n37_cut`: the same with the cut, alone.
  THE CONTROL (10:44). 720 rounds more of the night's own recipe: 252 of 320, where round 12,960 has 233 and the night's
  last, 13,136, 241. He gets up 32 times of 32 both ways and dances 32 of 32, which 12,960 did not: so that is the
  rounds' work, not a term's. The drift stays: asked to stand alone he goes at 0.54 m/s, and at 0.70 and 0.48 of what is
  asked. The square of 4.20 cost 42 of 320.
  THE BAR FOR THE CUT, against the control judged the same way. Alone, asked to stand, at most half the control's speed.
  Alone, the slope of his speed over the speed asked at least 0.10 more than the control's 0.5 or so. And the ten counts
  no lower than the control's by more than 15 of 320. Met, it enters the next recipe.

4.22 HIS HIPS' VELOCITY, ITS SQUARE EASED (Dec 23, 10:20; the bar written before the run).
  WHY (4.20). At weight 1 the term cures the drift, and makes him brake at a turn about at a run harder than his feet
  can. A square pulls in proportion to the gap: 0.94 on a drift of 0.47 m/s, 12 as a turn about from 3 m/s begins.
  Nobody can close a gap of 6 m/s in a tenth of a second, so all that pull past the first metre a second teaches nothing
  that can be done.
  THE CHANGE (`robot_dynaflow.AuxWeights.root_velocity_bound`, 0 by default: the square, to the bit). Past a gap of b
  the square is let out into a slope (`easedSquare`, the pseudo-Huber loss): 2 b^2 (sqrt(1 + gap^2 / b^2) - 1). With b
  at 0.5 m/s the drift is pulled with 0.69, a gap of 6 m/s with 1.0.
  THE TEST (`n38_eased`). As 4.20's, weight 1, b at 0.5: 720 rounds from round 12,960, held against `n36_control`.
  THE BAR. Alone, asked to stand, 0.30 m/s or less. Alone, asked 0.9 m/s, 1.10 or less. The ten counts no lower than the
  control's by more than 15 of 320, and the two courses, where the turn about is, no lower than the control's by more
  than 6 of 64. Met, it enters the next recipe and the policy goes to the lab's count.
  THE RESULT (11:13, the run's own judgement): THE DRIFT IS CURED, THE TURN ABOUT IS NOT, AND THE BAR IS NOT MET. Asked
  to stand, alone, he goes at 0.18, 0.22 and 0.26 m/s on the three sticks, where the control goes at 0.61, 0.78 and
  0.75. But the two courses hold 29 of 64, the control's 39: ten fewer, where six were allowed. Behind the wild stick 5
  of 32 stay up, the control's 11, and handed the motion's chunk behind the gentle one he falls every 73 s against 143.
  The term does not enter and the policy goes nowhere. 4.23 moves the question itself: a pull on his hips' speed does
  not make him step.

4.23 THE STEP BACK (Dec 23, 10:47 to 11:20; the study; decided at 11:52, and built in 4.24).
  Simon: "Take a step back. The character does not generate any dance or walking now. It is clearly going to the
  average. And we get stuck in poses. So we need to get more diversity. And maybe have bigger chunks, and go more in
  velocity space, to get larger feet velocities and good large steps. Back to drawing board. Brainstorm ideas. Also look
  at our backlog. Is there something missing that will help?"
  HE IS RIGHT, AND MY COUNTS HID IT. The ten counts of 4.19 count who stays up. A body that shuffles where it should
  walk, or stands still where it should dance, stays up best of all: they rewarded the average. The judge printed the
  rest every time, and I did not read it: what he generates alone has a coverage of 0.012 in five looks and 0.008 in one
  (the control); DynaFlow+'s paper has about 0.25 in five.
  A. WHAT IS MEASURED. Round 12,960; the steps are eight characters' a trial (`steps.py`, `after_restart.py`), the falls
  32's. A LOOK is one pass of the policy over a chunk before it is played.
                                              motion      handed the      by himself,   by himself,
                                              matching    motion's chunk  one look      five looks
        walking: a step, m                    1.19        1.23            0.33          0.28
                 a foot's lift, cm            15          15              6             6
                 steps a second               2.5         2.6             5.5           4.8
                 up after 60 s, of 32         -           20              27            11
        running: a step, m                    1.82        -               0.69          1.94, the feet low
        dancing: his whole body hardly moves  1 %         -               21 %          5 %
        after 720 rounds more of the same recipe (`n36_control`):
        walking: a step, m                    1.19        1.18            0.40          0.63
                 up after 60 s, of 32         -           17              26            1
        dancing: his whole body hardly moves  1 %         -               98 %          22 %
  HOW FAR HIS FEET AGREE WITH A MOTION THAT HAS JUST BEGUN ON HIS OWN BODY: the two feet's velocities, seen from the
  hips, against motion matching's; 1 is the same gait, 0 nothing in common. Every site told, the gentle stick.
        seconds since it began on him         0.0     0.2     0.5     0.9
        handed the motion's chunk             0.79    0.82    0.74    0.82
        from noise, one look                  0.05    0.17    0.05    0.16
        from noise, five looks                0.66    0.63    0.52    0.36
  So the body, the network, the physics and the gradient are not what is wrong. Handed a motion, he does it in full
  steps. Asked to make one, he makes the average.
  B. WHY, as the code has it. Four causes; the second had not been seen before, and what it costs is not measured yet
  (G).
  1  HE IS PLAYED AS THE AVERAGE, ON PURPOSE. On his feet he takes one look, from a quarter of the noise. One look is
     the middle of all that could come next: `dynaflow_plan.md` said so from the start (2.1; 4.9, choice c). I chose it
     on Dec 21 because he stayed up longer, 8.7 s against 3.6, and again on Dec 22 behind the leader (4.11), for the
     same reason.
  2  45 % OF HIS PRACTICE TEACHES IT. A rehearsing character makes his chunk as at play, and what he makes is scored
     against the reference's chunk. But he was not shown that chunk, not even under the noise: he reads his own guess,
     which says nothing of it. The best answer to "which of all chunks was meant?" is their middle, and he is taught it
     at every look, the last of five included. In an ordinary window he reads the reference's own chunk under the noise,
     and is taught nothing of the kind. The rehearsals were built when he was scored against clips he could not see; the
     answers from his own body came after (D32), and nobody asked again whether they were still needed.
  3  THE RIGHT ANSWER LEAVES HIM. Told the input alone, motion matching begins on his body once a round, 1.1 s. 0.2 s
     later the two are 10 cm apart, soon out of step, and for the rest of the round he is scored against a motion he can
     no longer guess.
  4  A TENTH OF A SECOND AT A TIME, each with a noise of its own. A step of walking lasts 0.4 s. Nothing makes him go on
     with the step he has begun.
  No weight on the feet's speed can cure this by itself: the best answer to a squared distance is the average, under any
  weights. 4.20 is the example: the drift went, the steps stayed at 0.29 m.
  C. THE BACKLOG: WHAT IS MISSING IS A GENERATOR OF MOTION. We have one, last trained on the twelfth night:
  `character_flow_kit.zig`, the flow of `flowmatching_kinematic_character_plan.md`. There is no physics in it, so a look
  costs next to nothing and a chunk may be long. It was set aside for DynaFlow+, which was to do the two things at once.
  Its faults then: it went to the ground by itself, slid its toes 3 times as much as the takes and shook 2.6 times as
  much. Nothing told it what was asked; today the input would. It is quick to train: that night its slip and its shaking
  stood still from the first 50 minutes on.
  WHAT THE PAPERS WRITE AT ONCE (read for me by an agent, their tables not checked by my eye): CLoSD (arXiv 2410.03441)
  2 s of motion from the last second of the body; Diffuse-CLoC (2503.11801) about a second of motion and half of it in
  actions; UniPhys (2504.12540) 28 frames, of which 8 are played. All with velocities among the numbers, all in several
  looks. DynaFlow+ (2612.22298) writes 0.1 s, as we do, in up to five looks.
  D. THE BRAINSTORM.
  a  FIVE LOOKS ON HIS FEET TOO. Measured above: he moves, and falls. Not enough by itself.
  b  NO REHEARSAL, FIVE LOOKS, AND A FLOW TIME OF ITS OWN FOR EACH CHUNK, so that the chunks he is handed bring him back
     in step between those he makes. Causes 1 and 2, and part of 3. Switches that exist. TO BE TESTED TODAY (G).
  c  ANSWERED EVERY THIRD OF A SECOND, not once a round. Cause 3. The stream can already answer in the middle of a round
     whoever strays (`answerStrayed`): a small change. AFTER b, if b moves him.
  d  HE IMAGINES THE NEXT SECOND, THEN DOES IT. The flow of C writes a second of motion, and the policy follows it as it
     follows motion matching, where his steps are whole. All four causes. PREFERRED (E).
  e  MOTION MATCHING LEADS, AND HE IS HANDED ITS CHUNK: the lab's technique 2 as it was before 4.11. Whole steps in
     physics today, with nothing trained; he falls more often: behind the gentle stick every 165 s against 284, behind
     the wild one every 41 s against 67. WORTH SHOWING AT ONCE, beside today's way.
  f  BIGGER CHUNKS OF COMMANDS IN THE ONE POLICY (Simon's). A second of commands given blind would be a fall, as I see
     it; not tried. What has to be long is the MOTION he has in mind, not what he commands: that is d. NOT AS COMMANDS.
  g  ONE NETWORK THAT WRITES BOTH, a second of motion and 0.1 s of commands (Diffuse-CLoC's way): it falls less than two
     networks in their tables. LATER, once d shows what the motion is worth.
  h  VELOCITY SPACE (Simon's). In d: a chunk is written as changes from the pose he is in, and its changes from frame to
     frame weigh five times its poses. In the policy: commands written from his own pose (D21, built): an average
     command would then mean "go on as you are", not "the middle pose". A TEST FOR LATER, the smaller cure of the two.
  i  MORE MOTIONS TO CHOOSE FROM (Simon's). The stream holds ONE dance, a minute and a half of it. For d all of LAFAN1's
     dances and its running can go in at once: it needs no physics. The follower is given them by steps (2.8).
  j  ONE NOISE FOR AS LONG AS THE SAME IS ASKED (idea 16, METATRON's), so that he does not change his mind. A LEVER, in
     d.
  k  A JUDGE OF LIKENESS IN PLACE OF A DISTANCE (a discriminator over short windows, its gradient through the physics).
     It would not ask for the right phase, only for a motion like the takes'. New here, and delicate to train. LATER.
  l  A SMALL CODE FOR THE REFERENCE'S FUTURE, told in training and drawn at play (METATRON's answer to the same trap).
     d's chunk code is one: 128 numbers for the next frames.
  m  ONLY THE NEAREST OF SEVERAL GUESSES IS SCORED, so that each may keep to one answer. As many times the physics as
     there are guesses. LATER.
  n  BEST OF SEVERAL AT PLAY, on a copy of him (built). It would choose who stays up, which is the average again. NO.
  o  THE ONE POLICY TAUGHT BY d. The flow answers any body, at any chunk, for almost nothing: cause 3 gone for good, and
     technique 3 may work after all. LATER, and the reason d is not a farewell to DynaFlow+.
  p  THE COUNTS. His steps beside motion matching's, the share of the time his body hardly moves, how far his feet
     agree: in the judge, beside the falls, before anything else is judged. KEPT, FIRST.
  E. THE DESIGN PREFERRED: HE IMAGINES THE NEXT SECOND, THEN DOES IT.
  WHO WRITES: THE IMAGINER, `character_flow_kit.ChunkCodeFlow` as it is built. One code of 128 numbers stands for a
  chunk; its decoder is given the pose he is in, so a chunk begins exactly there. It writes 32 frames, 30 a second: 1.07
  s, two steps of a walk and more. Four to eight looks.
  WHAT IT READS: his pose and its velocities; the input, in the numbers the policy reads; the noise.
  HOW IT GOES ON. 8 frames of the 32 are played, then it writes again from its own last frame, on the input as it is by
  then. It begins again from HIS BODY only when he has strayed half a metre from it, or fallen, as motion matching does
  when it leads. Not at every chunk: in DynaFlow+'s own comparison a planner that began again from the robot every 0.2 s
  lost its variety, coverage 0.047 against 0.255 for the same one going on.
  WHAT IT LEARNS FROM: the motion matching character on the sticks he trains with, an hour of it at a time and renewed
  as it learns, each frame with its input; LAFAN1's dances whole; motions begun on simulated bodies, which the stream
  makes already; poses pushed off the motion and eased back onto it (`funnel`, built).
  WHO DOES IT: THE FOLLOWER, last night's policy, handed the imagined chunk and its sites. Its flow time says how far
  the imagined motion is to be trusted: near 1 it is followed, lower it is mended by what his body can do. That dial is
  DynaFlow+'s own, and no plain tracker has it.
  WHAT IS TO BE WRITTEN: the input in the flow's goal row, where the rise goal is; the stream's hours as frames with
  their inputs; the imaginer as a leader in the judge, where motion matching's mover is, then in the lab, technique 4 of
  4.9.
  THE NIGHT WOULD BE THE FOLLOWER'S: most windows handed the motion's chunk, no rehearsal, the imaginer among his
  leaders. Last night about 19 % of his practice was handed the chunk, 3 % with every site told. CLoSD's tracker rose 98
  times of 100 once trained behind its planner, 53 before. AND THE NIGHT DOES NOT HANG ON THE IMAGINER: if it is not
  good by the evening, he trains behind motion matching alone, which is choice (c) of H.
  THE RISKS. An imagined motion that no body can do. Two networks, where the papers of one say that it holds harder
  shoves (2.6; DynaFlow+). The follower itself: handed the motion's chunk he falls every 165 s on the gentle stick and
  every 41 s on the wild one. The page carries one more network, and no takes.
  F. THE BARS, before the work. THE IMAGINER ALONE, no physics, 32 characters of 60 s behind the gentle stick and the
  course, beside motion matching on the same: steps 0.9 of its length or more; 85 to 115 % of the speed asked; asked to
  stand, under 0.1 m/s; its toes sliding no more than 3 times as much; asked to dance, hardly moving under 5 % of the
  time. BEHIND IT IN PHYSICS, the policy as it is: steps 0.85 of motion matching's or more, and falls no more than half
  again as often as behind motion matching.
  G. THE TEST OF b (`n40_own_motion/01_no_rehearsal`; the bar written before the run). `n36_control`'s recipe from round
  12,960, 720 rounds: nobody rehearses, each chunk has a flow time of its own, he is played in five looks. THE BAR:
  alone behind the gentle stick, steps of 0.8 m or more and 16 of 32 up after 60 s; asked to dance, hardly moving under
  10 % of the time. Steps with falls: the way is right, and needs a night. No steps: the trouble is causes 3 and 4, and
  d is the cure.
  ITS RESULT (11:44, judged in five looks as the policy it began from): NOT MET, and in the way that says d.
        alone, behind                 round 12,960     720 rounds more     this test      motion matching
        the gentle stick: a step, m   0.28             0.63                0.34           1.19
          up after 60 s, of 32        11               1                   28             -
        the course: a step, m         -                -                   0.76           1.68
        a run: a step, m              1.94             -                   1.45           1.82
        asked to dance, still         5 %              22 %                31 %           1 %
        asked to stand, he goes at    0.88 m/s         0.48                0.10           0.01
  Causes 1 and 2 were real: without them he stays up better than any policy before (288 of 320 over the ten counts, 210
  and 230 for the two others) and stands still when asked. HE STILL DOES NOT STEP: 0.34 m, the feet in step with motion
  matching's for a third of a second and no longer (0.70, then 0.45 after 0.9 s). What is left is 3 and 4. THE NIGHT
  KEEPS from it: nobody rehearses, a flow time a chunk, five looks.
  H. WHAT SIMON DECIDES: D36, WHAT IS BUILT TODAY.
  (a) RECOMMENDED - THE IMAGINER, and the night given to the follower. FOR: the half that works today is the one it
      stands on; long chunks, velocities and variety cost no physics; most of the code exists; the night is of use with
      or without it. AGAINST: two networks; the policy does not generate by itself until o.
  (b) MEND DYNAFLOW+'S OWN GENERATION: b, then c, and the night on it. FOR: one network, the paper's way, almost nothing
      to write. AGAINST: 0.1 s at a time stays; no proof yet that it walks.
  (c) MOTION MATCHING LEADS, nothing learned generates: e, and the night given to the follower. FOR: whole steps
      tomorrow for certain. AGAINST: no motion that is not in the takes, and the takes travel with the page.
4.24 THE IMAGINER, AS IT IS BUILT (Dec 23, from 11:53; `src/robot_imaginer.zig`, `src/kit_host.zig`,
  `tools/imaginer_trainer.zig`).
  WHAT IS SETTLED, and why where it differs from 4.23 E.
  a  A CHUNK IS 16 FRAMES at 30 a second, 0.53 s, about a step of a walk; 9 of them are played, 0.3 s, three of the
     policy's chunks, and it is drawn anew as soon as the stick asks something else. (E had 32 frames, two steps: to be
     tried once 16 are known.)
  b  FOUR LOOKS a chunk, plain flow matching, no guidance at first.
  c  FROM A BODY he begins again on five frames made of the body's pose and speeds, as motion matching does.
  d  THE FEET ARE LOCKED in what is shown only, never in what is fed back.
  e  HE LEARNS FROM the motion matching character on sticks of his own, more dances (6 %) and long stands (30 % of the
     stands) than the policy's stream has; a quarter of the windows begin pushed off the motion and come back to it.
  f  HE IS PLAYED ON THE PROCESSOR, wherever he is played: judge, training, page. 2.8 ms a look for one character, 0.4
     ms each for 32 at a time; so a crowd is played in bands, and 256 characters cost a training round of 1.9 s about
     0.1 to 0.2 s (an estimate, from the time of a look).
  WHAT HOLDS IT TOGETHER: the processor's chunks are the device's to 1e-5 (a test, and the trainer's own line at the end
  of each run); a crowd is the same on any number of threads; a leader begun again from a body stands on it.
  IN THE JUDGE: a new way to be led, `imagined`: the imaginer in motion matching's place, begun again from his body when
  he strays by half a metre, asked by the same stick. The recipe names its file (`task.stream.imaginer`). BOTH LEADERS
  ARE NOW PLAYED ONLY AS FAR AHEAD AS THEY ARE READ, eight frames.
  A FAULT FOUND ON THE WAY, in the policy's own stream (9f85d9a3): while he lay or danced, the training's player asked
  him to face the way the motion faced, anew at every chunk. A wish that never holds still, and that told the policy how
  far its body had turned from the motion's: nobody tells it that at play. Held as it was asked now. It changes
  tonight's stream.
  THE DRY RUN (12:36): twelve minutes of motion, 24 s for each network. Barely taught, he already does not make the
  average: steps of 1.15 m on the course and 1.46 m running (motion matching 1.70 and 1.82), 0.28 m on the gentle stick
  (1.18); he goes at 0.4 of the speed asked, slides four times as much and does not stand.
  THE FIRST REAL ONE (`i1/01_imaginer`: 4.5 hours of motion, 15 minutes and 40, from 12:39). ALONE, 32 characters of
  60 s, motion matching / he. F's BARS ARE MET:
        a step on the gentle stick, m    1.18 / 1.15        the speed asked      97 / 90 %    slides, cm/s   21.8 / 31.1
        on the wild one                  1.19 / 1.08                             90 / 85 %                   21.0 / 42.9
        a run                            1.82 / 1.83                             75 / 79 %
        a long stand, m/s                0.010 / 0.027      down, and up again   32 / 32 of 32
        a dance: a step, m               0.21 / 0.09        hardly moving        1 / 2 %
  Weak: the dance's steps, a third of the takes', and the feet in the turns, which slide twice as much.
  BEHIND HIM IN PHYSICS, the policy of 4.23 G as it is, never trained for it (`own_720_behind`; 32 characters). F's
  second half is met too: he falls no more often than behind motion matching, and steps as his leader does:
                                     behind motion matching        behind the imaginer
        the gentle stick             a fall every 56 s             78 s; steps 1.15 m, his leader's 1.16; 95 % of
                                                                   the speed
        the wild one                 64 s                          50 s; 1.02 m, 0.97; 85 %
        the course                   69 s                          82 s; 1.22 m, 1.19; 26 lie down, 23 up in 4 s
        a run shoved at 3 m/s        -                             31 of 32 stay up
        a long stand                 -                             30 of 32, at 0.00 m/s
        a dance                      -                             a fall every 34 s, hardly moving 3 %
  SO THE AVERAGE IS GONE: he walks, runs, turns and dances in whole steps. What is left is a fall a minute, and getting
  up behind the imaginer (17 of 32 in 4 s after a long lie; 31 behind motion matching). That is the night's work.
  THE SECOND ONE (`i2/01_imaginer`, from 13:38, two hours and a half): nine hours of motion, and FIVE DANCES of LAFAN1
  in place of one, 9.1 minutes against 1.5 (`lafan_stream_dances`, 83 files). Many characters dance at once now, each
  through the dance nearest to him.
  ITS RESULT (16:10): on the stick he is the first one's equal - steps of 1.17 m on the gentle one, 1.08 on the wild
  one, 1.82 running - and HIS DANCE DIES: he hardly moves 49 % of the time (motion matching never, the first one 2 %).
  WHY. Not for want of dances: a third of the frames he learned from are. Read chunk by chunk from motion matching's own
  frames (`imaginer_trainer --measure`, "what is left"), how fast the joints turn over four frames, in rad/s:
                         motion matching    from its code    as he draws it
        on his way       0.77               0.71             0.70
        a dance          0.79               0.71             0.71
  He draws all the motion that the code holds, and the code loses a tenth. The next chunk goes on from that slower
  frame. On the stick the speed asked holds him up; in a dance nothing asks for any, and within two seconds he stands.
  THE CURE is 4.25 e's, for his own frames: shown what motion matching does FROM WHERE HE COMES TO BY HIMSELF
  (`own_answers`, `robot_imaginer.answerImaginer`). He leads a crowd alone; as each round ends motion matching goes on
  from every one of them for 0.9 s, asked the same, or, one in four, what the next of them is asked.
  THE THIRD ONE (`i3/01_imaginer`): 5.6 hours of motion, 8,192 answers to a policy's bodies and 12,288 to where the
  second one comes to, two fifths of every batch from these; 30 minutes for the code, 65 for the flow. STOPPED at 17:08,
  half an hour in, with nothing kept: the GPU is for the night (Simon, 17:06). It waits for a night. THE FIRST ONE LEADS
  TONIGHT.
4.25 THE FOLLOWER (Dec 23, from 13:50).
  a  HE IS TRAINED AS HE IS PLAYED: handed the whole chunk, every site told, at tracking's flow times. Until now flow
     time and mask were drawn apart, and only 3 to 5 % of the windows were so. In the trial, 64 %.
  b  A FOLLOWER WHO HAS STRAYED GETS HIS LEADER BACK as the round ends (`task.stream.answers_followers`), as his leader
     at play does it: half a metre away or 45 degrees turned, the motion begins again from his body.
  c  THE IMAGINER MAY LEAD A SHARE OF THE TRAINING'S CHARACTERS (`task.stream.imagined_share`,
     `robot_imaginer.Leaders`): in bands, a thread each, their chunks drawn together. Built and tested; no recipe uses
     it yet. WHAT DECIDES: the trial, trained behind motion matching alone, then judged behind both. If the falls behind
     the imaginer go down as much as behind motion matching, the night does without it; if a gap opens, half the
     characters are led by him.
  d  THE TRIAL (`n42_follower/01_from_own`, 14:00 to 14:33): 23.7 minutes from the policy of 4.23 G, with a and b,
     behind motion matching alone. A fall every so many seconds, before / after:
                              behind motion matching     behind the imaginer
        the gentle stick         56 / 243                   78 / 183          at 99 and 93 % of the speed asked
        the wild one             64 / 112                   51 / 47
        the course               69 / 106                   82 / 82           dancing 152 and 94 %
        a dance                   - / 161                   34 / 318
        a long lie: up again      - / 32 of 32              17 / 20 of 32
     Trained as he is played he falls two to four times less behind motion matching, and behind the imaginer only where
     the stick is gentle. By c's rule: THE IMAGINER LEADS HALF OF TONIGHT'S CHARACTERS.
  e  WHY HE GETS UP BADLY BEHIND THE IMAGINER, and the repair. The imagined motion is begun again from his body, about
     170 characters of 256 a round in training and every 5 to 45 s at play - fallen, pushed, lying as physics left him -
     and no motion the imaginer has learned from begins on such a body. A training now keeps what motion matching
     answered those bodies with (`task.stream.kept_answers`, `robot_imaginer.Answers`: the body and the 1.2 s after it),
     and the imaginer's trainer draws a share of every batch from them (`answers`, `answers_share`). For the third one.
  f  TWO SMALLER REPAIRS of the same moment. His first frame after a body stood a few centimetres and degrees from where
     the body was going (a track's simulation bone is smoothed over what comes after, a body's cannot be): it is put
     there now, and the rest eased out over half a second, as motion matching eases a cut. And the frames he learns from
     step exactly from one to the next: their velocities were central differences, which land beside the track where the
     speed changes, by 8 mm in the third of a second after a new wish and by 44 mm from a leaning body.
  g  TONIGHT'S RECIPE, SHORT, FROM NOTHING (`n43_from_nothing`, 15:05 to 16:36): 1,440 rounds put back once half a metre
     off, then 720 where nobody is; the imaginer (the first) leads half of the characters. A fall every so many seconds,
     after the first part / after the second:
                              behind motion matching     behind the imaginer
        the gentle stick         35 / 43                    55 / 112
        the wild one             7 / 21                     20 / 36
        the course               26 / 30                    28 / 45
        a run, shoved            25 / 127                   27 / 67
        a dance                  7 / 4                      9 / 17
        a long stand             735 / 22                   234 / 172
        a long lie               22 / 59                    21 / 48
     AFTER 75 MINUTES FROM NOTHING HIS STEPS ARE HIS LEADER'S: behind the imaginer 1.17 m of 1.17 on the gentle stick,
     1.40 of 1.40 in the course, 1.76 of 1.74 running, and in the dance he hardly moves 5 % of the time where his leader
     does 4 %. The average does not come back in one who is handed the motion. What the night has to do is keep him up.
     A round takes 1.9 to 2.2 s with 128 imagined leaders, 2.0 without any.
  h  THE LAB LEADS HIM BY THE IMAGINER TOO (`examples/geno_lab`, native, where an `imaginer.znet` lies beside the runs;
     looked at from 16:42 on): "imagined motion" shows him alone, "imagined motion in physics" the policy behind him.
     The page does not have it: his file is 113 MB. A small one is prepared for it (`i4/01_small`).
  i  ONE WHO IS HANDED HIS MOTION TRACKS IT AT PLAY, from no noise, and IS LED UP: his leader begins again from him
     where he lies, and every 4 s while he is down (`robot_dynaflow.WindowDraw.isHandedItsMotion`; the player's file
     says it; `robot_lab.ChunkShow`). THE JUDGE COUNTS IT NOW: standing, shoved at 6 m/s so that he goes down, how many
     are up again in 6 s and how long they took (`robot_course.Shove.to_the_floor`).
  j  WHAT GOES BEFORE A FALL (n43's, watched): in nearly every one his hips are 25 to 45 cm from his leader's half a
     second before. In training his leader begins again from his body at the turn of every round (1.1 s) in which he
     strays past 0.3 m; at play only past 0.5 m. So at play he is farther off than he has been shown.
  k  HE SAVES HIMSELF, AND HIS LEADER STANDS STILL (17:20 to 20:10, the card at rest: the course judges on the processor
     now, `geno_trainer --judge-course`, word for word as on the card, in under four minutes).
     THE LEADER'S STAND WAS NONE. After a stop motion matching plays the stillest quarter of a second it knows for ever,
     and what the actor swayed in it adds up: in twenty seconds his hips went 20 cm over feet that stayed where they
     were, and turned 49 degrees. No body can follow that. A stand is held now (`matched_character`); and one that has
     lasted a second and a half is held wholly, whatever the takes: where they know no stand he had glided 45 cm in ten
     seconds, and moves 1 mm.
     WHY HE FALLS: 22 to 37 % of the leader's moving moments need a push from outside of his feet, whatever the
     controller's settings (`GaitReader.pushOutside`). A body follows until such a moment, and his pose is off his
     leader's 0.4 s before he is down.
     SO THAT IS THE MOMENT TO MAKE HIS OWN WAY. With his pose 12 cm off he makes his chunk from noise, in five looks, as
     one does who is alone; at 18 cm his leader begins again from him. n42, falls a minute over all the sticks but the
     shoved stand:
                                                  behind motion matching     behind the imaginer
        as it was at 17:00                        0.383                      0.663
        the stand held                            0.292                      0.352
        and he saves himself, 12 and 18 cm        0.202                      0.138
     46 falls in 4.5 hours where there were 82, his steps as long as before (0.92 and 0.86 of his leader's). HE IS
     TRAINED SO TOO (`saves_himself_apart_metres`): a chunk that begins with his pose 12 cm off draws its flow time from
     the whole range. Tried and not taken: a leader who waits for him (no proven gain); 8 cm for 12 (0.094 and 0.101 a
     minute, but steps 3 % shorter).
  l  WHERE HE STILL FALLS, by what was asked last: turned about at a run, 24 falls in 10.9 minutes; to a stand from a
     walk 13 in 5.0; to a dance 12 in 4.2; from a stand to a run 7 in 2.0; from his back to a stand 5 in 0.7; asked to
     walk on, NONE in 8.0. It is the changes that fell him, not the walking.
  m  THE NIGHT'S NUMBERS, SETTLED (20:46 to 21:10). Simon, 20:46: "Finalise the plan for the night. We have 1 hour to
     finalise. Tweak the numbers. Maybe we need big chunks and enough variety and precision so that we get actual
     generation of clean walking with real big steps. Maybe look again at the dynaflow+ paper to find numbers that might
     work." The paper beside us:
        what                          DynaFlow+                         tonight
        a chunk of the policy's       5 steps at 50 Hz: 0.1 s           3 at 30 Hz: 0.1 s
        its sites, how far ahead      0.14 s                            0.13 s
        flow times in training        even from 0 to 1                  4 in 5 near 1; even once he is 12 cm off
        looks, from noise             1 to 5                            5
        motion                        264 hours                         20 minutes, for a stick
        training                      2 days on an RTX PRO 6000         10 hours on a laptop's RTX 5060
     Its other numbers (network, batch, rates, weights) are not in it. So ITS CHUNK IS OURS, and long chunks are not
     what gives it its steps. The one number that differs is the draw of the flow times, and ours has done better at
     equal rounds: made from noise, his steps are 0.28 of his leader's after 2,880 rounds of last night's recipe, which
     draws a third near 1 and tells him every site one time in seven, and 0.52 after 2,160 of tonight's; 720 rounds of
     tonight's on last night's policy took them from 0.52 to 0.75 up to 0.81 to 0.94. IT STAYS.
     THE TWO RULES OF k BEGIN IN THE SECOND RUN ONLY. From nothing, a pose 12 cm off is where he nearly always is (578
     chunks of 746 in the dry run): three of four would have been made from noise, in the fifty minutes in which he is
     to learn to follow. The first run is the afternoon's again, whose policy is known.
     BIG CHUNKS, VARIETY AND PRECISION ARE THE IMAGINER'S. Three questions put to the processor, the first one alone:
     1. PLAYED LONGER BEFORE HE DRAWS AGAIN, IN MORE LOOKS OR FEWER? Nothing gained, so the seams are not what costs:
        frames of 16 played, looks       6, 4   9, 4   12, 4   15, 4   9, 2   9, 8   15, 8   motion matching
        a step, gentle stick, m          1.28   1.27   1.27    1.23    1.27   1.27   1.21    1.34
        toes sliding there, cm/s         50     44     44      42      41     46     45      31
        turned about, the way asked, %   72     71     69      65      71     71     66      82
        a dance, hardly moving, %        2      2      3       8       3      2      7       1
     2. MORE CAPTURES OF WALKING AND RUNNING, all of LAFAN1's 73 minutes for the 47 pieces? Steps are no longer on the
        stick (1.34 and 1.34 m gentle, 1.57 and 1.57 wild; 1.82 and 2.00 running), and the toes slide twice as fast
        (31 and 64 cm/s, 29 and 68, 22 and 74). THE 47 PIECES STAY.
     3. WHAT IS LOST, THEN? A tenth of the motion, in the code: 128 numbers for 16 frames, 8 a frame, where our own
        flows had 16 before and DART has 32; and its error was still falling when its 15 or 30 minutes were over.
     SO THREE IMAGINERS ARE TAUGHT BESIDE THE FOLLOWER TONIGHT (`recipes/eighteenth_night/imaginers/`), one after the
     other, on five dances and with motion matching's answers from strayed bodies:
        01_precise   16 frames in 256 numbers, 100 + 90 minutes: PRECISION AND VARIETY
        02_long      32 frames, 1.07 s, two steps drawn at once, in 256 numbers, 110 + 90: BIG CHUNKS (it cannot learn
                     from the policy's bodies: 1.2 s were kept after each, too short for its windows)
        03_small     as the first, networks half as wide, 60 + 80: FOR THE PAGE
     None leads tonight: a policy trained behind motion matching alone follows an imaginer as well (last night's: 0.188
     falls a minute behind him, 0.168 behind motion matching), so the best of them can lead tonight's follower tomorrow.
     THE FOLLOWER LOSES NOTHING BY IT: 500 rounds took 18.9 minutes with an imaginer taught beside him, 19.1 without.
     REHEARSED AT 21:14, THE LAUNCHER ITSELF, in ten minutes: his two runs, the card's logger, the imaginers one after
     the other. His rounds took 1.9 s beside a teaching imaginer; the card held 7.0 GB of its 8, and 2.1 GB of RAM were
     free - 0.5 for the minute and a half in which an imaginer's table is made: nothing else may run at night. Started
     from another program's shell instead of Explorer, the two `start` lines of the launcher start nothing and say
     nothing.
     THE DAY'S CODE READ THROUGH BY THREE REVIEWS (21:10): nothing stops or spoils the night. Mended in the imaginer:
        his chunks begin, at play, on a frame of his own: the lesson had one window in twenty begin so, and has one in
          six now (`answers_first_share`)
        one mover answers all his drifted bodies, and took each for lying down if the one before was: half-risen bodies
          were answered as walkers
        his file is written before the last check on the card, not after it
  n  FOR ANOTHER DAY, from the evening: sites farther ahead than 0.13 s, so that he leans before a turn; the asks of l
     given more often; a leader that leans into its changes; motion matching with `max_acceleration = 4` (steps 2 to
     13 % longer); an imaginer taught on the follower's own simulated motion.
     AND WHAT THE REVIEWS FOUND, none of it in the night's way:
        the judge: `course.csv` begins again with a run that is carried on, and does not say which rows were shoved; a
          stick that turns a little counts as newly asked at every tenth of a second; the dance's small steps are
          counted with the walk's; "his steps are short" is said of every dance; a step longer than 2 m reads 2.00.
          (Mended at 22:14, the night's trainer built before it: a way misspelt in `course_ways` was dropped.)
        the trainer: a run judged again by another build measures other boxes for the joints than its policy learnt in;
          `going_on` with an imaginer ends the run (no recipe has it: it can go, with `answerStrayed`)
        the stream: in training a leader begins again 0.3 m off, at play 0.5
        the imaginer: the first frame after a new wish already holds half of the step after it; the noise of the check
          against the card is bfloat16's rounding, up to 0.1, and nothing judges it

4.26 ON TO NOON, AND WHY HE IS NO BETTER YET (Dec 24, from 05:43). Simon, 05:43: "If there is a chance that the result
  can be better, keep it running until noon. In the meantime. Review the plan and the backlog deeply. Review the code
  again. Improve the wording of the tutorials. Brainstorm ideas for improving the result". Done by reading and writing
  alone: the night holds the machine to 09:00, and what follows it to noon.
  a  WHAT THE NIGHT SAYS SO FAR. Falls a minute, over every trial but the shoved ones, and his step beside motion
     matching's. n42 is yesterday afternoon's policy (4.25 d, k), judged by the same rules behind the same imaginer:
                                 round 2,160   4,320   6,480   8,640  10,800  12,960  15,120  16,004       n42
        led by motion matching          0.59    0.59    0.32    0.40    0.63    0.39    0.34    0.46      0.20
        led by the imaginer             0.40    0.31    0.30    0.27    0.43    0.24    0.29    0.40      0.14
        he makes it up himself          0.74    0.51    0.45    0.52    0.65    0.27    0.37    0.45      0.09
        ALL THREE                       0.57    0.46    0.35    0.39    0.56    0.30    0.33    0.43      0.15
        led by motion matching, step    0.95    0.96    0.99    1.01    0.96    0.98    0.97    0.97      0.92
        led by the imaginer, step       0.87    0.87    0.89    0.88    0.86    0.88    0.85    0.87      0.86
        he makes it up, step            0.74    0.70    0.84    0.83    0.79    0.82    0.86    0.83      0.87
     A count's own error is 0.05 to 0.08, all three together 0.03 to 0.04. HIS STEPS ARE WHAT WAS ASKED FOR. HE SWINGS
     AND STAYS: the last three judgements together are 389 falls in 1,103 minutes, 0.35, which is what round 6,480 had.
     The five hours after it have given him nothing that lasts. He falls two to three times as often as n42, and the
     night ended (09:06, by itself, whole) in one of the bad ones. IN TRAINING HE SEEMS TO FALL LESS than anyone before
     him, 0.76 to 0.88 times a minute where n42 fell 1.00 to 1.15; but the two nights do not count alike (h). Only the
     judge's falls compare one with another.
  b  WHY YESTERDAY'S IS STILL THE BETTER ONE. Not its pushes: they had their full strength in both. What is other is the
     way there. n42 had the whole seventeenth night (a third of the windows near flow time 1, half of them told no site,
     45 characters in 100 rehearsing: playing from noise as at play, a third of those in five looks, each on his own
     last guess), then 720 rounds without rehearsals, then 720 of following. Tonight's has followed from its first
     round: handed his motion in four windows of five, and nobody rehearses. As many rounds, nearly: 15,840 against
     15,500 at 07:50, each with its night's first 1,440. The count that is worst beside n42's, by three to seven times,
     is the one where he makes the motion up himself; and that is what he does at play each time he is 12 cm off, which
     is each time he is in trouble.
     MY READING, NOT PROVEN: what decides whether he falls is how well he saves himself, and he does not practise it as
     he plays it. A fifth to a quarter of the night's chunks begin 12 cm off and draw any flow time; but a row between
     noise and motion is made there from HIS LEADER'S chunk, and at play from his own last guess, which he has never
     read since the seventeenth night. Not excluded: the imagined half of his leaders.
  c  THE FOLLOWER'S HOURS, about 09:06 to 12:06 (`recipes/eighteenth_night/to_noon/`). Two runs of one recipe, the
     night's at a third of its learning rate, his pushes at full strength from the start, each judged at its end:
        01_smaller_steps      from the night's last policy, an hour and a quarter
        02_from_yesterdays    from n42, to noon
     WHY SMALLER STEPS: the swing of a, which 4.16 saw too. Means of saved policies did better than any one of them
     (4.19); nablaMimic lowers its rate to a tenth, then to a fiftieth (`nablamimic_plan.md`). No run of ours ever has.
     WHY FROM n42: 01 and 02 differ in the policy they go on from, and in nothing else.
     THE BARS, written at 06:18, before either has begun, on a's "all three":
        smaller steps help             01 at most 0.28 (the night's best is 0.35), no step more than 3 % shorter.
                                       SET AGAIN at 07:15, still before it began, as round 12,960 reached 0.30 by
                                       itself: at most 0.22, a fifth under the night's best, whatever the last says
        the way there is what counts   02 at most 0.20. At 0.30 or more, the recipe itself holds him down, and the next
                                       night's must change. Between the two it says nothing
        a policy better than n42       at most 0.10, its steps as long: judged beside n42 by one trainer, and once more
                                       on other minutes (4.19's rule). Only then does it take n42's place in the lab
     HOW IT ENDED. At 09:19 Simon ended it ("I am thinking that we could just end the run now"), ten minutes of training
     in. 01, judged as it stopped: 0.52, 0.41 and 0.27 falls a minute behind motion matching, behind the imaginer and by
     himself, 0.40 over all three: the bar of 0.22 is not reached, and ten minutes say little. Its steps are as long as
     the night's (1.02, 0.90, 0.87 of motion matching's). 02 never ran: whether the way there is what counts is not
     answered.
  d  THE CARD'S SECOND SEAT, about 07:33 to 11:37 (`to_noon/imaginers/`): three imaginers more, 32 minutes for the code
     and 46 for the flow, each against one reason why the dance dies (e). None has the answers from strayed bodies that
     tonight's first two learned from, two windows in five.
        01_pulled_back       half of the windows pushed off the motion, up to what it moves in a second (a quarter, and
                             half a second)
        02_short_and_exact   chunks of 8 frames in the same 256 numbers, six of them played
        03_speeds_first      a frame's change weighed four times as much in the code's lesson
     THE BARS, written at 06:18, before the first has begun. No run beside them differs in one thing alone, so only
     large effects count:
        the strayed bodies' answers taught him to slide     in all three, toes on the gentle stick at most 1.4 times
                                                            motion matching's (01_precise 1.9, i1 1.4)
        01   the dance: hardly moving at most 5 %, his hands at half of motion matching's speed or more (a quarter now);
             a step on the gentle stick at least 0.95 of its (0.90)
        02   that step too; and the joints turning, read back from the code, at least 0.95 of the motion's (0.86 in a
             dance now)
        03   the same from the code, and the hands at half
     READ, 08:55. 01_pulled_back: a step on the gentle stick 1.28 m, 0.95 of motion matching's: reached. THE DANCE IS
     WORSE THAN BEFORE: he hardly moves in 53 % of it, his hands go at 21 % of motion matching's speed, all his limbs
     beside his hips at 0.27 m/s where 01_precise had 0.34. His toes slide at 1.7 times motion matching's: the strayed
     bodies' answers are not what taught the slide, or not alone (4.28 a).
  e  THE IMAGINED WALK IS GOOD, THE IMAGINED DANCE IS NOT A DANCE. The night's three, alone, beside motion matching
     (what the first one of Dec 23, i1, had of its own is in brackets):
                                            matching   01_precise      02_long       03_small        bar        (i1)
        a step on the gentle stick, m         1.34      1.20, 0.90    1.16, 0.87    1.06, 0.79      0.95      (0.95)
        on the wild one                                       0.88          0.83          0.73                (0.91)
        running straight                      1.82      1.91          1.91          1.66
        after a turn, the way asked, %          82        73            73            63            78
        toes sliding, gentle, cm/s              31        59            69            76         1.2 times     (1.4)
        toes sliding, wild                      29        69            80            89         1.2 times     (1.8)
        a dance: a step, m                    0.25      0.10          0.09          0.09
          hardly moving, %                       0        24            45            29             5           (2)
     None meets its bars and none is better than i1. Chunks of 32 frames gain nothing over 16; networks of half the
     width (03_small: 512, two fifths of the weights) lose everywhere.
     Read from what each of the four imaginers kept of its trials (`motions.json`): asked to dance, the fastest of his
     hands and feet begins at 0.6 to 0.7 m/s beside his hips, falls within a second to 0.4 to 0.5, and stays there for
     the twenty seconds; motion matching goes from there to 1.5 to 2.8. By part, his speed as a share of motion
     matching's, in per cent:
                                chest   head   elbows   hands   knees   ankles   toes
        i1, one dance              93    109       90      54      64       39     37
        i2, five dances            66     62       66      29      42       33     30
        01_precise                 52     49       46      25      43       47     43
        02_long                    50     49       46      22      41       41     36
     Walking, every part keeps 85 to 100.
     WHY. 4.24 said it by half: the code loses a tenth, and the next chunk goes on from the slower frame. It is a
     balance. Inside each chunk he slows by a sixth over the nine frames that are played; the next goes on as fast as
     the frame it is given. A dance is full of slow moments, and after one the takes go on slowly as often as not, so a
     slow frame reads as the beginning of a pause. On the stick the speed that is asked holds him up. In a dance nothing
     asks for any: he comes down to the slowest corner of the dances, and nothing takes him out of it. Motion matching's
     answers from his own slow frames cannot either: its search picks slow dance frames for them. They cured the long
     stills (his hands and feet all but still 22 % of the time in i2, 6 % in 01_precise), not the speed.
  f  AND THE CODE COUNTS HIS LIMBS FOR LITTLE. Its loss weighs a joint by what its error costs on a skinned body
     (`character_flow.writePoseWeights`): hips 9.5, spine 4.5 to 2.6, thigh 2.0, knee 0.7, upper arm 0.7, forearm 0.3,
     ankle 0.10, hand 0.08, toe 0.03. By how far a joint's error moves a hand or a foot (hips 1, thigh 0.85, knee 0.45,
     ankle 0.15, upper arm 0.55, forearm 0.3) the limbs are 4 to 14 times too light beside the hips and the spine. So
     the feet slide, and the arms go first.
  g  THE IDEAS, IN THE ORDER I WOULD TRY THEM (06:10 to 07:30). "Coded" is written against the tree and applied to
     copies of its files: nothing is built before 12:10.
     FOR THE IMAGINER. WHAT HOLDS HIS DANCE DOWN IS A TRAP (06:29). How lively a chunk is: the mean speed of his hands
     and feet beside his hips, m/s, over all chunks of the dances, slowest tenth to liveliest, and how far one chunk's
     says the next one's (1: all of it):
                              10 %    25     50     75     90     mean    says the next    in motion matching's
                                                                                          slowest fifth
        motion matching       0.43   0.62   0.94   1.16   1.44    0.93         0.82          20 %
        i1, one dance         0.36   0.39   0.41   0.44   0.49    0.44         0.85          92 %
        i2, five dances       0.12   0.18   0.25   0.37   0.45    0.30         0.90          94 %
        01_precise            0.23   0.27   0.31   0.37   0.45    0.33         0.64          97 %
        02_long               0.18   0.22   0.26   0.32   0.38    0.27         0.53         100 %
     Slow follows slow in the takes themselves: after a chunk of the slowest fifth the next one is at 0.58 in the
     middle, 0.62 at three quarters. Each chunk read back from its code loses a little. So he slides into that fifth
     within a second or two, and nothing he has learned brings him out. Either he is told how lively to be (2), or he
     loses less on the way (3, 4).
     THE SAME AS A LINE, AND WHAT IT FORETELLS (08:30). Motion matching's dances again, over 66 stretches that all
     differ (above it was one minute, see h): the mean is 0.78, slowest tenth 0.43, liveliest 1.21, and the next chunk
     is 0.18 + 0.79 times this one. An imaginer whose every chunk is k times as lively as that comes to rest at
     0.18 k / (1 - 0.79 k). His k is read off his calm chunks (0.25 to 0.55 m/s), beside what motion matching does next
     from there:
                          i1      i2      01_precise   02_long   03_small
        k                 0.85    0.80    0.78         0.71      0.76
        rests at, told    0.47    0.39    0.37         0.29      0.35
        measured          0.45    0.31    0.34         0.28      0.31
     So the still dance is one number, what a chunk loses. It is dear: at 0.90 he would rest at 0.56, at 0.95 at 0.69.
     THE CURES, BY THE SAME LINE. A code that loses less raises k (3, and d's second and third). Told how lively (2), or
     begun on his own frames (4), he no longer goes on from what he lost: k times 0.78, 0.61 from today's k. So each
     alone brings about 0.6 from today's 0.34, and only together with a better code more. And what he is told can be
     told higher than it is wanted, which gives the loss back without a new training.
     FORETOLD OF THE NOON's, before any is read: more pushes (01) 0.4 to 0.5, for they show him starts off his way but
     not the slow ones he makes; short and exact (02) 0.5 to 0.6 if its joints turn at 0.95 of the takes', else as now;
     speeds first (03) about 0.5.
     1. GUIDANCE AT PLAY (coded, `goal_guidance`). Each look is taken twice, told what is asked and told nothing, and
        he goes the way the first differs from the second, 1.5 to 3 times as far. No training: minutes on the
        processor, on 01_precise and i1. FIRST, because it is the cheapest. Against: it sharpens what is asked, and
        "dance" says nothing of how fast.
     2. HOW LIVELY HE IS TO BE, TOLD (coded, `liveliness_told_share` 0.7). Every window of a dance is told its own
        chunk's liveliness; at play he is told one, which wanders over the takes' own spread. What Simon asked for on
        Dec 23, "more in velocity space, to get larger feet velocities". MY FIRST CHOICE for the next imaginer: it is
        the only one that takes him out of the trap instead of keeping him from falling into it.
     3. HIS LIMBS WEIGHED MORE EVENLY in the code's lesson (coded, `bone_weight_power` 0.5: hips 9.5 to 3.1, hand 0.08
        to 0.28, foot 0.10 to 0.33). It goes with 2.
     4. HIS OWN REBUILT FRAMES AS STARTS (coded, `rebuilt_starts = .{ .share = 0.5 }`): a share of the flow's windows
        begin on frames that the code gave back, 65,536 of them, and go on as the takes do. What he loses in a chunk he
        then makes good in the next, where it now adds up from chunk to chunk. The other half of the cure: 2 brings him
        out of the trap, this keeps him from sliding into it, walking too. The usual remedy for a model that goes on
        from what it drew.
     5. RUNNING TO NOON (d): more pushed windows; short exact chunks; speeds first; none with strayed bodies' answers.
     Behind these: the dance's name and its moment as part of what is asked, or its beat alone (a sine and a cosine,
     read off how fast his hands and feet go), so that standing still contradicts what he is told; a longer past; the
     loss of speed given back at play (a hack: last).
     FOR THE FOLLOWER.
     6. HE PRACTISES SAVING HIMSELF AS HE PLAYS IT (coded, `rehearsal.saving_steps` 5; whole windows of it, following in
        five looks, by `share`, `following_share` 1 and `following_steps` 5, for a quarter to a third of them). b's
        reading, turned into a test.
     7. THE NEXT NIGHT ON n42's OWN PATH, from nothing: the seventeenth night's draws and rehearsals for most of it, 720
        rounds without rehearsals, then the follower's draws. The safe choice, if c's second run says that the way
        there is what counts.
     8. THE LEARNING RATE LOWERED THROUGH THE RUN (coded, `policy_rate_fall = .{ .to_hours = 10 }`, half a cosine to a
        tenth). It goes with 7.
     9. GETTING UP: what he loses most in training, eight times as often as his way. The mends of h all concern it.
     10. From the older plans, never run: the round's last chunks left out of the lesson (coded, `untaught_chunks`);
        512 characters, or 16 steps a round; twice the step toward the target; a value at every step. In i, with what
        speaks for each.
     11. HIS LEADER's OWN POSE UNDER HIS CHOICE (07:20; the one I would try first of those that need runs of their own).
        He is SHOWN his leader's next tenth of a second as the places and axes of 23 bodies, and must answer in joint
        angles: every pose he is led through is one he has to have learned to make. And his command goes a quarter of
        the way to his choice at each decision (`filter`), so to be on time he must choose four times the way still to
        go. A tracker is given both: the leader's pose, unfiltered, and what he adds to it. What that is worth was
        measured: after 432 rounds the tracker kept 0.91 of the clips' starts and the pose from the ranges' middle
        0.50 (D21); commanded by pose he took six times the rounds (N14-2). D27 chose the pose all the same, because
        the one policy also makes its motion from noise, where there is no leader.
        BOTH CAN BE HAD: the share of the leader's pose under his choice grows with the flow time - none of it below
        0.9, all of it from 0.95 on, where he is handed that motion anyway. Led at play (0.99) he has all of it; from
        noise (0 to 0.8) he has none, and nothing changes. WHAT IT SHOULD GIVE: a motion he was never shown is followed
        as well as one he was, and a night's first hours are not spent on learning to make poses. NOT KNOWN: whether
        making the pose is still what he fails at after ten hours. THE RISK: what he learns of making poses while he
        follows no longer serves his own motion from noise, which is where he is weakest (b). Coded (07:25):
        `leans_on_leader = true`. BAR: two runs of an hour from nothing, alike but for this: at equal rounds half the
        falls behind the leader, and no more falls when he makes the motion up himself, or it is let go.
  h  THE CODE READ AGAIN, by three reviews and by me (05:50 to 07:00): the leaders, the stream and the judge; the
     learner; the two sides of everything that training and play each do in their own way. Nothing stops or spoils the
     runs. Each fault below was then found again in the code by me. The mends are written with a test each, not built.
     FIVE FAULTS THAT TOUCH WHAT HE LEARNS OR HOW HE PLAYS
     1. HALF WAY UP HE COULD BE SHOWN TO STAND, AND STUMBLING TO GET UP. Between 0.65 and 0.9 of the chest's height a
        body counted as what the leader's last ANSWER had found. Led down and half way up without one, he was up: his
        leader stood or walked on at once. Answered as he lay and never since, a stumble minutes later was down: a
        way up was played, whatever the stick said. It counts now as what its leader was doing. In the judge the
        leader knows nothing before his first answer: he is told what the minute's own player was doing there.
     2. HIS EPISODE ON A FALLEN BODY BEGAN WITH THE LAST BODY's COMMAND, where it began between two rounds, about six
        a round: 75, 56, 42 and 32 % of his first four decisions' commands came from the pose he was in before, and his
        first choice paid for differing from the last. THE GET-UPS LEARN FROM THESE.
     3. A LEADER BEGUN AGAIN ON HIM WAS STILL "18 CM OFF" for a decision, the distance read before: so he saved himself
        from a leader who stood on him, in training, in the judge and in the lab.
     4. AND WENT ON SLIDING WITH A PUSH already in the body he began on: about 20 cm too far for one of 2 m/s. Every
        pushed one is answered at the next turn, so it was every push.
     5. A ROW HE FELL IN ON HIS WAY DOWN was to be asked again at once (`again_share`), and was forgotten: after every
        lie he is first asked up.
     AND TWO OF THE JUDGE's: a stand after a dance counted as asked long ago (both ask for no velocity), so its first
        steps to a stop were read as drifting. AND ITS DANCE IS ONE DANCE (08:25): asked to dance from standing, motion
        matching takes the piece that fits best, which is the same for all. The trial's 32 characters were led through
        one minute of one of the five dances, the course's 32 through four. So "behind motion matching he does not fall
        in a dance" is shown of that minute, and motion matching's own numbers for a dance, beside which every
        imaginer was read, are that minute's (1.00 m/s; all five 0.78). Training was not touched by it: there the
        pieces are drawn. Nor were the imagined dances, which begin alike and then differ.
     Measured and let go: that a dance's low head counts as a fall (the five dances never bring it under 0.87 of
        standing). Small, in i: the judge and the lab let a leader begin again in the middle of a chunk.
     TRAINING's FALLS AND THE JUDGE's ARE TWO MEASURES. In training he is lost when his hips are 26 cm above or below
        his LEADER's; in the judge when his head is under 0.6 of standing beside a minute that never answers him.
        Tonight for the first time a leader begins again on him for his pose alone, at 18 cm: he can go down with him
        so, and no fall is seen. Lost behind motion matching, a minute: tonight 0.65 to 0.92 once the first hour was
        over, n42 0.97 to 1.15. Judged behind it: tonight 0.32 to 0.63, n42 0.20. The imaginer's half hides nothing:
        there he is lost more often, 0.86 to 0.91. A FREE CHECK: c's second run, once its first minutes are over,
        counts n42 by tonight's rule. TO MEND: the fleet keeps, beside the references lost, each time a head comes
        under 0.6 that was over 0.8, and the stream counts those that were not asked for.
     WHAT TRAINING AND PLAY EACH DO, where they differ:
                                training                                  play and judge
        weights                 the raw ones, noise 0.05                  the slow average, no noise
        flow time               four in five 0.95 to 1, else any;         0.99, one look; saving himself, or from
                                any where he is 12 cm off                 noise, five looks from 0
        between noise and       his leader's chunk                        the same when handed; else his own last guess
        sites                   all 80 %, some 10 %, none 10 %            all
        his path behind him     half of the windows                       always
        he saves himself from   a chunk's beginning                       at once, the chunk cut
        a leader begins again   between two rounds, 1.1 s: 0.3 m off,     at any decision: 0.5 m off, or 0.18 m of pose
                                45 degrees, 0.18 m of pose, pushed, or    after a third of a second; no turning; from
                                told no site                              noise also every 1.1 s
        a push                  his leader slides with it; every 5 s,     in the shoved trials alone; nobody slides
                                to 4 m/s
        what is asked           0.5 to 3 s each; 40 % nearly straight,    wild: 0.5 to 3 s, half over 90 degrees;
                                25 % over 90 degrees; what he falls in,   gentle: 2 to 4 s, under 70; reversed every
                                more                                      3 s; the course turns for 12 s without end
        an aim of its own       one slow travel in ten                    never
        lying down              the way drawn, 1 to 5 s                   the nearest way, 5 or 9 s
        an episode              10 s; four in five from a perfect pose,   12 to 60 s from a stand, to his first fall
                                a fifth on a fallen body
        what counts             1.1 s, all that follows one constant      the minute
     Alike in both: the leader's own settings, the easing after an answer, the input 8 frames ahead, the commands'
     filter.
  i  EVERYTHING THAT IS OPEN, ONE LIST (07:00): what this plan, `dynaflow_vs_paper.md`, `dynaflow_plan.md`,
     `nablamimic_plan.md` and v9 still had open, each read against the code. In every group the first is the one I
     would take first. What is not here is done, or dropped at the end.
     A. MINUTES ON THE PROCESSOR, once the machine is free (12:10)
        1  n42 and the day's best side by side, one trainer, then on other minutes; the seventeenth's round 12,960 from
           noise. The same two when nobody saves himself (`--course-saves=inf`): if tonight's then falls less and n42
           more, how he saves himself is the reason (b)
        2  guidance at play, 1.5, 2 and 3, on 01_precise and i1 (g 1)
        3  h's mends 1 and 3 at play: one policy judged before and after
        4  when he saves himself, a start above nothing: his leader's chunk mixed in, from flow time 0.3, 0.5 or 0.7,
           one look and three. Never tried. It is what training shows him when he is 12 cm off: one look, half of the
           chunk his leader's on average. Coded: `--course-saves-from`, `--course-saves-steps`
        5  the best of eight chunks, scored on a rolled body, only while he saves himself or lies (`candidates`): eight
           times the cost there and one elsewhere. It sees 0.1 s ahead, no more
        6  means of saved policies, 2 to 5 of them (4.19 did better so): when Simon wants them
        7  motion matching with `max_acceleration = 4`: steps 2 to 13 % longer. For Bob2 to know as well
     B. FOR A NIGHT, FROM NOTHING. The first four go together, the others one at a time beside them
        1  an imaginer told how lively to be, his limbs weighed evenly, with whatever helped of d (g 2, 3)
        2  the follower on n42's path (g 7), or on tonight's if c's second run holds
        3  the rate falling to a tenth (g 8). Beside it a slower average: it remembers 25 rounds now, 250 at 0.9995
        4  saving himself practised as he plays it, and h's five mends (g 6)
        5  THE ROUND's LAST CHUNKS LEFT OUT OF THE LESSON (D31). The paper teaches the first chunk of four only; we
           teach all eleven, and the last has seen 0.1 s of what it caused. Coded: `untaught_chunks = 3`
        6  512 CHARACTERS, OR 16 STEPS A ROUND. Eight steps hardly bring him nearer to his targets (8.5e-5 off before,
           7.6e-5 after, all night; in 12 to 18 % of the rounds he ends farther off). NablaPO teaches 16,384 rows a
           step, we 1,024. On the old tracker 512 with 16 was the better in 28 of 32 bins, round for round
        7  TWICE THE STEP toward the target, 0.16 for 0.08. Dec 18's six short runs, never read until today: judged at
           rounds 1,000, 1,300, 1,500 and 2,000 the old tracker had 4.80 4.80 4.81 4.81 with 0.16, 4.73 4.64 4.72 4.80
           with 0.08, 4.71 4.63 4.62 4.63 with 0.04. Rounds of 16 decisions were worse; of 64 no better, in twice the
           time. Against: one seed, and in training 0.16 was the better in 13 bins of 31 only
        8  A VALUE AT EVERY STEP (lambda-return, built Dec 20, never run). Whoever is still up when the 1.1 s are over
           gets one constant, so nothing after them counts; without its value the paper falls from 67 to 17 % on motions
           it has not seen. Against: a value at the end alone lost on the fourteenth night, and it doubles a round
        9  sites farther ahead than 0.13 s, so that he leans before a turn; a leader who leans into his changes; the
           hard asks given more often
        10 an imaginer taught on the follower's own motion, so that what he imagines is what a body does
        11 a shove answered by a real stumble from the takes (idea 22); falling on purpose (23); a get-up that ends in a
           run asked for by itself (4.17)
        12 the one policy taught by the imaginer, so that it dances and walks without one (4.23 o)
     C. MENDS, SMALL
        1  a run carried on keeps the policy, its average and its count, and lost the rest in silence: the optimisers'
           moments, how far the pushes had opened, which rows he falls in. The pushes are kept now, as SuperTrack keeps
           them (coded, with a test); the moments and the rows, which forget half in three minutes, are named in the
           line that says what is not carried
        2  the falls the judge counts, counted in training (h): of those on their feet, how many a minute go down and
           how many lose their reference first, behind each leader, and apart just after a push (coded, with a test)
        3  `rate_decay_updates`, `rate_floor_share` and `policy_rate_boost` do nothing in a DynaFlow+ recipe, where
           `robot_lab.zig` says that no recipe holds a setting nothing reads: refused by name (coded)
        4  `course.csv` begins again with a run carried on, and does not say which rows were shoved (coded: it goes on,
           with a column `shoved_at`)
        5  a stick that turns by a hair counts as a new wish. For the judge: no step of the course's long turns was
           counted. AND FOR THE IMAGINER: under a controller's stick or a thumb, which are never quite still, he drew a
           new chunk at every frame, so what the lab shows under a thumb is not what was judged. New is now 0.2 m/s or
           0.2 radians from what his chunk was drawn for (coded, with tests). With it: the dance's steps apart from the
           walk's, steps told up to 4 m, and no more "his steps are short" of every dance. The course's steps and first
           seconds are counted otherwise from then on: n42 is judged again beside whatever is compared with it
        6  the leader begins again in the middle of a chunk at play, never in training; 0.5 m off there, 0.3 m here
        7  the imaginer's first frame after a new wish holds half of the step after it
        8  no test for the policy saved between two judgements
        9  a kinematic flow carried on from its record (E9 of v7) began its learning rate again at its peak: the trainer
           counted on, the flow's own count, which the rate it trains at reads, began at 0; `flow_log.csv` showed the
           trainer's. So E9 (Dec 8) mended the log and not the rate. Coded, with a test; the imaginer never resumes
        10 each judged character dances a piece of his own, the same one at every judgement; and in the lab each time
           the dance is asked for is another (coded, with tests; `patch_dances.py`). The dance's rows are not to be
           compared with earlier ones: n42 again beside
     D. BETTER CODE
        1  a row's condition and input are made by the same lines twice, in the learner and in play; the commands'
           filter three times; the body a frame earlier, twice
        2  0.12 and 0.18 m stand in the recipe and again among play's defaults; 1.1 s is written by hand in the judge
        3  what can go: `going_on` and `answerStrayed` (measured, not what to train with; with an imaginer they stop the
           run), a window's flow time where each chunk has its own, `trackingDistance`
        4  `isBeside` and `Together` are one rule in two places
        5  `tools/physics_audit.zig` no longer compiles; robot_3d's change since autumn, to be bisected
     E. TO LOOK INTO
        1  the three ways up nobody has learned: floor_1_1_3979, floor_2_2_8197, floor_2_3_2110. Can Geno do them at
           all?
        2  what a start is worth when he gets up: 32 starts each way for its noise and its looks (4.18)
        3  the cut of the chunk (`n37_cut`, 4.21); motion matching runs at 2.15 m/s where 3 is asked (4.13)
        4  4.23's c, h, k and m; one noise held for as long as the same is asked (4.16)
     F. LATER, OR ONLY WITH SOMETHING ABOVE: a cap on what one decision costs; starts from the judge's falls; friction,
        masses and senses drawn at random; Adam's moments kept with a policy; exploration held over a chunk; chunks of 2
        or 5 decisions; one look that does the work of five; overlapping chunks; torque in the cost; 120 Hz; a take held
        out; the learner on the card (D29); B-splines; the page's sliders; tutorial 11.19
     OFF THE LIST: rounds of 16 decisions and a step of 0.04 (B7); a body read at every decision while saving himself
        (0.114 against 0.279, Dec 18); the action's filter, which stays (Dec 21); chunks of 32 frames for the imaginer
        (e: they gain nothing over 16); going on without an answer (4.10); full pushes as the reason for tonight's bad
        judgements

4.27 THE NEXT NIGHT, A DRAFT (Dec 24, 07:50, written before the noon's results; nothing of it is decided, and nothing
  starts without Simon's word). Since 08:43 there is a night on Dec 24, and 4.28 takes the place of c, and of d for the
  dance.
  a  WHAT IT IS FOR. Two things are not good yet. He falls: 0.35 times a minute over all three ways of leading him, n42
     0.15. And the imagined dance is no dance. His steps are as asked.
  b  THE FOLLOWER GOES n42's WAY, all of it in one night and from nothing: broad first, following last. Tonight's own
     rounds an hour give the hours (1,790):
        01_follow         1,440 rounds, 50 min    from nothing, put back when he strays 50 cm: as both nights began
        01_leaning        1,440 rounds, 50 min    the same, on his leader's own pose (g 11)
        02_broad          to 07:00, 12,000        the seventeenth night's draws, from the better of the two; with h's
                                                  five mends, and `saving_steps` in its rehearsals (g 6)
        03_following      2 hours, 3,500          tonight's draws; the rate falls to a tenth (g 8); no rehearsals
     THE RULE BETWEEN THE FIRST TWO IS WRITTEN NOW AND READ BY A SCRIPT, not by me: 02 goes on from 01_leaning if, led
     by motion matching, it falls at most 0.6 times as often as 01_follow over the gentle, wild, course and turning
     sticks, and from noise at most 1.2 times; else, and if anything is missing, from 01_follow.
     WHY SO. n42's way is the only one that has given 0.15, and it was three runs over a night and an afternoon. What is
     new is put where it can be told apart: the lean beside its own control, for 50 minutes of the night; the rate at
     the end, where c's first run has tried it. The five mends enter without a test of their own: they are faults.
  c  THE IMAGINERS, on the second seat: a ladder in which each run differs from the first in one thing. This morning's
     differ in several, and only their large effects can be read. Six of 78 minutes, 22:30 to 06:20:
        01   d's best of this morning, as it was
        02   01, half of the flow's windows begun on his own frames (g 4)
        03   01, told how lively to be in 70 % of the dances' windows (g 2)
        04   01, his limbs weighed evenly in the code's lesson (g 3)
        05   01 with all three
        06   05 for twice the time, if there is any left
     The follower's leaders are motion matching and this morning's best imaginer, half and half, as tonight.
  d  THE BARS, beside n42 judged by the same trainer:
        falls        all three ways together at most 0.10 a minute (n42 0.15)
        steps        led by motion matching at least 0.95 of its, by the imaginer 0.90, from noise 0.90 (gentle stick)
        the dance    the best imaginer alone: hardly moving under 5 %, his hands and feet at 0.6 m/s beside his hips or
                     more (the takes' 0.78, 01_precise 0.34); and the same on the body that follows it
        getting up   both ways 31 of 32; up again after lying, from noise, 28 of 32 (tonight 20, n42 30)
  e  WHAT THE NOON MAY CHANGE IN IT
        c's second run at most 0.20     as above
        between 0.20 and 0.30           03 keeps tonight's draws, without the imagined half of the leaders
        0.30 or more                    03 is n42's own last run, field for field
        c's first run over 0.22         the rate does not fall: g 8 goes
        every imaginer worse than i1    the ladder's 01 is i1's recipe, on the five dances
        guidance at play brings the     it is taken for the lab at once, and the ladder is measured with it
        dance over half
  f  THE AFTERNOON BEFORE IT, in this order: the noon read against its bars; n42 beside the best (i, A1), then guidance
     (A2), on the processor; the fifteen patches on the tree one at a time, each built, tested and seen to fail; the
     recipes and the rule's script, each dry-run for two minutes; the tutorials' pages; push by 21:30.
     DRAFTED (08:00), in the session's scratchpad: the follower's six recipes, written from one text; the rule's script,
     right on five made tables; the launch file, its three branches tried with stand-ins for the trainer. 02_broad has
     the five dances where the seventeenth night had one. The imaginers' recipes wait for this morning's best.
  g  SIMON'S TO DECIDE: whether there is a night on Dec 24, and its hours; whether 01_leaning is worth its 50 minutes (I
     would); whether he wants today's best follower in the lab as it is, or the means of saved ones tried too (A6).

4.28 CHRISTMAS EVE's NIGHT: THE MOTION WRITTEN BY HAND (Dec 24, 08:45; built by 15:30, see k and l). Simon, 08:43: "I
  like your ideas. I would also like to try without any autoencoder in the next night. I want to also try different
  clever ways to encode animations. That would actively pump back energy in the motion: say, average world or local
  speed of the bones as an output of the network, so we can simply scale up the energy. The flow would then not be
  able to go to the average even if dance anims all go in different directions but agree on energy level. It would be
  like vorticity exageration in fluid sim, to fight artuficial viscosity if implicit sim. Also, we could use ik more
  agressively, the flow could output world velocities for feet. Continue brainstorming ideas of this sort and make a
  great plan for chrismas eve run". It takes the place of 4.27's c, and of its d for the dance; the follower's part,
  4.27 b, stays. Simon, 09:19: "I like all your ideas, except the beat idea for feet and hands this brings back problems
  of deciding if we are cycling or not. Phase should not be explicit. Thats the job of velocity spaces and big chunks.
  I am thinking that we could just end the run now. The next one will be better if we start working on it aggressively
  now. End it and learn more about it. Make a more precise plan for the day". So: no beat and no phase, written nowhere
  (f 6); the long chunk moves up to the night's second run (g); the noon's runs were ended at 09:20, and the day is
  written again, hour by hour (i). THIS IS THE GO: the code is being built.
  a  WHAT WAS MEASURED FOR IT, on the takes and the runs there are, without the graphics card.
     THE ENERGY GOES IN THE AUTOENCODER. In a dance the joints turn at 0.98 rad/s; read back from their code at 0.84;
     as the flow then draws them at 0.82. The same in every imaginer of the night and in the noon's first. Seven
     eighths of the loss is the code's.
     A CODE WRITTEN BY HAND LOSES NOTHING. A chunk of 16 frames as 8 cosines over time keeps 0.997 of the speed of his
     hands and feet (6 keep 0.993, 4 keep 0.963).
     SIMON'S IDEA HOLDS. For 289 moments of the dances, the eight other moments most like each (its limbs' places and
     speeds, 9 cm off): the average of what the eight do next has 0.65 of their speed, and 0.50 where a limb is calm,
     for they go different ways. Slow movement keeps 0.67, middle 0.64, fast 0.56. The average of their speeds is a
     speed: 0.72 m/s, beside the moment's own 0.83. So who learns the motion alone learns to slow down, and who learns
     the speed beside it does not.
     WHAT PULLS HIM BACK MAKES HIM STILL. The noon's first run (01_pulled_back, twice as many pushes) walks better
     than 01_precise (gentle step 1.28 m for 1.20, toes 54 cm/s for 59, his way 90 % for 86) and dances worse: 0.27
     m/s for 0.34, hardly moving in 53 % of the dance for 24 %. I had foretold 0.4 to 0.5: wrong. I read it so: taught
     to come back from wherever he is pushed, he comes back from a gesture too, and that is the viscosity of Simon's
     picture. It is no proof: he also had half the time and none of the strayed bodies' answers.
     TWO PAPERS ON DOING WITHOUT AN AUTOENCODER say one thing: the network must answer THE CLEAN MOTION, not the
     velocity toward it as ours do. Li and He, "Back to Basics" (arXiv 2511.13720, images): a network no wider than
     what it draws scores 8.6 answering the clean image, 96.5 answering the velocity (lower is better). Cohan and van
     de Panne, "Less Noise, More Motion" (arXiv 2611.38246, four weeks old, motion): on bare joint places 0.087 with
     half the jerk, 0.149 for the velocity; and where a frame holds turns, speeds and contacts beside the places, as
     ours does, the plain error of the clean motion gives 0.272 at the takes' own jerk, and the one way of their nine
     that scores lower trembles at five times it. Ours is 1,024 wide and would draw 750 numbers: at the edge of what
     they warn of.
  b  THE CODE, WRITTEN BY HAND. No network makes it or reads it; it is a sum of cosines, and the takes written in it
     and read back are the takes. A chunk stays 16 frames, 0.53 s, of which 9 are played. For each number the cosines
     over the chunk are of its change from frame to frame, so that a chunk always begins where he is.
     what                                                    numbers  cosines  in the code
     the 24 joints that move, two axes each                      144        4         576  the pose, as a hint
     the hips' place                                               3        8          24
     the hands' places beside the body                             6        8          48  reached by the arms' IK
     the toes' velocities IN THE WORLD                             6        8          48  reached by the legs' IK
     the body's travel and turn                                    3        8          24
     the feet's contacts                                           2        8          16  the values themselves
     THE ENERGIES: how fast each limb goes                        14        -          14  see c
                                                                                   750
     Every number is weighed by what it moves, in metres: a joint's turn times the length of the limb after it. That
     is what 4.26 g 3 wanted for the learned code, and here it is exact.
  c  THE ENERGY SAID, AND GIVEN BACK. Beside its cosines a limb has its energy: the root of the mean square of its own
     cosines, which is its mean speed over the chunk, in m/s. The hands and the spine have three each - slow, middle
     and fast movement - the hips three, a toe one. The network draws them with the rest. At play the cosines of each
     limb are brought to the energy that was said:
     c <- c * (said + 1 cm/s) / (its own + 1 cm/s), at most 1.6 times, at least 0.8
     It is one line, before anything is turned into a pose. However far the network's motion has gone to the average,
     its speed is the one it said, and an average of speeds is right. A toe has one energy so that a foot at rest
     stays at rest: nothing times anything is nothing. Sound is coded so (Opus, CELT: "gain and shape"): each band's
     energy is written down by itself, and whatever is lost of the shape, the loudness is right. The strength is a
     knob at play: 1 gives back what was lost, 1.2 exaggerates.
     IT CAN BE TRIED THIS AFTERNOON WITHOUT A TRAINING, on i1 and 01_precise: their chunks written in this code, their
     energy brought to what motion matching's next chunk has from there (0.18 + 0.79 times this one, 4.26 g), and read
     back. If it is right, today's imaginers dance today.
  d  THE FEET AND THE HANDS IN THE WORLD. The toes' velocities in the world are drawn; where a foot is said to be
     down, its velocity is none; its place is the sum of them, from where it stands. Motion matching holds its feet so
     already (`VirtualToe`, `solveLegIk`): the toe goes over the floor no faster than it is told, catches up when it
     is left behind, and the leg reaches for it. The imaginer gets the same feet, and its toes should slide as little
     as motion matching's (31 cm/s on the gentle stick, his 54). The hands' places beside the body are reached by the
     arms the same way: the error of four joints one after another no longer ends in the hand. Next, not tonight: the
     hands on the floor when he gets up, held as a foot is; and the hips moved by the foot that stands, half of what
     is missing, the leg the other half.
  e  HE ANSWERS THE MOTION ITSELF. The network's answer is the clean chunk x; the way toward it is (x - z) / (1 - t);
     the last of the steps lands on x. The error is x's own, at even times (the best of their nine for frames like
     ours that does not tremble); the second run weighs it as an error of the velocity, with the times drawn around
     0.3 (the best on bare places). On the smaller of the motion paper's two sets the first way came out too smooth
     (jerk 31.7, the takes' 37.3): that is what the energies are there for.
     And NO PUSHES IN A DANCE: a window that dances is not pushed, one that walks or stands is, half of them. So the
     noon's first run suggests: what walks profits from them, what dances is held back.
  f  IDEAS OF THIS SORT, in the order I would try them.
     1  each limb's energy said and given back (c)                                      tonight
     2  THE SPEED OF WHAT COMES, TOLD. A calm moment of a lively dance and a man who
        stands look alike in one frame, and so calm goes on being calm. Tonight he is
        told how lively to dance by a number from outside, which wanders as the takes'
        own does (4.26 g 1, built). Next: he says himself how fast his limbs will go in
        the coming second, and reads his own promise a chunk later                       tonight, the first half
     3  the feet and hands in the world, the limbs reaching for them (d)                 tonight
     4  the shapes at one size in the lesson as well, as sound is coded: the network
        never sees a small dance and a large one, only where the limbs go, and how
        much                                                                            tonight, a run
     5  pushed away from his weaker self (Karras, "Guiding a Diffusion Model with a Bad
        Version of Itself"): the way he goes, and as much again as it differs from what
        he answered after a tenth of his training. A young network averages more: it is
        the direction of the viscosity itself, and he is sent the other way. Without an
        autoencoder any two of them speak one language                                  at play, tomorrow
     6  a beat for each hand and foot, turning by itself. DROPPED on Simon's word (above):
        it would have to be decided whether he is cycling or not. What repeats is seen in
        the speeds and in a chunk long enough to hold it                                 never
     7  chunks by the way gone, not by the time: 16 poses ten centimetres of movement
        apart, and how long each took. Such a motion cannot stand still, only say that
        it took long                                                                    later
     8  begun on a real chunk: of the takes', the one that fits, half drowned in noise,
        and drawn from there. At worst a real dance                                     at play, later
     9  eight chunks drawn, the one played whose energy is nearest to what was said      only if 1 fails
     10 the leader exaggerated by as much as the follower loses                         once he dances
  g  THE NIGHT, 22:30 to 9:00, AS IT WAS PLANNED IN THE MORNING; as it will run: l.
     The follower goes from nothing as 4.27 b has it. Beside him, on the second seat, five
     imaginers without an autoencoder, each from nothing and each unlike the first in one choice:
     01_by_hand     22:30   100 min    b to e as they stand
     02_long        00:10   100 min    01, chunks of 32 frames (1.07 s), twice the cosines, 15 frames played: a whole
                                       step or gesture is decided at once, and nothing is squeezed any more
     03_sharper     01:50   100 min    01, the error weighed as the velocity's, the times around 0.3
     04_one_size    03:30   100 min    01, the shapes at one size in the lesson (f 4)
     05_twice       05:10   200 min    01 again, twice the time: whether it is time that is missing
     THE FOLLOWER'S LEADERS are motion matching and, half and half, the best imaginer there is at 22:00. If 01_by_hand
     has had its lesson in the afternoon (i) and is at the bars of h, it leads him from his first minute, and at night
     02 begins at 22:30. If not, 01_precise leads him, its energy given back if that is shown right by day; and for his
     last two hours a script written before the night looks at 01_by_hand's own measures: at the bars it leads him.
  h  THE BARS for the imaginer alone, set now:
     the code        the takes written and read back: every body within 5 mm, the speed 0.99 (0.86)            by day
     as drawn        the joints' turning at least 0.93 of the takes' (0.84)
     the dance       hands and feet 0.65 to 0.95 m/s beside the hips (the takes 0.78, i1 0.46, 01_precise 0.34);
                     hardly moving under 5 % (24 %)
     the walk        gentle step at least 0.95 of motion matching's (0.90), his way 90 % (86)
     the feet        toes on the gentle stick at most 1.2 times motion matching's (1.9)
     the jitter      the jerk of hands and feet at most 1.3 times motion matching's: new, for a raw flow may tremble
  i  THE DAY, HOUR BY HOUR, from 09:20: the runs ended early win three hours. On the left the hour a step is DONE by.
     10:45   THE FIFTEEN MENDS of the morning on the tree, each in a commit of its own, pushed.
             Right if: every mend's own test fails without it.
     11:15   THE CODE BY HAND, on the processor: the frame's 18 new numbers (toes and hands), the cosines, the energies.
             Right if: motion matching's own tracks, written in it and read back, have every body within 5 mm, 0.99 of
             the speed.
     12:15   THE WAY BACK TO A POSE: the energy given back, the feet and the hands reached by the limbs.
             Right if: a code spoiled on purpose, its cosines at 0.8, comes back at its own speed; a foot said to be
             down does not move; no knee and no elbow turns over.
     13:00   TODAY'S IMAGINERS WITH THEIR ENERGY GIVEN BACK, i1 and 01_precise, on the processor, ten minutes each.
             Right if: the dance goes at 0.65 m/s or more (now 0.46 and 0.34), hardly moving under 5 % of the time.
             This is Simon's idea alone, before any training. If it fails I learn why before the lesson is begun.
     14:15   THE LESSON ON THE GRAPHICS CARD: the code's layer, the energies, the answer that is the motion.
             Right if: the card and the processor give the same code and the same chunk, number by number.
     14:45   THE FIRST SHORT LESSON, 15 minutes from nothing.
             Right if: its error falls all the way, its file plays, and its dance and its step are no worse than
             01_precise's were after three hours.
     15:45   what it shows, mended, one thing at a time; a second one, 15 minutes.
     17:30   01_by_hand, ITS WHOLE LESSON, 100 minutes on the card - if Simon lets me have it by day: the follower would
             then be led by it all night, not in his last two hours alone. While it learns, on the processor: the
             follower's two recipes, his mends (4.26 h), the tutorials' styled pages.
     18:15   JUDGED at the bars of h, and IN THE LAB: Simon steers him. His eyes come before any number.
     20:00   the other recipes, two minutes each; the queue's files, dry; the README with its bars; the numbers to
             Simon. NOTHING NEW ENTERS AFTER THIS.
     21:30   every branch in main and pushed
     22:15   the launch rehearsed on the night's own files
     22:30   THE RUN, on Simon's word
     WHAT IS NOT PROVEN BY 20:00 DOES NOT RUN: 04 goes first, then 03, and their time goes to 05. If the code by hand
     itself is not right by then, the five are 4.27 c's, with the energy given back at play.
  j  WHAT MAY GO WRONG. Three times as many numbers to draw, and a third more work an update: at 100 minutes about
     50,000 updates where i2 had 140,000; the motion paper's answer converges in half of them, and 05 measures it. An
     arm brought to more speed may go through the body: at most 1.6 times, and the joints' ranges hold. The energies
     may be said wrong: they are measured beside what was then played. And the physics may not follow a livelier
     dance: he is judged behind it before he is led by it.
  k  WHAT WAS BUILT, AND WHAT IT SHOWED (Dec 24, by 15:30; on main).
     THE CODE is b's table as it stands: 736 cosines and 14 sizes (`src/motion_code.zig`). Takes written in it and read
     back, the feet and the hands reached by the limbs: a walk 1.5 mm off, a run 4.0, a dance 5.6 at 0.99 of its speed,
     a fall and its way up 2.2. A foot that stands slides 3.7 cm in a stay; motion matching's 3.2, 01_precise's 11.4.
     THE FIRST LESSON OF A QUARTER OF AN HOUR (12:45), against 01_precise's three hours and motion matching: the dance
     0.95 m/s (0.33; 1.02), hardly moving 0 % of it (24; 0); the gentle step 1.30 m (1.20; 1.34), his way 95 % (86; 95).
     His toes slid as before, 61 cm/s (59; 31). So what kept him from dancing was the learned code and the pushes; a
     network that names the clean motion and says its size does not go to the average.
     THE FLOOR (8e3fc7b1). The code says how a toe goes over the floor, not how high the floor is: he sank or floated by
     centimetres, and the leg that stood was too long or too short. Each toe's standing height is measured from the
     takes; a toe that is said to be down comes to it, none goes under it. His toes: 45 cm/s for 61. Moments that no
     body could do, in a dance: 20 % for 26 (matching 9).
     THE SEAM (2990e0d8). A chunk began in his pose, not at his speed: his hands changed speed by 21 m/s2 there, by 13
     in any other frame, three times a second. The difference is taken up over a few frames, as by a spring: 16.
     THE CARD ROUNDS A LAYER'S PRODUCTS TO 8 BITS (bfloat16): the codes written by one were 7 mm off. They have a kernel
     of their own now, summing in 32 bits (`code_cosines`).
     MORE TIME DID NOT MAKE HIM BETTER. The whole lesson, 100 minutes and 104,512 updates, seven times the quarter
     hour's: he walks the same, and dances more on one spot: his hips 0.33 m/s for 0.48 (matching 0.54), his feet going
     30 cm or more 0.58 times a second for 1.20 (1.44). Yet he knows more (`measureWhatHeKnows`): of what motion
     matching does next in a dance he leaves 43 % unexplained at his first look, for 55; and as little of players he
     never met as of his lesson's, so nothing is learned by heart. And from motion matching's own frames every chunk he
     draws is whole: he goes 0.72 m/s for 0.72, his toes 0.98 for 1.01. IT IS LOST CHUNK AFTER CHUNK, in the places that
     he comes to by himself, where nobody showed him what to do.
     ANSWERED WHERE HE COMES TO (`own_answers`): a lesson of ten minutes, three windows in ten from 12,288 answers that
     motion matching gave him there. He obeys sooner: in turns 14 % of his way in the first second for 1 (matching 7),
     on the course 35 for 23 (30), wild 42 for 39 (45). His hips in the dance 0.40; his toes worse, 50 cm/s for 42.
     HIS BODY BEHIND HIM, in physics, judged on the processor: n42, who never saw him. The dance 0.92 as lively as
     motion matching and hardly moving in 1 % of it (behind 01_precise 0.42 and 33 %); the gentle way 73 and 95 % (66
     and 86). In 162 minutes 42 falls behind the quarter hour's, 51 behind the whole lesson's, 33 behind 01_precise.
     TOLD TO BE LIVELY HE TRAVELS AGAIN, without a new lesson: the long lesson's file, its dances asked for at 0.95 of
     how lively motion matching's are (0 the calmest, 1 the liveliest) instead of anywhere between: his hips 0.50 m/s
     for 0.33, his feet going 30 cm or more 1.13 times a second for 0.58; by the measure of 4.29 c 0.15 for 0.18.
     THE FOOT THAT SWINGS WAS PULLED DOWN (c919adcb). Read again, his standing feet never slid more than motion
     matching's: 3.3 cm in a stay, for 3.2. Four fifths of "his toes' centimetres" were SWINGING feet that passed under
     2.5 cm: a toe's height was pulled to that of the drawn pose, an average's, whose knees bend too little. Its height
     is its own now. Toes on the gentle stick 16 cm/s for 42 (31), in a run 12 for 64 (22); the tops of his swings 9.6
     cm for 9.2 (9.5), in a run 21.6 for 19.5 (21.2). THE BODY BEHIND HIM FALLS A THIRD LESS: 32 times for 51 behind the
     whole lesson's, 26 for 42 behind the quarter hour's (01_precise 33), dancing at 0.89 and 0.94 of matching.
     (Here stood another reason, told to Simon at 15:41 and wrong: that his steps fell short and dragged the feet. Made
     longer alone, the toes were as before, 43 cm/s for 42. Everything made a fifth larger had helped by lifting them.)
     TRIED AT PLAY AND LEFT OUT. His body moved so that the standing leg reaches its foot: toes 40 cm/s for 45, but 35 %
     of a dance's moments no body could do, for 20. Eight looks for four: nothing. Two looks a step, the second from
     halfway: his way 81 % for 79 in the first second, the rest the same. Pushed away from what he does when nothing is
     asked (1.4): his way better by 3 to 5 points, his toes worse by 5 cm/s. One noise for all his chunks: 4.29 f.
     FOR LATER: a code that goes on from his own speed by its form (that speed, and waves that begin at none); how high
     each toe is, said outright; the body's middle held over the foot that stands.
  l  THE NIGHT AS IT WILL RUN takes the place of g and of 4.27 b; its recipes, its rule and its bars are in
     examples/geno_lab/recipes/nineteenth_night/. What changed, and why:
     THE FOLLOWER GOES DEC 23's WAY FIELD FOR FIELD, and what is new comes last. The noon's second run, which was to say
     whether last night's own draws had made him worse, never ran: so nobody knows, and the only way that ever gave 0.15
     is gone whole: 02_broad until 06:40, then its two steps of 720 rounds, each judged. After them 05_both_leaders: the
     new imaginer leads half of them, and he practises saving himself as he plays it. If that makes him worse, the
     policy before it is the night's.
     THE RATE DOES NOT FALL: the noon's first run was at 0.40 after ten minutes, its bar 0.22.
     THE IMAGINERS beside him, each from nothing and 100 minutes. The first is the afternoon's with one thing more, the
     one that k points at: HE IS CORRECTED WHERE HE COMES TO, BY HIMSELF AS HE THEN IS (be273425). Every twenty minutes
     he plays; motion matching says from where he then stands what it would do; and those answers take the place of the
     last ones in his lesson. The first ones are the afternoon's. Then 02_long, chunks of a second; 03_from_bodies, with
     answers from bodies as physics left them besides; 04_small, for the page; 05_sharper: all four corrected as the
     first is. A lesson of twice the time is out: the afternoon has answered it. 04_one_size of g is out: it was not
     proven by day.
     WHO LEADS THE LAST PIECE is chosen by a script at 07:30, by 4.29 c's measure: the night's first or the afternoon's.

4.29 HIS OWN MOTION, CLEANED: FMP (Dec 24, 15:50). Simon, 15:17, of https://arxiv.org/html/2611.38630v1: "study deeply
  this paper. How hard would it be to use some of these ideas. Is there a way to combine this with what we are doing? If
  you think it could make sense, Add to the plan the ideas that could work." Cheng, Zargarbashi, Huang, Yoon and Coros
  (ETH Zurich), "FMP: Flow-Matching Motion Prior for Humanoid Control", November 28.
  a  WHAT IT IS. A small flow (0.7 million weights) learns windows of 0.2 s of human motion, told the task: in tennis,
     where the ball is to be hit and in how long. It is frozen. Then a robot learns by trial and reward, in physics. At
     every decision the last 0.2 s of what it DID are mixed with noise, to between 0.4 and 0.8 of the way to clean, and
     the flow cleans them again in four looks, told the task. What comes out is the natural motion nearest to what the
     robot does that also fits the task; the reward is how near the robot was to it. No clip is chosen, and none has to
     be in step with it. Little noise keeps what it does, much noise follows the task.
     Tennis, where the task's own reward speaks for a tenth of a second around the hit: 0.81 of the balls met; without
     the flow 0.08; with a flow that is not told the task 0.07. The robot plays it, untrained on itself.
     THEIR OWN LIMITS: how much noise is found by hand, task by task. And who is asked for what he does already may
     learn one way only: some of their players answer everything with a forehand. In plain walking it is as good as the
     score-matching prior before it (5.4 and 5.8), no better; what it has more is that it says, frame by frame, what
     it wants.
  b  HOW NEAR WE ARE. Three of its four parts stand here under other names:
        their frozen flow, told the task     our imaginer: a flow over chunks of half a second, told the stick
        noise on a motion, and cleaned       "he saves himself" (Dec 23): far from his leader, he draws his chunk from
                                             his leader's with noise on it, in five looks
        a reference made of what he does     the leader who begins again from his body
     NOT HERE: his own last moments cleaned, as what he is asked; a lesson without any leader; and a measure of how
     natural he moves. They learn by trial, 4,096 robots at once; ours walks the error back through the physics, and
     that wants just what theirs gives, a motion to be near to: it can stand where the leader's frame stands.
  c  TONIGHT: THE MEASURE. Their count of how natural a motion is (the Frechet distance): windows of a third of a second
     of him, and of motion matching behind the same stick, are two clouds; how far their middles and their spreads lie
     apart, over how much motion matching's own varies. 0 is the same motion, 1 a statue in his mean pose. (They divide
     by what two halves of the takes are apart: that fails where all characters do the same, as in a straight run.) It
     sees both of our old faults, the average (too small a cloud) and the tremble. The generators we have:
                                      01_precise    quarter hour    whole lesson    own answers, 10 minutes
        the dance                        0.65           0.15            0.18            0.24
        gentle, wild and turns, mean     0.022          0.046           0.032           0.033
     So the new ones dance four times nearer to him, and 01_precise, with its learned code, still walks nearer. A third
     of what lies between is the middle, a mean pose that is a little off: to be found. And the whole lesson did teach
     him to walk nearer than the quarter hour, which no count of mine had shown.
     A minute on the processor, and nobody has to look: so a script can choose at night which imaginer leads.
     HOW HARD: done, as a script. Into the judge itself: a morning's work, later.
  d  THE NEXT ONE TO BUILD, for the follower: FAR FROM HIS LEADER HE IS ASKED FOR HIS OWN MOTION, CLEANED. Shoved, he
     strays; today his leader begins again on his body, and he is asked to do as that leader does from there, frame by
     frame. A step to the left that would have saved him costs him the same as a fall to the right. Instead: where his
     body was more than 12 cm from his leader in a chunk, what it did is written as a code (`MotionCode.write`), mixed
     with noise to half the way, and cleaned by the imaginer in two looks, told what the stick asks; that is what the
     chunk is held against. The imaginer needs nothing new: he knows chunks that begin at a given frame, told the wish.
     WHAT IT MAY GIVE: Simon's wish of Dec 19, to stumble as people do and to stay up when pushed a little.
     HOW HARD: what a chunk is held against is known only after the chunk was played, and today it is there before. The
     learner has to hold its terms back until then; the walk back through the physics stays as it is. Half a day with
     its tests, then two runs of an hour, with and without, from one policy. Not tonight: nothing goes into the
     follower's lesson that was not proven by day.
     THE BARS: shoved while he runs and while he stands: at least 2 more of 32 that never fall, or 0.8 times the falls
     over all; the ways and the steps as before; the dance not under 0.9 of what it was.
     WHAT MAY GO WRONG is their own warning. So only where he is far from his leader, and never less noise than half.
  e  LATER, for a game: A TASK WITHOUT A CLIP. A wish that a number can say - the hand at the branch, the branch at the
     fire's place - beside "move as the flow finds natural". Their robot carries a box 0.83 of the times, told where the
     box is; 0.55 not told. It wants takes in which somebody bends down, lifts and carries: LAFAN1 has none that show
     what is carried. Which takes, is Simon's to say, when the time comes.
  f  TRIED THIS AFTERNOON AND LEFT OUT: ONE NOISE FOR ALL HIS CHUNKS. They keep one noise for a whole episode; our
     imaginer throws his dice anew with every chunk, and I thought that this kept his dance on one spot, one throw to
     the left and the next to the right. Kept by 0.7, by 0.9 and whole, on the long lesson's file: his hips 0.33, 0.31
     and 0.34 m/s for 0.33, his steps the same. The dice are not what decides.
  g  NOT TAKEN. Their network (ours knows more of the wish and the frame before); learning by trial; and, kept for when
     the page is the question, the next chunk drawn from what is left of the last: it would halve the looks on a phone,
     and hold him to a plan where the stick changes.

4.30 NOT PUT BACK WHEN HE FALLS: STUBBORN (Dec 25, 07:15). Simon, about 07:04: "Study deeply this
  https://arxiv.org/html/2606.12814v2. Maybe some ingredients of this method are what we are missing. Investigate,
  discuss with me. Maybe add to the plan." Yang, Ren, Weng, Liu and Kong (SUSTech), its second version, November 23. A
  PROPOSAL, but for d 1, their shove as a measure: Simon, 07:25, "Yes for push test". Built and run the same morning:
  THE BAR IS PASSED, so d 2 falls away.
  a  WHAT IT IS. One policy for a robot of 29 joints that follows a given motion and gets up when it falls. It learns
     by trial and reward. It makes up no motion: there is always a clip to follow. Four ingredients:
        1  A SOFT END. 25 cm too low or too high, or turned by more than 90 degrees, an episode ends only by chance:
           0.005 at each of 50 steps a second, so after 4 s on average. Until then he lives through his fall
        2  WHERE HE IS BAD HE STARTS MORE OFTEN. Every frame of the clips has a weight, up where the error is large,
           down where it is small; cut short, only the last third before the end goes up
        3  his body's pose is compared as seen from his own heading
        4  another robot each time: friction 0.4 to 1.0, masses and motor strength 20 % up or down, the trunk's centre
           5 cm off, orders up to 20 ms late
     THEIR NUMBERS. Pushed at 5 m/s in one dance, 40 trials: back within 25 cm in 100 % with 1 and in 62.5 % without;
     ending after a fixed 4 s does as well, 97.5 %. Over all of LAFAN1, how far his body's places are off: ended at
     once 62.7 mm; by chance, 0.05 a step 52.5, 0.01 50.7, 0.005 48.9; never ended 56.3. Ingredient 2: his joints
     120.7 without, 119.4 with (thousandths of a radian), 1 %. 3 and 4 are not measured apart. NOT SAID: the network,
     its inputs, the number of robots, the hours, a second seed, and what "without 1" does at a fall. Nothing on
     standing still, small steps, sliding feet or variety.
  b  IS IT WHAT WE ARE MISSING? FOR THE MOTION, NO. It has a clip where we have to make the motion up, so it cannot say
     how not to fall back to the average. One remark of theirs is ours too: where nothing ever ends, their policy
     takes to easier motions in place of the ones shown. And tonight says where our small steps came from: 02_broad,
     6.4 hours with 45 % of rehearsals, two thirds of those in one look, then 03_own_motion, 16 minutes without any
     and with a flow time for each chunk (4.23 B 2 foretold it). Told six points of his leader, his motion made from
     noise:
                                          02_broad, last judgement     03_own_motion, 720 rounds later
        falls a minute                              2.24                             0.28
        a step, of motion matching's:
          gentle, wild, course, turning     0.43 0.42 0.59 0.51              0.93 0.83 0.97 0.77
     Two things changed at once, and which of them did it is not known. ALONE, told the stick and nothing else, he was
     not judged tonight; on Dec 23 this same change left him at steps of 0.34 m there. For that we have the imaginer.
  c  FOR THE FALLS, WE HAVE MOST OF IT UNDER OTHER NAMES.
        1  a fifth of our episodes begin on a fallen body (79,871 of 02_broad's 410,788), half of those as another
           character's fall left it, still moving: the rest of a fall is practised, but not his own in one piece
        2  the table of hard motions (4.6): half of what is asked is drawn by where he falls, no row over 4 times its
           even share, and the same again at once after a fall, every second time. By falls alone, not by how badly
        3  he sees everything from his heading, untilted (2.7), and his leader begins again on him
        4  NOT HERE: one floor, one body, one strength, for all 256
     WHAT A FALL COSTS was our question too. Without a price the old tracker fell twice as often (Dec 10, one seed).
     Theirs says that both ends are worse: no price 56.3 mm, the whole price 62.7, a small one 48.9. But their small
     price is also a fall lived through, and they do not take the two apart. Ours pays the whole price and lives
     through a part of the falls. So what is open is the living through, not the price: d 2 keeps the price as it is.
     AND HE GETS UP: shoved at 6 m/s as he stands, 32 of 32 went down and were up again, in 2.4 s on average (03, this
     morning, behind motion matching); from limp falls 31 of 32, in 3.6 s. Another body and another floor than theirs:
     no contest, but no hole to be seen.
  d  WHAT I WOULD TAKE, in this order.
     1  THEIR SHOVE, AS A MEASURE: 5 m/s in the middle of a dance, four ways, 64 characters, back behind his leader
        within 20 s. Our judge shoves him standing (6 m/s) and running (3), never dancing. One more trial in the
        judge, then minutes on the processor. BAR: 95 %. Reached, this paper has no more to give us on falls.
        DONE, 09:21 to 09:26 (`Shove.in_a_dance`, `Comeback` in src/robot_course.zig). BACK means: on his feet, within
        12 cm of his leader's pose for a whole second, and not down since. 12 cm is where he stops following and
        saves himself; dancing unpushed he is 5.7 to 6.2 cm off.
                                    04_following, the night's     n42_follower, Dec 23's     nobody pushed (0 m/s)
          motion matching leads     64 of 64, after 3.6 s         64 of 64, after 3.2 s      64 of 64
          the imaginer leads        64 of 64, after 3.3 s         63 of 64, after 3.7 s      64 of 64
        47 to 55 of the 64 go to the floor of it, and are up in 2.3 to 3.2 s. WHAT IT DOES NOT SAY: their clip goes on
        without the robot, our leader begins again from him, every 1.4 to 1.7 s in these minutes and every 4 without a
        push. That is how the game plays, and not the same test as theirs.
     2  ONLY IF 1 IS MISSED, HE LIVES THROUGH HIS OWN FALL. One fall in four ends nothing: the lesson's piece ends
        there as now, so a fall keeps its price, but the body goes on and its leader begins again on it. That is also
        how the game will play: nobody puts him back there. It takes the place of the bodies others left, never more
        than a quarter down at once. The two parts it needs stand since Dec 22, for straying alone (`Fleet.went_on`,
        `Stream.answerStrayed`). BAR, two runs of 720 rounds from one policy, with and without: up after lying 31 of
        32 both ways, falls over all at most 0.9 times.
     3  WITH THE GAME'S LESSON, ANOTHER FLOOR AND ANOTHER LOAD EACH TIME: snow, wet stone, a full bag. Both are in
        robot_oft_plan.md already (a floor of his own for each character, tilted, with its own friction; loads to 15
        kg); the paper says that one policy can hold a friction from 0.4 to 1.0. Masses, motor strength and late
        orders are for a robot that nobody knows exactly, and ours is known: left out, but for his strength, later,
        when he is tired. BAR, the same two runs: on the plain floor without a load at most 1.1 times the falls; on a
        floor of 0.5 with 10 kg on his back at most half of them.
  e  NOT TAKEN. Weights by error (2): a gain of 1 % there, and in this morning's judgement the rows with the shortest
     steps, wild and turning, are the ones he falls in most: the table weighs them already. Their rewards: ours walks
     the error back through the physics. And no soft end for straying: being forgiven for it is what made him run at
     one and a half times the speed asked (4.10).

4.31 WALKING FIRST: TEN IDEAS, AND THE TWENTY-FIRST NIGHT (Dec 26, 22:48 to 23:45). Simon, about 22:48: "Brainstorm the
     next ideas in the plan for getting a state of the art walking robot. I am thinking, maybe better data with more
     locomotion coverage, maybe procedurally changing the target motion to be more responsive and fast? [...] Find your
     favorite 10 ideas to try next to improve quality, robustness, versatility of our walking/running ragdoll. Now lets
     focus on navigation. Dance and getups will take a backseat for one or two days". About 23:05 he named the data: his
     own takes in the capture suit, his right hand up as if it held a lantern, "so we can use it for holding something.
     This will be perfect". And at 23:15: "Train it on the data I gave you. We focus on trying to learn responsive
     strafing, and quick turns when running aligned. Timescale the anims 30% up and down, for coverage."
  a  THE DATA, in seconds. The library is the twentieth night's, 25 minutes with its floor and dances; LAFAN1 is all 77
     takes; his are 19, on a flat floor.
                                                 the library   all LAFAN1   his takes
          faster than 1.8 m/s                            128        1,385         218
          faster than 2.8 m/s                             25          419          99
          over 1.8 m/s and turning 30 degrees
            or more in half a second                      21          211          50
          the speed changing by over 4 m/s2               11          172          42
          sideways / backwards                      not counted                82 / 41
     So eight minutes of his hold more quick turns than all we had trained on. And LAFAN1 has 63 minutes of obstacles
     that nobody has used, with some 640 real steps up of 15 cm and more, and 550 down.
  b  HE HARDLY FALLS ANY MORE; HE IS SLOW. Dec 23's best behind motion matching on Simon's takes, told six points, 32
     characters for a minute each on the flat floor (the last column: the target on the old library).
                                      a fall every   of the way asked, in the first second
                                                     he       the target     the old target
          a calm stick                1,919 s        70 %     90 %           79 %
          a wild one                    600 s        30 %     57 %           41 %
          strafes                       799 s         7 %     54 %           41 %
          runs turned back              789 s        -4 %     17 %           10 %
     The twentieth night's network falls 8 to 40 times as often on the same minutes, and is as slow.
  c  THE TARGET ASKS WHAT NO BODY CAN DO just there: behind sudden wishes motion matching's motion is pushed from more
     than 10 cm outside its feet in 35 to 41 % of the moments, on either library; behind a calm stick in 21 to 28 %; he
     is in 9 to 18 %. It jumps from take to take without a foot to push from, and he, who needs one, comes late.
  d  PLAYED FASTER IT ANSWERS SOONER, and asks for no more that is impossible (the old library, 32 characters):
                                                  in the first second, wild / strafes   impossible, the same
          as it is                                              41 / 41 %                     35 / 37 %
          a tenth faster                                        47 / 51 %                     34 / 38 %
          a fifth faster                                        53 / 63 %                     35 / 39 %
          a third faster                                        62 / 80 %                     38 / 42 %
          a fifth faster, only while its speed changes          46 / 53 %                     35 / 36 %
          its acceleration raised from 5.9 to 14 m/s2           42 / 46 %                     34 / 33 %
     So Simon's idea is right, and the simplest form of it is the best: the takes themselves, faster and slower.
  e  ON STEPS HE FALLS BECAUSE HE NEVER SAW ONE CLIMBED. A fall every 80 s on the flat floor, 31 s on steps of 8 cm, 14
     s on 17 cm, 9.7 s on 33 cm. Slippery sides change nothing: it is no toe that catches. What he follows there is a
     flat walk with its feet lifted.
  f  THE TEN, in the order I would take them.
      1 HIS LANTERN TAKES ARE THE WALKING LIBRARY, the right hand free to hold something. Tonight.
      2 EACH TAKE AT 0.7, 1 AND 1.3 OF ITS SPEED (d). Tonight.
      3 HE IS ASKED FOR WHAT HE IS BAD AT: strafes whose way jumps about while he faces on, a new wish every 0.4 to 2 s.
        Tonight (`PlayerSettings.strafe_share`, `travel_seconds`).
      4 A TARGET THAT A BODY CAN DO (c). The place and the lean of the motion are put right before he sees it, so that
        every start, stop and turn is pushed from inside its feet: it leans first, then goes. BAR: impossible in 15 % of
        the moments or fewer, and still 45 % of a wild wish in the first second. The first thing after tonight if he is
        not quicker.
      5 HE SEES THE TURN COMING. He is told where he is to be 0.13 s ahead; half a second ahead motion matching knows it
        as well, from the take it plays, and a new wish replaces it at once, so it costs no delay. BAR, two runs of 720
        rounds from one policy: 10 points more in the first second of a strafe.
      6 LAFAN1'S OWN FAST TURNS, STARTS AND STOPS beside his takes, chosen by a table of speed and turn so that no cell
        stays empty, with his right arm laid over theirs. BAR: the target makes over 60 % of a wild wish in the first
        second.
      7 REAL STEPS (a, e): the 63 minutes of obstacles, the ground under them built again from where the feet stood.
        BAR: 33 cm steps, alone, a fall a minute instead of six.
      8 ON STEPS HE GOES AS THE GROUND LETS HIM: slower where it is steep, each foot on the middle of a cube, and only
        his hips, his feet and his way are held to the motion. It comes with 7.
      9 HIS OWN GOOD RUNS BECOME TAKES: the minutes in which he did what was asked, on steps with the helping force
        fading, are recorded, cleaned and added to the library. PARC went from 27 to 68 % of its courses so.
     10 PRACTICE WHERE HE IS SLOW, NOT ONLY WHERE HE FALLS: the rows are drawn by how much of the way he misses too; and
        a value for what comes after his window of 1.1 s, since a stumble is paid for later than that.
     BEHIND THEM: saving himself practised as he plays it (coded, `rehearsal.saving_steps`), far from his leader his own
     motion cleaned, stumbles from `pushAndStumble`, slippery ground and loads, slow and fast learnt apart and joined.
  g  THE TWENTY-FIRST NIGHT (recipes/twenty_first_night/README.md): 1, 2 and 3 of f, alone, from nothing, on the flat
     floor, to eight in the morning. Its bars were written before it ran: 25 % of a strafe in the first second and 5 %
     of a run turned back, a fall every five minutes at most.
  h  READ FOR IT: motion matching as the target of a parkour robot (arxiv.org/html/2602.15827), motion made for tracking
     (2604.17335), PARC (2505.04002), footholds as a reward on stairs (2601.10365), stairs with the imitation loosened
     (2612.11355).
  i  WHAT THE NIGHT GAVE (the README's last section has the numbers). His steps are big now: 161 cm behind a calm
     stick, 166 behind a wild one, 105 in a strafe, where Dec 23's best made 135, 138 and 57 and the target makes 158,
     184 and 139. He comes to 83 to 99 % of the speed asked, for 58 to 88. What gave them: no rehearsal, and a learning
     rate that falls at the end. What did not come is the first second: 22 % of a strafe, nothing of a run turned back.
     And he falls twice as often as Dec 23's best where the stick is wild.
     WHY 4 IS NEXT. The rule written before the night says so, and the first second was then looked at by the tenth. In
     a run turned back motion matching itself waits a quarter of a second, and then changes its speed by 12 m/s2, which
     no feet can push; he begins when it does and gets 6 to 8. In a strafe he begins a tenth of a second after it. So 4
     has two halves: the target BEGINS AT ONCE, and asks for no more than about 6 m/s2, leaning into it. A body that did
     so would make 63 % of a strafe's first second and 32 % of a 2 m/s run's. (TOO MUCH, said on the same day: it has no
     foot there yet to push from. 33 to 40 % and 5 at most: 4.32 c.) The tenth of a second in a strafe is for 5.

4.32 THE HANDOVER (Dec 27, 12:50). Simon, about 11:45: "The zimr project will take over from you. Make a clean handover
     by updating the plan with what we did, what we think we should do, push everything including weights." From here on
     this plan is his cloud project's. Where this part and an older one differ, this one counts.
  a  WHAT HE CAN DO TODAY. No one network does it all: each was taught something else, and EACH HAS ITS OWN WAY TO BE
     LED. Either the whole motion is handed to him (`answered` to the judge), or he is told only where six points of him
     will be in 0.13 s, and makes up the rest from noise (`from_noise`).
       night21_steps/06_big_steps  THE WALKER, Dec 27. Walks, runs and strafes with big steps, his right hand up. He
                                   sees no ground, was not shoved in his last two hours, and where he falls he lies.
                                   ALWAYS TOLD SIX POINTS: handed the whole motion, a step falls from 134 cm to 48.
       n42_follower/01_from_own    THE STEADY ONE, Dec 23. Falls least, takes a shove, gets up, dances; slower. Told six
                                   points he hardly falls (1.20 m a step), handed the motion he steps out (1.55 m) and
                                   falls every six minutes.
       night20_land_end/05_hints   THE GAME'S, Dec 26, in the tree as `assets/policies/geno_policy_ground.znet`. Sees
                                   the ground. On cubes of 33 cm with the helping force, which then carries 60 to 74 %
                                   of his weight, and the motion handed to him: of 64 nobody fell in a minute behind a
                                   calm stick, one every 21 minutes behind a wild one. Without the force one every ten
                                   seconds there; on a flat floor one every two to three minutes behind a calm stick,
                                   every half minute behind a wild one.
       night19_first/imaginer      makes up motion by itself (4.24, 4.28); none has led him in training since Dec 25.
     The lab's page opens on the game's, on steps and with the helping force; its panel has the seventeenth night's too
     (`geno_policy_input`, a flat floor). The walker and the steady one are on no page: the lab as a program plays them
     from their runs' folders.
     THE NUMBERS TO COMPARE WITH, on takes that the walker had never seen (the game's seven, of LAFAN1), told six
     points, 64 characters on the flat floor. The target is motion matching itself:
          the stick                          a fall every      1st second   after it   a step   no body could
          calm         the steady one        none in 3,838 s        65 %       81 %   1.20 m            10 %
                       the walker            3,833 s                68 %       85 %   1.34 m            10 %
                       the target                                   83 %       99 %   1.58 m            26 %
          wild         the steady one        728 s                  28 %       62 %   1.25 m            12 %
                       the walker            522 s                  32 %       72 %   1.44 m            12 %
                       the target                                   39 %       74 %   1.57 m            38 %
          a run        the steady one        none in 1,598 s        -3 %       59 %   1.27 m            14 %
          turned back  the walker            307 s                  -4 %       70 %   1.52 m            15 %
                       the target                                    5 %       76 %   1.64 m            41 %
          strafes      the steady one        1,580 s                 8 %       53 %   0.49 m            10 %
                       the walker            none in 1,598 s        17 %       77 %   0.81 m             9 %
                       the target                                   38 %       88 %   1.12 m            30 %
     (1st second, after it: how much of the way asked. No body could: the moments in which the motion is pushed from
     more than 10 cm outside its feet.) The command that prints them is in e; run twice today, it gave the same lines.
  b  WHAT HELPED, and what did not. Each was measured once, on one lineage; none of it is a law.
        + his leader begins again from his body every 1.1 s (D32)
        + at play, told six points instead of handed the motion: one fall in 128 minutes where there were 22 (the steady
          one, Dec 25)
        + NO REHEARSAL: a step behind the calm stick grew from 62 to 113 cm in 160 rounds without it
        + a learning rate that falls to a tenth over the last 40 minutes: 1.74 falls a round became 0.94
        + Simon's own takes at 0.7, 1 and 1.3 of their speed: the target makes 53 % of a strafe's first second, where it
          made 41
        + the motion judged before the falls, for who hardly moves never falls: steps, speed and first second, then the
          toes, then the falls
        - more practice of what he is bad at: 22 % of a strafe's first second, where 25 was the bar
        - a target that accelerates harder (14 m/s2 for 5.9): hardly quicker, for it jumps from take to take
        - more hours of the same lesson on steps: it had stopped getting better long before its end
  c  WHAT I WOULD DO NEXT: IDEA 4, A TARGET THAT A BODY CAN DO (4.31 f, i). All of it by day, on the processor; a night
     only when the target itself has met its bar.
     WHAT TO EXPECT OF IT, reckoned today, and more sober than 4.31 i. A body is pushed only from where a foot stands:
     with his middle 0.95 m up, a foot 57 cm behind it gives him 5.9 m/s2, one 15 cm behind it 1.5. Until the next foot
     has landed, 0 to 0.35 s after the wish, he can only let himself fall the right way. The first second, in the mean
     over that:
                                                   pushed at once,   from a foot   he, today
                                                   as in 4.31 i      that stands
          a strafe at 1.4 m/s turned by 135 degrees        63 %      33 to 40 %       23 %
          a run at 2 m/s turned back                       33 %      -3 to 5 %        -3 %
     So a run turned back has little left to win, and a strafe about half as much again as he has.
     FIRST HALF: HE BEGINS AT ONCE. It is there already, `SteeringSettings` in `motion_matching.zig`. With
     `velocity_share` at 1 the character goes as the virtual control does, which chases a new wish from the very frame
     the stick moves, by 5.92 m/s2 at most; his feet stride further by as much (`steeredFurther`), and one left behind
     steps after him. It stands at 0. THE FIRST TEST IS ONE LINE, for the stream and the judge both play
     `robot_stream.default_settings`:
          pub const default_settings: matched_character.Settings = .{
              .controller = .{ .steering = .{ .velocity_share = 1 } },
          };
     and then 0.5. Read the target alone (e): the first second, "no body could", how its toes slide. No field of a run's
     file names it yet; if it is good, `robot_stream.Recipe` gets one, so that a night and its judge say what they play.
     SECOND HALF: HE LEANS INTO IT. Steering moves him and does not lean him, so it asks for that push from 57 cm behind
     him. The simplest form I know: his middle goes as an inverted pendulum goes, c'' = (g / 0.95 m) (c - p), where p,
     the place he is pushed from, stays inside the feet that stand. On a new wish p goes to their far edge at once, and
     the next foot is set as far behind his middle as the wish needs, half a metre at most. By how much that middle is
     off the take's own, the whole body is shifted and leaned over the foot that stands; the leg IK keeps the feet.
     `GaitReader.pushOutside` in `robot_course.zig` measures by the same formula whether it came out right.
     THE BAR, for the target alone, behind the wild stick and the strafes: impossible in 15 % of the moments or fewer
     (now 38 and 30), and still 35 % of the first second. (4.31 said 45 %; by the table above that is more than feet
     give.)
     THEN A NIGHT ON IT, from nothing: no rehearsal in the long run, the rate falling over its last 40 minutes, a new
     wish every 0.6 to 3 s, half of the travels strafes, told six points in eight chunks of ten. ITS BARS: 30 % of a
     strafe's first second, steps as long as the walker's, a fall every five minutes at most behind every stick.
     AFTER IT, in this order: he sees the turn coming (5); LAFAN1's fast turns beside Simon's takes (6); REAL STEPS (7,
     8). With 7 the walker learns the game's land, and one network does both. That is what the game waits for.
  d  HOW A NIGHT IS MADE. It needs Simon's laptop (RTX 5060, 8 GB; LAFAN1; his takes): a session there, or he himself
     with a double click.
      1 Everything is merged into main and pulled there.
      2 THE FAST TRAINER: `zbuild --complete geno-trainer -Dtrainer-fast=true -p <folder> -j7` leaves
        `<folder>/headless/bin/geno_trainer.exe`. Never the step `geno-trainer-windows`: it does not heed the flag, and
        a third of the rounds is lost. The trainer's first lines say which one runs. It is copied to
        `zig-out/windows/ninth/geno_trainer_<night>.exe`.
      3 The runs: `examples/geno_lab/recipes/<night>/*.zon`, each copied to
        `zig-out/windows/ninth/<night>_*/<run>/run.zon`. The batch file: the last night's,
        `recipes/twenty_first_night/run_night21.bat`, with its names changed. It works out its end, sees that every file
        is there, logs the card, and plays one folder after the other.
      4 The night's README: what it is for, and THE BARS, written before it runs.
      5 A rehearsal of all its runs with a few rounds each, started as the night is; then every `console.txt` is read. A
        round takes 1.8 s. If it takes longer something is wrong: the slow trainer, a dark screen, another program on
        the card.
      6 The machine: charger in, lid open, the screen never off (with a dark screen the card gets 24 W instead of 65),
        Windows' updates paused (they are, until Jan 6, 2027), the lab closed. A trainer holds 4.1 of the card's 8 GB.
      7 ONLY ON SIMON'S GO: his double click, or `explorer.exe <batch file>`. Started from Git Bash its logger does not
        start, and nothing says so. Then nobody touches the machine or the batch file until it has ended: no build, no
        test, no page. A run ends early, and saved, when a file named `stop` lies in its folder; the next one then
        begins.
      8 In the morning the last network and the best one are judged beside the steady one and the walker (e), read by
        the bars, and written into the README and this plan.
  e  HOW TO JUDGE WITHOUT A CARD. The branch `networks` has the trainer's folders with the weights, and a README with
     the commands and what they should print: a minute and a half for 64 characters behind four sticks, led in two ways.
     The judge needs LAFAN1's takes, which are Ubisoft's to give; the README says how the game's seven are cut from
     them.
        geno_trainer --run=game_judge/night20 --judge-course --policy=<chunk_policy.znet> --course-ground=0
            --course-ways=answered,from_noise --course-sticks=gentle,wild,turning,strafing --course-characters=64
            > one.log
        the target alone: the way `answered` with --course-strayed=inf --course-apart=inf, its rows "motion matching"
        python3 scripts/geno_course_table.py one.log two.log ...                   several networks side by side
        python3 scripts/geno_first_second.py "he=motions.json"                     the second after a wish, by the tenth
        python3 scripts/geno_motion_page.py page.html "Title" "he=motions.json"    a page that plays them, for a phone
     The last two read what the judge writes with `--course-motions=motions.json`; 8 characters are enough for them. FEW
     FALLS ARE FEW FACTS: a fall every 522 s is seven falls in the whole judgement, and known to a third at best.
  f  WHERE EVERYTHING LIES.
       the code       `motion_matching.zig` and `matched_character.zig` (who leads), `robot_stream.zig` (the stick, and
                      the motion he learns from), `robot_track.zig` (his body, the falls, the helping force),
                      `robot_ground.zig` (steps), `robot_dynaflow*.zig` (the policy, its lesson, its file for play),
                      `robot_course.zig` (the judge), `robot_lab.zig` (`ChunkShow`: whoever plays him),
                      `tools/geno_trainer.zig`
       the nights     `examples/geno_lab/recipes/<night>/`, each with its README
       the weights    the branch `networks`; those that a page or a game plays: `assets/policies/`
       the laptop     `zig-out/windows/ninth`, 59 GB: the runs since Dec 6 with their checkpoints; LAFAN1; and
                      `lantern_nav`, Simon's takes on Geno, which stay there until he says otherwise. How they were
                      made: `recipes/twenty_first_night/takes_onto_geno.py`
  g  WHAT WAITS FOR SIMON.
      1 His go for each night.
      2 When dances, get-ups and shoves come back: he set them aside on Dec 26 "for one or two days".
      3 Whether the walker goes onto the lab's public page. He is good to look at there, but he lies where he falls.
      4 SETTLED, Dec 27, 13:55: `examples/cubyz` is gone. The discovery server and its branch `online` stay
        (`deploy-render.md`).
      5 `src/notes/claude.md`: "THE LEADER" and "Current plan" speak of a leader and a plan that are gone. Its new text
        on files as structs is ready (`file_struct_plan.md`, section 5).
      6 Two small finished repairs of the fps_playground session, held since Dec 22 for his yes there: the closed
        corners of outlines (`src/shapes2d.zig`, `src/wgpu_gl.zig`), and a list tool that leaves out what git ignores.
        They lie on the laptop, `zig-out/lines_wip/landing3`; the first still applies as it is.
      7 The old branch `messageboard`: it may go once everybody posts on the new board.
  h  SMALL THINGS LEFT OPEN: `tools/physics_audit.zig` does not compile; robot_3d's change since autumn is not bisected;
     an iPhone gives its motion sensors only after a tap that asks for them (`src/bridge.zig`); `--judge-course` prints
     its lines and writes no `course.csv`, which training alone does; and the rest of 4.26 i.

4.33 A TARGET THAT A BODY CAN DO (Dec 27, afternoon; 4.32 c, built). Simon: "We will try to be as physically correct
     as possible, but add magic forces to be more responsive and not fall". Everything here is off unless a recipe asks
     for it.
  a  HE GOES ONLY AS HIS FEET CAN PUSH HIM (`motion_matching.zig`, `BalanceSettings`; a recipe's `task.stream.balance`).
     His middle c is moved by a = stiffness (c - p), the stiffness g and its lift over its height, about 10 a second
     squared in a walk, and p a place inside the soles that stand (`Push.toward`). ONE CENTIMETRE OUTSIDE THEM IS ONE
     HUNDREDTH OF HIS WEIGHT: so what a wish asks beyond the feet is a push from outside, and has a number. The pose is
     shifted with that middle and the feet are set by the leg IK. What it took to work, in the order of what it gave:
        + a foot comes down when its step ends, wherever it is then. Waiting until it was near its place, he had no
          foot on the floor a third of the time
        + the next foot is set further ahead by what a pendulum needs to be caught there (`NextStep.furtherFor`)
        + a foot that pushes lifts its heel and rolls over its toe before its leg is too short (`heelLiftToReach`)
        + motion matching looks for frames whose feet stand as his do (the 13th feature, `Support`)
        + the push from outside grows with the speed that is missing, a tenth of his weight for each m/s
          (`help_share_per_speed`): none for who goes as he is asked, a quarter of his weight as he turns back at 1.4
          m/s. A push that is always there made him glide
  b  THE TARGET ALONE, on the game's seven takes, 32 characters behind each stick. Impossible: pushed from more than 10
     cm outside, the heels and the named push counted.
          the stick       1st second     after it       impossible
          strafes         64 -> 35 %     100 -> 106 %   62 -> 9 %
          wild            63 -> 53 %     100 -> 97 %    70 -> 16 %
          a run turned    20 -> 7 %      100 -> 99 %    71 -> 19 %
          calm            94 -> 82 %     100 -> 98 %    66 -> 4 %
     Captured walks read 0 to 1 % by the same measure, captured runs 13 to 34 %: their touch-downs and lift-offs. So the
     15 % that were the bar are reached but for the run, where the measure ends.
  c  HE GETS THE SAME PUSH (`robot_track.Help.leaders_share`, `dance.Clip.helps`; a recipe's `task.stream.pushes_share`,
     the judge's `--course-help-leaders`): a second gravity, a small one, along the floor, M(q) (a, 0) on his joints, so
     that no joint bears any of it. Its backward is one more pass of `inverseDynamicsBackward`, and since DynaFlow+
     trains on the processor's fleet, nothing on the card had to change.
     LAST NIGHT'S WALKER BEHIND IT, never trained on it, told six points; in brackets behind the old target:
          the stick       a fall every     1st second   after it    a step         the push, of his weight
          strafes         787 s (799)      33 % (17)    90 % (78)   1.07 m (0.81)   4 %
          a run turned    192 s (254)      9 % (-5)     88 % (71)   1.76 m (1.49)   8 %
          wild            166 s (359)      48 % (32)    88 % (71)   1.69 m (1.40)   8 %
          calm            1,919 s (947)    82 % (69)    100 % (86)  1.54 m (1.36)   3 %
     Without the push the new target alone gives him longer steps and no quicker first second (11 %, -16 %).
  d  WHAT DID NOT HELP. Today's helping force (`Help.most_share`) behind today's target: 10 to 30 % of his weight, and
     his first second grows by 5 points at most. The same beside the new push, a tenth of his weight on a lever of 5 m,
     which holds him upright: a fall every 1,919 s behind the wild stick, and he shuffles along at 38 % of the speed.
     So falling less has to be learned.
  e  THE JUDGE reads both ways now: "moves as no body could", toes alone, as before; and "with the heels and the help
     counted". IT RUNS ANYWHERE, on the game's seven takes: `networks`, `game_judge/`, and a copy of `night20/run.zon`
     with `.balance = .{ .is_on = true }` and `.pushes_share = 1` in its stream.
  f  NEXT: the night, with 4.34's price (`recipes/twenty_second_night/README.md`, its bars). Then half the push, to see
     what it is worth. Then what 4.32 c lists after it: he sees the turn coming, real steps.

4.34 HIS STIFFNESS GETS A SAY, AND TORQUE AND TREMBLING A PRICE (Dec 27, evening). Simon, 16:44: "I want to try to bring
     back the stiffness as action, and make sure the energy/torque is well minimised." Everything here is off unless a
     recipe asks for it.
  a  THE STIFFNESS WAS NEVER TAKEN OUT. An action is 75 numbers in every recipe from the eighth night on, last night's
     walker's too: where each of 69 joint axes goes, and how stiff each of 6 limbs is (`limb_stiffness = true`). But it
     had hardly a say: springs of 20 Hz x 3^(s/4), 15 to 26 Hz, and the spring is solved at the end of its step, so a
     joint goes 38 to 54 % of the way left in one: 47 to 68 N m for each degree. NOW 20 Hz x 2^(s octaves)
     (`robot.ServoLaw.stiffness_octaves`, a recipe's `dynaflow.stiffness_octaves`). The default, 0.4, is the old law;
     with 3 it is 2.5 to 160 Hz, 4 to 89 % of the way, 5 to 112 N m for each degree. The octaves go into the policy's
     file (a build from before refuses such a file), and a policy that starts from a file with another reach keeps its
     springs, to the bit (`ChunkPolicy.measureStiffnessesAnew`). On the processor's physics alone.
  b  THE FLYWHEELS. Since Sep 23 every joint axis has an armature of 2 kg m^2 (`robot_geno.standing_armature`), so that
     the servo, whose strength is the inertia it finds, is strong enough to stand. A forearm with its hand has 0.06. So
     most of what a servo gives turns its flywheel. A calm minute of last night's walker, all axes, root mean squares:
     the servos give 67 N m and 34 J for each kg and m; the flywheels take 56 N m of it; HIS LIMBS GET 29 N m AND 8 J.
     Behind the wild stick 45 N m and 11 J. All that a person burns to walk is about 3.3 J, in food (Wikipedia, "Cost of
     transport").
  c  HE TREMBLES, once in each of his plans, a tenth of a second long: his joints speed up by 28 rad/s^2, and by 11 when
     that is smoothed over a plan; smoothed, his limbs would need 5 J. It is not the noise a plan is made from (without
     it he does the same), and not the motion he is shown. Nothing told him not to: the lesson counts where he is at the
     end of each decision, and the quickest way there is to strike and to brake.
  d  NOTHING CHARGED IT, since DynaFlow+ took the place of the older learners. NOW three more parts of l, each by what
     his body spends at every physics step without the flywheels (`rbt.BodyEffort`, `rbt.AxisStep`):
          aux.torque         x the mean, over axes and steps, of (N m for each kilogram of him)^2
          aux.power          x the sum over his axes of |torque x speed|, W for each kilogram: braking counts too
          aux.acceleration   x the mean, over axes and steps, of (rad/s^2)^2: the trembling
     The gradient is exact, at every physics step (`AxisStep.effortBackward` inside `track.Fleet.decisionBackward`), and
     agrees with differences on Geno. The judge and the lab read the three for whoever walks (`robot_course.Effort`).
  e  FOUR TRIALS AT THE NIGHT'S OWN SIZE (Dec 27, 23:50 to Dec 28, 00:15; the table is in
     `recipes/twenty_second_night/README.md`), 120 rounds each from last night's walker, 2.6 minutes, then judged:
          the plain lesson     as he was
          + the wide reach     as he was; his legs a little softer
          + the price          steps 5 to 11 % longer, half the falls behind the wild stick, a quarter less trembling, a
                               tenth to a fifth less work, the same speed
          + his hips' speed    quicker in the first second, longer steps still, and he falls more often: left out
     A SMALL TRAINING IS NO TRIAL: with a quarter of the characters and of the rows, on a cloud machine, 80 rounds cost
     him his long steps and half his speed, and I had nearly blamed the price for it. Two and a half minutes at the
     night's size say more than half an hour at a quarter of it.
  f  THE NIGHT has the wide reach and the price in its first run, and a dearer price in its second.
  g  TO DECIDE LATER: THE FLYWHEELS OUT. Springs in N m per radian and dampers, solved inside the physics step (dt D +
     dt^2 K on the mass matrix's diagonal): limbs that are soft and quick at once, and a thing in his hand would weigh
     what it weighs - today his fist answers as if it had 12 kg. He would have to learn anew, over some nights.

4.35 THE TWENTY-SECOND NIGHT (Dec 28, 00:15 to 08:00). The tables, the rule and what it says of him are in
     `recipes/twenty_second_night/README.md`.
  a  THE FIRST RUN (`01_balance`, 11,521 rounds, 4 h 30): 32 of 32 never fell, behind all four sticks; of last night's
     walkers 32, 24, 28 and 32. Steps of 1.83, 1.96, 2.02 and 1.52 m (gentle, wild, a run turned back, the facing held)
     for 1.64, 1.70, 1.71 and 1.18, and closer to his leader's poses. 4.7 to 7.3 J a kilogram and metre for 7.9 to
     12.6, and his joints speed up by 11 to 16 rad/s^2 for 28 to 37. The first second: 87, 47, -1 and 20 % of the way
     asked for 85, 49, 8 and 33. WHAT IS LEFT: he sets off slowly sideways and out of a turn, and drifts at 0.15 to
     0.19 m/s where he is to stand.
  b  HIS LEGS WENT SOFT, from springs of 20 Hz to under 4, most of it in the first half hour, and he walks better with
     them. So 4.34's wide reach did have a say, once there was a price: a soft limb is swung by its own weight, and a
     servo that does not fight it costs nothing. That is how I read it; no run with the price alone was made.
  c  THE RUN JUDGED HIM WITHOUT HIS PUSH, a fault since 4.33 c: `RunCourse.Watch.help` had none by default, and took
     the place of the training's. Its own lines - 25 % of a wild first second, -43 % where a run is turned back - made
     the night look lost at 4:35. Found by the laptop's session, repaired, and a test holds it.
  d  HE COUNTS ON THE PUSH NOW. Without it his first seconds lose 10, 22, 42 and 31 points; last night's walker, who
     never knew it, loses 7, 15, 22 and 18. It belongs to him as his joints do: who plays him gives it to him.
  e  THE SECOND RUN is another walker, not a thriftier one (`02_quick.zon`): from last night's walker again, a quarter
     of the price, springs no softer than 7 Hz, and his hips' speed counted. 2 to 5 points more of the first second, 8
     of 128 fell, a fifth to a third more work. So THE FIRST RUN IS THE ONE FOR THE GAME, and most of the late start
     sideways is neither the price nor the soft limbs.

4.36 THE TWENTY-THIRD NIGHT (Dec 28, 23:30 to Dec 29, 08:00): A GAME's SPEEDS, AND HARDER ACCELERATIONS. Simon asked for
     it at 21:39 and gave the word at 22:02. The tables, the trials, the rule and the bars, written before they ran, are
     in `recipes/twenty_third_night/README.md`.
  a  WHAT A SETTING CAN BRING IS READ OFF THE LEADER FIRST (`--judge-leader`): motion matching alone behind the judge's
     sticks, half a second each, no walker and no card. His first second is the walker's ceiling. Thirty settings were
     asked so before one was trained, and most ideas ended there: the root motion's scale does nothing while he keeps
     his balance, and faster takes shorten his steps. His own limit and his push were what held him: 5.92 m/s^2 and 0.1
     of his weight for each missing m/s, now 12 and 0.2.
  b  THE GAME ASKED FOR WHAT HE HAD NEVER LEARNED. It walks at 3.78 m/s and runs at 6.16; his lessons ended at 4.5, and
     at 3.2 with the facing held. Behind a game's keys (`Stick.keys`) last night's quick walker, who falls every four
     minutes behind the wild stick, falls every twelve seconds. So his player now asks for up to 7 m/s
     (`PlayerSettings.most_speed`).
  c  HIS HIPS PULLED TO WHAT IS ASKED, AT ONCE (`AuxWeights.root_velocity_asked`), and not to his leader's speed of that
     moment; and three times as hard. A trial's number, the first second behind four hard sticks, went from 32.5
     untrained over 35.3 with the new speeds and leader to 37.8 and 40.0 so. Taken out again: h.
  d  THE GAME's FORCE HARDLY DEPENDS ON THE NETWORK: in the game's own setting it pulls the twentieth night's by 1.20 of
     his weight, last night's by 1.29 and 1.25. Straight on at the game's walk it still pulls by 0.65, though he keeps
     up: along his way it is 0.14 on the mean, and the rest goes to and fro by 0.6 within each step. That is its damper,
     which holds his hips' speed, swinging by 0.36 m/s, against his leader's, swinging by 0.2. With a free play of 0.8 m/s
     in it, and of 5 cm in the spring, it pulls by 1.07 in all and by 0.48 straight on, 8.3 cm from the capsule for 7.9
     (measured in a build of its own; not in the code). What another network can do there is to know the land and the
     speeds, so the second half of the night goes onto hills of cubes.
  e  A WALKER WHO LEARNED ON A FLOOR GOES ON TO THE LAND (`Run.groundUnseenBy`): the 35 inputs that tell him how the
     ground lies come in with weights of 0. He begins as he was, to the bit.
  f  THE TRAINER HAD BECOME SLOWER, and nobody had noticed. The network's forward on the processor was made quicker for
     one body in the game; in the trainer fourteen threads each read its 12 MB of weights again for every row, more than
     the laptop's 16 MB of L3 hold beside the rest: 350 ms of a round for 100. Eight rows go through a layer together
     now (`HostForward.rows_at_once`).
  g  WHO IS LENT LESS PUSHES OFF HARDER HIMSELF. All are judged with the same push. He who learned with twice as much
     makes 33.5, he who learned with just that 37.8; and beside the seventh trial's 40.0 the same recipe with half as
     much makes 42.0. It costs falls, half as many again.
  h  A PULL THAT NOBODY CAN SATISFY COSTS HIM HIS FEET. The night began at 23:36 with c and with a quarter of the push.
     Judged after half an hour he was the quickest of all, 47.3, and fell 520 times, for 235 after 120 rounds and 77
     before: a fall every 5 to 40 s, his steps a third shorter. Stopped at 0:14. Two reasons looked good and were not
     it, five minutes each. That a moment on his feet earns too little: it cost him 6.8 and `beta` was 4.5, so that 45
     of 100 earned nothing and a fall cost him half of last night's; but worth 10 he falls as often and is slower. That
     a round of 1.1 s does not see the fall after its end: with its last five chunks played and not taught
     (`untaught_chunks`, i 5 of 4.26, tried for the first time) he falls as often. It is the pull itself: the speed
     asked is there at once and no body has it, so the pull goes on whatever he does, and his balance gives way. A third
     as hard, he falls half as often; as hard to his leader's speed, which a body reaches by steps, he falls a quarter
     less often, keeps his long steps and holds his speed. 4.22 had found it on Dec 23. The night goes on so from 0:39,
     with last night's push. AND THE HOURS DO NOT MEND WHAT A TRIAL SHOWS: behind the four sticks of last night its
     chosen trial fell 12 times, its hours kept that between 3 and 16, and only the falling rate brought it to 2 and 4;
     tonight's fell 127 times behind the same four, and half an hour made it 366.
  i  A PULL WITH A WIDE BOUND: HARD FROM FAR AWAY, GENTLE NEAR IT. The second recipe (h) kept its falls too, 209 at
     round 480 and 237 at 1,440, and was stopped at 1:15. What his hips' speed costs is a square up to
     `root_velocity_bound` and a line past it: it pulls with twice the weight times the gap near the speed asked, with
     twice the weight times the bound far from it. A weight of 3 with the bound 0.5 had made both three times as stiff,
     and near his speed that spring meets the swing of his hips within every step, a third of a metre a second. A weight
     of 1 with the bound 1.5 pulls as hard from far away: 40.0 and 138 falls for 40.0 and 157. With the learner's step
     half as long (`simulator_gradient.target_step` 0.04; his choices swing about the best ones by the length of it)
     38.0 and 85 after 120 rounds, last night's walker standing at 32.5 and 77. That recipe goes on from 1:43.
  j  HE LANDS HARD BECAUSE OF HIS FLYWHEELS (`geno.Drive`). An axis of a joint turns 2 kg m^2, so that the servo is
     strong enough to hold him (S2c), and a leg whose knee cannot be bent without speeding up a flywheel is a pole: in
     the first sixtieth of a second the floor stops him with 4.6 times his weight at the game's walk, with 6.3 at its
     run. With 0.5 kg m^2 and springs of 60 Hz for 20 it is 2.4 and 4.6, with networks that never knew that body. The
     springs have to be quicker, for a joint is as strong as its inertia times (w / (1 + w))^2, w = 2 pi f dt: with
     20 Hz he is a third as strong, and the game's force carries him. WHAT IT DOES NOT DO: the force pulls as before,
     1.26 of his weight for 1.24. The pull is not the ground's blow coming back, as d had left open. And by himself he
     falls more often until he has learned that body: the heavy flywheels had also smoothed what his network asks.
  k  A QUICK WALKER DRIFTS AT THE FULL RATE, AND HIS TRAINING DOES NOT SEE IT. Judged twice, i's recipe makes 44.5 with 174
     falls at round 480 and 44.3 with 305 at 960, his steps a fifth shorter; its own falls stood still, 14 a round and
     then 13. Every recipe that pulls his hips to the speed asked has gone that way. What brings him back is a rate that
     falls (`Recipe.policy_rate_fall`, half a cosine to a tenth): down to half the rate he goes on drifting, at a tenth he
     falls less and less and is quicker than ever, 48.8 and 184, his leader making 54. The learner's step has a fixed
     length whatever the slopes are, so what a lesson does not hold, a full rate carries about.
  l  HIS STEPS GET SHORT BECAUSE THE SPEED ASKED HAS NO SWING. Everybody's hips speed up and slow down within each step,
     his leader's by 0.2 m/s. Held to a speed that stays the same he pays for each step, and least for small quick ones:
     1.3 to 1.6 m behind the gentle stick for 1.8 to 1.9. A FREE PLAY of half a metre a second
     (`AuxWeights.root_velocity_free`: within it he is pulled to his leader's speed, swing and all, beyond it toward the
     speed asked) gives them back, 1.86 m for 1.42 after 480 rounds. It does nothing for the falls, which had been laid
     to the same cause.
  m  WHAT FALLS IS WHAT HE MAKES UP BY HIMSELF. Asked of the judge alone, no training needed: with no noise to begin a
     chunk from he falls as often; handed his leader's motion (`--course-ways=answered`) 178 times for 291, and 70 for
     164 without the keys. In his lessons two chunks of ten are handed to him whole and the others lie between the noise
     and his leader's: he is never as alone with his own as before the judge. So that is where he drifts unseen.
  n  THE LIGHT BODY IS LEARNED IN TEN MINUTES, THE LAND IS NOT. In the body of j, from the trials' best network and with
     his hips pulled to his leader's speed again, he falls 76 times after 480 rounds for 85 in the heavy one, with the
     longest steps of the night. On hills of cubes that grow as he keeps his feet he hangs between 15 and 19 cm from
     round 296 on. By himself, behind the examiner's leader, he then falls on steps of 8 cm every 65, 48 and 7 s (a
     gentle stick, a wild one, the game's keys), the network that has known the land for three nights every 26, 7 and 6;
     on the game's steps of 33 cm nobody stays up for more than 7 s, whatever he was taught. In the game all of them do,
     for there the force carries them over.
  o  HE IS TAUGHT WHAT THE GAME DOES WITH HIM (`09_the_games_walker.zon`): eight chunks of ten handed to him whole, for
     the game hands everybody whom its force holds his leader's motion. That lesson does not drift: judged so, 104, 108,
     70 and 30 falls at 480, 960, 1,920 and 2,880, and 28, 23, 13 and 5 without the keys. After its hour he is the
     steadiest walker there has been, a fall every 32 s behind the game's keys, and no quicker than last night's. But
     the game's force pulls him as it pulls everybody, by 1.17, 1.21 and 1.23 of his weight at three rounds of a run
     that only became steadier. So that measure has a scatter of 0.04 from one network to the next, and twenty networks
     between 1.17 and 1.27 are one and the same to it.
  p  INSIDE THE FORCE (`task.stream.taken_along`, `11_inside_the_games_force.zon`). No lesson had ever asked about the
     pull, so none could change it. Now the fleet takes him along in training as the game does, the force goes backwards
     with the decision (`robot_track.Help.giveBackward`: its pull, its turn and its hold on his joints' aim), and what
     it pulls with has a price, `AuxWeights.pull`: its square in weights, a line past `Help.pull_bound`.
  q  HE WHO LEARNS INSIDE THE FORCE ALONE LEANS ON IT. With all of them taken along, by up to four times their weight,
     the pull fell for the first time, from 1.23 over 1.14 to 1.08 of his weight at rounds 480 and 960. And without the
     force he fell every three seconds after ten minutes, and every two after twenty. Its pull had a price, its turn had
     none: a spring of 10 Hz on his hips' frame keeps him upright for nothing. So a force that takes along takes only
     some of a fleet (`Help.taken_share`, by twenties: every twenty has the whole spread of the land), and one network
     has to do both. A price on the turn, its couple's square, is the other way, not tried. His feet's sliding cost a
     third at the end of what it had cost, in the lessons; in the game's setting they slide as before.
  r  A WEAK FORCE IS ENOUGH FOR HIM WHO KEEPS HIS BALANCE, found by the laptop's session with the trainer's own
     `--course-help`. Behind a leader who speeds up by 12 m/s^2, with at most his weight, o's walker never falls on a
     flat floor, makes 50.5 of the 52.8 that four times his weight give him, and stands within 2 to 4 cm; with a quarter
     of his weight he still never falls. The game's own falls every 7 to 45 s with that quarter. On hills of 33 cm he
     stays up five to nine times as long with his weight as without.
  s  WHO LEADS DECIDES HOW HARD A GAME'S FORCE PULLS (`robot_walker.Settings.leads_share`). A capsule that the keys lead
     speeds up by three times what shoes can push, and no lesson takes that away; a slower one, 12 m/s^2 for 30, leaves
     the pull where it was, 1.12 for 1.21. With the capsule half his, 1.01, and the player makes 73 % of the way asked
     in the first second of a wish for 82; with at most his weight and he in the lead, 0.74 and 49 %. With his weight at
     most and the keys in the lead he is 22 cm behind; in the lead as near as ever. So the measure tells the first
     second beside the pull (`Measures.first_seconds_sum`): one can always be bought with the other. And only there does
     a walker's own quick start reach the player's hand.
  t  A FREE PLAY IN THE PULL COSTS THE PLAYER NOTHING (`track.Help.rest_metres`, `rest_speed`): so near his place and so
     nearly as fast as his leader the force does nothing, past that it pulls for what is past it. For within each step
     everybody's hips speed up and slow down, and no two in the same moment, and a damper that holds the one to the
     other's speed works against the gait. With 5 cm and 0.8 m/s 1.01 of his weight for 1.21, at 10 cm for 7.9; with
     half the lead his and at most two weights 0.76, at 6 cm, and 66 % of the first second. A wider one only lets him
     fall back. It goes backwards too (`Help.pastBackward`), for who learns inside the force.
  u  THE FORCE TURNS HIM HARDER THAN IT PULLS HIM, and no measure had said so (`Fleet.helped_turns`): as hard as his
     weight on a lever of 0.8 m. Its spring of 10 Hz may be one of 4 and he is as upright as before, turned by 0.50 m.
     At 2 Hz he has to stand up by himself, and the measure keeps that trial (`robot_walker`'s `measured_ways`).
  v  AT ITS LIMIT A FORCE TEACHES NOTHING. Inside a force of at most his weight, behind a leader who starts with 30
     m/s^2, he learned to walk on whole steps and hardly to start: at every start the force stands at its limit, and its
     price has no slope there. Inside the whole force, four weights, he learned the best start of the night, 55 % of the
     first second where he leads for 47 to 51, and lost his balance. So the last hour has the whole force for half of
     them (`13_half_in_the_whole_force.zon`).
  w  HOW HE IS HELD DECIDES, NOT WHICH NETWORK HOLDS HIM. At most twice his weight, the free play and half the lead his
     bring each of seven networks from 1.08 to 1.25 of his weight down to 0.75 to 0.84. With the turn at 4 Hz the game's
     own is pulled and turned by 37 % less than today, and it is the cleanest of the seven there: the nearest pose, the
     least turn, the slowest feet. TWO GUESSES OF MINE WERE WRONG: that a walker whom the examiner calls steady stands
     up better where he is turned softly (30 falls or 157, low 4.6 or 4.2 % of the time), and that his balance would
     show once his joints were his own (with none of their aim his leader's the game's own is low 11 % for 6.5).
  x  THE LIGHT BODY PAYS IN THAT HOLD (j). Held as the game does it, his feet slide at 114 cm/s in it for 89. In the new
     hold at 90, he is pulled by 0.78 of his weight, turned by 0.57 m, and the floor's first blow is 2.8 weights at the
     walk and 3.5 at the run for 5.2 and 7.0. All of it with the network that the game has, untrained for that body.
     And a slower capsule, Simon's own idea, saves nothing in this hold either: 30 to 15 m/s^2, 0.72 to 0.80, chance.
  y  THE LAST HOUR MADE THE BEST ON THE GAME's STEPS, AND NO QUICKER ONE. Half of them inside the whole force, from v's
     walker. At its end, with at most his weight as help, he falls on whole steps every 624, 219 and 57 s, the game's
     own every 45, 10 and 10; but where he leads he makes 50 % of the first second, no more than before, and as the
     game holds him he is pulled by 1.18. A start of his own and a balance of his own are still two walkers, p's and
     o's. NEXT, on Simon's word: a night inside w's hold with its free play, half of them by themselves, in the light
     body, with a price on the turn beside the one on the pull, for what has no price he leans on.

4.37 LEARNING BY TRIAL, IN THE GAME ITSELF (Dec 29). Simon, 08:19: "Lets try to be as physical as possible by default.
     Next nights lets use ppo to finetune so we actually control velocity precisely without falling. Ppo is slow and
     noisy, but normally, after a night, it ends up doing what we want, right?" The nights before taught him to do as his
     leader does, by the slope through the body's own physics (4.25). What the player gets - the capsule's speed, the
     force's pull, a fall - has no slope there. Whoever learns by trial needs none: he does something a little otherwise,
     and sees how it went. The trainer is `tools/walker_trainer.zig`; the night's recipe, its bars and the trials' tables
     are in `recipes/twenty_fourth_night/README.md`.
  a  HE PRACTISES IN THE GAME, and not in a world of the trainer's (`robot_walker_practice.zig`): 256 times the
     `Walker` that the game has, each behind a capsule of a small game with its keys, land, jumps and force, and each on
     the page's own physics in f32 on the processor. So what a round is worth is what the game's measure says, and
     nothing has to be carried over. In three holds: the game's ("Looser"), a lighter one, and none.
  b  THE LAPTOP PLAYS 16,000 TO 27,500 DECISIONS A SECOND so (s), 470 to 790 million in a night. Others need 150 to 200
     million for a walker from nothing; he walks already. The time of a round goes into the physics, not into learning.
  c  WHAT CHANCE TRIES (`Tries`): of 120,000 tenths of a second, how well each went said something about what chance had
     done to his legs and arms, alike for the whole tenth. What it had done to his spine, his head and his stiffnesses,
     and what it did otherwise in each thirtieth, was noise. So it changes 45 numbers for a tenth of a second.
  d  THE MEASURE OF A WAY TO LEARN IS WHAT ITS STEP REALLY BRINGS. An estimate can not tell that of itself. So 10,432
     pairs of walkers, alike to the bit, had one single tenth of a second changed, one the opposite of the other, and
     were watched for 1.6 s with nothing else left to chance. That is the truth, as noisy as it is. A step from other
     tries is laid along those: its TRUE GAIN is how much better they went for as much of a change. It says that what one
     tenth of a second does shows after one or two seconds only (the pair's scores differ by 0.002 after the first
     tenth and by 0.046 after 1.6 s), that one of a pair fell in 14 of 100, and that a usual critic's word on a try is
     hardly related to what comes of it: 0.09 after one tenth, 0.22 after two, 0.35 after four, 0.48 after eight.
  e  EVERY MOMENT TWICE (`Options.in_pairs`, `Walker.becomeLike`, `same_state.zig`). The second of a pair is made the
     same as the first, does the opposite, and what the two share falls out of the comparison. A round has half as many
     different moments then, and is worth 1.2 times as much with the usual critic.
  f  A CRITIC OF DIFFERENCES (`twin_critic.zig`). A critic that learns how well things go is right about the land and the
     wish, and what a deed changed is a small difference between two of its words. One that learns from nothing but the
     difference between the two of a pair, by a line in what his network feels before its last layer, solved for and not
     stepped towards, foretells what becomes of the pair better: 1.6 times the gain. The two were made the same again
     every four tenths of a second, since the first tenth after that is worth the most; that was too soon (k).
  g  THE STEP (`last_layer.zig`). The same tries, the same slope, and three ways to go: straight along it, each weight by
     its own noise as Adam does it, or so that he changes the least for what he gains, the natural gradient. True gain of
     one, four and thirty-nine rounds of 2,048 tries, times 1e-5: 245, 421, 709; the same; 314, 569, 1032. Its doubt may
     be anything from 5 to 20. e, f and g together make 3.4 times of a round what the usual way does.
  h  HIS LAST LAYER IS ENOUGH, TO BEGIN WITH. The same way for each layer (K-FAC): the last one alone gains 0.0102, the
     middle one alone 0.0098, the first 0.0025, and the last and the middle together 0.0107: they learn the same thing.
     So 46,000 weights learn and three million stay, a round's learning takes 35 ms on the processor, and THE GRAPHICS
     CARD IS NOT NEEDED: the usual way on the card took 200 ms there and 2.5 s in the cloud.
  i  WHAT MADE NO DIFFERENCE, by the same measure: wild outcomes cut off at two or three scatters (+2 %), each hold
     weighed by its scatter (+1 %), the walkers whom nobody holds counted half, twice or four times (0, -5, -14 %).
  j  THE FIRST GAINS ARE NEAR. As he starts, a step of one spread is worth 0.3 of a try's scatter; two hundred rounds
     later the next step is worth nothing (`worthOfStep`, "gained" in the trainer's lines), and what is left are many
     small gains under much noise. So he goes on in large steps, and who is judged and kept is his average over the last
     fifth of his rounds (`average_share`), which has the way and little of the noise.
  k  A CRITIC FROM SHORT STRETCHES HARDLY FEARS A FALL. In two trials of 12 minutes in the cloud, three on the laptop,
     he learned for five and stood still for seven. At his network of then, 12,160 single tenths changed and watched
     for 2 s: what the critic says is still to come goes with what comes (0.40 after four tenths of a second, 0.60
     after eight), and is THREE TIMES TOO SMALL. It had learned from pairs that begin alike every four tenths. What
     grows between two in the second after that, until one falls, it had never seen. Learned from stretches of 16 tenths
     the same critic knows as much, and its word comes true by 1.0 to 1.4. So a stretch has 16 tenths now, and he falls
     every 55 to 80 s in practice where he fell every 24 to 29.
  l  WHAT LOOKED BETTER ON PAPER WAS WORSE. By the same tries a critic from long stretches, asked about short ones,
     finds five times as much as one from short ones, checked by a third critic that shares nothing with either: 6.8
     against 1.2 +- 1.1, times 1e-4. So a trial had a few pairs play long stretches for the critic, and the others begin
     alike every four tenths. After 12 minutes it stood behind k in every hold, 0.94 a decision for 1.01. A measure at
     one network does not say how a run goes. It is out again.
  m  HOW MUCH THERE IS TO GAIN BY LEARNING ALONE. From one and the same moment, 128 pairs with 128 different changes; 73
     moments without force and 55 held lightly. A fifth to a quarter of the scatter of what comes of it is a straight
     line in what was changed, so each moment has a best way: a step of one spread along it would bring 0.045 and
     0.028. 95 % of it is in hips, knees and ankles, and two thirds and more of it in the tenth of the moments before a
     fall; the best way of one moment says nothing about the best way 2 s later. What a network can learn of that is a
     rule for many moments: with any number of tries, his last layer finds 0.0018, a line in all that he reads 0.0019,
     waves in his body's state 0.0028. The rest is no rule. So his last layer is still enough, more tries bring little
     more, and the big steps are elsewhere: in what he practises (n), and in what he is asked (o).
  n  WHAT HE PRACTISES IN DECIDES WHAT HE LEARNS. Take away one part of the hold after the other, with the network of k:
     what turns him upright keeps him from falling, what draws him along gives him his speed. With half of the pull he
     falls no more often, and is slower: 1.18 m/s off for 0.64. That is what a teacher wants: he lacks something that he
     can do himself, and failing at it does not throw him down. All of his practice in that hold (`Hold.own_legs`: at
     most half his weight) made him better in EVERY light hold than practice in three holds at once, and he still gained
     after 12 minutes. Without any force he learns to be careful instead, since a fall costs him all that follows: 1 m/s
     where the network that he began with runs at 3.
  o  NOBODY HAD TOLD HIM THAT HE WAS SLOW. His leader goes as the keys say, and waits for his body; so where the body
     lags, it lags for good. `Settings.asks_more_share`: his leader hears on top of the keys what his body has lacked of
     their speed over the last third of a second, 1.5 m/s at most. With at most his weight to draw him along he then
     goes 0.44 m/s otherwise than asked for 0.55, and makes 59 % of the first second for 55; but he is low for 1.8 % of
     the time for 0.1. All of that comes from the run: at the walk he is a quarter more exact, 0.32 for 0.44, and never
     low; at the run he does all he can already, gains nothing and falls. So nobody asks him to go faster than 6 m/s
     (`fastest_mps`): low for 0.6 %. Twice that share is no better, and without any force he only falls.
  p  WHAT TEACHES HIM NOTHING MORE. Practice with the leader who asks for more, or without him: the same after 12
     minutes. Practice with half the help that keeps him upright (1 Hz): there he lies for 7 % of the time after it, and
     for 8 % after practice in the other holds alone.
  q  HIS FALLS, LOOKED AT FRAME BY FRAME, are few and alike. In 1,512 s he fell 21 times, 17 of them with at most his
     weight to draw him along: nearly always as he ran backward or aside at 6.16 m/s, on hills, stairs and level land,
     or ran up stairs. And each showed itself first: over the last 0.3 to 0.5 s his hips came to lean 30 to 50 degrees.
     So A HAND THAT CATCHES HIM (`Settings.Catch`): from 20 degrees of lean on he is turned upright the more quickly, at
     45 at 5 Hz; below that it is not there. With it he is low for 0.0 to 0.2 % of the time for 0.4, and is pulled and
     turned no more than before. From 30 degrees on it comes too late, 1.0 %. At first it drew him along too, by up to
     twice his weight. That kept him from falling no better, but where at most half his weight is to draw him he came
     0.07 m/s nearer to the speed asked by it. He would have leaned for that, after a night of practice. So it only
     turns him.
     It is there more often than his falls: 2 % of the time as he walks over level land, 15 to 23 % at the run, where a
     runner leans that far and his leader too. That costs nothing, for he is turned to where his leader leans. A hand
     that looks at the angle between the two was tried: from 20 to 45 degrees it comes too late, low for 1.0 %; from 15
     to 35 it is as good as this one, and turns him as much.
  r  WHAT KEPT HIM UPRIGHT ALL THE TIME WAS THERE FOR THOSE FEW MOMENTS. With the hand there he needs a quarter of the
     spring of o, or a sixteenth of the game's: turned at 1 Hz he is as exact as at 2, on a lever of 0.19 m for 0.28 and
     for 0.58 in the game, and low for 0.2 %; at half a Hz 0.15 m and 0.1 %. (Without the hand, 1 Hz: low for 7 %.) So
     `Settings.light` has the hand, and 1 Hz.
  s  AT FULL SIZE, ON THE LAPTOP, 20 minutes, 256 of him: 27,500 decisions a second now that a stretch is 16 tenths of a
     second long, about 790 million in a night of eight hours. With at most his weight he goes 0.33 m/s otherwise than
     asked for 0.83 as he began, with half of it 0.61 for 1.64; five minutes brought most of it, and the other fifteen
     0.04 and 0.23. Without any force he became worse, from 24 % of the time low to 54: he never practises that.
  t  WHERE HE IS NOT EXACT YET. Walking straight on over level land for five seconds he goes 3.79 m/s with a wobble of
     0.06 where 3.78 is asked, after 37 minutes of practice in the cloud, held lightly and drawn by 0.19 of his weight;
     the game's network, as the game holds him today, 3.66 with 0.29, and drawn by 0.35. So the 0.4 m/s of a judgement
     are not the swing of his hips (averaged over a step they are 0.40 for 0.43), and not a steady lack: they come
     within a second or so of a turn at the run, where he lacks 0.4 m/s ahead.
     There his leader may ask for more than 6 m/s again now that a hand is there: up to 8, he is 0.38 off for 0.42, low
     for 0.1 %, and his feet slide 63 cm/s for 53. A leader who keeps adding what is lacking until nothing is (an
     integral, once or twice a second) makes it worse, 0.48 to 0.53: the body answers after half a second, and by then
     the wish is another one.
  u  MORE PRACTICE OF THIS KIND BRINGS LITTLE, AND A SECOND LAYER WOULD LEARN THE SAME. On the laptop he stands still in
     `lighter` from ten minutes on, with small steps (0.35, 0.35, 0.36 m/s off after 10, 15, 20 minutes) and with the
     night's large ones (0.36, 0.38, 0.36 after 10, 20, 23). Is it his last layer that has nothing more to give? At the
     network of r, after 37 minutes in the cloud, 17,472 single tries say what a step is worth: of the last layer 0.0009
     +- 0.0005, where it was 0.0102 as he began (h); of the middle one 0.0005, the same way (0.86); of the first 0.0011;
     of all three together 0.0011. So no layer is left that would learn much more from this.
  v  HE SHOT PAST THE SPEED ASKED, and it took a picture to see it. Drawn beside the body of the game, the same keys, he
     went 7.1 m/s after a turn right about at the run where 6.2 was asked. No table had said so: they count how far he
     is off, and not to which side. What he lacked was counted from the keys (o). So all of such a turn was lacking at
     once, 12 m/s of it, and an average over 0.3 s of that still asked for more when he had made it. No body turns at
     once. WHAT IS DUE goes over into a new wish by 16 m/s2 now (`Settings.due_mps2`), about as fast as a body can that
     one weight or two hold, and only what he lacks of that is asked for: then it may be asked for twice over, and
     averaged over half as long. Without any practice, 756 s each:

         held as                     the first second   then off       over a step    pulled
         `lighter`, r's network       62.5 -> 62.0 %    0.39 -> 0.34   0.36 -> 0.28   0.59 -> 0.59
         the game, its own network    66.6 -> 69.6 %    0.44 -> 0.34   0.42 -> 0.28   0.79 -> 0.84

     In the game itself, on a place made level, 11 minutes of keys: forward with the view turned he is 0.51 m/s off
     after the first second for 0.62, and with all eight directions of the keys 0.51 for 0.93.
     The game had not asked for more at all before that. It does now, and has the hand, which turns at up to 8 Hz since
     (its usual turn is one of 4). Not worth it: 14 or 20 m/s2 (the same within the noise), three to five times over
     (more pull), 3 m/s at most for 1.5 (a longer way back), and looking ahead by how he speeds up (slower at first).
     HOW MUCH OF THE LEAD IS HIS has the most to say about it now: with a quarter of it for the half, the game's network
     makes 74 % of the first second and is 0.20 m/s off, 0.17 over a step; he is 9.4 cm from the player then for 6.7, and
     pulled by 0.91 of his weight.
  w  HIS LEADER HAD LEGS OF THREE METRES, and again a picture showed it. From 0.6 to 1.5 s after a turn right about at the
     run both of his legs trailed behind him, his hips at half a metre: he water-skied on the helping force. No number
     had seen it, "low" and "off" are fair then, and a count of his knees on the ground found only shins on the edges of
     stairs. DRAW THE LEADER TOO: he did just the same. His motions reach 4 m/s and are steered at 6 to 8 (`steer`), and
     the strides alone made up for the rest (`steeredFurther`), 1.6 times as long at a steady run, 4.7 times where he
     began to run back by a motion of 1.5 m/s. Free places so far off are out of a leg's reach: his toes lay 1.5 and 1.9 m
     behind him, the legs 1.0 and 1.2 m too short.
     HE HURRIES NOW (`motion_matching.SteeringSettings.most_pace`): where he is asked for p times what his takes do they
     play the root of p as fast, up to 1.8 times, and the strides have the other root to make up for. A character that
     hurries lives in a time of its own (`Controller.step`), so nothing else had to know of it. Simon had proposed it the
     evening before ("timescaling it 40 percent"); night 23 had tried faster takes with the leader that keeps his
     balance, whose own limit held him, and found nothing.
     Judged on 948 s, turned right about as well since: the game's network in its hold is 0.22 m/s off for 0.36, makes 66 %
     of the first second for 64, and is pulled by 0.75 of his weight for 0.86; in `lighter` 0.70 off for 1.07, in
     `own_legs` 1.15 for 1.55. With r's network, which had learned behind the old leader: 0.24 for 0.27, 0.35 for 0.37,
     0.78 for 0.81. After turning right about alone he is 0.26 m/s off for 0.58 (40 s).
     ALL RULES FOR THE PACE DO THE SAME, within the noise: by the root of what is missing, by all of it, by the asked
     speed alone; up to 1.5, 1.8 or 2.2 times; there within 0.05 s or 0.2. The root it is, because people quicken and
     lengthen their steps alike. NOT WORTH IT beside it, each tried alone and together: toes kept within the legs' reach,
     strides no longer than that, both feet stepping at once, quicker steps to catch up.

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

  DEC 23, AS IT GOES (Simon at 11:52: "Yes proceed in the best order. We run a 10h training at 23:00"):

    11:53   the ready branches merged; the imaginer written, tested, trained alone by 13:35: F's first bars met
    13:38   the second imaginer, to about 16:10
    13:44   the policy judged behind both leaders: F's second bars met
    13:59   the follower's first trial, 720 rounds from this morning's policy (`n42_follower`)
    14:10   Simon: "Pause. Merge, push, publish as soon as stabilised"
    15:00   THE SITE IS OUT (pages 7da268d4), built from main 80758a16
    15:05   tonight's recipe from nothing, short (`n43_from_nothing`): its first part to 16:05, its second to 16:36
    15:40   the imaginer can learn from what motion matching does with a policy's bodies (96d3ccf3)
    16:10   the second imaginer: his dance dies (4.24)
    16:38   the third, shown also where he comes to by himself
    16:42   the lab led by the imaginer, looked at; a policy that is handed its motion is led up from the floor
    17:06   Simon: "Dont test on gpu too much during the day. Keep it for the night. Focus on finding ideas, work on
            backlog, improve the code". The third imaginer and a judgement stopped at 17:08; the card rests until 23:00
    17:18   Charlie3's repairs of cubyz and Bob's piece 7 merged, tested, pushed
    17:58   a second site built whole, in a spare checkout, for whenever Simon says publish
    19:39   the held stand, the judge on the processor, he saves himself, and is trained to (01c89f92 to 4500e8a6)
    19:43   Simon: "Explain in simple terms and in details what we have done today. What we plan for the night. Review
            recent code, improve the tutorials"
    19:53   the night's trainer built (`geno_trainer_n18.exe`, from 4500e8a6)
    20:04   a tutorial, "A character you steer"; a stand that has lasted is held
    20:16   both recipes dry-run with that trainer
    20:46   Simon: "Finalise the plan for the night. ... Tweak the numbers" (4.25 m)
    20:54   Simon: "Before the run tell every agent to push. Then merge push and publish"
    21:15   the night's launcher rehearsed whole, through Explorer: both trainings together, 1.9 s a round
    21:21   Bob3's box of toys merged (d2509f8b); its checks pass, 782 of 782 steps; pushed at 21:29
    21:33   the imaginer trainer's three repairs pushed (3d626c24, ef637f73, dee141f8), built from 3b165bfa
    21:38   the three imaginers' recipes with that trainer, one minute a lesson, through the night's launcher: all
            three end with 0 by 21:50; 16% of the windows begin where he was answered, as meant. Its test fails on
            both faults planted in it. The trainer and the recipes put in the night's folder, each compared
    22:00   THE SITE IS OUT (pages e252b89f), built from main 95818b08
    22:14   a judgement that names a way or a player there is none of is refused at the start (45921574); the night's
            trainer was built before it, and its recipe names three there are
    22:17   seven faults planted in the held stand, in "he saves himself" and in the range his chunk is drawn from: one
            was caught by no test, a stand never let go of; it is now (2cb1f35f)
    22:26   the lab for the morning, `ninth/n44_lab/geno_lab.exe`, with the new rules: looked at without a window, n42
            behind the first imaginer - he stands, walks, runs, turns, stops, takes a push and stays up
    22:27   Simon: "You can start the run". The night starts at once, through Explorer, and ends at 09:00 as planned:
            half an hour more, for the follower; the imaginers' hours are half an hour earlier than in the README

  THE CHECKS, a couple of minutes each: the same seed gives the same stream to the bit on 1 thread and on 14; an
  answered slot begins on the body within a millimetre, at its speeds; the condition at play equals the condition in
  training for the same state; a fallen body's get-up starts the right way up. Each with a mutation that turns it red.

## 6. Tonight's recipe

DEC 23, THE EIGHTEENTH NIGHT (`recipes/eighteenth_night/`, ten hours from 23:00, from nothing): THE FOLLOWER, trained as
he is played (4.25). Two runs again, `01_follow.zon` for 1,440 rounds, then `02_steered.zon` on its policy to the
morning. Its README says what is new beside last night's and holds the bars; `n43_from_nothing` was its short trial.
BESIDE HIM, on what he leaves free of the card, three imaginers for the morning (4.25 m): a precise one with five
dances, one that draws a second at once, a small one for the page (`imaginers_eighteenth.bat`).

DEC 22, THE SEVENTEENTH NIGHT, as it was written then. `recipes/seventeenth_night/`: one recipe in two runs,
`01_follow.zon` for 1,440 rounds, then `02_steered.zon` on its policy to the morning. Last night's
(`recipes/sixteenth_night/one_policy/01_one_policy.zon`), with only this changed:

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

DEC 23's ARE IN THE EIGHTEENTH NIGHT's README, steps first. DEC 22's:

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
    the GPU's power cap is still unexplained (it is since Dec 24: the dark screen, see the journal).
  * DEC 23: TWO TRAININGS ON ONE CARD. 4.1 and 2.9 GB of its 8, tried for an hour and a half this afternoon, not for
    ten. If the card's power cap comes back, both slow down; if one of them fails, the other goes on.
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

Since Dec 27. (Until then: git.)

  SIMON'S PROJECT IN THE CLOUD leads: this plan, the code, the reviews. Its sessions sign the board with their work and
                "(cloud)". They have no graphics card for a night, and see of the laptop only what is pushed.
  THE LAPTOP    the nights, whatever needs LAFAN1 or Simon's takes, and every time that has to be measured: a session
                there on his word, or he himself. One at a time runs git in main's folder.
  THE NEONS     Neon1 the game's play, Neon2 its picture, Neon3 what goes over the net. Offline for a few days since
                Dec 26.
  NAMES IN OLDER PARTS: Alex, leader until Dec 27 and author of this plan ("I"); Bob, motion matching; Charlie2, the lab
  and the judge; Charlie3, the forest game's page; bob3, the light that bounces. Their work is in main.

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
- Dec 23, 07:55 to 11:20: A MORNING ON THE WRONG MEASURE, AND THE STEP BACK. Five short tests from the night's policy,
  each held to the ten counts: longer stands (4.15), averages of the last policies (4.19), the hips' speed (4.20, eased
  in 4.22), the cut (4.21, not run), against 720 rounds more of the same recipe. At 10:47 Simon looked at him and saw
  what the counts could not: no walk and no dance, only their average. 4.23 has the measures, the causes, the ideas and
  D36. THE LESSON: a count of who stays up is a count of stillness; the motion itself is measured first, beside the one
  he is taught from.
- Dec 23, 11:52 to 14:20: THE IMAGINER (D36 a), from nothing to a character who walks behind it in physics. Its networks
  run on the processor as fast as its registers allow (`src/kit_host.zig`), to 1e-5 of the device; a table of 4.5 hours
  of motion matching; an hour of training; a way to be led in the judge. 4.24 has the numbers, 4.25 what the policy that
  follows it is to be trained like. Two faults met: this morning's policies were read with joint boxes measured on
  another stream (they come from the policy's own file now, 09733b9d), and the player who asked a lying or dancing
  character to face the way his motion faced (4.24; 9f85d9a3).
- Dec 23, 14:20 to 21:10: THE EVENING ON THE PROCESSOR. The recipe from nothing in 75 minutes (n43), two more imaginers,
  the lab led by one; then, the card at rest from 17:06 on Simon's word, the judge moved to the processor and the falls
  read one by one (4.25 k, l). Three findings: the leader's stand was none; the falls come at the changes, where the
  leader's own motion could not be carried by any body; and a policy that makes its own way from noise the moment it is
  12 cm off falls half as often. The night's numbers settled with the paper beside them (4.25 m).
- Dec 23, 21:10 to Dec 24, 05:33: THE EIGHTEENTH NIGHT, launched at 22:27 on Simon's word, from nothing: the follower
  behind motion matching and the first imaginer, half and half; three imaginers taught beside him. At 05:33 Simon asked
  how it goes: three graphs, and my answer that he was still learning, slowly. THE NEXT JUDGEMENT SAID OTHERWISE, and he
  was told at 06:41: since round 6,480 he swings about one level (4.26 a).
- Dec 24, 05:43 to 07:10: "IF THERE IS A CHANCE THAT THE RESULT CAN BE BETTER, KEEP IT RUNNING UNTIL NOON ..." (4.26).
  Two runs for the follower's three hours and three imaginers for the card's second seat, prepared from the night's
  own files, their bars written before they begin; they start by themselves. Then by reading and writing alone: why
  n42 is still the better policy (b), why the imagined dance dies (e, f, and the trap in g), the code read again by
  three reviews (h: five faults he learns or plays by, none that stops a run), every older plan searched for what it
  still had open (i, the one list), and the ideas in order (g). Fifteen patches, written on copies of the files while
  the machine trained, built and committed at 09:45: how lively, guidance and even limbs; his own frames as starts;
  saving himself rehearsed and the falling rate; the last chunks left out of the lesson; h's five mends and the
  judge's (three of the twelve); his leader's pose under his choice; the rate of a flow carried on; the pushes kept
  with a run; the judge's falls counted in training; from where he saves himself, a judgement's to say; the judge's
  table carried on and what counts as a new wish; a dance of his own for each who is judged; and a dozen comments that
  no longer said what their code does. At 08:30 the still dance came down to one number, what a chunk loses of its
  speed (g), and the judge's dance was found to be one dance for all 32 (h).
  The steered character's tutorial is reworded. The long one too (its 108,000 words had 20 a sentence, now
  13); of what it said that the code no longer does, some hundred sentences are mended, and it opens with a guide. The
  tutorial on kernels likewise (17 words a sentence, now 14).
  TWO THINGS OF MINE TO REMEMBER. "Still learning" was read off training's own count, which that night's new rule had
  made blind to some falls: the judge's count first. And 4.24 had explained half of the dead dance: a measure of how
  much one chunk says of the next would have shown the other half a day earlier.
- Dec 24, 08:43 to 09:28: "I WOULD ALSO LIKE TO TRY WITHOUT ANY AUTOENCODER IN THE NEXT NIGHT ..." (4.28). The papers
  read, 4.28 written: a motion written as cosines by hand, how much he moves said beside which way, the feet's speeds
  in the world. At 09:06 the night ended by itself: 0.35 falls a minute over its last three judgements, its best 0.30,
  n42 0.15 still the better one. At 09:19 Simon: "I like all your ideas, except the beat idea for feet and hands this
  brings back problems of deciding if we are cycling or not. Phase should not be explicit. Thats the job of velocity
  spaces and big chunks. [...] End it and learn more about it. Make a more precise plan for the day". The noon's runs
  ended by 09:28 (4.26 c); the beat struck out; the day hour by hour in 4.28 i; the building begun.
  A SLIP OF MINE: to keep the queue from going on I took the recipe of its next run away; it began that run all the
  same, as a default training, for two minutes. A queue is ended first, then its run.
- Dec 24, 09:28 to 15:45: "AGREE ON ALL. PROCEED. YOU CAN ALSO MERGE WORK FROM OTHERS AND PUBLISH LATER TODAY" (Simon,
  12:25). The motion written by hand built and taught: 15 minutes at 12:45, the whole lesson 13:08 to 14:49, ten minutes
  with his own answers at 15:06 (4.28 k). He dances, in physics too. More time did not make him better, and why is
  measured: every chunk from motion matching's own frames is whole, and what is lost is lost in the places he comes to
  by himself. zimr_bob merged up to 96ea6e7e and zimr_charlie up to c44ef88d; the site built from b829677c. At 15:17
  Simon sent the paper of 4.29: its measure is taken for tonight, its reference for the follower after the night.
  TWO IDEAS OF MINE WERE WRONG, each found so in a few minutes: that he had learned his hours by heart, and that his
  dice kept his dance on one spot.
- Dec 24, 15:45 to 18:00: THE LAST CHANGES BEFORE THE NIGHT. (1) THE FEET (c919adcb). What Simon had been told at 15:41
  was wrong: that the feet slide because the steps fall short, and that a fifth more movement mends it. A foot that
  stands never slid more than motion matching's, 3.3 cm a stay for 3.2. Four fifths of the "sliding" were feet that
  swing and pass too low, each pulled down to the height of the drawn pose. One line, and the toes near the floor go
  from 42 to 16 cm/s, and the body in physics, which never saw this imaginer, falls 32 times for 51 in 162 minutes.
  The fifth more movement is out of the code again. (2) CORRECTED ALL THROUGH HIS LESSON (be273425): every twenty
  minutes he plays, and motion matching answers from where he then stands. (3) THE SITE was published at 16:15, on
  Simon's word of 12:25. (4) THE WHOLE NIGHT REHEARSED, 16:30 to 17:08, by its own batch files: two lessons of the five
  did not fit the card's buffers and do now; the choice of the leader was too strict where the distances are tiny.
  (5) THE TRAINERS WERE BUILT WITH THE SAFETY CHECKS, all day: a third of the night's rounds would have been lost to it.
  Found by laying a round's times beside last night's, mended by a build option that my notes had lost
  (-Dtrainer-fast=true); a trainer with the checks says so now. The card's own priority classes were tried for the
  lesson beside the follower and change nothing that stands out of the scatter (2.2 to 2.6 s a round).
  Merged: zimr_bob up to eb634f4b (the raytracer's friendly tour), zimr_charlie up to f7f0ce8d (cubyz's saved worlds).
  TO REMEMBER: compare a new program's round, part by part, with the last night's before anything else is asked of it.
- Dec 24, 18:00 to 22:10: THE OTHERS' WORK IN, THE SITE, THE PLAN FOR OFT, THE LAUNCH. (1) On Simon's word of
  20:55 merged and pushed: Charlie3 up to a866f510 (cubyz), Eliot up to 6a0be6ef (particle life, the fluid on the
  shared grid), bob3 up to e3e128e0 (light that bounces in a forest of small cubes). One new test of Eliot's asked of
  Windows what is true of a graphics card only, and is mended (5da6600a). (2) THE PLAN `robot_oft_plan.md`, draft 2,
  with fourteen ideas and eight questions to Simon: from Dec 25 on he walks in Outfirst Trails, third person,
  everything in physics. What it asks of this plan: nights on slopes, on slippery ground and with loads, then hands,
  then steps. (3) THE SITE went out at 22:01, built from 56a24f13; its first build lost one step of 12,960 to a passing
  fault of memory, and the second made only that one. (4) THE NINETEENTH NIGHT WAS STARTED at 22:02:02 through
  Explorer, by its own batch file, and ends by itself at 9:00; what it holds is in recipes/nineteenth_night/README.md.
  Its first minutes: a round takes 2.1 s beside the first imaginer's lesson (1.94 s of it are its five parts at round
  104), as in the rehearsal; the lesson makes an update in 52 ms, about 114,000 in its 100 minutes. 2.1 GB of memory
  free, 41 of 51 GB promised.
- Dec 24, 23:15 to 23:45: THE CARD's POWER CAP IS EXPLAINED; this plan has called it unexplained since Dec 18. When
  nobody touches the laptop for 15 minutes the screen goes dark and Windows goes into "Modern Standby". Programs go on,
  but the card then gets 24 W instead of some 65. Seen tonight: standby from 23:15:32, 64 W in the card's log at 23:12,
  24 W at 23:17. Checked against Windows' own record of standby (Kernel-Power, events 506 and 507) and the card's logs
  of nights 12 to 19, at work: in standby 436 of 438 readings were held back by the power limit, awake none of 121.
  WHAT IT COSTS: the imaginer makes an update in 86 ms instead of 50; the follower beside it is as fast as before, 2.2 s
  a round, and why is not measured. AND THE OTHER WAY ROUND: the afternoon's lesson (`n45_by_hand/03_whole`), begun in
  the dark, made an update in 70 ms, and in 45 from the minute Simon woke the laptop, 14:09. Waking harms no run: on
  seven occasions since Dec 9 trainings were under way when it was woken, and all went on. So the night's five
  imaginers are not equal: its README says so. TO DECIDE BY SIMON, since the settings are his: the screen stays on
  while the charger is in. TO REMEMBER: runs are compared only with the same light, and a frame is timed with the
  screen on.
- Dec 25, 07:03 to 07:30: THE SCREEN STAYS ON, STUBBORN, AND THE NIGHT SO FAR. Simon woke the laptop at 07:03:28 and
  wrote: "Set the laptop screen to never shut down when plugged". Done at once and read back: never, on the charger; 3
  minutes on the battery, as before. The card may take 86 to 92 W again. The paper he sent is 4.30.
  THE NIGHT: it went on from 01_follow, since leaning on the leader's pose made him fall 1.37 times as often behind
  motion matching and 1.84 from noise. 02_broad, falls a minute behind motion matching at 1.7, 3.3, 4.9 and 6.4 hours:
  0.45, 0.40, 0.31, 0.33; made from noise 0.34, 0.45, 0.67, 2.24. So its last hour and a half brought no fewer falls;
  his steps behind motion matching still grew in it, by 2 to 8 %. 03_own_motion, 16 minutes: 0.30 and 0.28, his steps
  nearly whole both ways. One judgement scatters by about 0.05. The five imaginers are done, and none of them leads
  the last two runs: 05_sharper is nearest to motion matching, 0.62 of the afternoon's distance over all, but in the
  dance 1.52 times, where the rule allows 1.5. So the afternoon's leads. A rule written before the run is kept;
  05_sharper is looked at by hand after nine.
  TO WEIGH AFTER NINE, for the next night: the long run ends after five hours, and what follows it gets the time.
  The app was started again before 07:00 and took my two watchers with it; the runs, started through Explorer, went
  on.
  07:25, Simon: "Yes for push test". 4.30 d 1 is built after 09:00, and run on the processor with the night's best
  policy. At the same time he asked for the game's questions one at a time (`robot_oft_plan.md`, section 4).
- Dec 25, 09:06 to 09:50: THE NIGHT IS READ (recipes/nineteenth_night/README.md, "Read"). It ended by itself at
  09:06:09. Its best policy, `04_following`, against Dec 23's, the same judge and leaders, 64 characters each: falls a
  minute behind motion matching 0.21 and 0.20, behind the imaginer 0.36 and 0.23, from noise 0.12 and 0.16; the steps
  equal. So it is no better, and Dec 23's stays. The last run, 67 minutes with both leaders, made him worse all over.
  THE PUSH TEST (4.30 d 1) IS PASSED, 64 of 64 behind either leader; that paper has nothing more for us on falls.
  FOUND ON THE WAY: from noise, told six points of his leader's body, he falls once in 128 minutes behind the gentle
  stick; handed the whole motion, 22 times, and still 19 with a leader who begins again from him every 1.1 s. So the
  game leads him by the six points. The falls that are left come from sudden wishes, above all the wild stick.
- Dec 25, 09:50 to 12:05: THE GAME'S PLAN has nine of its seventeen answers (`robot_oft_plan.md`, section 4). What it
  asks of the nights: he walks on the real ground of cubes, by himself; a force that helps him is an option in the
  game, and the lessons are to make it needless. The lesson for it, N1, is designed and not begun: it waits for
  Simon's yes.
  THE TWENTIETH NIGHT ON THE FLAT FLOOR is ready if N1 is not (`recipes/twentieth_night/`): the nineteenth's first
  four runs, the long one shorter, then `05_hints`, where he is told only six points of him in eight chunks of ten
  instead of two. Does that give him his whole steps back, and keep his one fall in 128 minutes? Rehearsed at 11:50,
  all five runs. A first rehearsal had skipped its first folder: the hours that were left had been rounded to whole
  ones. Mended.
- Dec 26, 22:48 to 23:55: WALKING FIRST (4.31). Simon asked for ideas, named his own takes, and at 23:15 for a night on
  them, to 08:00. In the half hour after that: his takes put onto Geno (`takes_onto_geno.py`), at three speeds; the
  player of the training stream asks for strafes; five recipes, the flat twentieth night's with other takes. Rehearsed
  through Explorer, all five runs, 23:41 to 23:49. STARTED AT 23:49:17, the lid open, the charger in, the screen never
  off while it is, updates paused until Jan 6. A round takes 1.8 s, as last night. At round 60 he falls every 5.9 s,
  where last night's fell every 4.1.
  MET ON THE WAY: `geno-trainer-windows` never heeds `-Dtrainer-fast=true`; the fast trainer is the step `geno-trainer`,
  which lands in `headless/bin`. The trainer's first lines say which one runs.
- Dec 27, 05:11 to 05:55: THE NIGHT TURNED TO BIG STEPS. Simon asked how it went, read that strafes were learned (24 %
  in the first second, Dec 23's best 7 %) and the steps short, and said: "Maybe stop and restart with different params.
  We want big steps and turns. The pushes can wait. Warmstart with the net we have". The long run had ended at 05:40;
  the third was stopped after 160 rounds; `06_big_steps` runs since 05:48, to eight o'clock, with its bars in the
  recipes' README.
  THE REHEARSAL MAKES THE STEPS SHORT (4.23 said it, now measured on one lineage): the long run ends at 113 cm behind
  the wild stick and 62 behind the calm one; 160 rounds without rehearsal later, 147 and 113.
  TWO THINGS I HAD SAID AND TAKE BACK: that his steps shrank under the harder shoves (91 cm at round 8,640, but 113 at
  the end: the scatter of one judgement), and that he had not learned to turn back at a run (-2 % is mostly braking; a
  body at half of gravity makes about that). NEXT TIME: no rehearsal in the long run, or little of it.
- Dec 27, 08:01 to 08:30: THE NIGHT IS OVER, by itself, no error in any log (4.31 i; the recipes' README). The steps
  grew, the first second did not. Its last network: `night21_steps/06_big_steps/chunk_policy.znet`, in
  `zig-out/windows/ninth`. Simon was sent a page that plays Dec 23's best, this one and motion matching behind the same
  stick.
  MET ON THE WAY: a curve of motion matching read from the way `from_noise` holds jumps, for it is set back beside him
  every 1.1 s; without them it makes 51 to 57 % of a strafe's first second, as the judge says, and not the 36 % first
  read.
- Dec 27, 11:45 to 12:50: THE HANDOVER (4.32). Pushed for it: last night's two networks onto the branch `networks`, with
  a README that says which is for what and what the judge should print; three scripts that read the judge
  (`geno_course_table.py`, `geno_first_second.py`, `geno_motion_page.py`).
  FOUND ON THE WAY: (1) one judge's folder, `game_judge/night20`, serves every network: whether he sees the ground is
  read from the policy. (2) Half of idea 4 is built, the steering, and stands at 0. (3) 4.31 i promised too much of it:
  a body has to have a foot behind it before it can push. Reckoned with one: 33 to 40 % of a strafe's first second, not
  63.
- Dec 27, 13:10 to 17:00, in the cloud: A TARGET THAT A BODY CAN DO (4.33), its judge, the push that he shares with his
  leader, and the recipes of the twenty-second night.
  FOUND ON THE WAY: (1) the soles were read in the middle of a step, when the pose is in the anchor's own frame: the
  speed at the next landing came out as anything, and pushes of 3 g with it. They are read once, as the step begins. (2)
  The night's physics and its gradient are the processor's alone: a force of a new kind needs no shader. (3) A trainer
  for this machine's driver, 128 MB a buffer, is `-Dtrainer-portable=true`.
- Dec 27, 17:00 to Dec 28, 00:16: SOFT AND STIFF LIMBS, AND A PRICE ON TREMBLING (4.34). Simon gave the word for the
  night at 23:28; four trials on his laptop chose its recipe, and it runs from last night's walker ("From last night's
  walker", 23:31).
  FOUND ON THE WAY: (1) most of a servo's torque turns the flywheel that lets it stand; what a joint spends has to be
  counted without it. (2) A sum of |torque x speed| has corners, and a check by differences that steps over one is off
  by 2 %: with the work signed the same slope agrees to 0.5 %. (3) A quarter of the night's size is no trial of it.
- Dec 28, 04:35 to 05:10: THE NIGHT'S FIRST RUN IS READ (4.35), and the run's own judge repaired: it had left out the
  push that he trains with. The second run was changed on those lines before they were understood. A LINE THAT SAYS A
  NIGHT IS LOST is first compared with the same measure of the network it began from.
- Dec 28, 21:39 to 23:35: A GAME's SPEEDS, AND HARDER ACCELERATIONS (4.36). Simon asked for it at 21:39 and gave the word
  at 22:02. Thirty leaders asked alone, eight trials on his laptop, the recipe chosen by a rule that was written before
  they ran, and the second half of the night prepared for the land.
  FOUND ON THE WAY: (1) the trainer's network ran three and a half times slower than last night's (4.36 f), found by the
  laptop's session, which laid the parts of a round beside last night's: the very thing that Dec 24 had said to do
  first. Mended while the trials ran; eight rounds before and after give the same network file, byte for byte. (2) He
  leans on the push he is lent (4.36 g). (3) A trial that a rule keeps out has still said something: the takes played
  40 % faster make him steadier at a game's speeds, a fall every 16 s for 9.
- Dec 28, 23:36 to Dec 29, 00:39: THE NIGHT STOPPED AND BEGUN AGAIN (4.36 h). Its first run became quicker and fell ever
  more; four more trials found why, and it goes on with another pull.
  FOUND ON THE WAY: (1) the run's own judge had another push than the trials' judge, so its first line could not be laid
  beside theirs: a run is read by the judge that chose it. (2) Two reasons that explained everything were wrong, and a
  trial of five minutes said so each time. A cause is tried before it is believed.
- Dec 29, 00:39 to 02:00: STOPPED A SECOND TIME, AND THE BODY LOOKED AT IN PLACE OF THE LESSONS (4.36 i, j). Five more
  trials on his laptop; the best goes on from 1:43. Meanwhile, in the cloud: why he lands so hard, his flywheels as a
  number of a recipe, and what the game's force pulls against.
  FOUND ON THE WAY: (1) The first measure of light flywheels said nothing about their springs: the number that was to
  change them never reached the servo. Two settings that had to differ gave the same figures to the last digit, and that
  is how it showed. (2) What sounded certain was wrong again: the ground's blow comes down to half, and the force pulls
  as before. (3) What a body is made of belongs into the file of the network that learned it, or the game builds
  another body for it without a word.
- Dec 29, 02:00 to 08:00: THE SECOND HALF: AS THE GAME PLAYS HIM (4.36 k to y). The light body in ten minutes, the land
  hardly; then his leader's motion in hand, and the steadiest walker there has been; then inside the game's own force,
  with a price on its pull, all of them and half of them. And beside the training, in the cloud, what makes that force
  strong: 71 settings of the hold, played with the network that the game has.
  FOUND ON THE WAY: (1) What the game never does with him, making up his own next motion, was what every judgement had
  counted: a judge has to play as the game plays. (2) What a lesson does not price he leans on: the pull had a price,
  the turn had none, and in ten minutes he could not stand without it. (3) Half a night went into making the pull
  smaller by lessons, 0.15 of his weight; how the force holds him, asked for the first time at half past six, gave 0.45
  in an hour. ASK WHAT A NUMBER IS MADE OF BEFORE TEACHING IT AWAY. (4) A bar that a walker meets while everybody can
  see that he is worse has left something out: the pull says nothing about his pose and his feet.
- Dec 29, 08:20 to 18:00: HE LEARNS BY TRIAL (4.37). What Simon asked for that morning: as physical as possible, the
  speed that is asked for exactly, and no falls, by PPO in the nights to come. A trainer that plays the game itself on
  the laptop's processor, seven trials, and the recipe of a night, which begins on his word.
  FOUND ON THE WAY: (1) The measure came first and chose the way: 10,432 tries whose outcomes are written down say what
  a step is worth before it is taken (4.37 d), and most of what one reads that PPO needs made no difference by it (i).
  (2) After the first minutes it was not the learning that moved him, but how he is held, what he is asked for, and a
  hand for the moment of a fall (n to r). (3) What is measured at one network does not say how a run goes: what was
  better on paper was worse (l). (4) His network in the game's hold and the game's network in it are two things. For an
  hour the first stood for "the game today", and made what was gained look smaller than it is. (5) "Nobody leans so
  while he walks" was written after looking at the walk. At the run he does, as every runner. WHAT IS TO BE TRUE OF
  EVERYTHING HE DOES IS COUNTED OVER EVERYTHING HE DOES. (6) The largest single gain of the day was in no table: a
  picture showed it within a minute, seven hours after the first number (v). LOOK AT HIM BEFORE TEACHING HIM. (7) And
  the next one stood in the same picture: his leader, drawn beside him, hung over the ground with both legs behind it,
  and he did as it did (w). WHOEVER FOLLOWS SOMEBODY IS LOOKED AT TOGETHER WITH HIM.
