# A better motion matching - the plan (v3, Dec 22 2026)

STATUS: PIECES 1 TO 6 ARE BUILT, on Dec 22, on Simon's go of 11:12 (D21), and the knees that leapt are repaired (F33).
PIECE 7 IS BUILT, on Dec 23, on his "Yes do piece 7": each setting comes as it was, with a slider or a switch on the
page, and D22 to D24 are his to settle there with his hand. The journal (section 10) says more. Pieces 8 to 10, D25 and
D26 wait for him, one question at a time.

Simon, Dec 22: "Brainstorm and plan ways to make our motion matching system better. Synchronise with alex so we use it
correctly in dynaflow+." Written by the session "Bob motion matching" after `motion_matching_plan.md` (the port, whose
journal and ids this file continues: decisions from D21, findings from F25), and agreed with plan v10 of
`robotgpu_plan.md` (its 4.2, 4.3 and 4.8); Alex, who leads that plan, has read this one, and his six requests are in
4.4 to 4.8. Every number below was measured on Dec 22 on LAFAN1, on a temporary copy of `src/motion_matching.zig`,
unless it says otherwise.

## 0. In one paragraph

The character of today smooths the captures it plays: a joint of a runner is 11.5 mm off on average and 19 cm at worst.
Its feet slide to catch up about 30 times a minute on a restless stick. And it takes a second to do what the stick asks.
The first has an exact cure. The third has several, and EVERY ONE THAT GAINS MUCH MAKES THE FEET CATCH UP MORE OFTEN.
So the order is: exact motion, then a foot that steps instead of sliding, and only then a faster response. DynaFlow+
needs the first two tonight, and four smaller things beside them.

## 1. Where it stands

THE COURSE: 300 s of a stick drawn at random, up to 3 m/s, any way, held 1 to 3 s, let go a seventh of the time, over
the page's three minutes of starters. ONE SEED: how much of a small difference is chance is not known before the five
seeds of 4.1, so nothing below rests on a few hundredths of a m/s or two or three catch-ups.

    speed off the asked                              0.80 m/s
    until within 0.5 m/s of the asked                0.97 s
    facing off the asked                             0.47 rad (27 degrees)
    a foot left behind, sliding for 0.35 s           35 a minute
    a standing toe: in the takes / shown             0.021 / 0.039 m/s, the catch-ups left out
    a step without a search / with one               5 / 17 us, one thread (5,292 rows)

What the takes hold: their joints turn with an acceleration of 8.9 rad/s2 (walk1_subject1) to 33 (run1_subject2).

## 2. What was found

- **F25. THE DRAG SMOOTHS THE MOTION.** Each step pulls the pose a share `dt / (T + dt)` of the way to a row that looks
  T = 0.07 s ahead. The row looks ahead along the step IN FRONT of its frame; for the pull to land on the take it must
  look along the step BEHIND it. And the two axes of each rotation are made orthonormal too early: before the pull, not
  after it. With both put right the pull lands on the take, by algebra, at the take's own frame rate. Measured there:

      a take played as one stretch, no leg IK      today: mean / worst     exact drag: mean / worst
      walk1_subject1                                3.4 mm /  7 cm            1.1 mm / 7 cm, its first half alone
      run1_subject2                                11.5 mm / 19 cm            1.5 mm / 1.9 cm
      dance1_subject1                               9.2 mm / 15 cm            1.4 mm / 2.4 cm
      fallAndGetUp1_subject1, facing untilted       6.0 mm / 18 cm            1.1 mm / 2.0 cm

  On the course the joints' acceleration goes from 13.2 to 18.3 rad/s2: the drag had been hiding what the captures do.
- **F26. THE FACING FAILS ON THE FLOOR.** The hips' forward, dropped on the floor, swings round when the hips tip over.
  Undo the tilt first - the shortest turn that stands the hips up - and what is left is a facing that holds. In
  fallAndGetUp1_subject1, head low: 47 rad/s at most today, 5 untilted. Over six fall takes, 14,902 low frames: faster
  than 10 rad/s in 278 against 37, and the two are more than a quarter turn apart in 2,625. Upright they agree to 0.007
  rad on average. It still fails upside down, as any facing must somewhere. The robot's own heading had the same flaw.
- **F27. A STRETCH HELD AT ITS END WOULD DRIFT**: its last row looks 0.07 s ahead of a motion that has stopped. A lie
  held for some seconds needs the look ahead worked out at the step, where a cursor that stands still gives zero.
- **F28. THE FEET PAY FOR A FASTER RESPONSE** (section 3's table). What takes a tenth or more off the speed's error
  adds catch-ups: a quarter more (the path's weights times 1.5) to twice as many (half the control's speed mixed in).
  Not worth taking while a foot slides.
- **F29. TWO OF FLOMO's SETTINGS LOOK BEHIND THEIR BEST**, as good or better on every column of that table: the virtual
  control's 5.92 m/s2 (10 gains 6 %) and the search every 0.23 s (0.10 gains 1.5 %, and a search costs 12 us). Small
  gains on one seed: the five seeds decide.
- **F30. A CURSOR THAT STOPS FADES AS A STILL POSE.** flomo's plays 0.3 s and stands at its end; the next one comes
  after 0.23 s and takes 0.16 s and more to blend in. With the look ahead at the step, one that stands is truly still,
  its root too (F27): on the five courses the character is then 0.95 m/s off the stick against 0.77, and its feet
  catch up 57 times a minute against 29. So a cursor plays on, to its take's end if it is let to; `segment_seconds`
  stays the search's rule, how much of a take must follow a frame.
- **F31. STRAIGHT LINES BETWEEN ROWS TURN A CORNER AT EACH**, section 7's third risk, measured: every other frame of an
  asset left out, the rest played at 60 Hz. At the frames left out a joint is 0.04 degrees off (the walk), 0.10 (the
  run), 0.20 (the first dance); on a smooth curve through the four rows around the place 0.007, 0.015 and 0.071, and the
  run's sharpest joints turn as sharply as the capture's own (99 in 100 under 55 rad/s2; 71 on the lines). The curve is
  in, for flomo's rows too: at a row it is that row.

- **F32. THE LEG IK IS NOT NOTHING WHERE A FOOT IS IN ITS PLACE ALREADY.** It kept the pose's own knee plane only
  where the knee is well bent (on Geno about 40 to 140 degrees) and leant to the foot's plane elsewhere: flomo's way.
  So a stretch that was to be the capture's own was not, in the legs; and a toe held where somebody had stood pulled at
  the leg of a body falling away from it (Alex: a knee at 650 to 1,330 m/s2 on the way down). Since F33 it leans to the
  knee's own axis, and only under 20 degrees of bend.

- **F33. A KNEE IS A HINGE: ITS OWN AXIS SAYS WHICH WAY IT BENDS WHERE ITS LEG DOES NOT.** Alex saw two runners' knees
  turn at 47 and 40 rad/s in one frame, a quarter of a second after they had been put on their bodies. The takes' own
  knees turn at 11.6 at most, steered ones at 14.8. Put on 6,000 bodies taken at random from the walk, the run and the
  fall, a knee turned at 20.2 at most without the leg IK, and with it at 67 to 80, over 30 about twice a minute,
  whatever a foot left behind does. Two causes, both flomo's:
  * A leg nearly straight or folded leant to the plane of the reach and the foot's forward, and the foot of somebody
    who lies may point back along his leg: that plane is then AGAINST the knee's, and the mix of the two passes through
    none. Of 135 such steps 119 were that. In Geno's three takes a knee bends about ONE axis of its thigh to within 5
    degrees on average, so the leg now leans to that axis, read from the takes (`readKneeAxes`).
  * What is left of a body's own pose is ADDED to the pose it goes over to, and the sum can fold a knee past 180
    degrees (F34). There the leg that bends the right way is half a turn off, and the ankle, a few centimetres from the
    thigh joint, may lie anywhere from it. A leg bent past 145 degrees is now left to the pose, wholly from 163.
  With both a knee turns at 25.1 rad/s at most, none over 30.

- **F34. A CLOSING GAP MAY BEND A JOINT PAST ITS RANGE** (not repaired). Of 2,000 starts on bodies of the fall, 160
  bent the left knee over 165 degrees within the second and 179 the right one, where the takes stop at 151; 27 and 3
  bent an elbow backward by over 10. The body's pose carried on and the two poses blended, in place of a difference
  added, would stay between the two (Holden's "dead blending").

- **F35. THE TWO FEET ARE NOT TREATED ALIKE** (flomo's order, left as it is). A right toe may go to its place in the
  very step in which the left one has come home, a left one only the step after: `moveVirtualToes` goes over the left
  one first. It is a sixtieth of a second and changes no picture; it is why two characters who are each other's mirror
  image, and stay that to the bit for a minute, have a leg apart in 74 steps of 3,600.

## 3. The brainstorm

MEASURED ON THE COURSE, each alone, on top of the exact drag:

    change                                        off asked  until    facing   catch-ups  joints'
                                                  m/s        there s  off rad  a minute   accel.
    (today, the old drag)                         0.80       0.97     0.47     35         13.2
    THE EXACT DRAG, the base of the rest          0.80       0.96     0.48     28         18.3
    virtual control 10 m/s2, not 5.92             0.75       0.95     0.47     25         17.3
      "  20 m/s2                                  0.77       0.98     0.46     21         16.2
    a search every 0.10 s, not 0.23               0.79       0.96     0.47     26         17.9
      "  0.40 s                                   0.85       0.99     0.47     79         15.5
    blend over 0.10 s, not 0.16                   0.79       0.97     0.48     31         20.8
      "  0.25 s                                   0.80       0.97     0.47     40         14.4
    speed steered, 0.3 of the control's mixed in  0.63       0.73     0.48     48         18.2
      "  0.5                                      0.52       0.53     0.48     60         18.3
    facing steered, at most 1 rad/s               0.79       0.93     0.32     32         18.7
    the takes' mirror images too                  0.76       0.90     0.44     34         20.1
    the path's weights times 1.5                  0.71       0.84     0.44     35         19.7
      "  2                                        0.70       0.81     0.43     43         20.4
      "  0.5                                      1.11       1.24     0.58     23         19.4
    going on, unless the find is 10 % nearer      0.81       0.95     0.47     34         19.8
      "  30 % nearer                              1.07       1.16     0.66     25         22.5
    four whole takes, 11 times the rows           0.76       0.86     0.41     43         22.5

EVERY IDEA, AND WHAT BECOMES OF IT

  The motion itself
   1  the exact drag (F25)                                        FIRST: everything is judged through it
   2  dragging replaced by inertialisation or dead blending       LATER, on the bench. Dead blending (Holden, 2023)
                                                                  needs only the pose and its speed, but its author
                                                                  calls the gain in motion matching unclear. The start
                                                                  from a body (9) builds the same offset springs
   3  a filter on the shown pose (Half Pound Filter, Feb 2026)    NO: it smooths, and on its paper's own table plain
                                                                  inertialisation with the same trigger does as well
  The feet
   4  the foot that steps                                         TONIGHT: it is what makes the response affordable
   5  heel and toe held apart, the foot's roll                    LATER
   6  uneven ground: the toe's height read from the world         LATER, with 17
  The response
   7  flomo's settings moved (F29)                                DONE, two sliders: Simon's own tuning, he
                                                                  decides (D23)
   8  steering: speed and facing nudged toward the asked          DONE (4.9): how much is his to set (D22)
   9  a start from a body, blended over a named time              TONIGHT: for a simulated body; at play, for a shove
  10  the path's weights raised                                   LAST of the four: 8 gives more for the same feet
  11  a bias for going on where it plays                          NO: measured, response lost, no fewer catch-ups
  The data
  12  mirror images, read from the take's own rows                DONE (4.10): no byte sent, none kept in memory. A
                                                                  switch, his to turn on (D24)
  13  tables by kind: running, dance; the floor in none           TONIGHT: floor takes added to one table took 260 of
                                                                  520 searches of somebody standing
  14  actions as stretches: lie down, get up, dance               TONIGHT the call; then buttons on the page
  15  what the data lacks, shown: where a search's cost is high   LATER, a panel
  The search
  16  two stages: the tree's best 16, then the whole body         WITH 9 if its starts need it. Alex searches the lying
      compared, places and speeds                                 bodies himself, over 56 segments
  17  obstacles in the cost (Ponton and others, 2025: ellipses    LATER, when the character walks in a world with
      20, 40 and 60 frames ahead, 0.80 ms against 0.22)           something in it
  18  one number a joint instead of a place and a speed           A TEST on the bench: fewer weights to tune; its
      (Holden's transition cost, 2022)                            author: "not hugely significant"
  19  the search's heap out of the database, lent by the thread   TONIGHT: threads can then share one database
  The size
  20  takes at 30 rows a second                                   LATER: half the memory, for a curve through four rows.
                                                                  The plain middle of two is not the frame between
                                                                  them: the worst joint is 0.3 to 1.0 degrees off in
                                                                  the median frame, far more in a fast motion (Alex,
                                                                  four takes)
  21  the raw and normalised copies let go after the build        DONE WITH 13: 272 bytes a frame, beside 924 of pose
  22  learned motion matching (a network for the search)          NO: DynaFlow+ is that road, and goes further
  The judge
  23  the bench: the course and the stretch, kept in the tests    FIRST, with 1

## 4. The design of what goes first

4.1 THE BENCH. Two measurements under `-Dtest-report`: a take played as one stretch, and the course on five seeds, each
  number of section 1 with its spread. One line in the slide's measure changes: the catch-ups count, since a foot that
  slides while it catches up is a foot that slides.

4.2 THE EXACT DRAG. The rows hold the POSE, no longer a pose ahead. At a step each cursor is read twice, where it stood
  and where it now stands, and looks ahead along that very move: `now + (now - before) * T / dt`. Exact at any frame
  rate, not only at the takes'; still when the cursor is still (F27). The sums stay raw to the end; only the pose shown
  is made orthonormal. flomo's way stays behind one setting, `look_ahead: enum { at_the_step, in_the_rows }`, so that
  the tests against flomo's own numbers go on.

4.3 THE FACING. A new `FacingSource.hips_untilted`, the steady anchor's own, and the same in `aimOfPose`:

      share = forward.y / (1 + up.y)        facing = (forward.x - share up.x, forward.z - share up.z)

  Its twin on the robot, z up, is Alex's `track.untiltedHeadingRad`. The two must stay one definition: a test holds
  them together.

4.4 THE HEAP, LENT. The tree's heap (46 KB at 24,000 rows) is the only thing a step writes in the database. It leaves
  it, and `step` takes a `*const Database`. Over 73 minutes it is 489 KB, 122 MB for 256 controllers and cold in the
  cache each time: so a controller does not own one either, it is lent its thread's, an argument of `step`: nothing to
  forget, nothing left pointing at another job's. The page has one. A heap too small for the tree stops the program: a
  search that quietly read every row instead would be right, and six times slower, with nobody told.

4.5 THE TABLES. A take is added to a table, 0 to 3, or to none; each table has its own scales, tree and frames. With the
  take come the ranges of its frames that no search may enter - some of the walking takes sit down or kneel - and these
  are in no scale either. A cursor that plays on into one leaves it at its next search, 0.23 s later at most. The
  controller searches the table its input names, another one than before in that very step. The page uses one, and sees
  no change. A table keeps the rows that it searches and no copy of any other: 272 bytes a frame let go (21).

4.6 THE STRETCHES. `playStretch`: these frames of this take, blended in over this long, no search until the end, where
  the last frame is held or the search takes over. How much is left can be asked; another stretch can take its place, or
  the search, at any step. While one plays, THE VIRTUAL CONTROL RIDES ON THE MOTION, at the motion's own place, speed
  and facing: the search then takes over from the speed the character has, not from the one the stick had asked for
  before he lay down. THE FEET ARE THE CAPTURE's OWN: a toe that was held is let go as the stretch begins and brought
  to its place in 0.35 s, and the leg IK is eased out over the same time, and in again after the stretch (F32).

4.7 THE FOOT THAT STEPS. A toe left 0.18 m behind slid after its place for 0.35 s. It lifts instead, in the same time:
  along an arc, a fifth of the distance high and never under 4 cm - Geno's sole is a box, and has to clear the floor.
  `FeetSettings.left_behind` has the slide too, and the page a switch. BUILT; a star marks what came out otherwise than
  planned.
    * It is over its place after four fifths of the time, and from there it only comes down. No landing is foretold.
      Of the toes that stand in the takes and went after their place to the end, half came down at 0.3 m/s or more;
    * it waits while the other foot is in the air, but only as long as its own leg reaches it: with the leg 2 cm short
      the foot hangs in the air already, and waiting on would only have it hang longer. One that is in the air by its
      own take's doing does not wait;
    - never in a stretch: there the feet are the capture's own. One that begins in the middle of a step brings the foot
      down on its way.

4.8 THE START FROM A BODY, in two calls. The body is two poses a frame apart: the root's place and the joints' own
  turns, y up, Geno's joints in their file's order. BUILT; a star marks what came out otherwise than planned.
    1. THE NEAREST FRAME to a body and an input (`nearestToBody`): the take, the frame, and THE SIZE OF THE GAP - its
       worst joint in radians, the root's height in metres. The features' past is 0.1 s back: the root's place then is
       given, or taken from the two poses. A body that is down needs no such call: Alex picks its stretch himself.
    2. THE START (`startFromBody`): the body, a frame or a stretch, a time.
         - the anchor: that frame's own, laid under the body by the whole turn of the root, so that it holds for a body
           that lies. Of one half a turn over from the frame any yaw is as near as another: it rolls over as the gap
           closes, and is not spun about the vertical;
         * the gap, joint by joint, closes along `smootherStep01` in the time given, and the body's own speeds go on
           beside it and fade in 0.2 s. The spring that was planned is at its hardest at once: one that closes in 0.1 s
           takes a fifth of the gap in the first sixtieth;
         * what the body has of speed over the floor and of turning that the take has not is the anchor's, in the world,
           for those 0.2 s: a gap that closes would pull a shoved body back to where it was shoved;
         - the virtual toes: where the body has them, at first as fast as the body's. One in the middle of a step (over
           0.4 m/s) rides on the pose's for those 0.2 s, then lands; one that stands is held;
         * the legs: the leg IK changes even a leg whose toe is in its place (F32), so what it takes from the body's own
           is measured at the start, and closes with the rest;
         * the floor: while the gap closes it stops a body that falls. One thrown down at 3 m/s went on for 18 cm. A
           limb that only swings through it is let through: the floor pushes nobody up faster than 0.5 m/s;
         - the virtual control: the body's own speed. The stick that he is given first is no change of it, and the next
           search is a whole period away.
  THE CHECK, Alex's: the first frame out is the body to a millimetre, and leaves at the body's own speeds.

4.9 THE STEERING (ideas 7 and 8), `ControllerSettings.steering`. The captures decide how the character goes and turns;
  what they leave undone of what is asked is made up for by a share, from none to all of it. BUILT; a star marks what
  came out otherwise than planned.
    1. THE SPEED: beside its takes' own velocity it goes at `velocity_share` of what that lacks of the virtual
       control's. What is added changes no faster than the virtual control may (`max_acceleration`).
    2. THE FACING: `turning_share` of what its takes' turning lacks of the turning that would face it as asked in a
       quarter of a second, half a turn in half a second at most, blended as smoothly as the takes' own. One that aims
       with its hand is turned by that aim.
    3. THE FEET, since it goes further than the capture has it go:
         * the stride: a toe that the takes have at x from the anchor, which they move at v, belongs further on by
           u (x . v) / |v|^2, where u is the velocity that is added: so far is the body carried until it stands over
           the toe. A foot that stands in the takes then stands in the world, and one in the air comes down further on;
         * the pace: over the floor the toes go as much faster than in the takes as the body does, twice at most.
       Neither was planned. In the trials, with the speed alone half steered, a foot was left behind 59 times a
       minute; with the stride 57, with the pace 48, with both 30, where it is 28 with no steering.
    4. NOT in a stretch, which is the capture itself, nor in a take played back or shown at random.
  With both shares at 0, as they come, the motion is what it was to the bit.

4.10 THE MIRROR IMAGES (idea 12), `ControllerSettings.mirrors`: each capture is searched and played with its left side
  for its right as well. BUILT; a star marks what came out otherwise than planned.
    * NO COPY IS MADE, so they take no memory: a mirrored row is the take's own, read with its columns exchanged and
      some signs turned round (`RowMirror`), where a cursor reads every number that it plays (`RowPlace`).
    * THE SEARCH: a query is as far from a row's mirror image as its own mirror image is from the row. One more search
      of the same table, for the mirrored query, finds the nearest image, and the nearer of the two is played.
    - WHICH AXES a joint's mirror turns round is the skeleton's own matter: x for Geno, z for LAFAN1's own bones. They
      are found by laying each bone in the mirror over its partner's.
    - Not every take has an image: not where a joint is on one side only, or a bone of one side ends more than a tenth
      of a leg from where the mirror has the other's, or where the aim or the anchor reads the right hand, whose rifle
      would be in the left one. The page then says so in place of the switch.
    - Geno's own two sides are not quite alike: no bone ends more than 19 mm from its partner's place, and in his
      mirrored pose no joint is more than 23 mm from it. On LAFAN1's own bones it is 0.005 mm.

THE SIGNATURES, as sent to Alex at 12:08, who writes `src/matched_character.zig` against them (Allocator, Vec and Quat
as ever; `Database` and `Controller` stand for pointers to them, const where nothing is said):

    SearchHeap: Database.makeSearchHeap(gpa) -> one a thread, it serves every table
    Controller.step(*, Database, *SearchHeap, input, dt)
    ControlInput { velocity, aim_direction, table = 0 }                    another table is searched at once
    NewTake { prepared, table: ?usize = 0, not_searched: []const FrameRange = none }
    FrameRange { first, end }                                              `end` is not in it; corrected at 12:21
    Database.addTakes(*, gpa, []const NewTake)                             one rebuild for them all
    Database.searchTable(table) *const SearchTable                         its search, installTree, tree, version
    Database.movingSpeed(gpa, table, share)                                the fast end of that table's motion
    Controller.searchNow(*, Database, *SearchHeap, input) ?SearchResult    the dance: then a stretch from what it finds
    Stretch { take, first_frame, last_frame, blend_seconds = 0.16, at_the_end: { search, hold } = search }
    Controller.playStretch(*, Database, stretch)     endStretch(*)
    Controller.stretchProgress(Database) ?{ stretch, frame: f64, seconds_left }         null: the search plays
    Body { now, before: { root_position, local_rotations }, seconds_between = 1/60, past: ?{ position, rotation } }
    Controller.nearestToBody(Database, *SearchHeap, body, input) ?{ take_frame, squared_distance, gap }
    gapToBody(Database, body, take_frame) { worst_joint, worst_joint_rad, root_metres }          a free function
    Controller.startFromBody(*, Database, body, { frame: TakeFrame } or { stretch: Stretch }, closing_seconds)
    Controller.gapClosedShare(*) f32                                       0 on the body, 1 once the gap has closed

## 5. With DynaFlow+ (plan v10)

- The stream is 256 controllers over one database, one `CharacterInput` each; mine is its first two fields.
- MINE: `src/motion_matching.zig`, 4.1 to 4.8. ALEX's: the states (travel, lie, get up, dance), the choice among the 56
  segments, the search for a body that is down, the copy onto Geno.
- What he can count on: a step reads the database and writes the controller and the heap it was lent, nothing else; the
  same inputs give the same bits; 17 us a step with a search over 5,292 rows and 30 over 24,000. OVER ALL 73 MINUTES
  (18 takes, 264,410 rows, 259,410 of them searched, about 450 MB, which he has room for), measured with 4.4: 256
  characters on a course like his take 4.9 ms a step on one thread, 0.58 ms over 14: 19 us a character, its 4.6 searches
  a second in it, about 190 us each. A query far from every row costs ten times that, 2.4 ms: the tree then reads one
  row in nine, no faster than reading them all. The 18 files take 13 s to read and prepare, on one thread.
- The stream stays at 60 rows a second tonight.
- Corrected on the way: I had told him that a lying body has no facing (it has one, F26) and that a foot catches up 18
  times a minute (28 to 43 on a course like his).

## 6. The order

My own times. Each piece ends with its tests, a mutation seen red, the bench, the lint, and lands by itself.

    today, for tonight's training
      1  the bench, the exact drag, the facing     4.1 to 4.3     45 min
      2  the heap lent; 73 minutes timed           4.4            10 min
      3  the tables                                4.5            15 min
      4  the stretches                             4.6            10 min
      5  the foot that steps                       4.7            40 min
      6  the start from a body                     4.8            45 min
    then
      7  the settings, the steering, the mirrors   4.9, 4.10      BUILT Dec 23, each with its slider on the page
      8  buttons on the page: lie down, get up, dance   14
      9  the size: 30 rows a second                20
     10  what Simon picks of 2, 5, 6, 15, 17, 18

## 7. What may go wrong

- THE EXACT DRAG SHOWS WHAT THE OLD ONE HID: a jerk in a blend, a capture's own noise. The bench has both numbers; the
  blend time is the lever if Simon finds it too sharp (0.25 s gives back 14.4 rad/s2, for more catch-ups).
- A STEP TAKEN WHERE THE CAPTURE HAS NONE looks wrong if it comes too often. At 28 a minute it is one every two seconds,
  on a stick far more restless than a player's.
- THE STARTERS PLAY AT 30 ROWS A SECOND on a 60 Hz screen: between two rows the exact drag followed a straight line,
  with a kink at each row, where the old one rounded it. CURED before the page showed it: a curve through four rows
  (F31).

## 8. Decisions

  D21 THE GO FOR PIECES 1 TO 6, TODAY: DECIDED (a), all six, each into main when its tests are green. Simon, Dec 22,
      11:12: "yes, build all six and push each to main". Not taken: (b) all six on zimr_bob only, main on his word each
      time; (c) the exact drag and the facing alone.
  D22 HOW MUCH STEERING, of the speed and of the facing, each from 0 to 1 on the page, with his hand. It comes at 0:
        (a) none: a new stick is followed within 0.93 s, he is 25 degrees off the aim, 28 feet a minute are left behind
        (b) 0.3 of both: 0.72 s, 18 degrees, 31 a minute. MY ADVICE: of what (d) gains, 32 % in speed and 51 % in
            facing, for 8 to 15 % of what it costs the feet
        (c) 0.5 of both: 0.54 s, 16 degrees, 37 a minute, and both toes up for 11 % of the time, not 4
        (d) all of it: 0.28 s, 12 degrees, 61 a minute, both toes up for 21 %
  D23 FLOMO's TWO SETTINGS, each with its slider. His tuning, so his choice. My advice: the first, not the second.
        10 m/s2 for 5.92: 22 feet a minute left behind, not 28, and the stick followed as soon as before
        0.10 s between searches for 0.23: 24 a minute and no sooner either, for twice the searches
  D24 THE MIRROR IMAGES, by a switch on the page, for no memory (4.10) and one more search each time. My advice: on.
        a new stick followed within 0.86 s, not 0.93; 23 degrees off the aim, not 25; 26 feet a minute left behind,
        not 28
  THE THREE AS I ADVISE, TOGETHER: a new stick is followed within 0.64 s, not 0.93; he is 18 degrees off the aim, not
  25; and the feet do as now, 27 a minute left behind for 28, a standing toe at 0.045 m/s for 0.039.
  D25 WHICH ACTIONS the page gets: lie down and get up, a dance, a jump.
  D26 WHAT OF PIECE 10, and in which order.

## 9. Read for this plan

Epic's motion matching pages (docs of UE 5.9): a cost bias for going on, no reselecting a pose of the last moments, a
tree whose best few are compared again in full, databases chosen by the state of play, mirrored takes, ranges that a
search may not enter. Holden: dead blending (2023), the transition's cost (2022). Lasagno: the Half Pound Filter (Feb
2026). Ponton and others: environment-aware motion matching (2025), whose times reached me through a summary: to be
checked in the paper before 17 rests on them. Not read: the Control Operators paper, a file too large for the reader.

## 10. Journal

- Dec 23, 13:10 to 17:15: PIECE 7 BUILT, the settings, the steering (4.9) and the mirror images (4.10). Everything
  comes as it was: at every step of two courses of five minutes, with stretches on the way, each joint is where it was
  to the bit, and the bench is piece 5's. Set otherwise, the mean of the bench's five courses:

                                           off the   followed    off the  left behind  a standing  both toes
                                        stick, m/s  within, s   aim, rad     a minute    toe, m/s      up, %
      as it comes                            0.773      0.934      0.443         28.0       0.039        4.2
      steered 0.3 of the way                 0.601      0.722      0.322         30.6       0.054        6.7
      steered 0.5                            0.499      0.544      0.272         36.6       0.077       10.7
      steered all the way                    0.243      0.278      0.204         61.4       0.148       21.4
      10 m/s2 for 5.92                       0.764      0.962      0.439         21.7       0.035        3.3
      0.10 s between searches for 0.23       0.762      0.940      0.436         24.5       0.037        4.2
      the mirror images                      0.735      0.856      0.410         26.4       0.039        4.1
      the images, steered 0.3                0.566      0.643      0.307         31.2       0.048        6.0
      the images, 0.5, 10 m/s2, 0.10 s       0.405      0.421      0.267         32.0       0.069       10.3
      MY ADVICE: images, 0.3, 10 m/s2        0.523      0.639      0.310         26.9       0.045        5.4

  With every slider at an end it still moves as a character does: the joints' acceleration is 20 rad/s2 at the quick
  ends and 24 at the slow ones, for 20.
  A step takes as long as before (6.1 us for 6.2, at the quarter of 90 courses played in turn, beside other work), and
  7.8 with the mirror images, for the second search and the reading across. At first it was more than a tenth slower: a
  row's numbers were summed one by one, and are now summed side by side (`RowPlace.numbersFrom`).
  Every capture of the tests has a mirror image, the Mixamo ones too. Found on the way: flomo's order in which feet
  catch up is not the same for the left one and the right one (F35). 66 mutations, 66 red; four passed unseen at
  first and have their tests now: a toe's pace left out in two places, a joint's partner by its name alone, a dropped
  mirror that is too short.
- Dec 22, 16:20 to 17:30: THE KNEES THAT LEAPT (F33), found by Alex in his trial of the starts from a body, with F34
  beside them. The leg IK now has three changes from flomo's: the turn square to the reach (F10), the knee's own axis,
  and the folded leg left to the pose. Put on 6,000 bodies, the fastest knee:

                                        before     now     (rad/s; without the leg IK 20.2, in the takes 11.6)
      a toe left behind stays             79.9    20.2
      slides                              67.1    20.2
      steps                               67.1    25.1

  In steered motion no knee leapt before either (14.8 at most, and now), and the bench is as it was. Where a toe is
  within a millimetre of its place the knee is 4.1 mm from the pose's own on average, 5.5 before. The bytes of a drop's
  reading have a new version, 4: each leg carries its axis. 14 mutations, 14 red, two of them after a test they asked
  for.
- Dec 22, 15:40 to 16:30: PIECE 5 BUILT, the foot that steps (4.7), the last of the six. The bench has a new figure for
  what an eye sees, whatever the takes do: for how long a toe within 3 cm of the floor goes faster than 0.4 m/s.

                                                       slides    steps    in the takes
      a low toe over 0.4 m/s, seconds a minute          10.6      6.6         7.7
      a standing toe, its sliding counted, m/s         0.110     0.039       0.019
      toes that had to catch up, a minute               29.7      28.0
      the joints' acceleration, rad/s2                  20.0      20.1

  What it costs: both toes are over 4.5 cm for 3.9 % of the time, where it was 2.5. The takes' own are 0.9 of it, a leg
  too short for its toe 1.8 (1.6 before), and a step while the other foot is up 1.2. Waiting for the other foot whatever
  the leg does was measured, and left a foot hanging more often (8.6 % of the time for 7.0). With the switch on
  "slides" the bench is piece 6's to the last digit. 17 mutations, 16 red; the last showed a rule that did nothing, and
  that is gone.
- Dec 22, 15:20 to 15:40: THE FLOOR THROWS NOBODY UP (4.8). Alex found it on his limp bodies, one answer in 5,120: a
  shin that swung 4 cm through the floor for three frames took all of the body up with it, 76 mm in one frame. The floor
  now takes hold of him as fast as his root comes down and lets go as fast as that rises, and moves him at 0.5 m/s at
  most beyond that; what is left of it is gone when the gap has closed. A leg whipped at 10 rad/s by one who lies had
  thrown his hips up at 6.3 m/s, and does at 0.53. My first version of this lifted one who had fallen at 3 m/s off the
  floor again, by 11 cm: a mutation that passed unseen led to it. 8 mutations, 8 red.
- Dec 22, 13:28 to 15:20: PIECE 6 BUILT, the start from a body (4.8), before the foot that steps, as Alex's training
  needs it first. Seven bodies - walking, running, going down, lying, put on their own frame or on quite another: the
  first pose is the body within 1.2e-6 m and 6.3e-7 rad, and a step later no joint is more than 4.3 mm or 0.0125 rad
  from where the body's own speeds take it. 600 starts drawn at random, half of them shoved by about 1.5 m/s, in m/s2:

                                                      nothing carried    as built
      a toe's change of velocity in the first step        13               2       (mean, not shoved)
      the same, shoved                                    72               2
      the largest, shoved                                307              34

  Three bugs of the first version, which Alex already had, were found by asking what its tests did not: a body half a
  turn over from its frame spun its anchor (180 rad/s; now it rolls over at 5.8), one that fell fast went 18 cm into the
  floor, and a shoved one's way bent as it turned. 40 mutations, 40 red, though ten of them passed unseen at first: a
  test was missing for each. The bench is piece 2's, but for one figure of 41 by one part in 40,000. Alex's trainer has
  run on it since 14:18.
- Dec 22, 12:21 to 13:28: PIECE 4 BUILT, the stretches (4.6). A stretch of the run, blended in over a walk, is the
  capture: every joint within 5e-7 rad and the root within 1.2e-7 m once it has come in, no search made, and the search
  that follows starts from the run's speed though the stick asked to stand. Held at its last frame it stands still for
  as long as it is let. Alex's trial with 64 characters that lie down, get up, run and dance asked for one thing more,
  the feet (F32): begun in a walk with a toe 0.23 m behind, a stretch now moves a toe at 1.75 m/s at most and turns a
  leg's joint at 3.4 rad/s, where putting them there at once made 13.8 m/s and 20.9 rad/s. The bench is piece 2's to
  the last digit. 23 mutations, 22 caught; the last, a standing cursor's difference of toe speeds, changes nothing
  while no other cursor plays.
- Dec 22, 12:21 to 13:26: PIECE 3 BUILT, the tables (4.5). Four to a database. A table is what its takes alone would
  have made, scales and tree, to the bit. `addTakes` takes many with one rebuild, and after an error none is added and
  each is still the caller's. A table that holds nothing answers nothing, and the character plays on. The motion is
  piece 2's to the last digit of the bench. 15 mutations, 15 caught: ten by a test's name, four by the program stopping
  in the test, one only when the whole file's tests run.
- Dec 22, 12:21 to 12:40: PIECE 2 BUILT, the heap lent (4.4). `step` and `search` take a `*const Database` and a heap;
  `searchNow` is a step's search by itself, which the dance needs; `installTree` can no longer fail, the page makes the
  heap first. Four threads stepping five controllers each over one database give one thread's own bits. The motion is
  piece 1's to the last digit of the bench. 73 minutes timed (section 5): the search is no obstacle to tonight's stream.
  3 mutations, 3 caught, two of them by the program stopping: a heap a node short, one heap lent to every thread.
- Dec 22, 11:12 to 12:20: PIECE 1 BUILT, the bench, the exact drag and the facing. Played as one stretch, LAFAN1's whole
  takes and the five assets are now met to 0.002 mm at every frame (walk1_subject1, run1_subject2, dance1_subject1,
  fallAndGetUp1_subject1; each cursor's clock had to be f64: in f32 it was 29 ms behind after 300 s). The low frames of
  dance1_subject1 where the untilted facing had looked worse (15.1 rad/s against 12.2): the hips' up stands at -0.69
  there, nearly upside down, where every facing fails; fallAndGetUp1_subject1's worst goes from 102.4 rad/s to 6.3.
  Two findings on the way, F30 and F31. Five courses of 300 s over the page's starters, means:

                                                    before    piece 1
      the velocity off the stick's, m/s              0.768     0.773
      a new stick followed within 0.5 m/s, s         0.929     0.934
      the facing off the aim, rad                    0.437     0.443
      a standing toe shown, m/s                      0.040     0.032
      the same, its catching up counted too          0.131     0.110
      toes that had to catch up, a minute            35.6      29.7
      the joints' acceleration, rad/s2               13.3      20.0
      the same, 99 steps in 100 under                38.3      65.9
      a step, us, one thread                         6.8       4.6

  The motion is the captures' own and the feet slide a sixth less; the response is as it was, and waits for piece 5.
  One seed against another differs by 0.09 m/s, 0.15 s, 0.06 rad and 5 catch-ups a minute: less than that between two
  settings, on one seed, says nothing. 20 mutations, 20 red.
- Dec 22, 09:50: v2. Alex has read v1: "Your plan is right for me, its order and times too", with six requests, all
  taken: the heap lent (4.4), ranges left out of a table (4.5), a stretch replaced or ended at any step and the control
  riding on it (4.6), no step in a stretch and 4 cm at least (4.7), the start in two calls with the gap's size (4.8).
  He measured what 20 had only supposed, and it was wrong: a frame of LAFAN1 is not the middle of its neighbours.
- Dec 22, 09:19 to 09:40: written. Five runs of measurements on a temporary copy, the source put back each time and
  compared. The course and the stretch are in the session's scratch folder until 4.1 brings them into the tests.
