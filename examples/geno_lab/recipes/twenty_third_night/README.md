# The twenty-third night: a game's speeds, and harder accelerations

WHAT IT IS FOR. Simon, Dec 28, 21:39: "I am thinking that we could encourage bigger speeds and accelerations by
increasing the scale of the horizontal rootmotion of the reference animation, as well as timescaling it 40 percent? If
we go overboard with desired speed, the robot will have to really push to pick up the speed? Maybe we could scale down
how much we penalize torque, energy, stiffness, and really focus on getting the accelerations we want from the robot?"
At 22:02 he gave the word: "Start the night as soon as you are ready. I guess you can start with the result of last
night". And why: "Now in the game the magic force is strong, so we don't really feel like the guy is in physics."

THE NIGHT, AS IT WENT. A number is the first second behind the four hard sticks, of the way asked, in percent; last
night's quick walker makes 32, their leader 54.

| From | Recipe | What it was to bring | What it brought |
|---|---|---|---|
| 21:39 | the first eight trials | what makes him quicker | hips pulled to the speed asked, a leader with 12 m/s² |
| 23:36 | `01_quicker` | hours of it | 47, and twice the falls. Stopped at 0:14 |
| 0:39 | `01_quicker`, its pull changed | fewer falls | none fewer. Stopped at 1:15 |
| 1:43 | `03_small_steps` | fewer falls by a wide bound and a smaller step | 44, then a drift. Stopped at 2:10 |
| 2:10 | `try_28_settle` | does a falling rate mend it | **THE QUICKEST: 48.8** by himself, 41 with his leader's motion in hand |
| 2:37 | `05_on_the_land_light` | the light body, hills of cubes | the body in ten minutes, the hills hardly |
| 3:05 | `06_quick_on_the_land`, `07_free_play` | the quick start in that body | 41, and the falls came back |
| 4:18 | `09_the_games_walker` | what the game does with him: his leader's motion in hand | **THE STEADIEST: 32, 30 falls for 123** |
| 5:30 | `11_inside_the_games_force` | a price on the force's pull | 1.08 of his weight for 1.23, and he leans on it |
| 6:06 | `12_half_by_themselves` | half of them inside a weak force | keeps his balance, 1.12, no quicker |
| 6:52 | `13_half_in_the_whole_force` | half of them inside the whole force | the best on the game's steps with his own weight as help, no quicker, 1.18 |

AND BESIDE THE TRAINING, FROM THE SAME QUESTION, "the magic force is strong": how the force holds him decides how strong
it is, and not the network. A free play, half the lead his, a softer turn and lighter joints make it a third weaker and
his steps half as hard, with the network that the game has ("What makes the force in the game weak").

## What was measured before it, on the leader alone

`--judge-leader` plays motion matching by itself behind the judge's sticks, no walker and no physics: half a second a
stick. On the game's seven takes, 64 characters; how much of the way asked it makes in the first second after a new wish,
behind a gentle stick, a wild one, a run turned back and a walk with the facing held:

| The leader | gentle | wild | turned back | facing held | his push, of his weight |
|---|---|---|---|---|---|
| last night's: speeds up by 5.92 m/s² at most, 0.1 of his weight for each missing m/s | 83 % | 53 % | 7 % | 35 % | 3 to 7 % |
| its takes 40 % faster | 84 % | 54 % | 8 % | 30 % | 2 to 7 % |
| up to 9 m/s² | 84 % | 58 % | 20 % | 42 % | 3 to 7 % |
| up to 20 m/s² | 84 % | 60 % | 27 % | 39 % | 3 to 7 % |
| up to 12 m/s², and 0.2 of his weight | 88 % | 70 % | 45 % | 53 % | 4 to 11 % |
| up to 12 m/s², and 0.3 of his weight | 91 % | 75 % | 50 % | 64 % | 5 to 14 % |

- **THE ROOT MOTION'S SCALE DOES NOTHING NOW.** A leader who keeps his balance goes at the speed asked
  (`SteeringSettings.velocity_share` is 1), whatever the takes' own root does. What Simon meant by it is the asked speed.
- **FASTER TAKES DO NOT MAKE HIM QUICKER**, up to 4.5 m/s: his steps get shorter, 1.60 m for 1.90 behind the wild stick,
  since the search then picks slower walks and plays them faster. But fewer of his moments are such as no body could do,
  10 % for 16.
- **WHAT HELD HIM BACK WAS HIS OWN LIMIT AND HIS PUSH.** The limit alone, at the same push, is worth 13 points where a
  run is turned back. Past 12 m/s² it gives no more: then his balance is the limit.

LAST NIGHT'S QUICK WALKER, UNTRAINED, FOLLOWS A PART OF IT (8 characters; wild, turned back, facing held): behind last
night's leader 52, -3 and 19 %; behind the one of 12 m/s² and 0.2, himself with half of that push, 55, 10 and 29 %, where
that leader makes 71, 45 and 53. What lies between is what he can learn, and with no more of a push than last night.

A GAME ASKS FOR MORE SPEED THAN HE HAS EVER LEARNED: it walks at 3.78 m/s and runs at 6.16 (`robot_walker.zig`). The
lessons ended at 4.5 m/s, and with the facing held at 3.2. So the lesson's players ask for up to 7 m/s
(`task.stream.player.most_speed`), and a new stick asks as a game's keys do (`keys`).

## The trials

120 rounds each from last night's quick walker (`../twenty_second_night/02_quick.zon`), then judged: told where six
points of him go, 32 characters, all behind THE EXAMINER, which is the first trial's leader. Played by `run_tries23.bat`.

| Trial | What is new |
|---|---|
| `try_1_speeds.zon` | speeds up to 7 m/s; a leader of 12 m/s² and 0.2 of his weight, of which he gets half |
| `try_2_asked.zon` | and his hips are pulled to the speed that the stick asks for, at once (`root_velocity_asked`) |
| `try_3_free.zon` | the second, and torque and trembling cost nothing |
| `try_4_pace.zon` | the second, and the takes play 40 % faster |
| `try_5_harder.zon` | the second, behind a leader of 20 m/s² and 0.3 of his weight, of which he gets a third |
| `try_6_push.zon` | the second, and he gets all of the push |
| `try_7_pull.zon` | the second, and his hips are pulled three times as hard |
| `try_8_less_push.zon` | the seventh, and he gets a quarter of the push |

THE RULE, written before they ran. The number of a trial is the mean of four first seconds: wild, turned back, facing
held, a game's keys. The second trial is the night's first run, and:

1. the hips' pull goes back to the leader's speed if the first trial's number is 2 points higher than the second's;
2. what a trial from the third to the seventh adds goes in if its number is 2 points or more over the second's, and he
   falls no more than half as often again, behind all five sticks together;
3. what does neither good nor harm stays out, but for the price: if the third trial falls no more often than the second
   and is as quick, the price stays at last night's quarter, since it costs nothing.

THE EIGHTH was written at 23:09, when six had been read: he who had trained with all of the push made less of the first
second than the others when he was judged with half of it, 33.5 for 37.8. So he leans on what he is given. Does he push
off harder himself if he is given less than he gets at play? At 23:18, when the rule had taken the seventh in and the
eighth had not begun, it was made the seventh's with less push, so that it tries what the night would play: it goes in
if its number is 2 points or more over the seventh's, and he falls no more than half as often again as that one.

## The trials, read at 23:40

Judged by the examiner on Simon's own takes, 32 characters a stick. A trial's number is the mean of the four first
seconds beside it; his leader's is 54.

| Trial | its number | wild | turned back | facing held | keys | falls, all five sticks | behind the keys: a fall every | the speed asked, once under way |
|---|---|---|---|---|---|---|---|---|
| last night's quick walker, untrained | 32.5 | 55 % | 12 % | 28 % | 35 % | 77 | 11.9 s | 91 % |
| `try_1_speeds` | 35.3 | 56 % | 18 % | 31 % | 36 % | 95 | 10.5 s | 87 % |
| `try_2_asked` | 37.8 | 56 % | 21 % | 34 % | 40 % | 110 | 9.2 s | 85 % |
| `try_3_free` | 38.3 | 55 % | 22 % | 35 % | 41 % | 103 | 9.4 s | 86 % |
| `try_4_pace` | 36.5 | 54 % | 19 % | 34 % | 39 % | 74 | 16.3 s | 85 % |
| `try_5_harder` | 37.5 | 55 % | 22 % | 35 % | 38 % | 95 | 11.9 s | 85 % |
| `try_6_push` | 33.5 | 55 % | 14 % | 28 % | 37 % | 86 | 10.3 s | 89 % |
| `try_7_pull` | 40.0 | 56 % | 27 % | 37 % | 40 % | 157 | 7.5 s | 83 % |
| `try_8_less_push` | 42.0 | 57 % | 28 % | 39 % | 44 % | 235 | 7.4 s | 84 % |

- **HIS HIPS' PULL IS WHAT HELPS**: to the speed asked and at once, 2.5 points; three times as hard, 2.3 more, and by the
  rule that goes in, narrowly. It has a price after 120 rounds: he falls 1.4 times as often, and goes at 92 % of the
  speed asked once under way, for 97.
- **TORQUE AND TREMBLING AT NO PRICE** bring half a point, and he spends hardly more. So what he pays now does not hold
  him back, and the price stays at last night's quarter.
- **TAKES PLAYED 40 % FASTER** make him no quicker, as the leader alone had said. But he is steadier at a game's speeds:
  a fall every 16 s for 9. Worth another look once he goes at them.
- **A LEADER OF 20 m/s²** makes his steps longer behind all five sticks (2.01 m for 1.84 behind the wild one) and his
  first second no better: he does not follow what he cannot do.
- **ALL OF THE PUSH** makes him lean on it: judged with half, as everybody, he makes less of the first second than any
  other trial.
- **HALF AS MUCH PUSH, AND HE PUSHES OFF HARDER HIMSELF**: the eighth is the quickest of all behind each of the four
  sticks, though what he is lent as he learns, 0.05 of his weight for each missing m/s, is half of last night's. The
  price is again his feet: 235 falls for the seventh's 157, and now behind the gentle stick too, where 8 of 32 fell.

THE EIGHTH GOES IN, and stands exactly on both bars: 2.0 points over the seventh, 1.4998 times its falls. Two narrow
steps make a wide one: beside the second trial he is 4.3 points quicker and falls 2.1 times as often. What speaks for it
beside the rule is what a short trial can foretell, seen last night: the trial that was chosen then fell every 920, 447,
191 and 799 s after 120 rounds, and four hours later not one of 128 fell; but its first seconds, -1 and 21 % where a run
is turned back and where the facing is held, stayed as they were, -1 and 20. So the quicker one is taken, and the hours
are for his feet.

THE WAY BACK, written before the night ran: if at half past three he falls more often than last night's quick walker,
the second run gets half of the push again.

## Stopped at 0:14, and why

The night began at 23:36 with the eighth trial's recipe. Judged at 0:09, after half an hour (round 1,440), he was the
quickest of all, 47.3: 59, 42, 42 and 46 %. And he fell 520 times, once every 20, 12, 9, 39 and 5 s behind the five
sticks, where the trial had fallen 235 times and last night's quick walker 77. His steps had got shorter, 1.39 m for
2.04 behind the wild stick, and his work was 12 to 15 J for each kilogram and metre, for 6 to 12. In his own lessons he
fell as often at the end as at the beginning. So the hours were not for his feet, and what is written above about it is
wrong.

WHAT WENT WRONG was looked for with more trials of 120 rounds, from last night's walker and judged as the others. The
rule for them, written before the first was read: the night goes on with the quickest of those that fall no more often
than the second trial, 110 times; if none does, with the one that falls least of those quicker than the second.

| Trial | What is new | its number | falls | behind the wild stick: the speed asked, once under way, and his steps |
|---|---|---|---|---|
| `try_8_less_push` | the recipe that was stopped, after 120 rounds | 42.0 | 235 | 93 %, 1.80 m |
| `try_9_worth` | the eighth, and a moment on his feet is worth 10, not 4.5 | 37.3 | 255 | 92 %, 1.79 m |
| `try_11_gentle_pull` | the eighth, his hips pulled a third as hard, and a moment is worth 7.5 | 36.0 | 132 | 94 %, 1.90 m |
| `try_13_half_a_second` | the eighth, and the last half second of each round is played and not taught | 41.8 | 287 | 90 %, 1.74 m |
| `try_16_leaders_speed` | the thirteenth, and his hips are pulled to his leader's speed of that moment | 39.5 | 213 | 98 %, 1.99 m |

1. NOT WHAT A MOMENT ON HIS FEET EARNS HIM. Each decision earns `beta` less its cost, and never less than nothing; a
   fall loses him all that he would still have earned (`robot_dynaflow.ChunkTerms`). `beta` is 4.5, chosen when a moment
   cost him about 1. By the trainer's own lines a moment cost last night's walker 0.8 at the end of his night and earned
   3.7; in the stopped run it cost 6.8 and earned 1.7, and 45 of 100 earned nothing. So a fall cost him half. But worth
   twice as much, he falls as often and is slower.
2. NOT WHAT A ROUND DOES NOT SEE. It is 1.1 s long, and whoever loses his balance is down four or five tenths later: a
   fall after its end is never held against the choices before it. But with the last five of its eleven chunks left out
   of the lesson (`untaught_chunks`) he falls as often.
3. IT IS THE HARD PULL TO THE SPEED ASKED. That speed is there at once, and no body has it: whatever he does, the pull
   goes on, and what gives way is his balance. Pulled a third as hard, he falls half as often. Pulled as hard to his
   leader's speed, which a body reaches by steps, he falls a quarter less often than the thirteenth, holds the speed
   once he has it, and keeps his long steps. The plan had said so on Dec 23 (`../../../../src/notes/robotgpu_plan.md`,
   4.22): a pull on his hips' speed cures his drift, and he falls more where a run is turned about.

By the rule the sixteenth goes into the night, with two changes for which the pairs above speak: every chunk is taught
(the thirteenth brought nothing beside the eighth), and he gets half of the push (the seventh fell 157 times, the eighth
235).

## What the night played next, from 0:39 to 1:15

`01_quicker.zon`. What is new in it beside last night's quick run:

| In the recipe | last night | tonight | |
|---|---|---|---|
| `task.stream.player.most_speed` | 4.5 | 7 | m/s, the most that the stick asks for |
| `task.stream.balance.most_acceleration` | 5.92 | 12 | m/s², how quickly his leader changes speed |
| `task.stream.balance.help_share_per_speed` | 0.1 | 0.2 | of his weight for each missing m/s: his leader's push |
| `task.stream.pushes_share` | 1 | 0.5 | how much of that push he gets himself: as much for each m/s as last night |
| `aux.root_velocity` | 1 | 3 | how hard his hips are pulled to his leader's speed |

## Stopped again at 1:15: a recipe finds its balance in some hundred rounds

Judged after 480 rounds: 39.8, 209 falls. After 1,440: 37.8, 237. So the hours did not move him either way, and by the
way back that was written before the night the recipe was given up. Last night's quick run, whose networks were judged
anew, says the same: over three hours its first seconds stayed where they were, and leaving the keys out it fell 8, 17,
8, 13 and 12 times; 4 times only 1,100 rounds after its learning rate had fallen to a tenth. WHAT A RECIPE CAN DO SHOWS
WITHIN HALF AN HOUR, AND WHAT MENDS THE FEET IS THE RATE's FALL. So the hours belong to trials of the recipe, and the
rate falls early.

| Trial | What is new | its number | wild | turned back | facing held | keys | falls | without the keys |
|---|---|---|---|---|---|---|---|---|
| `try_17_far` | the second, and the pull on his hips grows up to a gap of 1.5 m/s, not 0.5 | 40.0 | 59 % | 26 % | 35 % | 40 % | 138 | 39 |
| `try_18_far_leader` | the same, but pulled to his leader's speed of that moment | 35.8 | 58 % | 20 % | 27 % | 38 % | 114 | 30 |
| `try_21_feet` | the seventeenth, and feet that slide cost five times as much | 36.5 | 53 % | 21 % | 33 % | 39 % | 145 | 41 |
| `try_22_small_steps` | the seventeenth, and the learner's step is half as long | 38.0 | 57 % | 22 % | 35 % | 38 % | 85 | 30 |
| `try_23_far_and_pace` | the seventeenth, and the takes play 40 % faster | 37.8 | 56 % | 22 % | 36 % | 37 % | 135 | 44 |

- **PULLED HARD FAR AWAY, GENTLY NEAR IT** (the seventeenth). What his hips' speed costs grows with the square of the gap
  up to `root_velocity_bound`, and past it in a line. So the pull is a spring near the speed asked, and far from it no
  stronger than twice the weight times the bound. Three times the weight (the seventh) had made both harder, also the
  spring that he feels in every step, for his hips swing by a third of a metre a second within each. Three times the
  bound pulls as hard from far away and leaves him his swing: the seventh's 40.0 again, 138 falls for its 157.
- **HALF THE LEARNER's STEP** (the twenty-second). His choices swing about the best ones by the length of that step.
  With `simulator_gradient.target_step` 0.04 for 0.08 every part of his cost is lower after 120 rounds, he falls as
  seldom as last night's walker, and he is 5.5 points quicker than it. The best trade of all, so the night goes on with
  it (`03_small_steps.zon`, from 1:43).
- **FEET THAT MAY NOT SLIDE** slide less, by a tenth to a fifth, and he pays for it with speed and shorter steps.
- **TAKES 40 % FASTER** bring nothing here either.

## Stopped a third time at 2:10: at the full rate he drifts

`03_small_steps.zon` from the twenty-second's network, judged by the same examiner:

| Round | its number | falls | without the keys | the gentle stick: a step | work a kilogram and metre | the spring of a leg on the floor |
|---|---|---|---|---|---|---|
| 0, the twenty-second trial's | 38.0 | 85 | 30 | 1.76 m | 7.1 J | 6.3 Hz |
| 480 | 44.5 | 174 | 47 | 1.63 m | 8.5 J | 6.9 Hz |
| 960 | 44.3 | 305 | 174 | 1.31 m | 10.8 J | 7.7 Hz |

He is no quicker after twenty minutes than after ten, and falls almost twice as often: short quick steps, as in the first
run that was stopped. THE TRAINING DOES NOT SEE IT. Its own falls stay where they were, 14 a round and then 13, for its
players ask mostly for what he cannot do anyway: three of their twenty rows, straight on, turned and turned back at 4.9
to 7 m/s, are fallen in every ten seconds from the first round to the last, and half of all draws go by falls. The
length of a step of the learner's is fixed, whatever the slopes are, so what the lesson does not hold it carries about.

DOES A FALLING LEARNING RATE BRING HIM BACK? The twenty-eighth trial (`try_28_settle.zon`) went on from round 480 for 24
minutes, the rate falling to a tenth in its first 21:

| Round | the rate | its number | falls | without the keys | the gentle stick: a step | the spring of a leg on the floor |
|---|---|---|---|---|---|---|
| 0, the third recipe's 480 | whole | 44.5 | 174 | 47 | 1.63 m | 6.9 Hz |
| 240 |  | 45.3 | 201 | 93 | 1.56 m | 6.8 Hz |
| 480 | half | 47.3 | 258 | 131 | 1.54 m | 7.1 Hz |
| 960 | a tenth | 46.8 | 207 | 114 | 1.50 m | 7.5 Hz |
| 1,200 | a tenth | 48.8 | 184 | 89 | 1.51 m | 7.6 Hz |

IT DOES, AND HE GETS QUICKER BY IT. At half the rate he still drifts, only slower. Once the rate is at its tenth he falls
less and less, in the training too, 12 times a round, then 9, and it was still going down when the trial ended. His first
second is the highest of the night, 48.8 where his leader makes 54, and turned back he is as quick as his leader. His
weak places: a fall every 8 s behind the game's keys, every 20 s turned back, every 41 s behind the wild stick.

So what makes him drift is what the learner's steps carry about, and a full rate for hours does harm. A twenty-ninth
trial (`try_29_low_rate.zon`: on from here at a tenth of the rate, forty minutes) was begun beside the run on the land and
ended after 28 rounds: two trainers do not fit on his laptop's card, 4.1 of its 8 GB each. Its rounds took 6 to 9 s and
the other's twice as long as alone. It waits for another night.

So a recipe is not judged once but twice, some hundred rounds apart, and what counts is what the second says beside the
first.

## The bars of the night, written before it ran

The last network of each run, judged by the examiner, 32 characters, beside last night's quick walker judged so too:

1. HE IS QUICKER if he closes half of the way between last night's quick walker and his leader, in the first second,
   behind the wild stick, the run turned back, the facing held and the keys.
2. HE KEEPS A GAME'S SPEEDS if behind the keys he goes at 90 % or more of the speed asked, once under way.
3. HE STAYS UP if he falls no more often than last night's quick walker.
4. HE HAS LOST NOTHING if behind last night's own judge his first seconds are 92, 50, 1 and 25 % or more, and his steps
   as long.

What his limbs work and how much they tremble is read and said, but has no bar tonight: Simon asked for acceleration.

## Light flywheels: why he lands so hard, and a body that does not

In the game he comes down hard: at its walk the floor stops him with 4.6 to 5.1 times his weight within the first
sixtieth of a second, at its run with 6.3 to 6.9; a runner feels 2 to 3. The reason is his body, not his network. In
every axis of every ball joint turns a flywheel of 2 kg m² (`robot_geno.standing_armature`), put there so that the servo
can hold him: a joint's torque is what its whole inertia needs for the acceleration its spring asks for. But whoever
bends a knee turns the flywheel too, and so his leg meets the floor as a pole does. By hand, two bones, 60 kg, a knee
bent by 20 degrees and a foot that meets the floor at 1 m/s: 6.4 times his weight with these flywheels, 3.3 with a
twentieth of them.

A recipe can now say how his joints are driven (`Recipe.drive`: how heavy the flywheels are, how fast the springs swing),
the policy's file keeps it, and the judges, the lab and the game's walker build that body. LAST NIGHT's NETWORKS IN SUCH
BODIES, UNTRAINED FOR THEM, in the game's setting (three networks, 567 s each: the game's own of the twentieth night,
last night's quick one and its first):

| Flywheels, springs | the first blow at the walk, weights | at the run | the force pulls, weights | from the capsule |
|---|---|---|---|---|
| 2 kg m², 20 Hz: as it was | 5.1, 4.6, 4.5 | 6.7, 6.3, 6.9 | 1.20, 1.24, 1.27 | 7.8, 7.9, 7.7 cm |
| 1, 37.5 Hz | 3.7, 3.2, 3.2 | 4.5, 5.3, 6.1 | 1.21, 1.22, 1.27 | 7.9, 7.8, 7.9 cm |
| 0.5, 60 Hz | 3.0, 2.4, 2.5 | 3.9, 4.6, 5.6 | 1.22, 1.26, 1.27 | 8.0, 7.7, 7.8 cm |
| 0.5, 36.4 Hz | 2.7, 2.3, 2.4 | 3.2, 4.5, 5.4 | 1.24, 1.28, 1.33 | 7.7, 7.5, 7.3 cm |
| 0.25, 92 Hz | 2.0, 1.7, 2.1 | 2.7, 3.4, 4.5 | 1.26, 1.28, 1.34 | 7.6, 7.6, 7.6 cm |

- **HE LANDS HALF AS HARD** with a quarter of the flywheels, and the springs must be quicker for it: with the old 20 Hz
  his joints are too weak and the force carries him, with 1.28 to 1.44 of his weight.
- **THE FORCE PULLS AS MUCH AS BEFORE.** So the blow under his feet is not what it pulls against, as had been thought.
- **BY HIMSELF HE HAS TO LEARN THE LIGHT BODY.** On the judge's courses, without the game's force (the game's takes, 8
  characters), last night's quick walker falls behind the run turned back every 200 s in his own body, every 83 s with 1
  kg m², every 81 s with 0.5 and 36.4 Hz, every 21 s with 0.5 and 60 Hz: his joints tremble more, for the heavy
  flywheels had also smoothed what his network asks. So the trial (`try_24_light.zon`) takes 0.5 and 36.4 Hz.

## What else the force in the game pulls against

Eighteen networks are pulled by 1.18 to 1.27 of his weight in the game's setting, the quick ones and the slow ones, in a
heavy body and in a light one. What does change the pull (private builds, the same three networks):

| The capsule speeds up by at most | 90 % of the run's speed after | pulled on level land | on stairs and hills |
|---|---|---|---|
| 30 m/s², the game's | 0.25 s | 1.13 | 1.29 |
| 20 |  | 1.20 | 1.31 |
| 12, the leader's of these lessons | 0.47 s | 1.15 | 1.21 |
| 8 | 0.7 s | 1.02 | 1.15 |
| 5 | 1.1 s | 0.90 | 1.07 |

- **A SLOWER START** helps from 8 m/s² down, by a tenth, and by a fifth at 5; a light body changes these by 0.05 at most.
- **A WEAKER FORCE** does not: at most one weight in place of four, and he is pulled by 1.08 to 1.11 (for 1.21 to 1.25),
  but 21 to 22 cm from the capsule in place of 8. Main's own test (`networks measured`, 945 s each: the game's network,
  last night's quick one, the seventeenth and the twenty-second trial, the third recipe's round 480).
- **A FREE PLAY** of 5 cm and 0.8 m/s, within which the force does nothing: 1.07 for 1.20 on all of it, 8.3 cm for 7.9.
- Main's own test with the game's present network in a light body: 0.5 kg m² at 60 Hz 1.22 and 7.9 cm, at 36.4 Hz 1.24
  and 7.7 cm, in its own body 1.21 and 7.9 cm. So the light body can come into the game before any new network does.

## The second half of the night: onto the land

The game still plays the network of the twentieth night, for that one knows the land. Played in the game's own setting
(`robot_walker.zig`'s measuring test: 189 s of level land, stairs and hills at its walk and its run, its force 4 weights
at most), last night's two do no better, though on a flat floor, by themselves, they fall far less often:

| Network | from the capsule | the force, of his weight | by himself, down |
|---|---|---|---|
| the game's, night 20: knows the land | 7.9 cm | 1.20 | 25 % of the time |
| last night's first, `01_balance` | 7.7 cm | 1.29 | 20 % |
| last night's second, `02_quick` | 7.9 cm | 1.25 | 22 % |

(From main 7d324c5, where the game's capsule speeds up by at most 30 m/s² and the force lifts him with a fifth of its
strength on the land. With all of it, at 903efd7: 1.52, 1.63 and 1.59 of his weight; without the capsule's limit, an hour
before that: 1.57, 1.68 and 1.71.)

So the second half (`02_on_the_land.zon`, planned from half past three; played as `05_on_the_land_light.zon`, in the
light body; `04_on_the_land.zon` is the same in the heavy one) takes the walker onto hills of cubes. Both have the first
trial's lesson and not the third recipe's: his hips are pulled to his leader's speed, as last night, for whoever is
pulled to the speed asked at the full rate has drifted each time. And nobody asks for more than 6.5 m/s, for the game asks for 6.16. The
steps under him grow from nothing, as fast as he keeps his feet (`robot_stream.Growth`), a quarter of the characters stay
on the flat floor, and the speeds, the leader and the push are the first half's. HE HAS NEVER BEEN TOLD HOW THE GROUND
LIES: his network gets the 35 inputs for it with weights of 0 (`Run.groundUnseenBy`), so that he begins as the walker he
is, and learns what they are good for.

HOW IT WENT. From 2:37 `05_on_the_land_light.zon`, in the light body, from the twenty-second trial's network. Judged on the
flat floor, in its own body:

| Round | its number | falls | without the keys | the gentle stick: a step | the land: highest step, down in a round on it and on the flat floor |
|---|---|---|---|---|---|
| 0, the twenty-second trial's, in the heavy body | 38.0 | 85 | 30 | 1.76 m |  |
| 480 | 34.5 | 76 | 23 | 1.92 m | 14 cm, 13.4 %, 4.3 % |
| 960 | 35.0 | 105 | 33 | 1.80 m | 18 cm, 13.0 %, 4.5 % |

- **HE LEARNS THE LIGHT BODY IN TEN MINUTES**, with longer steps than any walker of the night and the fewest falls.
- **PULLED TO HIS LEADER'S SPEED HE KEEPS HIS BALANCE** and loses three points of his first second, as in the trials.
- **THE LAND HANGS**: 19 cm at round 296, and between 15 and 19 for the seven hundred rounds after it. At the same height
  fewer go down than at first, 12.5 % for 15.8, so he learns, slowly.

BY HIMSELF ON REAL LAND, the examiner's hills (`--course-ground`, 16 characters, half the push, nobody else holds him), a
fall every so many seconds behind the gentle stick, the wild one and the game's keys:

| Steps of | the land's walker, round 1,106 | the twenty-second trial's: sees no ground | the game's own, night 20 |
|---|---|---|---|
| 33 cm, the game's | 6.7, 5.5, 4.2 s | 5.9, 4.3, 3.7 s | 7.2, 5.4, 3.7 s |
| 17 cm | 9.6, 10.4, 6.1 s | 7.4, 5.7, 4.5 s | 12.0, 8.8, 4.1 s |
| 8 cm | 65, 48, 7.2 s | 24, 16, 6.3 s | 26, 6.8, 5.6 s |

ON THE GAME'S STEPS NOBODY WALKS BY HIS OWN BALANCE, whatever he was taught. In the game nobody goes down on the same
steps, for there the force holds him with up to four times his weight. Twenty-five minutes on the land have made him the
best on low steps, and no better than the others on the game's.

At 3:05 it was ended for `06_quick_on_the_land.zon`, which begins from its last network, on the same land and in the same
body: the lesson that made him quick, ten minutes at the full rate, and by half an hour the rate is at its tenth and
stays there. The risky step early in the night, with the way back at hand.

WHY HIS STEPS GET SHORT. After its ten minutes at the full rate he was quicker, 41.0 for 35.0, and all the rest was worse:
230 falls for 105, a step of 1.42 m behind the gentle stick for 1.80. The steps of the night's walkers behind that stick:

| His hips are pulled to | after 120 rounds | later |
|---|---|---|
| his leader's speed | 1.73, 1.78, 1.84 m (trials 1, 16, 18) | 1.91, 1.65 (the second recipe at 480 and 1,440), 1.92, 1.80 (the land's) |
| the speed asked | 1.30 to 1.76, 1.62 in the mean (fourteen trials) | 1.27 (the first recipe), 1.63, 1.31 (the third), 1.51 (its settled one), 1.42 (the land's) |

Everybody's hips speed up and slow down within each step, a leader's by 0.2 m/s. The speed asked has no such swing, so
whoever is held to it pays for each step he takes, and least for small quick ones. So the pull got a FREE PLAY
(`AuxWeights.root_velocity_free`): while his leader goes within half a metre a second of what is asked, he is pulled to
his leader's speed, swing and all; else toward what is asked, to half a metre a second before it. `07_free_play.zon` is
`06_quick_on_the_land.zon` with that one line more, from the same network. ON THE FLAT FLOOR, IN THE LIGHT BODY:

| Round | `06`: its number, falls, a step | `07`, with the free play |
|---|---|---|
| 480, the full rate | 41.0, 230, 1.42 m | 38.5, 164, 1.86 m |
| 960, half of it | 41.3, 261, 1.49 m | 40.5, 291, 1.64 m |
| 1,440, a tenth |  | 41.5, 236, 1.61 m |
| 1,920, a tenth |  | 41.5, 192, 1.72 m |

It explains the steps and not the falls. WHERE THE FALLS COME FROM, asked of the examiner alone: the same networks once
with no noise to begin a chunk from, and once handed their leader's chunk, as the game does with everybody whom its force
holds (`robot_lab.ChunkShow.setHelp`):

| Network | from noise, as he is judged | without the noise | handed his leader's motion |
|---|---|---|---|
| the twenty-second trial's | 85 falls | 109 | 88 |
| `07` at 480 | 164 | 157 | 139 |
| `07` at 960 | 291 | 277 | 178 |
| `07` at 1,920, its last | 192 |  | 143 |

Not from the noise. What he makes up by himself is what gets worse, and what he does with his leader's motion in hand
much less, 44 falls and then 70 without the keys, for 61 and 164. In the lessons he is never alone in that way: a chunk
is handed to him whole or lies somewhere between the noise and his leader's. So they do not see it.

SO THE GAME'S WALKER IS TAUGHT WHAT THE GAME DOES WITH HIM, `09_the_games_walker.zon`: eight chunks of ten handed to him
in place of two; his hips pulled to his leader's speed, as in `05`; and the quick start comes from the leader, who speeds
up by up to 20 m/s² and with 0.3 of its weight. Of that push he gets a third, as much as before. It begins from `05`'s
last network at 4:18, and from here on every walker is judged both ways, from noise and handed.

HOW IT WENT, handed his leader's motion and behind the examiner's leader, on the flat floor; and in the game's own
setting (main's test `networks measured`, at most 4 weights, 945 s):

| Round | its number | falls | without the keys | a step | the force pulls, weights | from the capsule | his pose from his leader's |
|---|---|---|---|---|---|---|---|
| the land's walker, where it began | 31.3 | 124 | 37 | 1.67 m |  |  |  |
| 480 | 31.5 | 104 | 28 | 1.67 m |  |  |  |
| 960 | 30.5 | 108 | 23 | 1.69 m | 1.17 | 7.6 cm | 14.9 cm |
| 1,920 | 31.0 | 70 | 13 | 1.66 m | 1.21 | 7.7 cm | 15.0 cm |
| 2,880, its last, an hour | 32.0 | 30 | 5 | 1.68 m | 1.23 | 7.5 cm | 15.1 cm |
| the game's own, night 20 |  |  |  |  | 1.21 | 7.9 cm | 13.6 cm |

- **NO DRIFT**, for the first time tonight at the full rate, and he falls ever less. HE IS THE STEADIEST OF THE NIGHT BY
  FAR: at the end every 1,919, 942, 790 and 799 s behind the four sticks without the keys, and every 32 s behind the
  keys, where nobody before him stayed up for more than 15.
- **THE QUICK START DID NOT COME WITH HIS LEADER's POSES.** Behind the leader he learned from, who makes 52 % of the
  way in the first second after a run turned back, he makes 6; the land's walker, who never saw that leader, makes 11.
- **ON LOW STEPS HE WALKS BY HIMSELF**, handed his leader's motion. A fall every so many seconds behind the gentle stick,
  the wild one and the game's keys:

  | Steps of | he, at 960 | at 2,880 | the game's own |
  |---|---|---|---|
  | 33 cm, the game's | 8.4, 5.4, 5.2 s | 8.7, 6.4, 4.9 s | 11.5, 4.3, 3.5 s |
  | 17 cm | 14.7, 13.5, 6.3 s | 31.7, 18.8, 8.5 s | 12.3, 5.2, 3.7 s |
  | 8 cm | 207, 78, 12.1 s | 225, 197, 13.6 s | 20.3, 6.4, 4.2 s |

  And behind the keys he keeps up better: 86 to 90 % of the speed asked, the game's own 59 to 69 %.
- **BESIDE HIM, HANDED THEIR LEADER'S MOTION TOO**, a first second and a fall every so many seconds:

  | Walker | number; falls; without the keys | gentle | wild | turned back | facing held | the keys |
  |---|---|---|---|---|---|---|
  | last night's quick one | 31.8; 123; 28 | 87 %, 442 s | 54, 159 | 8, 87 | 32, 391 | 33, 8.4 |
  | the night's quickest, `try_28` at 1,200 | 41.0; 157; 65 | 88 %, 297 s | 59, 46 | 26, 49 | 37, 799 | 42, 8.7 |
  | the game's walker at 2,880 | 32.0; 30; 5 | 89 %, 1,919 s | 53, 942 | 9, 790 | 30, 799 | 36, 32 |

  Last night's loses its quick start with somebody else's motion in hand, and falls more often than with its own (77).
  The night's quickest keeps most of his.
- **THE FORCE PULLS HIM AS BEFORE**, and the measure has chance in it: 1.17, 1.21 and 1.23 for three rounds of one run
  that only became steadier. So two networks that differ by less than 0.05 there do not differ, and twenty networks,
  1.17 to 1.27, are one.

SO HE IS TAUGHT INSIDE THE GAME's FORCE, `11_inside_the_games_force.zon`. Whatever he is taught without it leaves the
pull where it was, for no lesson had ever asked about it. Three things are new in the lessons, and all three are the
game's:

1. THE FORCE TAKES HIM ALONG (`task.stream.taken_along`): his hips after his leader's with up to 4 weights, turned as
   they turn, and half of his joints' aim his leader's. It goes backwards with the physics
   (`robot_track.Help.giveBackward`), so he is told what each of his choices does to it.
2. EACH PULL HAS A PRICE (`aux.pull`), its square as a share of his weight, and past half of his weight in a line.
3. HIS LEADER STARTS LIKE THE GAME's. In the game the leader does not keep his balance at all, he goes where the
   capsule goes, by up to 30 m/s². So here 30 for 20, half of its weight for each missing m/s, and he gets nothing of
   that push.

HOW IT WENT, from the last network of the game's walker, at the full rate:

| Round | in the game's force, 4 weights | 1 weight | by himself, handed his leader's motion |
|---|---|---|---|
| where he began | pulled by 1.23, 7.5 cm away, pose 15.1 cm from his leader's | 1.09, 22.1 cm | 30 falls, 5 without the keys |
| 480 | 1.14, 7.0 cm, 16.1 cm | 1.07, 21.5 cm | 2,500, 2,193 |
| 960 | 1.08, 7.0 cm, 16.2 cm | 1.04, 20.7 cm | 3,509, 3,128 |
| the game's own, night 20 | 1.21, 7.9 cm, 13.6 cm | 1.09, 21.5 cm | |

- **THE PULL FALLS, FOR THE FIRST TIME**: by 0.15 of his weight, seen at two rounds, and most of it straight on, where it
  went from 0.90 to 0.72. In the lessons its eased square went from 0.56 to 0.31. A price on the thing itself does what
  no speed, no push and no land had done.
- **HIS FEET DO NOT SLIDE LESS IN THE GAME.** In the lessons what their sliding costs fell to a third, from 1.29 to 0.42.
  In the game's setting they slide at 132 cm/s, the game's walker's at 125, and those of the game's own network at 89.
- **AND HE HAS UNLEARNED TO KEEP HIS BALANCE**, in ten minutes: without the force he falls every two or three seconds. The
  force also turns him, by a spring of 10 Hz, and that had no price: it holds him upright for nothing.

A WEAK FORCE IS ENOUGH, asked of the examiner with the trainer's own `--course-help` (his leader speeds up by 12 m/s²; no
share of his joints, no push, 16 characters). ON THE FLAT FLOOR, five sticks:

| Walker | at most | first second of the four hard sticks | who fell | the force used, of his weight |
|---|---|---|---|---|
| the game's walker, 2,880 | a quarter of his weight | 30.0 | nobody of 80 | 24 to 25 % |
| | his weight | 50.5 | nobody | 43 to 80 % |
| | four times his weight | 52.8 | nobody | 45 to 104 % |
| the game's own, night 20 | a quarter | 24.0 | a fall every 7 to 45 s | |
| | his weight | 39.5 | a fall every 17 to 41 s, two sticks none | 74 to 88 % |

ON HILLS OF 33 CM, a fall every so many seconds behind the gentle stick, the wild one and the keys:

| At most | the game's walker, 2,880 | taught inside the force, 480 and 960 | the game's own |
|---|---|---|---|
| nothing | 8.7, 6.4, 4.9 | | 11.5, 4.3, 3.5 |
| a quarter of his weight | 80, 23, 11 | 74, 40, 22 and 79, 35, 24 | 24, 7, 6 |
| half | 99, 50, 16 | 209, 58, 28 | 35, 9, 6 |
| his weight | 75, 48, 26 | 128, 109, 58 and 175, 104, 29 | 45, 10, 10 |

SO THE LAST LESSON, `12_half_by_themselves.zon`: a force of at most his weight, for at a start that is not enough and he
has to push; and it takes only every second twenty of them along (`Help.taken_share`), the others go by themselves as in
`09`. One network plays both and is not told which. It begins from `09`'s last network again.

HOW IT WENT, handed his leader's motion:

| Round | flat floor: its number, falls, without the keys | hills of 33 cm, his weight at most: gentle, wild, keys | the game's setting: pulled, feet slide |
|---|---|---|---|
| the game's walker's last, where he began | 32.0, 30, 5 | 111, 54, 21 s | 1.19, 125 cm/s |
| 480, the full rate | 31.0, 85, 25 | 243, 113, 27 s | 1.19, 131 cm/s |
| 960, the full rate | 30.0, 94, 34 | 928, 99, 31 s | 1.16, 118 cm/s |
| 1,920, the rate just falling | 29.5, 110, 34 | 619, 162, 26 s | 1.13, 119 cm/s |

- **THE HALVING KEEPS HIS BALANCE** where 11 lost it in ten minutes, though he falls a third more than `09` at his age.
- **A WEAK FORCE IS ALL HE NEEDS ON THE GAME'S STEPS**: with his weight at most he falls every few minutes behind a stick.
- **THE PULL SINKS SLOWLY**, and his own start comes slowly, for at every start a force of at most his weight stands at
  its limit, and what stands still costs the same whatever he does. `11`, inside the whole force, had a start (below).

SO THE LAST HOUR, `13_half_in_the_whole_force.zon`: the same with the game's limit of four times his weight, from this
one's last network, from 6:52 on, its rate falling from 7:19 to 7:40. Its bars, written before: with his weight at most
and he in the lead a first second of 54 %, with half of it 38; pulled by at most 1.12 as the game holds him; at most 25
falls without the keys.

| Round | flat floor: its number, falls, without the keys | he leads, his weight at most: the first second | the game's setting: pulled, feet slide |
|---|---|---|---|
| 480 | 29.0, 119, 39 | 53 % | 1.13 |
| 960, the rate begins to fall | 30.5, 91, 26 | 52 | 1.11, 114 cm/s |
| 1,920, at a tenth of the rate | 29.8, 92, 30 | 50 | 1.15, 130 |
| 2,960, his last | 30.5, 82, 21 | 50 | 1.18, 146 |

- **HE IS THE BEST OF THE NIGHT ON THE GAME'S STEPS**, helped by at most his weight. At his end a fall every 624, 219
  and 57 s behind the gentle stick, the wild one and the keys, `12`'s last 619, 162 and 26, `09`'s 111, 54 and 21, the
  game's own 45, 10 and 10.
- **HE STARTS NO BETTER, AND THE PULL STAYS.** So of his bars the falls alone are met. A start of his own and a balance
  of his own did not come together in an hour: `11`, all of them inside the whole force, had the one, `09`, all of them
  by themselves, the other.

## What makes the force in the game weak: who leads

A game's capsule speeds up by up to 30 m/s², and the body has to be where the capsule is. Shoes push it along by about
its weight, 10 m/s². So the rest is the force's, however well he walks, and no training can take it away. But the game
has a second order for the two (`robot_walker.Settings.leads_share`): at 1 the capsule goes where his body goes, and the
keys only tell him where to.

The game's own network in the game's setting, 945 s a row (main's test `networks measured`, and a private grid of the
same). THE FIRST SECOND is what the player gives for it: of what each new wish asks for in its first second, how much of
the way the capsule makes, and the camera with it.

| At most | he leads by | the first second | the force pulls, of his weight | from the capsule | his feet slide |
|---|---|---|---|---|---|
| 4 weights, as the game does | 0 | 82 % | 1.21 | 7.9 cm | 89 cm/s |
| | 0.25 | 78 | 1.09 | 6.6 | 83 |
| | 0.5 | 73 | 1.01 | 6.5 | 80 |
| | 0.75 | 71 | 0.97 | 7.5 | 75 |
| | 1 | 71 | 0.98 | 8.5 | 79 |
| 2 weights | 0.25 | 75 | 1.03 | 8.2 | 80 |
| | 0.5 | 69 | 0.97 | 6.4 | 76 |
| | 0.75 | 67 | 0.93 | 7.1 | 75 |
| | 1 | 66 | 0.92 | 8.4 | 73 |
| his weight | 0 | 82 | 1.09 | 21.5 | 88 |
| | 0.25 | 63 | 0.86 | 18.6 | 71 |
| | 0.5 | 54 | 0.76 | 9.6 | 67 |
| | 0.75 | 50 | 0.74 | 6.4 | 63 |
| | 1 | 49 | 0.74 | 7.5 | 64 |
| half of it | 1 | 31 | 0.49 | 6.4 | 55 |

- **HALF A LEAD IS WORTH IT**: 9 points of the first second for a fifth of the pull. A whole one gives no more.
- **A SLOWER CAPSULE IS NOT**: the keys leading, 25, 20, 15 and 12 m/s² for 30 make 81, 78, 73 and 69 % and leave the
  pull at 1.20, 1.20, 1.13 and 1.12. Half a lead makes the same 73 % with 1.01.
- **A WEAK FORCE NEEDS HIM IN THE LEAD.** With his weight at most and the keys in the lead he is 22 cm behind; in the lead
  he is as near as ever.

A FREE PLAY IN THE PULL (`robot_track.Help.rest_metres`, `rest_speed`): so near his place, and so nearly as fast as his
leader, the force does nothing; past that it pulls for what is past it. For in each step everybody's hips speed up and
slow down, and no two in the same moment. The same network, 945 s a row:

| At most | he leads by | the free play | the first second | the force pulls | from the capsule |
|---|---|---|---|---|---|
| 4 weights | 0 | none, as the game does | 82 % | 1.21 | 7.9 cm |
| | 0 | 5 cm, 0.4 m/s | 82 | 1.07 | 8.9 |
| | 0 | 5 cm, 0.8 m/s | 82 | 1.01 | 10.0 |
| | 0 | 10 cm, 1.2 m/s | 82 | 0.99 | 12.0 |
| | 0 | 15 cm, 1.6 m/s | 82 | 0.97 | 13.8 |
| 2 weights | 0.25 | 5 cm, 0.8 m/s | 73 | 0.85 | 9.5 |
| | 0.5 | 5 cm, 0.8 m/s | 66 | **0.76** | 6.0 |
| | 0.5 | 10 cm, 1.2 m/s | 62 | 0.72 | 6.9 |

So with a free play, at most twice his weight and half the lead his, he is pulled as little as with his weight at most
and all of the lead, and the player makes 66 % of his first second for 49.

THE FORCE ALSO TURNS HIM, by a spring of 10 Hz on his hips, and nobody had measured how hard: as his own weight would on
a lever of 0.79 m. What a softer one leaves of him, 567 s a row, the keys leading, at most 4 weights (low: his head is
under a metre):

| The turn's spring | the game's own: turned by, his pose from his leader's, low | last night's quick one |
|---|---|---|
| 10 Hz, as the game does | 0.79 m, 13.7 cm, 0.0 % | 0.85 m, 15.2 cm, 0.0 % |
| 6 | 0.69, 14.2, 0.1 | 0.75, 15.5, 0.0 |
| 4 | 0.62, 15.5, 0.4 | 0.66, 16.1, 0.0 |
| 3 | 0.59, 17.5, 1.1 | 0.63, 17.6, 0.2 |
| 2 | 0.66, 27.7, 19.3 | 0.62, 23.6, 4.8 |
| 1.5 | 0.59, 36.3, 35.6 | 0.69, 37.3, 31.7 |

At 4 Hz he is as upright as at 10. At 2 he has to stand up by himself.

THE WAY OF HOLDING HIM THAT IS WORTH TAKING, all of it together: at most twice his weight, the free play, half the lead
his, the turn at 4 Hz. Beside it his joints: in the game half of their aim is his leader's (`Help.joints_share`), and one
could think that a balance of his own shows only once they are his own. 567 s a row, the game's own network:

| The turn's spring | half of his joints' aim his leader's, as the game does | a quarter | none |
|---|---|---|---|
| 10 Hz | turned by 0.67 m, pose 13.1 cm away, feet 74 cm/s, low 0.0 % | 0.81, 18.4, 96, 0.0 | 0.99, 26.1, 111, 0.2 |
| **4** | **0.50, 14.1, 76, 0.0** | 0.62, 19.9, 103, 0.1 | 0.73, 27.5, 120, 3.8 |
| 2 | 0.54, 22.9, 106, 6.5 | 0.64, 31.8, 144, 21.9 | 0.47, 30.4, 109, 11.1 |

- **THE TURN AT 4 HZ COSTS NOTHING**: the pull stays at 0.76, he at 6 cm. Pull and turn are both 37 % less than as the
  game holds him today, 1.21 and 0.79 m.
- **HIS JOINTS KEEP THEIR HALF.** With less of it he is no more upright, his feet slide more, and the force has more to
  mend. Last night's quick one the same: low 3.0, 4.6 and 2.4 % at 2 Hz.
- **A SLOWER CAPSULE SAVES NOTHING HERE EITHER.** At most 30, 25, 20 and 15 m/s²: the first second 65, 63, 60 and 57 %,
  the pull 0.76, 0.78, 0.80 and 0.72, and one play more or less is worth 0.04.
- **A QUARTER OF THE LEAD** in place of a half: 74 % of the first second, pulled by 0.83, 8.6 cm away.

AND IN THAT HOLD THE LIGHT JOINTS PAY. Held as the game does it, the body with a quarter of its flywheels slides over the
ground at 114 cm/s for 89. Here that price is gone. The same network, untrained for that body (567 s; the blow from 27 s
straight on, some 50 to 110 landings, in weights during the first sixtieth of a second):

| | as the game holds him | the new hold | the new hold, 0.5 kg m² at 60 Hz |
|---|---|---|---|
| the force pulls, of his weight | 1.21 | 0.76 | **0.78** |
| it turns him, as his weight on a lever of | 0.79 m | 0.50 m | **0.57 m** |
| from the capsule | 7.9 cm | 5.9 cm | **6.3 cm** |
| his pose from his leader's | 13.6 cm | 14.1 cm | **15.1 cm** |
| his feet slide | 89 cm/s | 76 cm/s | **90 cm/s** |
| the floor's first blow, walk and run | 5.2, 7.0 | 5.0, 5.6 | **2.8, 3.5** |
| the player's first second | 82 % | 65 % | **66 %** |

So he can be pulled a third less and land half as hard with the network that the game has, and no training.

SEVEN NETWORKS, HELD IN FOUR WAYS (`measured_ways`, main's test `networks measured`; 945 s each, the laptop's). Under each
way: the pull, of his weight; the turn; his pose from his leader's; how fast his feet slide.

| Network | as the game holds him | free play, 2 weights, half the lead | that, turned at 2 Hz: low |
|---|---|---|---|
| **the game's own, night 20** | 1.21, 0.79 m, 13.6 cm, 89 cm/s | **0.76, 0.67 m, 13.1 cm, 73 cm/s** | 6.8 % |
| last night's quick one | 1.25, 0.84, 15.1, 100 | 0.84, 0.78, 15.0, 94 | 3.2 |
| the night's quickest, `try_28` at 1,200 | 1.25, 0.85, 15.8, 115 | 0.82, 0.76, 16.1, 102 | 4.2 |
| the game's walker, `09`, its last | 1.19, 0.86, 14.8, 125 | 0.79, 0.77, 15.0, 100 | 4.6 |
| inside the whole force, `11` at 960 | 1.08, 0.86, 16.2, 132 | 0.75, 0.77, 16.0, 99 | 13.9 |
| half inside a weak force, `12`, its last | 1.12, 0.81, 14.9, 115 | 0.79, 0.76, 15.5, 93 | 4.7 |
| half inside the whole force, `13`, its last | 1.18, 0.88, 16.1, 146 | 0.84, 0.84, 16.8, 120 | 10.3 |

- **HOW HE IS HELD DECIDES, NOT WHICH NETWORK HOLDS HIM.** The free play and half the lead bring each of the seven to 0.75
  to 0.84 of his weight, and make them alike.
- **HELD THAT WAY THE GAME'S OWN IS THE CLEANEST TO LOOK AT**, the nearest pose, the least turn, the slowest feet. So the
  game keeps its network, and changes how it holds him.
- **WHAT THE EXAMINER CALLS STEADY IS NOT SEEN HERE.** `09`'s last falls 30 times for the quickest one's 157, and turned
  softly they are low as often, 4.6 and 4.2 %. Being low comes in few long moments, so 3 to 5 % is one number. Only who
  leaned on the force, `11`, is surely worse.

WHO HAS A START OF HIS OWN shows only where he leads. With his weight at most and all of the lead his, the first second
over all, and straight on:

| Network | all of it | straight on |
|---|---|---|
| the game's own, night 20 | 49 % | 50 % |
| last night's quick one | 41 | 38 |
| the night's quickest on the flat floor, `try_28` at 1,200 | 48 | 53 |
| the game's walker, `09`, its last | 47 | 39 |
| `12` at 480, 960, 1,920 | 48, 50, 51 | 36, 38, 48 |
| **`11`, inside the whole force, at 960** | **55** | **59** |

THE BARS OF THE LAND, written before it ran:

1. IT IS THE GAME'S NEXT NETWORK if, in the game's own setting, the force pulls it less than the present one, 1.20 of
   his weight, and he stays within 7.9 cm of the capsule, never down; both measured from one commit.
2. HE KNOWS THE LAND if by himself on whole steps he falls half as often as the twentieth night's last. Behind tonight's
   examiner, on the game's takes (16 characters, `--course-ground=1`; a gentle stick, a wild one, a game's keys), that
   one falls every 9.0, 4.5 and 3.9 s, and last night's quick walker, who sees no ground, every 7.5, 4.5 and 3.5.
3. HE IS STILL THE FIRST HALF'S WALKER if on the flat floor his first seconds are within 3 points of it.

THE NIGHT'S END, AGAINST THE BARS. Handed his leader's motion, 32 characters:

| Bar | the quickest, `try_28` at 1,200 | the steadiest, `09`'s last | last night's quick one |
|---|---|---|---|
| quicker: half of the way to his leader, 43 | 41.0; by himself 48.8, **met** | 32.0 | 31.8 |
| behind the keys at 90 % of the speed asked | 85 | 88 |  |
| falls no more often than last night's | 157 | 30, **met** | 123 |

And the bars of the land. (1) The game's next network: `11` at 960 met it to the letter, 1.08 of his weight at 7.0 cm.
It is not proposed, for its pose is further from its leader's, its feet slide half as much again, and it cannot stand
alone: the bar had left out what one sees. (2) Nobody knows the land by himself. With at most his weight as help `13`'s
last falls there every 624, 219 and 57 s, where the game's own falls every 45, 10 and 10. (3) `09` is not the first
half's walker, 32 for 41.

SO THE GAME KEEPS ITS NETWORK AND GETS ANOTHER HOLD, and the next night can begin there: all of it inside that hold,
with its free play, half of them by themselves, a price on the pull and one on the turn, which had none, in the light
body.
