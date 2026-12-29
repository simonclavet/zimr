# The twenty-third night: a game's speeds, and harder accelerations

WHAT IT IS FOR. Simon, Dec 28, 21:39: "I am thinking that we could encourage bigger speeds and accelerations by
increasing the scale of the horizontal rootmotion of the reference animation, as well as timescaling it 40 percent? If
we go overboard with desired speed, the robot will have to really push to pick up the speed? Maybe we could scale down
how much we penalize torque, energy, stiffness, and really focus on getting the accelerations we want from the robot?"
At 22:02 he gave the word: "Start the night as soon as you are ready. I guess you can start with the result of last
night". And why: "Now in the game the magic force is strong, so we don't really feel like the guy is in physics."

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

## What the night plays

`01_quicker.zon`, from 0:41. What is new in it beside last night's quick run:

| In the recipe | last night | tonight | |
|---|---|---|---|
| `task.stream.player.most_speed` | 4.5 | 7 | m/s, the most that the stick asks for |
| `task.stream.balance.most_acceleration` | 5.92 | 12 | m/s², how quickly his leader changes speed |
| `task.stream.balance.help_share_per_speed` | 0.1 | 0.2 | of his weight for each missing m/s: his leader's push |
| `task.stream.pushes_share` | 1 | 0.5 | how much of that push he gets himself: as much for each m/s as last night |
| `aux.root_velocity` | 1 | 3 | how hard his hips are pulled to his leader's speed |

## The bars of the night, written before it ran

The last network of each run, judged by the examiner, 32 characters, beside last night's quick walker judged so too:

1. HE IS QUICKER if he closes half of the way between last night's quick walker and his leader, in the first second,
   behind the wild stick, the run turned back, the facing held and the keys.
2. HE KEEPS A GAME'S SPEEDS if behind the keys he goes at 90 % or more of the speed asked, once under way.
3. HE STAYS UP if he falls no more often than last night's quick walker.
4. HE HAS LOST NOTHING if behind last night's own judge his first seconds are 92, 50, 1 and 25 % or more, and his steps
   as long.

What his limbs work and how much they tremble is read and said, but has no bar tonight: Simon asked for acceleration.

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

So the second half (`02_on_the_land.zon`, from half past three) takes the first half's walker onto hills of cubes. The
steps under him grow from nothing, as fast as he keeps his feet (`robot_stream.Growth`), a quarter of the characters stay
on the flat floor, and the speeds, the leader and the push are the first half's. HE HAS NEVER BEEN TOLD HOW THE GROUND
LIES: his network gets the 35 inputs for it with weights of 0 (`Run.groundUnseenBy`), so that he begins as the walker he
is, and learns what they are good for.

Its bars, written before it ran:

1. IT IS THE GAME'S NEXT NETWORK if, in the game's own setting, the force pulls it less than the present one, 1.20 of
   his weight, and he stays within 7.9 cm of the capsule, never down; both measured from one commit.
2. HE KNOWS THE LAND if by himself on whole steps he falls half as often as the twentieth night's last. Behind tonight's
   examiner, on the game's takes (16 characters, `--course-ground=1`; a gentle stick, a wild one, a game's keys), that
   one falls every 9.0, 4.5 and 3.9 s, and last night's quick walker, who sees no ground, every 7.5, 4.5 and 3.5.
3. HE IS STILL THE FIRST HALF'S WALKER if on the flat floor his first seconds are within 3 points of it.
