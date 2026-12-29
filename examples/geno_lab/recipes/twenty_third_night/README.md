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
| the game's, night 20: knows the land | 7.8 cm | 1.52 | 25 % of the time |
| last night's first, `01_balance` | 7.5 cm | 1.63 | 20 % |
| last night's second, `02_quick` | 7.8 cm | 1.59 | 22 % |

(From main 903efd7, where the game's capsule speeds up by at most 30 m/s². An hour before, without that limit: 9.3, 8.9
and 9.5 cm, 1.57, 1.68 and 1.71 of his weight.)

So the second half (`02_on_the_land.zon`, from half past three) takes the first half's walker onto hills of cubes. The
steps under him grow from nothing, as fast as he keeps his feet (`robot_stream.Growth`), a quarter of the characters stay
on the flat floor, and the speeds, the leader and the push are the first half's. HE HAS NEVER BEEN TOLD HOW THE GROUND
LIES: his network gets the 35 inputs for it with weights of 0 (`Run.groundUnseenBy`), so that he begins as the walker he
is, and learns what they are good for.

Its bars, written before it ran:

1. IT IS THE GAME'S NEXT NETWORK if, in the game's own setting, the force pulls it less than the present one, 1.52 of his
   weight, and he stays within 7.8 cm of the capsule, never down; both measured from one commit.
2. HE KNOWS THE LAND if by himself on whole steps he falls half as often as the twentieth night's last. Behind tonight's
   examiner, on the game's takes (16 characters, `--course-ground=1`; a gentle stick, a wild one, a game's keys), that
   one falls every 9.0, 4.5 and 3.9 s, and last night's quick walker, who sees no ground, every 7.5, 4.5 and 3.5.
3. HE IS STILL THE FIRST HALF'S WALKER if on the flat floor his first seconds are within 3 points of it.
