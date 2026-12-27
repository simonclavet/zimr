# The walking body in the game, and a friend's body beside it - work plan

**CLOSED on Dec 27, 2026.** The game has a repository of its own now, and this plan goes on there. Nothing is changed
here any more; this copy goes when `examples/cubyz` goes.

**Written on Dec 25, 17:30, by Alex. Part one is for Neon1, now, behind a switch that is off. Part two is a proposal
until Simon has said what he likes of it; its first two steps change nothing in the game and can begin.** It makes the
cards A1, A2 and C2 of `robot_oft_plan.md` precise, and where they differ this file is the newer one.

## 1. What Simon said

> (Dec 25, 17:10) "Focus on merging their work and on the night run that will start at 23h. Prepare with neon1 the
> integration of the ragdoll character. Replication of ragdolls will be tricky. Think outside the box and find clever
> ways to bring a walking ragdoll to its master. No determinism. Trust that there is no cheating. Allow big network lag
> since we are not a shooter, fighter"

From before, and still so: the ground is real and nothing helps him, but a force that keeps him up and brings him to
the speed of the game can be switched on, and the nights work to make it needless. He never falls for no reason.
Nobody can hurt anybody.

## 2. In short

- On his own player's device he is **a body**: his network walks him, the cubes under him are the real ones, and what
  he touches pushes back. This body is **the master**.
- On a friend's device he is **a film** of that body, a third of a second late. Where somebody touches the film it
  becomes a body as well, with the same network, and sways or stumbles at once. Then it goes home **on foot**, along
  the way that its master went, and is a film again. We call it **the copy**.
- No device waits for another, and nothing has to come out the same on two of them.

## 3. What there is (read in the code on Dec 25)

| What | Where |
|---|---|
| He as one part: made from his file, told a stick, or led by somebody | `ChunkShow` in `src/robot_lab.zig` (14975): `start` with `.ordered`, or `startFollowing` with a `Leader`; then `stepForFrame` and `drawnPoseInto`. `examples/geno_lab` shows how. All of it on the processor |
| The door for whoever leads him | `ChunkShow.Leader`, two functions: `step` gives the next frame of a motion, `begin_from` begins again from his body. Motion matching is one leader. **What comes in over the net is another** |
| His network | `assets/policies/geno_policy_input.znet`, 12 MB, the best of Dec 23. It knows a flat floor only |
| What it reads of a leader | six points - hips, head, hands, feet - where they will be 0.13 s from now, each with its speed, any of them left out; and the way for the next second, in three places |
| The ground of the lessons | `src/robot_ground.zig`: a `Field` is the tops of square columns a third of a meter wide, just as the game's cubes; their tops, walls, edges and corners push him. The field goes round (`heightAt` wraps), so it can move along with him |
| A leader's feet laid onto steps | `robot_climb.Climber`, in the game since today |
| The door in the game | `Hiker.setPose` and `clearExternalPose` in `examples/cubyz/hiker.zig` |
| The helping force | `robot_track.Help`, a setting of the task he plays: see R4 |
| A channel for what may get lost | channel 0 in `src/net.zig` |

## 4. Part one: his body in the game (Neon1)

Behind one switch among the settings, off at first: what one sees today, motion matching's film, stays until he is
better than it.

**R1. The first picture.** `ChunkShow` as it is, `.ordered`, told what `buttons.Asked` holds, on a flat floor as high
as the place he stands on; its pose goes into `Hiker.setPose`. The meadow by the lake is flat enough.
- *Check:* a thousand steps give the numbers of the lab's own `ChunkShow`, to the last bit.
- *Measure:* how much the page grows, since `robot_lab.zig` carries the trainers with it, and what a step costs. Then
  take what playing needs out of it into `src/robot_hiker.zig`, without the trainers and without the graphics card.
- *Its door:* made from his file; `putAt(feet, facing)`; `ask(input)` or `follow(leader)`; `step(ground)`; `pose()`;
  and his whole state - place, turn, joints, speeds - to be read and to be set (part two begins from it).

**R2. The game's cubes under him.** A `Field` of 64 x 64 columns, 21 m wide, filled from the land around him. While he
walks, the columns that come in ahead overwrite the ones he has left behind. The top of a column: look down from a
little over his head, that is from his hips plus 0.85 m where he stands, 0.55 m where he crouches and 0.30 m where he
crawls, for a hut one crawls into is one meter high (Neon1). The first solid cube is the ground. Where that point is
inside a cube, look for air under it, down to his feet: with air it is a doorway and the ground is below, without air
it is a wall, up to its top. Trunks count; leaves and water do not. His own zero lies within 16 m of him and moves by
whole columns, since his numbers are short ones.
- *The door is there* (Alex, Dec 25): a `Field` in `base.task.ground`, and the show lays it under him as it is
  (`robot_ground.Place.as_it_is`). He is down when his head is low over the land under him, not over a floor at 0.
- *His zero is two numbers*, `show.fleet.ground_places[0]`: `.shift`, the game's column under his world's column 0, 0,
  and `.zero`, the height in the game that is 0 to him. The field is read round and round, so the game's column x, y
  is always `heights[(y & 63) * 64 + (x & 63)]`: a column that comes in is written over the one 64 behind it, and
  nothing else moves. His numbers and the game's lie the same way: x and y level, z up, three columns to a meter.
- *Checks:* the field against the land at 10,000 places, the land asked in another way; the step after his zero has
  moved is the step without it, to a hundredth of a millimeter; ten seconds against a trunk, and no part of him is in
  it.

**R3. Motion matching leads him.** A `Leader` made of what `hiker.zig` has already, its feet laid onto the steps. He
is told the six points and makes the motion himself, from noise: behind a calm stick he fell so once in 128 minutes,
and 22 times where the whole motion was handed to him. With the helping force on, the player's capsule goes as today
and the body goes with it. With the force off, the body goes, and the capsule is put where he stands, for all who ask
it. It is written there directly, past `characterExtendedUpdate` and `heightInTheOpen`, which lifts a capsule out of
any cube it touches and would fight the body in every hut and cave (Neon1). The loose bodies, the water and the moving
origin go on as they do.
- *Measure:* a minute on the meadow, one in the wood, one up the hill, each with and without the force: how much of
  the way he makes, how often he falls, how hard the force pulls as a share of his weight.

**R4. The helping force.** It is there: `robot_track.Help` (Alex, Dec 25). A spring pulls the whole of him to where
his leader's hips are and turns him as they are turned, by no more than a few times his weight; none toward hips that
lie or sit. His joints can also aim at the leader's pose instead of at his network's, by a share. Where the leader
falls off a rock, he is pulled down with it.
- *One call, at any moment, on the running show:* `show.setHelp(.{ .most_share = 2, .joints_share = 0.5 })`; off is
  `show.setHelp(.{})`. It does the four things that belong together: the force; no toe sticks to a cube's side
  (`wall_grip = 0` in his `robot_ground.Field`: whoever puts another field in keeps that number); his leader's whole
  motion is handed to him; and his leader goes on: while the force is on `begin_from` is not called. So with the force
  the capsule leads, and without it the body does. How hard it pulls, as a share of his weight:
  `show.fleet.helped_shares[0]`.
- *A leash, in the game's part:* the capsule never gets farther than 0.6 m from his hips, over the floor. After it has
  moved it is put back onto that circle. So a trunk between the two stops both, and the stick is answered at once.
- *Measured* on hills of the game's cubes, behind motion matching on the game's own seven takes, with Dec 23's
  network, which knows flat floors only; 128 characters for a minute each, behind a gentle stick and a wild one:

  | | A fall every | The speed asked | From his place | It pulls, of his weight |
  |---|---|---|---|---|
  | alone, a leader who begins again from him | 8 s, 6 s | 84 %, 79 % | 16 cm, 16 cm | nothing |
  | at most his weight, his joints half held | 2 h, 15 min | 97 %, 76 % | 10 cm, 9 cm | 67 %, 70 % |
  | twice his weight, half held: the game's | 2 h, 25 min | 104 %, 85 % | 5 cm, 5 cm | 75 %, 83 % |
  | three times, half held | nobody in 2 h, 42 min | 107 %, 87 % | 4 cm, 5 cm | 77 %, 87 % |
  | twice his weight, not held | 18 min, 4 min | 107 %, 86 % | 5 cm, 6 cm | 82 %, 94 % |
  | the game's, on the flat floor | nobody in 32 min | 108 %, 87 % | 3 cm, 4 cm | 45 %, 60 % |

**R5. He and the loose things.** His parts lie in the game's physics as moving shapes, so he pushes what lies about.
What pushes him comes back as a push on that part in the next step, with a limit. And what lies still counts as
ground: its top goes into the columns under it.

**R6. The new network.** It lies in the tree: `assets/policies/geno_policy_ground.znet`, `geno_policy_ground` among the
assets (Dec 26). It is told 35 numbers more: how the ground lies around him (`robot_ground.lookInto`). The show gives
them to any network that asks for them, so R1 to R3 can take it from the start. PLAY IT WITH THE FORCE ON: then nobody
of 64 fell in a minute on the game's steps behind a calm stick, and it pulls 60 % of his weight where Dec 23's network
needs 75 %. Alone he falls every ten seconds on steps, and on a flat floor more often than Dec 23's. The shortest
example is the test "the game's network, on land high up" in `src/robot_lab.zig`. A session that has only the
repository: `examples/geno_lab/recipes/twentieth_night_land/cloud/README.md`.

**Good when** one can walk as a body, with the force on, from the lake up to the first rocks, 60 times a second on the
laptop and 30 on the phone; and when we know how often he falls with the force off.

## 5. Part two: a friend's body

### 5.1 The ideas

1. **He is a film until somebody touches him.** Beyond an arm's length nobody can tell whether a friend is computed
   here or shown. So he is shown: the poses his master sends, played late. That is exact, no error can grow in it, and
   it costs nothing, not even with 16 friends on a phone. In the moment when something here touches him - I, a log, a
   stone I threw - he becomes a body: the same pose, the same speeds, the same network as mine. He answers *my* push
   at once, and nobody has asked the net.
2. **He is never in the wrong place, only late.** Where his master has walked, one can walk. So a copy that was pushed
   aside is not pulled through a trunk or over a cliff to where it ought to be. It goes along its master's own trail,
   and all that is left of the error is one number: how many seconds he is late. It is told where its master's hands
   and feet were *at that spot of the trail*, so the hints always fit the place he is at. What he is off to the side
   fades by 30 cm a second at most.
3. **The lag is his look ahead.** His network wants to know where hands and feet will be in 0.13 s, and the way for
   the next second. On my own device that has to be guessed from the stick. For a friend who is shown a third of a
   second late it is already known. A slow line makes him walk better, not worse.
4. **His time is elastic.** Messages come unevenly. His clock runs a tenth faster or slower, never more, and nobody
   sees that. When he is more than half a second late he jogs: motion matching leads him along the trail until he is
   there. A friend with a bad line is a friend who dawdles and then trots after us.
5. **The unseen hand is for copies.** The magic force that we do not want for a master harms nobody in a picture of
   him. As long as the master stands, the copy is held upright, and it never goes over an edge that its master has not
   gone over. When the master falls, the hand lets go, and the copy falls in its own way.
6. **When nobody looks he is put right.** Behind my back, behind a hill, in the thicket, beyond 30 m: the copy is set
   onto its master at once. In a forest that is every few seconds.
7. **What he moves lives in his time.** The log he drags is shown as late as he is, from the same messages. So his
   hand and the log always fit together on my screen. When I take hold of it, it goes over into my time from where I
   see it.
8. **A hand is told by what it holds:** not "my hand is there" but "my right hand is at this place of that log". Then
   it lies on the log on every screen, even where the logs lie a hand's breadth apart. Two at one log: it belongs to
   whoever had it first, and the other's copy pulls at it there. The lag feels like weight, and logs are heavy.
9. **The twin.** `/twin 150 5` puts a copy of myself two meters beside me, fed through a pretended net: 150 ms, five
   of a hundred messages lost, now and then a hole of two seconds. All of part two can be built, seen and judged by
   one person with one phone, and by a program without a window that counts.
10. **A lesson for copies.** His network has already learned to walk with hints left out: a lost message is a hint
    that is missing. In one of the next nights he rehearses with a leader who does not wait for him, stands half a
    meter beside him, or is a second ahead.

### 5.2 What a copy does, moment by moment

| He is | as long as | then |
|---|---|---|
| a film | nothing here touches him, and messages come | touched: a body, from the film's pose and speeds |
| a body, on his own | something touches him, and for half a second after | on his way home |
| a body on his way home | he is late, or beside the trail | within 5 cm and in step with his master: over into the film within 0.3 s. Unseen: at once |
| a body whose messages have stopped | up to 2 s: he goes on by his master's last wish, slower and slower, then stands and looks about | messages again: on his way home |

What I do to a copy stays on my screen, up to a limit. On his own device my copy walks into him there, and what it may
push him with is less than what makes him take a step (R11). So I can see a friend stumble whom I bumped into, and
nobody can throw a friend off a cliff. No message about a push is ever sent.

### 5.3 The message

Fifteen times a second on the channel that may lose some; once a second while he sits or stands still.

| What | Bytes |
|---|---|
| its number, and his own clock in milliseconds | 6 |
| the stick: where to, how fast, facing, upright or low; what he is doing | 5 |
| the way he means to go: motion matching's three places | 12 |
| his hips: the square of 64 m, the place in it to a millimeter, the turn | 16 |
| his other joints: each turn as three numbers of ten bits | 4 each, 96 |
| each hand: the thing it holds, and where on it | 8 each, only when it holds one |

About 135 bytes; the pose before comes along again in each message, so one lost message is never missed: 4 KB a second
to each friend. It is the pose of the body with all its joints, not of the drawn parts: a body has to be able to begin
from it. Speeds are what lies between two poses. The clock he is shown by is the smallest lag of the last ten seconds,
plus a third of a second.

### 5.4 The steps

| Step | What | Who |
|---|---|---|
| C1 | The message: packed and read again in a file of its own, `body_message.zig`. *Check:* any pose there and back is within 1 mm and a fifth of a degree at every joint; broken bytes are refused | Neon3, after the go without a screen |
| C2 | The film and the twin: the trail (the poses of the last 30 s), the elastic clock, the pretended net. *Check:* at 150 ms, 50 more or less, five in a hundred lost, the film is within 1 cm of what the master did at that moment, and no part jumps | Neon3 |
| C3 | Film to body and back, on a push. Needs R1 to R3 | Neon1 |
| C4 | Home along the trail; the unseen hand; put right when nobody looks | Neon1 |
| C5 | A line that breaks, and comes back | Neon1 |
| C6 | Things in their mover's time, hands told by what they hold | who has the things then |
| C7 | Real friends: two programs, then four, then two phones | here, on the laptop |

**Good when**, with the twin and a line of 150 ms with five in a hundred lost: he never freezes in the middle of a
step and never jumps while one looks; shoved half a meter aside he is a film again within 4 s, 19 times of 20; and he
never falls where his master stands.

### 5.5 Weighed and left

- *The same computation on every device.* Simon: no. A page and a Windows program round their numbers differently, and
  one bit is enough.
- *One device computes everybody.* Then the lag is in one's own legs.
- *Only the stick is sent.* The copies drift apart within seconds, and each falls somewhere else. But the stick goes
  along in the message, for the line that breaks.
- *A spring that pulls the copy to its place.* His feet slide: this is what one sees in most games.
- *Guessing ahead, so that a friend is shown without any lag.* His network could do it. A walk does not need it.
- *The master bends his way a little towards his copies,* as a room for virtual reality does with its walkers. No: my
  legs do what I say.
- *A weak phone borrows the computer of a friend for its own body.* Kept for later: it needs nothing but this message
  the other way round.

## 6. What it asks of the nights

- Dec 25: steps under his feet, and steps aside and back. It starts at 23:00.
- After it: the lesson for copies (idea 10), beside the hills and the load on his back.
- *How well he follows a leader who never waits,* measured with Dec 23's network: see the journal.

## 7. Journal

- **Dec 25, 17:30, Alex.** Written, after reading the lab's `ChunkShow`, the lesson's ground, `hiker.zig` and the
  net's channels. Nothing of it is built yet.
- **Dec 25, 18:00, Alex.** Measured on the flat floor with Dec 23's network, 32 characters for a minute each. The
  distance is the middle one, between his place and his leader's:

  | Leader | Stick | A fall every | Never fell | From his place |
  |---|---|---|---|---|
  | shows the whole motion, never waits | gentle | 4.8 min | 26 of 32 | 16 cm |
  | shows the whole motion, never waits | wild | 1.7 min | 18 of 32 | 40 cm |
  | tells six points, begins again from his body every 1.1 s | gentle | 32 min | 32 of 32 | 10 cm |
  | tells six points, begins again from his body every 1.1 s | wild | 7.2 min | 28 of 32 | 14 cm |

Two things differ between the leaders, so this does not say which of the two keeps him up. It does say how to build
C4: a copy is led like the second one. He gets the master's six points laid onto his own body, begun again about once
a second, each time a little nearer to the trail. He is never sent after the master's place itself.

- **Dec 25, 18:31, Alex.** Neon1's cubes to loosen, carry and weld are in main (559a57f7), and with them the store of
  loose things that R5 needs. Neon1's two remarks went into R2 and R3 above. For R6 the judge has steps of its own
  now: `--course-ground=1` in the trainer. He walks on hills of whole steps that he was not trained on, behind motion
  matching that begins again from him, and the judge says how many meters he went up and down in a minute.
- **Dec 25, 20:05, Alex.** R4's force is written and measured (`robot_track.Help`, the judge's `--course-help`). A
  first form of it kept his place and not his feet: whoever is pulled at his middle while a toe hangs on a cube goes
  over his own foot. What keeps him up is a turn far stronger than that, and what brings him to the speed is a cube's
  side that lets a toe slide and a leader who does not wait. For R3 that means: with the force on, the capsule leads.
- **Dec 25, 20:20, Alex.** All of it is one call now, `ChunkShow.setHelp`, tested in `src/robot_lab.zig`. The table in
  R4 is measured again behind the game's own takes, with four times as many characters.
- **Dec 25, 21:40, Alex.** The show plays on land now, and a network that sees the ground plays in it: R2 and R6 say
  what that leaves to the game. Until today a character high up on a hill would never have been taken for fallen.
- **Dec 26, 17:50, Alex.** R6 is done, and all of it can be built on from the cloud: the network in the tree, the big
  files on the branch `networks`. Its table is in the README of `twentieth_night_land`.
