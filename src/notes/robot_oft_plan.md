# Robot oft - our simulated character in Outfirst Trails

**Status:** draft 2, Dec 24. Nothing of it is built. Simon first says which ideas of section 3 he likes and answers
the questions of section 4; then the order of section 7 starts on Dec 25, after the night (09:00).
**What it joins:** the character of `robotgpu_plan.md` (4.27 the follower, 4.28 the generators of motion) and the game
of `cubyz_hiking_plan.md` (oft: Outfirst Trails). Where the two older plans say otherwise, this one counts.
**Words used here:** *he* is the character, a body of 24 parts that moves by the strength of his joints. *The leader*
is the motion he is to follow. *The follower* is the network that makes his body follow it. *The land* is the cubes.

---

## 1. What Simon asked for (Dec 24, 20:55)

> "Tomorrow we will focus on bringing our robot inside oft. It will become a third person game with a physically
> simulated character. Make a new plan called robot oft covering this merge. Brainstorm how we will actually do that.
> Ask me clarifying questions. Come up with ideas ask me if i like them. Olf will have no inventory. All objects in
> physics. Inventory in a physical bag we actually carry. No text on screen except the tutorial at the beginning, to
> teach buttons. Be ambitious. But: no story, no spoken lines. Multiplayer trail game"

Fixed by that:

| | |
|---|---|
| R1 | Third person. The one on the screen is a simulated body, not a picture of one. |
| R2 | No inventory. Every object is a body in the physics. |
| R3 | What one owns lies in a real bag that is really carried. |
| R4 | No text on the screen, but for a tutorial at the start that teaches the buttons. |
| R5 | No story. Nobody speaks. |
| R6 | Several players, and trails. |

Still true of what he said before: *"The game is about clearing a small area of thick forest to make a fire."* (Dec
23) *"It should be possible to walk in the forest easily"*, and a start beside a lake, a forest, a clearing and a
mountain (Dec 24). *"Have the character get up smoothly and reliably after getting shoved on the ground, and have him
stumble realistically and keep standing when pushed just a bit."* (Dec 19)

**What this changes in the game's locked decisions** (`cubyz_hiking_plan.md`, section 2): first person becomes third;
"no old feature goes" ends with the inventory, the recipes and the forged tools; the compass is a thing in the hand
(D4); the text of D5 goes; D7's three-word code becomes a link (idea 9); D10's body of 0.28 m becomes a real one,
whose shoulders need two cubes; D13's keys become section 5.7.

---

## 2. The game in one picture

You stand behind somebody's shoulder, on the shore of a lake. Across the water is a mountain, behind you the woods.
You walk into them and the ground is bad: he steps high, catches himself on a trunk, once he falls and gets up. You
cut the branches in the way. You carry wood back, and because you have walked there four times the ground is flat now
and he walks well, even with a log on his shoulder. Before dark you build a pile, light it, and put the bag down
beside it. A friend comes along your trail with a lantern on their back. Tomorrow the two of you carry something heavy
to the pass.

Not one word was on the screen, and nothing was counted.

---

## 3. Ideas - each for Simon to like or not

**1. The trail is what makes him walk well.** On wild ground a real body steps high, stumbles and tires. Where people
walk often the ground gets flat by itself; where one cuts a step, the step is there. So a trail is no decoration and
brings no points: one feels it in his legs, and most of all under a heavy bag. *This turns our weakest side - he
learned to walk on a flat floor - into the game.* The land can do it already: a cube can lose any of its eight
corners, with exact collision (`voxel.zig`, `stairSubBlockBit`), and a 33 cm step cut once is two steps of 17 cm, a
house's stair.

**2. Two hands, one button each.** Tap: the hand takes what you look at; tap again: it lets go. Hold: the hand uses
what it has: it swings the machete, pulls the branch aside, pulls him up a ledge, holds a friend's hand. An empty hand
points. Let go while the arm swings, and the thing flies. There is no "press E" and no list of actions.

**3. The bag is a thing.** It has weight and pulls him back on a slope. One button takes it off and opens it on the
ground; you look in and take things out with the hands. What does not fit does not go in; what is long sticks out. If
it is open when he falls, things roll down the hill. It can be thrown over a brook, hung in a tree, carried by a
friend.

**4. His body says what words said.** Tired: his joints really get weaker, he bends and steps lower. Cold: he shivers
and goes slower. At the fire it comes back. Everybody sees it from behind, without one bar on the screen.

**5. Two carry what one cannot lift.** A long log, a canoe, a full stretcher. Both bodies hold the same thing, and
each feels what the other does. That is what several players are for.

**6. A fire on the mountain.** From the start one sees the top. The first evening's fire is at the lake; a trail on
which one can carry wood to the top takes days. At night all the fires along it are seen from above. An end without a
story.

**7. A rope.** It ties two people, pulls the bag up a rock, makes a rail along a steep place, binds a raft.

**8. Making is putting together.** No recipes and no list: hold a stone against a stick, wind a cord around them, and
it is an axe. A torch, a stretcher, a shelter of branches and a raft are made the same way: by what they are.

**9. One joins by a link.** Whoever opens the link stands on the trail. No menu, no name, no code. The first page is
the place where one stopped: he sits by the ashes, and any button makes him stand up. To sit down is to pause and to
save.

**10. Signs without words.** A cloth on a branch, a heap of stones, a notch in a trunk, an arrow of sticks; footprints
in mud, which rain takes away.

**11. The woods push back.** A branch bends, holds him and springs back until it is cut. A felled trunk rolls, and can
pin somebody until a friend lifts it. (Charlie3's idea; today a falling tree is a picture that pushes nobody.)

**12. The camera is a friend who walks behind.** It comes closer in thick woods, looks over the shoulder when a hand
is out and down into the bag when it is open, and rises where the view opens. Leaves between it and him thin out.

**13. Light one wants to walk to.** A lantern that swings on the bag, fires that shine through the trunks (bob3's
light that bounces), his long shadow.

**14. Later: animals with bodies of their own.** A deer that jumps the brook, a bear that wants the bag.

*My choice for the first version one can play:* **1, 2, 3, 4 and 5**, with 12 as far as they need it. 6 needs no work
but a place. 7, 8 and 11 come after; they are what makes people laugh and stay.

---

## 4. Questions for Simon, with what I would answer

| | Question | My answer |
|---|---|---|
| Q1 | **How real on the first day?** He has never walked on uneven ground. (a) Real at once: he falls all the time in the woods until the nights have taught him. (b) The land's height is first taken out of his physics: he walks everywhere, and still stumbles over things and when pushed; each night gives back a piece - slopes, loads, then steps (5.3). | b |
| Q2 | **A person's speed?** Today's hiker walks 5.4 m/s, runs 8.8, jumps 1.9 m, and things fall with 24 m/s2. A person walks 1.4, runs 4 to 5, and things fall with 9.81. The lake, 53 m away, is then 38 s of walking, not 10. | A person's; and the lake, the thick wood and the first slope come closer to the start. |
| Q3 | **One button for each hand** (idea 2), on mouse, pad and phone? | Yes. It replaces every key but walk, run, crouch, jump and the bag. |
| Q4 | **What can go wrong for a player?** Only cold and tired; hunger too; can one die? | Cold and tired only. Nobody dies: he gets too weak to stand, and a friend, a fire or the morning helps. |
| Q5 | **Will it be sold one day?** The land, its drawing and all of `examples/cubyz` are a port of Cubyz under the GPLv3: a game built on it can be sold, but its source goes with it. And he learned from LAFAN1, whose licence allows no commercial use. | If yes, tell me now: our own land code and our own recorded motions then go on the list. If no, nothing changes. |
| Q6 | **A new page beside the old one?** | Yes: `examples/oft`, with the land's files shared from `examples/cubyz`. The old page stays online until the new one is better. |
| Q7 | **How does he look?** Built of boxes like the deer; the smooth blue figure of the lab; or a hiker in clothes? | Boxes, with a hat, a coat and boots in each player's own color: they belong to this land and cost nothing. |
| Q8 | **How many at once?** Each player's device computes one body; what is sent grows with each player. | Four, then eight. (The old plan says sixteen.) |

---

## 5. How he gets into the world

### 5.1 What there is (read in the code on Dec 24)

**The land and the game** (Charlie3 and a reader, at 2f6b1b60):
- A cube is 1/3 m. The land is one static body that answers "which solid boxes are in this region?"
  (`queryVoxelGridAabb` in the game's `physics.zig`), with the sides that are open and the friction: 0.7 on most
  ground, 0.28 on snow. Carved cubes answer with their exact parts. At most 256 boxes for each shape: no limb comes
  near that.
- Every slope is a staircase of 33 cm steps. Leaves are as hard as stone; ferns, reeds and water stop nothing.
- Cubes fine enough to stand on are loaded 32 to 53 m around *this device's* player only.
- Today's hiker is no body of the world but a sliding capsule, 1.62 m high and 0.56 m wide, 60 steps a second.
- Loose things are single boxes: a twig 0.45 kg, a branch 1.85, a log 5.6, a stone 4.2, a dug cube 2.0; room for 512.
  No joints are used. The machete, matches, flags, compass and snares have no body at all, only a number.
- Things on the ground are saved only if they are wood or food.
- "The inventory" is named by 584 lines in 11 files; about 1,200 lines go and 1,300 are written anew. 46 messages
  teach the game by text today.
- The eye is asked for in one place (`eyePositionLocal`), by the picture, the choice of lamps, the shadows and "is it
  under water": the camera behind him comes in there. Everything that moves is drawn as boxes, 4,096 at most.
- The engine reads gamepads; the game does not yet.
- A frame on Simon's phone, at night in the woods: 8.3 ms on the processor, of which **5.2 are menus and text**.
  Without them about 13 of 16.7 ms are free there, and about 14 on the laptop.
- Players are pictures without a body: 42 bytes, 15 times a second. What a guest picks up is told to nobody. *Loose
  things between players must be designed afresh.*

**The character** (a reader and Alex, at 2f6b1b60):
- 24 parts, 21 shapes, 60 kg, 1.65 m, 75 ways to move; 60 steps a second and 9.81, one step for each step of the game.
- **He runs in the page already, all of him on the processor.** Measured before, for a smaller network: 0.34 ms for
  most decisions and 0.57 ms for every third on this laptop, two to three times that in its browser; a step of his
  physics 0.6 ms on the phone. Today's network is 2.4 times as large; its time in a page is written nowhere.
- *While he is down* he thinks five plans ahead at once: 8 to 10 ms in one frame in the laptop's browser.
- **He needs no leader.** Alone he takes the stick and moves; there he falls least of all (n42: 0.09 a minute alone,
  0.14 behind the generator, 0.20 behind motion matching). Walking on he never fell in 8 minutes; turned about at a
  run, 24 times in 11 minutes.
- **He can be told where one hand shall be** in 0.13 s, and finds the rest of the motion himself: he learned it with
  any of six parts told or not told (hips, head, hands, feet). Always from a motion he knew, never toward a thing.
- **He is far too strong.** His joints are springs without a limit; he would lift a car. "Too heavy", "tired" and
  "torn out of his hand" need a person's limits first, and he has to learn with them.
- His feet learned on a floor that hardly slides (friction 2.0). The game's ground is 0.84 to them, snow 0.53, gravel
  0.42; at 0.71 a foot once slid 28 cm in two seconds of standing.
- He sees the height of each of his parts over a flat floor at zero, and nothing of the ground.
- Never met: uneven ground, slopes, another friction, loads, a thing in his hand.
- **The physics of his lessons runs on the processor**, only the networks on the graphics card. So new ground is one
  function (`pushFloorContacts`, whose plane may be tilted already) and its walk back, not a kernel.
- His network is 12.2 MB, half of that with short numbers; four motion takes 2.5 MB. The generator is 49 to 113 MB and
  takes 11 ms on this laptop outside a browser, every 0.3 s: too much for a page today.

**Between the two** - all of it built and tested, for other reasons:
- `robot_physics.zig`'s `Bridge` lays his parts into a physics world as shapes that follow him, and hands him the
  contacts that world finds. The world only *finds* them; his own equations answer them.
- **Loose things can live in his equations**: a thing is a free body in the same model, and a push between it and his
  hand is then exact in both directions (`robot_scene.zig`; momentum held to 0.002 %; an arm that lifts 20 kg stops at
  more). Measured before, for things that touch nothing: 0.24 millionths of a second each and step, growing straight
  with their number. Several people in one model work too.
- **A hand can hold**: `robot.zig` has a tie between two bodies (`weld`), written for a hand that grips. Making and
  undoing it while he moves is still to be tried.
- *Not there yet:* a thing cannot move from the game's world into his equations and back while the game runs. That is
  the one new piece of engine this plan needs (5.2).

### 5.2 One world: what is near him is in his equations

- He keeps the engine he was trained in, `robot.zig`, step for step. The game's world finds what he touches, but for
  the floor under him (5.3).
- His model gets **a few empty places for things**, 8 to begin with. Each frame the nearest loose things, within a
  meter of any part of him, get a place: *taken on*, with their weight, shape, place and speed. What leaves the meter
  is *let go*, back into the game's world with the speed it has. So a push, a kick and a lifted log are always exact,
  and a twig under his foot does not stop him like a rock.
- Things lying beyond that meter stay in the game's world, asleep, and cost nothing.
- The land never enters his equations: it is what the contacts are found against.
- One clock: the land, the loose things and he step together, 60 times a second, on one thread.

What stands in the way today, each a piece of work of its own (the reader's list): each character makes a world of its
own with a flat box in it, and steps it by himself - the game must hand in its world and step it once for all; a world
tells only one listener what touches, so two bodies in one world silence each other; his floor and the world's
contacts are either or, never both; his network looks at *every* body of his model, so the things he has taken on must
be left out of what he sees; the game moves its origin every 256 m, and he has to move along.

### 5.3 The ground: his floor stays flat, and the world is bent under it

He was trained on a flat floor. A 33 cm step is a wall to him, and smoothing a staircase of cubes makes a ramp of 20
to 30 degrees, which he has never met either. So the land comes to him in three parts, and the game is whole after
each:

| | His floor | What the eye sees | When |
|---|---|---|---|
| G1 | Flat. The land's height, smoothed over about two meters, is taken out before his step and added after it. | He walks up and down the hills; his feet are set on the cubes when he is drawn. Trunks, stones, logs and pushes are real. | Dec 25, with last night's follower |
| G2 | A tilted plane, with the true pull of the earth | He leans into the slope, tires uphill, slides on snow | after the lesson "slopes" |
| G3 | The cubes themselves, half steps, roots and stones | He steps, stumbles and catches himself: the trail matters (idea 1) | after the lesson "steps" |

- G1 is honest about one thing: on a hill he feels no hill. Everything else that touches him is real. What stands less
  than 45 cm over his floor belongs to the floor (the old hiker's step); what is higher is a thing he can walk into.
- His floor keeps the friction he learned on until the lesson of the 25th has taught him others.
- A cliff is not smoothed: where the land falls faster than one to one, his floor drops too, and he really falls.
- What touches his hands, chest and head is always found where it is drawn, among the real cubes; only the floor under
  his feet goes through the table above.
- How much of the land he feels is one number between G1 and G3, set for each kind of ground. It is shown to us, never
  to the player, and it only ever goes up.

### 5.4 Who leads him

Three ways, all of them in the lab today: **alone** (the network makes the motion itself), **motion matching** (it
costs next to nothing: 5 to 30 millionths of a second a step), **the generator**. In the game he goes alone first;
motion matching leads him where feet have to come down right. The generator follows when it is small enough for a
page: tonight trains the first one of that size (`04_small`).

A leader knows a flat floor only. For G2 and G3 a small part between the two lifts his motion onto the land: each
standing foot onto the ground under it, each swinging foot over the highest edge on its way, the hips as high as both
feet allow, the body upright. The follower is told where the feet shall come down; if that is not enough, he gets the
heights of a small patch around him. LAFAN1 has an hour of people stepping onto and over things (the obstacle takes,
on this machine): Bob2's motion matching could choose them by the step ahead.

### 5.5 Hands and the bag

- **Reaching:** he is told the place of that one hand and finds the rest himself, balance included. He has practised
  this, though never toward a thing: it is tried first, since it costs nothing. If it is not good enough, a leader's
  arm is bent toward the thing by its two bones. The last centimeters a soft spring closes.
- **Holding:** within 10 cm the hand is tied to the thing (`weld`). The tie breaks at a person's grip, and what gets
  caught is torn out of his hand. The second hand makes a second tie.
- **A person's strength:** each joint gets a limit, as strong as a person's (the knee about 250 Nm, the shoulder about
  100). Until he has learned with it, a thing is too heavy by rule: over 25 kg the tie does not hold.
- **Using:** the hand follows a short path - raised, then struck toward what you look at. The blade's real speed
  decides what is cut.
- **The bag** is a body like the others: a box of five sides, 40 x 30 x 55 cm. On his back it is tied to the chest.
  What lies still inside is tied to the bag, so nothing rattles, but the weight and the balance are true; open and
  upside down, the ties go. Its lid closes when he puts it on.
- **Things that were only a number get a body**: machete, matches, compass, flags, snare, food. What burns, warms or
  cuts asks the thing itself, no longer a count. And every thing on the ground is saved, or a world would forget them
  all.

### 5.6 What the nights teach

Each night from nothing, as always. The lessons are in the order of how little code they need:

| Night | He learns | What the training needs for it |
|---|---|---|
| Dec 24 | as laid out: his own motions, corrected | nothing, it stays as it is |
| Dec 25 | **slopes** to 25 degrees, **slippery** ground, **loads** on the back to 15 kg | a floor of his own for each character, tilted, with its own friction; his heights seen over that floor; a leader lifted onto it; a load as a force on the chest |
| Dec 26 | **a person's strength**, and **hands** at a place he is told, with 0 to 8 kg in them | a limit on each joint, and its walk back; places for the hands that no motion has |
| Dec 27 | **steps** of 17 and 33 cm, roots, stones | a height for each point of the floor, and the steps' front sides |
| after | **weak and strong**: 60 to 100 % of the strength; falls down a slope | one number for each character |

### 5.7 The buttons

| | mouse and keys | pad | phone |
|---|---|---|---|
| walk | W A S D | left stick | left thumb, anywhere |
| look | mouse | right stick | right thumb, anywhere |
| left hand, right hand | the two buttons | the two triggers | two round fields at the right edge |
| run | Shift | the stick pressed | the thumb pulled far |
| crouch; held: sit down | C | B | a field at the left edge |
| jump, climb | Space | A | a field at the right edge |
| the bag: off and open, closed and on | B | Y | a small picture of the bag |

The tutorial shows one button at a time, at the moment it is of use, and never again: walk to the lake (walk, look),
take a stick (a hand), put it into the bag (the bag), light the fire (both hands).

### 5.8 Several players

- **Each device computes its own player's body**, and the things that body has taken on. Nobody waits for the net to
  walk; and the fine land is loaded around each player's own device only, so nobody else could compute him.
- The others get his pose, 15 to 20 times a second, about 140 bytes, and show it a tenth of a second late. For them he
  is a moving obstacle that pushes; for him, they are.
- A loose thing belongs to whoever touched it last; that device moves it and tells the others where it lies.
- Two at one log: the log belongs to one of them. The other's hand holds it by a spring to where it was a moment ago:
  soft and a little late. It is measured with a bad net before anything better is built.
- The land's changes, cut and trodden cubes, go through the host, in order.

### 5.9 What a frame may cost

| | laptop | Simon's phone |
|---|---|---|
| the goal | 60 a second | 30 for the first version, then 60 |
| free on the processor, no menus and text | 14 ms | 13 ms |
| he, his leader and the things near him may take | 3 ms | 8 ms |

*Measured first tomorrow,* with today's network. From the older numbers I expect 1 ms on the laptop, 3 every sixth
frame; three times that on the phone. *The danger is when he is down:* five plans at once in one frame. They are
spread over the frames of a decision, and a phone gets two of them. If he is still too slow, his networks go to a
second thread (a web worker, as the motion matching page has one) or to the graphics card, and his body stays where it
is.

### 5.10 The light (bob3)

Light that bounces, from the sun, the sky and fires, runs since today in a lab of its own (`examples/forest_light`).
What it needs from the game, written by bob3:

- **Its own copy of the cubes on the graphics card:** open, solid or leaves for each cube, one color for each block of
  4 x 4 x 4. The game hands it over chunk by chunk (`setWhole` and `setChunk` in `src/forest_light_land.zig`): 10 KB
  for a mixed chunk, 4.5 to 4.7 MB counted at two places of the valley. The light itself takes 42 MB on a computer and
  34 on a phone.
- **What is felled, cut or trodden** is handed over again the same way. By the numbers in the code the light has
  settled about a second later; nobody has watched a tree fall in the lab yet. What it costs the processor is not
  timed.
- **From the drawing:** how far away each pixel is, and which of six ways its face looks. The light then runs after
  the land's depth and before its colors. This changes how the game draws; it is Charlie3's side and not begun. A
  simpler form needs no such change: any shader can read the light's points while it draws.
- **Fires:** place, size and how bright each burns just now, 16 at most.
- **He is not in that copy**, since he moves in every frame: he is lit where he stands but throws no shadow yet.
  Proposed, not built: each pixel near him asks 15 to 20 capsules how much of the sun and of the nearest flame they
  cover. For that the light gets the two ends and the radius of each capsule, every frame; a log and the bag the same
  way. The lantern that swings comes after that.
- **What it costs the graphics card** at 1280 x 720: 3.5 to 5.2 ms on the laptop's small card, 1.4 to 2.4 on its large
  one (an earlier version). That is the light alone; writing depth and faces comes on top and is not measured. On a
  phone nothing is measured; bob3 guesses 10 to 25 ms, so a phone gets the simpler form, with fewer points a frame.
- **If he should see the ground** (G2 and G3): the same copy, walked by the processor, can answer "how high is the
  ground here". Offered, not measured. All of this is under zimr's own license.

### 5.11 Ways that were weighed and left

- **A ragdoll in the game's own engine** (`robot_maximal.zig`): everything in one engine, but another body than the
  one that was trained; he would have to learn again, and his lessons know only `robot.zig`.
- **A picture of him over the old capsule**, as most games do: against R1. It stays the way far friends are drawn.
- **All loose things in his equations, always:** the simplest rule, and exact; but each point where things touch costs
  a row as long as the whole model, the cost grows with the square of their number, and the valley has hundreds.
- **A helping force that holds him up on bad ground:** he hangs in it like a puppet, and it hides what he cannot do.
- **The real cubes from the first day:** he falls at the first step until the third night.
- **One player's device computes everybody:** the others would feel their own legs a tenth of a second late.

---

## 6. What could go wrong

| | | What we do |
|---|---|---|
| W1 | On a hill he looks wrong in G1: no lean, feet off the ground | feet set on the cubes, hips lowered by the lower foot; the valley's first ways are gentle; G2 after one night |
| W2 | He catches on trunks and leaves: his shoulders are wider than the old hiker | leaves let him through and slow him; ways are two cubes wide; the leader turns the shoulders |
| W3 | Too slow on the phone | 5.9; fewer places for things; a smaller network for phones |
| W4 | The hands miss what one looks at, or reaching makes him fall | a leader's arm bent to it; the soft spring of 5.5; the lesson of the 26th |
| W5 | Taking on and letting go makes things jump | it happens a meter away, not in the hand; the check: a log rolled through the border keeps place and speed |
| W6 | The camera sees only leaves | idea 12, tried in the thickest wood first |
| W7 | It is slow and heavy to play | the trail gets good quickly: three walks, not thirty; Simon plays it every evening |
| W8 | He falls when he turns about at a run, his weakest side today | the stick is turned for him over half a second while he runs; the nights go on teaching changes |
| W9 | The page gets heavy: 3.6 MB of game and 15 of him | short numbers for the network, half of it; he is loaded while one looks at the lake |

---

## 7. The order of the work

### Dec 25, from 09:00

1. **The night is read** (Alex): which follower and which leader go into the game.
2. **What he can do already** (Alex, half an hour on the processor): how often he falls with 0 to 15 kg on the back,
   with one hand told a place in the air, on snow, on a tilted floor; and what a frame of his costs in a browser, on
   his feet and down.
3. **He as a part that any program can hold** (Alex): made from his files, told the stick, stepped in a world that is
   handed to him, asked for his pose. 5.2's list of what stands in the way is this step's list. The lab and the game
   use the same part.
4. **Meanwhile the game gets rid of things** (Charlie3): the new page, 9.81, the inventory and all text out, a camera
   behind the old capsule. So the game can be looked at before he is in it.
5. **He walks in the valley** (Alex with Charlie3), G1: first without a picture, from the clearing to the lake and
   into the wood, his falls counted; then on the screen, in the woods' light, with his shadow. *The first thing Simon
   tries, on the laptop and then on the phone.*
6. **He touches things** (Alex): taking on and letting go. Then **the hands**; Charlie3 gives machete and matches a
   body.
7. **The bag** (Charlie3, on 6).
8. **Two players** (Eliot, in the cloud): 5.8's messages, tested with two programs and a bad net; walking alone at
   first.
9. **The night's lesson** (Alex, with Bob2 for the obstacle takes): slopes and loads, rehearsed by 20:00.

bob3's light comes in where it is ready (5.10): the fires, then his shadow, then the lantern. *A good day:* 1 to 5 are
done, 6 works for a stick and a log, 9 runs in the night.

### Step 3, closer (read in the code tonight, nothing built)

Most of it exists. `robot_lab.ChunkShow`, started with `.ordered`, is "he alone, told the stick" already: `start` from
the model, a clip, the policy's file and a place, then each frame `wish.input`, `stepForFrame` and `drawnPoseInto`
(the lab's page does it at `geno_lab.zig:2206`). What the game needs beyond that, in this order, each its own commit:

1. **One physics step at a time.** `decide` takes his two steps at once, 30 times a second. The game steps 60 times,
   and each of his steps has to see what the game's world has just found: so `Fleet.step` in three parts - begin, one
   step, end - and `step` stays, made of them.
2. **His floor and the world's contacts together:** a third `robot_track.ContactSource`. `applyServo` is the only
   place where contacts are made: first `pushFloorContacts` with a floor of his own (tilted, with its friction), then
   what the world's owner adds.
3. **The game's world handed in:** no `floorWorld` of his own then, his `Bridge` laid into the game's world, and the
   game steps that world once for everybody.
4. **One listener for several bodies.** A world tells one listener what touches; a small one in front hands each
   contact to the body it belongs to.
5. **He sees his own 24 parts only:** `track.local` goes over all the bodies of the model today, the taken-on things
   too.
6. **He moves along** when the game moves its origin: his root and what he remembers, then `Bridge.teleported`.

*The check for 1 to 5:* with nothing but a flat floor, the same start and the same stick give the same numbers as
`ChunkShow` today, to the last bit, over a thousand steps. Then a second check with a body in the way: he walks into a
trunk, and nothing of him is inside it.

### After that

Dec 26: the bag, both hands at work, G2, trodden ground, two players at one log. Dec 27: G3 and with it the trail,
tired and cold, the tutorial of the buttons, a start and an end without a menu. Then rope, making, the woods that push
back.

---

## 8. How we know it is good

| | Bar |
|---|---|
| on a trail | under 0.2 falls a minute, at a person's 1.3 m/s |
| in the wild wood | under 1 fall a minute, and up again within 4 s |
| with 15 kg on his back, on a trail | as without, at three quarters of the speed |
| a log of 5.6 kg | taken at the first try nine times of ten, and carried 50 m |
| the frame | 60 a second on the laptop, 30 and then 60 on Simon's phone |
| two players | each sees the other at most 0.15 s late; nothing picked up exists twice |
| the screen | not one letter on it after the tutorial (a check in the build: play draws no text) |
| Simon | plays it every evening, and says what is not fun |

---

## 9. Journal

- **Dec 24, 21:00 to 21:45.** Drafts 1 and 2, written while the site was built. Charlie3 and a reader read the game's
  side for it, a reader and Alex the robot's. Nothing measured yet: the numbers in 5.1 are older ones. bob3 wrote what
  the light needs (5.10).
- **Dec 24, 21:40.** Step 3 of the day read in the code and written down closer (section 7).
