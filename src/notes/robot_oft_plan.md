# Robot oft - our simulated character in Outfirst Trails

**Status:** draft 3, Dec 24, with Simon's answers of 22:15 worked in. Nothing of it is built. What is still open
stands in section 4 and is asked one thing at a time; the order of section 7 starts on Dec 25, after the night
(09:00), on his go.
**What it joins:** the character of `robotgpu_plan.md` (4.27 the follower, 4.28 the generators of motion) and the game
of `cubyz_hiking_plan.md` (oft: Outfirst Trails). Where the two older plans say otherwise, this one counts.
**Words used here:** *he* is the character, a body of 24 parts that moves by the strength of his joints. *The leader*
is the motion he is to follow. *The follower* is the network that makes his body follow it. *The land* is the cubes.

---

## 1. What Simon asked for

Dec 24, 20:55:

> "Tomorrow we will focus on bringing our robot inside oft. It will become a third person game with a physically
> simulated character. Make a new plan called robot oft covering this merge. Brainstorm how we will actually do that.
> Ask me clarifying questions. Come up with ideas ask me if i like them. Olf will have no inventory. All objects in
> physics. Inventory in a physical bag we actually carry. No text on screen except the tutorial at the beginning, to
> teach buttons. Be ambitious. But: no story, no spoken lines. Multiplayer trail game"

Dec 24, 22:15, to the ideas and questions of draft 2:

> "I like 3. Bag is a thing. But he should not fall for no reason. We use physics for anim quality. He can sit and
> crawl in a cave or tent. Get up and run and climb using hands 45 degrees slopes and 1 meter obstacle. Maybe jump. No
> spilling the bag. Grab things with mouse left click. Use with right click. Buttons subject to changes. Maybe the
> teardown game control scheme works. No coop gameplay. No chests. Just objects in the world. No ownership. No hunting
> fishing fighting. No way to hit eachother. No way to die except starve, freeze, fall. Perrmadeath by default, maybe
> an easy mode. But starving freezing happen after a long while so the game is actually very easy and peaceful. I like
> 10. Devs never make not natural modifs. Just players. Animals rarely. Get a glimpse and they run just as real life.
> We want traps and fishing traps to get rabbits, fish. It is possible to see animals get caught if very patient but
> the game is about doing the trap run in the morning while friend gathers wood and berries and cook and share food at
> night. Move camp when no food left. Try to go up the mountain which might take three days. Very long draw distance.
> In the loading screen there is a picture of the mountain with the simple text try to climb this mountain. For speed
> we will try to be realistic, with sprinting hickers. We accept that the style will be wonky and weird like gangbeast
> but more physically real. We try to have no magic force but might need to for responsiveness. No magic force now.
> Walking ragdoll is the headline hook of our game. We are maximally different and focussed and weird and simple. I
> will probably not sell it. If i do we will replace all things that dont have appropriate licenses. 4 players at
> first. We will try 16 eventually. A single game. We can copy paste in a different folder for reference but we dont
> maintain it or try to share code."

Fixed by the two:

| | |
|---|---|
| R1 | Third person. The one on the screen is a simulated body. **The walking ragdoll is what the game is about.** It may look wonky and weird, like Gang Beasts, but more physically real. |
| R2 | No inventory. Every object is a body in the physics. No chests, and nothing belongs to anybody. |
| R3 | What one carries lies in a real bag that is really carried. **It never spills.** |
| R4 | No text on the screen, but for a tutorial at the start that teaches the buttons, and "try to climb this mountain" under a picture of the mountain while the game loads. |
| R5 | No story. Nobody speaks. |
| R6 | **He does not fall for no reason.** Physics is there for the quality of his motion, not to make him fail. |
| R7 | **No magic force** holds him up or moves things. Perhaps later, if he answers the buttons too slowly. |
| R8 | He walks, runs, and sprints as a fit hiker does. He sits. He crawls in a cave or a tent. He gets up. With his hands he climbs slopes of 45 degrees and things a meter high. Perhaps he jumps. |
| R9 | The left mouse button takes hold, the right one uses. This may change; perhaps it goes as in Teardown (5.7). |
| R10 | Several players in one world, 4 at first and 16 some day - **but nothing that needs two.** |
| R11 | No hunting, no fishing, no fighting, no way to hit each other. Food comes from traps, for rabbits and for fish, and from berries. |
| R12 | One dies of hunger, of cold or of a fall, and of nothing else. Death is for good; perhaps there is an easy mode. Hunger and cold take very long: the game is easy and peaceful. |
| R13 | We never put anything into the world that is not nature's. Only players do. |
| R14 | Animals are rare. One gets a glimpse and they run. Who is very patient may see one get caught. |
| R15 | One sees very far. |
| R16 | A day: the round of the traps in the morning, while a friend gathers wood and berries; at night one cooks and shares. Where no food is left, one moves the camp. Up the mountain it may take three days. |
| R17 | One game. The old one may be copied into a folder, to look things up; it is not kept working and shares no code. |
| R18 | It will probably not be sold. If it is, everything without a fitting licence is replaced first (5.13). |

Still true of what he said before: *"The game is about clearing a small area of thick forest to make a fire."* (Dec
23) *"It should be possible to walk in the forest easily"*, and a start beside a lake, a forest, a clearing and a
mountain (Dec 24). *"Have the character get up smoothly and reliably after getting shoved on the ground, and have him
stumble realistically and keep standing when pushed just a bit."* (Dec 19)

**What this changes in the game's locked decisions** (`cubyz_hiking_plan.md`, section 2): first person becomes third;
D1's "keeping 100% of existing Cubyz features" ends with the inventory, the recipes and the forged tools; the compass
is a thing in the hand (D4); the texts of D5 go, and so do its 2 minutes in the cold and 35 minutes without food
(5.12); D7 starts with 4 players; D10's body of 0.28 m becomes a real one, whose shoulders need two cubes; D13's keys
become section 5.7. D6, a world nobody has touched, stays and gets stricter: the two deer, the two foxes and the other
hiker who stand at the start today go.

---

## 2. The game in one picture

While it loads you see a mountain, and under it: *try to climb this mountain*. Then you stand behind somebody's
shoulder on the shore of a lake, and the same mountain is far away over the woods.

In the morning you go round the snares you set last night. One has a rabbit, two are empty. A friend has gathered wood
and berries meanwhile. Rain comes; you crawl into the tent and sit there. In the evening you light the fire and cook,
and put the food down where anyone can take it. After a few days the snares stay empty. You fold the tent, put it into
the bag, put the bag on your back, and go on toward the mountain: through the wood on the way you cut yourself, up the
scree on hands and feet, over the rocks. For one second there was a deer. High up it is cold and nothing grows that
burns: who wants to reach the top carries wood.

Not one word was on the screen, nothing was counted, and he never fell without a reason.

---

## 3. Ideas

### Decided by Simon

| Idea | | |
|---|---|---|
| **3. The bag is a thing** | yes | It has weight and one sees it on him. One button takes it off and opens it on the ground; you look in and take things out with the hands. What does not fit does not go in; what is long sticks out. Nothing ever falls out. One can put it down anywhere, throw it over a brook, hang it in a tree. |
| **10. Signs without words** | yes | A cloth on a branch, a heap of stones, a notch in a trunk, an arrow of sticks; footprints in mud, which rain takes away. All of them made by players, none by us (R13). The wooden sign one can write on today goes. |
| **6. The mountain** | in his form | From the start one sees the top. To get there is the only goal the game ever names. |
| **2. Two hands, a button each** | changed | One button takes hold, the other uses (R9). Which hand it is, he knows himself. |
| **14. Animals** | changed | Rare, shy, gone in a second. No bear. |
| **5. Two carry what one cannot** | no | R10. |

### Not yet spoken about

Each fits the rules; Simon likes it or not.

**1. The trail is what makes him walk well.** On wild ground he steps high and goes slower. Where people walk often
the ground gets flat by itself; where one cuts a step, the step is there. So a trail is no decoration and brings no
points: one feels it in his legs - he is faster there and gets less tired, most of all under a heavy bag. He does not
fall more often off the trail (R6). The land can do it already: a cube can lose any of its eight corners, with exact
collision (`voxel.zig`, `stairSubBlockBit`), and a 33 cm step cut once is two steps of 17 cm, a house's stair.

**4. His body says what words said.** Tired: his joints really get weaker, he bends and steps lower. Cold: he shivers
and pulls his arms in. Hungry: he holds his belly and goes slower. By the fire it comes back. *This is no longer only
pretty:* without text and with death for good, his body has to warn you, a day before it is serious.

**7. A rope.** It pulls the bag up a rock, makes a rail along a steep place, binds a raft.

**8. Making is putting together.** No recipes and no list: hold a stone against a stick, wind a cord around them, and
it is an axe. A torch, a snare, a shelter of branches and a raft are made the same way: by what they are.

**9. One joins by a link.** Whoever opens the link stands on the trail. No menu, no name, no code. To sit down is to
pause and to save; the next day he sits where he sat.

**11. The woods push back.** A branch bends, holds him and springs back until it is cut. A felled tree really falls,
and rolls down the hill. It pushes him aside; it never kills (R12).

**12. The camera is a friend who walks behind.** It comes closer in thick woods, looks over the shoulder when a hand
is out and down into the bag when it is open, and rises where the view opens. Leaves between it and him thin out.

**13. Light one wants to walk to.** A lantern that swings on the bag, fires that shine through the trunks (bob3's
light that bounces), his long shadow.

New, out of his answers:

**15. The picture that loads is the mountain itself.** No drawing: the first thing the game makes is *this* world's
mountain, coarse and far, which takes a moment. The words stand under it. While one looks, the land nearer by fills
in; the words fade, and one is there. No menu, no cut.

**16. He looks after himself at an edge.** Walking, he stops before a drop that could kill him; only who keeps
pressing, or runs, goes over. It is no wall: his own legs stop. With death for good, nobody should die of a slipped
thumb.

**17. The rabbit comes if you sit still.** Snares catch by the clock while nobody is near. But who sits down in cover
and does not move for some minutes sees a rabbit come out of the ferns, and perhaps go into the snare.

**18. Every fall is a lesson.** When he falls in a game of Simon's, the game keeps the last three seconds - his pose
and the stick, nothing else. The next night begins some of its episodes exactly there. So what goes wrong in play by
day is what he learns by night, until R6 is true.

*My choice for the first version one can play:* **3, 1, 4, 10, 15, 16**, with 12 as far as they need it, and **18**
from the first evening on.

---

## 4. Questions

### Answered

| | Question | Simon's answer |
|---|---|---|
| Q2 | A person's speed? | Yes, realistic, with hikers who sprint. |
| Q3 | One button for each hand? | No: left takes hold, right uses. May change. |
| Q4 | What can go wrong? | Hunger, cold and falling, for good, but after a very long while. |
| Q5 | Will it be sold? | Probably not. If so, what has no fitting licence is replaced. |
| Q6 | A new page beside the old one? | No: a single game. The old one at most as a copy to look things up. |
| Q8 | How many at once? | 4 first, 16 some day. |

### Open, in the order they are asked

| | Question | My answer |
|---|---|---|
| Q1 | **How real is the ground on the first day?** He has never walked on uneven ground. (a) Real at once: he falls all the time until the nights have taught him. (b) At first his body walks as on a flat floor, and the hills are only in the picture; trunks, stones, logs and pushes are real. Each night then gives him a piece of the real ground, and only what he can walk on without falling (5.3). | b. It is the only way to keep R6 from the first day, and it needs no force. |
| Q9 | **How long is a day, and how far is the mountain?** Today a day has 20 minutes, 5 of them night, and the mountain stands 110 m high just behind the lake. | A day of 40 minutes, 10 of them night. The top 2.5 km from the lake and 500 m above it. A fit hiker who does nothing but walk is up there in about 70 minutes; with traps, wood and camps that is three days, two hours of play. |
| Q10 | **What is left when somebody dies?** | The world stays, with everything anybody built. His body and his bag lie where he fell, and whoever finds them may take what is in it. He begins again as another hiker, at the lake. In easy mode he wakes at the last fire. |
| Q11 | **What does he do in water?** It stops nothing today, the lake is 3 to 6 m deep, and one does not drown (R12). | He wades in up to his hips; there his legs stop, as at an edge (idea 16). He never learned to swim, and LAFAN1 has nobody who does. |
| Q12 | **What becomes of the game's old tutorial?** It has 11,945 lines and quotes the code that goes now. | It stays as it is, with the old copy. A new, shorter one is begun for oft and grows with each step. |
| Q13 | **Where do players meet?** The published page cannot bring anybody together today. | On the small server that Simon already has on Render, as `deploy-render.md` says: its address goes into the page. |
| Q7 | **How does he look?** | To be seen, not said: tomorrow two pictures of him in the woods. My favourite is his own 21 shapes, round and a little too thick, in a coat of the player's color, with big boots and a hat: then one sees exactly what touches what. The other is a figure of boxes, like the land. |

---

## 5. How he gets into the world

### 5.1 What there is (read in the code on Dec 24)

**The land and the game** (Charlie3 and a reader, at 2f6b1b60):
- A cube is 1/3 m. The land is one static body that answers "which solid boxes are in this region?"
  (`queryVoxelGridAabb` in the game's `physics.zig`), with the sides that are open and the friction: 0.7 on most
  ground, 0.28 on snow. Carved cubes answer with their exact parts. At most 256 boxes for each shape: no limb comes
  near that.
- Every slope is a staircase of 33 cm steps: a slope of 45 degrees is one cube up for each cube forward, and a meter
  is three cubes. Leaves are as hard as stone; ferns, reeds and water stop nothing.
- Cubes fine enough to stand on are loaded 32 to 53 m around *this device's* player only.
- Today's hiker is no body of the world but a sliding capsule, 1.62 m high and 0.56 m wide, 60 steps a second. He
  walks 5.4 m/s, runs 8.8, jumps 1.9 m, and things fall with 24 m/s2.
- Loose things are single boxes: a twig 0.45 kg, a branch 1.85, a log 5.6, a stone 4.2, a dug cube 2.0. The game
  remembers 512 pieces of wood and gives 96 of them a body at once. On a long walk the strewn sticks fill that list,
  and the wood somebody laid down at an old camp is forgotten; Charlie3 repairs it. No joints are used. The machete,
  matches, flags, compass and snares have no body at all, only a number.
- Things on the ground are saved only if they are wood or food.
- "The inventory" is named by 584 lines in 11 files; about 1,200 lines go and 1,300 are written anew. 46 messages
  teach the game by text today.
- The eye is asked for in one place (`eyePositionLocal`), by the picture, the choice of lamps, the shadows and "is it
  under water": the camera behind him comes in there. Everything that moves is drawn as boxes, 4,096 at most.
- The engine reads gamepads; the game does not yet.
- A frame on Simon's phone, at night in the woods: 8.3 ms on the processor, of which **5.2 are menus and text**.
  Without them about 13 of 16.7 ms are free there, and about 14 on the laptop.
- Players are pictures without a body: 42 bytes, 15 times a second. What a guest picks up is told to nobody;
  Charlie3's repair, built but not yet in main, tells it and gives each thing one number in all games. *Who moves a
  thing must still be designed* (5.8).
- On the published page nobody can join anybody: it looks at its own address for a server where players meet, and that
  one only hands out files (Q13).
- A look passes through a thing made of several parts (`zimrphysics.zig`: "not implemented yet"). So nobody could look
  at a bag, an axe or a tent and take it. A repair of some 20 lines comes first.
- Natural caves are there, but 3 m of ground lie over them everywhere: none opens to the air. What one can enter today
  are shelters in steep slopes, 3 m high. Snares for rabbits and traps for fish are there, and catch by the clock,
  also far away, but only while no player is within 24 m (18 for fish). There is no tent.
- One sees 973 m by default, on every device, 486 m at the lowest setting and 1.9 km at the highest.

**The character** (a reader and Alex, at 2f6b1b60):
- 24 parts, 21 shapes, 60 kg, 1.65 m, 75 ways to move; 60 steps a second and 9.81, one step for each step of the game.
- **He runs in the page already, all of him on the processor.** Measured before, for a smaller network: 0.34 ms for
  most decisions and 0.57 ms for every third on this laptop, two to three times that in its browser; a step of his
  physics 0.6 ms on the phone. Today's network is 2.4 times as large; its time in a page is written nowhere.
- *While he is down* he thinks five plans ahead at once: 8 to 10 ms in one frame in the laptop's browser.
- **He needs no leader.** Alone he takes the stick and moves; there he falls least of all (n42: 0.09 a minute alone,
  0.14 behind the generator, 0.20 behind motion matching). Walking on he never fell in 8 minutes; turned about at a
  run, 24 times in 11 minutes. *So R6 is nearly true for a calm stick, and far from true for a wild one.*
- **He can be told where one hand shall be** in 0.13 s, and finds the rest of the motion himself: he learned it with
  any of six parts told or not told (hips, head, hands, feet). Always from a motion he knew, never toward a thing.
- **He is far too strong.** His joints are springs without a limit; he would lift a car. "Too heavy", "tired" and
  "torn out of his hand" need a person's limits first, and he has to learn with them.
- His feet learned on a floor that hardly slides (friction 2.0). The game's ground is 0.84 to them, snow 0.53, gravel
  0.42; at 0.71 a foot once slid 28 cm in two seconds of standing.
- He sees the height of each of his parts over a flat floor at zero, and nothing of the ground.
- *He knows* walking, running, sprinting, turning, lying down, getting up and dancing. Never met: crawling, sitting as
  a way to stay, climbing, jumping; uneven ground, slopes, another friction, loads, a thing in his hand.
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
be left out of what he sees; the game moves its origin every 256 m, and he has to move along; and his shapes would
carry the layer of the land, so that a look from behind him takes his back for a cube - he needs a layer of his own.

### 5.3 The ground: he gets what he can walk on

He was trained on a flat floor. A 33 cm step is a wall to him, and smoothing a staircase of cubes makes a ramp of 20
to 30 degrees, which he has never met either. So the land comes to him in parts, and the game is whole after each:

| | His floor | What the eye sees | When |
|---|---|---|---|
| G1 | Flat. The land's height, smoothed over about two meters, is taken out before his step and added after it. | He walks up and down the hills; his feet are set on the cubes when he is drawn. Trunks, stones, logs and pushes are real. | Dec 25, with last night's follower |
| G2 | A tilted plane, with the true pull of the earth | He leans into the slope, goes slower uphill, slides on snow | after the lesson "slopes" |
| G3 | The cubes themselves, half steps, roots and stones | He steps over and onto things: the trail matters (idea 1) | after the lesson "steps" |
| G4 | Steep land and rocks, with his hands | On hands and feet up 45 degrees; onto and over a meter | after the lesson "climbing" |

- **The rule that keeps R6:** no kind of ground is given to him before a trial on it of ten hours, without a picture
  and without pushes, in which he falls less than once an hour. Until then he walks on it as in G1.
- How much of the land he feels is one number for each kind of ground. It is shown to us, never to the player, and it
  only ever goes up.
- G1 is honest about one thing: on a hill he feels no hill. It is no force on him: his floor is another one than the
  eye's. Everything else that touches him is real. What stands less than 45 cm over his floor belongs to the floor
  (the old hiker's step); what is higher is a thing he can walk into, and before G4 he goes around it.
- The height that is taken out is that of the cubes that are really there, looked for from his hips down, not that of
  the rule the land is made by: else he would walk on air over a pit and on the roof of a shelter.
- The land is not told who asks it what is solid. So it is laid into the world two or three times, each time for
  another layer: ground and trunks; leaves, which slow him and let him through; and for his legs the ground without
  what stands less than 45 cm over his floor. No copy of the land is needed.
- His floor keeps the friction he learned on until the lesson of the 25th has taught him others.
- A cliff is not smoothed: where the land falls faster than one to one over more than two meters, his floor drops too,
  and he really falls. That fall has a reason.
- What touches his hands, chest and head is always found where it is drawn, among the real cubes; only the floor under
  his feet goes through the table above.

### 5.4 Who leads him, and how he stays on his feet

Three leaders, all of them in the lab today: **alone** (the network makes the motion itself), **motion matching** (it
costs next to nothing: 5 to 30 millionths of a second a step), **the generator**. In the game he goes alone first;
motion matching leads him where feet have to come down right. The generator follows when it is small enough for a
page: tonight trains the first one of that size (`04_small`).

A leader knows a flat floor only. For G2 to G4 a small part between the two lifts his motion onto the land: each
standing foot onto the ground under it, each swinging foot over the highest edge on its way, a resting hand onto what
it rests on, the hips as high as the feet allow, the body upright. The follower is told where feet and hands shall
come down; if that is not enough, he gets the heights of a small patch around him.

**No fall without a reason, and no force that holds him.** What there is instead, in this order:

1. *The wish is one a body can follow.* The buttons are heard at once, but the speed he is asked for changes as a
   runner's can: a turn about at a run goes through a few braking steps. That is where nearly all of his falls come
   from today.
2. *He thinks ahead.* The lab has it: when a fall is coming he tries five plans at once and takes the one that stands.
   It costs nothing while he is fine.
3. *He learns what the game asks.* The night's course is made of the sticks of real play, and begins where he fell
   (idea 18).
4. *And when he does fall* - pushed, over a log, off a rock - he catches himself and gets up without a button.

### 5.5 Hands and the bag

- **Which hand:** you look at a thing and take hold; the free hand that is nearer goes there, both for what is heavy
  or long. "Use" goes to the tool, if one of his hands holds one; else it throws what he took last.
- **Reaching:** he is told the place of that hand and finds the rest himself, balance included. He has practised this,
  though never toward a thing: it is tried first, since it costs nothing. If it is not good enough, a leader's arm is
  bent toward the thing by its two bones.
- **Holding:** within a few centimeters the hand closes: it is tied to the thing (`weld`). That is no magic force:
  what the tie gives the thing, it takes from his hand, and he has to carry it with his own legs. It stands for the
  fingers he does not have. The tie breaks at a person's grip, and what gets caught is torn out of his hand. *The
  spring that pulled the thing the last bit into his hand (draft 2) is out (R7); if he misses, he reaches again.*
- **A person's strength:** each joint gets a limit, as strong as a person's (the knee about 250 Nm, the shoulder about
  100). Until he has learned with it, a thing is too heavy by rule: over 25 kg the tie does not hold.
- **Using:** the hand follows a short path - raised, then struck toward what you look at. The blade's real speed
  decides what is cut. A blade never touches a person (5.8).
- **The bag** is a body like the others: a box of five sides, 40 x 30 x 55 cm, and a lid. On his back it is tied to
  the chest. **What lies in it is tied to it, always** - on his back, on the ground, open, upside down, when he falls:
  nothing rattles and nothing ever falls out, but the weight and the balance are true. Only a hand takes something
  out, and only when it is open.
- **Things that were only a number get a body**: machete, matches, compass, cloth for signs, snare, fish trap, food.
  What burns, warms or cuts asks the thing itself, no longer a count. And every thing on the ground is saved, or a
  world would forget them all.
- **New: a tent.** A roll of cloth of 40 cm in the bag. Used on flat ground it stands, 2 m long and 1 m high, with an
  opening one crawls through. It keeps off rain and wind.

### 5.6 What the nights teach

What the moves of R8 can be learned from, counted tonight in 31 of the 77 takes of LAFAN1 on this machine (the heights
of hands, feet, hips and head, six looks a second):

| Move | What there is | |
|---|---|---|
| sprint | two takes, 9 min; a twentieth of it faster than 4.4 and 4.9 m/s, at most 5.7 | in today's lesson already |
| get up, lie down | 30 pieces | in today's lesson already |
| crawl | 8 min on hands and knees, 3.5 min flat on the belly | to be cut from the "ground" and "obstacles" takes |
| sit | a minute and a half | enough to go down, stay and get up |
| climb onto something | 225 climbs of 40 cm and more in 63 min; **58 of 85 cm to a meter** in under 3 s, in 24 of them a hand rests on the top first; the highest places 2.1 to 2.3 m | the takes do not say what they climb: where a foot or a hand rests in the air there was a top, and a box is put under it |
| up 45 degrees with the hands | none | crawling and climbing takes laid onto a tilted floor; his physics corrects the rest |
| jump | 8 min | later |

Each night from nothing, as always. The lessons are in the order of how little code they need and how much the game
needs them:

| Night | He learns | What the training needs for it |
|---|---|---|
| Dec 24 | as laid out: his own motions, corrected | nothing, it stays as it is |
| Dec 25 | **the game's stick** (5.4), **slopes** to 25 degrees, **slippery** ground, **loads** on the back to 15 kg | a course made of real play; a floor of his own for each character, tilted, with its own friction; his heights seen over that floor; a leader lifted onto it; a load as a force on the chest |
| Dec 26 | **crawling and sitting**, and **steps** of 17 and 33 cm, roots, stones | the takes cut, "how low" as one more number of the input; a height for each point of the floor, and the steps' front sides |
| Dec 27 | **climbing** with the hands, 45 degrees and one to three cubes; **hands** at a place he is told, with 0 to 8 kg in them | boxes under the climbing takes; places for the hands that no motion has |
| after | **a person's strength**, **weak and strong** (60 to 100 % of it), jumping, falling down a slope | a limit on each joint, and its walk back; one number for each character |

The dance is no part of the game. If the nights get too short for all this, it is the first thing to leave the
lesson - on Simon's word, since he asked for it.

### 5.7 The buttons

| | mouse and keys | pad | phone |
|---|---|---|---|
| walk | W A S D | left stick | left thumb, anywhere |
| look | mouse | right stick | right thumb, anywhere |
| **take hold** of what you look at; again: lay it down | **left click** | right trigger | touch the thing |
| hold it where you look, to put it down exactly | left button held | trigger held | finger held |
| nearer, farther | wheel | up, down | two fingers |
| **use** the tool he holds; without a tool, throw what he holds | **right click** | left trigger | a round field at the right edge |
| sprint | Shift | the stick pressed | the thumb pulled far |
| lower: crouch, then crawl; held: sit down | C | B | a field at the left edge |
| climb | walk on against it | the same | the same |
| jump | Space | A | a field at the right edge |
| the bag: off and open, closed and on | B | Y | a small picture of the bag |

*Teardown* (read tonight in two guides made by players, not in the game itself): the right button held takes hold, the
wheel moves the thing nearer or farther, the left button uses the tool and, while something is held, throws it; W A S
D, Space, Ctrl to crouch. So ours is the same scheme with the two buttons the other way round, as Simon said it. *One
thing is different on purpose:* there one holds the button down for as long as one holds the thing. He carries a log
for minutes, so a click takes it and a click lays it down.

The tutorial shows one button at a time, at the moment it is of use, and never again: walk to the lake (walk, look),
take a stick (take hold), put it into the bag (the bag), light the fire (use).

### 5.8 Several players

- **Each device computes its own player's body**, and the things that body has taken on. Nobody waits for the net to
  walk; and the fine land is loaded around each player's own device only, so nobody else could compute him.
- The others get his pose, 15 to 20 times a second, about 140 bytes, and show it a tenth of a second late.
- **Nobody can hurt anybody.** Two bodies stop each other, but what one player's body, tool or thrown thing can push
  another with is capped below what makes him take a step. Without the cap a shove beside a cliff would kill (R11,
  R12).
- **Nothing belongs to anybody.** For the computers one device at a time moves a loose thing: that of whoever touched
  it last; it tells the others where it lies. The player never notices. If two take hold of the same log, the first
  one has it.
- The land's changes, cut and trodden cubes, go through the host, in order.
- 4 players first. For 16, those who are far away are sent once or twice a second instead of twenty times, and a camp
  sends only what changed: today the host sends all of it twice a second, some 77 KB a second to each guest when its
  list is full.
- **Where players meet** (Q13): a small server brings them together, after that they talk to each other directly.
  `tools/render_server.zig` is made for it.

### 5.9 What a frame may cost

| | laptop | Simon's phone |
|---|---|---|
| the goal | 60 a second | 30 for the first version, then 60 |
| free on the processor, no menus and text | 14 ms | 13 ms |
| he, his leader and the things near him may take | 3 ms | 8 ms |

*Measured first tomorrow,* with today's network. From the older numbers I expect 1 ms on the laptop, 3 every sixth
frame; three times that on the phone. *The danger is when he is down, or about to fall:* five plans at once in one
frame. They are spread over the frames of a decision, and a phone gets two of them. If he is still too slow, his
networks go to a second thread (a web worker, as the motion matching page has one) or to the graphics card, and his
body stays where it is.

### 5.10 The light (bob3)

Light that bounces, from the sun, the sky and fires, runs since today in a lab of its own (`examples/forest_light`).
**It does not go into the game yet:** Simon said so tonight, as bob3 reports, and wants the lab's next steps first.
This is what it will need then, written by bob3:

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
- **If he should see the ground** (G2 to G4): the same copy, walked by the processor, can answer "how high is the
  ground here". Offered, not measured. All of this is under zimr's own license.

### 5.11 The land: far, high, and nobody's

- **The mountain** (Q9) grows from 110 to about 500 m and moves from behind the lake to 2.5 km away. From the shore it
  then stands 11 degrees high, over the trees across the water: one always knows where one is going. It needs a coarse
  grid of its own: today each square kilometer has one landmark, all of it within 335 m of its middle. The trees,
  which end at 74 m at the latest, and the snow, which begins at 66 m, have to rise with it.
- **The view** has to reach past it: 3.5 km instead of 1.9. The land is drawn in rings of ever coarser cubes, the
  coarsest now 10.7 m wide; one more ring of 21 m cubes does it, in the same proportion as the rings before it. The
  haze has to get thinner: today's would hide half of a mountain 2.5 km away. What all this costs is measured before
  it is promised, on the phone too.
- **Caves that open** (R8): a small change of the rule the land is made by.
- **Worlds saved until then do not open any more.** A land comes out of one number, and only what somebody changed is
  saved: another rule is another land.
- **Light on the far land** (bob3's idea of tonight, not built; it stays in the lab like the rest of 5.10): the light
  near one fades out 160 m from the eye. Beyond that the land is only heights, and three numbers for each place are
  enough: how high the shadow reaches there, how open the sky is, what the land around throws back. The game would
  hand over the height and the mean color of each place. With Q9's numbers the mountain's own shadow then crosses the
  valley every evening, at 7 to 23 m a second, and its top still shines for about two minutes when the lake lies in
  the shade (computed). More in `cubyz_light_plan.md`, section 7.
- **The way up**: woods, then scree and slopes for the hands, then rock and snow. Nothing on it is built by us (R13):
  where a way is needed, the land has a ledge or a gully.
- **What goes:** the animals and the hiker at the start; the sign one writes on; the texts. *What stays:* the fallen
  trunk in the clearing, which nature could have put there.
- **Food runs out.** The land knows it already: each piece of 64 m has its own yield, which sinks with every catch and
  comes back over days. That is what makes a camp move (R16).
- **Traps one can watch** (idea 17): today nothing is caught while a player is within 24 m. That becomes: while a
  player within 24 m *moves*.
- **Animals:** a deer, a fox, a rabbit, one for a few hundred meters of way; it hears a runner earlier than one who
  walks, and is gone.

### 5.12 Hunger, cold and falling

Proposed numbers, to be played with. A day is Q9's.

| | From well to dead | What one sees long before |
|---|---|---|
| hunger | three days without any food | after one day he goes slower and holds his belly |
| cold | in the valley two nights in a row without fire or tent; on the snow one | he shivers from the first hour of the night on |
| a fall | only when his hips or his head hit the ground faster than 12 m/s, a drop of some 7 m | he stops at the edge by himself (idea 16) |

- Any smaller fall: he lies a moment, gets up, and walks stiffly for a while.
- Today one freezes after 2 minutes away from the fire at night and starves after 35. Both go.
- **A death must never be our mistake.** A hole in the land or a bad contact can throw him; so a fall counts only when
  he really went down through that much air, and the game keeps his last three seconds so that we can look at them
  (idea 18).

### 5.13 If it is ever sold

What would have to be replaced; nothing on it is done now, but nothing new is added to it without a need:

- the land, its drawing and all of `examples/cubyz`: a port of Cubyz, GPLv3;
- everything he learned from LAFAN1 (CC BY-NC-ND 4.0): his network, the generator, the motion takes;
- what `LICENSE` calls not cleared yet: `character_flow` and `kit_mlp`, and what builds on them, `motion_code`,
  `robot_imaginer` and `robot_geno`. They follow published code that had no license on Dec 24; its authors would have
  to be asked for one.

### 5.14 Ways that were weighed and left

- **Two games side by side, sharing the land's files** (draft 2): Simon wants a single one (R17).
- **A ragdoll in the game's own engine** (`robot_maximal.zig`): everything in one engine, but another body than the
  one that was trained; he would have to learn again, and his lessons know only `robot.zig`.
- **A picture of him over the old capsule**, as most games do: against R1. It stays the way far friends are drawn.
- **All loose things in his equations, always:** the simplest rule, and exact; but each point where things touch costs
  a row as long as the whole model, the cost grows with the square of their number, and the valley has hundreds.
- **A helping force that holds him up on bad ground:** against R7; he hangs in it like a puppet, and it hides what he
  cannot do. If it is ever needed, `Gains.assist` is there.
- **The real cubes from the first day:** he falls at the first step until the third night (R6).
- **One player's device computes everybody:** the others would feel their own legs a tenth of a second late.

---

## 6. What could go wrong

| | | What we do |
|---|---|---|
| W1 | He falls without a reason after all | 5.4's four means, in their order; the rule of 5.3; every fall is kept and learned from (idea 18). A force that helps only on Simon's word |
| W2 | On a hill he looks wrong in G1: no lean, feet off the ground | feet set on the cubes, hips lowered by the lower foot; the valley's first ways are gentle; G2 after one night |
| W3 | He catches on trunks and leaves: his shoulders are wider than the old hiker | leaves let him through and slow him; ways are two cubes wide; the leader turns the shoulders |
| W4 | The buttons feel slow: he brakes before he turns | he looks and leans at once, only the feet follow; measured from the button to the first motion, at most a tenth of a second |
| W5 | Too slow on the phone | 5.9; fewer places for things; a smaller network for phones |
| W6 | The hands miss what one looks at, or reaching makes him fall | a leader's arm bent to it; the lesson of the 27th, or earlier if it is bad |
| W7 | Taking on and letting go makes things jump | it happens a meter away, not in the hand; the check: a log rolled through the border keeps place and speed |
| W8 | The camera sees only leaves | idea 12, tried in the thickest wood first |
| W9 | Too many lessons for a night of eleven hours | one or two new ones a night; the dance leaves on Simon's word; a move that is not learned yet is not in the game |
| W10 | The mountain is too much land | only its skin is made; far away it is a few hundred coarse chunks; measured first |
| W11 | Trodden ground makes pieces of land anew all the time | timed first; a foot changes a cube only after many steps, and a piece is made again at most every few seconds |
| W12 | The page gets heavy: 3.6 MB of game and 15 of him | short numbers for the network, half of it; he is loaded while one looks at the mountain (idea 15) |

---

## 7. The order of the work

### Dec 25, from 09:00

1. **The night is read** (Alex): which follower and which leader go into the game.
2. **What he can do already** (Alex, half an hour on the processor): how often he falls for nothing with a calm stick,
   a turning one and a sprint; with 0 to 15 kg on the back; with one hand told a place in the air; on snow; on a
   tilted floor; and what a frame of his costs in a browser, on his feet and down.
3. **He as a part that any program can hold** (Alex): made from his files, told the stick, stepped in a world that is
   handed to him, asked for his pose. 5.2's list of what stands in the way is this step's list. The lab and the game
   use the same part.
4. **Meanwhile the game gets simple** (Charlie3), once the co-op repair is in main, since it touches the same files.
   The old one is copied once to `C:\dev\cubyz_before_oft`, outside the repository, where nothing builds it; the
   commit it was taken from is written here. Then in place, each its own commit: 9.81 and a person's speeds; a camera
   behind the old capsule; animals, hiker and sign away; the texts; and last the inventory, together with the bodies
   for machete and matches (step 6), so that the game never stands without tools. So it can be looked at before he is
   in it. Title, worlds, settings and the way to join stay behind Escape until idea 9 is decided. *The folder's name*
   changes from `cubyz` to `oft` on an evening when nobody has work open in it.
5. **He walks in the valley** (Alex with Charlie3), G1: first without a picture, from the clearing to the lake and
   into the wood, his falls counted; then on the screen, with his shadow. *The first thing Simon tries, on the laptop
   and then on the phone - and the two pictures of how he may look (Q7).*
6. **He touches things** (Alex): taking on and letting go; then the left button. Charlie3 makes a look meet things of
   several parts, and gives machete and matches a body.
7. **The bag** (Charlie3, on 6).
8. **Several players** (Eliot, in the cloud): 5.8's messages, tested with two programs and a bad net; walking alone at
   first, then things.
9. **The night's lesson** (Alex): the game's stick, slopes, loads, rehearsed by 20:00. Bob2 meanwhile cuts the takes
   for crawling, sitting and climbing, and puts the boxes under the climbs.

*A good day:* 1 to 5 are done, 6 works for a stick and a log, 9 runs in the night.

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

- **Dec 26:** the bag, the right button, G2, trodden ground, the tent; the mountain far away and the picture that
  loads.
- **Dec 27:** G3 and with it the trail; crawling into the tent and the caves; snare, fish trap, fire and food as
  things; hunger and cold in his body.
- **Then:** G4 and the way up the mountain, death and beginning again, the tutorial of the buttons, 16 players. Then
  rope, making, the woods that push back - what of it Simon likes.

---

## 8. How we know it is good

| | Bar |
|---|---|
| on every ground that is given to him, with the stick of real play | less than one fall an hour, over ten hours without a picture and without pushes |
| after a push, a trip or a slide | up again within 4 s, without a button |
| from a button to the first motion | a tenth of a second at most |
| with 15 kg on his back, on a trail | as without, at three quarters of the speed |
| a log of 5.6 kg | taken at the first try nine times of ten, and carried 50 m |
| the bag | turned over, thrown and fallen with, a thousand times: nothing is lost |
| the frame | 60 a second on the laptop, 30 and then 60 on Simon's phone |
| several players | each sees the others at most 0.15 s late; nothing picked up exists twice; no shove moves anybody a step |
| the screen | not one letter on it after the tutorial (a check in the build: play draws no text) |
| Simon | plays it every evening, and says what is not fun |

---

## 9. Journal

- **Dec 24, 21:00 to 21:45.** Drafts 1 and 2, written while the site was built. Charlie3 and a reader read the game's
  side for it, a reader and Alex the robot's. Nothing measured yet: the numbers in 5.1 are older ones. bob3 wrote what
  the light needs (5.10).
- **Dec 24, 21:40.** Step 3 of the day read in the code and written down closer (section 7).
- **Dec 24, 22:15 to 22:50.** Simon's answers, and draft 3 out of them. The night had been running since 22:02.
  Changed most: he must not fall for no reason (5.3's rule, 5.4's four means, section 8), no force in the hands (5.5),
  nothing for two (idea 5 out), a single game (step 4 of the day), death and its numbers (5.12), a far and high
  mountain (5.11). Counted for it: what LAFAN1 has of the moves he named (5.6). Teardown's buttons looked up (5.7).
- **Dec 24, 22:43 to 22:55.** Charlie3 read draft 3 against the game's code and found what it cannot do yet; bob3 had
  an idea for the light on the far land. Worked in: 5.1, 5.2, 5.3, 5.8, 5.11, Q11 to Q13, steps 4 and 6 of the day.
