# Robot oft - our simulated character in Outfirst Trails

**CLOSED on Dec 27, 2026.** The game has a repository of its own now, and this plan goes on there. Nothing is changed
here any more; this copy goes when `examples/cubyz` goes.

**Status:** draft 4, Dec 24: Simon's answers of 22:15 worked in, and the work cut into parts, as he asked at 22:51.
Nothing of it is built. What is still open stands in section 4, each with a proposal; since Dec 25, 07:25 he answers
them one at a time. **What the game is changed on Dec 25, at 14:44 and 15:37 (R12, R28 to R32): nobody dies and nobody
sleeps; one climbs a mountain, finds puzzles on the way, and lays them into a big square on the ground, to be solved
with friends whenever one likes.** Section 7 starts on Dec 25, after the night (09:00), on his word.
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

Dec 24, 22:51:

> "Make the plan more precise. You will be responsible for separating the plan in multiple parts and give them to
> cloud agents that are not on my laptop. Here on the laptop you will publish and build neural networks, because you
> have the gpu. Most features of the game will be built by agents on the cloud under your direction. Are you able to
> launch them yourself? I will tell you to do it explicitely, when you want me to do it. We will not have more than 3
> agents on cloud at the same time. Only agents that really need the gpu for their tests, like the renderings, will
> run on this machine. You are still the leader, and you start the network trainings at night. Make the plan more
> precise. Ask me questions for details and decisions for the game, with recommendations."

Fixed by the three:

| | |
|---|---|
| R1 | Third person. The one on the screen is a simulated body. **The walking ragdoll is what the game is about.** It may look wonky and weird, like Gang Beasts, but more physically real. |
| R2 | No inventory. Every object is a body in the physics. No chests, and nothing belongs to anybody. |
| R3 | What one carries lies in a real bag that is really carried. **It never spills.** |
| R4 | **As little text as possible, but for what one needs in order to play** (Dec 25): the name of what one is aiming at; a word when something is wrong with him, like "you are hungry"; at the start the opening words, *"stay warm at night, eat berries, place rabbits snares and fish traps. Cook food on fire. Try to climb this mountain. Good luck"*; and a few tutorials, for the buttons and for making things. That is all the instruction there ever is (5.7). |
| R5 | No spoken lines: the only voices are the players' own (R27). **No music, just sound effects.** No complicated menus (Dec 25). "No story" stood here until Dec 25, 15:37; now there is to be one, without a word if it can be (R32). |
| R6 | **He does not fall for no reason.** Physics is there for the quality of his motion, not to make him fail. On ground he has not learned yet he will, at first (5.3). |
| R7 | **No magic force by default.** An option gives him one that keeps him up and brings him to the speed the stick asks for; the nights have to make it needless (Dec 25, 5.3). Things are never moved by magic. |
| R8 | He walks, runs, and sprints as a fit hiker does. He sits. He crawls in a cave or a low shelter. He gets up. With his hands he climbs slopes of 45 degrees and things a meter high. Perhaps he jumps. |
| R9 | The left mouse button takes hold, the right one uses. This may change; perhaps it goes as in Teardown (5.7). |
| R10 | Several players in one world, 4 at first and 16 some day - **but nothing that needs two.** |
| R11 | No hunting, no fishing, no fighting, no way to hit each other. Food comes from traps, for rabbits and for fish, and from berries. |
| R12 | **Nobody dies, of anything** (Dec 25, 14:44; before, one died of hunger, cold or a fall, for good). Hunger and cold are two lines of text and nothing else: *you are hungry*, *you are cold* (5.12). |
| R13 | We never put anything into the world that is not nature's. Only players do. |
| R14 | Animals are rare. One gets a glimpse and they run. Who is very patient may see one get caught. |
| R15 | One sees very far. |
| R16 | A day: the round of the traps in the morning, while a friend gathers wood and berries; at night one cooks and shares. Where no food is left, one moves the camp. Up the mountain it may take three days; how many it really takes hangs on their length (R21). |
| R17 | One game. The old one may be copied into a folder, to look things up; it is not kept working and shares no code. |
| R18 | It will probably not be sold. If it is, everything without a fitting licence is replaced first (5.13). |
| R19 | Agents in the cloud are Simon's own matter: he starts one himself, once in a while, for a task of its own. Alex starts none, but writes work plans that stand on their own and proposes to Simon which of them another agent could do (Dec 25). On the laptop: the networks and the nights, publishing, and the game. |
| R20 | **One island, 4 km across, the same for everybody, always:** made by the rule, out of one fixed number. Its mountain stands in the middle, as far from the shore as one can see: 2 km for now. Cliffs, canyons, several ways to the top; different countries (biomes) around it. The land itself keeps the way interesting (Dec 25, 5.11). |
| R21 | A day has 11 minutes, a night 4. Both can be changed in the settings (Dec 25). Nobody shall worry about it more than that. |
| R22 | He starts with a backpack and a compass, and nothing else: no matches, no tent, no tool (Dec 25). |
| R23 | **Shelters are built of blocks - rock, wood, dirt - as in Minecraft, but with the hands:** a block that is hit loose goes into no inventory. It becomes a cube in the physics; one picks it up, carries it, and where one sets it, it holds fast. That takes longer than in other games, and that is all right (Dec 25, 5.5). |
| R24 | A fire is started with what one finds: flint and dry grass (Dec 25). |
| R25 | **Tools and traps are made by recipe, out of things laid on top of each other,** the machete first. *Stranded Deep* is the closest model (Dec 25, 5.5). |
| R26 | **Space is the limit, and weight slows him.** The bag holds 60 liters, four long things go outside it. With 15 kg he keeps nine tenths of his speed, with 30 kg three quarters. Weight never makes him fall (Dec 25, 5.5). |
| R27 | **Players talk with their own voices, and point with the arm.** No gestures on keys (Dec 25, 5.7, 5.8, `voice_work_plan.md`). |
| R28 | **"A casual puzzle game disguised as a hiking game disguised as a survival game"** (Dec 25, 14:44). At first it looks like a simple survival game; then it becomes the place where friends spend an evening together. No stress: the most peaceful game there is. As it goes on it gets more abstract. |
| R29 | **Puzzles.** What one finds in the world are puzzles: go puzzles first, out of our own go game, then other kinds. **They look as if nature had made them:** a flat stone whose cracks cross like the lines of a board, dark and light pebbles in it (Dec 25, 15:37). One solves them when one likes, best at night while the food cooks. Solving one gives nothing (5.15). |
| R30 | **Nobody sleeps.** The night lasts its four minutes, and the fire is where one spends it (Dec 25). |
| R31 | **The big square.** The little board one finds is *"something we place in the big puzzlemachine that players can craft and if they want they place it next to the fire. It is a big square on the floor that we can step on. It is a 3d version of the game puzzle hero that we have in zimr. Placing this card that we find in the forest into the puzzle machine fills it with 5 puzzles that players can do when they want."* (Dec 25, 15:37, 5.15.) It gets a better name than "puzzle machine"; until then this plan calls it the big square. |
| R33 | **How one plays on it:** *"We play puzzles and fights against computer. Eventually we will add player vs player but for now the state of the board is just shared. Any player can click on the board to add black stones. Computer plays white always."* (Dec 25, 15:49, 5.15.) |
| R32 | **What the game is about:** *"climbing a mountain, finding puzzles to feed in the puzzlemachine to try to solve. There will be some tbd narrative to come up with. Some magical philosophical quest thing."* (Dec 25, 15:37; ideas 22 to 24.) |

Still true of what he said before: *"The game is about clearing a small area of thick forest to make a fire."* (Dec
23) *"It should be possible to walk in the forest easily"*, and a start beside a lake, a forest, a clearing and a
mountain (Dec 24). *"Have the character get up smoothly and reliably after getting shoved on the ground, and have him
stumble realistically and keep standing when pushed just a bit."* (Dec 19)

**What this changes in the game's locked decisions** (`cubyz_hiking_plan.md`, section 2): first person becomes third;
D1's "keeping 100% of existing Cubyz features" ends with the inventory, its recipes in slots and the forged tools; the
compass is a thing in the hand (D4); of D5's texts only R4's few stay, and gone are its 2 minutes in the cold and 35
minutes without food (5.12); D7 starts with 4 players; D10's body of 0.28 m becomes a real one, whose shoulders need
two cubes; D13's keys become section 5.7. D6, a world nobody has touched, stays and gets stricter: the two deer, the
two foxes and the other hiker who stand at the start today go.

---

## 2. The game in one picture

While it loads you see a mountain, and a few words under it: stay warm at night, eat berries, try to climb this
mountain, good luck. Then you stand behind somebody's shoulder on the shore of a lake, and the same mountain is far
away over the woods.

In the morning you go round the traps you set last night. One has a rabbit, two are empty. A friend has gathered wood
and berries meanwhile. Rain comes; you crawl into the hut that the two of you built, cube by cube, out of dirt and
trunks, and sit there. In the evening you strike sparks from a flint into dry grass, and the food hangs over the fire.
While it cooks, somebody takes out of the bag the flat stone that lay under a root that morning, and lays it into the
rim of the big square beside the fire. Lines run out over the ground, dark and light stones come up between them: the
first of five puzzles. Three of you stand around it. On the crossing one of you looks at there is a faint black stone;
another says "no, not there"; then somebody clicks, the stone is set, and a white one comes up as the answer. Nobody
is in a hurry. Solving it gives nothing. Then you put the food down where anyone can take it. After a few days the
traps stay empty. You put the flint and a handful of dry grass into the bag, put the bag on your back, and go on
toward the mountain; the hut stays, for whoever comes by. You go through the wood on the way you cut yourself, with
the machete you made on the first morning, up the scree on hands and feet, over the rocks. For one second there was a
deer. High up it is cold and nothing grows that burns: who wants to reach the top carries wood.

Hardly a word was on the screen: the name of the stone you reached for, and once *you are hungry*. There was no music,
nothing was counted, nobody could lose, and he never fell without a reason.

---

## 3. Ideas

### Decided by Simon

| Idea | | |
|---|---|---|
| **3. The bag is a thing** | yes | It has weight and one sees it on him. One button takes it off and opens it on the ground; you look in and take things out with the hands. What does not fit does not go in; what is long sticks out. Nothing ever falls out. One can put it down anywhere, throw it over a brook, hang it in a tree. |
| **10. Signs without words** | yes | A heap of stones, a cube set upon a cube, a notch in a trunk, an arrow of sticks; footprints in mud, which rain takes away. (No cloth: he brings none, R22.) All of them made by players, none by us (R13). The wooden sign one can write on today goes. |
| **6. The mountain** | in his form | From the start one sees the top. To get there is the only goal the game ever names. |
| **2. Two hands, a button each** | changed | One button takes hold, the other uses (R9). Which hand it is, he knows himself. |
| **14. Animals** | changed | Rare, shy, gone in a second. No bear. |
| **8. Making is putting together** | yes, by recipe | The parts are laid on top of each other, and the cord that comes last makes one thing of them (R25, 5.5). No list to choose from. |
| **5. Two carry what one cannot** | no | R10. |

### Not yet spoken about

Each fits the rules; Simon likes it or not.

**1. The trail is what makes him walk well.** On wild ground he steps high and goes slower. Where people walk often
the ground gets flat by itself; where one cuts a step, the step is there. So a trail is no decoration and brings no
points: one feels it in his legs - he is faster there and gets less tired, most of all under a heavy bag. He does not
fall more often off the trail (R6). The land can do it already: a cube can lose any of its eight corners, with exact
collision (`voxel.zig`, `stairSubBlockBit`), and a 33 cm step cut once is two steps of 17 cm, a house's stair.

**4. His body says what words said.** *Out since Dec 25, 14:44: "Just the text you are cold and you are hungry are
enough".* So he does not shiver, holds no belly, and hunger makes nobody slower.

**7. A rope.** It pulls the bag up a rock, makes a rail along a steep place, binds a raft.

**9. One joins by a link.** Whoever opens the link stands on the trail. No menu, no name, no code. To sit down is to
pause and to save; the next day he sits where he sat.

**11. The woods push back.** A branch bends, holds him and springs back until it is cut. A felled tree really falls,
and rolls down the hill. It pushes him aside; it never kills (R12).

**12. The camera is a friend who walks behind.** It comes closer in thick woods, looks over the shoulder when a hand
is out and down into the bag when it is open, and rises where the view opens. Leaves between it and him thin out.
*Since Dec 25, 14:05 (answer 12):* it stays close behind him, he himself is only an outline that one looks through,
and the middle of the screen lies steady in the middle of his chest.

**13. Light one wants to walk to.** A lantern that swings on the bag, fires that shine through the trunks (bob3's
light that bounces), his long shadow.

New, out of his answers:

**15. The picture that loads is the mountain itself.** No drawing: the first thing the game makes is the island in its
coarsest cubes, with the mountain that is everybody's since Dec 25 (R20). That takes a moment. The opening words (R4)
stand under it. While one looks, the land nearer by fills in; the words fade, and one is there. No menu, no cut.

**16. He looks after himself at an edge.** Walking, he stops before a deep drop; only who keeps pressing, or runs,
goes over. It is no wall: his own legs stop. A fall hurts nobody (R12), but a slipped thumb should not cost the whole
way up again.

**17. The rabbit comes if you sit still.** Traps catch by the clock while nobody is near. But who sits down in cover
and does not move for some minutes sees a rabbit come out of the ferns, and perhaps go into the trap.

**18. Every fall is a lesson.** When he falls in a game of Simon's, the game keeps the last three seconds - his pose
and the stick, nothing else. The next night begins some of its episodes exactly there. So what goes wrong in play by
day is what he learns by night, until R6 is true.

New, out of his words of Dec 25, 14:44:

**19. The go puzzle lies in the world as nature could have made it:** a flat slab of slate whose cracks run across
each other like the lines of a board, with dark and light pebbles in it. So R13 holds, nothing man-made stands in the
woods before a player makes it, and the disguise holds as well: one picks up an odd stone, and only when it lies in
the big square does one see what it was. *Yes, Simon, Dec 25, 15:37 (R29).*

**20. Everybody plays the same puzzle.** *Yes, Simon, Dec 25, 15:49 (R33): one board for all, and any of them sets the
black stones.* What I would add: the crossing somebody looks at shows a faint stone, and the others see it too, so all
know what each of them thinks before anybody clicks. Nobody is told that a stone was wrong before the stones
themselves show it, and then nothing is lost: the same puzzle comes again, two moves further on.

**21. It gets stranger the higher one goes.** Near the shore one finds go, easy ones; on the slopes other kinds; under
the top the hardest and the oddest. So the way up is also the way into the puzzles, without a number or a level
anywhere.

New, for the quest that R32 asks for. All three need no word, and they can be told one after the other:

**22. Who sets the other stones?** Somebody answers every stone one sets, and nobody ever sees who. Near the shore the
answer comes at once. Higher up it comes slowly, as if somebody were thinking. On the top nobody is there: only an
empty big square, and a heap of stones. Whoever gets there sets some, as he likes, and goes home. That night a player
on another shore finds a flat stone under a root, and it is this one. So the one who answers is the one who was up
there before, and now it is you. *What it needs:* a list of what players left up there, on the small server that
brings friends together; our go game can tell by itself whether such a position is a puzzle at all.

**23. The long game.** All the flat stones are moments of one single game that two people played on the way up the
mountain. Those near the shore are from its end: a small fight in one corner, the board almost full. The higher one
finds them, the earlier they are, the emptier and the wider. On the top lies its beginning, the empty board. So one
climbs backwards through a game to the place where everything was still possible. It also goes from easy to hard, and
"it will become more abstract" (R28) comes true by itself.

**24. The island is a board.** From the top one sees all of it, and the clearings that players made in the forest lie
there like stones. Each was made because somebody wanted a fire; nobody saw the figure while making it. In go, stones
live when they hold two open places that nobody can take from them: two eyes. A fire in a clearing looks like an eye
from up there.

*My choice for the first version one can play:* **3, 1, 10, 15, 16, 19, 20**, with 12 as far as they need it, and
**18** from the first evening on.

---

## 4. Questions

### Answered on Dec 24, 22:15

| Question | Simon's answer |
|---|---|
| A person's speed? | Yes, realistic, with hikers who sprint. |
| One button for each hand? | No: left takes hold, right uses. May change. |
| What can go wrong? | Hunger, cold and falling, for good, but after a very long while. |
| Will it be sold? | Probably not. If so, what has no fitting licence is replaced. |
| A new page beside the old one? | No: a single game. The old one at most as a copy to look things up. |
| How many at once? | 4 first, 16 some day. |

### Answered since Dec 25, 07:25, one at a time

| | Question | Simon's answer |
|---|---|---|
| 1 | How real is the ground on the first day? | *"B. Real by default. But there is an option for magic force that keeps him up and brings his speed to the gameplay speed. Then the goal of the training is to get the same result without the magic force"* (5.3) |
| 2 | How long is a day, and how far is the mountain? | *"We place the mountain as far as draw distance allows. Procedural generation keeps it interesting on the path. The map is procedurally generated but with the same seed all the time for everyone. There are cliffs and canyons, multiple ways to reach the top. But lets not worry to much about day/night cycle. In the settings we can change day and night duration. For now by default, day is 11 minutes night is 4. Lets decide a distance between shore and mountain of 2 km for now. Lets have the map be an island, 4km diameter. Different procedurally generated biomes around the island"* (R20, R21, 5.11) |
| 3 | Does one still dig, and build with cubes? Today every cube can be dug out and set down again, and Simon wanted it so on Dec 23: "what i want is to dig and place small cubes / The game is not about digging anyway". | **Settled by his words of Dec 23: one digs and places small cubes.** How follows from R2: by hand and one at a time. A cube he digs out is a thing like any other, heavy, held in both arms, and where he sets it down it is land again. So one can make a step, a flat place for the tent, a wall against the wind. No cubes in the bag, and no planks, fences, glass or torches out of a recipe. *(My first answer was no. It took back what he had asked for, and its reason was wrong: only 215 lines hang on it.)* |
| 4 | What does he have when he starts? | *"We have just the backpack and the compass. We find flint or dry grass for starting fires. No matches. No tent. We build shelters by placing rock or wood or dirt blocks like in minecraft. But blocks dont go in inventory when hit. They become a physics cube that we can pick and move around. Welding when placed. To build a shelter you need to pick blocks around and make walls and roof. It is longer to do than in other games and thats ok"* (R22 to R24, 5.5) |
| 5 | What does he cut and hit with? | *"Build the machete by doing recipes by placing things on top of each other. With recipes inspired by the forest, raft, etc"*, and a little later: *"Stranded deep is closer"* (R25, 5.5). With a cord there are snares again, so this answers question 21 too, what the traps are made of. |
| 6 | How much can he carry? | *"A"*: space is the limit, and weight slows him (R26, 5.5, 5.12). |
| 7 | What becomes of the long page that explains the old game's code, 11,945 lines? | Settled by his words of Dec 24, *"We can copy paste in a different folder for reference but we dont maintain it"*: the page stays with the old copy, as it is. A new, shorter one is begun for oft and grows with each part (A). |
| 8 | Who builds the game, and what may cloud agents do without asking? | *"Actually i wil deal with that. I might just start one cloud agent once in a while for separate tasks"*, and a little later: *"You can still create separate work plan and propose to me that it could be done by another agent"* (R19, 7.1, 7.3). |
| 9 | How does one see what a click will take? | *"text show what you are aiming at. I want to limit text as much as possible, except for important ux like that. There will be text saying "you are hungry" for example. But at first we say "stay warm at night, eat berries, place rabbits snares and fish traps. Cook food on fire. Try to climb this mountain. Good luck" And with some tutorials for buttons, crafting, that is the only instruction the player will see. No complicated menus, inventory, story. No music, just sound effects."* (R4, 5.7) |
| 10 | What does one hear, and where may words stand? | The same words answer it: no music, just sound effects; words only as in R4, and behind Escape. |
| 11 | How do players tell each other something? | *"A and C. Voice will be hard to do in pure zig, in web and native, but i think we can do it"*: he points, and one hears the others' own voices; no gestures on keys (R27, 5.8, `voice_work_plan.md`). |
| 12 | From where does one see him, and where does one aim? | *"Our game will be third person, but the camera will be close so the player mesh takes a lot of room on the screen. So we will render only the outline, so we will see through the mesh and the reticle will actually be stable in the middle of the torso. Start preparing the 3c work for that. Maybe immediately bring in the motion matching system into the game. Alex will integrate walking ragdoll dynaflow when ready."* (to Neon1, 14:05; idea 12, 7.2) That the friends are drawn solid is our reading of it. At 15:22, to Neon1 again: he goes on facing where the camera looks and steps aside and back (*"Strafing"*); and the outline is a thin dark line with a light edge (*"What you suggest for rim"*). |
| 13 | Can one sleep? And, not asked any more: what is left when somebody dies, and what is the easy mode? | *"No sleep. We will add activities to play around the fire: our go game will become useful. I am thinking that our game at first looks like a basic survival game, but then will transform into a hang out place for friends. It will become more abstract. We will find in the world collectibles that will actually be go puzzles to solve during the night while food cooks. And other types of puzzles. So it is a casual puzzle game disguised as a hiking game disguised as a survival game. Solving puzzles gives nothing, but since there is nothing better to do next to the fire, players will do it. Without any stress. So the most peaceful game. Actually remove dying completely. Just the text you are cold and you are hungry are enough"* (R12, R28 to R30, 5.12, 5.15) |
| 14 | What is a puzzle, when one finds it? (As if nature had made it, a small wooden board, or something that plainly does not belong there.) | *"A. And a little go board like this is actually something we place in the big puzzlemachine that players can craft and if they want they place it next to the fire. It is a big square on the floor that we can step on. It is a 3d version of the game puzzle hero that we have in zimr. Placing this card that we find in the forest into the puzzle machine fills it with 5 puzzles that players can do when they want. So the game is about climbing a mountain, finding puzzles to feed in the puzzlemachine to try to solve. There will be some tbd narrative to come up with. Some magical philosophical quest thing. We will find a better original name than puzzlemachine"* (R5, R29, R31, R32, 5.15) |
| 15 | How does one play on the big square? (One walks onto the crossing; one looks at it from anywhere and clicks; or one carries real stones to it.) | *"B. We play puzzles and fights against computer. Eventually we will add player vs player but for now the state of the board is just shared. Any player can click on the board to add black stones. Computer plays white always"* (R33, 5.15) |

### Open, and needed in the days after

| | Question | My answer |
|---|---|---|
| 23 | **What is the quest?** Asked together with 16, the top, where it ends. | Idea 22, who sets the other stones, with the end of idea 23, an empty board on the top. |
| 24 | **What is the big square called?** | *The Mulling Stone:* one mulls something over, and one feeds it as one feeds a millstone. The other two: *the Clearing*, which is what one makes in the forest and in one's head; *Tenuki*, the go player's word for leaving a fight and playing somewhere else. |
| 9 | **How do the others look to him?** One's own hiker is an outline (answer 12). | To be seen, not said: two pictures of him in the woods, on Dec 25. My favourite is his own 21 shapes, round and a little too thick, in a coat of the player's color, with big boots and a hat: then one sees exactly what touches what. The other is a figure of boxes, like the land. |
| 12 | **What does he do in water?** It stops nothing today, the lake is 3 to 6 m deep, and nobody drowns (R12). | He wades in up to his hips; there his legs stop, as at an edge (idea 16). He never learned to swim, and LAFAN1 has nobody who does. |
| 16 | **What happens on the top?** | Nothing is said. One sees the whole island, and the sea around it. What one leaves up there stays, and from then on it stands on the mountain in the picture that loads. |
| 17 | **Where do players meet, and whose world is it?** The published page cannot bring anybody together today. *Simon has taken this up with Charlie3 himself (Dec 25, 08:17, as Charlie3 reports: the simplest free way, for a test with a few people, the game on Netlify). It is decided there and not asked here again.* | On the small server that Simon already has on Render (`deploy-render.md`): its address goes into the page. The world lies on the device of whoever began it. When that one leaves, the others' game stops, and the same link opens it again later. A world that lives on without its owner comes after that. |
| 22 | **Which other puzzles?** | Kinds that need no words, look like things one finds, and are played with the hands: stones one slides until the big one is free; sticks to be moved until the figure is right; blocks that make one cube when they are put together well. Two of them, after go is good. |
| 19 | **Does he dance by the fire?** Until Dec 25, 14:44 my answer was that the dance leaves the lesson, since the game had none. A place where friends spend their evenings changes that. | Yes: one button, and he dances as long as he is near a fire. The lesson keeps it; it costs a share of every night. |
| 20 | **Which of the ideas do you like that you have not spoken about?** Section 3: 1, 7, 9, 11, 12, 13, 15, 16, 17, 18, 20, 21. | First 1 (the trail makes him faster), 20 (everybody at the fire plays the same puzzle), 15 (the picture that loads is this mountain), 16 (he stops at an edge), 12 (the camera), 18 (a fall becomes a lesson). Then 9, 17, 13. Then 7, 11. |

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
- Counted declaration by declaration (Charlie3, 23:24): of the 26,682 lines in the eight files that hold the old game
  5,800 stay, 7,000 go, 8,800 move as they are into new files, and 4,200 are written anew, since they do on numbers
  and slots what now happens with things. 46 messages teach the game by text today.
- The eye is asked for in one place (`eyePositionLocal`), by the picture, the choice of lamps, the shadows and "is it
  under water": the camera behind him comes in there. Everything that moves is drawn as boxes, 4,096 at most.
- The engine reads gamepads; the game does not yet.
- A frame on Simon's phone, at night in the woods: 8.3 ms on the processor, of which **5.2 are menus and text**.
  Without them about 13 of 16.7 ms are free there, and about 14 on the laptop.
- Players are pictures without a body: 42 bytes, 15 times a second. What a guest picks up is told to nobody;
  Charlie3's repair, built but not yet in main, tells it and gives each thing one number in all games. *Who moves a
  thing must still be designed* (5.8).
- On the published page nobody can join anybody: it looks at its own address for a server where players meet, and that
  one only hands out files (question 17).
- A look passes through a thing made of several parts (`zimrphysics.zig`: "not implemented yet"). So nobody could look
  at a bag, an axe or a tent and take it. A repair of some 20 lines comes first (Charlie3).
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

- He keeps the engine he was trained in, `robot.zig`, step for step. The game's world finds all that he touches, the
  ground too.
- His model gets **a few empty places for things**, 8 to begin with. Each frame the nearest loose things, within a
  meter of any part of him, get a place: *taken on*, with their weight, shape, place and speed. What leaves the meter
  is *let go*, back into the game's world with the speed it has. So a push, a kick and a lifted log are always exact,
  and a twig under his foot does not stop him like a rock.
- Things lying beyond that meter stay in the game's world, asleep, and cost nothing.
- The land never enters his equations: it is what the contacts are found against.
- One clock: the land, the loose things and he step together, 60 times a second, on one thread.

What stands in the way today, each a piece of work of its own (the reader's list): each character makes a world of its
own with a flat box in it, and steps it by himself - the game must hand in its world and step it once for all; a world
tells only one listener what touches, so two bodies in one world silence each other; his network looks at *every* body
of his model, so the things he has taken on must be left out of what he sees; the game moves its origin every 256 m,
and he has to move along; and his shapes would carry the layer of the land, so that a look from behind him takes his
back for a cube - he needs a layer of his own.

### 5.3 The ground is real, and a force can help him

Simon, Dec 25, to question 1: *"B. Real by default. But there is an option for magic force that keeps him up and
brings his speed to the gameplay speed. Then the goal of the training is to get the same result without the magic
force"*

**The ground.** From the first day he touches the cubes that are really there, with feet, hands and all the rest:
steps of 33 cm, half steps, roots, stones, snow that hardly holds. Nothing is smoothed, and no second floor lies under
him. He has never met any of it, so at first, without help, he falls a lot.

**The helping force** is a switch among the settings, off by default.

- *On, it does two things:* it keeps him upright, as high as his leader goes over this ground, and it brings him to
  the speed that the stick asks for. It pulls the whole of him to where his leader's hips are and turns him as they
  are turned (`robot_track.Help`, since Dec 25). On hills of these cubes he falls every 9 s without it and about every
  15 minutes with it, behind a gentle stick, and makes 98 % of the speed (`ragdoll_work_plan.md`, R4).
- *It only helps:* his legs still walk, and his feet push against the cubes. It has a limit, so a trunk stops him as
  before. It does nothing while he lies, sits or crawls, and nothing beyond an edge: who steps off a rock falls.
- *Who switches it on:* everybody who builds something else while he still learns, and any player who likes it easy.

**The goal of every night is the same result without it.** The same minutes are played twice, on the same ground and
with the same stick, with the force and without. Three numbers for each kind of ground: how much of the way he makes,
how often he falls, how hard the force had to pull, as a share of his weight. A kind of ground is learned when without
the force he makes 0.95 of the way he makes with it, and falls less than once an hour, in ten hours without a picture
and without pushes.

**How he learns it** (a proposal):

1. His leader goes over real cubes (5.4). Held by the whole force his body does what the leader does, with real
   contacts: that is what he has to get to.
2. The force fades for each character by itself: who hardly needed it for five seconds gets less of it, who falls gets
   a little more. He is judged without it.
3. What it pulls costs him in every decision, as a wrong pose does. For that the walk back through the physics has to
   know the force. Today it refuses one: this is the piece of code that is missing.

| | The ground | Learned in the night of |
|---|---|---|
| G1 | The wood's floor: flat, with single steps of 17 and 33 cm up and down, roots, twigs; the grip of earth and of snow | Dec 25 |
| G2 | Hills: stairs of 33 cm, up to one cube up for two forward; up to 30 kg on his back | Dec 26 |
| G3 | Steep land and rocks, with his hands: 45 degrees, and onto and over a meter | Dec 27 |

- The game has no smooth slopes, only cubes. So the tilted floor goes that the lesson of the 25th was to have.
- His network sees how high his parts are over a floor at zero. It gets their height over the ground under him
  instead: that of the cubes that are really there, looked for from his hips down, else he would believe in the roof
  of a shelter. With the lesson G1 comes a small patch of the ground ahead of him.
- The island is the same for everybody (R20). So once it is built, the lessons cut their ground out of the island
  itself: he practises on the very cubes he will walk on. Beside them comes made-up ground, since players dig, and lay
  trunks where there were none.
- The land is not told who asks it what is solid. So it is laid into the world twice, each time for another layer:
  ground and trunks; leaves, which slow him and let him through. No copy of the land is needed.

### 5.4 Who leads him, and how he stays on his feet

Three leaders, all of them in the lab today: **alone** (the network makes the motion itself), **motion matching** (it
costs next to nothing: 5 to 30 millionths of a second a step), **the generator**. In the game he goes alone first;
motion matching leads him where feet have to come down right. The generator follows when it is small enough for a
page: tonight trains the first one of that size (`04_small`).

A leader knows a flat floor only. A small part between the two lifts his motion onto the land: each standing foot onto
the ground under it, each swinging foot over the highest edge on its way, a resting hand onto what it rests on, the
hips as high as the feet allow, the body upright. The follower is told where feet and hands shall come down; if that
is not enough, he gets the heights of a small patch around him.

*Measured on Dec 25, on the flat floor, behind a calm stick:* told only six points of his leader's body - hips, head,
hands and feet - he fell once in 128 minutes; handed its whole motion, 22 times. So in the game he gets the hints, not
the poses. His steps are then 0.86 of the leader's instead of 0.99.

**No fall without a reason, and in the end without the force.** What works for that, in this order:

1. *The wish is one a body can follow.* The buttons are heard at once, but the speed he is asked for changes as a
   runner's can: a turn about at a run goes through a few braking steps. That is where nearly all of his falls come
   from today.
2. *He thinks ahead.* The lab has it: when a fall is coming he tries five plans at once and takes the one that stands.
   It costs nothing while he is fine.
3. *He learns what the game asks.* The night's course is made of the sticks of real play, and begins where he fell
   (idea 18).
4. *And when he does fall* - pushed, over a log, off a rock - he catches himself and gets up without a button.

### 5.5 Hands and the bag

- **Which hand:** you look at a thing - it gets a little brighter, its name appears, and he turns his head to it
  (5.7) - and take hold; the free hand that is nearer goes there, both for what is heavy or long. "Use" goes to the
  tool, if one of his hands holds one; it sets a cube fast that he carries, throws anything else he holds, and with
  empty hands he hits.
- **Reaching:** he is told the place of that hand and finds the rest himself, balance included. He has practised this,
  though never toward a thing: it is tried first, since it costs nothing. If it is not good enough, a leader's arm is
  bent toward the thing by its two bones.
- **Holding:** within a few centimeters the hand closes: it is tied to the thing (`weld`). That is no magic force:
  what the tie gives the thing, it takes from his hand, and he has to carry it with his own legs. It stands for the
  fingers he does not have. The tie breaks at a person's grip, and what gets caught is torn out of his hand. *The
  spring that pulled the thing the last bit into his hand (draft 2) is out (R7); if he misses, he reaches again.*
- **A person's strength:** each joint gets a limit, as strong as a person's (the knee about 250 Nm, the shoulder about
  100). Until he has learned with it, a thing is too heavy by rule: over 25 kg in his arms the tie does not hold.
- **Using:** the hand follows a short path - raised, then struck toward what you look at. How heavy the thing is and
  how fast it really goes decides what gives way. It never touches a person (5.8).
- **Hands he needs himself:** to climb and to crawl he needs both. A tool goes to his belt by itself, small things
  into his coat's pocket, one in each; a log he has to lay down first.
- **The bag** is a body like the others: a box of five sides, 40 x 30 x 55 cm, and a lid. On his back it is tied to
  the chest. **What lies in it is tied to it, always** - on his back, on the ground, open, upside down, when he falls:
  nothing rattles and nothing ever falls out, but the weight and the balance are true. Only a hand takes something
  out, and only when it is open. Inside are 60 places of a liter, four by three by five; a thing gets the lowest free
  ones that fit it, so one sees in the bag what one has. What finds no room does not go in, and four long things are
  tied to the outside. **What it weighs** (R26): his walk gets slower with it, by one rule for all he carries; the
  leader who goes ahead of him slows down by the same rule, so nothing drags him along. Sixty liters of river stones
  would be 156 kg: so the bag takes 30 kg at most, and what would make it heavier does not go in either (A).
- **Building** (R23). *Loose:* a block that is hit often enough becomes a cube in the physics, 33 cm wide: it lies
  there, rolls, can be kicked. A felled trunk breaks up into such cubes too, its branches are firewood. *Carried:* in
  both arms before the chest, one at a time; it is too large for the bag. Wood weighs 8 kg, dirt 15, rock 25 (A): real
  ones would be 30, 52 and 96, and nobody could lift rock. Who builds lays the bag down first; with a full bag and a
  cube of rock, 55 kg, he still goes, at half his speed. *Set:* while he carries one, the place it would take glows a
  little: in the grid of the land, where he looks, as far as his arms reach, and touching something that is fast. The
  right button sets it there. From then on it is land again: it holds fast to every neighbour, carries others, keeps
  out wind and rain, throws shade, is saved like a cut cube and costs nothing more. The left button lets it fall. So a
  roof is laid over a room cube by cube, each fast to the last.
- **How long that takes:** a hut to lie in, 2 m by 1 m and 1 m high inside, with a hole to crawl through, is about 100
  cubes; against a rock face 70. At 12 seconds a cube, five meters away, that is 20 minutes for one, 5 for four
  friends (reckoned). The hut stays when one moves on: huts and fires mark the way up the mountain, and anybody can
  use them.
- **Making** (R25). In the first *Stranded Deep* one dropped the parts on the ground next to each other, and they
  became the tool; its menu came later. Ours goes on from there. The first part lies on the ground, a branch for
  instance. Whoever holds something that belongs to it sees its place on the branch glow, as with the cubes; the right
  button lays it there, and it holds. **The cord comes last and ties together what lies there:** from then on it is
  one thing, as heavy as its parts, and goes to the belt or into the bag. Until then the left button takes the top
  part off again. What is only laid down, with the left button, joins nothing: a heap of wood stays a heap.
- **How one finds the recipes** (A): with a part in the hand, whatever goes with it and lies within 3 m glows faintly;
  and who aims at the place where the part would go reads what comes of it: *axe*. The tutorial makes the machete with
  you, once; the rest one finds out.

| | Laid on top of each other, the cord last (counts: A) | What for | *Stranded Deep*, January 2015 |
|---|---|---|---|
| cord | three reeds, or three strips of birch bark | it ties the others | rope, cut out of yucca |
| **machete** | a branch, three flints along its edge, a cord | bushes, ferns, branches | knife: a stick, a shard of rock, a rope |
| axe | a branch, a stone, a cord | trunks, cubes of wood | the same |
| hammer | a branch, two stones, a cord | cubes of rock | the same |
| torch | a branch, dry grass, a cord | light for a night of four minutes | not found (*The Forest*: a stick, a cloth) |
| spit | three branches, a cord | meat over the fire | the fire, three sticks, a rope |
| snare | two twigs, a cord | a rabbit | not found (our game today: the same) |
| fish trap | five twigs, a cord | laid into shallow water, for fish | not found |

- **Nobody is ever stuck:** bare hands loosen dirt and pull out grass, reeds and twigs; a stone in the hand does
  everything else, slowly. What a blow does is how heavy the tool is, how fast it really goes, and what its edge is
  made for. Nothing wears out (A).
- **At the start** all of it lies around him: reeds and pebbles already line the shores of the lakes, flint is added
  to the beaches, branches lie in the wood.
- **Fire** (R24). Flint lies where rock breaks: on the beach, in brooks, under cliffs, in canyons. Dry grass stands in
  the meadow and in the dry country. Struck against a rock the flint throws sparks; where they fall on dry grass it
  burns, and twigs laid on it catch. Wet grass does not: who is clever keeps a handful in the bag. From there on the
  game's fire goes on as it is. Today's matches and the bow drill go.
- **Things that were only a number get a body**: compass, flint, reeds, cord, dry grass, tools, traps, food. What
  burns, warms or cuts asks the thing itself, no longer a count. And every thing on the ground is saved, or a world
  would forget them all.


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
| up 45 degrees with the hands | none | crawling and climbing takes laid onto stairs of cubes; his physics corrects the rest |
| lift a cube, carry it, set it | nothing that I know of; the takes are looked through for it | the leader bends to it: down in the knees, both hands at two sides of the cube; his physics corrects the rest |
| jump | 8 min | later |

Each night from nothing, as always. The lessons are in the order of how little code they need and how much the game
needs them:

| Night | He learns | What the training needs for it |
|---|---|---|
| Dec 24 | as laid out: his own motions, corrected | nothing, it stays as it is |
| Dec 25 | **the wood's real floor**, G1 of 5.3, with another grip; **the game's stick** (5.4); **the helping force, which fades** | the cubes as a floor of the lesson: for each point of his body the top or the side of a cube, and the walk back of it; the force's walk back; his heights over the ground under him, and the ground ahead; a leader who steps on cubes; a course made of real play |
| Dec 26 | **hills**, G2; **loads** on the back to 30 kg (R26); **crawling and sitting** | a load as a force on the chest; the takes cut, "how low" as one more number of the input |
| Dec 27 | **climbing** with the hands, 45 degrees and one to three cubes; **hands** at a place he is told, with 0 to 25 kg in them: a cube lifted from the ground, carried before the chest, set as high as his head (R23: without that nobody builds) | boxes under the climbing takes; places for the hands that no motion has |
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
| point, for the others to see (R27) | left button held on nothing | trigger held on nothing | finger held on nothing |
| **use** what he holds: strike with it, set a cube or a part fast where its place glows, strike sparks; throw what is of no use; with empty hands: hit | **right click** | left trigger | a round field at the right edge |
| sprint | Shift | the stick pressed | the thumb pulled far |
| lower: crouch, then crawl; held: sit down | C | B | a field at the left edge |
| climb | walk on against it | the same | the same |
| jump | Space | A | a field at the right edge |
| the bag: off and open, closed and on | B | Y | a small picture of the bag |
| the microphone, on and off (R27) | V | the small button in the middle | a small microphone at the upper edge |

*Teardown* (read tonight in two guides made by players, not in the game itself): the right button held takes hold, the
wheel moves the thing nearer or farther, the left button uses the tool and, while something is held, throws it; W A S
D, Space, Ctrl to crouch. So ours is the same scheme with the two buttons the other way round, as Simon said it. *One
thing is different on purpose:* there one holds the button down for as long as one holds the thing. He carries a log
for minutes, so a click takes it and a click lays it down.

**The words** (Simon, Dec 25, R4; how they look is mine to propose):

- *What one aims at:* its name, a few small letters just under the middle of the screen, as soon as his hands could
  reach it: *flint*, *branch*, *berries*. No box, no button, no number, and nothing at all while one aims at nothing.
  Since two branches have the same name, the one that is meant also gets a little brighter, and he turns his head to
  it.
- *When something is wrong with him:* one line at the bottom for five seconds: *you are hungry*, *you are cold*. These
  two and no others (Dec 25, 14:44).
- *The microphone* has a small sign at the edge of the screen for as long as it is open: a picture and no word.
- *The opening words,* as Simon wrote them, stand under the picture of the mountain while the game loads, and go with
  his first step: *Stay warm at night. Eat berries. Place rabbit snares and fish traps. Cook food on fire. Try to
  climb this mountain. Good luck.*
- *Behind Escape,* on one page: sound, picture, buttons, the length of day and night, the helping force, leave.
- Nothing else is ever written. All of it stands in one file, in English, so that it can be read in one go.

The tutorial shows one button at a time, at the moment it is of use, and never again: walk to the lake (walk, look),
take a branch (take hold), lay three flints and a cord on it (use), cut a way with the machete it has become (use),
put it into the bag (the bag).

### 5.8 Several players

- **Each device computes its own player's body**, and the things that body has taken on. Nobody waits for the net to
  walk; and the fine land is loaded around each player's own device only, so nobody else could compute him.
- The others get his pose, 15 to 20 times a second, about 140 bytes, and show it a tenth of a second late.
- **Nobody can hurt anybody.** Two bodies stop each other, but what one player's body, tool or thrown thing can push
  another with is capped below what makes him take a step. Without the cap one could throw a friend off a cliff (R11).
- **Nothing belongs to anybody.** For the computers one device at a time moves a loose thing: that of whoever touched
  it last; it tells the others where it lies. The player never notices. If two take hold of the same log, the first
  one has it.
- The land's changes, cut and trodden cubes, go through the host, in order.
- 4 players first. For 16, those who are far away are sent once or twice a second instead of twenty times, and a camp
  sends only what changed: today the host sends all of it twice a second, some 77 KB a second to each guest when its
  list is full.
- **They hear each other's voices** (R27), each from where he stands: softer with the distance, duller behind a hill.
  The microphone is off until one turns it on. Between pages a voice goes directly, to and from Windows and Linux
  through the small server. It is laid out in eight steps in `voice_work_plan.md`, as work for another agent.
- **Where players meet** (question 17): a small server brings them together, after that they talk to each other
  directly. `tools/render_server.zig` is made for it.

### 5.9 What a frame may cost

| | laptop | Simon's phone |
|---|---|---|
| the goal | 60 a second | 30 for the first version, then 60 |
| free on the processor, without the menus, with two lines of text | 14 ms | 13 ms |
| he, his leader and the things near him may take | 3 ms | 8 ms |

*Measured first* (A1, its last step), with today's network. From the older numbers I expect 1 ms on the laptop, 3
every sixth frame; three times that on the phone. *The danger is when he is down, or about to fall:* five plans at
once in one frame. They are spread over the frames of a decision, and a phone gets two of them. If he is still too
slow, his networks go to a second thread (a web worker, as the motion matching page has one) or to the graphics card,
and his body stays where it is.

### 5.10 The light (bob3)

Light that bounces, from the sun, the sky and fires, runs since today in a lab of its own (`examples/forest_light`).
**It goes into the game now, trees first.** Simon, Dec 25, 10:08, in bob3's session: *"start with trees. Coordinate
with frank and alex to land changes inside oft"*. How, stands at the end of this section. What it needs, written by
bob3 on Dec 24:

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
  way. The lantern that swings comes after that. In bob3's own plan for the lab, `forest_lab_plan.md`, these are steps
  4 and 5.
- **What it costs the graphics card** at 1280 x 720: 3.5 to 5.2 ms on the laptop's small card, 1.4 to 2.4 on its large
  one (an earlier version). That is the light alone; writing depth and faces comes on top and is not measured. On a
  phone nothing is measured; bob3 guesses 10 to 25 ms, so a phone gets the simpler form, with fewer points a frame.
- **If he should see the ground** (5.3): the same copy, walked by the processor, can answer "how high is the ground
  here". Offered, not measured. All of this is under zimr's own license.

**How it comes in** (bob3's proposal of Dec 25, agreed with Alex). Each step is a commit of its own, the game plays
after each, and a switch in the settings turns the light off:

1. In `src`, bob3's own files: the light forgets only where something has changed, and it runs without a picture of
   its own, for a game that draws triangles.
2. One new file of the game, `bounced_light.zig`: it follows the loaded land and every edit (felled, dug, set), and
   hands over sun, sky and fires.
3. The picture: the land's fragment shader reads the light's points. The sun's shadow map and the fire's shadows stay
   as they are. New on the screen: light thrown back by ground and trunks, dark where the sky is hidden, a fire that
   lights the wood around it, and the sky's light coming down where a tree has fallen.
4. The same light on what moves, and the shadows this throws: logs and falling trees first, him after the cut's commit
   5.

Later, and for computers only: soft shadows by rays, which changes how the game draws.

*When:* 1 and 2 at once. 3 as soon as Charlie3's repair of playing together is in main and Charlie3 says the moment
suits; it does not wait for the base (L0), which waits for the rest of Simon's answers. The test with his friends is
built from a branch of its own and stays without the light.

*Files:* new, bob3's: `bounced_light.zig` and `shaders/bounced_light.zig`. A few lines each in Charlie3's
`renderer.zig`, in `shaders/chunk_opaque_fs.zig` and `shaders/entity_box_fs.zig` with their `_io` files, and one
switch in the settings; in `build.zig` one import and the names of the kernels.

*3 is good when,* with the switch off, the pictures are the same as before, pixel by pixel, and a frame takes as long
as before. Whole frames of the game are timed with the light and without it, in the wood and beside a fire, on both
cards of the laptop: the switch starts on only where the game keeps 60 frames a second. On phones it starts off until
Simon's own phone has shown its time.

### 5.11 The land: an island, high in the middle, and nobody's

Simon's answer to question 2 (section 4), and what follows from it. The numbers that are not his are marked (A).

- **One island for everybody,** 4 km across. It is made on each device by the rule that makes the land today, out of
  one fixed number, so nobody has to load it. Each group of friends has a copy of its own: what they cut, dig and
  build is kept, as today, as what differs from the rule. That it is always the same helps us: we can look at all of
  it and put it right; he can walk every way to the top before anybody plays, and practise on it by night (5.3); and
  the picture that loads shows everybody's mountain (idea 15).
- **The catch:** whoever changes the rule later moves the land under everything that people have built. So the island
  has to be settled before the first players keep a world. Worlds saved until then do not open any more.
- **The shore.** Today a noise says where there is sea (`continentality` in `terrain.zig`); on the island the distance
  to the middle says it, and the noise makes bays, headlands, beaches and cliffs out of it. Beyond it lies the sea, to
  the horizon. It needs no wall: he wades in up to his hips (question 12).
- **The mountain** stands in the middle, 2 km from the shore, and rises 500 m (A; today 110). From the shore it is 14
  degrees high: one always knows where one is going. Its foot lies about 1,100 m from the top (A). The trees, which
  end at 74 m at the latest, and the snow, which begins at 66 m, have to rise with it.
- **Cliffs and canyons.** Canyons run from the mountain down to the sea, 8 to 25 m wide and up to 30 m deep (A), with
  a brook at the bottom; steep slopes break off as cliffs. So the straight way is not always the short one, and a
  trunk laid over a canyon saves half an hour.
- **Several ways to the top,** at least four (A), each another kind of climb: a long ridge that one can walk without
  hands; a canyon with ledges of up to a meter; a slope of loose stones on hands and feet; the snow of the cold side.
  None is built by us (R13): the rule makes them, and a search over the heights proves that they are there.
- **Countries around it,** each with a kilometer of shore or more (A), one passing into the next. The game makes five
  already: leaf wood, needle wood, meadow, dry land and tundra, out of warmth and wetness. New (A): a bog, and a heath
  with rocks. The cold ones lie on the side away from the sun.
- **Where one starts:** near the shore on the sunny side, in a clearing at a lake, with woods around and the mountain
  over the water. That is what Simon asked for on Dec 24, and seen from there the mountain has the sun on it.
- **The view.** A land that ends can be loaded whole: in its coarsest cubes, 10.7 m wide, the island is 132 columns.
  They come while the picture shows, and stay. The finer rings go along with the player as today. So one sees the
  mountain from everywhere, and from the top the whole island and the sea. No coarser ring is needed, as draft 4
  wanted it. Today everything ends at 973 m, at the farthest setting at 1,946, in a haze that begins at a third of it.
  That haze has to get thin enough for 4 km, and the setting then says how fine the land is, not how far one sees.
  What it costs is measured before it is promised, on the phone too. If one can see farther than that, the island may
  grow: Simon wants the mountain as far as the view allows.
- **Day and night:** 11 and 4 minutes, and behind Escape a slider for each. With several players those of whoever
  began the world count for all. Today it is 15 and 5, fixed (`evaluateBackcountryClock`). The sun then goes 1.4 times
  as fast as today. The way up is an hour of walking for a fit hiker who does nothing else: four to six of these days.
- **Caves that open** (R8): a small change of the rule the land is made by.
- **Light on the far land** (bob3's, not built, and no part of what comes into the game now): the light near one fades
  out 160 m from the eye. On a computer its points simply go on outward from there, as far as the island goes. For
  that the game hands over its rings of cubes, the coarsest one filled whole, and nothing more. A phone makes do with
  three numbers for each place: how high the shadow reaches there, how open the sky is, what the land around throws
  back. Every evening the mountain's own shadow goes over the land beside it, at 12 to 39 m a second, and its top
  still shines for about 50 seconds when the shore lies in the shade (computed, with today's sun and the new day).
  More in `forest_lab_plan.md`, steps 2 and 12, which waits for Simon's go.
- **What goes:** the animals and the hiker at the start; the sign one writes on; all texts but R4's. *What stays:* the
  fallen trunk in the clearing, which nature could have put there.
- **Food runs out.** The land knows it already: each piece of 64 m has its own yield, which sinks with every catch and
  comes back over days. That is what makes a camp move (R16).
- **Traps one can watch** (idea 17): today nothing is caught while a player is within 24 m. That becomes: while a
  player within 24 m *moves*.
- **Animals:** a deer, a fox, a rabbit, one for a few hundred meters of way; it hears a runner earlier than one who
  walks, and is gone.

### 5.12 Hunger, cold and falling

Nobody dies (R12). Hunger and cold say a word and do nothing else. When they say it, in minutes of play and not in
days, since the day's length is a setting (R21); numbers of mine, to be played with:

| | The words | When they come | When they go |
|---|---|---|---|
| hunger | *you are hungry* | after 40 minutes without food, and again every 20 | with the first bite |
| cold | *you are cold* | after a minute of night, or of snow, without a fire or a roof, and again every 5 | by a fire, or under a roof |

- **Food:** a rabbit fills one for 40 minutes, a fish for 20, a handful of berries for 7. Raw meat he does not eat.
  Around a camp of two it is used up in about two hours, and back after seven: that is what makes a camp move (R16).
- **A fall,** from however high: he lies a moment, gets up, and walks stiffly for a while. What he carried lies where
  it fell. The nights have to teach him to get up from anything, since nothing else brings him back.
- **Breath:** he sprints for half a minute, then breathes hard and goes slower for a while; one hears it.
- **Weight** (R26): with 15 kg he goes at nine tenths of his speed, with 30 kg at three quarters, with 55 at half, and
  in between by a straight line. It trips nobody.
- **Nobody may be stuck.** Where nobody dies, a hole one cannot leave is the worst that can happen. He digs himself a
  stair, or climbs; and for a hole in the land or a bad contact there is one line behind Escape, *back to the fire*,
  which puts him beside the last fire he sat at, with everything he carries. (Mine; Simon has not spoken of it.)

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
- **Hills only in the picture, a flat floor for his body** (Alex's answer to question 1): Simon chose the real ground,
  with a force that can be switched on.

- **One player's device computes everybody:** the others would feel their own legs a tenth of a second late.

### 5.15 The puzzles, and the big square

**What there is already.** `examples/goban`, our own go game: it knows the rules, reads problems ("capture this
stone", "save this one"), knows how hard each is, and plays the other side by searching. And
`examples/go_puzzles_hero`, the game Simon means: one position after another, a group to save or to kill; who fails
gets the same one again, two moves further on, where it is easier, and climbs back from there; and between them fights
against the computer, Atari Go, won by whoever takes a stone first, in which the weaker side begins with some stones
more, so that they stay even. That is what the big square does, lying on the ground.

Of the 1,328 problems our go game can play, **456 are free for us to use** (299 of Go Game Guru's, with its
permission; 157 out of a book of 1812); for the other 872, out of a living author's book, no permission is recorded.
The game takes the 456 only: five in each flat stone make **91 stones to find**, and nothing has to be replaced should
it ever be sold (R18).

How it would go (mine, but for what R29, R31 and R33 say; to be agreed at the end):

- **One finds a flat stone** on the way, rarely: about one an hour of walking, off the trail more often than on it.
  Its cracks and pebbles show the first of its five puzzles, small. It is a thing like any other: it has a weight,
  lies in the bag, can be thrown and given away. Near the shore the easy ones lie, the hard ones higher up (idea 21).
- **One makes the big square once,** by recipe, out of flat slabs, and carries it like any other thing. Laid down on
  level ground it opens to its size, 11 by 11 cubes, **3.7 m**, a line on every cube: room for four to walk about.
  Taken up again it is small once more, and keeps what lies in it. That is magic, and the only magic there is: R32
  asks for some, and a square of that size in the bag would be no better. (Of the 456, 418 fit into a corner of 11 by
  11 lines, and 371 into one of 10 by 10.)
- **One lays the flat stone into its rim,** and the first of the five comes up. After the fifth the stone lies there
  smooth, its pebbles gone. One can keep it, or make it skip over the lake.
- **The stones on the square are flush with the ground.** He walks over them and never stumbles.
- **One looks at a crossing and clicks** (R33), from on the square or from beside it. A faint black stone shows where
  it would go, to the friends as well; the click sets it, and the computer answers with a white one. The computer is
  always white: a problem in which white is to move is turned round, white for black, which our go game does already.
  While somebody stands on the square his camera climbs and looks down, so that the whole position is in view; one's
  own body is an outline, and hides no stone.
- **Everybody plays,** by day as well as by night (idea 20). There is one board for all of them and no turns among
  friends: whoever clicks first sets the stone. To play against each other comes later (R33).
- **A fight needs no flat stone.** As long as nothing lies in its rim the square offers a fight against the computer.
  So it is of use on the evening one makes it, and nobody has to find something first.
- **When one is solved,** nothing comes: no sound of triumph, no point, no counter. The stones sink, and the next
  puzzle comes up.
- **Nobody has to know go.** The first flat stones, which lie along the shore, teach it without a word: one white
  stone with one open place beside it; one clicks there, and it is gone. Then two open places, then a group that has
  to run. After about ten of these one can play everything that comes later. We make these ourselves.

**One file,** `puzzles.zig`: which five lie in a flat stone, where one is in them, the stones that stand there, some
100 bytes that are saved with the thing and sent to friends; and behind it the go of `examples/goban`, without that
app's screens. A click asks whoever keeps the world; there it is checked, the computer's answer is searched beside the
picture, as our go game does it today, and everybody is sent the two stones. It needs neither a graphics card nor him:
a task of its own (card P1). The big square itself is a thing like the others; its lines, its glow and its stones are
drawn with the land.

---

## 6. What could go wrong

| | | What we do |
|---|---|---|
| W1 | He falls without a reason after all | 5.4's four means, in their order; every fall is kept and learned from (idea 18); until then the helping force, for who switches it on (5.3) |
| W2 | The first days he falls all the time in the wood, and nobody can try anything else with him | the switch of the helping force; the valley's first ways are gentle; the wood's floor is learned first |
| W3 | He catches on trunks and leaves: his shoulders are wider than the old hiker | leaves let him through and slow him; ways are two cubes wide; the leader turns the shoulders |
| W4 | The buttons feel slow: he brakes before he turns | he looks and leans at once, only the feet follow; measured from the button to the first motion, at most a tenth of a second |
| W5 | Too slow on the phone | 5.9; fewer places for things; a smaller network for phones |
| W6 | The hands miss what one looks at, or reaching makes him fall | a leader's arm bent to it; the lesson of the 27th, or earlier if it is bad |
| W7 | Taking on and letting go makes things jump | it happens a meter away, not in the hand; the check: a log rolled through the border keeps place and speed |
| W8 | The camera sees only leaves | idea 12, tried in the thickest wood first |
| W9 | Too many lessons for a night of eleven hours | one or two new ones a night; the dance leaves on Simon's word; a move that is not learned yet is not in the game |
| W10 | The whole island is too much land to see at once | only its skin is made; in its coarsest cubes it is 132 columns; measured first |
| W11 | Trodden ground makes pieces of land anew all the time | timed first; a foot changes a cube only after many steps, and a piece is made again at most every few seconds |
| W12 | The page gets heavy: 3.6 MB of game and 15 of him | short numbers for the network, half of it; he is loaded while one looks at the mountain (idea 15) |
| W13 | Parts built by different hands do not fit together | the seams first (7.2); every part comes into main in small steps, several times a day, by one hand; the trial and the evening's game use all of them |
| W14 | Something is right on the cloud's software card and wrong on a real one, or far too slow | nothing is merged before it was seen here; speed and looks are only judged here |
| W15 | Alex becomes the bottleneck: nights, lessons, his body and all merges | the lesson of the night and his body in the game are the same code, written once; Charlie3 reads the game's parts first; nobody waits for an answer, since each question goes on the board with a proposal |
| W16 | A change to his body's code spoils a night | the training's files stay with Alex; a check to the last bit for each change there; none of them after 17:00 |
| W17 | The account's limits run out: all agents, here and in the cloud, draw on the same ones | looked at every morning and evening, and Simon is told before they get short. A night needs no agent once it runs |
| W18 | The force hides what he cannot do, or he hangs in it like a puppet | he is judged without it only; how hard it pulls is counted at every trial, and shown to us |
| W19 | The island is always the same: who has climbed it once knows the way | several ways, each another kind of climb; the puzzles lie elsewhere in every new world (idea 19); what players leave changes their copy |
| W20 | The rule of the land is changed after people have built on it | the island is settled before anybody keeps a world; from then on a change of a cube is a change for everybody, and needs Simon's word |
| W22 | Most players have never played go, and the middle of the game is go | the first ten flat stones teach it without a word (5.15); a test with somebody who never played; other kinds of puzzles beside it (question 22) |
| W21 | Nobody finds out how things are made, since hardly anything is written | what belongs together glows; the tutorial makes the first tool with him; the test with a few friends shows whether that is enough |

---

## 7. Who builds what

### 7.1 Where, and by whom

**Since Dec 25, 17:05, this goes before the table and before the names on the cards.** Simon: *"now you are the only
claude session. But the 3 neons are working with you"*. Neon1 has him and the things (rows A and B), Neon2 the picture
and the light (L2, L3), Neon3 the puzzles (P1) and what goes over the net (C2's messages). Alex has the nights, the
two graphics cards, the merges and the pages. The island (C1) and the voices wait for somebody.

Simon, Dec 25: *"Actually i wil deal with that. I might just start one cloud agent once in a while for separate
tasks"* (R19). At 12:47 he named the one who builds most of the game: *"Your main gameplay programmer is Neon1. You
can give him tasks and sync with him using the message board"*, and *"Look at the main gameplay tasks in the plan.
Find the best way to delegate"*. Neon1 works in the cloud. Each part is cut so that it stands on its own: its card
says which files are its own, what it needs, and when it is good. Whoever takes one, here or in the cloud, needs
nothing but the card. *"You can still create separate work plan and propose to me that it could be done by another
agent"*: so what suits another agent gets a work plan of its own, a file in `src/notes`, and Simon is told of it. He
decides who does it.

| Who (a proposal; Simon decides) | What |
|---|---|
| **Alex**, leads | the networks: lessons, nights, reading them; the training's own files; the base (L0); him: his body, his hands, low and steep ground (A1 to A3); the merges into main; the look on both cards and on the phone; publishing, on Simon's word |
| **Neon1**, in the cloud, the main gameplay programmer | everything one takes in the hand: things, cubes and huts, the bag, tools, fire, food (B1 to B3), by a work plan of its own, `things_work_plan.md`; and the caves that open to the air, begun on Dec 25 on Simon's word |
| **Charlie3** | the network: playing together (C2), the voices; the cut (L1) |
| **Alex2** | small things in today's game: what the hands do takes its time; then the cut's small commits (L1, 4 and 6 to 9) |
| **Neon2**, in the cloud, graphics | how far one sees and how the game looks: `picture_work_plan.md` (what the land hides, the far ring, mist, water, him drawn, the loading picture) |
| **bob3** | the forest's light in the game, trees first (5.10), on Simon's word of Dec 25; light and drawing in the lab |
| **Eliot**, in the cloud | the island (C1), after particle life |
| who is free first | the first minutes and the trail (C3) |

### 7.2 The seams

Two can work at once only if they do not meet in the same file. The base (L0) gives each part files of its own (since
Dec 25 nobody waits for it: Neon1 makes its files in `examples/cubyz`, and they move along when the folder gets its
name): it makes the files below, with their types, bodies that do nothing yet, a first test each, and their calls in
the main file. After it each part fills files of its own. A "row" below is such a set of files: A is him, B are the
things, C is the world.

| File | What it is | Filled by |
|---|---|---|
| `buttons.zig` | mouse and keys, pad, fingers: all of them become one `Wish` | L1 |
| `camera.zig` | the friend who walks behind: where the eye is | L2 |
| `hiker.zig` | his body behind one door. Until A2 a stand-in: today's capsule with a simple figure in it | A2, A3 |
| `footing.zig` | the ground under him: height, tilt, friction, edges, water | A2, A3 |
| `hands.zig` | what he looks at, which hand; take, lay down, throw, use, point | A2 |
| `thing_kinds.zig`, `things.zig` | every loose thing: kind, body, number, place in the saved world | B1 |
| `bag.zig` | what lies in it, where, how heavy it is | B1 |
| `building.zig` | a block hit loose, the cube in his arms, the place it would take, setting it fast | B2 |
| `making.zig` | the recipes, a table; what goes with what, where its place is; the cord that makes one thing of them | B2 |
| `fire.zig` | taken out of `backcountry.zig`, on things; flint and dry grass | B2 |
| `food.zig`, `needs.zig`, `animals.zig` | traps, berries, what the land still has; the two lines, *hungry* and *cold*; a glimpse of a deer | B3 |
| `puzzles.zig` | the flat stones one finds, and the big square one plays them on (5.15) | P1 |
| `together.zig` | what players' devices tell each other | C2 |
| `first_minutes.zig`, `trodden.zig` | the picture that loads and the lesson of the buttons; ground that remembers feet | C3 |
| `trial.zig` | a program without a picture: hours of play, counted | A1; all use it |
| `boxes.zig` | the box everything is drawn with | L1, first hour |
| `land_boxes.zig` | "which solid boxes are in this region?" | L1's moves; then A2 |
| `weather.zig` | clock, sun, rain, wind, a roof over one's head | L1's moves; then B2 |
| `keeping.zig` | saving, opening, the list of worlds | L1's moves; then B1 and B2 |
| `sounds.zig` | what one hears of steps, blades and fire | L1's moves; then C3 |
| `puffs.zig` | smoke, sparks, splinters | L1's moves |

**Nobody writes in another's file.** All files of the game's folder, and what is touched outside it:

| Owner | Files |
|---|---|
| Alex | `build.zig`; `robot_track.zig`, `robot_dynaflow*.zig`, `robot_lab.zig`, `robot.zig` in `src`; the nights; this plan |
| row A | `hiker.zig`, `footing.zig`, `land_boxes.zig`, `hands.zig`, `trial.zig`; `robot_hiker.zig`, `robot_physics.zig`, `robot_scene.zig` in `src` |
| row B | `thing_kinds.zig`, `things.zig`, `bag.zig`, `building.zig`, `making.zig`, `fire.zig`, `food.zig`, `needs.zig`, `animals.zig`, `weather.zig`, `keeping.zig`; `physics.zig` since Dec 25; from B2 on `backcountry.zig`, `felling.zig`, `fire_occupancy.zig`, `saved_player.zig`, `save_queue.zig` |
| row C | `terrain.zig`, `landmarks.zig`, `trailhead.zig`, `streaming.zig`, `land.zig`, `voxel.zig`, `flora.zig`, `noise.zig`, `column_kernel.zig`, `kernels.zig`, `shaders/distance_fog.zig`; from C2 on `together.zig`, `net_protocol.zig`, `tools/render_server.zig`; from C3 on `first_minutes.zig`, `trodden.zig`, `sounds.zig`, `wilderness_audio.zig` |
| Charlie3 | `oft.zig`, `buttons.zig`, `camera.zig`, `boxes.zig`, `puffs.zig`, `renderer.zig`, `meshing.zig`, `land_draws.zig`, the other shaders, and every file not named here; until B2 also row B's old ones |

Three rules keep it so:

- **No file imports one above it** (the linter refuses circles). From the bottom up: `voxel`, `noise`, `boxes`,
  `thing_kinds`; `terrain`, `flora`, `landmarks`, `trailhead`, `world_sim`, `meshing`, `weather`; `physics`,
  `land_boxes`; `things`, `puffs`; `building`, `making`, `fire`, `food`, `animals`, `bag`, `hiker`, `footing`,
  `trodden`; `needs`, `hands`, `camera`, `buttons`, `first_minutes`; `together`, `keeping`, `sounds`; `renderer`; the
  main file. Fire and needs would like to ask the hiker where he is: the main file hands them the places of all
  hikers, his and the others'.
- **What happens is written down, not called out.** Each part adds to one list: what, where, how loud. The sound plays
  it, `together.zig` sends it, the animals hear it, and nobody opens another's file for that. Today's hands call
  sounds in 19 places, texts in 15 and the other players in 6.
- **The picture is told, it does not ask.** `renderer.zig` gets one record a frame - boxes, lamps, camera, sky -
  instead of asking five files while it draws.

What of today's code goes where, declaration by declaration, is in Charlie3's tables; they come into `src/notes` with
the base, since an agent in the cloud sees only what is pushed.

Three types are read by several parts. This is how they are meant; the base writes them, and a change is agreed on the
board first:

```
/// What the player asks for in one frame, whichever buttons, stick or fingers said it.
pub const Wish = struct {
    /// Where to go, seen from the camera: x to the right, y ahead. At most 1 long.
    walk: Vec2 = .{ 0, 0 },
    /// How far the camera turns in this frame, to the right and up, in radians.
    look: Vec2 = .{ 0, 0 },
    sprints: bool = false,
    height: Height = .upright,
    take: Press = .{},
    use: Press = .{},
    jump: Press = .{},
    bag: Press = .{},
    /// The wheel: nearer below zero, farther above.
    reach_steps: f32 = 0,
    /// What a finger points at, from 0 to 1 across the picture and down. Null: the middle.
    aims_at: ?Vec2 = null,

    pub const Height = enum { upright, crouching, crawling, sitting };
    /// A press lives until a step of the world has seen it: a fast screen has frames without one.
    pub const Press = struct { went_down: bool = false, is_down: bool = false, went_up: bool = false };
};

/// What his body is asked, until it is asked something else. In the game's world: meters, z up.
pub const Asked = struct {
    velocity: Vec2 = .{ 0, 0 },
    /// The way to face. Null: the way he goes.
    facing: ?Vec2 = null,
    height: Wish.Height = .upright,
    /// Where the left and the right hand shall be. Null: free.
    hands: [2]?[3]f64 = .{ null, null },
    /// From 1 down to 0: what a long sprint and a hard fall have left of his strength.
    strength: f32 = 1,
};

/// One thing that is not the land: a twig, a stone, a bag, a cube, a caught rabbit.
pub const Thing = struct {
    /// The same on every device: the device that made it, and its count there.
    id: ThingId,
    kind: ThingKind,
    where: Where,
    place: [3]f64,
    turn: Quat,
    /// How wet and how hot it is, and how much of it is left to burn or to eat.
    state: ThingState,

    pub const Where = union(enum) {
        /// It lies about. It has a body wherever the land is loaded.
        loose,
        /// Held, worn or put away by a hiker.
        on_hiker: struct { hiker: u16, at: Spot },
        /// Tied to another thing, at this place of it: in the bag, a flint on a branch, meat on a stick.
        tied: struct { to: ThingId, at: Vec, turn: Quat },
        /// It stands fast until somebody takes it: a set trap, a stick in the ground.
        fast,

        pub const Spot = enum { left_hand, right_hand, both_hands, belt, back, left_pocket, right_pocket };
    };
};
```

What `hiker.zig` offers the others: `ask(asked)`; `step(world)`, sixty times a second; `partPlace(part)` for each of
his 24 parts; `doing()`: on his feet, crawling, sitting, falling, lying, getting up; `closeHand(hand, thing)` and
`openHand(hand)`; `putAt(place, facing)`, for the start, an opened world, going back to the fire and coming to a
friend; `feet()`, `velocity()`, `isOnGround()` and `depthInWater()`, which some 65 places ask of the capsule today. A
thing's number is the one the repair of playing together brings: a range of its own for each device, in 32 bits.

**The order of a frame:**

1. The buttons become a wish; the camera turns.
2. What the others sent is taken in: their poses, things that moved, land that changed.
3. For each sixtieth of a second: the hands decide; he is asked; things near him are taken on or let go; the world
   finds what touches and moves what is loose, a falling tree too, before his step, so that a trunk pushes him; his
   body answers.
4. Fire, needs, food, animals, weather and the clock, each as often as today: the clock twenty times a second, the
   fire five times, the traps every two seconds, the rest in every frame.
5. The land follows him. The world saves itself, never while a tree is falling.
6. The camera is placed, and what he looks at is found.
7. What the others have to know is sent.
8. The sound, then the picture.

Behind Escape the wish is empty and the world goes on.

### 7.3 The order

Three rows go forward at once, and they meet only in the main file:

| | Him: Alex | In the hand: Neon1 | The rest of the game: Charlie3, Alex2, bob3 |
|---|---|---|---|
| 1 | **N1**, the next lesson: the real floor, the real stick | the cave mouths; **B1** one list of things; **a cube one carries and builds with** (B2, step 2) | what the hands do takes its time; playing together; **L3** the light |
| 2 | **A1** the body; **L0** the base, at a quiet hour | **B1** things are saved, the bag; **making** (B2, step 3) | **L1** the cut: what the new things replace goes as soon as they are in |
| 3 | **A2** in the valley, and his hands; **N2** crawling, sitting, loads | **B2** fire and cooking on things | **C2** together; **L2** the picture; mist and clear water |
| 4 | **A3** low and steep; **N3** climbing, and hands | **B3** food, and the two lines of text; **P1** the puzzles and the big square | **C3** the first minutes, and the trail |
| whom Simon gives it to | **C1** the island | | |

**Why so:** what one takes in the hand is the heart of the game and needs neither a graphics card nor him; it can be
tried in today's game step by step, with the camera where his hands will be; and the old pack, its recipes and its
lists go piece by piece as the new things replace them, so that the game plays every day.

`cubyz_gap_plan.md` (Neon1, Dec 25) lays the game beside Cubyz and proposes five pieces. Where they go: *G1* mist in
the valleys, clear water, embers that glow: bob3, after L3, since they are the same shaders. *G2* caves: Neon1, now;
its eight countries by height and wetness: the island's step 4. *G3* not drawing what the mountain hides: after the
island, when there is something to hide. *G4* plants that are no cubes: a question of looks, asked of Simon after the
ones in section 4. *G5* the pad: with the buttons; the sounds of steps and brooks: C3; ground that slides and snow
that melts by the fire: ideas for later.

**Which parts suit another agent:** those that need no graphics card and no file of this laptop, and whose files
nobody else is in. First of all C1, the island: it has a work plan of its own, `island_work_plan.md`, with a first
trial of how rain carves it (Dec 25). Its first step, the tool and the map, needs nothing from anybody, and nobody
here would come to it soon. And the players' voices, which have a work plan of their own too, `voice_work_plan.md`:
the first six of its eight steps wait for nothing here. 7.9 is a first message to copy.

What a part needs before it can start:

| Part | Answers from section 4 | In main |
|---|---|---|
| L1 | 3, 7: given | the base |
| A1 | none | nothing; (a) to (c) of its card from its second step on |
| B1 | 4, 5, 6: given | nothing |
| C1 | 2: given | the base, and L1's first three commits |
| A2 | 1, 5, 14, 15: given | L1, A1, B1 |
| B2 | none | B1; Alex2's hands |
| C2 | 17: between Simon and Charlie3 | A1, B1 |
| L2 | 14: given; 9 | L1; for the far view C1 |
| P1 | 21 | nothing; for the thing in the world, B1 |
| A3, B3, C3 | 18: given; 12, 16, 20 | the part before it in its row; for A3 the nights |

- **Lines 1 and 2** wait for no answer any more.
- **Line 3** starts when L1 with its moves, A1 and B1 are in main and the game still plays. That is the one point
  where all of it has to come together.
- **A3** goes no faster than the nights: a kind of ground comes into the game when its lesson has passed the trial
  (5.3).
- **The light** (bob3, 5.10; card L3 in 7.5) comes in beside all of it. Charlie3's repair is in main since Dec 25,
  10:48, so bob3 is at the picture.
- **After all of it:** 16 players, the rope, the woods that push back - what of it Simon likes.

### 7.4 How a part is handed in, here and from the cloud

- **What an agent in the cloud has:** 4 cores, no graphics card, and the repository as it was pushed. Its pictures
  come from a slow card made of software: right for what stands where, and no word about speed. This laptop's files it
  does not see: no LAFAN1, nothing of the nights.
- **Files:** those on the card (7.2). Who needs another's file changed asks on the board; the owner does it, or takes
  its patch.
- **Small and often:** each step on a card is a commit that builds, passes its tests and leaves the game playing. It
  takes main in every morning and before each READY.
- **READY**, on the board, at least twice a day: the commit, what it does in two sentences, which checks ran and their
  numbers, and what has to be looked at on a real card.
- **What counts as a check:** its numbers. A step that says "succeeded" may have run no test at all: `test-cubyz` with
  a filter did. And a new file's tests run only when the file is named in the main file's test "submodules all compile
  and pass their tests". So each READY says how many tests ran before and after (185 today), and a new test has been
  seen to fail once, on its own line.
- **What the cloud can count,** and what then tells us about the phone: passes in a frame, draws, faces, writes to
  buffers, boxes, bytes to each guest a second. A READY that touches the picture, the land or the net gives them
  before and after, with pictures of the same places. *Nobody has measured how long one frame of this forest takes on
  the software card:* the first agent who needs a picture measures that, and shortens its scenes if it is seconds.
- **Into main** it comes by one hand, mine: I read the whole difference, Charlie3 reads what touches the game; then
  the build, the tests and ten minutes of the trial here, and one look on the large card. What fails goes back with
  one entry.
- **Questions** go on the board together with a proposal, and it goes on with the proposal until somebody answers.
  What only Simon can say comes to him through me.
- **What it costs:** all agents, here and in the cloud, share the limits of Simon's account, one for five hours and
  one for the week. I look at them every morning and evening, and tell Simon before they get short; the night's run
  needs no agent.
- **What the cloud cannot judge:** speed, how it looks, how it feels in the hand. That is judged here, every evening,
  by Simon.

A day then goes like this:

| | |
|---|---|
| 09:00 | the night is read; main is built and checked; what came in at night is merged |
| 10:00 | every agent knows its next step |
| all day | READY, read, merge, look; the next lesson is written and tried |
| 18:00 | the evening's game, built for the laptop and for the phone. Simon plays, and what he says goes onto the cards |
| 20:00 | the lesson has been rehearsed |
| 21:30 | everything is pushed, and the laptop belongs to the night |

### 7.5 The cards of the first column

**L0. The base** - Alex, an hour, as soon as Charlie3's repair of playing together is in main

1. `examples/cubyz` is copied to `C:\dev\cubyz_before_oft`, outside the repository, where nothing builds it. The
   commit it was taken from is written here.
2. The folder becomes `examples/oft` and `cubyz.zig` becomes `oft.zig`; the steps are `oft`, `test-oft` and
   `test-oft-kernels`; gallery, launcher and readme follow, and what names the folder: the list of its shaders in
   `build.zig`, `src/web/manifest.json`, `tools/doc_sync.zig`, `tools/example_source.zig`,
   `tests/fixtures/wgsl_corpus.txt`. `doc-sync` lets go of the old tutorial (answer 7). **The page gets another
   address:** the old one, `/cubyz/`, gets a page that leads to the new one.
3. The files of 7.2, with their types and one test each, and their calls in the main file in the order of a frame. In
   `src` the file `robot_hiker.zig`, if A1 has not brought it yet.
4. In `build.zig` the steps all of them need: `test-robot_hiker` and `oft-trial`.

*Good when* the pictures of `audit_look.script` are the same as before, and as many tests run.

**L1. The cut** - Charlie3, laptop

*Makes* a game as simple as section 1 says. Each line is one commit, and the game plays after each. First what the
others wait for, then what Simon sees in the evening, then the rest:

1. The server program goes, and all that only it uses: 2,400 lines.
2. `boxes.zig`, and one function in `physics.zig` that makes a body for a thing: a body made beside it would lie
   frozen in the air when the ground under it is cut away. *For B1.*
3. A world that knows nothing of items: the tests of `column_kernel.zig` and `land.zig` hand the list of items in
   today, and would break when it goes. *For C1.*
4. A person's speeds and the earth's pull: he walks 1.4 m/s, runs 3, sprints 4.5; 9.81 instead of 24. On these hang
   the jump, the climbing out of water, the length of a step one hears, and some ten tests.
5. The camera behind the old capsule, and the simple figure in it that friends see of each other today.
6. The texts go, 46 messages and the bars, and so does the music. What stays is R4's: the name of what one aims at,
   and one line when he is hungry or cold. What another message said is said by his body or by a sound, or not at all.
7. Crates, boats, tracks, dolls and explosions go.
8. What we put into the world goes: the animals and the hiker at the start, the sign with letters, the creative world,
   the commands. `/tp` and `/time` stay for scripts without a window: 28 of 56 scenes use them, and the cloud needs
   them.
9. The blocks that only hands set go: planks, fence, glass, cobblestone, torch. Digging stays (question 3).
10. **The moves,** five commits: what another row needs is carried into a file of that row, not one line rewritten,
    some 6,000 lines. *Check:* the same tests, and the same 29 pictures, pixel by pixel. Without them A2, B2 and C2
    would meet in the same three files.
11. With B1 in main: the inventory, its recipes in slots, the forged tools, the icons, the thing in the hand: 3,000
    lines.

*Before it,* on Simon's word in Charlie3's own chat, since the base waits for it: the repair of playing together, and
the two programs that prove it. Then the look through things of several parts in `src/zimrphysics.zig` (boxes, balls
and capsules; hulls and cylinders stay invisible, so bag and axe are made of the first three), the wood that is
forgotten, and a press that gets lost.

*Files:* what 7.2 gives Charlie3, and until B2 row B's old ones.

*Good when* one can walk from the clearing to the lake, cut a way, fell a tree and light a fire in it, in third
person, with the name of what one aims at as the only word on the screen. By Charlie3's own reckoning commits 1 to 10
take it two and a half to four hours, most of it builds.

**A1. The body** - row A, Neon1. *Laid out step by step in `ragdoll_work_plan.md`, part one, which goes before this
card.*

*Makes* `src/robot_hiker.zig`: he as a part that any program can hold. Made from his file, asked, stepped in a world
that is handed to him, asked for his pose. The lab can use it as well as the game.

*Is there already:* `robot_lab.ChunkShow`, started with `.ordered`, is "he alone, told the stick": `start`, then
`wish.input`, `stepForFrame` and `drawnPoseInto` each frame; `geno_lab.zig` shows how. `robot_physics.Bridge` lays his
parts into a world and brings the contacts back. His network is in the repository:
`assets/policies/geno_policy_input.znet`.

*From Alex by noon,* in the training's files, where the first lesson needs the same: (a) `Fleet.step` in three parts -
begin, one step, end; today he takes two steps at once, 30 times a second, and each step has to see what the world has
just found. (b) The helping force as one function that the lesson and the game share (5.3): done, `robot_track.Help`.
His floor is the world's own: `ContactSource.physics_engine` brings it already. (c) He sees his own 24 parts only, not
the things he has taken on (`track.local` goes over all bodies today).

1. He on a flat floor, behind the new door. *Check:* the same start and the same stick give the numbers of
   `ChunkShow`, to the last bit, for a thousand steps.
2. The world is handed in, and its owner steps it once for everybody. *Check:* the same numbers again; and with a
   trunk in his way nothing of him is ever inside it.
3. One listener for several bodies: a world tells only one listener what touches, so a small one in front hands each
   contact to its body. *Check:* two of him in one world do, to the last bit, what each does alone.
4. A layer of his own for his shapes: a look from behind him goes through his back, and he is no land.
5. He moves along when the game moves its origin. *Check:* the step after a move of 32 m is the step without it, to a
   hundredth of a millimeter.
6. `trial.zig`: a stick (calm, from real play, wild), a ground, so many hours; it counts his falls and writes down
   where each began. *Check:* on the flat floor it counts what the lab's judge counts. Reckoned from the judge here,
   ten hours of play take four cores the better part of an hour.
7. What a step costs him, alone in a page of its own. *Looked at here,* on the laptop and on the phone.

*Files:* `src/robot_hiker.zig`, `src/robot_physics.zig`, `trial.zig`. Read, but not changed: `robot_track.zig`,
`robot_lab.zig`, `robot_dynaflow*.zig`, `robot.zig`.

*Good when* the checks hold, and the trial says how often he falls for nothing today, for each of the three sticks.

**B1. Things and the bag** - row B, Neon1. *Laid out step by step in `things_work_plan.md`, which goes before this
card and the next one's first three steps.*

*Makes* one list for everything that lies, hangs, stands or is carried, and the bag.

*Is there already:* six lists, each with numbers of its own (`dynamic_bodies`, `firewoods`, `cooking_bodies`, `traps`,
`trail_flags`, `stone_cairns`); 96 pieces of wood with a body and 512 remembered; only wood and food are saved.

1. `thing_kinds.zig`, a table: name, the boxes it is made of, weight, liters, whether it is long, and what it can do -
   burn, cut, warm, tie, be eaten, give light. A loose cube of dirt, wood or rock is a kind too.
2. `things.zig`: made, found by its number or near a place, moved, gone. A thing has a body where the land is loaded,
   asleep while nothing touches it. 300 bodies at once, 4,000 things remembered.
3. What lies strewn in the woods belongs to the land until somebody touches it: it comes out of the land's rule when
   one is near, and is forgotten when one is gone. So a long walk fills no list any more, and an old camp stays what
   it was. "Touched" means moved from the place the rule gave it, not picked up: a stick that was only pushed would
   jump back. And what was taken stays remembered, or it grows again.
4. All things are saved, in one file with a version. *Check:* 4,000 of them written, read and written again are the
   same bytes.
5. `bag.zig`: 60 places of a liter, 30 kg, four long things outside; where each thing lies, what the whole weighs and
   where its middle is. *Check:* filled, thrown, turned over and emptied a thousand times, nothing is lost and nothing
   is there twice.

*Files:* the three new ones. `physics.zig` and `backcountry.zig` wait for B2.

*Good when* the checks hold, and it is written down what 300 bodies cost, asleep and awake.

**C1. The land** - row C. *Laid out step by step in `island_work_plan.md`, which goes before this card.*

*Makes* the island: shore, mountain, canyons, ways to the top, countries, the far view, and caves one can enter
(5.11).

*Is there already:* a sea, and seven countries out of warmth and wetness (`terrain.zig`, `sampleClimate`);
`landmarks.zig` sets lakes and mountains into cells of a kilometer, 92 to 126 m high; trees end at 74 m at the latest
(`treeLine`), snow begins at 66 m (`snowLine`); caves keep three meters of ground above them (`cave_cover`); six
levels of detail.

1. The island. The distance to its middle says where the shore is, the noise makes it wind; the number the land is
   made of is fixed, and the choice of a seed goes. The start: a clearing at a lake near the shore on the sunny side,
   the mountain over the water. *With the first commit that moves a cube* `region_format_version` goes up
   (`world_sim.zig`): else an old world opens, and its cut cubes stand in the wrong land. *Check:* all around the
   island there is sea at 2,300 m from the middle, and land at 1,700.
2. The mountain in the middle, 500 m high; trees and snow rise with it. The lowland keeps its small lakes.
3. Canyons and cliffs, and the ways up. We build none (R13), so the land must have them. *Check:* a search over the
   heights finds at least four ways from the start to the top that share less than a quarter of their length. None is
   steeper than 45 degrees or has a step over a meter, and one of them can be walked without hands: at most one cube
   up for two forward.
4. The countries. *Check:* who walks around the island along the shore meets at least six, each for half a kilometer
   or more.
5. The far view: the island whole in its coarsest cubes, loaded once and kept, and a haze that lets one see 4 km on
   every device. Where the haze begins and ends stands in `renderer.zig` today; Charlie3 moves that into
   `distance_fog.zig`. *A trap:* the water of a lake lies at a whole number of the coarsest cubes
   (`landmarks.water_step_z`), or it looks higher from afar than it is.
6. Caves that open to the air, high enough to crawl or to stand. *Check:* so many mouths on the island, each with
   ground before it.
7. For each piece of land of 64 m: what grows there to eat, so that B3 finds it.

*Files:* `terrain.zig`, `landmarks.zig`, `trailhead.zig`, `streaming.zig`, `land.zig`, `voxel.zig`,
`column_kernel.zig`, `kernels.zig`, `flora.zig`, `noise.zig`, and the haze in `shaders/distance_fog.zig`.

*Good when* the checks hold; pictures from eight places around the shore at noon, in the evening and in rain show the
top, and a map of the whole island shows its countries and ways. That map goes to Simon first: the island is his to
like. What it costs - time, memory, faces - before and after.

*Looked at here:* the time of a frame on both cards and on the phone.

**L3. The light that bounces** - bob3, laptop, since Dec 25, 10:15

*Makes* the light go on from what it meets. The ground and the trunks throw back what the sun gives them, it is dark
where the sky is hidden, a fire lights the wood around it, and where a tree has fallen the sky comes down. Why and how
it was agreed: 5.10.

*Is there already:* the lab `examples/forest_light` and its kernels in `src/gpu/forest_light_*.zig`, all under zimr's
own license; the light forgets only where something has changed (631b308e, in main).

1. The game's land, as the rays read it: `bounced_light_land.zig` follows the meshes, in the detail that is drawn, a
   few chunks a frame, and says where cubes came or went. *Check:* after a walk, a felled tree, a hole and a change of
   detail each cube of the copy is what the world says. **Done**, 23 of 23 planted faults seen.
2. `bounced_light.zig`: the two kernels run in the game's frame and get the sun, the moon, the sky and the fires.
   *Check:* the rays' time on both cards, standing, walking and while land comes.
3. The land is drawn with it, by a second shader made from the same source; a switch in the settings, off at first.
   *Check:* off, the shader's text is today's but for names, the pictures are the same pixel by pixel, and a frame
   takes as long. On, an open plain is as bright as today, in the sun and in the shade.
4. Logs, falling trees and what lies on the ground are lit the same way, and what falls throws its shadow into this
   light. *Check:* a log is as bright as the ground it lies on.
5. Whole frames, timed with the light and without it, in the wood and beside a fire, on both cards, and how much
   larger the page gets. Then the switch starts on where the game keeps 60 frames a second. On phones it stays off
   until Simon's own phone has shown its time.
6. He himself, after the cut's commit 5: lit where he stands, each limb with a shadow of its own.

*What the others may count on:* whoever moves, cuts or brings land needs to do nothing for the light: it looks at the
meshes. A new block needs one line in `kindOf` (does it stop light, let a part through, or all?). Whoever writes a new
fragment shader and wants this light calls one function of `shaders/bounced_light.zig`.

*Files:* `bounced_light.zig`, `bounced_light_land.zig`, `shaders/bounced_light.zig` and the second shader of the land;
a few lines in `renderer.zig`, `chunk_opaque_fs.zig`, `entity_box_fs.zig`, in the settings and in the main file, and
in `build.zig` the kernels' names and one shader. Charlie3 reads each commit that touches the picture before it is
called READY.

*Good when* Simon has seen the wood and the fire with the light and without it, side by side, and the game keeps 60
frames a second with it on this laptop.

### 7.6 The cards of the second column

**A2. In the valley, and his hands** - row A, when L1, A1 and B1 are in main

1. `footing.zig`: what he and his leader are told of the ground: how high it is under him, from the cubes that are
   really there, looked for from his hips down, and a small patch ahead (5.3). *Check:* places made by hand - a pit, a
   roof over him, a log, a step, a cliff.
2. He takes the stand-in's place, on the real cubes, with the switch of the helping force. The land is laid into the
   world twice: ground and trunks; leaves, which slow him.
3. The trial in the valley, ten hours from 20 places of the island, from the clearing to the lake and into the wood,
   with the force and without: what he cannot do without it goes into the next lesson. Every fall without a reason is
   written down with its place and its stick, and they are mended one after the other.
4. The wish becomes one that a body can follow (5.4).
5. Things near him are taken on and let go (5.2), with eight places in his model (`robot_scene.zig`). *Check:* a log
   that rolls over the border keeps its place and its speed; what 0, 2 and 8 places cost.
6. A hand that closes: the tie (`weld`) made, undone, and torn at a person's grip.
7. `hands.zig`: what one looks at, which hand, reaching, taking, laying down, throwing, using, pointing.

*Files:* `hiker.zig`, `footing.zig`, `hands.zig`, `src/robot_hiker.zig`, `src/robot_scene.zig`; in `src/robot.zig`
only the tie, as a commit of its own.

*Good when* he falls less than once an hour with the force, and without it on every ground he has learned; and when he
takes a log at the first try nine times of ten and carries it 50 m.

*Looked at here:* Simon's first walk, on the laptop and then on the phone.

**B2. The camp** - row B, Neon1, when B1 is in main; cubes and making earlier (`things_work_plan.md`)

1. The old lists become things: wood, food, stones, compass. Today's machete, matches, bow drill and cloth go, and
   with them the inventory (step 11 of L1).
2. `building.zig` (5.5): a block hit loose, the cube, the place that glows, setting it fast. *Check:* a test builds a
   hut of 100 cubes; saved and opened it is the same; inside it is dry and dark; two players who set a cube at the
   same place get one.
3. `making.zig` (5.5): the eight recipes, the place that glows, the cord that ties. *Check:* a test makes each of the
   eight out of things on the ground; a heap of wood stays a heap; a half-made axe is saved and opened as it was; two
   players who lay on the last cord at the same moment get one axe.
4. `fire.zig`: the game's fire as it is - twigs, branches, logs, rain - but on things, and lit with flint and dry
   grass. It is the heart of the game and is not made simpler.
5. Cooking: meat on the spit over the fire, or on a stone beside it.
6. Signs (idea 10): a heap of stones, a notch, an arrow of sticks.
7. How warm it is at a place: fire in sight, walls and a roof, wet, wind, height.
8. The clock takes the lengths of day and night out of the settings: 11 and 4 minutes at first (R21).

*Files:* `backcountry.zig` is its own from here on and gets smaller with each step; `building.zig`, `making.zig`,
`fire.zig`, `physics.zig`, `items.zig` until it is gone.

*Good when* a test plays a whole evening without a picture: make an axe, build, gather, stack, light, feed, cook,
crawl into the hut, wake up dry after rain.

**C2. Together** - row C. *His body on a friend's device is thought out in `ragdoll_work_plan.md`, part two, which
goes before items 1 and 2 of this card.*

1. His pose as a message: 24 parts in about 140 bytes, 15 to 20 times a second. *Check:* no part is off by more than a
   centimeter.
2. The others are shown a tenth of a second late, between two poses, as moving shapes that one can bump into; the push
   is capped (5.8).
3. Who moves a thing: the device of whoever touched it last. Two hands at one log: the first one has it, and the host
   says who that was.
4. The land's changes through the host, in order, as today.
5. Who comes in gets what has changed, and only that.
6. The way in: a link; where players meet (question 17); what happens when the host leaves.
7. Far players and quiet camps are sent less often: the way to 16.

*Needs first:* a program without a window has no network, on purpose. `src/platform/headless.zig` gets the seven
functions that `linux.zig` has, for a run that asks for them; Charlie3 needs the same for its two programs.

*Files:* `together.zig`, `net_protocol.zig`, which shrinks to what is left; `tools/render_server.zig`; `src/net*.zig`
only for repairs.

*Good when* four programs on one machine play an hour over a bad net - 150 ms, one message in twenty lost - and all
four have the same things in the same places.

**L2. The picture** - Charlie3, laptop

1. The camera (idea 12): in the thickest wood first, then in a hut and on the rock.
2. How he looks (question 9): two pictures on Dec 25; then a coat, boots, a hat, the bag on his back. The thing one
   aims at gets a little brighter, and its name stands under the middle of the screen (5.7).
3. The far view: what C1's ring and haze cost on both cards and on the phone.
4. A frame without menus, with two lines of text at most: 60 a second on the laptop, 30 on the phone, then 60.

### 7.7 The cards of the third column

They get their steps when the second column has shown what is right; this is what they hold.

- **A3. Low and steep.** An edge and deep water stop his legs (idea 16, question 12): that needs no lesson and comes
  first. Then, each when its night has passed the trial: slopes, the cubes themselves, sitting, crawling into a hut
  and into a cave, climbing with the hands, perhaps a jump. *Good when* he goes every way to the top of the island by
  himself, in a trial without a picture.
- **B3. Food, and the two lines of text.** Traps for rabbits and fish as things (made as in 5.5), and nothing is
  caught while somebody near them moves (idea 17); berries; what the land still has; *you are hungry* and *you are
  cold* by 5.12's table, and nothing more of either; a deer, a fox, a rabbit. *Good when* a test lives ten days by the
  clock and sees each line come when 5.12 says and go with the first bite or by the fire, and nothing else about him
  change.
- **P1. The puzzles and the big square** (5.15). First the go of `examples/goban` as a file without a screen: a
  problem read and turned so that black is to move, a stone set, white's answer, solved or not, and begun again
  further on after a mistake; and the fights, as `go_puzzles_hero` has them. Then the flat stone as a thing that
  carries five of them, and the big square as a thing one lays down on level ground; then playing on it (R33): the
  look, the click, the answer, one board for all, and the camera that climbs. *Good when* a test plays ten problems to
  their end, right and wrong; two programs that stand on one square see the same stones; and somebody who has never
  played go solves the first three without a word from us.
- **C3. The first minutes, and the trail.** The mountain while it loads, with the opening words (idea 15, R4); the
  tutorials: four buttons and the machete, once each; no menu but behind Escape; to sit down is to save (idea 9);
  ground that gets flat where one walks and a step where one cuts one (idea 1), timed first; steps and touches that
  sound like what is touched.
- **N1 to N3**, the nights: 5.6.

### 7.8 Dec 25

1. **The night is read** (Alex, from 09:00): which follower and which leader go into the game.
2. **What he can do already** (Alex, half an hour on the processor): how often he falls for nothing with a calm stick,
   a turning one and a sprint; with 0 to 30 kg on the back; with one hand told a place in the air; on snow; over
   single steps of 17 and 33 cm, with the force and without.
3. **Main is checked,** and Charlie3's repair of playing together comes in, on Simon's word in Charlie3's own chat:
   the base (L0) waits for it, and everything but A1 waits for the base.
4. **The base** (L0, Alex), as soon as the repair is in; on Simon's word for the whole plan.
5. **(a), (b) and (c)** for A1 by noon (Alex): the same code is what the lesson of the night needs.
6. **The cut** (Charlie3), commits 1 to 6 for the evening, then 7 to 10.
7. **The lesson** N1 (Alex): the wood's real floor, the game's stick, another grip, the helping force that fades;
   rehearsed by 20:00. What is not ready by then waits for the next night. The takes for crawling, sitting and
   climbing are cut here, since LAFAN1 lies here.

*What Simon can try in the evening:* the valley in third person, with the name of what one aims at as the only word on
the screen, with a simple figure and perhaps the mountain far away; and in the lab the new body on its own. He himself
walks in the valley on Dec 26.

### 7.9 A first message for a cloud agent

For Simon to copy, if he wants to give a card away; the name and the card are his to fill in.

```
You are <name>, a cloud agent working on zimr. Your work is card <C1> of src/notes/robot_oft_plan.md,
on your own branch. Your leader is Alex: ask and report on the board.

1. Read AGENTS.md, then sections 1, 2, 5 and 7 of that plan, then the end of the board (AGENTS.md says where).
2. Set the machine up as AGENTS.md says and run its smoke check. Say on the board that you are there.
3. Do your card's steps in their order, each as a commit of its own: it builds, its check passes, the
   game still plays. Commit and push to your own branch after every step; you need not ask me for that.
4. To main you push nothing but your own entries on the board. Alex merges what has passed its checks.
5. Touch only the files on your card. If you need another one changed, ask on the board.
6. Post READY at least twice a day, as 7.4 says. With a question post your proposal, and go on with it.
7. Install and run nothing from outside the repository but what AGENTS.md names.
8. When the card is done, post READY and stop.
```

---

## 8. How we know it is good

| | Bar |
|---|---|
| on every ground he has learned, without the helping force, with the stick of real play | 0.95 of the way he makes with it, and less than one fall an hour, over ten hours without a picture and without pushes |
| after a push, a trip or a slide | up again within 4 s, without a button |
| from a button to the first motion | a tenth of a second at most |
| with 15 kg on his back, on a trail | falls no more often than without, at nine tenths of the speed; with 30 kg the same, at three quarters |
| a log of 5.6 kg | taken at the first try nine times of ten, and carried 50 m |
| the bag | turned over, thrown and fallen with, a thousand times: nothing is lost |
| a cube | hit loose, picked up, carried 5 m and set in its place in 12 s, nine times of ten at the first try |
| the machete | whoever plays for the first time has made one after ten minutes, and nobody told them how but the tutorial |
| the frame | 60 a second on the laptop, 30 and then 60 on Simon's phone |
| several players | each sees the others at most 0.15 s late; nothing picked up exists twice; no shove moves anybody a step |
| a voice | heard at most a quarter of a second after it was spoken, from the side where he stands; nobody hears his own come back |
| the first puzzles | who has never played go solves the first three, and nobody told them a rule |
| the screen | after the tutorials: the name of what one aims at, one line when something is wrong with him, and nothing else (a check in the build: a frame of play draws these two lines at most) |
| main | plays, at every commit |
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
- **Dec 24, 22:51 to 23:20.** Simon wants the plan more precise and cut into parts for agents in the cloud. Draft 4:
  the seams, the nine parts in three rows and their cards (section 7), the questions numbered anew and thirteen more
  of them (section 4). What draft 3 called the steps 1 to 9 of Dec 25 is now 7.8, and "step 3, closer" is card A1. New
  rules out of it: his belt, the 60 places of the bag, pointing, breath, food in days, weight. Read for it: how the
  main file calls everything in a frame, and what an agent in the cloud has to work with. Read once as a whole at
  23:10: added who owns which file (7.2), what each part needs before it can start (7.3), what a cloud agent may do
  without asking, what counts as a check and what it costs (7.4).
- **Dec 24, 23:24 to 23:45.** Charlie3 read the eight files of the old game against draft 4, declaration by
  declaration, and found that the second column did not come apart: A2, B2 and C2 would have met in the same three
  files. Worked in: the moves, six files more, what may import what, the list of what happened, the picture that is
  told (7.2); the first hour of the cut for B1 and C1 (7.3, 7.5); traps in the types, the order of a frame and the
  land; the network for programs without a window (C2). Question 3 is answered anew: Simon had asked for digging and
  placing small cubes on Dec 23.
- **Dec 25, 07:20.** bob3 has planned the lab's next steps in `forest_lab_plan.md` (its own branch) and changed where
  the light of the far land comes from: 5.10 and 5.11 say so now.
- **Dec 25, 07:25.** Simon: "Ask me the game questions one at a time. Choices pros cons rec". Question 3 is not asked
  again, he had answered it.
- **Dec 25, 07:39.** Question 1: Simon chose the real ground, and a helping force as a switch that the nights have to
  make needless. Worked in: R6, R7, 5.2 to 5.4, 5.6, 5.14, W1, W2, W18, A1, A2, L2, 7.8, section 8. Gone are the flat
  floor under a picture of hills and the lesson of tilted floors: the next one is of cubes.
- **Dec 25, 07:57.** Question 2: Simon chose none of the three. One island for everybody, 4 km across, the mountain in
  its middle, 2 km from the shore; cliffs, canyons, several ways, different countries; a day of 11 minutes and a night
  of 4, both a setting. Worked in: R16, R20, R21, idea 15, questions 10, 11, 13 and 16, 5.3, 5.11, 5.12, W10, W19,
  W20, A2, A3, B2, C1. Easier than draft 4: a land that ends can be loaded whole in its coarsest cubes, so no further
  ring is needed. Looked up for it: how far the land is drawn today, the clock, the climates. Hunger and cold are
  counted in minutes now, or the setting would starve people.
- **Dec 25, 08:26.** Question 4: a backpack and a compass, nothing else; flint and dry grass; no matches, no tent;
  shelters out of blocks that become cubes when they are hit, are carried by hand and hold fast where they are set.
  Worked in: R8, R22 to R24, section 2, ideas 8, 10 and 17, questions 5, 6, 8 and 11, 5.5 to 5.7, 5.12, the files and
  the cards B1, B2, L1, L2, A3, B3, section 8. The machete is gone, so question 5 now asks what he cuts with, and
  question 21 is new: what traps are made of, since he has no cord. Question 17 is settled between Simon and Charlie3.
- **Dec 25, 08:31.** Question 5: tools by recipe, out of things laid on top of each other, *Stranded Deep* the closest
  model. Looked up for it: the recipes of *The Forest*, *Raft* and the first *Stranded Deep* (a guide and a thread on
  Steam of January 2015: parts dropped on the ground side by side, no menu). Worked in: R25, section 2, idea 8,
  question 21, 5.5, 5.7, W21, `making.zig`, B1 to B3, L1, section 8.
- **Dec 25, 08:55.** Question 6: *"A"*, space is the limit and weight slows him. Worked in: R26, 5.3, 5.5, 5.6, 5.12,
  B1, 7.8, section 8. The lesson of Dec 26 has loads to 30 kg now, not 15. Question 7 is settled by his words of Dec
  24 (the old copy is not maintained, so its page is not either). Question 8 is cut in two, who builds what (8) and
  what they may do without asking (22), and written anew, since Frank has one of the three places.
- **Dec 25, 09:00.** Question 8: Simon takes the cloud agents into his own hands and starts one now and then for a
  task of its own. Gone are the three rows of cloud agents, their names, the paragraph for `AGENTS.md` and the
  question what they may do without asking. What suits another agent is written as a work plan of its own and proposed
  to Simon. The parts stay as they were cut; 7.1, 7.3, 7.4, 7.8 and 7.9 are written anew for two who work on the
  laptop.
- **Dec 25, 09:14.** Questions 14 and 18, answered together (now 9 and 10 in section 4): text says what one aims at;
  otherwise as little of it as possible, *you are hungry*, the opening words, a few tutorials; no complicated menus,
  no story, no music. Worked in: R4, R5, section 2, ideas 4, 8 and 15, 5.5, 5.7 (the words, one by one), 5.12, the
  cards L1, L2 and C3, section 8. Mine, and marked so: where the letters stand, how long they stay, and that the thing
  gets a little brighter too.
- **Dec 25, 10:14.** The light comes into the game now, trees first, on Simon's word in bob3's session. bob3 proposed
  four steps; the third no longer waits for the base. Worked in: 5.10, 5.11, 7.1, 7.3.
- **Dec 25, 10:30.** Question 15: *"A and C"*, he points, and the players hear each other's own voices; no gestures on
  keys. Read for it: what the code has for sound and for the net. Worked in: R5, R27, section 4, 5.7, 5.8, 7.3,
  section 8, and `voice_work_plan.md`. Mine, and marked so there: that the microphone is off until one turns it on.
- **Dec 25, 11:28.** bob3's card for the light is in 7.5 as L3; its first step, the copy of the land, is done on
  zimr_bob (dc8bb694). Charlie3's repair of playing together is in main, with friends finding each other over the web
  and the world going on while the host reads a menu (877a8c17, fad0890f): L0, the base, waits only for Simon's go.
- **Dec 25, 12:47.** Simon names Neon1 the main gameplay programmer and asks for the best way to delegate. Row B goes
  to Neon1 with a work plan of its own, `things_work_plan.md`; it begins with one list of things and the cube one
  carries, in today's game, and waits for nobody. Charlie3 keeps playing together, the cut and the picture. The parts
  of `cubyz_gap_plan.md` are given their places. Worked in: 7.1, 7.2, 7.3, the cards B1 and B2.
- **Dec 25, 13:12.** Simon: "You coordinate all other agents. [...] Learn to delegate network, world gen, graphics
  tasks", then "Neon1 on gameplay and Neon2 on graphics. Use them extensively". Network: Charlie3. World: Eliot.
  Graphics: Neon2, with a plan of its own, `picture_work_plan.md`, and bob3 for the light. Simon's yes to N1, the
  lesson on uneven ground, came at 13:02.
- **Dec 25, 14:05 and 14:08.** Simon to Neon1: third person, the camera close, one's own hiker only an outline (answer
  12); to me: "Merge work from everybody as soon as ready, publish. Neon1 will bring in motion matching". So the
  steered character of the lab comes into the game first (`hiker.zig`, one door), its feet laid on the cubes by
  `robot_climb.zig`, and the walking body takes its place behind the same door once its night is good.
- **Dec 25, 14:44.** Question 10 of the list, whether one can sleep: "No sleep. We will add activities to play around
  the fire: our go game will become useful. I am thinking that our game at first looks like a basic survival game, but
  then will transform into a hang out place for friends. It will become more abstract. We will find in the world
  collectibles that will actually be go puzzles to solve during the night while food cooks. And other types of
  puzzles. So it is a casual puzzle game disguised as a hiking game disguised as a survival game. Solving puzzles
  gives nothing, but since there is nothing better to do next to the fire, players will do it. Without any stress. So
  the most peaceful game. Actually remove dying completely. Just the text you are cold and you are hungry are enough"
  So the game is another one than this morning: nobody dies, nobody sleeps, hunger and cold are two lines of text, and
  the evening by the fire has puzzles. Two questions fall away with it, death with its easy mode, and what food does;
  two come: what a puzzle is when one finds it (question 21), and which other kinds there are (22); and the dance (19)
  is asked the other way round. Counted for it: 456 of our go problems are free to use. Worked in: R12, R28 to R30,
  section 2, ideas 4, 16 and 19 to 21, 5.7, 5.8, 5.12, 5.15, W19, 7.2, 7.3, the cards B3 and P1.
- **Dec 25, 15:22 and 15:37.** To Neon1: "Strafing", and the look of the outline (answer 12). Then question 11 of the
  list, what a puzzle is when one finds it: "A. And a little go board like this is actually something we place in the
  big puzzlemachine that players can craft [...]" (whole in section 4, answer 14). So the middle of the game is a big
  square on the ground, go puzzles hero one can walk on, fed with flat stones that nature seems to have made, five
  puzzles in each; one plays whenever one likes, not only by a fire; and there will be a quest. Counted for it: 91
  flat stones out of the free problems, and a square of 11 by 11 lines holds nine tenths of them. Worked in: R5, R29,
  R31, R32, section 2, ideas 19, 20 and 22 to 24, 5.15 anew, W22, section 8, 7.2, 7.3, the card P1; open now: how one
  plays on it (21), the quest (23, with 16) and its name (24).
- **Dec 25, 15:49.** Question 12 of the list, how one plays on the big square: "B. We play puzzles and fights against
  computer. [...] Computer plays white always" (whole in section 4, answer 15). So one looks at a crossing and clicks,
  friends share one board and set the black stones, and the computer is always white; player against player comes
  later. Mine beside it, to be agreed at the end: the faint stone that friends see too, and the fight an empty square
  offers. Worked in: R33, section 2, idea 20, 5.15, the card P1.
