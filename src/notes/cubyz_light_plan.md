# The forest's light — plan

**Status:** version 4, DECIDED on Dec 24. Simon handed the open decisions to Bob3 ("Decide for me the decisions"): section 9 has them. The foundations are built, in a lab of their own, `examples/forest_light`, in main since that evening (56a24f13). Nothing of it is in the game: "Dont integrate just yet into the voxel game but build foundations that will be useful there". What comes next has a plan of its own: `forest_lab_plan.md`.  
**The goal** (Simon, Dec 24): light from the sun and from fires that bounces, at 60 frames a second in the forest, on the web and natively; and the card's own rays natively, where they give a better picture.  
**Where it comes from:** the raytracer's plan, D5 and D8 (`raytracer_v3_game_and_studio_plan.md`, section 5).  
**Who:** Bob3 writes what is shared, in `src/`, with its tests, and the lab. Charlie3 writes everything inside the game, `examples/cubyz/`, which is GPLv3 while zimr's `src/` is ZLIB: nothing is copied from the game into `src/` or into the lab.

---

## 1. What it is for

The game is about clearing a small place in thick forest and making a fire there. Light, far view and thick growth are what sets it apart. So these are the sights to serve, the most important first, and what each of them lacks in the game today:

| The sight | What it lacks today |
|---|---|
| **Under the trees:** dark in the thick, brighter toward a glade, patches of sun on the floor, leaves that glow with the sun behind them | Light is counted from cube to cube, so 60 % of the sky's light is left on the ground under a closed roof, much the same everywhere. A real wood of birch and oak lets about 15 % through, one of beech and lime 1 to 3 % ([Hagemeier and Leuschner, 2019](https://agris.fao.org/search/en/records/65dfdbb37c7033e84bef4bd4)). |
| **The clearing:** a tree falls, and light comes down through the hole | The sun's patch comes. The sky's light changes little, since most of it was there already, and nothing is thrown back from the sunlit ground. |
| **The fire at night:** its light on trunks and under the crowns, moving shadows behind, real dark beyond | The nearest fire has its shadows. No light comes back from what a fire lights, the other fires have no shadows, and people and wood cast none. |
| **The far view:** mountains that lay their shadow over the valley in the evening | The sun's shadows end 48 m away. |

**On a phone** a step stays only if the game still runs well with it.

## 2. The ray's copy of the world — built

Every ray goes through the same thing: a copy of the cubes that knows of each whether it is open, solid or leaves. `src/gpu/voxel_ray.zig` holds its layout and the walk, one source for the page, the native card and the processor; `src/forest_light_land.zig` fills it, moves it along with the player and knows what the card does not have yet.

| | |
|---|---|
| cube | the finest are a third of a metre wide |
| block, 4 × 4 × 4 cubes | two words: which of its cubes are not open; two more: which are leaves; one colour, for the light it throws back |
| group, 16 cubes wide | which of its blocks hold anything |
| chunk, 32 cubes wide | all open, all solid, not here ("ask the next ring"), or a record of 10,304 bytes |
| region, 4 × 4 × 4 chunks | one bit: not all of them are open |
| ring | a table of 16 × 16 × 32 chunks; each ring's cubes are twice as wide as the last one's; up to six |

- **A chunk's place in its table is its own position modulo 16, 16 and 32**, so nothing moves in memory when the player does.
- **The walk leaps over what is open**: a region, a chunk, 16 cubes, 8, 4, 2 or one. It counts cells in whole numbers, so it never skips a cube at an edge and never stands still. Tested against a walk that visits every cube.
- **Rings as the game has them.** A ray goes from ring to ring. Coarse cubes lie lower by their size less one, as the game draws them, and a ray that comes into a coarser ring under its ground passes until it is out in the open once: else every seam would cast a shadow. Two rules for whoever fills it: a ring's table covers what the finer ones cover, and each column stands in one ring only.
- **Its size in the game:** 435 and 456 chunks needed a record at two places of the valley, in all six rings together (counted on Dec 24): 4.5 to 4.7 MB. Room for 1,024 is 10.6 MB; if it fills up, `setChunk` says so and the chunk stays what it was.
- **Steps a ray takes**, in the lab's woods, on the average and at most: the eye's 10 to 33 and 149, the sun's 39 to 67 and 119, a fire's 10 to 46 and 166, those of the points 15 and 161.

## 3. How the light is worked out — built

`src/gpu/forest_light_kernels.zig`, in every frame: `listPoints`, `updatePoints`, `recallShares`, `castStraight`, `lightPixels`. Two principles carry it:

- **No pixel rolls a new chance in each frame.** What is found is kept in the world, at points in the air and on small squares of the cubes' sides, and grows better with each ray. So there is no grain and no filter to hide it, and a view that stands still costs little.
- **What is kept is what can be seen, not how bright it is.** A point and a square keep the share of the sun or of a flame that arrives there. The sun's strength and a flame's flicker come on top when the picture is made, so a fire can flicker without one ray more.

**The light that bounces: points in the air** (`src/gpu/forest_light_points.zig`).

- Levels of 64 × 64 × 32 points around the eye: one for each cube of a third of a metre in level 0, one for each 2 × 2 × 2 in level 1, and so on. A computer keeps levels 0 to 4, a phone 1 to 4. 8.4 MB a level.
- A point keeps the light for each of the six ways a face can look: that of the sun and the sky after bouncing, and that of the fires, apart from each other. A pixel reads the eight points around it, and only those on the open side of its face.
- **A point's rays begin on the faces it lights**, not at the point: so what it keeps is the light on those faces, and corners and trunks are right without a shading of corners. 16 rays a turn; what they meet shines with the light that the points there know, so every turn adds one bounce more.
- Points without anything near them cast nothing. An eighth of the others has its turn in each frame; once a point's mean is whole it rests three rounds of four.

**The sun and the fires straight: squares on the cubes, a sixteenth of a cube wide**, as in the pictures on the cubes, and never smaller than a pixel.

- A square keeps the mean of up to 64 rays to different places in the sun, and of the same for each of a fire's three flames. The camera of the frame before says where it was in that picture. So the edges are soft like the real sun's: sharp at the foot of a trunk, wider the farther the shadow falls.
- Squares whose rays all found the same, and whose neighbours agree, rest. In a view that stands still there are 2 to 9 rays for 100 pixels, while walking 5 to 41.
- **A fire is three flames that stand still** and burn brighter and darker one by one. So the shadows dance, and nothing is forgotten.

**Leaves** let half the light through on each metre, and a leaf's face is lit from behind through its own cube.

**After a change** (`src/forest_light_past.zig`: a tree felled, a fire lit) all of it is asked more often and older rays count for less, for a second. By the numbers in the code the light should have settled by then; nobody has watched a tree fall in the lab yet (`forest_lab_plan.md`, step 1).

## 4. What it costs, and how near the truth it is — measured on Dec 24

**Milliseconds of the graphics card for the light of a frame**, 1280 × 720, standing / walking and turning, 0 rays lost, no error from the validation layer. The lab's own rays from the eye come on top (Radeon 0.7 to 2.3 ms), and showing the picture (0.4 ms). A game that draws triangles does not pay them.

| | woods | clearing | up in the crowns | over the trees |
|---|---:|---:|---:|---:|
| Radeon 780M (in the laptop's processor), native, final version | 3.8 / 4.4 | 4.0 / 5.2 | 3.7 / 4.1 | 3.5 / 4.8 |
| the same card, in the browser, 20:32 (before the last repair) | 5.1 / 6.2 | 5.7 / 7.3 | 5.2 / 5.4 | 4.3 / 6.0 |
| RTX 5060, native, final version, Dec 25 | 1.8 / 2.0 | 1.8 / 2.5 | 1.6 / 1.7 | 1.8 / 2.5 |

Both cards cast the same rays, but for 7 in 90,000 at most, and draw the same pictures. **Not measured:** a real phone (a guess: 10 to 25 ms), and any of it in the game.

**Against whole light paths**, 256 a pixel with up to 16 bounces, after 40 rounds of all points. "Light": all of it together beside the truth. "Faces": how far the mean of a whole cube's face is off, in the light's own mean.

| | levels 0 to 4: light | faces | levels 1 to 4 (a phone): light | faces |
|---|---:|---:|---:|---:|
| woods by day | 0.0 % | 9 % | −2.4 % | 16 % |
| clearing by day | −2.8 % | 5 % | −3.3 % | 6 % |
| crowns by day | −2.7 % | 14 % | −0.2 % | 24 % |
| clearing in the evening | −1.8 % | 5 % | | |
| clearing at night, one fire | +2.0 % | 12 % of each face's own light | | |
| over the trees by day | −9.5 % | pixels: 24 % | | |

- Levels 2 to 4 alone: woods −5.2 %, faces 26 %.
- Side by side the two look alike but for one thing: a hard shadow edge has small teeth, the steps of the squares.

**The card's own rays** (Simon asked for them where the picture gets better). They need triangles. The game draws 720,000 to 840,000 rectangles around the player, twice as many triangles; the tree over them has to follow each chunk that changes; and leaves that let a part of the light through hand every hit back to the shader. Nothing published was found that lays such rays beside a walk like ours through cubes. What one ray sees is the same either way: so the picture would not get better, at most quicker, and it is quick enough already. So: not now. They stay possible behind the same call, natively only.

## 5. What the game will have to give it — thought through, nothing built in the game

1. **The cubes**, ring by ring as it has them: `setWhole` for a chunk that is all air or all stone, `setChunk` for any other. Best packed where the chunks are built, in the workers: the game's jobs have room for 10 KB more a chunk (Charlie3). What `setChunk` takes on the processor is not timed.
2. **A felled tree, a cut cube, the changes of another player:** `setChunk` again for each chunk that changed, in every ring; `sendLand` sends only those; `Past.disturb`.
3. **The way of the player:** `moveWindow`, when a ring's window moves on by a chunk.
4. **The fires:** place, size, light, how bright each flame burns now; 16 at most.
5. **For each pixel, what it shows:** how far away, which of the six ways the face looks, its ring. The game draws and lights in one pass today, so the depth has to be there first. **The points alone** any shader can read while it draws, without that change: the phone's way. A ray begins in the open cube before the face: the pixel works that cube out by rounding, never by cutting off digits, or dark lines appear along the edges.
6. **What moves** is not in the copy, and should not be: `forest_lab_plan.md`, step 4.

What stays forbidden in a page for Simon's phone: draws whose count the graphics card writes (they lose it), derivatives in a shader, and a sample that chooses its own level inside a branch or a loop.

## 6. Three steps without any ray, inside the game — Charlie3's, once Simon wants the light in the game

Charlie3 has said yes to all three. They help the phone most, and wait for nothing else.

**A — The light out of the rectangles.** The land is drawn as rectangles, each over as many equal faces of cubes as lie together. Today one ends wherever the counted light goes down a step or a corner is shaded differently, and each costs six vertices, which a phone feels most.

- **Each face of a cube gets a word of its own**, 4 bytes: the counted light on it and the shade of its four corners. The whole count fits, four colours of 6 bits and four corners of 2, so the light may fall in steps three times finer than today (Charlie3).
- **A chunk's words lie behind its rectangles**, in the same buffer. The 24 bits of a rectangle that hold light and shade today say where its first word is; 20 are enough at worst. The words stand in the order of the picture as it is drawn, so the pixel needs neither the face's direction nor its flags: it knows its place in the rectangle and reads its word.
- **The look stays as it is**, but for the finer steps and for the corners, which four numbers blend instead of three. And the rectangles grow over all faces with the same picture, in every ring. In the coarser rings the light goes down several steps from one cube to the next, so in the shade they hardly grow there today.
- **The count itself stays**, and with it all that hangs on it (Charlie3): beyond the shadow map it holds the sun back from caves and the woods' floor, a torch glows by it, the workers find the mouths of caves with it, and there is light where no point in the air reaches.
- **It may then be told to lose more in leaves**, so that the woods get darker everywhere, on the phone too, without one rectangle more.
- What it costs: one more number read for each pixel, and 4 bytes for each face of a cube, so the buffer has to grow. That a pixel can read such a buffer on Simon's phone is known: the raytracer's page does it. Water's two shaders have to read words as well.
- **What it brings, counted on Dec 24** in the valley: 72 to 74 % of today's 720,000 to 840,000 rectangles are left, in all six rings. Leaves keep 93 to 95 % of theirs, since most are single faces anyway; the ground, wood and stone keep 47 to 48 %. So it helps, but not where the leaves are thick: a phone needs something else there.
- Its rival was Charlie3's, the count in points, one for 4 × 4 × 4 cubes: dropped by Charlie3 for the words, which neither blur nor leak.

**B — The mountains' shadow as a height.** Today the sun's shadows end 48 m away. For each place of the land one number is enough: how high the shadow reaches there. What stands higher is in the sun.

- **One pass over the land's heights gives it.** Lines of light run over the land, away from the sun. From row to row each takes whatever is higher where it crosses, the ground or the shadow it brings along, less what the light falls over one step. So each place costs one step, however long the shadow is. (That such horizons can be found in a time that grows only with the size of the land is known: [Timonen and Westerholm, 2010](https://diglib.eg.org/handle/10.2312/CGF.v29i2pp723-731); only its abstract was read.)
- **A line keeps its own shadow all the way**, and only at the end two lines are blended for the place between them. A blend in every row would smear the shadow's edge by up to 6 places after 128 rows (Charlie3).
- Two pictures of 512 × 512 heights: 384 m wide with a number each 0.75 m, and 1.5 km wide with one each 3 m; 262,000 steps each (computed), in a worker, a few times a second. The heights, trees included, come from the workers with each column, as they are drawn: the coarser rings stand a little lower than their blocks.
- The land's shader reads one number, and blends the last two pictures: so the shadows creep, where a map drawn again makes them jump.
- **Inside the near map** the crowns in the heights would darken patches of sun that the map draws rightly. So there a pixel follows the light up to where the map begins, and asks the heights at that place: they count only what the map cannot see. Both hold the light at the same lowest height, or the two shadows do not meet (Charlie3).
- What it leaves out: overhangs, and the gap under a far tree's crown.
- Its rival is two coarser shadow maps, drawn several times a second when the shadows are longest. A march through the heights for each pixel, Charlie3's first idea, finds the same as the pass and costs more.

**C — Whoever stands at the fire casts a shadow.** People, sticks and a falling tree within the fire's reach go to the shader as boxes, sixteen at most, and a pixel asks for each whether it stands between it and the flame. So their shadows dance on the trunks behind them.

**The near map** jumps under a low sun, being drawn about once a second: the tip of a 10 m tree's shadow goes half a metre at a time with the sun 15° high (computed). Charlie3 lets it follow the tip instead (B10.12 of the game's plan).

## 7. What comes next

**It has a plan of its own: `forest_lab_plan.md`** (Dec 25, begun on Simon's go: the trees first). All of it is built in the lab: the check that is still owed (a quiet page, a phone); trees one can cut; the day that passes, with a mountain far away and the air before it; a real fire; a figure at it; a torch in the hand; moon and stars; mist with sunbeams; the lake as a mirror; light that decides what grows; finer light; the loose ends, among them the 20 planted faults that no test sees; and the way into a game that draws triangles.

**Into the game** it goes now, on Simon's word of Dec 25, with Alex, Frank and Charlie3: the points first, on every platform; then what moves and its shadows; then, on a computer, the sun by rays. That plan says how, where it speaks of the way into oft.

**The light of the far land**, which stood here for an hour as three numbers for each place, is step 2 there. A computer lets the points go on outward instead; the three numbers stay the way for a phone (step 12), and their first is step B in section 6.

## 8. Thought through or tried, and why not

| For the sun and the fires | |
|---|---|
| A ray from every pixel in every frame | Was the first version: 9.5 ms for a frame's light in the woods, on the Radeon. The squares that remember brought it to 2.9, while walking to 3.8. |
| Another chance in every frame, and a filter over it | Grain, or a filter that smears leaves and grass. |
| Flames that lean to and fro | What a square had found never stayed true, so its means had to be short, and half shadows had grain. Three flames that stand still, each with a flicker of its own, look as alive. |
| A ray only beyond the near map | Step B gives the same shadows for one number read. Only overhangs are missing, and far away nobody sees them. |

| For the light under the trees | |
|---|---|
| The game's count of today, finer | It knows no direction and no bounce. |
| A cell for each face of a cube, in place of points | It grows with every leaf (1.3 million faces around the player), and what moves gets nothing from it. |
| Rays that begin at the points themselves | What a point in the air sees is more than what the face beside it gets. The woods came out 4 % too bright, with a phone's levels 9 %; with rays that begin on the faces it is 0 and −2 %. |
| Faces weighted by how a point sees them; a turn left uncounted that finds a face, but not on the lit side | Both tried on Dec 24 and left out for the simpler rule. The second changed the light of the woods by 0.3 to 1.6 %. |
| Groups of 64 cubes in the walk; leaps over several open chunks at once | They save nothing (counted). |
| The workers work the light out, once for each chunk | The light the sun throws back changes all day. For the sky's light alone it would do: the way out if a phone cannot carry the points. |
| Leaves with holes in their pictures, which light passes | Holes in what is drawn cost a phone its early test of the depth. |

## 9. The decisions

Simon, Dec 24: "Decide for me the decisions." So Bob3 decided them; each can be turned around.

- **L1 — The order:** the foundations first, outside the game (Simon). In the game, once Simon wants it there: steps A, B and C, then the light under the trees, then the fires, then the sun.
- **L2 — Leaves** let half the light through on each metre: about a tenth is left under a crown of 3 to 4 m, much as in a real wood of birch and oak.
- **L3 — The dark** is as dark as the rays say, and the eye gets used to it.
- **L4 — The light that bounces is kept at points in the air**, on every platform; the finest level on computers only.
- **L5 — The sun's shadows are soft like the real sun's**, without grain: the squares keep what their rays find. Sharp edges stay as a switch in the lab.
- **D8, the raytracer's open one:** the light in the forest goes through the copy of the cubes by our own walk, on the web and natively alike; the card's own rays stay possible behind the same call (section 4).

## 10. Who does what, in which files

| | |
|---|---|
| `src/gpu/voxel_ray.zig`, the copy and the walk; `src/gpu/forest_light_points.zig`, the points; `src/gpu/forest_light_kernels.zig`, what runs in every frame | Bob3 |
| `src/forest_light.zig`, the calls a program makes; `src/forest_light_land.zig`, the copy's keeper; `src/forest_light_past.zig`, what is kept from frame to frame; `src/forest_light_tests.zig` | Bob3 |
| `examples/forest_light/`, the lab: woods, a clearing with a fire, crowns; day, evening and night | Bob3 |
| Step B's pass over the heights, plain arithmetic with its tests, in `src/` | Bob3 |
| `examples/cubyz/`: steps A, B and C; later the workers' records and what section 5 asks for | Charlie3 |

## 11. Journal

- **Dec 23:** the draft. The numbers of section 2 are from a program on the processor that builds Charlie3's six rings with the game's own files and sends the rays; four ways to group the empty space gave the same shadow for every pixel. Assumed, to be confirmed by Charlie3: 8 × 8 chunks a ring, three on each side of the middle two. No GPU time yet.
- **Dec 23, Charlie3's answers to draft 1's six questions, for draft 2:** (1) The rings fit, with two changes to section 2. A column goes only when it lies one parent farther out, so up to 12 x 12 columns of a ring can be there: a place modulo 8 names no single one (16 x 16 entries a ring, or the copy takes the 8 x 8 square only). And while land loads, a coarser column stands in until all four finer ones have come: the table needs a third value, "not here, ask the next coarser ring". At the highest view setting the outermost ring is 16 x 16. (2) The workers can make the records: a job builds a whole column into 1 MiB, less than half used; `MeshStorage.rebuildChunk` after an edit, and chunks loaded or sent by another player, must make them too. (3) Agreed where a ray begins. The four varyings are full: the ring rides on the flags number, read by rounding. (4) The phone's time is not known; its picture is 1080 x 2096, so 6 to 18 million steps become 15 to 44 million. (5) Near to far is possible and will be measured. (6) One more word a rectangle is fine, in a buffer of its own. That the light faults left are mostly under overhangs is a guess, not measured. No indirect draws for the light: they lose the GPU on Simon's phone.
- **Dec 23, night, draft 2** (written from the game's files as of 22:20, nothing run: the laptop was training). The game had changed under draft 1: thick woods (414 trees, 147 thickets and 359 young spruces on 64 × 64 m around the start, 1.27 million faces around the player), an eye that gets used to the shade, a sun map that is drawn only when something has changed, and 1.1 million pixels at most on a touch screen. So: the light under the trees moves before the sun; the ray no longer pays for itself by saving a shadow pass, and two coarser maps are a rival to it; leaves get a bit of their own; the light may be kept in points in the air, which draft 1 had turned down for leaking through thin walls: the forest has none, only huts do; and whoever stands at the fire casts a shadow.
- **Dec 23, close to midnight, draft 3.** Charlie3 answered draft 2's four questions from the code: five things hang on the light in the rectangles, a record fits, a pass of kernels fits, two coarser maps are welcome but have a rival, the land's heights marched toward the sun. And Charlie3's own idea: the count in points at every ring, so that rectangles carry no light on the phone either. What follows from it: the count stays everywhere and only leaves the rectangles, as a word for each face behind them (step A); the shadow's height in one pass over the land (step B), where a march for each pixel would find the same; the rays keep what only they can do. Two decisions got simpler: L1, and the sun on the phone, which is no question any more. One of my helpers read the paper of 2020 on light in points, and NVIDIA's guide: the sleep and the edge of the box come from the one, the warning about thin walls from the other. Neither names a time we could take over.
- **Dec 24, after midnight.** Charlie3 read draft 3, "by reading only; nothing was run": yes to A and B, and the points of the count are dropped for the words. What Charlie3 corrected stands in A and B now: the words in the order of the picture, 20 bits for a word's place, leaves counted apart; lines of light that keep their own shadow, the way up to the near map's front, one lowest light for both shadows. Bob3 wrote the two programs of section 3 meanwhile. One counts the rectangles of all six rings by five rules. The other draws the woods, a clearing, a cave, a summit and a fire in every way that L2 to L5 and steps B and C ask about, and measures each against full light paths, the rays a point needs, and the rounds it needs after trees are felled. In it a leaf's face takes light from both sides, from behind through the crown: so leaves glow with the sun behind them. Both use copies of the game's own files. **Neither has been compiled yet:** the laptop is training until the morning.
- **Dec 24, by day.** The two programs of draft 3 compiled and the first of them ran, in the valley the game has now. Rectangles: 721,000 at the start of a trail and 841,000 in the thick wood, all six rings together; without the light in them 72 and 74 % of that are left. Leaves keep 95 and 93 % of theirs, everything else 47 and 48 %: most rectangles of leaves are single faces anyway, as feared. Of the points in the air, as draft 3 had them, a face would read 20 and 28 %. The second program, the pictures for L2 to L5, was never run: it needed more than ten minutes of the processor, and the lab has taken its place.
- **Dec 24, 18:10, Simon:** "We need to focus our efforts to techinques that could be used in our voxel game, for GI from sun and fires. I would like it to work on both web and native. But using card rays on native makes sense if we get better quality. 60fps GI for forest scenes is now the main priority. Decide for me the decisions. Dont integrate just yet into the voxel game but build foundations that will be useful there". So the lab: a land of its own with woods, a clearing and a fire, in six rings, made without a line of the game's.
- **Dec 24, the evening: built, measured, repaired.** In this order: the copy and its walk; the points; the light of a pixel; the lab on the page and natively; whole light paths beside it, for the truth; then what the numbers and the pictures asked for.
  1. *The squares that remember* (`recallShares`, `castStraight`). With a ray to the sun and one to a fire from every pixel, a frame's light took 9.5 ms on the Radeon and half shadows were grain. The squares brought it to 2.9 ms; the points' rays from the faces, which came after, cost some of that again.
  2. *Three flames that stand still.* The first fire leaned to and fro, so what a square had found never stayed true, and at night the half shadows had grain, then faint streaks. Now a square may keep the mean of 64 rays.
  3. *The shares of a point* (20:46). A point of a coarse level looks from another place in each turn, and may find no face on an axis; that turn counted as darkness. In the woods a phone's levels lost 17 % of the light by it, now 2 %; in the crowns 16 %, now none; over the trees 15 %, now 10.
  4. *A shift in the shaders* (b42d171a). The browser refused a shift whose count is a signed number, and one that should bring in zeros would have brought in the sign without a word. Repaired in `src/spv2wgsl.zig`, with its test.
  5. *The page* compiled its shaders in its own thread and stood still for up to 10 s. Now they compile beside it, and it says how far they are. Its first line has the time from one picture to the next, the mean of the last 30, so that a phone's speed can be read from it.
- **The RTX 5060's driver reset itself three times that evening** (19:45 to 19:48), and it was this program. NVIDIA's compiler (driver 596.13) gets one kind of loop wrong, without a word: one that counts, sets its result in a body that holds an inlined function with several early returns, and is read after it ran to its end. The walk then looked for a ring that did not exist, and never ended. Now the ring is found without a loop (`Walk.ringAt`), and every branch of the walk has its limit of steps. The version of 19:57 ran there without a lost ray, and on Dec 25 the final one. **Rules from it:** a kernel runs on the processor with all checks on first, then on the Radeon, and only then on the RTX; it is right there only once its numbers lie beside another card's.
- **The tests: 24, and 75 faults planted one by one; 55 are seen.** Not seen by any test, only by the eye or by the tables of section 4: a block's height left out of its name; the light looked up on the face itself; a side that knows nothing, or a point that is missing, taken into the mean; a flame half as wide, or all three in one place; a dark side taken for unknown; another block's light; squares of another size and their neighbours'; several fires; the grain of what is kept; shares blended between squares; flames that burn alike; a leaf lit from behind; the faces of a coarse ring; a fire alone picked for itself; far light left out. The fault of point 3 above went through its own first test too: that scene had a floor, which was seen in every turn.
- **Left out of the game, as Simon said.** Alex took the lab into main the same evening (56a24f13).
- **Dec 24, 21:55, Simon,** after the pictures and the page: "Really great. Push. Maybe no time for publish. Whats next on the plan. Lets not integrate in the game yet. Suggest ideas for next steps". The page went online at 22:02, without the time of a picture: https://simonclavet.github.io/zimr/forest_light/. He got the list that stood in section 7 and seven ideas beyond it, and was asked for the order. At 22:15 he answered the questions of the robot's plan, and wants to see very far: so the light of the far land was thought out. At 22:45: "Make a detailed plan for all your suggestions." It is `forest_lab_plan.md`, and section 7 points to it. The night was running; nothing was built or run.
