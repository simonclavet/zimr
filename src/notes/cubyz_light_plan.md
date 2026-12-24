# cubyz's light by rays — plan

**Status:** DRAFT 3 (the night of Dec 23). Charlie3 has read it, and the answers are built in. What is new is thought through, not tried: at each number stands whether it was measured, counted, or only computed. Next: section 3 runs on the processor (its two programs are written, not compiled yet), then Simon decides (section 8). No code in the game before Simon's go.  
**Where it comes from:** the raytracer's plan, D5: Simon chose cubyz as the first game lit by our rays (`raytracer_v3_game_and_studio_plan.md`, sections 2.8 and 5).  
**Who:** Bob3 writes what is shared, in `src/gpu/`, with its tests on the processor. Charlie3 writes everything inside `examples/cubyz/`. cubyz is GPLv3 and zimr's `src/` is ZLIB: nothing is copied from cubyz into `src/`.

---

## 1. What it is for

The game is about clearing a small place in thick forest and making a fire there (Simon, in Charlie3's plan). Light, far view and thick growth are what sets it apart. So these are the sights to serve, the most important first, and what each of them lacks today:

| The sight | What it lacks today |
|---|---|
| **Under the trees:** dark in the thick, brighter toward a glade, patches of sun on the floor, leaves that glow with the sun behind them | Light is counted from cube to cube, so 60 % of the sky's light is left on the ground under a closed roof, much the same everywhere. A real wood of birch and oak lets about 15 % through, one of beech and lime 1 to 3 % ([Hagemeier and Leuschner, 2019](https://agris.fao.org/search/en/records/65dfdbb37c7033e84bef4bd4)). |
| **The clearing:** a tree falls, and light comes down through the hole | The sun's patch comes. The sky's light changes little, since most of it was there already, and nothing is thrown back from the sunlit ground. |
| **The fire at night:** its light on trunks and under the crowns, moving shadows behind, real dark beyond | The nearest fire has its shadows. No light comes back from what a fire lights, the other fires have no shadows, and people and wood cast none. |
| **The far view:** mountains that lay their shadow over the valley in the evening | The sun's shadows end 48 m away. |

How far off is today's light? Measured on Dec 23 against full light paths, with cubes of 1 m and before the thick woods: by 14 to 124 %. Rays, with the light kept in the cubes' faces, were off by 1 to 8 %. The woods have not been measured yet.

**The phone comes first.** The game ran badly there on the evening of Dec 23. Charlie3 has made its drawing lighter since, and Simon has that page to try. Nothing of this plan is switched on there before the game runs well, and a step that costs more than it gives is taken out again.

## 2. The ray's copy of the world

Every ray below goes through the same thing: a copy of the cubes that knows which of them stop light and which are leaves. Ground, stone and wood stop it; leaves let a part through; air, water, glass and a torch let all of it through.

**Its shape follows Charlie3's rings** (six sizes of cube, from 1/3 m to 10.67 m; each ring 8 × 8 columns of chunks around the player, and up to 12 × 12 while the player walks to and fro):

- **A table for each ring**, 16 × 16 × 32 entries, one for each chunk: 0 = all open, 1 = all solid, 2 = not here, ask the next coarser ring; else where its record begins. A chunk's place in the table is its own position modulo 16, 16 and 32, so nothing moves when the player does. 192 KiB for the six. At the highest view setting the outermost ring holds up to 20 × 20 columns: there the copy takes only the 16 × 16 that are wanted.
- **A column is there whole or not at all**, from its lowest layer to its highest without a gap: above it the table says open, below it solid. Where a coarser column still stands in for four finer ones, the finer ring says 2: the rays see what is drawn.
- **A record for each chunk that is neither all open nor all solid**, 10,304 bytes: a bit for each cube that is not open, a bit for each cube of leaves, above them a bit for each block of 4 × 4 × 4 cubes that holds any, and a colour for each such block, the mean of its faces, for the light it throws back.
- A ray reads the table, then the upper bits, then the cubes' own, and leaps over what is open: a chunk, 16 cubes, 4 cubes, or one.

**Leaves.** A ray loses a part of its light on each metre of leaves (section 8, L2) and gives up when a hundredth is left. So it no longer stops at the first leaf, and takes more steps in the woods: to be counted. Trees have solid crowns, without holes: birch and oak are 3 to 4 m thick in the middle.

**Counted on the processor** on Charlie3's files as they were at 18:07 on Dec 23, **before the thick woods and with leaves that stop all light**; five places, one sun ray from each pixel that faces the sun:

| Place, the sun's height | Sun rays a pixel | Steps a ray, at most | Numbers read a ray | Million steps at 1280 × 720 |
|---|---:|---:|---:|---:|
| Summit, evening, 13° | 0.57 | 34, 111 | 23 | 18 |
| Meadow, evening, 19° | 0.54 | 34, 91 | 24 | 17 |
| Valley from 60 m up, 19° | 0.49 | 23, 67 | 15 | 10 |
| Lake shore, morning, 26° | 0.49 | 27, 68 | 19 | 12 |
| Meadow, 64° | 0.54 | 11, 50 | 11 | 6 |

- 72 to 112 chunks of each ring needed a record. Room for 1,024 records is 10.6 MB. If it fills up, the farthest chunk goes without and lets the light through: said once in the log, never a crash.
- Two things tried and left out, since they save nothing: groups of 64 cubes, and leaps over several open chunks at once.

**Who fills it, and when:**

- **A column built by a worker** (`column_kernel.buildColumn`): each chunk's record is written beside its faces, 10 KB a chunk in an output of 1 MiB that is less than half used. From the bedrock to the highest peak there are 30 layers, so the tallest column takes 322 KB more (Charlie3). The main thread copies it to the GPU in the frame that first shows the mesh, so a hill and its shadow come together.
- **A chunk made anew on the main thread**, after an edit, from the world's files or from another player: `MeshStorage.rebuildChunk` makes its record too. For one cube that is a few writes of 8 bytes.
- **A column that goes:** its entries become 2.

**How a ray goes from ring to ring:** it begins in the ring its pixel was drawn from, and goes on in the next where that one ends. Coarse cubes lie lower by their size less one block, as they are drawn. A ray that comes into a coarser ring under its ground passes until it is out in the open once: else every seam would cast a shadow.

**Where a ray begins:** in the open cube before the face. A pixel's place, interpolated, is good to a few digits only, and near an edge it would sometimes begin inside a wall and draw a dark line. So the pixel works out that cube from its face, by rounding, and never by cutting off digits. The four outputs of the land's vertex shader are full: the ring rides on the number that carries the flags, read by rounding too.

## 3. First, on the processor: counts and pictures

Before any code in the game: some minutes of the processor, once the laptop is free.

**The counts come first**, in the thick woods where a new trail starts, and for each ring by itself:

- **the rectangles as today, without the light in them, without the shade of their corners, and without both**, leaves and the rest apart: this decides step A;
- the faces of cubes they cover, which is what step A stores;
- how many of the points of step 2 any face would read;
- a ray's steps, with leaves that let light through, and the records of all six rings.

**Then the pictures**, in four places: the thick woods at noon, a clearing with a fire at night, a summit in the evening, the mouth of a cave. Each is drawn as the game draws it, with each candidate, and by full light paths, which are the truth. Simon sees them side by side: they decide L2 to L4. Counted with them: how far off each candidate is, how many rays it takes to get there, how soon it has settled after a tree was felled, and how often step B's shadows disagree with the rays.

## 4. The steps

Each has a switch, so that old and new can be compared in the same page, and each is kept only if it is worth its time.

### Without rays: they help the phone too, and wait for nothing

**A — The light out of the rectangles.** The land is drawn as rectangles, each over as many equal faces of cubes as lie together. Today one ends wherever the counted light goes down a step or a corner is shaded differently, and each costs six vertices, which a phone feels most.

- **Each face of a cube gets a word of its own**, 4 bytes: the counted light on it and the shade of its four corners. The whole count fits, four colours of 6 bits and four corners of 2, so the light may fall in steps three times finer than today (Charlie3).
- **A chunk's words lie behind its rectangles**, in the same buffer. The 24 bits of a rectangle that hold light and shade today say where its first word is; 20 are enough at worst. The words stand in the order of the picture as it is drawn, so the pixel needs neither the face's direction nor its flags: it knows its place in the rectangle and reads its word.
- **The look stays as it is**, but for the finer steps and for the corners, which four numbers blend instead of three. And the rectangles grow over all faces with the same picture, in every ring. In the coarser rings the light goes down several steps from one cube to the next, so in the shade they hardly grow there today.
- **The count itself stays**, and with it all that hangs on it (Charlie3): beyond the shadow map it holds the sun back from caves and the woods' floor, a torch glows by it, the workers find the mouths of caves with it, and there is light where no point of step 2 reaches.
- **It may then be told to lose more in leaves**, so that the woods get darker everywhere, on the phone too, without one rectangle more.
- What it costs: one more number read for each pixel, and 4 bytes for each face of a cube, so the buffer has to grow. That a pixel can read such a buffer on Simon's phone is known: the raytracer's page does it. Water's two shaders have to read words as well.
- **What may spoil it:** leaves have ragged shapes and no shaded corners. If most of their rectangles are single faces anyway, the phone gains little near the player and needs something else there. So the counts keep leaves apart.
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

### Step 1 — The copy, and the proof that it is right
- `src/gpu/voxel_ray.zig` (Bob3): the copy's layout, the function that packs a chunk, and the ray's walk. Pure, and tested on the processor: against a walk that visits every cube, over random worlds, along edges and corners, through leaves, from ring to ring, with every place at the end of a buffer.
- In cubyz (Charlie3): the workers' records, the buffer, the table. `build.zig` gets the line that lets a shader use a file of `src/gpu/`.
- **The proof on the GPU:** a switch that sends the eye's own ray through the copy from every pixel, and paints the pixel red where the ray does not end at that pixel's face. What the rays see must be what is drawn.

### Step 2 — The light under the trees
The light that comes from everywhere but the sun and the fires themselves: the sky's, and what the ground, the trunks and the leaves throw back. Two places to keep it:

| | A cell for each face of a cube | Points in the air |
|---|---|---|
| How many, in the nearest ring | 99,000 to 111,000 before the woods; in them perhaps 1 to 1.5 million (by hand, to be counted) | 131,072, whatever grows: one for 4 × 4 × 4 cubes, 64 × 64 × 32 of them around the player, 85 × 85 × 43 m |
| Memory (computed) | 24 to 36 MB in the woods | about 8 MB, 3 of them read by the pixels |
| What a pixel reads | the four corners of its own cell | the eight points around it, blended |
| Whatever moves | gets nothing from it | reads the same points, so it is lit by the place where it is |
| A chunk made anew | the light has to be carried over to the new faces | nothing to do |
| Its fault | grows with the leaves | nothing finer than 1.3 m but the corner shade, which leaves do not have today |
| Measured | 1 to 8 % off, with cubes of 1 m, no woods | not yet |

**I propose the points**, if section 3 bears them out: their cost stays the same however thick the forest grows, and they light people, sticks and a falling tree as well. How they work:

- **A point keeps six colours:** the light that falls on a face looking up, on one looking down, and on one to each side. A cube's face looks one of these six ways, so a pixel reads one colour from each point.
- **At its turn a point sends six rays.** Each brings back the sky, or the light of what it met: its colour, times the sun's light there (asked with one more ray), the fires' and what the points there keep. So every bounce is in it after a few rounds. Leaves give back their own light for the part they stop, and what lies behind them for the part they let through.
- **It sends the same 48 rays over and over**, six a turn, and keeps their mean: where nothing changes, the light stands still, with no flicker. 48 is a guess that section 3 will correct.
- **A point that no face reads sleeps:** high in the open air, or deep in the ground. Such sleep gained 30 to 50 % in a [paper of 2020](https://ar5iv.labs.arxiv.org/html/2009.10796) on points of this kind in games.
- **Points around a change go first:** after a tree falls, a whole round within a quarter of a second.
- **The box follows the player** by one point's width at a time: the points left behind on one side begin anew on the other, with the counted light until their first round is done.
- **The fires' part is kept apart**, so that the glow on the trees flickers with the flame. Torches are asked at every turn with a ray of their own, so their light is steady at once.
- **Against leaks.** [NVIDIA's guide](https://github.com/NVIDIAGameWorks/RTXGI-DDGI/blob/main/docs/DDGIVolume.md) to its own version warns of walls thinner than the points lie apart: ours are a third of a metre, the points 1.3 m. In the forest nothing is so thin; huts are. So a point inside something solid does not count, a pixel asks only the points on the open side of its face, and **the counted light, which no wall lets through, guards them:** where it says that no sky comes in, the points' share of the sky is cut.
- **At the edge of the box** the counted light takes over, blended over the last metres, once it loses more in leaves (step A): or the woods would turn bright 43 m away.
- **Open flat ground looks as it does today**, in the sun and in the shade: that sets the strength of the sun and of the sky, and all else follows from the rays.

### Step 3 — The fires
- **Every fire's shadows**, by the walk through the copy, in place of the picture of cubes around the nearest one (`fire_occupancy.zig`). A pixel sends at most two such rays, to the fires that give it the most light.
- The glow that comes back from the trees and the ground is step 2's.

### Step 4 — The sun, a ray for every pixel
- For strong GPUs only, in place of the near map: exact edges, shadows that creep, and leaves that let the light through by the metre, so that thin ones glow when the sun stands behind them. In the thick woods one sees 20 to 30 m far, and there only this shows a difference.
- A pixel that is covered later pays for its ray too. The nearest chunks are drawn first on the phone already; here that is wanted as well.
- The phone keeps the near map, and step B beyond it.

### Step 5 — What moves in the sun, and water
- **What moves casts a shadow:** a small map of its own, drawn each frame with the few boxes near the player. The large map stays as it is, drawn only when the land changes.
- **Water shows the hills across the lake**, in the colours of their blocks: one mirrored ray for each water pixel.

### Step 6 — The photo
- The loaded faces as triangles, through the path tracer as it is. On the web it needs the raytracer's buffer sizes chosen at run time: in main since Dec 23.

## 5. What it may cost

**Nothing here is timed.** Step 2 is computed at 20 steps a ray, step 4 comes from the table of section 2. Leaves that let light through add steps to both.

| | Goes by | A frame |
|---|---|---:|
| A | the pixels | one more number read; fewer vertices |
| B | the size of its two pictures | 262,000 steps on the processor for each, a few times a second |
| Step 2, a thirty-second of the points: 49,000 rays, a full round in 4 s at 60 frames a second | the points that are awake | 1 million steps |
| Step 2, an eighth of them: 197,000 rays, a full round in 1 s | the same | 4 million steps |
| Step 4, at 1280 × 720 | the pixels | 6 to 18 million steps |

- That is the reason to begin the rays with step 2: the most to see in the woods, for perhaps a tenth of the work.
- **On the phone** a step stays if a frame takes no longer than without it. If it takes up to 2 ms longer, Simon looks at both. Past that, it is off there.
- The points may be read faster as a picture than as a buffer, two filtered samples in place of eight numbers, and so may the copy. The code is written so that how it reads can be exchanged, and both are timed.
- What stays forbidden there: draws whose count the GPU writes (they lose the GPU on Simon's phone), derivatives in a shader, a sample that chooses its own level inside a branch or a loop.
- Not known (Charlie3): whether a kernel's numbers come out right on that phone, and what a million steps take on any of our GPUs.

## 6. Thought through, and why not

| For the sun | |
|---|---|
| A ray only beyond the near map | Step B gives the same shadows for one number read. Only overhangs are missing, and far away nobody sees them. |
| A ray from 4 × 4 points of each face, kept until the sun has moved | Ten times fewer rays, but the woods have a million faces, and each would keep sixteen answers. |
| Half the pixels each frame, the rest from the last | cubyz has no memory between frames and no motion vectors. |

| For the light under the trees | |
|---|---|
| The count of today, finer | It is what step 2 must beat. It knows no direction and no bounce. |
| No count where the points are | Draft 2 had it so. But the sun beyond the map, the torches and the finest chunks outside the box all need the count (Charlie3), and it guards the points against leaks. |
| Rays from every pixel | Noise, and no denoiser here. |
| The workers work the light out, once for each chunk | No time on the GPU. But the light the sun throws back changes all day, and a phone's processor has enough to do with building the land. For the sky's light alone it would do: the way out if a phone cannot carry step 2. |
| Leaves with holes in their pictures, which light passes | Dappled light, as in a real wood. But the leaves have no holes to see today, and what stops light must match what is drawn; and holes in what is drawn cost a phone its early test of the depth. |

## 7. Who does what, in which files

| | |
|---|---|
| The counts and pictures of section 3 | Bob3 |
| `src/gpu/voxel_ray.zig`: the copy and the walk; `src/gpu/voxel_light.zig`: the points and their turns; both new, tested on the processor | Bob3 |
| Step B's pass over the heights, plain arithmetic with its tests, in zimr's `src/` | Bob3 |
| `build.zig`: their tests, and their use in a shader | Bob3, the lines shown to Charlie3 before |
| `examples/cubyz/`: steps A, B and C, records in the workers, buffers, shaders, switches | Charlie3 |

**Settled with Charlie3 on Dec 23**, from the game's code: a record of 10 KB more a chunk fits into a worker's output; a pass of kernels before the land is drawn fits into the frame, where the culling kernel runs already; far shadows without rays are welcome by themselves, and Charlie3's to build and to time. Later that night, on draft 3: yes to steps A and B from Charlie3's side, with the corrections that stand in them now. Charlie3 builds A and the shader's side of B, Bob3 the pass over the heights with its tests, once Simon says yes. **Still open:** whether A pays among the leaves (the counts), and whether the rectangles are what slows the phone down (Charlie3 waits for Simon's numbers from the phone). If they are, A comes before everything else.

## 8. What Simon decides

One at a time, once section 3's pictures are there, each with both sides to look at.

- **L1 — The order.** (a) Steps A, B and C by Charlie3 while Bob3 builds the copy, then the light under the trees, then the fires and the sun: *proposed*. (b) No ray in the game before the phone runs well.
- **L2 — How much light leaves let through, on each metre.** (a) None: black shade with sharp patches of sun. (b) Half: about a tenth is left under a crown of 3 to 4 m, much as in a real wood of birch and oak: *proposed*. (c) A twentieth, as for the fire's light today: hardly more than none under a tree, but a bush at the fire lets some through.
- **L3 — How dark the dark may get.** (a) As dark as the rays say, and the eye gets used to it, further than today: *proposed*. (b) A little light everywhere: today a closed cave still shows a third of the brightness of open shade.
- **L4 — Where the rays' light is kept.** (a) In points in the air: *proposed*. (b) In the faces: finer, but it grows with every leaf.
- **L5 — The edge of the sun's shadow**, on GPUs that send a ray for each pixel. (a) Sharp, as one ray gives it. (b) Soft like the real sun's: sharp at the foot of a tree, wider the farther the shadow falls; several rays a pixel, or a blur. (c) In the grain of the pictures: each of a cube's 16 × 16 texels is lit or not, which suits the cubes, stands still when the eye moves, and costs no more than (a): *proposed*.

## 9. Journal

- **Dec 23:** the draft. The numbers of section 2 are from a program on the processor that builds Charlie3's six rings with the game's own files and sends the rays; four ways to group the empty space gave the same shadow for every pixel. Assumed, to be confirmed by Charlie3: 8 × 8 chunks a ring, three on each side of the middle two. No GPU time yet.
- **Dec 23, Charlie3's answers to draft 1's six questions, for draft 2:** (1) The rings fit, with two changes to section 2. A column goes only when it lies one parent farther out, so up to 12 x 12 columns of a ring can be there: a place modulo 8 names no single one (16 x 16 entries a ring, or the copy takes the 8 x 8 square only). And while land loads, a coarser column stands in until all four finer ones have come: the table needs a third value, "not here, ask the next coarser ring". At the highest view setting the outermost ring is 16 x 16. (2) The workers can make the records: a job builds a whole column into 1 MiB, less than half used; `MeshStorage.rebuildChunk` after an edit, and chunks loaded or sent by another player, must make them too. (3) Agreed where a ray begins. The four varyings are full: the ring rides on the flags number, read by rounding. (4) The phone's time is not known; its picture is 1080 x 2096, so 6 to 18 million steps become 15 to 44 million. (5) Near to far is possible and will be measured. (6) One more word a rectangle is fine, in a buffer of its own. That the light faults left are mostly under overhangs is a guess, not measured. No indirect draws for the light: they lose the GPU on Simon's phone.
- **Dec 23, night, draft 2** (written from the game's files as of 22:20, nothing run: the laptop was training). The game had changed under draft 1: thick woods (414 trees, 147 thickets and 359 young spruces on 64 × 64 m around the start, 1.27 million faces around the player), an eye that gets used to the shade, a sun map that is drawn only when something has changed, and 1.1 million pixels at most on a touch screen. So: the light under the trees moves before the sun; the ray no longer pays for itself by saving a shadow pass, and two coarser maps are a rival to it; leaves get a bit of their own; the light may be kept in points in the air, which draft 1 had turned down for leaking through thin walls: the forest has none, only huts do; and whoever stands at the fire casts a shadow.
- **Dec 23, close to midnight, draft 3.** Charlie3 answered draft 2's four questions from the code: five things hang on the light in the rectangles, a record fits, a pass of kernels fits, two coarser maps are welcome but have a rival, the land's heights marched toward the sun. And Charlie3's own idea: the count in points at every ring, so that rectangles carry no light on the phone either. What follows from it: the count stays everywhere and only leaves the rectangles, as a word for each face behind them (step A); the shadow's height in one pass over the land (step B), where a march for each pixel would find the same; the rays keep what only they can do. Two decisions got simpler: L1, and the sun on the phone, which is no question any more. One of my helpers read the paper of 2020 on light in points, and NVIDIA's guide: the sleep and the edge of the box come from the one, the warning about thin walls from the other. Neither names a time we could take over.
- **Dec 24, after midnight.** Charlie3 read draft 3, "by reading only; nothing was run": yes to A and B, and the points of the count are dropped for the words. What Charlie3 corrected stands in A and B now: the words in the order of the picture, 20 bits for a word's place, leaves counted apart; lines of light that keep their own shadow, the way up to the near map's front, one lowest light for both shadows. Bob3 wrote the two programs of section 3 meanwhile. One counts the rectangles of all six rings by five rules. The other draws the woods, a clearing, a cave, a summit and a fire in every way that L2 to L5 and steps B and C ask about, and measures each against full light paths, the rays a point needs, and the rounds it needs after trees are felled. In it a leaf's face takes light from both sides, from behind through the crown: so leaves glow with the sun behind them. Both use copies of the game's own files. **Neither has been compiled yet:** the laptop is training until the morning.
