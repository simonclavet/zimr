# cubyz's light by rays — plan

**Status:** DRAFT 1 (Dec 23, evening). For Charlie3 to read first, then for Simon to decide (section 7). No code before his go.  
**Where it comes from:** the raytracer's plan, D5: Simon chose cubyz as the first game lit by our rays (`raytracer_v3_game_and_studio_plan.md`, sections 2.8 and 5).  
**Who:** Bob3 writes what is shared, in `src/gpu/`, with its tests on the processor. Charlie3 writes everything inside `examples/cubyz/`. cubyz is GPLv3 and zimr's `src/` is ZLIB: nothing is copied from cubyz into `src/`.

---

## 1. What it is for

Today the sun's shadows end 48 m away, torches and daylight are counted cube by cube, a closed cave is never dark, water mirrors the fog's colour, and creatures neither cast a shadow nor stand in one. Measured on Dec 23 against full light paths, today's light is off by 14 to 124 %, rays with the light kept in the cubes' faces by 1 to 8 %.

It must not cost what the game has: it stays playable on Simon's phone, and a step that costs more than it gives is taken out again.

## 2. The ray's copy of the world

Every step below sends rays through the same thing: a copy of the cubes that knows only which of them stop light. A cube of ground, wood or leaves does; air, water, glass and a torch do not.

**Its shape follows Charlie3's rings** (six sizes of cube, from 1/3 m to 10.67 m; each ring 8 × 8 chunks around the player, moving by two chunks):

- **A table for each ring**, 8 × 8 × 32 entries, one for each chunk: 0 = nothing in it stops light, 1 = everything does, else where its record begins. A chunk's place in the table is its own position modulo 8, 8 and 32, so nothing moves when the player does.
- **A record for each chunk that holds both**, 4,160 bytes: a bit for each cube, 4 × 4 × 4 of them in two whole numbers, and above them a bit for each such block of 64, again 64 of them in two numbers.
- A ray reads the table, then the upper bits, then the cubes' own, and leaps over what is empty: a chunk, 16 cubes, 4 cubes, or one.

**Counted on the processor** on Charlie3's own files as they were at 18:07 on Dec 23 (his new trees included), five places, one sun ray from each pixel that faces the sun:

| Place, the sun's height | Sun rays a pixel | Steps a ray, at most | Numbers read a ray | Million steps at 1280 × 720 | The copy |
|---|---:|---:|---:|---:|---:|
| Summit, evening, 13° | 0.57 | 34, 111 | 23 | 18 | 2.0 MB |
| Meadow, evening, 19° | 0.54 | 34, 91 | 24 | 17 | 1.9 MB |
| Valley from 60 m up, 19° | 0.49 | 23, 67 | 15 | 10 | 2.0 MB |
| Lake shore, morning, 26° | 0.49 | 27, 68 | 19 | 12 | 1.9 MB |
| Meadow, 64° | 0.54 | 11, 50 | 11 | 6 | 1.9 MB |

- That is a third of what the raytracer's plan expected of the smaller cubes (57 to 64 million outdoors): the coarser rings shorten the far part of the way, and blocks of 4 take 40 % fewer steps than its groups of 8.
- Two things tried and left out, since they save nothing: groups of 64 cubes, and leaps over several empty chunks at once.
- 72 to 112 chunks of each ring need a record. Room for 1,024 records is 4.1 MB, for steeper country; the shadow map takes 12. If it fills up, the farthest chunk goes without and lets the light through: said once in the log, never a crash.

**Who fills it, and when:**

- **A new chunk:** the worker that lights and meshes it makes its record too, from its cubes alone. The main thread copies it to the GPU in the frame that first shows the mesh, so a hill and its shadow come together.
- **A cube dug or placed:** at most two writes of 8 bytes, in the same frame as the new mesh.
- **A ring that moves:** the entries of the columns that left become 0, then their new chunks land. 16 columns of 1/3 m cubes are about 100 KB.

**How a ray goes from ring to ring:** it begins in the ring its pixel was drawn from, and goes on in the next where that one ends. Coarse cubes lie lower by their size less one block, as they are drawn. A ray that comes into a coarser ring under its ground passes until it is out in the open once: else every seam would cast a shadow.

**Where a ray begins:** in the open cube before the face. A pixel's place, interpolated, is good to a few digits only, and near an edge it would sometimes begin inside a wall and draw a dark line. So the pixel works out that cube from its face, by rounding, and never by cutting off digits.

## 3. The steps

Each one is kept only if it is worth its time, and each has a switch, so that old and new can be compared in the same page.

### Step 1 — The sun's and the moon's ray, in place of the shadow map
- `src/gpu/voxel_ray.zig` (Bob3): the copy's layout, the function that packs a chunk, and the ray's walk. Pure, and tested on the processor: against a walk that visits every cube, over random worlds, along edges and corners, from ring to ring, with every place at the end of a buffer.
- In cubyz (Charlie3): the buffer, the workers' records, the pixel's ray, the switch. `build.zig` gets the line that lets a shader use a file of `src/gpu/`.
- It saves the shadow pass, which today draws every chunk near the light a second time, every frame.
- **To see before it is kept:** the time of a frame with the map and with rays, on the RTX, the Radeon and Simon's phone.
- **Watch the order of drawing:** the opaque chunks are drawn in the order of their slots, so a pixel that is covered later pays for its ray too. Near to far would settle it, or a first pass that only writes the depth.

### Step 2 — Every campfire's ray
- The same walk, from the pixel to each fire in reach, in place of the box of cubes painted around the nearest one (`fire_occupancy.zig`). All fires then cast shadows, not one. Leaves can still let a part through: the walk says how much of the way lay inside them, once it is told which cubes are leaves (one more bit a cube, in the nearest ring).
- A pixel sends at most two such rays, to the fires that give it the most light.

### Step 3 — The light kept in the faces
- **A cell for each face of a cube in the nearest ring:** 99,000 to 111,000 at the five places. It keeps the light that comes from everywhere but the sun and the fires: the sky's, what bounces from other faces, and the torches'.
- **How a cell learns its light:** each frame a share of the cells, an eighth, send one ray each way. It brings back the sky, or the light of the face it meets, which holds the bounces before it. A torch in reach gets a ray of its own, so its light is steady at once.
- **How a pixel finds it, with no search:** a chunk's faces are numbered when it is meshed, and each rectangle carries the number of its first face: one word more. A cell holds the light at its four corners, already blended with the faces around it, and the pixel blends the four. So there is no seam between two rectangles and no leak through a wall.
- **A chunk made again keeps its light:** the processor holds the old record and the new one, and tells the GPU which old cell each new one follows.
- The light leaves the rectangles, so faces that differ only in light can be drawn as one: fewer of them.
- Memory: 2.4 MB for the ring. Past it the light is the sky's, with the sun's ray, as measured.
- It takes the place of the count of light in steps, and of the caves' fixed light. Dark places then get truly dark: section 7, L2.
- **To find out first, on the processor:** how long the light takes to settle at 1/3 m, when a torch is set down and when a wall is opened to daylight. With cubes of 1 m a torch in a hut was 11 % off after 16 rays a cell and 4 % after 60.

### Step 4 — Water, and what moves
- One ray a water pixel, mirrored: it shows the hills across the lake in their colour. For that each face's block type is kept in all six rings, a byte each: 0.6 MB.
- Creatures and people cast a shadow: they are few, so either a small shadow map of them alone, or their boxes in `z.BVTree`. They stand in shadow by a ray from their middle.

### Step 5 — The photo
- The loaded faces as triangles, through the path tracer as it is. On the web it needs the raytracer's buffer sizes chosen at run time (built on Dec 23, in main after the night's run).

## 4. What a pixel may cost on the phone

Not known yet, and nothing else decides more. The first measure is step 1's.

- The rays' cost goes by the pixels: 17 million steps at 1280 × 720 is 19 steps a pixel, about 13 numbers of 8 bytes read.
- **The rule proposed:** on the phone, step 1 stays if a frame takes no longer than it does with the shadow map; if it takes up to 2 ms longer, Simon looks at both; past that, the phone gets L3's way out.
- The copy may be read faster as a texture than as a buffer on that phone. The walk is written so that how it reads can be exchanged, and both are timed.
- What stays forbidden there: draws whose count the GPU writes, derivatives in a shader, a sample that picks its own level inside a branch or a loop.

## 5. Tried in thought, and why not

| For the sun | |
|---|---|
| Shadow maps in 3 or 4 sizes | Shadows reach far with the way of today. But the world is drawn 3 or 4 times more each frame, edges near the player keep steps of several centimetres, and it does nothing for fires, faces, water. It is what remains if rays fail. |
| A ray from 4 × 4 points of each face, kept until the sun has moved | Ten times fewer rays, whatever the picture's size; edges no finer than 8 cm, blended. Needs step 3's numbers of faces. The way out for a phone: L3. |
| Half the pixels each frame, the rest from the last | cubyz has no memory between frames and no motion vectors. |

| For the bounced light | |
|---|---|
| The count of today, finer | Charlie3 makes it now, and it is what step 3 must beat. It knows no direction and no bounce: 14 to 124 % off. |
| Points in the air, every metre or so | One number for both sides of a wall of 1/3 m: it leaks. |
| Rays from every pixel | Noise, and no denoiser here. |

## 6. Who does what, in which files

| | |
|---|---|
| `src/gpu/voxel_ray.zig`, new | Bob3 |
| `build.zig`: its tests, and its use in a shader | Bob3, the line shown to Charlie3 before |
| `examples/cubyz/`: records in the workers, the buffer, the shaders, the switch, the faces' numbers | Charlie3 |
| The measures on the processor, the pictures of both sides | Bob3 |

The order: Charlie3's smaller cubes first, whole; then step 1.

## 7. What Simon decides

One at a time, each with pictures of both sides where it is about the look.

- **L1 — The edge of the sun's shadow.** (a) Sharp, as one ray gives it, at any distance. (b) Soft like the real sun's: sharp at the foot of a tree, wider the farther the shadow falls; several rays a pixel, or a blur. (c) In the grain of the textures: each of a cube's 16 × 16 texels is lit or not.
- **L2 — Dark places.** (a) As dark as they are, and the eye adapts within a second or two. (b) A little light everywhere, as today. By day a hut without a torch gets four times less light than today.
- **L3 — If the phone cannot send a ray a pixel.** (a) The sun's light kept in the faces, 4 × 4 points each. (b) The shadow map near the player as today, nothing far.
- **L4 — A cell of light for each face, or one for 3 × 3 faces.** To be asked with step 3's measure of how fast each settles.

## 8. Journal

- **Dec 23:** the draft. The numbers of section 2 are from a program on the processor that builds Charlie3's six rings with his files and sends the rays; four ways to group the empty space gave the same shadow for every pixel. Assumed, to be confirmed by Charlie3: 8 × 8 chunks a ring, three on each side of the middle two. No GPU time yet.
