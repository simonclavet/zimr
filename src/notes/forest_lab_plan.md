# From a light to an evening: the forest's lab — plan

**Status:** BEGUN, Dec 25, 10:08, on Simon's go: "start with trees. Coordinate with frank and alex to land changes inside oft". In work: step 1, and with it the way into the game (section 15), which moved forward. A second reader laid draft 2 beside the code; draft 3 took in the game's new day and mountain, this morning's measurements, and what Frank's plan for the raytracer teaches (section 20).  
**Asked for** (Simon, Dec 24, 22:45, after he got a list of next steps and ideas): "Make a detailed plan for all your suggestions."  
**What it goes on from:** `cubyz_light_plan.md`, version 4, decided and built: light from the sun, the sky and fires that bounces, on the web and natively ([the page](https://simonclavet.github.io/zimr/forest_light/)). This file takes the place of its section 7.  
**Where:** in the lab, `examples/forest_light`, and in `src/forest_light*` and `src/gpu/`. What a step brings the game goes into the game too (in a repository of its own since Dec 27, 2026), behind a switch: section 15.  
**Who:** Bob3.

**Words.** *The copy*: the cubes as the rays see them. *A point*: a place in the air that keeps the light that bounces. *A square*: a sixteenth of a cube's side, 2 cm wide, that keeps which share of the sun and of a fire arrives there. *The truth*: whole light paths, a few hundred for each pixel, the picture all others are laid beside. *The Radeon* is the small graphics card in the laptop's processor, *the RTX* the large one.

**Numbers.** *Measured* is measured. *Computed* comes from a formula or a count, checked by a small program. *Reckoned* is an estimate from the ray speeds measured on Dec 24, and may be off by half. Pictures are 1280 × 720.

---

## 1. All of it in one table

Steps 1 to 5 are one evening, as the game could have it one day: one cuts a place free, the sun goes down behind the mountain, one lights a fire, somebody sits at it, one takes a torch and walks off. The others make it richer.

| Step | What one sees | Radeon, reckoned | Work |
|---|---|---:|---:|
| 0. The check that is still owed | the light on a quiet page and on Simon's phone (the RTX is done) | | ½ h |
| **1. Trees one can cut** | a tree falls, and light comes in | 0.6 ms while it falls | 3½ h |
| **2. The day that passes** | the sun sinks behind a mountain 2 km away | 0.3 to 1.0 ms | 3½ h |
| **3. A real fire** | flames, embers, sparks; the grass beside it amber, where it is lemon today | 0.5 ms from 2 m away | 2 h |
| **4. A figure at the fire** | somebody sits there, lit by it, a shadow dancing behind | 0.7 to 1.1 ms | 1½ h |
| **5. A torch in the hand** | trunks and their shadows glide past; one can throw it | 1.2 to 2.0 ms | 2½ h |
| 6. Moon and stars | a night one can walk in | 0.1 ms | 1 h |
| 7. Mist with sunbeams, and smoke | the morning in the woods | 0.8 to 1.1 ms | 2 h |
| 8. The lake as a mirror | the far shore, the mountain and the fire in the water | 0.8 to 1.5 ms for half the picture | 2 h |
| 9. Light decides what grows | a year after the cut the clearing is green | 0.1 ms | 1½ h |
| 10. Finer light | darker corners, softer feet of trunks | 0.3 ms | 1 h |
| 11. Loose ends, and the photo | no teeth at shadow edges; a picture to keep | 0.2 ms | 2½ h |
| **12. The way into oft** | the game's own woods in this light | 2.0 ms | 4 h, begun with step 1 (section 15) |

- **Work** is mine, by the measure of Dec 24: the whole lab, 6,300 lines with its tests, its measurements and its repairs, took three and a half hours. So the evening is about 13½ hours, all but step 12 about 24. The laptop is shared by day and training by night: the evening is one long day or two, all of it three.
- **With everything in one picture** the Radeon would need some 12 of its 16.6 ms (section 15). The RTX casts rays about twice as fast.
- **The order** follows what needs what:
  - step 1 makes the light forget only where something has changed. A game that cuts and digs all day needs that more than anything else here. It also puts points of light into the open air, for all that moves: the falling tree, the figure, the thrown torch, the mist and the smoke;
  - step 2 gives sun, sky and fire their true proportions, and an eye that gets used to the dark. Without them a fire cannot take over from the evening.
- **If one thing should come first after all:** the fire, step 3, waits for nothing.

## 2. What holds for every step

- **One source** for the page, native Vulkan and the processor. What a phone gets is said in each step.
- **Every new thing has a key**, so that both sides can be laid beside each other, and beside the truth.
- **One set of kernels, eight buffers.** WebGPU promises no more than eight to a kernel, and the lab has exactly eight. New things go behind the ones there are:

| Buffer | Today | New behind it |
|---|---|---|
| `fires`, to be called `around` | 16 fires | what moves, what has just changed, the sky's picture, the flames: less than half a MB |
| `points` | 5 levels, 42 MB | 5 more levels (42 MB), points in the open air (3 MB), the mist (11 MB), one finer level (8 MB): 106 MB of the 134 that WebGPU promises for one buffer |
| `hits` | 10 words a pixel | nothing; the same words are used in another way (steps 1, 2 and 5) |

- **The files.** The arithmetic of each step goes into a small file of its own, with functions that any shader can call, as `forest_light_points.zig` does it. `forest_light_kernels.zig` only gets the kernels themselves.
- **A new kernel** runs on the processor first, with every check on, then on the Radeon, and last on the RTX, where its numbers must lie beside the Radeon's. On Dec 24 NVIDIA's compiler got a loop wrong without a word, and the driver reset itself three times.
- **A test counts only if it fails on a fault planted for it.** Each step names its faults.
- **A page on a phone must not:** let the graphics card write how many things are drawn, use derivatives, or let a sample choose its own level inside a branch. The mirrored ray, the stars and the flames are planned without any of that.
- **A step ends** with its pictures sent to Simon, its times in the table of the light plan, and a word on the board. It is committed and pushed on Simon's word, and on his word the page goes online, so that he can walk in it on his phone.

---

## 3. Step 0 — The check that is still owed

This was agreed before; it needs no new go, only the end of the night (Dec 25, 09:00, Alex's word).

- **The final version on the RTX: done**, Dec 25, 09:52, first sixty frames, then the whole round, with the screen on (in the dark the card gets 24 W, and every time is far too long). It casts the same rays as the Radeon, but for 7 in 90,000 at most, and draws the same ten pictures: at most 133 of 755,200 pixels are more than 2 steps of 255 apart. A frame's light takes 1.6 to 1.8 ms standing and 1.7 to 2.5 ms walking.
- **The page with nothing beside it.** The browser chooses the card, and so far it was the Radeon.
- **The card's own time on the page.** The browser's clock hangs only on the passes that draw (`src/bridge.zig`). And each kernel is sent to the card by itself today, with an encoder of its own, and with each of those the clock would begin anew. So first all kernels of a frame go into one encoder, a pass each, as `compute_host.zig` can do it already; then their passes get the clock's lines. Chrome tells the time in steps of 0.1 ms ([Chrome](https://developer.chrome.com/blog/new-in-webgpu-121)). Simon's phone has such a clock for a page's kernels: a page of Frank's read it on Dec 25, for the raytracer's rays (Galaxy S23 FE, Chrome 159). So the phone itself can say what each kernel of the forest takes there.
- **Simon's phone:** the page that is online does not say its time yet, the next one does, in its first line. Until then "10 to 25 ms" is a guess.
- **Small things owed:** the documents' checks over both plans, the list in `files.md`, and the first line of the shaders' list (`tests/fixtures/wgsl_corpus.txt`), which still names the translator as it was before the repair of Dec 24 (Eliot).

---

## 4. Step 1 — Trees one can cut

**One sees:** look at a tree up to 10 m away, press a key or tap it briefly. It leans, slowly at first, and falls: a tree 15 m high for 3.8 s (computed, as a rod that turns around its foot). Its shadow swings over the ground. Its leaves are gone within a second, its trunk stays as a log. Where it stood, the sun falls in and the sky's light comes down.

**How it works**

1. *Which tree.* The look walks from cube to cube on the processor (`Land.kindAt`), some 50 at most. Then the forest says whose cube it hit. For that, what `putTree` decides for one cube becomes a function of its own, and planting and asking both use it.
2. *The forest remembers.* Today it is a function of a seed. It gets a list of felled trees and of logs that lie. A chunk stays a function of its place, the seed and that list: it can be made at any time, in any order.
3. *The land changes in one frame.* The chunks that the tree and its log touch, 6 in the mean and 14 at most (computed), are made anew two at a time, kept aside, and set together. So nobody ever sees half a tree.
4. *The light forgets only where it must* — the foundation of this step. Until Dec 25 every change made all squares restless for a second and all points for four (`Past.disturb`), and all of them trusted their older rays less. For one tree nobody minds. In a game that cuts and digs all day the light would never rest. **For the points it is built:**
   - The program says what has changed: a box from here to there (`Past.changed`), for a tree the box around its cubes. It stands in a list for 8 frames; in that time each point is asked once. Sixteen fit; more join the last one's box.
   - **How many of its turns a point may still count on** is one number. None, if the box stands between it and the sun or a fire, or did: its light comes another way now. Else 0.2, divided by the share of its view that the box fills: a tree 15 m high matters so up to 60 m away, a single cube up to 3 m. A point with fewer than 32 turns does not rest.
   - **A point within a spacing and a half of the box** is emptied, if the box is at least half a spacing thick: it knew faces that are gone, and nothing would ever correct them.
   - A fire that is lit, put out or moved is a change without a width (`FireWatch`): 0.2, divided by the share of the point's light that it makes. Measured on Dec 25 in the raytracer's world of 36 rooms and 200 torches: when one torch goes out, this answers as well as telling everyone, with a quarter of the rays, and five places in six keep what they know.
   - **No frame does more than its share.** When more points have something to do than `Params.points_a_frame`, they take turns by chance, and only the ones that know nothing yet go first.
   - `disturb` stays for what changes everything at once: a jump of the sun, a new land.
   - *Still to do, for the lab's own shadows:* **a square** asks in the first of these frames whether the box stood between it and the sun, or between it and a flame. If so, its means begin anew with its next ray; until then, one frame, it shows what it knew. A bit that lies free says so: thus only the pixel that leads a square casts its ray, and there is no burst of rays. The game needs none of it: its sun and its nearest fire have shadow maps.
5. *Points in the open air.* What falls has no light yet: today a point knows light only on the faces beside it, so in the middle of the clearing, a metre up, nobody knows anything. New are three small grids around the eye, 32 × 32 × 16 points each: one every 1.3 m, one every 5.3 m and one every 21 m, so 21, 85 and 340 m around. They cast their rays all around from where they are and keep the light for the same six ways. A side that looks askew takes three of the six, each by how much it looks that way.
6. *The fall.* The eye sees the tree's own cubes: a box as large as two chunks, packed as in the copy, with a place and a turn of their own. The ray is turned into the tree's frame and takes a short walk there; only `castEye` does so, and marks the pixel. The squares leave marked pixels alone. A kernel of its own lights them, `lightMoving`: one ray to the sun, dimmed by the way through the tree's own crown, and the light of the points in the open air. For everything else in the light the tree is two capsules: the trunk, and the crown, which lets through what its leaves let through in the mean.
7. *How much of a light a capsule hides*, needed here, for the figure and for the torch. Seen from a place, the light is a disc and the limb a strip across it. With `w` the disc's radius at the depth of the limb, `d` how far the limb's axis passes from its middle, `r` the limb's own radius, and `F(x)` the part of a disc on one side of a line: hidden is `F((d + r) / w) - F((d - r) / w)`, and the same once more lengthways, for the limb's two ends. No ray, no memory, no grain. **Checked** against 400 counted rays in some 200 cases each: off by 0.3 % in the mean in the sun and 1.8 % at a fire; there by 5 % or more in one case of ten, and by 25 % at worst.

**Ways weighed**

| | |
|---|---|
| All forget, as today | Right for one tree, wrong for a game (above). Stays for the great changes. |
| Everything within so many metres forgets | Forgets far too much close by, and too little of a long evening shadow. |
| No list: a square that is contradicted by its next ray begins anew | Works by itself for whatever changed. But most of the ground in a wood is in half shade, where a ray that differs says nothing. Kept in mind as a second net, for chunks that come and go. |
| Rays that see the falling tree too | Its shadow would show every leaf, with grain, for 4 seconds; and each kind of ray would carry a second walk. |
| The tree is simply gone | An hour less work, and no feeling at all. |

**It costs** some 0.3 MB sent to the card, and on the Radeon 0.3 ms for the points in the open air as long as something moves, and as much again while the tree falls (reckoned). What making the chunks takes on the processor is not known; it is measured first, natively and on the page. If it is more than 4 ms a chunk, they are spread over more frames.

**Tests:** every cube of a chunk that is not ground belongs to a tree that can be named; after the cut the chunk differs only inside the tree's box, in both rings where two meet; squares behind the box begin anew, the ones beside it keep what they know; a room whose wall is taken away has, two seconds later, the light of a room that never had it, within 3 %, the edges of the hole too; the light in the air of a room with one window against whole paths, within 10 %, for a side that looks askew; the capsule's cover against counted rays. *Faults to plant:* 38 of forgetting, all seen (journal, Dec 25); three ways with the wrong weights; the points in the air one grid off; the tree turned the wrong way.

**Good when** half a second after the fall no ghost of the old shadow is on the ground, and after two seconds the picture is as near the truth as it was before; and when a view without the tree does not even flicker.

**In this order:** whose cube it is, and a forest that remembers, both on the processor; a key that makes a tree vanish, and what that costs to make and to send; the list of changes, with the room whose wall goes; the points in the open air, first in a room on the processor; the capsule's cover; the fall.

**The game gets** the answer to "what do I tell the light when somebody digs": one call with a box. And light in the air for everything that moves: a deer, a log, the bag, a leaf. Its own trees fall already (`felling.zig`), by the same physics.

**Can go wrong:** a box that is too small leaves a ghost of the shadow, and it takes 25 s to fade (computed). So the picture two seconds after a cut is laid beside the truth in the tests' script, not only looked at.

---

## 5. Step 2 — The day that passes

**One sees:** a key lets the sun move: not at all, as fast as in the game, or a day in a minute. Morning, noon; then the sun turns orange and sinks behind a mountain in the west. The mountain's shadow comes over the valley, at 20 m a second while the sun stands 20° high, at 40 when it reaches the clearing. For 50 seconds the top still glows over woods in the shade (all three computed, for a top 500 m high, 2 km away, and a day of 11 minutes; distance and day are Simon's for the game, R20 and R21 in `robot_oft_plan.md`).

**How it works**

1. *One function of the time* takes the place of the three hours made by hand: where the sun stands, how strong it is, the rest follows.
2. *The sky comes from the air.* A small kernel works out half the sky in 64 × 48 places (the other half is its mirror image), whenever the sun has moved a tenth of a degree: how much light each piece of air along the look throws to the eye, by the known numbers for clear air (blue scatters almost six times as much as red), haze and ozone. Light that has been thrown more than once counts as the same from all sides, as [Hillaire, 2020](https://diglib.eg.org/handle/10.1111/cgf14050) does it (abstract read). The sun's own colour follows from the same numbers. Computed, for red, green and blue: 0.92, 0.83, 0.70 of its light arrive when it stands 50° high, 0.78, 0.59, 0.37 at 16°, and 0.50, 0.23, 0.06 at 5°. `skyLight` reads this picture; so the rays, the points, the truth and the eye all see the same sky, brighter and warmer around the sun. The same kernel adds up what the ground and an upright face get from the whole sky: that is the light of all that lies beyond the last points.
3. *True proportions, and an eye.* In the lab the fire is, a metre away, as bright as three suns by day and five in the evening; an exposure set by hand for each hour hides it. In truth the sun brings 100,000 lux, a camp fire of 10 to 50 kilowatts some 100 to 600 a metre away (computed from a candle's light), a full moon a sixth of a lux ([Jensen and others, 2001](https://graphics.cs.yale.edu/sites/default/files/nightsky.pdf)). The lights get these proportions, only the moon ten times too bright, so that one can walk by it. Then **the eye** joins them: the brightness of the picture is measured on the card, and the exposure follows, within half a second when it gets brighter and within three when it gets darker. It makes up for four fifths of a change: woods with a fiftieth of the light look half as bright as the meadow, a moonlit night a ninth (computed). So a fire takes over from the evening by itself, and night stays night. All of it still fits the word that a point keeps its light in, which goes from a ten-millionth to 65,408, with the sun at 3,400; the limit below which a fire is worth no ray moves along.
4. *The points go on outward.* Today they end 160 m from the eye, and every place beyond gets the same light, whether gorge or summit. They get five more levels, up to one point every 171 m: so they reach 5 km and begin to fade at 4. What changes in the code is little: the number of levels; the far ones take their turn a quarter as often, but are asked in every round whether something near them has changed (step 1); and their rays go eight of their own spacings far, at least today's 200 m and at most 1.4 km. Shadows out there stay sharp, since the squares cast their rays at any distance; only what bounces is as coarse as the points. The light plan had another way for this, three numbers for each place of the land: how high the shadow reaches, how open the sky is, what lit slopes throw back. Thought through again: the copy of the cubes reaches as far as the eye anyway, so the points can use it, and one thing does what three kernels were to do. The three numbers stay the way for a phone (step 12).
5. *The air between.* Today's haze takes 49 % of a mountain's colour at 2 km, for all colours alike (computed). New: red, green and blue apart, so that far hills turn blue; what the air adds is the sky's own picture in that direction, so that a far ridge melts into exactly the sky behind it, warm towards the sun; and haze that lies in the valley, by a formula ([Quilez](https://iquilezles.org/articles/fog/)). One number says how far one sees. Even the clearest air would take 6 to 11 %.
6. *The light keeps up, and does not shake.* In a game the sun never stands still. Today a square keeps a mean: each new ray joins it, and an old one is never dropped, it only counts less and less. While the sun moves, that mean takes in as many rays as the sun needs to move its own width: 15, in the two seconds it needs for that in a day of 11 minutes. Two things are wrong with it (computed). When the sun has just gone behind the mountain, 63 % of its light would still lie on the ground, and 6 s would pass until it is less than 3 %. And in a soft shadow each ray pulls at the mean: it shakes by 8 to 16 %, and a shorter one by more.
   - New: **a square keeps its rays one by one.** The sun has sixteen places spread over its disc, and each has a bit, lit or not, which the next ray to that place overwrites. Leaves that let a third through count as lit at a third of the places. The word has the 16 bits for it today. The first ray speaks for all sixteen places, the second for half of them, and so on until each has its own.
   - So nothing shakes while nothing moves. A square that rests notices a change after half a second at most; two seconds later nothing old is left in it. For a sun as fast as the game's that is too slow: when it has just gone, 54 % of its light would still be there (computed). So while the sun moves, a square in half shadow casts in every fourth frame, not in every eighth: 23 % are left, after one second nothing, and a shadow is a quarter of the sun's width behind. That is twice the rays to the sun.
   - The price: a soft edge has sixteen steps and is off by 3 to 4 % instead of 1, always in the same way (computed). Simon sees both, side by side, under a sun that stands still.
   - *The points:* one that rests is nine seconds behind. While the sun moves its mean gets shorter: four seconds, and six for the far levels. What level ground throws back is then still that of a sun one degree higher, 7 % too much when it stands 16° high, 10 % far away (computed); what a wall throws back that faces the sun, less than 1 %. Whether the shorter mean shakes is measured before it is kept.
   - With a day in a minute only the six newest rays count, and shadows smear over two sun's widths: it is there to be looked at.
7. *The lab's land* gets the mountain, and a seventh ring with cubes 21 m wide, as Alex's plan has it for the game. Its table is filled whole, sixteen chunks wide instead of eight: the eye reaches 5.4 km. That is 240 more columns of chunks; the lab has room for 1,200 chunks and uses 417.

**Ways weighed**

| | |
|---|---|
| Six or eight hours painted by hand, blended | An evening of work with a brush, and each new weather another one. The sky from the air has two dials. It stays possible to tint it. |
| A ready formula for the sky (Preetham, Hosek) | Good by day. Weak where it matters here: low sun, dusk. |
| The eye as the game has it: it counts how much sky is open over one's head | Quick. But it knows nothing of a fire, or of the bright clearing one looks at. |
| Three numbers for each far place, no ray | Finer (21 m instead of 43 to 171) and cheaper, and a phone can do it. But three new kernels, and only for heights: no far cave, no overhang. |
| The same light for all that is far, as today | Makes a shaded gorge as bright as the summit. |
| A shorter mean for the squares while the sun moves | Over ten rays it forgets fast enough, but every soft shadow shakes by 11 to 23 %, all day long (computed). |

**It costs** on the Radeon 0.1 to 0.5 ms for the far points, 0.1 to 0.4 for the squares' quicker rays and 0.1 for sky, air and eye (reckoned), and 42 MB. The lab's own rays from the eye take longer when one sees far; a game that draws its land does not pay them. A phone gets two more levels, 640 m, and the rest as it is.

**Tests:** the sky at noon gives a plain between 10 and 25 % of what the sun gives it; low sun is redder than high sun; the sky has no seam; two hills, one in the other's shadow, have the light of whole paths within 10 %; the exposure comes to rest and never swings; a soft shadow under a sun that stands still is the same in every frame, and of a sun that has gone nothing is left after sixteen rays. *Faults to plant:* the sky mirrored; read half a place off; far rays that end after 200 m; an eye that follows the wrong way; a ray that overwrites another place's bit.

**Good when** at the game's speed the picture is less than 5 % behind one whose sun has always stood there, but for the seconds in which the mountain's shadow passes; when nothing jumps, and the far slopes are within 10 % of the truth. The view over the trees, 9.5 % too dark today because its far light is a guess, should then be within 5.

**In this order:** the seventh ring and the mountain, under a sun that stands still; the points out there, beside the truth; the sky; the proportions and the eye; the air between; the rays kept one by one; then the sun moves.

**The game gets** the sky and the air as functions any shader can call, and light for its mountain.

**Can go wrong:** a mountain of cubes 21 m wide is a staircase, and a low sun draws every step. That is how the game draws it, too; if it looks bad, the far rings need finer cubes, and that is Alex's and Charlie3's to weigh. And from the top of the mountain, straight down its side, `listPoints` looks at too small a part of a far point's block today: points would be missing there. Then it looks at eight places of the block instead of one. And in the evening, when shadows fall from far away and their edges are a metre wide, one might see the sixteen steps. Then each of four neighbouring squares gets sixteen places of its own.

---

## 6. Step 3 — A real fire

**One sees:** flames of small glowing cubes that lick up, split and vanish; embers that breathe; sparks that rise and go out; three logs. The grass beside it turns amber.

**How it works**

1. *The flames are a function of place and time:* how hot it is there, from noise that rises and twists, narrower the higher. Once a frame a kernel writes it into a grid of 32 × 32 × 64 cells, each an eighth of a cube wide, 4 cm: a box 1.3 m wide and 2.7 m high. No state: so every player sees the same fire, and it can be tested. All fires read the one grid, each turned its own way.
2. *The eye looks through it.* A pixel whose look crosses the fire's box goes through the cells up to what it shows, and adds what glows, before the picture's curve. The cells can be seen as little cubes, or smoothed. **Simon picks by seeing.**
3. *What burns is what lights.* The same function, asked by the processor at a thousand places, says how bright each of the three flames burns. That goes where the flicker by sines goes today. And each flame lights from its own place; today all three light from the middle of the fire. So when a tongue leaps up on the left, the shadows behind the trunks jump to the right, and what stands close by on the left gets brighter.
4. *The colour, and the lemon.* Two causes, both computed for grass 2 m from the fire. The fire's light is that of a lamp (1 : 0.41 : 0.10); glowing soot at 1,900 K is 1 : 0.24 : 0. And the picture's curve presses red, green and blue each for itself, so strong orange turns yellow. Grass has a hue of 58° today, lemon; with the soot's colour 57°; with a curve that keeps the colour 49°; with both 40°, amber. Such a curve is in zimr already (`light_show_fs.zig`): the strongest of the three is pressed, the other two keep their proportion to it, and only far too much light turns white. It becomes a function in `zimrmath.zig` that both use. **Both curves are shown side by side**, by day too, for it changes every picture.
5. *Embers* are a material that glows, slowly brighter and darker. *Sparks* are some hundred short lines, a function of time as well, drawn by a small kernel that compares their distance with the pixel's, so that a trunk hides them. *Smoke* comes with the mist (step 7), which lights it from below.

**Ways weighed**

| | |
|---|---|
| Heat that is simulated in the grid: it rises, cools, is blown about | More alive, and it could answer to wind or a new log. But it has a past: other players would see another fire, and a test another one each time. The grid and all that reads it stay the same, so it can take the function's place if the flames look canned. |
| Noise worked out at each step of each look, no grid | Ten times the work close to the fire. |
| Flat pictures of flames that face the eye | Cheapest. They look flat among cubes, and light nothing. |
| Another curve: Gran Turismo 7's, which mixes both kinds ([its code](https://blog.selfshadow.com/publications/s2025-shading-course/pdi/supplemental/gt7_tone_mapping.cpp)), or Khronos's neutral one ([page](https://modelviewer.dev/examples/tone-mapping)) | Both good. Ours is there, and does the same for a fire. |

**It costs** 0.5 ms from 2 m away and up to 2 with one's face in it (reckoned); a table of the empty blocks halves that. A far fire takes a few pixels. A phone takes every second cell.

**Tests:** the flames stay between none and all; the three parts add up to the whole; a look through the grid adds up the same as a thousand small steps; the curve keeps the hue within a degree, never falls, and lets black be black. *Faults to plant:* left and right exchanged; flames that sink; a look that goes on behind the trunk; the glow added after the curve.

**Good when** the hue of the grass lies between 35° and 45°, and the light on the trunks follows the flames one sees.

**In this order:** the curve and the colour of soot, both sides in front of Simon; the flames' function, the grid, the look through it; the light that follows them; logs, embers, sparks.

**The game gets** the fire as a function for its own shader, which stops at its own depth.

**Can go wrong:** the new curve makes the days too strong in colour. Then it is only for the night, or half of each, as Gran Turismo does it.

---

## 7. Step 4 — A figure at the fire

**One sees:** somebody made of 16 rounded limbs who sits at the fire, or walks around it. Their front glows, their back is dark, their shadow dances on the trunks behind; under the trees patches of sun slide over their shoulders.

**How it works**

1. *Limbs are capsules:* two ends and a thickness, sent each frame, room for 8 figures of 16. The robot's own shapes are capsules for the most part, too. The lab has two poses of its own; it touches none of the robot's files.
2. *The shadow they throw:* each pixel asks a figure's ball first, then its limbs, how much of the sun and of each flame they hide, by the formula of step 1. What the squares keep stays true, since the rays do not know the figure.
3. *They stand on the ground.* Below them the sky's light is taken away by the part of the sky that each limb fills ([Quilez, for a ball](https://iquilezles.org/articles/sphereao/)).
4. *The light on them* comes from step 1's points in the open air, and the kernel that lights the falling tree lights them too. A pixel of the figure casts one ray in each frame, to the middle of the sun or of the fire, whichever gives it more; for the other it takes the share that the points in the air know. No memory, so nothing trails; the edges of the shadows on them are a little too sharp. Other limbs hide the light by the formula.
5. *The eye* finds the limbs in `castEye`, and *the truth* knows them as well: only so can the rest be measured.

**Ways weighed**

| | |
|---|---|
| The figure put into the copy as cubes, every frame | It would be made of cubes 33 cm wide, and every step would disturb the light. |
| Small cubes of its own, turned as they move | Looks good, too (Teardown). The formula for a shadow without rays is gone, and the robot is not made so. |
| Triangles, and a tree over them for the rays | The robot will be drawn so in the game. For its shadow and its light the capsules do. |
| A map of shadows from each fire | Six pictures for each fire, for one figure. |
| Light on it from the faces beside it | There are none in the open. |

**It costs** on the Radeon 0.2 to 0.5 ms for the shadows, 0.2 to 0.3 for the rays of 36,000 pixels when the figure is 3 m away, and step 1's 0.3 for the points in the open air (reckoned). A phone takes the sun's share from those points, too, and casts no ray for the figure.

**Tests:** a figure's shadow against counted rays; the light on a limb against whole paths, in the open and in a room; a ray from a limb does not hit the limb. *Faults to plant:* something behind the light, or behind the place, that hides it; two limbs that count twice.

**Good when** the light on the figure is within 10 % of the truth, the feet stand on the ground, and nothing trails when the figure walks.

**In this order:** limbs for the eye and for the truth; the light on the figure; its shadow and its feet; then it walks.

**The game gets** what the robot's plan asks for (`robot_oft_plan.md`, 5.10, in main since tonight).

**Can go wrong:** where limbs overlap, the sum of what they hide is a guess (each leaves the others its share). Between the legs of somebody who sits it may be too dark.

---

## 8. Step 5 — A torch in the hand

**One sees:** a key puts a torch into the hand. Trunks and their shadows glide past as one walks. The same key again makes it a lantern that swings with every step. A press throws it: it turns, falls, rolls, lies there and burns on.

**How it works**

1. *A flame that moves has a share of its own in the squares*, kept as step 2 keeps the sun's: eight places in the flame, a bit for each, which the next ray to that place overwrites. One ray a frame, so nothing is older than eight frames. In a soft edge eight places are off by 5 to 6 % in the mean, always in the same way (computed). While one walks, the shadow smears as in a photograph with a long exposure: over the flame's own width at a person's pace, over twice that at the lab's, which is twice as fast (computed for a flame 20 cm wide). The room is there: the word for the three flames gives each 10 bits today and becomes four times eight. So each of the three gets its eight places too, and their soft shadows, which shake by 7 % today, stand still (computed). A square that rests is asked only for what stands still.
2. *Its rays:* every square within the torch's reach casts one in each frame; farther away its light is too weak to be worth one. Close by, a square covers many pixels, but one pixel casts for all of them.
3. *Its light that bounces* cannot wait for the points: they would trail it by seconds. Instead 64 rays leave the torch each frame, and what they hit is gathered into six soft patches: the ground, what is above, the four sides. Each pixel adds six patches. When the torch comes to rest, the points learn it as one fire more, and the patches fade, all within two seconds. Its own share in the squares stays, so the camp fire's shadows stay too. One torch has such a share, the one in the hand or the last one thrown; another that lies there burning is a fire like the others.
4. *The throw* is zimrphysics: a stick, and the lab's cubes by `addVoxelGrid`. A stick touches few cubes, so the limit of 256 boxes, which Charlie3 is lifting, does not matter.
5. *Fires keep their place in the list.* Today a fire that goes out would move the others up, and the squares would take one fire's shadows for another's. And the light that bounces flickers with the mean of all that burn, no longer with the first: else it would go dark with that one.

**Ways weighed**

| | |
|---|---|
| The torch is one fire more | It would outshine the camp fire, and take its shadows away: a square keeps one fire. |
| A mean, as squares keep it today | It trails: over nine rays 31 % of the old light are left after 10 frames, 5 % after 25 (computed). |
| Fewer places count for somebody who runs | Less smear, but with four the soft edges shake by 30 % (computed). |
| A ray from every pixel, no memory | 3 to 5 ms, and grain in every soft edge. |
| Its light by the points only | No shadows of trunks. That is what a phone gets, and what a far torch gets. |
| No bounce for it | Black behind every trunk. |

**It costs** on the Radeon 1.1 to 1.9 ms while one walks, for some 225,000 rays, and 0.1 for the bounce (reckoned).

**Tests:** a flame that glides past a post, its shadow in the squares beside counted rays; the old torch's light is gone eight frames after it has left; a thrown stick comes to rest on the ground and not in it; six patches beside whole paths in a room. *Faults to plant:* a place that is never asked; the torch's share read as a flame's; a fire that leaves its place to another.

**Good when** nothing trails, half shadows have no grain that one sees while walking, and the light as a whole is within 10 % of the truth.

**In this order:** the kept word in its new form, the camp fire's shadows beside those of before; the torch's share; the six patches; the throw; what the points learn of it once it lies still.

**The game gets** the torch, and the lantern on the bag that Alex's plan has as its idea 13. *With several players* there are several torches: each gets eight bits of its own, so four of them are one word more for each square, and a square casts a ray only for a torch that reaches it. Should there ever be many more, a square looks at all that reach it, keeps one by chance, in proportion to what it gives, and casts one ray: so Frank's plan treats its hundreds of lights (`raytracer_v3_game_and_studio_plan.md`, D3).

**Can go wrong:** the six patches shine through a trunk, since nothing hides them. They are weak and wide; if one sees it, a patch asks its own few rays.

---

## 9. Step 6 — Moon and stars

**One sees:** a night one can walk in: the moon over the trees with its own soft shadows, stars, the Milky Way, and everything dim turning blue and grey while the fire keeps its colour.

**How it works:** the moon takes the sun's place in the parameters, with all that hangs on it: shares, squares, points. At dusk both are weaker than the sky: there they change places, and the moon's light comes up slowly while the squares learn it. Only the rays change over: step 2's kernel goes on making the sky from the sun below the horizon and adds the moon's weaker, whiter light, or the dusk would go out in one frame. The moon is 5.6 pixels wide (computed), so it is a disc with a phase. Stars are put on the sphere by chance, many faint and few bright, a few thousand; a pixel asks its own cell of the sphere and the ones beside it. They turn with the night. The game's night has four minutes; a moon that crossed the whole sky in them would be almost three times as fast as the sun, and its shadows would run (computed). So it crosses a third of the sky, at the sun's pace. Last, the eye at night: below a certain brightness a colour goes over into blue-grey, by how dim it is ([Jensen and others](https://graphics.cs.yale.edu/sites/default/files/nightsky.pdf) name this as what makes a picture look like night).

**Ways weighed:** sun and moon together, each with a share of its own: a third more rays by day and night, for a few minutes of dusk. A picture of the real sky: prettier, and a file to load.

**It costs** 0.1 ms, and what the sun costs by day (reckoned).

**Tests:** no step in brightness from dusk to night; the same stars from frame to frame while one turns. *Faults:* the moon's share taken from the sun's; stars that stick to the screen.

**Good when** one finds the way back to the camp by the moon, and does not without it.

---

## 10. Step 7 — Mist with sunbeams, and smoke

**One sees:** a morning with mist between the trunks, thicker over the lake; the sun falls through the crowns in beams that stand still when one walks past. Smoke rises from the fire, lit from below.

**How it works**

1. *Cells of air along the look:* 160 × 90 across the picture and 48 deep, finer close by, out to 160 m; beyond, step 2's haze goes on. Ten metres away one is 13 cm wide and 1.3 m deep (computed).
2. *Each keeps the light that arrives in it.* One cell of eight casts a ray in each frame, to the sun or, near a fire, to one of its flames. It is found again in the next frame by where it stands in the world. Its last rays are kept one by one, as a square keeps them (step 2), so a beam does not shake. The light from all around comes from step 1's points in the open air, whose widest grid reaches 340 m.
3. *Then they are added up*, front to back, once for each of the 160 × 90. A pixel reads the sum at its own distance: so no halo runs along a trunk's edge.
4. *How thick the mist is* is a function of place and time: by height, by hour, thicker over water, with slow wisps. Smoke is one more part of it, a column that rises from each fire and leans. Towards the sun mist shines brighter, as real mist does.

**Ways weighed**

| | |
|---|---|
| Rays from four places along each look, a quarter of the picture wide and high | Half the memory. But edges need care: the mist behind a trunk leaks before it. |
| A picture of the woods as the sun sees them, asked at every step | Hardly any rays, since the sun moves slowly. But leaves let a part of the light through, which one distance cannot say, and fires need another way. |
| A blur away from the sun, on the finished picture | Only when the sun is in the picture. |

**It costs** 86,400 rays a frame, 0.4 to 0.7 ms, and about 0.4 for keeping and adding up (reckoned); 11 MB. A phone gets a quarter of the cells. Prior art: [Wronski, 2014](https://www.advances.realtimerendering.com/s2014/wronski/bwronski_volumetric_fog_siggraph2014.pdf) (not read, only described), [Arm, 2017](https://developer.arm.com/community/arm-community-blogs/b/mobile-graphics-and-gaming-blog/posts/clustered-volumetric-fog), on phones.

**Tests:** even mist in even light is what the formula says; a beam through one hole stands where the hole is; nothing moves while only the eye turns. *Faults:* the depth of a cell taken at its front instead of its middle; the rays of another cell; the sun behind a hill that still shines in the mist.

**Good when** beams stand still, and turning the head leaves no trail longer than a fifth of a second.

**In this order:** even mist without shadows, against the formula; the rays and the memory; the light from all around; wisps, the lake's mist, smoke.

**Can go wrong:** thin beams far away are narrower than a cell and blink. Then cells far away keep more rays.

---

## 11. Step 8 — The lake as a mirror

**One sees:** a lake at the edge of the clearing: the far shore, the mountain, the evening sky and the fire in it, broken by small waves; the bed under one's feet through the clear water near the shore.

**How it works:** water becomes a fourth kind of cube. The copy has room for it: it keeps two bits for each cube, they can say four things, and only three are used. Rays of light pass it as open; only the eye and the mirror stop there, at its flat top. A pixel of water casts one ray more, thrown back by the waves' slope. What that meets is lit by the points, and by the shares they know of sun and fire; the sky, the moon and the flames are seen in it by the same functions as straight. How much is mirror and how much is water goes by the angle: 2 % straight down, nearly all at a glance. A short second ray finds the bed, and the water takes red first.

**Ways weighed:** a mirror made of what is already in the picture: free, and wrong where the picture ends. The land drawn a second time upside down: that is what the ray does, without waves. More than one ray for rough water: only if one sees it.

**It costs** 0.8 to 1.5 ms when water fills half the picture (reckoned). A phone casts one ray for four pixels.

**Tests:** a still lake shows a post upside down where geometry has it; a ray of the sun reaches the bed; a chunk that is all water is not taken for open air. *Faults:* the mirrored ray begins under the water; bed and mirror exchanged; water that throws a shadow.

**Good when** the picture and its mirror meet at the shore without a gap.

**In this order:** water in the copy, which no ray of light sees; the mirror, quite flat; the bed; waves; what shines in it: sun, moon, flames.

**The lab** gets the lake on the side the four measured views do not look at; if one of them changes, its numbers are measured again. The water stands at a height that is a whole number of the far rings' cubes, or the lake would look higher from afar than it is: a trap the game knows already (`robot_oft_plan.md`, card C1).

---

## 12. Step 9 — Light decides what grows

**One sees:** cut three trees, press a key, a year goes by: grass and flowers where the sun now reaches, young birches in the middle of the hole, moss where it stays dark.

**How it works:** a kernel asks for each square metre of ground within 42 m, 7,225 in all: how much of an open sky's light arrives, by 32 rays over the sky and 24 along the sun's way through a day, dimmed by leaves. 405,000 rays, spread over a second. The processor reads the answers and lets things grow: which cover the ground has, and where seedlings stand, how old. The forest stays a function: of its seed, what was cut, and what has grown.

**The rule, to be played with:** under 3 % of open light bare litter; to 10 % moss; to 25 % ferns, and spruces that wait; to 50 % grass and saplings; above that flowers and birches that shoot up. One thing read for it: under a roof of Sitka spruce, seedlings of five kinds of tree needed at least 10 to 30 % of full light, the kinds that bear shade less, the others more ([Mason and others, 2004](https://www.silvafennica.fi/article/404), abstract). The other steps are mine.

**Ways weighed:** the count of light the game has: it knows no direction and no hour. The points: they know this moment only, and not the whole day.

**It costs** 0.1 ms for one second after a change (reckoned).

**Tests:** open ground gets 100 %, a closed room none; a round hole in a roof gives what the formula for it says. *Faults:* the sun's way mirrored; leaves that let all through.

**Good when** Simon says it looks like a real clearing. For the game it is an offer: whether a cut place grows over is his to say.

---

## 13. Step 10 — Finer light

**One sees:** the foot of a trunk, the corner between two stones and the underside of leaves get their own shade, where today the light runs smoothly from cube to cube.

**How it works:** the points stand one cube apart at the finest. Each finer level took away some two fifths of what faces are off by in the woods: 26 % with levels from 2 on, 16 % from 1 on, 9 % from 0 on (measured). So one more, at half a cube, should bring it to 5 or 6 % up to 4 m around the eye; that is a hope until it is measured. Three things change. Places are counted in half cubes, which touches every function of `forest_light_points.zig`. A point's rays begin on the quarter of a face that lies before it, no longer anywhere on the whole face: else four neighbours would all learn the same. And this level's window lies lower, for one like the others would end just under one's feet: the ground there would count 8 % of it (computed). 8 MB, 0.3 ms on the Radeon (reckoned), on any computer.

**Only if that is not enough:** the first idea, one ray more for every 2 × 2 pixels, kept by the squares. On the RTX 2.5 ms, less once the squares know (reckoned), and four words a pixel more: 116 MB at 1920 × 1080, close to WebGPU's limit.

**The card's own rays** stay where decision D8 put them: possible, not needed. This step would be their only use.

**Tests:** the light on the two sides of an edge beside whole paths. *Faults:* half a cube off; the fade to the next level at the wrong place.

**Good when** faces in the woods, up to 4 m away, are off by 6 % instead of 9.

---

## 14. Step 11 — Loose ends, and the photo

1. **The teeth at hard shadow edges.** A square is lit or not, and the edge between them is a staircase, best seen in the crowns. Where the squares around a pixel say only "all" or "nothing", the mean of 3 × 3 of them is taken and pulled sharp again around the half: a straight line instead of steps. Soft shadows stay as they are. 0.1 to 0.2 ms (reckoned). The rival, squares half as wide, casts four times the rays close by.
2. **A hut with walls one cube thick**, and a phone's points, which are two cubes apart: does light leak in? Measured first. If it does, a place leaves out those of the eight points around it that a solid cube parts from it, which takes one look into the copy for each.
3. **The faults no test sees:** 20 of 75. The test's scenes get what they lack: a leaf lit from behind, two fires, a coarse ring's faces, a soft edge across squares of two sizes.
4. **The photo.** A key holds everything still, gathers whole light paths for each pixel until 512 are in, and offers the picture as a PNG, as the raytracer does it already (`z.userfile`), on a phone too. A picture larger than the window is made of parts.
5. Comments and lists that say what is no longer so: the fireplace's "three logs" that were never laid (step 3 lays them), the light plan's title in `files.md`.

---

## 15. The way into oft — begun Dec 25

"start with trees. Coordinate with frank and alex to land changes inside oft" (Simon, Dec 25, 10:08). So step 12 comes forward: what step 1 builds goes into the game at once, behind a switch among its settings. Each part below is a commit of its own, and the game plays after each.

**First the light that bounces.** Any shader can read the light's points while it draws. So the game's land shader takes their light in place of its ambient term, and everything else stays: the sun's shadow map, the shadows of the nearest fire, the fog. It works on the web, on a phone and natively, and it changes few lines of the game's drawing.

| Part | Where | Good when |
|---|---|---|
| **O1. The light forgets only where something changed, and runs without a picture of its own: done** | `src/forest_light*.zig`, `src/gpu/forest_light*.zig` | step 1's tests; without a picture no buffer is as large as one |
| **O2. The game hands over its land and its lights: done** | new in the game's folder: `bounced_light_land.zig` (the land), `bounced_light_sources.zig` (sun, sky, fires), `bounced_light.zig` (the light as a whole) | after a walk, a felled tree and a change of detail each cube of the copy is what the game's world says; an edit tells the light how far it reaches |
| **O3. The land is drawn with it: done** | new: `shaders/bounced_light.zig`, `shaders/daylight.zig`, `shaders/land_shader.zig` (the land's shader, of which there are two now), `chunk_bounced_fs.zig` and its `_io`. A few lines in `renderer.zig`; a switch in the settings, F7 | switched off, every pixel is as today; switched on, an open plain is as bright as today, and a felled tree lets the sky in |
| **O4. So is all that moves: done** | new: `shaders/entity_shader.zig`, `entity_bounced_fs.zig` and its `_io` | a log on the ground is as bright as the ground beside it; whoever walks into a hut gets dark |
| **O5. What moves throws a shadow: the sun's and the moon's are done, a fire's are not** | new: `shadow_casters.zig`, `shaders/thing_shadow.zig`, `thing_shadow_fs.zig` and its `_io`. For a fire: `capsule_shade.zig`, first in `src/gpu/` | a falling tree's shadow swings over the ground; whoever sits at the fire has one behind |
| **O6. Looked at and timed: begun** | pictures of the same places with and without; both cards, the page, Simon's phone | 60 pictures a second on the laptop, 30 on the phone |

- **The copy follows what is drawn,** not what is loaded: the game's meshes say which chunk is shown in which detail, and carry a number that goes up with each change. So the light and the picture cannot contradict each other. A few chunks a frame are packed, the nearest first.
- **Sun and sky keep the strength they have in the game's shader today.** So an open plain looks the same with the light and without. What changes is what stands near something: trunks lit from below by the ground, woods that are dark where the sky is hidden, a hut whose inside is black at night until somebody lights a fire in it.
- **At night the moon takes the sun's place** (F11).
- **Off is today's game, not a branch in it** (Charlie3's condition): the land and the things each have a second shader, made from one source by a switch at compile time. Switched off, the old one runs, and nothing of the light is made or kept.
- **How colourful the bounced light is, is one number,** `colorfulness` in `bounced_light_sources.zig`: 0.4. The game's greens are so strong that a whole colour (1.0) turned the undersides of trunks poison green; 0 is a grey light. Simon picks it by looking.
- **Memory:** a computer keeps levels 0 to 4 (42 MB), a phone 1 to 3 (25 MB); the copy of the land takes some 10 MB. The two kernels took 2.0 ms on the Radeon in the lab. A phone gets fewer points a frame.
- **Far away,** beyond the last level, the shader fades to today's ambient term.

**What moves throws its shadow into the sun's light by a map of its own (O5),** not by capsules as step 1 had it. The land's shadow map is drawn only when the land or the sun has changed, and that stays so. A second, small one takes what moves: logs, a falling tree, animals, hikers. It shows the middle of the first, twice as large: 48 m, 4.7 cm a texel, 4 MB. The land asks it with no allowance at all, for no part of the land is in it: so a leg's shadow begins at the foot. A place asks the four texels around it, each as much as it is near, so the edge is a slope and no stairs. The map is drawn only while something is there to throw a shadow. A box costs its twelve triangles, however many there are; with capsules each pixel would have asked each of them. At a fire, whose light goes to all sides, the capsules (P1) are still the way.

**A tree that comes loose keeps its light.** The points beside a change forget at once, since the land around them is another one. But the tree is no land any more: it falls through the air there, and found nothing. So what such a point knew stays readable for two seconds, for things only. And a thing looks for its light half a cube before its surface, as the land does. Around the surface itself half of the points it asked stood in the wood, and a coarser level filled in.

**Then, for computers only,** the soft shadows by rays. The game draws its triangles with two more pictures: how far, and which face of which ring. They are copied into a buffer; that copy exists for both the web and Vulkan (`copyTextureToBuffer`), with rows in steps of 256 bytes. Of the light itself only one function changes, `surfaceOf`, which reads what a pixel shows.

**And the sun's shadow of mountains as a height,** without rays: **one pass over the land**. Lines run over it, away from the sun; from row to row each takes the higher of the ground and of the shadow it brings along, less what the light has fallen. Each line keeps its own shadow, and only the reader blends two of them. Tried out in a small program against a march from each place: fewer than 5 places in 100 are on the wrong side, nearly all of them right at the shadow's edge (738 of 746 counted), and in the deep shadow the height is off by less than a metre. For 512 × 512 places it takes 262,000 to 524,000 steps, twice a second. This is step B of the light plan.

**The order beside the others.** Alex renames the game's folder first (the base, L0 in `robot_oft_plan.md`), then Charlie3 cuts it (L1). O1 and O2 are in files of their own and can go in at any time. O3 and O4 touch files that are Charlie3's: they are handed in when it suits the cut.

### Two parts that need no graphics card

Proposed to Frank, since each stands alone. Whoever takes one says so on the board; otherwise they are built here when their turn comes.

**P1. `src/gpu/capsule_shade.zig`: how much of a light a capsule hides** (for O5, for him, for steps 4 and 5). Plain functions that any fragment shader and any kernel can call; no buffers, no loops of unknown length.

- *Given:* a place; the way to the middle of the light and how wide the light is, as a slope (the sun: 0.0047, no distance; a flame: its radius and its distance); a capsule, two ends and a radius. *Asked:* the hidden share, 0 to 1.
- *How:* look along the way to the middle of the light and see the capsule's axis flat, as a line across it. The place on the axis that is nearest to the way, held between the two ends, lies at the depth `t` along the way; there the light's disc is `w = t × slope` wide. `F(x) = 0.5 + x (0.6366 - 0.1366 x²)`, x held between -1 and 1, is the part of a disc on one side of a line. With `r` the capsule's radius, `d` how far the flat axis passes from the way, `L` its flat length and `a` how far along it the way passes, counted from the first end:
  - across: `F((d + r) / w) - F((d - r) / w)`
  - lengthways: `F((L - a + r) / w) - F((-a - r) / w)`
  - hidden is the one times the other; 0 where `t` is not between the place and the light. An axis that points along the way has `L` = 0 and is a ball: its `d` is the distance to it, and lengthways `a` is 0.
- *Several:* of the capsules that make one limb the largest share counts; limbs multiply. A ball around all of them is asked first, so a pixel that is far away pays one question.
- *Check:* against 400 counted rays in each of 200 cases drawn by chance: off by 0.3 % in the mean in the sun and by 1.8 % at a fire; by 5 % or more in one case of ten, by 25 % at worst. *Faults to plant:* the capsule behind the place; beyond the flame; the ends forgotten; half as thick; `w` taken at the light instead of at the capsule.
- *Then,* what it costs: instructions for one capsule and for 24, by Mesa's compiler.

**P2. The page's clock for kernels, in `src/bridge.zig`** (step 0). A page can time each kernel on the card's own clock; Frank has read it on Simon's phone already. In the bridge it hangs only on the passes that draw. Wanted: `beginComputePass` with `timestampWrites`, and the kernels' names and times where natively `GPU times` stands. Each encoder begins the clock's list anew, so a frame's kernels have to share one encoder (`beginRecording` and `submitRecording` in `compute_host.zig`).

### What all of it costs in one picture

Reckoned for the Radeon, somebody with a torch at the lake, in the mist, the fire beside them:

| | ms |
|---|---:|
| the light as it is (measured 3.5 to 5.2) | 4.5 |
| the eye's rays and showing the picture (measured 1.1 to 2.7) | 1.5 |
| far points, sky, air, an eye that gets used to the dark, the squares' quicker rays | 0.6 |
| the flames from 2 m | 0.5 |
| the figure, points in the open air | 1.0 |
| the torch | 1.6 |
| moon and stars | 0.1 |
| the mist | 1.0 |
| the lake | 1.1 |
| finer points, smooth edges | 0.5 |
| **together** | **12.4** |

A picture may take 16.6 ms. A game that draws its triangles does not need the eye's rays, but its own drawing comes on top. So on such a card something has to give: first the mist at half its pace, then one mirror ray for four pixels, then the torch without its own shadows beyond 5 m. The RTX has room for all of it.

---

## 16. The decisions

"Decide for me the decisions" (Simon, Dec 24, 18:10, for the forest's light). So they are taken here; each can be turned around with a word.

| | Decided | Instead of | Because |
|---|---|---|---|
| **F1** | The evening first: trees, day, fire, figure, torch | the fire first | together they are the game's whole day in one scene, and a game that digs needs step 1 most |
| **F2** | A change is told with its place and its thickness, and only what it can reach forgets | all forget; or nobody is told and rays find out | where somebody digs all day the light would never rest; measured in the raytracer's world, it answers as well for a quarter of the rays |
| **F3** | A falling tree is cubes for the eye and two capsules for the light | rays through a second grid; or it is gone at once | rays would mean grain in its shadow, and a second walk for every kind of ray |
| **F4** | The sky is worked out from the air | hours painted by hand | two dials instead of an evening with a brush, and right when the sun is low |
| **F5** | Sun, fire and moon have their true proportions, the moon ten times too bright; an eye follows and makes up for four fifths | an exposure for each hour | so a fire takes over from the evening by itself, and night stays night |
| **F6** | The points go on outward to 5 km; the three numbers stay for a phone | three numbers for everybody | the copy of the cubes reaches that far already, and it needs no new kernel |
| **F7** | Flames are a function of place and time, written into a grid once a frame | a simulation; flat pictures | they have no past: every player sees the same fire, and a test can check it |
| **F8** | A curve that keeps the colour of strong light, if Simon likes it beside today's | today's; Gran Turismo's | today's turns strong orange into lemon |
| **F9** | What moves is made of capsules; its shadow comes from a formula, without rays and without a memory; its light from points in the open air | cubes; triangles; a shadow map | nothing trails, nothing has grain, and the robot is capsules for the most part |
| **F10** | The torch has a share of its own in the squares; its light bounces by six soft patches | one fire more; a ray a pixel; points alone | the camp fire keeps its shadows, and the torch's are never older than eight frames |
| **F11** | The moon takes the sun's place at dusk | both at once | both would cost a third more rays, day and night, for a few minutes of dusk |
| **F12** | The mist is kept in cells along the look | four places a look; a picture from the sun | fires light it as the sun does, and no halo runs along a trunk |
| **F13** | Water is a fourth kind of cube, seen only by the eye and its mirror | a flat plane beside the copy | the walk finds the shore and the bed by itself, and the copy has room for it |
| **F14** | Finer light first by points half a cube apart | a ray more for every 2 × 2 pixels | less than a tenth of the cost, and on any computer |
| **F15** | One set of kernels with eight buffers | a second set that borrows the first one's | one place for the parameters, and nothing that can get out of step |
| **F16** | Squares keep their last rays one by one, to places that come round again | means, as today | a mean never quite forgets a light that has gone, and a short one shakes |

**What Simon picks by seeing**, with both sides in front of him when the step is there: soft shadows with their rays kept one by one, beside today's (2), the flames as small cubes or smooth (3), the picture's curve (3), how dark a night is and how far one sees (2, 6), how thick the mist is (7).

**Not in this plan:** clouds, rain, snow, wind in the leaves, sound.

## 17. What is written where

Every step also changes `src/gpu/forest_light_kernels.zig`, the tests (`src/forest_light_tests.zig`) and the lab's main file, which gets a key. Files without a folder are in `src/gpu/`; "lab" is `examples/forest_light/`. Names may still change.

| Step | New files | Changed files | New kernels |
|---|---|---|---|
| 0 | | `src/bridge.zig`: the clock for kernels. `src/forest_light.zig`: a frame's kernels in one encoder | |
| 1 | `capsule_shade.zig`: how much of a light a capsule hides. `turned_cubes.zig`: the walk through a piece that has a place and a turn. `open_air_points.zig` | `src/forest_light_past.zig`: the list of changes. `src/forest_light.zig`: the call that tells of one. Lab: `forest.zig`, `land_maker.zig` | `updateOpenAir`, `lightMoving` |
| 2 | `sky_light.zig`: what air does to light. `kept_rays.zig`: a square's rays, one by one | `voxel_ray.zig`: a seventh ring. `forest_light_points.zig`: ten levels. `src/forest_light_past.zig`: how far back the points' means reach. Lab: `forest.zig`, the mountain; `land_maker.zig`, a ring filled whole | `makeSky`, `meterPicture` |
| 3 | `flame_shape.zig`: how hot it is where and when | `src/zimrmath.zig` and `src/shaders/light_show_fs.zig`: one curve for both. Lab: `forest.zig`, logs and embers | `shapeFlames`, `drawSparks` |
| 4 | Lab: `figure.zig`, two poses and a walk | `capsule_shade.zig`: the sky at the feet | |
| 5 | Lab: `torch.zig`, the swing and the throw | `kept_rays.zig`: eight places in each flame. `src/forest_light_past.zig`: fires keep their place | `castTorch` |
| 6 | | `sky_light.zig`: moon and stars | |
| 7 | `mist_cells.zig` | | `lightMist`, `sumMist` |
| 8 | `water_waves.zig` | `voxel_ray.zig` and `src/forest_light_land.zig`: a fourth kind. Lab: `forest.zig`, the lake | `castMirror` |
| 9 | Lab: `growth.zig` | Lab: `forest.zig` | `countDaylight` |
| 10 | | `forest_light_points.zig`: half cubes | |
| 11 | | the tests; the lab's photo | |

## 18. What can go wrong with all of it

- **NVIDIA's compiler.** Larger kernels mean more chances. The order processor, Radeon, RTX stays, and each branch of each walk keeps its limit of steps.
- **The page takes longer to be ready.** Each kernel is compiled when it is first needed, so the mist costs nobody anything who has no mist. The time until the first picture is measured after each step; more than a fifth longer than today is a fault to mend.
- **The lab grows into a game.** It must not: no tools, no hunger, no goals. A key for each thing, and a view for each thing, nothing more.
- **The pictures of Dec 24 stop being comparable** when the land, the sky and the curve change. So the old sky, the old curve and the old land stay behind a key until step 11.
- **Another agent works in the same file.** Shared ones that this plan touches: `src/zimrmath.zig` (the curve), `src/bridge.zig` (the clock), `build.zig`. Each is posted on the board before it is opened.

## 19. The question

It was: does Simon give the go, in this order? **He did, on Dec 25, at 10:08: the trees first, and into the game with them.** Everything else is decided above, or waits for a picture.

## 20. Journal

- **Dec 24, 21:55, Simon:** "Really great. Push. Maybe no time for publish. Whats next on the plan. Lets not integrate in the game yet. Suggest ideas for next steps". He got the next steps of the light plan and seven ideas. **22:45:** "Make a detailed plan for all your suggestions."
- **Dec 24, 22:45 to midnight.** Read for the first draft: all of the lab's code; what zimr has for flames, curves, files and clocks; how the game fells its trees; Alex's plan for the robot in the game (its drafts 3 and 4); some thirty pages and papers of others, of which the ones used are linked where they are used. Nothing was built or run on a card: the night is training until Dec 25, 09:00.
- **Computed by small programs on the processor**, plain arithmetic: how much of a light a limb hides, against counted rays; how long a tree falls, and how many chunks it touches; the shadow's height by one pass, against a march; the sun's colour through the air; the colour of soot, and of grass beside a fire under both curves; how fast points and squares let go of old light, and how much a soft shadow shakes.
- **A second reader** laid the draft beside the code: 23 findings, five of them on ideas that would not have worked as they were written. A falling tree had no light, for a cube that has turned is no side of any ring. A mean never quite forgets, neither the sun nor the torch. Points half a cube apart would have ended just under one's feet. The points to be emptied were not the ones that know the trunk. And the page's clock would have begun anew with each kernel. All 23 are worked in. The first repair of the second one, a shorter mean, would have made every soft shadow shake: so the rays are kept one by one.
- **Changed against the ideas of 22:00 and 22:45**, each time for less code: the far land by more levels of points instead of three numbers; flames as a function instead of a simulation; finer light by finer points before finer rays; the falling tree's shadow by capsules instead of rays.
- **Dec 25, morning, Simon:** "Look at the current plan that frank cloud raytracing is working on. Is there something in your plan that should be in there. If you think so, maybe tell frank about it. But honnestly his plan might be more advanced. not sure". The two plans now lie side by side. Frank's is the raytracer's, for scenes of triangles, hundreds of lights and stills, and wider than this one; here the heart is built and timed, the light that is kept in the world. *Frank got from here:* a limit of steps in every branch of a walk, built the same morning, the shape of loop that NVIDIA's compiler gets wrong, and the order of the cards (section 18); places that rest, and a change told only to what it can reach; a way to find a place in memory without a hash. *From Frank's side came:* one ray for many lights (step 5), and that a phone tells a page the time of each kernel by its own clock (step 0).
- **Measured that morning** on the processor, in the program that had made the raytracer's table of ways to keep light. Settled places that take a turn in one frame of four: the same error, a quarter of the rays; one in eight is too few. One torch goes out: told by share, as in step 1, 6,568 places of 37,465 start again instead of all. A torch carried at 2 m a second: with only those places awake that it matters to, some 3,900, the error is 7 to 10 %, against 6 to 10 % with all of them awake, for a ninth of the rays.
- **The game's day and mountain** are Simon's since that morning. So step 2 was reckoned again: the squares cast twice as often while the sun moves, the points forget faster, and the moon crosses only a third of the sky.
- **Dec 25, 10:08, Simon:** "start with trees. Coordinate with frank and alex to land changes inside oft". That is the go, and it brings the light into the game now. Read for it: how the game draws a frame, lights a cube's face and a loose box, streams its six rings, does an edit and fells a tree. Three finds that make the way short: each edit goes through one function, and another already says how far it reaches; the game's meshes say which chunk is drawn in which detail; and one fragment shader lights the whole land. Alex and Charlie3 have the proposal as messages, Frank gets the two parts of section 15.
- **O1 is built the same morning.** Against the draft: a change is a box and not a capsule, for what a game digs is one; a point has one count of turns and not two, for the light of a hidden sun reaches a point by its neighbours too; and new is the limit of points a frame. Tests, all on the processor: 31, among them a room whose wall is taken away, which after 15 turns has the light of a room that never had it, within 3 %; the share of view against counted directions, where a point never keeps more turns than the exact share would leave it, and in the mean four fifths of them. 38 faults were planted in the forgetting; the first round missed five, each now has a test, and all 38 are seen. On the Radeon the lab's pictures differ from those of the program before by no more than two runs of one program do. What the points take there when all light has changed at once: 3.3 ms a frame without a limit (some 20,000 points), 1.7 ms with 8,192, 1.0 with 4,096, 0.9 with 2,048; with rest it is 1.7. So the game gets 8,192 on a computer: a change then never costs more than a calm forest. Three and a half seconds after the change the four pictures cannot be told apart by eye.
- **O2 to O4, the same day, before two o'clock.** The game's land goes over by its meshes, a few chunks a frame: a look at all of them takes 0.1 to 0.4 ms, a chunk with faces 0.06 to 0.09 ms, and all of the land, once, 32 to 47 ms, spread over the first pictures. *Learnt:* a point in the open knows only the light on the ground beside it, for it keeps light only for faces that are there; so a thing in mid-air asks a coarser level, and what no level knows takes the share of the ones that do. The amount a point must know before it counts alone is a half and not a third (0.49, `enough_points`): with less, a trunk that fell flickered from one to the next. An empty struct in Zig becomes one in WGSL, which a browser refuses and our translator lets through: found before it was on a page. *Checked:* switched off, six places in the game look as before all this, pixel by pixel. 45 faults planted in what hands over the land, 49 in the light's own arithmetic: all seen. The page grows from 6.8 to 8.0 MB. Alex merged it at 14:15.
- **O5 for the sun, by three o'clock.** *Seen:* deer, fox and hiker have a shadow on the meadow, by moonlight too, and that of a falling pine swings over the grass. *Found by looking at the falling pine frame by frame:* its trunk, in the shade, went dark in the very frame it was cut (52 of 255, then 35), and came back in steps to 47. Now it has 51, and keeps it until it falls away from its place. On the processor a whole tree has the light it had as land, to a thousandth, on each of 3,736 places. *Found by Charlie3, reading:* a log lost its shadow all at once when 71 % of it was burned, because its crust glows, and one snowflake in eight threw one. *Checked:* 26 faults planted in the shadows, 60 in the light's arithmetic: all seen.
- **The times, whole frames at 1280 × 720, off and on.** RTX: at the start 5.7 and 6.5 ms, in the woods 5.8 and 6.9, on the hilltop 6.2 and 6.8. Radeon: 6.0 and 7.8, 5.9 and 9.7, 6.6 and 7.5. The step wanted 60 pictures a second, which is 16.7 ms.
