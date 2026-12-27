# The island: a work plan of its own (Dec 25, 2026)

**CLOSED on Dec 27, 2026.** The game has a repository of its own now, and this plan goes on there. Nothing is changed
here any more; this copy goes when `examples/cubyz` goes.

Card C1 of `robot_oft_plan.md` (sections 5.11 and 7.5), laid out so that an agent who knows nothing of our talk can do
it alone, in the cloud too. Written by Alex. **Nothing of it starts before Simon has said yes to it.** What he decided
stands in quotation marks or is marked (S); the rest is a proposal, and numbers marked (A) are guesses to be tried.

## 1. What Simon wants

- "Lets have the map be an island, 4km diameter. Different procedurally generated biomes around the island", "with the
  same seed all the time for everyone", "a distance between shore and mountain of 2 km for now", "There are cliffs and
  canyons, multiple ways to reach the top", "We place the mountain as far as draw distance allows."
- One starts beside a lake, a forest, a clearing and a mountain (S). Trees have trunks of one or two cubes; the forest
  can be walked through easily; a person is almost five cubes high (S).
- "Devs never make not natural modifs": nothing on the island is built by us. The rule makes it, and what the game
  needs of it is proven by a search.
- "Very long draw distance." The mountain is always there to be seen; the loading picture says "try to climb this
  mountain".

## 2. How: rain carves it, once, from one number

Today every column of cubes is worked out on its own, from noises (`examples/cubyz/terrain.zig`). That makes hills,
but no mountain with ridges and no brook that finds the sea. So the large shape comes from a small map that is carved
beforehand, and the noises only add what is smaller than 16 m.

**The tool** `tools/carve_island.zig` makes the map from one number: 288 x 288 places, 16 m apart. For each place the
map holds the height, the neighbour its water runs to, and how much land drains through it. It is written into one
file beside the game, 200 KB at most when packed, and compiled in; so every worker has it, and the land stays a pure
function of the place. The tool is the rule and the file is its result: a test carves again and compares them byte for
byte.

**It was tried** on Dec 25, with a script of 100 lines and the number 12; 45 seconds, most of them Python's. What it
did, to be repeated exactly:

1. *The shore:* `inland = 2000 + 420 * noise(900 m, 4 octaves) - distance from the middle`, in meters. Below 0 is sea.
2. *Before the rain:* `3 + 12 * noise(420 m, 4) * smooth(0, 300, inland) + 2 * noise(64 m, 2) + 0.006 * inland`.
3. *The land rises* in each turn by `(0.012 + max(1 - distance * (1 - 0.24 b) / 1380, 0) ^ 1.35) * (1 + 0.35 b)`,
   where b is a noise of 520 m, 3 octaves. (A power is not the same on every machine: take a small table.)
4. *Where the water runs:* from the shore inland, always the lowest place next (a heap), so that every place gets a
   neighbour that leads to the sea, over the rim of a pit too. Among the neighbours that stand lower, the steepest way
   is taken. **No place lies quite on the grid:** each is moved by up to 0.42 of 16 m in x and y, and the ways are as
   long as between the moved places. Without that all valleys run along the grid, which one sees at once.
5. *The rain cuts,* from the shore up: `cut = 0.013 * sqrt(land that drains here, m2) / way`, and `new height =
   (height + rise + cut * height below) / (1 + cut)`, never steeper than 1.05. It is stable whatever the numbers. Then
   each place moves 0.035 of the way toward its four neighbours, which rounds the ridges.
6. 90 turns of 4 and 5; the pits that are left are filled; all heights are scaled so that the top stands at 500 m.
7. *Canyons:* where 9 to 42 hectares and more drain through land that stands 8 to 42 m high and more, the bed lies up
   to 30 m deeper, worked out from the sea up, so that it always falls.
8. *The lake of the start* is pressed in: 70 m in radius, on the sunny side (+y), 580 m from the shore.

| What came out | |
|---|---|
| the top | 500 m high, 1,878 m from the nearest shore, 15.6 degrees high as seen over the lake |
| slopes, half of them under | 0.14 near the shore, 0.35 at the mountain's foot, 0.57 half way up, 0.64 at the top |
| ways from the start to the top that never climb more than one cube for two | nine, 1,960 to 3,170 m long; each shares 18 % of its length at most with any other |
| ways that need hands somewhere (45 degrees at most) | nine more, from 1,780 m |
| countries | needle wood 28 %, leaf wood 15, tundra 12, dry land 12, heath 10, bog 8, meadow 5, snow 4, rock 4, sand 1 |

So "several ways to the top" needs no work of its own: a mountain that rain has carved has them, along its ridges.

**From the map to cubes.** A column's height is the map's, smoothed between its places (cubic, so that no crease
shows), plus today's small noises: up to half a meter in the woods, up to 3 m on the mountain (A). A canyon is made
along the line from a place to the one its water runs to, by the distance from that line: a flat bed 4 to 12 m wide,
then walls that rise over 3 to 6 m with ledges a meter high (A). A brook runs in the bed, as wide as its water. For
each piece of land the lines near it are looked up once, not once for every column.

## 3. The steps

Each is a commit of its own; its check passes and the game plays. *Step 1 needs nothing from anybody and can start at
once.* The others begin when the base (L0) and the first three commits of the cut (L1) are in main.

1. **The tool and its map,** with a picture from above as a PNG (light from above and left; countries, brooks, the
   start, five ways) and a second one as seen from the start. *Checks, as tests:* all around there is sea at 2,300 m
   from the middle and land at 1,700; every brook reaches the sea and never climbs; the numbers of the table, within a
   tenth; at least four ways that share less than a quarter; the file is what the tool makes. **Then stop and show
   Simon three islands, from three numbers.** He picks one. From then on the number is fixed.
2. **The land of cubes stands on the map.** `TerrainGenerator.sampleClimate`, `columnFrom`, `sampleColumn` and
   `ColumnPlan.layGround` in `terrain.zig` ask the map; `continentality` becomes the distance to the shore. The choice
   of a seed goes. `max_terrain_height_z` rises from 192 to 560 m: `world_sim.restoreSavedChunks` goes by it. In the
   same commit `region_format_version` goes up (`world_sim.zig`), or an old world opens on the wrong land. *Check:*
   the single question (`sampleColumn`) and the whole chunk give the same block everywhere, as today's tests ask; the
   six levels of detail agree to within one coarse cube.
3. **The start** (`trailhead.zig`): the clearing at the lake near the sunny shore, looking over the water at the top.
   The landmarks of today (`landmarks.zig`) keep their lakes in the lowland and lose their mountains. *Check:* from
   1.6 m over the clearing the top is seen, and no cube of the land hides it.
4. **Countries** by warmth (the sunny side is the warm one) and wetness (one side of the island is the wet one), with
   noise in their borders: leaf wood, needle wood, meadow, dry land, tundra, and new a bog and a heath with rocks.
   High up needle wood, then rock, then snow: `treeLine` (74 m today) and `snowLine` (66 m) rise to about 230 and 330
   m (A), lower on the cold side. *Check:* who walks around along the shore meets at least six, each for 500 m or
   more.
5. **Canyons, cliffs and brooks** in cubes, as section 2 says. *Check:* the search of step 1 once more, now over the
   real cubes: at least four ways; none steeper than 45 degrees or with a step over a meter; one of them without
   hands.
6. **The far view.** The land has an end, so its coarsest cubes (10.7 m) can be loaded whole: 132 columns, while the
   loading picture shows, and kept (`streaming.zig`, `land.zig`). The finer rings go along with the player as today.
   The haze begins at a third of the view distance and ends the world at 486 to 1,946 m (`renderer.zig` 3484,
   `streaming.viewDistanceM`); it must let one see 4 km, and the setting then says how fine the land is. Its two
   numbers move into `shaders/distance_fog.zig` first (Charlie3 does that). *A trap:* a lake's water lies at a whole
   number of the coarsest cubes (`landmarks.water_step_z`), else it looks higher from afar than it is.
7. **Caves that open to the air,** high enough to crawl or to stand; today three meters of ground lie over each
   (`cave_cover`). *Check:* at least 20 mouths on the island (A), each with ground before it.
8. **What grows to eat** in each piece of 64 m, one function for whoever builds food.

*Files:* `tools/carve_island.zig` and the map; `terrain.zig`, `landmarks.zig`, `trailhead.zig`, `streaming.zig`,
`land.zig`, `voxel.zig`, `column_kernel.zig`, `kernels.zig`, `flora.zig`, `noise.zig`, `shaders/distance_fog.zig` in
the game's folder. A new step in `build.zig` is Alex's: ask on the board.

## 4. What could go wrong

- **The game gets slower or fatter.** Measure before step 2 and after each step: the time to build a column of each
  level, faces drawn from the start, the size of the kernels' wasm. More than a quarter over today: say so in the
  READY.
- **It is not the same everywhere.** Only plus, minus, times, division and square root give the same bits on every
  machine. The tool uses nothing else, and nobody but the tool carves.
- **Steep land is not walkable in cubes though its slope is right.** That is why step 5 searches again, over cubes.
- **The top cannot be seen through trees.** The clearing and the lake keep the view open; step 3 checks the land only,
  so look at the pictures too.
- **Whoever changes the rule later moves the land under what people have built.** So all of it is settled before the
  first players keep a world.

## 5. How it is handed in

As `robot_oft_plan.md` 7.4 says: commits on the agent's own branch, READY on the board with its checks' numbers, and
into main by Alex. No graphics card is needed for any step; the time of a frame on both cards and on the phone is
measured here. Two to three days of an agent's work, most of it in steps 2 and 5 (A).
