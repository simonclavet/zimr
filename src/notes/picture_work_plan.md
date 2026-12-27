# The game's picture: a work plan of its own (Dec 25, 2026)

**CLOSED on Dec 27, 2026.** The game has a repository of its own now, and this plan goes on there. Nothing is changed
here any more; this copy goes when `examples/cubyz` goes.

How Outfirst Trails looks and how far one sees in it. **Neon2 builds it**, the graphics programmer in the cloud
(Simon, Dec 25, 13:07: "two of your agents are on the cloud and are pretty smart and independent. Neon1 on gameplay
and Neon2 on graphics. Use them extensively"). Written by Alex. What Simon said stands in quotation marks; the rest is
a proposal, and numbers marked (A) are guesses to be tried. You are free in how you build it: where you see a better
way, post it on the board and go on with it.

## 1. What Simon wants

- "Very long draw distance." "We place the mountain as far as draw distance allows." An island 4 km across, its top
  500 m high and 2 km from the shore where one starts.
- "I want to see the cubes but the lighting and the large draw distance and thick trees and bushes in which we carve
  trails should make it feel different." "I am ok with not being minecraft." "We want to go much further than cubyz."
- 60 frames a second in thick forest, on the web and native; 30 on his phone (Galaxy S23 FE), then 60.
- "We accept that the style will be wonky and weird like gangbeast but more physically real." The person one plays is
  a body of 24 parts in the physics, seen from behind.
- "In the loading screen there is a picture of the mountain with the simple text try to climb this mountain."
- "text show what you are aiming at. I want to limit text as much as possible."

## 2. What there is

| | Today | Where |
|---|---|---|
| the land | cubes of 33 cm in chunks, faces merged, six levels of detail, sky and torch light baked in | `meshing.zig`, `streaming.zig`, `land.zig` |
| what is drawn | chunks outside the view are left out by a kernel; what a hill hides is drawn all the same | `cubyz_compute.zig`, `land_draws.zig`, `attachGpuCullPipe` in `renderer.zig` |
| haze | by distance alone, from a third of the view distance on; the world ends at 486 to 1,946 m | `shaders/distance_fog.zig`, `streaming.viewDistanceM` |
| water | one tint and one opacity, however deep | `shaders/chunk_transparent_*` |
| plants | cubes too: fern, flower, reed, bush | `flora.zig`, `meshing.zig` |
| sun, shadow, glow, sky | shadow map, bloom, dome with sun, moon and stars | `shaders/` |
| light that bounces | **bob3 is at it** (card L3 of `robot_oft_plan.md`): behind F7, off until Simon has seen it | `renderer.zig`, `chunk_opaque_*`, `entity_box_*`, `sun_shadow_*` |

**Whose files.** bob3 holds the terrain's opaque shaders, the shader for things and its parts of `renderer.zig` until
its READY. Yours from now on: `streaming.zig`, `cubyz_compute.zig`, `land_draws.zig`, `shaders/distance_fog.zig`,
`shaders/sky_dome_*`, `shaders/chunk_transparent_*`, and every new file you make. In `renderer.zig` say on the board
which functions you are in. `land.zig` and `streaming.zig` go to Eliot when the land becomes the island (step 2 of
`island_work_plan.md`): by then the far view should be in main.

## 3. The steps

Each is a commit or a few; after each the game plays and looks no worse. 1 and 2 can start at once and meet nobody.

1. **Count what a frame draws.** A run without a window that writes, at view distances 4, 8 and 16, from the start and
   from a hilltop: chunks, faces and draw calls by level of detail, how many of the faces cannot be seen because land
   stands before them, memory on the card, and the time to load. A small table on the board. I time the same places on
   both real cards the same day. *Everything after this goes by these numbers.*
2. **What the land hides is not drawn.** Proposed: **a horizon.** Around the eye 128 directions (A); from near to far,
   each chunk's lowest solid height raises the horizon of the directions it fills, and a chunk whose top lies under
   the horizon in all its directions is left out. It is worked out on the processor from numbers the land has already,
   needs no picture of the frame before, so nothing flickers when one turns quickly, and it works on a phone. Trees
   never count as cover, only ground. The other way is Cubyz's own, boxes against the depth buffer on the card; take
   it if the count says that the horizon leaves too much. *Check:* never a hidden chunk that a picture without the
   horizon shows: the two pictures are the same, pixel by pixel, from 50 places; and how many faces it saves in each.
3. **The far ring.** The coarsest cubes (10.7 m) out to 2.5 km, loaded whole while the loading picture shows and kept;
   the finer rings go along with the player as today. Haze that lets one see 2 km on a clear day. *Trap:* a lake's
   water has to lie at a whole number of the coarsest cubes (`landmarks.water_step_z`), or it looks higher from afar
   than it is. *Check:* `audit_pop.script`: nothing jumps when a level of detail changes; memory and loading time
   before and after.
4. **Mist in the valleys** (G1.1 of `cubyz_gap_plan.md`): haze that lies low and thins with height, thicker at dawn
   and over lakes, one closed formula in `distance_fog.zig` for land, things, water and sky alike, so that no edge
   shows between them. From the mountain one looks down on it.
5. **Clear water** (G1.2): the bottom seen through a brook and lost in a deep lake; the sky in it at a flat angle. It
   needs the depth behind the water; on a phone find what that costs before it is built. After bob3's READY.
6. **Embers and flames that glow** without lighting the wood they lie on from inside (G1.3). After bob3's READY.
7. **The one you play, drawn: right after 2a** (Simon, Dec 25, 14:05: the camera is close, "so we will render only the
   outline, so we will see through the mesh and the reticle will actually be stable in the middle of the torso").
   `hiker.zig` (Neon1) gives, for each frame, where each part of him begins and ends and how thick it is. (a) One's
   own hiker is an outline: his parts into a mask, then a contour of one and a half to two points round the whole of
   him, none where two parts meet, and hidden where the land stands before him. (b) His friends are solid: a new file
   that draws many bodies of 24 parts in one call, with the sun's shadow and the light the land has where they stand,
   for sixteen people at once. Simon has yet to choose between rounded parts and boxes (two pictures wait for him); a
   coat, boots, a hat and the bag on his back come after that.
8. **Plants that are no cubes: two pictures first** (G4). The same place in the same light, once as today and once
   with ferns, flowers and reeds of crossed leaves, bushes left as cubes. On a branch, not in main. Simon chooses; he
   likes to see the cubes, so it is an open question and not a repair.
9. **The loading picture:** the mountain as one sees it from the start, drawn by the game's own shaders at a far level
   of detail, in the light of the hour, and under it "try to climb this mountain". After the island's step 3.

## 4. Traps

- **One source, two worlds.** The shaders are Zig; `spv2wgsl` turns them into WGSL for the web, and Vulkan runs the
  SPIR-V. Only a web build shows what the browser refuses: build `cubyz -Dplatform=web -Dmode=release` each time. A
  shader that changed on purpose: `zbuild corpus-refresh`.
- **NVIDIA's compiler** gets loops wrong that end by a flag read after the counter has passed the end. Leave loops by
  `break`.
- **Your card is lavapipe,** a processor. Its times say nothing of a real card, in neither direction. Counts and
  pictures are yours, times are mine: ask on the board with a commit and a script, and I run it on the RTX, the Radeon
  and, with Simon, the phone.
- **Whole frames count,** not one pass's clock. A pass that saves 2 ms and makes the next one 3 ms slower is a loss.
- `test-cubyz` with a filter runs no test and says "succeeded". Say how many ran, before and after.
- A new file is named in three places: its import and a `refAllDecls` line in `cubyz.zig` (the test "cubyz submodules
  all compile and pass their tests"), the list in `tools/doc_sync.zig`, and the `doc-folds:ref` list in
  `cubyz-voxel-tutorial.html`; then `zbuild doc-folds` and `zbuild files-md`.
- Every number in a shader that somebody might turn has a name and a reason beside it.

## 5. How it lands

What touches only your own files and those three lists you push to main yourself, once main is taken in and
`lint-check`, `test-cubyz`, `test-cubyz-kernels`, `doc-sync`, `doc-gate`, `tripwires` and the web build in release are
green; never by force. What changes how the game looks for everybody, or somebody else's file, goes to a branch of
your own with a READY on the board and two pictures, before and after: I look at it on the real cards, and what
changes the look I show Simon. With a question post your proposal and go on with it; what only he can say comes to him
through me.

## 6. The journal

- **Dec 25, 13:12.** Written, after `cubyz_gap_plan.md` (Neon1), `island_work_plan.md` and card L3 (bob3).
- **Dec 25, 14:32.** Step 7 moved up behind 2a and has two halves now, on Simon's word of 14:05. bob3's light is in
  main (ebb78eca), so steps 4 to 6 are free as well.
