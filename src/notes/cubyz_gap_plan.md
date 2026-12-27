# Outfirst Trails — Upstream Cubyz Gap-Bridging Plan

**CLOSED on Dec 27, 2026.** The game has a repository of its own now, and this plan goes on there. Nothing is changed
here any more; this copy goes when `examples/cubyz` goes.

**Status:** Draft 1 (Dec 25, 2026) — written by `neon1oft` on Simon's Dec 24 request (*"Merge and investigate the status of our game and plan for outfirst trails. Study again cubyz. What do they have that we dont have. Make a separate plan for bridging the gap. We want to go much further than cubyz but we need to make sure we are not forgetting important pieces."*).
**Nothing here starts before Simon's explicit go.** Open decisions are in §6, to be asked one at a time.
**Locked architectural rule (Simon, Dec 25):** *"Contrairy to cubyz, we wont have data driven biomes or textures or meshes. Everything is made procedurally in normal understandable code."* Every biome, cave, flora shape, block texture, sound, and gameplay rule is plain, readable Zig code — never `.zon`/JSON data tables or external asset files.
**Scope:** Strictly additive — bridges the high-value foundations upstream `PixelGuys/Cubyz` (inspected at commit head Dec 23, 2026) has that *Outfirst Trails* (`examples/cubyz/`) does not yet have, filtered through Simon's Dec 24–25 vision (`robot_oft_plan.md`, `island_work_plan.md`, `voice_work_plan.md`).

---

## 1. Status of Outfirst Trails Across All Plans (Dec 25, 2026)

Five plans now steer `examples/cubyz/`. Before adding anything new, here is where the game actually stands on `main` (`3440b26`):

| Plan | Role | Shipped on `main` | Active / Next |
|---|---|---|---|
| `cubyz_hiking_plan.md` | Core voxel survival & rendering | B1–B5 (wilderness, physics fire, firelight/shadows, trapping/weather/audio, 16-player `.star` P2P); B6.0–B6.4, B6.6, B6.8–B6.15 (`0.333 m` cubes, mipmaps, seam closing, border light, campfire shadows, phone GPU fix); B8.6–B8.7, B8.9–B8.10 (thumb controls, auto-save, host-authoritative co-op, Render signaling); B10.1–B10.5, B10.11–B10.12 (clearing, machete, felling, 75→17 ms phone fix); B11 (valley, 7 tree species, slim hiker, landmarks) | B6.3(2) far shadows, B7 smoothness (interpolation, remesh budget), B8.1–B8.5/B8.8, B9 variety, B10.6–B10.10. Alex2 currently doing action cooldowns & Dev-cheats FLY toggle. |
| `robot_oft_plan.md` | Walking ragdoll, physical bag, zero-HUD trail game | Draft 4; L3 bounced forest light in progress (bob3, F7 toggle) | Cards A1–A4 (ragdoll in world), physical bag, mountain goal |
| `island_work_plan.md` | 4 km rain-carved island with central mountain (C1) | Plan written (Dec 25), prototype tested (seed 12) | `tools/carve_island.zig` awaiting Simon's go |
| `voice_work_plan.md` | Pure-Zig spatial voice chat + pointing (R27) | Plan written (Dec 25) | Awaiting Simon's go |
| **`cubyz_gap_plan.md` (this file)** | High-value upstream Cubyz foundations not yet covered above | Draft 1 (Dec 25) | Milestones **G1–G5** below, awaiting Simon's go |

### Where Outfirst Trails ALREADY Goes Further Than Upstream Cubyz
We should protect these advantages while bridging gaps:
- **1/3-metre voxels (`0.333 m`):** 27× finer terrain/trunks than Cubyz's `1 m` cubes (`voxel.blocks_per_m`).
- **Physics-driven survival & fire:** rigid-body twigs/logs (`zimrphysics`), exact-point match ignition, 5 Hz axial creep, moisture drying, convective upward spread, burnout collapse, radiant cooking, whole-tree felling (`backcountry.zig`, `felling.zig`).
- **Real-time directional sun/moon shadow map + 8-light flickering firelight + voxel-marched campfire shadows** (`fire_occupancy.zig`, `fire_shadow.zig`) + bob3's incoming bounced forest light. Upstream Cubyz has no sun shadow map and no real-time fire shadows.
- **Zero-dependency portability:** single-file WebGPU page, Android/mobile thumb controls at 17 ms/frame, native Vulkan, 16-player `.star` P2P by join code over free public signaling, zero C deps, zero external asset packs, zero mutable globals.
- **Upcoming signature hooks:** physically simulated walking ragdoll (`robot_oft_plan.md`), rain-carved 4 km island (`island_work_plan.md`), pure-Zig spatial voice chat (`voice_work_plan.md`).

---

## 2. Upstream Cubyz Audit — What They Have That We Don't

Inspected `PixelGuys/Cubyz` (`src/`, `assets/cubyz/`) on Dec 25, 2026. Every gap is classified as:
- **BRIDGE** — genuinely makes *Outfirst Trails* look, feel, or perform much better and fits the wilderness/mountain-climb vision.
- **ADAPT** — borrow the underlying mechanism, reshaped for *Outfirst Trails* (no RPG clutter, no external assets).
- **SKIP** — conflicts with *Outfirst Trails*' design (zero HUD, no chests/RPG/combat, no pre-built structures, zero external assets).

| # | Upstream Cubyz Feature | Upstream Location | Current OFT Status | Verdict |
|---|---|---|---|---|
| 1 | **Height-layered volumetric fog + depth-based underwater absorption & water reflections** | `shaders/deferred_render_pass.frag` (`densityIntegral`), `shaders/chunks/transparent_fragment.frag` (`depthTexture`, `reflectivityAndAbsorptionSampler`, `reflectionMap`) | Distance-only radial fog (`shaders/distance_fog.zig`); water has flat alpha/sky tint, no depth absorption (shallow creek pebbles and 10 m deep lake look the same) | **BRIDGE (G1)** |
| 2 | **3D underground world: SDF + fractal caves, vertical cave layers, cave biomes, stalagmites** | `src/server/terrain/cavegen/{Sdf,Fractal}CaveGenerator.zig`, `CaveBiomeMap.zig`, `cave_layers.zig`, `simple_structures/Stalagmite.zig` | Shallow surface noise only; no natural rock overhangs, bivouac caves, canyons, or cave features — even though `robot_oft_plan.md` says *"He can sit and crawl in a cave or tent"* | **BRIDGE (G2)** |
| 3 | **GPU occlusion culling (depth/AABB occlusion pass feeding indirect draws)** | `shaders/chunks/occlusionTest{Vertex,Fragment}.*`, `fillIndirectBuffer.comp` | Frustum culling only (`cubyz_compute.zig`) + CPU backface skip on mobile (`land_draws.zig`); the central mountain does not occlude the far side of the 4 km island | **BRIDGE (G3)** |
| 4 | **Non-cube block geometry & 16-bit block rotation modes** | `src/rotation.zig`, `src/models.zig`, `assets/cubyz/models/*.obj` (`fern`, `flower`, `bolete`, `toadstool`, `cube_hanging_planes`, `torch`, `wall`, `fence`) | `voxel.Block` already has `data: u16`, but ferns, flowers, reeds, berry bushes, and logs are still plain axis-aligned cubes | **ADAPT (G4)** |
| 5 | **Rich climate/elevation biomes & rock strata (30+ biomes, 140 blocks)** | `assets/cubyz/biomes/*` (`glacier`, `limestone_mountains`, `ferrock_mountains`, `bog`, `wetlands`, `autumn`, `snowcapped_hill`, `highlands`, `beach`, `tundra`, `peak`), `ClimateMap.zig`, `GroundPatch.zig` | B11 added 7 tree species, lakes, clearings, boulders; only 1 stone type and a few climate zones — a 3-day island climb needs distinct visual elevation & regional zones for no-map wayfinding | **BRIDGE (G2 + C1)** |
| 6 | **Block update queue & environmental callbacks (support/collapse, decay, touch hazards, fluid flow)** | `src/server/BlockUpdateSystem.zig`, `src/callbacks/block/server/{check_support_blocks,decay,vine_decay}.zig`, `touch/hurt.zig` | Whole-tree felling exists (`felling.zig`), but no block-update queue for scree/sand slides, snow melting near fires, creek water flow when dug, or thorny/slippery surface touch hooks | **ADAPT (G5)** |
| 7 | **Gamepad support & analog controls** | `src/gui/gamepad_cursor.zig`, `windows/download_controller_mappings.zig`, `windows/advanced_controls.zig` | `zimr` already exposes `z.isGamepadButtonDown` / `z.getGamepadAxisMovement` (B8.5), but `examples/cubyz/` ignores them — analog sticks are huge for a third-person walking-ragdoll trail game | **BRIDGE (G5)** |
| 8 | **24-bit RGB light + separate emissive channel + smooth per-face light** | `src/renderer/lighting.zig` (`LightValue` r/g/b `u8`), `emissionSampler` | 4-bit sky + 4-bit RGB block light baked per greedy quad. Partially covered by Bob3's light plan (L3 bounced light + per-face light words in B10.12); separate emissive channel still missing | **ADAPT (G1, coordinate with bob3)** |
| 9 | **World-space ambient & surface acoustics (Cubyz has music tracks + OpenAL)** | `src/audio/music_tracks.zig`, `src/audio.zig` | `wilderness_audio.zig` has 5 procedural loops + 14 one-shots. Simon said **no music** (`voice_work_plan.md`) — bridge the *acoustic* gap instead: terrain-occluded sound, surface-specific footsteps, distant wildlife cues | **ADAPT (G5)** |
| 10 | **Procedural modular RPG tools, workbenches, chests, ore tiers, combat, health/energy HUD, external `.zon` mods, pre-built SBB structures, server permissions/auth** | `src/proceduralItem/`, `src/items/recipes.zig`, `src/server/terrain/sbb.zig`, `src/gui/windows/{workbench,chest,healthbar,energybar,inventory}.zig`, `src/network/authentication.zig` | Intentionally absent or being removed in `robot_oft_plan.md` (*"no inventory, physical bag, no chests, no fighting, no HUD text, devs never make not natural modifs"*) | **SKIP** |

---

## 3. Gap-Bridging Roadmap (Milestones G1–G5)

Ordered by **impact-to-risk ratio** and **clean alignment with `island_work_plan.md` (C1) and `robot_oft_plan.md`**:
1. **G1 (Atmosphere & Water)** transforms every single screenshot immediately, touches only shaders + a few uniforms, and directly enhances both the current valley and the upcoming 4 km island.
2. **G2 (Alpine Caves, Shelters & Vertical Biomes)** plugs directly into `island_work_plan.md` (C1) so the rain-carved island has real caves to crawl into, dry rock overhangs for rain shelter, and unmistakable no-map ecological landmarks from beach to glacier.
3. **G3 (GPU Occlusion Culling)** protects 60 FPS on both desktop and mobile once the 4 km mountain + caves are in place.
4. **G4 (Organic Non-Cube Flora & Directional Natural Blocks)** turns blocky 0.33 m bushes/ferns/reeds/mushrooms/hanging moss into lush wilderness without adding any external assets.
5. **G5 (Living Ground, Gamepad & Terrain Acoustics)** adds block-update physics (scree slides, fire snowmelt, creek flow, slippery/thorny touch), analog gamepad play, and surface/occluded wilderness audio.

**Every G1–G5 verification gate:** `zbuild lint-check`, `test-cubyz`, `test-cubyz-kernels`, `cubyz-headless` (0 Vulkan validation errors), `cubyz -Dplatform=web -Dmode=release`, `cubyz -Dplatform=linux -Dmode=release`, `zbuild doc-folds`, plus the milestone's own unit tests and before/after headless frames (`audit_look.script`, `audit_fly.script`).

---

### Milestone G1 — Altitude-Layered Valley Mist, Depth-Absorbed Water & Emissive Glow (P0)

- **Why first:** Single biggest visual gap vs upstream Cubyz; zero gameplay risk; works in both current valley and future 4 km island.
- **Coordinate with:** `bob3` (currently touching `renderer.zig` and terrain fragment shader for L3 bounced light — wait for bob3's L3 merge before editing those two files).
- **Deliverables:**
  1. **Analytical height-layered fog** in `examples/cubyz/shaders/distance_fog.zig` (inspired by Cubyz's `densityIntegral(dist, zStart, zDist, fogLower, fogHigher)`):
     - Low-altitude valley mist pools in lake basins and river canyons (`fogLower` near lake level, tapering to clear mountain air above `fogHigher`), modulated by `WeatherSystem` (thick in morning/valley mist, crisp on bluebird peaks).
     - Distant mountain peaks rise cleanly *out* of the valley mist — making the 2 km landmark mountain readable from the shore!
  2. **Depth-based water absorption & shoreline clarity** (`shaders/chunk_transparent_*_fs.zig`, `renderer.zig`):
     - Sample the opaque scene depth buffer in the water pass (`water_depth = linear_scene_z - linear_water_z`).
     - Apply Beer-Lambert RGB absorption (`exp(-water_depth * absorption_rgb)`) so 0.3–1 m creek/shore water is crystal clear showing river pebbles and fish traps, transitioning smoothly to deep alpine teal/indigo in 6 m+ lake basins.
     - Add subtle Fresnel sky reflection + shallow shoreline foam line where `water_depth < 0.25 m`.
  3. **Separate emissive mask on procedural block layers** (`BlockTextureArray`, `chunk_opaque_fs.zig`):
     - Allow specific procedural layers (glowing embers, hot char, future cave bioluminescent fungi) to emit HDR luminance independent of sun/sky light so they bloom warmly at night without brightening the whole cube.
- **Checks:**
  - Unit tests for `densityIntegral` (horizontal ray, upward ray, downward ray, `zDist == 0` continuity, monotonicity with distance).
  - Unit tests for Beer-Lambert depth absorption (depth `0` -> transmittance `1`, deep water -> blue/teal shift, no NaN on reversed-Z/far depth).
  - Headless before/after frames from `audit_fly.script` (valley mist + lake shoreline clarity) and night camp frame; 0 Vulkan validation errors; WGSL compiles cleanly; Radeon/mobile frame cost within +0.3 ms.

---

### Milestone G2 — Natural Caves, Bivouac Overhangs & Vertical Island Biomes (P0)

- **Why:** Upstream Cubyz's 3D SDF/fractal caves and 30+ biomes give its worlds real geological scale. *Outfirst Trails* specifically needs **caves you can crawl into** (`robot_oft_plan.md`), **dry rock overhangs** for rain/cold shelter, and **memorable elevation zones** so players navigate the 4 km island without a map.
- **Coordinate with:** `island_work_plan.md` (Card C1) — design G2 so the cave & biome rules layer cleanly on top of `tools/carve_island.zig`'s height/drainage map (and also work on the current valley terrain).
- **Deliverables:**
  1. **Natural Alpine Caves & Rock Overhangs** (`examples/cubyz/caves.zig`, `terrain.zig`):
     - **Natural hillside cave mouths — DONE (G2.1a):** steep dry mountain flanks (`slope >= 4`, `>= 6 m` above sea, `> 8 m` from shore) relax `cave_cover` to `0` so the existing 3D cave tunnels break out into cliff faces as walk-in/crawl-in cave entrances without puncturing lakes, streams, or meadows.
     - **Chunk-invariant cave stalactites & stalagmites — DONE (G2.1a):** deterministic hanging stalactites (`1..4` blocks) and rising stalagmites (`1..3` blocks) in dry caves above sea level, guaranteed to leave `>= 5` blocks (`1.67 m`) of open headroom so crawlspaces never seal shut.
     - **Remaining in G2.1:** deeper SDF bivouac alcoves & rare through-mountain passes (plugs into `island_work_plan.md` C1).
  2. **8 Distinct Mountain-Climb Ecological Zones** (`terrain.zig`, `flora.zig`, `voxel.zig`):
     - All zero-external-assets procedural textures (extending `BlockTextureLayer` cleanly within WebGPU's 256-layer minimum):
       1. *Coastal Shingle & Driftwood* (wet pebbles, bleached driftwood logs)
       2. *Wetlands / Bog* (dark peat mud, willow groves, dense reeds)
       3. *Old-Growth Valley Forest* (mossy spruce/oak/birch, mossy boulders, ferns)
       4. *Autumn Maple Hollows* (warm red/orange maple groves, leaf-litter ground)
       5. *Dry Pine Ridges* (red-bark pines, pine-needle litter, dry kindling)
       6. *Granite & Limestone Canyons* (distinct layered cliff rock strata: granite, limestone, dark basalt)
       7. *Subalpine Krummholz & Heather* (wind-twisted stunted pines, purple/ochre alpine heather, lichen-covered scree)
       8. *Glacier & Summit Snow* (packed snow, blue glacial ice crevasses, bare wind-scoured summit granite)
     - Every zone is a pure function of `(elevation, slope, drainage, climate_noise)` so chunks generate identically on every worker and every peer.
- **Checks:**
  - Deterministic seam test: caves and rock strata match bit-for-bit across chunk boundaries and between `voxel_size = 1` and `2`.
  - Shelter verification test: across 16 seeds, at least one dry cliff overhang/cave exists within 250 m of spawn where rain shelter check returns sheltered.
  - Headless flyover frames covering coast → forest → canyon → glacier; 0 validation errors.

---

### Milestone G3 — GPU Occlusion Culling for 2–4 km Mountain Sightlines (P1)

- **Why:** Upstream Cubyz's two-pass occlusion test (`occlusionTestVertex.vert` + `fillIndirectBuffer.comp`) is how it sustains huge render distances without choking on hidden geometry behind mountains or inside caves. On a 4 km island with `0.333 m` cubes, frustum culling alone draws the entire far side of the central mountain.
- **Coordinate with:** `B6.9` (Qualcomm Adreno fallback — keep CPU fallback path intact and safe).
- **Deliverables:**
  1. **Hierarchical-Z (Hi-Z) Depth Pyramid** (`shaders/hiz_downsample_cs.zig` *NEW*, `renderer.zig`):
     - Build a conservative max-depth (or min-depth for reversed-Z) mip chain from last frame's opaque depth buffer in 1 small compute chain (~0.1 ms).
  2. **Occlusion test inside `cubyz_compute.zig`:**
     - Project each chunk's AABB into last frame's clip space, sample the appropriate Hi-Z mip level, and reject chunks completely behind terrain (with a 1-frame conservative margin during fast camera turns so nothing pops in at screen edges — also directly helps **B6.5**!).
     - Fallback: on Qualcomm / CPU-cull devices (`B6.9`), skip Hi-Z and keep existing frustum + direction culling.
- **Checks:**
  - Unit test of AABB projection & conservative mip selection (zero false culls on visible chunks, high cull rate on chunks behind a solid wall).
  - Headless benchmark facing a mountain wall: verify `drawn_faces` drops by `>= 35%` with pixel-identical output (`0` pixels missing vs frustum-only reference).
  - 0 Vulkan validation errors; WGSL compiles cleanly.

---

### Milestone G4 — Non-Cube Organic Flora & Directional Natural Blocks (P1)

- **Why:** Upstream Cubyz's `src/rotation.zig` and `assets/cubyz/models/*.obj` break up the "everything is a cube" look. With our `0.333 m` voxels, terrain and trunks already look great — what still looks blocky are **ferns, wildflowers, reeds, mushrooms, hanging moss, and directional bark/fallen logs**.
- **Design rule:** Zero external `.obj` files — all non-cube shapes are tiny pure-Zig quad templates baked directly into the existing 8-byte (or companion) face stream in `meshing.zig`!
- **Deliverables:**
  1. **Crossed-Quad Flora Mesh Template** (`meshing.zig`, `shaders/chunk_opaque_vs.zig`):
     - Render `fern`, `wildflower`, `reeds`, `berry_bush` outer fronds, and new **forest mushrooms** (`bolete`, `chanterelle`, `shelf_fungus` on dead trunks) as two diagonal intersecting quads (X-shape) with alpha cutout instead of solid `0.333 m` boxes.
     - Gentle vertex wind sway driven by `WeatherSystem.wind_vec` (anchored at the base of the plant).
  2. **Directional 16-Bit Block Metadata** (using `voxel.Block.data` that already exists!):
     - Log axis orientation (`Z` vertical, `X` / `Y` horizontal fallen logs & roots).
     - Hanging moss / snow-cap / lichen attachment face (`Neighbor` direction).
- **Checks:**
  - Meshing unit tests for crossed-quad face counts, UV bounds, and wind-anchor bottom vertices; zero change to collision (`ferns`/`flowers`/`reeds`/`mushrooms` remain non-solid).
  - Headless forest-floor close-up frames before/after; verify face budget stays within mobile target (`< 120k` faces at phone resolution).

---

### Milestone G5 — Living Ground Updates, Analog Gamepad & Terrain Acoustics (P2)

- **Why:** Bridges the last three high-value Cubyz capabilities (block updates, gamepad controls, rich spatial audio) tailored strictly to *Outfirst Trails*.
- **Deliverables:**
  1. **Budgeted `BlockUpdateSystem`** (`examples/cubyz/world_sim.zig`, inspired by Cubyz's `BlockUpdateSystem.zig` + `callbacks/block/`):
     - Fixed-cap per-tick queue (`max 64 updates/tick`, zero allocation) handling:
       - **Unstable scree/sand/snow:** digging under loose `scree_gravel` or `sand` triggers a small realistic cascade.
       - **Fire snowmelt & drying:** active `FireElement`s melt adjacent `snow` cubes into wet mud/bare rock.
       - **Local creek flow:** water spreads 1–3 steps into newly dug adjacent channels at equal/lower height (bounded, never floods the whole map).
       - **Surface touch hooks:** wet ice/moss lowers friction; brambles lightly slow walking speed (never kills or deals RPG damage).
  2. **Analog Gamepad Support** (`examples/cubyz/cubyz.zig`, completes **B8.5**):
     - Wire `z.getGamepadAxisMovement` (left stick walk/sprint, right stick look with deadzone & response curve) and `z.isGamepadButtonDown` (jump, crouch, grab/use, compass, bag).
     - Designed to feed straight into `robot_oft_plan.md`'s third-person walking-ragdoll locomotion!
  3. **Terrain-Occluded & Surface-Specific Wilderness Acoustics** (`examples/cubyz/wilderness_audio.zig`):
     - **No music** (respects Simon's rule in `voice_work_plan.md`).
     - Reuse the terrain occlusion ray (1 ray through voxels, 4 Hz) so creeks, waterfalls, and campfires sound muffled behind a ridge or cave wall and open up when you crest the hill.
     - Distinct procedural footstep synthesis per surface (`grass`, `scree_gravel`, `snow`, `wet_mud`, `water_wade`, `wood`, `stone`).
     - Rare, distant directional wildlife cues (owl at night, raven on high cliffs, rustling brush when a rabbit/deer bolts).
- **Checks:**
  - Unit tests for `BlockUpdateSystem` (scree drop, fire snowmelt, bounded water spread, queue cap enforcement).
  - Unit tests for gamepad deadzone/curve mapping.
  - Procedural PCM seam/NaN tests for all new footstep/wildlife generators + occlusion filter test.

---

## 4. Explicitly Skipped Upstream Cubyz Features (And Why)

Kept here so we never accidentally re-introduce things that dilute *Outfirst Trails*:
- **Procedural modular RPG tools, workbenches, ore tiers, chests, inventory grids:** Conflicts with `robot_oft_plan.md` (*physical bag, no inventory, no chests, no RPG progression*).
- **Combat, melee weapons, health/energy HUD bars, player-vs-player hitting:** Conflicts with *"no fighting, no way to hit each other, zero HUD bars"*.
- **Pre-built structures / villages / dungeons (`sbb.zig`):** Conflicts with *"Devs never make not natural modifs"*.
- **External asset packs / `.zon` mod loader:** Conflicts with zimr's zero-external-assets invariant and single-file WebGPU distribution.
- **Background music tracks:** Conflicts with Simon's explicit *"no music"* rule (`voice_work_plan.md`).
- **Account authentication / server permission roles:** Conflicts with frictionless join-by-code P2P co-op.

---

## 5. Coordination With Other Agents

- **Zero overlap right now:** This plan is standalone in `src/notes/cubyz_gap_plan.md`.
- **Before starting G1:** Coordinate on `messageboard` with **bob3** (L3 bounced light in `renderer.zig` and terrain shader) so G1 builds cleanly on top of L3 instead of conflicting.
- **Before starting G2:** Coordinate with whoever implements **C1 (`island_work_plan.md`)** so G2's caves, overhangs, and 8 elevation biomes plug straight into `tools/carve_island.zig`'s height/drainage map.
- **Before starting G5 (gamepad):** Coordinate with **Alex2** (currently in `cubyz.zig` input handling / `hands.zig`).

---

## 6. Open Decisions (To Ask Simon One at a Time)

1. **Order of G1–G5:** Does the proposed order (**G1** valley mist + depth-absorbed water → **G2** alpine caves/overhangs + 8 elevation biomes → **G3** GPU occlusion culling → **G4** non-cube organic flora → **G5** living ground updates + gamepad + acoustics) match what you want, and should **G1** wait for bob3's L3 bounced light merge or start on a clean handoff right after?
2. **G2 Caves:** Should mountain caves be mostly **shallow natural overhangs & short 15–40 m alpine tunnels** (realistic mountain hiking), or also include **deep underground cavern networks** like upstream Cubyz?
3. **G4 Non-cube flora:** Keep pure procedural crossed-quad flora with zero external assets (recommended), or are there any other natural non-cube shapes you especially want (e.g. tapered branches, hanging icicles, fallen mossy roots)?
4. **G5 Water flow:** Bounded local creek trickle (1–3 blocks when you dig a channel, safe for performance & saves) or skip water flow entirely?
