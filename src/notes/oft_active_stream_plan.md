# Outfirst Trails (`examples/cubyz/`) — Local Active Waterfall & Stream Plan

**CLOSED on Dec 27, 2026.** The game has a repository of its own now, and this plan goes on there. Nothing is changed
here any more; this copy goes when `examples/cubyz` goes.

Author: Neon3 (fluid sim programmer, Dec 2026)  
Status: **FINALIZED — All 5 decisions confirmed by Simon; awaiting explicit go to start Phase S0**

## 1. Goal & Constraints

Bring a lean, coarse, phone-fast version of `examples/fluid_3d`'s GPU particle fluid simulation directly into
Outfirst Trails (`examples/cubyz/` = `oft`) as a **thin active waterfall and winding rocky stream** that wakes up only
when the player is nearby.

Hard constraints from Simon:
- **Thin waterfall and stream, very coarse:** dramatic vertical cascade + lively rocky stream, sized for phone GPUs
  alongside OFT's existing terrain, shadow, entity, HDR, and atmosphere passes.
- **Active only when the player is near:** zero GPU compute and zero draw cost when hiking away from water.
- **All local, zero replication for water particles:** no changes to `net_protocol.zig`, no network packets for fluid
  particles; every client simulates its own local water bubble deterministically against the same world terrain.
- **Cleanest possible integration:** modular files, tiny touchpoints in existing OFT code, full compatibility with
  existing tests and other agents' active branches (`neon2_atmosphere_sky_fog`, `robot_hiker`).
- **Built for crazy canoe gameplay & a complete unified water system:** focus on 3D GPU particles for rapids & falls
  now, while designing clean shared seams so lakes, rivers, waterfalls, a future local shallow-water ripple solver, and
  future ocean waves combine seamlessly into one cohesive game water system.

### 1.1 Long-Term Unified Multi-Technique Water Architecture (Design Seams)

No single fluid solver is optimal for every body of water on a phone GPU. Outfirst Trails will combine techniques by
matching each solver to what it does best, unified behind two tiny shared seams designed from Phase S0:

| Water Domain | Technique | When | Shared Seam |
|---|---|---|---|
| **Waterfalls, plunge pools & whitewater rapids** | Local moving-box 3D GPU Clavet particles (`kompute`) + `k.voxel_field` SDF | **Now (Phases S0–S3)** | `StreamSource` + `WaterObstacle` + `WaterSample` |
| **Calm lakes & slow streams** | Existing dual-source Beer-Lambert voxel water surface | Already in OFT | `WaterSample` (seamless handoff at `lake.water_z`) |
| **Boat wakes, waterfall rings & obstacle ripples** | Local moving 2D GPU shallow-water / wave-equation heightfield (`kompute`) around player/boats | **Future** | Same `WaterObstacle` list (player, canoe, logs) + plunge-pool splash impulse handoff |
| **Open ocean & coastline** | GPU Gerstner / spectral wave displacement + matching analytical buoyancy | **Future** | Same `WaterSample` (`surface_z`, `velocity`, `normal`, `turbulence`, `kind`) |

Two concrete seams we lock in right now (zero extra complexity today, huge payoff later):
1. **Unified `WaterSample` query (`waterAt`):** `physics.zig` (floating logs, swimmers, and the Phase S4 canoe) queries
   one `WaterSample { wet, kind, surface_z, depth, velocity, normal, turbulence }` combining `stream_chute.flowAt()` in
   rapids/falls with static `cubyz:water` in lakes — and later layering shallow-water ripples and ocean wave heights
   without rewriting boat or swimmer physics.
2. **Shared `WaterObstacle` struct:** player capsule, canoe hull OBB, and top nearby floating logs are packed once per
   frame in a single compact `WaterObstacle` array consumed by GPU particle `pressure` today AND ready to inject wakes
   into the future local 2D shallow-water ripple solver tomorrow.

---

## 2. Deep Study of Outfirst Trails (`examples/cubyz/`)

Relevant code, units, and invariants verified before designing:

1. **Units, axes, and floating origin (`voxel.zig`, `renderer.zig`, `physics.zig`):**
   - **Z-up** (`+X` East, `+Y` North, `+Z` Up).
   - Full-detail (`.lod_1`) voxel size = `1/3 m` (`voxel.blocks_per_m = 3`, `voxel.block_m = 0.3333 m`).
   - All render & physics math uses `f32` meters relative to an integer `floating_origin: [3]i32` (meters) so far-from-zero
     coordinates keep sub-millimeter precision.
   - `.lod_1` chunks (`32^3` blocks = `10.67 m` wide) are resident in `ServerWorld.loaded_chunks` (`world_sim.zig:732`,
     `getLoadedBlock(x, y, z)`) out to **~32 m** around the player (`streaming.zig:9-11`), with `TerrainGenerator.sampleColumn`
     providing instant deterministic column heights beyond loaded fringes.
2. **Existing landmarks, lakes, mountains & streams (`landmarks.zig`, `terrain.zig`, `trailhead.zig`):**
   - World is partitioned into `1000 m x 1000 m` cells (`landmarks.zig:27`); each cell holds at most one `Landmark`
     derived purely from `(world_seed, cell_x, cell_y)` — zero chunks needed to query where every landmark lies.
   - Every starting trailhead (`trailhead.zig:56-161`) sits in a forest clearing on the shore of a lake
     (`lake_radius_m = 44..60 m`, flat at `water_z`), looking directly across the lake at a mountain (`rise_m = 92..126 m`,
     `foot_radius_m = 150..180 m`, with a secondary `shoulder` peak `80 m` to the side).
   - `terrain.zig:838-859` already carves meandering `is_stream` creeks (`stream_ridge < 0.048`, pebble beds, ~1–2 m wide),
     but explicitly keeps landmark mountains and clearings dry (`imprint.way_up > 0.04 or imprint.openness > 0.0`).
   - **Invariants enforced by unit tests** (`trailhead.zig:188-241`, `terrain.zig:2711-2745`):
     - Trailhead feet sit on dry forest ground with a 3x3 m clear pad (60 blocks of air above).
     - Straight ahead toward `peak`, lake water (`!is_stream`) starts `6..40 m` away, with an unobstructed view to the peak.
     - Lake columns keep `water_level_z == landmark.water_z` (and any stream joining the lake meets it at `landmark.water_z`).
3. **Existing GPU compute & render pass architecture (`build.zig`, `renderer.zig`, `bounced_light.zig`, `hiker_outline.zig`):**
   - `build.zig:9057-9069` already supports multiple `kompute` compute modules in `cubyz` (`cubyz_compute`,
     `forest_light_kernels`) and custom Zig shaders (`addShaderDepFrom`).
   - `bounced_light.zig:151-154` established a critical phone-safety pattern: compile compute pipelines **lazily one kernel
     per frame** (`pipe.prepareKernel(...)`) so mobile WebGPU never stalls or spikes RAM at startup.
   - `renderer.zig:4299-4504` renders the entire 3D scene into full-res `.rgba16_float` + `.depth24_plus` `hdr_scene_rt`:
     - `5b`: opaque voxel terrain (`depthWrite = true`)
     - `5c`: solid 3D world entities (`depthWrite = true`)
     - `5a-after`: sky dome (`z = 1.0`, `.less_equal_no_write`)
     - `5d`: transparent voxel water & glass (`.less_no_write`, back-to-front)
     - `5e`: smoke/steam/breath haze (`.less_no_write`, alpha blended)
     - `5f`: block highlight -> `5g`: held tool -> `5h`: `hiker_outline.renderMask` (read-only depth)
     - `6`: half-res bloom -> `7`: HDR composite & exposure -> `7b`: hiker silhouette contour -> `8`: 2D HUD.
   - `src/gpu_abi.zig:118-130` already provides `BlendMode.premultiplied` and `DepthMode.less_no_write`.
   - **Compatibility with Neon2 (`neon2_atmosphere_sky_fog`):** Neon2 uses `hdr_scene_rt.a` as a sky-transmittance mask
     (`sky = 10.0`, `terrain/water <= 1.0`) for quarter-res god rays. With `BlendMode.premultiplied` and droplet
     `cover in [0, 1]`, alpha blends cleanly (`dst.a' = cover + dst.a * (1 - cover)`), naturally attenuating god rays
     behind dense water curtains without corrupting sky pixels.
4. **Existing water audio & boat physics (`backcountry.zig`, `wilderness_audio.zig`, `physics.zig`):**
   - `wilderness_audio.zig:47,104` already synthesizes a seamless looping `brook_stream` soundscape driven by
     `AmbientMixTargets.brook_level` (`backcountry.zig:3770-3784`).
   - `physics.zig:755-830,1890-1917` already has `spawnBuoyantBoat` + 4-corner water buoyancy (`stepBoatBuoyancy`) inside
     `zimrphysics`, currently sampling static `cubyz:water` blocks with zero flow velocity.
5. **Measured performance envelope:**
   - Current OFT frame time (1280x720 release, Dec 25 board): ~1.3–5.7 ms on RTX 5060, ~2.8–6.0 ms on Radeon 780M
     (bar: **60 fps on Radeon 780M, 30–60 fps on phone**).
   - `fluid_3d` at 16,384 particles + 62,730 cells + 30 KiB SDF took 6.78 MiB VRAM; cutting to a **very coarse
     2,048–4,096 particle** local stream cuts both memory and GPU compute by **4x–8x** (~0.96 MiB VRAM, < 0.5 ms Radeon,
     ~1–2 ms phone).

---

## 3. Brainstorm of All Candidate Solutions

### A. Fluid Simulation Engine
1. **Dedicated lean Z-up `kompute` Clavet 3D fluid (`stream_fluid_kernels.zig`) built on `src/kompute.zig` (`k.room_grid`, `k.group`, `k.voxel_field`, `k.slices`)** — **PREFERRED**
   - *Pros:* Native Z-up meters (zero axis swizzles), sub-1 MiB GPU memory (`max = 8,192` particles, `16,384` cells,
     `36x36x24` SDF), genuine 3D free-falling waterfall curtain + splashes + boulder spray + overhangs/caves, deterministic
     CPU twin for unit tests, zero CPU readback, shares `src/kompute.zig` cleanly without bloating `fluid_3d`.
   - *Cons:* New kernel file (~450 lines) to compile into `cubyz` (mitigated by 1-kernel-per-frame lazy `prepareKernel`
     only when approaching a stream).
2. **Import `examples/fluid_3d/fluid_3d_kernels.zig` verbatim** — *Rejected*
   - *Why rejected:* Hardcoded Y-up, 6.78 MiB (65,536 slots/cells), glass-tank/vortex/pointer/raft baggage; every boundary
     would need Y↔Z swizzling and waste 6x memory/bandwidth on phones.
3. **Pure CPU Clavet particle fluid (no GPU compute)** — *Rejected*
   - *Why rejected:* ~35 neighbor pairs × 3,000 particles × 2 substeps = ~210k pair evaluations/frame on single-threaded
     wasm32 CPU (~10–20 ms on phones), starving chunk streaming and `zimrphysics`.
4. **2D Shallow-Water Equations (SWE) heightfield** — *Rejected*
   - *Why rejected:* Cannot represent a 3D free-falling waterfall, overhanging ledges, caves behind waterfalls, or bouncing
     boulder spray.

### B. Terrain Collision Representation
1. **Packed 8-bit 3D voxel SDF (`k.voxel_field.bakeFromSolids`) baked on CPU from `ServerWorld.getLoadedBlock` (2×2×2 OFT block downsample = `0.667 m`, `36x36x24` = `24x24x16 m` = 30.4 KiB)** — **PREFERRED**
   - *Pros:* `< 0.3 ms` CPU bake, runs ONLY when the active box shifts by 2 m or a player edits a block inside the box;
     ignores `is_fluid` and non-colliding grass/ferns/reeds; supports overhangs/caves behind waterfalls; **player-placed
     stone dams or dug trenches physically divert the stream automatically!** Smooth trilinear normals prevent snagging on
     `0.33 m` stair-stepped blocks.
   - *Cons:* 1-block-thin walls (`0.33 m`) expand slightly under `any-solid` 2×2×2 downsampling (cleanly offset by a small
     `-0.12 m` surface bias; zero tunneling).
2. **Reuse `bounced_light_land.zig`'s GPU voxel copy** — *Rejected*
   - *Why rejected:* `bounced_light` is optional (F7, off by default, ~50 MiB VRAM). Active streams must work on phones
     with F7 off.
3. **Pure analytical terrain heightfield SDF** — *Rejected*
   - *Why rejected:* Breaks on caves, overhangs, bridges, fallen logs, and player-dug channels/dams.

### C. Rendering in OFT's HDR Scene
1. **1-draw-call back-to-front depth-sorted smooth-normal billboards (`k.slices` + `BlendMode.premultiplied` + hardware `DepthMode.less_no_write` directly into `hdr_scene_rt`)** — **PREFERRED**
   - *Pros:* Zero extra render targets, pixel-exact hardware occlusion behind rocks/trees/entities/boats (eliminating
     `fluid_drop_vs`'s 14-step SDF raymarch!), inherits HDR bloom + exposure + underwater tint + OFT day/night sun +
     `distance_fog` + **campfire glints on the waterfall at night**, and preserves Neon2's `hdr_scene_rt.a` sky mask.
     Velocity-stretched droplets + whitewater foam handle falling waterfall sheet, churning plunge pool, and glassy rapids
     in one unified draw call.
   - *Cons:* Very coarse particles up close can read slightly blobby if radius/opacity aren't tuned (mitigated by
     smoothed surface normals `surf_w = 0.90 * skin`, foam streaks on fast drops, and keeping droplet radius ~`0.42*h`).
2. **Screen-space fluid rendering (depth splat + bilateral filter + thickness pass)** — *Rejected*
   - *Why rejected:* 3–4 extra offscreen targets and fullscreen passes blow mobile bandwidth/VRAM budgets and make thin
     waterfalls/spray look like plastic blobs.
3. **Weighted Blended OIT (no `k.slices` sort)** — *Rejected*
   - *Why rejected:* Needs 2 extra offscreen RTs + composite pass and washes out crisp whitewater foam over dark rock/water;
     `k.slices` on `<= 4,096` particles costs `< 0.05 ms` and zero extra RTs.
4. **CPU-fed `entities_fx` boxes** — *Rejected*
   - *Why rejected:* Needs GPU->CPU readback stall or slow CPU physics, and looks blocky.

### D. Stream & Waterfall Placement in World Generation
1. **Deterministic flank waterfall + rocky canoe-width stream carved into lake+mountain `Landmark`s (`stream_chute.zig` + `landmarks.zig` + `terrain.zig`)** — **PREFERRED**
   - *Pros:* Every world guarantees a scenic, reachable waterfall + plunge pool + winding rocky stream right on the flank
     of the starting trailhead lake (~45–75 m to one side of the clearing, never crossing the clearing or main peak sightline)
     and at lake+mountain landmarks across the world. Exact centerline spline + graded 5–12% slope + 3–4 m channel width
     means **future canoe riding works smoothly all the way into the lake** without getting stuck on random noise cliffs.
     Deterministic from `(world_seed, cell_x, cell_y)` — zero networking.
   - *Cons:* Modifies procedural terrain in the narrow chute footprint on landmark flanks (respects all existing
     `trailhead.zig` and `terrain.zig` tests; new worlds or unvisited chunks get the chute immediately).
2. **Zero terrain changes — activate only on existing `terrain.zig` `is_stream` creeks** — *Alternative (Open Decision #1)*
   - *Pros:* Zero change to terrain/world generation or existing saves.
   - *Cons:* Existing `is_stream` creeks are contour bands with no guaranteed waterfalls, are kept off landmark mountains
     (`imprint.way_up > 0.04`), can lie far from spawn, and aren't graded for canoeing.
3. **Both: landmark waterfall+stream first, then reuse the exact same local fluid bubble on steep existing `is_stream` cascades later** — *Natural extension of #1*

### E. Distant Visibility & Static Water Blocks
1. **Dry pebble/rock chute (no static `cubyz:water` cubes above `lake.water_z`) + lightweight animated translucent distant waterfall ribbon when far (`> 55 m`), crossfading into live GPU particles when near (`< 50 m`)** — **PREFERRED**
   - *Pros:* No ugly blocky water steps inside the thin waterfall, zero chunk remeshing when approaching, still visibly
     shimmers from the trailhead clearing across the lake, and never fights future canoe flow physics.
   - *Cons:* Adds one tiny ~24-triangle ribbon draw when a landmark waterfall is in sight but beyond active range.
2. **Static `cubyz:water` blocks inside the stream bed + particles layered on top** — *Alternative (Open Decision #2)*
   - *Pros:* Visible at all LODs automatically with zero distant ribbon code; existing `physics.zig` water checks fire
     automatically.
   - *Cons:* Blocky stair-stepped water cubes show through thin waterfalls and double-blend with fluid particles.
3. **Dry chute with particles only (no distant ribbon)** — *Alternative (Open Decision #2)*
   - *Pros:* Simplest code.
   - *Cons:* Waterfall looks dry from across the lake until you walk within ~55 m.

### F. Future Canoe Coupling (No Water Replication)
1. **Hybrid zero-stall: `zimrphysics` canoe driven by deterministic analytical `streamFlowAt()` + multi-point buoyancy, sending its OBB pose/velocity to GPU `pressure` for real bow waves & wake spray** — **PREFERRED**
   - *Pros:* Zero GPU readback stalls, seamless transition from active rapids into calm lake `cubyz:water`, full
     `zimrphysics` collision against voxel rocks/logs/trees, player can board/stand/paddle naturally, multiplayer only ever
     syncs 1 canoe transform (zero water replication!), and optional 1-frame-lagged 32-byte async impulse readback can layer
     live particle wave kicks later.
   - *Cons:* Base buoyancy comes from the analytical stream surface rather than raw GPU particle counts (visually masked by
     GPU bow splash & optional lagged wave surge).
2. **Pure GPU-resident canoe (`stepCanoe` like `fluid_3d`)** — *Rejected (Open Decision #5)*
   - *Why rejected:* Disconnects the canoe from `zimrphysics`, player boarding, rock/log collisions, and multiplayer sync.

---

## 4. Preferred Detailed Design

### 4.1 Coordinate System & Zero-Drift Local Box
- **Box anchor (`anchor_m: [3]i32`)**: integer world meters, snapped in `2 m` increments (`6` OFT blocks = `3` SDF voxels)
  along the stream centerline nearest the player, vertically centered on the local waterfall/creek bed.
- **Simulation coordinates**: `f32` meters relative to `anchor_m` (`x in [0, 24]`, `y in [0, 24]`, `z in [0, 16]`).
  - When `anchor_m` shifts by `delta_m` (`±2 m`), we only update `origin` inside `k.room_grid` (or shift particles in
    `predict` by `-delta_m` on shift frames) and re-bake the 30.4 KiB `k.voxel_field` SDF in `< 0.3 ms` — **zero particle
    stalls and zero precision loss even 100 km from world origin**.
- **Rendering coordinates**: `stream_drop_vs` converts simulation position to `floating_origin`-relative meters with one
  uniform vector addition: `world_local = sim_pos + (anchor_m - floating_origin)`, then multiplies by OFT's existing
  `view_proj` matrix (`mulMatPoint`).

### 4.2 Landmark Waterfall & Stream Chute (`examples/cubyz/stream_chute.zig`)
For each `Landmark` with `hasLake() and hasMountain()`:
- Placed on the **shoulder flank** of the mountain (offset `~55–75 deg` from `clearing -> peak` so the starting clearing
  and main peak sightline stay 100% untouched).
- Deterministic 4-segment smooth polyline/spline in meters (derived solely from `Landmark` fields + seed):
  1. **Headwater shelf** (`~12 m` long, `~2.2 m` wide, `~9–11 m` above `water_z`): narrow rocky alpine trough fed by a
     spring/rock notch.
  2. **Thin waterfall cliff lip & plunge** (`~7–10 m` vertical drop over `~3 m` horizontal run, `~1.6–2.2 m` wide):
     carved rock notch + slight undercut behind the lip so you can walk right up beside (or behind!) the falling curtain.
  3. **Plunge pool** (`~5.5 m` diameter, `~1.5 m` deep carved rock basin) catching the waterfall and turning the flow into
     the creek.
  4. **Winding rocky rapids run** (`~45–75 m` long, `~3.2–4.2 m` wide, gentle `~6–10%` graded slope with 2–3 small
     `0.4–0.8 m` rock riffles and scattered river stones) curving gently into the lake shoreline at `water_z`.
- Pure query API (zero GPU, callable from `terrain.zig`, `stream_fluid.zig`, `backcountry.zig`, and future canoe physics):
  - `chuteFor(landmark: *const landmarks.Landmark) ?StreamChute`
  - `carveColumn(chute, place_m, natural_ground_m) -> CarveResult` (bed height, bank blend, pebble/wet-rock mask, overhang cut)
  - `nearestPoint(chute, player_m) -> NearestSample` (distance to stream, arc parameter `s`, tangent, bed Z, waterfall flag)
  - `flowAt(chute, world_m) -> FlowSample` (surface Z, depth, downstream velocity vector `Vec3`, turbulence `0..1` — **future canoe API!**)
- **Generic `StreamSource` seam (Decision 1 = C):** `stream_fluid.zig` never depends directly on `landmarks.Landmark`;
  instead it consumes a compact `StreamSource` descriptor (active upstream emitter positions/velocities, box anchor
  target, local downstream tangent, and lake water cutoff Z). Phases S0–S2 supply `StreamSource` from landmark
  `StreamChute`s; a follow-up step plugs steep existing `terrain.zig` `is_stream` cascades into the exact same
  `StreamSource` interface with zero changes to `stream_fluid_kernels.zig` or rendering.

### 4.3 Lean Z-Up GPU Fluid Pipeline (`examples/cubyz/stream_fluid_kernels.zig`)
Built directly on `src/kompute.zig` (`k.room_grid`, `k.group`, `k.voxel_field`, `k.slices`) inside WebGPU's 8-buffer floor:
- **Capacities:** `most_particles = 8192`, `most_cells = 16384`, `slice_count = 1024`, `voxel_dims = 36 x 36 x 24`
  (`7,776` `u32` words = `30.4 KiB`). Total GPU VRAM: **`~0.96 MiB`**.
- **Active counts & `StreamDetail` setting (Decision 3 = A + Auto 60 fps):**
  - Settings selector in `game_ui.zig` (persisted alongside render settings):
    `Auto (60 fps)` *(default)* | `Off` | `Ultra-Coarse (1k)` | `Coarse (2k)` | `Standard (4k)` | `Rich (8k)`.
  - Because all 8 GPU storage buffers stay fixed at `most_particles = 8192` (`~0.96 MiB`), switching tiers changes only
    `Params.count` and `substeps` (`1` or `2`) with **zero GPU reallocation**; newly enabled particles spawn smoothly at
    the upstream waterfall crest.
  - **`Auto (60 fps)` governor:** starts at the device baseline (`Coarse 2k` on phone, `Standard 4k` on desktop) and
    tracks a 1.5 s EMA of whole-frame time (`ema_ms`) only while the stream is `active` (ignoring chunk-load spikes,
    with a 3 s cooldown between changes):
    - Step down one notch (`8k/2 -> 4k/2 -> 2k/2 -> 2k/1 -> 1k/1 -> Off`) if `ema_ms > 18.5 ms` (< 54 fps) for 2 s.
    - Step up one notch (capped at `4k` on phone, `8k` on desktop) if `ema_ms < 13.5 ms` (> 74 fps) for 4 s.
- **Substep pipeline (8 compact kernels, `workgroup = 256`):**
  1. `predict`: Z-down gravity (`-Z`), subtle stream-slope assist where near bed, player-capsule & future-canoe wake
     tagging, and **inflow recycling** (particles exiting the active box, sinking below `lake_water_z - 1.2 m`, or drifting
     > 3 m out into the flat lake deterministically respawn at the active upstream entry — either the waterfall crest or
     the upstream box boundary along the spline, with slight velocity/position jitter so the curtain never pulses).
  2. `countCells` -> `sumCells` (`k.group.exclusivePrefixSum`) -> `placeInCells` -> `gather`: deterministic 3D spatial sort.
  3. `density`: 3D quadratic density, cubic near-density, smoothed outward surface normal `(nx, ny, nz, skin)`.
  4. `pressure`: Clavet double-density relaxation + smooth 3D `k.voxel_field.sample` terrain/block collision (with tangential
     slide + wet-rock friction) + **up to 4 dynamic obstacle capsules/OBBs** (player body capsule + top 3 nearby floating
     logs/boulders or future canoe hull, packed in `Params` with zero extra storage buffers) + whitewater foam generation
     (spikes on waterfall impact, high shear, and rock/log splash; decays gently in calm pools).
  5. `viscosity`: Clavet Algorithm 5 linear + quadratic pairwise damping on post-pressure velocities.
- **Per-frame render prep (3 tiny kernels):**
  - `countSlices` -> `sumSlices` -> `placeInSlices` (`k.slices`, reusing `.counts` & `.places`, zero extra buffers).

### 4.4 Activation, Lazy Warmup, Live Edits & Floating Debris (`examples/cubyz/stream_fluid.zig`)
- **State machine:**
  - `sleeping` (`dist > 62 m`, or setting `Off`): 0 compute dispatches, 0 draw calls, 0 SDF bakes.
  - `warming` (`48 m < dist <= 62 m`): lazily initializes GPU buffers once and calls `prepareKernel` **1 kernel per frame**
    (all 11 kernels ready in 11 frames ~0.18 s while the player walks closer — zero hitch on mobile WebGPU!).
  - `active` (`dist <= 48 m`, stays active with hysteresis until `dist > 60 m`): pre-fills particles along the active reach
    on first wake and fades alpha in over `0.4 s` so water never pops in abruptly.
- **SDF re-bake triggers:**
  - Only when `anchor_m` shifts by `>= 2 m`, OR when `ServerWorld` reports a block edit whose coordinate falls inside the
    current `24 x 24 x 16 m` box (tracked via a simple `edit_revision: u64` counter or dirty box hook).
  - Downsamples `2 x 2 x 2` `.lod_1` blocks per SDF cell (`any_solid` ignoring `is_fluid` and non-colliding flora),
    runs `k.voxel_field.bakeFromSolids` (`< 0.3 ms`), uploads `30.4 KiB` to `places[voxel_base_word..]`.
- **Ambitious Sandbox & Debris Interaction (Decision 4 = C):**
  - **Player wading & waterfall splash:** player capsule parts falling water & throws spray in GPU `pressure`; standing
    inside the chute applies a gentle, escapable downstream push and boosts `wilderness_audio.brook_stream`.
  - **Live damming & trenches:** placing stone/wood blocks or digging beside the chute immediately re-bakes the 30.4 KiB
    SDF so the stream dams up, spills over weirs, or diverts into dug side channels.
  - **Floating firewood, sticks, logs & loose bodies (`physics.zig`):** dynamic bodies inside the stream query
    `stream_chute.flowAt()` in `VoxelPhysicsWorld.step` — buoyant wood (sticks, branches, logs) floats, pitches/rolls
    through turbulence, plunges over the waterfall, shoots down the rocky rapids, and bobs out onto the calm lake (heavy
    river stones sink and tumble along the pebble bed!). The 3 largest dynamic bodies inside the active box are passed as
    GPU capsule obstacles so a log dropped across the creek physically splashes and splits the flow! This also exercises
    the exact multi-point buoyancy & current path the Phase S4 canoe will share.

### 4.5 HDR Shading & OFT Integration (`examples/cubyz/shaders/stream_drop_{vs,fs}{,_io}.zig`)
- Drawn inside `WorldRenderer.renderWorld` right after step `5d` (transparent voxel water) and before step `5e` (haze):
  - Pipeline: `BlendMode.premultiplied`, `DepthMode.less_no_write`, `CullMode.none`, `.rgba16_float`, `.depth24_plus`.
  - Reads `position`, `velocity`, `ahead` (smoothed normal), `density`, and `places` (sorted indices) straight from
    `stream_fluid.pipe` storage buffers — zero CPU transfer!
  - Velocity-stretched teardrop billboards along screen-space flow (creates cohesive falling waterfall threads and splash
    streaks even at `2,048` coarse particles!).
  - Lit with OFT's exact outdoor lighting uniforms: `sun_dir`, `sun_color`, `fog_color`, `day_brightness`,
    `distance_fog.fogAmount` + `hazeGlow`, plus `fire_pos_rad`/`fire_col_int` campfire glints at night!
  - **Chute bed & distant waterfall ribbon (Decision 2 = A):** The sloped chute and waterfall cliff above `lake.water_z`
    use wet `river_pebbles` / `stone` blocks with zero static `cubyz:water` cubes (only the flat lake holds static water).
    Beyond active particle range (`> 55 m`), a tiny ~24-triangle animated translucent waterfall/rapids ribbon renders
    along the chute centerline (`< 0.02 ms`, added in Phase S3) and crossfades smoothly into the live GPU particles across
    `55 m -> 45 m`.
  - Audio hook (`backcountry.zig:computeAmbientMixTargets`): boosts `brook_level` smoothly by proximity to the active
    waterfall plunge pool & stream centerline (louder near the falling curtain, softer along calm riffles).

---

## 5. File Ownership & Minimal Touchpoints

| File | Status | Role / Risk of Conflict |
|---|---|---|
| `examples/cubyz/stream_chute.zig` | **NEW** | Deterministic landmark waterfall + stream spline, carving, `flowAt()` debris/canoe API + unit tests |
| `examples/cubyz/stream_fluid_kernels.zig` | **NEW** | Lean Z-up `kompute` 3D fluid kernels + `stream_fluid_kernels_tests.zig` |
| `examples/cubyz/stream_fluid.zig` | **NEW** | Proximity manager, sliding anchor, `k.voxel_field` SDF baker, Auto-60fps governor, lazy warmup, render draw |
| `examples/cubyz/shaders/stream_drop_{vs,fs}{,_io}.zig` | **NEW** | Z-up HDR depth-tested liquid droplet shaders (+ distant ribbon shader) |
| `examples/cubyz/landmarks.zig`, `terrain.zig` | small edit (~25 lines) | Optional flank `StreamChute` carving on lake+mountain landmarks (zero conflict with Neon1/Neon2) |
| `examples/cubyz/physics.zig` | small edit (~40 lines) | Apply `stream_chute.flowAt()` buoyancy/current/tumble to floating firewood/logs/loose bodies & gentle player push |
| `examples/cubyz/renderer.zig` | tiny hook (~12 lines) | Own/draw `stream_fluid` right between 5d and 5e (coordinate carefully with Neon2) |
| `examples/cubyz/cubyz.zig`, `backcountry.zig` | tiny hook (~25 lines) | Step `stream_fluid`, forward local block edits & player + top-3 floating log obstacles, boost `brook_level` audio |
| `examples/cubyz/game_ui.zig` | tiny hook (~14 lines) | `Stream Detail` selector (`Auto 60 fps` / `Off` / `1k` / `2k` / `4k` / `8k`) + F3 status line |
| `build.zig`, `tools/doc_sync.zig`, `tests/fixtures/wgsl_corpus.txt` | additive wiring | Register 1 compute module + 2 shaders + WGSL corpus pins |

---

## 6. Phased Milestones & Verification Gates

- **Phase S0 — Deterministic Waterfall & Stream Terrain (`stream_chute.zig` + `landmarks.zig` + `terrain.zig`):**
  - Carve flank waterfall, undercut ledge, plunge pool, and canoe-width rocky stream into lake+mountain landmarks.
  - Gate: `test-cubyz` passes all existing `trailhead.zig` (24 seeds) and `terrain.zig` lake invariants PLUS new tests
    verifying every landmark chute drops cleanly into `lake.water_z`, never touches the clearing, and provides continuous
    downhill `flowAt()` vectors.
- **Phase S1 — Lean Z-Up Fluid Kernels & GPU/CPU Parity (`stream_fluid_kernels.zig`):**
  - Implement Z-up Clavet kernels + `k.voxel_field` + `k.slices` + player capsule obstacle + upstream emitter recycling.
  - Gate: `test-cubyz` CPU twin tests (mass conservation, waterfall fall, SDF boulder slide, zero NaNs, anchor shift) +
    additive `vk_host_test.zig` GPU-vs-CPU parity test (`< 1e-5` max diff, 0 Vulkan validation errors).
- **Phase S2 — Live Waterfall & Stream in OFT (`stream_fluid.zig` + `stream_drop_{vs,fs}` + `renderer.zig`):**
  - Wire proximity activation, lazy 1-kernel/frame compilation, live `getLoadedBlock` SDF baking, HDR rendering, and audio.
  - Gate: headless audit script (`audit_stream.script`) walking to the trailhead waterfall, inspecting day + dusk + night
    campfire + close-up + looking back from across the lake, 0 Vulkan validation errors, `cubyz -Dplatform=web -Dmode=release`
    green, WGSL corpus pinned, and real RTX/Radeon/phone timings measured via Alex & `frame_costs.zig`.
- **Phase S3 — Polish, Ambitious Sandbox Interaction & Backcountry Creeks:**
  - Lightweight animated distant waterfall/rapids ribbon (~24 triangles, crossfading across `55 m -> 45 m`, per
    Decision 2 = A), live block-edit damming/diversion verification, floating firewood/stick/log buoyancy & downstream
    carry in `physics.zig` + top-3 dynamic log obstacles splashing GPU water (per Decision 4 = C), and tuning coarse
    droplet shading & waterfall foam.
  - Follow-up (**S3b**, per Decision 1 = C): feed steep existing `terrain.zig` `is_stream` cascades into the exact same
    `StreamSource` interface so backcountry creeks come alive when hiked near too.
- **Phase S4 — Future Canoe Riding (Separate follow-up plan/branch):**
  - Craftable/spawnable cedar canoe in `physics.zig` riding `stream_chute.flowAt()` + calm lake `cubyz:water`, sending
    its hull OBB to `stream_fluid_kernels` for real GPU bow waves & whitewater wake, with paddle steering and 1-transform
    multiplayer sync.

---

## 7. Confirmed Decisions (All 5 Agreed)

1. **Decision 1 — Placement in the world:** **DECIDED — Option C**
   - Ship deterministic flank waterfall + canoe-width rocky stream on lake+mountain `Landmark`s first (Phases S0–S2),
     behind a clean generic `StreamSource` interface so steep existing `terrain.zig` `is_stream` cascades plug into the
     same local fluid bubble in Phase S3b.
2. **Decision 2 — Distant look & static water blocks inside the chute:** **DECIDED — Option A**
   - No static `cubyz:water` cubes inside the waterfall/rapids chute above `lake.water_z` (wet `river_pebbles`/`stone`
     bed only; flat lake keeps static water). Lightweight animated translucent distant waterfall ribbon when far
     (`> 55 m`, Phase S3), crossfading smoothly into live GPU particles across `55 m -> 45 m`.
3. **Decision 3 — Target coarseness, particle budget & wake distance:** **DECIDED — Option A + Tweakable Settings & `Auto (60 fps)`**
   - Baseline Option A: `24 x 24 x 16 m` sliding box (`36 x 36 x 24` SDF at `0.667 m`, `30.4 KiB`), `8,192` fixed cap
     (`< 1 MiB` total VRAM), wake `48 m` / sleep `60 m` (pre-warm 1 kernel/frame at `62 m`).
   - Tweakable `Stream Detail` setting in `game_ui.zig`: `Auto (60 fps)` *(default)* | `Off` | `Ultra-Coarse (1k)` |
     `Coarse (2k)` | `Standard (4k)` | `Rich (8k)`. `Auto` starts at `2k` (phone) / `4k` (desktop) and steps
     particles/substeps up or down with hysteresis/cooldown to keep whole-frame time at 60 fps.
4. **Decision 4 — First-milestone interaction scope (before the canoe):** **DECIDED — Option C**
   - Player body capsule splash wake + gentle stream push + roaring `brook_stream` audio + live `< 0.3 ms` SDF re-bake
     on block edits (damming/digging diverts water!) + dynamic firewood/sticks/logs swept buoyantly down the waterfall
     and rapids into the lake via `flowAt()` (with up to 3 largest nearby logs also splashing GPU water in `pressure`!).
5. **Decision 5 — Future canoe coupling architecture:** **DECIDED — Option A (Hybrid zero-stall)**
   - Canoe lives in `zimrphysics` (`physics.zig`), driven by deterministic `stream_chute.flowAt()` in rapids and static
     `cubyz:water` in flat lakes (full voxel rock/log/tree collision, player boarding & paddle steering, 1-transform
     multiplayer sync, zero water replication), while sending its hull OBB pose/velocity into GPU `pressure` for real
     bow waves & whitewater wake (with optional 1-frame-lagged 32 B async impulse readback later for live wave kicks).

---

## 8. Decision Journal

- *2026-12-25:* Initial plan drafted after studying `examples/cubyz/` (`landmarks.zig`, `terrain.zig`, `trailhead.zig`,
  `voxel.zig`, `streaming.zig`, `world_sim.zig`, `renderer.zig`, `bounced_light.zig`, `hiker_outline.zig`, `physics.zig`,
  `backcountry.zig`, `wilderness_audio.zig`, `frame_costs.zig`, `build.zig`) and `examples/fluid_3d/`.
- *2026-12-25 — Decision 1 = C:* Simon chose **Option C** (landmark flank waterfall + canoe-width stream first, behind
  a generic `StreamSource` interface so steep existing `is_stream` cascades plug into the same local bubble in S3b).
- *2026-12-25 — Decision 2 = A:* Simon chose **Option A** (wet rock/pebble chute with zero static `cubyz:water` blocks
  above `lake.water_z` + lightweight animated distant waterfall ribbon crossfading smoothly into GPU particles across
  `55 m -> 45 m`).
- *2026-12-26 — Decision 3 = A + Auto 60 fps:* Simon chose **Option A** (`24 x 24 x 16 m` sliding box, `< 1 MiB` VRAM,
  wake `48 m` / sleep `60 m`) made tweakable in settings (`Auto (60 fps)` | `Off` | `1k` | `2k` | `4k` | `8k`), with
  `Auto` adapting tier & substeps smoothly to keep the game at 60 fps.
- *2026-12-26 — Decision 4 = C:* Simon chose **Option C** ("Try C. Be ambitious"): full player capsule wake, live
  block-edit damming/diversion SDF re-bake, roaring `brook_stream` audio, plus sweeping dynamic firewood/sticks/logs
  down the waterfall and rapids into the lake via `flowAt()` (and passing the top 3 nearby logs as GPU splash obstacles).
- *2026-12-26 — Decision 5 = A:* Simon chose **Option A** (Hybrid zero-stall: `zimrphysics` canoe driven by `flowAt()` +
  lake buoyancy, sending hull OBB to GPU `pressure` for real bow waves/wake, optional 1-frame-lagged async wave surge).
- *2026-12-26 — Plan Finalized + Multi-Technique Water Vision:* Simon confirmed all 5 decisions and set the long-term
  roadmap: focus on 3D GPU particles for rapids & falls now (for crazy canoe gameplay), while keeping shared
  `WaterSample` (`waterAt`) and `WaterObstacle` seams so lakes, rivers, waterfalls, a future local shallow-water ripple
  solver around boats/obstacles, and future ocean waves compose cleanly into one unified game water system.
- *2026-12-26 — Phases S0–S3 + S3b Implemented & Verified (`zimr_neon3`):*
  - **Terrain & unified water seams (`examples/cubyz/stream_chute.zig`, `landmarks.zig`, `terrain.zig`):**
    Deterministic mountain-shoulder waterfall + recessed horseshoe rock cliff gorge + plunge pool + winding canoe-width
    rocky rapids (`StreamChute`, `WaterKind`, `WaterSample`, `WaterObstacle`, `StreamSource`, `columnImprint`,
    `carveGround`, `flowAt`, `buildStreamSource`). Anchored up into the real landmark mountain foot
    (`u = r + 0.22 * foot_radius_m`) with tall horseshoe cliff walls flanking the drop so water stays tightly channeled
    and merges into the lake cove without violating lake shoreline or trailhead invariants.
  - **Z-up 3D Clavet fluid kernels (`examples/cubyz/stream_fluid_kernels.zig`, `stream_fluid_kernels_tests.zig`):**
    11 compute kernels (`predict`, `countCells`, `sumCells`, `placeInCells`, `gather`, `density`, `pressure`,
    `viscosity`, `countSlices`, `sumSlices`, `placeInSlices`), fixed `8,192` cap, 8 storage buffers (`~1.09 MiB`),
    `36 x 36 x 24` packed 8-bit `k.voxel_field` SDF (`30.4 KiB` at `2/3 m`), 4 upstream emitters, 4 dynamic
    `WaterObstacle` capsules, tier-scaled `rest_density`, and 5/5 CPU-twin parity/physics tests passing.
  - **Runtime manager, HDR shaders, physics, UI, audio (`examples/cubyz/stream_fluid.zig`, `shaders/stream_{drop,ribbon}_*.zig`,
    `physics.zig`, `game_ui.zig`, `renderer.zig`, `cubyz.zig`, `world_sim.zig`):**
    Lazy GPU init + 1-kernel/frame prewarm (`62/48/60 m` hysteresis), live `< 0.3 ms` SDF re-bake on anchor shift or
    local block edit, `Auto (60 fps)` EMA governor + tweakable `Stream Detail` setting (`Auto` / `Off` / `1k` / `2k` /
    `4k` / `8k`), animated distant waterfall ribbon crossfading `55 -> 45 m`, Phase S3b backcountry `is_stream` cascade
    adapter, 2-point buoyant floating wood/logs/boats + player wading push & dynamic `WaterObstacle` wakes, roaring
    `brook_stream` audio boost, F3 `Stream:` telemetry, and `/waterfall [falls|rapids|crest|lake]` slash command.
  - **Verification gates passed:** `lint-check` (0 issues in 1,077 files), `doc-sync` (0 drifted), `doc-gate` (22 pages),
    `asset-corpus`, `WGSL corpus` (124/124 pinned including 4 new stream shaders), `spv2wgsl_check` (239/239 ok),
    `wgpu_smoke`, `tripwires`, `test-stream-fluid` + `test-cubyz` + `test-cubyz-kernels` + `test-spv2wgsl` +
    `test-spv_vulkan` (all green, including Emerald Valley real terrain SDF containment test and floating-log physics
    test), `cubyz -Dplatform=web -Dmode=release` (`zig-out/standalone/cubyz.html`, 12 MB), `cubyz-server`, and
    `cubyz-headless -Dmode=release -Dscript=examples/cubyz/audit_stream.script` (597/597 frames, 0 failed lines,
    0 Vulkan validation errors, 0 warnings across all 5 visually inspected views).

