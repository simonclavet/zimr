# Outfirst Trails — Unified Multi-Technique Game Water & Canoe System Plan

**CLOSED on Dec 27, 2026.** The game has a repository of its own now, and this plan goes on there. Nothing is changed
here any more; this copy goes when `examples/cubyz` goes.

**Author:** Neon3 (fluid simulation programmer)
**Date:** 2026-12-26
**Status:** ALL 5 DECISIONS CONFIRMED — awaiting Simon's explicit "Go" to begin Phase W1.
**Prerequisite (shipped on `origin/zimr_neon3` `e467a52`):** `src/notes/oft_active_stream_plan.md` (Phases S0–S3 + S3b:
local 3D Clavet GPU waterfall & rocky rapids, `WaterKind` / `WaterSample` / `WaterObstacle` / `StreamSource` seams,
`Auto (60 fps)` governor, live SDF damming, floating logs, and distant waterfall ribbon).

---

## 1. Vision & Core Architectural Principle

No single fluid technique looks great AND runs at 60 fps across lakes, waterfalls, rocky rapids, rainstorms, boats, and
open oceans on both mobile WebGPU and desktop Vulkan:

- **3D SPH/Clavet particles** excel at vertical waterfalls, chaotic whitewater rapids, rock splashing, and live block
  damming — but cannot resolve crisp 15 cm concentric ripples or V-shaped Kelvin wakes on a glassy alpine lake without
  100k+ particles.
- **2D Shallow-Water / Heightfield wave grids** excel at glassy lake ripples, boat Kelvin wakes, stone/rain rings,
  shoreline reflections, and advected foam trails at tiny GPU cost (~0.12 ms) — but cannot overturn, splash vertically
  over cliffs, or pile behind a 3D player-built dam.
- **Analytical JONSWAP Directional Gerstner (or FFT) swells** excel at infinite open oceans and shoaling beach surf —
  but lack localized obstacle reflection and boat wakes unless paired with a local 2D ripple grid.

**The True Best Architecture for Outfirst Trails:** compose all four layers through **two shared contracts** already
established in `examples/cubyz/stream_chute.zig`:

1. **CPU Gameplay & Physics Contract — `waterAt(world_pos) -> WaterSample`:**
   Returns `{ wet, kind (.lake | .stream | .waterfall | .ocean), surface_z, depth, velocity, normal, turbulence }`.
   Every gameplay system (swimming, floating firewood/logs, rideable cedar canoe, audio) calls this one deterministic
   pure-CPU query with **zero GPU readback** and **100% multiplayer determinism**.
2. **GPU Interaction Contract — `WaterObstacle` + `RippleImpulse`:**
   Hiker feet/body, canoe hull + paddle strokes, thrown stones, floating logs, rain, and waterfall/stream mouths feed
   both the **3D particle solver** (in steep chutes) AND the **2D local shallow-water + foam grid** (on lakes, coves,
   and ocean surfaces) — **100% local, zero water network replication**.

| Water Regime | Primary Simulation | Visual / Shading Layer | Gameplay Coupling | Mobile GPU Budget |
|---|---|---|---|---|
| **Waterfalls & rapids** *(live)* | Local 3D Clavet particles (`24×24×16 m`, 1k–8k) | Universal lacy cellular foam + 48-quad sunlit plunge mist + wet dark cliff sheen; Desktop Rich adds 2-pass narrow-range screen-space fluid depth smoothing | 3D rapids current, rock impacts, damming/digging SDF re-bake, canoe drops | ~0.8–1.4 ms phone (`Auto 60 fps`); +0.45 ms Desktop Rich SSFR |
| **Alpine lakes, coves & bays** | **Local 2D toroidal SWE wave + advected foam grid (`128×128`, `32×32 m`)** | Zero-copy SSBO read in `chunk_transparent_{dual,alpha}_fs`: Beer-Lambert depth clarity, crisp SWE normals, wind micro-ripples, lacy shore/wake foam, underwater caustics | Wading rings, stone/log splashes, rain rings, creek-mouth surge, canoe Kelvin wake & paddle rings, shore bounce | **~0.12–0.18 ms** |
| **Open ocean & beaches** *(existing `.ocean`/`.beach` biomes)* | **Hybrid:** 8-band JONSWAP Gerstner swells (all platforms) + optional `128×128` GPU FFT detail cascade (Desktop Rich) + local 2D SWE wake overlay | 1-draw-call `96×96` radial clipmap ocean mesh near coast (0 ms inland), dual-scale anti-tiled FFT chop normals (Rich), depth shoaling, crest whitecaps, beach surf foam | Exact 1-to-1 CPU/GPU buoyancy on Gerstner swells, canoe surfing & coastal launches | **~0.10–0.16 ms** phone; +0.35 ms Desktop Rich FFT |
| **Vehicles & wilderness play** | **`zimrphysics` Rideable Cedar Canoe** (upgrading existing `.boat` 4-corner buoyancy) | Articulated cedar hull + animated paddle, spray/wake impulses, wood-scrape SFX | Boarding `[E]`, stroke/lean steering, portage carry, shooting waterfalls & rapids into lakes & ocean | < 0.05 ms CPU |

**Total combined water GPU budget on phone (worst case: paddling a canoe out of a waterfall cove into a rainy lake):**
`< 1.6 ms` total (easily holding **60 fps** alongside OFT's terrain, shadows, sky, and HDR bloom, with `Auto (60 fps)`
governing particle count and SWE substeps smoothly).

---

## 2. Deep Grounding in the Existing Outfirst Trails Codebase

Every design choice below was verified directly against the current repository:

1. **Zero-copy Compute -> Fragment Shader SSBO binding already exists in `zimr`:**
   - `src/shader_interface.zig:568` (`shader.StorageBuf(Vec, .read)`) and `src/shader_runtime_wgpu.zig:482` support
     read-only storage buffers directly inside fragment shaders (already proven in `src/shaders/compute_image_fs_io.zig`
     on WebGPU, Vulkan, and llvmpipe).
   - `examples/cubyz/shaders/chunk_transparent_{dual,alpha}_fs_io.zig` bind:
     - Group 0 (VS): UBO + `faces` SSBO + `chunks` SSBO
     - Group 1 (FS Samplers): `block_atlas` `Sampler2DArray` + sampler
     - Group 2 (FS Uniform + Storage): Binding 0 = FS UBO, Binding 1 = `water_surface` SSBO
     - Group 3: unused (`.invalid`)
   - Adding `pub const Storage = struct { water_surface: shader.StorageBuf(Vec, .read) };` places the 2D SWE output
     at **Group 2, Binding 1** — **zero extra bind groups** (stays at 3), **3 total storage buffers** (well below
     WebGPU's 8-buffer guaranteed floor), zero texture copy, and zero extra render passes!
2. **Greedy-meshed water quads (`16×16` blocks) dictate pixel-space ripples on lakes vs. radial mesh on oceans:**
   - `examples/cubyz/shaders/chunk_opaque_vs.zig:94-95` draws water faces as greedy quads up to `5.33 × 5.33 m` on
     `.lod_1`. Vertex-displacing greedy quads for 25 cm lake ripples would alias and crack T-junctions.
   - Therefore: **lake/bay ripples, wakes, depth clarity, and foam are evaluated per-pixel in
     `chunk_transparent_{dual,alpha}_fs`** (zero T-junctions, razor-sharp 25 cm waves on every existing water block!),
     while **large rolling 3D ocean swells (`0.5–1.5 m` tall)** use a dedicated 1-draw-call `96×96` radial clipmap
     mesh centered on the player when near `.ocean` / `.beach` biomes!
3. **OFT already generates `.ocean` and `.beach` biomes (`examples/cubyz/terrain.zig:73-132`):**
   - `sea_level_z = 0` (`0.333 m` top of water), `ocean_shape.base_m = -9.0 m`, `beach_shape.base_m = +0.9 m`, smoothly
     transitioning across `continentality 0.33..0.39`. Ocean waves plug directly into real existing coastlines!
4. **OFT already has live wind, rain, and rain wetness (`weather_fx.zig`, `land_shader.zig:328-385`):**
   - `WeatherSnapshot` already provides `wind_dir`, `wind_strength`, `wind_phase`, `rain_amount`, `wetness`.
   - `land_shader.zig` already darkens wet surfaces (`1 - 0.28 * wet_mask`) and adds glossy Fresnel + Blinn-Phong
     glints — extending `wet_mask` near active lake shores and waterfall spray takes ~10 ALU ops and zero extra samplers!
5. **OFT already has a 4-corner buoyant `.boat` rigid body (`examples/cubyz/physics.zig:780-857, 2011`):**
   - `stepBoatBuoyancy` and `stepStreamBodyFlow` already run every physics tick on `.boat` bodies and export them as
     `WaterObstacle` capsules! Upgrading this into a responsive, rideable cedar canoe builds directly on proven
     `zimrphysics` code.

---

## 3. Brainstormed Alternatives & Why We Chose Each Core Mechanism

### 3.1 Lake Ripples & Wakes
- **Option 1 — Pure 3D particles on lakes too:** Rejected. Even 32k particles cannot resolve crisp 20 cm concentric
  ripples across a 100 m lake, and destroys phone 60 fps.
- **Option 2 — Full conservative 2D shallow-water `(h, hu, hv)` with Godunov / MacCormack flux:** Visually nice, but
  notoriously prone to dry/wet shoreline division-by-zero blowups (`H -> 0`) and takes 3–4× ALU + extra buffers.
- **Option 3 — Toroidal Damped 2D Wave PDE with Depth-Modulated Speed + Separate Advected Foam Channel *(CHOSEN)*:**
  - `u_next = (2 - damp) * u_curr - (1 - damp) * u_prev + c^2(depth) * laplacian_neumann(u_curr) + impulses`
  - With `dx = 0.25 m`, `dt_sub = 1/120 s` (or `1/60 s`), `c_max = 4.2 m/s`: Courant number `0.14` (or `0.28`)
    `< 0.707` — **provably unconditionally stable**, never divides by zero at dry shores, reflects cleanly off every
    rock/dock/islet via Neumann boundary (`depth_neighbor <= 0 -> u_neighbor = u_curr`), scrolls toroidally with zero
    grid-copy smearing, and runs in `< 0.12 ms` on phone!
  - Foam advects cleanly using local wave-gradient + stream-mouth flow velocity `(vx, vy)` with semi-Lagrangian backward
    trace (unconditionally stable at any velocity!).

### 3.2 Water Depth Clarity & Shoreline Foam
- **Option 1 — Full-res opaque depth prepass copy (`hdr_depth_copy`) for depth reconstruction:** Works on desktop, but
  requires an extra full-resolution depth copy / non-MSAA depth resolve or second depth texture every frame on WebGPU
  and breaks cleanly on dual-source blending setups.
- **Option 2 — Static `depth_m` baked into our `128×128` toroidal SWE terrain channel *(CHOSEN)*:**
  - We ALREADY scan the newly-entered `1..4`-cell border strip (`< 0.04 ms` CPU via `ServerWorld.getLoadedBlock`) when
    the toroidal grid moves to find solid shoreline/boulder boundaries!
  - Recording exact vertical water depth `depth_m = water_top_m - seabed_top_m` (`0.0` on dry land/boulders,
    `0.33..12.0 m` over submerged bed) into that same buffer gives us **four features for zero extra GPU passes**:
    1. Depth-modulated wave speed `c^2(depth)` (realistic refraction around shallows/shoals),
    2. Exact Neumann shoreline reflection (`depth <= 0`),
    3. True Beer-Lambert depth tint (`exp(-depth * vec3(0.55, 0.22, 0.12))`: crystal-clear shallow aqua -> deep sapphire),
    4. Automatic gentle lapping shoreline foam (`0 < depth < 0.45 m`) + shallow underwater sun caustics!

### 3.3 Ocean Waves
- **Option 1 — 2D GPU FFT JONSWAP Ocean (`128×128` radix-2 butterfly via `kompute`):**
  - *Pros:* Very rich open-ocean cross-chop; awesome pure-Zig `kompute` FFT showcase.
  - *Cons:* 10–14 compute dispatches per frame (~0.7–1.2 ms on phone), visible periodic tiling over wide horizons unless
    doubled into 2 cascades, and requires a separate approximate CPU wave sum for zero-stall boat buoyancy (so boats
    can desync subtly from fine crests).
- **Option 2 — 8-Band JONSWAP-Weighted Directional Gerstner Waves + Radial Clipmap Ocean Mesh + Local 2D SWE Wake
  Overlay *(CHOSEN — Decision 3)*:**
  - *Pros:* Exact 1-to-1 CPU/GPU wave function (canoes & boats ride every crest and trough with millimeter accuracy,
    zero readback, 100% multiplayer determinism), zero periodic tiling across infinite horizons, natural coastal shoaling
    and breaking beach surf, ~0.10 ms GPU cost on phone, and composes cleanly with the `128×128` SWE grid for
    interactive wakes on top of rolling swells!
  - *Cons:* Slightly less fine high-frequency open-sea chop than a 256×256 dual-cascade FFT (largely masked by our
    2-octave animated capillary detail normals + wind-modulated whitecaps).
- **Option 3 — Hybrid (Gerstner default/phone + optional FFT detail cascade on Desktop Rich):** Best visual ceiling,
  extra compute pipeline to maintain.

### 3.4 Waterfall & Rapids Surface Look
- **Option 1 — Fast Universal Upgrade *(CHOSEN — Decision 5)*:**
  - Procedural lacy cellular foam breakup inside `stream_drop_fs.zig` (replaces smooth uniform blobs with crisp
    aerated whitewater sheets),
  - 48-quad rising sunlit volumetric mist plume at `plunge_pos_m` (catches noon & golden-hour shafts, ~0.04 ms),
  - Local shoreline & waterfall-spray wet-rock darkening + specular sheen in `land_shader.zig` (~0.02 ms).
  - Works identically at 60 fps on phones, WebGPU, and desktop with zero extra offscreen render targets.
- **Option 2 — Option 1 + Desktop-only Screen-Space Fluid Smoothing (2-pass narrow-range bilateral depth blur):**
  - Gives refractive smooth liquid surfaces on high-end desktop GPUs, but adds full-res offscreen depth/thickness targets
    and careful integration with OFT's HDR alpha channel (used for sky/god-ray occlusion!). Better as a dedicated
    optional Desktop-Ultra follow-up once the universal water system shines.

---

## 4. Detailed Architecture by Phase

### Phase W1 — Local 2D Shallow-Water Lake Ripple & Advected Foam Solver + True Depth Water Shader

#### 4.1 Compute Pipeline (`examples/cubyz/water_surface_kernels.zig` + `water_surface_kernels_tests.zig`)
- **Grid:** `128 × 128` (`16,384` cells), `cell_m = 0.25 m`, total span `32 × 32 m` around player, toroidally wrapped
  via integer anchor `(origin_cx, origin_cy)` (`gx = cell_x & 127`, `gy = cell_y & 127`).
- **Storage Buffers (6 buffers, `~640 KiB` total VRAM, strictly within WebGPU's 8-buffer floor):**
  1. `h_a: [16384]f32` (wave height ping-pong A, meters)
  2. `h_b: [16384]f32` (wave height ping-pong B, meters)
  3. `h_c: [16384]f32` (wave height ping-pong C, meters — 3-ring rotation avoids buffer copies!)
  4. `foam_a: [16384]f32` (advected whitewater foam ping-pong A, `0..1`)
  5. `foam_b: [16384]f32` (advected whitewater foam ping-pong B, `0..1`)
  6. `terrain_depth: [16384]f32` (`depth_m` in meters: `0.0` = solid shore/boulder/islet, `> 0` = open water depth)
  7. `visual: [16384]Vec` (**packed FS output:** `.x = dh/dx`, `.y = dh/dy`, `.z = depth_m`, `.w = foam` — `256 KiB`!)
- **3 Tiny Kernels (`workgroup = 256`, 64 workgroups per dispatch):**
  1. `clearStrip`: clears newly entered toroidal border rows/columns on anchor shift so old wakes never wrap.
  2. `stepWaveAndFoam`:
     - Evaluates depth-modulated damped 2D wave PDE with Neumann shoreline reflection (`depth_n <= 0` uses `u_curr`)
       and 2 m outer sponge damping ring.
     - Injects up to **16 `RippleImpulse` sources** from uniform params (player feet, canoe bow/stern/paddles,
       splashing logs/stones, active `StreamChute` mouth surge) + GPU-hashed **raindrop rings** scaled by
       `params.rain_amount`.
     - Semi-Lagrangian foam advection along `(flow_x - 0.8 * dh_dx, flow_y - 0.8 * dh_dy)` + gentle decay (`* 0.988`)
       + crest/impact foam injection.
     - Hard-clamps `h in [-0.28, +0.28]` and `foam in [0, 1]` for ironclad numerical stability.
  3. `packVisual`: computes central-difference slopes `(dh/dx, dh/dy)` (zeroed cleanly at solid shore borders to prevent
     dark rim artifacts) and writes `.{ dh_dx, dh_dy, depth_m, foam }` into `visual`.
- **CPU Twin Unit Tests (`test-water-surface`):**
  - Concentric ring propagation speed & symmetry on uniform depth,
  - Exact Neumann reflection off a solid shoreline wall (energy bounces back, zero leakage into dry land),
  - Unconditional stability over 600 steps under extreme impulse spam (zero NaNs, bounded amplitude),
  - Toroidal shift preserves an active wave ring in world coordinates without smearing,
  - Advected foam moves downstream from a creek mouth and decays smoothly.

#### 4.2 Host Manager (`examples/cubyz/water_surface.zig`)
- Lazy GPU init (`Pipe.initGpuLazy` + 1 kernel/frame `prepareKernel` — ready in 3 frames = 0.05 s, zero startup hitch!).
- Sleeps cleanly (0 compute dispatches) when no lake/ocean/stream water block lies within `36 m` of the player (e.g.
  high on a dry mountain peak or deep underground).
- **Incremental strip `depth_m` baker (`< 0.04 ms`):** Only scans newly exposed toroidal strip columns (or dirty edit
  boxes from `notifyBlockEdit`) via `ServerWorld.getLoadedBlock` with `TerrainGenerator.sampleColumn` fallback on
  unloaded fringes. Finds the water surface height `active_water_z` and exact submerged bed depth `depth_m` (up to
  `12 m`).
- **Auto-60fps Integration:** Shares `StreamDetail` / `AutoGovernor` notch:
  - `Rich` / `Standard` / `Coarse 2sub`: 2 wave substeps/frame (`dt = 1/120 s`).
  - `Ultra-Coarse` / `Coarse 1sub`: 1 wave substep/frame (`dt = 1/60 s`, still Courant `0.28 << 0.707`!).
  - `Off`: disables compute pass, water shaders fall back cleanly to enhanced analytical wind ripples + Beer-Lambert.

#### 4.3 Upgraded Lake & Bay Water Shader (`chunk_transparent_{dual,alpha}_fs{,_io}.zig`)
- Bind `water_surface: shader.StorageBuf(Vec, .read)` in Group 2, Binding 1.
- Pass 3 new uniforms in FS UBO (`water_grid_origin_cell`, `water_wind_rain`, `water_foam_tint`) — zero extra bind
  groups!
- Inside `shaderMain` (for `is_water` fragments):
  1. **World-space bilinear toroidal sample** of `water_surface` within the inner `28 × 28 m` smooth fade window
     (`smoothStep` blend to `0` across outer `2 m` so there is never a visible box seam!).
  2. **Composite Surface Normal:** `N = normalize(vec3(0,0,1) + vec3(-dh_dx, -dh_dy, 0) * swe_gain + windCapillaryGrad(wx, wy, time, wind_dir, wind_strength))`.
     Crisp expanding ripple rings catch razor-sharp sun glints, silver moonlight roads, and dancing orange campfire
     reflections at night!
  3. **True Beer-Lambert Depth Absorption:**
     - `eff_depth = lerp(4.0, sampled_depth_m, in_grid_blend)`
     - `trans = exp(-eff_depth * vec3(0.58, 0.22, 0.11)) * (1 - 0.85 * fresnel)`
     - Shallow shoreline (`0.1..1.2 m`) turns crystal-clear glass-aqua showing every underwater pebble and log; deep
       lake basins turn rich alpine sapphire-teal!
  4. **Lacy Procedural Shoreline & Wake Foam:**
     - `shore_lap = smoothStep(0.48, 0.04, eff_depth) * (0.55 + 0.45 * sinRad(time * 2.4 - eff_depth * 9.0 + wx * 0.7))`
     - `lacy = cellularFoamNoise(wx, wy, time, wind_dir)` (fast trigonometric-hash 2-octave lacy web, zero textures)
     - `foam = clamp01((sampled_foam * 1.15 + shore_lap * 0.55) * (0.45 + 0.75 * lacy))`
     - Foam lifts surface albedo toward bright sunlit whitewater and reduces transmittance naturally so wakes and
       lapping shore foam read vividly against deep blue water.

---

### Phase W2 — Visual Beauty Pass: Underwater Caustics, Wet Rocks, Lacy Waterfall Foam & Plunge Mist

1. **Wet Shoreline & Waterfall Spray-Zone Sheen + Underwater Sun Caustics (`examples/cubyz/shaders/land_shader.zig`):**
   - Pass 1 compact uniform `water_env = vec4(plunge_x, plunge_y, plunge_z, active_water_z)` (packed into existing
     land UBO — zero extra samplers or bind groups!).
   - **Shore & Waterfall Wetness:**
     - `shore_wet = smoothStep(0.65, -0.05, world_pos.z - active_water_z) * smoothStep(-1.5, 0.0, world_pos.z - active_water_z)`
     - `fall_wet = smoothStep(8.5, 2.5, dist(world_pos, plunge_pos))` (only when waterfall active)
     - `wet_mask = @max(rain_wet_mask, @max(shore_wet * 0.85, fall_wet * 0.90))`
     - Reuses `land_shader.zig`'s existing wet darkening (`-28%` porous rock albedo) and glossy sky-Fresnel + Blinn-Phong
       sun glints!
   - **Underwater Sun Caustics:**
     - On submerged upward-facing blocks (`depth_below = active_water_z - world_pos.z > 0.02` and `normal.z > 0.35`):
     - Dual-scrolling bright caustic ridge web attenuated by `exp(-depth_below * 0.38) * sun_vis * day_bright` adds
       dancing sunlit water ripples across sandy beaches and shallow rocky lakebeds!
2. **Lacy Whitewater Breakup in Waterfall & Rapids (`examples/cubyz/shaders/stream_drop_fs.zig`):**
   - Modulate foam alpha & brightness with flow-scrolled procedural high-frequency lacy cellular breakup (`foam_cell`)
     so dense plunging waterfall curtains show crisp streaking water filaments and frothy edges instead of smooth balls.
3. **Rising Sunlit Waterfall Plunge Mist (`examples/cubyz/stream_fluid.zig` + `stream_mist_{vs,fs}{,_io}.zig`):**
   - 1 tiny instanced draw call (48 soft camera-facing quads rising slowly out of `plunge_pos_m`, drifting downwind with
     `WeatherSnapshot.wind_dir`), lit with OFT sun/moon/sunset Mie glow and distance fog, fading cleanly outside 48 m
     (`< 0.04 ms`).
4. **Desktop Rich 2-Pass Screen-Space Narrow-Range Fluid Depth Smoothing (`stream_smooth_{splat,blur,comp}_{vs,fs}{,_io}.zig`):**
   - Activated **only** on Desktop Rich tier while the active waterfall/stream is within `60 m` (zero allocations and
     `0.00 ms` on phone/mobile or whenever `Auto (60 fps)` steps below Rich, where the universal lacy billboard path
     runs seamlessly).
   - **Zero scene-depth copy, zero new backend extensions:** runs immediately after `hiker_outline.renderMask` at the
     end of step 5 (when opaque terrain, transparent water, entities, and held viewmodel have finished with
     `hdr_scene_rt.depth_view`):
     1. **Thickness & Foam Splat:** `nextTextureModeRawReadOnlyDepth` into `fluid_thick_rt` (`.rgba16_float`,
        `BlendMode.additive`, `depth_mode = .less_equal_no_write`) accumulates optical thickness & aerated whitewater
        foam strictly in front of terrain/boulders/canoes.
     2. **Closest Surface Eye-Depth Splat:** renders particle spheres into `fluid_depth_a_rt` (`.rgba16_float`,
        `BlendMode.none`, `depth_mode = .less_equal`) sharing `hdr_scene_rt.depth_view` so hardware Z-testing occludes
        both behind canyon walls AND between overlapping droplets cleanly!
     3. **2-Pass Separable Narrow-Range Depth Filter (`fluid_depth_a_rt <-> fluid_depth_b_rt`):** Truong & Yuksel
        narrow-range bilateral H + V passes merge nearby droplets (within `0.45 m` depth range) into a continuous
        glossy liquid sheet while keeping razor-sharp cliff silhouettes.
     4. **HDR Liquid Composite:** blends reconstructed smooth-normal Fresnel glints, Beer-Lambert thickness clarity,
        and lacy foam directly onto `hdr_scene_rt` (feeding naturally into step 6 HDR Bloom!).

---

### Phase W3 — Connected Gameplay: Rideable Cedar Canoe & Whitewater Rapids (`Phase S4`)

1. **Unified CPU Water Query (`examples/cubyz/water_query.zig`):**
   - Single pure function `waterAt(world, world_pos, time_sec, wind) -> stream_chute.WaterSample`:
     1. Checks active landmark `StreamChute.flowAt(world_pos)` (waterfall & rocky chute).
     2. Checks loaded fluid block at `world_pos` (or column `water_level_z`):
        - If coastal/ocean (`water_level_z == sea_level_z` and `continentality < 0.42`): evaluates exact Phase W4
          8-band JONSWAP Gerstner height, normal, and orbital velocity (`.ocean`).
        - Else: evaluates alpine lake height + gentle wind surface drift (`.lake`).
   - Reused by `stepBoatBuoyancy`, `stepStreamBodyFlow`, player swimming, and `canoe.zig` so logs, players, and canoes
     transition **seamlessly** from waterfall plunge -> rocky rapids -> alpine lake -> open ocean!
2. **Rideable Cedar Canoe (`examples/cubyz/canoe.zig` + `physics.zig` + `entities_fx.zig` + `cubyz.zig`):**
   - **Physical Hull (`zimrphysics`):** Elongated canoe shape (`half_extent = .{ 0.44, 1.35, 0.22 }`, `mass = 38 kg`),
     6-point buoyancy (bow, mid-left, mid-right, stern + keel self-righting torque so crazy waterfall drops dunk the
     bow dramatically and roll back upright instead of getting permanently flipped!).
   - **Anisotropic Hydrodynamic Drag:** Low lengthwise drag (glides fast forward!), strong lateral keel drag (carves
     clean turns and lets you ferry diagonally across rocky rapids!).
   - **Juicy Paddling Controls (Desktop WASD + Mobile Touch Buttons):**
     - `[E]` near canoe: **Board / Disembark** (seats hiker inside hull; camera smoothly aligns to stern paddler view
       with natural horizon-stabilized wave roll).
     - `W`: alternating left/right forward paddle strokes (`0.75 s` stroke cadence — animates cedar paddle dipping left
       then right, injecting rhythmic side-offset `RippleImpulse` rings into the 2D SWE lake grid + splash SFX!).
     - `A` / `D`: draw/pry turning torque + subtle body lean to carve around boulders!
     - `S`: back-paddle brake & eddy turn (hold position above a rapid drop to pick your line!).
     - `Shift`: power stroke / wave brace (burst speed to punch over standing waves or launch off the waterfall lip!).
   - **Portage & World Presence:**
     - Starter cedar canoe resting half on the pebble shore near each trailhead clearing (immediate discovery!),
     - Craftable at camp (`2 firewood logs + 2 bark cord`),
     - Empty-handed `[R]` / portage carry lets you haul the canoe up the trail to the waterfall crest to run the drop,
     - `/canoe` slash command spawns a canoe right in front of the player for instant testing!
   - **Full Water Coupling:**
     - Exports its hull capsule (`WaterObstacle` slot 1) to `stream_fluid_kernels` (real 3D particle bow waves & spray
       in the waterfall/rapids!) AND emits bow + stern + timed paddle-dip `RippleImpulse` entries into `water_surface`
       (razor-sharp V-shaped Kelvin wake + alternating paddle vortex rings + trailing lacy foam across glassy lakes and
       ocean swells!).
   - **Multiplayer:** Replicates only the canoe's 1 rigid-body transform + rider ID via existing `ReplicatedBodyState`
     (zero water particle or ripple network traffic).

---

### Phase W4 — Rolling 3D Coastal & Open-Ocean Waves (Hybrid: Gerstner Base + Desktop Rich GPU FFT Detail)

1. **Shared CPU/GPU 8-Band JONSWAP Directional Gerstner Spectrum (`examples/cubyz/ocean_waves.zig`):**
   - 8 incommensurate directional wave trains spanning wavelengths `6.0 m` (mid swell) to `44.0 m` (deep ocean swell),
     directionally spread around live `WeatherSnapshot.wind_dir` and amplitude-scaled by `WeatherSnapshot.wind_strength`
     (gentle `0.35 m` rolling coastal swells in calm weather -> dramatic `1.35 m` storm swells in rain/gale!).
   - Exact Gerstner displacement `(dx, dy, dz)`, analytical surface normal, and crest Jacobian `J` (which gives
     physically accurate whitecap foam right on steep pinching crests!).
   - **Coastal Shoaling:** Damps swell amplitude smoothly by `smoothStep(0.35, 5.0, seabed_depth_m)` so swells steepen
     and break into foaming surf lines approaching sandy `.beach` shores, and meet the dry sand cleanly without clipping
     inland cliffs!
   - **Exact CPU/GPU Buoyancy:** Because the large swells (`6–44 m`) are analytical Gerstner on ALL tiers, CPU
     `waterAt()` matches the rendered swells 1-to-1 with zero GPU readback even when Desktop Rich FFT chop is enabled!
2. **Optional Desktop Rich `128 × 128` GPU FFT Detail Cascade (`examples/cubyz/ocean_fft_kernels.zig` + `ocean_fft.zig`):**
   - Compiled and dispatched **only** on Desktop Rich tier (and only within `140 m` of `.ocean`/`.beach` — `0.00 ms`
     inland and `0.00 ms` on mobile/WebGPU default!).
   - Pure-Zig `kompute` Stockham radix-2 2D IFFT synthesizing a high-frequency Phillips/JONSWAP micro-chop field
     (`0.4 m .. 6 m` wavelengths) into a `128 × 128` `Vec` SSBO (`{ disp_z, dh_dx, dh_dy, foam_chop }`, `256 KiB`).
   - Sampled in `ocean_surface_fs` at two incommensurate tile scales (`17 m` and `41 m`, rotated `37 deg`) so there is
     **zero visible tiling** all the way to the horizon, adding sparkling ocean chop normals and whitecap foam on top
     of the Gerstner swells!
3. **1-Draw-Call Radial Clipmap Ocean Mesh (`examples/cubyz/shaders/ocean_surface_{vs,fs}{,_io}.zig` + `renderer.zig`):**
   - Activates **only** when the player is within `140 m` of an `.ocean` / `.beach` sea-level basin (`0.00 ms` cost in
     inland alpine valleys like Emerald Valley!).
   - `96 × 96` concentric radial vertex-pulled grid (`zero VBOs`, 1 draw call, `~0.10 ms`) centered on camera XY at
     `sea_level_z`, highest triangle density (`~0.35 m` spacing) near the player/canoe and expanding logarithmically out
     to `160 m` where waves smoothly taper flat to match distant voxel sea LODs seamlessly!
   - Suppresses static flat voxel water top faces strictly on sea-level ocean columns inside the radial mesh radius
     (zero z-fighting, zero double-blending!).
   - Fragment shader shares the exact Beer-Lambert depth clarity, sky/sun/moon/campfire Fresnel glints, crest whitecap
     foam, beach surf foam, optional Rich FFT chop normals, AND samples the **`water_surface` 2D SWE SSBO** inside
     `32 m` so canoes and thrown stones carve crisp interactive wakes right across rolling 3D ocean swells!
   - Adds `/ocean` slash command in `world_sim.zig` (scans outward from player for the nearest `.beach` / `.ocean`
     shoreline and teleports cleanly onto the dry beach facing the rolling waves!).

---

## 5. Performance & WebGPU / Mobile Safety Checklist (Guaranteeing 60 fps on Web & Native)

| Guardrail | Target / Hard Limit | How This Plan Guarantees It |
|---|---|---|
| **WebGPU storage buffers per stage** | `<= 8` (spec floor) | `stream_fluid`: 8; `water_surface`: 7; `ocean_fft` (Desktop Rich): 5; `chunk_transparent`: 3 (`2 VS + 1 FS`); `ocean_surface`: 2 (`FS`: SWE + FFT) |
| **Bind groups per render pipeline** | `<= 4` (spec floor) | `chunk_transparent`: 3; `stream_drop`: 1; `stream_smooth_*`: 2; `ocean_surface`: 2 |
| **Total extra GPU VRAM** | `< 2.5 MiB` phone | `stream_fluid` `1.09 MiB` + `water_surface` `0.64 MiB` (`1.73 MiB` phone); Desktop Rich adds `ocean_fft` `0.64 MiB` + offscreen `.rgba16_float` SSFR targets only when Rich & active |
| **Mobile WebGPU shader compile hitch** | `0 ms` startup stall | Lazy `initGpuLazy` + 1 kernel/frame `prepareKernel` (`stream_fluid`, `water_surface`, and `ocean_fft`) |
| **CPU -> GPU synchronization / readback** | **ZERO readbacks** | All buoyancy & canoe physics use pure CPU `waterAt()` matching Gerstner swells identically |
| **Multiplayer bandwidth** | **0 bytes/s for water** | 100% local particles, 2D ripples, foam, and ocean waves; only canoe transform replicates |
| **Numerical stability** | Zero NaNs / blowups | Wave PDE Courant `<= 0.28 < 0.707`, Neumann shore BCs, sponge rim, semi-Lagrangian foam, hard clamps |
| **Adaptive 60 fps governor** | Holds `<= 16.6 ms` | `AutoGovernor` scales 3D particles (`8k -> 4k -> 2k -> 1k -> off`), 2D SWE (`2 sub -> 1 sub -> off`), and Desktop Rich SSFR + FFT toggles |
| **Zero-cost when away** | `0.00 ms` | Stream + SSFR sleep `> 60 m`, lake SWE sleeps `> 36 m` from water, ocean mesh + FFT sleep `> 140 m` from sea |

---

## 6. File Ownership & Minimal Touchpoints

| File | Status | Phase | Role |
|---|---|---|---|
| `examples/cubyz/water_surface_kernels.zig` + `_tests.zig` | **NEW** | W1 | Toroidal `128×128` 2D SWE wave + advected foam `kompute` kernels & CPU-twin tests |
| `examples/cubyz/water_surface.zig` | **NEW** | W1 | Proximity manager, incremental strip `depth_m` baker, 16-slot `RippleImpulse` collector |
| `examples/cubyz/shaders/chunk_transparent_{dual,alpha}_fs{,_io}.zig` | edit | W1 | Bind `water_surface` SSBO, Beer-Lambert depth clarity, crisp SWE normals, lacy shore/wake foam |
| `examples/cubyz/shaders/land_shader.zig` | edit | W2 | Shore & waterfall spray wet-rock sheen + shallow underwater sun caustics |
| `examples/cubyz/shaders/stream_drop_fs.zig` | edit | W2 | Procedural lacy whitewater foam texture breakup (universal 60 fps path) |
| `examples/cubyz/shaders/stream_mist_{vs,fs}{,_io}.zig` | **NEW** | W2 | 48-quad rising sunlit waterfall plunge mist |
| `examples/cubyz/shaders/stream_smooth_{splat,blur,comp}_{vs,fs}{,_io}.zig` | **NEW** | W2 | Desktop Rich 2-pass narrow-range screen-space fluid depth smoothing & HDR liquid composite |
| `examples/cubyz/water_query.zig` | **NEW** | W3 | Unified CPU `waterAt()` spanning waterfalls, streams, lakes, and coastal oceans |
| `examples/cubyz/canoe.zig` | **NEW** | W3 | Rideable cedar canoe dynamics, paddle strokes, boarding/portage, articulated hull boxes |
| `examples/cubyz/ocean_waves.zig` | **NEW** | W4 | Shared CPU/GPU 8-band JONSWAP directional Gerstner waves + coastal shoaling |
| `examples/cubyz/ocean_fft_kernels.zig` + `_tests.zig` + `ocean_fft.zig` | **NEW** | W4 | Desktop Rich optional `128×128` `kompute` Phillips/JONSWAP FFT chop detail cascade + CPU-twin tests |
| `examples/cubyz/shaders/ocean_surface_{vs,fs}{,_io}.zig` | **NEW** | W4 | 1-draw-call `96×96` radial clipmap ocean mesh + SWE wake overlay + optional Rich FFT detail |
| `examples/cubyz/physics.zig`, `renderer.zig`, `cubyz.zig`, `world_sim.zig`, `game_ui.zig`, `build.zig` | small hooks | W1–W4 | Wire managers, canoe boarding/touch UI, `/canoe` & `/ocean` commands, WGSL corpus |

---

## 7. Verification Gates (Every Phase Must Pass All Gates Before Moving On)

- **Every Phase:** `lint-check` (0 issues), `doc-sync` (0 drifted), `doc-gate`, `asset-corpus`, `corpus-refresh` +
  `WGSL corpus`, `spv2wgsl_check`, `wgpu_smoke`, `tripwires`, all unit tests (`test-cubyz`, `test-stream-fluid`,
  `test-water-surface`, `test-ocean-fft`), `cubyz -Dplatform=web -Dmode=release` (phone-testable standalone!), and
  `cubyz-server`.
- **Visual Headless Audits (`cubyz-headless -Dmode=release` on llvmpipe, 0 Vulkan validation errors, screenshots inspected):**
  - **W1 (`audit_lake_water.script`):** Glassy shore clarity + stone/wading concentric rings + shore reflection + rainy
    lake raindrop rings + waterfall cove foam delta + sunset glints!
  - **W2 (`audit_stream.script` + lake shore):** Glistening dark wet waterfall granite, sunlit underwater beach
    caustics, lacy waterfall foam, golden-hour plunge mist, AND both universal lacy billboard & Desktop Rich SSFR
    glossy liquid sheet!
  - **W3 (`audit_canoe.script`):** Starter canoe on beach, boarding & paddling across lake with crisp V-wake + paddle
    rings, and shooting down the rocky rapids + waterfall plunge!
  - **W4 (`audit_ocean.script`):** `/ocean` beach view in clear breeze & storm gale (both Gerstner default and Desktop
    Rich FFT detail), shoaling surf foam on sandy beach, and canoe riding rolling 3D ocean swells with interactive 2D
    wakes!
- **Real GPU & Phone Measurements (via Alex + `frame_costs.zig`):** Confirm 60 fps on RTX/Radeon native AND mobile
  WebGPU, with `Auto (60 fps)` keeping worst-case frame time `< 16.6 ms`.

---

## 8. Confirmed Decisions

1. **Decision 1 — Phase Order:** **DECIDED — Option A**
   - `W1 (2D Lake Ripples + Depth Clarity + Lacy Foam)` -> `W2 (Caustics + Wet Rocks + Waterfall Mist + Desktop Rich SSFR)` -> `W3 (Rideable Cedar Canoe)` -> `W4 (3D Ocean Waves)`.
2. **Decision 2 — 2D Shallow-Water Grid Size & Resolution:** **DECIDED — Option A**
   - `128 × 128` toroidal grid (`32 × 32 m` at `0.25 m` cells, `256 KiB` SSBO, ~0.12 ms on phone), governed by `Auto (60 fps)` (`2 sub` / `1 sub` / `off`).
3. **Decision 3 — Ocean Wave Engine (for OFT's existing `.ocean` & `.beach` biomes):** **DECIDED — Option C**
   - **Hybrid:** 8-band JONSWAP directional Gerstner swells on all platforms (1-to-1 CPU/GPU buoyancy, zero tiling, ~0.10 ms on phone) + optional `128 × 128` GPU FFT high-frequency chop detail cascade on Desktop Rich tier (dual-scale anti-tiled normals & micro-foam) + `water_surface` 2D SWE wake overlay.
4. **Decision 4 — How Players Get & Use the Cedar Canoe:** **DECIDED — Option A**
   - Starter canoe pulled up on every trailhead lake beach + craftable at camp (`2 firewood logs + 2 bark cord`) + portage carry + `/canoe` slash command.
5. **Decision 5 — Waterfall & Rapids Surface Look Upgrade:** **DECIDED — Option B**
   - Universal 60 fps path (procedural lacy cellular foam inside `stream_drop_fs` + 48-quad rising sunlit plunge mist + wet dark granite sheen in `land_shader`) **plus** Desktop-only 2-pass screen-space narrow-range fluid depth smoothing on Desktop Rich tier (zero scene-depth copies, reusing `hdr_scene_rt.depth_view`, auto-bypassed on mobile/lower tiers).

---

## 9. Decision Journal

- *2026-12-26:* Studied `examples/cubyz/shaders/chunk_transparent_{dual,alpha}_fs{,_io}.zig`, `chunk_opaque_vs.zig`,
  `land_shader.zig`, `hdr_composite_fs.zig`, `terrain.zig`, `weather_fx.zig`, `physics.zig` (`stepBoatBuoyancy`,
  `spawnBuoyantBoat`), `renderer.zig`, and `src/shader_interface.zig` / `src/shader_runtime_wgpu.zig` (`StorageBuf` in
  FS). Verified zero-copy Compute -> FS SSBO binding in Group 1 Binding 1 (3 bind groups total), confirmed OFT already
  has `.ocean` & `.beach` biomes (`sea_level_z = 0`), existing rain `wetness` shading, and existing 4-corner `.boat`
  buoyancy. Drafted unified 4-phase master plan `src/notes/oft_water_system_plan.md` awaiting Simon's decisions.
- *2026-12-26 — Decision 1 = A:* Simon chose **Option A** (`W1` -> `W2` -> `W3` -> `W4`).
- *2026-12-26 — Decision 2 = A:* Simon chose **Option A** (`128 × 128` toroidal 2D SWE grid covering `32 × 32 m` at `0.25 m` cells, governed by `Auto (60 fps)`).
- *2026-12-26 — Decision 3 = C:* Simon chose **Option C** (Hybrid ocean: 8-band JONSWAP directional Gerstner swells for universal 60 fps & exact CPU/GPU buoyancy + optional `128 × 128` `kompute` GPU FFT detail cascade on Desktop Rich tier + 2D SWE wake overlay).
- *2026-12-26 — Decision 4 = A:* Simon chose **Option A** (Starter cedar canoe on every trailhead lake beach + camp craft + portage carry + `/canoe` slash command).
- *2026-12-26 — Decision 5 = B:* Simon chose **Option B** (Universal 60 fps lacy cellular foam + 48-quad plunge mist + wet dark granite sheen, PLUS Desktop-only 2-pass screen-space narrow-range fluid depth smoothing on Desktop Rich tier reusing `hdr_scene_rt.depth_view` after `hiker_outline.renderMask` with zero scene-depth copies).
- *2026-12-26 — Phase W1 Complete & Visually Audited (`zimr_neon3`):* Implemented the local `128 × 128` toroidal 2D shallow-water ripple + advected foam solver (`water_surface_kernels.zig`, `water_surface_kernels_tests.zig`, `water_surface.zig`, `shaders/water_surface_shading.zig`, zero-copy Group 2 Binding 1 SSBO in `chunk_transparent_{dual,alpha}_fs{,_io}.zig`, dynamic splash body export in `physics.zig`, `StreamFluidRenderer` notch & cove coupling, and `audit_lake_water.script`).
  - **First-pass headless audit catch & polish:** Initial 5-shot llvmpipe screenshots showed crisp ripples & raindrop craters, but per-frame unscaled wading foam + broad `0.58 m` shore band + solid foam floor created a milky foreground cloud. Fixed by switching `evaluateLakeFoam` to threshold-erosion cellular lace (`lacyFoamWeb` dual-scale organic veins with clear turquoise water pinholes), narrowing the shore-lap band to the real `0..25 cm` contact seam, lowering per-frame foam injection + raising decay (`0.62/s`), zeroing idle standing foam, amplifying SWE slope response (`1.65x`), and adding reflected horizon-vs-zenith sky gradient (`skyReflectionColor`).
  - **Verified:** `lint-check` (0 issues), `doc-sync` (0 drifted across 8 docs), `doc-gate` (23 pages), `corpus-refresh` (`124` shaders, `spv2wgsl --strict` sampler uniformity), `test-water-surface` (`6/6`), `test-stream-fluid`, `test-cubyz` (`281/281` — `287/287` combined), `cubyz-server`, `cubyz -Dplatform=web -Dmode=release` (`633/633` steps), and 5-shot headless Vulkan audit `audit_lake_water.script` (`615/615` frames, `0` validation errors, `0` warnings). Ready for Simon review/push or continuing straight into Phase W2.
- *2026-12-26 — Phase W1 Merged & Pushed (`01c882e`), Phase W2 Complete & Visually Audited (`zimr_neon3`):*
  - Merged `origin/main` (`6942be1`, Neon2 Wave 4–7 linear Rec.709 HDR + `water_fx.zig` + 70mm AgX film), fused `water_fx.skyMirrorReflection`/`shoreFoam` cleanly with 2D SWE ripples & Beer-Lambert depth clarity, calibrated `stream_drop_*`/`stream_ribbon_*` to linear Rec.709 per Alex's sunset catch, and landed Phase W1 onto `origin/main` (`01c882e`).
  - **Implemented Phase W2 (all 4 pillars, Decision 5 = B):**
    1. **Wet Shoreline & Waterfall Granite Sheen (`land_shader.zig`, `chunk_{opaque,bounced}_fs_io.zig`, `renderer.zig`):** Darkens porous granite/sand/bark along the `0..0.68 m` lake shore collar and `10.5 m` waterfall spray zone with sky Fresnel + sun/moon glints on vertical dripping cliffs (`sheen_face`), complementing existing `water_fx.sunCaustics`.
    2. **Universal 60 fps Lacy Cellular Whitewater (`stream_drop_{common_io,vs,fs}.zig`):** Flow-scrolled `lacyFoamWeb` edge breakup + neighbor-cohesion spray sizing (`dens[2]`) so core curtains stay volumetric while stray droplets shrink into fine mist beads.
    3. **48-Quad Rising Sunlit Plunge Mist (`stream_mist_{common_io,vs,fs}{,_io}.zig`, `stream_fluid.zig`):** Zero-VBO billowing puffs drifting downwind with `WeatherSnapshot.wind_dir` + linear HDR Mie sun/golden-hour alpenglow + campfire warmth + OFT fog.
    4. **Desktop Rich Zero-Copy 2-Pass Narrow-Range SSFR (`stream_smooth_{splat,depth,thick,blur,comp}_{vs,fs}{,_io}.zig`, `stream_fluid.zig`):** Reuses `hdr_scene_rt.depth_view` read-only right after `5g` held tools (zero scene-depth copies, zero allocations on phone/lower tiers), point-sampled ping-pong `.rgba16_float` depth with 11-tap `21×21 px` Truong & Yuksel narrow-range bilateral smoothing (`range = 0.95 m, sigma_r = 0.42 m`), slope-clamped minimum-jump one-sided normals, `water_fx.skyMirrorReflection`, Beer-Lambert optical thickness, weight-normalized lacy foam, and density-normalized `8k` Clavet pressure (`rest_density = 14.5`).
  - **Fixed Simon's live backcountry creek side-ejection bug (`stream_fluid.zig`):** Replaced cross-bank `±3 m` gradient sampling in `findBackcountryCreekSource` (which stepped onto higher embankments and spawned emitters in the forest shooting sideways across streams) with a bidirectional `is_stream` channel tracer (`recenterOnStreamChannel` + `stepAlongStreamChannel`) + host regression test proving every emitter sits strictly on `col.is_stream` and aims downstream along the carved channel.
  - **Visual audit & polish (`audit_stream.script` — 7 shots including Desktop Rich SSFR noon & sunset):** Caught & fixed unnormalized additive foam saturating SSFR into opaque white/pink, widened bilateral blur footprint + slope-clamped droplet boundary creases, and normalized `8k` pressure stiffness. Final 7-shot Vulkan audit ran `789/789` frames with `0` validation errors and `0` warnings; `135` WGSL corpus shaders, `293/293` unit tests, `cubyz-server`, and `-Dplatform=web -Dmode=release cubyz` all green.


