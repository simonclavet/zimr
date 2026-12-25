# `zimr` Ray Tracer v3 — 60 fps Game Engine & 10-Second Studio Renderer Plan

**Status:** FINAL, and under way since Dec 23. Simon agreed to the seven decisions (section 5) as one list and gave the go: "All good. Begin". An eighth, D8, came on Dec 24 and was decided that evening. Since then the light of the voxel game comes first (`cubyz_light_plan.md`). Since Dec 25 Frank goes on with this plan beside it, beginning with D8's first step. The order of the work heads section 4; the journal (section 7) says where it stands.  
**Date:** 2026-12-22  
**Baseline:** `zimr` at commit `73cbabd` (`BVTree` + Wavefront Path Tracer + SVGF + Textured Principled PBR + Volumetric Beer-Lambert Glass, Stages P0–P10 complete).

---

## 1. Vision & Dual-Target Contract

We are evolving `zimr`'s ray-tracing stack from a showcase example into a **scalable, game-ready rendering and spatial-query engine** that hits two demanding targets from the **same pure-Zig codebase, same `BVTree`, and same <= 8-storage-buffer GPU contract**:

| Dimension | Target 1 — **Best Possible Image at 60 fps** (Real Game) | Target 2 — **Studio-Grade Image in 10 Seconds** (Hero Still / Photo Mode) |
|---|---|---|
| **Frame / Render Budget** | **<= 16.6 ms / frame** (desktop GPU) · **16–33 ms** (mobile WebGPU) | **10.0 s wall-clock** (adaptive budget, tile-chunked, TDR-safe) |
| **Resolution** | `1280×720` (desktop) · dynamic aspect-matched (`~65k–130k px` mobile) | `1920×1080` or `1280×720` (desktop) · `960×540` (web) |
| **Samples** | **1 spp / frame** + Temporal SVGF (`16–24` effective samples) + ReSTIR DI (`~32–200` effective light samples/px) | **64–512+ adaptive spp** (variance-guided: focuses rays on caustics, penumbras, and glossy interiors) |
| **Lighting** | Many dynamic lights (torches, headlights, muzzle flashes, emissive panels, HDRI sky) via **ReSTIR DI** (D3); the light that has bounced from **cells kept in the world** (D7) | Full unbiased **MIS NEE** across **HDR `.hdr` IBL (2D CDF)** + **Emissive Mesh CDF** + analytical lights |
| **Materials** | Principled PBR, **normal maps**, **alpha-masked foliage**, clearcoat, metallic, volumetric glass | Exact same BSDF + textures (zero material discrepancy between 60 fps gameplay and 10 s photo mode!) |
| **Motion** | Smooth camera orbit + moving/deforming game entities with **zero reset-to-noise flicker** (screen-space motion vectors + history clamping + the tree over the entities built anew each frame) | Optional camera/object **motion blur** + thin-lens DoF + pure-Zig PNG export |
| **Game Integration** | First-class **`RtWorld`** (`src/raytracer_world.zig`) **+ `RtRenderer`** (`src/raytracer.zig`) API + shared CPU `BVTree` raycast/occlusion/overlap queries | Press one key (Photo Mode) inside any game to freeze gameplay and converge a 10-second studio still! |

### Architectural Invariants (Non-Negotiable)
1. **Zero external dependencies:** 100% pure Zig + `zimr` (including `.hdr` Radiance RGBE codec, Sobol/blue-noise tables, ReSTIR DI, Temporal SVGF, parallel CPU builder).
2. **Strictly <= 8 GPU storage buffers** across every kernel (guaranteed portable on WebGPU, mobile Adreno/Mali, and native Vulkan).
3. **Zero `f32 ↔ u32` bitcasts** in GPU kernels (proven necessary for mobile GPUs with FTZ / NaN-quieting).
4. **Loop-free, lean Wavefront stages** (`<= ~125 KB` peak WGSL, compiled lazily 1 stage at a time so mobile browsers stay responsive and never hit QGLC/Adreno megakernel miscompilation).
5. **Fat and flat, data-oriented Zig:** plain handles, flat arrays, explicit allocators, zero OOP/vtables, clean separation between geometry (`bvtree.zig`), codecs (`codecs.zig`), dynamic compute host (`compute_host.zig`), GPU kernels (`src/gpu/rt_kernels.zig`), and game/studio orchestration (`src/raytracer.zig`).
6. **Ground-truth convergence oracle** *(reworded Dec 23: this said that every approximation must match, which D3's step 3 and D7's cells do not)*: every real-time approximation (ReSTIR DI, D7's cells, Temporal SVGF) is measured against the unbiased 10-second reference path tracer on static scenes (PSNR/RMSE), and its error and the light it loses are written down and bounded. D3's steps 1 and 2 must match it on average. `GPU <-> CPU parity: PASS` on core trace/shade stages.

---

## 2. Deep Study of Current `zimr` Foundations (Verified in Code)

Before designing, we audited the exact capabilities and bottlenecks in the repository:

1. **The web's kernels carry no buffer length; the Windows ones do** *(corrected Dec 23: this said that neither did)*:
   - WGSL: `spv2wgsl` drops the length on purpose (`storageArrayType` in `src/spv2wgsl.zig`), so a kernel takes the length of the buffer it is given: `struct kbuf_nodes_block { field_0: array<u32> }`.
   - SPIR-V, which Windows runs: each `Buffers` field keeps its declared length (`OpTypeArray`; `kompute.bind` declares the field's own array type). Read in the raytracer's `native.spv` of Dec 21: `kbuf_nodes` 4,194,304, `kbuf_accum` 921,600. An index past the declared length is undefined there, whatever buffer is bound.
   - **Bottleneck found:** `src/compute_host.zig:1243` sizes every GPU buffer strictly from `@sizeOf(@FieldType(Buffers, fname))`. That forces every app to pay fixed compile-time VRAM (55 MiB web / 154 MiB native) and prevents resizing resolutions (e.g. 720p 60 fps ↔ 1080p 10 s still) or scaling triangle counts (10k mobile game ↔ 2M desktop scene) at runtime.
   - **Fix:** D2 (section 5), which lists what it takes.
2. **Showcase GLBs ALREADY carry unused PBR detail maps (verified via GLB JSON inspection):**
   - `assets/models/damaged_helmet/damaged_helmet.glb`: carries `normalTexture` (`index: 4`) and `occlusionTexture` (`index: 3`).
   - `assets/models/barn_lamp/anisotropy_barn_lamp.glb`: carries `normalTexture` (`index: 0`), `occlusionTexture` (`index: 1`), `KHR_materials_clearcoat`, and `KHR_materials_anisotropy`.
   - `src/codecs.zig:12484-12487` **already parses** `normal_texture` and `occlusion_texture` indices! We only need to parse `normalTexture.scale`, `occlusionTexture.strength`, `alphaMode`/`alphaCutoff`, and `KHR_materials_clearcoat` (~35 LOC).
3. **Current `src/codecs.zig` has no `.hdr` (Radiance RGBE) codec:**
   - Pure-Zig Radiance `.hdr` (RGBE + old/new adaptive RLE) decoding is ~120 lines and immediately usable by **both** `z.pbr3d` skyboxes/IBL and `z.raytracer`!
4. **Shared `compute_kernel_cache` in `build.zig`:**
   - `build.zig` already caches compiled SPIR-V/WGSL compute kernel modules by source path + options. Exporting one shared `raytracer_compute_kernel` spec in `build.zig` lets `zimr_raytracer_v2` AND any future 3D game share the exact same compiled ray-tracing kernels with zero duplicate build time or launcher bloat.
5. **Native threading vs. browser workers (`src/native_os.zig`, `src/jobs.zig`):**
   - Native desktop builds cleanly use `std.Thread.spawn` + `std.Thread.getCpuCount()` (already used by `startSuperTrackJudgement` and `physicsThreads` in `tools/geno_trainer.zig`), while browser builds stay single-threaded (or offload via `z.jobs` Web Workers) behind a `comptime !builtin.target.cpu.arch.isWasm()` gate.
6. **Current standalone bundle footprint:**
   - `zig-out/standalone/zimr_raytracer_v2.html` is `10.55 MiB`, of which `assets/models/bunny.obj` raw ASCII text accounts for **~3.0 MB** (~4.0 MB base64-encoded inside HTML!). Converting `bunny.obj` to compact binary `.glb` (`~900 KB` raw) or baking via `tools/bake_model.zig` immediately recovers ~2.8 MB of standalone bundle size for HDRIs and new assets.
7. **The WebGPU sample `cornell`** *(read and rebuilt on the processor on Dec 23; Simon: "Maybe there is inspiration there? This result is nice and fast")*:
   - It follows no path from a pixel. Each frame 262,144 photons leave the lamp, meet five walls each and leave light in a light map of 256 × 256 texels a wall; the picture draws the walls with that map, one read a pixel.
   - Hence its speed and its calm: every pixel and every later frame share the light, a turning camera costs nothing, and 19 walls need no tree.
   - Where it is wrong: its walls bounce light as blurred mirrors do, yet are drawn as matte; a texel does not know its own area, so its boxes come out 8 to 30 times too dark beside the floor (seen by rebuilding it). It never forgets, so nothing in it may move. Every surface needs its own rectangle of texels.
   - **Worth taking: the light is kept in the world, not on the screen.** That is D7.
8. **cubyz, the voxel game, as it lights its world today** *(read on Dec 23, nothing changed in it; Simon: "look at our cubys port renderer. Start to think about which parts of our raytracer could be useful there")*:
   - The sun and the moon shade through a map 96 m wide: nothing farther casts a shadow. Torches and daylight are counted block by block, one chunk at a time: flat steps, and errors along the chunks' borders. A campfire's shadow looks for its blocks and finds none. A closed cave is lit by day, at a third of the open shade. Water mirrors the fog's colour, not the world. Creatures and people neither cast a shadow nor stand in one. *(Charlie3 repaired two of these the same afternoon: the campfire's shadow, and ground drawn dark along the chunks' borders.)*
   - It draws triangles straight to the screen: no G-buffer, no motion vectors, no memory between frames. A pixel's shader there can read a buffer, so it can send a ray itself.
   - **What fits:** the shadow ray; D7's cells, one on each face of a block; one mirror ray for water; `z.BVTree` for what moves (creatures, people, logs); the path tracer as it is, for the hiker's photos.
   - **What does not:** the triangle trees for the blocks (a block is one bit, the world in view 1 MB, and a ray walks through it directly); the denoiser, which needs what the second point lacks; the glossy materials and the glass.
   - Tried on the processor: the measures are under D5, choice (c).
9. **What today's picture costs on the GPU** *(measured on Dec 23 on the laptop's RTX 5060, at 1280 × 720, one sample a pixel, the denoiser on; by the GPU's own clock, means of 30 frames)*. Milliseconds, for one ray from every pixel and for the whole frame:

   | Scene | The eye's ray | Its shadow ray | The first bounce | Its shadow ray | Frame, 1 bounce | 2 bounces | 6 bounces |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | Cornell | 1.7 | 1.3 | 2.6 | 1.1 | 4.8 | 8.5 | 23 |
   | Helmet, 15k triangles | 3.5 | 2.1 | 6.0 | 1.6 | 7.6 | 15 | 24 |
   | Grid, 2k, all over the screen | 4.8 | 2.8 | 8.0 | 2.2 | 9.7 | 20 | 29 |
   | Garden, 48k, copies of three objects | 9.1 | 3.7 | 10.1 | 2.9 | 15 | 28 | 59 |

   - The scenes with glass, at their 10 bounces: the lamp 37 ms, the bunny 41, the dragon 49.
   - **The rays are nearly all of it:** 79 to 95 % of a frame from two bounces on. The denoiser and the tone curve take 0.7 to 1.2 ms, the shading 0.5 to 2.7, the rest half a millisecond.
   - **For the 60 fps:** the frame this plan aims at sends the eye's ray, two shadow rays (D3) and 1.2 to 1.7 rays for the bounced light (D7). At these prices it takes 9 to 10 ms in Cornell, 17 to 20 for the helmet, 22 to 26 for the grid and 31 to 36 in the garden; a frame has 16.7. **So the rays must become about twice as fast, or the picture smaller** (960 × 540 has 56 % of the pixels). The choices: D8, open.
   - Six bounces, which is D7's (a), take 17 to 44 ms more than one: never at 60 fps, so D7's (b) has no rival there.
   - The narrow tree (BVH2) makes the helmet's frame 39 % longer. The triangle's test matters little: Moeller's 6 % shorter, Woop's 4 % longer than Pluecker's. A tree built with more care gains nothing (3 % longer), with less care costs 16 %.
   - The card's own speed moves by some 10 % from one run to the next: Cornell with six bounces took 21.5 to 23.7 ms.
   - To take them again: `examples/zimr_raytracer_v2/gpu_times.script`, whose head says how. By hand: the keys T (the times), H (1280 × 720) and [ ] (the bounces).

---

## 3. How It Scales — Architecture & 8-Buffer Memory Map

### 3.1 Clean Engine Layering (Fat & Flat, Zero Monolith Coupling)

```
┌────────────────────────────────────────────────────────────────────────────┐
│  Applications / Games                                                      │
│  • examples/zimr_raytracer_v2/  (Studio showcase, 10s hero, A/B lab)       │
│  • examples/cubyz/              (D5: the first game, by its own plan)      │
│  • examples/rt_game_demo/       (Small 60 fps game: asked again, Stage 6)  │
│  • Any future zimr 3D game importing `z.bvtree` and/or `raytracer`         │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │
┌───────────────────────────────────▼────────────────────────────────────────┐
│  src/raytracer.zig   — High-Level Engine Facade (Game & Studio)            │
│  • `RtWorld` (`raytracer_world.zig`):                                      │
│               flat handle pools (Mesh/BLAS, Material+Atlas, Entity+PrevXfm,│
│               Analytical+Emissive Lights, HDRI EnvMap + 2D Alias/CDF)      │
│  • `RtRenderer`: owns dynamic `Pipe` + `GpuArenaLayout` + history ping-pong│
│                  Profiles: `.game_60fps`, `.interactive`, `.studio_10s`    │
│  • Composable passes: `syncWorld`, `renderFrame`, `renderPhotoBudget`,     │
│                       `tracePrimaryGbuffer`, `traceRestirDi`,              │
│                       `updateLightCells` (D7), `traceDiffuseGi`,           │
│                       `denoiseTemporalSvgf`, `tonemap`                     │
└───────────┬───────────────────────┬──────────────────────────┬─────────────┘
            │                       │                          │
┌───────────▼──────────┐ ┌──────────▼─────────────┐ ┌──────────▼─────────────┐
│ src/bvtree.zig       │ │ src/gpu/rt_kernels.zig │ │ src/compute_host.zig   │
│ • Pure CPU geometry  │ │ • Single-source Zig    │ │ • `initGpuSized()`     │
│ • Parallel SAH build │ │   -> SPIR-V/WGSL/CPU   │ │ • `resize()`           │
│ • Open-Merge TLAS    │ │ • Strictly <= 8 bufs   │ │ • Lazy async compile   │
│ • Motion-blur bounds │ │ • Loop-free Wavefront  │ │ • Range readbacks      │
│ • Game CPU queries:  │ │ • Dynamic layout via   │ │                        │
│   raycast / occluded │ │   `Params` offsets     │ │ src/codecs.zig         │
│   / sphereOverlap    │ │                        │ │ • `.hdr` RGBE codec    │
│ • Zero GPU deps!     │ │                        │ │ • glTF normal/alpha/cc │
└──────────────────────┘ └────────────────────────┘ └────────────────────────┘
```

### 3.2 Dynamic `GpuArenaLayout` — Fitting Everything Inside 8 Storage Buffers (Every Buffer < 128 MiB!)

Instead of hardcoded compile-time offsets, `GpuArenaLayout.compute(spec)` calculates every sub-region offset and total byte size dynamically from the active resolution `(W, H)`, geometry budget `(max_tris, max_instances)`, atlas size `(atlas_w, atlas_h)`, and HDRI resolution `(env_w, env_h)`. Every offset is uploaded in `Params` (or a compact 16-word layout header in `b_stats` / `b_materials` slot 0) so **one compiled shader binary handles every tier from a `176×368` phone to a `1920×1080` 2M-triangle desktop studio render**:

| # | Storage Buffer | Type | Sub-Regions Packed (Zero Overlapping Live Ranges!) | Mobile Game (`240×480`, 64k tris) | Desktop 60 fps (`1280×720`, 400k tris) | Desktop 10s Studio (`1920×1080`, 1.5M tris) |
|---|---|---|---|---:|---:|---:|
| **1** | `b_nodes` | `u32` | TLAS + BLAS (`BVH2` or `QBVH8`) + bottom-up GPU refit schedule | 4.0 MiB | 25.0 MiB | 92.0 MiB |
| **2** | `b_prims` | `u32` | Raw triangle vertices `(v0, v1, v2)` (9 `f32`/tri) | 2.2 MiB | 13.7 MiB | 51.5 MiB |
| **3** | `b_prim_meta` | `u32` | `[0..tri_meta)` 8 words/tri (IDs, oct normals, Q4.11 UVs, `alpha_mask` bit) · `[atlas..)` RGBA8 2D Atlas (albedo, MR, **normal**, emissive, alpha) · `[env_rgbe..)` **HDRI RGBE/RGB9E5 pixels** + **2D Alias/CDF table** | 6.5 MiB (`1024²` + `256×128` HDRI) | 29.0 MiB (`2048²` + `512×256` HDRI) | 78.5 MiB (`2048²` + `1024×512` HDRI) |
| **4** | `b_instances` | `Vec` | `[0..inst_curr)` TLAS instances (4 `Vec`/inst: `world_to_obj` + BLAS root) · `[inst_prev..)` **Prev-frame `obj_to_world`** (3 `Vec`/inst, for dynamic entity motion vectors!) · `[lights..)` **Unified Light Table** (emissive tris + point/spot/rect lights, 4 `Vec`/light + power CDF) | 0.4 MiB | 1.5 MiB | 4.0 MiB |
| **5** | `b_materials` | `Vec` | `[0..max_mats)` Materials (**8 `Vec`/mat**, power-of-two: albedo, emission, PBR/IOR/clearcoat, Beer-Lambert `sigma_a`, `base_color_rect`, `mr_rect`, `emissive_rect`, `normal_rect` + `normal_scale` + `alpha_cutoff`) · `[stbn..)` **64×64×8 Spatiotemporal Blue-Noise / Sobol table** (`128 KiB`) | 0.2 MiB | 0.2 MiB | 0.2 MiB |
| **6** | `b_accum` | `Vec` | `[0..W*H)` Progressive / current HDR sum (`.w = spp`) · `[hist_a..+W*H)` **Temporal History A** (`xyz = filtered_hdr, w = history_len`) · `[hist_b..+W*H)` **Temporal History B** (ping-pong swap, zero copy!) · `[moments..+W*H)` **Temporal 1st/2nd luminance moments + specular history** · `[wf_or_ping..)` Wavefront float scratch (aliased with `denoise_ping`!) · `[denoise_pong..+W*H)` Wavelet pong | 16.8 MiB | 86.3 MiB *(720p)* | **94.9 MiB** *(1080p studio disables temporal history planes—only `accum + wf_ping + pong` = 3 planes!)* |
| **7** | `b_display` | `u32` | `[0..W*H)` Tonemapped RGBA8 display (`DrawComputeImage`) · `[wf_u32..)` Wavefront integer state · `[gbuf_a..+W*H*4)` **4-word G-buffer A** (`oct_norm`, `depth`, `albedo|kind`, `inst_id|rough8`) · `[gbuf_b..+W*H*4)` **4-word G-buffer B** (ping-pong prev frame, zero copy!) · `[restir_a/b..+W*H*4×2)` **ReSTIR DI reservoirs** (`4 u32/px` curr + prev) | 9.5 MiB | 63.8 MiB *(720p)* | **43.6 MiB** *(1080p studio skips prev-gbuf & ReSTIR planes!)* |
| **8** | `b_stats` | `u32` | Atomic telemetry, peak stats, atomic bounds, adaptive tile convergence flags (256 words) · `[cells..)` **D7's cells of light** (12 words each; 32,768 on a phone is a first guess, 131,072 on the desktop, none for the still) | 1.5 MiB | 6.0 MiB | 1 KiB |
| | **TOTAL VRAM** | | **Max single binding always < 95 MiB (safe under 128 MiB floor!)** *(rows 6 and 7 counted again Dec 23, plane by plane; 1 to 5 not)* | **~42 MiB** | **~226 MiB** | **~365 MiB** |

> **Why this memory map scales so cleanly:**
> * **Mode-aware plane allocation:** 60 fps Game mode enables Temporal History + Dual G-buffer + ReSTIR Reservoirs at `720p` (peak single buffer = `86.3 MiB`). 10-second Studio mode switches those exact same slots to `1080p` high-res progressive `accum + variance + ping/pong` without needing dual temporal planes (peak single buffer = `94.9 MiB`—still strictly `< 128 MiB`!).
> * **Ping-pong by offset swap (zero GPU-to-GPU copies):** Swapping `hist_a ↔ hist_b`, `gbuf_a ↔ gbuf_b`, and `restir_a ↔ restir_b` costs **0 bytes of bandwidth**—just flip two `u32` offsets in `Params` each frame!
> * **Optional `f16` (RG16F/RGBA16F packed into `u32` via pure integer math or native half-float):** If we later want `1440p` Temporal SVGF + ReSTIR under 128 MiB per buffer, packing temporal history / moments into 2 `u32`s (`RGB9E5` shared exponent + `u16` history!) halves `b_accum` cleanly without breaking any shader interface.

---

## 4. Deep Technical Breakdown by Stage

**The order of the work (D6: (b), the 60 fps first).** The stages keep their numbers, but are done in this order:
1. **The voxel game's light** (D5; Simon's main priority since Dec 24), by a plan of its own, `cubyz_light_plan.md`. Its foundations run in a lab, `examples/forest_light`. It needs none of the stages, but for its photo on the web, which needs Stage 1's buffer sizes. *Steps 2 to 9 wait until Simon names them again.*
2. **Stage 1.** The tests move first (D4; *done Dec 23*). Then the GPU's time for today's picture at 720p, kernel by kernel, on which the 60 fps rest (*done Dec 23: section 2, item 9*). Then D2's first check (*done Dec 23: D2*), and the rest.
3. **Stage 2's lights alone** (item 5), with a scene to see them in: rooms and torches, as in the measures of D3 and D7. The showcase has none: in each of its scenes one light is sampled. Then the GPU's time for one and for two shadow rays a pixel, before anything is built on them.
4. **D7's cells** (Stage 4, item 4).
5. **Stage 3**: the motion vectors, and the denoiser that remembers.
6. **The rest of Stage 4**: D3's steps 2 and 3.
7. **The rest of Stage 2**: skies from images, normal maps, clearcoat, cut-out leaves, AgX. The checks of Stages 3 and 4 then run again, for these change what the denoiser sees.
8. **Stage 5**: the ten-second still.
9. **Stage 6**: the small game is asked again; the seam for raster games; the tutorial's chapters.

How the GPU is timed: on Windows a pipe can time each of its kernels (`enableTimings` in `src/compute_host.zig`); the raytracer's example shows them with the key T, and writes them into its log every 30 frames. On a web page zimr times the drawing passes alone, where the device allows it (the profiler's GPU time): enough for cubyz's ray, which is cast while drawing, but a phone's kernels are timed by its frames.

### Stage 1 — Scalable Engine Foundation & Game Scene API (`src/compute_host.zig`, `src/raytracer.zig`, `src/bvtree.zig`)
*Objective: Unlock dynamic VRAM/resolution scaling and give games a clean, zero-allocation-per-frame scene API.*

**First, before any of it (D4):** the kernels' tests, and the two functions that run the kernels on the processor for them, move out of `src/gpu/rt_kernels.zig` into `src/gpu/rt_kernels_tests.zig`, in a commit that only moves lines.
**Then** the GPU's time for today's picture at 720p, kernel by kernel, as the order above says.

1. **Buffer sizes chosen at run time, in `src/compute_host.zig`:** as D2 (section 5) says, its first check first. *Done Dec 23.*
   - The CPU twin's tests keep the compact lengths declared today.
2. **Centralized `GpuArenaLayout` in `src/gpu/rt_kernels.zig` & `src/raytracer.zig`:**
   - Single pure struct computing exact element offsets for `b_prim_meta`, `b_instances`, `b_materials`, `b_accum`, `b_display` from a `RenderBudget`. *Done Dec 23, with D2.* The names once foreseen for a budget (`.mobile_rt`, `.game_60fps`, `.studio_10s`, `.custom`) are not needed: the picture's part comes from `RenderEnvelope.pixels()`, the scene's part from the world itself (`RtWorld.budget`, item 3).
3. **Game-Ready `RtWorld`, in a file of its own, `src/raytracer_world.zig`** (*in the repository since Dec 24; the lights come with Stage 2*):
   - **What it offers.** Handles for four kinds of things: meshes, materials, blocks of the texture atlas, and entities. A handle that outlived its thing stops the program with a message.
     - `addTextures(texels)`: a block of whole rows of the atlas, as a loaded file brings it. `addMaterial(material, textures)`, and `setMaterial` for a lamp that flickers.
     - `addMesh(triangles, materials, config)`: builds its `QBVH8` once. A triangle names its material by its place in the list given.
     - `spawnEntity(mesh, transform, options)`, with a material in place of the mesh's own, and a mask; `setEntityTransform(entity, transform)`, which allocates nothing. Where each stood in the last picture is kept for Stage 3's motion vectors.
     - `remove...` for each of the four; what is still used cannot be removed.
     - `refresh()`, once a frame when all have moved.
     - `raycast`, `occluded`, `sphereOverlap`: bullets, sightlines, explosions, the mouse. They ask the trees the picture is traced with, so what is hit is what is seen.
     - Lights (`addPointLight`, `addSpotLight`, `addRectLight`, a mesh's glowing triangles) and `setEnvironmentHdr` come with Stage 2, items 5, 1 and 2.
   - **No GPU in it.** What the GPU lacks comes out as a list of writes into the kernels' buffers (`takeWrites`), and one function in `raytracer.zig` makes them (`sendWorld`), after giving the pipe longer buffers if the world outgrew them. So all of it is tested on the processor, the writes too: a test makes them into the kernels' own arrays and lets the kernels' own walk go through those.
   - **What has its place keeps it.** Every mesh has a run of the nodes and a run of the triangles, every block of textures its rows, and the small tree over the entities is one more run of the nodes. Adding or removing one mesh touches no other. When the nodes' buffer, the triangles' or the atlas's is full, it is made twice as long, and only then is everything sent again; more entities alone send the small tree and where they stand, as every move does.
   - **The small tree is built anew on the processor whenever something came, moved or went.** This plan had it refitted on the GPU. Three reasons against that: NVIDIA tells games to rebuild it ([2019](https://developer.nvidia.com/blog/rtx-best-practices/), [2022](https://developer.nvidia.com/blog/best-practices-for-using-nvidia-rtx-ray-tracing-updated/)), since a refit saves little and leaves a worse tree the further things have moved; the queries need it on the processor anyway; and it is one way instead of two, for what moves and for what comes and goes. Timed on Dec 24, on one thread, with everything moving: built anew it takes 0.08 ms for 100 entities, 0.84 for 1,000 and 8.2 for 8,000; refitted 0.03, 0.27 and 2.6. After one second of motion a ray visits 1.5 to 1.7 times as many nodes in the refitted one. So it is built anew up to a thousand or two; a game in which more move refits it between two builds. The showcase keeps its refits, on both sides, to compare them.
   - **Weighed and left out:** a copy of the GPU's buffers on the processor (simpler, but half as much memory again for every triangle); the two-wide form of the trees (the showcase has it); a packer for single small textures; meshes that deform; trees built on several threads. Each can come when something needs it.
   - **Its first user** is Stage 2's scene of rooms and torches (step 3 of the order above). The showcase's scenes stay as they are, for they compare the two forms of the trees.
4. **Compact Asset Cleanup:**
   - Bake `bunny.obj` (`3.0 MB` ASCII) into compact binary `bunny_rt.glb` (~`900 KB`) in `assets/assets.zon` so standalone HTML drops by `~2.8 MB` before adding `.hdr` studio probes.

---

### Stage 2 — Photorealism & Material Fidelity (The 10-Second Hero Core)
*Objective: Make `DamagedHelmet`, `AnisotropyBarnLamp`, `Stanford Bunny`, `DragonAttenuation`, and architectural/foliage scenes look indistinguishable from an offline production renderer.*
*D6 (Dec 23): item 5, the lights, comes first and alone, right after Stage 1. The other items wait until Stages 3 and 4 are done.*

1. **Pure-Zig Radiance `.hdr` Codec (`src/codecs.zig` → `z.codecs.hdr`):**
   - Decodes standard Radiance RGBE (`#?RADIANCE` / `#?RGBE`, uncompressed + adaptive scanline RLE) into linear `[]f32` or packed `[]u32` **RGB9E5 / RGBE** texels (1 `u32` per texel!).
   - Also reusable by `z.pbr3d` for real-time PBR skyboxes.
2. **HDRI 2D Importance Sampling + Veach MIS (`src/raytracer.zig` + `src/gpu/rt_kernels.zig`):**
   - Build a 2D **marginal/conditional CDF (or Vose Alias Table)** weighted by `luminance(L) * sin(theta)` on CPU in `< 2 ms`, pack into `b_prim_meta` right after the 2D texture atlas.
   - Sample exact environment directions in `O(1)` (alias table) or `O(log W + log H)` (binary search CDF) with **zero-trig octahedral or equirectangular mapping**, combined with BSDF sampling via Veach Power-Heuristic MIS ($\beta = 2$).
   - Bundle 2–3 tiny CC0 Poly Haven studio & outdoor `.hdr` probes (`256×128` RGBE = ~90 KB each, downsampled & baked via `assets/assets.zon`!).
3. **Analytic Tangent-Space Normal Maps + `occlusionTexture` + `KHR_materials_clearcoat`:**
   - Expand `Material` to clean power-of-two `8 × Vec` (`128 B/mat`): add `normal_rect`, `normal_scale`, `alpha_cutoff`, `clearcoat`, `clearcoat_roughness`.
   - **Zero extra vertex memory per triangle:** at hit time in `wfShadeBounce`, compute the exact triangle UV tangent frame `(T, B)` analytically from `(v0, v1, v2)` and `(uv0, uv1, uv2)` (`duv1, duv2` → determinant → `T`, Gram-Schmidt orthogonalized against interpolated smooth normal `shade_n`!), transform the bilinearly sampled normal map, and clamp gently against the geometric normal so reflections never dip below the surface!
   - Add a clearcoat dielectric GGX lobe (`IOR = 1.5`, stochastic coat Fresnel selection) so `AnisotropyBarnLamp`'s lacquered copper and car-paint game assets gleam realistically!
4. **Alpha-Cutout Any-Hit Traversal (`alphaMode: MASK`):**
   - Pack an `alpha_mask` flag into triangle metadata word 1 (bit 29).
   - Inside `wfTrace*` and `wfShadow*`, **only when bit 29 is set** (zero branch cost for 100% opaque meshes!), interpolate hit UV, sample the atlas alpha channel from `b_prim_meta`, and reject hits with `alpha < mat.alpha_cutoff` without stopping traversal!
   - Immediately unlocks foliage trees, flowers (`GlassVaseFlowers`), chain-link fences, and architectural scenes (`Sponza` / `Bistro`).
5. **Unified `LightTable` & Emissive Triangle NEE (`src/raytracer.zig` + `src/gpu/rt_kernels.zig`):**
   - Unified `GpuLight` (`4 Vec` = 64 B): supports **emissive triangles** (`v0, e1, e2, radiance, area`), **point/sphere lights**, **spotlights** (for game flashlights & streetlamps!), and **rect area lights**.
   - Power-weighted alias/CDF table in `b_instances` tail lets `wfShadeBounce` sample *any* light source in the scene with exact area/solid-angle PDF and Veach MIS—making `AnisotropyBarnLamp`'s glowing tungsten filament and `DamagedHelmet`'s HUD visor cast real soft colored light!
   - **The pick (D3, step 1):** at the first hit a pixel draws 16 lights by power, weighs each by the light it would give there were nothing in between, keeps one in proportion, and sends it one shadow ray. For stills and games alike: nothing is stored between frames, and the light is exact on average. How many a later bounce looks at is to be measured.
6. **AgX Filmic Tonemapper (`tonemapDisplay`):**
   - Offer selectable **AgX** (Troy Sobotka's modern filmic curve—preserves saturated highlights like fiery amber dragon, neon lights, and warm filaments without hue-shifting yellow/cyan!) alongside **ACES** in `tonemapDisplay`.

---

### Stage 3 — 60 fps Temporal Stability (Temporal SVGF + Motion Vectors + Split Denoising)
*Objective: Make moving the camera and animating game objects at 60 fps look clean, stable, and razor-sharp—not noisy 1-spp static.*

1. **4-Word Dual Ping-Pong G-Buffer (`b_display`):**
   - Upgrade G-buffer from `3` to `4` `u32` words/pixel:
     - `w0`: `oct_normal` (world shading normal: the smooth one, and the normal map's once Stage 2 brings it)
     - `w1`: `ordered_depth` (ray hit distance `t`)
     - `w2`: `albedo_rgb8 | (mat_kind << 24)`
     - `w3`: `(entity_id & 0xFFFF) | (roughness_u8 << 16) | (flags << 24)`. *Dec 24: the fourth word is taken, by the count that joins the edges of the still picture (`countFirstHit`), so this one will be a fifth.*
   - Two full-screen slots (`gbuf_a`, `gbuf_b`) swapped via `Params` each frame (**zero copy**).
2. **Exact Camera + Dynamic-Entity Motion Vectors (`wfTemporalReproject`):**
   - For each primary hit point `P_world`:
     - If static (`entity_id == invalid`): `P_prev = P_world`.
     - If dynamic TLAS entity: `P_prev = prev_obj_to_world[entity_id] * (curr_world_to_obj[entity_id] * P_world)`.
   - Project `P_prev` through the previous frame's pinhole camera (`prev_cam_origin`, `prev_cam_right/up/fwd` in `Params`) → exact floating-point subpixel `(prev_x, prev_y)`.
   - Evaluate a 2×2 bilinear tap footprint in `gbuf_prev`, accepting only taps matching `entity_id`, `mat_kind`, `dot(n, n_prev) >= 0.90`, and relative depth `<= 8%` (disocclusion rejection).
   - **Neighborhood variance clamping (Salvi/Karis):** clamp reprojected history against a 3×3 same-surface mean ± $\gamma \sigma$ AABB so lighting changes (flickering fire, moving shadows, toggled flashlight!) show within 2–3 frames, without dark smearing or ghosting. That is the aim for the denoiser alone, not a measure. What it is fed answers more slowly: D3's past is about 20 frames long, and D7's cells are still 10 to 11 % off 15 frames after half of the torches went out, even when the game tells them.
   - Blend exponentially: `history_len = min(prev_len + 1, 24)`, `alpha = max(1.0 / history_len, 0.05)`. Update temporal 1st/2nd luminance moments (`m1, m2`) so `variance = max(m2 - m1^2, 0)` drives À-Trous edge-stopping directly!
3. **Diffuse / Specular Split Denoising & Spatiotemporal Blue Noise (STBN):**
   - Separate demodulated **diffuse GI** (long temporal history up to 24 frames, 3-pass À-Trous `1, 2, 4`) from **glossy/mirror specular** (short roughness-adaptive history `alpha = lerp(0.25, 0.06, roughness)`, virtual-reflection-point reprojection for flat mirrors, tight `step = 1` filter) so reflections stay crisp while orbiting!
   - Replace pure white/R2 per-frame jitter in 60 fps mode with a **64×64×8 Spatiotemporal Blue Noise (STBN)** mask (generated deterministically at comptime/init via Void-and-Cluster or Cranley-Patterson R2-scrambled Owen-Sobol) so 1-spp noise sits purely in high spatial/temporal frequencies that SVGF erases completely.
4. **Adaptive Half-Res / Checkerboard GI Toggle (Mobile & Low-End 60 fps Boost):**
   - Optional `half_res_gi` mode traces primary G-buffer at full resolution (razor-sharp edges & textures!) and traces indirect bounce + shadow at half resolution with bilateral G-buffer upsampling in `wfDenoisePrefilter`—doubling or quadrupling interactive fps on phones and integrated GPUs!
   - With D7's cells only one bounce ray a pixel is left to halve: measured again before this is built.
5. **Smooth edges while things move** *(new, Dec 24: PROPOSED, NOT AGREED; to be asked once the still picture's edges are repaired and Simon has seen them):*
   - While anything moves, every ray goes through the middle of its pixel, so that two pictures can be compared. An edge then has no colours in between to find, and no step of this plan gives it any.
   - **(a) The finished picture remembers. Recommended.** The rays of each picture are shifted together within the pixel; after the denoiser, the picture is blended with the last ones along item 2's motion vectors, held within the colours of the pixel's neighbours. One more pass and one picture kept. Text and thin things stay a little soft while they move. The same pass would win D8's smaller picture (its choice (c)) some of its sharpness back.
   - (b) A few more eye rays at the pixels on an edge. Exact, and nothing is remembered; some 20 to 40 % more eye rays, guessed.
   - (c) The finished picture's edges smoothed by their looks alone, as FXAA does. The cheapest; it also softens what is no edge, and slow edges crawl.

---

### Stage 4 — 60 fps Many-Light Illumination (ReSTIR DI)
*Objective: Let a real 60 fps game have 50–1,000+ dynamic lights (torches, windows, headlights, explosions, emissive panels) with clean soft shadows at 2 shadow rays per pixel.* Its steps and their measures are in D3 (section 5).

1. **Compact 16-Byte Reservoir (`4 × u32` per pixel in `b_display`)** *(corrected Dec 23: four floats more in `b_accum` made it 32 bytes)*:
   - `r0`: the light (index into the `LightTable`, all ones for none) and the count it stands for · `r1`: the point on the light, two 16-bit halves · `r2`: its weight · `r3`: to spare.
   - The weight is kept by `zm.floatToOrderedU32`, exact both ways, as the G-buffer keeps its depth today. Two frames at 720p: 28 MiB.
2. **Three Tiny, Loop-Free Wavefront Stages (Lazy-Compiled Only When Multi-Light ReSTIR Is Enabled!)**, each kept only if it beats the one before (D3):
   - **`wfRestirInitial` (~28 KB WGSL):** Stage 2's pick of one light out of 16 and its shadow ray (`wfShadowQbvh8`), as a stage of its own: a hidden light is dropped before it is stored.
   - **`wfRestirTemporal` (~24 KB WGSL; D3, step 2):** Reproject via motion vector to previous frame's reservoir, check G-buffer consistency, cap `prev.M <= 20`, combine reservoirs (`RIS`).
   - **`wfRestirSpatial` (~30 KB WGSL; D3, step 3):** Sample `K = 4` blue-noise disk neighbors within radius `16 px`, accept same-surface G-buffer neighbors, combine for this frame only: the pixel stores its own past, never what its neighbors gave. *(Corrected Dec 23: once a ray has weeded out the hidden lights, pairwise weights alone do not keep the light exact; that takes a ray for each neighbor, 6 a pixel. D3 has the darkening each form costs.)*
   - Final shaded direct lighting feeds straight into `wfAccumulate` + Temporal SVGF. The bounced light comes from D7's cells (item 4).
   - The still uses Stage 2's pick alone. Its light is exact on average, which makes it the reference the other steps are measured against.
3. **Measured, before the next step is written:**
   - First, the GPU's time for a 720p frame with one and with two shadow rays a pixel, taken as soon as Stage 2's lights are in. Today's rays, toward one light, are timed (section 2, item 9): 1.3 to 3.7 ms for the first shadow ray.
   - Then the noise of one frame and the light lost, against the reference: in a still scene, and in what D3's simulation left out - the camera turning, a torch that moves, a door that opens, a glossy floor.
4. **The light that has bounced: cells of light in the world (D7: (b)).** Built first in this stage, before Stage 3 (D6): it needs no motion vectors. Its steps are in D7, under "What (b) takes".
   - At a matte first hit the pixel sends one bounce ray, reads the light of the cell where it lands, and the path ends there. A path through glass or off a mirror goes on in `wfShadeBounce` to its first matte hit, and reads the cell there.
   - The still never reads a cell: it keeps its full paths, and is the reference the cells are measured against.
   - Kept only if it beats today's bounces in the same GPU time.

---

### Stage 5 — 10-Second Studio Excellence & Multi-Million-Triangle Scaling
*Objective: Turn any scene or paused game frame into a breathtaking, noise-free hero still in exactly 10 seconds, and scale scene loading to 1M–3M+ triangles.*

1. **10-Second Adaptive Studio Controller (`RenderEnvelope.studio_10s`):**
   - Tracks running wall-clock time (`10.0 s` target) and per-tile pixel variance (stored in `b_stats` / `moments`).
   - **Adaptive tile skipping:** Once a `64×64` tile's max relative error drops below threshold (`err < 0.012`), skip it on subsequent passes and spend remaining milliseconds on high-variance tiles (glass caustics, deep shadow penumbras, glossy crevices)!
   - **Owen-Scrambled Sobol QMC (`sobolOwen2d`):** pure-integer 32-bit Laine-Karras hash scramble (~25 lines of Zig, zero LUTs, zero bitcasts!) gives dramatically faster $O(1/N)$ convergence than pseudo-random PCG across 64–512 spp!
   - Auto-runs final full-frame SVGF (low-strength detail-preserving polish) + AgX tonemap + stages PNG ready to save when the 10 s timer completes.
2. **Multi-Threaded Native CPU BVH Builder (`src/bvtree.zig`):**
   - Above `4,096` triangles on native desktop (`comptime !builtin.target.cpu.arch.isWasm()`), dispatch top-level SAH subtrees across `min(cpu_count, 8)` `std.Thread` workers with deterministic per-subtree scratch arenas—**5×–8× faster scene loading** (135k Dragon in `< 40 ms`, 1M-tri scene in `< 350 ms`) with **bit-identical deterministic trees**!
3. **Open-Merge TLAS (`src/bvtree.zig`):**
   - Port Embree's `heuristic_openmerge_array` for multi-mesh worlds where large static architectural meshes overlap each other's bounding boxes—opening top BLAS nodes directly into the TLAS cuts wasted traversal steps by 2×–4× in indoor game levels!
4. **Per-Ray Motion Blur (`MB` Transforms — Optional Toggle):**
   - Since `b_instances` already stores both `curr` and `prev` transforms for Temporal SVGF motion vectors, adding **shutter-time `ray.time ∈ [0, 1]` interpolation** (`lerp(prev_xfm, curr_xfm, t)` inside TLAS instance intersection + unioned motion AABB in TLAS refit) gives true physical motion blur in both 60 fps and 10 s studio renders almost for free!

---

### Stage 6 — Real-Game Proof (`examples/rt_game_demo/`) & Living Course Update
*Objective: Prove every engine piece in an actual playable 60 fps game—and document every technique in the tutorial.*
*D5 (Dec 23): cubyz is the first game, with a plan of its own. Whether this small one is still wanted is asked when the stage comes.*

1. **Playable 60 fps Ray-Traced Game Testbed (`examples/rt_game_demo/`):**
   - Built **100% on `z.bvtree` + `raytracer.RtWorld` + `raytracer.RtRenderer`** (proving the public engine API is clean, ergonomic, and fast!):
   - Small atmospheric arena/courtyard built from instanced glTF props + animated moving orbs/turrets + player-aimed **dynamic spotlight flashlight** + 24 flickering **dynamic point/emissive torches** (ReSTIR DI showcase!) + physics/gameplay **CPU `BVTree` raycasting** (click to shoot glowing projectiles that illuminate walls as they fly and bounce off real geometry!) + **1-key Photo Mode (`F2`)** that freezes time and converges a **10-second studio hero still** of the exact gameplay moment!
2. **Optional Hybrid Raster G-Buffer Bridge (for existing `pbr3d` games):**
   - Document & expose the clean seam (`RtRenderer.traceFromExternalGbuffer`, D1) so any `zimr` raster game using `pbr3d` can opt into ray-traced soft shadows, reflections, or GI without rewriting its draw loop.
3. **Tutorial §§11–14 (`src/notes/tutorials/raytracer-v2-tutorial.html`):**
   - Add four clear, self-contained, war-story-free educational chapters with live `doc_folds`:
     - §11: HDR Image-Based Lighting (`.hdr` RGBE + 2D Alias/CDF + MIS) & Tangent-Space Normal Maps
     - §12: 60 fps Temporal SVGF, Motion Vectors & Split Diffuse/Specular Denoising
     - §13: Many-Light Real-Time Ray Tracing with ReSTIR DI
     - §14: Building a Real-Time Ray-Traced Game with `RtWorld` & 10-Second Adaptive Photo Mode

---

## 5. The Seven Design Decisions (Alternatives, Measures, Answers)

Asked one at a time, before any code, answered by Simon, and agreed as one list on Dec 23. An eighth came out of the first measures, D8, at the end: decided on Dec 24.

### D1 — 60 fps Real-Time Rendering Strategy — **DECIDED: (c)** *(Simon, Dec 23)*
* **(a) Full Path-Traced Wavefront + Temporal SVGF + ReSTIR DI (with optional half-res bounce GI)**
  * *Pros:* One unified rendering pipeline for 60 fps AND 10 s studio (zero visual pop when switching to Photo Mode); zero rasterizer/raytracer shading mismatch; true reflections, glass refraction, normal maps, and multi-bounce GI everywhere; works cleanly inside our 8-buffer Wavefront compute architecture on WebGPU & Vulkan.
  * *Cons:* Primary ray tracing costs ~1–2 ms more than hardware rasterization on very high triangle counts (1M+ tris) on low-end GPUs. *(Measured Dec 23, on the RTX at 720p: the eye's rays take 1.7 to 9.1 ms, and the garden's 9.1 is with 48k triangles.)*
* **(b) Hybrid Only (Hardware Raster G-Buffer via `pbr3d` MRT → Compute RT Shadows/Reflections/GI)**
  * *Pros:* Ultra-fast primary visibility even at 5M tris on mobile/low-end GPUs; direct reuse of `pbr3d` raster materials.
  * *Cons:* Two separate shading/material systems to keep in sync (raster `pbr3d` vs. compute `rt_kernels`); refractive glass, camera DoF, and 10 s unbiased path tracing still need full primary ray tracing anyway; complicates WebGPU texture binding budgets.
* **(c) Full Path-Traced Primary + Clean Optional `ExternalGbuffer` Seam for Hybrid Games *(CHOSEN)***
  * *Pros:* Gets all benefits of (a) immediately, AND designs the 4-word G-buffer format (`oct_normal`, `ordered_depth`, `albedo_rgb8|kind`, `entity_id|roughness8|flags`) cleanly so any `pbr3d` rasterizer pass can populate `gbuf_curr` directly via `RtRenderer.traceFromExternalGbuffer(...)` if a mega-mesh game wants raster primary visibility.
  * *Cons:* Slightly more careful G-buffer contract upfront (very small cost: ~20 LOC of clean struct design).
  * *Since D7 (Dec 23):* at 60 fps the light that has bounced comes from cells, while the still keeps its full paths. The materials are the same in both, but the light may shift by a few percent when Photo Mode starts.

### D2 — How the GPU buffers get their sizes (`src/compute_host.zig`) — **DECIDED: (a)** *(Simon, Dec 23: "Continue" when it was asked, confirmed with the whole list)*
* **(a) Sizes chosen at run time and changed while running *(CHOSEN)***
  * *Pros:* one web page serves phones and desktops, which fixed sizes cannot, since a page is compiled once: the helmet at 240×480 in about 21 MiB instead of 55.5, and 1080p with 1.5M triangles in about 320 (today's planes, computed from the formulas in `rt_kernels.zig`). A new resolution or a bigger scene compiles no shader again: Photo Mode goes from 720p to 1080p in the middle of a game.
  * *Cons:* changes `src/compute_host.zig`, which some 60 files use, the trainer's nights among them: about 150 lines with tests, not 50.
* **(b) Fixed sizes, larger on Windows**
  * *Pros:* no change to `src/compute_host.zig`; enough for Windows alone.
  * *Cons:* every scene on Windows takes the full 320 MiB or so; the web stays at 960×540 and 140,000 triangles.
* **(c) Sizes chosen once, when the pipe is made** *(added Dec 23)*
  * *Pros:* (a)'s memory with a smaller change: no resize, no layouts kept.
  * *Cons:* a new resolution or a bigger scene makes the whole pipe again and compiles its kernels again: one kernel of 100 KB took about 0.4 s on an Adreno 7xx (v2 plan, P8.6).

**What (a) took, built on Dec 23:**
1. `initGpuSized` takes a length for each field, kept on the pipe. `upload`, `uploadAt`, `readRange`, `requestRange`, `readLatest`, `deviceField` and `lendField` check against it (`lengthOf`) instead of the declared length. The constructors that existed keep the declared lengths, so no other app changes. Only a pipe that reads back by ranges may be sized: a mirror is a whole `Buffers`.
2. `resize` takes every field's length in one call. A field that keeps its length keeps its buffer and its contents; another gets a new buffer, zeros in it, for the caller to fill. All the new buffers and bind groups are made before any is put in place, so a length refused leaves the pipe as it was. Not while a buffer is lent, nor inside a batch.
3. A sized pipe keeps its bind group layouts until it is released, where the others destroy each once its pipeline is made: every later bind group must match the layout its pipeline was made with. They state no smallest size.
4. Windows (section 2, item 1): compiled for the GPU, `rt_kernels.zig` declares the longest lengths any budget may ask for (3840 × 2160, 4 million triangles), says so in `longest_lengths`, and the host refuses more. A length in a type takes no memory.
5. `config.dispatch_max`, which was there already, lets one dispatch cover 3840 × 2160 pixels; `config.max` stays what the processor's twin holds.
6. `RenderBudget` names a picture and a scene, `GpuArenaLayout.compute` turns them into the lengths and the places of the parts, and `Params.setLayout` tells the kernels: Stage 1's item 2. The names once foreseen for a budget are not needed: the world says how much of a scene it has.
7. The example gives its pipe the size of each scene and each picture. `z.DrawComputeImage` takes the display buffer when it is made, so it is made again with it - at the start of the next frame, because a button is handled when the frame has already drawn the old one.
8. Each device's own limits were readable on the web too (`wgpu.deviceCapabilities`), which this plan denied; a field past them is refused.

**First check, done Dec 23:**
- Under the validation layer on the Radeon, a pipe with 1,000 words where its module declares 65,536, then all of them, then 300: it reads zeros after each change, then what a kernel wrote, to the last word; the other fields keep their contents; after 1,300 changes the host holds no more than before. Seven faults planted in the change each turn it red.
- The raytracer's example, built before and after: 13 pictures of 13 the same to the last bit, over six scenes, two sizes and both trees, no validation error. Its buffers now take 36.9 MiB for the Cornell box at 800 × 450, 62.6 at 1280 × 720 and 67.8 for the helmet there, instead of 154.2 for everything; a phone's 176 × 368, 13.2 instead of 55.5 (computed).
- On the processor: the kernels draw the same picture in the shortest buffers as in the longest, everything around spoiled first, and touch nothing past the end. Of 16 faults planted in the layout, 15 were caught; the last, a 1080p picture's planes too short, has its check now.
- Seen on Simon's phone the same evening, with the toys. Not seen yet: a picture larger than 1280 × 720, which the processor's twin cannot hold: it comes with the still (Stage 5).

### D3 — How a scene with many lights is lit at 60 fps — **DECIDED: (a)** *(Simon, Dec 23; (c) and the measures were new)*
All three need the `LightTable` of Stage 2, item 5: today a kernel samples one light, the lamp, the sun or the studio's key light, chosen by `light_kind`.
* **(a) ReSTIR DI, in three steps, each kept only if it beats the one before against the exact reference *(CHOSEN)***
  1. Look at 16 lights, keep one, and send it one shadow ray (Stage 2, for stills too).
  2. Add the light the pixel itself kept in the last frames (Stage 4; it needs Stage 3's motion vectors).
  3. Add the lights of four neighbours, for this frame only: they are not stored.
  * *Pros:* by far the least noise in one frame. To equal it inside a room, (c) would need about 120 rays a pixel and (b) about 1,700.
  * *Cons:* two shadow rays a pixel, not one; 28 MiB more at 720p; three GPU stages more; where neighbours see other lights, across a thin wall, it darkens a little; the pixel's past is about 20 frames long, so the light may take about a third of a second to settle behind a moving shadow (not measured).
* **(b) One light a pixel, picked by its power**
  * *Pros:* the smallest: no memory between frames, the exact light on average, one ray.
  * *Cons:* inside a room lit by 200 torches, most pixels are black in any one frame.
* **(c) Look at 16 lights, keep one** *(added Dec 23; it is step 1 of (a))*
  * *Pros:* nearly four times less noise than (b) for the same ray; no memory between frames; the exact light on average.
  * *Cons:* still about ten times (a)'s noise in a game: the denoiser would have to blur the light pools away.

**Measured on Dec 23**, in a small program on the processor, against the exact light: a floor lit by 200 torches over 48 m × 48 m, seen as 256 × 256 pixels. Noise of ONE frame before any denoiser, as a share of the mean light; in brackets, the light lost.

| Method | Rays a pixel | In the open | Inside a room | Four rooms from above |
|---|---:|---:|---:|---:|
| (b) by power | 1 | 5.49 | 6.57 | 8.08 |
| (c) 16 looked at, one kept | 1 | 1.40 | 1.74 | 2.16 |
| (a) steps 1 and 2: the pixel's own past | 2 | 0.24 | 0.31 | 0.38 |
| **(a) with step 3: neighbours, for this frame** | 2 | **0.14** (0.4 %) | **0.16** (0.3 %) | **0.27** (3.7 %) |
| Neighbours stored too, as this plan had it | 2 | 0.13 (1.4 %) | 0.14 (1.5 %) | 0.34 (13.8 %) |
| Neighbours corrected with rays | 6 | 0.12 | 0.12 | 0.31 |

- Where a pixel has no past (the camera turns), step 3 more than halves the noise: 0.82 against 1.74 inside a room.
- Picking near lights with a small tree over the lights, instead of by power, halves (a)'s noise in a big world (1,000 lights over 192 m: 1.53 to 0.74 in rooms, for step 2) and changes little at 48 m. It can come later: only the first pick changes. **Built on Dec 25, as a list of near lamps for each place and not as a tree: section 7.**
- NOT measured: lights, things or a camera that move; materials other than a plain floor. What a ray costs on the GPU is in section 2, item 9.

### D4 — Where the kernels and their tests live (`src/gpu/rt_kernels.zig`) — **DECIDED: (c)** *(Simon, Dec 23; (c) was new)*
Today it is one file of 5,227 lines: about 3,480 of kernels and 1,750 of tests, counting the two functions that run the kernels on the processor, which only the tests call. The stages above take it to some 7,000 or 8,000.
* **(a) One file, as today, with section banners**
  * *Pros:* nothing moves; a test sees every private function.
  * *Cons:* a third of the file is tests, and a change to a test compiles the shaders again (Zig's cache goes by a file's content).
* **(b) One file for each part - maths, lights, denoiser - under a root**
  * *Pros:* 1,500 to 2,000 lines a file.
  * *Cons:* the lint forbids two files to import each other (`import-cycle`), so `Buffers`, `Params`, `PushConstants` and the bindings go into one more file below them all (`k.Globals` allows it: it reads nothing else of the module); most of the tutorial's 39 quotes change file; nothing compiles faster, the parts being one module; no kernel file of zimr is built so.
* **(c) The kernels in one file, the tests in their own, `src/gpu/rt_kernels_tests.zig` *(CHOSEN)***
  * *Pros:* how zimr's two largest kernel files are kept: `robotgpu.zig` (12,310 lines) with `robotgpu_tests.zig`, `gpu/zn_mlp.zig` (10,939) with `gpu_learn_tests.zig`. A few large flat files, as Simon asked on Dec 21 (`cubyz_port_plan.md`); a change to a test leaves the shaders alone.
  * *Cons:* one file more; nine helpers the tests call become `pub`, four of them quoted by the tutorial, whose quotes gain the word.
  * Done first in Stage 1, in a commit that only moves lines; `test-raytracer-v2` takes the new file as its root, one line of `build.zig`. `bvtree.zig` keeps its own 20 tests, as zimr's libraries do.

### D5 — Which game proves the engine first — **DECIDED: (c)** *(Simon, Dec 23; (c) was new)*
* **(a) Build a Dedicated Small Playable 60 fps Game (`examples/rt_game_demo/`) Using `RtWorld` + `RtRenderer`, Keeping `zimr_raytracer_v2` as the Studio/Embree Lab**
  * *Pros:* Brutally honest proof that our engine pieces (`RtWorld`, `RtRenderer`, `BVTree` gameplay raycasts, dynamic lights, moving entities, 10 s Photo Mode) truly work in a real game with zero hidden coupling to the studio UI!
  * *Cons:* Adds one more lightweight example entry in `build.zig` & `manifest.json` (zero extra shader compilation thanks to `compute_kernel_cache`!).
* **(b) Add an "Interactive Game Mode" Scene Inside `examples/zimr_raytracer_v2/` Only**
  * *Pros:* Everything in one HTML file/app.
  * *Cons:* Doesn't force the public `src/raytracer.zig` engine boundary to be genuinely self-contained for external game code.
* **(c) cubyz first, lit by rays and by light kept in its blocks' faces; (a) is asked again when Stage 6 comes *(CHOSEN)***
  * *Pros:* a game that exists and is played, on the phone too; its faults of light are the ones rays cure; blocks make the hard parts easy: no tree, an exact key for each cell (no hash, no leak through a wall), no denoiser; it waits for none of the stages, but for its photo on the web.
  * *Cons:* it tries nothing of the triangles' side: `RtWorld`, the trees, the materials, ReSTIR. cubyz is Charlie3's, and GPLv3: a kernel both use is written in `src/`. The game's look changes: by day a hut without a torch gets four times less light, so the exposure must adapt. The GPU's time is unknown, the phone's above all.

**(c) measured on Dec 23**, in a small program on the processor, on copies of cubyz's terrain, light and mesh code, with its blocks of 1 m (smaller cubes: below). Its world is drawn by its own formulas; by a ray a pixel for the sun, the moon and the campfires, with the torches and all bounced light kept in the faces; and by full paths. How far the light is off the full paths, at 1,000 to 2,000 pixels a place, each way first made as strong as they are, so that only where the light falls counts:

| Place | Today | Rays, light in the faces | Sun's or moon's rays a pixel | Steps a ray |
|---|---:|---:|---:|---:|
| Evening, ground on a chunk's last layer | 88 %, repaired 44 % | 2 % | 0.59 | 63 |
| Morning by a lake | 14 % | 1 % | 0.53 | 56 |
| Campfire between posts, dusk | 25 % | 1 % | 0.75 | 82 |
| Hut with one torch, night | 55 % | 4 % | 0.47 | 6 |
| Cave with one torch | 75 % | 5 % | 0.30 | 7 |
| Hut without a torch, by day | 124 % | 8 % | 0.76 | 6 |

- The full paths' own noise is 1 % or less, 6 % in the last row. Today's column counts the campfire's shadow as it was meant. The first row's 88 % was half a fault, that ground being drawn dark, and Charlie3 has repaired it: 44 % now. With a shadow map that had no end it would be 8 %: a mountain more than 48 m away casts the shade there. The other rows stay as they were, within 1 %.
- 17,000 to 20,000 faces lie within 48 m of the eye; past them the light is the sky's, with the sun's ray. One ray from each face a frame takes 0.7 to 0.8 million steps, the sun's rays of a 720p frame outdoors 28 to 57 million (a step is one block, or one empty group of 8 × 8 × 8): **the sun's ray is what costs, and it goes by the pixels**.
- A torch set down in a dark hut, with 4 rays a frame from each of the 1,846 faces around it: 11 % off after 4 frames, 4 % after 15, 2 % after 60.
- Memory: 1 MB for the blocks in view (2.5 at the longest view) and 1.7 MB for the light of the nearest 75 chunks' faces, as a texture read once a pixel; the shadow map takes 12.
- Simplified: leaves stop every ray, far ground is made of 4 m blocks, the sky has one colour for the rays, glow is left out. A torch's shadow is no finer than a block, being kept in the faces.
- NOT measured: the GPU's time for any of it; a wall dug open to daylight; what moves.

**Cubes a third as wide** (Simon's wish of Dec 23; Charlie3 builds them). The finest ring reaches 32 to 53 m to each side of the player, in place of 64 to 96; past it cubes of 2/3 m and so on, six sizes in place of five, each to about twice the distance of the one before *(as Charlie3 builds them that evening; it was 43 to 53 m and seven sizes when this was measured)*. The same six places, with each block within 48 m cut into 27 and every ray ending where it ended before (6 differences in 19 million checks); past 48 m the blocks are those of the measures above:

| | Blocks of 1 m | A third of a metre to 48 m |
|---|---:|---:|
| Steps of a sun or moon ray, outdoors | 56 to 82 | 79 to 93 |
| The same, empty groups of 64 × 64 × 64 skipped as well | 42 to 82 | 62 to 92 |
| In the huts and the cave | 6 to 7 | 12 to 16 |
| Faces within 48 m of the eye | 17,000 to 20,000 | 153,000 to 183,000 |
| Million steps a frame for one ray from each | 0.5 to 0.8 | 8 to 11 |
| The same, with the groups of 64 | 0.4 to 0.7 | 6 to 8 |

- The sun's ray grows only on its way through the near blocks: outdoors, with empty groups of two sizes, it takes 12 to 25 % more steps than it did among blocks of 1 m with one.
- The light in the faces grows nine times. The faces can take turns, and the light then settles more slowly. Or one cell serves 3 × 3 faces: that keeps the number of now, but the floor inside a wall one cube thick and the ground outside could share a cell, and leak. To be settled in cubyz's own plan. Kept for the whole ring, 81 columns of chunks in place of 25, that light takes about three times the 1.7 MB.
- Should the ring have to shrink to 27 m: 71 to 86 steps, 65,000 to 109,000 faces.
- cubyz's own count of the light is to go in 45 steps a third as large (Charlie3), so that a torch keeps its 15 m.
- Not in these numbers: the trees, which are to stand in the coarser rings too.
- **Counted again that evening in Charlie3's own six rings**, trees included, instead of cubes cut finer near the eye alone: 11 to 34 steps a sun ray, 6 to 18 million a 720p frame, a third of what this table led one to expect outdoors (57 to 64 million); 7 to 22 million on a touch screen, where the land has been drawn with at most 1.1 million pixels since that night (computed). 99,000 to 111,000 faces in the nearest ring. `cubyz_light_plan.md`, section 2, has the places.

**What (c) takes**, written up as a plan of its own and agreed with Charlie3 before any code; each step kept only if it is worth its time:
1. In `src/gpu/`: the world as one bit a block, cubes of any width, and the ray that walks it past empty groups of two sizes, with its tests on the processor. It counts in whole blocks, as cubyz's table of chunks will; only a ray's two ends are in metres. Then the first measure: the GPU's time for one sun ray a pixel in place of the shadow map, on the RTX, on the Radeon and on Simon's phone. If the phone cannot, it keeps the map near the eye and sends the ray only past it.
2. The campfires' ray.
3. The light in the faces, in place of the count chunk by chunk and of the caves' fixed light, and an exposure that adapts.
4. Water's mirror ray; creatures and people in `z.BVTree`, to cast shadows and stand in them.
5. The photo: the loaded faces as triangles, through the path tracer. On the web it needs Stage 1's buffer sizes.

### D6 — What comes first after the foundation — **DECIDED: (b)** *(Simon, Dec 23; rewritten that day, after D3, D5 and D7)*
D5 puts cubyz's light first, as a plan of its own. It needs none of the stages, but for its photo on the web; while it waits, for Charlie3 or for a try on the phone, Stage 1 goes on. The many lights and the cells need one part of Stage 2 first, its lights (item 5): D3's pick and D7's cells rest on it. What was left to choose is what follows Stage 1.
* **(a) The still's beauty first, as this plan had it: all of Stage 2, then Stages 3 to 6**
  * *Pros:* every step is seen at once in the scenes there are (`Helmet`, `BarnLamp`, `Bunny`, `Dragon`): skies, normal maps, cut-out leaves, clearcoat, AgX. The reference has all its materials before Stages 3 and 4 are measured against it.
  * *Cons:* the 60 fps are proven late, and they rest on a GPU time nobody had measured yet (it is measured since: section 2, item 9).
* **(b) The 60 fps first: Stage 2's lights alone, D7's cells (Stage 4, item 4), Stage 3, the rest of Stage 4, then the rest of Stage 2, Stages 5 and 6 *(CHOSEN)***
  * *Pros:* it goes straight on from cubyz: the same idea, with its measures at hand. The plan's greatest unknown, the GPU's time, is met early, while the plan can still change. The lights come first, so the exact reference that D3's and D7's checks need is there; without it, this order was the weaker one until now.
  * *Cons:* the showcase's scenes keep today's look longer; normal maps and cut-out leaves come to a denoiser already built, whose checks are then run again.
  * The order, step by step, is at the head of section 4.

### D7 — Where the bounced light is kept at 60 fps — **DECIDED: (b)** *(Simon, Dec 23; new that day, it comes from the sample of section 2, item 7)*
D3 settles the light that comes straight from a lamp. This is the light that has bounced off something first. Today each pixel follows its own path: up to 5 bounces after the first hit, two rays each.
* **(a) On the screen, as this plan first had it: each pixel follows its own path, and the denoiser cleans it**
  * *Pros:* nothing new to build; the quickest to answer a change of light; the still uses the same kernels.
  * *Cons:* 10 rays a pixel, 9.2 million a frame at 720p. Fewer bounces lose light for good: a quarter to a third of it with two bounces, about half with one. Clouds on the walls in the first frame after a turn of the camera.
* **(b) In the world: cells of half a metre that light each other, read where a pixel's bounce lands *(CHOSEN)***
  * *Pros:* about the same error as (a) for 1.2 to 1.7 rays a pixel; every bounce is in it; clean from the first frame after a turn; a mirror's ray can read them too; most of its cost goes by the cells, not by the pixels.
  * *Cons:* the old light lingers when lamps change, unless the game says so (below); three small GPU stages and a hash table of about 6 MiB; the still keeps (a), so the light may shift by a few percent when Photo Mode starts.
* **(c) The same cells, read at the first hit: no bounce ray at all**
  * *Pros:* under one ray a pixel; the form that may suit a phone, with larger cells.
  * *Cons:* light leaks in a thin line along corners and ceilings, seen in its pictures; no bounced shadow finer than a cell.
* **(d) The sample's own way: photons into light maps**
  * *Pros:* one read a pixel, and fine detail.
  * *Cons:* every mesh unwrapped; 20 MiB for the level below at 10 cm a texel; 19 % error after 60 frames, where the cells read at the first hit have 8 % for 40 % of the rays; whatever moves makes it forget, and so makes it noisy.

**Measured on Dec 23**, in a small program on the processor, against the exact light (itself known to 1.5 %): 36 rooms with doors, 200 torches, 640 × 360 pixels. Bounced light only. Error: root mean square over the pixels, as a share of the mean, after a denoiser of four blur passes that stop at edges, except (c), which needs none. Rays: a pixel's share at 720p.

| Method | Rays a pixel | Settled | First frame after a turn | Half of the torches go out: after 4 frames, after 15 | A torch carried at 2 m/s |
|---|---:|---:|---:|---:|---:|
| (a) 5 bounces | 10 | 5 % | 12 % | 12 %, 6 % | 6 to 10 % |
| (a) 2 bounces | 4 | 24 % | 27 % | - | - |
| **(b)** a memory of 30 frames, 4 rays a cell | 1.2 | 5 % | 5 % | 29 %, 11 % | 12 to 21 % |
| **(b)** a memory of 4 frames, 16 rays a cell | 1.7 | 7 % | 7 % | 30 %, 10 % | 7 to 11 % |
| (c) a memory of 4 frames, 16 rays a cell | 0.7 | 10 % | 8 % | 23 %, 12 % | 6 to 11 % |

- The torches column is with the game telling everyone: cells and screen then count all their old light as one look, and the cells are updated three times a frame for 8 frames, at three times their cost. **Not told**, the cells themselves are still wrong by 103 % after a second with a memory of 30 frames, and by 13 % after half a second with 4 frames and 16 rays; (a), its screen not told, by 36 % after half a second. Letting the cells notice by themselves was too slow (48 % after a second).
- In a Cornell room with one lamp: (a) loses 7 % of the bounced light and stays at 8 % error; (b) has 4 %, for 1.1 rays a pixel.
- A cell that is young remembers half its age, not all of it: its first guesses, made before its neighbours had any light, then go. From empty, 22 % error after 10 frames and 12 % after 30, instead of 36 and 18.
- NOT measured: the GPU's time for any of it; curved or finely detailed meshes; glossy floors; a door that swings; phones.

**What (b) takes:**
1. The GPU's time for today's bounces at 720p, taken on Dec 23 (section 2, item 9): five bounces after the first hit take 17 to 44 ms, the first of them 3.7 to 13. (b) is kept only if it beats (a) in the same time.
2. A cell for each half-metre cube, larger with distance, and each of the six ways a surface can face: a key, a point of its surface, its direct and its bounced light, its age. 48 bytes; 37,500 cells were in use in the level above, so 131,072 places, 6 MiB, in `b_stats`, the one buffer already used with atomics.
3. The place is found by a hash. zimr's kernels have no compare-exchange, so a cell would take a free place with `atomicExchange`, and choose its point of the frame with one `atomicMax` (a random draw in the high bits, the place inside the cell in the low ones). Thought through, not tried: the first thing to test.
4. The cells' rays go through today's trace stages as a tile of their own; at each hit the cell there is read, and marked as needed. The lights are picked as D3 picks them.
5. A bounce that lands closer than the size of a cell goes on for one more bounce instead of reading.
6. It needs D3's step 1 and Stage 1's buffer sizes, not the motion vectors.

Known elsewhere (SHaRC's guide read, the two papers seen in summary; no code taken): NVIDIA's SHaRC keeps light in hashed cells read at every hit but the first; it has the rule of item 5 too, and a special mode for lights that change fast ([its guide](https://github.com/NVIDIA-RTX/SHARC/blob/main/docs/Integration.md)). AMD's GI-1.0 puts such cells behind probes on the screen ([paper](https://arxiv.org/abs/2310.19855)). Binder, Fricke and Keller shift each look-up at random, so that one read stands for a blend of the cells around ([paper](https://arxiv.org/abs/1902.05942)).

### D8 — How the rays get fast enough for 60 fps — **DECIDED (Dec 24)**

**Simon:** "We need to focus our efforts to techinques that could be used in our voxel game, for GI from sun and fires. I would like it to work on both web and native. But using card rays on native makes sense if we get better quality. 60fps GI for forest scenes is now the main priority. Decide for me the decisions." So Bob3 decided:
1. **The game's rays do not go through triangles at all**, but through a copy of its cubes, by a walk of their own, the same on the web and natively: `cubyz_light_plan.md`. It is built and timed: the light of a frame at 1280 × 720 takes 3.5 to 5.2 ms on the laptop's Radeon 780M, and took 1.4 to 2.4 ms on the RTX 5060 in the version of that evening.
2. **(a) is parked**, with all that stands below. It would make scenes of triangles faster, and the game has none. If this plan goes on, it begins with (a)'s first step, the box test, timed alone.
3. **(b), the card's own ray units**, does not make the picture better: a ray sees the same either way. It is asked again if some ray turns out too dear in the game, natively only.
4. (c) and (d) stay the options they are.

*What follows is the question as it stood. Of (a) to (d), only (a)'s first step is built (Dec 25). It takes 35 % off the rays on the RTX and 60 to 67 % on Simon's phone (the journal).*

**What has to be won.** The rays of the frame this plan aims at (1 from the eye, 2 to lights, 1.2 to 1.7 for the bounced light), at the prices measured on the RTX (section 2, item 9). A frame has 16.7 ms, and about 2 go to the rest.

| ms | Cornell | Helmet | Grid | Garden |
|---|---:|---:|---:|---:|
| At 1280 × 720 | 7 to 9 | 15 to 18 | 20 to 24 | 29 to 34 |
| (c), at 960 × 540 | 4 to 5 | 8 to 10 | 11 to 14 | 16 to 19 |
| (d), without the eye's rays | 6 to 7 | 11 to 14 | 15 to 19 | 20 to 25 |

**Why a ray costs so much** (read in `traceQbvh8Gpu` and in the shader the card gets from it):
1. A node's eight boxes are tested one after the other, and each is first rebuilt in the world. Counted by hand, a node takes some 700 operations; tested in the node's own grid it would take some 200.
2. A turn of the loop does one thing: a node, a leaf or a copy. The card runs 32 threads in step, so a turn costs everything that any of the 32 does.
3. Every child a ray meets is sorted by its distance and stacked with it.
4. The 32 threads get 32 pixels of one row, whose rays part sooner than those of 8 × 4 pixels.
5. A thread whose ray is done waits for the slowest of its 32, and a pixel whose path has ended waits through every later bounce.

A sign that there is room, not a measure of ours: published walks of trees like ours, without ray units, send 0.66 to 1.2 billion first bounces a second on a card of 2016, in scenes of 80,000 to 283,000 triangles. Ours sends 0.09 to 0.36 billion on the RTX 5060, in scenes of up to 48,000.

* **(a) Our own walk rebuilt step by step, for every platform *(RECOMMENDED)***
  1. The box test in the node's own grid, and its words read four at a time.
  2. 8 × 8 pixels for a group of 64 threads, instead of 64 in a row.
  3. A child gets its place when the tree is built, so that the ray's direction alone gives the order: no sorting, one entry on the stack for all that is left of a node, and a node's triangles tested in the same turn.
  4. A thread that is done takes the next ray, and the paths still alive are gathered before each bounce.
  5. A walk without the second level, for a scene of one mesh.
  * Each step is timed on the RTX and kept only if it beats the one before.
  * *Pros:* the page, the phone and Windows gain alike; one walk, checked as today against brute force and against the processor.
  * *Cons:* what it brings is not known. Steps 1, 3 and 5 rewrite the heart of the kernels, and step 3 the builder's last pass.
* **(b) The card's own ray units, on Windows and Linux; the page keeps our walk**
  * *Pros:* likely the fastest by far. A path tracer of others draws a frame of Sponza in 1.7 ms with them on a card of NVIDIA's 30 series; the post does not say how large the picture is or how many bounces it has. Ours takes 23 to 59 ms with six. Zig already names both types it needs (`acceleration_structure` and `ray_query`, in its `lang.zig`).
  * *Cons:* nothing for the page and the phone. WebGPU has no such rays: two proposals are open since October. The driver builds trees of its own, so the scene is kept twice over, with new extensions and a new sort of binding in the host. Its hits are not the processor's to the bit, so today's strictest tests cannot check them.
* **(c) A smaller picture, enlarged**
  * *Pros:* 960 × 540 costs 56 % at once, with nothing changed in the walk; the phone does it by itself already. With Stage 3's memory a still view can win its sharpness back over a few frames.
  * *Cons:* softer while anything moves. The garden misses 60 fps all the same.
* **(d) The first hit drawn as triangles** (D1's seam, used by ourselves)
  * *Pros:* saves the eye's rays, a fifth to a third of the whole.
  * *Cons:* not enough alone; glass seen first still needs its rays; two ways to meet a surface, which must agree at every edge.

**Recommended:** (a), with (c) standing by as on the phone. (b) is asked again once (a) has been timed, for Windows alone. (d) stays the option it is. Its place in the order of the work, if chosen: right after Stage 1 and before the lights, whose own times are then taken with the new walk.

**The count** (Dec 24, on the processor). A program wrote down what each ray of the four scenes does, turn by turn, let 32 of them do it in step, and priced it. That is [Aila and Laine's method](https://research.nvidia.com/publication/2009-08_understanding-efficiency-ray-traversal-gpus). It meets what the library meets, and counts the same nodes and triangles, for all of the 74,119 rays checked.

It was to be believed only if one price an operation explained the sixteen measured times to 15 % on average and 30 % at worst. **It does not:** it is off by 24 % on average and by 53 % at worst, and by 20 and 52 % with prices fitted to those very times. Rays that look for the nearest hit take 1.2 to 1.7 times what it reckons, shadow rays between two thirds of it and a little more. So this table says in which order to try, and what may be hoped for, not what will come out:

| ms at 1280 × 720, reckoned: 1 ray from the eye, 2 to lights, 1.5 bounced | Cornell | Helmet | Grid | Garden |
|---|---:|---:|---:|---:|
| today's walk | 6.5 | 12.3 | 17.3 | 28.4 |
| + the box test in the node's own grid | 3.7 | 6.5 | 9.0 | 14.7 |
| + pixels in blocks of 8 × 4 for 32 threads | 3.6 | 5.9 | 8.1 | 12.5 |
| + children in a fixed order, triangles in the same turn | 3.4 | 5.3 | 6.6 | 10.1 |
| + the living rays gathered before each bounce | 3.4 | 5.4 | 6.7 | 10.1 |
| + a thread that is done takes the next ray | 3.0 | 4.8 | 7.0 | 11.5 |
| + rays of one direction together | 2.9 | 4.7 | 7.0 | 11.4 |

What it says all the same: the first step is the largest by far, and the smallest change. The later ones bring less each, and one of them, threads that take the next ray, would cost the grid and the garden something. So (a) begins with the box test alone, timed on the RTX before anything else is written; if it brings nowhere near half, the reading above is wrong, and (b) and (c) are looked at again.

Known elsewhere (the three papers read, the rest in summary; no code taken): the walk of (a) step 3 and the published speeds are [Ylitie, Karras and Laine's](https://research.nvidia.com/publication/2017-07_efficient-incoherent-ray-traversal-gpus-through-compressed-wide-bvhs); that a card's arithmetic decides the speed more than its memory is [Aila, Laine and Karras's](https://research.nvidia.com/publication/2009-08_understanding-efficiency-ray-traversal-gpus) addendum of 2012. The frame of Sponza: [a post on NVIDIA's forum](https://forums.developer.nvidia.com/t/ray-tracing-performance-in-optix-vs-vulkan-dxr/260558). WebGPU's proposals: [the trees](https://github.com/gpuweb/gpuweb/pull/11054) and [the rays](https://github.com/gpuweb/gpuweb/pull/11056), the second accepted as a proposal by the shading language's committee on Oct 27, neither one merged on Dec 22.

---

## 6. Verification & Quality Gates (Every Stage)

Every stage ships only after passing **all** of these, for what is built by then:
1. **Unit tests (`zbuild test-bvtree test-raytracer-v2 test-codecs`):** exact numerical/energy-conservation tests (HDRI 2D CDF white-furnace, normal-map tangent orthogonality, alpha-cutout hit rejection, ReSTIR DI vs. brute-force NEE: exact on average for D3's steps 1 and 2, and for step 3 the light lost, measured and bounded, D7's cells vs. full paths: the error and the light lost, Temporal SVGF motion-vector reprojection accuracy, parallel vs. serial BVH determinism).
2. **Visual & Quantitative Reference Checks (Headless Vulkan + `view_file`):** inspect captured PNGs of both **60 fps (`1 spp` + ReSTIR + D7's cells + Temporal SVGF)** and **10-second studio stills** across `DamagedHelmet`, `AnisotropyBarnLamp`, `Stanford Bunny`, `DragonAttenuation`, the scene of rooms and torches that comes with Stage 2's lights, and a foliage/alpha-mask scene once the leaves are in—zero Vulkan validation errors, `Ovfl:0 NaN:0`.
3. **WebGPU & Mobile Verification:** Chrome Dawn validates 100% of emitted WGSL kernels (`Stg <= 8`, `0 /*?`, `0` errors); mobile portrait standalone HTML loads fast with `0` console errors.
4. **Repo Hygiene:** `zbuild --complete doc-folds doc-pages doc-sync doc-gate lint-check asset-corpus` all green (`0 drifted`, `0` lint findings).

---

## 7. Journal
**Dec 23, bob3 (Simon's machine): the decisions, before any code.**
- D2 asked with three choices, (c) being new, and (a) recommended. Simon: "Continue". Taken as (a) until the six are listed back; what it takes was read in the code and stands under D2.
- Corrected on the way: the Windows kernels do carry their buffers' lengths (section 2, item 1); the device limit's name; the cost, about 150 lines and not 50; the status line counted seven decisions where there are six.
- D3 asked, with (c) new and (a) recommended in three steps: the neighbours serve one frame and are not stored, which takes the same rays as the form planned before and loses less light. Measured first, in a small program on the processor (the table under D3).
- Corrected on the way: two shadow rays a pixel, not one; 16 bytes a pixel only if all four words are integers; `b_accum` at 720p is 86.3 MiB, not 72.5, a plane having been left out.
- The code as it stands, at 300c77d1: lint of the whole tree and `test-raytracer-v2` pass, 35 tests of 35. No code of the raytracer has changed since P10.
- D3 decided: (a). Simon: "A". It is written into Stage 2 (item 5) and Stage 4; the first check no longer asks step 3 to be exact, which it is not.
- D4 asked, with (c) new and recommended: the kernels in one file, their tests in their own, as `robotgpu.zig` and `zn_mlp.zig` are kept. Corrected on the way: the buffers' bindings can live in a file below the root, which this plan denied; what stands against a split is the lint's rule on import cycles and the tutorial's quotes.
- D4 decided: (c). Simon: "I agree with c". The move is Stage 1's first commit.
- The WebGPU sample `cornell` studied, on Simon's word: 13 of its 14 files read (not the page's markup), its light rebuilt in a small program on the processor (section 2, item 7). From it a seventh decision, D7, measured before it is asked: the bounced light kept in the world costs six to eight times fewer rays than today's path for about the same error, and answers a change of light more slowly.
- Corrected on the way: a first run said that cells lose 8.6 % of the light whatever their size; it was time, not size, each bounce waiting for the one before (under half a percent after 300 frames).
- D7 decided: (b). Simon: "B". Written into Stage 4 (item 4), the buffer table (row 8), Stage 3 (item 4), D6 and the checks.
- cubyz's renderer read, on Simon's word, and its light tried on the processor in copies of its code (section 2, item 8; the measures under D5). From it a third choice for D5, (c), now the one recommended. No code changed, in cubyz or here.
- Two faults of cubyz's light found by running copies of its functions, for Charlie3: a campfire's shadow asks for chunks by their number where the map's keys are in blocks, and finds 0 of 9; a face on a chunk's border gets no light when its four neighbours in the wall are solid, so 3 % of the flat ground within 800 m of the spawn is drawn dark. The light also stops at some borders: a torch on flat ground loses 7 % of it on average and 33 % at worst (counted by its rule, not by its solver).
- D5 decided: (c). Simon: "C". Written into Stage 6, D5 and D6. D6's two orders are rewritten with it: cubyz's light comes first in both, and (b) now begins with Stage 2's lights, which makes it the one recommended.
- cubyz's cubes become a third as wide, on Simon's word to Charlie3. The rays measured again with the same world cut finer (under D5): with the finest cubes to 48 m, as Charlie3 builds them, and empty groups of two sizes, the sun's ray takes 12 to 25 % more steps, and the faces are nine times as many. Charlie3 repaired both faults of the light in its tree; D5's table measured again with that.
- D6 decided: (b). Simon: "B". The order of the work stands at the head of section 4.
- The whole plan then read against its seven decisions, and changed where it disagreed: invariant 6 (measured and bounded, where it said "must match"), the lighting row, the diagram, the G-buffer's normal, the denoiser's "2–3 frames" (an aim, not a measure), what waits for the `.hdr` codec, the name of the seam for raster games, and the scenes the checks look at. Three cited lines of code had moved with other work: the function or the field is named instead.
- Two things found missing on the way, and put into the order: a scene of rooms and torches, without which the many lights cannot be seen or measured; and the GPU's time for today's picture, which needs nothing new, so it is taken at the start of Stage 1.
- All seven listed back, D2's (a) among them. Simon: "All good. Begin". The plan is final and its work starts, with two pieces side by side: Stage 1, the tests' move first; and the plan of cubyz's light, written with Charlie3.
- D4's move done: the kernels' file goes from 5,227 lines to 3,464, `rt_kernels_tests.zig` holds the 15 tests and the two functions that run the kernels on the processor, 1,752 lines moved as they were. The compiled shader is the same but for its line numbers; 35 tests of 35 pass; two faults planted in the kernels turn 5 tests and 1 test red.
- Today's picture timed on the RTX, kernel by kernel, in one run of 72 seconds with Alex's leave (section 2, item 9). The example has three new keys for it: T, the kernels' times; H, 1280 × 720 in place of 800 × 450; [ and ], the bounces. Checked against the wall clock: 61 s of GPU time by its own clock in 72 s of run, the loading of seven scenes included.
- What the times say, and the plan had not foreseen: the rays are nearly all of a frame, and the 60 fps at 720p need them about twice as fast. No step of the plan makes them faster: to be put to Simon.
- D2's first check done, and with it Stage 1's items 1 and 2: the buffers take the size of the picture and the scene, and change while the program runs (section 5, D2, which says what it took and what was seen). `src/compute_host.zig` being the trainer's too, its two checks ran before it landed: in main since the evening of Dec 23.
- Asked by Simon while the work ran, and done before the rest of Stage 1: "A damaged helmet and a glass bunny and maybe others, inside a cornell box that i can interact with, in physics like in the fps demo, would be great". Key X opens it: the helmet, the bunny, two balls, a ring and two blocks, to grab, carry and throw (`toy_box.zig`, `convex_pieces.zig`; the scene of two levels, which the garden had in the example's own file, is now `two_level_scene.zig`, and both are made of it). Simon, after trying it on the phone: "Beautiful". The tutorial's section 10.5 explains it.
- Its costs on the processor: 1.5 microseconds a picture to refit and pack what the toys moved, 608 bytes to upload; 0.05 ms a step of 1/120 s with everything stirred, natively, and 0.11 ms as 32-bit web code run in node. Cutting the helmet and the bunny into convex pieces and letting all come to rest takes 0.23 s when the scene opens, 0.53 s in node. NOT measured: the GPU's time, and any of it on the phone.
- With it came a small first form of Stage 3. While something moves and the camera stands still, each pixel keeps its older samples if it still sees the surface it saw (`rk.keepHistory`, `Params.history_limit`), so the walls stay clean while a toy flies. It follows no motion: what moved keeps 3 samples, and the first turn of the camera still starts the whole picture over. Stage 3 replaces it.
- Two faults met on the way. The physics engine let a body joined from several shapes fall through a plane: it had no routine for that pair (`collidePlane`, with its test). And a swept body near a plane stops the engine with a crash: found, not repaired that day, and not used here (what else was wrong with it, and the repair: Dec 24, below).
- **The phone's picture of the toys, built that evening** (committed on Dec 24). Simon's screenshot of the phone lying down showed two pixels in three beside the room, and the bar over the lamp. What it took:
  1. `src/raytracer_view.zig`, plain geometry with its tests: a picture has a PLACE on the window, made of the window, the VIEW the camera looks through (what the bar and the open drawer leave free, `examples/zimr_raytracer_v2/panels.zig`) and the AREA it covers: in the two rooms the part of the window where the room is seen, elsewhere and with depth of field all of it. The kernels are as they were: the rays' corner and their two steps come from it (`RayGrid`).
  2. Pixels are counted, not measured in width and height (`RenderBudget.pixels`), so the picture's shape follows the room while the camera turns, in the same buffers. `TileGrid` cuts it into the fewest equal tiles.
  3. On a phone a picture is traced to its end as it was begun, in two tiles, and shown once it is whole. Before, each move of a finger began it again, and only its first tile was drawn anew. If pictures come slower than 22 a second, a dozen in a row, it gets fewer pixels: 86,000, then 62,000, then 43,500 (`PixelSteps`).
  4. `DrawComputeImage.draw` takes the part of the window to draw on, and whether to smooth between pixels (key S, on by default). The bar shows pictures a second.
  - For a window of 915 × 345 points: 86,000 pixels on the room, where some 20,000 of 67,840 were. Eight tests, and 53 faults planted in the geometry, each caught; three runs on the Radeon, one the size of a phone lying and one upright, without a validation error; the page in the stand-in browser at both sizes. NOT measured: a real phone, so neither its pictures a second nor which of the three sizes it keeps.
- **Seen on those pictures, for later:**
  1. Edges stay staircases however many samples there are: where the red wall meets the ceiling no pixel has a colour in between (why: Dec 24, below). A phone's pixels are enlarged two and a half times, so it shows there most.
  2. Glass that moves is dark, with black dots: what ends inside glass brings back nothing (after how many passes, and the repair: Dec 24, below). D7's cells would have a light to give there.
  3. Cornell's times on the RTX (section 2, item 9) are no longer comparable: every pixel now lies on the room.
- **Landed:** the seven commits of the day (the tests' move, the times, the buffers' sizes, the plane, the toys) are in main since 21:29 and on the site since 22:00: Alex merged them for that night's publish, on Simon's word in Alex's session. bob3's READY had named the first three only; Alex says that taking all seven was Alex's own mistake. Asked in bob3's own session what of the raytracer may go in, Simon chose "Not tonight"; the answer came at 23:17, after the publish. Whether the toys stay on the site was Simon's to say: "All good" (Dec 24), they stay.
- **`cubyz_light_plan.md`, draft 2** (that night, with nothing but files: the laptop was training). The game had become a thick forest, so the light under the trees is proposed before the sun's far shadows: it goes by the points it is kept in and not by the pixels, about a tenth of the work (computed). The sun's map is drawn only when something changes by now, so the ray no longer pays for itself by saving that pass; what it brings is shadows that creep, where the map's jump. Before any code: pictures and counts on the processor, then Simon's decisions L1 to L6.
- **`cubyz_light_plan.md`, draft 3** (around midnight, files only). Charlie3 answered from the game's code, and the order changed: first two steps without a single ray, since they help the phone too. The light leaves the rectangles and becomes a word for each face of a cube (A), and the mountains' shadow becomes a height, found in one pass over the land (B); Charlie3 says yes to both. Rays keep what only they can do: the light under the trees, the fires' shadows and their light thrown back, the near sun on strong GPUs. L1 to L5 are left to decide. The two programs that count and draw for it are written and wait for the laptop.
- **Why the rays are slow** (Dec 24, in the night, files only: the laptop was training). Three papers, our walk and the shader the card gets from it, read side by side. It gave an open decision, D8, with four choices and one of them recommended; it is asked once a small program has counted what the rays of the four timed scenes do. That program is written and waits for the laptop.
- **Why edges stay staircases and moving glass is dark** (Dec 24, in the night, files only). Both causes are read in the kernels and summed by hand. They fit the pictures; no run has confirmed them.
  1. *The edges.* After the first picture the rays spread over the pixel, so on an edge a pixel's mean holds both surfaces. The G-buffer knows only the one at the pixel's middle, and the denoiser takes what the other one gave for noise: where it fills half a pixel, 2 to 3 % of the colour in between are left after 30 to 50 samples, and most of it only after 256. **Repair, written with its test:** the last pass finds the other surface among the four neighbours, and by the pixel's own mean how much of the pixel it fills (`joinSurfaces`, called by `tonemapDisplay`). No new memory, and nothing changes in what is summed. Not repaired by it: paint edges and fine textures on one surface.
  2. *The glass.* A picture gives every path the same number of passes: in the toys 10, on a phone 5, and 4 while the camera turns. A path still inside glass after the last one has brought nothing, and its sample is black. The ball takes two passes to cross and a third for the wall behind it; the bunny has four faces and more on the way. What moves keeps 3 older samples at most, so each black one shows. **Repair, written with its test:** a hit on glass costs a path no bounce, and the picture gets a few passes more, in which only paths that met glass are still alive (`Params.glass_passes`: 6, on a phone 4, both guesses). With 0 the picture should be today's to the bit. Left as it is: a shadow ray stops at glass, whose shadow is a solid's.
  3. *Black dots on the mirror ball's rim* (found in the morning). The ball, a metal of roughness 0.03, is shaded as rough metal is. At its rim the smooth normal leans away from the flat triangle, and a reflection that dipped under the triangle ended the path, black. **Repair, written with its test:** the reflection is lifted just above the triangle, as a perfect mirror's is already.
  - All three lie beside the repository, never compiled: they change files that hold the phone's picture, which is not committed. To confirm them once the laptop is free: their tests, with 19 faults planted; a small program that counts the black samples after each pass, with today's kernels and with the repaired ones; pictures of both on the Radeon; the time of the added passes on the RTX, with Alex's leave.
  - To repair with the glass: after a switch of quality and back, `switchEnvelope` gives a glass scene 3 or 6 bounces, where `loadScene` had given it 5 or 10.
- **Fast bodies and joined solids in the physics** (Dec 24, in the night, files only): the crash met with the toys, read to its end in `src/zimrphysics.zig`. More was wrong than the crash. All of it is read in the code, and no run has confirmed it.
  1. *A solid joined from others* finds no contact with triangles or heights and falls through them; the code named this gap itself. **Repair, written with its test:** each part meets them on its own, as it did on blocks already.
  2. *A fast body* (`.linear_cast`) is swept along its step so that it goes through nothing, but the step's sweep knows convex solids only. A plane stops the program, and so does a solid that is turned or off its middle. Triangles, heights, joined solids and blocks count as one point each, so the body goes through them. And a body that touches anything stands still for as long as it is fast. **Repair, written with its tests:** the step sweeps as the physics' queries do, against every kind of shape, each part of a joined body on its own. What a body only touches, or moves away from, does not hold it. It is stopped up to 2.5 cm deep, a little deeper than solids rest in each other, so that the seams of a floor are out of its way: [Jolt](https://github.com/jrouwe/JoltPhysics/blob/master/Jolt/Physics/PhysicsSystem.cpp), which this engine is ported from, has nearly the same rule.
  - Nothing in zimr meets the second fault today: the one page that asks for the sweep, `zimrphysics_demo`, never gets fast enough for it (computed). Not repaired: two fast bodies whose ways cross can miss each other; wheels swept as solids, which nobody uses, have the same faults; and a sweep over blocks looks at 256 of them at most and drops the rest without a word (for Charlie3, whose cubes are small).
  - To confirm them: their tests, 23 faults planted, and today's engine seen to fail each new test. Then a commit each.
- **`RtWorld`, Stage 1's item 3** (Dec 24, in the night, files only): its shape is written into the item; its code and its tests, some 2,070 lines, lie beside the repository, never compiled. The tests keep plain lists beside the world and take every right answer from asking each triangle by itself; the writes for the GPU are made into the kernels' own arrays on the processor and asked through the kernels' own walk. 58 faults are ready to be planted, one a run. A small program times the small tree, built anew against refitted. Two faults were found while reading what the world builds on; both only show when memory runs out, and neither was tried yet:
  1. Three builders in `src/bvtree.zig` (`buildQbvh8`, in both of its ways, and `buildTlasQbvh8`) free their nodes twice if the last allocation fails. The two-wide ones do not.
  2. A table that finds memory for some of its arrays and not for all takes itself for grown, and what comes next is written past the end of the others: `SlotMap.grow` and `Entities.grow` in `src/entities.zig`, and in the 2D physics the bodies and the contacts (`growBodies`, `ContactPool.grow` in `src/zimrphysics2d.zig`).
  - Each has its repair and its tests, for a commit of its own.
- **Everything that waits for the laptop** has a copy in `scratch/bob3/`, which git ignores, with a README that says what to run, in which order, and what it must show: the three repairs of the raytracer, the two of the physics, the count for D8, the counts and pictures of cubyz's light, the game world, and one leak: `Resources.set` (`src/shader_runtime_wgpu.zig`), which puts another texture into a shader's bindings, never freed the bindings it replaced.
- **The lights, Stage 2's item 5: thought through, no line of it written** (Dec 24, in the morning). What the item left open, and how it is settled:
  1. The pick is a kernel of its own from the start (`wfPickLight`, between the shading and the shadow rays), where the item had it inside `wfShadeBounce`. It runs only in a scene that has a table, so the showcase's pictures stay the same to the bit, the shading stays short, and Stage 4's first step is there already.
  2. The table is an alias table, made on the processor when a light came, went, moved or changed. A material says whether its triangles are in it, and such a lamp shines from its front only.
  3. A ray that lands on a lamp by chance and a ray sent to it share the light by their chances, so nothing counts twice. The lamp's area cancels out of that: the hit needs its material and the lights' summed power, no search in the table.
  4. Left for later: the sun as one more light of the table, a lamp with a picture on it, rectangles as a kind of their own (two glowing triangles do).
- **The laptop is free since 09:30 on Dec 24**, for 45 minutes on the processor first: the checks that waited begin, in the README's order.
- **Dec 24, Simon: "Yes"** to committing the phone's picture, then each repair and the game world as soon as its tests pass, to bringing main into `zimr_bob`, and to pushing that branch. What had been written in the night with nothing but files was compiled, tested, repaired where the tests or a card said so, and committed, one thing a commit:
  1. *The physics.* Joined solids (0e2d8b3e) and fast bodies (6d75aa5c). All 23 planted faults are caught, after three tests had been made stricter.
  2. *The glass, in three tries.* Glass that a path looks through costs it no bounce any more, and a few passes follow for it. The first try (ea376f3c) made every hit on glass free, and in the belief that only their glass had needed them it took bounces from the toys: 3 on a phone where the menu had given them 5, and 6 on a computer in place of 10. No test looked at anything but the glass. The pictures at a phone's size did, laid side by side: the ceiling, which has its light from the walls and the floor alone, was a fifth darker. With 5 bounces the light was right again, but a picture took a fifth longer, where the count had said 2 % more rays: paths that come to glass by way of a wall are scattered over the whole picture, and after the fifth pass 3 pixels in 100 kept 43 % of all rows of 32 pixels busy. So now glass is free only as long as a path has met nothing else, and it is 7 % of the rows. The light is counted on the processor, as a share of what 24 passes bring; the time is a whole picture's at a phone's size on the Radeon, all in one run, with the old setting first and last (6.38 and 6.44 ms):

     | the toys' room | bunny | glass ball | walls and floor | ceiling | a picture |
     |---|---:|---:|---:|---:|---:|
     | a phone before: 5 passes, glass counted | 73 % | 88 % | 96 % | 93 % | 6.4 ms |
     | 5 + 4, every hit on glass free | 93 % | 97 % | 98 % | 95 % | 7.6 ms |
     | 3 + 4, only what is looked through | 77 % | 87 % | 89 % | 78 % | 5.3 ms |
     | **a phone now: 5 + 4, only what is looked through** | 91 % | 96 % | 96 % | 93 % | 7.2 ms |
     | a computer before: 10 passes, glass counted | 96 % | 99 % | 100 % | 99 % | 8.3 ms |
     | **a computer now: 6 + 6, only what is looked through** | 95 % | 97 % | 98 % | 96 % | 8.0 ms |

     NOT measured: a real phone.
  3. *The mirror ball's rim* (295bb411): one sample in sixteen was lost there.
  4. *The edges, in two tries.* The night's repair (5e8ba831) read from the light how much of a pixel the other surface fills. On paper and in its test, which had no noise, it was right; on the first pictures of 42 samples the edges looked dotted, because the noise of the light went into the share. Now the samples that meet the other surface are counted, in a fourth word of the G-buffer (`countFirstHit`). Its test has noise now, and the night's version fails it.
  5. *Memory that runs out*: the trees' builders (b89fa110), the tables that grow (9a97f82d).
  6. *The ceiling lamp's material may have any number* (54ec20bd). Found by the game world's first run on a real card: the room had no light from its lamp, while all tests on the processor passed. The kernels took material 3 for the lamp, which is where the example puts it; in the world another model had come first.
  7. *The game world* (417c6726), with `sendWorld` in `src/raytracer.zig`. All 58 planted faults are caught, after two tests had been made stricter. The toys' room drawn through it on the Radeon is the example's own picture, pixel for pixel, at rest, in the hand, thrown and landed, while every buffer grew in the middle of the run.
  8. *The leak* (c6afc5b5): two bind groups and two layouts fewer are left over in the page's own count.
- **What this day taught:** a repair that is only computed is a guess with good arguments. Four flaws got through every test: the dotted edges, the room without its lamp, the darker ceiling, and passes that looked free and were not. Three were seen in pictures from a real card and one in its clock. Such a picture is looked at whole, beside the one before: ceilings and corners too, not only what was meant to change.
- **Still open after it:** paint edges and fine textures on ONE surface stay as the pixel's middle has them. The denoiser divides the light by the paint at the middle of the pixel; divided by the mean of the paint that all of its samples met, both would come out smooth. That takes two words more a pixel, and is best tried with Stage 3, which changes the same words. `wfShadeBounce` is at 133.1 KB of WGSL, above the wish of 125 (invariant 4): the ceiling lamp's own code, two copies of it, goes when the table of lights comes. `Params` has no free word left: whoever needs one adds a row of four.
- **The tutorial's friendly tour** (Dec 24, on Simon's "Yes"): a first part for people less advanced, a fifth as long as the rest, stands at the top of the raytracer's tutorial. In main since that afternoon.
- **Dec 24, 18:10: the voxel game's light comes first**, and Simon left the decisions to Bob3. D8 is decided (section 5). What was built that evening, what it costs and what it taught are in the journal of `cubyz_light_plan.md`. This plan goes on when Simon names it again; next would be the lights of Stage 2 or D8's first step.
- **Dec 25: Frank goes on with this plan** (a new agent, in a cloud session with no graphics card), while Bob3 has the forest's light. Taken up where D8 says it begins: (a)'s first step, the box test alone. **Built, in main that morning on Simon's word; its times on the phone and on the RTX stand below.**
  1. *The box test* (`GridRay`, `NodeOnRay` in `src/bvtree.zig`). Along one axis the ray comes to the plane of step `q` at `zero + q * per_step`, and the two numbers serve all the planes of a node. So a node is put on the ray once, and four boxes are met at a time: a word holds four planes, and each takes a multiplication and an addition. No child's box is rebuilt in the world any more. The eight-wide walk of the kernels only: the two-wide one and the processor's meet their boxes as before, so that each can judge the other.
  2. *The words by fours* (`bindFours` in `src/kompute.zig`): a kernel sees a buffer of plain words four at a time, and a node comes in six reads in place of 24. Mesa's compiler for the Radeon makes the same machine code of both, so there it brings nothing; it is for the browsers, which check every read, and for drivers that do not gather them.
  3. *No box may be lost to rounding.* The planes a ray comes in by are moved nearer and those it leaves by farther, by 16 half ulps of the numbers they are made of; all rounding together, a WGSL division included, comes to 14 at the worst (the sum stands above the code). Held against exact arithmetic (113 bits) with 30,000 nodes of up to eight boxes, small ones, huge ones, flat ones and ones far from the origin: every box met is let in, and none that is farther off than twice the slack. The test begins to fail between 3/8 and 1/4 of the slack.
  - **What it costs.** Counted in what Mesa's compiler makes for the laptop's Radeon 780M: a node's eight boxes took 962 instructions and take 184, its loads and the setup included. The rest of the walk is as it was, and by now a child that is met costs more to put on the stack (some 48 instructions) than its box costs to test (23): that is (a)'s step 3. The kernels' WGSL grew, since the children are written out: 90.6 to 103.5 KB for the nearest hit, 74.0 to 85.4 KB for the shadows.
  - **Timed on the software card only**, which is a processor of four cores: all rays of a frame with six bounces, at 800 × 450 and in Cornell at 431 × 438, took 238, 259, 223 and 647 ms in Cornell, helmet, grid and garden, and take 170, 176, 176 and 467: a fifth to a third less (two runs of each, in turn; the shading, which did not change, moved by up to 10 % between them). It says that the walk does less, and not what the RTX will say. D8's reckoning hopes for about half there.
  - **The pictures are the ones before, pixel for pixel:** Cornell, helmet, lamp, bunny, grid, slats, garden, sky and toys, the grid and the garden in motion, refitted by the GPU and the grid by the processor too, both trees, all three triangle tests. NOT looked at: the dragon, whose file is not in the repository. No validation error. All 15 kernels pass Chrome's own compiler with eight storage buffers, and the page draws Cornell there on its software card.
  - **Seven faults planted in the box test, all caught; seven in the walk, six caught.** The seventh tests every box against the ray's first `t_far` in place of the present one: it changes no picture and opens no node more, it only stacks more, and no test looks at that.
  - **Found on the way.** (1) A ray through the edge between two walls meets two triangles at the very same `t`, and which one it ends with is the last one it tested. Two pixels of Cornell's test picture changed with the new order. That test now asks brute force where such ties are, and wants all other pixels equal. (2) A triangle seen edge-on has its own `t` wrong in the fifth digit, so at a corner of six triangles two right walks can differ by that much.
- **Dec 25: Simon's phone has the box test's first times from a real card** (Galaxy S23 FE, Adreno 7xx, Chrome 159). A page of its own ran the old walk and the new one in turns, old, new, new, old, on the same rays and in the same pictures, and took the times from the phone's GPU clock: Chrome gives a page that clock for its kernels too, which D6's text on timing did not know. Medians of some 36 pictures each, at the phone's own sizes, three bounces (the bunny five):

  | | Cornell | helmet | grid | garden | glass bunny |
  |---|---:|---:|---:|---:|---:|
  | all rays before | 88.3 ms | 85.7 ms | 104.1 ms | 200.7 ms | 178.9 ms |
  | **all rays now** | 32.4 ms | 34.4 ms | 34.5 ms | 78.6 ms | 70.6 ms |
  | nearest hits alone | 76.1 → 24.8 | 75.4 → 27.5 | 93.3 → 27.8 | 175.4 → 63.6 | 171.7 → 65.9 |
  | shadow rays alone | 12.3 → 7.6 | 10.7 → 6.9 | 10.8 → 6.7 | 25.4 → 15.1 | 7.2 → 4.5 |

  So 60 to 67 % of the rays' time is gone there, where D8 hoped for half on the RTX. The light is the same in every one of the 85,800 pixels compared in each scene. The two shaders take 0.65 s to be made, as before. A phone's screen is not reached at 60 fps by this yet: the rays of a picture take 32 to 79 ms at some 43,000 to 62,000 pixels.
- **Dec 25: the box test on the RTX takes a third off, not half** (Alex's four runs of `gpu_times.script`, 10:11: `f6ec159f` before, `f7a74462` after, in turns; screen on, driver 596.13, 51 W on average). Milliseconds of a frame with six bounces, the mean of two runs that differ by 1.5 % at most:

  | | Cornell | helmet | grid | garden |
  |---|---:|---:|---:|---:|
  | nearest hits | 24.2 → 15.9 | 11.6 → 7.6 | 13.4 → 8.8 | 36.2 → 24.0 |
  | shadow rays | 10.6 → 6.6 | 4.2 → 2.7 | 4.7 → 2.9 | 11.8 → 7.2 |
  | **both** | 34.7 → 22.5 | 15.8 → 10.2 | 18.0 → 11.7 | 48.0 → 31.2 |
  | the whole frame | 38.4 → 26.0 | 18.0 → 12.4 | 20.0 → 13.7 | 51.0 → 34.2 |

  - The rays take 35 % less in each of the four scenes, and a frame 31 to 33 %. D8 had reckoned 43 to 48 % and the phone gave 60 to 67. So on that card the arithmetic of the boxes was a smaller part of a ray than D8's reading says, and by its own rule (b), the card's ray units, and (c), a smaller picture, are to be looked at again before the next step of (a). That question goes to Simon. The lamps come first.
  - The last pictures of both programs are the same on the RTX. On the Radeon a frame now takes 85.9, 45.1, 49.2 and 84.7 ms; before was not run there.
- **Dec 25: no ray may walk without an end** (`max_walk_turns` in `src/gpu/rt_kernels.zig`; Bob3's advice). NVIDIA's compiler got a loop of the forest's walk wrong on Dec 24, such rays went on for ever, and the driver took the card away three times. Our two walks had no limit either. Now each turn of a walk's outer loop is counted, and after 768 of them the ray stops and is counted with those whose stack was full, which the panel shows.
  - The hardest rays of the example's scenes take 107 turns in an eight-wide tree (the helmet) and 150 in a two-wide one (the garden), counted over every ray of ten scenes. A whole 720p picture of rays that run into the limit would end within the driver's two seconds, reckoned from the RTX's speed of Dec 23.
  - The ten pictures are the ones before, pixel for pixel. It costs 29 instructions of 5,276 in the nearest-hit kernel and 11 of 2,324 in the shadow kernel (Radeon 780M, counted), and nothing that shows in the software card's times. Five faults planted, all caught (one of them by the compiler).
  - The report of the kernels' times (key T) now also says what a ray does: nodes, triangles, the most of each, and how many gave up. The same scene must say nearly the same on every card. One that says something else has got a kernel wrong, whatever its picture looks like.
  - The loops leave by `break`, and afterwards only their counter is asked: of the shapes Bob3 tried on the RTX, that one came out right. My first version had one that came out wrong there, a flag beside the counter in the loop's head, read after the end. Whether these long loops would have gone wrong too, nobody has tried. The new shape draws the same eleven pictures, pixel for pixel, and costs 4 instructions in the walk and 19 in the shadows'.
  - **The afternoon's correction: the shape with `break` made the old scenes 10 to 12 % slower on the RTX.** Alex ran the morning's program and mine one after the other there (1280 x 720, 6 bounces, ms a frame), found the walks' loops behind it (`wfTraceQbvh8` 15.85 → 18.04 in Cornell), and timed a third shape, which is in now: one flag alone in the head, as before the limit, and the turn counted beside it in the body. Morning, `break`, now: Cornell 25.83, 28.49, 26.37; helmet 12.28, 13.50, 12.51; lamp 18.08, 20.02, 18.44; bunny 20.67, 22.79, 20.99; dragon 23.53, 26.11, 23.93; grid 13.48, 15.01, 13.74; garden 33.82, 38.07, 34.52; the house of torches –, 68.1, 62.9. The limit itself costs 2 %. On the Radeon 780M there is no difference. On both cards the check against the processor's twin passes, no ray runs into the limit, and the house is the same pixel for pixel. So a loop's shape is timed on the RTX before it is believed, as well as looked at.
- **Dec 25: many lamps, and one shadow ray that picks among them** (Stage 2's item 5, on Simon's "Yes start the lamp"; in main since `6bbf2126`). Built as settled on Dec 24. In a scene with a table of lights `wfPickLight` looks at 16 lamps for each path at each hit, drawn by their power alone, and keeps one by what each would bring if nothing stood between.
  1. *The table* (`src/raytracer_lights.zig`): a row a lamp, a glowing triangle or a ball that shines, with a cone or all around. The world (`RtWorld`) makes it anew when a lamp came, went, moved or changed: 24 µs for a house of 234 lamps that all flicker, and 15 KB to send. It was 250 µs until a mesh knew which of its materials its triangles really name.
  2. *How right it is*, against closed formulas, on the processor: glowing panels 0.30611 ± 0.00003 where 0.30613 is right, a ball 0.30257 ± 0.00003 for 0.30256, a spotlight 0.2241 ± 0.0001 for 0.2240. In a closed room with 24 bounces the pick and chance alone agree within 0.1 % on matte, metal and coated walls, each ± 0.05 %; the sun and a lamp together bring the sum of each within 0.1 %.
  3. *What was tried and kept.* Looks, by the variance of a sample at the first hit in the house below: 1, 4, 16 and 64 looks leave 16.1, 3.3, 0.80 and 0.17. 16 at later hits too: there they halve the noise of 8. For the light that is shared with rays that land on a lamp by themselves, the pick counts as the ROOT of its looks: as one it was a tenth worse on matte walls, and as all of them three times worse on metal of roughness 0.1. The looks lie on a lattice (R3) from a random start: 4 to 11 % less noise than independent ones.
  4. *What a later hit brings is held to 24* (`firefly_clamp`). The house below keeps 97 % of its light so, and loses 43 % of the noise; held to 6, as the other scenes are, it would keep 93 %. The limit stands in the pick, before the shadow ray. The old place, the sum of a sample, took half of all light close to a torch, so it is off where there is a table.
  5. *What it costs*, counted for the Radeon 780M: `wfPickLight` 890 instructions (44.7 KB of WGSL), and `wfShadeBounce` 336 more (186.6 KB by now, against the wish of 125; the ceiling lamp's own code goes next). **NOT measured: any real card.**
  6. *Checks.* 71 faults planted in the kernels, the table and the world, all caught (the commit of the core says 66 and had 65). The eleven pictures of the old scenes are the same pixel for pixel. Chrome's compiler takes all 16 kernels.
- **The house of rooms and torches** (`examples/zimr_raytracer_v2/torchlit_house.zig`, key L): 36 rooms, 216 torches, 9 lanterns, 14,460 triangles in 11 meshes, 619 entities. It is the first scene on `RtWorld`. A torch that is touched goes out or burns again, a touch elsewhere is where the camera goes, and seen from above the house has no roof. The flame of a torch is only seen; a ball inside it is the lamp, and shadow rays pass by what is only seen (`mask_seen_only`). Its 27 planted faults are caught. On the software card the panel's check of 64 pixels against the processor's twin finds no difference there, through either tree (key K stops the flicker, for the check wants a still scene).
  - **What the pictures show, and the next step answers:** the wall around a torch is dotted for a second. The torch beside it is one lamp of 234, so 16 looks find it for 7 paths in 100. While something moves, the denoiser takes those few bright samples for sparks and drops them, and the picture gets darker. Each place needs a list of the lamps near it, which D3 left for later. More looks at the whole table would help little: 64 of them still miss it 3 times in 4.
- **Dec 25: each place has a list of the lamps near it** (`NearLamps` in `src/raytracer_lights.zig`; `nearPlace`, `worthOfNearness` and `lookAtLamp` in the kernels; in main since `6bbf2126`). It answers the dotted walls of the entry above. The space around the lit lamps is cut into cubes, eight for each lamp and 2,048 at most, and a cube has a small table like the big one: the 32 lamps that are worth most there, by their power over the square of their distance to the cube. Of a path's 16 looks, 12 draw from the list of the place it is in and four from the whole table, for what no list holds. Up to 16 lamps there are no lists: the looks find each of so few anyway.
  1. *Why lists, and not D3's tree over the lamps.* A tree is walked anew by every look, and a list is found once for all of them. The chance of drawing a lamp must also be known when a ray lands on it by itself. With a list that needs no search: a lamp is in it when it is worth more than the list's cut, and both numbers stand in the list's head.
  2. *A list may be out of date, and the light stays exact.* Beside each lamp stands where it was and how strong when the lists were made, and the chances are reckoned from that. So flames flicker and sway while no list changes, until one is twice or half as strong, or a tenth of a cube's side away. Then the places get new lists where it was in, or gets in. A lamp keeps its row in the table for as long as it lives, and one that goes leaves a dark row behind.
  3. *What they bring*, in the house, by the variance of a sample. The last column is how often the 16 looks have the torch among them that lights the pixel most:

  | | first hit: the middle pixel's, over its light squared | whole paths, 5 bounces: the mean | the torch is looked at |
  |---|---:|---:|---:|
  | a room | 5.7 → 2.6 | 1.02 → 0.11 | 8 % → 58 % |
  | the wall beside a torch | 7.6 → 0.68 | 12.4 → 0.58 | 6 % → 88 % |
  | four rooms from above | – | 0.29 → 0.07 | 8 % → 73 % |

     After the denoiser, 4 samples with lists look better than 32 without (key J in the house switches them off). The whole paths before were held to 24 at later hits and are not now: with lists no picture shows a difference, so all of the light is back.
  4. *What they cost.* The processor makes all 1,728 lists of the house in 2.8 ms, and when a torch is switched some 260 of them: 0.9 to 1.5 ms for the switch as a whole. A picture in which all the flames flicker takes it 30 µs and 19 KB to send, for a lamp's row is five `Vec`s by now. With 1,000 lamps all lists take 6.6 ms and one lamp carried about 0.25 ms, with 4,000 lamps 12.1 and 0.19. The lists fill 1.1 MB at most, in the buffer of the instances (0.56 since "no dark dots" below). The WGSL of `wfPickLight` grew from 42.8 to 49.8 KB and that of `wfShadeBounce` from 155.4 to 159.8 (as the page has it; the numbers two entries up were counted with more around them). On real cards, measured by Alex at 1280 x 720 with 6 bounces: the house takes 62.9 ms a frame on the RTX 5060 and 207 to 222 on the Radeon 780M. On both, the check against the processor's twin passes, and no ray is given up.
  5. *Tried and dropped.* Drawing by how far a lamp's worth is above the cut, which would let it leave a list softly: 2.8 where the plain worth has 2.5 (the room's middle pixel). Lists of 24 lamps (2.7) and of 16 (3.5). Finding the strongest eight at a time: no faster for the house (3.3 ms against 3.2), only for 4,000 lamps (7.4 against 12).
  6. *What is left open.* (a) With lists, 8 looks are nearly as good as 16 (1.9 against 1.7) and 4 not much worse (2.1): a card's time decides. (b) In the very first picture dark dots stand around the torches, for the denoiser drops what is too bright and keeps what is too dark. They are gone after four samples. (Answered below, "no dark dots".) (c) A list does not know what stands in between. If each place knew which of its lamps are seen from it, the middle pixel's 2.6 would be 0.9 at the first hit. D3's second step, the pixel's own past, learns the same by itself. (d) Thousands of lamps that all travel would need their lists made on the card.
  7. *Checks.* 126 faults planted in the kernels, the table, the lists and the world, and 28 in the house, all caught; nine of them only after the tests were made stricter. Light against the exact answer: a lamp at the very end of a list, one that just missed it, and a large panel whose list makes it likely or not. The eleven pictures of the old scenes are the ones before, pixel for pixel. In the house the check of 64 pixels against the processor's twin finds no difference, with no validation error. Chrome's compiler takes all 16 kernels, with eight storage buffers.
  - **Three repairs in the house.** On the phone it was another house, with 611 things in place of 619: some of its lots were drawn as `usize`, which has 32 bits in a browser. Both have the same one now, compared as numbers, thing by thing. A touch was dropped when a picture took longer than the touch: now only the time with the finger down counts. And from above a torch took all touches within 1.25 m of it, so that a floor was hard to touch: half a metre is the most now.
- **Dec 25: wax and color get a lamp's light at once** (`LampSurface` and `wfPickLight` in the kernels; in main since `6bbf2126`). In the pictures of the entry above, the waxed tiles of the house had handfuls of bright dots where a torch is mirrored in them, at 32 samples too.
  1. *The cause.* A coated surface sends light on by its wax and by the color below it, and a path goes on by one of the two, by lot: one time in twenty the wax, which then counts twenty times. `wfPickLight` looked at the lamps for the part that was drawn, so the mirrored torch was there in one sample out of twenty, and twenty times too bright.
  2. *The repair.* A look adds up what the lamp brings by both parts, whatever the lot said. The path waits with its color, how much of the gloss has that color, how much light the gloss lets through, and how often a path takes the gloss: three words, one of which was free. Where the next ray may land on a large lamp by itself, each part leaves it its share by its own chance, the lot's chance included.
  3. *What it brings*, by the variance of a sample in the house: 28 % less at the first hit of a room (0.0301 → 0.0218), 9 % less over whole paths of five bounces (0.112 → 0.102), and next to nothing where no tile is seen. The mean is the same (0.2475 and 0.2474). Most of the noise in a room was never the wax, but the dots stood out.
  4. *Tried and dropped:* going on by the wax or the color by how much light each sends on, in place of by the wax's chance alone: 0.097 in the room, the same elsewhere. It would change every old picture for little.
  5. *What is left in the tiles.* A torch two rooms away that the looks seldom find: D3's second step. The lit wall, mirrored in the wax: that is bounced light, D7's cells. And the ray to the sun still goes by the lot.
  6. *Checks.* A new test holds wax, metal, half metal and chalk under a small lamp against the formula of the books: the mean within 0.3 %, and every single sample within 5 %, which no lot can do. Another sees a waxed floor in a tinted mirror. Of 18 faults planted in the new code all are caught, and with those of the entries above all 144 in the lamps. The eleven old pictures are the ones before, pixel for pixel, and the house has no difference to the processor's twin. WGSL: `wfPickLight` 49.8 → 51.7 KB, `wfShadeBounce` 159.8 → 160.8.
- **Dec 25: no dark dots while one walks** (`drawFromList` and `wfPickLight`, `weightOfPixelsAround` and `wfDenoisePrefilter` in the kernels, `makeList` in `src/raytracer_lights.zig`). While one walks through the house, each picture is a first one, with one sample a pixel. Of its pixels 18 to 41 in 100 were less than 0.6 times as bright as is right: the walls had dark dots around every torch. There were two causes, and each has its repair.
  1. *The looks missed the torch.* Of 12 looks thrown at a place's list, all missed the torch that lights the wall in one path of eight. Now they go along the list in even steps, from a random start in the first. So a lamp with more than a twelfth of the list's worth is never missed, and each is still looked at as often as its share says. For this the list is no alias table any more: it holds where each lamp's part of the way ends, four in a row, and `drawFromList` halves the way three times. A list has 17 `Vec`s in place of 33.
  2. *The denoiser kept the dark.* It cuts sparks, and leaves alone what is black: a sample whose lamp stands behind a wall. Where lamps are picked, a pixel is now mixed with its neighbors on the same surface, light only and without the paint. A neighbor counts as much as the pixel itself with one sample, a quarter as much with two, a sixteenth with four. And a right pixel with black ones all around it was taken for a spark: the limit lies higher by half of the screen's white in a first picture, and falls back in the same way.
  3. *What it brings*, before → now. The error is the root of the mean square against 1,024 samples without a denoiser, of 255; "dark" is less than 0.6 times as bright as is right, of 1,000 pixels; the variance is a sample's, with 16 looks.

  | | error, first picture | dark in it | error, 4 samples | error, 16 | variance, first hit | variance, 5 bounces |
  |---|---:|---:|---:|---:|---:|---:|
  | a room | 30.4 → 12.5 | 182 → 18 | 11.3 → 9.9 | 7.8 → 7.8 | 0.0206 → 0.0143 | 0.100 → 0.087 |
  | the wall beside a torch | 41.8 → 10.4 | 225 → 9 | 10.1 → 7.8 | 6.4 → 6.3 | 0.215 → 0.111 | 0.510 → 0.365 |
  | the house from above | 28.7 → 20.5 | 264 → 87 | 16.6 → 16.4 | 13.9 → 14.0 | 0.037 → 0.027 | 0.048 → 0.035 |
  | a mirror | 50.9 → 20.2 | 411 → 53 | 21.6 → 15.7 | 13.2 → 13.0 | – | – |

     The mean light is the same to a thousandth. The torch that lights a place most is now looked at in every path on 45 % of a room's pixels and on 90 % beside a torch; before, no place could be sure of it.
  4. *Tried and dropped.* Weighing each pixel by the measured noise around it: nothing gained. A limit three times as high in place of one higher by a fixed amount: the same, with one more constant. Cleaning a rough metal as paint is cleaned: 0.2 better in a first picture, but in a still one the hoops of the barrels were flat gray bands, without their gleam and their dark ends.
  5. *What it costs.* WGSL: `wfPickLight` 51.7 → 54.0 KB, `wfDenoisePrefilter` 32.6 → 36.1. **NOT measured: any real card.** With one to three samples, an edge of light is softer by a pixel.
  6. *What is left.* From above, a room is a few pixels wide and a neighbor is often another thing: 87 of 1,000 stay dark there. The scenes with a single lamp could use the same mixing while something moves; they are untouched, for Simon has to see such a change first.
  7. *Checks.* Two new tests, each seen to fail. Under a lamp among a hundred others no sample is darker than half of its light. A first picture with a third of its samples black has 2 dark dots of 1,024 pixels in place of 271, spreads no spark, keeps its paint, and an even light passes through it unchanged. Of 158 faults planted in the lamps' files and 12 in the denoiser all are caught. The eleven old scenes are the same pixel for pixel. In the house the check of 64 pixels against the processor's twin finds no difference through either tree, with no validation error. Chrome's compiler takes all 16 kernels, with eight storage buffers.
  8. *And on a phone* the check against the twin was never asked for: `tracePhoneTile` asks for it now, once the first picture is whole.
