# `zimr` Ray Tracer v3 — 60 fps Game Engine & 10-Second Studio Renderer Plan

**Status:** FINAL, and under way since Dec 23. Simon agreed to the seven decisions (section 5) as one list and gave his go: "All good. Begin". The order of the work heads section 4; the journal (section 7) says where it stands.  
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
| **Motion** | Smooth camera orbit + moving/deforming game entities with **zero reset-to-noise flicker** (screen-space motion vectors + history clamping + GPU TLAS refit) | Optional camera/object **motion blur** + thin-lens DoF + pure-Zig PNG export |
| **Game Integration** | First-class **`RtWorld` + `RtRenderer`** API in `src/raytracer.zig` + shared CPU `BVTree` raycast/occlusion/overlap queries | Press one key (Photo Mode) inside any game to freeze gameplay and converge a 10-second studio still! |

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
   - **For the 60 fps:** the frame this plan aims at sends the eye's ray, two shadow rays (D3) and 1.2 to 1.7 rays for the bounced light (D7). At these prices it takes 9 to 10 ms in Cornell, 17 to 20 for the helmet, 22 to 26 for the grid and 31 to 36 in the garden; a frame has 16.7. **So the rays must become about twice as fast, or the picture smaller** (960 × 540 has 56 % of the pixels).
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
│  • `RtWorld`: flat handle pools (Mesh/BLAS, Material+Atlas, Entity+PrevXfm,│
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
1. **cubyz's light** (D5), by a plan of its own, agreed with Charlie3 before any code. It needs none of the stages, but for its photo on the web, which needs Stage 1's buffer sizes. While it waits, for Charlie3 or for a try on the phone, step 2 goes on.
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
   - Single pure struct computing exact element offsets for `b_prim_meta`, `b_instances`, `b_materials`, `b_accum`, `b_display` from a `RenderBudget` (`.mobile_rt`, `.game_60fps`, `.studio_10s`, `.custom`).
3. **Game-Ready `RtWorld` (`src/raytracer.zig`):**
   - Flat handle pools (`MeshHandle`, `MaterialHandle`, `EntityHandle`, `LightHandle`):
     - `addMesh(tris) -> MeshHandle`: builds `QBVH8` + `BVH2` BLAS once.
     - `addMaterial(mat) / packTexture(rgba, w, h) -> MaterialHandle`: incremental shelf-packer in the 2D atlas.
     - `spawnEntity(mesh, transform, mat_override) -> EntityHandle`: creates TLAS instance + stores `prev_transform` automatically!
     - `setEntityTransform(h, mat)`: updates current transform & marks dirty (zero heap allocations!).
     - `addPointLight / addSpotLight / addRectLight` + automatic extraction of emissive mesh triangles into the `LightTable`.
     - `setEnvironmentHdr(rgbe_bytes)`: decodes `.hdr` + builds 2D marginal/conditional alias table (it comes with Stage 2, items 1 and 2).
     - `syncGpu(renderer)`: uploads ONLY dirty instances/lights/materials and dispatches GPU bottom-up TLAS refit (or incremental rebuild when entities spawn/despawn).
   - **Shared Gameplay Queries (`world.raycast`, `world.occluded`, `world.sphereOverlap`):** executes directly against the exact same `BVTree` TLAS+BLAS on CPU for bullets, AI sightlines, camera collision, and mouse picking!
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
     - `w3`: `(entity_id & 0xFFFF) | (roughness_u8 << 16) | (flags << 24)`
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

Asked one at a time, before any code, answered by Simon, and agreed by him as one list on Dec 23.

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
6. `RenderBudget` names a picture and a scene, `GpuArenaLayout.compute` turns them into the lengths and the places of the parts, and `Params.setLayout` tells the kernels: Stage 1's item 2, but for its named budgets, which come with the renderer that uses them.
7. The example gives its pipe the size of each scene and each picture. `z.DrawComputeImage` takes the display buffer when it is made, so it is made again with it - at the start of the next frame, because a button is handled when the frame has already drawn the old one.
8. Each device's own limits were readable on the web too (`wgpu.deviceCapabilities`), which this plan denied; a field past them is refused.

**First check, done Dec 23:**
- Under the validation layer on the Radeon, a pipe with 1,000 words where its module declares 65,536, then all of them, then 300: it reads zeros after each change, then what a kernel wrote, to the last word; the other fields keep their contents; after 1,300 changes the host holds no more than before. Seven faults planted in the change each turn it red.
- The raytracer's example, built before and after: 13 pictures of 13 the same to the last bit, over six scenes, two sizes and both trees, no validation error. Its buffers now take 36.9 MiB for the Cornell box at 800 × 450, 62.6 at 1280 × 720 and 67.8 for the helmet there, instead of 154.2 for everything; a phone's 176 × 368, 13.2 instead of 55.5 (computed).
- On the processor: the kernels draw the same picture in the shortest buffers as in the longest, everything around spoiled first, and touch nothing past the end. Of 16 faults planted in the layout, 15 were caught; the last, a 1080p picture's planes too short, has its check now.
- Not seen yet: a phone, and a picture larger than 1280 × 720, which the processor's twin cannot hold: it comes with the still (Stage 5).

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
- Picking near lights with a small tree over the lights, instead of by power, halves (a)'s noise in a big world (1,000 lights over 192 m: 1.53 to 0.74 in rooms, for step 2) and changes little at 48 m. It can come later: only the first pick changes.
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
- D2's first check done, and with it Stage 1's items 1 and 2: the buffers take the size of the picture and the scene, and change while the program runs (section 5, D2, which says what it took and what was seen). It lands in main after the night's run, `src/compute_host.zig` being the trainer's too.
- Asked by Simon while the work ran, and done before the rest of Stage 1: "A damaged helmet and a glass bunny and maybe others, inside a cornell box that i can interact with, in physics like in the fps demo, would be great". Key X opens it: the helmet, the bunny, two balls, a ring and two blocks, to grab, carry and throw (`toy_box.zig`, `convex_pieces.zig`; the scene of two levels, which the garden had in the example's own file, is now `two_level_scene.zig`, and both are made of it). His word when he tried it on his phone: "Beautiful". The tutorial's section 10.5 explains it.
- Its costs on the processor: 1.5 microseconds a picture to refit and pack what the toys moved, 608 bytes to upload; 0.05 ms a step of 1/120 s with everything stirred, natively, and 0.11 ms as 32-bit web code run in node. Cutting the helmet and the bunny into convex pieces and letting all come to rest takes 0.23 s when the scene opens, 0.53 s in node. NOT measured: the GPU's time, and any of it on the phone.
- With it came a small first form of Stage 3. While something moves and the camera stands still, each pixel keeps its older samples if it still sees the surface it saw (`rk.keepHistory`, `Params.history_limit`), so the walls stay clean while a toy flies. It follows no motion: what moved keeps 3 samples, and the first turn of the camera still starts the whole picture over. Stage 3 replaces it.
- Two faults met on the way. The physics engine let a body joined from several shapes fall through a plane: it had no routine for that pair (`collidePlane`, with its test). And a swept body near a plane stops the engine with a crash: found, not yet repaired, and not used here.
