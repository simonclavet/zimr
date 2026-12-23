# `zimr` Ray Tracer v3 — 60 fps Game Engine & 10-Second Studio Renderer Plan

**Status:** DRAFT (awaiting Simon's decisions on D1–D7; no implementation until explicit go-ahead).  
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
| **Lighting** | Many dynamic lights (torches, headlights, muzzle flashes, emissive panels, HDRI sky) via **ReSTIR DI** | Full unbiased **MIS NEE** across **HDR `.hdr` IBL (2D CDF)** + **Emissive Mesh CDF** + analytical lights |
| **Materials** | Principled PBR, **normal maps**, **alpha-masked foliage**, clearcoat, metallic, volumetric glass | Exact same BSDF + textures (zero material discrepancy between 60 fps gameplay and 10 s photo mode!) |
| **Motion** | Smooth camera orbit + moving/deforming game entities with **zero reset-to-noise flicker** (screen-space motion vectors + history clamping + GPU TLAS refit) | Optional camera/object **motion blur** + thin-lens DoF + pure-Zig PNG export |
| **Game Integration** | First-class **`RtWorld` + `RtRenderer`** API in `src/raytracer.zig` + shared CPU `BVTree` raycast/occlusion/overlap queries | Press one key (Photo Mode) inside any game to freeze gameplay and converge a 10-second studio still! |

### Architectural Invariants (Non-Negotiable)
1. **Zero external dependencies:** 100% pure Zig + `zimr` (including `.hdr` Radiance RGBE codec, Sobol/blue-noise tables, ReSTIR DI, Temporal SVGF, parallel CPU builder).
2. **Strictly <= 8 GPU storage buffers** across every kernel (guaranteed portable on WebGPU, mobile Adreno/Mali, and native Vulkan).
3. **Zero `f32 ↔ u32` bitcasts** in GPU kernels (proven necessary for mobile GPUs with FTZ / NaN-quieting).
4. **Loop-free, lean Wavefront stages** (`<= ~125 KB` peak WGSL, compiled lazily 1 stage at a time so mobile browsers stay responsive and never hit QGLC/Adreno megakernel miscompilation).
5. **Fat and flat, data-oriented Zig:** plain handles, flat arrays, explicit allocators, zero OOP/vtables, clean separation between geometry (`bvtree.zig`), codecs (`codecs.zig`), dynamic compute host (`compute_host.zig`), GPU kernels (`src/gpu/rt_kernels.zig`), and game/studio orchestration (`src/raytracer.zig`).
6. **Ground-truth convergence oracle:** every real-time approximation (ReSTIR DI, Temporal SVGF) must match the unbiased 10-second reference path tracer on static scenes (measured via PSNR/RMSE and `GPU <-> CPU parity: PASS` on core trace/shade stages).

---

## 2. Deep Study of Current `zimr` Foundations (Verified in Code)

Before designing, we audited the exact capabilities and bottlenecks in the repository:

1. **`kompute` ALREADY emits runtime-sized GPU storage arrays (`src/spv2wgsl.zig:1752`, verified in emitted `compute.wgsl`):**
   - Emitted WGSL declares `struct kbuf_nodes_block { field_0: array<u32> }` and `struct kbuf_accum_block { field_0: array<vec4<f32>> }` (`OpTypeRuntimeArray`), with **zero compile-time array lengths baked into SPIR-V or WGSL**.
   - **Bottleneck found:** `src/compute_host.zig:1243` sizes every GPU buffer strictly from `@sizeOf(@FieldType(Buffers, fname))`. That forces every app to pay fixed compile-time VRAM (55 MiB web / 154 MiB native) and prevents resizing resolutions (e.g. 720p 60 fps ↔ 1080p 10 s still) or scaling triangle counts (10k mobile game ↔ 2M desktop scene) at runtime.
   - **Fix:** Add `initGpuSized` + `resizeField` (~50 LOC in `src/compute_host.zig`), recreating only the affected GPU buffer and bind group—zero shader recompilation! Benefits *every* `zimr` compute app.
2. **Showcase GLBs ALREADY carry unused PBR detail maps (verified via GLB JSON inspection):**
   - `assets/models/damaged_helmet/damaged_helmet.glb`: carries `normalTexture` (`index: 4`) and `occlusionTexture` (`index: 3`).
   - `assets/models/barn_lamp/anisotropy_barn_lamp.glb`: carries `normalTexture` (`index: 0`), `occlusionTexture` (`index: 1`), `KHR_materials_clearcoat`, and `KHR_materials_anisotropy`.
   - `src/codecs.zig:12484-12487` **already parses** `normal_texture` and `occlusion_texture` indices! We only need to parse `normalTexture.scale`, `occlusionTexture.strength`, `alphaMode`/`alphaCutoff`, and `KHR_materials_clearcoat` (~35 LOC).
3. **Current `src/codecs.zig` has no `.hdr` (Radiance RGBE) codec:**
   - Pure-Zig Radiance `.hdr` (RGBE + old/new adaptive RLE) decoding is ~120 lines and immediately usable by **both** `z.pbr3d` skyboxes/IBL and `z.raytracer`!
4. **Shared `compute_kernel_cache` in `build.zig:4305`:**
   - `build.zig` already caches compiled SPIR-V/WGSL compute kernel modules by source path + options. Exporting one shared `raytracer_compute_kernel` spec in `build.zig` lets `zimr_raytracer_v2` AND any future 3D game share the exact same compiled ray-tracing kernels with zero duplicate build time or launcher bloat.
5. **Native threading vs. browser workers (`src/native_os.zig`, `src/jobs.zig`):**
   - Native desktop builds cleanly use `std.Thread.spawn` + `std.Thread.getCpuCount()` (already used in `tools/geno_trainer.zig:10887`, `src/motion_matching.zig:9188`), while browser builds stay single-threaded (or offload via `z.jobs` Web Workers) behind a `comptime !builtin.target.cpu.arch.isWasm()` gate.
6. **Current standalone bundle footprint:**
   - `zig-out/standalone/zimr_raytracer_v2.html` is `10.55 MiB`, of which `assets/models/bunny.obj` raw ASCII text accounts for **~3.0 MB** (~4.0 MB base64-encoded inside HTML!). Converting `bunny.obj` to compact binary `.glb` (`~900 KB` raw) or baking via `tools/bake_model.zig` immediately recovers ~2.8 MB of standalone bundle size for HDRIs and new assets.

---

## 3. How It Scales — Architecture & 8-Buffer Memory Map

### 3.1 Clean Engine Layering (Fat & Flat, Zero Monolith Coupling)

```
┌────────────────────────────────────────────────────────────────────────────┐
│  Applications / Games                                                      │
│  • examples/zimr_raytracer_v2/  (Studio showcase, 10s hero, A/B lab)       │
│  • examples/rt_game_demo/       (Playable 60 fps RT game + Photo Mode)     │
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
│                       `traceDiffuseGi`, `denoiseTemporalSvgf`, `tonemap`   │
└───────────┬───────────────────────┬──────────────────────────┬─────────────┘
            │                       │                          │
┌───────────▼──────────┐ ┌──────────▼─────────────┐ ┌──────────▼─────────────┐
│ src/bvtree.zig       │ │ src/gpu/rt_kernels.zig │ │ src/compute_host.zig   │
│ • Pure CPU geometry  │ │ • Single-source Zig    │ │ • `initGpuSized()`     │
│ • Parallel SAH build │ │   -> SPIR-V/WGSL/CPU   │ │ • `resizeField()`      │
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
| **6** | `b_accum` | `Vec` | `[0..W*H)` Progressive / current HDR sum (`.w = spp`) · `[hist_a..+W*H)` **Temporal History A** (`xyz = filtered_hdr, w = history_len`) · `[hist_b..+W*H)` **Temporal History B** (ping-pong swap, zero copy!) · `[moments..+W*H)` **Temporal 1st/2nd luminance moments + specular history** · `[wf_or_ping..)` Wavefront float scratch (aliased with `denoise_ping`!) · `[denoise_pong..+W*H)` Wavelet pong | 12.0 MiB | 72.5 MiB *(720p)* | **106.0 MiB** *(1080p studio disables temporal history planes—only `accum + wf_ping + pong` = 3 planes!)* |
| **7** | `b_display` | `u32` | `[0..W*H)` Tonemapped RGBA8 display (`DrawComputeImage`) · `[wf_u32..)` Wavefront integer state · `[gbuf_a..+W*H*4)` **4-word G-buffer A** (`oct_norm`, `depth`, `albedo|kind`, `inst_id|rough8`) · `[gbuf_b..+W*H*4)` **4-word G-buffer B** (ping-pong prev frame, zero copy!) · `[restir_a/b..+W*H*4×2)` **ReSTIR DI reservoirs** (`4 u32/px` curr + prev) | 6.5 MiB | 58.2 MiB *(720p)* | **56.0 MiB** *(1080p studio skips prev-gbuf & ReSTIR planes!)* |
| **8** | `b_stats` | `u32` | Atomic telemetry, peak stats, atomic bounds, adaptive tile convergence flags (256 words) | 1 KiB | 1 KiB | 1 KiB |
| | **TOTAL VRAM** | | **Max single binding always < 107 MiB (safe under 128 MiB floor!)** | **~32 MiB** | **~200 MiB** | **~388 MiB** |

> **Why this memory map scales so cleanly:**
> * **Mode-aware plane allocation:** 60 fps Game mode enables Temporal History + Dual G-buffer + ReSTIR Reservoirs at `720p` (peak single buffer = `72.5 MiB`). 10-second Studio mode switches those exact same slots to `1080p` high-res progressive `accum + variance + ping/pong` without needing dual temporal planes (peak single buffer = `106 MiB`—still strictly `< 128 MiB`!).
> * **Ping-pong by offset swap (zero GPU-to-GPU copies):** Swapping `hist_a ↔ hist_b`, `gbuf_a ↔ gbuf_b`, and `restir_a ↔ restir_b` costs **0 bytes of bandwidth**—just flip two `u32` offsets in `Params` each frame!
> * **Optional `f16` (RG16F/RGBA16F packed into `u32` via pure integer math or native half-float):** If we later want `1440p` Temporal SVGF + ReSTIR under 128 MiB per buffer, packing temporal history / moments into 2 `u32`s (`RGB9E5` shared exponent + `u16` history!) halves `b_accum` cleanly without breaking any shader interface.

---

## 4. Deep Technical Breakdown by Stage

### Stage 1 — Scalable Engine Foundation & Game Scene API (`src/compute_host.zig`, `src/raytracer.zig`, `src/bvtree.zig`)
*Objective: Unlock dynamic VRAM/resolution scaling and give games a clean, zero-allocation-per-frame scene API.*

1. **Dynamic Buffer Sizing in `src/compute_host.zig`:**
   - Add `initGpuSized(gpa, dev, queue, kernels, field_byte_sizes)` and `resizeField(field, new_byte_size)` to `Compute(M)`.
   - Re-creates only the resized buffer and rebuilds the bind group cleanly; asserts `new_byte_size <= wgpu.computeCapabilities().max_storage_buffer_range` (with 128 MiB fallback on WebGPU).
   - Keeps CPU twin tests running on compact compile-time `Buffers` unchanged.
2. **Centralized `GpuArenaLayout` in `src/gpu/rt_kernels.zig` & `src/raytracer.zig`:**
   - Single pure struct computing exact element offsets for `b_prim_meta`, `b_instances`, `b_materials`, `b_accum`, `b_display` from a `RenderBudget` (`.mobile_rt`, `.game_60fps`, `.studio_10s`, `.custom`).
3. **Game-Ready `RtWorld` (`src/raytracer.zig`):**
   - Flat handle pools (`MeshHandle`, `MaterialHandle`, `EntityHandle`, `LightHandle`):
     - `addMesh(tris) -> MeshHandle`: builds `QBVH8` + `BVH2` BLAS once.
     - `addMaterial(mat) / packTexture(rgba, w, h) -> MaterialHandle`: incremental shelf-packer in the 2D atlas.
     - `spawnEntity(mesh, transform, mat_override) -> EntityHandle`: creates TLAS instance + stores `prev_transform` automatically!
     - `setEntityTransform(h, mat)`: updates current transform & marks dirty (zero heap allocations!).
     - `addPointLight / addSpotLight / addRectLight` + automatic extraction of emissive mesh triangles into the `LightTable`.
     - `setEnvironmentHdr(rgbe_bytes)`: decodes `.hdr` + builds 2D marginal/conditional alias table.
     - `syncGpu(renderer)`: uploads ONLY dirty instances/lights/materials and dispatches GPU bottom-up TLAS refit (or incremental rebuild when entities spawn/despawn).
   - **Shared Gameplay Queries (`world.raycast`, `world.occluded`, `world.sphereOverlap`):** executes directly against the exact same `BVTree` TLAS+BLAS on CPU for bullets, AI sightlines, camera collision, and mouse picking!
4. **Compact Asset Cleanup:**
   - Bake `bunny.obj` (`3.0 MB` ASCII) into compact binary `bunny_rt.glb` (~`900 KB`) in `assets/assets.zon` so standalone HTML drops by `~2.8 MB` before adding `.hdr` studio probes.

---

### Stage 2 — Photorealism & Material Fidelity (The 10-Second Hero Core)
*Objective: Make `DamagedHelmet`, `AnisotropyBarnLamp`, `Stanford Bunny`, `DragonAttenuation`, and architectural/foliage scenes look indistinguishable from an offline production renderer.*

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
6. **AgX Filmic Tonemapper (`tonemapDisplay`):**
   - Offer selectable **AgX** (Troy Sobotka's modern filmic curve—preserves saturated highlights like fiery amber dragon, neon lights, and warm filaments without hue-shifting yellow/cyan!) alongside **ACES** in `tonemapDisplay`.

---

### Stage 3 — 60 fps Temporal Stability (Temporal SVGF + Motion Vectors + Split Denoising)
*Objective: Make moving the camera and animating game objects at 60 fps look clean, stable, and razor-sharp—not noisy 1-spp static.*

1. **4-Word Dual Ping-Pong G-Buffer (`b_display`):**
   - Upgrade G-buffer from `3` to `4` `u32` words/pixel:
     - `w0`: `oct_normal` (post-normal-map world shading normal!)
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
   - **Neighborhood variance clamping (Salvi/Karis):** clamp reprojected history against a 3×3 same-surface mean ± $\gamma \sigma$ AABB so lighting changes (flickering fire, moving shadows, toggled flashlight!) respond within 2–3 frames with **zero dark smearing or ghosting**.
   - Blend exponentially: `history_len = min(prev_len + 1, 24)`, `alpha = max(1.0 / history_len, 0.05)`. Update temporal 1st/2nd luminance moments (`m1, m2`) so `variance = max(m2 - m1^2, 0)` drives À-Trous edge-stopping directly!
3. **Diffuse / Specular Split Denoising & Spatiotemporal Blue Noise (STBN):**
   - Separate demodulated **diffuse GI** (long temporal history up to 24 frames, 3-pass À-Trous `1, 2, 4`) from **glossy/mirror specular** (short roughness-adaptive history `alpha = lerp(0.25, 0.06, roughness)`, virtual-reflection-point reprojection for flat mirrors, tight `step = 1` filter) so reflections stay crisp while orbiting!
   - Replace pure white/R2 per-frame jitter in 60 fps mode with a **64×64×8 Spatiotemporal Blue Noise (STBN)** mask (generated deterministically at comptime/init via Void-and-Cluster or Cranley-Patterson R2-scrambled Owen-Sobol) so 1-spp noise sits purely in high spatial/temporal frequencies that SVGF erases completely.
4. **Adaptive Half-Res / Checkerboard GI Toggle (Mobile & Low-End 60 fps Boost):**
   - Optional `half_res_gi` mode traces primary G-buffer at full resolution (razor-sharp edges & textures!) and traces indirect bounce + shadow at half resolution with bilateral G-buffer upsampling in `wfDenoisePrefilter`—doubling or quadrupling interactive fps on phones and integrated GPUs!

---

### Stage 4 — 60 fps Many-Light Illumination (ReSTIR DI)
*Objective: Let a real 60 fps game have 50–1,000+ dynamic lights (torches, windows, headlights, explosions, emissive panels) with clean soft shadows at 1–2 shadow rays per pixel.*

1. **Compact 16-Byte Reservoir (`4 × u32` per pixel in `b_display`):**
   - `r0`: `light_id` (index into unified `LightTable`, or `0xFFFF_FFFF` for invalid/HDRI)
   - `r1`: `w_sum_f32_ordered` (or quantized `u32` weight / `W_Y` stored in `b_accum` scratch—staying **100% free of `f32↔u32` bitcasts** by storing reservoir float weights `(W_Y, target_pdf, pos_u, pos_v)` in `b_accum` and integer `(light_id, M, seed, flags)` in `b_display`!!)
   - *Look how cleanly that obeys our zero-bitcast rule!*
2. **Three Tiny, Loop-Free Wavefront Stages (Lazy-Compiled Only When Multi-Light ReSTIR Is Enabled!):**
   - **`wfRestirInitial` (~28 KB WGSL):** For each primary hit, draw `M_init = 8..16` candidate lights from `LightTable` CDF, evaluate unshadowed `target_pdf = luminance(BSDF * L_e * G)`, run weighted reservoir sampling (`RIS`), then dispatch **1 visibility shadow ray** (`wfShadowQbvh8`) to zero out occluded winners before spatial reuse!
   - **`wfRestirTemporal` (~24 KB WGSL):** Reproject via motion vector to previous frame's reservoir, check G-buffer consistency, cap `prev.M <= 20`, combine reservoirs (`RIS`).
   - **`wfRestirSpatial` (~30 KB WGSL):** Sample `K = 4` blue-noise disk neighbors within radius `16 px`, accept same-surface G-buffer neighbors, combine with **unbiased pairwise MIS weights (Talbot / Bitterli 2020)** so light boundaries never darken or leak across walls!
   - Final shaded direct lighting feeds straight into `wfAccumulate` + Temporal SVGF, while secondary GI bounces continue through `wfShadeBounce`!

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

1. **Playable 60 fps Ray-Traced Game Testbed (`examples/rt_game_demo/`):**
   - Built **100% on `z.bvtree` + `raytracer.RtWorld` + `raytracer.RtRenderer`** (proving the public engine API is clean, ergonomic, and fast!):
   - Small atmospheric arena/courtyard built from instanced glTF props + animated moving orbs/turrets + player-aimed **dynamic spotlight flashlight** + 24 flickering **dynamic point/emissive torches** (ReSTIR DI showcase!) + physics/gameplay **CPU `BVTree` raycasting** (click to shoot glowing projectiles that illuminate walls as they fly and bounce off real geometry!) + **1-key Photo Mode (`F2`)** that freezes time and converges a **10-second studio hero still** of the exact gameplay moment!
2. **Optional Hybrid Raster G-Buffer Bridge (for existing `pbr3d` games):**
   - Document & expose the clean seam (`RtRenderer.setExternalGbuffer` / `traceDirectFromGbuffer`) so any `zimr` raster game using `pbr3d` can opt into ray-traced soft shadows, reflections, or GI without rewriting its draw loop.
3. **Tutorial §§11–14 (`src/notes/tutorials/raytracer-v2-tutorial.html`):**
   - Add four clear, self-contained, war-story-free educational chapters with live `doc_folds`:
     - §11: HDR Image-Based Lighting (`.hdr` RGBE + 2D Alias/CDF + MIS) & Tangent-Space Normal Maps
     - §12: 60 fps Temporal SVGF, Motion Vectors & Split Diffuse/Specular Denoising
     - §13: Many-Light Real-Time Ray Tracing with ReSTIR DI
     - §14: Building a Real-Time Ray-Traced Game with `RtWorld` & 10-Second Adaptive Photo Mode

---

## 5. Open Design Decisions (Brainstormed Alternatives & Recommendations)

Below are the **6 key architectural decisions** we should lock down one at a time before writing any code.

### D1 — 60 fps Real-Time Rendering Strategy — **DECIDED: (c)** *(Simon, Dec 23)*
* **(a) Full Path-Traced Wavefront + Temporal SVGF + ReSTIR DI (with optional half-res bounce GI)**
  * *Pros:* One unified rendering pipeline for 60 fps AND 10 s studio (zero visual pop when switching to Photo Mode); zero rasterizer/raytracer shading mismatch; true reflections, glass refraction, normal maps, and multi-bounce GI everywhere; works cleanly inside our 8-buffer Wavefront compute architecture on WebGPU & Vulkan.
  * *Cons:* Primary ray tracing costs ~1–2 ms more than hardware rasterization on very high triangle counts (1M+ tris) on low-end GPUs.
* **(b) Hybrid Only (Hardware Raster G-Buffer via `pbr3d` MRT → Compute RT Shadows/Reflections/GI)**
  * *Pros:* Ultra-fast primary visibility even at 5M tris on mobile/low-end GPUs; direct reuse of `pbr3d` raster materials.
  * *Cons:* Two separate shading/material systems to keep in sync (raster `pbr3d` vs. compute `rt_kernels`); refractive glass, camera DoF, and 10 s unbiased path tracing still need full primary ray tracing anyway; complicates WebGPU texture binding budgets.
* **(c) Full Path-Traced Primary + Clean Optional `ExternalGbuffer` Seam for Hybrid Games *(CHOSEN)***
  * *Pros:* Gets all benefits of (a) immediately, AND designs the 4-word G-buffer format (`oct_normal`, `ordered_depth`, `albedo_rgb8|kind`, `entity_id|roughness8|flags`) cleanly so any `pbr3d` rasterizer pass can populate `gbuf_curr` directly via `RtRenderer.traceFromExternalGbuffer(...)` if a mega-mesh game wants raster primary visibility.
  * *Cons:* Slightly more careful G-buffer contract upfront (very small cost: ~20 LOC of clean struct design).

### D2 — Dynamic Scaling in `zimr`'s `Compute(M)` (`src/compute_host.zig`)
* **(a) Add `initGpuSized` + `resizeField` to `src/compute_host.zig` + `GpuArenaLayout` *(Recommended)***
  * *Pros:* Exploits the fact that `kompute` ALREADY emits unsized `OpTypeRuntimeArray` in SPIR-V/WGSL; lets one compiled shader scale from 30 MiB on phones to 380 MiB (1.5M+ tris, 1080p) on desktop AND dynamically resize framebuffers without wasting VRAM; upgrades `zimr` for every compute app.
  * *Cons:* Touches `src/compute_host.zig` (~50 LOC) and needs host + headless Vulkan tests verifying bind-group rebuild on resize.
* **(b) Keep Fixed Compile-Time `Buffers` Capacities (Expand Desktop Constants)**
  * *Pros:* Zero changes to `src/compute_host.zig`.
  * *Cons:* Wastes 200+ MiB on small scenes; cannot resize resolution smoothly between 720p 60 fps and 1080p 10 s still; hits 128 MiB per-buffer ceiling quickly when Temporal SVGF + ReSTIR + 1080p coexist.

### D3 — 60 fps Many-Light Direct Illumination
* **(a) ReSTIR DI (Initial + Temporal + Spatial Reuse, 16 B/px, lazy-compiled) + Unified `LightTable` *(Recommended)***
  * *Pros:* Industry-standard breakthrough for real-time games—cleanly renders 50–1,000+ moving lights & glowing meshes at 1 shadow ray/px; fits inside our 8 storage buffers with zero bitcasts; lazy-compiled so simple scenes pay 0 ms compile overhead; teaches one of the most famous modern graphics papers cleanly in the tutorial!
  * *Cons:* Adds 3 new compute stages (`wfRestirInitial`, `wfRestirTemporal`, `wfRestirSpatial`, ~80 KB total WGSL) and requires careful unbiased MIS weights to avoid dark bias seams.
* **(b) Power-Weighted Light CDF NEE Only (No ReSTIR)**
  * *Pros:* Simpler (~100 LOC less shader code); still great for 10 s offline renders and scenes with 1–5 lights.
  * *Cons:* Struggles badly at 60 fps (1 spp) in real game levels with 20+ localized torches/lamps/windows, where Temporal SVGF alone blurs out small light pools.

### D4 — Code Organization of `src/gpu/rt_kernels.zig`
* **(a) Keep One Fat-and-Flat `src/gpu/rt_kernels.zig` with Clear Section Banners (~7–8k LOC total) *(Recommended if following `robot.zig`/`zimrnum.zig` style)***
  * *Pros:* Matches `zimr`'s fat-and-flat philosophy (`robot.zig` is 20k LOC, `codecs.zig` is 22k LOC); zero cross-file import plumbing for `kompute` / `doc_folds` / `build.zig`; every `g.bind(...)` alias stays in one module scope.
  * *Cons:* Large single file as Temporal SVGF + ReSTIR DI + HDRI + Normal Maps land.
* **(b) Split Internal Helpers into Flat Siblings (`src/gpu/rt_math.zig`, `src/gpu/rt_restir.zig`, `src/gpu/rt_svgf.zig`) Imported by Root `src/gpu/rt_kernels.zig`**
  * *Pros:* Keeps each subsystem ~1,500–2,000 lines and easy to navigate; `build.zig` still compiles one root module `src/gpu/rt_kernels.zig`.
  * *Cons:* `kompute`'s `b_*` buffer bindings live at the root module scope, so helpers either pass buffer refs or stay at root.

### D5 — Playable Game Proof (`examples/rt_game_demo/`) vs. Inside `zimr_raytracer_v2`
* **(a) Build a Dedicated Small Playable 60 fps Game (`examples/rt_game_demo/`) Using `RtWorld` + `RtRenderer`, Keeping `zimr_raytracer_v2` as the Studio/Embree Lab *(Recommended)***
  * *Pros:* Brutally honest proof that our engine pieces (`RtWorld`, `RtRenderer`, `BVTree` gameplay raycasts, dynamic lights, moving entities, 10 s Photo Mode) truly work in a real game with zero hidden coupling to the studio UI!
  * *Cons:* Adds one more lightweight example entry in `build.zig` & `manifest.json` (zero extra shader compilation thanks to `compute_kernel_cache`!).
* **(b) Add an "Interactive Game Mode" Scene Inside `examples/zimr_raytracer_v2/` Only**
  * *Pros:* Everything in one HTML file/app.
  * *Cons:* Doesn't force the public `src/raytracer.zig` engine boundary to be genuinely self-contained for external game code.

### D6 — Stage Execution Order
* **(a) Foundation → Photorealism (10s Studio) → 60 fps Temporal SVGF → 60 fps ReSTIR DI → Parallel/Open-Merge Scale → Playable Game Proof *(Recommended)***
  * *Pros:* Builds the ground-truth unbiased 10-second reference renderer *first* (HDRI + Normal Maps + Alpha Cutout + Emissive Lights + AgX), giving us an exact ground-truth visual & PSNR oracle to verify Temporal SVGF and ReSTIR DI against! Every stage immediately makes existing scenes (`Helmet`, `BarnLamp`, `Bunny`, `Dragon`) visibly better.
* **(b) Foundation → 60 fps Temporal SVGF + ReSTIR DI First → 10s Photorealism Second**
  * *Pros:* Delivers smooth 60 fps camera orbiting earliest.
  * *Cons:* Harder to validate ReSTIR DI before unified emissive/analytical lights and HDRI exist; would have to retrofit normal maps and alpha cutout into the temporal G-buffer afterward.

---

## 6. Verification & Quality Gates (Every Stage)

Every stage ships only after passing **all** of:
1. **Unit tests (`zbuild test-bvtree test-raytracer-v2 test-codecs`):** exact numerical/energy-conservation tests (HDRI 2D CDF white-furnace, normal-map tangent orthogonality, alpha-cutout hit rejection, ReSTIR DI unbiasedness vs. brute-force NEE, Temporal SVGF motion-vector reprojection accuracy, parallel vs. serial BVH determinism).
2. **Visual & Quantitative Reference Checks (Headless Vulkan + `view_file`):** inspect captured PNGs of both **60 fps (`1 spp` + Temporal SVGF + ReSTIR)** and **10-second studio stills** across `DamagedHelmet`, `AnisotropyBarnLamp`, `Stanford Bunny`, `DragonAttenuation`, a foliage/alpha-mask scene, and the multi-light game arena—zero Vulkan validation errors, `Ovfl:0 NaN:0`.
3. **WebGPU & Mobile Verification:** Chrome Dawn validates 100% of emitted WGSL kernels (`Stg <= 8`, `0 /*?`, `0` errors); mobile portrait standalone HTML loads fast with `0` console errors.
4. **Repo Hygiene:** `zbuild --complete doc-folds doc-pages doc-sync doc-gate lint-check asset-corpus` all green (`0 drifted`, `0` lint findings).

---

## 7. Journal
*(Stage execution entries will be appended here once all decisions are finalized and Simon gives explicit go-ahead.)*
