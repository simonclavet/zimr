# `zimr_raytracer_v2` — Pure-Zig Embree Port Plan

**Status:** FINAL (Dec 20 — all decisions D1–D8 confirmed by Simon; awaiting explicit go-ahead to begin P0 implementation).  
**Date:** 2026-12-20  
**Reference studied:** Embree **4.5.0** (`https://github.com/RenderKit/embree`), `zimr` at HEAD `d52455b`.

### Guiding Principles (from Simon, Dec 20)
- **Zero external dependencies:** 100% pure Zig + `zimr` — no C/C++ libraries, no external crates/packages, no runtime fetches. Everything (builders, math, compute shaders, loaders, PNG export, tests, tutorial) lives in the repo.
- **Fat and flat, data-oriented, zero OOP:** a few large files full of clear, direct free/static functions operating on plain data structs and flat slices/arrays (no class hierarchies, no vtables, no clever indirection layers). Easy to read top-to-bottom and easy to reason about cache lines.
- **Fuzzy example ↔ engine frontier by design (D8 = a):** start with everything self-contained in `examples/zimr_raytracer_v2/` so iteration is fast and clean; later promote proven reusable parts (`bvh.zig`, `DrawComputeImage`, `kompute` atomics/helpers) cleanly into `src/`.
- **Improve `zimr` along the way:** treat real friction found while building `zimr_raytracer_v2` as opportunities to strengthen `zimr`'s compute, shader, and tooling layers — not something to awkwardly work around forever.
- **Both WebGPU and native Vulkan must work — with Web vs. Native capacity scaling (D7 = c):**
  - **WebGPU (browser/phone):** lightweight GPU memory budget (~35–40 MB) running beautiful, interactive small scenes right in the browser.
  - **Native executable (Windows/Linux):** same visual & algorithmic quality with larger `comptime` buffer capacities (1M+ tris, 1080p+) for big scenes, plus clean `comptime`-gated native Vulkan fast paths (subgroups, push constants) where measured worthwhile.
- **Educational AND production-grade (RTiOW → Embree bridge):** assume the reader has only built a basic "Ray Tracing in One Weekend" sphere tracer; explain every modern ray-tracing idea (BVH, SAH, watertightness, quantization, Morton codes, spatial splits, TLAS/BLAS) from first principles with intuition and diagrams — while shipping real, professional-grade algorithms and speed.
- **Three render envelopes from one unified megakernel (D5 = a):**
  1. **Realtime 60 fps** (small animated game scenes, ≤ 16.6 ms/frame).
  2. **Offline Video (~1 s/frame)** (complex scenes, high bounces, tile-chunked dispatches without GPU TDR).
  3. **Hero Still Image (~1 minute)** (complex scenes accumulating 512–4096+ spp with live progress/ETA and direct pure-Zig PNG export via `zimr`'s `codecs.zig`).
- **Idiomatic, beautiful Zig:** leverage Zig's best features (`comptime` specialization, explicit value types, `bitpack` / comptime-verified packed layouts, `inline for` axis/lane unrolling, zero hidden allocations, named booleans, verbose self-documenting identifiers) without cleverness or `anytype` soup.
- **Living HTML tutorial built alongside the code:** write `src/notes/tutorials/raytracer-v2-tutorial.html` as we implement each stage, embedding every shipped declaration via `doc_folds` (`data-src` / `data-decl`), checked by `doc-sync`, and styled/highlighted at build time by `docfmt` (`zbuild doc-pages`) — inspired by `robots.html` and `robot-mocap-tutorial.html`.

---

## 1. Goal & Non-Goals

### Goal
Port the core quality and performance techniques of **Embree 4.5.0** into a new `zimr` example at `examples/zimr_raytracer_v2/`, using:
- **A few large, flat, self-contained pure-Zig files** matching `zimr`'s style (`examples/fluid_sort/` and `src/`).
- **Compute shaders written in Zig** via `kompute` (`src/kompute.zig` → SPIR-V → `spv2wgsl` WGSL / native Vulkan SPIR-V, plus CPU twin from the same source).
- **Zero-copy GPU display** via `zimr.shader.StorageBuf` in a fullscreen fragment shader (no CPU readback).
- **First-class WebGPU + native Vulkan support** (and runnable headless on Linux lavapipe under Vulkan validation), with clean two-branch specialization only where WebGPU lacks or struggles with a critical GPU feature.
- **A complete companion course (`src/notes/tutorials/raytracer-v2-tutorial.html`)** that bridges from RTiOW intuition to production Embree-class GPU ray tracing, embeds the real source via `doc_folds`, and publishes as a standalone styled page via `zbuild doc-pages`.

"Embree quality and performance" specifically means bringing over the algorithms that actually define Embree's advantage — not just writing another naive BVH2:
1. **True end-to-end watertightness (D3 = a):** runtime A/B toggle across fast **Möller-Trumbore**, watertight **Modified Plücker** (with `stable_triangle_normal` + `ulp·|UVW|` rule, default), and watertight **Woop shear**, paired with fast vs. `ROBUST` `(1 ± 3·ulp)` non-FMA slab tests, `comptime`-specialized for zero inner-loop overhead.
2. **All three Embree build qualities + refit:** `LOW` (10-bit Morton LBVH + radix sort + SAH tree rotations), `MEDIUM` (adaptive 32-bin SAH), `HIGH` (16-bin spatial-split SAH with duplication budget + Morton presplit fallback), and `REFIT` (dynamic bounds update).
3. **Cache-compact wide quantized nodes (`QBVH8` / CWBVH-style, D2 = d):** `BVH2` baseline + `QBVH8` with conservative quantization rounding (`(1 + 2·ulp)` + `ilower-1` / `iupper+1`), `layoutLargeNodes(0.5% · N)` hot-root ordering, and descending-primitive-count child ordering for faster shadow rays.
4. **Triangles + two-level TLAS/BLAS instancing (D4 = a):** single-geometry fast path into BLAS, plus two-level TLAS/BLAS with open-merge SAH so repeated meshes share one BLAS and moving objects refit/rebuild cheaply.
5. **Evidence-based A/B toggles** built in: Möller vs. Plücker vs. Woop (D3 = a), **`BVH2` vs. `QBVH8` (D2 = d)**, `LOW` / `MEDIUM` / `HIGH` quality, BVH heatmap & live statistics.

### Non-Goals (for v1)
- No C/C++/ISPC/TBB/SYCL/Level-Zero code or external dependencies.
- No Catmull-Clark subdivision surfaces, hair/curve primitives, motion blur (`MB`/`MB4D`), OBB nodes, or Intel RTHW (`rthwif`) backend (can be considered in future arcs).
- No CPU SIMD packet/stream intersectors (`rtcIntersect4/8/16`) — SIMT GPU threads replace CPU SIMD packets.
- No denoising / ReSTIR / full spectral BSDF library (keep shading clean and focused so ray-tracing quality & speed are easy to measure).
- Targeted `src/` improvements **are** in scope when they remove real engine bottlenecks for ray tracing and benefit other `zimr` compute apps (catalogued in §9).

---

## 2. Study Findings — How `zimr` Works

Verified directly against this repository:

### 2.1 Existing Raytracers in `zimr`
| Example | Path | What it does |
|---|---|---|
| `raytracer` | `examples/raytracer/raytracer.zig` | Single-file CPU RTiOW sphere tracer (ECS, ~8 spheres, no BVH, `CpuFramebuffer` upload). |
| `rt_shader` | `examples/rt_shader/rt_shader.zig` | Fullscreen fragment shader (`rt_fs.zig`), 8 spheres in UBO, no BVH. |
| `rt_sidebyside` | `examples/rt_sidebyside/rt_sidebyside.zig` | Runs `rt_fs.zig` on CPU, WebGPU FS, and `comptime` corner. |
| `rt_workers` | `examples/rt_workers/rt_workers.zig` | Tiled CPU path tracer across `z.jobs` worker pool (`OrbitCamera`, progressive refinement). |

None of them have a triangle BVH, spatial acceleration, instancing, watertight intersection, or a compute-shader ray tracer. (`src/bvh_synth.zig` is BioVision Hierarchy mocap, unrelated to Bounding Volume Hierarchies.)

### 2.2 `zimr` Compute Pipeline (`src/kompute.zig`, `src/compute_host.zig`)
- **One Zig source, three targets:** `kompute` compiles each kernel module to:
  1. SPIR-V → `spv2wgsl` → WGSL for WebGPU.
  2. SPIR-V (legalized by `spv_vulkan.legalize`) for native Vulkan.
  3. Plain CPU loop twin (`g.B.<field>`) for unit tests and runtime `.cpu`/`.gpu` toggle.
- **Hard constraint — 8 storage buffers max (`src/compute_host.zig:219, 1318, 1357`):**
  - `max_portable_storage_buffers: u32 = 8`.
  - On WebGPU, `usedFields(k.wgsl)` counts bindings per kernel.
  - **On native Vulkan (`kernels_are_spirv == true`), `used` is `@splat(true)`** — every kernel binds every field of `Buffers`. Therefore **`Buffers` must have ≤ 8 fields total** (pack related arrays into shared `u32`/`Vec4` buffers, matching `examples/fluid_sort/sort_kernels.zig:71-84`).
- **Per-field module-level aliases (`src/notes/tutorials/gpu-compute-tutorial.md:20-43`):**
  - Declare `pub const g = k.Globals(@This());` and `const b_nodes = g.bind(.nodes);` at module scope. Never access buffers through a `ctx` struct field (triggers spv2wgsl let-copy assignment error on naga/Tint).
- **Struct & uniform rules (`examples/fluid_sort/sort_kernels.zig:50-55, 87-116`):**
  - `Buffers` is a **plain struct** (not `extern`), because Zig bans `@Vector` fields in `extern` structs on CPU targets.
  - `Params` is an **`extern struct`** with scalar fields only and `@sizeOf(Params) % 16 == 0` (checked at comptime by `Compute(M)`).
- **Atomics (`src/kompute.zig:51-143`):**
  - Currently supports `atomicAdd`, `atomicLoad`, `atomicStore` on `[N]u32` storage buffers only.
  - **Missing today:** `atomicMin`, `atomicMax`, `atomicExchange`, `atomicCompareExchangeWeak`. (Not needed for D1=(a) CPU builds, but worth adding as a clean `zimr` upgrade for future GPU refit/LBVH and other compute demos.)
- **Subgroups (`src/kompute.zig:145-164`):**
  - Native Vulkan only (`spv2wgsl` does not translate WebGPU subgroup extensions). Portable WebGPU kernels cannot rely on `subgroup*` unless split into a two-branch critical path (native subgroup vs. portable fallback).
- **Workgroup shared memory & barriers (`src/kompute.zig:456-605`, `src/notes/claude.md:3411-3424`):**
  - `k.shared` and `k.barrier()` work, but barriers **must** sit in uniform control flow (no early return before a barrier, no branches inside `inline for` before a barrier — deep nested `if`s broke Adreno/phone drivers).
  - Pure ray tracing without workgroup barriers avoids this entire hazard class.
- **Large dispatches (`src/compute_host.zig:432-438, 1989`, `src/kompute.zig:540-566`):**
  - Setting `.large_dispatch = true` in `k.Config` splits >65,535 workgroups into 2D rows automatically. (1920×1080 at workgroup 64 is 32,400 workgroups — fits in 1D; `large_dispatch` covers 4K+.)
- **Storage binding size:** Lavapipe reports 128 MB max storage binding size (`storage bindings up to 128 MB`); stock WebGPU default is also 128 MB (`maxStorageBufferBindingSize`).
- **Partial uploads:** `pipe.uploadAt(.field, offset, slice)` (`src/compute_host.zig:1675`) supports updating sub-ranges without re-uploading whole buffers (great for dynamic TLAS/refit updates).
- **Zero-copy display (`src/shader_interface.zig:435-465`, `src/draw3d.zig:7598-7650`, `src/compute_host.zig:1230-1235`):**
  - Compute field buffers are created with `.storage = true, .copy_src = true, .copy_dst = true`.
  - `pipe.fieldBuffer(.display)` returns the raw `wgpu.BufferHandle`.
  - A fullscreen fragment shader declaring `display: z.shader.StorageBuf(u32, .read)` (or `Vec4`) reads it directly with **zero CPU readback** and works identically on WebGPU and native Vulkan.
- **Build & gallery wiring (`build.zig:9077-9089, 9401`, `src/web/manifest.json`):**
  - Add an entry in `wgpu_apps` in `build.zig` with `.compute_kernels = &.{.{ .basename = "rt_kernels", .entries = &.{...} }}` (plus shader pair for `display_fs`).
  - `build.zig:6071` already shares a single `kompute_mod` across compute examples, so adding another compute example works in the launcher.
  - Register in `src/web/manifest.json` (`checkGalleryCatalog` verifies it) and run `zig build editor-configs` if needed.
- **Zig SPIR-V → `spv2wgsl` quirks (`src/notes/zig-spirv-quirks.md`):**
  - Nested `break` inside `if` inside loops emits a state-machine merge ladder; `spv2wgsl` handles it, but flat loops with a single exit condition produce much cleaner/faster WGSL.
  - `OpFUnord*` is aliased to `OpFOrd*` — guard against NaN ray inputs/zero-length directions explicitly rather than relying on NaN comparison semantics.
  - Always validate emitted WGSL with `naga` (no built-in gate type-checks WGSL).
- **Existing mesh loaders:** `src/draw3d.zig:6640, 6718` has `loadGltf(glb)` and `loadObj(bytes)`.
- **House style (`src/notes/claude.md:1-15, 633-635, 938-941`):**
  - Verbose names, named booleans for non-trivial `if`s, `out_` prefix on out-parameters.
  - Numeric casts via `zm._f32`, `zm._u32`, `zm.trunci`, etc. (`as-cast` lint rule enforced).
  - Avoid `anytype` unless genuinely generic (and pin accepted types with a comptime test if used).
  - Run `zbuild lint-fix` + `zbuild lint-check` after edits; no module-level mutable state outside `kompute`'s `g`.

---

## 3. Study Findings — How Embree 4.5.0 Works

Verified from cloned Embree 4.5.0 (`scratch/embree/`):

### 3.1 Node Layouts (`kernels/bvh/`)
| Embree Node | File | Size (64-bit) | Representation |
|---|---|---|---|
| `AABBNode_t<4>` | `bvh_node_aabb.h` | 128 B | 4 × 8B child refs + SoA 6 × 4 floats |
| `AABBNode_t<8>` | `bvh_node_aabb.h` | 256 B | 8 × 8B child refs + SoA 6 × 8 floats |
| `QuantizedNode_t<4>` | `bvh_node_qaabb.h` | 80 B | 4 × 8B refs + 24 × `u8` + `start`/`scale` (24 B) |
| `QuantizedNode_t<8>` | `bvh_node_qaabb.h` | 136 B | 8 × 8B refs + 48 × `u8` + `start`/`scale` (24 B) |

- **GPU equivalent of `QuantizedNode_t<8>` (CWBVH-inspired, 80–96 B!):** Using 32-bit child/primitive base indices instead of 64-bit pointers shrinks `QBVH8` to **96 bytes** (`6 × vec4<u32>`, exact Embree `start`/`scale` floats) or **80 bytes** (`5 × vec4<u32>`, power-of-2 exponents `ex, ey, ez` like Ylitie 2017):
  - **96 B exact-scale layout (`QBVH8`):**
    - Words 0–2 (`vec3<f32>`): `origin` (parent `lower`)
    - Words 3–5 (`vec3<f32>`): `scale` (`decode_scale = max((1+2·ulp)·(hi-lo)/255, 2·FLT_MIN)`)
    - Word 6: `child_base_idx` (`u32`) — base offset of contiguous internal child nodes (1 index covers all ≤8 internal children!)
    - Word 7: `tri_base_idx` (`u32`) — base offset of contiguous leaf primitives
    - Words 8–9: `meta[8]` (8 × `u8`: empty, internal child offset, or leaf count/offset)
    - Words 10–21 (`12 × u32` = `48 × u8`): `qlox[8], qhix[8], qloy[8], qhiy[8], qloz[8], qhiz[8]`
    - Word 22: flags / TLAS-vs-BLAS tag
    - Word 23: pad (keeps 96 B = 6 × 16 B cache-line-friendly stride)
  - **Conservative quantization (Embree `bvh_node_qaabb.h`):**
    - `diff = (1 + 2·ulp) · (maxF - minF)`, `decode_scale = max(diff / 255, 2·FLT_MIN)`.
    - After rounding `ilower = floor((lo - start)/scale)`, `iupper = ceil((hi - start)/scale)`, verify decoded value is **not tighter** than the true float bound; adjust `ilower - 1` / `iupper + 1` if needed.
    - Empty/invalid lanes: `lower = 255, upper = 0` (guaranteed miss).
- **Depth limits (`bvh.h`):** `maxBuildDepth = 32`, `maxBuildDepthLeaf = 40`, `maxDepth = 80` (for two-level TLAS+BLAS).

### 3.2 Builders (`kernels/builders/`, `kernels/bvh/`)
1. **Adaptive Binned SAH (`bvh_builder_sah.h`, `heuristic_binning_array_aligned.h`):**
   - `NUM_OBJECT_BINS = 32`, adaptive down to `min(32, floor(4 + 0.05·N))` for small nodes.
   - Bin projection scale: `0.99 · num_bins / diag` (`0` if `diag ≤ 1e-34`).
   - Cost: `travCost = 1.0`, `intCost = 1.0`; `leafSAH = intCost · halfArea(geomBounds) · ceil(size / sahBlockSize)`; `splitSAH = travCost · halfArea(geomBounds) + intCost · split.splitSAH()`.
   - N-ary expansion: start from 1 build record covering the whole node; repeatedly split the child with largest `halfArea(geomBounds)` until `child_count == N` (or no split beats leaf cost).
   - **Sort children descending by primitive count** for faster any-hit / shadow ray termination.
   - **Post-build `layoutLargeNodes(floor(N · 0.005))`:** pack the hottest ~0.5% of upper nodes contiguously at the front of the node buffer for cache hit rate.
   - **Deterministic ordering:** tie-break / sort leaf primitives so identical inputs produce identical BVHs across threads.

2. **Spatial Split SAH (`bvh_builder_sah_spatial.cpp`, `heuristic_spatial_array.h`, `primrefgen_presplit.h`):**
   - Enabled for `HIGH` quality.
   - `NUM_SPATIAL_BINS = 16`.
   - Gate conditions: object-split overlap area meets `SPATIAL_ASPLIT_AREA_THRESHOLD = 5e-6` and `SPATIAL_ASPLIT_OVERLAP_THRESHOLD = 0.1` (fraction of root/node surface area), AND `spatialSAH < 0.99 · objectSAH`.
   - Duplication budget: `max_spatial_split_replications = 1.2` (`kernels/common/state.cpp:87`) — at most +20% extra primitive references globally, tracked per node via `ext_range_size`.
   - **Presplit fallback (`primrefgen_presplit.h`):** 1024³ Morton grid, `MAX_PRESPLITS_PER_PRIMITIVE = 32`, `PRIORITY_SPLIT_POS_WEIGHT = 1.5`.

3. **Morton / LBVH (`bvh_builder_morton.h`, `bvh_builder_morton.cpp`, `bvh_rotate.cpp`):**
   - 30-bit Morton codes: 10 bits/axis (`1024³` grid), `scale = (1024 · 0.99) / diag` (`diag > 1e-19`).
   - 4-pass 8-bit LSB radix sort (`common/algorithms/parallel_sort.h`).
   - Top-down recursive split at highest differing bit (`@clz(code_start ^ code_end)` + binary search).
   - On identical Morton codes (`bitpos == 32`): call `recreateMortonCodes()` on local centroid bounds before falling back to midpoint split.
   - **SAH tree rotation (`bvh_rotate.cpp`):** bottom-up swaps of child `c1` with grandchild `c2c` whenever it reduces summed `halfArea`, respecting `maxBuildDepth`.

4. **Two-Level TLAS/BLAS + Open-Merge (`bvh_builder_twolevel.h/.cpp`, `heuristic_openmerge_array.h`):**
   - Build per-mesh BLAS independently (`isSmallGeometry`: ≤ 4 prims).
   - Single-geometry fast path (no TLAS overhead).
   - Multi-geometry/instanced scenes: open large BLAS upper nodes into TLAS `BuildRef`s (or store instance inverse transform for instanced BLAS reuse).

5. **Dynamic Refit (`bvh_refit.h/.cpp`):**
   - If topology unchanged, propagate bounds bottom-up (no re-sort/re-bin).
   - Above 4,096 prims, slice subtrees at fixed depth (4 for BVH4 / 3 for BVH8) to parallelize.

### 3.3 Triangle Intersection (`kernels/geometry/`)
1. **Möller-Trumbore (`triangle_intersector_moeller.h`):**
   - Precomputed `(v0, e1 = v0 - v1, e2 = v2 - v0)`.
   - `C = v0 - O`, `R = cross(C, D)`, `Ng = cross(e2, e1)`, `den = dot(Ng, D)`.
   - Sign-flip trick avoids division until `finalize()` (deferred `1 / abs(den)`). Fast, NOT watertight.
2. **Modified Plücker — Watertight (`triangle_intersector_pluecker.h`):**
   - Raw vertices `(v0, v1, v2)` shifted relative to ray origin: `p0 = v0 - O`, `p1 = v1 - O`, `p2 = v2 - O`.
   - Edges `e0 = p2 - p0`, `e1 = p0 - p1`, `e2 = p1 - p2`.
   - Edge functions: `U = dot(cross(e0, p2 + p0), D)`, `V = dot(cross(e1, p0 + p1), D)`, `W = dot(cross(e2, p1 + p2), D)`, `UVW = U + V + W`, `eps = ulp · |UVW|`.
   - Double-sided hit: `(min(U, V, W) >= -eps) or (max(U, V, W) <= eps)`; culled: `max(U, V, W) <= eps`.
   - `stable_triangle_normal(e0, e1, e2)` (`common/math/vec3.h:210`): picks per-axis between `cross(e0, e1)` and `cross(e1, e2)` with smaller intermediate product magnitude to prevent catastrophic cancellation.
3. **Woop Watertight Shear (`triangle_intersector_woop.h`):**
   - Precompute max-`|dir|` axis `kz` + shear matrix `(sx, sy, sz)` per ray, transform vertices relative to `O`, 2D edge cross products. Very attractive on GPU (amortizes shear setup across all triangles hit by one ray!).

### 3.4 Traversal (`kernels/bvh/node_intersector1.h`, `bvh_traverser1.h`, `bvh_intersector1.cpp`)
- **Fast slab test:** precompute `rdir = rcp_safe(D)` and `neg_org_rdir = -O * rdir`. Branchless octant indexing selects near vs. far plane per axis.
- **Robust slab test (`RTC_SCENE_FLAG_ROBUST`):** NO FMA `O * rdir` trick; compute `rdir = 1 / zero_fix(D)`, `rdir_near = (1 - 3·ulp) · rdir`, `rdir_far = (1 + 3·ulp) · rdir`, then `(bound - O) · rdir_{near,far}` with float `max`/`min` and `tNear <= tFar`.
- **Near-to-far child ordering:** sort hit children by `tNear`, push farthest first, pop nearest next. Skip popped entry immediately if `entry.dist > ray.tfar`.
- **Any-hit / occlusion rays:** skip sorting completely, return `true` immediately on first accepted hit.
- **Compact GPU stack:** With `QBVH8`, a `(node_idx, dist)` or `(base_idx, hit_mask)` stack needs only 32–64 entries (256–512 B) rather than Embree's 564-entry CPU worst-case stack. Enforced with an atomic `stack_overflows` counter so silent clamps never happen (`src/notes/claude.md:318-329`).

### 3.5 What Transfers vs. What Does Not
| Embree Mechanism | Transfers to GPU Compute (`kompute`/WGSL)? |
|---|---|
| `QuantizedNode_t<8>` conservative 8-bit bounds | **YES — huge bandwidth win** |
| Adaptive 32-bin SAH, 16-bin spatial splits + presplits | **YES** (CPU build via D1=(a)) |
| 10-bit Morton LBVH + radix sort + SAH rotation | **YES** (CPU build; optional GPU fast path later) |
| Two-level TLAS/BLAS + open-merge + refit | **YES** |
| `layoutLargeNodes(0.5%)` + descending prim-count sort | **YES** |
| Robust `(1 ± 3·ulp)` slab test | **YES** |
| Modified Plücker + `stable_triangle_normal` + Woop | **YES** |
| Octant near/far selection & near-to-far ordering | **YES** |
| Any-hit early exit & `tfar` pruning | **YES** |
| AVX-512 `permutex2var`, software prefetch, non-temporal stores | **NO** (CPU-SIMD-specific) |
| `movemask` + `bscf` wide SoA packets | **Replaced by SIMT + `@ctz` (or native subgroup ballots)** |
| 564-entry worst-case stack | **Replaced by compact `(base_idx, hit_mask)` / `(node, dist)` stack + overflow metric** |
| Hybrid 4/8/16-ray packet→single switching | **Replaced by optional wavefront queue (if D5 chooses it) / native subgroup compaction** |

---

## 4. Architecture Brainstorm (Every Option Considered)

| Option | Idea | Verdict | Why |
|---|---|---|---|
| **A. Wrap Embree C++ / WASM** | Link upstream Embree via C ABI / Emscripten | **Reject** | Violates "all in pure Zig, compute shaders in Zig, no dependencies". |
| **B. Mirror Embree's full multi-file hierarchy** | Port dozens of templated files (`bvh_builder_*.h`, `triangle4*.h`, etc.) | **Reject** | Violates "a few large files with the flat simple design of zimr"; CPU-SIMD packet abstraction fights GPU SIMT. |
| **C. Fragment shader BVH (`rt_fs` v2)** | Store BVH in textures/SSBOs and trace in a fragment shader | **Reject** | Prompt asks for Zig compute shaders; fragment shaders can't run general compute pipelines or share `kompute` CPU/GPU duality. |
| **D. Pure CPU `bvh.zig` + `z.jobs` workers only** | Like `rt_workers`, no GPU compute | **Reject** | Misses GPU compute shaders & GPU performance target. |
| **E. Full GPU-only BVH build + trace in `kompute`** | Build LBVH/SAH/spatial-splits in Zig compute kernels + trace | **Rejected for v1 (D1)** | Needs new atomics & harder spatial-split SAH under `spv2wgsl` before tracing even works. |
| **F. Pure-Zig `bvh.zig` (Embree core: CPU build + refit + CPU oracle) + `rt_kernels.zig` (`kompute` GPU/CPU trace, ≤8 buffers) + zero-copy `display_fs`** | Flat 4–5 files in `examples/zimr_raytracer_v2/` | **CHOSEN (D1 = a)** | Delivers full Embree `LOW`/`MEDIUM`/`HIGH`/`REFIT` + watertight Plücker/Woop + zero-copy GPU compute tracing in pure Zig with clean `zimr` style and CPU/GPU duality. |
| **G. Hybrid (Option F + GPU `REFIT`/LBVH fast path later)** | CPU builds `MEDIUM`/`HIGH`, optional GPU kernels refit animated TLAS/BLAS | **Future P7 upgrade** | Easy to layer onto F once `kompute.zig` gains `atomicMin`/`atomicMax`/`atomicExchange`. |

---

## 5. Proposed Flat File Layout

Inside `examples/zimr_raytracer_v2/` (4 main files + tiny FS schema pair, matching `examples/fluid_sort/`):

```
examples/zimr_raytracer_v2/
├── bvh.zig                 # Pure Zig, shader-free (runs in test-fast!):
│                           #   - Scene IR (meshes, tris, materials, instances)
│                           #   - Builders: LBVH (Morton + radix + rotate),
│                           #     Binned SAH (32 bins), Spatial Split SAH (16 bins + presplits),
│                           #     Two-level TLAS/BLAS (open-merge), Dynamic Refit
│                           #   - Packers: BVH2 (32 B baseline) & Quantized BVH8 (QBVH8, 96 B exact / 80 B pow2)
│                           #   - layoutLargeNodes(0.5%), descending child sort
│                           #   - CPU reference intersector (Möller / Plücker / Woop, robust slab)
│                           #   - BVH stats + unit tests + brute-force oracle tests
├── rt_kernels.zig          # Dual-target `kompute` module (WebGPU WGSL + native Vulkan SPIR-V + CPU twin):
│                           #   - Buffers (<= 8 fields! See table below)
│                           #   - Params (extern struct, 16B-aligned scalars)
│                           #   - Shared pure traversal/intersection functions (comptime-specialized!)
│                           #   - Two clean branches ONLY where justified (e.g. native-only fast ops)
│                           #   - Kernels: renderPixels, tonemapDisplay (+ optional debug views)
├── display_fs.zig          # Tiny fullscreen shader: reads `display` StorageBuf(u32, .read)
├── display_fs_io.zig       # Schema for display_fs (zero-copy from pipe.fieldBuffer(.display))
└── zimr_raytracer_v2.zig   # AppSpec(State), OrbitCamera, procedural + optional OBJ/GLB scenes,
                            #   UiHost panel (quality/format/robust/heatmap/stats), headless script support
```

### 5.1 Storage Buffer Budget (`rt_kernels.zig` — strictly ≤ 8 fields!)

Because native Vulkan binds all fields of `Buffers` (`src/compute_host.zig:1318`) and `max_portable_storage_buffers = 8`, every buffer fits into **8 fields**:

| # | Field | Type | Default Capacity (128 MB-safe) | Contents |
|---|---|---|---|---|
| 1 | `nodes` | `[max_node_words]u32` | e.g. 131,072 `QBVH8` nodes × 24 words = ~12.6 MB (desktop preset: 524k / ~50 MB) | Packed `QBVH8` or `BVH2` nodes for both TLAS & BLAS (TLAS at offset `0`). |
| 2 | `prims` | `[max_tri_words]u32` | e.g. 262,144 tris × 9–12 words = ~9.4–12.6 MB (desktop: 1M / ~36–48 MB) | Raw vertices `(v0, v1, v2)` for watertight Plücker/Woop (or `(v0, e1, e2)` for Möller). |
| 3 | `prim_meta` | `[max_meta_words]u32` | ~2–4 MB | Per-triangle packed `(geom_id, prim_id, material_id, flags)` + optional oct-encoded shading normals/UVs. |
| 4 | `instances` | `[max_instances]Vec4` | e.g. 4,096 instances × 12 `Vec4` = 768 KB | World→object 3×4 affine, object→world normal matrix, `blas_root_node`, `blas_tri_base`, `mask`, `instance_id`. |
| 5 | `materials` | `[max_materials]Vec4` | e.g. 1,024 materials × 4 `Vec4` = 64 KB | Albedo, roughness/fuzz, metallic/dielectric/emissive type, IOR, emission. |
| 6 | `accum` | `[max_pixels]Vec4` | 960×540 × 16 B = 8.3 MB (1280×720 = 14.7 MB) | Linear HDR accumulator (`rgb` sum, `w` = sample count or spare). |
| 7 | `display` | `[max_pixels]u32` | 960×540 × 4 B = 2.1 MB (1280×720 = 3.7 MB) | Tonemapped packed RGBA8 `u32`, read zero-copy by `display_fs`. |
| 8 | `stats` | `[16]u32` | 64 B | Atomic counters (`node_steps`, `tri_tests`, `shadow_rays`, `stack_overflows`, `nan_guards`, `hits`) for live UI & headless assertions. |

> **Web vs. Native capacity scaling (D7 = c):** `rt_kernels.zig` selects buffer capacities at `comptime` by target tier:
> - **WebGPU tier** (~35–40 MB total): up to 256k tris, 128k `QBVH8` nodes, 960×540 internal res — loads fast and looks crisp on browsers and phones.
> - **Native tier** (~120–160 MB total, still every individual buffer ≤ 128 MB): up to 1M+ tris, 512k `QBVH8` nodes, 1920×1080 internal res — runs large scenes and high-res screenshots with the exact same visual quality and algorithms.

### 5.2 `Params` Layout (`extern struct`, 16-byte aligned)
Scalars only (no array fields, avoiding WGSL uniform stride traps):
- Camera: `cam_origin_{x,y,z}`, `px00_{x,y,z}`, `pdu_{x,y,z}`, `pdv_{x,y,z}`
- Image & tile region: `width`, `height`, `tile_x`, `tile_y`, `tile_w`, `tile_h`, `frame_index`, `sample_count` (tile fields let offline/still modes dispatch bounded sub-tiles without ever risking GPU TDR watchdogs, while realtime mode dispatches the whole viewport in one call)
- Controls: `max_bounces`, `samples_per_frame`, `tlas_root`, `robust_mode` (`0` = fast Möller, `1` = watertight Plücker, `2` = watertight Woop)
- Debug/flags: `node_format` (`0` = `QBVH8`, `1` = `BVH2`), `debug_view` (`0` = shaded, `1` = node steps heatmap, `2` = tri tests heatmap, `3` = geometric normal, `4` = barycentrics, `5` = depth, `6` = geom/inst/prim ID), `sky_preset`, `heatmap_scale`
- Lighting: `sun_dir_{x,y,z}`, `exposure`, `use_backface_cull`, explicit `_pad*` to multiple of 16 bytes.

### 5.3 Idiomatic Zig & Educational Craftsmanship
Every file is written to read like a clean textbook chapter **and** compile to fast machine/GPU code:
- **Zero-cost `comptime` specialization instead of C++ templates or runtime branches in hot loops:**
  - `pub const QueryKind = enum { closest, occluded };`
  - `pub const NodeFormat = enum(u32) { bvh2, qbvh8 };`
  - `pub const RobustMode = enum(u32) { fast_moeller, robust_pluecker, robust_woop };`
  - A single generic `traceRay(comptime query_kind: QueryKind, comptime node_format: NodeFormat, comptime robust_mode: RobustMode, ...)` specializes cleanly at compile time: `occluded` eliminates child sorting and barycentric finalization; `fast` vs `robust` never branches per node or per triangle; yet the UI still exposes runtime A/B toggles by dispatching cleanly at the top of the pixel loop!
- **Explicit data types & `comptime` layout guarantees (no magic offsets or silent drift):**
  - Named structs (`Bounds3`, `Ray`, `Hit`, `BuildStats`, `Bvh2Node`, `Qbvh8Node`, `SlotMeta`) with `comptime` assertions pinning exact byte/word sizes (`@sizeOf(Bvh2Node) == 32`, `@sizeOf(Qbvh8Node) == 96`, `@sizeOf(Params) % 16 == 0`).
  - Use Zig 0.18 `bitpack struct(u8)` / `bitpack struct(u32)` on the CPU packer side (and verify via `spv2wgsl` whether `bitpack` lowers cleanly on GPU, or keep explicit pure `u32` pack/unpack helpers with unit tests pinning bit-for-bit identity!).
  - `enum` values and named boolean locals (`const ray_hits_slab: bool = ...;`, `const child_is_leaf: bool = ...;`, `const split_beats_leaf: bool = ...;`) following `claude.md`'s "code reads without the comment" rule.
- **Explicit allocators & arena lifetimes:**
  - `bvh.zig` takes explicit `gpa: Allocator` for persistent BVH buffers and a `scratch: Allocator` (arena) for build-time bin arrays, prim-ref arrays, and Morton radix buffers — zero hidden allocations, zero leaks (verified by `std.testing.allocator` in every unit test).
- **`inline for` over axes (`0..3`) and wide slots (`0..8`) where beneficial:**
  - Eliminates copy-pasted X/Y/Z math without sacrificing clarity or runtime speed, while respecting the `claude.md` rule (never place branches before barriers inside `inline for`!).
- **Strict `zimr` style & lint compliance:**
  - `zm._f32`, `zm._u32`, `zm.trunci` (no raw `@as`/`@floatFromInt` casts); `out_` prefix on out-parameters; zero `anytype` unless genuinely polymorphic (with a comptime test pinning accepted types); crisp prose section headers explaining the *why* and exact Embree citation (`kernels/bvh/bvh_node_qaabb.h`, etc.) for each algorithm.
- **Self-contained narrative progression inside `bvh.zig` and `rt_kernels.zig`:**
  - Top-to-bottom reading order: (1) Geometry & Bounds primitives → (2) Intersection math (Möller / Plücker / Woop) → (3) Builders (LBVH → Binned SAH → Spatial Split SAH → Refit → Two-level TLAS/BLAS) → (4) Packers (`BVH2` → `QBVH8` + `layoutLargeNodes`) → (5) Traversal & Oracle tests.

### 5.4 Three Render Envelopes: Realtime 60 fps, Video (~1 s/frame), and Hero Still (~1 min + PNG)
One megakernel (`D5 = a`) serves all three workflows via UI presets, tile-budgeted dispatches, and headless/CLI support:

| Mode | Target Budget | BVH / Update Strategy | Ray & Resolution Settings | Safety, Output & UX |
|---|---|---|---|---|
| **Realtime 60 fps** (web showcase & small animated game) | ≤ 16.6 ms / frame | Per-frame **TLAS refit** (or `LOW` Morton LBVH) + `pipe.uploadAt` of only changed instances & TLAS nodes (BLAS untouched) | 1 spp/frame, 2–3 bounces, optional ½-res while moving, immediate `accum` reset on camera/object motion | Single fullscreen dispatch per frame; interactive 60 fps on desktop GPUs and smooth on WebGPU/phones |
| **Offline Video** (heavy animation frame) | Up to ~1 s / frame | Build once (or per-frame TLAS refit) with **`HIGH` spatial-split SAH `QBVH8`** | Full res (Web: 960×540; Native: 1280×720–1920×1080), 6–8 bounces, Russian roulette after bounce 3, 4–32 spp/frame | **Tile-chunked dispatch** (`tile_x/y/w/h`, e.g. 128×128 tiles) prevents OS/browser GPU TDR watchdogs (~2 s) |
| **Hero Still Image** (complex showcase screenshot) | ~10–60 s total (progressive) | Build once with **`HIGH` spatial-split SAH `QBVH8`** on full Native capacity (1M+ tris, deep instancing) | Full res (up to 1920×1080), 8–16 bounces, Russian roulette, 512–4096+ total spp accumulated in bounded tile/spp slices | Live progress bar + elapsed/ETA + cancel; one-click (and headless CLI) **pure-Zig PNG export** via `zimr`'s `codecs.zig` (zero deps) |

### 5.5 Diagnostic Benchmark Scenes & Zero-Dependency Asset Loading (D6 = a)
Five procedural scenes (zero binary assets in git) + pure-Zig `.obj`/`.glb` import via `zimr`'s existing `draw3d` loaders:
1. **Cornell Box** — matte walls, area light, mirror metal & glass dielectric meshes (validates color bleeding, reflections, refraction, shadow rays).
2. **Crack-Stress Grid / Displaced Sphere** — dense shared-edge triangle mesh specifically designed to expose Möller cracks vs. 0-crack Plücker/Woop watertightness.
3. **Spatial-Split Stress Scene** — long diagonal beams/stairs spanning empty space where standard object-SAH boxes overlap heavily and Embree `HIGH` spatial splits cut traversal steps 2–4×.
4. **Animated Small Game Scene (Realtime 60 fps)** — 10–30 moving/rotating instanced objects exercising per-frame TLAS `REFIT` + partial `pipe.uploadAt`.
5. **Instanced City / Forest (TLAS/BLAS Stress)** — hundreds to thousands of instances sharing 3–4 BLAS meshes, demonstrating two-level memory compression and traversal speed.
6. **Custom `.obj` / `.glb` Drop-In** — pure-Zig mesh extraction from `zimr`'s built-in loaders (zero external dependencies) for real-world professional assets.

---

## 6. Core Algorithms (Detailed Design)

### 6.1 Node Encodings — `BVH2` (Baseline) & `QBVH8` (Production)

Both formats live in the exact same `nodes: []u32` buffer so switching between `BVH2` and `QBVH8` is a single A/B toggle with identical traversal harness and metrics.

#### A. `BVH2` Node (32 bytes = 8 × `u32` — P2 baseline & educational reference)
```
u32[0..2]   lower (x, y, z as f32 bits)
u32[3]      first_child_or_prim (internal: left child node index; right child = left + 1;
                                 leaf: first primitive index in `prims`)
u32[4..6]   upper (x, y, z as f32 bits)
u32[7]      prim_count_and_flags:
              bits [0..29]  prim_count (0 => internal node; >0 => leaf with prim_count tris)
              bit  [30]     is_tlas_leaf (leaf references `instances[first..first+count]`)
              bit  [31]     reserved
```
*Why this is great for teaching & A/B:* Every node is exactly half a cache line (32 B), sibling children are stored adjacently (`left` and `left + 1`), traversal fits in ~40 lines of crystal-clear Zig, and it gives an honest baseline to measure `QBVH8` against.

#### B. `QBVH8` Node (96 bytes = 24 × `u32` — P3 Embree-faithful quantized wide node)
```
u32[0..2]   origin (parent lower xyz, f32 bits)
u32[3..5]   scale  (decode_scale xyz, f32 bits, >= 2 * FLT_MIN)
u32[6]      child_base_idx (base offset into `nodes` for internal children)
u32[7]      tri_base_idx   (base offset into `prims` for leaf primitives)
u32[8..9]   meta[0..7] packed as 8 x u8 (CWBVH / Ylitie 2017 encoding, zero collisions):
              0x00            = empty slot
              0x01            = extended-leaf escape hatch (rare >7 coincident prims at max depth;
                                reads 2-word `[first_prim, prim_count]` header from `nodes`)
              0x18..0x1F      = internal child at `child_base_idx + (meta & 0x07)`
              (meta >> 5) > 0 = leaf slot: `prim_count = meta >> 5` (1..7 tris),
                                relative offset `meta & 0x1F` (0..31) from `tri_base_idx`
u32[10..11] qlo_x[0..7] (8 x u8)
u32[12..13] qhi_x[0..7] (8 x u8)
u32[14..15] qlo_y[0..7] (8 x u8)
u32[16..17] qhi_y[0..7] (8 x u8)
u32[18..19] qlo_z[0..7] (8 x u8)
u32[20..21] qhi_z[0..7] (8 x u8)
u32[22]     flags (TLAS vs BLAS tag / reserved)
u32[23]     pad (96 B = 6 x 16 B cache-friendly stride)
```
*Optional benchmark experiment (P3/P7):* compare this exact-scale 96 B `QBVH8` against an 80 B CWBVH power-of-2 exponent layout (`e_x, e_y, e_z` packed into 1 word, saving 16 B/node = 17% bandwidth at slightly looser quantized bounds) and keep whichever wins on real measurements.

### 6.2 Build Pipeline (`bvh.zig`)
1. Compute per-primitive AABB + centroid bounds (`geom_bounds`, `cent_bounds`).
2. Dispatch by `BuildQuality`:
   - `low`: 10-bit Morton codes (local re-encode on `bitpos == 32` collisions) → 4-pass 8-bit LSB radix sort → top-down split at `@clz(c0 ^ c1)` → bottom-up SAH tree rotations (respecting `max_build_depth = 32`).
   - `medium`: Adaptive binned SAH (`num_bins = min(32, floor(4 + 0.05·N))`), `trav_cost = 1.0`, `int_cost = 1.0`, `sah_block_size = 4` (or `1` for BVH2), N-ary expansion splitting the largest `halfArea` child until `child_count == 8` (or leaf wins).
   - `high`: Binned SAH + 16-bin spatial splits whenever object overlap area ≥ `5e-6` AND ≥ `0.1 × node_area` AND `spatial_sah < 0.99 × object_sah` AND duplication budget (`1.2×` global) permits; presplit fallback on 1024³ Morton grid (`max_presplits = 32`). Clipped spatial-split references duplicate raw `(v0, v1, v2)` directly into `prims` (up to `1.2×` `tri_count`), keeping sequential GPU cache reads inside every leaf and zero extra indirection buffers inside the 8-buffer ceiling.
   - `refit`: Topology-preserving bottom-up AABB recompute. Because `buildNode` (and BFS `layoutLargeNodes`) strictly place every parent before its children (`parent_idx < child_idx`), `REFIT` walks `nodes` in a single reverse linear pass (`i = nodes.len - 1 .. 0`) with zero parent pointers and zero stack.
3. Post-pass:
   - Sort children descending by primitive count (faster shadow-ray exit).
   - `layoutLargeNodes(floor(N · 0.005))` packs hottest upper nodes contiguously at the front while preserving parent-before-child order.
   - Convert internal binary/wide tree to `QBVH8` with conservative `(1 + 2·ulp)` + `ilower-1`/`iupper+1` verification.
   - Record full `BuildStats` (node count, leaf count, avg/max depth, avg/max leaf size, SAH cost, duplication factor, build ms, total bytes).
4. **Two-level TLAS/BLAS:**
   - Each unique mesh builds one BLAS once (reused across all instances!).
   - TLAS builds over transformed instance world AABBs (using the same SAH builder), placed at word offset `0` of `nodes` with each BLAS appended at `blas_node_base`.
   - On TLAS leaf entry, transform `world_origin` and `world_dir` via `world_to_object`, **leaving `object_dir` unnormalized** so parametric `t` in BLAS space equals parametric `t` in world space (`t_far` pruning needs zero distance rescaling!). Store `tlas_stack_mark`, traverse BLAS, and transform the hit geometric normal back via `transpose(world_to_object_3x3)` (no extra matrix inversion).

### 6.3 Traversal Kernel (`rt_kernels.zig` — Single-Source `@import("bvh.zig")`)
- **Zero CPU/GPU math duplication:** `rt_kernels.zig` directly imports `bvh.zig` (Zig analyzes declarations lazily, so SPIR-V/WGSL compiles only pure-`f32` math and GPU stride constants, never `Allocator` or `std.testing`). All three intersectors — including Woop via pure-`f32` Dekker/Veltkamp `exactDiffOfProductsF32` (zero `f64`, zero FMA, compatible with `spv2wgsl` which does not lower `GLSL.std.450 Fma`) — execute identically across CPU oracle, CPU twin, Vulkan SPIR-V, and WebGPU WGSL.
- **Zero recursion, flat `while` loop** (friendly to `spv2wgsl` and GPU registers!).
- **Compact stack:** `var stack_node: [64]u32`, `var stack_dist: [64]f32` (with `max_build_depth = 32` per tree so TLAS + BLAS combined depth ≤ 64 fits cleanly, plus saved `tlas_mark` + world ray when inside a BLAS instance). Track `overflow` via `stats` buffer atomic add — never silently drop nodes!
- **Branchless octant slab test:**
  - `fast`: `inv_dir = rcpSafe(D)`, `neg_origin_times_inv_dir = -O * inv_dir`.
  - `robust`: `inv_dir = 1 / zeroFix(D)` (sign-preserving), `robust_inv_dir_near = (1 - 3·ulp) · inv_dir`, `robust_inv_dir_far = (1 + 3·ulp) · inv_dir`, `(bound - O) · robust_inv_dir_{near,far}` plus exact analytic `dir[axis] == 0` slab test (prevents false misses on axis-parallel rays skimming upper box faces).
- **Near-to-far child push:** collect hit children mask + `t_near` values, push farthest first (or scan bitmask of sorted slots). Skip popped entry if `dist > best_t`.
- **Any-hit shadow ray (`occluded`):** skip child sorting, return `true` immediately on first accepted hit.
- **Per-pixel sample count & NaN guard:** `b_accum.w` stores per-pixel accumulated samples so tile-chunked progressive frames (P6) divide cleanly per pixel without flicker; invalid `NaN`/`Inf`/negative radiance increments `stat_nan_guards`; `packRgba8` uses exact IEC 61966-2-1 sRGB.
- **No workgroup barriers** in the trace kernel — avoids Adreno/Tint uniformity traps completely.

---

## 7. Companion HTML Tutorial (`src/notes/tutorials/raytracer-v2-tutorial.html`)

Written **incrementally alongside each stage (P0–P7)** so the course never falls behind the code — modeled directly on `src/notes/tutorials/robots.html` and `src/notes/tutorials/robot-mocap-tutorial.html`:

### 7.1 Zero-Drift Tooling Integration (Native to `zimr`)
- **Shared styling & build-time highlighting (`tools/docfmt.zig`):** opens with `<!--docfmt:style-->`, uses `<code class="zig">` / `<code class="wgsl">`, and builds via `zbuild doc-pages` into a standalone zero-JS `zig-out/web/raytracer-v2-tutorial.html` (registered in `build.zig` alongside `robots.html` and `robot-mocap-tutorial.html`).
- **Generated verbatim source embeds (`tools/doc_folds.zig`):** every function, struct, kernel, and key unit test is embedded directly from the shipped files via:
  - `<details class="src-fold" data-src="examples/zimr_raytracer_v2/bvh.zig" data-decl="...">` (foldable full implementations — keeps prose crisp while embedding 100% of the code!)
  - `<pre data-src="..." data-decl="..."><code class="zig">...</code></pre>` (inline highlighted excerpts for the core equations/loops)
  - `<!--doc-folds:toc-->` / `<!--doc-folds:toc-end-->` (auto-numbered chapters & sections)
  - `<!--doc-folds:ref ...-->` / `<!--doc-folds:ref-end-->` (auto-generated public API reference table per file)
- **Verified by the gate (`tools/doc_sync.zig` + `doc-folds --check`):** registered in `doc_sync.zig` and `build.zig`'s `doc-sync` list so any edit to `bvh.zig`, `rt_kernels.zig`, `display_fs.zig`, or `zimr_raytracer_v2.zig` updates the tutorial via `zbuild lint-fix` (`doc-folds`) and can never silently drift.

### 7.2 Course Outline (From First Principles to Production GPU Ray Tracing)
Each chapter follows `robots.html`'s recipe: *motivate the geometry/physics → derive the math → draw an inline SVG diagram → show the idiomatic Zig verbatim via `doc_folds` → show the oracle/benchmark numbers measured on this machine.*

1. **Part I — Why a Naive Ray Tracer Breaks Down** (P0–P1)
   - Linear scan vs. logarithmic culling, why floating-point cracks happen, how `zimr`'s `kompute` compiles one Zig source to WebGPU WGSL, native Vulkan SPIR-V, and CPU twin, and zero-copy GPU display (`display_fs`).
2. **Part II — Watertight Ray–Primitive Math** (P1, D3 = a)
   - Fast slab vs. Embree's `(1 ± 3·ulp)` non-FMA robust slab (`node_intersector1.h`).
   - Three triangle intersectors side-by-side: Möller-Trumbore (deferred division), Embree Modified Plücker (`stable_triangle_normal` + `ulp·|UVW|`), and Woop shear — with an SVG diagram of shared-edge cracks and the 100,000-ray crack-stress table.
   - How Zig `comptime` specialization (`QueryKind`, `NodeFormat`, `RobustMode`) turns three teaching variants into zero-branch GPU loops.
3. **Part III — Building Great Trees (BVH2 Baseline & Embree SAH)** (P1–P2)
   - Surface Area Heuristic derived from geometric probability; adaptive 32-bin SAH (`4 + 0.05·N`), leaf vs. split cost, deterministic ordering.
   - 32-byte `BVH2` node layout, iterative GPU stack traversal, near-to-far ordering, any-hit early exit, and CPU↔GPU parity check.
4. **Part IV — Wide Quantized Trees (`QBVH8`)** (P3, D2 = d)
   - Why 8-wide quantized nodes crush memory bandwidth on GPUs; Embree's conservative `(1 + 2·ulp)` + `ilower-1` / `iupper+1` quantization proof and fuzz oracle.
   - `layoutLargeNodes(0.5% · N)`, descending primitive-count child ordering for shadow rays, compact stack, and the measured `BVH2` vs. `QBVH8` A/B table (Mrays/s, nodes/ray, bytes/ray).
5. **Part V — Embree's Full Builder Suite (`LOW`, `MEDIUM`, `HIGH`, `REFIT`)** (P4)
   - `LOW`: 10-bit Morton codes, 4-pass 8-bit LSB radix sort, local collision re-encoding, bottom-up SAH tree rotations (`bvh_rotate.cpp`).
   - `HIGH`: 16-bin spatial splits (`0.1` overlap / `0.99×` SAH / `1.2×` budget) + 1024³ Morton presplit fallback, illustrated with SVG of diagonal triangles.
   - `REFIT`: topology-preserving bottom-up AABB updates for animated meshes.
6. **Part VI — Two-Level Worlds (TLAS / BLAS Instancing)** (P5)
   - Instancing with world→object transforms, normal inverse-transpose, open-merge SAH, shared BLAS memory savings, and dynamic TLAS refit.
7. **Part VII — Path Tracing, Diagnostics & Engine Lessons** (P6–P7)
   - Iterative path tracing, progressive HDR accumulation, ACES tonemapping, BVH heatmaps, WebGPU vs. native Vulkan two-branch measurements, and every `zimr` engine upgrade landed along the way.
8. **Appendix — Complete Auto-Generated API Reference** (`<!--doc-folds:ref ...-->`) covering every public symbol in the codebase.

---

## 8. Verification & Measurement Plan

Every check tests against an **independent oracle** (never self-referential checks!):

1. **Brute-force oracle (`bvh.zig` tests):** On small randomized meshes (10–2,000 tris), assert every built BVH across `LOW`/`MEDIUM`/`HIGH`/`REFIT` returns the **exact same closest hit `(prim_id, t, u, v)`** (within float tolerance) and exact same `occluded` result as an exhaustive linear loop over every triangle.
2. **Watertightness edge-stress test:** Subdivided displaced grid / sphere with shared edges and deliberate diagonal rays aimed **directly through vertices, edges, and T-junctions** (100,000+ rays). Measure missed-ray crack count: Möller-Trumbore is expected to leak >0 cracks; Embree Plücker & Woop with `robust` slab **must leak 0 cracks**.
3. **Quantization soundness test:** Fuzz random AABBs across extreme scales (`1e-12` to `1e+12`, flat 2D triangles, degenerate zero-area tris). Assert every decoded `QBVH8` bound **strictly contains** its original float AABB (`decoded_lo <= lo` and `decoded_hi >= hi`).
4. **CPU ↔ GPU parity check:** Run `rt_kernels.zig` on both `.cpu` and `.gpu` (lavapipe + validation layer) on the same camera/scene/seed; assert image MSE / max channel diff and hit `prim_id` agreement.
5. **Zero-dependency self-contained verification (plus optional offline Embree study):** Everything in the repo has zero external dependencies (pure Zig + `zimr`). SAH metrics (expected cost, leaf fill, depth, duplication factor, nodes/ray, tris/ray) are computed natively in `bvh.zig` and `rt_kernels.zig`; any comparison against upstream Embree stays purely an optional offline reference outside the repo.
6. **WGSL, Vulkan & Tutorial validation:**
   - Validate emitted `rt_kernels` and `display_fs` WGSL modules cleanly (zero invalid LHS, zero uniformity errors, zero `/*?` placeholders; using `spv2wgsl_check` + optional local `naga` sandbox check).
   - Run `zimr_raytracer_v2-headless` on Linux lavapipe and require `validation: 0 errors, 0 warnings` and `stack_overflows == 0`, `nan_guards == 0`.
   - Run `zbuild doc-folds`, `zbuild doc-sync`, and `zbuild doc-pages` after every stage so the HTML tutorial stays 100% synced and styled.
7. **Live metrics (UI + headless print):** build time (ms), BVH memory (MB), SAH cost, duplication factor, max/avg depth, leaf fill, Mrays/s, avg BVH node steps/ray, avg tri tests/ray, frame time (ms).

---

## 9. Staged Implementation Roadmap

| Stage | Deliverable | Tutorial Chapter | Gate / Verification |
|---|---|---|---|
| **P0** | Skeleton app (`zimr_raytracer_v2.zig`, `rt_kernels.zig`, `display_fs*`), wired into `build.zig` + `manifest.json`, sky/gradient rendered zero-copy from `display` buffer. | Create `raytracer-v2-tutorial.html` + Part I, wire into `doc-pages`, `doc-folds`, `doc-sync`. | `zbuild lint-check`, WGSL check, `zimr_raytracer_v2-headless`, `zbuild doc-pages doc-sync`. |
| **P1** | `bvh.zig` core: triangle mesh IR + brute-force oracle + **BVH2** adaptive 32-bin SAH + CPU Möller, watertight Plücker, Woop shear & `(1 ± 3·ulp)` robust slab + unit tests. | Write Part II (watertight math + SVG + crack table) & Part IIIa (SAH + BVH2). | `zbuild test-zimr_raytracer_v2` (exact oracle match, 0 cracks in Plücker/Woop), `doc-sync`. |
| **P2** | First GPU compute trace (`rt_kernels.zig`): upload `BVH2` + tris, `comptime`-specialized iterative traversal, primary + hard shadow + debug views, `OrbitCamera`, CPU/GPU parity. | Finish Part III (GPU traversal, `comptime` dispatch, parity results). | Headless Cornell Box & crack-stress render; CPU vs GPU agree; 0 validation errors. |
| **P3** | **Embree `QBVH8` packer & GPU traversal:** conservative 8-bit quantization, `layoutLargeNodes(0.5%)`, descending prim-count child sort, octant near-to-far stack traversal. A/B toggle vs `BVH2`. | Write Part IV (`QBVH8` quantization proof + SVG + `BVH2` vs `QBVH8` benchmark table). | Quantization fuzz passes; measure Mrays/s, nodes/ray, bytes/ray vs `BVH2`. |
| **P4** | **Embree build suite:** `LOW` (10-bit Morton LBVH + 4-pass radix + local re-encode + SAH tree rotation), `HIGH` (16-bin spatial splits + 1.2× budget + Morton presplit fallback), `REFIT`. | Write Part V (`LOW`/`MEDIUM`/`HIGH`/`REFIT` derivations + SVG + SAH/duplication table). | Oracle tests pass on all 4 modes; SAH cost & duplication factor table printed. |
| **P5** | **Two-level TLAS/BLAS instancing** (transform matrices, per-instance mask/ID, shared BLAS reuse, dynamic instance refit/animation). | Write Part VI (TLAS/BLAS transforms + open-merge + instanced scaling numbers). | Instanced stress scene matches brute-force world-space oracle. |
| **P6** | **Path tracer & shading polish:** diffuse/metal/dielectric/emissive materials, progressive HDR accumulation, ACES/gamma tonemap, UI metrics panel, benchmark scenes. | Write Part VII (path tracing, heatmaps, multi-scene results) + Appendix (`doc-folds:ref`). | Headless multi-scene check + performance comparison table + styled `doc-pages`. |
| **P7** | **`zimr` engine upgrades & optional fast paths:** `kompute.zig` missing atomics / bit ops, optional native-only subgroup/push-constant fast branch, GPU `REFIT`/LBVH. | Update Part VII with two-branch WebGPU vs. native Vulkan numbers. | Measured delta vs P6 baseline on both WebGPU and native Vulkan. |

---

## 10. Planned / Candidate Improvements to `zimr` (Strengthening the Engine)

Since this port is also an opportunity to make `zimr` stronger for every compute app (not just ray tracing), here are concrete, high-leverage improvements to evaluate as we hit each stage:

1. **`src/kompute.zig` — richer atomics & bit ops (needed for P7 GPU LBVH/refit & useful for general compute):**
   - Add `atomicMin`, `atomicMax`, `atomicExchange`, `atomicAnd`, `atomicOr`, `atomicXor` (and optionally `atomicCompareExchangeWeak`) on `[N]u32` storage arrays with matching CPU `@atomicRmw` twins.
   - Verify `spv2wgsl.zig` translates each cleanly to WGSL (`atomicMin`, `atomicMax`, `atomicExchange`, etc.) and add `vk-host-test` + WGSL checks.
2. **`src/spv2wgsl.zig` — ray-tracing control flow & bit-manipulation audit:**
   - Test & harden `OpBitFieldUExtract` / `OpBitFieldSExtract`, `OpFMin`/`OpFMax` (`min`/`max`), `@clz`/`@ctz` (`countLeadingZeros`/`countTrailingZeros`), and `@bitCast(u32, f32)` / `@bitCast(f32, u32)` so `QBVH8` byte unpacking and slab math emit clean, optimal WGSL without helper bloat or miscompiles.
   - Check loop-heavy traversal kernels against the `zig-spirv-quirks.md` merge-ladder quirk; tighten `spv2wgsl` output where easy so complex iterative loops (BVH stack traversal, path tracing) compile to crisp WGSL that Tint/naga/Chrome/Adreno all optimize well.
   - Fix any missing `OpFma` / `fma()` or `OpSelect` lowering if we encounter it during profiling.
3. **`src/compute_host.zig` — per-kernel binding awareness & `read_only` storage:**
   - Currently on native Vulkan (`src/compute_host.zig:1318`), `used` is `@splat(true)` (every kernel binds every field) AND every binding is marked `.read_only = false` (`line 1341`).
   - Adding a clean `read_only` opt-in (or reading SPIR-V decorations for non-written bindings) improves cache/driver hints on both WebGPU and Vulkan, and auditing per-kernel binding counts on native opens the door to cleaner multi-stage pipelines (e.g. wavefront ray tracing) without hitting the 8-buffer ceiling unnecessarily.
   - Verify/wire `push_constant` support cleanly for **native** fast-path dispatch (while keeping `Params` uniform for WebGPU).
4. **Zero-copy fullscreen compute-display helper in `zimr`:**
   - Today `zimr` ships `DrawPoints` / `FluidDiscs` for particle buffers (`src/draw3d.zig:7598`), but no reusable helper to display a `[W*H]u32` or `[W*H]Vec4` compute framebuffer directly. Extracting a tiny reusable `z.DrawComputeImage` (wrapping a fullscreen triangle + `StorageBuf(..., .read)`) makes every future ray tracer, image filter, and fluid/cellular-automata demo in `zimr` trivial!
5. **`spv2wgsl` / WGSL validation ergonomics:**
   - Keep `spv2wgsl_check` green across all emitted ray-tracing WGSL modules, and check WebGPU validity cleanly during development.
6. **Two-branch specialization convention (WebGPU + native):**
   - Document & prove a clean pattern for critical compute code:
     - Portable path (default): WebGPU-safe, ≤8 storage buffers, no subgroups, `Params` uniform.
     - Native fast-path (when measured worthwhile): `if (comptime k.native_vulkan)` branch using `subgroup*` (e.g. ballot/compaction for ray divergence, persistent/wavefront counters, or `push_constants`), while keeping the exact same tests and output oracle.
   - Note: `kompute.zig` already has `is_gpu` and subgroup docs (`src/kompute.zig:145-164`); verifying whether a dedicated `is_native_vulkan` / feature constant works cleanly with `build.zig`'s separate SPIR-V/WGSL compiles is an easy, reusable win for `robotgpu` and future apps too!

---

## 11. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| `spv2wgsl` control-flow quirks on nested loops/breaks | Flat single-loop traversal state machine; validate every kernel early (P0 & P2); tighten `spv2wgsl` where needed (§10.2). |
| Native Vulkan 8-storage-buffer hard limit | Packed into exact 8 fields in `Buffers` from day one (§5.1). |
| WebGPU 128 MB max storage buffer / mobile RAM limits | Single source constants sized comfortably (~35–40 MB default); desktop preset scales up cleanly. |
| Deep GPU stack killing occupancy | Compact `(node, dist)` or `(base, mask)` stack; atomic overflow counter prevents silent misses. |
| Floating-point divergence / crack leaks | Default to `ROBUST` `(1 ± 3·ulp)` + Plücker (D3 = a); verify with 100k-ray crack-stress test targeting vertices/edges. |
| Node decode overhead hurting simple scenes or lavapipe | `BVH2` and `QBVH8` stay side-by-side behind one A/B toggle (D2 = d); measure BOTH on real scenes before choosing the default. |
| Register pressure in megakernel path tracer | Keep `renderPixels` tight; separate `tonemapDisplay`; consider wavefront split in D5/P7 if incoherent bounces stall. |
| Non-uniform barriers | Zero `k.barrier()` calls in the trace kernel; only use barriers in future GPU-build/sort passes with strict uniform control flow. |
| Divergence between WebGPU and native branches | Gate native-only fast paths behind one explicit flag, run the same oracle against **both** branches, and measure before keeping any extra branch. |
| Tutorial code drifting from implementation | Use `doc_folds` (`data-src`/`data-decl`) for every code block and enforce `zbuild doc-sync` at every stage (§7.1). |

---

## 12. Decisions (FINAL — Confirmed Dec 20)

All 8 decisions below are confirmed final. Implementation starts only when Simon explicitly gives the go-ahead.

| ID | Decision | Choices | Chosen | Status |
|---|---|---|---|---|
| **D1** | Where does BVH building run? | (a) CPU (`bvh.zig`) + GPU trace; (b) GPU-only; (c) Hybrid | **(a)** CPU builds (`bvh.zig`) + GPU traces (`rt_kernels.zig`), extensible to GPU refit/LBVH in P7 | **DECIDED: (a)** (Dec 20) |
| **D2** | GPU BVH node format? | (a) `QBVH8` only; (b) `BVH4`; (c) `BVH2` only; (d) `BVH2` first then `QBVH8` with A/B toggle | **(d)** `BVH2` (32 B) baseline in P2 → `QBVH8` (96 B exact / 80 B pow2 experiment) in P3, both behind one A/B toggle | **DECIDED: (d)** (Dec 20) |
| **D3** | Triangle intersection & robustness? | (a) Möller + Plücker (robust) + Woop behind runtime toggle, default `ROBUST`; (b) Woop only; (c) Möller only | **(a)** All three (`comptime`-specialized, raw `(v0, v1, v2)` buffer, default `ROBUST` Plücker + `(1 ± 3·ulp)` slab) | **DECIDED: (a)** (Dec 20) |
| **D4** | Geometry scope for v1? | (a) Triangles + two-level TLAS/BLAS instancing; (b) Triangles only; (c) All Embree prims | **(a)** Triangles + two-level TLAS/BLAS instancing (single-geometry fast path into BLAS) | **DECIDED: (a)** (Dec 20) |
| **D5** | Kernel shading architecture? | (a) Megakernel iterative path tracer + debug views; (b) Wavefront queues; (c) Primary+AO only | **(a)** Unified megakernel serving Realtime 60 fps, Offline Video (~1 s/frame), and Hero Still (~1 min + PNG) | **DECIDED: (a)** (Dec 20) |
| **D6** | Test scenes & asset loading? | (a) 5 procedural diagnostic/game scenes + pure-Zig `.obj`/`.glb` via `draw3d`; (b) Procedural only; (c) Bundled meshes | **(a)** 5 procedural scenes (zero binary assets in git) + pure-Zig `.obj`/`.glb` import | **DECIDED: (a)** (Dec 20) |
| **D7** | Platform portability target? | (a) Single portable path; (b) Native first; (c) Dual path (WebGPU + native fast branch + capacity tiers) | **(c)** Portable WebGPU (~35–40 MB, crisp interactive scenes) + bigger Native executable (~120–160 MB, 1M+ tris, 1080p+, clean `comptime`-gated native Vulkan fast branch where measured) | **DECIDED: (c)** (Dec 20) |
| **D8** | File placement? | (a) All files in `examples/zimr_raytracer_v2/` first, promote reusable parts to `src/` later; (b) `bvh.zig` in `src/` from day one | **(a)** Fat & flat in `examples/zimr_raytracer_v2/` first; fuzzy example→`src/` frontier for easy later promotion into `zimr` | **DECIDED: (a)** (Dec 20) |

---

## 13. Implementation Journal

- **P0–P4 (Dec 20–21, landed in `d1e85db`):**
  - P0: Dual-target compute pipeline (`rt_kernels.zig`), zero-copy `z.DrawComputeImage`, ACES + IEC sRGB, 8-buffer ceiling.
  - P1: Watertight `(1 ± 3·ulp)` robust slab + Möller, Modified Plücker, and Woop triangle intersectors (`0` cracks across 100k edge/vertex rays).
  - P2: 32-byte `BVH2` + adaptive 32-bin SAH + GPU traversal, hard shadows, 7 debug views, live async `GPU<->CPU parity: PASS (diff 0/255)`.
  - P3: 96-byte conservative 8-bit quantized `QBVH8`, direct N-ary SAH, descending prim-count shadow ordering, Embree `layoutLargeNodes(0.5%)`, portable `@Vector(8, f32)` SIMD CPU traversal (2.6–2.8× faster on CPU, 3× fewer node steps on GPU).
  - P4: Full builder spectrum — `LOW` (10-bit Morton in `src/zimrmath.zig` + 4-pass radix + local re-encoding + 2-pass SAH rotations: 3.4–3.7× faster build), `MEDIUM`, `HIGH` (Embree 2-pass 1024³ Morton-grid proportional presplits + 16-bin spatial splits + proportional subtree budgets: **2.58× faster** on Diagonal Slats, SAH `34.8 -> 19.9`, `1.03x` dup), and zero-stack reverse linear `REFIT` (`0.038 ms` BVH2 / `0.269 ms` QBVH8 on Grid 32×32).
- **P5 (Dec 21, Complete):**
  - `bvh.zig`: `Affine3` (cofactor inverse, unnormalized ray transform, free inverse-transpose normal `(A^-1)^T * n * det_sign`, Arvo 18-mul AABB), 64-byte FTZ-safe `GpuInstance`, tighter rotated bounds via BLAS root children, `TlasBvh2` / `TlasQbvh8` builders + zero-alloc reverse-pass `refitTlasBvh2` / `refitTlasQbvh8`, relocated GPU packers + incremental `packTlasUpdate*Gpu`, CPU two-level traversals, and independent world-space brute-force oracle.
  - `rt_kernels.zig`: unified single-loop zero-`break`/zero-`continue` two-level TLAS/BLAS traversal in `traceBvh2Gpu` and `traceQbvh8Gpu` (zero single-level overhead), visibility masks, material overrides, per-instance `PrimID`, and GPU-twin two-level oracle + pixel-parity test.
  - `zimr_raytracer_v2.zig`: `4:Inst` Instanced Sculpture Garden (145 instances, **48,320 effective triangles from 688 stored = 70.2×**), live zero-alloc incremental TLAS `REFIT` (`Anim REFIT` / `A` key), verified on Vulkan lavapipe (`GPU<->CPU parity: PASS (diff 0/255)`, 0 validation errors).
  - `ReleaseFast` benchmark (`bench_p5`): `QBVH8` GPU RAM **`2,840.5 KB -> 50.5 KB` (56.2×)**, build **`66.44 ms -> 0.872 ms` (76×)**, dynamic TLAS `REFIT` **`0.0664 ms` (`QBVH8`) / `0.0093 ms` (`BVH2`)**, `Nodes/ray` `7.00 -> 6.27`, `Tris/ray` `3.58 -> 2.64` (−26%), matching/beating flattened throughput (`1.93` primary / `1.70` shadow Mrays/s) with 100% identical hit counts.
  - Tutorial Part VI (`src/notes/tutorials/raytracer-v2-tutorial.html`, Sections 6.1–6.5 + Figure 6 SVG + live source folds, `0 drifted`).
- **P6 (Dec 21, Complete):**
  - `bvh.zig`: fixed outward CCW triangle winding on `buildTorusMesh` and `buildCrystalSpireMesh`, added outward-CCW `appendUvSphere`, `buildCornellShowcaseMesh` (3,716t: diffuse room + 40×24 clear crown-glass sphere + 40×24 chrome mirror sphere), `normalizeTrianglesToStage`, and a positive-signed-volume + outward-normal unit test.
  - `rt_kernels.zig`: non-`inline` `dispatchTrace` (keeping WGSL compact), pure-`u32` bit-identical RNG + zero-trig Marsaglia `sampleUnitSphere` (exact `cos(θ)/π` hemisphere via `normalize(N + sphere)`), full iterative `tracePathSample` (Lambertian + unbiased area-light / soft-sun NEE, `prev_was_specular` double-count guard, fuzzy metal, Snell + Schlick Fresnel dielectric glass, Russian Roulette after bounce 3, indirect-only `firefly_clamp`), plus white-furnace energy-conservation tests (`1.00 ± 0.02` across diffuse/metal/dielectric) and bit-identical `BVH2 == QBVH8` multi-bounce GI parity test.
  - `zimr_raytracer_v2.zig`: three render envelopes (`RT`, `Video` 32 spp `128×128` TDR-safe tiles, `Still` 256 spp `128×128` tiles + live progress/ETA/Pause/Redo + live exposure re-tonemap), pure-Zig async PNG export (`Pipe.requestRange(.display)` + `z.codecs.png.encode` + `z.userfile`), pure-Zig `.obj`/`.glb`/`.stl` drag-and-drop & file-picker loader (`z.codecs.obj`/`gltf`/`stl`), rich physical materials on Cornell Showcase & Instanced Garden, visually verified on Vulkan `llvmpipe` (`GPU<->CPU parity: PASS (diff 0/255)`, 0 overflows, 0 NaN guards, 0 Vulkan validation errors, zero UI clipping/scrollbar).
  - `ReleaseFast` benchmark (`bench_p6`, `160×90`, `4 spp × 6 bounces`): exact identical ray counts across `BVH2` and `QBVH8` (`182,739` Cornell / `137,663` Garden), `QBVH8` cuts node fetches **3.39×** on Cornell (`9.80 → 2.89 n/r`) and **3.56×** on Garden (`24.93 → 7.01 n/r`); audited WGSL (`renderBvh2` 606 KB, `renderQbvh8` 694 KB, `0` `/*?`, `8` storage + `1` uniform).
  - Tutorial Part VII (`src/notes/tutorials/raytracer-v2-tutorial.html`, Sections 7.1–7.5 + Figure 7 SVG + live source folds, `0 drifted`).
- **P7 & Core `zimr` Engine Promotion (Dec 21, Complete):**
  - **Core engine upgrades:**
    - `src/kompute.zig` & `src/spv2wgsl.zig`: full 10-op portable 32-bit GPU atomic suite (`atomicAdd`/`Sub`/`Min`/`Max`/`Exchange`/`And`/`Or`/`Xor`/`Load`/`Store`) across CPU `@atomicRmw`, Vulkan SPIR-V (`OpAtomic*`), and WebGPU WGSL (`array<atomic<u32>>`).
    - `src/zimrmath.zig`: GPU-safe `floatToOrderedU32`, `orderedU32ToFloat`, `hash32`, `acesFilmic`, `packRgba8`.
    - `src/bvtree.zig` (`z.bvtree`, `z.BVTree`, named by Simon): promoted core spatial acceleration engine with unified `BVTree` facade (`build`, `buildWide`, zero-alloc `refit`, `raycastClosest`/`Occluded`/`Collision`), `RefitSchedule` / `buildRefitSchedule`, and incremental GPU refit packers (`packUpdatedPrimVerts`, `packTlasInstancesUpdateBvh2Gpu`).
    - `src/draw3d.zig`: `z.trianglesFromMesh`, `z.loadTrianglesFromBytes` (`.obj`/`.glb`/`.stl`), and $O(\log N)$ watertight `z.getRayCollisionMeshBvTree` (inverse-transpose normals, verified against `getRayCollisionMesh` with signed `dot3 > 0.999` under non-uniform scale+rotation+translation).
    - `src/shader_codegen.zig` & `build.zig`: `KernelModules.bvtree`, single-compile host+app WGSL/SPIR-V sharing, and `native_entries` SPIR-V-only fast-path compilation (never passed to `spv2wgsl`).
    - `src/gpu/rt_kernels.zig`: promoted kernels converted to `k.installKernelLean` (`const P = g.uniform()`, zero whole-struct `Params` copy), `k.atomicMax` worst-case single-ray peak telemetry (`stat_max_node_steps`, `stat_max_tri_tests`), parallel GPU AABB reduction (`computeBoundsAtomic`), and race-free level-parallel bottom-up GPU `BVH2` refit (`refitBvh2Level` portable uniform + `refitBvh2LevelPushed` native-only 16-byte Vulkan push constants) — strictly **8 GPU storage buffers**.
    - `src/raytracer.zig`: reusable host driver (`@import("raytracer")`) with `fromPbrMaterial(z.pbr3d.Material)`, `RenderEnvelope`, `Telemetry`, `PngExporter`, `dispatchBoundsAtomic`, and comptime two-branch `dispatchGpuBvh2Refit` (`Pipe.beginBatch`/`Pipe.runPushed` on native Vulkan vs. uniform loop on WebGPU).
    - `examples/zimr_raytracer_v2/zimr_raytracer_v2.zig`: refactored into a thin showcase studio driving `z.bvtree` + `@import("raytracer")` with live `GpuRefit[G]` toggle, `Peak` & `Refit [Push]/[Unif]` telemetry HUD, and parity-probe invalidation on animated refit start.
  - **Measured `ReleaseFast` & WGSL results:**
    - `z.BVTree` (`QBVH8` + Woop) vs brute-force picking (1,024 transformed rays): **99.0×** (768t: `11.408 → 0.115 ms`), **443.3×** (4,096t: `60.127 → 0.136 ms`), **1,050.2×** (12,288t: `163.819 → 0.156 ms`), identical hits (`dt_sum = 0.0000`).
    - GPU bottom-up TLAS refit (145 instances, 289 TLAS nodes across 10 depth levels): `289/289` nodes refit, `max_aabb_err = 1.43e-6` vs CPU `refitTlasBvh2`, **50% less upload bandwidth** (`9,280 B` instances only, `0 B` nodes vs `18,528 B`), single Vulkan batch natively; `computeBoundsAtomic` matches Cornell Showcase `(3,716t)` root bounds bit-exactly.
    - Lean WGSL audit (all 6 WebGPU kernels: `0` `/*?`, `0` errors, 8 storage + 1 uniform): `renderTestPattern` `16,849 → 14,615 B` (−13.3%), `tonemapDisplay` `11,456 → 10,601 B` (−7.5%), `renderBvh2` `619,920 B`, `renderQbvh8` `692,066 B`, `computeBoundsAtomic` `8,941 B`, `refitBvh2Level` `27,343 B`; `refitBvh2LevelPushed` native Vulkan SPIR-V only.
    - Headless Vulkan `llvmpipe` visual verification: 58 frames across Cornell (`Peak: 23n/35t`, `GPU<->CPU parity: PASS (diff 0/255)`), animated Garden (`Refit: 289n [Push]`, `Peak: 133n/36t`), and animated Grid (`Refit: 2491n [Push]`, `Peak: 126n/53t`) with **0 Vulkan validation errors/warnings**; standalone WebGPU release HTML = `5.5 MB`.
  - Tutorial Part VIII (`src/notes/tutorials/raytracer-v2-tutorial.html`, Sections 8.1–8.4 + Figure 10 SVG + 71 synced folds across promoted `src/` modules, `doc-sync`: `4,287 lines checked, 0 drifted`; full-tree `lint-check`: `55/55 steps succeeded`).
- **P8 — Production Engine, 2.8× Leaner WGSL, GPU QBVH8 Refit & Film-Grade Realism (Dec 21, Complete):**
  - **~2.8× leaner WebGPU WGSL shaders (`−1.11 MB` standalone HTML):**
    - Eliminated 12-way `(query × mode × cull)` traversal monomorphization in `src/gpu/rt_kernels.zig`: kept `comptime query_kind` (`.closest` vs `.occluded` for full zero-overhead shadow-ray specialization) while routing warp-uniform `mode` and `cull` through single-copy `intersectSlabDynamic` and `intersectTriangleDynamic` (single `.none` instantiation of Möller/Plücker/Woop + uniform backface test).
    - Made `tracePathSample`, `sampleUnitSphere`, and heavy GPU storage decoders (`loadBvh2Node`, `loadQbvh8Node`, `loadGpuInstance`, `loadTriVerts`, `loadMaterial`) non-`inline` so SPIR-V/WGSL emits each once instead of duplicating 5–10×.
    - Measured WGSL drops (`0 /*?`, `0` errors, strictly `8 storage + 1 uniform` across all 7 portable WebGPU kernels): `renderBvh2.wgsl` **`619,920 → 221,050 B` (2.80×)**, `renderQbvh8.wgsl` **`692,066 → 243,708 B` (2.84×)**, combined rendering shaders **`1.31 MB → 465 KB`**, total 7 portable WGSL modules **`591,192 B` (`577.3 KB`)**, standalone WebGPU release HTML **`5.50 MB → 4.39 MB` (`4,600,441 B`)**.
  - **100% GPU bottom-up `QBVH8` refit (both WebGPU & native Vulkan Push Constants):**
    - `src/bvtree.zig`: added `buildQbvh8RefitSchedule`, `Qbvh8.packUpdatedPrimVerts`, and `packTlasInstancesUpdateQbvh8Gpu`.
    - `src/gpu/rt_kernels.zig`: added pure-`f32`/`u32` Embree-conservative `quantizeAxisGpu` (zero `u8` arrays, packing 8 slots directly into `[qlo_lo, qlo_hi, qhi_lo, qhi_hi]`), `refitQbvh8NodeAt` (re-quantizes all 8 slots in place; transforms all valid child slots of each instance's BLAS root for tight rotated bounds), portable `refitQbvh8Level`, and native-only `refitQbvh8LevelPushed` (16-byte Vulkan push constants).
    - `src/raytracer.zig` & `examples/zimr_raytracer_v2/zimr_raytracer_v2.zig`: added shared `dispatchGpuRefitKernel` + `dispatchGpuQbvh8Refit`, wired dual `bvh2_refit_schedule` + `qbvh8_refit_schedule`, enabling `0 B` node upload GPU refit on **both `BVH2` and `QBVH8`** (145-instance Garden refits only **`39` `QBVH8` TLAS nodes** across 3–4 levels in one Vulkan push-constant batch vs. `289` `BVH2` nodes across 10 levels — **7.4× fewer nodes!**).
  - **Film-grade visual realism (strictly 8 GPU storage buffers, zero external deps):**
    - **32-bit octahedral smooth vertex normals:** added GPU-safe zero-trig `zm.encodeOctahedralNormal`/`decodeOctahedralNormal` (`unorm16x2`, `< 0.004°` max error) in `src/zimrmath.zig`, packed into 5-word `b_prim_meta` with bit 31 `tri_meta_smooth_bit` in `src/bvtree.zig`, populated analytically on Cornell spheres (`appendUvSphere`) and Garden tori (`buildTorusMesh`) and preserved from `z.Mesh.normals` in `src/draw3d.zig` (`trianglesFromMesh`) and `normalizeTrianglesToStage`; decoded with shadow-terminator-safe `geom_ff` ray offsets and reflection/refraction hemisphere guards in `resolveHitNormals` (`SmoothN[N]` toggle).
    - **Zero-extra-buffer 5×5 edge-aware bilateral denoiser:** embedded in `tonemapDisplay` (`19.2 KB` WGSL) using Reinhard tone-space color edge-stopping (`sigma_c = 0.22 / (1 + 0.03*(spp-1))`) reading only `b_accum`; slashes low-spp diffuse noise >4× while retaining >80% sharp step contrast and toggles live (`Denoise[D]`) without resetting accumulation.
    - **Zero-trig thin-lens Depth of Field:** bounded rejection `sampleUnitDisk` in `tracePathSample` reusing normalized `pixel_step_right`/`pixel_step_down` (`DoF[B]` toggle, `dof_focus_dist = cam.distance`).
  - **Verification & Tutorial Part IX:**
    - 99/99 unit tests pass across `test-zimrmath`, `test-spv2wgsl`, `test-bvtree`, and `test-raytracer-v2` (including new GPU `QBVH8` mesh+TLAS refit oracle parity, smooth octahedral normal interpolation, and bilateral denoiser tests); 100+ headless Vulkan frames with **0 validation errors/warnings** and verified `GPU<->CPU parity: PASS (diff 0/255)` across Cornell Showcase, 4-spp denoised A/B, shallow DoF, animated `QBVH8` Garden (`Refit: 39n [Push]`), and zero-scrollbar tiled `Video` HUD.
    - Tutorial Part IX (`src/notes/tutorials/raytracer-v2-tutorial.html`, Sections 9.1–9.4 + Figure 11 SVG + synced source folds, `0 drifted`).
- **P8.1 — Mobile-Safe WebGPU Compute Architecture (`device.lost` fix on Android Chrome, Dec 21, Complete):**
  - **Root causes of Android Chrome `device.lost`:** (1) `Pipe.initGpu` eagerly compiled all 7 WGSL pipelines synchronously in `init()` (`1.37 MB` in P7), spiking mobile shader-compiler RAM and stalling startup; (2) interactive `RT` mode submitted full-frame 6-bounce dispatches on every 60 Hz `rAF` without waiting for prior GPU completion (queue flooding + TDR watchdog); (3) default `.mirror` readback allocated an unused `18.4 MB` WASM heap mirror (`67 MB` native) even though GPU readbacks only use `requestRange`; (4) duplicated `.closest`/`.occluded` traversal + `64`-entry per-thread stack increased shader size and mobile private-memory pressure.
  - **Fixes across `zimr` + `zimr_raytracer_v2`:**
    - `src/compute_host.zig`: added `initGpuLazy` (`PipelinesMade.at_first_dispatch`) and `prepareKernel(comptime name)` (compiles ONE kernel at a time asynchronously via `createComputePipelineInBackground` on browsers, leaving unused shaders uncompiled; `pipelineOf` guards premature dispatch; `pipelineMakings` guards `.invalid` handles).
    - `src/gpu/rt_kernels.zig`: switched `config` to `.readback = .ranges, .staging_bytes = 4096` (**−18.4 MB WASM heap / −67 MB native**); made `query_kind` a warp-uniform runtime argument (eliminating the second copy of `traceBvh2Gpu`/`traceQbvh8Gpu` and the duplicated inline occluded loop); set `gpu_stack_capacity = 48` (`384 B/thread`, **−25% per-thread private stack**, verified `0` overflows on `Slats LOW`, `Cornell`, and `Garden`).
    - `src/raytracer.zig`: added `prepareGpuRefit` to lazily prepare the active refit kernel on demand.
    - `examples/zimr_raytracer_v2/zimr_raytracer_v2.zig`: switched to `Pipe.initGpuLazy` with sequential async compilation (`tonemapDisplay` `19.2 KB` → active render kernel `renderQbvh8` `180.4 KB`); added strict **1-submission-in-flight GPU pacing** on browsers (`stats_request != null` fence); added portrait/landscape `aspectMatchedResolution` (~`90k px`, 0 stretching), `128×128` TDR-safe interactive mobile RT sweeps (`≤ 16,384 px`/submission, 4 bounces), and a collapsible top-bar + bottom-drawer phone HUD while keeping desktop `424×534` untouched.
  - **Measured verification:** `renderQbvh8.wgsl` **`184,765 B` (`180.4 KB`, 3.75× smaller than P7)**, `renderBvh2.wgsl` **`177,910 B` (`173.7 KB`, 3.48× smaller)**, all 7 WGSL **`489,099 B` (`477.6 KB`, 2.81× smaller)**, **startup lazy compile = `199.6 KB` (6.72× less than P7)**, standalone release HTML = **`4.26 MB` (`4,472,035 B`)**; `12/12` `rt_kernels` tests + `bvtree` tests pass; headless Vulkan `37` frames across `Cornell`, `Slats LOW` (`Ovfl:0`), and `Garden` (`Refit: 47n [Push]`, `Ovfl:0`) with **`GPU<->CPU parity: PASS (diff 0/255)`** and **0 validation errors**; Tutorial §9.1 & §9.5 updated and `doc-sync` verified (`0 drifted`).
- **P8.2 — Register-Local Telemetry Batching, Low-Register Traversal & Adreno 7xx Pipeline Fix (Dec 21, Complete):**
  - **Root causes found on real Android Chrome (`qualcomm/adreno-7xx`):**
    1. **Mobile GPU runtime bottleneck (P8):** ~36 global `atomicAdd`/`atomicMax` instructions per pixel inside path bounces + shadow rays (~8.3M atomics/frame on `640×360`), plus loop-carried `world_trav` (96 B) and `active_inst` (80 B) burning 44 extra live registers per thread in `traceBvh2Gpu`/`traceQbvh8Gpu`.
    2. **Async pipeline diagnostics gap (`src/bridge.zig`):** `jsDeviceCreateComputePipelineInBackground` only logged `createComputePipelineAsync` rejections to `console.error` (never `window.__wzFail`), hiding mobile `GPUPipelineError` messages behind frame-loop asserts. Fixed permanently in `src/bridge.zig` to surface `[reason]`, GPU adapter info, device limits, and full `reason.message` onto `window.__wzFail`.
    3. **Qualcomm Adreno 7xx `CreateComputePipelines failed with VK_ERROR_UNKNOWN` (`[internal]`):** triggered by three new WGSL constructs in the 6,500-line trace kernel (`sampleUnitDisk` returning `array<f32, 2>` by value, nested `PathSampleResult`/`PixelStats` aggregate struct returns + struct phis across functions, and `var<workgroup>` + `workgroupBarrier()` inside the ray-tracing kernel).
  - **Fixes (`src/gpu/rt_kernels.zig`, `src/bridge.zig`):**
    - Replaced all inner-loop bounce/shadow global atomics with register-local `PixelStats` flushed once at pixel exit via `inline fn flushPixelStats` (zero inner-loop atomics, zero `workgroupBarrier()`, zero `var<workgroup>`, zero nested struct returns, zero `-> array<f32, 2>` — `sampleUnitDisk` is `inline` returning `Vec`, `tracePathSample`/`traceDirectOrDebug` return plain `Vec`). Combined with P8.1's `128×128` mobile tiles, cuts global atomic traffic per submission by **>100×** while staying 100% Adreno-safe.
    - Removed loop-carried `world_trav` and `active_inst` from `traceBvh2Gpu` and `traceQbvh8Gpu` (recomputing `bvh.TravRay.init(world_ray)` on BLAS exit and loading `loadGpuInstance(active_inst_idx)` only on instanced triangle hits) — freeing **44 live registers (−176 B/thread)** for higher mobile warp occupancy.
    - Extracted non-`inline` `traceDirectOrDebug` so the hot path-tracing entry never unions its register footprint with diagnostic views.
  - **Verified:** `renderQbvh8.wgsl` **`190,046 B` (`185.6 KB`, `wg=0`, `bar=0`, `arr_ret=0`, `0 /*?`)**, `renderBvh2.wgsl` **`182,138 B` (`177.9 KB`)**, all 7 portable WGSL **`498,628 B` (`486.9 KB`, `2.75×` smaller than P7)**, startup lazy compile **`209,636 B` (`204.7 KB`, `6.55×` less than P7)**, standalone release HTML **`4.28 MB` (`4,485,877 B`)**; `12/12` `rt_kernels` tests pass; headless Vulkan `Cornell` & `Garden` with `GPU<->CPU parity: PASS (diff 0/255)` and **0 validation errors**; Tutorial §3, §9.1 & §9.5 synced (`0 drifted`).
- **P8.3 — Mobile Speedup, Orientation-Safe Aspect Ratio, Scrollable Controls & Stateful Radio Buttons (Dec 21, Complete):**
  - **Mobile GPU throughput & submission pacing (`src/bvtree.zig`, `src/gpu/rt_kernels.zig`, `examples/zimr_raytracer_v2/zimr_raytracer_v2.zig`):**
    - `TravRay.initForMode(ray, mode)`: computes `WoopPrecalc.init` ONLY when `mode == .robust_woop`, skipping 144 lines of WGSL shear setup on every Plücker/Möller primary ray, shadow ray, bounce ray, and TLAS↔BLAS transition.
    - `intersectSlabDynamic`: single-hop flat branchless `vec4<f32>` SIMD slab returning plain `f32` (`slab_miss_t = -1e30` on miss, exact `dir==0` analytic select) — eliminates double call hops AND `?f32` optional-struct `undef`s while keeping `traceQbvh8Gpu` strictly smaller than working P8.2d (`1,764 L / 419 vars` vs `1,767 L / 420 vars`, avoiding Adreno 7xx QGLC `VK_ERROR_UNKNOWN` triggered when inlining the 153-line `?f32` slab into `traceQbvh8Gpu`).
    - Strided register-local telemetry (`Params.stats_stride_mask` + `flushPixelStats(stats, pixel_x, pixel_y)` without early `return;` inside `inline fn` so zero continuation state machines are emitted): flushes `stack_overflows` unconditionally across 100% of pixels while sampling the other 7 telemetry counters at 1/64 pixels on mobile (`stats_stride_mask = 63`, 1/16 on desktop GPU, exact `0` on CPU/tests) — **64× less L2 atomic contention** on `b_stats` with exact unbiased `avgNodeSteps`/`avgTriTests` ratios and zero `workgroupBarrier()`.
    - Single-pass command batching (`pipe.beginBatch(params)` + `dispatchActiveKernel` + `pipe.run("tonemapDisplay")` + `pipe.endBatch()`): halves WebGPU command encoders and `queue.submit` calls per tile.
    - Mobile RT budget tuned to `65,536 px` (`208×208` tiles -> **2 submissions per SPP instead of 8**, 4× fewer browser `mapAsync` sync stalls), `mobile_default_bounces = 3` (`2` while actively touch-orbiting), plus live per-submit `last_gpu_ms` readout on the HUD.
  - **Phone rotation, vertical scrollbar & stateful radio buttons (`examples/zimr_raytracer_v2/zimr_raytracer_v2.zig`):**
    - Latched `s.mobile_rt_mode` across portrait & landscape (`is_compact_ui = is_narrow or is_upright or vh < 480.0`) with live `vp_changed` / orientation detection (`mobile_last_vp_w/h`, `mobile_last_upright`) so rotating a phone immediately recomputes aspect-matched `render_w/h`, re-centers the camera, clears display, and resets accumulation with zero stretching.
    - Compact top status pill + viewport-clamped scrollable drawer in BOTH portrait (bottom sheet) and landscape (left sheet, `h = vh - 58`, `.no_resize = true`, `setNextWindowSizeConstraints`), plus desktop `setNextWindowSizeConstraints` so vertical scrollbars always engage cleanly whenever content exceeds viewport height.
    - Added `radioBtn(u, label, selected)` pushing bright accent blue (`button`/`button_hovered`/`button_active`) for selected options and muted dark slate for unselected options across Scene, Envelope, Integrator (`Path GI` / `Direct`), Tree, Quality, Math, and View groups so active choices remain unmistakably highlighted even after clicking/tapping away onto the viewport.
  - **Verified (P8.3b):** all 7 WGSLs = **`497,367 B` (`485.7 KB`)** (`renderQbvh8.wgsl` **`189,607 B` / `185.2 KB`**, `traceQbvh8Gpu = 1,764 L / 419 vars`, `undef=3`, `dead_ret=2`, `wg=0`, `bar=0`, `arr_ret=0`, `/*?=0` — strictly smaller than working P8.2d on every metric; `renderBvh2.wgsl` **`177.1 KB`**; startup lazy compile **`204.3 KB`**), standalone release HTML = **`4.28 MB` (`4,489,337 B`)**; `50/50` `bvtree` + `raytracer-v2` tests pass; headless Vulkan 33 frames across Cornell, Garden `QBVH8` Plücker, Garden `BVH2` Woop, and tiled `Video` with **`GPU<->CPU parity: PASS (diff 0/255)`**, `Ovfl:0 NaN:0`, and **0 Vulkan validation errors**; Tutorial §9.1 & §9.5 synced (`0 drifted`), full-tree `lint-check` passed.
- **P8.4 — Single-Call-Site Unified Trace Loop & Branchless `GpuSlabRay` (Qualcomm Adreno 7xx Root-Cause Fix, Dec 21, Complete):**
  - **Root cause proven via 10-variant `adreno_probe.html` on real Qualcomm Adreno 7xx:**
    - Bisect matrix (`qualcomm/adreno-7xx`) proved 100% that `Params` 224B (**PASS**, `9.35s`), strided atomics (**PASS**, `9.43s`), and branchless SIMD `intersectSlabDynamic` (**PASS**, `9.83s`) all compile cleanly, while adding the `if (mode == 2u)` branch inside `TravRay.initForMode` was the sole trigger of `VK_ERROR_UNKNOWN` (Row 3 **FAIL** vs Row 5 **PASS** `9.31s`).
    - Crucially, the bisect exposed WHY even passing shaders took **`9.3–9.8 s`** to compile and sat on a hair-trigger QGLC cliff: `renderQbvh8` had **5 separate call sites** to `dispatchTrace`/`traceQbvh8Gpu` (primary, indoor NEE, outdoor NEE, direct primary, direct shadow). When Adreno QGLC exhaustively inlined the call graph, it multiplied `traceQbvh8Gpu` **5×** — turning `185 KB` of WGSL into **`854.8 KB`** of mega-kernel IR (verified with `spirvopt -O`, which also failed QGLC in Row 9). Adding one branch inside `TravRay.initForMode` multiplied across 3 sites × 5 traversal copies (+15 CFG diamonds) and pushed `renderQbvh8` past QGLC's complexity/GPR cliff.
  - **Fixes (`src/gpu/rt_kernels.zig`):**
    - **`GpuSlabRay` (6-`Vec` branchless traversal state):** removed `WoopPrecalc` from loop-carried BVH traversal state (`traceBvh2Gpu` and `traceQbvh8Gpu`), freeing 6 more live scalar registers per thread (50 total freed vs P8.1) and making initialization 100% branchless. `WoopPrecalc.init(ray.dir)` now runs strictly inside `intersectTriangleDynamic`'s `.robust_woop` arm (exactly **1** call site in the entire shader; zero Woop cost for Plücker/Möller rays).
    - **Single-call-site unified `tracePathSample`:** merged `traceDirectOrDebug` into `tracePathSample` and deferred direct & NEE shadow rays via `pending_shadow` so the entire shader module contains **EXACTLY ONE (`1`) `dispatchTrace` call site** (and `1` call site each for `traceQbvh8Gpu`, `intersectSlabDynamic`, `intersectTriangleDynamic`, `WoopPrecalc.init`, and `resolveHitNormals`). Also removed the early return inside `inline fn sampleUnitDisk` to eliminate its SPIR-V continuation state machine.
  - **Measured verification (P8.4):**
    - Exhaustively inlined (`spirvopt -O`) `renderQbvh8`: **`314,966 B` (`307.6 KB`, `7,171 lines`, `1,214 vars`)** — down **−64.0% (`2.78×` smaller, −540 KB)** from P8.3b's **`854.8 KB`**!
    - `traceQbvh8Gpu` body: **`1,596 lines / 371 vars`** (down from `1,764 L / 419 vars`, **−48 vars**).
    - Emitted WGSL: `renderQbvh8.wgsl` **`184,311 B` (`180.0 KB`)**, `renderBvh2.wgsl` **`174,906 B` (`170.8 KB`)**, all 7 portable WGSL = **`485,459 B` (`474.1 KB`)**, startup lazy compile = **`203,862 B` (`199.1 KB`)** (`wg=0`, `bar=0`, `arr_ret=0`, `/*?=0`), standalone release HTML = **`4.26 MB` (`4,470,361 B`)**.
    - All `bvtree` + `raytracer-v2` unit tests pass; headless Vulkan 38 frames across Path GI Cornell, Direct + deferred shadows Cornell, Garden `QBVH8` Plücker, Garden `BVH2` Woop, and tiled `Video` with **`GPU<->CPU parity: PASS (diff 0/255)`**, `Ovfl:0 NaN:0`, and **0 Vulkan validation errors**.
- **P8.5 — Adreno 7xx `n=0` Miscompilation Fix: Pure-Path vs Lazy Debug Split, Single-Exit Traversal, Hoisted `TraceConfig` & Lane-Indexed `Axis.get` (Dec 21, Complete):**
  - **Root cause proven via `adreno_exec_probe.html` + `adreno_bisect_probe.html` on real Qualcomm Adreno 7xx (`qualcomm/adreno-7xx`):**
    - P8.4 compiled cleanly in `2.1 s` (down from `11.6 s`) with zero crash and ran at 60 fps (`17 ms`, `Spp 82`), but rendered solid indoor-miss `rgb(20, 24, 31)` (`h=0, n=0, t=0`) on Adreno 7xx while rendering the full Cornell Box identically on Linux Vulkan and Chrome WebGPU Dawn.
    - `adreno_exec_probe.html` ruled out slab math, triangle math, `beginBatch` 1-pass barriers, and `vec4<bool>` select (even `BVH2` returned `n=0`, which is unreachable unless `node_count == 0` or QGLC miscompiles `dispatchTrace` inside the unified 1,882-line / 358-var / 259-phi / depth-16 `tracePathSample` loop).
    - `adreno_bisect_probe.html` pinned it down: calling `traceQbvh8Gpu`/`traceBvh2Gpu` directly (`304 ms` / `299 ms`, **HIT**), running minimal 1-ray `tracePathSample` (`368 ms`, **HIT**), eliminating the early `if (node_count == 0) return` in `traceQbvh8Gpu` (`951 ms`, **HIT**), or reading `P.field_36` through a side-effecting `atomicAdd` (`916 ms`, **HIT**) all restored exact `h=1, n=1, t=1`, while trimming `Params` shifted the clobbered uniform from `node_count` (`n=0`) to `tlas_enabled` (`n=1, t=0`) — textbook QGLC uniform/register-allocator miscompilation triggered by the oversized unified `tracePathSample` loop combined with early returns and repeated `Params` loads inside `dispatchTrace`.
    - Separately, replacing `Axis.get`'s `switch` with direct 4-float array lane indexing (`const lanes: [4]f32 = v; return lanes[@backingInt(self)];`) eliminated 14 `switch` blocks from Woop (`15 -> 1` in `renderQbvh8.wgsl`), cutting Adreno compile time to **`0.9–1.2 s`** (nearly 10× faster than P8.2d's `11.6 s`) and Chrome SwiftShader compile from **`>120 s`** to **`3.9 s`**.
  - **Clean architectural fixes (`src/bvtree.zig`, `src/gpu/rt_kernels.zig`, `build.zig`, `examples/zimr_raytracer_v2/zimr_raytracer_v2.zig`):**
    - Split direct lighting + 6 diagnostic views into dedicated lazy kernels (`renderBvh2Debug` / `renderQbvh8Debug`, `119.5 KB` / `128.7 KB`, compiled on demand only when switching away from Path GI Shaded), leaving `renderBvh2` / `renderQbvh8` as pure Monte Carlo path tracers.
    - Extracted BSDF + NEE + Russian Roulette bounce evaluation into a zero-loop leaf helper `shadePathHit` returning `BounceStep`, slashing `tracePathSample` from **`1,882 L / 358 vars / 259 phis / depth 16`** to **`881 L / 172 vars / 126 phis / depth 9`** (smaller and shallower than working P8.2d's `1,356 L / 240 vars / 158 phis / depth 12`).
    - Made `traceBvh2Gpu` and `traceQbvh8Gpu` 100% single-exit (zero early returns inside traversal) and hoisted loop-invariant uniforms once into `TraceConfig.load()` before the bounce loop so `dispatchTrace` performs zero uniform reads per bounce.
  - **Measured verification (P8.5):**
    - `renderQbvh8.wgsl` = **`165,760 B` (`161.9 KB`, 4.18× smaller than P7)**, `renderBvh2.wgsl` = **`156,378 B` (`152.7 KB`, 3.96× smaller)**, exhaustively inlined (`spirvopt -O`) `renderQbvh8` = **`276,324 B` (`269.8 KB`, 3.17× smaller / −68.4% vs P8.3b)**, startup lazy compile = **`185,584 B` (`181.2 KB`, 7.40× less than P7)**, standalone release HTML = **`4.56 MB` (`4,778,402 B`)**.
    - Chrome WebGPU end-to-end on unmodified standalone HTML at `412×860`: `tonemapDisplay` `231 ms`, full unmodified `renderQbvh8` (with Woop!) `3,946 ms`, Cornell Box rendered cleanly (`R=0..254`, `92,176:[187,181,167]`, `STATS=[849,3959,2561,326,0,0,548,15,23,0]`).
    - `50/50` `bvtree` + `raytracer-v2` unit tests pass; headless Vulkan 5-scene verification (`p8_5_verify.zon`) + full `doc-folds`/`doc-pages`/`doc-sync` (`0 drifted`) + full-tree `lint-check`.
- **P8.6 — Wavefront Path Tracer (Laine, Karras & Aila HPG 2013) — Permanent Adreno 7xx Fix Inside Strictly 8 Storage Buffers (Dec 22, Complete):**
  - **Decisive real-scene proof via 12-row `adreno_p85_probe.html` on real Qualcomm Adreno 7xx (`qualcomm/adreno-7xx`):**
    - Real Cornell Showcase (`3,716t`) + 145-instance Garden (`48,320` eff tris) probe proved that **ANY** megakernel placing `traceBvh2Gpu`/`traceQbvh8Gpu` inside an outer loop (even a 2-iteration `while (need_primary or pending_shadow)` loop in Row 2, or classic 2-call loops in Rows 10–11, or `spirvopt`-off megakernels in Rows 8–9 where `BVH2` corrupted to `sh=8.6M`) hits unstable QGLC miscompilation.
    - By contrast, **Rows 4 & 5 (`PRIMARY-ONLY BVH2` 100.0 KB / `PRIMARY-ONLY QBVH8` 109.2 KB, 1 ray per thread, ZERO outer loop)** compiled in **`398 ms` / `384 ms`** and produced **100.000% BIT-EXACT** hit/node/tri counts to CPU on BOTH Cornell (`h=1156 n=13245/4059 t=2961/2758 ovf=0`) AND 145-instance Garden (`h=1135 n=43565/12373 t=6137/5395 ovf=0`)!
  - **Clean Wavefront architecture (`src/gpu/rt_kernels.zig`, `src/raytracer.zig`, `examples/zimr_raytracer_v2/zimr_raytracer_v2.zig`, `build.zig`):**
    - Decomposed the megakernel into 5 lean, loop-free stages (13 portable kernels total, strictly **8 GPU storage buffers**, **zero `f32↔u32` bitcasts**):
      1. `wfInitRays` (`19.6 KB`): primary camera ray + jitter + thin-lens DoF + RNG/state init.
      2. `wfTraceBvh2` (`81.7 KB`) / `wfTraceQbvh8` (`88.1 KB`): comptime `.closest` single-ray traversal (even smaller than proven-exact Rows 4–5!).
      3. `wfShadeBounce` (`54.2 KB`) / lazy `wfShadeDebug` (`34.6 KB`): all 4 physical BSDFs + NEE + RR (or Direct + 6 debug views) with zero BVH traversal or stack arrays.
      4. `wfShadowBvh2` (`68.2 KB`) / `wfShadowQbvh8` (`72.1 KB`): comptime `.occluded` single-ray shadow traversal (no sorting, no normal transforms, immediate early exit).
      5. `wfAccumulate` (`10.2 KB`): NaN/Inf sanitizer + firefly clamp + per-pixel `.w` accumulation.
    - **Zero-extra-buffer, zero-bitcast state layout:** per-tile float state (`8 × Vec`/pixel) lives in `Buffers.accum[P.wf_vec_base + id * 8]` and per-tile integer state (`8 × u32`/pixel, including `tri_index`, `instance_idx = 0xFFFFFFFF`, RNG, and packed flags/bounce depth) lives in `Buffers.display[P.wf_u32_base + id * 8]` (`wf_max_tile_pixels = 65,536` web / `131,072` desktop; `P.wf_vec_base`/`wf_u32_base` passed in `Params` so shader indices always match host tier allocations).
    - **Single-batch host orchestration (`src/raytracer.zig`):** `prepareWavefrontKernels`, `dispatchWavefrontSample` (records ALL stages & bounces inside ONE `Pipe.beginBatch`..`Pipe.endBatch` compute pass), `dispatchWavefrontTile`, and `dispatchWavefrontFrame` (auto-tiles large desktop frames and runs one full-frame `tonemapDisplay` so 5×5 denoising stays seamless across tile edges).
  - **Measured verification (P8.6):**
    - Peak single shader dropped **7.86×** vs P7 (`692 KB → 88.1 KB`); all 13 portable WGSL total **`551.7 KB`** (`2.43×` smaller than P7's `1.37 MB`); startup Path `QBVH8` compile (6 compact stages, 1 at a time async) = **`263.2 KB`**; standalone release WebGPU HTML = **`4.40 MB` (`4,510.3 KB`, −268 KB vs P8.5)**.
    - **13/13** portable WGSL pipelines validated in Chrome Dawn/Tint (`0` errors, `0 /*?`, `8` storage + `1` uniform each); unmodified standalone HTML verified in Chrome WebGPU mobile portrait (`412×860`, `16 spp` Cornell Box GI, `0` errors).
    - `12/12` `bvtree` + `raytracer-v2` unit tests pass; headless Linux Vulkan (`p8_6_verify.zon`, 38 frames across Cornell Path GI, Cornell Direct, Garden `QBVH8` Plücker, Garden `BVH2` Woop, and tiled `Video`) passed with **0 validation errors/warnings** and **`GPU<->CPU parity: PASS (diff 0/255)`** on every render.
    - Tutorial §3.4, §4.4–4.5, §7.3–7.4, §8.3, §9.1, §9.4–9.5 updated for Wavefront Path Tracing + `doc-folds`/`doc-pages`/`doc-sync` (`0 drifted`) + full-tree `lint-check`.
- **P9 — Firefly-Free Sampling (R2 QMC, Veach MIS, Zero-Trig Heitz GGX VNDF) & G-Buffer-Guided Multi-Scale SVGF À-Trous Wavelet Denoiser (Dec 22, Complete):**
  - **Root cause of surviving white firefly dots on Simon's Adreno 7xx phone (`Screenshot_20261222_111942_Chrome.jpg`):** (1) indirect diffuse→specular→light caustic paths (`block -> chrome/glass sphere -> 14.0 lamp`) injected high-energy spikes into low-spp diffuse pixels; (2) a color-only 5×5 bilateral filter assigns near-zero weight to all 24 clean neighbors around an isolated firefly while giving the firefly self-weight `1.0`, preserving every white dot intact as if it were a sharp edge.
  - **Sampling upgrades (`src/gpu/rt_kernels.zig`):**
    - **Cranley-Patterson R2 QMC (`r2Sample`):** zero-LUT, zero-trig 2D plastic-constant low-discrepancy sequence for subpixel AA (`wfInitRays`) and bounce-0 indoor area-light sampling (`wfShadeBounce`).
    - **Veach (1995) Power-Heuristic MIS (`misPowerWeight`, $\beta = 2$):** carries `prev_bsdf_pdf` across bounces in `wf_vec_throughput.w` (zero extra memory) and combines NEE + BSDF area-light hits cleanly on both diffuse and rough metal.
    - **Zero-trig Heitz (2018) GGX VNDF metal (`sampleGgxVndfWorld`):** uses Duff et al. (2017) branchless ONB, `sampleUnitDisk`, Schlick conductor Fresnel, and exact height-correlated Smith `G2/G1 = (1 + lv) / (1 + lv + ll)` (exact mirror below `roughness = 0.02`, explicit MIS GGX NEE above `roughness = 0.05`).
    - **Tiered indirect caustic clamping:** keeps primary emitters unclipped and direct bounce-1 mirror/glass lamp reflections vibrant (`firefly_clamp = 6.0`) while capping deeper indirect diffuse→specular spikes at `0.5 * firefly_clamp`.
  - **G-buffer-guided SVGF À-Trous wavelet denoiser — strictly 8 GPU storage buffers, zero `f32↔u32` bitcasts (`src/gpu/rt_kernels.zig`, `src/raytracer.zig`, `examples/zimr_raytracer_v2/zimr_raytracer_v2.zig`, `build.zig`):**
    - **Sample-1 locked 3-word persistent G-buffer** (`oct_normal`, `ordered_depth`, `albedo_rgb8 | mat_kind<<24`) stored in `Buffers.display[P.gbuf_base + px * 3]`, locked on sample 1 with a tiny uniform sub-pixel offset `(0.00137, -0.00193)` so silhouette edges stay laser-straight with zero teeth and zero rational-seam ties between `BVH2` and `QBVH8`.
    - **Zero-cost `denoise_ping` aliasing:** aliases `P.wf_vec_base` (`wf_vec_pool >= max_pixels`) after `wfAccumulate` completes, paired with `denoise_pong` in the tail of `Buffers.accum`.
    - **`wfDenoisePrefilter` (`30.4 KB` WGSL):** 3×3 same-surface top-3 luminance tracker (`max1 >= max2 >= max3` filtered by `kind`, `dot >= 0.85`, relative depth `<= 12%`) with hue-preserving clamp (`1.25 * max3 + 0.035` diffuse, `1.45 * max2 + 0.05` specular, untouched emitters/sky) killing isolated AND paired fireflies, plus local variance estimation and diffuse albedo demodulation.
    - **`wfDenoiseAtrous` (`28.1 KB` WGSL):** 3-pass multi-scale wavelet filter (`step = 1, 2, 4` → 15×15 effective diffuse footprint; capped at `step = 1` on metal/glass to keep reflections & refractions razor-sharp) with `n·n^64` normal stopping (6 squarings), relative depth stopping, and display-scale Reinhard RGB variance stopping with per-stride + per-spp taper.
    - **`tonemapDisplay` (`13.5 KB` WGSL):** lean diffuse albedo re-modulation + exposure + ACES + IEC sRGB; `dispatchDenoiseAndTonemap` wired across RT, per-pass mobile RT, per-pass Video/Still (before `requestPngExport`), and live `Denoise[D]`/`Exposure` toggles.
    - **Default-on SVGF + `.accum` GPU↔CPU parity:** `enable_denoise` defaults to `true` on both desktop and mobile while `ParityProbe` reads raw HDR `.accum` directly, verifying `GPU<->CPU parity: PASS (diff 0/255)` automatically on frame 1 even with SVGF active.
  - **Measured verification (P9):**
    - **15/15** portable WGSL pipelines validated in Chrome Dawn/Tint (`0` errors, `Stg=8`, `0 /*?`, `wfTraceBvh2 = 82.5 KB`, `wfTraceQbvh8 = 89.7 KB`, `wfShadeBounce = 93.9 KB`, `wfDenoisePrefilter = 30.4 KB`, `wfDenoiseAtrous = 28.1 KB`, `tonemapDisplay = 13.5 KB`, total 15 WGSL = **`656.8 KB`**, startup lazy compile = **`360.7 KB`** across 8 stages, standalone release HTML = **`4.57 MB` / `4,792,514 B`**).
    - Chrome WebGPU mobile portrait (`412×860`, unmodified standalone HTML): `6 spp` SVGF Cornell Box rendered cleanly with laser-straight edges, zero white dots, and `0` console errors.
    - **14/14** `rt_kernels` + `bvtree` unit tests pass (including new SVGF sharp-edge, isolated/paired firefly rejection, and Veach MIS / R2 QMC / GGX VNDF furnace energy conservation tests); headless Linux Vulkan (`p9_verify.zon`, 55 frames across Cornell denoised/raw, Garden `QBVH8` GGX, and completed `4/32 spp` tiled Video) passed with **0 validation errors/warnings**, zero tile seams, and **`GPU<->CPU parity: PASS (diff 0/255)`**.
    - Tutorial §7.3, §9.1, §9.4–9.5 updated + `doc-folds`/`doc-pages`/`doc-sync` (`0 drifted`) + full-tree `lint-check`.
- **P10 — Real-World Textured PBR & Volumetric Glass Showcase Scenes (`DamagedHelmet`, `AnisotropyBarnLamp`, `Stanford Bunny`, `DragonAttenuation`) + `z.http_fetch` Lazy Asset Loader (Dec 22, Complete):**
  - **Engine & Codec Upgrades (`src/codecs.zig`, `src/bvtree.zig`, `src/gpu/rt_kernels.zig`, `src/raytracer.zig`, `src/bridge.zig`, `src/web.zig`, `src/zimr.zig`):**
    - **`codecs.gltf`:** added `Node.matrix`, root `scenes[]`, `doubleSided`, and ray-tracing material extensions (`KHR_materials_transmission`, `KHR_materials_ior`, `KHR_materials_volume`, `KHR_materials_emissive_strength`) with dedicated parser unit test.
    - **`bvtree`:** expanded `tri_meta_words` from `5` to power-of-two `8` words adding per-triangle tile-shifted signed Q4.11 vertex UVs (`packUvQ16`/`unpackUvQ16`, zero float bitcasts, `tri_meta_uv_bit`) and `synthesizeSmoothNormals` area-weighted vertex normal synthesis.
    - **`rt_kernels` (strictly 8 GPU storage buffers preserved):** scaled scene tiers to `140,000` tris + `1024×1024` RGBA8 2D texture atlas on WebGPU and `600,000` tris + `2048×2048` atlas on native desktop (appended to `Buffers.prim_meta` tail with dynamic `P.tex_atlas_base`/`P.tex_atlas_width` passed in `Params` so one SPIR-V shader serves both tiers cleanly); expanded `Material` to `7` vec4s adding `material_principled` (unified into existing GGX VNDF + Lambertian bounce arms via stochastic Fresnel), bilinear border-clamped `sampleAtlasBilinear`, Beer-Lambert volumetric glass absorption (`Material.volumetricGlass`, `exp(-sigma_a * t)` on dielectric exit), and `light_studio` softbox cyclorama lighting.
    - **`raytracer`:** added `LoadedScene`, shelf-packing `AtlasPacker` (auto box-halving oversized maps to `512px` web / `1024px` desktop), and full glTF scene-graph + OBJ + STL `loadSceneFromBytes` (with `normalizeToStage` rescaling volumetric `sigma_a /= scale` automatically).
    - **`z.http_fetch` (`src/bridge.zig`, `src/web.zig`, `src/zimr.zig`):** added non-blocking copy-out binary URL fetcher mirroring `web.storage` so browser gallery apps lazily fetch large assets (e.g. `dragon_attenuation.glb`) without bloating offline standalone HTML.
  - **Curated Showcase Assets (`assets/assets.zon`, `build.zig`, `examples/zimr_raytracer_v2/zimr_raytracer_v2.zig`):**
    - Baked `damaged_helmet_rt` (`810 KB`, 15.5k tris, 5 PBR maps + glowing HUD visor) and `barn_lamp_rt` (`1.18 MB`, 10.2k tris, CC-BY-4.0 Wayfair/Eric Chadwick, brushed copper + refractive glass bulb + 25× tungsten filament) via `tools/bake_model.zig` (`512px`, q85), paired with embedded `bunny.obj` (`69.5k` tris, carved Jade Beer-Lambert glass with live `Mat:` preset cycler) and lazy-loaded `dragon_attenuation.glb` (`135k` tris, Stanford/McGuire/Adobe CC0, Amber-Ruby Beer-Lambert glass dragon + checkered cloth — read from disk natively, fetched via `z.http_fetch` in web gallery).
  - **Measured verification (P10):**
    - **Native Vulkan headless (`800×450`, 25 spp, 0 validation errors, `Ovfl:0 NaN:0`):**
      - `Cornell`: `QBVH8 754n / 70.7 KB`, `Trace 2.8n 1.8t`, **`GPU<->CPU parity: PASS (diff 0/255)`**
      - `DamagedHelmet` (`15.5k` tris): `QBVH8 2,280n / 213.8 KB` (vs `BVH2 15,591n / 487.2 KB`), `Trace 3.0n 2.2t`, **`GPU<->CPU parity: PASS (diff 0/255)`**
      - `AnisotropyBarnLamp` (`10.2k` tris): `QBVH8 1,498n / 140.4 KB` (vs `BVH2 9,575n / 299.2 KB`), `Trace 1.8n 2.7t`, **`GPU<->CPU parity: PASS (diff 0/255)`**
      - `Stanford Bunny` (`69.5k` tris, 10 bounces Jade): `QBVH8 13,751n / 1,289.2 KB` (vs `BVH2 75,165n / 2,348.9 KB`), `Trace 4.4n 1.9t`, **`GPU<->CPU parity: PASS (diff 0/255)`**
      - `DragonAttenuation` (`135.0k` tris, 10 bounces Amber): `QBVH8 21,780n / 2,041.9 KB` (vs `BVH2 147,357n / 4,604.9 KB`), `Trace 6.3n 2.8t`, **`GPU<->CPU parity: PASS (diff 0/255)`**
    - **WebGPU & Chrome Dawn:** **15/15** WGSL kernels validated (`Stg=8`, `0 /*?`, `0` errors; `wfShadeBounce = 126.5 KB`, `wfTraceQbvh8 = 92.6 KB`); `6.8 MB` WASM / `11 MB` standalone HTML (loaded in `0.57 s`); mobile portrait (`412×860`) verified visually across Cornell, DamagedHelmet, BarnLamp, and Stanford Bunny (`0` errors); served web gallery verified lazy `z.http_fetch` of 6.2 MB `dragon_attenuation.glb` (`135k` tris) with **`GPU<->CPU parity: PASS (diff 0/255)`** and `0` console errors.





