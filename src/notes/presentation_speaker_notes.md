# zimr — Companion Speaker Script (16-Slide Cut)

*An independent slide-by-slide spoken companion for [presentation.html](https://simonclavet.github.io/zimr/presentation.html) (`src/web/presentation.html`).*
*Runtime: ~22–28 minutes + live Q&A (tight, high-momentum, zero filler).*

---

## Stage Setup

- **Browser:** Open `zimr_presentation.html` in Chrome (113+), Edge, Safari 26+, or Firefox 141+ with WebGPU enabled, fullscreen (`F11`).
- **Offline fallback:** Drop `zimr_presentation.html` into `zig-out/web/` and run `zig build serve-only` (`127.0.0.1:8080`) — it auto-detects `./zimr.js` and runs 100% offline. Otherwise it streams live demos from `https://simonclavet.github.io/zimr/`. You can also flip local/live inside `G`.
- **After interacting with a live demo:** Clicking inside a WebGPU canvas gives the iframe keyboard focus. Click `›` in the bottom-right corner — or click the left text rail and hit `→` / `Space` — to advance.
- **Second screen (optional):** Press `P` for a synced Presenter Window with timer & short cues, or read this script independently on a phone/tablet.

---

## Slide 1 — `zimr`
**Time:** 0:25

> Hi everyone, I'm Simon Clavet. Today I want to show you **zimr** — an engine I've been building that asks a simple question: what happens if you stop wrapping C and C++ libraries in Zig, and just delete C and C++ from the entire stack?
>
> Everything in those thumbnails along the bottom is pure Zig, zero external dependencies, running live in the browser on WebGPU — and we're going to run them live inside these slides.

---

## Slide 2 — We don't need C or C++ anymore
**Time:** 2:00

> If you write a game engine in Zig today, the default advice is still: write your gameplay in Zig, then link C and C++ for all the hard parts. SDL or GLFW for windowing. raylib for drawing. Dear ImGui for UI. Box2D or Jolt for physics. MuJoCo for robotics. Embree for ray tracing. Khronos `spirv-opt` and Tint for shaders. Emscripten and CMake to get it onto the web.
>
> **We don't need any of them anymore.**
>
> Every single thing crossed out on the left is gone — zero `link_libc`, zero `link_libcpp`, zero C bindings, zero foreign build systems. Everything on the right is pure Zig in one repository: 1.12 million lines of Zig, 351 live demos, nearly 5,700 tests, and zero external dependencies.
>
> Quick honest context on *how* this exists: the name stands for **Zig, ImGui, Raylib**, because I started by porting those two libraries I love. I spend most of my free time on this — mostly **on my phone**, commuting to work and watching TV, directing AI agents for $150 a month, which is a number I'm comfortable defending when my wife asks about it.
>
> You're totally welcome to call it slop. For me, porting code I *almost* understand into Zig — and having the AI write illustrated tutorials about it against my own source — is how I actually understand these systems. And more importantly for everyone here: it proves what one language and one compiler can carry on its own now.

---

## Slide 3 — One monorepo. Zero dependencies.
**Time:** 1:45

> Look at `build.zig.zon`: `.dependencies = .{}`. Literally empty. The **only** dependency to build the entire project is `zig` itself.
>
> Five reasons a zero-dependency monorepo works so well in Zig specifically:
>
> **First, zero FFI boundary.** There's no C ABI translation layer, no two memory allocators fighting each other, no five incompatible `vec3` structs. Physics, robots, ray tracing, neural networks, and GPU shaders all share one `zimrmath` library.
>
> **Second, four compiler backends in one binary.** We aren't just using Zig as a better C — we're hitting `wasm32-wasi`, Zig's self-hosted `spirv32-vulkan`, Zig's C backend `-ofmt=c`, and native codegen all from the same `build.zig`.
>
> **Third, lazy compilation.** Even inside a 1.1-million-line repo, Zig only analyzes what you reach. Hello World compiles down to **0.2 megabytes of WebAssembly**.
>
> **Fourth, pre-1.0 Zig moves fast.** If you pull in 20 packages, a compiler bump breaks half your dependency graph while you wait on maintainers. In one monorepo, I bump Zig once, fix the tree in a single commit, and everything stays green.
>
> **Fifth, AI changes build-vs-buy.** Historically, maintaining your own ImGui, Box2D, Jolt, MuJoCo, Embree, and `spirv-opt` was impossible for one person. Today, owning a clean pure-Zig stack under strict automated tests is actually *less friction* than gluing fifteen C++ build systems together.

---

## Slide 4 — One compiler → WebGPU & Vulkan
**Time:** 2:00

> Here's the compilation pipeline — and honestly, if you like compilers, this is the fun slide.
>
> A browser only understands three things: **WebAssembly**, **WGSL**, and **JavaScript**. We write **zero** hand-written WGSL and **zero** hand-written JavaScript.
>
> - **Left column:** The app and engine compile via `wasm32-wasi` — giving us Zig's standard library without Emscripten or libc.
> - **Middle column:** Every vertex, fragment, and compute shader is written in Zig and compiled with Zig's **self-hosted SPIR-V backend** (`spirv32-vulkan -fno-llvm -fno-lld`). Compute kernels then run through `spirvopt` — a 51,600-line single-file Zig port of Khronos's `spirv-opt` aiming for byte-for-byte parity — and then `spv2wgsl` (13,400 lines) reconstructs structured WGSL at build time. Zero transpiler ships in the WASM.
> - **Right column:** I really don't want to write JavaScript. So our browser host (`bridge.zig`), Web Workers, AudioWorklet glue, and even `readme.html`'s demo loader are written in Zig, compiled with **Zig's own C backend (`-ofmt=c`)**, and fed into our 11,600-line `c2js` transpiler.
> - **And natively on Windows, Linux, and headless CI?** Shorter still: native machine code plus raw SPIR-V straight into Vulkan through `wgpu_vulkan.zig`, which implements the exact same WebGPU handle ABI and guarantees (timeline semaphore, deferred destroy, barrier ordering). So WebGPU is the engine's single portable GPU contract everywhere.

---

## Slide 5 — Shaders are just Zig
**Time:** 2:00

> Let's look at an actual Zig shader running live on WebGPU right now — this is our toon-shaded bunny (`cel_shading`).
>
> Top left is `cel_fs_io.zig`. The shader's interpolated inputs, uniform buffer, and outputs are **plain Zig structs**. No GLSL preprocessor, no WGSL binding boilerplate. Because the CPU host imports the exact same struct, `@sizeOf` and `@offsetOf` derive every buffer size and uniform layout at compile time — host and shader literally cannot drift.
>
> Bottom left is `cel_fs.zig`. `shaderMain` is just an ordinary Zig function importing `zm` — the exact same math library the CPU engine uses. Notice the single line at the bottom: `comptime { _ = shader_externs.installSpirvEntry(shaderMain); }`. When compiling for `spirv32-vulkan`, that emits the `@extern` resource decorations and SPIR-V entry point. When imported on the CPU, `shaderMain` is just a callable Zig function.
>
> And look at the bind-group rule at the bottom: because WebGPU rejects colliding `(group, binding)` slots between separately compiled vertex and fragment modules, we segregate bind groups by stage — **Group 0** is vertex uniforms, **Group 1** is texture+sampler pairs, **Group 2** is fragment uniforms. Collision is structurally impossible, for any shader.

**Demo cue:**
- Point at `cel_shading` running live (inverted-hull ink outline + quantized Lambert bands).
- *(Optional, 15s)* Tap tab **2 (`bone_socket`)** for rigged glTF skinning or tab **3 (`shapes_gallery`)** for parametric Klein bottle / knot written in turns (`sinTurns`, no bare `sin`).

---

## Slide 6 — One shader, three machines: GPU · CPU · Comptime
**Time:** 2:30

> Now here is the payoff of writing shaders in Zig — and to my knowledge, this is only possible in Zig.
>
> That Damaged Helmet is drawn by **one PBR `shaderMain`** executing on **three machines at the exact same time**:
> - **Right of the split line:** WebGPU — Zig → SPIR-V → WGSL.
> - **Left of the split line:** the CPU — that exact same `shaderMain` running per vertex and per pixel inside our pure-Zig software rasterizer.
> - **And the small inset in the corner:** look at the code on the left. `@setEvalBranchQuota(2_000_000_000)`. The **Zig compiler itself** executed the PBR vertex and fragment shaders at **`comptime`** and baked the rendered pixels straight into a constant array in the binary.
>
> Beyond being ridiculous fun, this completely changes graphics debugging. You never debug a broken shader by squinting at pink pixels again — you put a breakpoint in your actual shader on the CPU, and you diff GPU pixels against the CPU automatically in tests.

**Demo cue:**
- Drag to orbit the helmet; move pointer left/right to sweep the CPU | GPU split line; point out the comptime inset in the corner.
- *(Optional, 20s)* Hit `2` (`mandel_sidebyside`) or `3` (`rt_sidebyside` — a full glass/metal path tracer running on GPU, CPU, and comptime!).

---

## Slide 7 — WebGPU Compute: one function, four machines
**Time:** 1:30

> Same idea for WebGPU compute and multithreading.
>
> Look at `escape()` on the left — ten lines of completely boring Zig. No `__device__`, no `#pragma`, no `[numthreads]`, no separate language.
>
> One `p.run(...)` call dispatches that exact function four ways:
> 1. **Comptime**, baked into the binary;
> 2. **Main thread CPU** — watch the frame-gap strip spike and hitch the page;
> 3. **Web Worker** (a freestanding zero-import WASM module, or OS thread natively) — work isn't faster, it's *elsewhere*, so the frame stays locked at 60 fps;
> 4. **WebGPU compute** — across thousands of GPU invocations.
>
> And the `z.Compute(M)` wrapper derives every storage buffer size and offset from `M.Buffers` and `M.Params` at compile time.

**Demo cue:**
- Click CPU → Worker → GPU in `four_ways` and point at the frame-gap monitor stabilizing.

---

## Slide 8 — Embree on WebGPU Compute (No C++ Embree)
**Time:** 2:00

> Let's push Zig shaders and WebGPU compute onto something genuinely heavy: **Intel Embree**, ported to pure Zig (`z.bvtree`) and compiled to WebGPU compute kernels.
>
> Both 2-wide **BVH2** and 8-wide byte-quantized **QBVH8** nodes. All four Embree builders: **LOW** (Morton LBVH), **MEDIUM** (SAH), **HIGH** (16-bin spatial splits that clip straddling triangles), and in-place **REFIT**, plus two-level **TLAS/BLAS** instancing.
>
> Triangle tests are **watertight** so rays never slip through shared edges. And Zig's `comptime` shines right inside the GPU kernel: `node_format` (`BVH2` vs `QBVH8`) and `query_kind` (`closest` vs `occluded`) are `comptime` parameters, so each wavefront pass compiles into one tight branchless loop.
>
> And the panel can switch to the CPU twin — the exact same Zig kernel — and verify the GPU's pixels live.

**Demo cue:**
- Orbit `zimr_raytracer_v2`; toggle **"Nodes"** in its panel to show the BVH traversal heatmap.
- *(Optional, 15s)* Hit `2` (`forest_light`) to show live multi-bounce voxel global illumination (sun, sky, flickering campfire).

---

## Slide 9 — WebGPU Compute: 65k Fluids, River Rapids & Particle Life
**Time:** 2:00

> Another heavy WebGPU compute workload — and a personal one. Back in 2005, Philippe Beaudoin, Pierre Poulin, and I published a paper on viscoelastic fluids using **double-density relaxation**.
>
> Here it is twenty years later in pure Zig on WebGPU compute: **65,532 3D particles**, workgroup prefix sums (`k.group`), deterministic 3D spatial sorting, packed 8-bit voxel canyon SDFs, back-to-front translucent depth sorting, and a two-way GPU-coupled floating cedar raft with zero CPU readback — all engineered to fit inside **WebGPU's guaranteed 8-storage-buffer floor** and hold **60 fps on phones**.
>
> And reusing that exact same sorted spatial grid gave us **65,536-particle Particle Life** from literally three lines of Zig (`pullAt`) — cells, worms, and 3D particle ships emerging from 36 numbers.

**Demo cue:**
- `Shift+drag` to stir the 3D tank, hit `M` for honey/mercury, then hit `5` for **River Rapids** and paddle the raft with `WASD`.
- Hit `2` (`particle_life`) or `3` (`particle_life_3d`) for 15 seconds — drag particles and click **new rules**.

---

## Slide 10 — Dear ImGui & ImPlot: zero C++
**Time:** 1:15

> Moving through the rest of the C/C++ giants we deleted: **`src/ui.zig`** is 48,000 lines of pure Zig — a genuine rewrite of Dear ImGui, not C bindings.
>
> Windows, FNV-1a ID stack, tables, docking, drag-and-drop, text editing, no global state (everything lives on `UiContext` + a reset-per-frame arena with a hard ceiling), and options structs instead of bitflag soups.
>
> Backed by **709 tests**, including tests that rasterize entire UI windows on the CPU and diff them pixel-by-pixel. Plus **ImPlot** and **ImPlot3D** rendered directly into the exact same draw lists.

**Demo cue:**
- Click two tabs in `ui_full_showcase`; briefly tap `2` (`ImPlot`) or `3` (`ImPlot3D`) to spin a 3D surface.

---

## Slide 11 — Box2D v3 & Jolt: zero C/C++ physics
**Time:** 1:30

> People assume big physics engines are where you give up and link C++. We didn't.
>
> On the left is **Box2D 3.1** (`zimrphysics2d`) — Erin Catto's TGS-Soft solver, constraint-graph coloring, and 4-wide SIMD contact solver using Zig's first-class `@Vector(4, f32)`, lowering directly to SSE natively and `wasm128` in the browser, with all 137 of Box2D's sample scenes.
>
> On the right is **Jolt** (`zimrphysics`) — 3D rigid bodies, GJK/EPA, deterministic sequential impulse, sleeping islands, and Jolt's swept-capsule character controller.
>
> Both store bodies directly in zimr's own `entities.zig` ECS, and a `comptime` assertion (`assertParallelEngines`) guarantees their shared APIs never drift.

**Demo cue:**
- Point at the same 10 boxes falling in 2D vs 3D.
- Hit `2` (`FPS Playground`) — grab a cube, knock it against other cubes, and throw it.

---

## Slide 12 — Robotics & Motion Matching: zero MuJoCo C
**Time:** 2:00

> Rigid-body game physics is great for crates, terrible for high-gain robots. So **`robot.zig`** ports **MuJoCo's reduced-coordinate dynamics** in pure Zig — verified body-for-body against recorded real MuJoCo outputs across 11 models, loading Menagerie **MJCF & URDF** directly. **`robotgpu.zig`** batches parallel worlds onto WebGPU compute (MuJoCo Warp style), reusing `robot.zig`'s exact math, and `robot_mpc.zig` runs live iLQR trajectory optimization.
>
> And on screen right now is **Motion Matching**, ported from my C++ Flomo project, running on Ubisoft La Forge's **LAFAN1** captures. Fun fact: I co-initiated LAFAN when I was in Ubisoft's animation research lab — and I'm literally the guy in the mocap suit for most of the dances real humanoid robots do on YouTube today.
>
> No state machine, no neural net: a 34-float feature query into a ball tree over 3 minutes of mocap, blended cursors, mirror mode, virtual toes + leg IK — and you can drag-and-drop any `.bvh` or `.fbx` onto the page.

**Demo cue:**
- Click into `motion_matching` and steer with `WASD` + `Shift`.
- Tap `2` (`Go1` MuJoCo quadruped) and `3` (`geno_dance` — live point-cloud Gauss-Newton retargeting onto a MuJoCo robot with soft barrier joint limits).

---

## Slide 13 — ML, AudioWorklet WASM & Engine Kit: zero PyTorch, zero FMOD, zero stb
**Time:** 1:45

> Rounding out the rest of the stack — still zero C, zero C++:
>
> - **`zimrnum` & `zimrrl`**: numpy/PyTorch/JAX-style tensors, autograd, flow matching & MeanFlow (live right now — draw a density and watch Gaussian noise flow into it), plus GPU-resident RL (PPO, SAC, SuperTrack, DynaFlow+). Same CPU/GPU kernel twin: debug gradients on CPU, train on GPU.
> - **`z.mixer` & `z.codecs`**: our own 48 kHz stereo mixer. In the browser, it runs inside an **AudioWorklet by instantiating a second copy of the app's WASM module** — zero JS audio graph. Plus pure-Zig PNG, JPEG, GIF, WAV, Ogg Vorbis (reusing `zimrnum`'s inverse MDCT!), TTF, glTF, OBJ, STL, FBX, BVH, XML.
> - **`goban`, `z.net`, `z.profiler`**: Go engine + MCTS on a Web Worker, browser-to-browser WebRTC P2P with a tiny Zig signaling server, and a Tracy-style flame graph that automatically freezes on the **longest frame of the last 2 seconds** — and compiles to literal zero bytes in `-Dmode=ship`.

**Demo cue:**
- Draw a curve/density in `zimrnum_flow`.
- Tap `3` (`AudioWorklet` Scale Star — click for sound!) or `5` (`Profiler` flame graph).

---

## Slide 14 — Stress Test: Outfirst Trails (Cubyz in Pure Zig)
**Time:** 1:30

> Tech demos are easy to fake. To prove this stack holds up under a real, messy game, we ported **Cubyz** — a multiplayer voxel engine — onto zimr with zero C dependencies and zero mutable globals, and built a wilderness survival game (**Outfirst Trails**) on top.
>
> 5-LOD natural horizons, dynamic alpine weather, GPU foliage wind sway, 8-light GPU firelight with dancing shadows, physics-driven campfires, procedural wilderness audio, Web Worker chunk meshing, persistent OPFS browser saves, encrypted WebSocket cross-play, and 16-player P2P co-op.
>
> And the exact same codebase compiles to the browser WebGPU client, the native Vulkan client, and a zero-GPU headless dedicated server.

**Demo cue:**
- Click into `cubyz`, look around the mountains/lighting, walk and jump briefly.

---

## Slide 15 — Trust nothing: verify against oracles (and honest limits)
**Time:** 2:00

> Now the honest engineering question: if AI wrote most of these 1.1 million lines under my direction, how do you know it isn't quietly broken?
>
> Simple: **you trust nothing, and you pin everything to an independent oracle.**
> - GPU compute kernels vs their own CPU twins on identical inputs.
> - `robot.zig` vs recorded outputs from real MuJoCo; `spirvopt` byte-for-byte vs Khronos C++ `spirv-opt`; Vorbis frame-by-frame vs `stb_vorbis`.
> - **`zimrlint`** — a 12,000-line AST linter built directly on **`std.zig.Ast`** — enforces **82 rules** as compile errors with autofix: explicit types, no mutable globals, GPU shader safety, and **strictly zero import cycles**.
> - Every example runs **headless under Vulkan's validation layer**: one validation message or one leaked allocation fails the build.
> - `doc_sync` checks every code snippet on `readme.html` and our 18 tutorials verbatim against live source, plus **5,692 test blocks**.
>
> On the right is `import_map` — zimr drawing its own live dependency DAG. Because cycles are banned, everything layers cleanly from `zimrmath` at the bottom up to `zimr` at the top.
>
> And to be completely honest about what is **not done yet**: no native iOS, macOS, or console app yet (browsers run there today); our learned RL characters still fall over; and we track one pinned Zig master build so the API moves fast.

**Demo cue:**
- Hover `zimrmath` near the bottom (almost the whole graph lights up orange as dependents) and `zimr` near the top (everything lights up blue as imports).

---

## Slide 16 — Closing & Live Q&A
**Time:** Open Q&A

> I'll leave the **launcher** up for Q&A — 39+ flagship demos compiled into a single lazy-booted WebAssembly module.
>
> Everything is open source on GitHub and live at `simonclavet.github.io/zimr`. Ask me anything — Zig backends, shaders, WebGPU, Vulkan, deleting C/C++, AI workflows — and we can jump right into any demo live.

**Demo cue:**
- Use `< >` at the bottom of the launcher frame during Q&A to jump directly to whatever people ask about.

---

## Q&A Pocket Notes (Systems / Zig Crowd)

- **Hit any Zig SPIR-V or `-ofmt=c` compiler bugs?**
  - Plenty! We keep canary spikes (`src/notes/spikes/`) and a recovery guide in `spv2wgsl.zig` (e.g., `-fno-llvm -fno-lld` mandatory for SPIR-V; `@extern` opaque image/sampler quirks; inline SPIR-V asm `"t"` type constraint; `ReleaseSafe` instead of `ReleaseFast` on `zimrlint` when a dev compiler miscompiles it). Every bug we hit gets documented and pinned against the exact Zig master commit (`tools/zig_toolchain.txt` with sha256).
- **How fast is the edit-compile-test loop on 1.12M lines?**
  - Because Zig is lazy and every subsystem is an isolated test root (`test-zimrmath`, `test-goban --watch -fincremental`), incremental Debug recompiles are ~30 ms and focused test suites run in seconds. You never compile all 1.1M lines unless you run the full release gate.
- **Why not just write WGSL directly instead of Zig → SPIR-V → `spirvopt` → `spv2wgsl`?**
  - Because if you write WGSL, you lose **one math library (`zm`)**, you lose **`@sizeOf`/`@offsetOf` zero-drift buffer layouts**, you lose **running the exact same shader on the CPU software rasterizer and at `comptime`**, and you lose **stepping through a GPU compute kernel or neural net in a real CPU debugger**. Plus native Vulkan takes the raw SPIR-V directly with zero translation!
- **Why `-ofmt=c` → `c2js` instead of writing 2,000 lines of TypeScript?**
  - Because `bridge.zig` isn't 50 lines — it's 8,300 lines of WebGPU, DOM, pointer lock, gamepad, WebRTC, and AudioWorklet host code, plus Web Workers and `demo_loader.zig`. Keeping it in Zig means zero Node/TypeScript toolchain, shared enum constants (`dom_input.zig` reads `types.zig` directly and is unit-tested natively!), and one language & linter across the entire repository.
- **How do you coordinate multiple AI agents without chaos?**
  - Written plans in `src/notes/*_plan.md` with explicit human sign-off on decisions before coding, isolated git branches/worktrees, a dedicated `messageboard` git branch (zero code, never built) for coordination, and ruthless automated gates (`zimrlint`, Vulkan validation, leak checks, reference oracles).
