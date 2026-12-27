# Cubyz → `zimr` Port Plan (Zero External Dependencies, WebGPU Web Build & Native Physics)

**CLOSED on Dec 27, 2026.** The game has a repository of its own now, and this plan goes on there. Nothing is changed
here any more; this copy goes when `examples/cubyz` goes.

**Status:** FINAL (v11) — approved by Simon (Dec 21, 2026: "Lets work directly in zimr and merge and push often. This will be the biggest zimr example. Add to the plan the creation of an interesting tutorial on multiplayer voxel games, like all the other tutorials in zimr. Write the tutorial at the same time as the code. Write beautiful simple code. Proceed").
**Date:** 2026-12-21
**Target location:** `examples/cubyz/` inside `simonclavet/zimr` (D2 = d); reference fork `https://github.com/simonclavet/Cubyz` cloned at `/home/antigravity/simonclavet/Cubyz` (`upstream` → `https://github.com/PixelGuys/Cubyz`)
**Living tutorial:** `src/notes/tutorials/cubyz-voxel-tutorial.html` (published as `cubyz-voxel-tutorial.html`, wired into `doc_pages`, `doc-folds`, `doc-sync`, and `readme.html`)
**References studied:**
- `PixelGuys/Cubyz` at HEAD `6d806b3` (`0.6.0-dev`, Zig `0.17.1`, GNU GPLv3)
- `PixelGuys/Cubyz-Libs` (`build.zig.zon`, v0.4.1) & `PixelGuys/Cubyz-Assets` (v0.3.6)
- `simonclavet/zimr` at HEAD `cf053d8` (Zig `0.18.0-dev.1829+2d368e17e`, ZLIB license)

### Guiding Principles (from Simon, Dec 21)
- **Zero dependencies except `zimr`:** Eliminate every C/C++ library in `Cubyz-Libs` (all 16 libraries, `link_libc = true`, `link_libcpp = true`, and prebuilt OS/arch binary tarballs). Pure Zig + `zimr` only.
- **Use `zimr` as much as possible:** Prefer `zimr`'s own subsystems (`wgpu`/Zig shaders/`kompute`, `zimrphysics`, `sound`, `codecs`, `jobs`, `net`, `platform`, `ui`, `zm`) over bespoke Cubyz duplicates — pushing every reusable upgrade directly into `zimr/src/` so all `zimr` apps benefit.
- **Few large, flat files — zero globals, verbose, simple, easy-to-read code:** Collapse upstream Cubyz's **275 scattered files and 503 module-level mutable `var` globals** into **12 fat, flat, zero-global files** in `examples/cubyz/` (+ stateless shader stage pairs). Plain data structs + direct free/static functions, explicit state pointers passed downward from `AppState`, descriptive self-documenting names, named booleans for non-trivial `if`s, `out_` prefix on out-parameters, and `zbuild lint-check` clean with **zero `.module_var` suppressions**.
- **First-class `zimr` example at `examples/cubyz/` (D2 = d):** Lives right inside `zimr` (same fast-iteration model as `examples/zimr_raytracer_v2/`) so `src/` engine improvements and `examples/cubyz/` evolve together in one repo and one `zbuild cubyz` command (`-Dplatform=web|windows|linux`, `cubyz-headless`).
- **First-class Web version (WebGPU + WASM):** Playable voxel sandbox right in the browser with progressive asset loading, persistent world saves (OPFS/IndexedDB), audio/music streaming, Web Worker chunkgen/meshing, and cross-play multiplayer.
- **Full native physics engine (`zimrphysics`) everywhere (D4 = b):** Replace Cubyz's ad-hoc `physics.zig` completely with `zimrphysics` (native `voxel_grid` collider, floating-origin rebasing, `CharacterVirtual` player controller wrapped with fluid buoyancy & `EyeData` spring, tumbling 3D item drops, entity raycasting, props/debris, and foundations for mobs/ragdolls, minecarts, and boats).
- **Game-grade `zimr.ui` (D7 = c):** Rewrite all Cubyz GUI & HUD in `zimr.ui` and upgrade `zimr/src/ui.zig` with 9-slice skinning, rich colored/shadowed text, textured item slots, stylized HUD bars, transitions, and gamepad focus so `zimr.ui` looks great for a real game.
- **Living multiplayer voxel tutorial written alongside the code:** Author `src/notes/tutorials/cubyz-voxel-tutorial.html` in lockstep with stages C0–C7 (same style as `raytracer-v2-tutorial.html`, `robots.html`, and `goban_tutorial.html`), embedding real shipped declarations via `doc_folds` (`data-src`/`data-decl`), verified on every build by `doc-sync`, `doc-gate`, and `docfmt` (`zbuild doc-pages`).
- **Independent hard fork (D1 = d):** Complete architectural freedom — no `PixelGuys/Cubyz` PR-size limits, `Cubyz-formatter` tab rules, or upstream wire-compatibility shackles.

---

## 1. Goal, Non-Goals & License Boundary

### Goal
Port Cubyz (`0.6.0-dev`) directly into `examples/cubyz/` inside `zimr` so that:
1. Cubyz compiles with **zero external dependencies except `zimr`** (`link_libc = false`, `link_libcpp = false`, built via `zbuild cubyz` / `zbuild cubyz-headless` / `zbuild cubyz-server`).
2. **One Zig codebase** builds and runs on **Web (WebGPU/WASM), Windows (Vulkan), and Linux (X11/Vulkan + L4–L8)** (native macOS deferred to `zimr`'s `platforms_plan.md`, D8 = b), plus a **zero-GPU headless dedicated server**.
3. All remaining world/item/post shaders (14 graphics shader pairs + 1 `kompute` compute module after deleting 8 bespoke 2D UI shaders via D7 = c) compile cleanly at build time via `zimr`'s pure-Zig shader pipeline (Zig → SPIR-V → `spv2wgsl` → WGSL), deleting `glslang` and all 7 SPIRV-Tools static C++ libraries.
4. **`zimrphysics`** replaces Cubyz's ad-hoc `physics.zig` everywhere — unifying player (`CharacterVirtual`), dynamic rigid bodies, items, entities, and vehicles over a native `voxel_grid` collider.
5. The codebase is **fat, flat, zero-global, and `zimrlint`-clean** — 12 cohesive core files instead of 275 scattered files, with **0 module-level mutable `var`s** (down from 503).

### Non-Goals (for v1)
- Do **not** rewrite Cubyz's terrain generation algorithms, biome/climate/cave/structure data, procedural tool crafting rules, or ZON/blueprint content assets unnecessarily — flatten and de-globalize the code while keeping all 17 MiB of existing blocks, biomes, structures, and recipes intact.
- Do **not** preserve the deprecated legacy OpenGL 4.6 fallback (`build.zig:131`).
- Do **not** maintain wire compatibility with unported upstream Cubyz servers or conform to `PixelGuys/Cubyz/docs/CONTRIBUTING.md` (decided in **D1 = d**).
- Do **not** copy any GPLv3 Cubyz code into `zimr/src/` — all engine upgrades in `src/` remain clean-room ZLIB.

### License & Repo Hygiene Boundary (Important under D2 = d)
- Cubyz is **GNU GPLv3** (`LICENSE`); `zimr` (`src/` and other examples) is **ZLIB** with permissive MIT / Apache-2.0 notices (`zimr/LICENSE`).
- Keep license isolation explicit inside the `zimr` repository:
  1. `examples/cubyz/LICENSE` carries Cubyz's GNU GPLv3 text and attribution (`PixelGuys/Cubyz`), and top-level `LICENSE` explicitly states that `src/` and other examples remain ZLIB while `examples/cubyz/` is an independent GPLv3 example program.
  2. Never copy GPLv3 Cubyz code into `src/` (only clean-room general-purpose ZLIB upgrades enter `src/`).
  3. Keep `examples/cubyz/` and its ~17 MiB assets out of `build.zig.zon`'s package `.paths` (or switch `.paths` to explicit non-GPL examples) so downstream projects fetching `zimr` as a ZLIB library dependency do not pull GPLv3 code or 17 MiB of game assets into their tarball.

---

## 2. Deep Study Findings — How Cubyz (`6d806b3`) Works

Verified directly against `/home/antigravity/simonclavet/Cubyz/`:

### 2.1 Scale, File Fragmentation & Global-State Audit
| Metric | Measured Value | Notes |
|---|---|---|
| Total Zig source | **64,857 LOC across 275 files** | `261` files / `62,662` LOC in `src/` + `14` rotation files / `2,195` LOC in `mods/`. |
| Module-level mutable `var`s | **503 module globals** | `213` in `gui/` (deleted by D7=c), `138` in `src/` root, `46` in `server/terrain/`, `30` in `graphics/` (deleted by D3=a), `28` in `renderer/`, `26` in `server/`, `22` elsewhere. **Target: 0.** |
| Shaders | **52 files / 2,561 LOC GLSL** | `23 .vert`, `25 .frag`, `2 .comp`, `2 .glsl` includes (`~1,800 LOC` after stripping `#ifdef OPEN_GL`; 8 bespoke UI shaders deleted by D7=c). |
| In-repo `assets/` | **17 MiB** (2,928 files) | `1,137 .png` (`6.4M` blocks, `2.2M` bg, `724K` items), `981 .zon`, `714 .blp` (`4.4M` sbb), `36 .obj`, `6 .glb` (`160K`). |
| PNG format audit | **1,102 8-bit, 28 4-bit palette, 7 16-bit**, 0 interlaced | **Measured gap:** `zimr/src/codecs.zig:201` currently rejects `bit_depth != 8` (would fail on 35 Cubyz textures, e.g., `blocks/textures/glass/*.png`). |
| `cubyz_large_assets` (`0.3.6`) | **106.57 MB** compressed | `fonts/unscii-16-full.ttf` (`11.85 MB` raw) + `41 .ogg` music tracks (`~90+ MB`). |
| Zig toolchain | **Zig `0.17.1`** (`build.zig.zon:4`) | Already on modern `std.Io` (`105` refs across 26 files), `@backingInt`/`@fromBackingInt`, `std.lang.Type`, `std.compress.flate`, `std.crypto.sign.mldsa.MLDSA44`. |
| Code mods (`mods/`) | **Compile-time Zig** | `scripts/mod_finder.zig` scans `mods/<mod>/rotations/*.zig` (14 files, 2,195 LOC) — trivially inlined as one flat table in `voxel.zig` (deletes `mod_finder.zig` build step!). |

### 2.2 Complete Audit of All 16 C/C++ Dependencies (`src/c.h` & `Cubyz-Libs` 0.4.1)
Every `c.*` reference across the entire `src/` tree was grepped and verified:

| # | C/C++ Library | Cubyz Files | Exact Surface Actually Used | Pure-Zig `zimr` Replacement |
|---|---|---|---|---|
| 1 | **GLFW 3.5.1** | `Window.zig`, `main.zig`, `vulkan.zig`, `gui/windows/{main,controls}.zig` | Window create/resize/icon/fullscreen, Vulkan surface, raw mouse/pointer lock, key/char/mouse/scroll callbacks, `glfwGetKeyName`, clipboard, gamepad + SDL mappings. | `zimr` `platform` (`win32`, `x11`, `web`, + future `macos`). Needs Linux L4/L5/L7 in `zimr`. |
| 2 | **Vulkan + glad** | `graphics/{vulkan,CommandBuffer,pipelines}.zig`, `graphics.zig`, `renderer.zig`, `chunk_meshing.zig`, `items/blocks/block_entity/entityModel.zig` | Vulkan 1.3 dynamic rendering, sync2, push descriptors, push constants, compute, `vkCmdDrawIndexedIndirect`, swapchain. | `zimr` `wgpu` + `wgpu_vulkan` + `vk.zig` + `bridge.zig` (WebGPU). Needs specific GPU ABI upgrades (§3.2). |
| 3 | **VMA 3.4.0** | `graphics/vulkan.zig:1426-1457` | Only 8 calls: create/destroy allocator/buffer/image, map/unmap (`AUTO` + sequential write). | Pure-Zig Vulkan block suballocator inside `zimr/src/wgpu_vulkan.zig`. |
| 4 | **OpenGL 4.6 + glad** | Legacy fallback behind `!vulkanTestingMode` | Deprecated fallback slated for deletion in `0.6.0` (`build.zig:131`). | **Delete** (Vulkan + WebGPU via `zimr`). |
| 5 | **glslang + SPIRV-Tools** (7 C++ libs!) | `graphics/pipelines.zig:20-74` | Runtime GLSL → SPIR-V for Cubyz's 52 built-in shaders. No mod shaders, no hot-reload, no spec constants. `#include` is already pure Zig. | **Build-time Zig shaders → SPIR-V → `spv2wgsl` → WGSL** (`zimr` shader pipeline + `kompute`). Drops `link_libcpp = true`! |
| 6 | **FreeType 2.14.3** (9 headers) | `graphics.zig:1268-1421` | Only **6 functions**! Loads 1 pixel font (`unscii-16-full.ttf` at 16px, `FT_LOAD_RENDER \| FT_LOAD_NO_AUTOHINT`) into an `R8_UNORM` strip atlas. | `zimr` `codecs.truetype` / `glyph_atlas` OR pure-Zig `unscii-16` bitmap atlas. |
| 7 | **HarfBuzz 14.2.0** | `graphics.zig:876-922,1307,1354` | Only **12 functions**! Hardcoded `HB_DIRECTION_LTR`, `HB_SCRIPT_COMMON`, zero OpenType features, 1:1 char:glyph, no BiDi/ligatures/emoji/fallback. | **Delete completely**; direct UTF-8 codepoint → glyph advance lookup inside Cubyz's existing `TextBuffer`. |
| 8 | **stb_image + stb_image_write** | `graphics.zig:2639-2661` | Only **4 functions**: PNG decode RGBA8 + PNG save screenshot (`takeBackgroundImage`). | `zimr` `codecs.png.decode` + `codecs.png.encode` (after adding 4-bit & 16-bit PNG support in `zimr`). |
| 9 | **cgltf 1.15** | `entityModel.zig:171-338` | Loads only **6 `.glb` entity models** from memory: node TRS + parent name, indices, pos/norm/uv. No skins/animations/PBR. | `zimr` `codecs.gltf` (pure Zig). |
| 10 | **miniaudio 0.11.25** | `audio.zig:44-49,215-246,338-350` | Minimal playback-only stereo 44.1 kHz `f32` callback (`mixMusic`). No SFX or 3D spatial audio yet. | `zimr` `sound.mixer` (WASAPI on Windows, `AudioWorklet` on Web, + ALSA L6 on Linux / CoreAudio on macOS). |
| 11 | **stb_vorbis** | `audio.zig:56-116` | Full decode of `.ogg` music files into `[]f32` (with linear resample to 44.1 kHz). | `zimr` `codecs.audio.vorbis` + `z.music` (**already pure Zig on native AND web**, streams lazily!). |
| 12 | **mbedTLS 4.0 + TF-PSA-Crypto** | `network.zig:256-260,1436-1628` | Ephemeral unverified TLS stream over custom BIO callbacks on reliable UDP (`VERIFY_NONE` on client; ephemeral self-signed RSA-2048 on server). Real MITM defense is pure-Zig `std.crypto` client signature (`Ed25519`/`ECDSA`/`MLDSA44`) over handshake transcript! | Pure-Zig `std.crypto` X25519 + HKDF-SHA256 + ChaCha20Poly1305 encrypted stream (~200 LOC) + `wss://` on Web (see D6). |
| 13 | **tinyfiledialogs** | `gui/windows/authentication/create_account_account_code.zig:64` | **1 single call** in entire repo: save 15-word account code `.txt`. | `zimr` `z.userfile` save dialog / browser download (+ Linux L8). |
| 14 | **OS `memoryapi.h` / `mmap`** | `utils/virtual_mem.zig:10-51` | `VirtualList` used in only **3 places** (`Inventory.zig:165`, `models.zig:650`, `entity_manager.zig:24`). Also a **hard wasm32 blocker** (cannot reserve 4+ GiB VA). | Replace all 3 sites with `std.SegmentedList` (pointer-stable, zero VA reserve, pure Zig). |
| 15 | **OS `winsock2.h`** | `network.zig:24-250` | IPv4 UDP sockets + `IP_DONTFRAGMENT` MTU probe. | Pure-Zig `std.Io.net` UDP (native) + in-memory queue (singleplayer) + WebSocket (`zimr.net`, web). |
| 16 | **OS `inotify`/`windows.h`/`wincrypt.h`** | `utils/file_monitor.zig`, `network/authentication/protection.zig` | Texture hot-reload & Windows DPAPI key wrap. Both **already have `no_impl` fallbacks** in upstream Cubyz! | Keep optional native impl via Zig `std.os` / `no_impl` on Web (Argon2id + AES-256-GCM already pure Zig). |

*(Notably, chunk/blueprint/asset compression is **already 100% pure-Zig `std.compress.flate`** (`src/utils.zig:15-93`), and account crypto is **already 100% pure-Zig `std.crypto`** (`authentication.zig`).)*

### 2.3 Rendering Pipeline & Frame Graph (`src/renderer.zig`, `src/graphics/`, `src/renderer/chunk_meshing.zig`)
- **2 frames in flight**, `worldFrameBuffer` = `RGBA16F` color + `D32_SFLOAT` depth (forward-Z `[0, 1]`, `zNear=0.1, zFar=65536`, no MSAA).
- **Exact 18-stage frame graph:**
  1. Upload `frame_uniforms` UBO (`224 B`: view/proj matrices + `playerPositionInteger: [3]i32` + `playerPositionFraction: [3]f32`).
  2. Compute `animation_pre_processing.comp` (`64×1×1`) → `animatedTextureSsbo`.
  3. Begin `worldFrameBuffer` (clear sky color, depth `1.0`) → draw skybox stars (`10,000` additive tris, vertex-pulled).
  4. CPU hierarchical frustum cull & LOD 0..5 traversal (`mesh_storage.zig:547-708`), upload dirty chunk meshes into `LargeBuffer`s (`FaceData = 8 B/quad`, deduplicated `[4]u32` light = `16 B`, `ChunkData = 144 B`).
  5. **Opaque chunks + 2-pass temporal occlusion culling** (`lod = 0..5`):
     - `fillIndirectBuffer.comp` (`onlyDrawPreviouslyInvisible=false`) → up to 8 indirect commands/chunk (14 face-normal groups back-face culled by `playerDist`).
     - Pass 1 `vkCmdDrawIndexedIndirect` (`chunk_vertex` + `chunk_fragment`, vertex-pulled from SSBOs, `gl_BaseInstance = chunkID`).
     - `occlusionTestVertex/Fragment`: rasterize chunk AABBs (`depthTest=true, depthWrite=false, colorMask=none`) writing `chunks[chunkID].visibilityState = 1`.
     - `fillIndirectBuffer.comp` (`onlyDrawPreviouslyInvisible=true`) → emit newly visible chunks & rotate visibility flags.
     - Pass 2 `vkCmdDrawIndexedIndirect` for newly disoccluded chunks.
  6. Skinned/hierarchical entities (`entity_*`, CPU bone matrices → `nodeBuffer` SSBO).
  7. World item drops (`item_drop_*`; 2D items raymarch a voxel grid in fragment shader + write `gl_FragDepth`).
  8. Block-entity signs (`sign_*`, `depthCompare = .equal`, lazy `128×72` text bake).
  9. Particles (`particles_*`, up to 524k GPU-billboarded quads).
  10. Block selection / WorldEdit box (`block_selection_*`).
  11. **Transparent chunks (`lod = 5..0`, NOT OIT — CPU back-to-front bucket-sorted + dual-source blending):** transition depth to **read-only**, run occlusion test + `fillIndirectBuffer` + `vkCmdDrawIndexedIndirect` with `transparent_fragment.frag` sampling `depthTexture` for volumetric water/air fog thickness and outputting dual-source `(fragColor, blendColor)` for colored absorption + Fresnel reflection.
  12. **First-person held item:** depth back to writable, viewport depth range `minDepth=0.0, maxDepth=0.001` (`fov=65, near=0.01, far=3`).
  13. **Optional 3-pass Bloom** at `1/4 × 1/4` (`color_extractor_downsample`, `first_pass` H-blur, `second_pass` V-blur; upstream uses `B10G11R11_UFLOAT`).
  14. **Deferred fog + bloom composite + max-channel tonemap** → swapchain (`deferred_render_pass.*`).
  15. In-world entity nameplates + **GUI** (48 windows, crosshair subtractive blend, dual-source transparent 3D block item icons lazily baked at `128×128`).

### 2.4 WebGPU / WGSL Compatibility Audit (All 52 Shaders)
**Zero `#extension` directives, zero atomics, zero subgroups, zero bindless, zero 3D textures, zero storage images, zero geometry/tessellation shaders!** Every WebGPU hazard found across all 52 files:

| Severity | Finding | Exact Location | Clean Fix |
|---|---|---|---|
| **Hard Blocker (1 only!)** | Vertex shader writes to SSBO (`vertexPipelineStoresAndAtomics`) — illegal in WebGPU. | `occlusionTestVertex.vert:52` (`chunks[chunkID].visibilityState = 1`) | Move the 3-line near-camera AABB margin test into `fillIndirectBuffer.comp` (compute stage already has `chunks` read-write!). |
| **Core API Gap** | `vkCmdDrawIndexedIndirect` with `drawCount = N*8` (MultiDrawIndirect not in core WebGPU). | `chunk_meshing.zig:379, 456` | Native Vulkan: true `multiDrawIndirect`. WebGPU: per-chunk `drawIndexedIndirect` loop first, then single-draw GPU compute compaction (also removes `indirect-first-instance` dependency!). |
| **Startup Buffer Limit** | Over-allocated initial SSBOs exceed WebGPU's 128 MiB `maxStorageBufferBindingSize`: `chunkBuffer` = **144 MiB** (only ~5.5 MiB used at RD=12!), `nodeBuffer` = **64 MiB** (only KiB used!). | `chunk_meshing.zig:189`, `modelRenderer.zig:71` | Lower initial capacities (`chunkBuffer`: `1 << 16` = 9 MiB; `nodeBuffer`: `1 << 12` = 256 KiB); request higher WebGPU limits when available; cap default Web RD at 6–8 (`~60–150 MiB` total VRAM). |
| **Texture Array Limit** | Block texture arrays have **~730 layers** > WebGPU guaranteed minimum `maxTextureArrayLayers = 256`. | `blocks.zig` (`sampler2DArray` 0,1,2) | Request `adapter.limits.maxTextureArrayLayers` (desktop WebGPU exposes 2048); on 256-layer mobile GPUs, split into 4×256-layer arrays (keeps hardware `REPEAT` wrapping + clean mips without atlas bleeding!). |
| **Optional Features** | `dualSrcBlend` (`transparent_fragment.frag`, `item_image.frag`), `depthClamp`, `indirect-first-instance` (`gl_BaseInstance`), `rg11b10ufloat-renderable` (bloom). | `pipelines.zig`, `renderer.zig:498`, `chunk_vertex.vert:78` | Bloom → `rgba16_float` (universal). Dual-source blend → request WebGPU `dual-source-blending` + clean standard-alpha fallback when absent (e.g., Safari/mobile). `depthClamp` → optional `depth-clip-control` (only matters at far plane `65536`). |
| **Shader Translation (minor)** | `push_constant` (18 pipelines, ≤112 B) + `VK_KHR_push_descriptor` (binding 31 UBO); `bool` in uniforms (`fillIndirectBuffer.comp:42-43`, `item_texture_post`); `flat out vec3[4] directions` (`deferred_render_pass.vert:6`); `1.0/0.0` (`item_drop.frag:143`); non-uniform `texture()` (`Text.frag:36`, `item_drop.frag`, `transparent_fragment.frag:173`); `depthTexture` as `sampler2D`; `early_fragment_tests` on `occlusionTestFragment.frag`. | Listed per shader in §2.3 | Lower push constants to small UBOs; `bool`→`u32`; split `vec3[4]` into 4 `@location` fields; replace `1.0/0.0` with `3.4e38`; use `textureSampleLevel(..., 0.0)` / hoist sampling before branches; use `texture_depth_2d` + `textureLoad`; note WGSL lacks explicit `early_fragment_tests` (verify depth-fail side-effect suppression or compute Hi-Z occlusion fallback if any GPU mis-writes). |

### 2.5 Threading, Memory, Networking & Persistence
- **Threads spawned:** Main/render thread, `ThreadPool` (`cpuCount - 1` workers running 10 task VTables: chunk load/mesh/lightmap/LOD/block-update/music), `Server` thread (20 Hz loop), 1–2 `Network` threads (1 ms UDP poll), `miniaudio` callback thread, plus short-lived STUN/connect threads (already have inline fallbacks).
- **Epoch GC (`utils/heap.zig:654-760`):** 4-epoch quiescent-state reclamation (`syncPoint()` in main/worker/server/network loops). Works naturally with 1 thread on single-threaded WASM!
- **Singleplayer architecture (`save_selection.zig:51-86`):** Even singleplayer currently launches a local server thread and talks over **127.0.0.1 IPv4 UDP + custom reliable protocol + mbedTLS + DEFLATE asset pack**! Replacing local loopback with an in-memory channel removes sockets + TLS + thread overhead from singleplayer on *both* native and Web.
- **Networking (`network.zig`, `protocols.zig`):** Custom reliable-stream-over-UDP (8 channel IDs, selective ACK, RFC 6298 RTT, AIMD congestion, PLPMTUD, 14 game protocols), STUN NAT punchthrough (95 STUN servers), pure-Zig `Ed25519`/`ECDSA`/`MLDSA44` account auth (`authentication.zig`).
- **Saves (`server/storage.zig`):** `4×4×4` chunk `.region` files, `world.zig.zon`, 6 palettes, `players/*.zon`, `itemdrops.bin`, `maps/` — all compressed via pure-Zig `std.compress.flate`.

### 2.6 GUI & Text (`src/gui/`, `src/graphics.zig:26-1462`)
- **48 retained-mode windows** (`_list.zig`) + **12 widgets** (`GuiComponent` union) with edge/window snapping, zoom, gamepad cursor, rich inventory drag/split/crafting.
- Entire 2D UI draws through **~6 primitives** (`rect`, `rectBorder`, `line`, `image`/`subImage`/`nineSliceImage`, clip/transform stack, `TextBuffer.render`) + 4 tiny UI shaders.
- `TextBuffer` parses rich inline markup (`**bold**`, `*italic*`, `__underline__`, `~~strike~~`, `#RRGGBB`, `§` reset) and renders **only `unscii-16-full.ttf` at 16px** (`R8_UNORM` nearest strip atlas, shader fake bold/italic).

### 2.7 Voxel World, Physics & Entities (`src/physics.zig`, `src/game.zig`, `src/models.zig`, `src/chunk.zig`)
- **Coordinates:** Right-handed **Z-up** (`+Z` up, `+Y` forward, `+X` right). Voxels/chunks in `i32` (toroidal wrapping); entities/player/items in `f64` (`physics.epsilon = 2^-21`). Renderer splits camera into `playerPositionInteger: Vec3i` + `playerPositionFraction: Vec3f`.
- **Chunks & LODs:** `32×32×32`, `Block = packed struct(u32) { typ: u16, data: u16 }`, `PaletteCompressedRegion` (lock-free reads), 6 LODs (`voxelSize = 1..32`). Physics strictly queries LOD 0.
- **Custom block hitboxes (`models.zig:309-389`):** Every block model (stairs, fences, slabs, `.obj`) is automatically rasterized onto a `16×16×16` bit grid, flood-filled, and **greedy-merged into exact multi-AABB `model.collision: []Box`**!
- **Current `physics.zig`:** Analytical closed-form ODE integration (`dv/dt = a - λv`), unified volume-weighted fluid buoyancy/drag/mobility (water/lava), area-weighted surface friction/bounciness (ice/resin/mushrooms), sequential X→Y→Z AABB collision with 0.6-block step-up, crouch ledge guard, spring-damped `EyeData`, coyote time, fly/ghost mode.
- **Current gaps (`#1728`, `#2992`, `server/world.zig:1116`):** No server-side player physics, no mobs/NPCs (`// TODO: Entities`), no entity raycasting (`// TODO: Test entities`), no rigid-body rotation/stacking/vehicles/ragdolls; item drops are non-rotating AABBs; particles clamp without bouncing.

---

## 3. Deep Study Findings — `zimr` (`98ca64d`) Capabilities & Measured Gaps

Verified directly against `/home/antigravity/simonclavet/zimr/`:

### 3.1 What `zimr` Already Gives Cubyz Out of the Box
- **Pure-Zig GPU & Shader stack:** `wgpu.zig` / `wgpu_vulkan.zig` (Vulkan 1.3) / `bridge.zig` (WebGPU JS) / `spv2wgsl.zig` (13k LOC) / `kompute.zig` (compute shaders + CPU twin) / `WgpuTexture` / `WgpuRenderTexture` (`rgba16_float`, `depth32_float`, MRT, MSAA).
- **Pure-Zig Jolt-style 3D Physics (`src/zimrphysics.zig`, 18,636 LOC):** Zero GPU/window deps (runs headless on servers + WASM!), deterministic contact sorting, `BroadPhase` dynamic AABB tree, GJK/EPA, CCD linear cast, sleeping/islands, `CharacterVirtual` (stairs/slopes/push), 11+ joints, `PathConstraint`, `Vehicle`, `Ragdoll`, XPBD `SoftBody`, ray/shape casts.
- **Pure-Zig Audio (`src/sound.zig`, `src/codecs.zig`):** 48 kHz 64-voice stereo mixer + **pure-Zig Ogg Vorbis I streaming decoder** (`codecs.audio.vorbis`) + WASAPI (Windows) + `AudioWorklet` (Web) + deterministic headless WAV capture.
- **Pure-Zig Codecs (`src/codecs.zig`, 21,779 LOC):** PNG decode/encode, JPEG, GIF, glTF 2.0 / GLB, WAV, Ogg Vorbis, `codecs.truetype`, UTF-8 DFA.
- **Pure-Zig Networking (`src/net.zig`, `src/net_core.zig`):** `ws://` / `wss://` (pure-Zig `std.Io.net` + `std.crypto.tls.Client` natively, browser WebSocket on Web) + WebRTC DataChannels (Web).
- **Pure-Zig Workers (`src/jobs.zig`):** Native `std.Io.Threaded` pool + Web Workers running zero-import kernel `.wasm` without `SharedArrayBuffer` / COOP-COEP!
- **Pure-Zig Dear ImGui (`src/ui.zig`, 46k LOC):** Full docking/tables/plots/drawlists (ideal for debug/physics inspector overlays).
- **External project packaging (`template/build.zig`, `zimr.Project`):** Clean `.zimr` dependency via `build.zig.zon`, supporting `.own_frame` or platform-owned `AppSpec` callbacks, build-time shader/compute/job compilation, and single-file standalone or static web bundles.

### 3.2 Measured Gaps in `zimr` to Close (Reusable Engine Upgrades)
Every gap below is verified by line number and makes `zimr` stronger for *all* 3D games:

| Area | Exact Gap in `zimr` | Line Evidence | Upgrade Needed |
|---|---|---|---|
| **GPU Indirect Draw** | No `drawIndirect` / `drawIndexedIndirect` / `multiDrawIndirect`. | `wgpu.zig:373-411`, `wgpu_vulkan.zig:4739`, `bridge.zig:3305` | Add `drawIndirect`, `drawIndexedIndirect`, `multiDrawIndexedIndirect` (true Vulkan MDI; looped `drawIndexedIndirect` / compute compaction on WebGPU). |
| **Depth Load/Clear & Viewport** | Both Vulkan & WebGPU hardcode `depthLoadOp = .clear`, `depthClearValue = 1.0`; no `depthReadOnly`; no `setViewport` (depth range `0..0.001` for held item). | `wgpu_vulkan.zig:3669-3672`, `bridge.zig:3177,3245` | Expose `depth_load_op`, `depth_clear_value`, `depth_read_only`, and `setViewport(x,y,w,h,min_d,max_d)` in `render_pass` + `gpu_abi`. |
| **Blend Modes & Color Mask** | Only 5 presets (`none/alpha/add/mul/premul`); no dual-source blend, no subtractive blend, no `color_write_mask = .none`, no depth clamp. | `gpu_abi.zig:118-129`, `wgpu_vulkan.zig:3331-3370`, `bridge.zig:3821-3851` | Add `BlendMode.dual_source`, `BlendMode.subtractive`, `color_write_mask`, optional `depth_clamp` (feature-gated on WebGPU). |
| **Texture Arrays, Cubes & Depth BGL** | `queueWriteTexture*` hardcodes `base_array_layer = 0`; no `texture_cube` creation/view; `bridge.zig:3686` hardcodes `sampleType: "float"` (breaks `texture_depth_2d`); no `maxAnisotropy`. | `wgpu_vulkan.zig:2633,2724,2850`, `bridge.zig:3441,3543,3686` | Add `queueWriteTextureLayer`, `.cube` texture/view support, `sampleType: .depth / .unfilterable_float`, and optional `maxAnisotropy`. |
| **`spv2wgsl` & Shader Interface** | `emitImageSample` does not split `array_index` for `texture_2d_array`; needs `texture_depth_2d`, `texture_cube`, `@builtin(instance_index)`/`base_instance`, dual-source `@blend_src(0/1)`. | `spv2wgsl.zig:7742-7775` | Extend `spv2wgsl` + `shader_interface` for `Sampler2DArray`, `SamplerCube`, `DepthTexture2D`, `instance_index`, and dual-source FS outputs (verified with `naga`). |
| **WebGPU Limits & Vulkan Alloc/Barriers** | `bridge.zig:7233` doesn't request adapter limits (`maxStorageBufferBindingSize`, `maxBufferSize`, `maxTextureArrayLayers`, `dual-source-blending`, `indirect-first-instance`). `wgpu_vulkan.zig:2511` uses 1 `vkAllocateMemory` per resource + `fullBarrier()` per `writeBuffer`. | `bridge.zig:7233-7265`, `wgpu_vulkan.zig:60,2511,2541` | Request supported optional WebGPU features & raised limits in `bridge.zig` (with graceful fallbacks); add block suballocator + batched upload barrier mode in `wgpu_vulkan.zig`. |
| **PNG Codec (4-bit & 16-bit)** | `codecs.png.decode` rejects `bit_depth != 8` — fails on **35 Cubyz PNGs** (28 4-bit glass + 7 16-bit). | `codecs.zig:201` | Add 1/2/4-bit packed row unpacking + 16-bit→8-bit downsampling (~60 LOC + unit tests). |
| **Physics (`zimrphysics.zig`)** | Append-only `ShapeStore` (no `removeShape`); no voxel-grid collider; `f32`-only coords; Y-aligned capsules/cylinders. | `zimrphysics.zig:858-875, 2048-2265` | Add `voxel_grid` narrowphase callback shape (with internal-edge clamping) + `ShapeStore.removeShape` free-list + chunk floating-origin helper. |
| **Web Persistent Storage** | `saveValue` uses `localStorage` (~5 MB cap) — cannot hold voxel worlds. | `platform/web.zig:136-167`, `bridge.zig:2309` | Add async **OPFS / IndexedDB** virtual filesystem API in `bridge.zig` + `web.zig`. |
| **WebSockets (Binary)** | `net_core.zig:1077` & `net.zig:271` send text frames only (base64 overhead). | `net_core.zig:1077`, `net.zig:271` | Add binary WebSocket frame send/receive (`opcode = 0x2`) for low-overhead voxel chunk streaming. |
| **Linux Desktop Completeness** | Linux is at Stage L3: missing pointer lock (L4), clipboard (L5), ALSA audio (L6), evdev gamepad (L7), file dialog (L8), native Wayland (L11). | `platform/linux.zig:84-235`, `x11.zig:1549` | Finish `linux_port_plan.md` Stages L4–L8 (Wayland L11 optional later; XWayland works meanwhile). |
| **macOS Platform** | Mapped to `unwritten.zig` (no Cocoa window/input/audio or MoltenVK/KosmicKrisp surface yet). | `platform.zig:33-37`, `platforms_plan.md:113` | Dedicated macOS platform phase if macOS parity is in scope before upstreaming (see D8). |

---

## 4. Brainstormed Solutions & Preferred Architecture

Below we brainstorm **every viable option** (including options we expect to reject) across the 8 architectural decisions.

### D1 — Contribution & Upstreaming Strategy
| Option | Description | Pros | Cons |
|---|---|---|---|
| **(a) Fork-first working showcase + clean seam + Discord pitch & incremental PRs *(Recommended)*** | Build the complete zero-dep `zimr` port (native + playable WebGPU browser build + `zimrphysics` demo) in `simonclavet/Cubyz` with all `zimr` integration isolated behind clean seam modules (`src/graphics/`, `src/audio.zig`, `src/physics.zig`, `src/files.zig`, `src/network.zig`). Show the live browser demo & benchmarks to IntegratedQuantum on Discord/Issues, then land agreed-upon small, hand-reviewed, `Cubyz-formatter`-clean PRs upstream (or maintain an official Web/zimr port if upstream prefers keeping its own desktop backend). | Respects `CONTRIBUTING.md` (no surprise mega-PR, no AI-dump PR); proves the value with a playable URL; keeps `git merge upstream/master` easy; delivers immediate value even if upstream only takes pieces. | Two-phase path to upstream merge; requires keeping seam diffs tidy against upstream churn. |
| **(b) Open one big PR directly to `PixelGuys/Cubyz` replacing `Cubyz-Libs` with `zimr`** | Submit the whole port as a single PR. | Minimal coordination upfront. | Almost certainly rejected outright (`CONTRIBUTING.md`: 200-line limit, Discord-first, no-LLM-PR policy, external engine dependency). |
| **(c) Upstream micro-PRs without depending on `zimr`** | Re-implement PNG/Vorbis/physics/WebGPU inside Cubyz itself. | Fits upstream's zero-external-Zig-dep preference. | Violates Simon's core goal ("zero dependency except `zimr`"); duplicates 100k+ LOC of `zimr` engine work. |
| **(d) Independent hard fork (abandon upstream compatibility)** | Rewrite Cubyz structure freely (e.g., ImGui UI, zimr lint rules everywhere, Y-up rewrite). | Fastest local refactoring freedom. | Permanently diverges from upstream Cubyz; loses future Cubyz gameplay/content updates and fails the contribution goal. |

**DECIDED: (d) — Independent hard fork (Simon, Dec 21).** No `PixelGuys/Cubyz` PR-size ceiling, `Cubyz-formatter` rules, or upstream wire-compatibility constraints. This gives us complete freedom across D2–D8 (including UI, physics, networking, and platform prioritization) while still honoring Cubyz's GPLv3 license and keeping GPLv3 game code strictly separated from ZLIB `zimr`.

---

### D2 — Repository Layout, `zimr` Dependency & Zig Toolchain
| Option | Description | Pros | Cons |
|---|---|---|---|
| **(a) Separate `simonclavet/Cubyz` repo depending on `zimr` via `build.zig.zon`, on `zimr`'s pinned Zig `0.18.0-dev.1829+2d368e17e` *(Recommended)*** | `Cubyz/build.zig.zon` drops all `Cubyz-Libs` tarballs and lists `.zimr = .{ .path = "../zimr" }` (or pinned GitHub `.url`+`.hash` for CI/releases). Reusable engine upgrades go into `simonclavet/zimr`; Cubyz port commits go into `simonclavet/Cubyz` on a dedicated branch (`zimr-port`). Cubyz's small `0.17.1` → `0.18-dev` delta is migrated once. | Clean GPLv3 (`Cubyz`) vs ZLIB (`zimr`) license boundary; follows `AGENTS.md` (never build `zimr` with another Zig); upgrades benefit all `zimr` apps; Cubyz already uses `std.Io` so `0.17.1→0.18-dev` is small. | Requires `0.18-dev` Zig until Zig 0.18 releases and upstream bumps from `0.17.1`. |
| **(b) Vendor a copy of `zimr` inside `Cubyz/thirdparty/zimr`** | Copy `zimr/src/` into the Cubyz fork. | Single repo to clone. | Sync nightmare between two copies of `zimr`; bloats Cubyz repo by 200k+ LOC. |
| **(c) Backport `zimr` to Zig `0.17.1`** | Downgrade `zimr` to match Cubyz's current pin. | Matches upstream's exact `0.17.1` today. | Violates `AGENTS.md` toolchain rule; massive churn in `zimr`; obsolete as soon as Cubyz bumps to Zig 0.18. |
| **(d) Put Cubyz inside `zimr/examples/cubyz/`** | Live directly inside `zimr` as a first-class example (`zbuild cubyz`), evolving `src/` and `examples/cubyz/` in lockstep on `zimr`'s pinned Zig `0.18-dev`, with explicit `examples/cubyz/LICENSE` (GPLv3) isolation and `build.zig.zon` `.paths` hygiene. | Fastest iteration (`src/` upgrades + `examples/cubyz/` in one repo/build/lavapipe gate, same workflow as `zimr_raytracer_v2`); zero cross-repo `.zon` friction. | Must maintain strict GPLv3 (`examples/cubyz/`) vs ZLIB (`src/`) isolation and exclude `examples/cubyz/` (+ its 17 MiB assets) from `zimr`'s published ZLIB package `.paths`. |

**DECIDED: (d) — Live directly in `examples/cubyz/` inside `zimr` (Simon, Dec 21, revising earlier D2=a).** Same rapid single-repo iteration loop as `examples/zimr_raytracer_v2/` so `zimr/src/` can be upgraded in lockstep with Cubyz. Keep explicit `examples/cubyz/LICENSE` (GPLv3), never copy GPLv3 code into ZLIB `src/`, and keep `examples/cubyz/` out of `zimr`'s published ZLIB `.paths`. (`simonclavet/Cubyz` remains our clean upstream reference clone.)

---

### D3 — Graphics Backend & Shader Strategy
| Option | Description | Pros | Cons |
|---|---|---|---|
| **(a) Port all 52 GLSL shaders (~1,800 active LOC) to pure-Zig `zimr` shaders (`_vs`/`_fs` + `kompute`), compiled at build time to SPIR-V (Vulkan) + WGSL (WebGPU) *(Recommended)*** | Single Zig source per shader; build-time Zig SPIR-V → `spv2wgsl` → WGSL; zero runtime `glslang` / 7 C++ SPIRV-Tools libs; close `zimr` GPU ABI gaps (§3.2). Fix the 1 hard WebGPU blocker (`occlusionTestVertex.vert:52` → move near-AABB check to `fillIndirectBuffer.comp`). On WebGPU, start with looped `drawIndexedIndirect` (fast bring-up), then upgrade to compute-compacted single-draw MDI; request raised `maxTextureArrayLayers` with 4×256-layer fallback for mobile. | **100% pure Zig, zero C++ shader deps, zero runtime compile hitch**, native Vulkan + WebGPU parity from one source, CPU-testable shaders, strengthens `zimr`'s 3D stack enormously. | Upfront work to port 52 small shaders (~1,800 LOC) and extend `zimr`'s `wgpu`/`spv2wgsl`. Drops hypothetical runtime GLSL mod shaders (not used in Cubyz today). |
| **(b) Hand-write raw WGSL + build a WGSL→SPIR-V compiler in `zimr`** | Author shaders in WGSL and compile WGSL→SPIR-V for native Vulkan. | Familiar shader syntax for WebGPU devs. | Huge compiler project in `zimr`; contradicts `zimr`'s entire Zig-authored shader architecture. |
| **(c) Offline `glslangValidator` at build time → `.spv` → `spv2wgsl` → `.wgsl`** | Keep GLSL files, invoke external `glslangValidator` during `zig build`. | Less shader rewriting initially. | **Violates "zero dependency except `zimr`"** (requires external C++ binary to build) and still requires editing GLSL for every WebGPU hazard anyway. |
| **(d) Keep Cubyz's raw Vulkan backend on desktop + separate WebGPU renderer for Web** | Maintain two rendering backends. | Less native graphics rewrite. | Doubles renderer maintenance; still requires GLFW + VMA + glslang on native (violates zero-dep goal). |

**DECIDED: (a) — Port all 52 GLSL shaders to pure-Zig `zimr` shaders (`_vs`/`_fs` + `kompute`), using `zimr` as much as possible (Simon, Dec 21).** Single Zig source compiling at build time to SPIR-V (Vulkan) + WGSL (WebGPU), zero C++ shader deps, and every reusable GPU/transpiler upgrade lands cleanly in `zimr`.

---

### D4 — Native Physics Engine Integration (`zimrphysics`)
| Option | Description | Pros | Cons |
|---|---|---|---|
| **(a) Hybrid with First-Class `voxel_grid` Collider in `zimrphysics` + Floating Origin** | Add `voxel_grid` narrowphase + `ShapeStore.removeShape` + floating origin; keep Cubyz's AABB player controller mirrored as kinematic proxy in Phase 1, then optional `CharacterVirtual` in Phase 2; dynamic rigid bodies for items/props/mobs/vehicles. | Zero chunk-collider RAM; instant `O(1)` edits; isolates early movement-feel tuning from graphics bring-up. | Maintains two collision implementations briefly until `CharacterVirtual` replaces the old player path. |
| **(b) Full `zimrphysics` everywhere from day 1 (`voxel_grid` collider + floating origin + immediately replace Cubyz's `physics.zig` player with `CharacterVirtual`)** | Delete Cubyz's ad-hoc AABB collision code altogether; add `voxel_grid` narrowphase (with internal-edge seam clamping + per-block friction/bounciness), `ShapeStore.removeShape`, and integer chunk-aligned floating-origin rebasing in `zimrphysics.zig`. Wrap `CharacterVirtual` directly with Cubyz's volume-weighted fluid buoyancy and `EyeData` spring, and run ONE unified 60 Hz `zimrphysics.World` for player, mobs (`CharacterVirtual` + `Ragdoll`), tumbling 3D item drops, entity raycasting, props/debris, minecarts (`PathConstraint`), and buoyant boats! | Maximum "use `zimr` as much as possible"; single unified physics codepath from day 1; player naturally walks on sloped/moving rigid bodies (boats, carts, falling blocks) immediately; cleanly solves `#1728` & `#2992`. | Requires careful tuning of `CharacterVirtual` parameters (stair step-up, crouch edge guard, mushroom bounce, sprint/swim feel) with dedicated unit/feel tests. |
| **(c) Lazy per-chunk static `Compound`/`Mesh` colliders (no `voxel_grid` shape)** | Build a static `Body` per chunk near dynamic bodies; rebuild on block edits. | No new shape kind in `zimrphysics` (only needs `ShapeStore.removeShape`). | Extra RAM in WASM, chunk-edit rebuild latency spikes, seam-snagging risks on triangle meshes. |
| **(d) Keep Cubyz's current AABB `physics.zig` only** | Don't integrate `zimrphysics`. | Less work. | Fails Simon's goal ("a native physics engine will make cubyz shine"). |

**DECIDED: (b) — Full `zimrphysics` everywhere from day 1 (`voxel_grid` collider + `ShapeStore.removeShape` + floating origin + `CharacterVirtual` replacing Cubyz's `physics.zig`) (Simon, Dec 21).** Single unified physics path across player, items, props, entities, and vehicles, using `zimrphysics` to the fullest.

---

### D5 — Web Execution Model: Threading, Assets & Persistence
| Option | Description | Pros | Cons |
|---|---|---|---|
| **(a) Phased Cooperative WASM → `zimr.jobs` Web Workers + Async Asset Pack + OPFS/IndexedDB Saves *(Recommended)*** | **Step 1 (fast bring-up):** Replace 3 `VirtualList` sites with `std.SegmentedList`, replace singleplayer loopback UDP with an in-memory queue, replace 5 blocking join waits with a frame-polled state machine, and run server + `ThreadPool` cooperatively within a per-frame time budget (default Web RD = 6–8). **Step 2 (silky 60 fps):** Offload pure chunk terrain generation & chunk meshing (copy-in chunk + 6 borders → copy-out blocks/`FaceData`) to **`zimr.jobs` Web Workers** — **zero `SharedArrayBuffer` / COOP-COEP needed**, works on GitHub Pages, static hosts, and single-file embeds! **Assets:** Async `z.web.fetch` of a compressed core pack (~10–14 MB, with progress bar) + lazy on-demand streaming of `.ogg` music tracks (never bundling 106 MB into WASM!). **Saves:** Add OPFS / IndexedDB virtual FS to `zimr` + `.zip` world import/export via `z.userfile`. | Works on EVERY browser & static host (no COOP/COEP headaches!); fast startup (~10–14 MB instead of 120 MB); full save persistence beyond 5 MB `localStorage`; clean incremental bring-up; native keeps full multi-core `std.Thread`. | Step 1 single-threaded chunkgen can stutter on rapid flight until Step 2 Web Worker offload lands; needs clean copy-in/copy-out boundary for chunk meshing/gen workers. |
| **(b) Full WASM Threads (`SharedArrayBuffer` + pthreads)** | Keep Cubyz's shared-memory `std.Thread` pool on Web via WASM atomics. | Minimal changes to `ThreadPool` / `server.zig`. | Requires strict COOP/COEP headers (breaks standalone HTML, many iframes/embeds), requires building full WASM pthread runtime in `zimr`'s `bridge.zig`, fragile on mobile browsers. |
| **(c) Pure single-threaded WASM only (never add Web Workers)** | Stay at Step 1 forever with low render distance. | Simplest. | Stutters during exploration/chunkgen on Web; hurts the "good web version" goal. |
| **(d) Embed all 120 MB of assets inside the WASM/HTML bundle** | `@embedFile` everything for offline single-file HTML. | Zero runtime network fetches. | Unusable 120+ MB download & browser OOM on mobile/desktop. |

**DECIDED: (a) — Phased Cooperative WASM → `zimr.jobs` Web Workers (no COOP/COEP) + Async Core Asset Pack + OPFS/IndexedDB Saves (Simon, Dec 21).** Fast cold load (~10–14 MB core pack, lazy `.ogg` music streaming via `z.music`), persistent browser worlds via OPFS/IndexedDB + `.zip` import/export, and smooth 60 fps Web Worker chunkgen/meshing via `zimr.jobs`.

---

### D6 — Networking & Replacing `mbedtls` (`SecureChannel`)
| Option | Description | Pros | Cons |
|---|---|---|---|
| **(a) Abstract `Transport` (In-Memory Local + Native `std.Io.net` UDP + Binary `wss://` WebSocket) + Pure-Zig X25519/ChaCha20Poly1305 `SecureChannel`, built into `zimr.net` *(Recommended)*** | Add clean-room reusable networking primitives directly to `zimr/src/net*`: (1) zero-copy in-memory local transport (singleplayer on both Web & native, zero sockets/TLS); (2) pure-Zig `std.Io.net` UDP socket transport (drops `winsock2.h`); (3) binary WebSocket frames (`opcode = 0x2`) in `net_core.zig` + `web.zig` for browser↔desktop cross-play; (4) ~200 LOC pure-Zig `std.crypto` X25519 + HKDF-SHA256 + ChaCha20Poly1305 encrypted stream (with handshake transcript export for Cubyz's existing `Ed25519`/`ECDSA`/`MLDSA44` auth). | Deletes `mbedtls` + `tf_psa_crypto` + `winsock2`; keeps direct desktop UDP + STUN AND adds browser↔desktop WebSocket cross-play; every `zimr` multiplayer game gains UDP, binary WS, in-memory local transport, and encrypted channels. | Wire-incompatible with unported vanilla Cubyz servers (irrelevant under D1=d). |
| **(b) Drop Cubyz's custom UDP/STUN stack — WebSockets/WebRTC only via `zimr.net`** | Delete Cubyz's UDP congestion/MTU/STUN layer and use binary WS only. | Deletes ~1,800 LOC of custom UDP code. | Loses direct UDP/STUN P2P and suffers TCP head-of-line blocking on lossy position updates. |
| **(c) Full pure-Zig TLS 1.3 Server + Client (X.509 cert gen + RSA-PSS)** | Implement server-side TLS 1.3 + DER X.509 in pure Zig. | Wire-compatible with unported upstream servers. | Thousands of lines of tricky TLS/X.509 server code; unnecessary under D1=d. |
| **(d) Keep `mbedtls` on native, disable encryption on Web** | Leave C crypto in native builds. | Zero crypto rewrite. | Violates "zero dependency except `zimr`". |

**DECIDED: (a) — Build reusable `Transport` (in-memory local + pure-Zig `std.Io.net` UDP + binary WebSockets) and pure-Zig X25519/HKDF-SHA256/ChaCha20Poly1305 `SecureChannel` directly into `zimr/src/net*` (Simon, Dec 21).** Deletes `mbedtls`, `tf_psa_crypto`, and `winsock2` while upgrading `zimr.net` for all future multiplayer apps.

---

### D7 — GUI & Font/Text Strategy
| Option | Description | Pros | Cons |
|---|---|---|---|
| **(a) Keep Cubyz's 48 Custom GUI Windows & `TextBuffer` over `zimr` + Pure-Zig `unscii-16` (+ ImGui Dev Overlay)** | Port ~6 `graphics.draw` primitives and 4 UI shaders onto `zimr`, preserving Cubyz's retained widget tree. | Minimal upfront UI rewrite. | Keeps Cubyz's rigid retained GUI (`#2543`) alongside `zimr.ui` and duplicates 2D UI rendering. |
| **(b) Hybrid: Custom In-Game HUD/Inventory + `zimr.ui` for Menus/Settings/Debug** | Rewrite ~35 menu/form windows in `zimr.ui`, keep custom HUD/inventory. | Cleaner menus and forms. | Mixes two visual styles and two UI systems. |
| **(c) Rewrite ALL GUI Windows + HUD in `zimr.ui` AND Upgrade `zimr.ui` for Real-Game Visual Polish *(DECIDED)*** | Delete Cubyz's entire `src/gui/` retained widget tree, 8 bespoke 2D UI shaders (`Rect`, `RectBorder`, `Line`, `Image`, `Text`, `button`, `window_border`, `graph`), `FreeType`, and `HarfBuzz`. Upgrade **`zimr/src/ui.zig`** itself so it looks genuinely great for a real game: **9-slice / textured window & button skinning**, **rich inline text markup** (`#RRGGBB` colors, bold/italic, drop shadows), **crisp game-font & multi-size text styling**, **game-grade custom widgets** (textured inventory/hotbar item slots with drag-drop, stack badges & durability bars, animated health/energy bars, subtle hover/press transitions & dark-glass/pixel-framed game theme presets, crosshair/HUD overlay helpers, and gamepad/keyboard focus navigation). | Maximum "use `zimr` as much as possible"; deletes ~8 bespoke UI shaders (cutting shaders to port from 52 → ~34!), FreeType, HarfBuzz, and Cubyz's rigid retained GUI (`#2543`); upgrades `zimr.ui` into a genuinely game-ready UI engine for ALL future `zimr` games! | Larger upfront UI pass in Stage C2 (inventory drag/split/crafting, workbench grid, hotbar, sign/chat input, 3D block item icons), mitigated by building reusable game widgets cleanly in `zimr.ui`. |

**DECIDED: (c) — Rewrite all Cubyz GUI & HUD in `zimr.ui`, upgrading `zimr/src/ui.zig` with game-grade skinning (9-slice textures, rich colored/shadowed text, item slots, HUD bars, transitions, gamepad focus) so `zimr.ui` looks great for a real game (Simon, Dec 21).** Cuts ~8 bespoke UI shaders plus FreeType/HarfBuzz and solves `#2543` permanently.

---

### D8 — Desktop Platform Matrix (Windows, Linux, Web, macOS, Android)
| Option | Description | Pros | Cons |
|---|---|---|---|
| **(a) Web + Windows + Linux (L4–L8) first, PLUS native macOS (`platform/macos.zig`) inside this plan** | Deliver Web/Win/Linux first, then implement Cocoa + MoltenVK/KosmicKrisp + CoreAudio inside this plan. | Ships native macOS from this plan. | Large macOS OS-bringup stage that cannot be smoke-tested without Mac hardware. |
| **(b) Web (WebGPU) + Windows + Linux (closing `zimr` Linux L4–L8), deferring native macOS to `zimr`'s `platforms_plan.md` *(DECIDED)*** | Close `zimr` Linux L4–L8 (pointer lock, clipboard, ALSA audio, evdev gamepads, file dialogs) so Windows, Linux, and WebGPU are 100% full-featured (plus Android WebView comes essentially free). macOS users get the WebGPU browser build immediately, and native macOS works automatically once `platform/macos.zig` lands in `zimr`. | Keeps the plan focused on Cubyz + reusable `zimr` GPU/UI/physics/net/Linux upgrades; avoids blocking on untestable macOS hardware bring-up. | No native `.app` macOS binary until `zimr` implements `platform/macos.zig`. |
| **(c) Build macOS in `zimr` First Before Starting Cubyz Port** | Finish all `platforms_plan.md` OS backends before touching Cubyz. | All 4 platforms from Stage C2. | Delays Cubyz bring-up by weeks with zero gameplay feedback. |

**DECIDED: (b) — Target Web (WebGPU) + Windows + Linux (finishing `zimr` Linux L4–L8), deferring native macOS to `zimr`'s `platforms_plan.md` (Simon, Dec 21).** macOS gets the WebGPU browser build immediately and native macOS automatically whenever `platform/macos.zig` lands.

---

## 5. Target Fat-and-Flat Architecture (`examples/cubyz/` — 12 Core Files, 0 Globals)

Upstream Cubyz splits 64,857 LOC across **275 `.zig` files** with **503 module-level mutable `var` globals** and several `threadlocal` globals (`stackAllocator`, `sync.threadContext`, `garbage_collection.lists`). We collapse the entire game into **12 fat, flat, zero-global `.zig` files** inside `examples/cubyz/` (plus stateless `_vs.zig`/`_fs.zig`/`_io.zig` shader stage pairs required by `zimr`'s per-stage SPIR-V build tool).

### 5.1 Complete File Map (`275 files, 503 globals` → `12 core files, 0 globals`)

| # | File (`examples/cubyz/`) | Absorbs From Upstream Cubyz | Est. LOC | Explicit State Structs Owned (Zero Module `var`s) |
|---|---|---|---|---|
| 1 | `cubyz.zig` | `main.zig`, `game.zig`, `settings.zig`, `sync.zig`, `files.zig`, `log.zig`, `assets.zig`, `utils.zig`, `utils/*` (`heap`, `list`, `version`), `random.zig`, `tag.zig`, `zon.zig`, `vec.zig` (replaced by `zm`) | ~3,500 | `pub const app: z.AppSpec(AppState)`, `AppState`, `AssetStore`, `GameSettings`, `SyncLedger`, `VirtualFs`, `ZonValue`, `ClientSession`, `ServerSession` |
| 2 | `voxel.zig` | `chunk.zig`, `blocks.zig`, `rotation.zig`, `models.zig`, `blueprint.zig`, `migrations.zig`, ALL 14 `mods/cubyz/rotations/*.zig` (deletes `mod_finder.zig`), ALL 14 `callbacks/**` | ~4,500 | `BlockRegistry`, `ModelRegistry`, `Chunk`, `PaletteVoxelGrid`, `BlockRotationKind` (flat `enum` + `switch`, zero vtable/codegen), `BlockCallbackKind`, `Blueprint` |
| 3 | `items.zig` | `items.zig`, `items/recipes.zig`, `Inventory.zig`, `itemdrop.zig`, `block_entity.zig`, ALL 11 `proceduralItem/**` | ~3,500 | `ItemRegistry`, `RecipeBook`, `InventoryStore` (`std.SegmentedList`), `ItemDropPool`, `BlockEntityStore`, `ToolModifierKind` |
| 4 | `terrain.zig` | ALL 60 files under `server/terrain/**` (`noise/*`, `climategen/*`, `mapgen/*`, `cavegen/*`, `cavebiomegen/*`, `chunkgen/*`, `sdf_models/*`, `simple_structures/*`, `structuremapgen/*`, `biomes.zig`, `sbb.zig`, `*Map.zig`) | ~6,500 | `TerrainGenerator`, `BiomeRegistry`, `SurfaceMapCache`, `CaveMapCache`, `ClimateMapCache`, `StructureMapCache`, `LightMapCache`. All generation functions take `*const TerrainGenerator` + explicit scratch buffer → directly runnable inside `zimr.jobs` Web Workers! |
| 5 | `world_sim.zig` | `server/{server,world,storage,SimulationChunk,BlockUpdateSystem,players,permission,Entity}.zig`, ALL 33 `server/command/**` | ~4,500 | `ServerWorld`, `SimulationChunkTable`, `BlockUpdateQueue`, `RegionStorage`, `PlayerTable`, `CommandTable` |
| 6 | `physics.zig` | Replaces upstream `physics.zig`, `entity.zig`, `client/Entity.zig`, `client/entity_manager.zig`, `entityComponent/**`, `systems/**` completely on `z.zimrphysics` (D4 = b) | ~2,000 | `PhysicsWorld` (wraps `z.zimrphysics.World`, `origin_chunk: [3]i32`, `CharacterVirtual` player, `FluidMediumProps`, `EyeSpring`, tumbling item-drop bodies, entity raycast, prop/debris bodies, mob/minecart/boat prototypes), `EntityTable` (`std.SegmentedList`) |
| 7 | `meshing.zig` | `renderer/{chunk_meshing,lighting,mesh_storage}.zig`, `particles.zig` | ~3,500 | `MeshStorage` (6-LOD toroidal rings), `ChunkMeshData`, `LightingSolver`, `ParticlePool`. Pure meshing function `meshChunkPure(input_chunk_with_borders, registries, out_faces, out_lights)` runs identically on CPU threads or `zimr.jobs` Web Workers! |
| 8 | `renderer.zig` | `renderer.zig`, `graphics.zig`, `graphics/{vulkan,CommandBuffer,pipelines,Window}.zig`, `entityModel.zig`, `systems/modelRenderer.zig` — rebuilt flat on `z.wgpu` + `z.Compute` + `z.WgpuTexture` + `z.codecs` | ~3,500 | `WorldRenderer`, `GpuArenaBuffer(T)` (3-frame deferred-free ring), `RenderTargets`, `ChunkGpuBuffers`, `EntityModelBank`, `BlockIconBaker` |
| 9 | `net_protocol.zig` | `network.zig`, `network/{protocols,authentication}.zig` — built directly on upgraded `z.net` (D6 = a) | ~2,500 | `ClientConnection`, `ServerConnections`, `ReliableChannel`, `AccountKeyRing`, `StunProber` |
| 10 | `game_ui.zig` | Replaces ALL 65 files of upstream `src/gui/**` (48 windows + 12 widgets + 5 core) on upgraded game-grade `z.ui` (D7 = c) | ~2,500 | `GameUiState`, `GameSkin` (9-slice atlas + game font + theme), `MenuScreen`, `HudState`, `InventoryDragState`, `ChatLog`, `DebugInspectorState` |
| 11 | `kernels.zig` | Pure `zimr.jobs` worker registry calling `terrain.generateChunkPure` and `meshing.meshChunkPure` | ~400 | Stateless pure copy-in / copy-out worker functions |
| 12 | `cubyz_compute.zig` | `kompute` GPU compute module: `animateBlockTextures`, `buildChunkIndirectDraws` (absorbing `occlusionTestVertex:52` near-AABB check!), `compactVisibleChunkDraws` (WebGPU single-draw MDI) | ~450 | `kompute` `Buffers` (≤8 storage buffers) + 16-byte-aligned `Params`; runs on Vulkan SPIR-V, WebGPU WGSL, and CPU twin |
| — | `shaders/` (14 stateless `_vs`/`_fs` + `_io` pairs) | All remaining 14 graphics pipelines: `chunk_opaque`, `chunk_transparent`, `occlusion_test`, `star`, `block_selection`, `fake_reflection`, `entity`, `item_drop`, `sign`, `particles`, `bloom_extract`, `bloom_blur`, `deferred_composite`, `menu_background`, `item_icon_post`, `item_icon_dual` (8 bespoke UI shaders deleted by D7 = c) | ~1,600 total | Stateless `shaderMain` functions compiled build-time by Zig SPIR-V → `spv2wgsl` → WGSL |

**Net reduction:** `275 files` → **`12 flat core files`** (+ stateless shader pairs); `64,857 LOC` → **`~35,000 LOC`**; `503 module globals` → **`0 module globals`**; `16 C/C++ libs` → **`0 C/C++ libs`**.

### 5.2 Zero-Global Ownership Tree (How Every Upstream Global Disappears)
No file in `examples/cubyz/` declares a mutable file-scope `var` (enforced by `zimrlint`'s `.module_var` rule with **zero** `lint:off` suppressions). Every byte of runtime state lives inside `AppState` (client/GUI) or `ServerSession` (standalone headless server) and is passed explicitly by pointer:

```
AppState (owned by z.AppSpec(AppState) — ZERO module globals!)
├── gpa: std.mem.Allocator                      (replaces main.globalAllocator)
├── persistent_arena: std.heap.ArenaAllocator   (replaces main.globalArena)
├── world_arena: std.heap.ArenaAllocator        (replaces main.worldArena)
├── frame_arena: z.ui.FrameArena                (replaces threadlocal stackAllocator)
├── settings: GameSettings                      (replaces main.settings.*)
├── vfs: VirtualFs                              (native disk OR Web fetched core pack + OPFS/IndexedDB)
├── assets: AssetStore                          (BlockRegistry, ModelRegistry, ItemRegistry, RecipeBook, BiomeRegistry)
├── audio: AudioController                      (wraps z.AudioState + z.music + z.sound)
├── ui: GameUiState                             (wraps z.UiHost + GameSkin + MenuScreen + HudState + ChatLog)
├── renderer: WorldRenderer                     (all GPU buffers, pipelines, render targets, textures, 3-frame GPU free ring)
├── client: ?ClientSession                      (present when inside a world)
│   ├── mesh_storage: MeshStorage               (6-LOD ring buffers + dirty queue)
│   ├── particles: ParticlePool                 (GPU + CPU particle arrays)
│   ├── physics: PhysicsWorld                   (client 60 Hz zimrphysics.World + CharacterVirtual + EyeSpring)
│   ├── entities: EntityTable                   (std.SegmentedList + quaternion interpolation)
│   ├── sync_ledger: SyncLedger                 (predicted inventory/block ops — NO threadlocal!)
│   ├── connection: ClientConnection            (z.net Transport + SecureChannel)
│   └── workers: WorkerScheduler                (zimr.jobs on Web / explicit native std.Thread pool)
└── local_server: ?ServerSession                (present in singleplayer/LAN; SAME struct drives `cubyz-server`!)
    ├── world: ServerWorld                      (32^3 chunks, RegionStorage, SimulationChunkTable, BlockUpdateQueue)
    ├── terrain: TerrainGenerator               (immutable config + explicit map caches)
    ├── physics_bubbles: PhysicsBubblePool      (one 60 Hz zimrphysics.World per active player cluster)
    ├── inventories: InventoryStore             (std.SegmentedList — replaces VirtualList)
    ├── item_drops: ItemDropPool                (rigid-body item drops synced with physics_bubbles)
    ├── players: PlayerTable                    (accounts, permissions, interpolation)
    └── server_net: ServerConnections           (in-memory SP + pure-Zig UDP + binary WS)
```

**Eliminated global mechanisms:**
1. **`threadlocal sync.threadContext` (~40 runtime asserts):** Deleted. Client functions accept `*ClientSession`; server functions accept `*ServerSession` — compile-time type safety replaces runtime thread-local assertions.
2. **`threadlocal stackAllocator`:** Deleted. Functions that need temporary scratch memory take `scratch: std.mem.Allocator` (backed by `frame_arena` on the main thread or a worker-local arena on each worker thread).
3. **4-epoch `heap.garbage_collection` (global atomic thread table + `threadlocal lists[4]`):** Deleted. Chunks and terrain maps use explicit owner-managed swap/free points on the owning loop (`ServerWorld` / `MeshStorage`), and GPU resources use `WorldRenderer.deferred_frees: [3]ArrayList(...)` indexed by `frame_index % 3`.
4. **`VirtualList` (`memoryapi.h`/`mmap`, 3 callsites):** Deleted. Replaced with `std.SegmentedList` (pointer-stable, zero virtual-address reservation, works identically on `wasm32-wasi` and native).
5. **`mods/rotations.zig` codegen (`scripts/mod_finder.zig`):** Deleted. All 14 rotation modes live as one explicit `BlockRotationKind` enum + flat `switch` inside `voxel.zig` (zero build-time codegen script, easy to read in one place).

### 5.3 Flat, Verbose, Easy-to-Read Code Contract (Enforced by `zimrlint`)
Every line written in `examples/cubyz/` and `zimr/src/` adheres to `src/notes/claude.md` lines 1–15 and `zimr`'s full linter ruleset (`zbuild lint-check`):
- **Verbose, self-documenting names:** `chunk_world_origin_blocks`, `visible_opaque_face_count`, `block_collision_box`, `player_vertical_velocity_mps` — never `wx`, `c`, `b`, `v`, `len`, `pos2`.
- **Named booleans for every non-trivial `if`:**
  ```zig
  const chunk_is_inside_render_sphere: bool = distance_squared <= max_render_distance_squared;
  const player_has_headroom_to_stand: bool = !worldHasSolidBlockInBox(world, standing_box);
  if (chunk_is_inside_render_sphere and player_has_headroom_to_stand) { ... }
  ```
- **Out-parameters prefixed `out_`:** `fn meshChunkPure(..., out_faces: *std.ArrayListUnmanaged(FaceData), out_lights: *std.ArrayListUnmanaged(u32))`.
- **Flat free functions over OOP:** Plain data structs + direct top-level functions operating on slices/indices; no deep method-chaining, no inheritance (`super: ...`), no generic `anytype` soup, no hidden allocations.
- **Full `zimrlint` cleanliness:** `.module_var`, `.untyped_local`, `.branch_braces`, `.line_length` (≤120 cols), `.as_cast` (`zm._f32`/`zm._u32`/`zm.trunci`), `.std_math`, `.std_debug_assert`, `.named_struct_init`, `.import_cycle`, `.anon_return`, `.zig_fmt` — all passing `zbuild lint-fix` + `zbuild lint-check`.

---

## 6. Exact Symbol-Level `zimr/src/` Upgrade Specification

Every engine addition below is **clean-room ZLIB**, lives in `zimr/src/`, has its own unit or lavapipe tests, and directly upgrades `zimr` for all future 3D games:

### 6.1 `src/codecs.zig` (Stage C0)
- **`png.decode` (line 201):** Support `bit_depth` in `{1, 2, 4, 8, 16}` across color types `{0 (gray), 2 (rgb), 3 (palette + tRNS), 4 (gray+alpha), 6 (rgba)}` via a flat helper `unpackPngScanlineToRgba8(...)` (16-bit channels take high byte `sample >> 8`).
- **`gltf`:** Ensure `GltfModel.Node` exposes `name: []const u8`, `parent_index: ?u32`, `translation: [3]f32`, `rotation: [4]f32`, `scale: [3]f32`, and indexed triangle primitives (`positions`, `normals`, `uvs`, `indices`).
- **Tests:** Add 1/2/4/16-bit synthetic PNG tests to `test-codecs` + corpus decode test covering all 1,137 Cubyz PNGs.

### 6.2 `src/net_core.zig`, `src/net.zig`, `src/web.zig`, `src/bridge.zig` (Stages C0 & C5)
- **`net_core.LocalChannelPair`:** In-memory bidirectional bounded message ring (`sendClientToServer`, `pollServerFromClient`, `sendServerToClient`, `pollClientFromServer`) — zero sockets, zero syscalls, works identically on native and single-threaded WASM.
- **`net_core.UdpSocket` (native only, `std.Io.net`):** Pure-Zig IPv4 UDP wrapper (`open`, `bind`, `localPort`, `sendTo`, `recvFromNonBlocking`, `setDontFragment`, `close`) — eliminates `winsock2.h`.
- **`net_core.SecureChannel` (~200 LOC, pure `std.crypto`):** Ephemeral `X25519` key exchange → `HkdfSha256` directional send/recv keys → length-prefixed `ChaCha20Poly1305` frames with monotonic 64-bit counter nonce + `transcriptHash() [32]u8` so higher-level protocols sign the handshake with `Ed25519`/`ECDSA`/`MLDSA44`.
- **Binary WebSockets (`opcode = 0x2`):** Add `ws.sendBinary(handle, bytes)` and `Event.binary_message` in `net_core.native_websocket` (`net_core.zig:1077`), `web.ws`, and `bridge.zig` (`ws.binaryType = "arraybuffer"`), plus `net_core.WebSocketServer` (RFC 6455 HTTP upgrade + binary frame codec over `std.Io.net` TCP listener) so native headless servers accept browser WebSocket players directly.
- **Tests:** Pure-CPU host tests in `test-net_core` (local channel round-trip, `SecureChannel` handshake/encrypt/tamper-reject, binary WS frame mask/unmask/accept).

### 6.3 `src/gpu_abi.zig`, `src/wgpu.zig`, `src/wgpu_vulkan.zig`, `src/bridge.zig`, `src/vk.zig` (Stage C1)
- **`gpu_abi.BlendMode`:** Add `.dual_source` (`src = one, dst = src1_color`), `.subtractive` (`op = reverse_subtract, src = one, dst = one`).
- **`gpu_abi.ColorWriteMask`:** `enum(u32) { all = 0, none = 1 }` (for occlusion test pass) + `depth_clamp: bool = false` on render pipeline descriptors.
- **`wgpu.render_pass` pass & viewport controls:**
  - `BeginRenderPassOpts`: add `depth_load_op: LoadOp = .clear`, `depth_clear_value: f32 = 1.0`, `depth_read_only: bool = false`.
  - `setViewport(pass, x, y, width, height, min_depth, max_depth)` (needed for held-item `0.0..0.001` depth slice and resolution scaling).
  - `drawIndirect(pass, indirect_buffer, offset_bytes)`
  - `drawIndexedIndirect(pass, indirect_buffer, offset_bytes)`
  - `multiDrawIndexedIndirect(pass, indirect_buffer, offset_bytes, draw_count, stride_bytes)` (native Vulkan calls `vkCmdDrawIndexedIndirect(..., draw_count, stride)`; WebGPU executes a loop of `drawIndexedIndirect` or single-draw compacted indirect buffer).
- **Textures, samplers & BGL sample types:**
  - `queueWriteTextureLayer(queue, texture, mip_level, array_layer, data, bytes_per_row, rows_per_image)` (fixes hardcoded `base_array_layer = 0` at `wgpu_vulkan.zig:2850` and `bridge.zig:3543`).
  - Cube map support: `createTexture` honors `view_dimension == .cube` (`VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT`, `array_layers = 6`) and `createTextureViewCube(texture)`.
  - `gpu_abi.TextureSampleType = enum(u32) { float = 0, unfilterable_float = 1, depth = 2, uint = 3, sint = 4 }` decoded in `bridge.zig:3686` (fixes `texture_depth_2d` WebGPU validation).
  - `SamplerDesc.max_anisotropy: u16 = 1` (enables Vulkan `sampler_anisotropy` when offered).
- **WebGPU adapter limits & capability query (`wgpu.DeviceCapabilities`):**
  - `bridge.zig:7233` inspects `adapter.features` and `adapter.limits` and requests optional `dual-source-blending`, `indirect-first-instance`, `depth-clip-control` plus raised `maxStorageBufferBindingSize`, `maxBufferSize`, `maxTextureArrayLayers` up to adapter max.
  - Exposes `wgpu.deviceCapabilities()` (`has_dual_source_blend`, `has_indirect_first_instance`, `has_depth_clip_control`, `max_texture_array_layers`, `max_storage_buffer_binding_size`) so apps pick optimal paths and fall back cleanly on Safari/mobile.
- **Vulkan scalability (`wgpu_vulkan.zig`):**
  - Chunked 64 MiB free-list GPU memory block suballocator (`GpuMemoryPool`) replacing 1 `vkAllocateMemory` per resource (`wgpu_vulkan.zig:2511`).
  - `beginUploadBatch()` / `endUploadBatch()` coalescing `vkCmdPipelineBarrier2` across bulk staging transfers instead of issuing `fullBarrier()` per write (`wgpu_vulkan.zig:2541`).
- **Tests:** New `vk-host-test` lavapipe checks under Vulkan validation covering indirect draw, depth load/read-only, `setViewport`, dual-source blend, `texture_2d_array` multi-layer upload, and cubemap sampling (**0 validation errors**).

### 6.4 `src/shader_interface.zig`, `src/spv2wgsl.zig`, `tools/gen_shader_externs.zig` (Stage C1)
- Schema declarations: `Sampler2DArray(tag, cfg)`, `SamplerCube(tag, cfg)`, `DepthTexture2D(tag)`, `DualSourceOutputs` (`@location(0) @blend_src(0/1)`), and vertex builtin `instance_index` (`gl_BaseInstance`).
- `spv2wgsl.zig`: split `(uv.xy, i32(layer))` in `emitImageSample` for `Dim2D` arrayed textures; emit `texture_cube<f32>` and `texture_depth_2d` (`textureLoad(..., coord, 0)`); emit `@blend_src(0)`/`@blend_src(1)` on `Index`-decorated outputs; emit `@builtin(instance_index)`.
- **Tests:** `test-spv2wgsl` unit tests + `naga` validation of every generated WGSL shader.

### 6.5 `src/x11.zig` & `src/platform/linux.zig` — Linux L4–L8 (Stage C1)
- **L4:** XInput2 raw pointer delta + `XGrabPointer` pointer lock (`x11.zig:1549`).
- **L5:** X11 `CLIPBOARD` selection read/write (`platform/linux.zig:119`).
- **L6:** ALSA (`libasound.so.2` via `dlopen`) dedicated pull-thread audio backend (`platform/linux.zig:146`).
- **L7:** `/dev/input/event*` evdev hardware gamepad polling (`platform/linux.zig:170`).
- **L8:** `xdg-desktop-portal` / `zenity` save/open file dialog (`platform/linux.zig:195`).

### 6.6 `src/ui.zig` & `src/text2d.zig` — Real-Game UI Upgrades (Stage C2, D7 = c)
- **9-Slice Textured Skinning:** Add `NineSlice` struct (`tex_id: u32`, `tex_size: [2]f32`, `uv_min/uv_max: [2]f32`, `border_px: [4]f32`, `tint: ColorU32`), `DrawCmd.nine_slice`, and optional `Style.skin: GameSkinSlots` (`window_bg`, `panel_bg`, `button_idle/hovered/active/disabled`, `slot_bg`, `slot_selected`, `bar_track`, `bar_fill`, `tooltip_bg`) — renders crisp textured game frames when present and falls back cleanly to styled vector chrome when null.
- **Rich Inline Text & Drop Shadows:** Add `ui.richText(text)` / `ui.richTextWrapped(text, max_width)` parsing `#RRGGBB` color tags, `**bold**`, `*italic*`, and `§` reset in one flat pass, plus `Style.text_shadow_color` and `Style.text_shadow_offset` rendered in `DrawCmd.text` replay for razor-sharp readability over 3D gameplay.
- **Pixel-Crisp Game Fonts (`text2d.zig`):** Add `loadFontPixel(gpa, ttf_or_bitmap_bytes, pixel_height)` with nearest-neighbor sampling and integer scale rendering so `unscii-16` stays pixel-crisp at 1×/2×/3×.
- **Game Theme Presets & Reusable Game Widgets (`ui.zig`):**
  - `Preset.game_dark` and `Preset.game_voxel` presets (generous breathing room, crisp framing, warm focus accent, subtle hover/press `TweenSlot` transitions, dim modal backdrop vignette).
  - `ui.itemSlot(opts) ItemSlotEvent` — textured square slot with optional 2D/3D icon texture (`tex_id`), bottom-right shadowed quantity badge, bottom durability bar, hover highlight glow, drag-drop payload, left-click / right-click-split / shift-click events, and rich tooltip.
  - `ui.statBar(opts)` — spring-smoothed health/energy/XP bar with delayed damage-trail fill, optional segmented ticks, and centered shadowed label.
  - `ui.beginHudLayer(anchor)` / `ui.drawCrosshair(style)` / `ui.toastStack(...)` — click-through screen-anchored HUD layer that never steals FPS mouse input.
  - Gamepad / keyboard focus navigation ring across buttons and inventory slot grids.
- **Tests:** Headless `ui.zig` unit tests for rich-text span parsing, 9-slice UV geometry, `itemSlot` click/split/drag events, and lavapipe screenshot smoke check.

### 6.7 `src/zimrphysics.zig` — Voxel Grid Collider, Shape Removal & Floating Origin (Stages C3 & C6, D4 = b)
- **`Shape.voxel_grid`:**
  ```zig
  pub const VoxelColliderBox = struct {
      min: [3]f32,
      max: [3]f32,
      friction: f32,
      restitution: f32,
      /// Bitmask of exposed faces (+X,-X,+Y,-Y,+Z,-Z) so internal coplanar seams never snag.
      active_face_mask: u6,
  };
  pub const VoxelGridShape = struct {
      context: *anyopaque,
      query_aabb_fn: *const fn (
          context: *anyopaque,
          min_cell: [3]i32,
          max_cell: [3]i32,
          out_boxes: []VoxelColliderBox,
      ) usize,
  };
  ```
  Narrowphase queries `query_aabb_fn` for any active dynamic body, CCD cast, raycast, or `CharacterVirtual` overlapping the grid, runs box-vs-shape collision per returned box, and clamps contact normals against `active_face_mask` so sliding characters/crates/wheels never catch on coplanar block seams!
- **`ShapeStore.removeShape(id)`:** Add free-list slot recycling + backing-memory release for `compound`/`mesh`/`convex_hull` shapes so dynamic collapsing voxel structures never leak.
- **`World.rebaseOrigin(delta: Vec)`:** Flat single-pass shift of all bodies, constraints, broadphase AABBs, and attached `CharacterVirtual` instances by `-delta` (maintains sub-millimeter `f32` precision across infinite `i32` worlds).
- **`CharacterVirtual` Z-up & surface-property hooks:** Verify/support arbitrary `up = (0, 0, 1)` across step-up/slope/stick-to-floor, expose contacted `VoxelColliderBox` friction/restitution (for ice, resin, bouncing mushrooms), and support crouch ledge-guard queries.
- **Tests:** `test-zimrphysics` tests for `voxel_grid` stairs/fences + zero coplanar seam snagging, `ShapeStore.removeShape` leak check under `std.testing.allocator`, `rebaseOrigin` bitwise trajectory invariance, and Z-up `CharacterVirtual` walk/jump/step-up/bounce/push-box checks.

### 6.8 `src/bridge.zig` & `src/web.zig` — Web OPFS/IndexedDB Virtual Storage (Stage C5, D5 = a)
- Add `web.storage` async file store backed by browser **OPFS (`navigator.storage.getDirectory()`)** with automatic IndexedDB fallback (`readFile`, `writeFile`, `deleteFile`, `listFiles`, `hasFile`) supporting multi-100 MB voxel world `.region` saves beyond `localStorage`'s 5 MB cap.

### 6.9 Living Multiplayer Voxel Game Tutorial (`src/notes/tutorials/cubyz-voxel-tutorial.html`)
Written alongside the code from Stage C0 through Stage C7 (same architecture as `raytracer-v2-tutorial.html`, `robots.html`, and `goban_tutorial.html`):
- **Goal:** A self-contained, ground-up engineering course on building a **zero-dependency multiplayer voxel sandbox in pure Zig** — from bit-packed `32³` palette chunks and procedural biome terrain, through greedy meshing, GPU indirect rendering and occlusion culling, to reliable encrypted multiplayer (`X25519` + `ChaCha20Poly1305` + binary WebSockets + UDP), Jolt-style `zimrphysics` voxel colliders & `CharacterVirtual`, game-grade immediate-mode UI, and Web Worker streaming.
- **Zero-drift live code (`doc_folds` + `doc_sync` + `doc_gate` + `docfmt`):**
  - Opens with `<!--docfmt:style-->` (zero `<style>`, zero `<script>`, zero webfont fetches, highlighted at build time by `docfmt`).
  - Every data structure and algorithm is embedded straight from `examples/cubyz/*.zig` and the upgraded `src/*.zig` files via `<details class="src-fold" data-src="..." data-decl="...">`, kept up to date by `zbuild doc-folds`, verified by `zbuild doc-sync` and `zbuild doc-gate`, and linked from `src/web/readme.html` under `<h3>Games</h3>`.
  - Illustrated with clean inline SVG architecture/data-layout diagrams and measured stage-by-stage telemetry tables.
- **8-Part Outline (authored in lockstep with Stages C0–C7):**
  - **Part I (C0):** *Zero-Dependency Voxel Foundations* — collapsing 275 files & 503 globals into 12 flat explicit-state files, `Block` (`u32` typ+data), all 14 rotation modes as a flat switch, greedy `16³` block hitboxes, `32³` palette-compressed chunks, and DEFLATE `4×4×4` `.region` storage.
  - **Part II (C0):** *Procedural Worlds & Encrypted Multiplayer Without C* — flattening 60 terrain modules into pure copy-in/copy-out generators, pure-Zig `LocalChannelPair` (killing loopback UDP for singleplayer), `X25519` + `HKDF-SHA256` + `ChaCha20Poly1305` `SecureChannel` with signed handshake transcripts, and binary WebSocket + UDP transport.
  - **Part III (C1–C2):** *Portable GPU Abstraction & Real-Game Immediate-Mode UI* — `zimr` GPU ABI indirect draws, dual-source blending, `texture_2d_array` in `spv2wgsl`, 9-slice textured skinning, shadowed rich text, pixel-crisp `unscii-16`, and textured drag-and-drop inventory slots in `zimr.ui`.
  - **Part IV (C3):** *6-LOD Chunk Meshing, Vertex-Pulled Indirect Rendering & WebGPU Occlusion Culling* — `FaceData` (8 B/quad), deduplicated lighting, moving `occlusionTestVertex:52` into `kompute` compute, shrinking startup SSBOs from 208 MiB → 9.25 MiB, and 4×256 texture-array fallback.
  - **Part V (C3):** *Real 3D Physics on an Infinite Voxel Grid (`zimrphysics`)* — zero-RAM `Shape.voxel_grid` callbacks, `active_face_mask` internal-edge seam clamping, integer chunk-aligned floating-origin rebasing, and Z-up `CharacterVirtual` with volume-weighted fluid buoyancy and `EyeSpring`.
  - **Part VI (C4):** *Volumetric Water, Dual-Source Glass, Raymarched Items & Post-Processing* — read-only depth fog, dual-source + alpha fallback blending, raymarched 2D item drops, held-item `0.0..0.001` depth slicing, `rgba16_float` bloom, and lazy 3D block icon baking.
  - **Part VII (C5):** *Zero-COOP/COEP WebGPU Release* — `zimr.jobs` Web Worker chunkgen & meshing, progressive ~12 MB core asset packs, lazy `.ogg` music streaming via `AudioWorklet`, OPFS/IndexedDB world persistence, and browser ↔ desktop cross-play.
  - **Part VIII (C6–C7):** *Server Physics Bubbles, Rigid-Body Sandbox & Measured Benchmarks* — 60 Hz `PhysicsBubblePool`, tumbling 3D item drops, collapsing `Compound` structures with `ShapeStore.removeShape`, mob/minecart/boat prototypes, and measured comparisons against upstream Cubyz `6d806b3`.

---

## 7. Concrete Staged Implementation Roadmap (`C0` → `C7`)

Every stage has exact file deliverables, living tutorial chapters, and an automated, quantitative pass/fail gate. No stage advances on "looks fine".

### Stage C0 — Repo Setup, `zimr` Codec/Net Upgrades, Zero-C Headless Core & Tutorial Parts I–II
- **`zimr/src/` & config edits:**
  - `src/codecs.zig`: 1/2/4/16-bit PNG decoding (with `tRNS` alpha support) + glTF node verification.
  - `src/net_core.zig` / `src/net.zig` / `src/web.zig` / `src/bridge.zig` / `src/platform/*`: `LocalChannelPair`, pure-Zig `UdpSocket`, pure-Zig `SecureChannel` (X25519 + HKDF-SHA256 + ChaCha20Poly1305 + `transcriptHash`), binary WebSocket framing (`opcode = 0x2`) + `WebSocketServer`.
  - `LICENSE`, `examples/cubyz/LICENSE` (GPLv3), `build.zig.zon` (exclude `examples/cubyz/` from published ZLIB `.paths` while keeping `requirePackaged` green), `build.zig` (wire `cubyz-server`, `test-cubyz`, `doc_pages`, `doc_folds_pages`), `tools/doc_sync.zig`, `src/web/readme.html`.
- **`examples/cubyz/` files created (flat, zero-global, verbose):**
  - `voxel.zig` (blocks, 14 inline rotation modes, 16³ greedy collision AABBs, 32³ chunks, palette compression, blueprints).
  - `items.zig` (items, procedural tools, recipes, `SegmentedList` inventories, item drops, block entities).
  - `terrain.zig` (pure explicit-state procedural terrain: noise, climate, biomes, surface/cave/structure generation).
  - `world_sim.zig` (server world, `4×4×4` DEFLATE `.region` storage, simulation chunks, block updates, commands).
  - `net_protocol.zig` (Cubyz binary protocols + `Ed25519`/`ECDSA`/`MLDSA44` auth wired over `z.net`).
  - `cubyz.zig` (core `AssetStore`, `VirtualFs`, `ZonValue`, `GameSettings`, headless `cubyz-server` entrypoint).
- **Tutorial (`src/notes/tutorials/cubyz-voxel-tutorial.html`):** Create tutorial page + **Parts I & II** (with inline SVG architecture/chunk-layout diagrams + live `doc-folds` embeds + reference table).
- **Gate:** `zbuild --complete lint-check test-codecs test-net_core test-cubyz doc-folds doc-sync doc-gate doc-pages` green; 1,137/1,137 Cubyz PNGs decode cleanly; `cubyz-server` boots, generates a world, saves `.region` files, reloads cleanly, and shuts down with **0 C libs, `link_libc = false`, `link_libcpp = false`, 0 `.module_var` violations**.

### Stage C1 — `zimr` GPU ABI, `spv2wgsl` & Linux L4–L8 Upgrades
- **`zimr/src/` edits:**
  - `src/gpu_abi.zig`, `src/wgpu.zig`, `src/wgpu_vulkan.zig`, `src/bridge.zig`, `src/vk.zig` (§6.3).
  - `src/shader_interface.zig`, `src/spv2wgsl.zig`, `tools/gen_shader_externs.zig` (§6.4).
  - `src/x11.zig`, `src/platform/linux.zig` (Linux L4 pointer lock, L5 clipboard, L6 ALSA audio, L7 evdev gamepads, L8 file dialogs, §6.5).
- **Tutorial:** Add **Part III (first half)** — portable indirect draw, dual-source blend, texture arrays, and SPIR-V→WGSL lowering.
- **Gate:** `zbuild --complete lint-check test-spv2wgsl vk-host-test doc-sync doc-gate` green (**0 Vulkan validation errors** on lavapipe); `naga` passes every new WGSL construct (indirect draw, depth load/read-only, dual-source blend, `texture_2d_array`, `texture_cube`, `texture_depth_2d`).

### Stage C2 — Game-Grade `zimr.ui` Upgrades & Cubyz Title Screen / Menus / HUD / Inventory
- **`zimr/src/` edits:**
  - `src/ui.zig` & `src/text2d.zig`: 9-slice skinning, rich inline text with drop shadows, pixel-crisp `loadFontPixel`, `Preset.game_dark`/`game_voxel`, `itemSlot`, `statBar`, `beginHudLayer`/`crosshair`/`toastStack`, gamepad focus (§6.6).
- **`examples/cubyz/` files created:**
  - `game_ui.zig` (complete game-styled title screen, save select/create, settings/controls/audio/graphics, pause, HUD, hotbar, inventory/crafting/workbench/chest, chat, sign editor, multiplayer/account, `F3`/`F8`/`F9` overlays).
  - `cubyz.zig` (`z.AppSpec(AppState)` frame loop, input, audio via `z.music`/`z.sound`).
  - `shaders/menu_background_{vs,fs,io}.zig` (animated panorama background).
- **Tutorial:** Complete **Part III** — real-game immediate-mode UI skinning, 9-slice geometry, shadowed rich text, and inventory drag-drop.
- **Gate:** `zbuild cubyz-headless` (lavapipe + validation) + `zbuild cubyz -Dplatform=web -Dmode=release` + native X11/Windows render the polished game-styled title screen, navigate all menus, create a world, and interact with inventory slots with **0 validation errors, 0 naga errors, `doc-sync`/`doc-gate` green**.

### Stage C3 — Core 3D Voxel World Rendering + `zimrphysics` Voxel Player Bring-Up
- **`zimr/src/` edits:**
  - `src/zimrphysics.zig`: `Shape.voxel_grid` (with `active_face_mask` internal-edge clamping), `ShapeStore.removeShape`, `World.rebaseOrigin`, Z-up `CharacterVirtual` hooks (§6.7).
- **`examples/cubyz/` files created:**
  - `meshing.zig` (6-LOD `MeshStorage`, lighting solver, pure `meshChunkPure`, particles).
  - `cubyz_compute.zig` (`kompute`: `animateBlockTextures`, `buildChunkIndirectDraws` absorbing `occlusionTestVertex:52` near-AABB check, `compactVisibleChunkDraws`).
  - `renderer.zig` (`WorldRenderer`, `GpuArenaBuffer`, chunk buffers with shrunken 9 MiB `chunkBuffer` & 256 KiB `nodeBuffer`, 4×256-layer texture-array fallback).
  - `physics.zig` (`PhysicsWorld` on `z.zimrphysics`, floating origin, `CharacterVirtual` player + fluid buoyancy + `EyeSpring`).
  - `shaders/`: `chunk_opaque_*`, `occlusion_test_*`, `star_*`, `block_selection_*`, `fake_reflection_*`.
- **Tutorial:** Add **Parts IV & V** — 6-LOD greedy meshing, vertex-pulled indirect rendering, WebGPU occlusion culling, and `zimrphysics` `voxel_grid` + `CharacterVirtual` with seam clamping & floating origin.
- **Gate:** Walk, jump, climb stairs, and fly through Cubyz's infinite LOD 0..5 voxel world on native Vulkan (lavapipe + GPU) and WebGPU browser with **0 Vulkan validation errors, 0 WGSL errors, `test-zimrphysics` green, `doc-sync`/`doc-gate` green**.

### Stage C4 — Full Visual Parity (Water/Glass, Entities, Items, Signs, Particles, Bloom, Deferred Fog)
- **`examples/cubyz/` edits:**
  - Port remaining shaders in `shaders/`: `chunk_transparent_fs` (read-only `depthTexture` volumetric fog + dual-source blend + single-source alpha fallback), `entity_*` (6 `.glb` models via `z.codecs.gltf`), `item_drop_*` (fixed `1.0/0.0`, `textureSampleLevel`, `frag_depth`, held-item `0.0..0.001` viewport depth), `sign_*`, `particles_*`, `bloom_extract_*`, `bloom_blur_*` (`rgba16_float`), `deferred_composite_*` (4 split direction varyings), `item_icon_post_*`, `item_icon_dual_*`.
  - Complete `BlockIconBaker` (`128×128` lazy opaque + black/white transparent 3D block item icons feeding `game_ui.zig`'s `itemSlot`).
- **Tutorial:** Add **Part VI** — volumetric water fog, dual-source glass transparency, raymarched items, bloom, and lazy 3D block icon baking.
- **Gate:** Visual parity verification across all effects (opaque terrain, underwater fog, colored glass, held item, dropped items, signs, particles, bloom, night stars, 3D inventory icons) on both native and WebGPU, 0 validation errors, `doc-sync`/`doc-gate` green.

### Stage C5 — First-Class Web Release (Web Workers, Core Asset Pack, OPFS Saves, Cross-Play)
- **`zimr/src/` edits:**
  - `src/bridge.zig` & `src/web.zig`: `web.storage` OPFS + IndexedDB async file store (§6.8).
- **`examples/cubyz/` files created/completed:**
  - `kernels.zig` (`zimr.jobs` Web Worker kernels wrapping `terrain.generateChunkPure` and `meshing.meshChunkPure`, zero COOP/COEP headers).
  - Build step packing `assets/cubyz/` + compact `unscii-16` pixel font into a compressed ~10–14 MB core bundle fetched via `z.web.fetch` with a styled progress bar; lazy on-demand `z.web.fetch` streaming of `.ogg` music into `z.music` + `AudioWorklet`.
  - Non-blocking join/disconnect state machine; OPFS save persistence + one-click `.zip` world import/export via `z.userfile`; browser ↔ native `cubyz-server` cross-play over binary WebSockets.
- **Tutorial:** Add **Part VII** — zero-COOP/COEP Web Worker streaming, progressive asset bundles, OPFS persistence, and browser ↔ desktop cross-play.
- **Gate:** Cold browser load <3 s on broadband, smooth 60 fps chunk exploration without main-thread frame drops, reload preserves saved world intact, music streams cleanly, Web client joins native `cubyz-server`, `doc-sync`/`doc-gate` green.

### Stage C6 — Full `zimrphysics` Rigid-Body Gameplay Showcase
- **`examples/cubyz/` edits (`physics.zig`, `items.zig`, `world_sim.zig`, `net_protocol.zig`, `game_ui.zig`):**
  - Server-authoritative 60 Hz `PhysicsBubblePool` (one `zimrphysics.World` per player cluster) + quaternion replication through `EntityTable` interpolation.
  - **Tumbling 3D item drops** (sleeping rigid-body boxes rolling/settling on stairs/slabs, with cap/sleep optimization).
  - **Entity raycasting** via `zimrphysics.BroadPhase`.
  - **Dynamic physics props & voxel debris** (falling/collapsing block structures as `Compound` shapes using `ShapeStore.removeShape`, explosion knockback, throwable boulders/crates).
  - **Runnable gameplay foundations:** `CharacterVirtual` + `Ragdoll` mob prototype, `PathConstraint` minecart on voxel rails, multi-point voxel-buoyancy boat prototype.
  - `F9` `zimr.ui` physics debug inspector (colliders, contacts, islands, `CharacterVirtual` state, step timing via `z.plot_ui`).
- **Tutorial:** Add **Part VIII (first half)** — 60 Hz server physics bubbles, quaternion replication, tumbling items, collapsing voxel compounds, and vehicle/mob prototypes.
- **Gate:** Automated tests for floating-origin bitwise invariance, stairs/fence zero-seam-snagging, `CharacterVirtual` parkour/crouch-guard/bounce/swim, 100-body stacking stability, 0 memory leaks under `ShapeStore.removeShape` churn, 60 fps on native + WebGPU, `doc-sync`/`doc-gate` green.

### Stage C7 — Benchmarks, Polish & Public Release Showcase
*(Native macOS Cocoa/MoltenVK/CoreAudio is deferred to `zimr/src/notes/platforms_plan.md` per D8 = b; macOS runs the full WebGPU browser version immediately and gains native support automatically once `platform/macos.zig` lands.)*
- Measure side-by-side vs upstream Cubyz `6d806b3`: cold build time, binary size, C dependency count (`16 → 0`), file/global count (`275 files / 503 globals → 12 core files / 0 globals`), VRAM usage, native FPS, WebGPU FPS, physics step time.
- Complete **Part VIII** of `cubyz-voxel-tutorial.html` with measured side-by-side benchmark tables and publish via `zbuild doc-pages`.
- Ship polished WebGPU build + Windows & Linux native binaries + headless `cubyz-server`.

---

## 8. Complete C-Dependency Elimination Tracker (`16 → 0`)

| C/C++ Dependency | Eliminated In | Replaced By |
|---|---|---|
| `stb_image` / `stb_image_write` | C0 | `zimr` `codecs.png` (+ 1/2/4/16-bit upgrade) |
| `cgltf` | C0 | `zimr` `codecs.gltf` |
| `tinyfiledialogs` | C0 | `zimr` `userfile` |
| `FreeType` + `HarfBuzz` | C0–C2 | `zimr` `text2d` / `glyph_atlas` + game-grade `zimr.ui` (D7 = c) |
| `miniaudio` + `stb_vorbis` | C0 (Win/Web), C1 (Linux) | `zimr` `sound` + `codecs.audio.vorbis` |
| `mbedTLS` + `TF-PSA-Crypto` | C0 | `zimr.net` pure-Zig `std.crypto` X25519 + HKDF-SHA256 + ChaCha20Poly1305 |
| `winsock2` / `memoryapi` / `wincrypt` / `inotify` | C0 | `zimr.net` (`std.Io.net`), `std.SegmentedList`, Argon2id+AES256GCM, optional watcher |
| Legacy `OpenGL` + `glad` | C0 | Removed |
| `GLFW` | C1–C2 (Win/Linux/Web) | `zimr` `platform` |
| `Vulkan-Loader` / `VMA` / `glad` | C1–C3 | `zimr` `wgpu` + `wgpu_vulkan` + `vk.zig` + `bridge.zig` |
| `glslang` + 7 `SPIRV-Tools` C++ libs | C2–C4 | Build-time Zig shaders → SPIR-V → `spv2wgsl` → WGSL (14 graphics pairs + 1 `kompute` module; 8 UI shaders deleted) |

**End state:** `link_libc = false`, `link_libcpp = false`, `Cubyz-Libs` removed completely, **only dependency = `zimr`**.

---

## 9. Key Risks & Verification Strategy

1. **WGSL `early_fragment_tests` & Occlusion Culling:** WGSL does not expose an explicit `early_fragment_tests` attribute. Verify across Chrome (Dawn/Vulkan/D3D12/Metal) and Firefox (wgpu) that `occlusionTestFragment` does not write `visibilityState = 1` on depth-failed fragments; if any driver writes late, fall back cleanly to either standard depth-tested occlusion queries or Hi-Z compute occlusion culling.
2. **WebGPU Buffer & Texture Limits on Low-End / Mobile Devices:** Cap default Web render distance (`RD = 6` desktop, `RD = 4` mobile), shrink over-allocated `chunkBuffer`/`nodeBuffer`, and ship the 4×256-layer texture-array fallback + single-source transparency fallback so Safari and mobile GPUs work without crashing.
3. **Chunk Generation CPU Cost on Web:** Terrain/cave/structure gen is heavy in WASM. Measure ms/chunk early in C5 and offload `terrain.generateChunkPure` + `meshing.meshChunkPure` to `zimr.jobs` Web Workers so main-thread frame time stays ≤16.6 ms.
4. **License & Package Hygiene (`GPLv3` inside `zimr/examples/cubyz/`):** Keep `examples/cubyz/LICENSE` (GPLv3) explicit, never copy GPLv3 code into clean-room ZLIB `zimr/src/`, and exclude `examples/cubyz/` (+ its 17 MiB assets) from `zimr/build.zig.zon`'s published ZLIB package `.paths`.
5. **No Silent Regressions (per `claude.md`):** Every stage runs automated gates — `zbuild lint-check` (0 `.module_var` violations), headless lavapipe + Vulkan validation (0 errors), `naga` WGSL check on all shaders, 1,137-PNG decode test, deterministic `zimrphysics` tests, `doc-folds`/`doc-sync`/`doc-gate`, and visual/performance measurements before advancing.

---

## 10. Decisions Summary (`D1–D8` — All Answered)

| ID | Decision | Agreed Choice | Status |
|---|---|---|---|
| **D1** | Fork & upstreaming | **(d)** Independent hard fork — full architectural freedom; keep GPLv3 attribution clean | **DECIDED: (d)** |
| **D2** | Repo layout & Zig version | **(d)** Live directly in `zimr/examples/cubyz/` on Zig `0.18.0-dev.1829+2d368e17e` (GPLv3/ZLIB `.paths` isolation) | **DECIDED: (d)** |
| **D3** | Graphics & shaders | **(a)** Pure-Zig `zimr` shaders + `kompute` (build-time SPIR-V + WGSL), using `zimr` as much as possible | **DECIDED: (a)** |
| **D4** | Native physics | **(b)** Full `zimrphysics` everywhere from day 1 (`voxel_grid` + `removeShape` + floating origin + `CharacterVirtual` replacing `physics.zig` + rigid-body world) | **DECIDED: (b)** |
| **D5** | Web architecture | **(a)** Phased cooperative WASM → `zimr.jobs` Web Workers (no COOP/COEP) + async ~12 MB core asset pack + lazy music streaming + OPFS/IndexedDB saves | **DECIDED: (a)** |
| **D6** | Networking & crypto | **(a)** Reusable `zimr.net` upgrades: `LocalChannelPair`, pure-Zig `UdpSocket`, binary WebSockets + `WebSocketServer`, pure-Zig X25519/ChaCha20Poly1305 `SecureChannel` | **DECIDED: (a)** |
| **D7** | GUI & text | **(c)** Rewrite ALL Cubyz GUI & HUD in `zimr.ui` AND upgrade `zimr/src/ui.zig` with real-game skinning (9-slice, rich shadowed text, item slots, stat bars, HUD layer, gamepad focus) | **DECIDED: (c)** |
| **D8** | Platform scope | **(b)** Web (WebGPU) + Windows + Linux (closing `zimr` L4–L8) + headless server; native macOS deferred to `platforms_plan.md` | **DECIDED: (b)** |

---

## 11. Journal

- **2026-12-21:** Forked `PixelGuys/Cubyz` → `simonclavet/Cubyz`, cloned to `/home/antigravity/simonclavet/Cubyz` (HEAD `6d806b3`), completed full codebase study of Cubyz (275 files, 64,857 LOC, 503 module globals, 16 C deps, 52 shaders, 1,137 PNGs, threading/GC, networking, GUI/text, physics/voxel world, `CONTRIBUTING.md`) and `zimr` (`98ca64d`) capability/gap audit. Wrote Plan v1 (`src/notes/cubyz_port_plan.md`).
- **2026-12-21:** Resolved all 8 open decisions one at a time with Simon: **D1=(d)**, **D2=(d)** (revised from `a` to live in `examples/cubyz/` for lockstep `zimr` iteration), **D3=(a)** ("Use `zimr` as much as possible"), **D4=(b)**, **D5=(a)**, **D6=(a)** (put reusable net features in `zimr`), **D7=(c)** (upgrade `zimr.ui` for real-game visuals), **D8=(b)**. Also moved conversation to independent Antigravity project `Cubyz zimr` with both repos attached.
- **2026-12-21:** Precision v10 pass per Simon ("few large files. No globals, verbose simple easy to read flat code"): specified exact 12-file fat-and-flat layout (collapsing 275 files & 503 globals → 12 core files & 0 globals), explicit `AppState` ownership tree, symbol-level `zimr/src/` upgrade spec (§6), and concrete stage deliverables/gates (C0–C7). Committed & pushed `src/notes/cubyz_port_plan.md` (`55528f9`).
- **2026-12-21 (FINAL v11):** Simon approved all decisions, requested a living HTML tutorial on multiplayer voxel games written alongside the code (`src/notes/tutorials/cubyz-voxel-tutorial.html`), directed working directly in `zimr` with frequent merges/pushes, and gave the explicit go-ahead ("Proceed"). Marked plan FINAL (v11), fetched pinned Zig `0.18.0-dev.1829+2d368e17e`, installed lavapipe + Vulkan validation layers, and began Stage C0.
- **2026-12-22 (Stage C0 COMPLETE):**
  - **Engine upgrades pushed (`7243c8e`, 100% clean-room ZLIB):** `src/codecs.zig` upgraded for 1/2/4/8/16-bit PNGs + `tRNS` + `inflateZlib` buffered window fix for `Z_SYNC_FLUSH` streams (verified **1,137 / 1,137 real Cubyz PNGs decoded, 0 failed, 4,728,683 pixels**); `src/net_core.zig` + full platform/bridge stack upgraded with binary WebSockets (`opcode=0x2`), `LocalChannelPair`, pure-Zig `UdpSocket`, `SecureChannel` (`X25519` + SHA-256 `transcriptHash` + `HkdfSha256` + `ChaCha20Poly1305`), and `WebSocketServer` (`test-codecs` + `test-net_core`: **257/262 passed, 5 skipped**; `net-ws-smoke -Dplatform=web`: **343/343 steps**).
  - **Zero-global headless Cubyz core (`examples/cubyz/{voxel,items,terrain,world_sim,net_protocol,cubyz}.zig`):** 6 flat files, **0 module globals**, **0 `lint:off` suppressions**, **0 C/C++ dependencies** (`link_libc = false`, `link_libcpp = false`; `ldd zig-out/bin/cubyz-server` -> `not a dynamic executable`). Replaced `VirtualList` `mmap` with a pointer-stable 32-slot heap shelf pool (`InventoryStore`). Added `examples/cubyz/LICENSE` (GNU GPLv3), updated `LICENSE`, and narrowed `build.zig.zon` `.paths` to exclude `examples/cubyz/` from ZLIB `zimr` package fetches.
  - **Living tutorial Parts I–II (`src/notes/tutorials/cubyz-voxel-tutorial.html`):** Written with 3 inline SVG diagrams, 20 auto-generated `src-fold` code blocks, and full API reference; wired into `doc_pages`, `doc_folds_pages`, `tools/doc_sync.zig`, and `src/web/readme.html`.
  - **Gates verified:** `zbuild --complete lint-check test-cubyz cubyz-server doc-sync doc-gate doc-pages --summary line` -> **74/74 steps succeeded, 14/14 tests passed, 0 lint errors across 869 files, 2,352 tutorial lines checked / 0 drifted, 20/20 doc-gate pages passed**; `cubyz-server --world c0_smoke --seed 77777 --ticks 20 --save-dir /tmp/cubyz_c0_smoke --smoke` -> `chunks_gen=18 chunks_reloaded=1 regions_written=1 ticks=20 enc_bytes=4215 stream_ok=true reload_ok=true stats_ok=true`.
- **2026-12-22 (Stage C1 COMPLETE):**
  - **GPU ABI, Vulkan `GpuMemoryPool` & WebGPU Bridge (`6a89ee2`, clean-room ZLIB):** Added `DeviceCapabilities`, `BlendMode.dual_source`/`.subtractive`, `ColorWriteMask.none`, `depth_clamp`, `depth_load_op`/`depth_clear_value`/`depth_read_only`, `TextureSampleType`, `SamplerDesc.max_anisotropy`, `setViewport`, `drawIndirect`/`drawIndexedIndirect`/`multiDrawIndexedIndirect`, `queueWriteTextureLayer`, cube maps, 64 MiB typed Vulkan `GpuMemoryPool` suballocator (buffer/image granularity separation), `beginUploadBatch`/`endUploadBatch`, and WebGPU adapter feature/limit negotiation in `src/bridge.zig`. Verified with 3 pixel-checked lavapipe tests (`vk-host-test -Dtest-filter="stage C1"`: **3/3 passed, 0 validation errors**).
  - **Shader Pipeline, `spv2wgsl` & `spv_vulkan` (`3d6ce2a`, clean-room ZLIB):** Added `Texture2DArray`, `TextureCube`, `DepthTexture2D` in `src/shader_builtins.zig`, `Sampler2DArray`/`SamplerCube`/`DepthTexture2D` in `src/shader_interface.zig`, `gen_shader_externs.zig`, `shader_introspect.zig`, `shader_runtime_wgpu.zig`, `spv2wgsl.zig` (arrayed coord split, depth types without `<f32>`, `i32(lod)`, `Index` + `blend_src_1` dual-source `@blend_src(0/1)` + `enable dual_source_blending;`), and `spv_vulkan.zig` (`blend_src_1` -> `Location 0 Index 1` / primary `Index 0` with zero compiler fork).
  - **Linux Desktop Parity L4–L8 (`2110d4f`, clean-room ZLIB):** Added `src/alsa.zig` (`dlopen("libasound.so.2")`), upgraded `src/x11.zig` (cursors, center-warp pointer lock, `CLIPBOARD` + `CLIPBOARD_MANAGER`, `keepAwake`, XDND v5 `file://` drop parsing), wired `src/platform/linux.zig` (zero `refuse` stubs remaining; ALSA pull thread with silent container fallback, `/dev/input/event*` evdev gamepads + `FF_RUMBLE`, `xdg-open`), and added `zenity`/`kdialog` Open/Save dialogs in `src/native_loop.zig`.
  - **Living Tutorial Part 3 (`src/notes/tutorials/cubyz-voxel-tutorial.html`):** Added Part 3 (*Portable GPU, Shaders & Linux Parity for Voxel Worlds*) with inline SVG pipeline diagram and 8 live `src-fold` blocks; wired 7 engine files into `tools/doc_sync.zig`.
  - **Final Stage C1 Gate:** `zbuild --complete lint-check doc-sync doc-gate doc-pages test-gpu test-spv2wgsl test-spv_vulkan test-alsa test-x11 platform-contract-test test-cubyz hello-world-headless` -> **317/317 steps succeeded, 163/163 tests passed, 0 lint errors, 2,545 tutorial lines checked / 0 drifted, 20/20 doc-gate pages passed, 60 frames / 0 Vulkan validation errors**; `vk-host-test -Dtest-filter="stage C1"` -> **31/31 steps, 3/3 GPU tests passed**; `hello-world -Dplatform=web` -> **343/343 steps succeeded**.
- **2026-12-22 (Stage C2 COMPLETE):**
  - **Game-grade `zimr.ui` & `loadFontPixel` (`b6972e8`, clean-room ZLIB):** Added `NineSlice` + `computeNineSliceQuads`, `GameSkin`, `DrawCmd.nine_slice`, `Preset.game_dark` & `Preset.game_voxel`, `Style.text_shadow_color`/`text_shadow_offset`/`skin`, `parseRichText` + `Ui.richText`/`richTextWrapped`/`richTextAt`, `Ui.itemSlot` (drag-and-drop, stack badge, durability bar, right-click split, Shift-click), `Ui.statBar` (smooth + segmented), `Ui.beginHudLayer` (9 screen anchors, click-through skipped in `wantCaptureMouse` & `prev_window_rects`), `Ui.drawCrosshair`, `Ui.toastStack`, D-pad/keyboard directional focus navigation, and `z.loadFontPixel` (1:1 unscaled crisp `.point` font without FreeType/HarfBuzz). Verified `test -Dtest-filter="stage C2"` (**6/6 tests passed**), `hello-world-headless` (**60 frames, 0 validation errors**), `hello-world -Dplatform=web` (**343/343 steps**). (`z.loadFontPixel` was taken out again on Dec 23, 2026: it kept only the pixels that were at least half covered, which broke the thin strokes of Atkinson Mono, and nothing else used it. Cubyz draws its text with `z.loadFont`.)
  - **Cubyz Game UI, Procedural 9-Slice Atlas & Panorama Client (`c6b9c97`, GPLv3 in `examples/cubyz/`):** Added `examples/cubyz/game_ui.zig` (procedural 256x64 8-tile `UiSkinAtlas`, Title, Singleplayer Worlds, Multiplayer & Account with SHA-256 key fingerprint + local encrypted handshake, tabbed Settings, click-through In-Game HUD with crosshair + 3 stat bars + 9-slot hotbar + chat/slash commands, Pause modal with `.region` save, 36-slot drag-and-drop Inventory + Crafting modal, Sign Editor, `F3` telemetry, `F8` skin inspector, and toasts), pure-Zig `examples/cubyz/shaders/menu_background_fs.zig` (3 stepped-voxel mountain parallax ridges, day/dusk/night sky, sun disc+halo, stars, blocky clouds), and gated `ClientApp` in `examples/cubyz/cubyz.zig` (`cubyz_opts.enable_client` + `comptime z.host.drives_own_frames`), plus gallery registration in `src/web/manifest.json`. Zero `.module_var` / zero `lint:off` across `examples/cubyz/`; `cubyz-server` remains `not a dynamic executable`.
  - **Living Tutorial Section 3.4 (`src/notes/tutorials/cubyz-voxel-tutorial.html`):** Added *3.4 Real-Game Immediate-Mode UI: 9-Slice Atlases, Rich Text & Voxel HUD* with inline SVG diagram, 6 live `src-fold` blocks, and `game_ui.zig` API Reference; wired `src/ui.zig`, `src/wgpu_app.zig`, `examples/cubyz/game_ui.zig`, and `examples/cubyz/shaders/menu_background_fs.zig` into `tools/doc_sync.zig`.
  - **Final Stage C2 Gate:** `lint-check doc-sync doc-gate doc-pages test-cubyz cubyz-headless` -> **294/294 steps succeeded**, **2,831 tutorial lines checked / 0 drifted**, **20/20 doc-gate pages**, **60/60 Vulkan frames with 0 validation errors/warnings**; `cubyz -Dplatform=web -Dmode=release` -> **356/356 steps** (`cubyz.wasm` = **1.60 MiB**, `standalone/cubyz.html` = **3.67 MiB**); `cubyz -Dplatform=linux` -> **228/228 steps**.
- **2026-12-22 (Stage C3 COMPLETE):**
  - **Clean-room ZLIB `zimr` physics & shader upgrades (`1fd51fe`, `f72ad84`):** Upgraded `src/zimrphysics.zig` with zero-RAM `Shape.voxel_grid` callback queries (`VoxelFaceMask` 6-bit internal-edge seam clamping, `clampVoxelContactNormal`, `collideVoxelGridLeaf`, `castConvexVsVoxelGrid` tangential-hit filtering, 3D Amanatides-Woo DDA `rayVsVoxelGrid`), `ShapeStore.removeShape` with `free_ids` recycling, `World.rebaseOrigin` + `CharacterVirtual.rebaseOrigin`, per-voxel friction/restitution propagation, `characterHasGroundAt` crouch ledge-guard, and fixed pre-existing distance-GJK early exit in `gjkCores` (exact Euclidean separation for stair-climbing capsules). Added `src/zimrphysics.zig` to `fast_test_roots` (`test-zimrphysics`: **36/36 passed**; `test-robot_physics`: **44/44 passed**). Fixed redundant CPU-path discards in `tools/gen_shader_externs.zig` for `Sampler2DArray`/`SamplerCube`/`DepthTexture2D` on Zig 0.18 SPIR-V.
  - **Playable 3D Cubyz Voxel World (`6ec4e86`, `b1cf07a`, GPLv3 in `examples/cubyz/`):** Added `examples/cubyz/meshing.zig` (8-byte packed `FaceData`, sky+torch RGB BFS light solver, 4-corner smooth AO, zero-global `MeshStorage`), `examples/cubyz/physics.zig` (`VoxelPhysicsWorld` on `zimrphysics` with chunk-aligned floating-origin rebase, Z-up `CharacterVirtual`, `EyeSpring`, buoyancy, crouch ledge-guard, 3D DDA block picking), `examples/cubyz/cubyz_compute.zig` (4-buffer `kompute` GPU/CPU frustum culler writing borrowed `STORAGE | INDIRECT` `DrawIndirectArgs` with near-camera AABB guard), `examples/cubyz/renderer.zig` (9 MiB `GpuFaceArena`, 20-layer 16x16 procedural `BlockTextureArray` via `beginUploadBatch`/`queueWriteTextureLayer`/`endUploadBatch`, zero-VBO vertex-pulled chunks, 3D sky dome, targeted block highlight), pure-Zig shaders (`chunk_opaque_{vs,fs}`, `sky_dome_{vs,fs}`, `block_selection_{vs,fs}`), and full playable FPS loop + block break/place + dry-land forest/plains spawn in `cubyz.zig` & `game_ui.zig`. Fixed `menu_background_fs.zig` Y flip and visually verified 1280x720 Vulkan lavapipe screenshots (115,351 faces across 49 chunks via `gpu-compute` indirect culling, oak trees, AO, horizon fog, floating origin `(-320, 288, 0)`).
  - **Living Tutorial Parts IV & V (`src/notes/tutorials/cubyz-voxel-tutorial.html`):** Added Part 4 (*6-LOD Chunk Meshing, Vertex-Pulled Indirect Rendering & WebGPU Occlusion*) and Part 5 (*Real 3D Physics on an Infinite Voxel Grid (`zimrphysics`)*) with 2 inline SVG diagrams, 11 live `src-fold` blocks, measured gate table, and updated `tools/doc_sync.zig` + API Reference.
  - **Final Stage C3 Gate:** `lint-check doc-sync doc-gate doc-pages test-zimrphysics test-cubyz cubyz-server cubyz-headless` green, **0 Vulkan validation errors/warnings**, `cubyz -Dplatform=web -Dmode=release` **396/396 steps** (`cubyz.wasm` = **2.0 MiB**), `cubyz -Dplatform=linux` **255/255 steps**, `cubyz-server` `not a dynamic executable`, **0** `.module_var` / **0** `lint:off` in `examples/cubyz/`.
- **2026-12-22 (Stage C4 COMPLETE):**
  - **Stage C4-A (`997cf2b`, GPLv3 in `examples/cubyz/`):** Added 12th and final core file `examples/cubyz/entities_fx.zig` (`OrientedBoxInstance` 48B zero-VBO GPU box descriptor, `WorldFxState`, joint-pivoted articulated `WorldMob` wildlife/explorers via `appendPivotedLimbBox`, spinning magnetically collected `DroppedItemFx`, tumbling `VoxelParticle` break/place bursts, 3D wooden signposts from `ServerWorld.block_entities`, and sideways-angled 3D Forged Iron Pickaxe / held-block viewmodels rendered inside a `0.0..0.001` depth-sliced viewport). Added pure-Zig `chunk_transparent_dual_fs` (`BlendMode.dual_source` Beer-Lambert water + Schlick Fresnel + solar glints + tinted glass), automatic `chunk_transparent_alpha_fs` fallback when `!caps.flags.dual_source_blend`, and `entity_box_{vs,fs}`. Added 2 MiB `transparent_arena`, back-to-front transparent chunk sorting, underwater Beer-Lambert marine fog, and spawn alpine spring pond + tinted-glass lantern pavilion.
  - **Stage C4-B (3D Isometric `BlockIconBaker` + `.rgba16_float` HDR Bloom & Underwater Caustics):** Added `meshing.ItemIconSlot` + `iconSlotForStack` and `renderer.BlockIconBaker` (`512x256` 8x4 atlas of `64x64` gap-free lit 3D isometric voxel cubes + custom 3D tool/item silhouettes with 1-px dark outlines, registered via `z.registerTexture` into `game_ui.zig`'s hotbar and 36-slot inventory). Added 4 pure-Zig post-process shader pairs (`hdr_fullscreen_vs`, `hdr_bloom_bright_fs`, `hdr_bloom_blur_fs`, `hdr_composite_fs`), offscreen full-res `.rgba16_float` + `.depth24_plus` `hdr_scene_rt`, half-res separable Gaussian ping-pong `bloom_a_rt`/`bloom_b_rt` with Vulkan layout priming (`bloom_primed`), unclamped HDR torch/sun/glint emitters, animated underwater caustic shimmer, vibrancy-preserving `softShoulderToneMap`, and Settings/F3 bloom controls. Visually verified 1280x720 Vulkan lavapipe screenshots (3D world + 36-slot inventory).
  - **Living Tutorial Part VI (`src/notes/tutorials/cubyz-voxel-tutorial.html`):** Added Part 6 (*Volumetric Water, 3D Entities, HDR Bloom & Baked 3D Block Icons*) with inline SVG HDR frame graph, 11 live `src-fold` blocks, `entities_fx.zig` API Reference, fixed inline `<code>` TOC truncations in Parts 2 and 5, and tracked all Stage C4 files in `tools/doc_sync.zig`.
  - **Final Stage C4 Gate:** `doc-folds` **3/3**, `lint-check doc-sync doc-gate doc-pages test-cubyz cubyz-server cubyz-headless` **358/358 steps** (**19/19 `test-cubyz`**, **4,620 tutorial lines checked / 0 drifted**, **20/20 doc-gate pages**, **60/60 Vulkan frames with 0 errors, 0 warnings**, `115,457` opaque + `9,102` transparent faces, `60` 3D entity boxes, `water=dual-src`, `bloom=rgba16f`), `cubyz -Dplatform=web -Dmode=release` **444/444 steps** (`cubyz.wasm` = **2.1 MiB**), `cubyz -Dplatform=linux` **287/287 steps**, `cubyz-server` `not a dynamic executable`, **12 core files**, **0** `.module_var` / **0** `lint:off` in `examples/cubyz/`.
- **2026-12-22 (Stage C5 COMPLETE):**
  - **Clean-room ZLIB `zimr` web storage upgrade (`d531f12`):** Added `js_storage_{backend,write,read,delete,list,poll,data_len,data_copy,release}` in `src/bridge.zig` (OPFS `navigator.storage.getDirectory()` with transparent IndexedDB `zimr_vfs` fallback, nested directory creation, `NotFoundError` preservation, sandboxed-iframe safety) and `web.storage` in `src/web.zig` (`writeFile`, `readFile`, `deleteFile`, `listFiles`, `poll`, `dataLen`, `copyData`, `takeAlloc`, `release`, host-safe stubs + test). Verified both OPFS (`backend=1`) and IndexedDB (`backend=2`) in Node.js mock suite + `lint-check test-sound -Dtest-filter="web.storage" hello-world -Dplatform=web` (**363/363 steps**).
  - **Zero-COOP/COEP WebGPU Workers, `.cubyzsave`, Pure-Zig Audio & WebSocket Cross-Play (GPLv3 in `examples/cubyz/`):**
    - Added `examples/cubyz/kernels.zig` (`.job_kernels = true` in `build.zig`, `test-cubyz-kernels`): pure off-thread `generateAndMeshChunk` + `meshChunkWithNeighbors` + zero-copy decoders compiling into a **60,233-byte (58.8 KiB) zero-import `cubyz_kernels.wasm`** (`has_import_section = False`) instantiated with `{}` inside browser Web Workers (no `SharedArrayBuffer`, no COOP/COEP headers) and native `std.Io.Threaded` threads on desktop. Startup builds the 3x3x3 spawn core (27 chunks) synchronously and streams the outer 5x5x3 ring (48 chunks) off-main-thread via 4 concurrent worker slots.
    - Added `world_sim.exportWorldArchive` / `importWorldArchive` (pure-Zig DEFLATE `.cubyzsave` portable world format) + `z.web.storage` OPFS/IndexedDB persistence + `z.userfile` import/export picker/save rects in `game_ui.zig` & `cubyz.zig`.
    - Added pure-Zig `VoxelAudio` (`z.composer` + `z.sounds` procedural break/place/footstep/jump/pickup SFX + 8-bar pentatonic sky-chime ambient loop; caught & fixed wave-lifetime UAF before `Sequence.finalize()`; verified live headless WAV output `72,000` f32 samples, peak `0.0294`, `71,826` non-zero samples).
    - Added `net_protocol.serveWebSocketPeer`, `cubyz-server --listen --port <u16>` dedicated binary WebSocket server (zero C deps), live `RemoteServerLink` client over `z.net.ws` (`X25519` + `ChaCha20-Poly1305` + `MLDSA44`), and live TCP loopback WebSocket cross-play unit test. Visually verified 1280x720 Vulkan screenshots (`F3` showing `jobs=parallel(act=0,done=48)` + clean unobstructed `Paused` modal with `Export .cubyzsave Archive`).
  - **Living Tutorial Part VII (`src/notes/tutorials/cubyz-voxel-tutorial.html`):** Added Part 7 (*Zero-COOP/COEP WebGPU Release: Web Workers, OPFS Saves, Audio & Cross-Play*) with inline SVG runtime diagram, 7 live `src-fold` blocks, `kernels.zig` API Reference, measured gate table, and `tools/doc_sync.zig` tracking (`kernels.zig`, `src/web.zig`, `src/bridge.zig`, `src/jobs.zig`).
  - **Final Stage C5 Gate:** `doc-folds`, `lint-check doc-sync doc-gate doc-pages test-cubyz test-cubyz-kernels cubyz-server cubyz-headless` green (**21/21 `test-cubyz`** + `test-cubyz-kernels`, **60/60 Vulkan frames / 0 errors, 0 warnings**), `cubyz -Dplatform=web -Dmode=release` **447/447 steps** (`cubyz.wasm` = **3.1 MiB**, embedded `cubyz_kernels.wasm` = **58.8 KiB / 0 imports**, `standalone/cubyz.html` = **5.8 MiB**), `cubyz -Dplatform=linux` **287/287 steps**, `cubyz-server` **6.9 MiB** (`not a dynamic executable`), **0** `.module_var` / **0** `lint:off` in `examples/cubyz/`.
- **2026-12-22 (Stage C6 COMPLETE):**
  - **Clean-room ZLIB `zimrphysics` fix (`62f545c`):** Fixed owned `PathConstraint.path.points` heap leak in `World.removeBody` and `World.deinit` (+ `errdefer` in `createPathJoint`) and added a leak-checked `testing_allocator` unit test (`test-zimrphysics`: **37/37 passed**).
  - **Full Rigid-Body Voxel Gameplay Showcase (`examples/cubyz/{physics,entities_fx,renderer,game_ui,cubyz}.zig` + `shaders/entity_box_vs.zig`):**
    - Upgraded `OrientedBoxInstance` and `entity_box_vs.zig` from 48 B yaw/pitch to **64 B full 3D unit-quaternion** instances (`4 x vec4<f32>`, zero gimbal lock).
    - Added server-authoritative 60 Hz `PhysicsBubblePool` (`48 m` player clustering, independent floating origins) + `ReplicatedBodyState` (`zm.slerp` shortest-arc quaternion interpolation).
    - Added tumbling 3D `zimrphysics` rigid-body item drops (magnetic pickup + clean removal), throwable wooden crates & stone boulders (`G`), collapsing 4-block `Shape.compound` stone arches (`B`, recycled via `ShapeStore.removeShape` with 0 leaks), motorized `PathConstraint` rail minecart on a closed `HermitePath` anchored to a non-pinned static rail body, 4-corner Archimedes multi-point voxel-buoyancy wooden boat floating in the alpine spring pond, articulated 3-part `createPointJoint` ragdoll explorer, `BroadPhase` layer-split entity raycasting + LMB impulse kick, and radial explosion knockback (`X`).
    - Added `F9` `zimrphysics` Debug Inspector (`drawF9PhysicsInspector` in `game_ui.zig`) with live bodies/contacts/islands/joints/rails/compounds counters, `BroadPhase` ray hit badge, 64-sample `u.plotLines` step-time sparkline, and interactive sandbox controls. Visually verified 1280x720 Vulkan screenshots (`c6_f9_sandbox.png` & `c6_explosion.png`: `Bodies: 13 dyn | Contacts: 29 | Islands: 6 | Joints: 2 | Rails: 1`, tumbling 4-block compound arch, floating boat, radial impulse scattering 10 bodies).
  - **Living Tutorial Part VIII (first half) (`src/notes/tutorials/cubyz-voxel-tutorial.html`):** Added Part 8 (*Rigid-Body Voxel Sandbox, Physics Bubbles & Release Benchmarks* — §8.1–8.3) with inline SVG pipeline diagram, 5 live `src-fold` blocks, and measured Stage C6 gate table.
  - **Stage C6 Automated Gate:** Bitwise floating-origin invariance across 320-block rebase, 100-body stacking stability on `Shape.voxel_grid` (0 NaN, 0 tunneling), 60-cycle `ShapeStore.removeShape` compound churn (0 bytes leaked), minecart/boat/ragdoll/raycast/explosion/`PhysicsBubblePool` (**25/25 `test-cubyz`** + `test-cubyz-kernels` + **37/37 `test-zimrphysics`**), `doc-folds` / `doc-sync` / `doc-gate` / `doc-pages`, `cubyz-headless` (0 Vulkan validation errors), `cubyz -Dplatform=web -Dmode=release`, `cubyz -Dplatform=linux`, `cubyz-server` (`not a dynamic executable`).
- **2026-12-22 (Stage C7 COMPLETE — ALL STAGES C0–C7 FINISHED):**
  - **Side-by-side upstream (`PixelGuys/Cubyz` `6d806b3`) vs `zimr` port (`examples/cubyz/`):**
    - Core source layout: `261` `.zig` files in `src/` (`62,662` LOC; `275` total / `64,857` LOC) -> **`13` flat core `.zig` files (`17,818` LOC)** + `30` pure-Zig shader/IO `.zig` files (`1,752` LOC; `52` GLSL/SPIR-V files replaced with build-time SPIR-V + `naga`-validated WGSL).
    - Mutable module globals: `503` -> **`0`** (`0` `lint:off` suppressions).
    - External C/C++ dependencies: `16` (`Cubyz-Libs`) -> **`0`** (`link_libc = false`, `link_libcpp = false`, `ldd zig-out/bin/cubyz-server` -> `not a dynamic executable`).
    - GPU terrain face arenas: `~208 MiB` -> **`11.0 MiB`** (9 MiB opaque + 2 MiB transparent).
    - Physics: custom AABB player only -> **full `zimrphysics` everywhere** (`Shape.voxel_grid`, Z-up `CharacterVirtual`, floating origin, 60 Hz `PhysicsBubblePool`, tumbling drops, collapsing `Shape.compound`, `PathConstraint` rail minecart, buoyant boat, ragdoll, radial explosions, `F9` inspector).
  - **Reproducible `cubyz-server --bench` (ReleaseSafe, dry forested land + caves `land_xy=(-304,304) z=9`):**
    - `terrain_gen_64_chunks`: `303,661 us` (`4,744 us/chunk`, 2,097,152 voxels)
    - `palette_deflate_64`: `17,514 us` (`273 us/chunk`, `8,388,608 B -> 33,929 B`, **`247.2x`** ratio)
    - `light_and_mesh_64`: `314,278 us` (`4,910 us/chunk`, `307,952` opaque + `36,309` transparent faces)
    - `physics_sandbox_13b`: `8,802 us / 180 steps` (**`48 us/step`**, `0.29%` of 60 Hz budget, peak `59` contacts, `11` settled/asleep)
    - `physics_stack_100b`: `91,369 us / 120 steps` (**`761 us/step`**, `4.57%` of 60 Hz budget, peak `639` contacts)
    - `net_mldsa44_smoke`: `10,647 us` (`5,138` encrypted bytes, `stream_ok=true`, `reload_ok=true`)
  - **All Release Platforms Verified:** WebGPU release (`cubyz.wasm` = **3.09 MiB**, embedded zero-import `cubyz_kernels.wasm` = **58.8 KiB / 0 imports**, `standalone/cubyz.html` = **5.76 MiB**), Linux Vulkan release (`zig-out/linux/cubyz` = **21.95 MiB**), Windows Vulkan release cross-compiled (`zig-out/windows/cubyz.exe` = **4.89 MiB**), Static Dedicated Server (`zig-out/bin/cubyz-server` = **9.84 MiB**, `not a dynamic executable`).
  - **Living Tutorial Complete (`src/notes/tutorials/cubyz-voxel-tutorial.html`):** Completed Part VIII (§8.4 Side-by-Side Architecture, Benchmarks & Public Release with inline SVG comparison chart, measured benchmark tables, live `runReleaseBenchmarks` `src-fold`, and build/run commands) and updated `src/web/readme.html`.
