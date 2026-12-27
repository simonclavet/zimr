# Outfirst Trails (`oft`) — Quest, First-Hour Tutorial & Rare Cutscene System Plan

**CLOSED on Dec 27, 2026.** The game has a repository of its own now, and this plan goes on there. Nothing is changed
here any more; this copy goes when `examples/cubyz` goes.

**Status:** **FINAL / APPROVED** (Simon, Dec 26, 2026: *"Merge than proceed"*) — all 6 decisions (`D1–D6`) confirmed; implementing on branch `oft_quests` off `origin/main` (`6942be1`).

**Scope:** Architecture, pacing, HUD presentation, progressive capability/zone/object gating, save persistence, co-op rules, far-peak goal seam, and pluggable rare cutscene/video playback for `examples/cubyz/` (Outfirst Trails).

---

## 1. What Simon Asked For & Core Design Invariants

Simon (Dec 26, 2026):
> *"Study how the actual oft code works. Make a plan for the quest system. Uses just for tutorial and sparse indications to get to the goal of the game, which is tbd, but is probably about reaching some far place on the map, like an other mountain, very far, very high. Only one quest at a time, hidden details. Just a prompt in the middle or in the corner. Just teach the buttons, show how to do things. Make the quest/tutorial system flexible enough so we can extend it later and plug in rare cutscenes. We will actually play videos and other special events when we progress. We will eventually think more about this, but we will spread out the tutorial into the first hour. Think hard about the best way to approach this"*

Simon (Dec 26, 2026, on D3):
> *"Option C/ maybe a bit of A, plus the disabling of some features of the game at first. I dont want to have some skills to unlock, but the tutorial progression will simply make some recipes possible, and make it possible to pick some objects, maybe some objects dont appear before some tutorial beat. Also we will restrict player movement zone during tutorial. The first hour will actually pretty scripted. When the game starts you cant do anything, just walk towards the clearing from some opening in the forest, so we are stuck in the forest and there is an objective marker on the screen and the player navigates the forest and quickly arrives at the clearing where we reveal the mountain and splash the game name."*

Aligned with Simon's existing principles in `src/notes/robot_oft_plan.md` (R4, R12, 5.7) and `examples/cubyz/needs.zig`:
1. **One quest at a time, hidden details.** No quest log window, no sub-task checklist, no progress counter (`2/5 twigs`), no minimap, no RPG skill tree. At most **one quiet line** on screen (plus a single minimal in-world objective marker only when a scripted beat guides you to a place, like the opening clearing).
2. **Scripted first-hour unfolding via quiet feature, object, recipe, and zone gating.** At second 0, you can only walk and look — spawned in a wooded opening behind the trailhead clearing, guided by an objective marker through the trees to the clearing where the mountain reveals itself and `OUTFIRST TRAILS` splashes across the view. As the scripted first hour advances, tutorial progression quietly makes new objects appear/pickable, enables crafting recipes, widens the playable zone step by step, and never presents "skill unlocks" or stat menus. (Creative mode and post-tutorial play unlock everything immediately.)
3. **Spread cleanly across the first ~60 minutes.** Scripted chapters anchor the first hour (with light context triggers & breathing room so beats fit the time of day/world around you), and once the tutorial ends the world opens completely.
4. **Sparse long-horizon guidance toward a TBD far-off goal.** Once the first hour opens the full map, prompts fall almost completely silent except for rare, sparse indications toward a far, very high place on the map — designed behind a clean `GoalAnchor` interface so the exact destination/ending can change freely later.
5. **Pluggable rare cutscenes, videos, and special events.** Rare milestones can trigger in-engine 3D camera cutscenes, title splashes, world omens, or pure-Zig streaming MPEG-1 + Ogg Vorbis videos through one clean `EventDirector` seam — respecting `zimr`'s zero-C/C++ pure-Zig rule and keeping the base WebGPU page bundle small.
6. **Desktop + Phone Touch parity from day one.** Every prompt natively speaks Keyboard/Mouse on desktop and Touch (`thumbstick`, `HIT`, `USE`, `TAKE`, `PACK`, `tap slot again`) on phones.

---

## 2. How the Actual `oft` Code Works Today (Verified Code Audit)

Every file and line number below was audited directly against `/home/antigravity/simonclavet/zimr/` (`a17e053`).

### 2.1 Zero-Global Subsystem Architecture (`examples/cubyz/cubyz.zig`)
- `examples/cubyz/` enforces **zero mutable module globals**. Every subsystem is a plain Zig struct owned by `ClientApp.AppState` (`cubyz.zig:1481-1567`): `bc: BackcountryState`, `rabbit_world: rabbits.RabbitWorld`, `things_store: things.ThingStore`, `hold: building.Hold`, `hands: hands.Hands`, `falls: felling.Falls`, `third_person_cam: camera.CloseThirdPersonCamera`, `touch: TouchControls`, `ui_state: UiState`.
- `needs.zig` (`needs.Needs`, 212 LOC) sets the house gold standard for minimalist player-facing state machines: pure deterministic `step(place, elapsed_s)` driven by real play time (`dt`, independent of `day_cycle_speed`), zero heap allocation, zero globals, frame-rate-independent unit tests (`144 Hz` down to `4 Hz`).
- **World entry** always funnels through `launchSessionWithWorld` (`cubyz.zig:2068-2214`), where brand-new solo worlds are cleanly distinguished by `saved == null and joins_at == null` (`2088`).
- **Simulation gating** (`cubyz.zig:5769-5812`): runs when `is_lived_in and screen.worldGoesOn(has_friends)`. Player steering and actions are gated by a single `playing` boolean in `stepPlayerAndWorldInteractions` (`cubyz.zig:4450`) plus `is_steering` (`5760`, `6210`).

### 2.2 Gameplay Event Hooks Already Present (and 2 Small Gaps)
Almost every action a tutorial or quest cares about already fires cleanly in `cubyz.zig`:
- **Look / walk / sprint / stance / jump:** look delta (`4465`/`4488`), `bc.vitals.distance_hiked_m`, `asked.sprints` (`4623`), `input_assembler.stance.height` (`.upright`/`.crouching`/`.crawling`/`.sitting`), `jumped_now` (`4590`).
- **Pick up / forage:** tumbling drop auto-pickup (`4720`), loose physical `Thing` grabbed into `hold` (`4984`), backcountry `E` pickup (`5022` — distinguishes `wild_berries`, firewood, cooked meat, stones, flags).
- **Woodcutting & felling:** `strikeBlock` (`4150` — block type & machete foliage swath), `fellLooseTree` (`3780`), `stepFalls` breakup (`3827`).
- **Building & welding:** `spawnLoosenedCube` (`4211`), `hold.take` (`4984`), `weldHeldCubeAt` (`4243`, called `5143`), inventory block placement (`4268`).
- **Firecraft:** `dropWood` (`5360`), `landed == .strike_match` with `res == .ignited` (`5160`), `bc.stepBowDrill` returning `bow_ignited == true` (`5099`), plus passive `bc.activeFireElementCount() > 0`.
- **Cooking & eating:** dropped raw meat (`5385`), harvested cooked meat (`5022`, `backcountry.zig:2954-2965`), `landed == .eat` (`5410-5429`).
- **Wayfinding & traps:** `bc.placeTrailFlag` (`5434`), `bc.placeOrStackCairn` (`5462`), `bc.placeFishTrap` (`5502`), `.collected_trap_catch` (`5040`).
- **Rabbit tracking & snares:** `app_state.targeted_trace` (`.fresh`/`.old` at `4848`), `strip_bark` (`5243`), `twist_cord` (`5274`), `buildSnareFromPile` (`5179`), `rabbit_events.new_catches > 0` (`5591`), `harvestCaughtSnare` (`4950`).
- **World & needs state:** `bc.vitals.needs.hunger/cold`, `evaluateBackcountryClock(world_time_ticks)` (`Dawn`/`Day`/`Golden Hour`/`Night`), `bc.weather.kind`, `computeOverheadShelter(world, chest_pos) > 0.8` (solid opaque roof vs `0.55` leaves), `phys_world.worldPositionF64()` (elevation & position), `terrain_generator.landmarkIn(cx, cy)`.
- **Two tiny gaps to close (2 lines each):**
  1. `BackcountryState.stepCooking` (`backcountry.zig:2082-2105`) converts held raw meat in-place without incrementing a counter — adding `held_cook_completions: u32 = 0` gives `cubyz.zig` an instant signal.
  2. `game_ui.zig:2491` calls `recipe_book.craftOnce(...)` directly inside UI rendering without reporting back — adding `last_crafted_item_id: ?u32` (or a small counter) on `UiState` lets quests notice menu crafts (e.g., Bow Drill or Fish Trap).

### 2.3 HUD Real Estate, Prompt Rewriting & Drawing (`game_ui.zig`, `touch_controls.zig`)
- **Existing HUD zones (logical px):**
  - Top-left ribbon (`##hud_banner`): desktop `(16, 14) 520×88`; touch `(8, 8) ≤276×(12+22*lines)`.
  - Top-right quick actions (`##hud_actions`): desktop `(w-212, 14) 196×118`; touch top-right small circles `(w-34, 34)` (`MENU`, `PACK`, `FLY`).
  - Crosshair prompt: desktop centered at `y = h/2 + 24` (`380×32`); touch centered above `h/2 - 28` (`layout.prompt_bottom`).
  - Needs lines (`drawNeeds`, `game_ui.zig:1866-1899`): centered horizontally at `y = h - 108` (desktop) or `y = h/2 + 64` (touch) on `getBackgroundDrawList()`.
  - Bottom-center hotbar: desktop `y = h - 90..h - 14`; touch `touch_controls.Layout.hotbar`.
  - Bottom-left chat: desktop `(16, 110)` from bottom; touch fresh-line strip below top banner.
  - Toasts (`drawLiveToasts`): desktop bottom-right; touch top-center (`touchToastY`).
- **Unused, zero-overlap HUD slots:**
  - **Middle reveal (ephemeral, 4–6 s):** centered horizontally at `y = h * 0.24` (upper-middle, well above crosshair `h/2` and below top ribbon) OR lower-middle above `drawNeeds` (`h - 140` desktop) — clean sky/horizon line, never collides with crosshair prompts or hunger/cold lines.
  - **Quiet corner whisper (persistent single line while active):**
    - Desktop: **top-center** (`x = w/2`, `y = 18` — 100% empty on 1280×720+!) OR **top-right tucked cleanly under `##hud_actions`** (`x = w - 16`, `y = 142`, right-aligned, hides if F9 inspector is open).
    - Touch: single compact line cleanly below `##hud_banner` (left-aligned, `12 px` font) or top-center above `touchToastY` (offsetting toasts by 20 px when visible).
- **Touch prompt gap:** `touch_controls.promptForThumbs` (`touch_controls.zig:372-402`) only rewrites `[E]`, `[RMB]`, `[LMB/RMB]`, `[Hold LMB]`, `[Hold RMB]`, `([R] `. It does **not** rewrite `[LMB]`, `[WASD]`, `[Shift]`, `[C]`, `[Space]`, `[I]`, `[1-9]`. Every quest beat should store explicit **desktop text** and **touch text** (both tiny, static string literals — zero runtime allocation, reads naturally on both devices).
- **Cinematic rendering:** `ui.getForegroundDrawList()` already supports arbitrary vector `Atkinson Mono` font sizes (`12..48 px`), per-primitive `Color.a` fades, `addRectFilledMultiColor` (gradient letterbox/vignette), and `addTexturedQuad` (for rendering video frames or illustrated panels cleanly inside the same UI/GPU pipeline).

### 2.4 Camera Override Seam (`camera.zig`, `renderer.zig`)
- `WorldRenderer.renderWorld` (`renderer.zig:3858-3894`) **already accepts** `local_view: ?LocalViewOverride` (carrying `CameraFrame` + `hiker_segments`) and per-frame `fov_degrees: f32`.
- Passing a scripted `CameraFrame` bypasses the 1P held viewmodel automatically, updates weather shelter and frustum culling to the cutscene eye, and hides/shows the local hiker silhouette cleanly.
- Three small details to handle during cutscene cameras:
  1. `lookAtRh` uses fixed `+Z` up (`renderer.zig:3922`) — clamp cutscene pitch within `±1.38 rad`.
  2. Feed cutscene `eye_world` into `app_state.eye.step` (`cubyz.zig:5832`) so eye exposure matches the shot.
  3. Keep cameras near loaded terrain (or temporarily point `streamLand` at the cutscene anchor for far panoramic reveals), and blend smoothly back into `third_person_cam` when returning control.

### 2.5 `.cubyzsave` Persistence & P2P Co-op (`world_sim.zig`, `net_protocol.zig`)
- `world_sim.exportWorldArchive` (`world_sim.zig:1533-1547`) automatically bundles **every** file stored in `active.vfs` (`VirtualFs.memory`), and `importWorldArchive` (`1671`) restores them all.
- Existing sidecars inside `.cubyzsave`: `backcountry.bin` (`OFTB`), `things.bin` (`OFTT`), `rabbits.bin` (`OFTR`), `player.bin` (`OFTP`).
- Adding **`quests.bin`** (magic `"OFTQ"`, version `1`, trailing `CRC32`) works with **zero changes to `.cubyzsave` archive versioning** (missing `quests.bin` in older saves simply initializes cleanly, optionally inferring already-known facts from saved inventory/camp state!).
- **P2P Co-op boundary:** `net_protocol.zig` syncs world edits, clock, weather, campfires, flags, cairns, fish traps, and chat; player vitals, inventory, `things_store`, and `rabbit_world` remain local today. Keeping quest progression **per-player local** requires zero `net_protocol` breakage, while leaving room for an optional Channel 1 packet (`0x66`) if we later want shared co-op cutscene triggers.

### 2.6 Far, Very High Mountain Visibility Gap (`landmarks.zig`, `streaming.zig`, `renderer.zig`)
- Today `landmarks.zig` places peaks inside `1000 m × 1000 m` cells (`reach_m = 335 m`, `rise_m = 92..126 m`, total ~`105–155 m`).
- Today's render horizon is hard-clamped at `view_distance_m = 972.8 m` (default `rd = 8`) and `1,945.6 m` (max `rd = 16`) by **three coupled limits**: projection far plane (`renderer.zig:3927`), opaque distance fog (`renderer.zig:4120`, `shaders/distance_fog.zig:44`), and `lod_32` streaming radius (`streaming.zig:182-187`).
- **Vertical height is NOT blocked:** `terrain.zig:635`'s `max_terrain_height_z` is unused; `column_kernel.buildColumn` dynamically emits vertical chunks (a `450–500 m` peak is only 2 chunks tall at `lod_32`!).
- **Good news for the horizon:** `voxel.LodLevel` (`enum(u3)`) has **2 spare LOD slots (`lod_64`, `lod_128`)** — so when the far high mountain (`2–4 km` away, `300–500 m` tall) is designed, either an extra coarse LOD ring or a lightweight far-peak silhouette/beacon pass can render it cleanly on the horizon. In the meantime, the quest system must define its destination via an **abstract `GoalAnchor`** so changing the far mountain's generation or coordinates later touches zero quest-engine code.

### 2.7 `zimr` Media, Video & Audio Capabilities Across All 4 Targets
Verified across `src/bridge.zig`, `src/web.zig`, `src/sound.zig`, `src/codecs.zig`, `src/wgpu_vulkan.zig`, `src/android/WebViewActivity.java`, and `tools/android_apk.zig`:
- **Already production-ready on WebGPU, Windows/Linux Vulkan, Android WebView, and Headless:**
  - Pure-Zig **Ogg Vorbis** streaming (`z.music` + `codecs.audio.vorbis`) with hardware-tracked `z.music.getTimePlayed` for A/V sync (~12 KB/s audio).
  - Pure-Zig **PNG / baseline JPEG** decoders (`codecs.png`, `codecs.jpeg`).
  - Fast per-frame GPU texture uploads (`wgpu.queueWriteTexture` / `z.updateTexture`) with **`r8_unorm` + `rg8_unorm` already wired on BOTH WebGPU and Vulkan** (ideal for planar YUV 4:2:0 video upload + Zig YUV→RGB shader!).
  - Lazy on-demand HTTP fetching on Web (`z.http_fetch`) + persistent local caching in **OPFS/IndexedDB (`z.web.storage`)**, paired with lazy disk reads on Native (`z.native_os.readWhole`) — already proven by `examples/zimr_raytracer_v2`! This keeps `cubyz`'s base WebGPU WASM (~3.35 MB packed) completely untouched by rare cutscene media.
  - Web Worker offload (`z.jobs`, already enabled for `cubyz` in `build.zig:9068`) without needing `SharedArrayBuffer` / COOP/COEP headers.
- **What does NOT exist yet:**
  - Zero video codecs or containers (`MP4`, `WebM`, `MPEG-1`, `MJPEG`, `VP8`) in `src/codecs.zig`.
  - Zero `<video>` / `WebCodecs` bindings in `src/bridge.zig`.
  - Android APK caveats: `tools/android_apk.zig` only bundles `assets/index.html` today (no extra media directory and no `INTERNET` permission), and `WebViewActivity.java`'s `AssetClient` lacks HTTP `206 Range` handling (which `<video>` streaming needs, whereas pure-Zig `z.http_fetch` does NOT need Range requests!).

---

## 3. Brainstorming All Solutions (Including Rejected Ones)

### 3.1 Quest Data Model & Progression Engine

| Option | How It Works | Pros | Cons | Verdict |
|---|---|---|---|---|
| **A. Hardcoded linear state enum (`enum { step0, step1, ... }`)** | Single integer `step: u8`, giant `switch` in `cubyz.zig`. | Dead simple initially. | Terrible for 1-hour pacing: blocks if player learns out of order; hard to insert/reorder beats or plug cutscenes; bloats `cubyz.zig`. | **Reject** |
| **B. Full RPG Quest Graph / DAG / Scripting Language** | Dynamic quests, multiple concurrent quests, sub-objective lists, branching dialogue trees, custom DSL. | Maximum generality. | Direct violation of Simon's design ("only one quest at a time, hidden details, minimal text"); over-engineered; hard to test and maintain. | **Reject** |
| **C. Data-Driven Beat Table + Bitset `Facts` + Single Active Slot (`quests.zig`)** | A `const []const BeatDef` table in pure Zig. World/player actions set bits in a `Facts` bitset (`u64` / `EnumSet`) from minute 0. A quiet scheduler activates **at most one** eligible beat at a time once its time-floor, breathing-room cooldown, and context trigger match — auto-skipping any beat whose completion fact is already satisfied. | Zero heap allocations; retroactive credit by construction; inserting/reordering/extending beats is editing a comptime table; trivial deterministic unit tests like `needs.zig`; clean hook to emit `SpecialEventId` on start/complete. | Static catalog compiled into binary (which is a *feature* in pure Zig, not a drawback). | **Preferred** |

### 3.2 First-Hour Tutorial Pacing Strategy

| Option | How It Works | Pros | Cons | Verdict |
|---|---|---|---|---|
| **A. Immediate chain (finish beat N → immediately show beat N+1)** | Classic video-game tutorial checklist. | Fast to finish for speedrunners. | Finishes in 4 minutes instead of 60; feels like chores/nagging; destroys peaceful wilderness mood. | **Reject** |
| **B. Pure clock timers (minute 0, 5, 10, 15, ...)** | Fire beats purely by `play_time_s`. | Predictable spread. | Breaks context — asks you to light a fire at noon in a lake or build a snare when you've never seen tracks. | **Reject** |
| **C. Hybrid Organic Pacing (Earliest Play-Time Floor + Context Trigger + Quiet Cooldown + Soft Fallback)** | Each beat specifies: (1) `min_play_s` (soft earliest time so Acts space out over ~60 min), (2) `quiet_after_prev_s` (mandatory silence after finishing the previous beat, e.g. 60–240 s), (3) `context` trigger (e.g., *Golden Hour approaching*, *near stream*, *saw rabbit tracks*, *cold/night*, *high elevation*), and (4) `fallback_play_s` (if the player hasn't stumbled onto the context naturally after e.g. +10 min, gently offer it anyway). Pre-completed `Facts` skip silently. | Truly spreads across the first hour without ever feeling like a checklist OR leaving players stuck if they miss a stream/track; respects curiosity and silence. | Needs careful tuning of thresholds (easy to validate via simulated 60-min playtests in `test-cubyz`!). | **Preferred** |

### 3.3 On-Screen Prompt Presentation ("Middle or Corner, Hidden Details")

| Option | How It Works | Pros | Cons | Verdict |
|---|---|---|---|---|
| **A. Persistent RPG Quest Box** | Bordered panel with quest title, description paragraph, bulleted sub-steps. | Impossible to miss. | Clutters the wilderness; violates Simon's "no complicated UI, hidden details, just a prompt". | **Reject** |
| **B. Ephemeral Middle-Only Line (like `needs.zig`)** | Show one centered line for 5–6 s when a beat starts, then vanish completely until completed (or brief remind every N min). | Maximally clean, identical feel to `"You are hungry."`. | If a player forgets which key does what 30 seconds later (e.g., `Hold RMB` to strip bark or `R` to flip firewood), there's nothing to glance at unless they wait or press a recall key. | **Viable (Option B in D1)** |
| **C. Corner-Only Quiet Whisper** | One small borderless (or hairline-backed) line in the top-center or top-right corner while active; vanishes cleanly on completion. | Always glanceable when learning buttons; never blocks center vision. | Easy to miss the *moment* a new beat or sparse expedition hint arrives during a quiet hike. | **Viable (Option C in D1)** |
| **D. Dual-Phase Whisper: Brief Middle Reveal → Quiet Corner Anchor (for tutorials) / Ephemeral-Only (for sparse expedition hints)** | When a new beat begins, one clean line fades in at upper-middle (`y ≈ 22%`) for `4.5 s` (no box, subtle shadow/scrim), then glides/settles into a **single quiet muted corner line** (`top-center` desktop / below banner on touch) until done. For post-tutorial **sparse expedition hints** ("Far beyond the north ridge, a higher peak waits."), it uses middle-reveal only and fades back into silence! | Unmissable when triggered, glanceable while learning a button, completely invisible during long-horizon exploration, zero quest boxes or sub-details. | Slightly more UI code (~80 LOC on `DrawListHandle`) than pure ephemeral. | **Preferred (Recommended in D1)** |

### 3.4 Rare Cutscenes, Videos & Special Events Architecture

| Option | How It Works | Cross-Platform Parity | Bundle / Media Cost | Pros & Cons | Verdict |
|---|---|---|---|---|---|
| **A. Browser `<video>` DOM Overlay (`bridge.zig`)** | Mount HTML `<video>` over canvas on Web/Android; H.264/VP9/AV1 hardware decode. | **Breaks Windows/Linux Vulkan** (no browser, no C codecs); needs Android `206 Range` or `INTERNET` perm. | Smallest files (~50–150 KB/s @ 720p), 0 WASM bloat. | Great compression on Web, **violates zimr's single-path WebGPU/Vulkan parity** unless paired with a second fallback pipeline for native Vulkan. | **Open Option (D2)** |
| **B. Pure-Zig Streaming Video: MPEG-1 (`pl_mpeg`-style) + Ogg Vorbis → `r8_unorm` YUV Shader** | Lazy-fetch `.zvid` (`MPEG-1` video + `.ogg` audio) via `z.http_fetch` + OPFS cache (Web) / `native_os.readWhole` (Native); decode frames (optional `z.jobs` worker), upload `Y`/`U`/`V` into `r8_unorm` textures, convert to RGB in a pure-Zig WGSL/SPIR-V shader, sync to `z.music.getTimePlayed`. | **100% pure-Zig parity** on WebGPU, Windows Vulkan, Linux Vulkan, Android WebView, Headless! | ~2.5–5 MB per 15 s @ 480p 24fps (lazy-fetched on demand, OPFS-cached; **0 bytes added to base WASM**). | True full-motion pre-rendered video everywhere under zero-C/C++ rules; can even be projected onto in-world screens or letterboxed with shaders! ~1.5–2 KLOC Zig codec effort. | **Strongest Pure-Zig Video Option (D2)** |
| **C. Lazy-Fetched Illustrated / Ken Burns Panels + `z.music` Ogg Vorbis** | Lazy-fetch 4–8 JPEG/PNG frames + `.ogg` soundtrack, animate pan/zoom/crossfade/vignette/subtitles in GPU shaders. | **100% parity TODAY** using existing `codecs.jpeg`/`png` + `z.music` + `z.http_fetch`! | Tiny: ~200–400 KB per 25 s sequence. | Crisp at HiDPI on phones & 4K monitors, zero codec work, fits poetic/atmospheric wilderness tone — not full-motion 24 fps video. | **Immediate Zero-Codec Option (D2)** |
| **D. In-Engine 3D Cutscenes & World Events (`LocalViewOverride`)** | Scripted camera rails/pans over the live 3D voxel world + weather/time/lighting cues + `wilderness_audio` ducking/stingers + letterbox/title overlay. | **100% parity TODAY**, headless-testable! | ~5–20 KB code/data. | Best for world moments (panning across the lake to the distant high peak, first aurora/storm, summit arrival, showing your actual camp & co-op friends). | **Always Included as Core Event Type** |

**Key Architectural Decision:** Do **not** couple the quest system to any single cutscene format! Build a thin, pluggable **`EventDirector`** (`examples/cubyz/cutscenes.zig`) with a tagged union `SpecialEventSpec` (`in_engine_camera`, `world_omen`, `slide_sequence`, `video_clip`). In-engine 3D cutscenes + world omens ship immediately in Phase 3; video playback (`B`, `C`, or `A+C`) plugs cleanly into the exact same `.video_clip` / `.slide_sequence` handler in Phase 4 without touching `quests.zig`!

### 3.5 The TBD Far, Very High Mountain Goal

| Option | How It Works | Pros | Cons | Verdict |
|---|---|---|---|---|
| **A. Hardcode a fixed world coordinate `(x, y, z)`** | Quest points to `(0, -2500, 400)`. | Trivial. | Breaks on different world seeds or when terrain/island generation changes (`robot_oft_plan.md` 4 km island vs current infinite terrain). | **Reject** |
| **B. Abstract `GoalAnchor` Resolved from World Seed + Terrain (`GoalSpec`)** | `quests.zig` targets a `GoalAnchor` resolved at world load: `pos_xy: [2]f64`, `summit_z: f32`, `arrive_radius_m: f32`, `min_elev_m: f32`, `kind: enum { distant_peak, region, landmark_cell, custom }`. Today it can resolve cleanly to a real distant landmark mountain (or a new dedicated Macro-Peak once horizon LODs `lod_64`/`lod_128` land). | 100% decoupled from future world-gen/island changes; sparse directional hints ("north-west", compass shimmer, distant peak cutscene pan) work identically whether the peak is 1.2 km or 4 km away! | Horizon visibility > 1.9 km requires a separate terrain/LOD step (`lod_64`/`lod_128` or far-peak sky silhouette) when Simon is ready for a 3–5 km mega-peak. | **Preferred** |

### 3.6 Save Persistence & Co-op Scope

| Option | How It Works | Pros | Cons | Verdict |
|---|---|---|---|---|
| **A. Pack into `player.bin` or `backcountry.bin`** | Bump `OFTP` v2 or `OFTB` v3. | One fewer file. | Mixes unrelated schemas; increases merge friction with other agents actively editing `backcountry.zig` (Neon1/Neon2/Neon3!). | **Reject** |
| **B. Dedicated `quests.bin` (`OFTQ` v1 + CRC32) in `active.vfs`** | Standalone serializer inside `quests.zig` (same pattern as `things.zig`'s `OFTT` and `rabbits.zig`'s `OFTR`). Automatically archived inside `.cubyzsave` by `world_sim.exportWorldArchive`. | Zero merge conflicts with `backcountry.zig` / `saved_player.zig`; zero `.cubyzsave` container changes; backwards-compatible with every existing save (missing `quests.bin` boots cleanly). | One extra ~64-byte file inside `.cubyzsave`. | **Preferred** |

---

## 4. Preferred Architecture & Concrete Design

### 4.1 Module Map & File Boundaries (Minimal Merge Footprint)

| File | Responsibility | Size Est. |
|---|---|---|
| `examples/cubyz/quests.zig` *(new)* | Pure deterministic quest/tutorial state machine: `TutorialStage`, `Capabilities` (actions, hotbar, recipes, world-object visibility, soft `ZoneBound`), `ObjectiveMarker`, `Fact` bitset, `BeatDef` catalog, `QuestState`, `GoalAnchor`, `quests.bin` (`OFTQ` v1), and 60-min simulated tests. Zero globals, zero GPU/UI imports. | ~650–800 LOC |
| `examples/cubyz/cutscenes.zig` *(new)* | Pluggable `EventDirector`: `SpecialEventId` (starting with `clearing_mountain_reveal_splash`), `PlaybackMode` (`.world_omen`, `.title_splash`, `.in_engine_camera`, `.video_clip`), camera rail evaluator (`CameraFrame` + FOV + smooth blend), letterbox/fade/title/caption overlay spec, audio ducking, pure-Zig MPEG-1 + Ogg Vorbis streaming player (`r8_unorm` YUV shader + lazy `z.http_fetch`/OPFS), hold-to-skip. | ~450–600 LOC (+ ~1.6 KLOC MPEG-1 module) |
| `examples/cubyz/trailhead.zig` *(small hook)* | Add `findForestOpeningStart` (~45–70 m back into dry timber behind the landmark clearing, facing the clearing so trees initially hide the lake & mountain, while returning exact `clearing_pos` and `peak_pos`). | ~35–50 LOC |
| `examples/cubyz/cubyz.zig` *(surgical hooks)* | Own `quests` & `director` on `AppState`; load/save `quests.bin`; query `caps = quests.capabilities()` to gate actions, pickable objects, world scatter/rabbits, soft zone pushback, and empty-handed start; emit `Fact` bits (~18 one-liners); feed `WorldSample` at 4 Hz; gate `playing` & `is_steering` during blocking cutscenes; pass `LocalViewOverride` + `fov_degrees`. | ~130–160 LOC touched |
| `examples/cubyz/backcountry.zig` *(tiny hook)* | Increment `held_cook_completions: u32` (`stepCooking:2082-2105`); honor `caps.show_world_deadfall` / `caps.show_world_berries` during tutorial stages. | ~12 LOC |
| `examples/cubyz/game_ui.zig` *(clean UI hooks)* | Record `last_crafted_item` (`2491`); filter visible Crafting Recipes by `caps.allowed_recipe_tier`; hide hotbar until `caps.show_hotbar`; draw 3D→2D `ObjectiveMarker` (reusing `drawFriendLabels` projection), Dual-Phase Whisper prompt (D1 = A), and `EventDirector` foreground overlays (`OUTFIRST TRAILS` splash, letterbox, video quad, skip cue). | ~160–200 LOC |
| `examples/cubyz/touch_controls.zig` *(tiny hook)* | Hide `HIT`/`USE`/`TAKE`/`PACK` touch circles while locked at Stage 0 (so phone players literally only see walk + look until they reach the clearing!). | ~10 LOC |
| `examples/cubyz/net_protocol.zig` *(small hook, D5 = A)* | Add Channel 1 `quest_sync = 0x66` (host → guests stage/beat/zone/cutscene broadcast + guest → host fact notice) and include current stage/anchors in `welcome_state` on join. | ~35 LOC |

### 4.2 Core Data Structures (`examples/cubyz/quests.zig`)

```zig
/// Monotonic scripted stages across the first hour. No RPG "skill tree" or unlock UI —
/// the stage simply governs which objects appear/are pickable, which recipes are possible,
/// and how wide the playable zone is before opening the whole world.
pub const TutorialStage = enum(u8) {
    /// Spawned in a forest opening behind the clearing: walk & look ONLY, objective marker in clearing.
    forest_opening = 0,
    /// Arrived in clearing -> Mountain Reveal + "OUTFIRST TRAILS" splash! Clearing & shore open; pickup & deadfall wake up.
    clearing_camp = 1,
    /// First dusk / night: firecraft, cooking, eating, and basic shelter building come online.
    first_night = 2,
    /// Day 2 valley expansion: trail flags, cairns, pebbled stream fish traps, rabbit tracks & spring-pole snares appear.
    valley_trailcraft = 3,
    /// Tutorial complete (~60 min): full world open, zero zone bounds, all recipes/objects active, sparse far-peak goal.
    open_expedition = 4,
};

/// Single source of truth queried by cubyz.zig, backcountry.zig, rabbits.zig, game_ui.zig, touch_controls.zig.
/// Creative mode and `.open_expedition` return `Capabilities.allOpen()`.
pub const Capabilities = struct {
    can_sprint: bool,
    can_crouch_sit: bool,
    can_pick_up: bool,
    can_swing_tool: bool,
    can_open_pack: bool,
    can_lay_fire: bool,
    can_cook_eat: bool,
    can_build: bool,
    can_place_flags_cairns: bool,
    can_place_fish_trap: bool,
    can_strip_bark_and_snare: bool,
    show_hotbar: bool,
    show_world_deadfall: bool,
    show_world_berries: bool,
    show_world_rabbits_and_tracks: bool,
    allowed_recipe_tier: u8,     // 0=none, 1=basic wood/fuel, 2=bow_drill/flags/fish_trap, 3=all
    zone_bound: ?ZoneBound,      // null = full open world
};

/// Gentle movement boundary during the scripted first hour (soft deceleration/turnback, no ugly walls).
pub const ZoneBound = union(enum) {
    /// Corridor capsule from forest opening spawn to the clearing (Stage 0).
    corridor: struct { a_xy: [2]f64, b_xy: [2]f64, half_width_m: f32 },
    /// Soft circle centered on the trailhead clearing (Stages 1-3: e.g. 95 m -> 160 m -> 320 m).
    radius: struct { center_xy: [2]f64, radius_m: f32 },
};

/// Single minimal in-world screen marker (3D -> 2D projected, edge-clamped, fades on arrival).
/// Active ONLY when a scripted beat points to a concrete place (e.g. clearing at minute 0).
pub const ObjectiveMarker = struct {
    world_pos: [3]f64,
    fade_near_m: f32 = 8.0,
};

/// Observed milestones persisted as a u64 bitmask in quests.bin.
pub const Fact = enum(u6) {
    arrived_clearing,
    picked_up_item,
    swung_machete,
    opened_pack,
    checked_compass,
    dropped_firewood,
    lit_fire,
    cooked_food,
    ate_food,
    foraged_berries,
    entered_solid_shelter,
    survived_first_night,
    tied_trail_flag,
    stacked_cairn,
    placed_fish_trap,
    spotted_rabbit_tracks,
    made_bark_cord,
    armed_rabbit_snare,
    felled_tree,
    crafted_recipe,
    welded_cube,
    sighted_far_peak,
    reached_goal_anchor,
};

pub const BeatPhase = enum(u8) {
    quiet,      // silence / breathing room between scripted beats
    revealing,  // Dual-Phase Whisper (D1=A): upper-middle reveal (~4.5 s)
    active,     // Dual-Phase Whisper (D1=A): quiet single muted corner line (tutorials only)
    completing, // brief 0.8 s fade-out on completion
};
```

**How scripted gating + organic pacing work together (`QuestState.step(sample, dt)` at 4 Hz):**
1. **Stage 0 (`forest_opening`)** starts with empty hands, hidden hotbar, locked interactions, a narrow forest corridor bound (`half_width ≈ 24 m`) from spawn to the clearing, one quiet prompt (`WASD to walk, mouse to look` / touch equivalent), and a single clean **Objective Marker** sitting at the edge of the clearing through the trees.
2. Stepping into the clearing sets `Fact.arrived_clearing`, clears the marker, advances `stage` to `.clearing_camp`, and fires **`SpecialEventId.clearing_mountain_reveal_splash`** — the trees open across the lake to the sunlit peak while **`OUTFIRST TRAILS`** splashes cleanly across the sky (non-blocking or gentle 5 s framing reveal + breeze swell!).
3. **Progressive unlock & starter gear:** Instead of dumping 23 stacks into your pack at second 0, survival worlds start empty-handed in the forest; reaching the clearing introduces camp supplies naturally (or unlocks hotbar slots/pickups/recipes stage-by-stage as each scripted beat arrives). *Creative mode always starts with `Capabilities.allOpen()` and full creative inventory.*
4. **Soft movement zone during tutorial:** While `caps.zone_bound` is non-null, approaching within `12 m` of the boundary gently resists outward velocity (smoothly scaling outward speed down to 0 at the rim — no teleporting, no invisible solid wall snagging, optional soft whisper `"Stay near the clearing for now."` only if pushed against). Once Stage 4 (`.open_expedition`) begins, `zone_bound = null` forever!
5. **Timed scripted spread + light context (Option C + a bit of A):** Each scripted beat uses a play-time floor (`earliest_play_s`) and breathing-room silence (`quiet_after_prev_s`) so the tutorial reliably unfolds across ~45–60 minutes, while snapping neatly to world context (first dusk/cold for fire, near stream for fish traps, Day 2 for rabbits/snares) and silently skipping any beat whose `Fact` was already satisfied once that capability was active.

### 4.3 Scripted First-Hour Progression & Sparse Expedition Arc (~0–60+ Min)

| Stage | Zone Bound | Time Window | Beat ID | What Quietly Activates / Appears | Desktop Prompt (1 Line) | Touch Prompt (1 Line) | Rare Event Slot |
|---|---|---|---|---|---|---|---|
| **0. Forest Opening** | Forest corridor (`24 m` wide) | `0:00–1:00` | `reach_clearing` | Walk & look ONLY; hotbar hidden; **Objective Marker** at clearing | `Walk toward the clearing` *(WASD + mouse)* | `Walk toward the clearing` *(left thumb + right look)* | **On arrive:** `clearing_mountain_reveal_splash` (**Mountain Reveal + `OUTFIRST TRAILS` splash!**) |
| **1. Clearing Camp** | Clearing & shore (`95 m`) | `1:30–5:00` | `gather_clearing` | Deadfall twigs/stones appear & become pickable; hotbar appears; `E` pickup + machete enabled | `E to pick up dry twigs · LMB to swing machete` | `TAKE to pick up dry twigs · HIT to swing machete` | `.none` |
| **1.** | `95 m` | `5:00–9:00` | `forage_and_pack` | Berry bushes become forageable; `I` pack + tier-1 recipes (`planks`, `sticks`, `branches`, `twigs`) & Compass enabled | `E on berry bushes to forage · I opens your pack` | `TAKE on berry bushes · PACK opens your bag` | `.none` |
| **2. First Night** | Clearing & nearby woods (`150 m`) | `10:00–17:00` | `light_first_fire` | Firewood laying (`RMB`, `R`), Matches, & Bow Drill recipe enabled *(wakes at Golden Hour / dusk)* | `RMB drops dry twigs (R flips) · strike Match on twig` | `USE drops dry twigs (tap slot flips) · HIT with Match` | `.none` |
| **2.** | `150 m` | `15:00–22:00` | `cook_and_eat` | Cooking beside/holding over flames & eating (`Hold RMB`) enabled | `Hold Raw Meat near flames to cook · Hold RMB to eat` | `Hold Raw Meat near flames · Hold USE to eat` | `.none` |
| **2.** | `150 m` | `18:00–25:00` | `first_shelter` | Cube carrying/welding & block placement enabled *(wakes at Night / Cold)* | `Build a solid roof (RMB) or step under a rock overhang` | `Build a solid roof (USE) or find a rock overhang` | `.none` |
| **3. Valley Trailcraft** | Surrounding valley + stream (`320 m`) | `26:00–35:00` | `mark_the_trail` | Trail Flags, Stone Cairns, & tier-2 recipes enabled *(wakes Day 2 dawn)* | `Hold RMB on a trunk to tie a Trail Flag (R changes color)` | `Hold USE on a trunk for a Trail Flag (tap slot: color)` | **Rare Event #1:** `first_dawn_horizon_pan` (in-engine 3D pan) |
| **3.** | `320 m` | `34:00–43:00` | `set_fish_trap` | Wicker Fish Trap recipe & stream placement enabled *(wakes near stream / fallback)* | `Hold RMB in shallow pebbled water to set a Fish Trap` | `Hold USE in shallow pebbled water for a Fish Trap` | `.none` |
| **3.** | `320 m` | `42:00–52:00` | `set_rabbit_snare` | **Rabbits & fresh tracks appear in world!** Bark cord stripping/twisting & ground-pile snares enabled | `Follow tracks · Strip bark (Hold RMB), drop 2 twigs, Hold RMB` | `Follow tracks · Strip bark (Hold USE), drop 2 twigs, Hold USE` | `.none` |
| **3.** | `320 m` | `50:00–58:00` | `fell_and_crouch` | Crouching/sitting (`C`), tree felling prompt, & all remaining recipes (tier 3) enabled | `Chop a dead trunk for dry logs · C crouches or sits` | `Chop a dead trunk for dry logs` | `.none` |
| **4. Open Expedition** | **None (Full World Open!)** | `58:00+` | `toward_far_peak` | All bounds lifted permanently! Expedition-style middle-only sparse hint | `Far to the <dir>, a higher peak rises above the clouds.` | `Far to the <dir>, a higher peak rises above the clouds.` | **Rare Event #2:** `far_peak_vision` (**Pure-Zig MPEG-1 + Ogg video / 3D reveal**) |
| **4.** | **Full World Open** | *Hours later* | `reach_far_peak` | Final approach within 800 m of `GoalAnchor` (TBD final goal) | `The summit lies ahead.` | `The summit lies ahead.` | **Rare Event #3:** `summit_arrival` (**Video / Cutscene**) |

### 4.4 Pluggable `EventDirector` (`examples/cubyz/cutscenes.zig`)

```zig
pub const SpecialEventId = enum(u16) {
    none = 0,
    clearing_mountain_reveal_splash = 1, // Opening clearing arrival: reveal mountain + "OUTFIRST TRAILS" title splash
    first_dawn_horizon_pan = 2,          // Day 2 dawn in-engine 3D horizon glide
    far_peak_vision = 3,                 // Act IV opening: pure-Zig MPEG-1 + Ogg Vorbis video (or 3D fallback)
    summit_arrival = 4,                  // Far high mountain arrival video / cutscene
    // Future rare cutscenes & videos append here with stable numeric IDs (persisted in seen_events bitset).
};

pub const PlaybackMode = enum {
    /// Non-blocking moment over live play: e.g. "OUTFIRST TRAILS" title splash + audio swell as mountain opens up.
    title_splash,
    /// Non-blocking subtle world moment: audio swell + weather/lighting shift + brief caption; player keeps walking.
    world_omen,
    /// In-engine 3D camera rail over the live voxel world via renderer.LocalViewOverride + letterbox bars.
    in_engine_camera,
    /// Pure-Zig MPEG-1 video + z.music Ogg Vorbis -> r8_unorm Y/U/V textures + Zig YUV->RGB shader (D2 = A).
    video_clip,
};
```

**Lifecycle of a rare cutscene / video inside `ClientApp.updateFrame`:**
1. **Pre-fetch on approach (zero hitch):** When nearing a video-backed beat, `EventDirector.prefetch(event_id)` starts non-blocking `z.http_fetch` (Web) or `z.native_os.readWhole` (Native) and caches the `.zvid` / `.ogg` bytes in `z.web.storage` (OPFS) so base WASM stays ~3.35 MB — gracefully falling back to `.in_engine_camera` if offline or asset is not yet authored!
2. **Start:** Ducks `wilderness_audio` (`0.20×`), locks player input (`playing = false`) for blocking modes (keeps player walking smoothly for `.title_splash` / `.world_omen`!), starts `z.music` Ogg Vorbis, and fades in letterbox / title overlay on `getForegroundDrawList()`.
3. **Tick:** Advances clock (synced to `z.music.getTimePlayed` for `.video_clip`), drives either `LocalViewOverride` + `fov_degrees` or the `r8_unorm` Y/U/V textured quad, plus hold-to-skip progress.
4. **End:** Marks `event_id` in `quests.seen_events`, frees video buffers immediately, restores `wilderness_audio`, and blends smoothly back into `third_person_cam`.

### 4.5 Persistence Wire Format (`quests.bin` — `OFTQ` v1)
Saved inside `active.vfs` alongside `player.bin`, `backcountry.bin`, `things.bin`, and `rabbits.bin`:
- `magic: [4]u8 = "OFTQ"`, `version: u32 = 1`, `flags: u32` (bit 0 = `hints_enabled`, bit 1 = `skip_tutorial_gating`)
- `tutorial_stage: u8`, `active_beat_id: u16` (`0xFFFF` = none)
- `play_time_s: f64`, `quiet_timer_s: f32`
- `facts_mask: u64`, `completed_beats_mask: u64`, `seen_events_mask: u64`
- `forest_spawn_xy: [2]f64`, `clearing_xy: [2]f64`, `goal_anchor_xy: [2]f64`, `goal_anchor_z: f32`
- `crc32: u32` over all preceding bytes (~100 bytes total).
*(Older saves lacking `quests.bin` safely default to `.open_expedition` / `Capabilities.allOpen()` so existing worlds are never locked back into the forest corridor!)*

### 4.6 Testing & Verification Plan (Once Approved)
1. **Pure Zig unit tests in `quests.zig` (`zig build test-cubyz`):**
   - Stage 0→4 progression test across 60 simulated minutes at `144 Hz`, `60 Hz`, and `4 Hz`: verifies capabilities, recipe tiers, world-object gates (`show_world_rabbits_and_tracks`, deadfall, berries), and soft `ZoneBound` radii step cleanly and unlock 100% at Stage 4.
   - Clearing arrival test: stepping inside clearing triggers `clearing_mountain_reveal_splash` once, hides objective marker, and transitions Stage 0 → Stage 1.
   - `quests.bin` (`OFTQ` v1) save/load round-trip, CRC corruption guard, and backwards-compat check (existing save with no `quests.bin` loads as `.open_expedition`).
   - `cutscenes.zig` state machine & MPEG-1 decoder unit tests (known test frames, YUV upload dimensions, `seen_events` one-shot guarantee, offline fallback).
2. **Headless GPU audit (`examples/cubyz/audit_quests.script` on lavapipe):**
   - Desktop (`1280×720`) and phone (`844×390`, `390×844`) captures of Stage 0 forest opening + objective marker, clearing `OUTFIRST TRAILS` title splash, Dual-Phase Whisper tutorial line, and cutscene letterbox bars — 0 overlap, 0 Vulkan validation errors.

---

## 5. Settled Decisions (Awaiting Final Confirmation)

All 6 design forks have been answered by Simon (Dec 26, 2026) and folded into Sections 1, 4, and 6:

| ID | Topic | Decision |
|---|---|---|
| **D1** | Prompt placement & persistence | **`A` — Dual-Phase Whisper:** ~4.5 s upper-middle reveal (`y ≈ 22%`) → single quiet corner line (`top-center` desktop, below status ribbon touch) for tutorial beats; middle-only ephemeral fade for post-tutorial sparse expedition hints. |
| **D2** | Video playback for rare cutscenes | **`A` — Pure-Zig MPEG-1 + Ogg Vorbis → `r8_unorm` YUV Shader:** `pl_mpeg`-style pure-Zig decoder + existing `z.music` Ogg Vorbis (`getTimePlayed`), lazy-fetched via `z.http_fetch` + OPFS-cached on Web (`native_os.readWhole` on Desktop), 100% WebGPU / Vulkan / Android / Headless parity, graceful in-engine fallback if offline. |
| **D3** | First-hour pacing, opening & gating | **Scripted First-Hour Gating (`C` + bit of `A`):** Pretty scripted first hour with quiet feature/recipe/object/zone gating (zero RPG skill trees/unlock menus). Starts empty-handed in a wooded forest opening behind the clearing with actions locked and a single 3D→2D `ObjectiveMarker` guiding through the trees → arrive in the clearing for the **Mountain Reveal + `OUTFIRST TRAILS` Title Splash**. |
| **D4** | Cutscene simulation & skipping | **`A` — Freeze Solo, Co-op Live, Hold-to-Skip 1.2 s:** Blocking cutscenes/videos freeze solo sim (hunger/cold/fire/cooking/clock) while keeping co-op live (`worldGoesOn(has_friends)`); non-blocking moments (clearing splash, world omens) keep live play; hold `Esc`/Space/touch `1.2 s` skips (cue hidden until pressed). |
| **D5** | Co-op & save scope | **`A` — Host-Synced World Stage & Cutscenes:** Host owns `QuestState` in `quests.bin` (`OFTQ` v1) and syncs stage/beat/zone/cutscenes over Channel 1 `quest_sync = 0x6D` + `welcome_state` (guests report facts so any friend advances the shared stage; late joiners inherit the world's open stage). |
| **D6** | Far, very high mountain goal (TBD) | **`A` — Decoupled `GoalAnchor`:** Resolves at world creation to a real distant landmark mountain (~1.5–2.5 km from trailhead, persisted in `quests.bin`) with sparse bearing cues and `summit_arrival`, cleanly swappable later to a 2–4 km / 300–500 m mega-peak + `lod_64`/`lod_128` horizon LOD without touching quest-engine logic. |

---

## 6. Phased Implementation Roadmap (Implemented on `oft_quests`)

- **Phase 1 — Core Quest Engine, Gating & Persistence (`D3`):** DONE — `examples/cubyz/quests.zig` (`TutorialStage`, `Capabilities`, `ZoneBound`, `ObjectiveMarker`, `Fact`, `BeatDef`, `QuestState`, `GoalAnchor`, `quests.bin` `OFTQ` v1 + CRC32) + `trailhead.findForestOpening` & `trailhead.findDistantPeak` + 65-minute unit tests at 60 Hz and 4 Hz.
- **Phase 2 — Runtime Event Hooks, Gating, P2P Sync & Dual-Phase Whisper HUD (`D1 = A`, `D3`, `D5 = A`):** DONE — `Capabilities` gating (`asksOfHands`, `placeTouchControls`, empty-handed Stage 0 forest start + progressive `grantQuestKitTier`, crafting recipe tier filter, rabbit gating, soft `ZoneBound` outward deceleration + rim whisper), ~18 `noteQuestFact` hooks across `cubyz.zig`/`backcountry.zig`/`game_ui.zig`, Channel 1 `quest_sync` (`0x6D`) host snapshot + guest fact relay in `net_protocol.zig`, 3D→2D `ObjectiveMarker`, and Desktop/Touch Dual-Phase Whisper HUD + `Tutorial Hints` toggle + `/quest`, `/stage <0..4>`, `/cutscene <1..4>` dev commands.
- **Phase 3 — Pluggable `EventDirector`, Title Splash & In-Engine Cutscenes (`D4 = A`, `D5 = A`):** DONE — `examples/cubyz/cutscenes.zig`, live non-blocking `clearing_mountain_reveal_splash` (`OUTFIRST TRAILS — THE TRAILHEAD CLEARING`), blocking `LocalViewOverride` 3D camera rails (`first_dawn_horizon_pan`, `far_peak_vision` overlook fallback, `summit_arrival` orbit fallback), smooth FOV ease, wilderness audio ducking, solo simulation freeze / co-op live (`freezeWorldSim`), letterbox bars, captions, and `1.2 s` hold-to-skip.
- **Phase 4 — Pure-Zig MPEG-1 + Ogg Vorbis Video Backend (`D2 = A`):** DONE — `examples/cubyz/mpeg1.zig` (ISO/IEC 11172-2 I/P/B decoder + `.zvid` container), `examples/cubyz/shaders/video_yuv_fs.zig` + `video_yuv_fs_io.zig` (BT.601 planar 4:2:0 `r8_unorm` fullscreen shader), lazy `VideoOverlayPass` in `examples/cubyz/renderer.zig`, lazy Web `z.http_fetch` + OPFS `z.web.storage` cache & Native `z.native_os.readWhole` synced via `z.music.getTimePlayed`, with seamless offline in-engine camera fallback.
- **Phase 5 — Far Mountain Goal Hook & Audit (`D6 = A`):** DONE — `GoalAnchor` resolves at world creation via `trailhead.findDistantPeak` (~1.2–3.6 km), persisted in `quests.bin`, with 8-way cardinal hints & `summit_arrival`, plus `examples/cubyz/audit_quests.script` and synced `src/notes/tutorials/cubyz-voxel-tutorial.html`.

---

## 7. Implementation Journal (Dec 26, 2026)

- **Branch & Merge:** Implemented on `oft_quests` (`0156e29`), then merged `origin/main` (`95240e3b`, carrying Neon3's Phase W1 lake water and Neon1's `neon1_replication`). Reassigned `P2pPacketKind.quest_sync` to `0x6D` right after `neon1_replication`'s `0x66..0x6C` tags, keeping `P2pWelcomeState` binary layout untouched.
- **Verification:**
  - `zig build test-cubyz`: full merged suite (includes `trailhead`, `quests`, `mpeg1`, `cutscenes`, `net_protocol`, `water_surface_kernels`, and P2P replication tests).
  - `zig build lint-check` across all touched `.zig` files: **0 issues**.
  - `zig build cubyz -Dplatform=web -Dmode=release`: **PASS** (full WebGPU WASM build + `bridge_import_check` + `video_yuv_fs` SPIR-V→WGSL).
  - `zig build cubyz-server`: **PASS** (headless server build with `enable_client == false`).
  - `zig build corpus`: all shaders pinned, 0 regressions.
  - `zig build doc-gate doc-sync`: all pages pass, 0 drifted across all tutorials.
  - Note: headless Vulkan audit (`audit_quests.script`) is ready to run on any machine with lavapipe/Vulkan validation installed (`zig build cubyz-headless` requires `mesa-vulkan-drivers` + `vulkan-validationlayers`, which are not installed in this VM without explicit user permission).

