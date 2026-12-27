# Outfirst Trails — Master Engineering & Game Design Plan

**CLOSED on Dec 27, 2026.** The game has a repository of its own now, and this plan goes on there. Nothing is changed
here any more; this copy goes when `examples/cubyz` goes.

**Status:** v12 (Dec 24) — B1–B5, most of **B6**, the small cubes (B6.15) and the first half of **B10, the clearing**, are **shipped** (last: **B11, the valley** — a body that fits the woods, slim trunks, woods one can walk in, and a start beside a lake, a forest, a clearing and a mountain). **Built: B8.7**, worlds that come back. Next: B8.8, B10.6, then the backlog of §8.
**Reading order:** §1–§6 are the locked design (unchanged since v9 but for D8 and D9, which came on Dec 23, D10 to D13, which came on Dec 24, and D14 and a new D5, which came on Dec 25); §7 is the shipped roadmap; §8 the backlog; §9 decided/parked; §10 the journal; §11 the open decisions.
**Game Title:** **Outfirst Trails**
**Target Location:** `examples/cubyz/` inside `simonclavet/zimr` (keeps the `cubyz` build/test step names and 100% of existing Cubyz features intact; window & web page titles become *"Outfirst Trails (zimr)"*).
**Engine Upgrades (Clean-Room ZLIB):** `src/net_core.zig`, `tools/signal_server.zig`, `tools/render_server.zig` (`max_peers` / `room_cap` `8 -> 16`, `queued_message_capacity` `256 -> 1024`, optional `.star` topology).
**Living Tutorial:** `src/notes/tutorials/cubyz-voxel-tutorial.html` (extended alongside each milestone with *Outfirst Trails* chapters on physics fire, dancing voxel shadows, 5-LOD horizons, no-map wayfinding, passive trapping, and 16-player `.star` P2P) + link in `src/web/readme.html`.
**Date:** 2026-12-22 (v9, approved) · revised 2026-12-23 (v10: B1–B5 shipped, audit + CrossCraft/Aether study organised into §8)

---

## 1. Vision & Gameplay Loop — Why *Outfirst Trails* Feels Special

*Outfirst Trails* is a quiet, deeply tactile **first-person wilderness hiking & backcountry survival game** built on top of our pure-Zig voxel engine and `zimrphysics` — with **zero map, zero HUD progress bars, zero canned animations, zero pre-built human structures, and zero external dependencies beyond `zimr`**.

**What it is about (Simon, Dec 23):** *"The game is not about digging anyway. I am ok with not being minecraft. I want to see the cubes but the lighting and the large draw distance and thick trees and bushes in which we carve trails should make it feel different. The game is about clearing a small area of thick forest to make a fire."* Where the text below says otherwise, this counts.

**What the woods are like (Simon, Dec 24):** *"The trees are too thick. One or two blocks wide should be enough. The character height should be just under 5 blocks, and should fit under most trees. Bushes could block the paths but it should be possible to walk in the forest easily. Tweak worldgen so we spawn next to a lake, a forest, a clearing, a mountain. Lets go immediately for diversity."* And: *"Capsule width should be just under one block."* This replaces what D9 and B10.1 said of Dec 23's woods.

Every feature already in `examples/cubyz/` stays 100% intact (mining, building, crafting, forged tools, `zimrphysics` boats/minecarts/crates/compounds/ragdolls, `cubyz-server`, OPFS `.cubyzsave`, all 34 existing tests). *Outfirst Trails* layers a cohesive nomadic backcountry loop right into that same unified world:

1. **Morning (Dawn -> Midday, 15-minute daylight window):**
   - Step away from the warm ashes of last night's fire. Walk your **Yellow-flagged** rabbit snare spur through the birch/spruce understory and your **Blue-flagged** stream fish traps in the shallow gravel creek.
   - Check the **Brass Compass** in your hand, study the 5-LOD mountain ridge silhouettes 1.5–2 km away, and decide whether local wood & trap yields still hold — or if it's time to pack up, tie fresh **Orange** ribbon flags on tree trunks across the next pass, and establish a new valley camp.
2. **Late Afternoon (Golden Hour):**
   - Choose a sheltered spot (under a natural rocky cliff overhang if rain clouds are rolling in, or beside a pine-sheltered bend of a creek).
   - Gather fallen dry twigs, medium branches, and heavy deadfall logs from the forest floor (`E` to pick up).
   - Drop physical rigid-body branches **freeform into a real `zimrphysics` pile** (`RMB`) — small dry kindling low, bigger branches laid freely across the top, cradled by physical river stones on sloped ground.
3. **Dusk & Night (Real-Time 5-Minute Night Around the Fire — No Sleeping):**
   - Equip **Matches**, aim at a dry twig at the base of your pile, and strike (`LMB`/`RMB`). **That exact raycast point on that exact branch ignites.**
   - Watch `FireElement`s slowly creep along the twig and lick upward across contact/convection gaps into the larger branches stacked above, casting **real dancing flickering shadows** across dark tree trunks and boulders while HDR embers drift toward the Milky Way.
   - Drop trapped rabbit or brook trout onto hot stones/embers (or hold it near the flames) until it sizzles golden-brown; eat around the fire as your night's rest.
   - Night is cold: after a minute away from the fire a line says so, *"You are cold."*, and nothing else happens (D5). The dark woods are open to whoever wants another armful of branches.
   - Share the entire expedition with up to **15 friends (16 players total)** across Native and WebGPU simply by clicking **Host World** and sending them a code like `"witty-5"`, one word and a number.

---

## 2. Locked Decisions Summary (D1–D14)

| ID | Topic | Locked Design Choice |
|---|---|---|
| **D1** | **Scope & Mode** | Single unified mode inside `examples/cubyz/` keeping 100% of existing Cubyz features; adds freeform campfires, cooking, tree trail flags, passive rabbit/fish trapping only (no hunting, no fishing), nomadic base moves every ~2 days, and **no map**. |
| **D2** | **Fire, Clock & HUD** | **Fully physics-driven (`zimrphysics`), zero canned animations**: freeform branch piles, exact raycast-point match ignition, emergent `FireElement` multiplication/spread/collapse (bigger branches on top last longer). **20-minute day/night cycle** (15 min day, 5 min night — **no sleeping**). **No stamina or awakeness management.** |
| **D3** | **Firelight & Shadows** | Hybrid **8-light dynamic flickering GPU firelight** (terrain, water, entities) + **`64x64x32` voxel occupancy atlas** for **real dancing fire shadows** + **HDR blooming flames/chars/sparks/smoke** + **`1024x1024 rgba16_float` directional sun/moon shadow map** + Milky Way sky + **5-LOD horizons**. |
| **D4** | **No-Map Wayfinding** | Pure trailcraft (4-color fluttering tree flags, stacked stone cairns, 3D carved wooden signposts, tall campfire smoke plumes, 5-LOD skyline) + physical handheld **Brass Compass** only (3D compass in hand with magnetic red needle; zero HUD compass bar, zero binoculars, zero map). |
| **D5** | **Hunger and cold** (Dec 25) | **Nobody dies, of anything.** Hunger and cold are **two lines of text** and nothing else: no bars, no frost, no gray, no slower step. *"You are hungry."* comes after 40 minutes without food and then every 20, and goes with the first bite. *"You are cold."* comes after a minute of night, or of snow, without a fire or a roof and then every 5, and goes by a fire or under a roof. Each stands there for five seconds. Before, one died of either; Simon, Dec 25: *"Actually remove dying completely. Just the text you are cold and you are hungry are enough"*. |
| **D6** | **World Purity** | **100% untouched natural wilderness** — zero pre-built human structures (only natural peaks, valleys, mountain streams, waterfalls, caves, cliff overhangs, spruce/birch/oak forests, scree slopes, fallen mossy logs, and camps/flags/cairns/traps *players* build). |
| **D7** | **Multiplayer** | **16-player peer-to-peer host-in-world** working across **both Native and WebGPU** via a simple shareable join code (`"witty-5"`). **No host migration, no friend list.** Built on `z.net.Session` upgraded to `max_peers = 16` + `.star` topology. |
| **D8** | **Small cubes** (Dec 23) | A cube is **a third of a metre** wide, with 16 texels a side. People, trees, bushes, caves and tools keep their size in metres, and so does every number a player reads. **One click sets one cube**, and a cube takes the strokes it can stand (D14). The hiker walks up a step of one cube without a jump, and the eye rises smoothly. Worlds saved before do not open; the game says why. |
| **D9** | **The clearing** (Dec 23) | ~~A trail starts in thick forest, with no more room than a body needs.~~ (D12.) The **machete** goes through growth in wide swaths and leaves wood and ground alone. The place one clears, and the fire on it, are the goal of the day. The cubes stay visible; light, far view and thick growth make the difference. |
| **D10** | **The body** (Dec 24) | Just under **5 cubes high and one cube wide**: 1.62 m by 0.28 m (a cube is 0.333 m, and the physics keeps 2 cm of air on every side). It fits through a gap of one cube and under anything that leaves five cubes free. |
| **D11** | **Woods one walks in** (Dec 24) | Trunks are **one or two cubes** wide and stand about four metres apart; under most trees one walks upright. Undergrowth stands in clumps with ways between them: a bush may close one way, never the forest. |
| **D12** | **Where a trail starts** (Dec 24) | In a **clearing** on the shore of a **lake**, with the **forest** behind and a **mountain** across the water. |
| **D13** | **The keys** (Dec 24) | **Shift** held runs. **C** crouches, and sinks in flight and in water. **H** flies and lands, for whoever has the cheats on (D14). Space jumps. No key presses the page's fullscreen button: it answers to a click alone. |
| **D14** | **Hands take their time** (Dec 25) | One pair of hands does **one thing at a time**, and nothing else begins before it is over: a finger that hammers on a button gets no further than one that stays on it. The times are Minecraft's, or close to them. **A blow** every 0.35 s by hand and every 0.6 s with the machete. **A cube** of soil takes 0.7 s by hand; one of a trunk 2.8 s by hand and 1.8 s with the machete; one of stone 6.7 s by hand and 1.3 s with a pickaxe. **Set down**: four cubes a second, and three pieces of wood. What takes longer than a blow is **held**, and comes to nothing when it is let go: 1.6 s for a meal, 0.8 s for berries and for a flag, 1.5 s for a trap. The arm, the chips, the sound and cracks on the cube show how far one is, no bar (D5). **Flying** is a help for who builds the game: the FLY button and H work only with **Dev Cheats** ticked in the settings. |

---

## 3. Architecture, Module Boundaries & Engineering Invariants

### House Rules (Zero Compromise)
- **Zero external dependencies except `zimr`** (`link_libc = false` on `cubyz-server` and tests). Zero external image, model, or audio files.
- **Zero mutable module globals:** Every state struct lives inside `AppState` or `ServerWorld` and is explicitly passed by pointer.
- **Flat, verbose, human-readable Zig:** Only **2 new Zig source modules** (`backcountry.zig` and `wilderness_audio.zig`) + **1 new shader pair** (`sun_shadow_vs.zig`/`sun_shadow_fs.zig`). Pure ASCII comments `<= 120` cols, `std.hash_map.{String,Auto,Custom}` (never deprecated `*Unmanaged` aliases), zero `lint:off` suppressions.
- **License boundary:** Clean-room ZLIB engine upgrades live strictly in `src/net_core.zig`, `tools/signal_server.zig`, and `tools/render_server.zig`. All game code in `examples/cubyz/` remains GPLv3.

### Clean Acyclic Module Dependency Graph

```text
  [zimr Engine (ZLIB)]
    src/net_core.zig (max_peers=16, .star topology, queue=1024)
    src/zimrphysics.zig, src/sound.zig, src/wgpu.zig, src/jobs.zig
                |
                v
  [examples/cubyz/ (GPLv3)]  — strictly DAG, zero cycles:
    voxel.zig ──► items.zig ──► terrain.zig ──► world_sim.zig
        │             │                               │
        │             └──────────► meshing.zig ◄──────┘
        │                              │
        ├──────────────────► entities_fx.zig ◄────────┤
        │                         │                   │
        │                         ▼                   │
        └──────────────────► physics.zig ◄────────────┘
                                  │
                                  ▼
                         backcountry.zig  (NEW: fire, cooking, flags, cairns, traps,
                                  │        depletion, weather, hunger/cold, persistence)
                                  │
         wilderness_audio.zig (NEW: pure-Zig PCM synthesis + ambient mixer)
                                  │
    net_protocol.zig    game_ui.zig    renderer.zig (+ shaders/*.zig, cubyz_compute.zig)
          └──────────────────┬────────────────────┘
                             ▼
                         cubyz.zig  (AppState orchestrator, 5-LOD streamer, P2P host/join)
```

> **Note on `kernels.zig`:** Off-thread Web Worker chunk generation & meshing (`examples/cubyz/kernels.zig`) imports only `voxel.zig`, `terrain.zig`, and `meshing.zig` — staying completely lightweight and 100% bit-identical to synchronous generation.

---

## 4. Detailed System Specifications, Data Structures & Exact Math

### 4.1 Physics-Driven Freeform Fire & Emergent `FireElement` Simulation

Owned by `BackcountryState` in `examples/cubyz/backcountry.zig`, bridged cleanly to `VoxelPhysicsWorld` (`physics.zig`).

#### A. Physical Wood Classes (Solving the `penetration_slop = 0.02 m` Trap)
`src/zimrphysics.zig:182` uses `penetration_slop = 0.02 m` (`2 cm`) and broadphase `margin = 0.1 m`. A twig whose collider half-extent is `0.021 m` would sink ~95% into the ground or another twig before Baumgarte stabilization responds.

**Pre-engineered solution:** Separate **physics collider half-extents** (guaranteed `>= 0.045 m` — more than `2.25×` `penetration_slop`!) from **rendered visual half-extents** (crisp slender wood proportions), paired with high wood friction and settling damping so freeform piles stack tightly and sleep dead-still within ~`0.8 s`:

| Class (`FirewoodSize`) | Visual Size (`L × W × H`) | Physics Half-Extents (`hx, hy, hz`) | Mass | Fuel (`fuel_sec`) | Ignition Threshold | Match Ignition? |
|---|---|---|---|---|---|---|
| `.twig` (Kindling) | `0.54 × 0.056 × 0.056 m` | `0.270, 0.046, 0.046 m` | `0.45 kg` | `60 s` | `0.22` | **Yes — 1 match strike** |
| `.branch` (Medium) | `0.94 × 0.096 × 0.096 m` | `0.470, 0.054, 0.054 m` | `1.85 kg` | `195 s` | `0.65` | Slowly if bone-dry; easily from twigs below |
| `.log` (Big Branch) | `1.28 × 0.156 × 0.156 m` | `0.640, 0.078, 0.078 m` | `5.60 kg` | `450 s` | `1.35` | No — place freeform on top of smaller fire |

- **Rigid-body tuning for all `FirewoodBody` instances:**
  - `friction = 0.85`, `restitution = 0.03`, `linear_damping = 0.35`, `angular_damping = 0.65`, `inertia_multiplier = 1.35` (prevents slender-rod torque jitter in deep piles!).
  - `DynamicBodyKind` (`physics.zig:112`) adds 3 new variants: `.firewood_twig`, `.firewood_branch`, `.firewood_log`, plus `.hearth_stone` (`half_extent = 0.11, 0.09, 0.075 m`, mass `4.2 kg`, friction `0.90`, restitution `0.04`) and `.cooking_food` (`half_extent = 0.10, 0.07, 0.05 m`, mass `0.6 kg`, friction `0.88`, restitution `0.02`).
- **Freeform Placement Ergonomics (Zero Animation):**
  - Equip Twig / Medium Branch / Big Log / River Stone -> press `RMB` -> spawns the physical rigid body `1.15 m` ahead of the player eye along the look ray (clamped `0.15 m` short of any solid block/branch hit so it never spawns embedded inside terrain!).
  - Orientation defaults perpendicular to horizontal look yaw (`+±10°` deterministic variation) so laying logs criss-cross onto a pile is effortless; tapping `R` toggles between **crosswise** and **lengthwise** drop orientation. Initial velocity is a gentle `0.35 m/s` forward settle (never launches the existing pile!).
  - Press `E` while aiming at a branch/stone/food within `3.2 m` -> `pickDynamicEntity` retrieves it into inventory. If the branch currently hosts any burning `FireElement` (`intensity > 0.15`), pickup refuses safely with a quiet status cue: *"Too hot to pick up."*

#### B. Exact Core Structs (Flat, Fixed-Cap, Zero-Allocation Tick)

```zig
pub const max_live_firewood: usize = 96;        // Active zimrphysics wood bodies within 96 m
pub const max_dormant_firewood: usize = 512;    // Dehydrated distant camp wood (0 physics CPU)
pub const max_fire_elements: usize = 192;       // Active cellular fire nodes across all camps
pub const max_cooking_bodies: usize = 32;       // Live physical food pieces cooking on/near fires
pub const max_clustered_fire_lights: usize = 8; // GPU UBO point lights per frame

pub const FirewoodRecord = struct {
    wood_id: u32,                // Monotonic persistent ID (synced across P2P & .cubyzsave)
    phys_entity_id: u32,         // 0 when dormant; matches DynamicBodyEntry.entity_id when live
    size: FirewoodSize,          // .twig | .branch | .log
    world_pos: [3]f64,           // Authoritative double-precision pos (for stasis & saves)
    rot: Quat,                   // Orientation synced from zimrphysics while live
    fuel_sec: f32,               // Remaining burn seconds (0 -> burnout & collapse)
    max_fuel_sec: f32,           // Initial fuel (drives visual thinning & char ratio)
    moisture: f32,               // 0.0 bone dry .. 1.0 rain-soaked
    surface_heat: f32,           // Accumulated pre-ignition heat (0.0..2.0, decays smoothly)
    char_ratio: f32,             // 0.0 bark -> 0.5 charred black -> 1.0 glowing coal crust
    dormant: bool,               // true when > 96 m from nearest player (no physics body)
};

pub const FireElement = struct {
    active: bool = false,
    wood_id: u32 = 0,            // Host FirewoodRecord.wood_id
    local_pos: [3]f32 = .{ 0, 0, 0 }, // Body-local anchor (automatically rebase- & roll-safe!)
    intensity: f32 = 0.0,        // 0.05..1.0: drives flame height, heat, sparks, light weight
    spread_timer: f32 = 0.0,     // Countdown to next axial creep / convective jump check
    age_sec: f32 = 0.0,
    phase: f32 = 0.0,            // Per-element flicker phase offset (deterministic from id)
};
```

#### C. Exact-Point Match Ignition & 5 Hz Emergent Spread Rules
1. **Strike Match (`LMB` or `RMB` while holding Matches, reach `3.4 m`):**
   - Cast `phys_world.pickDynamicEntity(3.4)`. If hit is `.firewood_*`:
     - Consume 1 match, play crisp phosphorus strike SFX, emit 8 HDR orange sparks at `hit.point_local`.
     - Compute exact **body-local coordinates**:
       `local_hit = rotate(qconj(body.rot), hit.point_local - body.com_pos)`
       and clamp each axis to the branch's visual half-extents so the flame hugs the bark surface.
     - Seed a `FireElement` at `local_hit` with `intensity = 0.32` and inject `surface_heat += 0.45` into the struck branch.
     - On dry `.twig` (`threshold = 0.22`), `surface_heat >= threshold` immediately -> flame catches, grows, and starts multiplying! On a wet `.log` (`threshold = 1.35 * (1 + 2*0.8) = 3.51`), the match flame sizzles with white steam and dies in ~`2.5 s` — intuitively teaching real firecraft with zero tutorial popups!
   - **Emergency Anti-Soft-Lock (Bow Drill):** Players start with `30` matches. If matches ever reach `0`, players can craft a **Bow Drill** (`2 Twigs + 1 Cordage + 1 Medium Branch`): holding `LMB` on a dry twig for `3.0 s` generates friction smoke and ignites a small ember (`intensity = 0.22`) at the exact aim point. Matches remain vastly faster and precious, while making permanent soft-lock impossible.
2. **Emergent Cellular Step (`5 Hz`, `dt = 0.20 s` — zero allocations):**
   - For each active `FireElement`:
     - Resolve its live world position from its host `FirewoodRecord`: `world_p = body.com_pos + rotate(body.rot, elem.local_pos)`.
     - **Shelter & Rain Check (cached per wood every `1.0 s`):** Check 10 voxels straight up (`+Z`) from `world_p`. Any solid overhang (`stone`, `dirt`, `spruce_leaves`, etc.) grants `shelter_factor = 0.85` (blocking rain!). Exposed rain (`rain_intensity * (1 - shelter_factor)`) subtracts `0.18 * rain * dt` from `intensity` and adds moisture to unlit wood.
     - **Cooperative Cluster Heat:** Sum nearby `FireElement` intensities within `0.48 m` (`cluster_heat`). A lone stick burns dimly (`target_intensity ~ 0.42`); 4+ clustered elements build a self-sustaining roaring heart (`target_intensity -> 1.0`).
     - **Host Moisture Drying & Fuel Burn:** Active elements dry their host (`moisture -= (0.08 + 0.14 * elem.intensity) * dt`), emitting white steam particles while `moisture > 0.20`. Fuel burns at `dt * (0.45 + 0.75 * elem.intensity) * (1.0 - 0.35 * moisture)` (bigger logs have `7.5×` more fuel than twigs, naturally lasting 7–10 minutes!). `char_ratio = clamp01(1.0 - fuel_sec / max_fuel_sec)`.
     - **Slow Axial Creep (Same Branch):** When `elem.intensity > 0.42` and `spread_timer <= 0` (every `2.8..4.6 s`), try placing a sibling element at `local_pos.x ± 0.18 m` (clamped inside `±(half_len - 0.04)`). Succeeds if no other element on that branch sits within `0.12 m` and pool has room (or replaces the weakest dying element `< 0.12`).
     - **Convective Jump (Nearby Branches — Upward Heat Bias!):** Every `0.20 s`, each active element adds radiant/convective heat to neighboring `FirewoodRecord`s within `0.58 m`:
       ```text
       closest_pt = closestPointOnSegment(neighbor_branch_axis, world_p)
       dist = length(closest_pt - world_p)
       dz = closest_pt.z - world_p.z
       convection_bias = (dz > 0.0) ? (1.0 + 1.2 * clamp01(dz / 0.45)) : 0.75
       heat_transfer = elem.intensity * convection_bias * (1.0 - dist / 0.58)^2 * 0.65 * dt
       ```
       Neighbor `moisture` dries from `heat_transfer`; once `neighbor.surface_heat >= threshold * (1.0 + 2.0 * neighbor.moisture)`, a new `FireElement` ignites on `neighbor` at `closest_pt` in `neighbor`'s body-local space!
     - **Burnout & Physical Pile Collapse (Critical `zimrphysics` Invariant!):**
       - When `wood.fuel_sec <= 0.0`:
         1. Emit 18 rising HDR ember sparks + dark ash puffs along the branch axis, play crisp snap/crumble sound.
         2. Remove all `FireElement`s attached to `wood_id` (transferring `0.35` residual heat burst to nearby surviving branches!).
         3. **CRITICAL WAKE PASS:** Because `zimrphysics.World.removeBody` (`src/zimrphysics.zig:9026`) does **not** automatically wake sleeping bodies resting on top of the removed body, iterate live dynamic bodies within `wood_aabb` expanded by `0.40 m` (or all firewood/food/stone bodies within `1.5 m` of the burnout point) and call `phys_world.phys_world.wakeBody(allocator, body_idx)` **BEFORE** removing the burned branch!
         4. Call `phys_world.removeDynamicBodyById(wood.phys_entity_id)`. Upper logs immediately wake and physically tumble down into the hot core!
3. **Stasis Dehydration / Rehydration (Scales Across Kilometers & Multiple Bases):**
   - Hysteresis band: live firewood farther than `96.0 m` from the nearest player (all 16 players in multiplayer!) dehydrates (`dormant = true`, physics body freed, exact `world_pos` + `rot` + `fuel_sec` + `char_ratio` preserved; active fire elements decay gently on a coarse 1 Hz timer).
   - When any player hikes back within `72.0 m` of a dormant camp (following their orange trail flags!), dormant branches rehydrate cleanly into `zimrphysics` (up to `max_live_firewood = 96` nearest active bodies).
4. **Physical Radiant Cooking (Zero Cooking UI):**
   - `CookingBody` (`max = 32`): raw `rabbit_meat` or `brook_trout` dropped physically (`RMB`) onto hearth stones/near embers, OR held out in hand while aiming/standing near active fire (`< 1.05 m` from `FireElement`s).
   - Radiant heat rate = `sum(elem.intensity * max(0, 1 - dist / 1.05)) * 0.045 * dt` -> takes `~22–35 s` to reach `cook_progress = 1.0` (**Cooked**).
   - Clear diegetic cues (no progress bar):
     - `0.00..0.45`: raw pink/silver tint, gentle rising warmth.
     - `0.45..0.99`: sizzling sound + white aromatic steam puffs, color browns smoothly.
     - `1.00..1.60`: golden-brown **Cooked** (`[E] Pick up Cooked Rabbit / Cooked Trout`!).
     - `> 1.60`: dark smoke + blackened **Charred** (still edible in an emergency: it fills for 10 minutes and not for 40, rewarding attention!).

---

### 4.2 20-Minute Day/Night Cycle, Hunger & Cold

#### A. Asymmetric 20-Minute Clock on Existing `world_time_ticks % 24000`
At `20` server TPS (`world_sim.zig`), `24,000` ticks = **exactly `1,200` real seconds = `20.0` minutes**:

| Tick Range (`ticks_in_day`) | Real Duration | Phase | Sky & Sun/Moon Geometry |
|---|---|---|---|
| `0 .. 1800` | `1.5 min` (`90 s`) | **Dawn Alpenglow** | Sun rises `0° -> 18°` East, warm rose-gold horizon fog, morning birds |
| `1800 .. 15600` | `11.5 min` (`690 s`) | **Daytime Hiking** | Sun arcs `18° -> 68° -> 18°`, crisp alpine sky, distant peaks clear |
| `15600 .. 18000` | `2.0 min` (`120 s`) | **Sunset Golden Hour** | Sun drops `18° -> -2°` West, deep amber-violet alpenglow on snowy peaks |
| `18000 .. 24000` | `5.0 min` (`300 s`) | **Starlit Night** | Sun below horizon (`day_bright = 0.14`), silver Moon arcs `12° -> 52° -> 12°` casting moonlight shadows, Milky Way + stars visible, night cold active |

> Existing `/time <ticks>` admin command continues working seamlessly with zero changes to network clock encoding!

#### B. Hunger and Cold: Two Lines of Text (`needs.zig`, D5)

Until Dec 25 these were two hidden meters that grayed and froze the picture and could end the game. Now nobody dies, and
hunger and cold do nothing but say a word. The numbers are those of `robot_oft_plan.md` (5.12), in minutes of play and
not of the world's clock, for how long a day lasts is a setting:

| | The line | Comes | Goes |
|---|---|---|---|
| **Hunger** | *"You are hungry."* | after 40 minutes without food, then every 20 | after 5 seconds, or with the first bite |
| **Cold** | *"You are cold."* | after a minute of night or of snow without a fire or a roof, then every 5 | after 5 seconds, or at once by a fire or under a roof |

- **Food fills for a while:** a cooked rabbit for 40 minutes, a cooked trout for 20, charred meat for 10, a handful of berries for 7. Nobody eats ahead. Berries never bring the next line sooner than eating nothing would.
- **A fire** counts from about 3.3 m away and nearer: the sum of `elem.intensity * max(0, 1 - dist / 4.8)^1.6` over the `FireElement`s that the player's chest sees (a wall keeps the warmth off, a low step does not) is above `0.15`. Fire, roof and snow are looked up four times a second. Five seconds by a fire take all the cold away.
- **A roof** is anything solid within 10 m above the head. Leaves are none: in the woods they hang over 71 % of the ground, and nobody would be cold there. Wood hangs over 6 places in 12,000.
- **Snow** is snow that falls on the hiker, or that lies under their feet; a jump takes nobody out of it. Leaves keep off the snow that falls, as one sees: no flake is drawn under them.
- **By day in the open** the cold goes as slowly as it came. In **creative mode** nothing is counted.
- What comes from the air and from the fire stays, for it says nothing of the hiker: white breath every 2.4 s at night and above 85 m, the glow of a fire at the picture's rim, its light on the hands.
- **The save** keeps the two numbers in their old places, so a world from before opens as it was. How wet one was mattered only to the cold: a zero stands in its place.

---

### 4.3 Wayfinding Without a Map — Tree Flags, Cairns, Signposts & Brass Compass

```zig
pub const FlagColor = enum(u8) {
    orange = 0, // Main base-to-base trail
    yellow = 1, // Rabbit snare spur
    blue = 2,   // Creek / fish-trap marker
    red = 3,    // Camp / danger / pass
};

pub const TrailFlag = struct {
    id: u32,
    trunk_block: [3]i32,     // World block coordinate of the tree trunk (oak/spruce/birch)
    face: voxel.Neighbor,    // Side face (+X, -X, +Y, -Y) approached by the hiker
    color: FlagColor,
    placed_day: u16,
    owner_peer_id: u32,
};

pub const StoneCairn = struct {
    id: u32,
    base_block: [3]i32,      // Solid stone/scree/snow block supporting the cairn
    stone_count: u8,         // 1..5 stacked tapered alpine stones (RMB adds +1 stone)
    owner_peer_id: u32,
};
```

- **Tree Trail Flags (`max = 512`):**
  - Crafted from `1 Plant Fiber / Cloth Strip` (bundle of `8` flags; starting pack includes `16` flags so you can blaze immediately). Tap `R` while holding Trail Flags to cycle color (`Orange -> Yellow -> Blue -> Red`).
  - Aim at any side face of `oak_log`, `spruce_log`, `birch_log`, or `oak_fence` within `4.0 m` and click `RMB` -> snaps a tight cloth wrap around that face + **two thin ribbon tails (`0.38 m` and `0.28 m`)** hanging flush off the bark face normal.
  - Ribbon tails animate smoothly with deterministic wind phase (`sin(t * (2.5 + 4*wind_speed) + hash(id))`), rendered as crisp `OrientedBoxInstance`s with subtle moonlit visibility (`ambient floor 0.22`) so flags gleam unmistakably in moonlight and firelight from `50+ m` through dark timber!
  - `E` on a flag unties and returns it to your inventory. Breaking the host tree trunk automatically drops/returns attached flags!
- **Stacked Stone Cairns (`max = 256`):**
  - Equip River Stones -> `RMB` on top of solid rock/scree/grass on a treeless ridge -> places stone 1 (`0.34 m` wide base); clicking `RMB` again on the same spot stacks up to `5` tapered stones (`0.95 m` tall skyline marker visible against bright sky/fog!).
- **Handheld 3D Brass Compass (Zero HUD Bar — D4):**
  - Starter gear item in hotbar. Held-item builder in `entities_fx.zig` renders a 3D machined brass bezel, recessed ivory dial face, subtle dark N/E/S/W cardinal ticks, and a **two-tone magnetic needle (crimson North tip, dark steel South tail)**.
  - Physics-damped spring needle (`needle_yaw`, `needle_vel`, `stiffness = 48.0`, `damping = 7.5`) tracks world North (`+Y`, azimuth `pi/2` in our Z-up coordinate system) relative to player camera yaw — swinging realistically as you pivot around a ridge!

---

### 4.4 Passive Trapping & Nomadic Ecological Depletion

```zig
pub const TrapKind = enum(u8) { rabbit_snare = 0, fish_trap = 1 };
pub const TrapState = enum(u8) { set = 0, caught = 1, sprung_empty = 2 };

pub const TrapEntry = struct {
    id: u32,
    kind: TrapKind,
    world_pos: [3]i32,
    facing_yaw: f32,
    state: TrapState,
    habitat_score: f32,        // 0.0..1.0 cached from terrain/biome/water at placement
    placed_time_sec: f64,
    next_eval_time_sec: f64,   // Lazy evaluation timestamp (works even 2 km away!)
    owner_peer_id: u32,
};

pub const EcoCellKey = struct { cell_x: i32, cell_y: i32 }; // 64 x 64 m world cell
pub const EcoCellState = struct {
    yield_factor: f32 = 1.0,   // 1.0 untouched valley -> 0.15 depleted after ~4 harvests
    last_update_sec: f64 = 0.0,
};
```

- **Rabbit Snare (`2 Twigs + 1 Cordage`):**
  - Placed on solid forest/meadow dirt, grass, or snow (`RMB`). Computes `habitat_score` once from surrounding `7×7` blocks (forest/taiga trees + berry bushes + natural dirt runs = `0.75–1.0`; open meadow = `0.45`; bare alpine scree = `0.15`; water = invalid!).
  - Renders as 3D bent hazel sapling + wooden stake + cord loop. When `.caught`, the pole springs upright holding a caught wild rabbit! Press `E` to collect `Raw Rabbit` + automatically reset or pick up the snare.
- **Woven Wicker Fish Trap (`4 Twigs/Branches + 2 River Stones`):**
  - Placed directly in `1–2` block deep water with solid pebble/sand/dirt bed below (`RMB`). Renders submerged through Beer-Lambert crystal water as a woven funnel basket pinned down by two stones; when `.caught`, a shimmering silver-speckled Brook Trout moves softly inside the basket!
- **Lazy Timestamp Evaluation (Decoupled from Loaded Chunks!):**
  - Every `2.0 s` (and immediately upon save load), iterate the flat `traps` array (`<= 128` entries — `< 0.005 ms`!).
  - Whenever `world_time_sec >= trap.next_eval_time_sec` and `trap.state == .set`:
    - Check distance to **all active players** (`> 24 m` for rabbit snare, `> 18 m` for fish trap). If any player is right beside the trap, advance `next_eval_time_sec += 45.0` (game won't walk into a trap while you stand over it!).
    - Otherwise lazily recover the trap's `64×64 m` `EcoCellState` (`yield = min(1.0, yield + 0.18 * elapsed_days)`), compute `p_catch = clamp01(trap.habitat_score * eco_cell.yield_factor * 0.42)`, and roll deterministically:
      - Hit -> `trap.state = .caught`, decrement `eco_cell.yield_factor = max(0.15, yield - 0.22)`.
      - Small miss chance (`0.08`) -> `trap.state = .sprung_empty` (wily rabbit tripped the loop — rewards checking and resetting!).
      - Otherwise -> `trap.next_eval_time_sec += 90.0..150.0` (typical catch window: **3–7 real minutes** in fresh territory!).
- **Why You Move Base Every ~2 Days:**
  1. Ground twigs/branches harvested near camp are tracked per-chunk in `GatheredScatterMask` (`u64` bitmask of the chunk's deterministic scatter sites) — they stay cleared for days, pushing your night branch-runs farther from the fire!
  2. After 4–5 rabbit/trout catches around camp, that `64×64 m` valley's `yield_factor` drops from `1.0 -> 0.15`, making fresh untrapped valleys across the next ridge far richer!

---

### 4.5 Untouched Natural Wilderness & 5-LOD Far Horizons

#### A. New Natural Blocks & Textures (`BlockTextureLayer`: `20 -> 28`, all pure-Zig 16×16 procedural art)
- `spruce_bark` (20), `spruce_rings` (21), `spruce_needles` (22) — deep evergreen alpine conifers.
- `birch_bark` (23), `birch_leaves` (24) — luminous white papery bark with horizontal charcoal lenticels (makes red/orange/blue trail flags pop dramatically!).
- `scree_gravel` (25) — fractured alpine talus/scree on steep mountain slopes.
- `river_pebbles` (26) — smooth wet river stones lining mountain stream beds.
- `berry_bush` (27) — wild forest undergrowth (forage `E` for 1–2 emergency berries; hints at rabbit runs!).
- **Zero pre-built structures (D6 = a):** Remove any artificial spawn monument if any; keep spawn on a scenic untouched natural clearing overlooking a mountain stream and distant peaks. (Existing sandbox physics keys `G`/`B`/`X` and F9 stay untouched as optional playground triggers!)

#### B. 8-Byte Greedy `FaceData` (Zero Struct Growth!)
Verified directly in `examples/cubyz/meshing.zig:203` and `renderer.zig:592` (`BlockTextureArray` sampler ALREADY uses `.address_mode = .repeat`!):
- Repurpose `FaceData.word1`:
  - `bits  0.. 7 (8)`: `texture_layer: u8` (`0..255` layers — plenty for `28` layers + future blocks!)
  - `bits  8..11 (4)`: `quad_w_minus_1: u4` (`0..15` -> quad width `1..16` voxels along face `u`!)
  - `bits 12..15 (4)`: `quad_h_minus_1: u4` (`0..15` -> quad height `1..16` voxels along face `v`!)
  - `bits 16..31 (16)`: unchanged (`bl_r:4`, `bl_g:4`, `bl_b:4`, `anim_flags:4`).
- In `chunk_opaque_vs.zig`: scale `cu *= _f32(quad_w)`, `cv *= _f32(quad_h)` before computing `ox, oy, oz` and `out.uv_layer_tint`! Hardware `.repeat` tiles the 16×16 pixel texture across merged quads automatically with **zero fragment shader cost**!
- Greedy merger in `meshing.zig` merges adjacent coplanar faces only when `(texture_layer, tint, sky_light, block_light_rgb, ao_corners, anim_flags)` match identically (always up to `16×16`!), reducing LOD 1–4 face counts by **4× to 12×** and LOD 0 face counts by **~2.5×**!

#### C. 5-LOD Concentric Streaming Ring Table (`voxel_size` = `1, 2, 4, 8, 16`)
Upgrade `cubyz_compute.max_chunk_slots` from `2048` -> **`4096`**, opaque `GpuFaceArena` from `1.125M` -> **`2,000,000` faces (`16.0 MiB`)**, and `max_inflight_chunk_jobs` from `4` -> **`8`**:

| Ring | `voxel_size` | Chunk Span (`32 * vs`) | Ring Horizontal Radius (Chunks) | World Coverage Radius | Vertical Z Layers | Est. Active Slots | Detail Level |
|---|---|---|---|---|---|---|---|
| **LOD 0** | `1` | `32 m` | `0 .. 3` (`7×7` core, slider scales `2..5`) | `0 .. 112 m` | `z in [-2..+4]` (skip uniform sky/bedrock!) | ~`180` | Full terrain, caves, ores, trees, streams, physics, scatter |
| **LOD 1** | `2` | `64 m` | `2 .. 4` | `112 .. 256 m` | `3` | ~`160` | Full terrain + trees, skip small shrubs/ores |
| **LOD 2** | `4` | `128 m` | `2 .. 4` | `256 .. 512 m` | `2` | ~`140` | Fast surface heightmap + canopy tint, skip caves/ores |
| **LOD 3** | `8` | `256 m` | `2 .. 4` | `512 .. 1,024 m` | `2` | ~`120` | Fast ridge heightmap + snowline, skip `rough_map` (aliased!) |
| **LOD 4** | `16` | `512 m` | `2 .. 4` | `1,024 .. 2,048 m` | `1` | ~`90` | Iconic distant mountain skyline silhouettes out to **2.0 km**! |
| **Total** | — | — | — | **2.0 km horizon** | — | **~690 active** (peak `< 1,400` vs `4,096` cap!) | Greedy-meshed: ~`750k–1.1M` faces total (`< 55%` of `2.0M` arena!) |

- **Coarse-LOD Lattice Speedup (`terrain.zig`):** Currently `ChunkNoiseLattice2D.max_dim = 8` returns `null` on coarse LODs (`voxel_size >= 4`) for high-frequency octaves, falling back to slow per-column noise. Solution: on `voxel_size >= 4`, skip caves, ores, tree stamps (replace tree tops with forest-canopy surface tint), and skip the `32 m` wavelength `rough_map` octave (which is sub-Nyquist at `voxel_size >= 4` anyway!), and bump `ChunkNoiseLattice2D.max_dim` to `16` (`16×16×4 B = 1 KiB` on stack!). Cuts LOD 2–4 worker generation from `~12 ms` down to **`< 1.2 ms` per chunk**!
- **Crack-Free Transitions & Strict Eviction:**
  - When every finer child covering a coarse chunk's footprint is resident in `WorldRenderer`, mark the coarse slot hidden (`active = 0.0` in `chunk_aabb_max.w`) so coarse & fine geometry **never Z-fight**!
  - Apply a tiny `-0.25 * scale` vertical skirt overlap on coarse LOD side-faces (`voxel_size >= 2`) so no 1-pixel sky pinholes peek between rings.
  - Every `0.5 s`, evict loaded chunks beyond `1.35×` their ring radius (flushing any dirty edits to `RegionFile` first!) and free their `GpuFaceArena` spans in `WorldRenderer`, guaranteeing **bounded RAM & VRAM even on a 20 km hike**!

---

### 4.6 Real-Time Dynamic Firelight, Dancing Voxel Shadows, HDR Flames & Sun/Moon Shadow Map

#### A. 8-Light Dynamic Firelight UBO (`std140` 16-Byte Stride Safe)
Shared across `chunk_opaque_fs_io.zig`, `chunk_transparent_dual_fs_io.zig`, `chunk_transparent_alpha_fs_io.zig`, and `entity_box_fs_io.zig`:

```zig
// Appended to each fragment shader's Ubo (all Vec = 16-byte aligned -> 100% WGSL/Vulkan std140 legal!):
fire_pos_rad: [8]Vec,  // xyz = floating-origin-local light pos, w = radius_m (0.0 = inactive)
fire_col_int: [8]Vec,  // rgb = warm flame color (1.0, 0.46, 0.14), w = intensity (0.0..3.5)
shadow_meta: Vec,      // x = occ_origin_x, y = occ_origin_y, z = occ_origin_z, w = occ_enabled
sun_shadow_params: Vec,// x = shadow_enabled (0/1), y = texel_size (1/1024), z = bias, w = moon_active
sun_light_vp: Mat,     // Light-space orthographic view-projection matrix (64 B)
```

- **Firelight Clustering (`backcountry.zig` -> `renderer.zig`):**
  - Cluster all active `FireElement`s into `1.8 m` spatial buckets (intensity-weighted centroid + clamped radius `5.5..14.0 m` scaling with `sqrt(sum_intensity)`).
  - Add temporary point lights for any player's lit match (`radius = 4.5 m`, `intensity = 0.85`) or active handheld torch (`radius = 10.5 m`).
  - Pick top `8` lights by `intensity / max(dist_to_camera², 1.0)`.
  - Apply crisp multi-harmonic flicker (`f = 1.0 + 0.09*sin(13.1*t + p) + 0.06*sin(21.7*t + 2p) + 0.04*sin(37.3*t)`) and tiny `±0.05 m` horizontal light-center dance on light #0 (the primary shadow-casting campfire!) so tree-trunk shadows flicker organically!
  - In `chunk_opaque_fs.zig` / `entity_box_fs.zig`: smooth inverse-square attenuation with windowed cutoff `w = clamp01(1 - (d/r)^2)^2`, dot-normal Lambert term (`0.22 + 0.78 * max(0, dot(N, L))` so grazing tree bark wraps softly with warm orange rim!), and on `chunk_transparent_dual_fs.zig`: warm orange specular glint across creek ripples!

#### B. `64x64x32` Local Voxel Occupancy Atlas — Real Dancing Fire Shadows

*(As designed for B3, and replaced on Dec 23 by B6.14: the shader walks to the fire from block to block, `shaders/fire_shadow.zig`, through a box of 32 blocks a side that `fire_occupancy.zig` paints.)*

- **GPU Resource:** `512 × 256` `r8_unorm` 2D texture (`128 KiB`, NEAREST filter, `.clamp_to_edge`), packing `32` Z-slices (`64×64` each) in an `8 × 4` grid:
  `u = ((z_idx & 7) * 64 + x + 0.5) / 512.0`, `v = ((z_idx >> 3) * 64 + y + 0.5) / 256.0`.
- **Update Trigger (Zero Wasted Work):** Snapped to integer world voxel coordinates around `fire_pos_rad[0]` (`origin = floor(fire0) - (32, 32, 10)`). Rebuilt ONLY when `origin` changes by `>= 2` blocks, when a block edits inside that `64×64×32` box, or on floating-origin rebase. Building `64×64×32 = 131,072` bytes from `ServerWorld.loaded_chunks` takes `< 0.15 ms`!
- **Strict Uniform Control-Flow Compliance (`sampler_in_branch` / `sampler_in_helper` / `spv2wgsl`):**
  - Pure branchless coordinate helper `occAtlasUv(rel_pos: Vec3) Vec2` (ZERO texture calls inside the helper!).
  - Inside `chunk_opaque_fs.zig`'s `shaderMain` at **top-level uniform scope**, execute **6 unrolled shadow taps** along the segment from `p_start = world_pos + normal * 0.12` to `fire0_pos` at `t = { 0.16, 0.32, 0.48, 0.64, 0.80, 0.92 }`:
    - Each tap unconditionally calls `io_in.fire_occ(uv_k)[0]` (100% uniform control flow -> guaranteed pass under `sampler_in_branch`, `sampler_in_helper`, `spv2wgsl`, Vulkan, and Dawn/WebGPU!).
    - Out-of-bounds taps or `occ_enabled < 0.5` multiply cleanly by `0.0` (branchless!).
    - Accumulate smooth penumbra: `occ_shadow = clamp01(1.0 - max_hit * 0.88)` -> leaves a faint `12%` warm bounce inside shadow troughs so the night forest reads clearly while **pine trunks, boulders, and cliff walls cast dramatic dancing shadows** and firelight never leaks through hills!

#### C. `1024x1024 rgba16_float` Directional Sun/Moon Shadow Map
- **Lesson from `examples/geno_dance/geno_dance.zig:331-344`:** NEVER use `rgba8_unorm` (only 256 depth levels -> severe acne) or linear filtering (smears depth across silhouettes!). Use **`.rgba16_float` color target + `.depth24_plus` depth buffer + NEAREST sampler**.
- **New Shader Pair:** `examples/cubyz/shaders/sun_shadow_vs.zig` & `sun_shadow_fs.zig` (registered in `build.zig:configureCubyzApp`).
  - Reuses the exact `faces_arena` + `chunks` SSBOs and `indirect_cmds` (filtered to chunks within `64 m` of the player -> typically ~`25–40` LOD-0 chunks, `< 0.4 ms` GPU time!).
  - Writes normalized linear light-space depth `z in [0, 1]` to `out_color.r`.
- **Texel-Snapped Ortho Frustum:** `96 m × 96 m × 128 m` box centered on the player, snapped in light-space XY to exact multiples of `96.0 / 1024.0 = 0.09375 m` so shadows stay rock-solid with zero crawling while hiking!
- **4-Tap Unrolled PCF in `chunk_opaque_fs.zig`:** Top-level uniform `s00, s10, s01, s11` samples right beside `fire_occ` (following `src/shaders/pbr_fs.zig:232-240`), with slope-scaled bias `0.0018 + 0.0035 * (1 - ndotl)` and smooth fade near the `44..48 m` frustum edge.
- **Vulkan Validation Invariant:** Prime both `sun_shadow` (one clear render pass on `init`/resize, `shadow_primed: bool`) and `fire_occ` (initial zero upload on `init`) so `cubyz-headless` maintains **0 Vulkan validation errors** whether shadows are on or off!
- **Sampler Count Check on `chunk_opaque_fs_io.zig`:** `block_atlas` (`Sampler2DArray`, slot 0) + `sun_shadow` (`Sampler2D_atSlot(1)`) + `fire_occ` (`Sampler2D_atSlot(2)`) = **3 samplers** total.

#### D. HDR Blooming Flames, Emissive Chars & Priority-Ordered `world_boxes` (`4096`, Heap-Staged)
- **Fix Stack-Size & Box-Cap Hazard Discovered in `entities_fx.zig:46,1551`:**
  - Bump `max_world_boxes` from `2048` -> **`4096`** (`256 KiB` GPU SSBO) and move the CPU staging buffer off the stack onto a heap-allocated slice owned by `WorldRenderer` (protecting WASM linear stack!).
  - Emit boxes in **3 strict priority tiers** so a spark shower can NEVER evict a player, branch, flag, or trap:
    - **Tier 1 (Guaranteed):** 16 co-op hiker avatars, physical firewood branches, cooking food, hearth stones, traps, visible tree trail flags (`< 96 m`), cairns.
    - **Tier 2 (High):** Active `FireElement` flickering flame tongues (2 crossed tapered glowing boxes per element) + glowing char fissures + existing mobs/boats/minecarts/crates.
    - **Tier 3 (Best-Effort):** HDR rising sparks, towering campfire smoke plumes (`< 180 m`), steam wisps, cold breath puffs, falling rain/snow streaks, dawn/dusk fireflies.
- **HDR Emissive Channel (`entity_box_vs.zig` + `entity_box_fs.zig`):**
  - Wire existing unused `OrientedBoxInstance.half_pad[3]` -> `out.tint_emissive[3]` (`emissive_boost`).
  - In `entity_box_fs.zig`, add `albedo * emissive_boost` AFTER ambient/sun/fire lighting and remove `clamp01` (clamping safely to `[0.0, 12.0]`) so flames (`emissive = 3.2`), glowing charred coals (`emissive = 1.6`), and sparks (`emissive = 4.5`) bloom gorgeously in our `.rgba16_float` HDR pipeline!
- **Diegetic Screen-Space Rim (`hdr_composite_fs.zig`):**
  - 1 `Vec` uniform `fire_glow: Vec` (`x` = how much a fire close by glows at the picture's rim, the rest unused): a subtle warm glow beside the fire. The frost and the gray that hunger and cold once laid over the picture are gone (D5).

---

### 4.7 Pure-Zig Procedural Wilderness Soundscape (`examples/cubyz/wilderness_audio.zig`)

Zero external audio files; builds 16-bit mono `z.Wave` PCM buffers at `24,000 Hz` in ~`8 ms` during `init` and plays them through `src/sound.zig`'s 48 main-side voices (`voice_capacity = 64`, 16 reserved for instruments):

- **5 Seamless Cross-Faded Ambient Loops (`3.0–4.0 s` each, equal-power loop-seam crossfade so zero clicks!):**
  1. `fire_crackle_loop`: Warm filtered pink-noise flame roar + Poisson-distributed crisp crackling pop impulses; volume + slight pitch shift driven continuously by nearby `FireElement` intensity & distance (`< 18 m`).
  2. `mountain_wind_loop`: Dual bandpass-swept pink noise; swells with elevation (`z > 45 m`) and storm intensity, dampens smoothly inside caves/overhangs/dense timber!
  3. `brook_stream_loop`: Resonant bubbling water filter bank; fades in smoothly within `16 m` of mountain streams/waterfalls.
  4. `rain_patter_loop`: Soft high-shelf raindrop noise; muffled gently under rock overhangs or dense spruce trees!
  5. `birds_crickets_loops` (dawn/day birdsong + night alpine crickets cross-faded cleanly across dusk/dawn!).
- **14 Procedural One-Shot SFX:** Match strike & flare, wet-wood steam hiss, branch clatter (low/med/high pitch), burning branch snap/collapse, food sizzle, eating crunch, cloth flag tie rustle, stone cairn clink, snare spring snap, fish trap splash, plus 5 surface footsteps (grass/moss, scree/gravel, crisp snow crunch, wood, shallow water splash).
- **Web Audio Unlock & Click-Free Slew:** Never call `z.sounds.play` on looping ambient tracks until the first pointer/key event arrives (`audio_unlocked: bool`) so browser `AudioContext` autoplay rules never silence ambient sound; exponentially slew loop volumes (`cur += (target - cur) * (1 - exp(-dt * 8.0))`) so zero clicks occur on transitions.

---

### 4.8 16-Player Peer-to-Peer Hosting by Join Code (Native + WebGPU)

#### A. Reusable `zimr` Engine Upgrades (Clean-Room ZLIB)
1. **`src/net_core.zig`:**
   - `pub const max_peers: usize = 16;` (was `8`), `cq_cap = max_peers * 2 + 16 = 48`.
   - `native_websocket.queued_message_capacity = 1024;` (was `256`, preventing silent packet drops when a native host relays to 15 guests!).
   - Add `pub const Topology = enum { mesh, star };` and `topology: Topology = .mesh` to `SessionConfig` (100% backward-compatible with all existing `.mesh` examples!).
   - **`.star` Topology Rules inside `Net(WsT, RtcT).Session`:**
     - On `WELCOME <my_id> [existing_ids...]`: determine `lowest_id = min(my_id, existing_ids...)`.
       - If `my_id == lowest_id` (we are Host): `addPeer(id, true)` for every existing peer, and later on `JOINED <id>`, `addPeer(id, true)` for every newcomer (up to `15` remote guests).
       - If `my_id != lowest_id` (we are Guest): `addPeer(lowest_id, false)` **ONLY** for `lowest_id`! Ignore non-host IDs in `WELCOME` and ignore `JOINED <other_guest>`!
     - On `LEFT <id>` in `.star` mode: if `id == self.host_id`, remove peer & emit `.peer_left(id)` **without** promoting another guest (`no host migration`!).
2. **`tools/signal_server.zig` & `tools/render_server.zig`:**
   - Bump `room_cap: usize = 16;` (matching `net_core.max_peers`).

#### B. Host-in-World / Join-by-Code Flow (`cubyz.zig` + `net_protocol.zig`)
- **Heap-Allocated Session:** Store `p2p_session: ?*z.net.Session = null` on `AppState` (because `Session` holds `3 × 16 KiB = 48 KiB` internal buffers — keeping it off the WASM stack guarantees zero stack overflow!).
- **Host World (1 Click):**
  - Available directly from the Pause Menu inside any live world OR on the Title/Worlds screen!
  - Calls `z.net.generateRoomName(seed)` -> e.g. `"witty-5"`, opens `z.net.Session` in `.star` mode at the discovery server `net_protocol.public_signal_server` (the box in the Co-op screen takes any other), shows, once that server has answered, a compact copyable badge: **`Hosting: witty-5  (3/16)`** with a **Copy Code** button (`z.clipboard.setText`).
- **Join World (Paste Code -> Click Join):**
  - Explicit `.guest` intent! Opens `z.net.Session` in `.star` mode on the pasted code.
  - **Ghost-Room Guard:** If `WELCOME` arrives with zero existing peers (meaning the player mistyped the code or the host already closed the room), or if no Channel 1 `Welcome` game packet arrives from `authoritative_host_id` within a minute after the server has answered, or the server does not answer within two (`JoinWait`: a free one sleeps while nobody plays, and takes about a minute to wake up), disconnect cleanly and say which of the two did not answer — never silently spawning the guest alone as an accidental host!
  - **Clean No-Host-Migration Disconnect:** Record `authoritative_host_id` on connect. If `peer_left == authoritative_host_id`, tear down the remote session cleanly and show *"Host closed the world."* -> return to Title. (Since Dec 25 to the Co-op screen, where one click leads back in, and with the reason: the friend's world, or one's own line.)
- **2-Channel Wire Protocol & `<= 8 KiB` Safe Fragmentation:**
  - Verified exact cap: `tools/signal_server.zig:105` & `src/net_core.zig:52` cap WebSocket relay frames at `16,384 B` (`~12,270 B` raw after base64). WebRTC cross-browser SCTP DataChannel safe floor is `16 KiB`.
  - **Fragmentation Layer (`net_protocol.zig`):** Any Channel 1 packet `> 8,000 B` (dense chunk or initial backcountry state dump) wraps cleanly in an 8-byte header `{ magic: 0xF7, flags, msg_id: u16, frag_idx: u16, frag_total: u16 }` (`max 32 fragments = 256 KiB` cap). Small packets (`<= 8,000 B`) travel in 1 zero-copy frame!
  - **Channel 0 (Unreliable/Unordered, 15 Hz — Coalesced Batching!):**
    - Guests -> Host: 1 tiny `44 B` packet/tick (`pos: [3]f64`, `yaw/pitch`, `crouch/sprint`, `held_item_id`, `match_lit: bool`).
    - Host -> Each Guest: **1 single coalesced snapshot packet per tick** (`<= 2.2 KiB`): up to 16 players' poses + up to 48 nearby `PhysicsBubblePool` dynamic bodies (firewood, food, stones, crates, boats) within `64 m` of that guest! Total host send rate for 15 guests = **`15` messages/tick** (`~32 KiB/s` per guest, `~480 KiB/s` total host upload!).
  - **Channel 1 (Reliable/Ordered — Paced Chunk Streaming + Authoritative Events):**
    - Per-guest chunk streaming queue capped at **2 chunks/tick/guest** (so 15 simultaneous joiners never flood the `1024`-message relay queue!).
    - Authoritative events: `Welcome` (seed, `world_time_ticks`, weather, host camp spawn, full trail flags / cairns / traps / dormant camp list), `BlockEdit`, `DropOrPickupWood`, `MatchIgnite { wood_id, local_pos }`, `FireDeltaSync` (2 Hz compact intensity/fuel sync for active fires so all 16 players see identical burning piles!), `PlaceOrRemoveFlag`, `StackCairn`, `PlaceOrCheckTrap`, `CookComplete`, `Chat`.
    - **Who decides:** the host. Its camp goes to each guest twice a second and is merged into the guest's own, never put in its place (B8.9).
  - **16 Articulated Co-op Hiker Avatars (`entities_fx.zig`):**
    - Deterministic trail-jacket color palette per peer ID (rust, forest green, ochre, slate blue, burgundy, etc.), backpack box, swinging legs/arms from velocity, held item/brass compass/lit match glow, and floating subtle nameplate within `24 m`.

---

### 4.9 Backward-Compatible Persistence (`backcountry.bin` + OPFS Worlds Catalog)

- **Zero Breaking Change to `.cubyzsave` v1 (`world_sim.zig:862`):**
  - Keep `CYZS` magic and `version = 1` intact! Store `backcountry.bin` inside `virtual_fs` right beside `r.X.Y.Z.region` files (also fix `world_sim.exportWorldArchive`'s `.native_dir` branch at line `948` so `backcountry.bin` and `block_entities.bin` are included identically on native and web!).
  - `backcountry.bin` format: magic `'O','F','T','B'`, `version: u32 = 1`, `crc32: u32`, `WorldBackcountryHeader` (weather state, day count, player vitals, last camp pos, inventory), followed by length-bounded arrays of `FirewoodRecord` (including active `FireElement`s so saved campfires resume crackling!), `CookingBody`, `TrailFlag`, `StoneCairn`, `TrapEntry`, `EcoCellState`, and `GatheredScatterMask`.
  - Old v1 `.cubyzsave` files lacking `backcountry.bin` load gracefully with clean defaults!
- **OPFS / Native Saved-World Catalog:**
  - On `initState`, scan `worlds/*.cubyzsave` via `z.storage` / native save dir so your past *Outfirst Trails* expeditions show up directly in the **Worlds** list with world name, seed, and days survived.

---

## 5. Anticipated Problems & Pre-Engineered Solutions (Risk Matrix)

Every failure mode below was uncovered directly from inspecting `zimr` and `examples/cubyz/` source code and solved *before* writing line 1:

| # | Anticipated Failure Mode | Root Cause Found in Codebase | Pre-Engineered Solution |
|---|---|---|---|
| **1** | **Thin twigs sink into ground/each other & jitter** | `src/zimrphysics.zig:182` has `penetration_slop = 0.02 m`; a `0.042 m` twig has half-extent `0.021 m` (~1× slop!). | Enforce physics collider half-extents `>= 0.046 m` (`> 2.25×` slop) with slender visual proportions, `friction = 0.85`, `restitution = 0.03`, `lin_damp = 0.35`, `ang_damp = 0.65`, `inertia_multiplier = 1.35`. |
| **2** | **Upper logs float in mid-air when lower branches burn out** | `zimrphysics.World.removeBody` (`src/zimrphysics.zig:9026`) removes the body without waking sleeping neighbors above it. | Always run an explicit expanded-AABB `wakeBody` pass over all nearby dynamic bodies (`+0.40 m` / `1.5 m` fire radius) immediately **before** removing a burned-out branch. |
| **3** | **Flames, flags, or players vanish in crowded 16-player camps; WASM stack overflow** | `entities_fx.zig:46,1551` caps `max_world_boxes = 2048` (silently dropping overflow!) AND stack-allocates `[2048]OrientedBoxInstance` (`128 KiB` on stack!). | Bump `max_world_boxes = 4096` (`256 KiB`), move staging buffer to **heap** in `WorldRenderer`, and enforce 3-tier priority emission + distance culling so sparks can never evict players/wood/flags/traps. |
| **4** | **WGSL / linter rejects fire-shadow & sun-shadow sampling** | `build.zig:226-227` (`sampler_in_branch`, `sampler_in_helper`) and `src/spv2wgsl.zig:9761` reject implicit-LOD `textureSample` inside branches or helper functions. | Compute all UVs in pure math helpers, then execute unrolled **6-tap `fire_occ`** and **4-tap `sun_shadow`** unconditionally at **top-level uniform scope** in `shaderMain` (same proven pattern as `src/shaders/pbr_fs.zig:232-240`). |
| **5** | **Vulkan validation errors on unprimed shadow map or occupancy atlas** | Sampling a newly created GPU image before its first render pass/write leaves it in `UNDEFINED` layout (`renderer.zig:2801` `bloom_primed` lesson). | Upload 128 KiB all-zero `fire_occ` texture during `WorldRenderer.init`, and run a `shadow_primed` clear pass on `sun_shadow` during `init`/resize even if shadows are toggled off. |
| **6** | **Sun/moon shadow swimming & severe shadow acne** | `rgba8` only has 256 depth steps; linear filtering blurs depths across silhouette edges (`examples/geno_dance/geno_dance.zig:331-344`). | Use `.rgba16_float` + `.depth24_plus` + **NEAREST** sampler, light-space XY texel snapping (`0.09375 m`), and slope-scaled bias. |
| **7** | **Floating-origin `256 m` rebase breaks attached flames, traps, or occupancy shadows** | `maybeRebaseOrigin` (`physics.zig:1537`) shifts all physics coordinates by chunk multiples. | `FireElement` stores **body-local** offsets (automatically rebase-invariant!); persistent flags/cairns/traps/dormant wood store world `i32`/`f64`; fire-shadow occupancy atlas origin re-derives cleanly in local space on rebase. Tested by automated rebase invariance unit test! |
| **8** | **Coarse LOD 2–4 chunks stall workers & exhaust face arena / cause cracks** | `ChunkNoiseLattice2D.max_dim = 8` (`terrain.zig:135`) falls back to slow per-column noise on coarse LODs; current arena is `1.125M` faces & `2048` slots without eviction. | Bump `max_dim = 16`, skip caves/ores/trees/`rough_map` on `voxel_size >= 4`, pack 4-bit greedy `quad_w/h` into `FaceData.word1[8..15]` (zero byte growth, hardware `.repeat` already on!), bump arena to `2.0M` faces & `4096` slots, add parent-child coverage mask + `1.35×` LRU eviction. |
| **9** | **16-player native relay drops reliable packets or truncates big chunks** | `src/net_core.zig:438` `queued_message_capacity = 256` silently drops overflow; `tools/signal_server.zig:105` `max_message_bytes = 16 KiB` (`~12.2 KiB` raw after base64). | Bump `queued_message_capacity = 1024`, add `.star` topology (`15` host links vs `120` mesh), fragment any Ch 1 packet `> 8 KiB` with 8-byte header, pace chunk sync to `2 chunks/tick/guest`, coalesce Ch 0 state into 1 batch/tick/guest, and heap-allocate `*z.net.Session` (`48 KiB` off WASM stack). |
| **10** | **Typo'd join code silently puts guest alone as accidental host** | `net_core` `WELCOME 1` makes the first peer in an empty room `host_id = 1`. | Distinguish `.host` vs `.guest` launch mode; `.guest` refuses empty rooms and waits a minute for the host's `Welcome` (`JoinWait`), then says *"Nobody hosts with this code"*. |
| **11** | **Traps 1 km away never catch anything while chunks are unloaded** | Naive per-loaded-chunk simulation stops updating traps once you hike out of LOD 0. | Store `TrapEntry` globally in `BackcountryState` with `next_eval_time_sec` and cached `habitat_score`; evaluate lazily from world clock timestamps regardless of chunk residency! |
| **12** | **Runaway physics CPU from 16 players building massive campfires** | Uncapped dynamic bodies across multiple camps degrade 60 FPS on WebGPU. | Hard cap `max_live_firewood = 96` within `96 m`, automatic stasis dehydration beyond `96 m` (`72 m` hysteresis), sleep settling damping, and global `FireElement` cap `192` with weakest-element recycling. |
| **13** | **Match soft-lock or unwinnable rainy night** | Running out of 30 matches or starting a night in pouring rain could trap a player in an unwinnable loop. | Add craftable **Bow Drill** fallback (slower friction ember on dry twig), natural rocky cliff overhang rain shelters + overhead shelter raycast so sheltered fires stay lit in heavy rain, and fair respawn keeping world & trail network intact. |
| **14** | **Web Audio stays silent on browser load or clicks on volume changes** | Browsers suspend `AudioContext` until first user gesture; step changes in loop gain click. | Lazy-start ambient loops on first pointer/key input and slew all loop gains exponentially (`tau = 0.125 s`). |
| **15** | **`.cubyzsave` breaks old saves or loses backcountry state on native export** | `world_sim.exportWorldArchive` (`world_sim.zig:948`) only packs `region_cache` on `.native_dir`. | Store `backcountry.bin` (own `OFTB` magic + CRC32 + bounded lengths) inside `virtual_fs` keeping `CYZS` v1 intact; update `.native_dir` export branch to include `backcountry.bin` & `block_entities.bin`. |

---

## 6. Resource & Performance Budgets (Target: 60 FPS WebGPU & Vulkan)

| Resource / Subsystem | Budget | Exact Breakdown |
|---|---|---|
| **GPU Terrain Face Arenas** | `18.0 MiB` | Opaque `2,000,000 × 8 B` (`16.0 MiB`) + Transparent `262,144 × 8 B` (`2.0 MiB`) |
| **GPU Chunk Slots & Indirect** | `0.45 MiB` | `4,096` slots (`chunk_aabb_min/max`, `chunk_ranges`, `indirect_cmds`, `chunk_descs`) |
| **GPU Dynamic Entities SSBO** | `0.26 MiB` | `4,096 × 64 B` (`world_boxes`) + `64 × 64 B` (`held_boxes`), heap-staged |
| **GPU Shadow Map + Occupancy** | `12.1 MiB` | `1024×1024 rgba16_float` (`8 MiB`) + `depth24_plus` (`4 MiB`) + `512×256 r8_unorm` (`128 KiB`) |
| **Procedural Audio Bank (RAM)** | `~1.8 MiB` | 5 stereo/mono `24 kHz` loops (`3–4 s` each) + 14 short one-shots |
| **CPU Frame Budget (`16.6 ms`)** | `< 4.2 ms` | Physics `< 1.5 ms`, Backcountry/Fire `< 0.2 ms`, Dirty Occupancy `< 0.15 ms`, Mesh/LOD `< 0.8 ms`, Audio `< 0.1 ms`, Net `< 0.4 ms`, UI `< 0.5 ms` |
| **Network Bandwidth (16p Host)** | `< 480 KiB/s` | Ch 0: `15 Hz × 15 guests × ~2.0 KiB` (`450 KiB/s` peak, ~`160 KiB/s` typical idle camp) + paced Ch 1 (`<= 2` chunks/tick/guest) |

---

## 7. Phased Milestone Roadmap & Verification Gates — B1–B5 SHIPPED

Implement strictly one milestone at a time, running `zbuild lint-fix` + `test-cubyz` + `test-cubyz-kernels` + `cubyz-headless` (0 Vulkan validation errors!) + web release build at the end of every milestone, and updating `src/notes/tutorials/cubyz-voxel-tutorial.html` as we go. The same gate applies to B6–B9 (§8).

| Milestone | State | Commit(s) | Date |
|---|---|---|---|
| B1 Wilderness & 5-LOD horizons | DONE | `1f87a41` | Dec 22 |
| B2 Physics fire, cooking, flags, compass, survival | DONE | `4d7fa14` (merge `c475c67`) | Dec 22 |
| B3 Firelight, fire shadows, sun shadow map, HDR | DONE | `222bb56` (merge `af10fa9`) | Dec 23 |
| B4 Trapping, depletion, weather, audio, saves | DONE | `8d4853b` (merge `cb227a6`) | Dec 23 |
| B5 16-player P2P by join code, tutorial | DONE | `e466848` (merge `50978ba`) | Dec 23 |

**Measured B5 gate (Dec 23):** gate run 312/312 steps with 40/40 tests, web release 463/463, linux release 296/296, `test-net-core` 15/15, `test-net-mesh` 12/12, `cubyz-headless` 0 validation errors.

The milestone specs below are kept as written (they are the record of what each gate asked for).

### Milestone B1 — 100% Untouched Natural Wilderness & 5-LOD Far Horizons — DONE
- **Files:** `voxel.zig`, `terrain.zig`, `meshing.zig`, `kernels.zig`, `cubyz_compute.zig`, `renderer.zig`, `shaders/chunk_opaque_vs.zig`, `cubyz.zig`.
- **Deliverables:**
  1. New natural blocks & 28-layer procedural atlas: spruce, white birch, scree gravel, river pebbles, wild berry bush.
  2. Natural alpine worldgen (D6 = a, zero pre-built structures): conical spruces, birch groves, shallow gravel mountain streams & waterfalls, cliff overhangs, scree slopes, natural fallen mossy logs.
  3. 8-byte greedy `FaceData` (`word1[8..15]` quad `W×H` + hardware `.repeat` tiling) + cross-chunk 1-voxel border light halo.
  4. Coarse-LOD fast path (`ChunkNoiseLattice2D.max_dim = 16`, skip caves/ores/`rough_map` for `voxel_size >= 4`).
  5. Concentric 5-LOD streaming (`voxel_size 1, 2, 4, 8, 16` out to `1.5–2.0 km`), `4096` slots, `2.0M` face arena, parent-child anti-Z-fighting coverage mask, `1.35×` LRU eviction, Render Distance slider wired.
- **Verification Gate:** Greedy meshing round-trip & face-reduction unit tests (`>= 3×` reduction on flat terrain), cross-chunk light seam test, 5-LOD eviction memory-stability test, `test-cubyz`, `test-cubyz-kernels`, `cubyz-headless` (`0` validation errors), web release build.

### Milestone B2 — Physics-Driven Freeform Fire, Exact-Point Match Ignition, Cooking, Trail Flags, Compass & Survival — DONE
- **Files:** `examples/cubyz/backcountry.zig` *(NEW)*, `items.zig`, `physics.zig`, `entities_fx.zig`, `game_ui.zig`, `renderer.zig` (icon slots), `cubyz.zig`.
- **Deliverables:**
  1. Physical twigs/branches/logs (`collider half-extent >= 0.046 m`), river stones, cooking food rigid bodies, natural forest-floor deadfall scatter (`GatheredScatterMask`), freeform drop (`RMB` + `R` orientation toggle) & pickup (`E`).
  2. Matches (30 starter) + emergency craftable Bow Drill; exact raycast-to-body-local match ignition (`FireElement` pool `cap = 192`); 5 Hz emergent axial creep, moisture drying, `2.2×` upward convective spread, rain/overhang shelter check, char/shrink, and **explicit wake-before-`removeBody` physical pile collapse** + `96 m`/`72 m` stasis dehydration.
  3. Radiant physical cooking of dropped/held rabbit & trout (`raw -> sizzling -> cooked -> charred`).
  4. 4-color wind-fluttering tree trail flags (`TrailFlagStore`), stacked stone cairns (`StoneCairnStore`), 3D handheld **Brass Compass** with spring-damped North needle.
  5. 20-minute day/night cycle (`15 min` day / `5 min` night on `world_time_ticks % 24000`), invisible **Hunger** + **2-minute Night Cold** meters with quiet text cues, line-of-sight fire warmth, death summary & fair respawn.
  6. Heap-staged `max_world_boxes = 4096` with 3-tier priority emission.
- **Verification Gate:** Unit tests for: thin-twig resting stability (`0` tunneling over `300` physics steps), exact local-point match ignition, upward convective spread onto an upper log, burnout collapse waking sleeping upper log, `256 m` floating-origin rebase invariance of live `FireElement`s, 120 s night cold timing & fire warming curve, `test-cubyz`, `cubyz-headless`.

### Milestone B3 — Real-Time 8-Light Firelight, Dancing Voxel Shadows, HDR Flames & Sun/Moon Shadow Map — DONE
- **Files:** `renderer.zig`, `shaders/chunk_opaque_fs_io.zig`, `shaders/chunk_opaque_fs.zig`, `shaders/chunk_transparent_dual_fs*.zig`, `shaders/chunk_transparent_alpha_fs*.zig`, `shaders/entity_box_vs.zig`, `shaders/entity_box_fs*.zig`, `shaders/sky_dome_fs.zig`, `shaders/hdr_composite_fs*.zig`, `shaders/sun_shadow_vs*.zig` *(NEW)*, `shaders/sun_shadow_fs*.zig` *(NEW)*, `build.zig`, `backcountry.zig`, `cubyz.zig`.
- **Deliverables:**
  1. 8-light clustered flickering firelight UBO across terrain, water reflections, and 3D entities.
  2. `64x64x32` voxel occupancy atlas (`512x256 r8_unorm`) with unrolled 6-tap uniform-control-flow dancing fire shadows (primed zero on init).
  3. `1024x1024 rgba16_float` texel-snapped directional sun/moon shadow map with unrolled 4-tap PCF (`shadow_primed` on init/resize, toggleable in Settings).
  4. HDR emissive flames, glowing charred log fissures, sparks, towering campfire smoke plumes (`half_pad[3] -> tint_emissive[3]`, unclamped `entity_box_fs`).
  5. Starlit Milky Way & moon disc sky + `hdr_composite_fs` icy cold frost rim & starvation vignette.
- **Verification Gate:** `zbuild lint-check` (0 `sampler_in_branch`/`sampler_in_helper` findings), `spv2wgsl` WGSL compilation for every shader, headless night-campfire GPU render test (`60` frames, `0` Vulkan validation errors), web release build check.

### Milestone B4 — Passive Trapping, Nomadic Ecological Depletion, Alpine Weather, Procedural Audio & Persistence — DONE
- **Files:** `examples/cubyz/wilderness_audio.zig` *(NEW)*, `backcountry.zig`, `world_sim.zig`, `entities_fx.zig`, `game_ui.zig`, `cubyz.zig`.
- **Deliverables:**
  1. Rabbit snares (woodland runs, 3D sprung sapling/rabbit) & submerged wicker fish traps (creeks, 3D woven basket/trout), lazy timestamp evaluation working even 2 km away in unloaded chunks.
  2. `64×64 m` `EcologicalDepletionMap` + `GatheredScatterMask` creating organic ~2-day nomadic camp migrations.
  3. Alpine `WeatherSystem` (bluebird, valley mist, mountain rain, high-altitude snow, wind vector driving smoke & flags).
  4. `wilderness_audio.zig`: 5 seamless procedural ambient loops + 14 one-shots, first-gesture Web Audio unlock, exponential click-free volume slewing.
  5. `backcountry.bin` (`OFTB` v1 + CRC32) packed cleanly inside `.cubyzsave` v1 on both OPFS & `.native_dir`, plus OPFS/native saved-worlds catalog populated on startup.
- **Verification Gate:** Lazy unloaded-chunk trap evaluation & depletion/recovery unit tests, `.cubyzsave` v1 backward-compat + `backcountry.bin` round-trip & corrupt-CRC rejection tests, procedural PCM non-NaN/seam-continuity test, `test-cubyz`, `cubyz-headless`.

### Milestone B5 — 16-Player Peer-to-Peer Hosting by Join Code (Native + WebGPU) & Living Tutorial — DONE
- **Files:** `src/net_core.zig`, `tools/signal_server.zig`, `tools/render_server.zig`, `examples/cubyz/net_protocol.zig`, `examples/cubyz/entities_fx.zig`, `examples/cubyz/game_ui.zig`, `examples/cubyz/cubyz.zig`, `src/notes/tutorials/cubyz-voxel-tutorial.html`, `src/web/readme.html`.
- **Deliverables:**
  1. Clean-room ZLIB upgrades: `max_peers = 16`, `room_cap = 16`, `queued_message_capacity = 1024`, optional `.star` topology in `src/net_core.zig` (with full mock-transport unit tests for 16 peers + no-host-migration disconnect!).
  2. `<= 8 KiB` Channel 1 fragmenter/reassembler, paced chunk streaming (`2/tick/guest`), coalesced 15 Hz Channel 0 player + `PhysicsBubblePool` snapshots, heap-allocated `*z.net.Session`.
  3. One-click **Host World** (join code `"witty-5"`, Copy Code button, live `N/16` badge) and **Join World** (paste code -> Join, ghost-room guard, clean *"Host closed the world."* teardown).
  4. 16 articulated co-op hiker avatars + full P2P sync of burning piles, exact-point ignitions, flags, cairns, traps, cooking, weather, and chat.
  5. Updated `src/notes/tutorials/cubyz-voxel-tutorial.html` (synced via `zbuild doc-folds`) documenting *Outfirst Trails*' architecture + link in `src/web/readme.html`, title updated to **Outfirst Trails (zimr)**.
- **Verification Gate:** 16-peer mock-transport `.star` stress test in `test-net-core` (all 15 guests connect, exchange fragmented `32 KiB` chunks & 15 Hz coalesced updates with 0 drops, host leaves -> all 15 guests see clean disconnect without migrating), `test-cubyz`, `test-cubyz-kernels`, `cubyz-headless` (0 Vulkan validation errors), `cubyz -Dplatform=web -Dmode=release`, `cubyz -Dplatform=linux -Dmode=release`, `cubyz-server`, `zbuild doc-folds` (0 drift), `zbuild lint-check`.

---

## 8. Backlog & Next Milestones (B6–B9 + Engine)

**First comes B10, the clearing** (Simon, Dec 23): it is what the game is about. B6 to B9 follow, in the order given below.

Everything known to be wrong or wanted, gathered from the Dec 23 headless audit (§10), the CrossCraft and Aether studies, and the older gaps of `cubyz_port_plan.md`. Ordered by priority: **correctness before smoothness before feel before variety**. Each item says what is wrong, where (file:line as of `56f91ff`), how to fix it, how the fix is checked, and where the idea came from. Line numbers drift; the function names are the anchors.

**Order and why:** B6 first — its defects are what a player sees in the first minute (walls at the ring edge, doubled LOD terrain, shadow rectangles). B7 next — hitching and judder are felt, not seen, and B7.2 also removes the remesh spikes B6.1 can add. B8/B9 are polish and can be interleaved once B6/B7 hold. The engine backlog touches `src/` (ZLIB) and waits for the leader's OK.

**Every B6–B9 gate:** `zbuild lint-check`, `test-cubyz`, `test-cubyz-kernels`, `cubyz-headless` (0 validation errors), `cubyz -Dplatform=web -Dmode=release`, `cubyz -Dplatform=linux -Dmode=release`, `zbuild doc-folds` (tutorial in sync), plus the item's own check below. Visual items are judged on before/after headless frames from the same script (`examples/cubyz/audit_look.script`, `audit_pop.script`, `audit_fly.script` — **B6.0 DONE**).

### Milestone B6 — Visual Correctness (P0)

- **B6.1 Unloaded neighbours are not air — DONE.**
  - *Problem:* walls of faces at every ring edge — blue water sheets and stone cliffs, seen through the sea as a gray band.
  - *Evidence:* `meshing.zig:527` `fillPaddedBlockTypes` leaves an unloaded neighbour's border slice at 0 (air), so every solid and water voxel on the chunk boundary emits a side face.
  - *Approach:* an unloaded neighbour **to the sides or below counts as opaque, above counts as air**, for both face culling and AO. Water beside an unloaded side neighbour therefore emits no sheet; tops still light from the sky. When the neighbour lands the existing border remesh fixes the seam (and B7.2 budgets it).
  - *Check:* unit test meshing one isolated chunk of flat stone under water — zero side faces on its four sides and bottom, top faces unchanged; headless frame from altitude over the sea shows no band.
  - *Source:* audit #1; CrossCraft `mesher.zig:127-153` (idea only).
- **B6.2 One LOD per place, and fine chunks leave — DONE.**
  - *Problem:* coarse and fine terrain overlap (steps, Z-fighting) during streaming; spawn's fine chunks stay loaded after flying kilometres away.
  - *Evidence:* `cubyz.zig:1596` `isCoarseChunkCoveredByFiner` hides a coarse chunk only when **all** its children are loaded; `updateCoarseLodVisibility` (`cubyz.zig:1643`) leaves the already-loaded children drawn meanwhile.
  - *Approach:* all-or-nothing swap per parent — while a coarse chunk is drawn, its loaded children are hidden; the swap happens in one frame when all 8 children are meshed (and back again when one is evicted). Measure first why spawn chunks survive (ring membership vs the `1.35×` LRU hysteresis), then evict fine chunks outside their ring.
  - *Check:* unit test over a synthetic set of loaded chunks — every world column is drawn by exactly one LOD; `fly` script frames show no doubled terrain; slot count returns to its steady value after flying away and back.
  - *Source:* audit #2.
- **B6.3 Shadow map without edges — part (1) DONE; part (2), far mountains, open.**
  - *Problem:* rectangles where the 96 m sun shadow map ends; far mountains cast nothing.
  - *Evidence:* only `voxel_size <= 2` chunks are drawn into it (`renderer.zig:3394`); `chunk_opaque_fs.zig:165-181` returns lit outside `0.495` of the map.
  - *Approach:* (1) radial fade of shadow strength to 0 over the last 15 % of the extent — cheap, removes the edge; (2) far field: a 2D top-height texture around the eye (from the coarse LODs' top voxels), marched toward the sun in a few unrolled taps beyond the map.
  - *Better for (2), from Bob3's light plan* (`cubyz_light_plan.md`, draft 3, step B, on its branch): the heights are walked once for each place of the land instead of for each pixel. Row by row away from the sun, a place takes whatever is higher one step nearer to the sun, its ground or its shadow, less the light's fall over that step. The pixel reads one number, how high the shadow reaches there, and a blend of the last two pictures lets the shadows creep. Bob3 would write the walk with its tests once Simon has said yes to that plan. What has to be right:
    - Each line of light keeps its own shadow from row to row. A blend of two places in every row smears the shadow: after 128 rows by up to 6 places.
    - Inside the near map a pixel follows the light up to the map's front plane and asks the heights there. So they count only what the map cannot see, and no crown darkens a patch of sun that the map draws rightly.
    - The light is held at the same lowest height as in `computeTexelSnappedLightVp`, or the two shadows do not meet.
    - The heights are those that are drawn: the coarser rings lie 1 to 31 blocks lower than their blocks (`drawnLowerBy`), and a flat meadow would lie in its own shade.
  - *Rivals, unless timing says otherwise:* the march for each pixel of (2), and two coarser shadow maps, 384 m and 1.5 km wide, to be drawn several times a second just when shadows are longest.
  - *Check:* headless low-sun frame shows no straight shadow edge; 0 `sampler_in_branch`/`sampler_in_helper`; WGSL compiles for every shader.
  - *Source:* audit #3; CrossCraft far-field idea.
- **B6.4 Distant grass and leaves sparkle — DONE.**
  - *Problem:* distant grass and leaves shimmer.
  - *Evidence:* the block pictures had one size, 16 texels a side, and the sampler took the nearest texel: far away, where one pixel covers many, another one at every step.
  - *Approach:* each picture gets its smaller copies, down to one texel (`texture_levels.zig`), and the ground is read by a blending sampler that spreads four samples along the slant of a face. That one would blur the squares up close, so the shaders move the place they read (`shaders/crisp_texels.zig`), and work out from the plane of the face how many texels a pixel spans: our shader translator knows no derivatives, and WebGPU has no slanted sampling with a "nearest" filter. The boxes (animals, people, tools) keep square texels up close with a second sampler. No picture has holes, so no coverage had to be kept.
  - *Check:* 24 frames in motion, compared with the same frames drawn four times as wide and high. What changes from frame to frame and should not, in steps of brightness: grass ten metres ahead 6.4 → 2.4, a far meadow 3.6 → 2.0, woods from 55 m up 11.9 → 5.1, of which the edges of the blocks alone make 1.0, 1.5 and 2.9. The detail stays within a third of the true picture's. Frame time on the Radeon: no difference found (3.3 ms before, 3.2 after, runs of one build 0.4 apart). Six tests, two of them on the shaders' part.
  - *Source:* audit #4; CrossCraft study.
- **B6.5 Chunks vanishing at screen edges (web).**
  - *Problem:* Simon's symptom 5; **not reproduced on Vulkan**.
  - *Evidence (suspect):* the web path reads the cull results one frame late (`cull_pipe.readLatest`, `renderer.zig:3568`), so a fast turn draws last frame's visible set.
  - *Approach:* capture it on the web first. If confirmed, widen the frustum planes on that path by one frame of rotation, or keep the previous visible set until the new one is read.
  - *Check:* web capture before/after while turning.
  - *Source:* audit #7.
- **B6.6 Fog ends before the loaded edge — DONE** — `fog_end` = loaded radius minus one outer-ring chunk, so the edge is never visible. *Check:* high-altitude headless frame. *Source:* CrossCraft (`fog_end = rd*16-16`).
- **B6.7 Camera keeps turning after the right-drag is released** — measure first: log yaw per frame in a headless script; suspect look smoothing. *Source:* audit #8.
- **B6.8 Cosmetic — DONE:** `physics.zig:871` `supporting_volume_normal = (0, 1, 0)` changed to `(0, 0, 1)` in this Z-up world.
- **B6.9 The game on a phone: no indirect draws on a Qualcomm GPU — DONE; why they fail is open.**
  - *Problem:* on Simon's Galaxy S23 FE (Adreno 7xx, Android 16, Chrome 159) the GPU was lost two seconds into the world.
  - *Evidence:* a page that starts the game fourteen times and adds one part of the frame at a time. Every part runs at 17 ms a frame at 1080x2096, but not the draw list made by the GPU: lost at full and at quarter resolution. With the kernel running and nothing drawn from its list, all is well.
  - *Approach:* `attachGpuCullPipe` leaves the list to the CPU on a Qualcomm GPU, the same kernel compiled for the CPU.
  - *Open:* whether the kernel's numbers are wrong there (then every kernel of zimr is concerned) or the driver fails. A second page reads the list back, checks it entry by entry, and draws from it in five ways.
- **B6.10 A swimmer sees the water — DONE.** The eye floated 6 cm above the surface, and the camera shows nothing nearer than 10 cm: the water was missing from the lower half of the view or from all of it. The water now carries the whole body when three quarters of it are under (`floating_fraction`), and the eye floats half a metre above. *Check:* a test in a pool four metres deep, before and after a dive.

- **B6.11 Dots between the faces, boiling seams on far cliffs — DONE; the dots on the water are open.**
  - *Problem:* once the grass was calm, single dark pixels flashed on it, at another place in every frame, and bands on far cliffs boiled.
  - *Evidence:* a corner of one merged face lies in the middle of its neighbour's edge, the GPU rounds it to 1/256 of a pixel, and a pixel in between shows the cave below. The bands: the skirt of a coarse face lay at the same depth as the face under it.
  - *Approach:* every face of the ground reaches 1/64 of a pixel beyond its edges (`shaders/closed_seams.zig`), but a side not beyond its upper edge: there the dark bank of a pond stood out of the water. The skirts are drawn 32 depth steps deeper.
  - *Check:* pixels that stand alone, a frame: 9.9 → 2.1 from 55 m up and 5.2 → 2.1 in the meadow, over 12 frames each; those left on land are the tips of real things. One test through the camera's projection.
  - *Open:* between two faces of water the same holes are left, one or two a frame beside a pond. An overlap would blend the water twice there. A way: let them overlap too, and let the shader keep a pixel only for the face whose blocks contain it, worked out from the pixel and the water's plane alone, so that every pixel has one owner.
- **B6.12 Speckled blocks on some GPUs, web only — DONE.**
  - *Problem:* in Simon's Chrome on Windows every face was speckled with a second picture: dirt in the grass, pebbles in the bushes, water on the bark, wood rings for leaves.
  - *Evidence:* always the picture whose number is one lower. The number reaches a pixel as a float worked out from the three corners, and some GPUs come to 6.9999995 for 7. Vulkan takes the nearest picture; `src/spv2wgsl.zig` wrote `i32(layer)` for the web, which cuts off. The Radeon used for the checks comes to exactly 7, so nobody here had seen it.
  - *Approach:* the translator writes `i32(round(layer))`, Vulkan's rule.
  - *Check:* the published page and the repaired one with the last digit of the number spoiled by hand for half of the pixels: the first shows Simon's picture, the second is clean. Then on Simon's RTX itself: the desktop game with the number cut off by hand is speckled there and clean on the Radeon, with the nearest picture it is clean on both. The translator's own test failed before. Of the 82 shaders of the other examples none changed.
- **B6.13 Dark ground on the borders between chunks — DONE.**
  - *Problem:* black fields in the snow, up to 32 blocks wide; wrong light on cliffs and undersides along the chunks' borders. Found by Bob3 with a reference solver.
  - *Evidence:* a face on a chunk's wall took its light from the open blocks beside it in its own chunk. On flat ground there are none, and the face went black as soon as the chunk above it was loaded. And in a neighbour the sun began at that neighbour's own top, whatever stood above it.
  - *Approach:* the mesher first works out the light just beyond the six walls (`ChunkLightGrid.beyond_walls`), from the neighbours, the four chunks above them, and where none is loaded from the terrain's own height. That light then spreads into the chunk.
  - *Check:* faces off by 4 or more of 15 steps against a solver without borders, in the order in which the game loads: 2,976 of 132,843 → 65 at the start, 860 of 115,671 → 10 on the snow field. One solve takes 0.16 ms (0.30 before). Three tests, eight faults put in by hand, all caught.
- **B6.14 The campfire: shadows that find the trunks, and no stop at the first fire — DONE.**
  - *Problem:* no tree and no rock cast the fire's shadow. And the desktop game stopped at the first fire anyone lit west of x = 31, which is where everyone starts; the web build does not check for overflow and went on.
  - *Evidence:* the box of blocks around the fire stayed empty: it asked for the chunks by their number, and the world knows them by the place of their first block. Filled, six samples up to two metres apart would still have stepped over trunks. The stop: the box's corner began as a sentinel, the largest whole number, from which the first fire's place was subtracted.
  - *Approach:* a pixel walks to the fire from block to block (`shaders/fire_shadow.zig`) and adds up the metres of solid block, leaves counting three eighths. The box is 32 blocks a side around the fire, painted by `fire_occupancy.zig` in 0.07 ms when the fire or the ground changes. Without a fire, and beyond its reach, nothing is read.
  - *Check:* five tests, one of them the walk against 8,000 small steps on 600 ways; a fire by night at the start and in the woods, headless and in the browser, 0 validation errors. Frame time by the fire on the Radeon: no difference found (3.7 ms before, 3.6 after, runs 0.5 apart).
  - *Open:* the water, the animals and the things in the hand take the fire's light without its shadows, and only the nearest fire casts any.
- **B6.15 Cubes of a third of a metre — WRITTEN, not committed.**
  - *Problem:* the cubes were a metre wide, more than half as high as the hiker: a hill was four steps, a trunk one cube.
  - *Approach:* the world of blocks is three times finer, and everything outside it stays in metres: places, speeds, reach, fires, bodies. `voxel.zig` holds the one factor (`blocks_per_m`), and the shaders have it in `shaders/block_size.zig`. A tree is a rule in metres (`flora.zig`) that tells for any voxel, at any level of detail, whether it is wood, leaves or air, so a tree across four chunks is whole and a far tree is the same tree in coarser cubes. The land of a column is worked out in one job (`column_kernel.zig`), the chunks a view needs come from `streaming.zig`, and what lies or lives on land that has gone away waits for it (`land.zig`).
  - *Six levels:* full detail to 32–53 m around the hiker, then cubes of 2/3, 4/3, 8/3, 16/3 and 32/3 m. The view reaches 486 m at render distance 4, 973 m at 8 and 1.9 km at 16, as before.
  - *Steps:* a rise of one cube is walked, not jumped (`player_step_height` 0.45 m), and `EyeSpring` spreads it over the next moments. Walking up stairs of 45° goes at 4.9 m/s, on the flat at 5.4.
  - *Found and repaired on the way:* what one had built was lost when its chunk streamed in again; stones, crates and food fell for ever once their land was gone; loading a world doubled its sticks; a berry bush could not be aimed at and a torch not taken back; placing never used up the block; a loose drop in the line of sight caught the next blow.
  - *Check:* 134 tests; headless on the Radeon, 0 validation errors; the page in the browser with thumbs. Frame time on the Radeon, a metre → a third of a metre, before the thick woods: by day 3.31 → 3.79 ms, at night 3.33 → 3.62, at the fire 3.83 → 3.54.
  - *Open:* what is built or dug shows only at full detail, up to 32–53 m. Not measured yet: memory and streaming on a long walk, and the frame time in the thick woods.

### Milestone B10 — The Clearing (P0: what the game is about)

Simon, Dec 23: *"thick trees and bushes in which we carve trails"* and *"clearing a small area of thick forest to make a fire"*. The day's arc: stand in growth one cannot walk through, cut a way in, find or make a place, clear it, gather what was cut, light a fire on bare ground before dark. Each item must make one of these steps better.

- **B10.1 Woods one has to cut through — SHIPPED `544cc2bb`, and replaced on Dec 24 by B11.3** (Simon: *"it should be possible to walk in the forest easily"*).
  - Woods cover most of the green and the cold land. Around the start of the usual world stand 414 trees on 64 m × 64 m, and between them 147 **thickets** (1.2–2.3 m high) and 359 **young spruces** (1.4–3.4 m), leaves down to the ground: nobody gets through without cutting. Beach, meadow, scree and streams stay open.
  - A new trail starts in the thick of it, on two metres by two of bare ground, without a branch lower than two metres (`trailhead.zig`), and the first look goes past the trunks.
  - Beyond the cubes of 8/3 m, 256 to 427 m out, single trees give way to one uneven roof of crowns that reaches the horizon (`TerrainGenerator.coverGround`).
  - *Check:* 24 seeds: the start is dry, has room for a body and is grown in for at least 22; plants are whole across the borders between chunks.
- **B10.2 The machete — SHIPPED `544cc2bb`.** First in the hotbar. Held down, it takes a ball of growth 1.7 m wide with every swing, one every 0.6 s (D14; almost three a second until Dec 25), and stops at wood and ground. A good swath through leaves drops a twig, a berry bush its berries. *Check:* tests on the ball, on what it spares and on the pace; headless: a place for a fire is clear after about 50 swings.
- **B10.3 The eye gets used to the shade — SHIPPED `544cc2bb`.** Under a closed roof at noon the picture gets up to 1.9 times brighter, so the woods can be read and a clearing dazzles (`eye_adaptation.zig`). Nothing changes in the open or at night.
- **B10.4 Smoke one sees through — SHIPPED `544cc2bb`.** The smoke was a stack of solid cubes that hid the fire and the trees behind it. Now it is many small ones that hide a third at most, leave the flames in sight, and thin out as they spread. Steam and breath go the same way.
- **B10.5 Felling a tree — SHIPPED `544cc2bb`** (`felling.zig`).
  - *Problem:* a trunk that is cut through stayed in the air.
  - *Approach:* the generator knows which tree grew in a square metre and what it has in every place, so nothing is searched: when a trunk loses a cube, the wood in its 3×3 columns that touches the ground or something built is held, and what hangs together with it (`ServerWorld.looseTreeAt`). If wood is left above that, one edit (`Edit.fell`) takes the tree out of every player's world, but for the leaves that a standing tree beside it has in the same place. It then falls as a picture of the same cubes, turning around the edge of the stump like a rod that tips over, away from the player or up to 55° beside, where the other trunks leave room, until the trunk meets the ground. There it opens the growth under it and breaks up: a log for every 1.4 m of trunk, up to six, and up to six branches and twigs, damp ones.
  - *Not a rigid body:* in thick woods it would hang in the next crown.
  - *Check:* a tree with one cube of its trunk left stands, with none it falls; a slanting cut counts; nothing of the stump, of the trees beside it or of what a player built goes with it; a server that has none of the land loaded takes the same blocks; the fall takes as long at 15 as at 144 frames a second; the wood goes with the size of the tree.
  - *Left:* the shadow of a tree that falls, and somebody who stands under it.
- **B10.6 A fire that needs its clearing.**
  - *Problem:* one can light a fire in the middle of a bush, so nothing asks for bare ground.
  - *Approach:* leaves within reach of a strong fire first steam, then brown, then catch, and pass it on. What burns turns to nothing and leaves the trunks black. Rain, streams and bare ground stop it. A ring cleared 1.5–2 m around the fire is safe.
  - *Check:* a small fire on cleared ground never spreads; the same fire in a thicket does; the spread ends at a stream; the cost stays under a fixed number of burning cubes.
  - *Open decision:* how far it may go (§11).
- **B10.7 Kindling from what was cut.** Dead twigs low on a spruce's trunk are dry, cut leaves are green: they smoke, steam and burn badly until they have lain by the fire. The moisture that wood already has decides.
- **B10.8 A trail that stays.** What is cut stays cut, near and far: the first two coarser levels take it over, so that a clearing and the way to it show from the next hill. Ground one walks often turns from grass to trodden earth.
- **B10.9 The swing.** The arm draws the blade across the view, leaves fly along the cut, and the sound follows what was hit.
- **B10.10 A standing check.** The headless scene that clears a place, lights a fire and waits for the night becomes a script in the tree, run with every gate: the game once stopped at the first fire, and no check had ever lit one.
- **B10.11 What moves lies in the light of the land — SHIPPED `544cc2bb`** (`shaders/shadow_map.zig`, `entity_box_fs.zig`).
  - *Problem:* in the dark woods the machete's blade was white and a stick on the ground glowed orange: boxes knew neither shade nor shadow, and a falling tree would have shone the same way.
  - *Approach:* boxes read the land's shadow map and get the land's shares of sky, sun and moon. The light of the sky under a roof comes from the eye's own looks (0.63 measured on the ground of three woods, 0.97 and more as soon as a sixth of the sky is open). For the hand one look goes to the sun.
  - *Left:* one light of the sky for all boxes, that of the player's place; boxes cast no shadow.
- **B10.12 The woods on a phone (P0) — FOUND: 75 ms a frame are 17** (the shaders' lamps, `land_draws.zig`).
  - *Problem:* Simon, Dec 23, 22:08: *"On phone fps is very bad"*. Each part of the old game had run alone at 17 ms a frame there; the woods put 1.27 million faces around the player.
  - *Approach so far:* of each chunk only the directions that can be seen are drawn, the nearest chunks first; the shadow map is drawn again only when the eye has gone 1.5 m, the sun has turned by a fifth of a degree or the land has changed, not again within six frames unless the origin moves or the moon takes over, and only from the faces the light shines on; a touch screen draws the land with about 1.1 million pixels, half of what the phone has. The desktop's pictures are the same: at dusk and at night to the pixel, by day but for 92 to 1245 of 921,600 pixels at the edges of shadows. The phone's own draw list was looked at in the browser, not yet compared pixel by pixel.
  - *Measured:* 4.38 to 3.36 ms a frame in the woods on the Radeon at 1280x720 (median of three runs, the program of 21:14 against that of 22:19). A desktop gets only the shadow map's part of this, for its draw lists are made whole on the GPU. Not measured: how many faces the page of 21:19 drew a frame. Nothing measured on the phone yet: the line at the top left (fps, ms, cpu, size, faces) tells whether its processor or its GPU is the limit, and goes again when the woods run well.
  - *Repaired (`c864cde3`): under a low sun the shadows jumped* (found by Bob3). Seen in 30 pictures of an evening, three frames apart: before, the shadows stood still for 22 of them and then moved 2,172 to 2,879 pixels at once; now they move 570 to 720 every third picture. By day the light turns a fifth of a degree in about a second. Then the shadow of a 10 m tree moves by 7 cm with the sun at 45 degrees, but by half a metre at 15. So the rule must count how far the tip goes, which is the turn divided by the square of the light's height `z`: draw again at 0.007 m for each metre of what casts, with `z` no lower than the 0.16 at which `computeTexelSnappedLightVp` holds the light. Below about 13 degrees that means every sixth frame, as when walking. *Check:* along the sun's own way, at 60 frames a second, the tip of a 10 m shadow never jumps farther than 20 cm between sunrise and sunset, and by day fewer than one frame in 40 draws the map. *Still open:* six frames last longer on a slow device. At 20 frames a second the last minutes before sunset would jump by about half a metre; what the map costs there decides whether it may be drawn more often.
  - *SHIPPED `b85e0667`: the game measures the device* (`frame_costs.zig`). MENU, Settings, "Measure This Device": for half a minute the game draws one view, and every few seconds something else about it changes: a quarter of the pixels, the hidden faces too, each draw cut into four, the shadow map in every frame, no shadows, no bloom, no land. The table can be copied: what a frame then takes, the GPU's own time and the processor's, faces, calls. So one visit to the phone tells what a pixel, a face, a call and the shadow map cost, instead of one visit for each question. The GPU's time was there all along (`wgpu.gpuMs`, from the browser's timestamps, and 0 where the browser has none); the line at the top left gets it too, in place of the picture's size. Where it is 0, a frame shorter than the screen's own beat shows no difference.
  - *FOUND (Dec 24, his phone's two tables): it was how the shaders read the lamps.* Four picture shaders went through the eight lamps in a loop that picked each out of the settings by a number that changes. The first table (17:27, 1466x702 pixels) said that 45 to 49 of the GPU's 64 ms were the land's pixels, and that faces, calls, shadows and bloom hardly count. The second (18:20, 756x1439, at night in the woods, one shader against the other in the same view): **75.2 ms a frame with the lamps as before, 17.1 with each picked by a number known when the shader is built** (`inline for`); the GPU's own time 67.7 and 10.2.
    - The rest of the shading is within the noise now: no shadow reads, no pictures, one plain color, a quarter of the pixels, all 16.6 to 16.9 ms, which is the screen's own beat. All the pixels of the phone instead of half: 18.0 ms, the GPU 12.8.
    - *Not known:* why. Whoever wrote the shaders' glue hands each one a copy of the whole settings, and the guess is that such a number makes the phone's compiler keep that copy in memory for every pixel. But the land's shader of Dec 23 had the same loop and ran within 17 ms at all the pixels. So a rule for all shaders (E13), and no theory.
    - *What remains of the 17 ms:* 8.3 on the processor, 5.2 of them the menus (each panel's nine parts are nine draws; one in `src/ui.zig`, after the night), and the screen, which is closed and opened again around each picture drawn beside it.
  - *Then the processor:* a frame's 4 ms on the laptop are not split yet. `z.profiler` has zones for that. And every web build is made for size (ReleaseSmall, `build.zig`): what one made for speed would gain is measured before it is proposed to the leader.
  - *Planned: the light out of the rectangles* (Bob3's light plan, draft 3, step A). A rectangle ends wherever the counted light goes down a step or a corner is shaded. Instead, each face of a cube gets a word of 4 bytes behind the chunk's rectangles, and the 24 bits of light and shade in a rectangle become the way to its first word. The pixel reads the word of its cube and blends the four corners. The look stays, and a rectangle grows over all faces with the same picture.
    - The whole count fits: four colors of 6 bits and four corners of 2. So the light falls in steps three times finer.
    - The words lie in the order of the picture as it is drawn, which is mirrored differently from side to side and turned on logs that lie.
    - Water shares the vertex shader, so its two pixel shaders read words too. Words are no faces: `directionEnds`, the spans and the draws must not count them. The arena of 2,000,000 faces and a worker's 1 MiB may have to grow.
    - *First* Bob3 counts for each ring how many rectangles it saves, leaves apart from the rest. *Then* it is built, if the phone's line says that the rectangles are the brake: as slow at half the resolution, with the processor idle.
  - *Next, by what the line says:* GPU: four corners a face instead of six (an index buffer), full detail nearer to the player, the screen's pass left closed between the offscreen ones (engine). Processor: a profile of `updateFrame` first.

### Milestone B11 — The Valley (P0, Dec 24: the plan of the day) — SHIPPED `9a80052d`

Simon's words are in §1. A day's work, in this order; each item has its own check, and the pictures decide.

- **B11.1 A body that fits the woods.**
  - *Problem:* the body was 0.60 m wide and 1.76 m high: wider than one cube, higher than five.
  - *Approach:* a capsule 0.28 m wide and 1.62 m high, the eye 1.50 m over the feet. The nearest thing drawn moves from 10 to 5 cm, or the corners of a wide picture would look into a wall one leans against.
  - *Check:* it walks through a gap one cube wide and five high, and not through one of four; steps of one cube, crouching, wading, seats and placing cubes where one stands still work.
  - *Built:* and what the slim body brought to light. (1) It could not enter that gap: in the engine a cube beside the lintel gave a contact out of the wall from an edge that lies inside the solid (`isSeenPastNeighbor`, `src/zimrphysics.zig`). (2) Every seam between two cubes of ground slowed a runner by up to 8 % for a tick and lifted the body by up to 2.8 cm, in every version so far, for ground that can be carved never counted as whole cubes (`isFullSolidCubeBlock`). (3) The eye's spring takes a step over 0.02 s and grows stiffer with the distance, so that a steep hill neither jerks nor leaves the eye behind. (4) Whoever was caught in the ground, by a `/tp` or a cube set down where a stone lay, fell through the world; now they come out by the shorter way, and what lies on a cube that is dug away wakes and falls. (5) Nobody could leave water whose bank stood a cube over it: whoever heads for a bank of up to two cubes now climbs out over it (`riseToBank`).
- **B11.2 Slim trunks, more kinds of trees.**
  - *Problem:* trunks were three cubes wide, a metre, on trees of 4.5 to 11 m.
  - *Approach:* one cube, or two by two for the tallest. Crowns begin 2.6 to 3.4 m up; about one tree in ten has low branches. Seven kinds instead of three: spruce, **pine** (a long bare reddish trunk, a flat crown), birch, oak, **maple** (red and orange, in small groups), **willow** (by the water, its branches hang), and **dead trees**, whose wood is dry. Old groves of tall trees that stand far apart, and young ones that stand close.
  - *Check:* every tree hangs together in cubes and is the same tree in coarser ones; felling still works for each kind; at least nine trees in ten leave five cubes free under their crown.
  - *Built:* 611 of the 646 trees in four pieces of land 64 m wide leave that room. A thin tree falls once one cube of its trunk is cut and a thick one after four (D14 says how long each takes).
- **B11.3 Woods one walks in.**
  - *Approach:* trees about four metres apart (they stood 3.2 m apart). Thickets and young trees grow in clumps on a seventh of the ground, with ways between them.
  - *Check:* a flood fill with a body of one by five cubes, on the blocks as they are made: from the start more than 90 % of the dry ground within 64 m can be reached without cutting anything. The faces around the start are counted before and after, for the phone.
  - *Built:* in every piece of woods 64 m wide that was looked at, 76 to 85 % of the dry ground is free. 94 to 100 % of that is reached from the middle, and 82 % where a stream cuts the land in two. The test asks for more than 70 % and 95 % in four of them. Around the start lie 896,744 faces, 1,266,890 before.
- **B11.4 Land with places in it** (`landmarks.zig`, `terrain.zig`).
  - *Problem:* the noises make hills and a sea, but no lake and no mountain that stands out; and where two kinds of country met, their heights jumped by up to 39 m.
  - *Approach:* the countries' heights pass into each other. The world is a grid of cells a kilometre wide; most of them hold one landmark: a lake of 90 to 120 m with a winding shore, a mountain 90 to 125 m over it on the far side, a clearing on the near shore. Some have only one of these, some none. The land bends to the water, so no lake leaks; streams run into it. Snow lies above a line that the climate sets, and trees end below it.
  - *Check:* a chunk's columns are the single columns bit for bit; a lake has one height at every level of detail; no ground beside it is lower than its water; no step of more than a few cubes at the borders between countries.
  - *Built:* the shore begins level with the water, so one wades out by steps of one cube nearly everywhere, and a stream takes the level of the lake it meets. Both have a test, on the lakes of two worlds.
- **B11.5 The start.** The nearest landmark in green country that has all of it. One stands in the clearing, some 15 m from the water, the woods behind, and the first look goes over the lake to the mountain. The dug spring of Dec 23 is not needed any more and goes; a fallen log to sit on stays. *Check:* 24 seeds: dry, free ground under open sky, water within 40 m, woods within 25 m, the peak over the horizon in the first look.
- **B11.6 The ground is not only grass.** Boulders with moss, ferns, flowers in the meadow, reeds at the water, and the green of grass and leaves changes from place to place (B9.3). Ferns, flowers and reeds do not stop a body. *Check:* pictures; the faces it costs.
- **B11.7 What it costs, and a page to play.** Frame time in the woods before and after, faces on a screen like the phone's, the web page looked at, then page 13 for Simon.
  - *Measured* on the Radeon at 1280x720, milliseconds a frame over a whole turn, median of three: 3.87 at the old start; now 3.41 at the start, 3.51 among pines and 3.61 in the thickest woods found. On a page of 411x798 points 82 to 112 thousand faces are drawn a frame, 142 to 146 before.
- **Left for later:** crouching that really lowers the body, so that one gets under low branches (today it lowers only the eye); a coarser level that shows what was cut (B10.8); fire that needs its clearing (B10.6, waits for a decision in §11); fish and animals at the lake; a boat to cross it.

### Milestone B7 — Smoothness (P1)

- **B7.1 Render interpolation.**
  - *Problem:* judder whenever the frame rate is not a multiple of 60 Hz.
  - *Evidence:* the camera reads the fixed-step physics state directly (`cubyz.zig:3541-3555`).
  - *Approach:* keep the previous and current player pose and draw `lerp(prev, cur, phys_accum_sec / phys_step_sec)`. A floating-origin rebase shifts both poses; teleport and respawn snap. Player and camera first, then bubble bodies and remote avatars.
  - *Check:* unit tests of the blend factor and rebase invariance; a headless script with uneven frame times gives monotonic camera positions.
  - *Source:* audit #5.
- **B7.2 Budgeted remesh queue.**
  - *Problem:* hitches when chunks land.
  - *Evidence:* each landing chunk remeshes up to 6 neighbours synchronously with no time budget (`cubyz.zig:1795-1807`).
  - *Approach:* a deduplicating queue — player edits first, then nearest to the eye — drained under a ~2 ms/frame budget; workers later where the platform has threads.
  - *With it:* a block dug or placed remeshes a neighbour only within 4 blocks of its wall, so a shaft dug into a cave, or a new roof, leaves the chunk below with its old light. The queue can afford to ask for every chunk the light reaches.
  - *Check:* unit tests of ordering and dedup; frame-time p99 over the `fly` script drops.
  - *Source:* audit #6; CrossCraft.
- **B7.3 Per-direction face ranges.** Faces are already emitted direction-major (`meshing.zig:1509`); store 6 `(offset, count)` per chunk and let the indirect builder skip directions facing away from the eye. *Check:* `drawn_faces` drops by roughly a third in headless, frames pixel-identical. *Source:* CrossCraft.
- **B7.4 Material LOD and fade-in.** Leaves meshed opaque at `voxel_size >= 4` or when fully buried; a short dithered fade-in on chunk arrival and on the B6.2 swap. *Check:* headless frames, face counts. *Source:* CrossCraft.

### Milestone B8 — Game Feel (P2)

- **B8.1 Hand animation:** sqrt-eased multi-axis dig curve (period `0.35 s`) and dip-and-swap on hotbar change. From ClassiCube (BSD-3, credited in the code comment) — never from CrossCraft's code.
- **B8.2 Camera bob:** with roll and a fall tilt, footsteps triggered on bob-phase crossings (`wilderness_audio.zig` one-shots), hand counter-sway; a Settings toggle for motion-sensitive players.
- **B8.3 Rain and snow as column streaks:** cut off at the surface height (reusing B6.3's top-height texture), splashes where they land; driven by the B4 `WeatherSystem`.
- **B8.4 Particles:** per-axis collision, break debris with sub-tile UVs from the atlas, per-material gravity.
- **B8.5 Gamepad:** zimr reads gamepads (`z.isGamepadButtonDown`, `z.getGamepadAxisMovement`); the game does not look at them yet. All of it lives in `examples/cubyz/`.
- **B8.6 Thumb controls — DONE.** `touch_controls.zig`: the left thumb walks (past the ring: runs), the right one looks, round buttons for the rest, a slot is taken in hand by a tap and turned by a second one. The panels, the chat, the prompt and the toasts fit a phone held either way, and the settings have the resolution and the frame's numbers. The layout is plain data, tested on seven screens held both ways: nothing a thumb needs lies over anything else.
- **B8.7 A saved world comes back (P0, found Dec 24) — BUILT.**
  - *What was wrong:* "Play" made a world anew from its seed and never read what "Save World" had put into the browser, so a camp was lost with the page. A save held the land, the fires, the wood, flags, cairns and traps, but not the player, the pack, the signs, nor whether the world is a creative one. A world found in the browser got a wrong seed; two worlds of one name wrote over each other; "Delete" left the file; a browser that failed to save said nothing; a desktop said "Saved" and kept nothing; a file with one wrong bit opened, with a hole in its land.
  - *What it is now:* the player is in the save (`saved_player.zig`: place, look, mode, slot in hand, pack, signs), and a checksum of all of it is at its end. "Play" reads the save first, and "Continue" on the title offers the world that was saved last. A desktop keeps its worlds too. What cannot be read stays as it is, with a message that says why. An older game's world stays too, and a new one begins beside it.
  - *The game saves by itself:* after 15 seconds, then every minute of play, and on the way to the title. Two windows with one world would destroy each other's work, so `save_queue.zig` looks first: what somebody else has saved under that name stays, and the world of this window goes on as "Emerald Valley 2".
  - *Measured* on a much played world (300 chunks changed, 217 KB): 45 ms for the first save, 5 ms for each later one; in the small build that browsers get, 116 and 14 ms.
  - *Not yet:* what lies about loose (B8.8); what a guest has done in a friend's world; the last minute, when a phone closes a page in the background (E9).
- **B8.8 What lies about comes back too (P1).**
  - *Problem:* blocks that were dug and not picked up, stones, crates and food on the ground are in no save. They lie among the bodies of the physics (`DynamicBodyEntry`). The server's `ItemDropPool` (`items.zig`), meant for them, was never filled by anything: use it or take it out.
  - *Approach:* one more file in the save: for each what it is, where it lies and how it is turned, in the order of their distance from the player, a few hundred at most. They are put down when their land is there, as the wood is (`syncFirewoodStasis`).
  - *Check:* dig three blocks and leave them, move a stone, save, open: all four lie where they were, and none falls through the ground.
- **B8.9 A guest keeps its own state, and the host decides what is in the world (P1, Dec 24) — BUILT, and played with two programs on Dec 25.**
  - *What was wrong,* seen in a test on that day's game with the host's real message, twice a second for half a minute: the guest had 509 loose bodies for 12 pieces of wood, and none of the 12 had one. Its hunger was the host's from the first message on, and the bow drill never got past the first half second of its three. What a guest took was told to nobody, so it was in the pack and lay on the ground again. What a guest did came back to it too: a log laid down was there twice, a line of chat stood there twice.
  - *What it is now:* the host decides what is in the world, and `followHost` merges its camp into the guest's. What is in both keeps its body, what is new gets one, what is gone loses it; hunger, cold, hands, compass and smoke are left alone. What a guest does counts at once in its own game and is told with a running number. Each camp message says up to which number the host had heard (`P2pCampSync.heard`), and an older one is passed over: nothing that one has just done is undone.
  - *Numbers:* who makes a thing numbers it, the host from 1 on, each guest from a first number of its own. A strewn twig is known by its site.
  - *Told now too* (`Taken`, `takeOut`): wood, food and flags that were taken, a trap that was emptied; food laid down; a match that only warmed the wood. The host passes on what one guest tells to all but that guest. A fire that any player sits by goes on burning, and a trap near any of them waits.
  - *Far from the host* there is no land in the host's game, and what a guest drops hangs in the air there. So the host's place for a thing counts only if it lies still there.
  - *Known and left:* two who take the same log in the same moment both have it; river stones are each game's own; a push that a guest gives a log is undone within half a second; the poses in `P2pHostSnapshot` do nothing but touch the records. If each device comes to compute what is near its own player, that takes the place of these.
  - *Checked:* nine tests with two games in one world, which find all of 29 planted faults, the old way among them. And two real programs over the discovery server, half a minute each: before, the guest never saw the twigs that the host had laid down; now they lie at the same place in both games. The guest takes one, and it is gone at the host too and stays gone; the guest's match lights the pile, and it burns in both. (These two builds had a network only for the test: E14.)
- **B8.10 Friends can play together over the web (P1, Dec 25) — BUILT, and played with two programs and with two browsers.** Simon: *"I would like to find the simplest free way to run the discovery server on the cloud. For a test with few people. And put the game on netlify."*
  - *What was missing:* on a published page co-op could not work at all. The game took the place it came from for the discovery server, and GitHub Pages and Netlify hand out files and nothing else.
  - *Now* every game asks one public server (`net_protocol.public_signal_server`), a free service on Render; the box in the Co-op screen takes any other. What runs where, and how it is renewed: `deploy-render.md`.
  - *A server that sleeps:* a free one falls asleep after a quarter of an hour without a word, and takes about a minute to wake up. `JoinWait` waits two minutes for it, and the screen says so; before, a guest gave up after 2.5 s. A host goes on asking, and its code is shown once the server has it.
  - *A friend who looks elsewhere:* whoever has just sent the code with a messenger is looking at the messenger, and a browser gives a page that nobody sees no time. A guest who came in just then read after a minute that nobody hosts with this code, and was out. Now the guest goes on waiting, reads after 20 seconds "Waiting for your friend to look at the game", and is in half a second after the friend does.
  - *And the host's game goes on in a hidden tab* (`z.runWhileHidden`), or the world would stand still for everybody in it: a small worker's timer gives it twenty frames a second, in which it draws nothing. The friend is in after 3.5 seconds. A host who is still alone there grows neither hungry nor cold. Measured in Chrome 159, a tab hidden for eight minutes: the worker keeps its twenty beats a second, never more than 93 ms apart, while the page's own timer comes down to one a minute.
  - *Staying in touch:* friends with a direct connection have nothing to tell the server, and it would fall asleep under them. Each game says a word every 20 seconds (`Session.sayHere` in `src/net_core.zig`), and the server answers.
  - *Found on the way:* a client that asked twice for a room left a pointer to freed memory in the server, so any stranger could bring it down. And one phone that fell asleep in a game that goes through the server stopped it for everybody, in every room: it wrote to all its sockets under one lock, and a write to a sleeper waits. Now what is said to a friend waits in that friend's own line (`websocket.Line` in `src/net_core.zig`), and nobody waits with it. A guest came in inside the host, each with the other's head around the eyes; now a step and a half away, each further guest an eighth of the way round (`entities_fx.placeBesideHost`). Every letter typed into a page's text box left five handles behind, and after sixty letters in half a minute the page wrote its alarm over the game (`src/bridge.zig`). `T` opened the chat, but the line had to be clicked before one could write; now one writes at once. And a chat left by Escape had kept the keyboard: no key reached the game any more. While the host had the menu open the world stood still for everybody, and a guest's fire did not grow; now a menu stops the world only for whoever is alone in it (`MenuScreen.worldGoesOn`). And the desktop program's menu had not let go of the mouse. A page whose first frame took over 3 s, as a first visit may, lost its workers for good (`checkPoolStarted` in `src/bridge.zig`). And whatever vanished while it had the keyboard or the mouse kept it, in every program that uses the UI (`letGoOfVanishedItem` in `src/ui.zig`). A friend whose browser has no WebGPU saw a black page with one tiny line, or a red page error; now the page says what is missing and what helps (`tellVisitor` in `src/bridge.zig`). And F1, F3 and F7 opened the browser's help, its search bar and a question about a text cursor over the game; now they belong to the app (`isWantedByBrowser` in `src/dom_input.zig`).
  - *Checked:* tests of the waiting, of the guests' places (eight planted faults, all found) and of the session against a server that the test plays; both servers with clients played by hand, the old one beside the new one; two programs that begin while the server sleeps, the guest first with a wrong code and then with the right one. Then two browsers on one machine, each with a profile of its own: a direct connection two seconds after the code, a twig that the guest takes, a line in the chat, a fire that the guest lights and the host sees. The same with every direct way led nowhere, as a phone's network may do it: after 17 seconds the server passes everything on. And a page of a phone's size as the guest.
  - *Known and left:* when a player's line to the server drops for a moment, the guests are out of the world and have to join again (E15): they stand on the Co-op screen, read whose line it was, and the code is still in its box. While the desktop program's window is minimized, its world stands still for the guests too (E16).

### Milestone B9 — Look Variety, Still Zero External Assets (P2)

- **B9.1** Per-voxel hashed rotation/flip of top faces (grass, sand, gravel, stone), computed in the fragment shader from the floored world position, so greedy quads keep it.
- **B9.2** 2–4 synthesized variants per layer, picked by the same hash (28 layers → about 60; well under WebGPU's 256-layer minimum).
- **B9.3** Biome colour maps: grass and leaf tint from the worldgen climate noise. (First step: B11.6.)
- **B9.4** New procedural layers: moss, lichen, mud, pine litter, granite, basalt.
- *Check for all:* atlas synthesis unit tests (deterministic pixels per layer), headless meadow/forest/cliff frames.
- *Source:* CrossCraft study — their **images are not used** (§9).

### Engine Backlog — zimr `src/`/`tools/` (ZLIB; each one proposed to the leader first)

| # | Idea | Why for zimr |
|---|---|---|
| E1 | Named memory budgets per category, high-water marks, the last failed request; loading and play profiles | out-of-memory reports say who, not just that |
| E2 | One capabilities file per hardware tier, enforced by lint | Android/web limits stop being scattered constants |
| E3 | Schema-generated wire codec | `net_protocol.zig` is hand-packed today |
| E4 | Per-peer bounded outbound queues: kick, never wait | the 16-peer `.star` host must not stall on one slow guest |
| E5 | Compile-time-checked compact 16-byte vertex | layout drift caught by the compiler |
| E6 | Lazy asset dependency + `-Dskip-pack` | faster inner loop |
| E7 | Lint symbol bans that encode cost; assertion density | cost rules checked, not remembered |
| E8 | Comptime backend-contract check | Vulkan/WebGPU backends cannot silently diverge |
| E9 | An app hears that its page goes into the background | a phone may close a hidden page at any time, and with it all that was not saved |
| E10 | `web.storage` makes the changes to a file in the order in which they were asked for | of two writes at once the older may end last; `save_queue.zig` keeps the order for this game alone |
| E11 | A ray that runs exactly along the seam between two blocks meets one of them (`rayVsVoxelGrid`) | somebody at a whole meter who looks exactly along an axis sees no ground to dig: of the two blocks only one is asked, and rounding puts the ray just outside of it (computed: on each of 256 whole meters) |
| E12 | The voxel collider says when a query holds more than its 256 boxes | the rest is left out, x first, without a word (read by Bob3, not measured): a log of 3 m that lies askew in a thicket or on a steep slope might sink in at one end |
| E13 | The engine's shaders read no array of the settings by a number that changes | on an Adreno 7xx that took 58 of 75 ms of a frame here (B10.12). The same pattern stands in `src/shaders/pbr_fs.zig`, `deferred_shading_fs.zig`, `normalmap_fs.zig`, `effect_palette_fs.zig`, `effect_spotlight_fs.zig` and `examples/rt_fs.zig`: read, not measured. Picture shaders also skip `tools/spirvopt.zig`, which the kernels go through |
| E14 | A headless run may have a network when it asks for one | "A headless build has no network, so that its runs repeat exactly" (`src/platform/headless.zig`): so no script can play a game for two, and the client's side of co-op is compiled by the builds and run by nothing |
| E15 | Direct connections go on when the server's line drops | today a session closes them too and begins anew (`dropForReconnect` in `src/net_core.zig`), and the guests are out of the world: it comes back under a new number, and under the new numbers nobody can tell whose connection is whose. (Until Dec 25 a host that came back while its old line still counted as in the room even took that for the host, and nobody could join any more; now the host says that it is the host, `SessionConfig.is_host`.) Wanted: a number that a player keeps for the whole evening |
| E16 | A native window runs on while it is minimized (`runWhileHidden`) | a page does since Dec 25 (B8.10). A native frame draws into an image of its window, and a minimized window has none: whoever hosts a world and minimizes the program stops it for the friends in it |

*Source:* the Aether engine (MPL-2.0; ideas only). zimr is already ahead of it on WebGPU/Vulkan compute, web multiplayer with encryption, the Zig-only toolchain, single-file pages, Android, headless GPU tests and the linter.

---

## 9. Decided & Parked

- **Stay Z-up (decided Dec 23).** The question was whether the graphical problems came from the axis convention. Measured: headless frames show consistent axes; the camera is `lookAtRh(eye, eye + fwd, (0, 0, 1))`; `extractFrustumPlanes` is right for column-major matrices; `YawTrigBasis` matches `entity_box_vs`'s `rotateByQuat`; the box winding is right. Every defect found traces to borders, LOD or shadows (B6). Converting would touch every system for no gain; revisit only if a measured defect traces to the axes.
- **CrossCraft images rejected (Dec 23).** CrossCraft-Resources mixes GPLv3, CC BY-SA 4.0, CC BY-NC-SA and CC BY-NC packs (non-commercial is incompatible with GPLv3) with unknown per-tile provenance, and zimr keeps zero external assets. CrossCraft's code is GPLv2-only, incompatible with our GPLv3 — ideas only. Its ClassiCube-derived parts can come from ClassiCube itself (BSD-3) with credit.
- **Tracked in other plans:** native macOS (`platforms_plan.md`); Linux L4–L8 (`linux_port_plan.md`).
- **Low priority, after B7:** cave-connectivity culling; a world-simulation timing wheel with a per-tick budget (once block ticks cost something).

---

## 10. Journal

- **Dec 22** — v9 approved by Simon. B1 shipped (`1f87a41`), B2 shipped (`4d7fa14`).
- **Dec 23** — B3 (`222bb56`), B4 (`8d4853b`) and B5 (`e466848`, merge `50978ba`) shipped; B5 gate numbers in §7.
- **Dec 23** — Simon: "a lot of graphical problems — move to Y-up?" Headless audit with three scripts (`look`: right-drag turns; `pop`: standing streaming; `fly`: F + space then forward), every run 0 validation errors. Axes verified consistent (§9). Found: edge walls, LOD overlap, shadow rectangles, no mipmaps, no interpolation, synchronous neighbour remesh, lingering turn; edge-vanish not reproduced on Vulkan → B6/B7.
- **Dec 23** — CrossCraft (Zig, GPLv2) and Aether studied against our port; their ideas became B6–B9 and E1–E8; their images and code are not taken.
- **Dec 23** — v10: this backlog organised.
- **Dec 23** — B6.0, B6.1, B6.2 and B6.8 shipped (`0c9d50d7`). **B6.2 repaired the same morning** (Charlie3): from the first half second the ground around the player was gone, and only the 16 m level was drawn there, as grey stone. Two rules contradicted each other: the streamer skipped a coarse chunk whose finer chunks were all loaded, and `isCoarseChunkCoveredByFiner` took the skipped chunk for one still to land; so the coarser chunks above it stayed drawn for good, and B6.2's second pass hid everything finer under them. (Before B6.2 the same contradiction drew levels 1, 4 and 16 on top of each other: the doubled terrain B6.2 set out to cure.) The streamer now asks for every chunk of every ring: `findNextMissingChunk`, moved out of `ClientApp` so that `test-cubyz` reaches it. *Checked:* a new test lands a whole flat world and adds up the levels that draw the ground under the player: 1, and 16 with the old rule put back. Headless, the same scripts on both builds, 0 validation errors: 10 s after the start 98 of 250 loaded chunks may be drawn (59 of 239 before); in 30 pictures of the first 10 s, grass covers 91 to 94 % of the sampled ground (0 % before), with no flash; the ground is in full detail after a 20 s walk. *Frame time* in ms, standing (headless release, 1280x720, no validation; RTX 5060 / Radeon 780M): 1.39 / 2.99 before B6.1, 1.20 / 2.70 with the ground missing, 1.30 / 2.79 repaired.
- **Dec 23** — **B6.3 part (1) and B6.6** (Charlie3). *Shadows:* the map's sides no longer show. The old fade ran along the sides, so the shadow of anything larger than the map ended in straight lines and a corner: a dark tent on the beach, where the rock tower (x 264, y 542) casts its morning shadow. The shadow now keeps to a rounded body that touches the six sides of the map's box, and thins out over the last 15 %. A plain ellipsoid was tried first: it took the shadows from trees 25 to 40 m away from the point under someone who flies at 45 m. So along the light the body is blunt (the fourth power of the depth). What stands between the light and the box casts into the box too: it is drawn flat on the near side. *Fog:* one file, `shaders/distance_fog.zig`, for the ground, the water, the creatures and the sky below the horizon. It is complete where the view ends, and the view ends inside the loaded ground at every render distance (`viewDistanceM`: 973 m at 8, 1.9 km at 16; between 8 and 11 and above 12 the outermost ring is one chunk wider than it was). The glow of sun and moon is in the fog as it is in the sky: without it the farthest hills stood as dark boxes before the sunset. *Checked:* three new tests, each seen to fail with its fault put back; headless with the sun low, from 25, 45 and 141 m, under water, and at render distances 4, 10, 13 and 16: 0 validation errors, no straight shadow edge; the largest step of color in a column of the picture, at the end of the ground: 11.8 toward the sunset (57.6 before), 6.8 toward the rising moon (24.6), 11.3 at midday (15.2); the web page looked at. Frame time in ms, standing / walking (headless release, 1280x720, no validation): RTX 5060 1.29 / 1.56 before, 1.30 / 1.53 now; Radeon 780M 2.80 / 3.06 before, 2.84 / 3.21 now (two runs each; the runs of one build differ by 0.6 % on the RTX and 1.7 % on the Radeon at the middle, 13 % at most).
- **Dec 23** — **The holes along the borders between levels closed** (Charlie3), a bug met on the way: B6.1's own check failed on it, for from 141 m over the sea grey bands followed every border. A coarse block is filled as soon as the ground reaches its bottom, so its top stands up to `voxel_size` above the ground: the sea, 1 m up at full detail, stood at 2, 4, 8 and 16 m on the coarser levels. And the side faces toward a loaded but hidden neighbour are not made, so one looked in under the rim of every level. Each level is now drawn `voxel_size - 1` m lower (`ChunkPosition.drawnLowerByM`, used in one line of `rebuildAndUploadChunkDescriptors`, from which the ground, the water, the shadow casters and the culling boxes all take their place). *Checked:* with the sky painted magenta where ground should be, in 16 views from 11, 25, 34 and 141 m, 114,655 pixels showed sky before and 257 do now; the worst view went from 19,292 to 6. Skirts (side faces along the rims) tried as well: alone they left 72,499 pixels, and beside the lowering they took away some 200 more: not worth their faces. A new test (the sea at one height at every level, no coarse ground above the real ground) fails with nothing lowered and with 1 m too much. Frame time unchanged: 1.30 / 1.52 on the RTX, 2.83 / 3.06 on the Radeon.

- **Dec 23** — **B6.9, B6.10 and B8.6: the phone** (Charlie3). Simon: "Do we have phone controls?" cubyz had none; it has them now. His phone then lost the GPU two seconds into the world, at first with nothing to show which part did it, so a page was made that adds the parts one by one and prints a table: the draw list made by the GPU, alone. *Thumbs, what trying them out changed:* a branch is two degrees thick at three metres and a thumb turns the view by a third of a degree a pixel, so TAKE also takes what fits in a hand and lies within 10 cm of the line of sight (`pickForThumb`), never from behind a wall, and a blow still needs the crosshair; upright, the view opens to both sides (`verticalFov`), since 75 degrees up would be 39 across. *In the engine, with the leader's OK:* a finger that lands and lifts between two frames is seen by one frame (`src/runtime.zig`), and the browser's text field covers the first row of a window without a title bar (`src/ui.zig`). *Checked:* 18 tests more in `test-cubyz`; in the browser with simulated fingers at 411x798 and 844x390; headless with one finger, 0 validation errors; with the adapter's name changed to Qualcomm's, no indirect draw in 25,000 draws and the same picture.
- **Dec 23** — **B6.4 and B6.11: the distance is calm** (Charlie3). Simon's word: "Continue". *How it was judged:* two frames of a walk differ anyway, so the difference between them says nothing; the same frames drawn at 5120x2880 and averaged do, being what the picture should have been. A build with one flat colour a block then showed how much of the rest comes from the edges of the blocks: about half, and only smoothing the edges themselves would take that away (not planned; 4 samples a pixel cost a phone much). *Tried:* 1, 4 and 8 samples along the slant: with 1 the grass ten metres ahead kept half of its detail, with 4 four fifths, and 8 looked like 4. *Found on the way:* the dots and the boiling seams, hidden until then in the sparkle.
- **Dec 23** — **B6.12, B6.13 and B6.14: every GPU gets the right picture, and light goes where it should** (Charlie3). The site went out at 15:00 with cubyz in it, and half an hour later Simon's photo showed speckles that no check here could have found: they all ran on one GPU, which happens to round the way the translator had assumed. *Learned:* what a GPU only promises to a few digits must be spoiled by hand in a check, not trusted to the GPU at hand. Bob3 had handed over two faults of the light with its own solver to measure them by; repairing the second one led to the stop at the first fire, for no check had ever lit one.
- **Dec 23** — **B6.15, the small cubes, and B10.1 to B10.4, the clearing** (Charlie3; written, not committed). Simon, at 15:54: *"Make the height of the character 3 times higher, or the cubes 3 times smaller, whichever is simpler."* The cubes: a character three times higher would have needed three times the speed, reach and view as well, and the far view would have shrunk by three. At first one stroke took 3×3×3 cubes, a metre as before; he corrected that at 20:20: *"what i want is to dig and place small cubes"*, and said what the game is about (§1). *Learned:* (1) thick woods made the ground so dark that nothing could be read, and brighter lamps were not the answer: an eye that gets used to the shade was. (2) A start with four metres of bare ground hardly exists in thick growth; two metres do, and they feel right. (3) A held machete that also takes wood digs holes into every trunk it meets: it now goes on only through growth. (4) A swath's twig fell as a whole cube of wood, for the drop drew the block it stood for: it is a real stick now. *Checked:* 134 tests; the scenes "start", "trail", "camp" and "cubes" headless, 0 validation errors; the page in the browser at 411x798 and 1280x720.
- **Dec 23** — **B10.5, B10.11, the first step of B10.12, and smoke one sees through** (Charlie3; written, not committed). *Learned:* (1) a tree whose leaves a neighbour has in the same place can be felled twice, the second time as a ghost of nothing but those leaves: a tree falls only if something of it leaves the world. (2) A fire lit at dusk was drawn too bright, for the eye was still used to the shade: whoever looks into flames is not. (3) The shadow map was drawn from every face around the player in every frame, and nobody had asked for its price before a phone did. *Checked:* 195 tests; the scenes "first", "camp" and "fell" headless, 0 validation errors; the page in the browser as a phone would run it; four planted faults found.
- **Dec 24** — **Pushed** on Simon's word: the small cubes and the clearing (`544cc2bb`), main merged (`a76d6bdc`), and the shader pins with the tutorial's list of files (`5293ee5e`). The first check failed twice, and rightly: the tutorial's checker did not know eight new files, and two refused shaders of the night lay in the build cache. My own script had said "rc 0" to both, for it read the exit code after another command had replaced it. *Learned:* a script that sums up checks is itself checked, once, with a check that fails.
- **Dec 24** — Simon saw the thick woods and wants slim trunks, a slimmer hiker, woods one can walk in and a start with everything in sight: **B11**, and D10 to D12.

- **Dec 24, 10:15: where B11 stands.** Pushed: the shadow repair `c864cde3`, the measuring button `b85e0667`. Nothing of
  B11 is in the tree yet. A copy of the game in `zig-out/valley_in_progress/` (not in git) holds what is written:
  `noise.zig` and `landmarks.zig` (new), `terrain.zig` (countries that blend, lakes, mountains, clearings),
  `voxel.zig` (eight new blocks) and `flora.zig` (trunks one or two blocks wide, seven kinds of trees, boulders).
  Next, in this order: `terrain.zig`'s slots for the new blocks and `plantAt` with groves, clumps of thicket, ferns,
  reeds and flowers; the mountain's bands and the tree line; the start in `trailhead.zig`; the body in `physics.zig`;
  pictures and items for the new blocks; then into the tree, with B11's checks.

- **Dec 24, 11:30: the keys** (D13). Simon: *"The fullscreen button has a shortcut that is spacebar which fights the
  jump. Remove this shortcut. Change the buttons. C for crouch instead of shift. Hold Shift to run. H for flying."* The
  button had no shortcut of its own: a browser presses the button that has the focus whenever Space goes down, and both
  a click on it and Tab, which opens the pack, gave it the focus for good. It can no longer have it
  (`tools/c2js.zig`, for every page with that button). *Measured:* two seconds of climbing are 26 m, with either Shift
  56 m, with Control 26 m; C sinks 26 m; a third of a second on the ground is 5 blocks walking, 7 running, 3 crouched.
  *Learned:* (1) while Shift is held a browser turns the wheel sideways, so the hotbar would have gone backwards for
  whoever runs. (2) The first scene written to try the keys proved nothing, for a bush stood in the way: a scene that is
  to show a difference is first seen to show one.

- **Dec 24, afternoon: B11, the valley.** Simon, 09:25: *"The trees are too think. One or two blocks wide should be
  enough. The character height should be just under 5 blocks, and should fit under most trees. [...] Tweak worldgen so
  we spawn next to a lake, a forest, a clearing, a mountain. Lets go immediately for diversity."* All of B11 is built;
  each item says what came out. The land is another one, so older worlds and older players are turned away with a
  message. *Learned:* (1) a slimmer body is a test of the ground: five faults of the walk, the engine and the water had
  been there all along, under a body too wide to meet them. (2) My repair of the engine passed its tests and made bodies
  fall through the world; a scene that dropped the hiker 1.2 m into the ground showed it. What pushes a body out of the
  solid are often just the boxes that a rule for clean contacts leaves out. (3) The lake looked finished in every
  picture, and nobody could get out of it: walking into it and back was the first thing the page was tried with, and it
  failed. *Checked:* lint and the 216 tests of the
  game and its kernels; the web, Linux, Windows and headless release builds, the last without a line from the
  validation layer; the shader corpus, the tripwires and the tutorial's checks; the page at a phone's size, walked,
  swum, dug, frozen to death at night and begun again. Of 26 planted faults a test finds 24. It does not find trunks
  that stay two cubes wide up to the top, nor three times the bushes, in which one still walks. The page that Simon has
  (13) is byte for byte the build that passed.
- **Dec 24, evening: B8.7, saved worlds.** The valley was pushed at 15:01 on Simon's word and is in main. Then the saves,
  which nobody had ever loaded. *Learned:* (1) every test of the archive passed, and no world came back: each half was
  tested against itself, and nothing tried the way of a player, who saves, closes the page and opens it. (2) One wrong
  bit in a good save showed what the game does with a damaged one: it opened it, and logged the same line with each
  frame over half the page. (3) A game that saves by itself can take worlds away too: an old window, an older game's
  file. Each of them now stays beside the new world, never under it. *On the way:* of 51 blocks dug along one line of
  sight, none reached the pack: they fell to the bottom of their hole, and the pull toward the player was weaker than
  their weight. My first repair went into another kind of dropped things, which had a test of its own, and which no code
  of the game ever made; a look at the page showed the blocks still lying there. That kind is out now. What a stroke dug
  tumbles for half a second and then flies to the hand, through whatever is in its way: all 51 arrive. (4) Before a
  repair, see that the game runs through the code; after it, look at the game.
- **Dec 24, evening: the phone, and B8.9, playing together.** Simon, at 17:28: *"Very slow on phone"*. The lamps' loop
  (B10.12) is out, and a frame went from 75 to 17 ms. What is left there: the menus take 5 of the 8 ms of processor
  time. A web build made for speed takes a tenth less and is twice as large: dropped. Then, at 21:10: *"Fix the co-op bug now"*.
  *Learned:* (1) co-op had tests for every message, there and back, and none for what a message does to a game that is
  being played. One test with two games in one process showed nearly all of it within a minute. (2) A message that holds the
  whole state is easy to send and hard to take in: what belongs to the player, what is on its way and what the sender
  cannot know must each be kept out of it. (3) My first design had the host answer every request; numbering the
  guest's actions does the same with one number in each message. (4) Two programs were to be the last check, and for
  half a minute they stood beside each other in silence: a headless build has no network. The unrepaired game did
  the same, which told that it was not the repair.
- **Dec 25, morning: B8.10, friends over the web.** Simon asked for the discovery server on a free host and the game on
  Netlify, for a test with a few people. B8.9 is in the branch since 09:26 (`b8eff3f6`), after two real programs had
  shown it. *Learned:* (1) "co-op by a join code" had been called done since B5, with tests for each message, and no page
  on the web could ever have used it: nobody had asked where the published game finds its server. (2) The first picture
  of two real programs showed what no test had: guest and host stood inside each other. (3) A free server that sleeps is
  no fault to hide: with a line that says what one waits for, a minute is a minute; without it, a broken game. (4) Two
  browsers without a window, driven by a script, play the whole way in a minute, and found three faults in the first
  hour that a single page in the pane had not shown in a week.
- **Dec 25, noon: what a host really does.** The host copies the code, opens the messenger, sends it and stays there to
  see whether the friend answers. No test had played that, and nothing worked in it: the friend read that nobody hosts
  with this code. *Learned:* (1) play the evening as people will have it, with everything around the game, not only the
  game. (2) A test can count the wrong thing: the hidden game was to draw nothing, and I counted what it handed to the
  graphics card, which looked plausible and proved nothing. Reading the change once more showed the missing line;
  counting the draw calls then showed the difference, 48000 a second against none. (3) A picture proves only what is
  in it: "the animals stand still" needs an animal in the picture, and a third picture in which it has walked on.
- **Dec 25, afternoon: hands take their time** (D14, `hands.zig`). Simon: *"Make the hits, uses, places, take some time
  and not be spammable. Find the best way, use times similar to what normal games like minecraft use. Put the fly button
  there only if a checkbox "dev cheats" is checked in settings."* Until then a cube went with one stroke, whatever it
  was made of and whatever was in hand, five a second while the button was held and as many as a finger could tap. Now
  one pair of hands does one thing at a time. *Measured in the page, in frames of exactly a sixtieth of a second:* six
  seconds of digging with bare hands take seven cubes with the button held, and six with twelve taps a second. *Learned:*
  (1) hammering may gain nothing, but it may not lose much either: a tap that comes a little early has to wait for the
  hands (0.3 s), or a quick finger gets less done than a slow one. (2) An empty checkbox could not be seen in our menus:
  its box had the colour of the window behind it. Nobody had noticed, because the boxes one looks at first are all
  ticked. (3) `audit_fly.script` still pressed F, which does nothing since the keys changed on Dec 24: it would have
  taken its pictures from the ground without a word. Whoever changes a key looks for the scripts that press it. (4) A
  page in a pane that nobody sees gets no frames. A few lines in the page that hand out its frames one by one make it a
  better test than a visible one: every frame lasts exactly as long as the one before, and a picture can be taken after
  any of them.
- **Dec 25, afternoon: things go where one drags them.** Simon: *"Dragging item in the ui inventory does not work well.
  It works rarelly. Especially on phone."* Five faults lay one on top of the other, four of them in zimr's interface
  library. A drag never ended: a page's first one worked, and no later one, on any device. A finger rolls by a few
  pixels in every tap, and that counted as a drag, so on a phone the first tap used up that one drag. A thumb that
  rested on the glass blocked the other hand. Nobody saw what he carried. "Hold still to split" was wired to nothing.
  Now a drag ends when the button comes up, a finger may roll by ten pixels, the interface follows one finger from where
  it lands to where it lifts, the item hangs at the pointer (above a finger, and larger), and a finger that holds still
  for half a second and lifts splits the stack. The gaps between the slots belong to the slots. *Learned:* (1) every
  test of drag and drop set the phase of the drag by hand, and so none noticed that nothing ever ends one. The new ones
  press, move and let go as a page does, several times in a row. (2) What works the first time wants a second time:
  one look at one drag, and the thing was called done. (3) A test that did more than was asked, a second press in the
  very next frame, found a sixth fault.
- **Dec 25, afternoon: friends come in.** The page and the discovery server are online, and two browsers play through
  them. Simon: *"The session names should be just one word and a number like witty-5
  instead of two words. We should give default names to players so they dont have to type one. They should be able to
  change it live. Give superhero or god or videogame names from a 200 items list."* A code is now one of 170 easy words
  and a number up to 99, understood however it is typed ("Witty 5", "witty5"). About 17,000 codes are few enough for two
  worlds to meet in one, so the server's answer is looked at: a host who finds others in the room takes another code
  (`.room_taken`). Names (`player_names.zig`): 200 given ones, kept on the device, changed in the Co-op screen and in the
  pause menu while one plays, and friends see it letter by letter. A guest whose given name is taken gets the next free
  one for this visit. A friend's name stands over the head, up to 120 m away and near the middle of the view, through
  the trees too, so that friends find each other. *Before a sale:* the heroes and the people from games belong to
  somebody; the gods do not. *Learned:* (1) the server on Render cuts messages above 4 KB in pieces, which no test on this
  machine could show: what stands between the players belongs to the test. (2) A host whose line broke took their own
  dead line, which the server still counted, for the host, and nobody could join any more: a lowest number says who came
  first, not whose world it is. (3) Two tabs of one browser are two players with one name: the kept name is the
  device's, the name in a world is the visit's.
- **Dec 25, afternoon: nobody dies any more** (D5, `needs.zig`). Simon to the leader: *"Actually remove dying completely.
  Just the text you are cold and you are hungry are enough"*. Out went the screen of the dead, the way back to the camp,
  four of the six lines, the frost and the gray in the last shader, the wetness, and health, energy and oxygen, which
  nobody had ever read. What is left of hunger and cold is one file that knows nothing of the engine. *Tested:* ten days
  by the clock without food and fire: every line comes in its minute and stands there for five seconds, and nothing else
  of what the game knows of the hiker differs from one who had all they needed. *Learned:* (1) count before a rule is
  written: "a roof is what is over one's head" sounded right, until 12,192 places in the woods showed leaves over seven
  tenths of them. (2) A number that grows by a hair in every frame is rounded each time, always the same way: at 144
  frames a second the 40 minutes came out ten seconds short. Four steps a second are right to half a second, and
  cheaper. (3) The comment, the plan and the tutorial all said `/time set 18000`. The game knows only `/time 18000`;
  nobody had typed it. (4) A page that was left running for twenty minutes found what no test had asked: *You are cold.*
  in the green woods, by day. It snowed; the leaves kept off the flakes, and the rule did not know it.

---

## 11. Status & Next Decisions

B1–B5 and what §8 marks as shipped are done. Nothing else in §8 starts before Simon's explicit go. Open decisions, to ask one at a time:

1. **Which milestone first?** Answered Dec 23: B6, then, in the evening, the small cubes and the clearing (**B10**). Answered Dec 24: the valley (**B11**), at once.
2. **B10.6:** how far may a fire go that catches the growth around it: the one bush, the thicket, or the forest until it meets a stream? Suggested: the thicket, a few metres, so that a careless fire costs the evening and not the world.
3. **B6.5:** on which browser and GPU was the edge vanishing seen, so the web capture reproduces it?
   **B6.9:** the second page's table from the phone says whether the kernel or the driver is at fault.
4. **B8.1:** OK to port ClassiCube's BSD-3 animation curves with attribution?
5. **Engine backlog:** which of E1–E16 to propose to the leader, and when.
