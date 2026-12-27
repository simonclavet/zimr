# Rabbits, Traces, and In-Place Snares — Work Plan

**CLOSED on Dec 27, 2026.** The game has a repository of its own now, and this plan goes on there. Nothing is changed
here any more; this copy goes when `examples/cubyz` goes.

**Status:** Approved by Simon (Dec 26, 2026); Step 1 (`examples/cubyz/rabbits.zig` core + unit tests) implemented.
**Owner:** Neon1 (gameplay / `things_work_plan.md` & `robot_oft_plan.md` card B3).
**Date:** Dec 25, 2026.

This plan turns rabbit trapping in *Outfirst Trails* from an abstract inventory item (`backcountry.zig`'s old `TrapEntry` + `EcoCellState`) into a grounded, physical wilderness loop built directly on top of `ThingStore` (`things.zig`, live on `main` since `559a57f7`) and procedural world wildlife.

---

## 1. What Simon Asked For (Locked Requirements)

- **Sighting or reading traces:** The player spots either a live rabbit in the distance or rabbit traces on the ground.
- **No pre-crafted snares:** Players do **not** craft snares in advance or carry pre-made snares in a pack.
- **Craft in place on the trace:** The player carries raw ingredients, piles them directly at the chosen spot on the rabbit traces, and as soon as all required elements are piled together, aiming at the pile shows the prompt **`Make Snare`**.
- **Unattended continuous catch (30% per 20-min day per snare, any time of day):** No simulation when players are away/unloaded; while nobody is nearby, snares accumulate hazard continuously (`30%` per 20-min in-game day for 1 snare). Setting **2–3 well-spaced snares** on a path improves odds (`~45.5%` / `~52.7%` per day) with diminishing returns and a proximity penalty if placed too close together (less surprise for the rabbit).
- **Deliberate, effortful snare crafting:** Ingredients (especially `bark_cord`) should require real foraging/twisting effort, and tying a snare in place takes several deliberate seconds — making a base camp with 3–5 surrounding rabbit loops (~4 rabbits caught over 2–3 days to smoke before heading up the mountain) a meaningful strategic expedition loop.
- **Permanent removal (no respawn for now):** Catching a rabbit **actually removes that rabbit from the world**. For now rabbits do not respawn, naturally forcing players to pack up and move to new bases as a valley runs dry.
- **Rare, long looping paths (+ occasional off-loop wandering):** One rabbit per path. The rabbit mostly runs back and forth along its favorite long loop (which is why visible traces wear in there), occasionally wandering off-loop to graze. Animals should feel rare and special.
- **Elusive, unchaseable rabbits:** Rabbits stay far from players, run faster than players can sprint (so chasing them on foot never works), flee when a player approaches, and later return to their looping path once the player is gone.
- **Standing project rules:** 100% procedural Zig (zero external meshes/textures/data-driven files), zero mutable globals, minimal UI text (R4), works cleanly in 1–16 player co-op (host-authoritative), and persists cleanly across save/load.

---

## 2. What Exists Today (Codebase Audit)

| Piece | Current Code | What Changes |
|---|---|---|
| Old rabbit snare | `examples/cubyz/backcountry.zig`: `TrapEntry` (L474), `stepTraps` (L2442), `canSetSnare` (L2507), `placeRabbitSnare` (L2530), 3D spring-pole + caught-rabbit boxes (L3490–3553) | Replace abstract habitat-score roll (`EcoCellState`) and pre-crafted inventory `bi.rabbit_snare` with in-place pile crafting tied to real rabbit runs. Reuse and refine the crisp procedural spring-pole & caught-rabbit box visual! |
| Physical things & save | `examples/cubyz/things.zig` (`ThingStore`, `.loose`/`.fast`/`.on_hiker`, `things.bin`), `examples/cubyz/thing_kinds.zig` (`twig`, `branch`, `bark_cord`, `dry_grass`, `rabbit_snare`, `raw_rabbit`, `cooked_rabbit`) | Ingredients (`twig`, `bark_cord`, etc.) are physical `.loose` `Thing`s; a built snare is a `.fast` `Thing` (or linked record) saved in `things.bin`; harvesting spawns a real physical `raw_rabbit` `Thing` ready to carry to the campfire. |
| Day / night clock | `examples/cubyz/backcountry.zig` (`evaluateBackcountryClock`, L397): `24,000` ticks/day (`0..1800` Dawn, `1800..15600` Day, `15600..18000` Dusk, `18000..24000` Night; `day_number = ticks / 24000`) | Dawn boundary (`day_number` increment, or crossing night into morning) drives the clean overnight 50% catch check — works even when chunks are unloaded and players camped 400 m away. |
| Wildlife rendering | `examples/cubyz/entities_fx.zig` (`WorldMob`, `appendMobBoxes`, L626): foxes, deer, explorers | Add procedural articulated bounding rabbit (tawny/winter coat, twitching ears, visible white cottontail flash, true bounding hop cycle) driven by the dedicated `rabbits.zig` ecology module. (Old static spawn mobs can be retired per D6.) |
| Procedural terrain | `examples/cubyz/terrain.zig` (`TerrainGenerator.sampleColumn`, `BiomeKind`: `.forest`, `.plains`, `.mountains`, `.snow`, etc.) | Deterministically place rare rabbit runs from `world_seed` + macro-cell coordinates using `sampleColumn`, picking woodland edges, meadow fringes, and snowy subalpine clearings while rejecting water and steep cliffs. |
| Audio | `examples/cubyz/wilderness_audio.zig`: already has `.snare_snap` (L65), `.flag_tie`, `.branch_snap`, `.step_grass` | Reuse `.snare_snap` and `.flag_tie` for making/triggering snares; optionally add a quiet rustle/thump cue when a rabbit bolts nearby. |

---

## 3. Brainstorming: Approaches Considered & Preferred Architecture

### 3.1 How Rabbit Paths ("Runs") Are Placed in the World

| Approach | How It Works | Pros | Cons | Verdict |
|---|---|---|---|---|
| **A. Deterministic macro-cell territories (Locked D6)** | Partition the world into `240 m × 240 m` cells. Hash `(world_seed, cell_x, cell_y)` with **elevation-graded rarity**: wooded/meadow **valleys ~45%** active, **foothills ~20%**, **high mountain / alpine ~0–5%** (rare snowshoe hare only). Each active cell hosts **one** closed loop of `16–24` waypoints (`75–120 m` perimeter) snapped to dry walkable ground via `sampleColumn` (avoiding water/cliffs). Scouting a valley base puts **3–4 loops** in a ~4-minute round-trip snare run (`~700 m` loop) — naturally motivating players to blaze trails from camp to their snare loops and up the mountain! | Zero chunk-generation coupling; identical on host & guests from `world_seed`; O(1) lookup of nearby territories; naturally drives valley base scouting, morning task-splitting ("I'll do the 4-min snare & berry run"), and mountain food scarcity; works analytically when unloaded! | Need to verify waypoints against player-built walls/cut terrain when chunks ARE loaded. | **Locked (D6).** |
| **B. Live random-walk / pheromone trails** | Rabbits roam freely and leave real footprints wherever they happen to walk. | Organic paths. | Rabbits drift out of loaded chunks, hard to guarantee clean closed loops, hard to keep paths rare and evenly spaced, expensive to persist thousands of footsteps. | Rejected. |
| **C. Biome-baked static voxel trail blocks** | Carve dirt/path voxels into `terrain.zig` chunks during terrain generation. | Zero entity draw calls for trails. | Mutates terrain generator (`region_format_version` bump, breaks existing saves, risks `column_kernel` LOD flicker!), and trails can't fade once a rabbit is caught! | Rejected. |

**How our preferred macro-cell loop handles live terrain:**
- Waypoints are generated procedurally on `(x, y)` from `world_seed` + `TerrainGenerator.sampleColumn` (guaranteed dry, gentle slope `<= 1` block per step, favoring forest/meadow edges where `vegetation` is `0.35..0.80`).
- When chunks are loaded around a rabbit or trace, vertical `z` snaps to the **live loaded surface** (`findGroundSurfaceZ`), and if a player builds a cube wall directly across the path, the rabbit smoothly steers around up to `3 m` laterally (or takes a brief detour) without getting stuck!

---

### 3.2 How Rabbit Traces Look & Read in the World (No HUD Clutter)

A player walking through the forest should be able to **spot a rabbit run by eye** without neon markers or glowing UI arrows — **intentionally fuzzy and a bit unclear** (never a bright painted dotted highway!), so players feel both **smart and lucky** when reading faint sign pays off with 0–1 rabbit (2 if lucky) on their 4-minute morning snare run!

**Why traces show up on the big loop (physical rationale):**
- The rabbit wanders randomly off-loop to nibble and graze (~25% of the time), leaving almost no trace there, **but travels back and forth along its favorite long loop ~75% of the time**. Because traffic repeats down the exact same narrow corridor day after day, visible signs wear in along the loop!

**Snow vs. dirt/sand:**
- On **snow**: cool shadowed blue-gray **Y-shaped 4-print paw clusters** (two long parallel hind-foot prints ahead of two small staggered front-foot prints, oriented along the run, with occasional wind-drifted gaps so even snow tracks feel organic).
- On **dirt / sand**: subtle darker pressed-earth Y-shaped paw prints.

**No-Snow (Grass / Meadow / Forest Floor) — Locked D4: Option 1 (Fuzzy Layered Natural Field Signs):**
1. **Locked D4 — Fuzzy layered natural field signs (beaten grass runway + droppings + chewed twigs/fur tufts):**
   - **Intentionally subtle & discontinuous:** Faint, narrow (`~18–22 cm` wide) broken patches of muted olive-brown/dry straw hugging the loop with organic `2–4 m` gaps where the trail fades into grass — forcing observant tracking rather than following a glowing line.
   - Clusters of `3–5` tiny dark olive-brown **rabbit droppings (pellets)** right on the strip every `~5–8 m`.
   - Occasional **chewed pale-wood twig tips** and a **pale fur tuft** snagged near bushes/fallen logs (`2–3` slightly clearer "pinch-point" sign clusters along the loop so your eye catches an anchor spot first, then pieces together the fainter runway in both directions!).
   - *Pros:* True to real Canadian/boreal tracking, keeps discovery fuzzy and rewarding, fades cleanly once the rabbit is caught, zero terrain-voxel edits (`region_format_version` untouched, zero LOD flicker), ~50–75 tiny `OrientedBoxInstance`s within `36 m`.
2. *(Rejected)* Minimalist signs only — harder to follow continuous loop line across open green grass.
3. *(Rejected)* Pure 3D parted grass tufts only — higher box budget and looks noisy on bare grass blocks.
4. *(Rejected)* Swap `grass` voxels to `dirt` voxels along the path — `33.3 cm` trench looks like a human trail, mutates chunks, and cannot fade cleanly once the rabbit is gone.

**Depleted path feedback (all biomes):**
- Once the path's single rabbit is **caught and removed**, fresh signs visibly age/fade over 1 day (and crosshair inspection within `3 m` reads `Old Rabbit Tracks` instead of `Rabbit Tracks` / `Rabbit Sign`, then disappears) so players know the run is trapped out.

---

### 3.3 The Live Rabbit: Look, Gait, Wandering vs. Loop, & Fleeing

**Visual silhouette (procedural `OrientedBoxInstance`, 9 boxes):**
- Compact rounded body (`0.28 m` long, `0.15 m` wide), tawny-gray-brown fur in forest/meadow (`{0.58, 0.49, 0.40}`), switching smoothly to snowshoe-hare white (`{0.90, 0.91, 0.94}` with dark ear tips) in snow biomes!
- Head + nose + **two long upright ears** that tilt upright while grazing/listening and fold sleekly backward when bolting!
- **Bright white cottontail puff** (`{0.96, 0.96, 0.98}`) bobbing on the rear — makes a fleeing rabbit flash clearly through dark pine undergrowth even at 40 m!
- Articulated hind legs + forepaws animating a **true bounding hop** (`z` arc + body pitch up on launch, stretch mid-air, tuck on landing) instead of sliding flat across the ground.

**Loaded-only simulation + mixed behavior (100% deterministic, host-authoritative):**
- **Zero simulation when players are away (`> 96 m`):** Rabbits and snares outside active range are completely dormant (zero per-frame simulation cost; chunks can unload freely).
- **When a player approaches (`<= 96 m`), the rabbit lives in two calm modes plus flee/return:**
  - **`RUNWAY_LOOP` (~75% of calm time):** Hops back and forth along its favorite long loop (`75–120 m` perimeter), pausing briefly to twitch ears and occasionally reversing direction — concentrating its foot traffic so the loop develops visible traces.
  - **`GRAZE_WANDER` (~25% of calm time):** Steps `5–14 m` randomly off the loop into nearby grass/ferns/bushes, pauses to nibble for `3–8 s`, maybe shifts once more, then hops back onto its runway. Looks genuinely alive and unscripted, while scattered grazing leaves almost no trail.
  - **`ALERT` -> `FLEEING` -> `HIDING` -> `RETURNING`:** Any player within `~28 m` triggers ears-up alert; coming within `~22 m` upright (`~14 m` crouched) or sprinting within `~28 m` makes it bolt at **`9.8 m/s`** (faster than player sprint!) toward cover `> 42 m` away, hide for `20–40 s`, and return once players leave.

---

### 3.4 In-Place Snare Crafting (Piling Ingredients on the Ground)

Simon's exact vision:
> *"He crafts a snare in place at this location by piling ingredients and as soon as all necessary elements are there, aiming at them makes the prompt make snare appear. I am thinking we dont want to make snares in advance. We place it there on the rabbit traces."*

**How piling works on top of `ThingStore` (`things.zig`):**
1. **Gathering & carrying raw parts (Locked D1: `2 twigs + 1 bark cord`):**
   - The hiker gathers loose **`twig` (×2)** and **`bark_cord` (×1)** — real `.loose` `Thing`s in `ThingStore`, picked up and laid down with the same `Hold` / `bag` interaction as cubes.
   - *(Transition note: until Step 5 `making.zig` & Step 6 migrate all firewood/reeds over, we will make sure loose twigs & bark cord are naturally strewn in woodland / stripped or crafted cleanly so the entire snare loop is 100% playable standalone.)*
2. **Piling at the rabbit trace:**
   - Player lays `2 twigs` and `1 bark cord` down on the ground (`LMB` drop) directly over or beside the rabbit traces.
   - Any loose `Thing`s lying within **`0.75 m`** horizontally and **`0.45 m`** vertically of the aimed-at ingredient form an **ad-hoc ground pile** (no special crafting table or placement grid needed!).
3. **Detection & `Make Snare` prompt:**
   - When the player aims at **any** ingredient belonging to a valid complete pile (`>= 2 twig` and `>= 1 bark_cord` in the cluster, resting on solid natural ground — grass, flower meadow, dirt, or snow — with air above, and no existing snare within `1.5 m`):
     - The matched ingredients (`2 twigs + 1 bark cord`) softly highlight (or a subtle placement cue frames the spot).
     - The crosshair prompt switches from `[LMB] Twig` to: **`[RMB] Make Snare`** (keeping `[LMB]` free to pick the twig back up if you didn't mean to craft!).
   - Holding `[RMB]` (`~3.5 s` deliberate tying motion + `.flag_tie` / wood-bend SFX — intentionally long enough that setting 8–10 snares across a valley feels like real camp work, paired with deliberate `bark_cord` gathering/twisting!):
     - Consumes the matched `2 twigs + 1 bark cord` from `ThingStore`.
     - Spawns an anchored **`.fast` `rabbit_snare`** at the pile's ground spot, automatically oriented **perpendicular/aligned across the rabbit run** if placed on a path, with the spring-pole sapling visibly bent down under tension and the cord noose suspended `~15 cm` above the tracks!
4. **No pre-crafted snare item (Locked D7):**
   - Dismantling an unused armed snare (`[RMB] Dismantle Snare`) does **not** put a "Rabbit Snare" item into your hands or bag — it consumes part of the materials (`bark_cord` lost/frayed, `2 twigs` dropped loose on the ground; exact salvage split easily tunable later).

---

### 3.5 Unattended Catch Model (30% Base / Day, Proximity Surprise & Diminishing Returns)

**How a snare pairs with a rabbit path:**
- On creation (and on load), a snare checks whether it lies within **`3.0 m`** of a rabbit path whose rabbit is still `alive`.
- **On an active path:** snare stores `paired_rabbit_id`.
- **Off-path (or on an already-depleted path) (Locked D2):** `[RMB] Make Snare` is allowed on any valid natural ground (no UI warning and no twig-pile "rabbit radar"), but its catch chance is `0%` — teaching players organically to read tracks and distinguish fresh vs old runs.

**Per-rabbit accumulated hazard (Locked D3 & D5 — continuous, unloaded-safe, exact):**
- Notice that **20.0 real minutes (`1200.0` world seconds)** is exactly **1 full in-game day (`24,000` ticks)** in `backcountry.worldTimeSec`.
- **Base single-snare rate:** `30%` catch chance per 1 day (`1200 s`), giving base hazard rate:
  `lambda_0 = -ln(1 - 0.30) / 1200.0 = 0.356675 / 1200.0 s^-1` (~0.00029723 / s).
- **Each alive rabbit draws ONE unit exponential threshold** from `hash(world_seed, rabbit_id)`:
  `catch_threshold = -ln(u)` (`u in (0, 1]`), and tracks `accumulated_hazard` starting at `0.0`.
- **Proximity surprise penalty + diminishing returns per path (Locked D5):**
  - Snares armed on the same rabbit path are ordered by build time. Each snare `k` gets:
    - **Diminishing path weight** `w_k` (rabbit grows warier on its run): `[1.00, 0.70, 0.40, 0.10, 0.00...]` for the 1st, 2nd, 3rd, 4th, 5th+ snare.
    - **Surprise spacing factor** `prox_k` against the closest earlier armed snare on the same loop at distance `d`: `clamp01((d - 4.0) / 21.0)` (`0%` extra if `<= 4 m` apart, `~50%` at `14.5 m`, `100%` full surprise at `>= 25 m`!).
  - Combined effective hazard rate for that rabbit while no player is within `< 28 m` of its armed snares:
    `Lambda_eff = lambda_0 * sum(w_k * prox_k)` (only counting unattended armed snares).
  - **Resulting catch probabilities (for well-spaced `>= 25 m` snares on one path):**
    - **1 snare:** `30.0%` in 1 day · `51.0%` in 2 days · `65.7%` in 3 days.
    - **2 snares:** `45.5%` in 1 day · `70.3%` in 2 days · `83.8%` in 3 days.
    - **3 snares:** `52.7%` in 1 day · `77.7%` in 2 days · `89.4%` in 3 days.
    - **4th+ snare:** `< +2%/day` (wastes scarce bark cord -> **optimal play is 1–2 snares per loop across 3–5 valley loops, yielding ~3.5–4.2 rabbits over 2–3 days** to smoke before a mountain expedition!).
- **Zero unloaded simulation & exact consistency:**
  - Whenever `worldTimeSec` advances by `dt` (even across unloaded chunks or sleeping!), `rabbit.accumulated_hazard += Lambda_eff * dt`.
  - When `rabbit.accumulated_hazard >= rabbit.catch_threshold`, the rabbit is permanently `.caught` (removed from the roaming world — no respawn!) and the winning armed snare is chosen deterministically weighted by `w_k * prox_k` and snaps upright!
  - Works seamlessly when players add a 2nd snare later, dismantle one, or leave chunks unloaded for an hour; zero save-scumming and never double-catches!
  - **Stays armed on miss (Locked D3):** Bent = still waiting, upright sprung pole = caught a rabbit!
  - **Rare live catch when watching quietly from afar (`28..96 m`):** If a player sits still outside spook range while the rabbit IS loaded and looping past an armed snare as hazard crosses threshold, it visibly springs and catches the rabbit live!
- **Harvesting (Locked D7):**
  - Player returns, sees the upright sprung pole and caught rabbit (`[LMB] Take Raw Rabbit`), receiving a physical **`raw_rabbit` `Thing`** into their hands (ready to roast or smoke over a fire!).
  - Taking the caught rabbit **consumes the entire snare** (all snare ingredients lost; simpler resource sink, tunable later).

---

### 3.6 Persistence, Co-op & File Architecture

**New module:** `examples/cubyz/rabbits.zig` (zero mutable globals, zero GPU/C deps, compiles into `test-cubyz`, `cubyz-server`, native, and WebGPU!).

- **`RabbitTerritory` (procedural, regenerated from `world_seed`):**
  - `id: u32`, `cell: [2]i32`, `waypoints: [20][3]f64` (closed loop), `perimeter_m: f32`, `is_snow_coat: bool`.
- **`RabbitState` (dynamic, persisted in `rabbits.bin`):**
  - `id: u32`, `status: enum(u8) { alive, caught, removed }`, `accumulated_hazard: f64`, `caught_world_sec: f64`, `caught_by_snare: ThingId`.
  - Transient runtime fields (only simulated while a player is within `96 m`): `mode` (`runway_loop / graze_wander / alert / flee / hide / returning`), `world_pos`, `yaw_rad`, `hop_phase`, `loop_dist_m`, `loop_dir: i8`, `wander_target`, `flee_target`, `hide_timer_s`.
- **`SnareRecord` (persisted in `rabbits.bin`, linked to `.fast` `ThingId` in `things.bin`):**
  - `thing_id: ThingId`, `world_pos: [3]f64`, `facing_yaw: f32`, `paired_rabbit_id: u32`, `built_order: u32`, `state: enum(u8) { armed, caught }`.
- **Save file `rabbits.bin`:** `"OFTR"` magic + version 1 + CRC32 (same exact safety pattern as `things.bin`). Old worlds without `rabbits.bin` open cleanly with fresh territories from `world_seed`.
- **Co-op sync (1–16 players):**
  - Host runs `rabbits.step(...)`, pile-to-snare creation, and unattended hazard updates.
  - Reliable Ch1 events for `snare_built`, `snare_caught`, `rabbit_harvested`, `snare_dismantled`; lightweight Ch0 snapshots only for live rabbits currently within `80 m` of a player (at most 1–3 rabbits at once -> tiny bandwidth!).

---

## 4. Implementation Roadmap (After Plan Approval)

1. **Step 1 — `examples/cubyz/rabbits.zig` core (headless + unit tests):**
   - Deterministic macro-cell territory placement & closed-loop path generation over `TerrainGenerator`.
   - Loaded-only rabbit AI (`runway_loop` back-and-forth ~75% + `graze_wander` ~25% + `alert -> flee -> hide -> return`) with flee speed `> player sprint`; zero simulation when players are `> 96 m`.
   - Ground-pile recipe matcher (`findMakeSnarePile` for `2 twigs + 1 bark cord`), snare pairing to rabbit runs, per-rabbit accumulated hazard (`30%`/day base, `prox_k` spacing factor `< 25 m`, diminishing weights `[1.0, 0.70, 0.40, 0.10, 0.0]`, zero unloaded sim + rare live catch), permanent rabbit removal, and `rabbits.bin` CRC32 codec.
   - Tests: path validity (dry, gentle slope, closed loop, rarity & elevation distribution), rabbit outruns player sprint and returns to loop after fleeing, pile matcher (missing part -> null, complete pile -> valid, scattered parts -> null), 1000-trial catch rates match ~30% (1 snare), ~45.5% (2 spaced), ~52.7% (3 spaced) and clumped snares `< 4 m` stay at ~30% + exact permanent removal (never double-caught!), `rabbits.bin` roundtrip & corrupt-byte rejection.
2. **Step 2 — Procedural visuals (`rabbits.zig` box emitters + `renderer.zig` hook):**
   - Articulated bounding rabbit (forest tawny + winter snowshoe coat, twitching ears, white tail flash).
   - Readable ground traces along active loops (snow/dirt Y-tracks + D4 layered natural grass signs) + fading once rabbit is removed.
   - Bent (armed) vs upright sprung (caught) spring-pole snare + caught rabbit visual.
3. **Step 3 — Live gameplay wiring (`cubyz.zig`, `things.zig`, `backcountry.zig` transition):**
   - Physical `.loose` `twig` & deliberate `bark_cord` gathering/twisting so crafting a valley trapline feels earned.
   - Aiming at a complete pile shows `[RMB] Make Snare`; holding `[RMB]` (`~3.5 s`) builds the anchored snare in place.
   - Aiming at traces shows `Rabbit Tracks` / `Old Rabbit Tracks`.
   - Unattended hazard updates resolve catches cleanly at any time of day; returning lets players take the physical `raw_rabbit` `Thing`.
   - Retire old inventory-crafted `rabbit_snare` placement from `backcountry.zig`.
4. **Step 4 — Visual headless audit (`examples/cubyz/audit_rabbits.script`):**
   - Headless screenshots showing: (1) snow & no-snow rabbit traces + live rabbit bounding in distance, (2) piling `2 twigs + 1 bark cord` on tracks with `[RMB] Make Snare` prompt, (3) armed bent spring-pole snare on the run, (4) return with upright sprung snare & caught rabbit!

---

## 5. Open Decisions (To Resolve One at a Time with Simon)

| # | Decision | Status |
|---|---|---|
| **D1** | **Snare ingredients** piled on the ground to trigger `Make Snare` | **Locked:** `2 twigs + 1 bark cord` (deliberate `bark_cord` scarcity + `~3.5 s` tying hold) |
| **D2** | **Building off-path:** allow `Make Snare` on any valid ground (`0%` catch off-path), or only on traces? | **Locked:** Allowed on any natural ground (`0%` catch off-path) |
| **D3** | **Catch timing & miss state:** continuous vs dawn-only, stay armed vs spring empty? | **Locked:** Stays armed (bent = waiting, upright = caught); continuous memoryless unattended catch (`30%`/day base for 1 snare) any time of day, zero sim when unloaded, rare live catch if watching quietly outside spook range |
| **D4** | **No-snow traces (grass / meadow / forest floor):** how should a rabbit run look visually when there is no snow? | **Locked:** Layered natural field signs (broken pressed-grass runway + flanking blades + pellets + chewed pale twigs/fur tufts at pinch points) |
| **D5** | **Multiple snares on one rabbit path:** rate scaling & spacing | **Locked:** Proximity surprise penalty (`0%` extra `<= 4 m`, ramps linearly to full at `>= 25 m`) + diminishing path weights `[1.00, 0.70, 0.40, 0.10, 0.00]` on `30%`/day base (`1` snare `30%`, `2` spaced `45.5%`, `3` spaced `52.7%` per day; max 1 catch per path) |
| **D6** | **Path rarity, spacing & mountain gradient:** how dense should rabbit loops be across valleys vs mountains? | **Locked:** Elevation-graded (`240 m × 240 m` cells: valleys ~45%, foothills ~20%, alpine ~0–5% snowshoe hare) -> ~4-min morning snare run across 3–4 loops (~0–1 rabbit/morning, 2 if lucky), motivating trail-blazing to snares & up the mountain |
| **D7** | **Spent snare after harvesting / dismantling:** returns twigs (cord consumed), returns all ingredients, or stays reusable in place? | **Locked:** Lose all snare ingredients on catch/harvest (simpler resource sink); lose part on dismantling an unused armed snare (`bark_cord` consumed, `2 twigs` dropped loose; exact split tunable later) |

---

## 6. Journal

- **Dec 25, 2026 (Neon1):** Studied existing `backcountry.zig` trap system, `entities_fx.zig` mob boxes, `things.zig` / `thing_kinds.zig`, `terrain.zig`, `wilderness_audio.zig`, and `robot_oft_plan.md` (§5.5, §5.12, B3). Drafted initial `rabbit_work_plan.md` for step-by-step review with Simon before any code changes.
- **Dec 25, 2026 (Simon -> Neon1):** Locked **D1** = `2 twigs + 1 bark cord`.
- **Dec 25, 2026 (Simon -> Neon1):** Locked **D2** = Allow `Make Snare` on any natural ground (`0%` catch off-path).
- **Dec 25, 2026 (Simon -> Neon1):** Locked **D3** = Stays armed + switched from dawn-only to continuous unattended catch (any time of day, zero unloaded simulation, rare live catch when quiet/far) + mixed rabbit travel (mostly back-and-forth on favorite big loop so traces wear in there, with occasional random off-loop grazing). Added no-snow trace brainstorm as **D4**.
- **Dec 25, 2026 (Simon -> Neon1):** Locked **D4** = Layered natural field signs on grass/meadow/forest floor (narrow broken pressed-grass runway + flanking blades + rabbit pellets + chewed pale twigs & fur tufts at pinch points).
- **Dec 25, 2026 (Simon -> Neon1):** Locked **D5** & tuned base rate to **30% per 20-min day** per snare + proximity surprise penalty (`< 25 m`) + diminishing weights `[1.0, 0.70, 0.40, 0.10, 0.0]` so 1–3 spaced snares per loop across 3–5 valley loops is optimal (~3.5–4.2 rabbits in 2–3 days to smoke before mountain ascent), paired with scarce/effortful `bark_cord` and deliberate `~3.5 s` tying time.
- **Dec 25, 2026 (Simon -> Neon1):** Locked **D6** = Elevation-graded `240 m × 240 m` rarity (valleys ~45%, foothills ~20%, alpine ~0–5%), targeting a ~4-minute morning snare & berry run across 3–4 loops (4–5 snares, returning with 0–1 rabbit, 2 if lucky) and emphasizing intentionally fuzzy, slightly unclear traces so players feel smart and lucky and naturally blaze trails to their snare runs and up the mountain.
- **Dec 25, 2026 (Simon -> Neon1):** Locked **D7** = Lose all ingredients when a snare catches a rabbit (simple resource consumption); lose some when dismantling an unused armed snare (`bark_cord` lost, `2 twigs` dropped loose; tunable later). All 7 decisions locked; awaiting Simon's final confirmation and explicit go.
- **Dec 26, 2026 (Neon1):** Simon approved the plan. Implemented Step 1 (`examples/cubyz/rabbits.zig`, wired into `examples/cubyz/cubyz.zig` + `cubyz-voxel-tutorial.html`): deterministic elevation-graded `240 m x 240 m` closed-loop territories (`45%` valley / `20%` foothill / `4%` alpine), loaded-only elusive rabbit AI (`9.8 m/s` bolt, `~75%` loop / `~25%` off-loop grazing), ground-pile `2 twigs + 1 bark cord` matcher (`0%` catch off-path), `30%`/day per-rabbit accumulated hazard with `< 25 m` proximity surprise penalty & `[1.00, 0.70, 0.40, 0.10]` diminishing weights, harvest (lose all) & dismantle (lose cord, drop 2 twigs), and `rabbits.bin` CRC32 codec. Unit tests caught and fixed a `territories` hash-map pointer-invalidation bug in `findNearestLoop` (switched `NearestLoopHit` to carry `rabbit_id: RabbitId` by value). Verified: `lint-check` 0 issues, `doc-sync` 0 drifted, `doc-gate` 22/22, `test-cubyz` **269/269 passed**. Ready for Step 2 (procedural bounding rabbit, fuzzy traces, and snare visuals).
- **Dec 26, 2026 (Neon1):** Completed Step 2 (procedural visuals in `rabbits.zig` + `renderer.zig` hook: 10-box bounding rabbit with forest/snowshoe coats, twitching ears & white tail flash; intentionally fuzzy broken tracks in snow/dirt and D4 grass runways + pellets + pinch-point chewed twigs/fur tufts fading over 1 day once caught; bent armed vs upright sprung caught spring-pole snare + subtle pile tie cue) and Step 3 (live gameplay wiring across `hands.zig`, `things.zig`, `items.zig`, `game_ui.zig`, `cubyz.zig`: deliberate holds for `make_snare` 3.5 s, `dismantle_snare` 1.2 s, `strip_bark` 2.4 s, `twist_cord` 1.6 s; machete foliage swath & hotbar twig piling into physical loose `.twig`s; `[LMB] Take Raw Rabbit` harvesting into physical held `.raw_rabbit` `Thing`; retired pre-crafted `rabbit_snare` recipe/starter/placement; `rabbits.bin` save/load + `RabbitWorld.step` wired into world tick; contextual prompts & `Rabbit Tracks` / `Old Rabbit Tracks` inspection). Landed on `main` (`7704de39`) and published live (`pages` `de3f6491`).
- **Dec 26, 2026 (Neon1):** Completed Step 4 (`examples/cubyz/audit_rabbits.script`, 6 end-to-end lavapipe screenshots, `1069` frames, `0` failed lines, `0` Vulkan validation errors). Visual inspection caught and fixed 4 real issues: (1) `asksOfHands` let `.set_cube` shadow `.strip_bark` when holding empty/machete/tool on a living trunk (fixed priority + restricted to `built_ins.isTrunk`); (2) D4 grass traces looked like flat brown tiles (rebuilt as 3 staggered mossy-olive pressed grass tufts + parted green blades); (3) hotbar `firewood_twig` piling had too tight a Z window (`0.85 m -> 1.85 m`) and snare piles required pixel-exact aim on thin twigs (added `0.55 m` ground-near-pile fallback + 2-part hemp coil `bark_cord`); (4) armed snare noose rendered as a solid gray square card and caught pole leaned low (rebuilt `appendSnareBoxes` as a 9-box arched bent pole + real 4-strand hollow see-through hemp noose when `.armed`, and an 11-box tall `1.18 m` upright beacon spring-pole + taut cord + 7-part articulated swaying caught rabbit when `.caught`). All 6 shots verified end-to-end through `[LMB] Take Raw Rabbit` harvest.


