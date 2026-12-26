# Outfirst Trails — Almost-Realistic Sky, God Rays, Weather & Organic Flora Plan (Dec 25, 2026)

Companion to `src/notes/picture_work_plan.md` (owned by **Neon2**). Captures the five visual-direction
decisions locked in with Simon on Dec 25, 2026, and lays out the three clean, reviewable waves that
separate Outfirst Trails from Minecraft clones while keeping physics 100% pure 33 cm cubes and staying
WebGPU + mobile-scalable for a future automatic 60 fps quality controller.

---

## 1. Locked-In Visual Decisions (Simon, Dec 25)

1. **Core Identity (Q1):** Physics, digging, building, `felling.zig`, and Neon1's walking hiker stay
   **100% pure cubes** for simple, rock-solid gameplay. We distinguish the game visually by investing
   GPU budget in an **almost-realistic sky, dramatic sunsets, volumetric god rays, living weather,
   and visual-only organic softening on trees & grass**.
2. **Almost-Realistic Sky & 3D Clouds (Q2 = A):** Physical Rayleigh + Mie sunset/twilight sky paired
   with a lightweight **6–8 step blue-noise-jittered 3D volumetric cumulus cloud march** (Beer-Lambert
   extinction + Powder silver-lining / dark-edge scattering + glowing coral/gold sunset underbellies)
   plus wispy high-altitude alpine cirrus alpenglow. Runs after Early-Z on visible sky pixels only.
3. **Hybrid 3D + Screen-Space God Rays & Dynamic Fog (Q3 = A):**
   - **True 3D volumetric sun/moon shafts** at quarter-res (`W/4 × H/4`): 16–20 jittered raymarch steps
     sampling our existing `1024×1024` `sun_shadow_rt` shadow map through exponential valley mist so
     golden sunset beams and silver moonbeams slice diagonally through pine trunks at **every camera
     angle** (even when looking 90° away from the sun!).
   - **Screen-space radial crepuscular shafts** layered seamlessly for distant mountain silhouettes and
     **3D cloud breaks** beyond the shadow map's reach.
   - **Tree-occluded procedural lens flares** (corona, 6-ray starburst, warm sunset anamorphic streak,
     3 restrained chromatic ghosts) that wink naturally behind pine trunks.
   - **Closed-form dynamic height-layered valley mist** (`distance_fog.valleyMist`) anchored to each
     landmark's lake altitude (`landmarks.Landmark.water_z`), thick at dawn/dusk/night and burning off
     at noon so snowy peaks rise crisply above drifting valley mist.
4. **Living Alpine Weather & Wind (Q4 = A):** Client-side dynamic weather system driven by a shared
   gusting wind vector (`wind_dir`, `wind_strength`, gusts) affecting 3D clouds, mist drift, foliage
   vertex sway, **1-draw GPU-instanced rain streaks, swirling snowflakes, and sunlit drifting leaves /
   forest motes**, plus subtle wet-surface darkening in rain and frost dusting in snow (`/weather
   clear|mist|rain|snow`). Zero server/physics changes.
5. **Visual-Only Non-Blocky Trees & Meadow Grass (Q5 = A):** On top of exact cube physics, render
   distance-faded (< ~50 m) wind-swaying **alpha-cutout pine/leaf fronds** protruding off exposed leaf
   faces (letting sunset backlight and god rays filter between needles), **swaying meadow grass/ferns**
   on sunlit grass tops, and **smooth-shaded 8-sided cylindrical visual trunks** for vertical log stacks
   (leaving player-built planks/cabins crisp and square).

### Adaptive-60fps Readiness
Every expensive effect exposes a clean numeric dial in `WorldRenderer` (cloud march steps `4..8`,
3D god-ray march steps `0..20`, radial god-ray toggle, weather particle count `0..3000`, flora overlay
fade distance `0..55 m`) so a future automatic frame-time governor can dial features gracefully without
rebuilding pipelines.

---

## 2. Wave 1 — Almost-Realistic Sky, 3D Clouds, Hybrid 3D God Rays, Dynamic Fog, Flares, Moon & GI

**Branch:** `neon2_atmosphere_sky_fog` (branched off `origin/main` `14f5a2d1`).

### 2.1 Zero-Extra-Pass Signed Alpha Channel in `hdr_scene_rt` (`.rgba16_float`)
Because `hdr_scene_rt` is `.rgba16_float` (unclamped, full half-float range up to `±65504`) and zero
Pass 5 pipelines use `.additive` blending:
- **Sky pixels (`sky_dome_fs.zig`):** write **negative** sky transmittance into `hdr_scene_rt.a`:
  `a = -10.0 * clear_sky` (`-12.0` on solar/lunar disc, `0.0` below horizon), so thick 3D clouds
  attenuate transmittance smoothly and let cloud holes cast volumetric beams.
- **Opaque terrain (`land_shader.zig`) & solid entities (`entity_shader.zig`):** write **positive**
  clamped hit distance in meters into `hdr_scene_rt.a`: `a = @min(dist_m, 1024.0)` (starting at
  `+0.05 m` minimum so any solid surface is strictly `> 0`).
- **Dual-source water (`chunk_transparent_dual_fs.zig`):** overwrites `a` with positive water surface
  distance (`out_color.a = @min(dist_m, 1024.0)`, `blend_src_1.a = 0.0`) so volumetric beams stop cleanly
  at the lake surface instead of shining through the lakebed.
- **Result:** Quarter-res `god_rays_fs.zig` reads ONE texture (`hdr_scene_rt`) and gets BOTH exact
  3D march stop distance (`a > 0 ? a : max_march_m`) AND exact cloud-modulated sky visibility
  (`a < -1.5 ? clamp01((-a - 1.5) / 8.5) : 0.0`) with **zero depth-texture sampling portability bugs**
  between Vulkan and WebGPU!

### 2.2 Almost-Realistic Sky & 3D Volumetric Clouds (`shaders/sky_dome_fs.zig`)
- **Physical Rayleigh + Mie Sunset Scattering:** Analytic optical airmass along `elev` computes real
  wavelength-dependent extinction (deep cobalt zenith -> glowing turquoise/amber mid-sky -> molten
  apricot/crimson sunward horizon -> rose-violet Belt of Venus opposite the sun) with zero olive/brown
  mid-tones.
- **3D Volumetric Cumulus Cloud Layer (6–8 steps, blue-noise interleaved-gradient-noise jittered):**
  - Ray-sphere intersection against a curved alpine cloud slab (`alt 1.4 km .. 2.8 km`).
  - At each step: evaluate 3D/layered altitude-shaped FBM cumulus density (`coverage * height_profile`),
    plus a 2-tap directional sun/moon light march inside the slab.
  - Beer-Lambert transmittance + Henyey-Greenstein forward Mie silver lining + Powder effect
    (`1 - exp(-2 * optical_depth)`) for luminous sunlit tops, warm fiery coral/gold underbellies at
    sunset, and rich cool-violet shadowed bases.
- **High Alpine Cirrus Layer:** Feathery wind-streaked cirrus catching vivid sunset/dawn alpenglow.
- **Showstopper Alpine Moon, Crisp Pinpoint Stars, Milky Way & Aurora:**
  - Spherical tangent-frame Moon with basalt maria seas, crater mottling, waxing-gibbous 3D shading,
    soft silver corona, and 22° cold-air ice-crystal halo.
  - Distortion-free dominant-face cubemap pinpoint circular stars strictly gated to `sun_z < 0.03`
    (fixing the stretched-bar horizon star bug in `origin/main`), oblique Milky Way band, and gentle
    northern Aurora Borealis curtains on clear nights.

### 2.3 Hybrid 3D Shadow-Map + Screen-Space Volumetric God Rays (`shaders/god_rays_fs.zig`)
Runs once per frame at quarter-res (`W/4 × H/4`) with **100% uniform control flow** (WebGPU-valid,
zero NVIDIA flag-loop traps):
1. **3D Shadow-Map Volumetric Raymarch (18 jittered steps from camera along view ray up to
   `min(hit_dist_m, 95 m)`):**
   - Reconstructs world-local sample point `P = eye + ray_dir * t`.
   - Evaluates local exponential valley mist density `rho(P.z)` (thickest over lakes/hollows, subtle
     ambient scattering everywhere in forests).
   - Projects `P` by `sun_light_vp` into `sun_shadow_rt` (`1024×1024`) to test sun/moon visibility!
   - Accumulates Henyey-Greenstein phase-weighted golden sunset / crisp noon / silver moon scattering
     at **every camera angle** (360° volumetric beams slicing between pine trunks!).
2. **Screen-Space Radial Crepuscular Shafts (24 jittered steps toward projected `(light_u, light_v)`):**
   - Active whenever facing the sun/moon hemisphere (`z_cam > 0.12`).
   - Samples `hdr_scene_rt.a` sky transmittance so **3D volumetric cloud breaks and far mountain ridges**
     radiate sweeping crepuscular fans across the sky and horizon.
3. **Depth-Aware Bilateral Tent Upscale + Tree-Occluded Lens Flares + AgX-Inspired Tone-Mapping
   (`shaders/hdr_composite_fs.zig`):**
   - 4-tap depth-weighted tent upscale prevents volumetric glow from bleeding across sharp foreground
     tree silhouettes.
   - 5-tap cross occlusion around `(light_u, light_v)` smoothly winks the starburst, sunset anamorphic
     streak, and 3 subtle chromatic ghosts behind tree trunks.
   - Hue-preserving AgX-inspired filmic curve keeps coral/amber sunsets and campfires luminous without
     flat per-channel yellow clipping.

### 2.4 Dynamic Valley Mist, Water Moon/Sun Glitter, Always-On Bounce GI & Outline Scissor
- `shaders/distance_fog.zig`: symmetric overflow-free closed-form `valleyMist` + living drift +
  2-lobe Mie `hazeGlow`, anchored in `renderer.zig` to smoothly damped `landmark.water_z`.
- `shaders/chunk_transparent_{dual,alpha}_fs.zig`: rippling silver moonlight glitter road & boosted
  golden-hour sun specular across alpine lakes.
- `shaders/land_shader.zig` & `shaders/entity_shader.zig`: always-on zero-pass analytic outdoor GI
  (cool sky hemisphere vs. warm sunlit ground bounce + indirect opposite-sun fill) + backlit foliage
  translucency on `grows` blocks; plus richer F7 bounced light saturation (`bounced_light_sources.zig`,
  `shaders/bounced_light.zig`).
- `hiker_outline.zig`: Alex's `setScissorRect` optimization (tight projected capsule UV scissor rect).

### 2.5 Verification for Wave 1
- `audit_atmosphere.script`: 6 BEFORE vs. AFTER screenshots (`atmo_01_dawn.png`, `atmo_02_noon.png`,
  `atmo_03_sunset_lake.png`, `atmo_04_sunset_woods.png`, `atmo_05_moon_rise.png`,
  `atmo_06_aurora_night.png`) + one side-lit forest shot explicitly proving **3D shadow-map god rays
  with the sun 90° to the side**, plus one F7-ON check!
- Visual inspection of every PNG via `view_file` and iterative tuning until genuinely jaw-dropping.
- Full web-release + native-release + `corpus-refresh` + `doc-sync` + `doc-gate` + `lint-check` +
  0 Vulkan validation errors -> push `origin neon2_atmosphere_sky_fog` + READY on `messageboard.md`.

---

## 3. Wave 2 — Dynamic Alpine Weather & Wind (`neon2_weather_wind`)

- Shared client `WeatherState` (`wind_dir`, `wind_strength`, gust wave, `rain_amount`, `snow_amount`,
  `overcast_amount`) with gentle natural cycling + `/weather clear|mist|rain|snow` chat command.
- `shaders/chunk_opaque_vs.zig`: gentle multi-frequency GPU wind sway on `grows` leaves, ferns, reeds,
  and grass (zero CPU cost, zero physics changes).
- `weather_fx.zig` + `shaders/weather_particle_{vs,fs}.zig`: 1 GPU-instanced draw call rendering a
  camera-wrapped 3D volume of slanted rain streaks, fluttering wind-driven snowflakes, and sunlit
  drifting pine/autumn leaves & sunbeam motes — masked cleanly against overhead shelter roofs via a
  lightweight overhead height grid around the camera.
- Sky/cloud/ground coupling: storms thicken 3D clouds & darken cloud bases, swell valley mist, add
  subtle wet specular darkening in rain, and lightly frost exposed top faces in snow.

---

## 4. Wave 3 — Visual-Only Soft Foliage, Meadow Grass & Cylindrical Trunks (`neon2_organic_flora`)

- **100% pure 33 cm cube physics preserved** in `world_sim.zig`, collision, digging, building, `felling.zig`,
  and networking.
- **Zero-VBO, Zero-`discard` 3D Organic Flora (`flora_overlay.zig` + `shaders/flora_frond_{vs,fs}.zig`):**
  - Single GPU-instanced Pass 5b2 draw (`36` opaque vertices per clump, **zero fragment `discard`** for full
    hardware Early-Z on WebGPU & Adreno mobile; `7,600` desktop / `3,200` mobile balanced 50/50 between ground
    & canopy, `10 ns` palette pre-filter, rebuilt only when camera moves `> 7 m` or chunks edit).
  - Expands into 4 arched Breath-of-the-Wild meadow grass blades, 3 lush stems + 3 dainty cupped 4-petal alpine
    wildflower rosettes, and 6 drooping evergreen conifer boughs or billowy broadleaf oak/birch/maple/berry
    clusters covering outer silhouette corners and top crowns, synced identically to Wave 2 `wind_sway`, shadows,
    golden-hour backlit `SSS`, rain wetness, and snow frost.
- **Smooth 12-Sided Root-Flared Cylindrical Trunks (`shaders/trunk_cyl_{vs,fs}.zig`):**
  - Wraps standing natural vertical log columns (`1x1` AND `2x2 -> 1x1` old-growth trunks per `flora.zig`, up to
    `384` desktop / `220` mobile in 1 draw call) with 12-sided smooth-shaded, 4-lobe root-flared, seam-free
    bark-textured cylinders (`block_atlas` + 4-tap PCF `sun_shadow`), while crafted `oak_planks`, fences, and
    player-built cabins remain crisp and square.
- **Visual audit:** `examples/cubyz/audit_flora.script` (6 shots: noon meadow, western birch/pine woods closeup,
  golden-hour backlit boughs, rainstorm wet bark & grass, winter snow-frosted woods, night Aurora forest).

