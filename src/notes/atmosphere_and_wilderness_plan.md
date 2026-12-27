# Outfirst Trails — Almost-Realistic Sky, God Rays, Weather & Organic Flora Plan (Dec 25, 2026)

**CLOSED on Dec 27, 2026.** The game has a repository of its own now, and this plan goes on there. Nothing is changed
here any more; this copy goes when `examples/cubyz` goes.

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

---

## 5. Waves 4–6 — Alpine Water, Night & Storm Magic & Auto-60fps Quality Scaler (`neon2_water_magic_scaler`)

- **Alpine Water Upgrade (`shaders/water_fx.zig`, `meshing.zig`, `shaders/chunk_transparent_{dual,alpha}_fs.zig`, `shaders/land_shader.zig`):**
  - Pure analytic `water_fx` math with zero textures and zero extra passes: 4-octave wind-coupled ripple normals,
    2-layer expanding raindrop splash rings when raining, physical Fresnel mirror reflections of the live sky
    gradient, molten sunset azimuth glow, drifting cumulus, northern Aurora Borealis at night, and grazing pine-ridge
    silhouettes.
  - `meshing.waterShoreCorners` encodes smooth bank & shallow-bed proximity into water top-face corner AO while
    leaving open deep lake cells identical (preserving full 16x16 greedy merging and `BlockLooks.unknown` chunk
    seam safety), driving shallow glacier turquoise-to-deep sapphire Beer-Lambert absorption and organic animated
    shoreline foam + lap ripples.
  - `meshing.underwater_caustic_flag` marks submerged opaque terrain/sand/pebble faces (stripped of vertex-only
    `wind_sway_flag` in `chunk_opaque_vs.zig`), projecting dual-layer shimmering underwater sun caustics in
    `land_shader.zig`.
- **Night & Storm Magic (`weather_fx.zig`, `shaders/sky_dome_fs.zig`, `shaders/weather_particle_{vs,fs}.zig`, `renderer.zig`):**
  - **Dusk & Night Bioluminescent HDR Fireflies (Kind 4)** and **Buoyant Rising HDR Campfire Embers (Kind 5)** folded
    directly into the existing 1-draw `weather_particle` GPU pass (zero extra draw calls; fireflies hover `0.25..1.85 m`
    above meadows & calm shorelines via the shelter SSBO; campfire embers spiral upward above the nearest active
    campfire cooling from blazing orange-gold to crimson, paired with dual-harmonic organic wood-crackle flicker).
  - **Alpine Thunderstorms (`/weather storm`):** moody brooding thunderheads lit from within by electric blue-violet
    sheet lightning, a jagged forked distant lightning bolt descending from the storm cloud deck framed cleanly in
    the player's view, and transient cool lightning bounce on wet trunks, rain streaks, and choppy lake ripples.
- **Auto-60fps Dynamic Quality Scaler (`quality_scaler.zig`, `world_sim.zig`, `cubyz.zig`, `flora_overlay.zig`, `weather_fx.zig`, `renderer.zig`):**
  - 5-tier progressive governor (`ultra`, `high`, `balanced`, `performance`, `minimal`) using asymmetric EMA smoothing
    (`0.25 s` down / `0.60 s` up), `13.8..18.2 ms` hysteresis deadband, `100 ms` frame-spike clamp, and `0.85 s` /
    `3.2 s` cooldowns so quality never thrashes.
  - Smoothly coordinates resolution scale (quantized to `0.05` steps to avoid target rebuild churn), 3D cumulus cloud
    march steps (`4..8`), 3D god-ray march steps (`8..18`), flora/trunk density, weather particle density, and shadow
    refresh stride (`1..3`), controlled via `/quality auto|ultra|high|balanced|perf|min` and automatically paused during
    `frame_costs` trials and deterministic `headless` captures.
- **Visual audit:** `examples/cubyz/audit_water_magic.script` (6 shots: noon lakeshore & caustics, golden-hour sunset
  lake mirror, alpine twilight thunderstorm lightning + raindrop rings, starry night fireflies & Aurora lake, lit
  lakeside campfire & rising HDR embers, and noon `/quality perf` scaler verification).

---

## 6. Wave 7 — Pushing the Film Look to the Limit: Analog Cinema Tone Mapping & Optics (IMPLEMENTED & VERIFIED Dec 26)

*Implemented and visually verified on branch `neon2_linear_film_tonemap` (off `4dd094e1`): full scene-referred linear-light
HDR pipeline + 70mm analog cinema film emulsion (`alpine70mm` hero look: Mix of A + C), whisper-subtle 70mm optics, and
live `/film` stock lab.*

### 6.1 Study of the Current Post-Processing Pipeline

Reading `shaders/hdr_composite_fs.zig`, `shaders/hdr_bloom_{bright,blur}_fs.zig`, `eye_adaptation.zig`, and
`renderer.zig` shows why Outfirst Trails still has a subtle "digital game" sheen despite strong sky/water/flora:

1. **Identity below `0.72`:** `filmicToneMap` (`hdr_composite_fs.zig:35-60`) returns `vec3(r, g, b)` untouched for
   every pixel with `peak <= 0.72`, and only applies a scalar peak-Reinhard shoulder above `0.72`. Midtone greens,
   blues, and bark stay in raw digital RGB with zero film dye density, zero shadow toe, and zero channel crosstalk.
2. **Unused intermediate blur buffer (`bloom_b_rt`):** Pass 6 (`renderer.zig:4836-4862`) already allocates two half-res
   `.rgba16_float` targets (`bloom_a_rt` and `bloom_b_rt`) and runs 2 separable Gaussian passes. Right now `bloom_b_rt`
   is discarded after pass 2 — meaning a **tight high-energy red-orange film halation lobe** vs. a **wide soft optical
   diffusion/bloom veil** can coexist with **zero extra VRAM and zero extra render passes**.
3. **Clean UI separation:** Pass 7 (`hdr_composite_fs`) runs strictly before Pass 7b (`hiker_outline`) and Pass 8
   (2D HUD/hotbar/text). We can push 35mm/70mm celluloid color, halation, grain, and lens optics aggressively on the
   3D world while keeping UI, reticle, text, and hiker silhouette 100% razor-sharp.

### 6.2 Brainstorm of Approaches (Including Rejected Paths)

| Axis | Considered Options | Verdict & Why |
|---|---|---|
| **1. Core Tone Curve & Color Formation** | **(a)** Keep current scalar peak knee (`hdr_composite_fs.zig`).<br>**(b)** Standard ACES Filmic (Narkowicz/Hill RRT+ODT).<br>**(c)** 3D LUT `.cube` texture asset baked offline.<br>**(d)** **Pure analytic 2-stage Photochemical Film Pipeline (`shaders/film_look.zig`)**: working-space stop calibration → AgX-style spectral inset matrix → subtractive CMY dye density (deepening saturated colors like real emulsion instead of digital neon) → per-channel Hurter–Driffield S-curve (velvety lifted shadow toe + tactile midtone contrast + staggered creamy highlight roll-off) → outset/print matrix + time-of-day/Purkinje night balance. | **Reject (a):** too digital/Minecraft-neon.<br>**Reject (b):** harsh cyan clipping and the generic "every UE5 game" look.<br>**Reject (c):** adds binary texture asset bloat, breaks zero-texture/live-parametric tuning, harder to blend smoothly between day/sunset/night/storm.<br>**Prefer (d):** zero textures, ~25 pure ALU ops (~0.1 ms on mobile), mathematically smooth HDR roll-off, supports multiple live film stocks via `/film`, and produces an unmistakable analog cinema signature. |
| **2. Halation & Optical Diffusion** | **(a)** Standard single neutral Gaussian bloom.<br>**(b)** Separate full-res halation pass.<br>**(c)** **Dual-lobe zero-extra-RT halation + Black Pro-Mist diffusion**: extract tight crimson-amber emulsion bounce (`rgb = (1.0, 0.22, 0.04)`) from intense specular/sky-gap/fire/lightning edges (using tight pass-1 `bloom_b_rt` or dedicated bright-core threshold) layered with a subtle Black Pro-Mist soft highlight wrap from wide `bloom_a_rt`. | **Reject (a):** misses the #1 visual signature of real 35mm film.<br>**Reject (b):** extra full-res pass costs mobile bandwidth.<br>**Prefer (c):** genuine Kodak Vision3 / Cinestill ruby-amber halation around pine-needle sky gaps, campfires, water glints, and lightning bolts at near-zero cost. |
| **3. Film Grain** | **(a)** No grain (pure clean digital).<br>**(b)** Uniform 60 Hz white noise.<br>**(c)** **Luminance-shaped, 24 fps cadence, adaptive-ISO organic dye-cloud grain**: strongest in midtones/upper-shadows (fading cleanly to 0 in deep blacks and blown highlights), slightly chromatic R/G/B silver-halide variation, ~1.5 px organic clump scale, quantized to `24 fps` projector cadence, and auto-scaling from fine 50D daylight grain to richer 500T night/storm grain. | **Reject (b):** looks like ugly TV static.<br>**Prefer (c):** breathes like projected celluloid rather than digital noise; configurable intensity (and cleanly toggleable). |
| **4. Lens Optics** | **(a)** Pinhole-perfect digital camera.<br>**(b)** Heavy fisheye / full-screen blur / chromatic aberration.<br>**(c)** **Restrained vintage 35mm glass**: natural `cos^4` optical vignette (10–16% corner falloff), **edge-only** lateral R/B chromatic aberration (0% in the center 55% so crosshair/twigs/text stay razor-sharp, 0.6–1.4 px fringe at extreme edges), plus subtle warm/cool lens flare coupling. | **Reject (b):** hurts gameplay readability and induces motion sickness.<br>**Prefer (c):** authentic camera presence with zero center sharpness loss; CA taps auto-skip on `minimal` quality tier. |
| **5. Cinema Framing** | **(a)** Full 16:9 gameplay viewport.<br>**(b)** Always-on 2.39:1 anamorphic black bars.<br>**(c)** Full 16:9 by default, with optional toggleable cinema framing (or pure 16:9 only). | Open decision for Simon (see Q3 below). |
| **6. Film Stocks & Experimentation Lab** | Single hard-coded look vs. **live `/film <stock>` switcher + 6-way contact-sheet visual audit (`audit_film_look.script`)**:<br>- `kodak2383` (proposed default: 70mm alpine wilderness, deep botanical greens, creamy highlights, cool-slate toe, warm amber sunset/fire, tasteful halation)<br>- `cinestill800t` (pushed-to-the-limit 35mm tungsten: fierce crimson halation, cool cyan shadows, bold 24 fps grain, edge CA)<br>- `fuji_velvia` (painterly Ghibli/National-Geographic slide film: jewel turquoise water, lush deep emerald, glowing magenta-coral sunset)<br>- `kodachrome70s` (vintage 1970s National Park 16mm: warm ochre whites, lifted dusty cedar shadows, coarse organic grain)<br>- `bleach_bypass` (gritty survival 70mm silver-retention: stark contrast, desaturated mossy greens, dark brooding storms)<br>- `digital` (baseline reference for instant A/B comparison) | **Prefer live `/film` lab + contact sheet:** lets Simon compare all looks side by side on the exact same Emerald Valley noon, sunset, woods, storm, and campfire frames and pick or blend the winner! |

### 6.3 Proposed Architecture (`examples/cubyz/`) — Full Scene-Referred Linear-Light HDR + Film Pipeline

1. **True Scene-Referred Linear-Light Rendering (0.00 ms extra GPU cost!):**
   - **Hardware sRGB Texture Decode (`renderer.zig:949`):** switch `block_atlas` from `.rgba8_unorm` to
     `.rgba8_unorm_srgb` (already natively supported in `src/wgpu_vulkan.zig` and `src/bridge.zig`), giving free
     fixed-function sRGB→linear decode on every texture tap across terrain, trunks, water, entities, and held items.
   - **Linear-Light Mipmaps (`texture_levels.zig`):** average mip levels `1..4` in physical linear light
     (`srgbToLinear` → alpha-weighted mean → `linearToSrgb`, leaving level 0 bit-identical), eliminating muddy grey
     mipmap darkening on distant pine needles, bark, and meadows.
   - **Linearized CPU Palettes & Tints:** linearize procedural flora blade/petal/bough colors (`flora_overlay.zig`),
     biome tint multipliers (`land_shader.zig` / `growth_tone.zig`), untextured solid entity tints (`entities_fx.zig`),
     and `bounced_light` albedo/sky terms (removing the legacy gamma `sqrt` workaround in `shaders/bounced_light.zig`
     so F7 ray-traced GI adds directly in true linear light!).
   - **Calibrated Linear-Radiance Atmosphere, Lighting, Fog, Water & Particles:** re-calibrate `evaluateAtmosphere`,
     `applyWeatherToAtmosphere`, `sky_dome_fs.zig`, `water_fx.zig`, `distance_fog.zig`, `god_rays_fs.zig`, and
     `weather_particle_vs.zig` into real physical stops (`hdr_scene_rt`, `bloom_a_rt`, `bloom_b_rt`, `god_rays_rt` are
     already `.rgba16_float`, giving 10+ stops of dynamic range for blazing suns, lightning, embers, and deep shade).
2. **True Photochemical Film Emulsion & Optics (`shaders/film_look.zig` + `shaders/hdr_composite_fs{_io}.zig`):**
   - **Zero-extra-VRAM dual-lobe bloom + halation:** bind pass-1 tight blur (`bloom_b_rt`) for crisp **red-orange
     35mm film halation** (`rgb = (1.0, 0.22, 0.04)`) and pass-2 wide blur (`bloom_a_rt`) for **Black Pro-Mist**
     optical diffusion — both convolved in true physical linear light!
   - **Pure analytic `shaders/film_look.zig` (~25 ALU ops, zero textures):** linear exposure → AgX-style spectral
     inset matrix → subtractive CMY dye density → `log2` stop mapping (`-10..+6.5 EV`) → per-channel Hurter–Driffield
     S-curve (velvety lifted cool-slate toe + tactile midtones + creamy Kodak 2383 shoulder) → outset/print matrix →
     scotopic night Purkinje shift → `cos^4` vignette + edge-only lateral CA + 24 fps adaptive-ISO organic dye-cloud
     grain → **exact IEC 61966-2-1 linear → sRGB OETF** into the unorm swapchain (keeping Pass 7b `hiker_outline` and
     Pass 8 HUD/UI 100% untouched and razor-sharp).
3. **Live Film Stock Lab & Contact-Sheet Audit:**
   - Slash command `/film <alpine70mm|kodak2383|cinestill|velvia|kodachrome|bleach|digital>` +
     `/film strength <0..2>` in `world_sim.zig` and `renderer.zig`.
   - `examples/cubyz/audit_film_look.script` comparing `alpine70mm` (our A+C hero default) across noon, golden hour,
     woods, twilight storm, and night campfire alongside a stock contact sheet (`digital`, `alpine70mm`, `cinestill`,
     `velvia`, `kodachrome`, `bleach`).

### 6.4 Decisions & Open Questions (Decided One at a Time with Simon)

1. **Q1 — Primary Hero Film Aesthetic (LOCKED: Mix of A + C → `alpine70mm`):**
   - Combines **C's lush painterly slide-film color richness** (jewel-toned subtractive alpine greens & glacier
     turquoise water, molten coral-gold sunsets, luminous Black Pro-Mist atmospheric highlight wrap, clean far-woods
     readability) with **A's unmistakable 35mm/70mm celluloid soul** (AgX spectral crosstalk, subtractive CMY dye
     density, creamy Kodak 2383 warm highlight roll-off, velvety lifted cool-slate shadow toe, ruby-amber film
     halation around pine-needle sky gaps/campfires/lightning, subtle 24 fps adaptive-ISO celluloid grain, and
     restrained edge lens character).
   - Still includes live `/film <alpine70mm|kodak2383|cinestill|velvia|kodachrome|bleach|digital>` +
     `/film strength <0..2>` so Simon can A/B compare and push the film look even harder on demand.
2. **Q2 — Working-Space Color Calibration Depth (LOCKED: B — Full Scene-Referred Linear-Light HDR Pipeline):**
   - True physical linear-light rendering across the entire 3D pipeline (`.rgba8_unorm_srgb` hardware decode for
     `block_atlas`, linear-light mipmaps in `texture_levels.zig`, linear palettes/tints/atmosphere/fog/water/bloom/GI,
     removing the legacy `sqrt` workaround in `shaders/bounced_light.zig`, ending with true linear-to-film emulsion +
     IEC sRGB OETF in `hdr_composite_fs.zig`). **Zero runtime GPU overhead** (~0.00 ms decode, same `.rgba16_float`
     targets) and 100% future-proof for every lighting/PBR/water/GI feature to come.
3. **Q3 — Camera Optics & Cinema Framing (LOCKED: A — Full 16:9 + Whisper-Subtle 70mm Optics):**
   - Full 16:9 gameplay canvas (zero letterbox bars).
   - 90% of the unmistakable "subtly special" film feel comes from **true linear-light contrast, subtractive CMY dye
     density, AgX-2383/Velvia highlight & toe roll-off, refined crimson-amber halation, Black Pro-Mist highlight wrap,
     and gentle `~10%` `cos^4` corner vignette** — visual upgrades nobody wants to turn off.
   - Tactile analog texture stays **whisper-subtle** in default `alpine70mm`: ultra-fine 70mm-scale 24 fps
     adaptive-ISO silk grain (`~0.008` day / `~0.018` deep night, zero in deep blacks/blown whites) and ultra-delicate
     extreme-edge-only lateral CA (`0.0 px` across inner 70%, `~0.45 px` max at corners, auto-skipped on `minimal`
     tier). Experimental stocks (`cinestill`, `kodachrome`, `bleach`) and `/film strength <0..2>` remain available for
     pushing artifacts harder on demand.
4. **Q4 — Scope & Branch Timing (LOCKED: A — Commit/Push Waves 4–6 First, Then Branch Wave 7):**
   - Commit and push `neon2_water_magic_scaler` + post READY on `messageboard.md`, then branch
     `neon2_linear_film_tonemap` cleanly on top for Wave 7.

### 6.5 Implementation Journal (Branch `neon2_linear_film_tonemap`, off `4dd094e1`)

- **Core Film Emulsion Science (`examples/cubyz/shaders/film_look.zig`):**
  - Exact IEC 61966-2-1 sRGB <-> linear Rec.709 EOTF/OETF helpers shared across host and GPU shaders.
  - Pure analytic Troy Sobotka Rec.709 AgX 16.5-stop formation curve (`-10..+6.5 EV` log2 mapping, inset/outset matrices,
    6th-order sigmoid) plus subtractive CMY dye density, split-toning, night Purkinje rod shift, natural `cos^4` optical
    vignette, and 24 fps 1.5 px luminance-bell-curve dye-cloud grain (zero in deep blacks and blown highlights).
  - Smooth auto-ISO night lift (`+0.22 EV` below `day_brightness = 0.50`) so starlit/campfire scenes breathe with rich
    shadow detail while noon alpine foliage stays jewel-toned and velvety.
  - 7 calibrated `FilmProfile` stocks selectable live via `/film <alpine70mm|kodak2383|cinestill|velvia|kodachrome|bleach|digital>`
    and `/film strength <0..2>` (`world_sim.zig`, `renderer.zig`, `cubyz.zig`).
- **Full Scene-Referred Linear-Light HDR Pipeline (0.00 ms extra GPU cost):**
  - `renderer.zig`: `BlockTextureArray.initFromLayers` switched to `.rgba8_unorm_srgb` for free hardware sRGB->linear
    decode across terrain, trunks, water, entities, and held items; `BlockTextureArray.lightColors` decodes via exact
    `film_look.srgbToLinearChannel`; `evaluateAtmosphere`, `applyWeatherToAtmosphere`, underwater fog, clustered firelights
    (decoded & scaled `2.1x` in-place so direct shaders and F7 ray-traced bounced GI share identical physical radiance),
    bloom bright-pass (`1.08, 0.44`), god rays, and lens flares all calibrated to linear Rec.709 stops.
  - `texture_levels.zig`: linear-light alpha-weighted mipmaps for levels `1..4` (level 0 bit-identical), eliminating muddy
    gamma mipmap darkening on distant pine needles and meadow grass.
  - `shaders/entity_box_vs.zig` & `shaders/flora_frond_vs.zig`: decode untextured solid entity and procedural flora
    palettes to linear while preserving linear `growth_tone` tint multipliers on textured falling-tree boxes.
  - `shaders/daylight.zig`, `shaders/bounced_light.zig`, `bounced_light_sources.zig`: calibrated linear Rec.709 sky/sun/moon
    irradiance (`without_sky=0.14`, `whole_sky=0.62`, `sun=1.85`, `moon=0.42`), removing legacy gamma squaring and `sqrt`
    from F7 bounced GI so indirect bounces accumulate purely in linear light.
  - `shaders/{land_shader,flora_frond_fs,trunk_cyl_fs,entity_shader,sky_dome_fs,water_fx,chunk_transparent_dual_fs,chunk_transparent_alpha_fs,weather_particle_vs}.zig`:
    calibrated linear AO, face shading, torch lighting, rain wetness darkening (`1.0 - 0.44 * wet`), snow frost, and HDR
    emissives (fireflies, embers, forked lightning, sun/moon specular glints).
- **Whisper-Subtle 70mm Optics & Dual-Radius Halation (`shaders/hdr_composite_fs{_io}.zig`):**
  - Extreme-edge-only lateral R/B CA (`0.0 px` inner 70%, `0.45 px` corners in `alpine70mm`; auto-skipped on `minimal`).
  - Dual-radius crimson-amber emulsion halation (tight `+-2.4 px` rotated diamond + wide bloom lobe injected in linear
    light BEFORE AgX) paired with linear Black Pro-Mist soft highlight wrap.
  - Pass 7b (`hiker_outline`) and Pass 8 (2D HUD/UI/text) run strictly after Pass 7 and remain 100% razor-sharp.
- **2nd Visual Tuning Pass & 8-Shot Headless Audit (`examples/cubyz/audit_film_look.script`):**
  - Tightened golden-hour horizon haze/sun-glow/god-rays and deepened `sky_dome_fs` `low_fire` + `FilmProfile` daylight
    exposure/contrast so sunlit silhouettes read crisply against molten coral-gold sunsets without fog washout.
  - Audited all 8 shots (`816/816` frames, `0` Vulkan validation errors): noon `alpine70mm` vs `digital` A/B, golden-hour
    4-stock contact sheet (`alpine70mm`, `cinestill`, `velvia`, `kodachrome`), alpine storm forked lightning with warm
    halation, and starry night campfire with spiraling embers and cool Purkinje moonlit shadows.




