//! examples/cubyz/shaders/sky_dome_fs.zig - almost-realistic Rayleigh/Mie alpine sky, 3D volumetric
//! cumulus clouds (6-8 blue-noise-jittered raymarch steps + Beer-Powder sunset lighting), feathery high
//! cirrus alpenglow, detailed alpine Moon with lunar maria & 22-deg ice halo, pinpoint cubemap starfield,
//! oblique Milky Way, and subtle northern Aurora Borealis.
//!
//! Signed `.rgba16_float` `out_color.a` contract shared with `god_rays_fs.zig` & `hdr_composite_fs.zig`:
//!   - Above horizon: negative sky transmittance (`-10.0 * cloud_pass`, `-12.0` on sun/moon disc);
//!   - Below horizon: positive linear distance to unloaded far valley floor (`+2.0 .. +1024.0 m`);
//!   - Underwater: `0.0`.
//! Terrain, entities, and water write strictly positive hit distances, so one `.rgba16_float` channel
//! drives BOTH 3D shadow-map volumetric raymarching AND 3D cloud-break crepuscular god rays with zero
//! extra render targets.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const exp = zm.exp;
const floor = zm.floor;
const fract = zm.fract;
const pow = zm.pow;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const vec2 = zm.vec2;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const distance_fog = @import("distance_fog.zig");
const shader_io = @import("sky_dome_fs_io.zig");
const shader_externs = @import("sky_dome_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

/// Normalized spherical planet radius and cumulus cloud slab heights so clouds curve cleanly to the horizon.
const cloud_planet_radius: f32 = 50.0;
const cloud_base_height: f32 = 1.65;
const cloud_top_height: f32 = 2.95;
const cirrus_shell_height: f32 = 4.60;
/// Horizontal world-to-noise scale for alpine cumulus banks and wind drift speeds (`units / s`).
const cloud_uv_scale: f32 = 0.21;
const cloud_wind_speed_x: f32 = 0.016;
const cloud_wind_speed_y: f32 = 0.007;
/// Extinction coefficient per normalized slab unit and hard upper cap on volumetric cloud march steps.
const cloud_extinction_k: f32 = 1.85;
const max_cloud_march_steps: u32 = 8;
/// Base negative-alpha magnitude for clear sky (`-10.0`) and extra boost (`-2.0`) on the solar/lunar disc.
const sky_mask_clear: f32 = 10.0;
const sky_mask_disc_boost: f32 = 2.0;
/// Cosine threshold of the visible solar disc (~1.8 deg) and alpine Moon (~3.0 deg supermoon).
const sun_disc_cos: f32 = 0.99948;
const moon_disc_cos: f32 = 0.99865;
/// Cosine and angular Gaussian width of the 22-degree cold-air lunar ice-crystal halo ring.
const lunar_halo_22_cos: f32 = 0.9272;
const lunar_halo_22_width: f32 = 0.017;
/// Dominant-face cubemap grid resolutions for bright hero stars and dense faint alpine stars.
const star_grid_hero: f32 = 128.0;
const star_grid_dense: f32 = 240.0;

fn mix(a: f32, b: f32, t: f32) f32 {
    return a + (b - a) * t;
}

/// Hermite smoothstep supporting both increasing (`edge0 < edge1`) and decreasing (`edge0 > edge1`) edges.
fn smoothstep(edge0: f32, edge1: f32, x: f32) f32 {
    const span: f32 = edge1 - edge0;
    const denom: f32 = if (@abs(span) < 1.0e-5) (if (span < 0.0) -1.0e-5 else 1.0e-5) else span;
    const t: f32 = clamp01((x - edge0) / denom);
    return t * t * (3.0 - 2.0 * t);
}

/// Interleaved gradient noise (Jorge Jimenez) - blue-noise-like screen dither hiding low cloud march counts.
fn interleavedNoise(px: f32, py: f32) f32 {
    return fract(52.9829189 * fract(px * 0.06711056 + py * 0.00583715));
}

/// Henyey-Greenstein scattering phase function normalized so isotropic (`g = 0`) equals `1.0`.
fn hgPhase(cos_theta: f32, g: f32) f32 {
    const g2: f32 = g * g;
    const denom: f32 = @max(1.0 + g2 - 2.0 * g * cos_theta, 0.04);
    return (1.0 - g2) / (denom * sqrt(denom));
}

fn hash21(p_in: Vec2) f32 {
    const p: Vec2 = vec2(fract(p_in[0] * 127.1 + 3.17), fract(p_in[1] * 311.7 + 7.43));
    const d: f32 = p[0] * (p[0] + 19.19) + p[1] * (p[1] + 19.19);
    return fract((p[0] + d) * (p[1] + d));
}

fn hash22(p_in: Vec2) Vec2 {
    const h0: f32 = hash21(p_in);
    const h1: f32 = hash21(vec2(p_in[0] + 37.2, p_in[1] + 17.9));
    return vec2(h0, h1);
}

/// Smooth 2D value noise with cubic Hermite interpolation (shared by clouds, lunar maria, Milky Way, and aurora).
fn valueNoise2D(p: Vec2) f32 {
    const i: Vec2 = vec2(floor(p[0]), floor(p[1]));
    const f: Vec2 = vec2(p[0] - i[0], p[1] - i[1]);
    const ux: f32 = f[0] * f[0] * (3.0 - 2.0 * f[0]);
    const uy: f32 = f[1] * f[1] * (3.0 - 2.0 * f[1]);
    const a: f32 = hash21(i);
    const b: f32 = hash21(vec2(i[0] + 1.0, i[1]));
    const c: f32 = hash21(vec2(i[0], i[1] + 1.0));
    const d: f32 = hash21(vec2(i[0] + 1.0, i[1] + 1.0));
    return mix(mix(a, b, ux), mix(c, d, ux), uy);
}

/// 3-octave rotated fractional Brownian motion (eliminates axis-aligned cloud grid artifacts completely).
fn fbm3(p_in: Vec2) f32 {
    const n0: f32 = valueNoise2D(p_in);
    const p1: Vec2 = vec2(
        (p_in[0] * 0.80 - p_in[1] * 0.60) * 2.04 + 13.7,
        (p_in[0] * 0.60 + p_in[1] * 0.80) * 2.04 + 7.3,
    );
    const n1: f32 = valueNoise2D(p1);
    const p2: Vec2 = vec2(
        (p1[0] * 0.80 - p1[1] * 0.60) * 2.08 - 5.1,
        (p1[0] * 0.60 + p1[1] * 0.80) * 2.08 + 19.4,
    );
    const n2: f32 = valueNoise2D(p2);
    return n0 * 0.56 + n1 * 0.30 + n2 * 0.14;
}

/// Distance along a unit view ray of elevation `elev` to a concentric atmospheric shell at altitude `shell_h`.
fn shellDist(elev: f32, shell_h: f32) f32 {
    const r_e: f32 = cloud_planet_radius * elev;
    return sqrt(r_e * r_e + 2.0 * cloud_planet_radius * shell_h + shell_h * shell_h) - r_e;
}

/// Evaluate sculpted 3D alpine cumulus density at horizontal cloud coordinates `(cx, cy)` and slab height `h_frac`
/// (`0` = flat cloud base, `1` = puffy cauliflower tops).
fn sampleCumulusDensity(cx: f32, cy: f32, h_frac: f32, coverage: f32) f32 {
    // Classic cumulus profile: crisp flat base, rounded cauliflower top that narrows with altitude.
    const base_round: f32 = smoothstep(0.0, 0.20, h_frac);
    const top_round: f32 = smoothstep(1.0, 0.48, h_frac);
    const height_env: f32 = base_round * top_round;
    if (height_env <= 0.005) {
        return 0.0;
    }
    // Slight wind shear tilts cumulus towers gracefully as they rise through the slab.
    const shear_x: f32 = cx + h_frac * 0.24;
    const shear_y: f32 = cy + h_frac * 0.10;
    const macro_n: f32 = fbm3(vec2(shear_x, shear_y));
    const billow_n: f32 = valueNoise2D(vec2(shear_x * 2.95 + h_frac * 1.9 + 4.3, shear_y * 2.95 - h_frac * 1.5 + 2.1));
    const billow_hi: f32 = valueNoise2D(vec2(shear_x * 6.4 - h_frac * 2.6 + 9.7, shear_y * 6.4 + h_frac * 2.2 - 3.4));
    const anvil_taper: f32 = mix(0.88, 1.08, coverage);
    const base_shape: f32 = (macro_n * 0.76 + billow_n * 0.16 + billow_hi * 0.08) * height_env * anvil_taper;
    const thresh: f32 = mix(0.57, 0.24, clamp01(coverage));
    const erosion: f32 = (1.0 - billow_n) * (0.14 + 0.14 * h_frac) + (1.0 - billow_hi) * (0.06 + 0.08 * h_frac);
    return clamp01((base_shape - thresh - erosion) * 3.8);
}

/// Project unit direction `dir` onto its dominant cube face `(u, v, face_seed)` so star cells are uniform squares
/// everywhere on the celestial sphere with zero horizon stretching. Single-return control flow avoids a dead SPIR-V
/// selection-merge tail that WebGPU's Tint compiler flags as unreachable WGSL.
fn cubeFaceUv(dir: Vec3) Vec3 {
    const ax: f32 = @abs(dir[0]);
    const ay: f32 = @abs(dir[1]);
    const az: f32 = @abs(dir[2]);
    var u: f32 = 0.0;
    var v: f32 = 0.0;
    var face: f32 = 1.0;
    if (ax >= ay and ax >= az) {
        const inv: f32 = 1.0 / @max(ax, 1.0e-5);
        u = dir[1] * inv;
        v = dir[2] * inv;
        face = if (dir[0] >= 0.0) 1.0 else 2.0;
    } else if (ay >= ax and ay >= az) {
        const inv: f32 = 1.0 / @max(ay, 1.0e-5);
        u = dir[0] * inv;
        v = dir[2] * inv;
        face = if (dir[1] >= 0.0) 3.0 else 4.0;
    } else {
        const inv: f32 = 1.0 / @max(az, 1.0e-5);
        u = dir[0] * inv;
        v = dir[1] * inv;
        face = if (dir[2] >= 0.0) 5.0 else 6.0;
    }
    return vec3(u, v, face);
}

/// Evaluate one pinpoint circular star tier on the distortion-free cubemap grid.
fn starLayer(
    face_uv: Vec3,
    grid_res: f32,
    prob_thresh: f32,
    spot_sharpness: f32,
    time_sec: f32,
) Vec3 {
    const gx: f32 = face_uv[0] * grid_res + face_uv[2] * 73.0;
    const gy: f32 = face_uv[1] * grid_res - face_uv[2] * 41.0;
    const cell: Vec2 = vec2(floor(gx), floor(gy));
    const local: Vec2 = vec2(gx - cell[0], gy - cell[1]);
    const h: f32 = hash21(cell);
    if (h < prob_thresh) {
        return vec3(0.0, 0.0, 0.0);
    }
    const jitter: Vec2 = hash22(vec2(cell[0] + 19.3, cell[1] + 53.7));
    const cx: f32 = 0.22 + 0.56 * jitter[0];
    const cy: f32 = 0.22 + 0.56 * jitter[1];
    const dx: f32 = local[0] - cx;
    const dy: f32 = local[1] - cy;
    const d2: f32 = dx * dx + dy * dy;
    const core: f32 = exp(-d2 * spot_sharpness);
    if (core < 0.004) {
        return vec3(0.0, 0.0, 0.0);
    }
    const rank: f32 = clamp01((h - prob_thresh) / @max(1.0 - prob_thresh, 1.0e-4));
    const twinkle: f32 = 0.78 + 0.22 * sinRad(time_sec * (1.6 + 2.8 * fract(h * 97.1)) + h * 62.8);
    const mag: f32 = (0.35 + 1.25 * rank * rank) * core * twinkle;
    const temp: f32 = fract(h * 419.3);
    const tint_r: f32 = mix(0.78, 1.22, temp);
    const tint_g: f32 = mix(0.88, 1.02, temp * 0.6 + 0.2);
    const tint_b: f32 = mix(1.32, 0.76, temp);
    return vec3(mag * tint_r, mag * tint_g, mag * tint_b);
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const raw: Vec = io_in.ray_dir;
    const inv_len: f32 = 1.0 / @max(sqrt(raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]), 1.0e-5);
    const dir: Vec3 = vec3(raw[0] * inv_len, raw[1] * inv_len, raw[2] * inv_len);
    const sun_dir: Vec3 = vec3(io_in.u.sun_dir[0], io_in.u.sun_dir[1], io_in.u.sun_dir[2]);
    const moon_dir: Vec3 = vec3(-sun_dir[0], -sun_dir[1], -sun_dir[2]);

    const elev: f32 = dir[2];
    const time_sec: f32 = io_in.u.params[0];
    const day_bright: f32 = io_in.u.params[1];
    const sunset_amt: f32 = io_in.u.params[2];
    const sun_glow_strength: f32 = io_in.u.params[3];
    const mist_density: f32 = io_in.u.zenith_color[3];
    const mist_falloff_inv_m: f32 = io_in.u.ground_color[3];
    const is_underwater: bool = io_in.u.fog_range[3] > 0.5;
    const cloud_steps_f: f32 = io_in.u.cloud_params[2];
    const cloud_coverage: f32 = io_in.u.cloud_params[3];

    // Gate stars, Milky Way, Moon, and Aurora cleanly by true solar altitude so dawn & golden hour never show stars.
    const night_amt: f32 = smoothstep(0.03, -0.20, sun_dir[2]);
    const moon_up_amt: f32 = smoothstep(-0.04, 0.14, moon_dir[2]) * smoothstep(0.06, -0.14, sun_dir[2]);

    var col_r: f32 = io_in.u.horizon_color[0];
    var col_g: f32 = io_in.u.horizon_color[1];
    var col_b: f32 = io_in.u.horizon_color[2];

    const glow_share: f32 = if (is_underwater) 0.0 else 1.0;
    var out_alpha: f32 = 0.0;
    var sky_mask: f32 = if (is_underwater) 0.0 else sky_mask_clear;

    const sun_cos_signed: f32 = dir[0] * sun_dir[0] + dir[1] * sun_dir[1] + dir[2] * sun_dir[2];
    const sun_cos: f32 = clamp01(sun_cos_signed);
    const moon_cos: f32 = clamp01(dir[0] * moon_dir[0] + dir[1] * moon_dir[1] + dir[2] * moon_dir[2]);

    if (elev >= 0.0) {
        // Physical optical-airmass Rayleigh + ozone twilight gradient (deep sapphire zenith -> turquoise-gold
        // mid-band -> luminous apricot-coral sunward sunset horizon; never olive or flat pink).
        const up_t: f32 = pow(clamp01(elev), 0.36);
        col_r = mix(io_in.u.horizon_color[0], io_in.u.zenith_color[0], up_t);
        col_g = mix(io_in.u.horizon_color[1], io_in.u.zenith_color[1], up_t);
        col_b = mix(io_in.u.horizon_color[2], io_in.u.zenith_color[2], up_t);

        if (sunset_amt > 0.01 and !is_underwater) {
            const sun_h_len: f32 = @max(sqrt(sun_dir[0] * sun_dir[0] + sun_dir[1] * sun_dir[1]), 1.0e-4);
            const dir_h_len: f32 = @max(sqrt(dir[0] * dir[0] + dir[1] * dir[1]), 1.0e-4);
            const az_cos: f32 = (dir[0] * sun_dir[0] + dir[1] * sun_dir[1]) / (sun_h_len * dir_h_len);
            const toward_band: f32 = smoothstep(-0.20, 0.96, az_cos);
            const away_band: f32 = smoothstep(0.20, -0.88, az_cos);
            // Fade directional sky color cleanly to zero right at `elev == 0` so far fogged mountains match seamlessly.
            const above_seam: f32 = smoothstep(0.0, 0.055, elev);

            // Molten crimson-apricot low sunset band + golden mid-sky + subtle ozone cerulean-turquoise transition.
            const low_fire: f32 = exp(-elev * 7.2) * sunset_amt * above_seam;
            const mid_gold: f32 = exp(-elev * 2.8) * sunset_amt * above_seam;
            const ozone_band: f32 = exp(-((elev - 0.22) / 0.14) * ((elev - 0.22) / 0.14)) * sunset_amt;

            col_r += low_fire * toward_band * 0.86 + mid_gold * toward_band * 0.18;
            col_g += low_fire * toward_band * 0.19 + mid_gold * toward_band * 0.05 + ozone_band * 0.04;
            col_b += low_fire * toward_band * 0.010 + ozone_band * 0.16 + mid_gold * (1.0 - toward_band) * 0.08;

            // Opposite horizon: painterly rose-violet Belt of Venus twilight arch above cool indigo Earth shadow.
            const belt: f32 = exp(-((elev - 0.12) / 0.09) * ((elev - 0.12) / 0.09)) * away_band * sunset_amt;
            const earth_shadow: f32 = exp(-elev * 14.0) * away_band * sunset_amt * above_seam;
            col_r = col_r * (1.0 - earth_shadow * 0.36) + belt * 0.12;
            col_g = col_g * (1.0 - earth_shadow * 0.38) + belt * 0.032;
            col_b = col_b * (1.0 - earth_shadow * 0.18) + belt * 0.17;
        }
    } else {
        // Below the horizon, match the exact shared distance + valley mist of the distant unloaded landscape.
        const eye_rel_z: f32 = io_in.u.fog_range[2];
        const ground_distance_m: f32 = @max(eye_rel_z, 1.0) / @max(-elev, 1.0e-4);
        const haze: f32 = distance_fog.combinedFog(
            ground_distance_m,
            io_in.u.fog_range[0],
            io_in.u.fog_range[1],
            eye_rel_z,
            0.0,
            mist_density,
            mist_falloff_inv_m,
            dir[0] * ground_distance_m,
            dir[1] * ground_distance_m,
            time_sec,
        );
        const down_t: f32 = clamp01(-elev * 2.5) * (1.0 - haze);
        col_r = mix(io_in.u.horizon_color[0], io_in.u.ground_color[0], down_t);
        col_g = mix(io_in.u.horizon_color[1], io_in.u.ground_color[1], down_t);
        col_b = mix(io_in.u.horizon_color[2], io_in.u.ground_color[2], down_t);
        sky_mask = 0.0;
        out_alpha = clamp(ground_distance_m, 2.0, 1024.0);
    }

    // Two-lobe Mie atmospheric halo around sun and moon (matches terrain/water fog glow identically).
    const halo: Vec3 = distance_fog.hazeGlow(dir, io_in.u.sun_dir, sun_glow_strength);
    col_r += halo[0] * glow_share;
    col_g += halo[1] * glow_share;
    col_b += halo[2] * glow_share;

    // Blazing linear HDR Solar Disc with warm limb darkening + luminous forward-scattered aureole.
    const sun_above: f32 = smoothstep(-0.08, 0.04, sun_dir[2]);
    if (sun_above > 0.005 and !is_underwater and elev > -0.04) {
        const horizon_clip: f32 = smoothstep(-0.02, 0.015, elev);
        const disc_edge: f32 = smoothstep(sun_disc_cos - 0.00024, sun_disc_cos + 0.00018, sun_cos);
        const disc_core: f32 = smoothstep(sun_disc_cos, 0.99993, sun_cos);
        const corona: f32 = pow(sun_cos, 130.0) * (1.55 + 2.40 * sunset_amt) +
            pow(sun_cos, 22.0) * (0.14 + 0.42 * sunset_amt);
        const disc_warm: f32 = mix(0.95, 0.40, sunset_amt * 0.80);
        const disc_cool: f32 = mix(0.84, 0.09, sunset_amt * 0.90);
        const sun_r: f32 = (disc_edge * (8.5 + 7.5 * disc_core) + corona * 1.65) * sun_above * horizon_clip;
        const sun_g: f32 = (disc_edge * (7.5 + 6.5 * disc_core) * disc_warm + corona * 0.70) * sun_above * horizon_clip;
        const sun_b: f32 = (disc_edge * (6.2 + 5.2 * disc_core) * disc_cool + corona * 0.22) * sun_above * horizon_clip;
        col_r += sun_r;
        col_g += sun_g;
        col_b += sun_b;
        if (elev >= 0.0) {
            sky_mask += disc_edge * sun_above * horizon_clip * sky_mask_disc_boost;
        }
    }

    // Crisp pinpoint cubemap stars + oblique Milky Way + gentle northern Aurora Borealis (night only!).
    if (night_amt > 0.01 and elev > 0.015 and !is_underwater) {
        const sky_fade: f32 = smoothstep(0.015, 0.24, elev) * night_amt;
        const moon_wash: f32 = 1.0 - 0.62 * pow(moon_cos, 10.0) * moon_up_amt;

        const face_uv: Vec3 = cubeFaceUv(dir);
        const stars_hero: Vec3 = starLayer(face_uv, star_grid_hero, 0.986, 62.0, time_sec);
        const stars_dense: Vec3 = starLayer(face_uv, star_grid_dense, 0.974, 88.0, time_sec + 11.3);
        const star_vis: f32 = sky_fade * moon_wash;
        col_r += (stars_hero[0] * 1.45 + stars_dense[0] * 0.34) * star_vis;
        col_g += (stars_hero[1] * 1.45 + stars_dense[1] * 0.34) * star_vis;
        col_b += (stars_hero[2] * 1.45 + stars_dense[2] * 0.34) * star_vis;

        // Oblique Milky Way river across the high alpine zenith.
        const mw_coord: f32 = dir[0] * 0.56 - dir[1] * 0.42 + dir[2] * 0.71;
        const mw_band: f32 = exp(-mw_coord * mw_coord * 11.5);
        if (mw_band > 0.01) {
            const mw_dust: f32 = fbm3(vec2(dir[0] * 6.5 + dir[2] * 4.0, dir[1] * 6.5 - dir[0] * 3.0));
            const mw_rift: f32 = smoothstep(0.30, 0.76, mw_dust);
            const mw_glow: f32 = mw_band * mw_rift * sky_fade * moon_wash * 0.042;
            col_r += mw_glow * 0.68;
            col_g += mw_glow * 0.82;
            col_b += mw_glow * 1.38;
        }

        // Subtle shimmering northern Aurora Borealis curtains above the mountain ridge (`dir.y > 0`).
        const north_band: f32 = smoothstep(0.05, 0.58, dir[1]) * smoothstep(0.06, 0.24, elev) *
            smoothstep(0.76, 0.34, elev);
        if (north_band > 0.01) {
            const aur_u: f32 = dir[0] / @max(dir[1] + 0.35, 0.25);
            const wave: f32 = sinRad(aur_u * 3.8 + time_sec * 0.22) * 0.5 +
                sinRad(aur_u * 8.2 - time_sec * 0.36 + 1.4) * 0.35;
            const ribbon_n: f32 = fbm3(vec2(aur_u * 2.4 + wave * 0.38, elev * 3.4 - time_sec * 0.055));
            const streaks: f32 = 0.60 + 0.40 * valueNoise2D(vec2(aur_u * 15.0 + wave * 1.4, time_sec * 0.16));
            const curtain: f32 = smoothstep(0.45, 0.80, ribbon_n) * streaks * north_band * night_amt;
            const alt_t: f32 = smoothstep(0.14, 0.50, elev);
            const aur_r: f32 = mix(0.025, 0.26, alt_t);
            const aur_g: f32 = mix(0.88, 0.10, alt_t);
            const aur_b: f32 = mix(0.32, 0.72, alt_t);
            col_r += curtain * aur_r * 0.38;
            col_g += curtain * aur_g * 0.38;
            col_b += curtain * aur_b * 0.38;
        }
    }

    // Showstopper Alpine Moon: detailed lunar maria seas, gentle 3D waxing-gibbous shading, corona & 22-deg ice halo.
    if (moon_up_amt > 0.01 and !is_underwater and elev > -0.02) {
        const horizon_clip: f32 = smoothstep(-0.015, 0.02, elev);
        const moon_edge: f32 = smoothstep(moon_disc_cos - 0.00022, moon_disc_cos + 0.00018, moon_cos);
        const m_ref: Vec3 = if (@abs(moon_dir[2]) < 0.92) vec3(0.0, 0.0, 1.0) else vec3(1.0, 0.0, 0.0);
        const mrx: f32 = m_ref[1] * moon_dir[2] - m_ref[2] * moon_dir[1];
        const mry: f32 = m_ref[2] * moon_dir[0] - m_ref[0] * moon_dir[2];
        const mrz: f32 = m_ref[0] * moon_dir[1] - m_ref[1] * moon_dir[0];
        const mr_inv: f32 = 1.0 / @max(sqrt(mrx * mrx + mry * mry + mrz * mrz), 1.0e-5);
        const m_right: Vec3 = vec3(mrx * mr_inv, mry * mr_inv, mrz * mr_inv);
        const m_up: Vec3 = vec3(
            moon_dir[1] * m_right[2] - moon_dir[2] * m_right[1],
            moon_dir[2] * m_right[0] - moon_dir[0] * m_right[2],
            moon_dir[0] * m_right[1] - moon_dir[1] * m_right[0],
        );
        const m_rad_sin: f32 = sqrt(@max(1.0 - moon_disc_cos * moon_disc_cos, 1.0e-6));
        const mx: f32 = (dir[0] * m_right[0] + dir[1] * m_right[1] + dir[2] * m_right[2]) / m_rad_sin;
        const my: f32 = (dir[0] * m_up[0] + dir[1] * m_up[1] + dir[2] * m_up[2]) / m_rad_sin;
        const mr2: f32 = clamp01(mx * mx + my * my);
        const mz: f32 = sqrt(@max(1.0 - mr2, 0.0));

        if (moon_edge > 0.005) {
            const maria_f: f32 = fbm3(vec2(mx * 2.4 + 1.8, my * 2.4 - 0.9));
            const maria_dark: f32 = smoothstep(0.46, 0.68, maria_f);
            const craters: f32 = valueNoise2D(vec2(mx * 11.5 - 3.2, my * 11.5 + 4.1));
            const albedo_m: f32 = mix(1.04, 0.34, maria_dark) * (0.88 + 0.16 * craters);
            const gibbous: f32 = smoothstep(-0.74, 0.18, mx * 0.85 + mz * 0.52);
            const limb: f32 = 0.54 + 0.46 * sqrt(mz);
            const disc_lum: f32 = albedo_m * (0.08 + 0.92 * gibbous) * limb * 3.85;
            const occ: f32 = moon_edge * moon_up_amt * horizon_clip;
            col_r = mix(col_r, disc_lum * 0.92, occ);
            col_g = mix(col_g, disc_lum * 0.98, occ);
            col_b = mix(col_b, disc_lum * 1.16, occ);
            if (elev >= 0.0) {
                sky_mask += occ * sky_mask_disc_boost;
            }
        }

        const moon_corona: f32 = pow(moon_cos, 72.0) * 0.24 + pow(moon_cos, 14.0) * 0.026;
        const ring_diff: f32 = (moon_cos - lunar_halo_22_cos) / lunar_halo_22_width;
        const ice_ring: f32 = exp(-ring_diff * ring_diff) * 0.042 * smoothstep(0.05, 0.25, elev);
        const aura: f32 = (moon_corona + ice_ring) * moon_up_amt * horizon_clip;
        col_r += aura * 0.48;
        col_g += aura * 0.68;
        col_b += aura * 1.15;
    }

    // Almost-Realistic High Cirrus + 3D Volumetric Cumulus Cloud Raymarch (6-8 blue-noise-jittered steps!).
    if (elev > 0.012 and !is_underwater and cloud_coverage > 0.01) {
        const sun_vis_day: f32 = smoothstep(-0.10, 0.18, sun_dir[2]);
        const use_sun: bool = sun_dir[2] > -0.06;
        const active_l: Vec3 = if (use_sun) sun_dir else moon_dir;
        const moon_cos_signed: f32 = dir[0] * moon_dir[0] + dir[1] * moon_dir[1] + dir[2] * moon_dir[2];
        const active_cos: f32 = if (use_sun) sun_cos_signed else moon_cos_signed;
        const wind_x: f32 = time_sec * cloud_wind_speed_x;
        const wind_y: f32 = time_sec * cloud_wind_speed_y;

        // 1. High feathery alpine cirrus streaks (above cumulus slab -- catch brilliant rose-gold sunset alpenglow).
        const t_cirrus: f32 = shellDist(elev, cirrus_shell_height);
        const cir_u: f32 = dir[0] * t_cirrus * 0.16 + wind_x * 1.35;
        const cir_v: f32 = dir[1] * t_cirrus * 0.16 + wind_y * 1.35;
        const cir_n: f32 = fbm3(vec2(cir_u * 2.1 + cir_v * 0.65 + 4.2, cir_v * 0.72 - wind_x * 0.4));
        const cir_fade: f32 = smoothstep(0.015, 0.16, elev) * exp(-t_cirrus * 0.045);
        const cir_alpha: f32 = smoothstep(0.55, 0.86, cir_n) * 0.34 * cir_fade;
        if (cir_alpha > 0.004) {
            const cir_r: f32 = mix(0.025, 0.96, day_bright) + sunset_amt * 1.15 + moon_up_amt * 0.035;
            const cir_g: f32 = mix(0.040, 0.94, day_bright) + sunset_amt * 0.24 + moon_up_amt * 0.055;
            const cir_b: f32 = mix(0.085, 0.96, day_bright) + sunset_amt * 0.06 + moon_up_amt * 0.110;
            col_r = mix(col_r, cir_r, cir_alpha);
            col_g = mix(col_g, cir_g, cir_alpha);
            col_b = mix(col_b, cir_b, cir_alpha);
        }

        // 2. 3D Volumetric Cumulus Slab Raymarch with Beer-Lambert + multi-scatter + Powder + dual-lobe HG phase!
        const t_base: f32 = shellDist(elev, cloud_base_height);
        const t_top: f32 = shellDist(elev, cloud_top_height);
        const slab_len: f32 = @max(t_top - t_base, 0.1);
        const steps_clamped: f32 = clamp(cloud_steps_f, 4.0, 8.0);
        const step_dt: f32 = slab_len / steps_clamped;
        const jitter: f32 = interleavedNoise(
            io_in.v_uv[0] * io_in.u.cloud_params[0],
            io_in.v_uv[1] * io_in.u.cloud_params[1],
        );

        // Dual-lobe Henyey-Greenstein phase: blazing silver lining near sun/moon + soft back-scatter glow.
        const hg_fwd: f32 = hgPhase(active_cos, 0.74);
        const hg_back: f32 = hgPhase(active_cos, -0.22);
        const phase: f32 = mix(hg_back, hg_fwd, 0.62);
        const phase_boost: f32 = 0.68 + @min(phase, 4.2) * 0.44;

        // Overcast storm decks (`cloud_coverage > 0.62`) develop moody slate bases while keeping sunset edges lit.
        const storm_darken: f32 = smoothstep(0.62, 0.88, cloud_coverage);
        const direct_storm_scale: f32 = 1.0 - 0.50 * storm_darken;
        const top_storm_scale: f32 = 1.0 - 0.36 * storm_darken;
        const bot_storm_scale: f32 = 1.0 - 0.62 * storm_darken;

        // Direct linear solar/lunar cloud illumination + sculpted sky/sunset-bounce ambient palette.
        var direct_r: f32 = (mix(0.02, 1.55, sun_vis_day) + sunset_amt * 1.65) * direct_storm_scale;
        var direct_g: f32 = (mix(0.03, 1.42, sun_vis_day) + sunset_amt * 0.08) * direct_storm_scale;
        var direct_b: f32 = @max((mix(0.06, 1.24, sun_vis_day) - sunset_amt * 0.92), 0.02) * direct_storm_scale;
        if (!use_sun) {
            direct_r = 0.085 * moon_up_amt * direct_storm_scale;
            direct_g = 0.135 * moon_up_amt * direct_storm_scale;
            direct_b = 0.280 * moon_up_amt * direct_storm_scale;
        }

        const amb_top_r: f32 = (mix(0.012, 0.42, day_bright) + sunset_amt * 0.16) * top_storm_scale;
        const amb_top_g: f32 = (mix(0.020, 0.56, day_bright) + sunset_amt * 0.01) * top_storm_scale;
        const amb_top_b: f32 = (mix(0.055, 0.88, day_bright) - sunset_amt * 0.03) * top_storm_scale;

        // Cloud undersides catch fiery coral-rose horizon bounce at sunset and cool alpine slate in storms/noon/night.
        const amb_bot_r: f32 = (mix(0.005, 0.14, day_bright) + sunset_amt * 0.34) * bot_storm_scale;
        const amb_bot_g: f32 = (mix(0.009, 0.19, day_bright) + sunset_amt * 0.02) * bot_storm_scale;
        const amb_bot_b: f32 = (mix(0.024, 0.32, day_bright) + sunset_amt * 0.05) * bot_storm_scale;

        // Storm cloud sheet lightning illuminating the 3D cumulus anvil from within + subtle sky flash.
        const flash_x: f32 = io_in.u.storm_flash[0];
        const flash_y: f32 = io_in.u.storm_flash[1];
        const flash_i: f32 = io_in.u.storm_flash[2];
        const dir_h_inv: f32 = 1.0 / @max(sqrt(dir[0] * dir[0] + dir[1] * dir[1]), 1.0e-4);
        const flash_align: f32 = clamp01((dir[0] * flash_x + dir[1] * flash_y) * dir_h_inv);
        const fa2: f32 = flash_align * flash_align;
        const flash_cloud_glow: f32 = (0.14 + 0.86 * fa2 * fa2) * flash_i;

        var cloud_r: f32 = 0.0;
        var cloud_g: f32 = 0.0;
        var cloud_b: f32 = 0.0;
        var transmittance: f32 = 1.0;

        var step_i: u32 = 0;
        var step_f: f32 = 0.0;
        while (step_i < max_cloud_march_steps) : (step_i += 1) {
            if (step_f >= steps_clamped or transmittance < 0.03) {
                break;
            }
            const t_now: f32 = t_base + (step_f + jitter) * step_dt;
            const h_frac: f32 = clamp01((t_now - t_base) / slab_len);
            const cx: f32 = dir[0] * t_now * cloud_uv_scale + wind_x;
            const cy: f32 = dir[1] * t_now * cloud_uv_scale + wind_y;
            const d: f32 = sampleCumulusDensity(cx, cy, h_frac, cloud_coverage);

            if (d > 0.008) {
                // 2-tap directional light march toward active sun/moon (illuminates low-sun cloud undersides!).
                const l_xy1: f32 = 0.22;
                const l_xy2: f32 = 0.58;
                const ds1: f32 = sampleCumulusDensity(
                    cx + active_l[0] * l_xy1,
                    cy + active_l[1] * l_xy1,
                    clamp01(h_frac + active_l[2] * 0.24),
                    cloud_coverage,
                );
                const ds2: f32 = sampleCumulusDensity(
                    cx + active_l[0] * l_xy2,
                    cy + active_l[1] * l_xy2,
                    clamp01(h_frac + active_l[2] * 0.56),
                    cloud_coverage,
                );
                const light_od: f32 = (ds1 * 0.34 + ds2 * 0.66) * 2.5;
                // Dual-octave multi-scatter Beer-Lambert keeps puffy cumulus bright & snowy instead of charcoal.
                const beer: f32 = @max(exp(-light_od * 1.90), exp(-light_od * 0.42) * 0.50);
                // Powder edge effect gives dark sculpted creases away from sun while letting silver linings blaze.
                const powder_raw: f32 = 1.0 - 0.46 * exp(-d * step_dt * 3.4);
                const powder: f32 = mix(powder_raw, 1.0, smoothstep(0.15, 0.85, active_cos));
                const direct_energy: f32 = beer * powder * phase_boost;

                const amb_r: f32 = mix(amb_bot_r, amb_top_r, h_frac);
                const amb_g: f32 = mix(amb_bot_g, amb_top_g, h_frac);
                const amb_b: f32 = mix(amb_bot_b, amb_top_b, h_frac);
                // Internal electric sheet lightning glowing brightest near cloud undersides & fissures.
                const sheet_e: f32 = flash_cloud_glow * (1.20 - 0.55 * h_frac) * (0.55 + 0.45 * exp(-d * 1.8));

                const seg_od: f32 = d * step_dt * cloud_extinction_k;
                const seg_t: f32 = exp(-seg_od);
                const seg_w: f32 = transmittance * (1.0 - seg_t);

                cloud_r += (direct_r * direct_energy + amb_r + sheet_e * 2.15) * seg_w;
                cloud_g += (direct_g * direct_energy + amb_g + sheet_e * 2.75) * seg_w;
                cloud_b += (direct_b * direct_energy + amb_b + sheet_e * 4.85) * seg_w;
                transmittance *= seg_t;
            }
            step_f += 1.0;
        }

        // Recede distant low-horizon cloud banks smoothly into atmospheric perspective + horizon sunset haze.
        const horizon_cloud_fade: f32 = smoothstep(0.012, 0.12, elev) * exp(-@max(t_base - 3.5, 0.0) * 0.085);
        const cloud_opacity: f32 = (1.0 - transmittance) * horizon_cloud_fade;
        if (cloud_opacity > 0.002) {
            const inv_raw_alpha: f32 = 1.0 / @max(1.0 - transmittance, 1.0e-4);
            const c_r: f32 = cloud_r * inv_raw_alpha;
            const c_g: f32 = cloud_g * inv_raw_alpha;
            const c_b: f32 = cloud_b * inv_raw_alpha;
            col_r = mix(col_r, c_r, cloud_opacity);
            col_g = mix(col_g, c_g, cloud_opacity);
            col_b = mix(col_b, c_b, cloud_opacity);
            // Dense 3D cumulus blocks sky transmittance cleanly so cloud breaks pour radial sunbeams!
            sky_mask *= 1.0 - cloud_opacity * 0.84;
        }

        // Crisp distant jagged lightning bolt (main trunk + side fork) descending from the storm cloud deck!
        if (flash_i > 0.25 and elev < 0.52) {
            const cross_az: f32 = (dir[0] * (-flash_y) + dir[1] * flash_x) * dir_h_inv;
            const jag: f32 = (valueNoise2D(vec2(elev * 26.0 + 3.1, flash_x * 13.0)) - 0.5) * 0.048 +
                (valueNoise2D(vec2(elev * 78.0 - 1.7, flash_y * 19.0)) - 0.5) * 0.015;
            const bolt_dist: f32 = @abs(cross_az - jag);
            const bolt_vert: f32 = smoothstep(0.010, 0.038, elev) * smoothstep(0.50, 0.34, elev);
            const bolt_fwd: f32 = smoothstep(0.70, 0.94, flash_align);
            const main_bolt: f32 = exp(-bolt_dist * bolt_dist * 460_000.0) * 18.0 +
                exp(-bolt_dist * bolt_dist * 14_000.0) * 2.10;

            // Secondary side fork splitting off around mid-sky (`elev < 0.31`).
            const fork_split: f32 = @max(0.31 - elev, 0.0);
            const fork_offset: f32 = jag + fork_split * 0.42 +
                (valueNoise2D(vec2(elev * 56.0 + 9.2, flash_y * 7.0)) - 0.5) * 0.016;
            const fork_dist: f32 = @abs(cross_az - fork_offset);
            const fork_vert: f32 = smoothstep(0.08, 0.15, elev) * smoothstep(0.33, 0.28, elev);
            const fork_bolt: f32 = (exp(-fork_dist * fork_dist * 720_000.0) * 11.0 +
                exp(-fork_dist * fork_dist * 24_000.0) * 1.10) * fork_vert;

            const bolt_e: f32 = (main_bolt * bolt_vert + fork_bolt) * bolt_fwd * smoothstep(0.25, 0.80, flash_i);
            col_r += bolt_e * 0.82;
            col_g += bolt_e * 0.92;
            col_b += bolt_e * 1.62;
        }
    }

    // Above horizon: write negative sky transmittance (`-10..-12` clear sky/disc, attenuated by 3D clouds).
    // Below horizon: keep positive ground distance; underwater: `0.0`.
    if (is_underwater) {
        out_alpha = 0.0;
    } else if (elev >= 0.0) {
        out_alpha = -@max(sky_mask, 0.0);
    }

    out.out_color = vec4(@max(col_r, 0.0), @max(col_g, 0.0), @max(col_b, 0.0), out_alpha);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
