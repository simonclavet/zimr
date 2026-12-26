//! examples/cubyz/shaders/water_surface_shading.zig - Shared physical lake/bay/ocean surface shading helpers.
//!
//! Imported by `chunk_transparent_dual_fs.zig`, `chunk_transparent_alpha_fs.zig` (and Phase W4's
//! `ocean_surface_fs.zig`) so dual-source HDR, mobile alpha-fallback, and coastal ocean water share
//! identical wind capillary micro-ripples, lacy cellular foam breakup, and Beer-Lambert depth optics.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const zm = @import("zm");
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const exp = zm.exp;
const lerp = zm.lerp;
const sinRad = zm.sinRad;
const smoothStep = zm.smoothStep;
const vec2 = zm.vec2;
const vec3 = zm.vec3;

/// Multi-octave directional wind capillary wave slope `(dh_dx, dh_dy)` in world meters.
/// Gives crisp animated micro-ripples across the entire lake out to the horizon, gently
/// distance-filtered beyond 40 m to avoid distant specular sparkle aliasing.
pub fn windCapillaryGrad(
    wx: f32,
    wy: f32,
    time_sec: f32,
    wind_dir_x: f32,
    wind_dir_y: f32,
    wind_strength: f32,
    dist_m: f32,
) Vec2 {
    const dist_atten: f32 = 1.0 - smoothStep(32.0, 150.0, dist_m) * 0.72;
    const amp_scale: f32 = (0.042 + 0.068 * clamp01(wind_strength)) * dist_atten;

    // Cross-wind axis perpendicular to live `wind_dir`.
    const px: f32 = -wind_dir_y;
    const py: f32 = wind_dir_x;

    // Wave 1: primary downwind swelllet (~2.2 m wavelength).
    const k1x: f32 = wind_dir_x * 2.85 + px * 0.55;
    const k1y: f32 = wind_dir_y * 2.85 + py * 0.55;
    const p1: f32 = wx * k1x + wy * k1y - time_sec * (2.6 + wind_strength * 1.4);
    const c1: f32 = cosRad(p1) * 0.42;

    // Wave 2: angled cross-chop (~1.05 m wavelength).
    const k2x: f32 = wind_dir_x * 4.4 - px * 3.9;
    const k2y: f32 = wind_dir_y * 4.4 - py * 3.9;
    const p2: f32 = wx * k2x + wy * k2y - time_sec * (3.5 + wind_strength * 1.9);
    const c2: f32 = cosRad(p2) * 0.30;

    // Wave 3: fine capillary glitter (~0.52 m wavelength, fades fastest with distance).
    const fine_atten: f32 = 1.0 - smoothStep(14.0, 55.0, dist_m);
    const k3x: f32 = wind_dir_x * 7.8 + px * 9.2;
    const k3y: f32 = wind_dir_y * 7.8 + py * 9.2;
    const p3: f32 = wx * k3x + wy * k3y - time_sec * (5.1 + wind_strength * 2.2);
    const c3: f32 = cosRad(p3) * 0.22 * fine_atten;

    const gx: f32 = (k1x * c1 * 0.28 + k2x * c2 * 0.16 + k3x * c3 * 0.08) * amp_scale;
    const gy: f32 = (k1y * c1 * 0.28 + k2y * c2 * 0.16 + k3y * c3 * 0.08) * amp_scale;
    return vec2(gx, gy);
}

/// Fast pure-ALU 2-octave lacy cellular foam web in `[0, 1]` (zero extra texture fetches).
/// Produces high-contrast organic white filaments around clear-water bubble windows so lake wakes
/// and shoreline foam always read as delicate frothy lace rather than opaque milky blobs.
pub fn lacyFoamWeb(
    wx: f32,
    wy: f32,
    time_sec: f32,
    wind_dir_x: f32,
    wind_dir_y: f32,
) f32 {
    const drift_x: f32 = wx - wind_dir_x * time_sec * 0.28;
    const drift_y: f32 = wy - wind_dir_y * time_sec * 0.28;

    // Multi-frequency domain warp breaks up axis alignment into natural frothy filaments.
    const warp_x: f32 = drift_x + sinRad(drift_y * 2.9 + time_sec * 0.85) * 0.32 +
        cosRad(drift_x * 1.9 - drift_y * 2.1 - time_sec * 0.55) * 0.16;
    const warp_y: f32 = drift_y + cosRad(drift_x * 2.7 - time_sec * 0.78) * 0.32 +
        sinRad(drift_x * 2.3 + drift_y * 1.7 + time_sec * 0.62) * 0.16;

    // Primary cellular filament net (~0.65 m cells): bright thin veins enclosing clear water pockets.
    const a1: f32 = sinRad(warp_x * 6.2 + warp_y * 3.7 + time_sec * 0.95);
    const a2: f32 = sinRad(-warp_x * 4.1 + warp_y * 6.8 - time_sec * 0.82);
    const a3: f32 = cosRad(warp_x * 5.1 - warp_y * 5.4 + time_sec * 0.70);
    const cell1: f32 = clamp01(1.0 - @abs(a1 + a2 * 0.85) * 0.58);
    const cell2: f32 = clamp01(1.0 - @abs(a2 - a3 * 0.85) * 0.58);
    const net_coarse: f32 = @max(cell1 * cell1, cell2 * cell2);

    // Fine sparkling bubble cluster detail (~0.25 m scale).
    const b1: f32 = sinRad(warp_x * 14.5 - warp_y * 10.2 - time_sec * 1.40);
    const b2: f32 = cosRad(warp_x * 9.8 + warp_y * 15.1 + time_sec * 1.25);
    const fine_raw: f32 = clamp01(1.0 - @abs(b1 - b2) * 0.58);

    return clamp01(net_coarse * 0.68 + (fine_raw * fine_raw) * 0.32);
}

/// Physical Beer-Lambert RGB transmittance through `depth_m` meters of clear alpine water.
/// Red attenuates quickly (~1.5 m), while green and blue transmit deeply for glassy turquoise shallows
/// transitioning smoothly into deep glacial sapphire-teal basins.
pub fn beerLambertTransmittance(depth_m: f32) Vec3 {
    const d: f32 = @max(depth_m, 0.0);
    return vec3(
        exp(-d * 0.64),
        exp(-d * 0.22),
        exp(-d * 0.13),
    );
}

/// Physically-motivated reflected alpine sky tint from the reflected ray's vertical component `ref_z`.
/// Wave slopes tilted toward the horizon catch luminous horizon glow while upward-tilted slopes reflect
/// deeper alpine zenith blue, giving crisp 3D liquid relief to every concentric ripple ring and raindrop.
pub fn skyReflectionColor(
    fog_rgb: Vec3,
    sky_ambient: Vec3,
    haze_glow: Vec3,
    ref_z: f32,
) Vec3 {
    const zenith_t: f32 = smoothStep(0.04, 0.58, clamp01(ref_z));
    const horiz_r: f32 = fog_rgb[0] * 1.15 + haze_glow[0] * 0.55;
    const horiz_g: f32 = fog_rgb[1] * 1.15 + haze_glow[1] * 0.55;
    const horiz_b: f32 = fog_rgb[2] * 1.18 + haze_glow[2] * 0.55;
    const zenith_r: f32 = sky_ambient[0] * 0.66 + fog_rgb[0] * 0.22;
    const zenith_g: f32 = sky_ambient[1] * 0.80 + fog_rgb[1] * 0.26;
    const zenith_b: f32 = sky_ambient[2] * 1.06 + fog_rgb[2] * 0.34;
    return vec3(
        lerp(horiz_r, zenith_r, zenith_t),
        lerp(horiz_g, zenith_g, zenith_t),
        lerp(horiz_b, zenith_b, zenith_t),
    );
}

/// Compute combined lacy shoreline lapping + dynamic advected SWE wake/cove foam coverage in `[0, 1]`.
/// Uses threshold erosion against `lacyFoamWeb` so thin veins appear with clear turquoise water windows
/// between them rather than opaque milky clouds.
pub fn evaluateLakeFoam(
    wx: f32,
    wy: f32,
    time_sec: f32,
    wind_dir_x: f32,
    wind_dir_y: f32,
    wind_strength: f32,
    eff_depth_m: f32,
    swe_foam: f32,
    swe_weight: f32,
) f32 {
    // Delicate animated lapping ribbon strictly along the 0..24 cm water-to-beach contact seam
    // (0.33 m+ sandy shallows stay crystal clear so submerged pebbles read cleanly).
    const shore_outer: f32 = smoothStep(0.25, 0.03, eff_depth_m);
    const shore_edge: f32 = smoothStep(0.004, 0.035, eff_depth_m);
    const lap_wave: f32 = 0.45 + 0.55 * sinRad(time_sec * 2.1 - eff_depth_m * 16.0 + wx * 0.85 - wy * 0.70);
    const shore_raw: f32 = shore_outer * shore_edge * swe_weight * (0.34 + 0.24 * clamp01(wind_strength)) * lap_wave;

    const wake_raw: f32 = clamp01(swe_foam) * swe_weight * 0.88;
    const raw_foam: f32 = clamp01(@max(shore_raw, wake_raw) + @min(shore_raw, wake_raw) * 0.35);

    const web: f32 = lacyFoamWeb(wx, wy, time_sec, wind_dir_x, wind_dir_y);
    const thresh: f32 = 1.0 - raw_foam * 0.86;
    const lace: f32 = smoothStep(thresh - 0.08, thresh + 0.14, web);
    const presence: f32 = smoothStep(0.04, 0.24, raw_foam);
    return lace * presence * 0.82;
}

/// Compute smooth interior window blend weight (`0` outside the 32x32 m SWE bubble, `1` inside the
/// central 26x26 m zone, smoothly tapering across the outer 2.5 m margin and vertical height band).
pub fn sweWindowWeight(
    rel_x_cells: f32,
    rel_y_cells: f32,
    local_z_m: f32,
    active_water_local_z_m: f32,
    swe_strength: f32,
) f32 {
    const in_x: f32 = smoothStep(1.5, 10.5, rel_x_cells) * smoothStep(126.5, 117.5, rel_x_cells);
    const in_y: f32 = smoothStep(1.5, 10.5, rel_y_cells) * smoothStep(126.5, 117.5, rel_y_cells);
    const in_z: f32 = smoothStep(3.8, 2.0, @abs(local_z_m - active_water_local_z_m));
    return clamp01(in_x * in_y * in_z * swe_strength);
}

/// Compute deep-vs-shallow alpine water volumetric in-scatter RGB in linear Rec.709 HDR
/// before Fresnel sky reflection and lacy foam (matched to `water_fx.zig` + 70mm AgX film).
pub fn waterVolumeScatter(
    eff_depth_m: f32,
    sky_light: f32,
    day_bright: f32,
    tex_luma: f32,
) Vec3 {
    const col_factor: f32 = 1.0 - exp(-@max(eff_depth_m, 0.0) * 0.85);
    const shallow_t: f32 = clamp01(1.0 - eff_depth_m * 0.52);
    const base_lit: f32 = (0.14 + 0.62 * sky_light) * day_bright * (0.86 + 0.14 * tex_luma) * col_factor;
    const deep_r: f32 = 0.004;
    const deep_g: f32 = 0.052;
    const deep_b: f32 = 0.155;
    return vec3(
        lerp(deep_r, 0.022, shallow_t) * base_lit,
        lerp(deep_g, 0.220, shallow_t) * base_lit,
        lerp(deep_b, 0.265, shallow_t) * base_lit,
    );
}
