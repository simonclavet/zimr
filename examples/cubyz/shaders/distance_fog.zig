//! examples/cubyz/shaders/distance_fog.zig - shared distance fog, dynamic valley mist, and sun/moon Mie haze glow.
//!
//! The ground, the water, the creatures, and the sky below the horizon all evaluate the exact same closed-form
//! fog and valley mist here, so loaded terrain melts seamlessly into the horizon at every altitude and hour:
//!   - Far view-distance fade (`fogAmount`) hides nothing up to `start_m` and reaches 1.0 at `end_m`;
//!   - Closed-form exponential height mist (`valleyMist`) pools over lakes and river hollows at dawn, dusk, and
//!     night while leaving high mountain peaks crisp and clear above the mist layer, modulated by slow drifting
//!     horizontal mist banks;
//!   - Two-lobe forward Mie scattering (`hazeGlow`) warms sunward mist into golden-amber sunset glow and wraps
//!     the alpine night haze in a cool silver lunar aura.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const exp = zm.exp;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const vec3 = zm.vec3;

/// Maximum near-to-mid valley mist opacity so valleys glow dreamily while distant ridges stay sculpted and far
/// distance fog still reaches 1.0 cleanly at `end_m`.
const max_valley_mist_opacity: f32 = 0.66;
/// Clamp height below the mist floor (`-2.0 m`) so descending into a deep hollow never overflows `exp`.
const min_relative_height_m: f32 = -2.0;
/// Threshold on `k * |dz|` below which the analytical integral switches to its exact Taylor polynomial.
const flat_ray_epsilon: f32 = 1.0e-3;
/// Spatial frequency (`rad / m`) and slow drift speeds (`rad / s`) for living drifting valley mist banks.
const mist_wave_freq_x: f32 = 0.026;
const mist_wave_freq_y: f32 = 0.022;
const mist_drift_speed_x: f32 = 0.09;
const mist_drift_speed_y: f32 = 0.06;
/// Wide forward-scattering Mie lobe share vs. tight solar aureole share (sums to 1.0 at `cos = 1.0`).
const sun_wide_lobe_share: f32 = 0.34;
const sun_tight_lobe_share: f32 = 0.66;
/// Wide lunar atmospheric wrap share vs. tight moon halo share (sums to 1.0 at `cos = -1.0`).
const moon_wide_lobe_share: f32 = 0.28;
const moon_tight_lobe_share: f32 = 0.72;

/// How much the far distance fog hides of what lies `distance_m` from the eye: nothing up to `start_m`,
/// everything from `end_m` on.
pub fn fogAmount(distance_m: f32, start_m: f32, end_m: f32) f32 {
    const into_the_fog: f32 = clamp01((distance_m - start_m) / @max(end_m - start_m, 1.0));
    return into_the_fog * sqrt(sqrt(into_the_fog));
}

/// Closed-form optical opacity of an exponential height-layered mist sheet (`rho(z) = density * exp(-k * z)`)
/// integrated analytically along a ray of length `distance_m` from `eye_rel_z_m` to `hit_rel_z_m` (heights above the
/// local valley/lake mist floor). Modulated gently by slow-drifting horizontal mist banks at `(sample_x, sample_y)`.
///
/// Uses the symmetric form `exp(-k * min(z0, z1)) * (1 - exp(-k * |dz|)) / (k * |dz|)` so the inner exponent is
/// always non-positive -- guaranteeing zero `exp` overflow, zero NaN, and C-infinity continuity for horizontal rays.
pub fn valleyMist(
    eye_rel_z_m: f32,
    hit_rel_z_m: f32,
    distance_m: f32,
    density: f32,
    falloff_inv_m: f32,
    sample_x: f32,
    sample_y: f32,
    time_sec: f32,
) f32 {
    if (density <= 1.0e-5 or distance_m <= 1.0e-3) {
        return 0.0;
    }
    const k: f32 = @max(falloff_inv_m, 1.0e-4);
    const z0: f32 = @max(eye_rel_z_m, min_relative_height_m);
    const z1: f32 = @max(hit_rel_z_m, min_relative_height_m);
    const z_low: f32 = @min(z0, z1);
    const dz_abs: f32 = @abs(z1 - z0);
    const u: f32 = k * dz_abs;
    const path_factor: f32 = if (u < flat_ray_epsilon)
        1.0 - 0.5 * u + (u * u) * 0.16666667
    else
        (1.0 - exp(-u)) / u;

    // Gentle living drift so mist banks slowly breathe across lake bays and pine hollows.
    const wx: f32 = sample_x * mist_wave_freq_x + time_sec * mist_drift_speed_x;
    const wy: f32 = sample_y * mist_wave_freq_y - time_sec * mist_drift_speed_y;
    const wisp_a: f32 = sinRad(wx + cosRad(wy * 0.85));
    const wisp_b: f32 = sinRad(wy * 1.35 - wx * 0.65);
    const bank: f32 = 0.80 + 0.20 * (wisp_a * 0.58 + wisp_b * 0.42);

    const base_att: f32 = exp(-clamp(k * z_low, -0.35, 24.0));
    const optical_depth: f32 = @max(density * bank * distance_m * base_att * path_factor, 0.0);
    return @min(1.0 - exp(-optical_depth), max_valley_mist_opacity);
}

/// Combine far view-distance fog (`fogAmount`) with low-altitude dynamic valley mist (`valleyMist`) using
/// independent transmittance multiplication: `0` at `distance_m == 0`, smoothly `1.0` at `distance_m >= end_m`.
pub fn combinedFog(
    distance_m: f32,
    start_m: f32,
    end_m: f32,
    eye_rel_z_m: f32,
    hit_rel_z_m: f32,
    mist_density: f32,
    mist_falloff_inv_m: f32,
    sample_x: f32,
    sample_y: f32,
    time_sec: f32,
) f32 {
    const far_fog: f32 = fogAmount(distance_m, start_m, end_m);
    const mist: f32 = valleyMist(
        eye_rel_z_m,
        hit_rel_z_m,
        distance_m,
        mist_density,
        mist_falloff_inv_m,
        sample_x,
        sample_y,
        time_sec,
    );
    return 1.0 - (1.0 - far_fog) * (1.0 - mist);
}

/// The light that the sun, and the moon opposite it, spread in the haze around them, seen along the unit vector
/// `direction`. Two-lobe forward scattering gives both a broad warm sunset wrap (or cool lunar horizon glow) and
/// a luminous solar/lunar aureole, while preserving exact unit values at `cos = +1`, `0`, and `-1`.
/// `sun_dir` holds the unit vector toward the sun and, in `w`, the moon's glow strength.
pub fn hazeGlow(direction: Vec3, sun_dir: Vec, sun_strength: f32) Vec3 {
    const sun_cos: f32 = direction[0] * sun_dir[0] + direction[1] * sun_dir[1] + direction[2] * sun_dir[2];
    const toward: f32 = @abs(sun_cos);
    const toward_2: f32 = toward * toward;
    const toward_3: f32 = toward_2 * toward;
    const toward_4: f32 = toward_2 * toward_2;
    const toward_8: f32 = toward_4 * toward_4;
    const toward_16: f32 = toward_8 * toward_8;
    const sun_phase: f32 = sun_wide_lobe_share * toward_3 + sun_tight_lobe_share * toward_16;
    const moon_phase: f32 = moon_wide_lobe_share * toward_4 + moon_tight_lobe_share * toward_16;
    const sun: f32 = if (sun_cos > 0.0) sun_phase * sun_strength else 0.0;
    const moon: f32 = if (sun_cos > 0.0) 0.0 else moon_phase * sun_dir[3];
    return vec3(sun + moon * 0.56, sun * 0.62 + moon * 0.68, sun * 0.28 + moon * 0.96);
}
