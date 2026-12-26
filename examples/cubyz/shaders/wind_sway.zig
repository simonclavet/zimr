//! examples/cubyz/shaders/wind_sway.zig - shared continuous GPU foliage wind displacement (pure Zig).
//!
//! Imported by both `chunk_opaque_vs.zig` and `sun_shadow_vs.zig` so living foliage vertices (leaves,
//! pine needles, ferns, reeds, berry bushes) and their cast sun/moon shadows ripple in lockstep.
//! Displacement is evaluated purely from continuous world coordinates `(corner + wind_origin)` so
//! adjacent greedy-meshed quads and neighboring chunks share bit-identical vertex motion (zero seams).

const zm = @import("zm");
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const cosRad = zm.cosRad;
const sinRad = zm.sinRad;
const vec3 = zm.vec3;

/// `wind_sway_flag` of `meshing.zig` (bit 3 of 4-bit `anim_flags`).
pub const flag_mask: u32 = 8;

/// World-space wrap period (in meters) used by `renderer.zig` when folding `floating_origin` into
/// `wind_origin` so `f32` wave phase stays crisp at any distance from `(0, 0, 0)`.
/// Every spatial frequency below is an integer multiple of `2 * pi / period_m` so origin rebasing
/// produces zero phase jump.
pub const origin_period_m: i32 = 64;

const k_base: f32 = 6.283185307179586 / 64.0;

/// Displace a foliage corner in floating-origin-local meters. Non-foliage faces and distant coarse
/// LOD chunks (`voxel_size > 2.0`) return `corner` untouched.
/// `wind_params = (wind_dir_x, wind_dir_y, wind_phase, wind_amp_m)`.
pub fn displace(
    corner: Vec3,
    wind_origin: Vec,
    wind_params: Vec,
    flags: u32,
    voxel_size: f32,
) Vec3 {
    if ((flags & flag_mask) == 0 or voxel_size > 2.0 or wind_params[3] <= 0.0005) {
        return corner;
    }

    const wx: f32 = corner[0] + wind_origin[0];
    const wy: f32 = corner[1] + wind_origin[1];
    const wz: f32 = corner[2] + wind_origin[2];

    const wind_x: f32 = wind_params[0];
    const wind_y: f32 = wind_params[1];
    const phase: f32 = wind_params[2];
    const amp: f32 = wind_params[3];

    // Primary travelling canopy gust wave + secondary cross-wind twig flutter.
    // All spatial frequencies are integer multiples of `2*pi / 64 m` so floating-origin rebasing is seamless.
    const k_gust_x: f32 = k_base * 4.0;
    const k_gust_y: f32 = k_base * 3.0;
    const k_gust_z: f32 = k_base * 4.0;
    const gust_wave: f32 = sinRad(wx * k_gust_x + wy * k_gust_y + wz * k_gust_z - phase);

    const k_twig_x: f32 = k_base * 14.0;
    const k_twig_y: f32 = k_base * 11.0;
    const k_twig_z: f32 = k_base * 12.0;
    const twig_wave: f32 = sinRad(wx * k_twig_x - wy * k_twig_y + wz * k_twig_z - phase * 2.15);

    const k_lift_x: f32 = k_base * 9.0;
    const k_lift_y: f32 = k_base * 13.0;
    const lift_wave: f32 = cosRad(wx * k_lift_x + wy * k_lift_y - phase * 1.65);

    // Lean softly downwind on gusts plus gentle cross-breeze flutter.
    const along: f32 = (0.68 * gust_wave + 0.32 * twig_wave) * amp;
    const lateral: f32 = (0.28 * twig_wave - 0.16 * lift_wave) * amp;
    const perp_x: f32 = -wind_y;
    const perp_y: f32 = wind_x;

    const dx: f32 = wind_x * along + perp_x * lateral;
    const dy: f32 = wind_y * along + perp_y * lateral;
    const dz: f32 = (0.20 * lift_wave + 0.12 * gust_wave) * amp;
    return vec3(corner[0] + dx, corner[1] + dy, corner[2] + dz);
}
