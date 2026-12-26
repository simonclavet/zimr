//! examples/cubyz/shaders/god_rays_fs.zig - quarter-res hybrid 3D shadow-map + screen-space volumetric god rays.
//!
//! Runs once per frame at `W/4 x H/4` in 100% WebGPU-valid uniform control flow (zero NVIDIA flag-loop traps):
//!   1. True 3D volumetric raymarch (`0..18` jittered steps, adaptive quality dial in `cam_up_steps.w`) along the
//!      world-space view ray up to the scene hit distance decoded from `hdr_scene_rt.a > 0`. Samples `sun_shadow`
//!      through local exponential valley mist + forest aerosols so sunbeams and moonbeams slice visibly through
//!      pine trunks at ANY camera angle (even 90 deg or 180 deg away from the sun).
//!   2. Screen-space radial crepuscular march (24 jittered steps, skipped via uniform branch when facing away)
//!      reading negative sky transmittance in `hdr_scene_rt.a < 0` so 3D cloud breaks and distant ridges pour
//!      sweeping crepuscular rays across the sky.
//! Stores quarter-res march distance in `out_color.a` so `hdr_composite_fs.zig` performs a depth-aware bilateral
//! tent upscale that keeps foreground tree silhouettes razor crisp with zero volumetric halo bleed.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const exp = zm.exp;
const fract = zm.fract;
const mulMatPoint = zm.mulMatPoint;
const sqrt = zm.sqrt;
const vec2 = zm.vec2;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const shadow_map = @import("shadow_map.zig");
const shader_io = @import("god_rays_fs_io.zig");
const shader_externs = @import("god_rays_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

/// Maximum 3D shadow-map volumetric raymarch steps (capped cleanly by uniform dial `cam_up_steps.w`).
const max_vol_steps: u32 = 18;
/// Maximum 3D march distance in meters (covers the entire directional shadow map box smoothly).
const max_vol_march_m: f32 = 96.0;
/// Depth bias when testing volumetric 3D air points against `sun_shadow_rt` to suppress shadow-texel shimmer.
const vol_shadow_bias: f32 = 0.0024;
/// Exponential range attenuation (`1 / m`) keeping near-to-mid forest beams vivid without washing out distant haze.
const vol_range_decay_inv_m: f32 = 0.011;
/// Henyey-Greenstein forward anisotropy for 3D mist/aerosol shafts + isotropic floor for dramatic 90-deg side beams.
const vol_phase_anisotropy: f32 = 0.62;
const vol_side_scatter_floor: f32 = 0.36;
/// Fixed screen-space radial sample count for 3D cloud-break and mountain-ridge crepuscular fans.
const radial_sample_count: u32 = 24;
/// Exponential per-step attenuation along radial screen-space crepuscular rays.
const radial_decay: f32 = 0.942;
/// Maximum radial march span in UV units so an off-screen sun never over-stretches taps across the frame.
const max_march_uv: f32 = 0.92;
/// Threshold decoding negative sky transmittance (`-10..-12` sky/disc vs `>= 0` solid/water) in `hdr_scene_rt.a`.
const sky_mask_bias: f32 = 1.5;
const sky_mask_inv_span: f32 = 1.0 / 8.5;
/// Normalization constant bringing the 24-tap decayed radial sum into physical HDR shaft intensity units.
const radial_sample_weight: f32 = 1.0 / 10.5;
/// Soft HDR ceiling preventing stacked 3D + radial shafts from clipping the sky to solid white.
const max_combined_shaft: f32 = 2.15;

/// Interleaved gradient noise (Jorge Jimenez) - spatially uniform blue-noise jitter with zero banding.
fn interleavedNoise(px: f32, py: f32) f32 {
    return fract(52.9829189 * fract(px * 0.06711056 + py * 0.00583715));
}

/// Henyey-Greenstein scattering phase function normalized so isotropic (`g = 0`) equals `1.0`.
fn hgPhase(cos_theta: f32, g: f32) f32 {
    const g2: f32 = g * g;
    const denom: f32 = @max(1.0 + g2 - 2.0 * g * cos_theta, 0.05);
    return (1.0 - g2) / (denom * sqrt(denom));
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const uv: Vec2 = io_in.v_uv;
    const light_u: f32 = io_in.u.light_uv_params[0];
    const light_v: f32 = io_in.u.light_uv_params[1];
    const radial_intensity: f32 = io_in.u.light_uv_params[2];
    const radial_density: f32 = io_in.u.light_uv_params[3];

    const tint_r: f32 = io_in.u.shaft_color_aspect[0];
    const tint_g: f32 = io_in.u.shaft_color_aspect[1];
    const tint_b: f32 = io_in.u.shaft_color_aspect[2];
    const aspect: f32 = io_in.u.shaft_color_aspect[3];

    const px: f32 = uv[0] * io_in.u.res_time[0];
    const py: f32 = uv[1] * io_in.u.res_time[1];
    const source_spread: f32 = io_in.u.res_time[3];

    const shadow_enabled: f32 = io_in.u.vol_params[0];
    const vol_intensity: f32 = io_in.u.vol_params[1];
    const mist_falloff: f32 = @max(io_in.u.vol_params[2], 1.0e-4);
    const sunset_amt: f32 = io_in.u.vol_params[3];
    const vol_steps_f: f32 = clamp(io_in.u.cam_up_steps[3], 0.0, 18.0);

    // Decode linear hit distance from signed `hdr_scene_rt.a` (`> 0` terrain/water meters, `<= 0` open sky).
    const center_a: f32 = io_in.sceneLevel(uv, 0.0)[3];
    const hit_dist_m: f32 = if (center_a > 0.02) center_a else max_vol_march_m;
    const march_end: f32 = @min(hit_dist_m, max_vol_march_m);
    const jitter: f32 = interleavedNoise(px, py);

    // -------------------------------------------------------------------------
    // 1. True 3D Volumetric Shadow-Map Raymarch (360-degree sunbeams & moonbeams)
    // -------------------------------------------------------------------------
    var vol_shaft: f32 = 0.0;
    if (shadow_enabled > 0.5 and vol_intensity > 0.004 and vol_steps_f >= 1.0) {
        // Reconstruct world-space unit view ray matching `sky_dome_vs.zig` & `hdr_fullscreen_vs.zig`.
        const ndc_x: f32 = uv[0] * 2.0 - 1.0;
        const ndc_y: f32 = 1.0 - uv[1] * 2.0;
        const fwd: Vec = io_in.u.cam_forward_tan;
        const right: Vec = io_in.u.cam_right_aspect;
        const up: Vec = io_in.u.cam_up_steps;
        const sx: f32 = ndc_x * right[3] * fwd[3];
        const sy: f32 = ndc_y * fwd[3];
        const rx: f32 = fwd[0] + right[0] * sx + up[0] * sy;
        const ry: f32 = fwd[1] + right[1] * sx + up[1] * sy;
        const rz: f32 = fwd[2] + right[2] * sx + up[2] * sy;
        const r_inv: f32 = 1.0 / @max(sqrt(rx * rx + ry * ry + rz * rz), 1.0e-5);
        const ray_dir: Vec3 = vec3(rx * r_inv, ry * r_inv, rz * r_inv);

        const eye_x: f32 = io_in.u.camera_pos_mist_z[0];
        const eye_y: f32 = io_in.u.camera_pos_mist_z[1];
        const eye_z: f32 = io_in.u.camera_pos_mist_z[2];
        const mist_base_z: f32 = io_in.u.camera_pos_mist_z[3];

        const light_x: f32 = io_in.u.active_light_mist[0];
        const light_y: f32 = io_in.u.active_light_mist[1];
        const light_z: f32 = io_in.u.active_light_mist[2];
        const mist_density: f32 = io_in.u.active_light_mist[3];

        const step_len: f32 = march_end / vol_steps_f;
        const air_aerosol: f32 = 0.0044 + 0.0052 * sunset_amt;
        var vol_accum: f32 = 0.0;
        var step_i: u32 = 0;
        var step_f: f32 = 0.0;
        while (step_i < max_vol_steps) : (step_i += 1) {
            if (step_f >= vol_steps_f) {
                break;
            }
            const t_m: f32 = (step_f + jitter) * step_len;
            const wx: f32 = eye_x + ray_dir[0] * t_m;
            const wy: f32 = eye_y + ray_dir[1] * t_m;
            const wz: f32 = eye_z + ray_dir[2] * t_m;

            const clip: Vec = mulMatPoint(io_in.u.sun_light_vp, vec3(wx, wy, wz));
            const place: shadow_map.MapPlace = shadow_map.placeOf(clip);
            const shadow_d: f32 = io_in.sun_shadowLevel(vec2(clamp01(place.u), clamp01(place.v)), 0.0)[0];
            const in_light: f32 = if (place.depth - vol_shadow_bias <= shadow_d) 1.0 else 0.0;

            const rel_z: f32 = @max(wz - mist_base_z, -2.0);
            const local_mist: f32 = mist_density * exp(-clamp(mist_falloff * rel_z, -0.35, 16.0));
            const high_air: f32 = air_aerosol * exp(-@max(rel_z - 16.0, 0.0) * 0.014);
            const local_rho: f32 = local_mist * 1.32 + high_air;
            const range_att: f32 = exp(-t_m * vol_range_decay_inv_m);

            vol_accum += in_light * place.strength * local_rho * step_len * range_att;
            step_f += 1.0;
        }

        const view_dot_l: f32 = ray_dir[0] * light_x + ray_dir[1] * light_y + ray_dir[2] * light_z;
        const hg: f32 = @min(hgPhase(view_dot_l, vol_phase_anisotropy), 3.2);
        const phase: f32 = vol_side_scatter_floor + (1.0 - vol_side_scatter_floor) * hg;
        vol_shaft = vol_accum * phase * vol_intensity;
    }

    // -------------------------------------------------------------------------
    // 2. Screen-Space Radial Crepuscular Shafts (3D cloud breaks & far ridges)
    // -------------------------------------------------------------------------
    var radial_shaft: f32 = 0.0;
    if (radial_intensity > 0.004) {
        const dx_full: f32 = light_u - uv[0];
        const dy_full: f32 = light_v - uv[1];
        const dist_uv: f32 = sqrt(dx_full * dx_full + dy_full * dy_full);
        const march_len: f32 = @min(dist_uv, max_march_uv);
        const inv_dist: f32 = 1.0 / @max(dist_uv, 1.0e-5);
        const step_len: f32 = (march_len * radial_density) / 24.0;
        const step_x: f32 = dx_full * inv_dist * step_len;
        const step_y: f32 = dy_full * inv_dist * step_len;

        var tap_u: f32 = uv[0] + step_x * jitter;
        var tap_v: f32 = uv[1] + step_y * jitter;
        var accum: f32 = 0.0;
        var decay_w: f32 = 1.0;

        var r_idx: u32 = 0;
        while (r_idx < radial_sample_count) : (r_idx += 1) {
            const in_u: f32 = if (tap_u >= 0.0 and tap_u <= 1.0) 1.0 else 0.0;
            const in_v: f32 = if (tap_v >= 0.0 and tap_v <= 1.0) 1.0 else 0.0;
            const sample_a: f32 = io_in.sceneLevel(vec2(clamp01(tap_u), clamp01(tap_v)), 0.0)[3];
            // Negative alpha encodes open sky (`-10..-12`, dimmed by 3D cumulus); positive alpha is solid/water.
            const sky_vis: f32 = clamp01((-sample_a - sky_mask_bias) * sky_mask_inv_span) * in_u * in_v;

            const su: f32 = (tap_u - light_u) * aspect;
            const sv: f32 = tap_v - light_v;
            const source_glow: f32 = exp(-(su * su + sv * sv) * source_spread);

            accum += sky_vis * source_glow * decay_w;
            decay_w *= radial_decay;
            tap_u += step_x;
            tap_v += step_y;
        }

        const du_a: f32 = (uv[0] - light_u) * aspect;
        const dv_a: f32 = uv[1] - light_v;
        const reach_fade: f32 = exp(-(du_a * du_a + dv_a * dv_a) * 0.52);
        radial_shaft = accum * radial_sample_weight * reach_fade * radial_intensity;
    }

    const total_shaft: f32 = @min(vol_shaft + radial_shaft, max_combined_shaft);

    // Pack linear `march_end` in `.a` for bilateral depth-aware tent upscaling inside `hdr_composite_fs.zig`.
    out.out_color = vec4(
        @max(total_shaft * tint_r, 0.0),
        @max(total_shaft * tint_g, 0.0),
        @max(total_shaft * tint_b, 0.0),
        march_end,
    );
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
