//! examples/cubyz/shaders/hdr_composite_fs.zig - scene-referred linear HDR composite + 70mm film emulsion & optics.
//!
//! Combines the `.rgba16_float` linear HDR scene (`hdr_scene_rt`), half-res linear bloom (`bloom_a_rt`), and
//! quarter-res bilateral depth-aware volumetric god rays (`god_rays_rt`), then applies:
//!   1. Extreme-edge-only 70mm lateral chromatic aberration (`0 px` inside inner 70% radius, skipped on `minimal`).
//!   2. Dual-radius 35mm crimson-amber emulsion halation (tight `+-2.4 px` rotated diamond on bright linear edges
//!      + broad scatter from `bloom_a_rt`) + wide linear Black Pro-Mist highlight wrap.
//!   3. Tree-occluded sun/moon lens flares (starburst + anamorphic streak + 3 subtle chromatic ghosts).
//!   4. Full photochemical `film_look.applyFilmLook` (subtractive CMY dye density, night Purkinje shift,
//!      Troy Sobotka AgX 16.5-stop sigmoid, print-stock split-tone & lifted velvety toe, `cos^4` optical vignette,
//!      and whisper-subtle 24 fps luminance-bell-curve dye-cloud grain).

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const exp = zm.exp;
const lerp = zm.lerp;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const vec2 = zm.vec2;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const film_look = @import("film_look.zig");
const shader_io = @import("hdr_composite_fs_io.zig");
const shader_externs = @import("hdr_composite_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

/// Threshold separating open sky (`10..12`) from solid foreground (`<= 1.0`) in `hdr_scene_rt.a` for flare occlusion.
const sky_mask_bias: f32 = 1.5;
const sky_mask_inv_span: f32 = 1.0 / 8.5;
/// Radius (in scene pixels) of the 5-tap cross around the sun/moon center used to smoothly wink flares behind trunks.
const flare_occ_radius_px: f32 = 10.0;
/// Linear HDR threshold above which bright edges scatter red-orange light off the film base (35mm halation).
const halation_linear_thresh: f32 = 1.15;

/// Evaluate one restrained chromatic lens ghost disc centered at `ghost_uv` with slight radial RGB dispersion.
fn chromaticGhost(
    uv: Vec2,
    light_uv: Vec2,
    t_along_axis: f32,
    radius: f32,
    aspect: f32,
    ring_weight: f32,
) Vec3 {
    const center_x: f32 = 0.5;
    const center_y: f32 = 0.5;
    const axis_x: f32 = center_x - light_uv[0];
    const axis_y: f32 = center_y - light_uv[1];

    // Slight radial shift per channel gives authentic optical glass chromatic fringe.
    const gx_r: f32 = light_uv[0] + axis_x * (t_along_axis * 0.985);
    const gy_r: f32 = light_uv[1] + axis_y * (t_along_axis * 0.985);
    const gx_g: f32 = light_uv[0] + axis_x * t_along_axis;
    const gy_g: f32 = light_uv[1] + axis_y * t_along_axis;
    const gx_b: f32 = light_uv[0] + axis_x * (t_along_axis * 1.015);
    const gy_b: f32 = light_uv[1] + axis_y * (t_along_axis * 1.015);

    const inv_r: f32 = 1.0 / @max(radius, 1.0e-4);
    const xr: f32 = (uv[0] - gx_r) * aspect;
    const xg: f32 = (uv[0] - gx_g) * aspect;
    const xb: f32 = (uv[0] - gx_b) * aspect;
    const dr: f32 = sqrt(xr * xr + (uv[1] - gy_r) * (uv[1] - gy_r)) * inv_r;
    const dg: f32 = sqrt(xg * xg + (uv[1] - gy_g) * (uv[1] - gy_g)) * inv_r;
    const db: f32 = sqrt(xb * xb + (uv[1] - gy_b) * (uv[1] - gy_b)) * inv_r;

    const disc_r: f32 = clamp01(1.0 - dr * dr);
    const disc_g: f32 = clamp01(1.0 - dg * dg);
    const disc_b: f32 = clamp01(1.0 - db * db);
    const ring_r: f32 = exp(-((dr - 0.82) * (dr - 0.82)) * 22.0);
    const ring_g: f32 = exp(-((dg - 0.82) * (dg - 0.82)) * 22.0);
    const ring_b: f32 = exp(-((db - 0.82) * (db - 0.82)) * 22.0);

    return vec3(
        lerp(disc_r * disc_r, ring_r, ring_weight),
        lerp(disc_g * disc_g, ring_g, ring_weight),
        lerp(disc_b * disc_b, ring_b, ring_weight),
    );
}

/// Extract softly compressed linear HDR excess above `halation_linear_thresh` for tight emulsion halation.
fn halationExcess(tap: Vec) f32 {
    const lum: f32 = tap[0] * 0.28 + tap[1] * 0.62 + tap[2] * 0.10;
    const over: f32 = @max(lum - halation_linear_thresh, 0.0);
    return over / (1.0 + 0.16 * over);
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const uv: Vec2 = io_in.v_uv;
    const bloom_enabled_f: f32 = io_in.u.params[0];
    const eye_in_water: f32 = io_in.u.params[1];
    const time_sec: f32 = io_in.u.params[2];
    const exposure: f32 = io_in.u.params[3];

    const fire_glow: f32 = clamp01(io_in.u.fire_glow[0]);
    const sunset_amt: f32 = clamp01(io_in.u.fire_glow[1]);
    const god_ray_strength: f32 = io_in.u.fire_glow[2];
    const is_moon: f32 = io_in.u.fire_glow[3];

    const light_u: f32 = io_in.u.flare_params[0];
    const light_v: f32 = io_in.u.flare_params[1];
    const flare_intensity: f32 = io_in.u.flare_params[2];
    const aspect: f32 = io_in.u.flare_params[3];

    const gr_dx: f32 = io_in.u.texel_sizes[0] * 0.75;
    const gr_dy: f32 = io_in.u.texel_sizes[1] * 0.75;
    const scene_tx: f32 = io_in.u.texel_sizes[2];
    const scene_ty: f32 = io_in.u.texel_sizes[3];
    const occ_dx: f32 = scene_tx * flare_occ_radius_px;
    const occ_dy: f32 = scene_ty * flare_occ_radius_px;

    const stock_id: u32 = @trunc(clamp(io_in.u.film_params[0] + 0.5, 0.0, 6.0));
    const film_strength: f32 = clamp(io_in.u.film_params[1], 0.0, 2.0);
    const day_bright: f32 = io_in.u.film_params[2];
    const optics_ok: bool = io_in.u.film_params[3] > 0.5;
    const prof: film_look.FilmProfile = film_look.profileFor(stock_id);

    const dx: f32 = uv[0] - 0.5;
    const dy: f32 = uv[1] - 0.5;
    const edge_r: f32 = sqrt(dx * dx + dy * dy) * 2.0; // 0 at center, ~1.41 at corners

    // All render targets are single-mip (`mipmaps = 1`), so explicit LOD 0 keeps every tap WebGPU-uniform.
    const s: Vec = io_in.sceneLevel(uv, 0.0);
    const b: Vec = io_in.bloomLevel(uv, 0.0);

    var sr: f32 = s[0];
    const sg: f32 = s[1];
    var sb: f32 = s[2];

    // Whisper-subtle extreme-edge-only 70mm lateral chromatic aberration (`0.0 px` across inner 70% of viewport!).
    const edge_ca_t: f32 = clamp01((edge_r - 0.70) / 0.71);
    const ca_px: f32 = prof.edge_ca_px * film_strength * (edge_ca_t * edge_ca_t);
    if (optics_ok and ca_px > 0.02 and eye_in_water < 0.5) {
        const ca_du: f32 = dx * 2.0 * scene_tx * ca_px;
        const ca_dv: f32 = dy * 2.0 * scene_ty * ca_px;
        sr = io_in.sceneLevel(vec2(clamp01(uv[0] + ca_du), clamp01(uv[1] + ca_dv)), 0.0)[0];
        sb = io_in.sceneLevel(vec2(clamp01(uv[0] - ca_du), clamp01(uv[1] - ca_dv)), 0.0)[2];
    }

    // Decode full-res linear distance (`a > 0` solid/water, `<= 0` sky -> 96 m) for bilateral god-ray upscaling.
    const full_dist: f32 = if (s[3] > 0.02) @min(s[3], 96.0) else 96.0;

    // Depth-aware bilateral 4-tap tent upscale of quarter-res hybrid god rays (razor-sharp foreground tree edges!).
    const gr0: Vec = io_in.god_raysLevel(vec2(clamp01(uv[0] - gr_dx), clamp01(uv[1] - gr_dy)), 0.0);
    const gr1: Vec = io_in.god_raysLevel(vec2(clamp01(uv[0] + gr_dx), clamp01(uv[1] - gr_dy)), 0.0);
    const gr2: Vec = io_in.god_raysLevel(vec2(clamp01(uv[0] - gr_dx), clamp01(uv[1] + gr_dy)), 0.0);
    const gr3: Vec = io_in.god_raysLevel(vec2(clamp01(uv[0] + gr_dx), clamp01(uv[1] + gr_dy)), 0.0);
    const gw0: f32 = 1.0 / (1.0 + @abs(full_dist - gr0[3]) * 0.14);
    const gw1: f32 = 1.0 / (1.0 + @abs(full_dist - gr1[3]) * 0.14);
    const gw2: f32 = 1.0 / (1.0 + @abs(full_dist - gr2[3]) * 0.14);
    const gw3: f32 = 1.0 / (1.0 + @abs(full_dist - gr3[3]) * 0.14);
    const gw_inv: f32 = 1.0 / @max(gw0 + gw1 + gw2 + gw3, 1.0e-4);
    const gr_r: f32 = (gr0[0] * gw0 + gr1[0] * gw1 + gr2[0] * gw2 + gr3[0] * gw3) * gw_inv * god_ray_strength;
    const gr_g: f32 = (gr0[1] * gw0 + gr1[1] * gw1 + gr2[1] * gw2 + gr3[1] * gw3) * gw_inv * god_ray_strength;
    const gr_b: f32 = (gr0[2] * gw0 + gr1[2] * gw1 + gr2[2] * gw2 + gr3[2] * gw3) * gw_inv * god_ray_strength;

    // 5-tap cross occlusion around the sun/moon screen position (negative alpha encodes open sky transmittance).
    const occ_in: f32 = if (light_u >= -0.05 and light_u <= 1.05 and light_v >= -0.05 and light_v <= 1.05) 1.0 else 0.0;
    const oa0: f32 = clamp01(
        (-io_in.sceneLevel(vec2(clamp01(light_u), clamp01(light_v)), 0.0)[3] - sky_mask_bias) * sky_mask_inv_span,
    );
    const oa1: f32 = clamp01(
        (-io_in.sceneLevel(vec2(clamp01(light_u + occ_dx), clamp01(light_v)), 0.0)[3] - sky_mask_bias) *
            sky_mask_inv_span,
    );
    const oa2: f32 = clamp01(
        (-io_in.sceneLevel(vec2(clamp01(light_u - occ_dx), clamp01(light_v)), 0.0)[3] - sky_mask_bias) *
            sky_mask_inv_span,
    );
    const oa3: f32 = clamp01(
        (-io_in.sceneLevel(vec2(clamp01(light_u), clamp01(light_v + occ_dy)), 0.0)[3] - sky_mask_bias) *
            sky_mask_inv_span,
    );
    const oa4: f32 = clamp01(
        (-io_in.sceneLevel(vec2(clamp01(light_u), clamp01(light_v - occ_dy)), 0.0)[3] - sky_mask_bias) *
            sky_mask_inv_span,
    );
    const disc_vis: f32 = (oa0 * 0.36 + (oa1 + oa2 + oa3 + oa4) * 0.16) * occ_in;

    // Wide linear Black Pro-Mist diffusion from half-res Gaussian bloom (`bloom_a_rt`).
    const pro_mist_w: f32 = bloom_enabled_f * lerp(@as(f32, 0.32), prof.pro_mist, clamp01(film_strength));
    var r: f32 = (sr + b[0] * pro_mist_w + gr_r) * exposure;
    var g: f32 = (sg + b[1] * pro_mist_w + gr_g) * exposure;
    var bl: f32 = (sb + b[2] * pro_mist_w + gr_b) * exposure;

    // Dual-radius 35mm crimson-amber film halation (added in linear radiance BEFORE AgX highlight roll-off!).
    const eff_hal: f32 = prof.halation * film_strength;
    if (eff_hal > 0.004 and eye_in_water < 0.5) {
        var tight_hal: f32 = 0.0;
        if (optics_ok) {
            const hx: f32 = scene_tx * 2.4;
            const hy: f32 = scene_ty * 2.4;
            const h0: f32 = halationExcess(io_in.sceneLevel(vec2(clamp01(uv[0] + hx), clamp01(uv[1] + hy * 0.5)), 0.0));
            const h1: f32 = halationExcess(io_in.sceneLevel(vec2(clamp01(uv[0] - hx), clamp01(uv[1] - hy * 0.5)), 0.0));
            const h2: f32 = halationExcess(io_in.sceneLevel(vec2(clamp01(uv[0] - hx * 0.5), clamp01(uv[1] + hy)), 0.0));
            const h3: f32 = halationExcess(io_in.sceneLevel(vec2(clamp01(uv[0] + hx * 0.5), clamp01(uv[1] - hy)), 0.0));
            tight_hal = (h0 + h1 + h2 + h3) * 0.25;
        }
        const b_lum: f32 = b[0] * 0.2126 + b[1] * 0.7152 + b[2] * 0.0722;
        const wide_hal: f32 = @max(b_lum - 0.16, 0.0) * bloom_enabled_f;
        const hal_energy: f32 = (tight_hal * 0.36 + wide_hal * 0.44) * eff_hal * exposure;
        r += hal_energy * 1.00;
        g += hal_energy * 0.20;
        bl += hal_energy * 0.032;
    }

    // Tree-occluded Sun & Moon lens flares (starburst + anamorphic golden streak + 3 subtle chromatic ghosts).
    const active_flare: f32 = flare_intensity * disc_vis * (1.0 - eye_in_water);
    if (active_flare > 0.004) {
        const fc_r: f32 = io_in.u.flare_color[0];
        const fc_g: f32 = io_in.u.flare_color[1];
        const fc_b: f32 = io_in.u.flare_color[2];

        const vx: f32 = (uv[0] - light_u) * aspect;
        const vy: f32 = uv[1] - light_v;
        const dist_sq: f32 = vx * vx + vy * vy;
        const dist: f32 = sqrt(dist_sq);
        const inv_d: f32 = 1.0 / @max(dist, 1.0e-4);
        const ux: f32 = vx * inv_d;
        const uy: f32 = vy * inv_d;

        // Soft luminous corona around the unoccluded sun/moon disc.
        const corona: f32 = exp(-dist * 7.5) * 0.36 + exp(-dist * 2.6) * 0.09;

        // 6-ray trigonometric-free diffraction starburst along 0 deg, +60 deg, and -60 deg axes.
        const a0: f32 = @abs(uy);
        const a1: f32 = @abs(ux * 0.8660254 + uy * 0.5);
        const a2: f32 = @abs(ux * 0.8660254 - uy * 0.5);
        const min_ray: f32 = @min(a0, @min(a1, a2));
        const star_ray: f32 = exp(-min_ray * 38.0) * exp(-dist * 4.4) * (0.28 * (1.0 - is_moon * 0.55));

        // Subtle warm horizontal anamorphic streak strongest at golden hour / sunset.
        const anam_gain: f32 = (0.10 + 0.24 * sunset_amt) * (1.0 - is_moon * 0.70);
        const anam: f32 = exp(-@abs(vy) * 52.0) * exp(-@abs(vx) * 2.4) * anam_gain;

        // 3 restrained chromatic optical ghosts along the axis through screen center (solar only / faint lunar).
        const light_uv: Vec2 = vec2(light_u, light_v);
        const g1: Vec3 = chromaticGhost(uv, light_uv, 0.58, 0.055, aspect, 0.25);
        const g2: Vec3 = chromaticGhost(uv, light_uv, 1.38, 0.105, aspect, 0.75);
        const g3: Vec3 = chromaticGhost(uv, light_uv, 1.88, 0.042, aspect, 0.15);
        const ghost_scale: f32 = (1.0 - is_moon * 0.78) * active_flare;

        const core_flare: f32 = (corona + star_ray + anam) * active_flare;
        r += core_flare * fc_r + (g1[0] * 0.08 + g2[0] * 0.06 + g3[0] * 0.07) * ghost_scale * fc_r;
        g += core_flare * fc_g + (g1[1] * 0.07 + g2[1] * 0.05 + g3[1] * 0.08) * ghost_scale * fc_g;
        bl += core_flare * fc_b + (g1[2] * 0.09 + g2[2] * 0.08 + g3[2] * 0.06) * ghost_scale * fc_b;
    }

    // Subtle animated caustic shimmer + marine depth vignette when camera is submerged in water.
    if (eye_in_water > 0.5) {
        const vig: f32 = clamp01(1.0 - (dx * dx + dy * dy) * 1.15);
        const caust_a: f32 = sinRad(uv[0] * 18.0 + time_sec * 2.2) * sinRad(uv[1] * 14.0 - time_sec * 1.7);
        const caust_b: f32 = sinRad((uv[0] + uv[1]) * 12.0 + time_sec * 1.4);
        const shimmer: f32 = (0.5 + 0.5 * (caust_a * 0.6 + caust_b * 0.4)) * 0.018;
        r = r * 0.64 * vig + shimmer * 0.22;
        g = g * 0.92 * vig + shimmer * 0.80;
        bl = bl * 1.08 * vig + shimmer * 1.00;
    }

    // Scene-referred linear Rec.709 -> 70mm photochemical film emulsion & display sRGB output.
    const screen_px: Vec2 = vec2(uv[0] * io_in.u.screen_dims[0], uv[1] * io_in.u.screen_dims[1]);
    const mapped: Vec3 = film_look.applyFilmLook(
        vec3(r, g, bl),
        uv,
        screen_px,
        day_bright,
        time_sec,
        stock_id,
        film_strength,
    );
    var tr: f32 = mapped[0];
    var tg: f32 = mapped[1];
    var tb: f32 = mapped[2];

    // Subtle warm amber hearth glow around viewport rim beside an active campfire.
    if (fire_glow > 0.02) {
        const rim: f32 = clamp01((edge_r - 0.74) * 1.45) * fire_glow * 0.11;
        tr = clamp01(tr + rim * 1.00);
        tg = clamp01(tg + rim * 0.44);
        tb = clamp01(tb + rim * 0.09);
    }

    out.out_color = vec4(clamp01(tr), clamp01(tg), clamp01(tb), 1.0);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
