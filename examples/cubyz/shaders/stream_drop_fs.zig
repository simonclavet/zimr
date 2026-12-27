//! examples/cubyz/shaders/stream_drop_fs.zig - HDR alpine waterfall & rocky stream droplet fragment shader.
//!
//! Blends per-droplet sphere normals with the GPU-smoothed fluid surface normal (`outward.xyz`) so coarse
//! 2k-4k particles coalesce into a glossy, sun-sparkled alpine stream with Fresnel sky reflection, turquoise
//! subsurface glow, frothy whitewater foam, campfire glints, and OFT valley mist / distance fog.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const dot3 = zm.dot3;
const length3 = zm.length3;
const lerp = zm.lerp;
const pow = zm.pow;
const smoothStep = zm.smoothStep;
const splat = zm.splat;
const water_shade = @import("water_surface_shading.zig");
const shader_externs = @import("stream_drop_fs_externs");

pub const Io = shader_externs.IoT(void);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const stretch: f32 = io_in.fire_stretch[3];
    const stretch_inv: f32 = 1.0 / (1.0 + stretch * 0.55);
    const local_x: f32 = io_in.corner[0] * stretch_inv;
    const local_y: f32 = io_in.corner[1];
    const r_sq: f32 = local_x * local_x + local_y * local_y;
    const left: f32 = @max(1.0 - r_sq, 0.0);
    const dist: f32 = @sqrt(r_sq);

    // Smooth liquid radial falloff modulated by organic cellular lace so aerated whitewater breaks up into
    // crisp rushing foam threads and wispy spray edges instead of smooth uniform ovals.
    const foam: f32 = io_in.color_foam[3];
    const lace_web: f32 = water_shade.lacyFoamWeb(io_in.flow_uv[0], io_in.flow_uv[1], 0.0, 0.0, 1.0);
    const edge_aa: f32 = clamp01((1.0 - dist) * @max(0.55 * io_in.pixels, 1.65));
    const spray_erode: f32 = lerp(@as(f32, 1.0), smoothStep(0.18, 0.82, lace_web + left * 0.65), foam * 0.62);
    const soft_core: f32 = edge_aa * left * (0.55 + 0.45 * left) * spray_erode;

    const heading: Vec2 = io_in.heading;
    const sphere_x: f32 = local_x * heading[0] - local_y * heading[1];
    const sphere_y: f32 = local_x * heading[1] + local_y * heading[0];
    const ball_n: Vec = .{ sphere_x, sphere_y, @sqrt(left), 0 };

    // Blend sphere normal with smoothed fluid surface normal where `skin` is strong -> continuous glossy liquid.
    const skin: f32 = clamp01(io_in.outward[3]);
    const surf_w: f32 = 0.85 * skin;
    const surf_n: Vec = .{ io_in.outward[0], io_in.outward[1], io_in.outward[2], 0 };
    const blended: Vec = ball_n * splat(1.0 - surf_w) + surf_n * splat(surf_w);
    const normal: Vec = blended * splat(1.0 / @max(length3(blended), 1.0e-3));

    const sun_dir: Vec = .{ io_in.sun_spec[0], io_in.sun_spec[1], io_in.sun_spec[2], 0 };
    const spec_mult: f32 = io_in.sun_spec[3];
    const sun_rgb: Vec = .{ io_in.sun_rgb_day[0], io_in.sun_rgb_day[1], io_in.sun_rgb_day[2], 0 };
    const day_bright: f32 = io_in.sun_rgb_day[3];
    const sky_rgb: Vec = .{ io_in.sky_fog[0], io_in.sky_fog[1], io_in.sky_fog[2], 0 };
    const fog_amt: f32 = clamp01(io_in.sky_fog[3]);
    const fog_rgb: Vec = .{ io_in.fog_alpha[0], io_in.fog_alpha[1], io_in.fog_alpha[2], 0 };
    const lace_lift: f32 = clamp01(foam * smoothStep(0.35, 0.88, lace_web) * 0.55);
    const base_rgb: Vec = .{
        lerp(io_in.color_foam[0], 0.68, lace_lift),
        lerp(io_in.color_foam[1], 0.72, lace_lift),
        lerp(io_in.color_foam[2], 0.76, lace_lift),
        0,
    };

    // Linear Rec.709 alpine outdoor lighting: sun/moon diffuse + hemisphere sky bounce + subtle aqua subsurface.
    const ndotl: f32 = clamp01(0.68 * dot3(normal, sun_dir) + 0.32);
    const up_lit: f32 = clamp01(normal[1] * 0.5 + 0.5);
    const sss: f32 = (1.0 - foam * 0.65) * 0.24 * clamp01(0.65 - dot3(normal, sun_dir) * 0.35) * day_bright;
    const direct: Vec = sun_rgb * splat(0.76 * ndotl * day_bright);
    const ambient: Vec = sky_rgb * splat(0.24 + 0.34 * up_lit) +
        Vec{ 0.004 * sss, 0.055 * sss, 0.088 * sss, 0 } + splat(0.012 * day_bright);
    var lit: Vec = base_rgb * (direct + ambient);

    // Glossy Fresnel sky reflection & sparkling sun glints over liquid surfaces (linear HDR calibrated).
    const skin_gate: f32 = 0.28 + 0.72 * skin;
    const ndotv: f32 = clamp01(normal[2]);
    const fresnel: f32 = (0.06 + 0.78 * pow(1.0 - ndotv, 3.2)) * (1.0 - foam * 0.72) * skin_gate;
    const env_col: Vec = sky_rgb * splat(0.42 + 0.38 * up_lit);
    lit = lit * splat(1.0 - fresnel * 0.56) + env_col * splat(fresnel * 0.78);

    const halfway: Vec = sun_dir + Vec{ 0, 0, 1, 0 };
    const ndoth: f32 = clamp01(dot3(normal, halfway) / @max(length3(halfway), 1.0e-3));
    const shininess: f32 = 48.0 + 56.0 * skin;
    const spec: f32 = pow(ndoth, shininess) * spec_mult * 1.45 * (1.0 - foam * 0.64) * skin_gate;
    lit += sun_rgb * splat(spec);

    // Add nearby campfire warmth sparkle at night.
    lit += Vec{ io_in.fire_stretch[0], io_in.fire_stretch[1], io_in.fire_stretch[2], 0 };

    // Blend cleanly into OFT's shared valley mist and distance fog.
    const fogged_r: f32 = clamp(lerp(lit[0], fog_rgb[0], fog_amt), 0.0, 8.0);
    const fogged_g: f32 = clamp(lerp(lit[1], fog_rgb[1], fog_amt), 0.0, 8.0);
    const fogged_b: f32 = clamp(lerp(lit[2], fog_rgb[2], fog_amt), 0.0, 8.0);

    // Premultiplied alpha compositing into `hdr_scene_rt`: clear translucent blue water + bright frothy whitewater.
    const foam_density: f32 = 0.46 + 0.38 * foam;
    const cover: f32 = clamp01(io_in.fog_alpha[3] * soft_core * foam_density);
    out.out_color = .{ fogged_r * cover, fogged_g * cover, fogged_b * cover, cover };
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
