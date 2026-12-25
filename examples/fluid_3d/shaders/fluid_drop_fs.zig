//! fluid_drop_fs - physically-inspired 3D liquid droplet fragment shader. Blends per-droplet sphere normals with the
//! GPU-smoothed fluid surface normal (`outward.xyz`) so thousands of coarse particles coalesce into a glossy, sunlit
//! liquid volume with Fresnel sky reflection, subsurface turquoise scatter, HDR sun glints, and whitewater foam.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp01 = zm.clamp01;
const dot3 = zm.dot3;
const length3 = zm.length3;
const pow = zm.pow;
const splat = zm.splat;
const shader_externs = @import("fluid_drop_fs_externs");

pub const Io = shader_externs.IoT(void);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    // Undo gentle spray elongation so the ellipse stays smoothly rounded.
    const stretch_inv: f32 = 1.0 / (1.0 + io_in.stretch * 0.65);
    const local_x: f32 = io_in.corner[0] * stretch_inv;
    const local_y: f32 = io_in.corner[1];
    const r_sq: f32 = local_x * local_x + local_y * local_y;
    const left: f32 = @max(1.0 - r_sq, 0.0);
    const dist: f32 = @sqrt(r_sq);

    // Smooth anti-aliased droplet boundary (softens interior blending, crisp on high-DPI displays).
    const edge_aa: f32 = clamp01((1.0 - dist) * @max(0.45 * io_in.pixels, 1.35));
    const soft_core: f32 = edge_aa * (0.55 + 0.45 * left);

    const heading: Vec2 = io_in.heading;
    const sphere_x: f32 = local_x * heading[0] - local_y * heading[1];
    const sphere_y: f32 = local_x * heading[1] + local_y * heading[0];
    const ball_n: Vec = .{ sphere_x, sphere_y, @sqrt(left), 0 };

    // Blend sphere normal with smoothed fluid surface normal where `skin` is strong -> cohesive glossy liquid skin!
    const skin: f32 = clamp01(io_in.outward[3]);
    const surf_w: f32 = 0.90 * skin;
    const surf_n: Vec = .{ io_in.outward[0], io_in.outward[1], io_in.outward[2], 0 };
    const blended: Vec = ball_n * splat(1.0 - surf_w) + surf_n * splat(surf_w);
    const normal: Vec = blended * splat(1.0 / @max(length3(blended), 1e-3));

    const sun_dir: Vec = .{ io_in.sun[0], io_in.sun[1], io_in.sun[2], 0 };
    const spec_mult: f32 = io_in.sun[3];
    const foam: f32 = io_in.color[3];
    const base_rgb: Vec = .{ io_in.color[0], io_in.color[1], io_in.color[2], 0 };
    const sky_rgb: Vec = .{ io_in.sky_tint[0], io_in.sky_tint[1], io_in.sky_tint[2], 0 };
    const metallic: f32 = io_in.sky_tint[3];

    // Diffuse sun + sky hemisphere + subtle backlit subsurface water glow.
    const ndotl: f32 = clamp01(0.75 * dot3(normal, sun_dir) + 0.25);
    const up_lit: f32 = clamp01(normal[1] * 0.5 + 0.5);
    const sss: f32 = (1.0 - foam) * (1.0 - metallic) * 0.20 * clamp01(0.6 - dot3(normal, sun_dir) * 0.4);
    const diff_light: f32 = 0.18 + 0.94 * ndotl + 0.16 * up_lit + sss;
    var lit: Vec = base_rgb * splat(diff_light);

    // Gate Fresnel & specular by surface `skin` so bulk interior keeps Beer-Lambert depth without dotty glints.
    const skin_gate: f32 = 0.08 + 0.92 * skin * skin;
    const ndotv: f32 = clamp01(normal[2]);
    const one_minus_v: f32 = 1.0 - ndotv;
    const fresnel_base: f32 = 0.04 + 0.58 * metallic;
    const fresnel: f32 = (fresnel_base + (1.0 - fresnel_base) * pow(one_minus_v, 3.6)) *
        (1.0 - foam * 0.85) * skin_gate;
    const env_col: Vec = sky_rgb * splat(0.55 + 0.70 * up_lit);
    lit = lit * splat(1.0 - fresnel * 0.75) + env_col * splat(fresnel * (0.95 + 0.65 * metallic));

    // Crisp Blinn-Phong HDR sun glint across the smoothed wave surface.
    const halfway: Vec = sun_dir + Vec{ 0, 0, 1, 0 };
    const ndoth: f32 = clamp01(dot3(normal, halfway) / @max(length3(halfway), 1e-3));
    const shininess: f32 = 28.0 + 48.0 * skin + 26.0 * metallic;
    const spec: f32 = pow(ndoth, shininess) * spec_mult * (1.0 - foam * 0.82) * skin_gate;
    lit += Vec{ 1.18, 1.12, 1.04, 0 } * splat(spec);

    // Premultiplied alpha compositing + optional luminous additive energy.
    const cover: f32 = clamp01(io_in.alpha * soft_core);
    const surface: Vec = lit * splat(cover);
    const emissive: Vec = base_rgb * splat(io_in.glow * left * left);

    var out: Out = undefined;
    out.final_color = .{ surface[0] + emissive[0], surface[1] + emissive[1], surface[2] + emissive[2], cover };
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
