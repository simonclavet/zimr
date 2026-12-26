//! examples/cubyz/shaders/trunk_cyl_vs.zig - smooth 12-sided root-flared cylindrical trunk generator.
//!
//! Expands each standing natural tree trunk instance into `12` radial sides x `2` vertical bands
//! (`144` vertices = `48` triangles, strictly CCW outward) with zero vertex buffers:
//!   - Band 0: flared root collar widening smoothly into soil/grass over the bottom `0.95 m`.
//!   - Band 1: gently tapered smooth cylindrical bark shaft with subtle organic curvature.
//!   - Smooth distance fade shrinks the cylinder neatly inside its underlying voxel trunk before culling.

const zm = @import("zm");
const Vec = zm.Vec;
const _f32 = zm._f32;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const lerp = zm.lerp;
const mulMatPoint = zm.mulMatPoint;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const shader_io = @import("trunk_cyl_vs_io.zig");
const shader_externs = @import("trunk_cyl_vs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

const radial_sides: u32 = 12;
const radial_sides_f: f32 = 12.0;
const two_pi: f32 = 6.283185307179586;

fn smoothstep(edge0: f32, edge1: f32, x: f32) f32 {
    const span: f32 = edge1 - edge0;
    const denom: f32 = if (@abs(span) < 1.0e-5) (if (span < 0.0) -1.0e-5 else 1.0e-5) else span;
    const t: f32 = clamp01((x - edge0) / denom);
    return t * t * (3.0 - 2.0 * t);
}

fn culledVertex() Out {
    return .{
        .position = vec4(0.0, 0.0, -2.0, 1.0),
        .uv_layer_ao = vec4(0.0, 0.0, 0.0, 1.0),
        .world_pos_sky = vec4(0.0, 0.0, 0.0, 1.0),
        .normal_height = vec4(0.0, 0.0, 1.0, 0.0),
    };
}

pub fn shaderMain(io_in: Io) Out {
    const vi: u32 = io_in.vertex_index();
    const inst: u32 = io_in.instance_index();

    // Unconditional SSBO reads at top of shaderMain before any branch.
    const pos_rad: Vec = io_in.trunks(inst * 2);
    const shape_meta: Vec = io_in.trunks(inst * 2 + 1);

    const cx: f32 = pos_rad[0];
    const cy: f32 = pos_rad[1];
    const z_bot: f32 = pos_rad[2];
    const shaft_r: f32 = pos_rad[3];

    const flare_extra: f32 = shape_meta[0];
    const height_m: f32 = shape_meta[1];
    const bark_layer: f32 = shape_meta[2];
    const sky_light: f32 = shape_meta[3];

    // Horizontal distance fade: smoothly shrink cylinder inside the voxel trunk before culling.
    const dx_eye: f32 = cx - io_in.u.camera_pos_time[0];
    const dy_eye: f32 = cy - io_in.u.camera_pos_time[1];
    const dist_xy: f32 = sqrt(dx_eye * dx_eye + dy_eye * dy_eye);
    const fade_start: f32 = io_in.u.fade_params[0];
    const fade_end: f32 = io_in.u.fade_params[1];
    const keep: f32 = 1.0 - smoothstep(fade_start, fade_end, dist_xy);
    if (keep <= 0.005 or height_m <= 0.05) {
        return culledVertex();
    }

    // 2 vertical bands x 12 radial sides x 6 vertices = 144 vertices total.
    const quad_idx: u32 = vi / 6;
    const tri_vert: u32 = vi - quad_idx * 6;
    const band: u32 = quad_idx / radial_sides;
    const side: u32 = quad_idx - band * radial_sides;

    // Two strictly CCW outward triangles: (s0,b0)->(s1,b0)->(s1,b1) and (s0,b0)->(s1,b1)->(s0,b1).
    var s_off: u32 = 0;
    var b_off: u32 = 0;
    if (tri_vert == 1) {
        s_off = 1;
        b_off = 0;
    } else if (tri_vert == 2 or tri_vert == 4) {
        s_off = 1;
        b_off = 1;
    } else if (tri_vert == 5) {
        s_off = 0;
        b_off = 1;
    }

    const side_idx: u32 = side + s_off;
    const ring_idx: u32 = band + b_off; // 0 = base, 1 = flare collar top, 2 = trunk top

    const angle: f32 = (_f32(side_idx) / radial_sides_f) * two_pi;
    const ca: f32 = cosRad(angle);
    const sa: f32 = sinRad(angle);

    // Subtle organic bark ridges around the root collar (4-lobe root buttress on grounded trunks).
    const buttress: f32 = 1.0 + 0.14 * cosRad(angle * 4.0 + (cx + cy) * 0.7);
    const collar_h: f32 = @min(0.95, height_m * 0.42);
    const shrink: f32 = lerp(@as(f32, 0.62), @as(f32, 1.0), keep);

    var z_rel: f32 = 0.0;
    var r_now: f32 = (shaft_r + flare_extra * buttress) * shrink;
    var nz_slope: f32 = 0.0;
    var root_ao: f32 = 1.0;

    if (ring_idx == 0) {
        z_rel = if (flare_extra > 0.01) -0.045 else -0.015;
        r_now = (shaft_r + flare_extra * buttress) * shrink;
        nz_slope = if (flare_extra > 0.01) 0.28 else 0.0;
        root_ao = if (flare_extra > 0.01) 0.66 else 0.90;
    } else if (ring_idx == 1) {
        z_rel = collar_h;
        r_now = shaft_r * shrink;
        nz_slope = if (flare_extra > 0.01) 0.08 else 0.0;
        root_ao = 0.96;
    } else {
        z_rel = height_m + 0.035;
        r_now = shaft_r * 0.96 * shrink;
        nz_slope = 0.02;
        root_ao = 1.00;
    }

    // Gentle deterministic organic trunk curvature (~1.8 cm bow along tall trunks, origin-rebase invariant).
    const abs_x: f32 = cx + io_in.u.origin_mod[0];
    const abs_y: f32 = cy + io_in.u.origin_mod[1];
    const h_frac: f32 = z_rel / @max(height_m, 0.2);
    const arch: f32 = sinRad(h_frac * 3.14159265) * @min(height_m * 0.008, 0.032) * keep;
    const bow_x: f32 = sinRad(abs_x * 0.73 + abs_y * 0.41) * arch;
    const bow_y: f32 = cosRad(abs_x * 0.51 - abs_y * 0.67) * arch;

    const wx: f32 = cx + bow_x + ca * r_now;
    const wy: f32 = cy + bow_y + sa * r_now;
    const wz: f32 = z_bot + z_rel;

    // Smooth interpolated outward cylindrical normal (eliminates all flat polygon faceting).
    const inv_n: f32 = 1.0 / sqrt(1.0 + nz_slope * nz_slope);
    const nx: f32 = ca * inv_n;
    const ny: f32 = sa * inv_n;
    const nz: f32 = nz_slope * inv_n;

    // Seam-free integer bark wraps around circumference matching exact voxel bark texel density.
    const u_wraps: f32 = if (shaft_r > 0.36) 8.0 else 4.0;
    const tex_u: f32 = (_f32(side_idx) / radial_sides_f) * u_wraps;
    const tex_v: f32 = -(z_bot + z_rel) * io_in.u.fade_params[2];

    return .{
        .position = mulMatPoint(io_in.u.view_proj, vec3(wx, wy, wz)),
        .uv_layer_ao = vec4(tex_u, tex_v, bark_layer, root_ao),
        .world_pos_sky = vec4(wx, wy, wz, sky_light),
        .normal_height = vec4(nx, ny, nz, z_rel),
    };
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
