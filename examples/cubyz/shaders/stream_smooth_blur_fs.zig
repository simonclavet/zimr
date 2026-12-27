//! examples/cubyz/shaders/stream_smooth_blur_fs.zig - 11-tap separable narrow-range fluid depth filter.
//!
//! Implements Truong & Yuksel's narrow-range bilateral depth filter on `.rgba16_float` (`R = eye_depth`,
//! `G = foam`, `B = exposure`, `A = valid`): smoothly merges nearby droplets within `params.z` meters
//! into a continuous glossy liquid curtain while preserving crisp silhouettes against air and cliffs.
//! All 11 texture samples execute strictly in top-level uniform control flow (`spv2wgsl --strict`).

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const exp = zm.exp;
const vec2 = zm.vec2;
const vec4 = zm.vec4;
const shader_io = @import("stream_smooth_blur_fs_io.zig");
const shader_externs = @import("stream_smooth_blur_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

fn accumTap(
    tap: Vec,
    center_z: f32,
    range_m: f32,
    inv_sig2: f32,
    w_spatial: f32,
    sum_z: *f32,
    sum_f: *f32,
    sum_e: *f32,
    sum_w: *f32,
) void {
    if (tap[3] > 0.5) {
        const dz: f32 = tap[0] - center_z;
        const abs_dz: f32 = @abs(dz);
        if (abs_dz < range_m) {
            const w: f32 = w_spatial * exp(-dz * dz * inv_sig2);
            sum_z.* += tap[0] * w;
            sum_f.* += tap[1] * w;
            sum_e.* += tap[2] * w;
            sum_w.* += w;
        }
    }
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const uv: Vec2 = io_in.v_uv;
    const dx: f32 = io_in.u.params[0];
    const dy: f32 = io_in.u.params[1];
    const range_m: f32 = @max(io_in.u.params[2], 0.10);
    const sig_r: f32 = @max(io_in.u.params[3], 0.05);
    const inv_sig2: f32 = 1.0 / (2.0 * sig_r * sig_r);

    // Sample all 11 taps unconditionally before any branch to guarantee uniform control flow in WGSL.
    // Non-uniform spacing spans +/-10 texels (21x21 effective footprint) to fuse foreground 8k droplets seamlessly.
    const c0: Vec = io_in.src(uv);
    const p1: Vec = io_in.src(vec2(uv[0] + dx * 1.0, uv[1] + dy * 1.0));
    const n1: Vec = io_in.src(vec2(uv[0] - dx * 1.0, uv[1] - dy * 1.0));
    const p2: Vec = io_in.src(vec2(uv[0] + dx * 2.5, uv[1] + dy * 2.5));
    const n2: Vec = io_in.src(vec2(uv[0] - dx * 2.5, uv[1] - dy * 2.5));
    const p3: Vec = io_in.src(vec2(uv[0] + dx * 4.5, uv[1] + dy * 4.5));
    const n3: Vec = io_in.src(vec2(uv[0] - dx * 4.5, uv[1] - dy * 4.5));
    const p4: Vec = io_in.src(vec2(uv[0] + dx * 7.0, uv[1] + dy * 7.0));
    const n4: Vec = io_in.src(vec2(uv[0] - dx * 7.0, uv[1] - dy * 7.0));
    const p5: Vec = io_in.src(vec2(uv[0] + dx * 10.0, uv[1] + dy * 10.0));
    const n5: Vec = io_in.src(vec2(uv[0] - dx * 10.0, uv[1] - dy * 10.0));

    if (c0[3] < 0.5) {
        out.out_color = vec4(0.0, 0.0, 0.0, 0.0);
        return out;
    }

    const cz: f32 = c0[0];
    var sum_z: f32 = cz;
    var sum_f: f32 = c0[1];
    var sum_e: f32 = c0[2];
    var sum_w: f32 = 1.0;

    accumTap(p1, cz, range_m, inv_sig2, 0.94, &sum_z, &sum_f, &sum_e, &sum_w);
    accumTap(n1, cz, range_m, inv_sig2, 0.94, &sum_z, &sum_f, &sum_e, &sum_w);
    accumTap(p2, cz, range_m, inv_sig2, 0.78, &sum_z, &sum_f, &sum_e, &sum_w);
    accumTap(n2, cz, range_m, inv_sig2, 0.78, &sum_z, &sum_f, &sum_e, &sum_w);
    accumTap(p3, cz, range_m, inv_sig2, 0.56, &sum_z, &sum_f, &sum_e, &sum_w);
    accumTap(n3, cz, range_m, inv_sig2, 0.56, &sum_z, &sum_f, &sum_e, &sum_w);
    accumTap(p4, cz, range_m, inv_sig2, 0.34, &sum_z, &sum_f, &sum_e, &sum_w);
    accumTap(n4, cz, range_m, inv_sig2, 0.34, &sum_z, &sum_f, &sum_e, &sum_w);
    accumTap(p5, cz, range_m, inv_sig2, 0.16, &sum_z, &sum_f, &sum_e, &sum_w);
    accumTap(n5, cz, range_m, inv_sig2, 0.16, &sum_z, &sum_f, &sum_e, &sum_w);

    const inv_w: f32 = 1.0 / @max(sum_w, 1.0e-5);
    out.out_color = vec4(sum_z * inv_w, sum_f * inv_w, sum_e * inv_w, 1.0);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
