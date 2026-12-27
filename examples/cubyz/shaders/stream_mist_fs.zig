//! examples/cubyz/shaders/stream_mist_fs.zig - wispy procedural waterfall plunge mist fragment shader.
//!
//! Pure-ALU swirling vapor puff silhouette (zero texture fetches, zero `discard`) composited with
//! premultiplied alpha into `hdr_scene_rt` so rising sunlit mist blends softly around wet canyon cliffs.

const zm = @import("zm");
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const exp = zm.exp;
const sinRad = zm.sinRad;
const smoothStep = zm.smoothStep;
const shader_externs = @import("stream_mist_fs_externs");

pub const Io = shader_externs.IoT(void);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const u: f32 = io_in.uv_age_seed[0];
    const v: f32 = io_in.uv_age_seed[1];
    const age: f32 = io_in.uv_age_seed[2];
    const seed: f32 = io_in.uv_age_seed[3];

    const r2: f32 = u * u + v * v;
    const radial: f32 = exp(-r2 * 3.1) * smoothStep(1.0, 0.22, r2);

    // Two-octave wispy turbulence breaks up circular edges into soft curling waterfall spray.
    const w1: f32 = 0.5 + 0.5 * sinRad(u * 3.4 + v * 2.6 + seed) * cosRad(u * 2.3 - v * 3.7 - seed * 0.7);
    const w2: f32 = 0.5 + 0.5 * sinRad(u * 6.8 - v * 5.2 - seed * 1.3 + age * 2.0);
    const wisp: f32 = 0.55 + 0.45 * (w1 * 0.65 + w2 * 0.35);

    const cover: f32 = clamp01(io_in.color_alpha[3] * radial * wisp);
    out.out_color = .{
        io_in.color_alpha[0] * cover,
        io_in.color_alpha[1] * cover,
        io_in.color_alpha[2] * cover,
        cover,
    };
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
