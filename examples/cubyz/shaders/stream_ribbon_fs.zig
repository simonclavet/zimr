//! examples/cubyz/shaders/stream_ribbon_fs.zig - animated distant waterfall & rapids ribbon fragment shader.
//! Renders scrolling whitewater threads over alpine turquoise water, softly feathered at the rocky banks and
//! crossfaded out smoothly (`fx_fog.z`) as the live GPU particle waterfall fades in.

const zm = @import("zm");
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const lerp = zm.lerp;
const sinRad = zm.sinRad;
const smoothStep = zm.smoothStep;
const shader_externs = @import("stream_ribbon_fs_externs");

pub const Io = shader_externs.IoT(void);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const u: f32 = io_in.uv_arc[0];
    const arc: f32 = io_in.uv_arc[1];
    const foam_base: f32 = io_in.fx_fog[0];
    const time_s: f32 = io_in.fx_fog[1];
    const fade_a: f32 = io_in.fx_fog[2];
    const fog_amt: f32 = clamp01(io_in.fx_fog[3]);
    const day: f32 = io_in.water_day[3];

    // Scrolling multi-band whitewater threads cascading downstream.
    const w1: f32 = 0.5 + 0.5 * sinRad(arc * 1.6 - time_s * 7.5 + sinRad(u * 5.2) * 1.4);
    const w2: f32 = 0.5 + 0.5 * sinRad(arc * 3.1 - time_s * 11.2 + u * 8.0);
    const streaks: f32 = w1 * 0.62 + w2 * 0.38;
    const foam: f32 = clamp01(foam_base * (0.55 + 0.65 * streaks) + streaks * 0.25);

    const foam_bright: f32 = 0.08 + 0.56 * day;
    const fm_r: f32 = lerp(0.58 * foam_bright, io_in.fog_spec[0] * 1.05, 0.35);
    const fm_g: f32 = lerp(0.62 * foam_bright, io_in.fog_spec[1] * 1.05, 0.35);
    const fm_b: f32 = lerp(0.66 * foam_bright, io_in.fog_spec[2] * 1.05, 0.35);
    const r: f32 = lerp(io_in.water_day[0], fm_r, foam);
    const g: f32 = lerp(io_in.water_day[1], fm_g, foam);
    const b: f32 = lerp(io_in.water_day[2], fm_b, foam);

    const fr: f32 = clamp(lerp(r, io_in.fog_spec[0], fog_amt), 0.0, 8.0);
    const fg: f32 = clamp(lerp(g, io_in.fog_spec[1], fog_amt), 0.0, 8.0);
    const fb: f32 = clamp(lerp(b, io_in.fog_spec[2], fog_amt), 0.0, 8.0);

    const bank_feather: f32 = 1.0 - smoothStep(0.52, 1.0, @abs(u));
    const cover: f32 = clamp01(fade_a * bank_feather * (0.62 + 0.36 * foam));
    out.out_color = .{ fr * cover, fg * cover, fb * cover, cover };
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
