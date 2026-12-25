//! examples/cubyz/shaders/hdr_composite_fs.zig - HDR bloom composite, underwater caustic veil,
//! the glow of a campfire at the picture's rim, and soft-shoulder filmic tone-mapping.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp01 = zm.clamp01;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const vec4 = zm.vec4;
const shader_io = @import("hdr_composite_fs_io.zig");
const shader_externs = @import("hdr_composite_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

/// Linear below `0.85` (preserving crisp voxel saturation) with a smooth asymptotic shoulder
/// above `0.85` so HDR flames, sparks, solar discs, and specular water glints roll off cleanly.
fn softShoulderToneMap(x_in: f32) f32 {
    const x: f32 = @max(x_in, 0.0);
    if (x <= 0.85) {
        return x;
    }
    const over: f32 = x - 0.85;
    return 0.85 + 0.15 * (over / (0.15 + over));
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const uv: Vec2 = io_in.v_uv;
    const s: Vec = io_in.scene(uv);
    const b: Vec = io_in.bloom(uv);

    const bloom_strength: f32 = io_in.u.params[0];
    const eye_in_water: f32 = io_in.u.params[1];
    const time_sec: f32 = io_in.u.params[2];
    const exposure: f32 = io_in.u.params[3];

    const fire_glow: f32 = clamp01(io_in.u.fire_glow[0]);

    var r: f32 = (s[0] + b[0] * bloom_strength) * exposure;
    var g: f32 = (s[1] + b[1] * bloom_strength) * exposure;
    var bl: f32 = (s[2] + b[2] * bloom_strength) * exposure;

    const dx: f32 = uv[0] - 0.5;
    const dy: f32 = uv[1] - 0.5;
    const edge_r: f32 = sqrt(dx * dx + dy * dy) * 2.0; // 0 at center, ~1.41 at corners

    // Subtle animated caustic shimmer + marine depth vignette when camera is submerged in water.
    if (eye_in_water > 0.5) {
        const vig: f32 = clamp01(1.0 - (dx * dx + dy * dy) * 1.15);
        const caust_a: f32 = sinRad(uv[0] * 18.0 + time_sec * 2.2) * sinRad(uv[1] * 14.0 - time_sec * 1.7);
        const caust_b: f32 = sinRad((uv[0] + uv[1]) * 12.0 + time_sec * 1.4);
        const shimmer: f32 = (0.5 + 0.5 * (caust_a * 0.6 + caust_b * 0.4)) * 0.06;
        r = r * 0.72 * vig + shimmer * 0.25;
        g = g * 0.94 * vig + shimmer * 0.80;
        bl = bl * 1.06 * vig + shimmer * 1.00;
    }

    // Tone-map into display [0, 1] before the glow at the rim.
    var tr: f32 = clamp01(softShoulderToneMap(r));
    var tg: f32 = clamp01(softShoulderToneMap(g));
    var tb: f32 = clamp01(softShoulderToneMap(bl));

    // Subtle warm amber hearth glow around viewport rim beside an active campfire.
    if (fire_glow > 0.02) {
        const rim: f32 = clamp01((edge_r - 0.72) * 1.45) * fire_glow * 0.14;
        tr = clamp01(tr + rim * 1.00);
        tg = clamp01(tg + rim * 0.48);
        tb = clamp01(tb + rim * 0.12);
    }

    out.out_color = vec4(clamp01(tr), clamp01(tg), clamp01(tb), 1.0);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
