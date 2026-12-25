//! life_ball_fs - one particle: a ball in the light of a sun, or a faint light of its own, or something between. And
//! the flame behind it, if it has one.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp01 = zm.clamp01;
const dot = zm.dot;
const dot3 = zm.dot3;
const length3 = zm.length3;
const pow = zm.pow;
const splat = zm.splat;
const shader_externs = @import("life_ball_fs_externs");

pub const Io = shader_externs.IoT(void);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    const corner: Vec2 = io_in.corner;
    const heading: Vec2 = io_in.heading;
    const from_middle: f32 = dot(corner, corner);
    const left: f32 = @max(1 - from_middle, 0);
    const color: Vec = io_in.color;
    const outward: Vec = io_in.outward;

    // A ball looks to all sides. On a creature's skin it looks more to where the skin does: a hundred balls are one
    // body then, with a bright side and a dark one.
    const right: f32 = corner[0] * heading[0] - corner[1] * heading[1];
    const up: f32 = corner[0] * heading[1] + corner[1] * heading[0];
    const ball: Vec = .{ right, up, @sqrt(left), 0 };
    const mixed: Vec = ball * splat(0.75) + Vec{ outward[0], outward[1], outward[2], 0 } * splat(0.75);
    const normal: Vec = mixed * splat(1 / @max(length3(mixed), 1e-3));
    const sunlight: f32 = clamp01(0.85 * dot3(normal, io_in.sun) + 0.15);
    // Light from behind goes around the edge.
    const edge: f32 = 1 - clamp01(normal[2]);
    const lit: f32 = 0.05 + 1.3 * sunlight + 0.3 * edge * edge * edge;
    // The sun itself, small, on what is smooth: seen where a ball looks half-way between it and the eye.
    const halfway: Vec = io_in.sun + Vec{ 0, 0, 1, 0 };
    const mirrored: f32 = clamp01(dot3(normal, halfway) / @max(length3(halfway), 1e-3));
    const cover: f32 = io_in.solid * clamp01((1 - @sqrt(from_middle)) * 0.5 * io_in.pixels);
    const surface: Vec = (color * splat(lit) + splat(0.8 * pow(mirrored, 50))) * splat(cover);

    // The flame is hottest at the ball, and narrower and fainter the farther back.
    const back: f32 = clamp01(-corner[0] / (1 + io_in.flame));
    const width: f32 = 1 - 0.8 * back;
    const inside: f32 = clamp01(1 - corner[1] * corner[1] / (width * width)) * clamp01(1 - corner[0]);
    const hot: f32 = outward[3] * inside * inside * (1 - back) * (1 - back);
    const fire: Vec = (color * splat(0.6) + Vec{ 0.35, 0.6, 1, 0 } * splat(1 - back)) * splat(hot);

    const light: Vec = color * splat(io_in.light * left * left) + fire;
    var out: Out = undefined;
    // Light is added to what is behind it. A surface hides it.
    out.final_color = .{ surface[0] + light[0], surface[1] + light[1], surface[2] + light[2], cover };
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
