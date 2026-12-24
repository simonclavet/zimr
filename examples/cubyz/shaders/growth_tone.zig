//! examples/cubyz/shaders/growth_tone.zig - grass and leaves are not equally green everywhere.
//!
//! The pictures of all that grows have their own colors. Over some twenty meters those change a little, from a fresh,
//! bluish green to a dry, yellowish one, so that no meadow is one green carpet and no two birches are quite alike.
//! The land's shader and the game, for the trees that fall, ask this file.

const zm = @import("zm");
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const pi = zm.pi;
const sinRad = zm.sinRad;
const vec3 = zm.vec3;

/// After so many meters along x or y all begins anew. A place in the world may therefore come here less any number of
/// whole turns, as a small number that a GPU keeps exact.
pub const turn_m: f32 = 1024.0;
const rad_per_m: f32 = 2.0 * pi / turn_m;

/// What the colors of something that grows at `place` are multiplied by: a place in the world seen from above, in
/// meters, less whole turns of `turn_m`.
pub fn toneAt(place: Vec2) Vec3 {
    const x: f32 = place[0] * rad_per_m;
    const y: f32 = place[1] * rad_per_m;
    const wide: f32 = sinRad(19.0 * x + 8.0 * y) * sinRad(23.0 * y - 11.0 * x);
    const narrow: f32 = sinRad(61.0 * x - 37.0 * y) * sinRad(41.0 * x + 67.0 * y);
    const dryness: f32 = 0.65 * wide + 0.35 * narrow;
    return vec3(1.0 + 0.18 * dryness, 1.0 + 0.04 * dryness, 1.0 - 0.16 * dryness);
}
