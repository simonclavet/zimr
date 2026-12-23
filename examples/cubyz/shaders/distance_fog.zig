//! examples/cubyz/shaders/distance_fog.zig - the one distance fog of the outdoors.
//!
//! The ground, the water, the creatures and the sky below the horizon all end in the same fog. Every fragment shader
//! that draws one of them takes the fog from here, so that they reach the same color at the same distance: where the
//! view ends, nothing stands out from the sky behind it.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const clamp01 = zm.clamp01;
const sqrt = zm.sqrt;
const vec3 = zm.vec3;

/// How much the fog hides of what lies `distance_m` from the eye: nothing up to `start_m`, everything from `end_m` on.
pub fn fogAmount(distance_m: f32, start_m: f32, end_m: f32) f32 {
    const into_the_fog: f32 = clamp01((distance_m - start_m) / @max(end_m - start_m, 1.0));
    return into_the_fog * sqrt(sqrt(into_the_fog));
}

/// The light that the sun, and the moon opposite it, spread in the haze around them, seen along the unit vector
/// `direction`. The sky shows it, so the fog has to show it too: without it, the farthest hills stand as dark boxes in
/// front of the evening's glow. `sun_dir` holds the unit vector toward the sun and, in w, the moon's strength.
pub fn hazeGlow(direction: Vec3, sun_dir: Vec, sun_strength: f32) Vec3 {
    const sun_cos: f32 = direction[0] * sun_dir[0] + direction[1] * sun_dir[1] + direction[2] * sun_dir[2];
    const toward: f32 = @abs(sun_cos);
    const toward_2: f32 = toward * toward;
    const toward_4: f32 = toward_2 * toward_2;
    const toward_10: f32 = toward_4 * toward_4 * toward_2;
    const sun: f32 = if (sun_cos > 0.0) toward_10 * sun_strength else 0.0;
    const moon: f32 = if (sun_cos > 0.0) 0.0 else toward_10 * toward_4 * sun_dir[3];
    return vec3(sun + moon * 0.56, sun * 0.62 + moon * 0.68, sun * 0.28 + moon * 0.96);
}
