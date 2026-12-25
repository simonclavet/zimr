//! examples/cubyz/shaders/daylight.zig - how strong the sky, the sun and the moon shine on the land and on things.
//!
//! The numbers are brightnesses: what a picture's colors are multiplied with, beside the hour's own color. Both
//! shaders read them here (`land_shader.zig`, `entity_shader.zig`), and so does `../bounced_light_sources.zig`, which
//! tells the rays how much light there is.

const zm = @import("zm");
const Vec3 = zm.Vec3;
const vec3 = zm.vec3;

/// Of a face that sees no sky, by day.
pub const without_sky: f32 = 0.26;
/// What the whole sky adds to it.
pub const whole_sky: f32 = 0.48;
/// Of a face turned right at the sun, or at the moon by night, beside the sky's.
pub const sun: f32 = 0.76;
pub const moon: f32 = 0.26;
pub const moon_color: Vec3 = vec3(0.52, 0.66, 0.92);
