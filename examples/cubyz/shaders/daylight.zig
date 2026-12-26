//! examples/cubyz/shaders/daylight.zig - linear Rec.709 sky, sun, and moon irradiance on land and entities.
//!
//! All values are scene-referred linear light multipliers applied alongside the hour's linear atmosphere colors
//! (`evaluateAtmosphere` in `../renderer.zig`). Both shaders (`land_shader.zig`, `entity_shader.zig`,
//! `flora_frond_fs.zig`, `trunk_cyl_fs.zig`) and bounced-light GI (`../bounced_light_sources.zig`) share this file.

const zm = @import("zm");
const Vec3 = zm.Vec3;
const vec3 = zm.vec3;

/// Base linear indirect fill on a face that sees no open sky, by day.
pub const without_sky: f32 = 0.14;
/// Additional linear sky dome irradiance on a face open to the whole hemisphere.
pub const whole_sky: f32 = 0.62;
/// Direct linear solar irradiance on a face turned right at the sun, beside the sky dome.
pub const sun: f32 = 1.85;
/// Direct linear lunar irradiance on a face turned right at the moon at night.
pub const moon: f32 = 0.42;
/// Linear Rec.709 silver-blue moonlight chromaticity.
pub const moon_color: Vec3 = vec3(0.22, 0.38, 0.85);
