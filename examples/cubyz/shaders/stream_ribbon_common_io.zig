//! examples/cubyz/shaders/stream_ribbon_common_io.zig - shared interpolants for the distant waterfall & rapids ribbon.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;

pub const Interp = struct {
    /// `(across_u in [-1, 1], arc_m downstream distance)`.
    uv_arc: Vec2,
    /// `(foam_weight 0..1, time_sec, fade_alpha 0..1, fog_amount 0..1)`.
    fx_fog: Vec,
    /// Shaded HDR alpine water + sky reflection tint (`xyz`) and day brightness (`w`).
    water_day: Vec,
    /// Fog target RGB (`xyz`) and sun specular glint intensity (`w`).
    fog_spec: Vec,
};
