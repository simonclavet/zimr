//! examples/cubyz/shaders/stream_mist_common_io.zig - interpolants for rising sunlit waterfall plunge mist.
const zm = @import("zm");
const Vec = zm.Vec;

pub const Interp = struct {
    /// xy = quad local coords in `[-1..1]`, z = normalized puff age `[0..1]`, w = unique swirl seed.
    uv_age_seed: Vec,
    /// rgb = linear HDR backlit mist color (fog-blended), a = peak premultiplied puff opacity.
    color_alpha: Vec,
};
