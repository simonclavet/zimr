//! examples/cubyz/shaders/stream_smooth_splat_common_io.zig - interpolants for Desktop Rich SSFR splatting.
const zm = @import("zm");
const Vec = zm.Vec;

pub const Interp = struct {
    /// xy = stretched local quad coords in `[-1..1]`, z = sphere eye-depth center (m), w = sphere radius (m).
    sphere_info: Vec,
    /// x = foam [0, 1], y = surface exposure [0, 1], z = velocity stretch, w = presence alpha [0, 1].
    fluid_props: Vec,
    /// rgb = nearest campfire linear glow, a = unused.
    fire_glow: Vec,
};
