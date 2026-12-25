//! fluid_bg_common_io - fullscreen clip-space coordinates handed from `fluid_bg_vs` to `fluid_bg_fs`.
const zm = @import("zm");
const Vec2 = zm.Vec2;

pub const Interp = struct {
    /// Screen position in normalized device coordinates `[-1, 1] x [-1, 1]`.
    ndc: Vec2,
};
