//! life_light_common_io - what `life_light_vs` hands to `life_light_fs`. Both name this one struct, so the two cannot
//! disagree.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;

pub const Interp = struct {
    color: Vec,
    /// Where in its square a pixel is, from -1 to 1 both ways.
    corner: Vec2,
};
