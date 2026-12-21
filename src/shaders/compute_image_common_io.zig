//! src/shaders/compute_image_common_io.zig - the `Interp` varyings shared by
//! `compute_image_vs` and `compute_image_fs`.

const zm = @import("zm");
const Vec2 = zm.Vec2;

/// Normalized image coordinates flowing from `compute_image_vs` to `compute_image_fs`:
/// `(0, 0)` is the top-left pixel, `(1, 1)` is the bottom-right pixel.
pub const Interp = struct {
    uv: Vec2,
};
