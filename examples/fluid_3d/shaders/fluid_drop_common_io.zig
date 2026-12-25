//! fluid_drop_common_io - per-droplet shaded parameters handed from `fluid_drop_vs` to `fluid_drop_fs`.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;

pub const Interp = struct {
    /// Beer-Lambert fluid RGB color `(xyz)` and whitewater foam share `(w)`.
    color: Vec,
    /// Pixel offset from droplet center in droplet radii (stretched along velocity for airborne spray).
    corner: Vec2,
    /// Unit screen-space velocity heading `(right, up)`.
    heading: Vec2,
    /// Droplet diameter in pixels (for crisp edge anti-aliasing).
    pixels: f32,
    /// Base premultiplied opacity of this droplet.
    alpha: f32,
    /// Additive luminous energy share (for glowing liquid mode).
    glow: f32,
    /// Velocity elongation factor (0 for calm water, up to 1.1 for fast spray).
    stretch: f32,
    /// Smoothed outward fluid surface normal in view space `(xyz)` and surface skin weight `(w)`.
    outward: Vec,
    /// Sun direction in view space `(xyz)` and specular gloss multiplier `(w)`.
    sun: Vec,
    /// Fresnel sky reflection tint `(xyz)` and metallic mirror weight `(w)`.
    sky_tint: Vec,
};
