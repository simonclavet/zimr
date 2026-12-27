//! examples/cubyz/shaders/stream_drop_common_io.zig - interpolants between `stream_drop_vs` and `stream_drop_fs`.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;

pub const Interp = struct {
    /// Linear base alpine water/foam RGB (`xyz`) and whitewater foam fraction `0..1` (`w`).
    color_foam: Vec,
    /// Stretched local quad coordinates `(along, across)` in `[-1..1]`.
    corner: Vec2,
    /// Unit screen-space flow heading for reconstructing sphere normals.
    heading: Vec2,
    /// View-space smoothed outward fluid surface normal (`xyz`) and surface skin factor (`w`).
    outward: Vec,
    /// View-space active light (sun/moon) direction (`xyz`) and specular scale (`w`).
    sun_spec: Vec,
    /// Active light HDR RGB (`xyz`) and day brightness (`w`).
    sun_rgb_day: Vec,
    /// Sky/fog reflection color (`xyz`) and combined distance+valley fog amount (`w`).
    sky_fog: Vec,
    /// Fog haze target color (`xyz`) and premultiplied droplet alpha (`w`).
    fog_alpha: Vec,
    /// Campfire specular glint HDR RGB (`xyz`) and velocity stretch factor (`w`).
    fire_stretch: Vec,
    /// Droplet diameter in pixels for smooth anti-aliased silhouettes.
    pixels: f32,
    /// Flow-scrolled local droplet texture coordinates for procedural lacy cellular whitewater breakup.
    flow_uv: Vec2,
};
