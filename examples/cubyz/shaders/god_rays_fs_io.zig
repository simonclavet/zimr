//! examples/cubyz/shaders/god_rays_fs_io.zig - quarter-res hybrid 3D shadow-map + screen-space
//! volumetric crepuscular light shafts FS schema.
//!
//! Combines:
//!   1. True 3D volumetric raymarching against `sun_shadow` (`1024x1024` orthographic shadow map) through
//!      exponential valley mist and forest aerosols -- producing slanted golden sunbeams and silver moonbeams
//!      between pine trunks at ALL 360-degree camera angles;
//!   2. Screen-space radial crepuscular shafts sampling `scene.a` (`-10..-12` on open sky/sun/moon, attenuated
//!      by 3D volumetric clouds) so cloud breaks and distant mountain ridges cast sweeping sky rays.
//! Outputs linear quarter-res march distance in `out_color.a` for bilateral depth-aware upscaling.

const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const shader = @import("shader_interface");

pub const Inputs = struct {
    v_uv: Vec2,
};

pub const Outputs = struct {
    out_color: Vec,
};

pub const Samplers = struct {
    /// Full-res `.rgba16_float` HDR scene: `a > 0` is linear distance (m), `a < 0` is negative sky transmittance.
    scene: shader.Sampler2D(.albedo, .{}),
    /// `1024x1024` directional sun/moon shadow map shared with terrain/entities for true 3D volumetric beams.
    sun_shadow: shader.Sampler2D(.albedo, .{}),
};

pub const Ubo = struct {
    /// x = light_u, y = light_v (projected screen UV), z = radial_intensity (0..1), w = radial_density_scale.
    light_uv_params: Vec,
    /// rgb = HDR volumetric & crepuscular shaft tint, w = viewport aspect (w/h).
    shaft_color_aspect: Vec,
    /// x = target_width, y = target_height, z = time_sec, w = radial_source_spread (inv sq angular radius).
    res_time: Vec,
    /// xyz = unit camera forward vector (Z-up), w = tan(fovy / 2).
    cam_forward_tan: Vec,
    /// xyz = unit camera right vector, w = aspect ratio (width / height).
    cam_right_aspect: Vec,
    /// xyz = unit camera up vector, w = 3D volumetric raymarch step count dial (0..18).
    cam_up_steps: Vec,
    /// xyz = floating-origin-local camera eye position, w = valley mist base local Z (m).
    camera_pos_mist_z: Vec,
    /// xyz = unit vector toward active celestial body (sun/moon), w = live valley mist density (`1 / m`).
    active_light_mist: Vec,
    /// x = shadow_map_enabled (0/1), y = vol_3d_intensity, z = mist_falloff_inv_m, w = sunset_amount (0..1).
    vol_params: Vec,
    /// Texel-snapped orthographic light-space view-projection matrix matching `sun_shadow_rt`.
    sun_light_vp: Mat,
};
