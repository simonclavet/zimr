//! examples/cubyz/shaders/stream_smooth_thick_fs.zig - Desktop Rich SSFR additive optical thickness & fire FS.
//!
//! Drawn with `BlendMode.additive` (`out.rgb = src.rgb * src.a + dst.rgb`, `out.a = src.a + dst.a`) and
//! hardware read-only depth testing against `hdr_scene_rt.depth_view`:
//!   - `R`: accumulated water optical thickness in meters (drives physical Beer-Lambert turquoise-to-sapphire)
//!   - `G`: accumulated foam aeration weight
//!   - `B`: accumulated campfire warmth luminance for nighttime waterfall glow
//!   - `A`: accumulated soft radial coverage for silky feathered spray borders

const zm = @import("zm");
const clamp01 = zm.clamp01;
const vec4 = zm.vec4;
const shader_externs = @import("stream_smooth_thick_fs_externs");

pub const Io = shader_externs.IoT(void);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const stretch: f32 = io_in.fluid_props[2];
    const stretch_inv: f32 = 1.0 / (1.0 + stretch * 0.52);
    const lx: f32 = io_in.sphere_info[0] * stretch_inv;
    const ly: f32 = io_in.sphere_info[1];
    const r_sq: f32 = lx * lx + ly * ly;
    const left: f32 = @max(1.0 - r_sq, 0.0);
    const weight: f32 = left * left * clamp01(io_in.fluid_props[3]);

    const thick_m: f32 = io_in.sphere_info[3] * 1.35;
    const foam_w: f32 = io_in.fluid_props[0] * 0.72;
    const fire_luma: f32 = io_in.fire_glow[0] * 0.55 + io_in.fire_glow[1] * 0.35 + io_in.fire_glow[2] * 0.10;
    out.out_color = vec4(thick_m, foam_w, fire_luma, weight);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
