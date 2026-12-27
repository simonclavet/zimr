//! examples/cubyz/shaders/stream_smooth_depth_fs.zig - Desktop Rich SSFR frontmost eye-depth splat FS.
//!
//! Drawn back-to-front (from `stream_fluid_kernels`'s radix-sorted `places`) with `BlendMode.alpha` and
//! hardware read-only depth testing against `hdr_scene_rt.depth_view` (ZERO `discard`, ZERO scene-depth copy!).
//! Inside the droplet silhouette (`r_sq < 1.0`), `alpha = 1.0` overwrites further droplets with the exact
//! frontmost sphere surface eye-depth `R`, foam `G`, and surface exposure `B`; outside `r_sq >= 1.0`,
//! `alpha = 0.0` leaves the destination pixel untouched.

const zm = @import("zm");
const sqrt = zm.sqrt;
const vec4 = zm.vec4;
const shader_externs = @import("stream_smooth_depth_fs_externs");

pub const Io = shader_externs.IoT(void);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const stretch: f32 = io_in.fluid_props[2];
    const stretch_inv: f32 = 1.0 / (1.0 + stretch * 0.52);
    const lx: f32 = io_in.sphere_info[0] * stretch_inv;
    const ly: f32 = io_in.sphere_info[1];
    const r_sq: f32 = lx * lx + ly * ly;

    if (r_sq >= 1.0 or io_in.fluid_props[3] <= 0.02) {
        out.out_color = vec4(0.0, 0.0, 0.0, 0.0);
        return out;
    }

    const sphere_z: f32 = sqrt(@max(1.0 - r_sq, 0.0)) * io_in.sphere_info[3] * 0.55;
    const surf_eye_z: f32 = @max(io_in.sphere_info[2] - sphere_z, 0.05);
    out.out_color = vec4(surf_eye_z, io_in.fluid_props[0], io_in.fluid_props[1], 1.0);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
