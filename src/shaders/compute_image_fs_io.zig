//! src/shaders/compute_image_fs_io.zig - typed interface for the zero-copy
//! compute-image fullscreen FS. Reads packed RGBA8 `u32` pixels directly from a
//! compute storage buffer bound at `@group(0) @binding(1)`.

const zm = @import("zm");
const Vec = zm.Vec;
const shader = @import("shader_interface");
const common = @import("compute_image_common_io.zig");

/// Bind UBO (@binding 0) and read-only pixel buffer (@binding 1) in group 0
/// so the host binds one single bind group.
pub const ubo_group: u32 = 0;

pub const Inputs = common.Interp;

pub const Ubo = struct {
    width: u32,
    height: u32,
    pad0: u32,
    pad1: u32,
};

pub const Storage = struct {
    pixels: shader.StorageBuf(u32, .read),
};

pub const Outputs = struct {
    final_color: Vec,
};
