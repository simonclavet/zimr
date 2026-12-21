//! src/shaders/compute_image_vs_io.zig - typed interface for the zero-copy
//! compute-image fullscreen triangle VS. No vertex buffer, no UBO.

const shader = @import("shader_interface");
const common = @import("compute_image_common_io.zig");

/// No vertex buffer - corners come from `vertex_index`. The empty `Attributes`
/// marks this schema as a vertex stage.
pub const Attributes = struct {};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
};

pub const Outputs = common.Interp;
