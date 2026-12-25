//! fluid_bg_vs_io - vertex shader interface for the fullscreen studio/canyon/raft pass (no vertex buffers).
const shader = @import("shader_interface");
const common = @import("fluid_bg_common_io.zig");

pub const Attributes = struct {};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
};

pub const Outputs = common.Interp;
