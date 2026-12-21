//! src/shaders/compute_image_vs.zig - fullscreen triangle VS for `z.DrawComputeImage`.
//! Emits one triangle covering NDC `[-1, 1]^2` with top-left UV `(0, 0)` and
//! bottom-right UV `(1, 1)`. Schema in `compute_image_vs_io.zig`.

const shader_io = @import("compute_image_vs_io.zig");
const shader_externs = @import("compute_image_vs_externs");

pub const Io = shader_externs.IoT(void);
pub const Out = shader_externs.Out;

comptime {
    _ = shader_io;
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const vertex_index: u32 = io_in.vertex_index();
    const ndc_x: f32 = if (vertex_index == 1) 3.0 else -1.0;
    const ndc_y: f32 = if (vertex_index == 2) 3.0 else -1.0;

    out.position = .{ ndc_x, ndc_y, 0.0, 1.0 };
    out.uv = .{ (ndc_x + 1.0) * 0.5, (1.0 - ndc_y) * 0.5 };
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
