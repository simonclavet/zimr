//! fluid_bg_vs - emits a fullscreen quad (6 vertices) covering NDC `[-1, 1] x [-1, 1]` for `fluid_bg_fs`.
const zm = @import("zm");
const Vec2 = zm.Vec2;
const shader_externs = @import("fluid_bg_vs_externs");

pub const Io = shader_externs.IoT(void);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    const vertex: u32 = io_in.vertex_index();
    const ndc: Vec2 = .{
        if (vertex == 1 or vertex == 4 or vertex == 5) 1.0 else -1.0,
        if (vertex == 2 or vertex == 3 or vertex == 5) 1.0 else -1.0,
    };
    var out: Out = undefined;
    out.position = .{ ndc[0], ndc[1], 0.0, 1.0 };
    out.ndc = ndc;
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
