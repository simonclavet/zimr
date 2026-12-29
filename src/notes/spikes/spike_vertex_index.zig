//! lint:off dead-code: documented @SpirvType spike (see src/notes/spikes/README.md)
const zm = @import("zm");
const _f32 = zm._f32;
const spirv = @import("std").spirv;
const Vec = zm.Vec;
const col_out = @extern(*addrspace(.output) Vec, .{ .name = "col", .decoration = .{ .location = 0 } });

export fn main() callconv(.spirv_vertex) void {
    const vi: u32 = spirv.vertex_index;
    const x: f32 = if (vi == 0) -1.0 else if (vi == 1) 3.0 else -1.0;
    const y: f32 = if (vi == 2) 3.0 else -1.0;
    spirv.position_out.* = .{ x, y, 0.0, 1.0 };
    col_out.* = .{ _f32(vi) * 0.5, 0.0, 0.0, 1.0 };
}
