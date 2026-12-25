//! life_light_vs - a square for every particle, straight from the kernels' buffer: six corners, two triangles.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const splat = zm.splat;
const splat2 = zm.splat2;
const shader_io = @import("life_light_vs_io.zig");
const shader_externs = @import("life_light_vs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    const vertex: u32 = io_in.vertex_index();
    const corner: Vec2 = .{
        if (vertex == 1 or vertex == 4 or vertex == 5) 1 else -1,
        if (vertex == 2 or vertex == 3 or vertex == 5) 1 else -1,
    };
    const particle: u32 = io_in.instance_index();
    const body: Vec = io_in.bodies(particle);
    // A step is a straight line, so the place between two steps is known: the picture runs smoothly on any screen.
    const position: Vec2 = Vec2{ body[0], body[1] } - io_in.velocity(particle) * splat2(io_in.u.behind_seconds);

    // The world has no edges, so a particle is in many places, a world apart. It is drawn where it is nearest to the
    // middle of the picture: one can go in one direction for ever.
    const straight: Vec2 = position - io_in.u.center;
    const away: Vec2 = straight - io_in.u.world * @round(straight / io_in.u.world);
    const place: Vec2 = away * io_in.u.scale + corner * io_in.u.half_light;

    var out: Out = undefined;
    // Down the world is up in a picture's own lengths.
    out.position = .{ place[0], -place[1], 0, 1 };
    out.color = shader_io.colorOf(body[2], io_in.u.kinds) * splat(io_in.u.brightness);
    out.corner = corner;
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
