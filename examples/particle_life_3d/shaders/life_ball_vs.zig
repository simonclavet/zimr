//! life_ball_vs - space, from the back to the front: the stars, and then a shape for every particle, straight from the
//! kernels' buffers. Who hardly moves is dust. Who goes somewhere is a ball one could touch, with a flame behind it if
//! it is what pushes.
const zm = @import("zm");
const _f32 = zm._f32;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp01 = zm.clamp01;
const cosTurns = zm.cosTurns;
const dot3 = zm.dot3;
const hash32 = zm.hash32;
const length3 = zm.length3;
const sinTurns = zm.sinTurns;
const smoothStep = zm.smoothStep;
const splat = zm.splat;
const shader_io = @import("life_ball_vs_io.zig");
const shader_externs = @import("life_ball_vs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

/// How far behind it a flame still burns: where the ship was so long ago.
const flame_seconds: f32 = 0.12;

/// A number between 0 and 1, another one for every star and every `use`.
fn chance(star: u32, use: u32) f32 {
    return _f32(hash32(star * 8 + use) >> 8) / _f32(1 << 24);
}

/// A direction as the eye sees it: right, up, and toward the eye.
fn seen(io_in: Io, way: Vec) Vec {
    return .{ dot3(way, io_in.u.right), dot3(way, io_in.u.up), dot3(way, io_in.u.toward_eye), 0 };
}

/// Where something `ahead` of the eye is in the picture: what is twice as far is half as large.
fn inPicture(
    io_in: Io,
    right: f32,
    up: f32,
    ahead: f32,
) Vec {
    return .{ right * io_in.u.zoom[0], up * io_in.u.zoom[1], 0, ahead };
}

/// A star, so far away that only the way to it counts. The first is the sun, and a few are clouds instead.
fn drawStar(io_in: Io, star: u32, corner: Vec2) Out {
    const height: f32 = 2 * chance(star, 0) - 1;
    const around: f32 = chance(star, 1);
    const across: f32 = @sqrt(1 - height * height);
    const anywhere: Vec = .{ across * cosTurns(around), height, across * sinTurns(around), 0 };
    // Most are in the band of a galaxy, which we see from inside: it is flat.
    const pole: Vec = .{ 0.48, 0.80, 0.36, 0 };
    const flatness: f32 = if (chance(star, 2) < 0.7) 0.9 else 0;
    const squeezed: Vec = anywhere - pole * splat(flatness * dot3(anywhere, pole));
    const is_sun: bool = star == 0;
    const is_cloud: bool = !is_sun and chance(star, 5) < 0.04;
    const place: Vec = if (is_sun) io_in.u.sun else seen(io_in, squeezed * splat(1 / length3(squeezed)));

    var out: Out = undefined;
    const ahead: f32 = -place[2];
    var angle: f32 = 1.2 * io_in.u.pixel;
    // A few are bright and most are faint, some are warm and some cold.
    const luck: f32 = chance(star, 3);
    const warmth: f32 = chance(star, 4);
    out.color = .{ 0.75 + 0.25 * warmth, 0.88, 1 - 0.28 * warmth, 1 };
    out.light = 0.15 + 4 * luck * luck * luck * luck * luck * luck;
    if (is_sun) {
        angle = 0.05;
        out.light = 12;
    } else if (is_cloud) {
        angle = 0.1 + 0.3 * luck;
        out.color = .{ 0.35 + 0.5 * warmth, 0.4, 0.9 - 0.2 * warmth, 1 };
        out.light = 0.012;
    }
    const radius: f32 = angle * ahead;
    out.position = inPicture(io_in, place[0] + corner[0] * radius, place[1] + corner[1] * radius, ahead);
    out.corner = corner;
    out.heading = .{ 1, 0 };
    out.flame = 0;
    out.pixels = 1;
    out.solid = 0;
    out.outward = splat(0);
    out.sun = splat(0);
    return out;
}

/// What the kernels say of a particle.
const Particle = struct {
    /// Where it is, and its kind.
    body: Vec,
    /// How it goes, and how lively it has been.
    velocity: Vec,
    /// Which way is out of the creature it is in.
    facing: Vec,
};

fn drawParticle(io_in: Io, particle: Particle, corner: Vec2) Out {
    const body: Vec = particle.body;
    const velocity: Vec = particle.velocity;
    const facing: Vec = particle.facing;

    // The room has no walls, so a particle is in many places, a room apart. It is drawn where it is nearest to the
    // middle of the picture.
    const straight: Vec = Vec{ body[0], body[1], body[2], 0 } - io_in.u.center;
    const way: Vec = straight - io_in.u.room * @round(straight / io_in.u.room);
    const place: Vec = seen(io_in, way);
    const ahead: f32 = io_in.u.distance - place[2];

    // Out there where the room begins again, everything fades: nobody is seen jumping from one side to the other.
    const outermost: Vec = @abs(way) / (io_in.u.room * splat(0.5));
    const rim: f32 = 1 - smoothStep(0.8, 1, @max(outermost[0], @max(outermost[1], outermost[2])));
    // Neither does one fly into anybody's face.
    const presence: f32 = rim * smoothStep(0.4, 1.6, ahead);
    // The farther, the darker: the eye knows by it how deep the room is.
    const nearness: f32 = clamp01(0.5 + place[2] / length3(io_in.u.room));
    const clearness: f32 = 0.3 + 0.8 * nearness;

    const lively: f32 = smoothStep(io_in.u.slow, io_in.u.fast, velocity[3]);
    const radius: f32 = io_in.u.radius * (0.7 + 0.3 * lively);
    // Seen from too far, a ball would fall between the pixels. It is drawn larger then, and as much fainter.
    const drawn_radius: f32 = @max(radius, ahead * io_in.u.pixel);
    const share: f32 = radius / drawn_radius;
    const strength: f32 = presence * share * share;

    // What pushes from behind burns.
    const speed: f32 = @max(length3(velocity), 1e-6);
    const behind: f32 = -dot3(facing, velocity) / speed;
    const heat: f32 = smoothStep(0.2, 0.8, behind) * smoothStep(io_in.u.fast, 3 * io_in.u.fast, speed);

    // The ball's square, turned the way it goes, and longer at its back by as much as the flame needs.
    const going: Vec = seen(io_in, velocity);
    const seen_speed: f32 = @sqrt(going[0] * going[0] + going[1] * going[1]);
    const heading: Vec2 = if (seen_speed > 1e-4) .{ going[0] / seen_speed, going[1] / seen_speed } else .{ 1, 0 };
    const flame: f32 = heat * flame_seconds * seen_speed / drawn_radius;
    const along: f32 = if (corner[0] < 0) -1 - flame else 1;
    const right: f32 = place[0] + (along * heading[0] - corner[1] * heading[1]) * drawn_radius;
    const up: f32 = place[1] + (along * heading[1] + corner[1] * heading[0]) * drawn_radius;

    var out: Out = undefined;
    out.position = inPicture(io_in, right, up, ahead);
    const color: Vec = shader_io.colorOf(body[3], io_in.u.kinds) * splat(clearness);
    out.color = .{ color[0], color[1], color[2], 1 };
    out.corner = .{ along, corner[1] };
    out.heading = heading;
    out.flame = flame;
    out.pixels = 2 * drawn_radius / (ahead * io_in.u.pixel);
    out.solid = lively * strength;
    out.light = io_in.u.dust * (1 - lively) * strength;
    const outward: Vec = seen(io_in, facing);
    out.outward = .{ outward[0], outward[1], outward[2], heat * io_in.u.engine * strength };
    out.sun = io_in.u.sun;
    return out;
}

pub fn shaderMain(io_in: Io) Out {
    const vertex: u32 = io_in.vertex_index();
    const corner: Vec2 = .{
        if (vertex == 1 or vertex == 4 or vertex == 5) 1 else -1,
        if (vertex == 2 or vertex == 3 or vertex == 5) 1 else -1,
    };
    // First the stars, which are behind everything, and then the particles, the farthest first.
    const shape: u32 = io_in.instance_index();
    const nth: u32 = @max(shape, io_in.u.stars) - io_in.u.stars;
    const slot: u32 = io_in.drawn(io_in.u.first_drawn + nth);
    const body: Vec = io_in.bodies(slot);
    const velocity: Vec = io_in.velocity(slot);
    const facing: Vec = io_in.facing(slot);
    if (shape < io_in.u.stars) {
        return drawStar(io_in, shape, corner);
    }
    return drawParticle(io_in, .{ .body = body, .velocity = velocity, .facing = facing }, corner);
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
