//! src/gpu/forest_light_kernels.zig - the light of a sun, a sky and fires in a world of small cubes, as kernels: one
//! Zig source for WebGPU, for native Vulkan and for the processor. The rays go through the copy of the cubes
//! (`voxel_ray.zig`); the light that bounces is kept at points in the air (`forest_light_points.zig`).
//!
//! IN EVERY FRAME, in this order:
//!
//!     listPoints      which of this frame's share of the points have anything near them
//!     updatePoints    those cast rays all around, and to the sun and a fire; what a ray meets shines with the light
//!                     the points around it know, so the light bounces once more in every turn
//!     recallShares    how much of the sun and of a fire arrives at what each pixel shows: what was known of it in the
//!                     frame before, and which pixels are due for another ray
//!     castStraight    those cast it, to the sun and to a fire
//!     lightPixels     the light on what each pixel shows: straight from sun and fires, and what the points know
//!
//! `castEye` finds what each pixel shows in the lab - a game draws its triangles instead - and `showPicture` makes the
//! lab's picture. `tracePaths` takes the place of the five for the truth: whole light paths, without points, a few
//! hundred frames for a clean picture.
//!
//! z is up, and lengths are in cubes of the finest ring. Light is kept as what a white surface would shine with:
//! irradiance over pi.

const k = @import("kompute");
const zm = @import("zm");
const pi = zm.pi;
pub const voxel_ray = @import("voxel_ray.zig");
pub const light_points = @import("forest_light_points.zig");
const lp = light_points;
const vr = voxel_ray;

const Gathered = lp.Gathered;
const Meeting = vr.Meeting;
const Place = vr.Place;
const Vec = zm.Vec;
const _f32 = zm._f32;
const _i32 = zm._i32;
const acesFilmic = zm.acesFilmic;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const cross = zm.cross;
const dot3 = zm.dot3;
const exp = zm.exp;
const hash32 = zm.hash32;
const lerp = zm.lerp;
const max = zm.max;
const min = zm.min;
const normalize3 = zm.normalize3;
const packRgba8 = zm.packRgba8;
const pow = zm.pow;
const sincosTurns = zm.sincosTurns;
const splat = zm.splat;
const sqrt = zm.sqrt;
const vec = zm.vec;

// ---- Sizes ----

pub const max_width: u32 = 1920;
pub const max_height: u32 = 1080;
pub const max_pixels: u32 = max_width * max_height;

/// The words of a pixel in `Buffers.hits`: how far away what it shows is, the open cube before it, what it is, and
/// how many steps its ray took.
pub const hit_words: u32 = 4;
/// After the hits of all pixels stands what each keeps of the texel it shows, twice: for the even frames and for the
/// odd ones. Which texel (0: none), and what is known of it (`KeptWords`).
pub const kept_words: u32 = 3;
/// The words of a chunk's materials in `Buffers.looks`, a byte for each cube; before them, the colours of 256.
pub const looks_words: u32 = vr.cubes_per_chunk / 4;
pub const palette_words: u32 = 256;

/// `Buffers.work`: counters, then this frame's list of points, then its list of the pixels that cast a ray.
pub const work_list_count: u32 = 0;
pub const work_ray_count: u32 = 1;
/// How many points had something to do, those that had to wait included: a word for the even frames and one for the
/// odd ones, so that a frame can read what the one before it counted.
pub const work_wanting: u32 = 2;
pub const work_list: u32 = 32;
/// The most points that cast their rays in one frame.
pub const most_points_a_frame: u32 = 32768;
pub const work_rays: u32 = work_list + most_points_a_frame;

/// Counters of a frame with `Params.is_counting`, from `work_stats` on: rays, steps, words read and the most steps of
/// one ray, for each kind of ray.
pub const work_stats: u32 = 8;
pub const stat_eye: u32 = 0;
pub const stat_sun: u32 = 4;
pub const stat_points: u32 = 8;
pub const stat_fire: u32 = 12;
pub const stat_lost: u32 = 16;
pub const stat_count: u32 = 17;

/// A fire's words: where its middle is and how far its flames reach from it, its light and a spare one, how bright
/// each of its flames burns just now and a spare one.
pub const fire_words: u32 = 12;
pub const most_fires: u32 = 16;
/// See `Fire`.
pub const flames_a_fire: u32 = 3;

/// After the fires in `Buffers.around`, what has changed of late: the words of one change, and the most there are.
pub const change_words: u32 = 8;
pub const most_changes: u32 = 16;
pub const around_changes: u32 = most_fires * fire_words;

/// How many rays a point casts in a turn from the faces around it, besides those to the sun and to a fire.
pub const rays_a_turn: u32 = 16;

/// How long each buffer is, in elements.
pub const Lengths = struct {
    land: u32,
    looks: u32,
    points: u32,
    work: u32,
    around: u32 = around_changes + most_changes * change_words,
    hits: u32,
    light: u32,
    display: u32,

    /// With no `pixels` for a program that draws its own picture: it needs nothing that the lab's picture is made of.
    pub fn of(land_words: u32, record_count: u32, level_count: u32, pixels: u32) Lengths {
        const has_picture: bool = pixels > 0;
        return .{
            .land = land_words,
            .looks = if (has_picture) palette_words + record_count * looks_words else 1,
            .points = level_count * lp.points_per_level * lp.point_words,
            .work = work_rays + pixels,
            .hits = if (has_picture) pixels * (hit_words + 2 * kept_words) else 1,
            .light = max(pixels, 1),
            .display = max(pixels, 1),
        };
    }
};

/// The most elements a pipe may give each field.
pub const longest_lengths: Lengths = .of(1 << 23, 2048, lp.most_levels, max_pixels);

/// The lengths `Buffers` declares: on the processor what the tests hold, on a GPU the longest any pipe may have.
pub const declared_lengths: Lengths = if (k.is_gpu) longest_lengths else .of(1 << 20, 64, 1, 64 * 64);

pub const config = k.Config{
    .max = max_pixels,
    .dispatch_max = max_pixels,
    .workgroup = 64,
    .large_dispatch = true,
    .readback = .ranges,
    .staging_bytes = 4096,
};

pub const Buffers = struct {
    /// The copy of the cubes (`voxel_ray.zig`).
    land: [declared_lengths.land]u32,
    /// What each cube is made of, for the lab's picture: 256 colours, then a byte for each cube of each record.
    looks: [declared_lengths.looks]u32,
    /// The points of light (`forest_light_points.zig`).
    points: [declared_lengths.points]u32,
    /// Counters and the two lists: what kernels add to together, and so slow to read on the web.
    work: [declared_lengths.work]u32,
    /// What there is besides the cubes: the fires (`fire_words` each), then what has changed (`change_words` each).
    around: [declared_lengths.around]f32,
    /// What each pixel shows (`hit_words`), and what it keeps from frame to frame (`kept_words`).
    hits: [declared_lengths.hits]u32,
    /// The light on what each pixel shows; for whole light paths their sum, and how many in the fourth number.
    light: [declared_lengths.light]Vec,
    /// The picture, RGBA8.
    display: [declared_lengths.display]u32,
};

/// `Params.straight_light`: left out, to see the rest alone; by rays from the texels; or by the share that the points
/// know of, which is blurred and costs no ray.
pub const straight_none: u32 = 0;
pub const straight_by_rays: u32 = 1;
pub const straight_by_points: u32 = 2;
pub const straight_count: u32 = 3;

/// `Params.edges`, of the shadows: soft, as wide as the sun or the flames make them; or sharp, as if both were a point.
pub const edges_soft: u32 = 0;
pub const edges_sharp: u32 = 1;
pub const edges_count: u32 = 2;

pub const Params = extern struct {
    /// The eye, and the way through the picture's middle; a pixel looks along forward + right * x + up * y, with x
    /// and y from -1 to 1.
    eye_x: f32 = 0.0,
    eye_y: f32 = 0.0,
    eye_z: f32 = 0.0,
    width: u32 = 0,
    forward_x: f32 = 0.0,
    forward_y: f32 = 1.0,
    forward_z: f32 = 0.0,
    height: u32 = 0,
    right_x: f32 = 1.0,
    right_y: f32 = 0.0,
    right_z: f32 = 0.0,
    /// Counts the frames: it makes one frame's chances differ from the next one's.
    frame: u32 = 0,
    up_x: f32 = 0.0,
    up_y: f32 = 0.0,
    up_z: f32 = 1.0,
    is_counting: u32 = 0,
    /// The way to the sun, one long, and how far from its middle the sun's edge is, as a slope.
    sun_x: f32 = 0.0,
    sun_y: f32 = 0.0,
    sun_z: f32 = 1.0,
    sun_spread: f32 = 0.0047,
    /// The sun's light on a surface that faces it.
    sun_red: f32 = 3.4,
    sun_green: f32 = 3.0,
    sun_blue: f32 = 2.4,
    /// What the width of a finest cube of leaves takes from a ray (`vr.CubeRay.leaf_loss`).
    leaf_loss: f32 = 0.231,
    /// The sky straight above, and at the horizon.
    zenith_red: f32 = 0.25,
    zenith_green: f32 = 0.45,
    zenith_blue: f32 = 0.80,
    /// The share of the sun behind a cube of leaves that its near side shines with.
    leaf_glow: f32 = 0.7,
    horizon_red: f32 = 0.75,
    horizon_green: f32 = 0.82,
    horizon_blue: f32 = 0.90,
    exposure: f32 = 1.0,
    /// The finest level of points and how many there are, and how many frames it takes to go through all points and
    /// over how many turns, at most, a point's mean is.
    first_level: u32 = 0,
    level_count: u32 = 0,
    frames_a_round: u32 = 8,
    most_turns: u32 = 32,
    fire_count: u32 = 0,
    /// What `showPicture` shows (`view_...`), how many light paths `light` holds, and how often one bounces at most.
    view: u32 = 0,
    path_count: u32 = 0,
    most_bounces: u32 = 6,
    /// How a pixel gets what comes straight from the sun and the fires (`straight_...`), how the edges of its shadows
    /// are (`edges_...`), whether the light that bounces is shown, and whether there was a frame before this one, with
    /// a picture as large.
    straight_light: u32 = straight_by_rays,
    edges: u32 = edges_soft,
    has_bounces: u32 = 1,
    has_past: u32 = 0,
    /// The eye of the frame before, and how many frames a texel rests, at most, from one of its rays to the next.
    old_eye_x: f32 = 0.0,
    old_eye_y: f32 = 0.0,
    old_eye_z: f32 = 0.0,
    kept_period: u32 = 8,
    old_forward_x: f32 = 0.0,
    old_forward_y: f32 = 1.0,
    old_forward_z: f32 = 0.0,
    /// Over how many rays, at most, a texel's mean of a flame's light is.
    kept_flame_rays: u32 = 8,
    old_right_x: f32 = 1.0,
    old_right_y: f32 = 0.0,
    old_right_z: f32 = 0.0,
    /// A point that has cast its rays as often as this is calm: its mean is whole.
    calm_turns: u32 = 32,
    old_up_x: f32 = 0.0,
    old_up_y: f32 = 0.0,
    old_up_z: f32 = 1.0,
    /// A calm point casts its rays in one round of so many, and a texel whose rays all found the same rests so many
    /// times longer. 1 after a change of the light, until all have seen it.
    calm_rounds: u32 = 4,
    /// Over how many rays, at most, a texel's mean of the sun's light is: fewer while the sun moves.
    kept_sun_rays: u32 = 16,
    /// How many changes `Buffers.around` holds. Each stays there for one round of the points, so that each of them is
    /// asked about it once.
    change_count: u32 = 0,
    /// About how many points, at most, cast their rays in a frame. When more have something to do, as after a change
    /// that all of them see, they take turns, and the light needs longer to follow.
    points_a_frame: u32 = most_points_a_frame,
    spare_0: u32 = 0,
};

/// What `showPicture` shows (`Params.view`): the picture, the light on white surfaces, the steps of the eye's rays.
pub const view_picture: u32 = 0;
pub const view_light: u32 = 1;
pub const view_steps: u32 = 2;
pub const view_count: u32 = 3;

comptime {
    if (@sizeOf(Params) % 16 != 0) {
        @compileError("Params must be a multiple of 16 bytes");
    }
}

pub const g = k.Globals(@This());
const P = g.uniform();
const b_land = g.bind(.land);
const b_looks = g.bind(.looks);
const b_points = g.bind(.points);
const b_work = g.bind(.work);
const b_around = g.bind(.around);
const b_hits = g.bind(.hits);
const b_light = g.bind(.light);
const b_display = g.bind(.display);

inline fn eyePlace() Vec {
    return vec(P.eye_x, P.eye_y, P.eye_z);
}

inline fn sunDirection() Vec {
    return vec(P.sun_x, P.sun_y, P.sun_z);
}

inline fn sunLight() Vec {
    return vec(P.sun_red, P.sun_green, P.sun_blue);
}

/// Somebody's look at the world: a pixel looks along forward + right * x + up * y, with x and y from -1 to 1.
const Camera = struct {
    eye: Vec,
    forward: Vec,
    right: Vec,
    up: Vec,
};

inline fn cameraNow() Camera {
    return .{
        .eye = eyePlace(),
        .forward = vec(P.forward_x, P.forward_y, P.forward_z),
        .right = vec(P.right_x, P.right_y, P.right_z),
        .up = vec(P.up_x, P.up_y, P.up_z),
    };
}

inline fn cameraBefore() Camera {
    return .{
        .eye = vec(P.old_eye_x, P.old_eye_y, P.old_eye_z),
        .forward = vec(P.old_forward_x, P.old_forward_y, P.old_forward_z),
        .right = vec(P.old_right_x, P.old_right_y, P.old_right_z),
        .up = vec(P.old_up_x, P.old_up_y, P.old_up_z),
    };
}

inline fn pixelDirection(pixel: u32) Vec {
    const x: f32 = 2.0 * (_f32(pixel % P.width) + 0.5) / _f32(P.width) - 1.0;
    const y: f32 = 1.0 - 2.0 * (_f32(pixel / P.width) + 0.5) / _f32(P.height);
    const camera: Camera = cameraNow();
    return normalize3(camera.forward + camera.right * splat(x) + camera.up * splat(y));
}

const no_pixel: u32 = 0xFFFF_FFFF;

/// The pixel through which a camera sees a place, or `no_pixel` when it is not in the picture.
inline fn pixelOf(camera: Camera, place: Vec) u32 {
    const off: Vec = place - camera.eye;
    const depth: f32 = dot3(off, camera.forward) / dot3(camera.forward, camera.forward);
    if (depth <= 1.0e-4) {
        return no_pixel;
    }
    const x: f32 = dot3(off, camera.right) / (dot3(camera.right, camera.right) * depth);
    const y: f32 = dot3(off, camera.up) / (dot3(camera.up, camera.up) * depth);
    if (@abs(x) >= 1.0 or @abs(y) >= 1.0) {
        return no_pixel;
    }
    const column: u32 = @trunc((0.5 + 0.5 * x) * _f32(P.width));
    const row: u32 = @trunc((0.5 - 0.5 * y) * _f32(P.height));
    return min(row, P.height - 1) * P.width + min(column, P.width - 1);
}

// ---- The land and the points, as the walk and the points' file read them ----

const LandReader = struct {
    pub inline fn word(index: u32) u32 {
        return b_land[index];
    }
};

const LandWalk = vr.Walk(LandReader);

const PointReader = struct {
    pub inline fn pointWord(_: PointReader, index: u32) u32 {
        return b_points[index];
    }

    pub inline fn eye(_: PointReader) Vec {
        return eyePlace();
    }

    pub inline fn firstLevel(_: PointReader) u32 {
        return P.first_level;
    }

    pub inline fn levelCount(_: PointReader) u32 {
        return P.level_count;
    }
};

const LightPoints = lp.Points(PointReader);

// ---- Chance ----

/// The next number from 0 to 1.
inline fn nextChance(state: *u32) f32 {
    state.* = state.* *% 747796405 +% 2891336453;
    const word: u32 = ((state.* >> @as(u5, @intCast((state.* >> 28) + 4))) ^ state.*) *% 277803737;
    return _f32(((word >> 22) ^ word) >> 8) / 16777216.0;
}

inline fn threeChances(state: *u32) Vec {
    const first: f32 = nextChance(state);
    const second: f32 = nextChance(state);
    const third: f32 = nextChance(state);
    return vec(first, second, third);
}

/// 0, 1 or 2, by chance.
inline fn oneOfThree(chance: f32) u32 {
    const number: u32 = @trunc(chance * 3.0);
    return min(number, 2);
}

/// Where a pixel's or a point's chances begin in this frame, for one of its purposes.
inline fn chancesOf(index: u32, purpose: u32) u32 {
    return hash32(index +% hash32(P.frame *% 16 +% purpose));
}

/// A row of numbers that fills 0 to 1 evenly: any few dozen that follow one another do, wherever the row begins.
/// `step` is its step from one to the next, as a share of 2 to the 32nd.
inline fn evenChance(start: u32, number: u32, step: u32) f32 {
    return _f32((start +% number *% step) >> 8) / 16777216.0;
}

/// Four rows that fill two squares evenly together, and each of them (the steps are the powers of 1 / 1.16730398, the
/// root of x^5 = x + 1).
const even_step_1: u32 = 3679390609;
const even_step_2: u32 = 3152041523;
const even_step_3: u32 = 2700274806;
const even_step_4: u32 = 2313257605;

/// A direction away from a side, the more likely the straighter: the share in which light that falls on it counts.
inline fn spreadFrom(side: u32, first: f32, second: f32) Vec {
    const off: f32 = sqrt(first);
    const around: zm.SinCos(f32) = sincosTurns(second);
    const a: f32 = off * around.cos;
    const b: f32 = off * around.sin;
    const up: f32 = sqrt(max(1.0 - first, 0.0));
    const along: f32 = if ((side & 1) == 0) up else -up;
    const axis: u32 = side >> 1;
    return .{
        if (axis == 0) along else a,
        if (axis == 1) along else (if (axis == 0) a else b),
        if (axis == 2) along else b,
        0.0,
    };
}

/// A direction to somewhere on the sun. `chance` decides the turn around its middle, and how far off it.
inline fn towardSun(chance: Vec) Vec {
    const sun: Vec = sunDirection();
    // Two ways across it, whichever way it stands: straight above there is no level way at a right angle to it alone.
    const beside: Vec = if (@abs(sun[2]) < 0.9) vec(0.0, 0.0, 1.0) else vec(1.0, 0.0, 0.0);
    const flat: Vec = normalize3(cross(sun, beside));
    const other: Vec = cross(sun, flat);
    const around: zm.SinCos(f32) = sincosTurns(chance[0]);
    const off: f32 = if (P.edges == edges_sharp) 0.0 else P.sun_spread * sqrt(chance[1]);
    return normalize3(sun + flat * splat(off * around.cos) + other * splat(off * around.sin));
}

// ---- What gives light ----

/// What far woods give back of the light, about.
const ground_albedo: f32 = 0.15;
/// How much of the light of an open plain there is in far woods, where one crown stands in another's way: measured with
/// whole light paths, from above the trees.
const far_openness: f32 = 0.73;

/// The sky's light from a direction, without the sun.
inline fn skyLight(direction: Vec) Vec {
    const zenith: Vec = vec(P.zenith_red, P.zenith_green, P.zenith_blue);
    const horizon: Vec = vec(P.horizon_red, P.horizon_green, P.horizon_blue);
    const up: f32 = sqrt(clamp01(direction[2]));
    const below: f32 = clamp01(-direction[2] * 4.0);
    return lerp(lerp(horizon, zenith, up), horizon * splat(0.25), below);
}

/// The light on a surface so far away that no point is near it: a part of what it would be on a plain. The three
/// numbers are the sky's light (`skyLight`) added up over the half of the directions that a level and an upright
/// surface see.
inline fn farLight(side: u32) Vec {
    const zenith: Vec = vec(P.zenith_red, P.zenith_green, P.zenith_blue);
    const horizon: Vec = vec(P.horizon_red, P.horizon_green, P.horizon_blue);
    const on_ground: Vec = lerp(horizon, zenith, 0.8);
    const from_ground: Vec = splat(ground_albedo) * (on_ground + sunLight() * splat(max(P.sun_z, 0.0)));
    const upright: Vec = splat(0.5) * (lerp(horizon, zenith, 0.61) + from_ground);
    const on_plain: Vec = if (side == vr.side_up) on_ground else (if (side == vr.side_down) from_ground else upright);
    return on_plain * splat(far_openness);
}

/// How much of the sun's light a side takes when the sun is in full view: by how it faces the sun, and for leaves from
/// behind too.
inline fn sunFacing(side: u32, is_leaves: bool) f32 {
    const facing: f32 = dot3(vr.sideNormal(side), sunDirection());
    return if (facing > 0.0) facing else (if (is_leaves) -facing * P.leaf_glow else 0.0);
}

/// Red, green and blue together.
inline fn sumOf(light: Vec) f32 {
    return light[0] + light[1] + light[2];
}

/// The first, second or third number of three.
inline fn oneOf(three: Vec, place: u32) f32 {
    return if (place == 0) three[0] else (if (place == 1) three[1] else three[2]);
}

/// A FIRE IS THREE FLAMES beside one another, and each gives a third of its light in the mean. They stand still, and
/// burn brighter and darker, each on its own. So a texel may keep for long which share of each flame's light arrives
/// there, and the shadows dance all the same.
const Fire = struct {
    middle: Vec,
    /// How far the flames reach from the middle to the sides; they reach half as far again up and down.
    size: f32,
    /// On a surface that faces them, a cube away, in the mean.
    light: Vec,
    /// How bright each flame burns just now, beside its mean.
    flames: Vec,
};

inline fn fireAt(index: u32) Fire {
    const at: u32 = index * fire_words;
    return .{
        .middle = vec(b_around[at], b_around[at + 1], b_around[at + 2]),
        .size = b_around[at + 3],
        .light = vec(b_around[at + 4], b_around[at + 5], b_around[at + 6]),
        .flames = vec(b_around[at + 8], b_around[at + 9], b_around[at + 10]),
    };
}

/// How bright a whole fire burns just now, beside its mean.
inline fn flickerOf(fire: Fire) f32 {
    return (fire.flames[0] + fire.flames[1] + fire.flames[2]) / 3.0;
}

/// A place in one of a fire's flames, as somebody at another place sees it.
const Flame = struct {
    direction: Vec,
    distance: f32,
    /// The whole fire's light on a surface that faces it, when nothing is in the way; without its flicker.
    light: Vec,
};

/// `chance` decides the turn around the middle of the flame, how far off it, and how high.
inline fn flameOf(fire: Fire, flame: u32, from: Vec, chance: Vec) Flame {
    const around: zm.SinCos(f32) = sincosTurns(chance[0]);
    const flat: f32 = 0.5 * sqrt(chance[1]);
    // The flames stand around the middle, the first one low and the last one high.
    const middle: Vec = vec(
        if (flame == 0) 0.5 else -0.25,
        if (flame == 0) 0.0 else (if (flame == 1) 0.433 else -0.433),
        0.6 * (_f32(flame) - 1.0),
    );
    const place: Vec = middle + vec(flat * around.cos, flat * around.sin, 1.8 * (chance[2] - 0.5));
    const reach: f32 = if (P.edges == edges_sharp) 0.0 else fire.size;
    const off: Vec = fire.middle + place * splat(reach) - from;
    const distance: f32 = sqrt(max(dot3(off, off), 1.0e-4));
    const near: f32 = max(distance * distance, fire.size * fire.size);
    return .{ .direction = off / splat(distance), .distance = distance, .light = fire.light / splat(near) };
}

/// One of the fires, picked by chance to stand for them all: the more likely, the more light it brings to a place.
const PickedFire = struct {
    fire: Fire,
    /// How many times its own light all of them bring.
    stands_for: f32,
};

inline fn pickFire(from: Vec, state: *u32) PickedFire {
    var all: f32 = 0.0;
    var picked: u32 = 0;
    var picked_weight: f32 = 0.0;
    var index: u32 = 0;
    while (index < P.fire_count) : (index += 1) {
        const one: Fire = fireAt(index);
        const off: Vec = one.middle - from;
        const weight: f32 = sumOf(one.light) / max(dot3(off, off), 1.0);
        all += weight;
        if (nextChance(state) * all < weight) {
            picked = index;
            picked_weight = weight;
        }
    }
    return .{ .fire = fireAt(picked), .stands_for = all / max(picked_weight, 1.0e-20) };
}

/// What a fire sends straight to a surface when nothing is in the way, without its flicker.
inline fn fireUnhindered(fire: Fire, place: Vec, side: u32) Vec {
    const off: Vec = fire.middle - place;
    const square: f32 = max(dot3(off, off), fire.size * fire.size);
    return fire.light * splat(max(dot3(off, vr.sideNormal(side)), 0.0) / (square * sqrt(square)));
}

/// The same of all fires, with their flicker or without.
inline fn firesUnhindered(place: Vec, side: u32, has_flicker: bool) Vec {
    var light: Vec = splat(0.0);
    var index: u32 = 0;
    while (index < P.fire_count) : (index += 1) {
        const fire: Fire = fireAt(index);
        light += fireUnhindered(fire, place, side) * splat(if (has_flicker) flickerOf(fire) else 1.0);
    }
    return light;
}

/// How bright the fires burn just now, for the light that bounces: as the first one does.
inline fn fireFlicker() f32 {
    return if (P.fire_count > 0) flickerOf(fireAt(0)) else 0.0;
}

// ---- Counting ----

inline fn count(kind: u32, met: Meeting) void {
    if (P.is_counting != 0) {
        const at: u32 = work_stats + kind;
        _ = k.atomicAdd(b_work, at, 1);
        _ = k.atomicAdd(b_work, at + 1, met.steps);
        _ = k.atomicAdd(b_work, at + 2, met.words_read);
        _ = k.atomicMax(b_work, at + 3, met.steps);
        if (met.outcome == .lost) {
            _ = k.atomicAdd(b_work, work_stats + stat_lost, 1);
        }
    }
}

// ---- The points ----

/// How far from its end a ray to a fire stops: the hearth's own stones do not hide the flames.
const fire_gap: f32 = 1.5;
/// Less of a fire's light than this, red, green and blue together, is worth no ray.
const faint_fire: f32 = 0.003;

/// How far the points' rays go: what is farther away gives the light of the horizon.
const farthest_bounce: f32 = 600.0;

/// What a level's block holds, as the ring that has the land there knows it.
const Holding = enum(u32) {
    nothing = 0,
    /// Something, and open air beside it.
    some = 1,
    /// Not a cube of it is open: no ray can begin there.
    full = 2,
};

/// What the block around a place holds: a level's block is as wide as 1, 2, 4, 8 or 16 cubes of the ring, or lies
/// within a single one.
inline fn holdingOf(place: Place, level: u32) Holding {
    const ring: u32 = LandWalk.ringAt(place);
    if (ring >= LandWalk.ringCount()) {
        return .nothing;
    }
    const cube: Place = LandWalk.cubeAt(ring, place);
    const entry: u32 = LandWalk.entryAt(ring, cube);
    if (entry < vr.entry_first_record) {
        return if (entry == vr.entry_solid) .full else .nothing;
    }
    const x: u32 = vr.localPlace(cube.x);
    const y: u32 = vr.localPlace(cube.y);
    const z: u32 = vr.localPlace(cube.z);
    const block: u32 = vr.blockIndex(x, y, z);
    const width: i32 = _i32(level) - _i32(ring);
    const is_in_block: bool = width <= 2;
    // Two words with a bit for each cube of the block, or for each block of the group.
    const words_at: u32 = if (is_in_block)
        entry + vr.record_blocks + 4 * block
    else
        entry + vr.record_groups + 2 * (block >> 6);
    const bit: u32 = if (is_in_block) vr.cubeBit(x, y, z) else block & 63;
    const low: u32 = b_land[words_at];
    const high: u32 = b_land[words_at + 1];
    if (width == 2 or width >= 4) {
        const is_full: bool = width == 2 and (low & high) == 0xFFFF_FFFF;
        return if (is_full) .full else (if ((low | high) != 0) .some else .nothing);
    }
    const half: u32 = if (bit < 32) low else high;
    if (width <= 0) {
        return if (((half >> @as(u5, @intCast(bit & 31))) & 1) != 0) .full else .nothing;
    }
    const corner: u32 = (half >> @as(u5, @intCast(bit & 10))) & vr.corner_bits;
    return if (corner == 0) .nothing else (if (is_in_block and corner == vr.corner_bits) .full else .some);
}

/// The middle of a block, as a cube of the finest ring.
inline fn middleOf(block: Place, level: u32) Place {
    const spacing: i32 = lp.spacingOf(level);
    const half: i32 = spacing >> 1;
    return .{ .x = block.x * spacing + half, .y = block.y * spacing + half, .z = block.z * spacing + half };
}

/// How often all points have had their turn.
inline fn roundNow() u32 {
    return P.frame / P.frames_a_round;
}

/// WHAT HAS JUST CHANGED, in cubes of the finest ring: a box in which cubes came or went; or a place where a fire was
/// lit or went out, a box without a width.
const Change = struct {
    low: Vec,
    high: Vec,
    /// How much light the fire has brought or taken, red, green and blue together, a cube away. 0 for cubes.
    fire_light: f32,
};

inline fn changeAt(index: u32) Change {
    const at: u32 = around_changes + index * change_words;
    return .{
        .low = vec(b_around[at], b_around[at + 1], b_around[at + 2]),
        .fire_light = b_around[at + 3],
        .high = vec(b_around[at + 4], b_around[at + 5], b_around[at + 6]),
    };
}

/// Whether a box, wider by `margin` all around, stands in the way from a place to another.
inline fn isInWay(
    change: Change,
    margin: f32,
    from: Vec,
    to: Vec,
) bool {
    const way: Vec = to - from;
    // Along an axis on which the way does not go on, it is inside the box all the time or never: a tiny step says so.
    const step: Vec = vec(
        if (@abs(way[0]) > 1.0e-5) way[0] else 1.0e-5,
        if (@abs(way[1]) > 1.0e-5) way[1] else 1.0e-5,
        if (@abs(way[2]) > 1.0e-5) way[2] else 1.0e-5,
    );
    // Which part of the way, from 0 to 1, lies between the box's two planes on each axis.
    const to_low: Vec = (change.low - splat(margin) - from) / step;
    const to_high: Vec = (change.high + splat(margin) - from) / step;
    const enters: Vec = min(to_low, to_high);
    const leaves: Vec = max(to_low, to_high);
    const enters_all: f32 = max(max(enters[0], enters[1]), max(enters[2], 0.0));
    const leaves_one: f32 = min(min(leaves[0], leaves[1]), min(leaves[2], 1.0));
    return enters_all <= leaves_one;
}

/// Whether a change stood, or stands now, between a place and the sun or one of the fires.
inline fn hidesLight(change: Change, margin: f32, place: Vec) bool {
    const far_to_sun: Vec = place + sunDirection() * splat(8192.0);
    var hides: bool = P.sun_z > 0.0 and isInWay(change, margin, place, far_to_sun);
    var index: u32 = 0;
    while (index < P.fire_count) : (index += 1) {
        const hides_fire: bool = isInWay(change, margin, place, fireAt(index).middle);
        hides = hides or hides_fire;
    }
    return hides;
}

/// How many turns of its past a point may count on when all its light has changed; when a tenth of it has, ten times as
/// many. Measured in rooms full of torches: it answers as well as if everybody forgot, for a quarter of the rays.
const old_light_kept: f32 = 0.2;
/// What a point has to do that must forget everything: it becomes a memory (`lp.memoryOf`).
const forgets_all: f32 = -1.0;

/// HOW MANY TURNS OF ITS PAST A POINT MAY COUNT ON after a change: the fewer, the more of what it sees has changed.
/// None if the change stands between it and a light. `forgets_all` if it is so near that the faces it lit may be gone.
/// `known` is the light it knew, red, green and blue together.
inline fn turnsLeft(
    change: Change,
    middle: Vec,
    spacing: f32,
    known: f32,
) f32 {
    const width: Vec = change.high - change.low;
    const off: Vec = min(max(middle, change.low), change.high) - middle;
    const square: f32 = dot3(off, off);
    // A point's faces lie up to a spacing from its block, whose edge is half of one from its middle.
    const reach: f32 = 1.5 * spacing;
    const is_beside: bool = square <= reach * reach;
    const thinnest: f32 = min(width[0], min(width[1], width[2]));
    const is_fire: bool = change.fire_light > 0.0;

    // How much of a half of all directions the box fills, seen from the point: as wide as it looks from there.
    const to_middle: Vec = (change.low + change.high) * splat(0.5) - middle;
    const looks: Vec = @abs(to_middle) / splat(max(sqrt(dot3(to_middle, to_middle)), 1.0e-3));
    const seen: f32 = looks[0] * width[1] * width[2] + looks[1] * width[2] * width[0] + looks[2] * width[0] * width[1];
    const share_of_view: f32 = seen / (pi * max(square, 0.25));
    const new_light: f32 = change.fire_light / max(square, 1.0);
    const share_of_light: f32 = new_light / max(new_light + known, 1.0e-9);
    const share: f32 = if (is_fire) share_of_light else share_of_view;

    const is_hiding: bool = !is_fire and hidesLight(change, reach, middle);
    const kept: f32 = if (is_hiding) 0.0 else old_light_kept / clamp(share, 1.0e-9, 1.0);
    // A fire's box has no width, and what is thin beside a point's block leaves most of its faces where they are.
    const has_lost_faces: bool = is_beside and thinnest >= 0.5 * spacing;
    return if (has_lost_faces) forgets_all else kept;
}

/// All the light that a point knows, on a mean side: red, green and blue together.
inline fn lightKnown(start: u32) f32 {
    var known: f32 = 0.0;
    var side: u32 = 0;
    while (side < 6) : (side += 1) {
        known += sumOf(lp.unpackLight(b_points[start + lp.word_sky + side]));
        known += sumOf(lp.unpackLight(b_points[start + lp.word_fire + side]));
    }
    return known / 6.0;
}

/// Lets a point forget what the latest changes have made old, and returns how many turns it may still count on.
inline fn turnsAfterChanges(start: u32, middle: Vec, spacing: f32) u32 {
    const turns: u32 = b_points[start + lp.word_turns];
    const known: f32 = lightKnown(start);
    var kept: f32 = 1.0e9;
    var index: u32 = 0;
    while (index < P.change_count) : (index += 1) {
        kept = min(kept, turnsLeft(changeAt(index), middle, spacing, known));
    }
    if (kept < 0.0) {
        b_points[start + lp.word_identity] = lp.memoryOf(b_points[start + lp.word_identity]);
    }
    const kept_turns: u32 = @trunc(max(kept, 0.0));
    const left: u32 = min(turns, kept_turns);
    b_points[start + lp.word_turns] = left;
    return left;
}

/// A memory is a round older, and after so many rounds the point is empty. One that has a face to light in its block
/// or beside it begins anew before that.
inline fn ageMemory(start: u32) void {
    const rounds: u32 = b_points[start + lp.word_turns] + 1;
    b_points[start + lp.word_turns] = rounds;
    if (rounds >= lp.memory_rounds) {
        b_points[start + lp.word_identity] = 0;
    }
}

/// Whether a point may cast its rays now, when more points want to than there is time for: each has the same chance in
/// every round, whatever its level.
inline fn hasTurn(index: u32) bool {
    const wanting: u32 = b_work[work_wanting + ((P.frame +% 1) & 1)];
    const chance: f32 = _f32(hash32(index ^ hash32(roundNow())) >> 8) / 16777216.0;
    return chance * _f32(wanting) < _f32(P.points_a_frame);
}

/// LISTS THE POINTS THAT CAST RAYS IN THIS FRAME: of each round's share, the ones that have a surface in their block
/// or in one beside it. A point in the open air lights nothing, and one with no open cube has no light. The calm ones
/// take part in few rounds only. One that knows nothing yet never has to wait.
pub fn listPoints(id: u32) void {
    const index: u32 = id * P.frames_a_round + P.frame % P.frames_a_round;
    if (index >= P.level_count * lp.points_per_level) {
        return;
    }
    const level: u32 = P.first_level + index / lp.points_per_level;
    const block: Place = lp.blockOf(index % lp.points_per_level, lp.firstBlock(level, eyePlace()));
    const start: u32 = index * lp.point_words;
    const spacing: i32 = lp.spacingOf(level);
    const identity: u32 = b_points[start + lp.word_identity];
    const is_known: bool = identity == lp.identityOf(block);
    if (identity == lp.memoryOf(lp.identityOf(block))) {
        ageMemory(start);
    }
    if (is_known) {
        const block_middle: Vec = vec(_f32(block.x), _f32(block.y), _f32(block.z)) + splat(0.5);
        const turns: u32 = if (P.change_count > 0)
            turnsAfterChanges(start, block_middle * splat(_f32(spacing)), _f32(spacing))
        else
            b_points[start + lp.word_turns];
        const is_resting: bool = (roundNow() +% hash32(index)) % P.calm_rounds != 0;
        if (turns >= P.calm_turns and is_resting) {
            return;
        }
    }
    const middle: Place = middleOf(block, level);
    const inside: Holding = holdingOf(middle, level);
    if (inside == .full) {
        return;
    }
    var is_near: bool = inside == .some;
    var side: u32 = 0;
    while (side < 6 and !is_near) : (side += 1) {
        const along: i32 = if ((side & 1) == 0) spacing else -spacing;
        const axis: u32 = side >> 1;
        is_near = holdingOf(.{
            .x = middle.x + (if (axis == 0) along else 0),
            .y = middle.y + (if (axis == 1) along else 0),
            .z = middle.z + (if (axis == 2) along else 0),
        }, level) != .nothing;
    }
    if (!is_near) {
        return;
    }
    _ = k.atomicAdd(b_work, work_wanting + (P.frame & 1), 1);
    if (is_known and !hasTurn(index)) {
        return;
    }
    const place: u32 = k.atomicAdd(b_work, work_list_count, 1);
    if (place < most_points_a_frame) {
        k.atomicStore(b_work, work_list + place, index);
    }
}

/// The colour of a chunk that is all solid: stone.
const stone_color: u32 = 0x0082_8585;

/// The light that something shines with, met by a ray of a point.
const Shine = struct {
    /// Of the sun and the sky.
    sky: Vec,
    /// Of the fires, without their flicker.
    fire: Vec,
};

/// What a ray met shines with the light the point before it knows, and with what comes to it straight from the sun
/// and the fires, by the share of it that arrives at that point.
inline fn shineOf(met: Meeting, origin: Vec, direction: Vec) Shine {
    if (met.outcome == .nothing) {
        return .{ .sky = skyLight(direction), .fire = splat(0.0) };
    }
    if (met.side == vr.side_none or met.outcome == .lost) {
        return .{ .sky = splat(0.0), .fire = splat(0.0) };
    }
    const place: Vec = origin + direction * splat(met.distance);
    const color: Vec = vr.unpackColor(LandWalk.colorAt(met.ring, met.cube, stone_color));
    const facing: f32 = sunFacing(met.side, met.outcome == .leaves);
    const near: Gathered = LightPoints.gatherNearest(.{}, place, met.side);
    // Beyond the last level the sun is taken to shine on everything that faces it.
    const sun: Vec = sunLight() * splat(facing * (near.sun_share + near.far_share));
    return .{
        .sky = color * (near.sky + farLight(met.side) * splat(near.far_share) + sun),
        .fire = color * (near.fire + firesUnhindered(place, met.side, false) * splat(near.fire_share)),
    };
}

/// An open cube, and a place in it.
const Origin = struct {
    is_open: bool,
    place: Vec,
    ring: u32,
    cube: Place,
};

/// An open place in a point's block, by chance.
inline fn openPlaceIn(block: Place, level: u32, state: *u32) Origin {
    const spacing: f32 = _f32(lp.spacingOf(level));
    const low: Vec = vec(_f32(block.x), _f32(block.y), _f32(block.z)) * splat(spacing);
    var out: Origin = .{ .is_open = false, .place = low, .ring = 0, .cube = block };
    var try_count: u32 = 0;
    while (try_count < 6 and !out.is_open) : (try_count += 1) {
        out.place = low + threeChances(state) * splat(spacing * 0.999);
        const fine: Place = vr.fineCubeAt(out.place);
        out.ring = LandWalk.ringAt(fine);
        if (out.ring < LandWalk.ringCount()) {
            out.cube = LandWalk.cubeAt(out.ring, fine);
            out.is_open = LandWalk.kindAt(out.ring, out.cube) == .open;
        }
    }
    return out;
}

/// A place moved onto the face it is on: exactly the plane between the open cube and the one behind it.
pub inline fn onFace(place: Vec, side: u32, ring: u32, cube: Place) Vec {
    const width: i32 = @as(i32, 1) << @intCast(ring);
    const beyond: i32 = if ((side & 1) == 0) 0 else width;
    const axis: u32 = side >> 1;
    return .{
        if (axis == 0) _f32(cube.x * width + beyond) else place[0],
        if (axis == 1) _f32(cube.y * width + beyond) else place[1],
        if (axis == 2) _f32(cube.z * width - vr.ringDrop(ring) + beyond) else place[2],
        0.0,
    };
}

/// THE FACES THAT A POINT LIGHTS, seen from an open place in its block: for each side the nearest face that looks along
/// it, if it is no farther than the next point.
const Faces = struct {
    count: u32 = 0,
    /// A bit for each side that has one.
    sides: u32 = 0,
    /// How far they are, of the first three sides and of the other three.
    low: Vec = splat(0.0),
    high: Vec = splat(0.0),

    inline fn distanceOf(faces: Faces, side: u32) f32 {
        return if (side < 3) oneOf(faces.low, side) else oneOf(faces.high, side - 3);
    }
};

inline fn facesAround(origin: Origin, level: u32) Faces {
    var faces: Faces = .{};
    var side: u32 = 0;
    while (side < 6) : (side += 1) {
        // A face that looks along a side stands straight the other way.
        const met: Meeting = LandWalk.trace(.stop, .{
            .origin = origin.place,
            .direction = vr.sideNormal(side ^ 1),
            .farthest = _f32(lp.spacingOf(level)),
            .ring = origin.ring,
            .cube = origin.cube,
        });
        if (met.side == side and (met.outcome == .solid or met.outcome == .leaves)) {
            faces.count += 1;
            faces.sides |= @as(u32, 1) << @intCast(side);
            const far: f32 = met.distance;
            faces.low = .{
                if (side == 0) far else faces.low[0],
                if (side == 1) far else faces.low[1],
                if (side == 2) far else faces.low[2],
                0.0,
            };
            faces.high = .{
                if (side == 3) far else faces.high[0],
                if (side == 4) far else faces.high[1],
                if (side == 5) far else faces.high[2],
                0.0,
            };
        }
    }
    return faces;
}

/// One face, and the open cube before it, where its rays begin.
const Stand = struct {
    side: u32,
    ring: u32,
    cube: Place,

    /// A place on the face: how far along it, from 0 to 1.
    inline fn placeAt(stand: Stand, first: f32, second: f32) Vec {
        const width: i32 = @as(i32, 1) << @intCast(stand.ring);
        const low: Vec = vec(
            _f32(stand.cube.x * width),
            _f32(stand.cube.y * width),
            _f32(stand.cube.z * width - vr.ringDrop(stand.ring)),
        );
        const share: Vec = vec(first, if ((stand.side >> 1) == 0) first else second, second);
        return onFace(low + share * splat(_f32(width)), stand.side, stand.ring, stand.cube);
    }
};

inline fn standAt(origin: Origin, faces: Faces, side: u32) Stand {
    // A quarter of a finest cube before the face.
    const before: Vec = origin.place + vr.sideNormal(side) * splat(0.25 - faces.distanceOf(side));
    const fine: Place = vr.fineCubeAt(before);
    const ring: u32 = min(LandWalk.ringAt(fine), LandWalk.ringCount() - 1);
    return .{ .side = side, .ring = ring, .cube = LandWalk.cubeAt(ring, fine) };
}

/// The side of the `number`-th bit, from 0 on, that is set in `sides`.
inline fn sideOfBit(sides: u32, number: u32) u32 {
    var out: u32 = 0;
    var passed: u32 = 0;
    var side: u32 = 0;
    while (side < 6) : (side += 1) {
        const is_set: bool = ((sides >> @intCast(side)) & 1) != 0;
        if (is_set and passed == number) {
            out = side;
        }
        passed += if (is_set) 1 else 0;
    }
    return out;
}

/// The sides that look towards a direction.
inline fn sidesTowards(direction: Vec) u32 {
    const along_x: u32 = if (direction[0] > 0.0) 1 else 2;
    const along_y: u32 = if (direction[1] > 0.0) 4 else 8;
    const along_z: u32 = if (direction[2] > 0.0) 16 else 32;
    return along_x | along_y | along_z;
}

/// Of a point's two faces on an axis the one that a light shines on, or else the other: a leaf is lit from behind too.
/// The point has one of them.
inline fn sideOnAxis(faces: Faces, axis: u32, towards_light: u32) u32 {
    const pair: u32 = (faces.sides >> @intCast(2 * axis)) & 3;
    const lit: u32 = pair & (towards_light >> @intCast(2 * axis));
    const one: u32 = if (lit != 0) lit else pair;
    return 2 * axis + (if ((one & 1) != 0) @as(u32, 0) else 1);
}

/// THE SHARES OF THE SUN'S AND THE FIRES' LIGHT that arrive on a point's faces, by one ray to each from every axis that
/// has a face in this turn; they join the shares of the turns before that had one. To be called before the turn's light
/// joins the point's: a side without light says that no turn has found a face there.
inline fn updateShares(
    start: u32,
    origin: Origin,
    faces: Faces,
    share_of_new: f32,
    state: *u32,
) void {
    const has_sun: bool = P.sun_z > 0.0;
    const picked: PickedFire = pickFire(origin.place, state);
    const flame_number: u32 = oneOfThree(nextChance(state));
    const near_flame: Flame = flameOf(picked.fire, flame_number, origin.place, threeChances(state));
    const has_fire: bool = P.fire_count > 0 and sumOf(near_flame.light) * picked.stands_for >= faint_fire;
    const old_sun: u32 = b_points[start + lp.word_sun_shares];
    const old_fire: u32 = b_points[start + lp.word_fire_shares];
    const to_sun: u32 = sidesTowards(sunDirection());
    const to_fire: u32 = sidesTowards(picked.fire.middle - origin.place);
    var sun: Vec = splat(0.0);
    var fire: Vec = splat(0.0);
    // One place in the program for all of them: the walk is long. First to the sun, then to the fire.
    var ray: u32 = 0;
    while (ray < 6) : (ray += 1) {
        const axis: u32 = ray % 3;
        const is_to_fire: bool = ray >= 3;
        const has_face: bool = ((faces.sides >> @intCast(2 * axis)) & 3) != 0;
        const old: f32 = lp.unpackShare(if (is_to_fire) old_fire else old_sun, axis);
        var share: f32 = 0.0;
        if (has_face and (if (is_to_fire) has_fire else has_sun)) {
            const side: u32 = sideOnAxis(faces, axis, if (is_to_fire) to_fire else to_sun);
            const stand: Stand = standAt(origin, faces, side);
            const from: Vec = stand.placeAt(nextChance(state), nextChance(state));
            const flame: Flame = flameOf(picked.fire, flame_number, from, threeChances(state));
            const met: Meeting = LandWalk.trace(.dim, .{
                .origin = from,
                .direction = if (is_to_fire) flame.direction else sunDirection(),
                .farthest = if (is_to_fire) max(flame.distance - fire_gap, 0.01) else 60000.0,
                .leaf_loss = P.leaf_loss,
                .ring = stand.ring,
                .cube = stand.cube,
            });
            count(stat_points, met);
            share = if (met.outcome == .nothing) met.light else 0.0;
        }
        const first_side: u32 = start + lp.word_sky + 2 * axis;
        const is_first: bool = b_points[first_side] == 0 and b_points[first_side + 1] == 0;
        const joined_share: f32 = if (is_first) share else old + (share - old) * share_of_new;
        // A point of a coarse level looks from another place in each turn, and may find no face: that says nothing.
        const mean: f32 = if (has_face) joined_share else old;
        const on_axis: Vec = .{
            if (axis == 0) mean else 0.0,
            if (axis == 1) mean else 0.0,
            if (axis == 2) mean else 0.0,
            0.0,
        };
        if (is_to_fire) {
            fire += on_axis;
        } else {
            sun += on_axis;
        }
    }
    b_points[start + lp.word_sun_shares] = lp.packShares(sun, nextChance(state));
    b_points[start + lp.word_fire_shares] = lp.packShares(fire, nextChance(state));
}

/// The mean of what a word knew and of new light. A word is 0 as long as no ray has brought anything to it; then it
/// never is again, however dark it gets.
inline fn joined(at: u32, light: Vec, share_of_new: f32, chance: f32) void {
    const old: u32 = b_points[at];
    const mean: Vec = if (old == 0) light else lerp(lp.unpackLight(old), light, share_of_new);
    b_points[at] = max(lp.packLight(mean, chance), 1);
}

/// ONE TURN OF A POINT. From an open place in its block it finds the faces it lights; from each of them it casts its
/// share of the rays, the more the straighter, since light counts so on a face. What they bring joins the mean of the
/// turns before.
pub fn updatePoints(id: u32) void {
    if (id >= min(b_work[work_list_count], most_points_a_frame)) {
        return;
    }
    const index: u32 = b_work[work_list + id];
    const level: u32 = P.first_level + index / lp.points_per_level;
    const block: Place = lp.blockOf(index % lp.points_per_level, lp.firstBlock(level, eyePlace()));
    const start: u32 = index * lp.point_words;
    const identity: u32 = lp.identityOf(block);
    const is_known: bool = b_points[start + lp.word_identity] == identity;
    const turns: u32 = if (is_known) b_points[start + lp.word_turns] else 0;
    if (!is_known) {
        b_points[start + lp.word_identity] = identity;
        var word: u32 = lp.word_turns;
        while (word < lp.point_words) : (word += 1) {
            b_points[start + word] = 0;
        }
    }

    var state: u32 = chancesOf(index, 2);
    const origin: Origin = openPlaceIn(block, level, &state);
    if (!origin.is_open) {
        return;
    }
    const faces: Faces = facesAround(origin, level);
    if (faces.count == 0) {
        return;
    }

    // From turn to turn the places on a face and the directions move on evenly, so the mean of a few dozen turns
    // stands almost still.
    // A later turn counts for more: the first ones saw the points around before those knew the light of their own
    // neighbours. A plain mean of all turns would stay too dark for hundreds of them.
    const share_of_new: f32 = 2.0 / _f32(min(turns, P.most_turns) + 2);
    updateShares(start, origin, faces, share_of_new, &state);

    const start_1: u32 = hash32(index);
    const start_2: u32 = hash32(start_1);
    const start_3: u32 = hash32(start_2);
    const start_4: u32 = hash32(start_3);
    const rays_a_face: u32 = rays_a_turn / faces.count;
    var stand: Stand = standAt(origin, faces, sideOfBit(faces.sides, 0));
    var sky: Vec = splat(0.0);
    var fire: Vec = splat(0.0);
    var ray: u32 = 0;
    while (ray < rays_a_face * faces.count) : (ray += 1) {
        const number: u32 = turns *% rays_a_turn +% ray;
        const from: Vec = stand.placeAt(
            evenChance(start_1, number, even_step_1),
            evenChance(start_2, number, even_step_2),
        );
        const direction: Vec = spreadFrom(
            stand.side,
            evenChance(start_3, number, even_step_3),
            evenChance(start_4, number, even_step_4),
        );
        const met: Meeting = LandWalk.trace(.stop, .{
            .origin = from,
            .direction = direction,
            .farthest = farthest_bounce,
            .ring = stand.ring,
            .cube = stand.cube,
        });
        count(stat_points, met);
        const shine: Shine = shineOf(met, from, direction);
        sky += shine.sky;
        fire += shine.fire;
        const done: u32 = ray + 1;
        if (done % rays_a_face == 0) {
            const whole: Vec = splat(1.0 / _f32(rays_a_face));
            joined(start + lp.word_sky + stand.side, sky * whole, share_of_new, nextChance(&state));
            joined(start + lp.word_fire + stand.side, fire * whole, share_of_new, nextChance(&state));
            sky = splat(0.0);
            fire = splat(0.0);
            if (done < rays_a_face * faces.count) {
                stand = standAt(origin, faces, sideOfBit(faces.sides, done / rays_a_face));
            }
        }
    }

    b_points[start + lp.word_turns] = turns +% 1;
}

// ---- What a pixel shows ----

/// A cube of a ring in one word: 9 bits for x and for y, 10 for z, counted from the first chunk of the ring's table,
/// and 3 for the ring.
inline fn packPlace(ring: u32, cube: Place) u32 {
    const first: Place = LandWalk.tableAt(ring).first;
    const side: i32 = _i32(vr.chunk_side);
    const x: u32 = @bitCast(clamp(cube.x - first.x * side, 0, 511));
    const y: u32 = @bitCast(clamp(cube.y - first.y * side, 0, 511));
    const z: u32 = @bitCast(clamp(cube.z - first.z * side, 0, 1023));
    return x | (y << 9) | (z << 18) | (ring << 28);
}

inline fn unpackPlace(word: u32, ring: u32) Place {
    const first: Place = LandWalk.tableAt(ring).first;
    const side: i32 = _i32(vr.chunk_side);
    return .{
        .x = first.x * side + _i32(word & 511),
        .y = first.y * side + _i32((word >> 9) & 511),
        .z = first.z * side + _i32((word >> 18) & 1023),
    };
}

/// The palette's place for a cube of a chunk that is all solid.
pub const stone_material: u32 = 5;

/// What a cube is made of: a byte of `looks`.
inline fn materialAt(ring: u32, cube: Place) u32 {
    const entry: u32 = LandWalk.entryAt(ring, cube);
    if (entry < vr.entry_first_record) {
        return stone_material;
    }
    const record: u32 = (entry - b_land[1]) / vr.record_words;
    const x: u32 = vr.localPlace(cube.x);
    const index: u32 = x + vr.chunk_side * (vr.localPlace(cube.y) + vr.chunk_side * vr.localPlace(cube.z));
    const shift: u5 = @intCast((index & 3) * 8);
    return (b_looks[palette_words + record * looks_words + (index >> 2)] >> shift) & 0xFF;
}

/// A place on a face, and the open cube before it, where a ray begins.
const Surface = struct {
    is_there: bool,
    is_leaves: bool,
    at: Vec,
    side: u32,
    ring: u32,
    cube: Place,
    material: u32,
    distance: f32,
};

inline fn surfaceOf(pixel: u32) Surface {
    const what: u32 = b_hits[pixel * hit_words + 2];
    const place: u32 = b_hits[pixel * hit_words + 1];
    const distance: f32 = @bitCast(b_hits[pixel * hit_words]);
    const side: u32 = what & 7;
    const ring: u32 = place >> 28;
    const cube: Place = unpackPlace(place, ring);
    const at: Vec = eyePlace() + pixelDirection(pixel) * splat(distance);
    const outcome: u32 = (what >> 3) & 7;
    return .{
        .is_there = outcome != 0,
        .is_leaves = outcome == @backingInt(vr.Outcome.leaves),
        .at = onFace(at, side, ring, cube),
        .side = side,
        .ring = ring,
        .cube = cube,
        .material = (what >> 8) & 0xFF,
        .distance = distance,
    };
}

pub fn castEye(id: u32) void {
    if (id >= P.width * P.height) {
        return;
    }
    const eye: Vec = eyePlace();
    const met: Meeting = LandWalk.trace(.stop, .{
        .origin = eye,
        .direction = pixelDirection(id),
        .farthest = 60000.0,
        .ring = 0,
        .cube = vr.fineCubeAt(eye),
    });
    count(stat_eye, met);
    const is_met: bool = met.side != vr.side_none and (met.outcome == .solid or met.outcome == .leaves);
    var place: u32 = 0;
    var what: u32 = 0;
    if (is_met) {
        place = packPlace(met.ring, vr.beyondSide(met.cube, met.side));
        what = met.side | (@backingInt(met.outcome) << 3) | (materialAt(met.ring, met.cube) << 8);
    }
    b_hits[id * hit_words] = @bitCast(met.distance);
    b_hits[id * hit_words + 1] = place;
    b_hits[id * hit_words + 2] = what;
    b_hits[id * hit_words + 3] = met.steps;
}

// ---- Straight from the sun and the fires ----

/// A ray from a surface to something that gives light.
const Way = struct {
    from: Vec,
    direction: Vec,
    farthest: f32,
    ring: u32,
    cube: Place,
};

/// The share of the light that comes through on a way: none past something solid, less through leaves.
inline fn shareOf(way: Way, kind: u32) f32 {
    const met: Meeting = LandWalk.trace(.dim, .{
        .origin = way.from,
        .direction = way.direction,
        .farthest = way.farthest,
        .leaf_loss = P.leaf_loss,
        .ring = way.ring,
        .cube = way.cube,
    });
    count(kind, met);
    return if (met.outcome == .nothing) met.light else 0.0;
}

/// The way from a place on a surface to somewhere on the sun. A leaf that looks away from the sun is lit through its
/// own cube.
inline fn wayToSun(surface: Surface, from: Vec, chance: Vec) Way {
    const is_from_behind: bool = dot3(vr.sideNormal(surface.side), sunDirection()) < 0.0;
    return .{
        .from = from,
        .direction = towardSun(chance),
        .farthest = 60000.0,
        .ring = surface.ring,
        .cube = if (is_from_behind) vr.beyondSide(surface.cube, surface.side ^ 1) else surface.cube,
    };
}

inline fn wayToFlame(surface: Surface, from: Vec, flame: Flame) Way {
    return .{
        .from = from,
        .direction = flame.direction,
        .farthest = max(flame.distance - fire_gap, 0.01),
        .ring = surface.ring,
        .cube = surface.cube,
    };
}

/// The fire that would give a surface the most light if nothing were in the way, and that light, without its flicker.
const BrightestFire = struct {
    index: u32,
    light: Vec,
};

inline fn brightestFireAt(place: Vec, side: u32) BrightestFire {
    var out: BrightestFire = .{ .index = 0, .light = splat(0.0) };
    var index: u32 = 0;
    while (index < P.fire_count) : (index += 1) {
        const light: Vec = fireUnhindered(fireAt(index), place, side);
        if (sumOf(light) > sumOf(out.light)) {
            out = .{ .index = index, .light = light };
        }
    }
    return out;
}

// ---- What a texel keeps ----

/// A TEXEL is the smallest piece of a cube's side that is lit as a whole, as in the pictures on the cubes: a sixteenth
/// of a cube, and twice, four times as much farther away, so that none is smaller than a pixel.
const Texel = struct {
    middle: Vec,
    /// What tells it from every other. Never 0.
    identity: u32,
    /// How many frames before frame 0 its turns are counted from: other than its neighbours', so that not all cast
    /// their rays in the same frame, and any few of them that lie together do in all.
    phase: u32,
};

/// The size of a surface's texels: how often a sixteenth of a finest cube is doubled.
inline fn grainOf(surface: Surface) u32 {
    const across: Vec = vec(P.right_x, P.right_y, P.right_z);
    const pixel: f32 = surface.distance * 2.0 * sqrt(dot3(across, across)) / _f32(P.width);
    var doublings: u32 = surface.ring;
    var width: f32 = _f32(@as(u32, 1) << @intCast(surface.ring)) / 16.0;
    while (width < pixel and doublings < surface.ring + 4) : (doublings += 1) {
        width *= 2.0;
    }
    return doublings;
}

/// How wide a texel is, in finest cubes.
inline fn texelWidth(doublings: u32) f32 {
    return _f32(@as(u32, 1) << @intCast(doublings)) / 16.0;
}

/// The texel of a side that a place on it lies in.
inline fn texelAt(place: Vec, side: u32, doublings: u32) Texel {
    const width: Vec = splat(texelWidth(doublings));
    const number: Vec = @floor(place / width);
    const middle: Vec = (number + splat(0.5)) * width;
    const x: i32 = @trunc(number[0]);
    const y: i32 = @trunc(number[1]);
    const z: i32 = @trunc(number[2]);
    const seed: u32 = hash32(@as(u32, @bitCast(z)) *% 128 +% doublings *% 8 +% side);
    const axis: u32 = side >> 1;
    return .{
        .middle = .{
            if (axis == 0) place[0] else middle[0],
            if (axis == 1) place[1] else middle[1],
            if (axis == 2) place[2] else middle[2],
            0.0,
        },
        .identity = hash32(@as(u32, @bitCast(x)) +% hash32(@as(u32, @bitCast(y)) +% seed)) | 1,
        .phase = @as(u32, @bitCast(x)) +% @as(u32, @bitCast(y)) *% 3 +% @as(u32, @bitCast(z)) *% 5,
    };
}

/// The two ways across a side.
inline fn firstWayAcross(side: u32) Vec {
    return if ((side >> 1) == 0) vec(0.0, 1.0, 0.0) else vec(1.0, 0.0, 0.0);
}

inline fn secondWayAcross(side: u32) Vec {
    return if ((side >> 1) == 2) vec(0.0, 1.0, 0.0) else vec(0.0, 0.0, 1.0);
}

/// WHAT IS KNOWN OF A TEXEL: how often it has cast its rays, counted up to 255 (0: nothing is known), which fire could
/// give it the most, and the shares of the light, from 0 to 1, that arrive there.
const Kept = struct {
    turns: u32,
    fire: u32,
    /// Of the sun's light, then of each flame's of that fire.
    shares: Vec,
};

/// The same in two words: 8 bits for the turns, 4 for the fire and 16 for the sun's share; 10 for each flame's.
const KeptWords = struct {
    first: u32,
    second: u32,
};

const nothing_kept: KeptWords = .{ .first = 0, .second = 0 };

/// `chance`, from 0 to 1, decides which way the shares are rounded, so that a mean that moves by less than a step still
/// moves.
inline fn packKept(kept: Kept, chance: f32) KeptWords {
    const sun: u32 = @trunc(min(clamp01(kept.shares[0]) * 65535.0 + chance, 65535.0));
    const flame_1: u32 = @trunc(min(clamp01(kept.shares[1]) * 1023.0 + chance, 1023.0));
    const flame_2: u32 = @trunc(min(clamp01(kept.shares[2]) * 1023.0 + chance, 1023.0));
    const flame_3: u32 = @trunc(min(clamp01(kept.shares[3]) * 1023.0 + chance, 1023.0));
    return .{
        .first = min(kept.turns, 255) | (kept.fire << 8) | (sun << 16),
        .second = flame_1 | (flame_2 << 10) | (flame_3 << 20),
    };
}

inline fn unpackKept(words: KeptWords) Kept {
    return .{
        .turns = words.first & 0xFF,
        .fire = (words.first >> 8) & 0xF,
        .shares = .{
            _f32(words.first >> 16) / 65535.0,
            _f32(words.second & 0x3FF) / 1023.0,
            _f32((words.second >> 10) & 0x3FF) / 1023.0,
            _f32((words.second >> 20) & 0x3FF) / 1023.0,
        },
    };
}

/// Where what the pixels keep begins in `hits`: the even frames' half or the odd ones'.
inline fn keptStart(frame: u32) u32 {
    return P.width * P.height * (hit_words + (frame & 1) * kept_words);
}

/// What a pixel knows about a texel, in the frame whose half begins at `start`: nothing when it shows another.
inline fn knownOf(start: u32, pixel: u32, identity: u32) KeptWords {
    if (pixel == no_pixel) {
        return nothing_kept;
    }
    const at: u32 = start + pixel * kept_words;
    return if (b_hits[at] == identity) .{ .first = b_hits[at + 1], .second = b_hits[at + 2] } else nothing_kept;
}

/// How many turns a texel counts at most: then it begins again at half of them, so its chances never stand still.
const most_kept_turns: u32 = 255;

/// After how many frames a texel casts its next rays: at once while it knows little. A power of two.
inline fn restOf(turns: u32) u32 {
    var rest: u32 = 1;
    while (2 * rest <= turns and rest < P.kept_period) {
        rest *= 2;
    }
    return rest;
}

/// Whether all shares are 0 or 1.
inline fn areWhole(shares: Vec) bool {
    const off: Vec = splat(0.5) - @abs(shares - splat(0.5));
    return max(max(off[0], off[1]), max(off[2], off[3])) < 0.0015;
}

/// Whether a texel can do without its next rays: it has cast a few, all of them have found the same, and so have those
/// of the texels to its four sides. Where one of those knows better, the edge of a shadow is near.
inline fn isSure(
    words: KeptWords,
    texel: Texel,
    side: u32,
    doublings: u32,
    before: Camera,
) bool {
    const known: Kept = unpackKept(words);
    var is_alike: bool = known.turns >= 9 and areWhole(known.shares);
    const width: f32 = texelWidth(doublings);
    inline for (0..4) |number| {
        if (is_alike) {
            const way: Vec = if (number < 2) firstWayAcross(side) else secondWayAcross(side);
            const off: Vec = way * splat(if ((number & 1) == 0) width else -width);
            const beside: Texel = texelAt(texel.middle + off, side, doublings);
            const other: KeptWords = knownOf(keptStart(P.frame +% 1), pixelOf(before, beside.middle), beside.identity);
            const has_same: bool = (other.first >> 8) == (words.first >> 8) and other.second == words.second;
            is_alike = other.first == 0 or has_same;
        }
    }
    return is_alike;
}

/// WHAT EACH PIXEL KNOWS OF ITS TEXEL from the frame before, wherever the texel was in that picture; and the list of
/// the pixels that cast rays now. A texel covers many pixels when it is near: the one that its middle lies in casts the
/// rays for all of them.
pub fn recallShares(id: u32) void {
    if (id >= P.width * P.height) {
        return;
    }
    const now_at: u32 = keptStart(P.frame) + id * kept_words;
    const surface: Surface = surfaceOf(id);
    if (!surface.is_there) {
        b_hits[now_at] = 0;
        return;
    }
    const side: u32 = surface.side;
    const doublings: u32 = grainOf(surface);
    const texel: Texel = texelAt(surface.at, side, doublings);
    const before: Camera = cameraBefore();
    const before_start: u32 = keptStart(P.frame +% 1);
    var words: KeptWords = nothing_kept;
    // Whether the pixel of the texel's middle knows it: then that one casts the rays.
    var is_led: bool = false;
    if (P.has_past != 0) {
        words = knownOf(before_start, pixelOf(before, texel.middle), texel.identity);
        is_led = words.first != 0;
        if (!is_led) {
            const old_pixel: u32 = pixelOf(before, surface.at);
            words = knownOf(before_start, old_pixel, texel.identity);
            if (words.first == 0) {
                // The texels have become larger or smaller with the distance: what the old one knew is a start, as
                // good as a few turns.
                const finer: u32 = if (doublings > 0) doublings - 1 else 0;
                const wider_one: Texel = texelAt(surface.at, side, doublings + 1);
                const finer_one: Texel = texelAt(surface.at, side, finer);
                const from_wider: KeptWords = knownOf(before_start, old_pixel, wider_one.identity);
                const from_finer: KeptWords = knownOf(before_start, old_pixel, finer_one.identity);
                words = if (from_wider.first != 0) from_wider else from_finer;
                words.first = (words.first & 0xFFFF_FF00) | min(words.first & 0xFF, 6);
            }
        }
    }
    b_hits[now_at] = texel.identity;
    b_hits[now_at + 1] = words.first;
    b_hits[now_at + 2] = words.second;

    const turns: u32 = words.first & 0xFF;
    var is_due: bool = turns == 0;
    if (!is_due and (!is_led or pixelOf(cameraNow(), texel.middle) == id)) {
        const tick: u32 = P.frame +% texel.phase;
        const rest: u32 = restOf(turns);
        is_due = tick % rest == 0;
        if (is_due and tick % (rest * P.calm_rounds) != 0) {
            is_due = !isSure(words, texel, side, doublings, before);
        }
    }
    if (is_due) {
        const place: u32 = k.atomicAdd(b_work, work_ray_count, 1);
        k.atomicStore(b_work, work_rays + place, id);
    }
}

/// A place in the sun or in a flame, for `towardSun` and `flameOf`: any few that follow one another are spread evenly.
inline fn evenPlace(number: u32) Vec {
    return vec(
        evenChance(0, number, even_step_1),
        evenChance(0, number, even_step_2),
        evenChance(0, number, even_step_3),
    );
}

/// THE RAYS OF A TEXEL THAT IS DUE, one to the sun and one to a flame of the fire that could give it the most, each to
/// another place in them than the last ones. What they find joins the texel's means.
pub fn castStraight(id: u32) void {
    if (id >= min(b_work[work_ray_count], P.width * P.height)) {
        return;
    }
    const pixel: u32 = b_work[work_rays + id];
    const surface: Surface = surfaceOf(pixel);
    const texel: Texel = texelAt(surface.at, surface.side, grainOf(surface));
    const words_at: u32 = keptStart(P.frame) + pixel * kept_words + 1;
    const old: Kept = unpackKept(.{ .first = b_hits[words_at], .second = b_hits[words_at + 1] });
    // Every texel goes through the sun and the flames in the same order and at the same time, so that neighbours come
    // to the same mean: where each had an order of its own, a soft shadow was full of grain.
    const number: u32 = if (old.turns < 9) old.turns else (P.frame +% texel.phase) / P.kept_period;
    const flame_number: u32 = number % flames_a_fire;
    const brightest: BrightestFire = brightestFireAt(texel.middle, surface.side);
    // What was known of another fire says nothing about this one: its three flames begin anew.
    const fire_turns: u32 = if (old.fire == brightest.index) old.turns else 0;
    var shares: Vec = old.shares;
    // One place in the program for both rays: the walk is long.
    var is_to_fire: bool = false;
    var ray: u32 = 0;
    while (ray < 2) : (ray += 1) {
        is_to_fire = ray == 1;
        const is_worth_it: bool = if (is_to_fire)
            sumOf(brightest.light) >= faint_fire
        else
            P.sun_z > 0.0 and sunFacing(surface.side, surface.is_leaves) > 0.0;
        if (is_worth_it) {
            const flame_place: Vec = evenPlace(number / flames_a_fire);
            const flame: Flame = flameOf(fireAt(brightest.index), flame_number, texel.middle, flame_place);
            const way: Way = if (is_to_fire)
                wayToFlame(surface, texel.middle, flame)
            else
                wayToSun(surface, texel.middle, evenPlace(number));
            const share: f32 = shareOf(way, if (is_to_fire) stat_fire else stat_sun);
            const sun_part: f32 = 1.0 / _f32(min(old.turns, P.kept_sun_rays - 1) + 1);
            const flame_part: f32 = 1.0 / _f32(min(fire_turns / flames_a_fire, P.kept_flame_rays - 1) + 1);
            // At first the ray to one flame speaks for all three.
            const has_flames: bool = fire_turns != 0;
            const share_of_new: Vec = .{
                if (is_to_fire) 0.0 else sun_part,
                if (is_to_fire and (flame_number == 0 or !has_flames)) flame_part else 0.0,
                if (is_to_fire and (flame_number == 1 or !has_flames)) flame_part else 0.0,
                if (is_to_fire and (flame_number == 2 or !has_flames)) flame_part else 0.0,
            };
            shares += (splat(share) - shares) * share_of_new;
        }
    }
    const turns: u32 = if (old.turns >= most_kept_turns) most_kept_turns / 2 else old.turns + 1;
    const now: KeptWords = packKept(.{
        .turns = if (fire_turns == 0) 1 else turns,
        .fire = brightest.index,
        .shares = shares,
    }, evenChance(pixel, P.frame, even_step_3));
    b_hits[words_at] = now.first;
    b_hits[words_at + 1] = now.second;
}

// ---- The light on what a pixel shows ----

/// What a pixel shows of its texel's shares and its neighbours', of each as much as the place is near its middle, so
/// that no square of a texel is seen where a shadow is soft. A neighbour that no pixel shows, or that is another size,
/// is left out, and so are the flames of another fire.
inline fn smoothShares(id: u32, surface: Surface) Kept {
    const side: u32 = surface.side;
    const doublings: u32 = grainOf(surface);
    const width: f32 = texelWidth(doublings);
    const own: Texel = texelAt(surface.at, side, doublings);
    const now_start: u32 = keptStart(P.frame);
    const own_at: u32 = now_start + id * kept_words + 1;
    var out: Kept = unpackKept(.{ .first = b_hits[own_at], .second = b_hits[own_at + 1] });
    if (P.edges == edges_sharp) {
        return out;
    }
    const off: Vec = (surface.at - own.middle) / splat(width);
    const off_first: f32 = dot3(off, firstWayAcross(side));
    const off_second: f32 = dot3(off, secondWayAcross(side));
    const to_first: Vec = firstWayAcross(side) * splat(if (off_first < 0.0) -width else width);
    const to_second: Vec = secondWayAcross(side) * splat(if (off_second < 0.0) -width else width);
    const share_first: f32 = clamp01(@abs(off_first));
    const share_second: f32 = clamp01(@abs(off_second));
    var weights: Vec = splat((1.0 - share_first) * (1.0 - share_second));
    var sum: Vec = out.shares * weights;
    inline for (1..4) |number| {
        const is_first: bool = (number & 1) != 0;
        const is_second: bool = (number & 2) != 0;
        const step: Vec = (if (is_first) to_first else splat(0.0)) + (if (is_second) to_second else splat(0.0));
        const beside: Texel = texelAt(own.middle + step, side, doublings);
        const words: KeptWords = knownOf(now_start, pixelOf(cameraNow(), beside.middle), beside.identity);
        if (words.first != 0) {
            const known: Kept = unpackKept(words);
            const share_of_first: f32 = if (is_first) share_first else 1.0 - share_first;
            const weight: f32 = share_of_first * (if (is_second) share_second else 1.0 - share_second);
            const of_flames: f32 = if (known.fire == out.fire) weight else 0.0;
            const weight_of_each: Vec = .{ weight, of_flames, of_flames, of_flames };
            weights += weight_of_each;
            sum += known.shares * weight_of_each;
        }
    }
    out.shares = sum / weights;
    return out;
}

/// The fires' light on a surface: of the texel's own one the shares of the flames that its rays found, of the others
/// the share that the points know.
inline fn firesOn(surface: Surface, kept: Kept, others_share: f32) Vec {
    const flame_shares: Vec = .{ kept.shares[1], kept.shares[2], kept.shares[3], 0.0 };
    var light: Vec = splat(0.0);
    var index: u32 = 0;
    while (index < P.fire_count) : (index += 1) {
        const fire: Fire = fireAt(index);
        const own_part: f32 = dot3(fire.flames, flame_shares) / 3.0;
        const part: f32 = if (index == kept.fire) own_part else flickerOf(fire) * others_share;
        light += fireUnhindered(fire, surface.at, surface.side) * splat(part);
    }
    return light;
}

/// THE LIGHT ON WHAT EACH PIXEL SHOWS: straight from the sun and the fires by the shares its texel keeps, and what the
/// points around know of the rest.
pub fn lightPixels(id: u32) void {
    if (id >= P.width * P.height) {
        return;
    }
    const surface: Surface = surfaceOf(id);
    var light: Vec = splat(0.0);
    if (surface.is_there) {
        const near: Gathered = LightPoints.gather(.{}, surface.at, surface.side);
        if (P.has_bounces != 0) {
            const known: Vec = near.sky + near.fire * splat(fireFlicker());
            light = lerp(known, farLight(surface.side), near.far_share);
        }
        if (P.straight_light != straight_none) {
            const sun_share: f32 = lerp(near.sun_share, 1.0, near.far_share);
            const fire_share: f32 = near.fire_share;
            var kept: Kept = .{ .turns = 0, .fire = 0, .shares = .{ sun_share, fire_share, fire_share, fire_share } };
            if (P.straight_light == straight_by_rays) {
                kept = smoothShares(id, surface);
            }
            light += sunLight() * splat(sunFacing(surface.side, surface.is_leaves) * kept.shares[0]);
            light += firesOn(surface, kept, fire_share);
        }
    }
    b_light[id] = .{ light[0], light[1], light[2], 1.0 };
}

/// The sun's light on a surface, by one ray.
inline fn sunOn(surface: Surface, chance: Vec) Vec {
    const facing: f32 = sunFacing(surface.side, surface.is_leaves);
    if (facing <= 0.0 or P.sun_z <= 0.0) {
        return splat(0.0);
    }
    return sunLight() * splat(facing * shareOf(wayToSun(surface, surface.at, chance), stat_sun));
}

/// A fire's light on a surface, by one ray to a place in one of its flames.
inline fn fireOn(surface: Surface, fire: Fire, number: u32, chance: Vec) Vec {
    const flame: Flame = flameOf(fire, number, surface.at, chance);
    const facing: f32 = dot3(vr.sideNormal(surface.side), flame.direction);
    const light: Vec = flame.light * splat(facing * oneOf(fire.flames, number));
    if (facing <= 0.0 or sumOf(light) < faint_fire) {
        return splat(0.0);
    }
    return light * splat(shareOf(wayToFlame(surface, surface.at, flame), stat_fire));
}

/// THE TRUTH, for comparison: one whole light path for each pixel, bounce by bounce, with a ray to the sun and one to
/// a fire from each place it comes to. `light` adds them up.
pub fn tracePaths(id: u32) void {
    if (id >= P.width * P.height) {
        return;
    }
    var state: u32 = chancesOf(id, 3);
    var surface: Surface = surfaceOf(id);
    var light: Vec = splat(0.0);
    var through: Vec = splat(1.0);
    var bounce: u32 = 0;
    var goes_on: bool = surface.is_there;
    while (goes_on) {
        if (bounce > 0 or P.straight_light != straight_none) {
            light += through * sunOn(surface, threeChances(&state));
            if (P.fire_count > 0) {
                const picked: PickedFire = pickFire(surface.at, &state);
                const number: u32 = oneOfThree(nextChance(&state));
                const from_fire: Vec = fireOn(surface, picked.fire, number, threeChances(&state));
                light += through * from_fire * splat(picked.stands_for);
            }
        }
        const first: f32 = nextChance(&state);
        const second: f32 = nextChance(&state);
        const direction: Vec = spreadFrom(surface.side, first, second);
        const met: Meeting = LandWalk.trace(.stop, .{
            .origin = surface.at,
            .direction = direction,
            .farthest = 60000.0,
            .ring = surface.ring,
            .cube = surface.cube,
        });
        bounce += 1;
        if (met.outcome == .nothing) {
            light += through * skyLight(direction);
            goes_on = false;
        } else if (met.side == vr.side_none or met.outcome == .lost or bounce >= P.most_bounces) {
            goes_on = false;
        } else {
            const material: u32 = materialAt(met.ring, met.cube);
            through *= vr.unpackColor(b_looks[material]);
            const open_cube: Place = vr.beyondSide(met.cube, met.side);
            surface = .{
                .is_there = true,
                .is_leaves = met.outcome == .leaves,
                .at = onFace(surface.at + direction * splat(met.distance), met.side, met.ring, open_cube),
                .side = met.side,
                .ring = met.ring,
                .cube = open_cube,
                .material = material,
                .distance = met.distance,
            };
        }
    }
    light[3] = 1.0;
    b_light[id] = if (P.path_count == 0) light else b_light[id] + light;
}

// ---- The picture ----

/// From blue over green to red.
inline fn heat(share: f32) Vec {
    const red: f32 = clamp01(2.0 * share - 0.5);
    const green: f32 = clamp01(1.5 - @abs(4.0 * share - 2.0));
    const blue: f32 = clamp01(1.0 - 2.5 * share);
    return vec(red, green, blue);
}

inline fn packPicture(color: Vec) u32 {
    return packRgba8(pow(color[0], 1.0 / 2.2), pow(color[1], 1.0 / 2.2), pow(color[2], 1.0 / 2.2), 1.0);
}

pub fn showPicture(id: u32) void {
    if (id >= P.width * P.height) {
        return;
    }
    const surface: Surface = surfaceOf(id);
    const direction: Vec = pixelDirection(id);
    var color: Vec = skyLight(direction);
    if (P.view == view_steps) {
        b_display[id] = packPicture(heat(_f32(b_hits[id * hit_words + 3]) / 96.0));
        return;
    }
    if (surface.is_there) {
        const sum: Vec = b_light[id];
        const light: Vec = sum / splat(max(sum[3], 1.0));
        const paint: Vec = if (P.view == view_light) splat(0.5) else vr.unpackColor(b_looks[surface.material]);
        const haze: f32 = 1.0 - exp(-surface.distance / 9000.0);
        color = lerp(paint * light, vec(P.horizon_red, P.horizon_green, P.horizon_blue), haze);
    }
    b_display[id] = packPicture(acesFilmic(color * splat(P.exposure)));
}

pub const kernels = [_][:0]const u8{
    "castEye",
    "listPoints",
    "updatePoints",
    "recallShares",
    "castStraight",
    "lightPixels",
    "tracePaths",
    "showPicture",
};

comptime {
    for (kernels) |name| {
        k.installKernelLean(@This(), name);
    }
}
