//! robot_climb - A MOTION MADE ON A FLAT FLOOR, LAID ON THE LAND (robotgpu_plan.md, N1)
//!
//!     Figure      Geno's skeleton, as far as it takes to bend his legs
//!     Heights     how high the floor of a motion is laid, under his hips and under each foot
//!     Climber     one character's, frame after frame: where he treads, and how he comes there
//!
//! Motion matching and the imaginer know a flat floor and nothing else. What they play is laid on the land here
//! (`robot_ground.zig`), a frame at a time. Under each FOOT the motion's floor is as high as what its sole is over, or
//! is about to pass over: it is up before it comes to a step, and down once it has left one. His HIPS go after the
//! lower of the two places his feet stand on or go to, for a leg can bend and not stretch; and his LEGS are bent to
//! reach (`motion_matching.solveLegIk`), each foot turned as it was. Lying or crawling he goes up and down as one, by
//! the land's level under his hips.
//!
//! AND BACK. A leader goes on from where a simulated body is, and that body stands on the land: `Climber.takeDown`
//! gives the body he would be on the flat floor, and laid again he is where he was.
//!
//! COORDINATES: the robot's, z up, metres; the skeleton's are the captures', y up, inside.

const zm = @import("zm");
const rbt = @import("robot");
const character_flow = @import("character_flow.zig");
const geno = @import("robot_geno.zig");
const motion_matching = @import("motion_matching.zig");
const robot_ground = @import("robot_ground.zig");
const track = @import("robot_track.zig");

const Vec = zm.Vec;
const Quat = zm.Quat;
const vec = zm.vec;
const splat = zm.splat;
const length3 = zm.length3;
const lerp = zm.lerp;
const smoothStep01 = zm.smoothStep01;
const assertf = zm.assertf;
const _f32 = zm._f32;
const Ground = robot_ground.Ground;
const LegJoints = motion_matching.LegJoints;

/// The most joints a skeleton may have here, and the most coordinates and freedoms a body.
const most_joints: usize = 64;
const most_coordinates: usize = 4 * most_joints;

/// WHAT OF GENO IT TAKES TO BEND HIS LEGS. The lists are another's, who lives longer (`robot_stream.GenoMotions`).
pub const Figure = struct {
    model: *const rbt.Model,
    copier: geno.Copier,
    /// Each joint's turn where no body of Geno carries it (`geno.Copier.read`).
    resting_turns: []const Quat,
    parents: []const i32,
    /// Each joint's place from its parent; the first joint's, the hips', is not read.
    offsets: []const Vec,
    legs: [2]LegJoints,
};

/// HOW HIGH THE MOTION's FLOOR IS LAID: under his hips, and under each foot.
pub const Heights = struct {
    hips: f32 = 0,
    feet: [2]f32 = .{ 0, 0 },
};

/// A place of the captures', y up, in the robot's world, z up; and a way up in the captures'.
fn toWorld(place: Vec) Vec {
    return vec(place[0], -place[2], place[1]);
}
fn upwards(height: f32) Vec {
    return vec(0, height, 0);
}

/// A foot this near where it is wanted is there, in metres.
const reached_within: f32 = 0.002;

/// A POSE OF HIS, JOINT BY JOINT, read from Geno's coordinates and written back: in the captures' frame.
const Pose = struct {
    /// Each joint's place from its parent - the hips' in the world - and its turn; then both in the world.
    places: [most_joints]Vec,
    turns: [most_joints]Quat,
    world_places: [most_joints]Vec,
    world_turns: [most_joints]Quat,

    fn read(out_pose: *Pose, figure: Figure, coordinates: []const f32) void {
        const count: usize = figure.parents.len;
        assertf(count <= most_joints, @src(), "a skeleton of {d} joints, {d} at most", .{ count, most_joints });
        @memcpy(out_pose.places[0..count], figure.offsets);
        @memcpy(out_pose.turns[0..count], figure.resting_turns);
        figure.copier.read(coordinates, out_pose.turns[0..count], &out_pose.places[0]);
        out_pose.refresh(figure);
    }

    fn refresh(pose: *Pose, figure: Figure) void {
        const skeleton: motion_matching.SkeletonPose = pose.joints(figure);
        character_flow.forwardKinematics(
            skeleton.parents,
            skeleton.local_positions,
            skeleton.local_rotations,
            skeleton.global_positions,
            skeleton.global_rotations,
        );
    }

    fn joints(pose: *Pose, figure: Figure) motion_matching.SkeletonPose {
        const count: usize = figure.parents.len;
        return .{
            .parents = figure.parents,
            .local_positions = pose.places[0..count],
            .local_rotations = pose.turns[0..count],
            .global_positions = pose.world_places[0..count],
            .global_rotations = pose.world_turns[0..count],
        };
    }

    fn hips(pose: *const Pose) Vec {
        return toWorld(pose.world_places[0]);
    }

    /// The balls of his feet, where his toes begin: what stays in its place while a foot stands.
    fn balls(pose: *const Pose, figure: Figure) [2]Vec {
        return .{
            toWorld(pose.world_places[figure.legs[0].toe]),
            toWorld(pose.world_places[figure.legs[1].toe]),
        };
    }

    fn ankles(pose: *const Pose, figure: Figure) [2]Vec {
        return .{
            toWorld(pose.world_places[figure.legs[0].foot]),
            toWorld(pose.world_places[figure.legs[1].foot]),
        };
    }

    /// HIS HIPS PUT UP BY `heights.hips` AND EACH FOOT BY ITS OWN HEIGHT, the legs bent to reach. A leg asked to be
    /// longer than its pose has it gives no more than half of what is left to a straight one at a time
    /// (`solveLegIk`'s soft clamp): `reaches` times over it is asked again.
    fn raise(
        pose: *Pose,
        figure: Figure,
        heights: Heights,
        reaches: u32,
    ) void {
        var targets: [2]Vec = undefined;
        for (&targets, figure.legs, heights.feet) |*target, leg, height| {
            target.* = pose.world_places[leg.toe] + upwards(height);
        }
        pose.places[0] += upwards(heights.hips);
        pose.refresh(figure);
        for (targets, figure.legs) |target, leg| {
            for (0..reaches) |_| {
                const reach: motion_matching.LegIkReach =
                    motion_matching.solveLegIk(pose.joints(figure), leg, target);
                const has_reached: bool = reach.short_by < reached_within;
                if (has_reached) {
                    break;
                }
            }
        }
    }

    /// The other way: his hips and his feet let down by as much, a leg stretched as far as it goes.
    fn lower(pose: *Pose, figure: Figure, heights: Heights) void {
        const down: Heights = .{ .hips = -heights.hips, .feet = .{ -heights.feet[0], -heights.feet[1] } };
        const reaches_to_the_floor: u32 = 5;
        pose.raise(figure, down, reaches_to_the_floor);
    }

    fn write(pose: *const Pose, figure: Figure, out_coordinates: []f32) void {
        figure.copier.write(pose.turns[0..figure.parents.len], pose.places[0], out_coordinates);
    }
};

/// How long ahead a foot's way is looked at, in seconds, and how far at most, in metres: a foot in the middle of a
/// swing goes faster than its step is long.
const looks_ahead_seconds: f32 = 0.2;
const looks_ahead_metres: f32 = 0.5;
/// How far apart the places on its way are, in metres; and how far behind the ankle the heel reaches.
const way_apart: f32 = 0.08;
const heel_behind: f32 = 0.05;

/// About how long a foot takes to come up to a step, and the hips after it, in seconds (`zm.DoubleSpring`).
const foot_blend_seconds: f32 = 0.12;
const hips_blend_seconds: f32 = 0.4;

/// His hips this low over the motion's floor, in metres, he goes up and down as one; this high, he walks.
const lies_under: f32 = 0.45;
const walks_over: f32 = 0.65;

/// How much of him goes up and down as one, his hips `height` over the floor: all, from 1, to nothing.
fn lyingShare(height: f32) f32 {
    return 1 - smoothStep01((height - lies_under) / (walks_over - lies_under));
}

/// WHERE A FOOT TREADS: the highest the land is under its sole and on its way; and how high it is where the foot comes
/// to stand, or stands.
const Tread = struct {
    over: f32,
    lands_on: f32,

    /// Of a foot whose ankle and ball are where they are, about to go `ahead` over the ground.
    fn of(ground: Ground, ankle: Vec, ball: Vec, ahead: Vec) Tread {
        const along: Vec = vec(ball[0] - ankle[0], ball[1] - ankle[1], 0);
        const along_length: f32 = length3(along);
        const has_a_way: bool = along_length > 0.01;
        const forward: Vec = if (has_a_way) along / splat(along_length) else splat(0);
        const heel: Vec = ankle - splat(heel_behind) * forward;
        const places: usize = @ceil(length3(ahead) / way_apart);
        var tread: Tread = .{ .over = underSole(ground, heel, ball), .lands_on = 0 };
        tread.lands_on = tread.over;
        for (1..places + 1) |place| {
            const gone: Vec = splat(_f32(place) / _f32(places)) * ahead;
            tread.lands_on = underSole(ground, heel + gone, ball + gone);
            tread.over = @max(tread.over, tread.lands_on);
        }
        return tread;
    }

    /// The highest the land is under a sole, from heel to ball.
    fn underSole(ground: Ground, heel: Vec, ball: Vec) f32 {
        const middle: Vec = splat(0.5) * (heel + ball);
        return @max(ground.topUnder(middle), @max(ground.topUnder(heel), ground.topUnder(ball)));
    }
};

/// ONE CHARACTER ON THE LAND, frame after frame.
pub const Climber = struct {
    hips: Spring = .atRest(0),
    feet: [2]Spring = @splat(.atRest(0)),
    /// Where the balls of his feet were a frame before, in the motion as it was made: what they go by.
    balls_before: ?[2]Vec = null,

    const Spring: type = zm.DoubleSpring(f32);

    pub fn heights(climber: *const Climber) Heights {
        return .{ .hips = climber.hips.value, .feet = .{ climber.feet[0].value, climber.feet[1].value } };
    }

    /// THE NEXT FRAME LAID, `seconds` after the one before: `made`, as it was made on a flat floor, into `out_laid`. On
    /// a flat floor (`ground` null, or without steps) it is the frame itself, at the floor's height.
    pub fn lay(
        climber: *Climber,
        figure: Figure,
        ground: ?Ground,
        seconds: f32,
        made: []const f32,
        out_laid: []f32,
    ) void {
        const is_flat: bool = if (ground) |given| given.place.steepness == 0 else true;
        if (is_flat) {
            const floor_height: f32 = if (ground) |given| given.place.base else 0;
            climber.* = .{ .hips = .atRest(floor_height), .feet = @splat(.atRest(floor_height)) };
            @memcpy(out_laid, made);
            out_laid[2] += floor_height;
            return;
        }
        var pose: Pose = undefined;
        pose.read(figure, made);
        climber.go(figure, ground.?, seconds, &pose);
        pose.raise(figure, climber.heights(), 1);
        pose.write(figure, out_laid);
    }

    /// A FRAME LAID AT THE HEIGHTS HE HAS: the frames of a body that was taken down (`takeDown`).
    pub fn layAsHeIs(
        climber: *Climber,
        figure: Figure,
        made: []const f32,
        out_laid: []f32,
    ) void {
        var pose: Pose = undefined;
        pose.read(figure, made);
        climber.balls_before = pose.balls(figure);
        const at: Heights = climber.heights();
        const goes_as_one: bool = at.feet[0] == at.hips and at.feet[1] == at.hips;
        if (goes_as_one) {
            @memcpy(out_laid, made);
            out_laid[2] += at.hips;
            return;
        }
        pose.raise(figure, at, 1);
        pose.write(figure, out_laid);
    }

    /// His heights go after where he treads, as he is in `pose`.
    fn go(
        climber: *Climber,
        figure: Figure,
        ground: Ground,
        seconds: f32,
        pose: *const Pose,
    ) void {
        const ankles: [2]Vec = pose.ankles(figure);
        const balls: [2]Vec = pose.balls(figure);
        const before: [2]Vec = climber.balls_before orelse balls;
        climber.balls_before = balls;
        var treads: [2]Tread = undefined;
        for (&treads, ankles, balls, before) |*tread, ankle, ball, ball_before| {
            const gone: Vec = vec(ball[0] - ball_before[0], ball[1] - ball_before[1], 0);
            const ahead: Vec = gone * splat(looks_ahead_seconds / seconds);
            const far: f32 = length3(ahead);
            const held: Vec = if (far > looks_ahead_metres) ahead * splat(looks_ahead_metres / far) else ahead;
            tread.* = .of(ground, ankle, ball, held);
        }
        const hips: Vec = pose.hips();
        const as_one: f32 = lyingShare(hips[2]);
        const lower_stand: f32 = @min(treads[0].lands_on, treads[1].lands_on);
        climber.hips.step(lerp(lower_stand, ground.levelAt(hips), as_one), hips_blend_seconds, seconds);
        for (&climber.feet, treads) |*foot, tread| {
            foot.step(lerp(tread.over, climber.hips.value, as_one), foot_blend_seconds, seconds);
        }
    }

    /// A BODY OF HIS TAKEN DOWN ONTO THE FLAT FLOOR, for his leader to go on from: `body`, as it is on the land, into
    /// `out_positions` and `out_velocities`. Each foot goes down by what its sole is over and his hips by the lower of
    /// the two, his legs stretched to it as far as they go; or he goes as one, lying. He is left at the heights that
    /// lay that body where it was.
    pub fn takeDown(
        climber: *Climber,
        figure: Figure,
        ground: Ground,
        seconds: f32,
        body: track.BodyState,
        out_positions: []f32,
        out_velocities: []f32,
    ) void {
        const is_flat: bool = ground.place.steepness == 0;
        if (is_flat) {
            const floor_height: f32 = ground.place.base;
            climber.* = .{ .hips = .atRest(floor_height), .feet = @splat(.atRest(floor_height)) };
            @memcpy(out_positions, body.positions);
            @memcpy(out_velocities, body.velocities);
            out_positions[2] -= floor_height;
            return;
        }
        var pose: Pose = undefined;
        pose.read(figure, body.positions);
        const down: Heights = heightsUnder(figure, ground, &pose);
        const balls_on_land: [2]Vec = pose.balls(figure);
        pose.lower(figure, down);
        pose.write(figure, out_positions);
        // What is left of the way down where a leg was too short is not his height yet: he comes to it.
        const balls: [2]Vec = pose.balls(figure);
        climber.* = .{ .hips = .atRest(down.hips), .balls_before = balls };
        for (&climber.feet, balls_on_land, balls) |*foot, on_land, on_the_floor| {
            foot.* = .atRest(on_land[2] - on_the_floor[2]);
        }
        // The same a frame before: his joints' speeds are those of the body on the floor.
        var numbers: [most_coordinates]f32 = undefined;
        const before: []f32 = numbers[0..body.positions.len];
        @memcpy(before, body.positions);
        rbt.integratePos(figure.model, before, body.velocities, -seconds);
        pose.read(figure, before);
        pose.lower(figure, down);
        pose.write(figure, before);
        rbt.differentiatePos(figure.model, out_velocities, before, out_positions, seconds);
    }

    /// The heights of the land a body stands or lies on.
    fn heightsUnder(figure: Figure, ground: Ground, pose: *const Pose) Heights {
        const ankles: [2]Vec = pose.ankles(figure);
        const balls: [2]Vec = pose.balls(figure);
        const left: f32 = Tread.of(ground, ankles[0], balls[0], splat(0)).over;
        const right: f32 = Tread.of(ground, ankles[1], balls[1], splat(0)).over;
        const hips: Vec = pose.hips();
        const level: f32 = ground.levelAt(hips);
        const as_one: f32 = lyingShare(hips[2] - level);
        const under_hips: f32 = lerp(@min(left, right), level, as_one);
        return .{
            .hips = under_hips,
            .feet = .{ lerp(left, under_hips, as_one), lerp(right, under_hips, as_one) },
        };
    }
};
