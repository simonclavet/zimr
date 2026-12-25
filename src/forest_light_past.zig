//! What the light in the forest keeps from one frame to the next, on the host's side (`Past`): the camera that the
//! frame before was seen from, how much of what was found then still counts, and what has changed since.

const zm = @import("zm");
const _f32 = zm._f32;
const clamp = zm.clamp;
const dot3 = zm.dot3;
const sqrt = zm.sqrt;
const vec = zm.vec;
const Vec = zm.Vec;
const kernels = @import("forest_light_kernels");
const fires_file = @import("forest_light_fires.zig");
const Fire = fires_file.Fire;
const Params = kernels.Params;
const max = zm.max;
const min = zm.min;

/// Something that has changed, and for how many frames the points have been asked about it: see `Change` in the
/// kernels.
const Change = struct {
    low: Vec,
    high: Vec,
    /// How much light a fire has brought or taken there; 0 where cubes came or went.
    fire_light: f32,
    age: u32 = 0,
};

/// How far the sun has moved from one frame to the next, as a slope, like its width.
fn sunStep(now: Params, before: Params) f32 {
    const way: Vec = vec(now.sun_x - before.sun_x, now.sun_y - before.sun_y, now.sun_z - before.sun_z);
    return sqrt(dot3(way, way));
}

fn recallCamera(params: *Params, before: Params) void {
    params.has_past = @intFromBool(before.width == params.width and before.height == params.height);
    params.old_eye_x = before.eye_x;
    params.old_eye_y = before.eye_y;
    params.old_eye_z = before.eye_z;
    params.old_forward_x = before.forward_x;
    params.old_forward_y = before.forward_y;
    params.old_forward_z = before.forward_z;
    params.old_right_x = before.right_x;
    params.old_right_y = before.right_y;
    params.old_right_z = before.right_z;
    params.old_up_x = before.up_x;
    params.old_up_y = before.up_y;
    params.old_up_z = before.up_z;
}

/// WHAT IS KNOWN OF THE FRAME BEFORE, and what has changed since.
///
/// Where cubes came or went (`changed`), or a fire was lit, went out or moved (`seeFires`), the points that this
/// matters to forget as much of what they knew as it has made old, and cast their rays in every round until they are
/// settled again. The others keep what they know and rest on.
///
/// After something that changes all the light at once, a new land or a jump of the sun (`disturb`), every point and
/// every texel casts its rays as often as it can for a while, and what they found before that counts for less.
pub const Past = struct {
    /// How many frames there have been since the last change of all the light.
    frames: u32 = 0,
    /// The params of the frame before, if its pixels kept what they found.
    before: ?Params = null,
    changes: [kernels.most_changes]Change = undefined,
    change_count: u32 = 0,
    fires: fires_file.FireWatch = .{},

    /// For so many frames after a change the texels cast their rays often.
    pub const busy_frames: u32 = 60;
    /// A texel rests so many frames, at most, from one of its rays to the next: while it is busy, and later.
    pub const busy_period: u32 = 2;
    pub const settled_period: u32 = 8;
    /// Over how many rays a texel's mean is: just after a change, and at most.
    pub const least_rays: u32 = 6;
    pub const most_rays: u32 = 64;
    /// After so many turns of all points the settled ones rest.
    pub const settled_turns: u32 = 32;

    /// All the light has changed: another land, or a jump of the sun, which `step` sees by itself.
    pub fn disturb(past: *Past) void {
        past.frames = 0;
    }

    /// CUBES CAME OR WENT in a box from `low` to `high`, in cubes of the finest ring: a tree is felled, a hole dug, a
    /// wall built. To be called before `step`, in the frame in which the land is sent.
    pub fn changed(past: *Past, low: Vec, high: Vec) void {
        past.tell(.{ .low = low, .high = high, .fire_light = 0.0 });
    }

    /// The fires of this frame: one that is new, or out, or has moved, changes the light around it. Before `step`.
    pub fn seeFires(past: *Past, fires: []const Fire) void {
        var found: [2 * kernels.most_fires]fires_file.FireChange = undefined;
        for (past.fires.look(fires, &found)) |change| {
            past.tell(.{ .low = change.place, .high = change.place, .fire_light = change.light });
        }
    }

    /// Every change counts: when the list is full, the newest one on it grows to hold the next one too.
    fn tell(past: *Past, change: Change) void {
        if (past.change_count < kernels.most_changes) {
            past.changes[past.change_count] = change;
            past.change_count += 1;
            return;
        }
        const last: *Change = &past.changes[kernels.most_changes - 1];
        // A box that is there for cubes and for a fire is taken for cubes: those are asked about in the stricter way.
        const are_fires: bool = last.fire_light > 0.0 and change.fire_light > 0.0;
        last.* = .{
            .low = min(last.low, change.low),
            .high = max(last.high, change.high),
            .fire_light = if (are_fires) last.fire_light + change.fire_light else 0.0,
        };
    }

    /// Strikes the changes that every point has been asked about off the list.
    fn forgetToldChanges(past: *Past, frames_a_round: u32) void {
        var left: u32 = 0;
        for (past.changes[0..past.change_count]) |change| {
            if (change.age < frames_a_round) {
                past.changes[left] = change;
                past.changes[left].age += 1;
                left += 1;
            }
        }
        past.change_count = left;
    }

    /// The changes as the kernels read them, for `Buffers.around` from `kernels.around_changes` on.
    pub fn changeWords(past: *const Past, out_words: *[kernels.most_changes * kernels.change_words]f32) []const f32 {
        for (past.changes[0..past.change_count], 0..) |change, number| {
            out_words[number * kernels.change_words ..][0..kernels.change_words].* = .{
                change.low[0],  change.low[1],  change.low[2],  change.fire_light,
                change.high[0], change.high[1], change.high[2], 0.0,
            };
        }
        return out_words[0 .. past.change_count * kernels.change_words];
    }

    /// The pixels of this frame keep nothing: for one that does without `recallShares`.
    pub fn forget(past: *Past) void {
        past.before = null;
    }

    /// WRITES INTO A FRAME'S PARAMS WHAT IT MAY KEEP of the one before, and remembers them for the next. Once a frame,
    /// when all else is in them.
    pub fn step(past: *Past, params: *Params) void {
        var sun_rays: u32 = most_rays;
        params.has_past = 0;
        if (past.before) |before| {
            recallCamera(params, before);
            const sun_step: f32 = sunStep(params.*, before);
            const sun_width: f32 = 2.0 * params.sun_spread;
            if (sun_step > sun_width) {
                past.disturb();
            }
            // While the sun moves, a mean reaches back until it stood its own width away: then no shadow lags behind.
            const steps_a_width: f32 = sun_width / @max(sun_step * _f32(settled_period), 1.0e-9);
            sun_rays = @trunc(clamp(steps_a_width, _f32(least_rays), _f32(most_rays)));
        }

        const turns: u32 = past.frames / params.frames_a_round;
        params.most_turns = clamp(turns, 4, settled_turns);
        params.calm_turns = settled_turns;
        params.calm_rounds = if (turns < settled_turns) 1 else 4;
        const is_busy: bool = past.frames < busy_frames;
        params.kept_period = if (is_busy) busy_period else settled_period;
        const settled_rays: u32 = (past.frames -| busy_frames) / settled_period;
        const rays_since: u32 = @min(past.frames, busy_frames) / busy_period + settled_rays;
        const kept_rays: u32 = clamp(rays_since, least_rays, most_rays);
        params.kept_sun_rays = @min(kept_rays, sun_rays);
        params.kept_flame_rays = kept_rays / kernels.flames_a_fire;
        past.forgetToldChanges(params.frames_a_round);
        params.change_count = past.change_count;
        past.frames +|= 1;
        past.before = params.*;
    }
};
