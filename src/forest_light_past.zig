//! What the light in the forest keeps from one frame to the next, on the host's side (`Past`): the camera that the
//! frame before was seen from, and how much of what was found then still counts.

const zm = @import("zm");
const _f32 = zm._f32;
const clamp = zm.clamp;
const dot3 = zm.dot3;
const sqrt = zm.sqrt;
const vec = zm.vec;
const Vec = zm.Vec;
const kernels = @import("forest_light_kernels");
const Params = kernels.Params;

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

/// WHAT IS KNOWN OF THE FRAME BEFORE. After something has changed the light at once - a tree felled, a fire lit, a jump
/// of the sun - every point and every texel casts its rays as often as it can for a while, and what they found before
/// that counts for less. Then they rest, most of the time.
pub const Past = struct {
    /// How many frames there have been since the last such change.
    frames: u32 = 0,
    /// The params of the frame before, if its pixels kept what they found.
    before: ?Params = null,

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

    /// The land has changed. A jump of the sun, and a fire more or less, `step` sees without being told.
    pub fn disturb(past: *Past) void {
        past.frames = 0;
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
            if (sun_step > sun_width or params.fire_count != before.fire_count) {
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
        past.frames +|= 1;
        past.before = params.*;
    }
};
