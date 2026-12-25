//! The fires of the light in the forest, on the host's side: what one is, how its flames burn, and which of them have
//! changed since the light was last told (`FireWatch`).

const zm = @import("zm");
const _f32 = zm._f32;
const distance = zm.distance;
const max = zm.max;
const sinTurns = zm.sinTurns;
const Vec = zm.Vec;
const kernels = @import("forest_light_kernels");

/// A fire: where the middle of its three flames is, how far they reach from it, its light a cube away in the mean, and
/// how bright each flame burns just now beside its mean (`flamesAt`).
pub const Fire = struct {
    place: Vec,
    size: f32,
    light: Vec,
    flames: [kernels.flames_a_fire]f32 = @splat(1.0),

    /// Red, green and blue together.
    fn strength(fire: Fire) f32 {
        return fire.light[0] + fire.light[1] + fire.light[2];
    }
};

/// HOW BRIGHT A FIRE'S FLAMES BURN after some seconds, beside their mean: each has its own slow breath and quick licks,
/// and between them the light moves around the hearth. `seed`, from 0 to 1, tells one fire from another.
pub fn flamesAt(seconds: f32, seed: f32) [kernels.flames_a_fire]f32 {
    var flames: [kernels.flames_a_fire]f32 = undefined;
    for (&flames, 0..) |*flame, number| {
        const start: f32 = seed + 0.37 * _f32(number);
        const breath: f32 = 0.26 * sinTurns(seconds * 0.53 + start) + 0.20 * sinTurns(seconds * 1.27 + 2.3 * start);
        const licks: f32 = 0.13 * sinTurns(seconds * 3.1 + 3.9 * start) + 0.07 * sinTurns(seconds * 6.7 + 5.7 * start);
        flame.* = 1.0 + breath + licks;
    }
    return flames;
}

/// A place whose light a fire has changed, and by how much, red, green and blue together, a cube away.
pub const FireChange = struct {
    place: Vec,
    light: f32,
};

/// WHICH FIRES ARE NEW, WHICH ARE OUT, AND WHICH HAVE MOVED or burn otherwise since the light was last told of them.
pub const FireWatch = struct {
    known: [kernels.most_fires]Fire = undefined,
    known_count: u32 = 0,

    /// A fire is the same one if it burns no farther than this from where it did, in cubes: nobody carries a torch so
    /// far in one frame.
    const same_fire: f32 = 3.0;
    /// So far, in cubes, it may move until the light is told again.
    const farthest_untold: f32 = 0.75;
    /// So much of its light may come or go, as a share, until the light is told again.
    const most_untold: f32 = 0.25;

    /// Looks at the fires of a frame, at most `kernels.most_fires`, and returns what has changed: at most two changes
    /// for each fire, there and here.
    pub fn look(
        watch: *FireWatch,
        fires: []const Fire,
        out_changes: *[2 * kernels.most_fires]FireChange,
    ) []const FireChange {
        var change_count: usize = 0;
        var is_met: [kernels.most_fires]bool = @splat(false);
        var next: [kernels.most_fires]Fire = undefined;
        for (fires, next[0..fires.len]) |fire, *out_known| {
            out_known.* = fire;
            const before: usize = watch.nearest(fire, &is_met) orelse {
                out_changes[change_count] = .{ .place = fire.place, .light = fire.strength() };
                change_count += 1;
                continue;
            };
            is_met[before] = true;
            const old: Fire = watch.known[before];
            const has_moved: bool = distance(old.place, fire.place) > farthest_untold;
            const difference: f32 = @abs(fire.strength() - old.strength());
            if (has_moved) {
                out_changes[change_count] = .{ .place = fire.place, .light = fire.strength() };
                change_count += 1;
            } else if (difference > most_untold * max(fire.strength(), old.strength())) {
                out_changes[change_count] = .{ .place = fire.place, .light = difference };
                change_count += 1;
            } else {
                // What was told is what counts: many small steps are a large one.
                out_known.* = old;
            }
        }
        for (watch.known[0..watch.known_count], is_met[0..watch.known_count]) |old, was_met| {
            if (!was_met) {
                out_changes[change_count] = .{ .place = old.place, .light = old.strength() };
                change_count += 1;
            }
        }
        watch.known = next;
        watch.known_count = @intCast(fires.len);
        return out_changes[0..change_count];
    }

    /// The fire that was known nearest to one of this frame's, if it can be the same one.
    fn nearest(
        watch: *const FireWatch,
        fire: Fire,
        is_met: *const [kernels.most_fires]bool,
    ) ?usize {
        var found: ?usize = null;
        var least: f32 = same_fire;
        for (watch.known[0..watch.known_count], 0..) |old, number| {
            const off: f32 = distance(old.place, fire.place);
            if (!is_met[number] and off < least) {
                found = number;
                least = off;
            }
        }
        return found;
    }
};
