//! examples/cubyz/land_draws.zig - which faces of a chunk a pass over the land draws, and when its shadows are drawn.
//!
//! In thick woods more than a million faces lie around the player. Each of them costs the GPU six vertices, even one
//! that points away and covers no pixel, and a phone feels that most. But a chunk's faces lie in the arena one
//! direction after the other (`meshing.meshChunk`), so `WorldRenderer.renderWorld` leaves out whole directions: those
//! that point away from the eye and, in the shadow map, away from the light. The picture stays the same.
//!
//! The shadow map shows land that stands still, under a sun that creeps. It is drawn again only when the eye has gone
//! on, the tips of the shadows have, or the land has changed, and then not for some frames.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const _i32 = zm._i32;
const clamp = zm.clamp;
const distance = zm.distance;
const _f32 = zm._f32;
const cosRad = zm.cosRad;
const hypot = zm.hypot;
const normalize = zm.normalize;
const pi = zm.pi;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const backcountry = @import("backcountry.zig");
const items = @import("items.zig");
const meshing = @import("meshing.zig");
const voxel = @import("voxel.zig");
const world_sim = @import("world_sim.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;
const Random = std.Random;
const eql = std.mem.eql;
const pdq = std.sort.pdq;

/// Where the faces of each direction end among the faces of a chunk, in the order of `voxel.Neighbor.all`.
pub const DirectionEnds = [voxel.Neighbor.all.len]u32;

/// One yes or no for each direction, in the same order.
pub const Directions = [voxel.Neighbor.all.len]bool;

/// Faces that lie one after the other.
pub const Run = struct {
    first: u32,
    count: u32,
};

/// Between two runs lies a direction that is left out, so there are never more.
pub const most_runs: usize = 3;

/// A face this close to the plane of the eye is drawn: rounding may have put it on the other side.
const margin_m: f32 = 0.05;

/// The shadow map is drawn again when the eye has gone so far from where it was drawn around, ...
const shadow_step_m: f32 = 1.5;
/// ... the tips of the shadows have gone on so far for each meter of height of what casts them (a tree of ten meters:
/// 7 cm), ...
const shadow_tip_step: f32 = 0.007;
/// ... or the land has changed, but not sooner than so many frames after the last time.
const frames_between_shadows: u32 = 6;
/// The moon has taken the sun's place: this cannot wait.
const other_light_rad: f32 = 0.1;

/// The sun and the moon go down to the horizon, but their shadows would then have no end. So the light is held at this
/// height: the `z` of the vector that points at it (`renderer.computeTexelSnappedLightVp`).
pub const lowest_light_z: f32 = 0.16;

/// Finds where each direction ends. `faces` lie as the mesher left them.
pub fn directionEnds(faces: []const meshing.FaceData) DirectionEnds {
    var ends: DirectionEnds = @splat(0);
    for (faces) |face| {
        ends[(face.word0 >> 15) & 7] += 1;
    }
    for (ends[0 .. ends.len - 1], ends[1..]) |before, *end| {
        end.* += before;
    }
    return ends;
}

/// The directions that somebody at `eye` can see in the box from `low` to `high`, all in meters.
pub fn seenFrom(eye: Vec3, low: Vec3, high: Vec3) Directions {
    return .{
        eye[2] > low[2] - margin_m,
        eye[2] < high[2] + margin_m,
        eye[0] > low[0] - margin_m,
        eye[0] < high[0] + margin_m,
        eye[1] > low[1] - margin_m,
        eye[1] < high[1] + margin_m,
    };
}

/// The directions that a light shines on. `toward_light` points at it.
pub fn litFrom(toward_light: Vec3) Directions {
    return .{
        toward_light[2] > 0.0,
        toward_light[2] < 0.0,
        toward_light[0] > 0.0,
        toward_light[0] < 0.0,
        toward_light[1] > 0.0,
        toward_light[1] < 0.0,
    };
}

/// Puts the faces of the wanted directions into as few runs as they lie in, and returns how many runs those are.
pub fn runsOf(
    ends: DirectionEnds,
    is_wanted: Directions,
    out_runs: *[most_runs]Run,
) usize {
    var count: usize = 0;
    var first: u32 = 0;
    for (ends, is_wanted) |end, wanted| {
        if (wanted and end > first) {
            const goes_on: bool = count > 0 and out_runs[count - 1].first + out_runs[count - 1].count == first;
            if (goes_on) {
                out_runs[count - 1].count += end - first;
            } else {
                out_runs[count] = .{ .first = first, .count = end - first };
                count += 1;
            }
        }
        first = end;
    }
    return count;
}

/// One of `part_count` parts of a run, which together are the run. A part of a short one can be empty.
pub fn partOf(run: Run, part: u32, part_count: u32) Run {
    const first: u32 = run.count * part / part_count;
    const end: u32 = run.count * (part + 1) / part_count;
    return .{ .first = run.first + first, .count = end - first };
}

/// What a shadow map is drawn from.
pub const ShadowView = struct {
    /// In meters from `floating_origin`.
    eye: Vec3,
    toward_light: Vec3,
    floating_origin: [3]i32,
    /// Goes up with each change of the land that is drawn.
    land_change: u64,
};

/// How far the tip of a shadow goes, for each meter of height of what casts it, when the light turns. Both vectors
/// point at the light and have a length of 1.
///
/// The same turn moves the shadows of an evening much farther than those of noon: with the sun at 15 degrees 15 times
/// as far as when it stands overhead.
fn tipStep(old_light: Vec3, new_light: Vec3) f32 {
    const old_z: f32 = @max(old_light[2], lowest_light_z);
    const new_z: f32 = @max(new_light[2], lowest_light_z);
    return hypot(new_light[0] / new_z - old_light[0] / old_z, new_light[1] / new_z - old_light[1] / old_z);
}

/// Whether the shadow map has to be drawn again. `shown` is what it was drawn from, `frames_since` frames ago.
pub fn isShadowDue(shown: ?ShadowView, wished: ShadowView, frames_since: u32) bool {
    const old: ShadowView = shown orelse return true;
    // Meters from another origin: the whole map would lie in a wrong place.
    if (!eql(i32, &old.floating_origin, &wished.floating_origin)) {
        return true;
    }
    if (distance(old.toward_light, wished.toward_light) > other_light_rad) {
        return true;
    }
    if (frames_since < frames_between_shadows) {
        return false;
    }
    return tipStep(old.toward_light, wished.toward_light) > shadow_tip_step or
        distance(old.eye, wished.eye) > shadow_step_m or old.land_change != wished.land_change;
}

/// Number of azimuth wedges around 360 degrees for the 4x4 ground-cover horizon (`~1.4 deg` per wedge).
pub const horizon_sectors: usize = 256;
const horizon_sector_scale: f32 = _f32(horizon_sectors) / 4.0;
const horizon_sector_mask: usize = horizon_sectors - 1;

/// Vertical safety margin (meters) subtracted from every occluder roof and added to every candidate box top so
/// floating-point rounding never hides a visible rim.
const horizon_margin_m: f32 = 0.05;

/// Candidate chunks closer horizontally than this (meters) are never horizon-culled (matches the 2 m near-camera
/// guard in `renderer.zig`).
const horizon_near_guard_m: f32 = 2.0;

/// Occluder boxes closer horizontally than this (meters) do not raise the horizon (avoids grazing corners right
/// beside the eye).
const occluder_near_skip_m: f32 = 0.5;

/// Per-slot cover summary handed to `GroundHorizon.rebuild` when loaded chunks or `floating_origin` change.
pub const CoverChunk = struct {
    pos: voxel.ChunkPosition,
    solid_cover: [meshing.cover_cell_count]u8,

    fn lessColumnZ(_: void, a: CoverChunk, b: CoverChunk) bool {
        if (a.pos.voxel_size != b.pos.voxel_size) {
            return a.pos.voxel_size < b.pos.voxel_size;
        }
        if (a.pos.world_x != b.pos.world_x) {
            return a.pos.world_x < b.pos.world_x;
        }
        if (a.pos.world_y != b.pos.world_y) {
            return a.pos.world_y < b.pos.world_y;
        }
        return a.pos.world_z < b.pos.world_z;
    }
};

/// One loaded `(world_x, world_y, voxel_size)` column's unbroken solid ground top in each of its 4x4 horizontal
/// sub-cells (`8x8` voxels each), in meters from `floating_origin` and already shifted by `drawnLowerBy()`.
pub const GroundColumn = struct {
    low_x: f32,
    low_y: f32,
    cell_m: f32,
    max_top_m: f32,
    top_m: [meshing.cover_cell_count]f32,
};

/// One candidate chunk (opaque or transparent) tested against `GroundHorizon`.
pub const CandidateChunk = struct {
    slot_index: u32,
    low: Vec3,
    high: Vec3,
    /// Squared 3D distance from the eye to the box (for nearest-first opaque or farthest-first transparent sort).
    dist_sq: f32,
    /// Minimum horizontal distance from the eye to `[low_x..high_x] x [low_y..high_y]`.
    d_min: f32,
    /// Maximum horizontal distance from the eye to the 4 horizontal corners.
    d_max: f32,

    pub fn fromBox(slot_index: u32, eye: Vec3, low: Vec3, high: Vec3) CandidateChunk {
        const clamped_x: f32 = clamp(eye[0], low[0], high[0]) - eye[0];
        const clamped_y: f32 = clamp(eye[1], low[1], high[1]) - eye[1];
        const clamped_z: f32 = clamp(eye[2], low[2], high[2]) - eye[2];
        const far_x: f32 = @max(@abs(low[0] - eye[0]), @abs(high[0] - eye[0]));
        const far_y: f32 = @max(@abs(low[1] - eye[1]), @abs(high[1] - eye[1]));
        return .{
            .slot_index = slot_index,
            .low = low,
            .high = high,
            .dist_sq = clamped_x * clamped_x + clamped_y * clamped_y + clamped_z * clamped_z,
            .d_min = sqrt(clamped_x * clamped_x + clamped_y * clamped_y),
            .d_max = sqrt(far_x * far_x + far_y * far_y),
        };
    }

    /// Same bounds and sweep distances as `fromBox`, but orders `dist_sq` by box center (used for back-to-front
    /// transparent chunk sorting so adjacent water/glass layers keep their exact draw order).
    pub fn fromBoxCenter(
        slot_index: u32,
        eye: Vec3,
        low: Vec3,
        high: Vec3,
    ) CandidateChunk {
        var cand: CandidateChunk = .fromBox(slot_index, eye, low, high);
        const dx: f32 = (low[0] + high[0]) * 0.5 - eye[0];
        const dy: f32 = (low[1] + high[1]) * 0.5 - eye[1];
        const dz: f32 = (low[2] + high[2]) * 0.5 - eye[2];
        cand.dist_sq = dx * dx + dy * dy + dz * dz;
        return cand;
    }

    fn lessDMin(_: void, a: CandidateChunk, b: CandidateChunk) bool {
        return a.d_min < b.d_min;
    }

    pub fn lessDistSq(_: void, a: CandidateChunk, b: CandidateChunk) bool {
        return a.dist_sq < b.dist_sq;
    }

    pub fn greaterDistSq(_: void, a: CandidateChunk, b: CandidateChunk) bool {
        return a.dist_sq > b.dist_sq;
    }
};

const OccluderBox = struct {
    d_max: f32,
    occ_slope: f32,
    first_sector: u16,
    past_sector: u16,

    fn lessDMax(_: void, a: OccluderBox, b: OccluderBox) bool {
        return a.d_max < b.d_max;
    }
};

/// Largest representable `f32` strictly less than `4.0`, keeping `diamondAngle` in `[0, 4)` without `std.math`.
const max_diamond_angle: f32 = @bitCast(@as(u32, @bitCast(@as(f32, 4.0))) - 1);
/// Sentinel height / slope below every reachable terrain elevation or sightline slope (replaces `-inf`).
const no_cover_top_m: f32 = -1.0e30;
const no_horizon_slope: f32 = -1.0e30;

fn hasCover(top_m: f32) bool {
    return top_m > -1.0e20;
}

/// Strictly monotonic pseudo-angle in `[0, 4)` around `+X` (CCW), matching `atan2` ordering with zero trig calls.
fn diamondAngle(dx: f32, dy: f32) f32 {
    const denom: f32 = @abs(dx) + @abs(dy);
    if (denom == 0.0) {
        return 0.0;
    }
    const t: f32 = dy / denom;
    if (dx >= 0.0) {
        if (dy >= 0.0) {
            return t;
        }
        // Keep strictly `< 4.0` even for tiny negative `dy` where `4.0 + t` rounds to `4.0`.
        return @min(4.0 + t, max_diamond_angle);
    }
    return 2.0 - t;
}

/// Exact `[lo, hi]` diamond-angle span (in `[0, 6)`, with `hi - lo < 2.0`) of an axis-aligned 2D box that does not
/// contain `(eye_x, eye_y)`. Handles wrap-around across the `+X` seam (`0 / 4`).
fn boxAngularSpan(
    eye_x: f32,
    eye_y: f32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
) [2]f32 {
    const a0: f32 = diamondAngle(x0 - eye_x, y0 - eye_y);
    const a1: f32 = diamondAngle(x1 - eye_x, y0 - eye_y);
    const a2: f32 = diamondAngle(x1 - eye_x, y1 - eye_y);
    const a3: f32 = diamondAngle(x0 - eye_x, y1 - eye_y);
    const raw_lo: f32 = @min(@min(a0, a1), @min(a2, a3));
    const raw_hi: f32 = @max(@max(a0, a1), @max(a2, a3));
    if (raw_hi - raw_lo <= 2.0) {
        return .{ raw_lo, raw_hi };
    }
    const s0: f32 = if (a0 < 2.0) a0 + 4.0 else a0;
    const s1: f32 = if (a1 < 2.0) a1 + 4.0 else a1;
    const s2: f32 = if (a2 < 2.0) a2 + 4.0 else a2;
    const s3: f32 = if (a3 < 2.0) a3 + 4.0 else a3;
    return .{ @min(@min(s0, s1), @min(s2, s3)), @max(@max(s0, s1), @max(s2, s3)) };
}

fn columnIntersectsFrustum(planes: [6]Vec, col: GroundColumn, eye_z: f32) bool {
    const col_size_m: f32 = col.cell_m * _f32(meshing.cover_cells);
    const low_z: f32 = @min(eye_z, col.max_top_m) - 2000.0;
    const high_x: f32 = col.low_x + col_size_m;
    const high_y: f32 = col.low_y + col_size_m;
    for (planes) |plane| {
        const sx: f32 = if (plane[0] >= 0.0) high_x else col.low_x;
        const sy: f32 = if (plane[1] >= 0.0) high_y else col.low_y;
        const sz: f32 = if (plane[2] >= 0.0) col.max_top_m else low_z;
        if (plane[0] * sx + plane[1] * sy + plane[2] * sz + plane[3] < -0.5) {
            return false;
        }
    }
    return true;
}

/// CPU 4x4 sub-column ground-cover horizon culler.
///
/// Built from the actual meshed solid voxels of every loaded column (`rebuild`, called only when chunks load, edit,
/// or shift floating origin). Every frame, `prepareOccluders` + `cullSweep` runs a strict two-pointer sweep
/// (`occluder.d_max <= candidate.d_min`) across 256 azimuth sectors with zero temporal state (no flicker on fast
/// head turns) and zero heap churn once warmed up.
pub const GroundHorizon = struct {
    columns: ArrayList(GroundColumn) = .empty,
    scratch_chunks: ArrayList(CoverChunk) = .empty,
    occluders: ArrayList(OccluderBox) = .empty,

    pub fn deinit(self: *GroundHorizon, allocator: Allocator) void {
        self.columns.deinit(allocator);
        self.scratch_chunks.deinit(allocator);
        self.occluders.deinit(allocator);
    }

    /// Rebuilds the cached per-column 4x4 unbroken solid ground tops from all active visible (`!is_hidden`) chunks.
    /// Chunks in the same `(world_x, world_y, voxel_size)` column are walked from lowest Z upward: any sub-cell with
    /// an opening (`solid_cover < 32`) seals off that pillar so caves, overhangs, water, and player-mined tunnels
    /// below a hilltop never falsely occlude what lies behind them.
    pub fn rebuild(
        self: *GroundHorizon,
        allocator: Allocator,
        chunks: []const CoverChunk,
        floating_origin: [3]i32,
    ) Allocator.Error!void {
        self.columns.clearRetainingCapacity();
        self.scratch_chunks.clearRetainingCapacity();
        if (chunks.len == 0) {
            return;
        }
        try self.scratch_chunks.appendSlice(allocator, chunks);
        pdq(CoverChunk, self.scratch_chunks.items, {}, CoverChunk.lessColumnZ);

        const origin_x_blocks: i32 = floating_origin[0] * voxel.blocks_per_m;
        const origin_y_blocks: i32 = floating_origin[1] * voxel.blocks_per_m;
        const origin_z_blocks: i32 = floating_origin[2] * voxel.blocks_per_m;
        const sorted: []const CoverChunk = self.scratch_chunks.items;

        var run_start: usize = 0;
        while (run_start < sorted.len) {
            const first: voxel.ChunkPosition = sorted[run_start].pos;
            var run_end: usize = run_start + 1;
            while (run_end < sorted.len and
                sorted[run_end].pos.voxel_size == first.voxel_size and
                sorted[run_end].pos.world_x == first.world_x and
                sorted[run_end].pos.world_y == first.world_y) : (run_end += 1)
            {}

            const column_chunks: []const CoverChunk = sorted[run_start..run_end];
            var top_m: [meshing.cover_cell_count]f32 = @splat(no_cover_top_m);
            var max_top_m: f32 = no_cover_top_m;
            var has_any_cover: bool = false;

            for (0..meshing.cover_cell_count) |cell| {
                var sealed: bool = true;
                var top_blocks: ?i32 = null;
                for (column_chunks) |ch| {
                    if (!sealed) {
                        break;
                    }
                    const h: u8 = ch.solid_cover[cell];
                    if (h == 0) {
                        sealed = false;
                        break;
                    }
                    top_blocks = ch.pos.world_z - ch.pos.drawnLowerBy() + @as(i32, h) * ch.pos.voxel_size;
                    if (h < voxel.chunk_size) {
                        sealed = false;
                    }
                }
                if (top_blocks) |tb| {
                    const height_m: f32 = _f32(tb - origin_z_blocks) * voxel.block_m;
                    top_m[cell] = height_m;
                    max_top_m = @max(max_top_m, height_m);
                    has_any_cover = true;
                }
            }

            if (has_any_cover) {
                const cell_blocks: i32 = @as(i32, @divExact(voxel.chunk_size, meshing.cover_cells)) * first.voxel_size;
                try self.columns.append(allocator, .{
                    .low_x = _f32(first.world_x - origin_x_blocks) * voxel.block_m,
                    .low_y = _f32(first.world_y - origin_y_blocks) * voxel.block_m,
                    .cell_m = _f32(cell_blocks) * voxel.block_m,
                    .max_top_m = max_top_m,
                    .top_m = top_m,
                });
            }

            run_start = run_end;
        }
    }

    fn pushOccluderBox(
        self: *GroundHorizon,
        allocator: Allocator,
        eye: Vec3,
        max_cand_d_min: f32,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        top_m: f32,
    ) Allocator.Error!void {
        if (!hasCover(top_m)) {
            return;
        }
        const near_x: f32 = clamp(eye[0], x0, x1) - eye[0];
        const near_y: f32 = clamp(eye[1], y0, y1) - eye[1];
        const d_min_sq: f32 = near_x * near_x + near_y * near_y;
        if (d_min_sq <= occluder_near_skip_m * occluder_near_skip_m) {
            return;
        }
        const far_x: f32 = @max(@abs(x0 - eye[0]), @abs(x1 - eye[0]));
        const far_y: f32 = @max(@abs(y0 - eye[1]), @abs(y1 - eye[1]));
        const d_max_sq: f32 = far_x * far_x + far_y * far_y;
        if (d_max_sq > max_cand_d_min * max_cand_d_min) {
            return;
        }
        const span: [2]f32 = boxAngularSpan(eye[0], eye[1], x0, y0, x1, y1);
        const first: i32 = @ceil(span[0] * horizon_sector_scale);
        const past: i32 = @floor(span[1] * horizon_sector_scale);
        if (first >= past) {
            return;
        }
        const d_max: f32 = sqrt(d_max_sq);
        const dz: f32 = (top_m - horizon_margin_m) - eye[2];
        // Conservative elevation slope: when the ridge is above the eye, divide by `d_max` (lowest slope); when below
        // the eye, divide by `d_min` (steepest downward slope) so every ray inside the wedge hits the solid wall.
        const occ_slope: f32 = if (dz >= 0.0) dz / d_max else dz / sqrt(d_min_sq);
        try self.occluders.append(allocator, .{
            .d_max = d_max,
            .occ_slope = occ_slope,
            .first_sector = @intCast(first),
            .past_sector = @intCast(past),
        });
    }

    /// Collects and sorts (`d_max` ascending) all frustum-intersecting occluder boxes (1x1 whole columns plus 2x2
    /// quadrants and 4x4 sub-cells wherever the terrain rises above its parent box) closer than `max_cand_d_min`.
    pub fn prepareOccluders(
        self: *GroundHorizon,
        allocator: Allocator,
        frustum_planes: [6]Vec,
        eye: Vec3,
        max_cand_d_min: f32,
    ) Allocator.Error!void {
        self.occluders.clearRetainingCapacity();
        if (max_cand_d_min <= horizon_near_guard_m or self.columns.items.len == 0) {
            return;
        }
        const max_cand_d_min_sq: f32 = max_cand_d_min * max_cand_d_min;
        for (self.columns.items) |col| {
            const col_size_m: f32 = col.cell_m * _f32(meshing.cover_cells);
            const near_x: f32 = clamp(eye[0], col.low_x, col.low_x + col_size_m) - eye[0];
            const near_y: f32 = clamp(eye[1], col.low_y, col.low_y + col_size_m) - eye[1];
            if (near_x * near_x + near_y * near_y >= max_cand_d_min_sq) {
                continue;
            }
            if (!columnIntersectsFrustum(frustum_planes, col, eye[2])) {
                continue;
            }

            // Compute 2x2 quadrant mins/maxes and 1x1 column min so flat regions emit one box instead of 21.
            var quad_min: [4]f32 = undefined;
            var quad_max: [4]f32 = undefined;
            for (0..2) |qx| {
                for (0..2) |qy| {
                    const cx0: usize = qx * 2;
                    const cy0: usize = qy * 2;
                    const t00: f32 = col.top_m[cx0 * 4 + cy0];
                    const t01: f32 = col.top_m[cx0 * 4 + cy0 + 1];
                    const t10: f32 = col.top_m[(cx0 + 1) * 4 + cy0];
                    const t11: f32 = col.top_m[(cx0 + 1) * 4 + cy0 + 1];
                    quad_min[qx * 2 + qy] = @min(@min(t00, t01), @min(t10, t11));
                    quad_max[qx * 2 + qy] = @max(@max(t00, t01), @max(t10, t11));
                }
            }
            const col_top: f32 = @min(@min(quad_min[0], quad_min[1]), @min(quad_min[2], quad_min[3]));

            // 1. 1x1 whole column seals all internal quadrant seams and covers flat terrain in a single box.
            try self.pushOccluderBox(
                allocator,
                eye,
                max_cand_d_min,
                col.low_x,
                col.low_y,
                col.low_x + col_size_m,
                col.low_y + col_size_m,
                col_top,
            );
            const col_is_flat: bool = hasCover(col_top) and col.max_top_m <= col_top + 0.05;
            if (col_is_flat and col_size_m <= 25.0) {
                continue;
            }

            // 2. 2x2 quadrants + 4x4 sub-cells wherever a slope rises above its parent box.
            const quad_m: f32 = col.cell_m * 2.0;
            for (0..2) |qx| {
                const qx0: f32 = col.low_x + _f32(qx) * quad_m;
                const qx1: f32 = qx0 + quad_m;
                for (0..2) |qy| {
                    const qy0: f32 = col.low_y + _f32(qy) * quad_m;
                    const qy1: f32 = qy0 + quad_m;
                    const q_idx: usize = qx * 2 + qy;
                    const q_min: f32 = quad_min[q_idx];
                    const q_max: f32 = quad_max[q_idx];
                    if (!hasCover(q_max)) {
                        continue;
                    }
                    if (!hasCover(col_top) or q_min > col_top + 0.05 or col_size_m > 25.0) {
                        try self.pushOccluderBox(allocator, eye, max_cand_d_min, qx0, qy0, qx1, qy1, q_min);
                    }
                    const quad_is_flat: bool = hasCover(q_min) and q_max <= q_min + 0.05;
                    if (quad_is_flat and quad_m <= 25.0) {
                        continue;
                    }
                    const cx0: usize = qx * 2;
                    const cy0: usize = qy * 2;
                    for (0..2) |dx| {
                        const cx: usize = cx0 + dx;
                        const x0: f32 = col.low_x + _f32(cx) * col.cell_m;
                        const x1: f32 = x0 + col.cell_m;
                        for (0..2) |dy| {
                            const cy: usize = cy0 + dy;
                            const cell_top: f32 = col.top_m[cx * 4 + cy];
                            if (!hasCover(cell_top)) {
                                continue;
                            }
                            if (!hasCover(q_min) or cell_top > q_min + 0.05 or quad_m > 25.0) {
                                const y0: f32 = col.low_y + _f32(cy) * col.cell_m;
                                try self.pushOccluderBox(
                                    allocator,
                                    eye,
                                    max_cand_d_min,
                                    x0,
                                    y0,
                                    x1,
                                    y0 + col.cell_m,
                                    cell_top,
                                );
                            }
                        }
                    }
                }
            }
        }
        pdq(OccluderBox, self.occluders.items, {}, OccluderBox.lessDMax);
    }

    /// Sweeps `candidates` from near to far (`d_min` ascending) against `self.occluders` (`d_max <= candidate.d_min`),
    /// compacts the visible survivors into `candidates[0..kept]`, and returns `kept`.
    pub fn cullSweep(
        self: *const GroundHorizon,
        eye: Vec3,
        candidates: []CandidateChunk,
    ) usize {
        if (candidates.len == 0 or self.occluders.items.len == 0) {
            return candidates.len;
        }
        pdq(CandidateChunk, candidates, {}, CandidateChunk.lessDMin);

        var horizon: [horizon_sectors]f32 = @splat(no_horizon_slope);
        const occluders: []const OccluderBox = self.occluders.items;
        var next_occ: usize = 0;
        var kept: usize = 0;

        for (candidates) |cand| {
            while (next_occ < occluders.len and occluders[next_occ].d_max <= cand.d_min) : (next_occ += 1) {
                const occ: OccluderBox = occluders[next_occ];
                var s: usize = occ.first_sector;
                while (s < occ.past_sector) : (s += 1) {
                    const idx: usize = s & horizon_sector_mask;
                    if (occ.occ_slope > horizon[idx]) {
                        horizon[idx] = occ.occ_slope;
                    }
                }
            }

            if (cand.d_min <= horizon_near_guard_m or next_occ == 0) {
                candidates[kept] = cand;
                kept += 1;
                continue;
            }

            const span: [2]f32 = boxAngularSpan(eye[0], eye[1], cand.low[0], cand.low[1], cand.high[0], cand.high[1]);
            const first: usize = @floor(span[0] * horizon_sector_scale);
            const raw_past: usize = @ceil(span[1] * horizon_sector_scale);
            const past: usize = @max(raw_past, first + 1);

            const dz: f32 = (cand.high[2] + horizon_margin_m) - eye[2];
            const cand_slope: f32 = if (dz >= 0.0) dz / cand.d_min else dz / cand.d_max;

            var hidden: bool = true;
            var s: usize = first;
            while (s < past) : (s += 1) {
                if (cand_slope >= horizon[s & horizon_sector_mask]) {
                    hidden = false;
                    break;
                }
            }
            if (!hidden) {
                candidates[kept] = cand;
                kept += 1;
            }
        }
        return kept;
    }
};

test "what is left out points away, and everything else is drawn once" {
    var blocks: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer blocks.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = .init(testing_allocator, 7, &blocks, &item_reg);
    defer world.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(testing_allocator);
    defer vfs.deinit();
    var meshes: meshing.MeshStorage = try .init(testing_allocator);
    defer meshes.deinit();

    // Loose blocks high in the air: a chunk with faces in every direction.
    const pos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 640 };
    _ = try world.getOrGenerateChunk(&vfs, pos);
    var random: Random.DefaultPrng = .init(3);
    for (0..400) |_| {
        const at: [3]i32 = .{
            random.random().intRangeLessThan(i32, 0, 32),
            random.random().intRangeLessThan(i32, 0, 32),
            pos.world_z + random.random().intRangeLessThan(i32, 0, 32),
        };
        try world.setBlock(&vfs, at[0], at[1], at[2], .fromType(blocks.built_ins.stone));
    }
    const mesh: *const meshing.ChunkMeshEntry = (try meshes.rebuildChunk(&world, pos)).?;
    const faces: []const meshing.FaceData = mesh.opaque_faces.items;
    const ends: DirectionEnds = directionEnds(faces);
    try expectEqual(faces.len, ends[ends.len - 1]);

    const low: Vec3 = .{ 0.0, 0.0, 0.0 };
    const high: Vec3 = @splat(32.0 * voxel.block_m);
    const eyes = [_]Vec3{
        .{ -20.0, 3.0, 40.0 }, .{ 5.0, 5.0, 5.0 }, .{ 30.0, 30.0, 30.0 }, .{ 4.0, -9.0, -2.0 }, .{ 0.0, 60.0, 5.0 },
    };
    for (eyes) |eye| {
        var is_drawn: [400 * 6]bool = @splat(false);
        var runs: [most_runs]Run = undefined;
        for (runs[0..runsOf(ends, seenFrom(eye, low, high), &runs)]) |run| {
            for (is_drawn[run.first..][0..run.count]) |*drawn| {
                try expect(!drawn.*);
                drawn.* = true;
            }
        }
        var left_out: u32 = 0;
        for (faces, is_drawn[0..faces.len]) |face, drawn| {
            const direction: voxel.Neighbor = voxel.Neighbor.all[(face.word0 >> 15) & 7];
            const normal: [3]i32 = direction.delta();
            // Where the face's plane cuts its axis, and on which side of it the eye is.
            var before_m: f32 = 0.0;
            for (0..3) |axis| {
                const corner: u32 = (face.word0 >> @intCast(axis * 5)) & 31;
                const plane: i32 = _i32(corner) + @intFromBool(normal[axis] > 0);
                const eye_at: [3]f32 = eye;
                before_m += _f32(normal[axis]) * (eye_at[axis] - _f32(plane) * voxel.block_m);
            }
            // Nothing that shows its front is missing.
            try expect(drawn or before_m <= 0.0);
            left_out += @intFromBool(!drawn);
        }
        const is_inside: bool = eye[0] == 5.0;
        try expect(if (is_inside) left_out == 0 else left_out * 8 > faces.len);
    }
}

test "the shadow map waits while nothing has changed, and a new origin or another light cannot wait" {
    const shown: ShadowView = .{
        .eye = .{ 1.0, 2.0, 3.0 },
        .toward_light = .{ 0.0, 0.6, 0.8 },
        .floating_origin = .{ 32, 0, 0 },
        .land_change = 5,
    };
    try expect(isShadowDue(null, shown, 0));
    try expect(!isShadowDue(shown, shown, 1_000_000));
    var wished: ShadowView = shown;
    wished.land_change = 6;
    try expect(!isShadowDue(shown, wished, frames_between_shadows - 1));
    try expect(isShadowDue(shown, wished, frames_between_shadows));
    wished = shown;
    wished.eye[0] += 1.4;
    try expect(!isShadowDue(shown, wished, 1000));
    wished.eye[0] += 0.2;
    try expect(isShadowDue(shown, wished, 1000));
    wished = shown;
    // The light stands 53 degrees high and goes on by a third of a degree, then only by a tenth.
    wished.toward_light = .{ 0.0, sinRad(0.6435 + 0.0052), cosRad(0.6435 + 0.0052) };
    try expect(isShadowDue(shown, wished, 60) and !isShadowDue(shown, wished, 1));
    wished.toward_light = .{ 0.0, sinRad(0.6435 + 0.0017), cosRad(0.6435 + 0.0017) };
    try expect(!isShadowDue(shown, wished, 60));
    // At 15 degrees a tenth of a degree is much.
    var at_evening: ShadowView = shown;
    at_evening.toward_light = .{ 0.0, cosRad(0.2618), sinRad(0.2618) };
    wished = at_evening;
    wished.toward_light = .{ 0.0, cosRad(0.2618 - 0.0017), sinRad(0.2618 - 0.0017) };
    try expect(isShadowDue(at_evening, wished, 60) and !isShadowDue(at_evening, wished, 1));
    wished = shown;
    wished.toward_light = .{ 0.0, -0.6, 0.8 };
    try expect(isShadowDue(shown, wished, 0));
    wished = shown;
    wished.floating_origin[0] = 0;
    try expect(isShadowDue(shown, wished, 0));
}

/// Where the shadow of a treetop falls on flat ground, from the foot of the tree.
fn shadowOfTop(tree_m: f32, toward_light: Vec3) [2]f32 {
    const way_m: f32 = tree_m / @max(toward_light[2], lowest_light_z);
    return .{ -toward_light[0] * way_m, -toward_light[1] * way_m };
}

test "no shadow jumps between sunrise and sunset, and the map still rests by day" {
    const tree_m: f32 = 10.0;
    // The clock makes 20 ticks a second (`backcountry.evaluateBackcountryClock`), the screen 60 frames.
    const frames_a_tick: usize = 3;
    var shown: ?ShadowView = null;
    var frames_since: u32 = 0;
    var longest_jump_m: f32 = 0.0;
    var frames_by_day: usize = 0;
    var drawn_by_day: usize = 0;
    for (300 * frames_a_tick..17_600 * frames_a_tick) |frame| {
        const tick: usize = frame / frames_a_tick;
        const clock: backcountry.BackcountryClock = backcountry.evaluateBackcountryClock(tick);
        const wished: ShadowView = .{
            .eye = .{ 0.0, 0.0, 0.0 },
            .toward_light = normalize(backcountry.towardSun(clock.render_day_phase)),
            .floating_origin = .{ 0, 0, 0 },
            .land_change = 0,
        };
        // The hours between the dawn and the golden one.
        const is_day: bool = tick >= 1800 and tick < 15_600;
        frames_by_day += @intFromBool(is_day);
        frames_since += 1;
        if (!isShadowDue(shown, wished, frames_since)) {
            continue;
        }
        if (shown) |old| {
            const before: [2]f32 = shadowOfTop(tree_m, old.toward_light);
            const now: [2]f32 = shadowOfTop(tree_m, wished.toward_light);
            longest_jump_m = @max(longest_jump_m, hypot(now[0] - before[0], now[1] - before[1]));
        }
        shown = wished;
        frames_since = 0;
        drawn_by_day += @intFromBool(is_day);
    }
    try expect(longest_jump_m < 0.2);
    try expect(drawn_by_day * 40 < frames_by_day);
}

test "the parts of a run are the run, each face once" {
    for ([_]u32{ 1, 3, 4, 1000, 1003 }) |face_count| {
        const run: Run = .{ .first = 70, .count = face_count };
        try expectEqual(run, partOf(run, 0, 1));
        var next: u32 = run.first;
        for (0..4) |part| {
            const piece: Run = partOf(run, @intCast(part), 4);
            try expectEqual(next, piece.first);
            try expect(piece.count <= face_count / 4 + 1);
            next += piece.count;
        }
        try expectEqual(run.first + face_count, next);
    }
}

test "diamondAngle is strictly monotonic around 360 degrees and boxAngularSpan wraps cleanly across +X" {
    var prev: f32 = -1.0;
    const steps: usize = 720;
    for (0..steps) |i| {
        const theta: f32 = _f32(i) * (2.0 * pi / _f32(steps));
        const ang: f32 = diamondAngle(cosRad(theta), sinRad(theta));
        try expect(ang >= 0.0 and ang < 4.0);
        try expect(ang > prev);
        prev = ang;
    }
    // Box straddling the +X seam directly in front of the eye: angular span must wrap tightly across 4.0.
    const span: [2]f32 = boxAngularSpan(0.0, 0.0, 20.0, -5.0, 30.0, 5.0);
    try expect(span[0] > 3.5 and span[0] < 4.0);
    try expect(span[1] > 4.0 and span[1] < 4.5);
    try expect(span[1] - span[0] < 1.0);
}

test "GroundHorizon culls chunks behind a ridge, keeps taller peaks, and respects caves beneath a hilltop" {
    var horizon: GroundHorizon = .{};
    defer horizon.deinit(testing_allocator);

    // Build a wide solid wall along x = 32..64 blocks (~10.7..21.3 m), y = -96..96 blocks (~-32..32 m), rising to
    // z = 64 blocks (21.33 m). In column y = 0..32, punch a cave opening in layer 0 (`solid_cover = 6 < 32`) while
    // layer 1 above it is solid (`solid_cover = 32`): that column's pillar must stop at z = 6 blocks (2.0 m)!
    var cover_chunks: ArrayList(CoverChunk) = .empty;
    defer cover_chunks.deinit(testing_allocator);
    const full: [meshing.cover_cell_count]u8 = @splat(voxel.chunk_size);
    const cave_layer: [meshing.cover_cell_count]u8 = @splat(6);

    var y_col: i32 = -3;
    while (y_col < 3) : (y_col += 1) {
        const has_cave: bool = y_col == 0;
        try cover_chunks.append(testing_allocator, .{
            .pos = .{ .world_x = 32, .world_y = y_col * 32, .world_z = 0, .voxel_size = 1 },
            .solid_cover = if (has_cave) cave_layer else full,
        });
        try cover_chunks.append(testing_allocator, .{
            .pos = .{ .world_x = 32, .world_y = y_col * 32, .world_z = 32, .voxel_size = 1 },
            .solid_cover = full,
        });
    }
    try horizon.rebuild(testing_allocator, cover_chunks.items, .{ 0, 0, 0 });

    // Wide permissive frustum planes that include everything in +X.
    const all_in_planes = [6]Vec{
        .{ 0.0, 0.0, 0.0, 1.0 }, .{ 0.0, 0.0, 0.0, 1.0 }, .{ 0.0, 0.0, 0.0, 1.0 },
        .{ 0.0, 0.0, 0.0, 1.0 }, .{ 0.0, 0.0, 0.0, 1.0 }, .{ 0.0, 0.0, 0.0, 1.0 },
    };
    const eye: Vec3 = .{ 0.0, 0.0, 5.0 };
    try horizon.prepareOccluders(testing_allocator, all_in_planes, eye, 200.0);

    var candidates = [_]CandidateChunk{
        // Slot 0: hidden behind the solid wall (y in [-20..-12], x in [50..60], top z = 12 m < ridge 21.3 m).
        CandidateChunk.fromBox(0, eye, .{ 50.0, -20.0, 0.0 }, .{ 60.0, -12.0, 12.0 }),
        // Slot 1: tall mountain peak behind the same wall, rising to z = 80 m -> must stay visible.
        CandidateChunk.fromBox(1, eye, .{ 50.0, -20.0, 0.0 }, .{ 60.0, -12.0, 80.0 }),
        // Slot 2: chunk behind the cave column (y in [2..8], x in [50..60], top z = 12 m) -> visible through cave!
        CandidateChunk.fromBox(2, eye, .{ 50.0, 2.0, 0.0 }, .{ 60.0, 8.0, 12.0 }),
        // Slot 3: chunk right next to the eye (within 2 m near guard) -> must stay visible.
        CandidateChunk.fromBox(3, eye, .{ 0.5, -2.0, 0.0 }, .{ 4.0, 2.0, 3.0 }),
        // Slot 4: chunk standing in front of the wall (d_min = 5 m < wall d_max) -> must stay visible.
        CandidateChunk.fromBox(4, eye, .{ 5.0, -18.0, 0.0 }, .{ 9.0, -12.0, 4.0 }),
    };

    const kept: usize = horizon.cullSweep(eye, &candidates);
    var seen: [5]bool = @splat(false);
    for (candidates[0..kept]) |c| {
        seen[c.slot_index] = true;
    }
    try expect(!seen[0]);
    try expect(seen[1]);
    try expect(seen[2]);
    try expect(seen[3]);
    try expect(seen[4]);
}

test "GroundHorizon handles downhill views where the occluding ridge lies below the eye" {
    var horizon: GroundHorizon = .{};
    defer horizon.deinit(testing_allocator);

    // Wide plateau below the eye at z = 32 blocks (10.67 m), x = 32..64 blocks (~10.7..21.3 m), y = -96..96 blocks.
    var cover_chunks: ArrayList(CoverChunk) = .empty;
    defer cover_chunks.deinit(testing_allocator);
    const full: [meshing.cover_cell_count]u8 = @splat(voxel.chunk_size);
    var y_col: i32 = -3;
    while (y_col < 3) : (y_col += 1) {
        try cover_chunks.append(testing_allocator, .{
            .pos = .{ .world_x = 32, .world_y = y_col * 32, .world_z = 0, .voxel_size = 1 },
            .solid_cover = full,
        });
    }
    try horizon.rebuild(testing_allocator, cover_chunks.items, .{ 0, 0, 0 });

    const all_in_planes = [6]Vec{
        .{ 0.0, 0.0, 0.0, 1.0 }, .{ 0.0, 0.0, 0.0, 1.0 }, .{ 0.0, 0.0, 0.0, 1.0 },
        .{ 0.0, 0.0, 0.0, 1.0 }, .{ 0.0, 0.0, 0.0, 1.0 }, .{ 0.0, 0.0, 0.0, 1.0 },
    };
    // Eye stands on a cliff at z = 30 m looking down over the 10.67 m terrace.
    const eye: Vec3 = .{ 0.0, 0.0, 30.0 };
    try horizon.prepareOccluders(testing_allocator, all_in_planes, eye, 200.0);

    var candidates = [_]CandidateChunk{
        // Deep gorge directly behind the terrace (x = 25..30 m, top z = -20 m): slope <= -50/30 = -1.67 vs ridge
        // slope ~ -19.4/10.7 = -1.81? Put gorge even lower (z = -60 m -> slope -90/30 = -3.0 < -1.81): hidden!
        CandidateChunk.fromBox(0, eye, .{ 25.0, -4.0, -70.0 }, .{ 30.0, 4.0, -60.0 }),
        // Far valley floor at x = 80..90 m, z = 0..5 m: slope = -25/90 = -0.28 > ridge slope -> visible!
        CandidateChunk.fromBox(1, eye, .{ 80.0, -4.0, 0.0 }, .{ 90.0, 4.0, 5.0 }),
    };

    const kept: usize = horizon.cullSweep(eye, &candidates);
    var seen: [2]bool = @splat(false);
    for (candidates[0..kept]) |c| {
        seen[c.slot_index] = true;
    }
    try expect(!seen[0]);
    try expect(seen[1]);
}
