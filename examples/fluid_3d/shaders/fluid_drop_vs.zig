//! fluid_drop_vs - back-to-front 3D fluid droplet billboard vertex shader. Reads particle state directly from the
//! compute pipeline's buffers (zero CPU transfer), performs vertex-rate exact occlusion against the 3D voxel canyon
//! SDF and GPU wooden raft, and feeds smoothed fluid surface normals + Beer-Lambert color to `fluid_drop_fs`.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp01 = zm.clamp01;
const dot3 = zm.dot3;
const length3 = zm.length3;
const smoothStep = zm.smoothStep;
const splat = zm.splat;
const shader_io = @import("fluid_drop_vs_io.zig");
const shader_externs = @import("fluid_drop_vs_externs");
const math = @import("fluid_shader_math.zig");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

fn mixVec(a: Vec, b: Vec, t: f32) Vec {
    return a * splat(1.0 - t) + b * splat(t);
}

fn toView(io_in: Io, v: Vec) Vec {
    return .{ dot3(v, io_in.u.right), dot3(v, io_in.u.up), dot3(v, io_in.u.toward_eye), 0 };
}

/// Vertex-rate 12-step exact EDT occlusion test against the 3D voxel canyon along the camera ray to `world_pos`.
fn occludedByVoxels(io_in: Io, world_pos: Vec) bool {
    const ray_origin: Vec = math.only3(io_in.u.eye);
    const to_p: Vec = world_pos - ray_origin;
    const dist_p: f32 = length3(to_p);
    if (dist_p < 0.5) {
        return false;
    }
    const ray_dir: Vec = to_p * splat(1.0 / dist_p);
    const box_min: Vec = math.only3(io_in.u.origin);
    const box_max: Vec = box_min + math.only3(io_in.u.box);
    const hit: Vec2 = math.rayBox(ray_origin, ray_dir, box_min, box_max);
    if (hit[0] > hit[1] or hit[1] <= 0.0) {
        return false;
    }
    const vox: f32 = io_in.u.voxel_size;
    var t: f32 = @max(hit[0], 0.0) + 0.05;
    const t_limit: f32 = @min(hit[1], dist_p - vox * 0.65);
    var step_i: u32 = 0;
    while (step_i < 14 and t < t_limit) : (step_i += 1) {
        const p: Vec = ray_origin + ray_dir * splat(t);
        const d: f32 = math.readVoxelWorld(io_in, p, box_min, vox);
        if (d < -vox * 0.25) {
            return true;
        }
        t += @max(d, vox * 0.55);
    }
    return false;
}

/// Vertex-rate ray-OBB occlusion behind the live GPU wooden raft.
fn occludedByRaft(
    io_in: Io,
    world_pos: Vec,
    raft_pos: Vec,
    raft_quat: Vec,
) bool {
    const ray_origin: Vec = math.only3(io_in.u.eye);
    const to_p: Vec = world_pos - ray_origin;
    const dist_p: f32 = length3(to_p);
    if (dist_p < 0.5) {
        return false;
    }
    const ray_dir: Vec = to_p * splat(1.0 / dist_p);
    return math.rayHitsRaftBefore(ray_origin, ray_dir, dist_p - 0.14, raft_pos, raft_quat);
}

pub fn shaderMain(io_in: Io) Out {
    const vertex: u32 = io_in.vertex_index();
    const corner: Vec2 = .{
        if (vertex == 1 or vertex == 4 or vertex == 5) 1.0 else -1.0,
        if (vertex == 2 or vertex == 3 or vertex == 5) 1.0 else -1.0,
    };

    const slot: u32 = io_in.places(io_in.u.first_drawn + io_in.instance_index());
    const pos_foam: Vec = io_in.bodies(slot);
    const vel_spd: Vec = io_in.velocity(slot);
    const surf_norm: Vec = io_in.ahead(slot);
    const dens: Vec = io_in.density(slot);
    const raft_pos: Vec = math.only3(io_in.bodies(math.raft_slot));
    const raft_quat: Vec = io_in.bodies(math.raft_slot + 2);

    const world_pos: Vec = math.only3(pos_foam);
    const way: Vec = world_pos - math.only3(io_in.u.target);
    const place: Vec = toView(io_in, way);
    const ahead: f32 = io_in.u.distance - place[2];

    var presence: f32 = smoothStep(0.35, 1.35, ahead);
    if (presence > 0.0 and io_in.u.has_voxels != 0 and occludedByVoxels(io_in, world_pos)) {
        presence = 0.0;
    }
    if (presence > 0.0 and io_in.u.has_raft != 0 and occludedByRaft(io_in, world_pos, raft_pos, raft_quat)) {
        presence = 0.0;
    }

    // Beer-Lambert optical depth & whitewater foam coloring.
    const bulk: f32 = clamp01(dens[0] / @max(io_in.u.rest_density, 0.5));
    const exposure: f32 = clamp01(dens[3]);
    const speed: f32 = vel_spd[3];
    const spray_foam: f32 = smoothStep(0.32, 0.78, speed) * exposure * 0.58;
    const foam: f32 = clamp01(pos_foam[3] * 0.75 + spray_foam);

    // Shallow crests & spray show bright turquoise; crowded interior absorbs into deep oceanic cobalt.
    const shallow_t: f32 = clamp01(exposure * 0.68 + (1.0 - bulk) * 0.36);
    var color: Vec = mixVec(io_in.u.deep_color, io_in.u.shallow_color, shallow_t);
    color = mixVec(color, io_in.u.foam_color, foam * 0.85);
    // Subtle nearness cue so foreground waves separate cleanly from background volume.
    const box_diag: f32 = @max(length3(io_in.u.box), 1.0);
    const nearness: f32 = clamp01(0.5 + place[2] / box_diag);
    const depth_lift: f32 = 0.80 + 0.24 * nearness;
    color = color * splat(depth_lift);

    // Bulk water droplets are slightly plumper so coarse 8k-16k sims merge into one body; airborne spray is crisp.
    const radius_scale: f32 = 0.72 + 0.34 * bulk;
    const radius: f32 = io_in.u.radius * radius_scale;
    const min_px_radius: f32 = ahead * io_in.u.pixel * 0.85;
    const drawn_radius: f32 = if (presence > 0.0) @max(radius, min_px_radius) else 0.0;
    const share: f32 = if (drawn_radius > 1e-6) radius / drawn_radius else 0.0;
    const strength: f32 = presence * share * share;

    // Gentle screen-space velocity stretch on fast spray & rapids splash.
    const vel_view: Vec = toView(io_in, vel_spd);
    const seen_speed: f32 = @sqrt(vel_view[0] * vel_view[0] + vel_view[1] * vel_view[1]);
    const heading: Vec2 = if (seen_speed > 1e-4)
        .{ vel_view[0] / seen_speed, vel_view[1] / seen_speed }
    else
        .{ 1.0, 0.0 };
    const stretch: f32 = clamp01(smoothStep(0.18, 0.70, seen_speed) * (0.35 + 0.65 * exposure)) * 0.85;
    const along: f32 = if (corner[0] < 0.0) -1.0 - stretch else 1.0 + stretch * 0.25;
    const right_pos: f32 = place[0] + (along * heading[0] - corner[1] * heading[1]) * drawn_radius;
    const up_pos: f32 = place[1] + (along * heading[1] + corner[1] * heading[0]) * drawn_radius;

    // Transform GPU-smoothed outward surface normal to view space.
    const outward_view: Vec = toView(io_in, surf_norm);

    var out: Out = undefined;
    out.position = .{ right_pos * io_in.u.zoom[0], up_pos * io_in.u.zoom[1], 0.0, @max(ahead, 0.01) };
    out.color = .{ color[0], color[1], color[2], foam };
    out.corner = .{ along, corner[1] };
    out.heading = heading;
    out.pixels = if (ahead > 1e-4) 2.0 * drawn_radius / (ahead * io_in.u.pixel) else 0.0;
    out.alpha = clamp01(io_in.u.opacity * (0.85 + 0.35 * exposure + 0.40 * foam)) * strength;
    out.glow = io_in.u.luminous * (0.65 + 0.75 * speed + 0.45 * exposure) * strength;
    out.stretch = stretch;
    out.outward = .{ outward_view[0], outward_view[1], outward_view[2], surf_norm[3] };
    out.sun = .{ io_in.u.sun_view[0], io_in.u.sun_view[1], io_in.u.sun_view[2], io_in.u.specular };
    out.sky_tint = .{ io_in.u.sky_color[0], io_in.u.sky_color[1], io_in.u.sky_color[2], io_in.u.metallic };
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
