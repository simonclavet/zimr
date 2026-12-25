//! The light in the forest on the host's side: the pipe of its kernels (`gpu/forest_light_kernels.zig`), what it is
//! sent of the land (`forest_light_land.zig`), and what it keeps from frame to frame (`forest_light_past.zig`).

const std = @import("std");
const Allocator = std.mem.Allocator;

const z = @import("zimr");
const zm = @import("zm");
const Vec = zm.Vec;
const _f32 = zm._f32;
const sinTurns = zm.sinTurns;
pub const kernels = @import("forest_light_kernels");
const land_file = @import("forest_light_land.zig");
const past_file = @import("forest_light_past.zig");

pub const voxel_ray = kernels.voxel_ray;
pub const light_points = kernels.light_points;
pub const Land = land_file.Land;
pub const LandSize = land_file.Size;
pub const Past = past_file.Past;
pub const Params = kernels.Params;

pub const Pipe = z.Compute(kernels);

const kernel_specs: [kernels.kernels.len]Pipe.KernelWgsl = blk: {
    var specs: [kernels.kernels.len]Pipe.KernelWgsl = undefined;
    for (kernels.kernels, 0..) |name, index| {
        specs[index] = .{ .name = name, .wgsl = @embedFile(name ++ "_wgsl") };
    }
    break :blk specs;
};

/// A fire: where the middle of its three flames is, how far they reach from it, its light a cube away in the mean, and
/// how bright each flame burns just now beside its mean (`flamesAt`).
pub const Fire = struct {
    place: Vec,
    size: f32,
    light: Vec,
    flames: [kernels.flames_a_fire]f32 = @splat(1.0),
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

/// The pipe for a land of a size, some levels of points (`forest_light_points.zig`) and a picture of `pixels` pixels.
/// Each kernel compiles when it is first needed.
pub fn initPipe(
    gpa: Allocator,
    device: z.wgpu.DeviceHandle,
    queue: z.wgpu.QueueHandle,
    land: LandSize,
    level_count: u32,
    pixels: u32,
) !Pipe {
    const lengths: kernels.Lengths = .of(land.words(), land.most_records, level_count, pixels);
    return .initGpuSized(gpa, device, queue, &kernel_specs, .{
        .land = lengths.land,
        .looks = lengths.looks,
        .points = lengths.points,
        .work = lengths.work,
        .fires = lengths.fires,
        .hits = lengths.hits,
        .light = lengths.light,
        .display = lengths.display,
    });
}

/// Sends the GPU what it lacks of the land. Once a frame, before the kernels run.
pub fn sendLand(pipe: *Pipe, land: *Land) void {
    for (land.writes.items) |write| {
        pipe.uploadAt(.land, write.first, land.words[write.first..][0..write.count]);
    }
    land.writes.clearRetainingCapacity();
}

/// Sends the fires, at most `kernels.most_fires`; `Params.fire_count` says how many there are.
pub fn sendFires(pipe: *Pipe, fires: []const Fire) void {
    var words: [kernels.most_fires * kernels.fire_words]f32 = @splat(0.0);
    for (fires, 0..) |fire, index| {
        words[index * kernels.fire_words ..][0..kernels.fire_words].* = .{
            fire.place[0],  fire.place[1],  fire.place[2],  fire.size,
            fire.light[0],  fire.light[1],  fire.light[2],  0.0,
            fire.flames[0], fire.flames[1], fire.flames[2], 0.0,
        };
    }
    pipe.uploadAt(.fires, 0, words[0 .. fires.len * kernels.fire_words]);
}

/// ALL THE LIGHT OF A FRAME, on what `Buffers.hits` says each pixel shows. `pipe.params` says where the eye is.
pub fn lightFrame(pipe: *Pipe) void {
    pipe.uploadAt(.work, kernels.work_list_count, &.{ 0, 0 });
    const all: u32 = pipe.params.level_count * light_points.points_per_level;
    pipe.run("listPoints", @divCeil(all, pipe.params.frames_a_round));
    pipe.run("updatePoints", kernels.most_points_a_frame);
    const pixels: u32 = pipe.params.width * pipe.params.height;
    if (pipe.params.straight_light == kernels.straight_by_rays) {
        pipe.run("recallShares", pixels);
        pipe.run("castStraight", pixels);
    }
    pipe.run("lightPixels", pixels);
}
