//! The light in the forest on the host's side: the pipe of its kernels (`gpu/forest_light_kernels.zig`), what it is
//! sent of the land (`forest_light_land.zig`), and what it keeps from frame to frame (`forest_light_past.zig`).

const std = @import("std");
const Allocator = std.mem.Allocator;

const z = @import("zimr");
pub const kernels = @import("forest_light_kernels");
const fires_file = @import("forest_light_fires.zig");
const land_file = @import("forest_light_land.zig");
const past_file = @import("forest_light_past.zig");

pub const voxel_ray = kernels.voxel_ray;
pub const light_points = kernels.light_points;
/// The copy of the land, for a program whose tests have that part alone.
pub const land_copy = land_file;
pub const Fire = fires_file.Fire;
pub const flamesAt = fires_file.flamesAt;
pub const Land = land_file.Land;
pub const LandSize = land_file.Size;
pub const Past = past_file.Past;
pub const Params = kernels.Params;

pub const Pipe = z.Compute(kernels);

/// The kernels of the light that bounces (`lightPoints`): all that a program needs which draws its own picture.
pub const point_kernels = [_][:0]const u8{ "listPoints", "updatePoints" };

fn kernelSpecs(comptime names: []const [:0]const u8) [names.len]Pipe.KernelWgsl {
    var specs: [names.len]Pipe.KernelWgsl = undefined;
    inline for (names, &specs) |name, *spec| {
        spec.* = .{ .name = name, .wgsl = @embedFile(name ++ "_wgsl") };
    }
    return specs;
}

/// The pipe for a land of a size, some levels of points (`forest_light_points.zig`) and a picture of `pixels` pixels:
/// none for a program that draws its own (`lightPoints`). `names` are the kernels that the program runs, all of
/// `kernels.kernels` or `point_kernels`; its entry in `build.zig` lists the same ones. Each compiles when it is first
/// needed.
pub fn initPipe(
    comptime names: []const [:0]const u8,
    gpa: Allocator,
    device: z.wgpu.DeviceHandle,
    queue: z.wgpu.QueueHandle,
    land: LandSize,
    level_count: u32,
    pixels: u32,
) !Pipe {
    const lengths: kernels.Lengths = .of(land.words(), land.most_records, level_count, pixels);
    return .initGpuSized(gpa, device, queue, &kernelSpecs(names), .{
        .land = lengths.land,
        .looks = lengths.looks,
        .points = lengths.points,
        .work = lengths.work,
        .around = lengths.around,
        .hits = lengths.hits,
        .light = lengths.light,
        .display = lengths.display,
    });
}

/// Sends the GPU what it lacks of the land. Once a frame, before the kernels run.
pub fn sendLand(pipe: *Pipe, land: *Land) void {
    land.joinWrites();
    for (land.writes.items) |write| {
        pipe.uploadAt(.land, write.first, land.words[write.first..][0..write.count]);
    }
    land.writes.clearRetainingCapacity();
}

/// Sends the fires of a frame, at most `kernels.most_fires`, and tells `past` of them. `Params.fire_count` says how
/// many there are. Before `Past.step`.
pub fn sendFires(pipe: *Pipe, past: *Past, fires: []const Fire) void {
    past.seeFires(fires);
    var words: [kernels.most_fires * kernels.fire_words]f32 = @splat(0.0);
    for (fires, 0..) |fire, index| {
        words[index * kernels.fire_words ..][0..kernels.fire_words].* = .{
            fire.place[0],  fire.place[1],  fire.place[2],  fire.size,
            fire.light[0],  fire.light[1],  fire.light[2],  0.0,
            fire.flames[0], fire.flames[1], fire.flames[2], 0.0,
        };
    }
    pipe.uploadAt(.around, 0, words[0 .. fires.len * kernels.fire_words]);
}

/// THE LIGHT THAT BOUNCES, for a program that draws its own picture and reads the points in its shaders
/// (`light_points.Points`): their turn of a frame. After `Past.step`, which has written into `pipe.params`.
pub fn lightPoints(pipe: *Pipe, past: *const Past) void {
    var change_words: [kernels.most_changes * kernels.change_words]f32 = undefined;
    const changes: []const f32 = past.changeWords(&change_words);
    if (changes.len > 0) {
        pipe.uploadAt(.around, kernels.around_changes, changes);
    }
    pipe.uploadAt(.work, kernels.work_list_count, &.{ 0, 0 });
    pipe.uploadAt(.work, kernels.work_wanting + (pipe.params.frame & 1), &.{0});
    const all: u32 = pipe.params.level_count * light_points.points_per_level;
    pipe.run("listPoints", @divCeil(all, pipe.params.frames_a_round));
    pipe.run("updatePoints", kernels.most_points_a_frame);
}

/// ALL THE LIGHT OF A FRAME, on what `Buffers.hits` says each pixel shows. `pipe.params` says where the eye is.
pub fn lightFrame(pipe: *Pipe, past: *const Past) void {
    lightPoints(pipe, past);
    const pixels: u32 = pipe.params.width * pipe.params.height;
    if (pipe.params.straight_light == kernels.straight_by_rays) {
        pipe.run("recallShares", pixels);
        pipe.run("castStraight", pixels);
    }
    pipe.run("lightPixels", pixels);
}
