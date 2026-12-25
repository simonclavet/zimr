//! examples/cubyz/bounced_light.zig - THE LIGHT THAT BOUNCES: what the sun, the moon, the sky and the fires shine on
//! shines back, and so there is light under the crowns and around the corner of a rock.
//!
//! How much light comes to a place from each side is known at points in the air around the player. Rays keep it up, a
//! few thousand points in every frame, in kernels of zimr's own (`src/gpu/forest_light_kernels.zig`). A frame of it
//! (`BouncedLight.step`):
//!
//!     the copy of the land that the rays go through follows what is drawn       `bounced_light_land.zig`
//!     what shines is put in the light's numbers                                 `bounced_light_sources.zig`
//!     the light is told what has changed: a tree that was felled, a new fire    `src/forest_light_past.zig`
//!     the points whose turn it is cast their rays
//!
//! After that a shader finds the light by what `step` returns (`shaders/bounced_light.zig`). `BouncedPicture` in
//! `renderer.zig` draws the land and the things in it with that light.
//!
//! PLACES. The light counts in blocks from a block of the world that `LightLand.zero` names, the game in meters from
//! its floating origin.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const Allocator = std.mem.Allocator;

const z = @import("zimr");
const zm = @import("zm");
const _f32 = zm._f32;
const splat = zm.splat;
const vec = zm.vec;
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const vec4 = zm.vec4;

const backcountry = @import("backcountry.zig");
const land_file = @import("bounced_light_land.zig");
const light = @import("forest_light_host");
const meshing = @import("meshing.zig");
const sources = @import("bounced_light_sources.zig");
const voxel = @import("voxel.zig");

const point_words = light.light_points.point_words;
const points_per_level = light.light_points.points_per_level;
const Place = light.voxel_ray.Place;
pub const Hour = sources.Hour;
pub const LayerColors = land_file.LayerColors;

/// How many chunks of the land the light's copy takes in a frame, at most. One takes up to a tenth of a millisecond.
const chunks_a_frame: u32 = 8;

/// The points know enough to be seen after so many frames, and then their light fades in for as many. Each has its turn
/// once in `frames_a_round` of them.
const unseen_frames: u32 = 24;
const fade_in_frames: u32 = 36;

/// How fine the light is, and how much of it is kept up in a frame.
pub const Detail = struct {
    /// The points of level 0 lie a block apart, those of each further level twice as far. A level has 64 x 64 x 32.
    first_level: u32,
    level_count: u32,
    /// About so many points cast their rays in a frame, at most.
    points_a_frame: u32,

    /// Up to 170 m around the player.
    pub const computer: Detail = .{ .first_level = 0, .level_count = 5, .points_a_frame = 8192 };
    /// Up to 85 m, and nothing finer than two blocks.
    pub const phone: Detail = .{ .first_level = 1, .level_count = 3, .points_a_frame = 4096 };
};

/// Where the player's eye is.
pub const Eye = struct {
    floating_origin: [3]i32,
    /// In meters from there.
    local: Vec3,
};

/// WHAT A SHADER NEEDS TO FIND THE LIGHT: these are fields of its settings (`shaders/chunk_bounced_fs_io.zig`, where
/// they are explained).
pub const ShaderSettings = struct {
    light_offset: Vec,
    light_eye: Vec,
    straight_light: Vec,
    light_shown: Vec,
};

fn placeOf(cube: Place) Vec {
    return vec(_f32(cube.x), _f32(cube.y), _f32(cube.z));
}

pub const BouncedLight = struct {
    pipe: light.Pipe,
    land: land_file.LightLand,
    past: light.Past = .{},
    fires: sources.Fires = .{},
    detail: Detail,
    /// Counts the frames in which rays went out.
    frame: u32 = 0,
    /// For how many of them the land has been whole without a break.
    lit_frames: u32 = 0,

    pub fn init(
        gpa: Allocator,
        device: z.wgpu.DeviceHandle,
        queue: z.wgpu.QueueHandle,
        /// The mean color of each picture of the blocks, as light.
        picture_colors: *const LayerColors,
        detail: Detail,
    ) !BouncedLight {
        var layer_colors: LayerColors = undefined;
        for (picture_colors, &layer_colors) |color, *out_color| {
            out_color.* = sources.shinesBackWith(color);
        }
        var land: land_file.LightLand = try .init(gpa, layer_colors);
        errdefer land.deinit();
        const no_pixels: u32 = 0;
        const pipe: light.Pipe = try light.initPipe(
            &light.point_kernels,
            gpa,
            device,
            queue,
            land.land.size,
            detail.level_count,
            no_pixels,
        );
        return .{ .pipe = pipe, .land = land, .detail = detail };
    }

    pub fn deinit(self: *BouncedLight) void {
        self.pipe.deinit();
        self.land.deinit();
        self.* = undefined;
    }

    /// The buffer of the points, for the shaders that read them.
    pub fn points(self: *const BouncedLight) z.shader.StorageBinding {
        const words: u64 = self.detail.level_count * points_per_level * point_words;
        return .{ .handle = self.pipe.fieldBuffer(.points).?, .offset = 0, .size = words * @sizeOf(u32) };
    }

    /// A FRAME OF THE LIGHT, `seconds` after the one before, and before the frame draws anything with it. Returns null
    /// while there is none to show: until the land around the player is whole and the points have cast some rays, and
    /// in a browser until the kernels are compiled.
    pub fn step(
        self: *BouncedLight,
        meshes: *const meshing.MeshStorage,
        eye: Eye,
        hour: Hour,
        lamps: []const backcountry.ClusteredFireLight,
        seconds: f32,
    ) Allocator.Error!?ShaderSettings {
        try self.land.follow(meshes, voxel.blockAtLocal(eye.floating_origin, eye.local), chunks_a_frame);
        light.sendLand(&self.pipe, &self.land.land);
        // One after the other: compiling a large one takes much of a phone's memory.
        const are_kernels_ready: bool =
            self.pipe.prepareKernel("listPoints") and self.pipe.prepareKernel("updatePoints");
        if (!are_kernels_ready or !self.land.is_whole) {
            self.land.changes.clearRetainingCapacity();
            self.rest();
            return null;
        }
        for (self.land.changes.items) |box| {
            // To the far sides of its last cubes.
            self.past.changed(placeOf(box.low), placeOf(box.high) + splat(1.0));
        }
        self.land.changes.clearRetainingCapacity();

        const offset: Vec = self.land.offsetFrom(eye.floating_origin);
        const at: Vec = vec(eye.local[0], eye.local[1], eye.local[2]) * splat(_f32(voxel.blocks_per_m)) + offset;
        const daylight: sources.Daylight = .of(hour);
        var fire_room: [sources.most_fires]sources.FireLight = undefined;
        const fires: []const sources.FireLight = self.fires.step(lamps, offset, seconds, &fire_room);
        self.pipe.params = .{
            .frame = self.frame,
            .eye_x = at[0],
            .eye_y = at[1],
            .eye_z = at[2],
            .sun_x = hour.toward_light[0],
            .sun_y = hour.toward_light[1],
            .sun_z = hour.toward_light[2],
            .sun_red = daylight.straight[0],
            .sun_green = daylight.straight[1],
            .sun_blue = daylight.straight[2],
            .zenith_red = daylight.zenith[0],
            .zenith_green = daylight.zenith[1],
            .zenith_blue = daylight.zenith[2],
            .horizon_red = daylight.horizon[0],
            .horizon_green = daylight.horizon[1],
            .horizon_blue = daylight.horizon[2],
            .first_level = self.detail.first_level,
            .level_count = self.detail.level_count,
            .points_a_frame = self.detail.points_a_frame,
            .fire_count = @intCast(fires.len),
        };
        var sent_fires: [sources.most_fires]light.Fire = undefined;
        for (fires, sent_fires[0..fires.len]) |fire, *sent| {
            sent.* = .{
                .place = fire.place,
                .size = fire.size,
                .light = fire.light,
                .flames = @splat(fire.flicker),
            };
        }
        light.sendFires(&self.pipe, &self.past, sent_fires[0..fires.len]);
        self.past.step(&self.pipe.params);
        light.lightPoints(&self.pipe, &self.past);
        self.frame +%= 1;
        self.lit_frames = @min(self.lit_frames + 1, unseen_frames + fade_in_frames);
        if (self.lit_frames <= unseen_frames) {
            return null;
        }
        const shown: f32 = _f32(self.lit_frames - unseen_frames) / _f32(fade_in_frames);
        return .{
            .light_offset = vec4(offset[0], offset[1], offset[2], _f32(self.detail.first_level)),
            .light_eye = vec4(at[0], at[1], at[2], _f32(self.detail.level_count)),
            .straight_light = vec4(
                daylight.straight[0],
                daylight.straight[1],
                daylight.straight[2],
                // All that bounces flickers as the first fire does, the one that is brightest from here.
                if (fires.len > 0) fires[0].flicker else 0.0,
            ),
            .light_shown = vec4(shown, 0.0, 0.0, 0.0),
        };
    }

    /// Nobody sees the light for now. When `step` is called again it begins anew: the land has changed since.
    pub fn rest(self: *BouncedLight) void {
        self.past.disturb();
        self.lit_frames = 0;
    }
};
