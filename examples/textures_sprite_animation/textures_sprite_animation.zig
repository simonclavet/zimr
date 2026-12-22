//! textures_sprite_animation - port of raylib [textures] example.
//! Cycle a 6-frame sprite sheet (scarfy) at a fixed speed via drawTextureRec
//! over normalized-UV sub-rects. PNG decoded at runtime -> GPU texture.
const std = @import("std");
const Allocator = std.mem.Allocator;
const z = @import("zimr");
const zm = @import("zm");
const _f32 = zm._f32;
const _usize = zm._usize;
const c = z.colors;

const scarfy_png: []const u8 = @import("assets").scarfy.bytes();
const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");
const num_frames: u32 = 6;
const frames_speed: u32 = 8;

const State = struct {
    scarfy: z.WgpuTexture,
    font: z.Font,
    current_frame: u32 = 0,
    frames_counter: u32 = 0,
};

fn deinit(gpa: Allocator, s: *State) void {
    z.unloadFont(gpa, s.font);
    s.scarfy.deinit();
}

fn uploadPng(gpa: Allocator, gl: *z.WgpuGl, png: []const u8) !z.WgpuTexture {
    const img: z.Image = try z.loadImageFromMemory(gpa, png);
    const tex: z.WgpuTexture = z.loadTextureFromImage(gl, img);
    if (img.data) |d| {
        const n: usize = _usize(img.width) * _usize(img.height) * 4;
        gpa.free(@as([*]u8, @ptrCast(d))[0..n]);
    }
    return tex;
}

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    s.* = .{
        .scarfy = try uploadPng(gpa, f.gl, scarfy_png),
        .font = try z.loadFont(f, gpa, atkinson_mono_ttf, 12),
    };
}

fn update(f: *z.Frame, s: *State) void {
    s.frames_counter += 1;
    if (s.frames_counter >= 60 / frames_speed) {
        s.frames_counter = 0;
        s.current_frame += 1;
        if (s.current_frame >= num_frames) {
            s.current_frame = 0;
        }
    }

    z.beginDrawing(f.gl);
    z.clearViewport(f, .{ .r = 20, .g = 22, .b = 30, .a = 255 });

    const fw: f32 = _f32(s.scarfy.width) / _f32(num_frames);
    const fh: f32 = _f32(s.scarfy.height);
    const scale: f32 = 3.0;
    const x: f32 = (f.window.widthf() - fw * scale) * 0.5;
    const y: f32 = (f.window.heightf() - fh * scale) * 0.5;
    f.gl.texture(
        .{ .x = x, .y = y, .width = fw * scale, .height = fh * scale },
        s.scarfy,
        .{
            .source = .{ .x = _f32(s.current_frame) * fw, .y = 0, .width = fw, .height = fh },
            .tint = c.white,
        },
    );

    const credit_top: f32 = f.window.heightf() - 22;
    f.gl.text(
        .{ 14, credit_top },
        "Scarfy sprite by Eiden Marsal, CC BY-NC 4.0",
        .{ .size = 12, .color = c.white, .font = &s.font },
    );
    z.endDrawing(f.gl);
}

pub const app: z.AppSpec(State) = .{
    .config = .{
        .window = .{
            .title = "zimr - WebGPU - textures sprite animation",
            .width = 800,
            .height = 450,
            .scale_mode = .responsive,
        },
        // It counts frames to time the sprite, as raylib's SetTargetFPS(60) lets it: held to 60 natively too.
        .max_frames_per_second = 60,
    },
    .init = initState,
    .memory = .managed,
    .deinit = deinit,
    .update = update,
    .manages_own_frame = true,
};
