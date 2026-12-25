//! light_canvas - a picture that adds up light. A pixel of the window stops at 1; here lights pile up without an end,
//! and only at the last moment is the sum brought down to what a screen can show: its hue kept, with a glow around what
//! is bright, and, if one likes, a trail behind what moves, as in a photograph that takes its time.
//!
//!     s.canvas = try .init(gpa, f);
//!     s.lights = try .init(gpa, f.gpu, .{
//!         ...
//!         .blend = .additive,
//!         .color_format = z.LightCanvas.format,
//!     }, ...);
//!     ...
//!     s.canvas.open(f, .{ .glow = 0.3, .trail = 0.1 });
//!     s.lights.draw(f.gl, ...);
//!     s.canvas.close(f);
//!     z.beginDrawing(f.gl);
//!     s.canvas.draw(f);
//!     ... the interface, the text ...
//!     z.endDrawing(f.gl);
//!
//! The app opens the window's pass itself (`.manages_own_frame = true`), after the canvas is closed: a phone's GPU
//! draws a picture piece by piece, and leaving one half-way costs it all its memory traffic twice.
//!
//! The glow is made of pictures, each half as large as the one before. Down that stair the light is blurred a little at
//! each step, so the smallest holds the widest blur, for the price of a few pixels. Back up, each adds what it holds to
//! the next larger one. The blurs together fall off as light around a lamp does in a lens: at twice the distance, a
//! quarter of it. All the steps together are a third as many pixels as the window has, whatever the number of lights.
//! The two filters are those of Marius Bjorge, "Bandwidth-efficient rendering" (SIGGRAPH 2015).
const std = @import("std");
const Allocator = std.mem.Allocator;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const zm = @import("zm");
const _f32 = zm._f32;
const Color = zm.Color;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const exp2 = zm.exp2;
const splat = zm.splat;
const splat2 = zm.splat2;
const srgbToRgb = zm.srgbToRgb;
const shader_runtime = @import("shader_runtime_wgpu.zig");
const LoadedShader = shader_runtime.LoadedShader;
const wgpu = @import("wgpu.zig");
const wgpu_app = @import("wgpu_app.zig");
const Frame = wgpu_app.Frame;
const RenderTexture = @import("wgpu_texture.zig").WgpuRenderTexture;
const whole_picture = @import("shaders/compute_image_vs_io.zig");
const fade_io = @import("shaders/light_fade_fs_io.zig");
const shrink_io = @import("shaders/light_shrink_fs_io.zig");
const spread_io = @import("shaders/light_spread_fs_io.zig");
const show_io = @import("shaders/light_show_fs_io.zig");
const shrink_fs = @import("shaders/light_shrink_fs.zig");
const spread_fs = @import("shaders/light_spread_fs.zig");
const show_fs = @import("shaders/light_show_fs.zig");

/// How many times the light is halved. With each, the glow reaches twice as far: with five, to about 60 pixels.
const halvings: usize = 5;
const Pictures = [halvings + 1]RenderTexture;

/// The most pixels the canvas has, across and down, for each of the window's own lengths. Light is soft: a phone's
/// screen has three, and nobody would see the difference, but its GPU would.
const most_density: f32 = 1.5;

/// Floating point: 1 is not the end of it.
const canvas_format: wgpu.TextureFormat = .rgba16_float;
const dark: Color = .{ .r = 0, .g = 0, .b = 0, .a = 255 };

/// The canvas's size for the window as it is now.
fn sizeFor(f: *Frame) wgpu.SurfaceSize {
    const pixels: wgpu.SurfaceSize = wgpu.getSurfaceSize(f.gpu.surface);
    const lengths: wgpu.SurfaceSize = wgpu.getSurfaceCssSize(f.gpu.surface);
    const density: f32 = _f32(pixels.width) / _f32(@max(lengths.width, 1));
    const share: f32 = @min(1, most_density / density);
    const width: u32 = @round(_f32(pixels.width) * share);
    const height: u32 = @round(_f32(pixels.height) * share);
    return .{ .width = @max(width, 1), .height = @max(height, 1) };
}

fn makePictures(f: *Frame, size: wgpu.SurfaceSize) Pictures {
    var pictures: Pictures = undefined;
    var width: u32 = size.width;
    var height: u32 = size.height;
    for (&pictures) |*picture| {
        picture.* = RenderTexture.create(f.gpu.device, .{
            .width = width,
            .height = height,
            .format = canvas_format,
            .label = "light_canvas",
        });
        width = @max(width / 2, 1);
        height = @max(height / 2, 1);
    }
    return pictures;
}

/// One pixel of a picture, in shares of its width and its height.
fn pixelOf(picture: RenderTexture) Vec2 {
    return .{ 1 / _f32(picture.width), 1 / _f32(picture.height) };
}

/// A picture that adds up what is drawn between `open` and `close`, and that `draw` shows, with a glow and a trail.
pub const LightCanvas = struct {
    /// What a pipeline that draws into the canvas is made for.
    pub const format: wgpu.TextureFormat = canvas_format;

    pub const Look = struct {
        /// What the light is multiplied by before it is shown.
        exposure: f32 = 1,
        /// The share of the light that is seen around its place and not at it, from 0 to 1. With none, there is
        /// nothing to pay for it.
        glow: f32 = 0.3,
        /// The time in which the light of an earlier frame fades by half, in seconds. What moves leaves a trail; what
        /// does not looks the same with any, as in a photograph that takes longer.
        trail: f32 = 0,
        /// How much time went by since the last frame, if it is not the screen's: a world that goes ten times as fast
        /// lets its trails fade ten times as fast, and they are as long as ever.
        seconds: ?f32 = null,
    };

    /// The light, as large as the window, then its halves, each smaller than the one before.
    pictures: Pictures,
    fade: LoadedShader(fade_io),
    /// Each makes a picture from the next larger one.
    shrinks: [halvings]LoadedShader(shrink_io),
    /// Each adds to a picture what the next smaller one holds.
    spreads: [halvings - 1]LoadedShader(spread_io),
    show: LoadedShader(show_io),
    look: Look = .{},
    /// How many frames of light the canvas holds: 1, or more when earlier ones stay.
    frames_held: f32 = 0,

    pub fn init(gpa: Allocator, f: *Frame) !LightCanvas {
        const pictures: Pictures = makePictures(f, sizeFor(f));
        var canvas: LightCanvas = .{
            .pictures = pictures,
            .fade = try shader_runtime.loadShaderVF(whole_picture, fade_io, .{
                .f = f.gpu,
                .gpa = gpa,
                .vs_wgsl_source = @embedFile("compute_image_vs.wgsl"),
                .fs_wgsl_source = @embedFile("light_fade_fs.wgsl"),
                .color_format = format,
                .depth_state = .none,
                .label = "light_fade",
            }),
            .shrinks = undefined,
            .spreads = undefined,
            .show = try shader_runtime.loadShaderVF(whole_picture, show_io, .{
                .f = f.gpu,
                .gpa = gpa,
                .vs_wgsl_source = @embedFile("compute_image_vs.wgsl"),
                .fs_wgsl_source = @embedFile("light_show_fs.wgsl"),
                .textures = .{ .light = pictures[0].asTexture(), .spread = pictures[1].asTexture() },
                .blend_state = .none,
                .label = "light_show",
            }),
        };
        for (&canvas.shrinks, 0..) |*shrink, step| {
            shrink.* = try shader_runtime.loadShaderVF(whole_picture, shrink_io, .{
                .f = f.gpu,
                .gpa = gpa,
                .vs_wgsl_source = @embedFile("compute_image_vs.wgsl"),
                .fs_wgsl_source = @embedFile("light_shrink_fs.wgsl"),
                .textures = .{ .larger = pictures[step].asTexture() },
                .initial_ubo = .{ .pixel = pixelOf(pictures[step]) },
                .blend_state = .none,
                .color_format = format,
                .depth_state = .none,
                .label = "light_shrink",
            });
        }
        for (&canvas.spreads, 2..) |*spread, step| {
            spread.* = try shader_runtime.loadShaderVF(whole_picture, spread_io, .{
                .f = f.gpu,
                .gpa = gpa,
                .vs_wgsl_source = @embedFile("compute_image_vs.wgsl"),
                .fs_wgsl_source = @embedFile("light_spread_fs.wgsl"),
                .textures = .{ .smaller = pictures[step].asTexture() },
                .initial_ubo = .{ .pixel = pixelOf(pictures[step]) },
                .blend_state = .additive,
                .color_format = format,
                .depth_state = .none,
                .label = "light_spread",
            });
        }
        return canvas;
    }

    pub fn deinit(canvas: *LightCanvas) void {
        canvas.show.deinit();
        for (&canvas.spreads) |*spread| {
            spread.deinit();
        }
        for (&canvas.shrinks) |*shrink| {
            shrink.deinit();
        }
        canvas.fade.deinit();
        for (&canvas.pictures) |*picture| {
            picture.deinit();
        }
    }

    /// Opens the canvas: what is drawn from now on is added to it.
    pub fn open(canvas: *LightCanvas, f: *Frame, look: Look) void {
        const size: wgpu.SurfaceSize = sizeFor(f);
        if (size.width != canvas.pictures[0].width or size.height != canvas.pictures[0].height) {
            canvas.resize(f, size);
        }
        canvas.look = look;
        const is_kept: bool = look.trail > 0 and canvas.frames_held > 0;
        const seconds: f32 = look.seconds orelse f.time.delta_time;
        const keep: f32 = if (is_kept) exp2(-seconds / look.trail) else 0;
        // lint:off scope-balance: `close` ends it
        wgpu_app.beginTextureModeRaw(f.gl, canvas.pictures[0], if (is_kept) null else dark);
        if (is_kept) {
            canvas.fade.pushUbo(f.gpu.queue, .{ .sheet = .{ 0, 0, 0, 1 - keep } });
            wgpu_app.drawFullscreenShader(f.gl, fade_io, &canvas.fade);
        }
        canvas.frames_held = canvas.frames_held * keep + 1;
    }

    /// Spreads the light: down to the smallest picture, and back up to half the canvas's size.
    fn spreadLight(canvas: *LightCanvas, f: *Frame) void {
        for (&canvas.shrinks, canvas.pictures[1..]) |*shrink, smaller| {
            wgpu_app.nextTextureModeRaw(f.gl, smaller, dark);
            wgpu_app.drawFullscreenShader(f.gl, shrink_io, shrink);
        }
        var step: usize = canvas.spreads.len;
        while (step > 0) : (step -= 1) {
            wgpu_app.nextTextureModeRaw(f.gl, canvas.pictures[step], null);
            wgpu_app.drawFullscreenShader(f.gl, spread_io, &canvas.spreads[step - 1]);
        }
    }

    /// Closes the canvas, and makes the glow of what it holds.
    pub fn close(canvas: *LightCanvas, f: *Frame) void {
        const look: Look = canvas.look;
        if (look.glow > 0) {
            canvas.spreadLight(f);
        }
        wgpu_app.endTextureModeRaw(f.gl);
        // A sum of many frames is shown as their mean.
        const exposure: f32 = look.exposure / canvas.frames_held;
        const window: wgpu.SurfaceSize = wgpu.getSurfaceSize(f.gpu.surface);
        canvas.show.pushUbo(f.gpu.queue, .{
            .light_share = exposure * (1 - look.glow),
            .spread_share = exposure * look.glow / _f32(halvings),
            .window = .{ _f32(window.width), _f32(window.height) },
        });
    }

    /// Shows the light over the whole window. What is drawn after it lies on top.
    pub fn draw(canvas: *LightCanvas, f: *Frame) void {
        wgpu_app.drawFullscreenShader(f.gl, show_io, &canvas.show);
    }

    /// Makes the pictures anew, in another size. The light they held is gone.
    fn resize(canvas: *LightCanvas, f: *Frame, size: wgpu.SurfaceSize) void {
        var old_pictures: Pictures = canvas.pictures;
        canvas.pictures = makePictures(f, size);
        canvas.frames_held = 0;
        for (&canvas.shrinks, canvas.pictures[0..halvings]) |*shrink, larger| {
            shrink.setTexture(.larger, larger.asTexture()) catch @panic("out of memory");
            shrink.pushUbo(f.gpu.queue, .{ .pixel = pixelOf(larger) });
        }
        for (&canvas.spreads, canvas.pictures[2..]) |*spread, smaller| {
            spread.setTexture(.smaller, smaller.asTexture()) catch @panic("out of memory");
            spread.pushUbo(f.gpu.queue, .{ .pixel = pixelOf(smaller) });
        }
        canvas.show.setTexture(.light, canvas.pictures[0].asTexture()) catch @panic("out of memory");
        canvas.show.setTexture(.spread, canvas.pictures[1].asTexture()) catch @panic("out of memory");
        // Not before: a shader is bound anew with every texture it is given, the old ones among them.
        for (&old_pictures) |*picture| {
            picture.deinit();
        }
    }
};

// ---- Tests: the same shaders, run on the processor.

/// A small square picture, dark but for one pixel.
fn PictureOfOne(comptime side: usize) type {
    return struct {
        pixels: [side * side * 4]u8 = @splat(0),

        fn at(column: usize, row: usize) @This() {
            var picture: @This() = .{};
            picture.pixels[(row * side + column) * 4] = 255;
            return picture;
        }
    };
}

/// How much light there is, and where its middle is.
const Balance = struct {
    light: f32 = 0,
    moment: Vec2 = .{ 0, 0 },

    fn add(balance: *Balance, light: f32, place: Vec2) void {
        balance.light += light;
        balance.moment += splat2(light) * place;
    }

    fn middle(balance: Balance) Vec2 {
        return balance.moment / splat2(balance.light);
    }
};

/// The middle of a pixel, in shares of a picture's side.
fn middleOf(column: usize, row: usize, side: usize) Vec2 {
    return .{ (_f32(column) + 0.5) / _f32(side), (_f32(row) + 0.5) / _f32(side) };
}

test "half the size, and all of the light, in its place" {
    for (4..12) |row| {
        for (4..12) |column| {
            const larger: PictureOfOne(16) = .at(column, row);
            var balance: Balance = .{};
            for (0..8) |small_row| {
                for (0..8) |small_column| {
                    const uv: Vec2 = middleOf(small_column, small_row, 8);
                    const out: shrink_fs.Out = shrink_fs.shaderMain(.{
                        .uv = uv,
                        .u = .{ .pixel = splat2(1.0 / 16.0) },
                        ._larger = .{ .pixels = &larger.pixels, .width = 16, .height = 16 },
                    });
                    balance.add(out.final_color[0], uv);
                }
            }
            // A pixel of the small picture lies over four of the large one.
            try expectApproxEqAbs(0.25, balance.light, 1e-6);
            const place: Vec2 = middleOf(column, row, 16);
            try expectApproxEqAbs(place[0], balance.middle()[0], 1e-6);
            try expectApproxEqAbs(place[1], balance.middle()[1], 1e-6);
        }
    }
}

test "twice the size, and all of the light, in its place" {
    const smaller: PictureOfOne(8) = .at(3, 4);
    var balance: Balance = .{};
    for (0..16) |row| {
        for (0..16) |column| {
            const uv: Vec2 = middleOf(column, row, 16);
            const out: spread_fs.Out = spread_fs.shaderMain(.{
                .uv = uv,
                .u = .{ .pixel = splat2(1.0 / 8.0) },
                ._smaller = .{ .pixels = &smaller.pixels, .width = 8, .height = 8 },
            });
            balance.add(out.final_color[0], uv);
        }
    }
    try expectApproxEqAbs(4, balance.light, 1e-5);
    const place: Vec2 = middleOf(3, 4, 8);
    try expectApproxEqAbs(place[0], balance.middle()[0], 1e-6);
    try expectApproxEqAbs(place[1], balance.middle()[1], 1e-6);
}

test "more light is never darker, keeps its hue, and turns white only when there is far too much of it" {
    // An orange lamp, which gets brighter.
    const lamp: [4]u8 = .{ 255, 128, 0, 255 };
    const darkness: [4]u8 = @splat(0);
    var before: Vec = .{ 0, 0, 0, 1 };
    var light: f32 = 0.25;
    while (light < 100) : (light += 0.25) {
        const out: show_fs.Out = show_fs.shaderMain(.{
            .uv = .{ 0.5, 0.5 },
            .u = .{ .light_share = light, .spread_share = 1, .window = .{ 640, 360 } },
            ._light = .{ .pixels = &lamp, .width = 1, .height = 1 },
            ._spread = .{ .pixels = &darkness, .width = 1, .height = 1 },
        });
        const shown: Vec = out.final_color;
        try expect(@reduce(.And, shown >= before - splat(1e-5)));
        const is_far_too_much: bool = light > 3;
        if (!is_far_too_much) {
            const seen: Vec = srgbToRgb(shown);
            try expectApproxEqAbs(128.0 / 255.0, seen[1] / seen[0], 0.02);
            try expectApproxEqAbs(0, seen[2], 0.002);
        }
        before = shown;
    }
    try expect(before[2] > 0.5);
}
