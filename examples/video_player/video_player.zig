//! video_player - streaming WebM (VP8 + Vorbis) playback via `z.video.Player`.
//!
//! Plays the same `.webm` media across both targets:
//! - Web: offscreen `<video>` element copied to a WebGPU `.rgba8_unorm` texture
//!   via `GPUQueue.copyExternalImageToTexture` (with muted autoplay fallback and
//!   click/key gesture unmute).
//! - Native: pure-Zig streaming `codecs.webm` + `codecs.vp8` + `codecs.audio.vorbis`
//!   on a decode-ahead worker thread, converted on GPU via `video_yuv_fs`.
//!
//! Interactive WebGPU UI (progress bar, Play/Pause, Rewind, Loop, Mute) composites
//! directly on top of the playing video.

const std = @import("std");
const allocPrint = std.fmt.allocPrint;
const Allocator = std.mem.Allocator;
const z = @import("zimr");
const FrameArena = z.FrameArena;
const zm = @import("zm");
const Vec2 = zm.Vec2;
const Color = zm.Color;
const clamp = zm.clamp;
const _f32 = zm._f32;
const c = z.colors;

const assets = @import("assets");
const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

const State = struct {
    font: z.Font,
    scratch: FrameArena,
    audio: z.AudioState = .{},
    player: z.video.Player,
    looping: bool = true,
    muted: bool = false,
};

fn deinit(gpa: Allocator, s: *State) void {
    s.player.deinit(&s.audio);
    z.unloadFont(gpa, s.font);
    s.scratch.deinit();
}

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    z.audio_device.init(f.audio_device);
    var audio: z.AudioState = .{};
    const player: z.video.Player = try .open(gpa, f, &audio, .{ .memory = assets.sample_webm.bytes() }, .{
        .looping = true,
        .volume = 0.7,
        .muted = false,
    });
    s.* = .{
        .font = try z.loadFont(f, gpa, atkinson_mono_ttf, 24),
        .scratch = FrameArena.init(gpa, FrameArena.usual_ceiling, "video_player"),
        .audio = audio,
        .player = player,
    };
}

const ButtonRect = struct {
    x: f32,
    y: f32,
    w: f32,
    h: f32,

    fn contains(self: ButtonRect, p: Vec2) bool {
        return p[0] >= self.x and p[0] <= self.x + self.w and p[1] >= self.y and p[1] <= self.y + self.h;
    }
};

fn drawButton(
    f: *z.Frame,
    font: *const z.Font,
    rect: ButtonRect,
    label: []const u8,
    active: bool,
    hovered: bool,
) void {
    const bg: Color = if (active)
        .{ .r = 38, .g = 112, .b = 186, .a = 225 }
    else if (hovered)
        .{ .r = 52, .g = 62, .b = 78, .a = 220 }
    else
        .{ .r = 28, .g = 34, .b = 44, .a = 205 };
    z.wgpu_app.drawRectangle(f.gl, .{ rect.x, rect.y }, .{ rect.w, rect.h }, bg);
    f.gl.text(.{ rect.x + 12.0, rect.y + 8.0 }, label, .{
        .size = 16,
        .color = c.white,
        .font = font,
    });
}

fn stateName(st: z.video.State) []const u8 {
    return switch (st) {
        .idle => "IDLE",
        .loading => "LOADING",
        .playing => "PLAYING",
        .paused => "PAUSED",
        .ended => "ENDED",
        .failed => "FAILED",
    };
}

fn update(f: *z.Frame, s: *State) void {
    _ = s.scratch.reset(.retain_capacity);

    const st: z.video.State = s.player.update(f, &s.audio);
    const w: f32 = f.window.widthf();
    const h: f32 = f.window.heightf();
    const mp: Vec2 = z.getMousePosition(f.input);
    const click: bool = z.isMouseButtonPressed(f.input, .left);

    const hud_h: f32 = 86.0;
    const hud_y: f32 = @max(0.0, h - hud_h);
    const btn_y: f32 = hud_y + 38.0;
    const btn_h: f32 = 34.0;
    const btn_play: ButtonRect = .{ .x = 16.0, .y = btn_y, .w = 96.0, .h = btn_h };
    const btn_rewind: ButtonRect = .{ .x = 122.0, .y = btn_y, .w = 92.0, .h = btn_h };
    const btn_loop: ButtonRect = .{ .x = 224.0, .y = btn_y, .w = 94.0, .h = btn_h };
    const btn_mute: ButtonRect = .{ .x = 328.0, .y = btn_y, .w = 88.0, .h = btn_h };

    if (z.isKeyPressed(f.input, .space) or (click and btn_play.contains(mp))) {
        if (st == .paused or st == .ended) {
            s.player.resumePlay(&s.audio);
        } else {
            s.player.pause(&s.audio);
        }
    }
    if (z.isKeyPressed(f.input, .r) or (click and btn_rewind.contains(mp))) {
        s.player.rewind(&s.audio);
    }
    if (z.isKeyPressed(f.input, .l) or (click and btn_loop.contains(mp))) {
        s.looping = !s.looping;
        s.player.setLooping(s.looping);
    }
    if (z.isKeyPressed(f.input, .m) or (click and btn_mute.contains(mp))) {
        s.muted = !s.muted;
        s.player.setMuted(&s.audio, s.muted);
    }

    z.clearViewport(f, .{ .r = 10, .g = 12, .b = 16, .a = 255 });
    s.player.drawFullscreen(f, .{
        .opacity = 1.0,
        .letterbox_color = .{ .r = 10, .g = 12, .b = 16, .a = 255 },
        .draw_letterbox = true,
    });

    // Translucent WebGPU HUD composited cleanly over the playing video.
    z.wgpu_app.drawRectangle(f.gl, .{ 0.0, hud_y }, .{ w, hud_h }, .{ .r = 10, .g = 14, .b = 20, .a = 185 });

    const bar_x: f32 = 16.0;
    const bar_y: f32 = hud_y + 14.0;
    const bar_w: f32 = @max(1.0, w - 32.0);
    const bar_h: f32 = 10.0;
    z.wgpu_app.drawRectangle(f.gl, .{ bar_x, bar_y }, .{ bar_w, bar_h }, .{ .r = 48, .g = 56, .b = 70, .a = 220 });

    const t_s: f64 = s.player.timeSeconds();
    const dur_s: f64 = s.player.durationSeconds();
    const frac: f32 = if (dur_s > 0.0) clamp(_f32(t_s / dur_s), 0.0, 1.0) else 0.0;
    if (frac > 0.0) {
        z.wgpu_app.drawRectangle(
            f.gl,
            .{ bar_x, bar_y },
            .{ bar_w * frac, bar_h },
            .{ .r = 76, .g = 168, .b = 255, .a = 255 },
        );
    }

    drawButton(
        f,
        &s.font,
        btn_play,
        if (st == .paused or st == .ended) "Play" else "Pause",
        st == .playing,
        btn_play.contains(mp),
    );
    drawButton(f, &s.font, btn_rewind, "Rewind", false, btn_rewind.contains(mp));
    drawButton(
        f,
        &s.font,
        btn_loop,
        if (s.looping) "Loop ON" else "Loop",
        s.looping,
        btn_loop.contains(mp),
    );
    drawButton(
        f,
        &s.font,
        btn_mute,
        if (s.muted) "Muted" else "Sound",
        !s.muted,
        btn_mute.contains(mp),
    );

    const dims: [2]u32 = s.player.dimensions();
    const backend: []const u8 = if (comptime z.host.is_browser) "Web <video>" else "Native pure-Zig VP8+Vorbis";
    const status_line: []const u8 = allocPrint(
        s.scratch.allocator(),
        "{s}  {d}x{d}  {d:.2}s / {d:.2}s  ({s})",
        .{ stateName(st), dims[0], dims[1], t_s, dur_s, backend },
    ) catch "video";
    f.gl.text(.{ 432.0, btn_y + 8.0 }, status_line, .{
        .size = 15,
        .color = c.slate_200,
        .font = &s.font,
    });

    z.endDrawing(f.gl);
}

pub const app: z.AppSpec(State) = .{
    .config = .{
        .window = .{
            .title = "zimr - WebGPU - streaming video player",
            .width = 960,
            .height = 600,
            .scale_mode = .fit,
            .depth_format = null,
        },
    },
    .init = initState,
    .memory = .managed,
    .deinit = deinit,
    .update = update,
};
