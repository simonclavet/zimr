//! video_player - streaming WebM (VP8 + Vorbis) player with cross-platform
//! drag-and-drop and file picker (`z.video.Player` + `z.userfile`).
//!
//! Starts playing the bundled `sample.webm` immediately, and switches to any
//! `.webm` video dropped onto the window (or chosen via "Open .webm") on both
//! Web (standalone HTML, `<video>` -> WebGPU `copyExternalImageToTexture`) and
//! Native Windows/Linux (pure-Zig `codecs.webm` + `codecs.vp8` + `codecs.audio.vorbis`
//! on a decode-ahead worker thread, converted on GPU via `video_yuv_fs`).

const std = @import("std");
const allocPrint = std.fmt.allocPrint;
const Allocator = std.mem.Allocator;
const bufPrint = std.fmt.bufPrint;
const z = @import("zimr");
const FrameArena = z.FrameArena;
const zm = @import("zm");
const Vec2 = zm.Vec2;
const Color = zm.Color;
const clamp = zm.clamp;
const _f32 = zm._f32;
const _f64 = zm._f64;
const c = z.colors;

const assets = @import("assets");
const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

const max_dropped_bytes: usize = 128 * 1024 * 1024;
const clip_name_cap: usize = 256;
const notice_cap: usize = 256;

const State = struct {
    gpa: Allocator,
    font: z.Font,
    scratch: FrameArena,
    audio: z.AudioState = .{},
    player: z.video.Player,
    /// Owned bytes of the currently playing dropped/picked file on Native (must outlive `player`).
    owned_webm: ?[]u8 = null,
    clip_name: [clip_name_cap]u8 = @splat(0),
    clip_name_len: usize = 0,
    notice: [notice_cap]u8 = @splat(0),
    notice_len: usize = 0,
    notice_is_error: bool = false,
    notice_timer_s: f32 = 0.0,
    looping: bool = true,
    muted: bool = false,
};

fn setClipName(s: *State, name: []const u8) void {
    const n: usize = @min(name.len, s.clip_name.len);
    @memcpy(s.clip_name[0..n], name[0..n]);
    s.clip_name_len = n;
}

fn setNotice(
    s: *State,
    is_error: bool,
    duration_s: f32,
    comptime fmt: []const u8,
    args: anytype,
) void {
    const written: []u8 = bufPrint(&s.notice, fmt, args) catch s.notice[0..0];
    s.notice_len = written.len;
    s.notice_is_error = is_error;
    s.notice_timer_s = duration_s;
}

fn deinit(gpa: Allocator, s: *State) void {
    z.userfile.hidePicker();
    // Stop and join the decoder before freeing any dropped `.webm` memory slice it reads from.
    s.player.deinit(&s.audio);
    if (s.owned_webm) |buf| {
        gpa.free(buf);
        s.owned_webm = null;
    }
    z.unloadFont(gpa, s.font);
    s.scratch.deinit();
}

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    z.audio_device.init(f.audio_device);
    var audio: z.AudioState = .{};
    const player: z.video.Player = try .open(gpa, f, &audio, .{ .memory = assets.sample_webm.bytes() }, .{
        .looping = true,
        .volume = 0.8,
        .muted = false,
    });
    s.* = .{
        .gpa = gpa,
        .font = try z.loadFont(f, gpa, atkinson_mono_ttf, 24),
        .scratch = FrameArena.init(gpa, FrameArena.usual_ceiling, "video_player"),
        .audio = audio,
        .player = player,
    };
    setClipName(s, "sample.webm (bundled)");
}

fn pollDroppedVideos(f: *z.Frame, s: *State) void {
    while (z.userfile.pendingCount() > 0) {
        var name_buf: [clip_name_cap]u8 = undefined;
        const name_len: u32 = z.userfile.nextName(&name_buf);
        const name: []const u8 = if (name_len > 0) name_buf[0..name_len] else "dropped.webm";

        const size: u32 = z.userfile.nextSize();
        if (size == 0 or size > max_dropped_bytes) {
            z.userfile.discardNext();
            setNotice(s, true, 6.0, "Skipped '{s}' (empty or larger than 128 MB)", .{name});
            continue;
        }

        const bytes: []u8 = s.gpa.alloc(u8, size) catch {
            z.userfile.discardNext();
            setNotice(s, true, 6.0, "Out of memory loading '{s}' ({d} bytes)", .{ name, size });
            continue;
        };
        const got: u32 = z.userfile.readNext(bytes);
        if (got != size) {
            s.gpa.free(bytes);
            if (got == 0) {
                z.userfile.discardNext();
            }
            setNotice(s, true, 6.0, "Could not read '{s}'", .{name});
            continue;
        }

        const next_player: z.video.Player = z.video.Player.open(
            s.gpa,
            f,
            &s.audio,
            .{ .memory = bytes },
            .{
                .looping = s.looping,
                .volume = 0.85,
                .muted = s.muted,
            },
        ) catch |err| {
            s.gpa.free(bytes);
            setNotice(
                s,
                true,
                7.0,
                "Could not open '{s}' ({s}) - drop a .webm (VP8 + Vorbis) file",
                .{ name, @errorName(err) },
            );
            continue;
        };

        // Tear down the previous player before releasing its backing buffer.
        s.player.deinit(&s.audio);
        if (s.owned_webm) |old| {
            s.gpa.free(old);
            s.owned_webm = null;
        }
        s.player = next_player;
        if (comptime z.host.is_browser) {
            // Browser backend copied bytes into a Blob URL during `open`, so WASM memory can be freed now.
            s.gpa.free(bytes);
        } else {
            s.owned_webm = bytes;
        }
        setClipName(s, name);
        const mb: f64 = _f64(size) / (1024.0 * 1024.0);
        setNotice(s, false, 3.5, "Loaded '{s}' ({d:.2} MB)", .{ name, mb });
    }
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

    pollDroppedVideos(f, s);
    if (s.notice_timer_s > 0.0) {
        s.notice_timer_s = @max(0.0, s.notice_timer_s - f.time.delta_time);
    }

    const st: z.video.State = s.player.update(f, &s.audio);
    const w: f32 = f.window.widthf();
    const h: f32 = f.window.heightf();
    const mp: Vec2 = z.getMousePosition(f.input);
    const click: bool = z.isMouseButtonPressed(f.input, .left);

    const hud_h: f32 = 88.0;
    const hud_y: f32 = @max(0.0, h - hud_h);
    const btn_y: f32 = hud_y + 38.0;
    const btn_h: f32 = 34.0;
    const btn_play: ButtonRect = .{ .x = 16.0, .y = btn_y, .w = 88.0, .h = btn_h };
    const btn_rewind: ButtonRect = .{ .x = 112.0, .y = btn_y, .w = 88.0, .h = btn_h };
    const btn_loop: ButtonRect = .{ .x = 208.0, .y = btn_y, .w = 94.0, .h = btn_h };
    const btn_mute: ButtonRect = .{ .x = 310.0, .y = btn_y, .w = 82.0, .h = btn_h };
    const btn_open: ButtonRect = .{ .x = 400.0, .y = btn_y, .w = 122.0, .h = btn_h };

    // Park the platform file picker over "Open .webm" and keep window drag-and-drop listeners armed.
    z.userfile.setPickerRect(btn_open.x, btn_open.y, btn_open.w, btn_open.h, ".webm,video/webm");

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

    // Top translucent bar showing active clip and drop hint.
    z.wgpu_app.drawRectangle(f.gl, .{ 0.0, 0.0 }, .{ w, 38.0 }, .{ .r = 10, .g = 14, .b = 20, .a = 175 });
    const header_line: []const u8 = allocPrint(
        s.scratch.allocator(),
        "{s}   |   Drop any .webm (VP8 + Vorbis) file onto this window or click Open .webm",
        .{s.clip_name[0..s.clip_name_len]},
    ) catch "Drop any .webm file onto this window";
    f.gl.text(.{ 16.0, 10.0 }, header_line, .{
        .size = 15,
        .color = c.slate_200,
        .font = &s.font,
    });

    // Optional transient toast banner for drop feedback or decode errors.
    if (s.notice_timer_s > 0.0 and s.notice_len > 0) {
        const toast_bg: Color = if (s.notice_is_error)
            .{ .r = 148, .g = 34, .b = 42, .a = 225 }
        else
            .{ .r = 24, .g = 96, .b = 64, .a = 220 };
        z.wgpu_app.drawRectangle(f.gl, .{ 16.0, 48.0 }, .{ @max(200.0, w - 32.0), 34.0 }, toast_bg);
        f.gl.text(.{ 28.0, 56.0 }, s.notice[0..s.notice_len], .{
            .size = 15,
            .color = c.white,
            .font = &s.font,
        });
    }

    // Bottom translucent WebGPU HUD composited cleanly over the playing video.
    z.wgpu_app.drawRectangle(f.gl, .{ 0.0, hud_y }, .{ w, hud_h }, .{ .r = 10, .g = 14, .b = 20, .a = 190 });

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
    drawButton(f, &s.font, btn_open, "Open .webm", false, btn_open.contains(mp));

    const dims: [2]u32 = s.player.dimensions();
    const backend: []const u8 = if (comptime z.host.is_browser) "Web <video>" else "Native VP8+Vorbis";
    const status_line: []const u8 = allocPrint(
        s.scratch.allocator(),
        "{s}  {d}x{d}  {d:.2}s / {d:.2}s  ({s})",
        .{ stateName(st), dims[0], dims[1], t_s, dur_s, backend },
    ) catch "video";
    f.gl.text(.{ 538.0, btn_y + 8.0 }, status_line, .{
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
            .depth_format = null,
        },
    },
    .init = initState,
    .memory = .managed,
    .deinit = deinit,
    .update = update,
};
