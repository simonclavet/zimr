//! lint:alias video
//! src/video.zig - unified streaming WebM (VP8 + Vorbis) video player across Web
//! and Native (`z.video.Player`).
//!
//! - Web (`host.is_browser`): offscreen `<video>` element streaming over HTTP Range
//!   requests (or Blob URL for memory sources), copying presented frames directly
//!   into an `.rgba8_unorm` `WgpuTexture` via `GPUQueue.copyExternalImageToTexture`
//!   so WebGPU UI, captions, fades, and 3D surfaces layer cleanly on top.
//! - Native (`!host.is_browser`): pure-Zig streaming `codecs.webm.Reader` (64 KiB
//!   file chunks) + `codecs.vp8.Decoder` + `codecs.audio.vorbis.Decoder` running on
//!   a 1..3-frame decode-ahead background thread (`src/video_stream.zig`), feeding
//!   `sound.streams.AudioStream` and uploading Y/U/V `.r8_unorm` planes converted
//!   to `.rgba8_unorm` via `video_yuv_fs` only when a new video frame lands.
//!
//! Phone-clip encode helper (720p/30fps WebM VP8 + Vorbis, ~6-9 MB/min):
//!   ffmpeg -i phone_clip.mov -vf "scale='min(1280,iw)':-2" -r 30 \
//!     -c:v libvpx -crf 28 -b:v 1500k -g 60 -deadline good -cpu-used 1 \
//!     -c:a libvorbis -q:a 4 -ac 2 -ar 48000 clip.webm

const std = @import("std");
const Allocator = std.mem.Allocator;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const zm = @import("zm");
const Color = zm.Color;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const _f32 = zm._f32;
const _f64 = zm._f64;
const host = @import("host.zig");
const wgpu = @import("wgpu.zig");
const wgpu_app = @import("wgpu_app.zig");
const Frame = wgpu_app.Frame;
const WgpuTexture = @import("wgpu_texture.zig").WgpuTexture;
const WgpuRenderTexture = @import("wgpu_texture.zig").WgpuRenderTexture;
const shader_runtime = @import("shader_runtime_wgpu.zig");
const LoadedShader = shader_runtime.LoadedShader;
const sound = @import("sound.zig");
const AudioStream = @import("types.zig").AudioStream;
const video_stream = @import("video_stream.zig");
// lint:off browser-call: Web backend delegates to browser <video> element under comptime host.is_browser
const web = @import("web.zig");
const compute_image_vs_io = @import("shaders/compute_image_vs_io.zig");
const video_yuv_io = @import("shaders/video_yuv_fs_io.zig");

pub const State = video_stream.State;
pub const OpenSource = video_stream.OpenSource;
pub const OpenOptions = video_stream.OpenOptions;
pub const AudioFormat = video_stream.AudioFormat;
pub const FrameView = video_stream.FrameView;
pub const StreamDecoder = video_stream.StreamDecoder;

pub const DrawOptions = struct {
    /// Video alpha multiplier in `[0, 1]` for smooth fade-ins and fade-outs.
    opacity: f32 = 1.0,
    /// Fill color for letterbox / pillarbox bars when `draw_letterbox` is true.
    letterbox_color: Color = .{ .r = 0, .g = 0, .b = 0, .a = 255 },
    /// Fill the entire target rect with `letterbox_color` before drawing the aspect-fitted frame.
    draw_letterbox: bool = true,
};

pub const FitRect = struct {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
};

/// Computes the largest aspect-preserving rectangle of `(video_w, video_h)` centered inside
/// `(dst_x, dst_y, dst_w, dst_h)`.
pub fn aspectFitRect(
    video_w: u32,
    video_h: u32,
    dst_x: f32,
    dst_y: f32,
    dst_w: f32,
    dst_h: f32,
) FitRect {
    if (video_w == 0 or video_h == 0 or dst_w <= 0.0 or dst_h <= 0.0) {
        return .{ .x = dst_x, .y = dst_y, .w = dst_w, .h = dst_h };
    }
    const video_aspect: f32 = _f32(video_w) / _f32(video_h);
    const dst_aspect: f32 = dst_w / dst_h;
    if (video_aspect >= dst_aspect) {
        const h: f32 = dst_w / video_aspect;
        return .{ .x = dst_x, .y = dst_y + (dst_h - h) * 0.5, .w = dst_w, .h = h };
    }
    const w: f32 = dst_h * video_aspect;
    return .{ .x = dst_x + (dst_w - w) * 0.5, .y = dst_y, .w = w, .h = dst_h };
}

pub const Player = struct {
    pub const Error = StreamDecoder.Error || Allocator.Error || error{
        OpenFailed,
    };

    gpa: Allocator,

    // Web backend state (active when `host.is_browser`).
    web_handle: web.video.Handle = 0,
    web_tex: WgpuTexture = .{},
    web_has_frame: bool = false,
    web_state: State = .idle,

    // Native backend state (active when `!host.is_browser`).
    stream: ?*StreamDecoder = null,
    audio_stream: AudioStream = .{},
    audio_submitted_frames: u64 = 0,
    volume: f32 = 1.0,
    muted: bool = false,
    plane_y: WgpuTexture = .{},
    plane_u: WgpuTexture = .{},
    plane_v: WgpuTexture = .{},
    rgba_rt: WgpuRenderTexture = .{},
    yuv_shader: ?LoadedShader(video_yuv_io) = null,
    uploaded_serial: u64 = 0,

    /// Opens a `.webm` video from a URL/path or memory buffer and begins streaming immediately.
    /// Pass `&state.audio` for audio playback on Native (or `null` for silent playback); on Web,
    /// `<video>` routes audio directly through the browser.
    pub fn open(
        gpa: Allocator,
        f: *Frame,
        audio: ?*sound.AudioState,
        source: OpenSource,
        options: OpenOptions,
    ) Error!Player {
        const clamped_vol: f32 = clamp(options.volume, 0.0, 1.0);
        if (comptime host.is_browser) {
            const handle: web.video.Handle = switch (source) {
                .path_or_url => |url| web.video.openUrl(url, options.looping, clamped_vol, options.muted),
                .memory => |bytes| web.video.openMemory(bytes, options.looping, clamped_vol, options.muted),
            };
            if (handle == 0) {
                return error.OpenFailed;
            }
            return .{
                .gpa = gpa,
                .web_handle = handle,
                .web_state = .loading,
                .volume = clamped_vol,
                .muted = options.muted,
            };
        }

        const dec: *StreamDecoder = try .create(gpa, source, options);
        errdefer dec.destroy();

        var audio_stream: AudioStream = .{};
        if (audio) |aud| {
            if (dec.audioFormat()) |fmt| {
                audio_stream = sound.streams.load(
                    &aud.streams,
                    f.audio_device,
                    fmt.sample_rate,
                    32,
                    fmt.channels,
                );
                if (sound.streams.isValid(&aud.streams, audio_stream)) {
                    sound.streams.setVolume(&aud.streams, audio_stream, if (options.muted) 0.0 else clamped_vol);
                }
            }
        }
        return .{
            .gpa = gpa,
            .stream = dec,
            .audio_stream = audio_stream,
            .volume = clamped_vol,
            .muted = options.muted,
        };
    }

    /// Advances playback, feeds audio, and updates the GPU `.rgba8_unorm` texture whenever a new
    /// video frame arrives. Call once per frame before `drawFullscreen` / `texture()`.
    pub fn update(
        self: *Player,
        f: *Frame,
        audio: ?*sound.AudioState,
    ) State {
        if (comptime host.is_browser) {
            return self.updateWeb(f);
        }
        return self.updateNative(f, audio);
    }

    /// Draws the current video frame aspect-fitted inside `(x, y, w, h)` with optional letterboxing
    /// and opacity. Call inside a 2D drawing pass (`z.beginDrawing(f.gl)` .. `z.endDrawing(f.gl)`).
    pub fn drawRect(
        self: *const Player,
        f: *Frame,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        options: DrawOptions,
    ) void {
        const alpha: f32 = clamp(options.opacity, 0.0, 1.0);
        if (alpha <= 0.0) {
            return;
        }
        if (options.draw_letterbox) {
            const bg_alpha: u8 = @round(_f32(options.letterbox_color.a) * alpha);
            const bg: Color = .{
                .r = options.letterbox_color.r,
                .g = options.letterbox_color.g,
                .b = options.letterbox_color.b,
                .a = bg_alpha,
            };
            wgpu_app.drawRectangle(f.gl, .{ x, y }, .{ w, h }, bg);
        }
        const tex: WgpuTexture = self.texture() orelse return;
        const dims: [2]u32 = self.dimensions();
        const fit: FitRect = aspectFitRect(dims[0], dims[1], x, y, w, h);
        const tint: Color = .{
            .r = 255,
            .g = 255,
            .b = 255,
            .a = @round(alpha * 255.0),
        };
        wgpu_app.drawTexture(f.gl, tex, fit.x, fit.y, fit.w, fit.h, tint);
    }

    /// Draws the video aspect-fitted over the entire window (letterboxed/pillarboxed as needed).
    /// Anything drawn afterward (UI, captions, skip bar) composites cleanly on top.
    pub fn drawFullscreen(
        self: *const Player,
        f: *Frame,
        options: DrawOptions,
    ) void {
        self.drawRect(f, 0.0, 0.0, f.window.widthf(), f.window.heightf(), options);
    }

    /// Returns the latest decoded frame as an `.rgba8_unorm` `WgpuTexture` on both Web and Native
    /// (for custom 2D/3D surfaces or UI panels), or `null` before the first frame lands.
    pub fn texture(self: *const Player) ?WgpuTexture {
        if (comptime host.is_browser) {
            if (!self.web_has_frame or self.web_tex.handle == .invalid) {
                return null;
            }
            return self.web_tex;
        }
        if (self.uploaded_serial == 0 or self.rgba_rt.color == .invalid) {
            return null;
        }
        return self.rgba_rt.asTexture();
    }

    pub fn state(self: *const Player) State {
        if (comptime host.is_browser) {
            return self.web_state;
        }
        const dec: *const StreamDecoder = self.stream orelse return .idle;
        return dec.state;
    }

    pub fn timeSeconds(self: *const Player) f64 {
        if (comptime host.is_browser) {
            if (self.web_handle == 0) {
                return 0.0;
            }
            return web.video.timeSeconds(self.web_handle);
        }
        const dec: *const StreamDecoder = self.stream orelse return 0.0;
        return dec.clock_s;
    }

    pub fn durationSeconds(self: *const Player) f64 {
        if (comptime host.is_browser) {
            if (self.web_handle == 0) {
                return 0.0;
            }
            return web.video.durationSeconds(self.web_handle);
        }
        const dec: *const StreamDecoder = self.stream orelse return 0.0;
        return dec.duration_s;
    }

    pub fn dimensions(self: *const Player) [2]u32 {
        if (comptime host.is_browser) {
            if (self.web_handle == 0) {
                return .{ 0, 0 };
            }
            return .{ web.video.width(self.web_handle), web.video.height(self.web_handle) };
        }
        const dec: *const StreamDecoder = self.stream orelse return .{ 0, 0 };
        return dec.dimensions();
    }

    pub fn setVolume(
        self: *Player,
        audio: ?*sound.AudioState,
        volume: f32,
    ) void {
        self.volume = clamp(volume, 0.0, 1.0);
        if (comptime host.is_browser) {
            if (self.web_handle != 0) {
                web.video.setVolume(self.web_handle, self.volume);
            }
            return;
        }
        if (audio) |aud| {
            if (sound.streams.isValid(&aud.streams, self.audio_stream)) {
                sound.streams.setVolume(&aud.streams, self.audio_stream, if (self.muted) 0.0 else self.volume);
            }
        }
    }

    pub fn setMuted(
        self: *Player,
        audio: ?*sound.AudioState,
        muted: bool,
    ) void {
        self.muted = muted;
        if (comptime host.is_browser) {
            if (self.web_handle != 0) {
                web.video.setMuted(self.web_handle, muted);
            }
            return;
        }
        if (audio) |aud| {
            if (sound.streams.isValid(&aud.streams, self.audio_stream)) {
                sound.streams.setVolume(&aud.streams, self.audio_stream, if (self.muted) 0.0 else self.volume);
            }
        }
    }

    pub fn setLooping(self: *Player, looping: bool) void {
        if (comptime host.is_browser) {
            if (self.web_handle != 0) {
                web.video.setLooping(self.web_handle, looping);
            }
            return;
        }
        if (self.stream) |dec| {
            dec.setLooping(looping);
        }
    }

    pub fn pause(self: *Player, audio: ?*sound.AudioState) void {
        if (comptime host.is_browser) {
            if (self.web_handle != 0) {
                web.video.setPaused(self.web_handle, true);
                self.web_state = .paused;
            }
            return;
        }
        if (self.stream) |dec| {
            dec.pause();
        }
        if (audio) |aud| {
            if (sound.streams.isValid(&aud.streams, self.audio_stream)) {
                sound.streams.pause(&aud.streams, self.audio_stream);
            }
        }
    }

    pub fn resumePlay(self: *Player, audio: ?*sound.AudioState) void {
        if (comptime host.is_browser) {
            if (self.web_handle != 0) {
                web.video.setPaused(self.web_handle, false);
            }
            return;
        }
        if (self.stream) |dec| {
            if (dec.state == .ended) {
                self.rewind(audio);
                return;
            }
            dec.resumePlay();
        }
        if (audio) |aud| {
            if (sound.streams.isValid(&aud.streams, self.audio_stream)) {
                sound.streams.resumeStream(&aud.streams, self.audio_stream);
            }
        }
    }

    pub fn rewind(self: *Player, audio: ?*sound.AudioState) void {
        if (comptime host.is_browser) {
            if (self.web_handle != 0) {
                web.video.seek(self.web_handle, 0.0);
            }
            return;
        }
        if (self.stream) |dec| {
            dec.rewind();
        }
        self.audio_submitted_frames = 0;
        self.uploaded_serial = 0;
        if (audio) |aud| {
            if (sound.streams.isValid(&aud.streams, self.audio_stream)) {
                sound.streams.stop(&aud.streams, self.audio_stream);
            }
        }
    }

    pub fn deinit(self: *Player, audio: ?*sound.AudioState) void {
        if (comptime host.is_browser) {
            if (self.web_handle != 0) {
                web.video.close(self.web_handle);
                self.web_handle = 0;
            }
            self.web_tex.deinit();
            self.web_has_frame = false;
            self.web_state = .idle;
            return;
        }
        if (audio) |aud| {
            if (sound.streams.isValid(&aud.streams, self.audio_stream)) {
                sound.streams.unload(&aud.streams, self.audio_stream);
            }
        }
        self.audio_stream = .{};
        if (self.stream) |dec| {
            dec.destroy();
            self.stream = null;
        }
        if (self.yuv_shader) |*sh| {
            sh.deinit();
            self.yuv_shader = null;
        }
        self.rgba_rt.deinit();
        self.plane_y.deinit();
        self.plane_u.deinit();
        self.plane_v.deinit();
        self.uploaded_serial = 0;
    }

    // ---- Web update path ----

    fn updateWeb(self: *Player, f: *Frame) State {
        if (self.web_handle == 0) {
            self.web_state = .idle;
            return .idle;
        }
        const raw_code: u32 = web.video.stateCode(self.web_handle);
        self.web_state = stateFromCode(raw_code);
        if (self.web_state == .failed or self.web_state == .idle) {
            return self.web_state;
        }
        const w: u32 = web.video.width(self.web_handle);
        const h: u32 = web.video.height(self.web_handle);
        if (w > 0 and h > 0 and host.has_gpu) {
            var newly_created: bool = false;
            if (self.web_tex.handle == .invalid or self.web_tex.width != w or self.web_tex.height != h) {
                self.web_tex.deinit();
                const tex_handle: wgpu.TextureHandle = wgpu.createTexture(f.gpu.device, .{
                    .width = w,
                    .height = h,
                    .format = .rgba8_unorm,
                    .usage = .{
                        .texture_binding = true,
                        .copy_dst = true,
                        .render_attachment = true,
                    },
                    .label = "video_web_rgba",
                });
                const tex_view: wgpu.TextureViewHandle = wgpu.createTextureView(tex_handle);
                const sampler: wgpu.SamplerHandle = wgpu.createSampler(f.gpu.device, .{
                    .mag_filter_linear = true,
                    .min_filter_linear = true,
                    .address_mode = .clamp_to_edge,
                });
                self.web_tex = .{
                    .handle = tex_handle,
                    .view = tex_view,
                    .sampler = sampler,
                    .width = w,
                    .height = h,
                    .format = .rgba8_unorm,
                };
                self.web_has_frame = false;
                newly_created = true;
            }
            const copied: i32 = web.video.copyToTexture(
                self.web_handle,
                @backingInt(self.web_tex.handle),
                newly_created,
            );
            if (copied == 1) {
                self.web_has_frame = true;
            }
        }
        return self.web_state;
    }

    fn stateFromCode(code: u32) State {
        return switch (code) {
            1 => .loading,
            2 => .playing,
            3 => .paused,
            4 => .ended,
            5 => .failed,
            else => .idle,
        };
    }

    // ---- Native update path ----

    fn updateNative(
        self: *Player,
        f: *Frame,
        audio: ?*sound.AudioState,
    ) State {
        const dec: *StreamDecoder = self.stream orelse return .idle;
        var audio_played: ?u64 = null;

        if (audio) |aud| {
            if (dec.audioFormat()) |fmt| {
                if (sound.streams.isValid(&aud.streams, self.audio_stream) and
                    (dec.state == .loading or dec.state == .playing))
                {
                    // Top up audio ring without dropping samples.
                    var transfer: [512 * 2]f32 = undefined;
                    const max_chunk_frames: usize = transfer.len / fmt.channels;
                    while (true) {
                        const free_frames: usize = sound.streams.freeFrames(&aud.streams, self.audio_stream);
                        if (free_frames == 0) {
                            break;
                        }
                        const want_frames: usize = @min(free_frames, max_chunk_frames);
                        const got: usize = dec.drainAudio(transfer[0 .. want_frames * fmt.channels]);
                        if (got == 0) {
                            break;
                        }
                        sound.streams.update(&aud.streams, self.audio_stream, transfer[0 .. got * fmt.channels]);
                        self.audio_submitted_frames += got;
                    }
                    if (sound.streams.isPlaying(&aud.streams, self.audio_stream) and self.audio_submitted_frames > 0) {
                        const queued: usize = sound.streams.queuedFrames(&aud.streams, self.audio_stream);
                        audio_played = self.audio_submitted_frames -| queued;
                    }
                }
            }
        }

        const did_loop: bool = dec.advance(_f64(f.time.delta_time), audio_played);
        if (did_loop) {
            self.audio_submitted_frames = 0;
            if (audio) |aud| {
                if (sound.streams.isValid(&aud.streams, self.audio_stream)) {
                    sound.streams.stop(&aud.streams, self.audio_stream);
                }
            }
        }

        if (comptime host.has_gpu) {
            if (dec.currentFrame()) |frame| {
                if (frame.serial != self.uploaded_serial) {
                    self.uploadAndConvertFrame(f, frame);
                }
            }
        }
        return dec.state;
    }

    fn createR8Plane(
        device: wgpu.DeviceHandle,
        width: u32,
        height: u32,
        label: []const u8,
    ) WgpuTexture {
        const handle: wgpu.TextureHandle = wgpu.createTexture(device, .{
            .width = width,
            .height = height,
            .format = .r8_unorm,
            .usage = .{
                .texture_binding = true,
                .copy_dst = true,
            },
            .label = label,
        });
        const view: wgpu.TextureViewHandle = wgpu.createTextureView(handle);
        const sampler: wgpu.SamplerHandle = wgpu.createSampler(device, .{
            .mag_filter_linear = true,
            .min_filter_linear = true,
            .address_mode = .clamp_to_edge,
        });
        return .{
            .handle = handle,
            .view = view,
            .sampler = sampler,
            .width = width,
            .height = height,
            .format = .r8_unorm,
        };
    }

    fn ensureNativeGpuResources(
        self: *Player,
        f: *Frame,
        frame: FrameView,
    ) bool {
        const size_matches: bool = self.rgba_rt.color != .invalid and
            self.rgba_rt.width == frame.width and
            self.rgba_rt.height == frame.height and
            self.yuv_shader != null;
        if (size_matches) {
            return true;
        }

        if (self.yuv_shader) |*sh| {
            sh.deinit();
            self.yuv_shader = null;
        }
        self.rgba_rt.deinit();
        self.plane_y.deinit();
        self.plane_u.deinit();
        self.plane_v.deinit();

        self.plane_y = createR8Plane(f.gpu.device, frame.width, frame.height, "video_plane_y");
        self.plane_u = createR8Plane(f.gpu.device, frame.chroma_width, frame.chroma_height, "video_plane_u");
        self.plane_v = createR8Plane(f.gpu.device, frame.chroma_width, frame.chroma_height, "video_plane_v");
        self.rgba_rt = WgpuRenderTexture.create(f.gpu.device, .{
            .width = frame.width,
            .height = frame.height,
            .format = .rgba8_unorm,
            .with_depth = false,
            .label = "video_rgba_rt",
        });

        const uv_scale: Vec2 = .{
            _f32(frame.width) / _f32(frame.chroma_width * 2),
            _f32(frame.height) / _f32(frame.chroma_height * 2),
        };
        self.yuv_shader = shader_runtime.loadShaderVF(compute_image_vs_io, video_yuv_io, .{
            .f = f.gpu,
            .gpa = self.gpa,
            .vs_wgsl_source = @embedFile("compute_image_vs.wgsl"),
            .fs_wgsl_source = @embedFile("video_yuv_fs.wgsl"),
            .textures = .{
                .plane_y = self.plane_y,
                .plane_u = self.plane_u,
                .plane_v = self.plane_v,
            },
            .initial_ubo = .{
                .uv_scale = uv_scale,
                .full_range = 0,
                .is_bt709 = 0,
            },
            .blend_state = .none,
            .color_format = .rgba8_unorm,
            .depth_state = .none,
            .label = "video_yuv",
        }) catch return false;
        return true;
    }

    fn uploadAndConvertFrame(
        self: *Player,
        f: *Frame,
        frame: FrameView,
    ) void {
        if (!self.ensureNativeGpuResources(f, frame)) {
            return;
        }
        wgpu.queueWriteTexture(f.gpu.queue, self.plane_y.handle, frame.width, frame.height, frame.width, frame.y);
        wgpu.queueWriteTexture(
            f.gpu.queue,
            self.plane_u.handle,
            frame.chroma_width,
            frame.chroma_height,
            frame.chroma_width,
            frame.u,
        );
        wgpu.queueWriteTexture(
            f.gpu.queue,
            self.plane_v.handle,
            frame.chroma_width,
            frame.chroma_height,
            frame.chroma_width,
            frame.v,
        );
        wgpu_app.beginTextureModeRaw(f.gl, self.rgba_rt, null);
        wgpu_app.drawFullscreenShader(f.gl, video_yuv_io, &self.yuv_shader.?);
        wgpu_app.endTextureModeRaw(f.gl);
        self.uploaded_serial = frame.serial;
    }
};

test "video: aspectFitRect centers letterbox and pillarbox accurately" {
    const lb: FitRect = aspectFitRect(1600, 900, 0.0, 0.0, 800.0, 800.0);
    try expectApproxEqAbs(@as(f32, 0.0), lb.x, 1.0e-4);
    try expectApproxEqAbs(@as(f32, 175.0), lb.y, 1.0e-4);
    try expectApproxEqAbs(@as(f32, 800.0), lb.w, 1.0e-4);
    try expectApproxEqAbs(@as(f32, 450.0), lb.h, 1.0e-4);

    const pb: FitRect = aspectFitRect(900, 1600, 10.0, 20.0, 1600.0, 800.0);
    try expectApproxEqAbs(@as(f32, 585.0), pb.x, 1.0e-4);
    try expectApproxEqAbs(@as(f32, 20.0), pb.y, 1.0e-4);
    try expectApproxEqAbs(@as(f32, 450.0), pb.w, 1.0e-4);
    try expectApproxEqAbs(@as(f32, 800.0), pb.h, 1.0e-4);
}
