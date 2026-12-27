//! Rare cutscenes, title splash, in-engine camera rails, and pure-Zig MPEG-1 + Ogg Vorbis video playback
//! (`examples/cubyz/cutscenes.zig`).
//!
//! Design invariants (see `src/notes/oft_quest_plan.md`, decisions D2=A and D4=A):
//! - Zero mutable module globals; owned directly by `ClientApp.AppState`.
//! - Non-blocking events (`.title_splash`, `.world_omen`) let the hiker keep walking uninterrupted (e.g.
//!   `clearing_mountain_reveal_splash` reveals the mountain and splashes "OUTFIRST TRAILS" live).
//! - Blocking cutscenes (`.in_engine_camera`, `.video_clip`) freeze solo world simulation (hunger, cold,
//!   fire burn, cooking, day/night clock) while keeping co-op P2P worlds live (`freezeWorldSim`).
//! - Hold Esc / Space / touch for `1.2 s` skips any blocking cutscene cleanly; the skip bar stays hidden
//!   until the player begins holding.
//! - Video clips (`.zvid` bundling pure-Zig MPEG-1 video + Ogg Vorbis audio) are lazy-fetched on Web via
//!   `z.http_fetch` and cached in OPFS (`z.web.storage`), or read from disk on Native via `z.native_os.readWhole`,
//!   with zero base WASM bloat. If a `.zvid` asset is missing or offline, the event seamlessly falls back
//!   to an authored in-engine 3D camera rail + caption.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const builtin = @import("builtin");
const cubyz_opts = @import("cubyz_opts");
const zm = @import("zm");
const camera = @import("camera.zig");
const mpeg1 = @import("mpeg1.zig");
const quests = @import("quests.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const _f64 = zm._f64;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const sinRad = zm.sinRad;
const atan2Rad = zm.atan2Rad;
const pi = zm.pi;

const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;
const eql = std.mem.eql;

const is_wasm: bool = builtin.target.cpu.arch.isWasm();
const max_zvid_bytes: usize = 32 * 1024 * 1024;
pub const skip_hold_duration_s: f32 = 1.2;

pub const EventKind = enum(u8) {
    title_splash,
    world_omen,
    in_engine_camera,
    video_clip,
};

pub const CameraPreset = enum(u8) {
    none,
    first_dawn_horizon,
    far_peak_overlook,
    summit_orbit,
};

pub const EventSpec = struct {
    id: quests.SpecialEventId,
    kind: EventKind,
    duration_s: f32,
    title: []const u8 = "",
    subtitle: []const u8 = "",
    caption: []const u8 = "",
    clip_url: []const u8 = "",
    cache_key: []const u8 = "",
    native_path: []const u8 = "",
    fallback_camera: CameraPreset = .none,
    fallback_duration_s: f32 = 7.0,
};

pub fn eventSpec(id: quests.SpecialEventId) EventSpec {
    return switch (id) {
        .none => .{
            .id = .none,
            .kind = .world_omen,
            .duration_s = 0.0,
        },
        .clearing_mountain_reveal_splash => .{
            .id = .clearing_mountain_reveal_splash,
            .kind = .title_splash,
            .duration_s = 5.6,
            .title = "OUTFIRST TRAILS",
            .subtitle = "THE TRAILHEAD CLEARING",
        },
        .first_dawn_horizon_pan => .{
            .id = .first_dawn_horizon_pan,
            .kind = .in_engine_camera,
            .duration_s = 6.8,
            .caption = "Morning clears the valley. The ridge waits beyond the trees.",
            .fallback_camera = .first_dawn_horizon,
            .fallback_duration_s = 6.8,
        },
        .far_peak_vision => .{
            .id = .far_peak_vision,
            .kind = .video_clip,
            .duration_s = 7.2,
            .caption = "Beyond the valley floor, a far peak rises above the clouds.",
            .clip_url = "assets/cutscenes/far_peak_vision.zvid",
            .cache_key = "cutscenes/far_peak_vision.zvid",
            .native_path = "examples/cubyz/assets/cutscenes/far_peak_vision.zvid",
            .fallback_camera = .far_peak_overlook,
            .fallback_duration_s = 7.2,
        },
        .summit_arrival => .{
            .id = .summit_arrival,
            .kind = .video_clip,
            .duration_s = 8.0,
            .title = "THE FAR SUMMIT",
            .caption = "Above the treeline and clouds, the whole valley lies below.",
            .clip_url = "assets/cutscenes/summit_arrival.zvid",
            .cache_key = "cutscenes/summit_arrival.zvid",
            .native_path = "examples/cubyz/assets/cutscenes/summit_arrival.zvid",
            .fallback_camera = .summit_orbit,
            .fallback_duration_s = 8.0,
        },
    };
}

/// World positions captured when an event triggers so in-engine camera rails frame the actual terrain.
pub const EventContext = struct {
    player_pos: [3]f64 = .{ 0.0, 0.0, 40.0 },
    player_yaw: f32 = 0.0,
    clearing_pos: [3]f64 = .{ 0.0, 0.0, 40.0 },
    goal_pos: [3]f64 = .{ 0.0, 1500.0, 140.0 },
    goal_valid: bool = false,
};

/// Active camera override fed into `renderer.zig` during `.in_engine_camera` cutscenes.
pub const LocalViewOverride = struct {
    camera_frame: camera.CameraFrame,
    fov_degrees: f32,
};

/// Foreground 2D UI overlay state consumed by `game_ui.zig`.
pub const CutsceneOverlay = struct {
    title_text: []const u8 = "",
    subtitle_text: []const u8 = "",
    title_alpha: f32 = 0.0,
    caption_text: []const u8 = "",
    caption_alpha: f32 = 0.0,
    letterbox_frac: f32 = 0.0,
    skip_progress: f32 = 0.0,
    can_skip: bool = false,
    loading_clip: bool = false,
};

/// Active decoded MPEG-1 YUV frame + opacity consumed by `renderer.zig`'s `VideoOverlayPass`.
pub const VideoOverlayFrame = struct {
    frame: mpeg1.Frame,
    opacity: f32,
};

const ActiveMode = enum(u8) {
    idle,
    title_splash,
    world_omen,
    in_engine_camera,
    loading_video,
    playing_video,
};

const FetchStage = enum(u8) {
    none,
    checking_cache,
    fetching_http,
};

/// Client-only audio/fetch bridge (zero-sized on headless server builds where `enable_client == false`).
const ClientMediaBridge = if (cubyz_opts.enable_client) struct {
    const z = @import("zimr");
    music_track: ?z.Music = null,
    audio_loaded: bool = false,
    cache_read_handle: z.web.storage.Handle = 0,
    cache_write_handle: z.web.storage.Handle = 0,
    fetch_handle: z.http_fetch.Handle = 0,
    fetch_stage: FetchStage = .none,

    fn stopAudio(self: *ClientMediaBridge, audio_state: ?*z.AudioState) void {
        if (self.music_track) |track| {
            if (audio_state) |audio| {
                z.music.stop(&audio.music, track);
                z.music.unload(&audio.music, track);
            }
            self.music_track = null;
        }
        self.audio_loaded = false;
    }

    fn releaseHandles(self: *ClientMediaBridge) void {
        if (self.cache_read_handle != 0) {
            z.web.storage.release(self.cache_read_handle);
            self.cache_read_handle = 0;
        }
        if (self.cache_write_handle != 0) {
            z.web.storage.release(self.cache_write_handle);
            self.cache_write_handle = 0;
        }
        if (self.fetch_handle != 0) {
            z.http_fetch.release(self.fetch_handle);
            self.fetch_handle = 0;
        }
        self.fetch_stage = .none;
    }

    fn pollCacheWrite(self: *ClientMediaBridge) void {
        if (self.cache_write_handle == 0) {
            return;
        }
        const st: z.web.storage.Status = z.web.storage.poll(self.cache_write_handle);
        if (st != .pending) {
            z.web.storage.release(self.cache_write_handle);
            self.cache_write_handle = 0;
        }
    }

    fn startAudioFromBytes(
        self: *ClientMediaBridge,
        allocator: Allocator,
        audio_state: ?*z.AudioState,
        audio_device: ?*const z.audio_device.AudioDeviceState,
        ogg_bytes: []const u8,
        volume: f32,
    ) void {
        self.stopAudio(audio_state);
        if (ogg_bytes.len == 0) {
            return;
        }
        const audio: *z.AudioState = audio_state orelse return;
        const dev: *const z.audio_device.AudioDeviceState = audio_device orelse return;
        var track: z.Music = z.music.loadFromMemory(
            &audio.music,
            dev,
            &audio.waves,
            allocator,
            ".ogg",
            ogg_bytes,
        ) catch return;
        track.looping = false;
        z.music.setVolume(&audio.music, track, clamp01(volume));
        z.music.play(&audio.music, track);
        self.music_track = track;
        self.audio_loaded = true;
    }

    fn stepAudioClock(
        self: *ClientMediaBridge,
        audio_state: ?*z.AudioState,
        volume: f32,
    ) ?f64 {
        const track: z.Music = self.music_track orelse return null;
        const audio: *z.AudioState = audio_state orelse return null;
        z.music.setVolume(&audio.music, track, clamp01(volume));
        z.music.update(&audio.music, track);
        if (!z.music.isPlaying(&audio.music, track)) {
            return null;
        }
        return _f64(z.music.getTimePlayed(&audio.music, track));
    }

    fn tryLoadNative(allocator: Allocator, io: ?Io, spec: EventSpec) ?[]u8 {
        if (comptime is_wasm) {
            return null;
        }
        const host_io: Io = io orelse return null;
        if (spec.native_path.len > 0) {
            if (z.native_os.readWhole(allocator, host_io, spec.native_path, max_zvid_bytes) catch null) |bytes| {
                return bytes;
            }
        }
        if (spec.clip_url.len > 0) {
            if (z.native_os.readWhole(allocator, host_io, spec.clip_url, max_zvid_bytes) catch null) |bytes| {
                return bytes;
            }
        }
        return null;
    }

    fn startWebFetch(self: *ClientMediaBridge, spec: EventSpec) bool {
        if (comptime !is_wasm) {
            return false;
        }
        self.releaseHandles();
        if (spec.cache_key.len > 0) {
            const handle: z.web.storage.Handle = z.web.storage.readFile(spec.cache_key);
            if (handle != 0) {
                self.cache_read_handle = handle;
                self.fetch_stage = .checking_cache;
                return true;
            }
        }
        if (spec.clip_url.len > 0) {
            const handle: z.http_fetch.Handle = z.http_fetch.start(spec.clip_url);
            if (handle != 0) {
                self.fetch_handle = handle;
                self.fetch_stage = .fetching_http;
                return true;
            }
        }
        return false;
    }

    const WebFetchPoll = union(enum) {
        pending,
        ready: []u8,
        failed,
    };

    fn pollWebFetch(
        self: *ClientMediaBridge,
        allocator: Allocator,
        spec: EventSpec,
    ) WebFetchPoll {
        if (comptime !is_wasm) {
            return .failed;
        }
        switch (self.fetch_stage) {
            .none => return .failed,
            .checking_cache => {
                const st: z.web.storage.Status = z.web.storage.poll(self.cache_read_handle);
                if (st == .pending) {
                    return .pending;
                }
                if (st == .ready) {
                    const n: usize = z.web.storage.dataLen(self.cache_read_handle);
                    if (n > 0 and n <= max_zvid_bytes) {
                        const buf: []u8 = allocator.alloc(u8, n) catch {
                            self.releaseHandles();
                            return .failed;
                        };
                        if (z.web.storage.copyData(self.cache_read_handle, buf) != null) {
                            z.web.storage.release(self.cache_read_handle);
                            self.cache_read_handle = 0;
                            self.fetch_stage = .none;
                            return .{ .ready = buf };
                        }
                        allocator.free(buf);
                    }
                }
                z.web.storage.release(self.cache_read_handle);
                self.cache_read_handle = 0;
                if (spec.clip_url.len > 0) {
                    const fh: z.http_fetch.Handle = z.http_fetch.start(spec.clip_url);
                    if (fh != 0) {
                        self.fetch_handle = fh;
                        self.fetch_stage = .fetching_http;
                        return .pending;
                    }
                }
                self.fetch_stage = .none;
                return .failed;
            },
            .fetching_http => {
                const st: z.http_fetch.Status = z.http_fetch.poll(self.fetch_handle);
                if (st == .pending) {
                    return .pending;
                }
                if (st == .ready) {
                    const maybe_buf: ?[]u8 = z.http_fetch.takeAlloc(allocator, self.fetch_handle) catch null;
                    self.fetch_handle = 0;
                    self.fetch_stage = .none;
                    if (maybe_buf) |buf| {
                        if (buf.len > 0 and buf.len <= max_zvid_bytes) {
                            if (spec.cache_key.len > 0) {
                                self.cache_write_handle = z.web.storage.writeFile(spec.cache_key, buf);
                            }
                            return .{ .ready = buf };
                        }
                        allocator.free(buf);
                    }
                    return .failed;
                }
                z.http_fetch.release(self.fetch_handle);
                self.fetch_handle = 0;
                self.fetch_stage = .none;
                return .failed;
            },
        }
    }
} else struct {
    fn stopAudio(_: *@This(), _: anytype) void {}
    fn releaseHandles(_: *@This()) void {}
    fn pollCacheWrite(_: *@This()) void {}
    fn startAudioFromBytes(
        _: *@This(),
        _: Allocator,
        _: anytype,
        _: anytype,
        _: []const u8,
        _: f32,
    ) void {}
    fn stepAudioClock(_: *@This(), _: anytype, _: f32) ?f64 {
        return null;
    }
    fn tryLoadNative(_: Allocator, _: ?Io, _: EventSpec) ?[]u8 {
        return null;
    }
    fn startWebFetch(_: *@This(), _: EventSpec) bool {
        return false;
    }
    const WebFetchPoll = union(enum) { pending, ready: []u8, failed };
    fn pollWebFetch(_: *@This(), _: Allocator, _: EventSpec) WebFetchPoll {
        return .failed;
    }
};

/// Owns the currently active rare event / title splash / in-engine cutscene / MPEG-1 video clip.
pub const EventDirector = struct {
    mode: ActiveMode = .idle,
    active_event: quests.SpecialEventId = .none,
    elapsed_s: f32 = 0.0,
    duration_s: f32 = 0.0,
    skip_hold_s: f32 = 0.0,
    ctx: EventContext = .{},
    /// Owned `.zvid` or `.m1v` buffer while a video clip is playing.
    clip_bytes: ?[]u8 = null,
    decoder: ?mpeg1.VideoDecoder = null,
    current_frame: ?mpeg1.Frame = null,
    video_clock_s: f64 = 0.0,
    video_finished: bool = false,
    video_fade_out_s: f32 = 0.0,
    media: ClientMediaBridge = .{},

    pub fn deinit(self: *EventDirector, allocator: Allocator, audio_state: anytype) void {
        self.clearVideoState(allocator, audio_state);
        self.media.releaseHandles();
        self.mode = .idle;
        self.active_event = .none;
    }

    pub fn isActive(self: *const EventDirector) bool {
        return self.mode != .idle;
    }

    /// Blocking events take camera/video control and allow hold-to-skip; title splashes keep gameplay live.
    pub fn isBlocking(self: *const EventDirector) bool {
        return switch (self.mode) {
            .in_engine_camera, .loading_video, .playing_video => true,
            .idle, .title_splash, .world_omen => false,
        };
    }

    /// D4=A: blocking cutscenes freeze solo world simulation, while P2P co-op worlds continue live.
    pub fn freezeWorldSim(self: *const EventDirector, is_multiplayer: bool) bool {
        return self.isBlocking() and !is_multiplayer;
    }

    /// Ambient wilderness audio ducking multiplier (`1.0` normally, `0.25` camera rail, `0.08` video clip).
    pub fn audioDuckScale(self: *const EventDirector) f32 {
        return switch (self.mode) {
            .idle, .title_splash, .world_omen => 1.0,
            .in_engine_camera => 0.25,
            .loading_video => 0.35,
            .playing_video => 0.08,
        };
    }

    /// Trigger a rare event or cutscene (`clearing_mountain_reveal_splash`, `first_dawn_horizon_pan`, etc.).
    pub fn start(
        self: *EventDirector,
        allocator: Allocator,
        io: ?Io,
        audio_state: anytype,
        audio_device: anytype,
        event: quests.SpecialEventId,
        ctx: EventContext,
        music_volume: f32,
    ) void {
        if (event == .none) {
            return;
        }
        self.clearVideoState(allocator, audio_state);
        self.media.releaseHandles();

        const spec: EventSpec = eventSpec(event);
        self.active_event = event;
        self.ctx = ctx;
        self.elapsed_s = 0.0;
        self.skip_hold_s = 0.0;

        switch (spec.kind) {
            .title_splash => {
                self.mode = .title_splash;
                self.duration_s = spec.duration_s;
            },
            .world_omen => {
                self.mode = .world_omen;
                self.duration_s = spec.duration_s;
            },
            .in_engine_camera => {
                self.mode = .in_engine_camera;
                self.duration_s = spec.duration_s;
            },
            .video_clip => {
                if (comptime is_wasm) {
                    if (self.media.startWebFetch(spec)) {
                        self.mode = .loading_video;
                        self.duration_s = 3.5; // Timeout before seamless in-engine camera fallback.
                        return;
                    }
                } else {
                    if (ClientMediaBridge.tryLoadNative(allocator, io, spec)) |bytes| {
                        if (self.beginVideoFromOwnedBytes(allocator, audio_state, audio_device, bytes, music_volume)) {
                            return;
                        }
                        allocator.free(bytes);
                    }
                }
                self.enterFallbackCamera(spec);
            },
        }
    }

    /// Direct `.zvid` / `.m1v` playback entry point (used by tests and optional local preview tooling).
    pub fn startVideoFromMemory(
        self: *EventDirector,
        allocator: Allocator,
        audio_state: anytype,
        audio_device: anytype,
        event: quests.SpecialEventId,
        raw_bytes: []const u8,
        ctx: EventContext,
        music_volume: f32,
    ) bool {
        self.clearVideoState(allocator, audio_state);
        self.media.releaseHandles();
        self.active_event = event;
        self.ctx = ctx;
        self.elapsed_s = 0.0;
        self.skip_hold_s = 0.0;
        const owned: []u8 = allocator.dupe(u8, raw_bytes) catch return false;
        if (self.beginVideoFromOwnedBytes(allocator, audio_state, audio_device, owned, music_volume)) {
            return true;
        }
        allocator.free(owned);
        return false;
    }

    fn beginVideoFromOwnedBytes(
        self: *EventDirector,
        allocator: Allocator,
        audio_state: anytype,
        audio_device: anytype,
        owned_bytes: []u8,
        music_volume: f32,
    ) bool {
        const streams: mpeg1.ZvidStreams = mpeg1.demuxZvid(owned_bytes) catch return false;
        var dec: mpeg1.VideoDecoder = mpeg1.VideoDecoder.init(allocator, streams.video_bytes) catch return false;
        const first: ?mpeg1.Frame = dec.decodeNextFrame();
        if (first == null) {
            dec.deinit();
            return false;
        }
        self.clip_bytes = owned_bytes;
        self.decoder = dec;
        self.current_frame = first;
        self.video_clock_s = 0.0;
        self.video_finished = false;
        self.video_fade_out_s = 0.0;
        self.mode = .playing_video;
        self.elapsed_s = 0.0;
        self.duration_s = 0.0;
        self.media.startAudioFromBytes(allocator, audio_state, audio_device, streams.audio_bytes, music_volume);
        return true;
    }

    fn enterFallbackCamera(self: *EventDirector, spec: EventSpec) void {
        if (spec.fallback_camera != .none) {
            self.mode = .in_engine_camera;
            self.elapsed_s = 0.0;
            self.duration_s = spec.fallback_duration_s;
        } else {
            self.mode = .idle;
            self.active_event = .none;
        }
    }

    /// Advance the active event / video decoder / hold-to-skip timer by `dt_s` real seconds.
    pub fn step(
        self: *EventDirector,
        allocator: Allocator,
        audio_state: anytype,
        audio_device: anytype,
        dt_s: f32,
        skip_held: bool,
        music_volume: f32,
    ) void {
        self.media.pollCacheWrite();
        if (self.mode == .idle) {
            return;
        }
        const dt: f32 = clamp(dt_s, 0.0, 0.25);

        // Hold-to-skip (1.2 s) applies to all blocking cutscenes and videos (D4=A).
        if (self.isBlocking()) {
            if (skip_held) {
                self.skip_hold_s += dt;
                if (self.skip_hold_s >= skip_hold_duration_s) {
                    self.finish(allocator, audio_state);
                    return;
                }
            } else {
                self.skip_hold_s = @max(0.0, self.skip_hold_s - dt * 2.4);
            }
        } else {
            self.skip_hold_s = 0.0;
        }

        self.elapsed_s += dt;

        switch (self.mode) {
            .idle => {},
            .title_splash, .world_omen, .in_engine_camera => {
                if (self.elapsed_s >= self.duration_s) {
                    self.finish(allocator, audio_state);
                }
            },
            .loading_video => {
                const spec: EventSpec = eventSpec(self.active_event);
                switch (self.media.pollWebFetch(allocator, spec)) {
                    .pending => {
                        if (self.elapsed_s >= self.duration_s) {
                            self.media.releaseHandles();
                            self.enterFallbackCamera(spec);
                        }
                    },
                    .ready => |owned_bytes| {
                        const started: bool = self.beginVideoFromOwnedBytes(
                            allocator,
                            audio_state,
                            audio_device,
                            owned_bytes,
                            music_volume,
                        );
                        if (!started) {
                            allocator.free(owned_bytes);
                            self.enterFallbackCamera(spec);
                        }
                    },
                    .failed => {
                        self.enterFallbackCamera(spec);
                    },
                }
            },
            .playing_video => {
                self.stepVideoPlayback(allocator, audio_state, dt, music_volume);
            },
        }
    }

    fn stepVideoPlayback(
        self: *EventDirector,
        allocator: Allocator,
        audio_state: anytype,
        dt: f32,
        music_volume: f32,
    ) void {
        if (self.video_finished) {
            self.video_fade_out_s += dt;
            if (self.video_fade_out_s >= 0.45) {
                self.finish(allocator, audio_state);
            }
            return;
        }

        const audio_clock: ?f64 = self.media.stepAudioClock(audio_state, music_volume);
        if (audio_clock) |t_audio| {
            // Keep monotonic forward progress against minor audio buffer jitter.
            self.video_clock_s = @max(self.video_clock_s, t_audio);
        } else {
            self.video_clock_s += _f64(dt);
        }

        if (self.decoder) |*dec| {
            var guard: usize = 0;
            while (guard < 4) : (guard += 1) {
                const cur_t: f64 = if (self.current_frame) |f| f.time_sec else -1.0;
                const frame_period: f64 = 1.0 / _f64(@max(dec.fps, 1.0));
                if (cur_t + frame_period > self.video_clock_s) {
                    break;
                }
                const maybe_next: ?mpeg1.Frame = dec.decodeNextFrame();
                if (maybe_next) |next_frame| {
                    self.current_frame = next_frame;
                } else {
                    self.video_finished = true;
                    break;
                }
            }
        } else {
            self.video_finished = true;
        }
    }

    fn finish(self: *EventDirector, allocator: Allocator, audio_state: anytype) void {
        self.clearVideoState(allocator, audio_state);
        self.media.releaseHandles();
        self.mode = .idle;
        self.active_event = .none;
        self.elapsed_s = 0.0;
        self.duration_s = 0.0;
        self.skip_hold_s = 0.0;
    }

    fn clearVideoState(
        self: *EventDirector,
        allocator: Allocator,
        audio_state: anytype,
    ) void {
        self.media.stopAudio(audio_state);
        if (self.decoder) |*dec| {
            dec.deinit();
            self.decoder = null;
        }
        if (self.clip_bytes) |buf| {
            allocator.free(buf);
            self.clip_bytes = null;
        }
        self.current_frame = null;
        self.video_clock_s = 0.0;
        self.video_finished = false;
        self.video_fade_out_s = 0.0;
    }

    /// Return the active decoded YUV frame + fade opacity for `renderer.zig`'s fullscreen video pass.
    pub fn currentVideoFrame(self: *const EventDirector) ?VideoOverlayFrame {
        if (self.mode != .playing_video) {
            return null;
        }
        const frame: mpeg1.Frame = self.current_frame orelse return null;
        const fade_in: f32 = clamp01(self.elapsed_s / 0.45);
        const fade_out: f32 = if (self.video_finished) clamp01(1.0 - self.video_fade_out_s / 0.45) else 1.0;
        const opacity: f32 = fade_in * fade_out;
        if (opacity <= 0.005) {
            return null;
        }
        return .{ .frame = frame, .opacity = opacity };
    }

    /// Compute the 3D camera rail override for `.in_engine_camera` cutscenes (null during normal play or video).
    pub fn localViewOverride(self: *const EventDirector, base_fov_degrees: f32) ?LocalViewOverride {
        if (self.mode != .in_engine_camera or self.duration_s <= 0.01) {
            return null;
        }
        const spec: EventSpec = eventSpec(self.active_event);
        const u: f32 = clamp01(self.elapsed_s / self.duration_s);
        const ease: f32 = u * u * (3.0 - 2.0 * u);

        const target_xy: [2]f64 = if (self.ctx.goal_valid)
            .{ self.ctx.goal_pos[0], self.ctx.goal_pos[1] }
        else
            .{
                self.ctx.clearing_pos[0] + _f64(sinRad(self.ctx.player_yaw) * 400.0),
                self.ctx.clearing_pos[1] + _f64(cosRad(self.ctx.player_yaw) * 400.0),
            };
        const dx_goal: f32 = @floatCast(target_xy[0] - self.ctx.player_pos[0]);
        const dy_goal: f32 = @floatCast(target_xy[1] - self.ctx.player_pos[1]);
        const goal_yaw: f32 = atan2Rad(dx_goal, dy_goal);

        var eye: [3]f64 = self.ctx.player_pos;
        var yaw: f32 = goal_yaw;
        var pitch: f32 = 0.05;
        var fov: f32 = base_fov_degrees;

        switch (spec.fallback_camera) {
            .first_dawn_horizon => {
                // Glide smoothly upward and laterally above camp looking toward the sunlit ridge.
                const rise_m: f64 = 2.8 + _f64(ease) * 11.5;
                const side_m: f64 = (_f64(ease) - 0.5) * 10.0;
                const back_m: f64 = 3.5 + _f64(ease) * 4.5;
                eye = .{
                    self.ctx.clearing_pos[0] - _f64(sinRad(goal_yaw)) * back_m + _f64(cosRad(goal_yaw)) * side_m,
                    self.ctx.clearing_pos[1] - _f64(cosRad(goal_yaw)) * back_m - _f64(sinRad(goal_yaw)) * side_m,
                    self.ctx.clearing_pos[2] + rise_m,
                };
                yaw = goal_yaw + (ease - 0.5) * 0.24;
                pitch = 0.02 + ease * 0.07;
                const bell: f32 = sinRad(u * pi);
                fov = clamp(base_fov_degrees - 11.0 * bell, 52.0, 95.0);
            },
            .far_peak_overlook => {
                // Rise above the canopy and focus squarely on the distant mountain silhouette.
                const rise_m: f64 = 4.0 + _f64(ease) * 24.0;
                const advance_m: f64 = _f64(ease) * 14.0;
                eye = .{
                    self.ctx.player_pos[0] + _f64(sinRad(goal_yaw)) * advance_m,
                    self.ctx.player_pos[1] + _f64(cosRad(goal_yaw)) * advance_m,
                    self.ctx.player_pos[2] + rise_m,
                };
                const dist_h: f32 = @max(@sqrt(dx_goal * dx_goal + dy_goal * dy_goal), 20.0);
                const dz_goal: f32 = @floatCast(self.ctx.goal_pos[2] - eye[2]);
                yaw = goal_yaw;
                pitch = clamp(atan2Rad(dz_goal, dist_h), -0.35, 0.45);
                const bell: f32 = sinRad(u * pi);
                fov = clamp(base_fov_degrees - 15.0 * bell, 48.0, 95.0);
            },
            .summit_orbit => {
                // Slow triumphant 360-degree panorama above the far summit.
                const orbit_angle: f32 = self.ctx.player_yaw + ease * (1.35 * pi);
                const radius_m: f64 = 7.5 + _f64(ease) * 6.0;
                const rise_m: f64 = 3.5 + _f64(ease) * 9.0;
                eye = .{
                    self.ctx.player_pos[0] - _f64(sinRad(orbit_angle)) * radius_m,
                    self.ctx.player_pos[1] - _f64(cosRad(orbit_angle)) * radius_m,
                    self.ctx.player_pos[2] + rise_m,
                };
                yaw = orbit_angle;
                pitch = -0.14;
                fov = clamp(base_fov_degrees - 8.0 * sinRad(u * pi), 55.0, 95.0);
            },
            .none => return null,
        }

        const basis: camera.CameraBasis = camera.basisFromAngles(yaw, pitch);
        return .{
            .camera_frame = .{
                .eye_world = eye,
                .anchor_world = eye,
                .look_dir = basis.forward,
                .right_dir = basis.right,
                .up_dir = basis.up,
                .yaw_rad = yaw,
                .pitch_rad = pitch,
                .distance_m = 0.0,
                .outline_alpha = 0.0,
                .aim_ray = .{
                    .origin_world = eye,
                    .direction = basis.forward,
                    .start_from_eye_m = 0.0,
                    .max_reach_m = 0.0,
                },
            },
            .fov_degrees = fov,
        };
    }

    /// Compute 2D foreground overlay state (title splash, letterbox bars, captions, hold-to-skip bar).
    pub fn overlay(self: *const EventDirector) CutsceneOverlay {
        if (self.mode == .idle) {
            return .{};
        }
        const spec: EventSpec = eventSpec(self.active_event);
        const skip_frac: f32 = if (self.skip_hold_s > 0.04) clamp01(self.skip_hold_s / skip_hold_duration_s) else 0.0;

        switch (self.mode) {
            .idle => return .{},
            .title_splash => {
                // Smooth cinematic title splash: 0.9 s fade-in, 3.3 s hold, 1.4 s fade-out.
                const fade_in: f32 = clamp01(self.elapsed_s / 0.90);
                const remain: f32 = @max(0.0, self.duration_s - self.elapsed_s);
                const fade_out: f32 = clamp01(remain / 1.40);
                return .{
                    .title_text = spec.title,
                    .subtitle_text = spec.subtitle,
                    .title_alpha = fade_in * fade_out,
                    .can_skip = false,
                };
            },
            .world_omen => {
                const fade_in: f32 = clamp01(self.elapsed_s / 0.70);
                const remain: f32 = @max(0.0, self.duration_s - self.elapsed_s);
                const fade_out: f32 = clamp01(remain / 1.00);
                return .{
                    .caption_text = spec.caption,
                    .caption_alpha = fade_in * fade_out,
                    .can_skip = false,
                };
            },
            .in_engine_camera => {
                const bar_in: f32 = clamp01(self.elapsed_s / 0.65);
                const remain: f32 = @max(0.0, self.duration_s - self.elapsed_s);
                const bar_out: f32 = clamp01(remain / 0.75);
                const bar: f32 = bar_in * bar_out;
                const cap_in: f32 = clamp01((self.elapsed_s - 0.75) / 0.65);
                const cap_out: f32 = clamp01((remain - 0.50) / 0.75);
                const title_alpha: f32 = if (spec.title.len > 0) cap_in * cap_out else 0.0;
                return .{
                    .title_text = spec.title,
                    .title_alpha = title_alpha,
                    .caption_text = spec.caption,
                    .caption_alpha = cap_in * cap_out,
                    .letterbox_frac = bar,
                    .skip_progress = skip_frac,
                    .can_skip = true,
                };
            },
            .loading_video => {
                return .{
                    .letterbox_frac = clamp01(self.elapsed_s / 0.35),
                    .skip_progress = skip_frac,
                    .can_skip = true,
                    .loading_clip = true,
                };
            },
            .playing_video => {
                const fade_in: f32 = clamp01(self.elapsed_s / 0.50);
                const fade_out: f32 = if (self.video_finished) clamp01(1.0 - self.video_fade_out_s / 0.45) else 1.0;
                const cap_alpha: f32 = if (self.elapsed_s >= 0.8 and self.elapsed_s <= 5.5)
                    clamp01((self.elapsed_s - 0.8) / 0.6) * clamp01((5.5 - self.elapsed_s) / 0.8) * fade_out
                else
                    0.0;
                return .{
                    .caption_text = spec.caption,
                    .caption_alpha = cap_alpha,
                    .letterbox_frac = fade_in * fade_out,
                    .skip_progress = skip_frac,
                    .can_skip = true,
                };
            },
        }
    }
};

// ============================================================================
// Pure-Zig Unit Tests
// ============================================================================

test "EventDirector clearing title splash is non-blocking and completes cleanly" {
    var director: EventDirector = .{};
    defer director.deinit(testing_allocator, null);

    director.start(testing_allocator, null, null, null, .clearing_mountain_reveal_splash, .{}, 1.0);
    try expect(director.isActive());
    try expect(!director.isBlocking());
    try expect(!director.freezeWorldSim(false));
    try expect(!director.freezeWorldSim(true));
    try expectApproxEqAbs(@as(f32, 1.0), director.audioDuckScale(), 1e-4);

    for (0..10) |_| {
        director.step(testing_allocator, null, null, 0.2, false, 1.0);
    }
    const ov: CutsceneOverlay = director.overlay();
    try expectEqual(@as(f32, 1.0), ov.title_alpha);
    try expect(eql(u8, ov.title_text, "OUTFIRST TRAILS"));
    try expect(!ov.can_skip);

    for (0..22) |_| {
        director.step(testing_allocator, null, null, 0.2, false, 1.0);
    }
    try expect(!director.isActive());
}

test "EventDirector D4=A freezes solo, keeps co-op live, and hold-to-skip cancels at 1.2s" {
    var director: EventDirector = .{};
    defer director.deinit(testing_allocator, null);

    director.start(testing_allocator, null, null, null, .first_dawn_horizon_pan, .{
        .player_pos = .{ 10.0, 20.0, 45.0 },
        .clearing_pos = .{ 12.0, 24.0, 45.0 },
        .goal_pos = .{ 800.0, 1400.0, 160.0 },
        .goal_valid = true,
    }, 1.0);
    try expect(director.isBlocking());
    try expect(director.freezeWorldSim(false));
    try expect(!director.freezeWorldSim(true));
    try expect(director.audioDuckScale() < 0.5);

    director.step(testing_allocator, null, null, 0.5, false, 1.0);
    const cam: LocalViewOverride = director.localViewOverride(75.0) orelse return error.TestUnexpectedResult;
    try expect(cam.fov_degrees <= 75.0);
    try expect(cam.camera_frame.eye_world[2] > 47.0);

    // Hold skip for 0.6 s -> halfway progress bar, still playing.
    director.step(testing_allocator, null, null, 0.25, true, 1.0);
    director.step(testing_allocator, null, null, 0.25, true, 1.0);
    director.step(testing_allocator, null, null, 0.10, true, 1.0);
    try expect(director.isActive());
    try expectApproxEqAbs(@as(f32, 0.5), director.overlay().skip_progress, 0.05);

    // Hold another 0.65 s -> passes 1.2 s threshold and exits cleanly.
    director.step(testing_allocator, null, null, 0.25, true, 1.0);
    director.step(testing_allocator, null, null, 0.25, true, 1.0);
    director.step(testing_allocator, null, null, 0.20, true, 1.0);
    try expect(!director.isActive());
}

test "EventDirector offline video clip falls back seamlessly to in-engine camera rail" {
    var director: EventDirector = .{};
    defer director.deinit(testing_allocator, null);

    // No disk IO passed -> `.far_peak_vision` gracefully falls back to `.far_peak_overlook`.
    director.start(testing_allocator, null, null, null, .far_peak_vision, .{
        .player_pos = .{ 0.0, 0.0, 50.0 },
        .goal_pos = .{ 0.0, 1800.0, 220.0 },
        .goal_valid = true,
    }, 1.0);
    try expect(director.isBlocking());
    try expect(director.localViewOverride(75.0) != null);
    try expect(director.currentVideoFrame() == null);
}
