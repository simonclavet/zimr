//! lint:alias video_stream
//! src/video_stream.zig - shader-free native WebM (VP8 + Vorbis) streaming decoder
//! with double/quad-buffered 1..3-frame decode-ahead, bounded PCM FIFO, and A/V
//! clock synchronization. Lives in `fast_test_roots` so host, ASan, and TSan tests
//! compile and run in seconds without pulling in GPU shaders.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectError = std.testing.expectError;
const testing_allocator = std.testing.allocator;
const ArrayList = std.ArrayList;
const zm = @import("zm");
const assert = zm.assert;
const clamp = zm.clamp;
const _f64 = zm._f64;
const codecs = @import("codecs.zig");
const host = @import("host.zig");
const assets = @import("assets");

/// Playback lifecycle shared identically between Web (`<video>`) and Native (`StreamDecoder`).
/// Numeric tags match `src/bridge.zig`'s `jsVideoState` return values.
pub const State = enum(u8) {
    idle = 0,
    loading = 1,
    playing = 2,
    paused = 3,
    ended = 4,
    failed = 5,
};

/// Media input for `z.video.Player.open` / `StreamDecoder.create`.
pub const OpenSource = union(enum) {
    /// Web: relative or absolute URL streamed by `<video>` over HTTP Range requests.
    /// Native: local filesystem path streamed incrementally in 64 KiB chunks.
    path_or_url: []const u8,
    /// In-memory `.webm` bytes. On Native, caller keeps the slice alive until `deinit()`.
    memory: []const u8,
};

pub const OpenOptions = struct {
    looping: bool = false,
    volume: f32 = 1.0,
    muted: bool = false,
    /// Enable the background decode-ahead thread on multi-threaded native hosts.
    /// Automatically ignored (falls back to synchronous decode) on headless/single-threaded builds.
    decode_threaded: bool = true,
};

pub const AudioFormat = struct {
    sample_rate: u32,
    channels: u32,
};

/// Read-only view of the currently presented planar 4:2:0 YUV frame.
/// Planes are tightly packed (`bytes_per_row == width` for Y, `chroma_width` for U and V).
pub const FrameView = struct {
    width: u32,
    height: u32,
    chroma_width: u32,
    chroma_height: u32,
    pts_ns: u64,
    serial: u64,
    y: []const u8,
    u: []const u8,
    v: []const u8,
};

pub const StreamDecoder = struct {
    const slot_count: usize = 4;
    /// Keep at least ~340 ms of decoded 48 kHz Vorbis PCM ready for the audio ring.
    const target_audio_frames: usize = 16384;
    /// Hard memory cap on buffered PCM (~4 s stereo at 48 kHz = 1.5 MiB) for unusual muxes.
    const max_pcm_samples: usize = 4 * 48000 * 2;
    /// Maximum audio packets decoded in a single synchronous pump call when no video exists.
    const max_sync_audio_packets: usize = 16;

    const SlotState = enum(u8) {
        free,
        writing,
        ready,
        presented,
    };

    const VideoSlot = struct {
        width: u32 = 0,
        height: u32 = 0,
        chroma_width: u32 = 0,
        chroma_height: u32 = 0,
        pts_ns: u64 = 0,
        y: []u8 = &.{},
        u: []u8 = &.{},
        v: []u8 = &.{},

        fn ensureSize(
            self: *VideoSlot,
            gpa: Allocator,
            width: u32,
            height: u32,
        ) Allocator.Error!void {
            const cw: u32 = (width + 1) / 2;
            const ch: u32 = (height + 1) / 2;
            const y_len: usize = @as(usize, width) * @as(usize, height);
            const c_len: usize = @as(usize, cw) * @as(usize, ch);
            if (self.y.len != y_len) {
                const new_y: []u8 = try gpa.alloc(u8, y_len);
                gpa.free(self.y);
                self.y = new_y;
            }
            if (self.u.len != c_len) {
                const new_u: []u8 = try gpa.alloc(u8, c_len);
                gpa.free(self.u);
                self.u = new_u;
            }
            if (self.v.len != c_len) {
                const new_v: []u8 = try gpa.alloc(u8, c_len);
                gpa.free(self.v);
                self.v = new_v;
            }
            self.width = width;
            self.height = height;
            self.chroma_width = cw;
            self.chroma_height = ch;
        }

        fn copyFromVp8(
            self: *VideoSlot,
            gpa: Allocator,
            view: codecs.vp8.Frame.View,
            pts_ns: u64,
        ) Allocator.Error!void {
            try self.ensureSize(gpa, view.width, view.height);
            copyPlane(self.y, view.planes[0], self.width, self.height, view.strides[0]);
            copyPlane(self.u, view.planes[1], self.chroma_width, self.chroma_height, view.strides[1]);
            copyPlane(self.v, view.planes[2], self.chroma_width, self.chroma_height, view.strides[2]);
            self.pts_ns = pts_ns;
        }

        fn deinit(self: *VideoSlot, gpa: Allocator) void {
            gpa.free(self.y);
            gpa.free(self.u);
            gpa.free(self.v);
            self.* = .{};
        }
    };

    const PcmFifo = struct {
        buf: []f32 = &.{},
        head: usize = 0,
        len: usize = 0,

        fn deinit(self: *PcmFifo, gpa: Allocator) void {
            gpa.free(self.buf);
            self.* = .{};
        }

        fn clear(self: *PcmFifo) void {
            self.head = 0;
            self.len = 0;
        }

        fn frameCount(self: *const PcmFifo, channels: u32) usize {
            if (channels == 0) {
                return 0;
            }
            return self.len / channels;
        }

        fn push(
            self: *PcmFifo,
            gpa: Allocator,
            samples: []const f32,
        ) Allocator.Error!void {
            if (samples.len == 0) {
                return;
            }
            const needed: usize = self.len + samples.len;
            if (needed > self.buf.len) {
                var new_cap: usize = if (self.buf.len == 0) 65536 else self.buf.len * 2;
                while (new_cap < needed) {
                    new_cap *= 2;
                }
                if (new_cap > max_pcm_samples and needed <= max_pcm_samples) {
                    new_cap = max_pcm_samples;
                }
                if (needed > max_pcm_samples) {
                    // Drop oldest samples only if a pathological stream exceeds 4 s of buffered audio.
                    const keep: usize = max_pcm_samples -| samples.len;
                    const drop: usize = self.len -| keep;
                    if (drop > 0 and self.buf.len > 0) {
                        self.head = (self.head + drop) % self.buf.len;
                        self.len -= drop;
                    }
                    if (samples.len > max_pcm_samples) {
                        return;
                    }
                    new_cap = max_pcm_samples;
                }
                if (new_cap > self.buf.len) {
                    const grown: []f32 = try gpa.alloc(f32, new_cap);
                    if (self.len > 0) {
                        const first: usize = @min(self.len, self.buf.len - self.head);
                        @memcpy(grown[0..first], self.buf[self.head..][0..first]);
                        const second: usize = self.len - first;
                        if (second > 0) {
                            @memcpy(grown[first..][0..second], self.buf[0..second]);
                        }
                    }
                    gpa.free(self.buf);
                    self.buf = grown;
                    self.head = 0;
                }
            }
            const cap: usize = self.buf.len;
            const tail: usize = (self.head + self.len) % cap;
            const first: usize = @min(samples.len, cap - tail);
            @memcpy(self.buf[tail..][0..first], samples[0..first]);
            const second: usize = samples.len - first;
            if (second > 0) {
                @memcpy(self.buf[0..second], samples[first..][0..second]);
            }
            self.len += samples.len;
        }

        fn pop(self: *PcmFifo, out: []f32, channels: u32) usize {
            if (channels == 0 or self.len == 0 or out.len < channels) {
                return 0;
            }
            const max_frames: usize = @min(out.len / channels, self.len / channels);
            const sample_count: usize = max_frames * channels;
            if (sample_count == 0) {
                return 0;
            }
            const cap: usize = self.buf.len;
            const first: usize = @min(sample_count, cap - self.head);
            @memcpy(out[0..first], self.buf[self.head..][0..first]);
            const second: usize = sample_count - first;
            if (second > 0) {
                @memcpy(out[first..][0..second], self.buf[0..second]);
            }
            self.head = (self.head + sample_count) % cap;
            self.len -= sample_count;
            return max_frames;
        }
    };

    gpa: Allocator,
    io_threaded: Io.Threaded,
    file: ?Io.File = null,

    // Immutable metadata from WebM headers.
    video_width: u32 = 0,
    video_height: u32 = 0,
    has_video: bool = false,
    has_audio: bool = false,
    audio_sample_rate: u32 = 0,
    audio_channels: u32 = 0,
    duration_s: f64 = 0.0,

    // Decode-side ownership (worker thread when threaded, main thread when synchronous).
    reader: codecs.webm.Reader,
    vp8_dec: codecs.vp8.Decoder,
    vorbis_dec: ?codecs.audio.vorbis.Decoder = null,
    audio_scratch: [4096]f32 = undefined,

    // Shared mailbox guarded by `mutex` / `cond`.
    mutex: Io.Mutex = .init,
    cond: Io.Condition = .init,
    slots: [slot_count]VideoSlot = @splat(.{}),
    slot_states: [slot_count]SlotState = @splat(.free),
    ready_queue: [slot_count]u8 = @splat(0),
    ready_head: usize = 0,
    ready_len: usize = 0,
    presented_slot: ?u8 = null,
    eof: bool = false,
    decode_failed: bool = false,
    stop_requested: bool = false,
    rewind_requested: bool = false,
    pcm_fifo: PcmFifo = .{},

    // Main-thread playback state (never accessed by worker thread).
    state: State = .loading,
    looping: bool = false,
    clock_s: f64 = 0.0,
    last_audio_clock_s: f64 = 0.0,
    last_presented_pts_s: f64 = 0.0,
    presented_serial: u64 = 0,
    has_presented_frame: bool = false,
    is_threaded: bool = false,
    worker_thread: ?std.Thread = null,

    pub const Error = codecs.webm.Error || codecs.audio.vorbis.SetupError || error{
        UnsupportedFormat,
        OpenFailed,
    };

    /// Heap-allocates a streaming decoder so owning structs (`z.video.Player`) can move freely
    /// by value without invalidating the background worker thread's pointer.
    pub fn create(
        gpa: Allocator,
        source: OpenSource,
        options: OpenOptions,
    ) Error!*StreamDecoder {
        const self: *StreamDecoder = try gpa.create(StreamDecoder);
        errdefer gpa.destroy(self);

        self.* = .{
            .gpa = gpa,
            .io_threaded = Io.Threaded.init(gpa, .{}),
            .reader = undefined,
            .vp8_dec = codecs.vp8.Decoder.init(gpa, .{}),
            .looping = options.looping,
        };
        errdefer self.io_threaded.deinit();
        errdefer self.vp8_dec.deinit();

        const io: Io = self.io_threaded.io();
        switch (source) {
            .path_or_url => |path| {
                const opened: Io.File = Io.Dir.cwd().openFile(io, path, .{}) catch return error.OpenFailed;
                self.file = opened;
                errdefer {
                    opened.close(io);
                    self.file = null;
                }
                self.reader = try codecs.webm.Reader.initFile(gpa, io, opened);
            },
            .memory => |bytes| {
                self.reader = try codecs.webm.Reader.initMemory(gpa, bytes);
            },
        }
        errdefer self.reader.deinit();

        if (self.reader.video_track) |vt| {
            self.has_video = true;
            self.video_width = vt.width;
            self.video_height = vt.height;
        }
        if (self.reader.audio_track) |at| {
            if (at.codec_private.len > 0) {
                self.vorbis_dec = try codecs.audio.vorbis.Decoder.initFromWebmCodecPrivate(gpa, at.codec_private);
                self.has_audio = true;
                self.audio_sample_rate = self.vorbis_dec.?.headers.identification.sample_rate;
                self.audio_channels = self.vorbis_dec.?.headers.identification.channels;
            }
        }
        errdefer if (self.vorbis_dec) |*dec| dec.deinit();

        if (!self.has_video and !self.has_audio) {
            return error.UnsupportedFormat;
        }
        self.duration_s = self.reader.durationSeconds();

        const allow_thread: bool = comptime !builtin.single_threaded and !host.is_browser and host.kind != .headless;
        if (allow_thread and options.decode_threaded) {
            self.is_threaded = true;
            self.worker_thread = std.Thread.spawn(.{}, workerMain, .{self}) catch blk: {
                self.is_threaded = false;
                break :blk null;
            };
        }

        // Prime initial frame synchronously when running without a worker thread so the first
        // frame is ready immediately after `open()`.
        if (!self.is_threaded) {
            self.pumpSync();
        }
        return self;
    }

    pub fn destroy(self: *StreamDecoder) void {
        const gpa: Allocator = self.gpa;
        const io: Io = self.io_threaded.io();
        if (self.worker_thread) |thread| {
            self.mutex.lockUncancelable(io);
            self.stop_requested = true;
            self.cond.broadcast(io);
            self.mutex.unlock(io);
            thread.join();
            self.worker_thread = null;
        }
        if (self.vorbis_dec) |*dec| {
            dec.deinit();
        }
        self.vp8_dec.deinit();
        self.reader.deinit();
        if (self.file) |f| {
            f.close(io);
        }
        for (&self.slots) |*slot| {
            slot.deinit(gpa);
        }
        self.pcm_fifo.deinit(gpa);
        self.io_threaded.deinit();
        gpa.destroy(self);
    }

    pub fn audioFormat(self: *const StreamDecoder) ?AudioFormat {
        if (!self.has_audio) {
            return null;
        }
        return .{
            .sample_rate = self.audio_sample_rate,
            .channels = self.audio_channels,
        };
    }

    pub fn dimensions(self: *const StreamDecoder) [2]u32 {
        if (self.presented_slot) |idx| {
            const s: *const VideoSlot = &self.slots[idx];
            if (s.width > 0 and s.height > 0) {
                return .{ s.width, s.height };
            }
        }
        return .{ self.video_width, self.video_height };
    }

    pub fn currentFrame(self: *const StreamDecoder) ?FrameView {
        const idx: u8 = self.presented_slot orelse return null;
        const s: *const VideoSlot = &self.slots[idx];
        if (s.width == 0 or s.height == 0) {
            return null;
        }
        return .{
            .width = s.width,
            .height = s.height,
            .chroma_width = s.chroma_width,
            .chroma_height = s.chroma_height,
            .pts_ns = s.pts_ns,
            .serial = self.presented_serial,
            .y = s.y,
            .u = s.u,
            .v = s.v,
        };
    }

    pub fn pause(self: *StreamDecoder) void {
        if (self.state == .playing or self.state == .loading) {
            self.state = .paused;
        }
    }

    pub fn resumePlay(self: *StreamDecoder) void {
        if (self.state == .paused) {
            self.state = if (self.has_presented_frame or !self.has_video) .playing else .loading;
        } else if (self.state == .ended) {
            self.rewind();
        }
    }

    pub fn setLooping(self: *StreamDecoder, looping: bool) void {
        self.looping = looping;
    }

    /// Resets playback back to byte 0 / first cluster cleanly (blocking briefly for worker handoff if threaded).
    pub fn rewind(self: *StreamDecoder) void {
        const io: Io = self.io_threaded.io();
        if (self.is_threaded) {
            self.mutex.lockUncancelable(io);
            self.rewind_requested = true;
            self.cond.broadcast(io);
            while (self.rewind_requested and !self.stop_requested) {
                self.cond.waitUncancelable(io, &self.mutex);
            }
            self.releasePresentedLocked();
            self.mutex.unlock(io);
        } else {
            self.resetDecodeStateSync();
            self.releasePresentedLocked();
        }
        self.clock_s = 0.0;
        self.last_audio_clock_s = 0.0;
        self.last_presented_pts_s = 0.0;
        self.has_presented_frame = false;
        self.state = .loading;
        if (!self.is_threaded) {
            self.pumpSync();
        }
    }

    /// Drains interleaved `f32` PCM frames decoded from the Vorbis track into `out`.
    /// Returns the number of audio frames written (`samples_written / channels`).
    pub fn drainAudio(self: *StreamDecoder, out: []f32) usize {
        if (!self.has_audio) {
            return 0;
        }
        const io: Io = self.io_threaded.io();
        if (!self.is_threaded) {
            self.pumpSync();
        }
        self.mutex.lockUncancelable(io);
        const frames: usize = self.pcm_fifo.pop(out, self.audio_channels);
        if (self.pcm_fifo.frameCount(self.audio_channels) < target_audio_frames / 2) {
            self.cond.signal(io);
        }
        self.mutex.unlock(io);
        return frames;
    }

    /// Advances the presentation clock and promotes any due decoded frame into `currentFrame()`.
    /// `audio_played_frames` (when non-null) supplies the audio mixer's played frame count as the master clock.
    /// Returns whether the stream looped back to the beginning on this tick (caller should reset its audio stream).
    pub fn advance(
        self: *StreamDecoder,
        dt_s: f64,
        audio_played_frames: ?u64,
    ) bool {
        if (self.state == .paused or self.state == .ended or self.state == .failed or self.state == .idle) {
            return false;
        }

        const clamped_dt: f64 = clamp(dt_s, 0.0, 0.1);
        if (self.state == .playing) {
            if (audio_played_frames) |played| {
                if (self.audio_sample_rate > 0) {
                    const audio_s: f64 = _f64(played) / _f64(self.audio_sample_rate);
                    if (audio_s > self.last_audio_clock_s) {
                        self.last_audio_clock_s = audio_s;
                        self.clock_s = audio_s;
                    } else {
                        // Audio finished or stalled while video tail remains: continue smoothly by dt.
                        self.clock_s += clamped_dt;
                    }
                } else {
                    self.clock_s += clamped_dt;
                }
            } else {
                self.clock_s += clamped_dt;
            }
        }

        const io: Io = self.io_threaded.io();
        var sync_pumps: usize = 0;
        while (true) {
            if (!self.is_threaded) {
                self.pumpSync();
            }

            self.mutex.lockUncancelable(io);
            const failed: bool = self.decode_failed;
            const eof_now: bool = self.eof;
            const pcm_empty: bool = self.pcm_fifo.len == 0;
            var promoted: bool = false;

            if (self.has_video) {
                const clock_ns: u64 = @round(@max(self.clock_s, 0.0) * 1.0e9);
                while (self.ready_len > 0) {
                    const next_idx: u8 = self.ready_queue[self.ready_head];
                    const next_pts: u64 = self.slots[next_idx].pts_ns;
                    const due: bool = !self.has_presented_frame or next_pts <= clock_ns;
                    if (!due) {
                        break;
                    }
                    self.ready_head = (self.ready_head + 1) % slot_count;
                    self.ready_len -= 1;
                    if (self.presented_slot) |old_idx| {
                        self.slot_states[old_idx] = .free;
                    }
                    self.presented_slot = next_idx;
                    self.slot_states[next_idx] = .presented;
                    self.has_presented_frame = true;
                    self.presented_serial += 1;
                    self.last_presented_pts_s = _f64(next_pts) * 1.0e-9;
                    promoted = true;
                }
                if (promoted) {
                    self.cond.signal(io);
                }
            }
            const ready_empty: bool = self.ready_len == 0;
            self.mutex.unlock(io);

            if (failed) {
                self.state = .failed;
                return false;
            }
            if (self.state == .loading) {
                if (self.has_presented_frame or (!self.has_video and (!pcm_empty or eof_now))) {
                    self.state = .playing;
                }
            }

            // In synchronous mode, allow catching up across a few overdue frames per tick.
            if (!self.is_threaded and promoted and !eof_now and sync_pumps < 6) {
                sync_pumps += 1;
                continue;
            }

            if (eof_now and ready_empty and pcm_empty) {
                const end_time_s: f64 = if (self.duration_s > self.last_presented_pts_s)
                    self.duration_s
                else if (self.has_video)
                    self.last_presented_pts_s + (1.0 / 30.0)
                else
                    self.clock_s;
                if (self.clock_s >= end_time_s or !self.has_video) {
                    if (self.looping) {
                        self.rewind();
                        return true;
                    }
                    self.state = .ended;
                }
            }
            return false;
        }
    }

    fn releasePresentedLocked(self: *StreamDecoder) void {
        if (self.presented_slot) |old_idx| {
            self.slot_states[old_idx] = .free;
            self.presented_slot = null;
        }
    }

    fn resetDecodeStateSync(self: *StreamDecoder) void {
        self.reader.rewind() catch {
            self.decode_failed = true;
            return;
        };
        self.vp8_dec.reset();
        if (self.vorbis_dec) |*dec| {
            dec.resetOverlap();
        }
        for (0..slot_count) |i| {
            if (self.slot_states[i] == .ready) {
                self.slot_states[i] = .free;
            }
        }
        self.ready_head = 0;
        self.ready_len = 0;
        self.pcm_fifo.clear();
        self.eof = false;
        self.decode_failed = false;
    }

    fn findFreeSlotLocked(self: *const StreamDecoder) ?u8 {
        for (0..slot_count) |i| {
            if (self.slot_states[i] == .free) {
                return @intCast(i);
            }
        }
        return null;
    }

    fn pushReadyLocked(self: *StreamDecoder, idx: u8) void {
        assert(self.ready_len < slot_count, @src());
        const tail: usize = (self.ready_head + self.ready_len) % slot_count;
        self.ready_queue[tail] = idx;
        self.ready_len += 1;
        self.slot_states[idx] = .ready;
    }

    /// Synchronous single-step pump: fills up to one decoded video frame (plus interleaved audio)
    /// when free slots or audio headroom exist.
    fn pumpSync(self: *StreamDecoder) void {
        if (self.eof or self.decode_failed) {
            return;
        }
        const need_video: bool = self.has_video and self.ready_len == 0;
        const need_audio: bool = self.has_audio and self.pcm_fifo.frameCount(self.audio_channels) < target_audio_frames;
        if (!need_video and !need_audio) {
            return;
        }
        const slot_idx: ?u8 = if (self.has_video) self.findFreeSlotLocked() else null;
        if (self.has_video and slot_idx == null) {
            return;
        }
        if (slot_idx) |idx| {
            self.slot_states[idx] = .writing;
        }
        self.decodeUntilFrameOrAudio(slot_idx, max_sync_audio_packets);
    }

    fn workerMain(self: *StreamDecoder) void {
        const io: Io = self.io_threaded.io();
        while (true) {
            self.mutex.lockUncancelable(io);
            if (self.stop_requested) {
                self.mutex.unlock(io);
                return;
            }
            if (self.rewind_requested) {
                self.mutex.unlock(io);
                const rewind_ok: bool = blk: {
                    self.reader.rewind() catch break :blk false;
                    self.vp8_dec.reset();
                    if (self.vorbis_dec) |*dec| {
                        dec.resetOverlap();
                    }
                    break :blk true;
                };
                self.mutex.lockUncancelable(io);
                for (0..slot_count) |i| {
                    if (self.slot_states[i] == .ready) {
                        self.slot_states[i] = .free;
                    }
                }
                self.ready_head = 0;
                self.ready_len = 0;
                self.pcm_fifo.clear();
                self.eof = false;
                self.decode_failed = !rewind_ok;
                self.rewind_requested = false;
                self.cond.broadcast(io);
                self.mutex.unlock(io);
                continue;
            }

            const slot_idx: ?u8 = if (self.has_video) self.findFreeSlotLocked() else null;
            const want_video: bool = self.has_video and slot_idx != null;
            const want_audio: bool = self.has_audio and
                self.pcm_fifo.frameCount(self.audio_channels) < target_audio_frames and
                (!self.has_video or slot_idx != null);

            if (self.eof or self.decode_failed or (!want_video and !want_audio)) {
                self.cond.waitUncancelable(io, &self.mutex);
                self.mutex.unlock(io);
                continue;
            }
            if (slot_idx) |idx| {
                self.slot_states[idx] = .writing;
            }
            self.mutex.unlock(io);

            self.decodeUntilFrameOrAudio(slot_idx, 64);
        }
    }

    /// Reads packets from `self.reader` (owned exclusively by the decode side) until either:
    /// - one visible VP8 frame is decoded into `slot_idx`,
    /// - `audio_packet_budget` audio packets were decoded (when video is absent),
    /// - EOF or an unrecoverable error occurs, or
    /// - stop/rewind is requested.
    fn decodeUntilFrameOrAudio(
        self: *StreamDecoder,
        slot_idx: ?u8,
        audio_packet_budget: usize,
    ) void {
        const io: Io = self.io_threaded.io();
        var audio_packets_done: usize = 0;
        var produced_video: bool = false;
        var hit_eof: bool = false;
        var hit_error: bool = false;

        while (true) {
            if (self.is_threaded) {
                self.mutex.lockUncancelable(io);
                const abort_now: bool = self.stop_requested or self.rewind_requested;
                self.mutex.unlock(io);
                if (abort_now) {
                    break;
                }
            }

            const pkt_opt: ?codecs.webm.Packet = self.reader.nextPacket() catch {
                hit_error = true;
                break;
            };
            const pkt: codecs.webm.Packet = pkt_opt orelse {
                hit_eof = true;
                break;
            };

            if (pkt.kind == .audio) {
                if (self.vorbis_dec) |*vdec| {
                    _ = vdec.pushPacket(pkt.bytes);
                    while (true) {
                        const got: usize = vdec.drainFrames(&self.audio_scratch);
                        if (got == 0) {
                            break;
                        }
                        const samples: []const f32 = self.audio_scratch[0 .. got * self.audio_channels];
                        self.mutex.lockUncancelable(io);
                        self.pcm_fifo.push(self.gpa, samples) catch {
                            hit_error = true;
                        };
                        self.mutex.unlock(io);
                        if (hit_error) {
                            break;
                        }
                    }
                    if (hit_error) {
                        break;
                    }
                }
                audio_packets_done += 1;
                if (!self.has_video and audio_packets_done >= audio_packet_budget) {
                    break;
                }
                continue;
            }

            if (pkt.kind == .video) {
                const idx: u8 = slot_idx orelse continue;
                const view_opt: ?codecs.vp8.Frame.View = self.vp8_dec.decode(pkt.bytes) catch {
                    hit_error = true;
                    break;
                };
                // Hidden altref frames return null (`show_frame == 0`): keep reading for next visible frame.
                const view: codecs.vp8.Frame.View = view_opt orelse continue;
                self.slots[idx].copyFromVp8(self.gpa, view, pkt.pts_ns) catch {
                    hit_error = true;
                    break;
                };
                produced_video = true;
                break;
            }
        }

        self.mutex.lockUncancelable(io);
        if (slot_idx) |idx| {
            if (produced_video and !self.stop_requested and !self.rewind_requested) {
                self.pushReadyLocked(idx);
            } else {
                self.slot_states[idx] = .free;
            }
        }
        if (hit_eof and !self.rewind_requested) {
            self.eof = true;
        }
        if (hit_error and !self.rewind_requested) {
            self.decode_failed = true;
        }
        self.cond.broadcast(io);
        self.mutex.unlock(io);
    }

    fn copyPlane(
        dst: []u8,
        src: []const u8,
        width: u32,
        height: u32,
        src_stride: u32,
    ) void {
        const w: usize = width;
        const h: usize = height;
        const stride: usize = src_stride;
        for (0..h) |row| {
            @memcpy(dst[row * w ..][0..w], src[row * stride ..][0..w]);
        }
    }

    // ---- Unit tests (sync, threaded / TSan, file streaming, looping, rewind, corrupt safety) ----

    /// Minimal valid 16x16 VP8 keyframe (RFC 6386 DC-only macroblock, gray Y=128, U=128, V=128).
    /// Generated from valid VP8 uncompressed chunk + empty boolean partition.
    fn makeTestWebm(gpa: Allocator, frame_count: usize) ![]u8 {
        // Use a real minimal valid 16x16 VP8 keyframe verified by codecs.vp8.Decoder.
        const vp8_keyframe = [_]u8{
            0x90, 0x00, 0x00, 0x9d, 0x01, 0x2a, 0x10, 0x00,
            0x10, 0x00, 0x00, 0x47, 0x08, 0x85, 0x85, 0x88,
            0x85, 0x84, 0x88, 0x02, 0x02, 0x00, 0x0c, 0x0d,
            0x60, 0x00, 0xfe, 0xff, 0xab, 0x50, 0x80,
        };

        const ogg_bytes: []const u8 = assets.vorbis_stereo_48000_high.bytes();
        var ogg_reader: codecs.audio.ogg.PacketReader = .init(gpa, ogg_bytes);
        defer ogg_reader.deinit();
        const hdr_id: []u8 = try gpa.dupe(u8, (try ogg_reader.next()).?.bytes);
        defer gpa.free(hdr_id);
        const hdr_comment: []u8 = try gpa.dupe(u8, (try ogg_reader.next()).?.bytes);
        defer gpa.free(hdr_comment);
        const hdr_setup: []u8 = try gpa.dupe(u8, (try ogg_reader.next()).?.bytes);
        defer gpa.free(hdr_setup);

        var v_frames: ArrayList(codecs.webm.Muxer.VideoFrame) = .empty;
        defer v_frames.deinit(gpa);
        var a_frames: ArrayList(codecs.webm.Muxer.AudioFrame) = .empty;
        defer {
            for (a_frames.items) |af| {
                gpa.free(af.bytes);
            }
            a_frames.deinit(gpa);
        }

        // Interleave video keyframes (33 ms apart) with real Vorbis audio packets.
        var v_idx: usize = 0;
        var a_idx: usize = 0;
        while (v_idx < frame_count) : (v_idx += 1) {
            const pts_ms: u64 = v_idx * 33;
            try v_frames.append(gpa, .{
                .pts_ms = pts_ms,
                .is_keyframe = true,
                .bytes = &vp8_keyframe,
            });
            if (a_idx < 10) {
                if (try ogg_reader.next()) |apkt| {
                    const owned: []u8 = try gpa.dupe(u8, apkt.bytes);
                    try a_frames.append(gpa, .{
                        .pts_ms = pts_ms,
                        .bytes = owned,
                    });
                    a_idx += 1;
                }
            }
        }

        return codecs.webm.Muxer.encode(gpa, .{
            .width = 16,
            .height = 16,
            .duration_ms = frame_count * 33,
            .video_frames = v_frames.items,
            .audio = .{
                .sample_rate = 48000,
                .channels = 2,
                .vorbis_headers = .{ hdr_id, hdr_comment, hdr_setup },
                .frames = a_frames.items,
            },
        });
    }

    test "video_stream: synchronous memory decode advances video frames, drains Vorbis PCM, and ends cleanly" {
        const gpa: Allocator = testing_allocator;
        const webm_bytes: []u8 = try makeTestWebm(gpa, 5);
        defer gpa.free(webm_bytes);

        const dec: *StreamDecoder = try .create(gpa, .{ .memory = webm_bytes }, .{
            .looping = false,
            .decode_threaded = false,
        });
        defer dec.destroy();

        try expectEqual([2]u32{ 16, 16 }, dec.dimensions());
        try expectEqual(AudioFormat{ .sample_rate = 48000, .channels = 2 }, dec.audioFormat().?);

        var total_audio_frames: usize = 0;
        var last_serial: u64 = 0;
        var frames_seen: usize = 0;
        var pcm_buf: [2048]f32 = undefined;

        var step: usize = 0;
        while (step < 40 and dec.state != .ended) : (step += 1) {
            _ = dec.advance(0.016, null);
            total_audio_frames += dec.drainAudio(&pcm_buf);
            if (dec.currentFrame()) |frame| {
                try expectEqual(@as(u32, 16), frame.width);
                try expectEqual(@as(u32, 16), frame.height);
                try expectEqual(@as(usize, 256), frame.y.len);
                try expectEqual(@as(usize, 64), frame.u.len);
                try expectEqual(@as(usize, 64), frame.v.len);
                if (frame.serial != last_serial) {
                    last_serial = frame.serial;
                    frames_seen += 1;
                }
            }
        }
        try expectEqual(State.ended, dec.state);
        try expect(frames_seen >= 4);
        try expect(total_audio_frames > 100);

        // Rewind brings playback back to t=0 and decodes again cleanly.
        dec.rewind();
        _ = dec.advance(0.0, null);
        try expectEqual(State.playing, dec.state);
        try expect(dec.currentFrame() != null);
    }

    test "video_stream: threaded decode-ahead, pause/resume, and looping are race-free" {
        const gpa: Allocator = testing_allocator;
        const webm_bytes: []u8 = try makeTestWebm(gpa, 6);
        defer gpa.free(webm_bytes);

        const dec: *StreamDecoder = try .create(gpa, .{ .memory = webm_bytes }, .{
            .looping = true,
            .decode_threaded = true,
        });
        defer dec.destroy();

        var pcm_buf: [2048]f32 = undefined;
        var total_audio: usize = 0;
        var loops: usize = 0;
        var frames_seen: usize = 0;
        var last_serial: u64 = 0;

        // Pace at 1 ms per iteration so the Debug worker thread decodes frames and loops at least once.
        var iter: usize = 0;
        var tested_pause: bool = false;
        while (iter < 1000 and loops < 1) : (iter += 1) {
            if (dec.advance(0.020, null)) {
                loops += 1;
            }
            total_audio += dec.drainAudio(&pcm_buf);
            if (dec.currentFrame()) |frame| {
                if (frame.serial != last_serial) {
                    last_serial = frame.serial;
                    frames_seen += 1;
                }
            }
            if (!tested_pause and frames_seen >= 1) {
                tested_pause = true;
                dec.pause();
                try expectEqual(State.paused, dec.state);
                const t_paused: f64 = dec.clock_s;
                _ = dec.advance(0.050, null);
                try expectEqual(t_paused, dec.clock_s);
                dec.resumePlay();
            }
            // lint:off catch-suppression: test pacing
            dec.io_threaded.io().sleep(.fromMilliseconds(1), .awake) catch {};
        }
        try expect(frames_seen >= 3);
        try expect(total_audio > 100);
        try expect(loops >= 1);
    }

    test "video_stream: streaming file reader decodes incrementally from disk" {
        const gpa: Allocator = testing_allocator;
        const webm_bytes: []u8 = try makeTestWebm(gpa, 4);
        defer gpa.free(webm_bytes);

        var io_threaded: Io.Threaded = .init(gpa, .{});
        defer io_threaded.deinit();
        const io: Io = io_threaded.io();

        const tmp_path: []const u8 = ".zig-cache/test_video_stream.webm";
        const file: Io.File = try Io.Dir.cwd().createFile(io, tmp_path, .{});
        // lint:off catch-suppression: best-effort cleanup of temp test file
        defer Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
        try file.writeStreamingAll(io, webm_bytes);
        file.close(io);

        const dec: *StreamDecoder = try .create(gpa, .{ .path_or_url = tmp_path }, .{
            .looping = false,
            .decode_threaded = true,
        });
        defer dec.destroy();

        var pcm_buf: [2048]f32 = undefined;
        var saw_frame: bool = false;
        var iter: usize = 0;
        while (iter < 1000 and dec.state != .ended) : (iter += 1) {
            _ = dec.advance(0.020, null);
            _ = dec.drainAudio(&pcm_buf);
            if (dec.currentFrame() != null) {
                saw_frame = true;
            }
            io.sleep(.fromMilliseconds(1), .awake) catch {}; // lint:off catch-suppression: test pacing
        }
        try expect(saw_frame);
        try expectEqual(State.ended, dec.state);
    }

    test "video_stream: missing file and corrupt bytes fail cleanly without leaking" {
        const gpa: Allocator = testing_allocator;
        try expectError(
            error.OpenFailed,
            StreamDecoder.create(gpa, .{ .path_or_url = "does_not_exist_12345.webm" }, .{}),
        );
        try expectError(
            error.TruncatedStream,
            StreamDecoder.create(gpa, .{ .memory = &.{} }, .{}),
        );
        try expectError(
            error.InvalidVint,
            StreamDecoder.create(gpa, .{ .memory = &.{ 0x00, 0x01, 0x02, 0x03 } }, .{}),
        );
        try expectError(
            error.InvalidHeader,
            StreamDecoder.create(gpa, .{ .memory = &.{ 0x80, 0x80 } }, .{}),
        );
    }

    test "video_stream: bundled sample.webm decodes all 64 animated VP8 frames and Vorbis PCM" {
        const gpa: Allocator = testing_allocator;
        const sample_bytes: []const u8 = assets.sample_webm.bytes();
        const dec: *StreamDecoder = try .create(gpa, .{ .memory = sample_bytes }, .{
            .looping = false,
            .decode_threaded = false,
        });
        defer dec.destroy();

        try expectEqual([2]u32{ 176, 144 }, dec.dimensions());
        try expectEqual(AudioFormat{ .sample_rate = 48000, .channels = 2 }, dec.audioFormat().?);
        try expect(dec.duration_s > 2.0 and dec.duration_s < 2.3);

        var pcm_buf: [4096]f32 = undefined;
        var total_audio_frames: usize = 0;
        var frames_seen: usize = 0;
        var last_serial: u64 = 0;
        var first_hash: u64 = 0;
        var last_hash: u64 = 0;

        var step: usize = 0;
        while (step < 120 and dec.state != .ended) : (step += 1) {
            _ = dec.advance(1.0 / 30.0, null);
            total_audio_frames += dec.drainAudio(&pcm_buf);
            if (dec.currentFrame()) |frame| {
                if (frame.serial != last_serial) {
                    last_serial = frame.serial;
                    frames_seen += 1;
                    var h: u64 = 14695981039346656037;
                    for (frame.y) |b| {
                        h = (h ^ b) *% 1099511628211;
                    }
                    if (frames_seen == 1) {
                        first_hash = h;
                    }
                    last_hash = h;
                }
            }
        }
        try expectEqual(State.ended, dec.state);
        try expectEqual(@as(usize, 64), frames_seen);
        try expect(first_hash != last_hash);
        try expect(total_audio_frames > 90000);
    }
};

comptime {
    _ = StreamDecoder;
}
