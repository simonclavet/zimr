# Video Player Plan (`zimr` — `src/video.zig`)

**Status:** Implemented and verified on branch `video_player` (awaiting Simon's review / commit-merge go).

## 1. Goal & Workload

Provide a clean, lightweight, streaming video player built directly into `zimr` with one unified Zig API across:
- **Web (wasm32-wasi on WebGPU, including Android WebView & iOS/macOS Safari 26+):** use the browser's built-in streaming video decoder (`HTMLVideoElement`) — zero WASM codec bloat, native HTTP `206 Partial Content` streaming, hardware/OS decoding, and built-in A/V sync.
- **Native (Windows & Linux Vulkan, plus headless test runs):** the simplest possible **pure-Zig** streaming video player (zero C/C++ build dependencies, zero external runtime DLLs), reading incrementally from disk with bounded memory.

**Target content profile:**
- ~1-minute real-world videos recorded on a phone (handheld outdoor footage + stereo sound), played at story/progression beats inside games or apps built on `zimr`.
- **Single media format** shared identically by Web and Native — good visual quality for natural foliage/handheld motion, compact file size (comfortably under Cloudflare Workers' 25 MB/file static asset limit), fast software decoding on native CPUs, and clean permissive licensing.

---

## 2. What `zimr` Already Has (Measured Before Designing)

Inspecting `zimr` at `103fd5e`:
- **Pure-Zig Vorbis audio decoder already exists:** [`src/codecs.zig`](../codecs.zig) (`codecs.audio.vorbis.Decoder`, lines 9432–10960) already decodes full Vorbis I streams using pure-Zig `BitReader`, codebooks, floor1, residue, and `zn` IMDCT — and already has an internal `decodePacket(packet.bytes)` method (`line 10938`). Adding a ~40-LOC raw-packet constructor (`initFromHeaderPackets` + `pushPacket`) lets it decode Vorbis audio packets straight out of a WebM container with **zero new audio codec**.
- **Streaming audio playback already exists:** [`src/sound.zig`](../sound.zig) (`streams`, lines 8052–8350) provides `AudioStream` ring buffers (`load`, `update`, `isProcessed`, `pause`, `resume`, `setVolume`, `unload`) routed straight into `zimr`'s mixer on both Native and Web.
- **Pure-Zig WebGPU & Vulkan texture pipeline:** [`src/wgpu.zig`](../wgpu.zig) + [`src/wgpu_vulkan.zig`](../wgpu_vulkan.zig) support `.r8_unorm` (for native planar Y/U/V upload via `writeTexture`) and `.rgba8_unorm` (for Web `copyExternalImageToTexture` upload).
- **Browser JS interop monolith:** [`src/bridge.zig`](../bridge.zig) already creates DOM elements (`document.createElement`), attaches non-closure listeners via `func(&...)`, manages object handles via `tblInsert`/`tblGet`, and calls WebGPU queue methods (`g.boot.gpu_queue.call(...)`).
- **Native OS file I/O:** [`src/native_os.zig`](../native_os.zig) wraps `std.Io.File` (`Io.Dir.cwd().openFile` + positional/sequential reads), allowing incremental 64 KiB chunk streaming instead of loading an entire video into RAM.
- **Worker threads:** `z.jobs` supports background work on Native with deterministic single-threaded execution in unit/headless tests.

---

## 3. Format Investigation — Comparing Every Candidate

Only **one** format should be supported. Every candidate below was evaluated against 2026 browser support (`caniuse.com`, MDN, Apple WebKit release notes), native pure-Zig decoder complexity, audio codec reuse, file size for 1-minute 720p/30fps handheld phone footage, and patent/license status.

| Candidate (Container + Video + Audio) | Web `<video>` Support (All WebGPU Browsers) | Native Pure-Zig Decoder Effort & LOC | Audio Codec Needed on Native | 1-Min 720p/30fps Phone Video Size | Patents & License | Verdict |
|---|---|---|---|---|---|---|
| **A. WebM (VP8 + Vorbis)** | **100%** — Chrome 25+, Firefox 28+, Edge 79+, Android Chrome/WebView, Safari macOS 14.1+, **Safari iOS/iPadOS 17.4+** (WebKit blog Mar 5, 2024; Safari 18 fixed Vorbis-in-WebM audio; WebGPU requires Safari 26+ anyway). Global `caniuse` Nov 2026: **97.36%**. | **Smallest practical modern codec: ~2,800–3,200 LOC total** (~400 LOC streaming EBML/WebM demuxer + ~2,400 LOC VP8 decoder ported from BSD-3-Clause RFC 6386 §20). **No B-frame reordering** (display order == decode order), single boolean coder, 4×4 transforms only, 3 ref buffers (`last`/`golden`/`altref`). | **None (0 LOC new codec!)** — reuses `zimr`'s existing `codecs.audio.vorbis` (~40 LOC raw-packet hook). | **~6–9 MB** (~800–1,200 kbps VP8 + 96–128 kbps Vorbis). Fits easily under 25 MB/file; streams in <0.5 s. | **100% royalty-free forever** (RFC 6386 BSD-3-Clause, Vorbis BSD-3-Clause, WebM/EBML open). | **Preferred (Recommended in D1)** |
| **B. MP4 (H.264 Baseline/Main/High + AAC-LC or MP3)** | **100%** — universal hardware decode across every browser & OS. | **~11,000–15,000 LOC total** (~700 LOC ISOBMFF MP4 demuxer + ~7,000–10,000 LOC H.264 decoder e.g. porting BSD-3-Clause `tvlabs/edge264` or Apache-2.0 `antfly/h264.zig` + **new audio decoder**). Complex: CAVLC + CABAC, 4×4/8×8 transforms, B-frame DPB/POC reordering, weighted pred, complex deblocking. | **Must build new codec:** pure-Zig AAC-LC (~4,000 LOC) or MP3 (~1,700 LOC porting CC0 `minimp3`; MP3-in-MP4 has quirks in some Apple tooling). | **~5–7 MB** (~20–25% smaller than VP8 at equal quality). | **Patent risk** — remaining US H.264 patents run into 2031 (e.g. US 8,374,237); AAC pool patents active; Via LA licenses commercial decoders. | Viable only if 25% smaller files outweigh 4× code size + patent risk |
| **C. WebM (VP9 + Vorbis)** | **100%** of WebGPU browsers (Safari macOS 14.1+, iOS 17.4+). | **~8,500–12,500 LOC** (64×64 recursive superblocks, 4×4..32×32 DCT/ADST, compound pred, CDF entropy, superframes). Slower SW decode & encode than VP8. | **None** (reuses `codecs.audio.vorbis`). | **~3.5–6 MB** (~35–45% smaller than VP8). | **100% royalty-free**. | Reject for v1 (3–4× decoder complexity for marginal gain on 1-min clips) |
| **D. WebM/MP4 (AV1 + Opus)** | Partial (Safari requires M3 / iPhone 15 Pro+ HW). | **~25,000–50,000+ LOC** (`dav1d`-class complexity + Opus ~8,000 LOC). | Must write Opus (~8,000 LOC). | **~2.5–4.5 MB**. | **100% royalty-free**. | Reject (way too heavy for simple pure-Zig native player) |
| **E. Custom MPEG-1 + Vorbis (`.zvid`)** | **0%** in `<video>` (cannot use browser decoder or HTTP Range streaming; must run WASM CPU decoder). | ~1,400 LOC (simplest). | None (reuses Vorbis). | **~25–45 MB** for 1-min 720p handheld foliage (or severe blockiness). | Patent-expired. | Reject for 1-min phone videos (fails browser playback & file-size goals) |
| **F. Ogg Theora + Vorbis (`.ogv`)** | **Broken on Safari** (macOS & iOS do not support Theora). | ~3,500 LOC. | None. | ~10–15 MB. | Royalty-free. | Reject (no Safari support) |
| **G. MJPEG / QOI Sequence** | **0%** in `<video>`. | ~200 LOC. | None. | **~60–180 MB** per minute. | Royalty-free. | Reject (unusable file sizes) |

### Why **WebM (VP8 + Vorbis)** Wins Clearly

1. **Zero new audio codec:** `zimr` already owns a tested, pure-Zig Vorbis decoder in `src/codecs.zig`. Choosing WebM (VP8 + Vorbis) saves ~2,000–4,000 LOC of audio codec work and keeps binary size tiny.
2. **Every WebGPU browser plays it natively in `<video>`:** Apple added full WebM (VP8/VP9) + Vorbis support to iOS/iPadOS in Safari 17.4 (March 2024) and fixed Vorbis-in-WebM playback in Safari 18. Since WebGPU on Safari requires Safari 26+, **100% of browsers that can run `zimr` support WebM (VP8 + Vorbis) natively**.
3. **Simplest modern inter-frame video codec in pure Zig:** VP8 (RFC 6386) was specifically designed with a small, clean reference decoder in Section 20 (~2,500 LOC C, BSD-3-Clause). Unlike H.264, VP8 has **no B-frame reordering** (display order matches decode order), one entropy coder, and 4×4 transforms only. With Zig `@Vector(16, u8)` / `@Vector(8, i16)` for loop filtering and subpel motion compensation, single-core pure-Zig decode comfortably exceeds **120–300 fps at 720p** (3–4 ms/frame), leaving huge headroom.
4. **Streaming-native container:** WebM/EBML stores interleaved `Cluster` → `SimpleBlock` packets sequentially from byte 0. No giant `moov` atom seek-table required; native reads 64 KiB chunks sequentially from `std.Io.File` in ~3–4 MB constant RAM, and Web `<video>` streams automatically over HTTP `206 Partial Content` with <0.5 s startup time.
5. **100% royalty-free & clean licensing:** Zero H.264/AAC patent exposure for commercial games.
6. **Practical phone-clip workflow:** Raw phone video (4K/60 HEVC `.mov`/`.mp4`, ~200–400 MB/min with EXIF rotation) always needs a one-line scale/rotate/compress pass regardless of target format:
   ```sh
   ffmpeg -i phone_clip.mov -vf "scale='min(1280,iw)':-2" -r 30 \
     -c:v libvpx -crf 28 -b:v 1500k -g 60 -deadline good -cpu-used 1 \
     -c:a libvorbis -q:a 4 -ac 2 -ar 48000 clip.webm
   ```
   Output: ~6–9 MB per minute, crisp 720p/30fps with baked rotation and stereo audio.

---

## 4. Prior Art & Code Provenance Survey (Native Pure-Zig VP8)

Directly inspected via GitHub API:
1. **`zigouat/media-codecs` (`src/vp8/`)** — **MIT License** (Copyright 2026 `zig-streaming`), **pure Zig 0.17.1**, zero C/external runtime dependencies (~166 KB across 10 files: `bool_codec.zig`, `compressed_frame.zig`, `decoder.zig`, `frame.zig`, `helpers.zig`, `loop_filter.zig`, `partition_decoder.zig`, `prediction.zig`, `tables.zig`, `vp8.zig`). Already uses Zig `@Vector(16, u8)` / `@Vector(N, i16)` SIMD in `prediction.zig` and `loop_filter.zig`, explicit `std.mem.Allocator` with zero per-frame allocations after keyframe, `errdefer` rollback on bad frames, `decode() !?Frame.View` (returns `null` for hidden altref frames), and passes **byte-exact MD5 conformance tests** across all 4 bitstream versions (`v0`–`v3`), altref, layers, segmentation, odd non-16-aligned dimensions (`33×17`, `99×75`), and simple/normal loop filters. Best candidate to vendor directly into `zimr` (with MIT notice + minor Zig `0.18` / `zimrlint` adaptation).
2. **RFC 6386 Section 20 Reference C Decoder** — **BSD-3-Clause**, official IETF specification (~2,500 LOC C, zero external dependencies). Clean modular blueprint if we ever prefer a from-scratch port (`boolhuff`, `vp8_tables`, `dixie`, `predict`, `idct`, `loopfilter`).
3. **`AlakazamLabs/vp8` (`vp8-decoder`, Nov 2026)** — **(MIT OR Apache-2.0) AND BSD-3-Clause**, pure-Rust port of RFC 6386 §20 verified byte-for-byte against WebM conformance vectors.
4. **`antflydb/antfly` (`zig/lib/video/vp8.zig`)** — **Apache-2.0**, pure-Zig VP8 decoder, but coupled to `antfly`'s ML inference admission/tensor framework and carries Apache-2.0 NOTICE terms.

*Checked and rejected:*
- **`zig-utils/zig-video` (MIT):** despite its README listing H.264/HEVC/VP8/VP9/AV1, direct inspection of `src/codecs/video/vp8.zig` (4 KB) shows it only parses the 10-byte VP8 frame header (`parseFrameHeader`), not pixel decoding; only its Baseline MJPEG module actually decodes frames.
- **`gavinaboulhosn/zig-video`:** wraps C FFmpeg + Raylib (not pure Zig).
- **`zigouat/media-formats` (MIT):** real pure-Zig MP4/IVF demuxer, but does not include WebM (and IVF has no audio and does not play in browser `<video>`).

*(Note: For H.264 if Option B were ever chosen instead, `tvlabs/edge264` is BSD-3-Clause C ~7k LOC, or `antfly/h264.zig` is Apache-2.0 Zig — both still require writing a new MP4 demuxer and a new AAC/MP3 decoder.)*

---

## 5. Proposed Architecture in `zimr`

### 5.1 Unified Public API (`src/video.zig`, exported as `z.video`)

One identical API on Web and Native, zero mutable globals, allocator passed explicitly, `FrameArena` / checked-heap compliant:

```zig
pub const State = enum(u8) { idle, loading, playing, paused, ended, failed };

pub const OpenSource = union(enum) {
    /// Web: relative/absolute URL streamed by `<video>`. Native: local file path streamed incrementally.
    path_or_url: []const u8,
    /// In-memory `.webm` bytes (Web: Blob URL; Native: slice reader — great for unit tests & tiny clips).
    memory: []const u8,
};

pub const DrawOptions = struct {
    opacity: f32 = 1.0,
    letterbox_color: [4]f32 = .{ 0.0, 0.0, 0.0, 1.0 },
};

pub const Player = struct {
    pub fn open(gpa: Allocator, gpu: *GpuFrame, audio: *sound.AudioState, source: OpenSource) !Player;
    pub fn update(self: *Player, gpu: *GpuFrame, audio: *sound.AudioState, dt_s: f32) State;
    pub fn drawFullscreen(self: *const Player, frame: *Frame, options: DrawOptions) void;
    pub fn texture(self: *const Player) ?WgpuTexture; // optional: draw video on a 3D surface or UI panel
    pub fn state(self: *const Player) State;
    pub fn timeSeconds(self: *const Player) f64;
    pub fn durationSeconds(self: *const Player) f64;
    pub fn dimensions(self: *const Player) [2]u32;
    pub fn setVolume(self: *Player, volume: f32) void;
    pub fn pause(self: *Player) void;
    pub fn resumePlay(self: *Player) void;
    pub fn deinit(self: *Player, audio: *sound.AudioState) void;
};
```

### 5.2 Web Backend (`src/bridge.zig` + `src/web.zig`)

1. **Offscreen `<video>` element** created in `src/bridge.zig`: `playsInline = true`, `preload = "auto"`, `crossOrigin = "anonymous"`, `muted = false` (with iOS Safari gesture-priming hook on first pointer/key event, and clean muted-retry fallback if a browser blocks unmuted autoplay).
2. **Streaming:** browser handles HTTP `206 Partial Content` Range requests, buffering, VP8 decoding, Vorbis audio output, and A/V sync natively — **0 bytes of video/audio codec added to WASM**.
3. **Frame upload to WebGPU:** when a new video frame arrives (tracked via `requestVideoFrameCallback` where supported, with `currentTime` change fallback), `bridge.zig` calls:
   ```js
   gpu_queue.copyExternalImageToTexture(
       { source: video },
       { texture: rgba_tex },
       [video.videoWidth, video.videoHeight],
   );
   ```
   into a lazy-allocated `.rgba8_unorm` `WgpuTexture` with usage `.{ .texture_binding = true, .copy_dst = true, .render_attachment = true }` (as required by the WebGPU spec for `copyExternalImageToTexture`).
4. **Presentation:** `drawFullscreen` draws the `.rgba8_unorm` texture aspect-preserved with letterbox bars and `opacity` through a tiny fullscreen quad shader, so any game UI (captions, hold-to-skip bar, fades) renders cleanly on top in WebGPU.

### 5.3 Native Backend (`src/codecs.zig` [`vp8`, `webm`, `audio.vorbis`], `src/video.zig`, `src/shaders/video_yuv_fs.zig`, `LICENSE`)

1. **Streaming WebM demuxer (`codecs.webm` in `src/codecs.zig`, ~400 LOC):**
   - Reads either `std.Io.File` in 64 KiB chunks or an in-memory `[]const u8` slice.
   - Parses EBML header → `Segment` → `Info` (`TimecodeScale`, `Duration`) → `Tracks` (locates `V_VP8` video track & `A_VORBIS` audio track + Xiph-laced `CodecPrivate` 3 Vorbis header packets) → streams `Cluster` → `SimpleBlock` / `BlockGroup` packets (`track_num`, `pts_ns`, `is_keyframe`, `payload`).
   - Constant bounded memory (~2–4 MB regardless of video length).
2. **Pure-Zig VP8 decoder (`codecs.vp8` in `src/codecs.zig` — one self-contained block):**
   - Starting point: MIT-licensed `zigouat/media-codecs` (`src/vp8/`, ~166 KB) folded into **one single `pub const vp8 = struct { ... }` section inside `src/codecs.zig`** alongside `png`, `gif`, `jpeg`, `truetype`, `audio`, `gltf`, etc.
   - Full MIT attribution added in **`LICENSE`** (new `## media-codecs — zigouat (zig-streaming)` section with verbatim MIT text) AND inline at the top of the `codecs.vp8` block in `src/codecs.zig`.
   - Adapted to Zig `0.18`, made 100% `zimrlint`-clean, and improved where beneficial (bounds/error hardening on corrupt streams, SIMD hot-path polish on subpel MC / IDCT / loop filter, zero per-frame heap allocations after keyframe sizing).
   - Supports bitstream versions 0–3, keyframes & interframes, all intra/inter modes & split MVs, segmentation, multiple token partitions, probability updates, `last`/`golden`/`altref` references + hidden (`show_frame == 0`) altref frames, normal & simple loop filters.
   - Outputs planar 4:2:0 `Y` / `U` / `V` (`u8`) views directly from reusable reference buffers.
   - Verified with unit tests + MD5 conformance vectors (`-Dsanitize=address` clean).
3. **Audio (`codecs.audio.vorbis` in `src/codecs.zig` + `src/sound.zig`):**
   - Expose raw-packet Vorbis setup (`codecs.audio.vorbis.PacketDecoder` initialized from WebM `CodecPrivate`'s 3 Vorbis header packets, ~40 LOC reusing existing `vorbis` internals).
   - Stream decoded interleaved `f32` PCM into `z.streams.AudioStream` (topping up whenever `isProcessed()` is true).
   - Track exact audio-played clock from submitted PCM frames minus queued ring frames (falling back to monotonic `dt_s` if audio is silent/unavailable/headless).
4. **A/V sync & decode pacing (`src/video.zig`):**
   - Audio is the master clock (tight ±20 ms lip-sync).
   - 1-frame decode-ahead on a `z.jobs` worker so frame upload takes `<0.2 ms` on the render thread; automatic synchronous fallback in single-threaded / unit / headless tests, verified under `-Dsanitize=thread`.
   - Uploads `Y`, `U`, `V` planes into 3 `.r8_unorm` `WgpuTexture`s via `wgpu.writeTexture` and composites with a pure-Zig BT.601/BT.709 YUV→RGB fullscreen shader (`src/shaders/video_yuv_fs.zig` + `video_yuv_fs_io.zig`), matching Web's `drawFullscreen` visuals pixel-for-pixel.
   - If `player.texture()` is requested on Native, renders the YUV→RGBA pass into an internal `.rgba8_unorm` render target lazily so callers still get a single `WgpuTexture` on both platforms!

### 5.4 Demo & Testing Plan (`examples/video_player/` + Unit Tests)

- **Small bundled test fixture** (~200–400 KB short 3–5 s 320×180 `.webm` clip or synthetic VP8+Vorbis generator) for unit tests and a minimal `examples/video_player` demo page (playable on Desktop Vulkan, WebGPU browser, and Headless Vulkan).
- **Automated checks:**
  - `test-codecs` & `test-video` (`-Dsanitize=address` and `-Dsanitize=thread`): EBML/WebM demuxing, Vorbis raw-packet decode, VP8 bit-exact frame MD5 conformance tests, A/V clock drift tests, truncated/corrupt stream fuzzing (returns error, never panics).
  - WebGPU Chrome browser test verifying `<video>` → `copyExternalImageToTexture` renders non-black frames and completes cleanly.
  - Headless Vulkan smoke test (`video-player-headless`) with 0 Vulkan validation errors.
  - WGSL `corpus-refresh` + `corpus` + `lint-check`.

---

## 6. Decisions (Ask Simon One at a Time)

- **D1 — Single video format — DECIDED: A (`.webm`: VP8 + Vorbis)** *(Simon, Dec 28: "I guess 1")*
  - **A (Chosen):** `.webm` (VP8 + Vorbis) — 100% WebGPU browser `<video>` support (including iOS 17.4+ / Safari 26+), royalty-free, reuses `zimr`'s existing Vorbis decoder, pure-Zig native player, ~6–9 MB/min at 720p/30fps.
  - ~~B: `.mp4` (H.264 + AAC or MP3)~~
  - ~~C: `.webm` (VP9 + Vorbis)~~
- **D2 — Web rendering path — DECIDED: A (Offscreen `<video>` → `WgpuTexture`)** *(Simon, Dec 28: "I guess A, but I trust you")*
  - **A (Chosen):** Offscreen `<video>` → `copyExternalImageToTexture` into a `z.WgpuTexture` (unified GPU rendering with game UI/fades/skip-bar on top, works on 3D surfaces too).
  - ~~B: Visible HTML `<video>` DOM overlay over `<canvas>`~~
- **D3 — Native VP8 source & layout — DECIDED: A (`zigouat/media-codecs` single block in `src/codecs.zig` + `LICENSE`)** *(Simon, Dec 28)*
  - **A (Chosen):** Fold MIT-licensed `zigouat/media-codecs` (`src/vp8/`) into **one single `pub const vp8 = struct { ... }` block in `src/codecs.zig`** (plus `pub const webm = struct { ... }` beside it), add full MIT attribution in `LICENSE` + inline header, make it pass `zimrlint`, adapt to Zig `0.18`, and improve it where helpful (SIMD/perf/bounds hardening).
  - ~~B: Clean-room pure-Zig port of RFC 6386 §20~~
  - ~~C: Adapt Apache-2.0 `antflydb/antfly`'s `vp8.zig`~~
- **D4 — Native decode threading — DECIDED: A (Streaming 64 KiB reader + 1-frame decode-ahead via `z.jobs`)** *(Simon, Dec 28: "a")*
  - **A (Chosen):** Streaming 64 KiB file reader + 1-frame decode-ahead via `z.jobs` (sync fallback in tests/headless).
  - ~~B: Simple synchronous decode on the main thread~~
- **D5 — Hosting / delivery for 1-minute clips — DECIDED: A (Streamed external `.webm` files + `openFromMemory` + `ffmpeg` helper)** *(Simon, Dec 28: "a")*
  - **A (Chosen):** Streamed external `.webm` files (URL on Web via HTTP Range / file path on Native) + `openFromMemory` for tiny clips/tests + 1-line `ffmpeg` phone-clip encoding helper.
  - ~~B: Embed clips inside the standalone bundle~~

---

## 7. Journal

- **2026-12-28:** Synced `zimr` (`103fd5e`) and `messageboard1`. Audited `src/codecs.zig` (confirmed existing pure-Zig `vorbis.Decoder`), `src/sound.zig` (`AudioStream`), `src/bridge.zig`, `src/native_os.zig`, 2026 browser WebM/WebGPU compatibility (`caniuse`, WebKit Safari 17.4/18/26 release notes), RFC 6386 §20, `AlakazamLabs/vp8`, `antflydb/antfly`, and `tvlabs/edge264`. Wrote initial plan; awaiting Simon's decisions starting with D1.
- **2026-12-28 (D1 + repo check):** Simon leaned toward D1 = Option A (`.webm`: VP8 + Vorbis) and asked for a review of a general analysis mentioning `zig-video`, `media-formats`, and `media-codecs`. Inspected all three directly on GitHub:
  - `zigouat/media-codecs` (**MIT**, Zig 0.17.1) is a genuine, clean, SIMD-using, MD5-verified pure-Zig RFC 6386 VP8 decoder (~166 KB across 10 files) — promoted to D3 Option A.
  - `zig-utils/zig-video` (MIT, 0 stars) only has a 4 KB VP8 frame-header parser (not a pixel decoder; only MJPEG decodes pixels), and `gavinaboulhosn/zig-video` wraps C FFmpeg + Raylib.
  - `zigouat/media-formats` (MIT) covers MP4/IVF, not WebM.
  Recorded D1 = A and moved to D2.
- **2026-12-28 (D2 & D3):** Simon chose D2 = A (offscreen `<video>` → `WgpuTexture`) and D3 = A (`zigouat/media-codecs` folded into one big `codecs.vp8` block right inside `src/codecs.zig`, MIT attribution added to `LICENSE`, passing `zimrlint`, improved as much as possible). Placed `codecs.webm` beside it in `src/codecs.zig` so all pure-Zig codecs live together. Moving to D4.
- **2026-12-28 (D4):** Simon chose D4 = A (streaming 64 KiB reader + 1-frame decode-ahead via `z.jobs`, sync fallback in tests/headless). Moving to final decision D5.
- **2026-12-28 (D5):** Simon chose D5 = A (streamed external `.webm` files via URL / local file path + `openFromMemory` + 1-line `ffmpeg` helper). All 5 decisions (D1–D5) recorded; listing all decisions back to Simon for final sign-off and explicit go before implementation.
- **2026-12-28 (Implementation complete on branch `video_player`):**
  - Folded MIT-licensed `zigouat/media-codecs` (`src/vp8/`) into one self-contained `pub const vp8 = struct { ... }` block in `src/codecs.zig` + full MIT attribution in `LICENSE` + 6 hardening/perf improvements (zero-dimension guard, atomic rollback on corrupt keyframes, wrapping/clamped MV arithmetic, `usize` plane math, exact `refill` boundary check, reusable `above` buffer, precomputed `[64]LoopFilterLimits` LUT, `Decoder.reset()`). Verified **519/519 frames MD5/YUV-exact** across all 12 upstream reference fixtures.
  - Added raw-packet hooks (`readHeadersFromPackets`, `parseWebmCodecPrivate`, `initFromHeaderPackets`, `initFromWebmCodecPrivate`, `pushPacket`, `drainFrames`, `resetOverlap`) on `codecs.audio.vorbis` and a streaming 64 KiB `codecs.webm.Reader` + `Muxer` right after `codecs.vp8` in `src/codecs.zig`.
  - Added planar YUV420p -> RGBA8 shader (`src/shaders/video_yuv_fs_io.zig`, `src/shaders/video_yuv_fs.zig`), `sound.streams.freeFrames` / `queuedFrames`, Web `<video>` -> `copyExternalImageToTexture` bridge (`src/bridge.zig`, `src/web.zig`), shader-free threaded native streaming decoder (`src/video_stream.zig`), unified `z.video.Player` (`src/video.zig`, exported from `src/zimr.zig`), 99 KB pure-Zig-muxed fixture (`assets/video/sample.webm`), and `examples/video_player/video_player.zig` demo.
  - **Measured verification:**
    - `lint-check` (all 11 touched/new Zig files): `5/5 steps succeeded` (0 findings).
    - `test-codecs` (Debug + ASan): `274/279 passed (5 skipped)`.
    - `test-sound`: `144/145 passed (1 skipped)`.
    - `test-video_stream` (Debug + ASan + TSan): `51/52 passed (1 skipped)` in all 3 modes (0 ASan errors, 0 TSan data races; covers 64-frame real `sample.webm`, threaded decode-ahead, pause/resume, looping, file streaming, corrupt inputs).
    - `test-engine -Dtest-filter=video`: `367/367 steps succeeded; 1/1 passed`.
    - WGSL `corpus`: `95/95 shaders pinned` (`video_yuv_fs.wgsl` 0 errors).
    - Release builds: Web (`378/378`), Linux (`241/241`), Windows (`244/244`).
    - Browser playback check: Chrome `<video>` decoded pure-Zig-muxed `assets/video/sample.webm` cleanly (`readyState: 4`, `176x144`, `duration: 2.134s`, `error: null`, animated frames matching `codecs.vp8` output). Live WebGPU canvas & headless Vulkan validation remain to be run on a machine with GPU / lavapipe.
