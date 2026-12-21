# helmet_maps_plan.md - the helmet's maps: S5 of the asset pipeline

STATUS (Dec 21, DONE but one reading): M0 to M4 done; after M4's look on the phone ("2048 is much better") H6 put
every helmet page on Khronos's 2048 maps, the progressive metal/rough made baseline (the journal, Dec 21). Left: the
phone's reading of the pages as they now load - asset_costs once more - and then this file moves to archive/.
The asset pipeline's plan (`asset_pipeline_plan.md`, D8) put this first in version 2: the largest cost a page pays at
its start. Its 5.8 (the texture options T1-T6) is the brainstorm this plan starts from.

## 1. The question, and the short answer

The pages that show the glTF helmet (damaged_helmet, pbr_demo; the launcher's damaged_helmet flagship) decode its five
2048 x 2048 JPEG maps at start: 565 ms on Simon's phone (S0's table), 291 ms natively. How do we make that small?

Bake the model. A model row bakes the helmet's GLB into a GLB whose five images are re-encoded as baseline JPEG at the
size the pages draw them - 1024 x 1024 - and the page loads it with the same `loadGltf`. A quarter of the pixels, and
fewer bytes to entropy-decode: about 565 ms down to an estimated 140 on the phone, the page about 2.3 MB lighter, the
same loader, no waiting state, one decoder on every platform. The maps also gain mip levels, built at load - today they
have none, and alias when the helmet is drawn small. What it needs is a JPEG ENCODER, in the baker only.

## 2. What it costs today

### 2.1 The five maps (measured)

Read from the GLB (Dec 20) and from S0's table (`asset_pipeline_plan.md`, 2.3):

| map | JPEG KB | kind | colour | phone ms | native ms |
|---|---|---|---|---|---|
| base colour | 914 | baseline | 4:2:0 | 148.8 | 51.0 |
| metallic/roughness | 1,270 | PROGRESSIVE | 4:4:4 | 221.5 | 121.9 |
| normal | 506 | baseline | 4:2:0 | 70.9 | 47.0 |
| occlusion | 353 | baseline | 4:2:0 | 66.5 | 38.6 |
| emissive | 95 | baseline | 4:2:0 | 57.7 | 32.5 |
| all five | 3,138 | | | 565.4 | 290.6 |

Read across the baseline four, a 2048 x 2048 map costs about 55 ms of pixel work on the phone whatever its size on
disk (the 95 KB emissive: 58 ms) - the inverse DCT, the colour conversion, the upsampling, the RGBA writes - plus about
0.1 ms per KB of entropy decoding (base colour: 914 KB, 149 ms). The progressive map pays both at 4:4:4, and its
coefficient passes on top. So the time is in the PIXELS first and the BYTES second; both scale with the map's area.

### 2.2 How a page loads them (draw3d.zig)

`Renderer.loadGltf` (draw3d.zig:6640), at the page's start, on the main thread: the GLB parsed (7.4 ms on the phone),
the mesh built (2.1 ms), then `resolveMap` (:7220) five times in a row - `decodeMaterialMap` (:7293) decodes one map to
RGBA8 (16 MB), `uploadMap` writes it with `WgpuTexture.createFromPixels`, and the pixels are freed. So the page's memory
holds one decoded map at a time; the frame stalls for all five.

`createFromPixels` makes ONE level - no mips - with a bilinear sampler. A 2048 map drawn at a few hundred pixels
undersamples and shimmers; `createMipmappedFromPixels` (wgpu_texture.zig) exists, built for the glyph atlas (box
downsample on the CPU, nearest between levels).

### 2.3 What we do not know yet

* The pages' whole start on the phone - first frame drawn, first frame with the maps - and so what share the maps are.
* Where in the decoder the time goes, measured (entropy against IDCT against colour), rather than read from five rows.
* What a 1024 map looks like on the phone and on the laptop beside the 2048 one.

## 3. Every way to do it

* **W1 - Decode on workers (5.8's T3).** `jobs.zig` runs a pure kernel on a Web Worker. The page's start no longer
  stalls, but the maps arrive frames later - the helmet drawn without them first, a waiting state (asset plan D6 chose
  none). And not 5x: jobs.zig's own measurement, eight workers about 3.4x aggregate on a phone, a hot CPU slowing the
  GPU. Each map's 16 MB of pixels still crosses into the page's memory. The kernel wasm must hold the JPEG decoder.
* **W2 - The browser's decoder (T2).** `createImageBitmap` and `copyExternalImageToTexture` through the bridge: native
  code, often hardware, off the main thread, and the pixels never in the page's memory (five maps decoded are 80 MB,
  and a wasm memory grows and never shrinks). But asynchronous (a waiting state again), web-only (natives keep codecs),
  new bridge functions, no mips (a WebGPU page makes them with render passes), and two decoders whose pixels differ.
* **W3 - Bake smaller maps (T1).** The model's images re-encoded at the size the pages draw them. Everything scales
  down with the area: 1024 x 1024 is a quarter of the pixel work and, re-encoded, about a quarter of the bytes. Same
  loader, synchronous, one decoder everywhere, and the lightest page. Needs a baseline JPEG encoder (in the baker - the
  pages never encode). A 1024 map is a quarter of the detail: right for a phone, to be looked at on a laptop.
* **W4 - Decode at a reduced scale.** libjpeg's `scale_denom`: a 2048 JPEG decoded straight to 1024 by an IDCT over the
  low frequencies (4 x 4 instead of 8 x 8). No baker, no encoder - but the entropy decoding stays whole (about half of
  today's time), and the page keeps carrying 3.1 MB of 2048 maps.
* **W5 - GPU block compression (T4).** BC7 for desktops, ASTC or ETC2 for phones, picked from the adapter's features:
  no decode at all, a quarter of RGBA8 on the GPU. But two or three copies of every map shipped, about 1 MB a 1024 map
  each, three encoders to write (BC7's is the hard one), and zimr's WebGPU layer has no compressed format today.
* **W6 - KTX2 with Basis Universal (T5).** One supercompressed file transcoded at load to the GPU's format. A transcoder
  of several thousand lines to port.
* **W7 - Raw RGBA8, deflated (T6).** No JPEG at all: inflate is fast, but photographic maps deflate poorly - several
  MB a map. For UI art, not this.
* **W8 - A faster JPEG decoder.** Profile it, then the usual: a fast integer IDCT, colour conversion and upsampling with
  wasm SIMD, a faster Huffman. Helps every JPEG everywhere, alone or with W3; its gain unknown until profiled (S0's
  native numbers suggest room: 51 ms for one 2048 map).
* **W9 - Fewer maps.** glTF packs occlusion into the metallic/roughness map's red channel, which this helmet does not:
  four maps instead of five. Needs the same encoder as W3, and a loader that reads occlusion from that channel.
* **W10 - Show it, then refine.** A small version of each map at once, the full one after (on a worker or the
  browser's). The quickest first frame, at the price of W1's or W2's machinery and a visible change.

## 4. The proposal

**W3, with mips, measured before and after; W8 and W9 later, each on its own measured need; W2, W5 and W6 not now.**

1. **A model kind in the table, baked GLB to GLB.** A row:
   `.{ .name = "damaged_helmet", .glb = ..., .map_edge = 1024 }`.
   `tools/bake_model.zig` reads the GLB (codecs.gltf), decodes each image, resizes it to `map_edge` (a box filter at
   2:1 - exact and deterministic), encodes it as baseline JPEG, and writes a new GLB: the same JSON and mesh buffers,
   the images replaced, their buffer views re-laid. The output is still glTF: `loadGltf` reads it unchanged, the
   software renderer (helmet_sw) and the proxy baker too. The corpus pins it like every baked file.
2. **The encoder: `codecs.jpeg.encode`** - baseline, Huffman with the standard tables, a quality setting; 4:2:0 for
   colour maps, 4:4:4 for the data maps (normal, metallic/roughness, occlusion), whose channels are not colour - and,
   since H5, for the emissive too. Its test: encode, decode with our decoder, compare - and the decoded bytes of a
   known image pinned.
3. **Mips at load.** `uploadMap` builds the chain (a box filter, trilinear sampling for 3D): a third more upload, the
   shimmer gone. Measured on the phone with the rest.
4. **One helmet.** Its three identical copies (examples/assets, examples/damaged_helmet, examples/helmet_sw) become one
   source, `assets/models/damaged_helmet/damaged_helmet.glb` - S6's move made early for this one model - read by every
   helmet page through the table: the baked row for the PBR pages, the source for the proxy.

Expected on the phone: each map's pixel work 55 -> 14 ms, its bytes about a quarter; the progressive map re-encoded
baseline. About 565 -> 140 ms for the five, plus the mips' cost; the GLB 3.7 -> about 1.4 MB.

## 5. The stages

* **M0 MEASURE - DONE.** asset_costs gains rows: the helmet pages' start in its two halves - the PBR renderer made,
  and the whole `loadGltf` (parse, mesh, five maps decoded and uploaded) - one map's upload alone, and the base colour
  decoded a second time (the first decode's first touch) - natively, then on Simon's phone. The decoder's split
  (entropy, IDCT, colour) moves to M1: a page's clock is too coarse for a block's time, so the split comes from one
  map re-encoded at several qualities - the pixels fixed, the bytes varied - once the encoder exists, with no timer
  in the decoder. EXIT: section 2.3's first question answered on both machines.
* **M1 THE ENCODER - DONE.** `codecs.jpeg.encode` and its tests. EXIT: round trips within the quality's error, bytes
  pinned.
* **M2 THE MODEL KIND - DONE** (its maps at 2048 since H6). `tools/bake_model.zig`, the `models` list of the table,
  the corpus over it; the helmet one source under assets/models/. EXIT: the baked GLB loads in every helmet page; its
  maps 1024, baseline.
* **M3 MIPS - DONE.** The chain at load, for every material map. EXIT: the helmet drawn small no longer shimmers (a
  laptop capture beside today's); its cost on the phone.
* **M4 READ ON THE PHONE - DONE but its last reading** (H6). The pages against M0. EXIT: the maps' share of the start,
  before and after, in section 2.
* **LATER, each on a measured need:** W8 (profile the decoder), W9 (packed occlusion), W2 or W5 if a page still waits
  on its maps.

## 6. Decisions

**Open:** none - H6 decided (Dec 20); its work is the next turn's (the journal, Dec 20 21:19).

**Proposed, taken unless Simon says otherwise at the read-back:**
* **H3 (a): mips built at load**, sampled trilinear - not baked into the GLB (that is KTX2's job, not glTF's), and not
  left out (the shimmer stays).
* **H4 (a): one helmet** - its three copies made one source under assets/models/ now; the asset plan's D10 (assets
  everywhere) asks for it anyway.

**Decided:**
* **H1 (Dec 20): (a)** - "Bake smaller maps, I guess." W3: the model's images re-encoded smaller by a baker, the page's
  loader unchanged. With it, Simon's direction for the whole system, the asset plan's D10: "make our system as simple
  and uniform as possible, and use assets everywhere, even if sometimes it does not really give anything." Rejected:
  the browser's decoder (b), workers (c), scaled decode (d).
* **H2 (Dec 20): (a)** - "1024 for every helmet page." One baked helmet for every page and platform; before it is
  called done, M4 shows 1024 and 2048 side by side on the phone and the laptop. Rejected: 2048 on laptops (b); the
  base colour kept at 2048 (c). SUPERSEDED by H6 after M4's look.
* **H5 (Dec 20): the emissive keeps its chroma full** - "Yes, keep the emissive map's colour at full resolution (4:4:4)
  in the bake: we go with quality." Its thin lights lost 18.5 of their saturation at 4:2:0, 3.8 at 4:4:4, for 16 KB
  more. Only a base colour keeps its chroma halved now; section 4's item 2 is read with it.
* **H6 (Dec 20): (a), 2048 for every map** - "Yes, switch every helmet page to the 2048 maps tomorrow." Asked after
  M4's look on the phone ("2048 is much better"): the row's `map_edge` 2048, so four maps come through byte for byte
  and the progressive metal/rough is rewritten baseline (3,838,080 bytes; on the phone about 0.55 s, estimated,
  against 0.16 s at 1024). Rejected: the colour maps alone at 2048 (b), about 2.33 MB and 0.3 s, needing code and a
  second look; 1024 as baked (c), what the look found much worse.

## 7. Risks

* **Quality.** A 1024 map is a quarter of the detail. M4 looks at both, on both screens, before calling it done.
* **The encoder's determinism.** The corpus pins the baked GLB: float rounding in the forward DCT must be the same on
  both machines - an integer DCT, or f32 code with no fused operations, checked like R3.
* **The software renderer** (helmet_sw) samples the same maps on the CPU: smaller maps change its picture too.

## 8. Journal

* Dec 20 - v1 drafted from the study: the five maps' kinds and sizes read from the GLB (one progressive 4:4:4, four
  baseline 4:2:0), loadGltf's sequential decode and mip-less upload, jobs.zig's measured worker scaling, the codec
  (a progressive decoder; no JPEG encoder).
* Dec 20 - H1 DECIDED (a), with Simon's direction for the whole asset system (the asset plan's D10). H3 and H4 become
  proposed defaults - H4 follows from D10 - and H2, the maps' size, is asked next.
* Dec 20 - H2 DECIDED (a): "1024 for every helmet page." Every decision listed back: H1, H2, H3 (a), H4 (a), and the
  asset plan's D10 as read.
* Dec 20 - AGREED, FINAL: "Wait a bit. I agree with the plan. Will tell you when to continue." H3 (a) and H4 (a) taken,
  and the asset plan's D10 as read. M0 waits for his word.
* Dec 20 (14:28) - M0 on Simon's "continue": asset_costs' four rows (the base colour again, one map's upload, the
  helmet pages' renderer, the whole glTF load) and the engine's WGSL wired into the page. NATIVE (the Windows build,
  -Dmode=release, the laptop): the renderer 10.2 ms; the whole loadGltf 334.1 ms - the five decodes 58.7 + 130.7 +
  46.3 + 40.0 + 34.5 = 310.2 ms, the uploads about 2.8 ms each, parse and mesh 1.7 ms - so the maps are about 94% of
  the helmet's start natively; the base colour decoded again 51.5 ms (its first touch: about 7 ms). A headless run
  cannot time anything (its clock stands still within a frame, so its frames are the same everywhere): the native
  column was the window's run, closed once its last row was in. The page for the phone sent (built 14:27).
* Dec 20 (15:05) - M1, THE ENCODER, on Simon's "continue": `codecs.jpeg.encode` (codecs.zig, the jpeg namespace) -
  baseline JFIF in one scan, the standard's tables (T.81, Annex K) scaled by libjpeg's quality rule, the chroma halved
  (4:2:0) or full (4:4:4), the planes padded to whole MCUs with the picture's edge pixels. The forward DCT is f32 on a
  basis made at compile time, every sum in one fixed order: section 7's determinism risk, with no fused operations
  (Zig's strict float mode). Its tests: the four Huffman tables complete; a 53 x 37 picture (ramps and a disc) through
  our decoder - halved 4.45 mean and 122 largest, full 2.36 and 48 (bounds 6 / 160 and 3.5 / 64); the sizes ordered by
  quality (30 < 75 < 95); the refusals; one pixel back within 4; a 61 x 37 picture's q85 bytes pinned (1,104 bytes,
  FNV-1a 0x47fa985cda18a158). The pin is on the ENCODED bytes - what the corpus pins in M2 - not section 4's "decoded
  bytes". Seen to fail: `valueBits`' offset for negative values broken, and both round trips fail on their own lines.
  Independent: .NET's decoder reads our files - first two small ones, then every pixel of a real photo (below).
* Dec 20 - THE ENCODER FOUND A BUG IN OUR DECODER. It sized each component's buffer on the component's own blocks, but
  an interleaved scan codes whole MCUs (T.81, A.2.3). So a 4:2:0 or 4:2:2 picture whose width is 1 to 8 past a
  multiple of 16 wrote its luma's last padding block over its own left edge (the stride a block short), and a 4:2:0
  one whose height is 1 to 8 past wrote up to eight rows past the buffer's end - unchecked in a release build.
  go_puzzles_hero's reward cats decode that way in the page (goban's `loadImageFromMemory`, codecs.jpeg.decode): most
  are 4:2:0 or 4:2:2, 600 on a side (600 = 37 x 16 + 8). Fixed: `Component.padded_blocks_w` and `padded_blocks_h`,
  whole MCUs, lay out the pixel buffer and the progressive store, and both scans' block index. Measured: the fixed
  decoder against .NET's on three real cats (cat-02, cat-07, cat-10) - mean difference 0.9 to 1.3, the left 8 columns
  as close as the rest; with the old stride, the test allocator found cat-02's heap metadata overwritten. Seen to fail:
  the old stride crashes both encoder round trips, each on its own line. test-codecs 230/235 (5 skipped).
* Dec 20 (15:08) - M1's SWEEP, NATIVELY: section 2.3's second question, M0's split. asset_costs gains a second table:
  the base colour's pixels (decoded as the pages decode them) re-encoded by the new encoder at q25, 50, 75, 90 and 98
  with the chroma halved and at q25, 75 and 98 full, each decoded again and timed apart from its encode. The Windows
  build on the laptop, a 6 s run (the leader's OK):

  | re-encoded | KB | encode ms | decode ms | mean difference |
  |---|---|---|---|---|
  | q25 4:2:0 | 230 | 92.9 | 43.1 | 5.76 |
  | q50 4:2:0 | 387 | 104.4 | 47.2 | 4.78 |
  | q75 4:2:0 | 847 | 112.2 | 54.9 | 3.12 |
  | q90 4:2:0 | 1,129 | 121.3 | 57.2 | 1.63 |
  | q98 4:2:0 | 1,886 | 123.8 | 63.3 | 0.86 |
  | q25 4:4:4 | 284 | 145.0 | 65.5 | 5.60 |
  | q75 4:4:4 | 914 | 165.3 | 78.5 | 3.02 |
  | q98 4:4:4 | 2,190 | 172.5 | 84.7 | 0.85 |

  The decode is not a straight line in its bytes: a megabyte costs 26.5 ms between q25 and q50 but 8 between q90 and
  q98 - the entropy decoding goes by codes, one per non-zero coefficient, and a high quality's codes carry more bits
  each. So the pixel work (the decode at no bytes) lies between 37 ms (the low qualities' slope carried to zero) and
  42.5 ms (the least-squares line) at 4:2:0, and between 60 and 66 ms at 4:4:4; at equal bytes 4:4:4 costs 18 to 22 ms
  more, its chroma's blocks doubled. The pages' base colour (914 KB, 57 ms in the same run) is about two thirds pixel
  work and a third entropy decoding: section 2.1's reading of the phone's rows, measured natively. The encoder takes
  93 to 124 ms for a 2048 map at 4:2:0 and 145 to 172 at 4:4:4 - the baker's cost, a quarter of it at 1024. For M2: a
  data map at 4:4:4 (section 4, item 2) decodes about half again as slowly as at 4:2:0. The phone's column: the page,
  built at 15:02, sent to Simon.
* Dec 20 - THE INDEPENDENT CHECK, and a second finding in our decoder. cat-02 (600 x 600) re-encoded by our encoder at
  q90, then decoded by .NET's decoder and by ours, every pixel compared. .NET reads our files 0.52 from the encoded
  picture on average at 4:2:0 (0.46 at 4:4:4), largest 12 to 13 - the quality's own error - so the files say what the
  encoder meant. Ours reads them 0.95 off, and that is a bias: red 1.0 and blue 1.25 steps low, green within 0.1, at
  4:2:0 and 4:4:4 alike, where .NET's is within 0.03 on every channel. The cause, read in the code: `idctBlock`'s second
  pass descales by `>> 17` with no rounding half (its comment says it rounds), so every Y, Cb and Cr sample is floored;
  a sample 0.42 low on average makes red -1.0, green +0.02 and blue -1.16 through JFIF's matrix. Not fixed: it is older
  than today, and fixing it moves every JPEG the engine decodes by about half a step - Simon is asked. For M2 it
  matters: the baker decodes the maps with our decoder before re-encoding them, so a baked map would carry it twice.
* Dec 20 (15:40) - THE DECODER'S ROUNDING FIXED, on Simon's word in this session: "Yes, fix the rounding now, before
  M2: add the rounding half in idctBlock in src/codecs.zig, rebake and re-pin helmet_proxy in assets/asset_corpus.txt,
  and land it the usual way." `idctBlock`'s second pass adds half its last step (`1 << 16`) beside the level shift in
  t0 and t1 - each of the eight outputs holds exactly one of them, once - so its `>> 17` rounds to nearest. A new test
  (the test picture at q100 with full chroma, through our encoder and decoder: every channel's mean within 0.25)
  failed on its own line before the fix (R -1.06, G +0.03, B -1.27) and passes after it (R -0.03, G +0.02, B +0.00).
  Against .NET's decoder on the three real cats, no encoder involved: the mean difference 1.06 / 0.93 / 1.32 before,
  0.20 / 0.07 / 0.33 after; red's and blue's bias -1.0 to -1.7 before, every channel's under 0.01 after. The largest
  differences left (7 to 28) sit at colour edges: we repeat the halved chroma where .NET interpolates it. The one baked
  file it moves is helmet_proxy, whose baker decodes the base colour: the same inputs and options, other bytes (239,873
  -> 239,983; its texture is decimal text, and brighter values carry more digits), re-pinned. The corpus's other 21
  are as they were. test-codecs 231/236 (5 skipped).
* Dec 20 (16:30) - M2, THE MODEL KIND, the plan going on after the rounding fix ("before M2"). The table gains a
  `models` list (src/asset_pipeline.zig: `ModelRow`, its baker, its corpus row) and the helmet its one source, H4:
  `assets/models/damaged_helmet/damaged_helmet.glb`, the three byte-identical copies (sha256 a1e3b04d...) made one, with
  a README of where it comes from - Khronos's glTF-Sample-Assets credits ctxwing's rebuild under CC BY 4.0 and
  theblueturtle_'s earlier version under CC BY-NC 4.0, so the model carries non-commercial terms. Rows: `damaged_helmet`
  (the model, `map_edge = 1024`, `quality = 90`) for damaged_helmet, pbr_demo, helmet_sw and asset_costs;
  `damaged_helmet_source` (a file row, the 2048 original) for asset_costs' before; `helmet_proxy` baked from the new
  path, its bytes held. The baker: `codecs.gltf.bakeImages` - the GLB's JSON read with its numbers kept as their own
  text, each image a material shows only as colour (base colour, emissive) written 4:2:0 and every other 4:4:4, each
  one longer than the edge halved by a 2:1 box and written again (a progressive JPEG baseline even when it fits), the
  BIN laid out again - and `tools/bake_model.zig`, which reads every bake back before writing it: the same views,
  accessors and images, every geometry view the same bytes, every image within the edge and baseline. Tests: a model
  whose images fit comes back byte for byte (the JSON as std.json writes it again, numbers verbatim); halved, the colour
  map 4:2:0 and the data map 4:4:4, positions and the accessor's `1.50` / `2.25e0` kept; the box filter on a 3 x 2 by
  hand; the frame header found past a Huffman table. Seen to fail: every map given the colour chroma.

  The bake (3,773,916 -> 1,626,780 bytes; the plan expected about 1.4 MB, the data maps' full chroma the difference):

  | map | source | baked |
  |---|---|---|
  | base colour | 935.6 KB, 2048, baseline 4:2:0 | 296.2 KB, 1024, baseline 4:2:0 |
  | metallic/roughness | 1,300.7 KB, 2048, PROGRESSIVE 4:4:4 | 435.7 KB, 1024, baseline 4:4:4 |
  | emissive | 97.5 KB, 2048, baseline 4:2:0 | 29.8 KB, 1024, baseline 4:2:0 |
  | occlusion | 361.7 KB, 2048, baseline 4:2:0 | 159.4 KB, 1024, baseline 4:4:4 |
  | normal | 517.8 KB, 2048, baseline 4:2:0 | 145.0 KB, 1024, baseline 4:4:4 |

  The geometry's four views byte for byte, the accessors and the material as they were (read by Python). .NET's
  decoder reads all five baked maps; against the source boxed 2:1, both read by .NET, the mean difference is 2.30
  (base colour), 1.96, 0.11, 0.69 and 0.76 - the largest (19 to 127) at hard edges, the emissive's 127 on thin coloured
  lines, whose chroma halves twice (the source's 4:2:0, then the bake's at 1024): for M4's side by side to look at.
  The normal and occlusion maps were 4:2:0 at 2048, their chroma at 1024 - which 4:4:4 at 1024 keeps whole. The pages:
  damaged_helmet and pbr_demo 4.99 MB, helmet_sw 5.47 MB (web, release).
* Dec 20 (16:05) - M2's EXIT MET: the baked helmet loads in every helmet page - damaged-helmet-headless,
  pbr-demo-headless and helmet-sw-headless on the laptop's GPU, 60 frames each under the validation layer, 0 errors
  (the leader's standing OK) - and helmet_sw's smoke run in node. Gallery shots of damaged_helmet and helmet_sw show it
  whole: the base colour, the emissive's cyan rings, the normals' relief. Its maps are 1024 and baseline (read by
  Python and by .NET). Checks: lint-check, test-codecs, check and tripwires 1621/1621, template-check, the corpus 23
  held. Next, M3 (mips at load), and M4 on the phone; the phone's column of M0 and M1 still waits for Simon.
* Dec 20 (16:30) - M3, MIPS AT LOAD, on Simon's "Continue". pbr3d's `uploadMap` builds every material map's chain down
  to 1 x 1 and samples it trilinear (`WgpuTexture.createMipmappedFromPixels`, which gains `mipmap_filter_linear`;
  nearest stays its default, the glyph atlas's). Measured before writing it: averaging sRGB's bytes darkens - the
  baked base colour's mips came out 0.43, 1.15, 2.33, 4.30, 6.96 and 10.21 steps darker on average at levels 1 to 6
  than averaged in linear light (largest 54 to 61), the emissive 0.08 to 1.22, the bake's own 2048 -> 1024 halving
  0.45 (largest 68). So one 2:1 reduction, `codecs.rgba8.halve` - colour in linear light through integer tables made
  at compile time (an sRGB byte's light in 16 bits; the byte nearest a light from a 4,096-entry table and one
  threshold), values as bytes, a mip level's size rounded down - replaces the mip chain's `boxDownsampleRgba8` and the
  bake's `halvedPixels`. Values come out as before, bit for bit: the glyph atlas and the normalmap example (both
  `rgba8_unorm`) unchanged, the helmet's three data maps byte-identical in the new bake. Its colour maps rebaked: the
  base colour 0.46 brighter on average (predicted 0.45), the emissive 0.05 (predicted 0.07); damaged_helmet re-pinned
  (1,626,344 bytes). Tests: a flat colour comes back its own byte, all 256, both encodings; black and white average to
  188 in light, not the bytes' 128; values as bytes; a side of 1. Seen to fail: sRGB averaged as bytes.

  The exit, on the laptop's GPU - examples/damaged_helmet/drawn_small.script: zoomed out to distance 9, turned by a
  drag of a pixel a frame, frames saved: inside the helmet's box, the change from frame to frame over twelve frames of
  the slow turn 2.54 before, 1.60 after - 37% less, the turn itself the rest; the still frame side by side, the
  emissive rings whole and the lines continuous where they broke into dashes and sparkles. The cost natively: a 1024
  map uploaded in 0.53 ms, with its chain in 3.39 ms; the whole baked helmet loaded in 101.4 ms with its mips (the
  2048 source 371.1 ms with mips; 334 to 342 without, at M0). The page's header no longer says the helmet turns on its
  own (a drag turns it), nor names the old build steps. Left: the cost on the phone (M4). Of five copies of one
  reduction, the two the maps went through are now one; three still average bytes, for a later turn - the proxy
  baker's box (tools/mesh_bake.zig), raylib's `imageMipmaps` (src/image.zig) and helmet_sw's CPU maps.
* Dec 20 (19:45) - M4 BEGUN, on Simon's word: "Yes, build the comparison page: the helmet at one angle, with a tap or
  a key switching between the 2048 original and the 1024 bake." examples/helmet_compare: both helmets loaded at the
  start (`damaged_helmet_source` and `damaged_helmet`, each mipped as pbr3d loads maps), damaged_helmet's opening angle
  kept, a tap, a click or the space bar switching, a pinch or the wheel zooming (1.4 to 9, damaged_helmet's range),
  a label saying which maps show. Its script (switch.script) checks on the laptop's GPU that the space bar and a click
  switch: 8 frames, 0 validation errors; the frames differ by 0.17 at the opening distance, 1.95 at the nearest. Seen
  there, at the nearest zoom: the visor's emissive HUD lines crisp and cyan at 2048, paler and softer at 1024.
  Measured on the emissive alone at 1024 and q90, over its 3,680 coloured pixels: 4:2:0 (baked today) loses 18.5 of
  saturation, its error 10.97; 4:4:4 loses 3.8, its error 4.20, for 46,276 bytes against 30,028 - the colour is the
  chroma's loss, the softness the size's. Left: Simon's look at the page on the phone and the laptop (H2's condition),
  and his word on whether the emissive keeps its chroma full.
* Dec 20 (19:50) - H5 DECIDED on Simon's word, M4's first decision: "Yes, keep the emissive map's colour at full
  resolution (4:4:4) in the bake: we go with quality." codecs.gltf's roles split colour into a base colour and an
  emissive map (`ImageUse`): both still average in linear light, only a base colour keeps its chroma halved
  (`chromaFor`). A test holds both rules - a base colour, an emissive, a normal, a base colour shown as data too - and
  fails, on its own line, with the emissive given the half chroma again. The rebake: the emissive 30,028 -> 46,276
  bytes, 4:4:4 (as measured beforehand), the other four maps byte-identical; damaged_helmet 1,642,592 bytes,
  re-pinned. Natively the whole baked load 101.42 ms, as before - its cost lost in the run's spread. Simon, the same
  day: "I can't test the comparison page or take the asset_costs screenshot right now, so M4's by-eye check waits for
  later." M4 waits there: the page and asset_costs (the last one sent) for his phone and laptop.
* Dec 20 (20:50) - M4 LOOKED AT on the phone; Simon: "2048 is much better." His two shots of helmet_compare at a near
  zoom: at 2048 the visor's HUD lines whole and sharp, at 1024 broken into dots, the scratches softer. H2's condition
  is not met, so what the pages use is open again: H6 (section 6). His two runs of asset_costs (ms):

  | row | run 1 | run 2 |
  |---|---|---|
  | map upload - 2048 x 2048, one level | 8.0 | 8.0 |
  | map upload - 1024 x 1024, baked | 0.5 | 0.5 |
  | map upload - 1024 + mip chain | 8.7 | 11.3 |
  | JPEG decode - metal/rough (progressive, 2048) | 290.8 | 223.7 |
  | glTF load, whole - maps at 2048 | 653.1 | 668.4 |
  | glTF load, whole - baked, maps 1024 | 164.0 | 161.7 |

  On the phone the baked helmet loads 4.0 to 4.1 times faster (natively 3.8: 383.9 against 101.4 ms), and a 1024
  map's mips cost 8 to 11 ms. The re-encoding table (run 2, from its log): q90 4:2:0 1,128,292 bytes, decoded in
  85.3 ms; q75 4:4:4 912,766 bytes, 134.6 ms; q98 4:4:4 2,191,293 bytes, 166.7 ms. Found for H6: the source's
  metal/rough is its one progressive map and its slowest decode, and the bake rewrites a progressive JPEG baseline at
  any edge (`bakeImage`). Baked at map_edge=2048 (0.6 s): the four other maps byte for byte, the metal/rough
  1,364,825 bytes of baseline 4:4:4 - decoded near 146 ms on the phone by the re-encoding rows (between q75's and
  q98's 4:4:4), against 224 to 291 progressive. And asset_costs says "done" while its re-encoding table still runs:
  its heading reads only the first table (`still_measuring = s.next_row < measurements.len`), and Simon's first shot
  shows "done" over three rows of "...".
* Dec 20 (21:19) - H6 DECIDED on Simon's word: "Yes, switch every helmet page to the 2048 maps tomorrow." The
  question had a second half - asset_costs' "done" heading fixed at the same time - which goes with it. Tomorrow,
  before landing: the row's `map_edge` 2048 and its comment, the corpus re-pinned (3,838,080 bytes); the metal/rough's
  rewrite measured against the source (its error at q90); asset_costs' baked rows relabelled for the 2048 bake and its
  heading waiting for the re-encoding table; helmet_sw's CPU maps looked at with 2048 sources; the pages' text and the
  readme grepped for 1024; the three helmet pages run headless and shot. Asked of Simon: helmet_compare, whose one
  job was M4's look, kept or retired.
* Dec 21 (09:40) - H6 DONE on Simon's word: "Do what you think we should do." The table's `damaged_helmet` at
  `map_edge` 2048: the bake 3,838,080 bytes, re-pinned - four maps byte for byte, the metal/rough 1,364,825 bytes of
  baseline 4:4:4, against Khronos's progressive one (both decoded by .NET's decoder) 0.44 of metalness off on
  average and 0.39 of roughness, no bias. Natively: that map decoded in 96.08 ms against 127.51, the whole helmet
  loaded in 334.96 against 379.87, a 2048 map's mip chain 10.6 ms on top of its upload. asset_costs' rows follow (the
  baked metal/rough's decode, the 2048 chain, the two whole loads), and its heading says "done" only once the
  re-encodings are in too (`everyRowIsMeasured`, the log's condition as well). helmet_sw's CPU maps are halved by
  `codecs.rgba8.halve` (`halvedToEdge`: colour in light, data as values), its byte box gone - two copies of that
  reduction left, the proxy baker's and `imageMipmaps`. helmet_compare removed, its one job done: its folder, its
  build row, its launcher entry, its editor configs. The pages, the table, the pipeline, the baker and the readme say
  2048 and "made baseline". Checks: lint, test-codecs, check, tripwires 1634/1636 - the one failure main's (the WGSL
  corpus at bloom_fullscreen_vs, since d1e85dbc's spv2wgsl change; no file of this change) - the corpus 23 held; the
  three pages headless, 24 frames each, validation on, 0 failed, the near capture's HUD lines whole. Left: Simon's
  phone, asset_costs once more.
