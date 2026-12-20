# helmet_maps_plan.md - the helmet's maps: S5 of the asset pipeline

STATUS (Dec 20, v1.2 FINAL, WAITING): every decision agreed - H1, H2, H3 (a), H4 (a), and the asset plan's D10 as
read (Simon, Dec 20: "Wait a bit. I agree with the plan. Will tell you when to continue."). Nothing implemented: M0
starts on his word.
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
   colour maps, 4:4:4 for the data maps (normal, metallic/roughness, occlusion), whose channels are not colour. Its
   test: encode, decode with our decoder, compare - and the decoded bytes of a known image pinned.
3. **Mips at load.** `uploadMap` builds the chain (a box filter, trilinear sampling for 3D): a third more upload, the
   shimmer gone. Measured on the phone with the rest.
4. **One helmet.** Its three identical copies (examples/assets, examples/damaged_helmet, examples/helmet_sw) become one
   source, `assets/models/damaged_helmet/damaged_helmet.glb` - S6's move made early for this one model - read by every
   helmet page through the table: the baked row for the PBR pages, the source for the proxy.

Expected on the phone: each map's pixel work 55 -> 14 ms, its bytes about a quarter; the progressive map re-encoded
baseline. About 565 -> 140 ms for the five, plus the mips' cost; the GLB 3.7 -> about 1.4 MB.

## 5. The stages

* **M0 MEASURE.** asset_costs gains rows: the helmet pages' start in its two halves - the PBR renderer made, and the
  whole `loadGltf` (parse, mesh, five maps decoded and uploaded) - one map's upload alone, and the base colour decoded
  a second time (the first decode's first touch) - natively, then on Simon's phone. The decoder's split (entropy,
  IDCT, colour) moves to M1: a page's clock is too coarse for a block's time, so the split comes from one map
  re-encoded at several qualities - the pixels fixed, the bytes varied - once the encoder exists, with no timer in
  the decoder. EXIT: section 2.3's first question answered on both machines.
* **M1 THE ENCODER.** `codecs.jpeg.encode` and its tests. EXIT: round trips within the quality's error, bytes pinned.
* **M2 THE MODEL KIND.** `tools/bake_model.zig`, the `models` list of the table, the corpus over it; the helmet one
  source under assets/models/. EXIT: the baked GLB loads in every helmet page; its maps 1024, baseline.
* **M3 MIPS.** The chain at load, for every material map. EXIT: the helmet drawn small no longer shimmers (a laptop
  capture beside today's); its cost on the phone.
* **M4 READ ON THE PHONE.** The pages against M0. EXIT: the maps' share of the start, before and after, in section 2.
* **LATER, each on a measured need:** W8 (profile the decoder), W9 (packed occlusion), W2 or W5 if a page still waits
  on its maps.

## 6. Decisions

**Open:** none - H2 decided; the decisions listed back for agreement (Dec 20).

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
  base colour kept at 2048 (c).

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
