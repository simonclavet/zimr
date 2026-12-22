//! Cubyz 3D Voxel World Renderer (examples/cubyz/renderer.zig)
//!
//! Renders infinite floating-origin voxel worlds on both native Vulkan and WebGPU/WASM using:
//!   - 20-layer 16x16 procedural pixel-art `Sampler2DArray` (`BlockTextureArray`) uploaded in one
//!     coalesced `beginUploadBatch` / `queueWriteTextureLayer` / `endUploadBatch` transfer;
//!   - 9 MiB `GpuFaceArena` free-list suballocator holding up to 1,125,000 packed 8-byte `FaceData`
//!     quads (vs. upstream Cubyz's 208 MiB static allocation);
//!   - Zero-VBO vertex-pulled `chunk_opaque_{vs,fs}` reading `faces` + `chunks` SSBOs directly;
//!   - `kompute` GPU/CPU frustum culler (`cubyz_compute.buildChunkIndirectDraws`) writing directly
//!     into a borrowed `STORAGE | INDIRECT` command buffer (GPU `drawIndirect` when
//!     `caps.flags.indirect_first_instance` is supported; universal `draw` fallback otherwise);
//!   - Pure-Zig 3D atmospheric sky dome (`sky_dome_{vs,fs}`) with sun, stars, and voxel clouds;
//!   - Zero-VBO translucent targeted block highlight box (`block_selection_{vs,fs}`).
//!
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).
//! Architectural invariant: ZERO mutable module globals.

const std = @import("std");
const z = @import("zimr");
const zm = @import("zm");
const voxel = @import("voxel.zig");
const items = @import("items.zig");
const world_sim = @import("world_sim.zig");
const meshing = @import("meshing.zig");
const physics = @import("physics.zig");
const entities_fx = @import("entities_fx.zig");
const cubyz_compute = @import("cubyz_compute.zig");

const chunk_vs_io = @import("cubyz_chunk_opaque_vs_io");
const chunk_fs_io = @import("cubyz_chunk_opaque_fs_io");
const chunk_trans_dual_fs_io = @import("cubyz_chunk_trans_dual_fs_io");
const chunk_trans_alpha_fs_io = @import("cubyz_chunk_trans_alpha_fs_io");
const entity_vs_io = @import("cubyz_entity_box_vs_io");
const entity_fs_io = @import("cubyz_entity_box_fs_io");
const sky_vs_io = @import("cubyz_sky_dome_vs_io");
const sky_fs_io = @import("cubyz_sky_dome_fs_io");
const sel_vs_io = @import("cubyz_block_selection_vs_io");
const sel_fs_io = @import("cubyz_block_selection_fs_io");
const hdr_bright_fs_io = @import("cubyz_hdr_bloom_bright_fs_io");
const hdr_blur_fs_io = @import("cubyz_hdr_bloom_blur_fs_io");
const hdr_comp_fs_io = @import("cubyz_hdr_composite_fs_io");

const chunk_vs_wgsl = @embedFile("chunk_opaque_vs.wgsl");
const chunk_fs_wgsl = @embedFile("chunk_opaque_fs.wgsl");
const chunk_trans_dual_fs_wgsl = @embedFile("chunk_transparent_dual_fs.wgsl");
const chunk_trans_alpha_fs_wgsl = @embedFile("chunk_transparent_alpha_fs.wgsl");
const entity_vs_wgsl = @embedFile("entity_box_vs.wgsl");
const entity_fs_wgsl = @embedFile("entity_box_fs.wgsl");
const sky_vs_wgsl = @embedFile("sky_dome_vs.wgsl");
const sky_fs_wgsl = @embedFile("sky_dome_fs.wgsl");
const sel_vs_wgsl = @embedFile("block_selection_vs.wgsl");
const sel_fs_wgsl = @embedFile("block_selection_fs.wgsl");
const hdr_vs_wgsl = @embedFile("hdr_fullscreen_vs.wgsl");
const hdr_bright_fs_wgsl = @embedFile("hdr_bloom_bright_fs.wgsl");
const hdr_blur_fs_wgsl = @embedFile("hdr_bloom_blur_fs.wgsl");
const hdr_comp_fs_wgsl = @embedFile("hdr_composite_fs.wgsl");
const cull_wgsl = @embedFile("buildChunkIndirectDraws_wgsl");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const HashMapUnmanaged = std.HashMapUnmanaged;
const sliceAsBytes = std.mem.sliceAsBytes;
const Mat = zm.Mat;
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _i32 = zm._i32;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const cross = zm.cross;
const length3 = zm.length3;
const lerp = zm.lerp;
const lookAtRh = zm.lookAtRh;
const mulMat = zm.mulMat;
const normalize3 = zm.normalize3;
const perspectiveFovRh = zm.perspectiveFovRh;
const pi = zm.pi;
const sinRad = zm.sinRad;
const tanRad = zm.tanRad;
const trunci = zm.trunci;
const vec = zm.vec;
const vec4 = zm.vec4;
const _u32 = zm._u32;
const _usize = zm._usize;

/// Default GPU face arena capacity: 1,125,000 faces * 8 bytes = 9,000,000 bytes (~8.58 MiB).
pub const default_face_arena_capacity: u32 = 1_125_000;
/// Default transparent face arena capacity: 262,144 faces * 8 bytes = 2 MiB for water & glass.
pub const default_transparent_arena_capacity: u32 = 262_144;

/// Free interval inside `GpuFaceArena` measured in 8-byte `FaceData` elements.
pub const ArenaSpan = struct {
    offset: u32,
    count: u32,
};

/// Free-list GPU suballocator over a single `STORAGE | COPY_DST` face buffer.
pub const GpuFaceArena = struct {
    allocator: Allocator,
    capacity_faces: u32,
    used_faces: u32 = 0,
    free_spans: ArrayList(ArenaSpan) = .empty,
    buffer: z.wgpu.BufferHandle,

    pub fn init(
        allocator: Allocator,
        device: z.wgpu.DeviceHandle,
        capacity_faces: u32,
    ) Allocator.Error!GpuFaceArena {
        var free_spans: ArrayList(ArenaSpan) = .empty;
        errdefer free_spans.deinit(allocator);
        try free_spans.append(allocator, .{ .offset = 0, .count = capacity_faces });

        const byte_size: u64 = @as(u64, capacity_faces) * @sizeOf(meshing.FaceData);
        const buf: z.wgpu.BufferHandle = z.wgpu.createBuffer(device, .{
            .size = byte_size,
            .usage = .{ .storage = true, .copy_dst = true },
            .label = "cubyz_face_arena",
        });

        return .{
            .allocator = allocator,
            .capacity_faces = capacity_faces,
            .used_faces = 0,
            .free_spans = free_spans,
            .buffer = buf,
        };
    }

    pub fn deinit(self: *GpuFaceArena) void {
        if (self.buffer != .invalid) {
            z.wgpu.destroyBuffer(self.buffer);
            self.buffer = .invalid;
        }
        self.free_spans.deinit(self.allocator);
    }

    pub fn byteSize(self: *const GpuFaceArena) u64 {
        return @as(u64, self.capacity_faces) * @sizeOf(meshing.FaceData);
    }

    pub fn alloc(self: *GpuFaceArena, face_count: u32) ?ArenaSpan {
        if (face_count == 0) {
            return .{ .offset = 0, .count = 0 };
        }
        var idx: usize = 0;
        while (idx < self.free_spans.items.len) : (idx += 1) {
            const span: ArenaSpan = self.free_spans.items[idx];
            if (span.count >= face_count) {
                const result: ArenaSpan = .{ .offset = span.offset, .count = face_count };
                if (span.count == face_count) {
                    _ = self.free_spans.orderedRemove(idx);
                } else {
                    self.free_spans.items[idx] = .{
                        .offset = span.offset + face_count,
                        .count = span.count - face_count,
                    };
                }
                self.used_faces += face_count;
                return result;
            }
        }
        return null;
    }

    pub fn free(self: *GpuFaceArena, span: ArenaSpan) Allocator.Error!void {
        if (span.count == 0) {
            return;
        }
        self.used_faces -|= span.count;

        // Insert sorted by offset and coalesce adjacent spans.
        var insert_idx: usize = 0;
        while (insert_idx < self.free_spans.items.len and
            self.free_spans.items[insert_idx].offset < span.offset) : (insert_idx += 1)
        {}

        try self.free_spans.insert(self.allocator, insert_idx, span);

        // Merge with next span if contiguous.
        if (insert_idx + 1 < self.free_spans.items.len) {
            const cur: ArenaSpan = self.free_spans.items[insert_idx];
            const next: ArenaSpan = self.free_spans.items[insert_idx + 1];
            if (cur.offset + cur.count == next.offset) {
                self.free_spans.items[insert_idx].count += next.count;
                _ = self.free_spans.orderedRemove(insert_idx + 1);
            }
        }
        // Merge with previous span if contiguous.
        if (insert_idx > 0) {
            const prev: ArenaSpan = self.free_spans.items[insert_idx - 1];
            const cur: ArenaSpan = self.free_spans.items[insert_idx];
            if (prev.offset + prev.count == cur.offset) {
                self.free_spans.items[insert_idx - 1].count += cur.count;
                _ = self.free_spans.orderedRemove(insert_idx);
            }
        }
    }

    pub fn reset(self: *GpuFaceArena) void {
        self.used_faces = 0;
        self.free_spans.clearRetainingCapacity();
        // Capacity is guaranteed >= 1 because `init` appended one span and `free_spans` keeps that allocation.
        self.free_spans.appendAssumeCapacity(.{ .offset = 0, .count = self.capacity_faces });
    }

    pub fn uploadFaces(
        self: *const GpuFaceArena,
        queue: z.wgpu.QueueHandle,
        span: ArenaSpan,
        faces: []const meshing.FaceData,
    ) void {
        if (faces.len == 0 or span.count < faces.len) {
            return;
        }
        const byte_offset: u64 = @as(u64, span.offset) * @sizeOf(meshing.FaceData);
        z.wgpu.queueWriteBuffer(queue, self.buffer, byte_offset, sliceAsBytes(faces));
    }
};

/// Procedural 20-layer 16x16 RGBA8 pixel-art block texture array uploaded once to GPU.
pub const BlockTextureArray = struct {
    pub const tile_size: u32 = 16;
    pub const layer_count: u32 = meshing.BlockTextureLayer.layer_count;

    wgpu_tex: z.WgpuTexture,

    fn hashPixel(x: u32, y: u32, seed: u32) u32 {
        var h: u32 = x *% 374761393 +% y *% 668265263 +% seed *% 1442695041;
        h = (h ^ (h >> 13)) *% 1274126177;
        return h ^ (h >> 16);
    }

    fn clampU8(v: i32) u8 {
        if (v < 0) {
            return 0;
        }
        if (v > 255) {
            return 255;
        }
        return @intCast(v);
    }

    fn setRgba(
        buf: []u8,
        x: u32,
        y: u32,
        r: i32,
        g: i32,
        b: i32,
        a: u8,
    ) void {
        const idx: usize = (@as(usize, y) * tile_size + @as(usize, x)) * 4;
        buf[idx + 0] = clampU8(r);
        buf[idx + 1] = clampU8(g);
        buf[idx + 2] = clampU8(b);
        buf[idx + 3] = a;
    }

    fn synthesizeLayer(layer: meshing.BlockTextureLayer, out_pixels: []u8) void {
        const seed: u32 = @backingInt(layer) * 97 + 13;
        var y: u32 = 0;
        while (y < tile_size) : (y += 1) {
            var x: u32 = 0;
            while (x < tile_size) : (x += 1) {
                const h: u32 = hashPixel(x, y, seed);
                const noise: i32 = _i32(h & 31) - 15;
                const fine: i32 = _i32((h >> 8) & 15) - 7;

                switch (layer) {
                    .stone => {
                        const band: i32 = if (((x + y * 2) & 7) == 0) -10 else 0;
                        const base: i32 = 132 + noise + band;
                        setRgba(out_pixels, x, y, base, base + 2, base + 5, 255);
                    },
                    .dirt => {
                        const pebble: i32 = if ((h & 63) < 4) 24 else 0;
                        setRgba(out_pixels, x, y, 134 + noise + pebble, 94 + noise + pebble, 62 + fine + pebble, 255);
                    },
                    .grass_top => {
                        // Neutral light-gray texture tinted vibrantly by `FaceTintKind.grass` in FS.
                        const blade: i32 = if ((h & 7) == 0) 18 else 0;
                        const v: i32 = 212 + noise + blade;
                        setRgba(out_pixels, x, y, v, v, v, 255);
                    },
                    .grass_side => {
                        const overhang: u32 = 3 + (hashPixel(x, 0, 777) & 3);
                        if (y < overhang) {
                            const gv: i32 = 104 + noise;
                            setRgba(out_pixels, x, y, gv - 22, gv + 56, gv - 46, 255);
                        } else if (y == overhang) {
                            setRgba(out_pixels, x, y, 76 + fine, 114 + fine, 52 + fine, 255);
                        } else {
                            setRgba(out_pixels, x, y, 132 + noise, 92 + noise, 60 + fine, 255);
                        }
                    },
                    .sand => {
                        const ripple: i32 = if (((y + (x >> 2)) & 3) == 0) 8 else -4;
                        setRgba(out_pixels, x, y, 224 + fine + ripple, 206 + fine + ripple, 152 + fine, 255);
                    },
                    .snow => {
                        const sparkle: i32 = if ((h & 31) == 0) 12 else 0;
                        setRgba(out_pixels, x, y, 232 + fine + sparkle, 240 + fine + sparkle, 250 + sparkle, 255);
                    },
                    .water => {
                        const wave: i32 = if (((x + y) & 3) == 0) 20 else 0;
                        const v: i32 = 200 + fine + wave;
                        setRgba(out_pixels, x, y, v, v, v, 220);
                    },
                    .oak_bark => {
                        const groove: i32 = if ((x & 3) == 0) -24 else if ((x & 3) == 2) 12 else 0;
                        const grain: i32 = _i32(hashPixel(x, y >> 1, 31) & 15) - 8;
                        setRgba(out_pixels, x, y, 108 + groove + grain, 78 + groove + grain, 48 + groove, 255);
                    },
                    .oak_rings => {
                        const dx: i32 = _i32(x) - 7;
                        const dy: i32 = _i32(y) - 7;
                        const dist_sq: i32 = dx * dx + dy * dy;
                        const is_bark: bool = x == 0 or x == 15 or y == 0 or y == 15;
                        if (is_bark) {
                            setRgba(out_pixels, x, y, 92 + fine, 66 + fine, 40 + fine, 255);
                        } else if ((dist_sq & 8) != 0) {
                            setRgba(out_pixels, x, y, 162 + fine, 128 + fine, 82 + fine, 255);
                        } else {
                            setRgba(out_pixels, x, y, 188 + fine, 154 + fine, 104 + fine, 255);
                        }
                    },
                    .oak_leaves => {
                        const leaf_cluster: i32 = if (((x ^ y) & 3) == 0) 26 else -18;
                        const v: i32 = 196 + noise + leaf_cluster;
                        setRgba(out_pixels, x, y, v, v, v, 255);
                    },
                    .oak_planks => {
                        const seam: bool = (y & 3) == 0 or ((x == 7 and (y & 4) == 0) or (x == 15 and (y & 4) != 0));
                        const shade: i32 = if (seam) -38 else fine;
                        setRgba(out_pixels, x, y, 178 + shade, 136 + shade, 82 + shade, 255);
                    },
                    .cobblestone => {
                        const bx: u32 = (x + (y / 4) * 3) & 7;
                        const by: u32 = y & 3;
                        const mortar: bool = bx == 0 or by == 0;
                        const v: i32 = if (mortar) 72 + fine else 138 + noise;
                        setRgba(out_pixels, x, y, v, v + 2, v + 4, 255);
                    },
                    .glass => {
                        const border: bool = x == 0 or x == 15 or y == 0 or y == 15;
                        const glint: bool = (x + y == 7) or (x + y == 8 and x < 6);
                        if (border) {
                            setRgba(out_pixels, x, y, 195, 224, 238, 255);
                        } else if (glint) {
                            setRgba(out_pixels, x, y, 236, 248, 255, 235);
                        } else {
                            setRgba(out_pixels, x, y, 158, 206, 228, 120);
                        }
                    },
                    .oak_fence => {
                        const post: bool = (x >= 5 and x <= 10) or (y >= 4 and y <= 6) or (y >= 10 and y <= 12);
                        const v: i32 = if (post) 166 + fine else 112 + fine;
                        setRgba(out_pixels, x, y, v, v - 36, v - 76, 255);
                    },
                    .torch => {
                        const in_flame: bool = x >= 5 and x <= 10 and y >= 2 and y <= 7;
                        const in_stick: bool = x >= 6 and x <= 9 and y >= 8;
                        if (in_flame) {
                            const core: bool = x >= 6 and x <= 9 and y >= 4 and y <= 6;
                            if (core) {
                                setRgba(out_pixels, x, y, 255, 248, 180, 255);
                            } else {
                                setRgba(out_pixels, x, y, 255, 168, 48, 255);
                            }
                        } else if (in_stick) {
                            setRgba(out_pixels, x, y, 146 + fine, 102 + fine, 56 + fine, 255);
                        } else {
                            setRgba(out_pixels, x, y, 52, 42, 34, 255);
                        }
                    },
                    .coal_ore => {
                        const is_ore: bool = ((h & 15) < 3) and x >= 2 and x <= 13 and y >= 2 and y <= 13;
                        if (is_ore) {
                            setRgba(out_pixels, x, y, 28 + fine, 30 + fine, 34 + fine, 255);
                        } else {
                            const v: i32 = 130 + noise;
                            setRgba(out_pixels, x, y, v, v + 2, v + 4, 255);
                        }
                    },
                    .iron_ore => {
                        const is_ore: bool = ((h & 15) < 3) and x >= 2 and x <= 13 and y >= 2 and y <= 13;
                        if (is_ore) {
                            setRgba(out_pixels, x, y, 214 + fine, 178 + fine, 146 + fine, 255);
                        } else {
                            const v: i32 = 130 + noise;
                            setRgba(out_pixels, x, y, v, v + 2, v + 4, 255);
                        }
                    },
                    .gold_ore => {
                        const is_ore: bool = ((h & 15) < 3) and x >= 2 and x <= 13 and y >= 2 and y <= 13;
                        if (is_ore) {
                            setRgba(out_pixels, x, y, 246 + fine, 206 + fine, 64 + fine, 255);
                        } else {
                            const v: i32 = 130 + noise;
                            setRgba(out_pixels, x, y, v, v + 2, v + 4, 255);
                        }
                    },
                    .bedrock => {
                        const dark: i32 = 36 + noise * 2;
                        setRgba(out_pixels, x, y, dark, dark, dark + 6, 255);
                    },
                    .ice => {
                        const streak: i32 = if (((x + y) & 7) == 0) 28 else 0;
                        setRgba(out_pixels, x, y, 168 + fine + streak, 212 + fine + streak, 244 + streak, 255);
                    },
                }
            }
        }
    }

    pub fn init(device: z.wgpu.DeviceHandle, queue: z.wgpu.QueueHandle) BlockTextureArray {
        const tex: z.wgpu.TextureHandle = z.wgpu.createTexture(device, .{
            .width = tile_size,
            .height = tile_size,
            .format = .rgba8_unorm,
            .usage = .{ .texture_binding = true, .copy_dst = true },
            .array_layers = layer_count,
            .label = "cubyz_block_atlas_array",
        });
        const view: z.wgpu.TextureViewHandle = z.wgpu.createTextureViewArray(tex, layer_count);
        const sampler: z.wgpu.SamplerHandle = z.wgpu.createSampler(device, .{
            .mag_filter_linear = false,
            .min_filter_linear = false,
            .address_mode = .repeat,
            .mipmap_filter_linear = false,
        });

        var layer_pixels: [tile_size * tile_size * 4]u8 = undefined;
        z.wgpu.beginUploadBatch(queue);
        var layer_idx: u32 = 0;
        while (layer_idx < layer_count) : (layer_idx += 1) {
            const layer_enum: meshing.BlockTextureLayer = @fromBackingInt(@as(u16, @intCast(layer_idx)));
            synthesizeLayer(layer_enum, &layer_pixels);
            z.wgpu.queueWriteTextureLayer(
                queue,
                tex,
                0,
                0,
                tile_size,
                tile_size,
                tile_size * 4,
                &layer_pixels,
                0,
                layer_idx,
            );
        }
        z.wgpu.endUploadBatch(queue);

        return .{
            .wgpu_tex = .{
                .handle = tex,
                .view = view,
                .sampler = sampler,
                .width = tile_size,
                .height = tile_size,
            },
        };
    }

    pub fn deinit(self: *BlockTextureArray) void {
        if (self.wgpu_tex.sampler != .invalid) {
            z.wgpu.destroySampler(self.wgpu_tex.sampler);
            self.wgpu_tex.sampler = .invalid;
        }
        if (self.wgpu_tex.view != .invalid) {
            z.wgpu.destroyTextureView(self.wgpu_tex.view);
            self.wgpu_tex.view = .invalid;
        }
        if (self.wgpu_tex.handle != .invalid) {
            z.wgpu.destroyTexture(self.wgpu_tex.handle);
            self.wgpu_tex.handle = .invalid;
        }
    }
};

/// 512x256 (8x4 grid of 64x64) 3D isometric pixel-art block & item icon atlas baked once from
/// `BlockTextureArray` layers and registered with `f.gl` for `game_ui.zig`'s hotbar & inventory.
pub const BlockIconBaker = struct {
    pub const tile_px: u32 = 64;
    pub const width: u32 = meshing.ItemIconSlot.atlas_cols * tile_px;
    pub const height: u32 = meshing.ItemIconSlot.atlas_rows * tile_px;

    texture: z.WgpuTexture,
    tex_id: u32,

    fn putTilePx(
        atlas: []u8,
        slot: meshing.ItemIconSlot,
        x: u32,
        y: u32,
        r: u8,
        g: u8,
        b: u8,
        a: u8,
    ) void {
        if (x >= tile_px or y >= tile_px) {
            return;
        }
        const slot_idx: u32 = @backingInt(slot);
        const gx: u32 = (slot_idx % meshing.ItemIconSlot.atlas_cols) * tile_px + x;
        const gy: u32 = (slot_idx / meshing.ItemIconSlot.atlas_cols) * tile_px + y;
        const idx: usize = (@as(usize, gy) * @as(usize, width) + @as(usize, gx)) * 4;
        atlas[idx + 0] = r;
        atlas[idx + 1] = g;
        atlas[idx + 2] = b;
        atlas[idx + 3] = a;
    }

    fn getTileAlpha(atlas: []const u8, slot: meshing.ItemIconSlot, x: i32, y: i32) u8 {
        if (x < 0 or y < 0 or x >= @as(i32, tile_px) or y >= @as(i32, tile_px)) {
            return 0;
        }
        const slot_idx: u32 = @backingInt(slot);
        const gx: u32 = (slot_idx % meshing.ItemIconSlot.atlas_cols) * tile_px + _u32(x);
        const gy: u32 = (slot_idx / meshing.ItemIconSlot.atlas_cols) * tile_px + _u32(y);
        const idx: usize = (@as(usize, gy) * @as(usize, width) + @as(usize, gx)) * 4;
        return atlas[idx + 3];
    }

    fn addCrispOutline(atlas: []u8, slot: meshing.ItemIconSlot) void {
        var mask: [tile_px * tile_px]bool = @splat(false);
        var y: i32 = 0;
        while (y < @as(i32, tile_px)) : (y += 1) {
            var x: i32 = 0;
            while (x < @as(i32, tile_px)) : (x += 1) {
                if (getTileAlpha(atlas, slot, x, y) >= 40) {
                    continue;
                }
                const touches: bool = getTileAlpha(atlas, slot, x - 1, y) >= 40 or
                    getTileAlpha(atlas, slot, x + 1, y) >= 40 or
                    getTileAlpha(atlas, slot, x, y - 1) >= 40 or
                    getTileAlpha(atlas, slot, x, y + 1) >= 40;
                if (touches) {
                    mask[_usize(y) * tile_px + _usize(x)] = true;
                }
            }
        }
        var py: u32 = 0;
        while (py < tile_px) : (py += 1) {
            var px: u32 = 0;
            while (px < tile_px) : (px += 1) {
                if (mask[@as(usize, py) * tile_px + @as(usize, px)]) {
                    putTilePx(atlas, slot, px, py, 14, 18, 24, 232);
                }
            }
        }
    }

    fn scaleChannel(v: u8, mult: f32) u8 {
        const fval: f32 = _f32(v) * mult;
        const clamped: f32 = clamp01(fval / 255.0) * 255.0;
        return @trunc(clamped);
    }

    fn sampleLayer(
        layers: *const [BlockTextureArray.layer_count][1024]u8,
        layer: meshing.BlockTextureLayer,
        u: f32,
        v: f32,
    ) [4]u8 {
        const tx: u32 = @min(trunci(u32, clamp01(u) * 15.99), 15);
        const ty: u32 = @min(trunci(u32, clamp01(v) * 15.99), 15);
        const idx: usize = (@as(usize, ty) * 16 + @as(usize, tx)) * 4;
        const src: *const [1024]u8 = &layers[@backingInt(layer)];
        return .{ src[idx + 0], src[idx + 1], src[idx + 2], src[idx + 3] };
    }

    /// Render a mathematically exact gap-free 3D isometric lit voxel cube into `slot`.
    fn bakeIsometricCube(
        atlas: []u8,
        layers: *const [BlockTextureArray.layer_count][1024]u8,
        slot: meshing.ItemIconSlot,
        top_layer: meshing.BlockTextureLayer,
        side_layer: meshing.BlockTextureLayer,
        top_tint: [3]f32,
        side_tint: [3]f32,
    ) void {
        const cx: f32 = 32.0;
        const cy: f32 = 32.0;
        const hx: f32 = 22.0;
        const hy: f32 = 12.0;
        const vh: f32 = 24.0;

        var py: u32 = 0;
        while (py < tile_px) : (py += 1) {
            const fy: f32 = _f32(py) + 0.5;
            var px: u32 = 0;
            while (px < tile_px) : (px += 1) {
                const fx: f32 = _f32(px) + 0.5;

                // 1. Top diamond face (`z = +1`).
                const rx: f32 = (fx - cx) / hx;
                const ry: f32 = (fy - (cy - hy * 2.0)) / hy;
                const tu: f32 = (ry + rx) * 0.5;
                const tv: f32 = (ry - rx) * 0.5;
                if (tu >= 0.0 and tu <= 1.0 and tv >= 0.0 and tv <= 1.0) {
                    const texel: [4]u8 = sampleLayer(layers, top_layer, tu, tv);
                    putTilePx(
                        atlas,
                        slot,
                        px,
                        py,
                        scaleChannel(texel[0], top_tint[0] * 1.06),
                        scaleChannel(texel[1], top_tint[1] * 1.06),
                        scaleChannel(texel[2], top_tint[2] * 1.06),
                        @max(texel[3], 185),
                    );
                    continue;
                }

                // 2. Left front face (`x` from `cx - hx` to `cx`).
                if (fx >= cx - hx and fx < cx) {
                    const lu: f32 = (fx - (cx - hx)) / hx;
                    const edge_y: f32 = (cy - hy) + lu * hy;
                    const lv: f32 = (fy - edge_y) / vh;
                    if (lv >= 0.0 and lv <= 1.0) {
                        const texel: [4]u8 = sampleLayer(layers, side_layer, lu, lv);
                        putTilePx(
                            atlas,
                            slot,
                            px,
                            py,
                            scaleChannel(texel[0], side_tint[0] * 0.84),
                            scaleChannel(texel[1], side_tint[1] * 0.84),
                            scaleChannel(texel[2], side_tint[2] * 0.84),
                            @max(texel[3], 185),
                        );
                        continue;
                    }
                }

                // 3. Right front face (`x` from `cx` to `cx + hx`).
                if (fx >= cx and fx <= cx + hx) {
                    const ru: f32 = (fx - cx) / hx;
                    const edge_y: f32 = cy - ru * hy;
                    const rv: f32 = (fy - edge_y) / vh;
                    if (rv >= 0.0 and rv <= 1.0) {
                        const texel: [4]u8 = sampleLayer(layers, side_layer, ru, rv);
                        putTilePx(
                            atlas,
                            slot,
                            px,
                            py,
                            scaleChannel(texel[0], side_tint[0] * 0.62),
                            scaleChannel(texel[1], side_tint[1] * 0.62),
                            scaleChannel(texel[2], side_tint[2] * 0.62),
                            @max(texel[3], 185),
                        );
                    }
                }
            }
        }
        addCrispOutline(atlas, slot);
    }

    fn fillRect(
        atlas: []u8,
        slot: meshing.ItemIconSlot,
        x0: u32,
        y0: u32,
        w: u32,
        h: u32,
        col: [4]u8,
    ) void {
        var dy: u32 = 0;
        while (dy < h) : (dy += 1) {
            var dx: u32 = 0;
            while (dx < w) : (dx += 1) {
                putTilePx(atlas, slot, x0 + dx, y0 + dy, col[0], col[1], col[2], col[3]);
            }
        }
    }

    fn bakeTorchIcon(atlas: []u8, slot: meshing.ItemIconSlot) void {
        // Warm subtle radial glow behind flame tip.
        var py: u32 = 6;
        while (py < 34) : (py += 1) {
            var px: u32 = 18;
            while (px < 46) : (px += 1) {
                const dx: f32 = _f32(px) - 32.0;
                const dy: f32 = _f32(py) - 18.0;
                const d: f32 = @sqrt(dx * dx + dy * dy);
                if (d < 13.0) {
                    const a: u8 = @trunc(clamp01(1.0 - d / 13.0) * 110.0);
                    putTilePx(atlas, slot, px, py, 255, 190, 64, a);
                }
            }
        }
        fillRect(atlas, slot, 27, 24, 10, 32, .{ 132, 88, 46, 255 });
        fillRect(atlas, slot, 27, 24, 4, 32, .{ 164, 114, 62, 255 });
        fillRect(atlas, slot, 34, 24, 3, 32, .{ 96, 62, 32, 255 });
        fillRect(atlas, slot, 25, 13, 14, 13, .{ 255, 152, 36, 255 });
        fillRect(atlas, slot, 27, 15, 10, 10, .{ 255, 224, 82, 255 });
        fillRect(atlas, slot, 29, 17, 6, 6, .{ 255, 252, 214, 255 });
        addCrispOutline(atlas, slot);
    }

    fn bakeFenceIcon(atlas: []u8, slot: meshing.ItemIconSlot) void {
        // Twin oak posts + horizontal slats with bevel highlights.
        fillRect(atlas, slot, 14, 14, 11, 38, .{ 154, 112, 66, 255 });
        fillRect(atlas, slot, 14, 14, 4, 38, .{ 186, 142, 88, 255 });
        fillRect(atlas, slot, 39, 14, 11, 38, .{ 138, 98, 56, 255 });
        fillRect(atlas, slot, 39, 14, 4, 38, .{ 172, 128, 76, 255 });
        fillRect(atlas, slot, 10, 22, 44, 7, .{ 176, 132, 80, 255 });
        fillRect(atlas, slot, 10, 36, 44, 7, .{ 162, 120, 72, 255 });
        addCrispOutline(atlas, slot);
    }

    fn bakePickaxeIcon(atlas: []u8, slot: meshing.ItemIconSlot) void {
        // Classic 45-degree forged pickaxe: oak shaft, gold collar, curved twin-tip steel head.
        var step: u32 = 0;
        while (step < 34) : (step += 1) {
            const sx: u32 = 12 + step;
            const sy: u32 = 48 - step;
            fillRect(atlas, slot, sx, sy, 6, 6, .{ 138, 94, 48, 255 });
            fillRect(atlas, slot, sx, sy, 3, 3, .{ 176, 126, 70, 255 });
        }
        // Forged gold guard collar at head junction.
        fillRect(atlas, slot, 38, 16, 10, 10, .{ 238, 194, 62, 255 });
        fillRect(atlas, slot, 38, 16, 5, 5, .{ 255, 230, 128, 255 });
        // Curved steel pickaxe head arch from upper-left to lower-right.
        const head_pts = [_][2]u32{
            .{ 16, 12 },
            .{ 21, 10 },
            .{ 27, 9 },
            .{ 33, 10 },
            .{ 39, 12 },
            .{ 44, 16 },
            .{ 48, 21 },
            .{ 51, 27 },
            .{ 52, 33 },
            .{ 51, 39 },
            .{ 49, 45 },
        };
        for (head_pts, 0..) |pt, idx| {
            const is_tip: bool = idx == 0 or idx == head_pts.len - 1;
            const sz: u32 = if (is_tip) 6 else 8;
            fillRect(atlas, slot, pt[0], pt[1], sz, sz, .{ 176, 190, 210, 255 });
            fillRect(atlas, slot, pt[0], pt[1], sz - 3, sz - 3, .{ 228, 238, 250, 255 });
        }
        addCrispOutline(atlas, slot);
    }

    fn bakeIngotIcon(
        atlas: []u8,
        slot: meshing.ItemIconSlot,
        hi: [3]u8,
        mid: [3]u8,
        lo: [3]u8,
    ) void {
        var py: u32 = 20;
        while (py < 46) : (py += 1) {
            var px: u32 = 10;
            while (px < 54) : (px += 1) {
                const skew: i32 = _i32(px) - _i32(py / 2);
                const inside: bool = skew >= 0 and skew <= 32;
                if (!inside) {
                    continue;
                }
                const col: [3]u8 = if (py < 28) hi else if (py < 38) mid else lo;
                putTilePx(atlas, slot, px, py, col[0], col[1], col[2], 255);
            }
        }
        addCrispOutline(atlas, slot);
    }

    fn bakeCoalIcon(atlas: []u8, slot: meshing.ItemIconSlot) void {
        var py: u32 = 14;
        while (py < 50) : (py += 1) {
            var px: u32 = 14;
            while (px < 50) : (px += 1) {
                const dx: f32 = (_f32(px) - 32.0) / 16.0;
                const dy: f32 = (_f32(py) - 32.0) / 14.0;
                if (dx * dx + dy * dy <= 0.92) {
                    const shade: i32 = if (px + py < 56) 72 else if (px + py < 70) 48 else 30;
                    const grain: i32 = _i32(((px * 13 + py * 29) & 7)) * 2;
                    const v: u8 = BlockTextureArray.clampU8(shade + grain);
                    putTilePx(atlas, slot, px, py, v, v + 2, v + 5, 255);
                }
            }
        }
        addCrispOutline(atlas, slot);
    }

    fn bakeStickIcon(atlas: []u8, slot: meshing.ItemIconSlot) void {
        var step: u32 = 0;
        while (step < 38) : (step += 1) {
            const sx: u32 = 12 + step;
            const sy: u32 = 48 - step;
            fillRect(atlas, slot, sx, sy, 6, 6, .{ 144, 102, 54, 255 });
            fillRect(atlas, slot, sx, sy, 3, 3, .{ 184, 138, 82, 255 });
        }
        addCrispOutline(atlas, slot);
    }

    pub fn init(gpa: Allocator, f: *z.Frame) Allocator.Error!BlockIconBaker {
        var layers: [BlockTextureArray.layer_count][1024]u8 = undefined;
        var li: u32 = 0;
        while (li < BlockTextureArray.layer_count) : (li += 1) {
            const layer_enum: meshing.BlockTextureLayer = @fromBackingInt(@as(u16, @intCast(li)));
            BlockTextureArray.synthesizeLayer(layer_enum, &layers[li]);
        }

        const byte_count: usize = @as(usize, width) * @as(usize, height) * 4;
        const pixels: []u8 = try gpa.alloc(u8, byte_count);
        defer gpa.free(pixels);
        @memset(pixels, 0);

        const white: [3]f32 = .{ 1.0, 1.0, 1.0 };
        const grass_t: [3]f32 = .{ 0.56, 0.88, 0.40 };
        const leaf_t: [3]f32 = .{ 0.44, 0.80, 0.36 };
        const water_t: [3]f32 = .{ 0.24, 0.62, 0.96 };

        bakeIsometricCube(pixels, &layers, .stone, .stone, .stone, white, white);
        bakeIsometricCube(pixels, &layers, .dirt, .dirt, .dirt, white, white);
        bakeIsometricCube(pixels, &layers, .grass, .grass_top, .grass_side, grass_t, white);
        bakeIsometricCube(pixels, &layers, .sand, .sand, .sand, white, white);
        bakeIsometricCube(pixels, &layers, .snow, .snow, .snow, white, white);
        bakeIsometricCube(pixels, &layers, .water, .water, .water, water_t, water_t);
        bakeIsometricCube(pixels, &layers, .oak_log, .oak_rings, .oak_bark, white, white);
        bakeIsometricCube(pixels, &layers, .oak_leaves, .oak_leaves, .oak_leaves, leaf_t, leaf_t);
        bakeIsometricCube(pixels, &layers, .oak_planks, .oak_planks, .oak_planks, white, white);
        bakeIsometricCube(pixels, &layers, .cobblestone, .cobblestone, .cobblestone, white, white);
        bakeIsometricCube(pixels, &layers, .glass, .glass, .glass, white, white);
        bakeFenceIcon(pixels, .oak_fence);
        bakeTorchIcon(pixels, .torch);
        bakeIsometricCube(pixels, &layers, .coal_ore, .coal_ore, .coal_ore, white, white);
        bakeIsometricCube(pixels, &layers, .iron_ore, .iron_ore, .iron_ore, white, white);
        bakeIsometricCube(pixels, &layers, .gold_ore, .gold_ore, .gold_ore, white, white);
        bakeIsometricCube(pixels, &layers, .bedrock, .bedrock, .bedrock, white, white);
        bakeIsometricCube(pixels, &layers, .ice, .ice, .ice, white, white);
        bakePickaxeIcon(pixels, .forged_pickaxe);
        bakeCoalIcon(pixels, .coal);
        bakeIngotIcon(pixels, .iron_ingot, .{ 236, 242, 248 }, .{ 190, 200, 212 }, .{ 126, 136, 148 });
        bakeIngotIcon(pixels, .gold_ingot, .{ 255, 232, 118 }, .{ 242, 190, 52 }, .{ 176, 126, 24 });
        bakeStickIcon(pixels, .stick);

        const img: z.Image = .{
            .data = pixels.ptr,
            .width = @intCast(width),
            .height = @intCast(height),
            .mipmaps = 1,
            .format = 7, // RGBA8
        };
        const texture: z.WgpuTexture = z.loadTextureFromImage(f.gl, img);
        const tex_id: u32 = z.registerTexture(f.gl, texture);

        return .{
            .texture = texture,
            .tex_id = tex_id,
        };
    }

    pub fn deinit(self: *BlockIconBaker) void {
        self.texture.deinit();
    }
};

/// Smooth day/sunset/night atmosphere palette shared by `sky_dome` and `chunk_opaque` fog.
pub const AtmospherePalette = struct {
    sun_dir: Vec,
    sun_color: Vec,
    sky_ambient: Vec,
    zenith_color: Vec,
    horizon_color: Vec,
    ground_color: Vec,
    day_brightness: f32,
    sunset_amount: f32,
};

fn mixF32(a: f32, b: f32, t: f32) f32 {
    return lerp(a, b, t);
}

pub fn evaluateAtmosphere(day_phase: f32) AtmospherePalette {
    // day_phase in [0, 1]: 0.25 = sunrise, 0.50 = noon, 0.75 = sunset, 0.0 = midnight.
    const angle: f32 = (day_phase - 0.25) * 2.0 * pi;
    const sun_z: f32 = sinRad(angle);
    const sun_x: f32 = cosRad(angle) * 0.85;
    const sun_y: f32 = 0.38;
    const sun_dir: Vec = normalize3(vec(sun_x, sun_y, sun_z));

    const day_t: f32 = clamp01((sun_z + 0.14) / 0.52);
    const sunset_t: f32 = clamp01(1.0 - @abs(sun_z - 0.06) / 0.28);

    const zenith_r: f32 = mixF32(0.03, 0.22, day_t) + sunset_t * 0.16;
    const zenith_g: f32 = mixF32(0.05, 0.48, day_t) + sunset_t * 0.04;
    const zenith_b: f32 = mixF32(0.12, 0.88, day_t) - sunset_t * 0.18;

    const hor_r: f32 = mixF32(0.06, 0.64, day_t) + sunset_t * 0.34;
    const hor_g: f32 = mixF32(0.08, 0.80, day_t) + sunset_t * 0.08;
    const hor_b: f32 = mixF32(0.16, 0.94, day_t) - sunset_t * 0.36;

    const gnd_r: f32 = mixF32(0.04, 0.28, day_t);
    const gnd_g: f32 = mixF32(0.05, 0.34, day_t);
    const gnd_b: f32 = mixF32(0.09, 0.40, day_t);

    const sun_r: f32 = mixF32(0.28, 1.00, day_t) + sunset_t * 0.14;
    const sun_g: f32 = mixF32(0.32, 0.96, day_t) - sunset_t * 0.24;
    const sun_b: f32 = mixF32(0.45, 0.86, day_t) - sunset_t * 0.44;

    const amb_r: f32 = mixF32(0.14, 0.42, day_t) + sunset_t * 0.08;
    const amb_g: f32 = mixF32(0.17, 0.50, day_t);
    const amb_b: f32 = mixF32(0.28, 0.64, day_t) - sunset_t * 0.12;

    return .{
        .sun_dir = vec4(sun_dir[0], sun_dir[1], sun_dir[2], 0.0),
        .sun_color = vec4(clamp01(sun_r), clamp01(sun_g), clamp01(sun_b), 1.0),
        .sky_ambient = vec4(clamp01(amb_r), clamp01(amb_g), clamp01(amb_b), 1.0),
        .zenith_color = vec4(clamp01(zenith_r), clamp01(zenith_g), clamp01(zenith_b), 1.0),
        .horizon_color = vec4(clamp01(hor_r), clamp01(hor_g), clamp01(hor_b), 1.0),
        .ground_color = vec4(clamp01(gnd_r), clamp01(gnd_g), clamp01(gnd_b), 1.0),
        .day_brightness = mixF32(0.22, 1.00, day_t),
        .sunset_amount = sunset_t,
    };
}

/// Extract the 6 normalized inward-facing frustum planes from a column-major WebGPU/Vulkan `[0, 1]`
/// `view_proj` matrix (`dot(n, p) + d >= 0` means inside the frustum).
pub fn extractFrustumPlanes(view_proj: Mat) [6]Vec {
    const r0: Vec = vec4(view_proj[0][0], view_proj[1][0], view_proj[2][0], view_proj[3][0]);
    const r1: Vec = vec4(view_proj[0][1], view_proj[1][1], view_proj[2][1], view_proj[3][1]);
    const r2: Vec = vec4(view_proj[0][2], view_proj[1][2], view_proj[2][2], view_proj[3][2]);
    const r3: Vec = vec4(view_proj[0][3], view_proj[1][3], view_proj[2][3], view_proj[3][3]);

    const raw: [6]Vec = .{
        r3 + r0, // left
        r3 - r0, // right
        r3 + r1, // bottom
        r3 - r1, // top
        r2, // near (z >= 0)
        r3 - r2, // far (z <= w)
    };

    var out: [6]Vec = undefined;
    for (raw, 0..) |pl, idx| {
        const len: f32 = length3(pl);
        if (len > 1.0e-6) {
            out[idx] = vec4(pl[0] / len, pl[1] / len, pl[2] / len, pl[3] / len);
        } else {
            out[idx] = vec4(0.0, 0.0, 0.0, 1.0);
        }
    }
    return out;
}

/// GPU-side slot tracking one uploaded chunk mesh inside `WorldRenderer`.
const GpuChunkSlot = struct {
    pos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 },
    opaque_span: ArenaSpan = .{ .offset = 0, .count = 0 },
    transparent_span: ArenaSpan = .{ .offset = 0, .count = 0 },
    bounds: meshing.MeshBounds = .{},
    uploaded_revision: u64 = 0,
    active: bool = false,
};

/// Render statistics returned to `game_ui.zig`'s F3 debug overlay each frame.
pub const RenderStats = struct {
    resident_gpu_chunks: u32 = 0,
    visible_chunks: u32 = 0,
    drawn_faces: u64 = 0,
    transparent_faces: u64 = 0,
    arena_used_faces: u32 = 0,
    arena_capacity_faces: u32 = default_face_arena_capacity,
    transparent_arena_used_faces: u32 = 0,
    entity_boxes_drawn: u32 = 0,
    held_boxes_drawn: u32 = 0,
    using_gpu_indirect: bool = false,
    using_dual_source: bool = false,
    bloom_active: bool = true,
    eye_in_water: bool = false,
};

/// Self-contained pipeline + shader-module bundle cleaned up explicitly in `deinit`.
const CustomPipeline = struct {
    vs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    fs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    handle: z.wgpu.RenderPipelineHandle = .invalid,

    fn init(
        gpa: Allocator,
        f: *z.GpuFrame,
        vs_wgsl: []const u8,
        fs_wgsl: []const u8,
        bgls: [4]z.wgpu.BindGroupLayoutHandle,
        group_count: usize,
        blend: z.wgpu.BlendMode,
        depth: z.wgpu.DepthMode,
        cull: z.wgpu.CullMode,
        color_format: z.wgpu.TextureFormat,
        depth_format: z.wgpu.TextureFormat,
        label: []const u8,
    ) Allocator.Error!CustomPipeline {
        const vs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(f.device, vs_wgsl, label);
        const fs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(f.device, fs_wgsl, label);

        var resolved_bgls: [4]z.wgpu.BindGroupLayoutHandle = bgls;
        var owned_empty: [4]bool = @splat(false);
        const empty_blob: []const u8 = try z.gpu.encodeBindGroupLayoutEntries(gpa, &.{});
        defer gpa.free(empty_blob);

        var gi: usize = 0;
        while (gi < group_count) : (gi += 1) {
            if (resolved_bgls[gi] == .invalid) {
                resolved_bgls[gi] = z.wgpu.createBindGroupLayout(f.device, empty_blob, "cubyz_empty_bgl");
                owned_empty[gi] = true;
            }
        }
        defer {
            var di: usize = 0;
            while (di < group_count) : (di += 1) {
                if (owned_empty[di] and resolved_bgls[di] != .invalid) {
                    z.wgpu.destroyBindGroupLayout(resolved_bgls[di]);
                }
            }
        }

        const pl: z.wgpu.PipelineLayoutHandle = z.wgpu.createPipelineLayout(
            f.device,
            resolved_bgls[0..group_count],
            label,
        );
        defer z.wgpu.destroyPipelineLayout(pl);

        const state_combo: z.gpu.StateCombo = .fromParts(
            .triangle_list,
            blend,
            depth,
            cull,
            color_format,
            depth_format,
            1,
        );
        const pdesc: z.gpu.RenderPipelineDescriptor = .{
            .vertex_buffer_layouts = &.{},
            .vs_entry_point = "entry",
            .fs_entry_point = "entry",
            .state = state_combo,
        };
        const blob: []const u8 = try z.gpu.encodeRenderPipelineDescriptor(gpa, pdesc);
        defer gpa.free(blob);

        const pipe: z.wgpu.RenderPipelineHandle = z.wgpu.createRenderPipeline(
            f.device,
            pl,
            vs_mod,
            fs_mod,
            blob,
            label,
        );
        return .{
            .vs_mod = vs_mod,
            .fs_mod = fs_mod,
            .handle = pipe,
        };
    }

    fn deinit(self: *CustomPipeline) void {
        if (self.handle != .invalid) {
            z.wgpu.destroyRenderPipeline(self.handle);
            self.handle = .invalid;
        }
        if (self.vs_mod != .invalid) {
            z.wgpu.destroyShaderModule(self.vs_mod);
            self.vs_mod = .invalid;
        }
        if (self.fs_mod != .invalid) {
            z.wgpu.destroyShaderModule(self.fs_mod);
            self.fs_mod = .invalid;
        }
    }
};

/// Top-level zero-global 3D voxel world renderer owned by `ClientApp.AppState`.
pub const WorldRenderer = struct {
    allocator: Allocator,
    caps: z.wgpu.DeviceCapabilities,
    faces_arena: GpuFaceArena,
    transparent_arena: GpuFaceArena,
    block_atlas: BlockTextureArray,
    icon_baker: BlockIconBaker,

    hdr_scene_rt: z.RenderTexture,
    bloom_a_rt: z.RenderTexture,
    bloom_b_rt: z.RenderTexture,
    hdr_width: u32,
    hdr_height: u32,
    bloom_primed: bool = false,

    chunk_desc_buf: z.wgpu.BufferHandle,
    indirect_cmds_buf: z.wgpu.BufferHandle,
    indirect_loan_count: u32 = 0,
    cull_pipe: z.Compute(cubyz_compute),

    chunk_vs_res: z.shader.Resources(chunk_vs_io),
    chunk_fs_res: z.shader.Resources(chunk_fs_io),
    chunk_pipeline: CustomPipeline,

    chunk_trans_vs_res: z.shader.Resources(chunk_vs_io),
    chunk_trans_dual_fs_res: z.shader.Resources(chunk_trans_dual_fs_io),
    chunk_trans_alpha_fs_res: z.shader.Resources(chunk_trans_alpha_fs_io),
    chunk_trans_dual_pipe: CustomPipeline = .{},
    chunk_trans_alpha_pipe: CustomPipeline,

    entity_world_buf: z.wgpu.BufferHandle,
    entity_held_buf: z.wgpu.BufferHandle,
    entity_world_vs_res: z.shader.Resources(entity_vs_io),
    entity_world_fs_res: z.shader.Resources(entity_fs_io),
    entity_held_vs_res: z.shader.Resources(entity_vs_io),
    entity_held_fs_res: z.shader.Resources(entity_fs_io),
    entity_pipeline: CustomPipeline,

    sky_vs_res: z.shader.Resources(sky_vs_io),
    sky_fs_res: z.shader.Resources(sky_fs_io),
    sky_pipeline: CustomPipeline,

    sel_vs_res: z.shader.Resources(sel_vs_io),
    sel_fs_res: z.shader.Resources(sel_fs_io),
    sel_pipeline: CustomPipeline,

    bloom_bright_fs_res: z.shader.Resources(hdr_bright_fs_io),
    bloom_blur_h_fs_res: z.shader.Resources(hdr_blur_fs_io),
    bloom_blur_v_fs_res: z.shader.Resources(hdr_blur_fs_io),
    hdr_comp_fs_res: z.shader.Resources(hdr_comp_fs_io),
    bloom_bright_pipe: CustomPipeline,
    bloom_blur_pipe: CustomPipeline,
    hdr_comp_pipe: CustomPipeline,

    slots: []GpuChunkSlot,
    pos_to_slot: HashMapUnmanaged(voxel.ChunkPosition, u32, voxel.ChunkPosition.HashContext, 80) = .empty,
    active_slot_high_water: u32 = 0,

    // Reusable host-side staging slices (zero per-frame heap allocations).
    staging_origins: []Vec,
    staging_aabb_min: []Vec,
    staging_aabb_max: []Vec,
    staging_ranges: []u32,
    staging_trans_order: []u32,
    staging_trans_dist_sq: []f32,
    staging_world_boxes: []entities_fx.OrientedBoxInstance,
    staging_held_boxes: []entities_fx.OrientedBoxInstance,
    last_stats: RenderStats = .{},

    const HdrTargetSet = struct {
        scene: z.RenderTexture,
        bloom_a: z.RenderTexture,
        bloom_b: z.RenderTexture,
    };

    fn createHdrRenderTextures(
        device: z.wgpu.DeviceHandle,
        hdr_w: u32,
        hdr_h: u32,
    ) HdrTargetSet {
        const half_w: u32 = @max(hdr_w / 2, 1);
        const half_h: u32 = @max(hdr_h / 2, 1);
        return .{
            .scene = z.RenderTexture.create(device, .{
                .width = hdr_w,
                .height = hdr_h,
                .format = .rgba16_float,
                .with_depth = true,
                .depth_format = .depth24_plus,
                .label = "cubyz_hdr_scene",
            }),
            .bloom_a = z.RenderTexture.create(device, .{
                .width = half_w,
                .height = half_h,
                .format = .rgba16_float,
                .with_depth = false,
                .label = "cubyz_bloom_a",
            }),
            .bloom_b = z.RenderTexture.create(device, .{
                .width = half_w,
                .height = half_h,
                .format = .rgba16_float,
                .with_depth = false,
                .label = "cubyz_bloom_b",
            }),
        };
    }

    pub fn init(
        gpa: Allocator,
        f: *z.Frame,
        caps: z.wgpu.DeviceCapabilities,
    ) !WorldRenderer {
        const max_slots: usize = cubyz_compute.max_chunk_slots;
        const hdr_w: u32 = if (f.gpu.depth_width > 0) f.gpu.depth_width else 1280;
        const hdr_h: u32 = if (f.gpu.depth_height > 0) f.gpu.depth_height else 720;

        var faces_arena: GpuFaceArena = try .init(gpa, f.gpu.device, default_face_arena_capacity);
        errdefer faces_arena.deinit();

        var transparent_arena: GpuFaceArena = try .init(gpa, f.gpu.device, default_transparent_arena_capacity);
        errdefer transparent_arena.deinit();

        var block_atlas: BlockTextureArray = .init(f.gpu.device, f.gpu.queue);
        errdefer block_atlas.deinit();

        var icon_baker: BlockIconBaker = try .init(gpa, f);
        errdefer icon_baker.deinit();

        const rts: HdrTargetSet = createHdrRenderTextures(f.gpu.device, hdr_w, hdr_h);
        var hdr_scene_rt: z.RenderTexture = rts.scene;
        errdefer hdr_scene_rt.deinit();
        var bloom_a_rt: z.RenderTexture = rts.bloom_a;
        errdefer bloom_a_rt.deinit();
        var bloom_b_rt: z.RenderTexture = rts.bloom_b;
        errdefer bloom_b_rt.deinit();

        const chunk_desc_bytes: u64 = @as(u64, max_slots) * @sizeOf(Vec);
        const chunk_desc_buf: z.wgpu.BufferHandle = z.wgpu.createBuffer(f.gpu.device, .{
            .size = chunk_desc_bytes,
            .usage = .{ .storage = true, .copy_dst = true },
            .label = "cubyz_chunk_descs",
        });
        errdefer z.wgpu.destroyBuffer(chunk_desc_buf);

        const indirect_bytes: u64 = @as(u64, max_slots) * 4 * @sizeOf(u32);
        const indirect_cmds_buf: z.wgpu.BufferHandle = z.wgpu.createBuffer(f.gpu.device, .{
            .size = indirect_bytes,
            .usage = .{ .storage = true, .indirect = true, .copy_src = true, .copy_dst = true },
            .label = "cubyz_indirect_cmds",
        });
        errdefer z.wgpu.destroyBuffer(indirect_cmds_buf);

        const world_box_bytes: u64 = @as(u64, entities_fx.max_world_boxes) * @sizeOf(entities_fx.OrientedBoxInstance);
        const entity_world_buf: z.wgpu.BufferHandle = z.wgpu.createBuffer(f.gpu.device, .{
            .size = world_box_bytes,
            .usage = .{ .storage = true, .copy_dst = true },
            .label = "cubyz_entity_world_boxes",
        });
        errdefer z.wgpu.destroyBuffer(entity_world_buf);

        const held_box_bytes: u64 = @as(u64, entities_fx.max_held_boxes) * @sizeOf(entities_fx.OrientedBoxInstance);
        const entity_held_buf: z.wgpu.BufferHandle = z.wgpu.createBuffer(f.gpu.device, .{
            .size = held_box_bytes,
            .usage = .{ .storage = true, .copy_dst = true },
            .label = "cubyz_entity_held_boxes",
        });
        errdefer z.wgpu.destroyBuffer(entity_held_buf);

        const slots: []GpuChunkSlot = try gpa.alloc(GpuChunkSlot, max_slots);
        errdefer gpa.free(slots);
        @memset(slots, .{});

        const staging_origins: []Vec = try gpa.alloc(Vec, max_slots);
        errdefer gpa.free(staging_origins);
        @memset(staging_origins, vec4(0.0, 0.0, 0.0, 1.0));

        const staging_aabb_min: []Vec = try gpa.alloc(Vec, max_slots);
        errdefer gpa.free(staging_aabb_min);
        @memset(staging_aabb_min, vec4(0.0, 0.0, 0.0, 1.0));

        const staging_aabb_max: []Vec = try gpa.alloc(Vec, max_slots);
        errdefer gpa.free(staging_aabb_max);
        @memset(staging_aabb_max, vec4(0.0, 0.0, 0.0, 0.0));

        const staging_ranges: []u32 = try gpa.alloc(u32, max_slots * 4);
        errdefer gpa.free(staging_ranges);
        @memset(staging_ranges, 0);

        const staging_trans_order: []u32 = try gpa.alloc(u32, max_slots);
        errdefer gpa.free(staging_trans_order);
        @memset(staging_trans_order, 0);

        const staging_trans_dist_sq: []f32 = try gpa.alloc(f32, max_slots);
        errdefer gpa.free(staging_trans_dist_sq);
        @memset(staging_trans_dist_sq, 0.0);

        const staging_world_boxes: []entities_fx.OrientedBoxInstance = try gpa.alloc(
            entities_fx.OrientedBoxInstance,
            entities_fx.max_world_boxes,
        );
        errdefer gpa.free(staging_world_boxes);

        const staging_held_boxes: []entities_fx.OrientedBoxInstance = try gpa.alloc(
            entities_fx.OrientedBoxInstance,
            entities_fx.max_held_boxes,
        );
        errdefer gpa.free(staging_held_boxes);

        var chunk_vs_res: z.shader.Resources(chunk_vs_io) = try .init(gpa, f.gpu, .{
            .initial_ubo = null,
            .faces = .{ .handle = faces_arena.buffer, .offset = 0, .size = faces_arena.byteSize() },
            .chunks = .{ .handle = chunk_desc_buf, .offset = 0, .size = chunk_desc_bytes },
        });
        errdefer chunk_vs_res.deinit();

        var chunk_fs_res: z.shader.Resources(chunk_fs_io) = try .init(gpa, f.gpu, .{
            .initial_ubo = null,
            .block_atlas = block_atlas.wgpu_tex,
        });
        errdefer chunk_fs_res.deinit();

        var chunk_pipeline: CustomPipeline = try .init(
            gpa,
            f.gpu,
            chunk_vs_wgsl,
            chunk_fs_wgsl,
            .{ chunk_vs_res.bg_layouts[0], chunk_fs_res.bg_layouts[1], chunk_fs_res.bg_layouts[2], .invalid },
            3,
            .none,
            .less,
            .back,
            .rgba16_float,
            .depth24_plus,
            "cubyz_chunk_opaque",
        );
        errdefer chunk_pipeline.deinit();

        var chunk_trans_vs_res: z.shader.Resources(chunk_vs_io) = try .init(gpa, f.gpu, .{
            .initial_ubo = null,
            .faces = .{ .handle = transparent_arena.buffer, .offset = 0, .size = transparent_arena.byteSize() },
            .chunks = .{ .handle = chunk_desc_buf, .offset = 0, .size = chunk_desc_bytes },
        });
        errdefer chunk_trans_vs_res.deinit();

        var chunk_trans_dual_fs_res: z.shader.Resources(chunk_trans_dual_fs_io) = try .init(gpa, f.gpu, .{
            .initial_ubo = null,
            .block_atlas = block_atlas.wgpu_tex,
        });
        errdefer chunk_trans_dual_fs_res.deinit();

        var chunk_trans_alpha_fs_res: z.shader.Resources(chunk_trans_alpha_fs_io) = try .init(gpa, f.gpu, .{
            .initial_ubo = null,
            .block_atlas = block_atlas.wgpu_tex,
        });
        errdefer chunk_trans_alpha_fs_res.deinit();

        var chunk_trans_dual_pipe: CustomPipeline = .{};
        if (caps.flags.dual_source_blend) {
            chunk_trans_dual_pipe = try CustomPipeline.init(
                gpa,
                f.gpu,
                chunk_vs_wgsl,
                chunk_trans_dual_fs_wgsl,
                .{
                    chunk_trans_vs_res.bg_layouts[0],
                    chunk_trans_dual_fs_res.bg_layouts[1],
                    chunk_trans_dual_fs_res.bg_layouts[2],
                    .invalid,
                },
                3,
                .dual_source,
                .less_no_write,
                .none,
                .rgba16_float,
                .depth24_plus,
                "cubyz_chunk_transparent_dual",
            );
        }
        errdefer chunk_trans_dual_pipe.deinit();

        var chunk_trans_alpha_pipe: CustomPipeline = try .init(
            gpa,
            f.gpu,
            chunk_vs_wgsl,
            chunk_trans_alpha_fs_wgsl,
            .{
                chunk_trans_vs_res.bg_layouts[0],
                chunk_trans_alpha_fs_res.bg_layouts[1],
                chunk_trans_alpha_fs_res.bg_layouts[2],
                .invalid,
            },
            3,
            .alpha,
            .less_no_write,
            .none,
            .rgba16_float,
            .depth24_plus,
            "cubyz_chunk_transparent_alpha",
        );
        errdefer chunk_trans_alpha_pipe.deinit();

        var entity_world_vs_res: z.shader.Resources(entity_vs_io) = try .init(gpa, f.gpu, .{
            .initial_ubo = null,
            .boxes = .{ .handle = entity_world_buf, .offset = 0, .size = world_box_bytes },
        });
        errdefer entity_world_vs_res.deinit();

        var entity_world_fs_res: z.shader.Resources(entity_fs_io) = try .init(gpa, f.gpu, .{
            .initial_ubo = null,
            .block_atlas = block_atlas.wgpu_tex,
        });
        errdefer entity_world_fs_res.deinit();

        var entity_held_vs_res: z.shader.Resources(entity_vs_io) = try .init(gpa, f.gpu, .{
            .initial_ubo = null,
            .boxes = .{ .handle = entity_held_buf, .offset = 0, .size = held_box_bytes },
        });
        errdefer entity_held_vs_res.deinit();

        var entity_held_fs_res: z.shader.Resources(entity_fs_io) = try .init(gpa, f.gpu, .{
            .initial_ubo = null,
            .block_atlas = block_atlas.wgpu_tex,
        });
        errdefer entity_held_fs_res.deinit();

        var entity_pipeline: CustomPipeline = try .init(
            gpa,
            f.gpu,
            entity_vs_wgsl,
            entity_fs_wgsl,
            .{
                entity_world_vs_res.bg_layouts[0],
                entity_world_fs_res.bg_layouts[1],
                entity_world_fs_res.bg_layouts[2],
                .invalid,
            },
            3,
            .none,
            .less,
            .back,
            .rgba16_float,
            .depth24_plus,
            "cubyz_entity_boxes",
        );
        errdefer entity_pipeline.deinit();

        var sky_vs_res: z.shader.Resources(sky_vs_io) = try .init(gpa, f.gpu, .{ .initial_ubo = null });
        errdefer sky_vs_res.deinit();
        var sky_fs_res: z.shader.Resources(sky_fs_io) = try .init(gpa, f.gpu, .{ .initial_ubo = null });
        errdefer sky_fs_res.deinit();

        var sky_pipeline: CustomPipeline = try .init(
            gpa,
            f.gpu,
            sky_vs_wgsl,
            sky_fs_wgsl,
            .{ sky_vs_res.bg_layouts[0], .invalid, sky_fs_res.bg_layouts[2], .invalid },
            3,
            .none,
            .always,
            .none,
            .rgba16_float,
            .depth24_plus,
            "cubyz_sky_dome",
        );
        errdefer sky_pipeline.deinit();

        var sel_vs_res: z.shader.Resources(sel_vs_io) = try .init(gpa, f.gpu, .{ .initial_ubo = null });
        errdefer sel_vs_res.deinit();
        var sel_fs_res: z.shader.Resources(sel_fs_io) = try .init(gpa, f.gpu, .{ .initial_ubo = null });
        errdefer sel_fs_res.deinit();

        var sel_pipeline: CustomPipeline = try .init(
            gpa,
            f.gpu,
            sel_vs_wgsl,
            sel_fs_wgsl,
            .{ sel_vs_res.bg_layouts[0], .invalid, sel_fs_res.bg_layouts[2], .invalid },
            3,
            .alpha,
            .less_equal_no_write,
            .none,
            .rgba16_float,
            .depth24_plus,
            "cubyz_block_selection",
        );
        errdefer sel_pipeline.deinit();

        const half_wf: f32 = _f32(@max(hdr_w / 2, 1));
        const half_hf: f32 = _f32(@max(hdr_h / 2, 1));
        var bloom_bright_fs_res: z.shader.Resources(hdr_bright_fs_io) = try .init(gpa, f.gpu, .{
            .initial_ubo = .{ .params = vec4(1.04, 0.28, 0.0, 0.0) },
            .src = hdr_scene_rt.asTexture(),
        });
        errdefer bloom_bright_fs_res.deinit();

        var bloom_blur_h_fs_res: z.shader.Resources(hdr_blur_fs_io) = try .init(gpa, f.gpu, .{
            .initial_ubo = .{ .dir = vec4(1.35 / half_wf, 0.0, 0.0, 0.0) },
            .src = bloom_a_rt.asTexture(),
        });
        errdefer bloom_blur_h_fs_res.deinit();

        var bloom_blur_v_fs_res: z.shader.Resources(hdr_blur_fs_io) = try .init(gpa, f.gpu, .{
            .initial_ubo = .{ .dir = vec4(0.0, 1.35 / half_hf, 0.0, 0.0) },
            .src = bloom_b_rt.asTexture(),
        });
        errdefer bloom_blur_v_fs_res.deinit();

        var hdr_comp_fs_res: z.shader.Resources(hdr_comp_fs_io) = try .init(gpa, f.gpu, .{
            .initial_ubo = .{ .params = vec4(0.42, 0.0, 0.0, 1.0) },
            .scene = hdr_scene_rt.asTexture(),
            .bloom = bloom_a_rt.asTexture(),
        });
        errdefer hdr_comp_fs_res.deinit();

        var bloom_bright_pipe: CustomPipeline = try .init(
            gpa,
            f.gpu,
            hdr_vs_wgsl,
            hdr_bright_fs_wgsl,
            .{ .invalid, bloom_bright_fs_res.bg_layouts[1], bloom_bright_fs_res.bg_layouts[2], .invalid },
            3,
            .none,
            .always,
            .none,
            .rgba16_float,
            .undefined_,
            "cubyz_bloom_bright",
        );
        errdefer bloom_bright_pipe.deinit();

        var bloom_blur_pipe: CustomPipeline = try .init(
            gpa,
            f.gpu,
            hdr_vs_wgsl,
            hdr_blur_fs_wgsl,
            .{ .invalid, bloom_blur_h_fs_res.bg_layouts[1], bloom_blur_h_fs_res.bg_layouts[2], .invalid },
            3,
            .none,
            .always,
            .none,
            .rgba16_float,
            .undefined_,
            "cubyz_bloom_blur",
        );
        errdefer bloom_blur_pipe.deinit();

        var hdr_comp_pipe: CustomPipeline = try .init(
            gpa,
            f.gpu,
            hdr_vs_wgsl,
            hdr_comp_fs_wgsl,
            .{ .invalid, hdr_comp_fs_res.bg_layouts[1], hdr_comp_fs_res.bg_layouts[2], .invalid },
            3,
            .none,
            .always,
            .none,
            f.gpu.backbuffer_format,
            f.gpu.depth_format orelse .undefined_,
            "cubyz_hdr_composite",
        );
        errdefer hdr_comp_pipe.deinit();

        var self: WorldRenderer = .{
            .allocator = gpa,
            .caps = caps,
            .faces_arena = faces_arena,
            .transparent_arena = transparent_arena,
            .block_atlas = block_atlas,
            .icon_baker = icon_baker,
            .hdr_scene_rt = hdr_scene_rt,
            .bloom_a_rt = bloom_a_rt,
            .bloom_b_rt = bloom_b_rt,
            .hdr_width = hdr_w,
            .hdr_height = hdr_h,
            .bloom_primed = false,
            .chunk_desc_buf = chunk_desc_buf,
            .indirect_cmds_buf = indirect_cmds_buf,
            .indirect_loan_count = 0,
            .cull_pipe = undefined,
            .chunk_vs_res = chunk_vs_res,
            .chunk_fs_res = chunk_fs_res,
            .chunk_pipeline = chunk_pipeline,
            .chunk_trans_vs_res = chunk_trans_vs_res,
            .chunk_trans_dual_fs_res = chunk_trans_dual_fs_res,
            .chunk_trans_alpha_fs_res = chunk_trans_alpha_fs_res,
            .chunk_trans_dual_pipe = chunk_trans_dual_pipe,
            .chunk_trans_alpha_pipe = chunk_trans_alpha_pipe,
            .entity_world_buf = entity_world_buf,
            .entity_held_buf = entity_held_buf,
            .entity_world_vs_res = entity_world_vs_res,
            .entity_world_fs_res = entity_world_fs_res,
            .entity_held_vs_res = entity_held_vs_res,
            .entity_held_fs_res = entity_held_fs_res,
            .entity_pipeline = entity_pipeline,
            .sky_vs_res = sky_vs_res,
            .sky_fs_res = sky_fs_res,
            .sky_pipeline = sky_pipeline,
            .sel_vs_res = sel_vs_res,
            .sel_fs_res = sel_fs_res,
            .sel_pipeline = sel_pipeline,
            .bloom_bright_fs_res = bloom_bright_fs_res,
            .bloom_blur_h_fs_res = bloom_blur_h_fs_res,
            .bloom_blur_v_fs_res = bloom_blur_v_fs_res,
            .hdr_comp_fs_res = hdr_comp_fs_res,
            .bloom_bright_pipe = bloom_bright_pipe,
            .bloom_blur_pipe = bloom_blur_pipe,
            .hdr_comp_pipe = hdr_comp_pipe,
            .slots = slots,
            .staging_origins = staging_origins,
            .staging_aabb_min = staging_aabb_min,
            .staging_aabb_max = staging_aabb_max,
            .staging_ranges = staging_ranges,
            .staging_trans_order = staging_trans_order,
            .staging_trans_dist_sq = staging_trans_dist_sq,
            .staging_world_boxes = staging_world_boxes,
            .staging_held_boxes = staging_held_boxes,
        };
        // Initialize compute pipe on CPU by default; if GPU indirect is enabled, bind `indirect_cmds_buf`
        // after `self` lives at its stable address via `attachGpuCullPipe`.
        self.cull_pipe = .initCpu();
        return self;
    }

    /// Recreate offscreen `.rgba16_float` HDR scene + bloom render textures if backing size changed.
    fn ensureHdrTargets(
        self: *WorldRenderer,
        f: *z.Frame,
        target_w: u32,
        target_h: u32,
    ) void {
        if (target_w == self.hdr_width and target_h == self.hdr_height) {
            return;
        }
        const rts: HdrTargetSet = createHdrRenderTextures(f.gpu.device, target_w, target_h);
        const half_wf: f32 = _f32(@max(target_w / 2, 1));
        const half_hf: f32 = _f32(@max(target_h / 2, 1));

        const new_bright: z.shader.Resources(hdr_bright_fs_io) = z.shader.Resources(hdr_bright_fs_io).init(
            self.allocator,
            f.gpu,
            .{
                .initial_ubo = .{ .params = vec4(1.04, 0.28, 0.0, 0.0) },
                .src = rts.scene.asTexture(),
            },
        ) catch |err| {
            var s_rt: z.RenderTexture = rts.scene;
            var a_rt: z.RenderTexture = rts.bloom_a;
            var b_rt: z.RenderTexture = rts.bloom_b;
            s_rt.deinit();
            a_rt.deinit();
            b_rt.deinit();
            std.log.warn("cubyz HDR resize bright res failed: {s}", .{@errorName(err)});
            return;
        };
        var new_blur_h: z.shader.Resources(hdr_blur_fs_io) = z.shader.Resources(hdr_blur_fs_io).init(
            self.allocator,
            f.gpu,
            .{
                .initial_ubo = .{ .dir = vec4(1.35 / half_wf, 0.0, 0.0, 0.0) },
                .src = rts.bloom_a.asTexture(),
            },
        ) catch |err| {
            var tmp: z.shader.Resources(hdr_bright_fs_io) = new_bright;
            tmp.deinit();
            var s_rt: z.RenderTexture = rts.scene;
            var a_rt: z.RenderTexture = rts.bloom_a;
            var b_rt: z.RenderTexture = rts.bloom_b;
            s_rt.deinit();
            a_rt.deinit();
            b_rt.deinit();
            std.log.warn("cubyz HDR resize blur_h res failed: {s}", .{@errorName(err)});
            return;
        };
        var new_blur_v: z.shader.Resources(hdr_blur_fs_io) = z.shader.Resources(hdr_blur_fs_io).init(
            self.allocator,
            f.gpu,
            .{
                .initial_ubo = .{ .dir = vec4(0.0, 1.35 / half_hf, 0.0, 0.0) },
                .src = rts.bloom_b.asTexture(),
            },
        ) catch |err| {
            new_blur_h.deinit();
            var tmp: z.shader.Resources(hdr_bright_fs_io) = new_bright;
            tmp.deinit();
            var s_rt: z.RenderTexture = rts.scene;
            var a_rt: z.RenderTexture = rts.bloom_a;
            var b_rt: z.RenderTexture = rts.bloom_b;
            s_rt.deinit();
            a_rt.deinit();
            b_rt.deinit();
            std.log.warn("cubyz HDR resize blur_v res failed: {s}", .{@errorName(err)});
            return;
        };
        const new_comp: z.shader.Resources(hdr_comp_fs_io) = z.shader.Resources(hdr_comp_fs_io).init(
            self.allocator,
            f.gpu,
            .{
                .initial_ubo = .{ .params = vec4(0.42, 0.0, 0.0, 1.0) },
                .scene = rts.scene.asTexture(),
                .bloom = rts.bloom_a.asTexture(),
            },
        ) catch |err| {
            new_blur_v.deinit();
            new_blur_h.deinit();
            var tmp: z.shader.Resources(hdr_bright_fs_io) = new_bright;
            tmp.deinit();
            var s_rt: z.RenderTexture = rts.scene;
            var a_rt: z.RenderTexture = rts.bloom_a;
            var b_rt: z.RenderTexture = rts.bloom_b;
            s_rt.deinit();
            a_rt.deinit();
            b_rt.deinit();
            std.log.warn("cubyz HDR resize comp res failed: {s}", .{@errorName(err)});
            return;
        };

        self.hdr_comp_fs_res.deinit();
        self.bloom_blur_v_fs_res.deinit();
        self.bloom_blur_h_fs_res.deinit();
        self.bloom_bright_fs_res.deinit();
        self.bloom_b_rt.deinit();
        self.bloom_a_rt.deinit();
        self.hdr_scene_rt.deinit();

        self.hdr_scene_rt = rts.scene;
        self.bloom_a_rt = rts.bloom_a;
        self.bloom_b_rt = rts.bloom_b;
        self.bloom_bright_fs_res = new_bright;
        self.bloom_blur_h_fs_res = new_blur_h;
        self.bloom_blur_v_fs_res = new_blur_v;
        self.hdr_comp_fs_res = new_comp;
        self.hdr_width = target_w;
        self.hdr_height = target_h;
        self.bloom_primed = false;
    }

    /// Upgrade `cull_pipe` to GPU compute borrowing `indirect_cmds_buf` once `WorldRenderer` is at
    /// its final stable memory address (so `&self.indirect_loan_count` remains valid).
    pub fn attachGpuCullPipe(self: *WorldRenderer, f: *z.Frame) !void {
        if (!self.caps.flags.indirect_first_instance) {
            return;
        }
        const indirect_bytes: u64 = @as(u64, cubyz_compute.max_chunk_slots) * 4 * @sizeOf(u32);
        self.indirect_loan_count = 1;
        const borrowed = [_]z.Compute(cubyz_compute).Borrowed{
            .{
                .field = .indirect_cmds,
                .loan = .{
                    .buffer = self.indirect_cmds_buf,
                    .bytes = indirect_bytes,
                    .owner_loans = &self.indirect_loan_count,
                },
            },
        };
        self.cull_pipe = try z.Compute(cubyz_compute).initGpuBorrowing(
            self.allocator,
            f.gpu.device,
            f.gpu.queue,
            &.{.{ .name = "buildChunkIndirectDraws", .wgsl = cull_wgsl }},
            &borrowed,
        );
    }

    pub fn deinit(self: *WorldRenderer) void {
        self.cull_pipe.deinit();
        self.hdr_comp_pipe.deinit();
        self.bloom_blur_pipe.deinit();
        self.bloom_bright_pipe.deinit();
        self.hdr_comp_fs_res.deinit();
        self.bloom_blur_v_fs_res.deinit();
        self.bloom_blur_h_fs_res.deinit();
        self.bloom_bright_fs_res.deinit();
        self.sel_pipeline.deinit();
        self.sel_fs_res.deinit();
        self.sel_vs_res.deinit();
        self.sky_pipeline.deinit();
        self.sky_fs_res.deinit();
        self.sky_vs_res.deinit();
        self.entity_pipeline.deinit();
        self.entity_held_fs_res.deinit();
        self.entity_held_vs_res.deinit();
        self.entity_world_fs_res.deinit();
        self.entity_world_vs_res.deinit();
        self.chunk_trans_alpha_pipe.deinit();
        self.chunk_trans_dual_pipe.deinit();
        self.chunk_trans_alpha_fs_res.deinit();
        self.chunk_trans_dual_fs_res.deinit();
        self.chunk_trans_vs_res.deinit();
        self.chunk_pipeline.deinit();
        self.chunk_fs_res.deinit();
        self.chunk_vs_res.deinit();

        self.pos_to_slot.deinit(self.allocator);
        self.allocator.free(self.staging_held_boxes);
        self.allocator.free(self.staging_world_boxes);
        self.allocator.free(self.staging_trans_dist_sq);
        self.allocator.free(self.staging_trans_order);
        self.allocator.free(self.staging_ranges);
        self.allocator.free(self.staging_aabb_max);
        self.allocator.free(self.staging_aabb_min);
        self.allocator.free(self.staging_origins);
        self.allocator.free(self.slots);

        if (self.entity_held_buf != .invalid) {
            z.wgpu.destroyBuffer(self.entity_held_buf);
            self.entity_held_buf = .invalid;
        }
        if (self.entity_world_buf != .invalid) {
            z.wgpu.destroyBuffer(self.entity_world_buf);
            self.entity_world_buf = .invalid;
        }
        if (self.indirect_cmds_buf != .invalid) {
            z.wgpu.destroyBuffer(self.indirect_cmds_buf);
            self.indirect_cmds_buf = .invalid;
        }
        if (self.chunk_desc_buf != .invalid) {
            z.wgpu.destroyBuffer(self.chunk_desc_buf);
            self.chunk_desc_buf = .invalid;
        }
        self.bloom_b_rt.deinit();
        self.bloom_a_rt.deinit();
        self.hdr_scene_rt.deinit();
        self.icon_baker.deinit();
        self.block_atlas.deinit();
        self.transparent_arena.deinit();
        self.faces_arena.deinit();
    }

    /// Release all resident chunk meshes (e.g. when returning to title or switching worlds).
    pub fn clearChunks(self: *WorldRenderer) void {
        @memset(self.slots, .{});
        self.faces_arena.reset();
        self.transparent_arena.reset();
        self.pos_to_slot.clearRetainingCapacity();
        self.active_slot_high_water = 0;
        self.last_stats = .{};
    }

    fn acquireSlot(self: *WorldRenderer, pos: voxel.ChunkPosition) Allocator.Error!?u32 {
        if (self.pos_to_slot.get(pos)) |existing| {
            return existing;
        }
        var idx: u32 = 0;
        while (idx < self.slots.len) : (idx += 1) {
            if (!self.slots[idx].active) {
                self.slots[idx].active = true;
                self.slots[idx].pos = pos;
                self.slots[idx].uploaded_revision = 0;
                try self.pos_to_slot.put(self.allocator, pos, idx);
                if (idx + 1 > self.active_slot_high_water) {
                    self.active_slot_high_water = idx + 1;
                }
                return idx;
            }
        }
        return null;
    }

    /// Synchronize dirty CPU meshes (both opaque and transparent water/glass passes) into the GPU arenas.
    pub fn syncMeshes(
        self: *WorldRenderer,
        queue: z.wgpu.QueueHandle,
        meshes: *const meshing.MeshStorage,
    ) Allocator.Error!void {
        var any_upload: bool = false;
        var iter: meshing.MeshStorage.EntryMap.Iterator = meshes.entries.iterator();
        while (iter.next()) |entry| {
            const pos: voxel.ChunkPosition = entry.key_ptr.*;
            const cpu_mesh: *const meshing.ChunkMeshEntry = entry.value_ptr.*;
            const maybe_slot: ?u32 = self.pos_to_slot.get(pos);
            const has_any_faces: bool = cpu_mesh.opaque_faces.items.len > 0 or
                cpu_mesh.transparent_faces.items.len > 0;
            const needs_upload: bool = if (maybe_slot) |sidx|
                self.slots[sidx].uploaded_revision != cpu_mesh.revision
            else
                has_any_faces;

            if (!needs_upload) {
                continue;
            }
            if (!any_upload) {
                z.wgpu.beginUploadBatch(queue);
                any_upload = true;
            }

            const slot_idx: u32 = (try self.acquireSlot(pos)) orelse continue;
            const slot: *GpuChunkSlot = &self.slots[slot_idx];
            if (slot.opaque_span.count > 0) {
                try self.faces_arena.free(slot.opaque_span);
                slot.opaque_span = .{ .offset = 0, .count = 0 };
            }
            if (slot.transparent_span.count > 0) {
                try self.transparent_arena.free(slot.transparent_span);
                slot.transparent_span = .{ .offset = 0, .count = 0 };
            }

            const opaque_count: u32 = @intCast(cpu_mesh.opaque_faces.items.len);
            if (opaque_count > 0) {
                if (self.faces_arena.alloc(opaque_count)) |span| {
                    self.faces_arena.uploadFaces(queue, span, cpu_mesh.opaque_faces.items);
                    slot.opaque_span = span;
                }
            }
            const trans_count: u32 = @intCast(cpu_mesh.transparent_faces.items.len);
            if (trans_count > 0) {
                if (self.transparent_arena.alloc(trans_count)) |span| {
                    self.transparent_arena.uploadFaces(queue, span, cpu_mesh.transparent_faces.items);
                    slot.transparent_span = span;
                }
            }
            slot.bounds = cpu_mesh.bounds;
            slot.uploaded_revision = cpu_mesh.revision;
        }
        if (any_upload) {
            z.wgpu.endUploadBatch(queue);
        }
    }

    /// Render the full 3D scene (sky dome -> frustum-culled opaque chunks -> 3D world entities ->
    /// dual-source/alpha water & glass -> targeted block outline -> depth-sliced first-person held
    /// tool/block) cleanly inside `f.gl`'s active render pass.
    pub fn renderWorld(
        self: *WorldRenderer,
        f: *z.Frame,
        world: *const world_sim.ServerWorld,
        phys_world: *const physics.VoxelPhysicsWorld,
        fx: *const entities_fx.WorldFxState,
        held_stack: items.ItemStack,
        target_block: ?physics.BlockRayTarget,
        day_phase: f32,
        fov_degrees: f32,
        render_distance_chunks: f32,
        bloom_enabled: bool,
    ) void {
        const sw: f32 = @max(f.window.widthf(), 1.0);
        const sh: f32 = @max(f.window.heightf(), 1.0);
        const aspect: f32 = sw / sh;
        const fovy: f32 = fov_degrees * (pi / 180.0);

        const target_w: u32 = if (f.gpu.depth_width > 0) f.gpu.depth_width else @max(trunci(u32, sw), 1);
        const target_h: u32 = if (f.gpu.depth_height > 0) f.gpu.depth_height else @max(trunci(u32, sh), 1);
        self.ensureHdrTargets(f, target_w, target_h);

        const eye3: Vec3 = phys_world.eyePositionLocal();
        const fwd3: Vec3 = phys_world.lookForward();
        const eye: Vec = vec(eye3[0], eye3[1], eye3[2]);
        const fwd: Vec = vec(fwd3[0], fwd3[1], fwd3[2]);
        const world_up: Vec = vec(0.0, 0.0, 1.0);
        const cam_right: Vec = normalize3(cross(fwd, world_up));
        const cam_up: Vec = normalize3(cross(cam_right, fwd));

        const far_plane: f32 = @max(render_distance_chunks * _f32(voxel.chunk_size) * 2.2, 220.0);
        const view: Mat = lookAtRh(eye, eye + fwd, world_up);
        const proj: Mat = perspectiveFovRh(fovy, aspect, 0.1, far_plane);
        const view_proj: Mat = mulMat(proj, view);
        const planes: [6]Vec = extractFrustumPlanes(view_proj);
        const atmo: AtmospherePalette = evaluateAtmosphere(day_phase);

        // Detect whether the camera eye is currently submerged inside a fluid voxel.
        const fo: [3]i32 = phys_world.floating_origin;
        const eye_wx: i32 = @floor(_f64(fo[0]) + _f64(eye3[0]));
        const eye_wy: i32 = @floor(_f64(fo[1]) + _f64(eye3[1]));
        const eye_wz: i32 = @floor(_f64(fo[2]) + _f64(eye3[2]));
        const eye_blk: voxel.Block = world.getLoadedBlock(eye_wx, eye_wy, eye_wz) orelse voxel.Block.air;
        const eye_in_water: bool = world.block_registry.blockSpec(eye_blk.typ).is_fluid;

        // 1. Update per-chunk floating-origin-relative descriptors, cull inputs, and transparent sort list.
        const count: u32 = self.active_slot_high_water;
        var resident: u32 = 0;
        var trans_list_len: usize = 0;
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const slot: GpuChunkSlot = self.slots[i];
            const base: usize = @as(usize, i) * 4;
            const has_opaque: bool = slot.active and slot.opaque_span.count > 0 and slot.bounds.has_geometry;
            const has_trans: bool = slot.active and slot.transparent_span.count > 0;
            if (has_opaque or has_trans) {
                resident += 1;
                const ox: f32 = _f32(slot.pos.world_x - fo[0]);
                const oy: f32 = _f32(slot.pos.world_y - fo[1]);
                const oz: f32 = _f32(slot.pos.world_z - fo[2]);
                const scale: f32 = _f32(slot.pos.voxel_size);
                self.staging_origins[i] = vec4(ox, oy, oz, scale);

                if (has_trans) {
                    const cx: f32 = ox + _f32(voxel.chunk_size) * 0.5 * scale - eye3[0];
                    const cy: f32 = oy + _f32(voxel.chunk_size) * 0.5 * scale - eye3[1];
                    const cz: f32 = oz + _f32(voxel.chunk_size) * 0.5 * scale - eye3[2];
                    self.staging_trans_order[trans_list_len] = i;
                    self.staging_trans_dist_sq[trans_list_len] = cx * cx + cy * cy + cz * cz;
                    trans_list_len += 1;
                }

                if (has_opaque) {
                    self.staging_aabb_min[i] = vec4(
                        ox + slot.bounds.min_local[0],
                        oy + slot.bounds.min_local[1],
                        oz + slot.bounds.min_local[2],
                        scale,
                    );
                    self.staging_aabb_max[i] = vec4(
                        ox + slot.bounds.max_local[0],
                        oy + slot.bounds.max_local[1],
                        oz + slot.bounds.max_local[2],
                        1.0,
                    );
                    self.staging_ranges[base + 0] = slot.opaque_span.count * 6;
                    self.staging_ranges[base + 1] = slot.opaque_span.offset * 6;
                    self.staging_ranges[base + 2] = i;
                    self.staging_ranges[base + 3] = 0;
                } else {
                    self.staging_aabb_min[i] = vec4(0.0, 0.0, 0.0, 1.0);
                    self.staging_aabb_max[i] = vec4(0.0, 0.0, 0.0, 0.0);
                    self.staging_ranges[base + 0] = 0;
                    self.staging_ranges[base + 1] = 0;
                    self.staging_ranges[base + 2] = i;
                    self.staging_ranges[base + 3] = 0;
                }
            } else {
                self.staging_origins[i] = vec4(0.0, 0.0, 0.0, 1.0);
                self.staging_aabb_min[i] = vec4(0.0, 0.0, 0.0, 1.0);
                self.staging_aabb_max[i] = vec4(0.0, 0.0, 0.0, 0.0);
                self.staging_ranges[base + 0] = 0;
                self.staging_ranges[base + 1] = 0;
                self.staging_ranges[base + 2] = i;
                self.staging_ranges[base + 3] = 0;
            }
        }

        // Back-to-front insertion sort for transparent chunks (water + glass).
        var sort_i: usize = 1;
        while (sort_i < trans_list_len) : (sort_i += 1) {
            const key_slot: u32 = self.staging_trans_order[sort_i];
            const key_dist: f32 = self.staging_trans_dist_sq[sort_i];
            var j: usize = sort_i;
            while (j > 0 and self.staging_trans_dist_sq[j - 1] < key_dist) : (j -= 1) {
                self.staging_trans_order[j] = self.staging_trans_order[j - 1];
                self.staging_trans_dist_sq[j] = self.staging_trans_dist_sq[j - 1];
            }
            self.staging_trans_order[j] = key_slot;
            self.staging_trans_dist_sq[j] = key_dist;
        }

        // 2. Dispatch frustum culling (GPU compute -> indirect buffer OR identical CPU twin).
        var visible_chunks: u32 = 0;
        var drawn_faces: u64 = 0;
        var transparent_faces: u64 = 0;
        const use_gpu_indirect: bool = self.cull_pipe.backend == .gpu and count > 0;
        if (count > 0) {
            z.wgpu.queueWriteBuffer(
                f.gpu.queue,
                self.chunk_desc_buf,
                0,
                sliceAsBytes(self.staging_origins[0..count]),
            );
            self.cull_pipe.params = .{
                .p0_x = planes[0][0],
                .p0_y = planes[0][1],
                .p0_z = planes[0][2],
                .p0_w = planes[0][3],
                .p1_x = planes[1][0],
                .p1_y = planes[1][1],
                .p1_z = planes[1][2],
                .p1_w = planes[1][3],
                .p2_x = planes[2][0],
                .p2_y = planes[2][1],
                .p2_z = planes[2][2],
                .p2_w = planes[2][3],
                .p3_x = planes[3][0],
                .p3_y = planes[3][1],
                .p3_z = planes[3][2],
                .p3_w = planes[3][3],
                .p4_x = planes[4][0],
                .p4_y = planes[4][1],
                .p4_z = planes[4][2],
                .p4_w = planes[4][3],
                .p5_x = planes[5][0],
                .p5_y = planes[5][1],
                .p5_z = planes[5][2],
                .p5_w = planes[5][3],
                .cam_x = eye3[0],
                .cam_y = eye3[1],
                .cam_z = eye3[2],
                .chunk_count = count,
            };
            self.cull_pipe.element_count = count;
            self.cull_pipe.upload(.chunk_aabb_min, self.staging_aabb_min[0..count]);
            self.cull_pipe.upload(.chunk_aabb_max, self.staging_aabb_max[0..count]);
            self.cull_pipe.upload(.chunk_ranges, self.staging_ranges[0 .. count * 4]);
            self.cull_pipe.run("buildChunkIndirectDraws", count);
        }

        // 3. Build and upload 3D world entities, zimrphysics rigid bodies, and held-item boxes.
        var world_box_count_usize: usize = fx.buildWorldBoxInstances(world, fo, self.staging_world_boxes);
        phys_world.emitDynamicBodyInstances(world.block_registry, self.staging_world_boxes, &world_box_count_usize);
        const world_box_count: u32 = @intCast(world_box_count_usize);
        if (world_box_count > 0) {
            z.wgpu.queueWriteBuffer(
                f.gpu.queue,
                self.entity_world_buf,
                0,
                sliceAsBytes(self.staging_world_boxes[0..world_box_count]),
            );
        }
        const held_box_count: u32 = fx.buildHeldItemInstances(
            world.block_registry,
            world.item_registry,
            held_stack,
            self.staging_held_boxes,
        );
        if (held_box_count > 0) {
            z.wgpu.queueWriteBuffer(
                f.gpu.queue,
                self.entity_held_buf,
                0,
                sliceAsBytes(self.staging_held_boxes[0..held_box_count]),
            );
        }

        // 4. Push uniform buffers (with underwater Beer-Lambert marine fog override when submerged).
        const fog_end: f32 = if (eye_in_water)
            26.0
        else
            @max(render_distance_chunks * _f32(voxel.chunk_size) * 0.95, 72.0);
        const fog_start: f32 = if (eye_in_water) 1.5 else fog_end * 0.42;
        const underwater_fog: Vec = vec4(
            0.04 * atmo.day_brightness,
            0.24 * atmo.day_brightness,
            0.36 * atmo.day_brightness,
            1.0,
        );
        const active_fog_color: Vec = if (eye_in_water) underwater_fog else atmo.horizon_color;
        const active_sun_color: Vec = if (eye_in_water)
            vec4(atmo.sun_color[0] * 0.55, atmo.sun_color[1] * 0.88, atmo.sun_color[2], 1.0)
        else
            atmo.sun_color;
        const active_zenith: Vec = if (eye_in_water)
            vec4(0.03 * atmo.day_brightness, 0.18 * atmo.day_brightness, 0.30 * atmo.day_brightness, 1.0)
        else
            atmo.zenith_color;
        const active_ground: Vec = if (eye_in_water)
            vec4(0.02 * atmo.day_brightness, 0.10 * atmo.day_brightness, 0.18 * atmo.day_brightness, 1.0)
        else
            atmo.ground_color;

        self.sky_vs_res.writeUbo(.{
            .cam_forward_tan = vec4(fwd[0], fwd[1], fwd[2], tanRad(fovy * 0.5)),
            .cam_right_aspect = vec4(cam_right[0], cam_right[1], cam_right[2], aspect),
            .cam_up = vec4(cam_up[0], cam_up[1], cam_up[2], 0.0),
        });
        self.sky_fs_res.writeUbo(.{
            .sun_dir = atmo.sun_dir,
            .zenith_color = active_zenith,
            .horizon_color = active_fog_color,
            .ground_color = active_ground,
            .params = vec4(f.time.time, atmo.day_brightness, atmo.sunset_amount, 0.0),
        });

        self.chunk_vs_res.writeUbo(.{
            .view_proj = view_proj,
            .camera_pos = vec4(eye3[0], eye3[1], eye3[2], 0.0),
        });
        self.chunk_fs_res.writeUbo(.{
            .sun_dir = atmo.sun_dir,
            .sun_color = active_sun_color,
            .sky_ambient = atmo.sky_ambient,
            .fog_color = active_fog_color,
            .camera_pos = vec4(eye3[0], eye3[1], eye3[2], 0.0),
            .params = vec4(fog_start, fog_end, atmo.day_brightness, f.time.time),
        });

        const use_dual_source: bool = self.caps.flags.dual_source_blend and
            self.chunk_trans_dual_pipe.handle != .invalid;
        if (trans_list_len > 0) {
            self.chunk_trans_vs_res.writeUbo(.{
                .view_proj = view_proj,
                .camera_pos = vec4(eye3[0], eye3[1], eye3[2], 0.0),
            });
            const water_flag: f32 = if (eye_in_water) 1.0 else 0.0;
            if (use_dual_source) {
                self.chunk_trans_dual_fs_res.writeUbo(.{
                    .sun_dir = atmo.sun_dir,
                    .sun_color = active_sun_color,
                    .sky_ambient = atmo.sky_ambient,
                    .fog_color = active_fog_color,
                    .camera_pos = vec4(eye3[0], eye3[1], eye3[2], 0.0),
                    .params = vec4(fog_start, fog_end, atmo.day_brightness, f.time.time),
                    .water_state = vec4(water_flag, 0.0, 0.0, 0.0),
                });
            } else {
                self.chunk_trans_alpha_fs_res.writeUbo(.{
                    .sun_dir = atmo.sun_dir,
                    .sun_color = active_sun_color,
                    .sky_ambient = atmo.sky_ambient,
                    .fog_color = active_fog_color,
                    .camera_pos = vec4(eye3[0], eye3[1], eye3[2], 0.0),
                    .params = vec4(fog_start, fog_end, atmo.day_brightness, f.time.time),
                    .water_state = vec4(water_flag, 0.0, 0.0, 0.0),
                });
            }
        }

        if (world_box_count > 0) {
            self.entity_world_vs_res.writeUbo(.{
                .view_proj = view_proj,
                .camera_pos = vec4(eye3[0], eye3[1], eye3[2], 0.0),
            });
            self.entity_world_fs_res.writeUbo(.{
                .sun_dir = atmo.sun_dir,
                .sun_color = active_sun_color,
                .sky_ambient = atmo.sky_ambient,
                .fog_color = active_fog_color,
                .camera_pos = vec4(eye3[0], eye3[1], eye3[2], 0.0),
                .params = vec4(fog_start, fog_end, atmo.day_brightness, 1.0),
            });
        }

        if (held_box_count > 0) {
            const held_view: Mat = lookAtRh(vec(0.0, 0.0, 0.0), vec(0.0, 1.0, 0.0), world_up);
            const held_proj: Mat = perspectiveFovRh(65.0 * (pi / 180.0), aspect, 0.05, 8.0);
            const held_vp: Mat = mulMat(held_proj, held_view);
            const held_sun: Vec = normalize3(vec(-0.36, -0.44, 0.82));
            self.entity_held_vs_res.writeUbo(.{
                .view_proj = held_vp,
                .camera_pos = vec4(0.0, 0.0, 0.0, 0.0),
            });
            self.entity_held_fs_res.writeUbo(.{
                .sun_dir = vec4(held_sun[0], held_sun[1], held_sun[2], 0.0),
                .sun_color = active_sun_color,
                .sky_ambient = atmo.sky_ambient,
                .fog_color = active_fog_color,
                .camera_pos = vec4(0.0, 0.0, 0.0, 0.0),
                .params = vec4(10.0, 20.0, @max(atmo.day_brightness, 0.55), 0.0),
            });
        }

        if (target_block) |tb| {
            const bx: f32 = _f32(tb.hit_block[0] - fo[0]);
            const by: f32 = _f32(tb.hit_block[1] - fo[1]);
            const bz: f32 = _f32(tb.hit_block[2] - fo[2]);
            self.sel_vs_res.writeUbo(.{
                .view_proj = view_proj,
                .box_origin_pad = vec4(bx, by, bz, 0.004),
            });
            self.sel_fs_res.writeUbo(.{
                .border_color = vec4(0.98, 0.94, 0.72, 0.92),
                .params = vec4(0.042, 0.08, f.time.time, 0.0),
            });
        }

        // 5. Render the entire 3D scene into the full-res `.rgba16_float` + `.depth24_plus` HDR target.
        z.beginTextureModeRaw(f.gl, self.hdr_scene_rt, .{ .r = 10, .g = 14, .b = 22, .a = 255 });
        const hdr_ps: *z.PassState = f.gl.pass;

        // 5a. Sky dome (always passes depth test, writes no depth).
        z.WgpuBackend.setPipelineHandle(hdr_ps, self.sky_pipeline.handle);
        z.WgpuBackend.invalidateBindGroups(hdr_ps);
        self.sky_vs_res.bind(hdr_ps);
        self.sky_fs_res.bind(hdr_ps);
        z.wgpu.render_pass.draw(hdr_ps.pass, .{ .vertex_count = 3, .instance_count = 1 });

        // 5b. Opaque voxel terrain chunks (vertex-pulled, depth-tested, back-face culled).
        if (count > 0) {
            z.WgpuBackend.setPipelineHandle(hdr_ps, self.chunk_pipeline.handle);
            z.WgpuBackend.invalidateBindGroups(hdr_ps);
            self.chunk_vs_res.bind(hdr_ps);
            self.chunk_fs_res.bind(hdr_ps);

            if (use_gpu_indirect) {
                var si: u32 = 0;
                while (si < count) : (si += 1) {
                    const slot: GpuChunkSlot = self.slots[si];
                    if (slot.active and slot.opaque_span.count > 0) {
                        const offset_bytes: u64 = @as(u64, si) * 16;
                        z.wgpu.render_pass.drawIndirect(hdr_ps.pass, self.indirect_cmds_buf, offset_bytes);
                        visible_chunks += 1;
                        drawn_faces += slot.opaque_span.count;
                    }
                }
            } else if (self.cull_pipe.readLatest(.indirect_cmds)) |cmds| {
                var si: u32 = 0;
                while (si < count) : (si += 1) {
                    const base: usize = @as(usize, si) * 4;
                    const vcount: u32 = cmds[base + 0];
                    const icount: u32 = cmds[base + 1];
                    const first_v: u32 = cmds[base + 2];
                    const first_i: u32 = cmds[base + 3];
                    if (icount > 0 and vcount > 0) {
                        z.wgpu.render_pass.draw(hdr_ps.pass, .{
                            .vertex_count = vcount,
                            .instance_count = icount,
                            .first_vertex = first_v,
                            .first_instance = first_i,
                        });
                        visible_chunks += 1;
                        drawn_faces += vcount / 6;
                    }
                }
            }
        }

        // 5c. 3D world entities (articulated mobs, spinning drops, voxel break particles, 3D signs).
        if (world_box_count > 0) {
            z.WgpuBackend.setPipelineHandle(hdr_ps, self.entity_pipeline.handle);
            z.WgpuBackend.invalidateBindGroups(hdr_ps);
            self.entity_world_vs_res.bind(hdr_ps);
            self.entity_world_fs_res.bind(hdr_ps);
            z.wgpu.render_pass.draw(hdr_ps.pass, .{
                .vertex_count = 36,
                .instance_count = world_box_count,
            });
        }

        // 5d. Transparent voxel chunks (dual-source Beer-Lambert water & tinted glass, back-to-front).
        if (trans_list_len > 0) {
            if (use_dual_source) {
                z.WgpuBackend.setPipelineHandle(hdr_ps, self.chunk_trans_dual_pipe.handle);
                z.WgpuBackend.invalidateBindGroups(hdr_ps);
                self.chunk_trans_vs_res.bind(hdr_ps);
                self.chunk_trans_dual_fs_res.bind(hdr_ps);
            } else {
                z.WgpuBackend.setPipelineHandle(hdr_ps, self.chunk_trans_alpha_pipe.handle);
                z.WgpuBackend.invalidateBindGroups(hdr_ps);
                self.chunk_trans_vs_res.bind(hdr_ps);
                self.chunk_trans_alpha_fs_res.bind(hdr_ps);
            }
            var ti: usize = 0;
            while (ti < trans_list_len) : (ti += 1) {
                const si: u32 = self.staging_trans_order[ti];
                const slot: GpuChunkSlot = self.slots[si];
                if (slot.active and slot.transparent_span.count > 0) {
                    z.wgpu.render_pass.draw(hdr_ps.pass, .{
                        .vertex_count = slot.transparent_span.count * 6,
                        .instance_count = 1,
                        .first_vertex = slot.transparent_span.offset * 6,
                        .first_instance = si,
                    });
                    transparent_faces += slot.transparent_span.count;
                }
            }
        }

        // 5e. Targeted block highlight outline (`less_equal_no_write`, alpha blended).
        if (target_block != null) {
            z.WgpuBackend.setPipelineHandle(hdr_ps, self.sel_pipeline.handle);
            z.WgpuBackend.invalidateBindGroups(hdr_ps);
            self.sel_vs_res.bind(hdr_ps);
            self.sel_fs_res.bind(hdr_ps);
            z.wgpu.render_pass.draw(hdr_ps.pass, .{ .vertex_count = 36, .instance_count = 1 });
        }

        // 5f. First-person held tool/block inside `0.0..0.001` depth-sliced viewport (zero terrain clip).
        if (held_box_count > 0) {
            const vp_w: f32 = _f32(self.hdr_width);
            const vp_h: f32 = _f32(self.hdr_height);
            z.wgpu.render_pass.setViewport(hdr_ps.pass, 0.0, 0.0, vp_w, vp_h, 0.0, 0.001);
            z.WgpuBackend.setPipelineHandle(hdr_ps, self.entity_pipeline.handle);
            z.WgpuBackend.invalidateBindGroups(hdr_ps);
            self.entity_held_vs_res.bind(hdr_ps);
            self.entity_held_fs_res.bind(hdr_ps);
            z.wgpu.render_pass.draw(hdr_ps.pass, .{
                .vertex_count = 36,
                .instance_count = held_box_count,
            });
            z.wgpu.render_pass.setViewport(hdr_ps.pass, 0.0, 0.0, vp_w, vp_h, 0.0, 1.0);
        }
        z.endTextureModeRaw(f.gl);

        // 6. Half-res `.rgba16_float` HDR Bloom chain (bright extraction + 2x separable Gaussian blur).
        if (bloom_enabled) {
            z.beginTextureModeRaw(f.gl, self.bloom_a_rt, .{ .r = 0, .g = 0, .b = 0, .a = 255 });
            const b_ps: *z.PassState = f.gl.pass;
            z.WgpuBackend.setPipelineHandle(b_ps, self.bloom_bright_pipe.handle);
            z.WgpuBackend.invalidateBindGroups(b_ps);
            self.bloom_bright_fs_res.bind(b_ps);
            z.wgpu.render_pass.draw(b_ps.pass, .{ .vertex_count = 3, .instance_count = 1 });
            z.endTextureModeRaw(f.gl);

            var blur_iter: u32 = 0;
            while (blur_iter < 2) : (blur_iter += 1) {
                z.beginTextureModeRaw(f.gl, self.bloom_b_rt, .{ .r = 0, .g = 0, .b = 0, .a = 255 });
                const h_ps: *z.PassState = f.gl.pass;
                z.WgpuBackend.setPipelineHandle(h_ps, self.bloom_blur_pipe.handle);
                z.WgpuBackend.invalidateBindGroups(h_ps);
                self.bloom_blur_h_fs_res.bind(h_ps);
                z.wgpu.render_pass.draw(h_ps.pass, .{ .vertex_count = 3, .instance_count = 1 });
                z.endTextureModeRaw(f.gl);

                z.beginTextureModeRaw(f.gl, self.bloom_a_rt, .{ .r = 0, .g = 0, .b = 0, .a = 255 });
                const v_ps: *z.PassState = f.gl.pass;
                z.WgpuBackend.setPipelineHandle(v_ps, self.bloom_blur_pipe.handle);
                z.WgpuBackend.invalidateBindGroups(v_ps);
                self.bloom_blur_v_fs_res.bind(v_ps);
                z.wgpu.render_pass.draw(v_ps.pass, .{ .vertex_count = 3, .instance_count = 1 });
                z.endTextureModeRaw(f.gl);
            }
            self.bloom_primed = true;
        } else if (!self.bloom_primed) {
            // Prime bloom_a_rt layout once on Vulkan so sampling it with intensity=0 stays validation-clean.
            z.beginTextureModeRaw(f.gl, self.bloom_a_rt, .{ .r = 0, .g = 0, .b = 0, .a = 255 });
            z.endTextureModeRaw(f.gl);
            self.bloom_primed = true;
        }

        // 7. Composite HDR scene + bloom + underwater caustic shimmer onto the reopened backbuffer pass.
        self.hdr_comp_fs_res.writeUbo(.{
            .params = vec4(
                if (bloom_enabled) 0.42 else 0.0,
                if (eye_in_water) 1.0 else 0.0,
                f.time.time,
                1.0,
            ),
        });
        const ps: *z.PassState = f.gl.pass;
        f.gl.flushBeforeMaterialSwap();
        z.WgpuBackend.setPipelineHandle(ps, self.hdr_comp_pipe.handle);
        z.WgpuBackend.invalidateBindGroups(ps);
        self.hdr_comp_fs_res.bind(ps);
        z.wgpu.render_pass.draw(ps.pass, .{ .vertex_count = 3, .instance_count = 1 });

        // 8. Restore 2D batch pipeline & bind groups for crisp HUD/UI rendering on top.
        z.WgpuBackend.invalidateBindGroups(ps);
        f.gl.renderer().bindForPass(ps);

        self.last_stats = .{
            .resident_gpu_chunks = resident,
            .visible_chunks = visible_chunks,
            .drawn_faces = drawn_faces,
            .transparent_faces = transparent_faces,
            .arena_used_faces = self.faces_arena.used_faces,
            .arena_capacity_faces = self.faces_arena.capacity_faces,
            .transparent_arena_used_faces = self.transparent_arena.used_faces,
            .entity_boxes_drawn = world_box_count,
            .held_boxes_drawn = held_box_count,
            .using_gpu_indirect = use_gpu_indirect,
            .using_dual_source = use_dual_source,
            .bloom_active = bloom_enabled,
            .eye_in_water = eye_in_water,
        };
    }
};
